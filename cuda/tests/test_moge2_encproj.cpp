/*
 * Ferrite-DiT Wave FD-W26c — standalone verification & ABBA benchmark for the
 * pure-PTX TF32 Tensor-Core fused dual-GEMM k_enc_proj (mma.sync.aligned.
 * m16n8k8.row.col.f32.tf32.tf32.f32) inside fdit_depth_moge2.cu vs the
 * VERBATIM pre-FD-W26c 16x16 scalar SMEM-tiled baseline kernel
 * (k_enc_proj_ref).
 *
 *   a) Numerical parity vs an independent naive CPU reference across
 *      P = 1, 17, 576, 1369 (kDim = 384 fixed): max_abs_diff <= 1e-2 and
 *      cosine >= 0.9999 (10-bit TF32 input rounding on random inputs), AND
 *      an exact small-integer test (max_abs_diff == 0.0 AND explicit
 *      !std::isnan checks) proving the CLS-row skip: tap5[0]/tap11[0] are
 *      poisoned with NaN and must NEVER contaminate enc.
 *   b) NaN propagation subtest: NaNs injected into patch rows t >= 1 of
 *      tap5/tap11 must land in exactly the matching enc rows (std::isnan +
 *      uint32_t bit inspection, never x != NAN); every other row stays
 *      finite (no cross-row contamination).
 *   c) CUDA Graph capture & replay on a dedicated non-blocking stream with a
 *      poisoned output buffer (bit-exact vs eager launch; poison verified
 *      present before replay).
 *   d) Interleaved ABBA GPU latency vs the VERBATIM 16x16 ref kernel at
 *      P = 576 and P = 1369: speedup >= 3.00x on BOTH and 0 B VRAM leak
 *      (cudaMemGetInfo delta == 0 across 3 repeated cycles after one
 *      warm-up cycle).
 *
 * Test hygiene: every device buffer goes through cudaMalloc +
 * cudaMemcpyHostToDevice (host vector .data() is NEVER passed to a kernel);
 * every cudaMemcpy byte count is multiplied by sizeof(T); output buffers are
 * poisoned before CUDA Graph capture & replay; one warm-up cycle runs before
 * any cudaMemGetInfo delta assertion; NaN checks use std::isnan plus uint32_t
 * bit comparison (never x != NAN).
 */

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

extern "C" void fdit_w26c_encproj_opt_launch(const float* tap5, const float* tap11,
                                             const float* w0, const float* b0,
                                             const float* w1, const float* b1,
                                             float* enc, int P, cudaStream_t st);
extern "C" void fdit_w26c_encproj_ref_launch(const float* tap5, const float* tap11,
                                             const float* w0, const float* b0,
                                             const float* w1, const float* b1,
                                             float* enc, int P, cudaStream_t st);

static int g_fail = 0;
static int g_pass = 0;

#define CHECK(cond, msg) do { \
    if (cond) { ++g_pass; } \
    else { ++g_fail; std::printf("FAIL: %s (line %d)\n", (msg), __LINE__); } \
} while (0)

/* ------------------------------------------------------------------ */
/* Constants mirroring fdit_depth_moge2.cu.                           */
/* ------------------------------------------------------------------ */

static constexpr int kDim = 384;   /* ViT embed dim */

/* ------------------------------------------------------------------ */
/* Device buffer RAII helper: cudaMalloc + cudaMemcpyHostToDevice with */
/* sizeof(T)-multiplied byte counts; poisoned on alloc.                */
/* ------------------------------------------------------------------ */

struct DevBuf {
    float* ptr = nullptr;
    size_t n = 0;

    void alloc(size_t floats, uint32_t poison_bits = 0x7FC00000u /* NaN */) {
        n = floats;
        if (cudaMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(float)) != cudaSuccess) {
            ptr = nullptr; return;
        }
        if (poison_bits != 0xFFFFFFFFu) {           /* poison via bit pattern */
            std::vector<uint32_t> pat(n, poison_bits);
            (void)cudaMemcpy(ptr, pat.data(), n * sizeof(uint32_t), cudaMemcpyHostToDevice);
        }
    }
    void upload(const std::vector<float>& h) {      /* bytes = count * sizeof(float) */
        (void)cudaMemcpy(ptr, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice);
    }
    void download(std::vector<float>& h) const {
        h.resize(n);
        if (cudaMemcpy(h.data(), ptr, n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
            h.assign(n, 0.0f);
    }
    void free() { if (ptr) { cudaFree(ptr); ptr = nullptr; } n = 0; }
};

/* ------------------------------------------------------------------ */
/* Deterministic random fill helper.                                   */
/* ------------------------------------------------------------------ */

static void fill_random(std::vector<float>& v, size_t n, uint32_t seed, float scale) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(-scale, scale);
    v.assign(n, 0.0f);
    for (auto& x : v) x = d(rng);
}

static double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        /* Skip entries where either side is NaN: NaN-position coincidence is
         * already asserted strictly by the caller's nan_mismatch check; here we
         * only need the cosine over the finite pairs (NaN products would poison
         * the whole sum). */
        if (std::isnan(a[i]) || std::isnan(b[i])) continue;
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    if (na == 0.0 || nb == 0.0) return 1.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

/* True iff raw bits are a genuine NaN payload (all-ones exponent, non-zero
 * mantissa). Compared via uint32_t -- never via x != NAN. */
static bool is_nan_bits(uint32_t bits) {
    return ((bits >> 23) & 0xFFu) == 0xFFu && (bits & 0x7FFFFFu) != 0u;
}

static void poison_row0(std::vector<float>& tap) {   /* CLS row 0 -> NaN bits */
    uint32_t nb = 0x7FC00000u;
    for (int c = 0; c < kDim; ++c) std::memcpy(&tap[static_cast<size_t>(c)], &nb, sizeof(nb));
}

/* ------------------------------------------------------------------ */
/* Independent naive CPU reference:                                    */
/* enc[t,c] = b0[c]+b1[c] + sum_k tap5[(t+1)*K+k]*w0[c*K+k]            */
/*                          + tap11[(t+1)*K+k]*w1[c*K+k].              */
/* Row 0 of each tap (the CLS token) is SKIPPED.                       */
/* ------------------------------------------------------------------ */

static void cpu_reference(const std::vector<float>& tap5, const std::vector<float>& tap11,
                          const std::vector<float>& w0, const std::vector<float>& b0,
                          const std::vector<float>& w1, const std::vector<float>& b1,
                          std::vector<float>& out, int P) {
    out.assign(static_cast<size_t>(P) * kDim, 0.0f);
    for (int t = 0; t < P; ++t) {
        const float* a5  = &tap5[static_cast<size_t>(t + 1) * kDim];
        const float* a11 = &tap11[static_cast<size_t>(t + 1) * kDim];
        for (int c = 0; c < kDim; ++c) {
            const float* w0r = &w0[static_cast<size_t>(c) * kDim];
            const float* w1r = &w1[static_cast<size_t>(c) * kDim];
            float acc = b0[c] + b1[c];
            for (int k = 0; k < kDim; ++k) acc += a5[k] * w0r[k] + a11[k] * w1r[k];
            out[static_cast<size_t>(t) * kDim + c] = acc;
        }
    }
}

/* ------------------------------------------------------------------ */
/* (a) Parity case runner: random inputs at the given P.               */
/* ------------------------------------------------------------------ */

static void run_parity_case(int P, uint32_t seed, const char* tag_prefix) {
    const size_t n_tap = static_cast<size_t>(P + 1) * kDim;   /* taps are (P+1, K) */
    const size_t n_w   = static_cast<size_t>(kDim) * kDim;
    const size_t n_out = static_cast<size_t>(P) * kDim;

    /* Scale inputs so TF32 10-bit rounding keeps |gpu - cpu| well under 1e-2
     * at K=384 while cosine stays meaningful. */
    const float scale = 1.0f / std::sqrt(static_cast<float>(kDim));

    std::vector<float> h_t5, h_t11, h_w0, h_w1, h_b0, h_b1, h_ref, h_gpu;
    fill_random(h_t5,  n_tap, seed,               scale);
    fill_random(h_t11, n_tap, seed ^ 0x9E3779B9u, scale);
    fill_random(h_w0,  n_w,   seed ^ 0xC2B2AE35u, scale);
    fill_random(h_w1,  n_w,   seed ^ 0x1234ABCDu, scale);
    fill_random(h_b0,  static_cast<size_t>(kDim), seed ^ 0x77AA3311u, 0.5f);
    fill_random(h_b1,  static_cast<size_t>(kDim), seed ^ 0x5A5A5A5Au, 0.5f);

    DevBuf d_t5, d_t11, d_w0, d_w1, d_b0, d_b1, d_out;
    d_t5.alloc(n_tap);   d_t5.upload(h_t5);
    d_t11.alloc(n_tap);  d_t11.upload(h_t11);
    d_w0.alloc(n_w);     d_w0.upload(h_w0);
    d_w1.alloc(n_w);     d_w1.upload(h_w1);
    d_b0.alloc(static_cast<size_t>(kDim)); d_b0.upload(h_b0);
    d_b1.alloc(static_cast<size_t>(kDim)); d_b1.upload(h_b1);
    d_out.alloc(n_out);   /* poisoned with NaN bits by alloc() */

    fdit_w26c_encproj_opt_launch(d_t5.ptr, d_t11.ptr, d_w0.ptr, d_b0.ptr,
                                 d_w1.ptr, d_b1.ptr, d_out.ptr, P, 0);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "parity: opt kernel launch");

    cpu_reference(h_t5, h_t11, h_w0, h_b0, h_w1, h_b1, h_ref, P);
    d_out.download(h_gpu);

    double max_abs = 0.0;
    bool nan_hit = false;
    for (size_t i = 0; i < n_out && !nan_hit; ++i) {
        if (std::isnan(h_ref[i]) || std::isnan(h_gpu[i])) { nan_hit = true; break; }
        max_abs = std::max(max_abs, std::fabs(static_cast<double>(h_ref[i]) - h_gpu[i]));
    }
    char tag[128];
    std::snprintf(tag, sizeof(tag), "%s P=%d", tag_prefix, P);
    CHECK(!nan_hit, tag);
    CHECK(max_abs <= 1e-2, tag);
    CHECK(cosine_sim(h_ref, h_gpu) >= 0.9999, tag);

    d_t5.free(); d_t11.free(); d_w0.free(); d_w1.free(); d_b0.free(); d_b1.free(); d_out.free();
}

static void run_parity_sweep() {
    uint32_t seed = 0xFD260000u;   /* deterministic base seed */
    const int Ps[] = {1, 17, 576, 1369};
    for (int p : Ps) run_parity_case(p, seed += 0x9E3779B9u, "parity");
}

/* ------------------------------------------------------------------ */
/* (a-exact) Exact small-integer parity + CLS-row-skip proof:          */
/* integers in [-3,3] are exactly representable in TF32 and every      */
/* partial sum stays an exact FP32 integer (< 2^24), so ANY            */
/* lane-mapping bug shows up as diff != 0.0. tap5[0]/tap11[0] are      */
/* poisoned with NaN: if the kernel ever read the CLS row the outputs   */
/* would come back NaN and the explicit !std::isnan checks would fire. */
/* ------------------------------------------------------------------ */

static void run_exact_integer_test() {
    const int Ps[] = {17, 64, 129};
    for (int P : Ps) {
        std::vector<float> h_t5(static_cast<size_t>(P + 1) * kDim),
                            h_t11(static_cast<size_t>(P + 1) * kDim),
                            h_w0(static_cast<size_t>(kDim) * kDim),
                            h_w1(static_cast<size_t>(kDim) * kDim),
                            h_b0(static_cast<size_t>(kDim)),
                            h_b1(static_cast<size_t>(kDim)), h_ref, h_gpu;
        std::mt19937 rng(0xFD26E000u ^ static_cast<uint32_t>(P * 73856093u));
        for (auto& x : h_t5)  x = static_cast<float>((rng() % 7) - 3);
        for (auto& x : h_t11) x = static_cast<float>((rng() % 7) - 3);
        for (auto& x : h_w0)  x = static_cast<float>((rng() % 7) - 3);
        for (auto& x : h_w1)  x = static_cast<float>((rng() % 7) - 3);
        for (auto& x : h_b0)  x = static_cast<float>((rng() % 5) - 2);
        for (auto& x : h_b1)  x = static_cast<float>((rng() % 5) - 2);
        poison_row0(h_t5);    /* CLS row MUST be skipped */
        poison_row0(h_t11);

        DevBuf d_t5, d_t11, d_w0, d_w1, d_b0, d_b1, d_out;
        d_t5.alloc(h_t5.size());  d_t5.upload(h_t5);
        d_t11.alloc(h_t11.size()); d_t11.upload(h_t11);
        d_w0.alloc(h_w0.size());  d_w0.upload(h_w0);
        d_w1.alloc(h_w1.size());  d_w1.upload(h_w1);
        d_b0.alloc(h_b0.size());  d_b0.upload(h_b0);
        d_b1.alloc(h_b1.size());  d_b1.upload(h_b1);
        d_out.alloc(static_cast<size_t>(P) * kDim);

        fdit_w26c_encproj_opt_launch(d_t5.ptr, d_t11.ptr, d_w0.ptr, d_b0.ptr,
                                     d_w1.ptr, d_b1.ptr, d_out.ptr, P, 0);
        CHECK(cudaDeviceSynchronize() == cudaSuccess, "exact: opt kernel launch");

        cpu_reference(h_t5, h_t11, h_w0, h_b0, h_w1, h_b1, h_ref, P);
        d_out.download(h_gpu);

        /* Guard against NaN: a stray poison bit would make std::fabs(NaN-x)
         * NaN and std::max(0.0, NaN) silently keep 0.0, masking the failure.
         * std::isnan + explicit flag on EVERY element, never x != NAN. */
        double max_abs = 0.0;
        bool nan_hit = false;
        for (size_t i = 0; i < h_gpu.size() && !nan_hit; ++i) {
            if (std::isnan(h_ref[i]) || std::isnan(h_gpu[i])) { nan_hit = true; break; }
            max_abs = std::max(max_abs, std::fabs(static_cast<double>(h_ref[i]) - h_gpu[i]));
        }
        char tag[128];
        std::snprintf(tag, sizeof(tag), "exact-int P=%d", P);
        CHECK(!nan_hit, tag);          /* CLS-row skip is 100% exact */
        CHECK(max_abs == 0.0, tag);    /* EXACT zero: proves fragment mapping */

        d_t5.free(); d_t11.free(); d_w0.free(); d_w1.free(); d_b0.free(); d_b1.free(); d_out.free();
    }
}

/* ------------------------------------------------------------------ */
/* (b) NaN propagation: injected NaNs in patch rows t >= 1 must land   */
/* in exactly the matching enc rows; every other row stays finite.     */
/* ------------------------------------------------------------------ */

static void run_nan_propagation_test() {
    const int P = 70;   /* crosses the 64-row tile boundary */
    const size_t n_tap = static_cast<size_t>(P + 1) * kDim;
    const size_t n_w   = static_cast<size_t>(kDim) * kDim;
    const size_t n_out = static_cast<size_t>(P) * kDim;

    std::vector<float> h_t5, h_t11, h_w0, h_w1, h_b0, h_b1, h_gpu;
    fill_random(h_t5,  n_tap, 0xFD26A11Eu, 0.25f);
    fill_random(h_t11, n_tap, 0xA5A5F00Du, 0.25f);
    fill_random(h_w0,  n_w,   0x5EED1234u, 0.25f);
    fill_random(h_w1,  n_w,   0x12345678u, 0.25f);
    fill_random(h_b0,  static_cast<size_t>(kDim), 0x0BADF00Du, 0.5f);
    fill_random(h_b1,  static_cast<size_t>(kDim), 0xC0FFEE00u, 0.5f);

    /* Inject quiet NaNs into tap5 patch rows t in {1, 40, 69} and tap11 row
     * t = 30 (global tap rows t+1). Also poison BOTH CLS rows with NaN: they
     * must never contaminate any enc row. */
    const int nan_rows_5[]  = {1, 40, 69};
    const int nan_rows_11[] = {30};
    uint32_t nb = 0x7FC00000u;
    for (int t : nan_rows_5)
        for (int k = 0; k < kDim; k += 97)   /* sprinkle across the row */
            std::memcpy(&h_t5[static_cast<size_t>(t + 1) * kDim + k], &nb, sizeof(nb));
    for (int t : nan_rows_11)
        for (int k = 0; k < kDim; k += 97)
            std::memcpy(&h_t11[static_cast<size_t>(t + 1) * kDim + k], &nb, sizeof(nb));
    poison_row0(h_t5);
    poison_row0(h_t11);

    DevBuf d_t5, d_t11, d_w0, d_w1, d_b0, d_b1, d_out;
    d_t5.alloc(n_tap);   d_t5.upload(h_t5);
    d_t11.alloc(n_tap);  d_t11.upload(h_t11);
    d_w0.alloc(n_w);     d_w0.upload(h_w0);
    d_w1.alloc(n_w);     d_w1.upload(h_w1);
    d_b0.alloc(static_cast<size_t>(kDim)); d_b0.upload(h_b0);
    d_b1.alloc(static_cast<size_t>(kDim)); d_b1.upload(h_b1);
    d_out.alloc(n_out);

    fdit_w26c_encproj_opt_launch(d_t5.ptr, d_t11.ptr, d_w0.ptr, d_b0.ptr,
                                 d_w1.ptr, d_b1.ptr, d_out.ptr, P, 0);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "nan: opt kernel launch");
    d_out.download(h_gpu);

    /* Expected NaN rows: union of injected patch rows. Every element of a
     * NaN-tainted row must be a genuine NaN (std::isnan + uint32_t bits);
     * every element of every other row must be finite (no contamination). */
    bool rows_ok = true, bits_ok = true;
    for (int t = 0; t < P && rows_ok; ++t) {
        bool expect_nan = false;
        for (int tr : nan_rows_5)  if (tr == t) expect_nan = true;
        for (int tr : nan_rows_11) if (tr == t) expect_nan = true;
        for (int c = 0; c < kDim && rows_ok; ++c) {
            const float v = h_gpu[static_cast<size_t>(t) * kDim + c];
            if (expect_nan) {
                if (!std::isnan(v)) { rows_ok = false; break; }
                uint32_t vb = 0;
                std::memcpy(&vb, &v, sizeof(vb));
                if (!is_nan_bits(vb)) { bits_ok = false; break; }
            } else {
                if (std::isnan(v)) { rows_ok = false; break; }
            }
        }
    }
    CHECK(rows_ok, "nan: NaN rows coincide exactly with injected patch rows");
    CHECK(bits_ok, "nan: NaN payloads verified via uint32_t bits");

    d_t5.free(); d_t11.free(); d_w0.free(); d_w1.free(); d_b0.free(); d_b1.free(); d_out.free();
}

/* ------------------------------------------------------------------ */
/* (c) CUDA Graph capture & replay with poisoned outputs.              */
/* ------------------------------------------------------------------ */

static void run_graph_test() {
    const int P = 131;   /* non-multiple of 64: exercises bound checks */
    const size_t n_tap = static_cast<size_t>(P + 1) * kDim;
    const size_t n_w   = static_cast<size_t>(kDim) * kDim;
    const size_t n_out = static_cast<size_t>(P) * kDim;

    std::vector<float> h_t5, h_t11, h_w0, h_w1, h_b0, h_b1;
    fill_random(h_t5,  n_tap, 0xFD1725Bu, 0.125f);
    fill_random(h_t11, n_tap, 0xA5A5F00Du, 0.125f);
    fill_random(h_w0,  n_w,   0x5EED1234u, 0.125f);
    fill_random(h_w1,  n_w,   0x12345678u, 0.125f);
    fill_random(h_b0,  static_cast<size_t>(kDim), 0x0BADF00Du, 0.5f);
    fill_random(h_b1,  static_cast<size_t>(kDim), 0xC0FFEE00u, 0.5f);

    DevBuf d_t5, d_t11, d_w0, d_w1, d_b0, d_b1, d_out_eager, d_out_graph;
    d_t5.alloc(n_tap);   d_t5.upload(h_t5);
    d_t11.alloc(n_tap);  d_t11.upload(h_t11);
    d_w0.alloc(n_w);     d_w0.upload(h_w0);
    d_w1.alloc(n_w);     d_w1.upload(h_w1);
    d_b0.alloc(static_cast<size_t>(kDim)); d_b0.upload(h_b0);
    d_b1.alloc(static_cast<size_t>(kDim)); d_b1.upload(h_b1);

    /* Eager reference result. */
    d_out_eager.alloc(n_out);
    fdit_w26c_encproj_opt_launch(d_t5.ptr, d_t11.ptr, d_w0.ptr, d_b0.ptr,
                                 d_w1.ptr, d_b1.ptr, d_out_eager.ptr, P, 0);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "graph: eager launch");

    /* Poison the graph output buffer with distinct bits BEFORE capture & replay. */
    d_out_graph.alloc(n_out);   /* alloc() poisons with 0x7FC00000 (NaN) */
    std::vector<uint32_t> poison(n_out, 0x7FC0DEADu);
    CHECK(cudaMemcpy(d_out_graph.ptr, poison.data(), n_out * sizeof(uint32_t),
                     cudaMemcpyHostToDevice) == cudaSuccess, "graph: poison write");

    /* Capture the TF32-kernel launch into a graph on a DEDICATED stream:
     * the legacy default stream (0) cannot be captured -- BeginCapture(0)
     * fails and would leave `graph` null (instantiate(nullptr) crashes). */
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cudaStream_t cap = nullptr;
    CHECK(cudaStreamCreateWithFlags(&cap, cudaStreamNonBlocking) == cudaSuccess && cap != nullptr,
          "graph: create capture stream");
    CHECK(cudaStreamBeginCapture(cap, cudaStreamCaptureModeThreadLocal) == cudaSuccess,
          "graph: begin capture");
    fdit_w26c_encproj_opt_launch(d_t5.ptr, d_t11.ptr, d_w0.ptr, d_b0.ptr,
                                 d_w1.ptr, d_b1.ptr, d_out_graph.ptr, P, cap);
    CHECK(cudaStreamEndCapture(cap, &graph) == cudaSuccess && graph != nullptr,
          "graph: end capture");
    if (graph != nullptr) {
        CHECK(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess && exec != nullptr,
              "graph: instantiate");
    }

    /* Poison again right before replay (capture itself must not touch out). */
    CHECK(cudaMemcpy(d_out_graph.ptr, poison.data(), n_out * sizeof(uint32_t),
                     cudaMemcpyHostToDevice) == cudaSuccess, "graph: re-poison");
    {
        std::vector<uint32_t> bits(n_out);
        CHECK(cudaMemcpy(bits.data(), d_out_graph.ptr, n_out * sizeof(uint32_t),
                         cudaMemcpyDeviceToHost) == cudaSuccess, "graph: read poison");
        bool all_poisoned = true;
        for (size_t i = 0; i < n_out; ++i) if (bits[i] != 0x7FC0DEADu) { all_poisoned = false; break; }
        CHECK(all_poisoned, "graph: output poisoned before replay");
    }

    if (exec != nullptr) {
        CHECK(cudaGraphLaunch(exec, cap) == cudaSuccess, "graph: launch");
    }
    CHECK(cudaStreamSynchronize(cap) == cudaSuccess, "graph: sync after replay");

    /* Replay result must be bit-exact vs eager (raw bits incl. NaN payloads). */
    std::vector<float> g_eager, g_graph;
    d_out_eager.download(g_eager);
    d_out_graph.download(g_graph);
    bool bit_exact = (g_eager.size() == g_graph.size());
    for (size_t i = 0; bit_exact && i < g_eager.size(); ++i) {
        uint32_t be = 0, bg = 0;
        std::memcpy(&be, &g_eager[i], sizeof(be));
        std::memcpy(&bg, &g_graph[i], sizeof(bg));
        if (be != bg) bit_exact = false;
    }
    CHECK(bit_exact, "graph: replay bit-exact vs eager");

    if (exec != nullptr) cudaGraphExecDestroy(exec);
    if (graph != nullptr) cudaGraphDestroy(graph);
    if (cap != nullptr) cudaStreamDestroy(cap);
    d_t5.free(); d_t11.free(); d_w0.free(); d_w1.free(); d_b0.free(); d_b1.free();
    d_out_eager.free(); d_out_graph.free();
}

/* ------------------------------------------------------------------ */
/* (d) Interleaved ABBA benchmark + VRAM leak check.                   */
/* ------------------------------------------------------------------ */

struct BenchCase {
    const char* name;
    int P;
    DevBuf t5, t11, w0, w1, b0, b1, out_opt, out_ref;
};

static bool bench_case_init(BenchCase& c, const char* name, int P) {
    c.name = name; c.P = P;
    const size_t n_tap = static_cast<size_t>(P + 1) * kDim;
    const size_t n_w   = static_cast<size_t>(kDim) * kDim;
    const float scale  = 1.0f / std::sqrt(static_cast<float>(kDim));

    std::vector<float> h_t5, h_t11, h_w0, h_w1, h_b0, h_b1;
    fill_random(h_t5,  n_tap, static_cast<uint32_t>(P * 7919 + 3), scale);
    fill_random(h_t11, n_tap, static_cast<uint32_t>(P * 104729 + 5), scale);
    fill_random(h_w0,  n_w,   static_cast<uint32_t>(P * 15485863u + 7), scale);
    fill_random(h_w1,  n_w,   static_cast<uint32_t>(P * 2654435761u + 9), scale);
    fill_random(h_b0,  static_cast<size_t>(kDim), static_cast<uint32_t>(P * 40503u + 11), 0.5f);
    fill_random(h_b1,  static_cast<size_t>(kDim), static_cast<uint32_t>(P * 32452843u + 13), 0.5f);

    c.t5.alloc(n_tap);   c.t5.upload(h_t5);
    c.t11.alloc(n_tap);  c.t11.upload(h_t11);
    c.w0.alloc(n_w);     c.w0.upload(h_w0);
    c.w1.alloc(n_w);     c.w1.upload(h_w1);
    c.b0.alloc(static_cast<size_t>(kDim)); c.b0.upload(h_b0);
    c.b1.alloc(static_cast<size_t>(kDim)); c.b1.upload(h_b1);
    c.out_opt.alloc(static_cast<size_t>(P) * kDim);
    c.out_ref.alloc(static_cast<size_t>(P) * kDim);
    return c.t5.ptr && c.t11.ptr && c.w0.ptr && c.w1.ptr && c.b0.ptr && c.b1.ptr &&
           c.out_opt.ptr && c.out_ref.ptr;
}

static void bench_case_free(BenchCase& c) {
    c.t5.free(); c.t11.free(); c.w0.free(); c.w1.free(); c.b0.free(); c.b1.free();
    c.out_opt.free(); c.out_ref.free();
}

static void bench_launch_opt(const BenchCase& c) {
    fdit_w26c_encproj_opt_launch(c.t5.ptr, c.t11.ptr, c.w0.ptr, c.b0.ptr,
                                 c.w1.ptr, c.b1.ptr, c.out_opt.ptr, c.P, 0);
}
static void bench_launch_ref(const BenchCase& c) {
    fdit_w26c_encproj_ref_launch(c.t5.ptr, c.t11.ptr, c.w0.ptr, c.b0.ptr,
                                 c.w1.ptr, c.b1.ptr, c.out_ref.ptr, c.P, 0);
}

static void run_benchmark() {
    BenchCase A, B;   /* A: P=576, B: P=1369 */
    CHECK(bench_case_init(A, "P=576", 576),  "bench: init A");
    CHECK(bench_case_init(B, "P=1369", 1369), "bench: init B");
    if (!A.t5.ptr || !B.t5.ptr) { bench_case_free(A); bench_case_free(B); return; }

    const int ITERS = 50;
    const int ROUNDS = 7;

    /* One warm-up cycle for BOTH kernels before any timing or leak check. */
    bench_launch_opt(A); bench_launch_ref(A);
    bench_launch_opt(B); bench_launch_ref(B);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "bench: warm-up sync");

    auto time_block = [&](void (*launch)(const BenchCase&), const BenchCase& c) -> double {
        cudaEvent_t e0, e1;
        if (cudaEventCreate(&e0) != cudaSuccess || cudaEventCreate(&e1) != cudaSuccess) return 1e9;
        (void)cudaEventRecord(e0, 0);
        for (int i = 0; i < ITERS; ++i) launch(c);
        (void)cudaEventRecord(e1, 0);
        (void)cudaEventSynchronize(e1);
        float ms = 0.0f;
        (void)cudaEventElapsedTime(&ms, e0, e1);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        return static_cast<double>(ms) / ITERS;
    };

    double bestA_ref = 1e30, bestA_opt = 1e30, bestB_ref = 1e30, bestB_opt = 1e30;
    /* Interleaved ABBA: ref, opt, opt, ref per round -- cancels clock drift. */
    for (int r = 0; r < ROUNDS; ++r) {
        bestA_ref = std::min(bestA_ref, time_block(bench_launch_ref, A));
        bestA_opt = std::min(bestA_opt, time_block(bench_launch_opt, A));
        bestB_opt = std::min(bestB_opt, time_block(bench_launch_opt, B));
        bestB_ref = std::min(bestB_ref, time_block(bench_launch_ref, B));
    }

    const double spA = bestA_ref / bestA_opt;
    const double spB = bestB_ref / bestB_opt;
    std::printf("ABBA bench A (%s): ref %.3f ms vs TF32 %.3f ms -> speedup %.2fx\n",
                A.name, bestA_ref, bestA_opt, spA);
    std::printf("ABBA bench B (%s): ref %.3f ms vs TF32 %.3f ms -> speedup %.2fx\n",
                B.name, bestB_ref, bestB_opt, spB);
    CHECK(spA >= 3.00, "bench: speedup A >= 3.00x");
    CHECK(spB >= 3.00, "bench: speedup B >= 3.00x");

    /* Sanity: the TF32 kernel must agree with the CPU reference on the bench
     * shapes too (TF32 input rounding covered by the 1e-2 / cosine bounds). */
    bench_launch_opt(A); bench_launch_opt(B);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "bench: final sync");
    {
        std::vector<float> h_t5, h_t11, h_w0, h_w1, h_b0, h_b1, h_ref, h_gpu;
        const size_t n_tap = static_cast<size_t>(A.P + 1) * kDim;
        const size_t n_w   = static_cast<size_t>(kDim) * kDim;
        fill_random(h_t5,  n_tap, static_cast<uint32_t>(A.P * 7919 + 3), 1.0f / std::sqrt(384.0f));
        fill_random(h_t11, n_tap, static_cast<uint32_t>(A.P * 104729 + 5), 1.0f / std::sqrt(384.0f));
        fill_random(h_w0,  n_w,   static_cast<uint32_t>(A.P * 15485863u + 7), 1.0f / std::sqrt(384.0f));
        fill_random(h_w1,  n_w,   static_cast<uint32_t>(A.P * 2654435761u + 9), 1.0f / std::sqrt(384.0f));
        fill_random(h_b0,  static_cast<size_t>(kDim), static_cast<uint32_t>(A.P * 40503u + 11), 0.5f);
        fill_random(h_b1,  static_cast<size_t>(kDim), static_cast<uint32_t>(A.P * 32452843u + 13), 0.5f);
        cpu_reference(h_t5, h_t11, h_w0, h_b0, h_w1, h_b1, h_ref, A.P);
        A.out_opt.download(h_gpu);
        double maxd = 0.0;
        bool nan_hit = false;
        for (size_t i = 0; i < h_gpu.size() && !nan_hit; ++i) {
            if (std::isnan(h_ref[i]) || std::isnan(h_gpu[i])) { nan_hit = true; break; }
            maxd = std::max(maxd, std::fabs(static_cast<double>(h_ref[i]) - h_gpu[i]));
        }
        CHECK(!nan_hit, "bench: A no-NaN parity");
        CHECK(maxd <= 1e-2, "bench: A TF32-vs-CPU parity");
        CHECK(cosine_sim(h_ref, h_gpu) >= 0.9999, "bench: A cosine");

        fill_random(h_t5,  static_cast<size_t>(B.P + 1) * kDim, static_cast<uint32_t>(B.P * 7919 + 3), 1.0f / std::sqrt(384.0f));
        fill_random(h_t11, static_cast<size_t>(B.P + 1) * kDim, static_cast<uint32_t>(B.P * 104729 + 5), 1.0f / std::sqrt(384.0f));
        fill_random(h_w0,  n_w, static_cast<uint32_t>(B.P * 15485863u + 7), 1.0f / std::sqrt(384.0f));
        fill_random(h_w1,  n_w, static_cast<uint32_t>(B.P * 2654435761u + 9), 1.0f / std::sqrt(384.0f));
        fill_random(h_b0,  static_cast<size_t>(kDim), static_cast<uint32_t>(B.P * 40503u + 11), 0.5f);
        fill_random(h_b1,  static_cast<size_t>(kDim), static_cast<uint32_t>(B.P * 32452843u + 13), 0.5f);
        cpu_reference(h_t5, h_t11, h_w0, h_b0, h_w1, h_b1, h_ref, B.P);
        B.out_opt.download(h_gpu);
        maxd = 0.0; nan_hit = false;
        for (size_t i = 0; i < h_gpu.size() && !nan_hit; ++i) {
            if (std::isnan(h_ref[i]) || std::isnan(h_gpu[i])) { nan_hit = true; break; }
            maxd = std::max(maxd, std::fabs(static_cast<double>(h_ref[i]) - h_gpu[i]));
        }
        CHECK(!nan_hit, "bench: B no-NaN parity");
        CHECK(maxd <= 1e-2, "bench: B TF32-vs-CPU parity");
        CHECK(cosine_sim(h_ref, h_gpu) >= 0.9999, "bench: B cosine");
    }

    /* 0 B VRAM leak: free-memory delta == 0 across 3 repeated cycles after the
     * warm-up above (no allocations happen inside the cycles). */
    size_t free0 = 0, total0 = 0;
    CHECK(cudaMemGetInfo(&free0, &total0) == cudaSuccess, "bench: memgetinfo base");
    bool leak_ok = true;
    for (int cyc = 0; cyc < 3 && leak_ok; ++cyc) {
        bench_launch_opt(A); bench_launch_ref(A);
        bench_launch_opt(B); bench_launch_ref(B);
        CHECK(cudaDeviceSynchronize() == cudaSuccess, "bench: cycle sync");
        size_t free1 = 0, total1 = 0;
        if (cudaMemGetInfo(&free1, &total1) != cudaSuccess) { leak_ok = false; break; }
        if (static_cast<long long>(free1) - static_cast<long long>(free0) != 0) leak_ok = false;
        free0 = free1; total0 = total1;
    }
    CHECK(leak_ok, "bench: 0 B VRAM leak across 3 cycles");

    bench_case_free(A);
    bench_case_free(B);
}

/* ------------------------------------------------------------------ */

int main() {
    std::printf("== FD-W26c TF32 Tensor-Core fused dual-GEMM k_enc_proj verification ==\n");
    run_parity_sweep();
    std::printf("   parity sweep done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_exact_integer_test();
    std::printf("   exact-integer test done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_nan_propagation_test();
    std::printf("   NaN propagation done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_graph_test();
    std::printf("   graph capture/replay done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_benchmark();
    std::printf("   benchmark done (fail=%d pass=%d)\n", g_fail, g_pass);
    if (g_fail == 0) std::printf("ALL PASS (%d checks)\n", g_pass);
    else std::printf("FAILURES: %d (passes: %d)\n", g_fail, g_pass);
    return (g_fail == 0) ? 0 : 1;
}