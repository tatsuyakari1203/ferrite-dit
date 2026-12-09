/*
 * Ferrite-DiT Wave FD-W25q — standalone verification & ABBA benchmark for the
 * pure-PTX TF32 Tensor-Core k_gemm (mma.sync.aligned.m16n8k8.row.col.f32.
 * tf32.tf32.f32) inside fdit_depth_moge2.cu vs the VERBATIM pre-FD-W25q
 * 64x64x8 SMEM-tiled FP32 baseline kernel (k_gemm_ref).
 *
 *   a) Exact numerical parity vs an independent naive CPU reference across
 *      ALL 5 epilogue modes (0..4), bias/gamma NULL/non-NULL, strided
 *      ldc > N guard columns (577x64x577 ldc=384), scale-head shapes
 *      (1x384x384, 1x1x384), odd non-tile (13x17x23 ldc=29) and ViT shapes
 *      (1370x1152x384, 1370x1536x384, 1370x384x1536): max_abs_diff <= 1e-2
 *      and cosine >= 0.9999 (10-bit TF32 input rounding on random inputs up
 *      to K=1536), AND an exact small-integer matrix (representable
 *      identically in TF32) asserting max_abs_diff == 0.0 — proving the
 *      fragment mapping without ANY transposed/swapped lanes. Guard columns
 *      (n >= N when ldc > N) must keep their poison bits untouched.
 *   b) NaN propagation subtest: injected NaNs must land in identical
 *      positions (std::isnan + uint32_t bit inspection, never x != NAN).
 *   c) CUDA Graph capture & replay on a dedicated non-blocking stream with a
 *      poisoned output buffer (bit-exact vs eager launch; poison verified
 *      present before replay).
 *   d) Interleaved ABBA GPU latency vs the VERBATIM 64x64x8 ref kernel on
 *      (1370, 1536, 384, mode=1) and (1370, 384, 1536, mode=2): speedup
 *      >= 1.80x on BOTH shapes and 0 B VRAM leak (cudaMemGetInfo delta == 0
 *      across 3 repeated cycles after one warm-up cycle).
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

/* Mirror of the file-scope struct in fdit_depth_moge2.cu (same field order /
 * types; both TUs are compiled by the same nvcc so layouts agree exactly). */
struct GemmSpec {
    const float* A;       /* [M, K] row-major             */
    const float* W;       /* [N, K] row-major (out-major) */
    const float* bias;    /* [N] or null                  */
    const float* res;     /* [M, ldc] residual (mode 2/3) or null */
    const float* gamma;   /* [N] scale (mode 2) or null   */
    int M, N, K;
    int ldc;              /* output row stride            */
    int mode;             /* 0 bias | 1 gelu | 2 ls_res | 3 res | 4 relu */
};

extern "C" void fdit_w25q_gemm_opt_launch(const GemmSpec& s, float* C, cudaStream_t st);
extern "C" void fdit_w25q_gemm_ref_launch(const GemmSpec& s, float* C, cudaStream_t st);

static int g_fail = 0;
static int g_pass = 0;

#define CHECK(cond, msg) do { \
    if (cond) { ++g_pass; } \
    else { ++g_fail; std::printf("FAIL: %s (line %d)\n", (msg), __LINE__); } \
} while (0)

/* ------------------------------------------------------------------ */
/* Launch helpers (device pointers only -- never host .data()).        */
/* ------------------------------------------------------------------ */

static void launch_opt(const GemmSpec& s, float* Cdev, cudaStream_t st) {
    fdit_w25q_gemm_opt_launch(s, Cdev, st);
}
static void launch_ref(const GemmSpec& s, float* Cdev, cudaStream_t st) {
    fdit_w25q_gemm_ref_launch(s, Cdev, st);
}

/* ------------------------------------------------------------------ */
/* Independent naive CPU reference: out[m*ldc+n] = epilogue(sum_k      */
/* A[m*K+k] * W[n*K+k]). Mirrors gemm_epilogue exactly (all 5 modes). */
/* ------------------------------------------------------------------ */

static void cpu_reference(const std::vector<float>& A, const std::vector<float>& W,
                          const std::vector<float>* bias, const std::vector<float>* res,
                          const std::vector<float>* gamma, std::vector<float>& out,
                          int M, int N, int K, int ldc, int mode) {
    out.assign(static_cast<size_t>(M) * static_cast<size_t>(ldc), 0.0f);
    for (int m = 0; m < M; ++m) {
        const float* a_row = &A[static_cast<size_t>(m) * K];
        for (int n = 0; n < N; ++n) {
            const float* w_row = &W[static_cast<size_t>(n) * K];
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) acc += a_row[k] * w_row[k];
            float v = acc;
            if (bias != nullptr) v += (*bias)[n];
            switch (mode) {
                case 1: v = 0.5f * v * (1.0f + std::erff(v * 0.70710678118654752f)); break;
                case 2: v = ((gamma != nullptr) ? (*gamma)[n] : 1.0f) * v
                            + (*res)[static_cast<size_t>(m) * ldc + n]; break;
                case 3: v += (*res)[static_cast<size_t>(m) * ldc + n]; break;
                case 4: v = fmaxf(v, 0.0f); break;
                default: break;
            }
            out[static_cast<size_t>(m) * ldc + n] = v;
        }
    }
}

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

/* ------------------------------------------------------------------ */
/* (a)+(b) Parity case runner: shapes x mode x bias/gamma combos       */
/* (+ optional NaN injection + ldc > N guard-column poison check).     */
/* ------------------------------------------------------------------ */

static void run_parity_case(int M, int N, int K, int ldc, int mode, bool use_bias,
                            bool use_gamma, uint32_t seed, bool inject_nan, const char* tag_prefix) {
    const size_t n_a = static_cast<size_t>(M) * K;
    const size_t n_w = static_cast<size_t>(N) * K;
    const size_t n_out = static_cast<size_t>(M) * ldc;

    /* Scale inputs so TF32 10-bit rounding keeps |gpu - cpu| well under 1e-2
     * even at K=1536 while cosine stays meaningful. */
    const float scale = std::max(0.03f, std::min(0.5f, 1.0f / std::sqrt(static_cast<float>(K))));

    std::vector<float> h_a, h_w, h_b, h_res, h_gam, h_ref, h_gpu;
    fill_random(h_a, n_a, seed, scale);
    fill_random(h_w, n_w, seed ^ 0x9E3779B9u, scale);
    if (use_bias) fill_random(h_b, static_cast<size_t>(N), seed ^ 0xC2B2AE35u, 0.5f);
    if (mode == 2 || mode == 3)
        fill_random(h_res, static_cast<size_t>(M) * ldc, seed ^ 0x1234ABCDu, 0.5f);
    if (use_gamma) {   /* positive scales around 1.0 */
        fill_random(h_gam, static_cast<size_t>(N), seed ^ 0x77AA3311u, 0.5f);
        for (auto& g : h_gam) g = 0.5f + std::fabs(g);
    }

    if (inject_nan) {   /* sprinkle quiet NaNs into A (and bias) to exercise propagation */
        for (int i = 0; i < 7; ++i) {
            const size_t idx = (static_cast<size_t>(seed) * 131u + static_cast<size_t>(i) * 977u) % n_a;
            uint32_t nb = 0x7FC00000u;
            std::memcpy(&h_a[idx], &nb, sizeof(nb));
        }
        if (use_bias) { uint32_t nb = 0x7FC00000u; std::memcpy(&h_b[0], &nb, sizeof(nb)); }
    }

    DevBuf d_a, d_w, d_b, d_res, d_gam, d_out;
    d_a.alloc(n_a);   d_a.upload(h_a);
    d_w.alloc(n_w);   d_w.upload(h_w);
    if (use_bias) { d_b.alloc(static_cast<size_t>(N)); d_b.upload(h_b); } else { d_b.alloc(1); }
    if (mode == 2 || mode == 3) { d_res.alloc(n_out); d_res.upload(h_res); } else { d_res.alloc(1); }
    if (use_gamma) { d_gam.alloc(static_cast<size_t>(N)); d_gam.upload(h_gam); } else { d_gam.alloc(1); }
    d_out.alloc(n_out);   /* poisoned with NaN bits by alloc() */

    GemmSpec g{d_a.ptr, d_w.ptr, use_bias ? d_b.ptr : nullptr,
               (mode == 2 || mode == 3) ? d_res.ptr : nullptr,
               use_gamma ? d_gam.ptr : nullptr, M, N, K, ldc, mode};
    launch_opt(g, d_out.ptr, 0);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "parity: opt kernel launch");

    cpu_reference(h_a, h_w, use_bias ? &h_b : nullptr,
                  (mode == 2 || mode == 3) ? &h_res : nullptr,
                  use_gamma ? &h_gam : nullptr, h_ref, M, N, K, ldc, mode);
    d_out.download(h_gpu);

    double max_abs = 0.0;
    bool nan_mismatch = false;
    size_t nan_count = 0;
    /* Iterate ONLY valid cells (m < M, n < N): when ldc > N the guard columns
     * still hold the alloc poison and are verified separately below -- they
     * must never enter the parity/NaN comparison. */
    for (int m = 0; m < M && !nan_mismatch; ++m) {
        for (int n = 0; n < N; ++n) {
            const size_t i = static_cast<size_t>(m) * ldc + n;
            const float r = h_ref[i], gp = h_gpu[i];
            const bool rn = std::isnan(r), gn = std::isnan(gp);
            if (rn || gn) {
                ++nan_count;
                /* NaN positions must coincide; raw bits compared via uint32_t. */
                if (rn != gn) { nan_mismatch = true; break; }
                uint32_t rb = 0, gb = 0;
                std::memcpy(&rb, &r, sizeof(rb));
                std::memcpy(&gb, &gp, sizeof(gb));
                if (!is_nan_bits(rb) || !is_nan_bits(gb)) { nan_mismatch = true; break; }
                continue;
            }
            const double e = std::fabs(static_cast<double>(r) - static_cast<double>(gp));
            if (e > max_abs) max_abs = e;
        }
    }
    char tag[192];
    std::snprintf(tag, sizeof(tag), "%s M=%d N=%d K=%d ldc=%d mode=%d b=%d g=%d nan=%d",
                  tag_prefix, M, N, K, ldc, mode, use_bias ? 1 : 0, use_gamma ? 1 : 0,
                  inject_nan ? 1 : 0);
    CHECK(!nan_mismatch, tag);
    CHECK(max_abs <= 1e-2, tag);
    const double cos = cosine_sim(h_ref, h_gpu);
    CHECK(cos >= 0.9999, tag);
    if (inject_nan) CHECK(nan_count > 0, tag);

    /* Guard columns (n >= N when ldc > N) must still hold the poison bits. */
    if (ldc > N) {
        bool guard_ok = true;
        for (int m = 0; m < M && guard_ok; ++m) {
            for (int n = N; n < ldc; ++n) {
                uint32_t bits = 0;
                std::memcpy(&bits, &h_gpu[static_cast<size_t>(m) * ldc + n], sizeof(bits));
                if (bits != 0x7FC00000u) { guard_ok = false; break; }
            }
        }
        std::snprintf(tag, sizeof(tag), "%s M=%d N=%d K=%d ldc=%d guard-cols", tag_prefix, M, N, K, ldc);
        CHECK(guard_ok, tag);
    }

    d_a.free(); d_w.free(); d_b.free(); d_res.free(); d_gam.free(); d_out.free();
}

/* ------------------------------------------------------------------ */
/* (a) Parity sweep: all modes x bias/gamma combos on the small/strided */
/* shapes, then ViT shapes at representative modes.                    */
/* ------------------------------------------------------------------ */

static void run_parity_sweep() {
    struct Case { int M, N, K, ldc; };
    const Case small[] = {
        {577, 64, 577, 384},     /* strided ldc > N + odd K            */
        {13, 17, 23, 29},        /* odd non-tile + strided ldc > N      */
        {1, 384, 384, 384},      /* scale-head row                     */
        {1, 1, 384, 1},          /* scale-head scalar                  */
    };
    uint32_t seed = 0xFD250000u;   /* deterministic base seed */
    for (const Case& c : small) {
        for (int mode = 0; mode <= 4; ++mode) {
            run_parity_case(c.M, c.N, c.K, c.ldc, mode, false, false, seed += 0x9E3779B9u, false, "parity");
            run_parity_case(c.M, c.N, c.K, c.ldc, mode, true, false, seed += 0x9E3779B9u, false, "parity");
            run_parity_case(c.M, c.N, c.K, c.ldc, mode, true, true, seed += 0x9E3779B9u, false, "parity");
            run_parity_case(c.M, c.N, c.K, c.ldc, mode, false, true, seed += 0x9E3779B9u, false, "parity");
        }
        /* One NaN-injection case per shape (mode 0 and mode 1: NaN survives). */
        run_parity_case(c.M, c.N, c.K, c.ldc, 0, true, false, seed += 0x9E3779B9u, true, "parity");
        run_parity_case(c.M, c.N, c.K, c.ldc, 1, true, false, seed += 0x9E3779B9u, true, "parity");
    }

    /* ViT shapes: representative modes incl. the two benchmark geometries. */
    const Case vit[] = {
        {1370, 1152, 384, 1152}, {1370, 1536, 384, 1536}, {1370, 384, 1536, 384},
    };
    for (const Case& c : vit) {
        run_parity_case(c.M, c.N, c.K, c.ldc, 0, false, false, seed += 0x9E3779B9u, false, "parity-vit");
        run_parity_case(c.M, c.N, c.K, c.ldc, 1, true, false, seed += 0x9E3779B9u, false, "parity-vit");
        run_parity_case(c.M, c.N, c.K, c.ldc, 2, true, true, seed += 0x9E3779B9u, false, "parity-vit");
    }
}

/* ------------------------------------------------------------------ */
/* (a-exact) Exact small-integer parity: integers in [-3,3] are exactly */
/* representable in TF32 and every partial sum stays an exact FP32     */
/* integer (< 2^24), so ANY lane-mapping bug shows up as diff != 0.0.  */
/* ------------------------------------------------------------------ */

static void run_exact_integer_test() {
    struct Case { int M, N, K; };
    const Case cs[] = { {17, 23, 29}, {64, 64, 16}, {128, 64, 64}, {65, 33, 128} };
    for (const Case& c : cs) {
        std::vector<float> h_a(static_cast<size_t>(c.M) * c.K), h_w(static_cast<size_t>(c.N) * c.K);
        std::vector<float> h_b(static_cast<size_t>(c.N)), h_ref, h_gpu;
        std::mt19937 rng(0xFD25E000u ^ static_cast<uint32_t>(c.M * 73856093u + c.N * 19349663u + c.K));
        for (auto& x : h_a) x = static_cast<float>((rng() % 7) - 3);
        for (auto& x : h_w) x = static_cast<float>((rng() % 7) - 3);
        for (auto& x : h_b) x = static_cast<float>((rng() % 5) - 2);

        DevBuf d_a, d_w, d_b, d_out;
        d_a.alloc(h_a.size()); d_a.upload(h_a);
        d_w.alloc(h_w.size()); d_w.upload(h_w);
        d_b.alloc(h_b.size()); d_b.upload(h_b);
        d_out.alloc(static_cast<size_t>(c.M) * c.N);

        GemmSpec g{d_a.ptr, d_w.ptr, d_b.ptr, nullptr, nullptr, c.M, c.N, c.K, c.N, 0};
        launch_opt(g, d_out.ptr, 0);
        CHECK(cudaDeviceSynchronize() == cudaSuccess, "exact: opt kernel launch");

        cpu_reference(h_a, h_w, &h_b, nullptr, nullptr, h_ref, c.M, c.N, c.K, c.N, 0);
        d_out.download(h_gpu);

        /* Guard against NaN: a stray poison bit would make std::fabs(NaN-x)
         * NaN and std::max(0.0, NaN) silently keep 0.0, masking the failure.
         * std::isnan + explicit flag, never x != NAN. */
        double max_abs = 0.0;
        bool nan_hit = false;
        for (int m = 0; m < c.M && !nan_hit; ++m) {
            for (int n = 0; n < c.N; ++n) {
                const size_t i = static_cast<size_t>(m) * c.N + n;
                if (std::isnan(h_ref[i]) || std::isnan(h_gpu[i])) { nan_hit = true; break; }
                max_abs = std::max(max_abs, std::fabs(static_cast<double>(h_ref[i]) - h_gpu[i]));
            }
        }
        char tag[128];
        std::snprintf(tag, sizeof(tag), "exact-int M=%d N=%d K=%d", c.M, c.N, c.K);
        CHECK(!nan_hit, tag);
        CHECK(max_abs == 0.0, tag);   /* EXACT zero: proves fragment mapping */

        d_a.free(); d_w.free(); d_b.free(); d_out.free();
    }
}

/* ------------------------------------------------------------------ */
/* (c) CUDA Graph capture & replay with poisoned outputs.              */
/* ------------------------------------------------------------------ */

static void run_graph_test() {
    const int M = 131, N = 97, K = 64;
    const size_t n_a = static_cast<size_t>(M) * K;
    const size_t n_w = static_cast<size_t>(N) * K;
    const size_t n_out = static_cast<size_t>(M) * N;

    std::vector<float> h_a, h_w, h_b;
    fill_random(h_a, n_a, 0xFD1725Bu, 0.125f);
    fill_random(h_w, n_w, 0xA5A5F00Du, 0.125f);
    fill_random(h_b, static_cast<size_t>(N), 0x5EED1234u, 0.5f);

    DevBuf d_a, d_w, d_b, d_out_eager, d_out_graph;
    d_a.alloc(n_a);   d_a.upload(h_a);
    d_w.alloc(n_w);   d_w.upload(h_w);
    d_b.alloc(static_cast<size_t>(N)); d_b.upload(h_b);

    GemmSpec a{d_a.ptr, d_w.ptr, d_b.ptr, nullptr, nullptr, M, N, K, N, 1};

    /* Eager reference result. */
    d_out_eager.alloc(n_out);
    GemmSpec ae = a;
    launch_opt(ae, d_out_eager.ptr, 0);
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
    GemmSpec ac = a;
    CHECK(cudaStreamBeginCapture(cap, cudaStreamCaptureModeThreadLocal) == cudaSuccess,
          "graph: begin capture");
    launch_opt(ac, d_out_graph.ptr, cap);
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
    d_a.free(); d_w.free(); d_b.free(); d_out_eager.free(); d_out_graph.free();
}

/* ------------------------------------------------------------------ */
/* (d) Interleaved ABBA benchmark + VRAM leak check.                   */
/* ------------------------------------------------------------------ */

struct BenchCase {
    const char* name;
    int M, N, K, ldc, mode;
    DevBuf a, w, b, res, gam, out_opt, out_ref;
    GemmSpec g_opt, g_ref;
};

static bool bench_case_init(BenchCase& c, const char* name, int M, int N, int K, int mode) {
    c.name = name; c.M = M; c.N = N; c.K = K; c.ldc = N; c.mode = mode;
    const float scale = 1.0f / std::sqrt(static_cast<float>(K));

    std::vector<float> h_a, h_w, h_b, h_res, h_gam;
    fill_random(h_a, static_cast<size_t>(M) * K, static_cast<uint32_t>(M * 7919 + K), scale);
    fill_random(h_w, static_cast<size_t>(N) * K, static_cast<uint32_t>(K * 104729 + N), scale);
    fill_random(h_b, static_cast<size_t>(N), static_cast<uint32_t>(N * 15485863u), 0.5f);
    if (mode == 2) {
        fill_random(h_res, static_cast<size_t>(M) * N, static_cast<uint32_t>(M * 2654435761u), 0.5f);
        fill_random(h_gam, static_cast<size_t>(N), static_cast<uint32_t>(N * 40503u), 0.5f);
        for (auto& g : h_gam) g = 0.5f + std::fabs(g);
    }

    c.a.alloc(static_cast<size_t>(M) * K);   c.a.upload(h_a);
    c.w.alloc(static_cast<size_t>(N) * K);   c.w.upload(h_w);
    c.b.alloc(static_cast<size_t>(N));       c.b.upload(h_b);
    if (mode == 2) { c.res.alloc(static_cast<size_t>(M) * N); c.res.upload(h_res);
                     c.gam.alloc(static_cast<size_t>(N));     c.gam.upload(h_gam); }
    else           { c.res.alloc(1); c.gam.alloc(1); }
    c.out_opt.alloc(static_cast<size_t>(M) * N);
    c.out_ref.alloc(static_cast<size_t>(M) * N);

    c.g_opt = {c.a.ptr, c.w.ptr, c.b.ptr, (mode == 2) ? c.res.ptr : nullptr,
               (mode == 2) ? c.gam.ptr : nullptr, M, N, K, c.ldc, mode};
    c.g_ref = c.g_opt;
    return c.a.ptr && c.w.ptr && c.b.ptr && c.out_opt.ptr && c.out_ref.ptr;
}

static void bench_case_free(BenchCase& c) {
    c.a.free(); c.w.free(); c.b.free(); c.res.free(); c.gam.free();
    c.out_opt.free(); c.out_ref.free();
}

static float time_calls(const GemmSpec& g, float* Cdev,
                        void (*launch)(const GemmSpec&, float*, cudaStream_t), int reps) {
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0, 0);
    for (int r = 0; r < reps; ++r) launch(g, Cdev, 0);
    cudaEventRecord(e1, 0);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return ms / static_cast<float>(reps);
}

static void run_benchmark() {
    BenchCase A{}, B{};
    CHECK(bench_case_init(A, "A 1370x1536x384 mode=1", 1370, 1536, 384, 1), "bench: alloc A");
    CHECK(bench_case_init(B, "B 1370x384x1536 mode=2", 1370, 384, 1536, 2), "bench: alloc B");
    if (!A.a.ptr || !B.a.ptr) { bench_case_free(A); bench_case_free(B); return; }

    const int reps = 8;
    const int rounds = 5;

    /* ONE warm-up cycle before any timing / cudaMemGetInfo assertion. */
    launch_opt(A.g_opt, A.out_opt.ptr, 0); launch_ref(A.g_ref, A.out_ref.ptr, 0);
    launch_opt(B.g_opt, B.out_opt.ptr, 0); launch_ref(B.g_ref, B.out_ref.ptr, 0);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "bench: warm-up sync");

    float bestA_opt = 1e30f, bestA_ref = 1e30f, bestB_opt = 1e30f, bestB_ref = 1e30f;

    /* Interleaved ABBA: opt(A), ref(A), ref(B), opt(B) per round so any
     * clock/thermal drift hits both kernels of a pair equally. */
    for (int r = 0; r < rounds; ++r) {
        const float tAo = time_calls(A.g_opt, A.out_opt.ptr, launch_opt, reps);
        const float tAr = time_calls(A.g_ref, A.out_ref.ptr, launch_ref, reps);
        const float tBr = time_calls(B.g_ref, B.out_ref.ptr, launch_ref, reps);
        const float tBo = time_calls(B.g_opt, B.out_opt.ptr, launch_opt, reps);
        bestA_opt = std::min(bestA_opt, tAo); bestA_ref = std::min(bestA_ref, tAr);
        bestB_opt = std::min(bestB_opt, tBo); bestB_ref = std::min(bestB_ref, tBr);
    }

    const double spA = static_cast<double>(bestA_ref) / static_cast<double>(bestA_opt);
    const double spB = static_cast<double>(bestB_ref) / static_cast<double>(bestB_opt);
    std::printf("ABBA bench A (%s): ref %.3f ms vs TF32 %.3f ms -> speedup %.2fx\n",
                A.name, bestA_ref, bestA_opt, spA);
    std::printf("ABBA bench B (%s): ref %.3f ms vs TF32 %.3f ms -> speedup %.2fx\n",
                B.name, bestB_ref, bestB_opt, spB);
    CHECK(spA >= 1.80, "bench: speedup A >= 1.80x");
    CHECK(spB >= 1.80, "bench: speedup B >= 1.80x");

    /* Sanity: the TF32 kernel must agree with the CPU reference on the bench
     * shapes too (TF32 input rounding covered by the 1e-2 / cosine bounds). */
    launch_opt(A.g_opt, A.out_opt.ptr, 0);
    launch_opt(B.g_opt, B.out_opt.ptr, 0);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "bench: final sync");
    {
        std::vector<float> h_a, h_w, h_b, h_res, h_gam, h_ref, h_gpu;
        fill_random(h_a, static_cast<size_t>(A.M) * A.K, static_cast<uint32_t>(A.M * 7919 + A.K),
                    1.0f / std::sqrt(static_cast<float>(A.K)));
        fill_random(h_w, static_cast<size_t>(A.N) * A.K, static_cast<uint32_t>(A.K * 104729 + A.N),
                    1.0f / std::sqrt(static_cast<float>(A.K)));
        fill_random(h_b, static_cast<size_t>(A.N), static_cast<uint32_t>(A.N * 15485863u), 0.5f);
        cpu_reference(h_a, h_w, &h_b, nullptr, nullptr, h_ref, A.M, A.N, A.K, A.ldc, A.mode);
        A.out_opt.download(h_gpu);
        double maxd = 0.0;
        for (size_t i = 0; i < h_gpu.size(); ++i)
            maxd = std::max(maxd, std::fabs(static_cast<double>(h_ref[i]) - h_gpu[i]));
        CHECK(maxd <= 1e-2, "bench: A TF32-vs-CPU parity");
        CHECK(cosine_sim(h_ref, h_gpu) >= 0.9999, "bench: A cosine");

        fill_random(h_a, static_cast<size_t>(B.M) * B.K, static_cast<uint32_t>(B.M * 7919 + B.K),
                    1.0f / std::sqrt(static_cast<float>(B.K)));
        fill_random(h_w, static_cast<size_t>(B.N) * B.K, static_cast<uint32_t>(B.K * 104729 + B.N),
                    1.0f / std::sqrt(static_cast<float>(B.K)));
        fill_random(h_b, static_cast<size_t>(B.N), static_cast<uint32_t>(B.N * 15485863u), 0.5f);
        fill_random(h_res, static_cast<size_t>(B.M) * B.N, static_cast<uint32_t>(B.M * 2654435761u), 0.5f);
        fill_random(h_gam, static_cast<size_t>(B.N), static_cast<uint32_t>(B.N * 40503u), 0.5f);
        for (auto& g : h_gam) g = 0.5f + std::fabs(g);
        cpu_reference(h_a, h_w, &h_b, &h_res, &h_gam, h_ref, B.M, B.N, B.K, B.ldc, B.mode);
        B.out_opt.download(h_gpu);
        maxd = 0.0;
        for (size_t i = 0; i < h_gpu.size(); ++i)
            maxd = std::max(maxd, std::fabs(static_cast<double>(h_ref[i]) - h_gpu[i]));
        CHECK(maxd <= 1e-2, "bench: B TF32-vs-CPU parity");
        CHECK(cosine_sim(h_ref, h_gpu) >= 0.9999, "bench: B cosine");
    }

    /* 0 B VRAM leak: free-memory delta == 0 across 3 repeated cycles after the
     * warm-up above (no allocations happen inside the cycles). */
    size_t free0 = 0, total0 = 0;
    CHECK(cudaMemGetInfo(&free0, &total0) == cudaSuccess, "bench: memgetinfo base");
    bool leak_ok = true;
    for (int cyc = 0; cyc < 3 && leak_ok; ++cyc) {
        launch_opt(A.g_opt, A.out_opt.ptr, 0); launch_ref(A.g_ref, A.out_ref.ptr, 0);
        launch_opt(B.g_opt, B.out_opt.ptr, 0); launch_ref(B.g_ref, B.out_ref.ptr, 0);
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
    std::printf("== FD-W25q TF32 Tensor-Core k_gemm verification ==\n");
    run_parity_sweep();
    std::printf("   parity sweep done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_exact_integer_test();
    std::printf("   exact-integer test done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_graph_test();
    std::printf("   graph capture/replay done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_benchmark();
    std::printf("   benchmark done (fail=%d pass=%d)\n", g_fail, g_pass);
    if (g_fail == 0) std::printf("ALL PASS (%d checks)\n", g_pass);
    else std::printf("FAILURES: %d (passes: %d)\n", g_fail, g_pass);
    return (g_fail == 0) ? 0 : 1;
}