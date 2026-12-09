/*
 * Ferrite-DiT Wave FD-W26d — standalone verification & ABBA benchmark for the
 * fused Multi-Head FlashAttention-2 kernel k_moge2_flash_attn inside
 * fdit_depth_moge2.cu vs the VERBATIM pre-FD-W26d 19-kernel sequence
 * (fdit_w26d_attn_ref_launch: k_split_qkv + 6 heads x [Q@K^T GEMM +
 * k_softmax + P@V GEMM]).
 *
 *   a) Numerical parity vs an independent naive FP32 CPU reference across
 *      T = 1, 15, 17, 64, 577, 1370 (kDim = 384, kHeads = 6, kHeadDim = 64):
 *      max_abs_diff <= 1e-3 and cosine >= 0.999999 for TF32 random fill,
 *      <= 5e-3 / 0.99999 for extreme logit ranges [-20, +20] (Q scaled x16)
 *      to stress online-softmax numerical stability (m/l rescaling guards),
 *      plus an exact-TF32 sweep (lossless cvt.rna.tf32.f32 inputs at
 *      T = 1, 15, 33, 64, 137) at <= 5e-4 / 0.999999 and a power-of-two
 *      uniform-attention lossless proof (Q = 0 -> P = 1/T exact) at
 *      <= 1e-6 for T = 1, 4, 16, 32, 64.
 *   b) NaN propagation subtest: quiet NaNs injected into Q rows must land in
 *      exactly the matching att rows (std::isnan + uint32_t bit inspection,
 *      never x != NAN); every other row stays finite (no cross-row leak).
 *   c) CUDA Graph capture & replay on a DEDICATED non-blocking stream with a
 *      poisoned output buffer (bit-exact vs eager launch; poison verified
 *      present before replay).
 *   d) Interleaved ABBA GPU latency vs the VERBATIM 19-kernel ref at
 *      T = 577 and T = 1370: speedup >= 2.00x on BOTH and 0 B VRAM leak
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

extern "C" void fdit_w26d_attn_opt_launch(const float* qkv, float* att, int T,
                                          cudaStream_t st);
extern "C" void fdit_w26d_attn_ref_launch(const float* qkv, float* qh, float* kh,
                                          float* vh, float* sc, float* att, int T,
                                          cudaStream_t st);

static int g_fail = 0;
static int g_pass = 0;

#define CHECK(cond, msg) do { \
    if (cond) { ++g_pass; } \
    else { ++g_fail; std::printf("FAIL: %s (line %d)\n", (msg), __LINE__); } \
} while (0)

/* ------------------------------------------------------------------ */
/* Constants mirroring fdit_depth_moge2.cu.                           */
/* ------------------------------------------------------------------ */

static constexpr int kDim     = 384;   /* ViT embed dim            */
static constexpr int kHeads   = 6;     /* attention heads          */
static constexpr int kHeadDim = 64;    /* dims per head            */
static constexpr int kQkvStride = 3 * kDim;   /* 1152 floats / row */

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
         * already asserted strictly by the caller's nan check; here we only
         * need the cosine over the finite pairs. */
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
/* Naive FP32 CPU reference: att[t, h*64+d] = softmax(Q[t,h,:] @       */
/* K[:,h,:]^T * 1/8) @ V[:,h,:]. Double accumulation for stability.    */
/* ------------------------------------------------------------------ */

static void cpu_reference(const std::vector<float>& qkv, std::vector<float>& out, int T) {
    out.assign(static_cast<size_t>(T) * kDim, 0.0f);
    std::vector<double> scores(T);
    for (int h = 0; h < kHeads; ++h) {
        for (int t = 0; t < T; ++t) {
            const float* qp = &qkv[static_cast<size_t>(t) * kQkvStride + h * kHeadDim];
            double mx = -1e300;
            for (int j = 0; j < T; ++j) {
                const float* kp = &qkv[static_cast<size_t>(j) * kQkvStride + kDim + h * kHeadDim];
                double dot = 0.0;
                for (int d = 0; d < kHeadDim; ++d) dot += static_cast<double>(qp[d]) * kp[d];
                scores[j] = dot * 0.125;               /* 1 / sqrt(64) */
                if (scores[j] > mx) mx = scores[j];
            }
            double sum = 0.0;
            for (int j = 0; j < T; ++j) { scores[j] = std::exp(scores[j] - mx); sum += scores[j]; }
            const double inv = 1.0 / sum;
            for (int d = 0; d < kHeadDim; ++d) {
                double acc = 0.0;
                for (int j = 0; j < T; ++j)
                    acc += scores[j] * static_cast<double>(qkv[static_cast<size_t>(j) * kQkvStride + 2 * kDim + h * kHeadDim + d]);
                out[static_cast<size_t>(t) * kDim + h * kHeadDim + d] = static_cast<float>(acc * inv);
            }
        }
    }
}

/* Build a qkv host buffer from independent Q/K/V fills with per-part scale. */
static void build_qkv(std::vector<float>& qkv, int T, uint32_t seed,
                      float q_scale, float kv_scale) {
    qkv.assign(static_cast<size_t>(T) * kQkvStride, 0.0f);
    std::vector<float> q, k, v;
    fill_random(q, static_cast<size_t>(T) * kDim, seed, q_scale);
    fill_random(k, static_cast<size_t>(T) * kDim, seed ^ 0xA5A5F00Du, kv_scale);
    fill_random(v, static_cast<size_t>(T) * kDim, seed ^ 0x5EED1234u, kv_scale);
    for (int t = 0; t < T; ++t) {
        std::memcpy(&qkv[static_cast<size_t>(t) * kQkvStride], &q[static_cast<size_t>(t) * kDim],
                    static_cast<size_t>(kDim) * sizeof(float));
        std::memcpy(&qkv[static_cast<size_t>(t) * kQkvStride + kDim], &k[static_cast<size_t>(t) * kDim],
                    static_cast<size_t>(kDim) * sizeof(float));
        std::memcpy(&qkv[static_cast<size_t>(t) * kQkvStride + 2 * kDim], &v[static_cast<size_t>(t) * kDim],
                    static_cast<size_t>(kDim) * sizeof(float));
    }
}

/* Parity of one shape against the CPU reference with explicit tolerances.
 * TF32 Tensor-Core inputs carry ~2^-11 relative rounding, so the random-fill
 * sweeps use looser bounds than the exact-TF32 sweep below. */
static void parity_case(int T, float q_scale, double tol_abs, double tol_cos,
                        const char* tag) {
    std::vector<float> h_qkv, h_ref, h_gpu;
    build_qkv(h_qkv, T, static_cast<uint32_t>(T * 7919 + 17), q_scale, 1.0f);

    DevBuf d_qkv, d_att;
    d_qkv.alloc(h_qkv.size());          /* bytes = count * sizeof(float) */
    d_qkv.upload(h_qkv);
    d_att.alloc(static_cast<size_t>(T) * kDim);   /* alloc() poisons NaN */

    fdit_w26d_attn_opt_launch(d_qkv.ptr, d_att.ptr, T, 0);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, tag);

    cpu_reference(h_qkv, h_ref, T);
    d_att.download(h_gpu);

    double max_abs = 0.0;
    bool nan_hit = false;
    for (size_t i = 0; i < h_gpu.size() && !nan_hit; ++i) {
        if (std::isnan(h_ref[i]) || std::isnan(h_gpu[i])) { nan_hit = true; break; }
        max_abs = std::max(max_abs, std::fabs(static_cast<double>(h_ref[i]) - h_gpu[i]));
    }
    char msg[160];
    std::snprintf(msg, sizeof(msg), "%s T=%d: no NaN", tag, T);
    CHECK(!nan_hit, msg);
    std::snprintf(msg, sizeof(msg), "%s T=%d: max_abs_diff <= %g (%g)", tag, T, tol_abs, max_abs);
    CHECK(max_abs <= tol_abs, msg);
    std::snprintf(msg, sizeof(msg), "%s T=%d: cosine >= %g", tag, T, tol_cos);
    CHECK(cosine_sim(h_ref, h_gpu) >= tol_cos, msg);

    d_qkv.free(); d_att.free();
}

/* Exact-TF32 parity: Q/K/V drawn from {-1.0, -0.5, 0.0, 0.5, 1.0} where
 * cvt.rna.tf32.f32 is LOSSLESS, so S = Q@K^T is bit-exact vs the FP64 CPU
 * reference. Even then expf(S-m) is NOT a power of two in general, so
 * cvt_tf32(P) introduces ~2^-11 (~5e-4) rounding on the P@V MMA inputs --
 * proving online-softmax + shuffle-repack correctness to <= 5e-4. */
static void fill_exact_tf32(std::vector<float>& v, size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    v.assign(n, 0.0f);
    /* static_cast<int> BEFORE the subtraction: (rng() % 5u) - 2 would be
     * UNSIGNED uint32 arithmetic (0u - 2 == 4294967294u -> +2.15e9 overflow). */
    for (auto& x : v) x = 0.5f * static_cast<float>(static_cast<int>(rng() % 5u) - 2);  /* {-1,-.5,0,.5,1} */
}

static void parity_case_exact_tf32(int T) {
    std::vector<float> h_qkv, h_ref, h_gpu;
    h_qkv.assign(static_cast<size_t>(T) * kQkvStride, 0.0f);
    std::vector<float> q, k, v;
    fill_exact_tf32(q, static_cast<size_t>(T) * kDim, 0xFA117u);
    fill_exact_tf32(k, static_cast<size_t>(T) * kDim, 0xFA118u);
    fill_exact_tf32(v, static_cast<size_t>(T) * kDim, 0xFA119u);
    for (int t = 0; t < T; ++t) {
        std::memcpy(&h_qkv[static_cast<size_t>(t) * kQkvStride], &q[static_cast<size_t>(t) * kDim],
                    static_cast<size_t>(kDim) * sizeof(float));
        std::memcpy(&h_qkv[static_cast<size_t>(t) * kQkvStride + kDim], &k[static_cast<size_t>(t) * kDim],
                    static_cast<size_t>(kDim) * sizeof(float));
        std::memcpy(&h_qkv[static_cast<size_t>(t) * kQkvStride + 2 * kDim], &v[static_cast<size_t>(t) * kDim],
                    static_cast<size_t>(kDim) * sizeof(float));
    }

    DevBuf d_qkv, d_att;
    d_qkv.alloc(h_qkv.size());
    d_qkv.upload(h_qkv);
    d_att.alloc(static_cast<size_t>(T) * kDim);

    fdit_w26d_attn_opt_launch(d_qkv.ptr, d_att.ptr, T, 0);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "exact-tf32: launch");

    cpu_reference(h_qkv, h_ref, T);
    d_att.download(h_gpu);

    double max_abs = 0.0;
    bool nan_hit = false;
    for (size_t i = 0; i < h_gpu.size() && !nan_hit; ++i) {
        if (std::isnan(h_ref[i]) || std::isnan(h_gpu[i])) { nan_hit = true; break; }
        max_abs = std::max(max_abs, std::fabs(static_cast<double>(h_ref[i]) - h_gpu[i]));
    }
    char msg[160];
    std::snprintf(msg, sizeof(msg), "exact-tf32 T=%d: no NaN", T);
    CHECK(!nan_hit, msg);
    std::snprintf(msg, sizeof(msg), "exact-tf32 T=%d: max_abs_diff <= 5e-4 (%g)", T, max_abs);
    CHECK(max_abs <= 5e-4, msg);
    std::snprintf(msg, sizeof(msg), "exact-tf32 T=%d: cosine >= 0.999999", T);
    CHECK(cosine_sim(h_ref, h_gpu) >= 0.999999, msg);

    d_qkv.free(); d_att.free();
}

/* Power-of-two uniform-attention lossless proof: Q = 0 makes every score
 * exactly 0, so P = expf(0 - 0) / T = 1/T is an EXACT power-of-two at
 * T in {1, 4, 16, 32, 64} and cvt_tf32(P) rounds NOTHING; with exact
 * half-int V the whole pipeline is 0-rounding -> max_abs <= 1e-6. */
static void parity_case_power_of_two(int T) {
    std::vector<float> h_qkv(static_cast<size_t>(T) * kQkvStride, 0.0f); /* Q = 0 */
    std::vector<float> k, v;
    fill_exact_tf32(k, static_cast<size_t>(T) * kDim, 0xFA2C4u);
    fill_exact_tf32(v, static_cast<size_t>(T) * kDim, 0xFA2C5u);
    for (int t = 0; t < T; ++t) {
        std::memcpy(&h_qkv[static_cast<size_t>(t) * kQkvStride + kDim], &k[static_cast<size_t>(t) * kDim],
                    static_cast<size_t>(kDim) * sizeof(float));
        std::memcpy(&h_qkv[static_cast<size_t>(t) * kQkvStride + 2 * kDim], &v[static_cast<size_t>(t) * kDim],
                    static_cast<size_t>(kDim) * sizeof(float));
    }

    std::vector<float> h_ref, h_gpu;
    DevBuf d_qkv, d_att;
    d_qkv.alloc(h_qkv.size());
    d_qkv.upload(h_qkv);
    d_att.alloc(static_cast<size_t>(T) * kDim);

    fdit_w26d_attn_opt_launch(d_qkv.ptr, d_att.ptr, T, 0);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "pow2: launch");

    cpu_reference(h_qkv, h_ref, T);
    d_att.download(h_gpu);

    double max_abs = 0.0;
    bool nan_hit = false;
    for (size_t i = 0; i < h_gpu.size() && !nan_hit; ++i) {
        if (std::isnan(h_ref[i]) || std::isnan(h_gpu[i])) { nan_hit = true; break; }
        max_abs = std::max(max_abs, std::fabs(static_cast<double>(h_ref[i]) - h_gpu[i]));
    }
    char msg[160];
    std::snprintf(msg, sizeof(msg), "pow2 T=%d: no NaN", T);
    CHECK(!nan_hit, msg);
    std::snprintf(msg, sizeof(msg), "pow2 T=%d: max_abs_diff <= 1e-6 (%g)", T, max_abs);
    CHECK(max_abs <= 1e-6, msg);
    std::snprintf(msg, sizeof(msg), "pow2 T=%d: cosine >= 0.9999999", T);
    CHECK(cosine_sim(h_ref, h_gpu) >= 0.9999999, msg);

    d_qkv.free(); d_att.free();
}

/* ------------------------------------------------------------------ */
/* (a) Parity sweep incl. extreme logit range [-20, +20].              */
/* ------------------------------------------------------------------ */

static void run_parity_sweep() {
    const int Ts[] = {1, 15, 17, 64, 577, 1370};
    /* TF32 random fill: ~2^-11 input rounding on Q/K/V -> 1e-3 / 0.999999. */
    for (int T : Ts) parity_case(T, 1.0f, 1e-3, 0.999999, "parity");
    /* Extreme logits: Q x16 pushes scaled dot products into ~[-20, +20],
     * stressing the online-softmax rescaling guards (5e-3 / 0.99999). */
    for (int T : Ts) parity_case(T, 16.0f, 5e-3, 0.99999, "extreme-logits");
    /* Exact-TF32 sweep: lossless cvt.rna.tf32.f32 inputs prove the
     * online-softmax + shuffle-repack pipeline to <= 5e-4 (expf/cvt_tf32(P)
     * rounding only). */
    const int Ts_exact[] = {1, 15, 33, 64, 137};
    for (int T : Ts_exact) parity_case_exact_tf32(T);
    /* Power-of-two uniform attention (Q = 0): P = 1/T is an exact
     * power-of-two -> cvt_tf32 rounds NOTHING -> 0-rounding proof <= 1e-6. */
    const int Ts_pow2[] = {1, 4, 16, 32, 64};
    for (int T : Ts_pow2) parity_case_power_of_two(T);
}

/* ------------------------------------------------------------------ */
/* (b) NaN propagation: quiet NaNs injected into Q rows must land in   */
/* exactly the matching att rows; every other row stays finite.        */
/* ------------------------------------------------------------------ */

static void run_nan_propagation_test() {
    const int T = 70;   /* crosses the 16-row tile boundary */
    std::vector<float> h_qkv, h_gpu;
    build_qkv(h_qkv, T, 0xFD26D00Du, 1.0f, 1.0f);

    const int nan_rows[] = {1, 40, 69};
    uint32_t nb = 0x7FC00000u;
    /* Inject into ALL kHeads heads of each nan_row: a NaN in ANY head's Q
     * dims taints that head's whole output slice for the row. */
    for (int t : nan_rows)
        for (int hh = 0; hh < kHeads; ++hh)
            std::memcpy(&h_qkv[static_cast<size_t>(t) * kQkvStride + hh * kHeadDim
                               + ((t * 7 + hh * 11) % kHeadDim)], &nb, sizeof(nb));

    DevBuf d_qkv, d_att;
    d_qkv.alloc(h_qkv.size()); d_qkv.upload(h_qkv);
    d_att.alloc(static_cast<size_t>(T) * kDim);

    fdit_w26d_attn_opt_launch(d_qkv.ptr, d_att.ptr, T, 0);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "nan: opt kernel launch");
    d_att.download(h_gpu);

    bool rows_ok = true, bits_ok = true;
    for (int t = 0; t < T && rows_ok; ++t) {
        bool expect_nan = false;
        for (int tr : nan_rows) if (tr == t) expect_nan = true;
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
    CHECK(rows_ok, "nan: NaN rows coincide exactly with injected Q rows");
    CHECK(bits_ok, "nan: NaN payloads verified via uint32_t bits");

    d_qkv.free(); d_att.free();

    /* Head isolation: NaN injected into ONLY head 2 of row 5 must taint ONLY
     * att[5, 2*64 .. 3*64); heads 0,1,3,4,5 of row 5 stay finite and every
     * other row stays finite (no cross-head / cross-row contamination). */
    build_qkv(h_qkv, T, 0xFD26D00Du, 1.0f, 1.0f);
    std::memcpy(&h_qkv[static_cast<size_t>(5) * kQkvStride + 2 * kHeadDim + 3], &nb, sizeof(nb));

    DevBuf d_qkv2, d_att2;
    d_qkv2.alloc(h_qkv.size()); d_qkv2.upload(h_qkv);
    d_att2.alloc(static_cast<size_t>(T) * kDim);

    fdit_w26d_attn_opt_launch(d_qkv2.ptr, d_att2.ptr, T, 0);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "nan-isolation: opt kernel launch");
    d_att2.download(h_gpu);

    bool iso_ok = true;
    for (int t = 0; t < T && iso_ok; ++t)
        for (int c = 0; c < kDim && iso_ok; ++c) {
            const float v = h_gpu[static_cast<size_t>(t) * kDim + c];
            const bool expect_nan = (t == 5) && (c >= 2 * kHeadDim) && (c < 3 * kHeadDim);
            if (expect_nan) {
                if (!std::isnan(v)) { iso_ok = false; break; }
                uint32_t vb = 0;
                std::memcpy(&vb, &v, sizeof(vb));
                if (!is_nan_bits(vb)) { iso_ok = false; break; }
            } else if (std::isnan(v)) { iso_ok = false; }
        }
    CHECK(iso_ok, "nan-isolation: only head 2 of row 5 is NaN (uint32_t bits)");

    d_qkv2.free(); d_att2.free();
}

/* ------------------------------------------------------------------ */
/* (c) CUDA Graph capture & replay with poisoned outputs.              */
/* ------------------------------------------------------------------ */

static void run_graph_test() {
    const int T = 137;   /* non-multiple of 16: exercises bound checks */
    std::vector<float> h_qkv;
    build_qkv(h_qkv, T, 0xFD1725Bu, 1.0f, 1.0f);

    const size_t n_out = static_cast<size_t>(T) * kDim;

    DevBuf d_qkv, d_out_eager, d_out_graph;
    d_qkv.alloc(h_qkv.size()); d_qkv.upload(h_qkv);

    /* Eager reference result. */
    d_out_eager.alloc(n_out);
    fdit_w26d_attn_opt_launch(d_qkv.ptr, d_out_eager.ptr, T, 0);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "graph: eager launch");

    /* Poison the graph output buffer with distinct bits BEFORE capture & replay. */
    d_out_graph.alloc(n_out);   /* alloc() poisons with 0x7FC00000 (NaN) */
    std::vector<uint32_t> poison(n_out, 0x7FC0DEADu);
    CHECK(cudaMemcpy(d_out_graph.ptr, poison.data(), n_out * sizeof(uint32_t),
                     cudaMemcpyHostToDevice) == cudaSuccess, "graph: poison write");

    /* Capture the flash-attention launch into a graph on a DEDICATED stream:
     * the legacy default stream (0) cannot be captured -- BeginCapture(0)
     * fails and would leave `graph` null (instantiate(nullptr) crashes). */
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cudaStream_t cap = nullptr;
    CHECK(cudaStreamCreateWithFlags(&cap, cudaStreamNonBlocking) == cudaSuccess && cap != nullptr,
          "graph: create capture stream");
    CHECK(cudaStreamBeginCapture(cap, cudaStreamCaptureModeThreadLocal) == cudaSuccess,
          "graph: begin capture");
    fdit_w26d_attn_opt_launch(d_qkv.ptr, d_out_graph.ptr, T, cap);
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
    d_qkv.free(); d_out_eager.free(); d_out_graph.free();
}

/* ------------------------------------------------------------------ */
/* (d) Interleaved ABBA benchmark + VRAM leak check.                   */
/* ------------------------------------------------------------------ */

struct BenchCase {
    const char* name;
    int T;
    DevBuf qkv, qh, kh, vh, sc, out_opt, out_ref;
};

static bool bench_case_init(BenchCase& c, const char* name, int T) {
    c.name = name; c.T = T;
    std::vector<float> h_qkv;
    build_qkv(h_qkv, T, static_cast<uint32_t>(T * 104729 + 5), 1.0f, 1.0f);

    c.qkv.alloc(h_qkv.size());            c.qkv.upload(h_qkv);
    c.qh.alloc(static_cast<size_t>(T) * kDim);
    c.kh.alloc(static_cast<size_t>(T) * kDim);
    c.vh.alloc(static_cast<size_t>(T) * kDim);
    c.sc.alloc(static_cast<size_t>(T) * T);
    c.out_opt.alloc(static_cast<size_t>(T) * kDim);
    c.out_ref.alloc(static_cast<size_t>(T) * kDim);
    return c.qkv.ptr && c.qh.ptr && c.kh.ptr && c.vh.ptr && c.sc.ptr &&
           c.out_opt.ptr && c.out_ref.ptr;
}

static void bench_case_free(BenchCase& c) {
    c.qkv.free(); c.qh.free(); c.kh.free(); c.vh.free(); c.sc.free();
    c.out_opt.free(); c.out_ref.free();
}

static void bench_launch_opt(const BenchCase& c) {
    fdit_w26d_attn_opt_launch(c.qkv.ptr, c.out_opt.ptr, c.T, 0);
}
static void bench_launch_ref(const BenchCase& c) {
    fdit_w26d_attn_ref_launch(c.qkv.ptr, c.qh.ptr, c.kh.ptr, c.vh.ptr,
                              c.sc.ptr, c.out_ref.ptr, c.T, 0);
}

static void run_benchmark() {
    BenchCase A, B;   /* A: T=577, B: T=1370 */
    CHECK(bench_case_init(A, "T=577", 577),  "bench: init A");
    CHECK(bench_case_init(B, "T=1370", 1370), "bench: init B");
    if (!A.qkv.ptr || !B.qkv.ptr) { bench_case_free(A); bench_case_free(B); return; }

    const int ITERS = 50;
    const int ROUNDS = 7;

    /* One warm-up cycle for BOTH paths before any timing or leak check. */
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
    std::printf("ABBA bench A (%s): ref %.3f ms vs flash %.3f ms -> speedup %.2fx\n",
                A.name, bestA_ref, bestA_opt, spA);
    std::printf("ABBA bench B (%s): ref %.3f ms vs flash %.3f ms -> speedup %.2fx\n",
                B.name, bestB_ref, bestB_opt, spB);
    CHECK(spA >= 2.00, "bench: speedup A >= 2.00x");
    CHECK(spB >= 2.00, "bench: speedup B >= 2.00x");

    /* Sanity: the fused kernel must agree with the CPU reference on the bench
     * shapes too (TF32 random-fill bounds: 1e-3 / cosine 0.999999). */
    bench_launch_opt(A); bench_launch_opt(B);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "bench: final sync");
    {
        std::vector<float> h_qkv, h_ref, h_gpu;
        build_qkv(h_qkv, A.T, static_cast<uint32_t>(A.T * 104729 + 5), 1.0f, 1.0f);
        cpu_reference(h_qkv, h_ref, A.T);
        A.out_opt.download(h_gpu);
        double maxd = 0.0;
        bool nan_hit = false;
        for (size_t i = 0; i < h_gpu.size() && !nan_hit; ++i) {
            if (std::isnan(h_ref[i]) || std::isnan(h_gpu[i])) { nan_hit = true; break; }
            maxd = std::max(maxd, std::fabs(static_cast<double>(h_ref[i]) - h_gpu[i]));
        }
        CHECK(!nan_hit, "bench: A no-NaN parity");
        CHECK(maxd <= 1e-3, "bench: A flash-vs-CPU parity");
        CHECK(cosine_sim(h_ref, h_gpu) >= 0.999999, "bench: A cosine");

        build_qkv(h_qkv, B.T, static_cast<uint32_t>(B.T * 104729 + 5), 1.0f, 1.0f);
        cpu_reference(h_qkv, h_ref, B.T);
        B.out_opt.download(h_gpu);
        maxd = 0.0; nan_hit = false;
        for (size_t i = 0; i < h_gpu.size() && !nan_hit; ++i) {
            if (std::isnan(h_ref[i]) || std::isnan(h_gpu[i])) { nan_hit = true; break; }
            maxd = std::max(maxd, std::fabs(static_cast<double>(h_ref[i]) - h_gpu[i]));
        }
        CHECK(!nan_hit, "bench: B no-NaN parity");
        CHECK(maxd <= 1e-3, "bench: B flash-vs-CPU parity");
        CHECK(cosine_sim(h_ref, h_gpu) >= 0.999999, "bench: B cosine");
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
    std::printf("== FD-W26d fused Multi-Head FlashAttention-2 k_moge2_flash_attn verification ==\n");
    run_parity_sweep();
    std::printf("   parity sweep done (fail=%d pass=%d)\n", g_fail, g_pass);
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
