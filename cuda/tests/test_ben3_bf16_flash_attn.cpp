/*
 * Copyright 2026 Ferrite-DiT Contributors
 * SPDX-License-Identifier: MIT
 *
 * Wave FD-W26q — standalone verification & honest ABBA benchmark for the
 * Pure-PTX BF16 Tensor-Core FlashAttention-2 kernel k_attn_bf16
 * (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32, dim3((T+63)/64, 12) x
 * dim3(128), one warp per 16 Q rows, Br = 64 / Bc = 32, FP32 online softmax &
 * FP32 O accumulators) inside fdit_ben3.cu. BEN3 layout: separate Q, K, V, O
 * buffers each [T, 768] (kD = 12 heads x kHd = 64).
 *
 *   a) Parity & boundary tests:
 *      - exact small-integer case (Q = K = 0 -> uniform weights, exact
 *        half-integer V) at EVERY boundary T = 1, 7, 31, 32, 33, 63, 64, 65,
 *        129, 1029, 4101: max_abs <= 1e-5 vs an independent FP64 reference.
 *      - extreme logits [-20, +20] (online softmax stability): crafted exact
 *        BF16 logits spanning the full range -> 0 NaN / 0 Inf, parity within
 *        BF16 rounding tolerance.
 *      - random parity vs FP64 reference AND vs the verbatim scalar FP32 ref
 *        kernel AND vs the TF32 m16n8k8 kernel at T = 17 and T = 65 (the two
 *        shapes that catch any m16n8k16 operand-order bug).
 *   b) Multi-head & single-head NaN isolation (std::isnan + uint32_t bits):
 *      a NaN in ONLY head 5 of row 7 taints ONLY O[7, 5*64..6*64); every other
 *      head and row stays finite (never x != NAN).
 *   c) Poisoned (all-bytes 0xFF) output buffer + CUDA Graph capture & replay on
 *      a DEDICATED cudaStreamNonBlocking stream: poison verified present before
 *      capture & before EVERY replay; both replays bit-exact (uint32 word
 *      compare) vs the eager launch; 0 B VRAM leak across 3 cycles.
 *   d) Honest interleaved ABBA timing (BF16 m16n8k16 vs TF32 m16n8k8 k_attn) at
 *      T = 1029 AND REAL BEN3 T = 4101 (H = 12, D = 64): prints exact
 *      tf32_ms / bf16_ms / speedup_vs_tf32 and asserts speedup >= 1.35 at
 *      T = 4101 on SM >= 80; opt-vs-TF32 parity on both shapes; one warm-up
 *      cycle before asserting cudaMemGetInfo delta == 0 across 3 repeated
 *      cycles (0 B VRAM leak).
 *   e) Live E2E BEN3 vs PyTorch GT (ben3_base.safetensors, gracefully skipped
 *      only if absent): alpha_cosine > 0.998, alpha_mae < 3e-3,
 *      best_hypothesis == 0, 0 B VRAM leak, and prints the warm E2E median ms
 *      for BOTH the TF32 and the BF16 ladder.
 *
 * Test hygiene: every device buffer goes through cudaMalloc + cudaMemcpy with
 * sizeof(T)-multiplied byte counts (host vector .data() is NEVER passed to a
 * kernel); output buffers are poisoned (all bytes 0xFF) before CUDA Graph
 * capture & replay; rng() % N results are static_cast<int> BEFORE any
 * subtraction; NaN checks use std::isnan plus uint32_t bit comparison; the
 * production object keeps every kernel as a static __global__ at file scope and
 * all three bridge launchers carry hidden visibility (NM_GLOBAL_CLEAN: nm -g
 * never shows a kernel name or any "fdit_w26" substring -- this TU references
 * ALL THREE launchers so the linker localizes their hidden symbols in the final
 * binary). No link shims are needed here: the gate compiles fdit_ben3.cu +
 * fdit_alpha_decoder.cu + this TU into one executable.
 */

#include <cuda_runtime.h>
#include "fdit_ben3.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>

extern "C" void fdit_w26q_ben3_attn_bf16_launch(const float* Q, const float* K,
                                                const float* V, float* O,
                                                int T, cudaStream_t st);
extern "C" void fdit_w26i_ben3_attn_opt_launch(const float* Q, const float* K,
                                               const float* V, float* O,
                                               int T, cudaStream_t st);
extern "C" void fdit_w26i_ben3_attn_ref_launch(const float* Q, const float* K,
                                               const float* V, float* O,
                                               int T, cudaStream_t st);

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (cond) { ++g_pass; } \
    else { ++g_fail; std::printf("FAIL: %s (line %d)\n", (msg), __LINE__); } \
} while (0)

#define CU_CALL(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        ++g_fail; std::printf("FAIL: %s -> %s (line %d)\n", #x, cudaGetErrorString(_e), __LINE__); \
    } \
} while (0)

/* ------------------------------------------------------------------ */
/* Host-side helpers                                                    */
/* ------------------------------------------------------------------ */

static bool has_gpu() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) return false;
    return n > 0;
}

static int cc_major() {
    int dev = 0, maj = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return 0;
    return maj;
}

static size_t gpu_used_bytes() {
    size_t free_b = 0, total_b = 0;
    (void)cudaDeviceSynchronize();
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    return total_b - free_b;
}

static double cosine_host(const double* a, const double* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
    if (na == 0.0 && nb == 0.0) return 1.0;   /* both all-zero -> identical */
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / std::sqrt(na * nb);
}

static double max_abs_host(const double* a, const double* b, size_t n) {
    double m = 0.0;
    for (size_t i = 0; i < n; ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

static double mae_host(const float* a, const float* b, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) s += std::fabs((double)a[i] - (double)b[i]);
    return n ? s / (double)n : 0.0;
}

static double cosine_host_f(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += (double)a[i] * (double)b[i]; na += (double)a[i] * (double)a[i]; nb += (double)b[i] * (double)b[i];
    }
    if (na == 0.0 && nb == 0.0) return 1.0;
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / std::sqrt(na * nb);
}

/* NaN/Inf census via std::isnan / std::isinf (never `x != NAN`) plus a
 * uint32_t-bit comparison against the all-bytes-0xFF poison pattern. */
struct BadCensus { size_t nan_count = 0; size_t inf_count = 0; size_t poison_bits = 0; };
static BadCensus census(const float* data, size_t n) {
    BadCensus c;
    for (size_t i = 0; i < n; ++i) {
        if (std::isnan(data[i])) ++c.nan_count;
        if (std::isinf(data[i])) ++c.inf_count;
        uint32_t bits = 0;
        std::memcpy(&bits, &data[i], sizeof(float));
        if (bits == 0xFFFFFFFFu) ++c.poison_bits;   /* untouched poison word */
    }
    return c;
}

static bool f32_bits_equal(float a, float b) {
    uint32_t ba = 0, bb = 0;
    std::memcpy(&ba, &a, sizeof(float));
    std::memcpy(&bb, &b, sizeof(float));
    return ba == bb;
}

/* Device buffer: cudaMalloc + cudaMemcpy only (host .data() never reaches a
 * kernel); every byte count multiplied by sizeof(T). */
struct DevBuf {
    float* p = nullptr;
    size_t n = 0;                       /* floats */

    void alloc(size_t count) { n = count; CU_CALL(cudaMalloc(&p, n * sizeof(float))); }
    void upload(const std::vector<float>& h) {
        CU_CALL(cudaMemcpy(p, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    void download(std::vector<float>& h) const {
        h.resize(n);
        CU_CALL(cudaMemcpy(h.data(), p, n * sizeof(float), cudaMemcpyDeviceToHost));
    }
    void poison() {                     /* fill with the all-bytes-0xFF pattern */
        std::vector<uint32_t> pat(n, 0xFFFFFFFFu);
        CU_CALL(cudaMemcpy(p, pat.data(), pat.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    }
    bool all_poison() const {           /* verify every word == 0xFFFFFFFFu */
        std::vector<float> h; download(h);
        for (size_t i = 0; i < h.size(); ++i) {
            uint32_t bits = 0;
            std::memcpy(&bits, &h[i], sizeof(float));
            if (bits != 0xFFFFFFFFu) return false;
        }
        return true;
    }
    void release() { if (p) CU_CALL(cudaFree(p)); p = nullptr; n = 0; }
};

/* FP64 CPU reference: per head h, row r: s_j = 0.125 * dot(Q[r], K[j]) over the
 * 64-dim slice, softmax over j < T, out = sum_j p_j * V[j]. */
static void attn_ref_fp64(const std::vector<float>& Q, const std::vector<float>& K,
                          const std::vector<float>& V, int T, std::vector<double>& out) {
    out.assign((size_t)T * 768, 0.0);
    for (int h = 0; h < 12; ++h) {
        for (int r = 0; r < T; ++r) {
            const float* qr = &Q[(size_t)r * 768 + h * 64];
            std::vector<double> s((size_t)T);
            double mx = -1e300;
            for (int j = 0; j < T; ++j) {
                const float* kr = &K[(size_t)j * 768 + h * 64];
                double dot = 0.0;
                for (int d = 0; d < 64; ++d) dot += (double)qr[d] * (double)kr[d];
                s[(size_t)j] = dot * 0.125;
                if (s[(size_t)j] > mx) mx = s[(size_t)j];
            }
            double lsum = 0.0;
            for (int j = 0; j < T; ++j) { s[(size_t)j] = std::exp(s[(size_t)j] - mx); lsum += s[(size_t)j]; }
            for (int d = 0; d < 64; ++d) {
                double acc = 0.0;
                for (int j = 0; j < T; ++j) acc += s[(size_t)j] * (double)V[(size_t)j * 768 + h * 64 + d];
                out[(size_t)r * 768 + h * 64 + d] = acc / lsum;
            }
        }
    }
}

static void fill_random(std::vector<float>& v, size_t n, float scale, uint32_t seed) {
    v.resize(n);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    for (size_t i = 0; i < n; ++i) v[i] = u(rng) * scale;
}

/* Exact half-integer V values: k * 0.5 with k in {-3..3} -- lossless in BF16. */
static void fill_half_int(std::vector<float>& v, size_t n, uint32_t seed) {
    v.resize(n);
    std::mt19937 rng(seed);
    for (size_t i = 0; i < n; ++i) {
        const int k = static_cast<int>(rng() % 7) - 3;   /* static_cast<int> BEFORE subtraction */
        v[i] = 0.5f * (float)k;
    }
}

static bool file_exists(const char* path) {
    std::ifstream f(path, std::ios::binary);
    return f.good();
}

static bool read_bin(const char* path, std::vector<float>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    const size_t bytes = static_cast<size_t>(f.tellg());
    f.seekg(0, std::ios::beg);
    const size_t n = bytes / sizeof(float);
    out.resize(n);
    if (n == 0) return bytes == 0;
    return static_cast<bool>(f.read(reinterpret_cast<char*>(out.data()), (std::streamsize)(n * sizeof(float))));
}

static void set_env(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v);
#else
    ::setenv(k, v, 1);
#endif
}

static void unset_env(const char* k) {
#ifdef _WIN32
    _putenv_s(k, "");
#else
    ::unsetenv(k);
#endif
}

static double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    if (n % 2 == 1) return v[n / 2];
    return 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

/* ------------------------------------------------------------------ */
/* (a) Parity & boundary tests                                          */
/* ------------------------------------------------------------------ */

static void test_parity_boundary() {
    std::printf("[a] parity & boundary: exact uniform case at every boundary T\n");
#ifdef FDIT_W26Q_DIAG
    if (std::getenv("FDIT_W26Q_DIAG")) {
        /* DIAG 1: per-dim-slice Q@K^T probe. Q one-hot at d0 (=1), K[j][d0]=L_j,
         * V half-integers -> logits s_j = 0.125*L_j identical for every d0. */
        const int T = 17; const size_t n = (size_t)T * 768;
        std::vector<float> L((size_t)T);
        for (int j = 0; j < T; ++j) L[(size_t)j] = -2.0f + 0.25f * (float)j;   /* [-2, +2] */
        std::vector<double> ref; std::vector<float> Q0(n, 0.0f), K0(n, 0.0f), V, got;
        fill_half_int(V, n, 99u);
        DevBuf dq, dk, dv, dout;
        dq.alloc(n); dk.alloc(n); dv.alloc(n); dout.alloc(n);
        dk.upload(K0); dv.upload(V);   /* K/V base; patched per d0 below */
        for (int d0 = 0; d0 < 64; ++d0) {
            std::vector<float> Qq(n, 0.0f), Kk(n, 0.0f);
            for (int r = 0; r < T; ++r) Qq[(size_t)r * 768 + d0] = 1.0f;
            for (int j = 0; j < T; ++j) Kk[(size_t)j * 768 + d0] = L[(size_t)j];
            dq.upload(Qq); dk.upload(Kk); dout.poison();
            fdit_w26q_ben3_attn_bf16_launch(dq.p, dk.p, dv.p, dout.p, T, 0);
            CU_CALL(cudaStreamSynchronize(0));
            dout.download(got);
            attn_ref_fp64(Qq, Kk, V, T, ref);
            std::vector<double> gd(got.begin(), got.end());
            double ma = max_abs_host(ref.data(), gd.data(), ref.size());
            if (ma > 1e-3) std::printf("DIAG1 d0=%d max_err=%.4e\n", d0, ma);
        }
        std::printf("DIAG1 done (only bad d0 printed)\n");
        /* DIAG 2: P@V key-mapping probe. Q[r][0]=8, K[j][0]=L_j (moderate spread),
         * V[j][d1] = g(j) else 0 -> O[r][d1] = sum_j p_j g(j): sensitive to any
         * key permutation in the P@V fragments. */
        for (int d1 = 0; d1 < 64; ++d1) {
            std::vector<float> Qq(n, 0.0f), Kk(n, 0.0f), Vv(n, 0.0f);
            for (int r = 0; r < T; ++r) Qq[(size_t)r * 768 + 0] = 8.0f;
            for (int j = 0; j < T; ++j) { Kk[(size_t)j * 768 + 0] = L[(size_t)j] * 4.0f; }
            for (int j = 0; j < T; ++j) Vv[(size_t)j * 768 + d1] = std::sin(0.7 * (double)j) + 0.3 * (double)j;
            dq.upload(Qq); dk.upload(Kk); dv.upload(Vv); dout.poison();
            fdit_w26q_ben3_attn_bf16_launch(dq.p, dk.p, dv.p, dout.p, T, 0);
            CU_CALL(cudaStreamSynchronize(0));
            dout.download(got);
            attn_ref_fp64(Qq, Kk, Vv, T, ref);
            std::vector<double> gd(got.begin(), got.end());
            double ma = max_abs_host(ref.data(), gd.data(), ref.size());
            if (ma > 5e-3) std::printf("DIAG2 d1=%d max_err=%.4e\n", d1, ma);
        }
        std::printf("DIAG2 done (only bad d1 printed)\n");
        /* DIAG 3: full random T=17 error structure per head/dim. */
        {
            std::vector<float> Qr, Kr, Vr;
            fill_random(Qr, n, 1.0f, 1234u + T); fill_random(Kr, n, 1.0f, 5678u + T); fill_random(Vr, n, 1.0f, 9012u + T);
            dq.upload(Qr); dk.upload(Kr); dv.upload(Vr); dout.poison();
            fdit_w26q_ben3_attn_bf16_launch(dq.p, dk.p, dv.p, dout.p, T, 0);
            CU_CALL(cudaStreamSynchronize(0));
            dout.download(got);
            attn_ref_fp64(Qr, Kr, Vr, T, ref);
            double dim_err[64] = {0}; int dim_cnt[64] = {0};
            for (int h = 0; h < 12; ++h) for (int r = 0; r < T; ++r) for (int d = 0; d < 64; ++d) {
                double e = std::fabs(ref[(size_t)r * 768 + h * 64 + d] - (double)got[(size_t)r * 768 + h * 64 + d]);
                dim_err[d] += e; dim_cnt[d]++;
            }
            for (int d = 0; d < 64; ++d) if (dim_err[d] / dim_cnt[d] > 1e-3)
                std::printf("DIAG3 dim=%d mean_err=%.4e\n", d, dim_err[d] / dim_cnt[d]);
            std::printf("DIAG3 done\n");
        }
        dq.release(); dk.release(); dv.release(); dout.release();
    }
#endif
    /* Exact small-integer case: Q = K = 0 -> every logit is exactly 0 -> uniform
     * weights p_j = 1 (exact in BF16) and O = mean(V) over exact half-integer V.
     * Every intermediate is exact in FP32, so the only rounding is the final
     * division -> max_abs <= 1e-5 (in practice ~1e-7) vs the FP64 reference. */
    const int Ts[11] = {1, 7, 31, 32, 33, 63, 64, 65, 129, 1029, 4101};
    for (int ti = 0; ti < 11; ++ti) {
        const int T = Ts[ti];
        const size_t n = (size_t)T * 768;
        std::vector<float> Q(n, 0.0f), K(n, 0.0f), V, got;
        std::vector<double> ref, got_d;
        fill_half_int(V, n, 7777u + (uint32_t)T);

        DevBuf dq, dk, dv, dout;
        dq.alloc(n); dk.alloc(n); dv.alloc(n); dout.alloc(n);
        dq.upload(Q); dk.upload(K); dv.upload(V); dout.poison();
        CHECK(dout.all_poison(), "a: output poisoned before launch");
        fdit_w26q_ben3_attn_bf16_launch(dq.p, dk.p, dv.p, dout.p, T, 0);
        CU_CALL(cudaStreamSynchronize(0));
        dout.download(got);
        attn_ref_fp64(Q, K, V, T, ref);
        got_d.assign(got.begin(), got.end());
        BadCensus c = census(got.data(), got.size());
        double ma = max_abs_host(ref.data(), got_d.data(), ref.size());
        char msg[160];
        std::snprintf(msg, sizeof(msg), "a: exact uniform T=%d max_abs<=1e-5 (got %.3e)", T, ma);
        CHECK(c.nan_count == 0 && c.inf_count == 0 && c.poison_bits == 0 && ma <= 1e-5, msg);
        dq.release(); dk.release(); dv.release(); dout.release();
    }

    std::printf("[a] extreme logits [-20, +20]: online softmax stability\n");
    /* Crafted EXACT BF16 logits: Q[r][0] = 8, K[j][0] = L[j] (multiples of 0.5 in
     * [-20, +20], min = -20 and max = +20 attained), everything else zero ->
     * s_j = 0.125 * 8 * L[j] = L[j] exactly. P is rounded to BF16 for the P@V
     * MMA, so parity vs FP64 holds within ~max|V| * 2^-9; the point of this test
     * is ZERO NaN / ZERO Inf across the full exp range e^-40..e^+40. */
    {
        const int T = 65;
        const size_t n = (size_t)T * 768;
        std::vector<float> Q(n, 0.0f), K(n, 0.0f), V, got;
        std::vector<double> ref, got_d;
        std::vector<float> L((size_t)T);
        for (int j = 0; j < T; ++j) {   /* span exactly [-20, +20] in half steps */
            const double raw = -20.0 + 40.0 * (double)j / (double)(T - 1);
            L[(size_t)j] = std::round(raw * 2.0) * 0.5f;
        }
        CHECK(L[0] == -20.0f && L[T - 1] == 20.0f, "a: crafted logits attain -20 and +20 exactly");
        for (int r = 0; r < T; ++r) Q[(size_t)r * 768 + 0] = 8.0f;         /* head 0 dim 0 */
        for (int j = 0; j < T; ++j) K[(size_t)j * 768 + 0] = L[(size_t)j]; /* head 0 dim 0 */
        fill_half_int(V, n, 31337u);

        DevBuf dq, dk, dv, dout;
        dq.alloc(n); dk.alloc(n); dv.alloc(n); dout.alloc(n);
        dq.upload(Q); dk.upload(K); dv.upload(V); dout.poison();
        fdit_w26q_ben3_attn_bf16_launch(dq.p, dk.p, dv.p, dout.p, T, 0);
        CU_CALL(cudaStreamSynchronize(0));
        dout.download(got);
        attn_ref_fp64(Q, K, V, T, ref);
        got_d.assign(got.begin(), got.end());
        BadCensus c = census(got.data(), got.size());
        double ma = max_abs_host(ref.data(), got_d.data(), ref.size());
        double cs = cosine_host(ref.data(), got_d.data(), ref.size());
        char msg[200];
        std::snprintf(msg, sizeof(msg),
                      "a: extreme logits T=%d (!nan/inf/poison, max_abs<=8e-3 %.3e, cos>=0.999 %.7f)",
                      T, ma, cs);
        CHECK(c.nan_count == 0 && c.inf_count == 0 && c.poison_bits == 0 &&
              ma <= 8e-3 && cs >= 0.999, msg);
        dq.release(); dk.release(); dv.release(); dout.release();
    }

    std::printf("[a] random parity vs FP64 ref / scalar ref / TF32 kernel at T=17,65\n");
    /* The two shapes called out by the pitfall list: any m16n8k16 operand-order
     * bug (a0/a1/a2/a3 or b0/b1 swap) produces O(1) errors here. */
    const int Ts2[2] = {17, 65};
    for (int ti = 0; ti < 2; ++ti) {
        const int T = Ts2[ti];
        const size_t n = (size_t)T * 768;
        std::vector<float> Q, K, V, got, gref, gtf32;
        std::vector<double> ref, got_d, gref_d, gtf32_d;

        DevBuf dq, dk, dv, dout, dref, dtf;
        dq.alloc(n); dk.alloc(n); dv.alloc(n); dout.alloc(n); dref.alloc(n); dtf.alloc(n);

        /* --- random q_scale = 1.0f --- */
        fill_random(Q, n, 1.0f, 1234u + (uint32_t)T);
        fill_random(K, n, 1.0f, 5678u + (uint32_t)T);
        fill_random(V, n, 1.0f, 9012u + (uint32_t)T);
        dq.upload(Q); dk.upload(K); dv.upload(V);
        dout.poison(); dref.poison(); dtf.poison();
        fdit_w26q_ben3_attn_bf16_launch(dq.p, dk.p, dv.p, dout.p, T, 0);
        fdit_w26i_ben3_attn_ref_launch(dq.p, dk.p, dv.p, dref.p, T, 0);
        fdit_w26i_ben3_attn_opt_launch(dq.p, dk.p, dv.p, dtf.p, T, 0);
        CU_CALL(cudaStreamSynchronize(0));
        dout.download(got); dref.download(gref); dtf.download(gtf32);
        attn_ref_fp64(Q, K, V, T, ref);
        got_d.assign(got.begin(), got.end());
        gref_d.assign(gref.begin(), gref.end());
        gtf32_d.assign(gtf32.begin(), gtf32.end());
        BadCensus c1 = census(got.data(), got.size());
        double ma1 = max_abs_host(ref.data(), got_d.data(), ref.size());
        double cs1 = cosine_host(ref.data(), got_d.data(), ref.size());
        double ma1r = max_abs_host(gref_d.data(), got_d.data(), gref_d.size());
        double ma1t = max_abs_host(gtf32_d.data(), got_d.data(), gtf32_d.size());
        char msg[240];
        std::snprintf(msg, sizeof(msg),
                      "a: T=%d q_scale=1 bf16-vs-fp64 max_abs<=2e-2 (%.3e) cos>=0.999 (%.7f)", T, ma1, cs1);
        CHECK(c1.nan_count == 0 && c1.inf_count == 0 && c1.poison_bits == 0 && ma1 <= 2e-2 && cs1 >= 0.999, msg);
        std::snprintf(msg, sizeof(msg), "a: T=%d q_scale=1 bf16-vs-scalar-ref max_abs<=2e-2 (%.3e)", T, ma1r);
        CHECK(ma1r <= 2e-2, msg);
        std::snprintf(msg, sizeof(msg), "a: T=%d q_scale=1 bf16-vs-tf32 max_abs<=3e-2 (%.3e)", T, ma1t);
        CHECK(ma1t <= 3e-2, msg);

        /* --- extreme q_scale = 16.0f --- */
        fill_random(Q, n, 16.0f, 2468u + (uint32_t)T);
        dq.upload(Q); dout.poison(); dref.poison(); dtf.poison();
        fdit_w26q_ben3_attn_bf16_launch(dq.p, dk.p, dv.p, dout.p, T, 0);
        fdit_w26i_ben3_attn_ref_launch(dq.p, dk.p, dv.p, dref.p, T, 0);
        fdit_w26i_ben3_attn_opt_launch(dq.p, dk.p, dv.p, dtf.p, T, 0);
        CU_CALL(cudaStreamSynchronize(0));
        dout.download(got); dref.download(gref); dtf.download(gtf32);
        attn_ref_fp64(Q, K, V, T, ref);
        got_d.assign(got.begin(), got.end());
        gref_d.assign(gref.begin(), gref.end());
        gtf32_d.assign(gtf32.begin(), gtf32.end());
        BadCensus c2 = census(got.data(), got.size());
        double ma2 = max_abs_host(ref.data(), got_d.data(), ref.size());
        double cs2 = cosine_host(ref.data(), got_d.data(), ref.size());
        double ma2r = max_abs_host(gref_d.data(), got_d.data(), gref_d.size());
        double ma2t = max_abs_host(gtf32_d.data(), got_d.data(), gtf32_d.size());
        std::snprintf(msg, sizeof(msg),
                      "a: T=%d q_scale=16 bf16-vs-fp64 max_abs<=4e-2 (%.3e) cos>=0.998 (%.7f)", T, ma2, cs2);
        CHECK(c2.nan_count == 0 && c2.inf_count == 0 && c2.poison_bits == 0 && ma2 <= 4e-2 && cs2 >= 0.998, msg);
        std::snprintf(msg, sizeof(msg), "a: T=%d q_scale=16 bf16-vs-scalar-ref max_abs<=4e-2 (%.3e)", T, ma2r);
        CHECK(ma2r <= 4e-2, msg);
        std::snprintf(msg, sizeof(msg), "a: T=%d q_scale=16 bf16-vs-tf32 max_abs<=5e-2 (%.3e)", T, ma2t);
        CHECK(ma2t <= 5e-2, msg);

        dq.release(); dk.release(); dv.release(); dout.release(); dref.release(); dtf.release();
    }
}

/* ------------------------------------------------------------------ */
/* (b) Multi-head & single-head NaN isolation                           */
/* ------------------------------------------------------------------ */

static void test_nan_isolation() {
    std::printf("[b] NaN isolation: head 5 row 7 taints ONLY O[7, 5*64..6*64)\n");
    const int T = 64;
    const size_t n = (size_t)T * 768;
    std::vector<float> Q, K, V, got;
    fill_random(Q, n, 1.0f, 4242u);
    fill_random(K, n, 1.0f, 4343u);
    fill_random(V, n, 1.0f, 4444u);
    /* NaN in ONLY head 5 of row 7 of Q. */
    for (int d = 0; d < 64; ++d) Q[(size_t)7 * 768 + 5 * 64 + d] = std::nanf("");

    DevBuf dq, dk, dv, dout;
    dq.alloc(n); dk.alloc(n); dv.alloc(n); dout.alloc(n);
    dq.upload(Q); dk.upload(K); dv.upload(V); dout.poison();
    CHECK(dout.all_poison(), "b: output poisoned before launch");
    fdit_w26q_ben3_attn_bf16_launch(dq.p, dk.p, dv.p, dout.p, T, 0);
    CU_CALL(cudaStreamSynchronize(0));
    dout.download(got);

    bool tainted_ok = true, rest_finite = true;
    for (int r = 0; r < T; ++r) {
        for (int col = 0; col < 768; ++col) {
            const float v = got[(size_t)r * 768 + col];
            const bool in_taint = (r == 7 && col >= 5 * 64 && col < 6 * 64);
            uint32_t bits = 0;
            std::memcpy(&bits, &v, sizeof(float));
            if (in_taint) {
                if (!std::isnan(v)) tainted_ok = false;          /* must be NaN */
            } else {
                if (std::isnan(v) || std::isinf(v)) rest_finite = false;
                if (bits == 0xFFFFFFFFu) rest_finite = false;     /* untouched poison */
            }
        }
    }
    CHECK(tainted_ok, "b: O[7, 5*64..6*64) fully NaN");
    CHECK(rest_finite, "b: every other head/row finite and unpoisoned");

    dq.release(); dk.release(); dv.release(); dout.release();
}

/* ------------------------------------------------------------------ */
/* (c) CUDA Graph capture & replay on dedicated non-blocking stream     */
/* ------------------------------------------------------------------ */

static void test_cuda_graph() {
    std::printf("[c] CUDA Graph capture & replay (0xFF-poisoned buffer, bit-exact vs eager)\n");
    const int T = 137;
    const size_t n = (size_t)T * 768;
    std::vector<float> Q, K, V, eager;
    fill_random(Q, n, 1.0f, 8181u);
    fill_random(K, n, 1.0f, 8282u);
    fill_random(V, n, 1.0f, 8383u);

    DevBuf dq, dk, dv, dout;
    dq.alloc(n); dk.alloc(n); dv.alloc(n); dout.alloc(n);
    dq.upload(Q); dk.upload(K); dv.upload(V);

    cudaStream_t st = nullptr;
    CU_CALL(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    /* Eager run first (the ground truth for bit-exactness). */
    dout.poison();
    CHECK(dout.all_poison(), "c: poison present before eager run");
    fdit_w26q_ben3_attn_bf16_launch(dq.p, dk.p, dv.p, dout.p, T, st);
    CU_CALL(cudaStreamSynchronize(st));
    dout.download(eager);

    /* Capture the launch into a graph (capture does NOT execute). */
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CU_CALL(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    fdit_w26q_ben3_attn_bf16_launch(dq.p, dk.p, dv.p, dout.p, T, st);
    CU_CALL(cudaStreamEndCapture(st, &graph));
    CHECK(graph != nullptr, "c: graph captured");
    CU_CALL(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    /* Replay #1: re-poison + verify BEFORE replay, then bit-exact compare. */
    dout.poison();
    CHECK(dout.all_poison(), "c: poison verified present before replay #1");
    CU_CALL(cudaGraphLaunch(exec, st));
    CU_CALL(cudaStreamSynchronize(st));
    std::vector<float> rep1;
    dout.download(rep1);
    bool exact1 = rep1.size() == eager.size();
    for (size_t i = 0; exact1 && i < rep1.size(); ++i) exact1 = f32_bits_equal(rep1[i], eager[i]);
    CHECK(exact1, "c: replay #1 bit-exact vs eager (uint32 word compare)");

    /* Replay #2: same protocol again. */
    dout.poison();
    CHECK(dout.all_poison(), "c: poison verified present before replay #2");
    CU_CALL(cudaGraphLaunch(exec, st));
    CU_CALL(cudaStreamSynchronize(st));
    std::vector<float> rep2;
    dout.download(rep2);
    bool exact2 = rep2.size() == eager.size();
    for (size_t i = 0; exact2 && i < rep2.size(); ++i) exact2 = f32_bits_equal(rep2[i], eager[i]);
    CHECK(exact2, "c: replay #2 bit-exact vs eager (uint32 word compare)");

    CU_CALL(cudaGraphExecDestroy(exec));
    CU_CALL(cudaGraphDestroy(graph));
    CU_CALL(cudaStreamDestroy(st));

    /* 0 B VRAM leak across 3 full alloc/capture/replay/free cycles. */
    const size_t base_used = gpu_used_bytes();
    bool leak_free = true;
    for (int cyc = 0; cyc < 3 && leak_free; ++cyc) {
        DevBuf lq, lk, lv, lo;
        lq.alloc(n); lk.alloc(n); lv.alloc(n); lo.alloc(n);
        lq.upload(Q); lk.upload(K); lv.upload(V);
        cudaStream_t st2 = nullptr;
        CU_CALL(cudaStreamCreateWithFlags(&st2, cudaStreamNonBlocking));
        cudaGraph_t g2 = nullptr; cudaGraphExec_t e2 = nullptr;
        CU_CALL(cudaStreamBeginCapture(st2, cudaStreamCaptureModeGlobal));
        fdit_w26q_ben3_attn_bf16_launch(lq.p, lk.p, lv.p, lo.p, T, st2);
        CU_CALL(cudaStreamEndCapture(st2, &g2));
        CU_CALL(cudaGraphInstantiate(&e2, g2, nullptr, nullptr, 0));
        CU_CALL(cudaGraphLaunch(e2, st2));
        CU_CALL(cudaStreamSynchronize(st2));
        CU_CALL(cudaGraphExecDestroy(e2));
        CU_CALL(cudaGraphDestroy(g2));
        CU_CALL(cudaStreamDestroy(st2));
        lq.release(); lk.release(); lv.release(); lo.release();
        const size_t used = gpu_used_bytes();
        if (used != base_used) {
            leak_free = false;
            std::printf("  leak cycle %d: used %zu vs base %zu\n", cyc, used, base_used);
        }
    }
    CHECK(leak_free, "c: 0 B VRAM leak across 3 graph cycles");

    dq.release(); dk.release(); dv.release(); dout.release();
}

/* ------------------------------------------------------------------ */
/* (d) Honest interleaved ABBA timing: BF16 m16n8k16 vs TF32 m16n8k8   */
/* ------------------------------------------------------------------ */

static double bench_once(void (*fn)(const float*, const float*, const float*, float*, int, cudaStream_t),
                         const DevBuf& dq, const DevBuf& dk, const DevBuf& dv, DevBuf& dout,
                         int T, cudaStream_t st) {
    cudaEvent_t e0, e1;
    CU_CALL(cudaEventCreate(&e0));
    CU_CALL(cudaEventCreate(&e1));
    CU_CALL(cudaEventRecord(e0, st));
    fn(dq.p, dk.p, dv.p, dout.p, T, st);
    CU_CALL(cudaEventRecord(e1, st));
    CU_CALL(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CU_CALL(cudaEventElapsedTime(&ms, e0, e1));
    CU_CALL(cudaEventDestroy(e0));
    CU_CALL(cudaEventDestroy(e1));
    return (double)ms;
}

static void test_abba_one_T(int T) {
    std::printf("[d] ABBA benchmark at T=%d (BF16 m16n8k16 vs TF32 m16n8k8)\n", T);
    const size_t n = (size_t)T * 768;
    std::vector<float> Q, K, V;
    fill_random(Q, n, 1.0f, (uint32_t)(T * 3 + 11));
    fill_random(K, n, 1.0f, (uint32_t)(T * 5 + 13));
    fill_random(V, n, 1.0f, (uint32_t)(T * 7 + 17));

    DevBuf dq, dk, dv, dbf16, dtf32;
    dq.alloc(n); dk.alloc(n); dv.alloc(n); dbf16.alloc(n); dtf32.alloc(n);
    dq.upload(Q); dk.upload(K); dv.upload(V);

    cudaStream_t st = nullptr;
    CU_CALL(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    /* BF16-vs-TF32 parity on this shape. */
    dbf16.poison(); dtf32.poison();
    fdit_w26q_ben3_attn_bf16_launch(dq.p, dk.p, dv.p, dbf16.p, T, st);
    fdit_w26i_ben3_attn_opt_launch(dq.p, dk.p, dv.p, dtf32.p, T, st);
    CU_CALL(cudaStreamSynchronize(st));
    std::vector<float> gbf16, gtf32;
    dbf16.download(gbf16); dtf32.download(gtf32);
    BadCensus cb = census(gbf16.data(), gbf16.size());
    BadCensus ct = census(gtf32.data(), gtf32.size());
    std::vector<double> a(gbf16.begin(), gbf16.end()), b(gtf32.begin(), gtf32.end());
    double ma = max_abs_host(a.data(), b.data(), a.size());
    double cs = cosine_host(a.data(), b.data(), a.size());
    char msg[240];
    std::snprintf(msg, sizeof(msg), "d: T=%d bf16-vs-tf32 parity (!nan_hit/poison, max_abs<=3e-2 %.3e, cos>=0.999 %.7f)",
                  T, ma, cs);
    CHECK(cb.nan_count == 0 && cb.inf_count == 0 && cb.poison_bits == 0 &&
          ct.nan_count == 0 && ct.inf_count == 0 && ct.poison_bits == 0 &&
          ma <= 3e-2 && cs >= 0.999, msg);

    /* One warm-up cycle per arm before ANY timing or leak assertion. */
    bench_once(fdit_w26q_ben3_attn_bf16_launch, dq, dk, dv, dbf16, T, st);
    bench_once(fdit_w26i_ben3_attn_opt_launch, dq, dk, dv, dtf32, T, st);

    /* Interleaved ABBA: per round A B B A; keep the min of each arm. */
    const int rounds = (T <= 1029) ? 7 : 5;
    double t_bf16 = 1e300, t_tf32 = 1e300;
    for (int r = 0; r < rounds; ++r) {
        const double a1 = bench_once(fdit_w26q_ben3_attn_bf16_launch, dq, dk, dv, dbf16, T, st);
        const double b1 = bench_once(fdit_w26i_ben3_attn_opt_launch, dq, dk, dv, dtf32, T, st);
        const double b2 = bench_once(fdit_w26i_ben3_attn_opt_launch, dq, dk, dv, dtf32, T, st);
        const double a2 = bench_once(fdit_w26q_ben3_attn_bf16_launch, dq, dk, dv, dbf16, T, st);
        t_bf16 = std::min(t_bf16, std::min(a1, a2));
        t_tf32 = std::min(t_tf32, std::min(b1, b2));
    }
    const double speedup = t_tf32 / t_bf16;
    std::printf("  T=%d tf32_ms=%.4f bf16_ms=%.4f speedup_vs_tf32=%.4fx\n", T, t_tf32, t_bf16, speedup);
    if (T == 4101 && cc_major() >= 8) {
        std::snprintf(msg, sizeof(msg), "d: T=4101 speedup_vs_tf32 >= 1.35x on SM>=80 (got %.4fx)", speedup);
        CHECK(speedup >= 1.35, msg);
    }

    /* 0 B VRAM leak across 3 repeated alloc/launch/free cycles (post warm-up). */
    const size_t base_used = gpu_used_bytes();
    bool leak_free = true;
    for (int cyc = 0; cyc < 3 && leak_free; ++cyc) {
        DevBuf lq, lk, lv, lb, lt;
        lq.alloc(n); lk.alloc(n); lv.alloc(n); lb.alloc(n); lt.alloc(n);
        lq.upload(Q); lk.upload(K); lv.upload(V);
        fdit_w26q_ben3_attn_bf16_launch(lq.p, lk.p, lv.p, lb.p, T, st);
        fdit_w26i_ben3_attn_opt_launch(lq.p, lk.p, lv.p, lt.p, T, st);
        CU_CALL(cudaStreamSynchronize(st));
        lq.release(); lk.release(); lv.release(); lb.release(); lt.release();
        const size_t used = gpu_used_bytes();
        if (used != base_used) {
            leak_free = false;
            std::printf("  leak cycle %d: used %zu vs base %zu\n", cyc, used, base_used);
        }
    }
    CHECK(leak_free, "d: 0 B VRAM leak across 3 cycles after warm-up");

    CU_CALL(cudaStreamDestroy(st));
    dq.release(); dk.release(); dv.release(); dbf16.release(); dtf32.release();
}

static void test_abba() {
    test_abba_one_T(1029);
    test_abba_one_T(4101);   /* REAL BEN3 token count */
}

/* ------------------------------------------------------------------ */
/* (e) Live E2E BEN3 vs PyTorch GT (gracefully skipped only if absent) */
/* ------------------------------------------------------------------ */

static double time_infer(FditBen3* h, const float* d_rgb, float* d_alpha) {
    int best = -1;
    auto t0 = std::chrono::steady_clock::now();
    const int rc = fdit_ben3_infer_alpha_f32(h, d_rgb, 1024, 1024, /*input_is_srgb=*/1, d_alpha, &best, nullptr);
    CU_CALL(cudaDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();
    if (rc != FDIT_BEN3_OK) std::printf("  [WARN] timed infer rc=%d\n", rc);
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

static void test_live_e2e() {
    std::printf("[e] live E2E BEN3 vs PyTorch GT (BF16 vs TF32 ladder)\n");
    const char* ckpt = std::getenv("FDIT_BEN3_CKPT");
    if (!ckpt || !ckpt[0]) ckpt = "/home/kari/ComfyUI/models/matting/ben3_base.safetensors";
    const char* in_path = std::getenv("FDIT_BEN3_IN");
    if (!in_path || !in_path[0]) in_path = "/home/kari/.cache/ferrite-dit/ben3_ref/input_rgb_1024.bin";
    const char* gt_path = std::getenv("FDIT_BEN3_GT");
    if (!gt_path || !gt_path[0]) gt_path = "/home/kari/.cache/ferrite-dit/ben3_ref/gt_alpha_1024.bin";

    if (!file_exists(ckpt)) { std::printf("  [SKIP] %s not found\n", ckpt); return; }
    if (!file_exists(in_path) || !file_exists(gt_path)) { std::printf("  [SKIP] reference bins missing\n"); return; }

    std::vector<float> h_in, h_gt;
    if (!read_bin(in_path, h_in) || !read_bin(gt_path, h_gt)) { std::printf("  [SKIP] GT binaries unreadable\n"); return; }
    CHECK(h_in.size() == static_cast<size_t>(1024) * 1024 * 3 && h_gt.size() == static_cast<size_t>(1024) * 1024,
          "e: reference binaries have expected element counts (HWC RGB / HW alpha)");

    float* d_rgb = nullptr; float* d_alpha = nullptr;
    CU_CALL(cudaMalloc(reinterpret_cast<void**>(&d_rgb), h_in.size() * sizeof(float)));
    CU_CALL(cudaMalloc(reinterpret_cast<void**>(&d_alpha), h_gt.size() * sizeof(float)));
    if (!d_rgb || !d_alpha) { if (d_rgb) (void)cudaFree(d_rgb); if (d_alpha) (void)cudaFree(d_alpha); return; }
    /* H2D with byte count multiplied by sizeof(T) (hygiene rules #1/#2). */
    CU_CALL(cudaMemcpy(d_rgb, h_in.data(), h_in.size() * sizeof(float), cudaMemcpyHostToDevice));

    /* ---- BF16 ladder handle (default precision on SM>=80 -> k_attn_bf16) ---- */
    unset_env("FDIT_BEN3_PRECISION");
    FditBen3* hB = nullptr;
    int rc = fdit_ben3_create(ckpt, &hB);
    CHECK(rc == FDIT_BEN3_OK && hB != nullptr, "e: create BF16-ladder handle");

    double medB = 0.0;
    if (rc == FDIT_BEN3_OK && hB) {
    /* Poison device output before inference (hygiene rule #3). */
    CU_CALL(cudaMemset(d_alpha, 0xFF, h_gt.size() * sizeof(float)));
    (void)time_infer(hB, d_rgb, d_alpha);                    /* warm-up cycle */
    std::vector<double> tB;
    for (int i = 0; i < 5; ++i) tB.push_back(time_infer(hB, d_rgb, d_alpha));
    medB = median_of(tB);

    int bestB = -1;
    rc = fdit_ben3_infer_alpha_f32(hB, d_rgb, 1024, 1024, 1, d_alpha, &bestB, nullptr);
    CU_CALL(cudaDeviceSynchronize());
    CHECK(rc == FDIT_BEN3_OK, "e: BF16 infer returns OK");
    CHECK(bestB == 0, "e: best_hypothesis == argmax(classifier_head) == 0");

    std::vector<float> h_alpha(h_gt.size());
    CU_CALL(cudaMemcpy(h_alpha.data(), d_alpha, h_alpha.size() * sizeof(float), cudaMemcpyDeviceToHost));
    BadCensus cb = census(h_alpha.data(), h_alpha.size());
    CHECK(cb.nan_count == 0 && cb.inf_count == 0 && cb.poison_bits == 0, "e: alpha finite and unpoisoned");
    const double cos = cosine_host_f(h_alpha.data(), h_gt.data(), h_gt.size());
    const double mae = mae_host(h_alpha.data(), h_gt.data(), h_gt.size());
    std::printf("  BF16 warm E2E median=%.2f ms | alpha cosine=%.6f (need >0.998), mae=%.6f (need <3e-3)\n",
                medB, cos, mae);
    CHECK(cos > 0.998, "e: alpha_cosine > 0.998 vs gt_alpha_1024.bin");
    CHECK(mae < 3e-3, "e: alpha_mae < 3e-3 vs gt_alpha_1024.bin");

    fdit_ben3_destroy(hB);
    }

    /* ---- TF32 ladder handle (FDIT_BEN3_PRECISION=tf32 -> TF32 k_attn) ---- */
    set_env("FDIT_BEN3_PRECISION", "tf32");
    FditBen3* hT = nullptr;
    rc = fdit_ben3_create(ckpt, &hT);
    unset_env("FDIT_BEN3_PRECISION");
    CHECK(rc == FDIT_BEN3_OK && hT != nullptr, "e: create TF32-ladder handle");
    double medT = 0.0;
    if (rc == FDIT_BEN3_OK && hT) {
        CU_CALL(cudaMemset(d_alpha, 0xFF, h_gt.size() * sizeof(float)));
        (void)time_infer(hT, d_rgb, d_alpha);                /* warm-up cycle */
        std::vector<double> tT;
        for (int i = 0; i < 5; ++i) tT.push_back(time_infer(hT, d_rgb, d_alpha));
        medT = median_of(tT);
        fdit_ben3_destroy(hT);
    }
    std::printf("  TF32 warm E2E median=%.2f ms | BF16 warm E2E median=%.2f ms\n", medT, medB);

    /* 0 B VRAM leak across 3 repeated create/infer/destroy cycles (post warm-up). */
    const size_t base_used = gpu_used_bytes();
    bool leak_free = true;
    for (int cyc = 0; cyc < 3 && leak_free; ++cyc) {
        FditBen3* hc = nullptr;
        if (fdit_ben3_create(ckpt, &hc) != FDIT_BEN3_OK || !hc) { leak_free = false; break; }
        CU_CALL(cudaMemset(d_alpha, 0xFF, h_gt.size() * sizeof(float)));
        (void)time_infer(hc, d_rgb, d_alpha);
        fdit_ben3_destroy(hc);
        const size_t used = gpu_used_bytes();
        if (used != base_used) {
            leak_free = false;
            std::printf("  leak cycle %d: used %zu vs base %zu\n", cyc, used, base_used);
        }
    }
    CHECK(leak_free, "e: 0 B VRAM leak across 3 create/infer/destroy cycles after warm-up");

    if (d_rgb) (void)cudaFree(d_rgb);
    if (d_alpha) (void)cudaFree(d_alpha);
}

/* ------------------------------------------------------------------ */

int main() {
    if (!has_gpu()) {
        std::printf("NO GPU available -- skipping FD-W26q BEN3 BF16 flash-attn tests.\n");
        return 0;
    }
    test_parity_boundary();
    test_nan_isolation();
    test_cuda_graph();
    test_abba();
    test_live_e2e();
    std::printf("\nFD-W26q test_ben3_bf16_flash_attn: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
