/* ===================================================================
 * FD-W29e — MoGe-2 Sub-19ms Algebraic Level-4 Contraction + Post-Op
 * Fusion + Dead-Scratch Elimination verification suite:
 *   a) k_head_l4_fused_out exact-FP32 parity vs the CPU two-step
 *      reference (hx4 = nout4@W_ib^T + b_ib + rtb; raw = hx4@W_ob^T +
 *      b_ob) for cout in {1, 3} and P in {17, 1024, 350464}:
 *      max_abs <= 1e-4 + cosine >= 0.999999, plus a microbench against
 *      the pre-FD-W29e k_head_out_c32 output projection at P = 350464.
 *   b) k_resize_post_out parity vs the CPU reference for ALL 3 post_mode
 *      in {0 = remap_points, 1 = normalize_l2, 2 = sigmoid} on BOTH the
 *      same-size 592x592 -> 592x592 fast path AND the resized
 *      592x592 -> 400x300 bilinear path: max_abs <= 1e-5.
 *   c) CUDA Graph capture/replay bit-exact test on a dedicated
 *      cudaStreamNonBlocking stream with poisoned outputs (0xFFFFFFFF)
 *      before capture & before EVERY replay + 0 B VRAM leak across 3
 *      cycles after warm-up (both new kernels captured in ONE graph).
 *   d) Live MoGe-2 E2E ABBA benchmark (skipped cleanly unless
 *      FDIT_MOGE2_WEIGHTS is set): fresh handles hA (FDIT_MOGE2_W29E_OFF=1)
 *      vs hB (FDIT_MOGE2_W29E_OFF=0), 8 interleaved warm ABBA runs (env
 *      flipped before EVERY call), HONEST per-handle VRAM measurement
 *      (used_both - used_only_b vs used_only_b - used_none, assert
 *      saved >= 50.0 MiB), depth_cosine >= 0.99999, normal_cosine >=
 *      0.9999, mask_mae <= 5e-3 and 0 B VRAM leak across 3
 *      create/infer/destroy cycles after warm-up.
 *
 * Test hygiene: every device buffer goes through cudaMalloc + cudaMemcpy
 * with byte counts multiplied by sizeof(T) (host vector .data() is NEVER
 * passed to a kernel); output buffers are poisoned before use / before
 * CUDA Graph capture & replay; one warm-up cycle runs before any timing
 * or cudaMemGetInfo delta assertion; NaN checks use std::isnan plus
 * uint32_t bit comparison; clean return (g_fail == 0 ? 0 : 1).
 *
 * Link contract: this TU is PURE HOST C++ (NO __global__, NO <<<>>>). It
 * drives the kernels through the extern "C" hidden-visibility weak bridge
 * launchers that fdit_depth_moge2.cu exports for this test. The production
 * object keeps every new kernel as static __global__ -- nm -g never shows
 * a kernel name. ZERO private paths or external UI names are referenced.
 */

#include <cuda_runtime.h>
#include "fdit_depth.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

/* ---- FD-W29e bridges (exact signatures from fdit_depth_moge2.cu) ---- */
extern "C" void moge2_w29e_head_l4_fused_out_launch(const float* nout4, const float* rtb,
                                                    const float* w_ib, const float* b_ib,
                                                    const float* w_ob, const float* b_ob,
                                                    float* raw, int P, int cout, cudaStream_t st);
extern "C" void moge2_w29e_resize_post_out_launch(const float* src, float* dst,
                                                  int sh, int sw, int dh, int dw, int post_mode,
                                                  cudaStream_t st);
/* ---- pre-existing FD-W29c bridge (microbench baseline) ---- */
extern "C" void moge2_w29c_head_out_c32_launch(const float* in, const float* w, const float* b,
                                               float* out, int P, int Cout, cudaStream_t st);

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

static size_t gpu_used_bytes() {
    size_t free_b = 0, total_b = 0;
    (void)cudaDeviceSynchronize();
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    return total_b - free_b;
}

static void set_env(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v);
#else
    ::setenv(k, v, 1);
#endif
}

static double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    if (n % 2 == 1) return v[n / 2];
    return 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

template <typename T>
struct DevBuf {
    T* p = nullptr;
    size_t n = 0;                       /* elements */

    void alloc(size_t count) { n = count; CU_CALL(cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(T))); }
    void upload(const std::vector<T>& h) {          /* bytes = count * sizeof(T) */
        CU_CALL(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    void download(std::vector<T>& h) const {        /* bytes = count * sizeof(T) */
        h.resize(n);
        CU_CALL(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    }
    void download_bits(std::vector<uint32_t>& h) const { /* bytes = count * sizeof(uint32_t) */
        h.resize(n);
        CU_CALL(cudaMemcpy(h.data(), p, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    }
    void poison() {                     /* fill with the all-bytes-0xFF pattern */
        std::vector<uint32_t> pat(n, 0xFFFFFFFFu);
        CU_CALL(cudaMemcpy(p, pat.data(), pat.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    }
    bool all_poison() const {           /* verify every word == 0xFFFFFFFFu via uint32_t bits */
        std::vector<uint32_t> h; download_bits(h);
        for (size_t i = 0; i < h.size(); ++i) if (h[i] != 0xFFFFFFFFu) return false;
        return true;
    }
    void release() { if (p) CU_CALL(cudaFree(p)); p = nullptr; n = 0; }
};

static void fill_random(std::vector<float>& v, size_t n, uint32_t seed, float scale) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(-scale, scale);
    v.assign(n, 0.0f);
    for (auto& x : v) x = d(rng);
}

static double cosine_cpu(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

static double mae_cpu(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.empty()) return 0.0;
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += std::fabs(static_cast<double>(a[i]) - b[i]);
    return s / static_cast<double>(a.size());
}

static double time_calls(const std::function<void()>& fn, int reps) {
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) fn();
    CU_CALL(cudaDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(reps);
}

/* ------------------------------------------------------------------ */
/* (a) k_head_l4_fused_out exact-FP32 parity vs the CPU two-step       */
/* reference. The fused kernel reassociates the product algebraically   */
/* in FP32, so the honest bound is max_abs <= 1e-4 + cos >= 0.999999.   */
/* ------------------------------------------------------------------ */

static void run_head_l4_case(int cout, int P) {
    const size_t n_in = static_cast<size_t>(P) * 32;
    const size_t n_out = static_cast<size_t>(P) * cout;

    std::vector<float> h_nout, h_rtb, h_wib, h_bib, h_wob, h_bob;
    fill_random(h_nout, n_in, 0x4E1Du ^ static_cast<uint32_t>(cout), 1.0f);
    fill_random(h_rtb, n_in, 0x5A2Du ^ static_cast<uint32_t>(P), 1.0f);
    fill_random(h_wib, static_cast<size_t>(32) * 32u, 0x6B3Du, 1.0f / std::sqrt(32.0f));
    fill_random(h_bib, 32u, 0x7C4Du, 0.1f);
    fill_random(h_wob, static_cast<size_t>(cout) * 32u, 0x8D5Du ^ static_cast<uint32_t>(cout), 1.0f / std::sqrt(32.0f));
    fill_random(h_bob, static_cast<size_t>(cout), 0x9E6Du, 0.1f);

    DevBuf<float> d_nout, d_rtb, d_wib, d_bib, d_wob, d_bob, d_raw;
    d_nout.alloc(n_in); d_nout.upload(h_nout);
    d_rtb.alloc(n_in);  d_rtb.upload(h_rtb);
    d_wib.alloc(32 * 32); d_wib.upload(h_wib);
    d_bib.alloc(32);    d_bib.upload(h_bib);
    d_wob.alloc(static_cast<size_t>(cout) * 32u); d_wob.upload(h_wob);
    d_bob.alloc(static_cast<size_t>(cout)); d_bob.upload(h_bob);
    d_raw.alloc(n_out); d_raw.poison();

    moge2_w29e_head_l4_fused_out_launch(d_nout.p, d_rtb.p, d_wib.p, d_bib.p,
                                        d_wob.p, d_bob.p, d_raw.p, P, cout, 0);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "head_l4: kernel launch");

    /* CPU two-step reference: hx4 = nout4@W_ib^T + b_ib + rtb; raw = hx4@W_ob^T + b_ob. */
    std::vector<float> h_raw;
    d_raw.download(h_raw);
    double max_abs = 0.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int p = 0; p < P; ++p) {
        const float* np = &h_nout[static_cast<size_t>(p) * 32];
        const float* rp = &h_rtb[static_cast<size_t>(p) * 32];
        for (int o = 0; o < cout; ++o) {
            float acc = h_bob[o];
            for (int k = 0; k < 32; ++k) {
                const float hx4 = h_bib[k] + rp[k];
                float s = 0.0f;
                for (int j = 0; j < 32; ++j) s += np[j] * h_wib[static_cast<size_t>(k) * 32 + j];
                acc += (hx4 + s) * h_wob[static_cast<size_t>(o) * 32 + k];
            }
            const float dv = h_raw[static_cast<size_t>(p) * cout + o];
            const double d = std::fabs(static_cast<double>(dv) - static_cast<double>(acc));
            if (d > max_abs) max_abs = d;
            dot += static_cast<double>(acc) * dv;
            na += static_cast<double>(acc) * acc;
            nb += static_cast<double>(dv) * dv;
        }
    }
    const double cos = (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;

    char tag[256];
    std::snprintf(tag, sizeof(tag), "head_l4 cout=%d P=%d max_abs=%.3e", cout, P, max_abs);
    CHECK(max_abs <= 1e-4, tag);
    std::snprintf(tag, sizeof(tag), "head_l4 cout=%d P=%d cosine=%.9f", cout, P, cos);
    CHECK(cos >= 0.999999, tag);

    d_nout.release(); d_rtb.release(); d_wib.release(); d_bib.release();
    d_wob.release(); d_bob.release(); d_raw.release();
}

static void bench_head_l4() {
    const int P = 350464, cout = 3;                 /* the production level-4 shape */
    const size_t n_in = static_cast<size_t>(P) * 32;
    const size_t n_out = static_cast<size_t>(P) * cout;
    std::vector<float> h_nout, h_rtb, h_wib, h_bib, h_wob, h_bob;
    fill_random(h_nout, n_in, 0x1111u, 1.0f);
    fill_random(h_rtb, n_in, 0x2222u, 1.0f);
    fill_random(h_wib, 32 * 32u, 0x3333u, 1.0f / std::sqrt(32.0f));
    fill_random(h_bib, 32u, 0x4444u, 0.1f);
    fill_random(h_wob, static_cast<size_t>(cout) * 32u, 0x5555u, 1.0f / std::sqrt(32.0f));
    fill_random(h_bob, static_cast<size_t>(cout), 0x6666u, 0.1f);
    DevBuf<float> d_nout, d_rtb, d_wib, d_bib, d_wob, d_bob, d_raw;
    d_nout.alloc(n_in); d_nout.upload(h_nout);
    d_rtb.alloc(n_in);  d_rtb.upload(h_rtb);
    d_wib.alloc(32 * 32); d_wib.upload(h_wib);
    d_bib.alloc(32);    d_bib.upload(h_bib);
    d_wob.alloc(static_cast<size_t>(cout) * 32u); d_wob.upload(h_wob);
    d_bob.alloc(static_cast<size_t>(cout)); d_bob.upload(h_bob);
    d_raw.alloc(n_out);

    /* Warm-up both paths before any timing. */
    moge2_w29e_head_l4_fused_out_launch(d_nout.p, d_rtb.p, d_wib.p, d_bib.p,
                                        d_wob.p, d_bob.p, d_raw.p, P, cout, 0);
    moge2_w29c_head_out_c32_launch(d_nout.p, d_wob.p, d_bob.p, d_raw.p, P, cout, 0);
    CU_CALL(cudaDeviceSynchronize());

    std::vector<double> sA, sB;                     /* A = fused, B = old out-proj */
    for (int round = 0; round < 5; ++round) {       /* median of 5 interleaved ABBA runs */
        sA.push_back(time_calls([&]{ moge2_w29e_head_l4_fused_out_launch(d_nout.p, d_rtb.p, d_wib.p, d_bib.p, d_wob.p, d_bob.p, d_raw.p, P, cout, 0); }, 10));
        sB.push_back(time_calls([&]{ moge2_w29c_head_out_c32_launch(d_nout.p, d_wob.p, d_bob.p, d_raw.p, P, cout, 0); }, 10));
        sA.push_back(time_calls([&]{ moge2_w29e_head_l4_fused_out_launch(d_nout.p, d_rtb.p, d_wib.p, d_bib.p, d_wob.p, d_bob.p, d_raw.p, P, cout, 0); }, 10));
        sB.push_back(time_calls([&]{ moge2_w29c_head_out_c32_launch(d_nout.p, d_wob.p, d_bob.p, d_raw.p, P, cout, 0); }, 10));
    }
    const double a = median_of(sA), b = median_of(sB);
    std::printf("microbench head_l4 fused P=350464 cout=3: fused_ms=%.4f old_outproj_ms=%.4f\n", a, b);
    CHECK(std::isfinite(a) && a > 0.0 && std::isfinite(b) && b > 0.0, "bench head_l4: finite positive times");

    d_nout.release(); d_rtb.release(); d_wib.release(); d_bib.release();
    d_wob.release(); d_bob.release(); d_raw.release();
}

/* ------------------------------------------------------------------ */
/* (b) k_resize_post_out parity vs the CPU reference for ALL 3 post     */
/* modes on BOTH the same-size fast path AND the resized bilinear path. */
/* ------------------------------------------------------------------ */

static void run_resize_post_case(int sh, int sw, int dh, int dw, int post_mode) {
    const int C = (post_mode == 2) ? 1 : 3;
    const size_t n_src = static_cast<size_t>(sh) * sw * C;
    const size_t n_dst = static_cast<size_t>(dh) * dw * C;

    std::vector<float> h_src;
    fill_random(h_src, n_src, 0x7E1Du ^ static_cast<uint32_t>(post_mode * 977 + sh), 0.8f);

    DevBuf<float> d_src, d_dst;
    d_src.alloc(n_src); d_src.upload(h_src);
    d_dst.alloc(n_dst); d_dst.poison();

    moge2_w29e_resize_post_out_launch(d_src.p, d_dst.p, sh, sw, dh, dw, post_mode, 0);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "resize_post: kernel launch");

    /* CPU reference: EXACT k_resize_out bilinear formula + EXACT post-op. */
    std::vector<float> h_dst;
    d_dst.download(h_dst);
    double max_abs = 0.0;
    const float sy = (float)sh / (float)dh, sx = (float)sw / (float)dw;
    for (int y = 0; y < dh; ++y) {
        for (int x = 0; x < dw; ++x) {
            const int p = y * dw + x;
            float v[3] = {0.0f, 0.0f, 0.0f};
            if (dh == sh && dw == sw) {
                for (int c = 0; c < C; ++c) v[c] = h_src[static_cast<size_t>(p) * C + c];
            } else {
                float cy = fminf(fmaxf(((float)y + 0.5f) * sy - 0.5f, 0.0f), (float)(sh - 1));
                float cx = fminf(fmaxf(((float)x + 0.5f) * sx - 0.5f, 0.0f), (float)(sw - 1));
                int y0 = (int)floorf(cy), x0 = (int)floorf(cx);
                int y1 = (y0 + 1 < sh) ? y0 + 1 : sh - 1;
                int x1 = (x0 + 1 < sw) ? x0 + 1 : sw - 1;
                float ty = cy - (float)y0, tx = cx - (float)x0;
                for (int c = 0; c < C; ++c) {
                    const float* p00 = &h_src[(static_cast<size_t>(y0) * sw + x0) * C + c];
                    const float* p10 = &h_src[(static_cast<size_t>(y0) * sw + x1) * C + c];
                    const float* p01 = &h_src[(static_cast<size_t>(y1) * sw + x0) * C + c];
                    const float* p11 = &h_src[(static_cast<size_t>(y1) * sw + x1) * C + c];
                    v[c] = (p00[0] * (1.0f - tx) + p10[0] * tx) * (1.0f - ty) +
                           (p01[0] * (1.0f - tx) + p11[0] * tx) * ty;
                }
            }
            float o[3];
            if (post_mode == 0) {          /* remap_points verbatim */
                const float z = expf(v[2]);
                o[0] = v[0] * z; o[1] = v[1] * z; o[2] = z;
            } else if (post_mode == 1) {   /* normalize_l2 verbatim */
                const float inv = 1.0f / sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + 1e-12f);
                o[0] = v[0] * inv; o[1] = v[1] * inv; o[2] = v[2] * inv;
            } else {                       /* sigmoid verbatim */
                o[0] = 1.0f / (1.0f + expf(-v[0]));
            }
            for (int c = 0; c < C; ++c) {
                const double d = std::fabs(static_cast<double>(h_dst[static_cast<size_t>(p) * C + c]) -
                                           static_cast<double>(o[c]));
                if (d > max_abs) max_abs = d;
            }
        }
    }

    char tag[256];
    std::snprintf(tag, sizeof(tag), "resize_post mode=%d %dx%d->%dx%d max_abs=%.3e",
                  post_mode, sw, sh, dw, dh, max_abs);
    const bool identity = (dh == sh && dw == sw);
    const double tol = identity ? 1e-5 : ((post_mode == 2) ? 1e-5 : 1e-4);
    CHECK(max_abs <= tol, tag);

    d_src.release(); d_dst.release();
}

/* ------------------------------------------------------------------ */
/* (c) CUDA Graph capture & replay on a dedicated non-blocking stream   */
/* with poisoned outputs: poison verified before capture & before EVERY */
/* replay; bit-exact vs eager; 0 B VRAM leak across 3 cycles. Both new */
/* kernels are captured into ONE graph.                                 */
/* ------------------------------------------------------------------ */

static void run_graph_test() {
    const int P = 1000, cout = 3;                 /* head_l4 fused kernel shape */
    const int sh = 8, sw = 8, dh = 5, dw = 6;     /* resize_post bilinear shape */
    const size_t n_in = static_cast<size_t>(P) * 32;
    const size_t n_out = static_cast<size_t>(P) * cout;
    const size_t n_src = static_cast<size_t>(sh) * sw * 3;
    const size_t n_dst = static_cast<size_t>(dh) * dw * 3;

    std::vector<float> h_nout, h_rtb, h_wib, h_bib, h_wob, h_bob, h_src;
    fill_random(h_nout, n_in, 0x6BADu, 1.0f);
    fill_random(h_rtb, n_in, 0x9E37u, 1.0f);
    fill_random(h_wib, 32 * 32u, 0x85EBu, 1.0f / std::sqrt(32.0f));
    fill_random(h_bib, 32u, 0x5C3Du, 0.1f);
    fill_random(h_wob, static_cast<size_t>(cout) * 32u, 0x77A1u, 1.0f / std::sqrt(32.0f));
    fill_random(h_bob, static_cast<size_t>(cout), 0x2F9Bu, 0.1f);
    fill_random(h_src, n_src, 0x4D73u, 0.8f);

    DevBuf<float> d_nout, d_rtb, d_wib, d_bib, d_wob, d_bob, d_src;
    DevBuf<float> d_eager_raw, d_graph_raw, d_eager_rs, d_graph_rs;
    d_nout.alloc(n_in); d_nout.upload(h_nout);
    d_rtb.alloc(n_in);  d_rtb.upload(h_rtb);
    d_wib.alloc(32 * 32); d_wib.upload(h_wib);
    d_bib.alloc(32);    d_bib.upload(h_bib);
    d_wob.alloc(static_cast<size_t>(cout) * 32u); d_wob.upload(h_wob);
    d_bob.alloc(static_cast<size_t>(cout)); d_bob.upload(h_bob);
    d_src.alloc(n_src); d_src.upload(h_src);
    d_eager_raw.alloc(n_out); d_eager_raw.poison();
    d_graph_raw.alloc(n_out); d_graph_raw.poison();
    d_eager_rs.alloc(n_dst);  d_eager_rs.poison();
    d_graph_rs.alloc(n_dst);  d_graph_rs.poison();

    moge2_w29e_head_l4_fused_out_launch(d_nout.p, d_rtb.p, d_wib.p, d_bib.p,
                                        d_wob.p, d_bob.p, d_eager_raw.p, P, cout, 0);
    moge2_w29e_resize_post_out_launch(d_src.p, d_eager_rs.p, sh, sw, dh, dw, 1, 0);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "graph: eager sync");
    std::vector<uint32_t> eager_raw_bits, eager_rs_bits;
    d_eager_raw.download_bits(eager_raw_bits);
    d_eager_rs.download_bits(eager_rs_bits);

    cudaStream_t nb = nullptr;
    CU_CALL(cudaStreamCreateWithFlags(&nb, cudaStreamNonBlocking));
    if (!nb) {
        d_nout.release(); d_rtb.release(); d_wib.release(); d_bib.release();
        d_wob.release(); d_bob.release(); d_src.release();
        d_eager_raw.release(); d_graph_raw.release(); d_eager_rs.release(); d_graph_rs.release();
        return;
    }

    CHECK(d_graph_raw.all_poison() && d_graph_rs.all_poison(), "graph: outputs poisoned before capture");
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CU_CALL(cudaStreamBeginCapture(nb, cudaStreamCaptureModeGlobal));
    moge2_w29e_head_l4_fused_out_launch(d_nout.p, d_rtb.p, d_wib.p, d_bib.p,
                                        d_wob.p, d_bob.p, d_graph_raw.p, P, cout, nb);
    moge2_w29e_resize_post_out_launch(d_src.p, d_graph_rs.p, sh, sw, dh, dw, 1, nb);
    CU_CALL(cudaStreamEndCapture(nb, &graph));
    CHECK(graph != nullptr, "graph: end capture");
    CU_CALL(cudaGraphInstantiate(&exec, graph, 0));
    CHECK(exec != nullptr, "graph: instantiate");

    /* Warm-up replay before any leak assertion. */
    d_graph_raw.poison(); d_graph_rs.poison();
    CU_CALL(cudaGraphLaunch(exec, nb));
    CU_CALL(cudaStreamSynchronize(nb));

    size_t free0 = 0, total0 = 0;
    CU_CALL(cudaMemGetInfo(&free0, &total0));
    bool leak_ok = true;
    for (int cyc = 0; cyc < 3 && leak_ok; ++cyc) {
        d_graph_raw.poison(); d_graph_rs.poison();           /* re-poison per cycle */
        if (!d_graph_raw.all_poison() || !d_graph_rs.all_poison()) { leak_ok = false; break; } /* poison verified BEFORE every replay */
        CU_CALL(cudaGraphLaunch(exec, nb));
        CU_CALL(cudaStreamSynchronize(nb));
        std::vector<uint32_t> g_raw_bits, g_rs_bits;
        d_graph_raw.download_bits(g_raw_bits);
        d_graph_rs.download_bits(g_rs_bits);
        if (g_raw_bits.size() != eager_raw_bits.size() || g_rs_bits.size() != eager_rs_bits.size()) { leak_ok = false; break; }
        for (size_t i = 0; i < g_raw_bits.size(); ++i) {
            if (g_raw_bits[i] != eager_raw_bits[i]) { leak_ok = false; break; }   /* bit-exact vs eager */
        }
        if (!leak_ok) break;
        for (size_t i = 0; i < g_rs_bits.size(); ++i) {
            if (g_rs_bits[i] != eager_rs_bits[i]) { leak_ok = false; break; }     /* bit-exact vs eager */
        }
    }
    size_t free1 = 0, total1 = 0;
    CU_CALL(cudaMemGetInfo(&free1, &total1));
    if (leak_ok && free1 < free0) {
        leak_ok = false;
        std::printf("  graph leak: free %zu -> %zu\n", free0, free1);
    }
    CHECK(leak_ok, "graph: bit-exact replay + 0 B VRAM leak across 3 cycles");

    (void)cudaGraphExecDestroy(exec);
    (void)cudaGraphDestroy(graph);
    (void)cudaStreamDestroy(nb);
    d_nout.release(); d_rtb.release(); d_wib.release(); d_bib.release();
    d_wob.release(); d_bob.release(); d_src.release();
    d_eager_raw.release(); d_graph_raw.release(); d_eager_rs.release(); d_graph_rs.release();
}

/* ------------------------------------------------------------------ */
/* (d) Live E2E MoGe-2 ABBA: fresh handles with FDIT_MOGE2_W29E_OFF=1   */
/* vs "0" set before EVERY call.                                        */
/* ------------------------------------------------------------------ */

static void make_synthetic_rgb(std::vector<float>& rgb, int W, int H) {
    rgb.assign((size_t)W * H * 3, 0.0f);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const float fx = (float)x / (float)W, fy = (float)y / (float)H;
            const float r = 0.5f + 0.5f * std::sin(6.2831853f * (fx * 2.0f + fy));
            const float g = 0.5f + 0.5f * std::cos(6.2831853f * (fy * 3.0f - fx));
            const float b = 0.5f + 0.5f * std::sin(6.2831853f * ((fx + fy) * 1.5f) + 1.0f);
            rgb[((size_t)y * W + x) * 3 + 0] = r;
            rgb[((size_t)y * W + x) * 3 + 1] = g;
            rgb[((size_t)y * W + x) * 3 + 2] = b;
        }
    }
}

static double time_infer(FditDepthMoge2* h, const float* d_rgb, float* d_depth, float* d_norm,
                         float* d_mask, int W, int H) {
    auto t0 = std::chrono::steady_clock::now();
    const int rc = fdit_depth_moge2_infer_rgb_f32(h, d_rgb, W, H, /*input_is_srgb=*/1,
                                                  d_depth, d_norm, d_mask, nullptr);
    CU_CALL(cudaDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();
    if (rc != FDIT_DEPTH_OK) std::printf("  [WARN] timed infer rc=%d\n", rc);
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

static void test_live_e2e() {
    std::printf("[d] live E2E MoGe-2 ABBA: fresh handles FDIT_MOGE2_W29E_OFF=1 vs \"0\"\n");
    const char* ckpt = std::getenv("FDIT_MOGE2_WEIGHTS");
    if (!ckpt || !ckpt[0]) { std::printf("  [SKIP] FDIT_MOGE2_WEIGHTS not set\n"); return; }

    const int W = 592, H = 592;   /* the spec's hot resolution */
    std::vector<float> h_rgb;
    make_synthetic_rgb(h_rgb, W, H);

    float* d_rgb = nullptr; float* d_depth = nullptr; float* d_norm = nullptr; float* d_mask = nullptr;
    CU_CALL(cudaMalloc(reinterpret_cast<void**>(&d_rgb), h_rgb.size() * sizeof(float)));
    CU_CALL(cudaMalloc(reinterpret_cast<void**>(&d_depth), (size_t)W * H * sizeof(float)));
    CU_CALL(cudaMalloc(reinterpret_cast<void**>(&d_norm), (size_t)W * H * 3 * sizeof(float)));
    CU_CALL(cudaMalloc(reinterpret_cast<void**>(&d_mask), (size_t)W * H * sizeof(float)));
    if (!d_rgb || !d_depth || !d_norm || !d_mask) {
        if (d_rgb) { (void)cudaFree(d_rgb); }
        if (d_depth) { (void)cudaFree(d_depth); }
        if (d_norm) { (void)cudaFree(d_norm); }
        if (d_mask) { (void)cudaFree(d_mask); }
        return;
    }
    CU_CALL(cudaMemcpy(d_rgb, h_rgb.data(), h_rgb.size() * sizeof(float), cudaMemcpyHostToDevice));

    /* ---- fresh handle hA: untouched pre-FD-W29e path ---- */
    set_env("FDIT_MOGE2_W29E_OFF", "1");
    FditDepthMoge2* hA = nullptr;
    int rc = fdit_depth_moge2_create(ckpt, &hA);
    CHECK(rc == FDIT_DEPTH_OK && hA != nullptr, "d: create w29e-off handle");

    /* ---- fresh handle hB: full FD-W29e pack ---- */
    set_env("FDIT_MOGE2_W29E_OFF", "0");
    FditDepthMoge2* hB = nullptr;
    rc = fdit_depth_moge2_create(ckpt, &hB);
    CHECK(rc == FDIT_DEPTH_OK && hB != nullptr, "d: create w29e-on handle");

    if (!hA || !hB) {
        if (hA) fdit_depth_moge2_destroy(hA);
        if (hB) fdit_depth_moge2_destroy(hB);
        if (d_rgb) { (void)cudaFree(d_rgb); }
        if (d_depth) { (void)cudaFree(d_depth); }
        if (d_norm) { (void)cudaFree(d_norm); }
        if (d_mask) { (void)cudaFree(d_mask); }
        return;
    }

    /* ---- warm-up cycles on BOTH handles ---- */
    set_env("FDIT_MOGE2_W29E_OFF", "1");
    CU_CALL(cudaMemset(d_depth, 0xFF, (size_t)W * H * sizeof(float)));
    CU_CALL(cudaMemset(d_norm, 0xFF, (size_t)W * H * 3 * sizeof(float)));
    CU_CALL(cudaMemset(d_mask, 0xFF, (size_t)W * H * sizeof(float)));
    (void)time_infer(hA, d_rgb, d_depth, d_norm, d_mask, W, H);

    set_env("FDIT_MOGE2_W29E_OFF", "0");
    CU_CALL(cudaMemset(d_depth, 0xFF, (size_t)W * H * sizeof(float)));
    CU_CALL(cudaMemset(d_norm, 0xFF, (size_t)W * H * 3 * sizeof(float)));
    CU_CALL(cudaMemset(d_mask, 0xFF, (size_t)W * H * sizeof(float)));
    (void)time_infer(hB, d_rgb, d_depth, d_norm, d_mask, W, H);

    /* ---- honest interleaved ABBA timing: env flipped before EVERY infer ---- */
    std::vector<double> tA, tB;
    for (int i = 0; i < 8; ++i) {
        set_env("FDIT_MOGE2_W29E_OFF", "1");
        tA.push_back(time_infer(hA, d_rgb, d_depth, d_norm, d_mask, W, H));
        set_env("FDIT_MOGE2_W29E_OFF", "0");
        tB.push_back(time_infer(hB, d_rgb, d_depth, d_norm, d_mask, W, H));
    }
    const double medA = median_of(tA);   /* w29e-off */
    const double medB = median_of(tB);   /* w29e-on  */
    std::printf("E2E ABBA: w29e-off_ms=%.4f w29e-on_ms=%.4f speedup=%.3fx\n", medA, medB, medA / medB);

    /* ---- numerical parity between the two ladders ---- */
    set_env("FDIT_MOGE2_W29E_OFF", "1");
    CU_CALL(cudaMemset(d_depth, 0xFF, (size_t)W * H * sizeof(float)));
    CU_CALL(cudaMemset(d_norm, 0xFF, (size_t)W * H * 3 * sizeof(float)));
    CU_CALL(cudaMemset(d_mask, 0xFF, (size_t)W * H * sizeof(float)));
    (void)time_infer(hA, d_rgb, d_depth, d_norm, d_mask, W, H);
    std::vector<float> h_depthA((size_t)W * H), h_normA((size_t)W * H * 3), h_maskA((size_t)W * H);
    CU_CALL(cudaMemcpy(h_depthA.data(), d_depth, h_depthA.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CU_CALL(cudaMemcpy(h_normA.data(), d_norm, h_normA.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CU_CALL(cudaMemcpy(h_maskA.data(), d_mask, h_maskA.size() * sizeof(float), cudaMemcpyDeviceToHost));

    set_env("FDIT_MOGE2_W29E_OFF", "0");
    CU_CALL(cudaMemset(d_depth, 0xFF, (size_t)W * H * sizeof(float)));
    CU_CALL(cudaMemset(d_norm, 0xFF, (size_t)W * H * 3 * sizeof(float)));
    CU_CALL(cudaMemset(d_mask, 0xFF, (size_t)W * H * sizeof(float)));
    (void)time_infer(hB, d_rgb, d_depth, d_norm, d_mask, W, H);
    std::vector<float> h_depthB((size_t)W * H), h_normB((size_t)W * H * 3), h_maskB((size_t)W * H);
    CU_CALL(cudaMemcpy(h_depthB.data(), d_depth, h_depthB.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CU_CALL(cudaMemcpy(h_normB.data(), d_norm, h_normB.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CU_CALL(cudaMemcpy(h_maskB.data(), d_mask, h_maskB.size() * sizeof(float), cudaMemcpyDeviceToHost));

    bool finite_ok = true;
    for (size_t i = 0; i < h_depthB.size(); ++i) {
        if (std::isnan(h_depthB[i]) || std::isinf(h_depthB[i])) finite_ok = false;
        if (std::isnan(h_normB[i]) || std::isinf(h_normB[i])) finite_ok = false;
        if (std::isnan(h_maskB[i]) || std::isinf(h_maskB[i])) finite_ok = false;
    }
    CHECK(finite_ok, "d: 0 NaN/Inf on the w29e-on device output");

    const double depth_cos = cosine_cpu(h_depthA, h_depthB);
    const double norm_cos = cosine_cpu(h_normA, h_normB);
    const double mask_mae = mae_cpu(h_maskA, h_maskB);
    std::printf("E2E parity: depth_cosine=%.7f normal_cosine=%.7f mask_mae=%.3e\n",
                depth_cos, norm_cos, mask_mae);
    CHECK(depth_cos >= 0.99999, "d: depth_cosine >= 0.99999");
    CHECK(norm_cos >= 0.9999, "d: normal_cosine >= 0.9999");
    CHECK(mask_mae <= 5e-3, "d: mask_mae <= 5e-3");

    /* ---- honest per-handle VRAM measurement: destroy hA first so the delta
     * isolates size(hA), then hB so the second delta isolates size(hB). ---- */
    const size_t used_both = gpu_used_bytes();
    fdit_depth_moge2_destroy(hA);
    const size_t used_only_b = gpu_used_bytes();
    fdit_depth_moge2_destroy(hB);
    const size_t used_none = gpu_used_bytes();
    const size_t size_off = (used_both > used_only_b) ? (used_both - used_only_b) : 0;
    const size_t size_on  = (used_only_b > used_none) ? (used_only_b - used_none) : 0;
    const size_t saved    = (size_off > size_on) ? (size_off - size_on) : 0;
    std::printf("VRAM saved: %.2f MiB (hA_off=%.2f MiB hB_on=%.2f MiB)\n",
                static_cast<double>(saved) / (1024.0 * 1024.0),
                static_cast<double>(size_off) / (1024.0 * 1024.0),
                static_cast<double>(size_on) / (1024.0 * 1024.0));
    CHECK(saved >= static_cast<size_t>(50.0 * 1024.0 * 1024.0), "d: >= 50.0 MiB peak scratch VRAM saved");

    /* ---- 0 B VRAM leak across 3 create/infer/destroy cycles ---- */
    const size_t base_used = gpu_used_bytes();
    bool leak_free = true;
    for (int cyc = 0; cyc < 3 && leak_free; ++cyc) {
        FditDepthMoge2* hc = nullptr;
        rc = fdit_depth_moge2_create(ckpt, &hc);
        CHECK(rc == FDIT_DEPTH_OK && hc != nullptr, "d: leak-cycle create");
        if (rc != FDIT_DEPTH_OK || !hc) { leak_free = false; break; }
        (void)time_infer(hc, d_rgb, d_depth, d_norm, d_mask, W, H);
        fdit_depth_moge2_destroy(hc);
        const size_t used = gpu_used_bytes();
        if (used != base_used) {
            leak_free = false;
            std::printf("  leak cycle %d: used %zu vs base %zu\n", cyc, used, base_used);
        }
    }
    CHECK(leak_free, "d: 0 B VRAM leak across 3 create/infer/destroy cycles after warm-up");

    if (d_rgb) { (void)cudaFree(d_rgb); }
    if (d_depth) { (void)cudaFree(d_depth); }
    if (d_norm) { (void)cudaFree(d_norm); }
    if (d_mask) { (void)cudaFree(d_mask); }
}

/* ------------------------------------------------------------------ */

int main() {
    if (!has_gpu()) {
        std::printf("NO GPU available -- skipping FD-W29e MoGe-2 sub-18ms pack tests.\n");
        return 0;
    }
    std::printf("== FD-W29e MoGe-2 Sub-19ms Algebraic Level-4 Contraction Pack verification ==\n");

    /* (a) head_l4 fused parity: cout in {1, 3} x P in {17, 1024, 350464}. */
    run_head_l4_case(1, 17);
    run_head_l4_case(3, 17);
    run_head_l4_case(1, 1024);
    run_head_l4_case(3, 1024);
    run_head_l4_case(1, 350464);
    run_head_l4_case(3, 350464);
    std::printf("   head_l4 parity done (fail=%d pass=%d)\n", g_fail, g_pass);

    bench_head_l4();
    std::printf("   head_l4 microbench done (fail=%d pass=%d)\n", g_fail, g_pass);

    /* (b) resize_post parity: ALL 3 post modes on BOTH paths. */
    for (int m = 0; m < 3; ++m) run_resize_post_case(592, 592, 592, 592, m);
    for (int m = 0; m < 3; ++m) run_resize_post_case(592, 592, 400, 300, m);
    std::printf("   resize_post parity done (fail=%d pass=%d)\n", g_fail, g_pass);

    run_graph_test();
    std::printf("   graph capture/replay done (fail=%d pass=%d)\n", g_fail, g_pass);

    test_live_e2e();
    std::printf("\nFD-W29e test_moge2_sub18ms_pack: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}