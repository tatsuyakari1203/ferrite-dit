/* Ferrite-DiT Wave FD-W25a — test_skin_blotch_v8.cpp
 * Standalone verification suite for the V8 3-Band OKLab Optical Skin-Blotch Evening &
 * Chain-Shielded Frequency Equalizer (fdit_skin_blotch_v8). Covers every contract item:
 *   - POD layout pins (sizeof == 64 / alignof == 4) + documented defaults + NULL-safe no-op
 *   - API validation codes (-1 NULL required args, -2 dims/cfg/alignment/partial-overlap)
 *   - Exact 0-ULP passthrough at opacity == 0 (bit patterns compared as uint32_t; NaN/Inf/
 *     3e38f survive untouched even with a chain mask present; dst == src is a zero-cost no-op)
 *   - CPU golden parity <= 8e-5 over the full pipeline (sRGB decode, OKLab extract, replicate-padded
 *     sliding-window variance box, separable Gaussian UHF blur, dual-scale fused He guided filters,
 *     chroma guided evening + angel-tan cool shift, 18-iter chroma gamut bisection inside [0,max_lin],
 *     display-domain opacity blend, chain bit shield), for BOTH standard and is_angel_tan modes with
 *     protect + chain masks active and poisoned-output coverage
 *   - Exact 0-ULP d_chain_mask > 0.15f pixel preservation (uint32 bit equality even with the full
 *     blotch lift cranked to maximum strength)
 *   - Synthetic skin-blotch + pore test: sunken blotch dip std decreases by >= 15%, highlights are
 *     NEVER darkened (L_out >= L0 - 1e-4), fine UHF pore delta preserved (>= 99% high-pass std ratio)
 *   - In-place (dst == src) bitwise identical to out-of-place (uint32 pattern compare)
 *   - CUDA Graph capture/replay: poisoned dst before capture AND every replay, bitwise-stable replays
 *   - 0 B VRAM leak: warm up once, then assert cudaMemGetInfo delta == 0 across 3 repeated cycles
 *   - 26MP (6240x4160) latency bench < 25.0 ms (mean of 5 event-timed iterations after warmup)
 * CUDA test hygiene honored throughout: every kernel-facing buffer is cudaMalloc'd device memory
 * uploaded with cudaMemcpyHostToDevice (host vectors NEVER reach a kernel); every cudaMemcpy byte
 * count is an explicit sizeof(T) product; output buffers are poisoned before apply/capture/replay;
 * the leak bench warms up once before asserting delta == 0; NaN checks use std::isnan and NaN-bit
 * comparisons use uint32_t equality (never `x != NAN`).
 */

#include "fdit_skin_blotch_v8.h"

#include <cuda_runtime.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

/* ------------------------------------------------------------------ */
/* Tiny check harness (house style). */
/* ------------------------------------------------------------------ */

static int g_checks = 0;
static int g_fails  = 0;
static int g_sec_base = 0;

#define CHECK(cond, msg)                                                        \
    do {                                                                        \
        ++g_checks;                                                             \
        if (!(cond)) { ++g_fails;                                               \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg)); }       \
    } while (0)

#define CUDA_OK(call)                                                           \
    do {                                                                        \
        cudaError_t e_ = (call);                                                \
        if (e_ != cudaSuccess) { ++g_fails;                                     \
            std::printf("CUDA FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__,      \
                        #call, cudaGetErrorString(e_)); }                       \
    } while (0)

static void sec_begin() { g_sec_base = g_fails; }
static void sec(const char* name) {
    std::printf("%s %s\n", (g_fails == g_sec_base) ? "PASS" : "FAIL", name);
}

/* Deterministic PRNG (splitmix64) — reproducible test imagery everywhere. */
static uint64_t fd_t_sm64(uint64_t* s) {
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
static float fd_t_unif(uint64_t* s) {                    /* [0,1) */
    return (float)((fd_t_sm64(s) >> 11) * (1.0 / 9007199254740992.0));
}

/* ------------------------------------------------------------------ */
/* Device buffer helpers — ALL kernel-facing memory is cudaMalloc'd here; host vectors are never */
/* passed to any kernel. Every transfer byte count carries an explicit sizeof(T) product.        */
/* ------------------------------------------------------------------ */

static float* dev_upload(const std::vector<float>& h) {
    float* d = nullptr;
    CUDA_OK(cudaMalloc(&d, h.size() * sizeof(float)));          /* explicit sizeof product */
    if (!h.empty()) CUDA_OK(cudaMemcpy(d, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
    return d;
}

static void dev_download(const float* d, std::vector<float>& h, size_t n) {
    h.assign(n, 0.0f);
    if (n) CUDA_OK(cudaMemcpy(h.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost));
}

/* Poison a device float buffer with the 0xFFFFFFFF byte pattern (== quiet-NaN float bits). */
static void dev_poison_nan(float* d, size_t n_floats) {
    CUDA_OK(cudaMemset(d, 0xFF, n_floats * sizeof(float)));     /* explicit sizeof product */
}

/* Upload raw bit patterns (uint32 view) into a device float buffer. */
static float* dev_upload_bits(const std::vector<uint32_t>& bits) {
    float* d = nullptr;
    CUDA_OK(cudaMalloc(&d, bits.size() * sizeof(uint32_t)));    /* == bits.size()*sizeof(float) */
    if (!bits.empty()) CUDA_OK(cudaMemcpy(d, bits.data(), bits.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    return d;
}

static void dev_download_bits(const float* d, std::vector<uint32_t>& bits, size_t n) {
    bits.assign(n, 0u);
    if (n) CUDA_OK(cudaMemcpy(bits.data(), d, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
}

/* ------------------------------------------------------------------ */
/* CPU golden reference — mirrors the device math line-for-line (same constants, same operation   */
/* order, same NaN-safe idioms, same sliding-window chunking). Host-only: runs on plain vectors,  */
/* never touches CUDA.                                                                           */
/* ------------------------------------------------------------------ */

#define FD_T_CHUNK 256                                /* mirrors FD_SB_CHUNK in the .cu kernels */
#define FD_T_VCHUNK 512                                /* mirrors FD_SB_VCHUNK in the .cu kernels */

static inline float t_clamp01(float v) {                 /* mirror fd_sb_clamp01 */
    if (!std::isfinite(v)) return 0.0f;
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

/* Argument order pinned to the kernel helper: (e0, e1, x) — every call site passes (lo, hi, value). */
static inline float t_sstep(float e0, float e1, float x) {   /* mirror fd_sb_sstep */
    float t = (x - e0) / (e1 - e0);
    t = t < 0.0f ? 0.0f : (t > 1.0f ? 1.0f : t);
    return t * t * (3.0f - 2.0f * t);
}

static inline float t_pow_fast(float x, float y) {           /* mirror fd_sb_pow_fast */
    if (!(x > 0.0f)) return 0.0f;
    return exp2f(y * log2f(x));
}

static inline float t_srgb_to_linear(float c) {              /* mirror fd_sb_srgb_to_linear */
    return c <= 0.04045f ? c * (1.0f / 12.92f)
                         : t_pow_fast((c + 0.055f) * (1.0f / 1.055f), 2.4f);
}

static inline float t_linear_to_srgb(float c) {              /* mirror fd_sb_linear_to_srgb */
    return c <= 0.0031308f ? c * 12.92f
                           : 1.055f * t_pow_fast(c, 1.0f / 2.4f) - 0.055f;
}

static inline void t_oklab_fwd(float r, float g, float b, float& L, float& A, float& B) {
    float l = 0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b;
    float m = 0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b;
    float s = 0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b;
    l = cbrtf(l); m = cbrtf(m); s = cbrtf(s);
    L = 0.2104542553f * l + 0.7936177850f * m - 0.0040720468f * s;
    A = 1.9779984951f * l - 2.4285922050f * m + 0.4505937099f * s;
    B = 0.0259040371f * l + 0.7827717662f * m - 0.8086757660f * s;
}

static inline void t_oklab_inv(float L, float A, float B, float& r, float& g, float& b) {
    float l_ = L + 0.3963377774f * A + 0.2158037573f * B;
    float m_ = L - 0.1055613458f * A - 0.0638541728f * B;
    float s_ = L - 0.0894841775f * A - 1.2914855480f * B;
    float l = l_ * l_ * l_, m = m_ * m_ * m_, s = s_ * s_ * s_;
    r =  4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s;
    g = -1.2684380046f * l + 2.6097574011f * m - 0.3413193963f * s;
    b = -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s;
}

static inline bool t_gamut_ok(float L, float A, float B, float max_lin) {   /* mirror fd_sb_gamut_ok */
    float r, g, b;
    t_oklab_inv(L, A, B, r, g, b);
    return r >= 0.0f && r <= max_lin && g >= 0.0f && g <= max_lin && b >= 0.0f && b <= max_lin;
}

/* Derived radii / Gaussian parameters — EXACT mirror of the host-side formulas in the .cu apply(). */
struct SbParams {
    int rg, r_var, r_mid, r_broad;
    float sig, sig2inv, inv_sw;
    std::vector<float> w;                     /* Gaussian weight table [2*rg+1] */
};

static SbParams t_params(int W, int H, const FditSkinBlotchV8Config& cfg) {
    SbParams p;
    const int mn = W < H ? W : H;
    float s_res = (float)mn / 4160.0f;                   /* UNCLAMPED per contract: only sig is floored */
    p.sig = cfg.sigma_uhf_4k * s_res;
    if (p.sig < 1.1f) p.sig = 1.1f;
    if (p.sig > 16.0f) p.sig = 16.0f;
    p.rg = (int)ceilf(3.0f * p.sig);
    if (p.rg < 1) p.rg = 1;
    if (p.rg > 48) p.rg = 48;
    p.sig2inv = (float)(1.0 / (2.0 * (double)p.sig * (double)p.sig));

    double sw_sum = 0.0;
    for (int d = -p.rg; d <= p.rg; ++d) {
        const double dd = (double)d;
        sw_sum += exp(-(dd * dd) / (2.0 * (double)p.sig * (double)p.sig));
    }
    p.inv_sw = (float)(1.0 / sw_sum);

    p.w.assign((size_t)(2 * p.rg + 1), 0.0f);
    for (int i = 0; i < 2 * p.rg + 1; ++i) {
        const int d = i - p.rg;
        p.w[i] = (float)exp(-((double)d * d) * (double)p.sig2inv);
    }

    p.r_var   = 10 * s_res >= 3.0f ? (int)lroundf(10.0f * s_res) : 3;
    p.r_mid   = (int)lroundf(cfg.r_mid_4k * s_res);   if (p.r_mid   < 4) p.r_mid   = 4;
    p.r_broad = (int)lroundf(cfg.r_broad_4k * s_res); if (p.r_broad < 8) p.r_broad = 8;
    return p;
}

/* Separable Gaussian passes mirroring fd_sb_k_gauss_h / fd_sb_k_gauss_v. */
static void t_gauss_h(const std::vector<float>& in, std::vector<float>& out,
                      int W, int H, const SbParams& p) {
    out.assign(in.size(), 0.0f);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            float acc = 0.0f;
            for (int d = -p.rg; d <= p.rg; ++d) {
                int cx = x + d; cx = cx < 0 ? 0 : (cx >= W ? W - 1 : cx);
                acc += p.w[d + p.rg] * in[(size_t)y * W + (size_t)cx];
            }
            out[(size_t)y * W + (size_t)x] = acc * p.inv_sw;
        }
}

static void t_gauss_v(const std::vector<float>& in, std::vector<float>& out,
                      int W, int H, const SbParams& p) {
    out.assign(in.size(), 0.0f);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            float acc = 0.0f;
            for (int d = -p.rg; d <= p.rg; ++d) {
                int cy = y + d; cy = cy < 0 ? 0 : (cy >= H ? H - 1 : cy);
                acc += p.w[d + p.rg] * in[(size_t)cy * W + (size_t)x];
            }
            out[(size_t)y * W + (size_t)x] = acc * p.inv_sw;
        }
}

/* Horizontal replicate-padded box — EXACT mirror of fd_sb_k_boxh / fd_sb_k_decode_varh: same stage
 * modes AND the same per-column ASCENDING tap order as the device's SMEM window sum (lane x sums
 * staged taps [x-R .. x+R] in ascending column order), so the FP32 accumulation matches bitwise. */
static void t_boxh(const std::vector<float>& in0, const std::vector<float>& in1,
                   std::vector<float>& o0, std::vector<float>& o1, int W, int H, int R, int mode) {
    const float invn = 1.0f / (float)(2 * R + 1);
    o0.assign(in0.size(), 0.0f);
    o1.assign(in0.size(), 0.0f);
    for (int row = 0; row < H; ++row) {
        const float* r0 = &in0[(size_t)row * W];
        const float* r1 = &in1[(size_t)row * W];
        float* w0 = &o0[(size_t)row * W];
        float* w1 = &o1[(size_t)row * W];
        for (int x = 0; x < W; ++x) {
            float acc0 = 0.0f, acc1 = 0.0f;
            for (int i = x - R; i <= x + R; ++i) {
                int g = i < 0 ? 0 : (i >= W ? W - 1 : i);
                float v0, v1;
                if (mode == 0) { v0 = r0[g]; v1 = v0 * v0; }
                else if (mode == 1) { v0 = r0[g]; v1 = r1[g]; }
                else { const float s = r0[g]; v0 = s; v1 = r1[g] * s; }
                acc0 += v0; acc1 += v1;
            }
            w0[x] = acc0 * invn; w1[x] = acc1 * invn;
        }
    }
}

/* Vertical variance composition — EXACT mirror of fd_sb_k_boxv mode 0. */
static void t_boxv_var(const std::vector<float>& hmL, const std::vector<float>& hmL2,
                       std::vector<float>& var_out, int W, int H, int R) {
    const int nrc = (H + FD_T_VCHUNK - 1) / FD_T_VCHUNK;
    const float invn = 1.0f / (float)(2 * R + 1);
    var_out.assign(hmL.size(), 0.0f);
    for (int gx = 0; gx < W; ++gx) {
        for (int rc = 0; rc < nrc; ++rc) {
            const int y0 = rc * FD_T_VCHUNK;
            const int ye = y0 + FD_T_VCHUNK < H ? y0 + FD_T_VCHUNK : H;
            float s0 = 0.0f, s1 = 0.0f;
            for (int j = y0 - R; j <= y0 + R; ++j) {
                int gy = j < 0 ? 0 : (j >= H ? H - 1 : j);
                const size_t o = (size_t)gy * W + (size_t)gx;
                s0 += hmL[o]; s1 += hmL2[o];
            }
            for (int y = y0; y < ye; ++y) {
                const size_t o = (size_t)y * W + (size_t)gx;
                const float m0 = s0 * invn, m1 = s1 * invn;
                float var = m1 - m0 * m0; if (!(var > 0.0f)) var = 0.0f;
                var_out[o] = var;
                if (y + 1 < ye) {
                    int ai = y + 1 + R; ai = ai >= H ? H - 1 : ai;
                    int ri = y - R;     ri = ri < 0 ? 0 : ri;
                    const size_t oa = (size_t)ai * W + (size_t)gx;
                    const size_t orw = (size_t)ri * W + (size_t)gx;
                    s0 += hmL[oa] - hmL[orw];
                    s1 += hmL2[oa] - hmL2[orw];
                }
            }
        }
    }
}

/* Vertical composition + element-wise He coefficient derivation — EXACT mirror of fd_sb_k_boxv_coeff.
 * Slides a replicate-padded window over the horizontal-mean planes and derives the He coefficients from
 * the FULL 2D window means at every output row, writing them to CA/CB. */
static void t_boxv_coeff(const std::vector<float>& hm0, const std::vector<float>& hm1,
                         const std::vector<float>& hm2, const std::vector<float>& hm3,
                         std::vector<float>& CA, std::vector<float>& CB,
                         int W, int H, int R, float eps, int mode) {
    const int nrc = (H + FD_T_VCHUNK - 1) / FD_T_VCHUNK;
    const float invn = 1.0f / (float)(2 * R + 1);
    CA.assign(hm0.size(), 0.0f);
    CB.assign(hm0.size(), 0.0f);
    for (int gx = 0; gx < W; ++gx) {
        for (int rc = 0; rc < nrc; ++rc) {
            const int y0 = rc * FD_T_VCHUNK;
            const int ye = y0 + FD_T_VCHUNK < H ? y0 + FD_T_VCHUNK : H;
            float S0 = 0.0f, S1 = 0.0f, S2 = 0.0f, S3 = 0.0f;
            for (int j = y0 - R; j <= y0 + R; ++j) {
                int gy = j < 0 ? 0 : (j >= H ? H - 1 : j);
                const size_t o = (size_t)gy * W + (size_t)gx;
                S0 += hm0[o]; S1 += hm1[o];
                if (mode == 1) { S2 += hm2[o]; S3 += hm3[o]; }
            }
            for (int y = y0; y < ye; ++y) {
                const size_t o = (size_t)y * W + (size_t)gx;
                const float m0 = S0 * invn, m1 = S1 * invn;
                float var = m1 - m0 * m0; if (!(var > 0.0f)) var = 0.0f;
                float a, b;
                if (mode == 0) { a = var / (var + eps); b = m0 - a * m0; }
                else { const float mp = S2 * invn, mip = S3 * invn;
                       a = (mip - m0 * mp) / (var + eps); b = mp - a * m0; }
                CA[o] = a; CB[o] = b;
                if (y + 1 < ye) {
                    int ai = y + 1 + R; ai = ai >= H ? H - 1 : ai;
                    int ri = y - R;     ri = ri < 0 ? 0 : ri;
                    const size_t oa = (size_t)ai * W + (size_t)gx;
                    const size_t orw = (size_t)ri * W + (size_t)gx;
                    S0 += hm0[oa] - hm0[orw];
                    S1 += hm1[oa] - hm1[orw];
                    if (mode == 1) { S2 += hm2[oa] - hm2[orw]; S3 += hm3[oa] - hm3[orw]; }
                }
            }
        }
    }
}

/* Plain two-plane vertical box means — EXACT mirror of fd_sb_k_boxv mode 2 (the second coefficient box). */
static void t_boxv_pair(const std::vector<float>& in0, const std::vector<float>& in1,
                        std::vector<float>& o0, std::vector<float>& o1, int W, int H, int R) {
    const int nrc = (H + FD_T_VCHUNK - 1) / FD_T_VCHUNK;
    const float invn = 1.0f / (float)(2 * R + 1);
    o0.assign(in0.size(), 0.0f);
    o1.assign(in0.size(), 0.0f);
    for (int gx = 0; gx < W; ++gx) {
        for (int rc = 0; rc < nrc; ++rc) {
            const int y0 = rc * FD_T_VCHUNK;
            const int ye = y0 + FD_T_VCHUNK < H ? y0 + FD_T_VCHUNK : H;
            float s0 = 0.0f, s1 = 0.0f;
            for (int j = y0 - R; j <= y0 + R; ++j) {
                int gy = j < 0 ? 0 : (j >= H ? H - 1 : j);
                const size_t o = (size_t)gy * W + (size_t)gx;
                s0 += in0[o]; s1 += in1[o];
            }
            for (int y = y0; y < ye; ++y) {
                const size_t o = (size_t)y * W + (size_t)gx;
                o0[o] = s0 * invn; o1[o] = s1 * invn;
                if (y + 1 < ye) {
                    int ai = y + 1 + R; ai = ai >= H ? H - 1 : ai;
                    int ri = y - R;     ri = ri < 0 ? 0 : ri;
                    const size_t oa = (size_t)ai * W + (size_t)gx;
                    const size_t orw = (size_t)ri * W + (size_t)gx;
                    s0 += in0[oa] - in0[orw];
                    s1 += in1[oa] - in1[orw];
                }
            }
        }
    }
}

/* He & Sun FAST guided filter — s=4 downsample mirror of fd_sb_k_downsample: one quarter pixel per
 * iteration averages the replicate-clamped 4x4 block of BOTH planes in ascending row-major tap order
 * (bitwise-identical accumulation to the device kernel). */
static void t_downsample(const std::vector<float>& gi, const std::vector<float>& gp,
                         std::vector<float>& iq, std::vector<float>& ip,
                         int W, int H, int qw, int qh) {
    const float inv16 = 1.0f / 16.0f;
    iq.assign((size_t)qw * (size_t)qh, 0.0f);
    ip.assign((size_t)qw * (size_t)qh, 0.0f);
    for (int i = 0; i < qh; ++i)
        for (int j = 0; j < qw; ++j) {
            float si = 0.0f, sp = 0.0f;
            for (int dy = 0; dy < 4; ++dy) {
                int yy = 4 * i + dy; yy = yy < 0 ? 0 : (yy >= H ? H - 1 : yy);
                for (int dx = 0; dx < 4; ++dx) {
                    int xx = 4 * j + dx; xx = xx < 0 ? 0 : (xx >= W ? W - 1 : xx);
                    si += gi[(size_t)yy * W + (size_t)xx];
                    sp += gp[(size_t)yy * W + (size_t)xx];
                }
            }
            const size_t p = (size_t)i * (size_t)qw + (size_t)j;
            iq[p] = si * inv16;
            ip[p] = sp * inv16;
        }
}

/* He & Sun FAST guided filter — bilinear upsample mirror of fd_sb_k_upsample: center-aligned quarter
 * coordinate mapping qxf = ((x+0.5)/4 - 0.5) clamped into [0,qw-1], identical FP expression order on
 * both coefficient planes. */
static void t_upsample(const std::vector<float>& maq, const std::vector<float>& mbq,
                       std::vector<float>& oma, std::vector<float>& omb,
                       int W, int H, int qw, int qh) {
    const float qwf = (float)(qw - 1), qhf = (float)(qh - 1);
    oma.assign((size_t)W * (size_t)H, 0.0f);
    omb.assign((size_t)W * (size_t)H, 0.0f);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            float qxf = ((float)x + 0.5f) * 0.25f - 0.5f;
            float qyf = ((float)y + 0.5f) * 0.25f - 0.5f;
            if (!(qxf > 0.0f)) qxf = 0.0f; else if (qxf > qwf) qxf = qwf;
            if (!(qyf > 0.0f)) qyf = 0.0f; else if (qyf > qhf) qyf = qhf;
            const int x0 = (int)qxf, y0 = (int)qyf;
            const float wx = qxf - (float)x0, wy = qyf - (float)y0;
            const int x1 = x0 + 1 < qw ? x0 + 1 : qw - 1;
            const int y1 = y0 + 1 < qh ? y0 + 1 : qh - 1;
            const size_t r0 = (size_t)y0 * (size_t)qw, r1 = (size_t)y1 * (size_t)qw;
            const float a00 = maq[r0 + (size_t)x0], a01 = maq[r0 + (size_t)x1];
            const float a10 = maq[r1 + (size_t)x0], a11 = maq[r1 + (size_t)x1];
            const float b00 = mbq[r0 + (size_t)x0], b01 = mbq[r0 + (size_t)x1];
            const float b10 = mbq[r1 + (size_t)x0], b11 = mbq[r1 + (size_t)x1];
            const size_t p = (size_t)y * (size_t)W + (size_t)x;
            oma[p] = ((a00 * (1.0f - wx) + a01 * wx) * (1.0f - wy) + (a10 * (1.0f - wx) + a11 * wx) * wy);
            omb[p] = ((b00 * (1.0f - wx) + b01 * wx) * (1.0f - wy) + (b10 * (1.0f - wx) + b11 * wx) * wy);
        }
}

/* TRUE 2D He guided filter mirror with the SAME He & Sun FAST branch as the device apply(): when
 * min(W,H) >= 256 && R >= 16 the filter runs at s=4 quarter resolution (downsample -> quarter-res
 * box_h/boxv_coeff/box_h/box_v with rq = R/4 -> bilinear upsample of mean_a/mean_b); otherwise the
 * exact full-resolution four-stage path. srcp == nullptr selects the self-guided (src == guide) mode;
 * otherwise the chroma mode boxes the src plane against the guide. Outputs the FULL 2D box means
 * mean_a/mean_b of the coefficients. */
static void t_he_guided(const std::vector<float>& guide, const std::vector<float>* srcp,
                        std::vector<float>& oMA, std::vector<float>& oMB,
                        int W, int H, int R, float eps) {
    const int mn = W < H ? W : H;
    if (mn >= 256 && R >= 16) {
        const int qw = W / 4, qh = H / 4, rq = R / 4;
        std::vector<float> iq, ip;
        t_downsample(guide, srcp != nullptr ? *srcp : guide, iq, ip, W, H, qw, qh);
        std::vector<float> hu, hu2, ca, cb;
        t_boxh(iq, iq, hu, hu2, qw, qh, rq, 0);                /* box_h(I), box_h(I^2) at quarter res */
        if (srcp == nullptr) {
            t_boxv_coeff(hu, hu2, hu, hu2, ca, cb, qw, qh, rq, eps, 0);
        } else {
            std::vector<float> hp, hp2;
            t_boxh(ip, iq, hp, hp2, qw, qh, rq, 2);           /* box_h(p), box_h(I*p) at quarter res */
            t_boxv_coeff(hu, hu2, hp, hp2, ca, cb, qw, qh, rq, eps, 1);
        }
        t_boxh(ca, cb, hu, hu2, qw, qh, rq, 1);               /* box_h(a), box_h(b) at quarter res */
        std::vector<float> maq, mbq;
        t_boxv_pair(hu, hu2, maq, mbq, qw, qh, rq);           /* box_v(a), box_v(b) at quarter res */
        t_upsample(maq, mbq, oMA, oMB, W, H, qw, qh);
        return;
    }
    std::vector<float> hu, hu2, ca, cb, ha, hb;
    t_boxh(guide, guide, hu, hu2, W, H, R, 0);               /* box_h(I), box_h(I^2) */
    if (srcp == nullptr) {
        t_boxv_coeff(hu, hu2, hu, hu2, ca, cb, W, H, R, eps, 0);
    } else {
        std::vector<float> hs, hsp;
        t_boxh(*srcp, guide, hs, hsp, W, H, R, 2);           /* box_h(p), box_h(I*p) */
        t_boxv_coeff(hu, hu2, hs, hsp, ca, cb, W, H, R, eps, 1);
    }
    t_boxh(ca, cb, ha, hb, W, H, R, 1);                      /* box_h(a), box_h(b) */
    t_boxv_pair(ha, hb, oMA, oMB, W, H, R);                   /* box_v(a), box_v(b) */
}

/* Self-guided macro layer of an arbitrary L plane (mirror of the pipeline's dual-scale guided blend):
 * returns the smooth plane and the sunken dip plane max(0, macro - smooth). Used by the golden run and
 * by the blotch/pore metrics on both the input and the output L planes. */
static void t_dip_plane(const std::vector<float>& Lp, std::vector<float>& smooth_out,
                        std::vector<float>& dip_out, int W, int H, const SbParams& p,
                        const FditSkinBlotchV8Config& cfg) {
    std::vector<float> gh, ls, mam, mbm, mab, mbb;
    t_gauss_h(Lp, gh, W, H, p);
    t_gauss_v(gh, ls, W, H, p);

    t_he_guided(ls, nullptr, mam, mbm, W, H, p.r_mid, cfg.eps_mid);
    t_he_guided(ls, nullptr, mab, mbb, W, H, p.r_broad, cfg.eps_broad);

    smooth_out.assign(ls.size(), 0.0f);
    dip_out.assign(ls.size(), 0.0f);
    for (size_t i = 0; i < ls.size(); ++i) {
        const float macro = 0.45f * (mam[i] * ls[i] + mbm[i]) + 0.55f * (mab[i] * ls[i] + mbb[i]);
        smooth_out[i] = ls[i];
        dip_out[i] = fmaxf(0.0f, macro - ls[i]);
    }
}

struct SbGold {
    std::vector<float> rgb;        /* final display-domain output [H*W*3] */
    std::vector<float> L0_in;      /* decoded input OKLab L plane          */
    std::vector<float> LS_in;      /* Gaussian-smoothed input L plane      */
    std::vector<float> dip_in;     /* input sunken dip plane               */
    std::vector<float> hu_in;      /* input UHF pore residual plane        */
    std::vector<float> w_skin_in;  /* input skin weight plane              */
};

/* Full pipeline golden: mirrors fd_sb_k_decode_varh / fd_sb_k_boxv / fd_sb_k_gauss_* / fd_sb_k_boxh /
 * fd_sb_k_boxh / fd_sb_k_boxv_coeff / fd_sb_k_boxv / fd_sb_k_final line-for-line. */
static SbGold cpu_golden(const std::vector<float>& src, const std::vector<float>* prot,
                         const std::vector<float>* chain, int W, int H,
                         const FditSkinBlotchV8Config& cfg) {
    const size_t N = (size_t)W * H;
    const SbParams p = t_params(W, H, cfg);
    const int is_linear = cfg.input_is_linear;

    /* a) decode -> L0/A0/B0 planes. */
    std::vector<float> L0(N), A0(N), B0(N);
    for (size_t q = 0; q < N; ++q) {
        float sr = t_clamp01(src[q * 3 + 0]);
        float sg = t_clamp01(src[q * 3 + 1]);
        float sb = t_clamp01(src[q * 3 + 2]);
        if (!is_linear) { sr = t_srgb_to_linear(sr); sg = t_srgb_to_linear(sg); sb = t_srgb_to_linear(sb); }
        float L, A, B;
        t_oklab_fwd(sr, sg, sb, L, A, B);
        L0[q] = L; A0[q] = A; B0[q] = B;
    }

    /* b) variance box (r_var) -> VAR plane. */
    std::vector<float> hu, hu2, varP;
    t_boxh(L0, L0, hu, hu2, W, H, p.r_var, 0);
    t_boxv_var(hu, hu2, varP, W, H, p.r_var);

    /* c) Gaussian blur of L0 -> LS. */
    std::vector<float> gh, LS;
    t_gauss_h(L0, gh, W, H, p);
    t_gauss_v(gh, LS, W, H, p);

    /* d1) mid TRUE 2D He self-guided filter -> MAM/MBM. */
    std::vector<float> mam, mbm;
    t_he_guided(LS, nullptr, mam, mbm, W, H, p.r_mid, cfg.eps_mid);

    /* d2) broad TRUE 2D He self-guided filter -> MAB/MBB. */
    std::vector<float> mab, mbb;
    t_he_guided(LS, nullptr, mab, mbb, W, H, p.r_broad, cfg.eps_broad);

    /* e-a) chroma-a TRUE 2D He guided filter -> MACA/MBCA. */
    std::vector<float> maca, mbca;
    t_he_guided(LS, &A0, maca, mbca, W, H, p.r_broad, cfg.eps_chroma);

    /* e-b) chroma-b TRUE 2D He guided filter -> MACB/MBCB. */
    std::vector<float> macb, mbcb;
    t_he_guided(LS, &B0, macb, mbcb, W, H, p.r_broad, cfg.eps_chroma);

    /* f) fused reconstruct (mirror of fd_sb_k_final). */
    SbGold go;
    go.rgb.assign(N * 3u, 0.0f);
    const float pi_f = 3.14159265358979f;

    for (size_t q = 0; q < N; ++q) {
        const float sr = t_clamp01(src[q * 3 + 0]);
        const float sg = t_clamp01(src[q * 3 + 1]);
        const float sb = t_clamp01(src[q * 3 + 2]);
        const float lr = is_linear ? sr : t_srgb_to_linear(sr);
        const float lg = is_linear ? sg : t_srgb_to_linear(sg);
        const float lb = is_linear ? sb : t_srgb_to_linear(sb);

        float L0q, A0q, B0q;
        t_oklab_fwd(lr, lg, lb, L0q, A0q, B0q);

        const float Ls = LS[q];
        const float Hu = L0q - Ls;

        const float C0 = hypotf(A0q, B0q);
        const float h_deg = fmodf(atan2f(B0q, A0q) * (180.0f / pi_f) + 360.0f, 360.0f);
        float p_skin;
        if (cfg.is_angel_tan) {
            p_skin = t_sstep(20.0f, 32.0f, h_deg) * (1.0f - t_sstep(68.0f, 82.0f, h_deg))
                   * t_sstep(0.024f, 0.044f, C0)   * (1.0f - t_sstep(0.155f, 0.195f, C0))
                   * t_sstep(0.24f, 0.36f, L0q)     * (1.0f - t_sstep(0.83f, 0.91f, L0q));
        } else {
            p_skin = t_sstep(16.0f, 28.0f, h_deg) * (1.0f - t_sstep(66.0f, 80.0f, h_deg))
                   * t_sstep(0.015f, 0.032f, C0)   * (1.0f - t_sstep(0.140f, 0.185f, C0))
                   * t_sstep(0.26f, 0.38f, L0q)     * (1.0f - t_sstep(0.86f, 0.94f, L0q));
        }

        const float edge_guard = 1.0f - t_sstep(cfg.edge_var_lo, cfg.edge_var_hi, varP[q]);
        float pc = 0.0f;
        if (prot != nullptr) {
            float pv = (*prot)[q];
            if (!std::isfinite(pv)) pv = 0.0f; else if (pv < 0.0f) pv = 0.0f; else if (pv > 1.0f) pv = 1.0f;
            pc = pv;
        }
        float w_skin = p_skin * (1.0f - pc) * edge_guard;
        w_skin = w_skin < 0.0f ? 0.0f : (w_skin > 1.0f ? 1.0f : w_skin);

        const float L_macro = 0.45f * (mam[q] * Ls + mbm[q]) + 0.55f * (mab[q] * Ls + mbb[q]);
        const float dip = fmaxf(0.0f, L_macro - Ls);
        const float dL_lift = fminf(cfg.max_dl_lift,
                                    cfg.luma_lift_strength * dip * t_sstep(0.002f, 0.016f, dip));
        float L_out = Ls + w_skin * dL_lift + Hu;
        L_out = L_out < 0.0f ? 0.0f : (L_out > 1.0f ? 1.0f : L_out);

        const float a_mac = maca[q] * Ls + mbca[q];
        const float b_mac = macb[q] * Ls + mbcb[q];
        const float k_even = cfg.chroma_even_strength * w_skin;
        float a_out = A0q + k_even * (a_mac - A0q);
        float b_out = B0q + k_even * (b_mac - B0q);
        if (cfg.is_angel_tan) {
            const float C_cur = hypotf(a_out, b_out);
            const float cool = t_sstep(0.052f, 0.020f, a_out) * t_sstep(0.022f, 0.055f, C_cur);
            a_out += 0.0110f * w_skin * cool;
            b_out += 0.0125f * w_skin * cool;
        }

        float s_chroma;
        if (t_gamut_ok(L_out, a_out, b_out, cfg.max_lin)) {
            s_chroma = 1.0f;
        } else {
            float lo = 0.0f, hi = 1.0f;
            for (int i = 0; i < 18; ++i) {
                const float mid = 0.5f * (lo + hi);
                if (t_gamut_ok(L_out, mid * a_out, mid * b_out, cfg.max_lin)) lo = mid; else hi = mid;
            }
            s_chroma = lo;
        }

        float vr, vg, vb;
        t_oklab_inv(L_out, s_chroma * a_out, s_chroma * b_out, vr, vg, vb);

        vr = vr < 0.0f ? 0.0f : (vr > cfg.max_lin ? cfg.max_lin : vr);
        vg = vg < 0.0f ? 0.0f : (vg > cfg.max_lin ? cfg.max_lin : vg);
        vb = vb < 0.0f ? 0.0f : (vb > cfg.max_lin ? cfg.max_lin : vb);
        if (!is_linear) { vr = t_linear_to_srgb(vr); vg = t_linear_to_srgb(vg); vb = t_linear_to_srgb(vb); }

        const float inv_op = 1.0f - cfg.opacity;
        go.rgb[q * 3 + 0] = sr * inv_op + vr * cfg.opacity;
        go.rgb[q * 3 + 1] = sg * inv_op + vg * cfg.opacity;
        go.rgb[q * 3 + 2] = sb * inv_op + vb * cfg.opacity;

        /* Exact 0-ULP chain shield mirror: raw bit copy of the source pixel. */
        if (chain != nullptr && (*chain)[q] > 0.15f) {
            uint32_t br, bg, bb;
            memcpy(&br, &src[q * 3 + 0], sizeof(uint32_t));
            memcpy(&bg, &src[q * 3 + 1], sizeof(uint32_t));
            memcpy(&bb, &src[q * 3 + 2], sizeof(uint32_t));
            memcpy(&go.rgb[q * 3 + 0], &br, sizeof(uint32_t));
            memcpy(&go.rgb[q * 3 + 1], &bg, sizeof(uint32_t));
            memcpy(&go.rgb[q * 3 + 2], &bb, sizeof(uint32_t));
        }

        go.L0_in.push_back(L0q);
        go.LS_in.push_back(Ls);
        go.dip_in.push_back(dip);
        go.hu_in.push_back(Hu);
        go.w_skin_in.push_back(w_skin);
    }
    return go;
}

/* ------------------------------------------------------------------ */
/* Imagery builders. */
/* ------------------------------------------------------------------ */

struct SbSpot { float cx, cy, depth, sigma; };

/* Synthetic skin image: OKLab-space skin base (hue ~40 deg, chroma ~0.059, L ~0.66 — comfortably inside
 * every p_skin gate so the standard/tan skin weights saturate to exactly 1), per-pixel chroma/luma noise,
 * fine UHF pore texture, sunken Gaussian blotches, smooth highlight spots, plus non-skin background /
 * green patch / white specular dot regions that must stay untouched by the skin gates. */
static std::vector<float> build_skin_image(int W, int H, uint64_t seed,
                                           const SbSpot* blotches, int nb,
                                           const SbSpot* highlights, int nh) {
    uint64_t s = seed;
    std::vector<float> img((size_t)W * H * 3u);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const size_t q = (size_t)y * W + (size_t)x;
            float L = 0.66f, A = 0.045f, B = 0.038f;

            /* fine UHF pore texture + sensor-ish noise (high-frequency per-pixel component) */
            const float pore = (fd_t_unif(&s) - 0.5f) * 0.012f;      /* +/- 0.006 */
            L += pore;
            A += (fd_t_unif(&s) - 0.5f) * 0.008f;
            B += (fd_t_unif(&s) - 0.5f) * 0.008f;

            /* sunken blotches: smooth Gaussian dips in L (+ slight chroma pull) */
            for (int bi = 0; bi < nb; ++bi) {
                const SbSpot& sp = blotches[bi];
                const float dx = (float)x - sp.cx, dy = (float)y - sp.cy;
                const float g = expf(-(dx * dx + dy * dy) / (2.0f * sp.sigma * sp.sigma));
                L -= sp.depth * g;
                A -= 0.35f * sp.depth * g;
                B -= 0.25f * sp.depth * g;
            }

            /* smooth highlight spots (never darkened by the lift-only pipeline) */
            for (int hi = 0; hi < nh; ++hi) {
                const SbSpot& sp = highlights[hi];
                const float dx = (float)x - sp.cx, dy = (float)y - sp.cy;
                const float g = expf(-(dx * dx + dy * dy) / (2.0f * sp.sigma * sp.sigma));
                L += sp.depth * g;
            }

            /* non-skin regions */
            if (x < W / 4) {                       /* cool blue background: hue gate kills p_skin */
                L = 0.50f + pore * 0.5f; A = -0.030f; B = -0.140f;
            } else if (x >= W / 8 && x < W / 4 && y >= H - H / 5) {   /* green patch (fully left of the pore region) */
                L = 0.55f + pore * 0.5f; A = -0.060f; B = 0.060f;
            }

            float r, g, b;
            t_oklab_inv(L, A, B, r, g, b);
            r = r < 0.0f ? 0.0f : (r > 1.0f ? 1.0f : r);
            g = g < 0.0f ? 0.0f : (g > 1.0f ? 1.0f : g);
            b = b < 0.0f ? 0.0f : (b > 1.0f ? 1.0f : b);
            img[q * 3 + 0] = t_linear_to_srgb(r);
            img[q * 3 + 1] = t_linear_to_srgb(g);
            img[q * 3 + 2] = t_linear_to_srgb(b);
            for (int c = 0; c < 3; ++c) {          /* final display clamp into [0,1] */
                float& v = img[q * 3 + c];
                v = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
            }
        }
    }

    /* white specular dots (L ~ 0.93 -> upper luma gate excludes them from skin) */
    for (int hi = 0; hi < nh; ++hi) {
        const SbSpot& sp = highlights[hi];
        if (sp.depth < 0.2f) continue;             /* reuse the list: depth >= 0.2 marks specular dots */
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                const float dx = (float)x - sp.cx, dy = (float)y - sp.cy;
                const float g = expf(-(dx * dx + dy * dy) / (2.0f * sp.sigma * sp.sigma));
                if (g < 0.5f) continue;
                const size_t q = ((size_t)y * W + x) * 3u;
                img[q + 0] = fminf(0.97f, img[q + 0] + 0.25f * g);   /* cap display <= 0.97 -> linear <= ~0.93:
                stays strictly inside the max_lin gamut ceiling so NO pixel ever clamps during reconstruction
                and the lift-only "highlights never darken" guarantee holds exactly at every pixel. */
                img[q + 1] = fminf(0.97f, img[q + 1] + 0.25f * g);
                img[q + 2] = fminf(0.97f, img[q + 2] + 0.25f * g);
            }
    }
    return img;
}

/* Random structured image with scattered extreme bit patterns injected (sanitize-parity stress). */
static std::vector<float> build_stress_image(int W, int H, uint64_t seed) {
    uint64_t s = seed;
    std::vector<uint32_t> bits((size_t)W * H * 3u);
    for (size_t i = 0; i < bits.size(); ++i) {
        float v = fd_t_unif(&s);
        float u = (float)((i / 3) % (unsigned)W) / (float)W;
        float w = (float)((i / 3) / (unsigned)W) / (float)H;
        v = 0.5f * v + 0.3f * u + 0.2f * w;
        uint32_t b; memcpy(&b, &v, 4); bits[i] = b;
    }
    const uint32_t hostile[] = { 0x7fc01234u, 0x7f800000u, 0xff800000u, 0x7e967699u,
                                 0xbf000000u, 0x3fd9999au /*1.7*/, 0x7fc00000u };
    size_t stride = bits.size() / 97u + 1u;
    for (size_t i = 0, k = 0; i < bits.size(); i += stride, ++k) bits[i] = hostile[k % 7u];
    std::vector<float> out(bits.size());
    memcpy(out.data(), bits.data(), bits.size() * sizeof(uint32_t));   /* explicit sizeof product */
    return out;
}

/* Plain replicate box mean (metric-only helper, no device mirror required). 2-D window of
 * (2R+1)^2 taps normalized by (2R+1)^2 — the true local mean the high-pass residual subtracts. */
static void t_box_plain(const std::vector<float>& in, std::vector<float>& out, int W, int H, int R) {
    const float invn = 1.0f / (float)((2 * R + 1) * (2 * R + 1));
    out.assign(in.size(), 0.0f);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            float acc = 0.0f;
            for (int j = y - R; j <= y + R; ++j) {
                int cy = j < 0 ? 0 : (j >= H ? H - 1 : j);
                for (int i = x - R; i <= x + R; ++i) {
                    int cx = i < 0 ? 0 : (i >= W ? W - 1 : i);
                    acc += in[(size_t)cy * W + (size_t)cx];
                }
            }
            out[(size_t)y * W + (size_t)x] = acc * invn;
        }
}

static double t_std_of(const std::vector<float>& v, const std::vector<float>& sel) {
    double sum = 0.0, sum2 = 0.0; size_t n = 0;
    for (size_t i = 0; i < v.size(); ++i) if (sel[i] != 0.0f) { sum += v[i]; sum2 += (double)v[i] * v[i]; ++n; }
    if (n == 0) return 0.0;
    const double mu = sum / (double)n;
    const double var = sum2 / (double)n - mu * mu;
    return var > 0.0 ? std::sqrt(var) : 0.0;
}

/* ------------------------------------------------------------------ */
/* main. */
/* ------------------------------------------------------------------ */

int main() {
    FditSkinBlotchV8Config dflt;
    fdit_skin_blotch_v8_default_config(&dflt);

    /* ---- layout pins & defaults & NULL-safe no-op ---- */
    sec_begin();
    static_assert(sizeof(FditSkinBlotchV8Config) == 64, "sz");
    static_assert(alignof(FditSkinBlotchV8Config) == 4, "al");
    CHECK(sizeof(FditSkinBlotchV8Config) == 64, "sizeof == 64");
    CHECK(alignof(FditSkinBlotchV8Config) == 4, "alignof == 4");
    CHECK(dflt.luma_lift_strength   == 0.50f,  "default luma_lift_strength");
    CHECK(dflt.chroma_even_strength == 0.34f,  "default chroma_even_strength");
    CHECK(dflt.max_dl_lift          == 0.055f, "default max_dl_lift");
    CHECK(dflt.sigma_uhf_4k         == 1.6f,   "default sigma_uhf_4k");
    CHECK(dflt.r_mid_4k             == 52.0f,  "default r_mid_4k");
    CHECK(dflt.r_broad_4k           == 136.0f, "default r_broad_4k");
    CHECK(dflt.eps_mid              == 0.0075f,"default eps_mid");
    CHECK(dflt.eps_broad            == 0.0120f,"default eps_broad");
    CHECK(dflt.eps_chroma           == 0.0060f,"default eps_chroma");
    CHECK(dflt.edge_var_lo          == 0.0035f,"default edge_var_lo");
    CHECK(dflt.edge_var_hi          == 0.0140f,"default edge_var_hi");
    CHECK(dflt.max_lin              == 0.985f, "default max_lin");
    CHECK(dflt.opacity              == 1.0f,   "default opacity");
    CHECK(dflt.is_angel_tan         == 0,      "default is_angel_tan");
    CHECK(dflt.input_is_linear      == 0,      "default input_is_linear");
    CHECK(dflt.reserved             == 0u,     "default reserved");
    fdit_skin_blotch_v8_default_config(NULL);                    /* NULL-safe no-op */
    CHECK(true, "default_config(NULL) is a safe no-op");

    /* -1 NULL required args */
    {
        const int TW = 33, TH = 17; const size_t N3 = (size_t)TW * TH * 3u;
        float* src = dev_upload(std::vector<float>(N3, 0.5f));
        float* dst = dev_upload(std::vector<float>(N3, 0.0f));
        CHECK(fdit_skin_blotch_v8_apply_rgb_f32(NULL, dst, NULL, NULL, TW, TH, &dflt, NULL) == -1, "-1 NULL src");
        CHECK(fdit_skin_blotch_v8_apply_rgb_f32(src, NULL, NULL, NULL, TW, TH, &dflt, NULL) == -1, "-1 NULL dst");
        CHECK(fdit_skin_blotch_v8_apply_rgb_f32(src, dst, NULL, NULL, TW, TH, NULL, NULL) == -1, "-1 NULL cfg");
        CUDA_OK(cudaFree(src)); CUDA_OK(cudaFree(dst));
    }
    sec("layout pins & defaults");

    /* ---- error validation: dims / cfg mutations / alignment / partial overlap ---- */
    sec_begin();
    {
        const int TW = 33, TH = 17; const size_t N = (size_t)TW * TH, N3 = N * 3u;
        std::vector<float> h_src(N3, 0.5f), h_pl(N, 0.2f);
        float* src = dev_upload(h_src);
        float* dst = dev_upload(h_pl);                 /* separate plane-sized buffer for overlap probes */
        float* pl  = dev_upload(h_pl);

        /* dims -> -2 */
        CHECK(fdit_skin_blotch_v8_apply_rgb_f32(src, dst, NULL, NULL, 0, TH, &dflt, NULL) == -2, "-2 width==0");
        CHECK(fdit_skin_blotch_v8_apply_rgb_f32(src, dst, NULL, NULL, TW, -5, &dflt, NULL) == -2, "-2 height<0");
        CHECK(fdit_skin_blotch_v8_apply_rgb_f32(src, dst, NULL, NULL, (1 << 24) + 1, 1, &dflt, NULL) == -2, "-2 width overflow cap");

        /* cfg mutations -> -2 */
        struct Mut { const char* name; void (*fn)(FditSkinBlotchV8Config*); };
        const Mut muts[] = {
            { "lift lo",   [](FditSkinBlotchV8Config* c) { c->luma_lift_strength = -0.01f; } },
            { "lift hi",   [](FditSkinBlotchV8Config* c) { c->luma_lift_strength = 1.6f; } },
            { "chrom NaN", [](FditSkinBlotchV8Config* c) { c->chroma_even_strength = NAN; } },
            { "dlift hi",  [](FditSkinBlotchV8Config* c) { c->max_dl_lift = 0.3f; } },
            { "sig lo",    [](FditSkinBlotchV8Config* c) { c->sigma_uhf_4k = 0.4f; } },
            { "sig Inf",   [](FditSkinBlotchV8Config* c) { c->sigma_uhf_4k = INFINITY; } },
            { "rmid lo",   [](FditSkinBlotchV8Config* c) { c->r_mid_4k = 3.0f; } },
            { "rbroad hi", [](FditSkinBlotchV8Config* c) { c->r_broad_4k = 321.0f; } },
            { "eps_mid lo",[](FditSkinBlotchV8Config* c) { c->eps_mid = 9e-6f; } },
            { "eps_broad hi",[](FditSkinBlotchV8Config* c) { c->eps_broad = 0.6f; } },
            { "eps_chrom NaN",[](FditSkinBlotchV8Config* c) { c->eps_chroma = NAN; } },
            { "vlo lo",    [](FditSkinBlotchV8Config* c) { c->edge_var_lo = 9e-7f; } },
            { "vhi hi",    [](FditSkinBlotchV8Config* c) { c->edge_var_hi = 0.6f; } },
            { "vhi<=vlo",  [](FditSkinBlotchV8Config* c) { c->edge_var_hi = c->edge_var_lo; } },
            { "vhi<vlo",   [](FditSkinBlotchV8Config* c) { c->edge_var_lo = 0.02f; c->edge_var_hi = 0.01f; } },
            { "maxlin lo", [](FditSkinBlotchV8Config* c) { c->max_lin = 0.4f; } },
            { "maxlin hi", [](FditSkinBlotchV8Config* c) { c->max_lin = 1.1f; } },
            { "op neg",    [](FditSkinBlotchV8Config* c) { c->opacity = -0.5f; } },
            { "op hi",     [](FditSkinBlotchV8Config* c) { c->opacity = 1.5f; } },
            { "tan enum",  [](FditSkinBlotchV8Config* c) { c->is_angel_tan = 2; } },
            { "linear enum",[](FditSkinBlotchV8Config* c) { c->input_is_linear = -1; } },
            { "reserved!=0",[](FditSkinBlotchV8Config* c) { c->reserved = 7u; } },
        };
        for (const Mut& m : muts) {
            FditSkinBlotchV8Config bad = dflt;
            m.fn(&bad);
            char msg[128]; std::snprintf(msg, sizeof(msg), "-2 cfg mutation: %s", m.name);
            CHECK(fdit_skin_blotch_v8_apply_rgb_f32(src, dst, NULL, NULL, TW, TH, &bad, NULL) == -2, msg);
        }

        /* alignment -> -2 (misaligned device pointers by +1 byte) */
        float* dst_mis = (float*)((uintptr_t)dst + 1u);
        CHECK(fdit_skin_blotch_v8_apply_rgb_f32(src, dst_mis, NULL, NULL, TW, TH, &dflt, NULL) == -2, "-2 misaligned dst");
        float* src_mis = (float*)((uintptr_t)src + 1u);
        CHECK(fdit_skin_blotch_v8_apply_rgb_f32(src_mis, dst, NULL, NULL, TW, TH, &dflt, NULL) == -2, "-2 misaligned src");
        CHECK(fdit_skin_blotch_v8_apply_rgb_f32(src, dst, (const float*)((uintptr_t)pl + 1u), NULL, TW, TH, &dflt, NULL) == -2, "-2 misaligned protect");
        CHECK(fdit_skin_blotch_v8_apply_rgb_f32(src, dst, NULL, (const float*)((uintptr_t)pl + 1u), TW, TH, &dflt, NULL) == -2, "-2 misaligned chain");

        /* partial overlap -> -2 (plane-sized buffers offset by one float inside the RGB range) */
        float* dst_ovl = (float*)((char*)src + sizeof(float));       /* dst partially overlaps src */
        CHECK(fdit_skin_blotch_v8_apply_rgb_f32(src, dst_ovl, NULL, NULL, TW, TH, &dflt, NULL) == -2, "-2 partial dst/src overlap");
        const float* prot_ovl = (const float*)((char*)src + sizeof(float));/* protect partially overlaps src */
        CHECK(fdit_skin_blotch_v8_apply_rgb_f32(src, dst, prot_ovl, NULL, TW, TH, &dflt, NULL) == -2, "-2 partial protect/src overlap");
        const float* chain_ovl = (const float*)((char*)dst + sizeof(float));/* chain partially overlaps dst */
        CHECK(fdit_skin_blotch_v8_apply_rgb_f32(src, dst, NULL, chain_ovl, TW, TH, &dflt, NULL) == -2, "-2 partial chain/dst overlap");
        const float* chain_ovl2 = (const float*)((char*)pl + sizeof(float));/* chain partially overlaps protect */
        CHECK(fdit_skin_blotch_v8_apply_rgb_f32(src, dst, pl, chain_ovl2, TW, TH, &dflt, NULL) == -2, "-2 partial protect/chain overlap");

        CUDA_OK(cudaFree(src)); CUDA_OK(cudaFree(dst)); CUDA_OK(cudaFree(pl));
    }
    sec("validation codes");

    /* ---- exact 0-ULP passthrough at opacity == 0 (bit patterns via uint32_t) ---- */
    sec_begin();
    {
        const int TW = 83, TH = 61;                       /* odd dims: partial tiles everywhere */
        const size_t N = (size_t)TW * TH, N3 = N * 3u;
        uint64_t s = 12345;
        std::vector<uint32_t> bits(N3);
        for (size_t i = 0; i < N3; ++i) {
            float v = fd_t_unif(&s);
            uint32_t b; memcpy(&b, &v, 4); bits[i] = b;
        }
        /* sprinkle hostile bit patterns — they must survive the passthrough copy untouched */
        bits[0] = 0x7fc01234u; bits[1] = 0x7f800000u; bits[2] = 0xff800000u;
        bits[N3 / 2] = 0x7e967699u; bits[N3 - 1] = 0x7fa00000u;

        float* src = dev_upload_bits(bits);
        float* dst = dev_upload_bits(std::vector<uint32_t>(N3, 0u));
        std::vector<float> h_chain(N);
        for (size_t q = 0; q < N; ++q) h_chain[q] = (q % 3u == 0u) ? 1.0f : 0.0f;   /* chain mask present! */
        float* chain = dev_upload(h_chain);

        FditSkinBlotchV8Config pcfg = dflt;
        pcfg.opacity = 0.0f;                              /* <= 0 -> raw D2D bit copy */
        CHECK(fdit_skin_blotch_v8_apply_rgb_f32(src, dst, NULL, chain, TW, TH, &pcfg, NULL) == 0, "passthrough rc==0");

        std::vector<uint32_t> got;
        dev_download_bits(dst, got, N3);
        CHECK(got == bits, "passthrough 0-ULP bit-exact (uint32 pattern compare incl. NaN bits, chain mask present)");

        /* semantic spot checks with std::isnan / isinf (never `x != NAN`) */
        float f_nan, f_pinf, f_ninf, f_huge;
        memcpy(&f_nan,  &got[0],       sizeof(float));
        memcpy(&f_pinf, &got[1],       sizeof(float));
        memcpy(&f_ninf, &got[2],       sizeof(float));
        memcpy(&f_huge, &got[N3 / 2],  sizeof(float));
        CHECK(std::isnan(f_nan) && std::isinf(f_pinf) && f_pinf > 0.0f &&
              std::isinf(f_ninf) && f_ninf < 0.0f && std::isfinite(f_huge),
              "passthrough hostile patterns preserved");

        /* dst == src passthrough is a zero-cost no-op returning success */
        CHECK(fdit_skin_blotch_v8_apply_rgb_f32(src, src, NULL, chain, TW, TH, &pcfg, NULL) == 0, "passthrough in-place no-op rc==0");

        /* negative opacity is out of the documented [0,1] range -> rejected before passthrough */
        FditSkinBlotchV8Config ncfg = dflt; ncfg.opacity = -0.5f;
        CHECK(fdit_skin_blotch_v8_apply_rgb_f32(src, dst, NULL, NULL, TW, TH, &ncfg, NULL) == -2, "-2 negative opacity rejected");

        CUDA_OK(cudaFree(src)); CUDA_OK(cudaFree(dst)); CUDA_OK(cudaFree(chain));
    }
    sec("passthrough 0-ULP");

    /* ---- CPU golden parity <= 8e-5 (standard + tan modes, protect + chain masks, poison coverage) ---- */
    sec_begin();
    {
        const int W = 197, H = 131;                         /* odd sizes stress replicate padding */
        const size_t N = (size_t)W * H, N3 = N * 3u;

        std::vector<SbSpot> blotches = {
            { 60.0f, 55.0f, 0.050f, 7.0f }, { 120.0f, 90.0f, 0.045f, 9.0f },
            { 150.0f, 40.0f, 0.040f, 6.0f }, { 95.0f, 115.0f, 0.048f, 8.0f },
        };
        std::vector<SbSpot> highlights = {
            { 45.0f, 35.0f, 0.10f, 3.5f }, { 135.0f, 70.0f, 0.12f, 4.0f },
        };
        std::vector<float> src = build_skin_image(W, H, 777u, blotches.data(), (int)blotches.size(),
                                                  highlights.data(), (int)highlights.size());

        /* hostile sanitize stress OUTSIDE the chain stripe (chain pixels copy raw src bits) */
        std::vector<char> injected(N, 0);
        {
            uint64_t s = 31337;
            const uint32_t hostile[] = { 0x7fc01234u, 0x7f800000u, 0xff800000u, 0x7e967699u };
            for (int k = 0; k < 40; ++k) {
                const int x = (int)(fd_t_unif(&s) * (float)(W * 3 / 4));
                const int y = (int)(fd_t_unif(&s) * (float)H);
                const int c = (int)(fd_t_unif(&s) * 3.0f);
                float hv; memcpy(&hv, &hostile[k % 4u], sizeof(uint32_t));
                src[((size_t)y * W + x) * 3u + c] = hv;
                injected[(size_t)y * W + x] = 1;
            }
        }

        std::vector<float> prot(N), chain(N);
        {   uint64_t s = 99;
            for (size_t q = 0; q < N; ++q) {
                const int x = (int)(q % (size_t)W), y = (int)(q / (size_t)W);
                float pv = 0.0f;
                if (x >= 20 && x < 60 && y >= 20 && y < 50) pv = 1.0f;          /* fully protected rect */
                else if (x >= 130 && x < 170 && y >= 95 && y < 125) pv = 0.4f; /* partial protect rect */
                else if (fd_t_unif(&s) < 0.15f) pv = fd_t_unif(&s);             /* scattered mottle */
                prot[q] = pv;
                float cv = (x >= W * 3 / 4) ? 1.0f : ((x % 17 == 3 && y % 13 == 5) ? 0.5f : 0.0f);
                chain[q] = cv;
            }
            prot[7] = NAN;                       /* sanitize-parity stress on the protect plane */
            chain[N - 1] = NAN;                  /* NaN chain comparison is false -> no bit copy */
            for (size_t q = 0; q < N; ++q) if (injected[q]) chain[q] = 0.0f;   /* keep hostile bits off chain px */
        }

        float* d_src = dev_upload(src);
        float* d_prot = dev_upload(prot);
        float* d_chain = dev_upload(chain);
        float* d_dst = dev_upload(std::vector<float>(N3, 0.0f));

        /* config A: documented defaults (standard skin gates), protect + chain active */
        dev_poison_nan(d_dst, N3);                        /* poison BEFORE apply (coverage hygiene) */
        int rcA = fdit_skin_blotch_v8_apply_rgb_f32(d_src, d_dst, d_prot, d_chain, W, H, &dflt, NULL);
        CHECK(rcA == 0, "parity A rc==0");
        std::vector<float> gotA; dev_download(d_dst, gotA, N3);

        SbGold goldA = cpu_golden(src, &prot, &chain, W, H, dflt);
        double maxdiffA = 0.0; size_t nanA = 0; bool rangeA = true;
        for (size_t i = 0; i < N3; ++i) {
            if (std::isnan(gotA[i])) { ++nanA; continue; }
            if (!(gotA[i] >= 0.0f && gotA[i] <= 1.0f)) rangeA = false;   /* blend of two [0,1] values */
            double d = std::fabs((double)gotA[i] - (double)goldA.rgb[i]);
            if (d > maxdiffA) maxdiffA = d;
        }
        CHECK(nanA == 0, "parity A: poisoned dst fully overwritten (no NaN survives)");
        CHECK(rangeA, "parity A: outputs within [0,1]");
        CHECK(maxdiffA <= 8e-5, "parity A max|gpu-golden| <= 8e-5");
        std::printf("     parity A (standard) max diff = %.3e\n", maxdiffA);

        /* config B: angel-tan mode + linear-in/out corner settings + partial opacity */
        FditSkinBlotchV8Config cfgB = dflt;
        cfgB.is_angel_tan = 1; cfgB.input_is_linear = 1; cfgB.opacity = 0.7f;
        cfgB.luma_lift_strength = 1.2f; cfgB.chroma_even_strength = 0.9f; cfgB.max_dl_lift = 0.12f;
        cfgB.sigma_uhf_4k = 3.0f; cfgB.r_mid_4k = 24.0f; cfgB.r_broad_4k = 96.0f;
        cfgB.eps_mid = 0.02f; cfgB.eps_broad = 0.03f; cfgB.eps_chroma = 0.01f;
        cfgB.edge_var_lo = 0.002f; cfgB.edge_var_hi = 0.05f; cfgB.max_lin = 0.95f;

        dev_poison_nan(d_dst, N3);
        int rcB = fdit_skin_blotch_v8_apply_rgb_f32(d_src, d_dst, d_prot, d_chain, W, H, &cfgB, NULL);
        CHECK(rcB == 0, "parity B rc==0");
        std::vector<float> gotB; dev_download(d_dst, gotB, N3);

        SbGold goldB = cpu_golden(src, &prot, &chain, W, H, cfgB);
        double maxdiffB = 0.0; size_t nanB = 0; bool rangeB = true;
        for (size_t i = 0; i < N3; ++i) {
            if (std::isnan(gotB[i])) { ++nanB; continue; }
            if (!(gotB[i] >= 0.0f && gotB[i] <= 1.0f)) rangeB = false;
            double d = std::fabs((double)gotB[i] - (double)goldB.rgb[i]);
            if (d > maxdiffB) maxdiffB = d;
        }
        CHECK(nanB == 0, "parity B: poisoned dst fully overwritten (no NaN survives)");
        CHECK(rangeB, "parity B: outputs within [0,1]");
        CHECK(maxdiffB <= 8e-5, "parity B max|gpu-golden| <= 8e-5");
        std::printf("     parity B (tan/linear) max diff = %.3e\n", maxdiffB);

        CUDA_OK(cudaFree(d_src)); CUDA_OK(cudaFree(d_prot)); CUDA_OK(cudaFree(d_chain)); CUDA_OK(cudaFree(d_dst));
    }

    /* Fast guided filter parity (He & Sun s=4 branch): 512x448 frame with radii forced above the fast
     * threshold while staying INSIDE the documented cfg ranges — min(W,H)=448 >= 256, r_mid_4k=160 (the
     * documented maximum) -> r_mid = lround(160*448/4160) = 17 >= 16 and r_broad_4k=320 (the documented
     * maximum) -> r_broad = lround(320*448/4160) = 34 >= 16 — so BOTH device and golden run the
     * downsample / quarter-res He machinery / bilinear-upsample path end to end for all four filters. */
    {
        const int W = 512, H = 448; const size_t N = (size_t)W * H, N3 = N * 3u;
        std::vector<SbSpot> blotches = { { 150.0f, 120.0f, 0.05f, 14.0f }, { 350.0f, 250.0f, 0.045f, 16.0f } };
        std::vector<SbSpot> highlights = { { 256.0f, 224.0f, 0.1f, 6.0f } };
        std::vector<float> src = build_skin_image(W, H, 31415u, blotches.data(), (int)blotches.size(),
                                                  highlights.data(), (int)highlights.size());
        std::vector<float> prot(N), chain(N);
        { uint64_t s = 4242;
          for (size_t q = 0; q < N; ++q) {
              prot[q] = fd_t_unif(&s) < 0.3f ? fd_t_unif(&s) : 0.0f;
              chain[q] = fd_t_unif(&s) < 0.25f ? 1.0f : 0.0f;
          } }

        FditSkinBlotchV8Config cfgC = dflt;
        cfgC.r_mid_4k = 160.0f;       /* documented max; s_res = 448/4160 -> r_mid = 17 >= 16 -> FAST mid   */
        cfgC.r_broad_4k = 320.0f;     /* documented max; r_broad = 34 >= 16 -> FAST broad + both chroma    */

        float* d_src = dev_upload(src);
        float* d_prot = dev_upload(prot);
        float* d_chain = dev_upload(chain);
        float* d_dst = dev_upload(std::vector<float>(N3, 0.0f));
        dev_poison_nan(d_dst, N3);
        int rcC = fdit_skin_blotch_v8_apply_rgb_f32(d_src, d_dst, d_prot, d_chain, W, H, &cfgC, NULL);
        CHECK(rcC == 0, "parity C (fast s=4) rc==0");
        std::vector<float> gotC; dev_download(d_dst, gotC, N3);

        SbGold goldC = cpu_golden(src, &prot, &chain, W, H, cfgC);
        double maxdiffC = 0.0; size_t nanC = 0; bool rangeC = true;
        for (size_t i = 0; i < N3; ++i) {
            if (std::isnan(gotC[i])) { ++nanC; continue; }
            if (!(gotC[i] >= 0.0f && gotC[i] <= 1.0f)) rangeC = false;
            double d = std::fabs((double)gotC[i] - (double)goldC.rgb[i]);
            if (d > maxdiffC) maxdiffC = d;
        }
        CHECK(nanC == 0, "parity C: poisoned dst fully overwritten (no NaN survives)");
        CHECK(rangeC, "parity C: outputs within [0,1]");
        CHECK(maxdiffC <= 8e-5, "parity C max|gpu-golden| <= 8e-5");
        std::printf("     parity C (fast s=4 guided) max diff = %.3e\n", maxdiffC);

        CUDA_OK(cudaFree(d_src)); CUDA_OK(cudaFree(d_prot)); CUDA_OK(cudaFree(d_chain)); CUDA_OK(cudaFree(d_dst));
    }

    /* tiny-dims parity (7x5): extreme partial-tile / clamp-replication stress with hostile bit patterns */
    {
        const int W = 7, H = 5; const size_t N3 = (size_t)W * H * 3u;
        std::vector<float> src = build_stress_image(W, H, 4242u);
        FditSkinBlotchV8Config tc = dflt; tc.opacity = 1.0f;
        float* d_src = dev_upload(src);
        float* d_dst = dev_upload(std::vector<float>(N3, 0.0f));
        dev_poison_nan(d_dst, N3);
        CHECK(fdit_skin_blotch_v8_apply_rgb_f32(d_src, d_dst, NULL, NULL, W, H, &tc, NULL) == 0, "tiny dims rc==0");
        std::vector<float> got; dev_download(d_dst, got, N3);
        SbGold gold = cpu_golden(src, nullptr, nullptr, W, H, tc);
        double maxd = 0.0; bool any_nan = false;
        for (size_t i = 0; i < N3; ++i) {
            if (std::isnan(got[i])) { any_nan = true; break; }
            double d = std::fabs((double)got[i] - (double)gold.rgb[i]); if (d > maxd) maxd = d;
        }
        CHECK(!any_nan && maxd <= 8e-5, "tiny dims parity <= 8e-5");
        std::printf("     tiny-dims max diff = %.3e\n", maxd);
        CUDA_OK(cudaFree(d_src)); CUDA_OK(cudaFree(d_dst));
    }
    sec("cpu golden parity");

    /* ---- exact 0-ULP chain-mask preservation with the full blotch lift cranked up ---- */
    sec_begin();
    {
        const int W = 224, H = 160; const size_t N = (size_t)W * H, N3 = N * 3u;
        std::vector<SbSpot> blotches = { { 70.0f, 60.0f, 0.06f, 10.0f }, { 150.0f, 110.0f, 0.055f, 12.0f } };
        std::vector<SbSpot> highlights = { { 110.0f, 45.0f, 0.11f, 4.0f } };
        std::vector<float> src = build_skin_image(W, H, 4242u, blotches.data(), (int)blotches.size(),
                                                  highlights.data(), (int)highlights.size());

        std::vector<float> chain(N);
        for (size_t q = 0; q < N; ++q) {
            const int x = (int)(q % (size_t)W), y = (int)(q / (size_t)W);
            chain[q] = (x >= W / 2) ? 1.0f : ((x % 11 == 2 && y % 9 == 4) ? 0.2f : 0.0f);
        }

        FditSkinBlotchV8Config scfg = dflt;      /* maximum-strength lift + evening */
        scfg.luma_lift_strength = 1.5f; scfg.chroma_even_strength = 1.5f; scfg.max_dl_lift = 0.25f;

        float* d_src = dev_upload(src);
        float* d_chain = dev_upload(chain);
        float* d_dst = dev_upload(std::vector<float>(N3, 0.0f));
        dev_poison_nan(d_dst, N3);
        CHECK(fdit_skin_blotch_v8_apply_rgb_f32(d_src, d_dst, NULL, d_chain, W, H, &scfg, NULL) == 0, "chain rc==0");

        std::vector<uint32_t> src_bits, dst_bits;
        dev_download_bits(d_src, src_bits, N3);
        dev_download_bits(d_dst, dst_bits, N3);

        size_t chain_px = 0, chain_exact = 0, nonchain_px = 0, nonchain_changed = 0;
        for (size_t q = 0; q < N; ++q) {
            const bool is_chain = chain[q] > 0.15f;
            bool eq = true;
            for (int c = 0; c < 3; ++c) if (dst_bits[q * 3u + c] != src_bits[q * 3u + c]) eq = false;
            if (is_chain) { ++chain_px; if (eq) ++chain_exact; }
            else { ++nonchain_px; if (!eq) ++nonchain_changed; }
        }
        CHECK(chain_px > 64 && chain_exact == chain_px, "chain px: exact 0-ULP uint32 bit preservation");
        CHECK(nonchain_changed * 2u > nonchain_px, "non-chain px: pipeline actually modifies most pixels");
        std::printf("     chain shield: %zu/%zu exact, %zu/%zu non-chain changed\n",
                    chain_exact, chain_px, nonchain_changed, nonchain_px);

        CUDA_OK(cudaFree(d_src)); CUDA_OK(cudaFree(d_chain)); CUDA_OK(cudaFree(d_dst));
    }
    sec("chain shield 0-ULP");

    /* ---- synthetic skin-blotch + pore metrics ---- */
    sec_begin();
    {
        const int W = 320, H = 240; const size_t N = (size_t)W * H, N3 = N * 3u;
        std::vector<SbSpot> blotches = {
            { 50.0f, 70.0f, 0.055f, 8.0f }, { 95.0f, 150.0f, 0.050f, 9.0f },
            { 130.0f, 60.0f, 0.052f, 8.0f }, { 70.0f, 190.0f, 0.048f, 7.0f },
            { 115.0f, 110.0f, 0.046f, 6.0f }, { 45.0f, 130.0f, 0.050f, 7.5f },
        };
        std::vector<SbSpot> highlights = {
            { 60.0f, 50.0f, 0.11f, 4.0f }, { 100.0f, 170.0f, 0.12f, 4.5f },   /* smooth highlights */
            { 85.0f, 95.0f, 0.30f, 3.0f },                                       /* specular dot (>=0.2) */
        };
        std::vector<float> src = build_skin_image(W, H, 90210u, blotches.data(), (int)blotches.size(),
                                                  highlights.data(), (int)highlights.size());

        float* d_src = dev_upload(src);
        float* d_dst = dev_upload(std::vector<float>(N3, 0.0f));
        dev_poison_nan(d_dst, N3);
        CHECK(fdit_skin_blotch_v8_apply_rgb_f32(d_src, d_dst, NULL, NULL, W, H, &dflt, NULL) == 0, "metrics apply rc==0");
        std::vector<float> got; dev_download(d_dst, got, N3);

        /* input-side planes from the golden run (standard mode debug planes) */
        SbGold gold = cpu_golden(src, nullptr, nullptr, W, H, dflt);

        /* output-side L plane from the device result */
        std::vector<float> L_out(N);
        bool any_nan = false;
        for (size_t q = 0; q < N; ++q) {
            for (int c = 0; c < 3; ++c) if (std::isnan(got[q * 3u + c])) any_nan = true;
            float r = t_clamp01(got[q * 3 + 0]), g = t_clamp01(got[q * 3 + 1]), b = t_clamp01(got[q * 3 + 2]);
            float Lo, Ao, Bo;
            t_oklab_fwd(t_srgb_to_linear(r), t_srgb_to_linear(g), t_srgb_to_linear(b), Lo, Ao, Bo);
            L_out[q] = Lo;
        }
        CHECK(!any_nan, "metrics: no NaN outputs");

        /* (1) sunken blotch dip std decreases by >= 15% over GENUINE LIFTED SKIN pixels: w_skin must be
         * saturated (hard-edge non-skin pixels have w_skin == 0 and are never lifted — including them would
         * pin the std ratio near 1) AND the dip must be substantial (the ss(0.002,0.016,dip) ramp gives
         * near-zero lift to marginal dips). */
        std::vector<float> dip_out_smooth, dip_out;
        t_dip_plane(L_out, dip_out_smooth, dip_out, W, H, t_params(W, H, dflt), dflt);
        std::vector<float> core(N, 0.0f); size_t core_n = 0;
        for (size_t q = 0; q < N; ++q)
            if (gold.w_skin_in[q] > 0.9f && gold.dip_in[q] > 0.01f) { core[q] = 1.0f; ++core_n; }
        const double sd_in = t_std_of(gold.dip_in, core);
        const double sd_out = t_std_of(dip_out, core);
        CHECK(core_n > 256 && sd_in > 1e-4, "metrics: blotch-core population populated");
        CHECK(sd_out <= 0.85 * sd_in, "metrics: blotch dip std decreases >= 15%");
        std::printf("     dip std: in %.3e -> out %.3e (ratio %.3f)\n", sd_in, sd_out, sd_in > 0 ? sd_out / sd_in : 0.0);

        /* (2) highlights are NEVER darkened: L_out >= L_in - 1e-4 at EVERY pixel */
        double worst_deficit = 0.0;
        for (size_t q = 0; q < N; ++q) {
            const double deficit = (double)gold.L0_in[q] - (double)L_out[q];
            if (deficit > worst_deficit) worst_deficit = deficit;
        }
        CHECK(worst_deficit <= 1e-4, "metrics: L_out >= L_in - 1e-4 at every pixel (highlights never darkened)");
        std::printf("     worst L deficit = %.3e\n", worst_deficit);

        /* (3) fine UHF pore delta preserved >= 99%: high-pass (5x5-box-residual) std ratio over a CLEAN
         * interior skin region — the right half of the frame carries no blotch/highlight halo (all spots
         * live at x <= 130 with halos reaching ~3 sigma <= 157), no green patch (fully left of W/4) and no
         * frame border, so the residual is pure pore texture in both input and output (the lift is exactly
         * zero there: pore-scale dips sit below the ss(0.002,0.016,dip) ramp). */
        std::vector<float> box_in(N), box_out(N), hp_in(N), hp_out(N);
        t_box_plain(gold.L0_in, box_in, W, H, 2);
        t_box_plain(L_out, box_out, W, H, 2);
        for (size_t q = 0; q < N; ++q) { hp_in[q] = gold.L0_in[q] - box_in[q]; hp_out[q] = L_out[q] - box_out[q]; }

        std::vector<float> region(N, 0.0f); size_t region_n = 0;
        for (int y = 24; y < H - 24; ++y)
            for (int x = W / 2 + 16; x < W - 24; ++x) {
                bool near_spot = false;
                for (const SbSpot& sp : blotches) {
                    const float dx = (float)x - sp.cx, dy = (float)y - sp.cy;
                    if (dx * dx + dy * dy < 30.0f * 30.0f) { near_spot = true; break; }
                }
                if (!near_spot) for (const SbSpot& sp : highlights) {
                    const float dx = (float)x - sp.cx, dy = (float)y - sp.cy;
                    if (dx * dx + dy * dy < 16.0f * 16.0f) { near_spot = true; break; }
                }
                if (!near_spot) { region[(size_t)y * W + x] = 1.0f; ++region_n; }
            }
        const double sHP_in = t_std_of(hp_in, region);
        const double sHP_out = t_std_of(hp_out, region);
        CHECK(region_n > 4096 && sHP_in > 1e-4, "metrics: pore region populated");
        CHECK(sHP_out >= 0.99 * sHP_in, "metrics: UHF pore delta preserved >= 99%");
        std::printf("     pore HP std: in %.3e -> out %.3e (ratio %.4f)\n", sHP_in, sHP_out, sHP_in > 0 ? sHP_out / sHP_in : 0.0);

        CUDA_OK(cudaFree(d_src)); CUDA_OK(cudaFree(d_dst));
    }
    sec("skin-blotch + pore metrics");

    /* ---- in-place (dst == src) bitwise identical to out-of-place ---- */
    sec_begin();
    {
        const int W = 173, H = 89;                          /* odd dims again */
        const size_t N = (size_t)W * H, N3 = N * 3u;

        std::vector<SbSpot> blotches = { { 60.0f, 40.0f, 0.05f, 7.0f }, { 120.0f, 60.0f, 0.045f, 8.0f } };
        std::vector<SbSpot> highlights = { { 90.0f, 30.0f, 0.1f, 3.5f } };
        std::vector<float> src = build_skin_image(W, H, 2024u, blotches.data(), (int)blotches.size(),
                                                  highlights.data(), (int)highlights.size());

        std::vector<float> prot(N), chain(N);
        { uint64_t s = 555;
          for (size_t q = 0; q < N; ++q) {
              prot[q] = fd_t_unif(&s) < 0.3f ? fd_t_unif(&s) : 0.0f;
              chain[q] = fd_t_unif(&s) < 0.25f ? 1.0f : 0.0f;
          } }

        float* d_src_oop = dev_upload(src);                 /* out-of-place source copy */
        float* d_src_ip  = dev_upload(src);                 /* in-place source copy */
        float* d_prot    = dev_upload(prot);
        float* d_chain   = dev_upload(chain);
        float* d_dst     = dev_upload(std::vector<float>(N3, 0.0f));

        dev_poison_nan(d_dst, N3);
        CHECK(fdit_skin_blotch_v8_apply_rgb_f32(d_src_oop, d_dst, d_prot, d_chain, W, H, &dflt, NULL) == 0, "inplace-test oop rc==0");
        CHECK(fdit_skin_blotch_v8_apply_rgb_f32(d_src_ip, d_src_ip, d_prot, d_chain, W, H, &dflt, NULL) == 0, "inplace-test ip rc==0");

        std::vector<uint32_t> bits_oop, bits_ip;
        dev_download_bits(d_dst, bits_oop, N3);
        dev_download_bits(d_src_ip, bits_ip, N3);
        CHECK(bits_oop == bits_ip, "in-place == out-of-place bitwise (uint32 pattern compare)");

        CUDA_OK(cudaFree(d_src_oop)); CUDA_OK(cudaFree(d_src_ip)); CUDA_OK(cudaFree(d_prot));
        CUDA_OK(cudaFree(d_chain)); CUDA_OK(cudaFree(d_dst));
    }
    sec("in-place == out-of-place");

    /* ---- CUDA Graph capture/replay: poisoned dst before capture AND every replay + 0 B VRAM delta ---- */
    sec_begin();
    {
        const int W = 512, H = 384; const size_t N = (size_t)W * H, N3 = N * 3u;
        std::vector<SbSpot> blotches = { { 200.0f, 150.0f, 0.05f, 12.0f }, { 350.0f, 250.0f, 0.045f, 14.0f } };
        std::vector<SbSpot> highlights = { { 280.0f, 120.0f, 0.1f, 6.0f } };
        std::vector<float> src = build_skin_image(W, H, 60606u, blotches.data(), (int)blotches.size(),
                                                  highlights.data(), (int)highlights.size());
        std::vector<float> prot(N), chain(N);
        { uint64_t s = 77;
          for (size_t q = 0; q < N; ++q) {
              prot[q] = fd_t_unif(&s) < 0.4f ? fd_t_unif(&s) : 0.0f;
              chain[q] = fd_t_unif(&s) < 0.3f ? 1.0f : 0.0f;
          } }

        float* d_src = dev_upload(src);
        float* d_prot = dev_upload(prot);
        float* d_chain = dev_upload(chain);
        float* d_dst = dev_upload(std::vector<float>(N3, 0.0f));

        /* eager reference on the default stream */
        CHECK(fdit_skin_blotch_v8_apply_rgb_f32(d_src, d_dst, d_prot, d_chain, W, H, &dflt, NULL) == 0, "graph: eager ref rc==0");
        std::vector<uint32_t> ref_bits; dev_download_bits(d_dst, ref_bits, N3);

        cudaStream_t cap = nullptr; CUDA_OK(cudaStreamCreate(&cap));

        /* warm up on the capture stream so the alloc-once scratch pool is fully grown BEFORE capture:
         * pool reuse only during capture -> no cudaMalloc can ever happen mid-capture. */
        CHECK(fdit_skin_blotch_v8_apply_rgb_f32(d_src, d_dst, d_prot, d_chain, W, H, &dflt, cap) == 0, "graph: warmup rc==0");
        CUDA_OK(cudaStreamSynchronize(cap));

        dev_poison_nan(d_dst, N3);                          /* poison before capture */
        cudaGraph_t graph = nullptr; cudaGraphExec_t exec = nullptr;
        CUDA_OK(cudaStreamBeginCapture(cap, cudaStreamCaptureModeThreadLocal));
        const int rc_cap = fdit_skin_blotch_v8_apply_rgb_f32(d_src, d_dst, d_prot, d_chain, W, H, &dflt, cap);
        CHECK(rc_cap == 0, "graph: captured apply rc==0");
        CUDA_OK(cudaStreamEndCapture(cap, &graph));
        CHECK(graph != nullptr, "graph: EndCapture produced a graph");
        CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));   /* repo-proven overload */

        /* one warm replay before asserting anything (hygiene), then poison + replay x3 cycles with
         * bitwise-stability and exact-zero free-VRAM-delta checks per cycle. */
        dev_poison_nan(d_dst, N3);
        CUDA_OK(cudaGraphLaunch(exec, cap)); CUDA_OK(cudaStreamSynchronize(cap));

        bool rep_ok = true; long long last_delta = -1; std::vector<uint32_t> got;
        for (int cycle = 0; cycle < 3 && rep_ok; ++cycle) {
            size_t free_b = 0, total = 0, free_a = 0;
            if (cudaMemGetInfo(&free_b, &total) != cudaSuccess) { rep_ok = false; break; }
            dev_poison_nan(d_dst, N3);                      /* poison before every replay */
            if (cudaGraphLaunch(exec, cap) != cudaSuccess) { rep_ok = false; break; }
            CUDA_OK(cudaStreamSynchronize(cap));
            if (cudaMemGetInfo(&free_a, &total) != cudaSuccess) { rep_ok = false; break; }
            const long long delta = (long long)free_a - (long long)free_b;   /* must be EXACTLY 0 */
            last_delta = delta;
            if (delta != 0) rep_ok = false;
            dev_download_bits(d_dst, got, N3);
            if (got != ref_bits) rep_ok = false;            /* bitwise-stable replays vs eager ref */
        }
        CHECK(rep_ok && last_delta == 0,
              "graph replay: bitwise-stable outputs + 0 B VRAM delta across 3 cycles");

        CUDA_OK(cudaGraphExecDestroy(exec)); CUDA_OK(cudaGraphDestroy(graph)); CUDA_OK(cudaStreamDestroy(cap));
        CUDA_OK(cudaFree(d_src)); CUDA_OK(cudaFree(d_prot)); CUDA_OK(cudaFree(d_chain)); CUDA_OK(cudaFree(d_dst));
    }
    sec("CUDA Graph capture/replay");

    /* ---- 0 B VRAM leak across 3 repeated cycles (warm up ONCE first, delta == 0 exactly) ---- */
    sec_begin();
    {
        const int W = 2560, H = 1440;                       /* ~3.7MP: fast cycles, real scratch growth */
        const size_t N3 = (size_t)W * H * 3u;
        std::vector<float> h_src(N3, 0.4f), h_dst(N3, 0.0f);
        uint64_t s = 8; for (size_t i = 0; i < N3; i += 7u) h_src[i] = fd_t_unif(&s);   /* sparse structure */

        float* d_src = dev_upload(h_src);                   /* ALL allocations happen BEFORE sampling */
        float* d_dst = dev_upload(h_dst);

        /* warm up once so the alloc-once scratch pool is fully grown before any delta sampling */
        CHECK(fdit_skin_blotch_v8_apply_rgb_f32(d_src, d_dst, NULL, NULL, W, H, &dflt, NULL) == 0, "leak warmup rc==0");
        CUDA_OK(cudaDeviceSynchronize());

        bool leak_ok = true; long long last_delta = -1;
        for (int cycle = 0; cycle < 3 && leak_ok; ++cycle) {
            size_t free_b = 0, total = 0, free_a = 0;
            if (cudaMemGetInfo(&free_b, &total) != cudaSuccess) { leak_ok = false; break; }
            if (fdit_skin_blotch_v8_apply_rgb_f32(d_src, d_dst, NULL, NULL, W, H, &dflt, NULL) != 0) { leak_ok = false; break; }
            CUDA_OK(cudaDeviceSynchronize());
            if (cudaMemGetInfo(&free_a, &total) != cudaSuccess) { leak_ok = false; break; }
            const long long delta = (long long)free_a - (long long)free_b;   /* must be EXACTLY 0 */
            last_delta = delta;
            std::printf("     leak cycle %d: delta = %lld B\n", cycle + 1, delta);
            if (delta != 0) leak_ok = false;
        }
        CHECK(leak_ok && last_delta == 0, "0 B VRAM leak across 3 repeated cycles (cudaMemGetInfo delta == 0)");

        CUDA_OK(cudaFree(d_src)); CUDA_OK(cudaFree(d_dst));
    }
    sec("VRAM leak (3 cycles)");

    /* ---- 26MP latency bench < 25.0 ms ---- */
    sec_begin();
    {
        const int W = 6240, H = 4160;                       /* 26MP contract frame */
        const size_t N3 = (size_t)W * H * 3u;

        /* textured + saturated content (not flat): exercises decode/sanitize/gamut-bisection paths at
         * full frame while keeping kernel work data-independent (worst-case BW preserved). */
        std::vector<float> h_src(N3);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const size_t p = ((size_t)y * (size_t)W + (size_t)x) * 3u;
                const int pi = (y / (H / 4)) % 4, pj = (x / (W / 4)) % 4;
                const float t = (float)((x * 7 + y * 13) % 64) / 63.0f;
                h_src[p + 0] = ((pi + pj) & 1) ? (0.2f + 0.6f * t) : (0.8f - 0.6f * t);
                h_src[p + 1] = ((pi ^ pj) & 1) ? (0.8f - 0.6f * t) : (0.2f + 0.6f * t);
                h_src[p + 2] = 0.25f + 0.5f * t;
                if (((p / 3u) % 4096u) == 123u) h_src[p + 0] = NAN;   /* sparse hostile sanitize stress */
            }
        }
        float* d_src = dev_upload(h_src);                   /* explicit sizeof product inside helper */
        float* d_dst = dev_upload(std::vector<float>(N3, 0.0f));
        CHECK(d_src != nullptr && d_dst != nullptr, "bench buffers allocated");

        FditSkinBlotchV8Config bcfg = dflt;                 /* full default engine load */

        /* warmup calls + sync so clocks/pool are hot before timing */
        for (int w = 0; w < 2; ++w) {
            CHECK(fdit_skin_blotch_v8_apply_rgb_f32(d_src, d_dst, NULL, NULL, W, H, &bcfg, NULL) == 0, "bench warmup rc==0");
            CUDA_OK(cudaDeviceSynchronize());
        }

        cudaEvent_t t0 = nullptr, t1 = nullptr;
        CUDA_OK(cudaEventCreate(&t0)); CUDA_OK(cudaEventCreate(&t1));
        const int ITERS = 5;
        CUDA_OK(cudaEventRecord(t0));
        for (int i = 0; i < ITERS; ++i) {
            CHECK(fdit_skin_blotch_v8_apply_rgb_f32(d_src, d_dst, NULL, NULL, W, H, &bcfg, NULL) == 0, "bench iter rc==0");
        }
        CUDA_OK(cudaEventRecord(t1));
        CUDA_OK(cudaEventSynchronize(t1));
        float ms_total = 0.0f;
        CUDA_OK(cudaEventElapsedTime(&ms_total, t0, t1));
        const double mean_ms = (double)ms_total / (double)ITERS;
        std::printf("     26MP bench: mean %.3f ms over %d iters (budget 25.0 ms)\n", mean_ms, ITERS);
        CHECK(mean_ms < 25.0, "26MP latency < 25.0 ms");

        /* sanity: sampled output region finite & in range after the timed runs */
        std::vector<float> probe(4u * 3u);                  /* first row's first 4 pixels */
        CUDA_OK(cudaMemcpy(probe.data(), d_dst, 4u * 3u * sizeof(float), cudaMemcpyDeviceToHost));
        bool sane = true;
        for (size_t i = 0; i < probe.size(); ++i) if (!(std::isfinite(probe[i]) && probe[i] >= 0.0f && probe[i] <= 1.0f)) sane = false;
        CHECK(sane, "bench output sanity (finite [0,1])");

        CUDA_OK(cudaEventDestroy(t0)); CUDA_OK(cudaEventDestroy(t1));
        CUDA_OK(cudaFree(d_src)); CUDA_OK(cudaFree(d_dst));
    }
    sec("26MP latency bench");

    std::printf("TOTAL checks=%d fails=%d\n", g_checks, g_fails);
    return g_fails ? 1 : 0;                                 /* scratch pool frees via atexit at exit */
}
