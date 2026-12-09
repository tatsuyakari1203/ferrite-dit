/* Ferrite-DiT Wave FD-W25d — Pure-CUDA 4-Stage Physically-Grounded Optical Lens Matching engine
 * (fdit_lens_match): matches wide-angle 13mm f/1.4 character toward a 27mm f/1.2 Pro rendering.
 * See fdit_lens_match.h for the public contract. Hygiene notes honored throughout this TU:
 *   - ALL pointers on the public API are CUDA DEVICE pointers: zero H2D/D2H staging on the compute
 *     path (the only cudaMemcpy is the bit-exact DeviceToDevice px*3 float passthrough copy taken
 *     when opacity <= 0). Every cudaMemcpy byte count is an explicit sizeof(T) product, never a bare
 *     element count.
 *   - Alloc-once process-global mutex-guarded scratch pool (raw pointers + std::atexit release hook
 *     -> no C++ dtors leak into nm); the scratch mutex is held across scratch acquisition AND every
 *     kernel launch; an implicit device sync happens only when the pool must grow/realloc (cudaMalloc),
 *     never per call -> zero VRAM leak, zero churn, 100% CUDA Graph safe (no sync inside the launch
 *     sequence once the pool is warm).
 *   - ALL static __global__ kernels live at file scope OUTSIDE any anonymous namespace and are
 *     `static`, so nm -g --defined-only exports exactly the two FDIT_API T symbols.
 *   - Kernels use scalar registers only: no local stack arrays anywhere (the box blur is a direct
 *     ascending-tap replicate-padded sum with grid-stride pointwise threads — no SMEM tiles, no weight
 *     tables). ZERO FP64 in any device stage (every literal carries an f suffix). Transcendental policy:
 *     standard-precision libdevice exp2f/log2f/cbrtf plus a table-free custom atan2 (fd_lm_atan2) and
 *     the hardware MUFU sin/cos intrinsics (__sinf/__cosf, abs err ~3.6e-7 over [-pi,pi]) — libdevice
 *     atan2f/hypotf/cosf/sinf combinations make ptxas stage internal tables into LOCAL memory, so the
 *     hue path avoids them entirely (hypot -> sqrtf(A*A+B*B)); the CPU golden reference mirrors the
 *     same formulas within the 5e-5 parity budget.
 *   - Precision policy: the CPU golden reference in test_lens_match.cpp mirrors the device math
 *     line-for-line (same constants, same operation order, same ascending tap order, same 18-iteration
 *     bisection) so device and golden agree within the required 5e-5 parity budget.
 */

#include "fdit_lens_match.h"

#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <mutex>

#define FD_LM_BLOCK 256                 /* pointwise + box threads/block */
#define FD_LM_NPLANES 6                 /* S0,S1,S2 (RGB->LAB scratch) + pH,pLf,pLc (box temps) */
#define FD_LM_PI 3.14159265358979f
#define FD_LM_LOG2E 1.4426950408889634f

/* ------------------------------------------------------------------ */
/* Device helpers (inline scalar floats only — never host constexpr). */
/* ------------------------------------------------------------------ */

static __device__ __forceinline__ float fd_lm_clamp01(float v) {
    if (!isfinite(v)) return 0.0f;        /* NaN/Inf/3e38-safe -> exact 0.0f */
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

/* Smoothstep with the contract's argument order (e0, e1, x): every call site passes (lo, hi, value). */
static __device__ __forceinline__ float fd_lm_sstep(float e0, float e1, float x) {
    float t = (x - e0) / (e1 - e0);
    t = t < 0.0f ? 0.0f : (t > 1.0f ? 1.0f : t);
    return t * t * (3.0f - 2.0f * t);
}

/* Fast exp2/log2-domain pow (sRGB transfer): pow(x,y) == exp2(y*log2(x)), x > 0. */
static __device__ __forceinline__ float fd_lm_pow_fast(float x, float y) {
    if (!(x > 0.0f)) return 0.0f;         /* also catches NaN -> exact 0 */
    return exp2f(y * log2f(x));
}

static __device__ __forceinline__ float fd_lm_srgb_to_linear(float c) {
    return c <= 0.04045f ? c * (1.0f / 12.92f)
                         : fd_lm_pow_fast((c + 0.055f) * (1.0f / 1.055f), 2.4f);
}

static __device__ __forceinline__ float fd_lm_linear_to_srgb(float c) {
    return c <= 0.0031308f ? c * 12.92f
                           : 1.055f * fd_lm_pow_fast(c, 1.0f / 2.4f) - 0.055f;
}

/* Björn Ottosson OKLab forward (linear RGB -> L,a,b). */
static __device__ __forceinline__ void fd_lm_oklab_fwd(float r, float g, float b,
                                                       float& L, float& A, float& B) {
    float l = 0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b;
    float m = 0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b;
    float s = 0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b;
    l = cbrtf(l); m = cbrtf(m); s = cbrtf(s);
    L = 0.2104542553f * l + 0.7936177850f * m - 0.0040720468f * s;
    A = 1.9779984951f * l - 2.4285922050f * m + 0.4505937099f * s;
    B = 0.0259040371f * l + 0.7827717662f * m - 0.8086757660f * s;
}

/* OKLab inverse at fixed L with chroma (A,B): returns linear RGB (unclamped). */
static __device__ __forceinline__ void fd_lm_oklab_inv(float L, float A, float B,
                                                       float& r, float& g, float& b) {
    float l_ = L + 0.3963377774f * A + 0.2158037573f * B;
    float m_ = L - 0.1055613458f * A - 0.0638541728f * B;
    float s_ = L - 0.0894841775f * A - 1.2914855480f * B;
    float l = l_ * l_ * l_, m = m_ * m_ * m_, s = s_ * s_ * s_;
    r =  4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s;
    g = -1.2684380046f * l + 2.6097574011f * m - 0.3413193963f * s;
    b = -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s;
}

/* Gamut predicate for the hoisted chroma bisection: every reconstructed linear channel inside
 * [0, max_lin]. NaN-safe by construction (any comparison against NaN is false). */
static __device__ __forceinline__ bool fd_lm_gamut_ok(float L, float A, float B, float max_lin) {
    float r, g, b;
    fd_lm_oklab_inv(L, A, B, r, g, b);
    return r >= 0.0f && r <= max_lin && g >= 0.0f && g <= max_lin && b >= 0.0f && b <= max_lin;
}

/* Largest chroma scale s in [0,1] keeping (L, s*A, s*B) inside the gamut box [0, max_lin]
 * (s == 0 degenerates to exact gray, essentially always valid). Fixed 18 iterations -> tol 2^-18. */
static __device__ __forceinline__ float fd_lm_bisect_chroma(float L, float A, float B, float max_lin) {
    if (fd_lm_gamut_ok(L, A, B, max_lin)) return 1.0f;
    float lo = 0.0f, hi = 1.0f;
    for (int i = 0; i < 18; ++i) {
        const float mid = 0.5f * (lo + hi);
        if (fd_lm_gamut_ok(L, mid * A, mid * B, max_lin)) lo = mid; else hi = mid;
    }
    return lo;
}

/* Continuous optical skin wedge: h~16..76 deg, C~0.02..0.16, L~0.25..0.90 — ZERO hard segmentation. */
static __device__ __forceinline__ float fd_lm_w_skin(float h_deg, float C, float L) {
    return fd_lm_sstep(16.0f, 28.0f, h_deg)   * (1.0f - fd_lm_sstep(64.0f, 76.0f, h_deg))
         * fd_lm_sstep(0.02f, 0.035f, C)      * (1.0f - fd_lm_sstep(0.145f, 0.16f, C))
         * fd_lm_sstep(0.25f, 0.33f, L)       * (1.0f - fd_lm_sstep(0.82f, 0.90f, L));
}

/* Cobalt wedge: h~210..275 deg with a soft chroma-presence gate. */
static __device__ __forceinline__ float fd_lm_w_cobalt(float h_deg, float C) {
    return fd_lm_sstep(210.0f, 225.0f, h_deg) * (1.0f - fd_lm_sstep(260.0f, 275.0f, h_deg))
         * fd_lm_sstep(0.008f, 0.025f, C);
}

/* Table-free FP32 atan2(y,x) in [-pi,pi]: the min/max ratio r in [0,1] is split at tan(pi/8):
 * r <= tan(pi/8) evaluates the truncated odd Taylor series P(r) directly, while r > tan(pi/8)
 * folds via the pi/4 - atan((1-r)/(1+r)) identity so the polynomial argument is ALWAYS in
 * [0, tan(pi/8)] and the truncation error stays < 8e-7 rad everywhere (the unconditional fold
 * used to evaluate P near q -> 1 where the 6-term series drifts up to 0.0414 rad). Deliberately
 * NOT libdevice atan2f: inlining libdevice atan2f together with
 * cosf/sinf makes ptxas keep its internal staging buffer in LOCAL memory (32-byte stack frame);
 * this scalar-register form keeps every kernel at STACK:0 / LOCAL:0; the CPU golden reference
 * t_atan2 uses the true libm atan2 and validates this polynomial to < 8e-7 rad. */
static __device__ __forceinline__ float fd_lm_atan2(float y, float x) {
    if (y == 0.0f) return x < 0.0f ? FD_LM_PI : 0.0f;   /* axis/degenerate case (also atan2(0,0)==0) */
    const float ax = fabsf(x), ay = fabsf(y);
    const bool swap = ay > ax;                          /* |y| > |x| -> cofactor identity */
    const float r  = swap ? ax / ay : ay / ax;          /* min/max ratio in [0,1] (denominator > 0) */
    const bool fold = r > 0.41421356237309505f;         /* tan(pi/8): domain split of the fold */
    const float q  = fold ? (1.0f - r) / (1.0f + r) : r; /* polynomial argument strictly in [0, tan(pi/8)] */
    const float q2 = q * q;
    /* P(q) = q - q^3/3 + q^5/5 - q^7/7 + q^9/9 - q^11/11  (Horner in q^2) */
    const float P = q * (1.0f + q2 * (-0.333333333333333315f
                       + q2 * (0.200000000000000011f
                       + q2 * (-0.142857142857142849f
                       + q2 * (0.111111111111111095f
                       + q2 * (-0.090909090909090936f))))));
    float a = fold ? (0.25f * FD_LM_PI - P) : P;        /* atan(r) magnitude base: pi/4 - P when folded, else P */
    if (swap) a = 0.5f * FD_LM_PI - a;                  /* |y| > |x| cofactor fold */
    if (x < 0.0f) a = FD_LM_PI - a;                     /* left half-plane */
    if (y < 0.0f) a = -a;                               /* lower half-plane */
    return a;
}

/* C2 smooth pearl highlight roll-off above the knee toward the asymptotic ceiling: monotone,
 * value- and slope-continuous at the knee, y < ceil always -> 0.00% highlight clip by construction.
 * exp(-t) is evaluated through the stack-free hardware-friendly exp2f path (exp2f(-t*log2e)). */
static __device__ __forceinline__ float fd_lm_pearl(float x, float knee, float ceil_v) {
    if (x <= knee) return x;
    const float span = ceil_v - knee;             /* > 0 guaranteed by cfg validation */
    return knee + span * (1.0f - exp2f(-(x - knee) / span * FD_LM_LOG2E));
}

/* ------------------------------------------------------------------ */
/* Static __global__ kernels — file scope OUTSIDE any anonymous namespace, all `static` */
/* so nm -g exports only the two FDIT_API symbols.                            */
/* ------------------------------------------------------------------ */

/* Stage 1: sanitize + optional sRGB decode -> shadow-safe veiling glare subtraction -> radial
 * cos^4 vignette lift + warm edge recovery -> T-stop linear exposure. Writes the linear RGB triple
 * into scratch planes S0/S1/S2. src is never aliased by any other buffer in this kernel -> restrict. */
static __global__ void __launch_bounds__(FD_LM_BLOCK)
fd_lm_k_stage1(const float* __restrict__ src, float* __restrict__ S0,
               float* __restrict__ S1, float* __restrict__ S2,
               int W, int H, FditLensMatchConfig c) {
    const size_t total = (size_t)W * (size_t)H;
    const float inv_w = 1.0f / (float)W;
    const float inv_h = 1.0f / (float)H;
    const float expo = exp2f(c.tstop_ev);
    for (size_t p = (size_t)blockIdx.x * blockDim.x + threadIdx.x; p < total;
         p += (size_t)gridDim.x * blockDim.x) {
        const size_t b3 = p * 3u;
        const int x = (int)(p % (size_t)W);
        const int y = (int)(p / (size_t)W);

        float lr = fd_lm_clamp01(src[b3 + 0]);
        float lg = fd_lm_clamp01(src[b3 + 1]);
        float lb = fd_lm_clamp01(src[b3 + 2]);
        if (c.input_is_linear == 0) {
            lr = fd_lm_srgb_to_linear(lr); lg = fd_lm_srgb_to_linear(lg); lb = fd_lm_srgb_to_linear(lb);
        }

        /* Shadow-safe veiling glare subtraction: v_c = min(strength*base_c, max_frac*x_c) <= x_c
         * guarantees the residual never goes negative -> 0.00% hard shadow crush. */
        lr -= fminf(c.deveil_strength * c.veiling_base_r, c.deveil_max_frac * lr);
        lg -= fminf(c.deveil_strength * c.veiling_base_g, c.deveil_max_frac * lg);
        lb -= fminf(c.deveil_strength * c.veiling_base_b, c.deveil_max_frac * lb);

        /* Radial cos^4-style vignette lift + subtle warm edge recovery + T-stop exposure. */
        const float nx = ((float)x + 0.5f) * inv_w - 0.5f;
        const float ny = ((float)y + 0.5f) * inv_h - 0.5f;
        const float r2 = nx * nx * 4.0f + ny * ny * 4.0f;
        const float wgt = fminf(1.0f, r2 * r2);
        const float gain = (1.0f + c.vignette_lift * wgt) * expo;
        lr *= gain * (1.0f + c.vignette_warm * wgt);
        lg *= gain;
        lb *= gain * (1.0f - c.vignette_warm * wgt);

        S0[p] = lr; S1[p] = lg; S2[p] = lb;
    }
}

/* Stage 2 (in-place over S0/S1/S2): 3x3 spectral coating & channel separation matrix -> C2 pearl
 * shoulder roll-off -> OKLab forward -> continuous skin-wedge hue restore + cobalt-wedge hue shift.
 * The three planes are distinct buffers and no other pointer in this kernel touches them -> restrict. */
static __global__ void __launch_bounds__(FD_LM_BLOCK)
fd_lm_k_stage2(float* __restrict__ S0, float* __restrict__ S1, float* __restrict__ S2,
               int W, int H, FditLensMatchConfig c) {
    const size_t total = (size_t)W * (size_t)H;
    const float w = c.coating_warmth, t = c.coating_tint, s = c.spectral_sep;
    for (size_t p = (size_t)blockIdx.x * blockDim.x + threadIdx.x; p < total;
         p += (size_t)gridDim.x * blockDim.x) {
        float r = S0[p], g = S1[p], b = S2[p];

        /* Spectral coating matrix (contract form), clamped >= 0. */
        float rr = (1.0f + w + s) * r - 0.5f * s * g - 0.5f * s * b;
        float gg = -0.5f * s * r + (1.0f + t + s) * g - 0.5f * s * b;
        float bb = -0.5f * s * r - 0.5f * s * g + (1.0f - w - t + s) * b;
        r = rr < 0.0f ? 0.0f : rr;
        g = gg < 0.0f ? 0.0f : gg;
        b = bb < 0.0f ? 0.0f : bb;

        /* C2 pearl highlight roll-off toward the asymptotic ceiling (never clips). */
        r = fd_lm_pearl(r, c.pearl_knee, c.pearl_ceil);
        g = fd_lm_pearl(g, c.pearl_knee, c.pearl_ceil);
        b = fd_lm_pearl(b, c.pearl_knee, c.pearl_ceil);

        float L, A, B;
        fd_lm_oklab_fwd(r, g, b, L, A, B);

        /* OKLCh alignment: rotate hue by the skin-wedge restore + cobalt-wedge shift (magnitude of
         * chroma preserved by the rotation itself). hypot via sqrtf and MUFU sin/cos keep the kernel
         * at STACK:0 / LOCAL:0 (see file header). */
        const float C = sqrtf(A * A + B * B);
        const float ha = fd_lm_atan2(B, A);
        float h_deg = ha * (180.0f / FD_LM_PI);
        if (h_deg < 0.0f) h_deg += 360.0f;        /* ha in [-pi,pi] -> one wrap suffices (no fmodf) */
        const float dh = (c.skin_hue_restore_deg * fd_lm_w_skin(h_deg, C, L)
                        + c.cobalt_hue_shift_deg * fd_lm_w_cobalt(h_deg, C)) * (FD_LM_PI / 180.0f);
        const float ha2 = ha + dh;
        S0[p] = L; S1[p] = C * __cosf(ha2); S2[p] = C * __sinf(ha2);
    }
}

/* Stage 3 (in-place over S0/S1/S2): skin-protected subtractive optical density — richer non-skin
 * chroma and proportional optical luminance deepening — then an 18-iteration fixed-L chroma
 * bisection folding the gamut scale into the stored A/B planes so every downstream stage sees a
 * linear-RGB-gamut-safe (L,A,B) triple inside [0, pearl_ceil]. */
static __global__ void __launch_bounds__(FD_LM_BLOCK)
fd_lm_k_stage3(float* __restrict__ S0, float* __restrict__ S1, float* __restrict__ S2,
               int W, int H, FditLensMatchConfig c) {
    const size_t total = (size_t)W * (size_t)H;
    for (size_t p = (size_t)blockIdx.x * blockDim.x + threadIdx.x; p < total;
         p += (size_t)gridDim.x * blockDim.x) {
        const float L = S0[p], A = S1[p], B = S2[p];

        const float C = sqrtf(A * A + B * B);
        const float ha = fd_lm_atan2(B, A);
        float h_deg = ha * (180.0f / FD_LM_PI);
        if (h_deg < 0.0f) h_deg += 360.0f;        /* ha in [-pi,pi] -> one wrap suffices (no fmodf) */
        const float k = 1.0f - c.skin_protect * fd_lm_w_skin(h_deg, C, L);

        /* Subtractive dye density: chroma richening then proportional luminance deepening. */
        const float Cn = C * (1.0f + k * c.subtractive_chroma);
        float Ln = L * (1.0f - k * c.subtractive_density * Cn);
        Ln = Ln < 0.0f ? 0.0f : (Ln > 1.0f ? 1.0f : Ln);

        /* Fixed-L chroma bisection keeping linear RGB inside [0, pearl_ceil]; fold the scale in. */
        const float sc = fd_lm_bisect_chroma(Ln, Cn * __cosf(ha), Cn * __sinf(ha), c.pearl_ceil);
        S0[p] = Ln; S1[p] = sc * Cn * __cosf(ha); S2[p] = sc * Cn * __sinf(ha);
    }
}

/* Separable replicate-padded box blur pass along one axis (axis 0 = horizontal, axis 1 = vertical).
 * Direct ascending-tap sum with replicate-clamped coordinates — grid-stride pointwise threads, scalar
 * registers only (no SMEM tiles, no weight tables -> zero stack frame). The ascending tap order is
 * mirrored EXACTLY by the CPU golden reference t_box so device and golden agree to the last ULP of
 * the summation chain. in/out are distinct scratch planes -> restrict on both. */
static __global__ void __launch_bounds__(FD_LM_BLOCK)
fd_lm_k_box(const float* __restrict__ in, float* __restrict__ out,
            int W, int H, int R, int axis, float inv_n) {
    const size_t total = (size_t)W * (size_t)H;
    for (size_t p = (size_t)blockIdx.x * blockDim.x + threadIdx.x; p < total;
         p += (size_t)gridDim.x * blockDim.x) {
        const int x = (int)(p % (size_t)W);
        const int y = (int)(p / (size_t)W);
        float acc = 0.0f;
        for (int d = -R; d <= R; ++d) {
            if (axis == 0) {
                int cx = x + d; cx = cx < 0 ? 0 : (cx >= W ? W - 1 : cx);
                acc += in[(size_t)y * (size_t)W + (size_t)cx];
            } else {
                int cy = y + d; cy = cy < 0 ? 0 : (cy >= H ? H - 1 : cy);
                acc += in[(size_t)cy * (size_t)W + (size_t)x];
            }
        }
        out[p] = acc * inv_n;
    }
}

/* Stage 4 mid-MTF composition (in-place over S0 == L3): mid-band detail M = L_fine - L_coarse
 * (UHF below mtf_fine_px never reaches the coarse plane, so pores are never amplified), halo-stopping
 * roll-off M_safe = M / (1 + |M|/tau), then L4 = clamp(L3 + micro_contrast * M_safe, 0, 1). */
static __global__ void __launch_bounds__(FD_LM_BLOCK)
fd_lm_k_mtf(float* __restrict__ S0, const float* __restrict__ Lf, const float* __restrict__ Lc,
            int W, int H, FditLensMatchConfig c) {
    const size_t total = (size_t)W * (size_t)H;
    for (size_t p = (size_t)blockIdx.x * blockDim.x + threadIdx.x; p < total;
         p += (size_t)gridDim.x * blockDim.x) {
        const float M = Lf[p] - Lc[p];
        const float M_safe = M / (1.0f + fabsf(M) / c.mtf_halo_tau);
        float L4 = S0[p] + c.mtf_micro_contrast * M_safe;
        L4 = L4 < 0.0f ? 0.0f : (L4 > 1.0f ? 1.0f : L4);
        S0[p] = L4;
    }
}

/* Final reconstruct: gamut-safe OKLab inverse of (L4, A3, B3) via the same 18-iteration fixed-L
 * bisection inside [0, pearl_ceil], channel clamp, optional sRGB re-encode, and display-domain opacity
 * blend against the sanitized input. NO __restrict__ on src/dst: in-place aliasing is contractually
 * allowed and would be UB under restrict qualifiers; every thread reads all three source channels
 * before writing its destination pixel, so dst == src bitwise-parity holds. */
static __global__ void __launch_bounds__(FD_LM_BLOCK)
fd_lm_k_final(const float* S0, const float* __restrict__ S1, const float* __restrict__ S2,
              const float* src, float* dst, int W, int H, FditLensMatchConfig c) {
    const size_t total = (size_t)W * (size_t)H;
    const float inv_op = 1.0f - c.opacity;
    for (size_t p = (size_t)blockIdx.x * blockDim.x + threadIdx.x; p < total;
         p += (size_t)gridDim.x * blockDim.x) {
        const size_t b3 = p * 3u;

        /* Sanitized source channels (display-domain reference for the opacity blend). */
        const float sr = fd_lm_clamp01(src[b3 + 0]);
        const float sg = fd_lm_clamp01(src[b3 + 1]);
        const float sb = fd_lm_clamp01(src[b3 + 2]);

        /* Gamut-safe reconstruct at the MTF-modified luminance. */
        const float sc = fd_lm_bisect_chroma(S0[p], S1[p], S2[p], c.pearl_ceil);
        float vr, vg, vb;
        fd_lm_oklab_inv(S0[p], sc * S1[p], sc * S2[p], vr, vg, vb);

        /* Post-bisection safety clamp -> optional sRGB re-encode -> display-domain opacity blend. */
        vr = vr < 0.0f ? 0.0f : (vr > c.pearl_ceil ? c.pearl_ceil : vr);
        vg = vg < 0.0f ? 0.0f : (vg > c.pearl_ceil ? c.pearl_ceil : vg);
        vb = vb < 0.0f ? 0.0f : (vb > c.pearl_ceil ? c.pearl_ceil : vb);
        if (c.input_is_linear == 0) {
            vr = fd_lm_linear_to_srgb(vr);
            vg = fd_lm_linear_to_srgb(vg);
            vb = fd_lm_linear_to_srgb(vb);
        }
        dst[b3 + 0] = sr * inv_op + vr * c.opacity;
        dst[b3 + 1] = sg * inv_op + vg * c.opacity;
        dst[b3 + 2] = sb * inv_op + vb * c.opacity;
    }
}

/* ------------------------------------------------------------------ */
/* Host side: alloc-once mutex-guarded scratch pool (raw pointers only — no C++ dtors). */
/* ------------------------------------------------------------------ */

static float* g_lm_scratch = nullptr;
static size_t g_lm_scratch_bytes = 0;
static std::mutex g_lm_scratch_mu;
static bool g_lm_atexit_done = false;

/* Process-exit cleanup hook (registered via std::atexit under the scratch mutex). */
static void fd_lm_scratch_release(void) {
    if (g_lm_scratch != nullptr) { cudaFree(g_lm_scratch); g_lm_scratch = nullptr; g_lm_scratch_bytes = 0; }
}

/* Acquire >= min_bytes of pooled scratch. Caller MUST hold g_lm_scratch_mu until done. Growth is
 * geometric (x2) so repeated calls never thrash cudaMalloc/cudaFree; the implicit device sync of a
 * realloc happens ONLY here (never per apply call). On failure the old pool is kept and NULL returned. */
static float* fd_lm_acquire_scratch(size_t min_bytes) {
    if (!g_lm_atexit_done) { std::atexit(fd_lm_scratch_release); g_lm_atexit_done = true; }
    if (g_lm_scratch != nullptr && min_bytes <= g_lm_scratch_bytes) return g_lm_scratch;

    size_t want = min_bytes;
    if (g_lm_scratch_bytes != 0 && g_lm_scratch_bytes <= SIZE_MAX / 2u) {
        const size_t doubled = g_lm_scratch_bytes * 2u;
        if (doubled > want) want = doubled;
    }
    want = (want + 255u) & ~(size_t)255u;               /* 256B alignment for every plane split */

    float* nws = nullptr;
    cudaError_t e = cudaMalloc(&nws, want);
    if (e != cudaSuccess) return nullptr;               /* retire old pool only after success */
    if (g_lm_scratch != nullptr) cudaFree(g_lm_scratch);
    g_lm_scratch = nws;
    g_lm_scratch_bytes = want;
    return nws;
}

/* Wrap-safe partial-overlap probe between two byte ranges. Exact equality (full aliasing, e.g.
 * in-place dst == src) is NOT overlap; any strict partial overlap is. Saturation guards the uintptr
 * end computation against wrap on pathological addresses. */
static bool fd_lm_partial_overlap(const void* a, size_t ab, const void* b, size_t bb) {
    const uintptr_t alo = (uintptr_t)a, blo = (uintptr_t)b;
    uintptr_t ahi = alo + ab, bhi = blo + bb;
    if (ahi < alo) ahi = ~(uintptr_t)0;                 /* saturated end */
    if (bhi < blo) bhi = ~(uintptr_t)0;
    if (!(alo < bhi && blo < ahi)) return false;        /* disjoint */
    return !(alo == blo && ab == bb);                   /* exact aliasing allowed */
}

/* Field-by-field cfg validation: NaN/Inf rejected by the isfinite gates, every documented closed range
 * enforced, plus the three cross-field pins (pearl_ceil > pearl_knee, mtf_coarse_px > mtf_fine_px). */
static int fd_lm_validate_cfg(const FditLensMatchConfig* c) {
    struct Range { float v, lo, hi; };
    const Range ranges[] = {
        { c->deveil_strength,       0.0f,   1.5f  },
        { c->deveil_max_frac,       0.0f,   0.95f },
        { c->veiling_base_r,        0.0f,   0.25f },
        { c->veiling_base_g,        0.0f,   0.25f },
        { c->veiling_base_b,        0.0f,   0.25f },
        { c->vignette_lift,         -0.5f,  1.0f  },
        { c->vignette_warm,         -0.2f,  0.2f  },
        { c->tstop_ev,              -2.0f,  2.0f  },
        { c->coating_warmth,        -0.3f,  0.3f  },
        { c->coating_tint,          -0.3f,  0.3f  },
        { c->spectral_sep,          -0.2f,  0.2f  },
        { c->skin_hue_restore_deg,  -20.0f, 20.0f },
        { c->cobalt_hue_shift_deg,  -30.0f, 30.0f },
        { c->pearl_knee,            0.5f,   0.99f },
        { c->pearl_ceil,            0.5f,   1.0f  },
        { c->subtractive_chroma,    0.0f,   0.8f  },
        { c->subtractive_density,   0.0f,   0.8f  },
        { c->skin_protect,          0.0f,   1.0f  },
        { c->mtf_micro_contrast,    0.0f,   1.5f  },
        { c->mtf_fine_px,           1.0f,   12.0f },
        { c->mtf_coarse_px,         1.0f,   96.0f },
        { c->mtf_halo_tau,          0.005f, 0.5f  },
        { c->opacity,               0.0f,   1.0f  },
    };
    for (const Range& r : ranges) {
        if (!isfinite(r.v) || r.v < r.lo || r.v > r.hi) return -2;
    }
    if (c->input_is_linear != 0 && c->input_is_linear != 1) return -2;
    if (!(c->pearl_ceil > c->pearl_knee)) return -2;      /* pearl shoulder denominator guard */
    if (!(c->mtf_coarse_px > c->mtf_fine_px)) return -2; /* mid-band must be non-empty */
    return 0;
}

/* Capped grid helper: pointwise/box kernels distribute work across THREADS with grid-stride loops
 * absorbing the remainder; the cap keeps dim3.x far below the hardware limit while stride loops cover
 * arbitrarily large frames. */
static unsigned fd_lm_grid_threads(unsigned long long total_threads, unsigned tpb) {
    const unsigned long long need = (total_threads + tpb - 1ull) / tpb;
    return need > 262144ull ? 262144u : (unsigned)(need == 0ull ? 1ull : need);
}

/* Fill cfg with documented defaults; NULL-safe no-op. One of exactly two FDIT_API exports. */
FDIT_API void fdit_lens_match_default_config(FditLensMatchConfig* cfg) {
    if (cfg == nullptr) return;
    cfg->deveil_strength      = 0.64f;
    cfg->deveil_max_frac      = 0.58f;
    cfg->veiling_base_r       = 0.008f;
    cfg->veiling_base_g       = 0.009f;
    cfg->veiling_base_b       = 0.0115f;
    cfg->vignette_lift        = 0.12f;
    cfg->vignette_warm        = 0.030f;
    cfg->tstop_ev             = 0.12f;
    cfg->coating_warmth       = 0.050f;
    cfg->coating_tint         = 0.002f;
    cfg->spectral_sep         = 0.022f;
    cfg->skin_hue_restore_deg = 2.4f;
    cfg->cobalt_hue_shift_deg = -4.5f;
    cfg->pearl_knee           = 0.84f;
    cfg->pearl_ceil           = 0.985f;
    cfg->subtractive_chroma   = 0.14f;
    cfg->subtractive_density  = 0.14f;
    cfg->skin_protect         = 0.90f;
    cfg->mtf_micro_contrast   = 0.22f;
    cfg->mtf_fine_px          = 3.5f;
    cfg->mtf_coarse_px        = 24.0f;
    cfg->mtf_halo_tau         = 0.065f;
    cfg->opacity              = 1.0f;
    cfg->input_is_linear      = 0;
}

/* The second (and last) FDIT_API export — see the header contract for return codes and the full
 * pipeline description. All buffer pointers are CUDA DEVICE pointers: zero H2D/D2H staging on the
 * compute path. */
FDIT_API int fdit_lens_match_apply_rgb_f32(const float* d_src, float* d_dst,
                                           int width, int height,
                                           const FditLensMatchConfig* cfg,
                                           cudaStream_t stream) {

    /* ---- validation: NULL required args -> -1 ---- */
    if (d_src == nullptr || d_dst == nullptr || cfg == nullptr) return -1;

    /* ---- dims / overflow -> -2 ---- */
    if (width <= 0 || height <= 0) return -2;
    if ((uint64_t)width > (uint64_t)(1u << 24) || (uint64_t)height > (uint64_t)(1u << 24)) return -2;
    const uint64_t px = (uint64_t)width * (uint64_t)height;
    if (px > (uint64_t)(SIZE_MAX / 16u)) return -2;     /* room for [px*3] floats + scratch math */

    /* ---- cfg range validation -> -2 ---- */
    const int cfg_err = fd_lm_validate_cfg(cfg);
    if (cfg_err != 0) return cfg_err;

    /* ---- alignment -> -2 (checked before any deref/CUDA work) ---- */
    if (((uintptr_t)d_src & 3u) != 0u) return -2;
    if (((uintptr_t)d_dst & 3u) != 0u) return -2;

    /* ---- partial overlap between src and dst -> -2 (exact dst==src aliasing allowed) ---- */
    const size_t nb_rgb = (size_t)px * 3u * sizeof(float);   /* explicit sizeof(T) product */
    if (fd_lm_partial_overlap(d_src, nb_rgb, d_dst, nb_rgb)) return -2;

    /* ---- exact 0-ULP passthrough when opacity <= 0: raw bit copy, never touching the pipeline ---- */
    if (cfg->opacity <= 0.0f) {
        if (d_dst != d_src) {                              /* dst==src is a zero-cost no-op */
            cudaError_t e = cudaMemcpyAsync(d_dst, d_src, nb_rgb, cudaMemcpyDeviceToDevice, stream);
            if (e != cudaSuccess) return -3;
        }
        return 0;
    }

    /* ---- compute path: hold the scratch mutex across acquisition AND every launch ---- */
    std::lock_guard<std::mutex> lm_lock(g_lm_scratch_mu);

    const size_t plane_bytes = ((size_t)px * sizeof(float) + 255u) & ~(size_t)255u;
    float* ws = fd_lm_acquire_scratch((size_t)FD_LM_NPLANES * plane_bytes);   /* realloc sync only here */
    if (ws == nullptr) return -3;

    const size_t pf = plane_bytes / sizeof(float);        /* floats per plane slot */
    float* pS0 = ws;                                     /* stage-1 linear R -> stage-2/3 L plane   */
    float* pS1 = ws + pf;                                /* stage-1 linear G -> stage-2/3 A plane   */
    float* pS2 = ws + 2u * pf;                           /* stage-1 linear B -> stage-2/3 B plane   */
    float* pH  = ws + 3u * pf;                           /* horizontal box temp                     */
    float* pLf = ws + 4u * pf;                           /* L_fine  (r_fine separable box)           */
    float* pLc = ws + 5u * pf;                           /* L_coarse (r_coarse separable box)        */

    const unsigned gthreads = fd_lm_grid_threads(px, FD_LM_BLOCK);

    /* Resolution-aware blur radii: s_res = min(W,H)/4160 NOT clamped to 1.1 per contract. r_fine is
     * floored at 2 so the fine scale never dips below the UHF pore band — 1-2px pores stay inside the
     * box and are NEVER amplified by the mid-MTF term (mirrored exactly by the CPU golden). */
    const float mn = (float)(width < height ? width : height);
    const float s_res = mn / 4160.0f;
    int r_fine = (int)roundf(cfg->mtf_fine_px * s_res);   if (r_fine < 2) r_fine = 2;
    int r_coarse = (int)roundf(cfg->mtf_coarse_px * s_res); if (r_coarse < 2) r_coarse = 2;
    const float inv_nf = 1.0f / (float)(2 * r_fine + 1);
    const float inv_nc = 1.0f / (float)(2 * r_coarse + 1);

    /* a) Stage 1: de-veil + vignette lift + T-stop exposure -> linear RGB planes */
    fd_lm_k_stage1<<<gthreads, FD_LM_BLOCK, 0, stream>>>(d_src, pS0, pS1, pS2, width, height, *cfg);
    if (cudaGetLastError() != cudaSuccess) return -3;

    /* b) Stage 2: spectral coating + pearl shoulder + OKLCh hue alignment (in-place) */
    fd_lm_k_stage2<<<gthreads, FD_LM_BLOCK, 0, stream>>>(pS0, pS1, pS2, width, height, *cfg);
    if (cudaGetLastError() != cudaSuccess) return -3;

    /* c) Stage 3: skin-protected subtractive density + gamut bisection (in-place) */
    fd_lm_k_stage3<<<gthreads, FD_LM_BLOCK, 0, stream>>>(pS0, pS1, pS2, width, height, *cfg);
    if (cudaGetLastError() != cudaSuccess) return -3;

    /* d) Stage 4 blurs: separable replicate-padded box at r_fine and r_coarse on the L3 plane */
    fd_lm_k_box<<<gthreads, FD_LM_BLOCK, 0, stream>>>(pS0, pH, width, height, r_fine, 0, inv_nf);
    if (cudaGetLastError() != cudaSuccess) return -3;
    fd_lm_k_box<<<gthreads, FD_LM_BLOCK, 0, stream>>>(pH, pLf, width, height, r_fine, 1, inv_nf);
    if (cudaGetLastError() != cudaSuccess) return -3;
    fd_lm_k_box<<<gthreads, FD_LM_BLOCK, 0, stream>>>(pS0, pH, width, height, r_coarse, 0, inv_nc);
    if (cudaGetLastError() != cudaSuccess) return -3;
    fd_lm_k_box<<<gthreads, FD_LM_BLOCK, 0, stream>>>(pH, pLc, width, height, r_coarse, 1, inv_nc);
    if (cudaGetLastError() != cudaSuccess) return -3;

    /* e) Mid-MTF composition: M band + halo roll-off folded into the L plane (in-place over L3) */
    fd_lm_k_mtf<<<gthreads, FD_LM_BLOCK, 0, stream>>>(pS0, pLf, pLc, width, height, *cfg);
    if (cudaGetLastError() != cudaSuccess) return -3;

    /* f) Final reconstruct: gamut-safe inverse + encode + display-domain opacity blend */
    fd_lm_k_final<<<gthreads, FD_LM_BLOCK, 0, stream>>>(pS0, pS1, pS2, d_src, d_dst, width, height, *cfg);
    if (cudaGetLastError() != cudaSuccess) return -3;

    return 0;                                            /* pool lives until process exit (atexit hook) */
}
