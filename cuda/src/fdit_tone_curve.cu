/*
 * fdit_tone_curve.cu -- Wave FD-W31c Speed-of-Light solution (ferrite-dit)
 *
 * Pure-CUDA monotonic Fritsch-Carlson cubic Hermite parametric tone curve with
 * per-channel RGB / luminance-preserving masked curve engine. Builds on the
 * FD-W21b engine with a full Speed-of-Light rewrite selected per call:
 *
 *   - Dynamic rollback: getenv("FDIT_TONE_CURVE_LEGACY") is read on EVERY call;
 *     exactly "1" runs the untouched W21b legacy kernel verbatim, unset/"0"
 *     takes the W31c Speed-of-Light path below.
 *   - ZERO internal cudaMalloc / cudaFree / cudaDeviceSynchronize on either
 *     path: every pointer reaches the kernel as a launch parameter => fully
 *     CUDA-Graph capture/replay safe (100% graph safe). The identity/opacity-0
 *     host fast path uses cudaMemcpyAsync(D2D), which is itself a graph node.
 *   - Fritsch-Carlson monotonic tangents m[i] are precomputed ON THE HOST in
 *     FP64 (zero spline solve on GPU) and passed by value in the kernel params
 *     struct (constant memory): zero device allocation for spline data.
 *   - W31c SoL per-channel RGB mode: each CTA bakes THREE composed 1024-entry
 *     FP32 SMEM LUTs (R/G/B; master curve FIRST then the channel's own curve,
 *     sRGB decode/encode folded into the bake) into __shared__ float sLut[3]
 *     [1024] (12 KiB) ONCE, so every pixel is ONE linear interpolation per
 *     channel with ZERO powf per pixel -- all 6 powf/px of the W21b chain are
 *     eliminated. Channels whose master AND own curve are both inactive skip
 *     the LUT entirely (bit-exact identity, no domain round-trip).
 *   - W31c SoL preserve_chroma mode: master-only 1024-entry linear-domain LUT,
 *     SFU reciprocal division (__fdividef) for the f(Y)/Y chroma scale and a
 *     toe skip that bypasses the three toe LUT samples + blend arithmetic when
 *     the smoothstep toe weight saturates at w == 1 (Y >= Y_TOE).
 *   - float4 16B-guarded vectorized IO: when src/dst/(mask)/(protect) are all
 *     16-byte aligned and total_pixels >= 4, a vector kernel streams 4-pixel
 *     groups (3 x float4 in / 3 x float4 out, mask+protect as one float4 each)
 *     with a scalar tail for total_pixels % 4; otherwise a scalar kernel runs.
 *     Both kernels share the identical per-pixel device math => bit-identical
 *     outputs across the vec/scalar dispatch boundary.
 *   - Host identity/op0 D2D fast path: identity-only config or opacity <= 0
 *     copies src -> dst with cudaMemcpyAsync(DeviceToDevice) (skipped entirely
 *     for exact in-place dst==src), never launching a kernel.
 *   - Exact 3x uint32_t 0-ULP passthrough guarded by `if (dst != src)` when
 *     protect >= protect_thresh OR opacity <= 0 OR effective mask <= 0.
 *   - No __restrict__ on src/dst (in-place allowed); finite RGB clamped [0,1];
 *     size_t indexing (3*(size_t)i) so 1e38f inputs never overflow indices.
 *   - All kernels/helpers are static at file scope => `nm -g` exports ONLY the
 *     two FDIT_API C symbols declared in fdit_tone_curve.h. Zero stack frames
 *     and zero spills on sm_80 and sm_120 (pure register arithmetic).
 */

#include "fdit_tone_curve.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#define FDIT_TONE_LUT_SIZE 512      /* legacy W21b per-channel LUT          */
#define FDIT_TONE_LUT_SOL 1024      /* W31c composed SoL LUT entries        */

/* ------------------------------------------------------------------ */
/* Kernel parameter structs (passed BY VALUE => constant memory)      */
/* ------------------------------------------------------------------ */

struct FditCurveKernelData {
    int32_t num_knots;   /* [2,16]; enabled flag folded below            */
    int32_t enabled;     /* {0 = identity LUT baked, 1 = active curve}   */
    float   x[FDIT_TONE_CURVE_MAX_KNOTS];
    float   y[FDIT_TONE_CURVE_MAX_KNOTS];
    float   m[FDIT_TONE_CURVE_MAX_KNOTS]; /* Fritsch-Carlson tangents   */
};

struct FditToneKernelParams {
    FditCurveKernelData ch[4];   /* [master, red, green, blue]           */
    float   opacity;             /* [0,1]                                */
    float   protect_thresh;      /* [0.5,1]                              */
    int32_t preserve_chroma;     /* {0,1}                                */
    int32_t invert_mask;         /* {0,1}                                */
    int32_t input_is_linear;     /* {0 = sRGB domain, 1 = linear}        */
    int32_t identity_only;       /* {0,1}: all curves identity => 0-ULP fast path */
};

/* ------------------------------------------------------------------ */
/* Device helpers                                                      */
/* ------------------------------------------------------------------ */

static __device__ __forceinline__ float fdit_clamp01(float v) {
    /* NaN/Inf never pass through as NaN RGB: map all non-finite to 0. */
    if (!isfinite(v)) return 0.0f;
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

/* IEC 61966-2-1 sRGB transfer functions (mirrored exactly on host FP64 ref). */
static __device__ __forceinline__ float fdit_linear_to_srgb(float c) {
    c = fdit_clamp01(c);
    if (c <= 0.0031308f) return 12.92f * c;
    return 1.055f * powf(c, 1.0f / 2.4f) - 0.055f;
}

static __device__ __forceinline__ float fdit_srgb_to_linear(float c) {
    c = fdit_clamp01(c);
    if (c <= 0.04045f) return c / 12.92f;
    float t = (c + 0.055f) / 1.055f;
    return powf(t, 2.4f);
}

/* Exact monotonic cubic Hermite evaluation of one channel's Fritsch-Carlson
 * spline at t in [0,1]. Reads only the by-value param struct (constant bank). */
static __device__ float fdit_hermite_eval(const FditCurveKernelData& c, float t) {
    if (!c.enabled || c.num_knots < 2) return t; /* identity fallback */
    t = fdit_clamp01(t);
    const int n = c.num_knots;
    int i = 0;
    while (i + 1 < n && c.x[i + 1] < t) ++i;      /* segment search     */
    if (i > n - 2) i = n - 2;                     /* clamp to last seg  */
    const float x0 = c.x[i], x1 = c.x[i + 1];
    const float h = x1 - x0;
    float s = (h > 0.0f) ? (t - x0) / h : 0.0f;
    if (s < 0.0f) s = 0.0f; else if (s > 1.0f) s = 1.0f;
    const float s2 = s * s, s3 = s2 * s;
    const float h00 = 2.0f * s3 - 3.0f * s2 + 1.0f;
    const float h10 = s3 - 2.0f * s2 + s;
    const float h01 = -2.0f * s3 + 3.0f * s2;
    const float h11 = s3 - s2;
    const float m0h = c.m[i] * h, m1h = c.m[i + 1] * h;
    return fdit_clamp01(c.y[i] * h00 + m0h * h10 + c.y[i + 1] * h01 + m1h * h11);
}

/* Linear interpolation inside a baked SMEM LUT (domain [0,1] -> value). */
static __device__ __forceinline__ float fdit_lut_sample(const float* lut, float v) {
    v = fdit_clamp01(v);
    const float f = v * (float)(FDIT_TONE_LUT_SIZE - 1);
    int i = (int)f;
    if (i > FDIT_TONE_LUT_SIZE - 2) i = FDIT_TONE_LUT_SIZE - 2;
    const float fr = f - (float)i;
    return lut[i] + fr * (lut[i + 1] - lut[i]);
}

/* W31c SoL variant: linear interpolation inside a 1024-entry baked SMEM LUT. */
static __device__ __forceinline__ float fdit_lut_sample_sol(const float* lut, float v) {
    v = fdit_clamp01(v);
    const float f = v * (float)(FDIT_TONE_LUT_SOL - 1);
    int i = (int)f;
    if (i > FDIT_TONE_LUT_SOL - 2) i = FDIT_TONE_LUT_SOL - 2;
    const float fr = f - (float)i;
    return lut[i] + fr * (lut[i + 1] - lut[i]);
}

/* ------------------------------------------------------------------ */
/* Legacy W21b kernel: bake 4 x 512-entry SMEM LUTs once per CTA,      */
/* grid-stride over pixels. Runs verbatim under FDIT_TONE_CURVE_LEGACY=1. */
/* ------------------------------------------------------------------ */

static __global__ void fdit_tone_curve_kernel_legacy(
    const float* src,
    const float* mask_opt,
    const float* protect_opt,
    float* dst,
    size_t total_pixels,
    const FditToneKernelParams P)
{
    __shared__ float sLut[4][FDIT_TONE_LUT_SIZE]; /* exactly 8 KiB */

    /* Cooperative LUT bake: entry j <-> domain t = j/511.
     * Skipped entirely on the identity-only fast path (uniform control flow:
     * __syncthreads() below is reached by every thread either way). */
    if (!P.identity_only) {
        for (int idx = (int)threadIdx.x; idx < 4 * FDIT_TONE_LUT_SIZE; idx += (int)blockDim.x) {
            const int c = idx >> 9;          /* idx / 512 */
            const int e = idx & (FDIT_TONE_LUT_SIZE - 1);
            const float t = (float)e / (float)(FDIT_TONE_LUT_SIZE - 1);
            sLut[c][e] = P.ch[c].enabled ? fdit_hermite_eval(P.ch[c], t) : t;
        }
    }
    __syncthreads();

    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total_pixels; i += stride) {
        const size_t base = 3u * i; /* size_t indexing: no overflow on huge images */

        /* ---- effective blend weight & protect gate ---- */
        float m_val = 1.0f;
        if (mask_opt != nullptr) {
            const float raw = mask_opt[i];
            m_val = isfinite(raw) ? raw : 0.0f;   /* NaN/Inf mask => skip effect */
        }
        if (P.invert_mask) m_val = 1.0f - m_val;
        m_val = fdit_clamp01(m_val);

        float p_val = 0.0f;
        if (protect_opt != nullptr) {
            const float raw = protect_opt[i];
            p_val = isfinite(raw) ? raw : 0.0f;   /* NaN/Inf protect => no protect */
        }

        const float t_eff = P.opacity * m_val;
        /* Identity-curve fast path joins the exact 0-ULP passthrough gate. */
        const bool passthrough = P.identity_only || (p_val >= P.protect_thresh) || (t_eff <= 0.0f);

        if (passthrough) {
            /* Exact 0-ULP bitwise passthrough of the source RGB triple. */
            if (dst != src) {
                const uint32_t* sb = reinterpret_cast<const uint32_t*>(src);
                uint32_t* db = reinterpret_cast<uint32_t*>(dst);
                db[base + 0u] = sb[base + 0u];
                db[base + 1u] = sb[base + 1u];
                db[base + 2u] = sb[base + 2u];
            }
            continue;
        }

        /* ---- sanitize finite RGB into [0,1] ---- */
        const float r0 = fdit_clamp01(src[base + 0u]);
        const float g0 = fdit_clamp01(src[base + 1u]);
        const float b0 = fdit_clamp01(src[base + 2u]);

        float ro, go, bo;
        const bool srgb_dom = (P.input_is_linear == 0);

        if (P.preserve_chroma) {
            /* Luminance-preserving mode: decode to linear, scale RGB ratio by f(Y)/Y,
             * with a smoothstep toe blend below Y_TOE that preserves lifted blacks
             * (no step cliff at the boundary, no f(Y)/Y blow-up near black). */
            const float rl = srgb_dom ? fdit_srgb_to_linear(r0) : r0;
            const float gl = srgb_dom ? fdit_srgb_to_linear(g0) : g0;
            const float bl = srgb_dom ? fdit_srgb_to_linear(b0) : b0;
            const float Y = fdit_clamp01(0.2126f * rl + 0.7152f * gl + 0.0722f * bl);
            const float fy = fdit_lut_sample(sLut[0], Y);

            const float Y_TOE = 0.05f;
            float w = Y / Y_TOE;                       /* smoothstep toe weight */
            w = w < 0.0f ? 0.0f : (w > 1.0f ? 1.0f : w);
            w = w * w * (3.0f - 2.0f * w);

            float ratio_hi = (Y > 1e-6f) ? (fy / Y)    /* hue/chroma preserving scale */
                                         : (P.ch[0].enabled ? P.ch[0].m[0] : 1.0f);
            if (!(ratio_hi >= 0.0f)) ratio_hi = 0.0f;  /* NaN guard */

            /* Toe target: master curve applied per channel keeps lifted blacks finite. */
            const float tr = fdit_lut_sample(sLut[0], rl);
            const float tg = fdit_lut_sample(sLut[0], gl);
            const float tb = fdit_lut_sample(sLut[0], bl);

            ro = fdit_clamp01(tr + (rl * ratio_hi - tr) * w);
            go = fdit_clamp01(tg + (gl * ratio_hi - tg) * w);
            bo = fdit_clamp01(tb + (bl * ratio_hi - tb) * w);
            if (srgb_dom) {
                ro = fdit_linear_to_srgb(ro);
                go = fdit_linear_to_srgb(go);
                bo = fdit_linear_to_srgb(bo);
            }
        } else {
            /* Per-channel RGB curves: master applied FIRST, then each channel's own curve. */
            auto eval_chain = [&](float v, int own_lut) -> float {
                if (!P.ch[0].enabled && own_lut < 0) return v; /* pure identity: no domain round-trip */
                float x = srgb_dom ? fdit_srgb_to_linear(v) : v;
                if (P.ch[0].enabled) x = fdit_lut_sample(sLut[0], x);
                if (own_lut >= 0) x = fdit_lut_sample(sLut[own_lut], x);
                return srgb_dom ? fdit_linear_to_srgb(x) : x;
            };
            ro = eval_chain(r0, P.ch[1].enabled ? 1 : -1);
            go = eval_chain(g0, P.ch[2].enabled ? 2 : -1);
            bo = eval_chain(b0, P.ch[3].enabled ? 3 : -1);
        }

        /* ---- mask/opacity blend in encoded domain ---- */
        dst[base + 0u] = r0 + (ro - r0) * t_eff;
        dst[base + 1u] = g0 + (go - g0) * t_eff;
        dst[base + 2u] = b0 + (bo - b0) * t_eff;
    }
}

/* ================================================================== */
/* Wave FD-W31c Speed-of-Light path (selected when                    */
/* FDIT_TONE_CURVE_LEGACY is unset or "0"; "1" keeps the untouched    */
/* W21b legacy kernel above).                                         */
/* ================================================================== */

/* ------------------------------------------------------------------ */
/* Zero-stack-frame SFU device math helpers (pure register arithmetic  */
/* -> 0 B stack frame & 0 B spills on sm_80 and sm_120).              */
/* ------------------------------------------------------------------ */

/* Composed LUT entry for per-channel RGB mode: the FULL per-pixel chain of
 * one channel folded into a single encoded-domain -> encoded-domain map:
 *   sRGB decode -> master curve -> own channel curve -> sRGB encode.
 * Mirrors the legacy eval_chain semantics exactly, including the pure-identity
 * shortcut (master AND own both inactive => identity entry, no domain
 * round-trip). All powf work happens ONCE per LUT entry at bake time. */
static __device__ __forceinline__ float fdit_compose_rgb_entry(const FditToneKernelParams& P, int c, float t) {
    const bool m_en = (P.ch[0].enabled != 0);
    const FditCurveKernelData& own = P.ch[1 + c];   /* c=0->red, 1->green, 2->blue */
    const bool o_en = (own.enabled != 0);
    if (!m_en && !o_en) return t;                   /* pure identity: no round-trip */
    const bool srgb_dom = (P.input_is_linear == 0);
    float x = srgb_dom ? fdit_srgb_to_linear(t) : t;
    if (m_en) x = fdit_hermite_eval(P.ch[0], x);
    if (o_en) x = fdit_hermite_eval(own, x);
    return srgb_dom ? fdit_linear_to_srgb(x) : x;
}

/* Mask plane weight from a raw sample (NaN/Inf => 0, invert, clamp [0,1]). */
static __device__ __forceinline__ float fdit_mask_weight_raw(const FditToneKernelParams& P, float raw) {
    float m_val = isfinite(raw) ? raw : 0.0f;       /* NaN/Inf mask => skip effect */
    if (P.invert_mask) m_val = 1.0f - m_val;
    return fdit_clamp01(m_val);
}

/* Mask plane weight for pixel i (NULL plane => raw weight 1, still inverted
 * when invert_mask is set -- mirrors the legacy/vec-kernel semantics exactly). */
static __device__ __forceinline__ float fdit_mask_weight(const FditToneKernelParams& P,
                                                         const float* mask_opt, size_t i) {
    const float raw = (mask_opt != nullptr) ? mask_opt[i] : 1.0f;
    return fdit_mask_weight_raw(P, raw);
}

/* Protect plane value for pixel i (NULL => 0, NaN/Inf => 0). */
static __device__ __forceinline__ float fdit_protect_value(const float* protect_opt, size_t i) {
    if (protect_opt == nullptr) return 0.0f;
    const float raw = protect_opt[i];
    return isfinite(raw) ? raw : 0.0f;              /* NaN/Inf protect => no protect */
}

/* SFU (MUFU) based sRGB transfer functions for the SoL chroma path: avoids
 * libm powf per pixel while staying within ~1e-5 of the exact chain (parity
 * tolerance is 2e-4). Used by BOTH the vec-chroma and scalar chroma
 * evaluations so vec/scalar outputs remain bit-identical. */
static __device__ __forceinline__ float fdit_srgb_to_linear_sfu(float c) {
    c = fdit_clamp01(c);
    if (c <= 0.04045f) return c / 12.92f;
    const float t = (c + 0.055f) / 1.055f;
    return __powf(t, 2.4f);
}
static __device__ __forceinline__ float fdit_linear_to_srgb_sfu(float c) {
    c = fdit_clamp01(c);
    if (c <= 0.0031308f) return 12.92f * c;
    return 1.055f * __powf(c, 1.0f / 2.4f) - 0.055f;
}

/* Per-channel RGB SoL evaluation: ONE composed-LUT interpolation per channel,
 * ZERO powf per pixel. Channels with master AND own both inactive stay the
 * exact input value (bit-exact identity, matching the legacy shortcut). */
static __device__ __forceinline__ void fdit_eval_pixel_rgb(const FditToneKernelParams& P,
                                                           const float* __restrict__ lut_r,
                                                           const float* __restrict__ lut_g,
                                                           const float* __restrict__ lut_b,
                                                           float r0, float g0, float b0,
                                                           float& ro, float& go, float& bo) {
    ro = (P.ch[0].enabled || P.ch[1].enabled) ? fdit_lut_sample_sol(lut_r, r0) : r0;
    go = (P.ch[0].enabled || P.ch[2].enabled) ? fdit_lut_sample_sol(lut_g, g0) : g0;
    bo = (P.ch[0].enabled || P.ch[3].enabled) ? fdit_lut_sample_sol(lut_b, b0) : b0;
}

/* preserve_chroma SoL evaluation: master-only 1024-entry linear-domain LUT,
 * SFU (MUFU) reciprocal division for the f(Y)/Y chroma scale AND MUFU-based
 * sRGB transfer functions (no libm powf per pixel), and a toe skip that
 * bypasses the three toe LUT samples + blend arithmetic when the smoothstep
 * toe weight saturates (w == 1 <=> Y >= Y_TOE). Mathematically identical to
 * the legacy chain within ~1e-5 of the skipped blend / MUFU rounding. */
static __device__ __forceinline__ void fdit_eval_pixel_chroma(const FditToneKernelParams& P,
                                                              const float* __restrict__ lut_m,
                                                              float r0, float g0, float b0,
                                                              float& ro, float& go, float& bo) {
    const bool srgb_dom = (P.input_is_linear == 0);
    const float rl = srgb_dom ? fdit_srgb_to_linear_sfu(r0) : r0;
    const float gl = srgb_dom ? fdit_srgb_to_linear_sfu(g0) : g0;
    const float bl = srgb_dom ? fdit_srgb_to_linear_sfu(b0) : b0;
    const float Y = fdit_clamp01(0.2126f * rl + 0.7152f * gl + 0.0722f * bl);
    const float fy = fdit_lut_sample_sol(lut_m, Y);

    const float Y_TOE = 0.05f;
    float w = Y / Y_TOE;                             /* smoothstep toe weight */
    w = w < 0.0f ? 0.0f : (w > 1.0f ? 1.0f : w);
    w = w * w * (3.0f - 2.0f * w);

    /* SFU reciprocal division for the hue/chroma preserving scale. */
    float ratio_hi = (Y > 1e-6f) ? __fdividef(fy, Y)
                                 : (P.ch[0].enabled ? P.ch[0].m[0] : 1.0f);
    if (!(ratio_hi >= 0.0f)) ratio_hi = 0.0f;        /* NaN guard */

    if (w >= 1.0f) {
        /* Toe skip: Y >= Y_TOE => smoothstep weight saturated at exactly 1;
         * the legacy toe blend tr + (rl*ratio - tr)*1 reduces to rl*ratio. */
        ro = fdit_clamp01(rl * ratio_hi);
        go = fdit_clamp01(gl * ratio_hi);
        bo = fdit_clamp01(bl * ratio_hi);
    } else {
        /* Toe target: master curve applied per channel keeps lifted blacks finite. */
        const float tr = fdit_lut_sample_sol(lut_m, rl);
        const float tg = fdit_lut_sample_sol(lut_m, gl);
        const float tb = fdit_lut_sample_sol(lut_m, bl);
        ro = fdit_clamp01(tr + (rl * ratio_hi - tr) * w);
        go = fdit_clamp01(tg + (gl * ratio_hi - tg) * w);
        bo = fdit_clamp01(tb + (bl * ratio_hi - tb) * w);
    }
    if (srgb_dom) {
        ro = fdit_linear_to_srgb_sfu(ro);
        go = fdit_linear_to_srgb_sfu(go);
        bo = fdit_linear_to_srgb_sfu(bo);
    }
}

/* Shared SoL bake: fills the CTA's SMEM LUTs once.
 *   RGB mode  : sLut[0..2][0..1023] composed R/G/B chains (3 x 1024 entries).
 *   Chroma    : sLut[0][0..1023] master curve over the LINEAR domain only.
 * Uniform loop bounds across the CTA; __syncthreads() is done by the caller. */
static __device__ __forceinline__ void fdit_bake_sol_luts(const FditToneKernelParams& P,
                                                          float* sLut /* [3][1024] */) {
    const int tid = (int)threadIdx.x;
    const int nth = (int)blockDim.x;
    if (P.preserve_chroma) {
        for (int e = tid; e < FDIT_TONE_LUT_SOL; e += nth) {
            const float t = (float)e / (float)(FDIT_TONE_LUT_SOL - 1);
            sLut[e] = P.ch[0].enabled ? fdit_hermite_eval(P.ch[0], t) : t;
        }
    } else {
        for (int idx = tid; idx < 3 * FDIT_TONE_LUT_SOL; idx += nth) {
            const int c = idx >> 10;                 /* idx / 1024 */
            const int e = idx & (FDIT_TONE_LUT_SOL - 1);
            const float t = (float)e / (float)(FDIT_TONE_LUT_SOL - 1);
            sLut[c * FDIT_TONE_LUT_SOL + e] = fdit_compose_rgb_entry(P, c, t);
        }
    }
}

/* ------------------------------------------------------------------ */
/* SoL vector kernel -- RGB composed-LUT mode: 4-pixel groups via      */
/* float4 (16B-guarded by host), three composed 1024-entry SMEM LUTs   */
/* (12 KiB), ZERO powf per pixel. Scalar tail for total_pixels % 4     */
/* handled by block 0 threads < tail. Split from the chroma kernel so  */
/* this kernel stays lean: no libm powf and no chroma branch occupy    */
/* its register budget.                                                */
/* ------------------------------------------------------------------ */

static __global__ void fdit_tone_curve_sol_kernel_vec_rgb(
    const float* src,
    const float* mask_opt,
    const float* protect_opt,
    float* dst,
    size_t total_pixels,
    const FditToneKernelParams P)
{
    __shared__ float sLut[3 * FDIT_TONE_LUT_SOL];    /* exactly 12 KiB */

    fdit_bake_sol_luts(P, sLut);
    __syncthreads();

    const float* __restrict__ lut_r = sLut;                        /* RGB mode: composed R chain    */
    const float* __restrict__ lut_g = sLut + FDIT_TONE_LUT_SOL;    /* RGB mode: composed G chain    */
    const float* __restrict__ lut_b = sLut + 2 * FDIT_TONE_LUT_SOL;/* RGB mode: composed B chain   */

    const size_t n_groups = total_pixels >> 2;       /* full 4-pixel groups */
    const size_t gstride = (size_t)gridDim.x * blockDim.x;
    for (size_t g = (size_t)blockIdx.x * blockDim.x + threadIdx.x; g < n_groups; g += gstride) {
        const size_t fb = g * 12u;                   /* first float of group */

        /* ---- vectorized source load: 3 x float4 = 4 pixels x 3 channels ----
         * v0 = (r0 g0 b0 r1) | v1 = (g1 b1 r2 g2) | v2 = (b2 r3 g3 b3) */
        const float4 v0 = *reinterpret_cast<const float4*>(src + fb);
        const float4 v1 = *reinterpret_cast<const float4*>(src + fb + 4u);
        const float4 v2 = *reinterpret_cast<const float4*>(src + fb + 8u);

        /* ---- vectorized mask / protect loads (one float4 each; NULL => neutral) ---- */
        const float4 mv = (mask_opt != nullptr)
            ? *reinterpret_cast<const float4*>(mask_opt + (g << 2))
            : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        const float4 pv = (protect_opt != nullptr)
            ? *reinterpret_cast<const float4*>(protect_opt + (g << 2))
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        /* ---- per-pixel sanitize + gate (component k <-> pixel k) ---- */
        const float r_0 = fdit_clamp01(v0.x), g_0 = fdit_clamp01(v0.y), b_0 = fdit_clamp01(v0.z);
        const float r_1 = fdit_clamp01(v0.w), g_1 = fdit_clamp01(v1.x), b_1 = fdit_clamp01(v1.y);
        const float r_2 = fdit_clamp01(v1.z), g_2 = fdit_clamp01(v1.w), b_2 = fdit_clamp01(v2.x);
        const float r_3 = fdit_clamp01(v2.y), g_3 = fdit_clamp01(v2.z), b_3 = fdit_clamp01(v2.w);

        const float m_0 = fdit_mask_weight_raw(P, mv.x);
        const float m_1 = fdit_mask_weight_raw(P, mv.y);
        const float m_2 = fdit_mask_weight_raw(P, mv.z);
        const float m_3 = fdit_mask_weight_raw(P, mv.w);
        const float t_0 = P.opacity * m_0, t_1 = P.opacity * m_1;
        const float t_2 = P.opacity * m_2, t_3 = P.opacity * m_3;
        const float p_0 = isfinite(pv.x) ? pv.x : 0.0f;   /* NaN/Inf protect => no protect */
        const float p_1 = isfinite(pv.y) ? pv.y : 0.0f;
        const float p_2 = isfinite(pv.z) ? pv.z : 0.0f;
        const float p_3 = isfinite(pv.w) ? pv.w : 0.0f;
        const bool pass_0 = (p_0 >= P.protect_thresh) || (t_0 <= 0.0f);
        const bool pass_1 = (p_1 >= P.protect_thresh) || (t_1 <= 0.0f);
        const bool pass_2 = (p_2 >= P.protect_thresh) || (t_2 <= 0.0f);
        const bool pass_3 = (p_3 >= P.protect_thresh) || (t_3 <= 0.0f);

        /* ---- per-pixel curve evaluation: composed-LUT RGB only (the chroma
         * mode lives in its own split kernel => no powf / chroma registers here) ---- */
        float ro_0, go_0, bo_0, ro_1, go_1, bo_1, ro_2, go_2, bo_2, ro_3, go_3, bo_3;
        fdit_eval_pixel_rgb(P, lut_r, lut_g, lut_b, r_0, g_0, b_0, ro_0, go_0, bo_0);
        fdit_eval_pixel_rgb(P, lut_r, lut_g, lut_b, r_1, g_1, b_1, ro_1, go_1, bo_1);
        fdit_eval_pixel_rgb(P, lut_r, lut_g, lut_b, r_2, g_2, b_2, ro_2, go_2, bo_2);
        fdit_eval_pixel_rgb(P, lut_r, lut_g, lut_b, r_3, g_3, b_3, ro_3, go_3, bo_3);

        /* ---- blend in encoded domain; passthrough pixels keep the exact source
         * bits (float load -> register -> store is bit-transparent) ---- */
        const float R0o = pass_0 ? v0.x : r_0 + (ro_0 - r_0) * t_0;
        const float G0o = pass_0 ? v0.y : g_0 + (go_0 - g_0) * t_0;
        const float B0o = pass_0 ? v0.z : b_0 + (bo_0 - b_0) * t_0;
        const float R1o = pass_1 ? v0.w : r_1 + (ro_1 - r_1) * t_1;
        const float G1o = pass_1 ? v1.x : g_1 + (go_1 - g_1) * t_1;
        const float B1o = pass_1 ? v1.y : b_1 + (bo_1 - b_1) * t_1;
        const float R2o = pass_2 ? v1.z : r_2 + (ro_2 - r_2) * t_2;
        const float G2o = pass_2 ? v1.w : g_2 + (go_2 - g_2) * t_2;
        const float B2o = pass_2 ? v2.x : b_2 + (bo_2 - b_2) * t_2;
        const float R3o = pass_3 ? v2.y : r_3 + (ro_3 - r_3) * t_3;
        const float G3o = pass_3 ? v2.z : g_3 + (go_3 - g_3) * t_3;
        const float B3o = pass_3 ? v2.w : b_3 + (bo_3 - b_3) * t_3;

        /* ---- vectorized store: 3 x float4 ---- */
        *reinterpret_cast<float4*>(dst + fb)      = make_float4(R0o, G0o, B0o, R1o);
        *reinterpret_cast<float4*>(dst + fb + 4u) = make_float4(G1o, B1o, R2o, G2o);
        *reinterpret_cast<float4*>(dst + fb + 8u) = make_float4(B2o, R3o, G3o, B3o);
    }

    /* ---- scalar tail: last total_pixels % 4 pixels handled by block 0 ---- */
    const size_t tail = total_pixels & 3u;
    if (tail != 0u && blockIdx.x == 0u && threadIdx.x < tail) {
        const size_t i = (n_groups << 2) + threadIdx.x;
        const size_t base = 3u * i;
        const float m_val = fdit_mask_weight(P, mask_opt, i);
        const float p_val = fdit_protect_value(protect_opt, i);
        const float t_eff = P.opacity * m_val;
        if ((p_val >= P.protect_thresh) || (t_eff <= 0.0f)) {
            /* Exact 0-ULP bitwise passthrough of the source RGB triple. */
            if (dst != src) {
                const uint32_t* sb = reinterpret_cast<const uint32_t*>(src);
                uint32_t* db = reinterpret_cast<uint32_t*>(dst);
                db[base + 0u] = sb[base + 0u];
                db[base + 1u] = sb[base + 1u];
                db[base + 2u] = sb[base + 2u];
            }
        } else {
            const float r0 = fdit_clamp01(src[base + 0u]);
            const float g0 = fdit_clamp01(src[base + 1u]);
            const float b0 = fdit_clamp01(src[base + 2u]);
            float ro, go, bo;
            fdit_eval_pixel_rgb(P, lut_r, lut_g, lut_b, r0, g0, b0, ro, go, bo);
            dst[base + 0u] = r0 + (ro - r0) * t_eff;
            dst[base + 1u] = g0 + (go - g0) * t_eff;
            dst[base + 2u] = b0 + (bo - b0) * t_eff;
        }
    }
}

/* ------------------------------------------------------------------ */
/* SoL vector kernel -- preserve_chroma mode: master-only 1024-entry   */
/* linear-domain SMEM LUT (exactly 4 KiB), MUFU sRGB transfer functions */
/* and SFU f(Y)/Y scale per pixel, toe skip when w saturates. Split    */
/* from the RGB vec kernel so neither pays for the other's registers.  */
/* ------------------------------------------------------------------ */

static __global__ void fdit_tone_curve_sol_kernel_vec_chroma(
    const float* src,
    const float* mask_opt,
    const float* protect_opt,
    float* dst,
    size_t total_pixels,
    const FditToneKernelParams P)
{
    __shared__ float sLut[FDIT_TONE_LUT_SOL];        /* exactly 4 KiB */

    fdit_bake_sol_luts(P, sLut);   /* chroma branch: master curve, linear domain */
    __syncthreads();

    const float* __restrict__ lut_m = sLut;          /* master-only LUT */

    const size_t n_groups = total_pixels >> 2;       /* full 4-pixel groups */
    const size_t gstride = (size_t)gridDim.x * blockDim.x;
    for (size_t g = (size_t)blockIdx.x * blockDim.x + threadIdx.x; g < n_groups; g += gstride) {
        const size_t fb = g * 12u;                   /* first float of group */

        /* ---- vectorized source load: 3 x float4 = 4 pixels x 3 channels ----
         * v0 = (r0 g0 b0 r1) | v1 = (g1 b1 r2 g2) | v2 = (b2 r3 g3 b3) */
        const float4 v0 = *reinterpret_cast<const float4*>(src + fb);
        const float4 v1 = *reinterpret_cast<const float4*>(src + fb + 4u);
        const float4 v2 = *reinterpret_cast<const float4*>(src + fb + 8u);

        /* ---- vectorized mask / protect loads (one float4 each; NULL => neutral) ---- */
        const float4 mv = (mask_opt != nullptr)
            ? *reinterpret_cast<const float4*>(mask_opt + (g << 2))
            : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        const float4 pv = (protect_opt != nullptr)
            ? *reinterpret_cast<const float4*>(protect_opt + (g << 2))
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        /* ---- per-pixel sanitize + gate (component k <-> pixel k) ---- */
        const float r_0 = fdit_clamp01(v0.x), g_0 = fdit_clamp01(v0.y), b_0 = fdit_clamp01(v0.z);
        const float r_1 = fdit_clamp01(v0.w), g_1 = fdit_clamp01(v1.x), b_1 = fdit_clamp01(v1.y);
        const float r_2 = fdit_clamp01(v1.z), g_2 = fdit_clamp01(v1.w), b_2 = fdit_clamp01(v2.x);
        const float r_3 = fdit_clamp01(v2.y), g_3 = fdit_clamp01(v2.z), b_3 = fdit_clamp01(v2.w);

        const float m_0 = fdit_mask_weight_raw(P, mv.x);
        const float m_1 = fdit_mask_weight_raw(P, mv.y);
        const float m_2 = fdit_mask_weight_raw(P, mv.z);
        const float m_3 = fdit_mask_weight_raw(P, mv.w);
        const float t_0 = P.opacity * m_0, t_1 = P.opacity * m_1;
        const float t_2 = P.opacity * m_2, t_3 = P.opacity * m_3;
        const float p_0 = isfinite(pv.x) ? pv.x : 0.0f;   /* NaN/Inf protect => no protect */
        const float p_1 = isfinite(pv.y) ? pv.y : 0.0f;
        const float p_2 = isfinite(pv.z) ? pv.z : 0.0f;
        const float p_3 = isfinite(pv.w) ? pv.w : 0.0f;
        const bool pass_0 = (p_0 >= P.protect_thresh) || (t_0 <= 0.0f);
        const bool pass_1 = (p_1 >= P.protect_thresh) || (t_1 <= 0.0f);
        const bool pass_2 = (p_2 >= P.protect_thresh) || (t_2 <= 0.0f);
        const bool pass_3 = (p_3 >= P.protect_thresh) || (t_3 <= 0.0f);

        /* ---- per-pixel curve evaluation: MUFU-sRGB chroma only ---- */
        float ro_0, go_0, bo_0, ro_1, go_1, bo_1, ro_2, go_2, bo_2, ro_3, go_3, bo_3;
        fdit_eval_pixel_chroma(P, lut_m, r_0, g_0, b_0, ro_0, go_0, bo_0);
        fdit_eval_pixel_chroma(P, lut_m, r_1, g_1, b_1, ro_1, go_1, bo_1);
        fdit_eval_pixel_chroma(P, lut_m, r_2, g_2, b_2, ro_2, go_2, bo_2);
        fdit_eval_pixel_chroma(P, lut_m, r_3, g_3, b_3, ro_3, go_3, bo_3);

        /* ---- blend in encoded domain; passthrough pixels keep the exact source
         * bits (float load -> register -> store is bit-transparent) ---- */
        const float R0o = pass_0 ? v0.x : r_0 + (ro_0 - r_0) * t_0;
        const float G0o = pass_0 ? v0.y : g_0 + (go_0 - g_0) * t_0;
        const float B0o = pass_0 ? v0.z : b_0 + (bo_0 - b_0) * t_0;
        const float R1o = pass_1 ? v0.w : r_1 + (ro_1 - r_1) * t_1;
        const float G1o = pass_1 ? v1.x : g_1 + (go_1 - g_1) * t_1;
        const float B1o = pass_1 ? v1.y : b_1 + (bo_1 - b_1) * t_1;
        const float R2o = pass_2 ? v1.z : r_2 + (ro_2 - r_2) * t_2;
        const float G2o = pass_2 ? v1.w : g_2 + (go_2 - g_2) * t_2;
        const float B2o = pass_2 ? v2.x : b_2 + (bo_2 - b_2) * t_2;
        const float R3o = pass_3 ? v2.y : r_3 + (ro_3 - r_3) * t_3;
        const float G3o = pass_3 ? v2.z : g_3 + (go_3 - g_3) * t_3;
        const float B3o = pass_3 ? v2.w : b_3 + (bo_3 - b_3) * t_3;

        /* ---- vectorized store: 3 x float4 ---- */
        *reinterpret_cast<float4*>(dst + fb)      = make_float4(R0o, G0o, B0o, R1o);
        *reinterpret_cast<float4*>(dst + fb + 4u) = make_float4(G1o, B1o, R2o, G2o);
        *reinterpret_cast<float4*>(dst + fb + 8u) = make_float4(B2o, R3o, G3o, B3o);
    }

    /* ---- scalar tail: last total_pixels % 4 pixels handled by block 0 ---- */
    const size_t tail = total_pixels & 3u;
    if (tail != 0u && blockIdx.x == 0u && threadIdx.x < tail) {
        const size_t i = (n_groups << 2) + threadIdx.x;
        const size_t base = 3u * i;
        const float m_val = fdit_mask_weight(P, mask_opt, i);
        const float p_val = fdit_protect_value(protect_opt, i);
        const float t_eff = P.opacity * m_val;
        if ((p_val >= P.protect_thresh) || (t_eff <= 0.0f)) {
            /* Exact 0-ULP bitwise passthrough of the source RGB triple. */
            if (dst != src) {
                const uint32_t* sb = reinterpret_cast<const uint32_t*>(src);
                uint32_t* db = reinterpret_cast<uint32_t*>(dst);
                db[base + 0u] = sb[base + 0u];
                db[base + 1u] = sb[base + 1u];
                db[base + 2u] = sb[base + 2u];
            }
        } else {
            const float r0 = fdit_clamp01(src[base + 0u]);
            const float g0 = fdit_clamp01(src[base + 1u]);
            const float b0 = fdit_clamp01(src[base + 2u]);
            float ro, go, bo;
            fdit_eval_pixel_chroma(P, lut_m, r0, g0, b0, ro, go, bo);
            dst[base + 0u] = r0 + (ro - r0) * t_eff;
            dst[base + 1u] = g0 + (go - g0) * t_eff;
            dst[base + 2u] = b0 + (bo - b0) * t_eff;
        }
    }
}

/* ------------------------------------------------------------------ */
/* SoL scalar kernel: grid-stride over single pixels; shares the exact */
/* per-pixel device math with the vec kernel => bit-identical outputs. */
/* ------------------------------------------------------------------ */

static __global__ void fdit_tone_curve_sol_kernel_scalar(
    const float* src,
    const float* mask_opt,
    const float* protect_opt,
    float* dst,
    size_t total_pixels,
    const FditToneKernelParams P)
{
    __shared__ float sLut[3 * FDIT_TONE_LUT_SOL];    /* exactly 12 KiB */

    fdit_bake_sol_luts(P, sLut);
    __syncthreads();

    const float* __restrict__ lut_r = sLut;
    const float* __restrict__ lut_g = sLut + FDIT_TONE_LUT_SOL;
    const float* __restrict__ lut_b = sLut + 2 * FDIT_TONE_LUT_SOL;

    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total_pixels; i += stride) {
        const size_t base = 3u * i; /* size_t indexing: no overflow on huge images */

        const float m_val = fdit_mask_weight(P, mask_opt, i);
        const float p_val = fdit_protect_value(protect_opt, i);
        const float t_eff = P.opacity * m_val;

        if ((p_val >= P.protect_thresh) || (t_eff <= 0.0f)) {
            /* Exact 0-ULP bitwise passthrough of the source RGB triple. */
            if (dst != src) {
                const uint32_t* sb = reinterpret_cast<const uint32_t*>(src);
                uint32_t* db = reinterpret_cast<uint32_t*>(dst);
                db[base + 0u] = sb[base + 0u];
                db[base + 1u] = sb[base + 1u];
                db[base + 2u] = sb[base + 2u];
            }
            continue;
        }

        const float r0 = fdit_clamp01(src[base + 0u]);
        const float g0 = fdit_clamp01(src[base + 1u]);
        const float b0 = fdit_clamp01(src[base + 2u]);

        float ro, go, bo;
        if (P.preserve_chroma) fdit_eval_pixel_chroma(P, lut_r, r0, g0, b0, ro, go, bo);
        else                   fdit_eval_pixel_rgb(P, lut_r, lut_g, lut_b, r0, g0, b0, ro, go, bo);

        dst[base + 0u] = r0 + (ro - r0) * t_eff;
        dst[base + 1u] = g0 + (go - g0) * t_eff;
        dst[base + 2u] = b0 + (bo - b0) * t_eff;
    }
}

/* ------------------------------------------------------------------ */
/* Host helpers (static => not exported)                               */
/* ------------------------------------------------------------------ */

/* Fritsch-Carlson monotonic tangents in FP64 (pchip-style weighted harmonic
 * mean; guarantees zero overshoot/ringing on monotone knot data). */
static void fdit_fc_tangents_fp64(const FditCurveChannel& ch, double* m_out) {
    const int n = ch.num_knots;
    if (n < 2) return;
    double dx[FDIT_TONE_CURVE_MAX_KNOTS];
    double dy[FDIT_TONE_CURVE_MAX_KNOTS];
    double d[FDIT_TONE_CURVE_MAX_KNOTS];
    for (int i = 0; i + 1 < n; ++i) {
        dx[i] = (double)ch.x[i + 1] - (double)ch.x[i];
        dy[i] = (double)ch.y[i + 1] - (double)ch.y[i];
        d[i] = dy[i] / dx[i];
    }
    m_out[0] = d[0];
    m_out[n - 1] = d[n - 2];
    for (int i = 1; i + 1 < n; ++i) {
        const double dl = d[i - 1], dr = d[i];
        if (dl * dr <= 0.0) { m_out[i] = 0.0; continue; }
        const double hl = dx[i - 1], hr = dx[i];
        const double w1 = 2.0 * hr + hl;   /* paired with left slope  */
        const double w2 = hr + 2.0 * hl;   /* paired with right slope */
        m_out[i] = (w1 + w2) / (w1 / dl + w2 / dr);
    }
}

static bool fdit_channel_valid(const FditCurveChannel& c) {
    if (c.enabled != 0 && c.enabled != 1) return false;
    const int n = c.num_knots;
    if (n < 2 || n > FDIT_TONE_CURVE_MAX_KNOTS) return false;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(c.x[i]) || !std::isfinite(c.y[i])) return false;
        if (c.x[i] < 0.0f || c.x[i] > 1.0f) return false;
        if (c.y[i] < 0.0f || c.y[i] > 1.0f) return false;
    }
    if (c.x[0] != 0.0f || c.x[n - 1] != 1.0f) return false;
    for (int i = 0; i + 1 < n; ++i) {
        if (!(c.x[i + 1] > c.x[i])) return false; /* strictly increasing */
    }
    return true;
}

static int32_t fdit_validate_cfg(const FditToneCurveConfig* cfg) {
    if (!fdit_channel_valid(cfg->master)) return -2;
    if (!fdit_channel_valid(cfg->red)) return -2;
    if (!fdit_channel_valid(cfg->green)) return -2;
    if (!fdit_channel_valid(cfg->blue)) return -2;
    if (!std::isfinite(cfg->opacity) || cfg->opacity < 0.0f || cfg->opacity > 1.0f) return -2;
    if (!std::isfinite(cfg->protect_thresh) || cfg->protect_thresh < 0.5f || cfg->protect_thresh > 1.0f) return -2;
    if (cfg->preserve_chroma != 0 && cfg->preserve_chroma != 1) return -2;
    if (cfg->invert_mask != 0 && cfg->invert_mask != 1) return -2;
    if (cfg->input_is_linear != 0 && cfg->input_is_linear != 1) return -2;
    if (cfg->reserved != 0) return -2;
    return 0;
}

static void fdit_fill_kernel_params(FditToneKernelParams& P, const FditToneCurveConfig* cfg) {
    const FditCurveChannel* src_ch[4] = { &cfg->master, &cfg->red, &cfg->green, &cfg->blue };
    double m_buf[FDIT_TONE_CURVE_MAX_KNOTS];
    for (int c = 0; c < 4; ++c) {
        const FditCurveChannel& sc = *src_ch[c];
        FditCurveKernelData& kd = P.ch[c];
        kd.num_knots = sc.num_knots;
        kd.enabled = sc.enabled;
        for (int i = 0; i < FDIT_TONE_CURVE_MAX_KNOTS; ++i) {
            kd.x[i] = sc.x[i];
            kd.y[i] = sc.y[i];
            kd.m[i] = 0.0f;
        }
        if (sc.enabled && sc.num_knots >= 2) {
            fdit_fc_tangents_fp64(sc, m_buf);           /* FP64 on HOST only */
            for (int i = 0; i < sc.num_knots; ++i) kd.m[i] = (float)m_buf[i];
        }
    }
    P.opacity = cfg->opacity;
    P.protect_thresh = cfg->protect_thresh;
    P.preserve_chroma = cfg->preserve_chroma;
    P.invert_mask = cfg->invert_mask;
    P.input_is_linear = cfg->input_is_linear;
    auto ident_ch = [](const FditCurveChannel& c) {
        return !c.enabled ||
               (c.num_knots == 2 && c.x[0] == 0.0f && c.x[1] == 1.0f &&
                c.y[0] == 0.0f && c.y[1] == 1.0f);
    };
    P.identity_only = (!cfg->preserve_chroma) && ident_ch(cfg->master) && ident_ch(cfg->red) &&
                      ident_ch(cfg->green) && ident_ch(cfg->blue);
}

/* Wrap-safe byte-range overlap test; conservative (true) on pointer wrap. */
static bool fdit_ranges_overlap(const void* a, size_t an, const void* b, size_t bn) {
    if (an == 0 || bn == 0) return false;
    const uintptr_t ap = (uintptr_t)a, bp = (uintptr_t)b;
    const uintptr_t umax = ~(uintptr_t)0;
    if (ap > umax - (an - 1u)) return true; /* end would wrap => assume overlap */
    if (bp > umax - (bn - 1u)) return true;
    const uintptr_t ae = ap + (an - 1u), be = bp + (bn - 1u);
    return !(ae < bp || be < ap);
}

/* ------------------------------------------------------------------ */
/* Public C API                                                        */
/* ------------------------------------------------------------------ */

void fdit_tone_curve_default_config(FditToneCurveConfig* out_cfg) {
    if (out_cfg == nullptr) return; /* NULL-safe no-op */
    std::memset(out_cfg, 0, sizeof(*out_cfg));
    FditCurveChannel ident{};
    ident.num_knots = 2;
    ident.x[0] = 0.0f; ident.x[1] = 1.0f;
    ident.y[0] = 0.0f; ident.y[1] = 1.0f;
    ident.enabled = 1;
    out_cfg->master = ident;
    out_cfg->red = ident;
    out_cfg->green = ident;
    out_cfg->blue = ident;
    out_cfg->opacity = 1.0f;
    out_cfg->protect_thresh = 0.999f;
    out_cfg->preserve_chroma = 0;
    out_cfg->invert_mask = 0;
    out_cfg->input_is_linear = 0;
    out_cfg->reserved = 0;
}

int32_t fdit_tone_curve_apply_rgb_f32(
    const float* d_src_rgb_hwc,
    const float* d_mask_hw_opt,
    const float* d_protect_hw_opt,
    float* d_dst_rgb_hwc,
    int32_t width, int32_t height,
    const FditToneCurveConfig* cfg,
    cudaStream_t stream)
{
    /* ---- required pointers ---- */
    if (d_src_rgb_hwc == nullptr || d_dst_rgb_hwc == nullptr || cfg == nullptr) return -1;

    /* ---- dims & overflow ---- */
    if (width <= 0 || height <= 0) return -2;
    const size_t total_pixels = (size_t)(uint32_t)width * (size_t)(uint32_t)height;
    if (total_pixels > ((SIZE_MAX - 2u) / 3u)) return -2; /* base+2 index overflow guard */

    /* ---- alignment (<4B rejected) ---- */
    auto aligned4 = [](const void* p) { return ((reinterpret_cast<uintptr_t>(p)) & 3u) == 0u; };
    if (!aligned4(d_src_rgb_hwc) || !aligned4(d_dst_rgb_hwc) || !aligned4(cfg)) return -2;
    if (d_mask_hw_opt != nullptr && !aligned4(d_mask_hw_opt)) return -2;
    if (d_protect_hw_opt != nullptr && !aligned4(d_protect_hw_opt)) return -2;

    /* ---- partial overlap guards (wrap-safe byte ranges) ---- */
    const size_t src_bytes = total_pixels * 3u * sizeof(float);
    const size_t plane_bytes = total_pixels * sizeof(float);
    /* dst==src exact aliasing (in-place) allowed; PARTIAL src/dst overlap rejected. */
    if (d_dst_rgb_hwc != d_src_rgb_hwc &&
        fdit_ranges_overlap(d_dst_rgb_hwc, src_bytes, d_src_rgb_hwc, src_bytes)) return -2;
    /* Any dst/mask or dst/protect overlap rejected (includes exact aliasing). */
    if (d_mask_hw_opt != nullptr &&
        fdit_ranges_overlap(d_dst_rgb_hwc, src_bytes, d_mask_hw_opt, plane_bytes)) return -2;
    if (d_protect_hw_opt != nullptr &&
        fdit_ranges_overlap(d_dst_rgb_hwc, src_bytes, d_protect_hw_opt, plane_bytes)) return -2;

    /* ---- config validation ---- */
    const int32_t vrc = fdit_validate_cfg(cfg);
    if (vrc != 0) return vrc;

    /* ---- build by-value kernel params (host FP64 tangents -> FP32) ---- */
    FditToneKernelParams P{};
    fdit_fill_kernel_params(P, cfg);

    /* ---- dynamic per-call legacy rollback (read on EVERY call): ---- */
    /* FDIT_TONE_CURVE_LEGACY=1 runs the untouched W21b legacy kernel; unset or */
    /* "0" takes the W31c Speed-of-Light path below. */
    const char* lg_env = std::getenv("FDIT_TONE_CURVE_LEGACY");
    const bool legacy_path = (lg_env != nullptr && lg_env[0] == '1' && lg_env[1] == '\0');

    if (legacy_path) {
        /* Verbatim W21b launch: zero allocations, zero syncs => graph-capture safe. */
        const unsigned blocks = (unsigned)((total_pixels + 255u) / 256u);
        const unsigned capped = blocks > 2048u ? 2048u : blocks;
        cudaGetLastError(); /* clear stale error state so we only report OUR launch */
        fdit_tone_curve_kernel_legacy<<<capped, 256, 0, stream>>>(
            d_src_rgb_hwc, d_mask_hw_opt, d_protect_hw_opt, d_dst_rgb_hwc, total_pixels, P);
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return -3;
        return 0;
    }

    /* ---- W31c host identity/op0 D2D fast path: identity-only curves or ---- */
    /* opacity <= 0 make EVERY pixel an exact 0-ULP passthrough, so a single */
    /* DeviceToDevice memcpy replaces the kernel entirely (graph-capture safe: */
    /* cudaMemcpyAsync becomes a memcpy node). Exact in-place needs no work. */
    if (P.identity_only || cfg->opacity <= 0.0f) {
        if (d_dst_rgb_hwc != d_src_rgb_hwc) {
            const cudaError_t err = cudaMemcpyAsync(d_dst_rgb_hwc, d_src_rgb_hwc,
                                                    src_bytes, cudaMemcpyDeviceToDevice, stream);
            if (err != cudaSuccess) return -3;
        }
        return 0;
    }

    /* ---- W31c SoL launch: zero allocations, zero syncs => graph-safe ---- */
    cudaGetLastError(); /* clear stale error state so we only report OUR launch */

    /* float4 16B guard: every streamed pointer must be 16-byte aligned and at
     * least one full 4-pixel group must exist; otherwise run the scalar kernel. */
    auto aligned16 = [](const void* p) { return ((reinterpret_cast<uintptr_t>(p)) & 15u) == 0u; };
    const bool vec_ok = (total_pixels >= 4u) &&
                        aligned16(d_src_rgb_hwc) && aligned16(d_dst_rgb_hwc) &&
                        (d_mask_hw_opt == nullptr || aligned16(d_mask_hw_opt)) &&
                        (d_protect_hw_opt == nullptr || aligned16(d_protect_hw_opt));

    if (vec_ok) {
        const size_t n_groups = total_pixels >> 2;
        const unsigned blocks = (unsigned)((n_groups + 255u) / 256u);
        const unsigned capped = blocks > 2048u ? 2048u : blocks;
        if (P.preserve_chroma) {
            fdit_tone_curve_sol_kernel_vec_chroma<<<capped, 256, 0, stream>>>(
                d_src_rgb_hwc, d_mask_hw_opt, d_protect_hw_opt, d_dst_rgb_hwc, total_pixels, P);
        } else {
            fdit_tone_curve_sol_kernel_vec_rgb<<<capped, 256, 0, stream>>>(
                d_src_rgb_hwc, d_mask_hw_opt, d_protect_hw_opt, d_dst_rgb_hwc, total_pixels, P);
        }
    } else {
        const unsigned blocks = (unsigned)((total_pixels + 255u) / 256u);
        const unsigned capped = blocks > 2048u ? 2048u : blocks;
        fdit_tone_curve_sol_kernel_scalar<<<capped, 256, 0, stream>>>(
            d_src_rgb_hwc, d_mask_hw_opt, d_protect_hw_opt, d_dst_rgb_hwc, total_pixels, P);
    }
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return -3;
    return 0;
}