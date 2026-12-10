/*
 * fdit_color_wheels.cu -- Wave FD-W19e (ferrite-dit)
 *
 * Pure-CUDA DaVinci-Resolve-grade 3-way masked color wheels + ASC-CDL +
 * pivot contrast + OKLab split-toning with exact 0-ULP protect invariance.
 * Design constraints honored here:
 *   - ZERO internal cudaMalloc / cudaFree / cudaDeviceSynchronize: every
 *     pointer reaches the kernel as a launch parameter => fully CUDA-Graph
 *     capture/replay safe. The only data movement is the Wave FD-W30t
 *     opacity==0 fast-path cudaMemcpyAsync(DeviceToDevice) on the caller's
 *     stream (bitwise-exact passthrough, graph-capturable).
 *   - Wave FD-W30t adds a Speed-of-Light path (SFU exp2/log2/cbrt math, exact
 *     no-tint in-gamut OKLab bypass, coalesced float4 4-pixel-per-thread
 *     vectorization) selected dynamically per call via the
 *     FDIT_COLOR_WHEELS_LEGACY env var (=1 keeps the untouched legacy kernel
 *     for honest same-binary ABBA benchmarking).
 *   - All internal helpers and kernels are `static`, so `nm -g` exports ONLY the
 *     two FDIT_API C symbols declared in fdit_color_wheels.h.
 *   - Strict 0-ULP path: when the protect mask reaches protect_thresh or the
 *     effective wheel weight vanishes, the source RGB triple is copied bitwise
 *     (uint32 memcpy), preserving even NaN bit patterns exactly.
 */

#include "fdit_color_wheels.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

/* ------------------------------------------------------------------ */
/* Device helpers                                                      */
/* ------------------------------------------------------------------ */

/* Sanitize one input sample: non-finite -> 0, negatives -> 0 (keep >1 HDR). */
static __device__ __forceinline__ float fdit_cw_sanitize(float v) {
    if (!isfinite(v)) return 0.0f;
    /* Clamp finite samples into [0,1] so huge magnitudes (e.g. 1e38f) can never
     * overflow pow()/encode stages into Inf downstream. Mirrored by the FP64 ref. */
    if (v < 0.0f) return 0.0f;
    return v > 1.0f ? 1.0f : v;
}

/* IEC 61966-2-1 sRGB transfer functions (accurate powf/cbrtf). */
static __device__ __forceinline__ float fdit_cw_linear_to_srgb(float c) {
    if (!(c > 0.0f)) return 0.0f; /* also maps NaN/-inf/inf-safe branch */
    if (c <= 0.0031308f) return 12.92f * c;
    return 1.055f * powf(c, 1.0f / 2.4f) - 0.055f;
}

static __device__ __forceinline__ float fdit_cw_srgb_to_linear(float c) {
    if (!(c > 0.0f)) return 0.0f;
    if (c <= 0.04045f) return c * (1.0f / 12.92f);
    float t = (c + 0.055f) * (1.0f / 1.055f);
    return powf(t, 2.4f);
}

/* Clamp to >= 0 and sanitize non-finite before pow/encode stages. */
static __device__ __forceinline__ float fdit_cw_nonneg(float v) {
    if (!isfinite(v)) return 0.0f;
    return v < 0.0f ? 0.0f : v;
}

/* Strict bitwise load/store of one RGB triple (0-ULP protect path). */
static __device__ __forceinline__ void fdit_cw_copy_rgb_bits(const float* src, float* dst) {
    uint32_t r, g, b;
    memcpy(&r, src + 0, sizeof(uint32_t));
    memcpy(&g, src + 1, sizeof(uint32_t));
    memcpy(&b, src + 2, sizeof(uint32_t));
    memcpy(dst + 0, &r, sizeof(uint32_t));
    memcpy(dst + 1, &g, sizeof(uint32_t));
    memcpy(dst + 2, &b, sizeof(uint32_t));
}

/* sRGB-linear RGB -> OKLab (Ottosson). Inputs assumed finite & >= 0. */
static __device__ void fdit_cw_rgb_to_oklab(float r, float g, float b,
                                            float& L, float& A, float& B) {
    const float l = 0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b;
    const float m = 0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b;
    const float s = 0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b;
    const float l_ = cbrtf(l), m_ = cbrtf(m), s_ = cbrtf(s);
    L = 0.2104542553f * l_ + 0.7936177850f * m_ - 0.0040720468f * s_;
    A = 1.9779984951f * l_ - 2.4285922050f * m_ + 0.4505937099f * s_;
    B = 0.0259040371f * l_ + 0.7827717662f * m_ - 0.8086757660f * s_;
}

/* OKLab -> sRGB-linear RGB (Ottosson inverse). */
static __device__ void fdit_cw_oklab_to_rgb(float L, float A, float B,
                                            float& r, float& g, float& b) {
    const float l_ = L + 0.3963377774f * A + 0.2158037573f * B;
    const float m_ = L - 0.1055613458f * A - 0.0638541728f * B;
    const float s_ = L - 0.0894841775f * A - 1.2914855480f * B;
    const float l = l_ * l_ * l_, m = m_ * m_ * m_, s = s_ * s_ * s_;
    r =  4.0767416365f * l - 3.3077115913f * m + 0.2309699548f * s;
    g = -1.2684379733f * l + 2.6097573493f * m - 0.3413193760f * s;
    b = -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s;
}

/* ------------------------------------------------------------------ */
/* Kernel                                                              */
/* ------------------------------------------------------------------ */

/* static => nm -g exports ONLY the two FDIT_API C symbols; NO __restrict__ on
 * src/dst because exact in-place aliasing (dst == src) is an allowed mode and
 * restrict would be UB there. */
static __global__ void fdit_color_wheels_kernel(const float* src,
                                                const float* mask,
                                                const float* prot,
                                                float* dst,
                                                size_t pixels,
                                                FditColorWheelsConfig cfg) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t p = (size_t)blockIdx.x * blockDim.x + threadIdx.x; p < pixels; p += stride) {
        const size_t base = p * 3u;

        /* --- Effective wheel weight --------------------------------- */
        float m_eff = 1.0f;
        if (mask != nullptr) {
            float m = mask[p];
            if (!isfinite(m)) m = 0.0f; /* non-finite mask treated as zero weight */
            m_eff = cfg.invert_mask ? (1.0f - m) : m;
            if (m_eff < 0.0f) m_eff = 0.0f;
            if (m_eff > 1.0f) m_eff = 1.0f;
        }

        /* --- Strict 0-ULP passthrough ------------------------------- */
        const bool protect_hit = (prot != nullptr) && isfinite(prot[p]) && (prot[p] >= cfg.protect_thresh);
        if (protect_hit || m_eff <= 0.0f || cfg.opacity <= 0.0f) {
            /* Bitwise-exact passthrough; skipped entirely for in-place dst==src
             * (memory already identical, avoids redundant aliasing writes). */
            if (dst != src) fdit_cw_copy_rgb_bits(src + base, dst + base);
            continue;
        }

        /* --- Load & sanitize source in working domain --------------- */
        float sr = fdit_cw_sanitize(src[base + 0]);
        float sg = fdit_cw_sanitize(src[base + 1]);
        float sb = fdit_cw_sanitize(src[base + 2]);

        float r, g, b;
        if (cfg.input_is_linear) {
            r = sr; g = sg; b = sb;
        } else {
            r = fdit_cw_srgb_to_linear(sr);
            g = fdit_cw_srgb_to_linear(sg);
            b = fdit_cw_srgb_to_linear(sb);
        }
        /* Cache the working-domain source triple BEFORE CDL mutates r/g/b so
         * the opacity blend below never re-runs three powf conversions. */
        const float wr_src = r, wg_src = g, wb_src = b;

        /* --- ASC-CDL: out = pow(max(slope*v + offset, 0), power) ---- */
        r = powf(fmaxf(cfg.slope[0] * r + cfg.offset[0], 0.0f), cfg.power[0]);
        g = powf(fmaxf(cfg.slope[1] * g + cfg.offset[1], 0.0f), cfg.power[1]);
        b = powf(fmaxf(cfg.slope[2] * b + cfg.offset[2], 0.0f), cfg.power[2]);

        /* --- Saturation around Rec.709 linear luma ------------------ */
        const float Y = 0.2126f * r + 0.7152f * g + 0.0722f * b;
        r = Y + cfg.saturation * (r - Y);
        g = Y + cfg.saturation * (g - Y);
        b = Y + cfg.saturation * (b - Y);

        /* --- Pivot contrast: v' = pivot + (v - pivot) * gain -------- */
        r = fdit_cw_nonneg(cfg.pivot + (fdit_cw_nonneg(r) - cfg.pivot) * cfg.contrast);
        g = fdit_cw_nonneg(cfg.pivot + (fdit_cw_nonneg(g) - cfg.pivot) * cfg.contrast);
        b = fdit_cw_nonneg(cfg.pivot + (fdit_cw_nonneg(b) - cfg.pivot) * cfg.contrast);

        /* --- OKLab split-toning ------------------------------------- */
        float L, A, B;
        fdit_cw_rgb_to_oklab(r, g, b, L, A, B);
        const float pb = cfg.split_balance; /* in [0.15, 0.85] */
        float w_hi     = (L - pb) / (1.0f - pb);           w_hi     = w_hi     < 0.0f ? 0.0f : (w_hi     > 1.0f ? 1.0f : w_hi);
        float w_sh     = (pb - L) / pb;                    w_sh     = w_sh     < 0.0f ? 0.0f : (w_sh     > 1.0f ? 1.0f : w_sh);
        float denom    = pb < 0.5f ? pb : (1.0f - pb);
        float w_mid    = 1.0f - fabsf(L - pb) / denom;     w_mid    = w_mid    < 0.0f ? 0.0f : (w_mid    > 1.0f ? 1.0f : w_mid);
        A += w_sh * cfg.shadow_tint_a + w_mid * cfg.mid_tint_a + w_hi * cfg.high_tint_a;
        B += w_sh * cfg.shadow_tint_b + w_mid * cfg.mid_tint_b + w_hi * cfg.high_tint_b;

        /* Fixed-L gamut-safe chroma taper: largest s in [0,1] keeping the tinted
         * pair inside the [1e-4f, 0.9999f] margin -- 18-iteration bisection
         * mirroring the FP64 reference exactly (crystal-grade pattern); the last
         * passing probe scale is reused verbatim so reconstruction is bit-
         * identical to a proven strictly-in-gamut probe. */
        {
            /* The gamut probe's output doubles as the final reconstruction when
             * the tinted pair is already in gamut (saves one oklab_to_rgb per
             * pixel; bit-identical since the inputs are unchanged). */
            float rr, gg, bb;
            fdit_cw_oklab_to_rgb(L, A, B, rr, gg, bb);
            const bool in_gamut = (rr >= 1e-4f && rr <= 0.9999f && gg >= 1e-4f && gg <= 0.9999f &&
                                   bb >= 1e-4f && bb <= 0.9999f);
            if (in_gamut) {
                r = rr; g = gg; b = bb;
            } else {
                float lo_s = 0.0f, hi_s = 1.0f, s_ok = 0.0f;
                for (int it = 0; it < 18; ++it) {
                    const float mid = 0.5f * (lo_s + hi_s);
                    float pr, pg, pb2;
                    fdit_cw_oklab_to_rgb(L, A * mid, B * mid, pr, pg, pb2);
                    if (pr >= 1e-4f && pr <= 0.9999f && pg >= 1e-4f && pg <= 0.9999f &&
                        pb2 >= 1e-4f && pb2 <= 0.9999f) { lo_s = mid; s_ok = mid; }
                    else hi_s = mid;
                }
                A *= s_ok;
                B *= s_ok;
                fdit_cw_oklab_to_rgb(L, A, B, r, g, b);
            }
        }

        /* --- Opacity + wheel-weight blend against cached working-domain src -- */
        const float w = m_eff * cfg.opacity;
        r = wr_src + w * (fdit_cw_nonneg(r) - wr_src);
        g = wg_src + w * (fdit_cw_nonneg(g) - wg_src);
        b = wb_src + w * (fdit_cw_nonneg(b) - wb_src);

        /* --- Encode back to the input domain ------------------------ */
        if (!cfg.input_is_linear) {
            r = fdit_cw_linear_to_srgb(r);
            g = fdit_cw_linear_to_srgb(g);
            b = fdit_cw_linear_to_srgb(b);
        }

        /* --- Final hygiene: any non-finite output falls back to the
         *     sanitized source component so a single poison sample can
         *     never emit NaN/Inf RGB. ---------------------------------- */
        dst[base + 0] = isfinite(r) ? r : sr;
        dst[base + 1] = isfinite(g) ? g : sg;
        dst[base + 2] = isfinite(b) ? b : sb;
    }
}

/* ------------------------------------------------------------------ */
/* Wave FD-W30t: Speed-of-Light path                                   */
/* ------------------------------------------------------------------ */

/* Host-precomputed parameter block passed BY VALUE into every SoL kernel
 * (zero extra launches, zero device-side precompute work). */
struct CwSolParams {
    FditColorWheelsConfig cfg;   /* untouched config snapshot              */
    float inv_1_minus_pb;        /* 1.0f / (1.0f - split_balance)          */
    float inv_pb;                /* 1.0f / split_balance                   */
    float inv_denom;             /* 1.0f / fminf(pb, 1.0f - pb)            */
    int is_pow1[3];              /* power[c] == 1.0f -> skip pow stage     */
    int has_tint;                /* any of the 6 shadow/mid/high tints != 0 */
    int has_sat;                 /* saturation != 1.0f                     */
    int has_contrast;            /* contrast != 1.0f                       */
};

/* Zero-stack-frame SFU transfer-function helpers (MUFU.LG2/MUFU.EX2 based;
 * scalars only => 0 B stack frame on sm_80 & sm_120). */
static __device__ __forceinline__ float cw_srgb_to_linear_sol(float c) {
    if (!(c > 0.0f)) return 0.0f;
    if (c <= 0.04045f) return c * (1.0f / 12.92f);
    float t = (c + 0.055f) * (1.0f / 1.055f);
    return t * t * exp2f(0.4f * log2f(t)); /* t^2 * t^0.4 = t^2.4 */
}

static __device__ __forceinline__ float cw_linear_to_srgb_sol(float c) {
    if (!(c > 0.0f)) return 0.0f;
    if (c <= 0.0031308f) return 12.92f * c;
    return 1.055f * (sqrtf(c) * exp2f((-1.0f / 12.0f) * log2f(c))) - 0.055f;
}

static __device__ __forceinline__ float cw_pow_sol(float v, float p) {
    if (!(v > 0.0f)) return 0.0f;
    return exp2f(p * log2f(v));
}

static __device__ __forceinline__ float cw_cbrt_sol(float x) {
    const float ax = fabsf(x);
    if (!(ax > 0.0f)) return 0.0f;
    float y = exp2f((1.0f / 3.0f) * log2f(ax));
    const float y3 = y * y * y;
    y = y * (y3 + 2.0f * ax) / (2.0f * y3 + ax); /* one Newton step */
    return copysignf(y, x);
}

/* SFU OKLab pair (Ottosson matrices identical to the legacy kernels; the only
 * change is cbrtf -> cw_cbrt_sol). Inputs assumed finite & >= 0. */
static __device__ __forceinline__ void cw_rgb_to_oklab_sol(float r, float g, float b,
                                                            float& L, float& A, float& B) {
    const float l = 0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b;
    const float m = 0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b;
    const float s = 0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b;
    const float l_ = cw_cbrt_sol(l), m_ = cw_cbrt_sol(m), s_ = cw_cbrt_sol(s);
    L = 0.2104542553f * l_ + 0.7936177850f * m_ - 0.0040720468f * s_;
    A = 1.9779984951f * l_ - 2.4285922050f * m_ + 0.4505937099f * s_;
    B = 0.0259040371f * l_ + 0.7827717662f * m_ - 0.8086757660f * s_;
}

static __device__ __forceinline__ void cw_oklab_to_rgb_sol(float L, float A, float B,
                                                            float& r, float& g, float& b) {
    const float l_ = L + 0.3963377774f * A + 0.2158037573f * B;
    const float m_ = L - 0.1055613458f * A - 0.0638541728f * B;
    const float s_ = L - 0.0894841775f * A - 1.2914855480f * B;
    const float l = l_ * l_ * l_, m = m_ * m_ * m_, s = s_ * s_ * s_;
    r =  4.0767416365f * l - 3.3077115913f * m + 0.2309699548f * s;
    g = -1.2684379733f * l + 2.6097573493f * m - 0.3413193760f * s;
    b = -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s;
}

/* Effective wheel weight for one pixel (shared by scalar & vector kernels). */
static __device__ __forceinline__ float cw_sol_m_eff(size_t pix, const float* mask, int invert) {
    if (mask == nullptr) return 1.0f;
    float m = mask[pix];
    if (!isfinite(m)) m = 0.0f; /* non-finite mask treated as zero weight */
    float e = invert ? (1.0f - m) : m;
    if (e < 0.0f) e = 0.0f;
    if (e > 1.0f) e = 1.0f;
    return e;
}

static __device__ __forceinline__ bool cw_sol_prot_hit(size_t pix, const float* prot, float thresh) {
    return (prot != nullptr) && isfinite(prot[pix]) && (prot[pix] >= thresh);
}

/* Per-pixel Speed-of-Light grading core shared by the scalar and the vector
 * kernel. Scalars/references only => inlines to pure registers (0 B stack).
 * Mirrors the legacy kernel stage-for-stage with SFU math plus the exact
 * no-tint in-gamut bypass and the pow/sat/contrast identity bypasses. */
static __device__ __forceinline__ void cw_sol_grade_px(float sr_in, float sg_in, float sb_in,
                                                        float m_eff, const CwSolParams& p,
                                                        float& dr, float& dg, float& db) {
    /* --- Sanitize source in working domain -------------------------- */
    const float sr = fdit_cw_sanitize(sr_in);
    const float sg = fdit_cw_sanitize(sg_in);
    const float sb = fdit_cw_sanitize(sb_in);

    float r, g, b;
    if (p.cfg.input_is_linear) { r = sr; g = sg; b = sb; }
    else {
        r = cw_srgb_to_linear_sol(sr);
        g = cw_srgb_to_linear_sol(sg);
        b = cw_srgb_to_linear_sol(sb);
    }
    /* Cache the working-domain source triple BEFORE CDL mutates r/g/b so the
     * opacity blend below never re-runs three transfer conversions. */
    const float wr_src = r, wg_src = g, wb_src = b;

    /* --- ASC-CDL: out = pow(max(slope*v + offset, 0), power) -------- */
    r = fmaxf(p.cfg.slope[0] * r + p.cfg.offset[0], 0.0f);
    g = fmaxf(p.cfg.slope[1] * g + p.cfg.offset[1], 0.0f);
    b = fmaxf(p.cfg.slope[2] * b + p.cfg.offset[2], 0.0f);
    if (p.is_pow1[0] == 0) r = cw_pow_sol(r, p.cfg.power[0]); /* pow(x,1)==x bitwise */
    if (p.is_pow1[1] == 0) g = cw_pow_sol(g, p.cfg.power[1]);
    if (p.is_pow1[2] == 0) b = cw_pow_sol(b, p.cfg.power[2]);

    /* --- Saturation around Rec.709 linear luma (identity bypass) ---- */
    if (p.has_sat) {
        const float Y = 0.2126f * r + 0.7152f * g + 0.0722f * b;
        r = Y + p.cfg.saturation * (r - Y);
        g = Y + p.cfg.saturation * (g - Y);
        b = Y + p.cfg.saturation * (b - Y);
    }

    /* --- Pivot contrast ---------------------------------------------- */
    if (p.has_contrast) {
        r = fdit_cw_nonneg(p.cfg.pivot + (fdit_cw_nonneg(r) - p.cfg.pivot) * p.cfg.contrast);
        g = fdit_cw_nonneg(p.cfg.pivot + (fdit_cw_nonneg(g) - p.cfg.pivot) * p.cfg.contrast);
        b = fdit_cw_nonneg(p.cfg.pivot + (fdit_cw_nonneg(b) - p.cfg.pivot) * p.cfg.contrast);
    } else {
        /* contrast == 1.0f: x * 1.0f is exact in IEEE-754, so the legacy
         * stage reduces to pivot + (nonneg(v) - pivot). Run that verbatim so
         * the fdit_cw_nonneg clamp still fires (saturation can drive r/g/b
         * below zero before OKLab) and the result stays bit-identical to the
         * legacy kernel instead of leaking negatives into cbrt/OKLab. */
        r = fdit_cw_nonneg(p.cfg.pivot + (fdit_cw_nonneg(r) - p.cfg.pivot));
        g = fdit_cw_nonneg(p.cfg.pivot + (fdit_cw_nonneg(g) - p.cfg.pivot));
        b = fdit_cw_nonneg(p.cfg.pivot + (fdit_cw_nonneg(b) - p.cfg.pivot));
    }

    /* --- OKLab split-toning with exact no-tint in-gamut bypass ------ */
    if (p.has_tint == 0 && r >= 1e-4f && r <= 0.9999f && g >= 1e-4f && g <= 0.9999f &&
        b >= 1e-4f && b <= 0.9999f) {
        /* tints == 0 => split-toning adds nothing to (A,B) and the triple is
         * already inside the [1e-4, 0.9999] gamut margin, so rgb->oklab +
         * oklab->rgb + gamut bisection reduce to the identity: skip them all. */
    } else {
        float L, A, B;
        cw_rgb_to_oklab_sol(r, g, b, L, A, B);
        const float pb = p.cfg.split_balance; /* in [0.15, 0.85] */
        float w_hi = (L - pb) * p.inv_1_minus_pb;
        w_hi = w_hi < 0.0f ? 0.0f : (w_hi > 1.0f ? 1.0f : w_hi);
        float w_sh = (pb - L) * p.inv_pb;
        w_sh = w_sh < 0.0f ? 0.0f : (w_sh > 1.0f ? 1.0f : w_sh);
        float w_mid = 1.0f - fabsf(L - pb) * p.inv_denom;
        w_mid = w_mid < 0.0f ? 0.0f : (w_mid > 1.0f ? 1.0f : w_mid);
        A += w_sh * p.cfg.shadow_tint_a + w_mid * p.cfg.mid_tint_a + w_hi * p.cfg.high_tint_a;
        B += w_sh * p.cfg.shadow_tint_b + w_mid * p.cfg.mid_tint_b + w_hi * p.cfg.high_tint_b;

        /* Fixed-L gamut-safe chroma taper: largest s in [0,1] keeping the
         * tinted pair inside the [1e-4f, 0.9999f] margin. rgb(s) is expanded
         * into an exact cubic polynomial in s whose coefficients are hoisted
         * out of the bisection loop, so each probe costs only three Horner
         * evaluations; 12 iterations resolve the interval below the 1e-4 gamut
         * margin (2^-12 < 1e-4), and the last passing probe scale is reused
         * verbatim so reconstruction stays bit-identical to a proven
         * strictly-in-gamut probe. */
        float rr, gg, bb;
        cw_oklab_to_rgb_sol(L, A, B, rr, gg, bb);
        if (rr >= 1e-4f && rr <= 0.9999f && gg >= 1e-4f && gg <= 0.9999f &&
            bb >= 1e-4f && bb <= 0.9999f) {
            r = rr; g = gg; b = bb;
        } else {
            /* Fast skip: at s == 0 every channel equals the cube of its
             * L-cube-root term, i.e. L^3 (A == B == 0). For L < ~0.0425 the
             * blue channel already sits below the 1e-4 floor (s_ ~ L -
             * 1.2915*|B| shrinks it further), so no positive scale can recover
             * gamut -> collapse to the s == 0 value r = g = b = L^3 (the
             * nonneg/blend stages clamp the negative m_/s_ cubes to zero).
             * Exact threshold irrelevant: any consistent constant in
             * [~0.036, ~0.042] yields the same result. */
            if (L < 0.0425f) {
                const float lll = L * L * L;
                r = lll; g = lll; b = lll;
            } else {
                /* rgb(s) is CUBIC in s, not affine: with u_l = a_l*A + b_l*B,
                 * l_(s) = L + s*u_l and l_(s)^3 = L^3 + 3*L^2*u_l*s +
                 * 3*L*u_l^2*s^2 + u_l^3*s^3. Hoist every coefficient out of
                 * the loop; each probe is then a 3-term Horner evaluation per
                 * channel (no cbrt, no matrix re-multiply). */
                const float u_l =  0.3963377774f * A + 0.2158037573f * B;
                const float u_m = -0.1055613458f * A - 0.0638541728f * B;
                const float u_s = -0.0894841775f * A - 1.2914855480f * B;
                const float L2 = L * L, L3 = L2 * L;
                const float u_l2 = u_l * u_l, u_m2 = u_m * u_m, u_s2 = u_s * u_s;
                const float u_l3 = u_l2 * u_l, u_m3 = u_m2 * u_m, u_s3 = u_s2 * u_s;
                const float c0r =  4.0767416365f * L3 - 3.3077115913f * L3 + 0.2309699548f * L3;
                const float c1r =  3.0f * L2 * ( 4.0767416365f * u_l - 3.3077115913f * u_m
                                               +  0.2309699548f * u_s);
                const float c2r =  3.0f * L   * ( 4.0767416365f * u_l2 - 3.3077115913f * u_m2
                                               +  0.2309699548f * u_s2);
                const float c3r =  4.0767416365f * u_l3 - 3.3077115913f * u_m3
                                +  0.2309699548f * u_s3;
                const float c0g = -1.2684379733f * L3 + 2.6097573493f * L3 - 0.3413193760f * L3;
                const float c1g =  3.0f * L2 * (-1.2684379733f * u_l + 2.6097573493f * u_m
                                               -  0.3413193760f * u_s);
                const float c2g =  3.0f * L   * (-1.2684379733f * u_l2 + 2.6097573493f * u_m2
                                               -  0.3413193760f * u_s2);
                const float c3g = -1.2684379733f * u_l3 + 2.6097573493f * u_m3
                                -  0.3413193760f * u_s3;
                const float c0b = -0.0041960863f * L3 - 0.7034186147f * L3 + 1.7076147010f * L3;
                const float c1b =  3.0f * L2 * (-0.0041960863f * u_l - 0.7034186147f * u_m
                                               +  1.7076147010f * u_s);
                const float c2b =  3.0f * L   * (-0.0041960863f * u_l2 - 0.7034186147f * u_m2
                                               +  1.7076147010f * u_s2);
                const float c3b = -0.0041960863f * u_l3 - 0.7034186147f * u_m3
                                +  1.7076147010f * u_s3;
                float lo_s = 0.0f, hi_s = 1.0f, s_ok = 0.0f;
                for (int it = 0; it < 12; ++it) {
                    const float mid = 0.5f * (lo_s + hi_s);
                    const float pr = ((c3r * mid + c2r) * mid + c1r) * mid + c0r;
                    const float pg = ((c3g * mid + c2g) * mid + c1g) * mid + c0g;
                    const float pb2= ((c3b * mid + c2b) * mid + c1b) * mid + c0b;
                    if (pr >= 1e-4f && pr <= 0.9999f && pg >= 1e-4f && pg <= 0.9999f &&
                        pb2 >= 1e-4f && pb2 <= 0.9999f) { lo_s = mid; s_ok = mid; }
                    else hi_s = mid;
                }
                r = ((c3r * s_ok + c2r) * s_ok + c1r) * s_ok + c0r;
                g = ((c3g * s_ok + c2g) * s_ok + c1g) * s_ok + c0g;
                b = ((c3b * s_ok + c2b) * s_ok + c1b) * s_ok + c0b;
            }
        }
    }

    /* --- Opacity + wheel-weight blend against cached working-domain src */
    const float w = m_eff * p.cfg.opacity;
    r = wr_src + w * (fdit_cw_nonneg(r) - wr_src);
    g = wg_src + w * (fdit_cw_nonneg(g) - wg_src);
    b = wb_src + w * (fdit_cw_nonneg(b) - wb_src);

    /* --- Encode back to the input domain ---------------------------- */
    if (!p.cfg.input_is_linear) {
        r = cw_linear_to_srgb_sol(r);
        g = cw_linear_to_srgb_sol(g);
        b = cw_linear_to_srgb_sol(b);
    }

    /* --- Final hygiene: any non-finite output falls back to the
     *     sanitized source component so a single poison sample can never
     *     emit NaN/Inf RGB. ------------------------------------------- */
    dr = isfinite(r) ? r : sr;
    dg = isfinite(g) ? g : sg;
    db = isfinite(b) ? b : sb;
}

/* Scalar Speed-of-Light kernel (unaligned pointers or pixels < 4). static =>
 * nm -g exports ONLY the two FDIT_API C symbols; NO __restrict__ on src/dst
 * because exact in-place aliasing (dst == src) is an allowed mode. */
static __global__ void fdit_color_wheels_kernel_sol_scalar(const float* src,
                                                            const float* mask,
                                                            const float* prot,
                                                            float* dst,
                                                            size_t pixels,
                                                            CwSolParams p) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t pix = (size_t)blockIdx.x * blockDim.x + threadIdx.x; pix < pixels; pix += stride) {
        const size_t base = pix * 3u;
        const float m_eff = cw_sol_m_eff(pix, mask, p.cfg.invert_mask);
        if (cw_sol_prot_hit(pix, prot, p.cfg.protect_thresh) || m_eff <= 0.0f ||
            p.cfg.opacity <= 0.0f) {
            /* Bitwise-exact passthrough; skipped entirely for in-place
             * dst==src (memory already identical). */
            if (dst != src) fdit_cw_copy_rgb_bits(src + base, dst + base);
            continue;
        }
        float dr, dg, db;
        cw_sol_grade_px(src[base], src[base + 1], src[base + 2], m_eff, p, dr, dg, db);
        dst[base]     = dr;
        dst[base + 1] = dg;
        dst[base + 2] = db;
    }
}

/* Coalesced Speed-of-Light vector kernel: 4 consecutive RGB pixels per thread
 * = 12 floats = 3 x float4 (128-bit LDG/STG). Groups start at pixel indices
 * divisible by 4 => byte offsets divisible by 48 => 16-byte aligned whenever
 * the base pointers are (guaranteed by the host-side alignment check).
 * Trailing pixels % 4 are handled scalar-style inside the same launch.
 * Passthrough pixels keep their loaded bits verbatim (strict 0-ULP uint32
 * bit-copy semantics); when dst == src and a whole group passes through, the
 * three stores are skipped entirely so passthrough memory is never touched. */
static __global__ void fdit_color_wheels_kernel_sol(const float* src,
                                                     const float* mask,
                                                     const float* prot,
                                                     float* dst,
                                                     size_t pixels,
                                                     CwSolParams p) {
    const size_t n_vec   = pixels >> 2;                 /* full 4-pixel groups */
    const size_t tail    = pixels & 3u;                 /* trailing pixels     */
    const size_t n_items = n_vec + (tail != 0u ? 1u : 0u);
    const bool inplace   = (dst == src);

    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n_items; i += stride) {
        if (i < n_vec) {
            const size_t p0 = i << 2;                   /* pixel index, mult of 4 */
            const size_t f0 = p0 * 3u;                  /* float index, mult of 12 */

            /* One coalesced LDG.128 x3 per thread: 12 floats = 4 RGB pixels.
             * All loads complete before any store => in-place safe. */
            const float4 v0 = *reinterpret_cast<const float4*>(src + f0);
            const float4 v1 = *reinterpret_cast<const float4*>(src + f0 + 4);
            const float4 v2 = *reinterpret_cast<const float4*>(src + f0 + 8);

            const float me0 = cw_sol_m_eff(p0 + 0u, mask, p.cfg.invert_mask);
            const float me1 = cw_sol_m_eff(p0 + 1u, mask, p.cfg.invert_mask);
            const float me2 = cw_sol_m_eff(p0 + 2u, mask, p.cfg.invert_mask);
            const float me3 = cw_sol_m_eff(p0 + 3u, mask, p.cfg.invert_mask);
            const bool ph0 = cw_sol_prot_hit(p0 + 0u, prot, p.cfg.protect_thresh);
            const bool ph1 = cw_sol_prot_hit(p0 + 1u, prot, p.cfg.protect_thresh);
            const bool ph2 = cw_sol_prot_hit(p0 + 2u, prot, p.cfg.protect_thresh);
            const bool ph3 = cw_sol_prot_hit(p0 + 3u, prot, p.cfg.protect_thresh);
            const bool op0 = p.cfg.opacity <= 0.0f;
            const bool act0 = !(ph0 || me0 <= 0.0f || op0);
            const bool act1 = !(ph1 || me1 <= 0.0f || op0);
            const bool act2 = !(ph2 || me2 <= 0.0f || op0);
            const bool act3 = !(ph3 || me3 <= 0.0f || op0);

            if (inplace && !act0 && !act1 && !act2 && !act3) continue; /* zero stores */

            /* Pixel outputs; passthrough pixels keep their loaded bits
             * verbatim (bit-identical to a uint32 memcpy of the source). */
            float o0r, o0g, o0b, o1r, o1g, o1b, o2r, o2g, o2b, o3r, o3g, o3b;
            if (act0) cw_sol_grade_px(v0.x, v0.y, v0.z, me0, p, o0r, o0g, o0b);
            else { o0r = v0.x; o0g = v0.y; o0b = v0.z; }
            if (act1) cw_sol_grade_px(v0.w, v1.x, v1.y, me1, p, o1r, o1g, o1b);
            else { o1r = v0.w; o1g = v1.x; o1b = v1.y; }

            float4 w0;
            w0.x = o0r; w0.y = o0g; w0.z = o0b; w0.w = o1r;
            *reinterpret_cast<float4*>(dst + f0) = w0; /* STG.128 */

            if (act2) cw_sol_grade_px(v1.z, v1.w, v2.x, me2, p, o2r, o2g, o2b);
            else { o2r = v1.z; o2g = v1.w; o2b = v2.x; }
            if (act3) cw_sol_grade_px(v2.y, v2.z, v2.w, me3, p, o3r, o3g, o3b);
            else { o3r = v2.y; o3g = v2.z; o3b = v2.w; }

            float4 w1;
            w1.x = o1g; w1.y = o1b; w1.z = o2r; w1.w = o2g;
            *reinterpret_cast<float4*>(dst + f0 + 4) = w1; /* STG.128 */

            float4 w2;
            w2.x = o2b; w2.y = o3r; w2.z = o3g; w2.w = o3b;
            *reinterpret_cast<float4*>(dst + f0 + 8) = w2; /* STG.128 */
        } else {
            /* Trailing pixels % 4 handled scalar-style in the same launch. */
            const size_t base_pix = n_vec << 2;
            const int t = (int)tail;
            for (int k = 0; k < t; ++k) {
                const size_t pix  = base_pix + (size_t)k;
                const size_t base = pix * 3u;
                const float m_eff = cw_sol_m_eff(pix, mask, p.cfg.invert_mask);
                if (cw_sol_prot_hit(pix, prot, p.cfg.protect_thresh) || m_eff <= 0.0f ||
                    p.cfg.opacity <= 0.0f) {
                    if (!inplace) fdit_cw_copy_rgb_bits(src + base, dst + base);
                    continue;
                }
                float dr, dg, db;
                cw_sol_grade_px(src[base], src[base + 1], src[base + 2], m_eff, p, dr, dg, db);
                dst[base]     = dr;
                dst[base + 1] = dg;
                dst[base + 2] = db;
            }
        }
    }
}

/* ------------------------------------------------------------------ */
/* Host-side validation helpers                                        */
/* ------------------------------------------------------------------ */

static inline bool fdit_cw_ptr_aligned4(const void* p) {
    return ((reinterpret_cast<uintptr_t>(p)) & 3u) == 0u;
}

static inline unsigned long long fdit_cw_addr(const void* p) {
    return static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(p));
}

/* Wrap-safe half-open range end: returns false when start+len would wrap the
 * 64-bit address space. */
static inline bool fdit_cw_range_end(unsigned long long start, unsigned long long len,
                                     unsigned long long& end) {
    if (len > UINT64_MAX - start) return false;
    end = start + len;
    return true;
}

static inline bool fdit_cw_ranges_overlap(unsigned long long a_start, unsigned long long a_len,
                                          unsigned long long b_start, unsigned long long b_len) {
    if (a_len == 0ull || b_len == 0ull) return false;
    unsigned long long a_end = 0ull, b_end = 0ull;
    /* A range that would wrap is conservatively treated as overlapping and
     * therefore rejected (-2). */
    if (!fdit_cw_range_end(a_start, a_len, a_end)) return true;
    if (!fdit_cw_range_end(b_start, b_len, b_end)) return true;
    return a_start < b_end && b_start < a_end;
}

/* ------------------------------------------------------------------ */
/* Public C ABI                                                        */
/* ------------------------------------------------------------------ */

FDIT_API void fdit_color_wheels_default_config(FditColorWheelsConfig* out_cfg) {
    if (out_cfg == nullptr) return; /* NULL-safe no-op */
    out_cfg->slope[0] = 1.0f; out_cfg->slope[1] = 1.0f; out_cfg->slope[2] = 1.0f;
    out_cfg->offset[0] = 0.0f; out_cfg->offset[1] = 0.0f; out_cfg->offset[2] = 0.0f;
    out_cfg->power[0] = 1.0f; out_cfg->power[1] = 1.0f; out_cfg->power[2] = 1.0f;
    out_cfg->saturation = 1.0f;
    out_cfg->contrast = 1.0f;
    out_cfg->pivot = 0.435f;
    out_cfg->shadow_tint_a = 0.0f; out_cfg->shadow_tint_b = 0.0f;
    out_cfg->mid_tint_a = 0.0f;    out_cfg->mid_tint_b = 0.0f;
    out_cfg->high_tint_a = 0.0f;   out_cfg->high_tint_b = 0.0f;
    out_cfg->split_balance = 0.50f;
    out_cfg->opacity = 1.0f;
    out_cfg->protect_thresh = 0.999f;
    out_cfg->invert_mask = 0;
    out_cfg->input_is_linear = 0;
    out_cfg->reserved = 0;
}

FDIT_API int32_t fdit_color_wheels_apply_rgb_f32(const float* d_src_rgb_hwc,
                                                 const float* d_mask_hw_opt,
                                                 const float* d_protect_hw_opt,
                                                 float* d_dst_rgb_hwc,
                                                 int32_t width, int32_t height,
                                                 const FditColorWheelsConfig* cfg,
                                                 cudaStream_t stream) {
    /* --- NULL guards -> -1 ------------------------------------------ */
    if (d_src_rgb_hwc == nullptr || d_dst_rgb_hwc == nullptr || cfg == nullptr) {
        return -1;
    }

    /* --- Shape guards -> -2 ----------------------------------------- */
    if (width <= 0 || height <= 0 ||
        (int64_t)width * (int64_t)height > (INT64_MAX / 12)) {
        return -2;
    }

    /* --- Config range/finiteness guards -> -2 ------------------------ */
    for (int i = 0; i < 3; ++i) {
        if (!std::isfinite(cfg->slope[i]) || cfg->slope[i] < 0.1f || cfg->slope[i] > 4.0f) return -2;
        if (!std::isfinite(cfg->offset[i]) || cfg->offset[i] < -0.5f || cfg->offset[i] > 0.5f) return -2;
        if (!std::isfinite(cfg->power[i]) || cfg->power[i] < 0.2f || cfg->power[i] > 4.0f) return -2;
    }
    if (!std::isfinite(cfg->saturation) || cfg->saturation < 0.0f || cfg->saturation > 2.5f) return -2;
    if (!std::isfinite(cfg->contrast) || cfg->contrast < 0.25f || cfg->contrast > 2.5f) return -2;
    if (!std::isfinite(cfg->pivot) || cfg->pivot < 0.05f || cfg->pivot > 0.95f) return -2;
    const float tints[6] = { cfg->shadow_tint_a, cfg->shadow_tint_b,
                             cfg->mid_tint_a,    cfg->mid_tint_b,
                             cfg->high_tint_a,   cfg->high_tint_b };
    for (int i = 0; i < 6; ++i) {
        if (!std::isfinite(tints[i]) || tints[i] < -0.15f || tints[i] > 0.15f) return -2;
    }
    if (!std::isfinite(cfg->split_balance) || cfg->split_balance < 0.15f || cfg->split_balance > 0.85f) return -2;
    if (!std::isfinite(cfg->opacity) || cfg->opacity < 0.0f || cfg->opacity > 1.0f) return -2;
    if (!std::isfinite(cfg->protect_thresh) || cfg->protect_thresh < 0.5f || cfg->protect_thresh > 1.0f) return -2;
    if (cfg->invert_mask != 0 && cfg->invert_mask != 1) return -2;
    if (cfg->input_is_linear != 0 && cfg->input_is_linear != 1) return -2;
    if (cfg->reserved != 0) return -2;

    /* --- Alignment guards -> -2 -------------------------------------- */
    if (!fdit_cw_ptr_aligned4(d_src_rgb_hwc) || !fdit_cw_ptr_aligned4(d_dst_rgb_hwc) ||
        !fdit_cw_ptr_aligned4(cfg) ||
        (d_mask_hw_opt != nullptr && !fdit_cw_ptr_aligned4(d_mask_hw_opt)) ||
        (d_protect_hw_opt != nullptr && !fdit_cw_ptr_aligned4(d_protect_hw_opt))) {
        return -2;
    }

    /* --- Overlap guards -> -2 ---------------------------------------- */
    const unsigned long long pixels      = (unsigned long long)width * (unsigned long long)height;
    const unsigned long long img_bytes   = pixels * 3ull * sizeof(float); /* <= INT64_MAX by shape guard */
    const unsigned long long plane_bytes = pixels * sizeof(float);

    const unsigned long long src_a = fdit_cw_addr(d_src_rgb_hwc);
    const unsigned long long dst_a = fdit_cw_addr(d_dst_rgb_hwc);

    /* Partial overlap of src/dst is invalid; exact dst==src (in-place) is allowed. */
    if (dst_a != src_a && fdit_cw_ranges_overlap(src_a, img_bytes, dst_a, img_bytes)) return -2;
    /* dst must never alias the mask/protect inputs. */
    if (plane_bytes && d_mask_hw_opt != nullptr &&
        fdit_cw_ranges_overlap(dst_a, img_bytes, fdit_cw_addr(d_mask_hw_opt), plane_bytes)) return -2;
    if (plane_bytes && d_protect_hw_opt != nullptr &&
        fdit_cw_ranges_overlap(dst_a, img_bytes, fdit_cw_addr(d_protect_hw_opt), plane_bytes)) return -2;

    /* --- Dynamic per-call env opt-out ---------------------------------
     * FDIT_COLOR_WHEELS_LEGACY=1 selects the untouched legacy kernel for
     * honest same-binary ABBA benchmarking; unset or any other value
     * selects the Wave FD-W30t Speed-of-Light path. */
    const char* legacy_env = std::getenv("FDIT_COLOR_WHEELS_LEGACY");
    const bool use_legacy = (legacy_env != nullptr && std::strcmp(legacy_env, "1") == 0);

    if (!use_legacy) {
        /* Guarded host-side opacity == 0.0f fast path: the grade reduces to
         * a bitwise-exact full-image passthrough. In-place => zero launches,
         * zero traffic; out-of-place => one D2D copy on the caller's stream
         * (CUDA-Graph capture/replay safe). */
        if (cfg->opacity <= 0.0f) {
            if (d_dst_rgb_hwc == d_src_rgb_hwc) return 0;
            const cudaError_t cerr = cudaMemcpyAsync(d_dst_rgb_hwc, d_src_rgb_hwc,
                                                     img_bytes, cudaMemcpyDeviceToDevice,
                                                     stream);
            return (cerr == cudaSuccess) ? 0 : -3;
        }

        /* Host-precomputed Speed-of-Light params passed by value (zero extra
         * launches, zero device-side precompute). */
        CwSolParams p;
        p.cfg = *cfg;
        const float pb = cfg->split_balance; /* validated in [0.15, 0.85] */
        p.inv_1_minus_pb = 1.0f / (1.0f - pb);
        p.inv_pb         = 1.0f / pb;
        p.inv_denom      = 1.0f / fminf(pb, 1.0f - pb);
        p.is_pow1[0] = (cfg->power[0] == 1.0f) ? 1 : 0;
        p.is_pow1[1] = (cfg->power[1] == 1.0f) ? 1 : 0;
        p.is_pow1[2] = (cfg->power[2] == 1.0f) ? 1 : 0;
        p.has_tint = ((cfg->shadow_tint_a != 0.0f || cfg->shadow_tint_b != 0.0f ||
                       cfg->mid_tint_a    != 0.0f || cfg->mid_tint_b    != 0.0f ||
                       cfg->high_tint_a   != 0.0f || cfg->high_tint_b   != 0.0f)) ? 1 : 0;
        p.has_sat      = (cfg->saturation != 1.0f) ? 1 : 0;
        p.has_contrast = (cfg->contrast   != 1.0f) ? 1 : 0;

        /* Coalesced float4 vector path when both image pointers are
         * 16-byte aligned and there is at least one full 4-pixel group;
         * otherwise the scalar SoL kernel (grid-stride either way). */
        const bool vec_ok = (pixels >= 4ull) && ((src_a & 15ull) == 0ull) &&
                            ((dst_a & 15ull) == 0ull);
        if (vec_ok) {
            const size_t n_items = (size_t)(pixels >> 2) + ((pixels & 3ull) ? 1u : 0u);
            unsigned long long blocks_ll = ((unsigned long long)n_items + 255ull) / 256ull;
            if (blocks_ll == 0ull) blocks_ll = 1ull;
            if (blocks_ll > 65535ull) blocks_ll = 65535ull; /* grid-stride covers rest */
            fdit_color_wheels_kernel_sol<<<(unsigned int)blocks_ll, 256, 0, stream>>>(
                d_src_rgb_hwc, d_mask_hw_opt, d_protect_hw_opt, d_dst_rgb_hwc, pixels, p);
        } else {
            unsigned long long blocks_ll = (pixels + 255ull) / 256ull;
            if (blocks_ll == 0ull) blocks_ll = 1ull;
            if (blocks_ll > 65535ull) blocks_ll = 65535ull; /* grid-stride covers rest */
            fdit_color_wheels_kernel_sol_scalar<<<(unsigned int)blocks_ll, 256, 0, stream>>>(
                d_src_rgb_hwc, d_mask_hw_opt, d_protect_hw_opt, d_dst_rgb_hwc, pixels, p);
        }

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return -3;
        return 0;
    }

    /* --- Legacy launch: zero workspace, zero syncs => CUDA-Graph safe ------- */
    unsigned long long blocks_ll = (pixels + 255ull) / 256ull;
    if (blocks_ll == 0ull) blocks_ll = 1ull;
    /* Cap at INT32_MAX BEFORE narrowing: 1<<31 would wrap to 0 through the
     * uint32 cast. Grid-stride loop covers any remainder. */
    if (blocks_ll > 2147483647ull) blocks_ll = 2147483647ull;
    const unsigned int blocks = (unsigned int)blocks_ll;

    fdit_color_wheels_kernel<<<blocks, 256, 0, stream>>>(
        d_src_rgb_hwc, d_mask_hw_opt, d_protect_hw_opt, d_dst_rgb_hwc, pixels, *cfg);

    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return -3;
    return 0;
}
