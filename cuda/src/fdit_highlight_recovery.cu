/*
 * Ferrite-DiT Wave FD-W22a — Pure-CUDA Hue-Preserving Highlight Recovery, Shadow Lift & Split-Toning
 * (fdit_highlight_recovery).
 *
 * Zero cudaMalloc / cudaFree / cudaDeviceSynchronize in the hot path: 100% CUDA-Graph capture safe.
 * ALL trigonometry (cos/sin of shadow_hue_deg & highlight_hue_deg) is hoisted to the HOST and passed as
 * scalar float kernel args so ptxas reports 0 bytes stack frame / 0 spills on sm_80 and sm_120 — there is
 * no sinf/cosf anywhere in device code. Exact Bjorn Ottosson OKLab matrices are inlined as float literals
 * inside static __device__ helpers. Grid-stride kernel, block=256, size_t pixel indexing, zero workspace.
 */

#include "fdit_highlight_recovery.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

/* ================================================================== */
/* Internal host helpers (static — never exported; nm -g shows ONLY    */
/* the two FDIT_API entry points below).                               */
/* ================================================================== */

static inline int fdit_hr_is_aligned4(const void* p) {
    return ((reinterpret_cast<uintptr_t>(p)) & 3u) == 0u;
}

/* Wrap-safe interval intersection test on raw byte ranges. Any wrap around the address space is
 * treated conservatively as an overlap so mis-sized views can never sneak past validation. */
static inline int fdit_hr_ranges_intersect(const void* a, size_t ab, const void* b, size_t bb) {
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
    const uintptr_t a1 = a0 + ab;
    const uintptr_t b1 = b0 + bb;
    if (a1 < a0 || b1 < b0) return 1; /* uintptr wrap -> reject conservatively */
    return (a0 < b1) && (b0 < a1);
}

static int fdit_hr_validate_cfg(const FditHighlightRecoveryConfig* c) {
    if (!isfinite(c->highlight_compress) || c->highlight_compress < 0.0f || c->highlight_compress > 1.0f) return -2;
    if (!isfinite(c->highlight_pivot) || c->highlight_pivot < 0.5f || c->highlight_pivot > 0.95f) return -2;
    if (!isfinite(c->rolloff_knee) || c->rolloff_knee < 0.05f || c->rolloff_knee > 0.5f) return -2;
    if (!isfinite(c->shadow_lift) || c->shadow_lift < -0.5f || c->shadow_lift > 0.5f) return -2;
    if (!isfinite(c->shadow_pivot) || c->shadow_pivot < 0.05f || c->shadow_pivot > 0.45f) return -2;
    if (!isfinite(c->shadow_hue_deg)) return -2;   /* any finite magnitude wraps through cos/sin */
    if (!isfinite(c->shadow_sat) || c->shadow_sat < 0.0f || c->shadow_sat > 1.0f) return -2;
    if (!isfinite(c->highlight_hue_deg)) return -2;
    if (!isfinite(c->highlight_sat) || c->highlight_sat < 0.0f || c->highlight_sat > 1.0f) return -2;
    if (!isfinite(c->split_balance) || c->split_balance < -1.0f || c->split_balance > 1.0f) return -2;
    if (!isfinite(c->opacity) || c->opacity < 0.0f || c->opacity > 1.0f) return -2;
    if (c->is_linear != 0 && c->is_linear != 1) return -2;
    if (c->invert_mask != 0 && c->invert_mask != 1) return -2;
    if (c->reserved[0] != 0 || c->reserved[1] != 0 || c->reserved[2] != 0) return -2;
    return 0;
}

/* ================================================================== */
/* Device-side helpers — exact Bjorn Ottosson coefficients, all static */
/* (internal linkage), inlined float literals only, ZERO trigonometry. */
/* ================================================================== */

/* OKLab chroma injection scale constant (shared verbatim with the CPU reference test). */
static constexpr float kFditHrChromaScale = 0.25f;

static __device__ __forceinline__ float fdit_hr_cbrt(float x) { return cbrtf(x); }

static __device__ __forceinline__ float fdit_hr_srgb_to_lin(float u) {
    u = fmaxf(u, 0.0f);
    if (u <= 0.04045f) return u / 12.92f;
    return powf((u + 0.055f) / 1.055f, 2.4f);
}

static __device__ __forceinline__ float fdit_hr_lin_to_srgb(float u) {
    u = fmaxf(u, 0.0f);
    if (u <= 0.0031308f) return 12.92f * u;
    return 1.055f * powf(u, 1.0f / 2.4f) - 0.055f;
}

/* clamp01 smoothstep helper (CUDA has no device smoothstep builtin). All call sites guarantee edge1>edge0. */
static __device__ __forceinline__ float fdit_hr_smoothstep(float edge0, float edge1, float x) {
    float t = fminf(fmaxf((x - edge0) / (edge1 - edge0), 0.0f), 1.0f); /* clamp01 */
    return t * t * (3.0f - 2.0f * t);
}

/* linear sRGB -> OKLab (L,a,b). Neutral white maps to L=1, a=0, b=0 exactly-ish in FP32. */
static __device__ __forceinline__ void fdit_hr_rgb_to_oklab(float r, float g, float b, float& L, float& a, float& bb) {
    float l = 0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b;
    float m = 0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b;
    float s = 0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b;
    float lc = fdit_hr_cbrt(l), mc = fdit_hr_cbrt(m), sc = fdit_hr_cbrt(s);
    L = 0.2104542553f * lc + 0.7936177850f * mc - 0.0040720468f * sc;
    a = 1.9779984951f * lc - 2.4285922050f * mc + 0.4505937099f * sc;
    bb = 0.0259040371f * lc + 0.7827717662f * mc - 0.8086757660f * sc;
}

/* OKLab -> linear sRGB (r,g,b). M2 Inv l_ coeff is exactly 0.3963377774f (Ottosson pitfall row). */
static __device__ __forceinline__ void fdit_hr_oklab_to_rgb(float L, float a, float bb, float& r, float& g, float& bl) {
    float lc = L + 0.3963377774f * a + 0.2158037573f * bb;
    float mc = L - 0.1055613458f * a - 0.0638541728f * bb;
    float sc = L - 0.0894841775f * a - 1.2914855480f * bb;
    float l = lc * lc * lc, m = mc * mc * mc, s = sc * sc * sc;
    r = +4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s;
    g = -1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s;
    bl = -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s;
}

static __device__ __forceinline__ int fdit_hr_rgb_in_gamut(float r, float g, float b) {
    return isfinite(r) && isfinite(g) && isfinite(b) && r >= -1e-6f && g >= -1e-6f && b >= -1e-6f &&
           r <= 1.0f + 1e-6f && g <= 1.0f + 1e-6f && b <= 1.0f + 1e-6f;
}

/* Fixed-L chroma gamut bisection: shrink (a,b) toward neutral until linear RGB lands in [−1e-6, 1+1e-6].
 * 22 iterations are required for <3e-5 parity (8–18 leave residual FP32/FP64 drift); lo=neutral black side is always in gamut. */
static __device__ __forceinline__ void fdit_hr_binary_clamp_chroma(float& L, float& a, float& bb) {
    float r, g, b;
    fdit_hr_oklab_to_rgb(L, a, bb, r, g, b);
    if (fdit_hr_rgb_in_gamut(r, g, b)) return;
    float lo = 0.0f, hi = 1.0f; /* lo always in gamut (neutral); hi known out of gamut */
    for (int i = 0; i < 22; ++i) {
        float mid = 0.5f * (lo + hi);
        fdit_hr_oklab_to_rgb(L, a * mid, bb * mid, r, g, b);
        if (fdit_hr_rgb_in_gamut(r, g, b)) lo = mid; else hi = mid;
    }
    a *= lo; bb *= lo;
}

/* ================================================================== */
/* Kernel — file scope, static linkage, zero stack trigonometry.       */
/* src/dst intentionally NOT __restrict__: full in-place dst==src      */
/* identity is allowed (pixel-wise pass). mask overlap is rejected on  */
/* the host with a uintptr wrap-safe check before launch.              */
/* ================================================================== */

static __global__ void fdit_highlight_recovery_kernel(const float* src, float* dst, const float* __restrict__ mask,
                                                      size_t npix, FditHighlightRecoveryConfig cfg,
                                                      float cos_sh, float sin_sh, float cos_hl, float sin_hl) {
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    /* Neutral fast-path predicate: opacity<=0 OR every effect knob idle -> exact bit copy. */
    const bool neutral_cfg = (cfg.opacity <= 0.0f) ||
                             (cfg.highlight_compress <= 0.0f && cfg.shadow_lift == 0.0f &&
                              cfg.shadow_sat == 0.0f && cfg.highlight_sat == 0.0f);

    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < npix; i += stride) {
        const size_t o = i * 3;

        /* (a) Mask sanitization: non-finite counts as 0.0f; optional invert; NULL mask == full strength. */
        float m_s = 1.0f;
        if (mask != nullptr) {
            const float mr = mask[i];
            m_s = isfinite(mr) ? fminf(fmaxf(mr, 0.0f), 1.0f) : 0.0f;
        }
        const float m_eff = cfg.invert_mask ? (1.0f - m_s) : m_s;

        /* (b) Exact 0-ULP fast paths: opacity==0 / neutral config / fully gated-out pixel. Bit copy via
         *     3x uint32_t guarded by dst!=src so in-place usage never reads stale writes. */
        if (neutral_cfg || m_eff <= 0.0f) {
            if (dst != src) {
                const uint32_t* su = reinterpret_cast<const uint32_t*>(src + o);
                uint32_t* du = reinterpret_cast<uint32_t*>(dst + o);
                du[0] = su[0]; du[1] = su[1]; du[2] = su[2];
            }
            continue;
        }

        /* (c) Sanitize source to finite [0,1] in BOTH modes (safe on 3e38f / NaN / Inf inputs). */
        const float orig_r = src[o + 0], orig_g = src[o + 1], orig_b = src[o + 2];
        float r = isfinite(orig_r) ? fminf(fmaxf(orig_r, 0.0f), 1.0f) : 0.0f;
        float g = isfinite(orig_g) ? fminf(fmaxf(orig_g, 0.0f), 1.0f) : 0.0f;
        float b = isfinite(orig_b) ? fminf(fmaxf(orig_b, 0.0f), 1.0f) : 0.0f;
        const float sr = r, sg = g, sb = b; /* sanitized [0,1] originals for the opacity blend (NaN*inv_op wipes nothing) */

        if (!cfg.is_linear) {
            r = fdit_hr_srgb_to_lin(r); g = fdit_hr_srgb_to_lin(g); b = fdit_hr_srgb_to_lin(b);
        }

        /* Rec.709 luma of the sanitized linear color; Y0 kept for the hue-preserving scale denominator. */
        const float Y0 = 0.2126f * r + 0.7152f * g + 0.0722f * b;
        float Y = Y0;

        /* (d) Smooth multiplicative shadow toe lift: quadratic bump vanishes at the deep black anchor
         *     (Y=0) and at shadow_pivot, so blacks stay anchored and mids are untouched. */
        if (cfg.shadow_lift != 0.0f && Y < cfg.shadow_pivot) {
            const float t = fminf(fmaxf(Y / cfg.shadow_pivot, 0.0f), 1.0f);
            const float bump = 4.0f * t * (1.0f - t); /* zero at both ends, peak 1 at t=0.5 */
            Y *= 1.0f + cfg.shadow_lift * bump * m_eff;
            Y = fminf(fmaxf(Y, 0.0f), 1.0f);
        }

        /* (e) Hue-preserving rational-shoulder highlight compression above highlight_pivot: the excess
         *     over pivot maps through u/(1+u) (C1 at the pivot, asymptote -> pivot+span=1) and the result
         *     is applied as a UNIFORM RGB scale by compressed_L/orig_L, so specular skin/fabric never
         *     shifts hue and channels can only shrink (never clip upward). Soft-knee engage ramp spans
         *     [pivot, pivot+rolloff_knee]. */
        if (cfg.highlight_compress > 0.0f && Y > cfg.highlight_pivot) {
            const float knee_hi = fminf(cfg.highlight_pivot + cfg.rolloff_knee, 1.0f); /* > pivot always */
            const float w_eng = fdit_hr_smoothstep(cfg.highlight_pivot, knee_hi, Y);
            const float span = 1.0f - cfg.highlight_pivot;
            const float u = (Y - cfg.highlight_pivot) / span;
            const float y_shoulder = cfg.highlight_pivot + span * (u / (1.0f + u));
            Y += (y_shoulder - Y) * cfg.highlight_compress * w_eng * m_eff; /* blend factor in [0,1], y_sh<=Y */
        }

        /* (f) Uniform hue-preserving rescale of all three channels to the remapped luma. All transforms
         *     above are multiplicative or shrink-toward-shoulder, so s stays in (0, ~1.5]; the [0,4] clamp
         *     is a pure safety net mirrored by the CPU reference. */
        float s = Y / fmaxf(Y0, 1e-6f);
        s = fminf(fmaxf(s, 0.0f), 4.0f);
        r *= s; g *= s; b *= s;

        float rr, gg, bb2;
        if (cfg.shadow_sat > 0.0f || cfg.highlight_sat > 0.0f) {
            /* (g) Perceptual OKLab split-toning: inject chroma along host-precomputed hue vectors with
             *     smooth shadow/highlight region weights biased by split_balance, then fixed-L gamut map. */
            float L, a_c, b_c;
            fdit_hr_rgb_to_oklab(r, g, b, L, a_c, b_c);

            const float lo_s = fmaxf(cfg.shadow_pivot - cfg.rolloff_knee, 0.0f);
            const float hi_s = fminf(cfg.shadow_pivot + cfg.rolloff_knee, 1.0f); /* lo_s < hi_s guaranteed */
            const float lo_h = fmaxf(cfg.highlight_pivot - cfg.rolloff_knee, 0.0f);
            const float hi_h = fminf(cfg.highlight_pivot + cfg.rolloff_knee, 1.0f); /* lo_h < hi_h guaranteed */
            float ws = 1.0f - fdit_hr_smoothstep(lo_s, hi_s, Y); /* full tint in deep shadows -> 0 above band */
            float wh = fdit_hr_smoothstep(lo_h, hi_h, Y);        /* full tint in highlights -> 0 below band */
            ws *= 1.0f - 0.5f * cfg.split_balance;               /* balance in [-1,1] -> factors in [0.5,1.5] */
            wh *= 1.0f + 0.5f * cfg.split_balance;

            const float amp_a = kFditHrChromaScale * m_eff *
                                (cfg.shadow_sat * ws * cos_sh + cfg.highlight_sat * wh * cos_hl);
            const float amp_b = kFditHrChromaScale * m_eff *
                                (cfg.shadow_sat * ws * sin_sh + cfg.highlight_sat * wh * sin_hl);
            a_c += amp_a;
            b_c += amp_b;

            fdit_hr_binary_clamp_chroma(L, a_c, b_c); /* 22-iter fixed-L chroma bisection */
            fdit_hr_oklab_to_rgb(L, a_c, b_c, rr, gg, bb2);
        } else {
            rr = r; gg = g; bb2 = b; /* tone-mapped linear RGB straight through (no Lab round-trip) */
        }

        if (!cfg.is_linear) {
            rr = fdit_hr_lin_to_srgb(rr); gg = fdit_hr_lin_to_srgb(gg); bb2 = fdit_hr_lin_to_srgb(bb2);
        }

        /* (h) Global opacity blend against the sanitized original in output color space; finite [0,1] store. */
        const float op = cfg.opacity;
        const float inv_op = 1.0f - op;
        dst[o + 0] = isfinite(sr * inv_op + rr * op) ? fminf(fmaxf(sr * inv_op + rr * op, 0.0f), 1.0f) : 0.0f;
        dst[o + 1] = isfinite(sg * inv_op + gg * op) ? fminf(fmaxf(sg * inv_op + gg * op, 0.0f), 1.0f) : 0.0f;
        dst[o + 2] = isfinite(sb * inv_op + bb2 * op) ? fminf(fmaxf(sb * inv_op + bb2 * op, 0.0f), 1.0f) : 0.0f;
    }
}

/* ================================================================== */
/* Public API — the ONLY two non-static symbols in this translation unit. */
/* ================================================================== */

FDIT_API void fdit_highlight_recovery_default_config(FditHighlightRecoveryConfig* out_cfg) {
    if (!out_cfg) return;
    out_cfg->highlight_compress = 0.65f;
    out_cfg->highlight_pivot = 0.72f;
    out_cfg->rolloff_knee = 0.18f;
    out_cfg->shadow_lift = 0.12f;
    out_cfg->shadow_pivot = 0.28f;
    out_cfg->shadow_hue_deg = 45.0f;   /* warm amber shadow tint */
    out_cfg->shadow_sat = 0.18f;
    out_cfg->highlight_hue_deg = 265.0f; /* cool blue highlight tint */
    out_cfg->highlight_sat = 0.14f;
    out_cfg->split_balance = 0.0f;
    out_cfg->opacity = 1.0f;
    out_cfg->is_linear = 0;
    out_cfg->invert_mask = 0;
    out_cfg->reserved[0] = 0;
    out_cfg->reserved[1] = 0;
    out_cfg->reserved[2] = 0;
}

FDIT_API int32_t fdit_highlight_recovery_apply_f32(const float* src, float* dst, const float* mask,
                                                   int width, int height,
                                                   const FditHighlightRecoveryConfig* cfg, cudaStream_t stream) {
    if (!src || !dst || !cfg) return -1;
    if (width <= 0 || height <= 0) return -2;

    const int64_t npix_i64 = static_cast<int64_t>(width) * static_cast<int64_t>(height);
    if (npix_i64 <= 0 || npix_i64 > (int64_t(1) << 34)) return -2; /* overflow guard */
    const size_t npix = static_cast<size_t>(npix_i64);

    if (!fdit_hr_is_aligned4(src) || !fdit_hr_is_aligned4(dst)) return -2;
    if (mask && !fdit_hr_is_aligned4(mask)) return -2;

    /* Byte counts ALWAYS multiplied by sizeof(float); mask channel is single-per-pixel. */
    const size_t rgb_bytes = npix * sizeof(float) * 3u;
    const size_t mask_bytes = npix * sizeof(float);

    /* Overlap policy: full dst==src identity is allowed (in-place pixel-wise pass); ANY intersection
     * involving the mask buffer (including full identity views) and any partial src/dst intersection is
     * rejected with the uintptr wrap-safe test. */
    if (mask) {
        if (fdit_hr_ranges_intersect(mask, mask_bytes, src, rgb_bytes)) return -2;
        if (fdit_hr_ranges_intersect(mask, mask_bytes, dst, rgb_bytes)) return -2;
    }
    if (!(src == dst) && fdit_hr_ranges_intersect(src, rgb_bytes, dst, rgb_bytes)) return -2;

    if (fdit_hr_validate_cfg(cfg) != 0) return -2;

    /* Hoist ALL trigonometry to the host: kernel receives cos/sin as scalar floats only (STACK:0). */
    const float sh_rad = cfg->shadow_hue_deg * 0.017453292519943295f; /* pi/180 */
    const float hl_rad = cfg->highlight_hue_deg * 0.017453292519943295f;
    const float cos_sh = cosf(sh_rad), sin_sh = sinf(sh_rad);
    const float cos_hl = cosf(hl_rad), sin_hl = sinf(hl_rad);

    const int block = 256;
    int64_t blocks_i64 = (npix_i64 + block - 1) / block;
    if (blocks_i64 > 8192) blocks_i64 = 8192; /* grid-stride loop covers the remainder; cap << INT32_MAX */
    if (blocks_i64 < 1) blocks_i64 = 1;

    fdit_highlight_recovery_kernel<<<static_cast<int>(blocks_i64), block, 0, stream>>>(
        src, dst, mask, npix, *cfg, cos_sh, sin_sh, cos_hl, sin_hl);

    const cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : -3;
}
