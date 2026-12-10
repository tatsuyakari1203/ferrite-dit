/*
 * Ferrite-DiT Wave FD-W19b — Pure-CUDA Photoshop/CaptureOne-Grade Non-Destructive Masked Layer
 * Compositor (fdit_layer_stack).
 *
 * Single-pass grid-stride kernel over W*H pixels: ten industry-standard blend modes, dual-split
 * Blend-If smooth-luma feathering on BOTH layers (Rec.709 sRGB luminance), continuous mask inversion
 * + gamma feathering, protect-map lock and an exact 0-ULP zero-weight / protect fast path that copies
 * the sanitized base RGB triple bit-for-bit. Bjorn Ottosson exact OKLab matrices inline for LUMINOSITY
 * (mode 8) and COLOR (mode 9) with gamut clamp. Zero internal cudaMalloc / cudaFree / cudaMemcpy /
 * cudaDeviceSynchronize -> 100% CUDA-Graph capture safe. All kernels are `static __global__` at file
 * scope outside any anonymous namespace and all host helpers are `static` so nm exports only the two
 * FDIT_API C symbols; no local arrays / trig -> STACK:0 LOCAL:0 on sm_80 and sm_120. No __restrict__
 * on base/dst because exact in-place dst == base is allowed. Error codes (house style): NULL required
 * pointer -> -1; bad dims/overflow/invalid or non-finite cfg/misalignment/partial overlap -> -2;
 * CUDA launch error -> -3. Non-finite inputs are sanitized fail-closed (isfinite -> clamp [0,1],
 * non-finite -> 0.0f) so outputs are always finite.
 *
 * Wave FD-W31j Speed-of-Light overlay: FDIT_LAYER_STACK_LEGACY is read on EVERY call (never cached);
 * exactly "1" runs the untouched legacy fdit_layer_composite_kernel verbatim for honest ABBA
 * benchmarking, any other value (including unset) runs the SoL path: a dedicated ultra-lean
 * opacity==0 sanitize kernel (reads ONLY base_rgb) plus a mode-specialized templated kernel
 * fdit_layer_composite_sol_kernel<int kMode, bool kLinear> with sparse-mask / Blend-If early bypass
 * BEFORE reading top_rgb, host-precomputed Blend-If activity flags and inverse ramp widths, MUFU
 * __expf/__logf/__powf/sqrtf intrinsics for the OKLab sRGB transfer + Halley-refined cbrt, __ldg on
 * read-only top/mask/protect and a full-coverage 65535-capped grid-stride launch. Fail-closed
 * sanitization is preserved on every protect/zero-weight/opacity==0 path and redundant in-place
 * stores are skipped only when dst == base and every raw channel already equals its sanitized value
 * (raw NaN != sanitized 0.0f, so NaN always writes).
 */

#include "fdit_layer_stack.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <math.h>
#include <stdint.h>

/* ================================================================== */
/* Small shared helpers (file scope, internal linkage).               */
/* ================================================================== */

static inline bool ls_ptr_aligned4(const void* p) {
    return ((uintptr_t)p & (uintptr_t)3u) == 0u;
}

static inline uintptr_t ls_range_end(uintptr_t base, size_t n) {
    uintptr_t e = base + n;
    if (e < base) e = ~(uintptr_t)0;   /* saturate on wrap: wrap-free ranges */
    return e;
}

static inline bool ls_overlap(const void* pa, size_t na, const void* pb, size_t nb) {
    const uintptr_t a = (uintptr_t)pa, b = (uintptr_t)pb;
    return a < ls_range_end(b, nb) && b < ls_range_end(a, na);
}

static inline unsigned ls_grid(int64_t n) {
    int64_t g = (n + 255) / 256;
    return g < 4096 ? (unsigned)g : 4096u;         /* grid <= 4096 per house contract */
}

static inline bool ls_host_finite(float v) { return std::isfinite(v); }

/* ================================================================== */
/* Device helpers.                                                     */
/* ================================================================== */

/* Sanitize: finite -> clamp [0,1]; non-finite -> 0.0f (fail-closed). */
static __device__ __forceinline__ float ls_fin01(float v) {
    if (!isfinite(v)) return 0.0f;
    return fminf(fmaxf(v, 0.0f), 1.0f);
}

/* Rec.709 sRGB luminance on sanitized [0,1] channels. */
static __device__ __forceinline__ float ls_luma709(float r, float g, float b) {
    return 0.2126f * r + 0.7152f * g + 0.0722f * b;
}

static __device__ __forceinline__ float ls_smoothstep(float lo, float hi, float x) {
    float t = (x - lo) / (hi - lo);
    t = fminf(fmaxf(t, 0.0f), 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

/* Blend-If black-split weight: smooth ramp when hi > lo else step at lo. */
static __device__ __forceinline__ float ls_wblk(float y, float lo, float hi) {
    return (hi > lo) ? ls_smoothstep(lo, hi, y) : (y >= lo ? 1.0f : 0.0f);
}

/* Blend-If white-split weight: mirrored ramp at hi. */
static __device__ __forceinline__ float ls_wwht(float y, float lo, float hi) {
    return (hi > lo) ? (1.0f - ls_smoothstep(lo, hi, y)) : (y <= hi ? 1.0f : 0.0f);
}

/* sRGB <-> linear transfer functions for OKLab modes when input_is_linear == 0 (IEC 61966-2-1). */
static __device__ __forceinline__ float ls_srgb_to_lin(float v) {
    return (v <= 0.04045f) ? v / 12.92f : powf((v + 0.055f) / 1.055f, 2.4f);
}

static __device__ __forceinline__ float ls_lin_to_srgb(float v) {
    v = fminf(fmaxf(v, 0.0f), 1.0f);
    return (v <= 0.0031308f) ? 12.92f * v : 1.055f * powf(v, 1.0f / 2.4f) - 0.055f;
}

/* Bjorn Ottosson exact OKLab forward (FP32 device form, inline scalar literals). */
static __device__ __forceinline__ void ls_oklab_fwd(float r, float g, float b,
                                                    float& L, float& A, float& Bc) {
    const float l = 0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b;
    const float m = 0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b;
    const float s = 0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b;
    const float lc = cbrtf(l), mc = cbrtf(m), sc = cbrtf(s);
    L  = 0.2104542553f * lc + 0.7936177850f * mc - 0.0040720468f * sc;
    A  = 1.9779984951f * lc - 2.4285922050f * mc + 0.4505937099f * sc;
    Bc = 0.0259040371f * lc + 0.7827717662f * mc - 0.8086757660f * sc;
}

/* Bjorn Ottosson exact OKLab inverse with gamut clamp to [0,1]. */
static __device__ __forceinline__ void ls_oklab_inv_clamp(float L, float A, float Bc,
                                                          float& r, float& g, float& b) {
    const float lc = L + 0.3963377774f * A + 0.2158037573f * Bc;
    const float mc = L - 0.1055613458f * A - 0.0638541728f * Bc;
    const float sc = L - 0.0894841775f * A - 1.2914855480f * Bc;
    const float l = lc * lc * lc, m = mc * mc * mc, s = sc * sc * sc;
    r =  4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s;
    g = -1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s;
    b = -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s;
    r = fminf(fmaxf(r, 0.0f), 1.0f);   /* gamut clamp */
    g = fminf(fmaxf(g, 0.0f), 1.0f);
    b = fminf(fmaxf(b, 0.0f), 1.0f);
}

/* Per-mode blend of sanitized base (b*) and top (t*) channels into out refs (no local arrays). */
static __device__ void ls_blend_rgb(int32_t mode, int input_is_linear,
                                    float br, float bg, float bb,
                                    float tr, float tg, float tb,
                                    float& orr, float& ogg, float& obb) {
    switch (mode) {
    case FDIT_BLEND_NORMAL:
        orr = tr; ogg = tg; obb = tb;
        break;
    case FDIT_BLEND_MULTIPLY:
        orr = br * tr; ogg = bg * tg; obb = bb * tb;
        break;
    case FDIT_BLEND_SCREEN:
        orr = br + tr - br * tr; ogg = bg + tg - bg * tg; obb = bb + tb - bb * tb;
        break;
    case FDIT_BLEND_OVERLAY: {
        const float fr = (br < 0.5f) ? 2.0f * br * tr : 1.0f - 2.0f * (1.0f - br) * (1.0f - tr);
        const float fg = (bg < 0.5f) ? 2.0f * bg * tg : 1.0f - 2.0f * (1.0f - bg) * (1.0f - tg);
        const float fb = (bb < 0.5f) ? 2.0f * bb * tb : 1.0f - 2.0f * (1.0f - bb) * (1.0f - tb);
        orr = fr; ogg = fg; obb = fb;
        break;
    }
    case FDIT_BLEND_SOFT_LIGHT: {   /* W3C Pegtop/SVG formula */
        const float kr = 2.0f * tr - 1.0f, kg = 2.0f * tg - 1.0f, kb = 2.0f * tb - 1.0f;
        orr = (tr <= 0.5f) ? br + kr * br * (1.0f - br)
                           : br + kr * (sqrtf(br) - br);
        ogg = (tg <= 0.5f) ? bg + kg * bg * (1.0f - bg)
                           : bg + kg * (sqrtf(bg) - bg);
        obb = (tb <= 0.5f) ? bb + kb * bb * (1.0f - bb)
                           : bb + kb * (sqrtf(bb) - bb);
        break;
    }
    case FDIT_BLEND_HARD_LIGHT: {
        const float fr = (tr < 0.5f) ? 2.0f * br * tr : 1.0f - 2.0f * (1.0f - br) * (1.0f - tr);
        const float fg = (tg < 0.5f) ? 2.0f * bg * tg : 1.0f - 2.0f * (1.0f - bg) * (1.0f - tg);
        const float fb = (tb < 0.5f) ? 2.0f * bb * tb : 1.0f - 2.0f * (1.0f - bb) * (1.0f - tb);
        orr = fr; ogg = fg; obb = fb;
        break;
    }
    case FDIT_BLEND_LINEAR_LIGHT:
        orr = fminf(fmaxf(br + 2.0f * tr - 1.0f, 0.0f), 1.0f);
        ogg = fminf(fmaxf(bg + 2.0f * tg - 1.0f, 0.0f), 1.0f);
        obb = fminf(fmaxf(bb + 2.0f * tb - 1.0f, 0.0f), 1.0f);
        break;
    case FDIT_BLEND_COLOR_DODGE:
        orr = (tr >= 1.0f) ? ((br > 0.0f) ? 1.0f : 0.0f) : fminf(fmaxf(br / (1.0f - tr), 0.0f), 1.0f);
        ogg = (tg >= 1.0f) ? ((bg > 0.0f) ? 1.0f : 0.0f) : fminf(fmaxf(bg / (1.0f - tg), 0.0f), 1.0f);
        obb = (tb >= 1.0f) ? ((bb > 0.0f) ? 1.0f : 0.0f) : fminf(fmaxf(bb / (1.0f - tb), 0.0f), 1.0f);
        break;
    case FDIT_BLEND_LUMINOSITY: {   /* OKLab L-transfer preserving base a,b with gamut clamp */
        if (!input_is_linear) {     /* sRGB inputs decoded to linear for the OKLab math */
            br = ls_srgb_to_lin(br); bg = ls_srgb_to_lin(bg); bb = ls_srgb_to_lin(bb);
            tr = ls_srgb_to_lin(tr); tg = ls_srgb_to_lin(tg); tb = ls_srgb_to_lin(tb);
        }
        float Lt, At, Bt, Lb, Ab, Bb;
        ls_oklab_fwd(tr, tg, tb, Lt, At, Bt);
        ls_oklab_fwd(br, bg, bb, Lb, Ab, Bb);
        ls_oklab_inv_clamp(Lt, Ab, Bb, orr, ogg, obb);
        if (!input_is_linear) {     /* re-encode the gamut-clamped linear result to sRGB */
            orr = ls_lin_to_srgb(orr); ogg = ls_lin_to_srgb(ogg); obb = ls_lin_to_srgb(obb);
        }
        break;
    }
    case FDIT_BLEND_COLOR: {        /* OKLab a,b-transfer preserving base L with gamut clamp */
        if (!input_is_linear) {     /* sRGB inputs decoded to linear for the OKLab math */
            br = ls_srgb_to_lin(br); bg = ls_srgb_to_lin(bg); bb = ls_srgb_to_lin(bb);
            tr = ls_srgb_to_lin(tr); tg = ls_srgb_to_lin(tg); tb = ls_srgb_to_lin(tb);
        }
        float Lt, At, Bt, Lb, Ab, Bb;
        ls_oklab_fwd(tr, tg, tb, Lt, At, Bt);
        ls_oklab_fwd(br, bg, bb, Lb, Ab, Bb);
        ls_oklab_inv_clamp(Lb, At, Bt, orr, ogg, obb);
        if (!input_is_linear) {     /* re-encode the gamut-clamped linear result to sRGB */
            orr = ls_lin_to_srgb(orr); ogg = ls_lin_to_srgb(ogg); obb = ls_lin_to_srgb(obb);
        }
        break;
    }
    default:                        /* unreachable after host validation */
        orr = tr; ogg = tg; obb = tb;
        break;
    }
}

/* ================================================================== */
/* Main composite kernel (grid-stride, file scope, internal linkage). */
/* ================================================================== */

static __global__ void fdit_layer_composite_kernel(const float* base_rgb, const float* top_rgb,
                                                   const float* mask_opt, const float* protect_opt,
                                                   float* dst_rgb, int64_t n_pixels,
                                                   FditLayerCompositeConfig cfg) {
    const int64_t stride = (int64_t)blockDim.x * gridDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n_pixels; i += stride) {
        const int64_t o = i * 3;

        /* Protect-map lock: exact sanitized base bits on the fast path (no blend math). */
        if (protect_opt != nullptr) {
            const float p = ls_fin01(protect_opt[i]);
            if (p >= cfg.protect_thresh) {
                dst_rgb[o]     = ls_fin01(base_rgb[o]);
                dst_rgb[o + 1] = ls_fin01(base_rgb[o + 1]);
                dst_rgb[o + 2] = ls_fin01(base_rgb[o + 2]);
                continue;
            }
        }

        /* Continuous mask weight with optional inversion and gamma feathering. */
        float m = (mask_opt != nullptr) ? ls_fin01(mask_opt[i]) : 1.0f;
        if (cfg.invert_mask) m = 1.0f - m;
        if (cfg.mask_feather_gamma != 1.0f) m = powf(m, cfg.mask_feather_gamma);

        /* Dual-split Blend-If smooth-luma feathering on both layers (Rec.709 luminance). */
        const float br = ls_fin01(base_rgb[o]),     bg = ls_fin01(base_rgb[o + 1]), bb = ls_fin01(base_rgb[o + 2]);
        const float tr = ls_fin01(top_rgb[o]),      tg = ls_fin01(top_rgb[o + 1]),  tb = ls_fin01(top_rgb[o + 2]);
        const float y_top = ls_luma709(tr, tg, tb);
        const float y_base = ls_luma709(br, bg, bb);
        const float w_top   = ls_wblk(y_top, cfg.this_blk_lo, cfg.this_blk_hi) *
                              ls_wwht(y_top, cfg.this_wht_lo, cfg.this_wht_hi);
        const float w_under = ls_wblk(y_base, cfg.under_blk_lo, cfg.under_blk_hi) *
                              ls_wwht(y_base, cfg.under_wht_lo, cfg.under_wht_hi);

        /* Effective weight; w <= 0 -> exact sanitized base bits (0-ULP invariance). */
        float w = cfg.opacity * m * w_top * w_under;
        if (!(w > 0.0f)) {                    /* also catches NaN defensively */
            dst_rgb[o]     = br;              /* already sanitized+clamped -> bit-exact for finite inputs */
            dst_rgb[o + 1] = bg;
            dst_rgb[o + 2] = bb;
            continue;
        }
        w = fminf(w, 1.0f);

        float rr, rg_, rb_;
        ls_blend_rgb(cfg.blend_mode, cfg.input_is_linear, br, bg, bb, tr, tg, tb, rr, rg_, rb_);

        dst_rgb[o]     = fminf(fmaxf(br * (1.0f - w) + rr * w, 0.0f), 1.0f);
        dst_rgb[o + 1] = fminf(fmaxf(bg * (1.0f - w) + rg_ * w, 0.0f), 1.0f);
        dst_rgb[o + 2] = fminf(fmaxf(bb * (1.0f - w) + rb_ * w, 0.0f), 1.0f);
    }
}

/* ================================================================== */
/* Wave FD-W31j Speed-of-Light device helpers (MUFU intrinsics).       */
/* ================================================================== */

/* Split-exponent sRGB decode with the IEC 61966-2-1 linear segment kept exact:
 * v <= 0.04045 -> v/12.92; else u^2.4 == u*u*__expf(0.4*__logf(u)) with u = (v+0.055)/1.055.
 * v is pre-sanitized to [0,1] so u stays in [0.0522..., 1]: __logf never sees 0 or a negative. */
static __device__ __forceinline__ float ls_srgb_to_lin_sol(float v) {
    if (v <= 0.04045f) return v * (1.0f / 12.92f);
    const float u = (v + 0.055f) * (1.0f / 1.055f);
    return u * u * __expf(0.4f * __logf(u));
}

/* MUFU linear->sRGB encode: v^(1/2.4) == sqrtf(v) * v^(-1/12) via MUFU exp/log (v > 0 here). */
static __device__ __forceinline__ float ls_lin_to_srgb_sol(float v) {
    v = fminf(fmaxf(v, 0.0f), 1.0f);
    if (v <= 0.0031308f) return 12.92f * v;
    return 1.055f * sqrtf(v) * __expf((-1.0f / 12.0f) * __logf(v)) - 0.055f;
}

/* Halley-refined cube root for ax >= 0: MUFU exp/log seed + one Halley step y*(y^3+2a)/(2y^3+a).
 * !(ax > 0) fail-closed to 0 handles +-0 and NaN safely; the denominator stays > 0 for ax > 0. */
static __device__ __forceinline__ float ls_cbrt_sol(float ax) {
    if (!(ax > 0.0f)) return 0.0f;
    const float y = __expf(__logf(ax) * (1.0f / 3.0f));
    const float y3 = y * y * y;
    return y * (y3 + 2.0f * ax) / (2.0f * y3 + ax);
}

/* Partial Bjorn Ottosson OKLab rows: L alone, or A,B alone (all three cbrts still needed). */
static __device__ __forceinline__ float ls_oklab_L_sol(float r, float g, float b) {
    const float l = 0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b;
    const float m = 0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b;
    const float s = 0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b;
    return 0.2104542553f * ls_cbrt_sol(l) + 0.7936177850f * ls_cbrt_sol(m) - 0.0040720468f * ls_cbrt_sol(s);
}

static __device__ __forceinline__ void ls_oklab_AB_sol(float r, float g, float b, float& A, float& Bc) {
    const float l = 0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b;
    const float m = 0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b;
    const float s = 0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b;
    const float lc = ls_cbrt_sol(l), mc = ls_cbrt_sol(m), sc = ls_cbrt_sol(s);
    A  = 1.9779984951f * lc - 2.4285922050f * mc + 0.4505937099f * sc;
    Bc = 0.0259040371f * lc + 0.7827717662f * mc - 0.8086757660f * sc;
}

/* Smoothstep from a host-precomputed inverse ramp width (multiply instead of divide per pixel). */
static __device__ __forceinline__ float ls_smoothstep_inv(float lo, float inv_w, float x) {
    float t = (x - lo) * inv_w;
    t = fminf(fmaxf(t, 0.0f), 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

/* Blend-If black/white-split weights with precomputed inverse widths (step semantics when hi==lo). */
static __device__ __forceinline__ float ls_wblk_sol(float y, float lo, float hi, float inv_w) {
    return (hi > lo) ? ls_smoothstep_inv(lo, inv_w, y) : (y >= lo ? 1.0f : 0.0f);
}

static __device__ __forceinline__ float ls_wwht_sol(float y, float lo, float hi, float inv_w) {
    return (hi > lo) ? (1.0f - ls_smoothstep_inv(lo, inv_w, y)) : (y <= hi ? 1.0f : 0.0f);
}

/* Write the sanitized base triple (from ALREADY-LOADED raw channels r0/g0/b0 -- no re-read) to dst;
 * skip the store entirely when dst IS base and every raw channel already equals its sanitized value
 * (raw NaN != sanitized 0.0f, so NaN always writes). */
static __device__ __forceinline__ void ls_write_base_sanitized(float r0, float g0, float b0,
                                                               float* dst_rgb, int64_t o, bool inplace) {
    const float br = ls_fin01(r0), bg = ls_fin01(g0), bb = ls_fin01(b0);
    if (inplace && br == r0 && bg == g0 && bb == b0) return;   /* already sanitized in place */
    dst_rgb[o] = br; dst_rgb[o + 1] = bg; dst_rgb[o + 2] = bb;
}

/* Host-precomputed SoL scalars: Blend-If activity flags + inverse ramp widths (no per-pixel
 * division; the templated kernel below carries zero runtime mode switch). */
struct LsSolParams {
    float   opacity;
    int32_t invert_mask;
    float   mask_gamma;          /* mask_feather_gamma (!= 1 -> MUFU __powf feathering) */
    float   protect_thresh;
    int32_t has_under_bendif;    /* underlying-layer Blend-If active (non-default splits) */
    int32_t has_this_bendif;     /* top-layer Blend-If active (non-default splits) */
    float   ub_lo, ub_hi, ub_inv;   /* under black split bounds + 1/(hi-lo) when hi > lo else 0 */
    float   uw_lo, uw_hi, uw_inv;   /* under white split bounds + 1/(hi-lo) when hi > lo else 0 */
    float   tb_lo, tb_hi, tb_inv;   /* this black split bounds + 1/(hi-lo) when hi > lo else 0 */
    float   tw_lo, tw_hi, tw_inv;   /* this white split bounds + 1/(hi-lo) when hi > lo else 0 */
};

/* Mode-specialized blend: kMode is a compile-time constant so every dead branch is eliminated per
 * instantiation (zero runtime switch per pixel, lower register pressure across all 10 modes). */
template <int kMode, bool kLinear>
static __device__ __forceinline__ void ls_blend_sol(float br, float bg, float bb,
                                                    float tr, float tg, float tb,
                                                    float& orr, float& ogg, float& obb) {
    switch (kMode) {
    case FDIT_BLEND_NORMAL:
        orr = tr; ogg = tg; obb = tb;
        break;
    case FDIT_BLEND_MULTIPLY:
        orr = br * tr; ogg = bg * tg; obb = bb * tb;
        break;
    case FDIT_BLEND_SCREEN:
        orr = br + tr - br * tr; ogg = bg + tg - bg * tg; obb = bb + tb - bb * tb;
        break;
    case FDIT_BLEND_OVERLAY: {
        const float fr = (br < 0.5f) ? 2.0f * br * tr : 1.0f - 2.0f * (1.0f - br) * (1.0f - tr);
        const float fg = (bg < 0.5f) ? 2.0f * bg * tg : 1.0f - 2.0f * (1.0f - bg) * (1.0f - tg);
        const float fb = (bb < 0.5f) ? 2.0f * bb * tb : 1.0f - 2.0f * (1.0f - bb) * (1.0f - tb);
        orr = fr; ogg = fg; obb = fb;
        break;
    }
    case FDIT_BLEND_SOFT_LIGHT: {   /* W3C Pegtop/SVG formula */
        const float kr = 2.0f * tr - 1.0f, kg = 2.0f * tg - 1.0f, kb = 2.0f * tb - 1.0f;
        orr = (tr <= 0.5f) ? br + kr * br * (1.0f - br)
                           : br + kr * (sqrtf(br) - br);
        ogg = (tg <= 0.5f) ? bg + kg * bg * (1.0f - bg)
                           : bg + kg * (sqrtf(bg) - bg);
        obb = (tb <= 0.5f) ? bb + kb * bb * (1.0f - bb)
                           : bb + kb * (sqrtf(bb) - bb);
        break;
    }
    case FDIT_BLEND_HARD_LIGHT: {
        const float fr = (tr < 0.5f) ? 2.0f * br * tr : 1.0f - 2.0f * (1.0f - br) * (1.0f - tr);
        const float fg = (tg < 0.5f) ? 2.0f * bg * tg : 1.0f - 2.0f * (1.0f - bg) * (1.0f - tg);
        const float fb = (tb < 0.5f) ? 2.0f * bb * tb : 1.0f - 2.0f * (1.0f - bb) * (1.0f - tb);
        orr = fr; ogg = fg; obb = fb;
        break;
    }
    case FDIT_BLEND_LINEAR_LIGHT:
        orr = fminf(fmaxf(br + 2.0f * tr - 1.0f, 0.0f), 1.0f);
        ogg = fminf(fmaxf(bg + 2.0f * tg - 1.0f, 0.0f), 1.0f);
        obb = fminf(fmaxf(bb + 2.0f * tb - 1.0f, 0.0f), 1.0f);
        break;
    case FDIT_BLEND_COLOR_DODGE:
        orr = (tr >= 1.0f) ? ((br > 0.0f) ? 1.0f : 0.0f) : fminf(fmaxf(br / (1.0f - tr), 0.0f), 1.0f);
        ogg = (tg >= 1.0f) ? ((bg > 0.0f) ? 1.0f : 0.0f) : fminf(fmaxf(bg / (1.0f - tg), 0.0f), 1.0f);
        obb = (tb >= 1.0f) ? ((bb > 0.0f) ? 1.0f : 0.0f) : fminf(fmaxf(bb / (1.0f - tb), 0.0f), 1.0f);
        break;
    case FDIT_BLEND_LUMINOSITY: {   /* OKLab L-transfer preserving base a,b with gamut clamp */
        if (!kLinear) {     /* sRGB inputs decoded to linear for the OKLab math (MUFU) */
            br = ls_srgb_to_lin_sol(br); bg = ls_srgb_to_lin_sol(bg); bb = ls_srgb_to_lin_sol(bb);
            tr = ls_srgb_to_lin_sol(tr); tg = ls_srgb_to_lin_sol(tg); tb = ls_srgb_to_lin_sol(tb);
        }
        const float Lt = ls_oklab_L_sol(tr, tg, tb);          /* top contributes L only */
        float Ab, Bb; ls_oklab_AB_sol(br, bg, bb, Ab, Bb);   /* base contributes A,B only */
        ls_oklab_inv_clamp(Lt, Ab, Bb, orr, ogg, obb);
        if (!kLinear) {     /* re-encode the gamut-clamped linear result to sRGB (MUFU) */
            orr = ls_lin_to_srgb_sol(orr); ogg = ls_lin_to_srgb_sol(ogg); obb = ls_lin_to_srgb_sol(obb);
        }
        break;
    }
    case FDIT_BLEND_COLOR: {        /* OKLab a,b-transfer preserving base L with gamut clamp */
        if (!kLinear) {     /* sRGB inputs decoded to linear for the OKLab math (MUFU) */
            br = ls_srgb_to_lin_sol(br); bg = ls_srgb_to_lin_sol(bg); bb = ls_srgb_to_lin_sol(bb);
            tr = ls_srgb_to_lin_sol(tr); tg = ls_srgb_to_lin_sol(tg); tb = ls_srgb_to_lin_sol(tb);
        }
        const float Lb = ls_oklab_L_sol(br, bg, bb);          /* base contributes L only */
        float At, Bt; ls_oklab_AB_sol(tr, tg, tb, At, Bt);   /* top contributes A,B only */
        ls_oklab_inv_clamp(Lb, At, Bt, orr, ogg, obb);
        if (!kLinear) {     /* re-encode the gamut-clamped linear result to sRGB (MUFU) */
            orr = ls_lin_to_srgb_sol(orr); ogg = ls_lin_to_srgb_sol(ogg); obb = ls_lin_to_srgb_sol(obb);
        }
        break;
    }
    default:                        /* unreachable after host validation */
        orr = tr; ogg = tg; obb = tb;
        break;
    }
}

/* ================================================================== */
/* Wave FD-W31j Speed-of-Light composite kernels (grid-stride).       */
/* ================================================================== */

/* Ultra-lean opacity == 0.0f sanitize kernel: reads ONLY base_rgb and writes the sanitized dst_rgb
 * triple (at zero weight every pixel is an exact sanitized-base copy), skipping top/mask/protect
 * DRAM traffic completely. File scope, internal linkage, no local arrays -> STACK:0 LOCAL:0. */
static __global__ void fdit_layer_composite_sanitize_kernel(const float* base_rgb, float* dst_rgb,
                                                            int64_t n_pixels) {
    const int64_t stride = (int64_t)blockDim.x * gridDim.x;
    const bool inplace = (dst_rgb == base_rgb);
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n_pixels; i += stride) {
        const int64_t o = i * 3;
        ls_write_base_sanitized(base_rgb[o], base_rgb[o + 1], base_rgb[o + 2], dst_rgb, o, inplace);
    }
}

/* Mode-specialized SoL composite kernel: sparse-mask / Blend-If early bypass BEFORE reading top_rgb,
 * __ldg on read-only top/mask/protect, host-precomputed Blend-If flags + inverse ramp widths.
 * base_rgb / dst_rgb stay NON-restrict so exact in-place dst == base remains allowed. */
template <int kMode, bool kLinear>
static __global__ void fdit_layer_composite_sol_kernel(const float* base_rgb, const float* top_rgb,
                                                       const float* mask_opt, const float* protect_opt,
                                                       float* dst_rgb, int64_t n_pixels,
                                                       LsSolParams P) {
    const int64_t stride = (int64_t)blockDim.x * gridDim.x;
    const bool inplace = (dst_rgb == base_rgb);
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n_pixels; i += stride) {
        const int64_t o = i * 3;

        /* (1) Protect-map lock FIRST: sanitized base bits; skip mask AND top reads entirely. */
        if (protect_opt != nullptr) {
            const float p = ls_fin01(__ldg(protect_opt + i));
            if (p >= P.protect_thresh) {
                ls_write_base_sanitized(base_rgb[o], base_rgb[o + 1], base_rgb[o + 2], dst_rgb, o, inplace);
                continue;
            }
        }

        /* (2) Mask weight (invert + MUFU gamma feathering) folded with opacity: zero weight skips top. */
        float m = (mask_opt != nullptr) ? ls_fin01(__ldg(mask_opt + i)) : 1.0f;
        if (P.invert_mask) m = 1.0f - m;
        if (P.mask_gamma != 1.0f) m = __powf(m, P.mask_gamma);
        const float om = P.opacity * m;
        if (!(om > 0.0f)) {
            ls_write_base_sanitized(base_rgb[o], base_rgb[o + 1], base_rgb[o + 2], dst_rgb, o, inplace);
            continue;
        }

        /* (3) Base read + optional under-layer Blend-If gate: zero weight skips the top read. */
        const float r0 = base_rgb[o], g0 = base_rgb[o + 1], b0 = base_rgb[o + 2];
        const float br = ls_fin01(r0), bg = ls_fin01(g0), bb = ls_fin01(b0);
        float w_under = 1.0f;
        if (P.has_under_bendif) {
            const float y_base = ls_luma709(br, bg, bb);
            w_under = ls_wblk_sol(y_base, P.ub_lo, P.ub_hi, P.ub_inv) *
                      ls_wwht_sol(y_base, P.uw_lo, P.uw_hi, P.uw_inv);
            if (!(w_under > 0.0f)) { ls_write_base_sanitized(r0, g0, b0, dst_rgb, o, inplace); continue; }
        }

        /* (4) Top read (read-only -> __ldg) + optional top-layer Blend-If gate. */
        const float tr = ls_fin01(__ldg(top_rgb + o));
        const float tg = ls_fin01(__ldg(top_rgb + o + 1));
        const float tb = ls_fin01(__ldg(top_rgb + o + 2));
        float w_top = 1.0f;
        if (P.has_this_bendif) {
            const float y_top = ls_luma709(tr, tg, tb);
            w_top = ls_wblk_sol(y_top, P.tb_lo, P.tb_hi, P.tb_inv) *
                    ls_wwht_sol(y_top, P.tw_lo, P.tw_hi, P.tw_inv);
        }

        /* Effective weight; w <= 0 -> exact sanitized base bits (0-ULP invariance). */
        float w = om * w_top * w_under;
        if (!(w > 0.0f)) { ls_write_base_sanitized(r0, g0, b0, dst_rgb, o, inplace); continue; }
        w = fminf(w, 1.0f);

        /* Mode-specialized blend (kMode compile-time constant: zero runtime switch per pixel). */
        float rr, rg_, rb_;
        ls_blend_sol<kMode, kLinear>(br, bg, bb, tr, tg, tb, rr, rg_, rb_);

        dst_rgb[o]     = fminf(fmaxf(br * (1.0f - w) + rr * w, 0.0f), 1.0f);
        dst_rgb[o + 1] = fminf(fmaxf(bg * (1.0f - w) + rg_ * w, 0.0f), 1.0f);
        dst_rgb[o + 2] = fminf(fmaxf(bb * (1.0f - w) + rb_ * w, 0.0f), 1.0f);
    }
}

/* Full-coverage SoL grid: exact ceil(n/256) capped at 65535 blocks; the grid-stride loop covers the
 * remainder (no unnecessary 4096-block bottleneck on large GPUs for 26MP frames). */
static inline unsigned ls_grid_sol(int64_t n) {
    int64_t g = (n + 255) / 256;
    return g < 65535 ? (unsigned)g : 65535u;
}

/* ================================================================== */
/* Public C API.                                                       */
/* ================================================================== */

FDIT_API void fdit_layer_composite_default_config(FditLayerCompositeConfig* out_cfg) {
    if (!out_cfg) return;                     /* NULL-safe no-op */
    out_cfg->blend_mode         = FDIT_BLEND_NORMAL;
    out_cfg->opacity            = 1.0f;
    out_cfg->invert_mask        = 0;
    out_cfg->mask_feather_gamma = 1.0f;
    out_cfg->under_blk_lo       = 0.0f;
    out_cfg->under_blk_hi       = 0.0f;
    out_cfg->under_wht_lo       = 1.0f;
    out_cfg->under_wht_hi       = 1.0f;
    out_cfg->this_blk_lo        = 0.0f;
    out_cfg->this_blk_hi        = 0.0f;
    out_cfg->this_wht_lo        = 1.0f;
    out_cfg->this_wht_hi        = 1.0f;
    out_cfg->protect_thresh     = 0.999f;
    out_cfg->input_is_linear    = 0;
    out_cfg->reserved0          = 0;
    out_cfg->reserved1          = 0;
}

FDIT_API int32_t fdit_layer_composite_rgb_f32(const float* d_base_rgb_hwc, const float* d_top_rgb_hwc,
                                              const float* d_mask_hw_opt, const float* d_protect_hw_opt,
                                              float* d_dst_rgb_hwc, int32_t width, int32_t height,
                                              const FditLayerCompositeConfig* cfg, cudaStream_t stream) {
    /* -1: NULL required pointers. */
    if (!d_base_rgb_hwc || !d_top_rgb_hwc || !d_dst_rgb_hwc || !cfg) return -1;

    /* -2: dims / overflow. */
    if (width <= 0 || height <= 0) return -2;
    const int64_t n_pixels = (int64_t)width * (int64_t)height;
    if (n_pixels > (int64_t)INT32_MAX) return -2;

    /* -2: alignment (<4B) on every buffer actually used. */
    if (!ls_ptr_aligned4(d_base_rgb_hwc) || !ls_ptr_aligned4(d_top_rgb_hwc) ||
        !ls_ptr_aligned4(d_dst_rgb_hwc) || !ls_ptr_aligned4(cfg)) return -2;
    if (d_mask_hw_opt && !ls_ptr_aligned4(d_mask_hw_opt)) return -2;
    if (d_protect_hw_opt && !ls_ptr_aligned4(d_protect_hw_opt)) return -2;

    /* -2: invalid / non-finite config (fail-closed). */
    if (cfg->blend_mode < FDIT_BLEND_NORMAL || cfg->blend_mode > FDIT_BLEND_COLOR) return -2;
    if (!ls_host_finite(cfg->opacity) || cfg->opacity < 0.0f || cfg->opacity > 1.0f) return -2;
    if (cfg->invert_mask != 0 && cfg->invert_mask != 1) return -2;
    if (!ls_host_finite(cfg->mask_feather_gamma) || cfg->mask_feather_gamma < 0.25f ||
        cfg->mask_feather_gamma > 4.0f) return -2;
    const float splits[8] = { cfg->under_blk_lo, cfg->under_blk_hi, cfg->under_wht_lo, cfg->under_wht_hi,
                              cfg->this_blk_lo,  cfg->this_blk_hi,  cfg->this_wht_lo,  cfg->this_wht_hi };
    for (int k = 0; k < 8; ++k) {
        if (!ls_host_finite(splits[k]) || splits[k] < 0.0f || splits[k] > 1.0f) return -2;
    }
    if (cfg->under_blk_lo > cfg->under_blk_hi) return -2;   /* reversed split bounds */
    if (cfg->under_wht_lo > cfg->under_wht_hi) return -2;
    if (cfg->this_blk_lo  > cfg->this_blk_hi)  return -2;
    if (cfg->this_wht_lo  > cfg->this_wht_hi)  return -2;
    if (!ls_host_finite(cfg->protect_thresh) || cfg->protect_thresh < 0.5f ||
        cfg->protect_thresh > 1.0f) return -2;
    if (cfg->input_is_linear != 0 && cfg->input_is_linear != 1) return -2;
    if (cfg->reserved0 != 0 || cfg->reserved1 != 0) return -2;

    /* -2: overlap rejection. Only exact in-place dst == base is allowed; dst may NOT alias top/mask/
     * protect even exactly (write-after-read hazard), and any partial overlap among remaining buffers
     * is rejected as well. */
    const size_t rgb_bytes = (size_t)n_pixels * 3u * sizeof(float);
    const size_t chan_bytes = (size_t)n_pixels * sizeof(float);
    if (d_dst_rgb_hwc == d_top_rgb_hwc || d_dst_rgb_hwc == d_mask_hw_opt ||
        d_dst_rgb_hwc == d_protect_hw_opt) return -2;   /* allow ONLY dst == base in-place */
    const void* bufs[5]; size_t blens[5]; int nb = 0;   /* blens stays non-const: written per buffer below */
    bufs[nb] = d_base_rgb_hwc; blens[nb] = rgb_bytes; ++nb;
    bufs[nb] = d_top_rgb_hwc;  blens[nb] = rgb_bytes; ++nb;
    bufs[nb] = d_dst_rgb_hwc;  blens[nb] = rgb_bytes; ++nb;
    if (d_mask_hw_opt)      { bufs[nb] = d_mask_hw_opt;      blens[nb] = chan_bytes; ++nb; }
    if (d_protect_hw_opt)   { bufs[nb] = d_protect_hw_opt;   blens[nb] = chan_bytes; ++nb; }
    for (int a = 0; a < nb; ++a) {
        for (int b = a + 1; b < nb; ++b) {
            if (bufs[a] == bufs[b]) continue;                /* exact full aliasing OK */
            if (ls_overlap(bufs[a], blens[a], bufs[b], blens[b])) return -2;
        }
    }

    /* Wave FD-W31j dynamic per-call env dispatch: FDIT_LAYER_STACK_LEGACY is read on EVERY call
     * (never cached); exactly "1" runs the untouched legacy kernel verbatim for honest ABBA
     * benchmarking, any other value (including unset) runs the Speed-of-Light path. */
    const char* legacy_env = std::getenv("FDIT_LAYER_STACK_LEGACY");
    const bool legacy_path = (legacy_env != nullptr && std::strcmp(legacy_env, "1") == 0);

    if (legacy_path) {
        /* Launch: zero internal allocation/synchronization -> CUDA-Graph capture safe. */
        fdit_layer_composite_kernel<<<ls_grid(n_pixels), 256, 0, stream>>>(
            d_base_rgb_hwc, d_top_rgb_hwc, d_mask_hw_opt, d_protect_hw_opt, d_dst_rgb_hwc, n_pixels, *cfg);
    } else if (cfg->opacity == 0.0f) {
        /* Ultra-lean sanitize kernel: at opacity == 0 every pixel is an exact sanitized-base copy,
         * so top/mask/protect DRAM traffic is skipped completely. */
        fdit_layer_composite_sanitize_kernel<<<ls_grid_sol(n_pixels), 256, 0, stream>>>(
            d_base_rgb_hwc, d_dst_rgb_hwc, n_pixels);
    } else {
        /* Host-precomputed SoL parameters: Blend-If activity flags + inverse ramp widths. */
        LsSolParams P;
        P.opacity        = cfg->opacity;
        P.invert_mask    = cfg->invert_mask;
        P.mask_gamma     = cfg->mask_feather_gamma;
        P.protect_thresh = cfg->protect_thresh;
        P.has_under_bendif = (cfg->under_blk_lo != 0.0f || cfg->under_blk_hi != 0.0f ||
                              cfg->under_wht_lo != 1.0f || cfg->under_wht_hi != 1.0f) ? 1 : 0;
        P.has_this_bendif  = (cfg->this_blk_lo != 0.0f || cfg->this_blk_hi != 0.0f ||
                              cfg->this_wht_lo != 1.0f || cfg->this_wht_hi != 1.0f) ? 1 : 0;
        P.ub_lo = cfg->under_blk_lo;   P.ub_hi = cfg->under_blk_hi;
        P.uw_lo = cfg->under_wht_lo;   P.uw_hi = cfg->under_wht_hi;
        P.tb_lo = cfg->this_blk_lo;    P.tb_hi = cfg->this_blk_hi;
        P.tw_lo = cfg->this_wht_lo;    P.tw_hi = cfg->this_wht_hi;
        P.ub_inv = (cfg->under_blk_hi > cfg->under_blk_lo) ? 1.0f / (cfg->under_blk_hi - cfg->under_blk_lo) : 0.0f;
        P.uw_inv = (cfg->under_wht_hi > cfg->under_wht_lo) ? 1.0f / (cfg->under_wht_hi - cfg->under_wht_lo) : 0.0f;
        P.tb_inv = (cfg->this_blk_hi > cfg->this_blk_lo) ? 1.0f / (cfg->this_blk_hi - cfg->this_blk_lo) : 0.0f;
        P.tw_inv = (cfg->this_wht_hi > cfg->this_wht_lo) ? 1.0f / (cfg->this_wht_hi - cfg->this_wht_lo) : 0.0f;

        const unsigned g_sol = ls_grid_sol(n_pixels);
#define LS_SOL_LAUNCH(MODE, LIN) \
        fdit_layer_composite_sol_kernel<MODE, LIN><<<g_sol, 256, 0, stream>>>( \
            d_base_rgb_hwc, d_top_rgb_hwc, d_mask_hw_opt, d_protect_hw_opt, d_dst_rgb_hwc, n_pixels, P)
#define LS_SOL_DISPATCH(MODE) \
        do { if (cfg->input_is_linear) { LS_SOL_LAUNCH(MODE, true); } else { LS_SOL_LAUNCH(MODE, false); } } while (0)

        switch (cfg->blend_mode) {   /* mode-specialized instantiation: no runtime switch per pixel */
        case FDIT_BLEND_NORMAL:       LS_SOL_DISPATCH(FDIT_BLEND_NORMAL);       break;
        case FDIT_BLEND_MULTIPLY:     LS_SOL_DISPATCH(FDIT_BLEND_MULTIPLY);     break;
        case FDIT_BLEND_SCREEN:       LS_SOL_DISPATCH(FDIT_BLEND_SCREEN);       break;
        case FDIT_BLEND_OVERLAY:      LS_SOL_DISPATCH(FDIT_BLEND_OVERLAY);      break;
        case FDIT_BLEND_SOFT_LIGHT:   LS_SOL_DISPATCH(FDIT_BLEND_SOFT_LIGHT);   break;
        case FDIT_BLEND_HARD_LIGHT:   LS_SOL_DISPATCH(FDIT_BLEND_HARD_LIGHT);   break;
        case FDIT_BLEND_LINEAR_LIGHT: LS_SOL_DISPATCH(FDIT_BLEND_LINEAR_LIGHT); break;
        case FDIT_BLEND_COLOR_DODGE:  LS_SOL_DISPATCH(FDIT_BLEND_COLOR_DODGE);  break;
        case FDIT_BLEND_LUMINOSITY:   LS_SOL_DISPATCH(FDIT_BLEND_LUMINOSITY);   break;
        case FDIT_BLEND_COLOR:        LS_SOL_DISPATCH(FDIT_BLEND_COLOR);        break;
        default: break;              /* unreachable after host validation */
        }
#undef LS_SOL_LAUNCH
#undef LS_SOL_DISPATCH
    }

    const cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : -3;
}
