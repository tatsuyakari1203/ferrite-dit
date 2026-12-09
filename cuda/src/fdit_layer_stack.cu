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
 */

#include "fdit_layer_stack.h"

#include <cmath>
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

    /* Launch: zero internal allocation/synchronization -> CUDA-Graph capture safe. */
    fdit_layer_composite_kernel<<<ls_grid(n_pixels), 256, 0, stream>>>(
        d_base_rgb_hwc, d_top_rgb_hwc, d_mask_hw_opt, d_protect_hw_opt, d_dst_rgb_hwc, n_pixels, *cfg);

    const cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : -3;
}
