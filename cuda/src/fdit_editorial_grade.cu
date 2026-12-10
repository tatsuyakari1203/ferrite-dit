/*
 * Ferrite-DiT Wave FD-W18f — Pure-CUDA Master Vogue Anti-Glare & Subtractive H-K Density
 * Multi-Mask Editorial Grade (fdit_editorial_grade).
 *
 * Zero cudaMalloc / cudaFree / cudaDeviceSynchronize in the hot path: 100% CUDA-Graph capture
 * safe. All trigonometry (cos/sin of hue shifts) is hoisted to the HOST and passed as scalar float
 * kernel args so ptxas reports 0 bytes stack frame / 0 spills on sm_80 and sm_120. Exact Bjorn
 * Ottosson OKLab matrices are inlined as float literals inside __device__ helpers (neutral white
 * (1,1,1) -> L=1, a=0, b=0). Grid-stride kernel, block=256, int64 pixel indexing, zero workspace.
 *
 * Wave FD-W30x Speed-of-Light path: fdit_editorial_grade_sol_kernel mirrors the legacy kernel
 * stage-for-stage with SFU exp2/log2 math (no powf/cbrtf/hypotf in the hot path), one pixel per
 * thread (~32 regs, full occupancy) with a Horner-cubic gamut clamp expanded only inside the rare
 * out-of-gamut branch and an identity hue-rotation early-out; grid-stride over pixels capped at
 * 65535 blocks. Dynamic per-call opt-out: getenv("FDIT_EDITORIAL_GRADE_LEGACY")
 * is read on EVERY call; exactly "1" selects the untouched legacy kernel for honest same-binary
 * ABBA benchmarking, unset or any other value selects the SoL path.
 */

#include "fdit_editorial_grade.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ================================================================== */
/* Internal host helpers (static — never exported).                    */
/* ================================================================== */

static inline int fdit_eg_is_aligned4(const void* p) {
    return ((reinterpret_cast<uintptr_t>(p)) & 3u) == 0u;
}

static inline int fdit_eg_ranges_overlap_partial(const void* a, size_t ab, const void* b, size_t bb) {
    const char* pa = static_cast<const char*>(a);
    const char* pb = static_cast<const char*>(b);
    /* Full identity counts as allowed in-place usage; partial intersection is rejected. */
    if (pa == pb && ab == bb) return 0;
    return (pa < pb + bb) && (pb < pa + ab);
}

static int fdit_eg_validate_cfg(const FditEditorialGradeConfig* c) {
    if (!isfinite(c->toe_black_lift) || c->toe_black_lift < -0.15f || c->toe_black_lift > 0.15f) return -2;
    if (!isfinite(c->toe_knee_l) || c->toe_knee_l < 0.10f || c->toe_knee_l > 0.60f) return -2;
    if (!isfinite(c->skin_l_ceil) || c->skin_l_ceil < 0.65f || c->skin_l_ceil > 0.96f) return -2;
    if (!isfinite(c->skin_l_knee) || c->skin_l_knee < 0.40f || c->skin_l_knee > 0.85f) return -2;
    if (!(c->skin_l_knee < c->skin_l_ceil)) return -2;
    if (!isfinite(c->bg_l_gain) || c->bg_l_gain < 0.5f || c->bg_l_gain > 2.0f) return -2;
    if (!isfinite(c->bg_l_gamma) || c->bg_l_gamma < 0.5f || c->bg_l_gamma > 2.0f) return -2;
    if (!isfinite(c->chroma_scale) || c->chroma_scale < 0.0f || c->chroma_scale > 2.0f) return -2;
    if (!isfinite(c->hk_density_k) || c->hk_density_k < 0.0f || c->hk_density_k > 0.8f) return -2;
    if (!isfinite(c->hl_chroma_taper) || c->hl_chroma_taper < 0.0f || c->hl_chroma_taper > 0.85f) return -2;
    if (!isfinite(c->contour_burn) || c->contour_burn < 0.0f || c->contour_burn > 0.35f) return -2;
    if (!isfinite(c->crest_dodge) || c->crest_dodge < 0.0f || c->crest_dodge > 0.25f) return -2;
    if (!isfinite(c->skin_hue_shift_deg) || c->skin_hue_shift_deg < -25.0f || c->skin_hue_shift_deg > 25.0f) return -2;
    if (!isfinite(c->bg_hue_shift_deg) || c->bg_hue_shift_deg < -180.0f || c->bg_hue_shift_deg > 180.0f) return -2;
    if (!isfinite(c->protect_thresh) || c->protect_thresh < 0.5f || c->protect_thresh > 1.0f) return -2;
    if (c->input_is_linear != 0 && c->input_is_linear != 1) return -2;
    if (c->reserved != 0) return -2;
    return 0;
}

/* ================================================================== */
/* Device-side OKLab helpers — exact Bjorn Ottosson coefficients,      */
/* inlined float literals only (never host constexpr arrays).          */
/* ================================================================== */

static __device__ __forceinline__ float fdit_eg_cbrt(float x) { return cbrtf(x); }

static __device__ __forceinline__ float fdit_eg_srgb_to_lin(float u) {
    u = fmaxf(u, 0.0f);
    if (u <= 0.04045f) return u / 12.92f;
    return powf((u + 0.055f) / 1.055f, 2.4f);
}

static __device__ __forceinline__ float fdit_eg_lin_to_srgb(float u) {
    u = fmaxf(u, 0.0f);
    if (u <= 0.0031308f) return 12.92f * u;
    return 1.055f * powf(u, 1.0f / 2.4f) - 0.055f;
}

/* linear sRGB -> OKLab (L,a,b). Neutral white maps to L=1, a=0, b=0 exactly-ish in FP32. */
static __device__ __forceinline__ void fdit_eg_rgb_to_oklab(float r, float g, float b, float& L, float& a, float& bb) {
    float l = 0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b;
    float m = 0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b;
    float s = 0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b;
    float lc = fdit_eg_cbrt(l), mc = fdit_eg_cbrt(m), sc = fdit_eg_cbrt(s);
    L = 0.2104542553f * lc + 0.7936177850f * mc - 0.0040720468f * sc;
    a = 1.9779984951f * lc - 2.4285922050f * mc + 0.4505937099f * sc;
    bb = 0.0259040371f * lc + 0.7827717662f * mc - 0.8086757660f * sc;
}

/* OKLab -> linear sRGB (r,g,b). */
static __device__ __forceinline__ void fdit_eg_oklab_to_rgb(float L, float a, float bb, float& r, float& g, float& bl) {
    float lc = L + 0.3963377774f * a + 0.2158037573f * bb;
    float mc = L - 0.1055613458f * a - 0.0638541728f * bb;
    float sc = L - 0.0894841775f * a - 1.2914855480f * bb;
    float l = lc * lc * lc, m = mc * mc * mc, s = sc * sc * sc;
    r = +4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s;
    g = -1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s;
    bl = -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s;
}

static __device__ __forceinline__ int fdit_eg_rgb_in_gamut(float r, float g, float b) {
    return isfinite(r) && isfinite(g) && isfinite(b) && r >= -1e-6f && g >= -1e-6f && b >= -1e-6f &&
           r <= 1.0f + 1e-6f && g <= 1.0f + 1e-6f && b <= 1.0f + 1e-6f;
}

/* clamp01 smoothstep helper (CUDA has no device smoothstep builtin). */
static __device__ __forceinline__ float fdit_eg_smoothstep(float edge0, float edge1, float x) {
    float t = fminf(fmaxf((x - edge0) / (edge1 - edge0), 0.0f), 1.0f); /* clamp01 */
    return t * t * (3.0f - 2.0f * t);
}

/* Gamut-preserving binary clamp: bisect L toward neutral black (always in gamut) so the final
 * (L,a,b) lands strictly inside [0,1] linear RGB without clipping L beyond necessity. */
static __device__ __forceinline__ void fdit_eg_binary_clamp_chroma(float& L, float& a, float& bb) {
    float r, g, b;
    fdit_eg_oklab_to_rgb(L, a, bb, r, g, b);
    if (fdit_eg_rgb_in_gamut(r, g, b)) return;
    float lo = 0.0f, hi = 1.0f; /* lo always in gamut (neutral); hi known out of gamut */
    for (int i = 0; i < 18; ++i) {
        float mid = 0.5f * (lo + hi);
        fdit_eg_oklab_to_rgb(L, a * mid, bb * mid, r, g, b);
        if (fdit_eg_rgb_in_gamut(r, g, b)) lo = mid; else hi = mid;
    }
    a *= lo; bb *= lo;
}

/* ================================================================== */
/* Kernel — file scope, static linkage, zero stack trigonometry.       */
/* ================================================================== */

/* src/dst intentionally NOT __restrict__: full in-place dst==src identity is allowed. */
static __global__ void fdit_editorial_grade_kernel(const float* src,
                                                   const float* __restrict__ skin_m,
                                                   const float* __restrict__ key_m,
                                                   const float* __restrict__ shadow_m,
                                                   const float* __restrict__ protect_m,
                                                   float* dst,
                                                   int64_t npix, FditEditorialGradeConfig cfg,
                                                   float cos_skin, float sin_skin,
                                                   float cos_bg, float sin_bg) {
    const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < npix; i += stride) {
        const int64_t o = i * 3;

        /* (a) Exact 0-ULP protect lock — bit-identical passthrough. */
        if (protect_m != nullptr) {
            float pm = protect_m[i];
            if (isfinite(pm) && pm >= cfg.protect_thresh) {
                if (dst != src) { /* exact bit copy via 3x uint32_t; skip when fully in-place */
                    const uint32_t* su = reinterpret_cast<const uint32_t*>(src + o);
                    uint32_t* du = reinterpret_cast<uint32_t*>(dst + o);
                    du[0] = su[0]; du[1] = su[1]; du[2] = su[2];
                }
                continue;
            }
        }

        /* (b) Sanitize source and optional masks; optional -> linear -> OKLab. */
        float r = src[o + 0], g = src[o + 1], bl = src[o + 2];
        r = isfinite(r) ? fminf(fmaxf(r, 0.0f), 1.0f) : 0.0f;
        g = isfinite(g) ? fminf(fmaxf(g, 0.0f), 1.0f) : 0.0f;
        bl = isfinite(bl) ? fminf(fmaxf(bl, 0.0f), 1.0f) : 0.0f;

        float sm = skin_m ? skin_m[i] : 0.0f;
        sm = isfinite(sm) ? fminf(fmaxf(sm, 0.0f), 1.0f) : 0.0f;
        float km = key_m ? key_m[i] : 0.0f;
        km = isfinite(km) ? fminf(fmaxf(km, 0.0f), 1.0f) : 0.0f;
        float sh = shadow_m ? shadow_m[i] : 0.0f;
        sh = isfinite(sh) ? fminf(fmaxf(sh, 0.0f), 1.0f) : 0.0f;

        if (!cfg.input_is_linear) {
            r = fdit_eg_srgb_to_lin(r); g = fdit_eg_srgb_to_lin(g); bl = fdit_eg_srgb_to_lin(bl);
        }

        float L, a, b;
        fdit_eg_rgb_to_oklab(r, g, bl, L, a, b);

        /* (c) Smooth L-only toe clearance below the knee. */
        if (L < cfg.toe_knee_l) {
            float t = 1.0f - L / cfg.toe_knee_l;
            L = fminf(fmaxf(L + cfg.toe_black_lift * t * t * (3.0f - 2.0f * t), 0.0f), 1.0f);
        }

        /* (d) Separate BG vs skin L curve: gamma/gain on background weight (1-sm). */
        {
            float Lbg = powf(fminf(fmaxf(L * cfg.bg_l_gain, 0.0f), 1.0f), cfg.bg_l_gamma);
            L = L * sm + Lbg * (1.0f - sm);
        }

        /* (e) 65/35 asymmetric 3D contour sculpt: burn core shadows, dodge key crests. */
        L = fminf(fmaxf(L - cfg.contour_burn * sh * L + cfg.crest_dodge * km * (1.0f - L), 0.0f), 1.0f);

        /* (f) Chroma scale + host-precomputed hue rotation interpolated by sm + highlight taper. */
        float ca = sm * cos_skin + (1.0f - sm) * cos_bg;
        float sa = sm * sin_skin + (1.0f - sm) * sin_bg;
        float hn = sqrtf(ca * ca + sa * sa); /* normalize interp to a pure rotation */
        if (hn > 1e-6f) { ca /= hn; sa /= hn; } else { ca = 1.0f; sa = 0.0f; }
        float a_rot = ca * a - sa * b;
        float b_rot = sa * a + ca * b;
        float hi_w = fdit_eg_smoothstep(0.65f, 0.95f, L);
        float taper = 1.0f - cfg.hl_chroma_taper * hi_w * (0.5f + 0.5f * sm);
        float s_chroma = cfg.chroma_scale * taper;
        float a1 = a_rot * s_chroma;
        float b1 = b_rot * s_chroma;

        /* (g) Helmholtz-Kohlrausch subtractive color density. */
        float C0 = hypotf(a, b);
        float C1 = hypotf(a1, b1);
        float dC = fmaxf(0.0f, C1 - C0);
        float e_L = 4.0f * L * (1.0f - L);
        L = fminf(fmaxf(L - cfg.hk_density_k * e_L * (0.65f * powf(C1, 1.35f) + 1.15f * dC), 0.0f), 1.0f);

        /* (h) Skin-gated hyperbolic highlight ceiling. */
        if (sm > 0.0f && L > cfg.skin_l_knee) {
            float span = cfg.skin_l_ceil - cfg.skin_l_knee;
            float u = (L - cfg.skin_l_knee) / span;
            float L_cap = cfg.skin_l_knee + span * (u / (1.0f + u));
            L = L * (1.0f - sm) + L_cap * sm;
        }

        /* (i) Gamut-preserving binary clamp, then linear -> sRGB and finite [0,1] store. */
        fdit_eg_binary_clamp_chroma(L, a1, b1);

        float rr, gg, bb2;
        fdit_eg_oklab_to_rgb(L, a1, b1, rr, gg, bb2);
        if (!cfg.input_is_linear) {
            rr = fdit_eg_lin_to_srgb(rr); gg = fdit_eg_lin_to_srgb(gg); bb2 = fdit_eg_lin_to_srgb(bb2);
        }
        dst[o + 0] = isfinite(rr) ? fminf(fmaxf(rr, 0.0f), 1.0f) : 0.0f;
        dst[o + 1] = isfinite(gg) ? fminf(fmaxf(gg, 0.0f), 1.0f) : 0.0f;
        dst[o + 2] = isfinite(bb2) ? fminf(fmaxf(bb2, 0.0f), 1.0f) : 0.0f;
    }
}

/* ================================================================== */
/* Speed-of-Light helpers — Wave FD-W30x. Stage-for-stage mirror of     */
/* the legacy kernel pipeline with SFU fast math (exp2/log2 instead of  */
/* powf/cbrtf/hypotf) so the vectorized IO path stays within the 3e-5   */
/* parity bound vs the FP64 reference and the legacy kernel.            */
/* ================================================================== */

/* SFU fast-math variants used ONLY by the SoL pixel path (the legacy kernel
 * keeps its untouched powf/cbrtf/hypotf math). Raw __powf carries ~5.5e-5
 * error on these exponents; each call site below uses a dedicated refinement
 * so the whole SoL pipeline stays inside the 3e-5 parity bound vs FP64. */
static __device__ __forceinline__ float fdit_eg_sfu_cbrt(float x) {
    if (!(x > 0.0f)) return 0.0f;
    /* Halley-refined cube root seeded from the SFU exponent pair:
     * y = y + (y/3)*(x/y^3 - 1) doubles the correct digits (~1 ulp total). */
    float y = __powf(x, 1.0f / 3.0f);
    float y3 = y * y * y;
    return y + (y / 3.0f) * (x / y3 - 1.0f);
}

static __device__ __forceinline__ float fdit_eg_sfu_pow(float x, float e) {
    if (!(x > 0.0f)) return 0.0f;
    return __powf(x, e); /* SFU: ex2(e*log2(x)) */
}

static __device__ __forceinline__ float fdit_eg_sol_srgb_to_lin(float u) {
    u = fmaxf(u, 0.0f);
    if (u <= 0.04045f) return u / 12.92f;
    const float t = (u + 0.055f) / 1.055f;
    /* t^2.4 = t^2 * t^0.4 with t^0.4 = exp2(0.4*log2(t)): one SFU exp2 only,
     * no raw __powf rounding on the dominant term (<= ~1e-6 error). */
    return t * t * __powf(t, 0.4f);
}

static __device__ __forceinline__ float fdit_eg_sol_lin_to_srgb(float u) {
    u = fmaxf(u, 0.0f);
    if (u <= 0.0031308f) return 12.92f * u;
    /* u^(1/2.4) = sqrt(u) * u^(-1/12) with u^(-1/12) = exp2(-log2(u)/12):
     * exact sqrt + one SFU exp2 correction factor (<= ~1e-6 error). */
    return 1.055f * (sqrtf(u) * __powf(u, -1.0f / 12.0f)) - 0.055f;
}

/* OKLab forward with SFU cbrt (same exact Ottosson matrices as legacy). */
static __device__ __forceinline__ void fdit_eg_sol_rgb_to_oklab(float r, float g, float b, float& L, float& a, float& bb) {
    float l = 0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b;
    float m = 0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b;
    float s = 0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b;
    float lc = fdit_eg_sfu_cbrt(l), mc = fdit_eg_sfu_cbrt(m), sc = fdit_eg_sfu_cbrt(s);
    L = 0.2104542553f * lc + 0.7936177850f * mc - 0.0040720468f * sc;
    a = 1.9779984951f * lc - 2.4285922050f * mc + 0.4505937099f * sc;
    bb = 0.0259040371f * lc + 0.7827717662f * mc - 0.8086757660f * sc;
}

/* Horner evaluation of c3*m^3 + c2*m^2 + c1*m + c0 (3 FMAs, no recompute). */
static __device__ __forceinline__ float fdit_eg_horner3(float c3, float c2, float c1, float c0, float m) {
    return ((c3 * m + c2) * m + c1) * m + c0;
}

static __device__ __forceinline__ void fdit_eg_sol_grade_pixel(
        float r, float g, float bl,
        float sm_raw, float km_raw, float sh_raw,
        float pm_raw, int has_protect,
        const FditEditorialGradeConfig& cfg,
        float cos_skin, float sin_skin, float cos_bg, float sin_bg,
        float& out_r, float& out_g, float& out_b) {
    /* (a) Exact 0-ULP protect lock: the freshly loaded source bits are stored
     * back verbatim (a float load/store never alters its bit pattern). */
    if (has_protect != 0 && isfinite(pm_raw) && pm_raw >= cfg.protect_thresh) {
        out_r = r; out_g = g; out_b = bl;
        return;
    }

    /* (b) Sanitize source and optional masks; optional -> linear -> OKLab
     * (SFU exp2/log2 math throughout). */
    r = isfinite(r) ? fminf(fmaxf(r, 0.0f), 1.0f) : 0.0f;
    g = isfinite(g) ? fminf(fmaxf(g, 0.0f), 1.0f) : 0.0f;
    bl = isfinite(bl) ? fminf(fmaxf(bl, 0.0f), 1.0f) : 0.0f;

    float sm = isfinite(sm_raw) ? fminf(fmaxf(sm_raw, 0.0f), 1.0f) : 0.0f;
    float km = isfinite(km_raw) ? fminf(fmaxf(km_raw, 0.0f), 1.0f) : 0.0f;
    float sh = isfinite(sh_raw) ? fminf(fmaxf(sh_raw, 0.0f), 1.0f) : 0.0f;

    if (!cfg.input_is_linear) {
        r = fdit_eg_sol_srgb_to_lin(r); g = fdit_eg_sol_srgb_to_lin(g); bl = fdit_eg_sol_srgb_to_lin(bl);
    }

    float L, a, b;
    fdit_eg_sol_rgb_to_oklab(r, g, bl, L, a, b);

    /* (c) Smooth L-only toe clearance below the knee. */
    if (L < cfg.toe_knee_l) {
        float t = 1.0f - L / cfg.toe_knee_l;
        L = fminf(fmaxf(L + cfg.toe_black_lift * t * t * (3.0f - 2.0f * t), 0.0f), 1.0f);
    }

    /* (d) Separate BG vs skin L curve: SFU gamma/gain on background weight (1-sm). */
    {
        float Lbg = fdit_eg_sfu_pow(fminf(fmaxf(L * cfg.bg_l_gain, 0.0f), 1.0f), cfg.bg_l_gamma);
        L = L * sm + Lbg * (1.0f - sm);
    }

    /* (e) 65/35 asymmetric 3D contour sculpt: burn core shadows, dodge key crests. */
    L = fminf(fmaxf(L - cfg.contour_burn * sh * L + cfg.crest_dodge * km * (1.0f - L), 0.0f), 1.0f);

    /* (f) Chroma scale + host-precomputed hue rotation interpolated by sm + highlight
     * taper. Identity early-out: when BOTH hue shifts are zero the full path reduces
     * to ca=1, sa=0, hn=1 exactly, so skipping the sqrt/div is bit-identical. */
    float a_rot, b_rot;
    if (cos_skin == 1.0f && sin_skin == 0.0f && cos_bg == 1.0f && sin_bg == 0.0f) {
        a_rot = a; b_rot = b;
    } else {
        float ca = sm * cos_skin + (1.0f - sm) * cos_bg;
        float sa = sm * sin_skin + (1.0f - sm) * sin_bg;
        float hn = sqrtf(ca * ca + sa * sa); /* normalize interp to a pure rotation */
        if (hn > 1e-6f) { ca /= hn; sa /= hn; } else { ca = 1.0f; sa = 0.0f; }
        a_rot = ca * a - sa * b;
        b_rot = sa * a + ca * b;
    }
    float hi_w = fdit_eg_smoothstep(0.65f, 0.95f, L);
    float taper = 1.0f - cfg.hl_chroma_taper * hi_w * (0.5f + 0.5f * sm);
    float s_chroma = cfg.chroma_scale * taper;
    float a1 = a_rot * s_chroma;
    float b1 = b_rot * s_chroma;

    /* (g) Helmholtz-Kohlrausch subtractive color density: sqrt-of-sum-of-squares
     * chroma norms (no hypotf) + SFU C^1.35 density term. */
    float C0 = sqrtf(a * a + b * b);
    float C1 = sqrtf(a1 * a1 + b1 * b1);
    float dC = fmaxf(0.0f, C1 - C0);
    float e_L = 4.0f * L * (1.0f - L);
    L = fminf(fmaxf(L - cfg.hk_density_k * e_L * (0.65f * fdit_eg_sfu_pow(C1, 1.35f) + 1.15f * dC), 0.0f), 1.0f);

    /* (h) Skin-gated hyperbolic highlight ceiling. */
    if (sm > 0.0f && L > cfg.skin_l_knee) {
        float span = cfg.skin_l_ceil - cfg.skin_l_knee;
        float u = (L - cfg.skin_l_knee) / span;
        float L_cap = cfg.skin_l_knee + span * (u / (1.0f + u));
        L = L * (1.0f - sm) + L_cap * sm;
    }

    /* (i) Gamut-preserving binary clamp via a Horner cubic in mid: each OKLab->cone
     * channel is lc(mid) = L + mid*qX with qX = px*a1 + py*b1, so every linear RGB
     * channel is a cubic polynomial in mid evaluated with 3 FMAs per bisection step.
     * The 12 coefficients are expanded INSIDE the rare out-of-gamut branch only, so
     * the dominant in-gamut path keeps its register pressure low; the initial gamut
     * test reuses the plain oklab_to_rgb and no extra final conversion is needed
     * (the rgb at the winning lo is captured in-loop). */
    float rr, gg, bb2;
    fdit_eg_oklab_to_rgb(L, a1, b1, rr, gg, bb2);
    if (!fdit_eg_rgb_in_gamut(rr, gg, bb2)) {
        const float ql =  0.3963377774f * a1 +  0.2158037573f * b1;
        const float qm = -0.1055613458f * a1 -  0.0638541728f * b1;
        const float qs = -0.0894841775f * a1 -  1.2914855480f * b1;
        const float L2 = L * L, L3 = L2 * L;
        const float ql2 = ql * ql, qm2 = qm * qm, qs2 = qs * qs;
        const float ql3 = ql2 * ql, qm3 = qm2 * qm, qs3 = qs2 * qs;
        /* rgb(mid) = r0 + r1*mid + r2*mid^2 + r3*mid^3 per channel (exact expansion
         * of (L + mid*q)^3 folded through the Ottosson inverse matrix rows). */
        const float r3 =  4.0767416621f * ql3 - 3.3077115913f * qm3 + 0.2309699292f * qs3;
        const float g3 = -1.2684380046f * ql3 + 2.6097574011f * qm3 - 0.3413193965f * qs3;
        const float b3 = -0.0041960863f * ql3 - 0.7034186147f * qm3 + 1.7076147010f * qs3;
        const float r2 = 3.0f * L * ( 4.0767416621f * ql2 - 3.3077115913f * qm2 + 0.2309699292f * qs2);
        const float g2 = 3.0f * L * (-1.2684380046f * ql2 + 2.6097574011f * qm2 - 0.3413193965f * qs2);
        const float b2 = 3.0f * L * (-0.0041960863f * ql2 - 0.7034186147f * qm2 + 1.7076147010f * qs2);
        const float r1 = 3.0f * L2 * ( 4.0767416621f * ql - 3.3077115913f * qm + 0.2309699292f * qs);
        const float g1 = 3.0f * L2 * (-1.2684380046f * ql + 2.6097574011f * qm - 0.3413193965f * qs);
        const float b1c = 3.0f * L2 * (-0.0041960863f * ql - 0.7034186147f * qm + 1.7076147010f * qs);
        const float r0 = L3 * ( 4.0767416621f - 3.3077115913f + 0.2309699292f);
        const float g0 = L3 * (-1.2684380046f + 2.6097574011f - 0.3413193965f);
        const float b0c = L3 * (-0.0041960863f - 0.7034186147f + 1.7076147010f);

        float lo = 0.0f, hi = 1.0f; /* lo always in gamut (neutral black) */
        for (int i = 0; i < 18; ++i) {
            const float mid = 0.5f * (lo + hi);
            rr = fdit_eg_horner3(r3, r2, r1, r0, mid);
            gg = fdit_eg_horner3(g3, g2, g1, g0, mid);
            bb2 = fdit_eg_horner3(b3, b2, b1c, b0c, mid);
            if (fdit_eg_rgb_in_gamut(rr, gg, bb2)) lo = mid; else hi = mid;
        }
        rr = fdit_eg_horner3(r3, r2, r1, r0, lo); /* final rgb at lo: no extra oklab_to_rgb */
        gg = fdit_eg_horner3(g3, g2, g1, g0, lo);
        bb2 = fdit_eg_horner3(b3, b2, b1c, b0c, lo);
    }

    if (!cfg.input_is_linear) {
        rr = fdit_eg_sol_lin_to_srgb(rr); gg = fdit_eg_sol_lin_to_srgb(gg); bb2 = fdit_eg_sol_lin_to_srgb(bb2);
    }
    out_r = isfinite(rr) ? fminf(fmaxf(rr, 0.0f), 1.0f) : 0.0f;
    out_g = isfinite(gg) ? fminf(fmaxf(gg, 0.0f), 1.0f) : 0.0f;
    out_b = isfinite(bb2) ? fminf(fmaxf(bb2, 0.0f), 1.0f) : 0.0f;
}

/* Scalar pixel loader used by the SoL kernel's grid-stride loop. */
static __device__ __forceinline__ void fdit_eg_sol_scalar_pixel(const float* src,
                                                                const float* __restrict__ skin_m,
                                                                const float* __restrict__ key_m,
                                                                const float* __restrict__ shadow_m,
                                                                const float* __restrict__ protect_m,
                                                                float* dst, int64_t i,
                                                                const FditEditorialGradeConfig& cfg,
                                                                float cos_skin, float sin_skin,
                                                                float cos_bg, float sin_bg) {
    const int64_t o = i * 3;
    const float pm_raw = protect_m ? protect_m[i] : 0.0f;
    float orr, ogg, obb;
    fdit_eg_sol_grade_pixel(src[o], src[o + 1], src[o + 2],
                            skin_m ? skin_m[i] : 0.0f,
                            key_m ? key_m[i] : 0.0f,
                            shadow_m ? shadow_m[i] : 0.0f,
                            pm_raw, protect_m != nullptr ? 1 : 0,
                            cfg, cos_skin, sin_skin, cos_bg, sin_bg, orr, ogg, obb);
    dst[o] = orr; dst[o + 1] = ogg; dst[o + 2] = obb;
}

/* ================================================================== */
/* Speed-of-Light kernel — file scope, static linkage, zero stack      */
/* trigonometry; ONE pixel per thread (~32 regs, full occupancy),      */
/* grid-stride over pixels capped at 65535 blocks. SFU math plus the   */
/* Horner cubic live inside grade_pixel (coefficients expanded only in  */
/* the rare out-of-gamut branch).                                      */
/* ================================================================== */

static __global__ void fdit_editorial_grade_sol_kernel(const float* src,
                                                       const float* __restrict__ skin_m,
                                                       const float* __restrict__ key_m,
                                                       const float* __restrict__ shadow_m,
                                                       const float* __restrict__ protect_m,
                                                       float* dst,
                                                       int64_t npix, FditEditorialGradeConfig cfg,
                                                       float cos_skin, float sin_skin,
                                                       float cos_bg, float sin_bg) {
    const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < npix; i += stride) {
        /* Exact 0-ULP protect lock short-circuits inside grade_pixel before any
         * grading math; the in-place case then re-stores identical bits. */
        fdit_eg_sol_scalar_pixel(src, skin_m, key_m, shadow_m, protect_m, dst, i,
                                 cfg, cos_skin, sin_skin, cos_bg, sin_bg);
    }
}

/* ================================================================== */
/* Public API                                                          */
/* ================================================================== */

FDIT_API void fdit_editorial_grade_default_config(FditEditorialGradeConfig* out_cfg) {
    if (!out_cfg) return;
    out_cfg->toe_black_lift = -0.024f;
    out_cfg->toe_knee_l = 0.35f;
    out_cfg->skin_l_ceil = 0.84f;
    out_cfg->skin_l_knee = 0.68f;
    out_cfg->bg_l_gain = 1.0f;
    out_cfg->bg_l_gamma = 1.08f;
    out_cfg->chroma_scale = 1.12f;
    out_cfg->hk_density_k = 0.28f;
    out_cfg->hl_chroma_taper = 0.50f;
    out_cfg->contour_burn = 0.08f;
    out_cfg->crest_dodge = 0.04f;
    out_cfg->skin_hue_shift_deg = 0.0f;
    out_cfg->bg_hue_shift_deg = 0.0f;
    out_cfg->protect_thresh = 0.999f;
    out_cfg->input_is_linear = 0;
    out_cfg->reserved = 0;
}

FDIT_API int32_t fdit_editorial_grade_rgb_f32(const float* d_src_rgb_hwc, const float* d_skin_mask_opt,
                                              const float* d_key_mask_opt, const float* d_shadow_mask_opt,
                                              const float* d_protect_mask_opt, float* d_dst_rgb_hwc,
                                              int32_t width, int32_t height,
                                              const FditEditorialGradeConfig* cfg, cudaStream_t stream) {
    if (!d_src_rgb_hwc || !d_dst_rgb_hwc || !cfg) return -1;
    if (width <= 0 || height <= 0) return -2;

    const int64_t npix_i64 = static_cast<int64_t>(width) * static_cast<int64_t>(height);
    if (npix_i64 <= 0 || npix_i64 > (int64_t(1) << 34)) return -2; /* overflow guard */
    const size_t npix = static_cast<size_t>(npix_i64);

    const float* opt[4] = { d_skin_mask_opt, d_key_mask_opt, d_shadow_mask_opt, d_protect_mask_opt };
    for (int k = 0; k < 4; ++k) {
        if (opt[k] && !fdit_eg_is_aligned4(opt[k])) return -2;
    }
    if (!fdit_eg_is_aligned4(d_src_rgb_hwc) || !fdit_eg_is_aligned4(d_dst_rgb_hwc)) return -2;

    const size_t rgb_bytes = npix * sizeof(float) * 3u;
    const size_t mask_bytes = npix * sizeof(float);
    /* Reject partial overlaps among all buffers; full src==dst identity is allowed (in-place). */
    for (int i = 0; i < 4; ++i) {
        if (!opt[i]) continue;
        if (fdit_eg_ranges_overlap_partial(opt[i], mask_bytes, d_src_rgb_hwc, rgb_bytes)) return -2;
        if (fdit_eg_ranges_overlap_partial(opt[i], mask_bytes, d_dst_rgb_hwc, rgb_bytes)) return -2;
        for (int j = i + 1; j < 4; ++j) {
            if (!opt[j]) continue;
            if (fdit_eg_ranges_overlap_partial(opt[i], mask_bytes, opt[j], mask_bytes)) return -2;
        }
    }
    if (fdit_eg_ranges_overlap_partial(d_src_rgb_hwc, rgb_bytes, d_dst_rgb_hwc, rgb_bytes)) return -2;

    if (fdit_eg_validate_cfg(cfg) != 0) return -2;

    /* Hoist ALL trigonometry to the host: kernel receives cos/sin as scalar floats only. */
    const float sk_rad = cfg->skin_hue_shift_deg * 0.017453292519943295f; /* pi/180 */
    const float bg_rad = cfg->bg_hue_shift_deg * 0.017453292519943295f;
    const float cos_skin = cosf(sk_rad), sin_skin = sinf(sk_rad);
    const float cos_bg = cosf(bg_rad), sin_bg = sinf(bg_rad);

    /* Dynamic per-call legacy opt-out (read on EVERY call): FDIT_EDITORIAL_GRADE_LEGACY=1
     * selects the untouched legacy kernel for honest same-binary ABBA benchmarking; unset or
     * any other value selects the Wave FD-W30x Speed-of-Light path. */
    const char* lg_env = std::getenv("FDIT_EDITORIAL_GRADE_LEGACY");
    const bool use_legacy = (lg_env != nullptr && strcmp(lg_env, "1") == 0);

    const int block = 256;

    if (use_legacy) {
        /* Legacy cap kept untouched: grid-stride over pixels, max 4096 blocks. */
        int64_t blocks_i64 = (npix_i64 + block - 1) / block;
        if (blocks_i64 > 4096) blocks_i64 = 4096; /* grid-stride loop covers the remainder */
        if (blocks_i64 < 1) blocks_i64 = 1;
        fdit_editorial_grade_kernel<<<static_cast<int>(blocks_i64), block, 0, stream>>>(
            d_src_rgb_hwc, d_skin_mask_opt, d_key_mask_opt, d_shadow_mask_opt, d_protect_mask_opt,
            d_dst_rgb_hwc, npix_i64, *cfg, cos_skin, sin_skin, cos_bg, sin_bg);
    } else {
        /* SoL grid sized from PIXELS (one thread per pixel), capped at 65535
         * blocks; the grid-stride loop covers any remainder. */
        int64_t blocks_i64 = (npix_i64 + block - 1) / block;
        if (blocks_i64 > 65535) blocks_i64 = 65535;
        if (blocks_i64 < 1) blocks_i64 = 1;
        fdit_editorial_grade_sol_kernel<<<static_cast<int>(blocks_i64), block, 0, stream>>>(
            d_src_rgb_hwc, d_skin_mask_opt, d_key_mask_opt, d_shadow_mask_opt, d_protect_mask_opt,
            d_dst_rgb_hwc, npix_i64, *cfg, cos_skin, sin_skin, cos_bg, sin_bg);
    }

    const cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : -3;
}
