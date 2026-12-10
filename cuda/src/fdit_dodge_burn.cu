// fdit_dodge_burn.cu -- Wave FD-W21d implementation. Zero cudaMalloc/cudaFree/cudaDeviceSynchronize inside the API surface:
// a single fused grid-stride kernel, no synchronization => fully CUDA-Graph capture/replay safe and bit-exact across replays.

#include "fdit_dodge_burn.h"

#include <cuda_runtime.h>

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// ---------------------------------------------------------------------------
// Small helpers (all used; file-scope static => internal linkage; nm -g exports only the 2 FDIT_API symbols).
// ---------------------------------------------------------------------------

static __device__ __forceinline__ float fdit_db_clamp01(float x) {
    return fminf(fmaxf(x, 0.0f), 1.0f);
}

static __device__ __forceinline__ float fdit_db_srgb_to_lin(float u) {
    u = fmaxf(u, 0.0f); // clamp negative channels before decode (hostile RGB must never reach powf as a negative base)
    return (u <= 0.04045f) ? (u / 12.92f) : powf((u + 0.055f) / 1.055f, 2.4f);
}

static __device__ __forceinline__ float fdit_db_lin_to_srgb(float u) {
    u = fmaxf(u, 0.0f);
    return (u <= 0.0031308f) ? (12.92f * u) : (1.055f * powf(u, 1.0f / 2.4f) - 0.055f);
}

/* Exact Bjorn Ottosson OKLab coefficients, inlined float literals only (never host constexpr arrays). */
static __device__ __forceinline__ void fdit_db_rgb_to_oklab(float r, float g, float b, float& L, float& a, float& bb) {
    float l = 0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b;
    float m = 0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b;
    float s = 0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b;
    float lc = cbrtf(l), mc = cbrtf(m), sc = cbrtf(s);
    L = 0.2104542553f * lc + 0.7936177850f * mc - 0.0040720468f * sc;
    a = 1.9779984951f * lc - 2.4285922050f * mc + 0.4505937099f * sc;
    bb = 0.0259040371f * lc + 0.7827717662f * mc - 0.8086757660f * sc;
}

static __device__ __forceinline__ void fdit_db_oklab_to_rgb(float L, float a, float bb, float& r, float& g, float& bl) {
    float lc = L + 0.3963377774f * a + 0.2158037573f * bb;
    float mc = L - 0.1055613458f * a - 0.0638541728f * bb;
    float sc = L - 0.0894841775f * a - 1.2914855480f * bb;
    float l = lc * lc * lc, m = mc * mc * mc, s = sc * sc * sc;
    r = +4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s;
    g = -1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s;
    bl = -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s;
}

/* Gamut membership with the standard OKLab blue-edge concavity tolerance [-1e-6, 1+1e-6]. */
static __device__ __forceinline__ int fdit_db_rgb_in_gamut(float r, float g, float b) {
    return isfinite(r) && isfinite(g) && isfinite(b) && r >= -1e-6f && g >= -1e-6f && b >= -1e-6f &&
           r <= 1.0f + 1e-6f && g <= 1.0f + 1e-6f && b <= 1.0f + 1e-6f;
}

/* clamp01 smoothstep helper (CUDA has no device smoothstep builtin). No trig anywhere => STACK:0 LOCAL:0 on sm_80 & sm_120. */
static __device__ __forceinline__ float fdit_db_smoothstep(float edge0, float edge1, float x) {
    float t = fminf(fmaxf((x - edge0) / (edge1 - edge0), 0.0f), 1.0f); /* clamp01 */
    return t * t * (3.0f - 2.0f * t);
}

/* Sanitize a mask sample: non-finite -> 0; clamp finite to [0,1] (negative masks would invert the sculpt). */
static __device__ __forceinline__ float fdit_db_san_mask(float v) {
    return isfinite(v) ? fminf(fmaxf(v, 0.0f), 1.0f) : 0.0f;
}

// Returns true iff the byte ranges overlap. Any uintptr wraparound is treated conservatively as an overlap (rejected by callers).
static bool fdit_db_ranges_overlap(uintptr_t a_start, uintptr_t a_bytes, uintptr_t b_start, uintptr_t b_bytes) {
    if (a_bytes == 0u || b_bytes == 0u) return false;
    const uintptr_t umax = ~(uintptr_t)0;
    if (a_bytes > umax - a_start) return true; // a_start + a_bytes would wrap => conservative overlap
    if (b_bytes > umax - b_start) return true; // b_start + b_bytes would wrap => conservative overlap
    const uintptr_t a_end = a_start + a_bytes;
    const uintptr_t b_end = b_start + b_bytes;
    return (a_start < b_end) && (b_start < a_end);
}

static bool fdit_db_ptr_aligned4(const void* p) {
    return ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u);
}

// ---------------------------------------------------------------------------
// Fused grid-stride kernel: static __global__ at file scope OUTSIDE any anonymous namespace.
// No __restrict__ on src/dst (dst==src in-place allowed); exact 3x uint32_t guarded passthrough when dst != src.
// ---------------------------------------------------------------------------
static __global__ void fdit_dodge_burn_kernel(const float* src, const float* dodge_m, const float* burn_m,
                                              const float* protect_m, float* dst, size_t n_pixels,
                                              FditDodgeBurnConfig cfg) {
    const float ds = cfg.dodge_strength;
    const float bs = cfg.burn_strength;
    const float dceil = cfg.dodge_l_ceil;
    const float bflo = cfg.burn_l_floor;
    const float cboost = cfg.burn_chroma_boost;
    const float ctaper = cfg.dodge_chroma_taper;
    const float opac = cfg.opacity;
    const float pthresh = cfg.protect_thresh;
    const int linear_in = (cfg.input_is_linear != 0);

    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n_pixels; i += (size_t)gridDim.x * blockDim.x) {
        const size_t base = 3u * i; // size_t indexing throughout

        // Load + sanitize RGB: non-finite -> 0, clamp to [0,1] in BOTH sRGB & linear modes (3e38f safe).
        auto san_rgb = [](float v) { return isfinite(v) ? fminf(fmaxf(v, 0.0f), 1.0f) : 0.0f; };
        float r = san_rgb(src[base + 0]);
        float g = san_rgb(src[base + 1]);
        float b = san_rgb(src[base + 2]);

        // Masks: non-finite -> 0; missing mask pointers behave as all-zero.
        float dm = dodge_m ? fdit_db_san_mask(dodge_m[i]) : 0.0f;
        float bm = burn_m ? fdit_db_san_mask(burn_m[i]) : 0.0f;
        float pm = protect_m ? fdit_db_san_mask(protect_m[i]) : 0.0f; // sanitized (+Inf/NaN -> 0 => unprotected)

        // Exact 0-ULP passthrough: neutral strengths OR protect >= thresh OR opacity <= 0 OR both masks <= 0.
        // Guarded by dst != src so the in-place case skips the write entirely (bit-exact trivially).
        if ((ds <= 0.0f && bs <= 0.0f && cboost <= 0.0f && ctaper <= 0.0f) ||
            pm >= pthresh || opac <= 0.0f || (dm <= 0.0f && bm <= 0.0f)) {
            if (dst != src) {
                uint32_t* d32 = reinterpret_cast<uint32_t*>(dst);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(src);
                d32[base + 0] = s32[base + 0];
                d32[base + 1] = s32[base + 1];
                d32[base + 2] = s32[base + 2];
            }
            continue;
        }

        if (!linear_in) { r = fdit_db_srgb_to_lin(r); g = fdit_db_srgb_to_lin(g); b = fdit_db_srgb_to_lin(b); }
        r = fdit_db_clamp01(r); g = fdit_db_clamp01(g); b = fdit_db_clamp01(b); // re-clamp after decode

        const float L0 = r, G0 = g, B0 = b; // remember original linear color for the opacity blend

        float L, a, bb;
        fdit_db_rgb_to_oklab(r, g, b, L, a, bb);

        // Asymmetric midtone-weighted sculpt weights.
        const float w_dodge = dm * (1.0f - fdit_db_smoothstep(dceil - 0.15f, dceil, L)) * fdit_db_smoothstep(0.05f, 0.25f, L);
        const float w_burn = bm * fdit_db_smoothstep(bflo, bflo + 0.15f, L) * (1.0f - fdit_db_smoothstep(0.75f, 0.95f, L));

        /* Default: untouched linear color (identity under the opacity blend). When BOTH sculpt weights are
           non-positive there is nothing to sculpt -- bypass OKLab+bisect entirely so concave blue-edge pixels
           never get clipped by the chroma projection. */
        float pr = L0, pg = G0, pb = B0;
        if (w_dodge > 0.0f || w_burn > 0.0f) {
            const float dL = ds * w_dodge * (1.0f - L) - bs * w_burn * L;
            const float L_new = fdit_db_clamp01(L + dL);

            // Hue-locked chroma: boost on burn crests, taper on dodge crests; then fixed-L chroma gamut bisection.
            float cscale = fminf(fmaxf(1.0f + cboost * w_burn - ctaper * w_dodge, 0.2f), 1.8f);
            float a1 = a * cscale, b1 = bb * cscale;

            { // Fixed-L chroma bisection toward neutral black (always in gamut at t=0): 22 iterations keeps the
              // projected color accurate well below the 3e-5 parity budget. No local arrays, no trig.
                float rr, gg, bl2;
                fdit_db_oklab_to_rgb(L_new, a1, b1, rr, gg, bl2);
                if (!fdit_db_rgb_in_gamut(rr, gg, bl2)) {
                    float lo = 0.0f, hi = 1.0f;
                    for (int k = 0; k < 22; ++k) {
                        const float mid = 0.5f * (lo + hi);
                        fdit_db_oklab_to_rgb(L_new, a1 * mid, b1 * mid, rr, gg, bl2);
                        if (fdit_db_rgb_in_gamut(rr, gg, bl2)) lo = mid; else hi = mid;
                    }
                    a1 *= lo; b1 *= lo;
                }
            }

            fdit_db_oklab_to_rgb(L_new, a1, b1, pr, pg, pb);
        }

        // Blend with opacity in linear light against the original (sanitized/clamped) linear color.
        pr = L0 + (pr - L0) * opac;
        pg = G0 + (pg - G0) * opac;
        pb = B0 + (pb - B0) * opac;

        if (!linear_in) { pr = fdit_db_lin_to_srgb(pr); pg = fdit_db_lin_to_srgb(pg); pb = fdit_db_lin_to_srgb(pb); }

        dst[base + 0] = fdit_db_clamp01(isfinite(pr) ? pr : 0.0f);
        dst[base + 1] = fdit_db_clamp01(isfinite(pg) ? pg : 0.0f);
        dst[base + 2] = fdit_db_clamp01(isfinite(pb) ? pb : 0.0f);
    }
}

// ---------------------------------------------------------------------------
// Wave FD-W31k Speed-of-Light path: MUFU transfer/cbrt helpers + template-specialized kernel.
// Selected by fdit_dodge_burn_apply_rgb_f32 unless FDIT_DODGE_BURN_LEGACY == "1" (read on EVERY call).
// ---------------------------------------------------------------------------

/* Halley-refined MUFU cbrt for nonnegative linear RGB: exp(log(ax)/3) + one Halley step on y^3 = ax.
   !(ax > 0) -> 0.0f covers ax == 0 (and any hostile NaN) exactly like cbrtf(0) for our clamped inputs. */
static __device__ __forceinline__ float fdit_db_mufu_cbrt(float x) {
    const float ax = fabsf(x);
    if (!(ax > 0.0f)) return 0.0f;
    const float y = __expf(__logf(ax) * (1.0f / 3.0f));
    const float y3 = y * y * y;
    return y * (y3 + 2.0f * ax) / (2.0f * y3 + ax); // Halley refinement: y*(y^3+2x)/(2y^3+x)
}

/* MUFU split-exponent sRGB decode: t^2.4 = t*t*exp(0.4*log(t)) on the curved segment. */
static __device__ __forceinline__ float fdit_db_srgb_to_lin_mufu(float u) {
    u = fmaxf(u, 0.0f); // clamp negative channels before decode (hostile RGB must never reach log as a negative base)
    if (u <= 0.04045f) return u / 12.92f; // exact mirror of the legacy linear segment
    const float t = (u + 0.055f) / 1.055f;
    return t * t * __expf(0.4f * __logf(t));
}

/* MUFU linear->sRGB encode: u^(5/12) = sqrt(u)*exp(-log(u)/12) on the curved segment. */
static __device__ __forceinline__ float fdit_db_lin_to_srgb_mufu(float u) {
    u = fmaxf(u, 0.0f);
    if (u <= 0.0031308f) return 12.92f * u; // exact mirror of the legacy linear segment
    return 1.055f * sqrtf(u) * __expf((-1.0f / 12.0f) * __logf(u)) - 0.055f;
}

/* OKLab forward transform with the Halley-refined MUFU cbrt (identical coefficients to the legacy path). */
static __device__ __forceinline__ void fdit_db_rgb_to_oklab_mufu(float r, float g, float b, float& L, float& a, float& bb) {
    float l = 0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b;
    float m = 0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b;
    float s = 0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b;
    const float lc = fdit_db_mufu_cbrt(l), mc = fdit_db_mufu_cbrt(m), sc = fdit_db_mufu_cbrt(s);
    L = 0.2104542553f * lc + 0.7936177850f * mc - 0.0040720468f * sc;
    a = 1.9779984951f * lc - 2.4285922050f * mc + 0.4505937099f * sc;
    bb = 0.0259040371f * lc + 0.7827717662f * mc - 0.8086757660f * sc;
}

/* Smoothstep with precomputed inverse edge width: zero per-pixel fdiv. */
static __device__ __forceinline__ float fdit_db_smoothstep_invw(float inv_w, float edge0, float x) {
    float t = fminf(fmaxf((x - edge0) * inv_w, 0.0f), 1.0f); /* clamp01 */
    return t * t * (3.0f - 2.0f * t);
}

/* Fixed-L chroma projection row with Horner/FMA precomputation: lc/mc/sc are each ONE fma(mid, row_coef, L_new).
   Row coefficients cl/cm/cs fold (ca*a1 + cb*b1) ONCE per pixel instead of re-multiplying a1*mid / b1*mid per row
   on every one of the 22 bisection iterations. */
static __device__ __forceinline__ void fdit_db_oklab_row_scaled(float L_new, float cl, float cm, float cs, float mid,
                                                                float& r, float& g, float& bl) {
    const float lc = fmaf(mid, cl, L_new);
    const float mc = fmaf(mid, cm, L_new);
    const float sc = fmaf(mid, cs, L_new);
    const float l = lc * lc * lc, m = mc * mc * mc, s = sc * sc * sc;
    r = +4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s;
    g = -1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s;
    bl = -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s;
}

/* Raw-bit guarded passthrough store (in-place dst==src skips the write entirely => bit-exact trivially). */
static __device__ __forceinline__ void fdit_db_raw_copy_px(const float* src, float* dst, size_t base) {
    if (dst != src) {
        uint32_t* d32 = reinterpret_cast<uint32_t*>(dst);
        const uint32_t* s32 = reinterpret_cast<const uint32_t*>(src);
        d32[base + 0] = s32[base + 0];
        d32[base + 1] = s32[base + 1];
        d32[base + 2] = s32[base + 2];
    }
}

// Template-specialized SoL kernel: kLinear selects the transfer-function path at compile time (no per-pixel branch).
// Host fast path guarantees opacity > 0, non-neutral strengths and at least one sculpt mask pointer, so the only
// remaining passthrough conditions are the two sparse early mask checks below.
template <bool kLinear>
static __global__ void fdit_dodge_burn_sol_kernel(const float* src, const float* dodge_m, const float* burn_m,
                                                  const float* protect_m, float* dst, size_t n_pixels,
                                                  FditDodgeBurnConfig cfg) {
    const float ds = cfg.dodge_strength;
    const float bs = cfg.burn_strength;
    const float dceil = cfg.dodge_l_ceil;
    const float bflo = cfg.burn_l_floor;
    const float cboost = cfg.burn_chroma_boost;
    const float ctaper = cfg.dodge_chroma_taper;
    const float opac = cfg.opacity;
    const float pthresh = cfg.protect_thresh;
    const float inv_dband = 1.0f / 0.15f; // dodge ceiling band width 0.15 -> precomputed inverse (zero fdiv)
    const float inv_bband = 1.0f / 0.15f; // burn floor band width 0.15
    const float inv_midw = 1.0f / 0.20f;  // midtone ramp width 0.25 - 0.05
    const float inv_hiw = 1.0f / 0.20f;   // highlight ramp width 0.95 - 0.75

    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n_pixels; i += (size_t)gridDim.x * blockDim.x) {
        const size_t base = 3u * i; // size_t indexing throughout

        /* Sparse early mask check BEFORE loading src RGB and BEFORE protect_m: both masks <= 0 after sanitize =>
           exact raw-bit passthrough only (skips the protect_m DRAM read AND the src RGB load on in-place pixels). */
        const float dm = dodge_m ? fdit_db_san_mask(__ldg(dodge_m + i)) : 0.0f;
        const float bm = burn_m ? fdit_db_san_mask(__ldg(burn_m + i)) : 0.0f;
        if (dm <= 0.0f && bm <= 0.0f) { fdit_db_raw_copy_px(src, dst, base); continue; }

        /* Protect early-out: pm >= thresh => exact raw-bit passthrough (pm sanitized first: NaN/Inf -> 0). */
        const float pm = protect_m ? fdit_db_san_mask(__ldg(protect_m + i)) : 0.0f;
        if (pm >= pthresh) { fdit_db_raw_copy_px(src, dst, base); continue; }

        // Load + sanitize RGB: non-finite -> 0, clamp to [0,1] in BOTH modes (3e38f safe).
        float r = isfinite(src[base + 0]) ? fminf(fmaxf(src[base + 0], 0.0f), 1.0f) : 0.0f;
        float g = isfinite(src[base + 1]) ? fminf(fmaxf(src[base + 1], 0.0f), 1.0f) : 0.0f;
        float b = isfinite(src[base + 2]) ? fminf(fmaxf(src[base + 2], 0.0f), 1.0f) : 0.0f;

        if (!kLinear) { r = fdit_db_srgb_to_lin_mufu(r); g = fdit_db_srgb_to_lin_mufu(g); b = fdit_db_srgb_to_lin_mufu(b); }
        r = fdit_db_clamp01(r); g = fdit_db_clamp01(g); b = fdit_db_clamp01(b); // re-clamp after decode

        const float L0 = r, G0 = g, B0 = b; // remember original linear color for the opacity blend

        float L, a, bb;
        fdit_db_rgb_to_oklab_mufu(r, g, b, L, a, bb);

        // Asymmetric midtone-weighted sculpt weights with precomputed inverse widths (zero per-pixel fdiv).
        const float w_dodge = dm * (1.0f - fdit_db_smoothstep_invw(inv_dband, dceil - 0.15f, L)) * fdit_db_smoothstep_invw(inv_midw, 0.05f, L);
        const float w_burn = bm * fdit_db_smoothstep_invw(inv_bband, bflo, L) * (1.0f - fdit_db_smoothstep_invw(inv_hiw, 0.75f, L));

        /* Default: untouched linear color (identity under the opacity blend). When BOTH sculpt weights are
           non-positive there is nothing to sculpt -- bypass OKLab+bisect entirely so concave blue-edge pixels
           never get clipped by the chroma projection. */
        float pr = L0, pg = G0, pb = B0;
        if (w_dodge > 0.0f || w_burn > 0.0f) {
            const float dL = ds * w_dodge * (1.0f - L) - bs * w_burn * L;
            const float L_new = fdit_db_clamp01(L + dL);

            // Hue-locked chroma: boost on burn crests, taper on dodge crests; then fixed-L chroma gamut bisection.
            float cscale = fminf(fmaxf(1.0f + cboost * w_burn - ctaper * w_dodge, 0.2f), 1.8f);
            float a1 = a * cscale, b1 = bb * cscale;

            { /* Fixed-L chroma gamut bisection toward neutral black (always in gamut at t=0): row coefficients
                 cl/cm/cs folded ONCE from (a1, b1) so each of the 22 iterations is 3 FMAs + cubics instead of
                 re-multiplying a1*mid / b1*mid per row. No local arrays, no trig. */
                const float cl = 0.3963377774f * a1 + 0.2158037573f * b1;
                const float cm = -0.1055613458f * a1 - 0.0638541728f * b1;
                const float cs = -0.0894841775f * a1 - 1.2914855480f * b1;

                float rr, gg, bl2;
                fdit_db_oklab_row_scaled(L_new, cl, cm, cs, 1.0f, rr, gg, bl2); // t=1 probe == legacy unscaled check
                if (!fdit_db_rgb_in_gamut(rr, gg, bl2)) {
                    float lo = 0.0f, hi = 1.0f;
                    for (int k = 0; k < 22; ++k) {
                        const float mid = 0.5f * (lo + hi);
                        fdit_db_oklab_row_scaled(L_new, cl, cm, cs, mid, rr, gg, bl2);
                        if (fdit_db_rgb_in_gamut(rr, gg, bl2)) lo = mid; else hi = mid;
                    }
                    a1 *= lo; b1 *= lo;
                }
            }

            fdit_db_oklab_to_rgb(L_new, a1, b1, pr, pg, pb);
        }

        // Blend with opacity in linear light against the original (sanitized/clamped) linear color.
        pr = L0 + (pr - L0) * opac;
        pg = G0 + (pg - G0) * opac;
        pb = B0 + (pb - B0) * opac;

        if (!kLinear) { pr = fdit_db_lin_to_srgb_mufu(pr); pg = fdit_db_lin_to_srgb_mufu(pg); pb = fdit_db_lin_to_srgb_mufu(pb); }

        dst[base + 0] = fdit_db_clamp01(isfinite(pr) ? pr : 0.0f);
        dst[base + 1] = fdit_db_clamp01(isfinite(pg) ? pg : 0.0f);
        dst[base + 2] = fdit_db_clamp01(isfinite(pb) ? pb : 0.0f);
    }
}

// ---------------------------------------------------------------------------
// Host API surface.
// ---------------------------------------------------------------------------

FDIT_API void fdit_dodge_burn_default_config(FditDodgeBurnConfig* out_cfg) {
    if (!out_cfg) return; // NULL-safe no-op
    out_cfg->dodge_strength = 0.07f;     // 35% of 3D sculpt
    out_cfg->burn_strength = 0.13f;      // 65% of 3D sculpt
    out_cfg->dodge_l_ceil = 0.84f;       // anti-glare ceiling
    out_cfg->burn_l_floor = 0.12f;       // anti-crush floor
    out_cfg->burn_chroma_boost = 0.12f;
    out_cfg->dodge_chroma_taper = 0.25f;
    out_cfg->opacity = 1.0f;
    out_cfg->protect_thresh = 0.999f;
    out_cfg->input_is_linear = 0;
    out_cfg->reserved0 = 0;
    out_cfg->reserved1 = 0;
    out_cfg->reserved2 = 0;
}

static int fdit_db_validate_cfg(const FditDodgeBurnConfig* c) {
    if (!isfinite(c->dodge_strength) || c->dodge_strength < 0.0f || c->dodge_strength > 0.5f) return -2;
    if (!isfinite(c->burn_strength) || c->burn_strength < 0.0f || c->burn_strength > 0.5f) return -2;
    if (!isfinite(c->dodge_l_ceil) || c->dodge_l_ceil < 0.60f || c->dodge_l_ceil > 0.98f) return -2;
    if (!isfinite(c->burn_l_floor) || c->burn_l_floor < 0.02f || c->burn_l_floor > 0.40f) return -2;
    if (!(c->burn_l_floor < c->dodge_l_ceil)) return -2; // degenerate / inverted band rejected outright
    if (!isfinite(c->burn_chroma_boost) || c->burn_chroma_boost < 0.0f || c->burn_chroma_boost > 0.5f) return -2;
    if (!isfinite(c->dodge_chroma_taper) || c->dodge_chroma_taper < 0.0f || c->dodge_chroma_taper > 0.6f) return -2;
    if (!isfinite(c->opacity) || c->opacity < 0.0f || c->opacity > 1.0f) return -2;
    if (!isfinite(c->protect_thresh) || c->protect_thresh < 0.5f || c->protect_thresh > 1.0f) return -2;
    if (c->input_is_linear != 0 && c->input_is_linear != 1) return -2;
    if (c->reserved0 != 0 || c->reserved1 != 0 || c->reserved2 != 0) return -2;
    return 0;
}

FDIT_API int32_t fdit_dodge_burn_apply_rgb_f32(const float* d_src_rgb_hwc, const float* d_dodge_mask_opt,
                                               const float* d_burn_mask_opt, const float* d_protect_mask_opt,
                                               float* d_dst_rgb_hwc, int32_t width, int32_t height,
                                               const FditDodgeBurnConfig* cfg, cudaStream_t stream) {
    // -1: NULL required pointers.
    if (!d_src_rgb_hwc || !d_dst_rgb_hwc || !cfg) return -1;

    // -2: invalid dims / overflow.
    if (width <= 0 || height <= 0) return -2;
    const size_t n_pixels = (size_t)(uint32_t)width * (size_t)(uint32_t)height; // positive dims cast safely to size_t
    const size_t umax = ~(size_t)0;
    if (n_pixels > umax / 3u) return -2;          // would overflow the float-element count
    if (n_pixels > umax / (3u * sizeof(float))) return -2; // would overflow the byte count

    // -2: misalignment (<4B) on every pointer we touch.
    if (!fdit_db_ptr_aligned4(d_src_rgb_hwc)) return -2;
    if (!fdit_db_ptr_aligned4(d_dst_rgb_hwc)) return -2;
    if (d_dodge_mask_opt && !fdit_db_ptr_aligned4(d_dodge_mask_opt)) return -2;
    if (d_burn_mask_opt && !fdit_db_ptr_aligned4(d_burn_mask_opt)) return -2;
    if (d_protect_mask_opt && !fdit_db_ptr_aligned4(d_protect_mask_opt)) return -2;

    // -2: invalid / non-finite cfg (includes burn_l_floor >= dodge_l_ceil and reserved != 0).
    if (fdit_db_validate_cfg(cfg) != 0) return -2;

    // -2: overlap policy: dst == src (in-place) allowed; ANY dst-vs-mask overlap rejected (partial or full);
    // any other src-vs-dst partial overlap rejected. Mask buffers are read-only inputs, so src-vs-mask overlap is harmless.
    const size_t rgb_bytes = n_pixels * 3u * sizeof(float);
    const size_t mask_bytes = n_pixels * sizeof(float);
    const uintptr_t dstart = reinterpret_cast<uintptr_t>(d_dst_rgb_hwc);
    const uintptr_t sstart = reinterpret_cast<uintptr_t>(d_src_rgb_hwc);
    if (d_dodge_mask_opt && fdit_db_ranges_overlap(dstart, rgb_bytes, reinterpret_cast<uintptr_t>(d_dodge_mask_opt), mask_bytes)) return -2;
    if (d_burn_mask_opt && fdit_db_ranges_overlap(dstart, rgb_bytes, reinterpret_cast<uintptr_t>(d_burn_mask_opt), mask_bytes)) return -2;
    if (d_protect_mask_opt && fdit_db_ranges_overlap(dstart, rgb_bytes, reinterpret_cast<uintptr_t>(d_protect_mask_opt), mask_bytes)) return -2;
    if (d_dst_rgb_hwc != d_src_rgb_hwc && fdit_db_ranges_overlap(sstart, rgb_bytes, dstart, rgb_bytes)) return -2;

    /* Dynamic per-call rollback (never cached): FDIT_DODGE_BURN_LEGACY is read on EVERY call. Exactly "1" runs the
       untouched legacy fdit_dodge_burn_kernel verbatim for honest ABBA benchmarking; any other value runs the SoL path. */
    const char* legacy_env = std::getenv("FDIT_DODGE_BURN_LEGACY");
    const bool legacy_path = (legacy_env != nullptr && strcmp(legacy_env, "1") == 0);

    if (!legacy_path) {
        /* Host zero-effect fast path (SoL only): opacity <= 0 OR neutral strengths OR both sculpt masks NULL =>
           every pixel is an exact 0-ULP passthrough, so skip the kernel entirely. In-place returns immediately
           (0 pixels touched, exact 0-ULP trivially); out-of-place does ONE graph-capture-safe D2D memcpy at the
           full GDDR7 roofline. */
        const bool neutral_strengths = (cfg->dodge_strength <= 0.0f && cfg->burn_strength <= 0.0f &&
                                        cfg->burn_chroma_boost <= 0.0f && cfg->dodge_chroma_taper <= 0.0f);
        if (cfg->opacity <= 0.0f || neutral_strengths || (!d_dodge_mask_opt && !d_burn_mask_opt)) {
            if (d_dst_rgb_hwc == d_src_rgb_hwc) return 0; // in-place: nothing to do, exact 0-ULP trivially
            const cudaError_t c_err = cudaMemcpyAsync(d_dst_rgb_hwc, d_src_rgb_hwc, rgb_bytes, cudaMemcpyDeviceToDevice, stream);
            if (c_err != cudaSuccess) return -3; // copy error only; never synchronize here (graph-safe)
            return 0;
        }
    }

    // Launch: grid-stride fused kernel. ZERO cudaMalloc / cudaFree / cudaDeviceSynchronize => CUDA-Graph safe.
    const int block = 256;
    size_t grid_needed = (n_pixels + (size_t)block - 1u) / (size_t)block;
    if (grid_needed > (size_t)1048576u) grid_needed = (size_t)1048576u; // cap; grid-stride loop covers the remainder
    const dim3 grid((unsigned)grid_needed);
    if (legacy_path) {
        fdit_dodge_burn_kernel<<<grid, block, 0, stream>>>(d_src_rgb_hwc, d_dodge_mask_opt, d_burn_mask_opt,
                                                           d_protect_mask_opt, d_dst_rgb_hwc, n_pixels, *cfg);
    } else if (cfg->input_is_linear != 0) {
        fdit_dodge_burn_sol_kernel<true><<<grid, block, 0, stream>>>(d_src_rgb_hwc, d_dodge_mask_opt, d_burn_mask_opt,
                                                                     d_protect_mask_opt, d_dst_rgb_hwc, n_pixels, *cfg);
    } else {
        fdit_dodge_burn_sol_kernel<false><<<grid, block, 0, stream>>>(d_src_rgb_hwc, d_dodge_mask_opt, d_burn_mask_opt,
                                                                      d_protect_mask_opt, d_dst_rgb_hwc, n_pixels, *cfg);
    }
    if (cudaGetLastError() != cudaSuccess) return -3; // launch error only; never synchronize here (graph-safe)
    return 0;
}
