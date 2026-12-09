/* ============================================================================
 * fdit_mask_bank.cu -- Wave FD-W18a implementation.
 *
 * Design rules honored here:
 *   - 0-byte workspace: NO cudaMalloc / cudaMemcpy / cudaMemcpyToSymbol anywhere.
 *     Config structs are passed BY VALUE into kernels (embedded in launch
 *     parameters), so every entry point is 100% CUDA-Graph capture/replay safe.
 *   - All __global__ kernels are static at file scope OUTSIDE any anonymous
 *     namespace; only cosf/sinf-style primitives are used (never sincosf).
 *   - Strict guards: NULL (-1), invalid dims / ranges / alignment (-1),
 *     forbidden overlaps (-2). Exact in-place dst==src (grade) and exact
 *     out==a (algebra) are explicitly allowed.
 * ==========================================================================*/

#include "fdit_mask_bank.h"

#include <cuda_runtime_api.h>

/* ---------------------------------------------------------------------------
 * Small shared constants / helpers (device side). Every helper below is used
 * by at least one kernel (no unused-function warnings under -Wall -Wextra).
 * ------------------------------------------------------------------------*/

#define FDIT_PI_F 3.14159265358979323846f

__device__ __forceinline__ float fdit_clamp01(float x) {
    return fminf(fmaxf(x, 0.0f), 1.0f);
}

/* NaN/Inf sanitizer: non-finite inputs become neutral black (0.0). */
__device__ __forceinline__ float fdit_fin(float x) {
    return isfinite(x) ? x : 0.0f;
}

__device__ __forceinline__ float fdit_smoothstep(float edge0, float edge1, float x) {
    float t = fdit_clamp01((x - edge0) / (edge1 - edge0));
    return t * t * (3.0f - 2.0f * t);
}

/* sRGB <-> linear (constants mirrored exactly by the FP64 CPU reference). */
__device__ __forceinline__ float fdit_srgb_to_linear(float c) {
    c = fdit_clamp01(c);
    return (c <= 0.04045f) ? c * (1.0f / 12.92f)
                           : powf((c + 0.055f) * (1.0f / 1.055f), 2.4f);
}

__device__ __forceinline__ float fdit_linear_to_srgb(float c) {
    c = fmaxf(c, 0.0f);
    return (c <= 0.0031308f) ? 12.92f * c
                             : 1.055f * powf(c, 1.0f / 2.4f) - 0.055f;
}

/* Linear RGB -> Ottosson Oklab (L,a,b). */
__device__ __forceinline__ void fdit_rgb_to_oklab(float r, float g, float b,
                                                  float* L, float* A, float* B) {
    /* Exact Ottosson M1 rows (NOT transposed): each row sums to 1 so white maps to L=1,A=B=0. */
    float l = 0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b;
    float m = 0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b;
    float s = 0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b;
    float lc = cbrtf(l), mc = cbrtf(m), sc = cbrtf(s);
    *L = 0.2104542553f * lc + 0.7936177850f * mc - 0.0040720468f * sc;
    *A = 1.9779984951f * lc - 2.4285922050f * mc + 0.4505937099f * sc;
    *B = 0.0259040371f * lc + 0.7827717662f * mc - 0.8086757660f * sc;
}

/* Oklab -> linear RGB; returns 1 when every channel lands inside [0,1]. */
__device__ __forceinline__ int fdit_oklab_to_rgb_in_gamut(float L, float A, float B,
                                                          float* r, float* g, float* b) {
    float l_ = L + 0.3963377774f * A + 0.2158037573f * B;
    float m_ = L - 0.1055613458f * A - 0.0638541728f * B;
    float s_ = L - 0.0894841775f * A - 1.2914855480f * B;
    float l = l_ * l_ * l_, m = m_ * m_ * m_, s = s_ * s_ * s_;
    float rr =  4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s;
    float gg = -1.2684380046f * l + 2.6097574011f * m - 0.3413193963f * s;
    float bb = -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s;
    int ok = (rr >= 0.0f && rr <= 1.0f && gg >= 0.0f && gg <= 1.0f &&
              bb >= 0.0f && bb <= 1.0f) ? 1 : 0;
    *r = rr; *g = gg; *b = bb;
    return ok;
}

/* Gamut-safe Oklab -> linear RGB from PRE-ROTATED A,B (hue rotation is hoisted
 * out of this hot path by the caller -- no per-pixel atan2/cos/sin here).
 * If the chroma leaves [0,1] it is binary-scaled via a deterministic
 * fixed-iteration bisection on t in [0,1] (the FP64 CPU reference mirrors this
 * exact loop for parity). */
__device__ __forceinline__ void fdit_oklab_to_rgb_gamut_safe_ab(float L, float A, float B,
                                                                float* r, float* g, float* b) {
    L = fdit_clamp01(L);
    A = fdit_fin(A); B = fdit_fin(B);
    float lo_t = 0.0f, hi_t = 1.0f;   /* t=lo always in gamut (neutral gray) */
    float rr = 0.0f, gg = 0.0f, bb = 0.0f;
    if (!fdit_oklab_to_rgb_in_gamut(L, A, B, &rr, &gg, &bb)) {
        for (int i = 0; i < 32; ++i) {
            float mid = 0.5f * (lo_t + hi_t);
            if (fdit_oklab_to_rgb_in_gamut(L, A * mid, B * mid, &rr, &gg, &bb)) lo_t = mid;
            else hi_t = mid;
        }
        fdit_oklab_to_rgb_in_gamut(L, A * lo_t, B * lo_t, &rr, &gg, &bb);
    }
    *r = rr; *g = gg; *b = bb;
}

/* ---------------------------------------------------------------------------
 * Kernel 1: TK9 luminosity masks in perceptual OkL space.
 * ------------------------------------------------------------------------*/
static __global__ void fdit_k_luma_mask(const float* __restrict__ src,
                                        float* __restrict__ dst,
                                        int n_px, FditLumaMaskConfig cfg) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)n_px) return;

    const float* p = src + idx * 3u;
    /* Sanitize NaN/Inf source samples before any decode/OkLab math. */
    const float sr = fdit_fin(p[0]), sg = fdit_fin(p[1]), sb = fdit_fin(p[2]);
    float lin_r = cfg.input_is_linear ? sr : fdit_srgb_to_linear(sr);
    float lin_g = cfg.input_is_linear ? sg : fdit_srgb_to_linear(sg);
    float lin_b = cfg.input_is_linear ? sb : fdit_srgb_to_linear(sb);

    float L, A, B;
    fdit_rgb_to_oklab(lin_r, lin_g, lin_b, &L, &A, &B);
    L = fdit_clamp01(L);

    float k = (float)cfg.degree;
    float m = 0.0f;
    switch (cfg.mode) {
    case FDIT_LUMO_LIGHTS:                       /* L_k = pow(L, k)        */
        m = powf(L, k);
        break;
    case FDIT_LUMO_DARKS:                        /* D_k = pow(1-L, k)      */
        m = powf(1.0f - L, k);
        break;
    case FDIT_LUMO_MIDTONES: {                   /* peak-normalized to 1.0 */
        if (cfg.degree == 1) {
            m = 4.0f * L * (1.0f - L);           /* degenerate k==1 case   */
        } else {
            float base = 1.0f - powf(L, k) - powf(1.0f - L, k);
            float peak = 1.0f - powf(2.0f, 1.0f - k);   /* value at L=0.5  */
            m = base / peak;
        }
        break;
    }
    default: {                                   /* Gaussian zone          */
        float zc = (cfg.zone_width > 1e-6f) ? (L - cfg.zone_center) / cfg.zone_width : 0.0f;
        m = expf(-0.5f * zc * zc);
        break;
    }
    }

    dst[idx] = powf(fdit_clamp01(m), cfg.gamma);
}

/* ---------------------------------------------------------------------------
 * Kernel 2: OKLCh color-range qualifier mask.
 * circular hue Gaussian * smoothstep chroma band * smoothstep luma band * strength
 * ------------------------------------------------------------------------*/
static __global__ void fdit_k_color_qualifier(const float* __restrict__ src,
                                              float* __restrict__ dst,
                                              int n_px, FditColorQualConfig cfg) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)n_px) return;

    const float* p = src + idx * 3u;
    /* Sanitize NaN/Inf source samples before any decode/OkLab math. */
    const float sr = fdit_fin(p[0]), sg = fdit_fin(p[1]), sb = fdit_fin(p[2]);
    float lin_r = cfg.input_is_linear ? sr : fdit_srgb_to_linear(sr);
    float lin_g = cfg.input_is_linear ? sg : fdit_srgb_to_linear(sg);
    float lin_b = cfg.input_is_linear ? sb : fdit_srgb_to_linear(sb);

    float L, A, B;
    fdit_rgb_to_oklab(lin_r, lin_g, lin_b, &L, &A, &B);

    float C = sqrtf(A * A + B * B);
    float h_deg = atan2f(B, A) * (180.0f / FDIT_PI_F);

    /* circular hue distance in degrees, wrapped into [-180, 180) */
    float dh = h_deg - cfg.hue_center_deg;
    dh = fmodf(dh + 540.0f, 360.0f) - 180.0f;

    float hue_g = expf(-0.5f * (dh / cfg.hue_width_deg) * (dh / cfg.hue_width_deg));

    /* Clamp cs_lo >= 0: neutral gray (C ~ 2e-8 from atan2/M1 rounding noise)
     * must never leak through a negative lower edge of the chroma band. */
    float cs_lo = fmaxf(cfg.chroma_min - cfg.chroma_softness, 0.0f);
    float cs_hi = cfg.chroma_min + cfg.chroma_softness;
    float cm_lo = cfg.chroma_max - cfg.chroma_softness;
    float cm_hi = cfg.chroma_max + cfg.chroma_softness;
    float chroma_band = fdit_smoothstep(cs_lo, cs_hi, C) *
                        (1.0f - fdit_smoothstep(cm_lo, cm_hi, C));

    float ls_lo = cfg.luma_min - cfg.luma_softness;
    float ls_hi = cfg.luma_min + cfg.luma_softness;
    float lm_lo = cfg.luma_max - cfg.luma_softness;
    float lm_hi = cfg.luma_max + cfg.luma_softness;
    float luma_band = fdit_smoothstep(ls_lo, ls_hi, L) *
                      (1.0f - fdit_smoothstep(lm_lo, lm_hi, L));

    dst[idx] = fdit_clamp01(hue_g * chroma_band * luma_band * cfg.strength);
}

/* ---------------------------------------------------------------------------
 * Kernel 3: mask algebra with optional feather gamma reshape.
 * ------------------------------------------------------------------------*/
static __global__ void fdit_k_mask_algebra(const float* a_in,
                                           const float* __restrict__ b_in_opt,
                                           float* out,
                                           int n_px, int op, float feather_gamma) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)n_px) return;

    /* Sanitize NaN/Inf mask inputs before any algebra (non-finite -> 0). */
    float a = fdit_clamp01(fdit_fin(a_in[idx]));
    float b = (b_in_opt != nullptr) ? fdit_clamp01(fdit_fin(b_in_opt[idx])) : 0.0f;
    float m;

    switch (op) {
    case FDIT_MASK_OP_INTERSECT: m = a * b;                          break;
    case FDIT_MASK_OP_SUBTRACT:  m = a * (1.0f - b);                 break;
    case FDIT_MASK_OP_UNION:     m = 1.0f - (1.0f - a) * (1.0f - b); break;
    case FDIT_MASK_OP_INVERT:    m = 1.0f - a;                       break;
    case FDIT_MASK_OP_MIN:       m = fminf(a, b);                    break;
    default:                     m = fmaxf(a, b);                    break;  /* MAX */
    }

    out[idx] = powf(fdit_clamp01(m), feather_gamma);
}

/* ---------------------------------------------------------------------------
 * Kernel 4: masked per-region non-glaring color grade.
 * STRICT 0-ULP RULE: w <= 1e-7f copies exact uint32 source bits untouched.
 * ------------------------------------------------------------------------*/
static __global__ void fdit_k_masked_grade(const float* src,
                                           float* dst,
                                           const float* __restrict__ mask_opt,
                                           const float* __restrict__ protect_opt,
                                           int n_px, FditMaskedGradeConfig cfg,
                                           float hue_cos, float hue_sin) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)n_px) return;

    /* Effective weight (NaN/Inf mask weights sanitize to neutral) ---------- */
    float mw = (mask_opt != nullptr) ? fdit_clamp01(fdit_fin(mask_opt[idx])) : 1.0f;
    float pw = (protect_opt != nullptr) ? fdit_clamp01(fdit_fin(protect_opt[idx])) : 0.0f;
    float w = mw * (1.0f - pw) * cfg.opacity;

    const float* p = src + idx * 3u;

    /* 0-ULP passthrough: exact bit copy outside the graded region ---------- */
    if (!(w > 1e-7f)) {
        dst[idx * 3u + 0] = __uint_as_float(__float_as_uint(p[0]));
        dst[idx * 3u + 1] = __uint_as_float(__float_as_uint(p[1]));
        dst[idx * 3u + 2] = __uint_as_float(__float_as_uint(p[2]));
        return;
    }

    /* Decode to linear RGB (sanitized: NaN/Inf samples become black) -------- */
    const float sr = fdit_fin(p[0]), sg = fdit_fin(p[1]), sb = fdit_fin(p[2]);
    float lr = cfg.input_is_linear ? sr : fdit_srgb_to_linear(sr);
    float lg = cfg.input_is_linear ? sg : fdit_srgb_to_linear(sg);
    float lb = cfg.input_is_linear ? sb : fdit_srgb_to_linear(sb);

    float L, A, B;
    fdit_rgb_to_oklab(lr, lg, lb, &L, &A, &B);
    L = fdit_clamp01(L);

    float C = sqrtf(A * A + B * B);

    /* Hue rotation: cos/sin of the config-constant shift are computed ONCE on
     * the host and passed in as kernel args (hue_cos/hue_sin) -- no per-pixel
     * atan2 and no trig inside the kernel or gamut loop (kills the sm_80 32B
     * stack spill). Applied to the unit chroma vector via angle addition. */
    const float chs  = hue_cos, shs = hue_sin;
    const float invC = (C > 1e-12f) ? (1.0f / C) : 0.0f;
    const float ux   = A * invC, uy = B * invC;   /* unit chroma direction   */

    /* Toe-clearance anti-veil ---------------------------------------------- */
    const float toe = cfg.shadow_toe_clear;
    const float denom = fmaxf(1.0f - toe * expf(-(1.0f / 0.24f) * (1.0f / 0.24f)), 0.5f);
    L = fdit_clamp01((L - toe * expf(-(L / 0.24f) * (L / 0.24f))) / denom);

    /* L-only exposure + contrast around pivot ------------------------------- */
    L = fdit_clamp01(cfg.pivot + (L * powf(2.0f, cfg.exposure_ev * 0.33f) - cfg.pivot) * cfg.contrast);

    /* Smooth hyperbolic anti-glare highlight ceiling ------------------------- */
    if (L > cfg.highlight_knee) {
        L = cfg.highlight_knee + (cfg.highlight_ceiling - cfg.highlight_knee) *
            tanhf((L - cfg.highlight_knee) / fmaxf(cfg.highlight_ceiling - cfg.highlight_knee, 1e-4f));
    }

    /* Chroma gain + dielectric pearl highlight chroma taper ------------------ */
    C *= cfg.chroma_gain * (1.0f - cfg.hi_chroma_taper *
         fdit_smoothstep(cfg.highlight_knee, cfg.highlight_ceiling, L));

    /* Subtractive H-K density darkening -------------------------------------- */
    float e_L = 4.0f * L * (1.0f - L) * fdit_smoothstep(0.12f, 0.28f, L);
    L = fdit_clamp01(L - cfg.subtractive_density * e_L * powf(C, 1.35f));

    /* Apply hoisted hue rotation + gamut-safe Oklab -> linear RGB ------------- */
    const float Arot = C * (ux * chs - uy * shs);
    const float Brot = C * (ux * shs + uy * chs);
    float gr, gg, gb;
    fdit_oklab_to_rgb_gamut_safe_ab(L, Arot, Brot, &gr, &gg, &gb);

    /* Encode back to sRGB when requested -------------------------------------- */
    if (!cfg.input_is_linear) {
        gr = fdit_linear_to_srgb(gr);
        gg = fdit_linear_to_srgb(gg);
        gb = fdit_linear_to_srgb(gb);
    }

    /* Blend dst = src*(1-w) + graded*w (final outputs sanitized finite) ------- */
    /* Blend with SANITIZED source samples (sr/sg/sb), not raw p: a NaN/Inf
     * channel decodes to black and must not re-enter the blend as garbage. */
    dst[idx * 3u + 0] = fdit_fin(sr * (1.0f - w) + gr * w);
    dst[idx * 3u + 1] = fdit_fin(sg * (1.0f - w) + gg * w);
    dst[idx * 3u + 2] = fdit_fin(sb * (1.0f - w) + gb * w);
}

/* ---------------------------------------------------------------------------
 * Host-side guards (shared helpers; each is used by at least one export).
 * ------------------------------------------------------------------------*/

static int fdit_ptr_aligned_4(const void* p) {
    return ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) ? 1 : 0;
}

/* Half-open range overlap test using uintptr_t endpoints. */
static int fdit_ranges_overlap(uintptr_t a, size_t na, uintptr_t b, size_t nb) {
    uintptr_t a_end = a + na;
    uintptr_t b_end = b + nb;
    uintptr_t lo = (a > b) ? a : b;
    uintptr_t hi_end = (a_end < b_end) ? a_end : b_end;
    return (lo < hi_end) ? 1 : 0;   /* empty ranges never overlap          */
}

static int fdit_dims_ok(int32_t width, int32_t height, size_t* n_px_out) {
    if (width <= 0 || height <= 0) return 0;
    uint64_t n = (uint64_t)(uint32_t)width * (uint64_t)(uint32_t)height;
    if (n > (uint64_t)INT32_MAX) return 0;
    *n_px_out = (size_t)n;
    return 1;
}

static int fdit_cfg_finite_ok(const float* v, int count) {
    for (int i = 0; i < count; ++i) {
        if (!(v[i] == v[i])) return 0;   /* NaN self-comparison catches NaN */
        if (v[i] > 3.4e38f || v[i] < -3.4e38f) return 0;   /* inf guard     */
    }
    return 1;
}

static int fdit_in_closed(float x, float lo, float hi) {
    return (x >= lo && x <= hi) ? 1 : 0;   /* NaN fails both comparisons   */
}

static int fdit_last_error_ok(void) {
    return (cudaGetLastError() == cudaSuccess) ? FDIT_STATUS_OK : FDIT_STATUS_INVALID_ARG;
}

/* ---------------------------------------------------------------------------
 * Export 1: default configs (each pointer independently NULL-safe).
 * ------------------------------------------------------------------------*/
FDIT_API void fdit_mask_bank_default_configs(FditLumaMaskConfig* luma_opt,
                                             FditColorQualConfig* qual_opt,
                                             FditMaskedGradeConfig* grade_opt) {
    if (luma_opt != nullptr) {
        luma_opt->mode            = FDIT_LUMO_LIGHTS;
        luma_opt->degree          = 3;
        luma_opt->zone_center     = 0.5f;
        luma_opt->zone_width      = 0.12f;
        luma_opt->gamma           = 1.0f;
        luma_opt->input_is_linear = 0;
    }
    if (qual_opt != nullptr) {
        qual_opt->hue_center_deg  = 30.0f;     /* warm skin-orange reference */
        qual_opt->hue_width_deg   = 45.0f;
        qual_opt->chroma_min      = 0.01f;
        qual_opt->chroma_max      = 0.25f;
        qual_opt->chroma_softness = 0.03f;
        qual_opt->luma_min        = 0.15f;
        qual_opt->luma_max        = 0.95f;
        qual_opt->luma_softness   = 0.08f;
        qual_opt->strength        = 1.0f;
        qual_opt->input_is_linear = 0;
    }
    if (grade_opt != nullptr) {
        grade_opt->exposure_ev         = 0.0f;
        grade_opt->contrast            = 1.0f;
        grade_opt->pivot               = 0.48f;
        grade_opt->shadow_toe_clear    = 0.0f;
        grade_opt->highlight_ceiling   = 0.95f;
        grade_opt->highlight_knee      = 0.72f;
        grade_opt->chroma_gain         = 1.0f;
        grade_opt->subtractive_density = 0.0f;
        grade_opt->hi_chroma_taper     = 0.0f;
        grade_opt->hue_shift_deg       = 0.0f;
        grade_opt->opacity             = 1.0f;
        grade_opt->input_is_linear     = 0;
    }
}

/* ---------------------------------------------------------------------------
 * Shared launch geometry helper. Returns false on impossible geometry.
 * ------------------------------------------------------------------------*/
static int fdit_grid_for(size_t n_px, dim3* grid_out) {
    size_t blocks = (n_px + 255u) / 256u;
    if (blocks == 0u || blocks > (size_t)INT32_MAX) return 0;
    *grid_out = dim3((unsigned int)blocks, 1u, 1u);
    return 1;
}

/* ---------------------------------------------------------------------------
 * Export 2: fdit_luma_mask_f32
 * ------------------------------------------------------------------------*/
FDIT_API int32_t fdit_luma_mask_f32(const float* d_rgb_hwc, float* d_out_mask_hw,
                                    int32_t width, int32_t height,
                                    const FditLumaMaskConfig* cfg, cudaStream_t stream) {
    if (d_rgb_hwc == nullptr || d_out_mask_hw == nullptr || cfg == nullptr) return FDIT_STATUS_INVALID_ARG;
    if (!fdit_ptr_aligned_4(d_rgb_hwc) || !fdit_ptr_aligned_4(d_out_mask_hw)) return FDIT_STATUS_INVALID_ARG;

    size_t n_px = 0;
    if (!fdit_dims_ok(width, height, &n_px)) return FDIT_STATUS_INVALID_ARG;

    if (cfg->mode < FDIT_LUMO_LIGHTS || cfg->mode > FDIT_LUMO_ZONE) return FDIT_STATUS_INVALID_ARG;
    if (!fdit_in_closed((float)cfg->gamma, 0.25f, 4.0f)) return FDIT_STATUS_INVALID_ARG;
    if (cfg->input_is_linear != 0 && cfg->input_is_linear != 1) return FDIT_STATUS_INVALID_ARG;

    if (cfg->mode == FDIT_LUMO_ZONE) {
        if (!fdit_in_closed(cfg->zone_center, 0.0f, 1.0f)) return FDIT_STATUS_INVALID_ARG;
        if (!fdit_in_closed(cfg->zone_width, 0.02f, 0.5f)) return FDIT_STATUS_INVALID_ARG;
    } else {
        if (cfg->degree < 1 || cfg->degree > 6) return FDIT_STATUS_INVALID_ARG;
    }

    /* Overlap guard: mask output must not share any byte with the RGB input. */
    if (fdit_ranges_overlap(reinterpret_cast<uintptr_t>(d_rgb_hwc), n_px * 3u * sizeof(float),
                            reinterpret_cast<uintptr_t>(d_out_mask_hw), n_px * sizeof(float))) {
        return FDIT_STATUS_OVERLAP;
    }

    dim3 grid;
    if (!fdit_grid_for(n_px, &grid)) return FDIT_STATUS_INVALID_ARG;

    fdit_k_luma_mask<<<grid, dim3(256u, 1u, 1u), 0, stream>>>(d_rgb_hwc, d_out_mask_hw, (int)n_px, *cfg);
    return fdit_last_error_ok();
}

/* ---------------------------------------------------------------------------
 * Export 3: fdit_color_qualifier_mask_f32
 * ------------------------------------------------------------------------*/
FDIT_API int32_t fdit_color_qualifier_mask_f32(const float* d_rgb_hwc, float* d_out_mask_hw,
                                               int32_t width, int32_t height,
                                               const FditColorQualConfig* cfg, cudaStream_t stream) {
    if (d_rgb_hwc == nullptr || d_out_mask_hw == nullptr || cfg == nullptr) return FDIT_STATUS_INVALID_ARG;
    if (!fdit_ptr_aligned_4(d_rgb_hwc) || !fdit_ptr_aligned_4(d_out_mask_hw)) return FDIT_STATUS_INVALID_ARG;

    size_t n_px = 0;
    if (!fdit_dims_ok(width, height, &n_px)) return FDIT_STATUS_INVALID_ARG;

    const float* f = &cfg->hue_center_deg;   /* layout-ordered scan of scalars */
    if (!fdit_cfg_finite_ok(f, 9)) return FDIT_STATUS_INVALID_ARG;

    if (!(cfg->hue_center_deg >= 0.0f && cfg->hue_center_deg < 360.0f)) return FDIT_STATUS_INVALID_ARG;
    if (!fdit_in_closed(cfg->hue_width_deg, 2.0f, 180.0f)) return FDIT_STATUS_INVALID_ARG;
    if (!fdit_in_closed(cfg->chroma_min, 0.0f, 0.4f)) return FDIT_STATUS_INVALID_ARG;
    if (!(cfg->chroma_max > cfg->chroma_min && cfg->chroma_max <= 0.5f)) return FDIT_STATUS_INVALID_ARG;
    if (!fdit_in_closed(cfg->chroma_softness, 0.005f, 0.2f)) return FDIT_STATUS_INVALID_ARG;
    if (!fdit_in_closed(cfg->luma_min, 0.0f, 1.0f)) return FDIT_STATUS_INVALID_ARG;
    if (!(cfg->luma_max > cfg->luma_min && cfg->luma_max <= 1.0f)) return FDIT_STATUS_INVALID_ARG;
    if (!fdit_in_closed(cfg->luma_softness, 0.01f, 0.4f)) return FDIT_STATUS_INVALID_ARG;
    if (!fdit_in_closed(cfg->strength, 0.0f, 1.0f)) return FDIT_STATUS_INVALID_ARG;
    if (cfg->input_is_linear != 0 && cfg->input_is_linear != 1) return FDIT_STATUS_INVALID_ARG;

    if (fdit_ranges_overlap(reinterpret_cast<uintptr_t>(d_rgb_hwc), n_px * 3u * sizeof(float),
                            reinterpret_cast<uintptr_t>(d_out_mask_hw), n_px * sizeof(float))) {
        return FDIT_STATUS_OVERLAP;
    }

    dim3 grid;
    if (!fdit_grid_for(n_px, &grid)) return FDIT_STATUS_INVALID_ARG;

    fdit_k_color_qualifier<<<grid, dim3(256u, 1u, 1u), 0, stream>>>(d_rgb_hwc, d_out_mask_hw, (int)n_px, *cfg);
    return fdit_last_error_ok();
}

/* ---------------------------------------------------------------------------
 * Export 4: fdit_mask_algebra_f32
 * ------------------------------------------------------------------------*/
FDIT_API int32_t fdit_mask_algebra_f32(const float* d_mask_a_hw, const float* d_mask_b_hw_opt,
                                       float* d_out_mask_hw, int32_t width, int32_t height,
                                       int32_t op, float feather_gamma, cudaStream_t stream) {
    if (d_mask_a_hw == nullptr || d_out_mask_hw == nullptr) return FDIT_STATUS_INVALID_ARG;
    if (op != FDIT_MASK_OP_INVERT && d_mask_b_hw_opt == nullptr) return FDIT_STATUS_INVALID_ARG;
    if (!fdit_ptr_aligned_4(d_mask_a_hw) || !fdit_ptr_aligned_4(d_out_mask_hw)) return FDIT_STATUS_INVALID_ARG;
    if (d_mask_b_hw_opt != nullptr && !fdit_ptr_aligned_4(d_mask_b_hw_opt)) return FDIT_STATUS_INVALID_ARG;

    size_t n_px = 0;
    if (!fdit_dims_ok(width, height, &n_px)) return FDIT_STATUS_INVALID_ARG;

    if (op < FDIT_MASK_OP_INTERSECT || op > FDIT_MASK_OP_MAX) return FDIT_STATUS_INVALID_ARG;
    if (!(feather_gamma > 0.0f) || feather_gamma > 16.0f) return FDIT_STATUS_INVALID_ARG;

    size_t bytes = n_px * sizeof(float);
    uintptr_t pa = reinterpret_cast<uintptr_t>(d_mask_a_hw);
    uintptr_t pb = (d_mask_b_hw_opt != nullptr) ? reinterpret_cast<uintptr_t>(d_mask_b_hw_opt) : 0u;
    uintptr_t po = reinterpret_cast<uintptr_t>(d_out_mask_hw);

    /* Exact out==a is allowed; any other a/out intersection is forbidden. */
    if (pa != po && fdit_ranges_overlap(pa, bytes, po, bytes)) return FDIT_STATUS_OVERLAP;

    /* Auxiliary mask b must never overlap a or out (any intersection). */
    if (d_mask_b_hw_opt != nullptr) {
        if (fdit_ranges_overlap(pb, bytes, pa, bytes) || fdit_ranges_overlap(pb, bytes, po, bytes)) {
            return FDIT_STATUS_OVERLAP;
        }
    }

    dim3 grid;
    if (!fdit_grid_for(n_px, &grid)) return FDIT_STATUS_INVALID_ARG;

    fdit_k_mask_algebra<<<grid, dim3(256u, 1u, 1u), 0, stream>>>(
        d_mask_a_hw, d_mask_b_hw_opt, d_out_mask_hw, (int)n_px, (int)op, feather_gamma);
    return fdit_last_error_ok();
}

/* ---------------------------------------------------------------------------
 * Export 5: fdit_masked_grade_rgb_f32
 * ------------------------------------------------------------------------*/
FDIT_API int32_t fdit_masked_grade_rgb_f32(const float* d_src_rgb_hwc, float* d_dst_rgb_hwc,
                                           const float* d_mask_hw_opt, const float* d_protect_hw_opt,
                                           int32_t width, int32_t height,
                                           const FditMaskedGradeConfig* cfg, cudaStream_t stream) {
    if (d_src_rgb_hwc == nullptr || d_dst_rgb_hwc == nullptr || cfg == nullptr) return FDIT_STATUS_INVALID_ARG;
    if (!fdit_ptr_aligned_4(d_src_rgb_hwc) || !fdit_ptr_aligned_4(d_dst_rgb_hwc)) return FDIT_STATUS_INVALID_ARG;
    if (d_mask_hw_opt != nullptr && !fdit_ptr_aligned_4(d_mask_hw_opt)) return FDIT_STATUS_INVALID_ARG;
    if (d_protect_hw_opt != nullptr && !fdit_ptr_aligned_4(d_protect_hw_opt)) return FDIT_STATUS_INVALID_ARG;

    size_t n_px = 0;
    if (!fdit_dims_ok(width, height, &n_px)) return FDIT_STATUS_INVALID_ARG;

    const float* f = &cfg->exposure_ev;   /* layout-ordered scan of scalars */
    if (!fdit_cfg_finite_ok(f, 11)) return FDIT_STATUS_INVALID_ARG;

    if (!fdit_in_closed(cfg->exposure_ev, -2.0f, 2.0f)) return FDIT_STATUS_INVALID_ARG;
    if (!fdit_in_closed(cfg->contrast, 0.5f, 1.8f)) return FDIT_STATUS_INVALID_ARG;
    if (!fdit_in_closed(cfg->pivot, 0.2f, 0.8f)) return FDIT_STATUS_INVALID_ARG;
    if (!fdit_in_closed(cfg->shadow_toe_clear, 0.0f, 0.15f)) return FDIT_STATUS_INVALID_ARG;
    if (!fdit_in_closed(cfg->highlight_ceiling, 0.65f, 0.99f)) return FDIT_STATUS_INVALID_ARG;
    if (!fdit_in_closed(cfg->highlight_knee, 0.50f, 0.90f)) return FDIT_STATUS_INVALID_ARG;
    if (!(cfg->highlight_knee < cfg->highlight_ceiling)) return FDIT_STATUS_INVALID_ARG;
    if (!fdit_in_closed(cfg->chroma_gain, 0.5f, 1.6f)) return FDIT_STATUS_INVALID_ARG;
    if (!fdit_in_closed(cfg->subtractive_density, 0.0f, 0.6f)) return FDIT_STATUS_INVALID_ARG;
    if (!fdit_in_closed(cfg->hi_chroma_taper, 0.0f, 0.8f)) return FDIT_STATUS_INVALID_ARG;
    if (!fdit_in_closed(cfg->hue_shift_deg, -30.0f, 30.0f)) return FDIT_STATUS_INVALID_ARG;
    if (!fdit_in_closed(cfg->opacity, 0.0f, 1.0f)) return FDIT_STATUS_INVALID_ARG;
    if (cfg->input_is_linear != 0 && cfg->input_is_linear != 1) return FDIT_STATUS_INVALID_ARG;

    size_t rgb_bytes = n_px * 3u * sizeof(float);
    size_t msk_bytes = n_px * sizeof(float);
    uintptr_t ps = reinterpret_cast<uintptr_t>(d_src_rgb_hwc);
    uintptr_t pd = reinterpret_cast<uintptr_t>(d_dst_rgb_hwc);

    /* Exact dst==src in-place is allowed; any other src/dst intersection is not. */
    if (ps != pd && fdit_ranges_overlap(ps, rgb_bytes, pd, rgb_bytes)) return FDIT_STATUS_OVERLAP;

    /* Auxiliary masks must never intersect src or dst (any intersection). */
    if (d_mask_hw_opt != nullptr) {
        uintptr_t pm = reinterpret_cast<uintptr_t>(d_mask_hw_opt);
        if (fdit_ranges_overlap(pm, msk_bytes, ps, rgb_bytes) ||
            fdit_ranges_overlap(pm, msk_bytes, pd, rgb_bytes)) return FDIT_STATUS_OVERLAP;
    }
    if (d_protect_hw_opt != nullptr) {
        uintptr_t pp = reinterpret_cast<uintptr_t>(d_protect_hw_opt);
        if (fdit_ranges_overlap(pp, msk_bytes, ps, rgb_bytes) ||
            fdit_ranges_overlap(pp, msk_bytes, pd, rgb_bytes)) return FDIT_STATUS_OVERLAP;
        if (d_mask_hw_opt != nullptr) {
            uintptr_t pm = reinterpret_cast<uintptr_t>(d_mask_hw_opt);
            if (fdit_ranges_overlap(pm, msk_bytes, pp, msk_bytes)) return FDIT_STATUS_OVERLAP;
        }
    }

    dim3 grid;
    if (!fdit_grid_for(n_px, &grid)) return FDIT_STATUS_INVALID_ARG;

    /* Hue-shift cos/sin computed ONCE on host from the config constant and
     * passed by value into the kernel (no device-side trig launch overhead). */
    const float hs       = cfg->hue_shift_deg * (FDIT_PI_F / 180.0f);
    const float hue_cos  = cosf(hs);
    const float hue_sin  = sinf(hs);

    fdit_k_masked_grade<<<grid, dim3(256u, 1u, 1u), 0, stream>>>(
        d_src_rgb_hwc, d_dst_rgb_hwc, d_mask_hw_opt, d_protect_hw_opt, (int)n_px, *cfg,
        hue_cos, hue_sin);
    return fdit_last_error_ok();
}
