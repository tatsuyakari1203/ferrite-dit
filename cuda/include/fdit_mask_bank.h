/* ============================================================================
 * fdit_mask_bank.h -- Wave FD-W18a: Pure-CUDA Zero-Workspace Master Studio
 * Multi-Mask Bank, Mask Algebra & Masked Regional Color Grading Engine.
 *
 * Public C ABI surface (+5 exports): luminosity masks (TK9 Lights/Darks/
 * Midtones/Zones), OKLCh color-range qualifier, mask algebra, and masked
 * per-region non-glaring color grade. Pure-C11 POD configs; every kernel is
 * workspace-free (0 cudaMalloc / cudaMemcpy), CUDA-Graph safe, and returns:
 *      0  success
 *     -1  NULL pointer / invalid dimension / out-of-range parameter /
 *         misaligned device pointer (< 4-byte alignment)
 *     -2  forbidden buffer overlap (partial overlaps; exact in-place cases
 *         dst==src on fdit_masked_grade_rgb_f32 and out==a on
 *         fdit_mask_algebra_f32 are explicitly allowed)
 * ==========================================================================*/
#ifndef FDIT_MASK_BANK_H
#define FDIT_MASK_BANK_H

#include <stdint.h>
#include <cuda_runtime_api.h>

/* ---- Standard FDIT_API export macro (caller-overridable via -DFDIT_API=..) -- */
#ifndef FDIT_API
#if defined(_WIN32)
#  if defined(FERRITE_DIT_BUILD_DLL)
#    define FDIT_API __declspec(dllexport)
#  else
#    define FDIT_API __declspec(dllimport)
#  endif
#else
#  define FDIT_API __attribute__((visibility("default")))
#endif
#endif /* !FDIT_API */

/* ---- Status codes -------------------------------------------------------- */
enum {
    FDIT_STATUS_OK            =  0,
    FDIT_STATUS_INVALID_ARG   = -1,   /* NULL / bad dim / range / alignment */
    FDIT_STATUS_OVERLAP       = -2    /* forbidden buffer overlap           */
};

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Luminosity mask modes (int32_t constants) --------------------------- */
enum {
    FDIT_LUMO_LIGHTS   = 0,   /* TK9 Lights   L_k = pow(L, k)                */
    FDIT_LUMO_DARKS    = 1,   /* TK9 Darks    D_k = pow(1-L, k)              */
    FDIT_LUMO_MIDTONES = 2,   /* TK9 Midtones M_k peak-normalized to 1.0     */
    FDIT_LUMO_ZONE     = 3    /* Gaussian zone around zone_center in OkL     */
};

/* ---- Mask algebra operations (int32_t constants) ------------------------- */
enum {
    FDIT_MASK_OP_INTERSECT = 0,   /* a*b                          */
    FDIT_MASK_OP_SUBTRACT  = 1,   /* clamp01(a*(1-b))             */
    FDIT_MASK_OP_UNION     = 2,   /* 1-(1-a)*(1-b)                */
    FDIT_MASK_OP_INVERT    = 3,   /* 1-a                          */
    FDIT_MASK_OP_MIN       = 4,   /* min(a,b)                     */
    FDIT_MASK_OP_MAX       = 5    /* max(a,b)                     */
};

/* ---- Luminosity mask configuration (6 scalars, sizeof==24, alignof==4) --- */
typedef struct FditLumaMaskConfig {
    int32_t mode;             /* FDIT_LUMO_* ; default Lights               */
    int32_t degree;           /* [1..6] for Lights/Darks/Midtones (TK9      */
                              /* L1..L6, D1..D6, M1..M6); ignored for Zone  */
    float   zone_center;      /* [0.0, 1.0] OkL center for Zone mode        */
                              /* (default 0.5)                              */
    float   zone_width;       /* [0.02, 0.5] Gaussian sigma in OkL for Zone */
                              /* mode (default 0.12)                        */
    float   gamma;            /* [0.25, 4.0] mask contrast/feather shaping  */
                              /* (default 1.0)                              */
    int32_t input_is_linear;  /* {0 = sRGB, 1 = linear}                    */
} FditLumaMaskConfig;

/* ---- OKLCh color-range qualifier configuration --------------------------- *
 * (10 scalars, sizeof==40, alignof==4)                                       */
typedef struct FditColorQualConfig {
    float   hue_center_deg;   /* [0, 360) OKLCh target hue                  */
    float   hue_width_deg;    /* [2.0, 180.0] half-width sigma              */
    float   chroma_min;       /* [0.0, 0.4]                                 */
    float   chroma_max;       /* (chroma_min..0.5]                          */
    float   chroma_softness;  /* [0.005, 0.2]                               */
    float   luma_min;         /* [0.0, 1.0]                                 */
    float   luma_max;         /* (luma_min..1.0]                            */
    float   luma_softness;    /* [0.01, 0.4]                                */
    float   strength;         /* [0.0, 1.0]                                 */
    int32_t input_is_linear;  /* {0 = sRGB, 1 = linear}                     */
} FditColorQualConfig;

/* ---- Masked regional grade configuration --------------------------------- *
 * (12 scalars, sizeof==48, alignof==4)                                       */
typedef struct FditMaskedGradeConfig {
    float   exposure_ev;          /* [-2.0, +2.0] L-only exposure shift     */
    float   contrast;             /* [0.5, 1.8] L-only midtone contrast     */
                                  /* around pivot                           */
    float   pivot;                /* [0.2, 0.8] default 0.48                */
    float   shadow_toe_clear;     /* [0.0, 0.15] anti-veil black floor      */
                                  /* clearance                              */
    float   highlight_ceiling;    /* [0.65, 0.99] smooth hyperbolic OkL     */
                                  /* anti-glare ceiling (default 0.95;      */
                                  /* e.g. 0.835 on skin!)                   */
    float   highlight_knee;       /* [0.50, 0.90] default 0.72              */
                                  /* (< highlight_ceiling)                  */
    float   chroma_gain;          /* [0.5, 1.6] OKLCh chroma multiplier     */
    float   subtractive_density;  /* [0.0, 0.6] H-K subtractive darkening   */
                                  /* proportional to chroma                 */
    float   hi_chroma_taper;      /* [0.0, 0.8] dielectric pearl highlight  */
                                  /* chroma taper above knee                */
    float   hue_shift_deg;        /* [-30.0, +30.0] subtle hue rotation     */
    float   opacity;              /* [0.0, 1.0]                             */
    int32_t input_is_linear;      /* {0 = sRGB, 1 = linear}                 */
} FditMaskedGradeConfig;

/* ---- Exported API -------------------------------------------------------- */

/* Populate each config with library defaults (each pointer independently
 * NULL-safe). Defaults: Lights / degree 3 / zone_center 0.5 / zone_width 0.12 /
 * gamma 1.0 / sRGB input for the luma mask; a neutral skin-friendly qualifier
 * and a non-glaring grade for the other two structs. */
FDIT_API void fdit_mask_bank_default_configs(FditLumaMaskConfig* luma_opt,
                                             FditColorQualConfig* qual_opt,
                                             FditMaskedGradeConfig* grade_opt);

/* TK9 luminosity mask in Ottosson perceptual OkL space.
 * d_rgb_hwc: width*height*3 contiguous RGB (HWC), device memory.
 * d_out_mask_hw: width*height single-channel mask, device memory. */
FDIT_API int32_t fdit_luma_mask_f32(const float* d_rgb_hwc,
                                    float* d_out_mask_hw,
                                    int32_t width, int32_t height,
                                    const FditLumaMaskConfig* cfg,
                                    cudaStream_t stream);

/* OKLCh color-range qualifier mask (circular hue Gaussian * smoothstep chroma
 * band * smoothstep luma band * strength). Same buffer contract as above. */
FDIT_API int32_t fdit_color_qualifier_mask_f32(const float* d_rgb_hwc,
                                               float* d_out_mask_hw,
                                               int32_t width, int32_t height,
                                               const FditColorQualConfig* cfg,
                                               cudaStream_t stream);

/* Per-pixel mask algebra over two single-channel masks. d_mask_b_hw_opt may be
 * NULL only for FDIT_MASK_OP_INVERT (which ignores b). Exact out==a is allowed;
 * any other overlap of the three buffers returns -2. feather_gamma reshapes the
 * result via pow(clamp01(m), feather_gamma). */
FDIT_API int32_t fdit_mask_algebra_f32(const float* d_mask_a_hw,
                                       const float* d_mask_b_hw_opt,
                                       float* d_out_mask_hw,
                                       int32_t width, int32_t height,
                                       int32_t op, float feather_gamma,
                                       cudaStream_t stream);

/* Masked per-region non-glaring color grade. d_mask_hw_opt and d_protect_hw_opt
 * may be NULL (mask absent => weight 1 everywhere; protect absent => no
 * protection). STRICT 0-ULP RULE: where effective weight w <= 1e-7f the exact
 * uint32 source RGB bits are copied untouched. Exact dst==src (in-place) is
 * allowed; partial overlaps or overlap with auxiliary masks return -2. */
FDIT_API int32_t fdit_masked_grade_rgb_f32(const float* d_src_rgb_hwc,
                                           float* d_dst_rgb_hwc,
                                           const float* d_mask_hw_opt,
                                           const float* d_protect_hw_opt,
                                           int32_t width, int32_t height,
                                           const FditMaskedGradeConfig* cfg,
                                           cudaStream_t stream);

#ifdef __cplusplus
} /* extern "C" */

/* ---- C++ layout guards ---------------------------------------------------- */
#include <cstddef>

static_assert(sizeof(FditLumaMaskConfig)    == 24, "FditLumaMaskConfig must be 24 bytes");
static_assert(alignof(FditLumaMaskConfig)   == 4,  "FditLumaMaskConfig alignof must be 4");
static_assert(sizeof(FditColorQualConfig)   == 40, "FditColorQualConfig must be 40 bytes");
static_assert(alignof(FditColorQualConfig)  == 4,  "FditColorQualConfig alignof must be 4");
static_assert(sizeof(FditMaskedGradeConfig) == 48, "FditMaskedGradeConfig must be 48 bytes");
static_assert(alignof(FditMaskedGradeConfig)== 4,  "FditMaskedGradeConfig alignof must be 4");
#else
/* ---- C11 layout guards (no C++ in pure-C TUs) ------------------------------ */
_Static_assert(sizeof(FditLumaMaskConfig)    == 24, "FditLumaMaskConfig must be 24 bytes");
/* _Alignof is C11/C++17 only; MSVC in pre-C17 C mode rejects it, so guard it. */
#if !defined(_MSC_VER)
_Static_assert(_Alignof(FditLumaMaskConfig)   == 4,  "FditLumaMaskConfig alignof must be 4");
#endif
_Static_assert(sizeof(FditColorQualConfig)   == 40, "FditColorQualConfig must be 40 bytes");
#if !defined(_MSC_VER)
_Static_assert(_Alignof(FditColorQualConfig)  == 4,  "FditColorQualConfig alignof must be 4");
#endif
_Static_assert(sizeof(FditMaskedGradeConfig) == 48, "FditMaskedGradeConfig must be 48 bytes");
#if !defined(_MSC_VER)
_Static_assert(_Alignof(FditMaskedGradeConfig)== 4,  "FditMaskedGradeConfig alignof must be 4");
#endif
#endif /* __cplusplus */

#endif /* FDIT_MASK_BANK_H */
