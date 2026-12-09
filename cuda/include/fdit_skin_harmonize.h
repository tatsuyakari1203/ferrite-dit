/* ============================================================================
 * fdit_skin_harmonize.h -- Wave FD-W19c: Pure-CUDA Perceptual Face-to-Body
 * Skin Tone Harmonizer & Redness Neutralizer.
 *
 * Public C ABI surface (+3 exports): FP64-weighted OKLab skin statistics for
 * a face region vs. a body region, plus a perceptual harmonizer that aligns
 * neck/shoulder/arm/leg skin tone to the face tone in OKLab while keeping
 * exact 0-ULP eyes/lips/jewelry protection via an optional protect mask.
 * Pure-C11 POD configs; every kernel is workspace-free (0 cudaMalloc /
 * cudaMemcpy inside apply), CUDA-Graph safe, and returns:
 *      0   success
 *     -1   NULL required pointer
 *     -2   invalid dims / overflow / invalid or non-finite cfg / stats /
 *          misaligned (<4B) device pointer / partial buffer overlap
 *     -3   CUDA error
 ==========================================================================*/
#ifndef FDIT_SKIN_HARMONIZE_H
#define FDIT_SKIN_HARMONIZE_H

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

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Measured skin-tone statistics --------------------------------------- *
 * (8 fields = 32 bytes, 4-byte aligned). Weighted FP64 OKLab means over all  *
 * pixels whose mask >= cfg->mask_threshold with finite RGB, plus integer     *
 * pixel counts of those qualifying samples.                                   */
typedef struct FditSkinToneStats {
    float   face_L;         /* face mean OKLab L                              */
    float   face_a;         /* face mean OKLab a                              */
    float   face_b;         /* face mean OKLab b                              */
    float   body_L;         /* body mean OKLab L                              */
    float   body_a;         /* body mean OKLab a                              */
    float   body_b;         /* body mean OKLab b                              */
    int32_t face_pixels;    /* number of qualifying face samples              */
    int32_t body_pixels;    /* number of qualifying body samples              */
} FditSkinToneStats;

/* ---- Harmonizer configuration -------------------------------------------- *
 * (12 fields = 48 bytes, 4-byte aligned).                                     */
typedef struct FditSkinHarmonizeConfig {
    float   chroma_match;      /* [0.0, 1.0] strength aligning body (a,b) to  */
                               /* face (a,b) (default 0.85f)                  */
    float   luma_match;        /* [0.0, 0.7] gentle body L alignment to face  */
                               /* L (default 0.25f)                           */
    float   max_delta_ab;      /* [0.0, 0.12] max OKLab (a,b) shift magnitude */
                               /* (default 0.045f)                            */
    float   max_delta_l;       /* [0.0, 0.20] max OKLab L shift magnitude     */
                               /* (default 0.06f)                             */
    float   redness_tame;      /* [0.0, 1.0] pulls excess body +a redness     */
                               /* above face_a toward face_a (default 0.40f)  */
    float   shadow_guard_l;    /* [0.05, 0.50] OkL below which shift ramps    */
                               /* smoothly to 0 (default 0.22f)               */
    float   highlight_guard_l; /* [0.60, 0.98] OkL above which shift ramps    */
                               /* smoothly to 0 (default 0.88f)               */
    float   mask_threshold;    /* [0.05, 0.95] weight threshold for face/body */
                               /* stats sampling (default 0.35f)              */
    float   protect_thresh;    /* [0.5, 1.0] protect_mask >= thresh -> exact  */
                               /* 0-ULP passthrough (default 0.999f)          */
    int32_t input_is_linear;   /* {0 = sRGB, 1 = linear} (default 0)          */
    int32_t reserved0;         /* must be 0                                   */
    int32_t reserved1;         /* must be 0                                   */
} FditSkinHarmonizeConfig;

/* ---- Layout guards --------------------------------------------------------*/
#ifdef __cplusplus
static_assert(sizeof(FditSkinToneStats) == 32 && alignof(FditSkinToneStats) == 4,
              "FditSkinToneStats must be 32 bytes / 4-byte aligned");
static_assert(sizeof(FditSkinHarmonizeConfig) == 48 && alignof(FditSkinHarmonizeConfig) == 4,
              "FditSkinHarmonizeConfig must be 48 bytes / 4-byte aligned");
#else
_Static_assert(sizeof(FditSkinToneStats) == 32, "FditSkinToneStats must be 32 bytes");
_Static_assert(sizeof(FditSkinHarmonizeConfig) == 48, "FditSkinHarmonizeConfig must be 48 bytes");
#if !defined(_MSC_VER)
_Static_assert(_Alignof(FditSkinToneStats) == 4, "FditSkinToneStats must be 4-byte aligned");
_Static_assert(_Alignof(FditSkinHarmonizeConfig) == 4, "FditSkinHarmonizeConfig must be 4-byte aligned");
#endif
#endif

/* ---- API -------------------------------------------------------------------*/

/* Fill *out_cfg with the documented default configuration. NULL-safe no-op. */
FDIT_API void fdit_skin_harmonize_default_config(FditSkinHarmonizeConfig* out_cfg);

/* Weighted FP64 OKLab mean statistics over face/body masks. Uses thread-register
 * FP64 accumulators + block SMEM reduction + one atomicAdd per block into a
 * mutex-protected device scratch buffer (zero per-pixel global atomics).      */
FDIT_API int32_t fdit_skin_measure_stats_f32(
    const float* d_rgb_hwc, const float* d_face_mask_hw, const float* d_body_mask_hw,
    int32_t width, int32_t height, const FditSkinHarmonizeConfig* cfg,
    FditSkinToneStats* out_host_stats, cudaStream_t stream);

/* Perceptual face-to-body skin harmonizer with redness neutralization and exact
 * 0-ULP eyes/lips/jewelry protection. In-place dst==src is allowed; zero internal
 * cudaMalloc/cudaMemcpy -- fully CUDA-Graph safe.                             */
FDIT_API int32_t fdit_skin_harmonize_apply_f32(
    const float* d_src_rgb_hwc, const float* d_body_mask_hw, const float* d_protect_hw_opt,
    float* d_dst_rgb_hwc, int32_t width, int32_t height, const FditSkinToneStats* stats,
    const FditSkinHarmonizeConfig* cfg, cudaStream_t stream);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* FDIT_SKIN_HARMONIZE_H */
