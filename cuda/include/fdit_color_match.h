/* ============================================================================
 * fdit_color_match.h -- Wave FD-W23a: Pure-CUDA Cross-Frame Editorial Color
 * Match (OKLab Weighted Moment + Luminance Percentile Transfer).
 *
 * Public C ABI surface (+3 exports): weighted OKLab statistics measurement for
 * a frame (optionally mask-weighted), plus an editorial color-match pass that
 * transfers luminance/chroma distribution from a source frame to a reference
 * frame in OKLab space with clamped std ratios, preserve-blacks soft anchoring,
 * and an 18-iteration fixed-L chroma gamut bisection before sRGB encode.
 * Measure uses an allocate-once mutex scratch (zero per-call cudaMalloc /
 * cudaFree); apply is workspace-free and CUDA-Graph safe. Return codes:
 *      0   success
 *     -1   NULL required pointer
 *     -2   invalid dims / overflow / invalid or non-finite cfg / stats /
 *          misaligned (<4B) device pointer / partial buffer overlap
 *     -3   CUDA error
 ==========================================================================*/
#ifndef FDIT_COLOR_MATCH_H
#define FDIT_COLOR_MATCH_H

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

/* ---- Measured cross-frame color statistics -------------------------------- *
 * (12 fields = 48 bytes, 4-byte aligned). Weighted FP64 OKLab mean/std over   *
 * all pixels with finite RGB and effective mask weight > 0, plus histogram    *
 * derived OKLab-L percentiles (p05/p50/p95).                                  */
typedef struct FditColorMatchStats {
    float   mean_L;         /* weighted mean OKLab L                            */
    float   std_L;          /* weighted std-dev of OKLab L                      */
    float   mean_a;         /* weighted mean OKLab a                            */
    float   std_a;          /* weighted std-dev of OKLab a                      */
    float   mean_b;         /* weighted mean OKLab b                            */
    float   std_b;          /* weighted std-dev of OKLab b                      */
    float   p05_L;          /* 5th percentile of OKLab L (histogram-derived)    */
    float   p50_L;          /* 50th percentile of OKLab L                       */
    float   p95_L;          /* 95th percentile of OKLab L                       */
    int32_t valid_pixels;   /* number of qualifying samples                     */
    int32_t reserved[2];    /* always zero                                      */
} FditColorMatchStats;

/* ---- Color-match configuration -------------------------------------------- *
 * (10 fields = 40 bytes, 4-byte aligned).                                     */
typedef struct FditColorMatchConfig {
    float   luma_strength;      /* [0.0, 1.0] strength of luminance transfer    */
                                /* (default 0.85f)                              */
    float   chroma_strength;    /* [0.0, 1.0] strength of chroma (a,b) transfer */
                                /* (default 0.85f)                              */
    float   contrast_strength;  /* [0.0, 1.0] strength of std-ratio matching on */
                                /* luminance deviation (default 0.75f)          */
    float   max_std_ratio;      /* [1.0, 4.0] clamp on ref_std/src_std ratio    */
                                /* (default 2.0f)                               */
    float   preserve_blacks;    /* [0.0, 1.0] soft anchor near L=0 that fades   */
                                /* transfer strength for dark pixels            */
                                /* (default 0.5f)                               */
    float   opacity;            /* [0.0, 1.0] global blend of the matched result*/
                                /* over the source (default 1.0f)               */
    int32_t is_linear;          /* {0 = sRGB in/out, 1 = linear-light in/out}   */
                                /* (default 0)                                  */
    int32_t invert_mask;        /* {0 = keep, 1 = invert optional mask weights} */
                                /* (default 0)                                  */
    int32_t reserved[2];        /* must be zero                                 */
} FditColorMatchConfig;

/* ---- Layout guards --------------------------------------------------------*/
#ifdef __cplusplus
static_assert(sizeof(FditColorMatchStats) == 48 && alignof(FditColorMatchStats) == 4,
              "FditColorMatchStats must be 48 bytes / 4-byte aligned");
static_assert(sizeof(FditColorMatchConfig) == 40 && alignof(FditColorMatchConfig) == 4,
              "FditColorMatchConfig must be 40 bytes / 4-byte aligned");
#else
_Static_assert(sizeof(FditColorMatchStats) == 48, "FditColorMatchStats must be 48 bytes");
_Static_assert(sizeof(FditColorMatchConfig) == 40, "FditColorMatchConfig must be 40 bytes");
#if !defined(_MSC_VER)
_Static_assert(_Alignof(FditColorMatchStats) == 4, "FditColorMatchStats must be 4-byte aligned");
_Static_assert(_Alignof(FditColorMatchConfig) == 4, "FditColorMatchConfig must be 4-byte aligned");
#endif
#endif

/* ---- API -------------------------------------------------------------------*/

/* Fill *out_cfg with the documented default configuration. NULL-safe no-op. */
FDIT_API void fdit_color_match_default_config(FditColorMatchConfig* out_cfg);

/* Measure pass: deterministic block-reduction of weighted OKLab moments plus a
 * 1024-bin OKLab-L histogram; percentiles are finalized on the host from the
 * copied-down reduction buffer (never dereference device pointers here). The
 * optional mask may be NULL (uniform weight 1); non-finite mask entries count
 * as weight 0 regardless of invert_mask. Pixels with non-finite RGB are skipped.
 * Returns 0 / -1 / -2 / -3 as documented above. */
FDIT_API int32_t fdit_color_match_measure_f32(
    const float* rgb, const float* mask, int width, int height,
    int is_linear, int invert_mask, FditColorMatchStats* out_stats, cudaStream_t stream);

/* Apply pass: transfers (L, a, b) distribution from src_stats -> ref_stats via
 * clamped std ratios (guard src_std < 1e-5f -> ratio 1), preserve_blacks soft
 * anchor near L=0, and an 18-iteration fixed-L chroma bisection before sRGB
 * encode. Optional mask may be NULL; dst==src in-place aliasing is allowed but
 * any partial overlap with src or mask is rejected. opacity==0 or all transfer
 * strengths zero performs a bit-exact copy (skipped entirely when dst==src).
 * No internal allocation: CUDA-Graph safe. Returns 0 / -1 / -2 / -3. */
FDIT_API int32_t fdit_color_match_apply_f32(
    const float* src, float* dst, const float* mask, int width, int height,
    const FditColorMatchStats* src_stats, const FditColorMatchStats* ref_stats,
    const FditColorMatchConfig* cfg, cudaStream_t stream);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* FDIT_COLOR_MATCH_H */
