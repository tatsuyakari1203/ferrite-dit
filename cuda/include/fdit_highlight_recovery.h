#ifndef FDIT_W22A_HIGHLIGHT_RECOVERY_H
#define FDIT_W22A_HIGHLIGHT_RECOVERY_H

/*
 * Ferrite-DiT Wave FD-W22a — Pure-CUDA Hue-Preserving Highlight Recovery, Shadow Lift & Split-Toning
 * (fdit_highlight_recovery).
 *
 * Single <3ms-target @ 26MP CUDA-Graph-safe pass fusing: hue-preserving rational-shoulder highlight
 * compression (uniform RGB scale by compressed_L / orig_L so specular skin/fabric never shifts hue or
 * clips), smooth multiplicative shadow toe lift preserving the deep black anchor, and perceptual OKLab
 * split-toning with host-precomputed cos/sin hues (zero kernel trigonometry -> ptxas STACK:0 LOCAL:0)
 * followed by a 22-iteration fixed-L OKLab chroma gamut bisection before sRGB encode. All device
 * pointers must be cudaMalloc'd and 4-byte aligned; in-place dst==src is allowed since the pass is
 * purely pixel-wise. Kernels use zero workspace and are CUDA-Graph capture safe.
 */

#include <stddef.h>
#include <stdint.h>

/* Include the real CUDA runtime types when available (nvcc / CUDA SDK); otherwise fall back to
 * an opaque stream handle so this portable C11/C++17 header compiles without CUDA headers.
 * Binary compatibility holds: cudaStream_t is an opaque pointer type either way. */
#if defined(__has_include)
  #if __has_include(<cuda_runtime.h>)
    #include <cuda_runtime.h>
  #else
    typedef void* cudaStream_t;
  #endif
#else
  typedef void* cudaStream_t;
#endif

#ifndef FDIT_API
  #ifdef _WIN32
    #ifdef FERRITE_DIT_BUILD_DLL
      #define FDIT_API __declspec(dllexport)
    #else
      #define FDIT_API __declspec(dllimport)
    #endif
  #else
    #define FDIT_API __attribute__((visibility("default")))
  #endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Highlight recovery configuration (pure-C11 POD: sizeof == 64, alignof == 4; pointer-free). */
typedef struct FditHighlightRecoveryConfig {
    float highlight_compress; /* rational-shoulder highlight compression strength [0, 1] (default 0.65f) */
    float highlight_pivot;    /* luma above which compression engages [0.5, 0.95] (default 0.72f) */
    float rolloff_knee;       /* soft-knee ramp width for engage/tone bands [0.05, 0.5] (default 0.18f) */
    float shadow_lift;        /* multiplicative shadow toe lift, black-anchored [-0.5, 0.5] (default 0.12f) */
    float shadow_pivot;       /* luma below which toe lift acts [0.05, 0.45] (default 0.28f) */
    float shadow_hue_deg;     /* OKLCh shadow tint hue angle in degrees (finite; any magnitude wraps) (default 45.f warm amber) */
    float shadow_sat;         /* OKLab chroma injection strength for shadows [0, 1] (default 0.18f) */
    float highlight_hue_deg;  /* OKLCh highlight tint hue angle in degrees (finite; any magnitude wraps) (default 265.f cool blue) */
    float highlight_sat;      /* OKLab chroma injection strength for highlights [0, 1] (default 0.14f) */
    float split_balance;      /* shadow(-1)..highlight(+1) tone balance bias [-1, 1] (default 0.f) */
    float opacity;            /* global effect blend over original [0, 1]; <=0 -> exact bit-copy fast path (default 1.f) */
    int32_t is_linear;        /* {0 = sRGB in/out, 1 = linear} (default 0) */
    int32_t invert_mask;      /* {0 = mask gates effect, 1 = inverse mask gates} (default 0) */
    int32_t reserved[3];      /* must be all zero (default zeros) */
} FditHighlightRecoveryConfig;

/* Populate out_cfg with documented defaults. NULL-safe no-op otherwise. */
FDIT_API void fdit_highlight_recovery_default_config(FditHighlightRecoveryConfig* out_cfg);

/* Pure-CUDA highlight recovery / shadow lift / split-toning over HWC FP32 RGB buffers (width*height pixels).
 * Optional mask may be NULL (treated as all-ones full strength); non-finite mask samples count as 0.0f.
 * Returns:
 *   0 success; -1 NULL required ptr (src/dst/cfg); -2 invalid dims / non-finite or out-of-range cfg /
 *   misaligned (<4B) pointers / partial overlap involving mask or src-vs-dst (full dst==src IS allowed);
 *   -3 CUDA launch error. No cudaMalloc/cudaFree/cudaDeviceSynchronize in the hot path (Graph-capture safe). */
FDIT_API int32_t fdit_highlight_recovery_apply_f32(const float* src, float* dst, const float* mask,
                                                   int width, int height,
                                                   const FditHighlightRecoveryConfig* cfg, cudaStream_t stream);

#ifdef __cplusplus
} /* extern "C" */

static_assert(sizeof(FditHighlightRecoveryConfig) == 64, "FditHighlightRecoveryConfig must be 64 bytes");
static_assert(alignof(FditHighlightRecoveryConfig) == 4, "FditHighlightRecoveryConfig must have 4-byte alignment");
#else /* !__cplusplus — strict C11 checks */
_Static_assert(sizeof(FditHighlightRecoveryConfig) == 64, "FditHighlightRecoveryConfig must be 64 bytes");
#if !defined(_MSC_VER)
_Static_assert(_Alignof(FditHighlightRecoveryConfig) == 4, "FditHighlightRecoveryConfig must have 4-byte alignment");
#endif
#endif

#endif /* FDIT_W22A_HIGHLIGHT_RECOVERY_H */
