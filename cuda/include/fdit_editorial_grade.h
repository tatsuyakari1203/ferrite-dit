#ifndef FERRITE_DIT_EDITORIAL_GRADE_H
#define FERRITE_DIT_EDITORIAL_GRADE_H

/*
 * Ferrite-DiT Wave FD-W18f — Pure-CUDA Master Vogue Anti-Glare & Subtractive H-K Density
 * Multi-Mask Editorial Grade (fdit_editorial_grade).
 *
 * Single <3ms @ 26MP CUDA-Graph-safe pass fusing: Toe-Clearance, Skin-Gated Hyperbolic Highlight
 * Ceiling, Helmholtz-Kohlrausch Subtractive Color Density, Dielectric Highlight Chroma Taper,
 * 65/35 Asymmetric 3D Contour Sculpt, and Exact 0-ULP Protect Lock. OKLab color science uses the
 * exact Bjorn Ottosson matrices with all trigonometry hoisted to the host (zero kernel stack).
 * All device pointers must be cudaMalloc'd and 4-byte aligned; in-place dst==src is allowed since
 * the pass is purely pixel-wise. Kernels use zero workspace and are CUDA-Graph capture safe.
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

/* Editorial grade configuration (pure-C11 POD: sizeof == 64, alignof == 4; pointer-free). */
typedef struct FditEditorialGradeConfig {
    float toe_black_lift;     /* smooth L-only toe clearance strength [-0.15, 0.15] (default -0.024f) */
    float toe_knee_l;         /* OkL upper knee where toe clearance decays to 0 [0.10, 0.60] (default 0.35f) */
    float skin_l_ceil;        /* hyperbolic skin OkL ceiling [0.65, 0.96] (default 0.84f) */
    float skin_l_knee;        /* hyperbolic skin compression start OkL [0.40, 0.85], < skin_l_ceil (default 0.68f) */
    float bg_l_gain;          /* background/non-skin exposure multiplier [0.5, 2.0] (default 1.0f) */
    float bg_l_gamma;         /* background/non-skin midtone gamma [0.5, 2.0] (default 1.08f) */
    float chroma_scale;       /* OKLCh chroma multiplier [0.0, 2.0] (default 1.12f) */
    float hk_density_k;       /* Helmholtz-Kohlrausch subtractive density strength [0.0, 0.8] (default 0.28f) */
    float hl_chroma_taper;    /* dielectric pearl highlight chroma taper [0.0, 0.85] (default 0.50f) */
    float contour_burn;       /* 3D core-shadow mask burn (65% of sculpt) [0.0, 0.35] (default 0.08f) */
    float crest_dodge;        /* 3D key-crest mask dodge (35%, capped below skin_l_ceil) [0.0, 0.25] (default 0.04f) */
    float skin_hue_shift_deg; /* subtle skin OKLCh hue shift [-25.0, 25.0] (default 0.0f) */
    float bg_hue_shift_deg;   /* subtle BG OKLCh hue shift [-180.0, 180.0] (default 0.0f) */
    float protect_thresh;     /* protect_mask >= thresh -> exact 0-ULP passthrough [0.5, 1.0] (default 0.999f) */
    int32_t input_is_linear;  /* {0 = sRGB, 1 = linear} (default 0) */
    int32_t reserved;         /* must be 0 (default 0) */
} FditEditorialGradeConfig;

/* Populate out_cfg with documented defaults. NULL-safe no-op otherwise. */
FDIT_API void fdit_editorial_grade_default_config(FditEditorialGradeConfig* out_cfg);

/* Pure-CUDA multi-mask editorial grade over HWC FP32 RGB buffers (width*height pixels).
 * Optional mask pointers may be NULL (skin/key/shadow/protect). Returns:
 *   0 success; -1 NULL required ptr (src/dst/cfg); -2 invalid dims / non-finite or out-of-range cfg /
 *   misaligned (<4B) pointers / partial overlap (in-place dst==src IS allowed); -3 CUDA launch error. */
FDIT_API int32_t fdit_editorial_grade_rgb_f32(const float* d_src_rgb_hwc, const float* d_skin_mask_opt,
                                              const float* d_key_mask_opt, const float* d_shadow_mask_opt,
                                              const float* d_protect_mask_opt, float* d_dst_rgb_hwc,
                                              int32_t width, int32_t height,
                                              const FditEditorialGradeConfig* cfg, cudaStream_t stream);

#ifdef __cplusplus
} /* extern "C" */

static_assert(sizeof(FditEditorialGradeConfig) == 64, "FditEditorialGradeConfig must be 64 bytes");
static_assert(alignof(FditEditorialGradeConfig) == 4, "FditEditorialGradeConfig must have 4-byte alignment");
#else /* !__cplusplus — strict C11 checks */
_Static_assert(sizeof(FditEditorialGradeConfig) == 64, "FditEditorialGradeConfig must be 64 bytes");
#if !defined(_MSC_VER)
_Static_assert(_Alignof(FditEditorialGradeConfig) == 4, "FditEditorialGradeConfig must have 4-byte alignment");
#endif
#endif

#endif /* FERRITE_DIT_EDITORIAL_GRADE_H */
