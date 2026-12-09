#ifndef FERRITE_DIT_HSL_SELECTIVE_H
#define FERRITE_DIT_HSL_SELECTIVE_H

/*
 * Ferrite-DiT Wave FD-W21e — Pure-CUDA 8-Band CaptureOne/Lightroom-Grade Perceptual
 * OKLCh Selective Color Editor (fdit_hsl_selective).
 *
 * Independent Hue / Chroma / Lightness adjustments across 8 perceptual hue bands
 * (Red 25°, Orange 55°, Yellow 100°, Green 145°, Aqua 195°, Blue 260°, Purple 305°,
 * Magenta 345° in OKLCh degrees) with smooth overlapping raised-cosine hue weights,
 * subtractive Helmholtz-Kohlrausch density on boosted bands, region mask, and an exact
 * 0-ULP protect lock (< 3 ms @ 26MP, 100% CUDA-Graph safe). All band trigonometry is
 * precomputed into a compact 256-entry hue-angle LUT on the host so the pixel kernel
 * performs zero sinf/cosf calls (atan2f only -> zero kernel stack frame on sm_80/sm_120).
 * Color science uses the exact Bjorn Ottosson OKLab matrices with an 18-iteration
 * fixed-L chroma bisection gamut clamp. All device pointers must be cudaMalloc'd and
 * 4-byte aligned; in-place dst==src is allowed since the pass is purely pixel-wise.
 * The entry points perform ZERO internal cudaMalloc/cudaFree/cudaDeviceSynchronize and
 * are therefore CUDA-Graph capture safe.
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

/* Perceptual OKLCh hue-band centers in degrees (OKLCh hue angle). */
#define FDIT_HSL_BANDS 8 /* 0=Red(25), 1=Orange(55), 2=Yellow(100), 3=Green(145), \
                            4=Aqua(195), 5=Blue(260), 6=Purple(305), 7=Magenta(345) */

/* Selective color configuration (pure-C11 POD: 3*8 + 8 = 32 four-byte fields,
 * sizeof == 128, alignof == 4; pointer-free). */
typedef struct FditHslSelectiveConfig {
    float hue_shift_deg[FDIT_HSL_BANDS]; /* [-45.0, +45.0] deg per band (default 0) */
    float chroma_scale[FDIT_HSL_BANDS];  /* [0.0, 2.0] chroma multiplier per band (default 1.0) */
    float luma_shift[FDIT_HSL_BANDS];    /* [-0.30, +0.30] OkL additive shift per band (default 0) */
    float chroma_gate_lo;                /* [0.005, 0.15] min chroma below which neutral grays stay untouched (default 0.015f) */
    float chroma_gate_hi;                /* [chroma_gate_lo+0.01, 0.30] chroma where full band weight engages (default 0.06f) */
    float hk_density_k;                  /* [0.0, 0.60] Helmholtz-Kohlrausch subtractive density on boosted bands (default 0.0f) */
    float opacity;                       /* [0.0, 1.0] effect strength (default 1.0f) */
    float protect_thresh;                /* [0.5, 1.0] protect_mask >= protect_thresh -> exact 0-ULP passthrough (default 0.999f) */
    int32_t invert_mask;                 /* {0, 1} invert the region mask (default 0) */
    int32_t input_is_linear;             /* {0 = sRGB, 1 = linear} input/output color space (default 0) */
    int32_t reserved;                    /* must be 0 */
} FditHslSelectiveConfig;

/* Fill *out_cfg with the default configuration. NULL-safe no-op. */
FDIT_API void fdit_hsl_selective_default_config(FditHslSelectiveConfig* out_cfg);

/* Apply the 8-band selective color edit to a width*height HWC RGB float image.
 * d_src_rgb_hwc   : required, device RGB interleaved source (may equal d_dst for in-place).
 * d_mask_hw_opt   : optional per-pixel region mask [0,1] (NULL == fully masked in).
 * d_protect_hw_opt: optional per-pixel protect mask; >= protect_thresh -> exact 0-ULP copy.
 * d_dst_rgb_hwc   : required, device destination (in-place dst==src allowed).
 * Returns: 0 success; -1 NULL required pointer; -2 invalid dims/overflow/invalid or
 * non-finite cfg/misaligned (<4B)/partial overlap (dst==mask or dst==protect rejected);
 * -3 CUDA launch error. Never allocates or synchronizes internally (CUDA-Graph safe). */
FDIT_API int32_t fdit_hsl_selective_apply_rgb_f32(const float* d_src_rgb_hwc, const float* d_mask_hw_opt,
                                                  const float* d_protect_hw_opt, float* d_dst_rgb_hwc,
                                                  int32_t width, int32_t height,
                                                  const FditHslSelectiveConfig* cfg, cudaStream_t stream);

#ifdef __cplusplus
} /* extern "C" */

/* C++ layout guards: pure-C11 POD contract. */
static_assert(sizeof(FditHslSelectiveConfig) == 128, "FditHslSelectiveConfig must be exactly 128 bytes");
static_assert(alignof(FditHslSelectiveConfig) == 4, "FditHslSelectiveConfig must be 4-byte aligned");
#else
/* C11 layout guards (skip _Alignof on MSVC which lacks it pre-C23). */
_Static_assert(sizeof(FditHslSelectiveConfig) == 128, "FditHslSelectiveConfig must be exactly 128 bytes");
#if !defined(_MSC_VER)
_Static_assert(_Alignof(FditHslSelectiveConfig) == 4, "FditHslSelectiveConfig must be 4-byte aligned");
#endif
#endif

#endif /* FERRITE_DIT_HSL_SELECTIVE_H */
