// fdit_normal_masks.h -- Wave FD-W18b: Pure-CUDA Zero-Workspace 3D Surface-Normal & Metric-Depth Relighting Mask Generator.
// Public C ABI (pure C11 PODs) for auto-fitting a Lambertian key-light vector from normals/RGB, and for generating the four single-pass relighting masks: Key-Facing, Core-Shadow, Fresnel-Rim, Depth-Band. Targets 3P & Ferrite Studio skin/object sculpting workflows.

#ifndef FDIT_NORMAL_MASKS_H_
#define FDIT_NORMAL_MASKS_H_

#include <stdint.h>

#include <cuda_runtime_api.h>

#if defined(_WIN32) || defined(__CYGWIN__) || defined(_MSC_VER) || defined(__MINGW32__) || defined(__MINGW64__) || defined(__WIN32__) || defined(_WIN64) || defined(WIN32) || defined(__TOS_WIN__) || defined(__WINDOWS__) || defined(__CYGWIN32__)
#if defined(FERRITE_DIT_BUILD_DLL)
#define FDIT_API __declspec(dllexport)
#else
#define FDIT_API __declspec(dllimport)
#endif
#else
#define FDIT_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

// ---------------------------------------------------------------------------
// FditNormalMasksConfig: 12 scalars, sizeof == 48, alignof == 4. All fields must be finite and within range for fdit_normal_light_masks_f32.
// ---------------------------------------------------------------------------
typedef struct FditNormalMasksConfig {
    float light_dir[3];      // unit key-light direction {0.35, -0.45, 0.82} (normalized on host); norm must be > 0
    float key_power;         // [0.5, 4.0] default 1.35 -- pow(max(N.L, 0), key_power)
    float core_lo;           // [-1.0, 0.5] default -0.25 -- turning core-shadow lower bound of N.L
    float core_hi;           // (core_lo .. 0.9] default 0.30 -- turning core-shadow upper bound of N.L
    float rim_power;         // [0.5, 6.0] default 2.5 -- pow(1 - |N.V|, rim_power), V = (0, 0, 1)
    float depth_center_m;    // [0.01, 500.0] default 2.0 -- metric depth band center in meters
    float depth_half_width_m;// [0.01, 200.0] default 0.75 -- half-width of smooth depth band
    float depth_softness_m;  // [0.005, 100.0] default 0.35 -- edge softness of depth band
    float mask_gamma;        // [0.25, 4.0] default 1.0 -- applied as powf(clamp01(m), mask_gamma) before storing each output
    int32_t input_is_linear; // {0 = sRGB, 1 = linear} (used by key-light auto-fit luma weighting)
} FditNormalMasksConfig;

// ---------------------------------------------------------------------------
// FditKeyLightResult: 6 scalars, sizeof == 24, alignof == 4. Output of fdit_normal_fit_key_light_f32.
// ---------------------------------------------------------------------------
typedef struct FditKeyLightResult {
    float light_dir[3]; // fitted unit Lambertian key-light vector ({0, 0, 1} fallback when degenerate)
    float confidence;   // [0, 1] normalized vector strength
    int32_t valid_pixels;
    float mean_luma;
} FditKeyLightResult;

// Fill *out_cfg with the documented defaults (light_dir normalized). NULL-safe no-op.
FDIT_API void fdit_normal_masks_default_config(FditNormalMasksConfig* out_cfg);

// Auto-fit a Lambertian key-light vector from per-pixel normals (+ optional RGB / weight mask). Zero workspace: a compact static __device__ accumulator is zeroed via cudaMemcpyToSymbolAsync and read back with cudaMemcpyFromSymbolAsync + cudaStreamSynchronize. Returns 0 on success, -1 on NULL required args, -2 on invalid dims/ranges/alignment/overflow. d_mask_hw_opt may be NULL (per-pixel weight defaults to 1).
FDIT_API int32_t fdit_normal_fit_key_light_f32(const float* d_rgb_hwc, const float* d_normal_hw3, const float* d_mask_hw_opt, int32_t width, int32_t height, int32_t input_is_linear, FditKeyLightResult* out_result, cudaStream_t stream);

// Single fused grid-stride kernel producing up to four relighting masks in one pass: Key-Facing (d_key_mask_hw_opt), Core-Shadow (d_core_shadow_hw_opt), Fresnel-Rim (d_rim_mask_hw_opt), Depth-Band (d_depth_band_hw_opt, requires d_depth_hw_opt). ZERO cudaMalloc, ZERO synchronization => fully CUDA-Graph capture/replay safe and bit-exact across replays. At least one output must be non-NULL; outputs must not overlap inputs or each other. Returns 0 on success, -1 on NULL required args / all outputs NULL / depth-band without depth, -2 on invalid dims/ranges/non-finite cfg/zero light_dir norm/misalignment/overlap.
FDIT_API int32_t fdit_normal_light_masks_f32(const float* d_normal_hw3, const float* d_depth_hw_opt, float* d_key_mask_hw_opt, float* d_core_shadow_hw_opt, float* d_rim_mask_hw_opt, float* d_depth_band_hw_opt, int32_t width, int32_t height, const FditNormalMasksConfig* cfg, cudaStream_t stream);

#ifdef __cplusplus
} /* extern "C" */

static_assert(sizeof(FditNormalMasksConfig) == 48, "FditNormalMasksConfig must be exactly 48 bytes");
static_assert(alignof(FditNormalMasksConfig) == 4, "FditNormalMasksConfig alignment must be 4");
static_assert(sizeof(FditKeyLightResult) == 24, "FditKeyLightResult must be exactly 24 bytes");
static_assert(alignof(FditKeyLightResult) == 4, "FditKeyLightResult alignment must be 4");
#endif /* __cplusplus */

#endif /* FDIT_NORMAL_MASKS_H_ */
