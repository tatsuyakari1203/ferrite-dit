// fdit_vision3_grain.h -- Wave FD-W16c (FM-39): Pure-CUDA Zero-Workspace Fused
// Kodak Vision3 DLT Silver-Halide Clumped Film Grain Kernel. C ABI (+2 exports).
#ifndef FDIT_VISION3_GRAIN_H
#define FDIT_VISION3_GRAIN_H

#include <stdint.h>

#if !defined(FDIT_API)
#if defined(_WIN32) || defined(__CYGWIN__)
#if defined(FERRITE_DIT_BUILD_DLL)
#define FDIT_API __declspec(dllexport)
#else
#define FDIT_API __declspec(dllimport)
#endif
#else
#define FDIT_API __attribute__((visibility("default")))
#endif
#endif

#include <cuda_runtime_api.h>

#ifdef __cplusplus
extern "C" {
#endif

// Pure-C11 POD config: 20 scalars, sizeof == 80, alignof == 4.
typedef struct FditVision3GrainConfig {
    float amount;            // default 0.40   grain amount [0, ...)
    float strength;          // default 1.0    grain strength [0, ...)
    float size_px;           // default 1.65   clump size in px [0.5, 5.0]
    float roughness;         // default 0.45   fine/clump blend [0, 1]
    float chroma_ratio;      // default 0.35   chroma share [0, 1]
    float size_scale_rgb[3]; // default {0.84, 1.00, 1.32} per-channel scale [0.3, 3.0]
    float mtf_sigma_px;      // default 0.42   MTF blur sigma px [0, 3.0]
    float env_l0;            // default 0.48   H&D envelope pivot luminance (0.15, 0.85)
    float env_alpha;         // default 1.60   H&D envelope alpha >= 0.25
    float env_beta;          // default 1.73   H&D envelope beta >= 0.25
    float opacity;           // default 26.0   soft-light blend weight [0, 100]
    int32_t monochrome;      // default 0      1 = single luma-referenced grain field
    int32_t seed;            // default 5219   hash seed
    int32_t tile_y0;         // default 0      tile origin y (coordinate-invariant hashing)
    int32_t tile_x0;         // default 0      tile origin x (coordinate-invariant hashing)
    int32_t full_h;          // default 0      full frame height for reflect-clamp (0 = height)
    int32_t full_w;          // default 0      full frame width for reflect-clamp (0 = width)
    int32_t input_is_linear; // default 0      1 = src/dst in linear light, convert via sRGB TRC
} FditVision3GrainConfig;

// Fill *out_cfg with defaults (NULL-safe no-op).
FDIT_API void fdit_vision3_grain_default_config(FditVision3GrainConfig* out_cfg);

// Fused zero-workspace film grain pass over an interleaved RGB HWC float buffer.
// d_gray50_rgb_hwc_opt: optional RGB HWC output of the pre-blend gray-50 grain signal.
// d_mask_hw_opt: optional single-channel HxW multiplicative mask (clamped finite values).
// Returns 0 on success, -1 on NULL required args, -2 on invalid params/overlap/misalign,
// -3 on kernel launch failure.
FDIT_API int32_t fdit_vision3_grain_rgb_f32(
    const float* d_src_rgb_hwc, float* d_dst_rgb_hwc, float* d_gray50_rgb_hwc_opt,
    const float* d_mask_hw_opt, int32_t width, int32_t height,
    const FditVision3GrainConfig* cfg, cudaStream_t stream);

#ifdef __cplusplus
} /* extern "C" */

static_assert(sizeof(FditVision3GrainConfig) == 80, "FditVision3GrainConfig must be 80 bytes");
static_assert(alignof(FditVision3GrainConfig) == 4, "FditVision3GrainConfig must be 4-byte aligned");
#else
/* C11 fallback */
_Static_assert(sizeof(FditVision3GrainConfig) == 80, "FditVision3GrainConfig must be 80 bytes");
_Static_assert(_Alignof(FditVision3GrainConfig) == 4, "FditVision3GrainConfig must be 4-byte aligned");
#endif

#endif /* FDIT_VISION3_GRAIN_H */
