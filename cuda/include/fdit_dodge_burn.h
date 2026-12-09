// fdit_dodge_burn.h -- Wave FD-W21d: Pure-CUDA Asymmetric Studio 3D Dodge & Burn Contour Sculptor.
// Public C ABI (pure C11 PODs): hue-locked, midtone-weighted, skin-ceiling-capped dodge & burn driven by
// separate dodge & burn masks (e.g. from MoGe-2 3D normals FD-W18b), with exact 0-ULP protect invariance.
// Zero internal cudaMalloc / cudaFree / cudaDeviceSynchronize => 100% CUDA-Graph safe.

#ifndef FDIT_DODGE_BURN_H_
#define FDIT_DODGE_BURN_H_

#include <stdint.h>

#include <cuda_runtime_api.h>

#ifndef FDIT_API
#if defined(_WIN32) || defined(__CYGWIN__) || defined(_MSC_VER) || defined(__MINGW32__) || defined(__MINGW64__) || defined(__WIN32__) || defined(_WIN64) || defined(WIN32) || defined(__TOS_WIN__) || defined(__WINDOWS__) || defined(__CYGWIN32__)
#if defined(FERRITE_DIT_BUILD_DLL)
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

// ---------------------------------------------------------------------------
// FditDodgeBurnConfig: 12 scalars, sizeof == 48, alignof == 4. All fields must be finite and within range for fdit_dodge_burn_apply_rgb_f32.
// ---------------------------------------------------------------------------
typedef struct FditDodgeBurnConfig {
    float dodge_strength;      // [0.0, 0.50] asymmetric highlight crest dodge (default 0.07f -- 35% of 3D sculpt)
    float burn_strength;       // [0.0, 0.50] asymmetric contour shadow burn (default 0.13f -- 65% of 3D sculpt)
    float dodge_l_ceil;        // [0.60, 0.98] OkL ceiling above which dodge smoothly tapers to 0 (default 0.84f -- anti-glare!)
    float burn_l_floor;        // [0.02, 0.40] OkL floor below which burn smoothly tapers to 0 (default 0.12f -- anti-crush!)
    float burn_chroma_boost;   // [0.0, 0.50] subtle rich shadow chroma preservation on burn (default 0.12f)
    float dodge_chroma_taper;  // [0.0, 0.60] subtle dielectric pearl chroma taper on dodge crests (default 0.25f)
    float opacity;             // [0.0, 1.0] overall strength (default 1.0f)
    float protect_thresh;      // [0.5, 1.0] protect_mask >= protect_thresh -> exact 0-ULP passthrough (default 0.999f)
    int32_t input_is_linear;   // {0 = sRGB, 1 = linear} (default 0)
    int32_t reserved0;         // must be 0
    int32_t reserved1;         // must be 0
    int32_t reserved2;         // must be 0
} FditDodgeBurnConfig;

// Fill *out_cfg with the documented defaults. NULL-safe no-op.
FDIT_API void fdit_dodge_burn_default_config(FditDodgeBurnConfig* out_cfg);

// Single fused grid-stride kernel applying hue-locked dodge & burn in OKLab space: dodge weights taper above
// dodge_l_ceil, burn weights taper below burn_l_floor, chroma is boosted on burn / tapered on dodge with an
// 18-iteration fixed-L chroma gamut bisection, then blended with opacity. Exact 0-ULP passthrough (3x uint32_t copy)
// when protect >= protect_thresh OR opacity <= 0 OR both masks <= 0. dst == src (in-place) is allowed; any overlap
// between dst and a mask pointer is rejected. ZERO cudaMalloc, ZERO synchronization => fully CUDA-Graph capture/replay safe.
// Returns: 0 success; -1 NULL required ptr (src/dst/cfg); -2 invalid dims/overflow/invalid or non-finite cfg
// (burn_l_floor >= dodge_l_ceil or reserved != 0)/misaligned (<4B)/partial overlap; -3 CUDA launch error.
// d_dodge_mask_opt / d_burn_mask_opt / d_protect_mask_opt may be NULL (missing dodge/burn mask behaves as all-zero).
FDIT_API int32_t fdit_dodge_burn_apply_rgb_f32(const float* d_src_rgb_hwc, const float* d_dodge_mask_opt, const float* d_burn_mask_opt, const float* d_protect_mask_opt, float* d_dst_rgb_hwc, int32_t width, int32_t height, const FditDodgeBurnConfig* cfg, cudaStream_t stream);

#ifdef __cplusplus
} /* extern "C" */

static_assert(sizeof(FditDodgeBurnConfig) == 48, "FditDodgeBurnConfig must be exactly 48 bytes");
static_assert(alignof(FditDodgeBurnConfig) == 4, "FditDodgeBurnConfig alignment must be 4");
#endif /* __cplusplus */

#if !defined(__cplusplus) && defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(sizeof(FditDodgeBurnConfig) == 48, "FditDodgeBurnConfig must be exactly 48 bytes");
#if !defined(_MSC_VER)
_Static_assert(_Alignof(FditDodgeBurnConfig) == 4, "FditDodgeBurnConfig alignment must be 4");
#endif
#endif

#endif /* FDIT_DODGE_BURN_H_ */
