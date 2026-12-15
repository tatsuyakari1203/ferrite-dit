#ifndef FDIT_NTSS_RELIGHT_H
#define FDIT_NTSS_RELIGHT_H

/*
 * Ferrite-DiT Wave FD-W35 — Pure-CUDA 26MP 3D Normal-Transport Irradiance
 * Decomposition & Subsurface Terminator Scattering (3D-NTSS) Relight Compositor.
 *
 * Replaces CPU sRGB OpenCV Gaussian compositing with strict IEC 61966-2-1
 * Linear-Light two-scale SMEM irradiance decomposition, 3D MoGe-2 Fresnel-Rim
 * anti-veil gating on dark hair/garments, oxygenated-hemoglobin subsurface
 * scattering along 3D shadow terminators, and photon-scaled 26MP HF detail graft.
 *
 * Portable C11 / C++17 ABI, STACK:0 LOCAL:0, zero persistent VRAM leak.
 */

#include <stddef.h>
#include <stdint.h>

#if defined(__has_include)
#  if __has_include(<cuda_runtime.h>)
#    include <cuda_runtime.h>
#    define FDIT_NTSS_CUDA_RUNTIME_INCLUDED 1
#  endif
#endif
#ifndef FDIT_NTSS_CUDA_RUNTIME_INCLUDED
typedef struct CUstream_st* cudaStream_t;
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

typedef struct FditNtssRelightConfig {
    int32_t pore_radius_px;      /* Linear-light HF/LF split box radius [2..16]. Default 6 (@26MP). */
    int32_t irrad_radius_px;     /* Smooth diffuse irradiance ratio radius [8..32]. Default 24 (@26MP). */
    float   irrad_eps;           /* Linear irradiance ratio stabilizer [1e-4..0.05]. Default 0.008f. */
    float   ratio_min;           /* Minimum diffuse darkening ratio [0.02..1.0]. Default 0.12f. */
    float   ratio_max;           /* Maximum diffuse brightening ratio [1.0..6.0]. Default 3.20f. */
    float   dark_veil_veto;      /* Interior dark-hair/garment milky-haze veto [0..1]. Default 0.72f. */
    float   rim_boost;           /* 3D Fresnel-rim specular brilliance gain [0.5..2.0]. Default 1.08f. */
    float   sss_strength;        /* Hemoglobin subsurface terminator warmth [0..1]. Default 0.38f. */
    float   hf_min_gain;         /* Minimum 26MP pore/chain HF gain in deep shadow [0.1..1.0]. Default 0.40f. */
    float   hf_max_gain;         /* Maximum 26MP pore/chain HF gain in key/rim light [0.5..1.5]. Default 1.06f. */
    int32_t input_is_linear;     /* 0 = inputs are sRGB [0,1]; 1 = inputs are linear RGB. Default 0. */
    int32_t output_is_linear;    /* 1 = keep output in linear RGB for downstream GPU chain; 0 = sRGB. Default 1. */
} FditNtssRelightConfig;

#ifdef __cplusplus
static_assert(sizeof(FditNtssRelightConfig) == 48, "FditNtssRelightConfig must be 48 bytes");
#endif

FDIT_API void fdit_ntss_relight_default_config(FditNtssRelightConfig* out_cfg);

/* Workspace bytes required: 5 RGB FP32 planes = 15 * W * H * sizeof(float). */
FDIT_API size_t fdit_ntss_relight_workspace_bytes(int32_t width, int32_t height);

/* Execute 26MP 3D-NTSS Linear-Light Relight + Detail Graft on GPU.
 * Optional masks (d_rim_mask_opt, d_core_mask_opt, d_skin_mask_opt, d_protect_mask_opt) may be NULL.
 * If d_workspace_opt is NULL, allocates temporary scratch and frees before return (0 B leak!). */
FDIT_API int32_t fdit_ntss_relight_26mp_f32(
    const float* d_clean_rgb,
    const float* d_relit_rgb,
    const float* d_alpha_subj,
    const float* d_rim_mask_opt,
    const float* d_core_mask_opt,
    const float* d_skin_mask_opt,
    const float* d_protect_mask_opt,
    float* d_out_rgb,
    void* d_workspace_opt,
    size_t workspace_bytes,
    int32_t width,
    int32_t height,
    const FditNtssRelightConfig* cfg,
    cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif /* FDIT_NTSS_RELIGHT_H */
