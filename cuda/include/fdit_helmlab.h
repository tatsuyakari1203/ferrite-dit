#ifndef FERRITE_DIT_HELMLAB_H
#define FERRITE_DIT_HELMLAB_H

/*
 * Ferrite-DiT Wave FD-W14b — Helmlab 2026 Spec Rev 1 (arXiv:2602.23010, MIT License,
 * 2026-11-16): Pure-CUDA + Exact IEEE-754 FP64 Perceptual Color Space.
 *
 *   1) `helmgen` GenSpace (GF1-GF7 forward / GI1-GI7 inverse), exact FP64 host entry points
 *      plus fast FP32 single-pass CUDA kernels (STACK:0 LOCAL:0, sm_80;86;89;120).
 *   2) `helmlab-metric` MetricSpace base form (F1-F14 forward / I1-I14 inverse), exact FP64.
 *   3) `ΔE helmlab` (D1-D7) perceptual distance map over two interleaved HWC FP32 RGB images,
 *      with exact IEC 61966-2-1 sRGB EOTF linearization and the normative M_sRGB matrix
 *      (section 5.2) -> MetricSpace F1-F14 -> D1-D7, guarded SL so out-of-domain pixels stay
 *      finite (documented ceiling ΔE <= (1/dist_compress)^dist_post_power = 0.150d).
 *   4) 26MP GenSpace color grading (sRGB/lin -> XYZ -> helmgen GF -> grade(L,a,b) -> helmgen GI
 *      -> XYZ -> M_sRGB_inv -> linear RGB -> clamp [0,1] -> sRGB/lin) with dry/wet strength blend,
 *      optional skin-protection map, shadow lift, contrast around pivot 0.5, lightness shift,
 *      smooth highlight soft-knee roll and rigid (a,b) hue rotation + chroma scale that keeps the
 *      grey axis a=b=0 strictly neutral. Identity defaults round-trip within < 2e-4; eff_w <= 0
 *      yields an exact 0-ULP bitwise copy of the input.
 *
 * All device pointers must be 4-byte aligned cudaMalloc'd allocations; in-place operation is
 * allowed exactly where documented below. Kernels use zero workspace and are CUDA-Graph capture
 * safe (grid <= 4096, block = 256, int64_t pixel indexing idx*3, grid-stride).
 *
 * Portable C11 / C++17 header matching ferrite_dit_api.h FDIT_API visibility macro.
 */
#include <stddef.h>
#include <stdint.h>
#include <cuda_runtime.h>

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

/* Perceptual grading configuration (pure-C11 POD: sizeof == 32, alignof == 4). */
typedef struct FditHelmlabGradeConfig {
    float   lightness_shift;   /* additive L offset in [-1, 1], default 0.0f */
    float   contrast;          /* L contrast around pivot 0.5 in [0.1, 4.0], default 1.0f */
    float   chroma_scale;      /* chroma multiplier in [0.0, 4.0], default 1.0f */
    float   hue_rotate_deg;    /* rigid (a,b) plane rotation in [-180, 180] deg, default 0.0f */
    float   shadow_lift;       /* shadow lift in [-0.5, 0.5] (smooth (1-L)^2 weight), default 0.0f */
    float   highlight_roll;    /* highlight shoulder roll in [0.0, 1.0] (smooth soft-knee), default 0.0f */
    int32_t input_is_linear;   /* 0 = sRGB [0,1], 1 = linear Rec.709 RGB [0,1], default 0 */
    float   strength;          /* dry/wet blend in [0, 1], default 1.0f */
} FditHelmlabGradeConfig;

/* Exact IEEE-754 FP64 `helmlab-metric` base form Steps F1-F14 (interleaved [n, 3]).
 * In-place (host_xyz == host_lab) allowed. NULL -> -1; n <= 0 or partial overlap -> -2. */
FDIT_API int32_t fdit_helmlab_metric_xyz_to_lab_f64(const double* host_xyz, double* host_lab, int64_t n);

/* Exact IEEE-754 FP64 `helmlab-metric` inverse Steps I1-I14 (interleaved [n, 3]).
 * In-place allowed; same error codes as above. */
FDIT_API int32_t fdit_helmlab_metric_lab_to_xyz_f64(const double* host_lab, double* host_xyz, int64_t n);

/* Exact IEEE-754 FP64 `helmgen` forward Steps GF1-GF7 (interleaved [n, 3]). In-place allowed. */
FDIT_API int32_t fdit_helmlab_gen_xyz_to_lab_f64(const double* host_xyz, double* host_lab, int64_t n);

/* Exact IEEE-754 FP64 `helmgen` inverse Steps GI1-GI7 (interleaved [n, 3]). In-place allowed. */
FDIT_API int32_t fdit_helmlab_gen_lab_to_xyz_f64(const double* host_lab, double* host_xyz, int64_t n);

/* Pure-CUDA single-pass 26MP `ΔE helmlab` map [H, W] from two interleaved HWC FP32 RGB images
 * [H, W, 3]. Linearizes with the exact IEC 61966-2-1 sRGB EOTF when input_is_linear == 0, then
 * M_sRGB -> MetricSpace F1-F14 -> ΔE D1-D7 per pixel. SL is guarded (|SL| < 1e-6 -> 1e-6) so
 * out-of-domain pixels stay finite; identical inputs produce exact 0.0f (aliased d_rgb_a_hwc ==
 * d_rgb_b_hwc const-const aliasing allowed). Mutable overlap with d_out_de_hw / partial A-B
 * overlap / 4B misalignment / bad dims / invalid input_is_linear -> -2; NULL -> -1.
 * 0 B workspace, CUDA-Graph capture safe, STACK:0 LOCAL:0 across sm_80;86;89;120. */
FDIT_API int32_t fdit_helmlab_delta_e_rgb_f32(const float* d_rgb_a_hwc, const float* d_rgb_b_hwc,
                                              float* d_out_de_hw, int32_t width, int32_t height,
                                              int32_t input_is_linear, cudaStream_t stream);

/* Writes the exact normative grading defaults into out_cfg (NULL-safe). */
FDIT_API void fdit_helmlab_grade_default_config(FditHelmlabGradeConfig* out_cfg);

/* Pure-CUDA single-pass 26MP perceptual grading in `helmgen` GenSpace:
 * sRGB/lin -> XYZ -> helmgen GF1-GF7 -> grade(L,a,b) -> helmgen GI1-GI7 -> XYZ -> M_sRGB_inv ->
 * linear RGB -> clamp [0,1] -> sRGB/lin encode (when input_is_linear == 0), blended with the
 * input by eff_w = strength * (skin ? 1 - clamp01(skin) : 1). eff_w <= 0 gives an exact 0-ULP
 * bitwise copy of the input; identity defaults round-trip within < 2e-4. Exact in-place
 * d_in_rgb_hwc == d_out_rgb_hwc allowed; partial overlap / mutable overlap with the skin map /
 * 4B misalignment / invalid or non-finite cfg -> -2; NULL required pointers -> -1.
 * d_skin_protect_hw_opt is an optional [H, W] single-channel FP32 map (may be NULL).
 * 0 B workspace, CUDA-Graph capture safe, STACK:0 LOCAL:0 across sm_80;86;89;120. */
FDIT_API int32_t fdit_helmlab_gen_grade_rgb_f32(const float* d_in_rgb_hwc, float* d_out_rgb_hwc,
                                                int32_t width, int32_t height,
                                                const float* d_skin_protect_hw_opt,
                                                const FditHelmlabGradeConfig* cfg, cudaStream_t stream);

#ifdef __cplusplus
} /* extern "C" */
#endif

#ifdef __cplusplus
static_assert(sizeof(FditHelmlabGradeConfig) == 32, "FditHelmlabGradeConfig must be 32 bytes");
static_assert(alignof(FditHelmlabGradeConfig) == 4, "FditHelmlabGradeConfig must have 4-byte alignment");
#endif

#endif /* FERRITE_DIT_HELMLAB_H */
