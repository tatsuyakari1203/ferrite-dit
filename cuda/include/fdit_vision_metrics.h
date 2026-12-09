// fdit_vision_metrics.h — Wave FD-W17c: Pure-CUDA Vision-to-Math 26MP
// Photographic Telemetry & Quality Inspector (public C ABI surface).
#ifndef FDIT_VISION_METRICS_H
#define FDIT_VISION_METRICS_H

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

// Pure-C11 POD config (sizeof == 16, alignof == 4).
typedef struct FditVisionMetricsConfig {
  float   clip_thresh;       // highlight clip threshold in sRGB [0.90, 1.0] (default 0.996f)
  float   crush_thresh;      // shadow crush threshold in sRGB [0.0, 0.10]  (default 0.004f)
  float   mask_thresh;       // binary threshold for optional skin/ROI masks [0.01, 0.99] (default 0.5f)
  int32_t input_is_linear;   // {0 = sRGB encoded, 1 = linear light}          (default 0)
} FditVisionMetricsConfig;

// Pure-C11 POD result (24 scalars, sizeof == 96, alignof == 4).
typedef struct FditVisionMetricsResult {
  // sRGB Rec.709 Y' quantiles over finite pixels.
  float luma_p005;   // p0.5
  float luma_p01;    // p1
  float luma_p05;    // p5
  float luma_p50;    // median
  float luma_p95;    // p95
  float luma_p99;    // p99
  float luma_p995;   // p99.5
  float luma_mean;   // mean Y'
  float luma_std;    // std dev Y'
  float clip_pct;    // % pixels with max(R',G',B') >= clip_thresh   [0..100]
  float crush_pct;   // % pixels with min(R',G',B') <= crush_thresh  [0..100]
  float black_veil_rgb[3]; // per-channel p0.5 sRGB floor (milky/tinted haze detector)
  float oklab_chroma_mean; // Ottosson OKLab sqrt(a^2+b^2) mean
  float oklab_chroma_p95;  // Ottosson OKLab chroma p95 (hist over [0, 0.45])
  float mtf_uhf_energy;    // 1-px Laplacian RMS sharpness (pores/chains)
  float mtf_mid_energy;    // 3-px stride DoG micro-contrast RMS (facial/fabric relief)
  float skin_iline_angle_deg;   // BT.709 Y'CbCr hue angle on skin_mask (ideal ~123.0 deg; 0 if no skin)
  float skin_iline_spread_deg;  // circular angular std dev on skin_mask (deg)
  float skin_face_body_delta_e; // Euclidean OKLab deltaE*100 between skin & body_skin masks (0 if either absent)
  float dynamic_range_usage;    // clamp01(luma_p995 - luma_p005); flat/filmic compression < 0.75!
  int32_t skin_pixel_count;     // pixels with skin_mask >= mask_thresh
  int32_t non_finite_count;     // pixels containing any NaN/Inf component (excluded from all stats)
} FditVisionMetricsResult;

// Fill *out_cfg with defaults (clip=0.996f, crush=0.004f, mask=0.5f, linear=0). NULL-safe no-op.
FDIT_API void fdit_vision_metrics_default_config(FditVisionMetricsConfig* out_cfg);

// Analyze an HWC float RGB image (values interpreted per cfg.input_is_linear).
// d_skin_mask_hw_opt / d_body_skin_mask_hw_opt may be NULL (optional HW single-channel masks).
// Returns 0 on success, -1 on NULL required pointer, -2 on invalid parameters, -3 on CUDA error.
// Zero cudaMalloc inside: all device state lives in compact static __device__ accumulators (~21 KiB).
FDIT_API int32_t fdit_vision_metrics_analyze_rgb_f32(
    const float* d_rgb_hwc,
    const float* d_skin_mask_hw_opt,
    const float* d_body_skin_mask_hw_opt,
    int32_t width,
    int32_t height,
    const FditVisionMetricsConfig* cfg,
    FditVisionMetricsResult* out_result,
    cudaStream_t stream);

#ifdef __cplusplus
} // extern "C"
#endif

#ifdef __cplusplus
static_assert(sizeof(FditVisionMetricsConfig) == 16, "FditVisionMetricsConfig must be 16 bytes");
static_assert(alignof(FditVisionMetricsConfig) == 4, "FditVisionMetricsConfig alignof must be 4");
static_assert(sizeof(FditVisionMetricsResult) == 96, "FditVisionMetricsResult must be 96 bytes");
static_assert(alignof(FditVisionMetricsResult) == 4, "FditVisionMetricsResult alignof must be 4");
#endif

#endif // FDIT_VISION_METRICS_H
