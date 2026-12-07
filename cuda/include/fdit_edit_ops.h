#ifndef FERRITE_DIT_EDIT_OPS_H
#define FERRITE_DIT_EDIT_OPS_H

/*
 * Ferrite-DiT Phase E1 — Native C++/CUDA Inpaint ROI, Outpaint Canvas & Laplacian Pyramid Blend.
 *
 * Portable C11 / C++17 header compatible with MSVC (/W4, DLL import/export), GCC, and Clang.
 * Image layout: packed HWC FP16 (__half / uint16_t) [H, W, 3] RGB; masks: [H, W] FP32 in [0, 1].
 * Guarantees:
 *   - Strict 0-ULP bit-exact pixel lock (out == base) wherever mask <= 0.0f.
 *   - NaN / +/-Inf safe (preserves HDR linear RGB up to FP16 finite max 65504.0).
 *   - Zero VRAM leaks (optional caller scratch for zero-alloc graph replay, or RAII temp alloc).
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

#define FDIT_OUTPAINT_PAD_MIRROR_BLUR  0  /* Reflected mirror border + Gaussian blur (best for DiffDiff) */
#define FDIT_OUTPAINT_PAD_SOLID        1  /* Flat color fill (e.g. #808080 for FLUX.3 outpaint LoRA) */
#define FDIT_OUTPAINT_PAD_EDGE_HOLD    2  /* Replicated border clamp + Gaussian blur */

typedef struct FditEditRoi {
    int32_t has_mask;        /* 1 if any finite mask pixel >= threshold, else 0 */
    int32_t crop_x;          /* Inclusive crop origin X in source image [0, img_w) */
    int32_t crop_y;          /* Inclusive crop origin Y in source image [0, img_h) */
    int32_t crop_w;          /* Crop width in source pixels (aligned to align_px when possible) */
    int32_t crop_h;          /* Crop height in source pixels (aligned to align_px when possible) */
    int32_t work_w;          /* Target DiT/VAE working width (multiple of align_px) */
    int32_t work_h;          /* Target DiT/VAE working height (multiple of align_px) */
    int32_t mask_x0;         /* Tight raw mask bounding box [mask_x0, mask_x1) */
    int32_t mask_y0;         /* Tight raw mask bounding box [mask_y0, mask_y1) */
    int32_t mask_x1;
    int32_t mask_y1;
    float   scale_x;         /* work_w / crop_w */
    float   scale_y;         /* work_h / crop_h */
} FditEditRoi;

/* Pure-CPU deterministic Crop-to-Mask ROI planner (NaN-safe, handles empty/tiny/edge/full masks).
 *   - mask_threshold: typically 0.05f (pass <= 0 for 1e-4f).
 *   - target_res: working side length sqrt(work_w*work_h) (pass <= 0 for 1024).
 *   - context_margin: fraction of max(bbox_w, bbox_h) padded on each side (pass < 0 for 0.35f).
 *   - align_px: spatial alignment stride (pass <= 0 for 16, FLUX.2/3 VAE stride).
 * Returns 0 on success (including empty mask where out_roi->has_mask == 0), negative on error. */
FDIT_API int32_t fdit_edit_plan_inpaint_roi(
    int32_t img_w,
    int32_t img_h,
    const float* mask_host_f32,
    float mask_threshold,
    int32_t target_res,
    float context_margin,
    int32_t align_px,
    FditEditRoi* out_roi);

/* GPU crop + bilinear/box-filtered resize on packed HWC FP16 (channels in {1, 3, 4}). */
FDIT_API int32_t fdit_edit_crop_resize_f16(
    const void* src_f16,
    int32_t src_w,
    int32_t src_h,
    int32_t channels,
    int32_t crop_x,
    int32_t crop_y,
    int32_t crop_w,
    int32_t crop_h,
    void* dst_f16,
    int32_t dst_w,
    int32_t dst_h,
    cudaStream_t stream);

/* GPU 1-click mask morphological dilation + separable Gaussian feather ([H, W] F32 in [0, 1]).
 * Supports safe in-place (mask_in_f32 == mask_out_f32). */
FDIT_API int32_t fdit_edit_feather_mask_f32(
    const float* mask_in_f32,
    float* mask_out_f32,
    int32_t width,
    int32_t height,
    int32_t dilate_px,
    float feather_px,
    cudaStream_t stream);

/* GPU Outpaint / Expand canvas initializer + smooth raised-cosine feathered mask generator.
 *   - dst_rgb_f16:  [(src_h+pad_t+pad_b), (src_w+pad_l+pad_r), 3] HWC FP16 (device).
 *   - dst_mask_f32: [(src_h+pad_t+pad_b), (src_w+pad_l+pad_r)] F32 (device, nullable).
 *   - Strictly preserves src_rgb_f16 bits (0-ULP) inside the interior rectangle.
 *   - Feather ramp is applied ONLY along edges with pad_* > 0 (unpadded edges stay 0.0f!).
 *   - blur_radius_px: separable Gaussian blur radius applied ONLY to padded area (<= 0 -> 16.0f
 *     for MIRROR_BLUR / EDGE_HOLD; ignored for SOLID). */
FDIT_API int32_t fdit_edit_prepare_outpaint_f16(
    const void* src_rgb_f16,
    int32_t src_w,
    int32_t src_h,
    int32_t pad_l,
    int32_t pad_r,
    int32_t pad_t,
    int32_t pad_b,
    int32_t pad_mode,
    float solid_r,
    float solid_g,
    float solid_b,
    float feather_px,
    float blur_radius_px,
    void* dst_rgb_f16,
    float* dst_mask_f32,
    cudaStream_t stream);

/* Exact device scratch bytes needed by fdit_edit_laplacian_blend_f16 for zero-alloc execution.
 * Pass num_levels <= 0 for auto selection (5..7 based on min(width, height)). Returns 0 on error. */
FDIT_API size_t fdit_edit_laplacian_scratch_bytes(
    int32_t width,
    int32_t height,
    int32_t num_levels);

/* Native CUDA Multi-Band Burt-Adelson Laplacian Pyramid Blend (5-7 levels, [H, W, 3] HWC FP16).
 *   - Guarantees strict 0-ULP bit-exact pixel lock (out == base) wherever mask_f32 <= 0.0f!
 *   - scratch_dev may be NULL (auto-allocates and frees before return with 0 B VRAM leak).
 *   - Safe for in-place out_rgb_f16 == base_rgb_f16. */
FDIT_API int32_t fdit_edit_laplacian_blend_f16(
    const void* base_rgb_f16,
    const void* edit_rgb_f16,
    const float* mask_f32,
    void* out_rgb_f16,
    int32_t width,
    int32_t height,
    int32_t num_levels,
    void* scratch_dev,
    size_t scratch_bytes,
    cudaStream_t stream);

/* Convenience ROI paste-back: resizes edited_work_f16 [roi.work_h, roi.work_w, 3] ->
 * [roi.crop_h, roi.crop_w, 3] and runs seamless Laplacian pyramid blend onto base_rgb_f16
 * [img_h, img_w, 3], locking EVERY pixel outside the crop AND every pixel with mask <= 0.0f
 * 0-ULP bit-exact! Safe for out_rgb_f16 == base_rgb_f16. */
FDIT_API int32_t fdit_edit_paste_roi_blend_f16(
    const void* base_rgb_f16,
    const void* edited_work_f16,
    const float* full_mask_f32,
    void* out_rgb_f16,
    int32_t img_w,
    int32_t img_h,
    const FditEditRoi* roi,
    int32_t num_levels,
    cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif /* FERRITE_DIT_EDIT_OPS_H */
