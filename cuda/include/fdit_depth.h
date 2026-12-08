/*
 * Copyright 2026 Ferrite-DiT Contributors
 * SPDX-License-Identifier: MIT
 *
 * Wave FD-W10a: Native zero-cuDNN CUDA MoGe-2-ViT-S metric depth/normal engine
 * + physical linear-light optical depth bokeh.
 *
 * Pure C11 header: ZERO CUDA headers, zero C++ types. Included from
 * ferrite_dit_api.h; also safe to include standalone in any order.
 */
#ifndef FDIT_DEPTH_H
#define FDIT_DEPTH_H

#include <stddef.h>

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

/* ---- Status codes (0 = OK, negative = error) ---- */
#define FDIT_DEPTH_OK        0
#define FDIT_DEPTH_ERR_ARG  -1  /* NULL / out-of-range argument */
#define FDIT_DEPTH_ERR_CUDA -2  /* CUDA runtime failure */
#define FDIT_DEPTH_ERR_LOAD -3  /* safetensors open/parse/shape failure */
#define FDIT_DEPTH_ERR_OOM  -4  /* host or device allocation failure */
#define FDIT_DEPTH_ERR_WS   -5  /* bokeh workspace NULL or too small */

/* Opaque MoGe-2 handle: all weights + scratch live inside (single-thread use). */
typedef struct FditDepthMoge2 FditDepthMoge2;

/* Static info about a loaded MoGe-2 checkpoint. */
typedef struct FditDepthMoge2Info {
    int    width;        /* fixed token-grid base width (base_w) */
    int    height;       /* fixed token-grid base height (base_h) */
    int    num_tokens;   /* ViT token budget (1369 for the verified checkpoint) */
    size_t vram_bytes;   /* total device bytes owned by the handle (weights+scratch) */
    int    params;       /* total parameter count (all tensors decoded to fp32) */
} FditDepthMoge2Info;

/* Physical linear-light optical depth bokeh configuration.
 * coc = clamp((depth - focus_depth) / max(depth, 1e-4) * scale, -aperture_radius_px, +aperture_radius_px)
 * with scale = near_scale when depth < focus_depth, else far_scale. */
typedef struct FditDepthBokehConfig {
    float focus_depth;         /* metric depth plane rendered sharp (m) */
    float aperture_radius_px;  /* max |CoC| radius in pixels (0 => identity pass-through) */
    float near_scale;          /* CoC slope for depth < focus_depth (near side) */
    float far_scale;           /* CoC slope for depth > focus_depth (far side) */
    int   blades;              /* polygonal iris blades (>=5); 0 => circular aperture */
    float highlight_gain;      /* specular boost multiplier added above highlight_thresh */
    float highlight_thresh;    /* linear-light luma threshold for the specular boost */
    int   cats_eye;            /* 1 => cat's-eye optical vignette near frame corners */
    int   input_is_srgb;       /* 1 => decode sRGB transfer to linear light on input */
    int   output_as_srgb;      /* 1 => encode linear light back to sRGB on output */
} FditDepthBokehConfig;

/* Load the verified MoGe-2-ViT-S checkpoint (moge2_vits_fp16.safetensors, 337
 * tensors) into VRAM as one fp32 arena. Returns FDIT_DEPTH_OK on success;
 * *out is set to the new handle (never NULL on success). */
FDIT_API int fdit_depth_moge2_create(const char* safetensors_path,
                                     FditDepthMoge2** out);

/* Release ALL device memory owned by the handle (clean destructor, 0 B leak).
 * On success the handle's FditDepthMoge2Info-equivalent state (base_w/base_h,
 * num_tokens, total fp32 params, owned VRAM bytes) is fully released to 0 B. */
FDIT_API void fdit_depth_moge2_destroy(FditDepthMoge2* handle);

/* Run the full MoGe-2 forward on device RGB HWC [H, W, 3] float [0,1].
 *   - input_is_srgb: 1 = input already sRGB-encoded; 0 = linear RGB (the sRGB
 *     transfer curve is applied first so the encoder sees sRGB values).
 *   - d_out_depth_f32: [H, W] metric depth = (points.z + optim_shift) * metric_scale.
 *   - d_out_normal_f32_opt / d_out_mask_f32_opt: optional [H, W, 3] L2-normalized
 *     normals and [H, W] sigmoid masks (NULL to skip).
 *   - cuda_stream: optional stream (NULL => default stream).
 * Returns FDIT_DEPTH_OK on success. */
FDIT_API int fdit_depth_moge2_infer_rgb_f32(
    FditDepthMoge2* handle, const float* d_rgb_hwc, int w, int h, int input_is_srgb,
    float* d_out_depth_f32, float* d_out_normal_f32_opt, float* d_out_mask_f32_opt,
    void* cuda_stream);

/* Fill a config with physically sane defaults (focus 2 m, 18 px aperture,
 * near/far slope 18/24, 6 blades, gain 1.5 @ thresh 0.8, cats-eye on,
 * sRGB in/out). */
FDIT_API void fdit_depth_bokeh_default_config(FditDepthBokehConfig* cfg);

/* Device workspace bytes required by fdit_depth_bokeh_apply_f32 for a w x h
 * frame (CoC buffer + linear-light source buffer; 16 B/px). */
FDIT_API size_t fdit_depth_bokeh_ws_bytes(int w, int h);

/* Physical linear-light optical depth bokeh. All pointers are DEVICE pointers.
 * Strictly linear-light processing: input_is_srgb decodes sRGB -> linear,
 * output_as_srgb encodes linear -> sRGB. Signed CoC blur with polygonal iris,
 * specular highlight boost, foreground-bleed occlusion guard (background never
 * bleeds over sharp nearer foreground), cat's-eye corner vignette, and an
 * optional focus mask (1.0 sharp in-focus, 0.0 deep bokeh).
 * CUDA-Graph capture-safe: ZERO allocations inside this call when
 * d_ws != NULL && ws_bytes >= fdit_depth_bokeh_ws_bytes(w, h).
 * Returns FDIT_DEPTH_OK on success, FDIT_DEPTH_ERR_WS on insufficient workspace. */
FDIT_API int fdit_depth_bokeh_apply_f32(
    const float* d_in_rgb, const float* d_depth_f32, float* d_out_rgb,
    float* d_out_focus_mask_opt, int w, int h, const FditDepthBokehConfig* cfg,
    void* d_ws, size_t ws_bytes, void* cuda_stream);

#ifdef __cplusplus
}
#endif

#endif /* FDIT_DEPTH_H */
