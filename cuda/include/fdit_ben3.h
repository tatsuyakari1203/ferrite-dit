/*
 * Copyright 2026 Ferrite-DiT Contributors
 * SPDX-License-Identifier: MIT
 *
 * Wave FD-W11a: Pure-CUDA zero-cuDNN PramaLLC/BEN3 (Dec 2026, MIT) foreground
 * matting engine: DINOv3 ViT-B/16 encoder (exact erf GELU, 2D RoPE on patch
 * tokens only, online-softmax tiled attention) + DPT Multi-Hypothesis decoder
 * (all 16 BatchNorm2d folded into preceding convs at load time -> zero runtime
 * BN kernels), classifier-head best-hypothesis selection and multi-hypothesis
 * sigmoid mask heads. 116.11M params, fp32 math throughout.
 *
 * Pure C11 header: ZERO CUDA headers, zero C++ types. Included from
 * ferrite_dit_api.h; also safe to include standalone in any order.
 */
#ifndef FDIT_BEN3_H
#define FDIT_BEN3_H

#include <stdint.h>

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
#define FDIT_BEN3_OK        0
#define FDIT_BEN3_ERR_ARG  -1  /* NULL / out-of-range argument */
#define FDIT_BEN3_ERR_CUDA -2  /* CUDA runtime / cuBLASLt failure */
#define FDIT_BEN3_ERR_LOAD -3  /* safetensors open/parse/shape failure */
#define FDIT_BEN3_ERR_OOM  -4  /* host or device allocation failure */

/* Opaque BEN3 handle: all weights + scratch live inside (single-thread use). */
typedef struct FditBen3 FditBen3;

/* Load the verified BEN3 checkpoint (ben3_base.safetensors, PramaLLC/BEN3,
 * DINOv3 ViT-B/16 + DPT Multi-Hypothesis seg head) into VRAM as one fp32 arena.
 * All BatchNorm running statistics are folded into their preceding conv weights/
 * biases on the host at load time (eps=1e-5). encoder.layer.11 and encoder.norm
 * are NOT loaded/run (DPT taps outputs AFTER encoder.layer.{1,4,7,10}, un-normed).
 * Returns FDIT_BEN3_OK on success; *out is set to the new handle (never NULL on
 * success). */
FDIT_API int fdit_ben3_create(const char* safetensors_path, FditBen3** out);

/* Release ALL device memory owned by the handle (clean destructor, 0 B leak). */
FDIT_API void fdit_ben3_destroy(FditBen3* handle);

/* Run full BEN3 inference on a device RGB image and produce the best-hypothesis
 * alpha matte [0,1] at caller resolution.
 *   - d_rgb_hwc:        device FP32 straight RGB [h, w, 3] in [0,1].
 *   - input_is_srgb:    != 0 => values are already in the sRGB domain and feed the ImageNet
 *                       mean/std normalization directly; 0 => values are linear light and are
 *                       encoded to sRGB first (same sense as the fdit_alpha/fdit_depth ABI).
 *   - d_out_alpha_f32:  device FP32 [h, w] receiving the alpha matte (the engine
 *                       resizes its fixed 1024x1024 prediction to (w,h) with
 *                       bilinear align_corners=False and clamps to [0,1]).
 *   - out_best_hypothesis_opt: optional host int receiving argmax(classifier_head)
 *                       in [0, num_outputs) (may be NULL).
 *   - cuda_stream:      optional CUDA stream (NULL => default stream). */
FDIT_API int fdit_ben3_infer_alpha_f32(FditBen3* handle,
                                       const float* d_rgb_hwc, int w, int h,
                                       int input_is_srgb,
                                       float* d_out_alpha_f32,
                                       int* out_best_hypothesis_opt,
                                       void* cuda_stream);

/* One-shot cutout: runs fdit_ben3_infer_alpha_f32 internally, then optionally the
 * existing Color Guided Filter refine (fdit_alpha_guided_refine_f32) and Germer 2020
 * multi-level foreground estimation (fdit_alpha_estimate_foreground_ml_f16) on the
 * caller's RGB, and finally packs straight-alpha RGBA8 via fdit_alpha_pack_rgba8_from_f16.
 *   - d_out_rgba8:      device uint8 straight RGBA [h, w, 4] (PNG-8 ready).
 *   - refine_guided:    != 0 => run guided-filter edge refine on the matte.
 *   - estimate_fg_ml:   != 0 => run multi-level foreground estimation first.
 *   - input_is_srgb / cuda_stream: same semantics as fdit_ben3_infer_alpha_f32. */
FDIT_API int fdit_ben3_cutout_rgba8_f32(FditBen3* handle,
                                        const float* d_rgb_hwc, int w, int h,
                                        int input_is_srgb,
                                        int refine_guided, int estimate_fg_ml,
                                        uint8_t* d_out_rgba8, void* cuda_stream);

#ifdef __cplusplus
}
#endif

#endif /* FDIT_BEN3_H */
