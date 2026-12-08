/*
 * Copyright 2026 Ferrite-DiT Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Wave FD-W8: Native zero-cuDNN CUDA BlazeFaceFullRange face+landmark detector
 * & Optical V4.2 Face-ROI emitter. Loads detector_full.* (182 F32 OIHW tensors,
 * ~1.94 MiB) from a mediapipe_face_fp32.safetensors checkpoint and emits exact
 * FditFaceRoi structs compatible with fdit_darkroom_optical_v4_f32.
 *
 * Clean C ABI (FDIT_API), portable across MSVC (/W4) and GCC/Clang (-Wall -Wextra).
 * Single-handle thread model: one FditFaceRoiDetector may be used by one thread at
 * a time (all scratch buffers are pre-allocated inside the handle; ZERO per-call
 * cudaMalloc/cudaFree in steady state). Targets Ampere (sm_86), Ada (sm_89), and
 * Blackwell (sm_120).
 */
#ifndef FDIT_FACE_ROI_H
#define FDIT_FACE_ROI_H

#include "fdit_optical_v4.h" /* FditFaceRoi + FDIT_API + cuda_runtime.h */

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Status codes (0 = OK, negative = error) ---- */
#define FDIT_FACE_ROI_OK       0
#define FDIT_FACE_ROI_ERR_ARG  -1  /* NULL / out-of-range argument */
#define FDIT_FACE_ROI_ERR_CUDA -2  /* CUDA runtime failure */
#define FDIT_FACE_ROI_ERR_LOAD -3  /* safetensors open/parse/shape failure */
#define FDIT_FACE_ROI_ERR_OOM  -4  /* host or device allocation failure */
#define FDIT_FACE_ROI_ERR_INTERNAL -5  /* unexpected C++ exception across ABI boundary */

/* One detected face in full-image pixel coordinates. kp[] holds 6 (x,y) pairs:
 * left_eye, right_eye, nose, mouth, left_ear, right_ear. */
typedef struct FditFaceDetection {
    float x0, y0, x1, y1, score;
    float kp[12];
} FditFaceDetection;

/* Opaque detector handle (weights + pre-allocated scratch live inside). */
typedef struct FditFaceRoiDetector FditFaceRoiDetector;

/* Load detector_full.* from safetensors_path into VRAM. Returns FDIT_FACE_ROI_OK
 * on success; *out_det is set to the new handle (never NULL on success). */
FDIT_API int32_t fdit_face_roi_create(const char* safetensors_path,
                                      FditFaceRoiDetector** out_det);

/* Release all device/host resources owned by det (NULL-safe). */
FDIT_API void fdit_face_roi_destroy(FditFaceRoiDetector* det);

/* Run BlazeFaceFullRange detection on device RGB HWC [H, W, 3] float [0,1].
 * input_is_srgb: 1 = input already sRGB; 0 = linear RGB (sRGB transfer applied so
 * the detector sees sRGB). Detections are written to out_dets (score-descending,
 * NMS-suppressed at IoU > 0.5) and *out_count is set to the number written
 * (<= max_dets). Returns FDIT_FACE_ROI_OK on success. */
FDIT_API int32_t fdit_face_roi_detect_rgb_f32(
    FditFaceRoiDetector* det, const float* d_rgb_hwc, int32_t width, int32_t height,
    int32_t input_is_srgb, float score_thresh, FditFaceDetection* out_dets,
    int32_t max_dets, int32_t* out_count, cudaStream_t stream);

/* Convert detections to exact FditFaceRoi structs for fdit_darkroom_optical_v4_f32
 * (weight = clamped score, is_box = 0 soft ellipse). Invalid/non-finite entries are
 * skipped. Returns the number of ROIs emitted (negative on argument error). */
FDIT_API int32_t fdit_face_roi_to_optical_rois(const FditFaceDetection* dets,
                                               int32_t count, FditFaceRoi* out_rois,
                                               int32_t max_rois);

/* Auxiliary pure-host helpers (used by tests & downstream tools).
 * fdit_face_roi_dcr_d2s_index returns the DCR DepthToSpace source channel
 * in_ch = (dy*2 + dx)*c_out + c for output sub-position (dy,dx) & channel c.
 * fdit_face_roi_nms_f32 runs score-sorted NMS with weighted merge (boxes
 * overlapping above thresh join the kept cluster: max score, score-weighted
 * average box/kp) and
 * returns the number of boxes written to out_dets (negative on argument error). */
FDIT_API int32_t fdit_face_roi_dcr_d2s_index(int32_t dy, int32_t dx, int32_t c_out, int32_t c);
FDIT_API int32_t fdit_face_roi_nms_f32(const FditFaceDetection* dets, int32_t count,
                                       float iou_thresh, FditFaceDetection* out_dets,
                                       int32_t max_out);

/* Render an oriented soft super-ellipse cheek/forehead skin mask into device mask
 * [H, W]. Roll angle comes from the eye line atan2(kp1.y-kp0.y, kp1.x-kp0.x);
 * rx = 0.62*w, ry = 0.78*h with smoothstep feather 0.25. When protect_eyes_lips
 * is non-zero, inverse eye/mouth cutouts (kp0, kp1, kp3) keep eyes/lashes/lips 100%
 * sharp (mask == 0 there). count must be <= 512. Returns FDIT_FACE_ROI_OK. */
FDIT_API int32_t fdit_face_roi_render_mask_f32(
    const FditFaceDetection* dets, int32_t count, int32_t width, int32_t height,
    int32_t protect_eyes_lips, float* d_mask_hw, cudaStream_t stream);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* FDIT_FACE_ROI_H */
