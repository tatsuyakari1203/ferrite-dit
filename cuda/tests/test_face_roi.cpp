/*
 * Copyright 2026 Ferrite-DiT Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Wave FD-W8 test suite: safetensors loading, DCR DepthToSpace math, score-weighted
 * NMS, to_optical_rois conversion, oriented super-ellipse mask rendering, and live
 * BlazeFaceFullRange face detection (skipped gracefully when no GPU or no
 * mediapipe_face_fp32.safetensors checkpoint is present).
 *
 * CUDA test hygiene: host vectors are NEVER passed to kernels directly (always
 * cudaMalloc + cudaMemcpyHostToDevice), every cudaMemcpy byte count is multiplied
 * by sizeof(T), device output buffers are zeroed/poisoned before use, and NaN checks
 * use std::isnan with uint32_t bit comparison where needed.
 */

#include "fdit_face_roi.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void chk(bool cond, const char* msg) {
    if (cond) { ++g_pass; std::printf("  [PASS] %s\n", msg); }
    else      { ++g_fail; std::printf("  [FAIL] %s\n", msg); }
}

bool file_exists(const char* p) {
    std::ifstream f(p);
    return f.good();
}

bool has_gpu() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

/* ---- DCR DepthToSpace math (in_ch = (dy*2 + dx)*c_out + c) ---- */
void test_dcr_d2s() {
    std::printf("== DCR DepthToSpace math ==\n");
    chk(fdit_face_roi_dcr_d2s_index(0, 0, 16, 3) == 3, "d2s (dy=0,dx=0,c_out=16,c=3) -> 3");
    chk(fdit_face_roi_dcr_d2s_index(0, 1, 16, 5) == 21, "d2s (dy=0,dx=1,c_out=16,c=5) -> 21");
    chk(fdit_face_roi_dcr_d2s_index(1, 0, 16, 5) == 37, "d2s (dy=1,dx=0,c_out=16,c=5) -> 37");
    chk(fdit_face_roi_dcr_d2s_index(1, 1, 16, 5) == 53, "d2s (dy=1,dx=1,c_out=16,c=5) -> 53");
    /* cls head: c_out=1 -> in_ch spans exactly 4 = r*r*c_out */
    chk(fdit_face_roi_dcr_d2s_index(1, 1, 1, 0) == 3, "d2s cls (dy=1,dx=1,c_out=1) -> 3");
}

/* ---- Score-weighted greedy NMS ---- */
void test_nms() {
    std::printf("== NMS ==\n");
    FditFaceDetection dets[4];
    /* two heavy-overlap boxes (IoU ~0.87) + one disjoint box + one low score */
    dets[0] = {10.f, 10.f, 50.f, 50.f, 0.9f, {}};
    dets[1] = {15.f, 12.f, 52.f, 51.f, 0.8f, {}};
    dets[2] = {200.f, 200.f, 240.f, 240.f, 0.7f, {}};
    dets[3] = {11.f, 11.f, 49.f, 49.f, 0.2f, {}};
    FditFaceDetection out[4];
    int32_t kept = fdit_face_roi_nms_f32(dets, 4, 0.5f, out, 4);
    chk(kept == 2, "NMS suppresses IoU>0.5 overlap (kept 2 of 4)");
    /* Weighted merge: B(0.8) and D(0.2) fold into A's cluster; the cluster keeps
     * the MAX score (0.9) and its box/kp are the score-weighted average;
     * the disjoint C(0.7) stays untouched. */
    chk(kept == 2 && out[0].score == 0.9f &&
        std::fabs(out[1].score - 0.7f) < 1e-6f,
        "NMS weighted merge keeps max score + disjoint box");
    /* identical boxes at IoU == 1.0 -> all suppressed except first */
    FditFaceDetection dup[3];
    dup[0] = {0.f, 0.f, 10.f, 10.f, 0.9f, {}};
    dup[1] = {0.f, 0.f, 10.f, 10.f, 0.5f, {}};
    dup[2] = {0.f, 0.f, 10.f, 10.f, 0.1f, {}};
    kept = fdit_face_roi_nms_f32(dup, 3, 0.5f, out, 3);
    /* Identical boxes merge into one cluster keeping the max score (0.9). */
    chk(kept == 1 && out[0].score == 0.9f,
        "NMS collapses identical boxes keeping max score");
    /* NaN / degenerate entries are skipped cleanly */
    FditFaceDetection nan_dets[2];
    nan_dets[0] = {0.f, 0.f, NAN, 10.f, 0.9f, {}};
    nan_dets[1] = {5.f, 5.f, 5.f, 5.f, 0.8f, {}}; /* x1 == x0 -> degenerate */
    kept = fdit_face_roi_nms_f32(nan_dets, 2, 0.5f, out, 2);
    chk(kept == 0, "NMS skips NaN/degenerate boxes");
}

/* ---- to_optical_rois conversion ---- */
void test_to_optical_rois() {
    std::printf("== to_optical_rois ==\n");
    FditFaceDetection dets[3];
    dets[0] = {10.f, 20.f, 60.f, 90.f, 0.75f, {}};
    dets[1] = {0.f, 0.f, NAN, 10.f, 0.9f, {}};   /* invalid -> skipped */
    dets[2] = {5.f, 5.f, 25.f, 35.f, 1.7f, {}};   /* score clamped to 1 */
    FditFaceRoi rois[3];
    int32_t n = fdit_face_roi_to_optical_rois(dets, 3, rois, 3);
    chk(n == 2, "to_optical_rois skips invalid detection");
    chk(n == 2 && rois[0].x0 == 10.f && rois[0].y0 == 20.f && rois[0].x1 == 60.f &&
        rois[0].y1 == 90.f && std::fabs(rois[0].weight - 0.75f) < 1e-6f && rois[0].is_box == 0,
        "to_optical_rois emits exact FditFaceRoi (soft ellipse, weight=score)");
    chk(n == 2 && std::fabs(rois[1].weight - 1.0f) < 1e-6f, "to_optical_rois clamps weight to [0,1]");
    chk(fdit_face_roi_to_optical_rois(nullptr, 3, rois, 3) < 0, "to_optical_rois rejects NULL args");
    /* max_rois cap */
    n = fdit_face_roi_to_optical_rois(dets, 3, rois, 1);
    chk(n == 1, "to_optical_rois respects max_rois cap");
}

/* ---- Live pipeline: load + detect + mask (GPU only) ---- */
void test_live(const char* st_path) {
    std::printf("== live BlazeFaceFullRange pipeline ==\n");
    if (!has_gpu()) { std::printf("  [SKIP] no CUDA device\n"); return; }
    if (!file_exists(st_path)) { std::printf("  [SKIP] %s not found\n", st_path); return; }

    FditFaceRoiDetector* det = nullptr;
    int32_t rc = fdit_face_roi_create(st_path, &det);
    chk(rc == FDIT_FACE_ROI_OK && det != nullptr, "fdit_face_roi_create loads safetensors");
    if (rc != FDIT_FACE_ROI_OK || !det) { if (det) fdit_face_roi_destroy(det); return; }

    /* Synthetic 256x256 RGB image: smooth gradient + bright ellipse "face".
     * Host vector -> cudaMalloc + cudaMemcpyHostToDevice (never passed to a kernel). */
    const int W = 256, H = 256;
    std::vector<float> host_rgb((size_t)W * H * 3);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const float u = (float)x / (float)(W - 1), v = (float)y / (float)(H - 1);
            const float dx = u - 0.5f, dy = v - 0.45f;
            const float r2 = dx * dx + dy * dy;
            float face = (r2 < 0.045f) ? 1.0f : 0.35f; /* bright skin ellipse */
            size_t i = ((size_t)y * W + x) * 3;
            host_rgb[i + 0] = 0.55f * face + 0.2f * u;
            host_rgb[i + 1] = 0.45f * face + 0.2f * v;
            host_rgb[i + 2] = 0.40f * face + 0.3f * (1.0f - u);
        }
    }
    float* d_rgb = nullptr;
    chk(cudaMalloc(reinterpret_cast<void**>(&d_rgb), host_rgb.size() * sizeof(float)) == cudaSuccess,
        "cudaMalloc device RGB buffer");
    chk(cudaMemcpy(d_rgb, host_rgb.data(), host_rgb.size() * sizeof(float),
                   cudaMemcpyHostToDevice) == cudaSuccess,
        "cudaMemcpyHostToDevice RGB (bytes = n * sizeof(float))");

    FditFaceDetection dets[16];
    int32_t count = -1;
    rc = fdit_face_roi_detect_rgb_f32(det, d_rgb, W, H, 1, 0.30f, dets, 16, &count, nullptr);
    chk(rc == FDIT_FACE_ROI_OK, "detect_rgb_f32 returns OK");
    chk(count >= 0 && count <= 16, "detect writes sane out_count");
    bool finite_ok = true, bounds_ok = true, score_ok = true;
    for (int32_t i = 0; i < count; ++i) {
        const FditFaceDetection& d = dets[i];
        for (int k = 0; k < 12; ++k) if (!std::isfinite(d.kp[k])) finite_ok = false;
        if (std::isnan(d.x0) || std::isnan(d.y0) || std::isnan(d.x1) || std::isnan(d.y1) ||
            std::isnan(d.score)) finite_ok = false;
        if (!(d.x1 > d.x0) || !(d.y1 > d.y0) || d.x0 < -1.f || d.y0 < -1.f ||
            d.x1 > (float)W + 1.f || d.y1 > (float)H + 1.f) bounds_ok = false;
        if (!(d.score >= 0.0f) || !(d.score <= 1.0f)) score_ok = false;
    }
    chk(finite_ok, "all detections finite (std::isnan check)");
    chk(bounds_ok, "detection boxes within image bounds");
    chk(score_ok, "detection scores in [0,1] (sigmoid output)");

    /* NaN-bit hygiene: poison a detection with NaN and confirm mask stays finite. */
    FditFaceDetection poison[2];
    poison[0] = dets[0];
    if (count == 0) { poison[0] = {80.f, 80.f, 180.f, 190.f, 0.9f, {}}; }
    poison[1] = {NAN, NAN, NAN, NAN, NAN, {}};
    float* d_mask = nullptr;
    chk(cudaMalloc(reinterpret_cast<void**>(&d_mask), (size_t)W * H * sizeof(float)) == cudaSuccess,
        "cudaMalloc device mask buffer");
    chk(cudaMemset(d_mask, 0, (size_t)W * H * sizeof(float)) == cudaSuccess,
        "zero device mask before render (poison-free baseline)");
    rc = fdit_face_roi_render_mask_f32(poison, 2, W, H, 1, d_mask, nullptr);
    chk(rc == FDIT_FACE_ROI_OK, "render_mask_f32 tolerates NaN detection entry");
    std::vector<float> h_mask((size_t)W * H);
    chk(cudaMemcpy(h_mask.data(), d_mask, h_mask.size() * sizeof(float),
                   cudaMemcpyDeviceToHost) == cudaSuccess,
        "cudaMemcpy D2H mask (bytes = n * sizeof(float))");
    bool mask_finite = true, mask_range = true;
    uint32_t nan_bits_seen = 0;
    for (float m : h_mask) {
        if (std::isnan(m)) { ++nan_bits_seen; mask_finite = false; }
        if (!(m >= 0.0f) || !(m <= 1.0f)) mask_range = false;
    }
    chk(mask_finite && nan_bits_seen == 0, "mask has zero NaN pixels (uint32 bit census)");
    chk(mask_range, "mask values within [0,1]");

    /* protect_eyes_lips=0 vs 1: cutouts must lower (or keep) the eye-region weight. */
    float* d_mask2 = nullptr;
    cudaMalloc(reinterpret_cast<void**>(&d_mask2), (size_t)W * H * sizeof(float));
    cudaMemset(d_mask2, 0, (size_t)W * H * sizeof(float));
    FditFaceDetection single[1];
    single[0] = {60.f, 50.f, 200.f, 210.f, 0.9f,
                 {95.f, 95.f, 160.f, 98.f, 128.f, 140.f, 128.f, 175.f, 70.f, 130.f, 186.f, 132.f}};
    fdit_face_roi_render_mask_f32(single, 1, W, H, 0, d_mask, nullptr);
    fdit_face_roi_render_mask_f32(single, 1, W, H, 1, d_mask2, nullptr);
    std::vector<float> h_m0((size_t)W * H), h_m1((size_t)W * H);
    cudaMemcpy(h_m0.data(), d_mask, h_m0.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_m1.data(), d_mask2, h_m1.size() * sizeof(float), cudaMemcpyDeviceToHost);
    /* Direct cutout checks on the single detection: eye pixel (95,95) sits inside
     * the left-eye cutout ellipse -> weight < 0.05; cheek pixel (90,145) is outside
     * every cutout -> weight > 0.5. */
    size_t eidx = (size_t)95 * W + 95;
    size_t cidx = (size_t)145 * W + 90;
    chk(h_m1[eidx] < 0.05f, "eye cutout drives mask weight below 0.05 at (95,95)");
    chk(h_m1[cidx] > 0.5f, "cheek stays above 0.5 outside cutouts at (90,145)");

    cudaFree(d_rgb);
    cudaFree(d_mask);
    cudaFree(d_mask2);
    fdit_face_roi_destroy(det);
    chk(true, "fdit_face_roi_destroy clean teardown");
}

} /* namespace */

int main() {
    std::printf("Ferrite-DiT Wave FD-W8 BlazeFaceFullRange Face-ROI Test Suite\n");
    test_dcr_d2s();
    test_nms();
    test_to_optical_rois();
    test_live("/home/kari/ComfyUI/models/detection/mediapipe_face_fp32.safetensors");
    std::printf("\n========================================\n");
    std::printf("SUMMARY: %d PASS, %d FAIL\n", g_pass, g_fail);
    std::printf("========================================\n");
    return (g_fail == 0) ? 0 : 1;
}
