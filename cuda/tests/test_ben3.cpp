/*
 * Copyright 2026 Ferrite-DiT Contributors
 * SPDX-License-Identifier: MIT
 *
 * Wave FD-W11a test suite: pure-CUDA zero-cuDNN PramaLLC/BEN3 foreground matting
 * (DINOv3 ViT-B/16 + DPT Multi-Hypothesis) against the verified CPU fp32 reference
 * outputs in /home/kari/.cache/ferrite-dit/ben3_ref/.
 *
 * CUDA test hygiene: host vectors are NEVER passed to kernels directly (always
 * cudaMalloc + cudaMemcpyHostToDevice), every cudaMemcpy byte count is multiplied by
 * sizeof(T), device output buffers are poisoned (cudaMemset 0xFF) before inference,
 * cudaMemGetInfo deltas are asserted only after a warm-up cycle, and NaN checks use
 * std::isnan / std::isinf with uint32_t bit comparison of the poison pattern.
 */

#include "fdit_ben3.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

#define chk(cond, msg) \
    do { if (cond) { ++g_pass; } else { ++g_fail; std::printf("  [FAIL] %s\n", msg); } } while (0)

bool file_exists(const char* p) {
    std::ifstream f(p, std::ios::binary);
    return f.good();
}

bool has_gpu() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) return false;
    return n > 0;
}

size_t gpu_used_bytes() {
    size_t free_b = 0, total_b = 0;
    (void)cudaDeviceSynchronize();
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    return total_b - free_b;
}

bool read_bin(const char* path, std::vector<float>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.good()) return false;
    size_t sz = static_cast<size_t>(f.tellg());
    f.seekg(0);
    out.resize(sz / sizeof(float));
    if (sz == 0 || f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(sz)).gcount() != static_cast<int>(sz))
        return false;
    return true;
}

/* NaN/Inf census via std::isnan / std::isinf (never `x != NAN`) plus a uint32_t-bit
 * comparison against the cudaMemset(0xFF) poison pattern. */
struct BadCensus { size_t nan_count = 0; size_t inf_count = 0; size_t poison_bits = 0; };
BadCensus census(const float* data, size_t n) {
    BadCensus c;
    for (size_t i = 0; i < n; ++i) {
        if (std::isnan(data[i])) ++c.nan_count;
        if (std::isinf(data[i])) ++c.inf_count;
        uint32_t bits = 0;
        std::memcpy(&bits, &data[i], sizeof(float));
        if (bits == 0xFFFFFFFFu) ++c.poison_bits;   /* untouched poison pixel */
    }
    return c;
}

double cosine_host(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) { dot += double(a[i]) * b[i]; na += double(a[i]) * a[i]; nb += double(b[i]) * b[i]; }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

double mae_host(const float* a, const float* b, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) s += std::fabs(double(a[i]) - double(b[i]));
    return n ? s / double(n) : 0.0;
}

/* ------------------------------------------------------------------ */
/* Part A: NULL / argument guards                                      */
/* ------------------------------------------------------------------ */

static void test_guards() {
    std::printf("== BEN3 argument guards ==\n");
    FditBen3* h = reinterpret_cast<FditBen3*>(0x1234);   /* non-NULL sentinel: never dereferenced on ERR_ARG */
    float* dummy_a = reinterpret_cast<float*>(h);         /* sentinel device-ish pointers, args rejected first */
    uint8_t* dummy_r = reinterpret_cast<uint8_t*>(h);

    chk(fdit_ben3_create(nullptr, &h) == FDIT_BEN3_ERR_ARG, "create(NULL path) => ERR_ARG");
    chk(fdit_ben3_create("", &h) == FDIT_BEN3_ERR_ARG, "create(empty path) => ERR_ARG");
    chk(fdit_ben3_create("/nonexistent/ben3_missing_weights.safetensors", &h) == FDIT_BEN3_ERR_LOAD,
        "create(missing safetensors) => ERR_LOAD");

    fdit_ben3_destroy(nullptr);   /* must be a safe no-op */
    chk(true, "destroy(NULL) does not crash");

    /* Sentinel handle: every guard must reject BEFORE touching the handle. */
    FditBen3* sent = reinterpret_cast<FditBen3*>(0xDEAD0);
    chk(fdit_ben3_infer_alpha_f32(sent, nullptr, 1024, 1024, 0, dummy_a, nullptr, nullptr) == FDIT_BEN3_ERR_ARG,
        "infer(NULL rgb) => ERR_ARG");
    chk(fdit_ben3_infer_alpha_f32(sent, dummy_a, 0, 1024, 0, dummy_a, nullptr, nullptr) == FDIT_BEN3_ERR_ARG,
        "infer(w=0) => ERR_ARG");
    chk(fdit_ben3_infer_alpha_f32(sent, dummy_a, 1024, -5, 0, dummy_a, nullptr, nullptr) == FDIT_BEN3_ERR_ARG,
        "infer(h<0) => ERR_ARG");
    chk(fdit_ben3_cutout_rgba8_f32(sent, dummy_a, 8, 8, 0, 1, 1, nullptr, nullptr) == FDIT_BEN3_ERR_ARG,
        "cutout(NULL rgba8 out) => ERR_ARG");
    chk(fdit_ben3_cutout_rgba8_f32(sent, nullptr, 8, 8, 0, 1, 1, dummy_r, nullptr) == FDIT_BEN3_ERR_ARG,
        "cutout(NULL rgb in) => ERR_ARG");
}

/* ------------------------------------------------------------------ */
/* Part B: live accuracy vs the recorded CPU fp32 reference + cutout   */
/*          + 0 B VRAM leak across repeated create/infer/destroy       */
/* ------------------------------------------------------------------ */

static bool run_live_infer(FditBen3* h, const float* d_rgb, float* d_alpha) {
    int best = -1;
    /* input_is_srgb=1: the recorded reference bin is sRGB-domain [0,1] model input; BEN3 feeds it
     * directly to the ImageNet mean/std normalization and the CPU fp32 reference reproduces
     * gt_alpha exactly with that same direct normalization. */
    return fdit_ben3_infer_alpha_f32(h, d_rgb, 1024, 1024, /*input_is_srgb=*/1,
                                     d_alpha, &best, nullptr) == FDIT_BEN3_OK && best >= 0;
}

static void test_ben3_live(const char* ckpt_path, const char* input_path, const char* gt_path) {
    std::printf("== BEN3 live inference vs CPU fp32 reference ==\n");
    if (!has_gpu()) { std::printf("  [SKIP] no CUDA device\n"); return; }
    if (!file_exists(ckpt_path)) { std::printf("  [SKIP] %s not found\n", ckpt_path); return; }
    if (!file_exists(input_path) || !file_exists(gt_path)) { std::printf("  [SKIP] reference bins missing\n"); return; }

    std::vector<float> h_in, h_gt;
    if (!read_bin(input_path, h_in) || !read_bin(gt_path, h_gt)) { std::printf("  [SKIP] GT binaries unreadable\n"); return; }
    chk(h_in.size() == static_cast<size_t>(1024) * 1024 * 3 && h_gt.size() == static_cast<size_t>(1024) * 1024,
        "reference binaries have expected element counts (HWC RGB / HW alpha)");

    FditBen3* handle = nullptr;
    int rc = fdit_ben3_create(ckpt_path, &handle);
    chk(rc == FDIT_BEN3_OK && handle != nullptr, "fdit_ben3_create loads ben3_base.safetensors");
    if (rc != FDIT_BEN3_OK || !handle) return;

    float* d_rgb = nullptr;
    float* d_alpha = nullptr;
    uint8_t* d_rgba8 = nullptr;
    chk(cudaMalloc(reinterpret_cast<void**>(&d_rgb), h_in.size() * sizeof(float)) == cudaSuccess, "cudaMalloc d_rgb");
    chk(cudaMalloc(reinterpret_cast<void**>(&d_alpha), h_gt.size() * sizeof(float)) == cudaSuccess, "cudaMalloc d_alpha");
    chk(cudaMalloc(reinterpret_cast<void**>(&d_rgba8), static_cast<size_t>(1024) * 1024 * 4) == cudaSuccess, "cudaMalloc d_rgba8");
    if (!d_rgb || !d_alpha || !d_rgba8) { fdit_ben3_destroy(handle); return; }

    /* Poison device output buffers before inference (hygiene rule #3). */
    (void)cudaMemset(d_alpha, 0xFF, h_gt.size() * sizeof(float));
    (void)cudaMemset(d_rgba8, 0xFF, static_cast<size_t>(1024) * 1024 * 4);
    /* H2D with byte count multiplied by sizeof(T) (hygiene rules #1/#2). */
    chk(cudaMemcpy(d_rgb, h_in.data(), h_in.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
        "H2D input rgb (byte count * sizeof(float))");

    auto t0 = std::chrono::steady_clock::now();
    int best = -1;
    rc = fdit_ben3_infer_alpha_f32(handle, d_rgb, 1024, 1024, /*input_is_srgb=*/1, d_alpha, &best, nullptr);
    chk(cudaDeviceSynchronize() == cudaSuccess, "infer stream sync");
    auto t1 = std::chrono::steady_clock::now();
    double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("  infer wall: %.1f ms\n", wall_ms);
    chk(rc == FDIT_BEN3_OK, "fdit_ben3_infer_alpha_f32 returns OK");
    chk(best == 0, "best_hypothesis == argmax(classifier_head) == 0 (recorded reference selection)");

    std::vector<float> h_alpha(h_gt.size());
    chk(cudaMemcpy(h_alpha.data(), d_alpha, h_alpha.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H alpha");

    BadCensus cb = census(h_alpha.data(), h_alpha.size());
    chk(cb.nan_count == 0 && cb.inf_count == 0, "alpha finite (std::isnan/std::isinf census)");
    chk(cb.poison_bits == 0, "no untouched poison pixels in alpha (uint32_t bit compare)");

    double cos = cosine_host(h_alpha.data(), h_gt.data(), h_gt.size());
    double mae = mae_host(h_alpha.data(), h_gt.data(), h_gt.size());
    std::printf("  alpha cosine=%.6f (need >0.998), mae=%.6f (need <3e-3)\n", cos, mae);
    chk(cos > 0.998, "alpha_cosine > 0.998 vs gt_alpha_1024.bin");
    chk(mae < 3e-3, "alpha_mae < 3e-3 vs gt_alpha_1024.bin");

    /* ---- cutout endpoint: refine_guided=1 + estimate_fg_ml=1 -> valid RGBA8 ---- */
    rc = fdit_ben3_cutout_rgba8_f32(handle, d_rgb, 1024, 1024, /*input_is_srgb=*/1,
                                    /*refine_guided=*/1, /*estimate_fg_ml=*/1, d_rgba8, nullptr);
    chk(cudaDeviceSynchronize() == cudaSuccess, "cutout stream sync");
    chk(rc == FDIT_BEN3_OK, "fdit_ben3_cutout_rgba8_f32(refine=1, ml=1) returns OK");

    std::vector<uint8_t> h_rgba(static_cast<size_t>(1024) * 1024 * 4);
    chk(cudaMemcpy(h_rgba.data(), d_rgba8, h_rgba.size(), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H rgba8");

    size_t npx = static_cast<size_t>(1024) * 1024;
    size_t poison_px = 0;
    uint8_t amin = 255, amax = 0;
    for (size_t i = 0; i < npx; ++i) {
        const uint8_t* p = &h_rgba[i * 4];
        if (p[0] == 0xFF && p[1] == 0xFF && p[2] == 0xFF && p[3] == 0xFF) ++poison_px;
        amin = amin < p[3] ? amin : p[3];
        amax = amax > p[3] ? amax : p[3];
    }
    chk(poison_px * 10 < npx, "cutout RGBA8 fully written (<10% untouched poison pixels)");
    chk(amin < 64 && amax > 192, "cutout alpha channel spans background/foreground range");

    std::vector<float> h_ac(npx);
    for (size_t i = 0; i < npx; ++i) h_ac[i] = static_cast<float>(h_rgba[i * 4 + 3]) / 255.0f;
    double cos_a = cosine_host(h_ac.data(), h_gt.data(), npx);
    std::printf("  cutout alpha-vs-gt cosine=%.6f\n", cos_a);
    chk(cos_a > 0.9, "cutout alpha channel correlates with reference matte (>0.9)");

    /* ---- VRAM leak test: warm up once, then assert delta == 0 across 3 cycles ---- */
    fdit_ben3_destroy(handle);
    handle = nullptr;

    /* Warm-up cycle before measuring (hygiene rule #4). */
    FditBen3* warm = nullptr;
    rc = fdit_ben3_create(ckpt_path, &warm);          /* warm-up cycle */
    chk(rc == FDIT_BEN3_OK && warm != nullptr, "warm-up create OK");
    if (warm) {
        run_live_infer(warm, d_rgb, d_alpha);
        fdit_ben3_destroy(warm);
        warm = nullptr;
    }

    size_t used0 = gpu_used_bytes();
    bool cycles_ok = true;
    for (int c = 0; c < 3; ++c) {
        FditBen3* hh = nullptr;
        if (fdit_ben3_create(ckpt_path, &hh) != FDIT_BEN3_OK || !hh) { cycles_ok = false; break; }
        if (!run_live_infer(hh, d_rgb, d_alpha)) { cycles_ok = false; }
        fdit_ben3_destroy(hh);
        hh = nullptr;
    }
    chk(cycles_ok, "3 create/infer/destroy cycles succeed");
    size_t used1 = gpu_used_bytes();
    std::printf("  VRAM before=%zu after=%zu delta=%lld\n", used0, used1,
                static_cast<long long>(static_cast<ptrdiff_t>(used1) - static_cast<ptrdiff_t>(used0)));
    chk(used1 == used0, "0 B VRAM leak across 3 repeated cycles (cudaMemGetInfo delta == 0)");

    if (d_rgb) (void)cudaFree(d_rgb);
    if (d_alpha) (void)cudaFree(d_alpha);
    if (d_rgba8) (void)cudaFree(d_rgba8);
}

int main() {
    std::printf("== fdit-w11a BEN3 matting test suite ==\n");
    test_guards();
    if (!has_gpu()) {
        std::printf("[SKIP] no CUDA device; GPU-dependent suites skipped.\n");
        std::printf("RESULT: %d pass / %d fail\n", g_pass, g_fail);
        return g_fail ? 1 : 0;
    }
    test_ben3_live("/home/kari/ComfyUI/models/matting/ben3_base.safetensors",
                   "/home/kari/.cache/ferrite-dit/ben3_ref/input_rgb_1024.bin",
                   "/home/kari/.cache/ferrite-dit/ben3_ref/gt_alpha_1024.bin");
    std::printf("RESULT: %d pass / %d fail\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
