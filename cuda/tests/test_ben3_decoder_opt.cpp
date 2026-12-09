/*
 * Copyright 2026 Ferrite-DiT Contributors
 * SPDX-License-Identifier: MIT
 *
 * Wave FD-W26n test suite: BEN3 decoder structural optimizations -- coalesced t-innermost
 * k_col_build_coal (TRANSA=N), zero-im2col direct Conv1x1, single-3x3-gather + pixel-shuffle
 * ConvT4x4 s2 p1 for seg_head.mask_head.upsample_2x.0, and ReLU fused into the mask-head
 * Conv3x3s -- verified live against the recorded CPU fp32 reference with an honest interleaved
 * ABBA benchmark on the SAME binary via the FDIT_BEN3_DECODER_LEGACY runtime A/B toggle.
 *
 * CUDA test hygiene: host vectors are NEVER passed to kernels directly (always cudaMalloc +
 * cudaMemcpyHostToDevice), every cudaMemcpy byte count is multiplied by sizeof(T), device output
 * buffers are poisoned (cudaMemset 0xFF / dual 0x5A+0xA5 cutout passes) before inference,
 * cudaMemGetInfo deltas are asserted only after a warm-up cycle, and NaN checks use std::isnan /
 * std::isinf with uint32_t bit comparison of the poison pattern.
 */

#include "fdit_ben3.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

void set_env(const char* k, const char* v) {
#ifdef _WIN32
    if (_putenv_s(k, v) != 0) std::printf("  [WARN] setenv(%s) failed\n", k);
#else
    if (setenv(k, v, 1) != 0) std::printf("  [WARN] setenv(%s) failed\n", k);
#endif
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

/* NaN/Inf census via std::isnan / std::isinf (never `x != NAN`) plus a uint32_t-bit comparison
 * against the cudaMemset(0xFF) poison pattern. */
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

double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    if (n == 0) return 0.0;
    if (n % 2 == 1) return v[n / 2];
    return 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

double mean_of(const std::vector<double>& v) {
    double s = 0.0;
    for (double x : v) s += x;
    return v.empty() ? 0.0 : s / double(v.size());
}

/* One timed inference on the given stream (caller synchronizes). */
static double time_infer(FditBen3* h, const float* d_rgb, float* d_alpha, cudaStream_t st) {
    int best = -1;
    auto t0 = std::chrono::steady_clock::now();
    int rc = fdit_ben3_infer_alpha_f32(h, d_rgb, 1024, 1024, /*input_is_srgb=*/1, d_alpha, &best, st);
    cudaStreamSynchronize(st);
    auto t1 = std::chrono::steady_clock::now();
    if (rc != FDIT_BEN3_OK) std::printf("  [WARN] timed infer rc=%d\n", rc);
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

int main() {
    std::printf("== fdit-w26n BEN3 decoder-opt ABBA test suite ==\n");
    const char* ckpt_path  = "/home/kari/ComfyUI/models/matting/ben3_base.safetensors";
    const char* input_path = "/home/kari/.cache/ferrite-dit/ben3_ref/input_rgb_1024.bin";
    const char* gt_path    = "/home/kari/.cache/ferrite-dit/ben3_ref/gt_alpha_1024.bin";

    if (!has_gpu()) { std::printf("[SKIP] no CUDA device\n"); std::printf("RESULT: %d pass / %d fail\n", g_pass, g_fail); return g_fail ? 1 : 0; }
    if (!file_exists(ckpt_path))  { std::printf("[SKIP] %s not found\n", ckpt_path); std::printf("RESULT: %d pass / %d fail\n", g_pass, g_fail); return 0; }
    if (!file_exists(input_path) || !file_exists(gt_path)) { std::printf("[SKIP] reference bins missing\n"); std::printf("RESULT: %d pass / %d fail\n", g_pass, g_fail); return 0; }

    std::vector<float> h_in, h_gt;
    if (!read_bin(input_path, h_in) || !read_bin(gt_path, h_gt)) { std::printf("[SKIP] GT binaries unreadable\n"); std::printf("RESULT: %d pass / %d fail\n", g_pass, g_fail); return 0; }
    chk(h_in.size() == static_cast<size_t>(1024) * 1024 * 3 && h_gt.size() == static_cast<size_t>(1024) * 1024,
        "reference binaries have expected element counts (HWC RGB / HW alpha)");

    /* Device input + per-handle poisoned alpha outputs (hygiene rules #1/#3). */
    float* d_rgb = nullptr; float* d_alphaA = nullptr; float* d_alphaB = nullptr; uint8_t* d_rgba8 = nullptr;
    chk(cudaMalloc(reinterpret_cast<void**>(&d_rgb), h_in.size() * sizeof(float)) == cudaSuccess, "cudaMalloc d_rgb");
    chk(cudaMalloc(reinterpret_cast<void**>(&d_alphaA), h_gt.size() * sizeof(float)) == cudaSuccess, "cudaMalloc d_alphaA");
    chk(cudaMalloc(reinterpret_cast<void**>(&d_alphaB), h_gt.size() * sizeof(float)) == cudaSuccess, "cudaMalloc d_alphaB");
    chk(cudaMalloc(reinterpret_cast<void**>(&d_rgba8), static_cast<size_t>(1024) * 1024 * 4) == cudaSuccess, "cudaMalloc d_rgba8");
    if (!d_rgb || !d_alphaA || !d_alphaB || !d_rgba8) {
        if (d_rgb) (void)cudaFree(d_rgb);
        if (d_alphaA) (void)cudaFree(d_alphaA);
        if (d_alphaB) (void)cudaFree(d_alphaB);
        if (d_rgba8) (void)cudaFree(d_rgba8);
        std::printf("RESULT: %d pass / %d fail\n", g_pass, g_fail);
        return g_fail ? 1 : 0;
    }
    (void)cudaMemset(d_alphaA, 0xFF, h_gt.size() * sizeof(float));   /* poison before capture/replay */
    (void)cudaMemset(d_alphaB, 0xFF, h_gt.size() * sizeof(float));
    chk(cudaMemcpy(d_rgb, h_in.data(), h_in.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
        "H2D input rgb (byte count * sizeof(float))");

    /* ---- Handle A: exact post-W26k legacy baseline. Handle B: new FD-W26n fast decoder. ---- */
    FditBen3* hA = nullptr; FditBen3* hB = nullptr;
    set_env("FDIT_BEN3_DECODER_LEGACY", "1");
    int rcA = fdit_ben3_create(ckpt_path, &hA);
    chk(rcA == FDIT_BEN3_OK && hA != nullptr, "create handle A (FDIT_BEN3_DECODER_LEGACY=1 legacy path)");
    set_env("FDIT_BEN3_DECODER_LEGACY", "0");
    int rcB = fdit_ben3_create(ckpt_path, &hB);
    chk(rcB == FDIT_BEN3_OK && hB != nullptr, "create handle B (FDIT_BEN3_DECODER_LEGACY=0 fast path)");
    if (rcA != FDIT_BEN3_OK || rcB != FDIT_BEN3_OK || !hA || !hB) {
        if (hA) fdit_ben3_destroy(hA);
        if (hB) fdit_ben3_destroy(hB);
        (void)cudaFree(d_rgb); (void)cudaFree(d_alphaA); (void)cudaFree(d_alphaB); (void)cudaFree(d_rgba8);
        std::printf("RESULT: %d pass / %d fail\n", g_pass, g_fail);
        return g_fail ? 1 : 0;
    }

    int bestA = -1, bestB = -1;
    rcA = fdit_ben3_infer_alpha_f32(hA, d_rgb, 1024, 1024, 1, d_alphaA, &bestA, nullptr);
    rcB = fdit_ben3_infer_alpha_f32(hB, d_rgb, 1024, 1024, 1, d_alphaB, &bestB, nullptr);
    chk(cudaDeviceSynchronize() == cudaSuccess, "infer stream sync");
    chk(rcA == FDIT_BEN3_OK && rcB == FDIT_BEN3_OK, "both handles infer OK");
    chk(bestA == 0 && bestB == 0, "best_hypothesis == 0 on BOTH legacy and fast handles");

    std::vector<float> aA(h_gt.size()), aB(h_gt.size());
    chk(cudaMemcpy(aA.data(), d_alphaA, aA.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H alpha A (* sizeof(float))");
    chk(cudaMemcpy(aB.data(), d_alphaB, aB.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H alpha B (* sizeof(float))");

    BadCensus cA = census(aA.data(), aA.size());
    BadCensus cB = census(aB.data(), aB.size());
    chk(cA.nan_count == 0 && cA.inf_count == 0 && cA.poison_bits == 0, "legacy alpha: 0 NaN / 0 Inf / 0 poison bits");
    chk(cB.nan_count == 0 && cB.inf_count == 0 && cB.poison_bits == 0, "fast alpha: 0 NaN / 0 Inf / 0 poison bits");

    double cosA = cosine_host(aA.data(), h_gt.data(), h_gt.size());
    double maeA = mae_host(aA.data(), h_gt.data(), h_gt.size());
    double cosB = cosine_host(aB.data(), h_gt.data(), h_gt.size());
    double maeB = mae_host(aB.data(), h_gt.data(), h_gt.size());
    std::printf("  legacy vs GT: cosine=%.6f mae=%.6f | fast vs GT: cosine=%.6f mae=%.6f\n", cosA, maeA, cosB, maeB);
    chk(cosA > 0.998 && maeA < 3e-3, "legacy alpha_cosine > 0.998 && alpha_mae < 3e-3 vs PyTorch GT");
    chk(cosB > 0.998 && maeB < 3e-3, "fast alpha_cosine > 0.998 && alpha_mae < 3e-3 vs PyTorch GT");

    double cosBA = cosine_host(aB.data(), aA.data(), aA.size());
    double maeBA = mae_host(aB.data(), aA.data(), aA.size());
    std::printf("  fast vs legacy: cosine=%.8f mae=%.8f\n", cosBA, maeBA);
    chk(cosBA > 0.9999 && maeBA < 1e-4, "tight parity: fast_vs_legacy_cosine > 0.9999 && fast_vs_legacy_mae < 1e-4");

    /* ---- Cutout on handle B with dual 0x5A / 0xA5 poison passes; the two fully-overwritten
     * outputs must be bit-identical (single-byte ==pat counting would false-hit real RGB
     * values, so parity is asserted by direct memcmp of the two D2H buffers instead). ---- */
    std::vector<uint8_t> rgba_5a, rgba_a5;
    for (uint8_t pat : {uint8_t(0x5A), uint8_t(0xA5)}) {
        (void)cudaMemset(d_rgba8, pat, static_cast<size_t>(1024) * 1024 * 4);
        int rcc = fdit_ben3_cutout_rgba8_f32(hB, d_rgb, 1024, 1024, /*input_is_srgb=*/1,
                                             /*refine_guided=*/1, /*estimate_fg_ml=*/1, d_rgba8, nullptr);
        chk(cudaDeviceSynchronize() == cudaSuccess && rcc == FDIT_BEN3_OK, "cutout_rgba8_f32 on fast handle OK");
        std::vector<uint8_t>& rgba = (pat == uint8_t(0x5A)) ? rgba_5a : rgba_a5;
        rgba.assign(static_cast<size_t>(1024) * 1024 * 4, pat);
        chk(cudaMemcpy(rgba.data(), d_rgba8, rgba.size() * sizeof(uint8_t), cudaMemcpyDeviceToHost) == cudaSuccess,
            "D2H rgba8 (byte count * sizeof(uint8_t))");
        std::vector<float> cut_alpha(h_gt.size());
        for (size_t i = 0; i < rgba.size(); ++i) {
            if ((i & 3u) == 3u) cut_alpha[i >> 2] = float(rgba[i]);   /* straight-alpha channel */
        }
        char msg[128];
        double cc = cosine_host(cut_alpha.data(), h_gt.data(), h_gt.size());
        std::snprintf(msg, sizeof(msg), "cutout pass 0x%02X: cutout_alpha_cosine > 0.995 (got %.6f)", pat, cc);
        chk(cc > 0.995, msg);
    }
    chk(rgba_5a.size() == rgba_a5.size() &&
        std::memcmp(rgba_5a.data(), rgba_a5.data(), rgba_5a.size()) == 0,
        "cutout 0x5A vs 0xA5 poison passes bit-identical (full overwrite, 0 poison bytes remaining)");

    /* ---- Interleaved ABBA benchmark on a non-blocking stream (4 blocks x A,B,B,A). ---- */
    int cc_major = 0;
    (void)cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, 0);
    cudaStream_t nb = nullptr;
    chk(cudaStreamCreateWithFlags(&nb, cudaStreamNonBlocking) == cudaSuccess, "create non-blocking benchmark stream");
    (void)time_infer(hA, d_rgb, d_alphaA, nb);   /* one warmup each before asserting deltas */
    (void)time_infer(hB, d_rgb, d_alphaB, nb);
    std::vector<double> tA, tB;
    tA.reserve(4); tB.reserve(4);
    for (int blk = 0; blk < 4; ++blk) {          /* honest interleaved A,B,B,A per block */
        tA.push_back(time_infer(hA, d_rgb, d_alphaA, nb));
        tB.push_back(time_infer(hB, d_rgb, d_alphaB, nb));
        tB.push_back(time_infer(hB, d_rgb, d_alphaB, nb));
        tA.push_back(time_infer(hA, d_rgb, d_alphaA, nb));
    }
    double medA = median_of(tA), medB = median_of(tB);
    double meanA = mean_of(tA), meanB = mean_of(tB);
    double speedup_med = medA / medB, speedup_mean = meanA / meanB;
    std::printf("  legacy_ms median=%.2f mean=%.2f | fast_ms median=%.2f mean=%.2f\n", medA, meanA, medB, meanB);
    std::printf("  speedup median=%.4fx mean=%.4fx (runs: %d A + %d B)\n", speedup_med, speedup_mean,
                (int)tA.size(), (int)tB.size());
    if (nb) (void)cudaStreamDestroy(nb);
    if (cc_major >= 8) chk(speedup_med >= 1.35, "ABBA speedup >= 1.35x on SM>=80");

    /* ---- 0 B VRAM leak: destroy A & B, snapshot free_mid, one clean create/infer/destroy. ---- */
    fdit_ben3_destroy(hA); hA = nullptr;
    fdit_ben3_destroy(hB); hB = nullptr;
    (void)cudaFree(d_alphaA); d_alphaA = nullptr;
    (void)cudaFree(d_alphaB); d_alphaB = nullptr;
    (void)cudaFree(d_rgba8);  d_rgba8 = nullptr;
    chk(cudaDeviceSynchronize() == cudaSuccess, "sync before free_mid snapshot");
    size_t free_mid = 0, total_mid = 0;
    chk(cudaMemGetInfo(&free_mid, &total_mid) == cudaSuccess, "cudaMemGetInfo free_mid");

    set_env("FDIT_BEN3_DECODER_LEGACY", "0");    /* default fast path for the clean cycle */
    FditBen3* hC = nullptr;
    float* d_alphaC = nullptr;
    bool cyc_ok = false;
    if (fdit_ben3_create(ckpt_path, &hC) == FDIT_BEN3_OK && hC &&
        cudaMalloc(reinterpret_cast<void**>(&d_alphaC), h_gt.size() * sizeof(float)) == cudaSuccess && d_alphaC) {
        (void)cudaMemset(d_alphaC, 0xFF, h_gt.size() * sizeof(float));   /* poison before replay */
        int bestC = -1;
        cyc_ok = fdit_ben3_infer_alpha_f32(hC, d_rgb, 1024, 1024, 1, d_alphaC, &bestC, nullptr) == FDIT_BEN3_OK &&
                 cudaDeviceSynchronize() == cudaSuccess && bestC == 0;
        fdit_ben3_destroy(hC); hC = nullptr;
        (void)cudaFree(d_alphaC); d_alphaC = nullptr;
    } else {
        if (hC) { fdit_ben3_destroy(hC); hC = nullptr; }
        if (d_alphaC) { (void)cudaFree(d_alphaC); d_alphaC = nullptr; }
    }
    chk(cyc_ok, "clean create/infer/destroy cycle (handle C) succeeds");
    chk(cudaDeviceSynchronize() == cudaSuccess, "sync before free_after snapshot");
    size_t free_after = 0, total_after = 0;
    chk(cudaMemGetInfo(&free_after, &total_after) == cudaSuccess, "cudaMemGetInfo free_after");
    std::printf("  VRAM free_mid=%zu free_after=%zu delta=%lld\n", free_mid, free_after,
                static_cast<long long>(static_cast<ptrdiff_t>(free_after) - static_cast<ptrdiff_t>(free_mid)));
    chk(free_after == free_mid, "0 B VRAM leak (free_after == free_mid across clean cycle)");

    (void)cudaFree(d_rgb);
    std::printf("RESULT: %d pass / %d fail\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
