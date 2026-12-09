/*
 * Copyright 2026 Ferrite-DiT Contributors
 * SPDX-License-Identifier: MIT
 *
 * Wave FD-W26s test suite: BEN3 DPT seg_head.resize_layers.{0,1} pixel-shuffle acceleration --
 * the two ConvTranspose2d layers (K == stride, pad == 0 => ZERO neighbor overlap) are replaced by
 * direct zero-im2col BF16/TF32/FP32 1x1 GEMMs straight from ptok [4096, Ci] plus the coalesced
 * pixel-shuffle-with-bias kernel k_tokens_pixel_shuffle_bias, skipping k_tokens_to_nchw and the
 * 15/16-zero (i=0) / 3/4-zero (i=1) launch_convt im2col passes entirely.
 *
 * Verified live against the recorded CPU fp32 reference on BOTH FDIT_BEN3_PRECISION=bf16 and
 * FDIT_BEN3_PRECISION=fp32 with an honest interleaved ABBA benchmark on the SAME binary via the
 * FDIT_BEN3_DECODER_LEGACY runtime A/B toggle.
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

/* Create one handle under the given precision + decoder-legacy settings. */
static FditBen3* create_handle(const char* ckpt_path, const char* prec, bool legacy) {
    set_env("FDIT_BEN3_FP32_EXACT", "0");                 /* never inherit an exact-mode override */
    set_env("FDIT_BEN3_PRECISION", prec);
    set_env("FDIT_BEN3_DECODER_LEGACY", legacy ? "1" : "0");
    FditBen3* h = nullptr;
    if (fdit_ben3_create(ckpt_path, &h) != FDIT_BEN3_OK || !h) {
        if (h) fdit_ben3_destroy(h);
        return nullptr;
    }
    return h;
}

/* Parity of fast (!decoder_legacy) vs legacy (FDIT_BEN3_DECODER_LEGACY=1) on one precision mode.
 * Returns true when both handles inferred OK (parity checks recorded via chk()). */
static bool parity_run(const char* ckpt_path, const char* prec, bool is_bf16,
                       const float* d_rgb, const std::vector<float>& h_gt, float* d_alphaA, float* d_alphaB) {
    FditBen3* hA = create_handle(ckpt_path, prec, /*legacy=*/true);
    FditBen3* hB = create_handle(ckpt_path, prec, /*legacy=*/false);
    std::string tag = std::string("create legacy+fast handles under FDIT_BEN3_PRECISION=") + prec;
    chk(hA != nullptr && hB != nullptr, tag.c_str());
    if (!hA || !hB) {
        if (hA) fdit_ben3_destroy(hA);
        if (hB) fdit_ben3_destroy(hB);
        return false;
    }
    int bestA = -1, bestB = -1;
    int rcA = fdit_ben3_infer_alpha_f32(hA, d_rgb, 1024, 1024, 1, d_alphaA, &bestA, nullptr);
    int rcB = fdit_ben3_infer_alpha_f32(hB, d_rgb, 1024, 1024, 1, d_alphaB, &bestB, nullptr);
    tag = std::string("both handles infer OK under ") + prec;
    chk(cudaDeviceSynchronize() == cudaSuccess && rcA == FDIT_BEN3_OK && rcB == FDIT_BEN3_OK, tag.c_str());
    tag = std::string("best_hypothesis == 0 on BOTH legacy and fast handles (") + prec + ")";
    chk(bestA == 0 && bestB == 0, tag.c_str());

    std::vector<float> aA(h_gt.size()), aB(h_gt.size());
    chk(cudaMemcpy(aA.data(), d_alphaA, aA.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
        "D2H alpha A (* sizeof(float))");
    chk(cudaMemcpy(aB.data(), d_alphaB, aB.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
        "D2H alpha B (* sizeof(float))");

    BadCensus cA = census(aA.data(), aA.size());
    BadCensus cB = census(aB.data(), aB.size());
    tag = std::string(prec) + " legacy alpha: 0 NaN / 0 Inf / 0 poison bits";
    chk(cA.nan_count == 0 && cA.inf_count == 0 && cA.poison_bits == 0, tag.c_str());
    tag = std::string(prec) + " fast alpha: 0 NaN / 0 Inf / 0 poison bits";
    chk(cB.nan_count == 0 && cB.inf_count == 0 && cB.poison_bits == 0, tag.c_str());

    double cosBA = cosine_host(aB.data(), aA.data(), aA.size());
    double maeBA = mae_host(aB.data(), aA.data(), aA.size());
    double cosBG = cosine_host(aB.data(), h_gt.data(), h_gt.size());
    double maeBG = mae_host(aB.data(), h_gt.data(), h_gt.size());
    std::printf("  [%s] fast vs legacy: cosine=%.8f mae=%.8f | fast vs GT: cosine=%.6f mae=%.6f\n",
                prec, cosBA, maeBA, cosBG, maeBG);
    if (is_bf16) {
        chk(cosBG > 0.998 && maeBG < 3e-3, "BF16 fast alpha_cosine > 0.998 && alpha_mae < 3e-3 vs PyTorch GT");
        chk(cosBA > 0.9999 && maeBA < 2e-4, "BF16 tight parity: fast_vs_legacy_cosine > 0.9999 && fast_vs_legacy_mae < 2e-4");
    } else {
        /* FP32 mode: the pixel-shuffle rewrite is an EXACT algebraic identity (same GEMM operands,
         * same accumulation order per output element), so fast vs legacy must agree to FP rounding. */
        chk(cosBA > 0.999999 && maeBA < 5e-5, "FP32 exact identity: fast_vs_legacy_cosine > 0.999999 && fast_vs_legacy_mae < 5e-5");
    }
    fdit_ben3_destroy(hA);
    fdit_ben3_destroy(hB);
    return true;
}

int main() {
    std::printf("== fdit-w26s BEN3 resize pixel-shuffle ABBA test suite ==\n");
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

    /* Device input + poisoned alpha outputs (hygiene rules #1/#3). */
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

    /* ---- 1. Exact numerical parity on BOTH precision modes. ---- */
    parity_run(ckpt_path, "bf16", /*is_bf16=*/true,  d_rgb, h_gt, d_alphaA, d_alphaB);
    parity_run(ckpt_path, "fp32", /*is_bf16=*/false, d_rgb, h_gt, d_alphaA, d_alphaB);

    /* ---- 2. Dual-poison (0x5A / 0xA5) cutout verification on the default-BF16 fast handle. ---- */
    FditBen3* hFast = create_handle(ckpt_path, "bf16", /*legacy=*/false);
    chk(hFast != nullptr, "create fast handle for cutout + benchmark (FDIT_BEN3_PRECISION=bf16)");
    if (hFast) {
        std::vector<uint8_t> rgba_5a, rgba_a5;
        for (uint8_t pat : {uint8_t(0x5A), uint8_t(0xA5)}) {
            (void)cudaMemset(d_rgba8, pat, static_cast<size_t>(1024) * 1024 * 4);   /* poison before replay */
            int rcc = fdit_ben3_cutout_rgba8_f32(hFast, d_rgb, 1024, 1024, /*input_is_srgb=*/1,
                                                 /*refine_guided=*/1, /*estimate_fg_ml=*/1, d_rgba8, nullptr);
            chk(cudaDeviceSynchronize() == cudaSuccess && rcc == FDIT_BEN3_OK, "cutout_rgba8_f32 on fast handle OK");
            std::vector<uint8_t>& rgba = (pat == uint8_t(0x5A)) ? rgba_5a : rgba_a5;
            rgba.assign(static_cast<size_t>(1024) * 1024 * 4, pat);
            chk(cudaMemcpy(rgba.data(), d_rgba8, rgba.size() * sizeof(uint8_t), cudaMemcpyDeviceToHost) == cudaSuccess,
                "D2H rgba8 (byte count * sizeof(uint8_t))");
            size_t poison_px = 0;
            for (size_t i = 0; i < rgba.size(); i += 4) {
                if (rgba[i] == pat && rgba[i + 1] == pat && rgba[i + 2] == pat && rgba[i + 3] == pat) ++poison_px;
            }
            char msg[128];
            std::snprintf(msg, sizeof(msg), "cutout pass 0x%02X: 0 poison pixels (got %zu)", pat, poison_px);
            chk(poison_px == 0, msg);
            std::vector<float> cut_alpha(h_gt.size());
            for (size_t i = 0; i < rgba.size(); ++i) {
                if ((i & 3u) == 3u) cut_alpha[i >> 2] = float(rgba[i]);   /* straight-alpha channel */
            }
            double cc = cosine_host(cut_alpha.data(), h_gt.data(), h_gt.size());
            std::snprintf(msg, sizeof(msg), "cutout pass 0x%02X: cutout_alpha_cosine > 0.995 vs GT (got %.6f)", pat, cc);
            chk(cc > 0.995, msg);
        }
        /* The two fully-overwritten outputs must be bit-identical: any surviving poison byte would
         * differ between the 0x5A and 0xA5 passes. */
        chk(rgba_5a.size() == rgba_a5.size() &&
            std::memcmp(rgba_5a.data(), rgba_a5.data(), rgba_5a.size()) == 0,
            "cutout 0x5A vs 0xA5 poison passes bit-identical (full overwrite, 0 poison bytes remaining)");

        /* ---- 3. Interleaved ABBA warm E2E benchmark on a non-blocking stream. ---- */
        FditBen3* hLeg = create_handle(ckpt_path, "bf16", /*legacy=*/true);
        chk(hLeg != nullptr, "create legacy handle for ABBA benchmark (FDIT_BEN3_DECODER_LEGACY=1)");
        if (hLeg) {
            cudaStream_t nb = nullptr;
            chk(cudaStreamCreateWithFlags(&nb, cudaStreamNonBlocking) == cudaSuccess, "create non-blocking benchmark stream");
            (void)time_infer(hLeg, d_rgb, d_alphaA, nb);   /* warm up once before asserting deltas */
            (void)time_infer(hFast, d_rgb, d_alphaB, nb);
            std::vector<double> tL, tF;
            tL.reserve(8); tF.reserve(8);
            for (int blk = 0; blk < 4; ++blk) {          /* honest interleaved A,B,B,A per block */
                tL.push_back(time_infer(hLeg, d_rgb, d_alphaA, nb));
                tF.push_back(time_infer(hFast, d_rgb, d_alphaB, nb));
                tF.push_back(time_infer(hFast, d_rgb, d_alphaB, nb));
                tL.push_back(time_infer(hLeg, d_rgb, d_alphaA, nb));
            }
            double medL = median_of(tL), medF = median_of(tF);
            double meanL = mean_of(tL), meanF = mean_of(tF);
            double speedup = medL / medF;
            std::printf("  legacy_ms median=%.2f mean=%.2f | fast_ms median=%.2f mean=%.2f\n", medL, meanL, medF, meanF);
            std::printf("  delta_ms median=%.2f | speedup median=%.4fx mean=%.4fx (runs: %d legacy + %d fast)\n",
                        medL - medF, speedup, meanL / meanF, (int)tL.size(), (int)tF.size());
            if (nb) (void)cudaStreamDestroy(nb);
            chk(medF < medL, "ABBA: fast_ms < legacy_ms");
            chk(speedup >= 1.50, "ABBA speedup >= 1.50x vs full FDIT_BEN3_DECODER_LEGACY=1");
            fdit_ben3_destroy(hLeg); hLeg = nullptr;
        } else {
            chk(false, "ABBA benchmark skipped: legacy handle creation failed");
        }

        /* ---- 4. 0 B VRAM leak: warm cycle first, then delta == 0 across 3 full cycles. ---- */
        fdit_ben3_destroy(hFast); hFast = nullptr;
        (void)cudaFree(d_alphaA); d_alphaA = nullptr;
        (void)cudaFree(d_alphaB); d_alphaB = nullptr;
        (void)cudaFree(d_rgba8);  d_rgba8 = nullptr;
        chk(cudaDeviceSynchronize() == cudaSuccess, "sync before warm-up leak cycle");
        FditBen3* hW = create_handle(ckpt_path, "bf16", /*legacy=*/false);
        float* d_alphaW = nullptr;
        bool warm_ok = false;
        if (hW && cudaMalloc(reinterpret_cast<void**>(&d_alphaW), h_gt.size() * sizeof(float)) == cudaSuccess && d_alphaW) {
            (void)cudaMemset(d_alphaW, 0xFF, h_gt.size() * sizeof(float));   /* poison before replay */
            int bestW = -1;
            warm_ok = fdit_ben3_infer_alpha_f32(hW, d_rgb, 1024, 1024, 1, d_alphaW, &bestW, nullptr) == FDIT_BEN3_OK &&
                      cudaDeviceSynchronize() == cudaSuccess && bestW == 0;
        }
        if (hW) { fdit_ben3_destroy(hW); hW = nullptr; }
        if (d_alphaW) { (void)cudaFree(d_alphaW); d_alphaW = nullptr; }
        chk(warm_ok, "warm-up create/infer/destroy cycle succeeds before leak assertion");

        chk(cudaDeviceSynchronize() == cudaSuccess, "sync before free_mid snapshot");
        size_t free_mid = 0, total_mid = 0;
        chk(cudaMemGetInfo(&free_mid, &total_mid) == cudaSuccess, "cudaMemGetInfo free_mid");
        bool cyc_ok = true;
        for (int cyc = 0; cyc < 3; ++cyc) {
            FditBen3* hC = create_handle(ckpt_path, "bf16", /*legacy=*/false);
            float* d_alphaC = nullptr;
            bool ok = false;
            if (hC && cudaMalloc(reinterpret_cast<void**>(&d_alphaC), h_gt.size() * sizeof(float)) == cudaSuccess && d_alphaC) {
                (void)cudaMemset(d_alphaC, 0xFF, h_gt.size() * sizeof(float));   /* poison before replay */
                int bestC = -1;
                ok = fdit_ben3_infer_alpha_f32(hC, d_rgb, 1024, 1024, 1, d_alphaC, &bestC, nullptr) == FDIT_BEN3_OK &&
                     cudaDeviceSynchronize() == cudaSuccess && bestC == 0;
            }
            if (hC) { fdit_ben3_destroy(hC); hC = nullptr; }
            if (d_alphaC) { (void)cudaFree(d_alphaC); d_alphaC = nullptr; }
            cyc_ok = cyc_ok && ok;
        }
        chk(cyc_ok, "3 full create/infer/destroy cycles succeed");
        chk(cudaDeviceSynchronize() == cudaSuccess, "sync before free_after snapshot");
        size_t free_after = 0, total_after = 0;
        chk(cudaMemGetInfo(&free_after, &total_after) == cudaSuccess, "cudaMemGetInfo free_after");
        std::printf("  VRAM free_mid=%zu free_after=%zu delta=%lld\n", free_mid, free_after,
                    static_cast<long long>(static_cast<ptrdiff_t>(free_after) - static_cast<ptrdiff_t>(free_mid)));
        chk(free_after == free_mid, "0 B VRAM leak (free_after == free_mid across 3 warm cycles)");
    }

    (void)cudaFree(d_rgb);
    std::printf("RESULT: %d pass / %d fail\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
