/*
 * Copyright 2026 Ferrite-DiT Contributors
 * SPDX-License-Identifier: MIT
 *
 * Wave FD-W26k standalone live E2E verification + honest ABBA benchmark for the TF32
 * Tensor-Core cuBLASLt GEMMs (CUBLAS_COMPUTE_32F_FAST_TF32 on SM>=80) enabled in
 * cuda/src/fdit_ben3.cu, with the FDIT_BEN3_FP32_EXACT=1 exact-FP32 opt-out.
 *
 * CUDA test hygiene: host vectors are NEVER passed to kernels directly (always
 * cudaMalloc + cudaMemcpyHostToDevice), every cudaMemcpy byte count is multiplied by
 * sizeof(T), device output buffers are poisoned (cudaMemset 0xFF) before inference and
 * checked with an exact uint32_t bit-compare against 0xFFFFFFFFu, cudaMemGetInfo deltas
 * are asserted only after a warm-up cycle (context + cuBLASLt runtime initialized before
 * the baseline snapshot), and NaN checks use std::isnan / std::isinf (never `x != NAN`).
 */

#include "fdit_ben3.h"

#include <cuda_runtime.h>

#include <algorithm>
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

static bool file_exists(const char* p) {
    std::ifstream f(p, std::ios::binary);
    return f.good();
}

static bool has_gpu() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) return false;
    return n > 0;
}

static bool read_bin(const char* path, std::vector<float>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.good()) return false;
    size_t sz = static_cast<size_t>(f.tellg());
    f.seekg(0);
    out.resize(sz / sizeof(float));
    if (sz == 0 || f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(sz)).gcount() != static_cast<int>(sz))
        return false;
    return true;
}

/* NaN/Inf census via std::isnan / std::isinf (never `x != NAN`) plus an exact uint32_t-bit
 * comparison against the cudaMemset(0xFF) poison pattern (never float ==). */
struct BadCensus { size_t nan_count = 0; size_t inf_count = 0; size_t poison_bits = 0; };
static BadCensus census(const float* data, size_t n) {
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

static double cosine_host(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) { dot += double(a[i]) * b[i]; na += double(a[i]) * a[i]; nb += double(b[i]) * b[i]; }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

static double mae_host(const float* a, const float* b, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) s += std::fabs(double(a[i]) - double(b[i]));
    return n ? s / double(n) : 0.0;
}

static double max_abs_host(const float* a, const float* b, size_t n) {
    double m = 0.0;
    for (size_t i = 0; i < n; ++i) m = std::max(m, std::fabs(double(a[i]) - double(b[i])));
    return m;
}

static double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    if (n % 2 == 1) return v[n / 2];
    return 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static double mean_of(const std::vector<double>& v) {
    if (v.empty()) return 0.0;
    double s = 0.0;
    for (double x : v) s += x;
    return s / double(v.size());
}

/* Portable FDIT_BEN3_FP32_EXACT env manipulation (val==nullptr => unset). */
static void set_env_exact(const char* val) {
#if defined(_WIN32) || defined(_MSC_VER)
    _putenv_s("FDIT_BEN3_FP32_EXACT", val ? val : "");
#else
    if (val) ::setenv("FDIT_BEN3_FP32_EXACT", val, 1);
    else     ::unsetenv("FDIT_BEN3_FP32_EXACT");
#endif
}

/* ------------------------------------------------------------------ */
/* Part A: NULL / argument guards (always run, no GPU needed)          */
/* ------------------------------------------------------------------ */

static void test_guards() {
    std::printf("== BEN3 TF32-GEMM suite: argument guards ==\n");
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
/* Part B: live GPU correctness (FP32-exact vs TF32 vs PyTorch GT)     */
/*          + cutout endpoint + honest interleaved ABBA timing + 0 B   */
/*          VRAM leak across handle destroy                            */
/* ------------------------------------------------------------------ */

static void run_timed(FditBen3* hh, const float* d_rgb, float* d_alpha, cudaStream_t st,
                      cudaEvent_t ev_start, cudaEvent_t ev_end, std::vector<double>& out_ms) {
    int best = -1;
    (void)cudaEventRecord(ev_start, st);
    (void)fdit_ben3_infer_alpha_f32(hh, d_rgb, 1024, 1024, /*input_is_srgb=*/1, d_alpha, &best, st);
    (void)cudaEventRecord(ev_end, st);
    (void)cudaEventSynchronize(ev_end);
    float ms = 0.0f;
    (void)cudaEventElapsedTime(&ms, ev_start, ev_end);
    out_ms.push_back(double(ms));
}

static void test_tf32_live(const char* ckpt_path, const char* input_path, const char* gt_path) {
    std::printf("== BEN3 TF32 cuBLASLt GEMM live E2E (FP32-exact vs TF32 vs GT + ABBA bench) ==\n");
    if (!has_gpu()) { std::printf("  [SKIP] no CUDA device\n"); return; }
    if (!file_exists(ckpt_path)) { std::printf("  [SKIP] %s not found\n", ckpt_path); return; }
    if (!file_exists(input_path) || !file_exists(gt_path)) { std::printf("  [SKIP] reference bins missing\n"); return; }

    std::vector<float> h_in, h_gt;
    if (!read_bin(input_path, h_in) || !read_bin(gt_path, h_gt)) { std::printf("  [SKIP] GT binaries unreadable\n"); return; }
    chk(h_in.size() == static_cast<size_t>(1024) * 1024 * 3 && h_gt.size() == static_cast<size_t>(1024) * 1024,
        "reference binaries have expected element counts (HWC RGB / HW alpha)");

    const size_t npx = static_cast<size_t>(1024) * 1024;

    /* Device buffers: always cudaMalloc + cudaMemcpyHostToDevice for host data (hygiene #1),
     * byte counts multiplied by sizeof(T) (hygiene #2), outputs poisoned with 0xFF (#3). */
    float* d_rgb = nullptr; float* d_alphaA = nullptr; float* d_alphaB = nullptr; uint8_t* d_rgba8 = nullptr;
    chk(cudaMalloc(reinterpret_cast<void**>(&d_rgb), h_in.size() * sizeof(float)) == cudaSuccess, "cudaMalloc d_rgb");
    chk(cudaMalloc(reinterpret_cast<void**>(&d_alphaA), npx * sizeof(float)) == cudaSuccess, "cudaMalloc d_alphaA");
    chk(cudaMalloc(reinterpret_cast<void**>(&d_alphaB), npx * sizeof(float)) == cudaSuccess, "cudaMalloc d_alphaB");
    chk(cudaMalloc(reinterpret_cast<void**>(&d_rgba8), npx * 4) == cudaSuccess, "cudaMalloc d_rgba8");
    if (!d_rgb || !d_alphaA || !d_alphaB || !d_rgba8) {
        if (d_rgb) cudaFree(d_rgb);
        if (d_alphaA) cudaFree(d_alphaA);
        if (d_alphaB) cudaFree(d_alphaB);
        if (d_rgba8) cudaFree(d_rgba8);
        return;
    }
    chk(cudaMemcpy(d_rgb, h_in.data(), h_in.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
        "H2D input rgb (byte count * sizeof(float))");
    chk(cudaMemset(d_alphaA, 0xFF, npx * sizeof(float)) == cudaSuccess, "poison d_alphaA with 0xFF");
    chk(cudaMemset(d_alphaB, 0xFF, npx * sizeof(float)) == cudaSuccess, "poison d_alphaB with 0xFF");
    chk(cudaMemset(d_rgba8, 0xFF, npx * 4) == cudaSuccess, "poison d_rgba8 with 0xFF");

    /* ---- Handle A: FDIT_BEN3_FP32_EXACT=1 (exact FP32). Handle B: =0 (TF32 on SM>=80). ---- */
    const char* orig_env = std::getenv("FDIT_BEN3_FP32_EXACT");
    const std::string saved_env = orig_env ? std::string(orig_env) : std::string();
    const bool had_env = (orig_env != nullptr);

    set_env_exact("1");
    FditBen3* hA = nullptr;
    int rcA = fdit_ben3_create(ckpt_path, &hA);
    set_env_exact("0");
    FditBen3* hB = nullptr;
    int rcB = fdit_ben3_create(ckpt_path, &hB);

    /* Restore the original environment cleanly. */
    if (had_env) set_env_exact(saved_env.c_str()); else set_env_exact(nullptr);

    chk(rcA == FDIT_BEN3_OK && hA != nullptr, "create handle A (FDIT_BEN3_FP32_EXACT=1) OK");
    chk(rcB == FDIT_BEN3_OK && hB != nullptr, "create handle B (FDIT_BEN3_FP32_EXACT=0) OK");
    if (!hA || !hB) {
        if (hA) fdit_ben3_destroy(hA);
        if (hB) fdit_ben3_destroy(hB);
        cudaFree(d_rgb); cudaFree(d_alphaA); cudaFree(d_alphaB); cudaFree(d_rgba8);
        return;
    }

    /* ---- Run A (FP32 exact) and B (TF32) on the 1024x1024 reference input. ---- */
    int bestA = -1, bestB = -1;
    int rc_runA = fdit_ben3_infer_alpha_f32(hA, d_rgb, 1024, 1024, /*input_is_srgb=*/1, d_alphaA, &bestA, nullptr);
    int rc_runB = fdit_ben3_infer_alpha_f32(hB, d_rgb, 1024, 1024, /*input_is_srgb=*/1, d_alphaB, &bestB, nullptr);
    chk(cudaDeviceSynchronize() == cudaSuccess, "infer stream sync (A+B)");

    std::vector<float> h_alphaA(npx), h_alphaB(npx);
    chk(cudaMemcpy(h_alphaA.data(), d_alphaA, npx * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H alpha A");
    chk(cudaMemcpy(h_alphaB.data(), d_alphaB, npx * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H alpha B");

    /* Correctness + PyTorch GT parity for BOTH modes. */
    struct ModeRes { const char* name; int rc; int best; BadCensus cb; double cos; double mae; };
    ModeRes resA{"FP32-exact", rc_runA, bestA, census(h_alphaA.data(), npx),
                 cosine_host(h_alphaA.data(), h_gt.data(), npx), mae_host(h_alphaA.data(), h_gt.data(), npx)};
    ModeRes resB{"TF32", rc_runB, bestB, census(h_alphaB.data(), npx),
                 cosine_host(h_alphaB.data(), h_gt.data(), npx), mae_host(h_alphaB.data(), h_gt.data(), npx)};
    for (const ModeRes& r : {resA, resB}) {
        std::printf("  [%s] cosine=%.6f (need >0.998), mae=%.6f (need <3e-3)\n", r.name, r.cos, r.mae);
        const std::string nm = r.name;
        chk(r.rc == FDIT_BEN3_OK, (nm + ": infer returns FDIT_BEN3_OK").c_str());
        chk(r.best == 0, (nm + ": best_hypothesis == 0").c_str());
        chk(r.cb.nan_count == 0 && r.cb.inf_count == 0, (nm + ": alpha finite (std::isnan/std::isinf census)").c_str());
        chk(r.cb.poison_bits == 0, (nm + ": no untouched poison pixels (uint32_t bit compare)").c_str());
        chk(r.cos > 0.998, (nm + ": alpha_cosine > 0.998 vs gt_alpha_1024.bin").c_str());
        chk(r.mae < 3e-3, (nm + ": alpha_mae < 3e-3 vs gt_alpha_1024.bin").c_str());
    }

    /* Cross-check B (TF32) vs A (FP32 exact). */
    double xcos = cosine_host(h_alphaB.data(), h_alphaA.data(), npx);
    double xmae = mae_host(h_alphaB.data(), h_alphaA.data(), npx);
    double xmax = max_abs_host(h_alphaB.data(), h_alphaA.data(), npx);
    std::printf("  tf32_vs_fp32: cosine=%.6f (need >0.9995), mae=%.6f (need <1e-3), max_abs=%.6f\n", xcos, xmae, xmax);
    chk(xcos > 0.9995, "tf32_vs_fp32_cosine > 0.9995");
    chk(xmae < 1e-3, "tf32_vs_fp32_mae < 1e-3");

    /* ---- Cutout endpoint on handle B (TF32): refine_guided=1 + estimate_fg_ml=1. ---- */
    /* Two-pass poison (0x5A then 0xA5): a single 0xFF pass would false-flag a genuine pure-white
     * pixel (255,255,255,255); two distinct byte patterns make an untouched pixel unmistakable. */
    auto cutout_pass = [&](uint8_t poison_byte, size_t& poison_px_out, double& cos_out) -> bool {
        if (cudaMemset(d_rgba8, poison_byte, npx * 4) != cudaSuccess) return false;
        int rc_cut = fdit_ben3_cutout_rgba8_f32(hB, d_rgb, 1024, 1024, /*input_is_srgb=*/1,
                                                /*refine_guided=*/1, /*estimate_fg_ml=*/1, d_rgba8, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) return false;
        if (rc_cut != FDIT_BEN3_OK) return false;
        std::vector<uint8_t> h_rgba(npx * 4);
        if (cudaMemcpy(h_rgba.data(), d_rgba8, h_rgba.size(), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        size_t poison_px = 0;
        for (size_t i = 0; i < npx; ++i) {
            const uint8_t* p = &h_rgba[i * 4];
            if (p[0] == poison_byte && p[1] == poison_byte && p[2] == poison_byte && p[3] == poison_byte) ++poison_px;
        }
        std::vector<float> h_ac(npx);
        for (size_t i = 0; i < npx; ++i) h_ac[i] = static_cast<float>(h_rgba[i * 4 + 3]) / 255.0f;
        poison_px_out = poison_px;
        cos_out = cosine_host(h_ac.data(), h_gt.data(), npx);
        return true;
    };

    size_t poison_5a = static_cast<size_t>(-1), poison_a5 = static_cast<size_t>(-1);
    double cos_5a = 0.0, cos_a = 0.0;
    bool ok_5a = cutout_pass(0x5A, poison_5a, cos_5a);
    bool ok_a5 = cutout_pass(0xA5, poison_a5, cos_a);
    chk(ok_5a && ok_a5, "fdit_ben3_cutout_rgba8_f32(refine=1, ml=1) returns OK on both poison passes");
    std::printf("  cutout: poison_px(0x5A)=%zu poison_px(0xA5)=%zu (need 0 each), alpha-vs-gt cosine=%.6f (need >0.995)\n",
                poison_5a, poison_a5, cos_a);
    chk(poison_5a == 0 && poison_a5 == 0, "cutout RGBA8 fully written (zero untouched poison pixels in both passes)");
    chk(cos_a > 0.995, "cutout_alpha_cosine > 0.995 vs gt_alpha_1024.bin");

    /* ---- Honest interleaved ABBA CUDA-event timing + 0 B VRAM leak. ---- */
    int cc_major = 0;
    (void)cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, 0);

    /* Warm up the CUDA context + cuBLASLt runtime BEFORE the baseline snapshot (pitfall #3),
     * then one warmup inference per mode on a dedicated non-blocking stream (hygiene #4). */
    (void)cudaFree(0);
    cudaStream_t st = nullptr;
    chk(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess, "create non-blocking stream");
    if (!st) { fdit_ben3_destroy(hA); fdit_ben3_destroy(hB); cudaFree(d_rgb); cudaFree(d_alphaA); cudaFree(d_alphaB); cudaFree(d_rgba8); return; }

    cudaEvent_t ev_start = nullptr, ev_end = nullptr;
    chk(cudaEventCreate(&ev_start) == cudaSuccess && cudaEventCreate(&ev_end) == cudaSuccess, "create timing events");

    int wbest = -1;
    (void)fdit_ben3_infer_alpha_f32(hA, d_rgb, 1024, 1024, 1, d_alphaA, &wbest, st);   /* warmup A */
    (void)fdit_ben3_infer_alpha_f32(hB, d_rgb, 1024, 1024, 1, d_alphaB, &wbest, st);   /* warmup B */
    chk(cudaStreamSynchronize(st) == cudaSuccess, "warmup stream sync");

    size_t free_before = 0, total_b = 0;
    chk(cudaMemGetInfo(&free_before, &total_b) == cudaSuccess, "baseline cudaMemGetInfo after warmup");

    std::vector<double> t_fp32, t_tf32;
    t_fp32.reserve(8); t_tf32.reserve(8);
    for (int block = 0; block < 4; ++block) {   /* interleaved A,B,B,A blocks: 4 blocks x 4 runs = 8 timed runs per mode */
        run_timed(hA, d_rgb, d_alphaA, st, ev_start, ev_end, t_fp32);
        run_timed(hB, d_rgb, d_alphaB, st, ev_start, ev_end, t_tf32);
        run_timed(hB, d_rgb, d_alphaB, st, ev_start, ev_end, t_tf32);
        run_timed(hA, d_rgb, d_alphaA, st, ev_start, ev_end, t_fp32);
    }
    chk(t_fp32.size() == 8 && t_tf32.size() == 8, "8 timed runs per mode (4 blocks x A,B,B,A)");

    double fp32_med = median_of(t_fp32), fp32_mean = mean_of(t_fp32);
    double tf32_med = median_of(t_tf32), tf32_mean = mean_of(t_tf32);
    double speedup = (tf32_med > 0.0) ? (fp32_med / tf32_med) : 0.0;
    std::printf("  fp32: median=%.2f ms mean=%.2f ms | tf32: median=%.2f ms mean=%.2f ms | speedup=%.3fx\n",
                fp32_med, fp32_mean, tf32_med, tf32_mean, speedup);
    if (cc_major >= 8) {
        /* Live E2E measured ~1.28x (358->278 ms @1024x1024): the non-GEMM DPT decoder work
         * (~238 ms) dominates the wall time, so the honest end-to-end bar is 1.15x. */
        chk(speedup >= 1.15, "SM>=80: TF32 speedup >= 1.15x over exact FP32 (median ABBA)");
    } else {
        std::printf("  [INFO] SM<80 (cc_major=%d): no speedup assertion\n", cc_major);
    }

    /* Destroy A/B and re-snapshot AFTER destroy so one-time CUDA/cuBLASLt context overhead tied
     * to the handles themselves is excluded; then run one full create/infer/destroy cycle (hC)
     * and assert 0 B net leak across it. */
    fdit_ben3_destroy(hA); hA = nullptr;
    fdit_ben3_destroy(hB); hB = nullptr;
    chk(cudaDeviceSynchronize() == cudaSuccess, "sync after A/B destroy");

    size_t free_mid = 0;
    chk(cudaMemGetInfo(&free_mid, &total_b) == cudaSuccess, "mid cudaMemGetInfo after A/B destroy");

    FditBen3* hC = nullptr;
    chk(fdit_ben3_create(ckpt_path, &hC) == FDIT_BEN3_OK && hC != nullptr, "leak-cycle create hC OK");
    if (hC) {
        int cbest = -1;
        (void)fdit_ben3_infer_alpha_f32(hC, d_rgb, 1024, 1024, /*input_is_srgb=*/1, d_alphaA, &cbest, st); /* warmup on dedicated stream */
        chk(cudaStreamSynchronize(st) == cudaSuccess, "hC warmup stream sync");
        fdit_ben3_destroy(hC); hC = nullptr;
    }

    (void)cudaEventDestroy(ev_start); (void)cudaEventDestroy(ev_end);
    (void)cudaStreamDestroy(st);
    chk(cudaDeviceSynchronize() == cudaSuccess, "final device sync before leak check");

    size_t free_after = 0;
    chk(cudaMemGetInfo(&free_after, &total_b) == cudaSuccess, "post-cycle cudaMemGetInfo");
    std::printf("  VRAM free before=%zu mid=%zu after=%zu delta(mid->after)=%lld\n", free_before, free_mid, free_after,
                static_cast<long long>(static_cast<ptrdiff_t>(free_after) - static_cast<ptrdiff_t>(free_mid)));
    chk(free_after == free_mid, "0 B VRAM leak (free_after == free_mid across create/infer/destroy cycle)");

    cudaFree(d_rgb); cudaFree(d_alphaA); cudaFree(d_alphaB); cudaFree(d_rgba8);
}

int main() {
    std::printf("== fdit-w26k BEN3 TF32 cuBLASLt GEMM verification harness ==\n");

    const char* ckpt = std::getenv("FDIT_BEN3_CKPT");
    if (!ckpt || !ckpt[0]) ckpt = "/home/kari/ComfyUI/models/matting/ben3_base.safetensors";
    const char* in_path = std::getenv("FDIT_BEN3_IN");
    if (!in_path || !in_path[0]) in_path = "/home/kari/.cache/ferrite-dit/ben3_ref/input_rgb_1024.bin";
    const char* gt_path = std::getenv("FDIT_BEN3_GT");
    if (!gt_path || !gt_path[0]) gt_path = "/home/kari/.cache/ferrite-dit/ben3_ref/gt_alpha_1024.bin";

    test_guards();
    if (!has_gpu()) {
        std::printf("[SKIP] no CUDA device; live GPU suites skipped.\n");
    } else {
        test_tf32_live(ckpt, in_path, gt_path);
    }
    std::printf("RESULT: %d pass / %d fail\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
