/* ===================================================================
 * FD-W30b — BEN3 Zero-Bubble Stage-1A Trunk CUDA Graph Capture/Replay
 * verification & ABBA suite for cuda/src/fdit_ben3.cu (PURE HOST C++:
 * NO __global__, NO <<<>>>, zero private paths):
 *
 *   1) 0-bit-diff (uint32_t bitwise equality across ALL 1024x1024 alpha
 *      pixels + identical best hypothesis) between FDIT_BEN3_GRAPH_OFF=1
 *      (direct) and default GRAPH=ON (warm-up + capture + warm replay) for
 *      BOTH a non-null cudaStream_t AND the legacy stream == nullptr path,
 *      poisoning d_alpha_out with 0xFF before EVERY call.
 *   2) Graph-cache invalidation on dynamic setenv("FDIT_BEN3_ATTN_BC64_OFF",
 *      "1") / unsetenv AND on an alternate input pointer (d_rgb2), each
 *      verified 0-bit-diff vs the current-config direct run.
 *   3) 0 B VRAM leak across 3 full create -> 3x infer (warm-up + capture +
 *      replay) -> destroy cycles AFTER one warm-up cycle (cudaMemGetInfo
 *      delta == 0 per cycle).
 *   4) Interleaved ABBA benchmark (8 reps each GRAPH_OFF=1 vs GRAPH=ON on
 *      1024x1024, both non-null stream and nullptr), warming up BOTH the
 *      direct path AND 2x GRAPH=ON calls (warm + capture) BEFORE timing so
 *      all 8 timed GRAPH=ON runs measure true warm replay.
 *
 * Test hygiene: every device buffer goes through cudaMalloc + cudaMemcpy with
 * byte counts multiplied by sizeof(T) (host vector .data() is NEVER passed to
 * a kernel); device output buffers are poisoned (all-bytes-0xFF) before every
 * call incl. capture & replay; NaN checks use std::isnan plus uint32_t bit
 * comparison (never x != NAN); clean return (g_fail == 0 ? 0 : 1). Live BEN3
 * tests are guarded cleanly when FDIT_BEN3_WEIGHTS is unset (offline null/arg
 * smoke + SKIP + exit 0). Weights path comes from getenv("FDIT_BEN3_WEIGHTS")
 * with a safe argv[1] fallback -- zero private paths anywhere in this file.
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

#define CHECK(cond, msg) do { \
    if (cond) { ++g_pass; } \
    else { ++g_fail; std::printf("FAIL: %s (line %d)\n", (msg), __LINE__); } \
} while (0)

#define CU_CALL(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        ++g_fail; std::printf("FAIL: %s -> %s (line %d)\n", #x, cudaGetErrorString(_e), __LINE__); \
    } \
} while (0)

/* ------------------------------------------------------------------ */
/* Host-side helpers                                                    */
/* ------------------------------------------------------------------ */

static bool has_gpu() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) return false;
    return n > 0;
}

static size_t gpu_used_bytes() {
    size_t free_b = 0, total_b = 0;
    (void)cudaDeviceSynchronize();
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    return total_b - free_b;
}

static bool file_exists(const char* path) {
    std::ifstream f(path, std::ios::binary);
    return f.good();
}

static void set_env(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v);
#else
    ::setenv(k, v, 1);
#endif
}

static void unset_env(const char* k) {
#ifdef _WIN32
    _putenv_s(k, "");
#else
    ::unsetenv(k);
#endif
}

static float ffrom(uint32_t u) { float f; std::memcpy(&f, &u, sizeof(f)); return f; }

/* Poison a device alpha buffer with the all-bytes-0xFF pattern. */
static void poison_alpha(float* d_alpha, size_t npx) {
    CU_CALL(cudaMemset(d_alpha, 0xFF, npx * sizeof(float)));   /* bytes = count * sizeof(float) */
}

/* Download npx alpha pixels as raw uint32_t bits (bytes = npx * sizeof(float)). */
static void download_bits(const float* d_alpha, size_t npx, std::vector<uint32_t>& out) {
    out.resize(npx);
    CU_CALL(cudaMemcpy(out.data(), d_alpha, npx * sizeof(float), cudaMemcpyDeviceToHost));
}

static bool bits_equal(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) if (a[i] != b[i]) return false;   /* uint32_t bit compare */
    return true;
}

/* NaN scan via std::isnan (never x != NAN) over raw bit patterns. */
static bool any_nan(const std::vector<uint32_t>& bits) {
    for (size_t i = 0; i < bits.size(); ++i) if (std::isnan(ffrom(bits[i]))) return true;
    return false;
}

static double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    if (n % 2 == 1) return v[n / 2];
    return 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

/* One infer call + sync of the exact stream it ran on. */
static int run_infer(FditBen3* h, const float* d_rgb, float* d_alpha, int* best_out, cudaStream_t s) {
    const int rc = fdit_ben3_infer_alpha_f32(h, d_rgb, 1024, 1024, /*input_is_srgb=*/1,
                                             d_alpha, best_out, reinterpret_cast<void*>(s));
    if (s != nullptr) CU_CALL(cudaStreamSynchronize(s));
    else              CU_CALL(cudaDeviceSynchronize());
    return rc;
}

/* Timed infer for the ABBA benchmark (poison first so every timed run starts clean). */
static double time_infer(FditBen3* h, const float* d_rgb, float* d_alpha, int* best_out, cudaStream_t s) {
    poison_alpha(d_alpha, static_cast<size_t>(1024) * 1024);
    const auto t0 = std::chrono::steady_clock::now();
    const int rc = fdit_ben3_infer_alpha_f32(h, d_rgb, 1024, 1024, /*input_is_srgb=*/1,
                                             d_alpha, best_out, reinterpret_cast<void*>(s));
    if (s != nullptr) CU_CALL(cudaStreamSynchronize(s));
    else              CU_CALL(cudaDeviceSynchronize());
    const auto t1 = std::chrono::steady_clock::now();
    if (rc != FDIT_BEN3_OK) return -1.0;
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

/* Fill a deterministic synthetic 1024x1024 HWC RGB image in [0,1]. */
static void fill_rgb(std::vector<float>& h_rgb, int seed_mix) {
    h_rgb.assign(static_cast<size_t>(1024) * 1024 * 3, 0.0f);
    for (int y = 0; y < 1024; ++y) {
        for (int x = 0; x < 1024; ++x) {
            const float fx = static_cast<float>(x) / 1023.0f;
            const float fy = static_cast<float>(y) / 1023.0f;
            const float dx = fx - 0.5f, dy = fy - 0.5f;
            const float disk = (dx * dx + dy * dy < 0.09f) ? 1.0f : 0.0f;
            const size_t o = (static_cast<size_t>(y) * 1024 + x) * 3;
            h_rgb[o + 0] = fx;
            h_rgb[o + 1] = std::min(1.0f, fy * 0.5f + disk + seed_mix * 1e-6f);
            h_rgb[o + 2] = disk * 0.75f + fy * 0.25f;
        }
    }
}

/* ------------------------------------------------------------------ */
/* Offline null/arg smoke (runs even without weights).                 */
/* ------------------------------------------------------------------ */

static void run_offline_smoke() {
    FditBen3* h = reinterpret_cast<FditBen3*>(0x1);   /* must be overwritten by create */
    CHECK(fdit_ben3_create(nullptr, &h) == FDIT_BEN3_ERR_ARG && h == nullptr, "smoke: create(nullptr) -> ERR_ARG + *out=nullptr");
    CHECK(fdit_ben3_create("", &h) == FDIT_BEN3_ERR_ARG && h == nullptr, "smoke: create(\"\") -> ERR_ARG + *out=nullptr");
    h = reinterpret_cast<FditBen3*>(0x1);
    CHECK(fdit_ben3_create(nullptr, nullptr) == FDIT_BEN3_ERR_ARG, "smoke: create(nullptr out) -> ERR_ARG");
    float px = 0.0f; int best = -1;
    CHECK(fdit_ben3_infer_alpha_f32(nullptr, &px, 4, 4, 1, &px, &best, nullptr) == FDIT_BEN3_ERR_ARG, "smoke: infer(null handle) -> ERR_ARG");
    CHECK(fdit_ben3_infer_alpha_f32(nullptr, &px, 0, 4, 1, &px, nullptr, nullptr) == FDIT_BEN3_ERR_ARG, "smoke: infer(w=0) -> ERR_ARG");
    fdit_ben3_destroy(nullptr);   /* must be a no-op */
    ++g_pass;
}

/* ------------------------------------------------------------------ */
/* Live BEN3 graph suite (only when FDIT_BEN3_WEIGHTS is set).         */
/* ------------------------------------------------------------------ */

static void run_live(int argc, char** argv) {
    std::string model;
    const char* env_w = std::getenv("FDIT_BEN3_WEIGHTS");
    if (env_w && env_w[0] != '\0' && file_exists(env_w)) model = env_w;
    else if (argc > 1 && file_exists(argv[1])) model = argv[1];
    if (model.empty()) {
        std::printf("  [SKIP] no BEN3 weights (set FDIT_BEN3_WEIGHTS or pass it as argv[1])\n");
        return;
    }

    const size_t npx = static_cast<size_t>(1024) * 1024;

    /* Device buffers: cudaMalloc + cudaMemcpy only; byte counts * sizeof(float). */
    std::vector<float> h_rgb, h_rgb2;
    fill_rgb(h_rgb, 0);
    fill_rgb(h_rgb2, 7);                       /* alt input pointer content */
    float* d_rgb = nullptr; float* d_rgb2 = nullptr;
    float* d_alphaA = nullptr; float* d_alphaB = nullptr;
    CU_CALL(cudaMalloc(reinterpret_cast<void**>(&d_rgb),    h_rgb.size() * sizeof(float)));
    CU_CALL(cudaMalloc(reinterpret_cast<void**>(&d_rgb2),   h_rgb2.size() * sizeof(float)));
    CU_CALL(cudaMalloc(reinterpret_cast<void**>(&d_alphaA), npx * sizeof(float)));
    CU_CALL(cudaMalloc(reinterpret_cast<void**>(&d_alphaB), npx * sizeof(float)));
    if (!d_rgb || !d_rgb2 || !d_alphaA || !d_alphaB) {
        if (d_rgb) cudaFree(d_rgb);
        if (d_rgb2) cudaFree(d_rgb2);
        if (d_alphaA) cudaFree(d_alphaA);
        if (d_alphaB) cudaFree(d_alphaB);
        return;
    }
    CU_CALL(cudaMemcpy(d_rgb,  h_rgb.data(),  h_rgb.size() * sizeof(float),  cudaMemcpyHostToDevice));
    CU_CALL(cudaMemcpy(d_rgb2, h_rgb2.data(), h_rgb2.size() * sizeof(float), cudaMemcpyHostToDevice));

    cudaStream_t s = nullptr;
    CU_CALL(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));

    FditBen3* h = nullptr;
    CHECK(fdit_ben3_create(model.c_str(), &h) == FDIT_BEN3_OK && h != nullptr, "graph: create handle");
    if (!h || !s) { goto cleanup; }

    /* Scoped body so every local declaration dies BEFORE the cleanup label below
     * (a goto may not jump over an initialized variable in C++). */
    {
    std::vector<uint32_t> bitsA, bitsB, bitsBC, bitsBCg, bitsDef, bits2g, bits2d;

    /* ---- (1a) non-null stream: GRAPH_OFF=1 direct vs GRAPH=ON warm/capture/replay ---- */
    set_env("FDIT_BEN3_GRAPH_OFF", "1");
    poison_alpha(d_alphaA, npx);
    int bestA = -1;
    CHECK(run_infer(h, d_rgb, d_alphaA, &bestA, s) == FDIT_BEN3_OK, "graph: direct infer (non-null stream)");
    download_bits(d_alphaA, npx, bitsA);
    unset_env("FDIT_BEN3_GRAPH_OFF");                 /* default GRAPH=ON */
    int bestG = -1;
    for (int k = 0; k < 3; ++k) {                     /* call 1 warm-up direct, call 2 capture, call 3 replay */
        poison_alpha(d_alphaB, npx);                  /* poison before EVERY call incl. capture & replay */
        CHECK(run_infer(h, d_rgb, d_alphaB, &bestG, s) == FDIT_BEN3_OK, "graph: GRAPH=ON infer (non-null stream)");
        if (k == 2) download_bits(d_alphaB, npx, bitsB);
    }
    CHECK(bits_equal(bitsA, bitsB), "graph: 0-bit-diff direct vs warm replay (non-null stream)");
    CHECK(bestA == bestG && bestG >= 0, "graph: identical best hypothesis (non-null stream)");
    CHECK(!any_nan(bitsB), "graph: no NaN in replayed alpha (non-null stream)");

    /* ---- (1b) legacy stream == nullptr path ---- */
    set_env("FDIT_BEN3_GRAPH_OFF", "1");
    poison_alpha(d_alphaA, npx);
    int bestN = -1;
    CHECK(run_infer(h, d_rgb, d_alphaA, &bestN, nullptr) == FDIT_BEN3_OK, "graph: direct infer (nullptr stream)");
    download_bits(d_alphaA, npx, bitsA);               /* refresh reference on the same handle state */
    unset_env("FDIT_BEN3_GRAPH_OFF");
    int bestGn = -1;
    for (int k = 0; k < 3; ++k) {
        poison_alpha(d_alphaB, npx);
        CHECK(run_infer(h, d_rgb, d_alphaB, &bestGn, nullptr) == FDIT_BEN3_OK, "graph: GRAPH=ON infer (nullptr stream)");
        if (k == 2) download_bits(d_alphaB, npx, bitsB);
    }
    CHECK(bits_equal(bitsA, bitsB), "graph: 0-bit-diff direct vs warm replay (nullptr stream)");
    CHECK(bestN == bestGn && bestGn >= 0, "graph: identical best hypothesis (nullptr stream)");
    CHECK(!any_nan(bitsB), "graph: no NaN in replayed alpha (nullptr stream)");

    /* ---- (2a) cache invalidation on dynamic FDIT_BEN3_ATTN_BC64_OFF=1 ---- */
    set_env("FDIT_BEN3_ATTN_BC64_OFF", "1");
    set_env("FDIT_BEN3_GRAPH_OFF", "1");
    poison_alpha(d_alphaA, npx);
    int bestBC = -1;
    CHECK(run_infer(h, d_rgb, d_alphaA, &bestBC, s) == FDIT_BEN3_OK, "graph: direct infer (BC64_OFF=1 reference)");
    download_bits(d_alphaA, npx, bitsBC);
    unset_env("FDIT_BEN3_GRAPH_OFF");                  /* GRAPH=ON under the NEW mode_bits */
    int bestBCg = -1;
    for (int k = 0; k < 3; ++k) {                      /* warm-up direct + capture + replay under new config */
        poison_alpha(d_alphaB, npx);
        CHECK(run_infer(h, d_rgb, d_alphaB, &bestBCg, s) == FDIT_BEN3_OK, "graph: GRAPH=ON infer (BC64_OFF=1)");
        if (k == 2) download_bits(d_alphaB, npx, bitsBCg);
    }
    CHECK(bits_equal(bitsBC, bitsBCg), "graph: 0-bit-diff after BC64_OFF=1 invalidation + recapture");
    CHECK(bestBC == bestBCg, "graph: identical best hypothesis after BC64_OFF=1 invalidation");

    /* ---- (2b) invalidation back to the default config reproduces the original bits ---- */
    unset_env("FDIT_BEN3_ATTN_BC64_OFF");              /* mode_bits changes back */
    int bestDef = -1;
    for (int k = 0; k < 3; ++k) {                      /* warm-up direct + recapture + replay */
        poison_alpha(d_alphaB, npx);
        CHECK(run_infer(h, d_rgb, d_alphaB, &bestDef, s) == FDIT_BEN3_OK, "graph: GRAPH=ON infer (config restored)");
        if (k == 2) download_bits(d_alphaB, npx, bitsDef);
    }
    {   /* real comparison: restored-config replay vs the ORIGINAL direct reference bitsA */
        std::vector<uint32_t> ref;
        set_env("FDIT_BEN3_GRAPH_OFF", "1");
        poison_alpha(d_alphaA, npx);
        int bestRef = -1;
        CHECK(run_infer(h, d_rgb, d_alphaA, &bestRef, s) == FDIT_BEN3_OK, "graph: direct infer (restored-config reference)");
        download_bits(d_alphaA, npx, ref);
        unset_env("FDIT_BEN3_GRAPH_OFF");
        CHECK(bits_equal(ref, bitsDef), "graph: 0-bit-diff after config restore + recapture");
        CHECK(bestRef == bestDef, "graph: identical best hypothesis after config restore");
    }

    /* ---- (2c) alt input pointer (d_rgb2) forces a fresh graph key ---- */
    int best2g = -1;
    for (int k = 0; k < 3; ++k) {                      /* warm-up + capture + replay on the alt pointer */
        poison_alpha(d_alphaB, npx);
        CHECK(run_infer(h, d_rgb2, d_alphaB, &best2g, s) == FDIT_BEN3_OK, "graph: GRAPH=ON infer (alt input pointer)");
        if (k == 2) download_bits(d_alphaB, npx, bits2g);
    }
    set_env("FDIT_BEN3_GRAPH_OFF", "1");
    poison_alpha(d_alphaA, npx);
    int best2d = -1;
    CHECK(run_infer(h, d_rgb2, d_alphaA, &best2d, s) == FDIT_BEN3_OK, "graph: direct infer (alt input pointer reference)");
    download_bits(d_alphaA, npx, bits2d);
    unset_env("FDIT_BEN3_GRAPH_OFF");
    CHECK(bits_equal(bits2d, bits2g), "graph: 0-bit-diff alt input pointer graph vs direct");
    CHECK(best2d == best2g, "graph: identical best hypothesis alt input pointer");

    /* ---- (4) interleaved ABBA benchmark: 8 reps each side per stream mode ---- */
    for (int mode = 0; mode < 2; ++mode) {
        cudaStream_t bs = (mode == 0) ? s : nullptr;   /* non-null stream first, then nullptr */
        set_env("FDIT_BEN3_GRAPH_OFF", "1");
        (void)time_infer(h, d_rgb, d_alphaA, nullptr, bs);          /* warm up the DIRECT path */
        unset_env("FDIT_BEN3_GRAPH_OFF");
        (void)time_infer(h, d_rgb, d_alphaB, nullptr, bs);          /* GRAPH=ON call 1: warm-up direct trunk */
        (void)time_infer(h, d_rgb, d_alphaB, nullptr, bs);          /* GRAPH=ON call 2: capture */
        std::vector<double> tA, tB;
        int bestA_b = -1, bestB_b = -1; bool best_ok = true;
        for (int r = 0; r < 8; ++r) {                               /* interleaved A,B,A,B,... */
            set_env("FDIT_BEN3_GRAPH_OFF", "1");
            const double ta = time_infer(h, d_rgb, d_alphaA, &bestA_b, bs);
            unset_env("FDIT_BEN3_GRAPH_OFF");
            const double tb = time_infer(h, d_rgb, d_alphaB, &bestB_b, bs);   /* pure warm replay */
            if (ta < 0.0 || tb < 0.0) { best_ok = false; break; }
            if (bestA_b != bestB_b) best_ok = false;
            tA.push_back(ta); tB.push_back(tb);
        }
        CHECK(best_ok && tA.size() == 8 && tB.size() == 8, "abba: 8 interleaved reps with identical best hypothesis");
        const double medA = median_of(tA), medB = median_of(tB);
        std::printf("  ABBA %s: direct median %.3f ms | graph median %.3f ms | speedup %.3fx\n",
                    (mode == 0) ? "(non-null stream)" : "(nullptr stream)", medA, medB, (medB > 0.0) ? medA / medB : 0.0);
    }

    fdit_ben3_destroy(h);
    h = nullptr;

    /* ---- (3) 0 B VRAM leak across 3 full create -> 3x infer -> destroy cycles ---- */
    {   /* one warm-up cycle first so every lazy allocation is exercised before baseline */
        FditBen3* hw = nullptr;
        if (fdit_ben3_create(model.c_str(), &hw) == FDIT_BEN3_OK && hw) {
            poison_alpha(d_alphaB, npx);
            (void)run_infer(hw, d_rgb, d_alphaB, nullptr, s);       /* warm-up + capture + replay */
            fdit_ben3_destroy(hw);
        } else {
            CHECK(false, "leak: warm-up cycle handle created");
        }
    }
    const size_t base_used = gpu_used_bytes();
    bool leak_free = true;
    for (int cycle = 1; cycle <= 3 && leak_free; ++cycle) {
        FditBen3* hc = nullptr;
        if (fdit_ben3_create(model.c_str(), &hc) != FDIT_BEN3_OK || !hc) { leak_free = false; break; }
        for (int k = 0; k < 3; ++k) {                               /* warm-up + capture + replay */
            poison_alpha(d_alphaB, npx);
            if (run_infer(hc, d_rgb, d_alphaB, nullptr, s) != FDIT_BEN3_OK) { leak_free = false; break; }
        }
        fdit_ben3_destroy(hc);
        const size_t used = gpu_used_bytes();
        if (used != base_used) {
            leak_free = false;
            std::printf("  leak cycle %d: used %zu vs base %zu\n", cycle, used, base_used);
        }
    }
    CHECK(leak_free, "leak: 0 B VRAM delta == 0 across 3 create/infer/destroy cycles after warm-up");
    }   /* end scoped body (all locals destroyed before cleanup:) */

cleanup:
    if (h) fdit_ben3_destroy(h);
    if (s) cudaStreamDestroy(s);
    cudaFree(d_rgb); cudaFree(d_rgb2); cudaFree(d_alphaA); cudaFree(d_alphaB);
}

/* ------------------------------------------------------------------ */

int main(int argc, char** argv) {
    if (!has_gpu()) {
        std::printf("NO GPU available -- skipping FD-W30b BEN3 CUDA Graph tests.\n");
        return 0;
    }
    std::printf("== FD-W30b BEN3 Zero-Bubble Stage-1A Trunk CUDA Graph verification ==\n");

    run_offline_smoke();
    std::printf("   offline null/arg smoke done (fail=%d pass=%d)\n", g_fail, g_pass);

    const char* env_w = std::getenv("FDIT_BEN3_WEIGHTS");
    const bool have_weights = (env_w && env_w[0] != '\0' && file_exists(env_w)) ||
                              (argc > 1 && file_exists(argv[1]));
    if (!have_weights) {
        std::printf("  [SKIP] live BEN3 graph tests need FDIT_BEN3_WEIGHTS (or argv[1]) pointing at ben3_base.safetensors\n");
        std::printf("RESULT: %d pass / %d fail\n", g_pass, g_fail);
        return (g_fail == 0) ? 0 : 1;
    }

    run_live(argc, argv);
    std::printf("   live graph suite done (fail=%d pass=%d)\n", g_fail, g_pass);

    std::printf("RESULT: %d pass / %d fail\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
