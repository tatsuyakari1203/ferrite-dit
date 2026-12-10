/* fdit_vae_p5_despike_quant_sol.cpp — Wave FD-W32h standalone verification +
 * 26MP palindromic ABBA benchmark for the Speed-of-Light P5 despike
 * (FDIT_DESPIKE_STAGE0_V4) and TPDF U8 quantizer SoL paths against the
 * VERBATIM legacy kernels selected by FDIT_VAE_P5_LEGACY == "1" (re-read via
 * std::getenv on EVERY API call, never cached in a static bool).
 *
 * Coverage: SoL vs LEGACY parity for fdit_vae_despike_rgb_f32 across shapes
 * {333x217, 1920x1080, 127x63, 640x480} x input_is_linear {0,1} x in-place /
 * out-of-place on a synthetic image with smooth gradients, a vivid 5x5 accent
 * patch (must be preserved!), isolated 1-px emerald fireflies, 2-px pairs and
 * 3x3 chroma clumps: max_abs <= 1e-4 (linear=1 <= 5e-5), cos >= 0.999999,
 * replaced_count within 2 (exact on linear=1), 0 NaNs, uint32 bit-exact
 * determinism across 2 SoL runs, and CUDA-Graph capture + 3x poisoned replay
 * (0-bit-diff). Quantizer parity across {333x217 odd fallback, 1920x1080 fast
 * path, 64x64 non-zero offsets} x ALL 3 dither modes x linear {0,1}:
 * max_abs_u8 <= 1 (0-bit-diff when linear=0 for NONE and TPDF_PHILOX),
 * determinism, graph capture + 3x poisoned replay. Plus a 3-cycle 0 B VRAM
 * leak audit (warm-up first) covering STAGE0_V4 with preallocated d_ws and
 * quantize_tpdf, and a true palindromic ABBA (A-B-B-A x2, both paths warmed
 * up first) benchmark at 26MP (6240x4160).
 *
 * CUDA test hygiene: host vectors are NEVER passed to kernels directly
 * (always cudaMalloc + cudaMemcpyHostToDevice), every cudaMemcpy byte count
 * is multiplied by sizeof(T), device output buffers are poisoned before EVERY
 * run (0x7FC00000 for f32, 0xA5 for u8), cudaMemGetInfo deltas are asserted
 * only after a warm-up cycle across 3 repeated cycles with non-null &total,
 * and NaN checks use std::isnan with uint32_t bit comparison (never x != NAN).
 */

#include "fdit_optical_v4.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (cond) { ++g_pass; } \
    else { ++g_fail; std::printf("FAIL: %s (line %d)\n", (msg), __LINE__); } \
} while (0)

static int report() {
    std::printf("vae_p5_despike_quant_sol: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}

/* ---- legacy toggle helper (the API reads getenv on EVERY call) ---- */
static void set_legacy(bool on) {
#ifdef _WIN32
    _putenv_s("FDIT_VAE_P5_LEGACY", on ? "1" : "0");
#else
    ::setenv("FDIT_VAE_P5_LEGACY", on ? "1" : "0", 1);
#endif
}

/* ---- deterministic RNG ---- */
static uint32_t lcg(uint32_t& s) { s = s * 1664525u + 1013904223u; return s; }
static float frand(uint32_t& s) { return double(lcg(s) >> 8) / double(1u << 24); } /* [0,1) */

struct Firefly { int x, y; };

static float p5_clamp_host(float v) { return std::min(std::max(v, 0.0f), 1.0f); }

/* Synthetic image: smooth sinusoidal gradients + vivid 5x5 accent patch +
 * isolated 1-px emerald fireflies + 2-px emerald pairs + 3x3 chroma clumps. */
static void make_image(int W, int H, std::vector<float>& img,
                       std::vector<Firefly>& fires, int& acx, int& acy) {
    const size_t np = static_cast<size_t>(W) * static_cast<size_t>(H);
    img.assign(np * 3u, 0.0f);
    fires.clear();
    uint32_t s = 0x9E3779B9u;

    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const size_t i = (static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)) * 3u;
            img[i + 0u] = 0.5f + 0.35f * std::sin(0.011f * static_cast<float>(x) + 0.004f * static_cast<float>(y));
            img[i + 1u] = 0.5f + 0.35f * std::cos(0.007f * static_cast<float>(y) - 0.003f * static_cast<float>(x));
            img[i + 2u] = 0.5f + 0.35f * std::sin(0.005f * static_cast<float>(x + y));
        }
    }

    /* Vivid 5x5 accent patch (uniform saturated chroma => accent guard keeps it). */
    acx = W / 3; acy = H / 3;
    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            const int x = acx + dx, y = acy + dy;
            if (x < 0 || x >= W || y < 0 || y >= H) continue;
            const size_t i = (static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)) * 3u;
            img[i + 0u] = 1.0f; img[i + 1u] = 0.15f; img[i + 2u] = 0.8f;
        }
    }

    auto near_accent = [&](int x, int y) -> bool {
        return std::abs(x - acx) <= 4 && std::abs(y - acy) <= 4;
    };

    /* Isolated 1-px emerald fireflies (dG >> 0 and dR << 0 vs neutral neighbors). */
    for (int k = 0; k < 8 && fires.size() < 8; ++k) {
        int fx = 4 + static_cast<int>(lcg(s) % static_cast<uint32_t>(std::max(W - 8, 1)));
        int fy = 4 + static_cast<int>(lcg(s) % static_cast<uint32_t>(std::max(H - 8, 1)));
        fx = std::min(fx, W - 5); fy = std::min(fy, H - 5);
        if (near_accent(fx, fy)) continue;
        bool clash = false;
        for (const Firefly& f : fires) {
            if (std::abs(f.x - fx) <= 2 && std::abs(f.y - fy) <= 2) clash = true;
        }
        if (clash) continue;
        fires.push_back({fx, fy});
        const size_t i = (static_cast<size_t>(fy) * static_cast<size_t>(W) + static_cast<size_t>(fx)) * 3u;
        img[i + 0u] = 0.04f; img[i + 1u] = 0.96f; img[i + 2u] = 0.12f;
    }

    /* Two adjacent emerald-ish pixels (2-px pair cleanup path). */
    for (int k = 0; k < 3; ++k) {
        int px = 6 + static_cast<int>(lcg(s) % static_cast<uint32_t>(std::max(W - 12, 1)));
        int py = 6 + static_cast<int>(lcg(s) % static_cast<uint32_t>(std::max(H - 12, 1)));
        px = std::min(px, W - 8); py = std::min(py, H - 8);
        if (near_accent(px, py) || near_accent(px + 1, py)) continue;
        for (int q = 0; q < 2; ++q) {
            const size_t i = (static_cast<size_t>(py) * static_cast<size_t>(W) + static_cast<size_t>(px + q)) * 3u;
            img[i + 0u] = std::max(img[i + 0u] - 0.18f, 0.0f);
            img[i + 1u] = std::min(img[i + 1u] + 0.30f, 1.0f);
            img[i + 2u] = std::max(img[i + 2u] - 0.10f, 0.0f);
        }
    }

    /* Two 3x3 chroma clumps with per-pixel noise (median-flaggable structure). */
    for (int k = 0; k < 2; ++k) {
        int cx0 = 8 + static_cast<int>(lcg(s) % static_cast<uint32_t>(std::max(W - 16, 1)));
        int cy0 = 8 + static_cast<int>(lcg(s) % static_cast<uint32_t>(std::max(H - 16, 1)));
        cx0 = std::min(cx0, W - 10); cy0 = std::min(cy0, H - 10);
        if (near_accent(cx0, cy0)) continue;
        for (int dy = 0; dy < 3; ++dy) {
            for (int dx = 0; dx < 3; ++dx) {
                const size_t i = (static_cast<size_t>(cy0 + dy) * static_cast<size_t>(W) + static_cast<size_t>(cx0 + dx)) * 3u;
                img[i + 0u] = p5_clamp_host(img[i + 0u] - 0.10f + 0.03f * frand(s));
                img[i + 1u] = p5_clamp_host(img[i + 1u] + 0.14f + 0.03f * frand(s));
                img[i + 2u] = p5_clamp_host(img[i + 2u] + 0.10f + 0.03f * frand(s));
            }
        }
    }
}

/* ---- parity helpers ---- */
static double cos_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
    }
    if (na == 0.0 || nb == 0.0) return 1.0;
    return dot / std::sqrt(na * nb);
}

static bool any_nan(const std::vector<float>& v) {
    for (float f : v) if (std::isnan(f)) return true;
    return false;
}

static void poison_f32(void* d, size_t n_floats) {
    /* CUDA 13 has no cudaMemsetD32; poison via an H2D copy of the 0x7FC00000
     * NaN bit pattern (explicit sizeof(float) byte count). */
    static std::vector<float> pat;
    if (pat.size() < n_floats) {
        pat.assign(n_floats, 0.0f);
        const uint32_t bits = 0x7FC00000u;
        for (float& f : pat) std::memcpy(&f, &bits, sizeof(float));
    }
    CHECK(cudaMemcpy(d, pat.data(), n_floats * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "poison f32");
}

static void poison_u8(void* d, size_t n_bytes) {
    CHECK(cudaMemset(d, 0xA5, n_bytes) == cudaSuccess, "poison u8");
}

/* ============================================================================
 * Despike parity: SoL vs LEGACY for FDIT_DESPIKE_STAGE0_V4.
 * ==========================================================================*/
static void despike_case(int W, int H, int lin, bool in_place) {
    const size_t np = static_cast<size_t>(W) * static_cast<size_t>(H);
    const size_t rgb_bytes = np * 3u * sizeof(float);
    const size_t ws_bytes = fdit_vae_despike_ws_bytes(W, H, FDIT_DESPIKE_STAGE0_V4);
    CHECK(ws_bytes > 0u, "ws_bytes > 0");

    std::vector<float> img;
    std::vector<Firefly> fires;
    int acx = 0, acy = 0;
    make_image(W, H, img, fires, acx, acy);

    float *d_in = nullptr, *dA = nullptr, *dB = nullptr, *dC = nullptr;
    void* d_ws = nullptr;
    CHECK(cudaMalloc(reinterpret_cast<void**>(&d_in), rgb_bytes) == cudaSuccess, "malloc d_in");
    CHECK(cudaMalloc(reinterpret_cast<void**>(&dA), rgb_bytes) == cudaSuccess, "malloc dA");
    CHECK(cudaMalloc(reinterpret_cast<void**>(&dB), rgb_bytes) == cudaSuccess, "malloc dB");
    CHECK(cudaMalloc(reinterpret_cast<void**>(&dC), rgb_bytes) == cudaSuccess, "malloc dC");
    CHECK(cudaMalloc(&d_ws, ws_bytes) == cudaSuccess, "malloc d_ws");
    CHECK(cudaMemcpy(d_in, img.data(), rgb_bytes, cudaMemcpyHostToDevice) == cudaSuccess, "H2D d_in");

    FditVaeDespikeConfig cfg{};
    fdit_vae_despike_default_config(&cfg);
    cfg.mode = FDIT_DESPIKE_STAGE0_V4;
    cfg.input_is_linear = lin;

    /* In-place runs need the source staged into the very buffer they write. */
    float* srcA = d_in; float* dstA = dA;
    float* srcB = d_in; float* dstB = dB;
    float* srcC = d_in; float* dstC = dC;
    if (in_place) {
        CHECK(cudaMemcpy(dA, img.data(), rgb_bytes, cudaMemcpyHostToDevice) == cudaSuccess, "H2D dA");
        CHECK(cudaMemcpy(dB, img.data(), rgb_bytes, cudaMemcpyHostToDevice) == cudaSuccess, "H2D dB");
        CHECK(cudaMemcpy(dC, img.data(), rgb_bytes, cudaMemcpyHostToDevice) == cudaSuccess, "H2D dC");
        srcA = dA; dstA = dA; srcB = dB; dstB = dB; srcC = dC; dstC = dC;
    }

    uint64_t cntA = ~0ull, cntB = ~0ull;

    /* LEGACY run -> dA (poisoned first). */
    poison_f32(dstA, np * 3u);
    if (in_place) {
        /* srcA == dstA == dA: restore the pristine input after poisoning so the
         * in-place run operates on img rather than NaN poison. */
        CHECK(cudaMemcpy(dA, img.data(), rgb_bytes, cudaMemcpyHostToDevice) == cudaSuccess,
              "re-H2D legacy in-place");
    }
    set_legacy(true);
    int rcA = fdit_vae_despike_rgb_f32(srcA, dstA, W, H, &cfg, d_ws, ws_bytes, &cntA, nullptr);
    set_legacy(false);
    CHECK(rcA == FDIT_OPT_OK, "legacy despike rc");

    /* SoL run -> dB (poisoned first). */
    poison_f32(dstB, np * 3u);
    if (in_place) {
        /* srcB == dstB == dB: restore the pristine input after poisoning. */
        CHECK(cudaMemcpy(dB, img.data(), rgb_bytes, cudaMemcpyHostToDevice) == cudaSuccess,
              "re-H2D sol in-place");
    }
    int rcB = fdit_vae_despike_rgb_f32(srcB, dstB, W, H, &cfg, d_ws, ws_bytes, &cntB, nullptr);
    CHECK(rcB == FDIT_OPT_OK, "sol despike rc");

    std::vector<float> outA(np * 3u), outB(np * 3u);
    CHECK(cudaMemcpy(outA.data(), dstA, rgb_bytes, cudaMemcpyDeviceToHost) == cudaSuccess, "D2H outA");
    CHECK(cudaMemcpy(outB.data(), dstB, rgb_bytes, cudaMemcpyDeviceToHost) == cudaSuccess, "D2H outB");

    CHECK(!any_nan(outB), "no NaN in SoL output");
    CHECK(!any_nan(outA), "no NaN in legacy output");

    double max_abs = 0.0;
    for (size_t i = 0; i < np * 3u; ++i) max_abs = std::max(max_abs, double(std::fabs(outA[i] - outB[i])));
    const double bound = (lin != 0) ? 5e-5 : 1e-4;
    CHECK(max_abs <= bound, "despike max_abs bound");
    CHECK(cos_sim(outA, outB) >= 0.999999, "despike cos >= 0.999999");

    /* replaced_count parity: exact on linear=1, within 2 otherwise; fireflies caught. */
    if (lin != 0) CHECK(cntA == cntB, "replaced_count exact on linear=1");
    else CHECK(cntA <= cntB + 2ull && cntB <= cntA + 2ull, "replaced_count within 2");
    CHECK(cntB > 0ull, "fireflies actually despiked");

    /* Vivid 5x5 accent patch preserved by the SoL path. */
    double patch_max = 0.0;
    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            const int x = acx + dx, y = acy + dy;
            if (x < 0 || x >= W || y < 0 || y >= H) continue;
            const size_t i = (static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)) * 3u;
            for (int c = 0; c < 3; ++c) patch_max = std::max(patch_max, double(std::fabs(outB[i + c] - img[i + c])));
        }
    }
    CHECK(patch_max <= 1e-4, "5x5 accent patch preserved");

    /* Isolated emerald fireflies removed by the SoL path. */
    for (const Firefly& f : fires) {
        const size_t i = (static_cast<size_t>(f.y) * static_cast<size_t>(W) + static_cast<size_t>(f.x)) * 3u;
        double dmax = 0.0;
        for (int c = 0; c < 3; ++c) dmax = std::max(dmax, double(std::fabs(outB[i + c] - img[i + c])));
        CHECK(dmax > 0.05, "emerald firefly removed");
    }

    /* 0-bit-diff determinism across 2 SoL runs (uint32 bit comparison). */
    poison_f32(dstB, np * 3u);
    if (in_place) {
        CHECK(cudaMemcpy(dB, img.data(), rgb_bytes, cudaMemcpyHostToDevice) == cudaSuccess, "re-H2D dB");
    }
    int rcD = fdit_vae_despike_rgb_f32(srcB, dstB, W, H, &cfg, d_ws, ws_bytes, nullptr, nullptr);
    CHECK(rcD == FDIT_OPT_OK, "determinism rerun rc");
    std::vector<float> outB2(np * 3u);
    CHECK(cudaMemcpy(outB2.data(), dstB, rgb_bytes, cudaMemcpyDeviceToHost) == cudaSuccess, "D2H outB2");
    CHECK(std::memcmp(outB.data(), outB2.data(), rgb_bytes) == 0, "SoL 0-bit-diff determinism");

    /* CUDA-Graph capture + 3x poisoned replay (0-bit-diff across replays). */
    cudaStream_t cap = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CHECK(cudaStreamCreate(&cap) == cudaSuccess, "create capture stream");
    CHECK(cudaStreamBeginCapture(cap, cudaStreamCaptureModeGlobal) == cudaSuccess, "begin capture");
    int rcG = fdit_vae_despike_rgb_f32(srcC, dstC, W, H, &cfg, d_ws, ws_bytes, nullptr, cap);
    CHECK(rcG == FDIT_OPT_OK, "capture despike rc");
    CHECK(cudaStreamEndCapture(cap, &graph) == cudaSuccess, "end capture");
    CHECK(graph != nullptr, "graph captured");
    CHECK(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess, "instantiate graph");

    std::vector<float> prev(np * 3u);
    bool first = true;
    for (int k = 0; k < 3; ++k) {
        poison_f32(dstC, np * 3u);
        if (in_place) {
            /* srcC == dstC == dC: restore the pristine input after poisoning so the
             * graph does not read NaN poison as its source image. */
            CHECK(cudaMemcpy(dC, img.data(), rgb_bytes, cudaMemcpyHostToDevice) == cudaSuccess,
                  "re-H2D graph in-place");
        }
        CHECK(cudaGraphLaunch(exec, cap) == cudaSuccess, "graph launch");
        CHECK(cudaStreamSynchronize(cap) == cudaSuccess, "graph sync");
        std::vector<float> outG(np * 3u);
        CHECK(cudaMemcpy(outG.data(), dstC, rgb_bytes, cudaMemcpyDeviceToHost) == cudaSuccess, "D2H graph");
        if (!first) CHECK(std::memcmp(prev.data(), outG.data(), rgb_bytes) == 0, "graph replay 0-bit-diff");
        else CHECK(std::memcmp(outB.data(), outG.data(), rgb_bytes) == 0, "graph result == eager SoL result");
        prev.swap(outG);
        first = false;
    }

    CHECK(cudaGraphExecDestroy(exec) == cudaSuccess, "destroy exec");
    CHECK(cudaGraphDestroy(graph) == cudaSuccess, "destroy graph");
    CHECK(cudaStreamDestroy(cap) == cudaSuccess, "destroy stream");
    CHECK(cudaFree(d_in) == cudaSuccess && cudaFree(dA) == cudaSuccess &&
          cudaFree(dB) == cudaSuccess && cudaFree(dC) == cudaSuccess &&
          cudaFree(d_ws) == cudaSuccess, "free despike bufs");
}

/* ============================================================================
 * Quantizer parity: SoL vs LEGACY for fdit_quantize_rgb_f32_to_u8_tpdf.
 * ==========================================================================*/
static void quant_case(int W, int H, int lin, int xoff, int yoff, int mode) {
    const size_t np = static_cast<size_t>(W) * static_cast<size_t>(H);
    const size_t in_bytes = np * 3u * sizeof(float);
    const size_t out_bytes = np * 3u * sizeof(uint8_t);

    std::vector<float> img;
    std::vector<Firefly> fires;
    int acx = 0, acy = 0;
    make_image(W, H, img, fires, acx, acy);

    float* d_in = nullptr;
    uint8_t *dA = nullptr, *dB = nullptr, *dC = nullptr;
    CHECK(cudaMalloc(reinterpret_cast<void**>(&d_in), in_bytes) == cudaSuccess, "q malloc d_in");
    CHECK(cudaMalloc(reinterpret_cast<void**>(&dA), out_bytes) == cudaSuccess, "q malloc dA");
    CHECK(cudaMalloc(reinterpret_cast<void**>(&dB), out_bytes) == cudaSuccess, "q malloc dB");
    CHECK(cudaMalloc(reinterpret_cast<void**>(&dC), out_bytes) == cudaSuccess, "q malloc dC");
    CHECK(cudaMemcpy(d_in, img.data(), in_bytes, cudaMemcpyHostToDevice) == cudaSuccess, "q H2D d_in");

    const uint32_t seed = 0xC0FFEEu;

    poison_u8(dA, out_bytes);
    set_legacy(true);
    int rcA = fdit_quantize_rgb_f32_to_u8_tpdf(d_in, dA, W, H, lin, xoff, yoff, seed, mode, nullptr);
    set_legacy(false);
    CHECK(rcA == FDIT_OPT_OK, "legacy quant rc");

    poison_u8(dB, out_bytes);
    int rcB = fdit_quantize_rgb_f32_to_u8_tpdf(d_in, dB, W, H, lin, xoff, yoff, seed, mode, nullptr);
    CHECK(rcB == FDIT_OPT_OK, "sol quant rc");

    std::vector<uint8_t> outA(out_bytes), outB(out_bytes);
    CHECK(cudaMemcpy(outA.data(), dA, out_bytes, cudaMemcpyDeviceToHost) == cudaSuccess, "q D2H outA");
    CHECK(cudaMemcpy(outB.data(), dB, out_bytes, cudaMemcpyDeviceToHost) == cudaSuccess, "q D2H outB");

    int max_abs_u8 = 0;
    for (size_t i = 0; i < out_bytes; ++i) {
        max_abs_u8 = std::max(max_abs_u8, static_cast<int>(std::abs(static_cast<int>(outA[i]) - static_cast<int>(outB[i]))));
    }
    CHECK(max_abs_u8 <= 1, "quant max_abs_u8 <= 1");

    /* 0-bit-diff when input_is_linear == 0 for NONE and TPDF_PHILOX. */
    if (lin == 0 && (mode == FDIT_DITHER_NONE || mode == FDIT_DITHER_TPDF_PHILOX)) {
        CHECK(std::memcmp(outA.data(), outB.data(), out_bytes) == 0, "quant 0-bit-diff linear=0");
    }

    /* Determinism across 2 SoL runs (uint32 bit comparison). */
    poison_u8(dB, out_bytes);
    int rcD = fdit_quantize_rgb_f32_to_u8_tpdf(d_in, dB, W, H, lin, xoff, yoff, seed, mode, nullptr);
    CHECK(rcD == FDIT_OPT_OK, "quant determinism rerun rc");
    std::vector<uint8_t> outB2(out_bytes);
    CHECK(cudaMemcpy(outB2.data(), dB, out_bytes, cudaMemcpyDeviceToHost) == cudaSuccess, "q D2H outB2");
    CHECK(std::memcmp(outB.data(), outB2.data(), out_bytes) == 0, "quant 0-bit-diff determinism");

    /* CUDA-Graph capture + 3x poisoned replay (0-bit-diff). */
    cudaStream_t cap = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CHECK(cudaStreamCreate(&cap) == cudaSuccess, "q create capture stream");
    CHECK(cudaStreamBeginCapture(cap, cudaStreamCaptureModeGlobal) == cudaSuccess, "q begin capture");
    int rcG = fdit_quantize_rgb_f32_to_u8_tpdf(d_in, dC, W, H, lin, xoff, yoff, seed, mode, cap);
    CHECK(rcG == FDIT_OPT_OK, "q capture rc");
    CHECK(cudaStreamEndCapture(cap, &graph) == cudaSuccess, "q end capture");
    CHECK(graph != nullptr, "q graph captured");
    CHECK(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess, "q instantiate graph");

    std::vector<uint8_t> prev(out_bytes);
    bool first = true;
    for (int k = 0; k < 3; ++k) {
        poison_u8(dC, out_bytes);
        CHECK(cudaGraphLaunch(exec, cap) == cudaSuccess, "q graph launch");
        CHECK(cudaStreamSynchronize(cap) == cudaSuccess, "q graph sync");
        std::vector<uint8_t> outG(out_bytes);
        CHECK(cudaMemcpy(outG.data(), dC, out_bytes, cudaMemcpyDeviceToHost) == cudaSuccess, "q D2H graph");
        if (!first) CHECK(std::memcmp(prev.data(), outG.data(), out_bytes) == 0, "q graph replay 0-bit-diff");
        else CHECK(std::memcmp(outB.data(), outG.data(), out_bytes) == 0, "q graph result == eager SoL result");
        prev.swap(outG);
        first = false;
    }

    CHECK(cudaGraphExecDestroy(exec) == cudaSuccess, "q destroy exec");
    CHECK(cudaGraphDestroy(graph) == cudaSuccess, "q destroy graph");
    CHECK(cudaStreamDestroy(cap) == cudaSuccess, "q destroy stream");
    CHECK(cudaFree(d_in) == cudaSuccess && cudaFree(dA) == cudaSuccess &&
          cudaFree(dB) == cudaSuccess && cudaFree(dC) == cudaSuccess, "free quant bufs");
}

/* ============================================================================
 * 3-cycle 0 B VRAM leak audit (warm-up first) covering STAGE0_V4 with a
 * preallocated d_ws and quantize_tpdf.
 * ==========================================================================*/
static void vram_audit() {
    const int W = 640, H = 480;
    const size_t np = static_cast<size_t>(W) * static_cast<size_t>(H);
    const size_t rgb_bytes = np * 3u * sizeof(float);
    const size_t ws_bytes = fdit_vae_despike_ws_bytes(W, H, FDIT_DESPIKE_STAGE0_V4);
    const size_t u8_bytes = np * 3u * sizeof(uint8_t);

    std::vector<float> img;
    std::vector<Firefly> fires;
    int acx = 0, acy = 0;
    make_image(W, H, img, fires, acx, acy);

    float *d_in = nullptr, *d_out = nullptr;
    uint8_t* d_u8 = nullptr;
    void* d_ws = nullptr;
    CHECK(cudaMalloc(reinterpret_cast<void**>(&d_in), rgb_bytes) == cudaSuccess, "audit malloc d_in");
    CHECK(cudaMalloc(reinterpret_cast<void**>(&d_out), rgb_bytes) == cudaSuccess, "audit malloc d_out");
    CHECK(cudaMalloc(reinterpret_cast<void**>(&d_u8), u8_bytes) == cudaSuccess, "audit malloc d_u8");
    CHECK(cudaMalloc(&d_ws, ws_bytes) == cudaSuccess, "audit malloc d_ws");
    CHECK(cudaMemcpy(d_in, img.data(), rgb_bytes, cudaMemcpyHostToDevice) == cudaSuccess, "audit H2D");

    FditVaeDespikeConfig cfg{};
    fdit_vae_despike_default_config(&cfg);
    cfg.mode = FDIT_DESPIKE_STAGE0_V4;

    set_legacy(false);
    /* Warm up BOTH paths once before auditing. */
    CHECK(fdit_vae_despike_rgb_f32(d_in, d_out, W, H, &cfg, d_ws, ws_bytes, nullptr, nullptr) == FDIT_OPT_OK, "audit warm despike");
    CHECK(fdit_quantize_rgb_f32_to_u8_tpdf(d_in, d_u8, W, H, 0, 0, 0, 7u, FDIT_DITHER_TPDF_IGN, nullptr) == FDIT_OPT_OK, "audit warm quant");
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "audit warm sync");

    size_t free0 = 0u, total0 = 0u;
    CHECK(cudaMemGetInfo(&free0, &total0) == cudaSuccess, "audit memgetinfo 0");

    for (int c = 0; c < 3; ++c) {
        CHECK(fdit_vae_despike_rgb_f32(d_in, d_out, W, H, &cfg, d_ws, ws_bytes, nullptr, nullptr) == FDIT_OPT_OK, "audit cycle despike");
        CHECK(fdit_quantize_rgb_f32_to_u8_tpdf(d_in, d_u8, W, H, 1, 3, 5, 11u, FDIT_DITHER_TPDF_PHILOX, nullptr) == FDIT_OPT_OK, "audit cycle quant");
        CHECK(cudaDeviceSynchronize() == cudaSuccess, "audit cycle sync");
    }

    size_t free1 = 0u, total1 = 0u;
    CHECK(cudaMemGetInfo(&free1, &total1) == cudaSuccess, "audit memgetinfo 1");
    CHECK(total1 == total0, "audit total VRAM stable");
    CHECK(free1 == free0, "audit 3-cycle delta == 0 B VRAM leak");

    CHECK(cudaFree(d_in) == cudaSuccess && cudaFree(d_out) == cudaSuccess &&
          cudaFree(d_u8) == cudaSuccess && cudaFree(d_ws) == cudaSuccess, "audit free");
}

/* ============================================================================
 * True palindromic ABBA benchmark at 26MP (6240x4160): A-B-B-A x2 with both
 * paths warmed up first. A = LEGACY, B = SoL.
 * ==========================================================================*/
static void abba_bench_26mp() {
    const int W = 6240, H = 4160;
    const size_t np = static_cast<size_t>(W) * static_cast<size_t>(H);
    const size_t rgb_bytes = np * 3u * sizeof(float);
    const size_t ws_bytes = fdit_vae_despike_ws_bytes(W, H, FDIT_DESPIKE_STAGE0_V4);
    const size_t u8_bytes = np * 3u * sizeof(uint8_t);

    std::vector<float> img(np * 3u);
    for (size_t y = 0; y < static_cast<size_t>(H); ++y) {
        for (size_t x = 0; x < static_cast<size_t>(W); ++x) {
            const size_t i = (y * static_cast<size_t>(W) + x) * 3u;
            img[i + 0u] = 0.5f + 0.35f * std::sin(0.011f * static_cast<float>(x) + 0.004f * static_cast<float>(y));
            img[i + 1u] = 0.5f + 0.35f * std::cos(0.007f * static_cast<float>(y) - 0.003f * static_cast<float>(x));
            img[i + 2u] = 0.5f + 0.35f * std::sin(0.005f * static_cast<float>(x + y));
        }
    }

    float *d_in = nullptr, *d_out = nullptr;
    uint8_t* d_u8 = nullptr;
    void* d_ws = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&d_in), rgb_bytes) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&d_out), rgb_bytes) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&d_u8), u8_bytes) != cudaSuccess ||
        cudaMalloc(&d_ws, ws_bytes) != cudaSuccess ||
        cudaMemcpy(d_in, img.data(), rgb_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        std::printf("SKIP abba bench alloc\n");
        if (d_in) cudaFree(d_in);
        if (d_out) cudaFree(d_out);
        if (d_u8) cudaFree(d_u8);
        if (d_ws) cudaFree(d_ws);
        return;
    }

    FditVaeDespikeConfig cfg{};
    fdit_vae_despike_default_config(&cfg);
    cfg.mode = FDIT_DESPIKE_STAGE0_V4;

    auto time_despike = [&](bool legacy, int lin) -> double {
        cfg.input_is_linear = lin;
        set_legacy(legacy);
        const auto t0 = std::chrono::steady_clock::now();
        const int rc = fdit_vae_despike_rgb_f32(d_in, d_out, W, H, &cfg, d_ws, ws_bytes, nullptr, nullptr);
        CHECK(rc == FDIT_OPT_OK, "abba despike rc");
        CHECK(cudaDeviceSynchronize() == cudaSuccess, "abba despike sync");
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };
    auto time_quant = [&](bool legacy, int lin, int mode) -> double {
        set_legacy(legacy);
        const auto t0 = std::chrono::steady_clock::now();
        const int rc = fdit_quantize_rgb_f32_to_u8_tpdf(d_in, d_u8, W, H, lin, 0, 0, 0xBEEFu, mode, nullptr);
        CHECK(rc == FDIT_OPT_OK, "abba quant rc");
        CHECK(cudaDeviceSynchronize() == cudaSuccess, "abba quant sync");
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };

    /* Warm up BOTH paths first. */
    (void)time_despike(true, 0); (void)time_despike(false, 0);
    (void)time_despike(true, 1); (void)time_despike(false, 1);
    (void)time_quant(true, 0, FDIT_DITHER_TPDF_IGN); (void)time_quant(false, 0, FDIT_DITHER_TPDF_IGN);
    (void)time_quant(true, 0, FDIT_DITHER_TPDF_PHILOX); (void)time_quant(false, 0, FDIT_DITHER_TPDF_PHILOX);
    (void)time_quant(true, 1, FDIT_DITHER_TPDF_IGN); (void)time_quant(false, 1, FDIT_DITHER_TPDF_IGN);
    (void)time_quant(true, 1, FDIT_DITHER_TPDF_PHILOX); (void)time_quant(false, 1, FDIT_DITHER_TPDF_PHILOX);

    for (int rep = 0; rep < 2; ++rep) {
        /* Despike sRGB: A-B-B-A */
        double a1 = time_despike(true, 0), b1 = time_despike(false, 0);
        double b2 = time_despike(false, 0), a2 = time_despike(true, 0);
        double A = 0.5 * (a1 + a2), B = 0.5 * (b1 + b2);
        std::printf("ABBA despike sRGB   rep%d: legacy %8.3f ms | sol %8.3f ms | speedup %.3fx\n", rep, A, B, A / B);
        CHECK(B > 0.0 && A > 0.0, "abba despike sRGB timings positive");

        /* Despike linear: A-B-B-A */
        a1 = time_despike(true, 1); b1 = time_despike(false, 1);
        b2 = time_despike(false, 1); a2 = time_despike(true, 1);
        A = 0.5 * (a1 + a2); B = 0.5 * (b1 + b2);
        std::printf("ABBA despike linear rep%d: legacy %8.3f ms | sol %8.3f ms | speedup %.3fx\n", rep, A, B, A / B);

        /* Quant TPDF_IGN sRGB: A-B-B-A */
        a1 = time_quant(true, 0, FDIT_DITHER_TPDF_IGN); b1 = time_quant(false, 0, FDIT_DITHER_TPDF_IGN);
        b2 = time_quant(false, 0, FDIT_DITHER_TPDF_IGN); a2 = time_quant(true, 0, FDIT_DITHER_TPDF_IGN);
        A = 0.5 * (a1 + a2); B = 0.5 * (b1 + b2);
        std::printf("ABBA quant IGN sRGB rep%d: legacy %8.3f ms | sol %8.3f ms | speedup %.3fx\n", rep, A, B, A / B);

        /* Quant TPDF_PHILOX sRGB: A-B-B-A */
        a1 = time_quant(true, 0, FDIT_DITHER_TPDF_PHILOX); b1 = time_quant(false, 0, FDIT_DITHER_TPDF_PHILOX);
        b2 = time_quant(false, 0, FDIT_DITHER_TPDF_PHILOX); a2 = time_quant(true, 0, FDIT_DITHER_TPDF_PHILOX);
        A = 0.5 * (a1 + a2); B = 0.5 * (b1 + b2);
        std::printf("ABBA quant PHIX sRGB rep%d: legacy %8.3f ms | sol %8.3f ms | speedup %.3fx\n", rep, A, B, A / B);

        /* Quant TPDF_IGN linear: A-B-B-A */
        a1 = time_quant(true, 1, FDIT_DITHER_TPDF_IGN); b1 = time_quant(false, 1, FDIT_DITHER_TPDF_IGN);
        b2 = time_quant(false, 1, FDIT_DITHER_TPDF_IGN); a2 = time_quant(true, 1, FDIT_DITHER_TPDF_IGN);
        A = 0.5 * (a1 + a2); B = 0.5 * (b1 + b2);
        std::printf("ABBA quant IGN lin  rep%d: legacy %8.3f ms | sol %8.3f ms | speedup %.3fx\n", rep, A, B, A / B);

        /* Quant TPDF_PHILOX linear: A-B-B-A */
        a1 = time_quant(true, 1, FDIT_DITHER_TPDF_PHILOX); b1 = time_quant(false, 1, FDIT_DITHER_TPDF_PHILOX);
        b2 = time_quant(false, 1, FDIT_DITHER_TPDF_PHILOX); a2 = time_quant(true, 1, FDIT_DITHER_TPDF_PHILOX);
        A = 0.5 * (a1 + a2); B = 0.5 * (b1 + b2);
        std::printf("ABBA quant PHIX lin rep%d: legacy %8.3f ms | sol %8.3f ms | speedup %.3fx\n", rep, A, B, A / B);
    }

    CHECK(cudaFree(d_in) == cudaSuccess && cudaFree(d_out) == cudaSuccess &&
          cudaFree(d_u8) == cudaSuccess && cudaFree(d_ws) == cudaSuccess, "abba free");
}

int main() {
    /* ---- Despike parity matrix ---- */
    despike_case(333, 217, 0, false);
    despike_case(333, 217, 1, false);
    despike_case(1920, 1080, 0, false);
    despike_case(1920, 1080, 1, false);
    despike_case(127, 63, 0, true);
    despike_case(127, 63, 1, true);
    despike_case(127, 63, 0, false);
    despike_case(127, 63, 1, false);
    despike_case(640, 480, 0, true);
    despike_case(640, 480, 1, true);
    despike_case(640, 480, 0, false);
    despike_case(640, 480, 1, false);

    /* ---- Quantizer parity matrix ---- */
    for (int lin = 0; lin <= 1; ++lin) {
        quant_case(333, 217, lin, 0, 0, FDIT_DITHER_NONE);
        quant_case(333, 217, lin, 0, 0, FDIT_DITHER_TPDF_IGN);
        quant_case(333, 217, lin, 0, 0, FDIT_DITHER_TPDF_PHILOX);
        quant_case(1920, 1080, lin, 0, 0, FDIT_DITHER_NONE);
        quant_case(1920, 1080, lin, 0, 0, FDIT_DITHER_TPDF_IGN);
        quant_case(1920, 1080, lin, 0, 0, FDIT_DITHER_TPDF_PHILOX);
        quant_case(64, 64, lin, 17, 29, FDIT_DITHER_NONE);
        quant_case(64, 64, lin, 17, 29, FDIT_DITHER_TPDF_IGN);
        quant_case(64, 64, lin, 17, 29, FDIT_DITHER_TPDF_PHILOX);
    }

    /* ---- VRAM leak audit + 26MP ABBA benchmark ---- */
    vram_audit();
    abba_bench_26mp();

    return report();
}