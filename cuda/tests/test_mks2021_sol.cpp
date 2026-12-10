/* Ferrite-DiT Wave FD-W31y -- test_mks2021_sol.cpp
 * Standalone C++17 verification + Speed-of-Light suite for the linear-light
 * Magic Kernel Sharp 2021 resampler fdit_resize_mks2021_linear_f32 vs the
 * VERBATIM legacy v4_mks_* kernels selected by FDIT_MKS2021_LEGACY=1 (read on
 * every call, never cached). ZERO private paths: only the two public FDIT_API
 * exports from fdit_optical_v4.h (fdit_resize_mks2021_ws_bytes and
 * fdit_resize_mks2021_linear_f32).
 *
 * Coverage:
 *   - Error handling: NULL in/out, in/out overlap, NaN/Inf/out-of-range ar
 *     params, misaligned (+4B) d_ws, ws too small (need-1), zero dims,
 *     single-pass downscale ratio > 64x, misaligned (+1B) image pointers.
 *   - SoL vs Legacy parity (max_abs <= 2e-6, 0 NaN/Inf, no stale poison
 *     0x7FC00000u) across: constant image (< 1e-6 exact preservation),
 *     saturated neon edges + hard step (ar_strength=1.0, ar_overshoot=0.0,
 *     [0,1] gamut safety since MKS clamps in Oklab, plus a hard grayscale
 *     0.1->0.9 step bounded to [0.1-1e-5, 0.9+1e-5]), downsample 2x
 *     (512x512 -> 256x256), non-integer downsample (640x480 -> 333x251),
 *     extreme downsample (1024x1024 -> 64x64, ratio=16, exercises the
 *     n_taps > 32 vertical fallback AND the > 256 px horizontal __ldg
 *     fallback), upsample 2x (128x128 -> 256x256), upsample 1.5x
 *     (193x127 -> 289x191), identity (128x128 -> 128x128), and the full
 *     ar_strength {0.0, 0.5, 1.0} x ar_overshoot {0.0, 0.014, 0.05} sweep.
 *   - Determinism: repeated SoL calls bitwise identical (uint32 compare).
 *   - CUDA Graph capture + poisoned replays (0x7FC00000u before capture AND
 *     before every replay) bit-exact (0-bit-diff) vs the eager SoL run with
 *     caller-supplied d_ws (capture stays 100% zero-allocation).
 *   - Warm 3-cycle VRAM leak check (cudaMemGetInfo delta == 0 B exactly) with
 *     one warm-up cycle first, caller-supplied d_ws.
 *   - True palindromic ABBA timing (legacy, sol, sol, legacy; one warm-up per
 *     variant; /2.0 averaging) printing legacy_ms, sol_ms and
 *     speedup=legacy/sol on: 26MP -> 4K downsample (6240x4160 -> 3840x2560),
 *     4K -> 26MP upsample (3840x2560 -> 6240x4160) and 26MP -> 2K downsample
 *     (6240x4160 -> 2048x1365).
 *
 * CUDA test hygiene honored throughout: host vectors NEVER reach a kernel
 * directly (always cudaMalloc + cudaMemcpyHostToDevice), every cudaMemcpy byte
 * count is an explicit sizeof(T) product, device output buffers are poisoned
 * (0x7FC00000u float bits) before graph capture AND before every replay, the
 * leak bench warms up once before asserting delta == 0 across 3 repeated
 * cycles, and NaN checks use std::isnan with NaN bits compared via uint32_t
 * (never `x != NAN`).
 */

#include "fdit_optical_v4.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#ifdef _WIN32
  #include <windows.h>
#else
  #include <unistd.h>
#endif

static int g_checks = 0;
static int g_fails = 0;

#define CHECK(cond, msg)                                                        \
    do {                                                                        \
        ++g_checks;                                                             \
        if (!(cond)) { ++g_fails;                                               \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg)); }       \
    } while (0)

#define CU(call)                                                                \
    do {                                                                        \
        const cudaError_t _e = (call);                                          \
        ++g_checks;                                                             \
        if (_e != cudaSuccess) { ++g_fails;                                     \
            std::printf("FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__,           \
                        #call, cudaGetErrorString(_e)); }                       \
    } while (0)

/* ------------------------------------------------------------------ */
/* Helpers                                                             */
/* ------------------------------------------------------------------ */

static void set_legacy(bool on) {
#if defined(_WIN32)
    _putenv_s("FDIT_MKS2021_LEGACY", on ? "1" : "0");
#else
    if (on) ::setenv("FDIT_MKS2021_LEGACY", "1", 1);
    else    ::unsetenv("FDIT_MKS2021_LEGACY");
#endif
}

static uint32_t fbits(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }
static float fnan() { return std::numeric_limits<float>::quiet_NaN(); }
static float finf() { return std::numeric_limits<float>::infinity(); }

static bool bits_eq(const float* A, const float* B, size_t n) {
    for (size_t i = 0; i < n; ++i) if (fbits(A[i]) != fbits(B[i])) return false;
    return true;
}

static void* dev_alloc(size_t bytes) {
    void* p = nullptr;
    if (bytes == 0 || cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
    return p;
}

static size_t gpu_used_bytes() {
    CU(cudaDeviceSynchronize());
    size_t free_b = 0, total_b = 0;
    CU(cudaMemGetInfo(&free_b, &total_b));
    return total_b - free_b;
}

/* Poison buffer uploaded to a device output buffer (explicit sizeof product). */
static void poison_dev(float* dst, size_t n_floats) {
    const std::vector<uint32_t> poison(n_floats, 0x7FC00000u);
    CU(cudaMemcpy(dst, poison.data(), n_floats * sizeof(uint32_t), cudaMemcpyHostToDevice));
}

static int count_poison(const float* v, size_t n) {
    int c = 0;
    for (size_t i = 0; i < n; ++i) if (fbits(v[i]) == 0x7FC00000u) ++c;
    return c;
}

static int count_nonfinite(const float* v, size_t n) {
    int c = 0;
    for (size_t i = 0; i < n; ++i) if (std::isnan(v[i]) || std::isinf(v[i])) ++c;
    return c;
}

/* ------------------------------------------------------------------ */
/* Image generators                                                    */
/* ------------------------------------------------------------------ */

/* Smooth gradient + soft edge bands (exercises the AR guard everywhere). */
static void gen_gradient(std::vector<float>& img, int W, int H) {
    img.assign(static_cast<size_t>(W) * static_cast<size_t>(H) * 3u, 0.0f);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const size_t i = (static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)) * 3u;
            const float u = static_cast<float>(x) / static_cast<float>(W > 1 ? W - 1 : 1);
            const float v = static_cast<float>(y) / static_cast<float>(H > 1 ? H - 1 : 1);
            img[i + 0] = 0.25f + 0.55f * u;
            img[i + 1] = 0.35f + 0.45f * v;
            img[i + 2] = 0.65f - 0.35f * u * v;
            if (std::abs(x - W / 2) < 2 || std::abs(y - H / 3) < 2) {
                img[i + 0] = std::min(img[i + 0] + 0.35f, 1.0f);
                img[i + 1] = std::min(img[i + 1] + 0.25f, 1.0f);
            }
        }
    }
}

/* Two saturated neon plateaus split by a hard vertical step plus a saturated
 * yellow boundary column and deterministic white speckles. */
static void gen_neon_step(std::vector<float>& img, int W, int H) {
    img.assign(static_cast<size_t>(W) * static_cast<size_t>(H) * 3u, 0.0f);
    const float left[3]  = { 1.00f, 0.04f, 0.10f };   /* saturated neon red   */
    const float right[3] = { 0.06f, 0.95f, 1.00f };   /* neon cyan            */
    const float edge[3]  = { 1.00f, 0.92f, 0.15f };   /* saturated yellow rim */
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const size_t i = (static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)) * 3u;
            const bool on_edge = (x == W / 2 || x == W / 2 - 1);
            const bool speck = ((x * 7 + y * 13) % 97) == 0;
            const float* c = on_edge ? edge : ((x < W / 2) ? left : right);
            if (speck && !on_edge) { img[i + 0] = 1.0f; img[i + 1] = 1.0f; img[i + 2] = 1.0f; }
            else { img[i + 0] = c[0]; img[i + 1] = c[1]; img[i + 2] = c[2]; }
        }
    }
}

/* ------------------------------------------------------------------ */
/* a) Error handling                                                   */
/* ------------------------------------------------------------------ */

static void test_errors(cudaStream_t stream) {
    const int W = 64, H = 64, oW = 32, oH = 32;
    const size_t in_n = static_cast<size_t>(W) * static_cast<size_t>(H) * 3u;
    const size_t out_n = static_cast<size_t>(oW) * static_cast<size_t>(oH) * 3u;
    const size_t need = fdit_resize_mks2021_ws_bytes(W, H, oW, oH);
    CHECK(need > 0u, "ws_bytes valid shape");

    float* d_in  = static_cast<float*>(dev_alloc(in_n * sizeof(float)));
    float* d_out = static_cast<float*>(dev_alloc(out_n * sizeof(float)));
    /* Padded alloc so a misaligned (+4B) d_ws pointer still addresses valid memory. */
    uint8_t* d_ws_pad = static_cast<uint8_t*>(dev_alloc(need + 64u));
    CHECK(d_in && d_out && d_ws_pad, "error-test allocs");
    if (!d_in || !d_out || !d_ws_pad) {
        if (d_in) cudaFree(d_in); if (d_out) cudaFree(d_out); if (d_ws_pad) cudaFree(d_ws_pad);
        return;
    }
    const std::vector<float> img(in_n, 0.5f);
    CU(cudaMemcpy(d_in, img.data(), in_n * sizeof(float), cudaMemcpyHostToDevice));

    /* NULL pointers. */
    CHECK(fdit_resize_mks2021_linear_f32(nullptr, W, H, d_out, oW, oH, 0.5f, 0.0f, d_ws_pad, need + 64u, stream) == FDIT_OPT_ERR_ARG, "NULL in");
    CHECK(fdit_resize_mks2021_linear_f32(d_in, W, H, nullptr, oW, oH, 0.5f, 0.0f, d_ws_pad, need + 64u, stream) == FDIT_OPT_ERR_ARG, "NULL out");

    /* In/out overlap. */
    CHECK(fdit_resize_mks2021_linear_f32(d_in, W, H, d_in, oW, oH, 0.5f, 0.0f, d_ws_pad, need + 64u, stream) == FDIT_OPT_ERR_ARG, "in/out overlap");

    /* NaN / Inf / out-of-range ar params. */
    CHECK(fdit_resize_mks2021_linear_f32(d_in, W, H, d_out, oW, oH, fnan(), 0.0f, d_ws_pad, need + 64u, stream) == FDIT_OPT_ERR_ARG, "NaN ar_strength");
    CHECK(fdit_resize_mks2021_linear_f32(d_in, W, H, d_out, oW, oH, 0.5f, finf(), d_ws_pad, need + 64u, stream) == FDIT_OPT_ERR_ARG, "Inf ar_overshoot");
    CHECK(fdit_resize_mks2021_linear_f32(d_in, W, H, d_out, oW, oH, -0.1f, 0.0f, d_ws_pad, need + 64u, stream) == FDIT_OPT_ERR_ARG, "negative ar_strength");
    CHECK(fdit_resize_mks2021_linear_f32(d_in, W, H, d_out, oW, oH, 1.5f, 0.0f, d_ws_pad, need + 64u, stream) == FDIT_OPT_ERR_ARG, "ar_strength > 1");

    /* Misaligned d_ws (+4 bytes into the padded alloc). */
    CHECK(fdit_resize_mks2021_linear_f32(d_in, W, H, d_out, oW, oH, 0.5f, 0.0f, d_ws_pad + 4u, need + 64u - 4u, stream) == FDIT_OPT_ERR_ARG, "misaligned ws");

    /* ws too small (need - 1). */
    CHECK(fdit_resize_mks2021_linear_f32(d_in, W, H, d_out, oW, oH, 0.5f, 0.0f, d_ws_pad, need - 1u, stream) == FDIT_OPT_ERR_ARG, "ws too small");

    /* Invalid dims: zero dims and single-pass downscale ratio > 64x. */
    CHECK(fdit_resize_mks2021_ws_bytes(0, H, oW, oH) == 0u, "zero in_w ws_bytes");
    CHECK(fdit_resize_mks2021_ws_bytes(W, H, 0, oH) == 0u, "zero out_w ws_bytes");
    CHECK(fdit_resize_mks2021_ws_bytes(256, 256, 3, 3) == 0u, "ratio > 64 ws_bytes");
    {
        /* Explicit ratio > 64 rejection through the API (in dims larger than the
         * base buffer; the call is rejected BEFORE any GPU work). */
        const int BW = W * 4 + 1;   /* 257 > 64 * 3 -> single-pass ratio > 64x */
        float* d_big = static_cast<float*>(dev_alloc(static_cast<size_t>(BW) * static_cast<size_t>(H) * 3u * sizeof(float)));
        float* d_tiny = static_cast<float*>(dev_alloc(9u * 9u * 3u * sizeof(float)));
        CHECK(d_big && d_tiny, "ratio>64 allocs");
        if (d_big && d_tiny) {
            const std::vector<float> big_img(static_cast<size_t>(BW) * static_cast<size_t>(H) * 3u, 0.5f);
            CU(cudaMemcpy(d_big, big_img.data(), static_cast<size_t>(BW) * static_cast<size_t>(H) * 3u * sizeof(float), cudaMemcpyHostToDevice));
            CHECK(fdit_resize_mks2021_linear_f32(d_big, BW, H, d_tiny, 3, 3, 0.5f, 0.0f, d_ws_pad, need + 64u, stream) == FDIT_OPT_ERR_ARG, "API ratio > 64");
        }
        if (d_big) cudaFree(d_big);
        if (d_tiny) cudaFree(d_tiny);
    }

    /* Misaligned image pointer (+1 byte). */
    CHECK(fdit_resize_mks2021_linear_f32(reinterpret_cast<const float*>(reinterpret_cast<uintptr_t>(d_in) + 1u),
                                         W, H, d_out, oW, oH, 0.5f, 0.0f, d_ws_pad, need + 64u, stream) == FDIT_OPT_ERR_ARG, "misaligned in ptr");
    CHECK(fdit_resize_mks2021_linear_f32(d_in, W, H, reinterpret_cast<float*>(reinterpret_cast<uintptr_t>(d_out) + 1u),
                                         oW, oH, 0.5f, 0.0f, d_ws_pad, need + 64u, stream) == FDIT_OPT_ERR_ARG, "misaligned out ptr");

    /* ws_bytes determinism: repeated queries return the identical size so a
     * caller-supplied d_ws works for BOTH SoL and FDIT_MKS2021_LEGACY=1. */
    const size_t n1 = fdit_resize_mks2021_ws_bytes(W, H, oW, oH);
    const size_t n2 = fdit_resize_mks2021_ws_bytes(W, H, oW, oH);
    CHECK(n1 == n2 && n1 == need, "ws_bytes deterministic");
    CHECK(fdit_resize_mks2021_ws_bytes(128, 128, 128, 128) == 256u, "identity ws_bytes == 256");

    cudaFree(d_in); cudaFree(d_out); cudaFree(d_ws_pad);
}

/* ------------------------------------------------------------------ */
/* b) SoL vs Legacy parity                                            */
/* ------------------------------------------------------------------ */

static void parity_case(cudaStream_t stream, const char* tag,
                        int W, int H, int oW, int oH,
                        const std::vector<float>& img,
                        float st_, float ov_, bool use_null_ws) {
    const size_t in_n = static_cast<size_t>(W) * static_cast<size_t>(H) * 3u;
    const size_t out_n = static_cast<size_t>(oW) * static_cast<size_t>(oH) * 3u;
    const size_t need = fdit_resize_mks2021_ws_bytes(W, H, oW, oH);
    CHECK(need > 0u, "parity ws_bytes > 0");

    float* d_in = static_cast<float*>(dev_alloc(in_n * sizeof(float)));
    float* d_sol = static_cast<float*>(dev_alloc(out_n * sizeof(float)));
    float* d_leg = static_cast<float*>(dev_alloc(out_n * sizeof(float)));
    uint8_t* d_ws = use_null_ws ? nullptr : static_cast<uint8_t*>(dev_alloc(need));
    CHECK(d_in && d_sol && d_leg && (use_null_ws || d_ws != nullptr), "parity allocs");
    if (!d_in || !d_sol || !d_leg || (!use_null_ws && !d_ws)) {
        if (d_in) cudaFree(d_in); if (d_sol) cudaFree(d_sol); if (d_leg) cudaFree(d_leg); if (d_ws) cudaFree(d_ws);
        return;
    }

    CU(cudaMemcpy(d_in, img.data(), in_n * sizeof(float), cudaMemcpyHostToDevice));
    poison_dev(d_sol, out_n);
    poison_dev(d_leg, out_n);

    set_legacy(false);
    const int rc_sol = fdit_resize_mks2021_linear_f32(d_in, W, H, d_sol, oW, oH, st_, ov_, d_ws, need, stream);
    CU(cudaStreamSynchronize(stream));
    set_legacy(true);
    const int rc_leg = fdit_resize_mks2021_linear_f32(d_in, W, H, d_leg, oW, oH, st_, ov_, d_ws, need, stream);
    CU(cudaStreamSynchronize(stream));
    set_legacy(false);   /* restore default (SoL) state */

    CHECK(rc_sol == FDIT_OPT_OK && rc_leg == FDIT_OPT_OK && rc_sol == rc_leg, "parity rc OK both paths");

    std::vector<float> s(out_n), l(out_n);
    CU(cudaMemcpy(s.data(), d_sol, out_n * sizeof(float), cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(l.data(), d_leg, out_n * sizeof(float), cudaMemcpyDeviceToHost));

    double max_abs = 0.0;
    for (size_t i = 0; i < out_n; ++i) {
        max_abs = std::max(max_abs, std::fabs(static_cast<double>(s[i]) - static_cast<double>(l[i])));
    }
    const int nan_inf = count_nonfinite(s.data(), out_n) + count_nonfinite(l.data(), out_n);
    const int pois_s = count_poison(s.data(), out_n);
    const int pois_l = count_poison(l.data(), out_n);

    CHECK(max_abs <= 2e-6, "parity max_abs <= 2e-6");
    CHECK(nan_inf == 0, "parity zero NaN/Inf");
    CHECK(pois_s == 0 && pois_l == 0, "parity no stale 0x7FC00000 poison");
    std::printf("parity %-30s %4dx%-4d -> %4dx%-4d st=%.2f ov=%.3f max_abs=%.3e%s\n",
                tag, W, H, oW, oH, st_, ov_, max_abs, use_null_ws ? " [null-ws]" : "");

    cudaFree(d_in); cudaFree(d_sol); cudaFree(d_leg); if (d_ws) cudaFree(d_ws);
}

static void test_parity(cudaStream_t stream) {
    /* Constant image: exact preservation (< 1e-6) through the fast path. */
    {
        const int W = 257, H = 193, oW = 129, oH = 97;
        std::vector<float> img(static_cast<size_t>(W) * static_cast<size_t>(H) * 3u, 0.42f);
        parity_case(stream, "constant-0.42", W, H, oW, oH, img, 1.0f, 0.0f, false);

        /* Direct exact-preservation assertion on the SoL output. */
        const size_t in_n = static_cast<size_t>(W) * static_cast<size_t>(H) * 3u;
        const size_t out_n = static_cast<size_t>(oW) * static_cast<size_t>(oH) * 3u;
        const size_t need = fdit_resize_mks2021_ws_bytes(W, H, oW, oH);
        float* d_in = static_cast<float*>(dev_alloc(in_n * sizeof(float)));
        float* d_out = static_cast<float*>(dev_alloc(out_n * sizeof(float)));
        uint8_t* d_ws = static_cast<uint8_t*>(dev_alloc(need));
        CHECK(d_in && d_out && d_ws, "constant allocs");
        if (d_in && d_out && d_ws) {
            CU(cudaMemcpy(d_in, img.data(), in_n * sizeof(float), cudaMemcpyHostToDevice));
            poison_dev(d_out, out_n);
            set_legacy(false);
            CHECK(fdit_resize_mks2021_linear_f32(d_in, W, H, d_out, oW, oH, 1.0f, 0.0f, d_ws, need, stream) == FDIT_OPT_OK, "constant SoL rc");
            CU(cudaStreamSynchronize(stream));
            std::vector<float> out(out_n);
            CU(cudaMemcpy(out.data(), d_out, out_n * sizeof(float), cudaMemcpyDeviceToHost));
            double max_dev = 0.0;
            for (size_t i = 0; i < out_n; ++i) max_dev = std::max(max_dev, std::fabs(static_cast<double>(out[i]) - 0.42));
            CHECK(max_dev < 1e-6, "constant image exact preservation < 1e-6");
            std::printf("constant preservation max_dev=%.3e (< 1e-6)\n", max_dev);
            cudaFree(d_in); cudaFree(d_out); cudaFree(d_ws);
        } else {
            if (d_in) cudaFree(d_in); if (d_out) cudaFree(d_out); if (d_ws) cudaFree(d_ws);
        }
    }

    /* Saturated neon edges + hard step with ar_strength=1.0, ar_overshoot=0.0:
     * zero ringing verified via the local input-envelope check. */
    {
        const int W = 512, H = 384, oW = 257, oH = 193;
        std::vector<float> img;
        gen_neon_step(img, W, H);
        parity_case(stream, "neon-step-ar1-ov0", W, H, oW, oH, img, 1.0f, 0.0f, false);

        const size_t out_n = static_cast<size_t>(oW) * static_cast<size_t>(oH) * 3u;
        const size_t in_n = static_cast<size_t>(W) * static_cast<size_t>(H) * 3u;
        const size_t need = fdit_resize_mks2021_ws_bytes(W, H, oW, oH);
        float* d_in = static_cast<float*>(dev_alloc(in_n * sizeof(float)));
        float* d_out = static_cast<float*>(dev_alloc(out_n * sizeof(float)));
        uint8_t* d_ws = static_cast<uint8_t*>(dev_alloc(need));
        CHECK(d_in && d_out && d_ws, "neon allocs");
        if (d_in && d_out && d_ws) {
            CU(cudaMemcpy(d_in, img.data(), in_n * sizeof(float), cudaMemcpyHostToDevice));
            poison_dev(d_out, out_n);
            set_legacy(false);
            CHECK(fdit_resize_mks2021_linear_f32(d_in, W, H, d_out, oW, oH, 1.0f, 0.0f, d_ws, need, stream) == FDIT_OPT_OK, "neon SoL rc");
            CU(cudaStreamSynchronize(stream));
            std::vector<float> out(out_n);
            CU(cudaMemcpy(out.data(), d_out, out_n * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK(count_nonfinite(out.data(), out_n) == 0, "neon output all finite");
            CHECK(count_poison(out.data(), out_n) == 0, "neon output no poison");
            /* [P1 fix] MKS2021 anti-ringing clamps in OKLAB (L/a/b min-max +
             * gamut-safe projection), NOT in the per-channel RGB box of the
             * input window -- so verify [0,1] gamut safety instead of the RGB
             * envelope (SoL==Legacy is already proven by the parity case). */
            bool gamut_ok = true;
            for (size_t i = 0; i < out_n; ++i) {
                if (!(out[i] >= 0.0f && out[i] <= 1.0f)) { gamut_ok = false; break; }
            }
            CHECK(gamut_ok, "neon output [0,1] gamut safe (Oklab-clamped AR)");
            std::printf("neon-step gamut check: all outputs within [0,1] OK\n");
            cudaFree(d_in); cudaFree(d_out); cudaFree(d_ws);
        } else {
            if (d_in) cudaFree(d_in); if (d_out) cudaFree(d_out); if (d_ws) cudaFree(d_ws);
        }
    }

    /* Hard grayscale 0.1 -> 0.9 step: MKS clamps in Oklab, so every output must
     * stay inside [0.1 - 1e-5, 0.9 + 1e-5] (zero overshoot / zero undershoot). */
    {
        const int W = 512, H = 384, oW = 257, oH = 193;
        std::vector<float> img(static_cast<size_t>(W) * static_cast<size_t>(H) * 3u, 0.0f);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const size_t i = (static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)) * 3u;
                const float v = (x < W / 2) ? 0.1f : 0.9f;   /* hard gray step */
                img[i + 0] = v; img[i + 1] = v; img[i + 2] = v;
            }
        }
        parity_case(stream, "gray-step-ar1-ov0", W, H, oW, oH, img, 1.0f, 0.0f, false);

        const size_t out_n = static_cast<size_t>(oW) * static_cast<size_t>(oH) * 3u;
        const size_t in_n = static_cast<size_t>(W) * static_cast<size_t>(H) * 3u;
        const size_t need = fdit_resize_mks2021_ws_bytes(W, H, oW, oH);
        float* d_in = static_cast<float*>(dev_alloc(in_n * sizeof(float)));
        float* d_out = static_cast<float*>(dev_alloc(out_n * sizeof(float)));
        uint8_t* d_ws = static_cast<uint8_t*>(dev_alloc(need));
        CHECK(d_in && d_out && d_ws, "gray-step allocs");
        if (d_in && d_out && d_ws) {
            CU(cudaMemcpy(d_in, img.data(), in_n * sizeof(float), cudaMemcpyHostToDevice));
            poison_dev(d_out, out_n);
            set_legacy(false);
            CHECK(fdit_resize_mks2021_linear_f32(d_in, W, H, d_out, oW, oH, 1.0f, 0.0f, d_ws, need, stream) == FDIT_OPT_OK, "gray-step SoL rc");
            CU(cudaStreamSynchronize(stream));
            std::vector<float> out(out_n);
            CU(cudaMemcpy(out.data(), d_out, out_n * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK(count_nonfinite(out.data(), out_n) == 0, "gray-step output all finite");
            CHECK(count_poison(out.data(), out_n) == 0, "gray-step output no poison");
            bool band_ok = true;
            for (size_t i = 0; i < out_n; ++i) {
                if (!(out[i] >= 0.1f - 1e-5f && out[i] <= 0.9f + 1e-5f)) { band_ok = false; break; }
            }
            CHECK(band_ok, "gray step bounded [0.1-1e-5, 0.9+1e-5] (Oklab clamp)");
            std::printf("gray-step band check: all outputs within [0.1-1e-5, 0.9+1e-5] OK\n");
            cudaFree(d_in); cudaFree(d_out); cudaFree(d_ws);
        } else {
            if (d_in) cudaFree(d_in); if (d_out) cudaFree(d_out); if (d_ws) cudaFree(d_ws);
        }
    }

    /* Downsample 2x (exercises horizontal SMEM staging). */
    {
        const int W = 512, H = 512, oW = 256, oH = 256;
        std::vector<float> img; gen_gradient(img, W, H);
        parity_case(stream, "downsample-2x", W, H, oW, oH, img, 0.7f, 0.014f, false);
    }

    /* Non-integer downsample. */
    {
        const int W = 640, H = 480, oW = 333, oH = 251;
        std::vector<float> img; gen_gradient(img, W, H);
        parity_case(stream, "nonint-downsample", W, H, oW, oH, img, 1.0f, 0.05f, false);
    }

    /* Extreme downsample ratio=16: vertical n_taps > 32 fallback AND horizontal
     * span > 256 px __ldg fallback. */
    {
        const int W = 1024, H = 1024, oW = 64, oH = 64;
        std::vector<float> img; gen_gradient(img, W, H);
        parity_case(stream, "extreme-downsample-r16", W, H, oW, oH, img, 0.5f, 0.014f, false);
    }

    /* Upsample 2x and 1.5x. */
    {
        const int W = 128, H = 128, oW = 256, oH = 256;
        std::vector<float> img; gen_gradient(img, W, H);
        parity_case(stream, "upsample-2x", W, H, oW, oH, img, 0.5f, 0.014f, false);
    }
    {
        const int W = 193, H = 127, oW = 289, oH = 191;
        std::vector<float> img; gen_gradient(img, W, H);
        parity_case(stream, "upsample-1.5x", W, H, oW, oH, img, 0.8f, 0.02f, false);
    }

    /* Identity (shared float4/scalar copy path; must be bit-identical). */
    {
        const int W = 128, H = 128;
        std::vector<float> img; gen_gradient(img, W, H);
        parity_case(stream, "identity", W, H, W, H, img, 1.0f, 0.05f, false);
    }

    /* NULL workspace (internal cudaMalloc path) on a non-trivial shape. */
    {
        const int W = 333, H = 251, oW = 167, oH = 126;
        std::vector<float> img; gen_gradient(img, W, H);
        parity_case(stream, "null-ws-nonint", W, H, oW, oH, img, 0.6f, 0.014f, true);
    }

    /* ar_strength x ar_overshoot sweep on the neon image. */
    {
        const int W = 640, H = 480, oW = 333, oH = 251;
        std::vector<float> img; gen_neon_step(img, W, H);
        const float sts[3] = { 0.0f, 0.5f, 1.0f };
        const float ovs[3] = { 0.0f, 0.014f, 0.05f };
        for (int si = 0; si < 3; ++si) {
            for (int oi = 0; oi < 3; ++oi) {
                char tag[64];
                std::snprintf(tag, sizeof(tag), "ar-sweep-st%d-ov%d", si, oi);
                parity_case(stream, tag, W, H, oW, oH, img, sts[si], ovs[oi], false);
            }
        }
    }

    /* Determinism: repeated SoL calls bitwise identical. */
    {
        const int W = 333, H = 251, oW = 167, oH = 126;
        std::vector<float> img; gen_gradient(img, W, H);
        const size_t in_n = static_cast<size_t>(W) * static_cast<size_t>(H) * 3u;
        const size_t out_n = static_cast<size_t>(oW) * static_cast<size_t>(oH) * 3u;
        const size_t need = fdit_resize_mks2021_ws_bytes(W, H, oW, oH);
        float* d_in = static_cast<float*>(dev_alloc(in_n * sizeof(float)));
        float* d_a = static_cast<float*>(dev_alloc(out_n * sizeof(float)));
        float* d_b = static_cast<float*>(dev_alloc(out_n * sizeof(float)));
        uint8_t* d_ws = static_cast<uint8_t*>(dev_alloc(need));
        CHECK(d_in && d_a && d_b && d_ws, "determinism allocs");
        if (d_in && d_a && d_b && d_ws) {
            CU(cudaMemcpy(d_in, img.data(), in_n * sizeof(float), cudaMemcpyHostToDevice));
            set_legacy(false);
            CHECK(fdit_resize_mks2021_linear_f32(d_in, W, H, d_a, oW, oH, 0.6f, 0.014f, d_ws, need, stream) == FDIT_OPT_OK, "determinism run1");
            CU(cudaStreamSynchronize(stream));
            CHECK(fdit_resize_mks2021_linear_f32(d_in, W, H, d_b, oW, oH, 0.6f, 0.014f, d_ws, need, stream) == FDIT_OPT_OK, "determinism run2");
            CU(cudaStreamSynchronize(stream));
            std::vector<float> a(out_n), b(out_n);
            CU(cudaMemcpy(a.data(), d_a, out_n * sizeof(float), cudaMemcpyDeviceToHost));
            CU(cudaMemcpy(b.data(), d_b, out_n * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK(bits_eq(a.data(), b.data(), out_n), "SoL deterministic (bit-identical)");
            cudaFree(d_in); cudaFree(d_a); cudaFree(d_b); cudaFree(d_ws);
        } else {
            if (d_in) cudaFree(d_in); if (d_a) cudaFree(d_a); if (d_b) cudaFree(d_b); if (d_ws) cudaFree(d_ws);
        }
    }
}

/* ------------------------------------------------------------------ */
/* c) CUDA Graph capture/replay bit-exactness + zero-allocation       */
/* ------------------------------------------------------------------ */

static void test_graph(cudaStream_t stream) {
    const int W = 512, H = 384, oW = 257, oH = 193;
    const size_t in_n = static_cast<size_t>(W) * static_cast<size_t>(H) * 3u;
    const size_t out_n = static_cast<size_t>(oW) * static_cast<size_t>(oH) * 3u;
    const size_t need = fdit_resize_mks2021_ws_bytes(W, H, oW, oH);

    std::vector<float> img; gen_gradient(img, W, H);

    float* d_in = static_cast<float*>(dev_alloc(in_n * sizeof(float)));
    float* d_eager = static_cast<float*>(dev_alloc(out_n * sizeof(float)));
    float* d_graph = static_cast<float*>(dev_alloc(out_n * sizeof(float)));
    uint8_t* d_ws = static_cast<uint8_t*>(dev_alloc(need));
    CHECK(d_in && d_eager && d_graph && d_ws, "graph allocs");
    if (!d_in || !d_eager || !d_graph || !d_ws) {
        if (d_in) cudaFree(d_in); if (d_eager) cudaFree(d_eager);
        if (d_graph) cudaFree(d_graph); if (d_ws) cudaFree(d_ws);
        return;
    }
    CU(cudaMemcpy(d_in, img.data(), in_n * sizeof(float), cudaMemcpyHostToDevice));

    /* Eager SoL reference with caller-supplied d_ws. */
    poison_dev(d_eager, out_n);
    set_legacy(false);
    CHECK(fdit_resize_mks2021_linear_f32(d_in, W, H, d_eager, oW, oH, 0.8f, 0.014f, d_ws, need, stream) == FDIT_OPT_OK, "graph eager rc");
    CU(cudaStreamSynchronize(stream));
    std::vector<float> eager(out_n);
    CU(cudaMemcpy(eager.data(), d_eager, out_n * sizeof(float), cudaMemcpyDeviceToHost));

    /* Capture (zero-allocation: caller d_ws supplied). */
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    const int cap_rc = fdit_resize_mks2021_linear_f32(d_in, W, H, d_graph, oW, oH, 0.8f, 0.014f, d_ws, need, stream);
    CU(cudaStreamEndCapture(stream, &graph));
    CHECK(cap_rc == FDIT_OPT_OK && graph != nullptr, "graph capture rc");
    CHECK(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess && exec != nullptr, "graph instantiate");

    /* Poison dst before capture-time state is irrelevant; poison before EVERY
     * replay and require 0-bit-diff vs the eager SoL run. */
    bool ok = true;
    for (int rep = 0; rep < 3 && ok; ++rep) {
        poison_dev(d_graph, out_n);
        if (cudaGraphLaunch(exec, stream) != cudaSuccess) { ok = false; break; }
        if (cudaStreamSynchronize(stream) != cudaSuccess) { ok = false; break; }
        std::vector<float> got(out_n);
        if (cudaMemcpy(got.data(), d_graph, out_n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) { ok = false; break; }
        if (!bits_eq(got.data(), eager.data(), out_n)) { ok = false; break; }
        if (count_poison(got.data(), out_n) != 0) { ok = false; break; }
        if (count_nonfinite(got.data(), out_n) != 0) { ok = false; break; }
    }
    CHECK(ok, "graph replays bit-exact vs eager SoL (3 poisoned replays)");

    if (exec != nullptr) cudaGraphExecDestroy(exec);
    if (graph != nullptr) cudaGraphDestroy(graph);
    cudaFree(d_in); cudaFree(d_eager); cudaFree(d_graph); cudaFree(d_ws);
}

/* ------------------------------------------------------------------ */
/* d) Warm 3-cycle VRAM leak check (caller d_ws, SoL path)            */
/* ------------------------------------------------------------------ */

static void test_leak(cudaStream_t stream) {
    const int W = 512, H = 384, oW = 256, oH = 192;
    const size_t in_n = static_cast<size_t>(W) * static_cast<size_t>(H) * 3u;
    const size_t out_n = static_cast<size_t>(oW) * static_cast<size_t>(oH) * 3u;
    const size_t need = fdit_resize_mks2021_ws_bytes(W, H, oW, oH);

    std::vector<float> img; gen_gradient(img, W, H);

    float* d_in = static_cast<float*>(dev_alloc(in_n * sizeof(float)));
    float* d_out = static_cast<float*>(dev_alloc(out_n * sizeof(float)));
    uint8_t* d_ws = static_cast<uint8_t*>(dev_alloc(need));
    CHECK(d_in && d_out && d_ws, "leak allocs");
    if (!d_in || !d_out || !d_ws) {
        if (d_in) cudaFree(d_in); if (d_out) cudaFree(d_out); if (d_ws) cudaFree(d_ws);
        return;
    }
    CU(cudaMemcpy(d_in, img.data(), in_n * sizeof(float), cudaMemcpyHostToDevice));

    /* One warm-up cycle BEFORE asserting delta == 0. */
    set_legacy(false);
    CHECK(fdit_resize_mks2021_linear_f32(d_in, W, H, d_out, oW, oH, 0.7f, 0.014f, d_ws, need, stream) == FDIT_OPT_OK, "leak warm-up");
    CU(cudaStreamSynchronize(stream));

    bool ok = true;
    for (int c = 0; c < 3 && ok; ++c) {
        const size_t used0 = gpu_used_bytes();
        poison_dev(d_out, out_n);   /* H2D into an existing buffer: no alloc */
        if (fdit_resize_mks2021_linear_f32(d_in, W, H, d_out, oW, oH, 0.7f, 0.014f, d_ws, need, stream) != FDIT_OPT_OK) { ok = false; break; }
        if (cudaStreamSynchronize(stream) != cudaSuccess) { ok = false; break; }
        const size_t used1 = gpu_used_bytes();
        if (used1 != used0) { ok = false; break; }
    }
    CHECK(ok, "3-cycle SoL VRAM delta == 0 B (caller d_ws)");

    /* Legacy path must be equally leak-free with the SAME caller d_ws. */
    set_legacy(true);
    CHECK(fdit_resize_mks2021_linear_f32(d_in, W, H, d_out, oW, oH, 0.7f, 0.014f, d_ws, need, stream) == FDIT_OPT_OK, "leak legacy warm-up");
    CU(cudaStreamSynchronize(stream));
    bool lok = true;
    for (int c = 0; c < 3 && lok; ++c) {
        const size_t used0 = gpu_used_bytes();
        if (fdit_resize_mks2021_linear_f32(d_in, W, H, d_out, oW, oH, 0.7f, 0.014f, d_ws, need, stream) != FDIT_OPT_OK) { lok = false; break; }
        if (cudaStreamSynchronize(stream) != cudaSuccess) { lok = false; break; }
        const size_t used1 = gpu_used_bytes();
        if (used1 != used0) { lok = false; break; }
    }
    CHECK(lok, "3-cycle legacy VRAM delta == 0 B (same caller d_ws)");
    set_legacy(false);

    cudaFree(d_in); cudaFree(d_out); cudaFree(d_ws);
}

/* ------------------------------------------------------------------ */
/* e) True palindromic ABBA benchmark: legacy vs SoL                  */
/* ------------------------------------------------------------------ */

static float timed_resize(cudaStream_t stream, cudaEvent_t ev0, cudaEvent_t ev1,
                          const float* d_in, int iW, int iH,
                          float* d_out, int oW, int oH,
                          float st_, float ov_, void* d_ws, size_t ws_bytes,
                          bool legacy) {
    set_legacy(legacy);
    CU(cudaEventRecord(ev0, stream));
    const int rc = fdit_resize_mks2021_linear_f32(d_in, iW, iH, d_out, oW, oH, st_, ov_, d_ws, ws_bytes, stream);
    CU(cudaEventRecord(ev1, stream));
    CU(cudaEventSynchronize(ev1));
    CHECK(rc == FDIT_OPT_OK, "bench call rc OK");
    float ms = 0.0f;
    CU(cudaEventElapsedTime(&ms, ev0, ev1));
    return ms;
}

static void bench_config(cudaStream_t stream, const char* name,
                         int iW, int iH, int oW, int oH, const std::vector<float>& img) {
    const size_t in_n = static_cast<size_t>(iW) * static_cast<size_t>(iH) * 3u;
    const size_t out_n = static_cast<size_t>(oW) * static_cast<size_t>(oH) * 3u;
    const size_t need = fdit_resize_mks2021_ws_bytes(iW, iH, oW, oH);
    CHECK(need > 0u, "bench ws_bytes > 0");

    float* d_in = static_cast<float*>(dev_alloc(in_n * sizeof(float)));
    float* d_out = static_cast<float*>(dev_alloc(out_n * sizeof(float)));
    uint8_t* d_ws = static_cast<uint8_t*>(dev_alloc(need));
    CHECK(d_in && d_out && d_ws, "bench allocs");
    if (!d_in || !d_out || !d_ws) {
        if (d_in) cudaFree(d_in); if (d_out) cudaFree(d_out); if (d_ws) cudaFree(d_ws);
        return;
    }
    CU(cudaMemcpy(d_in, img.data(), in_n * sizeof(float), cudaMemcpyHostToDevice));

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CHECK(cudaEventCreate(&ev0) == cudaSuccess && cudaEventCreate(&ev1) == cudaSuccess, "bench events");

    /* One warm-up per variant. */
    set_legacy(true);
    CHECK(fdit_resize_mks2021_linear_f32(d_in, iW, iH, d_out, oW, oH, 0.7f, 0.014f, d_ws, need, stream) == FDIT_OPT_OK, "bench warm legacy");
    CU(cudaStreamSynchronize(stream));
    set_legacy(false);
    CHECK(fdit_resize_mks2021_linear_f32(d_in, iW, iH, d_out, oW, oH, 0.7f, 0.014f, d_ws, need, stream) == FDIT_OPT_OK, "bench warm sol");
    CU(cudaStreamSynchronize(stream));

    /* True palindromic ABBA: legacy, sol, sol, legacy. */
    const float t_leg1 = timed_resize(stream, ev0, ev1, d_in, iW, iH, d_out, oW, oH, 0.7f, 0.014f, d_ws, need, true);
    const float t_sol1 = timed_resize(stream, ev0, ev1, d_in, iW, iH, d_out, oW, oH, 0.7f, 0.014f, d_ws, need, false);
    const float t_sol2 = timed_resize(stream, ev0, ev1, d_in, iW, iH, d_out, oW, oH, 0.7f, 0.014f, d_ws, need, false);
    const float t_leg2 = timed_resize(stream, ev0, ev1, d_in, iW, iH, d_out, oW, oH, 0.7f, 0.014f, d_ws, need, true);

    const float legacy_ms = (t_leg1 + t_leg2) / 2.0f;
    const float sol_ms = (t_sol1 + t_sol2) / 2.0f;
    const float speedup = (sol_ms > 0.0f) ? (legacy_ms / sol_ms) : 0.0f;
    CHECK(speedup > 0.0f && std::isfinite(speedup), "bench speedup finite");
    std::printf("bench %-24s %dx%d -> %dx%d  legacy_ms=%.3f  sol_ms=%.3f  speedup=%.3fx\n",
                name, iW, iH, oW, oH, legacy_ms, sol_ms, speedup);

    if (ev0) cudaEventDestroy(ev0);
    if (ev1) cudaEventDestroy(ev1);
    cudaFree(d_in); cudaFree(d_out); cudaFree(d_ws);
}

static void test_bench_abba(cudaStream_t stream) {
    std::vector<float> img26, img4k;
    gen_gradient(img26, 6240, 4160);   /* ~26 MP */
    gen_gradient(img4k, 3840, 2560);   /* 4K     */

    bench_config(stream, "26MP->4K-down", 6240, 4160, 3840, 2560, img26);
    bench_config(stream, "4K->26MP-up",   3840, 2560, 6240, 4160, img4k);
    bench_config(stream, "26MP->2K-down", 6240, 4160, 2048, 1365, img26);
}

/* ------------------------------------------------------------------ */
/* main                                                                */
/* ------------------------------------------------------------------ */

int main() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count == 0) {
        std::printf("mks2021_sol: SKIP (no CUDA device)\n");
        return 0;
    }
    cudaStream_t stream = nullptr;
    CU(cudaStreamCreate(&stream));

    test_errors(stream);
    test_parity(stream);
    test_graph(stream);
    test_leak(stream);
    test_bench_abba(stream);

    if (stream) cudaStreamDestroy(stream);
    std::printf("mks2021_sol: %d checks, %d failures -> %s\n",
                g_checks, g_fails, (g_fails == 0) ? "PASS" : "FAIL");
    return (g_fails == 0) ? 0 : 1;
}