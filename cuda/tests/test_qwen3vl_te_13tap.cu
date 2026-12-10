/*
 * FD-W33a test suite — Additive 13-Layer Multi-Tap C ABI for the Pure-CUDA Qwen3-VL-8B Text Encoder.
 *
 * Part 1 (host-only, no model needed): fail-closed argument validation of
 * fdit_qwen3vl_te_encode_multilayer_f32 (NULL args, num_taps bounds, tap_layers bounds,
 * layout_mode bounds, num_tokens > max_out_tokens).
 *
 * Part 2 (device-gated live checkpoint): loads qwen3vl_8b_int8_convrot.safetensors with the
 * default config (stream_llm_layers=1), encodes 16 sample tokens with Ideogram 4.6 Dev's 13 taps
 * {0,3,6,9,12,15,18,21,24,27,30,33,35} in BOTH layout modes and verifies: finiteness + non-zero
 * std (~5..40), exact cross-layout identity out_m0[s,h,t] == out_m1[s,t,h] (max_abs == 0),
 * exact 0-bit-diff determinism across 2 runs (NaN-safe uint32_t bit comparison), exact parity of
 * the layer-35 tap vs fdit_qwen3vl_te_encode_tokens_f32 on tokens after the second <|im_start|>
 * (cos >= 0.999999), and a 0 B VRAM leak across 3 back-to-back calls (warm-up first).
 * Wall-clock encode time is printed in ms.
 */
#include "fdit_qwen3vl_te.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

static int g_fail = 0;

#define CHECK(cond) do { if (!(cond)) { \
    printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++g_fail; } } while (0)

#define CHECK_EQ(a, b) do { const auto _a = (a); const auto _b = (b); if (_a != _b) { \
    printf("FAIL %s:%d: %s (%lld) != %s (%lld)\n", __FILE__, __LINE__, #a, \
           static_cast<long long>(_a), #b, static_cast<long long>(_b)); ++g_fail; } } while (0)

static constexpr int kH = FDIT_QWEN3VL_TE_HIDDEN_DIM; /* 4096 */

/* Ideogram 4.6 Dev 13-layer tap set. */
static const int kTaps13[13] = {0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35};

/* ---- Part 1: fail-closed argument validation (fake ctx is NEVER dereferenced: every check
 * happens before any ctx access in the implementation). ---- */
static void test_validation() {
    FditQwen3VlTe* fake = reinterpret_cast<FditQwen3VlTe*>(0x1234);
    const int32_t ids[4] = {100, 101, 102, 103};
    const int32_t taps[2] = {0, 35};

    /* NULL pointers -> -1 */
    CHECK_EQ(fdit_qwen3vl_te_encode_multilayer_f32(nullptr, ids, 4, taps, 2, 0, nullptr, 4, nullptr), -1);
    CHECK_EQ(fdit_qwen3vl_te_encode_multilayer_f32(fake, nullptr, 4, taps, 2, 0, nullptr, 4, nullptr), -1);
    CHECK_EQ(fdit_qwen3vl_te_encode_multilayer_f32(fake, ids, 4, nullptr, 2, 0, nullptr, 4, nullptr), -1);
    CHECK_EQ(fdit_qwen3vl_te_encode_multilayer_f32(fake, ids, 4, taps, 2, 0, nullptr, 4, nullptr), -1);

    /* Bounds tests pass a NON-NULL sentinel out buffer so the NULL-out check above is the only
     * one exercising that path (the fake ctx is never dereferenced: all checks precede ctx access). */
    float* const sentinel_out = reinterpret_cast<float*>(0xDEAD0000); /* never touched on -1 paths */

    /* num_tokens bounds -> -1 */
    CHECK_EQ(fdit_qwen3vl_te_encode_multilayer_f32(fake, ids, 0, taps, 2, 0, sentinel_out, 4, nullptr), -1);
    CHECK_EQ(fdit_qwen3vl_te_encode_multilayer_f32(fake, ids, -3, taps, 2, 0, sentinel_out, 4, nullptr), -1);
    CHECK_EQ(fdit_qwen3vl_te_encode_multilayer_f32(fake, ids, 4, taps, 2, 0, sentinel_out, 3, nullptr), -1);

    /* num_taps bounds -> -1 */
    CHECK_EQ(fdit_qwen3vl_te_encode_multilayer_f32(fake, ids, 4, taps, 0, 0, sentinel_out, 4, nullptr), -1);
    CHECK_EQ(fdit_qwen3vl_te_encode_multilayer_f32(fake, ids, 4, taps, -1, 0, sentinel_out, 4, nullptr), -1);
    CHECK_EQ(fdit_qwen3vl_te_encode_multilayer_f32(fake, ids, 4, taps, 37, 0, sentinel_out, 4, nullptr), -1);

    /* tap_layers entries outside [0, 35] -> -1 */
    const int32_t bad_lo[2] = {-1, 35};
    const int32_t bad_hi[2] = {0, 36};
    CHECK_EQ(fdit_qwen3vl_te_encode_multilayer_f32(fake, ids, 4, bad_lo, 2, 0, sentinel_out, 4, nullptr), -1);
    CHECK_EQ(fdit_qwen3vl_te_encode_multilayer_f32(fake, ids, 4, bad_hi, 2, 0, sentinel_out, 4, nullptr), -1);

    /* layout_mode not in {0, 1} -> -1 */
    CHECK_EQ(fdit_qwen3vl_te_encode_multilayer_f32(fake, ids, 4, taps, 2, 2, sentinel_out, 4, nullptr), -1);
    CHECK_EQ(fdit_qwen3vl_te_encode_multilayer_f32(fake, ids, 4, taps, 2, -1, sentinel_out, 4, nullptr), -1);
}

#if !defined(_WIN32)
/* ---- Part 2: device-gated live checkpoint tests ---- */

static bool qv_all_finite(const float* h, size_t n) {
    for (size_t i = 0; i < n; ++i) if (std::isnan(h[i]) || !std::isfinite(h[i])) return false;
    return true;
}

static double qv_global_std(const float* h, size_t n) {
    double sum = 0.0, sq = 0.0;
    for (size_t i = 0; i < n; ++i) { sum += h[i]; sq += static_cast<double>(h[i]) * h[i]; }
    const double mean = sum / static_cast<double>(n);
    const double var = sq / static_cast<double>(n) - mean * mean;
    return var > 0.0 ? std::sqrt(var) : 0.0;
}

/* Exact bit equality via uint32_t bit patterns (NaN-safe: never uses x != NAN). */
static size_t qv_bit_diffs(const float* a, const float* b, size_t n) {
    size_t diffs = 0;
    for (size_t i = 0; i < n; ++i) {
        uint32_t ua, ub;
        memcpy(&ua, &a[i], sizeof(ua));
        memcpy(&ub, &b[i], sizeof(ub));
        if (ua != ub) ++diffs;
    }
    return diffs;
}

static void test_device_multilayer() {
    const char* path = "/home/kari/ComfyUI/models/text_encoders/qwen3vl_8b_int8_convrot.safetensors";
    FILE* f = fopen(path, "rb");
    if (!f) { printf("SKIP device multilayer tests (%s absent)\n", path); return; }
    fclose(f);

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        printf("SKIP device multilayer tests (no visible CUDA device)\n");
        return;
    }

    FditQwen3VlTeConfig cfg;
    fdit_qwen3vl_te_default_config(&cfg);          /* stream_llm_layers=1 default */
    FditQwen3VlTe* ctx = nullptr;
    CHECK_EQ(fdit_qwen3vl_te_load(path, &cfg, &ctx), 0);
    if (!ctx) { printf("FAIL load failed\n"); ++g_fail; return; }

    /* 16 sample tokens (valid vocab range [0, 151936)). */
    const int S = 16;
    const int32_t ids[16] = {151644, 7709, 198, 4504, 863, 13, 151645, 198,
                             11, 2208, 6246, 374, 279, 3159, 315, 279};
    const size_t n_out = static_cast<size_t>(S) * kH * 13;

    void* d_m0 = nullptr;
    void* d_m1 = nullptr;
    CHECK_EQ(cudaMalloc(&d_m0, n_out * sizeof(float)), cudaSuccess);
    CHECK_EQ(cudaMalloc(&d_m1, n_out * sizeof(float)), cudaSuccess);

    /* Warm up once (CUDA context + scratch arenas committed) so MemGetInfo baselines are stable. */
    {
        CHECK_EQ(cudaMemset(d_m0, 0xCD, n_out * sizeof(float)), cudaSuccess);
        CHECK_EQ(fdit_qwen3vl_te_encode_multilayer_f32(ctx, ids, S, kTaps13, 13, 0,
                                                       static_cast<float*>(d_m0), S, nullptr), 0);
        CHECK_EQ(cudaDeviceSynchronize(), cudaSuccess);
    }

    /* ---- Run A: layout_mode=0 and layout_mode=1 with poisoned output buffers ---- */
    auto t0 = std::chrono::steady_clock::now();
    CHECK_EQ(cudaMemset(d_m0, 0xCD, n_out * sizeof(float)), cudaSuccess); /* poison before run */
    CHECK_EQ(fdit_qwen3vl_te_encode_multilayer_f32(ctx, ids, S, kTaps13, 13, 0,
                                                   static_cast<float*>(d_m0), S, nullptr), 0);
    CHECK_EQ(cudaDeviceSynchronize(), cudaSuccess);
    auto t1 = std::chrono::steady_clock::now();
    CHECK_EQ(cudaMemset(d_m1, 0xCD, n_out * sizeof(float)), cudaSuccess); /* poison before run */
    CHECK_EQ(fdit_qwen3vl_te_encode_multilayer_f32(ctx, ids, S, kTaps13, 13, 1,
                                                   static_cast<float*>(d_m1), S, nullptr), 0);
    CHECK_EQ(cudaDeviceSynchronize(), cudaSuccess);
    auto t2 = std::chrono::steady_clock::now();
    printf("multilayer encode wall-clock: layout0 %.3f ms / layout1 %.3f ms (S=%d, taps=13)\n",
           std::chrono::duration<double, std::milli>(t1 - t0).count(),
           std::chrono::duration<double, std::milli>(t2 - t1).count(), S);

    std::vector<float> h0(n_out), h1(n_out);
    CHECK_EQ(cudaMemcpy(h0.data(), d_m0, n_out * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
    CHECK_EQ(cudaMemcpy(h1.data(), d_m1, n_out * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);

    /* Finiteness + non-zero std (~5..40 expected band for pre-norm hidden states). */
    CHECK(qv_all_finite(h0.data(), n_out));
    CHECK(qv_all_finite(h1.data(), n_out));
    const double std0 = qv_global_std(h0.data(), n_out);
    printf("global std of multi-tap hidden states: %.4f (expected ~5..40)\n", std0);
    CHECK(std0 > 2.0 && std0 < 60.0);              /* non-zero and in the plausible band */

    /* Exact cross-layout identity: out_m0[s,h,t] == out_m1[s,t,h], max_abs == 0. */
    float max_abs_xlayout = 0.0f;
    for (int s = 0; s < S; ++s) {
        for (int h = 0; h < kH; ++h) {
            for (int t = 0; t < 13; ++t) {
                const float a = h0[static_cast<size_t>(s) * kH * 13 + static_cast<size_t>(h) * 13 + t];
                const float b = h1[static_cast<size_t>(s) * 13 * kH + static_cast<size_t>(t) * kH + h];
                const float d = fabsf(a - b);
                if (d > max_abs_xlayout) max_abs_xlayout = d;
            }
        }
    }
    CHECK_EQ(max_abs_xlayout, 0.0f);

    /* ---- Run B: determinism — exact 0-bit-diff across 2 runs (fresh poisoned buffers) ---- */
    CHECK_EQ(cudaMemset(d_m0, 0x5A, n_out * sizeof(float)), cudaSuccess);
    CHECK_EQ(fdit_qwen3vl_te_encode_multilayer_f32(ctx, ids, S, kTaps13, 13, 0,
                                                   static_cast<float*>(d_m0), S, nullptr), 0);
    CHECK_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<float> h0b(n_out);
    CHECK_EQ(cudaMemcpy(h0b.data(), d_m0, n_out * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
    const size_t bit_diffs = qv_bit_diffs(h0.data(), h0b.data(), n_out);
    printf("determinism bit-diffs across 2 runs: %zu\n", bit_diffs);
    CHECK_EQ(bit_diffs, static_cast<size_t>(0));

    /* ---- Parity: layer-35 tap vs fdit_qwen3vl_te_encode_tokens_f32 after the 2nd im_start ---- */
    {
        const int Sp = 10;                          /* [im_start][text][im_start][text x7] */
        const int32_t pids[10] = {FDIT_QWEN3VL_TE_IM_START_TOKEN_ID, 7709,
                                  FDIT_QWEN3VL_TE_IM_START_TOKEN_ID, 198, 4504, 863, 13, 198, 11, 2208};
        void* d_ref = nullptr;                      /* encode_tokens_f32 output [Sp, 4096] */
        void* d_ml = nullptr;                       /* multilayer output [Sp, 4096] (1 tap) */
        CHECK_EQ(cudaMalloc(&d_ref, static_cast<size_t>(Sp) * kH * sizeof(float)), cudaSuccess);
        CHECK_EQ(cudaMalloc(&d_ml, static_cast<size_t>(Sp) * kH * sizeof(float)), cudaSuccess);

        FditQwen3VlEncodeOutput meta;
        memset(&meta, 0xEE, sizeof(meta));
        CHECK_EQ(fdit_qwen3vl_te_encode_tokens_f32(ctx, pids, Sp, nullptr, 0,
                                                   static_cast<float*>(d_ref), Sp, &meta, nullptr), 0);
        const int out_len = meta.out_seq_len;       /* tokens after the 2nd im_start (index 2) */
        CHECK_EQ(out_len, Sp - 2);

        const int32_t taps35[1] = {35};
        CHECK_EQ(cudaMemset(d_ml, 0xCD, static_cast<size_t>(Sp) * kH * sizeof(float)), cudaSuccess);
        CHECK_EQ(fdit_qwen3vl_te_encode_multilayer_f32(ctx, pids, Sp, taps35, 1, 1,
                                                       static_cast<float*>(d_ml), Sp, nullptr), 0);
        CHECK_EQ(cudaDeviceSynchronize(), cudaSuccess);

        std::vector<float> href(static_cast<size_t>(out_len) * kH);
        std::vector<float> hml(static_cast<size_t>(Sp) * kH); /* full Sp rows: row r+2 is read below */
        CHECK_EQ(cudaMemcpy(href.data(), d_ref, static_cast<size_t>(out_len) * kH * sizeof(float),
                            cudaMemcpyDeviceToHost), cudaSuccess);
        CHECK_EQ(cudaMemcpy(hml.data(), d_ml, static_cast<size_t>(Sp) * kH * sizeof(float),
                            cudaMemcpyDeviceToHost), cudaSuccess);

        /* Per-row cosine parity >= 0.999999 between the layer-35 tap and the legacy encode. */
        double min_cos = 1.0;
        for (int r = 0; r < out_len; ++r) {
            const float* a = href.data() + static_cast<size_t>(r) * kH;
            /* encode_tokens_f32 stripped everything before the 2nd im_start (index 2), so ref row
             * r corresponds to multilayer token row r+2. */
            const float* b = hml.data() + static_cast<size_t>(r + 2) * kH; /* layout_mode=1, tap 0 */
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (int h = 0; h < kH; ++h) { dot += static_cast<double>(a[h]) * b[h]; na += static_cast<double>(a[h]) * a[h]; nb += static_cast<double>(b[h]) * b[h]; }
            const double cos = dot / (std::sqrt(na) * std::sqrt(nb));
            if (cos < min_cos) min_cos = cos;
        }
        printf("layer-35 tap parity vs encode_tokens_f32: min cos = %.9f\n", min_cos);
        CHECK(min_cos >= 0.999999);

        cudaFree(d_ref);
        cudaFree(d_ml);
    }

    /* ---- 0 B VRAM leak across 3 back-to-back calls (warm-up already done above) ---- */
    for (int cycle = 0; cycle < 3; ++cycle) {
        size_t free_a = 0, free_b = 0;
        CHECK_EQ(cudaMemGetInfo(&free_a, nullptr), cudaSuccess);
        CHECK_EQ(cudaMemset(d_m0, 0xCD, n_out * sizeof(float)), cudaSuccess);
        CHECK_EQ(fdit_qwen3vl_te_encode_multilayer_f32(ctx, ids, S, kTaps13, 13, 0,
                                                       static_cast<float*>(d_m0), S, nullptr), 0);
        CHECK_EQ(cudaDeviceSynchronize(), cudaSuccess);
        CHECK_EQ(cudaMemGetInfo(&free_b, nullptr), cudaSuccess);
        printf("VRAM cycle %d: free delta = %lld B\n", cycle,
               static_cast<long long>(free_b) - static_cast<long long>(free_a));
        CHECK_EQ(free_b, free_a);                   /* exact 0 B net delta per cycle */
    }

    cudaFree(d_m0);
    cudaFree(d_m1);
    fdit_qwen3vl_te_free(ctx);                      /* releases to 0 B VRAM */
}
#else
static void test_device_multilayer() { printf("SKIP device multilayer tests (Windows host)\n"); }
#endif

int main() {
    test_validation();
    test_device_multilayer();
    if (g_fail == 0) printf("test_qwen3vl_te_13tap: ALL PASS\n");
    else printf("test_qwen3vl_te_13tap: %d FAILURES\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}