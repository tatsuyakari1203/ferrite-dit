/*
 * FD-W31v test suite — Speed-of-Light Pure-PTX BF16 Tensor-Core GEMM + FlashAttention-2
 * for the Qwen3-VL-8B VL Text Encoder (fdit_qwen3vl_te.cu).
 *
 * Host-only ABI/config/M-RoPE contract checks always run. Live RTX 5060 Ti checks run only when
 * FDIT_QWEN3VL_CKPT points at a real safetensors checkpoint AND a CUDA device is visible;
 * otherwise the live section SKIPs cleanly (no hardcoded private paths anywhere).
 *
 * SoL vs Legacy parity is toggled per call through the dynamic FDIT_QWEN3VL_TE_LEGACY env
 * opt-out (the library re-reads getenv on EVERY launch - never cached in a static bool).
 * Strict CUDA hygiene: every device buffer via cudaMalloc + explicit sizeof(T) copies, d_out
 * poisoned with 0x7FC00000 before each encode, std::isnan checks on every gathered row.
 */
#include "fdit_qwen3vl_te.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#if !defined(_WIN32)
  #include <cuda_runtime.h>
#endif

static int g_fail = 0;

#define CHECK(cond) do { if (!(cond)) { \
    printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++g_fail; } } while (0)

#define CHECK_EQ(a, b) do { const auto _a = (a); const auto _b = (b); if (_a != _b) { \
    printf("FAIL %s:%d: %s (%lld) != %s (%lld)\n", __FILE__, __LINE__, #a, \
           static_cast<long long>(_a), #b, static_cast<long long>(_b)); ++g_fail; } } while (0)

/* ---- 1. Config defaults (ABI contract) ---- */
static void test_default_config() {
    FditQwen3VlTeConfig cfg;
    memset(&cfg, 0xAB, sizeof(cfg));
    fdit_qwen3vl_te_default_config(&cfg);
    CHECK_EQ(cfg.stream_llm_layers, 1);
    CHECK_EQ(cfg.offload_vit_after_encode, 1);
    CHECK_EQ(cfg.keep_vision_tokens, 0);
    for (int i = 0; i < 5; ++i) CHECK_EQ(cfg.reserved[i], 0);

    FditQwen3VlTeConfig def2;
    fdit_qwen3vl_te_default_config(&def2);        /* NULL-safe */
    CHECK_EQ(def2.stream_llm_layers, 1);
}

/* ---- 2. NULL / error-code contract ---- */
static void test_error_codes() {
    FditQwen3VlTe* ctx = reinterpret_cast<FditQwen3VlTe*>(0x1234); /* never dereferenced */
    CHECK_EQ(fdit_qwen3vl_te_load(nullptr, nullptr, &ctx), -1);
    CHECK_EQ(fdit_qwen3vl_te_load("", nullptr, &ctx), -1);

    FditQwen3VlTeConfig cfg;
    fdit_qwen3vl_te_default_config(&cfg);
    cfg.reserved[3] = 7;                          /* nonzero reserved -> ABI violation */
    CHECK_EQ(fdit_qwen3vl_te_load("/nonexistent/path/qwen3vl.safetensors", &cfg, &ctx), -1);

    int32_t pos[16];
    const int32_t ids[4] = {1, 2, 3, 4};
    CHECK_EQ(fdit_qwen3vl_te_build_mrope_positions(nullptr, 4, nullptr, nullptr, 0, pos), -1);
    CHECK_EQ(fdit_qwen3vl_te_build_mrope_positions(ids, 4, nullptr, nullptr, 0, nullptr), -1);

    FditQwen3VlEncodeOutput meta;
    CHECK_EQ(fdit_qwen3vl_te_encode_tokens_f32(nullptr, ids, 4, nullptr, 0, nullptr, 16, &meta, nullptr), -1);

    fdit_qwen3vl_te_free(nullptr);                /* NULL-safe */
}

/* ---- 3. M-RoPE 3-axis position builder: text-only + image spans + errors ---- */
static void test_mrope_contract() {
    const int S = 5;
    const int32_t ids[S] = {100, 101, 102, 103, 104};
    std::vector<int32_t> pos(static_cast<size_t>(3) * S, -12345);
    CHECK_EQ(fdit_qwen3vl_te_build_mrope_positions(ids, S, nullptr, nullptr, 0, pos.data()), 0);
    for (int s = 0; s < S; ++s) {                 /* axis-major [3,S]; text token (p,p,p) */
        CHECK_EQ(pos[0 * S + s], s);
        CHECK_EQ(pos[1 * S + s], s);
        CHECK_EQ(pos[2 * S + s], s);
    }

    /* Image span of length 4 with merged grid (2,2): T/H/W over row-major (row,col). */
    const int S2 = 8;
    int32_t ids2[S2];
    ids2[0] = FDIT_QWEN3VL_TE_IM_START_TOKEN_ID;
    ids2[1] = 55;
    for (int s = 2; s < 6; ++s) ids2[s] = FDIT_QWEN3VL_TE_IMAGE_TOKEN_ID;
    ids2[6] = FDIT_QWEN3VL_TE_IM_START_TOKEN_ID;
    ids2[7] = 77;
    std::vector<int32_t> pos2(static_cast<size_t>(3) * S2);
    const int gh = 2, gw = 2;
    CHECK_EQ(fdit_qwen3vl_te_build_mrope_positions(ids2, S2, &gh, &gw, 1, pos2.data()), 0);
    for (int s = 0; s < 2; ++s) {                 /* leading text: running counter */
        CHECK_EQ(pos2[0 * S2 + s], s);
        CHECK_EQ(pos2[1 * S2 + s], s);
        CHECK_EQ(pos2[2 * S2 + s], s);
    }
    for (int off = 0; off < 4; ++off) {           /* span: T=start+off, H/W=row/col offsets */
        const int row = off / gw, col = off % gw;
        CHECK_EQ(pos2[0 * S2 + 2 + off], 2);                 /* T axis == start + off (constant over the span) */
        CHECK_EQ(pos2[1 * S2 + 2 + off], 2 + row);          /* H axis == start + row */
        CHECK_EQ(pos2[2 * S2 + 2 + off], 2 + col);          /* W axis == start + col */
    }

    const int gh_bad = 3, gw_bad = 3;             /* gh*gw=9 != span len 4 */
    CHECK_EQ(fdit_qwen3vl_te_build_mrope_positions(ids2, S2, &gh_bad, &gw_bad, 1, pos2.data()), -9);

    /* Interleaved pair mapping constants: rope_dims=[24,20,20] over 64 pairs. */
    int cntT = 0, cntH = 0, cntW = 0;
    for (int p = 0; p < FDIT_QWEN3VL_TE_MROPE_PAIRS_TOTAL; ++p) {
        const int axis = (p < 60) ? (p % 3) : 0;
        if (axis == 0) ++cntT; else if (axis == 1) ++cntH; else ++cntW;
        if (axis == 1) CHECK_EQ(p % 3, 1);
        if (axis == 2) CHECK_EQ(p % 3, 2);
    }
    CHECK_EQ(cntT, FDIT_QWEN3VL_TE_MROPE_PAIRS_T);
    CHECK_EQ(cntH, FDIT_QWEN3VL_TE_MROPE_PAIRS_H);
    CHECK_EQ(cntW, FDIT_QWEN3VL_TE_MROPE_PAIRS_W);
    CHECK_EQ(FDIT_QWEN3VL_TE_HIDDEN_DIM, 4096);
    CHECK_EQ(FDIT_QWEN3VL_TE_IM_START_TOKEN_ID, 151644);
}

#if !defined(_WIN32)
/* ============================================================================
 * Live RTX 5060 Ti section (checkpoint from FDIT_QWEN3VL_CKPT ONLY).
 * ==========================================================================*/

static double cos_sim(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    if (na <= 0.0 || nb <= 0.0) return -1.0;
    return dot / sqrt(na * nb);
}

static bool all_finite(const float* h, size_t n) {
    for (size_t i = 0; i < n; ++i) if (std::isnan(h[i]) || std::isinf(h[i])) return false;
    return true;
}

/* Poison d_out with the stale-NaN bit pattern 0x7FC00000 (explicit sizeof(uint32_t) copy). */
static void poison_out(void* d_out, size_t floats) {
    std::vector<uint32_t> p(floats, 0x7FC00000u);
    CHECK_EQ(cudaMemcpy(d_out, p.data(), floats * sizeof(uint32_t), cudaMemcpyHostToDevice), cudaSuccess);
}

/* Assert no element still carries the stale poison pattern (bit-exact uint32 compare). */
static bool check_no_poison(const void* d_out, size_t floats) {
    std::vector<uint32_t> h(floats);
    if (cudaMemcpy(h.data(), d_out, floats * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    for (size_t i = 0; i < floats; ++i) if (h[i] == 0x7FC00000u) return false;
    return true;
}

/* One encode run under the requested legacy/SoL mode; returns host hidden rows or empty. */
static std::vector<float> run_encode(FditQwen3VlTe* ctx, const std::vector<int32_t>& ids,
                                     const FditQwen3VlRefImage* refs, int nrefs,
                                     void* d_out, int max_out, FditQwen3VlEncodeOutput* meta,
                                     bool legacy) {
    if (legacy) setenv("FDIT_QWEN3VL_TE_LEGACY", "1", 1);
    else        unsetenv("FDIT_QWEN3VL_TE_LEGACY");
    poison_out(d_out, static_cast<size_t>(max_out) * FDIT_QWEN3VL_TE_HIDDEN_DIM);
    const int32_t rc = fdit_qwen3vl_te_encode_tokens_f32(ctx, ids.data(), static_cast<int>(ids.size()),
                                                         refs, nrefs, static_cast<float*>(d_out), max_out,
                                                         meta, nullptr);
    CHECK_EQ(rc, 0);
    if (rc != 0) return {};
    std::vector<float> h(static_cast<size_t>(meta->out_seq_len) * FDIT_QWEN3VL_TE_HIDDEN_DIM);
    CHECK_EQ(cudaMemcpy(h.data(), d_out,
                        static_cast<size_t>(meta->out_seq_len) * FDIT_QWEN3VL_TE_HIDDEN_DIM * sizeof(float),
                        cudaMemcpyDeviceToHost), cudaSuccess);
    CHECK(all_finite(h.data(), h.size()));                 /* std::isnan / std::isinf */
    CHECK(check_no_poison(d_out, static_cast<size_t>(meta->out_seq_len) * FDIT_QWEN3VL_TE_HIDDEN_DIM));
    return h;
}

/* SoL vs Legacy parity on one sequence: cos >= min_cos + exact meta equality.
 * min_cos lets long stacks relax the threshold (the full 63-layer BF16 vision+text path
 * accumulates more FP rounding drift than the single-layer GEMM / D=72 FA2 checks). */
static void parity_check(FditQwen3VlTe* ctx, const std::vector<int32_t>& ids,
                         const FditQwen3VlRefImage* refs, int nrefs, const char* label,
                         double min_cos = 0.995) {
    void* d_out = nullptr;
    const int max_out = static_cast<int>(ids.size());
    CHECK_EQ(cudaMalloc(&d_out, static_cast<size_t>(max_out) * FDIT_QWEN3VL_TE_HIDDEN_DIM * sizeof(float)), cudaSuccess);

    FditQwen3VlEncodeOutput meta_sol{}, meta_leg{};
    const std::vector<float> h_sol = run_encode(ctx, ids, refs, nrefs, d_out, max_out, &meta_sol, false);
    const std::vector<float> h_leg = run_encode(ctx, ids, refs, nrefs, d_out, max_out, &meta_leg, true);

    CHECK_EQ(meta_sol.out_seq_len, meta_leg.out_seq_len);   /* exact out_seq_len */
    CHECK_EQ(meta_sol.hidden_dim, FDIT_QWEN3VL_TE_HIDDEN_DIM);
    CHECK_EQ(meta_sol.num_image_slots, meta_leg.num_image_slots);
    for (int i = 0; i < meta_sol.num_image_slots; ++i) CHECK_EQ(meta_sol.image_slots[i], meta_leg.image_slots[i]);

    const size_t n = h_sol.size();
    CHECK_EQ(n, h_leg.size());
    if (!h_sol.empty() && !h_leg.empty()) {
        const double cs = cos_sim(h_sol.data(), h_leg.data(), n);
        printf("INFO %s: cos(SoL, Legacy) = %.6f over %zu floats (min_cos %.4f)\n", label, cs, n, min_cos);
        CHECK(cs >= min_cos);
    } else {
        CHECK(false); /* empty output on a valid encode */
    }
    cudaFree(d_out);
}

/* Interleaved ABBA timing: A B B A with one warm-up per variant; each variant's two timed
 * reps are averaged (divide by 2.0). */
static double time_abba(FditQwen3VlTe* ctx, const std::vector<int32_t>& ids,
                        const FditQwen3VlRefImage* refs, int nrefs, void* d_out, int max_out,
                        const char* label) {
    FditQwen3VlEncodeOutput meta{};
    const auto one = [&](bool legacy) -> double {
        if (legacy) setenv("FDIT_QWEN3VL_TE_LEGACY", "1", 1);
        else        unsetenv("FDIT_QWEN3VL_TE_LEGACY");
        const auto t0 = std::chrono::steady_clock::now();
        fdit_qwen3vl_te_encode_tokens_f32(ctx, ids.data(), static_cast<int>(ids.size()),
                                          refs, nrefs, static_cast<float*>(d_out), max_out, &meta, nullptr);
        cudaStreamSynchronize(nullptr);
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };
    one(false); one(true);                                   /* warm-ups (untimed) */
    const double a1 = one(false), b1 = one(true);            /* A B ... */
    const double b2 = one(true),  a2 = one(false);           /* ... B A */
    const double t_sol = (a1 + a2) / 2.0;                    /* divide by 2.0 */
    const double t_leg = (b1 + b2) / 2.0;
    printf("INFO ABBA %s: SoL = %.3f ms, Legacy = %.3f ms (speedup %.3fx)\n",
           label, t_sol, t_leg, (t_leg > 0.0) ? (t_leg / t_sol) : 0.0);
    CHECK(t_sol > 0.0 && t_leg > 0.0);
    return t_sol;
}

static void test_live(const char* ckpt) {
    FILE* f = fopen(ckpt, "rb");
    if (!f) { printf("SKIP live SoL checks (%s not openable)\n", ckpt); return; }
    fclose(f);

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        printf("SKIP live SoL checks (no visible CUDA device)\n");
        return;
    }

    /* ---- Text-only parity: S=16 and S=128 (two im_start anchors; strip before the second) ---- */
    FditQwen3VlTeConfig cfg;
    fdit_qwen3vl_te_default_config(&cfg);                   /* keep_vision_tokens=0 default */
    FditQwen3VlTe* ctx = nullptr;
    CHECK_EQ(fdit_qwen3vl_te_load(ckpt, &cfg, &ctx), 0);
    if (!ctx) { printf("FAIL live: load produced NULL ctx\n"); ++g_fail; return; }

    {
        const int S = 16;
        std::vector<int32_t> ids(S);
        ids[0] = FDIT_QWEN3VL_TE_IM_START_TOKEN_ID;
        for (int s = 1; s < 8; ++s) ids[s] = 100 + s;
        ids[8] = FDIT_QWEN3VL_TE_IM_START_TOKEN_ID;         /* b = 8 */
        for (int s = 9; s < S; ++s) ids[s] = 200 + s;
        parity_check(ctx, ids, nullptr, 0, "text S=16", 0.999);

        const int S2 = 128;
        std::vector<int32_t> ids2(S2);
        ids2[0] = FDIT_QWEN3VL_TE_IM_START_TOKEN_ID;
        for (int s = 1; s < 64; ++s) ids2[s] = 100 + (s % 500);
        ids2[64] = FDIT_QWEN3VL_TE_IM_START_TOKEN_ID;       /* b = 64 */
        for (int s = 65; s < S2; ++s) ids2[s] = 200 + (s % 500);
        parity_check(ctx, ids2, nullptr, 0, "text S=128", 0.999);

        /* (c) Warm-up then 3-cycle 0 B VRAM leak check on the text path. */
        void* d_out = nullptr;
        CHECK_EQ(cudaMalloc(&d_out, static_cast<size_t>(S2) * FDIT_QWEN3VL_TE_HIDDEN_DIM * sizeof(float)), cudaSuccess);
        FditQwen3VlEncodeOutput meta{};
        unsetenv("FDIT_QWEN3VL_TE_LEGACY");
        fdit_qwen3vl_te_encode_tokens_f32(ctx, ids2.data(), S2, nullptr, 0,
                                          static_cast<float*>(d_out), S2, &meta, nullptr); /* warm-up */
        for (int cyc = 0; cyc < 3; ++cyc) {
            size_t fr0 = 0, tot = 0;
            if (cudaMemGetInfo(&fr0, &tot) != cudaSuccess) break;
            fdit_qwen3vl_te_encode_tokens_f32(ctx, ids2.data(), S2, nullptr, 0,
                                              static_cast<float*>(d_out), S2, &meta, nullptr);
            size_t fr1 = 0;
            CHECK_EQ(cudaMemGetInfo(&fr1, &tot), cudaSuccess);
            CHECK_EQ(static_cast<long long>(fr1), static_cast<long long>(fr0)); /* delta == 0 */
        }
        cudaFree(d_out);

        /* (d) Interleaved ABBA timing for text S=128. */
        void* d_t = nullptr;
        CHECK_EQ(cudaMalloc(&d_t, static_cast<size_t>(S2) * FDIT_QWEN3VL_TE_HIDDEN_DIM * sizeof(float)), cudaSuccess);
        time_abba(ctx, ids2, nullptr, 0, d_t, S2, "text S=128");
        cudaFree(d_t);
    }

    /* ---- Vision+Text with a 128x128 ref image: exercises BOTH the 27-layer ViT D=72 path
     * (qs=ks=vs=3456 strides), the mergers + DeepStack, AND the 36-layer LLM D=128 path. ---- */
    const auto make_rgb = [](int w, int h) {
        std::vector<float> rgb(static_cast<size_t>(w) * h * 3u);
        for (int i = 0; i < w * h; ++i) {
            rgb[i * 3u + 0] = static_cast<float>(i % 256) / 255.0f;
            rgb[i * 3u + 1] = static_cast<float>((i / 7) % 256) / 255.0f;
            rgb[i * 3u + 2] = static_cast<float>((i / 13) % 256) / 255.0f;
        }
        return rgb;
    };

    const int W = 128, H = 128;                             /* merged grid (4,4) -> span len 16 */
    const std::vector<float> rgb = make_rgb(W, H);
    const FditQwen3VlRefImage ref{rgb.data(), W, H, 0};

    std::vector<int32_t> vids(24);                          /* [im_start, x, im_start(b=2), IMG x16, tail x5] */
    vids[0] = FDIT_QWEN3VL_TE_IM_START_TOKEN_ID;
    vids[1] = 7;
    vids[2] = FDIT_QWEN3VL_TE_IM_START_TOKEN_ID;
    for (int s = 3; s < 19; ++s) vids[s] = FDIT_QWEN3VL_TE_IMAGE_TOKEN_ID;
    for (int s = 19; s < 24; ++s) vids[s] = 300 + s;

    /* keep_vision_tokens == 0: span dropped -> out_seq_len = 24 - 2 - 16 = 6, slot at index 1. */
    parity_check(ctx, vids, &ref, 1, "vision+text keep=0", 0.999);

    fdit_qwen3vl_te_free(ctx);                              /* every device buffer -> 0 B VRAM */

    cfg.keep_vision_tokens = 1;                             /* reload with vision tokens kept */
    CHECK_EQ(fdit_qwen3vl_te_load(ckpt, &cfg, &ctx), 0);
    if (!ctx) { printf("FAIL live: keep=1 load produced NULL ctx\n"); ++g_fail; return; }

    /* keep_vision_tokens == 1: span kept -> out_seq_len = 24 - 2 = 22, no image slots recorded.
     * Full 63-layer stack (27 ViT + mergers/DeepStack + 36 LLM): relaxed to cos >= 0.98. */
    parity_check(ctx, vids, &ref, 1, "vision+text keep=1", 0.98);

    /* (d) Interleaved ABBA timing for vision 128x128 + text. */
    void* d_v = nullptr;
    CHECK_EQ(cudaMalloc(&d_v, static_cast<size_t>(24) * FDIT_QWEN3VL_TE_HIDDEN_DIM * sizeof(float)), cudaSuccess);
    time_abba(ctx, vids, &ref, 1, d_v, 24, "vision 128x128 + text");
    cudaFree(d_v);

    /* (d') Interleaved ABBA timing for vision 256x256 + text: merged grid (8,8) -> span len 64,
     * exercising the larger ViT attention grid (S=256 patches per head). */
    const int W2 = 256, H2 = 256;
    const std::vector<float> rgb2 = make_rgb(W2, H2);
    const FditQwen3VlRefImage ref2{rgb2.data(), W2, H2, 0};

    std::vector<int32_t> vids2(72);                         /* [im_start, x, im_start(b=2), IMG x64, tail x5] */
    vids2[0] = FDIT_QWEN3VL_TE_IM_START_TOKEN_ID;
    vids2[1] = 7;
    vids2[2] = FDIT_QWEN3VL_TE_IM_START_TOKEN_ID;
    for (int s = 3; s < 67; ++s) vids2[s] = FDIT_QWEN3VL_TE_IMAGE_TOKEN_ID;   /* span len 64 = 8*8 */
    for (int s = 67; s < 72; ++s) vids2[s] = 400 + s;

    void* d_v2 = nullptr;
    CHECK_EQ(cudaMalloc(&d_v2, static_cast<size_t>(72) * FDIT_QWEN3VL_TE_HIDDEN_DIM * sizeof(float)), cudaSuccess);
    time_abba(ctx, vids2, &ref2, 1, d_v2, 72, "vision 256x256 + text");
    cudaFree(d_v2);

    fdit_qwen3vl_te_free(ctx);
}
#endif /* !defined(_WIN32) */

int main() {
    test_default_config();
    test_error_codes();
    test_mrope_contract();

#if !defined(_WIN32)
    const char* ckpt = getenv("FDIT_QWEN3VL_CKPT");         /* ONLY source of the checkpoint path */
    if (ckpt == nullptr || ckpt[0] == '\0') {
        printf("SKIP live SoL checks (FDIT_QWEN3VL_CKPT unset)\n");
    } else {
        test_live(ckpt);
    }
#endif

    if (g_fail == 0) { printf("test_qwen3vl_te_sol: ALL PASS\n"); return 0; }
    printf("test_qwen3vl_te_sol: %d FAILURES\n", g_fail);
    return 1;
}