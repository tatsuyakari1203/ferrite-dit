/*
 * FD-Q21-W4 test suite — Pure-CUDA Qwen3-VL-8B VL Text Encoder.
 *
 * Host-only checks (no GPU required): config defaults, NULL/error-code contract, exact
 * M-RoPE 3-axis position building + interleaved pair mapping, safetensors header smoke on
 * the live checkpoint when present. Device-path checks run only when a CUDA device is visible.
 */
#include "fdit_qwen3vl_te.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#if !defined(_WIN32)
  #include <cuda_runtime.h>
  #include <dlfcn.h>
#endif

static int g_fail = 0;

#define CHECK(cond) do { if (!(cond)) { \
    printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++g_fail; } } while (0)

#define CHECK_EQ(a, b) do { const auto _a = (a); const auto _b = (b); if (_a != _b) { \
    printf("FAIL %s:%d: %s (%lld) != %s (%lld)\n", __FILE__, __LINE__, #a, \
           static_cast<long long>(_a), #b, static_cast<long long>(_b)); ++g_fail; } } while (0)

/* ---- 1. Config defaults ---- */
static void test_default_config() {
    FditQwen3VlTeConfig cfg;
    memset(&cfg, 0xAB, sizeof(cfg));
    fdit_qwen3vl_te_default_config(&cfg);
    CHECK_EQ(cfg.stream_llm_layers, 1);           /* < 450 MiB VRAM streaming default */
    CHECK_EQ(cfg.offload_vit_after_encode, 1);    /* ViT released after each vision encode */
    CHECK_EQ(cfg.keep_vision_tokens, 0);          /* drop image spans for DiT ref_latents */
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

/* ---- 3. M-RoPE 3-axis position builder: text-only ---- */
static void test_mrope_text_only() {
    const int S = 5;
    const int32_t ids[S] = {100, 101, 102, 103, 104};
    std::vector<int32_t> pos(static_cast<size_t>(3) * S, -12345);
    CHECK_EQ(fdit_qwen3vl_te_build_mrope_positions(ids, S, nullptr, nullptr, 0, pos.data()), 0);
    for (int s = 0; s < S; ++s) {
        CHECK_EQ(pos[0 * S + s], s);              /* axis-major layout [3,S] */
        CHECK_EQ(pos[1 * S + s], s);
        CHECK_EQ(pos[2 * S + s], s);
    }
}

/* ---- 4. M-RoPE image spans: T/H/W assignment + off advance rule ----
 * Sequence: [text x2][image span len 6 = gh*gw with grid (2,3)][text x2].
 * Invariant cur == token index at every boundary; image tokens consume positions too.
 * Span [2,8): start=2; T=2+off(0)=2; H=2+row; W=2+col over row-major (row,col), gw=3.
 * Grids are already MERGED dims -> off += max(gh,gw) - (end-start) = max(2,3) - 6 = -3,
 * and trailing TEXT tokens carry the offset: p = cur + off. */
static void test_mrope_image_span() {
    const int S = 10;
    std::vector<int32_t> ids(S);
    for (int i = 0; i < S; ++i) ids[i] = 100 + i;
    for (int s = 2; s < 8; ++s) ids[s] = FDIT_QWEN3VL_TE_IMAGE_TOKEN_ID; /* span [2,8), len 6 */

    const int gh = 2, gw = 3;                     /* gh*gw == 6 == span length */
    std::vector<int32_t> pos(static_cast<size_t>(3) * S, -12345);
    CHECK_EQ(fdit_qwen3vl_te_build_mrope_positions(ids.data(), S, &gh, &gw, 1, pos.data()), 0);

    /* Text before the span: (p,p,p). */
    CHECK_EQ(pos[0 * S + 0], 0); CHECK_EQ(pos[1 * S + 0], 0); CHECK_EQ(pos[2 * S + 0], 0);
    CHECK_EQ(pos[0 * S + 1], 1); CHECK_EQ(pos[1 * S + 1], 1); CHECK_EQ(pos[2 * S + 1], 1);

    /* Image span: T=start+off=2 everywhere; H=2+row; W=2+col; row-major over gw=3. */
    for (int j = 0; j < 6; ++j) {
        const int row = j / gw, col = j % gw;
        CHECK_EQ(pos[0 * S + (2 + j)], 2);
        CHECK_EQ(pos[1 * S + (2 + j)], 2 + row);
        CHECK_EQ(pos[2 * S + (2 + j)], 2 + col);
    }

    /* After the span cur advanced to 8 (image tokens consume positions); off = -3 is carried by
     * trailing TEXT tokens too: p = cur + off -> 8-3 = 5 and 9-3 = 6. */
    CHECK_EQ(pos[0 * S + 8], 5); CHECK_EQ(pos[1 * S + 8], 5); CHECK_EQ(pos[2 * S + 8], 5);
    CHECK_EQ(pos[0 * S + 9], 6); CHECK_EQ(pos[1 * S + 9], 6); CHECK_EQ(pos[2 * S + 9], 6);

    /* Two-image sequence exercises the off advance on the second span. The two IMG runs are
     * separated by ONE text token so the span parser sees two distinct runs (adjacent runs would
     * merge into a single span of length != any grid product).
     * Layout: [text x2][img0 len 6 @ [2,8), grid (2,3)][sep @ 8][img1 len 16 @ [9,25), grid (4,4)]
     *         [text x2 @ 25,26].
     * img0: start=cur=2, off=0 -> T=2,H=2+row,W=2+col; then off += max(2,3)-6 = -3, cur=8.
     * sep@8: p = cur+off = 8-3 = 5; cur=9.
     * img1: start=9, T = 9-3 = 6; H=6+row; W=6+col; then off += max(4,4)-16 = -12 -> -15, cur=25.
     * trailing text: p = cur+off -> 10 and 11. */
    const int S2 = 27;
    std::vector<int32_t> ids2(S2, 500);
    for (int s = 2; s < 8; ++s) ids2[s] = FDIT_QWEN3VL_TE_IMAGE_TOKEN_ID;
    ids2[8] = 501;                                 /* separator: keeps the two spans distinct */
    for (int s = 9; s < 25; ++s) ids2[s] = FDIT_QWEN3VL_TE_IMAGE_TOKEN_ID;
    const int gh2[2] = {2, 4}, gw2[2] = {3, 4};
    std::vector<int32_t> pos2(static_cast<size_t>(3) * S2, -12345);
    CHECK_EQ(fdit_qwen3vl_te_build_mrope_positions(ids2.data(), S2, gh2, gw2, 2, pos2.data()), 0);
    CHECK_EQ(pos2[0 * S2 + 8], 5);                /* separator carries cur+off = 8-3 */
    CHECK_EQ(pos2[1 * S2 + 8], 5);
    CHECK_EQ(pos2[0 * S2 + 9], 6);                /* T of second span start = start(9) + off(-3) */
    CHECK_EQ(pos2[1 * S2 + 9], 6);                /* row=0,col=0 -> H=W=T */
    CHECK_EQ(pos2[2 * S2 + 9], 6);
    CHECK_EQ(pos2[0 * S2 + 10], 6);               /* row=0,col=1 -> W advances */
    CHECK_EQ(pos2[2 * S2 + 10], 7);
    CHECK_EQ(pos2[1 * S2 + 13], 7);               /* j=4 -> row=1,col=0 -> H=6+1 */
    CHECK_EQ(pos2[0 * S2 + 25], 10);              /* trailing text: p = cur(25) + off(-15) */
    CHECK_EQ(pos2[0 * S2 + 26], 11);
}

/* ---- 5. M-RoPE error paths: span/grid mismatch, missing grids, extra grids ---- */
static void test_mrope_errors() {
    const int S = 8;
    std::vector<int32_t> ids(S, 7);
    for (int s = 1; s < 5; ++s) ids[s] = FDIT_QWEN3VL_TE_IMAGE_TOKEN_ID; /* span len 4 */
    std::vector<int32_t> pos(static_cast<size_t>(3) * S);

    const int gh_bad = 3, gw_bad = 3;             /* gh*gw=9 != span len 4 */
    CHECK_EQ(fdit_qwen3vl_te_build_mrope_positions(ids.data(), S, &gh_bad, &gw_bad, 1, pos.data()), -9);

    const int gh_ok = 2, gw_ok = 2;               /* matches span len 4 */
    CHECK_EQ(fdit_qwen3vl_te_build_mrope_positions(ids.data(), S, &gh_ok, nullptr, 1, pos.data()), -1);
    CHECK_EQ(fdit_qwen3vl_te_build_mrope_positions(ids.data(), S, &gh_ok, &gw_ok, 0, pos.data()), -9);
    CHECK_EQ(fdit_qwen3vl_te_build_mrope_positions(ids.data(), S, &gh_ok, &gw_ok, 2, pos.data()), -9);

    const int gh_zero = 0;                        /* degenerate grid entry */
    CHECK_EQ(fdit_qwen3vl_te_build_mrope_positions(ids.data(), S, &gh_zero, &gw_ok, 1, pos.data()), -9);
}

/* ---- 6. Interleaved pair mapping constants: rope_dims=[24,20,20] over 64 pairs ----
 * Pair p takes axis (p < 60 ? p % 3 : T). Verify the induced counts are exactly T:24 H:20 W:20
 * and that H overwrites idx {1,4,...,58}, W overwrites idx {2,5,...,59} (contract). */
static void test_mrope_pair_mapping() {
    int cntT = 0, cntH = 0, cntW = 0;
    for (int p = 0; p < FDIT_QWEN3VL_TE_MROPE_PAIRS_TOTAL; ++p) {
        const int axis = (p < 60) ? (p % 3) : 0;
        if (axis == 0) ++cntT; else if (axis == 1) ++cntH; else ++cntW;
        if (axis == 1) CHECK_EQ(p % 3, 1);        /* H pairs are idx 1,4,...,58 */
        if (axis == 2) CHECK_EQ(p % 3, 2);        /* W pairs are idx 2,5,...,59 */
    }
    CHECK_EQ(cntT, FDIT_QWEN3VL_TE_MROPE_PAIRS_T);
    CHECK_EQ(cntH, FDIT_QWEN3VL_TE_MROPE_PAIRS_H);
    CHECK_EQ(cntW, FDIT_QWEN3VL_TE_MROPE_PAIRS_W);
    CHECK_EQ(cntT + cntH + cntW, FDIT_QWEN3VL_TE_MROPE_PAIRS_TOTAL);
    CHECK_EQ(FDIT_QWEN3VL_TE_HIDDEN_DIM, 4096);
    CHECK_EQ(FDIT_QWEN3VL_TE_IM_START_TOKEN_ID, 151644);
}

/* ---- 7. Optional live safetensors header smoke (no GPU memory committed by load!) ---- */
static void test_live_header_smoke() {
    const char* path = "/home/kari/ComfyUI/models/text_encoders/qwen3vl_8b_int8_convrot.safetensors";
    FILE* f = fopen(path, "rb");
    if (!f) { printf("SKIP live safetensors smoke (%s absent)\n", path); return; }
    fclose(f);

    FditQwen3VlTeConfig cfg;
    fdit_qwen3vl_te_default_config(&cfg);
    FditQwen3VlTe* ctx = nullptr;
    const int32_t rc = fdit_qwen3vl_te_load(path, &cfg, &ctx);
    CHECK_EQ(rc, 0);                              /* full FD-Q21-W4 architecture present */
    if (rc == 0) {
        CHECK(ctx != nullptr);
        fdit_qwen3vl_te_free(ctx);                /* 0 B VRAM committed at load time */
    }

    /* Bad path -> -2 (open failure), garbage header -> -3. */
    FditQwen3VlTe* c2 = nullptr;
    CHECK_EQ(fdit_qwen3vl_te_load("/definitely/not/here.safetensors", &cfg, &c2), -2);

    const char* junk = "/tmp/fdit_q21_w4_junk.safetensors";
    { FILE* jf = fopen(junk, "wb"); if (jf) { fwrite("not a safetensors file at all", 1, 30, jf); fclose(jf); } }
    CHECK_EQ(fdit_qwen3vl_te_load(junk, &cfg, &c2), -3);
    remove(junk);
}

#if !defined(_WIN32)
/* ---- 8. Device-gated live encode smoke (real checkpoint + visible GPU only) ----
 * Calls the five FDIT_API exports and the CUDA runtime DIRECTLY (no dlsym indirection); when the
 * checkpoint or a CUDA device is missing the section SKIPs cleanly instead of failing.
 * Asserts out_seq_len, num_image_slots/image_slots, finiteness (std::isnan) of gathered hidden
 * rows, a warm-up-then-3-cycle cudaMemGetInfo delta==0 check across repeated encodes, and finally
 * a 0 B VRAM leak assertion across fdit_qwen3vl_te_free(). */

static bool qv_all_finite_nonzero(const float* h, size_t n_floats) {
    for (size_t i = 0; i < n_floats; ++i) if (std::isnan(h[i])) return false;
    float abs_sum = 0.0f;
    for (size_t i = 0; i < n_floats; ++i) abs_sum += fabsf(h[i]);
    return std::isfinite(abs_sum) && abs_sum > 0.0f;
}

static void test_device_encode_smoke() {
    const char* path = "/home/kari/ComfyUI/models/text_encoders/qwen3vl_8b_int8_convrot.safetensors";
    FILE* f = fopen(path, "rb");
    if (!f) { printf("SKIP device encode smoke (%s absent)\n", path); return; }
    fclose(f);

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        printf("SKIP device encode smoke (no visible CUDA device)\n");
        return;
    }

    /* Warm up the CUDA context once so MemGetInfo baselines are stable (hygiene rule #4). */
    {
        void* warm = nullptr;
        if (cudaMalloc(&warm, 1024u * 1024u) != cudaSuccess) return;
        cudaFree(warm);
    }
    size_t vram_base = 0, vram_tot = 0;

    FditQwen3VlTeConfig cfg;
    fdit_qwen3vl_te_default_config(&cfg);
    CHECK_EQ(cfg.stream_llm_layers, 1);
    FditQwen3VlTe* ctx = nullptr;
    CHECK_EQ(fdit_qwen3vl_te_load(path, &cfg, &ctx), 0);
    if (!ctx) { printf("FAIL device encode smoke: load produced NULL ctx\n"); ++g_fail; return; }

    /* Case A: text-only prompt with two <|im_start|> anchors; strip before the second one. */
    {
        const int S = 6;
        const int32_t ids[S] = {FDIT_QWEN3VL_TE_IM_START_TOKEN_ID, 1000, 1001,
                                FDIT_QWEN3VL_TE_IM_START_TOKEN_ID, 1002, 1003};
        void* d_out = nullptr;
        CHECK_EQ(cudaMalloc(&d_out, static_cast<size_t>(S) * FDIT_QWEN3VL_TE_HIDDEN_DIM * sizeof(float)), cudaSuccess);
        FditQwen3VlEncodeOutput meta;
        memset(&meta, 0xDD, sizeof(meta));
        const int32_t rc = fdit_qwen3vl_te_encode_tokens_f32(ctx, ids, S, nullptr, 0,
                                                             static_cast<float*>(d_out), S, &meta, nullptr);
        CHECK_EQ(rc, 0);
        CHECK_EQ(meta.out_seq_len, S - 3);       /* tokens from the second im_start onward */
        CHECK_EQ(meta.hidden_dim, FDIT_QWEN3VL_TE_HIDDEN_DIM);
        CHECK_EQ(meta.num_image_slots, 0);
        std::vector<float> h(static_cast<size_t>(meta.out_seq_len) * FDIT_QWEN3VL_TE_HIDDEN_DIM);
        CHECK_EQ(cudaMemcpy(h.data(), d_out,
                            static_cast<size_t>(meta.out_seq_len) * FDIT_QWEN3VL_TE_HIDDEN_DIM * sizeof(float),
                            cudaMemcpyDeviceToHost), cudaSuccess);
        CHECK(qv_all_finite_nonzero(h.data(), h.size()));

        /* Warm up once, then assert cudaMemGetInfo delta == 0 across 3 repeated cycles. */
        fdit_qwen3vl_te_encode_tokens_f32(ctx, ids, S, nullptr, 0,
                                          static_cast<float*>(d_out), S, &meta, nullptr); /* warm-up */
        for (int cyc = 0; cyc < 3; ++cyc) {
            size_t f0 = 0, t0 = 0;
            if (cudaMemGetInfo(&f0, &t0) != cudaSuccess) break;
            fdit_qwen3vl_te_encode_tokens_f32(ctx, ids, S, nullptr, 0,
                                              static_cast<float*>(d_out), S, &meta, nullptr);
            size_t f1 = 0, t1 = 0;
            CHECK_EQ(cudaMemGetInfo(&f1, &t1), cudaSuccess);
            CHECK_EQ(static_cast<long long>(f1), static_cast<long long>(f0)); /* delta == 0 */
        }
        cudaFree(d_out);
    }

    /* Case B: one 64x64 reference image -> merged grid (2,2) -> image span of length 4.
     * Sequence [im_start, x, im_start(b), IMG x4, y]: keep_vision_tokens==0 drops the span and
     * records its surviving index in image_slots[0]. */
    {
        const int W = 64, H = 64;
        std::vector<float> rgb(static_cast<size_t>(W) * H * 3u);
        for (int i = 0; i < W * H; ++i) {
            rgb[i * 3u + 0] = static_cast<float>(i % 256) / 255.0f;
            rgb[i * 3u + 1] = static_cast<float>((i / 7) % 256) / 255.0f;
            rgb[i * 3u + 2] = static_cast<float>((i / 13) % 256) / 255.0f;
        }
        const FditQwen3VlRefImage ref{rgb.data(), W, H, 0};

        const int S = 8;
        std::vector<int32_t> ids(S);
        ids[0] = FDIT_QWEN3VL_TE_IM_START_TOKEN_ID;
        ids[1] = 7;
        ids[2] = FDIT_QWEN3VL_TE_IM_START_TOKEN_ID;   /* b = 2 */
        for (int s = 3; s < 7; ++s) ids[s] = FDIT_QWEN3VL_TE_IMAGE_TOKEN_ID; /* span len 4 = gh*gw */
        ids[7] = 9;

        void* d_out = nullptr;
        CHECK_EQ(cudaMalloc(&d_out, static_cast<size_t>(S) * FDIT_QWEN3VL_TE_HIDDEN_DIM * sizeof(float)), cudaSuccess);
        FditQwen3VlEncodeOutput meta;
        memset(&meta, 0xEE, sizeof(meta));
        const int32_t rc = fdit_qwen3vl_te_encode_tokens_f32(ctx, ids.data(), S, &ref, 1,
                                                             static_cast<float*>(d_out), S, &meta, nullptr);
        CHECK_EQ(rc, 0);
        CHECK_EQ(meta.out_seq_len, 2);               /* surviving: token b + trailing text token */
        CHECK_EQ(meta.num_image_slots, 1);
        CHECK_EQ(meta.image_slots[0], 1);            /* one surviving token precedes the dropped span */
        std::vector<float> h(static_cast<size_t>(meta.out_seq_len) * FDIT_QWEN3VL_TE_HIDDEN_DIM);
        CHECK_EQ(cudaMemcpy(h.data(), d_out,
                            static_cast<size_t>(meta.out_seq_len) * FDIT_QWEN3VL_TE_HIDDEN_DIM * sizeof(float),
                            cudaMemcpyDeviceToHost), cudaSuccess);
        CHECK(qv_all_finite_nonzero(h.data(), h.size()));
        cudaFree(d_out);
    }

    fdit_qwen3vl_te_free(ctx);   /* every device buffer released to 0 B VRAM on this path */

    /* Record the VRAM baseline AFTER freeing the fully warm-up'd context (case A encode + all
     * its buffers): any lazy first-kernel memory pool (~ -2 MiB) has already materialized and
     * been absorbed, so the delta checks below compare like-for-like settled states. */
    CHECK_EQ(cudaMemGetInfo(&vram_base, &vram_tot), cudaSuccess);

    /* 0 B VRAM leak assertion: a short re-encode + free cycle must leave free memory exactly at
     * the settled post-free baseline (no leaked device bytes on any path). */
    {
        const int S = 6;
        const int32_t ids[S] = {FDIT_QWEN3VL_TE_IM_START_TOKEN_ID, 1000, 1001,
                                FDIT_QWEN3VL_TE_IM_START_TOKEN_ID, 1002, 1003};
        void* d_out = nullptr;
        FditQwen3VlEncodeOutput meta;
        const int32_t rc = fdit_qwen3vl_te_load(path, &cfg, &ctx);
        CHECK_EQ(rc, 0);
        if (rc == 0 && ctx) {
            CHECK_EQ(cudaMalloc(&d_out, static_cast<size_t>(S) * FDIT_QWEN3VL_TE_HIDDEN_DIM * sizeof(float)), cudaSuccess);
            CHECK_EQ(fdit_qwen3vl_te_encode_tokens_f32(ctx, ids, S, nullptr, 0,
                                                       static_cast<float*>(d_out), S, &meta, nullptr), 0);
            cudaFree(d_out);
            fdit_qwen3vl_te_free(ctx);
            ctx = nullptr;
        }
    }
    size_t vram_after = 0;
    CHECK_EQ(cudaMemGetInfo(&vram_after, &vram_tot), cudaSuccess);
    CHECK_EQ(static_cast<long long>(vram_after), static_cast<long long>(vram_base));
}
#endif /* !defined(_WIN32) */

int main() {
    test_default_config();
    test_error_codes();
    test_mrope_text_only();
    test_mrope_image_span();
    test_mrope_errors();
    test_mrope_pair_mapping();
    test_live_header_smoke();
#if !defined(_WIN32)
    test_device_encode_smoke();
#endif

    if (g_fail == 0) { printf("test_qwen3vl_te: ALL PASS\n"); return 0; }
    printf("test_qwen3vl_te: %d FAILURES\n", g_fail);
    return 1;
}
