/*
 * Ferrite-DiT FD-Q21-W3 — Qwen-Image-2.1 FunControlNet Union Masked Inpaint Patch verification suite.
 * Zero Python/PyTorch/ComfyUI. CUDA TEST HYGIENE enforced throughout:
 *   (1) host vectors NEVER passed to kernels — always cudaMalloc + cudaMemcpyHostToDevice;
 *   (2) every cudaMemcpy byte count multiplied by sizeof(T);
 *   (3) device output buffers poisoned with a NaN bit-pattern before each call;
 *   (4) one warm-up load/free cycle before cudaMemGetInfo delta assertions across 3 cycles;
 *   (5) std::isnan for NaN checks; NaN/exact comparisons done via uint32_t bit patterns.
 */

#include "fdit_qwen21_fun_ctrl.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_failures = 0;
int g_checks = 0;

#define CHECK(cond, ...) do { ++g_checks; if (!(cond)) { ++g_failures; \
    std::printf("  FAIL [%s:%d]: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

#define CHECK_EQ_U32(got, want, what) do { ++g_checks; uint32_t g_ = fc_bits(got), w_ = fc_bits(want); \
    if (g_ != w_) { ++g_failures; std::printf("  FAIL [%s:%d]: %s got bits 0x%08X want 0x%08X\n", \
        __FILE__, __LINE__, what, g_, w_); } } while (0)

/* ---- hygiene (5): NaN-bit-safe exact float comparison via uint32_t ---- */
inline uint32_t fc_bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
inline bool fc_bit_equal(float a, float b) { return fc_bits(a) == fc_bits(b); }

struct Rng {
    uint64_t s = 0x9E3779B97F4A7C15ull;
    float next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return ((float)((s >> 11) & ((1ull << 53) - 1))) * (1.0f / 9007199254740992.0f) - 1.0f; }
};

#define FC_CUDA_OK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { ++g_failures; \
    std::printf("  FAIL [%s:%d]: %s -> %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(e_)); } } while (0)

/* RAII device allocator: guarantees 0B VRAM leak on every path (including failures). */
struct DevAlloc {
    std::vector<void*> bufs;
    ~DevAlloc() { for (void* p : bufs) if (p) cudaFree(p); bufs.clear(); }
    void* raw(size_t bytes) { void* p = nullptr; FC_CUDA_OK(cudaMalloc(&p, bytes)); bufs.push_back(p); return p; }
    float* f32(size_t n) { return static_cast<float*>(raw(n * sizeof(float))); }
};

/* Poison a device buffer with a known NaN bit pattern (uploaded H2D once, then D2D — never kernel args from host!). */
struct PoisonPool {
    float* d_nan = nullptr;
    size_t cap_bytes = 0;               /* device poison buffer grows to the largest poisoned extent */
    uint32_t nan_bits = 0x7FC0DECAu;   /* quiet NaN payload — compared via uint32_t per hygiene (5) */
    ~PoisonPool() { if (d_nan) cudaFree(d_nan); }
    bool ensure(size_t bytes) {         /* NEVER copy more bytes than the source buffer actually holds! */
        if (bytes <= cap_bytes) return true;
        std::vector<float> fill(bytes / sizeof(float) + 1);
        float nan_f; std::memcpy(&nan_f, &nan_bits, 4);
        for (float& f : fill) f = nan_f;
        float* nd = nullptr;
        if (cudaMalloc(&nd, fill.size() * sizeof(float)) != cudaSuccess) return false;
        if (cudaMemcpy(nd, fill.data(), fill.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) { cudaFree(nd); return false; }
        if (d_nan) cudaFree(d_nan);     /* free old only AFTER new upload succeeds: no leak on failure */
        d_nan = nd; cap_bytes = fill.size() * sizeof(float);
        return true;
    }
    bool init() {
        if (!ensure(sizeof(float))) return false;
        float back = 0.0f;              /* verify pattern round-trips and IS a NaN (std::isnan + uint32_t bits) */
        if (cudaMemcpy(&back, d_nan, sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        return std::isnan(back) && fc_bits(back) == nan_bits;
    }
    void poison(void* dst, size_t bytes) { if (dst && bytes && ensure(bytes)) FC_CUDA_OK(cudaMemcpy(dst, d_nan, bytes, cudaMemcpyDeviceToDevice)); }
};

bool file_exists(const char* path) {
    std::FILE* f = std::fopen(path, "rb");
    if (f) { std::fclose(f); return true; }
    return false;
}

const char* const kStPath = "/home/kari/ComfyUI/models/model_patches/qwen_image_2.1_fun_controlnet_union_int8_convrot.safetensors";

/* ------------------------------ Test 1: default config ------------------------------ */
void test_default_config() {
    std::printf("[test] default_config\n");
    FditQwen21FunCtrlConfig cfg;
    std::memset(&cfg, 0xAB, sizeof(cfg));           /* dirty first: defaults must overwrite everything */
    fdit_qwen21_fun_ctrl_default_config(&cfg);
    CHECK(cfg.stream_blocks_low_vram == 1, "stream_blocks_low_vram default should be 1 (~420 MiB VRAM), got %d", cfg.stream_blocks_low_vram);
    CHECK(fc_bit_equal(cfg.strength, 1.0f), "strength default should be exactly 1.0f");
    CHECK(fc_bit_equal(cfg.start_percent, 0.0f), "start_percent default should be exactly 0.0f");
    CHECK(fc_bit_equal(cfg.end_percent, 0.85f), "end_percent default should be exactly 0.85f");
    for (int i = 0; i < 4; ++i) CHECK(fc_bit_equal(cfg.reserved[i], 0.0f), "reserved[%d] should be zero", i);
    fdit_qwen21_fun_ctrl_default_config(nullptr);   /* NULL-safe no-op: must not crash */
    CHECK(true, "default_config(NULL) survived");
}

/* ------------------------------ Test 2: NULL / error codes ------------------------------ */
void test_error_codes(PoisonPool& poison, DevAlloc& dev) {
    std::printf("[test] error codes & NULL handling\n");
    FditQwen21FunCtrl* ctx = reinterpret_cast<FditQwen21FunCtrl*>(0xDEADBEEF);

    CHECK(fdit_qwen21_fun_ctrl_load(nullptr, nullptr, &ctx) == FDIT_QWEN21_FUN_CTRL_ERR_ARG, "load(NULL path) -> ERR_ARG");
    CHECK(fdit_qwen21_fun_ctrl_load("", nullptr, &ctx) == FDIT_QWEN21_FUN_CTRL_ERR_ARG, "load(empty path) -> ERR_ARG");
    CHECK(fdit_qwen21_fun_ctrl_load("/definitely/not/here/fun_ctrl.safetensors", nullptr, &ctx) == FDIT_QWEN21_FUN_CTRL_ERR_IO, "load(missing file) -> ERR_IO");
    CHECK(fdit_qwen21_fun_ctrl_load(kStPath, nullptr, nullptr) == FDIT_QWEN21_FUN_CTRL_ERR_ARG, "load(NULL out_ctx) -> ERR_ARG");

    FditQwen21FunCtrlConfig bad;
    fdit_qwen21_fun_ctrl_default_config(&bad);
    bad.stream_blocks_low_vram = 2;
    CHECK(fdit_qwen21_fun_ctrl_load(kStPath, &bad, &ctx) == FDIT_QWEN21_FUN_CTRL_ERR_ARG, "load(bad stream mode) -> ERR_ARG");
    fdit_qwen21_fun_ctrl_default_config(&bad);
    bad.start_percent = 0.9f; bad.end_percent = 0.1f;
    CHECK(fdit_qwen21_fun_ctrl_load(kStPath, &bad, &ctx) == FDIT_QWEN21_FUN_CTRL_ERR_ARG, "load(start>end) -> ERR_ARG");

    fdit_qwen21_fun_ctrl_free(nullptr);             /* NULL-safe */
    CHECK(true, "free(NULL) survived");

    float* a = dev.f32(64); float* b = dev.f32(64); float* c = dev.f32(64); float* d = dev.f32(64);
    if (!a || !b || !c || !d) return;
    CHECK(fdit_qwen21_fun_ctrl_prepare_inpaint_image_f32(nullptr, b, 4, 4, c, d, 2, 2, nullptr) == FDIT_QWEN21_FUN_CTRL_ERR_ARG, "prepare(NULL src) -> ERR_ARG");
    CHECK(fdit_qwen21_fun_ctrl_prepare_inpaint_image_f32(a, b, 0, 4, c, d, 2, 2, nullptr) == FDIT_QWEN21_FUN_CTRL_ERR_ARG, "prepare(width=0) -> ERR_ARG");
    CHECK(fdit_qwen21_fun_ctrl_prepare_inpaint_image_f32(a, b, 4, 4, c, d, -1, 2, nullptr) == FDIT_QWEN21_FUN_CTRL_ERR_ARG, "prepare(h_lat=-1) -> ERR_ARG");
    CHECK(fdit_qwen21_fun_ctrl_pack_129_f32(a, nullptr, c, 4, 4, d, nullptr) == FDIT_QWEN21_FUN_CTRL_ERR_ARG, "pack(NULL keep) -> ERR_ARG");
    CHECK(fdit_qwen21_fun_ctrl_pack_129_f32(a, b, nullptr, 4, 4, d, nullptr) == FDIT_QWEN21_FUN_CTRL_ERR_ARG, "pack(NULL inpaint) -> ERR_ARG");
    CHECK(fdit_qwen21_fun_ctrl_pack_129_f32(a, b, c, 0, 4, d, nullptr) == FDIT_QWEN21_FUN_CTRL_ERR_ARG, "pack(h_lat=0) -> ERR_ARG");
    /* pack with NULL control_64 is LEGAL (zeros) — verified in the exactness test below. */
    CHECK(fdit_qwen21_fun_ctrl_step_block_f32(nullptr, 0, 0.5f, 0.0f, 1.0f, a, b, c, d, 4, 0, a + 8, b + 8, nullptr)
          == FDIT_QWEN21_FUN_CTRL_ERR_ARG, "step(NULL ctx) -> ERR_ARG");
    (void)poison;
}

/* ------------------------------ Test 3: prepare_inpaint_image_f32 exactness ------------------------------ */
void test_prepare_inpaint_exact(DevAlloc& dev) {
    std::printf("[test] prepare_inpaint_image_f32 exactness (mid-gray fill + nearest keep_1)\n");
    const int W = 37, H = 23;            /* deliberately NON-divisible latent sizes to exercise nearest mapping */
    const int h_lat = 5, w_lat = 7;
    const size_t npix = (size_t)W * H;

    std::vector<float> src(npix * 3), mask(npix);
    Rng rng;
    for (size_t i = 0; i < npix * 3; ++i) src[i] = rng.next() * 0.9f;         /* [-0.9,0.9] within [-1,1] */
    for (size_t i = 0; i < npix; ++i) {
        const float pick = rng.next();
        mask[i] = (pick < -0.3f) ? -0.1f : (pick < 0.0f ? 0.5f : (pick < 0.3f ? 0.49999f : 2.0f));
    }
    mask[7] = 0.5f;                       /* EXACT threshold must count as regen (>=) */

    float *d_src = dev.f32(npix * 3), *d_mask = dev.f32(npix),
          *d_out = dev.f32(npix * 3), *d_keep = dev.f32((size_t)h_lat * w_lat);
    if (!d_src || !d_mask || !d_out || !d_keep) return;

    /* hygiene (1)+(2): host vectors go to the GPU ONLY via cudaMemcpy with sizeof-scaled byte counts. */
    FC_CUDA_OK(cudaMemcpy(d_src, src.data(), src.size() * sizeof(float), cudaMemcpyHostToDevice));
    FC_CUDA_OK(cudaMemcpy(d_mask, mask.data(), mask.size() * sizeof(float), cudaMemcpyHostToDevice));

    PoisonPool poison_local;             /* local poison pool for this test's outputs */
    if (!poison_local.init()) { CHECK(false, "poison pool init"); return; }
    poison_local.poison(d_out, d_out ? (npix * 3 * sizeof(float)) : 0);   /* hygiene (3) */
    poison_local.poison(d_keep, (size_t)h_lat * w_lat * sizeof(float));

    const int rc = fdit_qwen21_fun_ctrl_prepare_inpaint_image_f32(
        d_src, d_mask, W, H, d_out, d_keep, h_lat, w_lat, nullptr);
    CHECK(rc == FDIT_QWEN21_FUN_CTRL_OK, "prepare rc=%d want OK(0)", rc);
    FC_CUDA_OK(cudaDeviceSynchronize());

    std::vector<float> out(npix * 3), keep((size_t)h_lat * w_lat);
    FC_CUDA_OK(cudaMemcpy(out.data(), d_out, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    FC_CUDA_OK(cudaMemcpy(keep.data(), d_keep, keep.size() * sizeof(float), cudaMemcpyDeviceToHost));

    /* Pixel-exact: regen pixels are mid-gray 0.5f on ALL channels; kept pixels are bit-identical to src. */
    size_t n_regen = 0;
    for (size_t i = 0; i < npix; ++i) {
        const bool regen = (mask[i] >= 0.5f);
        if (regen) ++n_regen;
        for (int c = 0; c < 3; ++c) {
            const float got = out[i * 3 + c];
            CHECK(!std::isnan(got), "out pixel %zu ch %d is NaN", i, c);
            if (regen) CHECK_EQ_U32(got, 0.5f, "regen mid-gray fill");       /* 0.5 == 0.0 in [-1,1]! */
            else       CHECK_EQ_U32(got, src[i * 3 + c], "kept pixel passthrough");
        }
    }
    CHECK(n_regen > 0 && n_regen < npix, "test data should mix regen/kept pixels (got %zu/%zu)", n_regen, npix);

    /* keep_1 = 1.0f - nearest(regen): mirror the device nearest formula EXACTLY on the host. */
    for (int ly = 0; ly < h_lat; ++ly) {
        for (int lx = 0; lx < w_lat; ++lx) {
            int sy = (int)(((float)ly + 0.5f) * ((float)H / (float)h_lat));
            int sx = (int)(((float)lx + 0.5f) * ((float)W / (float)w_lat));
            if (sy >= H) sy = H - 1;
            if (sy < 0) sy = 0;
            if (sx >= W) sx = W - 1;
            if (sx < 0) sx = 0;
            const float rs = (mask[(size_t)sy * W + sx] >= 0.5f) ? 1.0f : 0.0f;
            const float want = 1.0f - rs;                                   /* NO polarity inversion! */
            CHECK_EQ_U32(keep[(size_t)ly * w_lat + lx], want, "keep_1 nearest exactness");
        }
    }
}

/* ------------------------------ Test 4: pack_129_f32 exact channel order ------------------------------ */
void test_pack_129_exact(DevAlloc& dev) {
    std::printf("[test] pack_129_f32 channel order [control_64 | keep_1 | inpaint_64]\n");
    const int h = 6, w = 5;
    const size_t plane = (size_t)h * w;                 /* 30 floats per channel plane */

    std::vector<float> ctrl(64 * plane), inpaint(64 * plane), keep(plane);
    Rng rng;
    for (size_t i = 0; i < ctrl.size(); ++i)    ctrl[i] = -1.0f - (float)i * 1e-3f;      /* distinctive negatives */
    for (size_t i = 0; i < inpaint.size(); ++i) inpaint[i] = 1.0f + (float)i * 1e-3f;    /* distinctive positives */
    for (size_t i = 0; i < plane; ++i)          keep[i] = (float)(i % 2);                /* exact 0/1 markers */

    float *d_ctrl = dev.f32(ctrl.size()), *d_inpaint = dev.f32(inpaint.size()),
          *d_keep = dev.f32(plane), *d_out_null = dev.f32(129 * plane), *d_out_full = dev.f32(129 * plane);
    if (!d_ctrl || !d_inpaint || !d_keep || !d_out_null || !d_out_full) return;

    FC_CUDA_OK(cudaMemcpy(d_ctrl, ctrl.data(), ctrl.size() * sizeof(float), cudaMemcpyHostToDevice));
    FC_CUDA_OK(cudaMemcpy(d_inpaint, inpaint.data(), inpaint.size() * sizeof(float), cudaMemcpyHostToDevice));
    FC_CUDA_OK(cudaMemcpy(d_keep, keep.data(), keep.size() * sizeof(float), cudaMemcpyHostToDevice));

    PoisonPool poison_local;
    if (!poison_local.init()) { CHECK(false, "poison pool init"); return; }
    poison_local.poison(d_out_null, 129 * plane * sizeof(float));   /* hygiene (3): detect stale/unwritten channels */
    poison_local.poison(d_out_full, 129 * plane * sizeof(float));

    int rc = fdit_qwen21_fun_ctrl_pack_129_f32(nullptr /* NULL control -> zeros */, d_keep, d_inpaint, h, w, d_out_null, nullptr);
    CHECK(rc == FDIT_QWEN21_FUN_CTRL_OK, "pack(NULL control) rc=%d want OK", rc);
    rc = fdit_qwen21_fun_ctrl_pack_129_f32(d_ctrl, d_keep, d_inpaint, h, w, d_out_full, nullptr);
    CHECK(rc == FDIT_QWEN21_FUN_CTRL_OK, "pack(full control) rc=%d want OK", rc);
    FC_CUDA_OK(cudaDeviceSynchronize());

    std::vector<float> out_null(129 * plane), out_full(129 * plane);
    FC_CUDA_OK(cudaMemcpy(out_null.data(), d_out_null, out_null.size() * sizeof(float), cudaMemcpyDeviceToHost));
    FC_CUDA_OK(cudaMemcpy(out_full.data(), d_out_full, out_full.size() * sizeof(float), cudaMemcpyDeviceToHost));

    for (size_t c = 0; c < 129; ++c) {
        for (size_t j = 0; j < plane; ++j) {
            const size_t idx = c * plane + j;
            float want_null, want_full;
            if (c < 64)       { want_null = 0.0f;                  want_full = ctrl[c * plane + j]; }
            else if (c == 64) { want_null = keep[j];               want_full = keep[j]; }
            else              { want_null = inpaint[(c - 65) * plane + j]; want_full = inpaint[(c - 65) * plane + j]; }
            CHECK_EQ_U32(out_null[idx], want_null, "NULL-control packed channel order exactness");
            CHECK_EQ_U32(out_full[idx], want_full, "packed channel order exactness");
        }
        if (g_failures > 40) { std::printf("  ...too many pack failures, aborting sweep\n"); break; }
    }
}

/* ------------------------------ Test 5: live gating / no-op / injection (optional safetensors) ------------------------------ */
void test_live_gating(PoisonPool& poison) {
    std::printf("[test] live step_block gating (odd no-op / sigma window / even injection)\n");
    if (!file_exists(kStPath)) { std::printf("  SKIP: %s not present\n", kStPath); return; }

    FditQwen21FunCtrl* ctx = nullptr;
    int rc = fdit_qwen21_fun_ctrl_load(kStPath, nullptr /* default cfg: stream mode ~420 MiB */, &ctx);
    CHECK(rc == FDIT_QWEN21_FUN_CTRL_OK, "load(%s) rc=%d want OK", kStPath, rc);
    if (rc != FDIT_QWEN21_FUN_CTRL_OK || !ctx) return;

    const int T = 4;                       /* tiny token count keeps the live pass fast */
    DevAlloc dev;
    float* tok      = dev.f32((size_t)T * 129);
    float* pristine = dev.f32((size_t)T * 4096);
    float* mod      = dev.f32((size_t)T * 6 * 4096);
    float* rope     = dev.f32((size_t)T * 128);
    float* c_state  = dev.f32((size_t)T * 4096);
    float* x_inout  = dev.f32((size_t)T * 4096);
    if (!tok || !pristine || !mod || !rope || !c_state || !x_inout) { fdit_qwen21_fun_ctrl_free(ctx); return; }

    Rng rng;
    std::vector<float> h_tok((size_t)T * 129), h_pri((size_t)T * 4096), h_mod((size_t)T * 6 * 4096), h_rope((size_t)T * 128);
    for (float& f : h_tok) f = rng.next() * 0.1f;
    for (float& f : h_pri) f = rng.next() * 0.1f;
    for (float& f : h_mod) f = rng.next() * 0.05f;                       /* small modulation rows */
    for (int t = 0; t < T; ++t) {                                        /* real cos/sin rope pairs */
        for (int j = 0; j < 64; ++j) {
            const float th = rng.next() * 3.14159f;
            h_rope[(size_t)t * 128 + j]      = std::cos(th);
            h_rope[(size_t)t * 128 + 64 + j] = std::sin(th);
        }
    }
    FC_CUDA_OK(cudaMemcpy(tok, h_tok.data(), h_tok.size() * sizeof(float), cudaMemcpyHostToDevice));
    FC_CUDA_OK(cudaMemcpy(pristine, h_pri.data(), h_pri.size() * sizeof(float), cudaMemcpyHostToDevice));
    FC_CUDA_OK(cudaMemcpy(mod, h_mod.data(), h_mod.size() * sizeof(float), cudaMemcpyHostToDevice));
    FC_CUDA_OK(cudaMemcpy(rope, h_rope.data(), h_rope.size() * sizeof(float), cudaMemcpyHostToDevice));
    FC_CUDA_OK(cudaMemset(c_state, 0, (size_t)T * 4096 * sizeof(float)));

    /* Distinctive pattern P for x_inout so bit-exact no-op checks are meaningful. */
    std::vector<float> pat((size_t)T * 4096);
    for (size_t i = 0; i < pat.size(); ++i) pat[i] = 0.25f + (float)(i % 977) * 1e-4f;
    FC_CUDA_OK(cudaMemcpy(x_inout, pat.data(), pat.size() * sizeof(float), cudaMemcpyHostToDevice));

    const float lo = 0.1f, hi = 0.8f;

    /* (a) ODD base blocks: exact bit-preserving no-ops on x_inout AND c_state. */
    const int odd_idx[] = {1, 3, 31};
    for (int idx : odd_idx) {
        poison.poison(x_inout, pat.size() * sizeof(float));              /* hygiene (3) */
        FC_CUDA_OK(cudaMemcpy(x_inout, pat.data(), pat.size() * sizeof(float), cudaMemcpyHostToDevice));
        rc = fdit_qwen21_fun_ctrl_step_block_f32(ctx, idx, 0.5f, lo, hi, pristine, tok, mod, rope, T, 0, c_state, x_inout, nullptr);
        CHECK(rc == FDIT_QWEN21_FUN_CTRL_OK, "odd idx=%d rc=%d want OK", idx, rc);
        FC_CUDA_OK(cudaDeviceSynchronize());
        std::vector<float> back(pat.size());
        FC_CUDA_OK(cudaMemcpy(back.data(), x_inout, back.size() * sizeof(float), cudaMemcpyDeviceToHost));
        bool same = true;
        for (size_t i = 0; i < back.size(); ++i) if (!fc_bit_equal(back[i], pat[i])) { same = false; break; }
        CHECK(same, "odd idx=%d must be a bit-exact x_inout no-op", idx);
        std::vector<float> cs((size_t)T * 4096);
        FC_CUDA_OK(cudaMemcpy(cs.data(), c_state, cs.size() * sizeof(float), cudaMemcpyDeviceToHost));
        bool czero = true;
        for (float f : cs) if (fc_bits(f) != 0u) { czero = false; break; }   /* NaN-bit-safe zero check via uint32_t */
        CHECK(czero, "odd idx=%d must not touch c_state", idx);
    }

    /* (b) EVEN block but sigma OUTSIDE [lo,hi]: exact bit-preserving no-op. */
    for (float sig : {lo - 0.05f, hi + 0.05f}) {
        FC_CUDA_OK(cudaMemcpy(x_inout, pat.data(), pat.size() * sizeof(float), cudaMemcpyHostToDevice));
        rc = fdit_qwen21_fun_ctrl_step_block_f32(ctx, 0, sig, lo, hi, pristine, tok, mod, rope, T, 0, c_state, x_inout, nullptr);
        CHECK(rc == FDIT_QWEN21_FUN_CTRL_OK, "sigma=%.3f out-of-window rc=%d want OK", sig, rc);
        FC_CUDA_OK(cudaDeviceSynchronize());
        std::vector<float> back(pat.size());
        FC_CUDA_OK(cudaMemcpy(back.data(), x_inout, back.size() * sizeof(float), cudaMemcpyDeviceToHost));
        bool same = true;
        for (size_t i = 0; i < back.size(); ++i) if (!fc_bit_equal(back[i], pat[i])) { same = false; break; }
        CHECK(same, "sigma=%.3f outside window must be bit-exact no-op", sig);
    }

    /* (c) Inclusive boundary: sigma == sigma_high is ACTIVE (runs block 0 seeding + injection). */
    FC_CUDA_OK(cudaMemset(c_state, 0, (size_t)T * 4096 * sizeof(float)));
    FC_CUDA_OK(cudaMemcpy(x_inout, pat.data(), pat.size() * sizeof(float), cudaMemcpyHostToDevice));
    rc = fdit_qwen21_fun_ctrl_step_block_f32(ctx, 0, hi /* == sigma_high -> inclusive */, lo, hi,
                                             pristine, tok, mod, rope, T, 0, c_state, x_inout, nullptr);
    CHECK(rc == FDIT_QWEN21_FUN_CTRL_OK, "even idx=0 sigma==high rc=%d want OK", rc);
    FC_CUDA_OK(cudaDeviceSynchronize());

    std::vector<float> xin(pat.size()), cs((size_t)T * 4096);
    FC_CUDA_OK(cudaMemcpy(xin.data(), x_inout, xin.size() * sizeof(float), cudaMemcpyDeviceToHost));
    FC_CUDA_OK(cudaMemcpy(cs.data(), c_state, cs.size() * sizeof(float), cudaMemcpyDeviceToHost));
    bool all_fin = true, changed = false, seeded_nonzero = false;
    for (size_t i = 0; i < xin.size(); ++i) {
        if (std::isnan(xin[i]) || std::isinf(xin[i])) all_fin = false;      /* hygiene (5): std::isnan first */
        if (!fc_bit_equal(xin[i], pat[i])) changed = true;                  /* uint32_t bit comparison */
    }
    for (float f : cs) { if (std::isnan(f) || std::isinf(f)) all_fin = false; if (fc_bits(f) != 0u) seeded_nonzero = true; }
    CHECK(all_fin, "block-0 injection outputs must be finite (no NaN/Inf)");
    CHECK(changed, "active even block must modify x_inout (x += strength*after_proj(c))");
    CHECK(seeded_nonzero, "block 0 must seed c_state via control_img_in+before_proj+x_pristine");

    /* (d) Second even block smoke test (b=1): still finite after state commit. */
    rc = fdit_qwen21_fun_ctrl_step_block_f32(ctx, 2, 0.5f, lo, hi, pristine, tok, mod, rope, T, 0, c_state, x_inout, nullptr);
    CHECK(rc == FDIT_QWEN21_FUN_CTRL_OK, "even idx=2 rc=%d want OK", rc);
    FC_CUDA_OK(cudaDeviceSynchronize());
    FC_CUDA_OK(cudaMemcpy(xin.data(), x_inout, xin.size() * sizeof(float), cudaMemcpyDeviceToHost));
    all_fin = true;
    for (float f : xin) if (std::isnan(f) || std::isinf(f)) all_fin = false;
    CHECK(all_fin, "block-1 injection outputs must be finite");

    /* (d2) prefix_len semantics: mutating PREFIX control tokens must leave block-0 outputs bit-identical */
    {
        const size_t vec_sz = (size_t)T * 4096;
        auto run_prefixed = [&](const std::vector<float>& tok_h, std::vector<float>& ox, std::vector<float>& ocs) {
            FC_CUDA_OK(cudaMemcpy(tok, tok_h.data(), tok_h.size() * sizeof(float), cudaMemcpyHostToDevice));
            FC_CUDA_OK(cudaMemset(c_state, 0, vec_sz * sizeof(float)));
            FC_CUDA_OK(cudaMemcpy(x_inout, pat.data(), pat.size() * sizeof(float), cudaMemcpyHostToDevice));
            const int rcx = fdit_qwen21_fun_ctrl_step_block_f32(ctx, 0, 0.5f, lo, hi, pristine, tok, mod, rope, T, 2 /* prefix_len */, c_state, x_inout, nullptr);
            CHECK(rcx == FDIT_QWEN21_FUN_CTRL_OK, "prefixed step rc=%d want OK", rcx);
            FC_CUDA_OK(cudaDeviceSynchronize());
            FC_CUDA_OK(cudaMemcpy(ox.data(), x_inout, ox.size() * sizeof(float), cudaMemcpyDeviceToHost));
            FC_CUDA_OK(cudaMemcpy(ocs.data(), c_state, ocs.size() * sizeof(float), cudaMemcpyDeviceToHost));
        };
        std::vector<float> tokA = h_tok, tokB = h_tok;
        for (int i = 0; i < 2 * 129; ++i) tokB[i] += 3.75f;   /* mutate prefix rows only */
        std::vector<float> xA(vec_sz), xB(vec_sz), cA(vec_sz), cB(vec_sz);
        run_prefixed(tokA, xA, cA);
        run_prefixed(tokB, xB, cB);
        bool same_x = true, same_c = true;
        for (size_t i = 0; i < vec_sz; ++i) {
            if (!fc_bit_equal(xA[i], xB[i])) same_x = false;   /* uint32_t bit comparison per hygiene (5) */
            if (!fc_bit_equal(cA[i], cB[i])) same_c = false;
        }
        CHECK(same_x && same_c, "mutating prefix control tokens must not change block-0 outputs (bit-exact)");
    }

    fdit_qwen21_fun_ctrl_free(ctx);

    /* (e) 0B VRAM leak: warm-up cycle FIRST (hygiene 4), then 3 measured load/free cycles via cudaMemGetInfo. */
    struct Cycle { size_t before = 0, after = 0; };
    auto run_cycle = [](Cycle& c) {
        cudaMemGetInfo(&c.before, nullptr);
        FditQwen21FunCtrl* cx = nullptr;
        const int r = fdit_qwen21_fun_ctrl_load(kStPath, nullptr, &cx);
        fdit_qwen21_fun_ctrl_free(cx);
        cudaDeviceSynchronize();
        cudaMemGetInfo(&c.after, nullptr);
        return r;
    };
    Cycle warm{};
    CHECK(run_cycle(warm) == FDIT_QWEN21_FUN_CTRL_OK, "warm-up load/free cycle rc");
    for (int cyc = 0; cyc < 3; ++cyc) {
        Cycle c{};
        CHECK(run_cycle(c) == FDIT_QWEN21_FUN_CTRL_OK, "leak cycle %d rc", cyc);
        const long long drift = (long long)c.before - (long long)c.after;   /* >0 means memory lost */
        std::printf("  cycle %d: free_before=%zu free_after=%zu drift=%lld B\n", cyc, c.before, c.after, drift);
        CHECK(drift <= (8ll << 20), "cycle %d lost %lld B (>8 MiB slack) — VRAM leak", cyc, drift);
    }
}

/* ------------------------------ Test 6 (FD-Q21-W3b): real-checkpoint 16-block latency + step-path VRAM leak ------------------------------ */
void test_latency_and_leak(PoisonPool& poison, DevAlloc& dev) {
    std::printf("[test] 16-block latency (<500 ms @ T=20 prefix_len=4 resident) + step-path 0B VRAM leak cycles\n");
    if (!file_exists(kStPath)) { std::printf("  SKIP: %s not present\n", kStPath); return; }

    const float lo = 0.0f, hi = 1.0f;         /* wide sigma window: EVERY even block is active */

    /* ---- Part A: RESIDENT-mode single sweep over all 16 control blocks (even base idx 0..30). ----
     * Resident arenas mean the timed path performs ZERO PCIe weight staging -> pure Tensor-Core latency. */
    FditQwen21FunCtrlConfig cfg;
    fdit_qwen21_fun_ctrl_default_config(&cfg);
    cfg.stream_blocks_low_vram = 0;
    FditQwen21FunCtrl* ctx = nullptr;
    int rc = fdit_qwen21_fun_ctrl_load(kStPath, &cfg, &ctx);
    CHECK(rc == FDIT_QWEN21_FUN_CTRL_OK, "resident load rc=%d want OK", rc);
    if (rc != FDIT_QWEN21_FUN_CTRL_OK || !ctx) { fdit_qwen21_fun_ctrl_free(ctx); return; }

    const int T = 20, PL = 4;                 /* contract point: T=20 tokens, prefix_len=4 */
    float* tok      = dev.f32((size_t)T * 129);
    float* pristine = dev.f32((size_t)T * 4096);
    float* mod      = dev.f32((size_t)T * 6 * 4096);
    float* rope     = dev.f32((size_t)T * 128);
    float* c_state  = dev.f32((size_t)T * 4096);
    float* x_inout  = dev.f32((size_t)T * 4096);
    if (!tok || !pristine || !mod || !rope || !c_state || !x_inout) { fdit_qwen21_fun_ctrl_free(ctx); return; }

    Rng rng;                                  /* hygiene (1)+(2): host vectors -> device ONLY via cudaMemcpy*sizeof(T) */
    std::vector<float> h_tok((size_t)T * 129), h_pri((size_t)T * 4096), h_mod((size_t)T * 6 * 4096), h_rope((size_t)T * 128);
    for (float& f : h_tok) f = rng.next() * 0.1f;
    for (float& f : h_pri) f = rng.next() * 0.1f;
    for (float& f : h_mod) f = rng.next() * 0.05f;
    for (int t = 0; t < T; ++t) {
        for (int j = 0; j < 64; ++j) {
            const float th = rng.next() * 3.14159f;
            h_rope[(size_t)t * 128 + j]      = std::cos(th);
            h_rope[(size_t)t * 128 + 64 + j] = std::sin(th);
        }
    }
    FC_CUDA_OK(cudaMemcpy(tok, h_tok.data(), h_tok.size() * sizeof(float), cudaMemcpyHostToDevice));
    FC_CUDA_OK(cudaMemcpy(pristine, h_pri.data(), h_pri.size() * sizeof(float), cudaMemcpyHostToDevice));
    FC_CUDA_OK(cudaMemcpy(mod, h_mod.data(), h_mod.size() * sizeof(float), cudaMemcpyHostToDevice));
    FC_CUDA_OK(cudaMemcpy(rope, h_rope.data(), h_rope.size() * sizeof(float), cudaMemcpyHostToDevice));

    auto run_pass = [&]() {
        for (int idx = 0; idx <= 30; idx += 2) {
            const int r = fdit_qwen21_fun_ctrl_step_block_f32(ctx, idx, 0.5f, lo, hi,
                                                              pristine, tok, mod, rope, T, PL, c_state, x_inout, nullptr);
            CHECK(r == FDIT_QWEN21_FUN_CTRL_OK, "resident pass step idx=%d rc=%d want OK", idx, r);
        }
        FC_CUDA_OK(cudaDeviceSynchronize());
    };

    poison.poison(c_state, (size_t)T * 4096 * sizeof(float));   /* hygiene (3): NaN-poison outputs before every pass */
    FC_CUDA_OK(cudaMemset(x_inout, 0, (size_t)T * 4096 * sizeof(float)));   /* x_inout is += acc: zero-init, not NaN-poison */
    run_pass();                                    /* warm-up #1: cuBLASLt heuristics/JIT + workspace growth */
    run_pass();                                    /* warm-up #2: never time a cold pipeline (hygiene rule 4 spirit) */

    const auto t_start = std::chrono::steady_clock::now();
    run_pass();                                    /* TIMED pass */
    const double elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    std::printf("  16-block resident pass @T=%d prefix_len=%d: %.2f ms\n", T, PL, elapsed_ms);
    CHECK(elapsed_ms < 500.0, "16-block latency %.2f ms must be < 500 ms (T=20, prefix_len=4)", elapsed_ms);

    /* Finiteness + seeding sanity on the timed outputs (hygiene (5): std::isnan first; uint32_t bit-safe zero check). */
    std::vector<float> xin((size_t)T * 4096), cs((size_t)T * 4096);
    FC_CUDA_OK(cudaMemcpy(xin.data(), x_inout, xin.size() * sizeof(float), cudaMemcpyDeviceToHost));
    FC_CUDA_OK(cudaMemcpy(cs.data(), c_state, cs.size() * sizeof(float), cudaMemcpyDeviceToHost));
    bool all_fin = true, seeded_nonzero = false;
    for (size_t i = 0; i < xin.size(); ++i) if (std::isnan(xin[i]) || std::isinf(xin[i])) all_fin = false;
    for (size_t i = 0; i < cs.size(); ++i) {
        if (std::isnan(cs[i]) || std::isinf(cs[i])) all_fin = false;
        if (fc_bits(cs[i]) != 0u) seeded_nonzero = true;
    }
    CHECK(all_fin, "16-block pass outputs must be finite (no NaN/Inf from quant/dequant or attention)");
    CHECK(seeded_nonzero, "block-0 seeding must produce nonzero c_state after a full resident sweep");

    fdit_qwen21_fun_ctrl_free(ctx);

    /* ---- Part B: 0B VRAM leak across STREAMING-mode cycles that actually RUN steps: covers the lazy cuBLASLt
     * handle + 32 MiB workspace + plan cache + grown workspace + async weight staging. Warm cycle FIRST (hygiene (4)). ---- */
    const int T2 = 4;                             /* tiny token count keeps per-cycle compute negligible */
    float* tok2      = dev.f32((size_t)T2 * 129);
    float* pristine2 = dev.f32((size_t)T2 * 4096);
    float* mod2      = dev.f32((size_t)T2 * 6 * 4096);
    float* rope2     = dev.f32((size_t)T2 * 128);
    float* c_state2  = dev.f32((size_t)T2 * 4096);
    float* x_inout2  = dev.f32((size_t)T2 * 4096);
    if (!tok2 || !pristine2 || !mod2 || !rope2 || !c_state2 || !x_inout2) return;
    std::vector<float> z1((size_t)T2 * 129, 0.01f), z2((size_t)T2 * 4096, 0.01f),
                        z3((size_t)T2 * 6 * 4096, 0.01f), z4((size_t)T2 * 128, 0.5f);
    FC_CUDA_OK(cudaMemcpy(tok2, z1.data(), z1.size() * sizeof(float), cudaMemcpyHostToDevice));
    FC_CUDA_OK(cudaMemcpy(pristine2, z2.data(), z2.size() * sizeof(float), cudaMemcpyHostToDevice));
    FC_CUDA_OK(cudaMemcpy(mod2, z3.data(), z3.size() * sizeof(float), cudaMemcpyHostToDevice));
    FC_CUDA_OK(cudaMemcpy(rope2, z4.data(), z4.size() * sizeof(float), cudaMemcpyHostToDevice));

    struct Cycle { size_t before = 0, after = 0; };
    auto run_step_cycle = [&](Cycle& c) {
        cudaMemGetInfo(&c.before, nullptr);
        FditQwen21FunCtrl* cx = nullptr;
        const int r = fdit_qwen21_fun_ctrl_load(kStPath, nullptr, &cx);   /* default streaming cfg (~420 MiB budget) */
        if (r == FDIT_QWEN21_FUN_CTRL_OK && cx) {
            FC_CUDA_OK(cudaMemset(c_state2, 0, (size_t)T2 * 4096 * sizeof(float)));
            FC_CUDA_OK(cudaMemset(x_inout2, 0, (size_t)T2 * 4096 * sizeof(float)));
            for (int idx : {0, 16}) {              /* two active blocks: b=0 (seeding+before_proj) and b=8 */
                const int r2 = fdit_qwen21_fun_ctrl_step_block_f32(cx, idx, 0.5f, lo, hi,
                                                                   pristine2, tok2, mod2, rope2, T2, 0, c_state2, x_inout2, nullptr);
                CHECK(r2 == FDIT_QWEN21_FUN_CTRL_OK, "step leak cycle idx=%d rc=%d want OK", idx, r2);
            }
            FC_CUDA_OK(cudaDeviceSynchronize());
        }
        fdit_qwen21_fun_ctrl_free(cx);
        cudaDeviceSynchronize();
        cudaMemGetInfo(&c.after, nullptr);
        return r;
    };

    Cycle warm{};
    CHECK(run_step_cycle(warm) == FDIT_QWEN21_FUN_CTRL_OK, "warm-up step cycle rc");   /* hygiene (4): warm BEFORE drift asserts */
    for (int cyc = 0; cyc < 3; ++cyc) {
        Cycle c{};
        CHECK(run_step_cycle(c) == FDIT_QWEN21_FUN_CTRL_OK, "step leak cycle %d rc", cyc);
        const long long drift = (long long)c.before - (long long)c.after;   /* >0 means memory lost */
        std::printf("  step cycle %d: free_before=%zu free_after=%zu drift=%lld B\n", cyc, c.before, c.after, drift);
        CHECK(drift <= (8ll << 20), "step cycle %d lost %lld B (>8 MiB slack) — VRAM leak", cyc, drift);
    }
}

} /* anonymous namespace */

int main() {
    std::printf("=== fdit_qwen21_fun_ctrl verification suite (FD-Q21-W3) ===\n");
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count == 0) {
        std::printf("SKIP: no CUDA device available\n");
        return 0;                                   /* no_coder_gpu-style environments pass gracefully */
    }

    PoisonPool poison;
    if (!poison.init()) { std::printf("FAIL: poison pool init (NaN bits 0x7FC0DECA)\n"); return 1; }

    DevAlloc dev;
    test_default_config();
    test_error_codes(poison, dev);
    test_prepare_inpaint_exact(dev);
    test_pack_129_exact(dev);
    test_live_gating(poison);
    test_latency_and_leak(poison, dev);

    std::printf("=== %d checks, %d failures -> %s ===\n", g_checks, g_failures, g_failures == 0 ? "PASS" : "FAIL");
    return g_failures == 0 ? 0 : 1;
}
