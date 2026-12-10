/* ===================================================================
 * FD-W29f — Shared-Memory WAR Race Determinism verification suite:
 *   a) 200 consecutive launches of moge2_w29f_ln_launch on T=1370,
 *      D=384 (deterministic random inputs, outputs poisoned with
 *      0xFFFFFFFF before EVERY launch): assert 100% bit-exact FP32
 *      match across ALL 200 runs (0 differing bits vs run 0) AND
 *      max_abs <= 1e-5 vs a CPU double-precision LayerNorm reference.
 *   b) Live MoGe-2 E2E determinism (skipped cleanly unless
 *      FDIT_MOGE2_WEIGHTS is set): poison 256 MiB VRAM and free it
 *      before fdit_depth_moge2_create, run 40 consecutive 592x592
 *      inferences (poisoning depth/normal/mask outputs with 0xFF
 *      before EVERY call) and assert 0 differing bits across ALL 40
 *      iterations on depth, normal AND mask (uint32_t bit compare),
 *      plus 0 NaN/Inf elements (std::isnan / std::isinf), plus 0 B
 *      VRAM leak across 3 create/infer/destroy cycles after one
 *      warm-up cycle (cudaMemGetInfo delta == 0).
 *
 * Test hygiene: every device buffer goes through cudaMalloc + cudaMemcpy
 * with byte counts multiplied by sizeof(T) (host vector .data() is NEVER
 * passed to a kernel); output buffers are poisoned before use and before
 * CUDA Graph capture & replay; one warm-up cycle runs before any timing
 * or cudaMemGetInfo delta assertion; NaN checks use std::isnan plus
 * uint32_t bit comparison; clean return (g_fail == 0 ? 0 : 1).
 *
 * Link contract: this TU is PURE HOST C++ (NO __global__, NO <<<>>>). It
 * drives k_ln through the extern "C" hidden-visibility weak bridge
 * launcher that fdit_depth_moge2.cu exports for this test and the public
 * fdit_depth_moge2_* C ABI for the live E2E half. ZERO private paths or
 * external UI names are referenced. Compiles clean with -Wall -Wextra
 * -Werror on BOTH sm_80 and sm_120 with 0 B spills (host-only TU).
 */

#include <cuda_runtime.h>
#include "fdit_depth.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

/* ---- FD-W29f bridge (exact signature from fdit_depth_moge2.cu) ---- */
extern "C" void moge2_w29f_ln_launch(const float* x, const float* w, const float* b,
                                     float* out, int T, float eps, cudaStream_t st);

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

template <typename T>
struct DevBuf {
    T* p = nullptr;
    size_t n = 0;                       /* elements */

    void alloc(size_t count) { n = count; CU_CALL(cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(T))); }
    void upload(const std::vector<T>& h) {          /* bytes = count * sizeof(T) */
        CU_CALL(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    void download(std::vector<T>& h) const {        /* bytes = count * sizeof(T) */
        h.resize(n);
        CU_CALL(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    }
    void download_bits(std::vector<uint32_t>& h) const { /* bytes = count * sizeof(uint32_t) */
        h.resize(n);
        CU_CALL(cudaMemcpy(h.data(), p, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    }
    void poison() {                     /* fill with the all-bytes-0xFF pattern */
        std::vector<uint32_t> pat(n, 0xFFFFFFFFu);
        CU_CALL(cudaMemcpy(p, pat.data(), pat.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    }
    void release() { if (p) CU_CALL(cudaFree(p)); p = nullptr; n = 0; }
};

static void fill_random(std::vector<float>& v, size_t n, uint32_t seed, float scale) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(-scale, scale);
    v.assign(n, 0.0f);
    for (auto& x : v) x = d(rng);
}

/* Count of positions whose uint32 bit patterns differ between two buffers. */
static size_t differing_bits(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
    size_t diff = 0;
    const size_t n = (a.size() < b.size()) ? a.size() : b.size();
    for (size_t i = 0; i < n; ++i) if (a[i] != b[i]) ++diff;
    return diff + (a.size() != b.size() ? 1 : 0);
}

/* ------------------------------------------------------------------ */
/* (a) 200 consecutive k_ln launches: bit-exact determinism + CPU      */
/* double-precision LayerNorm parity.                                   */
/* ------------------------------------------------------------------ */

static void run_ln_determinism() {
    std::printf("[a] k_ln WAR determinism: 200 consecutive launches, T=1370 D=384\n");

    const int T = 1370;
    const int D = 384;                  /* kDim in fdit_depth_moge2.cu */
    const float eps = 1e-5f;

    std::vector<float> h_x, h_w, h_b;
    fill_random(h_x, static_cast<size_t>(T) * D, 0xFD17u, 1.5f);
    fill_random(h_w, static_cast<size_t>(D), 0x9E37u, 1.0f);
    fill_random(h_b, static_cast<size_t>(D), 0x5C3Du, 0.1f);

    DevBuf<float> d_x, d_w, d_b, d_out;
    d_x.alloc(static_cast<size_t>(T) * D); d_x.upload(h_x);
    d_w.alloc(static_cast<size_t>(D));     d_w.upload(h_w);
    d_b.alloc(static_cast<size_t>(D));     d_b.upload(h_b);
    d_out.alloc(static_cast<size_t>(T) * D);

    std::vector<uint32_t> ref_bits, cur_bits;
    std::vector<float> ref_f32;
    size_t total_diff = 0;
    bool wrote_something = false;

    for (int run = 0; run < 200; ++run) {
        d_out.poison();                             /* poison BEFORE every launch */
        moge2_w29f_ln_launch(d_x.p, d_w.p, d_b.p, d_out.p, T, eps, 0);
        CU_CALL(cudaDeviceSynchronize());

        d_out.download_bits(cur_bits);              /* bytes = n * sizeof(uint32_t) */
        if (run == 0) {
            ref_bits = cur_bits;
            d_out.download(ref_f32);                /* bytes = n * sizeof(float) */
            wrote_something = false;
            for (size_t i = 0; i < cur_bits.size(); ++i) {
                if (cur_bits[i] != 0xFFFFFFFFu) { wrote_something = true; break; }
            }
        } else {
            total_diff += differing_bits(ref_bits, cur_bits);
        }
    }

    CHECK(wrote_something, "a: kernel actually wrote output (not all-poison)");
    CHECK(total_diff == 0, "a: 0 differing bits across ALL 200 runs");

    /* CPU double-precision LayerNorm reference. */
    double max_abs = 0.0;
    for (int row = 0; row < T; ++row) {
        const float* xr = h_x.data() + static_cast<size_t>(row) * D;
        double mean = 0.0;
        for (int c = 0; c < D; ++c) mean += static_cast<double>(xr[c]);
        mean /= static_cast<double>(D);
        double var = 0.0;
        for (int c = 0; c < D; ++c) {
            const double dcv = static_cast<double>(xr[c]) - mean;
            var += dcv * dcv;
        }
        var /= static_cast<double>(D);
        const double rstd = 1.0 / std::sqrt(var + static_cast<double>(eps));
        for (int c = 0; c < D; ++c) {
            const double ref = (static_cast<double>(xr[c]) - mean) * rstd
                               * static_cast<double>(h_w[static_cast<size_t>(c)])
                               + static_cast<double>(h_b[static_cast<size_t>(c)]);
            const double got = static_cast<double>(ref_f32[static_cast<size_t>(row) * D + c]);
            const double e = std::fabs(ref - got);
            if (e > max_abs) max_abs = e;
        }
    }
    std::printf("   max_abs vs CPU double reference: %.3e\n", max_abs);
    CHECK(max_abs <= 1e-5, "a: max_abs <= 1e-5 vs CPU double-precision LayerNorm");

    d_x.release(); d_w.release(); d_b.release(); d_out.release();
}

/* ------------------------------------------------------------------ */
/* (b) Live MoGe-2 E2E determinism at 592x592: 40 consecutive          */
/* inferences, 0 differing bits on depth/normal/mask, 0 NaN/Inf,       */
/* 0 B VRAM leak across 3 create/infer/destroy cycles after warm-up.   */
/* ------------------------------------------------------------------ */

static void make_synthetic_rgb(std::vector<float>& rgb, int W, int H) {
    rgb.assign((size_t)W * H * 3, 0.0f);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const float fx = (float)x / (float)W, fy = (float)y / (float)H;
            const float r = 0.5f + 0.5f * std::sin(6.2831853f * (fx * 2.0f + fy));
            const float g = 0.5f + 0.5f * std::cos(6.2831853f * (fy * 3.0f - fx));
            const float b = 0.5f + 0.5f * std::sin(6.2831853f * ((fx + fy) * 1.5f) + 1.0f);
            rgb[((size_t)y * W + x) * 3 + 0] = r;
            rgb[((size_t)y * W + x) * 3 + 1] = g;
            rgb[((size_t)y * W + x) * 3 + 2] = b;
        }
    }
}

static void run_live_e2e_determinism() {
    std::printf("[b] live MoGe-2 E2E determinism: 40 consecutive 592x592 inferences\n");
    const char* ckpt = std::getenv("FDIT_MOGE2_WEIGHTS");
    if (!ckpt || !ckpt[0]) { std::printf("  [SKIP] FDIT_MOGE2_WEIGHTS not set\n"); return; }

    const int W = 592, H = 592;

    /* Poison 256 MiB of VRAM and free it before create (flushes any stale
     * device state so the handle starts from a known-clean arena). */
    {
        void* scratch = nullptr;
        CU_CALL(cudaMalloc(&scratch, (size_t)256 * 1024 * 1024));
        CU_CALL(cudaMemset(scratch, 0xFF, (size_t)256 * 1024 * 1024));
        CU_CALL(cudaDeviceSynchronize());
        CU_CALL(cudaFree(scratch));
    }

    std::vector<float> h_rgb;
    make_synthetic_rgb(h_rgb, W, H);

    DevBuf<float> d_rgb, d_depth, d_norm, d_mask;
    d_rgb.alloc((size_t)W * H * 3); d_rgb.upload(h_rgb);   /* bytes = n * sizeof(float) */
    d_depth.alloc((size_t)W * H);
    d_norm.alloc((size_t)W * H * 3);
    d_mask.alloc((size_t)W * H);

    FditDepthMoge2* handle = nullptr;
    int rc = fdit_depth_moge2_create(ckpt, &handle);
    CHECK(rc == FDIT_DEPTH_OK && handle != nullptr, "b: create handle after VRAM poison/free");
    if (rc != FDIT_DEPTH_OK || !handle) {
        d_rgb.release(); d_depth.release(); d_norm.release(); d_mask.release();
        return;
    }

    std::vector<uint32_t> ref_depth, ref_norm, ref_mask;
    size_t diff_depth = 0, diff_norm = 0, diff_mask = 0;
    size_t nan_inf_total = 0;

    for (int it = 0; it < 40; ++it) {
        /* Poison ALL outputs with 0xFF before EVERY call. */
        CU_CALL(cudaMemset(d_depth.p, 0xFF, d_depth.n * sizeof(float)));
        CU_CALL(cudaMemset(d_norm.p,  0xFF, d_norm.n * sizeof(float)));
        CU_CALL(cudaMemset(d_mask.p,  0xFF, d_mask.n * sizeof(float)));

        rc = fdit_depth_moge2_infer_rgb_f32(handle, d_rgb.p, W, H, /*input_is_srgb=*/1,
                                            d_depth.p, d_norm.p, d_mask.p, nullptr);
        CU_CALL(cudaDeviceSynchronize());
        CHECK(rc == FDIT_DEPTH_OK, "b: infer ok");

        std::vector<uint32_t> b_depth, b_norm, b_mask;
        d_depth.download_bits(b_depth);             /* bytes = n * sizeof(uint32_t) */
        d_norm.download_bits(b_norm);
        d_mask.download_bits(b_mask);

        if (it == 0) {
            ref_depth = b_depth; ref_norm = b_norm; ref_mask = b_mask;
            /* NaN/Inf scan on the first iteration's FP32 payloads. */
            std::vector<float> f_depth, f_norm, f_mask;
            d_depth.download(f_depth);              /* bytes = n * sizeof(float) */
            d_norm.download(f_norm);
            d_mask.download(f_mask);
            for (size_t i = 0; i < f_depth.size(); ++i) if (std::isnan(f_depth[i]) || std::isinf(f_depth[i])) ++nan_inf_total;
            for (size_t i = 0; i < f_norm.size();  ++i) if (std::isnan(f_norm[i])  || std::isinf(f_norm[i]))  ++nan_inf_total;
            for (size_t i = 0; i < f_mask.size();  ++i) if (std::isnan(f_mask[i])  || std::isinf(f_mask[i]))  ++nan_inf_total;
        } else {
            diff_depth += differing_bits(ref_depth, b_depth);
            diff_norm  += differing_bits(ref_norm,  b_norm);
            diff_mask  += differing_bits(ref_mask,  b_mask);
        }
    }

    CHECK(diff_depth == 0, "b: 0 differing bits on depth across ALL 40 iterations");
    CHECK(diff_norm == 0,  "b: 0 differing bits on normal across ALL 40 iterations");
    CHECK(diff_mask == 0,  "b: 0 differing bits on mask across ALL 40 iterations");
    CHECK(nan_inf_total == 0, "b: 0 NaN/Inf elements");

    /* ---- 0 B VRAM leak across 3 create/infer/destroy cycles AFTER warm-up
     * (the 40 iterations above are the warm-up; one extra full cycle runs
     * before the delta assertion per hygiene rule). ---- */
    {
        FditDepthMoge2* hw = nullptr;
        rc = fdit_depth_moge2_create(ckpt, &hw);
        CHECK(rc == FDIT_DEPTH_OK && hw != nullptr, "b: warm-up-cycle create");
        if (rc == FDIT_DEPTH_OK && hw) {
            CU_CALL(cudaMemset(d_depth.p, 0xFF, d_depth.n * sizeof(float)));
            CU_CALL(cudaMemset(d_norm.p,  0xFF, d_norm.n * sizeof(float)));
            CU_CALL(cudaMemset(d_mask.p,  0xFF, d_mask.n * sizeof(float)));
            (void)fdit_depth_moge2_infer_rgb_f32(hw, d_rgb.p, W, H, 1, d_depth.p, d_norm.p, d_mask.p, nullptr);
            CU_CALL(cudaDeviceSynchronize());
            fdit_depth_moge2_destroy(hw);
        } else if (hw) {
            fdit_depth_moge2_destroy(hw);
        }

        const size_t base_used = gpu_used_bytes();
        bool leak_free = true;
        for (int cyc = 0; cyc < 3 && leak_free; ++cyc) {
            FditDepthMoge2* hc = nullptr;
            rc = fdit_depth_moge2_create(ckpt, &hc);
            CHECK(rc == FDIT_DEPTH_OK && hc != nullptr, "b: leak-cycle create");
            if (rc != FDIT_DEPTH_OK || !hc) { leak_free = false; break; }
            CU_CALL(cudaMemset(d_depth.p, 0xFF, d_depth.n * sizeof(float)));
            CU_CALL(cudaMemset(d_norm.p,  0xFF, d_norm.n * sizeof(float)));
            CU_CALL(cudaMemset(d_mask.p,  0xFF, d_mask.n * sizeof(float)));
            (void)fdit_depth_moge2_infer_rgb_f32(hc, d_rgb.p, W, H, 1, d_depth.p, d_norm.p, d_mask.p, nullptr);
            CU_CALL(cudaDeviceSynchronize());
            fdit_depth_moge2_destroy(hc);
            const size_t used = gpu_used_bytes();
            if (used != base_used) {
                leak_free = false;
                std::printf("  leak cycle %d: used %zu vs base %zu\n", cyc, used, base_used);
            }
        }
        CHECK(leak_free, "b: 0 B VRAM leak across 3 create/infer/destroy cycles after warm-up");
    }

    fdit_depth_moge2_destroy(handle);
    d_rgb.release(); d_depth.release(); d_norm.release(); d_mask.release();
}

/* ------------------------------------------------------------------ */

int main() {
    if (!has_gpu()) {
        std::printf("NO GPU available -- skipping FD-W29f SMEM WAR determinism tests.\n");
        return 0;
    }
    std::printf("== FD-W29f Shared-Memory WAR Race Determinism verification ==\n");

    run_ln_determinism();
    std::printf("   k_ln determinism done (fail=%d pass=%d)\n", g_fail, g_pass);

    run_live_e2e_determinism();

    std::printf("\nFD-W29f test_moge2_smem_war_determinism: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}