/*
 * test_spatial_lut.cpp -- Wave FD-W18c (ferrite-dit)
 *
 * Standalone GPU test for fdit_spatial_lut_apply_rgb_f32.
 * Test hygiene rules honored here:
 *   - every host->device transfer uses cudaMalloc + cudaMemcpyHostToDevice with
 *     byte counts multiplied by sizeof(T);
 *   - device output buffers are poisoned before CUDA Graph capture & replay;
 *   - cudaMemGetInfo delta == 0 is asserted across 3 repeated cycles AFTER one
 *     warm-up cycle;
 *   - NaN checks use std::isnan; bit patterns are compared via uint32_t.
 */

#include "fdit_spatial_lut.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

static int g_failures = 0;

#define CHECK_TRUE(cond, msg)                                                      \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::printf("FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));          \
            ++g_failures;                                                          \
        }                                                                          \
    } while (0)

#define CUDA_OK(call)                                                              \
    do {                                                                           \
        const cudaError_t err__ = (call);                                          \
        if (err__ != cudaSuccess) {                                                \
            std::printf("FAIL [%s:%d]: %s -> %s\n", __FILE__, __LINE__,            \
                        #call, cudaGetErrorString(err__));                         \
            ++g_failures;                                                          \
        }                                                                          \
    } while (0)

/* ------------------------------------------------------------------ */
/* Layout guarantees (standard alignof; never GNU __alignof__)         */
/* ------------------------------------------------------------------ */
static_assert(sizeof(FditSpatialLutConfig) == 40, "config must be 40 bytes");
static_assert(alignof(FditSpatialLutConfig) == 4, "config must be 4-byte aligned");

static uint32_t f32_bits(float f) { uint32_t u; std::memcpy(&u, &f, sizeof(u)); return u; }

/* ------------------------------------------------------------------ */
/* FP64 CPU reference: exact mirror of the kernel math                 */
/* ------------------------------------------------------------------ */
static double clamp01d(double v) { return v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v); }

static double lin_to_srgb_d(double c) {
    c = clamp01d(c);
    if (c <= 0.0031308) return 12.92 * c;
    return 1.055 * std::pow(c, 1.0 / 2.4) - 0.055;
}

static double srgb_to_linear_d(double c) {
    c = clamp01d(c);
    if (c <= 0.04045) return c / 12.92;
    double t = (c + 0.055) / 1.055;
    return std::pow(t, 2.4);
}

/* Tetrahedral sample of one LUT at clamped domain coords, FP64 simplex math. */
static void tetra_ref(const float* lut, int N, double r, double g, double b,
                      double& out_r, double& out_g, double& out_b) {
    const double s = (double)(N - 1);
    double x = r * s, y = g * s, z = b * s;
    int ri = (int)x; if (ri > N - 2) ri = N - 2;
    int gi = (int)y; if (gi > N - 2) gi = N - 2;
    int bi = (int)z; if (bi > N - 2) bi = N - 2;
    double fr[3] = { x - ri, y - gi, z - bi };
    int ax[3] = { 0, 1, 2 };
#define SW(i, j) do { double tf = fr[i]; fr[i] = fr[j]; fr[j] = tf; \
                      int ta = ax[i]; ax[i] = ax[j]; ax[j] = ta; } while (0)
    if (fr[0] < fr[1]) SW(0, 1);
    if (fr[1] < fr[2]) SW(1, 2);
    if (fr[0] < fr[1]) SW(0, 1);
#undef SW
    const double w[4] = { 1.0 - fr[0], fr[0] - fr[1], fr[1] - fr[2], fr[2] };
    int off[3] = { ri, gi, bi };
    out_r = out_g = out_b = 0.0;
    for (int v = 0; v < 4; ++v) {
        if (v > 0) off[ax[v - 1]] += 1; /* chain: base, +e_a, +e_a+e_b, +(1,1,1) */
        const size_t base = ((size_t)off[2] * (size_t)N + (size_t)off[1]) * (size_t)N + (size_t)off[0];
        const float* p = lut + base * 3u;
        out_r += w[v] * p[0]; out_g += w[v] * p[1]; out_b += w[v] * p[2];
    }
}

struct RefOut { bool copied; float rgb[3]; };

static RefOut pixel_ref(const float* luts, const float* masks /*nullable*/, const float* protect /*nullable*/,
                        size_t pixels, size_t pix_idx, const float src[3], const FditSpatialLutConfig& cfg) {
    RefOut o{}; o.copied = false;
    const int N = cfg.lut_size, K = cfg.num_luts;

    double pw = 0.0;
    if (protect) pw = clamp01d((double)protect[pix_idx]);

    double w[4] = { 0, 0, 0, 0 };
    for (int k = 0; k < K; ++k) {
        double m = masks ? clamp01d((double)masks[(size_t)k * pixels + pix_idx]) : (k == 0 ? 1.0 : 0.0);
        w[k] = m * (double)cfg.lut_strength[k];
    }
    double sum_w = w[0] + w[1] + w[2] + w[3];
    if (cfg.normalize_weights && sum_w > 1.0) {
        double inv = 1.0 / sum_w;
        for (int k = 0; k < 4; ++k) w[k] *= inv;
        sum_w = 1.0;
    }

    const double alpha = (double)cfg.global_opacity * (1.0 - pw);
    const double eff = clamp01d(sum_w) * alpha;

    /* Strict 0-ULP path: caller compares bits when copied==true. */
    if (pw >= (double)cfg.protect_thresh || eff <= 1e-7) { o.copied = true; return o; }

    double sr = src[0], sg = src[1], sb = src[2];
    if (cfg.input_is_linear) { sr = lin_to_srgb_d(sr); sg = lin_to_srgb_d(sg); sb = lin_to_srgb_d(sb); }
    else { sr = clamp01d(sr); sg = clamp01d(sg); sb = clamp01d(sb); }

    const double resid = 1.0 - clamp01d(sum_w);
    double ar = resid * sr, ag = resid * sg, ab = resid * sb;
    for (int k = 0; k < K; ++k) {
        if (w[k] > 1e-7) {
            const float* lut = luts + (size_t)k * (size_t)N * N * N * 3u;
            double lr, lg, lb;
            tetra_ref(lut, N, sr, sg, sb, lr, lg, lb);
            ar += w[k] * lr; ag += w[k] * lg; ab += w[k] * lb;
        }
    }
    double orr = alpha * ar + (1.0 - alpha) * sr;
    double ogg = alpha * ag + (1.0 - alpha) * sg;
    double obb = alpha * ab + (1.0 - alpha) * sb;
    if (cfg.input_is_linear) { orr = srgb_to_linear_d(orr); ogg = srgb_to_linear_d(ogg); obb = srgb_to_linear_d(obb); }
    o.rgb[0] = (float)orr; o.rgb[1] = (float)ogg; o.rgb[2] = (float)obb;
    return o;
}

/* ------------------------------------------------------------------ */
/* LUT builders                                                        */
/* ------------------------------------------------------------------ */
static void make_identity_lut(int N, std::vector<float>& out) {
    out.assign((size_t)N * N * N * 3u, 0.0f);
    for (int b = 0; b < N; ++b)
        for (int g = 0; g < N; ++g)
            for (int r = 0; r < N; ++r) {
                float* p = &out[((size_t)b * N + g) * (size_t)N * 3u + (size_t)r * 3u];
                p[0] = (float)r / (float)(N - 1);
                p[1] = (float)g / (float)(N - 1);
                p[2] = (float)b / (float)(N - 1);
            }
}

static void fill_nonlinear_lut(int N, int seed, std::vector<float>& out) {
    out.assign((size_t)N * N * N * 3u, 0.0f);
    unsigned st = (unsigned)(seed * 2654435761u + 12345u);
    for (size_t i = 0; i < out.size(); i += 3) {
        st = st * 1664525u + 1013904223u; float a = (float)((st >> 8) & 0xFFFFu) / 65535.0f;
        st = st * 1664525u + 1013904223u; float b = (float)((st >> 8) & 0xFFFFu) / 65535.0f;
        st = st * 1664525u + 1013904223u; float c = (float)((st >> 8) & 0xFFFFu) / 65535.0f;
        out[i + 0] = a * a;                            /* quadratic-ish response */
        out[i + 1] = sqrtf(b) * 0.9f + 0.05f;          /* gamma-ish response     */
        out[i + 2] = c * (0.6f + 0.4f * ((seed & 1) ? a : b)); /* cross-term     */
    }
}

/* Deterministic pseudo-random source pixels in [0,1]. */
static void fill_src(size_t n_floats, std::vector<float>& out, unsigned seed = 777u) {
    out.assign(n_floats, 0.0f);
    unsigned st = seed;
    for (size_t i = 0; i < n_floats; ++i) {
        st = st * 1664525u + 1013904223u;
        out[i] = (float)((st >> 8) & 0xFFFFFFu) / 16777215.0f;
    }
}

/* ------------------------------------------------------------------ */
int main() {
    /* ================= defaults ================= */
    FditSpatialLutConfig cfg;
    std::memset(&cfg, 0xAB, sizeof(cfg));
    fdit_spatial_lut_default_config(&cfg);
    CHECK_TRUE(cfg.lut_size == 33 && cfg.num_luts == 1, "defaults lut_size/num_luts");
    CHECK_TRUE(cfg.lut_strength[0] == 1.0f && cfg.lut_strength[1] == 0.0f &&
               cfg.lut_strength[2] == 0.0f && cfg.lut_strength[3] == 0.0f, "default strengths");
    CHECK_TRUE(cfg.global_opacity == 1.0f && cfg.protect_thresh == 0.999f, "default opacity/thresh");
    CHECK_TRUE(cfg.normalize_weights == 0 && cfg.input_is_linear == 0, "default flags");
    fdit_spatial_lut_default_config(nullptr); /* NULL-safe no-op: must not crash */

    /* ================= NULL guards -> -1 ================= */
    {
        const int W = 8, H = 8; size_t n = (size_t)W * H * 3;
        FditSpatialLutConfig c; fdit_spatial_lut_default_config(&c); c.lut_size = 4; c.num_luts = 1;
        size_t lut_n = (size_t)c.num_luts * c.lut_size * c.lut_size * c.lut_size * 3u;
        float *src, *dst, *luts;
        CUDA_OK(cudaMalloc(&src, n * sizeof(float)));
        CUDA_OK(cudaMalloc(&dst, n * sizeof(float)));
        CUDA_OK(cudaMalloc(&luts, lut_n * sizeof(float)));
        CHECK_TRUE(fdit_spatial_lut_apply_rgb_f32(nullptr, dst, luts, nullptr, nullptr, W, H, &c, 0) == -1, "NULL src -> -1");
        CHECK_TRUE(fdit_spatial_lut_apply_rgb_f32(src, nullptr, luts, nullptr, nullptr, W, H, &c, 0) == -1, "NULL dst -> -1");
        CHECK_TRUE(fdit_spatial_lut_apply_rgb_f32(src, dst, nullptr, nullptr, nullptr, W, H, &c, 0) == -1, "NULL luts -> -1");
        CHECK_TRUE(fdit_spatial_lut_apply_rgb_f32(src, dst, luts, nullptr, nullptr, W, H, nullptr, 0) == -1, "NULL cfg -> -1");
        cudaFree(src); cudaFree(dst); cudaFree(luts);
    }

    /* ================= range / misalign / overlap guards -> -2 ================= */
    {
        const int W = 8, H = 8; size_t n = (size_t)W * H * 3;
        FditSpatialLutConfig c; fdit_spatial_lut_default_config(&c); c.lut_size = 4; c.num_luts = 1;
        size_t lut_n = (size_t)c.num_luts * c.lut_size * c.lut_size * c.lut_size * 3u;
        float *src, *dst, *luts;
        CUDA_OK(cudaMalloc(&src, n * sizeof(float)));
        CUDA_OK(cudaMalloc(&dst, n * sizeof(float)));
        CUDA_OK(cudaMalloc(&luts, lut_n * sizeof(float)));

        auto bad = [&](const FditSpatialLutConfig& cc) {
            return fdit_spatial_lut_apply_rgb_f32(src, dst, luts, nullptr, nullptr, W, H, &cc, 0);
        };
        { FditSpatialLutConfig cc = c; cc.lut_size = 1;   CHECK_TRUE(bad(cc) == -2, "lut_size<2 -> -2"); }
        { FditSpatialLutConfig cc = c; cc.lut_size = 66;  CHECK_TRUE(bad(cc) == -2, "lut_size>65 -> -2"); }
        { FditSpatialLutConfig cc = c; cc.num_luts = 0;   CHECK_TRUE(bad(cc) == -2, "num_luts<1 -> -2"); }
        { FditSpatialLutConfig cc = c; cc.num_luts = 5;   CHECK_TRUE(bad(cc) == -2, "num_luts>4 -> -2"); }
        { FditSpatialLutConfig cc = c; cc.lut_strength[2] = -0.1f; CHECK_TRUE(bad(cc) == -2, "strength<0 -> -2"); }
        { FditSpatialLutConfig cc = c; cc.lut_strength[3] = 1.5f;  CHECK_TRUE(bad(cc) == -2, "strength>1 -> -2"); }
        { FditSpatialLutConfig cc = c; cc.lut_strength[1] = std::nan(""); CHECK_TRUE(bad(cc) == -2 && std::isnan(cc.lut_strength[1]), "NaN strength -> -2"); }
        { FditSpatialLutConfig cc = c; cc.global_opacity = -0.5f;  CHECK_TRUE(bad(cc) == -2, "opacity<0 -> -2"); }
        { FditSpatialLutConfig cc = c; cc.global_opacity = std::nan(""); CHECK_TRUE(bad(cc) == -2, "NaN opacity -> -2"); }
        { FditSpatialLutConfig cc = c; cc.protect_thresh = 0.4f;   CHECK_TRUE(bad(cc) == -2, "thresh<0.5 -> -2"); }
        { FditSpatialLutConfig cc = c; cc.protect_thresh = 1.2f;   CHECK_TRUE(bad(cc) == -2, "thresh>1 -> -2"); }
        { FditSpatialLutConfig cc = c; cc.normalize_weights = 2;   CHECK_TRUE(bad(cc) == -2, "normalize_weights=2 -> -2"); }
        { FditSpatialLutConfig cc = c; cc.input_is_linear = -1;    CHECK_TRUE(bad(cc) == -2, "input_is_linear=-1 -> -2"); }

        CHECK_TRUE(fdit_spatial_lut_apply_rgb_f32(src, dst, luts, nullptr, nullptr, 0, H, &c, 0) == -2, "width<=0 -> -2");
        CHECK_TRUE(fdit_spatial_lut_apply_rgb_f32(src, dst, luts, nullptr, nullptr, W, 0, &c, 0) == -2, "height<=0 -> -2");
        CHECK_TRUE(fdit_spatial_lut_apply_rgb_f32(src, dst, luts, nullptr, nullptr, 1 << 30, 1 << 30, &c, 0) == -2, "pixel overflow -> -2");

        /* Misaligned pointers (offset by one byte => not 4B aligned). */
        float* mis_src = reinterpret_cast<float*>(reinterpret_cast<char*>(src) + 1);
        CHECK_TRUE(fdit_spatial_lut_apply_rgb_f32(mis_src, dst, luts, nullptr, nullptr, W, H, &c, 0) == -2, "misaligned src -> -2");
        float* mis_dst = reinterpret_cast<float*>(reinterpret_cast<char*>(dst) + 1);
        CHECK_TRUE(fdit_spatial_lut_apply_rgb_f32(src, mis_dst, luts, nullptr, nullptr, W, H, &c, 0) == -2, "misaligned dst -> -2");

        /* Partial src/dst overlap -> -2 (exact dst==src is legal; checked below).
         * src and dst must live in ONE allocation for a real partial overlap. */
        {
            float* big; CUDA_OK(cudaMalloc(&big, (n + 1u) * sizeof(float)));
            CHECK_TRUE(fdit_spatial_lut_apply_rgb_f32(big, big + 1u, luts, nullptr, nullptr, W, H, &c, 0) == -2,
                       "partial src/dst overlap -> -2");
            cudaFree(big);
        }

        /* dst overlapping the LUT buffer -> -2. */
        {
            float* big; CUDA_OK(cudaMalloc(&big, (lut_n + n) * sizeof(float)));
            CHECK_TRUE(fdit_spatial_lut_apply_rgb_f32(src, big + 8u, big, nullptr, nullptr, W, H, &c, 0) == -2,
                       "dst overlaps luts -> -2");
            cudaFree(big);
        }

        /* dst overlapping masks -> -2: masks at start of `big`, dst inside mask range. */
        {
            const size_t mask_n = (size_t)c.num_luts * (size_t)W * (size_t)H; /* K planes of W*H floats */
            float* big; CUDA_OK(cudaMalloc(&big, (mask_n + n) * sizeof(float)));
            CHECK_TRUE(fdit_spatial_lut_apply_rgb_f32(src, big + mask_n / 2u, luts, big, nullptr, W, H, &c, 0) == -2,
                       "dst overlaps masks -> -2");
            cudaFree(big);
        }

        /* dst overlapping protect -> -2: protect at start of `big`, dst inside it. */
        {
            const size_t prot_n = (size_t)W * (size_t)H; /* 1 plane of W*H floats */
            float* big; CUDA_OK(cudaMalloc(&big, (prot_n + n) * sizeof(float)));
            /* dst at offset prot_n/4 lands inside the protect range [0, prot_n). */
            CHECK_TRUE(fdit_spatial_lut_apply_rgb_f32(src, big + prot_n / 4u, luts, nullptr, big, W, H, &c, 0) == -2,
                       "dst overlaps protect -> -2");
            cudaFree(big);
        }

        cudaFree(src); cudaFree(dst); cudaFree(luts);
    }

    /* ============ identity LUT + protect==1.0 -> 0-ULP exact match ============ */
    {
        const int W = 8, H = 8, N = 5; size_t n = (size_t)W * H * 3;
        std::vector<float> lut_h;
        make_identity_lut(N, lut_h);
        std::vector<float> src_h(n), prot_h((size_t)W * H, 1.0f); /* protect all ON */
        fill_src(n, src_h);
        /* Inject special bit patterns to prove bitwise transparency (NaN payload, inf). */
        float nan_payload;
        uint32_t nb = 0x7fc01234u; std::memcpy(&nan_payload, &nb, sizeof(nb));
        src_h[3] = nan_payload;                 /* pixel 1 channel R */
        float inf_v; uint32_t ib = 0x7f800000u; std::memcpy(&inf_v, &ib, sizeof(ib));
        src_h[4 * 3u + 1] = inf_v;              /* pixel 1 channel G */

        FditSpatialLutConfig c; fdit_spatial_lut_default_config(&c);
        c.lut_size = N; c.num_luts = 1;

        float *src_d, *dst_d, *lut_d, *prot_d;
        CUDA_OK(cudaMalloc(&src_d, n * sizeof(float)));
        CUDA_OK(cudaMalloc(&dst_d, n * sizeof(float)));
        CUDA_OK(cudaMalloc(&lut_d, lut_h.size() * sizeof(float)));
        CUDA_OK(cudaMalloc(&prot_d, prot_h.size() * sizeof(float)));
        CUDA_OK(cudaMemcpy(src_d, src_h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(lut_d, lut_h.data(), lut_h.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(prot_d, prot_h.data(), prot_h.size() * sizeof(float), cudaMemcpyHostToDevice));

        int rc = fdit_spatial_lut_apply_rgb_f32(src_d, dst_d, lut_d, nullptr, prot_d, W, H, &c, 0);
        CHECK_TRUE(rc == 0, "identity+protect run returns 0");
        std::vector<float> dst_h(n);
        CUDA_OK(cudaMemcpy(dst_h.data(), dst_d, n * sizeof(float), cudaMemcpyDeviceToHost));

        int bit_mismatch = 0;
        for (size_t i = 0; i < n; ++i)
            if (f32_bits(dst_h[i]) != f32_bits(src_h[i])) ++bit_mismatch;
        CHECK_TRUE(bit_mismatch == 0, "protect==1.0 -> strict 0-ULP bitwise copy (incl. NaN payload/inf bits)");

        cudaFree(src_d); cudaFree(dst_d); cudaFree(lut_d); cudaFree(prot_d);
    }

    /* ============ in-place dst==src parity with identity LUT ============ */
    {
        const int W = 8, H = 8, N = 5; size_t n = (size_t)W * H * 3;
        std::vector<float> lut_h, src_h(n);
        make_identity_lut(N, lut_h);
        fill_src(n, src_h);
        std::vector<float> snapshot = src_h;

        FditSpatialLutConfig c; fdit_spatial_lut_default_config(&c);
        c.lut_size = N; c.num_luts = 1;

        float *src_d, *lut_d;
        CUDA_OK(cudaMalloc(&src_d, n * sizeof(float)));
        CUDA_OK(cudaMalloc(&lut_d, lut_h.size() * sizeof(float)));
        CUDA_OK(cudaMemcpy(src_d, src_h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(lut_d, lut_h.data(), lut_h.size() * sizeof(float), cudaMemcpyHostToDevice));

        int rc = fdit_spatial_lut_apply_rgb_f32(src_d, src_d, lut_d, nullptr, nullptr, W, H, &c, 0);
        CHECK_TRUE(rc == 0, "in-place dst==src accepted (exact overlap is legal)");
        std::vector<float> out_h(n);
        CUDA_OK(cudaMemcpy(out_h.data(), src_d, n * sizeof(float), cudaMemcpyDeviceToHost));

        int bad = 0; bool saw_nan = false;
        for (size_t p = 0; p < (size_t)W * H; ++p) {
            RefOut ref = pixel_ref(lut_h.data(), nullptr, nullptr, (size_t)W * H, p,
                                   &snapshot[p * 3u], c);
            CHECK_TRUE(!ref.copied, "identity/no-protect must not take copy path");
            for (int ch = 0; ch < 3; ++ch) {
                float g = out_h[p * 3u + ch];
                if (std::isnan(g)) saw_nan = true;
                if (std::fabs((double)g - (double)ref.rgb[ch]) > 1e-5) ++bad;
            }
        }
        CHECK_TRUE(bad == 0 && !saw_nan, "in-place identity parity vs FP64 reference (<1e-5), no NaNs");

        cudaFree(src_d); cudaFree(lut_d);
    }

    /* ====== multi-region 4-LUT blend: FP64 parity across norm x linear ====== */
    {
        const int W = 64, H = 48, N = 9, K = 4;
        const size_t pixels = (size_t)W * H, n = pixels * 3u;

        std::vector<float> src_h; fill_src(n, src_h);
        std::vector<float> luts_h; luts_h.reserve((size_t)K * N * N * N * 3u);
        for (int k = 0; k < K; ++k) {
            std::vector<float> one;
            fill_nonlinear_lut(N, k + 1, one);
            luts_h.insert(luts_h.end(), one.begin(), one.end());
        }

        /* Masks: disjoint vertical bands + an overlapping strip (sum_w > 1 there)
         * + a dead corner where every plane is zero (eff <= 1e-7 copy path). */
        std::vector<float> masks_h(pixels * (size_t)K, 0.0f);
        for (size_t y = 0; y < (size_t)H; ++y)
            for (size_t x = 0; x < (size_t)W; ++x) {
                const size_t p = y * (size_t)W + x;
                float band[4] = { 0.f, 0.f, 0.f, 0.f };
                if (x < 16.f) band[0] = 1.0f;
                else if (x < 32.f) band[1] = 1.0f;
                else if (x < 48.f) band[2] = 1.0f;
                else band[3] = 1.0f;
                if (x >= 14.f && x < 18.f) { band[0] = 0.7f; band[1] = 0.8f; } /* overlap: sum=1.5 */
                if (x >= 60.f && y < 8.f) { band[0] = band[1] = band[2] = band[3] = 0.0f; } /* dead zone */
                for (int k = 0; k < K; ++k) masks_h[(size_t)k * pixels + p] = band[k];
            }

        /* Protect map: mostly off, a few pixels at/above threshold. */
        std::vector<float> prot_h(pixels, 0.0f);
        prot_h[7] = 1.0f; prot_h[123] = 0.9995f; /* >= default thresh 0.999 */

        float *src_d, *dst_d, *lut_d, *masks_d, *prot_d;
        CUDA_OK(cudaMalloc(&src_d, n * sizeof(float)));
        CUDA_OK(cudaMalloc(&dst_d, n * sizeof(float)));
        CUDA_OK(cudaMalloc(&lut_d, luts_h.size() * sizeof(float)));
        CUDA_OK(cudaMalloc(&masks_d, masks_h.size() * sizeof(float)));
        CUDA_OK(cudaMalloc(&prot_d, prot_h.size() * sizeof(float)));
        CUDA_OK(cudaMemcpy(src_d, src_h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(lut_d, luts_h.data(), luts_h.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(masks_d, masks_h.data(), masks_h.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(prot_d, prot_h.data(), prot_h.size() * sizeof(float), cudaMemcpyHostToDevice));

        std::vector<float> dst_h(n);
        for (int norm = 0; norm <= 1; ++norm)
            for (int lin = 0; lin <= 1; ++lin) {
                FditSpatialLutConfig c; fdit_spatial_lut_default_config(&c);
                c.lut_size = N; c.num_luts = K;
                c.lut_strength[0] = 1.0f; c.lut_strength[1] = 0.8f;
                c.lut_strength[2] = 0.6f; c.lut_strength[3] = 0.4f;
                c.global_opacity = 0.9f;
                c.protect_thresh = 0.999f;
                c.normalize_weights = norm;
                c.input_is_linear = lin;

                int rc = fdit_spatial_lut_apply_rgb_f32(src_d, dst_d, lut_d, masks_d, prot_d, W, H, &c, 0);
                CHECK_TRUE(rc == 0, "multi-region run returns 0");
                CUDA_OK(cudaMemcpy(dst_h.data(), dst_d, n * sizeof(float), cudaMemcpyDeviceToHost));

                int bad = 0, copies = 0, blends = 0; bool saw_nan = false;
                for (size_t p = 0; p < pixels; ++p) {
                    RefOut ref = pixel_ref(luts_h.data(), masks_h.data(), prot_h.data(), pixels, p,
                                           &src_h[p * 3u], c);
                    if (ref.copied) {
                        ++copies;
                        for (int ch = 0; ch < 3; ++ch)
                            if (f32_bits(dst_h[p * 3u + ch]) != f32_bits(src_h[p * 3u + ch])) ++bad;
                    } else {
                        ++blends;
                        for (int ch = 0; ch < 3; ++ch) {
                            float g = dst_h[p * 3u + ch];
                            if (std::isnan(g)) saw_nan = true;
                            if (std::fabs((double)g - (double)ref.rgb[ch]) > 1e-5) ++bad;
                        }
                    }
                }
                char msg[128];
                std::snprintf(msg, sizeof(msg), "norm=%d lin=%d parity vs FP64 reference (<1e-5)", norm, lin);
                CHECK_TRUE(bad == 0 && !saw_nan, msg);
                CHECK_TRUE(copies > 0 && blends > (int)pixels / 2, "both copy and blend paths exercised");
            }

        cudaFree(src_d); cudaFree(dst_d); cudaFree(lut_d); cudaFree(masks_d); cudaFree(prot_d);
    }

    /* ============ CUDA Graph capture & replay bit-exact parity ============ */
    {
        const int W = 32, H = 24, N = 7; size_t n = (size_t)W * H * 3;
        std::vector<float> lut_h, src_h(n);
        make_identity_lut(N, lut_h);
        fill_src(n, src_h, 4242u);

        FditSpatialLutConfig c; fdit_spatial_lut_default_config(&c);
        c.lut_size = N; c.num_luts = 1;
        c.lut_strength[0] = 1.0f;

        float *src_d, *dstA_d, *dstB_d, *lut_d;
        CUDA_OK(cudaMalloc(&src_d, n * sizeof(float)));
        CUDA_OK(cudaMalloc(&dstA_d, n * sizeof(float)));
        CUDA_OK(cudaMalloc(&dstB_d, n * sizeof(float)));
        CUDA_OK(cudaMalloc(&lut_d, lut_h.size() * sizeof(float)));
        CUDA_OK(cudaMemcpy(src_d, src_h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(lut_d, lut_h.data(), lut_h.size() * sizeof(float), cudaMemcpyHostToDevice));

        /* Direct (non-graph) reference run. */
        CHECK_TRUE(fdit_spatial_lut_apply_rgb_f32(src_d, dstA_d, lut_d, nullptr, nullptr, W, H, &c, 0) == 0,
                   "graph-test direct run returns 0");
        CUDA_OK(cudaDeviceSynchronize());

        /* Poison dstB with a REAL qNaN pattern before capture (byte-memset 0xCD
         * yields finite floats and would make the poison check vacuous), then
         * capture the launch into a graph. */
        const uint32_t kQnanBits = 0x7FC00001u;
        std::vector<float> poison_h(n);
        for (size_t i = 0; i < n; ++i) std::memcpy(&poison_h[i], &kQnanBits, sizeof(uint32_t));
        CUDA_OK(cudaMemcpy(dstB_d, poison_h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaDeviceSynchronize());
        cudaStream_t cap_stream;
        CUDA_OK(cudaStreamCreate(&cap_stream));
        cudaGraph_t graph;
        CUDA_OK(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeGlobal));
        int rc_cap = fdit_spatial_lut_apply_rgb_f32(src_d, dstB_d, lut_d, nullptr, nullptr, W, H, &c, cap_stream);
        CHECK_TRUE(rc_cap == 0, "capture-time apply returns 0");
        CUDA_OK(cudaStreamEndCapture(cap_stream, &graph));
        cudaGraphExec_t exec;
        CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        /* Replay twice; poison before each replay; results must be bit-identical. */
        cudaStream_t run_stream;
        CUDA_OK(cudaStreamCreate(&run_stream));
        std::vector<float> outA(n), outB(n);
        CUDA_OK(cudaMemcpy(outA.data(), dstA_d, n * sizeof(float), cudaMemcpyDeviceToHost));
        for (int rep = 0; rep < 2; ++rep) {
            CUDA_OK(cudaMemcpyAsync(dstB_d, poison_h.data(), n * sizeof(float), cudaMemcpyHostToDevice, run_stream));
            CUDA_OK(cudaGraphLaunch(exec, run_stream));
            CUDA_OK(cudaStreamSynchronize(run_stream));
            CUDA_OK(cudaMemcpy(outB.data(), dstB_d, n * sizeof(float), cudaMemcpyDeviceToHost));
            int bit_diff = 0;
            for (size_t i = 0; i < n; ++i)
                if (f32_bits(outA[i]) != f32_bits(outB[i])) ++bit_diff;
            char msg[96];
            std::snprintf(msg, sizeof(msg), "graph replay %d bit-exact vs direct run", rep);
            CHECK_TRUE(bit_diff == 0, msg);
            bool poisoned_still = false;
            for (size_t i = 0; i < n && !poisoned_still; ++i)
                if (std::isnan(outB[i]) && f32_bits(outB[i]) == kQnanBits) poisoned_still = true;
            CHECK_TRUE(!poisoned_still, "replay fully overwrote poisoned buffer");
        }

        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
        cudaStreamDestroy(cap_stream);
        cudaStreamDestroy(run_stream);
        cudaFree(src_d); cudaFree(dstA_d); cudaFree(dstB_d); cudaFree(lut_d);
    }

    /* ====== 26 MP benchmark (<6 ms) + 3-cycle zero-VRAM-leak check ====== */
    {
        const int W = 6240, H = 4160, N = 33, K = 4;
        const size_t pixels = (size_t)W * H, n = pixels * 3u;
        const size_t lut_n = (size_t)K * N * N * N * 3u;

        std::vector<float> src_h; fill_src(n, src_h);
        std::vector<float> luts_h(lut_n, 0.5f);

        FditSpatialLutConfig c; fdit_spatial_lut_default_config(&c);
        c.lut_size = N; c.num_luts = K;
        c.lut_strength[0] = 1.0f; c.lut_strength[1] = 0.0f;

        float *src_d, *dst_d, *lut_d;
        CUDA_OK(cudaMalloc(&src_d, n * sizeof(float)));
        CUDA_OK(cudaMalloc(&dst_d, n * sizeof(float)));
        CUDA_OK(cudaMalloc(&lut_d, lut_n * sizeof(float)));
        CUDA_OK(cudaMemcpy(src_d, src_h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(lut_d, luts_h.data(), lut_n * sizeof(float), cudaMemcpyHostToDevice));

        /* Warm up once before any timing or leak assertions. */
        CHECK_TRUE(fdit_spatial_lut_apply_rgb_f32(src_d, dst_d, lut_d, nullptr, nullptr, W, H, &c, 0) == 0,
                   "benchmark warm-up run returns 0");
        CUDA_OK(cudaDeviceSynchronize());

        cudaEvent_t t0, t1;
        CUDA_OK(cudaEventCreate(&t0));
        CUDA_OK(cudaEventCreate(&t1));
        CUDA_OK(cudaEventRecord(t0, 0));
        CHECK_TRUE(fdit_spatial_lut_apply_rgb_f32(src_d, dst_d, lut_d, nullptr, nullptr, W, H, &c, 0) == 0,
                   "benchmark timed run returns 0");
        CUDA_OK(cudaEventRecord(t1, 0));
        CUDA_OK(cudaEventSynchronize(t1));
        float ms = 0.0f;
        CUDA_OK(cudaEventElapsedTime(&ms, t0, t1));
        std::printf("26MP latency: %.3f ms\n", (double)ms);
        CHECK_TRUE(ms < 5.0f, "26 MP latency < 5 ms");

        /* Zero-workspace leak check: after warm-up, free must be unchanged across
         * 3 repeated apply cycles. */
        for (int cycle = 0; cycle < 3; ++cycle) {
            size_t free_before = 0, free_after = 0;
            CUDA_OK(cudaMemGetInfo(&free_before, nullptr));
            CHECK_TRUE(fdit_spatial_lut_apply_rgb_f32(src_d, dst_d, lut_d, nullptr, nullptr, W, H, &c, 0) == 0,
                       "leak-check cycle run returns 0");
            CUDA_OK(cudaDeviceSynchronize());
            CUDA_OK(cudaMemGetInfo(&free_after, nullptr));
            char msg[96];
            std::snprintf(msg, sizeof(msg), "cycle %d: cudaMemGetInfo delta == 0 (zero workspace)", cycle);
            CHECK_TRUE(free_after == free_before, msg);
        }

        cudaEventDestroy(t0); cudaEventDestroy(t1);
        cudaFree(src_d); cudaFree(dst_d); cudaFree(lut_d);
    }

    /* ====== NaN/Inf source pixels never emit NaN RGB ====== */
    {
        const int W = 8, H = 8, N = 5; size_t n = (size_t)W * H * 3;
        std::vector<float> lut_h, src_h(n);
        make_identity_lut(N, lut_h);
        fill_src(n, src_h);
        /* Inject NaN and Inf bit patterns across several channels. */
        const uint32_t pats[4] = { 0x7FC00001u, 0xFFC00000u, 0x7F800000u, 0xFF800001u };
        for (size_t pix = 0; pix < (size_t)W * H && pix < n / 3u; ++pix) {
            for (int ch = 0; ch < 3; ++ch) {
                uint32_t b; std::memcpy(&b, &pats[(pix + (size_t)ch) & 3u], sizeof(uint32_t));
                std::memcpy(&src_h[pix * 3u + (size_t)ch], &b, sizeof(uint32_t));
            }
        }

        FditSpatialLutConfig c; fdit_spatial_lut_default_config(&c);
        c.lut_size = N; c.num_luts = 1; c.lut_strength[0] = 1.0f;

        float *src_d, *dst_d, *lut_d;
        CUDA_OK(cudaMalloc(&src_d, n * sizeof(float)));
        CUDA_OK(cudaMalloc(&dst_d, n * sizeof(float)));
        CUDA_OK(cudaMalloc(&lut_d, lut_h.size() * sizeof(float)));
        CUDA_OK(cudaMemcpy(src_d, src_h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(lut_d, lut_h.data(), lut_h.size() * sizeof(float), cudaMemcpyHostToDevice));

        CHECK_TRUE(fdit_spatial_lut_apply_rgb_f32(src_d, dst_d, lut_d, nullptr, nullptr, W, H, &c, 0) == 0,
                   "NaN-input run returns 0");
        CUDA_OK(cudaDeviceSynchronize());
        std::vector<float> out(n);
        CUDA_OK(cudaMemcpy(out.data(), dst_d, n * sizeof(float), cudaMemcpyDeviceToHost));
        size_t nan_out = 0;
        for (size_t i = 0; i < n; ++i) if (std::isnan(out[i])) ++nan_out;
        CHECK_TRUE(nan_out == 0, "NaN/Inf inputs never emit NaN RGB");

        cudaFree(src_d); cudaFree(dst_d); cudaFree(lut_d);
    }

    std::printf(g_failures == 0 ? "ALL SPATIAL-LUT TESTS PASSED\n"
                                : "SPATIAL-LUT TESTS FAILED (%d)\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}
