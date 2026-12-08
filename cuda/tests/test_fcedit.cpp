/*
 * Wave FD-W13 — FCEdit (arXiv:2611.37258) unit tests: pure-CUDA zero-cuFFT
 * Frequency-Calibrated Endpoint Correction for source-consistent inversion-free
 * flow editing. Covers: C ABI defaults + NULL/dim/scalar/workspace guards;
 * exact orthonormal 2D DCT-II -> IDCT-II round-trip (< 1e-4) on power-of-2
 * (64x64) and non-power-of-2 (96x72) latents; full CPU-reference parity on a
 * synthetic [16, 64, 64] latent with localized edit region (gate HIGH > 0.7 in
 * the edited region where v_tar diverges orthogonally from v_src and LOW < 0.15
 * on unchanged background); 0 B VRAM leak across 5 iterations; live wall-time
 * printout (< 1.0 ms @ [16, 64, 64]).
 *
 * CUDA test hygiene: every device call goes through cudaMalloc + cudaMemcpy
 * (never host .data() into kernels), every memcpy byte count is multiplied by
 * sizeof(T), output buffers are NaN-poisoned before each run (poison verified
 * via uint32_t bit compare), and std::isnan / std::isfinite are used for NaN
 * checks (never x != NAN).
 */
#include "fdit_samplers.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (cond) {                                                            \
            ++g_pass;                                                          \
        } else {                                                               \
            ++g_fail;                                                          \
            std::fprintf(stderr, "[FAIL] %s:%d: %s | ", __FILE__, __LINE__, #cond); \
            std::fprintf(stderr, __VA_ARGS__);                                 \
            std::fprintf(stderr, "\n");                                        \
        }                                                                      \
    } while (0)

/* ---- deterministic RNG (xorshift32 -> U(-1,1)) ---- */
uint32_t g_lcg = 0x9e3779b9u;
float frand() {
    g_lcg ^= g_lcg << 13; g_lcg ^= g_lcg >> 17; g_lcg ^= g_lcg << 5;
    return (static_cast<double>(g_lcg >> 8) / 16777216.0) * 2.0 - 1.0;
}

/* ---- NaN-bit helpers (hygiene rule 5: std::isnan + uint32_t bit compare) ---- */
static float nan_poison() {
    uint32_t bits = 0x7FC0DEADu; /* quiet NaN payload */
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}
static uint32_t float_bits(float f) {
    uint32_t b;
    std::memcpy(&b, &f, sizeof(b));
    return b;
}

static size_t query_used_vram() {
    (void)cudaDeviceSynchronize();
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    return total_b - free_b;
}

/* ---- device buffer wrapper: cudaMalloc + cudaMemcpy H2D/D2H only ---- */
struct DevF32 {
    float* d = nullptr;
    size_t n = 0;

    bool upload(const std::vector<float>& h) {
        reset();
        n = h.size();
        if (n == 0) return true;
        if (cudaMalloc(&d, n * sizeof(float)) != cudaSuccess) { d = nullptr; return false; }
        return cudaMemcpy(d, h.data(), n * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
    }
    bool download(std::vector<float>& h) const {
        h.resize(n);
        if (n == 0) return true;
        return cudaMemcpy(h.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
    }
    void reset() { if (d) { cudaFree(d); d = nullptr; } n = 0; }
    ~DevF32() { reset(); }
    DevF32() = default;
    DevF32(const DevF32&) = delete;
    DevF32& operator=(const DevF32&) = delete;
};

/* Raw workspace buffer (void*) with RAII free. */
struct DevRaw {
    void* d = nullptr;
    size_t bytes = 0;
    bool alloc(size_t n) { reset(); bytes = n; if (n == 0) return true; return cudaMalloc(&d, n) == cudaSuccess; }
    void reset() { if (d) { cudaFree(d); d = nullptr; } bytes = 0; }
    ~DevRaw() { reset(); }
    DevRaw() = default;
    DevRaw(const DevRaw&) = delete;
    DevRaw& operator=(const DevRaw&) = delete;
};

/* ---- CPU reference: exact orthonormal separable 2D DCT-II + DCT-III inverse ---- */
static const double kPiRef = 3.14159265358979323846;

static std::vector<double> cpu_dct2(const std::vector<double>& x, int H, int W) {
    const size_t hw = static_cast<size_t>(H) * static_cast<size_t>(W);
    std::vector<double> tmp(hw), out(hw);
    for (int y = 0; y < H; ++y) {                       /* rows along x */
        for (int kx = 0; kx < W; ++kx) {
            double a = 0.0;
            for (int n = 0; n < W; ++n) {
                a += x[static_cast<size_t>(y) * W + n] * std::cos(kPiRef * (2.0 * n + 1.0) * kx / (2.0 * W));
            }
            tmp[static_cast<size_t>(y) * W + kx] = a * ((kx == 0) ? std::sqrt(1.0 / W) : std::sqrt(2.0 / W));
        }
    }
    for (int kx = 0; kx < W; ++kx) {                    /* cols along y */
        for (int ky = 0; ky < H; ++ky) {
            double a = 0.0;
            for (int j = 0; j < H; ++j) {
                a += tmp[static_cast<size_t>(j) * W + kx] * std::cos(kPiRef * (2.0 * j + 1.0) * ky / (2.0 * H));
            }
            out[static_cast<size_t>(ky) * W + kx] = a * ((ky == 0) ? std::sqrt(1.0 / H) : std::sqrt(2.0 / H));
        }
    }
    return out;
}

/* Exact inverse of cpu_dct2: orthonormal DCT-III (transpose of DCT-II):
 *   x[j] = sum_i s_i * X[i] * cos(pi*(2j+1)*i / (2N)),  s_0=sqrt(1/N), s_i=sqrt(2/N).
 * Rows first (along x), then columns (along y), mirroring the GPU pass order. */
static std::vector<double> cpu_idct2(const std::vector<double>& X, int H, int W) {
    const size_t hw = static_cast<size_t>(H) * static_cast<size_t>(W);
    std::vector<double> tmp(hw), out(hw);
    for (int y = 0; y < H; ++y) {                       /* inverse rows along x */
        for (int j = 0; j < W; ++j) {
            double a = 0.0;
            for (int i = 0; i < W; ++i) {
                const double sc = (i == 0) ? std::sqrt(1.0 / W) : std::sqrt(2.0 / W);
                a += sc * X[static_cast<size_t>(y) * W + i] *
                     std::cos(kPiRef * (2.0 * j + 1.0) * i / (2.0 * W));
            }
            tmp[static_cast<size_t>(y) * W + j] = a;
        }
    }
    for (int jx = 0; jx < W; ++jx) {                    /* inverse cols along y */
        for (int jy = 0; jy < H; ++jy) {
            double a = 0.0;
            for (int i = 0; i < H; ++i) {
                const double sc = (i == 0) ? std::sqrt(1.0 / H) : std::sqrt(2.0 / H);
                a += sc * tmp[static_cast<size_t>(i) * W + jx] *
                     std::cos(kPiRef * (2.0 * jy + 1.0) * i / (2.0 * H));
            }
            out[static_cast<size_t>(jy) * W + jx] = a;
        }
    }
    return out;
}

/* Full FCEdit step in FP64 mirroring the GPU pipeline exactly. */
struct CpuFcEditOut { std::vector<double> z; std::vector<double> gate; };

static CpuFcEditOut cpu_fcedit_step(
    const FditFcEditConfig& cfg, std::vector<double> z, const std::vector<double>& xs,
    const std::vector<double>& vsc_cfg, const std::vector<double>& vtc_cfg,
    const std::vector<double>& vsc_cond, int C, int H, int W, float t_i, float dt_i, float c_w) {
    const int64_t hw = static_cast<int64_t>(H) * W;
    const int64_t m = static_cast<int64_t>(C) * hw;
    const double td = t_i, dtd = dt_i, ald = cfg.alpha, epsd = cfg.eps;

    std::vector<double> delta(m);
    for (int64_t i = 0; i < m; ++i) {
        delta[i] = xs[i] - z[i] + td * (vtc_cfg[i] - vsc_cond[i]);
    }
    /* per-channel forward DCT2 -> Wiener weights -> inverse DCT2 (= delta_bar) */
    std::vector<double> delta_bar(m);
    for (int c = 0; c < C; ++c) {
        std::vector<double> plane(delta.begin() + c * hw, delta.begin() + (c + 1) * hw);
        std::vector<double> coef = cpu_dct2(plane, H, W); /* rows then cols == GPU order */
        for (int ky = 0; ky < H; ++ky) {
            for (int kx = 0; kx < W; ++kx) {
                const double fy = ky / static_cast<double>(H);
                const double fx = kx / static_cast<double>(W);
                const double r = std::hypot(fy, fx);
                const double rcl = std::max(r, 1.0e-3);
                const double S = std::pow(1.0e-3 / rcl, cfg.beta); /* ratio form mirrors GPU */
                const double tpow = (td > 0.0) ? std::pow(td, cfg.tau) : 0.0;
                const double noise = (cfg.n0 == 0.0 || tpow == 0.0) ? 0.0 : cfg.n0 * tpow * std::pow(rcl, -cfg.nu);
                const double num = (1.0 - td) * (1.0 - td) * S;
                const double den = num + noise;
                const double wt = (den > 0.0) ? (num / den) : 0.0;
                coef[static_cast<size_t>(ky) * W + kx] *= wt / std::max(static_cast<double>(c_w), 1.0e-6);
            }
        }
        std::vector<double> back = cpu_idct2(coef, H, W); /* exact transpose inverse */
        for (int64_t i = 0; i < hw; ++i) delta_bar[c * hw + i] = back[i];
    }
    /* gate + in-place update */
    CpuFcEditOut out;
    out.gate.assign(static_cast<size_t>(hw), 0.0);
    for (int64_t p = 0; p < hw; ++p) {
        double dot = 0.0, n2 = 0.0, e_edit_sq = 0.0, e_corr_sq = 0.0;
        if (cfg.enable_sgd != 0) {
            for (int c = 0; c < C; ++c) {
                const int64_t idx = c * hw + p;
                dot += vtc_cfg[idx] * vsc_cfg[idx];
                n2 += vsc_cfg[idx] * vsc_cfg[idx];
            }
        }
        const double proj = (cfg.enable_sgd != 0) ? (dot / std::max(n2, epsd)) : 0.0;
        for (int c = 0; c < C; ++c) {
            const int64_t idx = c * hw + p;
            if (cfg.enable_sgd != 0) {
                const double ue = dtd * (vtc_cfg[idx] - proj * vsc_cfg[idx]);
                e_edit_sq += ue * ue;
            }
            e_corr_sq += delta_bar[idx] * delta_bar[idx];
        }
        double G;
        if (cfg.enable_sgd != 0) {
            const double e_edit = std::sqrt(e_edit_sq / C);
            const double e_corr = std::sqrt(e_corr_sq / C);
            G = e_edit / (e_edit + ald * e_corr + epsd);
        } else {
            G = 1.0;
        }
        out.gate[p] = G;
        for (int c = 0; c < C; ++c) {
            const int64_t idx = c * hw + p;
            const double ue = dtd * (vtc_cfg[idx] - vsc_cfg[idx]);
            /* SGD on: gated blend; SGD off (ablation): full u_edit + u_corr. */
            const double upd = (cfg.enable_sgd != 0)
                ? (G * ue + (1.0 - G) * (ald * delta_bar[idx]))
                : (ue + ald * delta_bar[idx]);
            z[idx] += upd;
        }
    }
    out.z = std::move(z);
    return out;
}

/* ------------------------------------------------------------------ */
/* 1. C ABI defaults + NULL / dim / scalar / workspace guards.          */
/* ------------------------------------------------------------------ */
static void test_defaults_and_guards() {
    FditFcEditConfig cfg{};
    fdit_fcedit_default_config(nullptr); /* must not crash */
    fdit_fcedit_default_config(&cfg);
    CHECK(std::fabs(cfg.alpha - 0.25f) < 1e-9f, "default alpha");
    CHECK(std::fabs(cfg.beta - 2.0f) < 1e-9f, "default beta");
    CHECK(std::fabs(cfg.n0 - 0.05f) < 1e-9f, "default n0");
    CHECK(std::fabs(cfg.tau - 2.0f) < 1e-9f, "default tau");
    CHECK(std::fabs(cfg.nu - 1.0f) < 1e-9f, "default nu");
    CHECK(std::fabs(cfg.eps - 1e-6f) < 1e-12f, "default eps");
    CHECK(cfg.enable_sgd == 1, "default enable_sgd");
    CHECK(cfg.reserved == 0, "default reserved");

    /* NaN-bit idiom sanity (hygiene rule 5). */
    CHECK(float_bits(nan_poison()) == 0x7FC0DEADu && std::isnan(nan_poison()), "nan poison bits");

    /* Tiny valid device buffers [1, 4, 4]: m=16 -> ws_required = 128 B. */
    const int C = 1, H = 4, W = 4;
    const size_t m_sz = static_cast<size_t>(C) * H * W;
    const size_t ws_req = m_sz * sizeof(float) * 2u;
    DevF32 dz, dxs, dvs, dvt, dvc, dgate;
    DevRaw dws;
    std::vector<float> h(m_sz, 0.5f);
    bool ok = dz.upload(h) && dxs.upload(h) && dvs.upload(h) && dvt.upload(h) && dvc.upload(h);
    ok = ok && dgate.upload(std::vector<float>(static_cast<size_t>(H) * W, 0.0f));
    ok = ok && dws.alloc(ws_req + 256u);
    CHECK(ok, "guard-suite buffer alloc");

    auto call = [&](const FditFcEditConfig* c, float* z, const float* xs, const float* vs,
                    const float* vt, const float* vc, float* gate, int32_t ch, int32_t hh, int32_t ww,
                    float t, float dt, float cw, void* ws, size_t wsb) {
        return fdit_fcedit_step_f32(c, z, xs, vs, vt, vc, gate, ch, hh, ww, t, dt, cw, ws, wsb, nullptr);
    };

    CHECK(call(&cfg, nullptr, dxs.d, dvs.d, dvt.d, dvc.d, nullptr, C, H, W, 0.5f, 1.0f, 1.0f, dws.d, ws_req + 256u) == -1, "NULL z -> -1");
    CHECK(call(&cfg, dz.d, nullptr, dvs.d, dvt.d, dvc.d, nullptr, C, H, W, 0.5f, 1.0f, 1.0f, dws.d, ws_req + 256u) == -1, "NULL x_src -> -1");
    CHECK(call(&cfg, dz.d, dxs.d, nullptr, dvt.d, dvc.d, nullptr, C, H, W, 0.5f, 1.0f, 1.0f, dws.d, ws_req + 256u) == -1, "NULL v_src_cfg -> -1");
    CHECK(call(&cfg, dz.d, dxs.d, dvs.d, dvt.d, nullptr, nullptr, C, H, W, 0.5f, 1.0f, 1.0f, dws.d, ws_req + 256u) == -1, "NULL v_src_cond -> -1");
    CHECK(fdit_fcedit_step_f32(nullptr, dz.d, dxs.d, dvs.d, dvt.d, dvc.d, nullptr, C, H, W, 0.5f, 1.0f, 1.0f, dws.d, ws_req + 256u, nullptr) == -1, "NULL cfg -> -1");

    CHECK(call(&cfg, dz.d, dxs.d, dvs.d, dvt.d, dvc.d, nullptr, 0, H, W, 0.5f, 1.0f, 1.0f, dws.d, ws_req + 256u) == -2, "channels=0 -> -2");
    CHECK(call(&cfg, dz.d, dxs.d, dvs.d, nullptr, dvc.d, nullptr, C, H, W, 0.5f, 1.0f, 1.0f, dws.d, ws_req + 256u) == -1, "NULL v_tar_cfg -> -1");
    CHECK(call(&cfg, dz.d, dxs.d, dvs.d, dvt.d, dvc.d, nullptr, C, 0, W, 0.5f, 1.0f, 1.0f, dws.d, ws_req + 256u) == -2, "height=0 -> -2");
    CHECK(call(&cfg, dz.d, dxs.d, dvs.d, dvt.d, dvc.d, nullptr, C, H, -8, 0.5f, 1.0f, 1.0f, dws.d, ws_req + 256u) == -2, "width<0 -> -2");
    CHECK(call(&cfg, dz.d, dxs.d, dvs.d, dvt.d, dvc.d, nullptr, C, 257, W, 0.5f, 1.0f, 1.0f, dws.d, ws_req + 256u) == -2, "height=257 -> -2");
    CHECK(call(&cfg, dz.d, dxs.d, dvs.d, dvt.d, dvc.d, nullptr, C, H, 300, 0.5f, 1.0f, 1.0f, dws.d, ws_req + 256u) == -2, "width=300 -> -2");
    CHECK(call(&cfg, dz.d, dxs.d, dvs.d, dvt.d, dvc.d, nullptr, C, H, W, NAN, 1.0f, 1.0f, dws.d, ws_req + 256u) == -2, "NaN t_i -> -2");
    CHECK(call(&cfg, dz.d, dxs.d, dvs.d, dvt.d, dvc.d, nullptr, C, H, W, 0.5f, HUGE_VALF, 1.0f, dws.d, ws_req + 256u) == -2, "inf dt_i -> -2");
    CHECK(call(&cfg, dz.d, dxs.d, dvs.d, dvt.d, dvc.d, nullptr, C, H, W, 0.5f, 1.0f, NAN, dws.d, ws_req + 256u) == -2, "NaN c_w -> -2");
    cfg.alpha = NAN;
    CHECK(call(&cfg, dz.d, dxs.d, dvs.d, dvt.d, dvc.d, nullptr, C, H, W, 0.5f, 1.0f, 1.0f, dws.d, ws_req + 256u) == -2, "NaN cfg.alpha -> -2");
    cfg.alpha = 0.25f;
    cfg.n0 = HUGE_VALF;
    CHECK(call(&cfg, dz.d, dxs.d, dvs.d, dvt.d, dvc.d, nullptr, C, H, W, 0.5f, 1.0f, 1.0f, dws.d, ws_req + 256u) == -2, "inf cfg.n0 -> -2");
    cfg.n0 = 0.05f;
    CHECK(call(&cfg, dz.d, dxs.d, dvs.d, dvt.d, dvc.d, nullptr, C, H, W, 0.5f, 1.0f, 1.0f, dws.d, ws_req - 1u) == -3, "ws_bytes short -> -3");
    CHECK(call(&cfg, dz.d, dxs.d, dvs.d, dvt.d, dvc.d, nullptr, C, H, W, 0.5f, 1.0f, 1.0f, dws.d, 0u) == -3, "ws_bytes=0 -> -3");
    CHECK(call(&cfg, dz.d, dxs.d, dvs.d, dvt.d, dvc.d, nullptr, C, H, W, 0.5f, 1.0f, 1.0f, dws.d, ws_req + 256u) == 0, "valid call with workspace -> 0");
    {
        std::vector<float> zback;
        CHECK(dz.download(zback), "download z after success");
        bool all_fin = true;
        for (float v : zback) if (!std::isfinite(v)) all_fin = false;
        CHECK(all_fin, "success output all finite (std::isfinite)");
    }
    CHECK(call(&cfg, dz.d, dxs.d, dvs.d, dvt.d, dvc.d, nullptr, C, H, W, 0.5f, 1.0f, 1.0f, nullptr, 0u) == 0, "NULL workspace internal alloc -> 0");
}

/* ------------------------------------------------------------------ */
/* 2. Exact DCT-II / IDCT-II round-trip via the public API (< 1e-4).   */
/*    With t_i = 0 the Wiener weight W(t,r) == 1 exactly and           */
/*    delta_i = x_src - Z_edit, so enable_sgd=0 reduces the step to an */
/*    analytic expectation that only holds if IDCT2(DCT2(x)) == x      */
/*    (orthonormal DCT-II is orthogonal; its exact inverse is the      */
/*    transposed orthonormal DCT-III operator).                        */
/*    Verified on power-of-2 (64x64) and non-power-of-2 (96x72).       */
/* ------------------------------------------------------------------ */
static void test_dct_roundtrip() {
    FditFcEditConfig cfg;
    fdit_fcedit_default_config(&cfg);
    cfg.enable_sgd = 0; /* gate buffer records G == 1.0; ablation update applies both terms */
    const int C = 4;
    const float t_i = 0.0f, dt_i = 0.7f, c_w = 1.0f;
    const int dims[2][2] = { {64, 64}, {96, 72} };
    for (int ci = 0; ci < 2; ++ci) {
        const int H = dims[ci][0], W = dims[ci][1];
        const int64_t hw = static_cast<int64_t>(H) * W;
        const int64_t m = static_cast<int64_t>(C) * hw;
        std::vector<float> xs(m), ze(m), vs(m), vt(m), vc(m);
        for (int64_t i = 0; i < m; ++i) {
            xs[i] = frand(); ze[i] = frand(); vs[i] = frand(); vt[i] = frand(); vc[i] = frand();
        }
        DevF32 dzx, dxs, dvs, dvt, dvc, dgate;
        DevRaw ws;
        bool ok = dzx.upload(ze) && dxs.upload(xs) && dvs.upload(vs) && dvt.upload(vt) && dvc.upload(vc);
        ok = ok && dgate.upload(std::vector<float>(static_cast<size_t>(hw), nan_poison()));
        ok = ok && ws.alloc(static_cast<size_t>(m) * sizeof(float) * 2u);
        CHECK(ok, "roundtrip buffers [%d,%d]", H, W);
        if (!ok) continue;

        /* Poison verification via uint32_t bit compare (hygiene rule 5). */
        std::vector<float> gpre(static_cast<size_t>(hw));
        CHECK(dgate.download(gpre), "gate pre-download [%d,%d]", H, W);
        CHECK(!gpre.empty() && float_bits(gpre[0]) == 0x7FC0DEADu && std::isnan(gpre[0]),
              "gate poison bits [%d,%d]", H, W);

        const int32_t rc = fdit_fcedit_step_f32(&cfg, dzx.d, dxs.d, dvs.d, dvt.d, dvc.d, dgate.d,
                                                C, H, W, t_i, dt_i, c_w, ws.d, ws.bytes, nullptr);
        CHECK(rc == 0, "roundtrip step rc=%d [%d,%d]", rc, H, W);

        std::vector<float> zout;
        std::vector<float> gout(static_cast<size_t>(hw));
        CHECK(dzx.download(zout), "z download [%d,%d]", H, W);
        CHECK(dgate.download(gout), "gate download [%d,%d]", H, W);

        double max_abs = 0.0;
        int nan_count = 0;
        for (int64_t i = 0; i < m; ++i) {
            if (std::isnan(zout[i])) { ++nan_count; continue; }
            /* Analytic expectation: t=0 gives delta = xs - ze; W == 1; ablation adds both terms. */
            const double exp_z = ze[i] + dt_i * (vt[i] - vs[i]) + cfg.alpha * (xs[i] - ze[i]);
            max_abs = std::max(max_abs, std::fabs(static_cast<double>(zout[i]) - exp_z));
        }
        CHECK(nan_count == 0, "roundtrip NaN count %d [%d,%d]", nan_count, H, W);
        CHECK(max_abs < 1e-4, "DCT round-trip max_abs %.3e [%d,%d]", max_abs, H, W);

        bool gate_ok = true;
        for (int64_t p = 0; p < hw; ++p) {
            if (std::isnan(gout[p]) || gout[p] != 1.0f) { gate_ok = false; break; }
        }
        CHECK(gate_ok, "enable_sgd=0 gives G == 1.0 everywhere [%d,%d]", H, W);
    }
}

static double dot_gram(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

/* ------------------------------------------------------------------ */
/* 3. Full CPU-reference parity on [16, 64, 64] with localized edit     */
/*    region + gate band checks + 0 B leak across cycles + wall time.   */
/* ------------------------------------------------------------------ */
static void test_parity_and_leak() {
    FditFcEditConfig cfg;
    fdit_fcedit_default_config(&cfg);
    const int C = 16, H = 64, W = 64;
    const int64_t hw = static_cast<int64_t>(H) * W;
    const int64_t m = static_cast<int64_t>(C) * hw;
    const float t_i = 0.4f, dt_i = 0.3f, c_w = 1.0f;

    g_lcg = 0x1234abcdu;
    std::vector<double> xs(m), ze(m), vsc(m), vtc(m), vcc(m);
    std::vector<float> fxs(m), fze(m), fvsc(m), fvtc(m), fvcc(m);
    for (int64_t p = 0; p < hw; ++p) {
        const int y = static_cast<int>(p / W), x = static_cast<int>(p % W);
        const bool edited = (y >= 16 && y < 48 && x >= 16 && x < 48);
        /* Per-pixel channel vectors: v_src_cfg random; cond == src_cfg; edited
         * pixels get an orthogonalized divergence scaled to dominate E_corr. */
        std::vector<double> a(C), b(C);
        for (int c = 0; c < C; ++c) { a[c] = frand(); b[c] = frand(); }
        double n2 = 0.0;
        for (int c = 0; c < C; ++c) n2 += a[c] * a[c];
        for (int c = 0; c < C; ++c) {
            const int64_t idx = static_cast<int64_t>(c) * hw + p;
            xs[idx] = frand();
            ze[idx] = frand() * 0.5;
            vsc[idx] = a[c];
            vcc[idx] = a[c];
            double perp = b[c];
            if (edited) {
                if (n2 > 0.0) perp -= (dot_gram(a, b)) / std::max(n2, static_cast<double>(cfg.eps)) * a[c];
                perp *= 3.0; /* strong orthogonal divergence -> HIGH gate */
                vtc[idx] = a[c] + perp;
            } else {
                vtc[idx] = a[c]; /* unchanged background -> LOW gate */
            }
        }
    }
    for (int64_t i = 0; i < m; ++i) {
        fxs[i] = static_cast<float>(xs[i]); fze[i] = static_cast<float>(ze[i]);
        fvsc[i] = static_cast<float>(vsc[i]); fvtc[i] = static_cast<float>(vtc[i]);
        fvcc[i] = static_cast<float>(vcc[i]);
    }

    DevF32 dzx, dxs, dvs, dvt, dvc, dgate;
    DevRaw ws;
    const size_t ws_req = static_cast<size_t>(m) * sizeof(float) * 2u;
    bool ok = dzx.upload(fze) && dxs.upload(fxs) && dvs.upload(fvsc) && dvt.upload(fvtc) && dvc.upload(fvcc);
    ok = ok && dgate.upload(std::vector<float>(static_cast<size_t>(hw), nan_poison()));
    ok = ok && ws.alloc(ws_req);
    CHECK(ok, "parity buffer alloc");
    if (!ok) return;

    auto step_once = [&]() {
        return fdit_fcedit_step_f32(&cfg, dzx.d, dxs.d, dvs.d, dvt.d, dvc.d, dgate.d,
                                    C, H, W, t_i, dt_i, c_w, ws.d, ws.bytes, nullptr);
    };

    /* Warm up once before any VRAM/timing assertions (hygiene rule 4). */
    CHECK(step_once() == 0, "parity warmup rc");
    (void)cudaStreamSynchronize(nullptr);

    /* CPU reference on identical FP32-rounded inputs. */
    std::vector<double> cz(ze), cx(xs), cvsc(vsc), cvtc(vtc), cvcc(vcc);
    const CpuFcEditOut ref = cpu_fcedit_step(cfg, std::move(cz), cx, cvsc, cvtc, cvcc,
                                             C, H, W, t_i, dt_i, c_w);

    /* Leak cycles: used VRAM must stay at baseline across repeated cycles. */
    const size_t base_vram = query_used_vram();
    bool leak_ok = true;
    for (int cyc = 0; cyc < 3; ++cyc) {
        CHECK(step_once() == 0, "parity cycle %d rc", cyc);
        (void)cudaStreamSynchronize(nullptr);
        if (query_used_vram() != base_vram) leak_ok = false;
    }
    CHECK(leak_ok, "0 B VRAM leak across 3 cycles after warmup");

    /* Timed iterations + wall time printout (< 1.0 ms @ [16,64,64]). */
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 5; ++it) CHECK(step_once() == 0, "timed iter %d rc", it);
    (void)cudaStreamSynchronize(nullptr);
    const auto t1 = std::chrono::steady_clock::now();
    const double ms_per_iter = std::chrono::duration<double, std::milli>(t1 - t0).count() / 5.0;
    std::printf("test_fcedit: live wall time %.3f ms/iter @ [16,64,64]\n", ms_per_iter);

    /* fdit_fcedit_step_f32 mutates d_z_edit IN PLACE, so warmup + leak cycles +
     * timed runs advanced it far beyond the single-step CPU reference `ref`.
     * Restore the pristine latent (H2D copy; byte count x sizeof(float)) and
     * take exactly ONE fresh step for the parity comparison. */
    CHECK(cudaMemcpy(dzx.d, fze.data(), static_cast<size_t>(m) * sizeof(float),
                     cudaMemcpyHostToDevice) == cudaSuccess, "restore z pre-parity");
    CHECK(step_once() == 0, "parity step rc");
    (void)cudaStreamSynchronize(nullptr);

    std::vector<float> zout(static_cast<size_t>(m));
    std::vector<float> gout(static_cast<size_t>(hw));
    CHECK(dzx.download(zout), "parity z download");
    CHECK(dgate.download(gout), "parity gate download");

    double max_abs = 0.0;
    int nan_count = 0;
    for (int64_t i = 0; i < m; ++i) {
        if (std::isnan(zout[i])) { ++nan_count; continue; }
        max_abs = std::max(max_abs, std::fabs(static_cast<double>(zout[i]) - ref.z[i]));
    }
    CHECK(nan_count == 0, "parity NaN count %d", nan_count);
    CHECK(max_abs < 1e-4, "parity max_abs %.3e", max_abs);

    /* Cosine similarity GPU vs CPU update vector. */
    double dot_a = 0.0, na = 0.0, nb = 0.0;
    for (int64_t i = 0; i < m; ++i) {
        const double a = static_cast<double>(zout[i]) - static_cast<double>(ze[i]);
        const double b = ref.z[i] - static_cast<double>(ze[i]);
        dot_a += a * b; na += a * a; nb += b * b;
    }
    const double cos_sim = (na > 0.0 && nb > 0.0) ? dot_a / (sqrt(na) * sqrt(nb)) : 1.0;
    CHECK(cos_sim > 0.99999, "parity cosine %.7f", cos_sim);

    /* Gate bands: HIGH (> 0.7) in edited region, LOW (< 0.15) on background. */
    double g_hi_min = 1e9, g_lo_max = -1e9;
    for (int64_t p = 0; p < hw; ++p) {
        const int y = static_cast<int>(p / W), x = static_cast<int>(p % W);
        const bool edited = (y >= 16 && y < 48 && x >= 16 && x < 48);
        CHECK(!std::isnan(gout[p]), "gate finite p=%lld", static_cast<long long>(p));
        if (edited) g_hi_min = std::min(g_hi_min, static_cast<double>(gout[p]));
        else g_lo_max = std::max(g_lo_max, static_cast<double>(gout[p]));
    }
    CHECK(g_hi_min > 0.7, "edited-region gate min %.4f > 0.7", g_hi_min);
    CHECK(g_lo_max < 0.15, "background gate max %.4f < 0.15", g_lo_max);
}

/* ------------------------------------------------------------------ */
/* 4. Adversarial domain / alignment / alias guards + edge shapes      */
/*    (t_i boundary, odd 63x65 analytic round-trip, beta=120/n0=0      */
/*     pole-free path, 256x256 finiteness + gate range, and a 0 B      */
/*     VRAM-leak cycle through the internal NULL-workspace alloc path).*/
/* ------------------------------------------------------------------ */
static void test_adversarial_guards_and_edges() {
    FditFcEditConfig cfg;
    fdit_fcedit_default_config(&cfg);

    auto call = [&](const FditFcEditConfig* c, float* z, const float* xs, const float* vs,
                    const float* vt, const float* vc, float* g, int32_t ch, int32_t hh, int32_t ww,
                    float t, float dt, float cw, void* ws, size_t wsb) {
        return fdit_fcedit_step_f32(c, z, xs, vs, vt, vc, g, ch, hh, ww, t, dt, cw, ws, wsb, nullptr);
    };

    /* Tiny valid buffers [1,8,8]: plane=256 B, ws_req=512 B, gate=256 B. */
    const int C = 1, H = 8, W = 8;
    const size_t m_sz   = static_cast<size_t>(C) * H * W; /* 64 floats */
    const size_t plane_b = m_sz * sizeof(float);          /* 256 B */
    const size_t ws_req  = plane_b * 2u;                  /* 512 B */
    DevF32 dz, dxs, dvs, dvt, dvc, dgate;
    DevRaw ws;
    std::vector<float> h(m_sz, 0.25f);
    bool ok = dz.upload(h) && dxs.upload(h) && dvs.upload(h) && dvt.upload(h) && dvc.upload(h);
    ok = ok && dgate.upload(std::vector<float>(m_sz, 0.0f));
    ok = ok && ws.alloc(ws_req);
    CHECK(ok, "adversarial buffer alloc");
    if (!ok) return;

    /* Shorthand device pointers (all 4-B aligned cudaMalloc bases). */
    float* const pz = dz.d;
    const float* const px = dxs.d;
    const float* const pv = dvs.d;
    const float* const pt = dvt.d;
    const float* const pc = dvc.d;

    /* Guard probe on the tiny [1,8,8] buffers: 'which' selects a deliberately
     * corrupted buffer slot; returns the API rc.
     * 0=z misaligned, 1=x_src misaligned, 2=ws misaligned,
     * 3=ws aliases z_edit, 4=gate aliases z_edit, 5=x_src aliases z_edit,
     * 6=clean call at time tt. */
    auto probe = [&](const FditFcEditConfig* c, int which, float tt) -> int32_t {
        float* zz = pz;
        const float* xx = px;
        /* Default to the real spatial gate buffer so clean calls actually write
         * G(p) (a NULL gate would leave nan_poison() in place and corrupt any
         * downstream range check). Case 4 overrides with the aliasing target. */
        float* gg = dgate.d;
        void* wv = ws.d;
        size_t wb = ws_req;
        switch (which) {
            case 0: zz = reinterpret_cast<float*>(reinterpret_cast<char*>(pz) + 1); break;
            case 1: xx = reinterpret_cast<const float*>(reinterpret_cast<const char*>(px) + 1); break;
            case 2: wv = reinterpret_cast<char*>(ws.d) + 1; break;
            case 3: wv = pz; break;
            case 4: gg = pz; break;
            case 5: xx = pz; break;
            default: break;
        }
        return fdit_fcedit_step_f32(c, zz, xx, pv, pt, pc, gg, C, H, W, tt, 1.0f, 1.0f, wv, wb, nullptr);
    };

    /* --- P0 domain guards -> -2 --- */
    { FditFcEditConfig b = cfg; b.eps = 0.0f;    CHECK(call(&b, dz.d, dxs.d, dvs.d, dvt.d, dvc.d, nullptr, C, H, W, 0.5f, 1.0f, 1.0f, ws.d, ws_req) == -2, "eps<=0 -> -2"); }
    { FditFcEditConfig b = cfg; b.alpha = -0.5f; CHECK(call(&b, dz.d, dxs.d, dvs.d, dvt.d, dvc.d, nullptr, C, H, W, 0.5f, 1.0f, 1.0f, ws.d, ws_req) == -2, "alpha<0 -> -2"); }
    { FditFcEditConfig b = cfg; b.n0 = -1.0f;    CHECK(call(&b, dz.d, dxs.d, dvs.d, dvt.d, dvc.d, nullptr, C, H, W, 0.5f, 1.0f, 1.0f, ws.d, ws_req) == -2, "n0<0 -> -2"); }
    { FditFcEditConfig b = cfg; b.beta = -2.0f;  CHECK(call(&b, dz.d, dxs.d, dvs.d, dvt.d, dvc.d, nullptr, C, H, W, 0.5f, 1.0f, 1.0f, ws.d, ws_req) == -2, "beta<0 -> -2"); }
    { FditFcEditConfig b = cfg; b.tau = -1.0f;   CHECK(call(&b, dz.d, dxs.d, dvs.d, dvt.d, dvc.d, nullptr, C, H, W, 0.5f, 1.0f, 1.0f, ws.d, ws_req) == -2, "tau<0 -> -2"); }
    { FditFcEditConfig b = cfg; b.nu = -1.0f;    CHECK(call(&b, dz.d, dxs.d, dvs.d, dvt.d, dvc.d, nullptr, C, H, W, 0.5f, 1.0f, 1.0f, ws.d, ws_req) == -2, "nu<0 -> -2"); }
    { FditFcEditConfig b = cfg; b.reserved = 7;
      CHECK(call(&b, dz.d, dxs.d, dvs.d, dvt.d, dvc.d, nullptr, C, H, W, 0.5f, 1.0f, 1.0f, ws.d, ws_req) == -2,
            "reserved!=0 -> -2"); }
    CHECK(call(&cfg, dz.d, dxs.d, dvs.d, dvt.d, dvc.d, nullptr, C, H, W, -0.1f, 1.0f, 1.0f, ws.d, ws_req) == -2,
          "t_i<0 -> -2");
    CHECK(call(&cfg, dz.d, dxs.d, dvs.d, dvt.d, dvc.d, nullptr, C, H, W, 1.5f, 1.0f, 1.0f, ws.d, ws_req) == -2,
          "t_i>1 -> -2");
    CHECK(call(&cfg, dz.d, dxs.d, dvs.d, dvt.d, dvc.d, nullptr, C, H, W, 1.0f, 1.0f, 1.0f, ws.d, ws_req) == 0,
          "t_i=1.0 boundary accepted");

    /* --- P0 alignment & alias guards -> -2 --- */
    CHECK(probe(&cfg, 0, 0.5f) == -2, "misaligned z_edit -> -2");
    CHECK(probe(&cfg, 1, 0.5f) == -2, "misaligned x_src -> -2");
    CHECK(probe(&cfg, 2, 0.5f) == -2, "misaligned ws -> -2");
    CHECK(probe(&cfg, 3, 0.5f) == -2, "ws aliases z_edit -> -2");
    CHECK(probe(&cfg, 4, 0.5f) == -2, "gate aliases z_edit -> -2");
    CHECK(probe(&cfg, 5, 0.5f) == -2, "x_src aliases z_edit -> -2");

    /* --- beta=120 / n0=0 pole-free path: finite outputs, gate in [0,1] --- */
    {
        dz.upload(h); dxs.upload(h); dvs.upload(h); dvt.upload(h); dvc.upload(h);
        /* Gate buffer is SPATIAL [H*W], not channel-major [C*H*W]. */
        const size_t gate_hw = static_cast<size_t>(H) * W;
        dgate.upload(std::vector<float>(gate_hw, nan_poison()));
        FditFcEditConfig b = cfg; b.beta = 120.0f; b.n0 = 0.0f;
        CHECK(probe(&b, 6, 0.5f) == 0, "beta=120/n0=0 clean call rc");
        std::vector<float> zb(m_sz), gb(gate_hw);
        CHECK(dz.download(zb), "beta-block z download");
        CHECK(dgate.download(gb), "beta-block gate download");
        bool fin = true, grange = true;
        for (float v : zb) if (!std::isfinite(v)) fin = false;
        for (float v : gb) if (!std::isfinite(v) || v < 0.0f || v > 1.0f) grange = false;
        CHECK(fin, "beta=120 outputs finite (no NaN pole)");
        CHECK(grange, "beta=120 gates within [0,1]");
    }

    /* --- Odd non-power-of-2 shape 63x65: analytic round-trip at t=0 --- */
    {
        const int Co = 2, Ho = 63, Wo = 65;
        const int64_t hwo = static_cast<int64_t>(Ho) * Wo; /* 4095 */
        const int64_t mo  = static_cast<int64_t>(Co) * hwo; /* 8190 */
        std::vector<float> xs(mo), ze(mo), vs(mo), vt(mo), vc(mo);
        for (int64_t i = 0; i < mo; ++i) {
            xs[i] = frand(); ze[i] = frand(); vs[i] = frand(); vt[i] = frand(); vc[i] = frand();
        }
        DevF32 oz, oxs, ovs, ovt, ovc, ogate;
        DevRaw ows;
        bool ook = oz.upload(ze) && oxs.upload(xs) && ovs.upload(vs) && ovt.upload(vt) && ovc.upload(vc);
        ook = ook && ogate.upload(std::vector<float>(static_cast<size_t>(hwo), nan_poison()));
        ook = ook && ows.alloc(static_cast<size_t>(mo) * sizeof(float) * 2u);
        CHECK(ook, "odd-shape buffer alloc");
        if (ook) {
            FditFcEditConfig oc = cfg; oc.enable_sgd = 0;
            const size_t ows_req = static_cast<size_t>(mo) * sizeof(float) * 2u;
            const int32_t orc = fdit_fcedit_step_f32(
                &oc, oz.d, oxs.d, ovs.d, ovt.d, ovc.d, ogate.d,
                Co, Ho, Wo, 0.0f, 0.7f, 1.0f, ows.d, ows_req, nullptr);
            CHECK(orc == 0, "odd-shape step rc=%d", orc);
            std::vector<float> zo(static_cast<size_t>(mo)), go(static_cast<size_t>(hwo));
            CHECK(oz.download(zo), "odd-shape z download");
            CHECK(ogate.download(go), "odd-shape gate download");
            double max_abs = 0.0;
            int nancount = 0;
            for (int64_t i = 0; i < mo; ++i) {
                if (std::isnan(zo[i])) { ++nancount; continue; }
                const double exp_z = ze[i] + 0.7 * (vt[i] - vs[i]) + cfg.alpha * (xs[i] - ze[i]);
                max_abs = std::max(max_abs, std::fabs(static_cast<double>(zo[i]) - exp_z));
            }
            CHECK(nancount == 0, "odd-shape NaN count %d", nancount);
            CHECK(max_abs < 1e-4, "odd-shape analytic round-trip max_abs %.3e", max_abs);
            bool gate_one = true;
            for (int64_t p = 0; p < hwo; ++p) if (go[p] != 1.0f) gate_one = false;
            CHECK(gate_one, "odd-shape enable_sgd=0 => G == 1.0 everywhere");
        }
    }

    /* --- 256x256 edge + 0 B leak through internal NULL workspace --- */
    {
        const int Cg = 2, Hg = 256, Wg = 256;
        const int64_t hwg = static_cast<int64_t>(Hg) * Wg;   /* 65536 */
        const int64_t mg  = static_cast<int64_t>(Cg) * hwg;  /* 131072 */
        std::vector<float> zg(mg), xg(mg), vg(mg), tg(mg), cg(mg);
        for (int64_t i = 0; i < mg; ++i) {
            zg[i] = frand() * 0.5f; xg[i] = frand(); vg[i] = frand(); tg[i] = frand(); cg[i] = frand();
        }
        DevF32 gz, gxs, gvs, gvt, gvc, ggate;
        bool gok = gz.upload(zg) && gxs.upload(xg) && gvs.upload(vg) && gvt.upload(tg) && gvc.upload(cg);
        gok = gok && ggate.upload(std::vector<float>(static_cast<size_t>(hwg), nan_poison()));
        CHECK(gok, "256x256 buffer alloc");
        if (gok) {
            auto stepg = [&]() {
                return fdit_fcedit_step_f32(
                    &cfg, gz.d, gxs.d, gvs.d, gvt.d, gvc.d, ggate.d,
                    Cg, Hg, Wg, 0.4f, 0.3f, 1.0f, nullptr, 0u, nullptr);
            };
            CHECK(stepg() == 0, "256x256 warmup rc"); /* warm up once before VRAM assertions */
            (void)cudaStreamSynchronize(nullptr);
            const size_t base_g = query_used_vram();
            bool leak_g = true;
            for (int cyc = 0; cyc < 3; ++cyc) {
                CHECK(stepg() == 0, "256x256 cycle %d rc", cyc);
                (void)cudaStreamSynchronize(nullptr);
                if (query_used_vram() != base_g) leak_g = false;
            }
            CHECK(leak_g, "256x256 NULL-workspace path: 0 B leak across cycles");
            std::vector<float> zo(static_cast<size_t>(mg)), go(static_cast<size_t>(hwg));
            CHECK(gz.download(zo), "256x256 z download");
            CHECK(ggate.download(go), "256x256 gate download");
            bool fing = true, grange = true;
            for (int64_t i = 0; i < mg; ++i) if (!std::isfinite(zo[i])) fing = false;
            for (int64_t p = 0; p < hwg; ++p)
                if (!std::isfinite(go[p]) || go[p] < 0.0f || go[p] > 1.0f) grange = false;
            CHECK(fing, "256x256 outputs finite");
            CHECK(grange, "256x256 gates within [0,1]");
        }
    }
}

/* ------------------------------------------------------------------ */
/* 5. Precision & aliasing regressions: (a) 256x256 analytic DCT       */
/*    round-trip at alpha=1.0 stays < 1e-4 after the FP64 phase-shifted */
/*    sine fix; (b) read-only const-const aliasing                     */
/*    (d_v_src_cfg == d_v_src_cond, CFG=1.0 callers) returns rc==0 and */
/*    matches the separate-buffer result bit-for-bit.                  */
/* ------------------------------------------------------------------ */
static void test_precision_and_const_alias() {
    FditFcEditConfig cfg;
    fdit_fcedit_default_config(&cfg);

    /* (a) 256x256 round-trip, alpha = 1.0, t_i = 0 -> analytic expectation only
     * holds if IDCT2(DCT2(x)) == x within tolerance. */
    {
        const int C = 1, H = 256, W = 256;
        const int64_t hw = static_cast<int64_t>(H) * W;
        const int64_t m = static_cast<int64_t>(C) * hw;
        std::vector<float> xs(m), ze(m), vs(m), vt(m), vc(m);
        for (int64_t i = 0; i < m; ++i) {
            xs[i] = frand(); ze[i] = frand(); vs[i] = frand(); vt[i] = frand(); vc[i] = frand();
        }
        DevF32 dzx, dxs, dvs, dvt, dvc, dgate;
        DevRaw ws;
        bool ok = dzx.upload(ze) && dxs.upload(xs) && dvs.upload(vs) && dvt.upload(vt) && dvc.upload(vc);
        ok = ok && dgate.upload(std::vector<float>(static_cast<size_t>(hw), nan_poison()));
        ok = ok && ws.alloc(static_cast<size_t>(m) * sizeof(float) * 2u);
        CHECK(ok, "precision-256 buffer alloc");
        if (!ok) return;
        FditFcEditConfig pc = cfg; pc.enable_sgd = 0; pc.alpha = 1.0f;
        const size_t pws_req = static_cast<size_t>(m) * sizeof(float) * 2u;
        const int32_t rc = fdit_fcedit_step_f32(
            &pc, dzx.d, dxs.d, dvs.d, dvt.d, dvc.d, dgate.d,
            C, H, W, 0.0f, 0.7f, 1.0f, ws.d, pws_req, nullptr);
        CHECK(rc == 0, "precision-256 step rc=%d", rc);
        std::vector<float> zout(static_cast<size_t>(m));
        CHECK(dzx.download(zout), "precision-256 z download");
        double max_abs = 0.0;
        int nancount = 0;
        for (int64_t i = 0; i < m; ++i) {
            if (std::isnan(zout[i])) { ++nancount; continue; }
            const double exp_z = ze[i] + 0.7 * (vt[i] - vs[i]) + pc.alpha * (xs[i] - ze[i]);
            max_abs = std::max(max_abs, std::fabs(static_cast<double>(zout[i]) - exp_z));
        }
        CHECK(nancount == 0, "precision-256 NaN count %d", nancount);
        CHECK(max_abs < 1e-4, "precision-256 alpha=1.0 round-trip max_abs %.3e", max_abs);
    }

    /* (b) const-const aliasing: v_src_cond == v_src_cfg must be accepted and
     * produce bit-identical output to the separate-buffer run. */
    {
        const int C = 1, H = 8, W = 8;
        const size_t m_sz = static_cast<size_t>(C) * H * W;
        std::vector<float> h(m_sz, 0.3f), ht(m_sz, -0.7f);
        DevF32 dz1, dz2, dxs, dvs, dvt, dvc;
        DevRaw ws1, ws2;
        bool ok = dz1.upload(h) && dz2.upload(h) && dxs.upload(h) && dvs.upload(h) && dvt.upload(ht) && dvc.upload(h);
        ok = ok && ws1.alloc(m_sz * sizeof(float) * 2u) && ws2.alloc(m_sz * sizeof(float) * 2u);
        CHECK(ok, "alias buffers alloc");
        if (!ok) return;
        const size_t awsb = m_sz * sizeof(float) * 2u;
        const int32_t rc_sep = fdit_fcedit_step_f32(
            &cfg, dz1.d, dxs.d, dvs.d, dvt.d, dvc.d, nullptr,
            C, H, W, 0.5f, 1.0f, 1.0f, ws1.d, awsb, nullptr);
        CHECK(rc_sep == 0, "separate-buffer rc=%d", rc_sep);
        /* Same call but pass dvs.d as BOTH v_src_cfg and v_src_cond. */
        const int32_t rc_alias = fdit_fcedit_step_f32(
            &cfg, dz2.d, dxs.d, dvs.d, dvt.d, dvs.d, nullptr,
            C, H, W, 0.5f, 1.0f, 1.0f, ws2.d, awsb, nullptr);
        CHECK(rc_alias == 0, "const-const alias rc=%d (must not be rejected)", rc_alias);
        std::vector<float> z1(m_sz), z2(m_sz);
        CHECK(dz1.download(z1), "alias z1 download");
        CHECK(dz2.download(z2), "alias z2 download");
        bool bit_eq = true;
        for (size_t i = 0; i < m_sz; ++i) {
            if (float_bits(z1[i]) != float_bits(z2[i])) { bit_eq = false; break; }
        }
        CHECK(bit_eq, "const-const alias output bit-for-bit identical");
    }
}

} /* namespace */

int main() {
    test_defaults_and_guards();
    test_dct_roundtrip();
    test_parity_and_leak();
    test_adversarial_guards_and_edges();
    test_precision_and_const_alias();
    std::printf("\ntest_fcedit: %d PASSED, %d FAILED\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
