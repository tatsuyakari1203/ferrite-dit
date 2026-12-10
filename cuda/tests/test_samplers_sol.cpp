/* Ferrite-DiT Wave FD-W31q -- test_samplers_sol.cpp
 * Standalone C++17 verification + Speed-of-Light suite for the samplers SoL path
 * (FCEdit fused coalesced tiled 2D DCT+Wiener+IDCT + pure-FP32 prep/gate +
 * FP32-chunked float4 CFG-Zero* & APG + vectorized vel_to_x0) vs the VERBATIM
 * legacy kernels selected by FDIT_SAMPLERS_LEGACY=1 (read on every call).
 * ZERO private paths: only the public FDIT_API exports from fdit_samplers.h.
 *
 * Coverage:
 *   - FCEdit parity SoL vs legacy on [16,64,64], [32,128,128], [8,129,65]
 *     (odd H & W!), [4,200,192] (128<H<=256 kTW=16 path!) and [4,16,32] with
 *     enable_sgd {0,1}, n0 {0,0.05}, t_i {0.0,0.5,1.0}, beta {2,120} on the
 *     small shape, collinear v_tar==v_src cancellation guard; z_edit & gate_opt
 *     parity <= 1e-4 max abs.
 *   - CFG-Zero* parity on n in {0, 1, 7, 4097, 2M}, in-place v_out==v_cond,
 *     NaN/Inf hostile inputs and extreme 1e20..1e37 overflow inputs (<= 1e-5 rel).
 *   - APG parity on n in {1, 13, 4099, 2M}, mom {null, non-null}, in-place,
 *     NaN/Inf & 1e20 overflow inputs (<= 1e-5 rel), mom state parity.
 *   - vel_to_x0 parity FP32 & BF16, aligned & unaligned (+4B) + tail lengths,
 *     in-place out==z_t -> 0-ULP bit-exact (uint32 compare).
 *   - CUDA Graph capture + 5 poisoned replays (0-ULP vs eager) for fcedit,
 *     cfg_zero_star, apg and vel_to_x0; dst buffers poisoned before capture AND
 *     before every replay; inputs restored before every replay.
 *   - Warm 3-cycle cudaMemGetInfo VRAM leak audit (delta == 0 exactly) after one
 *     warmup cycle covering all four ops (internal alloc/free path).
 *   - Interleaved ABBA benchmark (A-B-B-A x2, 2 timed reps per slot = 8 reps per
 *     mode; legacy_on captured BY VALUE in every lambda) for fcedit 16x64x64 /
 *     32x128x128 / 16x256x256, cfg_zero* 16M, apg (mom) 16M, apg (no-mom) 16M,
 *     vel_to_x0 FP32 16M and BF16 16M; speedup table printed.
 *
 * CUDA test hygiene honored throughout: host vectors NEVER reach a kernel
 * directly (always cudaMalloc + cudaMemcpyHostToDevice), every cudaMemcpy byte
 * count is an explicit sizeof(T) product, device output buffers are poisoned
 * (0x7FC0DEAD qNaN bits) before every graph capture/replay usage, the leak bench
 * warms up once before asserting delta == 0 across 3 repeated cycles, and NaN
 * checks use std::isnan with NaN bits compared via uint32_t (never `x != NAN`).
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
#include <functional>
#include <vector>

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic ignored "-Wformat-security" /* CHECK(cond, tag) passes a runtime string */
#endif

static int g_checks = 0;
static int g_fails  = 0;

#define CHECK(cond, ...)                                                        \
    do {                                                                        \
        ++g_checks;                                                             \
        if (!(cond)) { ++g_fails;                                               \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__);                    \
            std::printf(__VA_ARGS__);                                           \
            std::printf("\n"); }                                                \
    } while (0)

/* Relative tolerance check: |a-b| <= tol * (|b| + floorv). */
#define CHECK_REL(a, b, tol, floorv, ...)                                       \
    do {                                                                        \
        ++g_checks;                                                             \
        const double _a = (double)(a), _b = (double)(b);                        \
        const double _d = std::fabs(_a - _b);                                   \
        if (!(_d <= (tol) * (std::fabs(_b) + (floorv)))) { ++g_fails;           \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__);                    \
            std::printf(__VA_ARGS__);                                           \
            std::printf(" (|%.6e - %.6e| = %.3e)\n", _a, _b, _d); }             \
    } while (0)

#define CU(call)                                                                \
    do {                                                                        \
        ++g_checks;                                                             \
        const cudaError_t _e = (call);                                          \
        if (_e != cudaSuccess) { ++g_fails;                                     \
            std::printf("FAIL %s:%d: CUDA error %s (%s)\n",                     \
                        __FILE__, __LINE__, cudaGetErrorName(_e), #call); }     \
    } while (0)

/* ---- deterministic RNG (xorshift32 -> U(-1,1)) ---- */
static uint32_t g_lcg = 0x9e3779b9u;
static float frand() {
    g_lcg ^= g_lcg << 13; g_lcg ^= g_lcg >> 17; g_lcg ^= g_lcg << 5;
    return (static_cast<double>(g_lcg >> 8) / 16777216.0) * 2.0 - 1.0;
}

/* ---- NaN-bit helpers (hygiene rule 5: std::isnan + uint32_t bit compare) ---- */
static uint32_t fbits(float f) { uint32_t b; std::memcpy(&b, &f, sizeof(b)); return b; }
static float bits_f(uint32_t b) { float f; std::memcpy(&f, &b, sizeof(f)); return f; }
static const uint32_t kPoison32 = 0x7FC0DEADu; /* quiet-NaN poison payload */

/* Manual RNE fp32 -> bf16 bit pattern (matches __float2bfloat16_rn for finite). */
static uint16_t f32_to_bf16_bits(float f) {
    uint32_t b; std::memcpy(&b, &f, sizeof(b));
    const uint32_t lsb = (b >> 16) & 1u;
    const uint32_t rounded = b + 0x7FFFu + lsb;
    return static_cast<uint16_t>(rounded >> 16);
}

static void set_legacy(bool on) { ::setenv("FDIT_SAMPLERS_LEGACY", on ? "1" : "0", 1); }

static size_t query_used_vram() {
    (void)cudaDeviceSynchronize();
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    return total_b - free_b;
}

/* ---- device buffer wrappers: cudaMalloc + cudaMemcpy H2D/D2H only ---- */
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

struct DevU16 {
    uint16_t* d = nullptr;
    size_t n = 0;
    bool upload(const std::vector<uint16_t>& h) {
        reset();
        n = h.size();
        if (n == 0) return true;
        if (cudaMalloc(&d, n * sizeof(uint16_t)) != cudaSuccess) { d = nullptr; return false; }
        return cudaMemcpy(d, h.data(), n * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess;
    }
    bool download(std::vector<uint16_t>& h) const {
        h.resize(n);
        if (n == 0) return true;
        return cudaMemcpy(h.data(), d, n * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess;
    }
    void reset() { if (d) { cudaFree(d); d = nullptr; } n = 0; }
    ~DevU16() { reset(); }
    DevU16() = default;
    DevU16(const DevU16&) = delete;
    DevU16& operator=(const DevU16&) = delete;
};

struct DevRaw {
    void* d = nullptr;
    size_t bytes = 0;
    bool alloc(size_t nb) { reset(); bytes = nb; if (nb == 0) return true; return cudaMalloc(&d, nb) == cudaSuccess; }
    void reset() { if (d) { cudaFree(d); d = nullptr; } bytes = 0; }
    ~DevRaw() { reset(); }
    DevRaw() = default;
    DevRaw(const DevRaw&) = delete;
    DevRaw& operator=(const DevRaw&) = delete;
};

/* Poison a device float buffer with the qNaN payload (byte count = sizeof product). */
static void poison_dev_f32(float* d, size_t n) {
    std::vector<uint32_t> p(n, kPoison32);
    CU(cudaMemcpy(d, p.data(), n * sizeof(uint32_t), cudaMemcpyHostToDevice));
}

/* Hostile NaN/Inf sprinkling (every 7th NaN, every 11th +Inf, every 13th -Inf). */
static void sprinkle_hostile(std::vector<float>& v) {
    for (size_t i = 0; i < v.size(); ++i) {
        if (i % 7u == 3u)       v[i] = bits_f(0x7FC0DEADu);      /* qNaN   */
        else if (i % 11u == 5u) v[i] = HUGE_VALF;                /* +Inf   */
        else if (i % 13u == 7u) v[i] = -HUGE_VALF;               /* -Inf   */
    }
}

/* Extreme-magnitude sprinkling for the 1e20..1e37 FP64 overflow guard tests. */
static void sprinkle_extreme(std::vector<float>& v) {
    static const float kMag[] = { 1e20f, -1e20f, 1e25f, -1e25f, 1e30f, -1e30f, 1e37f, -1e37f };
    for (size_t i = 0; i < v.size(); ++i) {
        if (i % 5u == 2u) v[i] = kMag[(i / 5u) & 7u];
    }
}

/* ======================================================================== */
/* 1a. FCEdit parity SoL vs legacy.                                          */
/* ======================================================================== */

struct FcCase {
    int C, H, W;
    float alpha, beta, n0, tau, nu, eps;
    int sgd;
    float t_i, dt_i, cw;
    bool collinear;
};

static void fcedit_case(const FcCase& fc, const char* tag) {
    const int64_t m  = static_cast<int64_t>(fc.C) * fc.H * fc.W;
    const int64_t hw = static_cast<int64_t>(fc.H) * fc.W;

    std::vector<float> z(m), xs(m), vs(m), vt(m), vsc(m);
    for (int64_t i = 0; i < m; ++i) { z[i] = frand(); xs[i] = frand(); vs[i] = frand(); vsc[i] = frand(); }
    if (fc.collinear) vt.assign(vs.begin(), vs.end());
    else              for (int64_t i = 0; i < m; ++i) vt[i] = frand();

    DevF32 dz, dxs, dvs, dvt, dvsc, dgate;
    DevRaw ws;
    const size_t ws_bytes = static_cast<size_t>(m) * 2u * sizeof(float);
    CHECK(dz.upload(z) && dxs.upload(xs) && dvs.upload(vs) && dvt.upload(vt) && dvsc.upload(vsc), tag);
    CHECK(dgate.upload(std::vector<float>(static_cast<size_t>(hw), 0.0f)), tag);
    CHECK(ws.alloc(ws_bytes), tag);

    FditFcEditConfig cfg{};
    cfg.alpha = fc.alpha; cfg.beta = fc.beta; cfg.n0 = fc.n0;
    cfg.tau = fc.tau; cfg.nu = fc.nu; cfg.eps = fc.eps;
    cfg.enable_sgd = fc.sgd; cfg.reserved = 0;

    std::vector<float> zl(m), gl(hw), zo(m), go(hw);

    /* Legacy run (gate buffer poisoned so stale writes are visible). */
    set_legacy(true);
    poison_dev_f32(dgate.d, static_cast<size_t>(hw));
    CHECK(fdit_fcedit_step_f32(&cfg, dz.d, dxs.d, dvs.d, dvt.d, dvsc.d, dgate.d,
                               fc.C, fc.H, fc.W, fc.t_i, fc.dt_i, fc.cw, ws.d, ws_bytes, nullptr) == 0, tag);
    CHECK(dz.download(zl) && dgate.download(gl), tag);

    /* SoL run: restore in-place z_edit input, poison gate buffer first. */
    set_legacy(false);
    CHECK(dz.upload(z), tag);
    poison_dev_f32(dgate.d, static_cast<size_t>(hw));
    CHECK(fdit_fcedit_step_f32(&cfg, dz.d, dxs.d, dvs.d, dvt.d, dvsc.d, dgate.d,
                               fc.C, fc.H, fc.W, fc.t_i, fc.dt_i, fc.cw, ws.d, ws_bytes, nullptr) == 0, tag);
    CHECK(dz.download(zo) && dgate.download(go), tag);

    double max_z = 0.0, max_g = 0.0;
    bool fin = true, stale_poison = false;
    for (int64_t i = 0; i < m; ++i) {
        max_z = std::max(max_z, std::fabs(static_cast<double>(zo[i]) - zl[i]));
        if (!std::isfinite(zo[i])) fin = false;
    }
    for (int64_t i = 0; i < hw; ++i) {
        max_g = std::max(max_g, std::fabs(static_cast<double>(go[i]) - gl[i]));
        if (!std::isfinite(go[i])) fin = false;
        if (fbits(go[i]) == kPoison32) stale_poison = true; /* gate fully written */
    }
    CHECK(fin, tag);
    CHECK(!stale_poison, tag);
    CHECK(max_z <= 1e-4, "%s z_edit parity max_abs %.3e", tag, max_z);
    CHECK(max_g <= 1e-4, "%s gate_opt parity max_abs %.3e", tag, max_g);
}

static void test_fcedit_parity() {
    const int shapes[][3] = { {16, 64, 64}, {32, 128, 128}, {8, 129, 65}, {4, 200, 192}, {4, 16, 32} };
    char tag[96];
    for (int si = 0; si < 5; ++si) {
        const int C = shapes[si][0], H = shapes[si][1], W = shapes[si][2];
        const bool small = (C == 4 && H == 16 && W == 32);
        const float betas[2] = { 2.0f, small ? 120.0f : 2.0f };
        const int nbeta = small ? 2 : 1;
        for (int bi = 0; bi < nbeta; ++bi) {
            for (int sgd = 0; sgd <= 1; ++sgd) {
                for (int n0i = 0; n0i <= 1; ++n0i) {
                    for (int ti = 0; ti <= 2; ++ti) {
                        FcCase fc{};
                        fc.C = C; fc.H = H; fc.W = W;
                        fc.alpha = 0.25f; fc.beta = betas[bi];
                        fc.n0 = (n0i == 0) ? 0.0f : 0.05f;
                        fc.tau = 2.0f; fc.nu = 1.0f; fc.eps = 1e-6f;
                        fc.sgd = sgd;
                        fc.t_i = (ti == 0) ? 0.0f : (ti == 1 ? 0.5f : 1.0f);
                        fc.dt_i = 1.0f; fc.cw = 1.0f;
                        fc.collinear = false;
                        std::snprintf(tag, sizeof(tag), "fcedit [%d,%d,%d] sgd=%d n0=%.2f t=%.1f beta=%.0f",
                                      C, H, W, sgd, fc.n0, fc.t_i, fc.beta);
                        fcedit_case(fc, tag);
                    }
                }
            }
        }
        /* Collinear v_tar == v_src cancellation-guard case per shape. */
        FcCase fc{};
        fc.C = C; fc.H = H; fc.W = W;
        fc.alpha = 0.25f; fc.beta = 2.0f; fc.n0 = 0.05f;
        fc.tau = 2.0f; fc.nu = 1.0f; fc.eps = 1e-6f;
        fc.sgd = 1; fc.t_i = 0.5f; fc.dt_i = 1.0f; fc.cw = 1.0f;
        fc.collinear = true;
        std::snprintf(tag, sizeof(tag), "fcedit [%d,%d,%d] collinear", C, H, W);
        fcedit_case(fc, tag);
    }
    /* NULL gate_opt sanity on both paths. */
    DevF32 dz, dxs, dvs, dvt, dvsc; DevRaw ws;
    const int64_t m = 4 * 16 * 32;
    std::vector<float> z(m), xs(m), vs(m), vt(m), vsc(m);
    for (int64_t i = 0; i < m; ++i) { z[i] = frand(); xs[i] = frand(); vs[i] = frand(); vt[i] = frand(); vsc[i] = frand(); }
    CHECK(dz.upload(z) && dxs.upload(xs) && dvs.upload(vs) && dvt.upload(vt) && dvsc.upload(vsc), "null-gate upload");
    CHECK(ws.alloc(static_cast<size_t>(m) * 2u * sizeof(float)), "null-gate ws");
    FditFcEditConfig cfg{};
    cfg.alpha = 0.25f; cfg.beta = 2.0f; cfg.n0 = 0.05f; cfg.tau = 2.0f; cfg.nu = 1.0f;
    cfg.eps = 1e-6f; cfg.enable_sgd = 1; cfg.reserved = 0;
    set_legacy(true);
    CHECK(fdit_fcedit_step_f32(&cfg, dz.d, dxs.d, dvs.d, dvt.d, dvsc.d, nullptr,
                               4, 16, 32, 0.5f, 1.0f, 1.0f, ws.d, static_cast<size_t>(m) * 2u * sizeof(float), nullptr) == 0, "null-gate legacy rc");
    set_legacy(false);
    CHECK(dz.upload(z), "null-gate restore");
    CHECK(fdit_fcedit_step_f32(&cfg, dz.d, dxs.d, dvs.d, dvt.d, dvsc.d, nullptr,
                               4, 16, 32, 0.5f, 1.0f, 1.0f, ws.d, static_cast<size_t>(m) * 2u * sizeof(float), nullptr) == 0, "null-gate sol rc");
}

/* ======================================================================== */
/* 1b. CFG-Zero* parity SoL vs legacy (in-place, hostile + extreme inputs).   */
/* ======================================================================== */

static void cfg_zero_case(int64_t n, int variant, const char* tag) {
    /* variant: 0 benign, 1 hostile NaN/Inf, 2 extreme 1e20..1e37 */
    std::vector<float> vc(n > 0 ? static_cast<size_t>(n) : 1u), vu(vc.size());
    for (size_t i = 0; i < vc.size(); ++i) { vc[i] = frand(); vu[i] = frand(); }
    if (variant == 1) { sprinkle_hostile(vc); sprinkle_hostile(vu); }
    if (variant == 2) { sprinkle_extreme(vc); sprinkle_extreme(vu); }

    DevF32 dvc, dvu;
    DevRaw scratch;
    CHECK(dvc.upload(vc) && dvu.upload(vu), tag);
    CHECK(scratch.alloc(FDIT_GUIDANCE_SCRATCH_BYTES), tag);

    const float cfg_scale = 2.5f;
    const float eps = 1e-6f;

    std::vector<float> out_l(vc.size()), out_s(vc.size());
    float s_l = -1.0f, s_s = -1.0f;

    /* Legacy run -- in-place v_out == v_cond. */
    set_legacy(true);
    CHECK(fdit_guidance_cfg_zero_star_f32(dvc.d, dvu.d, dvc.d, n, cfg_scale, 0, eps,
                                          scratch.d, scratch.bytes, &s_l, nullptr) == 0, tag);
    CHECK(dvc.download(out_l), tag);

    /* SoL run -- in-place v_out == v_cond, inputs restored. */
    set_legacy(false);
    CHECK(dvc.upload(vc), tag);
    CHECK(fdit_guidance_cfg_zero_star_f32(dvc.d, dvu.d, dvc.d, n, cfg_scale, 0, eps,
                                          scratch.d, scratch.bytes, &s_s, nullptr) == 0, tag);
    CHECK(dvc.download(out_s), tag);

    bool fin = true;
    for (size_t i = 0; i < out_s.size(); ++i) if (!std::isfinite(out_s[i])) fin = false;
    CHECK(fin, tag);
    CHECK(std::isfinite(s_s), "%s s_star finite", tag);
    for (size_t i = 0; i < out_s.size(); ++i) {
        CHECK_REL(out_s[i], out_l[i], 1e-5, 1e-2, tag);
        if (g_fails > 64) break; /* keep failure spam bounded on huge n */
    }
    CHECK_REL(s_s, s_l, 1e-5, 1e-9, "%s s_star parity", tag);
}

static void test_cfg_zero_parity() {
    cfg_zero_case(0, 0, "cfgz n=0");
    cfg_zero_case(1, 0, "cfgz n=1");
    cfg_zero_case(7, 1, "cfgz n=7 hostile");
    cfg_zero_case(4097, 2, "cfgz n=4097 extreme");
    cfg_zero_case(2 * 1024 * 1024, 0, "cfgz n=2M benign");
    cfg_zero_case(4097, 1, "cfgz n=4097 hostile");
}

/* ======================================================================== */
/* 1c. APG parity SoL vs legacy (mom null / non-null, in-place).             */
/* ======================================================================== */

static void apg_case(int64_t n, bool with_mom, int variant, float norm_threshold, const char* tag) {
    std::vector<float> vc(n > 0 ? static_cast<size_t>(n) : 1u), vu(vc.size()), mom(vc.size());
    for (size_t i = 0; i < vc.size(); ++i) { vc[i] = frand(); vu[i] = frand(); mom[i] = frand() * 0.5f; }
    if (variant == 1) { sprinkle_hostile(vc); sprinkle_hostile(vu); }
    if (variant == 2) { sprinkle_extreme(vc); sprinkle_extreme(vu); }

    DevF32 dvc, dvu, dmom;
    DevRaw scratch;
    CHECK(dvc.upload(vc) && dvu.upload(vu), tag);
    if (with_mom) CHECK(dmom.upload(mom), tag);
    CHECK(scratch.alloc(FDIT_GUIDANCE_SCRATCH_BYTES), tag);

    const float cfg_scale = 3.0f, beta = 0.7f, eta = 2.0f;

    std::vector<float> out_l(vc.size()), out_s(vc.size()), ml(vc.size()), ms(vc.size());

    /* Legacy run -- in-place v_out == v_cond. */
    set_legacy(true);
    CHECK(fdit_guidance_apg_f32(dvc.d, dvu.d, with_mom ? dmom.d : nullptr, dvc.d, n,
                                cfg_scale, beta, norm_threshold, eta,
                                scratch.d, scratch.bytes, nullptr) == 0, tag);
    CHECK(dvc.download(out_l), tag);
    if (with_mom) CHECK(dmom.download(ml), tag);

    /* SoL run -- inputs + momentum restored. */
    set_legacy(false);
    CHECK(dvc.upload(vc), tag);
    if (with_mom) CHECK(dmom.upload(mom), tag);
    CHECK(fdit_guidance_apg_f32(dvc.d, dvu.d, with_mom ? dmom.d : nullptr, dvc.d, n,
                                cfg_scale, beta, norm_threshold, eta,
                                scratch.d, scratch.bytes, nullptr) == 0, tag);
    CHECK(dvc.download(out_s), tag);
    if (with_mom) CHECK(dmom.download(ms), tag);

    bool fin = true;
    for (size_t i = 0; i < out_s.size(); ++i) if (!std::isfinite(out_s[i])) fin = false;
    CHECK(fin, tag);
    for (size_t i = 0; i < out_s.size(); ++i) {
        CHECK_REL(out_s[i], out_l[i], 1e-5, 1e-2, tag);
        if (g_fails > 64) break;
    }
    if (with_mom) {
        for (size_t i = 0; i < ms.size(); ++i) {
            CHECK_REL(ms[i], ml[i], 1e-5, 1e-6, "%s mom parity", tag);
            if (g_fails > 64) break;
        }
    }
}

static void test_apg_parity() {
    apg_case(1, false, 0, 1e4f, "apg n=1 nomom");
    apg_case(13, true, 0, 1e4f, "apg n=13 mom");
    apg_case(4099, true, 1, 1e4f, "apg n=4099 mom hostile");
    apg_case(4099, false, 2, 0.5f, "apg n=4099 nomom extreme clip");
    apg_case(2 * 1024 * 1024, true, 2, 1e4f, "apg n=2M mom extreme");
}

/* ======================================================================== */
/* 1d. vel_to_x0 parity: FP32 & BF16, aligned/unaligned + tails, in-place.   */
/*      0-ULP bit-exact expected (identical per-element FP expression).      */
/* ======================================================================== */

static void vel_case(int64_t n, bool bf16, bool unaligned, float sigma, const char* tag) {
    std::vector<float> x(n > 0 ? static_cast<size_t>(n) : 1u);
    for (size_t i = 0; i < x.size(); ++i) x[i] = frand() * 2.0f;

    /* Host payload: FP32 floats or BF16-rounded uint16 bits. */
    std::vector<float> vf;
    std::vector<uint16_t> vb;
    if (bf16) { vb.resize(static_cast<size_t>(n)); for (int64_t i = 0; i < n; ++i) vb[i] = f32_to_bf16_bits(frand() * 2.0f); }
    else      { vf.resize(static_cast<size_t>(n)); for (int64_t i = 0; i < n; ++i) vf[i] = frand() * 2.0f; }

    DevF32 dx;
    DevU16 dvb;
    DevF32 dvf;
    CHECK(dx.upload(x), tag);
    if (bf16) CHECK(dvb.upload(vb), tag); else CHECK(dvf.upload(vf), tag);

    /* Pointer selection: unaligned = base + 4 bytes (4B-aligned, not 16B). */
    const void* vp = bf16 ? static_cast<const void*>(dvb.d) : static_cast<const void*>(dvf.d);
    if (unaligned) {
        /* Re-derive offsets from the raw allocations: allocate padded buffers. */
        dx.reset(); dvb.reset(); dvf.reset();
        float* xp; float* op;
        DevRaw px, po, pv;
        CHECK(px.alloc((static_cast<size_t>(n) + 4u) * sizeof(float)), tag);
        CHECK(po.alloc((static_cast<size_t>(n) + 4u) * sizeof(float)), tag);
        if (bf16) CHECK(pv.alloc((static_cast<size_t>(n) + 8u) * sizeof(uint16_t)), tag);
        else      CHECK(pv.alloc((static_cast<size_t>(n) + 8u) * sizeof(float)), tag);
        xp = reinterpret_cast<float*>(reinterpret_cast<char*>(px.d) + 4);
        op = reinterpret_cast<float*>(reinterpret_cast<char*>(po.d) + 4);
        void* vpw = reinterpret_cast<char*>(pv.d) + 4; /* data lands at the OFFSET pointer */
        vp = static_cast<const void*>(vpw);
        CU(cudaMemcpy(xp, x.data(), static_cast<size_t>(n) * sizeof(float), cudaMemcpyHostToDevice));
        if (bf16) CU(cudaMemcpy(vpw, vb.data(), static_cast<size_t>(n) * sizeof(uint16_t), cudaMemcpyHostToDevice));
        else      CU(cudaMemcpy(vpw, vf.data(), static_cast<size_t>(n) * sizeof(float), cudaMemcpyHostToDevice));

        std::vector<float> ol(static_cast<size_t>(n)), os(static_cast<size_t>(n));
        set_legacy(true);
        CHECK(fdit_vel_to_x0_f32(xp, vp, bf16 ? 1 : 0, sigma, op, n, nullptr) == 0, tag);
        CHECK(cudaMemcpy(ol.data(), op, static_cast<size_t>(n) * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, tag);
        set_legacy(false);
        std::vector<uint32_t> poison(static_cast<size_t>(n), kPoison32);
        CU(cudaMemcpy(op, poison.data(), static_cast<size_t>(n) * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CHECK(fdit_vel_to_x0_f32(xp, vp, bf16 ? 1 : 0, sigma, op, n, nullptr) == 0, tag);
        CHECK(cudaMemcpy(os.data(), op, static_cast<size_t>(n) * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, tag);
        bool bitexact = true;
        for (size_t i = 0; i < ol.size(); ++i) if (fbits(os[i]) != fbits(ol[i])) { bitexact = false; break; }
        CHECK(bitexact, "%s unaligned 0-ULP", tag);
        return;
    }

    std::vector<float> ol(static_cast<size_t>(n)), os(static_cast<size_t>(n));

    /* Legacy run -- in-place out == z_t. */
    set_legacy(true);
    CHECK(fdit_vel_to_x0_f32(dx.d, vp, bf16 ? 1 : 0, sigma, dx.d, n, nullptr) == 0, tag);
    CHECK(dx.download(ol), tag);

    /* SoL run -- restore in-place input; dst aliases z_t so poison-then-restore
     * is the only way to exercise the poisoned-dst state. */
    set_legacy(false);
    std::vector<uint32_t> poison(static_cast<size_t>(n), kPoison32);
    CU(cudaMemcpy(dx.d, poison.data(), static_cast<size_t>(n) * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CHECK(dx.upload(x), tag); /* poison then restore: exercises poisoned dst state */
    CHECK(fdit_vel_to_x0_f32(dx.d, vp, bf16 ? 1 : 0, sigma, dx.d, n, nullptr) == 0, tag);
    CHECK(dx.download(os), tag);

    bool bitexact = true;
    for (size_t i = 0; i < ol.size(); ++i) if (fbits(os[i]) != fbits(ol[i])) { bitexact = false; break; }
    CHECK(bitexact, "%s aligned in-place 0-ULP", tag);
}

static void test_vel_to_x0_parity() {
    vel_case(1, false, false, 0.7f, "vel fp32 n=1");
    vel_case(3, false, true, 0.7f, "vel fp32 n=3 unaligned");
    vel_case(5, false, false, 0.0f, "vel fp32 n=5 sigma=0");
    vel_case(63, true, false, 0.7f, "vel bf16 n=63");
    vel_case(4097, false, true, 0.3f, "vel fp32 n=4097 unaligned");
    vel_case(4099, true, true, 0.3f, "vel bf16 n=4099 unaligned");
    vel_case(2 * 1024 * 1024, false, false, 0.7f, "vel fp32 n=2M");
    vel_case(2 * 1024 * 1024, true, false, 0.7f, "vel bf16 n=2M");
}

/* ======================================================================== */
/* 2. CUDA Graph capture + 5x poisoned replays (0-ULP vs eager).             */
/* ======================================================================== */

static void graph_fcedit() {
    const int C = 8, H = 32, W = 32;
    const int64_t m = C * H * W;
    const int64_t hw = H * W;
    std::vector<float> z(m), xs(m), vs(m), vt(m), vsc(m);
    for (int64_t i = 0; i < m; ++i) { z[i] = frand(); xs[i] = frand(); vs[i] = frand(); vt[i] = frand(); vsc[i] = frand(); }

    DevF32 dz, dxs, dvs, dvt, dvsc, dgate;
    DevRaw ws;
    const size_t ws_bytes = static_cast<size_t>(m) * 2u * sizeof(float);
    CHECK(dz.upload(z) && dxs.upload(xs) && dvs.upload(vs) && dvt.upload(vt) && dvsc.upload(vsc), "graph fcedit upload");
    CHECK(dgate.upload(std::vector<float>(static_cast<size_t>(hw), 0.0f)), "graph fcedit gate alloc");
    CHECK(ws.alloc(ws_bytes), "graph fcedit ws");

    FditFcEditConfig cfg{};
    cfg.alpha = 0.25f; cfg.beta = 2.0f; cfg.n0 = 0.05f; cfg.tau = 2.0f; cfg.nu = 1.0f;
    cfg.eps = 1e-6f; cfg.enable_sgd = 1; cfg.reserved = 0;

    /* Eager SoL reference. */
    set_legacy(false);
    poison_dev_f32(dgate.d, static_cast<size_t>(hw));
    CHECK(fdit_fcedit_step_f32(&cfg, dz.d, dxs.d, dvs.d, dvt.d, dvsc.d, dgate.d,
                               C, H, W, 0.5f, 1.0f, 1.0f, ws.d, ws_bytes, nullptr) == 0, "graph fcedit eager rc");
    std::vector<float> zref(m), gref(hw);
    CHECK(dz.download(zref) && dgate.download(gref), "graph fcedit eager download");

    /* Capture (workspace supplied -> zero alloc / zero sync -> capture-safe). */
    cudaStream_t stream;
    CU(cudaStreamCreate(&stream));
    CHECK(dz.upload(z), "graph fcedit pre-capture restore");
    poison_dev_f32(dgate.d, static_cast<size_t>(hw)); /* poison BEFORE capture */
    cudaGraph_t graph = nullptr;
    CU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    const int rc = fdit_fcedit_step_f32(&cfg, dz.d, dxs.d, dvs.d, dvt.d, dvsc.d, dgate.d,
                                        C, H, W, 0.5f, 1.0f, 1.0f, ws.d, ws_bytes, stream);
    CU(cudaStreamEndCapture(stream, &graph));
    CHECK(rc == 0 && graph != nullptr, "graph fcedit capture rc");
    cudaGraphExec_t exec = nullptr;
    CU(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    /* 5 poisoned replays: restore inputs + poison gate before EVERY replay. */
    for (int rep = 0; rep < 5; ++rep) {
        CHECK(dz.upload(z), "graph fcedit replay input restore");
        poison_dev_f32(dgate.d, static_cast<size_t>(hw));
        CU(cudaGraphLaunch(exec, stream));
        CU(cudaStreamSynchronize(stream));
        std::vector<float> zr(m), gr(hw);
        CHECK(dz.download(zr) && dgate.download(gr), "graph fcedit replay download");
        bool bitexact = true;
        for (int64_t i = 0; i < m; ++i) if (fbits(zr[i]) != fbits(zref[i])) { bitexact = false; break; }
        for (int64_t i = 0; i < hw; ++i) {
            if (fbits(gr[i]) != fbits(gref[i])) { bitexact = false; break; }
            if (fbits(gr[i]) == kPoison32) { bitexact = false; break; } /* no stale poison */
        }
        CHECK(bitexact, "graph fcedit replay %d 0-ULP", rep);
    }
    CU(cudaGraphExecDestroy(exec));
    CU(cudaGraphDestroy(graph));
    CU(cudaStreamDestroy(stream));
}

static void graph_cfg_zero() {
    const int64_t n = 4097; /* tail length exercises the scalar path in graphs too */
    std::vector<float> vc(n), vu(n);
    for (int64_t i = 0; i < n; ++i) { vc[i] = frand(); vu[i] = frand(); }

    DevF32 dvc, dvu, dout;
    DevRaw scratch;
    CHECK(dvc.upload(vc) && dvu.upload(vu), "graph cfgz upload");
    CHECK(scratch.alloc(FDIT_GUIDANCE_SCRATCH_BYTES), "graph cfgz scratch");

    set_legacy(false);
    /* Eager reference (out-of-place so the poison on v_out is meaningful). */
    CHECK(dout.upload(std::vector<float>(static_cast<size_t>(n), 0.0f)), "graph cfgz dout alloc");
    poison_dev_f32(dout.d, static_cast<size_t>(n));
    CHECK(fdit_guidance_cfg_zero_star_f32(dvc.d, dvu.d, dout.d, n, 2.5f, 0, 1e-6f,
                                          scratch.d, scratch.bytes, nullptr, nullptr) == 0, "graph cfgz eager rc");
    std::vector<float> oref(n);
    CHECK(dout.download(oref), "graph cfgz eager download");

    cudaStream_t stream;
    CU(cudaStreamCreate(&stream));
    poison_dev_f32(dout.d, static_cast<size_t>(n)); /* poison BEFORE capture */
    cudaGraph_t graph = nullptr;
    CU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    const int rc = fdit_guidance_cfg_zero_star_f32(dvc.d, dvu.d, dout.d, n, 2.5f, 0, 1e-6f,
                                                   scratch.d, scratch.bytes, nullptr, stream);
    CU(cudaStreamEndCapture(stream, &graph));
    CHECK(rc == 0 && graph != nullptr, "graph cfgz capture rc");
    cudaGraphExec_t exec = nullptr;
    CU(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    for (int rep = 0; rep < 5; ++rep) {
        poison_dev_f32(dout.d, static_cast<size_t>(n)); /* poison BEFORE every replay */
        CU(cudaGraphLaunch(exec, stream));
        CU(cudaStreamSynchronize(stream));
        std::vector<float> o(n);
        CHECK(dout.download(o), "graph cfgz replay download");
        bool bitexact = true;
        for (int64_t i = 0; i < n; ++i) {
            if (fbits(o[i]) != fbits(oref[i])) { bitexact = false; break; }
            if (fbits(o[i]) == kPoison32) { bitexact = false; break; } /* no stale poison */
        }
        CHECK(bitexact, "graph cfgz replay %d 0-ULP", rep);
    }
    CU(cudaGraphExecDestroy(exec));
    CU(cudaGraphDestroy(graph));
    CU(cudaStreamDestroy(stream));
}

static void graph_apg() {
    const int64_t n = 4099;
    std::vector<float> vc(n), vu(n), mom(n);
    for (int64_t i = 0; i < n; ++i) { vc[i] = frand(); vu[i] = frand(); mom[i] = frand() * 0.5f; }

    DevF32 dvc, dvu, dmom, dout;
    DevRaw scratch;
    CHECK(dvc.upload(vc) && dvu.upload(vu) && dmom.upload(mom), "graph apg upload");
    CHECK(scratch.alloc(FDIT_GUIDANCE_SCRATCH_BYTES), "graph apg scratch");

    set_legacy(false);
    CHECK(dout.upload(std::vector<float>(static_cast<size_t>(n), 0.0f)), "graph apg dout alloc");
    CHECK(fdit_guidance_apg_f32(dvc.d, dvu.d, dmom.d, dout.d, n, 3.0f, 0.7f, 1e4f, 2.0f,
                                scratch.d, scratch.bytes, nullptr) == 0, "graph apg eager rc");
    std::vector<float> oref(n), mref(n);
    CHECK(dout.download(oref) && dmom.download(mref), "graph apg eager download");

    cudaStream_t stream;
    CU(cudaStreamCreate(&stream));
    poison_dev_f32(dout.d, static_cast<size_t>(n)); /* poison BEFORE capture */
    cudaGraph_t graph = nullptr;
    CU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    const int rc = fdit_guidance_apg_f32(dvc.d, dvu.d, dmom.d, dout.d, n, 3.0f, 0.7f, 1e4f, 2.0f,
                                         scratch.d, scratch.bytes, stream);
    CU(cudaStreamEndCapture(stream, &graph));
    CHECK(rc == 0 && graph != nullptr, "graph apg capture rc");
    cudaGraphExec_t exec = nullptr;
    CU(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    for (int rep = 0; rep < 5; ++rep) {
        CHECK(dmom.upload(mom), "graph apg replay mom restore"); /* mom is updated in-place */
        poison_dev_f32(dout.d, static_cast<size_t>(n));          /* poison BEFORE every replay */
        CU(cudaGraphLaunch(exec, stream));
        CU(cudaStreamSynchronize(stream));
        std::vector<float> o(n), mm(n);
        CHECK(dout.download(o) && dmom.download(mm), "graph apg replay download");
        bool bitexact = true;
        for (int64_t i = 0; i < n; ++i) {
            if (fbits(o[i]) != fbits(oref[i])) { bitexact = false; break; }
            if (fbits(o[i]) == kPoison32) { bitexact = false; break; }
            if (fbits(mm[i]) != fbits(mref[i])) { bitexact = false; break; }
        }
        CHECK(bitexact, "graph apg replay %d 0-ULP", rep);
    }
    CU(cudaGraphExecDestroy(exec));
    CU(cudaGraphDestroy(graph));
    CU(cudaStreamDestroy(stream));
}

static void graph_vel_to_x0() {
    const int64_t n = 4097; /* tail length */
    std::vector<float> x(n), vf(n);
    for (int64_t i = 0; i < n; ++i) { x[i] = frand() * 2.0f; vf[i] = frand() * 2.0f; }

    DevF32 dx, dvf;
    CHECK(dx.upload(x) && dvf.upload(vf), "graph vel upload");

    set_legacy(false);
    /* Eager reference -- in-place out == z_t. */
    CHECK(fdit_vel_to_x0_f32(dx.d, dvf.d, 0, 0.7f, dx.d, n, nullptr) == 0, "graph vel eager rc");
    std::vector<float> xref(n);
    CHECK(dx.download(xref), "graph vel eager download");

    cudaStream_t stream;
    CU(cudaStreamCreate(&stream));
    /* Poison the in-place dst buffer BEFORE capture, then restore the input. */
    std::vector<uint32_t> poison(static_cast<size_t>(n), kPoison32);
    CU(cudaMemcpy(dx.d, poison.data(), static_cast<size_t>(n) * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CHECK(dx.upload(x), "graph vel pre-capture restore");
    cudaGraph_t graph = nullptr;
    CU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    const int rc = fdit_vel_to_x0_f32(dx.d, dvf.d, 0, 0.7f, dx.d, n, stream);
    CU(cudaStreamEndCapture(stream, &graph));
    CHECK(rc == 0 && graph != nullptr, "graph vel capture rc");
    cudaGraphExec_t exec = nullptr;
    CU(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    for (int rep = 0; rep < 5; ++rep) {
        /* Restore the in-place input before EVERY replay (dst aliases z_t). */
        CU(cudaMemcpy(dx.d, poison.data(), static_cast<size_t>(n) * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CHECK(dx.upload(x), "graph vel replay restore");
        CU(cudaGraphLaunch(exec, stream));
        CU(cudaStreamSynchronize(stream));
        std::vector<float> o(n);
        CHECK(dx.download(o), "graph vel replay download");
        bool bitexact = true;
        for (int64_t i = 0; i < n; ++i) if (fbits(o[i]) != fbits(xref[i])) { bitexact = false; break; }
        CHECK(bitexact, "graph vel replay %d 0-ULP", rep);
    }
    CU(cudaGraphExecDestroy(exec));
    CU(cudaGraphDestroy(graph));
    CU(cudaStreamDestroy(stream));
}

/* ======================================================================== */
/* 3. Warm 3-cycle cudaMemGetInfo VRAM leak audit (delta == 0 exactly).      */
/* ======================================================================== */

static void run_all_ops_once() {
    /* FCEdit with internal workspace alloc/free path. */
    {
        const int C = 4, H = 32, W = 32;
        const int64_t m = C * H * W;
        DevF32 dz, dxs, dvs, dvt, dvsc, dgate;
        std::vector<float> z(m), xs(m), vs(m), vt(m), vsc(m);
        for (int64_t i = 0; i < m; ++i) { z[i] = frand(); xs[i] = frand(); vs[i] = frand(); vt[i] = frand(); vsc[i] = frand(); }
        dz.upload(z); dxs.upload(xs); dvs.upload(vs); dvt.upload(vt); dvsc.upload(vsc);
        dgate.upload(std::vector<float>(static_cast<size_t>(H * W), 0.0f));
        FditFcEditConfig cfg{};
        cfg.alpha = 0.25f; cfg.beta = 2.0f; cfg.n0 = 0.05f; cfg.tau = 2.0f; cfg.nu = 1.0f;
        cfg.eps = 1e-6f; cfg.enable_sgd = 1; cfg.reserved = 0;
        set_legacy(false);
        const size_t wsb = static_cast<size_t>(m) * 2u * sizeof(float);
        fdit_fcedit_step_f32(&cfg, dz.d, dxs.d, dvs.d, dvt.d, dvsc.d, dgate.d, C, H, W,
                             0.5f, 1.0f, 1.0f, nullptr, wsb, nullptr);
    }
    /* CFG-Zero* with internal scratch alloc/free path. */
    {
        const int64_t n = 1 << 16;
        DevF32 dvc, dvu;
        std::vector<float> vc(n), vu(n);
        for (int64_t i = 0; i < n; ++i) { vc[i] = frand(); vu[i] = frand(); }
        dvc.upload(vc); dvu.upload(vu);
        set_legacy(false);
        fdit_guidance_cfg_zero_star_f32(dvc.d, dvu.d, dvc.d, n, 2.5f, 0, 1e-6f,
                                        nullptr, FDIT_GUIDANCE_SCRATCH_BYTES, nullptr, nullptr);
    }
    /* APG with internal scratch alloc/free path. */
    {
        const int64_t n = 1 << 16;
        DevF32 dvc, dvu, dmom;
        std::vector<float> vc(n), vu(n), mom(n);
        for (int64_t i = 0; i < n; ++i) { vc[i] = frand(); vu[i] = frand(); mom[i] = frand(); }
        dvc.upload(vc); dvu.upload(vu); dmom.upload(mom);
        set_legacy(false);
        fdit_guidance_apg_f32(dvc.d, dvu.d, dmom.d, dvc.d, n, 3.0f, 0.7f, 1e4f, 2.0f,
                              nullptr, FDIT_GUIDANCE_SCRATCH_BYTES, nullptr);
    }
    /* vel_to_x0 (never allocates). */
    {
        const int64_t n = 1 << 16;
        DevF32 dx, dvf;
        std::vector<float> x(n), vf(n);
        for (int64_t i = 0; i < n; ++i) { x[i] = frand(); vf[i] = frand(); }
        dx.upload(x); dvf.upload(vf);
        set_legacy(false);
        fdit_vel_to_x0_f32(dx.d, dvf.d, 0, 0.7f, dx.d, n, nullptr);
    }
}

static void test_vram_leak() {
    run_all_ops_once(); /* warmup cycle BEFORE the audit (hygiene rule 4) */
    const size_t used0 = query_used_vram();
    for (int cycle = 0; cycle < 3; ++cycle) run_all_ops_once();
    const size_t used1 = query_used_vram();
    CHECK(used1 == used0, "3-cycle cudaMemGetInfo delta == 0 (leak %zu B)", used1 > used0 ? used1 - used0 : 0u);
}

/* ======================================================================== */
/* 4. Interleaved ABBA benchmark (A-B-B-A x2, 2 timed reps/slot = 8/mode).   */
/* ======================================================================== */

template <typename Fn>
static double timed_sample(Fn fn, int inner) {
    fn(); /* warm */
    CU(cudaStreamSynchronize(nullptr));
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < inner; ++i) fn();
    CU(cudaStreamSynchronize(nullptr));
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(inner);
}

static void bench_config(const char* name, int inner, std::function<void(bool)> run_mode) {
    double sl[8], ss[8];
    int il = 0, is = 0;
    for (int round = 0; round < 2; ++round) {          /* A-B-B-A x2 rounds   */
        for (int slot = 0; slot < 4; ++slot) {
            const bool legacy_on = (slot == 0 || slot == 3);
            auto fn = [&, legacy_on]() { run_mode(legacy_on); }; /* BY VALUE! */
            for (int rep = 0; rep < 2; ++rep) {        /* 2 timed reps / slot */
                const double ms = timed_sample(fn, inner);
                if (legacy_on) sl[il++] = ms; else ss[is++] = ms;
            }
        }
    }
    double ml = 0.0, msol = 0.0;
    for (int i = 0; i < il; ++i) ml += sl[i];
    for (int i = 0; i < is; ++i) msol += ss[i];
    ml /= static_cast<double>(il); msol /= static_cast<double>(is);
    std::printf("BENCH %-28s legacy %9.4f ms | SoL %9.4f ms | speedup %6.3fx\n",
                name, ml, msol, msol > 0.0 ? ml / msol : 0.0);
    CHECK(il == 8 && is == 8, "%s ABBA sample count", name);
}

static void test_bench_abba() {
    /* ---- FCEdit configs ---- */
    const int fc_shapes[][3] = { {16, 64, 64}, {32, 128, 128}, {16, 256, 256} };
    const int fc_inner[3] = { 50, 20, 20 };
    for (int si = 0; si < 3; ++si) {
        const int C = fc_shapes[si][0], H = fc_shapes[si][1], W = fc_shapes[si][2];
        const int64_t m = static_cast<int64_t>(C) * H * W;
        DevF32 dz, dxs, dvs, dvt, dvsc, dgate;
        DevRaw ws;
        std::vector<float> z(m), xs(m), vs(m), vt(m), vsc(m);
        for (int64_t i = 0; i < m; ++i) { z[i] = frand(); xs[i] = frand(); vs[i] = frand(); vt[i] = frand(); vsc[i] = frand(); }
        dz.upload(z); dxs.upload(xs); dvs.upload(vs); dvt.upload(vt); dvsc.upload(vsc);
        dgate.upload(std::vector<float>(static_cast<size_t>(H * W), 0.0f));
        const size_t wsb = static_cast<size_t>(m) * 2u * sizeof(float);
        ws.alloc(wsb);
        FditFcEditConfig cfg{};
        cfg.alpha = 0.25f; cfg.beta = 2.0f; cfg.n0 = 0.05f; cfg.tau = 2.0f; cfg.nu = 1.0f;
        cfg.eps = 1e-6f; cfg.enable_sgd = 1; cfg.reserved = 0;
        char name[64];
        std::snprintf(name, sizeof(name), "fcedit %dx%dx%d", C, H, W);
        bench_config(name, fc_inner[si], [&](bool legacy_on) {
            set_legacy(legacy_on);
            fdit_fcedit_step_f32(&cfg, dz.d, dxs.d, dvs.d, dvt.d, dvsc.d, dgate.d,
                                 C, H, W, 0.5f, 1.0f, 1.0f, ws.d, wsb, nullptr);
        });
    }

    /* ---- Guidance / vel_to_x0 @ 16M ---- */
    const int64_t n = 16 * 1024 * 1024;
    DevF32 dvc, dvu, dmom;
    DevRaw scratch;
    std::vector<float> vc(n), vu(n), mom(n);
    for (int64_t i = 0; i < n; ++i) { vc[i] = frand(); vu[i] = frand(); mom[i] = frand() * 0.5f; }
    dvc.upload(vc); dvu.upload(vu); dmom.upload(mom);
    scratch.alloc(FDIT_GUIDANCE_SCRATCH_BYTES);

    bench_config("cfg_zero* 16M", 10, [&](bool legacy_on) {
        set_legacy(legacy_on);
        fdit_guidance_cfg_zero_star_f32(dvc.d, dvu.d, dvc.d, n, 2.5f, 0, 1e-6f,
                                        scratch.d, scratch.bytes, nullptr, nullptr);
    });
    bench_config("apg (mom) 16M", 10, [&](bool legacy_on) {
        set_legacy(legacy_on);
        fdit_guidance_apg_f32(dvc.d, dvu.d, dmom.d, dvc.d, n, 3.0f, 0.7f, 1e4f, 2.0f,
                              scratch.d, scratch.bytes, nullptr);
    });
    bench_config("apg (no-mom) 16M", 10, [&](bool legacy_on) {
        set_legacy(legacy_on);
        fdit_guidance_apg_f32(dvc.d, dvu.d, nullptr, dvc.d, n, 3.0f, 0.7f, 1e4f, 2.0f,
                              scratch.d, scratch.bytes, nullptr);
    });

    DevF32 dvf;
    std::vector<float> vf(n);
    for (int64_t i = 0; i < n; ++i) vf[i] = frand() * 2.0f;
    dvf.upload(vf);
    bench_config("vel_to_x0 FP32 16M", 20, [&](bool legacy_on) {
        set_legacy(legacy_on);
        fdit_vel_to_x0_f32(dvc.d, dvf.d, 0, 0.7f, dvc.d, n, nullptr);
    });

    DevU16 dvb;
    std::vector<uint16_t> vb(n);
    for (int64_t i = 0; i < n; ++i) vb[i] = f32_to_bf16_bits(frand() * 2.0f);
    dvb.upload(vb);
    bench_config("vel_to_x0 BF16 16M", 20, [&](bool legacy_on) {
        set_legacy(legacy_on);
        fdit_vel_to_x0_f32(dvc.d, static_cast<const void*>(dvb.d), 1, 0.7f, dvc.d, n, nullptr);
    });
}

/* ======================================================================== */

int main() {
    set_legacy(false); /* deterministic starting state */

    test_fcedit_parity();
    test_cfg_zero_parity();
    test_apg_parity();
    test_vel_to_x0_parity();

    graph_fcedit();
    graph_cfg_zero();
    graph_apg();
    graph_vel_to_x0();

    test_vram_leak();

    test_bench_abba();

    std::printf("SUMMARY: %d checks, %d failures -> %s\n",
                g_checks, g_fails, g_fails == 0 ? "PASS" : "FAIL");
    return g_fails == 0 ? 0 : 1;
}