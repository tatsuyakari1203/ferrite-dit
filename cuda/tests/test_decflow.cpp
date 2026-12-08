/*
 * Wave FD-W14a — DecFlowEdit (arXiv:2609.34237) unit tests: pure-CUDA
 * guidance-decoupled self-localized flow editing primitives. Covers:
 *   - C ABI defaults + NULL/dim/scalar/cfg guards (-1/-2 fail-closed);
 *   - exact CPU FP64 reference parity (< 1e-4 max_abs) for
 *     accum_prior -> build_mask (blur_radius=0 and blur_radius=2) -> apply_update
 *     across [16,64,64] and odd [4,63,65], with localized edit region M > 0.90
 *     and background M < 0.10; lambda_bg=0 gives bounded/zero background drift;
 *   - zero-delta degenerate path (q_hi==q_lo -> uniform finite 0.0 mask, no NaN),
 *     const-const alias rc=0 with bit-identical outputs, mutable overlap &
 *     misalignment & reserved!=0 & invalid quantile/sharpness/lambda_bg -> -2;
 *   - 0 B VRAM leak across 5 cycles after warmup; live [16,64,64] benchmark
 *     printing wall_ms (update step asserted < 0.5 ms).
 *
 * CUDA test hygiene: every device call goes through cudaMalloc + cudaMemcpy
 * (never host .data() into kernels), every memcpy byte count is multiplied by
 * sizeof(T), output buffers are NaN-poisoned before each run (poison verified
 * via std::isnan + uint32_t bit compare), and a warmup precedes the repeated
 * cudaMemGetInfo delta==0 leak assertions.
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
#include <limits>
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

/* ---- CPU FP64 reference pipeline (mirrors the documented semantics) ---- */

static void ref_accum(const std::vector<float>& vt, const std::vector<float>& vs,
                      std::vector<float>& acc, float weight, int32_t step_idx) {
    for (size_t i = 0; i < acc.size(); ++i) {
        const float d = weight * (vt[i] - vs[i]);           /* IEEE single ops, same order as GPU */
        acc[i] = (step_idx == 0) ? d : (acc[i] + d);
    }
}

static void ref_energy(const std::vector<float>& acc, int32_t C, int32_t H, int32_t W,
                       std::vector<double>& E) {
    const size_t hw = static_cast<size_t>(H) * static_cast<size_t>(W);
    E.assign(hw, 0.0);
    for (size_t p = 0; p < hw; ++p) {
        double s = 0.0;
        for (int32_t c = 0; c < C; ++c) {
            const double t = static_cast<double>(acc[static_cast<size_t>(c) * hw + p]);
            s += t * t;                                     /* FP64 sum of squares */
        }
        E[p] = std::sqrt(s);                                /* FP64 L2 norm (matches GPU kernel) */
    }
}

static void ref_smooth(const std::vector<double>& E, std::vector<double>& A,
                       int32_t H, int32_t W, int32_t r) {
    const size_t hw = static_cast<size_t>(H) * static_cast<size_t>(W);
    A.assign(hw, 0.0);
    if (r <= 0) { for (size_t i = 0; i < hw; ++i) A[i] = E[i]; return; }
    std::vector<double> tmp(hw);
    const double inv_win = 1.0 / static_cast<double>(2 * r + 1);
    for (int32_t y = 0; y < H; ++y) {                       /* horizontal pass along W */
        const size_t row = static_cast<size_t>(y) * static_cast<size_t>(W);
        for (int32_t x = 0; x < W; ++x) {
            double s = 0.0;
            for (int32_t k = -r; k <= r; ++k) {
                int32_t xx = x + k; if (xx < 0) xx = 0; else if (xx >= W) xx = W - 1;
                s += E[row + static_cast<size_t>(xx)];
            }
            tmp[row + static_cast<size_t>(x)] = s * inv_win;
        }
    }
    for (int32_t y = 0; y < H; ++y) {                       /* vertical pass along H */
        const size_t row = static_cast<size_t>(y) * static_cast<size_t>(W);
        for (int32_t x = 0; x < W; ++x) {
            double s = 0.0;
            for (int32_t k = -r; k <= r; ++k) {
                int32_t yy = y + k; if (yy < 0) yy = 0; else if (yy >= H) yy = H - 1;
                s += tmp[static_cast<size_t>(yy) * static_cast<size_t>(W) + static_cast<size_t>(x)];
            }
            A[row + static_cast<size_t>(x)] = s * inv_win;
        }
    }
}

static double ref_quantile_sorted(const std::vector<double>& s, double q) {
    const size_t n = s.size();
    if (n == 0) return 0.0;
    if (n == 1) return s[0];
    const double pos = q * static_cast<double>(n - 1);
    const size_t i0_f = static_cast<size_t>(std::floor(pos));
    const size_t i0 = std::min(i0_f, n - 1);
    const double frac = pos - static_cast<double>(i0_f);
    if (frac > 0.0 && i0 + 1 < n) return s[i0] + frac * (s[i0 + 1] - s[i0]);
    return s[i0];
}

static void ref_mask(const std::vector<double>& A, std::vector<double>& M, const FditDecFlowConfig& cfg) {
    const size_t hw = A.size();
    M.assign(hw, 0.0);
    if (hw == 0) return;
    std::vector<double> sA(A);
    std::sort(sA.begin(), sA.end());
    const double qlo = ref_quantile_sorted(sA, static_cast<double>(cfg.q_lo));
    const double qhi = ref_quantile_sorted(sA, static_cast<double>(cfg.q_hi));
    if ((qhi - qlo) <= static_cast<double>(cfg.eps)) return;   /* uniform 0.0 mask */
    const double denom = std::max(qhi - qlo, static_cast<double>(cfg.eps));
    for (size_t p = 0; p < hw; ++p) {
        double et = (A[p] - qlo) / denom;
        et = std::min(1.0, std::max(0.0, et));
        M[p] = 1.0 / (1.0 + std::exp((static_cast<double>(cfg.tau) - et) / static_cast<double>(cfg.sharpness)));
    }
}

static void ref_apply(std::vector<float>& z, const std::vector<float>& vt, const std::vector<float>& vs,
                      const std::vector<double>& M, float dt_step, const FditDecFlowConfig& cfg) {
    const size_t hw = M.size();
    for (size_t i = 0; i < z.size(); ++i) {
        const size_t p = i % hw;                             /* CHW layout: index = c*hw + p */
        const double wgt = static_cast<double>(cfg.lambda_bg) +
                           (1.0 - static_cast<double>(cfg.lambda_bg)) * M[p];
        z[i] += static_cast<float>(static_cast<double>(dt_step) * wgt *
                                   (static_cast<double>(vt[i]) - static_cast<double>(vs[i])));
    }
}

/* ---- localized-edit synthetic case ---- */

struct RegionRect { int32_t y0, y1, x0, x1; };

static RegionRect region_rect(int32_t H, int32_t W) {
    RegionRect r;
    r.y0 = H / 4; r.y1 = (3 * H) / 4; r.x0 = W / 4; r.x1 = (3 * W) / 4;
    return r;
}

struct DecFlowCase {
    int32_t C = 0, H = 0, W = 0;
    size_t n = 0, hw = 0;
    std::vector<float> v_src, v_tar, z0;
};

static DecFlowCase make_case(int32_t C, int32_t H, int32_t W) {
    DecFlowCase k;
    k.C = C; k.H = H; k.W = W;
    k.hw = static_cast<size_t>(H) * static_cast<size_t>(W);
    k.n = static_cast<size_t>(C) * k.hw;
    k.v_src.resize(k.n); k.v_tar.resize(k.n); k.z0.resize(k.n);
    const RegionRect rr = region_rect(H, W);
    g_lcg = 0x9e3779b9u ^ (static_cast<uint32_t>(C) * 131u + static_cast<uint32_t>(H) * 7u + static_cast<uint32_t>(W));
    for (int32_t y = 0; y < H; ++y) {
        for (int32_t x = 0; x < W; ++x) {
            const size_t p = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x);
            const bool reg = (y >= rr.y0 && y < rr.y1 && x >= rr.x0 && x < rr.x1);
            for (int32_t c = 0; c < C; ++c) {
                const size_t i = static_cast<size_t>(c) * k.hw + p;
                /* Edit region: near-constant high delta (tight energy spread so the
                 * sigmoid threshold checks hold wherever q_hi lands in the cluster).
                 * Background: tiny delta -> deep in the low-energy tail. */
                const float dv = reg ? (2.0f * (1.0f + 0.02f * frand())) : (0.02f * frand());
                k.v_src[i] = 0.25f * frand();
                k.v_tar[i] = k.v_src[i] + dv;
            }
        }
    }
    /* Keep z away from +/-0 so bit-exact preservation checks are meaningful. */
    for (size_t i = 0; i < k.n; ++i) k.z0[i] = frand() + 2.0f + 0.5f * static_cast<float>(i % 7);
    return k;
}

/* Pixels whose whole blur window lies strictly inside / outside the edit region. */
static void core_sets(int32_t H, int32_t W, int32_t r,
                      std::vector<uint8_t>& core_edit, std::vector<uint8_t>& core_bg) {
    const RegionRect rr = region_rect(H, W);
    const size_t hw = static_cast<size_t>(H) * static_cast<size_t>(W);
    core_edit.assign(hw, 0); core_bg.assign(hw, 0);
    for (int32_t y = 0; y < H; ++y) {
        for (int32_t x = 0; x < W; ++x) {
            const size_t p = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x);
            const bool win_in  = (y - r >= rr.y0 && y + r <= rr.y1 - 1 && x - r >= rr.x0 && x + r <= rr.x1 - 1);
            const bool win_out = !win_in && (y + r < rr.y0 || y - r > rr.y1 - 1 || x + r < rr.x0 || x - r > rr.x1 - 1);
            if (win_in) core_edit[p] = 1;
            else if (win_out) core_bg[p] = 1;
        }
    }
}

static double max_abs_diff(const std::vector<float>& got, const std::vector<double>& ref) {
    double m = 0.0;
    for (size_t i = 0; i < got.size() && i < ref.size(); ++i) {
        m = std::max(m, std::fabs(static_cast<double>(got[i]) - ref[i]));
    }
    return m;
}

static bool all_finite_no_poison(const std::vector<float>& v) {
    for (size_t i = 0; i < v.size(); ++i) {
        if (std::isnan(v[i]) || !std::isfinite(v[i])) return false;      /* hygiene rule 5 */
        if (float_bits(v[i]) == float_bits(nan_poison())) return false;  /* exact poison-bit check */
    }
    return true;
}

/* ------------------------------------------------------------------ */
/* 1. Defaults                                                         */
/* ------------------------------------------------------------------ */
static void test_defaults() {
    FditDecFlowConfig cfg{};
    std::memset(&cfg, 0xAB, sizeof(cfg));                    /* poison first */
    fdit_decflow_default_config(&cfg);
    CHECK(cfg.q_lo == 0.10f, "default q_lo=%f", cfg.q_lo);
    CHECK(cfg.q_hi == 0.90f, "default q_hi=%f", cfg.q_hi);
    CHECK(cfg.tau == 0.50f, "default tau=%f", cfg.tau);
    CHECK(cfg.sharpness == 0.10f, "default sharpness=%f", cfg.sharpness);
    CHECK(cfg.lambda_bg == 0.0f, "default lambda_bg=%f", cfg.lambda_bg);
    CHECK(cfg.blur_radius == 1, "default blur_radius=%d", cfg.blur_radius);
    CHECK(cfg.eps == 1e-6f, "default eps=%g", cfg.eps);
    CHECK(cfg.reserved == 0, "default reserved=%d", cfg.reserved);
    fdit_decflow_default_config(nullptr);                    /* must not crash */
    ++g_pass;
}

/* ------------------------------------------------------------------ */
/* 2. NULL / dim guards                                                */
/* ------------------------------------------------------------------ */
static void test_null_and_dim_guards() {
    FditDecFlowConfig cfg;
    fdit_decflow_default_config(&cfg);

    DevF32 a, b, c;
    std::vector<float> h(64, 0.25f);
    if (!(a.upload(h) && b.upload(h) && c.upload(h))) { CHECK(false, "guard buffers alloc"); return; }

    /* NULL args -> -1 */
    CHECK(fdit_decflow_accum_prior_f32(nullptr, b.d, a.d, 4, 2, 2, 0, 1.0f, nullptr) == -1, "accum NULL tar -> -1");
    CHECK(fdit_decflow_accum_prior_f32(a.d, nullptr, a.d, 4, 2, 2, 0, 1.0f, nullptr) == -1, "accum NULL src -> -1");
    CHECK(fdit_decflow_accum_prior_f32(a.d, b.d, nullptr, 4, 2, 2, 0, 1.0f, nullptr) == -1, "accum NULL accum -> -1");
    CHECK(fdit_decflow_build_mask_f32(nullptr, a.d, b.d, c.d, 4, 2, 2, nullptr) == -1, "mask NULL cfg -> -1");
    CHECK(fdit_decflow_build_mask_f32(&cfg, nullptr, b.d, c.d, 4, 2, 2, nullptr) == -1, "mask NULL accum -> -1");
    CHECK(fdit_decflow_build_mask_f32(&cfg, a.d, nullptr, c.d, 4, 2, 2, nullptr) == -1, "mask NULL energy -> -1");
    CHECK(fdit_decflow_build_mask_f32(&cfg, a.d, b.d, nullptr, 4, 2, 2, nullptr) == -1, "mask NULL mask -> -1");
    CHECK(fdit_decflow_apply_update_f32(nullptr, a.d, b.d, c.d, b.d, 4, 2, 2, 1.0f, nullptr) == -1, "apply NULL cfg -> -1");
    CHECK(fdit_decflow_apply_update_f32(&cfg, nullptr, b.d, c.d, b.d, 4, 2, 2, 1.0f, nullptr) == -1, "apply NULL z -> -1");
    CHECK(fdit_decflow_apply_update_f32(&cfg, a.d, nullptr, c.d, b.d, 4, 2, 2, 1.0f, nullptr) == -1, "apply NULL v_tar -> -1");
    CHECK(fdit_decflow_apply_update_f32(&cfg, a.d, b.d, nullptr, b.d, 4, 2, 2, 1.0f, nullptr) == -1, "apply NULL v_src -> -1");
    CHECK(fdit_decflow_apply_update_f32(&cfg, a.d, b.d, c.d, nullptr, 4, 2, 2, 1.0f, nullptr) == -1, "apply NULL mask -> -1");

    /* bad dims -> -2: exactly one bad dimension per probe (validation rejects
     * before any memory access). */
    CHECK(fdit_decflow_accum_prior_f32(a.d, b.d, c.d, 0, 4, 4, 0, 1.0f, nullptr) == -2, "accum C=0 -> -2");
    CHECK(fdit_decflow_accum_prior_f32(a.d, b.d, c.d, 4, 0, 4, 0, 1.0f, nullptr) == -2, "accum H=0 -> -2");
    CHECK(fdit_decflow_accum_prior_f32(a.d, b.d, c.d, 4, 4, -3, 0, 1.0f, nullptr) == -2, "accum W=-3 -> -2");
    CHECK(fdit_decflow_build_mask_f32(&cfg, a.d + (8u * sizeof(float)), b.d + (8u * sizeof(float)), c.d + (8u * sizeof(float)),
                                      4, -1, 4, nullptr) == -2, "mask H=-1 -> -2");
    CHECK(fdit_decflow_apply_update_f32(&cfg, a.d + (8u * sizeof(float)), b.d + (8u * sizeof(float)), c.d + (8u * sizeof(float)),
                                        b.d + (8u * sizeof(float)), 4, 4, 0, 1.0f, nullptr) == -2, "apply W=0 -> -2");

    /* build_mask exact host-quantile bound: H*W > 65536 rejected (-2) before any
     * memory access; small dummy buffers are sufficient because validation runs first. */
    CHECK(fdit_decflow_build_mask_f32(&cfg, a.d + (8u * sizeof(float)), b.d + (8u * sizeof(float)), c.d + (8u * sizeof(float)),
                                      1, 32768, 3, nullptr) == -2, "mask HW>65536 -> -2");
}

/* ------------------------------------------------------------------ */
/* 3. Invalid cfg fields + scalar guards                               */
/* ------------------------------------------------------------------ */
static void mutate_cfg(FditDecFlowConfig& cfg, int which) {
    const float nanf = std::numeric_limits<float>::quiet_NaN();
    const float inff = std::numeric_limits<float>::infinity();
    switch (which) {
        case 0: cfg.reserved = 7; break;
        case 1: cfg.q_lo = -0.5f; break;
        case 2: cfg.q_lo = 0.5f; break;
        case 3: cfg.q_hi = cfg.q_lo; break;
        case 4: cfg.q_hi = 1.5f; break;
        case 5: cfg.tau = -1.0f; break;
        case 6: cfg.tau = 2.0f; break;
        case 7: cfg.sharpness = 0.0f; break;
        case 8: cfg.sharpness = -0.1f; break;
        case 9: cfg.lambda_bg = -0.01f; break;
        case 10: cfg.lambda_bg = 1.5f; break;
        case 11: cfg.blur_radius = -1; break;
        case 12: cfg.blur_radius = 9; break;
        case 13: cfg.eps = 0.0f; break;
        case 14: cfg.eps = -1e-6f; break;
        case 15: cfg.q_lo = nanf; break;
        case 16: cfg.sharpness = inff; break;
        case 17: cfg.lambda_bg = nanf; break;
        default: break;
    }
}

static void test_cfg_matrix_and_scalars() {
    FditDecFlowConfig base;
    fdit_decflow_default_config(&base);

    DevF32 a, b, c, d;
    std::vector<float> h(64, 0.25f), hp(64, nan_poison());
    if (!(a.upload(h) && b.upload(h) && c.upload(h) && d.upload(hp))) { CHECK(false, "cfg-matrix buffers alloc"); return; }

    /* Every invalid-cfg mutation must fail closed with -2 on BOTH mask and apply
     * entry points (dims/pointers otherwise valid). */
    for (int w = 0; w < 18; ++w) {
        FditDecFlowConfig cfg = base;
        mutate_cfg(cfg, w);
        const int32_t rc_m = fdit_decflow_build_mask_f32(&cfg, a.d, b.d + (8u * sizeof(float)), c.d + (8u * sizeof(float)),
                                                         4, 2, 2, nullptr);
        const int32_t rc_a = fdit_decflow_apply_update_f32(&cfg, b.d + (8u * sizeof(float)), b.d + (8u * sizeof(float)),
                                                           c.d + (8u * sizeof(float)), c.d + (8u * sizeof(float)),
                                                           4, 2, 2, 1.0f, nullptr);
        CHECK(rc_m == -2, "cfg mutation %d -> build_mask -2 (got %d)", w, rc_m);
        CHECK(rc_a == -2, "cfg mutation %d -> apply_update -2 (got %d)", w, rc_a);
    }

    /* Scalar guards on accum_prior / apply_update. */
    const float nanf = std::numeric_limits<float>::quiet_NaN();
    const float inff = std::numeric_limits<float>::infinity();
    CHECK(fdit_decflow_accum_prior_f32(a.d, b.d, c.d, 4, 2, 2, 0, nanf, nullptr) == -2, "accum weight NaN -> -2");
    CHECK(fdit_decflow_accum_prior_f32(a.d, b.d, c.d, 4, 2, 2, 0, inff, nullptr) == -2, "accum weight inf -> -2");
    CHECK(fdit_decflow_accum_prior_f32(a.d, b.d, c.d, 4, 2, 2, -1, 1.0f, nullptr) == -2, "accum step_idx=-1 -> -2");
    CHECK(fdit_decflow_apply_update_f32(&base, b.d + (8u * sizeof(float)), b.d + (8u * sizeof(float)),
                                        c.d + (8u * sizeof(float)), c.d + (8u * sizeof(float)),
                                        4, 2, 2, nanf, nullptr) == -2, "apply dt NaN -> -2");
    CHECK(fdit_decflow_apply_update_f32(&base, b.d + (8u * sizeof(float)), b.d + (8u * sizeof(float)),
                                        c.d + (8u * sizeof(float)), c.d + (8u * sizeof(float)),
                                        4, 2, 2, inff, nullptr) == -2, "apply dt inf -> -2");
}

/* ------------------------------------------------------------------ */
/* 4. Alignment / mutable overlap / const-const alias                  */
/* ------------------------------------------------------------------ */
static float* misaligned_by_1(float* p) {
    return reinterpret_cast<float*>(reinterpret_cast<char*>(p) + 1);
}

static void test_alignment_overlap_alias() {
    FditDecFlowConfig cfg;
    fdit_decflow_default_config(&cfg);

    DevF32 a, b, c, dz;
    std::vector<float> h(64, 0.25f);
    if (!(a.upload(h) && b.upload(h) && c.upload(h) && dz.upload(h))) { CHECK(false, "align buffers alloc"); return; }

    /* 4B misalignment -> -2 */
    CHECK(fdit_decflow_accum_prior_f32(misaligned_by_1(a.d), b.d, c.d, 4, 2, 2, 0, 1.0f, nullptr) == -2, "accum tar misaligned -> -2");
    CHECK(fdit_decflow_accum_prior_f32(a.d, b.d, misaligned_by_1(c.d), 4, 2, 2, 0, 1.0f, nullptr) == -2, "accum out misaligned -> -2");
    CHECK(fdit_decflow_build_mask_f32(&cfg, a.d, misaligned_by_1(b.d), c.d, 4, 2, 2, nullptr) == -2, "mask energy misaligned -> -2");
    CHECK(fdit_decflow_build_mask_f32(&cfg, a.d, b.d, misaligned_by_1(c.d), 4, 2, 2, nullptr) == -2, "mask out misaligned -> -2");
    CHECK(fdit_decflow_apply_update_f32(&cfg, misaligned_by_1(dz.d), a.d, b.d, c.d, 4, 2, 2, 1.0f, nullptr) == -2, "apply z misaligned -> -2");
    CHECK(fdit_decflow_apply_update_f32(&cfg, dz.d, a.d, b.d, misaligned_by_1(c.d), 4, 2, 2, 1.0f, nullptr) == -2, "apply mask misaligned -> -2");

    /* Mutable overlap -> -2 (identical pointers count as overlap) */
    CHECK(fdit_decflow_accum_prior_f32(a.d, b.d, a.d, 4, 2, 2, 0, 1.0f, nullptr) == -2, "accum==tar -> -2");
    CHECK(fdit_decflow_accum_prior_f32(a.d, a.d, a.d, 4, 2, 2, 0, 1.0f, nullptr) == -2, "accum==src -> -2");
    CHECK(fdit_decflow_accum_prior_f32(c.d + 4, b.d, c.d, 4, 2, 2, 0, 1.0f, nullptr) == -2,
          "accum shifted-overlap -> -2");
    CHECK(fdit_decflow_build_mask_f32(&cfg, a.d, b.d, b.d, 4, 2, 2, nullptr) == -2, "mask energy==mask -> -2");
    CHECK(fdit_decflow_build_mask_f32(&cfg, b.d, b.d, c.d, 4, 2, 2, nullptr) == -2, "mask energy==accum-in -> -2");
    CHECK(fdit_decflow_build_mask_f32(&cfg, c.d, b.d, c.d, 4, 2, 2, nullptr) == -2, "mask out==accum-in -> -2");
    CHECK(fdit_decflow_apply_update_f32(&cfg, a.d, a.d, b.d, c.d, 4, 2, 2, 1.0f, nullptr) == -2,
          "apply z==v_tar -> -2");
    CHECK(fdit_decflow_apply_update_f32(&cfg, b.d, a.d, b.d, c.d, 4, 2, 2, 1.0f, nullptr) == -2,
          "apply z==v_src -> -2");
    CHECK(fdit_decflow_apply_update_f32(&cfg, c.d + 4, c.d, b.d, c.d, 4, 2, 2, 1.0f, nullptr) == -2,
          "apply shifted-overlap -> -2");

    /* const-const aliasing MUST be accepted (rc=0) with correct results. */
    std::vector<float> acc_h;
    CHECK(fdit_decflow_accum_prior_f32(a.d, a.d, c.d, 4, 2, 2, 0, 1.0f, nullptr) == 0,
          "accum tar==src alias rc=0");
    CHECK(c.download(acc_h) && acc_h.size() == 64u, "alias accum download");
    bool acc_zero = true;
    const size_t kActiveN = static_cast<size_t>(4u * 2u * 2u);   /* C*H*W working region only */
    for (size_t i = 0; i < std::min(acc_h.size(), kActiveN); ++i) {
        if (!(std::fabs(acc_h[i]) < 1e-7f)) acc_zero = false;
    }
    CHECK(acc_zero, "alias accum delta == 0 over active region");

    std::vector<float> z_before(64), z_after(64);
    CHECK(dz.download(z_before), "alias z download before");
    CHECK(fdit_decflow_apply_update_f32(&cfg, dz.d, a.d, a.d, c.d, 4, 2, 2, 1.0f, nullptr) == 0,
          "apply v_tar==v_src alias rc=0");
    CHECK(dz.download(z_after), "alias z download after");
    bool z_bits_eq = true;
    for (size_t i = 0; i < z_after.size(); ++i) {
        if (std::isnan(z_after[i])) { z_bits_eq = false; break; }
        if (float_bits(z_after[i]) != float_bits(z_before[i])) { z_bits_eq = false; break; }
    }
    CHECK(z_bits_eq, "alias apply leaves z bit-identical (dv=0)");
}

static double max_abs_diff_f(const std::vector<float>& x, const std::vector<float>& y) {
    double m = 0.0;
    const size_t n = std::min(x.size(), y.size());
    for (size_t i = 0; i < n; ++i) {
        m = std::max(m, std::fabs(static_cast<double>(x[i]) - static_cast<double>(y[i])));
    }
    return m;
}

/* ------------------------------------------------------------------ */
/* 5. Full-chain FP64 parity + localized-edit threshold checks         */
/* ------------------------------------------------------------------ */
static void run_parity_case(int32_t C, int32_t H, int32_t W) {
    const double kTol = 1e-4;
    DecFlowCase kc = make_case(C, H, W);
    DevF32 dv_t, dv_s, dzb, dacc, denb, mskb;
    std::vector<float> poison_hw(kc.hw, nan_poison());
    std::vector<float> zeros_acc(kc.n, 0.0f);
    const bool ok = dv_t.upload(kc.v_tar) && dv_s.upload(kc.v_src) && dzb.upload(kc.z0) &&
                    dacc.upload(zeros_acc) && denb.upload(poison_hw) && mskb.upload(poison_hw);
    CHECK(ok, "parity buffers alloc [%d,%d,%d]", C, H, W);
    if (!ok) return;

    FditDecFlowConfig cfg;
    fdit_decflow_default_config(&cfg);

    for (int r = 0; r <= 1; ++r) {
        cfg.blur_radius = (r == 0) ? 0 : 2;

        /* Re-upload the ORIGINAL velocities each blur-radius iteration: the
         * previous iteration's step-1 left vt2/vs2 resident in dv_t/dv_s. */
        CHECK(dv_t.upload(kc.v_tar) && dv_s.upload(kc.v_src), "parity velocity re-upload r=%d", r);

        /* Step-0 accumulation + parity */
        CHECK(fdit_decflow_accum_prior_f32(dv_t.d, dv_s.d, dacc.d, C, H, W, 0, 1.0f, nullptr) == 0,
              "accum step0 rc [%d,%d,%d] r=%d", C, H, W, r);
        std::vector<float> acc_h;
        CHECK(dacc.download(acc_h), "accum download r=%d", r);
        std::vector<float> acc_ref(kc.n, 0.0f);
        ref_accum(kc.v_tar, kc.v_src, acc_ref, 1.0f, 0);
        const double dA0 = max_abs_diff_f(acc_h, acc_ref);
        CHECK(dA0 < kTol, "accum step0 parity %.3e [%d,%d,%d] r=%d", dA0, C, H, W, r);

        /* Step-1 chained accumulation with fresh velocities */
        std::vector<float> vt2 = kc.v_tar, vs2 = kc.v_src;
        for (size_t i = 0; i < vt2.size(); ++i) {
            const float extra = 0.3f * frand();
            vt2[i] += extra;
            vs2[i] -= 0.5f * extra;
        }
        const bool ok2 = dv_t.upload(vt2) && dv_s.upload(vs2);
        CHECK(ok2 && fdit_decflow_accum_prior_f32(dv_t.d, dv_s.d, dacc.d, C, H, W, 1, 0.5f, nullptr) == 0,
              "accum step1 rc [%d,%d,%d] r=%d", C, H, W, r);
        CHECK(dacc.download(acc_h), "accum download2 r=%d", r);
        ref_accum(vt2, vs2, acc_ref, 0.5f, 1);   /* chain onto step-0 reference */
        const double dA1 = max_abs_diff_f(acc_h, acc_ref);
        CHECK(dA1 < kTol, "accum chained parity %.3e [%d,%d,%d] r=%d", dA1, C, H, W, r);

        /* build_mask with poisoned outputs (hygiene rule 3) */
        denb.upload(poison_hw);
        mskb.upload(poison_hw);
        cudaStream_t pstream = nullptr;
        const bool have_pstream = (cudaStreamCreate(&pstream) == cudaSuccess);
        CHECK(fdit_decflow_build_mask_f32(&cfg, dacc.d, denb.d, mskb.d, C, H, W,
                                          have_pstream ? pstream : nullptr) == 0,
              "build_mask rc [%d,%d,%d] r=%d", C, H, W, r);
        if (have_pstream) cudaStreamDestroy(pstream);   /* destroy syncs pending work */
        std::vector<float> en_h, ms_h;
        CHECK(denb.download(en_h) && mskb.download(ms_h), "mask download r=%d", r);
        CHECK(all_finite_no_poison(en_h), "energy finite/no-NaN [%d,%d,%d] r=%d", C, H, W, r);
        CHECK(all_finite_no_poison(ms_h), "mask finite/no-NaN [%d,%d,%d] r=%d", C, H, W, r);

        std::vector<double> E_ref, A_ref, M_ref;
        ref_energy(acc_h, C, H, W, E_ref);          /* raw pre-smooth energy */
        const double dE = max_abs_diff(en_h, E_ref);
        CHECK(dE < kTol, "energy parity %.3e [%d,%d,%d] r=%d", dE, C, H, W, r);
        ref_smooth(E_ref, A_ref, H, W, cfg.blur_radius);
        ref_mask(A_ref, M_ref, cfg);
        const double dM = max_abs_diff(ms_h, M_ref);
        CHECK(dM < kTol, "mask parity %.3e [%d,%d,%d] r=%d", dM, C, H, W, r);

        /* Localized-edit threshold checks on blur-safe core pixels */
        std::vector<uint8_t> ce, cb;
        core_sets(H, W, cfg.blur_radius, ce, cb);
        int bad_hi = 0, bad_lo = 0;
        size_t n_edit = 0, n_bg = 0;
        for (size_t p = 0; p < kc.hw; ++p) {
            if (ce[p]) { ++n_edit; if (!(ms_h[p] > 0.90f)) ++bad_hi; }
            if (cb[p]) { ++n_bg; if (!(ms_h[p] < 0.10f)) ++bad_lo; }
        }
        CHECK(n_edit > 64u && n_bg > 64u, "core pixel counts non-vacuous (%zu/%zu)", n_edit, n_bg);
        CHECK(bad_hi == 0, "edit-region M>0.90 violations=%d [%d,%d,%d] r=%d", bad_hi, C, H, W, r);
        CHECK(bad_lo == 0, "background M<0.10 violations=%d [%d,%d,%d] r=%d", bad_lo, C, H, W, r);

        /* apply_update (lambda_bg=0 default): full-chain FP64 parity */
        dzb.upload(kc.z0);                          /* reset z for this iteration */
        const float dt = 0.8f;
        CHECK(fdit_decflow_apply_update_f32(&cfg, dzb.d, dv_t.d, dv_s.d, mskb.d, C, H, W, dt, nullptr) == 0,
              "apply rc [%d,%d,%d] r=%d", C, H, W, r);
        std::vector<float> z_h;
        CHECK(dzb.download(z_h), "z download r=%d", r);
        CHECK(all_finite_no_poison(z_h), "z finite/no-NaN [%d,%d,%d] r=%d", C, H, W, r);

        std::vector<float> z_ref = kc.z0;
        ref_apply(z_ref, vt2, vs2, M_ref, dt, cfg);
        const double dZ = max_abs_diff_f(z_h, z_ref);
        CHECK(dZ < kTol, "apply parity %.3e [%d,%d,%d] r=%d", dZ, C, H, W, r);

        /* Identity check against downloaded device mask (catches c/p layout bugs) */
        double worst_id = 0.0;
        for (size_t i = 0; i < kc.n; ++i) {
            const size_t p = i % kc.hw;
            const double wgt = static_cast<double>(cfg.lambda_bg) +
                               (1.0 - static_cast<double>(cfg.lambda_bg)) * static_cast<double>(ms_h[p]);
            const double expect = static_cast<double>(kc.z0[i]) +
                                  static_cast<double>(dt) * wgt *
                                  (static_cast<double>(vt2[i]) - static_cast<double>(vs2[i]));
            worst_id = std::max(worst_id, std::fabs(static_cast<double>(z_h[i]) - expect));
        }
        CHECK(worst_id < kTol, "apply identity vs device mask %.3e [%d,%d,%d] r=%d", worst_id, C, H, W, r);

        /* lambda_bg=0 background drift bound: |dz| <= dt * M_bg(<0.1) * max|dv| */
        double max_dv = 0.0;
        for (size_t i = 0; i < kc.n; ++i) {
            max_dv = std::max(max_dv, std::fabs(static_cast<double>(vt2[i]) - static_cast<double>(vs2[i])));
        }
        double worst_bgd = 0.0;
        for (size_t i = 0; i < kc.n; ++i) {
            const size_t p = i % kc.hw;
            if (cb[p]) worst_bgd = std::max(worst_bgd, std::fabs(static_cast<double>(z_h[i]) - static_cast<double>(kc.z0[i])));
        }
        const double bound = static_cast<double>(dt) * 0.1 * max_dv + 1e-5;
        CHECK(worst_bgd <= bound, "bg zero-drift bound %.3e <= %.3e [%d,%d,%d] r=%d", worst_bgd, bound, C, H, W, r);
    }
}

static void test_parity_localized() {
    run_parity_case(16, 64, 64);
    run_parity_case(4, 63, 65);   /* odd dims */
}

/* ------------------------------------------------------------------ */
/* 6. Zero-delta degenerate path                                       */
/* ------------------------------------------------------------------ */
static void test_zero_delta_degenerate() {
    FditDecFlowConfig cfg;
    fdit_decflow_default_config(&cfg);            /* blur_radius=1, lambda_bg=0 */

    const int32_t C = 8, H = 32, W = 32;
    DecFlowCase kc = make_case(C, H, W);
    const size_t n = kc.n, hw = kc.hw;
    std::vector<float> v_same(n);
    for (size_t i = 0; i < n; ++i) v_same[i] = kc.v_src[i];   /* tar == src -> zero delta */

    DevF32 dv_t, dacc, denb, mskb, dzb;
    std::vector<float> poison(hw, nan_poison()), zeros(n, 0.0f);
    const bool ok = dv_t.upload(v_same) && dacc.upload(zeros) && denb.upload(poison) &&
                    mskb.upload(poison) && dzb.upload(kc.z0);
    CHECK(ok, "degenerate buffers alloc");
    if (!ok) return;

    /* const-const alias accum (same pointer twice) must be accepted */
    CHECK(fdit_decflow_accum_prior_f32(dv_t.d, dv_t.d, dacc.d, C, H, W, 0, 1.0f, nullptr) == 0,
          "degenerate alias accum rc=0");
    std::vector<float> acc_h;
    CHECK(dacc.download(acc_h), "degenerate accum download");
    bool acc_zero = true;
    for (size_t i = 0; i < n; ++i) if (!(std::fabs(acc_h[i]) < 1e-7f)) acc_zero = false;
    CHECK(acc_zero, "degenerate accum all-zero");

    /* Uniform energy -> q_hi==q_lo -> uniform 0.0 mask, finite, no NaN */
    CHECK(fdit_decflow_build_mask_f32(&cfg, dacc.d, denb.d, mskb.d, C, H, W, nullptr) == 0,
          "degenerate build_mask rc=0");
    std::vector<float> en_h, ms_h;
    CHECK(denb.download(en_h) && mskb.download(ms_h), "degenerate mask download");
    CHECK(all_finite_no_poison(en_h), "degenerate energy finite/no-NaN");
    CHECK(all_finite_no_poison(ms_h), "degenerate mask finite/no-NaN");
    bool en_zero = true, ms_zero_bits = true;
    for (size_t p = 0; p < hw; ++p) {
        if (en_h[p] != 0.0f) en_zero = false;
        if (float_bits(ms_h[p]) != float_bits(0.0f)) ms_zero_bits = false;
    }
    CHECK(en_zero, "degenerate energy all-zero");
    CHECK(ms_zero_bits, "degenerate mask uniform +0.0 bits");

    /* lambda_bg=0 + zero mask -> exact zero drift: z bit-identical */
    CHECK(fdit_decflow_apply_update_f32(&cfg, dzb.d, dv_t.d, dv_t.d, mskb.d, C, H, W, 0.7f, nullptr) == 0,
          "degenerate apply rc=0");
    std::vector<float> z_h;
    CHECK(dzb.download(z_h), "degenerate z download");
    bool z_eq = true;
    for (size_t i = 0; i < n; ++i) {
        if (std::isnan(z_h[i])) { z_eq = false; break; }
        if (float_bits(z_h[i]) != float_bits(kc.z0[i])) { z_eq = false; break; }
    }
    CHECK(z_eq, "lambda_bg=0 + M=0 -> exact zero-drift (bit-identical z)");

    /* Explicit non-null stream exercises the async D2H + memset paths. */
    cudaStream_t st = nullptr;
    if (cudaStreamCreate(&st) == cudaSuccess) {
        mskb.upload(poison);
        CHECK(fdit_decflow_build_mask_f32(&cfg, dacc.d, denb.d, mskb.d, C, H, W, st) == 0,
              "degenerate build_mask explicit-stream rc");
        std::vector<float> ms_st;
        CHECK(mskb.download(ms_st), "stream-path mask download");
        bool ms_st_zero = true;
        for (size_t p = 0; p < hw; ++p) {
            if (float_bits(ms_st[p]) != float_bits(0.0f)) ms_st_zero = false;
        }
        CHECK(all_finite_no_poison(ms_st) && ms_st_zero, "stream-path uniform zero mask");
        cudaStreamDestroy(st);
    } else {
        ++g_pass;
    }
}

/* ------------------------------------------------------------------ */
/* 7. VRAM leak cycles + live benchmark                                */
/* ------------------------------------------------------------------ */
static int32_t run_chain(int32_t C, int32_t H, int32_t W, const FditDecFlowConfig& cfg,
                         DevF32& vt, DevF32& vs, DevF32& accb, DevF32& enb,
                         DevF32& msk, DevF32& zb) {
    int32_t rc = fdit_decflow_accum_prior_f32(vt.d, vs.d, accb.d, C, H, W, 0, 1.0f, nullptr);
    if (rc != 0) return rc;
    rc = fdit_decflow_build_mask_f32(&cfg, accb.d, enb.d, msk.d, C, H, W, nullptr);
    if (rc != 0) return rc;
    return fdit_decflow_apply_update_f32(&cfg, zb.d, vt.d, vs.d, msk.d, C, H, W, 1.0f, nullptr);
}

static void test_leak_and_bench() {
    const int32_t C = 16, H = 64, W = 64;
    DecFlowCase kc = make_case(C, H, W);
    FditDecFlowConfig cfg;
    fdit_decflow_default_config(&cfg);

    DevF32 vt, vs, accb, enb, msk, zb;
    const bool ok = vt.upload(kc.v_tar) && vs.upload(kc.v_src) && zb.upload(kc.z0) &&
                    accb.upload(std::vector<float>(kc.n, 0.0f)) &&
                    enb.upload(std::vector<float>(kc.hw, nan_poison())) &&
                    msk.upload(std::vector<float>(kc.hw, nan_poison()));
    CHECK(ok, "leak buffers alloc");
    if (!ok) return;

    /* Warm up once before VRAM assertions (hygiene rule 4). */
    CHECK(run_chain(C, H, W, cfg, vt, vs, accb, enb, msk, zb) == 0, "leak warmup chain rc");

    const size_t base_vram = query_used_vram();
    bool leak_ok = true;
    int bad_cycle = -1;
    for (int cyc = 1; cyc <= 5; ++cyc) {
        if (run_chain(C, H, W, cfg, vt, vs, accb, enb, msk, zb) != 0) { leak_ok = false; bad_cycle = cyc; break; }
        if (query_used_vram() != base_vram) { leak_ok = false; bad_cycle = cyc; break; }
    }
    CHECK(leak_ok, "0 B VRAM leak across 5 cycles after warmup (bad cycle %d)", bad_cycle);

    /* Live benchmark: apply_update alone at [16,64,64]. */
    for (int i = 0; i < 5; ++i) {
        fdit_decflow_apply_update_f32(&cfg, zb.d, vt.d, vs.d, msk.d, C, H, W, 1.0f, nullptr);
    }
    (void)cudaDeviceSynchronize();
    double sum_ms = 0.0, max_ms = 0.0;
    const int kIters = 10;
    for (int i = 0; i < kIters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        fdit_decflow_apply_update_f32(&cfg, zb.d, vt.d, vs.d, msk.d, C, H, W, 1.0f, nullptr);
        (void)cudaDeviceSynchronize();
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        sum_ms += ms;
        max_ms = std::max(max_ms, ms);
        std::printf("decflow bench [%d,%d,%d] apply_update iter %d wall_ms=%.4f\n", C, H, W, i, ms);
    }
    const double avg_ms = sum_ms / static_cast<double>(kIters);
    std::printf("decflow bench avg wall_ms=%.4f max wall_ms=%.4f\n", avg_ms, max_ms);
    CHECK(avg_ms < 0.5 && max_ms < 0.5,
          "apply_update wall_ms < 0.5 (avg %.4f max %.4f)", avg_ms, max_ms);

    /* Full pipeline timing (informational only). */
    const auto p0 = std::chrono::steady_clock::now();
    run_chain(C, H, W, cfg, vt, vs, accb, enb, msk, zb);
    const auto p1 = std::chrono::steady_clock::now();
    std::printf("decflow info full-pipeline wall_ms=%.4f\n",
                std::chrono::duration<double, std::milli>(p1 - p0).count());
}

} /* namespace */

int main() {
    test_defaults();
    test_null_and_dim_guards();
    test_cfg_matrix_and_scalars();
    test_alignment_overlap_alias();
    test_parity_localized();
    test_zero_delta_degenerate();
    test_leak_and_bench();
    std::printf("\ntest_decflow: %d PASSED, %d FAILED\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
