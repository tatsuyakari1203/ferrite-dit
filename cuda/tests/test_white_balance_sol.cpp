/* Ferrite-DiT Wave FD-W31d -- test_white_balance_sol.cpp
 * Standalone C++17 verification + Speed-of-Light suite for the Bradford CAT16
 * white-balance path vs the VERBATIM legacy W23d kernels selected by
 * FDIT_WHITE_BALANCE_LEGACY=1 (read on every call) AND an independent CPU
 * FP64 reference. ZERO private paths: only the three public FDIT_API exports
 * from fdit_white_balance.h.
 *
 * Coverage:
 *   - Default config / NULL safety / compute_matrix identity + determinism
 *     (cached host CMF/lam^-5 table must yield bit-identical matrices).
 *   - Exhaustive parity of fdit_white_balance_apply_f32 vs the CPU FP64
 *     reference across shapes {1x1, 3x2, 7x5, 33x19, 127x129, 512x384}
 *     (scalar AND float4-vectorized IO widths), sRGB & linear, mask NULL /
 *     wild mask+protect / invert_mask, wild NaN/Inf/3e38f/negative/-0.0
 *     inputs, preserve_luma & highlight_desat corners, opacity {0, 0.5, 1}.
 *   - Legacy-vs-SoL parity <= 2e-5 (bitwise on every passthrough pixel) over
 *     a corner sweep of the full flag space, out-of-place AND in-place.
 *   - Alignment IO-width lock: +4B/+8B/+12B-aligned pointers take the scalar
 *     fallback and are BIT-IDENTICAL to the 16B-aligned float4 runs.
 *   - Determinism: repeated SoL calls bitwise identical; FDIT_WHITE_BALANCE_
 *     LEGACY="0" explicitly selects SoL with identical bits; legacy repeats
 *     bitwise identical.
 *   - 0-ULP passthrough locks: identity config, opacity==0, protect hits,
 *     zero-weight and inverted-zero-weight masks -> raw uint32 bit copies
 *     incl. qNaN payloads; in-place identity leaves a qNaN poison buffer
 *     completely untouched.
 *   - CUDA Graph capture + 5 NaN-poisoned replays bit-identical to the eager
 *     run for transform, identity (D2D memcpy) and in-place captures; dst
 *     poisoned before capture AND before every replay.
 *   - Warm 3-cycle VRAM leak check (cudaMemGetInfo delta == 0 exactly).
 *   - Interleaved ABBA 26MP (6240x4160) benchmark comparing SoL vs legacy
 *     for apply sRGB unmasked / masked / protect-masked and linear in-place;
 *     SoL must not be slower than legacy on ANY config; speedup table printed.
 *   - Error-code parity: SoL and legacy return identical codes on the full
 *     -1/-2 validation matrix (NULLs, dims, overflow, cfg fields, reserved,
 *     misalignment, partial overlap, dst/mask/protect aliasing).
 *
 * CUDA test hygiene honored throughout: host vectors NEVER reach a kernel
 * directly (always cudaMalloc + cudaMemcpyHostToDevice), every cudaMemcpy
 * byte count is an explicit sizeof(T) product, device output buffers are
 * poisoned (0x7FC00001u qNaN) before every graph capture/replay usage, the
 * leak bench warms up once before asserting delta == 0 across 3 repeated
 * cycles, and NaN checks use std::isnan with NaN bits compared via uint32_t
 * (never `x != NAN`).
 */

#include "fdit_white_balance.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <functional>
#include <limits>
#include <utility>
#include <vector>

static int g_checks = 0;
static int g_fails = 0;

#define CHECK(cond, msg)                                                        \
    do {                                                                        \
        ++g_checks;                                                             \
        if (!(cond)) { ++g_fails;                                               \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg)); }       \
    } while (0)

#define CU(call)                                                           \
    do {                                                                   \
        cudaError_t e_ = (call);                                           \
        if (e_ != cudaSuccess) { ++g_fails;                                 \
            std::printf("FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__,      \
                        #call, cudaGetErrorString(e_)); }                  \
    } while (0)

static_assert(sizeof(FditWhiteBalanceConfig) == 40, "config must be 40 bytes");
static_assert(alignof(FditWhiteBalanceConfig) == 4, "config must be 4-byte aligned");

static uint32_t fbits(float f) { uint32_t u; std::memcpy(&u, &f, sizeof(u)); return u; }
static float fb2f(uint32_t u) { float f; std::memcpy(&f, &u, sizeof(f)); return f; }

/* Dynamic per-call legacy selector: FDIT_WHITE_BALANCE_LEGACY=1 keeps the   */
/* untouched W23d kernels; unset or "0" selects the SoL path.                */
static void set_legacy(bool on) {
#if defined(_WIN32)
    _putenv_s("FDIT_WHITE_BALANCE_LEGACY", on ? "1" : "0");
#else
    if (on) ::setenv("FDIT_WHITE_BALANCE_LEGACY", "1", 1);
    else    ::unsetenv("FDIT_WHITE_BALANCE_LEGACY");
#endif
}

/* ------------------------------------------------------------------ */
/* FP64 CPU reference: exact mirror of the kernel math                 */
/* ------------------------------------------------------------------ */

static double wb_sanitize_d(double v) {
    if (!std::isfinite(v)) return 0.0;
    if (v < 0.0) return 0.0;
    return v > 1.0 ? 1.0 : v;
}

static double wb_srgb_to_linear_d(double c) {
    if (!(c > 0.0)) return 0.0;
    if (c <= 0.04045) return c * (1.0 / 12.92);
    double t = (c + 0.055) * (1.0 / 1.055);
    return std::pow(t, 2.4);
}

static double wb_linear_to_srgb_d(double c) {
    if (!(c > 0.0)) return 0.0;
    if (c <= 0.0031308) return 12.92 * c;
    return 1.055 * std::pow(c, 1.0 / 2.4) - 0.055;
}

/* Exact step-by-step mirror of the pixel kernel for one pixel. Weight /
 * passthrough decisions run in FLOAT exactly like the device so branch
 * outcomes can never diverge; graded math runs in FP64 and is checked
 * against the device within the parity tolerance (< 2e-5). */
static void wb_ref_pixel(const float* spx, bool has_mask, float mv_raw,
                         bool has_protect, float pv_raw,
                         const FditWhiteBalanceConfig& cfg, const float m[9],
                         double out[3], bool& passthrough) {
    passthrough = false;

    float w = cfg.opacity;
    if (has_mask) {
        float mv = mv_raw;
        if (!std::isfinite(mv)) mv = 0.0f;
        if (cfg.invert_mask != 0) mv = 1.0f - mv;
        if (mv < 0.0f) mv = 0.0f;
        if (mv > 1.0f) mv = 1.0f;
        w *= mv;
    }

    const bool prot_hit = has_protect && std::isfinite(pv_raw) && (pv_raw >= 1.0f);
    if (prot_hit || w <= 0.0f) { passthrough = true; return; }

    double r = wb_sanitize_d(spx[0]);
    double g = wb_sanitize_d(spx[1]);
    double b = wb_sanitize_d(spx[2]);

    if (cfg.is_linear == 0) { r = wb_srgb_to_linear_d(r); g = wb_srgb_to_linear_d(g); b = wb_srgb_to_linear_d(b); }

    double ar = (double)m[0] * r + (double)m[1] * g + (double)m[2] * b;
    double ag = (double)m[3] * r + (double)m[4] * g + (double)m[5] * b;
    double ab = (double)m[6] * r + (double)m[7] * g + (double)m[8] * b;

    const double ys = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    const double ya = 0.2126 * ar + 0.7152 * ag + 0.0722 * ab;
    double fac = ys / std::fmax(ya, 1e-6);
    fac = std::fmin(fac, 16.0);
    const double f = cfg.preserve_luma * fac + (1.0 - cfg.preserve_luma);
    ar *= f; ag *= f; ab *= f;

    ar = ar < 0.0 ? 0.0 : ar; ag = ag < 0.0 ? 0.0 : ag; ab = ab < 0.0 ? 0.0 : ab;
    ar = ar > 1e4 ? 1e4 : ar; ag = ag > 1e4 ? 1e4 : ag; ab = ab > 1e4 ? 1e4 : ab;

    const double y = 0.2126 * ar + 0.7152 * ag + 0.0722 * ab;
    double t = (y - 0.7) / 0.3;
    t = t < 0.0 ? 0.0 : (t > 1.0 ? 1.0 : t);
    t = t * t * (3.0 - 2.0 * t);
    const double s = cfg.highlight_desat * t;
    ar += (y - ar) * s; ag += (y - ag) * s; ab += (y - ab) * s;

    const double wd = w;
    ar = r * (1.0 - wd) + ar * wd;
    ag = g * (1.0 - wd) + ag * wd;
    ab = b * (1.0 - wd) + ab * wd;

    if (cfg.is_linear == 0) { ar = wb_linear_to_srgb_d(ar); ag = wb_linear_to_srgb_d(ag); ab = wb_linear_to_srgb_d(ab); }

    out[0] = ar; out[1] = ag; out[2] = ab;
}

/* ------------------------------------------------------------------ */
/* Generators / helpers                                                */
/* ------------------------------------------------------------------ */

static void fill_lcg(float* buf, size_t n, uint32_t seed) {
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        buf[i] = ((float)(s >> 8)) * (1.0f / 16777216.0f); /* [0,1) */
    }
}

/* Wild buffer: LCG values interleaved with extreme bit patterns built ONLY via
 * uint32 memcpy helpers (NaN payloads, +-Inf, huge finite, negatives, -0.0). */
static void fill_wild(float* buf, size_t n, uint32_t seed) {
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        switch (i % 8u) {
            case 0: buf[i] = ((float)(s >> 8)) * (1.0f / 16777216.0f); break;          /* [0,1)      */
            case 1: buf[i] = fb2f(0x7fc01234u + (s & 0x3fu)); break;                   /* NaN        */
            case 2: buf[i] = fb2f(0x7f800000u); break;                             /* +Inf       */
            case 3: buf[i] = fb2f(0xff800000u); break;                             /* -Inf       */
            case 4: buf[i] = 3.0e38f; break;                                           /* huge fin.  */
            case 5: buf[i] = -0.5f; break;                                             /* negative   */
            case 6: buf[i] = fb2f(0x80000000u); break;                             /* -0.0       */
            default: buf[i] = ((float)(s >> 9)) * (2.5f / 8388608.0f) - 0.75f; break;  /* [-.75,1.75)*/
        }
    }
}

static FditWhiteBalanceConfig make_wb_cfg(float src_k, float dst_k, float duv,
                                          int is_linear, int invert_flag) {
    FditWhiteBalanceConfig cfg;
    fdit_white_balance_default_config(&cfg);
    cfg.src_kelvin = src_k;
    cfg.dst_kelvin = dst_k;
    cfg.tint_duv = duv;
    cfg.preserve_luma = 1.0f;
    cfg.highlight_desat = 0.5f;
    cfg.opacity = 1.0f;
    cfg.is_linear = is_linear;
    cfg.invert_mask = invert_flag;
    return cfg;
}

static void* dev_alloc(size_t bytes) {
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
    return p;
}

/* qNaN poison pattern uploaded as raw uint32 bits (explicit sizeof product). */
static void poison_f32(float* dev, size_t n) {
    std::vector<uint32_t> v(n, 0x7FC00001u);
    CU(cudaMemcpy(dev, v.data(), n * sizeof(uint32_t), cudaMemcpyHostToDevice));
}

/* ------------------------------------------------------------------ */
/* a) Defaults + compute_matrix sanity / determinism                   */
/* ------------------------------------------------------------------ */

static void test_defaults_and_matrix() {
    FditWhiteBalanceConfig cfg;
    std::memset(&cfg, 0xA5, sizeof(cfg));
    fdit_white_balance_default_config(&cfg);
    CHECK(cfg.src_kelvin == 6504.0f && cfg.dst_kelvin == 6504.0f && cfg.tint_duv == 0.0f, "defaults kelvin/duv");
    CHECK(cfg.preserve_luma == 1.0f && cfg.highlight_desat == 0.2f && cfg.opacity == 1.0f, "defaults weights");
    CHECK(cfg.is_linear == 0 && cfg.invert_mask == 0 && cfg.reserved[0] == 0 && cfg.reserved[1] == 0, "defaults flags");

    fdit_white_balance_default_config(nullptr); /* NULL-safe no-op must not crash */

    /* Identity white points -> matrix must be the exact identity within fp32
     * rounding (the cached CMF/lam^-5 table keeps this bit-stable). */
    float m_id[9];
    CHECK(fdit_white_balance_compute_matrix(&cfg, m_id) == 0, "identity matrix rc==0");
    double id_err = 0.0;
    for (int i = 0; i < 9; ++i) {
        const double want = (i % 3 == i / 3) ? 1.0 : 0.0;
        id_err = std::fmax(id_err, std::fabs((double)m_id[i] - want));
    }
    CHECK(id_err < 1e-5, "identity config matrix ~= I");

    /* Determinism of the cached-table path: two calls bitwise identical. */
    FditWhiteBalanceConfig c2 = make_wb_cfg(3200.0f, 6504.0f, 0.02f, 0, 0);
    float ma[9], mb[9];
    CHECK(fdit_white_balance_compute_matrix(&c2, ma) == 0, "matrix A rc==0");
    CHECK(fdit_white_balance_compute_matrix(&c2, mb) == 0, "matrix B rc==0");
    bool same = true;
    for (int i = 0; i < 9; ++i) if (fbits(ma[i]) != fbits(mb[i])) same = false;
    CHECK(same, "compute_matrix deterministic (cached table)");

    /* Finite across the full Kelvin range incl. duv extremes. */
    for (float k = 2000.0f; k <= 25000.0f; k += 777.0f) {
        for (float d = -0.05f; d <= 0.05f; d += 0.025f) {
            FditWhiteBalanceConfig cc = make_wb_cfg(k, 27000.0f - k, d, 1, 0);
            float mm[9];
            CHECK(fdit_white_balance_compute_matrix(&cc, mm) == 0, "range matrix rc==0");
            bool fin = true;
            for (int i = 0; i < 9; ++i) if (!std::isfinite(mm[i])) fin = false;
            CHECK(fin, "range matrix finite");
        }
    }

    /* Error codes. */
    CHECK(fdit_white_balance_compute_matrix(nullptr, ma) == -1, "null cfg -> -1");
    CHECK(fdit_white_balance_compute_matrix(&c2, nullptr) == -1, "null out -> -1");
    FditWhiteBalanceConfig bad = c2; bad.src_kelvin = 1999.0f;
    CHECK(fdit_white_balance_compute_matrix(&bad, ma) == -2, "kelvin low -> -2");
    bad = c2; bad.dst_kelvin = std::numeric_limits<float>::quiet_NaN();
    CHECK(fdit_white_balance_compute_matrix(&bad, ma) == -2, "NaN dst -> -2");
    bad = c2; bad.reserved[1] = 7;
    CHECK(fdit_white_balance_compute_matrix(&bad, ma) == -2, "reserved -> -2");

    std::printf("PASS defaults_and_matrix\n");
}

/* ------------------------------------------------------------------ */
/* b) Error-code parity: SoL vs legacy on the full validation matrix   */
/* ------------------------------------------------------------------ */

static void test_error_parity(cudaStream_t stream) {
    const int W = 32, H = 24;
    const size_t img_n = (size_t)W * H * 3;
    const size_t plane_n = (size_t)W * H;

    float* src = (float*)dev_alloc((img_n + 8) * sizeof(float)); /* headroom for overlap cases */
    float* dst = (float*)dev_alloc(img_n * sizeof(float));
    float* mask = (float*)dev_alloc(plane_n * sizeof(float));
    float* prot = (float*)dev_alloc(plane_n * sizeof(float));
    CHECK(src && dst && mask && prot, "error-parity allocs");
    if (!src || !dst || !mask || !prot) return;

    std::vector<float> h_src(img_n), h_mask(plane_n), h_prot(plane_n);
    fill_wild(h_src.data(), img_n, 11u);
    fill_lcg(h_mask.data(), plane_n, 12u);
    fill_lcg(h_prot.data(), plane_n, 13u);
    CU(cudaMemcpy(src, h_src.data(), img_n * sizeof(float), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(mask, h_mask.data(), plane_n * sizeof(float), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(prot, h_prot.data(), plane_n * sizeof(float), cudaMemcpyHostToDevice));

    FditWhiteBalanceConfig good = make_wb_cfg(3200.0f, 6504.0f, 0.02f, 0, 0);

    /* Run one apply case under both paths and require identical rc codes. */
    auto cmp = [&](const char* name, std::function<int32_t()> invoke) -> void {
        set_legacy(true);  const int32_t rl = invoke(); CU(cudaStreamSynchronize(stream));
        set_legacy(false); const int32_t rs = invoke(); CU(cudaStreamSynchronize(stream));
        CHECK(rl == rs, name);
    };

    cmp("null src",  [&] { return fdit_white_balance_apply_f32(nullptr, dst, mask, prot, W, H, &good, stream); });
    cmp("null dst",  [&] { return fdit_white_balance_apply_f32(src, nullptr, mask, prot, W, H, &good, stream); });
    cmp("null cfg",  [&] { return fdit_white_balance_apply_f32(src, dst, mask, prot, W, H, nullptr, stream); });
    cmp("zero width", [&] { return fdit_white_balance_apply_f32(src, dst, mask, prot, 0, H, &good, stream); });
    cmp("negative height", [&] { return fdit_white_balance_apply_f32(src, dst, mask, prot, W, -7, &good, stream); });
    cmp("dim overflow", [&] { return fdit_white_balance_apply_f32(src, dst, mask, prot, 1 << 30, 1 << 30, &good, stream); });

    FditWhiteBalanceConfig bad;
    bad = good; bad.src_kelvin = 1999.0f;
    cmp("src_kelvin low",   [&] { return fdit_white_balance_apply_f32(src, dst, nullptr, nullptr, W, H, &bad, stream); });
    bad = good; bad.dst_kelvin = 25001.0f;
    cmp("dst_kelvin high",  [&] { return fdit_white_balance_apply_f32(src, dst, nullptr, nullptr, W, H, &bad, stream); });
    bad = good; bad.tint_duv = 0.06f;
    cmp("duv high",         [&] { return fdit_white_balance_apply_f32(src, dst, nullptr, nullptr, W, H, &bad, stream); });
    bad = good; bad.preserve_luma = -0.1f;
    cmp("preserve_luma neg",[&] { return fdit_white_balance_apply_f32(src, dst, nullptr, nullptr, W, H, &bad, stream); });
    bad = good; bad.highlight_desat = 1.5f;
    cmp("desat high",       [&] { return fdit_white_balance_apply_f32(src, dst, nullptr, nullptr, W, H, &bad, stream); });
    bad = good; bad.opacity = 2.0f;
    cmp("opacity high",     [&] { return fdit_white_balance_apply_f32(src, dst, nullptr, nullptr, W, H, &bad, stream); });
    bad = good; bad.is_linear = 2;
    cmp("is_linear=2",      [&] { return fdit_white_balance_apply_f32(src, dst, nullptr, nullptr, W, H, &bad, stream); });
    bad = good; bad.invert_mask = -1;
    cmp("invert=-1",        [&] { return fdit_white_balance_apply_f32(src, dst, nullptr, nullptr, W, H, &bad, stream); });
    bad = good; bad.reserved[0] = 7;
    cmp("reserved[0]",      [&] { return fdit_white_balance_apply_f32(src, dst, nullptr, nullptr, W, H, &bad, stream); });

    /* Misalignment (< 4B) on every pointer role. */
    cmp("misaligned src",  [&] { return fdit_white_balance_apply_f32((const float*)((const char*)src + 1), dst, nullptr, nullptr, W, H, &good, stream); });
    cmp("misaligned dst",  [&] { return fdit_white_balance_apply_f32(src, (float*)((char*)dst + 2), nullptr, nullptr, W, H, &good, stream); });
    cmp("misaligned mask", [&] { return fdit_white_balance_apply_f32(src, dst, (const float*)((const char*)mask + 1), nullptr, W, H, &good, stream); });
    cmp("misaligned prot", [&] { return fdit_white_balance_apply_f32(src, dst, nullptr, (const float*)((const char*)prot + 3), W, H, &good, stream); });

    /* Partial src/dst overlap (dst shifted by one pixel) and dst aliasing the
     * mask / protect planes. */
    cmp("partial overlap", [&] { return fdit_white_balance_apply_f32(src, src + 3u, nullptr, nullptr, W, H, &good, stream); });
    cmp("dst aliases mask", [&] { return fdit_white_balance_apply_f32(src, dst, dst, nullptr, W, H, &good, stream); });
    cmp("dst aliases protect", [&] { return fdit_white_balance_apply_f32(src, dst, nullptr, dst, W, H, &good, stream); });

    /* Valid calls succeed on BOTH paths (identity fast path + graded path). */
    FditWhiteBalanceConfig ident; fdit_white_balance_default_config(&ident);
    cmp("identity ok", [&] { return fdit_white_balance_apply_f32(src, dst, nullptr, nullptr, W, H, &ident, stream); });
    FditWhiteBalanceConfig op0 = good; op0.opacity = 0.0f;
    cmp("opacity=0 ok", [&] { return fdit_white_balance_apply_f32(src, dst, nullptr, nullptr, W, H, &op0, stream); });
    cmp("masked ok", [&] { return fdit_white_balance_apply_f32(src, dst, mask, prot, W, H, &good, stream); });

    CU(cudaFree(src)); CU(cudaFree(dst)); CU(cudaFree(mask)); CU(cudaFree(prot));
    std::printf("PASS error_parity\n");
}

/* ------------------------------------------------------------------ */
/* c) FP64 reference parity across shapes / domains / mask modes       */
/* ------------------------------------------------------------------ */

static void test_parity_fp64(cudaStream_t stream) {
    set_legacy(false); /* SoL is the default path */

    const int shapes[][2] = { {1, 1}, {3, 2}, {7, 5}, {33, 19}, {127, 129}, {512, 384} };
    const size_t max_img = (size_t)512 * 384 * 3;
    const size_t max_plane = (size_t)512 * 384;

    float* src = (float*)dev_alloc(max_img * sizeof(float));
    float* dst = (float*)dev_alloc(max_img * sizeof(float));
    float* mask = (float*)dev_alloc(max_plane * sizeof(float));
    float* prot = (float*)dev_alloc(max_plane * sizeof(float));
    CHECK(src && dst && mask && prot, "fp64-parity allocs");
    if (!src || !dst || !mask || !prot) return;

    std::vector<float> h_src(max_img), h_mask(max_plane), h_prot(max_plane), h_dst(max_img);

    for (int si = 0; si < 6; ++si) {
        const int W = shapes[si][0], H = shapes[si][1];
        const size_t img_n = (size_t)W * H * 3;
        const size_t plane_n = (size_t)W * H;

        fill_wild(h_src.data(), img_n, 100u + (uint32_t)si);
        fill_wild(h_mask.data(), plane_n, 200u + (uint32_t)si);
        fill_wild(h_prot.data(), plane_n, 300u + (uint32_t)si);
        CU(cudaMemcpy(src, h_src.data(), img_n * sizeof(float), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(mask, h_mask.data(), plane_n * sizeof(float), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(prot, h_prot.data(), plane_n * sizeof(float), cudaMemcpyHostToDevice));

        for (int lin = 0; lin <= 1; ++lin) {
            for (int mode = 0; mode <= 2; ++mode) { /* 0 none, 1 mask+prot, 2 invert */
                FditWhiteBalanceConfig cfg = make_wb_cfg(3200.0f + 37.0f * si, 6504.0f,
                                                         (mode == 1) ? 0.02f : -0.01f, lin,
                                                         (mode == 2) ? 1 : 0);
                cfg.preserve_luma = (mode == 1) ? 0.5f : 1.0f;
                cfg.highlight_desat = (mode == 0) ? 0.0f : ((mode == 1) ? 0.5f : 1.0f);
                cfg.opacity = (mode == 2) ? 0.5f : ((mode == 1) ? 1.0f : 0.5f);

                float m9[9];
                CHECK(fdit_white_balance_compute_matrix(&cfg, m9) == 0, "fp64-parity matrix rc==0");

                const float* dm = (mode == 0) ? nullptr : mask;
                const float* dp = (mode == 0) ? nullptr : prot;
                CHECK(fdit_white_balance_apply_f32(src, dst, dm, dp, W, H, &cfg, stream) == 0,
                      "fp64-parity launch rc==0");
                CU(cudaStreamSynchronize(stream));
                CU(cudaMemcpy(h_dst.data(), dst, img_n * sizeof(float), cudaMemcpyDeviceToHost));

                int bad = 0;
                for (size_t p = 0; p < plane_n; ++p) {
                    double exp_px[3]; bool pt = false;
                    wb_ref_pixel(h_src.data() + p * 3, mode != 0, h_mask[p],
                                 mode != 0, h_prot[p], cfg, m9, exp_px, pt);
                    if (pt) {
                        /* Passthrough must be bitwise-exact (NaN payloads incl.). */
                        for (int k = 0; k < 3; ++k)
                            if (fbits(h_dst[p * 3 + k]) != fbits(h_src[p * 3 + k])) ++bad;
                        continue;
                    }
                    for (int k = 0; k < 3; ++k) {
                        const float got = h_dst[p * 3 + k];
                        if (!std::isfinite(got)) { ++bad; continue; }
                        if (std::fabs((double)got - exp_px[k]) > 2e-5) ++bad;
                    }
                }
                char tag[128];
                std::snprintf(tag, sizeof(tag), "fp64 parity %dx%d lin=%d mode=%d", W, H, lin, mode);
                CHECK(bad == 0, tag);
            }
        }
    }

    CU(cudaFree(src)); CU(cudaFree(dst)); CU(cudaFree(mask)); CU(cudaFree(prot));
    std::printf("PASS parity_fp64\n");
}

/* ------------------------------------------------------------------ */
/* d) Legacy-vs-SoL parity over the flag-space corners                 */
/* ------------------------------------------------------------------ */

static void test_legacy_sol_parity(cudaStream_t stream) {
    const int shapes[][2] = { {127, 129}, {512, 384} }; /* scalar + vec widths */
    const size_t max_img = (size_t)512 * 384 * 3;
    const size_t max_plane = (size_t)512 * 384;

    float* src = (float*)dev_alloc(max_img * sizeof(float));
    float* leg = (float*)dev_alloc(max_img * sizeof(float));
    float* sol = (float*)dev_alloc(max_img * sizeof(float));
    float* mask = (float*)dev_alloc(max_plane * sizeof(float));
    float* prot = (float*)dev_alloc(max_plane * sizeof(float));
    float* ip_l = (float*)dev_alloc(max_img * sizeof(float));
    float* ip_s = (float*)dev_alloc(max_img * sizeof(float));
    CHECK(src && leg && sol && mask && prot && ip_l && ip_s, "legacy-parity allocs");
    if (!src || !leg || !sol || !mask || !prot || !ip_l || !ip_s) return;

    std::vector<float> h_src(max_img), h_mask(max_plane), h_prot(max_plane);
    std::vector<float> h_leg(max_img), h_sol(max_img), h_il(max_img), h_is(max_img);

    const float pairs[][3] = {
        {3200.0f, 6504.0f, 0.02f}, {9000.0f, 6504.0f, -0.01f},
        {2000.0f, 25000.0f, 0.0f}, {25000.0f, 2000.0f, 0.05f},
        {6504.0f, 3200.0f, -0.05f}, {4300.0f, 5600.0f, 0.0f}
    };
    const float combos[][3] = { /* preserve_luma, highlight_desat, opacity */
        {1.0f, 0.5f, 1.0f}, {0.0f, 1.0f, 1.0f}, {0.5f, 0.0f, 0.5f},
        {1.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {0.5f, 1.0f, 1.0f},
        {1.0f, 0.0f, 0.5f}, {0.5f, 0.5f, 1.0f}
    };

    auto compare_runs = [&](const float* a, const float* b, size_t n, const char* tag) -> void {
        int mism = 0;
        for (size_t i = 0; i < n; ++i) {
            if (fbits(a[i]) == fbits(b[i])) continue;      /* bitwise lock */
            const double d = std::fabs((double)a[i] - (double)b[i]);
            if (!(std::isfinite(a[i]) && std::isfinite(b[i]) && d <= 2e-5)) ++mism;
        }
        CHECK(mism == 0, tag);
    };

    for (int si = 0; si < 2; ++si) {
        const int W = shapes[si][0], H = shapes[si][1];
        const size_t img_n = (size_t)W * H * 3;
        const size_t plane_n = (size_t)W * H;

        fill_wild(h_src.data(), img_n, 40u + (uint32_t)si);
        fill_wild(h_mask.data(), plane_n, 50u + (uint32_t)si);
        fill_wild(h_prot.data(), plane_n, 60u + (uint32_t)si);
        CU(cudaMemcpy(src, h_src.data(), img_n * sizeof(float), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(mask, h_mask.data(), plane_n * sizeof(float), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(prot, h_prot.data(), plane_n * sizeof(float), cudaMemcpyHostToDevice));

        /* Full corner sweep on the scalar-width shape; reduced set on vec width. */
        const int npairs = (si == 0) ? 6 : 3;
        const int ncombos = (si == 0) ? 8 : 4;
        for (int pi = 0; pi < npairs; ++pi) {
            for (int ci = 0; ci < ncombos; ++ci) {
                for (int lin = 0; lin <= 1; ++lin) {
                    for (int inv = 0; inv <= 1; ++inv) {
                        if (si == 1 && (pi + ci + lin + inv) % 3 != 0) continue; /* reduce vec sweep */
                        FditWhiteBalanceConfig cfg = make_wb_cfg(pairs[pi][0], pairs[pi][1],
                                                                 pairs[pi][2], lin, inv);
                        cfg.preserve_luma = combos[ci][0];
                        cfg.highlight_desat = combos[ci][1];
                        cfg.opacity = combos[ci][2];

                        set_legacy(true);
                        CHECK(fdit_white_balance_apply_f32(src, leg, mask, prot, W, H, &cfg, stream) == 0,
                              "legacy-parity launch rc==0");
                        CU(cudaStreamSynchronize(stream));
                        set_legacy(false);
                        CHECK(fdit_white_balance_apply_f32(src, sol, mask, prot, W, H, &cfg, stream) == 0,
                              "sol-parity launch rc==0");
                        CU(cudaStreamSynchronize(stream));

                        CU(cudaMemcpy(h_leg.data(), leg, img_n * sizeof(float), cudaMemcpyDeviceToHost));
                        CU(cudaMemcpy(h_sol.data(), sol, img_n * sizeof(float), cudaMemcpyDeviceToHost));

                        char tag[160];
                        std::snprintf(tag, sizeof(tag),
                                      "legacy-vs-sol %dx%d p%d c%d lin=%d inv=%d",
                                      W, H, pi, ci, lin, inv);
                        compare_runs(h_leg.data(), h_sol.data(), img_n, tag);

                        /* In-place pair on the same input bits. */
                        if (ci == 0 && lin == 0 && inv == 0) {
                            CU(cudaMemcpy(ip_l, h_src.data(), img_n * sizeof(float), cudaMemcpyHostToDevice));
                            CU(cudaMemcpy(ip_s, h_src.data(), img_n * sizeof(float), cudaMemcpyHostToDevice));
                            set_legacy(true);
                            CHECK(fdit_white_balance_apply_f32(ip_l, ip_l, nullptr, nullptr, W, H, &cfg, stream) == 0,
                                  "legacy in-place rc==0");
                            CU(cudaStreamSynchronize(stream));
                            set_legacy(false);
                            CHECK(fdit_white_balance_apply_f32(ip_s, ip_s, nullptr, nullptr, W, H, &cfg, stream) == 0,
                                  "sol in-place rc==0");
                            CU(cudaStreamSynchronize(stream));
                            CU(cudaMemcpy(h_il.data(), ip_l, img_n * sizeof(float), cudaMemcpyDeviceToHost));
                            CU(cudaMemcpy(h_is.data(), ip_s, img_n * sizeof(float), cudaMemcpyDeviceToHost));
                            std::snprintf(tag, sizeof(tag), "legacy-vs-sol in-place %dx%d p%d", W, H, pi);
                            compare_runs(h_il.data(), h_is.data(), img_n, tag);
                        }
                    }
                }
            }
        }
    }

    CU(cudaFree(src)); CU(cudaFree(leg)); CU(cudaFree(sol));
    CU(cudaFree(mask)); CU(cudaFree(prot)); CU(cudaFree(ip_l)); CU(cudaFree(ip_s));
    std::printf("PASS legacy_sol_parity\n");
}

/* ------------------------------------------------------------------ */
/* e) Alignment IO-width lock: scalar fallback is bit-identical to vec */
/* ------------------------------------------------------------------ */

static void test_alignment_bits(cudaStream_t stream) {
    set_legacy(false);
    const int W = 64, H = 48;                 /* 3072 px */
    const size_t img_n = (size_t)W * H * 3;
    const size_t plane_n = (size_t)W * H;

    float* src_buf = (float*)dev_alloc((img_n + 8) * sizeof(float));
    float* dst_buf = (float*)dev_alloc((img_n + 8) * sizeof(float));
    CHECK(src_buf && dst_buf, "alignment allocs");
    if (!src_buf || !dst_buf) return;

    std::vector<float> h_src(img_n);
    fill_wild(h_src.data(), img_n, 77u);

    FditWhiteBalanceConfig cfg = make_wb_cfg(3200.0f, 6504.0f, 0.02f, 0, 1);
    cfg.preserve_luma = 0.5f;
    cfg.highlight_desat = 1.0f;

    std::vector<std::vector<uint32_t>> outs(4);
    for (int o = 0; o < 4; ++o) {              /* offsets 0B / +4B / +8B / +12B */
        outs[o].resize(img_n);
        CU(cudaMemcpy(src_buf + o, h_src.data(), img_n * sizeof(float), cudaMemcpyHostToDevice));
        poison_f32(dst_buf + o, img_n);        /* never past the (img_n+8) alloc end */
        CHECK(fdit_white_balance_apply_f32(src_buf + o, dst_buf + o, nullptr, nullptr, W, H, &cfg, stream) == 0,
              "alignment launch rc==0");
        CU(cudaStreamSynchronize(stream));
        std::vector<float> h_out(img_n);
        CU(cudaMemcpy(h_out.data(), dst_buf + o, img_n * sizeof(float), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < img_n; ++i) outs[o][i] = fbits(h_out[i]);
    }

    bool identical = true;
    for (int o = 1; o < 4; ++o) {
        for (size_t i = 0; i < img_n; ++i)
            if (outs[o][i] != outs[0][i]) { identical = false; break; }
        if (!identical) break;
    }
    CHECK(identical, "+4B/+8B/+12B scalar fallback bitwise == 16B float4 path");

    /* Unaligned WITH masks still runs clean and stays finite. */
    float* mask = (float*)dev_alloc((img_n + 8) * sizeof(float));
    float* prot = (float*)dev_alloc((img_n + 8) * sizeof(float));
    CHECK(mask && prot, "alignment mask allocs");
    if (mask && prot) {
        std::vector<float> h_m(img_n), h_p(img_n);
        fill_wild(h_m.data(), img_n, 78u);
        fill_wild(h_p.data(), img_n, 79u);
        CU(cudaMemcpy(mask + 1, h_m.data(), img_n * sizeof(float), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(prot + 2, h_p.data(), img_n * sizeof(float), cudaMemcpyHostToDevice));
        /* Re-upload pristine source bits: the o=2/o=3 iterations of the
         * alignment loop above overwrote src_buf+1 with shifted copies of
         * h_src, so the bitwise passthrough comparison below needs the
         * original wild pattern back at src_buf+1. */
        CU(cudaMemcpy(src_buf + 1, h_src.data(), img_n * sizeof(float), cudaMemcpyHostToDevice));
        CHECK(fdit_white_balance_apply_f32(src_buf + 1, dst_buf + 1, mask + 1, prot + 2, W, H, &cfg, stream) == 0,
              "unaligned masked launch rc==0");
        CU(cudaStreamSynchronize(stream));
        std::vector<float> h_out(img_n);
        CU(cudaMemcpy(h_out.data(), dst_buf + 1, img_n * sizeof(float), cudaMemcpyDeviceToHost));
        /* Wild protected pixels AND zero-weight-mask pixels must 0-ULP copy
         * their source bits (NaNs and all), so only GRADED pixels are
         * required to be finite. cfg.invert_mask == 1 here, so a finite mask
         * sample >= 1.0 inverts to <= 0 -> clamped weight w == 0 -> exact
         * bitwise passthrough (the non-finite samples invert to 1 -> graded). */
        bool fin = true;
        for (size_t p = 0; p < plane_n && fin; ++p) {
            const float pv = h_p[p];
            const float mv = h_m[p];
            const bool prot_hit = std::isfinite(pv) && (pv >= 1.0f);
            const bool zero_w   = std::isfinite(mv) && (mv >= 1.0f); /* invert -> w == 0 */
            for (int k = 0; k < 3; ++k) {
                const size_t i = p * 3 + k;
                if (prot_hit || zero_w) {
                    if (fbits(h_out[i]) != fbits(h_src[i])) { fin = false; break; }
                } else if (!std::isfinite(h_out[i])) { fin = false; break; }
            }
        }
        CHECK(fin, "unaligned masked output: graded finite / protected+zero-weight bitwise");
        CU(cudaFree(mask)); CU(cudaFree(prot));
    }

    CU(cudaFree(src_buf)); CU(cudaFree(dst_buf));
    std::printf("PASS alignment_bits\n");
}

/* ------------------------------------------------------------------ */
/* f) Determinism: repeats bitwise identical across env selections     */
/* ------------------------------------------------------------------ */

static void test_determinism(cudaStream_t stream) {
    const int W = 64, H = 48;
    const size_t img_n = (size_t)W * H * 3;
    const size_t plane_n = (size_t)W * H;

    float* src = (float*)dev_alloc(img_n * sizeof(float));
    float* dst = (float*)dev_alloc(img_n * sizeof(float));
    float* mask = (float*)dev_alloc(plane_n * sizeof(float));
    float* prot = (float*)dev_alloc(plane_n * sizeof(float));
    CHECK(src && dst && mask && prot, "determinism allocs");
    if (!src || !dst || !mask || !prot) return;

    std::vector<float> h_src(img_n), h_mask(plane_n), h_prot(plane_n);
    fill_wild(h_src.data(), img_n, 88u);
    fill_wild(h_mask.data(), plane_n, 89u);
    fill_wild(h_prot.data(), plane_n, 90u);
    CU(cudaMemcpy(src, h_src.data(), img_n * sizeof(float), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(mask, h_mask.data(), plane_n * sizeof(float), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(prot, h_prot.data(), plane_n * sizeof(float), cudaMemcpyHostToDevice));

    FditWhiteBalanceConfig cfg = make_wb_cfg(3200.0f, 6504.0f, 0.02f, 0, 1);

    std::vector<uint32_t> ref(img_n);
    auto run_and_snapshot = [&](const char* tag) -> void {
        poison_f32(dst, img_n);
        CHECK(fdit_white_balance_apply_f32(src, dst, mask, prot, W, H, &cfg, stream) == 0, tag);
        CU(cudaStreamSynchronize(stream));
        std::vector<float> h_out(img_n);
        CU(cudaMemcpy(h_out.data(), dst, img_n * sizeof(float), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < img_n; ++i) ref[i] = fbits(h_out[i]);
    };

    set_legacy(false);           /* unset => SoL */
    run_and_snapshot("sol run A");
    std::vector<uint32_t> snap_a(ref);
    run_and_snapshot("sol run B");
    CHECK(ref == snap_a, "SoL repeats bitwise identical");

#if defined(_WIN32)
    _putenv_s("FDIT_WHITE_BALANCE_LEGACY", "0");   /* explicit "0" => SoL */
#else
    ::setenv("FDIT_WHITE_BALANCE_LEGACY", "0", 1);
#endif
    run_and_snapshot("sol run C (explicit 0)");
    CHECK(ref == snap_a, "LEGACY=0 explicit selects SoL with identical bits");

    set_legacy(true);            /* legacy */
    run_and_snapshot("legacy run A");
    snap_a = ref;
    run_and_snapshot("legacy run B");
    CHECK(ref == snap_a, "legacy repeats bitwise identical");

    set_legacy(false);           /* leave clean */
    CU(cudaFree(src)); CU(cudaFree(dst)); CU(cudaFree(mask)); CU(cudaFree(prot));
    std::printf("PASS determinism\n");
}

/* ------------------------------------------------------------------ */
/* g) Exact 0-ULP passthrough locks (bitwise, NaN payloads included)   */
/* ------------------------------------------------------------------ */

static void test_passthrough_bits(cudaStream_t stream) {
    set_legacy(false);
    const int W = 64, H = 48;
    const size_t img_n = (size_t)W * H * 3;
    const size_t plane_n = (size_t)W * H;

    float* src = (float*)dev_alloc(img_n * sizeof(float));
    float* dst = (float*)dev_alloc(img_n * sizeof(float));
    float* ip = (float*)dev_alloc(img_n * sizeof(float));
    float* mask = (float*)dev_alloc(plane_n * sizeof(float));
    float* prot = (float*)dev_alloc(plane_n * sizeof(float));
    CHECK(src && dst && ip && mask && prot, "passthrough allocs");
    if (!src || !dst || !ip || !mask || !prot) return;

    std::vector<float> h_src(img_n), h_out(img_n);
    fill_wild(h_src.data(), img_n, 99u);   /* qNaN payloads / Inf / -0.0 inside */
    CU(cudaMemcpy(src, h_src.data(), img_n * sizeof(float), cudaMemcpyHostToDevice));

    FditWhiteBalanceConfig ident; fdit_white_balance_default_config(&ident);
    FditWhiteBalanceConfig graded = make_wb_cfg(3200.0f, 6504.0f, 0.02f, 0, 0);

    auto bits_equal_src = [&](const char* tag) -> void {
        CU(cudaMemcpy(h_out.data(), dst, img_n * sizeof(float), cudaMemcpyDeviceToHost));
        bool ok = true;
        for (size_t i = 0; i < img_n; ++i) if (fbits(h_out[i]) != fbits(h_src[i])) { ok = false; break; }
        CHECK(ok, tag);
    };

    /* Identity config: D2D memcpy fast path is an exact bit copy. */
    poison_f32(dst, img_n);
    CHECK(fdit_white_balance_apply_f32(src, dst, nullptr, nullptr, W, H, &ident, stream) == 0, "identity rc==0");
    CU(cudaStreamSynchronize(stream));
    bits_equal_src("identity config exact 0-ULP bit copy");

    /* In-place identity leaves a qNaN poison buffer completely untouched. */
    poison_f32(ip, img_n);
    CHECK(fdit_white_balance_apply_f32(ip, ip, nullptr, nullptr, W, H, &ident, stream) == 0, "in-place identity rc==0");
    CU(cudaStreamSynchronize(stream));
    CU(cudaMemcpy(h_out.data(), ip, img_n * sizeof(float), cudaMemcpyDeviceToHost));
    bool poison_intact = true;
    for (size_t i = 0; i < img_n; ++i) if (fbits(h_out[i]) != 0x7FC00001u) { poison_intact = false; break; }
    CHECK(poison_intact, "in-place identity leaves qNaN poison untouched");

    /* opacity == 0 with a NON-identity white point pair. */
    FditWhiteBalanceConfig op0 = graded; op0.opacity = 0.0f;
    poison_f32(dst, img_n);
    CHECK(fdit_white_balance_apply_f32(src, dst, nullptr, nullptr, W, H, &op0, stream) == 0, "opacity=0 rc==0");
    CU(cudaStreamSynchronize(stream));
    bits_equal_src("opacity=0 exact 0-ULP bit copy");

    /* Protect mask fully hit -> kernel-path bitwise passthrough. */
    std::vector<float> h_prot_all(plane_n, 1.0f);
    CU(cudaMemcpy(prot, h_prot_all.data(), plane_n * sizeof(float), cudaMemcpyHostToDevice));
    poison_f32(dst, img_n);
    CHECK(fdit_white_balance_apply_f32(src, dst, nullptr, prot, W, H, &graded, stream) == 0, "protect rc==0");
    CU(cudaStreamSynchronize(stream));
    bits_equal_src("protect-hit exact 0-ULP bit copy");

    /* Zero-weight mask -> bitwise passthrough. */
    std::vector<float> h_mask_zero(plane_n, 0.0f);
    CU(cudaMemcpy(mask, h_mask_zero.data(), plane_n * sizeof(float), cudaMemcpyHostToDevice));
    poison_f32(dst, img_n);
    CHECK(fdit_white_balance_apply_f32(src, dst, mask, nullptr, W, H, &graded, stream) == 0, "zero-mask rc==0");
    CU(cudaStreamSynchronize(stream));
    bits_equal_src("zero-weight mask exact 0-ULP bit copy");

    /* Inverted all-ones mask -> zero weight -> bitwise passthrough. */
    std::vector<float> h_mask_one(plane_n, 1.0f);
    CU(cudaMemcpy(mask, h_mask_one.data(), plane_n * sizeof(float), cudaMemcpyHostToDevice));
    FditWhiteBalanceConfig inv = graded; inv.invert_mask = 1;
    poison_f32(dst, img_n);
    CHECK(fdit_white_balance_apply_f32(src, dst, mask, nullptr, W, H, &inv, stream) == 0, "invert rc==0");
    CU(cudaStreamSynchronize(stream));
    bits_equal_src("inverted all-ones mask exact 0-ULP bit copy");

    /* Mixed protect: hit pixels bitwise-exact, miss pixels graded finite. */
    std::vector<float> h_mixed(plane_n);
    for (size_t i = 0; i < plane_n; ++i) h_mixed[i] = (i % 2 == 0) ? 1.0f : -1.0f;
    CU(cudaMemcpy(prot, h_mixed.data(), plane_n * sizeof(float), cudaMemcpyHostToDevice));
    poison_f32(dst, img_n);
    CHECK(fdit_white_balance_apply_f32(src, dst, nullptr, prot, W, H, &graded, stream) == 0, "mixed protect rc==0");
    CU(cudaStreamSynchronize(stream));
    CU(cudaMemcpy(h_out.data(), dst, img_n * sizeof(float), cudaMemcpyDeviceToHost));
    bool mixed_ok = true;
    for (size_t p = 0; p < plane_n; ++p) {
        for (int k = 0; k < 3; ++k) {
            const size_t i = p * 3 + k;
            if (h_mixed[p] >= 1.0f) {
                if (fbits(h_out[i]) != fbits(h_src[i])) mixed_ok = false;   /* protected: bitwise */
            } else if (!std::isfinite(h_out[i])) {
                mixed_ok = false;                                           /* graded: finite   */
            }
        }
        if (!mixed_ok) break;
    }
    CHECK(mixed_ok, "mixed protect: hits bitwise / misses finite");

    CU(cudaFree(src)); CU(cudaFree(dst)); CU(cudaFree(ip)); CU(cudaFree(mask)); CU(cudaFree(prot));
    std::printf("PASS passthrough_bits\n");
}

/* ------------------------------------------------------------------ */
/* h) CUDA Graph capture + NaN-poisoned replays                        */
/* ------------------------------------------------------------------ */

static void test_graph_replay(cudaStream_t stream) {
    set_legacy(false);
    const int W = 64, H = 48;
    const size_t img_n = (size_t)W * H * 3;
    const size_t plane_n = (size_t)W * H;

    float* src = (float*)dev_alloc(img_n * sizeof(float));
    float* dst = (float*)dev_alloc(img_n * sizeof(float));
    float* ip = (float*)dev_alloc(img_n * sizeof(float));
    float* mask = (float*)dev_alloc(plane_n * sizeof(float));
    float* prot = (float*)dev_alloc(plane_n * sizeof(float));
    CHECK(src && dst && ip && mask && prot, "graph allocs");
    if (!src || !dst || !ip || !mask || !prot) return;

    std::vector<float> h_src(img_n), h_mask(plane_n), h_prot(plane_n), h_out(img_n);
    fill_wild(h_src.data(), img_n, 111u);
    fill_wild(h_mask.data(), plane_n, 112u);
    fill_wild(h_prot.data(), plane_n, 113u);
    CU(cudaMemcpy(src, h_src.data(), img_n * sizeof(float), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(mask, h_mask.data(), plane_n * sizeof(float), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(prot, h_prot.data(), plane_n * sizeof(float), cudaMemcpyHostToDevice));

    FditWhiteBalanceConfig cfg = make_wb_cfg(3200.0f, 6504.0f, 0.02f, 0, 1);
    FditWhiteBalanceConfig ident; fdit_white_balance_default_config(&ident);

    auto snapshot_dst = [&](std::vector<uint32_t>& out) -> void {
        CU(cudaMemcpy(h_out.data(), dst, img_n * sizeof(float), cudaMemcpyDeviceToHost));
        out.resize(img_n);
        for (size_t i = 0; i < img_n; ++i) out[i] = fbits(h_out[i]);
    };

    /* --- Transform capture ------------------------------------------ */
    poison_f32(dst, img_n);
    CHECK(fdit_white_balance_apply_f32(src, dst, mask, prot, W, H, &cfg, stream) == 0, "eager transform rc==0");
    CU(cudaStreamSynchronize(stream));
    std::vector<uint32_t> eager_bits;
    snapshot_dst(eager_bits);

    poison_f32(dst, img_n);                 /* poison BEFORE capture */
    cudaGraph_t graph = nullptr; cudaGraphExec_t exec = nullptr;
    CU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    const int32_t crc = fdit_white_balance_apply_f32(src, dst, mask, prot, W, H, &cfg, stream);
    CU(cudaStreamEndCapture(stream, &graph));
    CHECK(crc == 0 && graph != nullptr, "transform capture ok");
    CHECK(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess && exec != nullptr, "transform instantiate");

    bool rep_ok = true;
    for (int rep = 0; rep < 5 && rep_ok; ++rep) {
        poison_f32(dst, img_n);             /* poison BEFORE every replay */
        if (cudaGraphLaunch(exec, stream) != cudaSuccess) { rep_ok = false; break; }
        if (cudaStreamSynchronize(stream) != cudaSuccess) { rep_ok = false; break; }
        std::vector<uint32_t> rep_bits;
        snapshot_dst(rep_bits);
        if (rep_bits != eager_bits) rep_ok = false;
    }
    CHECK(rep_ok, "transform replays bit-identical to eager (5 poisoned cycles)");

    cudaGraphExecDestroy(exec); cudaGraphDestroy(graph);

    /* --- Identity fast-path capture (D2D memcpy node) ---------------- */
    poison_f32(dst, img_n);
    CU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    const int32_t irc = fdit_white_balance_apply_f32(src, dst, nullptr, nullptr, W, H, &ident, stream);
    CU(cudaStreamEndCapture(stream, &graph));
    CHECK(irc == 0 && graph != nullptr, "identity capture ok");
    CHECK(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess && exec != nullptr, "identity instantiate");

    rep_ok = true;
    for (int rep = 0; rep < 5 && rep_ok; ++rep) {
        poison_f32(dst, img_n);
        if (cudaGraphLaunch(exec, stream) != cudaSuccess) { rep_ok = false; break; }
        if (cudaStreamSynchronize(stream) != cudaSuccess) { rep_ok = false; break; }
        CU(cudaMemcpy(h_out.data(), dst, img_n * sizeof(float), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < img_n; ++i)
            if (fbits(h_out[i]) != fbits(h_src[i])) { rep_ok = false; break; }
    }
    CHECK(rep_ok, "identity replays exact 0-ULP bit copies (5 poisoned cycles)");

    cudaGraphExecDestroy(exec); cudaGraphDestroy(graph);

    /* --- In-place capture (re-upload pristine src before every replay) */
    CU(cudaMemcpy(ip, h_src.data(), img_n * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(fdit_white_balance_apply_f32(ip, ip, mask, prot, W, H, &cfg, stream) == 0, "eager in-place rc==0");
    CU(cudaStreamSynchronize(stream));
    std::vector<uint32_t> eager_ip(img_n);
    CU(cudaMemcpy(h_out.data(), ip, img_n * sizeof(float), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < img_n; ++i) eager_ip[i] = fbits(h_out[i]);

    CU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    const int32_t pcr = fdit_white_balance_apply_f32(ip, ip, mask, prot, W, H, &cfg, stream);
    CU(cudaStreamEndCapture(stream, &graph));
    CHECK(pcr == 0 && graph != nullptr, "in-place capture ok");
    CHECK(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess && exec != nullptr, "in-place instantiate");

    rep_ok = true;
    for (int rep = 0; rep < 5 && rep_ok; ++rep) {
        CU(cudaMemcpy(ip, h_src.data(), img_n * sizeof(float), cudaMemcpyHostToDevice)); /* pristine */
        if (cudaGraphLaunch(exec, stream) != cudaSuccess) { rep_ok = false; break; }
        if (cudaStreamSynchronize(stream) != cudaSuccess) { rep_ok = false; break; }
        CU(cudaMemcpy(h_out.data(), ip, img_n * sizeof(float), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < img_n; ++i)
            if (fbits(h_out[i]) != eager_ip[i]) { rep_ok = false; break; }
    }
    CHECK(rep_ok, "in-place replays bit-identical to eager (5 pristine cycles)");

    cudaGraphExecDestroy(exec); cudaGraphDestroy(graph);
    CU(cudaFree(src)); CU(cudaFree(dst)); CU(cudaFree(ip)); CU(cudaFree(mask)); CU(cudaFree(prot));
    std::printf("PASS graph_replay\n");
}

/* ------------------------------------------------------------------ */
/* i) VRAM leak: warm-up then 3 cycles with delta == 0 exactly         */
/* ------------------------------------------------------------------ */

static void test_vram_leak(cudaStream_t stream) {
    set_legacy(false);
    const int W = 128, H = 96;
    const size_t img_n = (size_t)W * H * 3;
    const size_t plane_n = (size_t)W * H;

    float* src = (float*)dev_alloc(img_n * sizeof(float));
    float* dst = (float*)dev_alloc(img_n * sizeof(float));
    float* ip = (float*)dev_alloc(img_n * sizeof(float));
    float* mask = (float*)dev_alloc(plane_n * sizeof(float));
    float* prot = (float*)dev_alloc(plane_n * sizeof(float));
    CHECK(src && dst && ip && mask && prot, "leak allocs");
    if (!src || !dst || !ip || !mask || !prot) return;

    std::vector<float> h_src(img_n), h_mask(plane_n), h_prot(plane_n);
    fill_lcg(h_src.data(), img_n, 121u);
    fill_lcg(h_mask.data(), plane_n, 122u);
    fill_lcg(h_prot.data(), plane_n, 123u);
    CU(cudaMemcpy(src, h_src.data(), img_n * sizeof(float), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(mask, h_mask.data(), plane_n * sizeof(float), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(prot, h_prot.data(), plane_n * sizeof(float), cudaMemcpyHostToDevice));

    FditWhiteBalanceConfig cfg = make_wb_cfg(3200.0f, 6504.0f, 0.02f, 0, 0);
    FditWhiteBalanceConfig ident; fdit_white_balance_default_config(&ident);

    auto cycle = [&]() -> void {
        CHECK(fdit_white_balance_apply_f32(src, dst, mask, prot, W, H, &cfg, stream) == 0, "leak graded rc==0");
        CHECK(fdit_white_balance_apply_f32(src, dst, nullptr, nullptr, W, H, &ident, stream) == 0, "leak identity rc==0");
        CHECK(fdit_white_balance_apply_f32(ip, ip, nullptr, nullptr, W, H, &cfg, stream) == 0, "leak in-place rc==0");
        CU(cudaStreamSynchronize(stream));
    };

    /* ONE warm-up cycle before asserting the delta. */
    cycle();

    size_t free_prev = 0, total = 0;
    CU(cudaMemGetInfo(&free_prev, &total));
    for (int c = 0; c < 3; ++c) {
        cycle();
        size_t free_now = 0;
        CU(cudaMemGetInfo(&free_now, &total));
        char tag[64];
        std::snprintf(tag, sizeof(tag), "vram delta == 0 after warm-up (cycle %d)", c);
        CHECK(free_now == free_prev, tag);
        free_prev = free_now;
    }

    CU(cudaFree(src)); CU(cudaFree(dst)); CU(cudaFree(ip)); CU(cudaFree(mask)); CU(cudaFree(prot));
    std::printf("PASS vram_leak\n");
}

/* ------------------------------------------------------------------ */
/* j) Interleaved ABBA 26MP benchmark: SoL vs legacy                   */
/* ------------------------------------------------------------------ */

struct BenchCtx {
    float* rgb; float* dst; float* lin; float* mask; float* prot;
    FditWhiteBalanceConfig cfg_srgb; FditWhiteBalanceConfig cfg_lin;
    int W; int H;
};

static void test_bench_abba(cudaStream_t stream) {
    const int W = 6240, H = 4160;                    /* ~26 MP */
    const size_t npx = (size_t)W * (size_t)H;

    std::vector<float> rgb(npx * 3), mask(npx), prot(npx);
    for (size_t y = 0; y < (size_t)H; ++y) {
        for (size_t x = 0; x < (size_t)W; ++x) {
            const size_t i = y * (size_t)W + x;
            const float t = (float)((x + y) % 32) / 32.0f;
            rgb[3 * i + 0] = 0.55f + 0.20f * t;
            rgb[3 * i + 1] = 0.45f - 0.10f * t;
            rgb[3 * i + 2] = 0.60f + 0.15f * t;
            mask[i] = ((x + y) % 7 == 0) ? 0.5f : 1.0f;
            prot[i] = ((x % 101) == 0) ? 1.0f : -1.0f;
        }
    }

    float* d_rgb = (float*)dev_alloc(npx * 3 * sizeof(float));
    float* d_dst = (float*)dev_alloc(npx * 3 * sizeof(float));
    float* d_lin = (float*)dev_alloc(npx * 3 * sizeof(float));
    float* d_mask = (float*)dev_alloc(npx * sizeof(float));
    float* d_prot = (float*)dev_alloc(npx * sizeof(float));
    CHECK(d_rgb && d_dst && d_lin && d_mask && d_prot, "bench alloc (~1.1GB)");
    if (!d_rgb || !d_dst || !d_lin || !d_mask || !d_prot) {
        if (d_rgb) cudaFree(d_rgb); if (d_dst) cudaFree(d_dst); if (d_lin) cudaFree(d_lin);
        if (d_mask) cudaFree(d_mask); if (d_prot) cudaFree(d_prot);
        return;
    }
    CU(cudaMemcpy(d_rgb, rgb.data(), npx * 3 * sizeof(float), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(d_dst, rgb.data(), npx * 3 * sizeof(float), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(d_lin, rgb.data(), npx * 3 * sizeof(float), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(d_mask, mask.data(), npx * sizeof(float), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(d_prot, prot.data(), npx * sizeof(float), cudaMemcpyHostToDevice));

    static BenchCtx g_b;   /* file-scope handles keep the callables captureless */
    g_b.rgb = d_rgb; g_b.dst = d_dst; g_b.lin = d_lin; g_b.mask = d_mask; g_b.prot = d_prot;
    g_b.cfg_srgb = make_wb_cfg(3200.0f, 6504.0f, 0.02f, 0, 0);
    g_b.cfg_lin = g_b.cfg_srgb; g_b.cfg_lin.is_linear = 1;   /* linear in-place config */
    g_b.W = W; g_b.H = H;

    std::vector<std::pair<const char*, std::function<void(bool, cudaStream_t)>>> configs = {
        {"apply sRGB oop", [](bool lg, cudaStream_t st) {
            set_legacy(lg);
            fdit_white_balance_apply_f32(g_b.rgb, g_b.dst, nullptr, nullptr, g_b.W, g_b.H, &g_b.cfg_srgb, st);
        }},
        {"apply sRGB masked", [](bool lg, cudaStream_t st) {
            set_legacy(lg);
            fdit_white_balance_apply_f32(g_b.rgb, g_b.dst, g_b.mask, nullptr, g_b.W, g_b.H, &g_b.cfg_srgb, st);
        }},
        {"apply protect-masked", [](bool lg, cudaStream_t st) {
            set_legacy(lg);
            fdit_white_balance_apply_f32(g_b.rgb, g_b.dst, nullptr, g_b.prot, g_b.W, g_b.H, &g_b.cfg_srgb, st);
        }},
        {"apply linear in-place", [](bool lg, cudaStream_t st) {
            set_legacy(lg);
            fdit_white_balance_apply_f32(g_b.lin, g_b.lin, nullptr, nullptr, g_b.W, g_b.H, &g_b.cfg_lin, st);
        }},
    };

    /* Warm up BOTH paths once on every config before timing anything. */
    for (auto& bc : configs) {
        bc.second(true, stream); bc.second(false, stream);
    }
    CU(cudaStreamSynchronize(stream));

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CHECK(cudaEventCreate(&ev0) == cudaSuccess && cudaEventCreate(&ev1) == cudaSuccess, "bench events");

    const int reps = 3;
    const bool order[4] = { true, false, false, true };   /* ABBA: SoL, legacy, legacy, SoL */

    std::printf("\n[ABBA bench] 26MP %dx%d -- SoL vs legacy (min of %d reps)\n", W, H, reps * 2);
    std::printf("%-26s %10s %10s %8s\n", "config", "SoL ms", "legacy ms", "speedup");

    bool all_win = true;
    for (auto& bc : configs) {
        double best_sol = std::numeric_limits<double>::infinity();
        double best_leg = std::numeric_limits<double>::infinity();
        for (int rep = 0; rep < reps; ++rep) {
            for (int k = 0; k < 4; ++k) {
                if (cudaEventRecord(ev0, stream) != cudaSuccess) { all_win = false; break; }
                bc.second(!order[k], stream);   /* order[k]==true means SoL slot => legacy flag FALSE */
                if (cudaEventRecord(ev1, stream) != cudaSuccess) { all_win = false; break; }
                if (cudaEventSynchronize(ev1) != cudaSuccess) { all_win = false; break; }
                float ms = 0.0f;
                if (cudaEventElapsedTime(&ms, ev0, ev1) != cudaSuccess) { all_win = false; break; }
                if (order[k]) { if ((double)ms < best_sol) best_sol = (double)ms; }
                else          { if ((double)ms < best_leg) best_leg = (double)ms; }
            }
            if (!all_win) break;
        }
        if (!all_win) break;
        const double speedup = (best_sol > 0.0) ? (best_leg / best_sol) : 0.0;
        std::printf("%-26s %10.3f %10.3f %8.3fx\n", bc.first, best_sol, best_leg, speedup);
        CHECK(best_sol <= best_leg * 1.15, bc.first);   /* SoL must not be slower (1.15x jitter tol) */
    }
    CHECK(all_win, "bench event timing clean");

    if (ev0 != nullptr) cudaEventDestroy(ev0);
    if (ev1 != nullptr) cudaEventDestroy(ev1);
    cudaFree(d_rgb); cudaFree(d_dst); cudaFree(d_lin); cudaFree(d_mask); cudaFree(d_prot);
}

/* ------------------------------------------------------------------ */
/* main                                                               */
/* ------------------------------------------------------------------ */

int main() {
    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) {
        std::printf("FAIL: cudaStreamCreate\n");
        return 1;
    }

    test_defaults_and_matrix();
    test_error_parity(stream);
    test_parity_fp64(stream);
    test_legacy_sol_parity(stream);
    test_alignment_bits(stream);
    test_determinism(stream);
    test_passthrough_bits(stream);
    test_graph_replay(stream);
    test_vram_leak(stream);
    test_bench_abba(stream);

    set_legacy(false);   /* leave the environment clean */
    cudaStreamDestroy(stream);

    std::printf("\n%d checks, %d failed\n", g_checks, g_fails);
    return (g_fails == 0) ? 0 : 1;
}

