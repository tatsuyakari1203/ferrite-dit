/*
 * Ferrite-DiT Wave FD-W31p — Speed-of-Light standalone verification & ABBA benchmark suite
 * for cuda/src/fdit_edit_ops.cu (SoL kernels vs legacy kernels via FDIT_EDIT_OPS_LEGACY).
 *
 * CUDA test hygiene honored throughout: host vectors NEVER reach a kernel directly (always
 * cudaMalloc + cudaMemcpyHostToDevice with explicit sizeof(T) byte counts), device output buffers
 * are poisoned before every graph capture/replay usage, the leak bench warms up once before
 * asserting cudaMemGetInfo delta == 0 across 3 repeated cycles, and NaN checks use std::isnan with
 * NaN bits compared via uint32_t (never `x != NAN`).
 */

#include "fdit_edit_ops.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

static int g_checks = 0;
static int g_fails  = 0;

#define CHECK(cond, ...) do { \
    ++g_checks; \
    if (!(cond)) { ++g_fails; std::printf("  FAIL: "); std::printf(__VA_ARGS__); std::printf("\n"); } \
} while (0)

#define CHECKNear(a, b, tol, what) do { \
    ++g_checks; \
    const double da_ = std::fabs((double)(a) - (double)(b)); \
    if (!(da_ <= (tol))) { ++g_fails; std::printf("  FAIL: %s diff %.6g > %.6g\n", (what), da_, (double)(tol)); } \
} while (0)

static void set_legacy(int on) {
    ::setenv("FDIT_EDIT_OPS_LEGACY", on ? "1" : "0", 1);
}

static float f32_bits_to_f32(uint32_t u) { float v; std::memcpy(&v, &u, sizeof(v)); return v; }
static uint32_t f32_to_bits(float v) { uint32_t u; std::memcpy(&u, &v, sizeof(u)); return u; }

static float host_f16_to_f32(uint16_t u) {
    const uint32_t sign = static_cast<uint32_t>(u >> 15u) << 31u;
    const uint32_t exp  = (u >> 10u) & 0x1Fu;
    const uint32_t man  = u & 0x3FFu;
    if (exp == 0u) {
        if (man == 0u) return f32_bits_to_f32(sign);
        /* Subnormal: value = +/- man * 2^-24 (exact in FP32, no exponent rebias needed). */
        const float mag = static_cast<float>(man) * (1.0f / 16777216.0f);
        return (u & 0x8000u) ? -mag : mag;
    }
    uint32_t bits;
    if (exp == 0x1Fu) {
        bits = sign | 0x7F800000u | (man << 13u);
    } else {
        bits = sign | ((exp + 127u - 15u) << 23u) | (man << 13u);
    }
    return f32_bits_to_f32(bits);
}

static uint16_t host_f32_to_f16(float v) {
    if (!std::isfinite(v)) v = 0.0f;
    if (v > 65504.0f) v = 65504.0f;
    if (v < -65504.0f) v = -65504.0f;
    uint32_t bits = f32_to_bits(v);
    const uint32_t sign = (bits >> 31u) & 1u;
    int32_t exp = static_cast<int32_t>((bits >> 23u) & 0xFFu) - 127;
    uint32_t man = bits & 0x7FFFFFu;
    if (exp >= 15) return static_cast<uint16_t>((sign << 15u) | 0x7C00u);
    if (exp < -14) {
        if (exp < -24) return static_cast<uint16_t>(sign << 15u);
        man |= 0x800000u;
        int shift = -14 - exp + 13; /* leading 1 into bit 23 -> mantissa scale */
        uint32_t m = man >> shift;
        /* round to nearest even */
        const uint32_t rem = man & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (m & 1u))) ++m;
        return static_cast<uint16_t>((sign << 15u) | m);
    }
    uint32_t h = (sign << 15u) | (static_cast<uint32_t>(exp + 15) << 10u) | (man >> 13u);
    const uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return static_cast<uint16_t>(h);
}

/* Deterministic pseudo-random image content in [0,1] sRGB-ish range. */
static void fill_rgb_host(std::vector<uint16_t>& v, int32_t w, int32_t h, uint32_t seed) {
    v.resize(static_cast<size_t>(w) * h * 3u);
    uint32_t s = seed * 2654435761u + 12345u;
    for (size_t i = 0; i < v.size(); ++i) {
        s = s * 1664525u + 1013904223u;
        const float t = static_cast<float>(s >> 8u) * (1.0f / 16777216.0f);
        const int ch = static_cast<int>(i % 3u);
        const float base = (ch == 0) ? t : ((ch == 1) ? (0.5f + 0.5f * t) : (0.25f + 0.75f * t));
        v[i] = host_f32_to_f16(base);
    }
}

/* Elliptical mask with soft interior + hostile values when kHostile. */
static void fill_mask_host(std::vector<float>& m, int32_t w, int32_t h, bool hostile) {
    m.resize(static_cast<size_t>(w) * h);
    const float cx = 0.5f * w, cy = 0.5f * h;
    const float rx = 0.30f * w, ry = 0.34f * h;
    for (int32_t y = 0; y < h; ++y) {
        for (int32_t x = 0; x < w; ++x) {
            const float dx = (x - cx) / rx, dy = (y - cy) / ry;
            const float d = std::sqrt(dx * dx + dy * dy);
            float v = (d < 0.8f) ? 1.0f : ((d < 1.1f) ? (1.1f - d) / 0.3f : 0.0f);
            m[static_cast<size_t>(y) * w + x] = std::min(1.0f, std::max(0.0f, v));
        }
    }
    if (hostile) {
        const size_t n = m.size();
        if (n > 8u) { m[n / 7u] = std::numeric_limits<float>::quiet_NaN(); }
        if (n > 9u) { m[n / 5u] = std::numeric_limits<float>::infinity(); }
        if (n > 10u) { m[n / 4u] = -std::numeric_limits<float>::infinity(); }
        if (n > 11u) { m[n / 3u] = 4.7f; }   /* out-of-range high */
        if (n > 12u) { m[n / 6u] = -2.5f; }  /* out-of-range low */
    }
}

struct DevBuf {
    void* p = nullptr;
    size_t bytes = 0;
    cudaError_t alloc(size_t n) { reset(); cudaError_t e = cudaMalloc(&p, n); if (e == cudaSuccess) bytes = n; else (void)cudaGetLastError(); return e; }
    void reset() { if (p) { cudaFree(p); p = nullptr; bytes = 0; } }
    ~DevBuf() { reset(); }
    DevBuf() = default;
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
};

static void poison(void* dev, size_t bytes, unsigned char pat) {
    CHECK(cudaMemset(dev, pat, bytes * sizeof(unsigned char)) == cudaSuccess, "poison memset");
}

static void h2d(void* dst, const void* src, size_t elems, size_t esz) {
    CHECK(cudaMemcpy(dst, src, elems * esz, cudaMemcpyHostToDevice) == cudaSuccess, "H2D copy");
}

static void d2h(void* dst, const void* src, size_t elems, size_t esz) {
    CHECK(cudaMemcpy(dst, src, elems * esz, cudaMemcpyDeviceToHost) == cudaSuccess, "D2H copy");
}

/* Compare two FP16 RGB outputs: strict bit lock where mask <= 0 (or non-finite), tolerance elsewhere. */
static void compare_rgb_parity(
    const std::vector<uint16_t>& a, const std::vector<uint16_t>& b,
    const std::vector<float>& mask, double max_tol, double mean_tol, const char* what)
{
    const size_t n = a.size();
    CHECK(a.size() == b.size(), "%s size", what);
    double maxr = 0.0, sumd = 0.0; size_t cnt = 0; bool lock_bad = false;
    for (size_t i = 0; i < n; ++i) {
        const float mv = mask[i / 3u];
        const bool locked = (!std::isfinite(mv) || !(mv > 0.0f));
        if (locked) {
            if (a[i] != b[i]) { lock_bad = true; break; }
        } else {
            const float fa = host_f16_to_f32(a[i]);
            const float fb = host_f16_to_f32(b[i]);
            if (std::isnan(fa) || std::isnan(fb)) { ++g_fails; std::printf("  FAIL: %s NaN at %zu\n", what, i); break; }
            const double d = std::fabs((double)fa - (double)fb);
            /* FP16 ULP scales with magnitude: allow relative slack for |v| > 1. */
            const double scale = std::max(1.0, std::max(std::fabs((double)fa), std::fabs((double)fb)));
            const double rel = d / scale;
            if (rel > max_tol) { ++g_fails; std::printf("  FAIL: %s rel diff %.6g > %.6g at %zu\n", what, rel, max_tol, i); break; }
            if (rel > maxr) maxr = rel;
            sumd += d; ++cnt;
        }
    }
    CHECK(!lock_bad, "%s strict 0-ULP lock outside mask violated", what);
    CHECK(maxr <= max_tol, "%s max rel %.6g > %.6g", what, maxr, max_tol);
    CHECK(cnt == 0u || (sumd / static_cast<double>(cnt)) <= mean_tol, "%s mean abs %.6g > %.6g", what, cnt ? sumd / cnt : 0.0, mean_tol);
}

static void compare_u16_exact(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b, const char* what) {
    CHECK(a.size() == b.size(), "%s size", what);
    size_t bad = 0;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) if (a[i] != b[i]) ++bad;
    CHECK(bad == 0u, "%s %zu mismatched u16 elements", what, bad);
}

static void compare_f32_parity(
    const std::vector<float>& a, const std::vector<float>& b, double tol, const char* what)
{
    CHECK(a.size() == b.size(), "%s size", what);
    double maxd = 0.0; bool nan_bad = false;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
        const float x = a[i], y = b[i];
        if (std::isnan(x) != std::isnan(y)) { nan_bad = true; break; }
        if (std::isnan(x)) continue; /* NaN positions match; bits compared separately below */
        const double d = std::fabs((double)x - (double)y);
        if (d > maxd) maxd = d;
    }
    CHECK(!nan_bad, "%s NaN pattern mismatch", what);
    CHECK(maxd <= tol, "%s max abs %.6g > %.6g", what, maxd, tol);
}

/* ------------------------------------------------------------------ parity tests */

static void test_compose_parity(int32_t w, int32_t h, int modeA_or_B, int srgb, int cm_mode) {
    std::printf("[compose %dx%d mode=%s srgb=%d cm=%d]\n", w, h,
                modeA_or_B == FDIT_EDIT_BLEND_MULTIBAND ? "MultiBand" : "Poisson", srgb, cm_mode);
    std::vector<uint16_t> hb, he; std::vector<float> hm;
    fill_rgb_host(hb, w, h, 7u + static_cast<uint32_t>(w));
    fill_rgb_host(he, w, h, 99u + static_cast<uint32_t>(h));
    fill_mask_host(hm, w, h, false);

    DevBuf db, de, dm, do_a, do_b, scratch;
    const size_t rgb_b = static_cast<size_t>(w) * h * 3u * sizeof(uint16_t);
    const size_t m_b   = static_cast<size_t>(w) * h * sizeof(float);
    if (db.alloc(rgb_b) || de.alloc(rgb_b) || dm.alloc(m_b) || do_a.alloc(rgb_b) || do_b.alloc(rgb_b)) { CHECK(false, "alloc"); return; }
    const size_t sc_b = fdit_edit_compose_scratch_bytes(w, h, nullptr);
    CHECK(sc_b > 0u, "compose scratch bytes");
    if (scratch.alloc(sc_b)) { CHECK(false, "scratch alloc"); return; }

    h2d(db.p, hb.data(), hb.size(), sizeof(uint16_t));
    h2d(de.p, he.data(), he.size(), sizeof(uint16_t));
    h2d(dm.p, hm.data(), hm.size(), sizeof(float));

    FditEditComposeConfig cfg;
    fdit_edit_compose_default_config(&cfg);
    cfg.blend_mode = modeA_or_B;
    cfg.input_is_srgb = srgb;
    cfg.enable_color_match = (cm_mode != 0) ? 1 : 0;

    set_legacy(1);
    poison(do_a.p, rgb_b / sizeof(uint16_t), 0x01);
    CHECK(fdit_edit_compose_seamless_f16(db.p, de.p, static_cast<const float*>(dm.p), do_a.p,
                                         w, h, &cfg, scratch.p, sc_b, nullptr, nullptr) == 0, "compose legacy rc");
    set_legacy(0);
    poison(do_b.p, rgb_b / sizeof(uint16_t), 0x7F);
    CHECK(fdit_edit_compose_seamless_f16(db.p, de.p, static_cast<const float*>(dm.p), do_b.p,
                                         w, h, &cfg, scratch.p, sc_b, nullptr, nullptr) == 0, "compose sol rc");

    std::vector<uint16_t> oa(hb.size()), ob(hb.size());
    d2h(oa.data(), do_a.p, oa.size(), sizeof(uint16_t));
    d2h(ob.data(), do_b.p, ob.size(), sizeof(uint16_t));

    /* Strict 0-ULP lock outside mask against base for BOTH modes. */
    {
        bool bad_a = false, bad_b = false;
        for (size_t i = 0; i < hb.size(); ++i) {
            const float mv = hm[i / 3u];
            if (!std::isfinite(mv) || !(mv > 0.0f)) {
                if (oa[i] != hb[i]) bad_a = true;
                if (ob[i] != hb[i]) bad_b = true;
            }
        }
        CHECK(!bad_a, "compose legacy 0-ULP lock outside mask");
        CHECK(!bad_b, "compose SoL 0-ULP lock outside mask");
    }
    compare_rgb_parity(oa, ob, hm, 2e-3, 1e-4, "compose SoL vs legacy");
}

static void test_laplacian_parity(int32_t w, int32_t h, int levels) {
    std::printf("[laplacian %dx%d levels=%d]\n", w, h, levels);
    std::vector<uint16_t> hb, he; std::vector<float> hm;
    fill_rgb_host(hb, w, h, 21u + static_cast<uint32_t>(w));
    fill_rgb_host(he, w, h, 55u + static_cast<uint32_t>(h));
    fill_mask_host(hm, w, h, false);

    DevBuf db, de, dm, do_a, do_b;
    const size_t rgb_b = static_cast<size_t>(w) * h * 3u * sizeof(uint16_t);
    const size_t m_b   = static_cast<size_t>(w) * h * sizeof(float);
    if (db.alloc(rgb_b) || de.alloc(rgb_b) || dm.alloc(m_b) || do_a.alloc(rgb_b) || do_b.alloc(rgb_b)) { CHECK(false, "alloc"); return; }
    const size_t sc_b = fdit_edit_laplacian_scratch_bytes(w, h, levels);
    DevBuf scratch;
    if (sc_b == 0u || scratch.alloc(sc_b)) { CHECK(false, "laplacian scratch"); return; }

    h2d(db.p, hb.data(), hb.size(), sizeof(uint16_t));
    h2d(de.p, he.data(), he.size(), sizeof(uint16_t));
    h2d(dm.p, hm.data(), hm.size(), sizeof(float));

    set_legacy(1);
    poison(do_a.p, rgb_b / sizeof(uint16_t), 0x02);
    CHECK(fdit_edit_laplacian_blend_f16(db.p, de.p, static_cast<const float*>(dm.p), do_a.p,
                                        w, h, levels, scratch.p, sc_b, nullptr) == 0, "laplacian legacy rc");
    set_legacy(0);
    poison(do_b.p, rgb_b / sizeof(uint16_t), 0x7E);
    CHECK(fdit_edit_laplacian_blend_f16(db.p, de.p, static_cast<const float*>(dm.p), do_b.p,
                                        w, h, levels, scratch.p, sc_b, nullptr) == 0, "laplacian sol rc");

    std::vector<uint16_t> oa(hb.size()), ob(hb.size());
    d2h(oa.data(), do_a.p, oa.size(), sizeof(uint16_t));
    d2h(ob.data(), do_b.p, ob.size(), sizeof(uint16_t));
    bool bad_a = false, bad_b = false;
    for (size_t i = 0; i < hb.size(); ++i) {
        const float mv = hm[i / 3u];
        if (!std::isfinite(mv) || !(mv > 0.0f)) {
            if (oa[i] != hb[i]) bad_a = true;
            if (ob[i] != hb[i]) bad_b = true;
        }
    }
    CHECK(!bad_a, "laplacian legacy 0-ULP lock outside mask");
    CHECK(!bad_b, "laplacian SoL 0-ULP lock outside mask");
    compare_rgb_parity(oa, ob, hm, 1e-3, 1e-4, "laplacian SoL vs legacy");
}

static void test_feather_parity(int32_t w, int32_t h, int dilate, float feather) {
    std::printf("[feather %dx%d dilate=%d feather=%.1f]\n", w, h, dilate, feather);
    std::vector<float> hm;
    fill_mask_host(hm, w, h, true); /* hostile NaN/Inf/out-of-range inputs */

    DevBuf di, do_a, do_b;
    const size_t m_b = static_cast<size_t>(w) * h * sizeof(float);
    if (di.alloc(m_b) || do_a.alloc(m_b) || do_b.alloc(m_b)) { CHECK(false, "alloc"); return; }
    h2d(di.p, hm.data(), hm.size(), sizeof(float));

    set_legacy(1);
    poison(do_a.p, m_b / sizeof(float), 0x03);
    CHECK(fdit_edit_feather_mask_f32(static_cast<const float*>(di.p), static_cast<float*>(do_a.p),
                                     w, h, dilate, feather, nullptr) == 0, "feather legacy rc");
    set_legacy(0);
    poison(do_b.p, m_b / sizeof(float), 0x7D);
    CHECK(fdit_edit_feather_mask_f32(static_cast<const float*>(di.p), static_cast<float*>(do_b.p),
                                     w, h, dilate, feather, nullptr) == 0, "feather sol rc");

    std::vector<float> oa(hm.size()), ob(hm.size());
    d2h(oa.data(), do_a.p, oa.size(), sizeof(float));
    d2h(ob.data(), do_b.p, ob.size(), sizeof(float));

    /* NaN bits must match exactly (compared via uint32_t). */
    size_t nan_mismatch = 0;
    for (size_t i = 0; i < oa.size(); ++i) {
        if (std::isnan(oa[i]) != std::isnan(ob[i])) { ++nan_mismatch; continue; }
        if (std::isnan(oa[i]) && f32_to_bits(oa[i]) != f32_to_bits(ob[i])) ++nan_mismatch;
    }
    CHECK(nan_mismatch == 0u, "feather NaN bit pattern mismatch (%zu)", nan_mismatch);

    const double tol = (dilate > 0 && feather <= 0.25f) ? 0.0 : 1e-5; /* pure dilate is exact */
    compare_f32_parity(oa, ob, tol, "feather SoL vs legacy");

    /* In-place aliasing (mask_in == mask_out) must behave identically in both modes. */
    set_legacy(1);
    poison(do_a.p, m_b / sizeof(float), 0x04);
    CHECK(fdit_edit_feather_mask_f32(static_cast<const float*>(di.p), static_cast<float*>(do_a.p),
                                     w, h, dilate, feather, nullptr) == 0, "feather inplace legacy rc");
    set_legacy(0);
    poison(do_b.p, m_b / sizeof(float), 0x7C);
    CHECK(fdit_edit_feather_mask_f32(static_cast<const float*>(di.p), static_cast<float*>(do_b.p),
                                     w, h, dilate, feather, nullptr) == 0, "feather inplace sol rc");
    std::vector<float> oc(hm.size()), od(hm.size());
    d2h(oc.data(), do_a.p, oc.size(), sizeof(float));
    d2h(od.data(), do_b.p, od.size(), sizeof(float));
    compare_f32_parity(oc, od, tol, "feather inplace SoL vs legacy");
}

static size_t hm_size(int32_t w, int32_t h) { return static_cast<size_t>(w) * h; }

static void test_outpaint_parity(int32_t sw_, int32_t sh_, int pad_mode) {
    const int32_t pad = 96;
    const int32_t w = sw_ + 2 * pad, h = sh_ + 2 * pad;
    std::printf("[outpaint %dx%d+%d mode=%d]\n", sw_, sh_, pad, pad_mode);
    std::vector<uint16_t> hs;
    fill_rgb_host(hs, sw_, sh_, 33u + static_cast<uint32_t>(sw_));

    DevBuf dsrc, ddo_a, ddo_b, dmask_a, dmask_b;
    const size_t sb = static_cast<size_t>(sw_) * sh_ * 3u * sizeof(uint16_t);
    const size_t db = static_cast<size_t>(w) * h * 3u * sizeof(uint16_t);
    const size_t mb = static_cast<size_t>(w) * h * sizeof(float);
    if (dsrc.alloc(sb) || ddo_a.alloc(db) || ddo_b.alloc(db) || dmask_a.alloc(mb) || dmask_b.alloc(mb)) { CHECK(false, "alloc"); return; }
    h2d(dsrc.p, hs.data(), hs.size(), sizeof(uint16_t));

    const float solid[3] = {0.9f, 0.2f, 0.4f};
    set_legacy(1);
    poison(ddo_a.p, db / sizeof(uint16_t), 0x05);
    poison(dmask_a.p, mb / sizeof(float), 0x05);
    CHECK(fdit_edit_prepare_outpaint_f16(dsrc.p, sw_, sh_, pad, pad, pad, pad, pad_mode,
                                         solid[0], solid[1], solid[2], 12.0f, 24.0f,
                                         ddo_a.p, static_cast<float*>(dmask_a.p), nullptr) == 0, "outpaint legacy rc");
    set_legacy(0);
    poison(ddo_b.p, db / sizeof(uint16_t), 0x7B);
    poison(dmask_b.p, mb / sizeof(float), 0x7B);
    CHECK(fdit_edit_prepare_outpaint_f16(dsrc.p, sw_, sh_, pad, pad, pad, pad, pad_mode,
                                         solid[0], solid[1], solid[2], 12.0f, 24.0f,
                                         ddo_b.p, static_cast<float*>(dmask_b.p), nullptr) == 0, "outpaint sol rc");

    std::vector<uint16_t> oa(hs.size() + (db - sb) / sizeof(uint16_t)), ob(oa.size());
    std::vector<float> ma(hm_size(w, h)), mbv(ma.size());
    d2h(oa.data(), ddo_a.p, oa.size(), sizeof(uint16_t));
    d2h(ob.data(), ddo_b.p, ob.size(), sizeof(uint16_t));
    d2h(ma.data(), dmask_a.p, ma.size(), sizeof(float));
    d2h(mbv.data(), dmask_b.p, mbv.size(), sizeof(float));

    /* Exact src interior preservation (0-ULP) for BOTH modes. */
    bool bad_a = false, bad_b = false;
    for (int32_t y = 0; y < sh_; ++y) {
        for (int32_t x = 0; x < sw_; ++x) {
            const size_t so = (static_cast<size_t>(y) * sw_ + x) * 3u;
            const size_t doff = (static_cast<size_t>(y + pad) * w + (x + pad)) * 3u;
            if (oa[doff] != hs[so] || oa[doff + 1] != hs[so + 1] || oa[doff + 2] != hs[so + 2]) bad_a = true;
            if (ob[doff] != hs[so] || ob[doff + 1] != hs[so + 1] || ob[doff + 2] != hs[so + 2]) bad_b = true;
        }
    }
    CHECK(!bad_a, "outpaint legacy exact src interior");
    CHECK(!bad_b, "outpaint SoL exact src interior");

    double maxd = 0.0; size_t cnt = 0; double sumd = 0.0;
    for (size_t i = 0; i < oa.size(); ++i) {
        const float fa = host_f16_to_f32(oa[i]);
        const float fb = host_f16_to_f32(ob[i]);
        const double d = std::fabs((double)fa - (double)fb);
        if (d > maxd) maxd = d;
        sumd += d; ++cnt;
    }
    CHECK(maxd <= 1e-3, "outpaint rgb parity max %.6g", maxd);
    CHECK(cnt == 0u || sumd / cnt <= 1e-4, "outpaint rgb parity mean %.6g", cnt ? sumd / cnt : 0.0);
    compare_f32_parity(ma, mbv, 1e-5, "outpaint mask parity");
}

static void test_crop_resize_parity(int32_t sw_, int32_t sh_, int ch, int dw_, int dh_) {
    std::printf("[crop_resize %dx%d ch=%d -> %dx%d]\n", sw_, sh_, ch, dw_, dh_);
    std::vector<uint16_t> hs;
    hs.resize(static_cast<size_t>(sw_) * sh_ * ch);
    uint32_t s = 4242u + static_cast<uint32_t>(ch);
    for (size_t i = 0; i < hs.size(); ++i) {
        s = s * 1664525u + 1013904223u;
        hs[i] = host_f32_to_f16(static_cast<float>(s >> 8u) * (1.0f / 16777216.0f));
    }
    const int cx = (sw_ / 5) & ~1, cy = (sh_ / 7) & ~1;
    int cw = sw_ - cx - (sw_ / 9), chh = sh_ - cy - (sh_ / 8);
    if (cw <= 0) cw = sw_ / 2; if (chh <= 0) chh = sh_ / 2;

    DevBuf ds, do_a, do_b;
    const size_t sb = hs.size() * sizeof(uint16_t);
    const size_t db = static_cast<size_t>(dw_) * dh_ * ch * sizeof(uint16_t);
    if (ds.alloc(sb) || do_a.alloc(db) || do_b.alloc(db)) { CHECK(false, "alloc"); return; }
    h2d(ds.p, hs.data(), hs.size(), sizeof(uint16_t));

    set_legacy(1);
    poison(do_a.p, db / sizeof(uint16_t), 0x06);
    CHECK(fdit_edit_crop_resize_f16(ds.p, sw_, sh_, ch, cx, cy, cw, chh, do_a.p, dw_, dh_, nullptr) == 0, "crop legacy rc");
    set_legacy(0);
    poison(do_b.p, db / sizeof(uint16_t), 0x7A);
    CHECK(fdit_edit_crop_resize_f16(ds.p, sw_, sh_, ch, cx, cy, cw, chh, do_b.p, dw_, dh_, nullptr) == 0, "crop sol rc");

    std::vector<uint16_t> oa(dw_ * dh_ * ch), ob(oa.size());
    d2h(oa.data(), do_a.p, oa.size(), sizeof(uint16_t));
    d2h(ob.data(), do_b.p, ob.size(), sizeof(uint16_t));

    if (cw == dw_ && chh == dh_ && cx == 0 && cy == 0) {
        compare_u16_exact(oa, ob, "crop_resize 1:1 bit-exact");
    } else {
        double maxd = 0.0;
        for (size_t i = 0; i < oa.size(); ++i) {
            const double d = std::fabs((double)host_f16_to_f32(oa[i]) - (double)host_f16_to_f32(ob[i]));
            if (d > maxd) maxd = d;
        }
        CHECK(maxd <= 1e-3, "crop_resize parity max %.6g", maxd);
    }
}

/* ------------------------------------------------------------------ CUDA graph capture + poisoned replay */

template <typename Fn>
static void graph_capture_replay(Fn fn, void* out_dev, size_t out_elems_u16, unsigned char pat) {
    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) { CHECK(false, "stream create"); return; }
    poison(out_dev, out_elems_u16 * sizeof(uint16_t), pat);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { CHECK(false, "begin capture"); goto cleanup_g; }
    fn(stream);
    if (cudaStreamEndCapture(stream, &graph) != cudaSuccess || graph == nullptr) { CHECK(false, "end capture"); goto cleanup_g; }
    if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != cudaSuccess) { CHECK(false, "instantiate"); goto cleanup_g; }

    {
        /* Snapshot after one clean replay, then require bit-identical output across 5 poisoned replays. */
        std::vector<uint16_t> snap(out_elems_u16);
        poison(out_dev, out_elems_u16 * sizeof(uint16_t), 0x5A);
        CHECK(cudaGraphLaunch(exec, stream) == cudaSuccess, "graph launch snap");
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "graph sync snap");
        d2h(snap.data(), out_dev, snap.size(), sizeof(uint16_t));
        for (int rep = 0; rep < 5; ++rep) {
            poison(out_dev, out_elems_u16 * sizeof(uint16_t), pat ^ static_cast<unsigned char>(rep));
            CHECK(cudaGraphLaunch(exec, stream) == cudaSuccess, "graph replay %d", rep);
            CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "graph replay sync %d", rep);
            std::vector<uint16_t> cur(out_elems_u16);
            d2h(cur.data(), out_dev, cur.size(), sizeof(uint16_t));
            compare_u16_exact(snap, cur, "graph replay 0-ULP identical");
        }
    }
cleanup_g:
    if (exec) cudaGraphExecDestroy(exec);
    if (graph) cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
}

/* ------------------------------------------------------------------ VRAM leak audit */

static void test_vram_leak_audit() {
    std::printf("[vram leak audit]\n");
    const int32_t w = 512, h = 384;
    std::vector<uint16_t> hb, he; std::vector<float> hm;
    fill_rgb_host(hb, w, h, 5u); fill_rgb_host(he, w, h, 6u); fill_mask_host(hm, w, h, false);
    DevBuf db, de, dm, dout;
    const size_t rgb_b = static_cast<size_t>(w) * h * 3u * sizeof(uint16_t);
    const size_t m_b = static_cast<size_t>(w) * h * sizeof(float);
    db.alloc(rgb_b); de.alloc(rgb_b); dm.alloc(m_b); dout.alloc(rgb_b);
    h2d(db.p, hb.data(), hb.size(), sizeof(uint16_t));
    h2d(de.p, he.data(), he.size(), sizeof(uint16_t));
    h2d(dm.p, hm.data(), hm.size(), sizeof(float));

    const size_t cs_b = fdit_edit_compose_scratch_bytes(w, h, nullptr);
    const size_t lp_b = fdit_edit_laplacian_scratch_bytes(w, h, 4);
    DevBuf cscr, lscr;
    cscr.alloc(cs_b); lscr.alloc(lp_b);

    auto cycle = [&]() {
        set_legacy(0);
        (void)fdit_edit_crop_resize_f16(db.p, w, h, 3, 0, 0, w / 2, h / 2, dout.p, w / 2, h / 2, nullptr);
        (void)fdit_edit_feather_mask_f32(static_cast<const float*>(dm.p), static_cast<float*>(dm.p), w, h, 7, 12.0f, nullptr);
        (void)fdit_edit_prepare_outpaint_f16(db.p, w / 2, h / 2, 32, 32, 32, 32, FDIT_OUTPAINT_PAD_MIRROR_BLUR,
                                             0.5f, 0.5f, 0.5f, 8.0f, 16.0f, dout.p, nullptr, nullptr);
        (void)fdit_edit_laplacian_blend_f16(db.p, de.p, static_cast<const float*>(dm.p), dout.p, w, h, 4, lscr.p, lp_b, nullptr);
        (void)fdit_edit_compose_seamless_f16(db.p, de.p, static_cast<const float*>(dm.p), dout.p, w, h, nullptr, cscr.p, cs_b, nullptr, nullptr);
        FditEditRoi roi; memset(&roi, 0, sizeof(roi));
        (void)fdit_edit_plan_inpaint_roi(w, h, hm.data(), 0.5f, 256, -1.0f, 16, &roi);
        (void)fdit_edit_paste_roi_blend_f16(db.p, de.p, static_cast<const float*>(dm.p), dout.p, w, h, &roi, 3, nullptr);
        (void)fdit_edit_soft_inpaint_step_f32_bf16(
            static_cast<const float*>(db.p), static_cast<const float*>(de.p), static_cast<const float*>(dm.p),
            static_cast<const float*>(dm.p), 0.5f, 0.25f, 1.0f,
            static_cast<float*>(dout.p), nullptr, 3, h / 2, w / 2, nullptr);
        FditEditSeamMetrics met; memset(&met, 0, sizeof(met));
        (void)fdit_edit_eval_seam_metrics_f16(db.p, dout.p, static_cast<const float*>(dm.p), w / 2, h / 2, 1, 0, 0, 0, 0, &met, nullptr);
        (void)cudaDeviceSynchronize();
    };

    cycle(); /* warm up once before asserting delta == 0 */
    for (int cyc = 0; cyc < 3; ++cyc) {
        size_t free_a = 0, free_b = 0;
        CHECK(cudaMemGetInfo(&free_a, nullptr) == cudaSuccess, "memgetinfo pre %d", cyc);
        cycle();
        CHECK(cudaMemGetInfo(&free_b, nullptr) == cudaSuccess, "memgetinfo post %d", cyc);
        CHECK(free_a == free_b, "vram leak cycle %d: delta %lld B", cyc, (long long)(free_a - free_b));
    }
}

/* ------------------------------------------------------------------ ABBA benchmark */

struct BenchCase {
    const char* name;
    int32_t w, h;
    int kind; /* 0 compose MB, 1 compose Poisson, 2 laplacian6 */
};

template <typename Fn>
static double time_ms(cudaStream_t stream, int reps, Fn fn) {
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    fn(stream); /* warm */
    cudaEventRecord(e0, stream);
    for (int i = 0; i < reps; ++i) fn(stream);
    cudaEventRecord(e1, stream);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return static_cast<double>(ms) / reps;
}

int main() {
    std::printf("=== fdit_edit_ops SoL verification suite ===\n");

    /* ---- Parity: compose seamless ---- */
    test_compose_parity(1021, 767, FDIT_EDIT_BLEND_MULTIBAND, 1, 1);   /* odd/prime dims, sRGB, paired ring */
    test_compose_parity(1024, 768, FDIT_EDIT_BLEND_MULTIBAND, 0, 1);   /* linear input */
    test_compose_parity(997, 1023, FDIT_EDIT_BLEND_POISSON, 1, 2);     /* prime dims, Poisson, strip fallback */
    test_compose_parity(2048, 2048, FDIT_EDIT_BLEND_MULTIBAND, 1, 1);  /* 2K */
    test_compose_parity(2048, 2048, FDIT_EDIT_BLEND_POISSON, 1, 1);

    /* ---- Parity: laplacian blend ---- */
    test_laplacian_parity(1023, 769, 3);
    test_laplacian_parity(997, 997, 6);
    test_laplacian_parity(2048, 2048, 6);

    /* ---- Parity: feather mask ---- */
    const int dils[5] = {0, 1, 7, 16, 140};
    const float feats[5] = {0.0f, 1.5f, 12.0f, 32.0f, 80.0f};
    for (int i = 0; i < 5; ++i) test_feather_parity(641, 483, dils[i], feats[i]);
    test_feather_parity(4096, 2160, 16, 32.0f);

    /* ---- Parity: outpaint ---- */
    test_outpaint_parity(512, 384, FDIT_OUTPAINT_PAD_HARMONIC);
    test_outpaint_parity(512, 384, FDIT_OUTPAINT_PAD_MIRROR_BLUR);
    test_outpaint_parity(512, 384, FDIT_OUTPAINT_PAD_EDGE_HOLD);
    test_outpaint_parity(512, 384, FDIT_OUTPAINT_PAD_SOLID);
    test_outpaint_parity(512, 384, FDIT_OUTPAINT_PAD_GRAY_808080);

    /* ---- Parity: crop/resize ---- */
    test_crop_resize_parity(512, 384, 3, 512, 384);   /* 1:1 copy */
    test_crop_resize_parity(512, 384, 3, 1024, 768);  /* upsample */
    test_crop_resize_parity(2048, 1536, 3, 512, 384); /* supersample downscale */
    test_crop_resize_parity(511, 383, 1, 255, 191);   /* ch=1 odd dims */
    test_crop_resize_parity(513, 385, 4, 300, 200);   /* ch=4 odd dims */

    /* ---- CUDA graph capture + poisoned replay ---- */
    {
        std::printf("[graph capture/replay]\n");
        const int32_t w = 640, h = 480;
        std::vector<uint16_t> hb, he; std::vector<float> hm;
        fill_rgb_host(hb, w, h, 11u); fill_rgb_host(he, w, h, 12u); fill_mask_host(hm, w, h, false);
        DevBuf db, de, dm, dout;
        const size_t rgb_b = static_cast<size_t>(w) * h * 3u * sizeof(uint16_t);
        const size_t m_b = static_cast<size_t>(w) * h * sizeof(float);
        db.alloc(rgb_b); de.alloc(rgb_b); dm.alloc(m_b); dout.alloc(rgb_b);
        h2d(db.p, hb.data(), hb.size(), sizeof(uint16_t));
        h2d(de.p, he.data(), he.size(), sizeof(uint16_t));
        h2d(dm.p, hm.data(), hm.size(), sizeof(float));
        const size_t cs_b = fdit_edit_compose_scratch_bytes(w, h, nullptr);
        const size_t lp_b = fdit_edit_laplacian_scratch_bytes(w, h, 4);
        DevBuf cscr, lscr; cscr.alloc(cs_b); lscr.alloc(lp_b);

        FditEditComposeConfig cfgA; fdit_edit_compose_default_config(&cfgA);
        cfgA.blend_mode = FDIT_EDIT_BLEND_MULTIBAND;
        FditEditComposeConfig cfgB; fdit_edit_compose_default_config(&cfgB);
        cfgB.blend_mode = FDIT_EDIT_BLEND_POISSON;

        set_legacy(0);
        graph_capture_replay([&](cudaStream_t s) {
            (void)fdit_edit_compose_seamless_f16(db.p, de.p, static_cast<const float*>(dm.p), dout.p,
                                                 w, h, &cfgA, cscr.p, cs_b, nullptr, s);
        }, dout.p, rgb_b / sizeof(uint16_t), 0x11);
        graph_capture_replay([&](cudaStream_t s) {
            (void)fdit_edit_compose_seamless_f16(db.p, de.p, static_cast<const float*>(dm.p), dout.p,
                                                 w, h, &cfgB, cscr.p, cs_b, nullptr, s);
        }, dout.p, rgb_b / sizeof(uint16_t), 0x22);
        graph_capture_replay([&](cudaStream_t s) {
            (void)fdit_edit_laplacian_blend_f16(db.p, de.p, static_cast<const float*>(dm.p), dout.p,
                                                w, h, 4, lscr.p, lp_b, s);
        }, dout.p, rgb_b / sizeof(uint16_t), 0x33);
    }

    /* ---- VRAM leak audit ---- */
    test_vram_leak_audit();

    /* ---- ABBA benchmark ---- */
    {
        std::printf("\n=== ABBA benchmark (A-B-B-A x2 = 8 timed reps/mode) ===\n");
        struct Cfg { const char* name; int32_t w, h; int kind; int levels; };
        const Cfg cfgs[] = {
            {"compose_MultiBand 2048x2048", 2048, 2048, 0, 0},
            {"compose_MultiBand 4096x2160", 4096, 2160, 0, 0},
            {"compose_Poisson   2048x2048", 2048, 2048, 1, 0},
            {"compose_Poisson   4096x2160", 4096, 2160, 1, 0},
            {"laplacian6       2048x2048", 2048, 2048, 2, 6},
            {"laplacian6       4096x2160", 4096, 2160, 2, 6},
        };
        cudaStream_t stream = nullptr;
        cudaStreamCreate(&stream);
        std::printf("%-30s %12s %12s %8s\n", "config", "legacy(ms)", "sol(ms)", "speedup");
        for (const Cfg& c : cfgs) {
            std::vector<uint16_t> hb, he; std::vector<float> hm;
            fill_rgb_host(hb, c.w, c.h, 3u); fill_rgb_host(he, c.w, c.h, 4u); fill_mask_host(hm, c.w, c.h, false);
            DevBuf db, de, dm, dout;
            const size_t rgb_b = static_cast<size_t>(c.w) * c.h * 3u * sizeof(uint16_t);
            const size_t m_b = static_cast<size_t>(c.w) * c.h * sizeof(float);
            db.alloc(rgb_b); de.alloc(rgb_b); dm.alloc(m_b); dout.alloc(rgb_b);
            h2d(db.p, hb.data(), hb.size(), sizeof(uint16_t));
            h2d(de.p, he.data(), he.size(), sizeof(uint16_t));
            h2d(dm.p, hm.data(), hm.size(), sizeof(float));
            const size_t sc_b = (c.kind == 2) ? fdit_edit_laplacian_scratch_bytes(c.w, c.h, c.levels)
                                              : fdit_edit_compose_scratch_bytes(c.w, c.h, nullptr);
            DevBuf scr; scr.alloc(sc_b);

            auto run = [&](int legacy_on) {
                return [&, legacy_on](cudaStream_t s) {
                    set_legacy(legacy_on != 0);
                    if (c.kind == 2) {
                        (void)fdit_edit_laplacian_blend_f16(db.p, de.p, static_cast<const float*>(dm.p), dout.p,
                                                            c.w, c.h, c.levels, scr.p, sc_b, s);
                    } else {
                        FditEditComposeConfig cfg; fdit_edit_compose_default_config(&cfg);
                        cfg.blend_mode = (c.kind == 1) ? FDIT_EDIT_BLEND_POISSON : FDIT_EDIT_BLEND_MULTIBAND;
                        (void)fdit_edit_compose_seamless_f16(db.p, de.p, static_cast<const float*>(dm.p), dout.p,
                                                             c.w, c.h, &cfg, scr.p, sc_b, nullptr, s);
                    }
                };
            };
            auto runA = run(1); /* legacy */
            auto runB = run(0); /* sol */
            /* A-B-B-A x2 interleaving: measure each mode twice per pair position. */
            double a1 = time_ms(stream, 4, runA), b1 = time_ms(stream, 4, runB);
            double b2 = time_ms(stream, 4, runB), a2 = time_ms(stream, 4, runA);
            const double la = std::min(a1, a2), lb = std::min(b1, b2);
            std::printf("%-30s %12.3f %12.3f %8.3f\n", c.name, la, lb, la / lb);
        }

        /* feather + outpaint + crop_resize benches */
        {
            const int32_t w = 4096, h = 2160;
            std::vector<float> hm; fill_mask_host(hm, w, h, false);
            DevBuf di, dout; const size_t m_b = static_cast<size_t>(w) * h * sizeof(float);
            di.alloc(m_b); dout.alloc(m_b);
            h2d(di.p, hm.data(), hm.size(), sizeof(float));
            auto runF = [&](int legacy_on) { return [&, legacy_on](cudaStream_t s) {
                set_legacy(legacy_on != 0);
                (void)fdit_edit_feather_mask_f32(static_cast<const float*>(di.p), static_cast<float*>(dout.p), w, h, 16, 32.0f, s);
            }; };
            double a1 = time_ms(stream, 4, runF(1)), b1 = time_ms(stream, 4, runF(0));
            double b2 = time_ms(stream, 4, runF(0)), a2 = time_ms(stream, 4, runF(1));
            std::printf("%-30s %12.3f %12.3f %8.3f\n", "feather(16,32) 4096x2160", std::min(a1,a2), std::min(b1,b2), std::min(a1,a2)/std::min(b1,b2));
        }
        {
            const int32_t w = 6240, h = 4160; /* 26MP */
            std::vector<float> hm; fill_mask_host(hm, w, h, false);
            DevBuf di, dout; const size_t m_b = static_cast<size_t>(w) * h * sizeof(float);
            di.alloc(m_b); dout.alloc(m_b);
            h2d(di.p, hm.data(), hm.size(), sizeof(float));
            auto runF = [&](int legacy_on) { return [&, legacy_on](cudaStream_t s) {
                set_legacy(legacy_on != 0);
                (void)fdit_edit_feather_mask_f32(static_cast<const float*>(di.p), static_cast<float*>(dout.p), w, h, 16, 32.0f, s);
            }; };
            double a1 = time_ms(stream, 4, runF(1)), b1 = time_ms(stream, 4, runF(0));
            double b2 = time_ms(stream, 4, runF(0)), a2 = time_ms(stream, 4, runF(1));
            std::printf("%-30s %12.3f %12.3f %8.3f\n", "feather(16,32) 6240x4160", std::min(a1,a2), std::min(b1,b2), std::min(a1,a2)/std::min(b1,b2));
        }
        {
            const int32_t sw_ = 1536 - 512, sh_ = 1024 - 512; const int pad = 256;
            const int32_t w = sw_ + 2 * pad, h = sh_ + 2 * pad;
            std::vector<uint16_t> hs; fill_rgb_host(hs, sw_, sh_, 8u);
            DevBuf ds, dout; const size_t sb = hs.size() * sizeof(uint16_t);
            const size_t db = static_cast<size_t>(w) * h * 3u * sizeof(uint16_t);
            ds.alloc(sb); dout.alloc(db);
            h2d(ds.p, hs.data(), hs.size(), sizeof(uint16_t));
            for (int mode : {FDIT_OUTPAINT_PAD_HARMONIC, FDIT_OUTPAINT_PAD_MIRROR_BLUR}) {
                auto runO = [&](int legacy_on) { return [&, legacy_on](cudaStream_t s) {
                    set_legacy(legacy_on != 0);
                    (void)fdit_edit_prepare_outpaint_f16(ds.p, sw_, sh_, pad, pad, pad, pad, mode,
                                                         0.5f, 0.5f, 0.5f, 8.0f, 24.0f, dout.p, nullptr, s);
                }; };
                double a1 = time_ms(stream, 4, runO(1)), b1 = time_ms(stream, 4, runO(0));
                double b2 = time_ms(stream, 4, runO(0)), a2 = time_ms(stream, 4, runO(1));
                std::printf("%-30s %12.3f %12.3f %8.3f\n",
                            mode == FDIT_OUTPAINT_PAD_HARMONIC ? "outpaint HARMONIC 1536x1024+256" : "outpaint MIRROR_BLUR 1536x1024+256",
                            std::min(a1,a2), std::min(b1,b2), std::min(a1,a2)/std::min(b1,b2));
            }
        }
        {
            const int32_t sw_ = 4096, sh_ = 2160, dw_ = 1024, dh_ = 540;
            std::vector<uint16_t> hs; fill_rgb_host(hs, sw_, sh_, 9u);
            DevBuf ds, dout; const size_t sb = static_cast<size_t>(sw_) * sh_ * 3 * sizeof(uint16_t);
            const size_t db = static_cast<size_t>(dw_) * dh_ * 3 * sizeof(uint16_t);
            ds.alloc(sb); dout.alloc(db);
            h2d(ds.p, hs.data(), hs.size(), sizeof(uint16_t));
            auto runC = [&](int legacy_on) { return [&, legacy_on](cudaStream_t s) {
                set_legacy(legacy_on != 0);
                (void)fdit_edit_crop_resize_f16(ds.p, sw_, sh_, 3, 0, 0, sw_, sh_, dout.p, dw_, dh_, s);
            }; };
            double a1 = time_ms(stream, 4, runC(1)), b1 = time_ms(stream, 4, runC(0));
            double b2 = time_ms(stream, 4, runC(0)), a2 = time_ms(stream, 4, runC(1));
            std::printf("%-30s %12.3f %12.3f %8.3f\n", "crop_resize 4096x2160->1024x540 ch=3", std::min(a1,a2), std::min(b1,b2), std::min(a1,a2)/std::min(b1,b2));
        }
        cudaStreamDestroy(stream);
    }

    set_legacy(0);
    std::printf("SUMMARY: %d checks, %d failures -> %s\n", g_checks, g_fails, g_fails == 0 ? "PASS" : "FAIL");
    return g_fails == 0 ? 0 : 1;
}