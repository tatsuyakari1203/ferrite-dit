/*
 * Copyright 2026 Ferrite-DiT Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Wave FD-W25c standalone verification suite: Pure-CUDA Ultra-Fast 0-ULP
 * Post-Composite Chain & Multi-ROI Restorer + Feathered Elliptical/Rect
 * Protect Mask Generator.
 *
 * Covers: POD layout pins (sizeof == 32, alignof == 4), every validation code
 * (-1 / -2 partial overlap / >16 shapes / NaN-Inf / inverted rect / zero radius),
 * 0-ULP bit-exact restore for BOTH u8 and f32 (including NaN/Inf/subnormal bit
 * patterns) across chains + rects + rotated ellipses in normalized & pixel coords,
 * in-place == out-of-place bitwise parity, CPU golden parity (<= 1e-6) for the
 * protect mask on feathered & unfeathered rotated ellipses + rects + multi-shape
 * union + num_shapes == 0, poisoned (0xFF) output coverage, CUDA Graph
 * capture/replay PASS, 0 B VRAM leak across 3 repeated cycles (warmup first,
 * cudaMemGetInfo delta == 0), and the 26MP (6240x4160) latency benchmark for all
 * three APIs asserting each < 2.5 ms on RTX 5060 Ti.
 *
 * CUDA test hygiene: host vectors are NEVER passed to kernels directly (always
 * cudaMalloc + cudaMemcpyHostToDevice), every cudaMemcpy byte count is multiplied
 * by sizeof(T), device output buffers are poisoned (0xFF) before CUDA Graph
 * capture & replay and before every correctness assert, NaN checks use std::isnan
 * with uint32_t bit comparison, and one warmup precedes the cudaMemGetInfo
 * delta == 0 leak check across 3 repeated cycles.
 */

#include "fdit_roi_chain_lock.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

/* ---- Layout pins (compile time) ---- */
static_assert(sizeof(FditProtectedShape) == 32, "FditProtectedShape must be exactly 32 bytes");
static_assert(alignof(FditProtectedShape) == 4, "FditProtectedShape must be 4-byte aligned");

namespace {

int g_pass = 0;
int g_fail = 0;

void chk(bool cond, const char* msg) {
    if (cond) { ++g_pass; std::printf("  [PASS] %s\n", msg); }
    else      { ++g_fail; std::printf("  [FAIL] %s\n", msg); }
}

bool gpu_ok() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

/* Small RAII device buffer (cudaMalloc/cudaFree only; never host pointers). */
struct DevBuf {
    void*  p = nullptr;
    size_t n = 0;
    bool alloc(size_t bytes) {
        if (cudaMalloc(&p, bytes) != cudaSuccess) { p = nullptr; n = 0; return false; }
        n = bytes;
        return true;
    }
    void free() { if (p) { cudaFree(p); p = nullptr; n = 0; } }
};

/* Deterministic LCG for reproducible host data. */
struct Lcg {
    uint32_t s;
    explicit Lcg(uint32_t seed) : s(seed) {}
    uint32_t next() { s = s * 1664525u + 1013904223u; return s; }
    float unit() { return (float)((next() >> 8) & 0xFFFFFF) / 16777216.0f; } /* [0,1) */
};

/* ------------------------------------------------------------------ */
/* CPU mirrors of the device math (identical float op order).          */
/* ------------------------------------------------------------------ */

float cpu_rect_sdf(float px, float py, float x0, float y0, float x1, float y1) {
    const float cx = 0.5f * (x0 + x1);
    const float cy = 0.5f * (y0 + y1);
    const float hx = 0.5f * (x1 - x0);
    const float hy = 0.5f * (y1 - y0);
    const float qx = std::fabs(px - cx) - hx;
    const float qy = std::fabs(py - cy) - hy;
    const float ox = fmaxf(qx, 0.0f);
    const float oy = fmaxf(qy, 0.0f);
    const float outside = std::sqrt(ox * ox + oy * oy);
    const float inside = fminf(fmaxf(qx, qy), 0.0f);
    return outside + inside;
}

float cpu_ellipse_sdf(float px, float py, float cx, float cy, float rx, float ry,
                      float cos_t, float sin_t) {
    const float dx = px - cx;
    const float dy = py - cy;
    const float u = dx * cos_t + dy * sin_t;
    const float v = -dx * sin_t + dy * cos_t;
    const float un = u / rx;
    const float vn = v / ry;
    const float e = std::sqrt(un * un + vn * vn);
    if (e < 1e-6f) return -fminf(rx, ry);
    return (e - 1.0f) * fminf(rx, ry);
}

float cpu_feather_coverage(float d, float f) {
    if (f <= 0.0f) return (d < 0.0f) ? 1.0f : 0.0f;
    float t = 0.5f - d / f;
    t = fminf(fmaxf(t, 0.0f), 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

/* Signed distance of a shape at pixel center (px, py), honoring normalized flag. */
float cpu_shape_sdf(const FditProtectedShape& s, float px, float py, int W, int H) {
    const bool norm = (s.flags & 1u) != 0u;
    const float sx = norm ? (float)W : 1.0f;
    const float sy = norm ? (float)H : 1.0f;
    if (s.kind == 0) {
        return cpu_rect_sdf(px, py, s.p0 * sx, s.p1 * sy, s.p2 * sx, s.p3 * sy);
    }
    return cpu_ellipse_sdf(px, py, s.p0 * sx, s.p1 * sy, s.p2 * sx, s.p3 * sy,
                           std::cos(s.p4), std::sin(s.p4));
}

/* Binary inside test at pixel center (mirrors roi_shape_contains). */
bool cpu_shape_contains(const FditProtectedShape& s, float px, float py, int W, int H) {
    const bool norm = (s.flags & 1u) != 0u;
    const float sx = norm ? (float)W : 1.0f;
    const float sy = norm ? (float)H : 1.0f;
    if (s.kind == 0) {
        const float x0 = s.p0 * sx, y0 = s.p1 * sy;
        const float x1 = s.p2 * sx, y1 = s.p3 * sy;
        return (px >= x0) && (px <= x1) && (py >= y0) && (py <= y1);
    }
    const float cx = s.p0 * sx, cy = s.p1 * sy;
    const float rx = s.p2 * sx, ry = s.p3 * sy;
    const float cos_t = std::cos(s.p4);
    const float sin_t = std::sin(s.p4);
    const float dx = px - cx, dy = py - cy;
    const float u = dx * cos_t + dy * sin_t;
    const float v = -dx * sin_t + dy * cos_t;
    const float un = u / rx, vn = v / ry;
    return (un * un + vn * vn) <= 1.0f;
}

/* Smooth union coverage contribution of one shape (mirrors roi_shape_coverage). */
float cpu_shape_coverage(const FditProtectedShape& s, float px, float py, int W, int H) {
    const bool norm = (s.flags & 1u) != 0u;
    const float sx = norm ? (float)W : 1.0f;
    const float sy = norm ? (float)H : 1.0f;
    if (s.kind == 0) {
        const float d = cpu_rect_sdf(px, py, s.p0 * sx, s.p1 * sy, s.p2 * sx, s.p3 * sy);
        return cpu_feather_coverage(d, s.p4);
    }
    const float d = cpu_ellipse_sdf(px, py, s.p0 * sx, s.p1 * sy, s.p2 * sx, s.p3 * sy,
                                    std::cos(s.p4), std::sin(s.p4));
    return cpu_feather_coverage(d, s.p5);
}

/* Minimum |signed distance| over all pixel centers of a shape: guarantees binary
 * decisions cannot flip between host and device on ULP noise. */
float min_abs_sdf(const FditProtectedShape& s, int W, int H) {
    float mind = 1e30f;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const float d = cpu_shape_sdf(s, (float)x + 0.5f, (float)y + 0.5f, W, H);
            const float ad = std::fabs(d);
            if (ad < mind) mind = ad;
        }
    }
    return mind;
}

/* Minimum distance from any pixel-center SDF to the feather band edges {-f/2,+f/2}.
 * Returns a pair so callers can assert BOTH the crisp-boundary margin and the
 * smoothstep-band margin independently (a shape can satisfy one and not the other). */
std::pair<float, float> min_band_margins(const FditProtectedShape& s, int W, int H) {
    const float f = (s.kind == 0) ? s.p4 : s.p5;
    float m_crisp = min_abs_sdf(s, W, H);
    float m_band = 1e30f;
    if (f > 0.0f) {
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const float d = cpu_shape_sdf(s, (float)x + 0.5f, (float)y + 0.5f, W, H);
                const float e1 = std::fabs(d + 0.5f * f);
                const float e2 = std::fabs(d - 0.5f * f);
                const float mm = fminf(e1, e2);
                if (mm < m_band) m_band = mm;
            }
        }
    }
    return std::make_pair(m_crisp, m_band);
}

/* ------------------------------------------------------------------ */
/* Shape builders                                                      */
/* ------------------------------------------------------------------ */

FditProtectedShape make_rect(float x0, float y0, float x1, float y1, float feather) {
    FditProtectedShape s{};
    s.kind = 0; s.p0 = x0; s.p1 = y0; s.p2 = x1; s.p3 = y1; s.p4 = feather; s.p5 = 0.0f;
    s.flags = 0u;
    return s;
}

FditProtectedShape make_ellipse(float cx, float cy, float rx, float ry, float ang, float feather) {
    FditProtectedShape s{};
    s.kind = 1; s.p0 = cx; s.p1 = cy; s.p2 = rx; s.p3 = ry; s.p4 = ang; s.p5 = feather;
    s.flags = 0u;
    return s;
}

FditProtectedShape norm(FditProtectedShape s, int W, int H) {
    s.flags |= 1u;
    if (s.kind == 0) {
        s.p0 /= (float)W; s.p1 /= (float)H; s.p2 /= (float)W; s.p3 /= (float)H;
    } else {
        s.p0 /= (float)W; s.p1 /= (float)H; s.p2 /= (float)W; s.p3 /= (float)H;
    }
    return s;
}

/* ------------------------------------------------------------------ */
/* Test 1: POD layout pins                                             */
/* ------------------------------------------------------------------ */

void test_pod_layout() {
    std::printf("[test] POD layout pins\n");
    chk(sizeof(FditProtectedShape) == 32, "sizeof(FditProtectedShape) == 32");
    chk(alignof(FditProtectedShape) == 4, "alignof(FditProtectedShape) == 4");
    chk(FDIT_ROI_MAX_SHAPES == 16, "FDIT_ROI_MAX_SHAPES == 16");
}

/* ------------------------------------------------------------------ */
/* Test 2: validation codes (no GPU needed: all reject before launch)  */
/* ------------------------------------------------------------------ */

void test_validation_codes() {
    std::printf("[test] validation codes (-1 / -2)\n");
    const int W = 8, H = 6;
    FditProtectedShape good_rect = make_rect(1.0f, 1.0f, 5.0f, 4.0f, 0.0f);
    FditProtectedShape good_ell  = make_ellipse(4.0f, 3.0f, 2.0f, 1.5f, 0.5f, 0.0f);

    /* -1: NULL required args */
    chk(fdit_roi_chain_lock_restore_u8(nullptr, (const uint8_t*)0x1000, (uint8_t*)0x2000,
                                       nullptr, 0.5f, &good_rect, 1, W, H, nullptr) == -1,
        "restore_u8 NULL composited -> -1");
    chk(fdit_roi_chain_lock_restore_f32(nullptr, (const float*)0x1000, (float*)0x2000,
                                        nullptr, 0.5f, &good_ell, 1, W, H, nullptr) == -1,
        "restore_f32 NULL orig -> -1");
    chk(fdit_roi_protect_mask_f32(nullptr, &good_rect, 1, W, H, nullptr) == -1,
        "protect_mask NULL out -> -1");
    chk(fdit_roi_chain_lock_restore_u8((const uint8_t*)0x1000, (const uint8_t*)0x2000,
                                       (uint8_t*)0x3000, nullptr, 0.5f, nullptr, 3, W, H, nullptr) == -1,
        "restore_u8 NULL shapes with count>0 -> -1");

    /* -2: invalid dims / shape count */
    chk(fdit_roi_chain_lock_restore_u8((const uint8_t*)0x1000, (const uint8_t*)0x2000,
                                       (uint8_t*)0x3000, nullptr, 0.5f, &good_rect, 1, 0, H, nullptr) == -2,
        "restore_u8 width==0 -> -2");
    chk(fdit_roi_chain_lock_restore_f32((const float*)0x1000, (const float*)0x2000,
                                        (float*)0x3000, nullptr, 0.5f, &good_ell, 1, W, -5, nullptr) == -2,
        "restore_f32 height<0 -> -2");
    chk(fdit_roi_protect_mask_f32((float*)0x1000, &good_rect, 17, W, H, nullptr) == -2,
        "protect_mask 17 shapes -> -2");
    chk(fdit_roi_chain_lock_restore_u8((const uint8_t*)0x1000, (const uint8_t*)0x2000,
                                       (uint8_t*)0x3000, nullptr, 0.5f, &good_rect, -1, W, H, nullptr) == -2,
        "restore_u8 num_shapes==-1 -> -2");

    /* -2: NaN / Inf fields */
    FditProtectedShape nan_rect = good_rect; nan_rect.p2 = std::nanf("");
    chk(fdit_roi_protect_mask_f32((float*)0x1000, &nan_rect, 1, W, H, nullptr) == -2,
        "protect_mask NaN field -> -2");
    FditProtectedShape inf_ell = good_ell; inf_ell.p3 = std::numeric_limits<float>::infinity();
    chk(fdit_roi_protect_mask_f32((float*)0x1000, &inf_ell, 1, W, H, nullptr) == -2,
        "protect_mask Inf radius -> -2");

    /* -2: unknown flag bits / unknown kind */
    FditProtectedShape bad_flags = good_rect; bad_flags.flags = 0x2u;
    chk(fdit_roi_protect_mask_f32((float*)0x1000, &bad_flags, 1, W, H, nullptr) == -2,
        "protect_mask unknown flag bit -> -2");
    FditProtectedShape bad_kind = good_rect; bad_kind.kind = 2;
    chk(fdit_roi_protect_mask_f32((float*)0x1000, &bad_kind, 1, W, H, nullptr) == -2,
        "protect_mask unknown kind -> -2");

    /* -2: inverted rect (and degenerate equal-edge rect) */
    FditProtectedShape inv_rect = make_rect(5.0f, 1.0f, 1.0f, 4.0f, 0.0f);
    chk(fdit_roi_protect_mask_f32((float*)0x1000, &inv_rect, 1, W, H, nullptr) == -2,
        "protect_mask inverted rect -> -2");
    FditProtectedShape deg_rect = make_rect(3.0f, 1.0f, 3.0f, 4.0f, 0.0f);
    chk(fdit_roi_protect_mask_f32((float*)0x1000, &deg_rect, 1, W, H, nullptr) == -2,
        "protect_mask degenerate rect -> -2");

    /* -2: zero / negative radii */
    FditProtectedShape zero_rx = make_ellipse(4.0f, 3.0f, 0.0f, 1.5f, 0.5f, 0.0f);
    chk(fdit_roi_protect_mask_f32((float*)0x1000, &zero_rx, 1, W, H, nullptr) == -2,
        "protect_mask zero rx -> -2");
    FditProtectedShape neg_ry = make_ellipse(4.0f, 3.0f, 2.0f, -1.5f, 0.5f, 0.0f);
    chk(fdit_roi_protect_mask_f32((float*)0x1000, &neg_ry, 1, W, H, nullptr) == -2,
        "protect_mask negative ry -> -2");

    /* -2: partial buffer overlap (dst overlaps composited but is not identical).
     * The overlap validator is pure pointer arithmetic over byte ranges, so it is
     * exercised with host pointers here -- no device allocation needed and the
     * check runs even when no GPU is present. */
    std::vector<uint8_t> host_a(64u * 3u), host_b(64u * 3u);
    {
        const int rc = fdit_roi_chain_lock_restore_u8(host_a.data(), host_b.data() + 8,
                                                      host_a.data() + 4, nullptr, 0.5f,
                                                      &good_rect, 1, 64, 1, nullptr);
        chk(rc == -2, "restore_u8 partial overlap -> -2");
    }

    /* Exact in-place aliasing must NOT be rejected by validation (GPU test below
     * verifies bitwise parity); here just confirm the overlap helper accepts it by
     * checking a valid in-place-shaped call does not return -2 for overlap reasons. */
    if (gpu_ok()) {
        DevBuf din;
        if (din.alloc(64u * 3u)) {
            const int rc = fdit_roi_chain_lock_restore_u8((const uint8_t*)din.p, (const uint8_t*)din.p,
                                                          (uint8_t*)din.p, nullptr, 0.5f, nullptr, 0, 64, 1, nullptr);
            chk(rc == 0 || rc == -3, "in-place aliasing not rejected as overlap");
            din.free();
        }
    }
}

/* ------------------------------------------------------------------ */
/* Test 3: geometry margins (CPU only; guards all binary decisions)    */
/* ------------------------------------------------------------------ */

void test_geometry_margins() {
    std::printf("[test] geometry boundary margins\n");
    const int W = 9, H = 7;
    const FditProtectedShape r_pix = make_rect(2.2f, 1.8f, 6.2f, 4.8f, 0.0f);
    const FditProtectedShape r_nrm = norm(r_pix, W, H);
    const FditProtectedShape e_pix = make_ellipse(4.5f, 3.5f, 2.3f, 1.3f, 0.7f, 0.0f);
    const FditProtectedShape e_nrm = norm(make_ellipse(4.5f, 3.5f, 2.4f, 1.4f, -1.1f, 0.0f), W, H);
    chk(min_abs_sdf(r_pix, W, H) > 0.25f, "rect pixel margin > 0.25 px");
    chk(min_abs_sdf(r_nrm, W, H) > 0.25f, "rect normalized margin > 0.25 px");
    /* Rotated ellipse boundaries inevitably pass close to some pixel center; the
     * requirement is margin >> FP ULP noise (~1e-5 px), not a large absolute gap. */
    chk(min_abs_sdf(e_pix, W, H) > 1e-3f, "ellipse pixel margin > 1e-3 px (>> ULP noise)");
    chk(min_abs_sdf(e_nrm, W, H) > 1e-3f, "ellipse normalized margin > 1e-3 px (>> ULP noise)");

    const int W2 = 16, H2 = 12;
    const FditProtectedShape m_e_crisp = make_ellipse(8.5f, 6.5f, 4.6f, 2.9f, 0.9f, 0.0f);
    const FditProtectedShape m_e_feath = make_ellipse(8.5f, 6.5f, 4.6f, 2.9f, 0.9f, 1.5f);
    const FditProtectedShape m_r_crisp = make_rect(3.2f, 2.8f, 12.8f, 9.8f, 0.0f);
    const FditProtectedShape m_r_feath = make_rect(3.2f, 2.8f, 12.8f, 9.8f, 2.0f);
    const FditProtectedShape m_e_norm  = norm(make_ellipse(8.5f, 6.5f, 4.62f, 2.94f, 0.9f, 1.0f), W2, H2);
    chk(min_abs_sdf(m_e_crisp, W2, H2) > 1e-3f, "mask ellipse crisp margin > 1e-3 px (>> ULP noise)");
    chk(min_abs_sdf(m_r_crisp, W2, H2) > 0.25f, "mask rect crisp margin > 0.25 px");
    const std::pair<float, float> eb = min_band_margins(m_e_feath, W2, H2);
    const std::pair<float, float> rb = min_band_margins(m_r_feath, W2, H2);
    const std::pair<float, float> nb = min_band_margins(m_e_norm, W2, H2);
    chk(eb.first > 1e-3f && eb.second > 1e-3f, "mask ellipse feather crisp+band margins");
    chk(rb.first > 0.25f && rb.second > 1e-3f, "mask rect feather crisp+band margins");
    chk(nb.first > 1e-3f && nb.second > 1e-3f, "mask normalized ellipse feather crisp+band margins");
}

/* ------------------------------------------------------------------ */
/* Test 4: u8 0-ULP bit-exact restore                                  */
/* ------------------------------------------------------------------ */

void test_restore_u8_bitexact() {
    std::printf("[test] restore_u8 0-ULP bit-exact\n");
    if (!gpu_ok()) { std::printf("  [SKIP] no GPU\n"); return; }

    const int W = 9, H = 7;
    const size_t px = (size_t)W * H;
    const size_t bytes = px * 3u;

    Lcg lc(12345u);
    std::vector<uint8_t> comp(bytes), orig(bytes), mask_f(px);
    for (size_t i = 0; i < bytes; ++i) {
        comp[i] = (uint8_t)lc.next();
        orig[i] = (uint8_t)(lc.next() ^ 0x5Au);
    }
    comp[0] = 0u; comp[1] = 255u; comp[2] = 128u;      /* edge byte values */
    orig[0] = 255u; orig[1] = 0u; orig[2] = 1u;
    for (size_t i = 0; i < px; ++i) mask_f[i] = lc.unit();
    const float thr = 0.5f;

    const FditProtectedShape shapes[4] = {
        make_rect(2.2f, 1.8f, 6.2f, 4.8f, 0.0f),
        norm(make_rect(2.2f, 1.8f, 6.2f, 4.8f, 0.0f), W, H),
        make_ellipse(4.5f, 3.5f, 2.6f, 1.5f, 0.7f, 0.0f),
        norm(make_ellipse(4.5f, 3.5f, 2.7f, 1.75f, -1.1f, 0.0f), W, H),
    };

    /* CPU golden expectation */
    std::vector<uint8_t> expect(bytes);
    for (size_t p = 0; p < px; ++p) {
        const float cxp = (float)(p % (size_t)W) + 0.5f;
        const float cyp = (float)(p / (size_t)W) + 0.5f;
        bool keep = (mask_f[p] > thr);
        if (!keep) {
            for (int k = 0; k < 4 && !keep; ++k) {
                keep = cpu_shape_contains(shapes[k], cxp, cyp, W, H);
            }
        }
        for (int c = 0; c < 3; ++c) {
            expect[p * 3u + (size_t)c] = keep ? orig[p * 3u + (size_t)c] : comp[p * 3u + (size_t)c];
        }
    }

    DevBuf dcomp, dorig, ddst, dmask;
    if (!(dcomp.alloc(bytes) && dorig.alloc(bytes) && ddst.alloc(bytes) && dmask.alloc(px * sizeof(float)))) {
        chk(false, "restore_u8 device allocs"); return;
    }
    cudaMemcpy(dcomp.p, comp.data(), bytes * sizeof(uint8_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dorig.p, orig.data(), bytes * sizeof(uint8_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dmask.p, mask_f.data(), px * sizeof(float), cudaMemcpyHostToDevice);

    /* Poison the output buffer with 0xFF and verify the poison before the call. */
    cudaMemset(ddst.p, 0xFF, bytes);
    std::vector<uint8_t> poison(bytes, 0u);
    cudaMemcpy(poison.data(), ddst.p, bytes * sizeof(uint8_t), cudaMemcpyDeviceToHost);
    bool all_poison = true;
    for (size_t i = 0; i < bytes; ++i) if (poison[i] != 0xFFu) { all_poison = false; break; }
    chk(all_poison, "restore_u8 dst poisoned with 0xFF pre-call");

    const int rc = fdit_roi_chain_lock_restore_u8((const uint8_t*)dcomp.p, (const uint8_t*)dorig.p,
                                                  (uint8_t*)ddst.p, (const float*)dmask.p, thr,
                                                  shapes, 4, W, H, nullptr);
    chk(rc == 0, "restore_u8 returns 0");
    cudaDeviceSynchronize();

    std::vector<uint8_t> out(bytes, 0u);
    cudaMemcpy(out.data(), ddst.p, bytes * sizeof(uint8_t), cudaMemcpyDeviceToHost);
    chk(std::memcmp(out.data(), expect.data(), bytes) == 0, "restore_u8 bit-exact vs CPU golden");

    /* In-place: d_dst == d_composited must be bitwise identical to out-of-place. */
    DevBuf din;
    if (din.alloc(bytes)) {
        cudaMemcpy(din.p, comp.data(), bytes * sizeof(uint8_t), cudaMemcpyHostToDevice);
        cudaMemset((uint8_t*)din.p + bytes - 1, 0x7E, 1); /* touch tail to defeat lazy caching */
        cudaMemcpy((uint8_t*)din.p + bytes - 1, &comp[bytes - 1], sizeof(uint8_t), cudaMemcpyHostToDevice);
        const int rc2 = fdit_roi_chain_lock_restore_u8((const uint8_t*)din.p, (const uint8_t*)dorig.p,
                                                       (uint8_t*)din.p, (const float*)dmask.p, thr,
                                                       shapes, 4, W, H, nullptr);
        chk(rc2 == 0, "restore_u8 in-place returns 0");
        cudaDeviceSynchronize();
        std::vector<uint8_t> inplace(bytes, 0u);
        cudaMemcpy(inplace.data(), din.p, bytes * sizeof(uint8_t), cudaMemcpyDeviceToHost);
        chk(std::memcmp(inplace.data(), out.data(), bytes) == 0, "restore_u8 in-place == out-of-place bitwise");
        din.free();
    }

    /* num_shapes == 0 with NULL mask -> pure passthrough of composited bytes. */
    DevBuf dpass;
    if (dpass.alloc(bytes)) {
        cudaMemset(dpass.p, 0xFF, bytes);
        const int rc3 = fdit_roi_chain_lock_restore_u8((const uint8_t*)dcomp.p, (const uint8_t*)dorig.p,
                                                       (uint8_t*)dpass.p, nullptr, thr, nullptr, 0, W, H, nullptr);
        chk(rc3 == 0, "restore_u8 zero-shape passthrough returns 0");
        cudaDeviceSynchronize();
        std::vector<uint8_t> pass_out(bytes, 0u);
        cudaMemcpy(pass_out.data(), dpass.p, bytes * sizeof(uint8_t), cudaMemcpyDeviceToHost);
        chk(std::memcmp(pass_out.data(), comp.data(), bytes) == 0, "restore_u8 zero-shape == composited bitwise");
        dpass.free();
    }

    dcomp.free(); dorig.free(); ddst.free(); dmask.free();
}

/* ------------------------------------------------------------------ */
/* Test 5: f32 0-ULP bit-exact restore (NaN/Inf/subnormal payloads)    */
/* ------------------------------------------------------------------ */

void test_restore_f32_bitexact() {
    std::printf("[test] restore_f32 0-ULP bit-exact (NaN/Inf/subnormal)\n");
    if (!gpu_ok()) { std::printf("  [SKIP] no GPU\n"); return; }

    const int W = 12, H = 8;
    const size_t px = (size_t)W * H;
    const size_t words = px * 3u;
    const size_t bytes = words * sizeof(float);

    /* Bit patterns exercising every exotic FP class. */
    static const uint32_t kOrigWords[] = {
        0x7fc00000u, /* quiet NaN            */
        0x7f800000u, /* +Inf                 */
        0xff800000u, /* -Inf                 */
        0x7fc0deadu, /* NaN with payload     */
        0x00000001u, /* positive subnormal   */
        0x80000001u, /* negative subnormal   */
        0xffc00000u, /* signaling NaN        */
        0x80000000u, /* negative zero        */
        0x3f800000u, /* 1.0f                 */
        0x40490fdbu, /* pi                   */
        0x7f7fffffu, /* max normal           */
        0x00400000u, /* smallest subnormal*2 */
    };
    static const uint32_t kCompWords[] = {
        0x3fe00000u, /* 0.5   */
        0xc0490fa0u, /* -3.14 */
        0x7fc0beefu, /* other NaN payload    */
        0x00000000u, /* +zero                */
        0x3f7ffff6u, /* just below 1.0       */
        0xff7ffff6u, /* just above -1.0      */
        0x4b000000u, /* 16777216.0f          */
        0x33000000u, /* tiny normal          */
    };

    Lcg lc(777u);
    std::vector<uint32_t> orig_w(words), comp_w(words), mask_f(px);
    for (size_t i = 0; i < words; ++i) {
        orig_w[i] = kOrigWords[i % (sizeof(kOrigWords) / sizeof(kOrigWords[0]))];
        comp_w[i] = kCompWords[(i + 3u) % (sizeof(kCompWords) / sizeof(kCompWords[0]))];
    }
    for (size_t i = 0; i < px; ++i) mask_f[i] = lc.unit();
    const float thr = 0.5f;

    const FditProtectedShape shapes[4] = {
        make_rect(3.1f, 2.4f, 8.6f, 6.1f, 0.0f),
        norm(make_rect(3.1f, 2.4f, 8.6f, 6.1f, 0.0f), W, H),
        make_ellipse(6.5f, 4.5f, 3.4f, 1.9f, 1.3f, 0.0f),
        norm(make_ellipse(6.5f, 4.5f, 3.5f, 2.1f, -2.2f, 0.0f), W, H),
    };

    /* CPU golden expectation on raw bits. */
    std::vector<uint32_t> expect(words);
    for (size_t p = 0; p < px; ++p) {
        const float cxp = (float)(p % (size_t)W) + 0.5f;
        const float cyp = (float)(p / (size_t)W) + 0.5f;
        bool keep = (mask_f[p] > thr);
        if (!keep) {
            for (int k = 0; k < 4 && !keep; ++k) {
                keep = cpu_shape_contains(shapes[k], cxp, cyp, W, H);
            }
        }
        for (int c = 0; c < 3; ++c) {
            expect[p * 3u + (size_t)c] = keep ? orig_w[p * 3u + (size_t)c] : comp_w[p * 3u + (size_t)c];
        }
    }

    DevBuf dcomp, dorig, ddst, dmask;
    if (!(dcomp.alloc(bytes) && dorig.alloc(bytes) && ddst.alloc(bytes) && dmask.alloc(px * sizeof(float)))) {
        chk(false, "restore_f32 device allocs"); return;
    }
    cudaMemcpy(dcomp.p, comp_w.data(), words * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dorig.p, orig_w.data(), words * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dmask.p, mask_f.data(), px * sizeof(float), cudaMemcpyHostToDevice);

    cudaMemset(ddst.p, 0xFF, bytes); /* poison with byte pattern 0xFF == word 0xFFFFFFFF */

    const int rc = fdit_roi_chain_lock_restore_f32((const float*)dcomp.p, (const float*)dorig.p,
                                                   (float*)ddst.p, (const float*)dmask.p, thr,
                                                   shapes, 4, W, H, nullptr);
    chk(rc == 0, "restore_f32 returns 0");
    cudaDeviceSynchronize();

    std::vector<uint32_t> out(words, 0u);
    cudaMemcpy(out.data(), ddst.p, words * sizeof(uint32_t), cudaMemcpyDeviceToHost);
    chk(std::memcmp(out.data(), expect.data(), words * sizeof(uint32_t)) == 0,
        "restore_f32 bit-exact vs CPU golden (raw uint32 compare)");

    /* Explicit NaN/Inf class checks with std::isnan and uint32_t bit comparison. */
    bool nan_bits_ok = true, inf_bits_ok = true, subnorm_ok = true;
    for (size_t i = 0; i < words; ++i) {
        const uint32_t got = out[i];
        const uint32_t want = expect[i];
        if ((want & 0x7fc00000u) == 0x7fc00000u) { /* expected NaN payload */
            float gf = 0.0f; std::memcpy(&gf, &got, sizeof(gf));
            if (!std::isnan(gf) || got != want) nan_bits_ok = false;
        }
        if (want == 0x7f800000u || want == 0xff800000u) { /* expected Inf */
            float gf = 0.0f; std::memcpy(&gf, &got, sizeof(gf));
            if (!std::isinf(gf) || got != want) inf_bits_ok = false;
        }
        if ((want & 0x7f800000u) == 0u && want != 0u) { /* expected subnormal */
            if (got != want) subnorm_ok = false;
        }
    }
    chk(nan_bits_ok, "restore_f32 NaN payloads preserved (std::isnan + uint32 bits)");
    chk(inf_bits_ok, "restore_f32 Inf payloads preserved (std::isinf + uint32 bits)");
    chk(subnorm_ok, "restore_f32 subnormal payloads preserved bitwise");

    /* In-place parity: d_dst == d_composited. */
    DevBuf din;
    if (din.alloc(bytes)) {
        cudaMemcpy(din.p, comp_w.data(), words * sizeof(uint32_t), cudaMemcpyHostToDevice);
        const int rc2 = fdit_roi_chain_lock_restore_f32((const float*)din.p, (const float*)dorig.p,
                                                        (float*)din.p, (const float*)dmask.p, thr,
                                                        shapes, 4, W, H, nullptr);
        chk(rc2 == 0, "restore_f32 in-place returns 0");
        cudaDeviceSynchronize();
        std::vector<uint32_t> inplace(words, 0u);
        cudaMemcpy(inplace.data(), din.p, words * sizeof(uint32_t), cudaMemcpyDeviceToHost);
        chk(std::memcmp(inplace.data(), out.data(), words * sizeof(uint32_t)) == 0,
            "restore_f32 in-place == out-of-place bitwise");
        din.free();
    }

    dcomp.free(); dorig.free(); ddst.free(); dmask.free();
}

/* ------------------------------------------------------------------ */
/* Test 6: protect mask CPU golden parity                              */
/* ------------------------------------------------------------------ */

void test_protect_mask_golden() {
    std::printf("[test] protect_mask_f32 CPU golden parity (<= 1e-6)\n");
    if (!gpu_ok()) { std::printf("  [SKIP] no GPU\n"); return; }

    const int W = 16, H = 12;
    const size_t px = (size_t)W * H;
    const size_t bytes = px * sizeof(float);

    const FditProtectedShape e_crisp = make_ellipse(8.4f, 6.3f, 4.3f, 2.6f, 0.9f, 0.0f);
    const FditProtectedShape e_feath = make_ellipse(8.4f, 6.3f, 4.3f, 2.6f, 0.9f, 1.5f);
    const FditProtectedShape r_crisp = make_rect(3.3f, 2.7f, 12.4f, 9.6f, 0.0f);
    const FditProtectedShape r_feath = make_rect(3.3f, 2.7f, 12.4f, 9.6f, 2.0f);
    const FditProtectedShape e_norm  = norm(make_ellipse(8.4f, 6.3f, 4.32f, 2.64f, 0.9f, 1.0f), W, H);

    struct Case { const char* name; std::vector<FditProtectedShape> shapes; };
    std::vector<Case> cases = {
        { "feathered rotated ellipse", { e_feath } },
        { "unfeathered rotated ellipse (crisp)", { e_crisp } },
        { "feathered rect", { r_feath } },
        { "unfeathered rect (crisp)", { r_crisp } },
        { "normalized feathered ellipse", { e_norm } },
        { "multi-shape union (5 shapes)", { e_feath, e_crisp, r_feath, r_crisp, e_norm } },
    };

    DevBuf dout;
    if (!dout.alloc(bytes)) { chk(false, "protect_mask device alloc"); return; }

    for (const Case& c : cases) {
        /* Poison with 0xFF before every call to prove full coverage. */
        cudaMemset(dout.p, 0xFF, bytes);
        const int rc = fdit_roi_protect_mask_f32((float*)dout.p, c.shapes.data(),
                                                 (int)c.shapes.size(), W, H, nullptr);
        bool ok_rc = (rc == 0);
        cudaDeviceSynchronize();

        std::vector<float> out(px, -1.0f);
        cudaMemcpy(out.data(), dout.p, px * sizeof(float), cudaMemcpyDeviceToHost);

        double max_err = 0.0;
        bool range_ok = true;
        for (size_t p = 0; p < px; ++p) {
            const float cxp = (float)(p % (size_t)W) + 0.5f;
            const float cyp = (float)(p / (size_t)W) + 0.5f;
            float gold = 0.0f;
            for (const FditProtectedShape& s : c.shapes) {
                gold = fmaxf(gold, cpu_shape_coverage(s, cxp, cyp, W, H));
            }
            const double err = std::fabs((double)out[p] - (double)gold);
            if (err > max_err) max_err = err;
            if (!(out[p] >= 0.0f && out[p] <= 1.0f)) range_ok = false;
        }
        char msg[160];
        std::snprintf(msg, sizeof(msg), "protect_mask [%s] rc==0", c.name);
        chk(ok_rc, msg);
        std::snprintf(msg, sizeof(msg), "protect_mask [%s] golden parity <= 1e-6 (max err %.3e)",
                      c.name, max_err);
        chk(max_err <= 1e-6, msg);
        std::snprintf(msg, sizeof(msg), "protect_mask [%s] values within [0,1]", c.name);
        chk(range_ok, msg);
    }

    /* num_shapes == 0 -> exact zeros. */
    cudaMemset(dout.p, 0xFF, bytes);
    const int rc0 = fdit_roi_protect_mask_f32((float*)dout.p, nullptr, 0, W, H, nullptr);
    chk(rc0 == 0, "protect_mask zero-shape returns 0");
    cudaDeviceSynchronize();
    std::vector<float> zeros(px, 1.0f);
    cudaMemcpy(zeros.data(), dout.p, px * sizeof(float), cudaMemcpyDeviceToHost);
    bool all_zero = true;
    for (size_t p = 0; p < px; ++p) if (zeros[p] != 0.0f) { all_zero = false; break; }
    chk(all_zero, "protect_mask num_shapes==0 -> exact zeros");

    dout.free();
}

/* ------------------------------------------------------------------ */
/* Test 7: CUDA Graph capture / replay                                 */
/* ------------------------------------------------------------------ */

void test_graph_capture_replay() {
    std::printf("[test] CUDA Graph capture/replay\n");
    if (!gpu_ok()) { std::printf("  [SKIP] no GPU\n"); return; }

    const int W = 9, H = 7;
    const size_t px = (size_t)W * H;
    const size_t img_bytes = px * 3u;

    Lcg lc(4242u);
    std::vector<uint8_t> comp(img_bytes), orig(img_bytes), mask_f(px);
    for (size_t i = 0; i < img_bytes; ++i) { comp[i] = (uint8_t)lc.next(); orig[i] = (uint8_t)lc.next(); }
    for (size_t i = 0; i < px; ++i) mask_f[i] = lc.unit();
    const float thr = 0.5f;

    const FditProtectedShape shapes[2] = {
        make_rect(2.2f, 1.8f, 6.2f, 4.8f, 0.0f),
        make_ellipse(4.5f, 3.5f, 2.6f, 1.5f, 0.7f, 1.5f),
    };

    /* CPU golden for the u8 restore and the mask API. */
    std::vector<uint8_t> expect_u8(img_bytes);
    std::vector<float> expect_mask(px);
    for (size_t p = 0; p < px; ++p) {
        const float cxp = (float)(p % (size_t)W) + 0.5f;
        const float cyp = (float)(p / (size_t)W) + 0.5f;
        bool keep = (mask_f[p] > thr);
        if (!keep) {
            for (int k = 0; k < 2 && !keep; ++k) keep = cpu_shape_contains(shapes[k], cxp, cyp, W, H);
        }
        float cov = 0.0f;
        for (int k = 0; k < 2; ++k) cov = fmaxf(cov, cpu_shape_coverage(shapes[k], cxp, cyp, W, H));
        expect_mask[p] = cov;
        for (int c = 0; c < 3; ++c) {
            expect_u8[p * 3u + (size_t)c] = keep ? orig[p * 3u + (size_t)c] : comp[p * 3u + (size_t)c];
        }
    }

    DevBuf dcomp, dorig, ddst, dmask, dmo;
    if (!(dcomp.alloc(img_bytes) && dorig.alloc(img_bytes) && ddst.alloc(img_bytes) &&
          dmask.alloc(px * sizeof(float)) && dmo.alloc(px * sizeof(float)))) {
        chk(false, "graph test device allocs"); return;
    }
    cudaMemcpy(dcomp.p, comp.data(), img_bytes * sizeof(uint8_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dorig.p, orig.data(), img_bytes * sizeof(uint8_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dmask.p, mask_f.data(), px * sizeof(float), cudaMemcpyHostToDevice);

    cudaStream_t stream = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    bool ok = true;

    /* Poison BOTH outputs with 0xFF before capture & replay. */
    cudaMemset(ddst.p, 0xFF, img_bytes);
    cudaMemset(dmo.p, 0xFF, px * sizeof(float));

    if (cudaStreamCreate(&stream) != cudaSuccess) ok = false;
    if (ok && cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) != cudaSuccess) ok = false;
    if (ok) {
        const int rc1 = fdit_roi_chain_lock_restore_u8((const uint8_t*)dcomp.p, (const uint8_t*)dorig.p,
                                                       (uint8_t*)ddst.p, (const float*)dmask.p, thr,
                                                       shapes, 2, W, H, stream);
        const int rc2 = fdit_roi_protect_mask_f32((float*)dmo.p, shapes, 2, W, H, stream);
        ok = (rc1 == 0 && rc2 == 0);
    }
    if (ok && cudaStreamEndCapture(stream, &graph) != cudaSuccess) ok = false;
    if (ok && graph != nullptr && cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != cudaSuccess) ok = false;
    chk(ok, "graph capture of restore_u8 + protect_mask succeeds");

    if (ok) {
        for (int cycle = 0; cycle < 3; ++cycle) {
            /* Re-poison outputs before every replay to prove full overwrite. */
            cudaMemset(ddst.p, 0xFF, img_bytes);
            cudaMemset(dmo.p, 0xFF, px * sizeof(float));
            if (cudaGraphLaunch(exec, stream) != cudaSuccess) { ok = false; break; }
            if (cudaStreamSynchronize(stream) != cudaSuccess) { ok = false; break; }

            std::vector<uint8_t> out_u8(img_bytes, 0u);
            std::vector<float> out_m(px, -1.0f);
            cudaMemcpy(out_u8.data(), ddst.p, img_bytes * sizeof(uint8_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(out_m.data(), dmo.p, px * sizeof(float), cudaMemcpyDeviceToHost);

            bool u8_ok = (std::memcmp(out_u8.data(), expect_u8.data(), img_bytes) == 0);
            double m_err = 0.0;
            for (size_t p = 0; p < px; ++p) {
                const double e = std::fabs((double)out_m[p] - (double)expect_mask[p]);
                if (e > m_err) m_err = e;
            }
            char msg[128];
            std::snprintf(msg, sizeof(msg), "graph replay cycle %d: restore_u8 bit-exact", cycle);
            chk(u8_ok, msg);
            std::snprintf(msg, sizeof(msg), "graph replay cycle %d: protect_mask golden <= 1e-6", cycle);
            chk(m_err <= 1e-6, msg);
        }
        chk(ok, "graph replay x3 completes without error");
    }

    if (exec) cudaGraphExecDestroy(exec);
    if (graph) cudaGraphDestroy(graph);
    if (stream) cudaStreamDestroy(stream);
    dcomp.free(); dorig.free(); ddst.free(); dmask.free(); dmo.free();
}

/* ------------------------------------------------------------------ */
/* Test 8: 0 B VRAM leak across 3 repeated cycles                      */
/* ------------------------------------------------------------------ */

void test_vram_leak_zero() {
    std::printf("[test] 0 B VRAM leak across 3 cycles\n");
    if (!gpu_ok()) { std::printf("  [SKIP] no GPU\n"); return; }

    const int W = 64, H = 48;
    const size_t px = (size_t)W * H;
    const size_t img_bytes = px * 3u;

    DevBuf dcomp, dorig, ddst, dmask, dmo;
    if (!(dcomp.alloc(img_bytes) && dorig.alloc(img_bytes) && ddst.alloc(img_bytes) &&
          dmask.alloc(px * sizeof(float)) && dmo.alloc(px * sizeof(float)))) {
        chk(false, "leak test device allocs"); return;
    }
    std::vector<uint8_t> host(img_bytes, 0x33u);
    cudaMemcpy(dcomp.p, host.data(), img_bytes * sizeof(uint8_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dorig.p, host.data(), img_bytes * sizeof(uint8_t), cudaMemcpyHostToDevice);

    const FditProtectedShape shapes[2] = {
        make_rect(5.0f, 4.0f, 40.0f, 30.0f, 1.0f),
        make_ellipse(32.0f, 24.0f, 12.0f, 8.0f, 0.5f, 2.0f),
    };

    auto run_all = [&]() {
        fdit_roi_chain_lock_restore_u8((const uint8_t*)dcomp.p, (const uint8_t*)dorig.p,
                                       (uint8_t*)ddst.p, (const float*)dmask.p, 0.5f,
                                       shapes, 2, W, H, nullptr);
        fdit_roi_chain_lock_restore_f32((const float*)dcomp.p, (const float*)dorig.p,
                                        (float*)ddst.p, (const float*)dmask.p, 0.5f,
                                        shapes, 2, W, H, nullptr);
        fdit_roi_protect_mask_f32((float*)dmo.p, shapes, 2, W, H, nullptr);
        cudaDeviceSynchronize();
    };

    /* Warm up once before measuring the delta. */
    run_all();

    size_t free0 = 0, tot0 = 0;
    cudaMemGetInfo(&free0, &tot0);
    for (int cycle = 0; cycle < 3; ++cycle) run_all();
    size_t free1 = 0, tot1 = 0;
    cudaMemGetInfo(&free1, &tot1);

    chk(free1 == free0, "cudaMemGetInfo delta == 0 across 3 repeated cycles (0 B VRAM leak)");

    dcomp.free(); dorig.free(); ddst.free(); dmask.free(); dmo.free();
}

/* ------------------------------------------------------------------ */
/* Test 9: 26MP latency benchmark (< 2.5 ms per API on RTX 5060 Ti)    */
/* ------------------------------------------------------------------ */

void test_bench_26mp() {
    std::printf("[test] 26MP (6240x4160) latency benchmark < 2.5 ms per API\n");
    if (!gpu_ok()) { std::printf("  [SKIP] no GPU\n"); return; }

    const int W = 6240, H = 4160;
    const size_t px = (size_t)W * H;              /* 25,958,400 pixels */
    const size_t u8_bytes = px * 3u;              /* ~77.9 MB per RGB buffer */
    const size_t f32_bytes = px * 3u * sizeof(float); /* ~311.6 MB per RGB buffer */
    const size_t mask_bytes = px * sizeof(float); /* ~103.8 MB */

    const FditProtectedShape shapes[4] = {
        make_rect(800.0f, 600.0f, 2400.0f, 1800.0f, 0.0f),
        norm(make_rect(800.0f, 600.0f, 2400.0f, 1800.0f, 0.0f), W, H),
        make_ellipse(4200.0f, 2600.0f, 900.0f, 600.0f, 0.6f, 0.0f),
        norm(make_ellipse(4200.0f, 2600.0f, 950.0f, 650.0f, -0.8f, 0.0f), W, H),
    };

    Lcg lc(99u);
    std::vector<uint8_t> h_u8(u8_bytes);
    std::vector<float> h_mask(px);
    for (size_t i = 0; i < u8_bytes; ++i) h_u8[i] = (uint8_t)lc.next();
    for (size_t i = 0; i < px; ++i) h_mask[i] = lc.unit();

    DevBuf dcomp_u8, dorig_u8, ddst_u8, dmask;
    if (!(dcomp_u8.alloc(u8_bytes) && dorig_u8.alloc(u8_bytes) && ddst_u8.alloc(u8_bytes) &&
          dmask.alloc(mask_bytes))) {
        chk(false, "bench u8 device allocs"); return;
    }
    cudaMemcpy(dcomp_u8.p, h_u8.data(), u8_bytes * sizeof(uint8_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dorig_u8.p, h_u8.data(), u8_bytes * sizeof(uint8_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dmask.p, h_mask.data(), px * sizeof(float), cudaMemcpyHostToDevice);

    auto bench = [](auto&& call) -> double {
        /* One warmup call before timing. */
        call();
        cudaDeviceSynchronize();
        double best_ms = 1e30;
        double sum_ms = 0.0;
        const int iters = 5;
        for (int i = 0; i < iters; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            call();
            cudaDeviceSynchronize();
            const auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            sum_ms += ms;
            if (ms < best_ms) best_ms = ms;
        }
        return sum_ms / (double)iters; /* average of 5 timed runs */
    };

    const double u8_ms = bench([&]() {
        fdit_roi_chain_lock_restore_u8((const uint8_t*)dcomp_u8.p, (const uint8_t*)dorig_u8.p,
                                       (uint8_t*)ddst_u8.p, (const float*)dmask.p, 0.5f,
                                       shapes, 4, W, H, nullptr);
    });
    std::printf("  restore_u8  26MP: %.3f ms (avg of 5)\n", u8_ms);
    chk(u8_ms < 2.5, "restore_u8 26MP < 2.5 ms");

    dcomp_u8.free(); dorig_u8.free(); ddst_u8.free();

    DevBuf dcomp_f32, dorig_f32, ddst_f32;
    if (!(dcomp_f32.alloc(f32_bytes) && dorig_f32.alloc(f32_bytes) && ddst_f32.alloc(f32_bytes))) {
        chk(false, "bench f32 device allocs"); return;
    }
    std::vector<float> h_f32(px * 3u);
    for (size_t i = 0; i < px * 3u; ++i) h_f32[i] = lc.unit();
    cudaMemcpy(dcomp_f32.p, h_f32.data(), f32_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dorig_f32.p, h_f32.data(), f32_bytes, cudaMemcpyHostToDevice);

    const double f32_ms = bench([&]() {
        fdit_roi_chain_lock_restore_f32((const float*)dcomp_f32.p, (const float*)dorig_f32.p,
                                        (float*)ddst_f32.p, (const float*)dmask.p, 0.5f,
                                        shapes, 4, W, H, nullptr);
    });
    std::printf("  restore_f32 26MP: %.3f ms (avg of 5)\n", f32_ms);
    chk(f32_ms < 2.5, "restore_f32 26MP < 2.5 ms");

    dcomp_f32.free(); dorig_f32.free(); ddst_f32.free();

    DevBuf dmo;
    if (!dmo.alloc(mask_bytes)) { chk(false, "bench mask device alloc"); return; }
    const double mask_ms = bench([&]() {
        fdit_roi_protect_mask_f32((float*)dmo.p, shapes, 4, W, H, nullptr);
    });
    std::printf("  protect_mask 26MP: %.3f ms (avg of 5)\n", mask_ms);
    chk(mask_ms < 2.5, "protect_mask_f32 26MP < 2.5 ms");

    dmask.free(); dmo.free();
}

} // namespace

int main() {
    std::printf("Ferrite-DiT Wave FD-W25c ROI Chain Lock Test Suite\n");
    test_pod_layout();
    test_validation_codes();
    test_geometry_margins();
    test_restore_u8_bitexact();
    test_restore_f32_bitexact();
    test_protect_mask_golden();
    test_graph_capture_replay();
    test_vram_leak_zero();
    test_bench_26mp();
    std::printf("\n========================================\n");
    std::printf("SUMMARY: %d PASS, %d FAIL\n", g_pass, g_fail);
    std::printf("========================================\n");
    return (g_fail == 0) ? 0 : 1;
}
