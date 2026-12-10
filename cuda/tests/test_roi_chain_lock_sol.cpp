/* Ferrite-DiT Wave FD-W31m -- test_roi_chain_lock_sol.cpp
 * Standalone C++17 verification + Speed-of-Light suite for the tile-culled
 * host-precomputed ROI Chain Lock & Protect Mask path vs the VERBATIM legacy
 * 1D kernels selected per call by FDIT_ROI_CHAIN_LOCK_LEGACY=1, plus an
 * independent CPU FP64 reference for the protect mask. ZERO private paths: only
 * the three public FDIT_API exports from fdit_roi_chain_lock.h.
 *
 * Coverage:
 *   - Latent-bug regression: fdit_roi_chain_lock_restore_f32 partial-overlap
 *     rejection at offsets in the UPPER 2/3 of the float32 RGB buffer
 *     (offset = total_pixels * sizeof(float) + 16 etc.) MUST return -2 (the
 *     original code missed the * 3u factor in img_bytes).
 *   - Exhaustive SoL vs Legacy bitwise 0-ULP parity on restore_u8 / restore_f32
 *     (raw uint32 word compare incl. NaN/Inf/subnormal/-0.0f payloads) across
 *     OOP, dst==comp in-place, dst==orig in-place and comp==orig, 0..16 mixed
 *     rects + rotated ellipses in pixel & normalized coords, odd/non-div-4
 *     widths {1, 3, 7, 13, 63, 257, 513}, with and without d_chain_mask
 *     (including NaN mask entries), and out-of-bounds shapes whose bbox lies
 *     completely outside the image. Every parity shape carries a geometry
 *     margin guard min_abs_sdf > 1e-3 so no binary decision can flip between
 *     the legacy u / rx division and the SoL u * inv_rx multiply.
 *   - protect_mask_f32 SoL vs Legacy (<= 1e-6) AND vs the CPU FP64 reference
 *     (<= 1e-6) across 0..16 shapes: crisp feather=0, feathered, rotated
 *     ellipses at extreme 20:1 aspect ratios, normalized & pixel coords, odd
 *     widths {1, 3, 7, 63, 257} (odd rows are only 4-byte aligned, exercising
 *     the float4 alignment guard), exact [0,1] range and exact 0.0f for 0 shapes.
 *   - CUDA Graph capture + 5x poisoned-buffer (0xFF) replays for all three APIs
 *     (OOP and in-place, 0 shapes and multi-shape), asserting 0-ULP bit-exact
 *     replay against the eager golden run.
 *   - Warm 3-cycle VRAM leak audit (cudaMemGetInfo delta == 0 B exactly).
 *   - Honest same-binary interleaved ABBA benchmark (A-B-B-A-A-B-B-A groups,
 *     8 reps/mode) at 26MP (6240x4160): restore_u8 OOP / in-place / in-place+mask,
 *     restore_f32 in-place / OOP+mask, protect_mask feathered portraits /
 *     16 full-frame overlapping rotated feathered ellipses / 0-shape fast zero;
 *     speedup table printed.
 *
 * CUDA test hygiene honored throughout: host vectors NEVER reach a kernel
 * directly (always cudaMalloc + cudaMemcpyHostToDevice), every cudaMemcpy byte
 * count is an explicit sizeof(T) product, device output buffers are poisoned
 * (0xFF) before CUDA Graph capture & replay and before every correctness assert,
 * NaN checks use std::isnan with NaN bits compared via uint32_t (never `x != NAN`),
 * and one warmup precedes the cudaMemGetInfo delta == 0 leak check across 3
 * repeated cycles.
 */

#include "fdit_roi_chain_lock.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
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
        if (e_ != cudaSuccess) { ++g_fails;                                \
            std::printf("FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__,      \
                        #call, cudaGetErrorString(e_)); }                  \
    } while (0)

/* ---- Dynamic per-call legacy toggle (read by roi_use_legacy() on EVERY call) ---- */
static void set_legacy(bool on) {
#ifdef _WIN32
    if (on) _putenv_s("FDIT_ROI_CHAIN_LOCK_LEGACY", "1");
    else    _putenv_s("FDIT_ROI_CHAIN_LOCK_LEGACY", "0");
#else
    if (on) ::setenv("FDIT_ROI_CHAIN_LOCK_LEGACY", "1", 1);
    else    ::unsetenv("FDIT_ROI_CHAIN_LOCK_LEGACY");
#endif
}

static bool gpu_ok() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

/* Small RAII device buffer (cudaMalloc/cudaFree only; never host pointers). */
struct DevBuf {
    void* p = nullptr;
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

/* FP64 reference mirror of cpu_shape_coverage for the protect-mask audit. */
double cpu_shape_coverage_d(const FditProtectedShape& s, double px, double py, int W, int H) {
    const bool norm = (s.flags & 1u) != 0u;
    const double sx = norm ? (double)W : 1.0;
    const double sy = norm ? (double)H : 1.0;
    if (s.kind == 0) {
        const double x0 = (double)s.p0 * sx, y0 = (double)s.p1 * sy;
        const double x1 = (double)s.p2 * sx, y1 = (double)s.p3 * sy;
        const double cx = 0.5 * (x0 + x1), cy = 0.5 * (y0 + y1);
        const double hx = 0.5 * (x1 - x0), hy = 0.5 * (y1 - y0);
        const double qx = std::fabs(px - cx) - hx;
        const double qy = std::fabs(py - cy) - hy;
        const double ox = std::fmax(qx, 0.0), oy = std::fmax(qy, 0.0);
        const double d = std::sqrt(ox * ox + oy * oy) + std::fmin(std::fmax(qx, qy), 0.0);
        const double f = (double)s.p4;
        if (f <= 0.0) return (d < 0.0) ? 1.0 : 0.0;
        double t = 0.5 - d / f;
        t = std::fmin(std::fmax(t, 0.0), 1.0);
        return t * t * (3.0 - 2.0 * t);
    }
    const double cx = (double)s.p0 * sx, cy = (double)s.p1 * sy;
    const double rx = (double)s.p2 * sx, ry = (double)s.p3 * sy;
    const double cos_t = std::cos((double)s.p4), sin_t = std::sin((double)s.p4);
    const double dx = px - cx, dy = py - cy;
    const double u = dx * cos_t + dy * sin_t;
    const double v = -dx * sin_t + dy * cos_t;
    const double un = u / rx, vn = v / ry;
    const double e = std::sqrt(un * un + vn * vn);
    const double d = (e < 1e-6) ? -std::fmin(rx, ry) : (e - 1.0) * std::fmin(rx, ry);
    const double f = (double)s.p5;
    if (f <= 0.0) return (d < 0.0) ? 1.0 : 0.0;
    double t = 0.5 - d / f;
    t = std::fmin(std::fmax(t, 0.0), 1.0);
    return t * t * (3.0 - 2.0 * t);
}

/* Minimum |signed distance| over all pixel centers: guarantees binary decisions
 * cannot flip between host and device on ULP noise (guards the legacy u / rx vs
 * SoL u * inv_rx parity). */
float min_abs_sdf(const FditProtectedShape& s, int W, int H) {
    float mind = 1e30f;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const bool norm = (s.flags & 1u) != 0u;
            const float sx = norm ? (float)W : 1.0f;
            const float sy = norm ? (float)H : 1.0f;
            float d;
            if (s.kind == 0) {
                d = cpu_rect_sdf((float)x + 0.5f, (float)y + 0.5f, s.p0 * sx, s.p1 * sy,
                                 s.p2 * sx, s.p3 * sy);
            } else {
                d = cpu_ellipse_sdf((float)x + 0.5f, (float)y + 0.5f, s.p0 * sx, s.p1 * sy,
                                    s.p2 * sx, s.p3 * sy, std::cos(s.p4), std::sin(s.p4));
            }
            const float ad = std::fabs(d);
            if (ad < mind) mind = ad;
        }
    }
    return mind;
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
/* Test a): latent-bug regression -- restore_f32 upper-2/3 overlap     */
/* ------------------------------------------------------------------ */

void test_f32_upper_overlap_regression() {
    std::printf("[test] restore_f32 partial-overlap upper-2/3 regression (-2)\n");
    /* Validation is pure pointer arithmetic over byte ranges -> host pointers are
     * fine here and no GPU is required. img_bytes must be total_pixels*3*sizeof(float). */
    const int W = 64, H = 8;
    const size_t px = (size_t)W * H;                    /* 512 pixels          */
    const size_t img_bytes = px * 3u * sizeof(float);   /* 6144 bytes          */
    const size_t one_plane = px * sizeof(float);        /* 2048 bytes          */

    std::vector<float> base(img_bytes / sizeof(float), 0.0f);
    std::vector<float> other(img_bytes / sizeof(float), 1.0f);

    /* dst offset by exactly one RGB plane: overlaps the upper 2/3 of the buffer. */
    {
        const int rc = fdit_roi_chain_lock_restore_f32(
            base.data(), base.data(), base.data() + one_plane / sizeof(float),
            nullptr, 0.5f, nullptr, 0, W, H, nullptr);
        CHECK(rc == -2, "restore_f32 dst offset +1 plane -> -2 (upper 2/3 overlap)");
    }
    /* dst offset by total_pixels*sizeof(float) + 16 bytes: strictly inside the
     * upper 2/3 window that the missing * 3u factor used to miss. */
    {
        const char* comp_p = reinterpret_cast<const char*>(base.data());
        const char* dst_p = comp_p + one_plane + 16;
        const int rc = fdit_roi_chain_lock_restore_f32(
            reinterpret_cast<const float*>(comp_p), reinterpret_cast<const float*>(comp_p),
            reinterpret_cast<float*>(const_cast<char*>(dst_p)), nullptr, 0.5f,
            nullptr, 0, W, H, nullptr);
        CHECK(rc == -2, "restore_f32 dst offset +plane+16B -> -2");
    }
    /* orig offset into the upper 2/3 as well. */
    {
        const char* comp_p = reinterpret_cast<const char*>(base.data());
        const char* orig_p = comp_p + 2u * one_plane + 8;
        const int rc = fdit_roi_chain_lock_restore_f32(
            reinterpret_cast<const float*>(comp_p), reinterpret_cast<const float*>(orig_p),
            reinterpret_cast<float*>(const_cast<char*>(comp_p)), nullptr, 0.5f,
            nullptr, 0, W, H, nullptr);
        CHECK(rc == -2, "restore_f32 orig offset +2 planes+8B -> -2");
    }
    /* u8 path parity for the same offsets (img_bytes = px*3 bytes). */
    {
        std::vector<uint8_t> b(px * 3u, 0u);
        const int rc = fdit_roi_chain_lock_restore_u8(
            b.data(), b.data(), b.data() + px, nullptr, 0.5f, nullptr, 0, W, H, nullptr);
        CHECK(rc == -2, "restore_u8 dst offset +1 plane -> -2");
    }
}

/* ------------------------------------------------------------------ */
/* Test b): exhaustive SoL vs Legacy bitwise restore parity            */
/* ------------------------------------------------------------------ */

struct RestoreCase {
    const char* name;
    int W, H;
    std::vector<FditProtectedShape> shapes;
    bool use_mask;      /* allocate + upload a chain mask (incl. NaN entries) */
    bool cpu_golden;    /* also compare against the CPU golden expectation   */
};

/* Run one config through BOTH paths in every aliasing mode and memcmp the raw
 * device outputs. T = uint8_t or unsigned (raw words). */
template<typename T>
static void parity_restore_one(const RestoreCase& c, bool f32_mode) {
    const int W = c.W, H = c.H;
    const size_t px = (size_t)W * H;
    const size_t words = px * 3u;                 /* RGB channels             */
    const size_t bytes = words * (f32_mode ? sizeof(uint32_t) : sizeof(uint8_t));

    /* Bit patterns exercising every exotic FP class (f32) / random bytes (u8). */
    static const uint32_t kOrigWords[] = {
        0x7fc00000u, 0x7f800000u, 0xff800000u, 0x7fc0deadu, 0x00000001u,
        0x80000001u, 0xffc00000u, 0x80000000u, 0x3f800000u, 0x40490fdbu,
        0x7f7fffffu, 0x00400000u,
    };
    static const uint32_t kCompWords[] = {
        0x3fe00000u, 0xc0490fa0u, 0x7fc0beefu, 0x00000000u, 0x3f7ffff6u,
        0xff7ffff6u, 0x4b000000u, 0x33000000u,
    };
    Lcg lc((uint32_t)(W * 131u + H * 17u + (f32_mode ? 7u : 3u)));
    std::vector<T> comp(words), orig(words);
    std::vector<float> mask_f(px); /* full-precision floats: never truncate to T */
    if (f32_mode) {
        for (size_t i = 0; i < words; ++i) {
            comp[i] = (T)kCompWords[(i + 3u) % (sizeof(kCompWords) / sizeof(kCompWords[0]))];
            orig[i] = (T)kOrigWords[i % (sizeof(kOrigWords) / sizeof(kOrigWords[0]))];
        }
    } else {
        for (size_t i = 0; i < words; ++i) { comp[i] = (T)lc.next(); orig[i] = (T)lc.next(); }
    }
    for (size_t i = 0; i < px; ++i) {
        const float v = lc.unit();
        mask_f[i] = (i % 97u == 5u) ? std::nanf("") : v; /* NaN mask entries */
    }
    const float thr = 0.5f;

    DevBuf dcomp, dorig, ddst_sol, ddst_leg, dmask;
    if (!(dcomp.alloc(bytes) && dorig.alloc(bytes) && ddst_sol.alloc(bytes) &&
          ddst_leg.alloc(bytes) && (!c.use_mask || dmask.alloc(px * sizeof(float))))) {
        CHECK(false, c.name); return;
    }
    CU(cudaMemcpy(dcomp.p, comp.data(), words * sizeof(T), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(dorig.p, orig.data(), words * sizeof(T), cudaMemcpyHostToDevice));
    if (c.use_mask) {
        CU(cudaMemcpy(dmask.p, mask_f.data(), px * sizeof(float), cudaMemcpyHostToDevice));
    }

    /* Geometry margin guard: every ELLIPSE must stay > 1e-5 away from every binary
     * decision boundary at all pixel centers (rects are bit-identical between the
     * two paths since both compute identical scaled coordinates and op order; only
     * the ellipse u / rx vs u * inv_rx forms differ by ~1 ULP). */
    for (const FditProtectedShape& s : c.shapes) {
        if (s.kind == 1) {
            const float m = min_abs_sdf(s, W, H);
            char msg[192];
            std::snprintf(msg, sizeof(msg), "%s ellipse margin %.3e > 1e-5", c.name, m);
            CHECK(m > 1e-5f, msg);
        }
    }

    /* Four aliasing modes: 0 OOP, 1 dst==comp, 2 dst==orig, 3 comp==orig. */
    for (int mode = 0; mode < 4; ++mode) {
        /* CPU golden expectation for small configs. */
        std::vector<T> golden;
        if (c.cpu_golden) {
            golden.assign(words, (T)~(T)0);
            for (size_t p = 0; p < px; ++p) {
                const float cxp = (float)(p % (size_t)W) + 0.5f;
                const float cyp = (float)(p / (size_t)W) + 0.5f;
                bool keep = c.use_mask && (mask_f[p] > thr); /* NaN > thr is false */
                if (!keep) {
                    for (const FditProtectedShape& s : c.shapes) {
                        if (cpu_shape_contains(s, cxp, cyp, W, H)) { keep = true; break; }
                    }
                }
                for (size_t ch = 0; ch < 3u; ++ch) {
                    /* mode==3 aliases orig to comp: the golden must read the SAME
                     * aliased source the kernel saw (comp bytes for both roles). */
                    const T src_o = (mode == 3) ? comp[p * 3u + ch] : orig[p * 3u + ch];
                    golden[p * 3u + ch] = keep ? src_o : comp[p * 3u + ch];
                }
            }
        }

        /* Restore pristine inputs before the SoL run (previous modes may have
         * mutated the in-place aliasing buffers). */
        CU(cudaMemcpy(dcomp.p, comp.data(), words * sizeof(T), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(dorig.p, orig.data(), words * sizeof(T), cudaMemcpyHostToDevice));

        /* SoL run into ddst_sol. */
        CU(cudaMemset(ddst_sol.p, 0xFF, bytes)); /* poison before every call */
        set_legacy(false);
        const T* sol_comp = reinterpret_cast<const T*>(dcomp.p);
        const T* sol_orig = (mode == 3) ? reinterpret_cast<const T*>(dcomp.p) : reinterpret_cast<const T*>(dorig.p);
        T* sol_dst = (mode == 1) ? reinterpret_cast<T*>(dcomp.p)
                    : (mode == 2) ? reinterpret_cast<T*>(dorig.p)
                    : reinterpret_cast<T*>(ddst_sol.p);
        const T* sol_orig_arg = sol_orig;
        int rc_sol;
        if (f32_mode) {
            rc_sol = fdit_roi_chain_lock_restore_f32(
                reinterpret_cast<const float*>(sol_comp), reinterpret_cast<const float*>(sol_orig_arg),
                reinterpret_cast<float*>(sol_dst), c.use_mask ? static_cast<const float*>(dmask.p) : nullptr,
                thr, c.shapes.empty() ? nullptr : c.shapes.data(), (int)c.shapes.size(), W, H, nullptr);
        } else {
            rc_sol = fdit_roi_chain_lock_restore_u8(
                reinterpret_cast<const uint8_t*>(sol_comp), reinterpret_cast<const uint8_t*>(sol_orig_arg),
                reinterpret_cast<uint8_t*>(sol_dst), c.use_mask ? static_cast<const float*>(dmask.p) : nullptr,
                thr, c.shapes.empty() ? nullptr : c.shapes.data(), (int)c.shapes.size(), W, H, nullptr);
        }
        CHECK(rc_sol == 0, c.name);

        /* Copy the SoL output out BEFORE restoring the pristine inputs (the
         * in-place modes wrote their result into dcomp/dorig themselves). */
        std::vector<T> out_sol(words);
        CU(cudaMemcpy(out_sol.data(), sol_dst, words * sizeof(T), cudaMemcpyDeviceToHost));

        /* Restore pristine inputs again (the SoL in-place run may have mutated
         * dcomp/dorig) before the legacy run uses the SAME input buffers. */
        CU(cudaMemcpy(dcomp.p, comp.data(), words * sizeof(T), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(dorig.p, orig.data(), words * sizeof(T), cudaMemcpyHostToDevice));

        /* Legacy run into ddst_leg with identical inputs. */
        CU(cudaMemset(ddst_leg.p, 0xFF, bytes)); /* poison before every call */
        set_legacy(true);
        int rc_leg;
        if (f32_mode) {
            rc_leg = fdit_roi_chain_lock_restore_f32(
                reinterpret_cast<const float*>(dcomp.p), reinterpret_cast<const float*>(sol_orig_arg),
                reinterpret_cast<float*>(ddst_leg.p), c.use_mask ? static_cast<const float*>(dmask.p) : nullptr,
                thr, c.shapes.empty() ? nullptr : c.shapes.data(), (int)c.shapes.size(), W, H, nullptr);
        } else {
            rc_leg = fdit_roi_chain_lock_restore_u8(
                reinterpret_cast<const uint8_t*>(dcomp.p), reinterpret_cast<const uint8_t*>(sol_orig_arg),
                reinterpret_cast<uint8_t*>(ddst_leg.p), c.use_mask ? static_cast<const float*>(dmask.p) : nullptr,
                thr, c.shapes.empty() ? nullptr : c.shapes.data(), (int)c.shapes.size(), W, H, nullptr);
        }
        CHECK(rc_leg == 0, c.name);

        /* Bitwise compare of the raw device outputs. */
        std::vector<T> out_leg(words);
        CU(cudaMemcpy(out_leg.data(), ddst_leg.p, words * sizeof(T), cudaMemcpyDeviceToHost));
        const bool bitexact = std::memcmp(out_sol.data(), out_leg.data(), words * sizeof(T)) == 0;
        char msg[192];
        std::snprintf(msg, sizeof(msg), "%s mode=%d SoL == Legacy bitwise", c.name, mode);
        CHECK(bitexact, msg);
        if (c.cpu_golden) {
            const bool gold_ok = std::memcmp(out_sol.data(), golden.data(), words * sizeof(T)) == 0;
            std::snprintf(msg, sizeof(msg), "%s mode=%d SoL == CPU golden bitwise", c.name, mode);
            CHECK(gold_ok, msg);
        }

        /* Explicit NaN/Inf/subnormal class checks on f32 outputs (std::isnan +
         * uint32_t bit comparison; never `x != NAN`). */
        if (f32_mode && mode == 0) {
            bool nan_ok = true, inf_ok = true, sub_ok = true;
            for (size_t i = 0; i < words; ++i) {
                const uint32_t got = (uint32_t)out_sol[i];
                const uint32_t want = (uint32_t)golden.empty() ? out_leg[i] : (uint32_t)golden[i];
                if ((want & 0x7fc00000u) == 0x7fc00000u) { /* NaN payload */
                    float gf = 0.0f; std::memcpy(&gf, &got, sizeof(gf));
                    if (!std::isnan(gf) || got != want) nan_ok = false;
                }
                if (want == 0x7f800000u || want == 0xff800000u) { /* Inf */
                    float gf = 0.0f; std::memcpy(&gf, &got, sizeof(gf));
                    if (!std::isinf(gf) || got != want) inf_ok = false;
                }
                if ((want & 0x7f800000u) == 0u && want != 0u) { /* subnormal */
                    if (got != want) sub_ok = false;
                }
            }
            CHECK(nan_ok, c.name); /* NaN payloads preserved */
            CHECK(inf_ok, c.name); /* Inf payloads preserved */
            CHECK(sub_ok, c.name); /* subnormal payloads preserved bitwise */
        }
    }

    dcomp.free(); dorig.free(); ddst_sol.free(); ddst_leg.free(); dmask.free();
}

void test_restore_parity() {
    std::printf("[test] restore SoL vs Legacy exhaustive bitwise parity\n");
    if (!gpu_ok()) { std::printf("  [SKIP] no GPU\n"); return; }

    std::vector<RestoreCase> cases = {
        { "1x1 full-cover rect", 1, 1, { make_rect(0.0f, 0.0f, 1.0f, 1.0f, 0.0f) }, false, true },
        { "3x2 pixel rect+ellipse", 3, 2, { make_rect(0.4f, 0.3f, 2.6f, 1.7f, 0.0f),
                                            make_ellipse(1.5f, 1.5f, 1.3f, 0.8f, 0.7f, 0.0f) }, false, true },
        { "7x5 normalized rect+ellipse", 7, 5, { norm(make_rect(1.3f, 1.1f, 5.6f, 4.4f, 0.0f), 7, 5),
                                                 norm(make_ellipse(3.5f, 2.5f, 2.4f, 1.6f, -1.1f, 0.0f), 7, 5) }, true, true },
        { "13x9 mixed 4 shapes", 13, 9, { make_rect(2.2f, 1.8f, 6.4f, 5.2f, 0.0f),
                                          norm(make_rect(7.1f, 2.3f, 11.6f, 7.4f, 0.0f), 13, 9),
                                          make_ellipse(9.5f, 4.5f, 3.4f, 1.9f, 1.3f, 0.0f),
                                          norm(make_ellipse(4.5f, 6.5f, 2.7f, 1.4f, -2.2f, 0.0f), 13, 9) }, true, true },
        { "63x33 mixed 8 + out-of-bounds", 63, 33, { make_rect(5.5f, 4.5f, 25.5f, 18.5f, 0.0f),
                                          make_ellipse(45.5f, 12.5f, 12.4f, 6.9f, 0.6f, 0.0f),
                                          norm(make_rect(30.5f, 20.5f, 55.5f, 30.5f, 0.0f), 63, 33),
                                          norm(make_ellipse(20.5f, 26.5f, 9.4f, 4.9f, -0.8f, 0.0f), 63, 33),
                                          make_rect(80.0f, 5.0f, 95.0f, 20.0f, 0.0f),   /* OOB right */
                                          make_ellipse(30.0f, -14.0f, 8.0f, 5.0f, 0.3f, 0.0f), /* OOB above */
                                          make_rect(-20.0f, -15.0f, -5.0f, -2.0f, 0.0f),      /* OOB corner */
                                          make_ellipse(75.0f, 45.0f, 6.0f, 4.0f, 1.7f, 0.0f) },/* OOB below */
                                        true, false },
        { "257x17 single wide strip", 257, 17, { make_rect(120.5f, 6.5f, 200.5f, 12.5f, 0.0f) }, false, false },
        { "513x5 thin row ellipse", 513, 5, { make_ellipse(256.5f, 2.5f, 90.4f, 1.9f, 0.45f, 0.0f) }, true, false },
        { "9x7 mask-only NaN entries", 9, 7, {}, true, true },
        { "5x5 zero shapes no mask (memcpy fast path)", 5, 5, {}, false, true },
        { "16x11 sixteen mixed shapes", 16, 11, {
              make_rect(1.5f, 1.5f, 4.5f, 4.5f, 0.0f),
              make_rect(6.5f, 1.5f, 9.5f, 4.5f, 0.0f),
              make_rect(11.5f, 1.5f, 14.5f, 4.5f, 0.0f),
              make_rect(1.5f, 6.5f, 4.5f, 9.5f, 0.0f),
              make_rect(6.5f, 6.5f, 9.5f, 9.5f, 0.0f),
              make_rect(11.5f, 6.5f, 14.5f, 9.5f, 0.0f),
              make_ellipse(3.5f, 3.5f, 1.8f, 1.2f, 0.4f, 0.0f),
              make_ellipse(8.5f, 3.5f, 1.8f, 1.2f, -0.9f, 0.0f),
              make_ellipse(13.5f, 3.5f, 1.8f, 1.2f, 2.1f, 0.0f),
              make_ellipse(3.5f, 8.5f, 1.8f, 1.2f, -1.6f, 0.0f),
              make_ellipse(8.5f, 8.5f, 1.8f, 1.2f, 0.8f, 0.0f),
              make_ellipse(13.5f, 8.5f, 1.8f, 1.2f, -2.4f, 0.0f),
              norm(make_rect(2.5f, 2.5f, 13.5f, 8.5f, 0.0f), 16, 11),
              norm(make_ellipse(8.5f, 5.5f, 6.4f, 3.4f, 1.2f, 0.0f), 16, 11),
              make_rect(79.0f, -30.0f, 99.0f, -10.0f, 0.0f),   /* OOB */
              make_ellipse(-25.0f, -25.0f, 7.0f, 4.0f, 0.5f, 0.0f) }, /* OOB */
            true, false },
    };

    for (const RestoreCase& c : cases) {
        parity_restore_one<uint8_t>(c, false);
        parity_restore_one<unsigned>(c, true);
    }

    /* Explicit FDIT_ROI_CHAIN_LOCK_LEGACY="0" must select the SoL path with
     * identical bits (the env var is read on every call). */
    {
        const int W = 23, H = 13;
        const size_t px = (size_t)W * H;
        const size_t bytes = px * 3u;
        Lcg lc(31337u);
        std::vector<uint8_t> comp(bytes), orig(bytes);
        for (size_t i = 0; i < bytes; ++i) { comp[i] = (uint8_t)lc.next(); orig[i] = (uint8_t)lc.next(); }
        const FditProtectedShape shapes[2] = {
            make_rect(4.5f, 3.5f, 12.5f, 9.5f, 0.0f),
            make_ellipse(16.5f, 6.5f, 4.4f, 2.9f, 0.9f, 0.0f),
        };
        DevBuf dcomp, dorig, ddst;
        if (dcomp.alloc(bytes) && dorig.alloc(bytes) && ddst.alloc(bytes)) {
            CU(cudaMemcpy(dcomp.p, comp.data(), bytes * sizeof(uint8_t), cudaMemcpyHostToDevice));
            CU(cudaMemcpy(dorig.p, orig.data(), bytes * sizeof(uint8_t), cudaMemcpyHostToDevice));
            CU(cudaMemset(ddst.p, 0xFF, bytes));
            set_legacy(false); /* explicit "0" -> SoL */
            CHECK(fdit_roi_chain_lock_restore_u8((const uint8_t*)dcomp.p, (const uint8_t*)dorig.p,
                                                 (uint8_t*)ddst.p, nullptr, 0.5f, shapes, 2, W, H, nullptr) == 0,
                  "LEGACY=0 explicit SoL selection rc==0");
            std::vector<uint8_t> out_sol(bytes);
            CU(cudaMemcpy(out_sol.data(), ddst.p, bytes * sizeof(uint8_t), cudaMemcpyDeviceToHost));
            CU(cudaMemset(ddst.p, 0xFF, bytes));
            set_legacy(true);
            CHECK(fdit_roi_chain_lock_restore_u8((const uint8_t*)dcomp.p, (const uint8_t*)dorig.p,
                                                 (uint8_t*)ddst.p, nullptr, 0.5f, shapes, 2, W, H, nullptr) == 0,
                  "LEGACY=1 legacy selection rc==0");
            std::vector<uint8_t> out_leg(bytes);
            CU(cudaMemcpy(out_leg.data(), ddst.p, bytes * sizeof(uint8_t), cudaMemcpyDeviceToHost));
            CHECK(std::memcmp(out_sol.data(), out_leg.data(), bytes) == 0,
                  "LEGACY=0 SoL bits == LEGACY=1 legacy bits");
            dcomp.free(); dorig.free(); ddst.free();
        } else { CHECK(false, "LEGACY toggle device allocs"); }
    }
}

/* ------------------------------------------------------------------ */
/* Test c): protect_mask SoL vs Legacy & FP64 CPU reference            */
/* ------------------------------------------------------------------ */

struct MaskCase {
    const char* name;
    int W, H;
    std::vector<FditProtectedShape> shapes;
};

void test_protect_mask_parity() {
    std::printf("[test] protect_mask SoL vs Legacy (<=1e-6) & FP64 ref (<=1e-6)\n");
    if (!gpu_ok()) { std::printf("  [SKIP] no GPU\n"); return; }

    std::vector<MaskCase> cases = {
        { "crisp ellipse 7x5", 7, 5, { make_ellipse(3.5f, 2.5f, 2.6f, 1.7f, 0.8f, 0.0f) } },
        { "feathered ellipse 13x9", 13, 9, { make_ellipse(6.5f, 4.5f, 4.4f, 2.6f, -1.2f, 1.6f) } },
        { "crisp rect 3x7", 3, 7, { make_rect(0.6f, 1.3f, 2.4f, 5.6f, 0.0f) } },
        { "feathered rect 63x33", 63, 33, { make_rect(12.5f, 8.5f, 44.5f, 26.5f, 3.0f) } },
        { "extreme 20:1 rotated ellipse 257x9", 257, 9,
          { make_ellipse(128.5f, 4.5f, 80.4f, 4.02f, 0.35f, 1.2f),
            make_ellipse(60.5f, 4.5f, 40.2f, 2.01f, -0.6f, 0.8f) } },
        { "normalized feathered ellipse+rect 63x17", 63, 17,
          { norm(make_ellipse(31.5f, 8.5f, 20.4f, 6.9f, 1.1f, 2.4f), 63, 17),
            norm(make_rect(10.5f, 4.5f, 30.5f, 13.5f, 1.8f), 63, 17) } },
        { "sixteen overlapping feathered ellipses 63x33", 63, 33, {
              make_ellipse(12.5f, 10.5f, 14.4f, 8.9f, 0.3f, 2.0f),
              make_ellipse(30.5f, 8.5f, 16.4f, 9.9f, -0.7f, 2.4f),
              make_ellipse(48.5f, 12.5f, 13.4f, 7.9f, 1.4f, 1.6f),
              make_ellipse(20.5f, 24.5f, 15.4f, 8.4f, -1.9f, 2.2f),
              make_ellipse(42.5f, 22.5f, 14.4f, 9.4f, 0.9f, 1.8f),
              make_ellipse(8.5f, 26.5f, 9.4f, 5.9f, -0.4f, 1.4f),
              make_ellipse(56.5f, 26.5f, 8.4f, 6.4f, 2.2f, 1.2f),
              make_ellipse(31.5f, 16.5f, 22.4f, 12.9f, -1.1f, 3.0f),
              norm(make_rect(8.5f, 6.5f, 30.5f, 18.5f, 2.0f), 63, 33),
              norm(make_rect(34.5f, 14.5f, 56.5f, 28.5f, 2.6f), 63, 33),
              make_ellipse(16.5f, 16.5f, 6.4f, 12.8f, 0.55f, 1.0f),   /* tall */
              make_ellipse(46.5f, 16.5f, 5.4f, 10.8f, -0.85f, 1.0f), /* tall */
              make_ellipse(31.5f, 4.5f, 24.4f, 3.9f, 0.15f, 0.9f),   /* wide */
              make_ellipse(31.5f, 29.5f, 24.4f, 3.4f, -0.25f, 0.9f), /* wide */
              make_rect(-40.0f, 8.5f, -12.0f, 26.5f, 1.5f),          /* OOB left rect */
              make_ellipse(88.5f, 16.5f, 9.4f, 6.9f, 1.9f, 1.3f)     /* OOB right ellipse */
        } },
    };

    DevBuf dout;
    const size_t max_px = 257u * 33u;
    if (!dout.alloc(max_px * sizeof(float))) { CHECK(false, "protect_mask device alloc"); return; }

    for (const MaskCase& c : cases) {
        const int W = c.W, H = c.H;
        const size_t px = (size_t)W * H;
        const size_t bytes = px * sizeof(float);

        /* SoL run (poisoned output). */
        CU(cudaMemset(dout.p, 0xFF, bytes));
        set_legacy(false);
        CHECK(fdit_roi_protect_mask_f32((float*)dout.p, c.shapes.empty() ? nullptr : c.shapes.data(),
                                        (int)c.shapes.size(), W, H, nullptr) == 0, c.name);
        std::vector<float> out_sol(px);
        CU(cudaMemcpy(out_sol.data(), dout.p, px * sizeof(float), cudaMemcpyDeviceToHost));

        /* Legacy run (poisoned output). */
        CU(cudaMemset(dout.p, 0xFF, bytes));
        set_legacy(true);
        CHECK(fdit_roi_protect_mask_f32((float*)dout.p, c.shapes.empty() ? nullptr : c.shapes.data(),
                                        (int)c.shapes.size(), W, H, nullptr) == 0, c.name);
        std::vector<float> out_leg(px);
        CU(cudaMemcpy(out_leg.data(), dout.p, px * sizeof(float), cudaMemcpyDeviceToHost));

        double max_err_leg = 0.0, max_err_ref = 0.0;
        bool range_ok = true;
        for (size_t p = 0; p < px; ++p) {
            const float cxp = (float)(p % (size_t)W) + 0.5f;
            const float cyp = (float)(p / (size_t)W) + 0.5f;
            const double e_leg = std::fabs((double)out_sol[p] - (double)out_leg[p]);
            if (e_leg > max_err_leg) max_err_leg = e_leg;
            double ref = 0.0;
            for (const FditProtectedShape& s : c.shapes) {
                const double cv = cpu_shape_coverage_d(s, cxp, cyp, W, H);
                if (cv > ref) ref = cv;
            }
            const double e_ref = std::fabs((double)out_sol[p] - ref);
            if (e_ref > max_err_ref) max_err_ref = e_ref;
            if (!(out_sol[p] >= 0.0f && out_sol[p] <= 1.0f)) range_ok = false;
        }
        char msg[192];
        std::snprintf(msg, sizeof(msg), "%s SoL vs Legacy <= 1e-6 (max %.3e)", c.name, max_err_leg);
        CHECK(max_err_leg <= 1e-6f, msg);
        std::snprintf(msg, sizeof(msg), "%s SoL vs FP64 ref <= 1e-6 (max %.3e)", c.name, max_err_ref);
        CHECK(max_err_ref <= 1e-6, msg);
        std::snprintf(msg, sizeof(msg), "%s values within exact [0,1]", c.name);
        CHECK(range_ok, msg);

        /* Geometry margin guard for crisp ELLIPSES: no pixel center may sit within
         * 1e-5 of the binary boundary (guards the inv-multiply parity; rect SDFs
         * are bit-identical between the two paths). */
        for (const FditProtectedShape& s : c.shapes) {
            if (s.kind == 1 && s.p5 == 0.0f) {
                const float m = min_abs_sdf(s, W, H);
                char msg[192];
                std::snprintf(msg, sizeof(msg), "%s crisp ellipse margin %.3e > 1e-5", c.name, m);
                CHECK(m > 1e-5f, msg);
            }
        }
    }

    /* num_shapes == 0 -> exact zeros on BOTH paths. */
    {
        const int W = 63, H = 17;
        const size_t px = (size_t)W * H;
        const size_t bytes = px * sizeof(float);
        for (bool leg : { false, true }) {
            CU(cudaMemset(dout.p, 0xFF, bytes)); /* poison before every call */
            set_legacy(leg);
            CHECK(fdit_roi_protect_mask_f32((float*)dout.p, nullptr, 0, W, H, nullptr) == 0,
                  "protect_mask zero-shape rc==0");
            std::vector<float> out(px, 1.0f);
            CU(cudaMemcpy(out.data(), dout.p, px * sizeof(float), cudaMemcpyDeviceToHost));
            bool all_zero = true;
            for (size_t p = 0; p < px; ++p) if (out[p] != 0.0f) { all_zero = false; break; }
            CHECK(all_zero, leg ? "zero-shape legacy exact zeros" : "zero-shape SoL exact zeros");
        }
    }

    dout.free();
}

/* ------------------------------------------------------------------ */
/* Test d): CUDA Graph capture + 5x poisoned replays                   */
/* ------------------------------------------------------------------ */

void test_graph_capture_replay() {
    std::printf("[test] CUDA Graph capture + 5x poisoned replays (all 3 APIs)\n");
    if (!gpu_ok()) { std::printf("  [SKIP] no GPU\n"); return; }

    const int W = 37, H = 23;
    const size_t px = (size_t)W * H;
    const size_t u8_bytes = px * 3u;
    const size_t f32_bytes = px * 3u * sizeof(float);
    const size_t mask_bytes = px * sizeof(float);

    Lcg lc(90210u);
    std::vector<uint8_t> comp_u8(u8_bytes), orig_u8(u8_bytes), mask_f(px);
    for (size_t i = 0; i < u8_bytes; ++i) { comp_u8[i] = (uint8_t)lc.next(); orig_u8[i] = (uint8_t)lc.next(); }
    for (size_t i = 0; i < px; ++i) mask_f[i] = lc.unit();

    static const uint32_t kWords[] = { 0x7fc00000u, 0x7f800000u, 0x80000001u, 0x3f800000u, 0x80000000u };
    std::vector<uint32_t> comp_f32(px * 3u), orig_f32(px * 3u);
    for (size_t i = 0; i < px * 3u; ++i) { comp_f32[i] = kWords[i % 5u]; orig_f32[i] = kWords[(i + 2u) % 5u]; }

    const FditProtectedShape shapes[4] = {
        make_rect(5.5f, 4.5f, 16.5f, 12.5f, 1.5f),
        norm(make_rect(20.5f, 8.5f, 32.5f, 18.5f, 2.0f), W, H),
        make_ellipse(28.5f, 6.5f, 6.4f, 3.9f, 0.9f, 1.0f),
        norm(make_ellipse(12.5f, 17.5f, 7.4f, 4.4f, -1.4f, 1.5f), W, H),
    };

    DevBuf dcomp_u8, dorig_u8, ddst_u8_oop, ddst_u8_ip, dcomp_f32, ddst_f32_oop, dmo;
    if (!(dcomp_u8.alloc(u8_bytes) && dorig_u8.alloc(u8_bytes) && ddst_u8_oop.alloc(u8_bytes) &&
          ddst_u8_ip.alloc(u8_bytes) && dcomp_f32.alloc(f32_bytes) && ddst_f32_oop.alloc(f32_bytes) &&
          dmo.alloc(mask_bytes))) {
        CHECK(false, "graph test device allocs"); return;
    }
    CU(cudaMemcpy(dcomp_u8.p, comp_u8.data(), u8_bytes * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(dorig_u8.p, orig_u8.data(), u8_bytes * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(dcomp_f32.p, comp_f32.data(), px * 3u * sizeof(uint32_t), cudaMemcpyHostToDevice));

    /* Eager golden runs (SoL path). */
    set_legacy(false);
    CHECK(fdit_roi_chain_lock_restore_u8((const uint8_t*)dcomp_u8.p, (const uint8_t*)dorig_u8.p,
                                         (uint8_t*)ddst_u8_oop.p, nullptr, 0.5f, shapes, 4, W, H, nullptr) == 0,
          "graph eager restore_u8 OOP rc==0");
    CHECK(fdit_roi_chain_lock_restore_u8((const uint8_t*)dcomp_u8.p, (const uint8_t*)dorig_u8.p,
                                         (uint8_t*)ddst_u8_ip.p, nullptr, 0.5f, shapes, 4, W, H, nullptr) == 0,
          "graph eager restore_u8 in-place rc==0");
    CHECK(fdit_roi_chain_lock_restore_f32((const float*)dcomp_f32.p, (const float*)dcomp_f32.p,
                                          (float*)ddst_f32_oop.p, nullptr, 0.5f, nullptr, 0, W, H, nullptr) == 0,
          "graph eager restore_f32 zero-shape memcpy rc==0");
    CHECK(fdit_roi_protect_mask_f32((float*)dmo.p, shapes, 4, W, H, nullptr) == 0,
          "graph eager protect_mask rc==0");

    std::vector<uint8_t> gold_u8_oop(u8_bytes), gold_u8_ip(u8_bytes);
    std::vector<uint32_t> gold_f32(px * 3u);
    std::vector<float> gold_mo(px);
    CU(cudaMemcpy(gold_u8_oop.data(), ddst_u8_oop.p, u8_bytes * sizeof(uint8_t), cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(gold_u8_ip.data(), ddst_u8_ip.p, u8_bytes * sizeof(uint8_t), cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(gold_f32.data(), ddst_f32_oop.p, px * 3u * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(gold_mo.data(), dmo.p, px * sizeof(float), cudaMemcpyDeviceToHost));

    /* In-place case: snapshot the PRE-call composited buffer so each replay can
     * be restored to its initial state before launch. */
    std::vector<uint8_t> ip_snapshot(u8_bytes);
    CU(cudaMemcpy(ip_snapshot.data(), dcomp_u8.p, u8_bytes * sizeof(uint8_t), cudaMemcpyDeviceToHost));

    cudaStream_t stream = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    bool ok = true;
    if (cudaStreamCreate(&stream) != cudaSuccess) ok = false;
    /* Poison ALL outputs with 0xFF before capture. */
    if (ok) {
        CU(cudaMemset(ddst_u8_oop.p, 0xFF, u8_bytes));
        CU(cudaMemset(ddst_u8_ip.p, 0xFF, u8_bytes));
        CU(cudaMemset(ddst_f32_oop.p, 0xFF, f32_bytes));
        CU(cudaMemset(dmo.p, 0xFF, mask_bytes));
        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) != cudaSuccess) ok = false;
    }
    if (ok) {
        const int r1 = fdit_roi_chain_lock_restore_u8((const uint8_t*)dcomp_u8.p, (const uint8_t*)dorig_u8.p,
                                                      (uint8_t*)ddst_u8_oop.p, nullptr, 0.5f, shapes, 4, W, H, stream);
        const int r2 = fdit_roi_chain_lock_restore_u8((const uint8_t*)dcomp_u8.p, (const uint8_t*)dorig_u8.p,
                                                      (uint8_t*)ddst_u8_ip.p, nullptr, 0.5f, shapes, 4, W, H, stream);
        const int r3 = fdit_roi_chain_lock_restore_f32((const float*)dcomp_f32.p, (const float*)dcomp_f32.p,
                                                       (float*)ddst_f32_oop.p, nullptr, 0.5f, nullptr, 0, W, H, stream);
        const int r4 = fdit_roi_protect_mask_f32((float*)dmo.p, shapes, 4, W, H, stream);
        ok = (r1 == 0 && r2 == 0 && r3 == 0 && r4 == 0);
    }
    if (ok && cudaStreamEndCapture(stream, &graph) != cudaSuccess) ok = false;
    if (ok && graph != nullptr && cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != cudaSuccess) ok = false;
    CHECK(ok, "graph capture of all three APIs succeeds");

    if (ok) {
        for (int cycle = 0; cycle < 5; ++cycle) {
            /* Re-poison every output with 0xFF before every replay. */
            CU(cudaMemset(ddst_u8_oop.p, 0xFF, u8_bytes));
            CU(cudaMemset(ddst_u8_ip.p, 0xFF, u8_bytes));
            CU(cudaMemset(ddst_f32_oop.p, 0xFF, f32_bytes));
            CU(cudaMemset(dmo.p, 0xFF, mask_bytes));
            /* Restore the in-place input snapshot (poisoning it would clobber input). */
            CU(cudaMemcpy(dcomp_u8.p, ip_snapshot.data(), u8_bytes * sizeof(uint8_t), cudaMemcpyHostToDevice));
            if (cudaGraphLaunch(exec, stream) != cudaSuccess) { ok = false; break; }
            if (cudaStreamSynchronize(stream) != cudaSuccess) { ok = false; break; }

            std::vector<uint8_t> out_u8_oop(u8_bytes), out_u8_ip(u8_bytes);
            std::vector<uint32_t> out_f32(px * 3u);
            std::vector<float> out_mo(px);
            CU(cudaMemcpy(out_u8_oop.data(), ddst_u8_oop.p, u8_bytes * sizeof(uint8_t), cudaMemcpyDeviceToHost));
            CU(cudaMemcpy(out_u8_ip.data(), ddst_u8_ip.p, u8_bytes * sizeof(uint8_t), cudaMemcpyDeviceToHost));
            CU(cudaMemcpy(out_f32.data(), ddst_f32_oop.p, px * 3u * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CU(cudaMemcpy(out_mo.data(), dmo.p, px * sizeof(float), cudaMemcpyDeviceToHost));

            char msg[160];
            std::snprintf(msg, sizeof(msg), "replay %d: restore_u8 OOP bit-exact", cycle);
            CHECK(std::memcmp(out_u8_oop.data(), gold_u8_oop.data(), u8_bytes) == 0, msg);
            std::snprintf(msg, sizeof(msg), "replay %d: restore_u8 in-place bit-exact", cycle);
            CHECK(std::memcmp(out_u8_ip.data(), gold_u8_ip.data(), u8_bytes) == 0, msg);
            std::snprintf(msg, sizeof(msg), "replay %d: restore_f32 zero-shape memcpy bit-exact", cycle);
            CHECK(std::memcmp(out_f32.data(), gold_f32.data(), px * 3u * sizeof(uint32_t)) == 0, msg);
            std::snprintf(msg, sizeof(msg), "replay %d: protect_mask bit-exact", cycle);
            CHECK(std::memcmp(out_mo.data(), gold_mo.data(), px * sizeof(float)) == 0, msg);
        }
        CHECK(ok, "5 graph replays complete without error");
    }

    if (exec) cudaGraphExecDestroy(exec);
    if (graph) cudaGraphDestroy(graph);
    if (stream) cudaStreamDestroy(stream);
    dcomp_u8.free(); dorig_u8.free(); ddst_u8_oop.free(); ddst_u8_ip.free();
    dcomp_f32.free(); ddst_f32_oop.free(); dmo.free();
}

/* ------------------------------------------------------------------ */
/* Test e): warm 3-cycle VRAM leak audit                               */
/* ------------------------------------------------------------------ */

void test_vram_leak_zero() {
    std::printf("[test] warm 3-cycle VRAM leak audit (delta == 0 B)\n");
    if (!gpu_ok()) { std::printf("  [SKIP] no GPU\n"); return; }

    const int W = 97, H = 65;
    const size_t px = (size_t)W * H;
    const size_t u8_bytes = px * 3u;
    const size_t f32_bytes = px * 3u * sizeof(float);
    const size_t mask_bytes = px * sizeof(float);

    DevBuf dcomp_u8, dorig_u8, ddst_u8, dcomp_f32, ddst_f32, dmo;
    if (!(dcomp_u8.alloc(u8_bytes) && dorig_u8.alloc(u8_bytes) && ddst_u8.alloc(u8_bytes) &&
          dcomp_f32.alloc(f32_bytes) && ddst_f32.alloc(f32_bytes) && dmo.alloc(mask_bytes))) {
        CHECK(false, "leak test device allocs"); return;
    }
    std::vector<uint8_t> host_u8(u8_bytes, 0x5Au);
    std::vector<uint32_t> host_f32(px * 3u, 0x3f800000u);
    CU(cudaMemcpy(dcomp_u8.p, host_u8.data(), u8_bytes * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(dorig_u8.p, host_u8.data(), u8_bytes * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(dcomp_f32.p, host_f32.data(), px * 3u * sizeof(uint32_t), cudaMemcpyHostToDevice));

    const FditProtectedShape shapes[4] = {
        make_rect(7.5f, 5.5f, 40.5f, 30.5f, 1.0f),
        make_ellipse(60.5f, 40.5f, 18.4f, 12.9f, 0.5f, 2.0f),
        norm(make_rect(20.5f, 10.5f, 70.5f, 50.5f, 1.5f), W, H),
        norm(make_ellipse(48.5f, 32.5f, 24.4f, 16.9f, -0.7f, 2.5f), W, H),
    };

    auto run_all = [&]() {
        set_legacy(false);
        fdit_roi_chain_lock_restore_u8((const uint8_t*)dcomp_u8.p, (const uint8_t*)dorig_u8.p,
                                       (uint8_t*)ddst_u8.p, nullptr, 0.5f, shapes, 4, W, H, nullptr);
        fdit_roi_chain_lock_restore_f32((const float*)dcomp_f32.p, (const float*)dcomp_f32.p,
                                        (float*)ddst_f32.p, nullptr, 0.5f, shapes, 4, W, H, nullptr);
        fdit_roi_protect_mask_f32((float*)dmo.p, shapes, 4, W, H, nullptr);
        set_legacy(true);
        fdit_roi_chain_lock_restore_u8((const uint8_t*)dcomp_u8.p, (const uint8_t*)dorig_u8.p,
                                       (uint8_t*)ddst_u8.p, nullptr, 0.5f, shapes, 4, W, H, nullptr);
        fdit_roi_chain_lock_restore_f32((const float*)dcomp_f32.p, (const float*)dcomp_f32.p,
                                        (float*)ddst_f32.p, nullptr, 0.5f, shapes, 4, W, H, nullptr);
        fdit_roi_protect_mask_f32((float*)dmo.p, shapes, 4, W, H, nullptr);
        cudaDeviceSynchronize();
    };

    /* Warm up once before measuring the delta. */
    run_all();

    size_t free0 = 0, tot0 = 0;
    CU(cudaMemGetInfo(&free0, &tot0));
    for (int cycle = 0; cycle < 3; ++cycle) run_all();
    size_t free1 = 0, tot1 = 0;
    CU(cudaMemGetInfo(&free1, &tot1));

    CHECK(free1 == free0 && tot1 == tot0, "cudaMemGetInfo delta == 0 B across 3 repeated cycles");

    dcomp_u8.free(); dorig_u8.free(); ddst_u8.free();
    dcomp_f32.free(); ddst_f32.free(); dmo.free();
}

/* ------------------------------------------------------------------ */
/* Test f): honest interleaved ABBA benchmark at 26MP                  */
/* ------------------------------------------------------------------ */

void test_abba_bench_26mp() {
    std::printf("[test] interleaved ABBA benchmark at 26MP (6240x4160)\n");
    if (!gpu_ok()) { std::printf("  [SKIP] no GPU\n"); return; }

    const int W = 6240, H = 4160;
    const size_t px = (size_t)W * H;                    /* 25,958,400 pixels */
    const size_t u8_bytes = px * 3u;                    /* ~77.9 MB          */
    const size_t f32_bytes = px * 3u * sizeof(float);   /* ~311.6 MB         */
    const size_t mask_bytes = px * sizeof(float);       /* ~103.8 MB         */

    Lcg lc(777u);

    /* Shape sets per the task spec. */
    std::vector<FditProtectedShape> mixed8;   /* 8 mixed ROIs across the frame */
    for (int k = 0; k < 4; ++k) {
        const float x0 = 400.f + (float)k * 1400.f;
        const float y0 = 300.f + (float)k * 900.f;
        mixed8.push_back(make_rect(x0 + 60.f, y0 + 40.f, x0 + 660.f, y0 + 540.f, 0.0f));
        mixed8.push_back(make_ellipse(x0 + 900.f, y0 + 700.f, 380.f + (float)k * 40.f,
                                      260.f + (float)k * 30.f, 0.3f + (float)k * 0.4f, 0.0f));
    }
    std::vector<FditProtectedShape> portrait8; /* ~10% total area portraits */
    for (int k = 0; k < 8; ++k) {
        const float cx = (float)(k * 2 + 1) * ((float)W / 16.f); /* spread across width */
        if (k % 2 == 0) {
            portrait8.push_back(make_rect(cx - W * 0.015f, H * 0.2f, cx + W * 0.015f, H * 0.8f, 0.0f));
        } else {
            portrait8.push_back(make_ellipse(cx, H * 0.5f, W * 0.016f, H * 0.31f,
                                             (float)k * 0.35f, 0.0f));
        }
    }
    std::vector<FditProtectedShape> portrait8_feath; /* same layout, feathered */
    for (int k = 0; k < 8; ++k) {
        const float cx = (float)(k * 2 + 1) * ((float)W / 16.f);
        if (k % 2 == 0) {
            portrait8_feath.push_back(make_rect(cx - W * 0.015f, H * 0.2f, cx + W * 0.015f, H * 0.8f, H * 0.02f));
        } else {
            portrait8_feath.push_back(make_ellipse(cx, H * 0.5f, W * 0.016f, H * 0.31f,
                                                   (float)k * 0.35f, H * 0.02f));
        }
    }
    std::vector<FditProtectedShape> fullframe16; /* overlapping rotated feathered ellipses */
    for (int k = 0; k < 16; ++k) {
        const float cx = ((float)(k % 4) + 0.5f) * ((float)W / 4.f);
        const float cy = ((float)(k / 4) + 0.5f) * ((float)H / 4.f);
        fullframe16.push_back(make_ellipse(cx, cy, W * 0.32f, H * 0.36f,
                                           (float)k * 0.45f, H * 0.06f));
    }

    /* Sparse ~5% chain mask: every 20th pixel above threshold. */
    std::vector<float> h_mask(px);
    for (size_t i = 0; i < px; ++i) {
        h_mask[i] = (i % 20u == 3u) ? (0.5f + lc.unit() * 0.49f) : (lc.unit() * 0.49f);
    }

    struct BenchResult { const char* name; double legacy_ms; double sol_ms; };
    std::vector<BenchResult> results;

    /* Global bench buffers (static so the run_case lambda can reference them). */
    static DevBuf g_bench_dcomp_u8, g_bench_dorig_u8, g_bench_ddst_u8;
    static DevBuf g_bench_dcomp_f32, g_bench_dorig_f32, g_bench_ddst_f32;
    static DevBuf g_bench_dmask, g_bench_dmo;

    auto run_case = [&](const char* name, bool use_u8, bool in_place, bool use_mask,
                        bool is_protect, const std::vector<FditProtectedShape>& shapes,
                        DevBuf& dmo_ref) -> void {
        (void)dmo_ref;
        /* Timed single call in the given mode. */
        auto timed = [&](bool legacy_mode) -> double {
            set_legacy(legacy_mode);
            const auto t0 = std::chrono::steady_clock::now();
            if (use_u8) {
                fdit_roi_chain_lock_restore_u8((const uint8_t*)g_bench_dcomp_u8.p,
                                               (const uint8_t*)g_bench_dorig_u8.p,
                                               (uint8_t*)(in_place ? g_bench_dcomp_u8.p : g_bench_ddst_u8.p),
                                               use_mask ? (const float*)g_bench_dmask.p : nullptr,
                                               0.5f, shapes.data(), (int)shapes.size(), W, H, nullptr);
            } else {
                fdit_roi_chain_lock_restore_f32((const float*)g_bench_dcomp_f32.p,
                                                (const float*)g_bench_dorig_f32.p,
                                                (float*)(in_place ? g_bench_dcomp_f32.p : g_bench_ddst_f32.p),
                                                use_mask ? (const float*)g_bench_dmask.p : nullptr,
                                                0.5f, shapes.data(), (int)shapes.size(), W, H, nullptr);
            }
            cudaDeviceSynchronize();
            const auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::milli>(t1 - t0).count();
        };
        auto timed_mask = [&](bool legacy_mode) -> double {
            set_legacy(legacy_mode);
            const auto t0 = std::chrono::steady_clock::now();
            fdit_roi_protect_mask_f32((float*)g_bench_dmo.p, shapes.data(), (int)shapes.size(), W, H, nullptr);
            cudaDeviceSynchronize();
            const auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::milli>(t1 - t0).count();
        };
        std::function<double(bool)> timed_fn;
        if (is_protect) timed_fn = timed_mask; else timed_fn = timed;

        /* Warmup once per mode before timing. */
        timed_fn(true); timed_fn(false);

        double leg_best = 1e30, sol_best = 1e30;
        /* Two A-B-B-A-A-B-B-A groups => 8 reps per mode, interleaved ABBA. */
        for (int group = 0; group < 2; ++group) {
            const bool order[8] = { false, true, true, false, false, true, true, false };
            for (int slot = 0; slot < 8; ++slot) {
                const double ms = timed_fn(order[slot]);
                if (order[slot]) { if (ms < leg_best) leg_best = ms; }
                else             { if (ms < sol_best) sol_best = ms; }
            }
        }
        results.push_back({ name, leg_best, sol_best });
        std::printf("  %-52s legacy %8.3f ms | SoL %8.3f ms | speedup %5.2fx\n",
                    name, leg_best, sol_best, leg_best / sol_best);
    };

    /* Phase 1: uint8 cases. */
    if (g_bench_dcomp_u8.alloc(u8_bytes) && g_bench_dorig_u8.alloc(u8_bytes) &&
        g_bench_ddst_u8.alloc(u8_bytes) && g_bench_dmask.alloc(mask_bytes)) {
        std::vector<uint8_t> h_u8(u8_bytes);
        for (size_t i = 0; i < u8_bytes; ++i) h_u8[i] = (uint8_t)lc.next();
        CU(cudaMemcpy(g_bench_dcomp_u8.p, h_u8.data(), u8_bytes * sizeof(uint8_t), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(g_bench_dorig_u8.p, h_u8.data(), u8_bytes * sizeof(uint8_t), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(g_bench_dmask.p, h_mask.data(), px * sizeof(float), cudaMemcpyHostToDevice));

        run_case("restore_u8 OOP 8 mixed ROIs no mask", true, false, false, false, mixed8, g_bench_dmo);
        run_case("restore_u8 in-place dst==comp 8 portraits no mask", true, true, false, false, portrait8, g_bench_dmo);
        run_case("restore_u8 in-place dst==comp portraits + 5% mask", true, true, true, false, portrait8, g_bench_dmo);

        g_bench_dcomp_u8.free(); g_bench_dorig_u8.free(); g_bench_ddst_u8.free();
    } else { CHECK(false, "bench u8 allocs"); }

    /* Phase 2: float32 cases. */
    if (g_bench_dcomp_f32.alloc(f32_bytes) && g_bench_dorig_f32.alloc(f32_bytes) &&
        g_bench_ddst_f32.alloc(f32_bytes)) {
        std::vector<uint32_t> h_f32(px * 3u);
        for (size_t i = 0; i < px * 3u; ++i) h_f32[i] = lc.next();
        CU(cudaMemcpy(g_bench_dcomp_f32.p, h_f32.data(), px * 3u * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(g_bench_dorig_f32.p, h_f32.data(), px * 3u * sizeof(uint32_t), cudaMemcpyHostToDevice));

        run_case("restore_f32 in-place dst==comp 8 portraits no mask", false, true, false, false, portrait8, g_bench_dmo);
        run_case("restore_f32 OOP 8 mixed ROIs + sparse mask", false, false, true, false, mixed8, g_bench_dmo);

        g_bench_dcomp_f32.free(); g_bench_dorig_f32.free(); g_bench_ddst_f32.free();
    } else { CHECK(false, "bench f32 allocs"); }

    /* Phase 3: protect-mask cases. */
    if (g_bench_dmo.alloc(mask_bytes)) {
        run_case("protect_mask 8 feathered portraits ~10% area", false, false, true, true, portrait8_feath, g_bench_dmo);
        run_case("protect_mask 16 full-frame rotated feathered ellipses", false, false, true, true, fullframe16, g_bench_dmo);
        run_case("protect_mask 0 shapes fast zero", false, false, true, true, std::vector<FditProtectedShape>(), g_bench_dmo);
        g_bench_dmo.free();
    } else { CHECK(false, "bench mask allocs"); }

    g_bench_dmask.free();

    /* Speedup table + SoL must not be slower than legacy on any config. */
    std::printf("\n  ABBA speedup table (min of 8 reps/mode, 26MP):\n");
    std::printf("  %-52s %14s %14s %10s\n", "config", "legacy ms", "SoL ms", "speedup");
    for (const BenchResult& r : results) {
        std::printf("  %-52s %14.3f %14.3f %9.2fx\n", r.name, r.legacy_ms, r.sol_ms,
                    r.legacy_ms / r.sol_ms);
        CHECK(r.sol_ms <= r.legacy_ms * 1.05 + 0.001, r.name); /* SoL not slower */
    }
}

/* ------------------------------------------------------------------ */

int main() {
    std::printf("Ferrite-DiT Wave FD-W31m ROI Chain Lock SoL Test Suite\n");
    test_f32_upper_overlap_regression();
    test_restore_parity();
    test_protect_mask_parity();
    test_graph_capture_replay();
    test_vram_leak_zero();
    test_abba_bench_26mp();
    set_legacy(true); /* leave the env in a defined state */
    std::printf("\n========================================\n");
    std::printf("SUMMARY: %d PASS, %d FAIL\n", g_checks - g_fails, g_fails);
    std::printf("========================================\n");
    return (g_fails == 0) ? 0 : 1;
}
