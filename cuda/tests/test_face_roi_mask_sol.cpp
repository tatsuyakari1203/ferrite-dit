/* fdit_face_roi_mask_sol.cpp — Wave FD-W32f standalone verification + ABBA
 * speed-of-light benchmark for the tile-culled super-ellipse face mask SoL
 * path of fdit_face_roi_render_mask_f32 against the VERBATIM legacy path
 * selected by FDIT_FACE_ROI_MASK_LEGACY == "1" (checked on every call, never
 * cached).
 *
 * Coverage: SoL vs LEGACY parity across counts {0,1,4,16,64} x shapes
 * {333x217, 1920x1080, 6240x4160 (26 MP)} x protect {0,1}, tilted faces with
 * non-zero roll, overlapping faces, NaN/degenerate faces mixed in, max_abs
 * <= 1e-5, cosine >= 0.999999, all finite, no stale 0x7FC00000 poison, exact
 * 0.0f outside face AABBs, uint32 bit-exact determinism, 3-cycle 0 B VRAM
 * leak (warm-up first), and 26 MP palindromic ABBA (legacy, sol, sol, legacy)
 * at protect=1 for count = 1, 8, 32 faces.
 *
 * CUDA test hygiene: host vectors are NEVER passed to kernels directly
 * (always cudaMalloc + cudaMemcpyHostToDevice), every cudaMemcpy byte count
 * is multiplied by sizeof(T), device output buffers are poisoned with the
 * 0x7FC00000 NaN pattern before every run, cudaMemGetInfo deltas are asserted
 * only after a warm-up cycle across 3 repeated cycles, and NaN checks use
 * std::isnan with uint32_t bit comparison (never `x != NAN`).
 */

#include "fdit_face_roi.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (cond) { ++g_pass; } \
    else { ++g_fail; std::printf("FAIL: %s (line %d)\n", (msg), __LINE__); } \
} while (0)

static int report() { std::printf("face_roi_mask_sol: %d passed, %d failed\n", g_pass, g_fail); return g_fail == 0 ? 0 : 1; }

/* ---- legacy toggle helper (the API reads getenv on EVERY call) ---- */
static void set_legacy(bool on) {
#ifdef _WIN32
    _putenv_s("FDIT_FACE_ROI_MASK_LEGACY", on ? "1" : "0");
#else
    ::setenv("FDIT_FACE_ROI_MASK_LEGACY", on ? "1" : "0", 1);
#endif
}

/* ---- deterministic RNG + face generation ---- */
static uint32_t lcg(uint32_t& s) { s = s * 1664525u + 1013904223u; return s; }
static float frand(uint32_t& s) { return double(lcg(s) >> 8) / double(1u << 24); } /* [0,1) */

/* One tilted face: box centered (cx,cy), size w x h, rolled by `roll` rad.
 * Landmarks follow the legacy kp layout: kp[0..1] left eye, kp[2..3] right
 * eye, kp[4..5] nose, kp[6..7] mouth center, kp[8..9]/kp[10..11] ears. */
static void add_face(std::vector<FditFaceDetection>& v, float cx, float cy,
                     float w, float h, float roll) {
    FditFaceDetection d;
    std::memset(&d, 0, sizeof(d));
    d.x0 = cx - 0.5f * w; d.y0 = cy - 0.5f * h;
    d.x1 = cx + 0.5f * w; d.y1 = cy + 0.5f * h;
    d.score = 0.9f;
    const float cr = cosf(roll), sr = sinf(roll);
    const float ox[6] = {-0.22f * w, 0.22f * w, 0.0f, 0.0f, -0.45f * w, 0.45f * w};
    const float oy[6] = {-0.18f * h, -0.18f * h, 0.05f * h, 0.30f * h, 0.0f, 0.0f};
    for (int k = 0; k < 6; ++k) {
        d.kp[2 * k]     = cx + ox[k] * cr - oy[k] * sr;
        d.kp[2 * k + 1] = cy + ox[k] * sr + oy[k] * cr;
    }
    v.push_back(d);
}

/* n_good tilted/overlapping faces + n_bad NaN/degenerate entries mixed in. */
static void make_faces(std::vector<FditFaceDetection>& v, int W, int H,
                       int n_good, int n_bad, uint32_t& s) {
    v.clear();
    const float span_w = std::max(24.0f, float(W) / 6.0f);
    const float span_h = std::max(24.0f, float(H) / 6.0f);
    for (int i = 0; i < n_good; ++i) {
        /* Centers cluster around the middle third so faces overlap heavily. */
        const float cx = float(W) * (0.33f + 0.34f * frand(s));
        const float cy = float(H) * (0.33f + 0.34f * frand(s));
        const float w = span_w * (0.6f + 0.8f * frand(s));
        const float h = span_h * (0.6f + 0.8f * frand(s));
        const float roll = (frand(s) - 0.5f) * 1.2f; /* non-zero tilt both signs */
        add_face(v, cx, cy, w, h, roll);
    }
    for (int b = 0; b < n_bad; ++b) {
        FditFaceDetection d;
        std::memset(&d, 0, sizeof(d));
        if (b == 0) { /* NaN box coordinate */
            d.x0 = std::numeric_limits<float>::quiet_NaN();
            d.y0 = 4.0f; d.x1 = 44.0f; d.y1 = 44.0f; d.score = 0.5f;
        } else if (b == 1) { /* degenerate zero-width box */
            d.x0 = 8.0f; d.y0 = 8.0f; d.x1 = 8.0f; d.y1 = 48.0f; d.score = 0.5f;
        } else { /* NaN y1 */
            d.x0 = 2.0f; d.y0 = 2.0f; d.x1 = 42.0f;
            d.y1 = std::numeric_limits<float>::quiet_NaN(); d.score = 0.5f;
        }
        v.push_back(d);
    }
}

/* ---- poison device output buffer with the 0x7FC00000 NaN bit pattern ---- */
static void poison_device(float* d_mask, size_t n) {
    std::vector<float> p(n);
    const uint32_t bits = 0x7FC00000u;
    for (size_t t = 0; t < n; ++t) { uint32_t b = bits; std::memcpy(&p[t], &b, sizeof(float)); }
    cudaMemcpy(d_mask, p.data(), n * sizeof(float), cudaMemcpyHostToDevice);
}

/* ---- run the public API once (dets is a HOST pointer copied H2D inside the
 * API via cudaMemcpyToSymbolAsync; ONLY d_mask_hw is device memory) ---- */
static int run_render(const std::vector<FditFaceDetection>& dets, int W, int H,
                      int protect, bool legacy, std::vector<float>& out) {
    const size_t n = static_cast<size_t>(W) * static_cast<size_t>(H);
    const int32_t count = static_cast<int32_t>(dets.size());
    float* d_mask = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&d_mask), n * sizeof(float)) != cudaSuccess) return -1;
    poison_device(d_mask, n); /* poison before every run */
    set_legacy(legacy);
    const int rc = fdit_face_roi_render_mask_f32(count > 0 ? dets.data() : nullptr,
                                                 count, W, H, protect, d_mask, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) { cudaFree(d_mask); return -1; }
    out.assign(n, 0.0f);
    cudaMemcpy(out.data(), d_mask, n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_mask);
    return rc;
}

/* ---- host mirror of the kernel's conservative face AABB (valid faces only) ---- */
static bool face_aabb(const FditFaceDetection& src, float& bx0, float& by0, float& bx1, float& by1) {
    if (!std::isfinite(src.x0) || !std::isfinite(src.y0) ||
        !std::isfinite(src.x1) || !std::isfinite(src.y1)) return false;
    const float w = src.x1 - src.x0, h = src.y1 - src.y0;
    if (!(w > 0.0f) || !(h > 0.0f)) return false;
    const float cx = 0.5f * (src.x0 + src.x1), cy = 0.5f * (src.y0 + src.y1);
    float cr = 1.0f, sr = 0.0f;
    if (std::isfinite(src.kp[0]) && std::isfinite(src.kp[1]) &&
        std::isfinite(src.kp[2]) && std::isfinite(src.kp[3])) {
        const float ex = src.kp[2] - src.kp[0], ey = src.kp[3] - src.kp[1];
        if (ex != 0.0f || ey != 0.0f) {
            const float inv = 1.0f / std::sqrt(ex * ex + ey * ey);
            cr = ex * inv; sr = ey * inv;
        }
    }
    const float rx = 0.62f * w, ry = 0.78f * h;
    const float ex_u = 1.10f * rx, ex_v = 1.10f * ry;
    const float hx = std::fabs(cr) * ex_u + std::fabs(sr) * ex_v;
    const float hy = std::fabs(sr) * ex_u + std::fabs(cr) * ex_v;
    bx0 = cx - hx; bx1 = cx + hx; by0 = cy - hy; by1 = cy + hy;
    return true;
}

/* ---- full parity case: SoL vs LEGACY + hygiene assertions ---- */
static void parity_case(int W, int H, int n_good, int n_bad, int protect) {
    std::vector<FditFaceDetection> dets;
    uint32_t s = 12345u + static_cast<uint32_t>(W) * 31u + static_cast<uint32_t>(H) * 7u + static_cast<uint32_t>(n_good);
    make_faces(dets, W, H, n_good, n_bad, s);
    std::vector<float> sol, leg, sol2;
    CHECK(run_render(dets, W, H, protect, false, sol) == 0, "sol rc");
    CHECK(run_render(dets, W, H, protect, true, leg) == 0, "legacy rc");
    CHECK(run_render(dets, W, H, protect, false, sol2) == 0, "sol rerun rc");
    const size_t n = sol.size();
    CHECK(n == leg.size() && n == sol2.size(), "output sizes match");

    double max_abs = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    bool all_fin = true, no_poison = true, bit_exact = true;
    for (size_t t = 0; t < n; ++t) {
        max_abs = std::max(max_abs, double(std::fabs(sol[t] - leg[t])));
        dot += double(sol[t]) * double(leg[t]);
        na += double(sol[t]) * double(sol[t]);
        nb += double(leg[t]) * double(leg[t]);
        if (std::isnan(sol[t])) all_fin = false;
        uint32_t b1, b2;
        std::memcpy(&b1, &sol[t], sizeof(uint32_t));
        std::memcpy(&b2, &sol2[t], sizeof(uint32_t));
        if (b1 == 0x7FC00000u) no_poison = false; /* stale poison survived a run */
        if (b1 != b2) bit_exact = false;          /* uint32 bit-exact determinism */
    }
    CHECK(max_abs <= 1e-5, "SoL vs LEGACY max_abs <= 1e-5");
    const double cos_sim = (na == 0.0 && nb == 0.0) ? 1.0 : dot / std::sqrt(na * nb);
    CHECK(cos_sim >= 0.999999, "SoL vs LEGACY cosine >= 0.999999");
    CHECK(all_fin, "all mask values finite (std::isnan)");
    CHECK(no_poison, "no stale 0x7FC00000 poison in output");
    CHECK(bit_exact, "uint32 bit-exact determinism across runs");

    /* Exact 0.0f outside every valid face AABB (SoL output). Precompute the
     * global union AABB so pixels far from any face skip the per-face loop;
     * full O(W*H*N) scan only for small frames, step-by-8 sampling at 26MP
     * (the full O(W*H) parity/poison/determinism checks above stay exact). */
    std::vector<float> bx0(dets.size()), by0(dets.size()), bx1(dets.size()), by1(dets.size());
    std::vector<char> valid(dets.size(), 0);
    float u_x0 = std::numeric_limits<float>::infinity();
    float u_y0 = std::numeric_limits<float>::infinity();
    float u_x1 = -std::numeric_limits<float>::infinity();
    float u_y1 = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < dets.size(); ++i) {
        valid[i] = face_aabb(dets[i], bx0[i], by0[i], bx1[i], by1[i]) ? 1 : 0;
        if (valid[i]) {
            u_x0 = std::min(u_x0, bx0[i]); u_x1 = std::max(u_x1, bx1[i]);
            u_y0 = std::min(u_y0, by0[i]); u_y1 = std::max(u_y1, by1[i]);
        }
    }
    const int step = (static_cast<size_t>(W) * static_cast<size_t>(H) <= size_t(2100000)) ? 1 : 8;
    bool zero_outside = true;
    for (int y = 0; y < H && zero_outside; y += step) {
        const float fy = float(y) + 0.5f;
        for (int x = 0; x < W; x += step) {
            const float fx = float(x) + 0.5f;
            const float v = sol[static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)];
            if (fx < u_x0 || fx > u_x1 || fy < u_y0 || fy > u_y1) {
                if (v != 0.0f) { zero_outside = false; break; } /* outside union -> exactly zero */
                continue;
            }
            bool inside = false;
            for (size_t i = 0; i < dets.size(); ++i) {
                if (valid[i] && !(fx < bx0[i] || fx > bx1[i] || fy < by0[i] || fy > by1[i])) { inside = true; break; }
            }
            if (!inside && v != 0.0f) { zero_outside = false; break; }
        }
    }
    CHECK(zero_outside, "exact 0.0f outside face AABBs");
}

int main() {
    /* ---- parity matrix: counts x shapes x protect ---- */
    const int dims[3][2] = {{333, 217}, {1920, 1080}, {6240, 4160}};
    const int counts[5] = {0, 1, 4, 16, 64};
    /* Pure empty call (count == 0 detections) first. */
    parity_case(333, 217, 0, 0, 0);
    parity_case(333, 217, 0, 0, 1);
    for (int d = 0; d < 3; ++d) {
        for (int c = 0; c < 5; ++c) {
            for (int p = 0; p < 2; ++p) {
                parity_case(dims[d][0], dims[d][1], counts[c], 2, p); /* +2 NaN/degenerate mixed in */
            }
        }
    }

    /* ---- 3-cycle 0 B VRAM leak check (warm up once first) ---- */
    {
        const int W = 1920, H = 1080;
        const size_t n = static_cast<size_t>(W) * static_cast<size_t>(H);
        std::vector<FditFaceDetection> dets;
        uint32_t s = 777u;
        make_faces(dets, W, H, 16, 2, s);
        const int32_t count = static_cast<int32_t>(dets.size());
        float* d_mask = nullptr;
        if (cudaMalloc(reinterpret_cast<void**>(&d_mask), n * sizeof(float)) != cudaSuccess) { std::printf("SKIP leak alloc\n"); return report(); }
        set_legacy(false);
        CHECK(fdit_face_roi_render_mask_f32(dets.data(), count, W, H, 1, d_mask, nullptr) == 0, "leak warm rc");
        CHECK(cudaDeviceSynchronize() == cudaSuccess, "leak warm sync");
        size_t free_before = 0, total_before = 0;
        CHECK(cudaMemGetInfo(&free_before, &total_before) == cudaSuccess, "memgetinfo pre");
        for (int cycle = 0; cycle < 3; ++cycle) {
            CHECK(fdit_face_roi_render_mask_f32(dets.data(), count, W, H, 1, d_mask, nullptr) == 0, "leak cycle rc");
            CHECK(cudaDeviceSynchronize() == cudaSuccess, "leak cycle sync");
            size_t f = 0, tot = 0;
            CHECK(cudaMemGetInfo(&f, &tot) == cudaSuccess, "memgetinfo cycle");
            CHECK(f == free_before && tot == total_before, "0 B VRAM delta across cycle (SoL)"); /* delta == 0 */
            free_before = f; total_before = tot;
        }
        cudaFree(d_mask);
    }

    /* ---- 26 MP (6240x4160) palindromic ABBA benchmark at protect=1 ---- */
    {
        const int W = 6240, H = 4160;
        const size_t n = static_cast<size_t>(W) * static_cast<size_t>(H);
        float* d_mask = nullptr;
        if (cudaMalloc(reinterpret_cast<void**>(&d_mask), n * sizeof(float)) != cudaSuccess || !d_mask) { std::printf("SKIP bench alloc\n"); return report(); }
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        const int bench_counts[3] = {1, 8, 32};
        for (int bc_i = 0; bc_i < 3; ++bc_i) {
            const int bc = bench_counts[bc_i];
            std::vector<FditFaceDetection> dets;
            uint32_t s = 4242u + static_cast<uint32_t>(bc);
            make_faces(dets, W, H, bc, 0, s);

            /* Warm up BOTH paths once before any measurement. */
            set_legacy(false);
            CHECK(fdit_face_roi_render_mask_f32(dets.data(), bc, W, H, 1, d_mask, nullptr) == 0, "bench sol warm rc");
            set_legacy(true);
            CHECK(fdit_face_roi_render_mask_f32(dets.data(), bc, W, H, 1, d_mask, nullptr) == 0, "bench legacy warm rc");
            CHECK(cudaDeviceSynchronize() == cudaSuccess, "bench warm sync");

            double sol_sum = 0.0, leg_sum = 0.0;
            for (int rep = 0; rep < 2; ++rep) {
                /* True palindromic ABBA per rep: legacy, sol, sol, legacy. */
                const bool seq[4] = {true, false, false, true};
                for (int pass = 0; pass < 4; ++pass) {
                    set_legacy(seq[pass]);
                    cudaEventRecord(e0, nullptr);
                    const int rcv = fdit_face_roi_render_mask_f32(dets.data(), bc, W, H, 1, d_mask, nullptr);
                    cudaEventRecord(e1, nullptr);
                    CHECK(cudaEventSynchronize(e1) == cudaSuccess, "evt sync");
                    CHECK(rcv == 0, "bench cycle rc");
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, e0, e1);
                    if (seq[pass]) leg_sum += double(ms); else sol_sum += double(ms);
                }
            }
            const double sol_ms = sol_sum / 4.0; /* 2 reps x 2 halves */
            const double leg_ms = leg_sum / 4.0;
            std::printf("  26MP count=%d ABBA: SoL %.3f ms vs LEGACY %.3f ms (speedup %.2fx)\n",
                        bc, sol_ms, leg_ms, (sol_ms > 0.0) ? leg_ms / sol_ms : 0.0);
            CHECK(sol_ms > 0.0 && leg_ms > 0.0, "bench times positive");
        }
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(d_mask);
    }

    return report();
}
