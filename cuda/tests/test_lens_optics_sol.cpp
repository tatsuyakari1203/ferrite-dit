/* FD-W30m standalone test: fdit_lens_optics SoL cascaded double-box halation
 * (2 O(1) kernel launches replacing the legacy 7-launch chain).
 *
 * Coverage:
 *  - Parity vs a CPU FP64 reference AND vs FDIT_LENS_OPTICS_LEGACY=1 across a wide
 *    matrix: odd/prime/tiny dims (1x1, 3x2, 7x5, 17x13, 127x97, 513x385, 640x480),
 *    R in {1,4,6,12,16,24,32} (including R > W and R > H), ca_active in {0,1},
 *    dst == src in-place AND dst != src out-of-place, is_linear in {0,1}, mask on/off
 *    & invert_mask in {0,1}, NaN/Inf/3e38f src+mask inputs. max_abs_err <= 2e-5.
 *  - Identity fast path stays bit-exact incl. NaN bit patterns (uint32_t compare).
 *  - Cold-pool VRAM delta at 26MP (6240x4160): !ca && dst!=src uses ~104 MiB
 *    (< 120 MiB vs the legacy 5*n pool), and warm 3-cycle cudaMemGetInfo delta == 0 B.
 *  - Interleaved ABBA 26MP benchmark legacy vs SoL at R=6 out-of-place, R=16+CA
 *    in-place, and R=32 out-of-place; SoL must be faster on ALL three.
 *
 * CUDA test hygiene: every device buffer is cudaMalloc'd + cudaMemcpyHostToDevice'd
 * (never a host vector pointer), every byte count is multiplied by sizeof(T), output
 * buffers are poisoned before each call, the pool is warmed once before the
 * delta==0 cycles, std::isnan guards every float comparison and NaN bits are compared
 * via uint32_t. Prints "RESULT: N pass / M fail" and exits 0 iff M == 0. */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

#include "fdit_lens_optics.h"

static int g_pass = 0;
static int g_fail = 0;
#define CHECK(cond, msg) do { if (cond) { ++g_pass; } \
    else { std::printf("FAIL %s @%d\n", msg, __LINE__); ++g_fail; } } while (0)
#define CU(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    std::printf("CUDA %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e)); ++g_fail; } } while (0)

static double cl01d(double v) { return std::isfinite(v) ? (v < 0 ? 0 : (v > 1 ? 1 : v)) : 0.0; }
static int cli(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
static uint32_t bits(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }

/* ------------------------------------------------------------------ */
/* CPU FP64 reference (mirrors every kernel stage & guard).           */
/* ------------------------------------------------------------------ */

static double chan_ref(double c, bool lin) {
    double v = std::isfinite(c) ? c : 0.0;
    v = cl01d(v);                                        /* clamp BEFORE decode */
    if (!lin) v = (v <= 0.04045) ? v / 12.92 : std::pow((v + 0.055) / 1.055, 2.4);
    return cl01d(v);
}

static double enc_ref(double v, bool lin) {
    v = cl01d(v);
    if (!lin) v = (v <= 0.0031308) ? 12.92 * v : 1.055 * std::pow(v, 1.0 / 2.4) - 0.055;
    return cl01d(v);
}

static double smoothstep_ref(double lo, double hi, double x) {
    double t = cl01d((x - lo) / (hi - lo));
    return t * t * (3.0 - 2.0 * t);
}

static double samp_ref(const std::vector<double>& img3, int W, int H, double sx, double sy, int ch) {
    int x0 = (int)std::floor(sx), y0 = (int)std::floor(sy);
    double fx = sx - (double)x0, fy = sy - (double)y0;
    int xi0 = cli(x0, 0, W - 1), xi1 = cli(x0 + 1, 0, W - 1);
    int yi0 = cli(y0, 0, H - 1), yi1 = cli(y0 + 1, 0, H - 1);
    size_t r0 = (size_t)yi0 * W, r1 = (size_t)yi1 * W;
    double v00 = img3[(r0 + xi0) * 3 + ch], v10 = img3[(r0 + xi1) * 3 + ch];
    double v01 = img3[(r1 + xi0) * 3 + ch], v11 = img3[(r1 + xi1) * 3 + ch];
    double a = v00 + (v10 - v00) * fx;
    double b = v01 + (v11 - v01) * fx;
    return a + (b - a) * fy;
}

/* Replicate-padded separable box pass with divisor exactly (2R+1). */
static void bh_ref(const std::vector<double>& s, std::vector<double>& d, int W, int H, int R) {
    d.assign(s.size(), 0);
    for (int y = 0; y < H; ++y)
        for (int j = 0; j < W; ++j) {
            double acc = 0;
            for (int k = -R; k <= R; ++k) acc += s[(size_t)y * W + cli(j + k, 0, W - 1)];
            d[(size_t)y * W + j] = acc / (double)(2 * R + 1);
        }
}
static void bv_ref(const std::vector<double>& s, std::vector<double>& d, int W, int H, int R) {
    d.assign(s.size(), 0);
    for (int x = 0; x < W; ++x)
        for (int i = 0; i < H; ++i) {
            double acc = 0;
            for (int k = -R; k <= R; ++k) acc += s[(size_t)cli(i + k, 0, H - 1) * W + x];
            d[(size_t)i * W + x] = acc / (double)(2 * R + 1);
        }
}

static void cpu_apply(const std::vector<float>& src, const std::vector<float>* mask,
                      int W, int H, const FditLensOpticsConfig& c, std::vector<double>& out) {
    size_t n = (size_t)W * H;
    out.assign(3 * n, 0.0);

    const bool ca_active = (c.ca_red_cyan != 0.0f || c.ca_blue_yellow != 0.0f);
    const bool halo_active = (c.halation_strength > 0.0f);
    const bool neutral = (c.opacity == 0.0f) || (!ca_active && !halo_active && c.vignette_amount == 0.0f);
    if (neutral) {
        for (size_t i = 0; i < 3 * n; ++i) out[i] = (double)src[i];
        return;
    }

    std::vector<double> s3(3 * n);
    bool lin = c.is_linear != 0;
    for (size_t i = 0; i < n; ++i) {
        s3[3 * i]     = chan_ref(src[3 * i], lin);
        s3[3 * i + 1] = chan_ref(src[3 * i + 1], lin);
        s3[3 * i + 2] = chan_ref(src[3 * i + 2], lin);
    }

    double cx = c.center_x, cy = c.center_y, rmax = 0.0;
    for (int cu = 0; cu < 2; ++cu) for (int cv = 0; cv < 2; ++cv) {
        double ddx = cu - cx, ddy = cv - cy;
        rmax = std::max(rmax, std::sqrt(ddx * ddx + ddy * ddy));
    }
    double irf = (double)(float)(1.0 / rmax);

    /* Halation: specular excess -> two H+V box iterations. The SoL cascade uses the
     * associative identity V(H(V(H(x)))) == V(V(H(H(x)))), so this reference order is
     * mathematically identical for every W,H >= 1 and R in [1..32]. */
    std::vector<double> blur(n, 0.0), tmp(n, 0.0);
    if (halo_active) {
        int R = c.halation_radius_px;
        for (size_t i = 0; i < n; ++i) blur[i] = std::max(0.0, s3[3 * i] - (double)c.halation_threshold);
        bh_ref(blur, tmp, W, H, R);
        bv_ref(tmp, blur, W, H, R);
        bh_ref(blur, tmp, W, H, R);
        bv_ref(tmp, blur, W, H, R);
    }

    const double K = (double)(W < H ? W : H);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            size_t i = (size_t)y * W + x;
            double u = (W > 1) ? (double)x / (double)(W - 1) : 0.5;
            double v = (H > 1) ? (double)y / (double)(H - 1) : 0.5;

            double mr = mask ? (double)(*mask)[i] : 1.0;
            double m = cl01d(mr);
            if (c.invert_mask) m = 1.0 - m;
            double w = (double)c.opacity * m;

            double br = s3[3 * i], bg = s3[3 * i + 1], bb = s3[3 * i + 2];

            double dx = u - cx, dy = v - cy;
            double ddx = dx * irf, ddy = dy * irf;
            double rr = std::sqrt(ddx * ddx + ddy * ddy);

            double pr = br, pg = bg, pb = bb;
            if (ca_active && rr > 1e-6) {
                double dirx = ddx / rr, diry = ddy / rr;
                double sr = (double)c.ca_red_cyan * K;
                double sb = (double)c.ca_blue_yellow * K;
                pr = samp_ref(s3, W, H, (double)x + dirx * sr, (double)y + diry * sr, 0);
                pb = samp_ref(s3, W, H, (double)x - dirx * sb, (double)y - diry * sb, 2);
            }

            double rw = rr + (double)c.vignette_roundness * 0.25 * (rr * rr - rr);
            double lo = (double)c.vignette_midpoint - (double)c.vignette_feather * 0.5;
            double hi = (double)c.vignette_midpoint + (double)c.vignette_feather * 0.5;
            double t = smoothstep_ref(lo, hi, rw);
            double dark = (double)c.vignette_amount * t;
            if (dark > 0.0 && c.vignette_highlight_protect > 0.0f) {
                double lum = cl01d(0.2126 * br + 0.7152 * bg + 0.0722 * bb);
                dark *= 1.0 - (double)c.vignette_highlight_protect * lum;
            }
            double fac = 1.0 - dark;
            pr *= fac; pg *= fac; pb *= fac;

            if (halo_active) {
                double bl = blur[i];
                pr += 1.0 * (double)c.halation_strength * bl;
                pg += 0.28 * (double)c.halation_strength * bl;
                pb += 0.04 * (double)c.halation_strength * bl;
            }

            out[3 * i]     = enc_ref(br + (pr - br) * w, lin);
            out[3 * i + 1] = enc_ref(bg + (pg - bg) * w, lin);
            out[3 * i + 2] = enc_ref(bb + (pb - bb) * w, lin);
        }
    }
}

/* ------------------------------------------------------------------ */
/* Input synthesis & device upload helpers.                           */
/* ------------------------------------------------------------------ */

static void synth(int W, int H, std::vector<float>& src, bool pathological) {
    src.resize((size_t)W * H * 3);
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
        size_t i = (size_t)y * W + x;
        double u = x / (double)(W > 1 ? W - 1 : 1), v = y / (double)(H > 1 ? H - 1 : 1);
        double dxu = u - 0.72, dvu = v - 0.38;
        double spot = std::exp(-(dxu * dxu + dvu * dvu) / 0.004);          /* soft red spot */
        src[3 * i]     = (float)cl01d(0.25 + 0.45 * u + 0.75 * spot + 0.03 * std::sin(23 * v));
        src[3 * i + 1] = (float)cl01d(0.20 + 0.35 * v + 0.10 * spot + 0.03 * std::sin(17 * u));
        src[3 * i + 2] = (float)cl01d(0.30 + 0.25 * u * v + 0.05 * spot + 0.03 * std::cos(19 * u));
    }
    if (pathological) {                            /* sprinkle NaN/Inf/±3e38 into src */
        size_t n = (size_t)W * H;
        const float bad[] = { NAN, INFINITY, -INFINITY, 3e38f, -3e38f };
        for (size_t k = 0; k < n / 7 + 1; ++k) {
            size_t i = (k * 7919u) % n;
            src[3 * i] = bad[k % 5];
            if (k % 3 == 0) src[3 * i + 1] = bad[(k + 2) % 5];
            if (k % 5 == 0) src[3 * i + 2] = bad[(k + 4) % 5];
        }
    }
}

static void synth_mask(int W, int H, std::vector<float>& msk, bool pathological) {
    msk.resize((size_t)W * H);
    size_t n = msk.size();
    for (size_t i = 0; i < n; ++i) {
        double u = (double)(i % W) / (double)(W > 1 ? W - 1 : 1);
        double v = (double)(i / W) / (double)(H > 1 ? H - 1 : 1);
        msk[i] = (float)cl01d(0.5 + 0.5 * std::sin(6.2831853 * (u + v)));
    }
    if (pathological) {
        msk[0] = NAN; msk[n / 2] = INFINITY; msk[n - 1] = -INFINITY;
        if (n > 4) { msk[1] = 2.0f; msk[2] = -1.0f; msk[3] = NAN; }
    }
}

/* Upload helper: cudaMalloc + cudaMemcpyHostToDevice with explicit sizeof bytes —
 * host vector pointers are NEVER handed to CUDA directly. */
static float* d_upload(const std::vector<float>& h) {
    float* d = NULL;
    if (!h.empty()) {
        CU(cudaMalloc(&d, h.size() * sizeof(float)));
        CU(cudaMemcpy(d, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
    } else { CU(cudaMalloc(&d, sizeof(float))); }      /* never NULL-deref later */
    return d;
}

static void fill_random(std::vector<float>& v, uint32_t seed) {
    uint32_t st = seed;
    for (size_t i = 0; i < v.size(); ++i) {
        st = st * 1664525u + 1013904223u;
        v[i] = (float)((st >> 8) * (1.0f / 16777216.0f));
    }
}

/* ------------------------------------------------------------------ */
/* Parity runner: SoL vs CPU FP64 reference AND vs FDIT_LENS_OPTICS_LEGACY=1. */
/* ------------------------------------------------------------------ */

struct ParityResult { double err_cpu = 0.0, err_leg = 0.0; bool finite_ok = true; };

static ParityResult run_parity(int W, int H, const FditLensOpticsConfig& c,
                               bool inplace, const std::vector<float>& src_h,
                               const std::vector<float>* msk_h) {
    ParityResult pr;
    const size_t n = (size_t)W * H;

    float* d_src = d_upload(src_h);
    float* d_msk = msk_h ? d_upload(*msk_h) : NULL;

    /* SoL run: poisoned output buffer so any unwritten dst pixel shows up as garbage. */
    float* d_out = NULL; CU(cudaMalloc(&d_out, n * 3 * sizeof(float)));
    CU(cudaMemset(d_out, 0xAB, n * 3 * sizeof(float)));
    float* d_ip = inplace ? d_upload(src_h) : NULL;
    float* dst_ptr = inplace ? d_ip : d_out;
    int rc = fdit_lens_optics_apply_f32(inplace ? d_ip : d_src, dst_ptr, d_msk, W, H, &c, NULL);
    CHECK(rc == 0, "parity rc");
    std::vector<float> got(n * 3);
    CU(cudaMemcpy(got.data(), dst_ptr, got.size() * sizeof(float), cudaMemcpyDeviceToHost));

    /* CPU FP64 reference parity. */
    std::vector<double> ref; cpu_apply(src_h, msk_h, W, H, c, ref);
    for (size_t i = 0; i < n * 3; ++i) {
        if (std::isnan(got[i]) || !std::isfinite(got[i])) pr.finite_ok = false;
        double e = std::fabs((double)got[i] - ref[i]);
        if (e > pr.err_cpu) pr.err_cpu = e;
    }

    /* Legacy run (FDIT_LENS_OPTICS_LEGACY=1 read on every call) with fresh buffers. */
    setenv("FDIT_LENS_OPTICS_LEGACY", "1", 1);
    float* d_out2 = NULL; CU(cudaMalloc(&d_out2, n * 3 * sizeof(float)));
    CU(cudaMemset(d_out2, 0xCD, n * 3 * sizeof(float)));
    float* d_ip2 = inplace ? d_upload(src_h) : NULL;
    float* dst_ptr2 = inplace ? d_ip2 : d_out2;
    int rc2 = fdit_lens_optics_apply_f32(inplace ? d_ip2 : d_src, dst_ptr2, d_msk, W, H, &c, NULL);
    unsetenv("FDIT_LENS_OPTICS_LEGACY");
    CHECK(rc2 == 0, "legacy rc");
    std::vector<float> leg(n * 3);
    CU(cudaMemcpy(leg.data(), dst_ptr2, leg.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < n * 3; ++i) {
        double e = std::fabs((double)got[i] - (double)leg[i]);
        if (e > pr.err_leg) pr.err_leg = e;
    }

    cudaFree(d_src); cudaFree(d_msk); cudaFree(d_out); cudaFree(d_out2);
    if (inplace) { cudaFree(d_ip); cudaFree(d_ip2); }
    return pr;
}

/* ------------------------------------------------------------------ */
int main() {
    static_assert(sizeof(FditLensOpticsConfig) == 64, "sz");
    static_assert(alignof(FditLensOpticsConfig) == 4, "al");

    /* ---- T1: defaults & error-code sanity ------------------------- */
    {
        FditLensOpticsConfig dflt;
        fdit_lens_optics_default_config(&dflt);
        CHECK(dflt.vignette_amount == 0.35f && dflt.halation_radius_px == 6 &&
              dflt.halation_strength == 0.0f && dflt.opacity == 1.0f &&
              dflt.is_linear == 0 && dflt.invert_mask == 0, "defaults");
        fdit_lens_optics_default_config(NULL);            /* NULL-safe no-op */

        const int SW = 33, SH = 31; const size_t SN = (size_t)SW * SH;
        std::vector<float> s(SN * 3), m(SN);
        synth(SW, SH, s, false); synth_mask(SW, SH, m, false);
        float* d_s = d_upload(s); float* d_m = d_upload(m);
        float* d_o = NULL; CU(cudaMalloc(&d_o, SN * 3 * sizeof(float)));
        FditLensOpticsConfig c; fdit_lens_optics_default_config(&c);
        c.halation_strength = 0.5f; c.ca_red_cyan = 0.004f;
        CHECK(fdit_lens_optics_apply_f32(NULL, d_o, NULL, SW, SH, &c, NULL) == -1, "null src");
        CHECK(fdit_lens_optics_apply_f32(d_s, NULL, NULL, SW, SH, &c, NULL) == -1, "null dst");
        CHECK(fdit_lens_optics_apply_f32(d_s, d_o, NULL, SW, SH, NULL, NULL) == -1, "null cfg");
        CHECK(fdit_lens_optics_apply_f32(d_s, d_o, NULL, 0, SH, &c, NULL) == -2, "width 0");
        CHECK(fdit_lens_optics_apply_f32(d_s, d_o, NULL, SW, -1, &c, NULL) == -2, "height neg");
        CHECK(fdit_lens_optics_apply_f32(d_s, d_o, d_o, SW, SH, &c, NULL) == -2, "dst==mask");
        {   /* partial dst/mask overlap rejected; disjoint tail accepted */
            float* d_comb = NULL; CU(cudaMalloc(&d_comb, (SN * 3 + SN) * sizeof(float)));
            float* d_part = d_comb + (SN * 3 - 16);
            CHECK(fdit_lens_optics_apply_f32(d_s, d_comb, d_part, SW, SH, &c, NULL) == -2, "dst~mask partial");
            float* d_ok = d_comb + SN * 3;
            CHECK(fdit_lens_optics_apply_f32(d_s, d_comb, d_ok, SW, SH, &c, NULL) == 0, "disjoint mask ok");
            cudaFree(d_comb);
        }
        {   /* partial src/dst overlap rejected */
            float* d_comb = NULL; CU(cudaMalloc(&d_comb, (SN * 3 + SN) * sizeof(float)));
            float* d_ov = d_comb + SN * 3 - 8;           /* overlaps src tail by 8 floats */
            CHECK(fdit_lens_optics_apply_f32(d_comb, d_ov, NULL, SW, SH, &c, NULL) == -2, "src~dst partial");
            cudaFree(d_comb);
        }
        cudaFree(d_s); cudaFree(d_m); cudaFree(d_o);
    }

    /* ---- T2: identity fast path bit-exact incl. NaN bits ---------- */
    {
        const int W = 33, H = 31; const size_t n = (size_t)W * H;
        std::vector<float> pat(n * 3);
        const float weird[] = { NAN, INFINITY, -INFINITY, 3e38f, -3e38f, 0.5f, -0.0f };
        for (size_t i = 0; i < pat.size(); ++i) pat[i] = weird[(i * 7u) % 7u];
        float* d_p = d_upload(pat);
        float* d_o = NULL; CU(cudaMalloc(&d_o, pat.size() * sizeof(float)));

        FditLensOpticsConfig c; fdit_lens_optics_default_config(&c);
        c.ca_red_cyan = 0.01f; c.halation_strength = 0.6f; c.opacity = 0.0f;
        CHECK(fdit_lens_optics_apply_f32(d_p, d_o, NULL, W, H, &c, NULL) == 0, "op0 rc");
        std::vector<uint32_t> got(pat.size()), want(pat.size());
        CU(cudaMemcpy(got.data(), d_o, got.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < pat.size(); ++i) want[i] = bits(pat[i]);
        CHECK(got == want, "op0 bit-exact incl NaN bits (uint32_t compare)");

        fdit_lens_optics_default_config(&c);
        c.vignette_amount = 0.0f;                        /* neutral -> raw copy too */
        CHECK(fdit_lens_optics_apply_f32(d_p, d_o, NULL, W, H, &c, NULL) == 0, "neutral rc");
        CU(cudaMemcpy(got.data(), d_o, got.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CHECK(got == want, "neutral bit-exact");
        CHECK(fdit_lens_optics_apply_f32(d_p, d_p, NULL, W, H, &c, NULL) == 0, "neutral in-place rc");
        CU(cudaMemcpy(got.data(), d_p, got.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CHECK(got == want, "neutral in-place unchanged");

        cudaFree(d_p); cudaFree(d_o);
    }

    /* ---- T3: wide parity matrix dims x radii ---------------------- */
    {
        const int dims[][2] = { {1,1},{3,2},{7,5},{17,13},{127,97},{513,385},{640,480} };
        const int radii[] = {1,4,6,12,16,24,32};
        const int ND = 7, NR = 7;
        double worst_cpu = 0.0, worst_leg = 0.0;
        for (int di = 0; di < ND; ++di) for (int ri = 0; ri < NR; ++ri) {
            const int W = dims[di][0], H = dims[di][1], R = radii[ri];
            const int v = (di * 5 + ri * 3) % 32;        /* spread config variants */
            FditLensOpticsConfig c; fdit_lens_optics_default_config(&c);
            c.is_linear      = (v >> 1) & 1;
            c.ca_red_cyan    = ((v & 1) ? 0.005f : 0.0f);
            c.ca_blue_yellow = ((v & 1) ? -0.004f : 0.0f);
            c.invert_mask    = (v >> 3) & 1;
            c.halation_strength = 0.7f; c.halation_threshold = 0.7f;
            c.halation_radius_px = R; c.vignette_amount = 0.35f;
            const bool mask_on = (v >> 2) & 1;
            const bool inplace = (v >> 4) & 1;

            std::vector<float> src((size_t)W * H * 3), msk((size_t)W * H);
            synth(W, H, src, false); synth_mask(W, H, msk, false);
            ParityResult pr = run_parity(W, H, c, inplace, src, mask_on ? &msk : NULL);
            char msg[160];
            std::snprintf(msg, sizeof msg, "matrix %dx%d R%d ca%d lin%d ip%d finite",
                          W, H, R, (v & 1), c.is_linear, inplace);
            CHECK(pr.finite_ok, msg);
            std::snprintf(msg, sizeof msg, "matrix %dx%d R%d err_cpu<=2e-5", W, H, R);
            CHECK(!std::isnan(pr.err_cpu) && pr.err_cpu <= 2e-5, msg);
            std::snprintf(msg, sizeof msg, "matrix %dx%d R%d err_leg<=2e-5", W, H, R);
            CHECK(!std::isnan(pr.err_leg) && pr.err_leg <= 2e-5, msg);
            if (pr.err_cpu > worst_cpu) worst_cpu = pr.err_cpu;
            if (pr.err_leg > worst_leg) worst_leg = pr.err_leg;
        }
        std::printf("matrix worst err cpu %.3e legacy %.3e\n", worst_cpu, worst_leg);
    }

    /* ---- T4: exhaustive config cross at 127x97 (R=1 and R=32) ----- */
    {
        const int W = 127, H = 97;
        std::vector<float> src((size_t)W * H * 3), msk((size_t)W * H);
        synth(W, H, src, false); synth_mask(W, H, msk, false);
        double worst_cpu = 0.0, worst_leg = 0.0;
        for (int ca = 0; ca < 2; ++ca) for (int lin = 0; lin < 2; ++lin)
        for (int mon = 0; mon < 2; ++mon) for (int inv = 0; inv < 2; ++inv)
        for (int ip = 0; ip < 2; ++ip) for (int ri = 0; ri < 2; ++ri) {
            const int R = ri ? 32 : 1;                   /* includes R > W and R > H */
            FditLensOpticsConfig c; fdit_lens_optics_default_config(&c);
            c.is_linear = lin; c.invert_mask = inv;
            c.ca_red_cyan = ca ? 0.006f : 0.0f;
            c.ca_blue_yellow = ca ? -0.005f : 0.0f;
            c.halation_strength = 0.8f; c.halation_threshold = 0.65f;
            c.halation_radius_px = R; c.vignette_amount = ca ? -0.4f : 0.5f;
            ParityResult pr = run_parity(W, H, c, ip != 0, src, mon ? &msk : NULL);
            char msg[160];
            std::snprintf(msg, sizeof msg, "cross ca%d lin%d m%d i%d ip%d R%d cpu<=2e-5",
                          ca, lin, mon, inv, ip, R);
            CHECK(pr.finite_ok && !std::isnan(pr.err_cpu) && pr.err_cpu <= 2e-5, msg);
            std::snprintf(msg, sizeof msg, "cross ca%d lin%d m%d i%d ip%d R%d leg<=2e-5",
                          ca, lin, mon, inv, ip, R);
            CHECK(!std::isnan(pr.err_leg) && pr.err_leg <= 2e-5, msg);
            if (pr.err_cpu > worst_cpu) worst_cpu = pr.err_cpu;
            if (pr.err_leg > worst_leg) worst_leg = pr.err_leg;
        }
        std::printf("cross worst err cpu %.3e legacy %.3e\n", worst_cpu, worst_leg);
    }

    /* ---- T5: pathological NaN/Inf/3e38f src+mask parity ----------- */
    {
        const int dims[][2] = { {17,13},{127,97} };
        for (int di = 0; di < 2; ++di) {
            const int W = dims[di][0], H = dims[di][1];
            std::vector<float> src((size_t)W * H * 3), msk((size_t)W * H);
            synth(W, H, src, true); synth_mask(W, H, msk, true);
            for (int v = 0; v < 64; ++v) {          /* bit 5 toggles mask usage */
                const int R = (v & 1) ? 32 : 1;          /* R > W/H exercised too */
                FditLensOpticsConfig c; fdit_lens_optics_default_config(&c);
                c.is_linear = (v >> 1) & 1;              /* decode-overflow path */
                c.ca_red_cyan = ((v >> 2) & 1) ? -0.008f : 0.0f;
                c.ca_blue_yellow = ((v >> 2) & 1) ? 0.005f : 0.0f;
                c.invert_mask = (v >> 3) & 1;
                c.halation_strength = 0.7f; c.halation_threshold = 0.6f;
                c.halation_radius_px = R; c.vignette_amount = -0.5f;   /* brightening */
                const bool use_mask = (v >> 5) & 1;
                ParityResult pr = run_parity(W, H, c, ((v >> 4) & 1) != 0, src,
                                             use_mask ? &msk : NULL);
                char msg[160];
                std::snprintf(msg, sizeof msg, "patho %dx%d v%d finite", W, H, v);
                CHECK(pr.finite_ok, msg);
                std::snprintf(msg, sizeof msg, "patho %dx%d v%d cpu<=2e-5", W, H, v);
                CHECK(!std::isnan(pr.err_cpu) && pr.err_cpu <= 2e-5, msg);
                std::snprintf(msg, sizeof msg, "patho %dx%d v%d leg<=2e-5", W, H, v);
                CHECK(!std::isnan(pr.err_leg) && pr.err_leg <= 2e-5, msg);
            }
        }
    }

    /* ---- T6: cold-pool VRAM delta at 26MP + warm delta==0 ---------- */
    {
        const int BW = 6240, BH = 4160;                          /* 25.96 MP */
        const size_t BN = (size_t)BW * BH;
        const size_t MiB = (size_t)1 << 20;
        std::vector<float> hsrc(BN * 3);
        fill_random(hsrc, 20222u);
        for (int y = 0; y < BH; ++y) {                           /* realistic structure */
            float rowv = (float)y / (float)BH;
            for (int x = 0; x < BW; ++x) {
                size_t i = (size_t)y * BW + x;
                hsrc[3 * i]     = cl01d((double)hsrc[3 * i] * 0.7 + 0.3 * ((double)x / BW));
                hsrc[3 * i + 1] = cl01d((double)hsrc[3 * i + 1] * 0.7 + 0.3 * rowv);
                hsrc[3 * i + 2] = cl01d((double)hsrc[3 * i + 2] * 0.8 + 0.1);
            }
        }
        float* d_bs = NULL; float* d_bo = NULL;
        CU(cudaMalloc(&d_bs, BN * 3 * sizeof(float)));           /* cudaMalloc + sizeof copy */
        CU(cudaMalloc(&d_bo, BN * 3 * sizeof(float)));
        CU(cudaMemcpy(d_bs, hsrc.data(), BN * 3 * sizeof(float), cudaMemcpyHostToDevice));

        FditLensOpticsConfig ca; fdit_lens_optics_default_config(&ca);
        ca.is_linear = 1;                                        /* no sRGB decode storm */
        ca.halation_strength = 0.6f; ca.halation_threshold = 0.85f;
        ca.halation_radius_px = 6;                               /* case A: !ca && dst!=src */

        /* Kernels/modules were already warmed by the small-dim sections above, so the
         * first 26MP call below allocates ONLY the compacted scratch pool. */
        size_t f_free = 0, tot = 0;
        CU(cudaMemGetInfo(&f_free, &tot));
        CHECK(fdit_lens_optics_apply_f32(d_bs, d_bo, NULL, BW, BH, &ca, NULL) == 0, "26MP sol rc");
        CU(cudaDeviceSynchronize());
        size_t f_after = 0; CU(cudaMemGetInfo(&f_after, &tot));
        const long long sol_alloc = (long long)f_free - (long long)f_after;   /* bytes consumed */
        const long long want_sol = (long long)(BN * sizeof(float));          /* 1*n floats */
        std::printf("26MP SoL case-A pool %.1f MiB (want %.1f MiB)\n",
                    (double)sol_alloc / (double)MiB, (double)want_sol / (double)MiB);
        CHECK(sol_alloc >= want_sol - (long long)(8 * MiB) &&
              sol_alloc <= want_sol + (long long)(16 * MiB), "26MP sol pool ~= 1*n floats");
        CHECK(sol_alloc < (long long)(120 * MiB), "26MP sol pool < 120 MiB");

        /* Legacy grows the same cache from 1*n to 5*n floats: extra == 4*n floats. */
        setenv("FDIT_LENS_OPTICS_LEGACY", "1", 1);
        size_t f_l0 = 0; CU(cudaMemGetInfo(&f_l0, &tot));
        CHECK(fdit_lens_optics_apply_f32(d_bs, d_bo, NULL, BW, BH, &ca, NULL) == 0, "26MP leg rc");
        unsetenv("FDIT_LENS_OPTICS_LEGACY");
        CU(cudaDeviceSynchronize());
        size_t f_l1 = 0; CU(cudaMemGetInfo(&f_l1, &tot));
        const long long leg_extra = (long long)f_l0 - (long long)f_l1;
        const long long want_extra = (long long)(4 * BN * sizeof(float));
        std::printf("26MP legacy extra pool %.1f MiB (total legacy ~%.1f MiB vs SoL %.1f MiB)\n",
                    (double)leg_extra / (double)MiB,
                    (double)(sol_alloc + leg_extra) / (double)MiB, (double)sol_alloc / (double)MiB);
        CHECK(leg_extra >= want_extra - (long long)(8 * MiB) &&
              leg_extra <= want_extra + (long long)(16 * MiB), "26MP legacy extra ~= 4*n floats");

        /* Warm up once at 26MP (rule: warm before asserting delta==0), then re-baseline. */
        CHECK(fdit_lens_optics_apply_f32(d_bs, d_bo, NULL, BW, BH, &ca, NULL) == 0, "26MP warm rc");
        CU(cudaDeviceSynchronize());
        size_t f_base = 0; CU(cudaMemGetInfo(&f_base, &tot));
        for (int cyc = 0; cyc < 3; ++cyc) {                      /* 3 repeated cycles */
            CHECK(fdit_lens_optics_apply_f32(d_bs, d_bo, NULL, BW, BH, &ca, NULL) == 0, "26MP cyc rc");
            CU(cudaDeviceSynchronize());
            size_t f_now = 0; CU(cudaMemGetInfo(&f_now, &tot));
            const long long delta = (long long)f_now - (long long)f_base;
            CHECK(delta == 0, "26MP warm vram delta==0");           /* no per-cycle leak */
        }

        cudaFree(d_bs); cudaFree(d_bo);
    }

    /* ---- T7: interleaved ABBA 26MP benchmark legacy vs SoL --------- */
    {
        const int BW = 6240, BH = 4160;
        const size_t BN = (size_t)BW * BH;
        std::vector<float> hsrc(BN * 3);
        fill_random(hsrc, 31337u);
        for (int y = 0; y < BH; ++y) {
            float rowv = (float)y / (float)BH;
            for (int x = 0; x < BW; ++x) {
                size_t i = (size_t)y * BW + x;
                hsrc[3 * i]     = cl01d((double)hsrc[3 * i] * 0.7 + 0.3 * ((double)x / BW));
                hsrc[3 * i + 1] = cl01d((double)hsrc[3 * i + 1] * 0.7 + 0.3 * rowv);
                hsrc[3 * i + 2] = cl01d((double)hsrc[3 * i + 2] * 0.8 + 0.1);
            }
        }
        float* d_bs = NULL; float* d_bo = NULL;
        CU(cudaMalloc(&d_bs, BN * 3 * sizeof(float)));
        CU(cudaMalloc(&d_bo, BN * 3 * sizeof(float)));
        CU(cudaMemcpy(d_bs, hsrc.data(), BN * 3 * sizeof(float), cudaMemcpyHostToDevice));

        cudaEvent_t t0, t1; CU(cudaEventCreate(&t0)); CU(cudaEventCreate(&t1));

        auto time_call = [&](const FditLensOpticsConfig& c, bool inplace, bool legacy) -> double {
            if (legacy) setenv("FDIT_LENS_OPTICS_LEGACY", "1", 1);
            else        unsetenv("FDIT_LENS_OPTICS_LEGACY");
            float* dst_ptr = inplace ? d_bs : d_bo;
            CU(cudaEventRecord(t0));
            int rc = fdit_lens_optics_apply_f32(d_bs, dst_ptr, NULL, BW, BH, &c, NULL);
            CU(cudaEventRecord(t1));
            CU(cudaEventSynchronize(t1));
            float fms = 0.f; CU(cudaEventElapsedTime(&fms, t0, t1));
            CHECK(rc == 0, "bench rc");
            double ms = (double)fms;
            if (std::isnan(ms)) { CHECK(false, "bench nan latency"); ms = 1e9; }
            return ms;
        };

        struct BenchCfg { const char* name; int R; bool ca; bool inplace; };
        const BenchCfg cfgs[] = {
            { "halation R=6  out-of-place", 6,  false, false },
            { "halation R=16 + CA in-place", 16, true,  true  },
            { "halation R=32 out-of-place", 32, false, false },
        };
        const int REPS = 5;
        std::printf("ABBA 26MP benchmark (%d reps each path):\n", REPS);
        std::printf("%-30s %10s %10s %8s\n", "config", "legacy ms", "sol ms", "speedup");
        for (int k = 0; k < 3; ++k) {
            FditLensOpticsConfig c; fdit_lens_optics_default_config(&c);
            c.is_linear = 1;
            c.halation_strength = 0.6f; c.halation_threshold = 0.85f;
            c.halation_radius_px = cfgs[k].R;
            if (cfgs[k].ca) { c.ca_red_cyan = 0.004f; c.ca_blue_yellow = -0.003f; }

            time_call(c, cfgs[k].inplace, false);             /* warm SoL path once */
            time_call(c, cfgs[k].inplace, true);              /* warm legacy path once */

            double sum_sol = 0.0, sum_leg = 0.0;
            for (int r = 0; r < REPS; ++r) {                  /* interleaved A-B-B-A */
                sum_sol += time_call(c, cfgs[k].inplace, false);
                sum_leg += time_call(c, cfgs[k].inplace, true);
                sum_leg += time_call(c, cfgs[k].inplace, true);
                sum_sol += time_call(c, cfgs[k].inplace, false);
            }
            const double avg_sol = sum_sol / (2.0 * REPS);
            const double avg_leg = sum_leg / (2.0 * REPS);
            const double speedup = avg_leg / avg_sol;
            std::printf("%-30s %10.3f %10.3f %7.2fx\n", cfgs[k].name, avg_leg, avg_sol, speedup);
            char msg[160];
            std::snprintf(msg, sizeof msg, "ABBA %s: SoL faster than legacy", cfgs[k].name);
            CHECK(avg_sol < avg_leg, msg);
        }

        cudaEventDestroy(t0); cudaEventDestroy(t1);
        cudaFree(d_bs); cudaFree(d_bo);
    }

    std::printf("RESULT: %d pass / %d fail\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
