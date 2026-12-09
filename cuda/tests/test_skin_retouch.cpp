/* FD-W23b standalone test: fdit_skin_retouch defaults, NULL/invalid args, overlap
 * rejection, mask semantics (NULL/invert/protect), in-place parity, 0-ULP neutral
 * paths, CPU-reference parity (both color modes < 5e-5), step-edge sharpness, pore
 * preservation vs blotch reduction, shine suppression, 3e38f/NaN/Inf safety, and a
 * 26MP CUDA-event benchmark with VRAM-leak delta == 0 across warm-up + 3 cycles.
 * Output buffers are poisoned before every run; NaN checks use std::isnan; bit
 * probes compare uint32_t patterns; all cudaMemcpy byte counts are sizeof-scaled. */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <climits>
#include <limits>
#include <vector>
#include <cuda_runtime.h>

#include "fdit_skin_retouch.h"

static int g_fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::printf("FAIL %s @%d\n", msg, __LINE__); ++g_fail; } } while (0)
#define CU(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    std::printf("CUDA %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e)); ++g_fail; } } while (0)

static const double PTOL = 5e-5;   /* device float pipeline vs double CPU reference */

static double cl01(double v) { return v < 0 ? 0 : (v > 1 ? 1 : v); }
static int cli(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
static uint32_t bits(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }
static float fnan() { return std::numeric_limits<float>::quiet_NaN(); }
static float finf() { return std::numeric_limits<float>::infinity(); }

/* NaN-safe sanitize of a mask sample (non-finite -> 0), then clamp [0,1]. */
static double sanm(double m) { return std::isfinite(m) ? cl01(m) : 0.0; }

/* Mirror of the device channel prep: finite check, clamp [0,1] BEFORE powf, decode. */
static double chan(double c, bool lin) {
    double v = std::isfinite(c) ? cl01(c) : 0.0;
    return lin ? v : std::pow(v, 2.2);
}

static double luma3(double r, double g, double b) { return 0.2126 * r + 0.7152 * g + 0.0722 * b; }

/* Clamp config exactly like the host API does (NaN -> lo via !(v >= lo)). */
static FditSkinRetouchConfig ref_clamp_cfg(const FditSkinRetouchConfig& s) {
    FditSkinRetouchConfig c;
    auto cf = [](float v, float lo, float hi) { return (!(v >= lo)) ? lo : ((v > hi) ? hi : v); };
    c.smooth_strength   = cf(s.smooth_strength,   0.0f,  1.0f);
    c.spatial_radius_px = cli(s.spatial_radius_px, 2,     16);
    c.range_sigma       = cf(s.range_sigma,       0.02f, 0.40f);
    c.pore_preserve     = cf(s.pore_preserve,     0.0f,  1.0f);
    c.pore_radius_px    = cli(s.pore_radius_px,   1,     4);
    c.shine_suppress    = cf(s.shine_suppress,    0.0f,  1.0f);
    c.shine_threshold   = cf(s.shine_threshold,   0.65f, 0.98f);
    c.opacity           = cf(s.opacity,           0.0f,  1.0f);
    c.is_linear         = s.is_linear != 0 ? 1 : 0;
    c.invert_mask       = s.invert_mask != 0 ? 1 : 0;
    c.reserved[0] = c.reserved[1] = 0;
    return c;
}

/* Full CPU reference mirroring the device pipeline: fused sanitize/decode + exact
 * separable pore box means (divisor exactly (2r+1), replicate-padded taps), separable
 * joint-bilateral approximation with original-image luma guide in BOTH passes, HF
 * re-injection, hue-preserving shine pull, clamp-before-encode. Double accumulation;
 * device float noise is far below the asserted parity tolerance. */
static void cpu_ref(const std::vector<float>& src, const std::vector<float>* skin,
                    const std::vector<float>* prot, int W, int H,
                    const FditSkinRetouchConfig& raw_cfg, std::vector<float>& out) {
    const size_t n = (size_t)W * (size_t)H;
    FditSkinRetouchConfig c = ref_clamp_cfg(raw_cfg);

    if (c.opacity <= 0.0f || (c.smooth_strength <= 0.0f && c.shine_suppress <= 0.0f)) {
        out = src;                                          /* neutral: bitwise copy */
        return;
    }

    const int R = c.spatial_radius_px, pr = c.pore_radius_px;
    const float sig_s = (float)R / 3.0f;
    const double kss = (double)(0.5f / (sig_s * sig_s));
    const double kr = (double)(0.5f / (c.range_sigma * c.range_sigma));
    const double invn_box = (double)(1.0f / (float)(2 * pr + 1));

    std::vector<double> A(3 * n), Bx(3 * n), Ex(3 * n), C(3 * n), Dx(3 * n), Lw(n);
    /* Phase 1: complete the working plane A + luma BEFORE any neighbor-tap reads
     * (a single-pass fill would read A[x+d] for d>0 before it is assigned). */
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
        size_t i = (size_t)y * W + x, io = 3 * i;
        A[io]     = chan(src[io],     c.is_linear != 0);
        A[io + 1] = chan(src[io + 1], c.is_linear != 0);
        A[io + 2] = chan(src[io + 2], c.is_linear != 0);
        Lw[i] = luma3(A[io], A[io + 1], A[io + 2]);
    }
    /* Phase 2: box H + bilateral H taps over the completed A plane. */
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
        size_t i = (size_t)y * W + x, io = 3 * i;

        double br_ = 0, bg_ = 0, bb_ = 0;                   /* box H: exact /(2pr+1) */
        for (int d = -pr; d <= pr; ++d) {
            int jj = cli(x + d, 0, W - 1); size_t jo = ((size_t)y * W + (size_t)jj) * 3;
            br_ += A[jo]; bg_ += A[jo + 1]; bb_ += A[jo + 2];
        }
        Ex[io] = br_ * invn_box; Ex[io + 1] = bg_ * invn_box; Ex[io + 2] = bb_ * invn_box;

        double Lc = Lw[i], ar = 0, ag = 0, ab = 0, wsum = 0; /* bilateral H */
        for (int d = -R; d <= R; ++d) {
            int jj = cli(x + d, 0, W - 1); size_t jo = ((size_t)y * W + (size_t)jj) * 3;
            double ds = (double)d;
            double ws = std::exp(-(ds * ds) * kss);
            double dl = luma3(A[jo], A[jo + 1], A[jo + 2]) - Lc;   /* guide: ORIGINAL image */
            double wg = ws * std::exp(-(dl * dl) * kr);
            wsum += wg; ar += wg * A[jo]; ag += wg * A[jo + 1]; ab += wg * A[jo + 2];
        }
        Bx[io] = ar / wsum; Bx[io + 1] = ag / wsum; Bx[io + 2] = ab / wsum;
    }

    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
        size_t i = (size_t)y * W + x, io = 3 * i;
        double Lc = Lw[i], ar = 0, ag = 0, ab = 0, wsum = 0;
        for (int d = -R; d <= R; ++d) {                     /* bilateral V (guide from A) */
            int ii = cli(y + d, 0, H - 1); size_t jo = ((size_t)ii * W + (size_t)x) * 3;
            double ds = (double)d;
            double ws = std::exp(-(ds * ds) * kss);
            double dl = luma3(A[jo], A[jo + 1], A[jo + 2]) - Lc;
            double wg = ws * std::exp(-(dl * dl) * kr);
            wsum += wg; ar += wg * Bx[jo]; ag += wg * Bx[jo + 1]; ab += wg * Bx[jo + 2];
        }
        C[io] = ar / wsum; C[io + 1] = ag / wsum; C[io + 2] = ab / wsum;

        if (c.pore_preserve > 0.0f) {                       /* box V pass */
            double br_ = 0, bg_ = 0, bb_ = 0;
            for (int d = -pr; d <= pr; ++d) {
                int ii = cli(y + d, 0, H - 1); size_t jo = ((size_t)ii * W + (size_t)x) * 3;
                br_ += Ex[jo]; bg_ += Ex[jo + 1]; bb_ += Ex[jo + 2];
            }
            Dx[io] = br_ * invn_box; Dx[io + 1] = bg_ * invn_box; Dx[io + 2] = bb_ * invn_box;
        } else {                                            /* skipped box => HF == 0 */
            Dx[io] = A[io]; Dx[io + 1] = A[io + 1]; Dx[io + 2] = A[io + 2];
        }
    }

    out.assign(3 * n, 0.0f);
    const bool has_skin = skin != NULL, has_prot = prot != NULL;
    for (size_t i = 0; i < n; ++i) {
        size_t io = 3 * i;
        double wsk = has_skin ? sanm((*skin)[i]) : 1.0;
        if (has_skin && c.invert_mask != 0) wsk = 1.0 - wsk;
        double wpr = has_prot ? sanm((*prot)[i]) : 0.0;     /* NULL => factor absent */
        double w = (double)c.opacity * wsk * (1.0 - wpr);

        double r, g, b;
        if (!(w > 0.0)) { r = A[io]; g = A[io + 1]; b = A[io + 2]; }
        else {
            double k = (double)c.smooth_strength * w;
            double ppw = w * (double)c.pore_preserve * (double)c.smooth_strength;
            r = A[io]     + k * (C[io]     - A[io])     + ppw * (A[io]     - Dx[io]);
            g = A[io + 1] + k * (C[io + 1] - A[io + 1]) + ppw * (A[io + 1] - Dx[io + 1]);
            b = A[io + 2] + k * (C[io + 2] - A[io + 2]) + ppw * (A[io + 2] - Dx[io + 2]);
            if (c.shine_suppress > 0.0f) {
                double Lr = luma3(r, g, b);
                if (Lr > (double)c.shine_threshold) {
                    double t = (Lr - (double)c.shine_threshold) / (1.0 - (double)c.shine_threshold);
                    if (t > 1.0) t = 1.0;
                    double f = (double)c.shine_suppress * w * t;
                    double scale = 1.0 + f * ((double)c.shine_threshold / std::max(Lr, 1e-6) - 1.0); /* pull toward thr */
                    r *= scale; g *= scale; b *= scale;
                }
            }
        }
        if (!std::isfinite(r)) r = A[io];     else r = cl01(r);   /* clamp BEFORE powf */
        if (!std::isfinite(g)) g = A[io + 1]; else g = cl01(g);
        if (!std::isfinite(b)) b = A[io + 2]; else b = cl01(b);
        if (c.is_linear == 0) {                                           /* encode */
            r = std::pow(r, (double)(1.0f / 2.2f));
            g = std::pow(g, (double)(1.0f / 2.2f));
            b = std::pow(b, (double)(1.0f / 2.2f));
        }
        out[io] = (float)r; out[io + 1] = (float)g; out[io + 2] = (float)b;
    }
}

/* ------------------------------------------------------------------ */
/* Synthetic scenes                                                    */
/* ------------------------------------------------------------------ */

static void synth_general(int W, int H, std::vector<float>& rgb,
                          std::vector<float>& skin, std::vector<float>& prot) {
    rgb.resize((size_t)W * H * 3); skin.resize((size_t)W * H); prot.resize((size_t)W * H);
    uint32_t s = 12345u;
    auto rnd = [&]() { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return (double)(s & 0xffff) / 65535.0; };
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
        size_t i = (size_t)y * W + x, io = 3 * i;
        double u = x / (double)(W - 1), v = y / (double)(H - 1);
        double bl = 0.045 * std::sin(6.2831853 * x / 13.0 + 3.0 * v) + 0.030 * std::sin(6.2831853 * y / 17.0 - u);
        double po = 0.020 * std::sin(6.2831853 * x / 4.0) * std::sin(6.2831853 * y / 4.0 + 0.7);
        double nz = 0.010 * (rnd() - 0.5);
        double rr = 0.62 + 0.10 * u + 0.03 * std::sin(9.0 * v) + 0.6 * bl + po + nz;
        double gg = 0.52 + 0.08 * v + 0.03 * std::sin(7.0 * u) + 0.6 * bl + po + nz;
        double bb = 0.47 + 0.06 * u + 0.02 * std::cos(11.0 * v) + 0.6 * bl + po + nz;
        rgb[io] = (float)cl01(rr); rgb[io + 1] = (float)cl01(gg); rgb[io + 2] = (float)cl01(bb);
        double e = 4.0 * (u - 0.5) * (u - 0.5) + 4.0 * (v - 0.5) * (v - 0.5);
        skin[i] = (float)(e < 1.0 ? 1.0 : (e < 1.4 ? (1.4 - e) / 0.4 : 0.0));
        prot[i] = ((std::fabs(v - 0.72) < 0.03 && u > 0.25 && u < 0.75) || (i % 997 == 0)) ? 1.0f : 0.0f;
    }
}

/* Flat background + sharp dark "eyelash" bar + bright "chain" lines (edge test). */
static void synth_edge(int W, int H, std::vector<float>& rgb) {
    rgb.assign((size_t)W * H * 3, 0.55f);
    int xl = W / 4, xc = (3 * W) / 4;
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
        size_t io = ((size_t)y * W + x) * 3;
        double v = (x >= xl - 2 && x <= xl + 1) ? 0.06                 /* eyelash bar   */
               : ((x == xc || x == xc + 1) ? 0.98 : 0.55);             /* chain lines   */
        rgb[io] = rgb[io + 1] = rgb[io + 2] = (float)v;
    }
}

/* Left half: pore texture only (period 4px). Right half: blotch only (period 14px). */
static void synth_poreblotch(int W, int H, std::vector<float>& rgb) {
    rgb.assign((size_t)W * H * 3, 0.6f);
    int hw = W / 2;
    for (int y = 8; y < H - 8; ++y) for (int x = hw + 8; x < W - 8; ++x) {   /* blotch side */
        size_t io = ((size_t)y * W + x) * 3;
        double v = cl01(0.6 + 0.06 * std::sin(6.2831853 * x / 14.0 + 0.9));
        rgb[io] = rgb[io + 1] = rgb[io + 2] = (float)v;
    }
    for (int y = 8; y < H - 8; ++y) for (int x = 8; x < hw - 8; ++x) {       /* pore side */
        size_t io = ((size_t)y * W + x) * 3;
        double v = cl01(0.6 + 0.05 * std::sin(6.2831853 * x / 4.0));
        rgb[io] = rgb[io + 1] = rgb[io + 2] = (float)v;
    }
}

/* Glare plateau scene: top split_row rows at high luminance ("shine"), rest low. */
static void synth_shine(int W, int H, std::vector<float>& rgb, int split_row) {
    rgb.assign((size_t)W * H * 3, 0.45f);
    for (int y = 0; y < split_row && y < H; ++y) for (int x = 0; x < W; ++x) {
        size_t io = ((size_t)y * W + x) * 3;
        rgb[io] = rgb[io + 1] = rgb[io + 2] = 0.95f;
    }
}

/* ------------------------------------------------------------------ */

static float* d_upload(const std::vector<float>& h) {
    float* d = NULL;
    CU(cudaMalloc(&d, h.size() * sizeof(float)));          /* sizeof-scaled bytes */
    if (!h.empty()) CU(cudaMemcpy(d, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
    return d;
}

static double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) m = std::max(m, std::fabs((double)a[i] - (double)b[i]));
    return m;
}

static bool all_finite_01(const std::vector<float>& v) {
    for (size_t i = 0; i < v.size(); ++i) {
        float f = v[i];
        if (!std::isfinite(f)) return false;
        if (!(f >= -1e-6f && f <= 1.0f + 1e-6f)) return false;   /* NaN fails both tests */
    }
    return true;
}

/* HF energy metric: mean squared deviation from a replicate-padded box radius r. */
static double hf_energy(const std::vector<float>& v, int W, int H, int r, int x0, int x1, int y0, int y1) {
    double acc = 0; long cnt = 0;
    for (int y = y0; y <= y1; ++y) for (int x = x0; x <= x1; ++x) {
        double bx = 0; 
        for (int dy = -r; dy <= r; ++dy) for (int dx = -r; dx <= r; ++dx) {
            int yy = cli(y + dy, 0, H - 1), xx = cli(x + dx, 0, W - 1);
            bx += v[((size_t)yy * W + xx) * 3];                 /* luma-proxy: red channel */
        }
        bx /= (double)((2 * r + 1) * (2 * r + 1));
        double d = (double)v[((size_t)y * W + x) * 3] - bx;
        acc += d * d; ++cnt;
    }
    return cnt > 0 ? acc / (double)cnt : 0.0;
}

int main() {
    CHECK(sizeof(FditSkinRetouchConfig) == 48 && alignof(FditSkinRetouchConfig) == 4, "layout");

    /* ---- defaults & NULL-safe config ---- */
    FditSkinRetouchConfig dflt;
    fdit_skin_retouch_default_config(&dflt);
    CHECK(dflt.smooth_strength == 0.65f && dflt.spatial_radius_px == 6 && dflt.range_sigma == 0.12f &&
          dflt.pore_preserve == 1.0f && dflt.pore_radius_px == 2 && dflt.shine_suppress == 0.5f &&
          dflt.shine_threshold == 0.85f && dflt.opacity == 1.0f && dflt.is_linear == 0 &&
          dflt.invert_mask == 0 && dflt.reserved[0] == 0 && dflt.reserved[1] == 0, "defaults");
    fdit_skin_retouch_default_config(NULL);                /* must not crash */

    const int TW = 128, TH = 96; const size_t TN = (size_t)TW * TH; const size_t RB = TN * 3 * sizeof(float);
    std::vector<float> gsrc, gskin, gprot;
    synth_general(TW, TH, gsrc, gskin, gprot);

    float *dg = NULL, *ddst = NULL, *ddst2 = NULL, *dsk = NULL, *dpt = NULL;
    dg    = d_upload(gsrc);
    ddst  = d_upload(std::vector<float>(TN * 3, 0.0f));
    ddst2 = d_upload(std::vector<float>(TN * 3, 0.0f));
    dsk   = d_upload(gskin);
    dpt   = d_upload(gprot);

    /* ---- T1: NULL / invalid args are silent no-ops leaving dst untouched ---- */
    {
        std::vector<float> poison(TN * 3);
        for (size_t i = 0; i < poison.size(); ++i) poison[i] = 0.25f + (float)(i % 7) * 0.01f;
        float* dp = d_upload(poison);
        fdit_skin_retouch_apply_f32(NULL, dp, NULL, NULL, TW, TH, &dflt, NULL);            /* null src   */
        fdit_skin_retouch_apply_f32(dg, NULL, NULL, NULL, TW, TH, &dflt, NULL);            /* null dst   */
        fdit_skin_retouch_apply_f32(dg, dp, NULL, NULL, 0, TH, &dflt, NULL);               /* zero w     */
        fdit_skin_retouch_apply_f32(dg, dp, NULL, NULL, TW, -7, &dflt, NULL);              /* neg h      */
        fdit_skin_retouch_apply_f32(dg, dp, NULL, NULL, INT_MAX, INT_MAX, &dflt, NULL);    /* overflow   */
        CU(cudaStreamSynchronize(NULL));
        std::vector<float> hb(TN * 3);
        CU(cudaMemcpy(hb.data(), dp, RB, cudaMemcpyDeviceToHost));                         /* sizeof bytes */
        bool same = true;
        for (size_t i = 0; i < hb.size(); ++i) if (bits(hb[i]) != bits(poison[i])) same = false;
        CHECK(same && !std::isnan((double)hb[0]), "T1 invalid args no-op");
        cudaFree(dp);
    }

    /* ---- T1b: NULL cfg selects documented defaults (bit-exact vs explicit) ---- */
    {
        CU(cudaMemset(ddst, 0x7f, RB)); CU(cudaMemset(ddst2, 0x7f, RB));                   /* poison first */
        fdit_skin_retouch_apply_f32(dg, ddst, dsk, dpt, TW, TH, &dflt, NULL);
        fdit_skin_retouch_apply_f32(dg, ddst2, dsk, dpt, TW, TH, NULL, NULL);              /* NULL cfg     */
        CU(cudaDeviceSynchronize());
        std::vector<float> h1(TN * 3), h2(TN * 3);
        CU(cudaMemcpy(h1.data(), ddst, RB, cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(h2.data(), ddst2, RB, cudaMemcpyDeviceToHost));
        bool eq = true; for (size_t i = 0; i < h1.size(); ++i) if (bits(h1[i]) != bits(h2[i])) eq = false;
        CHECK(eq && bits(h1[0]) != 0x7f7f7f7fu && !std::isnan((double)h1[0]), "T1b null cfg == defaults");
        CHECK(all_finite_01(h1), "T1b outputs finite [0,1]");
    }

    /* ---- T2: partial-overlap & dst-vs-mask rejection (uintptr wrap-safe ranges) ---- */
    {
        std::vector<float> pat(2u * (RB / sizeof(float)) + 128u);   /* room for src AND dst regions */
        for (size_t i = 0; i < pat.size(); ++i) pat[i] = 0.1f + (float)(i % 13) * 0.05f;
        float* ob = d_upload(pat);
        float* o_src = ob;                                     /* full-range buffer         */
        float* o_dst_partial = ob + (RB / sizeof(float)) - 64u;/* partial overlap with src  */
        fdit_skin_retouch_apply_f32(o_src, o_dst_partial, NULL, NULL, TW, TH, &dflt, NULL);
        std::vector<float> hb(pat.size());
        CU(cudaMemcpy(hb.data(), ob, pat.size() * sizeof(float), cudaMemcpyDeviceToHost));  /* sizeof */
        bool same = true; for (size_t i = 0; i < pat.size(); ++i) if (bits(hb[i]) != bits(pat[i])) same = false;
        CHECK(same, "T2 partial src/dst overlap rejected");

        float* o_dst_mask = ob + RB / sizeof(float);           /* dst region                */
        fdit_skin_retouch_apply_f32(o_src, o_dst_mask, o_dst_mask, NULL, TW, TH, &dflt, NULL);   /* dst==skin    */
        fdit_skin_retouch_apply_f32(o_src, o_dst_mask + 64u, NULL, o_dst_mask + 8u, TW, TH, &dflt, NULL); /* dst~protect */
        CU(cudaMemcpy(hb.data(), ob, pat.size() * sizeof(float), cudaMemcpyDeviceToHost));
        same = true; for (size_t i = 0; i < pat.size(); ++i) if (bits(hb[i]) != bits(pat[i])) same = false;
        CHECK(same, "T2 dst-vs-mask aliasing rejected");
        cudaFree(ob);
    }

    /* ---- T3a: NULL masks == neutral ones-skin/zeros-protect map (bit-exact) ---- */
    {
        std::vector<float> ones_s(TN, 1.0f), zeros_p(TN, 0.0f);
        float* d1s = d_upload(ones_s); float* d1p = d_upload(zeros_p);
        CU(cudaMemset(ddst, 0x7f, RB)); CU(cudaMemset(ddst2, 0x7f, RB));                   /* poison first */
        fdit_skin_retouch_apply_f32(dg, ddst, NULL, NULL, TW, TH, &dflt, NULL);            /* NULL masks   */
        fdit_skin_retouch_apply_f32(dg, ddst2, d1s, d1p, TW, TH, &dflt, NULL);             /* neutral maps */
        CU(cudaDeviceSynchronize());
        std::vector<float> h1(TN * 3), h2(TN * 3);
        CU(cudaMemcpy(h1.data(), ddst, RB, cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(h2.data(), ddst2, RB, cudaMemcpyDeviceToHost));
        bool eq = true; for (size_t i = 0; i < h1.size(); ++i) if (bits(h1[i]) != bits(h2[i])) eq = false;
        CHECK(eq && bits(h1[0]) != 0x7f7f7f7fu && !std::isnan((double)h1[0]), "T3a NULL masks == neutral maps");
        cudaFree(d1s); cudaFree(d1p);
    }

    /* ---- T3b: invert_mask on binary skin map == non-inverted run on complement ---- */
    {
        std::vector<float> bm(TN), bmc(TN);
        for (size_t i = 0; i < TN; ++i) { bm[i] = ((i / 7) % 3 == 0) ? 1.0f : 0.0f; bmc[i] = 1.0f - bm[i]; }
        float* dbm = d_upload(bm); float* dbmc = d_upload(bmc);
        FditSkinRetouchConfig cl = dflt; cl.is_linear = 1;   /* linear: exact bit probes   */
        FditSkinRetouchConfig ci = cl; ci.invert_mask = 1;
        CU(cudaMemset(ddst, 0x7f, RB)); CU(cudaMemset(ddst2, 0x7f, RB));
        fdit_skin_retouch_apply_f32(dg, ddst, dbm, NULL, TW, TH, &ci, NULL);     /* inverted   */
        fdit_skin_retouch_apply_f32(dg, ddst2, dbmc, NULL, TW, TH, &cl, NULL);   /* complement */
        CU(cudaDeviceSynchronize());
        std::vector<float> h1(TN * 3), h2(TN * 3);
        CU(cudaMemcpy(h1.data(), ddst, RB, cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(h2.data(), ddst2, RB, cudaMemcpyDeviceToHost));
        bool eq = true; for (size_t i = 0; i < h1.size(); ++i) if (bits(h1[i]) != bits(h2[i])) eq = false;
        CHECK(eq && !std::isnan((double)h1[0]), "T3b invert == complement bit-exact");
        cudaFree(dbm); cudaFree(dbmc);
    }

    /* ---- T4: CPU-reference parity in both color modes + mask variants (<5e-5) ---- */
    {
        struct V { const char* name; FditSkinRetouchConfig c; int use_masks; };
        FditSkinRetouchConfig vB = dflt; vB.is_linear = 1;
        FditSkinRetouchConfig vC = dflt; vC.invert_mask = 1; vC.shine_suppress = 1.0f;
        vC.shine_threshold = 0.7f; vC.smooth_strength = 0.9f; vC.pore_preserve = 0.5f; vC.pore_radius_px = 3;
        V vs[] = {{"sRGB+masks", dflt, 1}, {"linear+masks", vB, 1}, {"invert+shine", vC, 1}, {"NULL masks", dflt, 0}};
        for (const V& v : vs) {
            CU(cudaMemset(ddst, 0x7f, RB));                                          /* poison before run */
            fdit_skin_retouch_apply_f32(dg, ddst,
                                        v.use_masks ? dsk : NULL,
                                        v.use_masks ? dpt : NULL,
                                        TW, TH, &v.c, NULL);
            CU(cudaDeviceSynchronize());
            std::vector<float> hd(TN * 3), rf;
            CU(cudaMemcpy(hd.data(), ddst, RB, cudaMemcpyDeviceToHost));             /* sizeof bytes */
            cpu_ref(gsrc,
                    v.use_masks ? &gskin : NULL,
                    v.use_masks ? &gprot : NULL,
                    TW, TH, v.c, rf);
            double mae = max_abs_diff(hd, rf);
            CHECK(mae <= PTOL && !std::isnan(mae), v.name);
            CHECK(all_finite_01(hd), v.name);
        }
    }

    /* ---- T5: dst==src in-place is bit-identical to out-of-place ---- */
    {
        float* din = d_upload(gsrc);
        CU(cudaMemset(ddst, 0x7f, RB)); CU(cudaMemset(ddst2, 0x7f, RB));
        fdit_skin_retouch_apply_f32(dg, ddst, NULL, NULL, TW, TH, &dflt, NULL);     /* out-of-place */
        fdit_skin_retouch_apply_f32(din, din, NULL, NULL, TW, TH, &dflt, NULL);     /* in-place     */
        CU(cudaDeviceSynchronize());
        std::vector<float> h1(TN * 3), h2(TN * 3);
        CU(cudaMemcpy(h1.data(), ddst, RB, cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(h2.data(), din, RB, cudaMemcpyDeviceToHost));                 /* sizeof bytes */
        bool eq = true; for (size_t i = 0; i < h1.size(); ++i) if (bits(h1[i]) != bits(h2[i])) eq = false;
        CHECK(eq && all_finite_01(h2), "T5 in-place == out-of-place bit-exact");

        /* neutral opacity=0 with dst==src must be a guarded no-op (buffer untouched) */
        FditSkinRetouchConfig c0 = dflt; c0.opacity = 0.0f;
        CU(cudaMemcpy(din, gsrc.data(), gsrc.size() * sizeof(float), cudaMemcpyHostToDevice)); /* sizeof */
        fdit_skin_retouch_apply_f32(din, din, NULL, NULL, TW, TH, &c0, NULL);
        CU(cudaDeviceSynchronize());
        std::vector<float> h3(TN * 3);
        CU(cudaMemcpy(h3.data(), din, RB, cudaMemcpyDeviceToHost));
        bool eq2 = true; for (size_t i = 0; i < h3.size(); ++i) if (bits(h3[i]) != bits(gsrc[i])) eq2 = false;
        CHECK(eq2, "T5b in-place neutral no-op untouched");
        cudaFree(din);
    }

    /* ---- T6: 0-ULP neutral paths -- opacity=0 and smooth==0&&shine==0 are D2D copies ---- */
    {
        FditSkinRetouchConfig c_op0 = dflt; c_op0.opacity = 0.0f;
        FditSkinRetouchConfig c_neu = dflt; c_neu.smooth_strength = 0.0f; c_neu.shine_suppress = 0.0f;
        const FditSkinRetouchConfig* neutrals[] = { &c_op0, &c_neu };
        for (int k = 0; k < 2; ++k) {
            CU(cudaMemset(ddst, 0x7f, RB));                                          /* poison first */
            fdit_skin_retouch_apply_f32(dg, ddst, NULL, NULL, TW, TH, neutrals[k], NULL);
            CU(cudaDeviceSynchronize());
            std::vector<float> hd(TN * 3);
            CU(cudaMemcpy(hd.data(), ddst, RB, cudaMemcpyDeviceToHost));             /* sizeof bytes */
            bool eq = true; for (size_t i = 0; i < hd.size(); ++i) if (bits(hd[i]) != bits(gsrc[i])) eq = false;
            CHECK(eq && bits(hd[0]) != 0x7f7f7f7fu && !std::isnan((double)hd[0]), "T6 0-ULP neutral copy");
        }
    }

    /* ---- T7: step-edge sharpness -- eyelash bar / chain lines survive smoothing ---- */
    {
        std::vector<float> esrc;
        synth_edge(TW, TH, esrc);
        float* de = d_upload(esrc);
        FditSkinRetouchConfig ce = dflt;
        ce.is_linear = 1; ce.spatial_radius_px = 8; ce.range_sigma = 0.02f;
        ce.smooth_strength = 1.0f; ce.pore_preserve = 1.0f; ce.pore_radius_px = 2;
        ce.shine_suppress = 0.0f; ce.opacity = 1.0f;
        CU(cudaMemset(ddst, 0x7f, RB));                                               /* poison first */
        fdit_skin_retouch_apply_f32(de, ddst, NULL, NULL, TW, TH, &ce, NULL);
        CU(cudaDeviceSynchronize());
        std::vector<float> ho(TN * 3);
        CU(cudaMemcpy(ho.data(), ddst, RB, cudaMemcpyDeviceToHost));                  /* sizeof bytes */
        CHECK(all_finite_01(ho), "T7 finite [0,1]");
        auto px = [&](int x, int y) { return ho[((size_t)y * TW + x) * 3]; };         /* gray scene: r=g=b */
        int xl = TW / 4, xc = (3 * TW) / 4, ym = TH / 2;
        double lash = px(xl - 1, ym), chain = px(xc, ym), flat = px(5 * TW / 8, ym);
        CHECK(lash < 0.35 && chain > 0.75 && std::fabs(flat - 0.55) < 5e-3,
              "T7 edges preserved + flat identity");
        CHECK(std::fabs(chain - lash) > 0.5, "T7 contrast preserved (>54%)");
        cudaFree(de);
    }

    /* ---- T8: pore preservation vs blotch reduction (HF energy metrics) ---- */
    {
        std::vector<float> psrc;
        synth_poreblotch(TW, TH, psrc);
        float* dpb = d_upload(psrc);
        FditSkinRetouchConfig cp = dflt;
        cp.is_linear = 1; cp.spatial_radius_px = 16; cp.range_sigma = 0.12f;
        cp.smooth_strength = 1.0f; cp.pore_preserve = 1.0f; cp.pore_radius_px = 2;
        cp.shine_suppress = 0.0f; cp.opacity = 1.0f;
        CU(cudaMemset(ddst, 0x7f, RB));                                               /* poison first */
        fdit_skin_retouch_apply_f32(dpb, ddst, NULL, NULL, TW, TH, &cp, NULL);
        CU(cudaDeviceSynchronize());
        std::vector<float> ho(TN * 3);
        CU(cudaMemcpy(ho.data(), ddst, RB, cudaMemcpyDeviceToHost));                  /* sizeof bytes */
        CHECK(all_finite_01(ho), "T8 finite [0,1]");
        const int hw = TW / 2;
        double epl_pre = hf_energy(psrc, TW, TH, 2, 20, hw - 20, 20, TH - 21);
        double epl_post = hf_energy(ho, TW, TH, 2, 20, hw - 20, 20, TH - 21);
        double epr_pre = hf_energy(psrc, TW, TH, 2, hw + 20, TW - 21, 20, TH - 21);
        double epr_post = hf_energy(ho, TW, TH, 2, hw + 20, TW - 21, 20, TH - 21);
        std::printf("T8 pore retention %.3f blotch residual %.3f\n",
                    epl_pre > 0 ? epl_post / epl_pre : 0.0,
                    epr_pre > 0 ? epr_post / epr_pre : 0.0);
        CHECK(epl_pre > 1e-9 && epr_pre > 1e-9 && !std::isnan(epl_pre) && !std::isnan(epr_pre), "T8 metric sanity");
        CHECK(epl_post >= 0.7 * epl_pre, "T8 pores stay crisp (>=70% HF retained)");
        CHECK(epr_post <= 0.5 * epr_pre, "T8 blotch reduced (<=50% HF residual)");
        cudaFree(dpb);
    }

    /* ---- T9: shine suppression -- glare plateau edge attenuated toward smoothed luma ---- */
    {
        std::vector<float> ssrc;
        synth_shine(TW, TH, ssrc, TH / 2);
        float* ds = d_upload(ssrc);
        FditSkinRetouchConfig csh_on = dflt;
        csh_on.is_linear = 1; csh_on.shine_suppress = 1.0f; csh_on.shine_threshold = 0.7f;
        csh_on.smooth_strength = 0.8f; csh_on.pore_preserve = 0.0f;   /* isolate shine */
        FditSkinRetouchConfig csh_off = csh_on; csh_off.shine_suppress = 0.0f;
        CU(cudaMemset(ddst, 0x7f, RB)); CU(cudaMemset(ddst2, 0x7f, RB));              /* poison first */
        fdit_skin_retouch_apply_f32(ds, ddst, NULL, NULL, TW, TH, &csh_on, NULL);
        fdit_skin_retouch_apply_f32(ds, ddst2, NULL, NULL, TW, TH, &csh_off, NULL);
        CU(cudaDeviceSynchronize());
        std::vector<float> hon(TN * 3), hoff(TN * 3);
        CU(cudaMemcpy(hon.data(), ddst, RB, cudaMemcpyDeviceToHost));                 /* sizeof bytes */
        CU(cudaMemcpy(hoff.data(), ddst2, RB, cudaMemcpyDeviceToHost));               /* sizeof bytes */
        CHECK(all_finite_01(hon) && all_finite_01(hoff), "T9 finite [0,1]");
        auto pix = [&](const std::vector<float>& v, int x, int y, int ch) { return v[((size_t)y * TW + x) * 3u + ch]; };
        auto pluma = [&](const std::vector<float>& v, int x, int y) { return luma3(pix(v,x,y,0), pix(v,x,y,1), pix(v,x,y,2)); };
        int bx = TW / 2, by_edge = TH / 2 - 1;                   /* last glare row (adjacent to bg) */
        double lon = pluma(hon, bx, by_edge), loff = pluma(hoff, bx, by_edge);
        CHECK(lon < loff - 1e-5 && !std::isnan(lon) && !std::isnan(loff), "T9 glare attenuated vs control");
        CHECK(bits(pix(hon, bx, by_edge, 0)) == bits(pix(hon, bx, by_edge, 1)) &&
              bits(pix(hon, bx, by_edge, 1)) == bits(pix(hon, bx, by_edge, 2)), "T9 hue preserved (gray stays gray)");
        int fx = TW / 4, fy = (3 * TH) / 4;                      /* deep bg: shine inactive */
        CHECK(bits(pix(hon, fx, fy, 0)) == bits(pix(hoff, fx, fy, 0)) &&
              bits(pix(hon, fx, fy, 1)) == bits(pix(hoff, fx, fy, 1)) &&
              bits(pix(hon, fx, fy, 2)) == bits(pix(hoff, fx, fy, 2)), "T9 sub-threshold pixels untouched bit-exact");
        cudaFree(ds);
    }

    /* ---- T10: numerical safety -- 3e38f src values & NaN/Inf masks stay finite ---- */
    {
        std::vector<float> dsrc = gsrc, dsk_d = gskin, dpt_d = gprot;
        for (size_t i = 0; i < dsrc.size(); i += 37) dsrc[i] = (i % 74 == 0) ? 3e38f : finf();
        for (size_t i = 0; i < TN; i += 41) { dsk_d[i] = fnan(); }
        for (size_t i = 7; i < TN; i += 53) { dpt_d[i] = (i % 106 == 7) ? -finf() : 1.5f; }
        float* dd_src = d_upload(dsrc); float* dd_sk = d_upload(dsk_d); float* dd_pt = d_upload(dpt_d);
        FditSkinRetouchConfig cd = dflt; cd.is_linear = 1;      /* linear: no encode rounding noise */
        CU(cudaMemset(ddst, 0x7f, RB));                                               /* poison first */
        fdit_skin_retouch_apply_f32(dd_src, ddst, dd_sk, dd_pt, TW, TH, &cd, NULL);
        CU(cudaDeviceSynchronize());
        std::vector<float> hd(TN * 3), rf;
        CU(cudaMemcpy(hd.data(), ddst, RB, cudaMemcpyDeviceToHost));                  /* sizeof bytes */
        cpu_ref(dsrc, &dsk_d, &dpt_d, TW, TH, cd, rf);
        double mae = max_abs_diff(hd, rf);
        CHECK(all_finite_01(hd) && !std::isnan(mae) && mae <= PTOL,
              "T10 huge/NaN/Inf inputs sanitized + parity");
        cudaFree(dd_src); cudaFree(dd_sk); cudaFree(dd_pt);
    }

    /* ---- T11: 26MP CUDA-event benchmark; warm up once then delta==0 across 3 cycles ---- */
    {
        const int MW = 6080, MH = 4320;                          /* ~26.3 MP */
        const size_t MN = (size_t)MW * (size_t)MH;
        std::vector<float> mg(MN * 3), ms(MN), mp(MN);
        synth_general(MW, MH, mg, ms, mp);                       /* host build once */

        cudaEvent_t t0, t1;
        CU(cudaEventCreate(&t0)); CU(cudaEventCreate(&t1));
        auto cycle = [&](bool timed) -> double {
            float *cg = NULL, *cd_ = NULL, *cs = NULL, *cp_ = NULL;
            size_t fb = 0, fa = 0, tot = 0;
            if (timed) CU(cudaMemGetInfo(&fb, &tot));            /* snapshot before alloc */
            CU(cudaMalloc(&cg, MN * 3 * sizeof(float)));         /* sizeof-scaled bytes   */
            CU(cudaMalloc(&cd_, MN * 3 * sizeof(float)));
            CU(cudaMalloc(&cs, MN * sizeof(float)));
            CU(cudaMalloc(&cp_, MN * sizeof(float)));
            CU(cudaMemset(cd_, 0x7f, MN * 3 * sizeof(float)));   /* poison output buffer   */
            CU(cudaMemcpy(cg, mg.data(), mg.size() * sizeof(float), cudaMemcpyHostToDevice));
            CU(cudaMemcpy(cs, ms.data(), ms.size() * sizeof(float), cudaMemcpyHostToDevice));
            CU(cudaMemcpy(cp_, mp.data(), mp.size() * sizeof(float), cudaMemcpyHostToDevice));
            double ms_out = 0.0;
            if (timed) {
                CU(cudaEventRecord(t0));
                fdit_skin_retouch_apply_f32(cg, cd_, cs, cp_, MW, MH, &dflt, NULL);
                CU(cudaEventRecord(t1));
                CU(cudaEventSynchronize(t1));
                float fms = 0.f; CU(cudaEventElapsedTime(&fms, t0, t1));
                ms_out = (double)fms;
            } else {
                fdit_skin_retouch_apply_f32(cg, cd_, cs, cp_, MW, MH, &dflt, NULL);
            }
            CU(cudaDeviceSynchronize());
            cudaFree(cg); cudaFree(cd_); cudaFree(cs); cudaFree(cp_);
            CU(cudaDeviceSynchronize());
            if (timed) {                                         /* leak assert: delta==0 */
                CU(cudaMemGetInfo(&fa, &tot));                   /* after free+sync       */
                long long delta = (long long)fa - (long long)fb;
                CHECK(delta == 0, "T11 vram delta==0");
            }
            return ms_out;
        };
        cycle(false);                                            /* warm up once first */
        double worst_ms = 0.0;
        for (int cyc = 0; cyc < 3; ++cyc) {
            double m = cycle(true);
            if (m > worst_ms) worst_ms = m;
        }
        std::printf("26MP worst latency %.2f ms\n", worst_ms);
        CHECK(worst_ms < 10.0 && !std::isnan(worst_ms), "T11 latency bound (<10ms target)");
        cudaEventDestroy(t0); cudaEventDestroy(t1);
    }

    cudaFree(dg); cudaFree(ddst); cudaFree(ddst2); cudaFree(dsk); cudaFree(dpt);
    std::printf(g_fail == 0 ? "PASS fdit_skin_retouch\n" : "FAIL fdit_skin_retouch\n");
    return g_fail == 0 ? 0 : 1;
}
