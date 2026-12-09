/* FD-W22b standalone test: fdit_lens_optics defaults, error codes, dst==mask rejection,
 * in-place dst==src (vignette-only AND CA+halation), 0-ULP identity/opacity=0 bit-exactness,
 * exact radial symmetry & highlight protection, CA shift accuracy, halation red-orange glow
 * vs CPU reference (<5e-5), 3e38f/NaN/Inf src+mask safety, tiny-dim smoke, and a 26MP CUDA
 * event benchmark with VRAM leak delta==0 checks (warm up once first; std::isnan only;
 * NaN compared via uint32_t bit patterns). */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>

#include "fdit_lens_optics.h"

static int g_fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::printf("FAIL %s @%d\n", msg, __LINE__); ++g_fail; } } while (0)
#define CU(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    std::printf("CUDA %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e)); ++g_fail; } } while (0)

static double cl01d(double v) { return std::isfinite(v) ? (v < 0 ? 0 : (v > 1 ? 1 : v)) : 0.0; }
static int cli(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
static uint32_t bits(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }

/* Mirror of fd_lo_chan: non-finite -> 0, clamp [0,1] BEFORE any powf decode
 * (3e38f saturates to white instead of overflowing to Inf -> 0), optional sRGB decode. */
static double chan_ref(double c, bool lin) {
    double v = std::isfinite(c) ? c : 0.0;
    v = cl01d(v);                                        /* clamp BEFORE decode */
    if (!lin) v = (v <= 0.04045) ? v / 12.92 : std::pow((v + 0.055) / 1.055, 2.4);
    return cl01d(v);                                     /* defensive re-clamp */
}

/* Mirror of fd_lo_encode_out: clamp [0,1], then re-encode linear->sRGB when !lin. */
static double enc_ref(double v, bool lin) {
    v = cl01d(v);
    if (!lin) v = (v <= 0.0031308) ? 12.92 * v : 1.055 * std::pow(v, 1.0 / 2.4) - 0.055;
    return cl01d(v);
}

static double smoothstep_ref(double lo, double hi, double x) {
    double t = cl01d((x - lo) / (hi - lo));
    return t * t * (3.0 - 2.0 * t);
}

/* Bilinear tap mirroring fd_lo_sample_rgb (replicate-clamped taps). */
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

/* Full CPU reference of the lens pipeline (mirrors every kernel stage & guard). */
static void cpu_apply(const std::vector<float>& src, const std::vector<float>* mask,
                      int W, int H, const FditLensOpticsConfig& c, std::vector<double>& out) {
    size_t n = (size_t)W * H;
    out.assign(3 * n, 0.0);

    const bool ca_active = (c.ca_red_cyan != 0.0f || c.ca_blue_yellow != 0.0f);
    const bool halo_active = (c.halation_strength > 0.0f);
    const bool neutral = (c.opacity == 0.0f) || (!ca_active && !halo_active && c.vignette_amount == 0.0f);
    if (neutral) {                                   /* raw bit-exact identity copy */
        for (size_t i = 0; i < 3 * n; ++i) out[i] = (double)src[i];
        return;
    }

    /* Sanitized source plane. */
    std::vector<double> s3(3 * n);
    bool lin = c.is_linear != 0;
    for (size_t i = 0; i < n; ++i) {
        s3[3 * i]     = chan_ref(src[3 * i], lin);
        s3[3 * i + 1] = chan_ref(src[3 * i + 1], lin);
        s3[3 * i + 2] = chan_ref(src[3 * i + 2], lin);
    }

    /* Optical-center normalization mirrored through float(inv_rmax). */
    double cx = c.center_x, cy = c.center_y, rmax = 0.0;
    for (int cu = 0; cu < 2; ++cu) for (int cv = 0; cv < 2; ++cv) {
        double ddx = cu - cx, ddy = cv - cy;
        rmax = std::max(rmax, std::sqrt(ddx * ddx + ddy * ddy));
    }
    double irf = (double)(float)(1.0 / rmax);

    /* Halation: specular excess -> two H+V box iterations (H,V,H,V ping-pong,
     * divisor exactly (2R+1) per pass — mirrors the GPU SMEM kernels). */
    std::vector<double> blur(n, 0.0), tmp(n, 0.0);
    if (halo_active) {
        int R = c.halation_radius_px;
        for (size_t i = 0; i < n; ++i) blur[i] = std::max(0.0, s3[3 * i] - (double)c.halation_threshold);
        bh_ref(blur, tmp, W, H, R);      /* t0 -> t1 */
        bv_ref(tmp, blur, W, H, R);      /* t1 -> t0 */
        bh_ref(blur, tmp, W, H, R);      /* t0 -> t1 */
        bv_ref(tmp, blur, W, H, R);      /* t1 -> t0 */
    }

    const double K = (double)(W < H ? W : H);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            size_t i = (size_t)y * W + x;
            double u = (W > 1) ? (double)x / (double)(W - 1) : 0.5;
            double v = (H > 1) ? (double)y / (double)(H - 1) : 0.5;

            double mr = mask ? (double)(*mask)[i] : 1.0;
            double m = cl01d(mr);                        /* non-finite mask -> 0 */
            if (c.invert_mask) m = 1.0 - m;
            double w = (double)c.opacity * m;

            double br = s3[3 * i], bg = s3[3 * i + 1], bb = s3[3 * i + 2];

            double dx = u - cx, dy = v - cy;
            double ddx = dx * irf, ddy = dy * irf;
            double rr = std::sqrt(ddx * ddx + ddy * ddy);

            double pr = br, pg = bg, pb = bb;
            if (ca_active && rr > 1e-6) {                /* dir undefined at exact center */
                double dirx = ddx / rr, diry = ddy / rr;
                double sr = (double)c.ca_red_cyan * K;
                double sb = (double)c.ca_blue_yellow * K;
                pr = samp_ref(s3, W, H, (double)x + dirx * sr, (double)y + diry * sr, 0);
                pb = samp_ref(s3, W, H, (double)x - dirx * sb, (double)y - diry * sb, 2);
            }

            /* vignette factor */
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

            /* enc_ref(v, lin): re-encodes linear->sRGB exactly when lin == false
               (is_linear == 0), mirroring fd_lo_encode_out on the device side. */
            out[3 * i]     = enc_ref(br + (pr - br) * w, lin);
            out[3 * i + 1] = enc_ref(bg + (pg - bg) * w, lin);
            out[3 * i + 2] = enc_ref(bb + (pb - bb) * w, lin);
        }
    }
}

/* Smooth synthetic image with a soft red spot; optionally inject pathological values. */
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
    if (pathological) {                            /* sprinkle NaN/Inf/±3e38 into src & mask */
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

/* Upload helper: cudaMalloc + cudaMemcpyHostToDevice with explicit sizeof bytes. */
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

int main() {
    static_assert(sizeof(FditLensOpticsConfig) == 64, "sz");
    static_assert(alignof(FditLensOpticsConfig) == 4, "al");

    /* ---- T1: layout & defaults ------------------------------------ */
    FditLensOpticsConfig dflt;
    fdit_lens_optics_default_config(&dflt);
    CHECK(dflt.vignette_amount == 0.35f && dflt.vignette_midpoint == 0.62f &&
          dflt.vignette_roundness == 0.0f && dflt.vignette_feather == 0.45f &&
          dflt.vignette_highlight_protect == 0.7f && dflt.center_x == 0.5f &&
          dflt.center_y == 0.5f && dflt.ca_red_cyan == 0.0f && dflt.ca_blue_yellow == 0.0f &&
          dflt.halation_strength == 0.0f && dflt.halation_threshold == 0.85f &&
          dflt.halation_radius_px == 6 && dflt.opacity == 1.0f && dflt.is_linear == 0 &&
          dflt.invert_mask == 0 && dflt.reserved[0] == 0.0f, "defaults");
    fdit_lens_optics_default_config(NULL);            /* NULL-safe no-op */

    /* ---- device scratch for small tests --------------------------- */
    const int SW = 97, SH = 65; const size_t SN = (size_t)SW * SH;
    std::vector<float> s_src(SN * 3), s_msk(SN);
    synth(SW, SH, s_src, false);
    synth_mask(SW, SH, s_msk, false);
    float* d_src = d_upload(s_src);
    float* d_msk = d_upload(s_msk);
    float* d_dst = NULL; CU(cudaMalloc(&d_dst, SN * 3 * sizeof(float)));
    float* d_dst2 = NULL; CU(cudaMalloc(&d_dst2, SN * 3 * sizeof(float)));

    /* ---- T2: error codes & validation ----------------------------- */
    FditLensOpticsConfig ok_cfg; fdit_lens_optics_default_config(&ok_cfg);
    ok_cfg.ca_red_cyan = 0.004f;                                  /* make it non-neutral */
    CHECK(fdit_lens_optics_apply_f32(NULL, d_dst, NULL, SW, SH, &ok_cfg, NULL) == -1, "null src");
    CHECK(fdit_lens_optics_apply_f32(d_src, NULL, NULL, SW, SH, &ok_cfg, NULL) == -1, "null dst");
    CHECK(fdit_lens_optics_apply_f32(d_src, d_dst, NULL, SW, SH, NULL, NULL) == -1, "null cfg");
    CHECK(fdit_lens_optics_apply_f32(d_src, d_dst, NULL, 0, SH, &ok_cfg, NULL) == -2, "width 0");
    CHECK(fdit_lens_optics_apply_f32(d_src, d_dst, NULL, SW, -3, &ok_cfg, NULL) == -2, "height neg");
    CHECK(fdit_lens_optics_apply_f32(d_src, d_dst, d_dst, SW, SH, &ok_cfg, NULL) == -2, "dst==mask exact");
    {   /* byte-range checks: partial dst/mask overlap rejected; disjoint tail accepted */
        float* d_comb = NULL; CU(cudaMalloc(&d_comb, (SN * 3 + SN) * sizeof(float)));
        float* d_cm_part = d_comb + (SN * 3 - 16);                /* overlaps dst tail by 16 floats */
        CHECK(fdit_lens_optics_apply_f32(d_src, d_comb, d_cm_part, SW, SH, &ok_cfg, NULL) == -2, "dst~mask partial");
        float* d_cm_ok = d_comb + SN * 3;                         /* half-open ranges disjoint */
        CHECK(fdit_lens_optics_apply_f32(d_src, d_comb, d_cm_ok, SW, SH, &ok_cfg, NULL) == 0, "disjoint mask ok");
        cudaFree(d_comb);
    }
    /* each invalid cfg field rejected (-2) */
    {
        FditLensOpticsConfig c;
        #define MUT(field, val) do { fdit_lens_optics_default_config(&c); c.field = (val); \
            CHECK(fdit_lens_optics_apply_f32(d_src, d_dst2, NULL, SW, SH, &c, NULL) == -2, "cfg reject " #field); } while (0)
        MUT(vignette_amount, 1.5f);            MUT(vignette_amount, NAN);
        MUT(vignette_midpoint, 0.96f);         MUT(vignette_midpoint, 0.04f);
        MUT(vignette_roundness, -1.5f);
        MUT(vignette_feather, 0.04f);          MUT(vignette_feather, 1.5f);
        MUT(vignette_highlight_protect, -0.1f);MUT(vignette_highlight_protect, NAN);
        MUT(center_x, -0.1f);                  MUT(center_y, 1.2f);
        MUT(ca_red_cyan, 0.011f);              MUT(ca_blue_yellow, -0.02f);
        MUT(halation_strength, -0.5f);         MUT(halation_strength, 1.5f);
        MUT(halation_threshold, 0.49f);        MUT(halation_threshold, 1.1f);
        MUT(opacity, -1.0f);                   MUT(opacity, 2.0f);
        { fdit_lens_optics_default_config(&c); c.halation_radius_px = 0;
          CHECK(fdit_lens_optics_apply_f32(d_src, d_dst2, NULL, SW, SH, &c, NULL) == -2, "cfg reject radius0"); }
        { fdit_lens_optics_default_config(&c); c.halation_radius_px = 33;
          CHECK(fdit_lens_optics_apply_f32(d_src, d_dst2, NULL, SW, SH, &c, NULL) == -2, "cfg reject radius33"); }
        { fdit_lens_optics_default_config(&c); c.is_linear = 2;
          CHECK(fdit_lens_optics_apply_f32(d_src, d_dst2, NULL, SW, SH, &c, NULL) == -2, "cfg reject is_linear"); }
        { fdit_lens_optics_default_config(&c); c.invert_mask = -1;
          CHECK(fdit_lens_optics_apply_f32(d_src, d_dst2, NULL, SW, SH, &c, NULL) == -2, "cfg reject invert"); }
        #undef MUT
    }
    /* boundary-inclusive valid configs -> rc 0 */
    {
        FditLensOpticsConfig c; fdit_lens_optics_default_config(&c);
        c.vignette_amount = -1.0f; c.vignette_midpoint = 0.95f; c.vignette_roundness = -1.0f;
        c.vignette_feather = 1.0f; c.vignette_highlight_protect = 1.0f; c.center_x = 1.0f; c.center_y = 0.0f;
        c.ca_red_cyan = 0.01f; c.ca_blue_yellow = -0.01f; c.halation_strength = 1.0f;
        c.halation_threshold = 1.0f; c.halation_radius_px = 32; c.opacity = 1.0f; c.is_linear = 1;
        CHECK(fdit_lens_optics_apply_f32(d_src, d_dst2, d_msk, SW, SH, &c, NULL) == 0, "boundary hi cfg");
        fdit_lens_optics_default_config(&c);
        c.vignette_amount = 1.0f; c.vignette_midpoint = 0.05f; c.vignette_roundness = 1.0f;
        c.vignette_feather = 0.05f; c.vignette_highlight_protect = 0.0f; c.center_x = 0.0f; c.center_y = 1.0f;
        c.ca_red_cyan = -0.01f; c.ca_blue_yellow = 0.01f; c.halation_strength = 0.0f;
        c.halation_threshold = 0.5f; c.halation_radius_px = 1; c.opacity = 0.0f;   /* neutral: identity */
        CHECK(fdit_lens_optics_apply_f32(d_src, d_dst2, NULL, SW, SH, &c, NULL) == 0, "boundary lo cfg");
    }

    /* ---- T3: identity fast paths are bit-exact (NaN-bit safe) ----- */
    {
        std::vector<float> pat(SN * 3);
        const float weird[] = { NAN, INFINITY, -INFINITY, 3e38f, -3e38f, 0.5f, -0.0f };
        for (size_t i = 0; i < pat.size(); ++i) pat[i] = weird[(i * 7u) % 7u];
        float* dp = d_upload(pat);
        float* dout = NULL; CU(cudaMalloc(&dout, pat.size() * sizeof(float)));

        /* (a) opacity == 0 with a fully active config -> raw copy preserves every bit */
        FditLensOpticsConfig c; fdit_lens_optics_default_config(&c);
        c.ca_red_cyan = 0.01f; c.halation_strength = 0.6f; c.opacity = 0.0f;
        CHECK(fdit_lens_optics_apply_f32(dp, dout, d_msk, SW, SH, &c, NULL) == 0, "op0 rc");
        std::vector<uint32_t> got(pat.size()), want(pat.size());
        CU(cudaMemcpy(got.data(), dout, got.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < pat.size(); ++i) want[i] = bits(pat[i]);
        CHECK(got == want, "op0 bit-exact incl NaN bits");

        /* (b) all effects neutral (amount=ca=hal=0), opacity=1 -> raw copy too */
        fdit_lens_optics_default_config(&c);
        c.vignette_amount = 0.0f;
        CHECK(fdit_lens_optics_apply_f32(dp, dout, d_msk, SW, SH, &c, NULL) == 0, "neutral rc");
        CU(cudaMemcpy(got.data(), dout, got.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CHECK(got == want, "neutral bit-exact");

        /* (c) neutral + dst==src -> zero-cost no-op returning success */
        CHECK(fdit_lens_optics_apply_f32(dp, dp, d_msk, SW, SH, &c, NULL) == 0, "neutral in-place rc");
        CU(cudaMemcpy(got.data(), dp, got.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CHECK(got == want, "neutral in-place unchanged");

        cudaFree(dp); cudaFree(dout);
    }

    /* ---- T4: vignette-only math: center exactness, mirror symmetry, highlight protection */
    {
        const int MW = 65, MH = 65; const size_t MN = (size_t)MW * MH;   /* u=x/64 exact */
        /* EXACTLY constant image for strict bitwise mirror symmetry checks. */
        std::vector<float> img(MN * 3, 0.37f);

        float* d_in = d_upload(img);
        float* d_out = NULL; CU(cudaMalloc(&d_out, MN * 3 * sizeof(float)));

        FditLensOpticsConfig c; fdit_lens_optics_default_config(&c);   /* ca=hal=0 -> vig-only path */
        c.is_linear = 1;                                    /* linear: sanitized value stays bit-exact */
        CHECK(fdit_lens_optics_apply_f32(d_in, d_out, NULL, MW, MH, &c, NULL) == 0, "sym rc");

        std::vector<uint32_t> ob(MN * 3);
        CU(cudaMemcpy(ob.data(), d_out, ob.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));

        /* strict bitwise mirror symmetry about the optical center (u,v exact binary fractions) */
        bool sym_ok = true;
        for (int y = 0; y < MH && sym_ok; ++y)
            for (int x = 0; x < MW; ++x) {
                size_t a = ((size_t)y * MW + x) * 3, b = ((size_t)y * MW + (MW - 1 - x)) * 3;
                if (ob[a] != ob[b] || ob[a + 1] != ob[b + 1] || ob[a + 2] != ob[b + 2]) { sym_ok = false; break; }
                size_t a2 = ((size_t)y * MW + x) * 3, b2 = ((size_t)(MH - 1 - y) * MW + x) * 3;
                if (ob[a2] != ob[b2] || ob[a2 + 1] != ob[b2 + 1] || ob[a2 + 2] != ob[b2 + 2]) { sym_ok = false; break; }
            }
        CHECK(sym_ok, "radial mirror symmetry bitwise");

        /* exact center pixel: rr==0 -> t==0 -> fac==1 -> output == sanitized input bitwise.
         * Linear input keeps sanitize bit-exact (no powf-vs-pow ULP drift). */
        size_t ci = ((size_t)(MH / 2) * MW + MW / 2) * 3;
        uint32_t exp_c = bits(0.37f);
        CHECK(ob[ci] == exp_c && ob[ci + 1] == exp_c && ob[ci + 2] == exp_c, "center pixel identity");

        /* highlight protection: hp=1 keeps pure-white input bit-exact while gray darkens */
        std::vector<float> hw(MN * 3), hd(MN * 3);
        for (size_t i = 0; i < MN * 3; ++i) { hw[i] = 1.0f; hd[i] = 0.2f; }
        float* d_hw = d_upload(hw); float* d_hd = d_upload(hd);
        float* d_ow = NULL; float* d_od = NULL;
        CU(cudaMalloc(&d_ow, MN * 3 * sizeof(float))); CU(cudaMalloc(&d_od, MN * 3 * sizeof(float)));
        fdit_lens_optics_default_config(&c);
        c.vignette_amount = 0.8f; c.vignette_highlight_protect = 1.0f; c.is_linear = 1;
        CHECK(fdit_lens_optics_apply_f32(d_hw, d_ow, NULL, MW, MH, &c, NULL) == 0, "hp white rc");
        CHECK(fdit_lens_optics_apply_f32(d_hd, d_od, NULL, MW, MH, &c, NULL) == 0, "hp gray rc");
        std::vector<uint32_t> ow(MN * 3), od(MN * 3);
        CU(cudaMemcpy(ow.data(), d_ow, ow.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(od.data(), d_od, od.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        /* corner pixel has max radius: white must be untouched (protection saturates dark to 0) */
        size_t cc = ((size_t)(MH - 1) * MW + (MW - 1)) * 3;
        CHECK(ow[cc] == bits(1.0f) && ow[cc + 1] == bits(1.0f) && ow[cc + 2] == bits(1.0f), "white protected exact");
        float gd_val; { float f; uint32_t b = od[cc]; std::memcpy(&f, &b, 4); gd_val = f; }
        CHECK(gd_val < 0.2f && gd_val > 0.0f, "gray darkened");

        cudaFree(d_in); cudaFree(d_out); cudaFree(d_hw); cudaFree(d_hd); cudaFree(d_ow); cudaFree(d_od);
    }

    /* ---- T5: CA accuracy ------------------------------------------ */
    {
        /* (a) uniform field invariant: bilinear resampling of a constant returns the
         *     constant bitwise regardless of shift magnitude (weights sum exactly). */
        const int UW = 64, UH = 48; const size_t UN = (size_t)UW * UH;
        std::vector<float> uni(UN * 3);
        for (size_t i = 0; i < UN; ++i) { uni[3 * i] = 0.81f; uni[3 * i + 1] = 0.42f; uni[3 * i + 2] = 0.17f; }
        float* d_u = d_upload(uni);
        float* d_uo = NULL; CU(cudaMalloc(&d_uo, UN * 3 * sizeof(float)));
        FditLensOpticsConfig c; fdit_lens_optics_default_config(&c);
        c.vignette_amount = 0.0f; c.ca_red_cyan = 0.01f; c.ca_blue_yellow = -0.01f; c.is_linear = 1;
        CHECK(fdit_lens_optics_apply_f32(d_u, d_uo, NULL, UW, UH, &c, NULL) == 0, "ca uniform rc");
        std::vector<uint32_t> uo(UN * 3);
        CU(cudaMemcpy(uo.data(), d_uo, uo.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        bool uni_ok = true;
        for (size_t i = 0; i < UN && uni_ok; ++i)
            uni_ok = (uo[3 * i] == bits(0.81f) && uo[3 * i + 1] == bits(0.42f) && uo[3 * i + 2] == bits(0.17f));
        CHECK(uni_ok, "CA uniform-field invariant bitwise");

        /* (b) directional check: R ramp increasing with x; left-of-center pixel with
         *     ca_red_cyan>0 samples outward (smaller x) -> red must decrease there. */
        std::vector<float> ramp(UN * 3);
        for (int y = 0; y < UH; ++y) for (int x = 0; x < UW; ++x) {
            size_t i = (size_t)y * UW + x;
            ramp[3 * i] = (float)x / (float)(UW - 1); ramp[3 * i + 1] = 0.5f; ramp[3 * i + 2] = 0.5f;
        }
        float* d_r = d_upload(ramp);
        float* d_ro = NULL; CU(cudaMalloc(&d_ro, UN * 3 * sizeof(float)));
        CHECK(fdit_lens_optics_apply_f32(d_r, d_ro, NULL, UW, UH, &c, NULL) == 0, "ca ramp rc");
        std::vector<float> ro(UN * 3);
        CU(cudaMemcpy(ro.data(), d_ro, ro.size() * sizeof(float), cudaMemcpyDeviceToHost));
        size_t li = ((size_t)(UH / 2) * UW + (UW / 4)) * 3;              /* left of center */
        CHECK(ro[li] < ramp[li], "CA red shifts outward (left side darker on ramp)");

        cudaFree(d_u); cudaFree(d_uo); cudaFree(d_r); cudaFree(d_ro);
    }

    /* ---- T6/T7: full parity vs CPU reference (<5e-5), halation glow sanity, in-place */
    {
        std::vector<double> ref(3 * SN);
        FditLensOpticsConfig c; fdit_lens_optics_default_config(&c);
        c.is_linear = 1;                                   /* skip sRGB decode noise in parity */
        c.ca_red_cyan = 0.006f; c.ca_blue_yellow = -0.004f;
        c.halation_strength = 0.8f; c.halation_threshold = 0.7f; c.halation_radius_px = 5;
        c.vignette_amount = 0.4f;

        /* out-of-place run */
        CHECK(fdit_lens_optics_apply_f32(d_src, d_dst, d_msk, SW, SH, &c, NULL) == 0, "parity rc");
        std::vector<float> got(SN * 3);
        CU(cudaMemcpy(got.data(), d_dst, got.size() * sizeof(float), cudaMemcpyDeviceToHost));

        /* in-place run on a fresh copy of src -> must be bitwise identical (scratch path) */
        float* d_ip = d_upload(s_src);
        CHECK(fdit_lens_optics_apply_f32(d_ip, d_ip, d_msk, SW, SH, &c, NULL) == 0, "inplace rc");
        std::vector<float> ip(SN * 3);
        CU(cudaMemcpy(ip.data(), d_ip, ip.size() * sizeof(float), cudaMemcpyDeviceToHost));
        std::vector<uint32_t> gb(SN * 3), ib(SN * 3);
        for (size_t i = 0; i < SN * 3; ++i) { gb[i] = bits(got[i]); ib[i] = bits(ip[i]); }
        CHECK(gb == ib, "CA+halation dst==src bitwise == out-of-place");

        /* CPU reference parity */
        cpu_apply(s_src, &s_msk, SW, SH, c, ref);
        double max_err = 0.0;
        for (size_t i = 0; i < 3 * SN; ++i) max_err = std::max(max_err, std::fabs((double)got[i] - ref[i]));
        CHECK(!std::isnan(max_err) && max_err < 5e-5, "full parity <5e-5");
        std::printf("parity max err %.3e\n", max_err);

        /* halation glow sanity: compare against the same config with halation off */
        FditLensOpticsConfig c0 = c; c0.halation_strength = 0.0f;
        CHECK(fdit_lens_optics_apply_f32(d_src, d_dst2, d_msk, SW, SH, &c0, NULL) == 0, "nohalo rc");
        std::vector<float> no(SN * 3);
        CU(cudaMemcpy(no.data(), d_dst2, no.size() * sizeof(float), cudaMemcpyDeviceToHost));
        int best = -1; double bd = 0.0;
        for (size_t i = 0; i < SN; ++i) {
            double dr = (double)got[3 * i] - (double)no[3 * i];
            if (dr > bd) { bd = dr; best = (int)i; }
        }
        CHECK(bd > 1e-3 && best >= 0, "halation glow present");
        if (best >= 0 && bd > 5e-3) {                      /* warm ordering at peak-glow pixel */
            size_t i = (size_t)best;
            double dr = got[3 * i] - no[3 * i];
            double dg = got[3 * i + 1] - no[3 * i + 1];
            double db = got[3 * i + 2] - no[3 * i + 2];
            CHECK(dr > dg && dg > db && db > -1e-6, "halation warm red-orange ordering");
        }

        /* vignette-only in-place bitwise parity with out-of-place (zero-alloc path) */
        FditLensOpticsConfig cv; fdit_lens_optics_default_config(&cv);   /* vig-only active */
        CHECK(fdit_lens_optics_apply_f32(d_src, d_dst, NULL, SW, SH, &cv, NULL) == 0, "vig oop rc");
        float* d_vip = d_upload(s_src);
        CHECK(fdit_lens_optics_apply_f32(d_vip, d_vip, NULL, SW, SH, &cv, NULL) == 0, "vig ip rc");
        std::vector<float> vo(SN * 3), vi(SN * 3);
        CU(cudaMemcpy(vo.data(), d_dst, vo.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(vi.data(), d_vip, vi.size() * sizeof(float), cudaMemcpyDeviceToHost));
        std::vector<uint32_t> vb(SN * 3), vib(SN * 3);
        for (size_t i = 0; i < SN * 3; ++i) { vb[i] = bits(vo[i]); vib[i] = bits(vi[i]); }
        CHECK(vb == vib, "vignette-only dst==src bitwise == out-of-place");

        /* vig-only parity vs CPU reference too */
        cpu_apply(s_src, NULL, SW, SH, cv, ref);
        double verr = 0.0;
        for (size_t i = 0; i < 3 * SN; ++i) verr = std::max(verr, std::fabs((double)vo[i] - ref[i]));
        CHECK(!std::isnan(verr) && verr < 5e-5, "vig-only parity <5e-5");

        cudaFree(d_ip); cudaFree(d_vip);
    }

    /* ---- T7b: wide-image halation parity & in-place. W > 128 exercises the
     * multi-thread horizontal box staging that a too-narrow SMEM tile (< blockDim.x)
     * would corrupt with out-of-bounds shared reads; W also spans >1 tile column. ---- */
    {
        const int LW = 321, LH = 97;
        const size_t LN = (size_t)LW * LH;
        std::vector<float> img(LN * 3), msk(LN);
        synth(LW, LH, img, false); synth_mask(LW, LH, msk, false);
        float* d_li = d_upload(img); float* d_lm = d_upload(msk);
        float* d_lo_ = NULL; CU(cudaMalloc(&d_lo_, LN * 3 * sizeof(float)));

        FditLensOpticsConfig c; fdit_lens_optics_default_config(&c);
        c.is_linear = 1;                                 /* linear parity: no powf ULP drift */
        c.halation_strength = 0.7f; c.halation_threshold = 0.65f; c.halation_radius_px = 7;
        c.ca_red_cyan = 0.005f; c.vignette_amount = 0.3f;

        CHECK(fdit_lens_optics_apply_f32(d_li, d_lo_, d_lm, LW, LH, &c, NULL) == 0, "wide halo rc");
        std::vector<float> o(LN * 3);
        CU(cudaMemcpy(o.data(), d_lo_, o.size() * sizeof(float), cudaMemcpyDeviceToHost));
        std::vector<double> ref(3 * LN); cpu_apply(img, &msk, LW, LH, c, ref);
        double werr = 0.0;
        for (size_t i = 0; i < 3 * LN; ++i) werr = std::max(werr, std::fabs((double)o[i] - ref[i]));
        CHECK(!std::isnan(werr) && werr < 5e-5, "wide halation parity <5e-5");
        std::printf("wide halation max err %.3e\n", werr);

        /* in-place bitwise equivalence with the out-of-place run (scratch path) */
        float* d_wip = d_upload(img);
        CHECK(fdit_lens_optics_apply_f32(d_wip, d_wip, d_lm, LW, LH, &c, NULL) == 0, "wide halo ip rc");
        std::vector<float> ip(LN * 3);
        CU(cudaMemcpy(ip.data(), d_wip, ip.size() * sizeof(float), cudaMemcpyDeviceToHost));
        std::vector<uint32_t> wb(LN * 3), ib(LN * 3);
        for (size_t i = 0; i < LN * 3; ++i) { wb[i] = bits(o[i]); ib[i] = bits(ip[i]); }
        CHECK(wb == ib, "wide halation dst==src bitwise == out-of-place");

        cudaFree(d_li); cudaFree(d_lm); cudaFree(d_lo_); cudaFree(d_wip);
    }

    /* ---- T8: pathological src/mask safety + parity ---------------- */
    {
        std::vector<float> psrc(3 * SN), pmsk(SN);
        synth(SW, SH, psrc, true);
        synth_mask(SW, SH, pmsk, true);
        float* d_ps = d_upload(psrc); float* d_pm = d_upload(pmsk);
        float* d_po = NULL; CU(cudaMalloc(&d_po, SN * 3 * sizeof(float)));

        FditLensOpticsConfig c; fdit_lens_optics_default_config(&c);
        c.is_linear = 0;                                   /* exercise decode overflow path */
        c.ca_red_cyan = -0.008f; c.ca_blue_yellow = 0.005f;
        c.halation_strength = 0.7f; c.halation_threshold = 0.6f; c.halation_radius_px = 4;
        c.vignette_amount = -0.5f;                         /* negative amount: brightening */
        c.invert_mask = 1;

        CHECK(fdit_lens_optics_apply_f32(d_ps, d_po, d_pm, SW, SH, &c, NULL) == 0, "patho rc");
        std::vector<float> po(SN * 3);
        CU(cudaMemcpy(po.data(), d_po, po.size() * sizeof(float), cudaMemcpyDeviceToHost));
        bool all_fin = true;
        for (size_t i = 0; i < SN * 3 && all_fin; ++i) all_fin = std::isfinite(po[i]);
        CHECK(all_fin, "pathological outputs finite");

        std::vector<double> ref(3 * SN);
        cpu_apply(psrc, &pmsk, SW, SH, c, ref);
        double max_err = 0.0;
        for (size_t i = 0; i < 3 * SN; ++i) max_err = std::max(max_err, std::fabs((double)po[i] - ref[i]));
        CHECK(!std::isnan(max_err) && max_err < 5e-5, "pathological parity <5e-5");
        std::printf("pathological max err %.3e\n", max_err);

        cudaFree(d_ps); cudaFree(d_pm); cudaFree(d_po);
    }

    /* ---- T9: tiny-dimension smoke --------------------------------- */
    {
        FditLensOpticsConfig c; fdit_lens_optics_default_config(&c);
        c.ca_red_cyan = 0.01f; c.halation_strength = 0.5f; c.halation_radius_px = 3;

        const int dims[][2] = { {1, 37}, {37, 1}, {1, 1} };
        for (int k = 0; k < 3; ++k) {
            int W = dims[k][0], H = dims[k][1]; size_t n = (size_t)W * H;
            std::vector<float> img(n * 3), msk(n);
            fill_random(img, 1u + (uint32_t)k); fill_random(msk, 99u + (uint32_t)k);
            for (size_t i = 0; i < n; ++i) img[3 * i] *= 0.9f;   /* keep some specular headroom */
            float* di = d_upload(img); float* dm = d_upload(msk);
            float* dout = NULL; CU(cudaMalloc(&dout, n * 3 * sizeof(float)));
            CHECK(fdit_lens_optics_apply_f32(di, dout, dm, W, H, &c, NULL) == 0, "tiny rc");
            std::vector<float> o(n * 3);
            CU(cudaMemcpy(o.data(), dout, o.size() * sizeof(float), cudaMemcpyDeviceToHost));
            bool fin = true; for (size_t i = 0; i < n * 3 && fin; ++i) fin = std::isfinite(o[i]);
            CHECK(fin, "tiny finite");
            /* in-place too */
            CHECK(fdit_lens_optics_apply_f32(di, di, dm, W, H, &c, NULL) == 0, "tiny inplace rc");
            cudaFree(di); cudaFree(dm); cudaFree(dout);
        }
    }

    /* ---- T10: 26MP benchmark + VRAM leak delta==0 ------------------ */
    {
        const int BW = 6144, BH = 4320;                          /* 26.54 MP */
        const size_t BN = (size_t)BW * BH;
        std::vector<float> hsrc(BN * 3);
        fill_random(hsrc, 20222u);
        /* add gentle structure so kernels see realistic data */
        for (int y = 0; y < BH; ++y) {
            float rowv = (float)y / (float)BH;
            for (int x = 0; x < BW; ++x) {
                size_t i = (size_t)y * BW + x;
                hsrc[3 * i] = cl01d((double)hsrc[3 * i] * 0.7 + 0.3 * ((double)x / BW));
                hsrc[3 * i + 1] = cl01d((double)hsrc[3 * i + 1] * 0.7 + 0.3 * rowv);
                hsrc[3 * i + 2] = cl01d((double)hsrc[3 * i + 2] * 0.8 + 0.1);
            }
        }
        float* d_bs = NULL; float* d_bo = NULL;
        CU(cudaMalloc(&d_bs, BN * 3 * sizeof(float)));           /* rule: cudaMalloc + explicit sizeof copy */
        CU(cudaMalloc(&d_bo, BN * 3 * sizeof(float)));
        CU(cudaMemcpy(d_bs, hsrc.data(), BN * 3 * sizeof(float), cudaMemcpyHostToDevice));

        size_t fb_free = 0, tot = 0;
        CU(cudaMemGetInfo(&fb_free, &tot));

        cudaEvent_t t0, t1; CU(cudaEventCreate(&t0)); CU(cudaEventCreate(&t1));

        FditLensOpticsConfig cb; fdit_lens_optics_default_config(&cb);
        cb.is_linear = 1;                                        /* linear workflow: no sRGB decode storm */
        cb.ca_red_cyan = 0.004f; cb.ca_blue_yellow = -0.003f;    /* vignette + CA config */

        FditLensOpticsConfig ch = cb; ch.halation_strength = 0.6f; ch.halation_radius_px = 8;

        auto cycle = [&](const FditLensOpticsConfig& cfg, bool timed) -> double {
            if (timed) CU(cudaEventRecord(t0));
            CHECK(fdit_lens_optics_apply_f32(d_bs, d_bo, NULL, BW, BH, &cfg, NULL) == 0, "26MP rc");
            if (timed) {
                CU(cudaEventRecord(t1));
                CU(cudaEventSynchronize(t1));
                float fms = 0.f; CU(cudaEventElapsedTime(&fms, t0, t1));
                double ms = (double)fms;
                if (std::isnan(ms)) { CHECK(false, "26MP nan latency"); ms = 1e9; }
                return ms;
            }
            return 0.0;
        };

        cycle(cb, false);                                        /* warm up once first (rule 4);
                                                                     also warms the alloc-once scratch cache */
        CU(cudaDeviceSynchronize());
        CU(cudaMemGetInfo(&fb_free, &tot));                      /* baseline AFTER warmup so the cached
                                                                     scratch is already resident (delta==0) */

        double worst_ca = 0.0;
        for (int cyc = 0; cyc < 3; ++cyc) {                      /* 3 repeated cycles */
            double ms = cycle(cb, true);
            if (ms > worst_ca) worst_ca = ms;
            CU(cudaDeviceSynchronize());
            size_t fa_free = 0; CU(cudaMemGetInfo(&fa_free, &tot));
            long long delta = (long long)fa_free - (long long)fb_free;
            CHECK(delta == 0, "26MP CA vram delta==0");           /* no scratch leak per cycle */
        }
        std::printf("26MP vignette+CA worst %.2f ms (contract target <3.0)\n", worst_ca);
        CHECK(worst_ca < 3.0, "26MP vig+CA <3ms contract");

        cycle(ch, false);                                        /* warm halation path once (grows cache) */
        CU(cudaDeviceSynchronize());
        CU(cudaMemGetInfo(&fb_free, &tot));                      /* re-baseline after cache grow */
        double worst_halo = 0.0;
        for (int cyc = 0; cyc < 3; ++cyc) {
            double ms = cycle(ch, true);
            if (ms > worst_halo) worst_halo = ms;
            CU(cudaDeviceSynchronize());
            size_t fa_free = 0; CU(cudaMemGetInfo(&fa_free, &tot));
            long long delta = (long long)fa_free - (long long)fb_free;
            CHECK(delta == 0, "26MP halation vram delta==0");
        }
        std::printf("26MP halation worst %.2f ms (contract target <10.0)\n", worst_halo);
        CHECK(worst_halo < 10.0, "26MP halation <10ms contract");

        cudaEventDestroy(t0); cudaEventDestroy(t1);
        cudaFree(d_bs); cudaFree(d_bo);
    }

    cudaFree(d_src); cudaFree(d_msk); cudaFree(d_dst); cudaFree(d_dst2);

    std::printf(g_fail == 0 ? "PASS fdit_lens_optics\n" : "FAIL fdit_lens_optics\n");
    return g_fail == 0 ? 0 : 1;
}
