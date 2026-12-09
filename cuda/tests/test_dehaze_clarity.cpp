/* FD-W22c standalone test: fdit_dehaze_clarity defaults, error codes, dst==mask /
 * partial-overlap rejection, in-place/out-of-place bit parity, 0-ULP neutral paths,
 * synthetic veiled-curtain dehaze contrast gain without edge halo/ringing, local-
 * contrast sign symmetry, 3e38f & NaN/Inf safety (both color domains), exact CPU-ref
 * parity (<5e-5), and the 26MP CUDA event benchmark (<14 ms; warm-up first, then
 * cudaMemGetInfo delta==0 across 3 repeated cycles). All apply_f32 calls pass CUDA
 * DEVICE buffers; device output buffers are poisoned (memset 0x7f) before runs. */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>

#include "fdit_dehaze_clarity.h"

static int g_fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::printf("FAIL %s @%d\n", msg, __LINE__); ++g_fail; } } while (0)
#define CU(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    std::printf("CUDA %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e)); ++g_fail; } } while (0)

static uint32_t bits(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }

/* ---------------- device buffer helper ---------------------------------- */

struct DevF {
    float* p = nullptr; size_t n = 0;
    explicit DevF(size_t nn = 0) { if (nn != 0) alloc(nn); }
    DevF(const DevF&) = delete; DevF& operator=(const DevF&) = delete;
    void alloc(size_t nn) { CU(cudaMalloc((void**)&p, nn * sizeof(float))); n = nn; }
    void up(const std::vector<float>& h) { CU(cudaMemcpy(p, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice)); }
    void down(std::vector<float>& h) const { h.assign(n, 0.f); CU(cudaMemcpy(h.data(), p, n * sizeof(float), cudaMemcpyDeviceToHost)); }
    void poison() { CU(cudaMemset(p, 0x7f, n * sizeof(float))); }   /* poison before run */
    ~DevF() { if (p) cudaFree(p); }
};

/* ---------------- CPU reference (mirrors the device pipeline) ------------- */

static float  cl01f(float v) { return !std::isfinite(v) ? 0.0f : (v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v)); }
static int cli(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

static float dec_srgb_f(float c) {
    return c <= 0.04045f ? c * (1.0f / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
}
static float enc_srgb_f(float c) {   /* mirrors fd_dc_srgb_encode exactly */
    return c <= 0.0031308f ? c * 12.92f : 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f;
}

/* Sanitize one channel exactly like the device chan(): non-finite -> 0, CLAMP [0,1]
 * BEFORE any powf (3e38f saturates to exactly 1.0), optional sRGB decode, clamp. */
static float chan_f(float c, bool linear) {
    float v = std::isfinite(c) ? (c < 0.0f ? 0.0f : (c > 1.0f ? 1.0f : c)) : 0.0f;
    if (!linear) v = dec_srgb_f(v);
    return cl01f(v);
}

/* Quantized dark-channel bin — identical expression to the device fd_dc_qbin. */
static int qbin_f(float dc) {
    int qv = (int)(dc * 1024.f);                 /* FD_DC_QSCALE == 1024.f */
    if (qv < 0) qv = 0;
    if (qv > 1023) qv = 1023;                    /* FD_DC_HBINS == 1024 */
    return qv;
}

/* Fixed-point veil term — identical to device fd_dc_fx(). */
static unsigned long long fx_f(float c) {
    double d = (double)c;                        /* exact float->double widen */
    double fx = d * 4294967296.0 + 0.5;          /* FD_DC_FXSCALE == 2^32 */
    if (!(fx >= 0.0)) fx = 0.0;
    if (fx > 4294967296.0) fx = 4294967296.0;
    return (unsigned long long)fx;
}

static void bh(const std::vector<double>& s, std::vector<double>& d, int W, int H, int R) {
    d.assign(s.size(), 0);
    for (int y = 0; y < H; ++y)
        for (int j = 0; j < W; ++j) {
            double acc = 0;
            for (int k = -R; k <= R; ++k) acc += s[(size_t)y * W + cli(j + k, 0, W - 1)];
            d[(size_t)y * W + j] = acc / (double)(2 * R + 1);   /* exact divisor semantics */
        }
}

static void bv(const std::vector<double>& s, std::vector<double>& d, int W, int H, int R) {
    d.assign(s.size(), 0);
    for (int x = 0; x < W; ++x)
        for (int i = 0; i < H; ++i) {
            double acc = 0;
            for (int k = -R; k <= R; ++k) acc += s[(size_t)cli(i + k, 0, H - 1) * W + x];
            d[(size_t)i * W + x] = acc / (double)(2 * R + 1);
        }
}

/* Full CPU reference of fdit_dehaze_clarity_apply_f32 (mask == NULL -> full strength). */
static void cpu_ref(const std::vector<float>& src, const std::vector<float>* mask, int W, int H,
                    const FditDehazeClarityConfig& c, std::vector<double>& out) {
    const size_t n = (size_t)W * H;
    bool lin = c.is_linear != 0;

    std::vector<float> rf(n), gf(n), bf(n), dcf(n), If(n);
    for (size_t i = 0; i < n; ++i) {
        float r = chan_f(src[3 * i], lin), g = chan_f(src[3 * i + 1], lin), b = chan_f(src[3 * i + 2], lin);
        rf[i] = r; gf[i] = g; bf[i] = b;
        dcf[i] = r < g ? (r < b ? r : b) : (g < b ? g : b);     /* minRGB dark channel */
        If[i] = 0.2126f * r + 0.7152f * g + 0.0722f * b;         /* Rec.709 luma */
    }

    /* Effective blend-mask plane m. */
    std::vector<float> mf(n);
    bool inv = c.invert_mask != 0;
    for (size_t i = 0; i < n; ++i) {
        float ms;
        if (mask != NULL) {
            float mv = (*mask)[i];
            ms = std::isfinite(mv) ? cl01f(mv) : 0.0f;           /* non-finite mask -> 0.0f */
        } else {
            ms = 1.0f;                                           /* NULL mask == full strength */
        }
        mf[i] = inv ? (1.0f - ms) : ms;
    }

    /* Atmospheric veil A. */
    float Af;
    if (c.airlight_override <= 0.0f) {
        std::vector<int> hist(1024, 0);
        for (size_t i = 0; i < n; ++i) hist[qbin_f(dcf[i])]++;
        size_t K = n / 1000u; if (K < 1u) K = 1u;                 /* top-0.1% budget */
        size_t cum = 0; int tq = -1;
        for (int b = 1023; b >= 0; --b) { cum += (size_t)hist[b]; if (cum >= K) { tq = b; break; } }
        if (tq < 0) tq = 0;
        unsigned long long s0 = 0, s1 = 0, s2 = 0;                /* exact u64 sums */
        for (size_t i = 0; i < n; ++i) {
            if (qbin_f(dcf[i]) >= tq) { s0 += fx_f(rf[i]); s1 += fx_f(gf[i]); s2 += fx_f(bf[i]); }
        }
        double cnt = (double)cum, ic = 1.0 / (cnt * 4294967296.0);
        double Av = ((double)s0 * ic + (double)s1 * ic + (double)s2 * ic) / 3.0;   /* mean of channel means */
        if (!(Av > 0.25)) Av = 0.25;
        if (Av > 1.0) Av = 1.0;
        Af = (float)Av;
    } else {
        double Ao = (double)c.airlight_override;
        if (Ao < 0.5) Ao = 0.5;                                   /* clamp [0.5..1.0] */
        if (Ao > 1.0) Ao = 1.0;
        Af = (float)Ao;
    }

    /* Raw transmission t0 — exact float mirror of the device kernel expression. */
    const float om = c.dehaze_strength;
    std::vector<double> T0(n);
    for (size_t i = 0; i < n; ++i) T0[i] = (double)(1.0f - om * dcf[i] / Af);

    /* Guided filter: guide I over T0, and luminance base layer over I itself. Box means in
     * double (GPU accumulates float taps; residual <= R*2^-24 << tol). Coefficients and the
     * reconstruct stage are exact float mirrors of the device kernels. */
    const int R = c.radius_px;
    const float epsf = c.guided_eps;
    std::vector<double> I(n), II(n), IT(n);
    for (size_t i = 0; i < n; ++i) { I[i] = (double)If[i]; II[i] = I[i] * I[i]; IT[i] = I[i] * T0[i]; }
    std::vector<double> hI, hT, hII, hIT, mI, mT, mII, mIT, ta, tb, la, lb, ha, hb, ma, mb, sa, sb, Sa, Sb;
    bh(I, hI, W, H, R); bh(T0, hT, W, H, R); bh(II, hII, W, H, R); bh(IT, hIT, W, H, R);
    bv(hI, mI, W, H, R); bv(hT, mT, W, H, R); bv(hII, mII, W, H, R); bv(hIT, mIT, W, H, R);
    ta.assign(n, 0); tb.assign(n, 0); la.assign(n, 0); lb.assign(n, 0);
    for (size_t i = 0; i < n; ++i) {                               /* float mirror of ab kernels */
        float mIf = (float)mI[i], mTf = (float)mT[i];
        float mIIf = (float)mII[i], mITf = (float)mIT[i];
        float var_I = fmaxf(0.0f, mIIf - mIf * mIf);
        float cov_Ip = mITf - mIf * mTf;
        ta[i] = cov_Ip / (var_I + epsf);                           /* GPU stores floats in planes */
        tb[i] = mTf - ta[i] * mIf;
        la[i] = var_I / (var_I + epsf);                            /* cov(I,I) == var(I) */
        lb[i] = mIf - la[i] * mIf;
    }
    bh(ta, ha, W, H, R); bv(ha, ma, W, H, R);                      /* ma/mb planes */
    bh(tb, hb, W, H, R); bv(hb, mb, W, H, R);
    bh(la, sa, W, H, R); bv(sa, Sa, W, H, R);                      /* Sa/Sb planes */
    bh(lb, sb, W, H, R); bv(sb, Sb, W, H, R);

    /* Reconstruct + masked blend — exact float mirror of fd_dc_reconstruct_kernel. */
    out.assign(n * 3u, 0.0);
    const float A = Af;
    for (size_t i = 0; i < n; ++i) {
        float Iv = If[i];
        float t_ref = (float)ma[i] * Iv + (float)mb[i];
        float t_eff = fmaxf(t_ref, c.min_transmission);
        float k = (1.0f / t_eff) - 1.0f;

        float Sv = (float)Sa[i] * Iv + (float)Sb[i];
        float Ib = cl01f(Iv + c.local_contrast * (Iv - Sv));
        float s = Ib / fmaxf(Iv, 1e-4f);
        s = s < 0.0f ? 0.0f : (s > 4.0f ? 4.0f : s);

        float hl_w = cl01f((Iv - 0.75f) * 4.0f);
        float sh_w = cl01f((0.25f - Iv) * 4.0f);
        float wp = (1.0f - c.highlight_protect * hl_w) * (1.0f - c.shadow_protect * sh_w);

        float cr = cl01f(rf[i] * s), cg = cl01f(gf[i] * s), cb = cl01f(bf[i] * s);
        float Jr = cl01f(cr + (cr - A) * k * wp);
        float Jg = cl01f(cg + (cg - A) * k * wp);
        float Jb = cl01f(cb + (cb - A) * k * wp);

        float a = c.opacity * mf[i];                               /* convex blend in [0,1] */
        float o0 = cl01f(Jr * a + rf[i] * (1.0f - a));
        float o1 = cl01f(Jg * a + gf[i] * (1.0f - a));
        float o2 = cl01f(Jb * a + bf[i] * (1.0f - a));
        if (!lin) { o0 = enc_srgb_f(o0); o1 = enc_srgb_f(o1); o2 = enc_srgb_f(o2); }   /* sRGB re-encode */
        out[3 * i + 0] = (double)cl01f(o0);
        out[3 * i + 1] = (double)cl01f(o1);
        out[3 * i + 2] = (double)cl01f(o2);
    }
}

/* ---------------- synthetic scenes ---------------------------------------- */

/* First scene row below the synth_curtain sky band (sky occupies y < H/20+1). */
static int H_band_y0(int H) { return H / 20 + 1; }

/* Veiled two-tone curtain: dark flat left / bright flat right separated by a sharp
 * vertical edge at x=W/2; top sky band carries the true airlight so the deterministic
 * top-0.1% dark-channel estimate recovers A exactly. Global veil alpha blends toward A. */
static void synth_curtain(int W, int H, float A_true, float alpha_in, std::vector<float>& img) {
    img.resize((size_t)W * H * 3u);
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
        size_t i = (size_t)y * W + x;
        bool sky = y < (H / 20 + 1);                               /* top ~5% sky band */
        double base = sky ? (double)A_true : ((x < W / 2) ? 0.2 : 0.8);
        float alpha = sky ? 0.0f : alpha_in;                        /* sky already at airlight */
        for (int ch = 0; ch < 3; ++ch) {
            double v = base * (1.0 - alpha) + (double)A_true * alpha;
            img[3 * i + ch] = (float)(v < 0 ? 0 : (v > 1 ? 1 : v));
        }
    }
}

/* Smooth sinusoidal luminance texture used for the local-contrast sign test. */
static void synth_texture(int W, int H, std::vector<float>& img) {
    img.resize((size_t)W * H * 3u);
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
        size_t i = (size_t)y * W + x;
        double u = x / (double)(W > 1 ? W - 1 : 1);
        double v = y / (double)(H > 1 ? H - 1 : 1);
        double lum = 0.5 + 0.3 * std::sin(6.2831853 * 5.0 * u) * std::cos(6.2831853 * 3.0 * v);
        lum = lum < 0 ? 0 : (lum > 1 ? 1 : lum);
        img[3 * i + 0] = (float)(lum * 1.0);
        img[3 * i + 1] = (float)(lum * 0.9 + 0.05);
        img[3 * i + 2] = (float)(lum * 0.8 + 0.1);
    }
}

static double luma_of(const std::vector<float>& img, size_t i) {
    return 0.2126 * img[3 * i] + 0.7152 * img[3 * i + 1] + 0.0722 * img[3 * i + 2];
}

static double region_mean_luma(const std::vector<float>& img, int W, int x0, int x1, int y0, int y1) {
    double acc = 0; size_t cnt = 0;
    for (int y = y0; y < y1; ++y) for (int x = x0; x < x1; ++x) { acc += luma_of(img, (size_t)y * W + x); ++cnt; }
    return cnt ? acc / (double)cnt : 0.0;
}

static double region_std_luma(const std::vector<float>& img, int W, int x0, int x1, int y0, int y1) {
    double mu = region_mean_luma(img, W, x0, x1, y0, y1), acc = 0; size_t cnt = 0;
    for (int y = y0; y < y1; ++y) for (int x = x0; x < x1; ++x) {
        double d = luma_of(img, (size_t)y * W + x) - mu; acc += d * d; ++cnt;
    }
    return cnt ? std::sqrt(acc / (double)cnt) : 0.0;
}

/* ---------------- main ----------------------------------------------------- */

int main() {
    static_assert(sizeof(FditDehazeClarityConfig) == 48, "sz");
    static_assert(alignof(FditDehazeClarityConfig) == 4, "al");
    CHECK(sizeof(FditDehazeClarityConfig) == 48 && alignof(FditDehazeClarityConfig) == 4, "layout");

    /* ---- defaults ---- */
    FditDehazeClarityConfig dflt;
    fdit_dehaze_clarity_default_config(&dflt);
    CHECK(dflt.dehaze_strength == 0.75f && dflt.local_contrast == 0.35f && dflt.radius_px == 16 &&
          dflt.guided_eps == 1e-3f && dflt.airlight_override == 0.0f && dflt.min_transmission == 0.3f &&
          dflt.highlight_protect == 0.5f && dflt.shadow_protect == 0.5f && dflt.opacity == 1.0f &&
          dflt.is_linear == 0 && dflt.invert_mask == 0 && dflt.reserved[0] == 0, "defaults");
    fdit_dehaze_clarity_default_config(NULL);                   /* NULL-safe no-op */

    const FditDehazeClarityConfig base = dflt;

    const int TW = 97, TH = 65;                                  /* odd dims stress boundaries */
    const size_t TN = (size_t)TW * TH;

    /* Device buffers used across all scenes (apply_f32 takes DEVICE pointers). */
    DevF dsrc, ddst, dmask;
    dsrc.alloc(TN * 3); ddst.alloc(TN * 3); dmask.alloc(TN);

    /* ---- NULL / invalid args ---- */
    CHECK(fdit_dehaze_clarity_apply_f32(NULL, ddst.p, NULL, TW, TH, &base, NULL) == -1, "e null src");
    CHECK(fdit_dehaze_clarity_apply_f32(dsrc.p, NULL, NULL, TW, TH, &base, NULL) == -1, "e null dst");
    CHECK(fdit_dehaze_clarity_apply_f32(dsrc.p, ddst.p, NULL, TW, TH, NULL, NULL) == -1, "e null cfg");
    CHECK(fdit_dehaze_clarity_apply_f32(dsrc.p, ddst.p, NULL, 0, TH, &base, NULL) == -2, "e zero w");
    CHECK(fdit_dehaze_clarity_apply_f32(dsrc.p, ddst.p, NULL, TW, -7, &base, NULL) == -2, "e neg h");
    CHECK(fdit_dehaze_clarity_apply_f32(dsrc.p, ddst.p, NULL, INT32_MAX, INT32_MAX, &base, NULL) == -2, "e dim overflow");

    /* ---- invalid cfg fields ---- */
    struct Mut { const char* name; void (*fn)(FditDehazeClarityConfig*); };
    auto m_ds_hi = [](FditDehazeClarityConfig* c) { c->dehaze_strength = 1.5f; };
    auto m_ds_lo = [](FditDehazeClarityConfig* c) { c->dehaze_strength = -2.f; };
    auto m_lc_ni = [](FditDehazeClarityConfig* c) { c->local_contrast = NAN; };
    auto m_rad_lo = [](FditDehazeClarityConfig* c) { c->radius_px = 3; };
    auto m_rad_hi = [](FditDehazeClarityConfig* c) { c->radius_px = 49; };
    auto m_eps_lo = [](FditDehazeClarityConfig* c) { c->guided_eps = 0.f; };
    auto m_eps_hi = [](FditDehazeClarityConfig* c) { c->guided_eps = 0.5f; };
    auto m_ov_hi  = [](FditDehazeClarityConfig* c) { c->airlight_override = 1.5f; };
    auto m_ov_lo  = [](FditDehazeClarityConfig* c) { c->airlight_override = -0.1f; };
    auto m_mt_lo  = [](FditDehazeClarityConfig* c) { c->min_transmission = 0.05f; };
    auto m_hp_inf = [](FditDehazeClarityConfig* c) { c->highlight_protect = INFINITY; };
    auto m_sp_nan = [](FditDehazeClarityConfig* c) { c->shadow_protect = NAN; };
    auto m_op_lo  = [](FditDehazeClarityConfig* c) { c->opacity = -0.5f; };
    auto m_lin2   = [](FditDehazeClarityConfig* c) { c->is_linear = 2; };
    auto m_inv3   = [](FditDehazeClarityConfig* c) { c->invert_mask = 3; };
    auto m_resv   = [](FditDehazeClarityConfig* c) { c->reserved[0] = 7; };
    Mut muts[] = {{"ds hi", m_ds_hi}, {"ds lo", m_ds_lo}, {"lc nan", m_lc_ni}, {"rad lo", m_rad_lo},
                  {"rad hi", m_rad_hi}, {"eps lo", m_eps_lo}, {"eps hi", m_eps_hi}, {"ov hi", m_ov_hi},
                  {"ov lo", m_ov_lo}, {"mt lo", m_mt_lo}, {"hp inf", m_hp_inf}, {"sp nan", m_sp_nan},
                  {"op lo", m_op_lo}, {"lin2", m_lin2}, {"inv3", m_inv3}, {"resv", m_resv}};
    for (const Mut& mm : muts) {
        FditDehazeClarityConfig cc = base; mm.fn(&cc);
        CHECK(fdit_dehaze_clarity_apply_f32(dsrc.p, ddst.p, dmask.p, TW, TH, &cc, NULL) == -2, mm.name);
    }

    /* ---- misalignment ---- */
    float* mis_s = (float*)((char*)dsrc.p + 1);
    float* mis_d = (float*)((char*)ddst.p + 1);
    float* mis_m = (float*)((char*)dmask.p + 1);
    CHECK(fdit_dehaze_clarity_apply_f32(mis_s, ddst.p, NULL, TW, TH, &base, NULL) == -2, "misalign src");
    CHECK(fdit_dehaze_clarity_apply_f32(dsrc.p, mis_d, NULL, TW, TH, &base, NULL) == -2, "misalign dst");
    CHECK(fdit_dehaze_clarity_apply_f32(dsrc.p, ddst.p, mis_m, TW, TH, &base, NULL) == -2, "misalign mask");

    /* ---- overlap policy: dst==mask rejected ONLY when mask supplied (skip when NULL);
     *      partial dst/src overlap rejected; exact dst==src in-place allowed ---- */
    std::vector<float> dummy(TN * 3, 0.5f);
    DevF dtmp; dtmp.alloc(TN * 3); dtmp.up(dummy);              /* separate non-overlapping src */
    CHECK(fdit_dehaze_clarity_apply_f32(dtmp.p, dmask.p, dmask.p, TW, TH, &base, NULL) == -2, "dst==mask");
    float* dst_in_mask = (float*)((char*)dmask.p + 8u * sizeof(float));   /* interior overlap */
    CHECK(fdit_dehaze_clarity_apply_f32(dtmp.p, dst_in_mask, dmask.p, TW, TH, &base, NULL) == -2, "dst overlaps mask");
    float* dst_part_src = (float*)((char*)dsrc.p + 4u * sizeof(float));   /* partial dst/src overlap */
    CHECK(fdit_dehaze_clarity_apply_f32(dsrc.p, dst_part_src, NULL, TW, TH, &base, NULL) == -2, "partial dst/src overlap");
    /* mask==NULL: the mask-overlap check is skipped entirely (no spurious rejection). */
    CHECK(fdit_dehaze_clarity_apply_f32(dtmp.p, ddst.p, NULL, TW, TH, &base, NULL) == 0, "null-mask skip noop");

    /* ---- 0-ULP neutral paths: opacity==0 and dehaze==0&&lc==0 are bit-exact D2D copies ---- */
    {   /* hostile source contents uploaded to device */
        std::vector<float> hsrc(TN * 3);
        synth_texture(TW, TH, hsrc);
        for (size_t i = 0; i < TN * 3u; ++i) {                   /* sprinkle hostile values */
            if (i % 17 == 0) hsrc[i] = 3e38f;                    /* finite-but-huge */
            if (i % 23 == 0) hsrc[i] = NAN;                      /* non-finite */
            if (i % 31 == 0) hsrc[i] = INFINITY;
            if (i % 41 == 0) hsrc[i] = -INFINITY;
        }
        dsrc.up(hsrc);

        FditDehazeClarityConfig cz = base; cz.opacity = 0.0f;
        ddst.poison();                                           /* poison before run */
        CHECK(fdit_dehaze_clarity_apply_f32(dsrc.p, ddst.p, NULL, TW, TH, &cz, NULL) == 0, "op0 rc");
        std::vector<float> hback; ddst.down(hback);
        bool same = true; size_t nan_seen = 0;
        for (size_t i = 0; i < TN * 3u; ++i) {                   /* NaN-bit compare via uint32 */
            if (bits(hback[i]) != bits(hsrc[i])) same = false;
            if (std::isnan(hsrc[i])) ++nan_seen;
        }
        CHECK(same && (bits(hback[7]) == bits(hsrc[7])), "op0 out-of-place 0-ULP copy");
        CHECK(nan_seen > 0 && same, "op0 NaN payload bits preserved through D2D copy");

        /* in-place neutral: guarded by if(dst!=src) -> pure no-op (dsrc still holds hsrc) */
        CHECK(fdit_dehaze_clarity_apply_f32(dsrc.p, dsrc.p, NULL, TW, TH, &cz, NULL) == 0, "op0 in-place rc");
        std::vector<float> hafter; dsrc.down(hafter);
        same = true;
        for (size_t i = 0; i < TN * 3u; ++i) if (bits(hafter[i]) != bits(hsrc[i])) same = false;
        CHECK(same, "op0 in-place no-op 0-ULP");

        /* neutral algorithm config (dehaze==0 && lc==0, opacity==1) -> copy too */
        FditDehazeClarityConfig cn = base; cn.dehaze_strength = 0.0f; cn.local_contrast = 0.0f;
        ddst.poison();                                           /* poison before run */
        CHECK(fdit_dehaze_clarity_apply_f32(dsrc.p, ddst.p, NULL, TW, TH, &cn, NULL) == 0, "neutral rc");
        std::vector<float> hneu; ddst.down(hneu);
        same = true;
        for (size_t i = 0; i < TN * 3u; ++i) if (bits(hneu[i]) != bits(hsrc[i])) same = false;
        CHECK(same, "neutral 0-ULP copy");
    }

    /* ---- full pipeline parity vs CPU reference (auto veil + override + invert + linear) ---- */
    auto par = [&](const std::vector<float>& srcv, const std::vector<float>* mkv, const FditDehazeClarityConfig& cc, const char* tag) {
        std::vector<double> rf;
        cpu_ref(srcv, mkv, TW, TH, cc, rf);
        dsrc.up(srcv);
        if (mkv != NULL) dmask.up(*mkv); else CU(cudaMemset(dmask.p, 0x7f, TN * sizeof(float))); /* unused when NULL */
        ddst.poison();                                           /* poison before run */
        int rc = fdit_dehaze_clarity_apply_f32(dsrc.p, ddst.p, mkv ? dmask.p : NULL, TW, TH, &cc, NULL);
        CHECK(rc == 0, tag);
        std::vector<float> hov; ddst.down(hov);
        double mae = 0.0; bool fin = true;
        for (size_t i = 0; i < TN * 3u; ++i) {
            if (!std::isfinite(hov[i])) fin = false;             /* std::isnan/uint32 discipline */
            double d = std::fabs((double)hov[i] - rf[i]);
            if (!(d <= mae)) mae = d;                            /* NaN-safe max */
            if (std::isnan(mae)) mae = 1e9;                      /* never trust NaN accumulations */
        }
        CHECK(fin && mae < 5e-5, tag);                           /* exact parity < 5e-5 */
    };

    std::vector<float> hcur(TN * 3), hmsk(TN);
    synth_curtain(TW, TH, 0.9f, 0.45f, hcur);                    /* veiled curtain scene */
    for (size_t i = 0; i < TN; ++i) {                            /* mixed mask w/ hostile entries */
        float mv = (float)((i % 5) / 4.0);
        if (i % 11 == 3) mv = NAN;                               /* non-finite mask -> weight 0 */
        if (i % 13 == 5) mv = INFINITY;
        hmsk[i] = mv;
    }
    par(hcur, &hmsk, base, "parity default(auto veil)");
    FditDehazeClarityConfig c_ovr = base; c_ovr.airlight_override = 0.8f; par(hcur, &hmsk, c_ovr, "parity override .8");
    FditDehazeClarityConfig c_inv = base; c_inv.invert_mask = 1;          par(hcur, &hmsk, c_inv, "parity invert mask");
    FditDehazeClarityConfig c_lin = base; c_lin.is_linear = 1;            par(hcur, &hmsk, c_lin, "parity linear in/out");
    FditDehazeClarityConfig c_r48 = base; c_r48.radius_px = 48;           par(hcur, &hmsk, c_r48, "parity R=48");
    FditDehazeClarityConfig c_neg = base; c_neg.dehaze_strength = -0.6f; c_neg.local_contrast = -1.0f;
    par(hcur, &hmsk, c_neg, "parity negative gains");

    /* P0#4: 3e38f / NaN / Inf source values with is_linear==0 as well — clamp-before-powf
     * must saturate huge finite values to exactly 1.0 (never Inf inside powf). */
    {
        std::vector<float> hs(TN * 3);
        synth_texture(TW, TH, hs);
        for (size_t i = 0; i < TN * 3u; ++i) {
            if (i % 13 == 0) hs[i] = 3e38f;                      /* sRGB domain huge finite */
            if (i % 29 == 7) hs[i] = -3e38f;                     /* -> clamped to exact 0.0 */
            if (i % 37 == 5) hs[i] = NAN;
            if (i % 43 == 11) hs[i] = INFINITY;
        }
        FditDehazeClarityConfig cs = base; cs.is_linear = 0;     /* decode + re-encode path */
        par(hs, NULL, cs, "parity sRGB-domain 3e38f/NaN/Inf");

        /* Exact probe: huge-finite + white mix must stay finite through decode/encode. */
        std::vector<float> hw(TN * 3, 0.0f);
        for (size_t i = 0; i < TN * 3u; ++i) hw[i] = (i % 2 == 0) ? 3e38f : 1.0f;   /* mix of huge+white */
        FditDehazeClarityConfig ca = base; ca.is_linear = 0; ca.airlight_override = 1.0f;
        dsrc.up(hw); ddst.poison();
        CHECK(fdit_dehaze_clarity_apply_f32(dsrc.p, ddst.p, NULL, TW, TH, &ca, NULL) == 0, "white probe rc");
        std::vector<float> hwo; ddst.down(hwo);
        bool finw = true; for (size_t i = 0; i < TN * 3u; ++i) if (!std::isfinite(hwo[i])) finw = false;
        CHECK(finw && !std::isnan(hwo[0]), "white probe all finite (clamp-before-powf)");
    }

    /* ---- dst==src in-place vs out-of-place bit parity ---- */
    {
        DevF din(TN * 3), dout(TN * 3);
        din.up(hcur); dout.up(hcur);
        dmask.up(hmsk);                                          /* real effect weights for both runs */
        int rc1 = fdit_dehaze_clarity_apply_f32(din.p, din.p, dmask.p, TW, TH, &base, NULL);
        int rc2 = fdit_dehaze_clarity_apply_f32(dout.p, dout.p, dmask.p, TW, TH, &base, NULL);
        CHECK(rc1 == 0 && rc2 == 0, "inplace rc");
        std::vector<float> hi, ho; din.down(hi); dout.down(ho);
        size_t diff = 0;
        for (size_t i = 0; i < TN * 3u; ++i) if (bits(hi[i]) != bits(ho[i])) ++diff;
        CHECK(diff == 0, "in-place == out-of-place bits");
    }

    /* ---- synthetic veiled curtain: dehaze contrast gain without edge halo/ringing ---- */
    {
        const float A_true = 0.9f;
        std::vector<float> img(TN * 3), out(TN * 3);
        synth_curtain(TW, TH, A_true, 0.45f, img);
        FditDehazeClarityConfig cc = base; cc.airlight_override = A_true;   /* deterministic veil for the probe */
        cc.is_linear = 1;                                                      /* linear domain: probes stay exact */
        dsrc.up(img); ddst.poison();                                           /* poison before run */
        CHECK(fdit_dehaze_clarity_apply_f32(dsrc.p, ddst.p, NULL, TW, TH, &cc, NULL) == 0, "curtain rc");
        ddst.down(out);

        /* Contrast gain over the scene band (exclude sky rows). */
        double sd_src = region_std_luma(img, TW, 0, TW / 2 - 2, H_band_y0(TH), TH);
        double sd_out = region_std_luma(out, TW, 0, TW / 2 - 2, H_band_y0(TH), TH);
        CHECK(sd_out > sd_src * 1.2 && !std::isnan(sd_out), "curtain contrast gain");

        /* Veil removal direction: both flat regions move down toward their bases. */
        double dm_src = region_mean_luma(img, TW, 2, TW / 2 - 2, H_band_y0(TH), TH);
        double dm_out = region_mean_luma(out, TW, 2, TW / 2 - 2, H_band_y0(TH), TH);
        double bm_src = region_mean_luma(img, TW, TW / 2 + 2, TW - 2, H_band_y0(TH), TH);
        double bm_out = region_mean_luma(out, TW, TW / 2 + 2, TW - 2, H_band_y0(TH), TH);
        CHECK(dm_out < dm_src - 0.01 && bm_out < bm_src - 0.01 && !std::isnan(dm_out) && !std::isnan(bm_out), "curtain veil removal");

        /* No halo/ringing: every output luma stays within the plateau extremes +/- tol. */
        bool bounded = true;
        for (int y = H_band_y0(TH); y < TH; ++y) for (int x = 0; x < TW; ++x) {
            double L = luma_of(out, (size_t)y * TW + x);
            if (!std::isfinite(L) || L < 0.2 - 0.12 || L > 0.8 + 0.12) bounded = false;
        }
        CHECK(bounded, "curtain no edge halo/ringing");

        /* Flat interiors far from the edge reconstruct to clean constants (no ring). */
        int Rr = cc.radius_px;
        bool flat_dark = true, flat_bright = true;
        double md = region_mean_luma(out, TW, 2, TW / 2 - Rr - 2, H_band_y0(TH), TH);
        double mb = region_mean_luma(out, TW, TW / 2 + Rr + 2, TW - 2, H_band_y0(TH), TH);
        for (int y = H_band_y0(TH); y < TH; ++y) {
            for (int x = 2; x < TW / 2 - Rr - 2; ++x) if (std::fabs(luma_of(out, (size_t)y * TW + x) - md) > 0.06) flat_dark = false;
            for (int x = TW / 2 + Rr + 2; x < TW - 2; ++x) if (std::fabs(luma_of(out, (size_t)y * TW + x) - mb) > 0.06) flat_bright = false;
        }
        CHECK(flat_dark && flat_bright && !std::isnan(md) && !std::isnan(mb), "curtain flat interiors halo-free");
    }

    /* ---- local contrast sign symmetry (dehaze disabled isolates the LC path) ---- */
    {
        std::vector<float> tex(TN * 3), op(TN * 3), on(TN * 3);
        synth_texture(TW, TH, tex);
        FditDehazeClarityConfig cl = base;
        cl.dehaze_strength = 0.0f;                 /* k == 0 exactly -> pure LC path */
        cl.airlight_override = 1.0f;               /* deterministic */
        cl.is_linear = 1;                          /* linear domain: exact probes */
        FditDehazeClarityConfig cp = cl; cp.local_contrast = 0.8f;
        FditDehazeClarityConfig cn = cl; cn.local_contrast = -0.8f;

        DevF dtx(TN * 3), dop(TN * 3), don(TN * 3);
        dtx.up(tex); dop.poison(); don.poison();   /* poison before runs */
        CHECK(fdit_dehaze_clarity_apply_f32(dtx.p, dop.p, NULL, TW, TH, &cp, NULL) == 0, "lc pos rc");
        CHECK(fdit_dehaze_clarity_apply_f32(dtx.p, don.p, NULL, TW, TH, &cn, NULL) == 0, "lc neg rc");
        dop.down(op); don.down(on);

        /* Positive gain amplifies deviation from the local base layer S; negative compresses. */
        double s_src = region_std_luma(tex, TW, 4, TW - 4, 4, TH - 4);
        double s_pos = region_std_luma(op, TW, 4, TW - 4, 4, TH - 4);
        double s_neg = region_std_luma(on, TW, 4, TW - 4, 4, TH - 4);
        CHECK(s_pos > s_src && s_neg < s_src && !std::isnan(s_pos) && !std::isnan(s_neg), "lc sign symmetry");

        /* Sign-flip antisymmetry of the detail signal around the source mean. */
        double mu = region_mean_luma(tex, TW, 4, TW - 4, 4, TH - 4);
        double dp = 0.0, dn = 0.0; size_t cnt = 0;
        for (int y = 4; y < TH - 4; ++y) for (int x = 4; x < TW - 4; ++x) {
            size_t i = (size_t)y * TW + x;
            double dsrc_ = luma_of(tex, i) - mu;                       /* proxy detail direction */
            dp += dsrc_ * (luma_of(op, i) - mu);
            dn += dsrc_ * (luma_of(on, i) - mu);
            ++cnt;
        }
        CHECK(dp > 0.0 && dn < dp && cnt > 0 && !std::isnan(dp) && !std::isnan(dn), "lc antisymmetric response");
    }

    /* ---- NaN/Inf mask safety: non-finite mask weights behave as exact 0 ---- */
    {
        std::vector<float> src2(TN * 3), msk(TN), out2(TN * 3);
        for (size_t i = 0; i < TN * 3u; ++i) src2[i] = (float)((i % 97) / 96.0);   /* benign ramp */
        for (size_t i = 0; i < TN * 3u; ++i) {                                        /* hostile RGB values */
            if (i % 19 == 0) src2[i] = 3e38f;                                         /* finite-but-huge clamp */
            if (i % 29 == 7) src2[i] = NAN;                                           /* non-finite -> 0 */
            if (i % 37 == 5) src2[i] = INFINITY;
        }
        for (size_t i = 0; i < TN; ++i) {
            float mv = 1.0f;                                                          /* full weight baseline */
            if (i % 7 == 2) mv = NAN;                                                 /* -> weight 0 */
            if (i % 11 == 4) mv = INFINITY;                                           /* -> weight 0 */
            if (i % 13 == 6) mv = -INFINITY;                                          /* -> weight 0 */
            if (i % 17 == 9) mv = -3e38f;                                             /* clamp01 -> 0 */
            msk[i] = mv;
        }
        FditDehazeClarityConfig cc = base; cc.is_linear = 1;                          /* chan == clamp01 exactly */

        DevF d2(TN * 3), dm2(TN), do2(TN * 3);
        d2.up(src2); dm2.up(msk); do2.poison();                                       /* poison before run */
        CHECK(fdit_dehaze_clarity_apply_f32(d2.p, do2.p, dm2.p, TW, TH, &cc, NULL) == 0, "nanmask rc");
        do2.down(out2);

        bool fin_all = true;
        for (size_t i = 0; i < TN * 3u; ++i) if (!std::isfinite(out2[i])) fin_all = false;
        CHECK(fin_all && !std::isnan(out2[0]), "nanmask all outputs finite");

        /* Exact probe: zero-weight pixels must return the sanitized channel bits exactly. */
        bool exact_zero_w = true; size_t zw_seen = 0;
        for (size_t i = 0; i < TN; ++i) {
            float mv = msk[i];
            bool zero_w = !(mv >= 0.0f && mv <= 1.0f);         /* non-finite or out-of-range -> sanitized to 0 */
            if (!zero_w) continue;
            ++zw_seen;
            for (int ch = 0; ch < 3; ++ch) {
                float c = src2[3 * i + ch];
                float expect = std::isfinite(c) ? cl01f(c) : 0.0f;                    /* is_linear=1: chan==clamp01 */
                if (bits(out2[3 * i + ch]) != bits(expect)) exact_zero_w = false;    /* NaN-bit compare via uint32 */
            }
        }
        CHECK(zw_seen > 0 && exact_zero_w, "nanmask zero-weight exact bits");

        /* Full CPU-ref parity on the hostile scene too. */
        std::vector<double> rf; cpu_ref(src2, &msk, TW, TH, cc, rf);
        double mae = 0.0; bool okp = true;
        for (size_t i = 0; i < TN * 3u; ++i) {
            double d = std::fabs((double)out2[i] - rf[i]);
            if (!(d <= mae)) mae = d;
            if (std::isnan(mae)) { okp = false; break; }
        }
        CHECK(okp && mae < 5e-5, "nanmask parity");

        /* Mask with every entry non-finite: whole image falls back to sanitized input. */
        std::vector<float> allnan(TN, NAN), out3(TN * 3);
        DevF dn3(TN); dn3.up(allnan); DevF do3(TN * 3); do3.poison();                 /* poison before run */
        CHECK(fdit_dehaze_clarity_apply_f32(d2.p, do3.p, dn3.p, TW, TH, &cc, NULL) == 0, "allnan mask rc");
        do3.down(out3);
        bool san_ok = true;
        for (size_t i = 0; i < TN * 3u; ++i) {
            float c = src2[i];
            float expect = std::isfinite(c) ? cl01f(c) : 0.0f;                        /* is_linear=1 exactness */
            if (bits(out3[i]) != bits(expect)) san_ok = false;
        }
        CHECK(san_ok, "allnan mask -> sanitized input bits");

        /* NULL mask == full strength: matches an all-ones mask bit-for-bit. */
        std::vector<float> ones(TN, 1.0f), o_null(TN * 3), o_ones(TN * 3);
        DevF dun(TN); dun.up(ones); DevF dno(TN * 3), dones(TN * 3); dno.poison(); dones.poison();
        CHECK(fdit_dehaze_clarity_apply_f32(d2.p, dno.p, NULL, TW, TH, &cc, NULL) == 0, "null mask rc");
        CHECK(fdit_dehaze_clarity_apply_f32(d2.p, dones.p, dun.p, TW, TH, &cc, NULL) == 0, "ones mask rc");
        dno.down(o_null); dones.down(o_ones);
        bool nm_same = true;
        for (size_t i = 0; i < TN * 3u; ++i) if (bits(o_null[i]) != bits(o_ones[i])) nm_same = false;
        CHECK(nm_same, "NULL mask == all-ones mask");

        /* invert_mask flips weights: parity vs CPU ref on the inverted all-NaN mask. */
        FditDehazeClarityConfig ci = cc; ci.invert_mask = 1;
        DevF doi(TN * 3); doi.poison();                                               /* poison before run */
        CHECK(fdit_dehaze_clarity_apply_f32(d2.p, doi.p, dn3.p, TW, TH, &ci, NULL) == 0, "inv allnan rc");
        std::vector<float> o_inv(TN * 3); doi.down(o_inv);
        std::vector<double> rfi; cpu_ref(src2, &allnan, TW, TH, ci, rfi);
        double maie = 0.0; bool okpi = true;
        for (size_t i = 0; i < TN * 3u; ++i) {
            double d = std::fabs((double)o_inv[i] - rfi[i]);
            if (!(d <= maie)) maie = d;
            if (std::isnan(maie)) { okpi = false; break; }
        }
        CHECK(okpi && maie < 5e-5, "inv allnan parity");
    }

    /* ---- CUDA stream argument accepted (ordering path) ---- */
    {
        cudaStream_t st = NULL;
        CU(cudaStreamCreate(&st));
        DevF d4(TN * 3), o4(TN * 3); o4.poison();                                     /* poison before run */
        d4.up(hcur);
        CHECK(fdit_dehaze_clarity_apply_f32(d4.p, o4.p, NULL, TW, TH, &base, st) == 0, "stream rc");
        CU(cudaStreamSynchronize(st));
        std::vector<float> h4; o4.down(h4);
        bool fin4 = true; for (size_t i = 0; i < TN * 3u; ++i) if (!std::isfinite(h4[i])) fin4 = false;
        CHECK(fin4 && !std::isnan(h4[0]), "stream finite outputs");
        CU(cudaStreamDestroy(st));
    }

    /* ---- 26MP latency + VRAM leak check (warm up once before asserting delta==0 x3) ---- */
    {
        const int MW = 6080, MH = 4320;                          /* ~26.3 MP */
        const size_t MN = (size_t)MW * (size_t)MH;

        DevF mg(MN * 3), mo(MN * 3);                             /* device buffers built once (dst is packed RGB) */
        std::vector<float> hmg(MN * 3);
        synth_curtain(MW, MH, 0.9f, 0.45f, hmg);                 /* host build once */
        mg.up(hmg);                                              /* H2D once (x sizeof(T)) */

        FditDehazeClarityConfig cb = base;                       /* default auto veil + R=16 */

        cudaEvent_t t0, t1;
        CU(cudaEventCreate(&t0)); CU(cudaEventCreate(&t1));

        auto cycle = [&](bool timed) -> double {
            double ms = 0.0;
            size_t fb = 0, fa = 0, tot = 0;
            if (timed) CU(cudaMemGetInfo(&fb, &tot));            /* snapshot before any alloc */
            CU(cudaEventRecord(t0));                             /* events bracket the whole call */
            int rc = fdit_dehaze_clarity_apply_f32(mg.p, mo.p, NULL, MW, MH, &cb, NULL);
            CU(cudaEventRecord(t1));
            CU(cudaEventSynchronize(t1));
            CHECK(rc == 0, "26MP rc");
            float fms = 0.f; CU(cudaEventElapsedTime(&fms, t0, t1));
            ms = (double)fms;
            CU(cudaDeviceSynchronize());
            if (timed) {                                         /* leak assert: delta==0 after free+sync */
                CU(cudaMemGetInfo(&fa, &tot));                   /* scratch persists -> no alloc/free in-cycle */
                long long delta = (long long)fa - (long long)fb;
                CHECK(delta == 0, "26MP vram delta==0");
            }
            return ms;
        };

        cycle(false);                                            /* warm up once first (grows persistent scratch) */

        /* one full verification download after warm-up (untimed): finiteness + sanity */
        {   std::vector<float> hall(MN * 3); mo.down(hall);      /* D2H once — untimed */
            bool finm = true; size_t stride = MN * 3u / 97u + 1u;
            for (size_t i = 0; i < MN * 3u; i += stride) if (!std::isfinite(hall[i])) finm = false;
            CHECK(finm && !std::isnan(hall[0]), "26MP finite outputs");
        }

        double worst_ms = 0.0;
        for (int cyc = 0; cyc < 3; ++cyc) {                      /* 3 repeated timed cycles */
            double ms = cycle(true);
            if (ms > worst_ms) worst_ms = ms;
        }
        std::printf("26MP worst latency %.2f ms\n", worst_ms);
        CHECK(worst_ms < 14.0 && !std::isnan(worst_ms), "26MP latency bound");

        CU(cudaEventDestroy(t0)); CU(cudaEventDestroy(t1));
    }

    std::printf(g_fail == 0 ? "PASS fdit_dehaze_clarity\n" : "FAIL fdit_dehaze_clarity\n");
    return g_fail == 0 ? 0 : 1;
}
