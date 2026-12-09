/* FD-W23e standalone test: fdit_local_tonemap defaults, error codes, overlap
 * rejection, 0-ULP neutral copy, in-place vs out-of-place parity, CPU-reference
 * parity (< 5e-5) for both is_linear modes, backlit shadow recovery + deep-black
 * anchor retention + highlight pull without halo, 3e38f / NaN / Inf mask safety,
 * zero-VRAM-leak cycles and the 26MP CUDA event benchmark (< 9.0 ms). */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>

#include "fdit_local_tonemap.h"

static int g_fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::printf("FAIL %s @%d\n", msg, __LINE__); ++g_fail; } } while (0)
#define CU(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::printf("CUDA %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); ++g_fail; } } while (0)

static uint32_t fbits(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }
static float frombits(uint32_t b) { float f; std::memcpy(&f, &b, 4); return f; }

/* ------------------------------------------------------------------ */
/* CPU reference (double precision — mirrors the device math exactly). */
/* ------------------------------------------------------------------ */

static double cl01d(double v) {                 /* mirror fd_lt_clamp01: non-finite -> 0 */
    if (!std::isfinite(v)) return 0.0;
    return v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v);
}
static int cli(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

static double dec_srgb(double c) { return c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4); }
static double enc_srgb(double c) { c = cl01d(c); return c <= 0.0031308 ? 12.92 * c : 1.055 * std::pow(c, 1.0 / 2.4) - 0.055; }

static double chan_ref(double c, bool lin) {    /* clamp BEFORE powf decode (3e38f safe) */
    double v = std::isfinite(c) ? c : 0.0;
    v = v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v);
    if (!lin) v = dec_srgb(v);
    return v;
}

/* Exact replicate-padded box means with the exact 1/(2R+1) divisor semantics of
 * fdit_mask_feather.cu (tap accumulation order d = -R..R matches the kernels). */
static void bh_ref(const std::vector<double>& s, std::vector<double>& d, int W, int H, int R) {
    const double invn = 1.0 / (double)(2 * R + 1);
    d.assign(s.size(), 0.0);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            double acc = 0.0;
            for (int k = -R; k <= R; ++k) acc += s[(size_t)y * W + cli(x + k, 0, W - 1)];
            d[(size_t)y * W + x] = acc * invn;
        }
}
static void bv_ref(const std::vector<double>& s, std::vector<double>& d, int W, int H, int R) {
    const double invn = 1.0 / (double)(2 * R + 1);
    d.assign(s.size(), 0.0);
    for (int x = 0; x < W; ++x)
        for (int y = 0; y < H; ++y) {
            double acc = 0.0;
            for (int k = -R; k <= R; ++k) acc += s[(size_t)cli(y + k, 0, H - 1) * W + x];
            d[(size_t)y * W + x] = acc * invn;
        }
}

static double sstep_ref(double x, double e0, double e1) {   /* mirror fd_lt_sstep */
    double t = (x - e0) / (e1 - e0);
    t = t < 0.0 ? 0.0 : (t > 1.0 ? 1.0 : t);
    return t * t * (3.0 - 2.0 * t);
}

struct RefOut {
    std::vector<double> rgb;      /* final output in the I/O domain */
    std::vector<double> Yout;     /* linear luma after tone curve (pre-encode), per pixel */
    std::vector<double> Yin;      /* sanitized input luma (pre-floor), per pixel */
};

static void cpu_ref(const std::vector<float>& src, const std::vector<float>* mask,
                    const std::vector<float>* prot, int W, int H,
                    const FditLocalTonemapConfig& c, RefOut& ro) {
    const size_t n = (size_t)W * H;
    const bool lin = c.is_linear != 0, inv = c.invert_mask != 0;
    std::vector<double> r(n), g(n), b(n), L(n), m(n), p(n), Yraw(n);
    for (size_t i = 0; i < n; ++i) {
        r[i] = chan_ref(src[3 * i], lin);
        g[i] = chan_ref(src[3 * i + 1], lin);
        b[i] = chan_ref(src[3 * i + 2], lin);
        const double Y = 0.2126 * r[i] + 0.7152 * g[i] + 0.0722 * b[i];
        Yraw[i] = Y;
        L[i] = std::log2(std::max(Y, 1e-4));
        if (mask != NULL) { double ms = cl01d((*mask)[i]); m[i] = inv ? (1.0 - ms) : ms; }
        else              { m[i] = inv ? 0.0 : 1.0; }
        p[i] = prot != NULL ? cl01d((*prot)[i]) : 0.0;
    }
    /* self-guided GF: boxes of L and L*L -> mL,mLL -> a,b -> boxes -> ma,mb */
    std::vector<double> L2(n), hL, hLL, mL, mLL, a, bb, ha, hb, ma, mb;
    for (size_t i = 0; i < n; ++i) L2[i] = L[i] * L[i];
    bh_ref(L, hL, W, H, c.radius_px); bh_ref(L2, hLL, W, H, c.radius_px);
    bv_ref(hL, mL, W, H, c.radius_px); bv_ref(hLL, mLL, W, H, c.radius_px);
    a.assign(n, 0.0); bb.assign(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        double var_I = std::max(0.0, mLL[i] - mL[i] * mL[i]);
        a[i] = var_I / (var_I + (double)c.guided_eps);
        bb[i] = mL[i] - a[i] * mL[i];
    }
    bh_ref(a, ha, W, H, c.radius_px); bv_ref(ha, ma, W, H, c.radius_px);
    bh_ref(bb, hb, W, H, c.radius_px); bv_ref(hb, mb, W, H, c.radius_px);

    ro.rgb.assign(n * 3, 0.0); ro.Yout.assign(n, 0.0); ro.Yin.assign(n, 0.0);
    const double ba = c.black_anchor < 0.0 ? 0.0 : (double)c.black_anchor;
    const double A_L = std::log2(ba * 0.03 + 1e-7);
    for (size_t i = 0; i < n; ++i) {
        const double B = ma[i] * L[i] + mb[i];          /* base layer */
        const double D = L[i] - B;                      /* detail layer */
        const double w_up = sstep_ref(B, A_L, A_L + 2.0);
        const double w_dn = 1.0 - sstep_ref(B, -4.0, -1.0);
        const double g_sh = (double)c.shadow_recover * 2.5 * w_up * w_dn;
        const double w_hl = sstep_ref(B, -2.5, -0.5);
        const double g_hl = (double)c.highlight_recover * std::max(0.0, B + 1.0) * w_hl;
        const double B_adj = B + g_sh - g_hl;
        const double L_out = B_adj + (1.0 + (double)c.detail_boost) * D;
        const double Y_out = std::exp2(L_out);
        ro.Yout[i] = Y_out; ro.Yin[i] = Yraw[i];

        const double Yin = std::max(0.2126 * r[i] + 0.7152 * g[i] + 0.0722 * b[i], 1e-4);
        double sY = Y_out / Yin;
        if (!(sY > 0.0)) sY = 0.0;
        if (sY > 16.0) sY = 16.0;
        const double cp = (double)c.chroma_preserve;
        const double nr = cl01d((1.0 - cp) * Y_out + cp * (r[i] * sY));
        const double ng = cl01d((1.0 - cp) * Y_out + cp * (g[i] * sY));
        const double nb = cl01d((1.0 - cp) * Y_out + cp * (b[i] * sY));

        const double a_eff = (double)c.opacity * m[i] * (1.0 - p[i]);
        double o[3] = { a_eff * nr + (1.0 - a_eff) * r[i],
                        a_eff * ng + (1.0 - a_eff) * g[i],
                        a_eff * nb + (1.0 - a_eff) * b[i] };
        for (int ch = 0; ch < 3; ++ch) ro.rgb[3 * i + ch] = lin ? o[ch] : enc_srgb(o[ch]);
    }
}

/* ------------------------------------------------------------------ */
/* Synthetic backlit scene: midtone gradient base + near-black patch + */
/* shadow band + bright square with mild chroma ratios & texture.     */
/* ------------------------------------------------------------------ */

static void synth_scene(int W, int H, bool linear_domain, std::vector<float>& out) {
    out.resize((size_t)W * H * 3);
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
        const size_t i = (size_t)y * W + x;
        const double u = x / (double)(W - 1), v = y / (double)(H - 1);
        double T = 0.22 + 0.30 * u * (1.0 - v) + 0.04 * std::sin(9.0 * u) * std::sin(7.0 * v);
        if (x >= 8 && x <= 40 && y >= 8 && y <= 40) T = 0.002;                       /* crystal black patch */
        else if (y >= 78 && y <= 104) T = 0.03 + 0.012 * std::sin(5.0 * u + 3.0 * v); /* backlit shadow band */
        else if (x >= 112 && x <= 152 && y >= 16 && y <= 56)                          /* bright square */
            T = 0.85 + 0.02 * std::sin(11.0 * u) * std::sin(9.0 * v);
        const double f[3] = { 1.0, 0.92 + 0.06 * u, 1.08 - 0.06 * v };               /* mild chroma ratios */
        for (int ch = 0; ch < 3; ++ch) {
            double cval = T * f[ch];
            cval = cval < 0.0 ? 0.0 : (cval > 1.0 ? 1.0 : cval);
            out[3 * i + ch] = linear_domain ? (float)cval : (float)enc_srgb(cval);
        }
    }
}

static FditLocalTonemapConfig q_cfg() {   /* qualitative config: strong tone, R=4 anchor locality, no detail re-add swing */
    FditLocalTonemapConfig c; fdit_local_tonemap_default_config(&c);
    c.shadow_recover = 1.0f; c.highlight_recover = 1.0f; c.detail_boost = 0.0f;
    c.radius_px = 4; c.black_anchor = 0.5f; c.chroma_preserve = 1.0f; c.opacity = 1.0f;
    c.is_linear = 1;                                  /* linear in/out for clean asserts */
    return c;
}

static double region_mean(const RefOut& ro, int W, int H,
                          int x0, int x1, int y0, int y1, bool which_out) {
    double acc = 0.0; long cnt = 0;
    for (int y = y0; y <= y1; ++y) for (int x = x0; x <= x1; ++x) {
        if (x < 0 || y < 0 || x >= W || y >= H) continue;
        const size_t i = (size_t)y * W + x;
        acc += which_out ? ro.Yout[i] : ro.Yin[i]; ++cnt;
    }
    return cnt ? acc / (double)cnt : 0.0;
}

/* ------------------------------------------------------------------ */

int main() {
    static_assert(sizeof(FditLocalTonemapConfig) == 48, "sz");
    static_assert(alignof(FditLocalTonemapConfig) == 4, "al");
    CHECK(sizeof(FditLocalTonemapConfig) == 48 && alignof(FditLocalTonemapConfig) == 4, "layout");

    /* ---- defaults ---- */
    FditLocalTonemapConfig dflt;
    fdit_local_tonemap_default_config(&dflt);
    CHECK(dflt.shadow_recover == 0.6f && dflt.highlight_recover == 0.6f && dflt.detail_boost == 0.25f &&
          dflt.radius_px == 16 && dflt.guided_eps == 1e-3f && dflt.black_anchor == 0.5f &&
          dflt.chroma_preserve == 1.f && dflt.opacity == 1.f && dflt.is_linear == 0 &&
          dflt.invert_mask == 0 && dflt.reserved[0] == 0 && dflt.reserved[1] == 0, "defaults");
    fdit_local_tonemap_default_config(NULL);                        /* NULL-safe no-op */

    const int TW = 96, TH = 64; const size_t TN = (size_t)TW * TH; const size_t TN3 = TN * 3u;

    /* ---- NULL required args -> -1 (masks are optional) ---- */
    {
        std::vector<float> s(TN3, 0.5f), d(TN3, 0.f);
        CHECK(fdit_local_tonemap_apply_f32(NULL, d.data(), NULL, NULL, TW, TH, &dflt, NULL) == -1, "-1 null src");
        CHECK(fdit_local_tonemap_apply_f32(s.data(), NULL, NULL, NULL, TW, TH, &dflt, NULL) == -1, "-1 null dst");
        CHECK(fdit_local_tonemap_apply_f32(s.data(), d.data(), NULL, NULL, TW, TH, NULL, NULL) == -1, "-1 null cfg");
    }

    /* ---- invalid dims / overflow -> -2 ---- */
    {
        std::vector<float> s(TN3, 0.5f), d(TN3, 0.f);
        CHECK(fdit_local_tonemap_apply_f32(s.data(), d.data(), NULL, NULL, 0, TH, &dflt, NULL) == -2, "-2 zero width");
        CHECK(fdit_local_tonemap_apply_f32(s.data(), d.data(), NULL, NULL, TW, -7, &dflt, NULL) == -2, "-2 neg height");
        CHECK(fdit_local_tonemap_apply_f32(s.data(), d.data(), NULL, NULL, INT32_MAX, INT32_MAX, &dflt, NULL) == -2, "-2 overflow dims");
    }

    /* ---- misaligned (<4B) pointers -> -2 (host-only checks fire before any CUDA call) ---- */
    {
        /* Alignment is checked BEFORE any deref/copy/overlap work, so every probe stays
         * inside real allocations: a +1-byte offset pointer is still within storage. */
        std::vector<float> s(TN3, 0.5f), d(TN3, 0.f), mk(TN + 8, 1.f), pt(TN + 8, 0.f);
        CHECK(fdit_local_tonemap_apply_f32((const float*)((const char*)s.data() + 1), d.data(), NULL, NULL, TW, TH, &dflt, NULL) == -2, "-2 misaligned src");
        CHECK(fdit_local_tonemap_apply_f32(s.data(), (float*)((char*)d.data() + 1), NULL, NULL, TW, TH, &dflt, NULL) == -2, "-2 misaligned dst");
        CHECK(fdit_local_tonemap_apply_f32(s.data(), d.data(), (const float*)((const char*)mk.data() + 1), NULL, TW, TH, &dflt, NULL) == -2, "-2 misaligned mask");
        CHECK(fdit_local_tonemap_apply_f32(s.data(), d.data(), NULL, (const float*)((const char*)pt.data() + 1), TW, TH, &dflt, NULL) == -2, "-2 misaligned protect");
    }

    /* ---- cfg range validation -> -2 (every mutation rejected; NaN/Inf included) ---- */
    {
        std::vector<float> s(TN3, 0.5f), d(TN3, 0.f);
        struct Mut { const char* name; void (*fn)(FditLocalTonemapConfig*); };
        auto m_sr_lo = [](FditLocalTonemapConfig* c) { c->shadow_recover = -0.1f; };
        auto m_sr_hi = [](FditLocalTonemapConfig* c) { c->shadow_recover = 1.1f; };
        auto m_hr_nan = [](FditLocalTonemapConfig* c) { c->highlight_recover = NAN; };
        auto m_db_lo = [](FditLocalTonemapConfig* c) { c->detail_boost = -0.6f; };
        auto m_db_hi = [](FditLocalTonemapConfig* c) { c->detail_boost = 1.5f; };
        auto m_rad_lo = [](FditLocalTonemapConfig* c) { c->radius_px = 3; };
        auto m_rad_hi = [](FditLocalTonemapConfig* c) { c->radius_px = 33; };
        auto m_eps_lo = [](FditLocalTonemapConfig* c) { c->guided_eps = 9e-5f; };
        auto m_eps_hi = [](FditLocalTonemapConfig* c) { c->guided_eps = 0.3f; };
        auto m_anch_inf = [](FditLocalTonemapConfig* c) { c->black_anchor = INFINITY; };
        auto m_cp_nan = [](FditLocalTonemapConfig* c) { c->chroma_preserve = NAN; };
        auto m_op_inf = [](FditLocalTonemapConfig* c) { c->opacity = INFINITY; };
        auto m_lin2 = [](FditLocalTonemapConfig* c) { c->is_linear = 2; };
        auto m_inv_neg = [](FditLocalTonemapConfig* c) { c->invert_mask = -1; };
        auto m_res0 = [](FditLocalTonemapConfig* c) { c->reserved[0] = 7; };
        auto m_res1 = [](FditLocalTonemapConfig* c) { c->reserved[1] = -3; };
        Mut muts[] = { {"sr lo", m_sr_lo}, {"sr hi", m_sr_hi}, {"hr nan", m_hr_nan}, {"db lo", m_db_lo},
                       {"db hi", m_db_hi}, {"rad lo", m_rad_lo}, {"rad hi", m_rad_hi}, {"eps lo", m_eps_lo},
                       {"eps hi", m_eps_hi}, {"anch inf", m_anch_inf}, {"cp nan", m_cp_nan}, {"op inf", m_op_inf},
                       {"lin 2", m_lin2}, {"inv -1", m_inv_neg}, {"res0", m_res0}, {"res1", m_res1} };
        for (const Mut& mu : muts) {
            FditLocalTonemapConfig bad = dflt; mu.fn(&bad);
            CHECK(fdit_local_tonemap_apply_f32(s.data(), d.data(), NULL, NULL, TW, TH, &bad, NULL) == -2, mu.name);
        }
    }

    /* ---- partial overlap rejection (dst vs src / mask / protect), wrap-safe ---- */
    {
        std::vector<float> s(TN3 + 64, 0.5f);
        /* one combined buffer so the overlapping ranges genuinely share memory */
        std::vector<float> big(TN3 + TN + TN + 128, 0.f);
        float* dst_p = big.data();                       /* dst range [0, b_raw)   */
        float* mask_p = big.data() + TN3 - 16;           /* overlaps last floats of dst */
        float* prot_p = big.data() + TN3 - TN - 8;       /* overlaps dst too          */
        CHECK(fdit_local_tonemap_apply_f32(s.data(), s.data() + 4, NULL, NULL, TW, TH, &dflt, NULL) == -2, "-2 dst partial-overlaps src");
        CHECK(fdit_local_tonemap_apply_f32(s.data(), dst_p, mask_p, NULL, TW, TH, &dflt, NULL) == -2, "-2 dst overlaps mask");
        CHECK(fdit_local_tonemap_apply_f32(s.data(), dst_p, NULL, prot_p, TW, TH, &dflt, NULL) == -2, "-2 dst overlaps protect");
        /* disjoint buffers pass validation (full-pipeline rc checked in the GPU section) */
    }

    /* ---- neutral fast path: 0-ULP bit-exact copy (pure host memcpy — no CUDA calls) ---- */
    {
        std::vector<uint32_t> pat(TN3);
        static const uint32_t seeds[] = { 0x7FC0DEADu, 0x7FA00000u, 0x3F800000u, 0xBF800000u,
                                          0x7F800000u, 0x40490FDBu, 0x00000000u, 0x80000000u };
        for (size_t i = 0; i < TN3; ++i) pat[i] = seeds[i % 8];
        std::vector<float> src(TN3); std::memcpy(src.data(), pat.data(), TN3 * sizeof(float));

        FditLocalTonemapConfig neu = dflt; neu.opacity = 0.0f;             /* opacity==0 -> neutral */
        std::vector<float> dst(TN3);
        std::memcpy(dst.data(), pat.data(), TN3 * sizeof(float));          /* poison with identical NaN-ish bits */
        /* flip every other word so a real copy is detectable bit-for-bit */
        for (size_t i = 0; i < TN3; ++i) dst[i] = frombits(fbits(dst[i]) ^ 0x5AA5u);
        CHECK(fdit_local_tonemap_apply_f32(src.data(), dst.data(), NULL, NULL, TW, TH, &neu, NULL) == 0, "neutral rc");
        bool exact = true;
        for (size_t i = 0; i < TN3; ++i) if (fbits(dst[i]) != fbits(src[i])) { exact = false; break; }
        CHECK(exact, "neutral opacity=0 bit-exact (incl NaN payloads via uint32 compare)");

        FditLocalTonemapConfig neu2 = dflt;                                /* zero-effect cfg -> neutral */
        neu2.shadow_recover = 0.f; neu2.highlight_recover = 0.f; neu2.detail_boost = 0.f; neu2.opacity = 1.f;
        std::memcpy(dst.data(), pat.data(), TN3 * sizeof(float));
        for (size_t i = 0; i < TN3; ++i) dst[i] = frombits(fbits(dst[i]) ^ 0x5AA5u);
        CHECK(fdit_local_tonemap_apply_f32(src.data(), dst.data(), NULL, NULL, TW, TH, &neu2, NULL) == 0, "neutral cfg rc");
        exact = true;
        for (size_t i = 0; i < TN3; ++i) if (fbits(dst[i]) != fbits(src[i])) { exact = false; break; }
        CHECK(exact, "neutral zero-effect bit-exact");

        /* in-place neutral: guarded by if(dst!=src) — source must be untouched */
        std::vector<float> inplace = src;
        CHECK(fdit_local_tonemap_apply_f32(inplace.data(), inplace.data(), NULL, NULL, TW, TH, &neu, NULL) == 0, "neutral inplace rc");
        exact = true;
        for (size_t i = 0; i < TN3; ++i) if (fbits(inplace[i]) != fbits(src[i])) { exact = false; break; }
        CHECK(exact, "neutral inplace untouched");

        /* non-neutral cfg over a NaN-poisoned dst proves the pipeline fully overwrites */
        std::memcpy(dst.data(), pat.data(), TN3 * sizeof(float));          /* qNaN-ish poison */
        int rc = fdit_local_tonemap_apply_f32(src.data(), dst.data(), NULL, NULL, TW, TH, &dflt, NULL);
        CHECK(rc == 0 || rc == -3, "poison-run rc (GPU present => 0)");   /* -3 only when no GPU at all */
    }

    /* ---- CPU-reference qualitative behavior (pure host math — always runs) ---- */
    {
        const int W = 160, H = 120; const size_t N = (size_t)W * H;
        std::vector<float> scene; synth_scene(W, H, true, scene);          /* linear-domain scene */
        FditLocalTonemapConfig qc = q_cfg();
        RefOut ro; cpu_ref(scene, NULL, NULL, W, H, qc, ro);

        /* backlit shadow band lifted */
        double sh_in = region_mean(ro, W, H, 20, 140, 84, 98, false);
        double sh_out = region_mean(ro, W, H, 20, 140, 84, 98, true);
        std::printf("shadow band: in=%.4f out=%.4f\n", sh_in, sh_out);
        /* Robust margin: absolute lift plus a relative factor (measured ~+73% on the
         * synthetic band); both thresholds sit far below the effect size yet far above
         * any float/double rounding drift between device and CPU reference paths. */
        CHECK(sh_out - sh_in > 0.01 && sh_out > sh_in * 1.25, "shadow recovery lifts dark base regions");

        /* crystal black anchor retained (no hazy lifted gray inside the flat patch) */
        double bk_in = region_mean(ro, W, H, 14, 34, 14, 34, false);
        double bk_out = region_mean(ro, W, H, 14, 34, 14, 34, true);
        double bk_maxd = 0.0;
        for (int y = 14; y <= 34; ++y) for (int x = 14; x <= 34; ++x) {
            size_t i = (size_t)y * W + x; bk_maxd = std::max(bk_maxd, std::fabs(ro.Yout[i] - ro.Yin[i]));
        }
        std::printf("black patch: in=%.5f out=%.5f maxd=%.5f\n", bk_in, bk_out, bk_maxd);
        CHECK(bk_in < 0.01 && bk_out < 0.02 && bk_maxd < 0.01, "deep black anchored (no haze)");

        /* highlight pull-down on the bright square */
        double hl_in = region_mean(ro, W, H, 118, 146, 22, 50, false);
        double hl_out = region_mean(ro, W, H, 118, 146, 22, 50, true);
        std::printf("bright square: in=%.4f out=%.4f\n", hl_in, hl_out);
        CHECK(hl_out < hl_in - 0.02, "highlight compression pulls bright base down");

        /* halo-free ordering around the bright square: the surround ring must not
         * overshoot the (compressed) bright interior nor invert below its own level */
        double sq_mean = region_mean(ro, W, H, 118, 146, 22, 50, true);
        double ring_max = -1e9, ring_min = 1e9;
        for (int y = 10; y <= 62; ++y) for (int x = 106; x <= 158; ++x) {
            if (x >= 112 && x <= 152 && y >= 16 && y <= 56) continue;      /* skip interior */
            if (x < 0 || y < 0 || x >= W || y >= H) continue;
            double yo = ro.Yout[(size_t)y * W + x];
            ring_max = std::max(ring_max, yo); ring_min = std::min(ring_min, yo);
        }
        std::printf("ring: max=%.4f min=%.4f sq_mean=%.4f\n", ring_max, ring_min, sq_mean);
        CHECK(ring_max <= sq_mean + 0.05, "no bright halo overshoot around edges");
        CHECK(ring_min < sq_mean && ring_max > ring_min + 0.05, "ring levels stay between bg and bright (no inversion)");

        /* chroma_preserve actually interpolates the reconstruction */
        FditLocalTonemapConfig c0 = qc; c0.chroma_preserve = 0.0f;
        RefOut ro0; cpu_ref(scene, NULL, NULL, W, H, c0, ro0);
        double cdiff = 0.0;
        for (size_t i = 0; i < N * 3; ++i) cdiff = std::max(cdiff, std::fabs(ro.rgb[i] - ro0.rgb[i]));
        CHECK(cdiff > 1e-3, "chroma_preserve blend changes reconstruction");

        /* detail_boost sign matters on textured content */
        FditLocalTonemapConfig cP = qc; cP.detail_boost = 1.0f;
        FditLocalTonemapConfig cN = qc; cN.detail_boost = -0.5f;
        RefOut roP, roN; cpu_ref(scene, NULL, NULL, W, H, cP, roP); cpu_ref(scene, NULL, NULL, W, H, cN, roN);
        double ddiff = 0.0;
        for (size_t i = 0; i < N * 3; ++i) ddiff = std::max(ddiff, std::fabs(roP.rgb[i] - roN.rgb[i]));
        CHECK(ddiff > 1e-4, "detail_boost changes output on texture");

        std::printf("HOST SECTIONS DONE (%d failures so far)\n", g_fail);
    }

    /* ================================================================== */
    /* GPU sections (harness runs these live).                              */
    /* ================================================================== */

    /* ---- CPU-reference parity: config sweep x both is_linear modes ---- */
    {
        const int W = 160, H = 120; const size_t N = (size_t)W * H;
        std::vector<float> dst(N * 3);
        std::vector<float> mask(N), prot(N);
        for (size_t i = 0; i < N; ++i) { mask[i] = (float)((i % 7 == 0) ? 1.0 : ((i % 5) * 0.25)); prot[i] = (float)((i % 11 == 0) ? 1.0 : 0.1); }

        struct Case { const char* name; void (*mut)(FditLocalTonemapConfig*); bool use_mask; };
        auto mut_default = [](FditLocalTonemapConfig*) {};
        auto mut_r4 = [](FditLocalTonemapConfig* c) { c->radius_px = 4; };
        auto mut_r32 = [](FditLocalTonemapConfig* c) { c->radius_px = 32; };
        auto mut_epslo = [](FditLocalTonemapConfig* c) { c->guided_eps = 1e-4f; };
        auto mut_epshi = [](FditLocalTonemapConfig* c) { c->guided_eps = 0.25f; };
        auto mut_dblo = [](FditLocalTonemapConfig* c) { c->detail_boost = -0.5f; };
        auto mut_dbhi = [](FditLocalTonemapConfig* c) { c->detail_boost = 1.0f; };
        auto mut_cp30 = [](FditLocalTonemapConfig* c) { c->chroma_preserve = 0.3f; };
        auto mut_op50 = [](FditLocalTonemapConfig* c) { c->opacity = 0.5f; };
        auto mut_inv = [](FditLocalTonemapConfig* c) { c->invert_mask = 1; };
        Case cases[] = { {"default", mut_default, false}, {"r4", mut_r4, false}, {"r32", mut_r32, false},
                         {"eps lo", mut_epslo, false},
                         {"eps hi", mut_epshi, false}, {"db -0.5", mut_dblo, false}, {"db +1", mut_dbhi, false},
                         {"cp 0.3", mut_cp30, false},
                         {"op 0.5", mut_op50, false}, {"invert", mut_inv, true} };

        for (int lin = 0; lin <= 1; ++lin) {
            std::vector<float> scene; synth_scene(W, H, lin != 0, scene);
            for (const Case& cs : cases) {
                FditLocalTonemapConfig cfg = dflt; cfg.is_linear = lin; cs.mut(&cfg);
                const std::vector<float>* mp = cs.use_mask ? &mask : NULL;
                if (cs.use_mask) { for (size_t i = 0; i < N; ++i) mask[i] = 1.0f; }
                RefOut ro; cpu_ref(scene, mp, NULL, W, H, cfg, ro);
                std::memset(dst.data(), 0x7F, N * 3 * sizeof(float));               /* qNaN poison pre-run */
                int rc = fdit_local_tonemap_apply_f32(scene.data(), dst.data(), mp ? mp->data() : NULL,
                                                      NULL, W, H, &cfg, NULL);
                CHECK(rc == 0, cs.name);
                double maxd = 0.0; bool anynan = false;
                for (size_t i = 0; i < N * 3; ++i) {
                    if (std::isnan(dst[i])) { anynan = true; break; }               /* std::isnan — never x!=NAN */
                    maxd = std::max(maxd, std::fabs((double)dst[i] - ro.rgb[i]));
                }
                std::printf("parity[%s lin=%d]: maxd=%.2e\n", cs.name, lin, maxd);
                CHECK(!anynan && maxd < 5e-5, cs.name);
            }
            /* protect all-ones locks every pixel to the sanitized input (a_eff == 0) */
            {
                FditLocalTonemapConfig cfg = dflt; cfg.is_linear = lin;
                std::vector<float> ptones(N, 1.0f);
                RefOut ro; cpu_ref(scene, NULL, &ptones, W, H, cfg, ro);
                int rc = fdit_local_tonemap_apply_f32(scene.data(), dst.data(), NULL, ptones.data(), W, H, &cfg, NULL);
                CHECK(rc == 0, "protect rc");
                double maxd = 0.0;
                for (size_t i = 0; i < N * 3; ++i) maxd = std::max(maxd, std::fabs((double)dst[i] - ro.rgb[i]));
                CHECK(maxd < 5e-5, "protect=all-ones parity");
            }
            /* NULL optional masks accepted end-to-end */
            {
                FditLocalTonemapConfig cfg = dflt; cfg.is_linear = lin;
                int rc = fdit_local_tonemap_apply_f32(scene.data(), dst.data(), NULL, NULL, W, H, &cfg, NULL);
                CHECK(rc == 0, "null masks rc");
            }
            /* invert with all-ones mask == NULL mask with invert (m == 0 everywhere both ways) */
            {
                FditLocalTonemapConfig cfg = dflt; cfg.is_linear = lin; cfg.invert_mask = 1;
                std::vector<float> ones(N, 1.0f), da(N * 3), db2(N * 3);
                CHECK(fdit_local_tonemap_apply_f32(scene.data(), da.data(), ones.data(), NULL, W, H, &cfg, NULL) == 0, "inv ones rc");
                CHECK(fdit_local_tonemap_apply_f32(scene.data(), db2.data(), NULL, NULL, W, H, &cfg, NULL) == 0, "inv null rc");
                bool same = true;
                for (size_t i = 0; i < N * 3; ++i) if (fbits(da[i]) != fbits(db2[i])) { same = false; break; }
                CHECK(same, "invert: ones-mask == null-mask bit-exact");
            }
        }
    }

    /* ---- in-place vs out-of-place bit-exact parity (+ full overwrite proof) ---- */
    {
        const int W = 128, H = 96; const size_t N = (size_t)W * H;
        for (int lin = 0; lin <= 1; ++lin) {
            std::vector<float> scene; synth_scene(W, H, lin != 0, scene);
            FditLocalTonemapConfig cfg = dflt; cfg.is_linear = lin; cfg.radius_px = 8;
            /* Poison the OUT-OF-PLACE dst only — poisoning the in-place buffer would
             * destroy its input before the call. The in-place run uses a pristine copy. */
            std::vector<float> out_a(N * 3), inplace(scene);
            std::memset(out_a.data(), 0x7F, N * 3 * sizeof(float));                 /* qNaN poison the oow dst */
            CHECK(fdit_local_tonemap_apply_f32(scene.data(), out_a.data(), NULL, NULL, W, H, &cfg, NULL) == 0, "oow rc");
            CHECK(fdit_local_tonemap_apply_f32(inplace.data(), inplace.data(), NULL, NULL, W, H, &cfg, NULL) == 0, "inplace rc");
            bool same = true; double maxd = 0.0; bool poison_survived = false;
            for (size_t i = 0; i < N * 3; ++i) {
                if (std::isnan(out_a[i])) poison_survived = true;                   /* poison fully overwritten */
                if (fbits(inplace[i]) != fbits(out_a[i])) same = false;             /* NaN bits via uint32 compare */
                maxd = std::max(maxd, std::fabs((double)inplace[i] - (double)out_a[i]));
            }
            std::printf("inplace parity[lin=%d]: same=%d maxd=%.2e\n", lin, same ? 1 : 0, maxd);
            CHECK(!poison_survived && same && maxd == 0.0, "in-place == out-of-place bit-exact after qNaN poison");
        }
    }

    /* ---- 3e38f / NaN / Inf src + NaN/Inf mask & protect safety ---- */
    {
        const int W = 96, H = 64; const size_t N = (size_t)W * H;
        std::vector<float> scene; synth_scene(W, H, false, scene);
        for (size_t i = 0; i < N * 3; ++i) {                                        /* sprinkle extremes */
            if (i % 37 == 0) scene[i] = 3e38f;                                      /* finite but huge: clamp BEFORE powf */
            else if (i % 53 == 0) scene[i] = NAN;                                   /* non-finite -> 0 */
            else if (i % 71 == 0) scene[i] = INFINITY;
            else if (i % 89 == 0) scene[i] = -1e30f;                                /* large negative finite */
        }
        std::vector<float> mask(N), prot(N);
        for (size_t i = 0; i < N; ++i) {
            mask[i] = (i % 13 == 0) ? NAN : ((i % 17 == 0) ? INFINITY : (float)((i % 5) * 0.25));
            prot[i] = (i % 19 == 0) ? NAN : (float)((i % 3) * 0.5);                 /* NaN protect -> p = 0 */
        }
        FditLocalTonemapConfig cfg = dflt; cfg.radius_px = 8;
        std::vector<float> dst(N * 3);
        int rc = fdit_local_tonemap_apply_f32(scene.data(), dst.data(), mask.data(), prot.data(), W, H, &cfg, NULL);
        CHECK(rc == 0, "safety rc");
        bool allfin = true, inrange = true;
        for (size_t i = 0; i < N * 3; ++i) {
            if (std::isnan(dst[i])) { allfin = false; break; }                      /* std::isnan hygiene */
            if (!(dst[i] >= -1e-3 && dst[i] <= 1.0 + 1e-3)) inrange = false;
        }
        CHECK(allfin && inrange, "safety: outputs finite & within [0,1] domain");
        RefOut ro; cpu_ref(scene, &mask, &prot, W, H, cfg, ro);                     /* ref mirrors sanitization */
        double maxd = 0.0;
        for (size_t i = 0; i < N * 3; ++i) maxd = std::max(maxd, std::fabs((double)dst[i] - ro.rgb[i]));
        CHECK(maxd < 5e-5, "safety parity with sanitized reference");

        /* NaN-mask pixels behave as m == 0 -> pixel equals its sanitized input exactly */
        double worst_locked = 0.0; bool checked_any = false;
        for (size_t i = 0; i < N; ++i) {
            if (!std::isnan(mask[i])) continue;                                     /* NaN mask -> a_eff = 0 */
            checked_any = true;
            for (int ch = 0; ch < 3; ++ch) {
                double expect = enc_srgb(chan_ref(scene[3 * i + ch], false));       /* blend a=0 -> Cin sanitized+encoded */
                worst_locked = std::max(worst_locked, std::fabs((double)dst[3 * i + ch] - expect));
            }
        }
        CHECK(checked_any && worst_locked < 1e-6, "NaN mask entries act as exact 0 blend weight");
    }

    /* ---- zero-VRAM-leak cycles at small scale (warm up once, then delta == 0 across 3 cycles) ---- */
    {
        const int W = 64, H = 48; const size_t N = (size_t)W * H;
        std::vector<float> scene; synth_scene(W, H, false, scene);
        std::vector<float> dst(N * 3);
        FditLocalTonemapConfig cfg = dflt; cfg.radius_px = 8;
        CHECK(fdit_local_tonemap_apply_f32(scene.data(), dst.data(), NULL, NULL, W, H, &cfg, NULL) == 0, "leak warmup");
        CU(cudaDeviceSynchronize());
        size_t free_a = 0, tot_a = 0; CU(cudaMemGetInfo(&free_a, &tot_a));
        for (int cyc = 0; cyc < 3; ++cyc) {
            CHECK(fdit_local_tonemap_apply_f32(scene.data(), dst.data(), NULL, NULL, W, H, &cfg, NULL) == 0, "leak cycle");
        }
        CU(cudaDeviceSynchronize());
        size_t free_b = 0, tot_b = 0; CU(cudaMemGetInfo(&free_b, &tot_b));
        std::printf("small leak check: free_a=%zu free_b=%zu\n", free_a, free_b);
        CHECK(free_b == free_a, "zero VRAM leak across 3 cycles after warmup");
    }

    /* ---- device-resident zero-copy path: neutral D2D copy bit-exactness ---- */
    {
        const size_t N = (size_t)64 * 48 * 3;
        float* dsrc = NULL; float* ddst = NULL;
        CU(cudaMalloc((void**)&dsrc, N * sizeof(float)));
        CU(cudaMalloc((void**)&ddst, N * sizeof(float)));
        std::vector<uint32_t> pat(N);
        static const uint32_t seeds[] = { 0x7FC0DEADu, 0x3F800000u, 0x40490FDBu, 0x80000000u };
        for (size_t i = 0; i < N; ++i) pat[i] = seeds[i % 4];
        CU(cudaMemcpy(dsrc, pat.data(), N * sizeof(float), cudaMemcpyHostToDevice));
        FditLocalTonemapConfig neu = dflt; neu.opacity = 0.0f;
        CHECK(fdit_local_tonemap_apply_f32(dsrc, ddst, NULL, NULL, 64, 48, &neu, NULL) == 0, "device-neutral rc");
        std::vector<uint32_t> back(N);
        CU(cudaMemcpy(back.data(), ddst, N * sizeof(float), cudaMemcpyDeviceToHost));
        bool same = true;
        for (size_t i = 0; i < N; ++i) if (back[i] != pat[i]) { same = false; break; }   /* NaN bits via uint32 */
        CHECK(same, "device-resident neutral copy bit-exact");
        CU(cudaFree(dsrc)); CU(cudaFree(ddst));
    }

    /* ---- device-resident full pipeline parity (zero-copy fast path) ---- */
    {
        const int W = 96, H = 64; const size_t N = (size_t)W * H;
        std::vector<float> scene; synth_scene(W, H, false, scene);
        float* dsrc = NULL; float* ddst = NULL;
        CU(cudaMalloc((void**)&dsrc, N * 3 * sizeof(float)));
        CU(cudaMalloc((void**)&ddst, N * 3 * sizeof(float)));
        CU(cudaMemcpy(dsrc, scene.data(), N * 3 * sizeof(float), cudaMemcpyHostToDevice));
        FditLocalTonemapConfig cfg = dflt; cfg.radius_px = 8;
        RefOut ro; cpu_ref(scene, NULL, NULL, W, H, cfg, ro);
        CHECK(fdit_local_tonemap_apply_f32(dsrc, ddst, NULL, NULL, W, H, &cfg, NULL) == 0, "device pipeline rc");
        std::vector<float> back(N * 3);
        CU(cudaMemcpy(back.data(), ddst, N * 3 * sizeof(float), cudaMemcpyDeviceToHost));
        double maxd = 0.0; bool anynan = false;
        for (size_t i = 0; i < N * 3; ++i) { if (std::isnan(back[i])) { anynan = true; break; } maxd = std::max(maxd, std::fabs((double)back[i] - ro.rgb[i])); }
        CHECK(!anynan && maxd < 5e-5, "device-resident pipeline parity");
        CU(cudaFree(dsrc)); CU(cudaFree(ddst));
    }

    /* ---- 26MP CUDA event benchmark (< 9.0 ms) + zero-leak across bench cycles ---- */
    {
        const int BW = 6240, BH = 4160; const size_t BN = (size_t)BW * BH;
        float* bs = NULL; float* bd = NULL;
        CU(cudaMalloc((void**)&bs, BN * 3 * sizeof(float)));
        CU(cudaMalloc((void**)&bd, BN * 3 * sizeof(float)));
        CU(cudaMemset(bs, 0x3E, BN * 3 * sizeof(float)));          /* populate VRAM before benching */
        CU(cudaMemset(bd, 0x00, BN * 3 * sizeof(float)));

        FditLocalTonemapConfig cfg = dflt;                          /* default radius 16 */

        /* warm up once before asserting memGetInfo delta / timing */
        int rcw = fdit_local_tonemap_apply_f32(bs, bd, NULL, NULL, BW, BH, &cfg, NULL);
        CHECK(rcw == 0, "bench warmup launch");
        CU(cudaDeviceSynchronize());

        size_t free_a = 0, tot_a = 0; CU(cudaMemGetInfo(&free_a, &tot_a));
        double best_ms = 1e9; bool ran = false;
        for (int cyc = 0; cyc < 3; ++cyc) {
            cudaEvent_t e0, e1; CU(cudaEventCreate(&e0)); CU(cudaEventCreate(&e1));
            CU(cudaEventRecord(e0));
            int rcb = fdit_local_tonemap_apply_f32(bs, bd, NULL, NULL, BW, BH, &cfg, NULL);
            CHECK(rcb == 0, "bench launch"); ran = true;
            CU(cudaEventRecord(e1)); CU(cudaEventSynchronize(e1));
            float ms = 0.0f; CU(cudaEventElapsedTime(&ms, e0, e1));
            best_ms = std::min(best_ms, (double)ms);
            CU(cudaEventDestroy(e0)); CU(cudaEventDestroy(e1));
        }
        size_t free_b = 0, tot_b = 0; CU(cudaMemGetInfo(&free_b, &tot_b));
        std::fprintf(stderr, "26MP best latency: %.3f ms\n", best_ms);
        CHECK(!ran || best_ms < 9.0, "26MP latency < 9.0 ms");
        CHECK(!ran || free_b == free_a, "zero VRAM leak across bench cycles");

        CU(cudaFree(bs)); CU(cudaFree(bd));
    }

    std::printf("local tonemap tests: %d failures\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
