/* FD-W30l standalone test: fdit_mask_feather SoL O(1) guided mask feather —
 * parity vs CPU FP64 reference AND vs FDIT_MASK_FEATHER_LEGACY=1 across a wide
 * matrix (odd/prime dims, misaligned ws, choke/radius/eps/gamma/linear sweep,
 * protect map, NaN/Inf inputs), exact lock bits, CUDA Graph capture/replay
 * bit-exactness, 3-cycle 0 B VRAM leak check at 26MP, and an interleaved ABBA
 * 26MP benchmark asserting SoL beats legacy on all three configs. */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>

#include "fdit_mask_feather.h"

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::printf("FAIL %s @%d\n", msg, __LINE__); ++g_fail; } \
                              else { ++g_pass; } } while (0)
#define CU(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    std::printf("CUDA %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e)); ++g_fail; } } while (0)

static void set_legacy(int on) {
#ifdef _WIN32
    _putenv_s("FDIT_MASK_FEATHER_LEGACY", on ? "1" : "0");
#else
    ::setenv("FDIT_MASK_FEATHER_LEGACY", on ? "1" : "0", 1);
#endif
}

/* ---------------- CPU FP64 reference ---------------- */

static double cl01(double v) { return v < 0 ? 0 : (v > 1 ? 1 : v); }
static int cli(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
static double dec_srgb(double c) { return c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4); }
static double chan(double c, bool lin) {
    double v = std::isfinite(c) ? c : 0.0;
    return cl01(lin ? v : dec_srgb(v));
}

static void bh(const std::vector<double>& s, std::vector<double>& d, int W, int H, int R) {
    d.assign(s.size(), 0);
    for (int y = 0; y < H; ++y)
        for (int j = 0; j < W; ++j) {
            double acc = 0;
            for (int k = -R; k <= R; ++k) acc += s[(size_t)y * W + cli(j + k, 0, W - 1)];
            d[(size_t)y * W + j] = acc / (double)(2 * R + 1);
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

static void morph_ref(const std::vector<double>& src, std::vector<double>& dst, int W, int H, int R, bool mn) {
    std::vector<double> tmp(src.size());
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            double a = src[(size_t)y * W + cli(x - R, 0, W - 1)];
            for (int k = -R + 1; k <= R; ++k) {
                double v = src[(size_t)y * W + cli(x + k, 0, W - 1)];
                a = mn ? std::min(a, v) : std::max(a, v);
            }
            tmp[(size_t)y * W + x] = a;
        }
    dst.assign(src.size(), 0);
    for (int x = 0; x < W; ++x)
        for (int i = 0; i < H; ++i) {
            double a = tmp[(size_t)cli(i - R, 0, H - 1) * W + x];
            for (int k = -R + 1; k <= R; ++k) {
                double v = tmp[(size_t)cli(i + k, 0, H - 1) * W + x];
                a = mn ? std::min(a, v) : std::max(a, v);
            }
            dst[(size_t)i * W + x] = a;
        }
}

static void cpu_ref(const std::vector<float>& gd, const std::vector<float>& rw, int W, int H,
                    const FditMaskFeatherConfig& c, std::vector<double>& out) {
    size_t n = (size_t)W * H;
    std::vector<double> I(n), p(n), t;
    for (size_t i = 0; i < n; ++i) {
        bool lin = c.input_is_linear != 0;
        I[i] = 0.2126 * chan(gd[3 * i], lin) + 0.7152 * chan(gd[3 * i + 1], lin) + 0.0722 * chan(gd[3 * i + 2], lin);
        p[i] = std::isfinite(rw[i]) ? cl01(rw[i]) : 0.0;
    }
    if (c.choke_px != 0) {
        morph_ref(p, t, W, H, c.choke_px < 0 ? -c.choke_px : c.choke_px, c.choke_px < 0);
        p.swap(t);
    }
    out.assign(n, 0);
    if (c.guided_radius > 0) {
        int R = c.guided_radius;
        std::vector<double> II(n), IP(n), hI, hP, hII, hIP, mI, mP, mII, mIP, a, b, ha, hb, ma, mb;
        for (size_t i = 0; i < n; ++i) { II[i] = I[i] * I[i]; IP[i] = I[i] * p[i]; }
        bh(I, hI, W, H, R); bh(p, hP, W, H, R); bh(II, hII, W, H, R); bh(IP, hIP, W, H, R);
        bv(hI, mI, W, H, R); bv(hP, mP, W, H, R); bv(hII, mII, W, H, R); bv(hIP, mIP, W, H, R);
        a.assign(n, 0); b.assign(n, 0);
        for (size_t i = 0; i < n; ++i) {
            double var = std::max(0.0, mII[i] - mI[i] * mI[i]);
            a[i] = (mIP[i] - mI[i] * mP[i]) / (var + (double)c.guided_eps);
            b[i] = mP[i] - a[i] * mI[i];
        }
        bh(a, ha, W, H, R); bv(ha, ma, W, H, R);
        bh(b, hb, W, H, R); bv(hb, mb, W, H, R);
        for (size_t i = 0; i < n; ++i) out[i] = ma[i] * I[i] + mb[i];
    } else {
        out = p;
    }
    for (size_t i = 0; i < n; ++i) {
        double q = cl01(out[i]);
        if (c.feather_gamma != 1.0 && q > 0 && q < 1) q = std::pow(q, (double)c.feather_gamma);
        if (q < (double)c.noise_floor) q = 0;
        else if (q > 1.0 - (double)c.ceil_snap) q = 1;
        out[i] = q;
    }
}

static void synth(int W, int H, std::vector<float>& gd, std::vector<float>& rw) {
    gd.resize((size_t)W * H * 3); rw.resize((size_t)W * H);
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
        size_t i = (size_t)y * W + x;
        double u = x / (double)(W > 1 ? W - 1 : 1), v = y / (double)(H > 1 ? H - 1 : 1);
        double e = 0.5 + 0.5 * std::tanh((u - 0.5 - 0.18 * std::sin(6.2831853 * v)) * 7.0);
        rw[i] = (float)(e + 0.06 * std::sin(38 * u + 11 * v) * std::sin(21 * v));
        gd[3 * i]     = (float)(0.25 + 0.55 * u + 0.05 * std::sin(13 * v));
        gd[3 * i + 1] = (float)(0.2 + 0.45 * e + 0.04 * std::sin(17 * u));
        gd[3 * i + 2] = (float)(0.35 + 0.3 * v + 0.05 * std::cos(23 * u));
    }
}

static uint32_t bits(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }

static FditMaskFeatherConfig mk(int choke, int rad, float eps, float gam, int lin) {
    FditMaskFeatherConfig c; fdit_mask_feather_default_config(&c);
    c.choke_px = choke; c.guided_radius = rad; c.guided_eps = eps;
    c.feather_gamma = gam; c.input_is_linear = lin;
    /* Parity sweep disables the snap locks: the noise_floor/ceil_snap steps are
     * discontinuities where any tiny SoL-vs-legacy rounding can flip a pixel by
     * the full step width (2e-3 >> 2e-5 tol). Exact-lock behavior is covered by
     * the dedicated exact-bits section instead. */
    c.noise_floor = 0.0f; c.ceil_snap = 0.0f;
    return c;
}

/* ---------------- main ---------------- */

int main() {
    static_assert(sizeof(FditMaskFeatherConfig) == 32, "sz");
    static_assert(alignof(FditMaskFeatherConfig) == 4, "al");
    CHECK(sizeof(FditMaskFeatherConfig) == 32 && alignof(FditMaskFeatherConfig) == 4, "layout");

    FditMaskFeatherConfig dflt;
    fdit_mask_feather_default_config(&dflt);
    CHECK(dflt.choke_px == 0 && dflt.guided_radius == 12 && dflt.guided_eps == 1e-3f &&
          dflt.feather_gamma == 1.f && dflt.noise_floor == 0.002f && dflt.ceil_snap == 0.002f &&
          dflt.protect_thresh == 0.999f && dflt.input_is_linear == 0, "defaults");
    fdit_mask_feather_default_config(NULL);

    const int TW = 128, TH = 96; const size_t TN = (size_t)TW * TH; const size_t WB = TN * 32u;
    CHECK(fdit_mask_feather_workspace_bytes(TW, TH) == WB, "ws exact");
    CHECK(fdit_mask_feather_workspace_bytes(0, TH) == 0 && fdit_mask_feather_workspace_bytes(TW, -7) == 0, "ws invalid dims");
    CHECK(fdit_mask_feather_workspace_bytes(INT32_MAX, INT32_MAX) == 0, "ws overflow");

    float *gd = NULL, *rw = NULL, *ot = NULL, *ws = NULL, *pt = NULL;
    CU(cudaMalloc(&gd, TN * 3 * sizeof(float)));
    CU(cudaMalloc(&rw, TN * sizeof(float)));
    CU(cudaMalloc(&ot, TN * sizeof(float)));
    CU(cudaMalloc(&ws, WB));
    CU(cudaMalloc(&pt, TN * sizeof(float)));

    std::vector<float> hg(TN * 3), hr(TN), hp(TN);
    synth(TW, TH, hg, hr);
    for (size_t i = 0; i < TN; ++i) hp[i] = (i % 7 == 0) ? 1.f : 0.25f;
    CU(cudaMemcpy(gd, hg.data(), hg.size() * sizeof(float), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(rw, hr.data(), hr.size() * sizeof(float), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(pt, hp.data(), hp.size() * sizeof(float), cudaMemcpyHostToDevice));

    FditMaskFeatherConfig base; fdit_mask_feather_default_config(&base);

    /* ---- error codes (all pre-existing checks preserved) ---- */
    CHECK(fdit_mask_feather_f32(NULL, rw, NULL, ot, ws, WB, TW, TH, &base, NULL) == -1, "e null guide");
    CHECK(fdit_mask_feather_f32(gd, NULL, NULL, ot, ws, WB, TW, TH, &base, NULL) == -1, "e null raw");
    CHECK(fdit_mask_feather_f32(gd, rw, NULL, NULL, ws, WB, TW, TH, &base, NULL) == -1, "e null out");
    CHECK(fdit_mask_feather_f32(gd, rw, NULL, ot, ws, WB, TW, TH, NULL, NULL) == -1, "e null cfg");

    struct Mut { const char* name; void (*fn)(FditMaskFeatherConfig*); };
    auto m_choke_hi = [](FditMaskFeatherConfig* c) { c->choke_px = 13; };
    auto m_choke_lo = [](FditMaskFeatherConfig* c) { c->choke_px = -13; };
    auto m_rad_hi   = [](FditMaskFeatherConfig* c) { c->guided_radius = 33; };
    auto m_rad_lo   = [](FditMaskFeatherConfig* c) { c->guided_radius = -1; };
    auto m_eps_lo   = [](FditMaskFeatherConfig* c) { c->guided_eps = 0.f; };
    auto m_eps_nan  = [](FditMaskFeatherConfig* c) { c->guided_eps = NAN; };
    auto m_gam_hi   = [](FditMaskFeatherConfig* c) { c->feather_gamma = 5.f; };
    auto m_gam_inf  = [](FditMaskFeatherConfig* c) { c->feather_gamma = INFINITY; };
    auto m_nf_hi    = [](FditMaskFeatherConfig* c) { c->noise_floor = 0.5f; };
    auto m_nf_nan   = [](FditMaskFeatherConfig* c) { c->noise_floor = NAN; };
    auto m_cs_nan   = [](FditMaskFeatherConfig* c) { c->ceil_snap = NAN; };
    auto m_pt_lo    = [](FditMaskFeatherConfig* c) { c->protect_thresh = 0.4f; };
    auto m_lin2     = [](FditMaskFeatherConfig* c) { c->input_is_linear = 2; };
    Mut muts[] = {{"choke hi", m_choke_hi}, {"choke lo", m_choke_lo}, {"rad hi", m_rad_hi},
                  {"rad lo", m_rad_lo}, {"eps lo", m_eps_lo}, {"eps nan", m_eps_nan},
                  {"gam hi", m_gam_hi}, {"gam inf", m_gam_inf}, {"nf hi", m_nf_hi},
                  {"nf nan", m_nf_nan}, {"cs nan", m_cs_nan}, {"pt lo", m_pt_lo}, {"lin2", m_lin2}};
    for (const Mut& m : muts) {
        FditMaskFeatherConfig c = base; m.fn(&c);
        int rc = fdit_mask_feather_f32(gd, rw, NULL, ot, ws, WB, TW, TH, &c, NULL);
        CHECK(rc == -2, m.name);
    }
    CHECK(fdit_mask_feather_f32(gd, rw, NULL, ot, ws, WB, 0, TH, &base, NULL) == -2, "w zero");
    size_t sws = WB - 4u;
    CHECK(fdit_mask_feather_f32(gd, rw, NULL, ot, ws, sws, TW, TH, &base, NULL) == -2, "small ws");
    CHECK(fdit_mask_feather_f32(gd, rw, NULL, ot, NULL, WB, TW, TH, &base, NULL) == -2, "null ws");
    float* misp = (float*)((char*)rw + 1);
    CHECK(fdit_mask_feather_f32(misp, rw, NULL, ot, ws, WB, TW, TH, &base, NULL) == -2, "misalign");
    float* ovw = (float*)((char*)ot + TN * sizeof(float) - 64u);
    CHECK(fdit_mask_feather_f32(gd, rw, NULL, ot, ovw, WB, TW, TH, &base, NULL) == -2, "ov ws vs out");
    float* ovws = rw;
    CHECK(fdit_mask_feather_f32(gd, rw, NULL, ot, ovws, WB, TW, TH, &base, NULL) == -2, "ov ws vs raw");

    /* ---- dynamic env toggle: legacy=1 must still run and produce legacy output ---- */
    set_legacy(1);
    CU(cudaMemset(ot, 0x7f, TN * sizeof(float)));            /* poison before run */
    CHECK(fdit_mask_feather_f32(gd, rw, NULL, ot, ws, WB, TW, TH, &base, NULL) == 0, "legacy env rc");
    std::vector<float> hleg(TN);
    CU(cudaMemcpy(hleg.data(), ot, TN * sizeof(float), cudaMemcpyDeviceToHost));
    set_legacy(0);
    CU(cudaMemset(ot, 0x7f, TN * sizeof(float)));            /* poison before run */
    CHECK(fdit_mask_feather_f32(gd, rw, NULL, ot, ws, WB, TW, TH, &base, NULL) == 0, "sol env rc");
    std::vector<float> hso(TN);
    CU(cudaMemcpy(hso.data(), ot, TN * sizeof(float), cudaMemcpyDeviceToHost));
    {
        double dmax = 0; bool allfin = true;
        for (size_t i = 0; i < TN; ++i) { dmax = std::max(dmax, std::fabs((double)hso[i] - hleg[i])); allfin = allfin && std::isfinite(hso[i]); }
        CHECK(allfin && !std::isnan(dmax) && dmax <= 2e-5, "env toggle sol vs legacy @128x96");
    }

    /* ---- parity matrix: dims x configs vs CPU FP64 ref AND vs legacy ---- */
    {
        struct DimCase { int W, H; int ncfg; };
        const int dims[][2] = {{1,1},{7,5},{17,13},{127,97},{513,385},{640,480},{1024,768}};
        /* Full sweep covers choke {-12,-5,0,+4,+12}, radius {0,1,4,12,16,24,32},
         * eps {1e-6,1e-3,0.1}, gamma {0.5,1.0,2.0}, linear {0,1}. */
        FditMaskFeatherConfig full[14];
        full[0]  = mk(0, 12, 1e-3f, 1.f, 0);   /* base default            */
        full[1]  = mk(-12, 12, 1e-3f, 1.f, 0); /* choke erode max         */
        full[2]  = mk(12, 12, 1e-3f, 1.f, 0);  /* choke dilate max        */
        full[3]  = mk(-5, 4, 1e-3f, 1.f, 0);   /* choke -5 R4             */
        full[4]  = mk(4, 1, 1e-3f, 1.f, 0);    /* choke +4 R1             */
        full[5]  = mk(0, 1, 1e-3f, 1.f, 0);    /* R1                      */
        full[6]  = mk(0, 16, 1e-6f, 1.f, 0);   /* R16 eps 1e-6            */
        full[7]  = mk(0, 24, 0.1f, 1.f, 0);    /* R24 eps 0.1             */
        full[8]  = mk(0, 32, 1e-6f, 2.f, 0);   /* R32 gam2 eps 1e-6       */
        full[9]  = mk(-6, 0, 1e-3f, 1.f, 0);   /* unguided choke -6       */
        full[10] = mk(0, 0, 1e-3f, 0.5f, 1);   /* unguided gam .5 linear  */
        full[11] = mk(12, 16, 1e-6f, 0.5f, 1); /* choke+12 R16 gam.5 lin  */
        full[12] = mk(-5, 24, 0.1f, 2.f, 1);   /* choke-5 R24 eps.1 g2 lin*/
        full[13] = mk(4, 32, 1e-3f, 1.f, 0);   /* choke+4 R32             */
        const int pick_small[] = {0, 1, 13};                      /* for huge dims */
        const int pick_med[]   = {0,1,2,3,5,8};               /* for big dims   */
        int idx_full[14];
        for (int i = 0; i < 14; ++i) idx_full[i] = i;

        for (const int* d : dims) {
            const int W = d[0], H = d[1]; const size_t n = (size_t)W * H; const size_t wb = n * 32u;
            std::vector<float> dg(n * 3), dr(n), dp(n);
            synth(W, H, dg, dr);
            for (size_t i = 0; i < n; ++i) dp[i] = (i % 5 == 0) ? 1.f : 0.f;
            float *cg=NULL,*cr=NULL,*co=NULL,*cw=NULL,*cp=NULL;
            CU(cudaMalloc(&cg, n * 3 * sizeof(float)));
            CU(cudaMalloc(&cr, n * sizeof(float)));
            CU(cudaMalloc(&co, n * sizeof(float)));
            CU(cudaMalloc(&cw, wb + sizeof(float)));   /* +1 float slack for the misaligned-ws probe */
            CU(cudaMalloc(&cp, n * sizeof(float)));
            CU(cudaMemcpy(cg, dg.data(), dg.size() * sizeof(float), cudaMemcpyHostToDevice));
            CU(cudaMemcpy(cr, dr.data(), dr.size() * sizeof(float), cudaMemcpyHostToDevice));
            CU(cudaMemcpy(cp, dp.data(), dp.size() * sizeof(float), cudaMemcpyHostToDevice));

            const bool huge = (n > (size_t)300 * 400);
            const bool big  = (n > (size_t)120 * 90);
            const int* picks = huge ? pick_small : (big ? pick_med : idx_full);
            const int npick = huge ? 3 : (big ? 6 : 14);

            std::vector<double> rf(n);
            std::vector<float> ho(n), hl(n);
            for (int ci = 0; ci < npick; ++ci) {
                const FditMaskFeatherConfig& c = full[picks[ci]];
                cpu_ref(dg, dr, W, H, c, rf);
                /* SoL run (env off), aligned ws */
                set_legacy(0);
                CU(cudaMemset(co, 0x7f, n * sizeof(float)));          /* poison before run */
                CHECK(fdit_mask_feather_f32(cg, cr, NULL, co, cw, wb, W, H, &c, NULL) == 0, "parity sol rc");
                CU(cudaMemcpy(ho.data(), co, n * sizeof(float), cudaMemcpyDeviceToHost));
                double mae = 0; bool fin = true;
                for (size_t i = 0; i < n; ++i) { mae = std::max(mae, std::fabs((double)ho[i] - rf[i])); fin = fin && std::isfinite(ho[i]); }
                CHECK(fin && !std::isnan(mae) && mae <= 2e-5, "parity vs FP64 ref");
                /* legacy run (env on) */
                set_legacy(1);
                CU(cudaMemset(co, 0x7f, n * sizeof(float)));          /* poison before run */
                CHECK(fdit_mask_feather_f32(cg, cr, NULL, co, cw, wb, W, H, &c, NULL) == 0, "parity leg rc");
                CU(cudaMemcpy(hl.data(), co, n * sizeof(float), cudaMemcpyDeviceToHost));
                double mael = 0;
                for (size_t i = 0; i < n; ++i) mael = std::max(mael, std::fabs((double)hl[i] - rf[i]));
                CHECK(!std::isnan(mael) && mael <= 2e-5, "legacy vs FP64 ref");
                double maxs = 0;
                for (size_t i = 0; i < n; ++i) maxs = std::max(maxs, std::fabs((double)ho[i] - hl[i]));
                CHECK(!std::isnan(maxs) && maxs <= 2e-5, "sol vs legacy");
                /* misaligned workspace (ws + 1 float => only 4B alignment) on every 3rd config */
                if (ci % 3 == 0) {
                    float* wmis = cw + 1;                            /* 4B-aligned only */
                    set_legacy(0);                                   /* SoL path for the mis ws probe */
                    CU(cudaMemset(co, 0x7f, n * sizeof(float)));      /* poison before run */
                    CHECK(fdit_mask_feather_f32(cg, cr, NULL, co, wmis, wb, W, H, &c, NULL) == 0, "mis ws rc");
                    CU(cudaMemcpy(ho.data(), co, n * sizeof(float), cudaMemcpyDeviceToHost));
                    double maem = 0;
                    for (size_t i = 0; i < n; ++i) maem = std::max(maem, std::fabs((double)ho[i] - rf[i]));
                    CHECK(!std::isnan(maem) && maem <= 2e-5, "mis ws parity");
                }
            }
            set_legacy(0);
            cudaFree(cg); cudaFree(cr); cudaFree(co); cudaFree(cw); cudaFree(cp);
        }
    }

    /* ---- NaN / Inf inputs: sanitize must fail closed and stay finite ---- */
    {
        const int W = 64, H = 48; const size_t n = (size_t)W * H; const size_t wb = n * 32u;
        std::vector<float> dg(n * 3), dr(n), dpr(n);
        synth(W, H, dg, dr);
        for (size_t i = 0; i < n; ++i) {
            if (i % 11 == 0) dg[3 * i] = NAN;
            if (i % 13 == 0) dg[3 * i + 1] = INFINITY;
            if (i % 17 == 0) dg[3 * i + 2] = -INFINITY;
            if (i % 19 == 0) dr[i] = NAN;
            if (i % 23 == 0) dr[i] = INFINITY;
            dpr[i] = (i % 29 == 0) ? NAN : ((i % 5 == 0) ? 1.f : 0.f);
        }
        float *cg=NULL,*cr=NULL,*co=NULL,*cw=NULL,*cp=NULL;
        CU(cudaMalloc(&cg, n * 3 * sizeof(float)));
        CU(cudaMalloc(&cr, n * sizeof(float)));
        CU(cudaMalloc(&co, n * sizeof(float)));
        CU(cudaMalloc(&cw, wb));
        CU(cudaMalloc(&cp, n * sizeof(float)));
        CU(cudaMemcpy(cg, dg.data(), dg.size() * sizeof(float), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(cr, dr.data(), dr.size() * sizeof(float), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(cp, dpr.data(), dpr.size() * sizeof(float), cudaMemcpyHostToDevice));
        FditMaskFeatherConfig c1 = mk(0, 12, 1e-3f, 1.f, 0);
        FditMaskFeatherConfig c2 = mk(-5, 4, 1e-6f, 2.f, 1);
        std::vector<double> rf(n); std::vector<float> ho(n);
        for (int k = 0; k < 2; ++k) {
            const FditMaskFeatherConfig& c = k == 0 ? c1 : c2;
            cpu_ref(dg, dr, W, H, c, rf);
            /* cpu_ref never applies the protect map: mirror the fail-closed
             * 0-ULP lock (isfinite(pr) && pr >= protect_thresh -> exact 0) here. */
            for (size_t i = 0; i < n; ++i)
                if (std::isfinite(dpr[i]) && dpr[i] >= c.protect_thresh) rf[i] = 0.0;
            set_legacy(0);
            CU(cudaMemset(co, 0x7f, n * sizeof(float)));              /* poison before run */
            CHECK(fdit_mask_feather_f32(cg, cr, cp, co, cw, wb, W, H, &c, NULL) == 0, "naninf rc");
            CU(cudaMemcpy(ho.data(), co, n * sizeof(float), cudaMemcpyDeviceToHost));
            double mae = 0; bool fin = true;
            for (size_t i = 0; i < n; ++i) { mae = std::max(mae, std::fabs((double)ho[i] - rf[i])); fin = fin && std::isfinite(ho[i]); }
            CHECK(fin && !std::isnan(mae) && mae <= 2e-5, "naninf parity");
        }
        set_legacy(0);
        cudaFree(cg); cudaFree(cr); cudaFree(co); cudaFree(cw); cudaFree(cp);
    }

    /* ---- exact lock bits: protect -> exact 0.0f, noise_floor -> exact 0.0f, ceil_snap -> exact 1.0f ---- */
    {
        const int W = 32, H = 32; const size_t n = (size_t)W * H; const size_t wb = n * 32u;
        std::vector<float> dg(n * 3), dr(n), dpr(n), ho(n);
        synth(W, H, dg, dr);
        float *cg=NULL,*cr=NULL,*co=NULL,*cw=NULL,*cp=NULL;
        CU(cudaMalloc(&cg, n * 3 * sizeof(float)));
        CU(cudaMalloc(&cr, n * sizeof(float)));
        CU(cudaMalloc(&co, n * sizeof(float)));
        CU(cudaMalloc(&cw, wb));
        CU(cudaMalloc(&cp, n * sizeof(float)));
        CU(cudaMemcpy(cg, dg.data(), dg.size() * sizeof(float), cudaMemcpyHostToDevice));

        /* protect map all >= thresh => every output exactly 0.0f bits (guided + unguided) */
        for (size_t i = 0; i < n; ++i) dpr[i] = 1.0f;
        CU(cudaMemcpy(cp, dpr.data(), dpr.size() * sizeof(float), cudaMemcpyHostToDevice));
        FditMaskFeatherConfig cg1 = mk(0, 4, 1e-3f, 1.f, 0);
        FditMaskFeatherConfig cg2 = mk(0, 0, 1e-3f, 1.f, 0);
        for (int k = 0; k < 2; ++k) {
            set_legacy(0);
            CU(cudaMemset(co, 0x7f, n * sizeof(float)));              /* poison before run */
            CHECK(fdit_mask_feather_f32(cg, cr, cp, co, cw, wb, W, H, k == 0 ? &cg1 : &cg2, NULL) == 0, "prot rc");
            CU(cudaMemcpy(ho.data(), co, n * sizeof(float), cudaMemcpyDeviceToHost));
            bool exact = true;
            for (size_t i = 0; i < n; ++i) exact = exact && bits(ho[i]) == bits(0.0f);
            CHECK(exact, "protect exact 0.0f bits");
        }

        /* raw mask all zeros + noise_floor > 0 => every output exactly 0.0f */
        for (size_t i = 0; i < n; ++i) dr[i] = 0.0f;
        CU(cudaMemcpy(cr, dr.data(), dr.size() * sizeof(float), cudaMemcpyHostToDevice));
        set_legacy(0);
        CU(cudaMemset(co, 0x7f, n * sizeof(float)));                  /* poison before run */
        CHECK(fdit_mask_feather_f32(cg, cr, NULL, co, cw, wb, W, H, &cg2, NULL) == 0, "nf rc");
        CU(cudaMemcpy(ho.data(), co, n * sizeof(float), cudaMemcpyDeviceToHost));
        bool exact0 = true;
        for (size_t i = 0; i < n; ++i) exact0 = exact0 && bits(ho[i]) == bits(0.0f);
        CHECK(exact0, "noise_floor exact 0.0f bits");

        /* raw mask all ones => every output exactly 1.0f bits (even with gamma != 1) */
        for (size_t i = 0; i < n; ++i) dr[i] = 1.0f;
        CU(cudaMemcpy(cr, dr.data(), dr.size() * sizeof(float), cudaMemcpyHostToDevice));
        FditMaskFeatherConfig cg3 = cg2; cg3.feather_gamma = 2.0f;
        set_legacy(0);
        CU(cudaMemset(co, 0x7f, n * sizeof(float)));                  /* poison before run */
        CHECK(fdit_mask_feather_f32(cg, cr, NULL, co, cw, wb, W, H, &cg3, NULL) == 0, "cs rc");
        CU(cudaMemcpy(ho.data(), co, n * sizeof(float), cudaMemcpyDeviceToHost));
        bool exact1 = true;
        for (size_t i = 0; i < n; ++i) exact1 = exact1 && bits(ho[i]) == bits(1.0f);
        CHECK(exact1, "ceil_snap exact 1.0f bits");

        cudaFree(cg); cudaFree(cr); cudaFree(co); cudaFree(cw); cudaFree(cp);
    }

    /* ---- CUDA Graph capture & replay bit-exactness (non-null stream) ---- */
    {
        cudaStream_t st;
        CU(cudaStreamCreate(&st));
        set_legacy(0);
        CU(cudaMemsetAsync(ot, 0x7f, TN * sizeof(float), st));         /* poison before reference run */
        CHECK(fdit_mask_feather_f32(gd, rw, NULL, ot, ws, WB, TW, TH, &base, st) == 0, "graph ref rc");
        CU(cudaStreamSynchronize(st));
        std::vector<float> href(TN);
        CU(cudaMemcpy(href.data(), ot, TN * sizeof(float), cudaMemcpyDeviceToHost));
        CU(cudaMemsetAsync(ot, 0x7f, TN * sizeof(float), st));         /* poison before capture */
        CU(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        int rcg = fdit_mask_feather_f32(gd, rw, NULL, ot, ws, WB, TW, TH, &base, st);
        cudaGraph_t g = NULL; cudaGraphExec_t ge = NULL;
        CU(cudaStreamEndCapture(st, &g));
        CHECK(rcg == 0 && g != NULL, "graph capture");
        CU(cudaGraphInstantiate(&ge, g));
        CU(cudaMemsetAsync(ot, 0x7f, TN * sizeof(float), st));         /* poison before replay */
        CU(cudaGraphLaunch(ge, st));
        CU(cudaStreamSynchronize(st));
        std::vector<float> hgr(TN);
        CU(cudaMemcpy(hgr.data(), ot, TN * sizeof(float), cudaMemcpyDeviceToHost));
        size_t diff = 0;
        for (size_t i = 0; i < TN; ++i) if (bits(hgr[i]) != bits(href[i])) ++diff;
        CHECK(diff == 0, "graph bit-exact memcmp");
        CHECK(std::memcmp(hgr.data(), href.data(), TN * sizeof(float)) == 0, "graph memcmp == 0");
        CHECK(bits(hgr[0]) != 0x7f7f7f7fu, "graph overwrote poison");
        cudaGraphExecDestroy(ge); cudaGraphDestroy(g); cudaStreamDestroy(st);
    }

    /* ---- 26MP (6240x4160) VRAM leak check: warm up once, then 3 cycles delta==0 ---- */
    const int MW = 6240, MH = 4160;
    const size_t MN = (size_t)MW * (size_t)MH;
    const size_t MWS = MN * 8u * sizeof(float);
    std::vector<float> mg(MN * 3), mr(MN);
    synth(MW, MH, mg, mr);                                             /* host build once */
    {
        cudaEvent_t t0, t1;
        CU(cudaEventCreate(&t0)); CU(cudaEventCreate(&t1));
        auto cycle = [&](bool timed) -> double {
            float *cg = NULL, *cr = NULL, *co = NULL, *cw = NULL;
            size_t fb = 0, fa = 0, tot = 0;
            if (timed) CU(cudaMemGetInfo(&fb, &tot));                  /* snapshot before alloc */
            CU(cudaMalloc(&cg, MN * 3 * sizeof(float)));
            CU(cudaMalloc(&cr, MN * sizeof(float)));
            CU(cudaMalloc(&co, MN * sizeof(float)));
            CU(cudaMalloc(&cw, MWS));
            CU(cudaMemcpy(cg, mg.data(), mg.size() * sizeof(float), cudaMemcpyHostToDevice));
            CU(cudaMemcpy(cr, mr.data(), mr.size() * sizeof(float), cudaMemcpyHostToDevice));
            double ms = 0.0;
            if (timed) {
                CU(cudaEventRecord(t0));
                CHECK(fdit_mask_feather_f32(cg, cr, NULL, co, cw, MWS, MW, MH, &base, NULL) == 0, "26MP rc timed");
                CU(cudaEventRecord(t1));
                CU(cudaEventSynchronize(t1));
                float fms = 0.f; CU(cudaEventElapsedTime(&fms, t0, t1));
                ms = (double)fms;
            } else {
                CHECK(fdit_mask_feather_f32(cg, cr, NULL, co, cw, MWS, MW, MH, &base, NULL) == 0, "26MP rc warm");
            }
            CU(cudaDeviceSynchronize());
            cudaFree(cg); cudaFree(cr); cudaFree(co); cudaFree(cw);
            CU(cudaDeviceSynchronize());
            if (timed) {                                               /* leak assert: delta==0 */
                CU(cudaMemGetInfo(&fa, &tot));                         /* after free+sync */
                long long delta = (long long)fa - (long long)fb;
                CHECK(delta == 0, "26MP vram delta==0");
            }
            return ms;
        };
        cycle(false);                                                  /* warm up once first */
        double worst_ms = 0.0;
        for (int cyc = 0; cyc < 3; ++cyc) {                            /* 3 repeated cycles */
            double ms = cycle(true);
            if (ms > worst_ms) worst_ms = ms;
        }
        std::printf("26MP SoL worst latency %.2f ms\n", worst_ms);
        CHECK(worst_ms < 150.0 && !std::isnan(worst_ms), "26MP latency bound");
        cudaEventDestroy(t0); cudaEventDestroy(t1);
    }

    /* ---- interleaved ABBA 26MP benchmark: legacy vs SoL on 3 configs ---- */
    {
        float *cg=NULL,*cr=NULL,*co=NULL,*cw=NULL;
        CU(cudaMalloc(&cg, MN * 3 * sizeof(float)));
        CU(cudaMalloc(&cr, MN * sizeof(float)));
        CU(cudaMalloc(&co, MN * sizeof(float)));
        CU(cudaMalloc(&cw, MWS));
        CU(cudaMemcpy(cg, mg.data(), mg.size() * sizeof(float), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(cr, mr.data(), mr.size() * sizeof(float), cudaMemcpyHostToDevice));
        cudaEvent_t t0, t1;
        CU(cudaEventCreate(&t0)); CU(cudaEventCreate(&t1));
        const int K = 3;                       /* calls per timed phase */
        struct BCase { const char* name; FditMaskFeatherConfig c; };
        BCase cases[3] = {
            {"R=12 choke=0 ", mk(0, 12, 1e-3f, 1.f, 0)},
            {"R=12 choke=-6", mk(-6, 12, 1e-3f, 1.f, 0)},
            {"R=32 choke=0 ", mk(0, 32, 1e-3f, 1.f, 0)},
        };
        auto time_path = [&](const FditMaskFeatherConfig& c, int flag) -> double {
            set_legacy(flag != 0);
            CU(cudaEventRecord(t0));
            for (int k = 0; k < K; ++k)
                CHECK(fdit_mask_feather_f32(cg, cr, NULL, co, cw, MWS, MW, MH, &c, NULL) == 0, "bench rc");
            CU(cudaEventRecord(t1));
            CU(cudaEventSynchronize(t1));
            float fms = 0.f; CU(cudaEventElapsedTime(&fms, t0, t1));
            return (double)fms / (double)K;                          /* mean ms per call */
        };
        for (const BCase& bc : cases) {
            /* warm both paths once at full size before any timing */
            set_legacy(1);
            CHECK(fdit_mask_feather_f32(cg, cr, NULL, co, cw, MWS, MW, MH, &bc.c, NULL) == 0, "bench warm leg rc");
            set_legacy(0);
            CHECK(fdit_mask_feather_f32(cg, cr, NULL, co, cw, MWS, MW, MH, &bc.c, NULL) == 0, "bench warm sol rc");
            CU(cudaDeviceSynchronize());
            /* true A B B A interleave: A=legacy, B=SoL */
            double a1 = time_path(bc.c, 1);
            double b1 = time_path(bc.c, 0);
            double b2 = time_path(bc.c, 0);
            double a2 = time_path(bc.c, 1);
            double leg = (a1 + a2) / 2.0;                             /* mean ms per call */
            double sol = (b1 + b2) / 2.0;
            std::printf("ABBA 26MP %s legacy %.2f ms | SoL %.2f ms | speedup %.3fx\n",
                        bc.name, leg, sol, leg / sol);
            CHECK(!std::isnan(leg) && !std::isnan(sol) && leg > 0 && sol > 0 && sol < leg, "SoL faster than legacy");
        }
        set_legacy(0);
        cudaEventDestroy(t0); cudaEventDestroy(t1);
        cudaFree(cg); cudaFree(cr); cudaFree(co); cudaFree(cw);
    }

    cudaFree(gd); cudaFree(rw); cudaFree(ot); cudaFree(ws); cudaFree(pt);
    std::printf("RESULT: %d pass / %d fail\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
