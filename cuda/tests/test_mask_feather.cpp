/* FD-W18d standalone test: fdit_mask_feather parity, error codes, locks,
 * sanitization, CUDA Graph bit-exactness, 26MP latency + VRAM leak check. */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>

#include "fdit_mask_feather.h"

static int g_fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::printf("FAIL %s @%d\n", msg, __LINE__); ++g_fail; } } while (0)
#define CU(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    std::printf("CUDA %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e)); ++g_fail; } } while (0)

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
        double u = x / (double)(W - 1), v = y / (double)(H - 1);
        double e = 0.5 + 0.5 * std::tanh((u - 0.5 - 0.18 * std::sin(6.2831853 * v)) * 7.0);
        rw[i] = (float)(e + 0.06 * std::sin(38 * u + 11 * v) * std::sin(21 * v));
        gd[3 * i]     = (float)(0.25 + 0.55 * u + 0.05 * std::sin(13 * v));
        gd[3 * i + 1] = (float)(0.2 + 0.45 * e + 0.04 * std::sin(17 * u));
        gd[3 * i + 2] = (float)(0.35 + 0.3 * v + 0.05 * std::cos(23 * u));
    }
}

static uint32_t bits(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }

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
    float* ovws = rw;   /* workspace aliasing the raw input plane -> overlap reject */
    CHECK(fdit_mask_feather_f32(gd, rw, NULL, ot, ovws, WB, TW, TH, &base, NULL) == -2, "ov ws vs raw");

    std::vector<float> ho(TN); std::vector<double> rf;
    auto par = [&](const FditMaskFeatherConfig& c) {
        CU(cudaMemset(ot, 0x7f, TN * sizeof(float)));            /* poison before run */
        int rc = fdit_mask_feather_f32(gd, rw, NULL, ot, ws, WB, TW, TH, &c, NULL);
        CHECK(rc == 0, "parity rc");
        CU(cudaMemcpy(ho.data(), ot, TN * sizeof(float), cudaMemcpyDeviceToHost));
        cpu_ref(hg, hr, TW, TH, c, rf);
        float mae = 0.f;
        for (size_t i = 0; i < TN; ++i) mae = std::max(mae, std::fabs(ho[i] - (float)rf[i]));
        CHECK(mae <= 2e-5f && !std::isnan(mae), "parity tol");
    };
    par(base);
    FditMaskFeatherConfig c2 = base; c2.choke_px = -3; par(c2);
    FditMaskFeatherConfig c3 = base; c3.choke_px = 3; c3.feather_gamma = 1.4f; par(c3);

    /* ---- protect map: fail-closed exact-0 lock on high-protect pixels ---- */
    {
        std::vector<float> hprot(TN), ho_np(TN), ho_p(TN);
        for (size_t i = 0; i < TN; ++i) hprot[i] = (i % 5 == 0) ? 1.0f : 0.0f;
        CU(cudaMemcpy(pt, hprot.data(), hprot.size() * sizeof(float), cudaMemcpyHostToDevice));
        FditMaskFeatherConfig cg = base; cg.guided_radius = 0;   /* direct path for bit checks */
        CU(cudaMemset(ot, 0x7f, TN * sizeof(float)));            /* poison before run */
        CHECK(fdit_mask_feather_f32(gd, rw, NULL, ot, ws, WB, TW, TH, &cg, NULL) == 0, "prot rc np");
        CU(cudaMemcpy(ho_np.data(), ot, TN * sizeof(float), cudaMemcpyDeviceToHost));
        CU(cudaMemset(ot, 0x7f, TN * sizeof(float)));            /* poison before run */
        CHECK(fdit_mask_feather_f32(gd, rw, pt, ot, ws, WB, TW, TH, &cg, NULL) == 0, "prot rc p");
        CU(cudaMemcpy(ho_p.data(), ot, TN * sizeof(float), cudaMemcpyDeviceToHost));
        size_t locked = 0;
        for (size_t i = 0; i < TN; ++i) {
            if (std::isfinite((double)hprot[i]) && (double)hprot[i] >= (double)base.protect_thresh) {
                CHECK(bits(ho_p[i]) == 0u && !std::isnan(ho_p[i]), "protect exact zero bits");
                ++locked;
            } else {
                CHECK(bits(ho_p[i]) == bits(ho_np[i]), "protect passthrough bits");
            }
        }
        CHECK(locked > 0 && locked < TN, "protect coverage");
    }

    /* ---- NaN/Inf sanitization: non-finite inputs become exact finite results ---- */
    {
        std::vector<float> ng(TN * 3), nr(TN), no(TN);
        std::vector<double> rfn;
        ng = hg; nr = hr;
        for (size_t i = 0; i < TN; i += 13) nr[i] = NAN;
        for (size_t i = 3; i < TN * 3; i += 29) ng[i] = INFINITY;
        ng[5] = NAN; nr[7] = -INFINITY;
        float *dg = NULL, *dr = NULL;
        CU(cudaMalloc(&dg, ng.size() * sizeof(float)));
        CU(cudaMalloc(&dr, nr.size() * sizeof(float)));
        CU(cudaMemcpy(dg, ng.data(), ng.size() * sizeof(float), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(dr, nr.data(), nr.size() * sizeof(float), cudaMemcpyHostToDevice));
        FditMaskFeatherConfig cn = base; cn.guided_radius = 0;   /* exact-zero-bit probe below */
        CU(cudaMemset(ot, 0x7f, TN * sizeof(float)));            /* poison before run */
        CHECK(fdit_mask_feather_f32(dg, dr, NULL, ot, ws, WB, TW, TH, &cn, NULL) == 0, "nan rc");
        CU(cudaMemcpy(no.data(), ot, TN * sizeof(float), cudaMemcpyDeviceToHost));
        cpu_ref(ng, nr, TW, TH, cn, rfn);
        bool ok = true;
        for (size_t i = 0; i < TN; ++i) {
            if (!std::isfinite(no[i])) ok = false;
            if (std::fabs((double)no[i] - rfn[i]) > 2e-5) ok = false;
        }
        CHECK(ok, "nan sanitize parity+finite");
        CHECK(bits(no[7]) == 0u && !std::isnan(no[7]), "nan raw -> exact 0 bits");
        cudaFree(dg); cudaFree(dr);
    }

    /* ---- CUDA Graph capture/replay bit-exactness ---- */
    {
        cudaStream_t st;
        CU(cudaStreamCreate(&st));
        CU(cudaMemset(ot, 0x7f, TN * sizeof(float)));            /* poison before reference run */
        CHECK(fdit_mask_feather_f32(gd, rw, NULL, ot, ws, WB, TW, TH, &base, st) == 0, "graph ref rc");
        CU(cudaStreamSynchronize(st));
        std::vector<float> href(TN);
        CU(cudaMemcpy(href.data(), ot, TN * sizeof(float), cudaMemcpyDeviceToHost));
        CU(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        int rcg = fdit_mask_feather_f32(gd, rw, NULL, ot, ws, WB, TW, TH, &base, st);
        cudaGraph_t g = NULL; cudaGraphExec_t ge = NULL;
        CU(cudaStreamEndCapture(st, &g));
        CHECK(rcg == 0 && g != NULL, "graph capture");
        CU(cudaGraphInstantiate(&ge, g));
        CU(cudaMemsetAsync(ot, 0x7f, TN * sizeof(float), st));   /* poison before replay */
        CU(cudaGraphLaunch(ge, st));
        CU(cudaStreamSynchronize(st));
        std::vector<float> hgr(TN);
        CU(cudaMemcpy(hgr.data(), ot, TN * sizeof(float), cudaMemcpyDeviceToHost));
        size_t diff = 0;
        for (size_t i = 0; i < TN; ++i) if (bits(hgr[i]) != bits(href[i])) ++diff;
        CHECK(diff == 0, "graph bit-exact");
        CHECK(bits(hgr[0]) != 0x7f7f7f7fu, "graph overwrote poison");
        cudaGraphExecDestroy(ge); cudaGraphDestroy(g); cudaStreamDestroy(st);
    }

    /* ---- 26MP latency + VRAM leak check (warm up once before asserting) ---- */
    {
        const int MW = 6080, MH = 4320;                          /* ~26.3 MP */
        const size_t MN = (size_t)MW * (size_t)MH;
        const size_t MWS = MN * 8u * sizeof(float);
        std::vector<float> mg(MN * 3), mr(MN);
        synth(MW, MH, mg, mr);                                   /* host build once */
        FditMaskFeatherConfig cb = base;                         /* guided R=12 default */
        cudaEvent_t t0, t1;
        CU(cudaEventCreate(&t0)); CU(cudaEventCreate(&t1));
        auto cycle = [&](bool timed) -> double {
            float *cg = NULL, *cr = NULL, *co = NULL, *cw = NULL;
            size_t fb = 0, fa = 0, tot = 0;
            if (timed) CU(cudaMemGetInfo(&fb, &tot));            /* snapshot before alloc */
            CU(cudaMalloc(&cg, MN * 3 * sizeof(float)));
            CU(cudaMalloc(&cr, MN * sizeof(float)));
            CU(cudaMalloc(&co, MN * sizeof(float)));
            CU(cudaMalloc(&cw, MWS));
            CU(cudaMemcpy(cg, mg.data(), mg.size() * sizeof(float), cudaMemcpyHostToDevice));
            CU(cudaMemcpy(cr, mr.data(), mr.size() * sizeof(float), cudaMemcpyHostToDevice));
            double ms = 0.0;
            if (timed) {
                CU(cudaEventRecord(t0));
                CHECK(fdit_mask_feather_f32(cg, cr, NULL, co, cw, MWS, MW, MH, &cb, NULL) == 0,
                      "26MP rc timed");
                CU(cudaEventRecord(t1));
                CU(cudaEventSynchronize(t1));
                float fms = 0.f; CU(cudaEventElapsedTime(&fms, t0, t1));
                ms = (double)fms;
            } else {
                CHECK(fdit_mask_feather_f32(cg, cr, NULL, co, cw, MWS, MW, MH, &cb, NULL) == 0,
                      "26MP rc warm");
            }
            CU(cudaDeviceSynchronize());
            cudaFree(cg); cudaFree(cr); cudaFree(co); cudaFree(cw);
            CU(cudaDeviceSynchronize());
            if (timed) {                                         /* leak assert: delta==0 */
                CU(cudaMemGetInfo(&fa, &tot));                   /* after free+sync */
                long long delta = (long long)fa - (long long)fb;
                CHECK(delta == 0, "26MP vram delta==0");
            }
            return ms;
        };
        cycle(false);                                            /* warm up once first */
        double worst_ms = 0.0;
        for (int cyc = 0; cyc < 3; ++cyc) {
            double ms = cycle(true);
            if (ms > worst_ms) worst_ms = ms;
        }
        std::printf("26MP worst latency %.2f ms\n", worst_ms);
        CHECK(worst_ms < 150.0 && !std::isnan(worst_ms), "26MP latency bound");
        cudaEventDestroy(t0); cudaEventDestroy(t1);
    }

    cudaFree(gd); cudaFree(rw); cudaFree(ot); cudaFree(ws); cudaFree(pt);
    std::printf(g_fail == 0 ? "PASS fdit_mask_feather\n" : "FAIL fdit_mask_feather\n");
    return g_fail == 0 ? 0 : 1;
}
