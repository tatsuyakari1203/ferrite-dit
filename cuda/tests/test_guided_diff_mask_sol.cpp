/* fdit_guided_diff_mask_sol.cpp — Wave FD-W30k standalone verification +
 * ABBA speed-of-light benchmark for the SoL default path of
 * fdit_guided_diff_mask_f32 against the VERBATIM legacy path selected by
 * FDIT_GUIDED_DIFF_MASK_LEGACY == "1" (checked on every call, never cached).
 *
 * Coverage: SoL vs LEGACY parity across shapes (1x1, 7x5, 17x31, 128x96,
 * 513x389, 1920x1024), guided_radius in {1,8,16,32}, dilate_radius in
 * {0,4,12}, linear {0,1}, env/prot combos, NaN/Inf fail-closed, identical
 * base==edit 0-bit-exact, CUDA-Graph replay bit-exact vs direct, 3-cycle
 * 0 B VRAM leak (warm-up first), and 26 MP (6240x4160) ABBA at r=16 & r=32.
 *
 * CUDA test hygiene: host vectors are NEVER passed to kernels directly
 * (always cudaMalloc + cudaMemcpyHostToDevice), every cudaMemcpy byte count
 * is multiplied by sizeof(T), device output buffers are poisoned
 * (cudaMemset 0xFF) before CUDA-Graph capture & replay and before every
 * parity run, cudaMemGetInfo deltas are asserted only after a warm-up cycle
 * across 3 repeated cycles, and NaN checks use std::isnan with uint32_t bit
 * comparison (never `x != NAN`).
 */

#include "fdit_guided_diff_mask.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (cond) { ++g_pass; } \
    else { ++g_fail; std::printf("FAIL: %s (line %d)\n", (msg), __LINE__); } \
} while (0)

static int report() { std::printf("guided_diff_mask_sol: %d passed, %d failed\n", g_pass, g_fail); return g_fail == 0 ? 0 : 1; }

/* ---- legacy toggle helper (the API reads getenv on EVERY call) ---- */
static void set_legacy(bool on) {
#ifdef _WIN32
    _putenv_s("FDIT_GUIDED_DIFF_MASK_LEGACY", on ? "1" : "0");
#else
    ::setenv("FDIT_GUIDED_DIFF_MASK_LEGACY", on ? "1" : "0", 1);
#endif
}

/* ---- FP64 reference mirroring the documented pipeline exactly ---- */
struct RefCfg { double de_low, de_high, guided_eps, noise_floor, protect_thresh; int gr, dr; };

static double ref_srgb(double c) {
    return (c <= 0.04045) ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4);
}

static void ref_oklab(double r, double g, double b, double& L, double& A, double& B) {
    static const double M1[3][3] = { /* 10-digit Ottosson M1: mirrors device constants */
        {0.4122214708, 0.5363325363, 0.0514459929},
        {0.2119034982, 0.6806995451, 0.1073969566},
        {0.0883024619, 0.2817188376, 0.6299787005},
    };
    static const double M2[3][3] = {
        {0.2104542553, 0.7936177850, -0.0040720468},
        {1.9779984951, -2.4285922050, 0.4505937099},
        {0.0259040371, 0.7827717662, -0.8086757660},
    };
    double l = M1[0][0]*r + M1[0][1]*g + M1[0][2]*b;
    double m = M1[1][0]*r + M1[1][1]*g + M1[1][2]*b;
    double s = M1[2][0]*r + M1[2][1]*g + M1[2][2]*b;
    double lc = cbrt(l), mc = cbrt(m), sc = cbrt(s);
    L = M2[0][0]*lc + M2[0][1]*mc + M2[0][2]*sc;
    A = M2[1][0]*lc + M2[1][1]*mc + M2[1][2]*sc;
    B = M2[2][0]*lc + M2[2][1]*mc + M2[2][2]*sc;
}

static double ref_clamp01(double x) { return x < 0 ? 0 : (x > 1 ? 1 : x); }

static void ref_box(const std::vector<double>& src, std::vector<double>& dst, int W, int H, int r) {
    dst.resize(static_cast<size_t>(W) * H);
    std::vector<double> tmp(static_cast<size_t>(W) * H);
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
        int x0 = std::max(0, x - r), x1 = std::min(W - 1, x + r);
        double s = 0; for (int j = x0; j <= x1; ++j) s += src[y * W + j];
        tmp[y * W + x] = s / (x1 - x0 + 1);
    }
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
        int y0 = std::max(0, y - r), y1 = std::min(H - 1, y + r);
        double s = 0; for (int j = y0; j <= y1; ++j) s += tmp[j * W + x];
        dst[y * W + x] = s / (y1 - y0 + 1);
    }
}

static void ref_dilate(const std::vector<double>& I, std::vector<double>& p, int W, int H, int r) {
    std::vector<double> hp(W * H);
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
        double cur = I[y * W + x], best = 0;
        for (int k = -r; k <= r; ++k) {
            int xx = std::min(W - 1, std::max(0, x + k));
            double d = (I[y * W + xx] - cur) / 0.08;
            best = std::max(best, p[y * W + xx] * exp(-(d * d)));
        }
        hp[y * W + x] = best;
    }
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
        double cur = I[y * W + x], best = 0;
        for (int k = -r; k <= r; ++k) {
            int yy = std::min(H - 1, std::max(0, y + k));
            double d = (I[yy * W + x] - cur) / 0.08;
            best = std::max(best, hp[yy * W + x] * exp(-(d * d)));
        }
        p[y * W + x] = best;
    }
}

static void cpu_reference(const std::vector<float>& base_hwc, const std::vector<float>& edit_hwc,
                          const std::vector<float>* env, const std::vector<float>* prot,
                          int W, int H, const FditGuidedDiffMaskConfig& cfg, RefCfg rc,
                          std::vector<float>& out) {
    const size_t n = static_cast<size_t>(W) * H;
    std::vector<double> I(n), p(n);
    for (size_t t = 0; t < n; ++t) {
        double br = base_hwc[t*3+0], bg = base_hwc[t*3+1], bb = base_hwc[t*3+2];
        double er = edit_hwc[t*3+0], eg = edit_hwc[t*3+1], eb = edit_hwc[t*3+2];
        if (!cfg.input_is_linear) { br=ref_srgb(br); bg=ref_srgb(bg); bb=ref_srgb(bb); er=ref_srgb(er); eg=ref_srgb(eg); eb=ref_srgb(eb); }
        double L1,A1,B1,L2,A2,B2; ref_oklab(br,bg,bb,L1,A1,B1); ref_oklab(er,eg,eb,L2,A2,B2);
        double dL=L1-L2,dA=A1-A2,dB=B1-B2; double de=sqrt(dL*dL+dA*dA+dB*dB);
        double tt=(de-rc.de_low)/(rc.de_high-rc.de_low); tt=ref_clamp01(tt);
        double v=tt*tt*(3-2*tt);
        if (env) v *= ref_clamp01((*env)[t]);
        I[t]=L1; p[t]=v;
    }
    if (rc.dr > 0) ref_dilate(I, p, W, H, rc.dr);

    std::vector<double> mI, mp, mII, mIp, a(n), b(n), ma, mb;
    ref_box(I, mI, W, H, rc.gr); ref_box(p, mp, W, H, rc.gr);
    { std::vector<double> II(n), Ip(n);
      for (size_t t=0;t<n;++t){II[t]=I[t]*I[t]; Ip[t]=I[t]*p[t];}
      ref_box(II,mII,W,H,rc.gr); ref_box(Ip,mIp,W,H,rc.gr); }
    for (size_t t=0;t<n;++t){
        double var=fmax(mII[t]-mI[t]*mI[t],0.0), cov=mIp[t]-mI[t]*mp[t];
        a[t]=cov/(var+rc.guided_eps); b[t]=mp[t]-a[t]*mI[t];
    }
    ref_box(a,ma,W,H,rc.gr); ref_box(b,mb,W,H,rc.gr);

    out.assign(n, 0.0f);
    for (size_t t=0;t<n;++t){
        double q=ref_clamp01(ma[t]*I[t]+mb[t]);
        if (env) q*=ref_clamp01((*env)[t]);
        if (prot){ double pw=ref_clamp01((*prot)[t]); q = (pw>=rc.protect_thresh)?0.0:q*(1.0-pw); }
        if (q<rc.noise_floor) q=0.0;
        out[t]=static_cast<float>(q);
    }
}

/* ---- deterministic synthetic input ---- */
static void make_inputs(int W, int H, std::vector<float>& base, std::vector<float>& edit,
                        std::vector<float>* env, std::vector<float>* prot) {
    const size_t n = static_cast<size_t>(W) * H;
    base.assign(n * 3, 0.f); edit.assign(n * 3, 0.f);
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
        const size_t t = static_cast<size_t>(y) * W + x;
        const bool hot = (x > W / 2 - 6 && x < W / 2 + 6 && y > H / 2 - 4 && y < H / 2 + 4); /* sharp patch */
        base[t*3+0] = float(x) / float(W > 1 ? W - 1 : 1);
        base[t*3+1] = float(y) / float(H > 1 ? H - 1 : 1);
        base[t*3+2] = hot ? 0.9f : 0.1f;
        edit[t*3+0] = float((x + 7) % (W > 1 ? W : 1)) / float(W > 1 ? W - 1 : 1);
        edit[t*3+1] = float(y) / float(H > 1 ? H - 1 : 1);
        edit[t*3+2] = hot ? 0.05f : 0.95f;
    }
    if (env) { env->assign(n, 0.f); for (size_t t = 0; t < n; ++t) (*env)[t] = float(0.5 + 0.5 * sin(t * 0.2) * cos((t % 97) * 0.15)); }
    if (prot) { prot->assign(n, 0.f); for (size_t t = 0; t < n; ++t) (*prot)[t] = ((t % 17) == 0) ? 1.0f : float((t % 5) / 5.0f); }
}

/* ---- run the API on one path; returns rc, fills out ---- */
static int run_api(int W, int H, const std::vector<float>& base, const std::vector<float>& edit,
                   const std::vector<float>* env, const std::vector<float>* prot,
                   const FditGuidedDiffMaskConfig& cfg, bool legacy, std::vector<float>& out) {
    const size_t n = static_cast<size_t>(W) * H;
    const size_t ws_bytes = fdit_guided_diff_mask_workspace_bytes(W, H);
    float *d_b=nullptr,*d_e=nullptr,*d_v=nullptr,*d_p=nullptr,*d_o=nullptr,*d_w=nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&d_b), sizeof(float)*base.size()) != cudaSuccess) return -100;
    cudaMemcpy(d_b, base.data(), sizeof(float)*base.size(), cudaMemcpyHostToDevice);
    if (cudaMalloc(reinterpret_cast<void**>(&d_e), sizeof(float)*edit.size()) != cudaSuccess) { cudaFree(d_b); return -100; }
    cudaMemcpy(d_e, edit.data(), sizeof(float)*edit.size(), cudaMemcpyHostToDevice);
    if (env) { cudaMalloc(reinterpret_cast<void**>(&d_v), sizeof(float)*env->size()); cudaMemcpy(d_v, env->data(), sizeof(float)*env->size(), cudaMemcpyHostToDevice); }
    if (prot) { cudaMalloc(reinterpret_cast<void**>(&d_p), sizeof(float)*prot->size()); cudaMemcpy(d_p, prot->data(), sizeof(float)*prot->size(), cudaMemcpyHostToDevice); }
    cudaMalloc(reinterpret_cast<void**>(&d_o), sizeof(float)*n);
    cudaMemset(d_o, 0xFF, sizeof(float)*n); /* poison before every run */
    cudaMalloc(reinterpret_cast<void**>(&d_w), ws_bytes);
    set_legacy(legacy);
    const int rcv = fdit_guided_diff_mask_f32(d_b, d_e, d_v, d_p, d_o, d_w, ws_bytes, W, H, &cfg, nullptr);
    out.assign(n, 0.f);
    cudaMemcpy(out.data(), d_o, sizeof(float)*n, cudaMemcpyDeviceToHost);
    cudaFree(d_b); cudaFree(d_e); if (d_v) cudaFree(d_v); if (d_p) cudaFree(d_p); cudaFree(d_o); cudaFree(d_w);
    return rcv;
}

static double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0; for (size_t t = 0; t < a.size(); ++t) m = std::max(m, fabs(double(a[t]) - double(b[t])));
    return m;
}

/* SoL vs LEGACY parity (+ optional FP64 reference parity). */
static void parity_case(int W, int H, const FditGuidedDiffMaskConfig& cfg, bool with_ref, bool expect_diff) {
    std::vector<float> base, edit;
    make_inputs(W, H, base, edit, nullptr, nullptr);
    std::vector<float> sol, leg;
    CHECK(run_api(W, H, base, edit, nullptr, nullptr, cfg, false, sol) == 0, "sol rc");
    CHECK(run_api(W, H, base, edit, nullptr, nullptr, cfg, true, leg) == 0, "legacy rc");
    const double d_sl = max_abs_diff(sol, leg);
    CHECK(d_sl <= 5e-4, "SoL vs LEGACY parity <= 5e-4");
    if (expect_diff) CHECK(d_sl > 0.0, "toggle really switches paths (nonzero diff)");
    if (with_ref) {
        RefCfg rc{cfg.de_low,cfg.de_high,cfg.guided_eps,cfg.noise_floor,cfg.protect_thresh,cfg.guided_radius,cfg.dilate_radius};
        std::vector<float> ref;
        cpu_reference(base, edit, nullptr, nullptr, W, H, cfg, rc, ref);
        const double d_sr = max_abs_diff(sol, ref);
        CHECK(d_sr <= 1e-3, "SoL vs FP64 reference <= 1e-3");
    }
}

int main() {
    /* workspace contract sanity */
    CHECK(fdit_guided_diff_mask_workspace_bytes(128, 96) == size_t(128)*96*7*sizeof(float), "ws exact 7*n*sizeof(float)");
    CHECK(fdit_guided_diff_mask_workspace_bytes(0, 5) == 0 && fdit_guided_diff_mask_workspace_bytes(5, 0) == 0, "ws zero dims");

    /* ---- small-shape full matrix: shapes x r x dilate x linear x env/prot combos ---- */
    {
        const int shapes[3][2] = {{1,1},{7,5},{17,31}};
        const int radii[4] = {1,8,16,32};
        const int dilates[3] = {0,4,12};
        for (int s = 0; s < 3; ++s) {
            const int W = shapes[s][0], H = shapes[s][1];
            std::vector<float> base, edit, env, prot;
            make_inputs(W, H, base, edit, &env, &prot);
            for (int ri = 0; ri < 4; ++ri) for (int di = 0; di < 3; ++di) for (int lin = 0; lin < 2; ++lin) {
                for (int combo = 0; combo < 4; ++combo) { /* none / env / prot / both */
                    FditGuidedDiffMaskConfig cfg; fdit_guided_diff_mask_default_config(&cfg);
                    cfg.guided_radius = radii[ri]; cfg.dilate_radius = dilates[di]; cfg.input_is_linear = lin;
                    const std::vector<float>* pe = (combo == 1 || combo == 3) ? &env : nullptr;
                    const std::vector<float>* pp = (combo == 2 || combo == 3) ? &prot : nullptr;
                    std::vector<float> sol, leg;
                    CHECK(run_api(W, H, base, edit, pe, pp, cfg, false, sol) == 0, "matrix sol rc");
                    CHECK(run_api(W, H, base, edit, pe, pp, cfg, true, leg) == 0, "matrix legacy rc");
                    CHECK(max_abs_diff(sol, leg) <= 5e-4, "matrix SoL vs LEGACY <= 5e-4");
                    RefCfg rc{cfg.de_low,cfg.de_high,cfg.guided_eps,cfg.noise_floor,cfg.protect_thresh,cfg.guided_radius,cfg.dilate_radius};
                    std::vector<float> ref;
                    cpu_reference(base, edit, pe, pp, W, H, cfg, rc, ref);
                    CHECK(max_abs_diff(sol, ref) <= 1e-3, "matrix SoL vs FP64 ref <= 1e-3");
                }
            }
            std::printf("  matrix %dx%d done\n", W, H);
        }
    }

    /* ---- medium shapes: subset with FP64 reference + path-switch proof ---- */
    {
        const int radii[2] = {8,32};
        const int dilates[2] = {0,12};
        for (int ri = 0; ri < 2; ++ri) for (int di = 0; di < 2; ++di) for (int lin = 0; lin < 2; ++lin) {
            FditGuidedDiffMaskConfig cfg; fdit_guided_diff_mask_default_config(&cfg);
            cfg.guided_radius = radii[ri]; cfg.dilate_radius = dilates[di]; cfg.input_is_linear = lin;
            parity_case(128, 96, cfg, true, true);
            if (lin == 0) parity_case(513, 389, cfg, true, true); /* CPU ref cost cap */
        }
        std::printf("  medium parity done\n");
    }

    /* ---- large shape: SoL vs LEGACY only (no CPU reference) ---- */
    {
        FditGuidedDiffMaskConfig cfg; fdit_guided_diff_mask_default_config(&cfg); /* r=16 dr=4 */
        parity_case(1920, 1024, cfg, false, true);
        cfg.guided_radius = 32; cfg.dilate_radius = 12; cfg.input_is_linear = 1;
        parity_case(1920, 1024, cfg, false, true);
        std::printf("  large parity done\n");
    }

    /* ---- NaN/Inf fail-closed on the SoL path: rc==0 and no NaN bits ---- */
    {
        const int W=32,H=32; const size_t n=size_t(W)*H;
        std::vector<float> base(n*3,0.5f), edit(n*3,0.25f);
        for(size_t t=0;t<n;++t){ if(t%3==0) edit[t*3]=std::nanf(""); else if(t%3==1) base[t*3+1]=HUGE_VALF; }
        std::vector<float> got;
        FditGuidedDiffMaskConfig cfg; fdit_guided_diff_mask_default_config(&cfg);
        cfg.guided_radius = 4; cfg.dilate_radius = 2;
        CHECK(run_api(W,H,base,edit,nullptr,nullptr,cfg,false,got)==0,"nan-input rc");
        bool any_nan=false;
        for(size_t t=0;t<n;++t){
            if(std::isnan(got[t])) any_nan=true;
            uint32_t u; std::memcpy(&u,&got[t],sizeof(u));
            if(((u>>23)&0xFFu)==0xFFu && (u&0x7FFFFFu)!=0u) any_nan=true; /* NaN via uint32_t bits */
        }
        CHECK(!any_nan,"NaN/Inf inputs -> fail-closed, no NaN bits in output");
    }

    /* ---- identical base==edit -> exact 0.0f everywhere (0-bit-exact) on SoL ---- */
    {
        const int W=64,H=48; const size_t n=size_t(W)*H;
        std::vector<float> img(n*3);
        for(size_t t=0;t<n*3;++t) img[t]=float((t%97)/97.0f);
        FditGuidedDiffMaskConfig cfg; fdit_guided_diff_mask_default_config(&cfg); cfg.dilate_radius=4;
        std::vector<float> got;
        CHECK(run_api(W,H,img,img,nullptr,nullptr,cfg,false,got)==0,"identical rc");
        bool all_zero=true; for(size_t t=0;t<n;++t){uint32_t u;std::memcpy(&u,&got[t],4); if(u!=0u)all_zero=false;}
        CHECK(all_zero,"identical base==edit -> exact 0 bits everywhere (SoL)");
    }

    /* ---- CUDA-Graph capture & replay bit-exact vs direct on the SoL path ---- */
    {
        const int W=96,H=72; const size_t n=size_t(W)*H;
        std::vector<float> base, edit, env;
        make_inputs(W,H,base,edit,&env,nullptr);
        float *d_b=nullptr,*d_e=nullptr,*d_v=nullptr,*d_o=nullptr,*d_ws=nullptr;
        cudaMalloc(reinterpret_cast<void**>(&d_b),sizeof(float)*base.size()); cudaMemcpy(d_b,base.data(),sizeof(float)*base.size(),cudaMemcpyHostToDevice);
        cudaMalloc(reinterpret_cast<void**>(&d_e),sizeof(float)*edit.size()); cudaMemcpy(d_e,edit.data(),sizeof(float)*edit.size(),cudaMemcpyHostToDevice);
        cudaMalloc(reinterpret_cast<void**>(&d_v),sizeof(float)*env.size()); cudaMemcpy(d_v,env.data(),sizeof(float)*env.size(),cudaMemcpyHostToDevice);
        cudaMalloc(reinterpret_cast<void**>(&d_o),sizeof(float)*n); cudaMemset(d_o,0xFF,sizeof(float)*n); /* poison before capture */
        cudaMalloc(reinterpret_cast<void**>(&d_ws),fdit_guided_diff_mask_workspace_bytes(W,H));
        FditGuidedDiffMaskConfig cfg; fdit_guided_diff_mask_default_config(&cfg); cfg.guided_radius=6; cfg.dilate_radius=2;
        set_legacy(false);

        /* direct run for reference bits */
        CHECK(fdit_guided_diff_mask_f32(d_b,d_e,d_v,nullptr,d_o,d_ws,fdit_guided_diff_mask_workspace_bytes(W,H),W,H,&cfg,nullptr)==0,"graph direct rc");
        std::vector<float> ref_bits(n); cudaMemcpy(ref_bits.data(),d_o,sizeof(float)*n,cudaMemcpyDeviceToHost);

        cudaStream_t s; cudaStreamCreate(&s);
        cudaGraph_t g; cudaGraphExec_t ge;
        CHECK(cudaStreamBeginCapture(s,cudaStreamCaptureModeGlobal)==cudaSuccess,"begin capture");
        CHECK(fdit_guided_diff_mask_f32(d_b,d_e,d_v,nullptr,d_o,d_ws,fdit_guided_diff_mask_workspace_bytes(W,H),W,H,&cfg,s)==0,"capture call rc");
        CHECK(cudaStreamEndCapture(s,&g)==cudaSuccess,"end capture");
        CHECK(cudaGraphInstantiate(&ge,g,nullptr,nullptr,0)==cudaSuccess,"instantiate");
        cudaMemset(d_o,0xFF,sizeof(float)*n); /* poison again before replay */
        CHECK(cudaGraphLaunch(ge,s)==cudaSuccess,"graph launch");
        CHECK(cudaStreamSynchronize(s)==cudaSuccess,"sync");
        std::vector<float> got(n); cudaMemcpy(got.data(),d_o,sizeof(float)*n,cudaMemcpyDeviceToHost);
        bool bitexact=true; for(size_t t=0;t<n;++t){uint32_t a,b;std::memcpy(&a,&got[t],4);std::memcpy(&b,&ref_bits[t],4);if(a!=b)bitexact=false;}
        CHECK(bitexact,"graph replay bit-exact vs direct (SoL)");
        cudaGraphExecDestroy(ge); cudaGraphDestroy(g); cudaStreamDestroy(s);
        cudaFree(d_b);cudaFree(d_e);cudaFree(d_v);cudaFree(d_o);cudaFree(d_ws);
    }

    /* ---- 3-cycle 0 B VRAM leak check (warm up once first) ---- */
    {
        const int W=513,H=389; const size_t n=size_t(W)*H;
        std::vector<float> base, edit;
        make_inputs(W,H,base,edit,nullptr,nullptr);
        float *d_b=nullptr,*d_e=nullptr,*d_o=nullptr,*d_ws=nullptr;
        cudaMalloc(reinterpret_cast<void**>(&d_b),sizeof(float)*base.size()); cudaMemcpy(d_b,base.data(),sizeof(float)*base.size(),cudaMemcpyHostToDevice);
        cudaMalloc(reinterpret_cast<void**>(&d_e),sizeof(float)*edit.size()); cudaMemcpy(d_e,edit.data(),sizeof(float)*edit.size(),cudaMemcpyHostToDevice);
        cudaMalloc(reinterpret_cast<void**>(&d_o),sizeof(float)*n);
        cudaMalloc(reinterpret_cast<void**>(&d_ws),fdit_guided_diff_mask_workspace_bytes(W,H));
        FditGuidedDiffMaskConfig cfg; fdit_guided_diff_mask_default_config(&cfg);
        set_legacy(false);
        CHECK(fdit_guided_diff_mask_f32(d_b,d_e,nullptr,nullptr,d_o,d_ws,fdit_guided_diff_mask_workspace_bytes(W,H),W,H,&cfg,nullptr)==0,"leak warm rc");
        CHECK(cudaDeviceSynchronize()==cudaSuccess,"leak warm sync");
        size_t free_before=0,total_before=0; CHECK(cudaMemGetInfo(&free_before,&total_before)==cudaSuccess,"memgetinfo pre");
        for(int cycle=0;cycle<3;++cycle){
            CHECK(fdit_guided_diff_mask_f32(d_b,d_e,nullptr,nullptr,d_o,d_ws,fdit_guided_diff_mask_workspace_bytes(W,H),W,H,&cfg,nullptr)==0,"leak cycle rc");
            size_t f=0,tot=0; CHECK(cudaMemGetInfo(&f,&tot)==cudaSuccess,"memgetinfo cycle");
            CHECK(f==free_before && tot==total_before,"0 B VRAM delta across cycle (SoL)"); /* delta == 0 */
            free_before=f; total_before=tot;
        }
        cudaFree(d_b);cudaFree(d_e);cudaFree(d_o);cudaFree(d_ws);
    }

    /* ---- 26 MP (6240x4160) ABBA benchmark at r=16 & r=32 ---- */
    {
        const int W=6240,H=4160; const size_t n=size_t(W)*H;
        float *d_b=nullptr,*d_e=nullptr,*d_o=nullptr,*d_ws=nullptr,*hbuf=nullptr;
        if(cudaMalloc(reinterpret_cast<void**>(&d_b),sizeof(float)*n*3)!=cudaSuccess||!d_b){std::printf("SKIP bench alloc\n");return report();}
        if(cudaMalloc(reinterpret_cast<void**>(&d_e),sizeof(float)*n*3)!=cudaSuccess||!d_e){std::printf("SKIP bench alloc\n");return report();}
        if(cudaMalloc(reinterpret_cast<void**>(&d_o),sizeof(float)*n)!=cudaSuccess||!d_o){std::printf("SKIP bench alloc\n");return report();}
        if(cudaMalloc(reinterpret_cast<void**>(&d_ws),fdit_guided_diff_mask_workspace_bytes(W,H))!=cudaSuccess||!d_ws){std::printf("SKIP bench alloc\n");return report();}
        hbuf=static_cast<float*>(malloc(sizeof(float)*n*3)); for(size_t t=0;t<n*3;++t)hbuf[t]=float((t%181)/181.0f);
        cudaMemcpy(d_b,hbuf,sizeof(float)*n*3,cudaMemcpyHostToDevice);
        cudaMemcpy(d_e,hbuf+1,sizeof(float)*(n*3-1),cudaMemcpyHostToDevice); cudaMemcpy(d_e+n*3-1,hbuf+n*3-1,sizeof(float),cudaMemcpyHostToDevice);
        free(hbuf);

        cudaEvent_t e0,e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        for (int rr = 0; rr < 2; ++rr) {
            const int gr = (rr == 0) ? 16 : 32;
            FditGuidedDiffMaskConfig cfg; fdit_guided_diff_mask_default_config(&cfg);
            cfg.guided_radius = gr; cfg.input_is_linear = 1; /* skip sRGB pow for speed */

            /* warm up BOTH paths once before any measurement */
            set_legacy(false);
            CHECK(fdit_guided_diff_mask_f32(d_b,d_e,nullptr,nullptr,d_o,d_ws,fdit_guided_diff_mask_workspace_bytes(W,H),W,H,&cfg,nullptr)==0,"bench sol warm rc");
            set_legacy(true);
            CHECK(fdit_guided_diff_mask_f32(d_b,d_e,nullptr,nullptr,d_o,d_ws,fdit_guided_diff_mask_workspace_bytes(W,H),W,H,&cfg,nullptr)==0,"bench legacy warm rc");
            CHECK(cudaDeviceSynchronize()==cudaSuccess,"bench warm sync");

            double best_sol=1e9, best_leg=1e9;
            for(int cycle=0;cycle<3;++cycle){
                /* ABBA interleave per cycle: A=SoL B=LEGACY in order A B B A to cancel drift */
                for(int pass=0;pass<4;++pass){
                    const bool use_sol = (pass==0 || pass==3);
                    set_legacy(!use_sol);
                    cudaEventRecord(e0,nullptr);
                    const int rcv=fdit_guided_diff_mask_f32(d_b,d_e,nullptr,nullptr,d_o,d_ws,fdit_guided_diff_mask_workspace_bytes(W,H),W,H,&cfg,nullptr);
                    cudaEventRecord(e1,nullptr); CHECK(cudaEventSynchronize(e1)==cudaSuccess,"evt sync"); CHECK(rcv==0,"bench cycle rc");
                    float ms=0; cudaEventElapsedTime(&ms,e0,e1);
                    if(use_sol) best_sol=std::min(best_sol,double(ms)); else best_leg=std::min(best_leg,double(ms));
                }
            }
            std::printf("  26MP r=%d ABBA: SoL %.2f ms vs LEGACY %.2f ms (speedup %.2fx)\n",
                        gr, best_sol, best_leg, best_leg/best_sol);
            CHECK(best_sol < best_leg, "SoL beats LEGACY at 26MP");
            CHECK(best_sol < 15.0, "26MP SoL latency < 15 ms");
        }
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(d_b);cudaFree(d_e);cudaFree(d_o);cudaFree(d_ws);
    }

    return report();
}
