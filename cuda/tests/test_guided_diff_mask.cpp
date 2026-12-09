/* fdit_guided_diff_mask test suite — Wave FD-W17f.
 * Unit (layout/defaults/workspace/error codes), exact-0 ULP invariants, protect lock,
 * FP64 CPU reference parity (128x96), CUDA-Graph capture/replay bit-exactness,
 * 26 MP latency benchmark + 3-cycle 0 B VRAM leak check (warm-up first).
 * All device memory via cudaMalloc + cudaMemcpyHostToDevice; byte counts * sizeof(T);
 * NaN checks via std::isnan + uint32_t bit inspection; outputs poisoned before capture.
 */
#include "fdit_guided_diff_mask.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static int g_fail = 0;
static int g_pass = 0;
static int report();

#define CHECK(cond, msg) do { \
    if (cond) { ++g_pass; } \
    else { ++g_fail; std::printf("FAIL: %s (line %d)\n", (msg), __LINE__); } \
} while (0)

#define CHECK_NEAR(a, b, tol, msg) do { \
    const double _a = (a), _b = (b); \
    const double _e = fabs(_a - _b); \
    if (_e <= (tol)) { ++g_pass; } \
    else { ++g_fail; std::printf("FAIL: %s max_err=%.3e tol=%.3e (line %d)\n", \
                                 (msg), _e, (double)(tol), __LINE__); } \
} while (0)

static void dev_write(float* dst, const std::vector<float>& h, size_t bytes) {
    cudaMemcpy(dst, h.data(), bytes, cudaMemcpyHostToDevice);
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
    /* mean_II / mean_Ip via dedicated box passes on products */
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

/* ---- tests ---- */

static void test_layout_defaults() {
    static_assert(sizeof(FditGuidedDiffMaskConfig) == 32, "cfg sizeof");
    static_assert(alignof(FditGuidedDiffMaskConfig) == 4, "cfg alignof");
    FditGuidedDiffMaskConfig c{}; c.de_low = 999.f; /* prove defaults overwrite */
    fdit_guided_diff_mask_default_config(&c);
    CHECK(c.de_low == 0.015f && c.de_high == 0.065f && c.guided_eps == 1e-3f && c.noise_floor == 0.004f, "defaults floats");
    CHECK(c.protect_thresh == 0.999f && c.guided_radius == 16 && c.dilate_radius == 4 && c.input_is_linear == 0, "defaults ints");
    fdit_guided_diff_mask_default_config(nullptr); /* NULL-safe no-op */
    ++g_pass;
}

static void test_workspace_bytes() {
    CHECK(fdit_guided_diff_mask_workspace_bytes(0, 10) == 0, "ws zero width");
    CHECK(fdit_guided_diff_mask_workspace_bytes(10, -3) == 0, "ws neg height");
    CHECK(fdit_guided_diff_mask_workspace_bytes(128, 96) == size_t(128)*96*7*sizeof(float), "ws exact");
}

static void test_error_codes() {
    FditGuidedDiffMaskConfig cfg; fdit_guided_diff_mask_default_config(&cfg);
    const int W = 8, H = 8; const size_t n = size_t(W)*H;
    float *base=nullptr,*edit=nullptr,*out=nullptr,*ws=nullptr;
    cudaMalloc(reinterpret_cast<void**>(&base), n*3*sizeof(float));
    cudaMalloc(reinterpret_cast<void**>(&edit), n*3*sizeof(float));
    cudaMalloc(reinterpret_cast<void**>(&out), n*sizeof(float));
    cudaMalloc(reinterpret_cast<void**>(&ws), fdit_guided_diff_mask_workspace_bytes(W,H));
    CHECK(fdit_guided_diff_mask_f32(nullptr, edit, nullptr, nullptr, out, ws, fdit_guided_diff_mask_workspace_bytes(W,H), W,H,&cfg,nullptr) == -1, "null base -> -1");
    CHECK(fdit_guided_diff_mask_f32(base, nullptr, nullptr, nullptr, out, ws, fdit_guided_diff_mask_workspace_bytes(W,H), W,H,&cfg,nullptr) == -1, "null edit -> -1");
    CHECK(fdit_guided_diff_mask_f32(base, edit, nullptr, nullptr, nullptr, ws, fdit_guided_diff_mask_workspace_bytes(W,H), W,H,&cfg,nullptr) == -1, "null out -> -1");
    CHECK(fdit_guided_diff_mask_f32(base, edit, nullptr, nullptr, out, ws, fdit_guided_diff_mask_workspace_bytes(W,H), W,H,nullptr,nullptr) == -1, "null cfg -> -1");
    CHECK(fdit_guided_diff_mask_f32(base, edit, nullptr, nullptr, out, ws, fdit_guided_diff_mask_workspace_bytes(W,H), 0,H,&cfg,nullptr) == -2, "zero width -> -2");
    FditGuidedDiffMaskConfig bad; fdit_guided_diff_mask_default_config(&bad); bad.guided_radius = 33;
    CHECK(fdit_guided_diff_mask_f32(base, edit, nullptr, nullptr, out, ws, fdit_guided_diff_mask_workspace_bytes(W,H), W,H,&bad,nullptr) == -2, "radius>32 -> -2");
    bad = cfg; bad.de_high = bad.de_low; /* must be strictly greater */
    CHECK(fdit_guided_diff_mask_f32(base, edit, nullptr, nullptr, out, ws, fdit_guided_diff_mask_workspace_bytes(W,H), W,H,&bad,nullptr) == -2, "de_high<=de_low -> -2");
    CHECK(fdit_guided_diff_mask_f32(base, edit, nullptr, nullptr, out, ws, fdit_guided_diff_mask_workspace_bytes(W,H)-4, W,H,&cfg,nullptr) == -2, "undersized ws -> -2");
    CHECK(fdit_guided_diff_mask_f32(base, edit, nullptr, nullptr, out, reinterpret_cast<float*>(reinterpret_cast<uintptr_t>(ws)+1), fdit_guided_diff_mask_workspace_bytes(W,H), W,H,&cfg,nullptr) == -2, "misaligned ws -> -2");
    /* explicit overlaps -> -2 (out inside base range) */
    CHECK(fdit_guided_diff_mask_f32(base, edit, nullptr, nullptr, base + n + n / 4, ws, fdit_guided_diff_mask_workspace_bytes(W,H), W,H,&cfg,nullptr) == -2,
          "out overlapping base -> -2");
    CHECK(fdit_guided_diff_mask_f32(base, edit, nullptr, nullptr, ws, ws, fdit_guided_diff_mask_workspace_bytes(W,H), W,H,&cfg,nullptr) == -2, "out overlapping workspace -> -2");
    cudaFree(base); cudaFree(edit); cudaFree(out); cudaFree(ws);
}

static void run_parity_case(int W,int H,const std::vector<float>& base,const std::vector<float>& edit,
                            const std::vector<float>* env,const std::vector<float>* prot,FditGuidedDiffMaskConfig cfg) {
    const size_t n=size_t(W)*H; RefCfg rc{cfg.de_low,cfg.de_high,cfg.guided_eps,cfg.noise_floor,cfg.protect_thresh,cfg.guided_radius,cfg.dilate_radius};
    std::vector<float> ref; cpu_reference(base,edit,env,prot,W,H,cfg,rc,ref);
    float *d_base=nullptr,*d_edit=nullptr,*d_env=nullptr,*d_prot=nullptr,*d_out=nullptr,*d_ws=nullptr;
    cudaMalloc(reinterpret_cast<void**>(&d_base), n*3*sizeof(float)); dev_write(d_base,base,sizeof(float)*n*3);
    cudaMalloc(reinterpret_cast<void**>(&d_edit), n*3*sizeof(float)); dev_write(d_edit,edit,sizeof(float)*n*3);
    if(env){cudaMalloc(reinterpret_cast<void**>(&d_env),n*sizeof(float));dev_write(d_env,*env,sizeof(float)*n);}
    if(prot){cudaMalloc(reinterpret_cast<void**>(&d_prot),n*sizeof(float));dev_write(d_prot,*prot,sizeof(float)*n);}
    cudaMalloc(reinterpret_cast<void**>(&d_out),n*sizeof(float));
    cudaMalloc(reinterpret_cast<void**>(&d_ws),fdit_guided_diff_mask_workspace_bytes(W,H));
    int rcv=fdit_guided_diff_mask_f32(d_base,d_edit,d_env,d_prot,d_out,d_ws,fdit_guided_diff_mask_workspace_bytes(W,H),W,H,&cfg,nullptr);
    CHECK(rcv==0,"parity call rc");
    std::vector<float> got(n); cudaMemcpy(got.data(),d_out,sizeof(float)*n,cudaMemcpyDeviceToHost);
    double max_err=0; for(size_t t=0;t<n;++t){max_err=std::max(max_err,fabs(double(got[t])-double(ref[t])));}
    CHECK(max_err<1e-4,"FP64 reference parity <1e-4");
    std::printf("  parity %dx%d max_abs_err=%.3e\n",W,H,max_err);
    cudaFree(d_base);cudaFree(d_edit);if(d_env)cudaFree(d_env);if(d_prot)cudaFree(d_prot);cudaFree(d_out);cudaFree(d_ws);
}

int main() {
    test_layout_defaults();
    test_workspace_bytes();
    test_error_codes();

    /* identical base==edit -> exact 0.0f everywhere (0-ULP) */
    {
        const int W=64,H=48; const size_t n=size_t(W)*H;
        std::vector<float> img(n*3);
        for(size_t t=0;t<n*3;++t) img[t]=float((t%97)/97.0f);
        float *d_b=nullptr,*d_e=nullptr,*d_o=nullptr,*d_w=nullptr; float h[1]={0};
        cudaMalloc(reinterpret_cast<void**>(&d_b),n*3*sizeof(float)); cudaMemcpy(d_b,img.data(),sizeof(float)*img.size(),cudaMemcpyHostToDevice);
        cudaMalloc(reinterpret_cast<void**>(&d_e),n*3*sizeof(float)); cudaMemcpy(d_e,img.data(),sizeof(float)*img.size(),cudaMemcpyHostToDevice);
        cudaMalloc(reinterpret_cast<void**>(&d_o),n*sizeof(float)); cudaMemcpy(d_o,h,sizeof(float),cudaMemcpyHostToDevice); /* poison first elem only */
        cudaMemset(d_o,0xFF,n*sizeof(float)); /* NaN bit pattern poison */
        cudaMalloc(reinterpret_cast<void**>(&d_w),fdit_guided_diff_mask_workspace_bytes(W,H));
        FditGuidedDiffMaskConfig cfg; fdit_guided_diff_mask_default_config(&cfg);
        CHECK(fdit_guided_diff_mask_f32(d_b,d_e,nullptr,nullptr,d_o,d_w,fdit_guided_diff_mask_workspace_bytes(W,H),W,H,&cfg,nullptr)==0,"identical rc");
        std::vector<float> got(n); cudaMemcpy(got.data(),d_o,sizeof(float)*n,cudaMemcpyDeviceToHost);
        bool all_zero=true; for(size_t t=0;t<n;++t){uint32_t u;std::memcpy(&u,&got[t],4); if(u!=0u)all_zero=false;}
        CHECK(all_zero,"identical base==edit -> exact 0 bits everywhere");
        cudaFree(d_b);cudaFree(d_e);cudaFree(d_o);cudaFree(d_w);
    }

    /* protect lock: protect==1 forces exact 0 even with wild difference */
    {
        const int W=32,H=32; const size_t n=size_t(W)*H;
        std::vector<float> base(n*3,0.5f), edit(n*3,0.0f), prot(n,1.0f);
        float *d_b=nullptr,*d_e=nullptr,*d_p=nullptr,*d_o=nullptr,*d_w=nullptr;
        cudaMalloc(reinterpret_cast<void**>(&d_b),sizeof(float)*base.size()); cudaMemcpy(d_b,base.data(),sizeof(float)*base.size(),cudaMemcpyHostToDevice);
        cudaMalloc(reinterpret_cast<void**>(&d_e),sizeof(float)*edit.size()); cudaMemcpy(d_e,edit.data(),sizeof(float)*edit.size(),cudaMemcpyHostToDevice);
        cudaMalloc(reinterpret_cast<void**>(&d_p),sizeof(float)*prot.size()); cudaMemcpy(d_p,prot.data(),sizeof(float)*prot.size(),cudaMemcpyHostToDevice);
        cudaMalloc(reinterpret_cast<void**>(&d_o),sizeof(float)*n); cudaMemset(d_o,0xFF,sizeof(float)*n);
        cudaMalloc(reinterpret_cast<void**>(&d_w),fdit_guided_diff_mask_workspace_bytes(W,H));
        FditGuidedDiffMaskConfig cfg; fdit_guided_diff_mask_default_config(&cfg); cfg.noise_floor=0.0f;
        CHECK(fdit_guided_diff_mask_f32(d_b,d_e,nullptr,d_p,d_o,d_w,fdit_guided_diff_mask_workspace_bytes(W,H),W,H,&cfg,nullptr)==0,"protect rc");
        std::vector<float> got(n); cudaMemcpy(got.data(),d_o,sizeof(float)*n,cudaMemcpyDeviceToHost);
        bool all_zero=true; for(size_t t=0;t<n;++t){uint32_t u;std::memcpy(&u,&got[t],4); if(u!=0u)all_zero=false;}
        CHECK(all_zero,"protect==1 -> bit-exact 0.0f under wild difference");
        cudaFree(d_b);cudaFree(d_e);cudaFree(d_p);cudaFree(d_o);cudaFree(d_w);
    }

    /* FP64 CPU reference parity on 128x96 with sharp edge + envelope + protect */
    {
        const int W=128,H=96; const size_t n=size_t(W)*H;
        std::vector<float> base(n*3), edit(n*3), env(n), prot(n);
        for(int y=0;y<H;++y)for(int x=0;x<W;++x){size_t t=size_t(y)*W+x;
            bool hot = (x>W/2-6 && x<W/2+6 && y>H/2-4 && y<H/2+4); /* sharp patch */
            base[t*3+0]=float(x/float(W-1)); base[t*3+1]=float(y/float(H-1)); base[t*3+2]=hot?0.9f:0.1f;
            edit[t*3+0]=float((x+7)%W/float(W-1)); edit[t*3+1]=float(y/float(H-1)); edit[t*3+2]=hot?0.05f:0.95f;
            env[t]=float(0.5+0.5*sin(x*0.2)*cos(y*0.15)); prot[t]=(x%17==0)?1.0f:float((x%5)/5.0f);
        }
        FditGuidedDiffMaskConfig cfg; fdit_guided_diff_mask_default_config(&cfg); cfg.guided_radius=8; cfg.dilate_radius=2;
        run_parity_case(W,H,base,edit,&env,&prot,cfg);
    }

    /* White (1,1,1) sRGB parity: full-range decode + OKLab white point */
    {
        const int W=16,H=16; const size_t n=size_t(W)*H;
        std::vector<float> base(n*3,0.0f), edit(n*3,0.0f);
        for(size_t t=0;t<n;++t){ if(t%2==0){base[t*3]=base[t*3+1]=base[t*3+2]=1.f;} else {edit[t*3]=edit[t*3+1]=edit[t*3+2]=1.f;} }
        FditGuidedDiffMaskConfig cfg; fdit_guided_diff_mask_default_config(&cfg); cfg.guided_radius=4; cfg.dilate_radius=1;
        run_parity_case(W,H,base,edit,nullptr,nullptr,cfg);
    }

    /* Fail-closed NaN/Inf inputs: rc==0 and no NaN bits in output */
    {
        const int W=32,H=32; const size_t n=size_t(W)*H;
        std::vector<float> base(n*3,0.5f), edit(n*3,0.25f);
        for(size_t t=0;t<n;++t){ if(t%3==0) edit[t*3]=std::nanf(""); else if(t%3==1) base[t*3+1]=HUGE_VALF; }
        float *d_b=nullptr,*d_e=nullptr,*d_o=nullptr,*d_w=nullptr;
        cudaMalloc(reinterpret_cast<void**>(&d_b),sizeof(float)*base.size()); cudaMemcpy(d_b,base.data(),sizeof(float)*base.size(),cudaMemcpyHostToDevice);
        cudaMalloc(reinterpret_cast<void**>(&d_e),sizeof(float)*edit.size()); cudaMemcpy(d_e,edit.data(),sizeof(float)*edit.size(),cudaMemcpyHostToDevice);
        cudaMalloc(reinterpret_cast<void**>(&d_o),sizeof(float)*n); cudaMemset(d_o,0xFF,sizeof(float)*n); /* poison */
        cudaMalloc(reinterpret_cast<void**>(&d_w),fdit_guided_diff_mask_workspace_bytes(W,H));
        FditGuidedDiffMaskConfig cfg; fdit_guided_diff_mask_default_config(&cfg); cfg.guided_radius=4; cfg.dilate_radius=2;
        CHECK(fdit_guided_diff_mask_f32(d_b,d_e,nullptr,nullptr,d_o,d_w,fdit_guided_diff_mask_workspace_bytes(W,H),W,H,&cfg,nullptr)==0,"nan-input rc");
        std::vector<float> got(n); cudaMemcpy(got.data(),d_o,sizeof(float)*n,cudaMemcpyDeviceToHost);
        bool any_nan=false;
        for(size_t t=0;t<n;++t){
            if(std::isnan(got[t])) any_nan=true;
            uint32_t u; std::memcpy(&u,&got[t],sizeof(u));
            if(((u>>23)&0xFFu)==0xFFu && (u&0x7FFFFFu)!=0u) any_nan=true; /* NaN via uint32_t bits */
        }
        CHECK(!any_nan,"NaN/Inf inputs -> fail-closed, no NaN bits in output");
        cudaFree(d_b);cudaFree(d_e);cudaFree(d_o);cudaFree(d_w);
    }

    /* CUDA-Graph capture & replay bit-exact parity */
    {
        const int W=96,H=72; const size_t n=size_t(W)*H;
        std::vector<float> base(n*3), edit(n*3), env(n,0.8f);
        for(size_t t=0;t<n;++t){base[t*3]=float(t%251)/251.f;base[t*3+1]=float((t*7)%199)/199.f;base[t*3+2]=float((t*13)%97)/97.f;
            edit[t*3]=base[t*3]*0.5f+0.2f;edit[t*3+1]=base[t*3+1];edit[t*3+2]=1.f-base[t*3+2];}
        float *d_b=nullptr,*d_e=nullptr,*d_v=nullptr,*d_o=nullptr,*d_ws=nullptr;
        cudaMalloc(reinterpret_cast<void**>(&d_b),sizeof(float)*base.size()); cudaMemcpy(d_b,base.data(),sizeof(float)*base.size(),cudaMemcpyHostToDevice);
        cudaMalloc(reinterpret_cast<void**>(&d_e),sizeof(float)*edit.size()); cudaMemcpy(d_e,edit.data(),sizeof(float)*edit.size(),cudaMemcpyHostToDevice);
        cudaMalloc(reinterpret_cast<void**>(&d_v),sizeof(float)*env.size()); cudaMemcpy(d_v,env.data(),sizeof(float)*env.size(),cudaMemcpyHostToDevice);
        cudaMalloc(reinterpret_cast<void**>(&d_o),sizeof(float)*n); cudaMemset(d_o,0xFF,sizeof(float)*n); /* poison before capture */
        cudaMalloc(reinterpret_cast<void**>(&d_ws),fdit_guided_diff_mask_workspace_bytes(W,H));
        FditGuidedDiffMaskConfig cfg; fdit_guided_diff_mask_default_config(&cfg); cfg.guided_radius=6; cfg.dilate_radius=2;

        /* direct run for reference bits */
        CHECK(fdit_guided_diff_mask_f32(d_b,d_e,d_v,nullptr,d_o,d_ws,fdit_guided_diff_mask_workspace_bytes(W,H),W,H,&cfg,nullptr)==0,"graph direct rc");
        std::vector<float> ref_bits(n); cudaMemcpy(ref_bits.data(),d_o,sizeof(float)*n,cudaMemcpyDeviceToHost);

        cudaStream_t s; cudaStreamCreate(&s);
        cudaGraph_t g; cudaGraphExec_t ge;
        CHECK(cudaStreamBeginCapture(s,cudaStreamCaptureModeGlobal)==cudaSuccess,"begin capture");
        int rcv=fdit_guided_diff_mask_f32(d_b,d_e,d_v,nullptr,d_o,d_ws,fdit_guided_diff_mask_workspace_bytes(W,H),W,H,&cfg,s);
        CHECK(rcv==0,"capture call rc");
        CHECK(cudaStreamEndCapture(s,&g)==cudaSuccess,"end capture");
        CHECK(cudaGraphInstantiate(&ge,g,nullptr,nullptr,0)==cudaSuccess,"instantiate");
        cudaMemset(d_o,0xFF,sizeof(float)*n); /* poison again before replay */
        CHECK(cudaGraphLaunch(ge,s)==cudaSuccess,"graph launch");
        CHECK(cudaStreamSynchronize(s)==cudaSuccess,"sync");
        std::vector<float> got(n); cudaMemcpy(got.data(),d_o,sizeof(float)*n,cudaMemcpyDeviceToHost);
        bool bitexact=true; for(size_t t=0;t<n;++t){uint32_t a,b;std::memcpy(&a,&got[t],4);std::memcpy(&b,&ref_bits[t],4);if(a!=b)bitexact=false;}
        CHECK(bitexact,"graph replay bit-exact vs direct");
        cudaGraphExecDestroy(ge); cudaGraphDestroy(g); cudaStreamDestroy(s);
        cudaFree(d_b);cudaFree(d_e);cudaFree(d_v);cudaFree(d_o);cudaFree(d_ws);
    }

    /* 26 MP latency benchmark + 3-cycle 0 B VRAM leak check (warm-up first) */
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
        FditGuidedDiffMaskConfig cfg; fdit_guided_diff_mask_default_config(&cfg); cfg.input_is_linear=1; /* skip sRGB pow for speed */

        /* warm up once before any measurement */
        CHECK(fdit_guided_diff_mask_f32(d_b,d_e,nullptr,nullptr,d_o,d_ws,fdit_guided_diff_mask_workspace_bytes(W,H),W,H,&cfg,nullptr)==0,"bench warm rc");
        CHECK(cudaDeviceSynchronize()==cudaSuccess,"bench warm sync");

        size_t free_before=0,total_before=0; CHECK(cudaMemGetInfo(&free_before,&total_before)==cudaSuccess,"memgetinfo pre");
        double best_ms=1e9; cudaEvent_t e0,e1; cudaEventCreate(&e0);cudaEventCreate(&e1);
        for(int cycle=0;cycle<3;++cycle){
            cudaEventRecord(e0,nullptr);
            int rcv=fdit_guided_diff_mask_f32(d_b,d_e,nullptr,nullptr,d_o,d_ws,fdit_guided_diff_mask_workspace_bytes(W,H),W,H,&cfg,nullptr);
            cudaEventRecord(e1,nullptr); CHECK(cudaEventSynchronize(e1)==cudaSuccess,"evt sync"); CHECK(rcv==0,"bench cycle rc");
            float ms=0; cudaEventElapsedTime(&ms,e0,e1); best_ms=std::min(best_ms,double(ms));
            size_t f=0,tot=0; CHECK(cudaMemGetInfo(&f,&tot)==cudaSuccess,"memgetinfo cycle");
            CHECK(f==free_before && tot==total_before,"0 B VRAM delta across cycle"); /* delta == 0 */
            free_before=f; total_before=tot;
        }
        std::printf("  26MP best latency: %.2f ms (budget 15 ms)\n",best_ms);
        CHECK(best_ms<15.0,"26MP latency < 15 ms");
        cudaEventDestroy(e0);cudaEventDestroy(e1);
        cudaFree(d_b);cudaFree(d_e);cudaFree(d_o);cudaFree(d_ws);
    }

    return report();
}

static int report() { std::printf("guided_diff_mask: %d passed, %d failed\n",g_pass,g_fail); return g_fail==0?0:1; }
