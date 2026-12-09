/* Ferrite-DiT Wave FD-W21c — standalone C++17 test for fdit_freq_sep. */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "fdit_freq_sep.h"

static int g_failures = 0;

#define CHECK(cond) do { \
    if (!(cond)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++g_failures; } \
} while (0)

#define CHECK_MSG(cond, msg) do { \
    if (!(cond)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, msg); ++g_failures; } \
} while (0)

static void ck_cuda(cudaError_t e) {
    if (e != cudaSuccess) { std::printf("CUDA error: %s\n", cudaGetErrorString(e)); ++g_failures; }
}

/* ------------------------------------------------------------------ */
/* Host-side buffer fillers (the test is compiled by the plain C++     */
/* compiler; every device buffer is populated exclusively via          */
/* cudaMemcpy H2D with sizeof-scaled byte counts).                     */
/* ------------------------------------------------------------------ */

static std::vector<float> make_poison_vector(size_t n) {
    /* qNaN poison pattern 0x7FC00001u replicated over n floats. */
    std::vector<uint32_t> bits(n);
    for (size_t i = 0; i < n; ++i) bits[i] = 0x7FC00001u;
    std::vector<float> out(n);
    std::memcpy(out.data(), bits.data(), n * sizeof(uint32_t));   /* bit-identical */
    return out;
}

static std::vector<float> make_gradient_vector(size_t nb) {
    std::vector<float> v(nb, 0.5f);
    for (size_t i = 0; i + 2 < nb; i += 3) {
        float val = ((float)((i / 3u * 37u) % 251u)) / 250.0f;
        v[i + 0] = val; v[i + 1] = 1.0f - val; v[i + 2] = val * 0.5f;
    }
    return v;
}

template <typename T>
static void upload(T* dev, const std::vector<T>& h) {
    ck_cuda(cudaMemcpy(dev, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
}

static void download(std::vector<float>& h, const float* dev, size_t count) {
    h.resize(count);
    ck_cuda(cudaMemcpy(h.data(), dev, count * sizeof(float), cudaMemcpyDeviceToHost));
}

/* ------------------------------------------------------------------ */
/* FP64 CPU reference replicating the documented pipeline exactly.     */
/* ------------------------------------------------------------------ */

/* Mirrors fd_fs_chan: non-finite -> 0, clamp finite [0,1] FIRST (huge values
 * must not overflow powf), then optional sRGB->linear decode. */
static double ref_chan(double c, int linear) {
    double v = std::isfinite(c) ? std::min(1.0, std::max(0.0, c)) : 0.0;
    if (!linear) v = (v <= 0.04045) ? v * (1.0 / 12.92)
                                    : std::pow((v + 0.055) / 1.055, 2.4);
    return std::min(1.0, std::max(0.0, v));
}

static double ref_encode(float o) {   /* linear -> sRGB encode (mirrors kernel) */
    double d = o;
    return d <= 0.0031308 ? d * 12.92 : 1.055 * std::pow(d, 1.0 / 2.4) - 0.055;
}

static float ref_clamp01(float v) {   /* mirrors fd_fs_clamp01: non-finite -> 0 */
    if (!std::isfinite(v)) return 0.0f;
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

static void ref_box(const std::vector<double>& src, std::vector<double>& dst,
                    int W, int H, int R, bool horiz) {
    dst.assign(src.size(), 0.0);
    const double invn = 1.0 / (double)(2 * R + 1);   /* divisor exactly (2R+1) */
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
        double acc = 0.0;
        for (int d = -R; d <= R; ++d) {
            int xx = horiz ? std::min(W - 1, std::max(0, x + d)) : x;
            int yy = horiz ? y : std::min(H - 1, std::max(0, y + d));
            acc += src[(size_t)yy * W + xx];         /* replicate padding */
        }
        dst[(size_t)y * W + x] = acc * invn;
    }
}

/* skin_opt / protect_opt are optional per-pixel masks; when NULL they behave as
 * absent pointers in the kernel (sm = 0 / no protect lock). Exact passthrough
 * pixels copy raw source bits (bit-identical to the kernel's uint32 copy). */
static void cpu_reference(const std::vector<float>& src_rgb, const FditFreqSepConfig& cfg,
                          int W, int H, const std::vector<float>* skin_opt,
                          const std::vector<float>* protect_opt, std::vector<float>& out_rgb) {
    const size_t n = (size_t)W * H;
    std::vector<double> L(n), tmp(n), fine(n), coarse(n);
    for (size_t i = 0; i < n; ++i) {
        double r = ref_chan(src_rgb[i * 3 + 0], cfg.input_is_linear);
        double g = ref_chan(src_rgb[i * 3 + 1], cfg.input_is_linear);
        double b = ref_chan(src_rgb[i * 3 + 2], cfg.input_is_linear);
        L[i] = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    }
    ref_box(L, tmp, W, H, cfg.pore_radius, true);
    ref_box(tmp, fine, W, H, cfg.pore_radius, false);
    ref_box(fine, tmp, W, H, cfg.volume_radius, true);
    ref_box(tmp, coarse, W, H, cfg.volume_radius, false);

    out_rgb.assign(n * 3, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        /* Passthrough decision mirrors the kernel exactly: opacity <= 0 OR a
         * finite protect value >= protect_thresh -> exact bitwise source copy. */
        int passthru = cfg.opacity <= 0.0f ? 1 : 0;
        if (!passthru && protect_opt != NULL) {
            float pv = (*protect_opt)[i];
            if (std::isfinite(pv) && pv >= cfg.protect_thresh) passthru = 1;
        }
        if (passthru) {
            for (int c = 0; c < 3; ++c) {
                uint32_t bits; std::memcpy(&bits, &src_rgb[i * 3 + c], sizeof(bits));
                std::memcpy(&out_rgb[i * 3 + c], &bits, sizeof(bits));
            }
            continue;
        }

        double sm = 0.0;
        if (skin_opt != NULL) {
            float sv = (*skin_opt)[i];
            sm = std::isfinite(sv) ? ref_clamp01(sv) : 0.0;
        }

        double High = L[i] - fine[i], Mid = fine[i] - coarse[i], Low = coarse[i];
        const double halo = (double)cfg.halo_clamp;
        double eff = (double)cfg.mid_clarity * (1.0 - sm + sm * (double)cfg.skin_mid_scale);
        double dm = Mid * eff;
        dm = std::min(halo, std::max(-halo, dm));
        double Lnew = Low + dm + Mid - (double)cfg.low_smooth * sm * Mid * 0.5 + High * (double)cfg.high_gain;
        Lnew = std::min(1.0, std::max(0.0, Lnew));
        for (int c = 0; c < 3; ++c) {
            double cv = ref_chan(src_rgb[i * 3 + c], cfg.input_is_linear);
            double tgt = (L[i] >= 1e-3) ? cv * (Lnew / std::max(L[i], 1e-5)) : cv + (Lnew - L[i]);
            double o = cv + (double)cfg.opacity * (tgt - cv);
            o = ref_clamp01((float)o);
            if (!cfg.input_is_linear) o = ref_clamp01((float)ref_encode(o));   /* sRGB re-encode */
            out_rgb[i * 3 + c] = (float)o;
        }
    }
}

/* ------------------------------------------------------------------ */

static void test_struct_and_defaults() {
    CHECK(sizeof(FditFreqSepConfig) == 48);
    CHECK(alignof(FditFreqSepConfig) == 4);

    FditFreqSepConfig cfg;
    std::memset(&cfg, 0xAB, sizeof(cfg));
    fdit_freq_sep_default_config(&cfg);
    CHECK(cfg.pore_radius == 3 && cfg.volume_radius == 16);
    CHECK(cfg.low_smooth == 0.0f && cfg.mid_clarity == 0.35f && cfg.high_gain == 1.0f);
    CHECK(cfg.halo_clamp == 0.12f && cfg.skin_mid_scale == 0.55f && cfg.opacity == 1.0f);
    CHECK(cfg.protect_thresh == 0.999f && cfg.input_is_linear == 0);
    CHECK(cfg.reserved0 == 0 && cfg.reserved1 == 0);

    fdit_freq_sep_default_config(NULL);   /* NULL-safe no-op: must not crash */

    CHECK(fdit_freq_sep_workspace_bytes(64, 48) == (size_t)64 * 48 * 4 * sizeof(float));
    CHECK(fdit_freq_sep_workspace_bytes(0, 5) == 0);
    CHECK(fdit_freq_sep_workspace_bytes(-1, 3) == 0);
    CHECK(fdit_freq_sep_workspace_bytes(INT32_MAX, INT32_MAX) == 0);   /* overflow -> 0 */
}

static void test_error_codes() {
    const int W = 32, H = 24; const size_t n = (size_t)W * H;
    float *src, *dst, *ws, *skin;
    ck_cuda(cudaMalloc(&src, n * 3 * sizeof(float)));
    ck_cuda(cudaMalloc(&dst, n * 3 * sizeof(float)));
    ck_cuda(cudaMalloc(&ws, fdit_freq_sep_workspace_bytes(W, H)));
    ck_cuda(cudaMalloc(&skin, n * sizeof(float)));
    FditFreqSepConfig cfg; fdit_freq_sep_default_config(&cfg);
    const size_t req = fdit_freq_sep_workspace_bytes(W, H);

    /* -1: NULL required pointers. */
    CHECK(fdit_freq_sep_apply_rgb_f32(NULL, NULL, NULL, dst, ws, req, W, H, &cfg, NULL) == -1);
    CHECK(fdit_freq_sep_apply_rgb_f32(src, NULL, NULL, NULL, ws, req, W, H, &cfg, NULL) == -1);
    CHECK(fdit_freq_sep_apply_rgb_f32(src, NULL, NULL, dst, ws, req, W, H, NULL, NULL) == -1);

    /* -2: bad dims / overflow. */
    CHECK(fdit_freq_sep_apply_rgb_f32(src, NULL, NULL, dst, ws, req, 0, H, &cfg, NULL) == -2);
    CHECK(fdit_freq_sep_apply_rgb_f32(src, NULL, NULL, dst, ws, req, W, -3, &cfg, NULL) == -2);

    /* -2: invalid cfg values (each independently). */
    { FditFreqSepConfig c = cfg; c.pore_radius = 0;   CHECK(fdit_freq_sep_apply_rgb_f32(src,NULL,NULL,dst,ws,req,W,H,&c,NULL) == -2); }
    { FditFreqSepConfig c = cfg; c.pore_radius = 9;   CHECK(fdit_freq_sep_apply_rgb_f32(src,NULL,NULL,dst,ws,req,W,H,&c,NULL) == -2); }
    { FditFreqSepConfig c = cfg; c.volume_radius = cfg.pore_radius; CHECK(fdit_freq_sep_apply_rgb_f32(src,NULL,NULL,dst,ws,req,W,H,&c,NULL) == -2); }
    { FditFreqSepConfig c = cfg; c.volume_radius = 33; CHECK(fdit_freq_sep_apply_rgb_f32(src,NULL,NULL,dst,ws,req,W,H,&c,NULL) == -2); }
    { FditFreqSepConfig c = cfg; c.mid_clarity = NAN;  CHECK(fdit_freq_sep_apply_rgb_f32(src,NULL,NULL,dst,ws,req,W,H,&c,NULL) == -2); }
    { FditFreqSepConfig c = cfg; c.high_gain = INFINITY; CHECK(fdit_freq_sep_apply_rgb_f32(src,NULL,NULL,dst,ws,req,W,H,&c,NULL) == -2); }
    { FditFreqSepConfig c = cfg; c.opacity = -0.1f;   CHECK(fdit_freq_sep_apply_rgb_f32(src,NULL,NULL,dst,ws,req,W,H,&c,NULL) == -2); }
    { FditFreqSepConfig c = cfg; c.halo_clamp = 0.9f; CHECK(fdit_freq_sep_apply_rgb_f32(src,NULL,NULL,dst,ws,req,W,H,&c,NULL) == -2); }
    { FditFreqSepConfig c = cfg; c.reserved0 = 1;     CHECK(fdit_freq_sep_apply_rgb_f32(src,NULL,NULL,dst,ws,req,W,H,&c,NULL) == -2); }
    { FditFreqSepConfig c = cfg; c.input_is_linear = 2; CHECK(fdit_freq_sep_apply_rgb_f32(src,NULL,NULL,dst,ws,req,W,H,&c,NULL) == -2); }

    /* -2: workspace NULL / undersized / misaligned (<4B). */
    CHECK(fdit_freq_sep_apply_rgb_f32(src, NULL, NULL, dst, NULL, req, W, H, &cfg, NULL) == -2);
    CHECK(fdit_freq_sep_apply_rgb_f32(src, NULL, NULL, dst, ws, req - 1, W, H, &cfg, NULL) == -2);
    CHECK(fdit_freq_sep_apply_rgb_f32(src, NULL, NULL, dst, (float*)((char*)ws + 2), req + 8, W, H, &cfg, NULL) == -2);

    /* -2: output-vs-workspace overlap (partial and exact). */
    CHECK(fdit_freq_sep_apply_rgb_f32(src, NULL, NULL, (float*)((char*)ws + 4), ws, req + n * 3 * sizeof(float), W, H, &cfg, NULL) == -2);
    CHECK(fdit_freq_sep_apply_rgb_f32(src, NULL, NULL, ws + (int)(n / 2), ws + (int)(n / 2), req + n * 3 * sizeof(float), W, H, &cfg, NULL) == -2);

    /* -2: dst==skin / dst==protect rejected (dedicated aliasing buffers): */
    { float* big; ck_cuda(cudaMalloc(&big, (n * 3 + n + n + n + 64) * sizeof(float)));
      float* bsrc = big; float* bskin = big + n * 3; float* bprot = bskin + n; float* bws = bprot + n;
      /* dst overlapping skin -> rejected */
      float* dst_alias_skin = bskin + 1;   /* [bskin+1 .. bskin+1+3n) overlaps skin range */
      CHECK(fdit_freq_sep_apply_rgb_f32(bsrc, bskin, NULL, dst_alias_skin, bws, req + n * 3 * sizeof(float) + n * sizeof(float), W, H, &cfg, NULL) != 0);
      /* dst overlapping protect -> rejected */
      float* dst_alias_prot = bprot + 1;
      CHECK(fdit_freq_sep_apply_rgb_f32(bsrc, NULL, bprot, dst_alias_prot, bws, req + n * 3 * sizeof(float) + n * sizeof(float), W, H, &cfg, NULL) != 0);
      ck_cuda(cudaFree(big));
    }

    /* In-place dst==src IS allowed and must succeed. */
    std::vector<float> hsrc(n * 3);
    for (size_t i = 0; i < n * 3; ++i) hsrc[i] = (float)((i * 53u) % 101u) / 100.0f;
    upload(src, hsrc);
    CHECK(fdit_freq_sep_apply_rgb_f32(src, NULL, NULL, src, ws, req, W, H, &cfg, NULL) == 0);

    ck_cuda(cudaFree(src)); ck_cuda(cudaFree(dst)); ck_cuda(cudaFree(ws)); ck_cuda(cudaFree(skin));
}

static void test_flat_constant_invariance() {
    const int W = 64, H = 48; const size_t n = (size_t)W * H;
    FditFreqSepConfig cfg; fdit_freq_sep_default_config(&cfg);
    std::vector<float> hsrc(n * 3),hout;
    for (size_t i = 0; i < n * 3; ++i) hsrc[i] = 0.5f;   /* flat constant gray */

    float *src,*dst,*ws;
    ck_cuda(cudaMalloc(&src,n*3*sizeof(float))); ck_cuda(cudaMalloc(&dst,n*3*sizeof(float)));
    ck_cuda(cudaMalloc(&ws,fdit_freq_sep_workspace_bytes(W,H)));
    upload(src,hsrc);
    CHECK(fdit_freq_sep_apply_rgb_f32(src,NULL,NULL,dst,ws,fdit_freq_sep_workspace_bytes(W,H),W,H,&cfg,NULL)==0);
    download(hout,dst,n*3);

    /* corners/edges/center must all match the constant within tolerance. */
    auto dev_at = [&](int x,int y){ size_t i=(size_t)y*W+x; double m=0; for(int c=0;c<3;++c) m=std::max(m,std::fabs((double)hout[i*3+c]-0.5)); return m; };
    double worst = std::max({dev_at(0,0),dev_at(W-1,0),dev_at(0,H-1),dev_at(W-1,H-1),dev_at(W/2,H/2),dev_at(W/2,0),dev_at(0,H/2)});
    CHECK_MSG(worst < 1e-6, "flat constant image must be invariant (High==Mid==0 everywhere)");

    /* Zero constant too. */
    for (size_t i = 0; i < n * 3; ++i) hsrc[i] = 0.0f;
    upload(src,hsrc);
    CHECK(fdit_freq_sep_apply_rgb_f32(src,NULL,NULL,dst,ws,fdit_freq_sep_workspace_bytes(W,H),W,H,&cfg,NULL)==0);
    download(hout,dst,n*3);
    double worst0 = 0; for (size_t i=0;i<n*3;++i) worst0=std::max(worst0,std::fabs((double)hout[i]));
    CHECK_MSG(worst0 < 1e-6, "zero image must stay zero");

    ck_cuda(cudaFree(src)); ck_cuda(cudaFree(dst)); ck_cuda(cudaFree(ws));
}

static void test_identity_and_protect() {
    const int W = 96, H = 72; const size_t n = (size_t)W * H;
    FditFreqSepConfig cfg; fdit_freq_sep_default_config(&cfg);

    std::vector<float> hsrc(n*3);
    uint32_t s = 12345u;
    for (size_t i=0;i<n*3;++i){ s = s*1664525u + 1013904223u; hsrc[i] = ((s>>8)&1023)/1023.0f; }

    float *src,*dst,*ws,*skin,*prot;
    ck_cuda(cudaMalloc(&src,n*3*sizeof(float))); ck_cuda(cudaMalloc(&dst,n*3*sizeof(float)));
    ck_cuda(cudaMalloc(&ws,fdit_freq_sep_workspace_bytes(W,H)));
    ck_cuda(cudaMalloc(&skin,n*sizeof(float))); ck_cuda(cudaMalloc(&prot,n*sizeof(float)));
    upload(src,hsrc);

    /* Identity: mid_clarity=0, high_gain=1, low_smooth=0 -> ~identity (<1e-5). */
    { FditFreqSepConfig icfg = cfg; icfg.mid_clarity = 0.0f; icfg.high_gain = 1.0f; icfg.low_smooth = 0.0f;
      std::vector<float> skinv(n,1.0f), hout;
      upload(skin,skinv);
      CHECK(fdit_freq_sep_apply_rgb_f32(src,skin,NULL,dst,ws,fdit_freq_sep_workspace_bytes(W,H),W,H,&icfg,NULL)==0);
      download(hout,dst,n*3);
      double worst=0; for(size_t i=0;i<n*3;++i) worst=std::max(worst,std::fabs((double)hout[i]-hsrc[i]));
      CHECK_MSG(worst < 1e-5, "mid_clarity=0/high_gain=1/low_smooth=0 identity invariance"); }

    /* Exact 0-ULP protect lock: protected pixels bitwise identical even under
     * an aggressive config that would otherwise change them heavily. */
    { FditFreqSepConfig acfg = cfg; acfg.mid_clarity = 2.0f; acfg.high_gain = 2.0f; acfg.halo_clamp = 0.5f; acfg.low_smooth = 1.0f;
      std::vector<float> protv(n,0.0f), hout;
      for (size_t i=0;i<n;i+=7) protv[i]=1.0f;             /* every 7th pixel locked */
      upload(prot,protv);
      /* Run reference-unlocked first to confirm output differs somewhere. */
      CHECK(fdit_freq_sep_apply_rgb_f32(src,NULL,NULL,dst,ws,fdit_freq_sep_workspace_bytes(W,H),W,H,&acfg,NULL)==0);
      std::vector<float> unlocked; download(unlocked,dst,n*3);
      bool differs=false; for(size_t i=0;i<n*3;++i) if (unlocked[i]!=hsrc[i]) { differs=true; break; }
      CHECK(differs);   /* aggressive config must actually modify unlocked pixels */

      /* Now with protect mask: locked pixels exact bits, others modified. */
      CHECK(fdit_freq_sep_apply_rgb_f32(src,NULL,prot,dst,ws,fdit_freq_sep_workspace_bytes(W,H),W,H,&acfg,NULL)==0);
      download(hout,dst,n*3);
      const uint32_t* hu=(const uint32_t*)hsrc.data(); const uint32_t* ho=(const uint32_t*)hout.data();
      int locked_ok=1;
      for(size_t i=0;i<n;++i){ for(int c=0;c<3;++c){ size_t k=i*3+c;
          if (protv[i]>=cfg.protect_thresh){ if(ho[k]!=hu[k]) locked_ok=0; } } }
      CHECK(locked_ok==1);   /* exact 0-ULP passthrough on locked pixels */

      /* opacity<=0 -> whole-image exact passthrough. */
      FditFreqSepConfig zcfg = acfg; zcfg.opacity = 0.0f;
      CHECK(fdit_freq_sep_apply_rgb_f32(src,NULL,NULL,dst,ws,fdit_freq_sep_workspace_bytes(W,H),W,H,&zcfg,NULL)==0);
      download(hout,dst,n*3);
      int all_same=1; for(size_t k=0;k<n*3;++k) if(hout[k]!=hsrc[k]) all_same=0;
      CHECK(all_same==1); }

    ck_cuda(cudaFree(src)); ck_cuda(cudaFree(dst)); ck_cuda(cudaFree(ws)); ck_cuda(cudaFree(skin)); ck_cuda(cudaFree(prot));
}

static void test_sanitization() {
    const int W = 48, H = 36; const size_t n = (size_t)W * H;
    FditFreqSepConfig cfg; fdit_freq_sep_default_config(&cfg); cfg.input_is_linear = 1;

    std::vector<float> hsrc(n*3, 0.25f), hout;
    hsrc[0] = NAN; hsrc[1] = INFINITY; hsrc[2] = -INFINITY;         /* NaN/Inf channels */
    hsrc[3] = 1e38f; hsrc[4] = -1e38f;                              /* huge finite values */
    float *src,*dst,*ws;
    ck_cuda(cudaMalloc(&src,n*3*sizeof(float))); ck_cuda(cudaMalloc(&dst,n*3*sizeof(float)));
    ck_cuda(cudaMalloc(&ws,fdit_freq_sep_workspace_bytes(W,H)));
    upload(src,hsrc);
    CHECK(fdit_freq_sep_apply_rgb_f32(src,NULL,NULL,dst,ws,fdit_freq_sep_workspace_bytes(W,H),W,H,&cfg,NULL)==0);
    download(hout,dst,n*3);

    int all_finite_inrange = 1;
    for (size_t i=0;i<n*3;++i){ if (!std::isfinite(hout[i]) || hout[i]<0.0f || hout[i]>1.0f) all_finite_inrange=0; }
    CHECK(all_finite_inrange==1);
    CHECK(!std::isnan(hout[0]));   /* NaN input must not leak NaN into output */

    ck_cuda(cudaFree(src)); ck_cuda(cudaFree(dst)); ck_cuda(cudaFree(ws));
}

/* Parity with masks under sRGB input: skin mask drives eff_mid_gain/low_smooth,
 * protect mask forces exact passthrough pixels; output must be sRGB-encoded. */
static void test_cpu_reference_masks_parity() {
    const int W = 96, H = 72; const size_t n = (size_t)W * H;
    FditFreqSepConfig cfg; fdit_freq_sep_default_config(&cfg);   /* input_is_linear == 0 */

    std::vector<float> hsrc(n*3), skin(n), prot(n), ref, got;
    uint32_t s = 4242u;
    for (size_t i=0;i<n;++i){
        s=s*1103515245u+12345u;
        skin[i] = ((s>>9)&255)/255.0f;
        prot[i]  = ((i % 5u)==0u) ? cfg.protect_thresh : (((s>>3)&1)?0.25f:NAN); /* locked / open / NaN */
    }
    for (size_t i=0;i<n*3;++i){ s=s*1664525u+1013904223u; hsrc[i]=((s>>8)&255)/255.0f; }

    cpu_reference(hsrc,cfg,W,H,&skin,&prot,ref);

    float *src,*dst,*ws,*sk,*pm;
    ck_cuda(cudaMalloc(&src,n*3*sizeof(float))); ck_cuda(cudaMalloc(&dst,n*3*sizeof(float)));
    ck_cuda(cudaMalloc(&ws,fdit_freq_sep_workspace_bytes(W,H)));
    ck_cuda(cudaMalloc(&sk,n*sizeof(float))); ck_cuda(cudaMalloc(&pm,n*sizeof(float)));
    upload(src,hsrc); upload(sk,skin); upload(pm,prot);
    CHECK(fdit_freq_sep_apply_rgb_f32(src,sk,pm,dst,ws,fdit_freq_sep_workspace_bytes(W,H),W,H,&cfg,NULL)==0);
    download(got,dst,n*3);

    float worst=0.0f;
    for(size_t i=0;i<n;++i){
        bool locked = std::isfinite(prot[i]) && prot[i] >= cfg.protect_thresh;
        if (locked){   /* exact bitwise passthrough on locked pixels */
            for(int c=0;c<3;++c){ uint32_t a,b; std::memcpy(&a,&got[i*3+c],4); std::memcpy(&b,&hsrc[i*3+c],4); if(a!=b) worst=1e9f; }
        } else {
            for(int c=0;c<3;++c) worst=std::max(worst,std::fabs(got[i*3+c]-ref[i*3+c]));
        }
    }
    CHECK_MSG(worst <= 3e-5f, "sRGB/skin/protect parity vs FP64 reference within 3e-5");

    ck_cuda(cudaFree(src)); ck_cuda(cudaFree(dst)); ck_cuda(cudaFree(ws)); ck_cuda(cudaFree(sk)); ck_cuda(cudaFree(pm));
}

static void test_cpu_reference_parity() {
    const int W = 128, H = 96; const size_t n = (size_t)W * H;
    FditFreqSepConfig cfg; fdit_freq_sep_default_config(&cfg); cfg.input_is_linear = 1;

    std::vector<float> hsrc(n*3);
    uint32_t s = 777u;
    for (size_t i=0;i<n*3;++i){ s=s*1103515245u+12345u; hsrc[i]=((s>>9)&255)/255.0f; }

    std::vector<float> ref, got(n*3);
    cpu_reference(hsrc,cfg,W,H,NULL,NULL,ref);

    float *src,*dst,*ws;
    ck_cuda(cudaMalloc(&src,n*3*sizeof(float))); ck_cuda(cudaMalloc(&dst,n*3*sizeof(float)));
    ck_cuda(cudaMalloc(&ws,fdit_freq_sep_workspace_bytes(W,H)));
    upload(src,hsrc);
    CHECK(fdit_freq_sep_apply_rgb_f32(src,NULL,NULL,dst,ws,fdit_freq_sep_workspace_bytes(W,H),W,H,&cfg,NULL)==0);
    download(got,dst,n*3);

    float worst=0.0f; for(size_t i=0;i<n*3;++i) worst=std::max(worst,std::fabs(got[i]-ref[i]));
    CHECK_MSG(worst <= 3e-5f, "FP64 CPU reference parity within 3e-5");

    ck_cuda(cudaFree(src)); ck_cuda(cudaFree(dst)); ck_cuda(cudaFree(ws));
}

static void test_graph_replay_poison() {
    const int W = 64, H = 48; const size_t n = (size_t)W * H; const size_t nb = n * 3;
    FditFreqSepConfig cfg; fdit_freq_sep_default_config(&cfg);

    float *src,*dst,*ws;
    ck_cuda(cudaMalloc(&src,nb*sizeof(float))); ck_cuda(cudaMalloc(&dst,nb*sizeof(float)));
    ck_cuda(cudaMalloc(&ws,fdit_freq_sep_workspace_bytes(W,H)));

    /* Fill src with a deterministic gradient (H2D copy, sizeof-scaled). */
    upload(src, make_gradient_vector(nb));

    /* Poison dst with the qNaN pattern BEFORE capture & replay (H2D copy). */
    upload(dst, make_poison_vector(nb));

    cudaStream_t stream; ck_cuda(cudaStreamCreate(&stream));

    /* Warm-up run outside the graph first. */
    CHECK(fdit_freq_sep_apply_rgb_f32(src,NULL,NULL,dst,ws,fdit_freq_sep_workspace_bytes(W,H),W,H,&cfg,stream)==0);
    ck_cuda(cudaStreamSynchronize(stream));

    /* Capture. */
    cudaGraph_t graph; cudaGraphExec_t exec;
    ck_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    int32_t rc = fdit_freq_sep_apply_rgb_f32(src,NULL,NULL,dst,ws,fdit_freq_sep_workspace_bytes(W,H),W,H,&cfg,stream);
    CHECK(rc == 0);
    ck_cuda(cudaStreamEndCapture(stream,&graph));
    ck_cuda(cudaGraphInstantiate(&exec,graph,NULL,NULL,0));

    /* Replay twice; results must be identical and fully overwrite the poison. */
    std::vector<float> r1,r2;
    ck_cuda(cudaGraphLaunch(exec,stream)); ck_cuda(cudaStreamSynchronize(stream)); download(r1,dst,nb);
    ck_cuda(cudaGraphLaunch(exec,stream)); ck_cuda(cudaStreamSynchronize(stream)); download(r2,dst,nb);

    CHECK(r1.size()==r2.size());
    int identical=1, no_poison=1, finite_ok=1;
    for(size_t i=0;i<r1.size();++i){
        if (r1[i]!=r2[i]) identical=0;                       /* bitwise deterministic */
        uint32_t bits; std::memcpy(&bits,&r1[i],sizeof(bits));
        if (bits==0x7FC00001u) no_poison=0;                  /* poison must be gone */
        if (!std::isfinite(r1[i])) finite_ok=0;              /* NaN check via std::isnan family */
        if (std::isnan(r1[i])) finite_ok=0;
    }
    CHECK(identical==1); CHECK(no_poison==1); CHECK(finite_ok==1);

    ck_cuda(cudaGraphExecDestroy(exec)); ck_cuda(cudaGraphDestroy(graph));
    ck_cuda(cudaStreamDestroy(stream));
    ck_cuda(cudaFree(src)); ck_cuda(cudaFree(dst)); ck_cuda(cudaFree(ws));
}

static void test_benchmark_and_leak() {
    const int W = 6240, H = 4160;                 /* ~26 MP */
    const size_t n = (size_t)W * H; const size_t nb = n * 3;
    FditFreqSepConfig cfg; fdit_freq_sep_default_config(&cfg);

    float *src,*dst,*ws;
    ck_cuda(cudaMalloc(&src,nb*sizeof(float)));
    ck_cuda(cudaMalloc(&dst,nb*sizeof(float)));
    ck_cuda(cudaMalloc(&ws,fdit_freq_sep_workspace_bytes(W,H)));
    if (g_failures) { /* allocation failure already flagged */ }

    ck_cuda(cudaMemset(src, 0x3E, nb * sizeof(float)));   /* nonzero populate pattern */
    ck_cuda(cudaDeviceSynchronize());

    /* Warm-up once before any timing/leak assertions. */
    CHECK(fdit_freq_sep_apply_rgb_f32(src,NULL,NULL,dst,ws,fdit_freq_sep_workspace_bytes(W,H),W,H,&cfg,NULL)==0);
    ck_cuda(cudaDeviceSynchronize());

    cudaEvent_t e0,e1; ck_cuda(cudaEventCreate(&e0)); ck_cuda(cudaEventCreate(&e1));
    double best_ms = 1e9;
    for (int rep=0; rep<3; ++rep) {
        ck_cuda(cudaEventRecord(e0,0));
        CHECK(fdit_freq_sep_apply_rgb_f32(src,NULL,NULL,dst,ws,fdit_freq_sep_workspace_bytes(W,H),W,H,&cfg,NULL)==0);
        ck_cuda(cudaEventRecord(e1,0));
        ck_cuda(cudaEventSynchronize(e1));
        float ms=0; ck_cuda(cudaEventElapsedTime(&ms,e0,e1));
        best_ms = std::min(best_ms,(double)ms);
    }
    std::printf("fdit_freq_sep 26MP latency: %.3f ms\n", best_ms);
    CHECK_MSG(best_ms < 12.0, "26MP latency < 12 ms");

    /* 3-cycle VRAM leak check: free bytes must not change across cycles. */
    size_t free_a=0,total_a=0; ck_cuda(cudaMemGetInfo(&free_a,&total_a));
    for (int c=0;c<3;++c) {
        CHECK(fdit_freq_sep_apply_rgb_f32(src,NULL,NULL,dst,ws,fdit_freq_sep_workspace_bytes(W,H),W,H,&cfg,NULL)==0);
        ck_cuda(cudaDeviceSynchronize());
    }
    size_t free_b=0,total_b=0; ck_cuda(cudaMemGetInfo(&free_b,&total_b));
    long long delta = (long long)free_b - (long long)free_a;
    std::printf("fdit_freq_sep 3-cycle VRAM delta: %lld bytes\n", delta);
    CHECK(delta == 0);   /* zero internal allocations -> exact 0 B delta */

    ck_cuda(cudaEventDestroy(e0)); ck_cuda(cudaEventDestroy(e1));
    ck_cuda(cudaFree(src)); ck_cuda(cudaFree(dst)); ck_cuda(cudaFree(ws));
}

int main() {
    test_struct_and_defaults();
    test_error_codes();
    test_flat_constant_invariance();
    test_identity_and_protect();
    test_sanitization();
    test_cpu_reference_parity();
    test_cpu_reference_masks_parity();
    test_graph_replay_poison();
    test_benchmark_and_leak();

    if (g_failures == 0) std::printf("test_freq_sep: ALL PASS\n");
    else std::printf("test_freq_sep: %d FAILURES\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}
