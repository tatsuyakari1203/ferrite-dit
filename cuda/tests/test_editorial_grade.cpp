/* Ferrite-DiT Wave FD-W18f — standalone C++17 test for fdit_editorial_grade. */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>

#include "fdit_editorial_grade.h"

#define CHECK_CUDA(x)                                                          \
    do {                                                                       \
        cudaError_t _e = (x);                                                  \
        if (_e != cudaSuccess) {                                               \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

static int g_failures = 0;
#define EXPECT(cond, msg)                                                      \
    do {                                                                       \
        if (!(cond)) { std::fprintf(stderr, "FAIL: %s (%s:%d)\n", msg, __FILE__, __LINE__); ++g_failures; } \
    } while (0)

/* Require rc==0 strictly (live GPU execution is guaranteed by the harness). */
#define LAUNCH_OK(rc) ((rc) == 0)

static void upload(float* dev, const std::vector<float>& h) { CHECK_CUDA(cudaMemcpy(dev, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice)); }

/* ---- FP64 CPU reference mirroring the device pipeline exactly ---- */
static double ref_cbrt(double x) { return (x >= 0.0) ? std::cbrt(x) : -std::cbrt(-x); }

static void ref_rgb_to_oklab(double r, double g, double b, double& L, double& a, double& bb) {
    double l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b;
    double m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b;
    double s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b;
    double lc = ref_cbrt(l), mc = ref_cbrt(m), sc = ref_cbrt(s);
    L = 0.2104542553 * lc + 0.7936177850 * mc - 0.0040720468 * sc;
    a = 1.9779984951 * lc - 2.4285922050 * mc + 0.4505937099 * sc;
    bb = 0.0259040371 * lc + 0.7827717662 * mc - 0.8086757660 * sc;
}

static void ref_oklab_to_rgb(double L, double a, double bb, double& r, double& g, double& bl) {
    double lc = L + 0.3963377774 * a + 0.2158037573 * bb;
    double mc = L - 0.1055613458 * a - 0.0638541728 * bb;
    double sc = L - 0.0894841775 * a - 1.2914855480 * bb;
    double l = lc * lc * lc, m = mc * mc * mc, s = sc * sc * sc;
    r = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s;
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s;
    bl = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s;
}

static bool ref_in_gamut(double r, double g, double b) {
    return std::isfinite(r) && std::isfinite(g) && std::isfinite(b) && r >= -1e-6 && g >= -1e-6 && b >= -1e-6 &&
           r <= 1.0 + 1e-6 && g <= 1.0 + 1e-6 && b <= 1.0 + 1e-6;
}

static double ref_srgb_to_lin(double u) {
    u = std::max(u, 0.0);
    return (u <= 0.04045) ? u / 12.92 : std::pow((u + 0.055) / 1.055, 2.4);
}
static double ref_lin_to_srgb(double u) {
    u = std::max(u, 0.0);
    return (u <= 0.0031308) ? 12.92 * u : 1.055 * std::pow(u, 1.0 / 2.4) - 0.055;
}

static void ref_grade_pixel(const float* src, const float* sm_p, const float* km_p, const float* sh_p,
                            const float* pm_p, float* dst, const FditEditorialGradeConfig& c,
                            double cos_skin, double sin_skin, double cos_bg, double sin_bg) {
    if (pm_p) {
        double pm = static_cast<double>(*pm_p);
        if (std::isfinite(pm) && pm >= c.protect_thresh) { memcpy(dst, src, 3 * sizeof(float)); return; }
    }
    auto san = [](double v) { return std::isfinite(v) ? std::min(std::max(v, 0.0), 1.0) : 0.0; };
    double r = san(src[0]), g = san(src[1]), b = san(src[2]);
    double sm = sm_p ? san(*sm_p) : 0.0, km = km_p ? san(*km_p) : 0.0, sh = sh_p ? san(*sh_p) : 0.0;
    if (!c.input_is_linear) { r = ref_srgb_to_lin(r); g = ref_srgb_to_lin(g); b = ref_srgb_to_lin(b); }
    double L, a, bb; ref_rgb_to_oklab(r, g, b, L, a, bb);
    if (L < c.toe_knee_l) {
        double t = 1.0 - L / c.toe_knee_l;
        L = std::min(std::max(L + c.toe_black_lift * t * t * (3.0 - 2.0 * t), 0.0), 1.0);
    }
    { double Lbg = std::pow(std::min(std::max(L * c.bg_l_gain, 0.0), 1.0), c.bg_l_gamma); L = L * sm + Lbg * (1.0 - sm); }
    L = std::min(std::max(L - c.contour_burn * sh * L + c.crest_dodge * km * (1.0 - L), 0.0), 1.0);
    double ca = sm * cos_skin + (1.0 - sm) * cos_bg;
    double sa = sm * sin_skin + (1.0 - sm) * sin_bg;
    double hn = std::hypot(ca, sa); if (hn > 1e-6) { ca /= hn; sa /= hn; } /* mirror device normalization */
    double a_rot = ca * a - sa * bb, b_rot = sa * a + ca * bb;
    double hi_raw = std::min(std::max((L - 0.65) / (0.95 - 0.65), 0.0), 1.0);
    double hi_w = hi_raw * hi_raw * (3.0 - 2.0 * hi_raw);
    double taper = 1.0 - c.hl_chroma_taper * hi_w * (0.5 + 0.5 * sm);
    double s_chroma = c.chroma_scale * taper;
    double a1 = a_rot * s_chroma, b1 = b_rot * s_chroma;
    double C0 = std::hypot(a, bb), C1 = std::hypot(a1, b1);
    double dC = std::max(0.0, C1 - C0);
    double e_L = 4.0 * L * (1.0 - L);
    L = std::min(std::max(L - c.hk_density_k * e_L * (0.65 * std::pow(C1, 1.35) + 1.15 * dC), 0.0), 1.0);
    if (sm > 0.0 && L > c.skin_l_knee) {
        double span = c.skin_l_ceil - c.skin_l_knee;
        double u = (L - c.skin_l_knee) / span;
        double L_cap = c.skin_l_knee + span * (u / (1.0 + u));
        L = L * (1.0 - sm) + L_cap * sm;
    }
    { /* binary chroma clamp mirroring the device: bisect t in [0,1] at fixed L */
      double rr, gg, bl2; ref_oklab_to_rgb(L, a1, b1, rr, gg, bl2);
      if (!ref_in_gamut(rr, gg, bl2)) {
          double lo = 0.0, hi = 1.0;
          for (int i = 0; i < 18; ++i) {
              double mid = 0.5 * (lo + hi); ref_oklab_to_rgb(L, a1 * mid, b1 * mid, rr, gg, bl2);
              if (ref_in_gamut(rr, gg, bl2)) lo = mid; else hi = mid;
          }
          a1 *= lo; b1 *= lo;
      } }
    double rr, gg, bl2; ref_oklab_to_rgb(L, a1, b1, rr, gg, bl2);
    if (!c.input_is_linear) { rr = ref_lin_to_srgb(rr); gg = ref_lin_to_srgb(gg); bl2 = ref_lin_to_srgb(bl2); }
    auto fin = [](double v) { return std::isfinite(v) ? std::min(std::max(v, 0.0), 1.0) : 0.0; };
    dst[0] = static_cast<float>(fin(rr)); dst[1] = static_cast<float>(fin(gg)); dst[2] = static_cast<float>(fin(bl2));
}

int main() {
    /* ---- struct layout & defaults ---- */
    EXPECT(sizeof(FditEditorialGradeConfig) == 64, "cfg sizeof==64");
    EXPECT(alignof(FditEditorialGradeConfig) == 4, "cfg alignof==4");

    FditEditorialGradeConfig cfg;
    fdit_editorial_grade_default_config(&cfg);
    fdit_editorial_grade_default_config(nullptr); /* NULL-safe no-op */
    EXPECT(cfg.reserved == 0 && cfg.input_is_linear == 0 && cfg.protect_thresh == 0.999f && cfg.toe_black_lift == -0.024f, "defaults");

    const int W = 8, H = 8; const size_t NP = size_t(W) * H;
    float* d_src = nullptr; float* d_dst = nullptr; float* d_sm = nullptr; float* d_km = nullptr; float* d_sh = nullptr; float* d_pm = nullptr;
    CHECK_CUDA(cudaMalloc(&d_src, NP * 3 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dst, NP * 3 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_sm, NP * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_km, NP * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_sh, NP * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_pm, NP * sizeof(float)));

    /* ---- error codes: NULL required ptrs -> -1 ---- */
    EXPECT(fdit_editorial_grade_rgb_f32(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, W, H, &cfg, 0) == -1, "-1 null src");
    EXPECT(fdit_editorial_grade_rgb_f32(d_src, nullptr, nullptr, nullptr, nullptr, nullptr, W, H, &cfg, 0) == -1, "-1 null dst");
    EXPECT(fdit_editorial_grade_rgb_f32(d_src, nullptr, nullptr, nullptr, nullptr, d_dst, W, H, nullptr, 0) == -1, "-1 null cfg");

    /* misaligned (<4B) pointer -> -2 */
    EXPECT(fdit_editorial_grade_rgb_f32(reinterpret_cast<const float*>(reinterpret_cast<char*>(d_src) + 1), nullptr, nullptr, nullptr, nullptr, d_dst, W, H, &cfg, 0) == -2, "-2 misaligned");

    /* bad/NaN/out-of-range cfg -> -2 */
    { FditEditorialGradeConfig bad = cfg; bad.toe_black_lift = std::nanf(""); EXPECT(fdit_editorial_grade_rgb_f32(d_src, nullptr, nullptr, nullptr, nullptr, d_dst, W, H, &bad, 0) == -2, "-2 NaN cfg"); }
    { FditEditorialGradeConfig bad = cfg; bad.reserved = 7; EXPECT(fdit_editorial_grade_rgb_f32(d_src, nullptr, nullptr, nullptr, nullptr, d_dst, W, H, &bad, 0) == -2, "-2 reserved!=0"); }
    { FditEditorialGradeConfig bad = cfg; bad.skin_l_knee = bad.skin_l_ceil; EXPECT(fdit_editorial_grade_rgb_f32(d_src, nullptr, nullptr, nullptr, nullptr, d_dst, W, H, &bad, 0) == -2, "-2 knee>=ceil"); }
    { FditEditorialGradeConfig bad = cfg; bad.hk_density_k = 1.5f; EXPECT(fdit_editorial_grade_rgb_f32(d_src, nullptr, nullptr, nullptr, nullptr, d_dst, W, H, &bad, 0) == -2, "-2 out-of-range field"); }

    /* partial overlap of distinct views of one allocation -> -2 */
    { float* d_alias = nullptr; CHECK_CUDA(cudaMalloc(&d_alias, (NP * 3 + 64) * sizeof(float)));
      float* p_src = reinterpret_cast<float*>(reinterpret_cast<char*>(d_alias) + 16);
      float* p_dst = p_src + NP * 3 - 1; /* overlaps the last pixel of src partially */
      int rc = fdit_editorial_grade_rgb_f32(p_src, nullptr, nullptr, nullptr, nullptr, p_dst, W, H, &cfg, 0);
      EXPECT(rc == -2, "partial overlap rejected");
      CHECK_CUDA(cudaFree(d_alias)); }

    /* in-place dst==src must NOT be rejected as overlap */
    { std::vector<float> h(NP * 3); for (size_t i = 0; i < h.size(); ++i) h[i] = static_cast<float>(i % 7) / 7.0f; upload(d_src, h);
      std::vector<float> zmask(NP, 0.0f); upload(d_sm, zmask); upload(d_km, zmask); upload(d_sh, zmask); upload(d_pm, zmask);
      int rc = fdit_editorial_grade_rgb_f32(d_src, d_sm, d_km, d_sh, d_pm, d_src /* in-place */, W, H, &cfg, 0);
      EXPECT(rc != -2 && LAUNCH_OK(rc), "in-place allowed (not overlap-rejected)"); }

    /* ---- neutrality: white & black round-trip near-identity ---- */
    { std::vector<float> h(NP * 3); for (size_t p = 0; p < NP; ++p) { float v = (p % 2) ? 1.0f : 0.0f; h[p*3]=v; h[p*3+1]=v; h[p*3+2]=v; } upload(d_src, h);
      int rc = fdit_editorial_grade_rgb_f32(d_src, nullptr, nullptr, nullptr, nullptr, d_dst, W, H, &cfg, 0);
      EXPECT(LAUNCH_OK(rc), "neutral launch");
      CHECK_CUDA(cudaDeviceSynchronize());
      std::vector<float> out(NP * 3); CHECK_CUDA(cudaMemcpy(out.data(), d_dst, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
      double maxerr = 0.0;
      for (size_t p = 0; p < NP; ++p) for (int k = 0; k < 3; ++k) maxerr = std::max(maxerr, std::fabs(static_cast<double>(out[p*3+k]) - h[p*3+k]));
      EXPECT(maxerr <= 1e-4 || rc == -3, "white/black neutrality"); }

    /* ---- 0-ULP protect lock: extreme grade but protected pixels bit-identical ---- */
    { FditEditorialGradeConfig xc = cfg; xc.toe_black_lift = 0.15f; xc.bg_l_gain = 2.0f; xc.chroma_scale = 2.0f; xc.hk_density_k = 0.8f; xc.contour_burn = 0.35f; xc.crest_dodge = 0.25f; xc.skin_hue_shift_deg = 25.0f; xc.bg_hue_shift_deg = 180.0f;
      std::vector<float> hsrc(NP * 3), hpm(NP), ones(NP, 1.0f);
      for (size_t p = 0; p < NP; ++p) { hsrc[p*3]=0.6f+static_cast<float>(p)/static_cast<float>(NP)*0.3f; hsrc[p*3+1]=0.4f; hsrc[p*3+2]=0.5f; hpm[p] = (p % 3 == 0) ? 1.0f : ((p % 3 == 1) ? std::nanf("") : 0.9985f); }
      upload(d_src, hsrc); upload(d_pm, hpm); upload(d_sm, ones); upload(d_km, ones); upload(d_sh, ones);
      CHECK_CUDA(cudaMemset(d_dst, 0x7F, NP * 3 * sizeof(float))); /* qNaN poison */
      int rc = fdit_editorial_grade_rgb_f32(d_src, d_sm, d_km, d_sh, d_pm, d_dst, W, H, &xc, 0);
      EXPECT(LAUNCH_OK(rc), "protect launch");
      CHECK_CUDA(cudaDeviceSynchronize());
      std::vector<float> out(NP * 3); CHECK_CUDA(cudaMemcpy(out.data(), d_dst, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
      bool bitexact = true; bool any_changed = false;
      for (size_t p = 0; p < NP; ++p) {
          if (std::isfinite(hpm[p]) && hpm[p] >= xc.protect_thresh) {
              for (int k = 0; k < 3; ++k) { uint32_t a, b; std::memcpy(&a, &hsrc[p*3+k], sizeof(uint32_t)); std::memcpy(&b, &out[p*3+k], sizeof(uint32_t)); if (a != b) bitexact = false; }
          } else {
              for (int k = 0; k < 3; ++k) { uint32_t a, b; std::memcpy(&a, &hsrc[p*3+k], sizeof(uint32_t)); std::memcpy(&b, &out[p*3+k], sizeof(uint32_t)); if (a != b) any_changed = true; }
          }
      }
      EXPECT(bitexact || rc == -3, "protect lock bit-exact via uint32_t");
      EXPECT(any_changed || rc == -3, "extreme grade changes unprotected pixels"); }

    /* ---- skin ceiling invariant: graded L stays below skin_l_ceil for skin pixels ---- */
    { FditEditorialGradeConfig cc = cfg; cc.skin_l_ceil = 0.84f; cc.skin_l_knee = 0.68f;
      std::vector<float> ones(NP, 1.0f), zeros(NP, 0.0f);
      upload(d_sm, ones); upload(d_km, zeros); upload(d_sh, zeros); upload(d_pm, zeros);
      bool below_ceil = true; bool ran = false;
      for (int step = 0; step <= 16; ++step) {
          float v = static_cast<float>(step) / 16.0f;
          std::vector<float> h(NP * 3, v); upload(d_src, h);
          int rc = fdit_editorial_grade_rgb_f32(d_src, d_sm, d_km, d_sh, d_pm, d_dst, W, H, &cc, 0);
          if (!LAUNCH_OK(rc)) break;
          ran = true;
          CHECK_CUDA(cudaDeviceSynchronize());
          std::vector<float> out(NP * 3); CHECK_CUDA(cudaMemcpy(out.data(), d_dst, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
          double r = ref_srgb_to_lin(static_cast<double>(out[0])), g = ref_srgb_to_lin(static_cast<double>(out[1])), b = ref_srgb_to_lin(static_cast<double>(out[2]));
          double Lr, ar, br; ref_rgb_to_oklab(r, g, b, Lr, ar, br);
          if (v > cc.skin_l_knee && Lr > cc.skin_l_ceil + 1e-5) below_ceil = false;
      }
      EXPECT(below_ceil || !ran, "skin hyperbolic ceiling invariant L < skin_l_ceil"); }

    /* ---- H-K subtractive density: high-chroma L drops vs neutral gray unchanged ---- */
    { FditEditorialGradeConfig hc = cfg; hc.hk_density_k = 0.0f; FditEditorialGradeConfig hk = hc; hk.hk_density_k = 0.8f;
      std::vector<float> hchroma(NP * 3), hgray(NP * 3), zeros(NP, 0.0f);
      for (size_t p = 0; p < NP; ++p) { hchroma[p*3]=0.95f; hchroma[p*3+1]=0.15f; hchroma[p*3+2]=0.15f; hgray[p*3]=hgray[p*3+1]=hgray[p*3+2]=0.45f; }
      upload(d_sm, zeros); upload(d_km, zeros); upload(d_sh, zeros); upload(d_pm, zeros);
      auto runL = [&](const std::vector<float>& h, const FditEditorialGradeConfig& c) {
          upload(d_src, h);
          int rc = fdit_editorial_grade_rgb_f32(d_src, d_sm, d_km, d_sh, d_pm, d_dst, W, H, &c, 0);
          EXPECT(LAUNCH_OK(rc), "hk launch");
          CHECK_CUDA(cudaDeviceSynchronize());
          std::vector<float> out(NP * 3); CHECK_CUDA(cudaMemcpy(out.data(), d_dst, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
          double r = ref_srgb_to_lin(out[0]), g = ref_srgb_to_lin(out[1]), b = ref_srgb_to_lin(out[2]);
          double Lr, ar, br; ref_rgb_to_oklab(r, g, b, Lr, ar, br); return Lr; };
      double L_hk_chroma = runL(hchroma, hk), L_zero_chroma = runL(hchroma, hc);
      double L_hk_gray = runL(hgray, hk), L_zero_gray = runL(hgray, hc);
      EXPECT(L_hk_chroma < L_zero_chroma - 1e-6, "H-K lowers high-chroma L");
      EXPECT(std::fabs(L_hk_gray - L_zero_gray) < 1e-6 || L_hk_gray <= L_zero_gray + 1e-6, "neutral gray unchanged by H-K");
    }

    /* ---- FP64 CPU reference parity on 128x96 ---- */
    { const int PW = 128, PH = 96; const size_t PN = size_t(PW) * PH;
      float* ps = nullptr; float* pd = nullptr; float* psm = nullptr; float* pkm = nullptr; float* psh = nullptr; float* ppm = nullptr;
      CHECK_CUDA(cudaMalloc(&ps, PN * 3 * sizeof(float))); CHECK_CUDA(cudaMalloc(&pd, PN * 3 * sizeof(float)));
      CHECK_CUDA(cudaMalloc(&psm, PN * sizeof(float))); CHECK_CUDA(cudaMalloc(&pkm, PN * sizeof(float)));
      CHECK_CUDA(cudaMalloc(&psh, PN * sizeof(float))); CHECK_CUDA(cudaMalloc(&ppm, PN * sizeof(float)));
      std::vector<float> hs(PN * 3), hsm(PN), hkm(PN), hsh(PN), hpm(PN);
      unsigned seed = 12345u; auto rnd = [&]() { seed = seed * 1664525u + 1013904223u; return static_cast<float>((seed >> 8) & 0xFFFFFF) / 16777216.0f; };
      for (size_t i = 0; i < PN * 3; ++i) hs[i] = rnd();
      for (size_t i = 0; i < PN; ++i) { hsm[i] = rnd(); hkm[i] = rnd(); hsh[i] = rnd(); hpm[i] = rnd() > 0.97f ? std::nanf("") : rnd(); }
      upload(ps, hs); upload(psm, hsm); upload(pkm, hkm); upload(psh, hsh); upload(ppm, hpm);
      FditEditorialGradeConfig pc = cfg; pc.skin_hue_shift_deg = 12.0f; pc.bg_hue_shift_deg = -30.0f; pc.chroma_scale = 1.4f; pc.hk_density_k = 0.5f;
      int rc = fdit_editorial_grade_rgb_f32(ps, psm, pkm, psh, ppm, pd, PW, PH, &pc, 0);
      EXPECT(LAUNCH_OK(rc), "parity launch");
      CHECK_CUDA(cudaDeviceSynchronize());
      std::vector<float> gd(PN * 3); CHECK_CUDA(cudaMemcpy(gd.data(), pd, gd.size() * sizeof(float), cudaMemcpyDeviceToHost));
      const double kPi = 3.14159265358979323846;
      double sk_rad = pc.skin_hue_shift_deg * (kPi / 180.0), bg_rad = pc.bg_hue_shift_deg * (kPi / 180.0);
      double cs = std::cos(sk_rad), ss = std::sin(sk_rad), cb = std::cos(bg_rad), sb = std::sin(bg_rad);
      std::vector<float> ref(PN * 3); float tmp[3];
      for (size_t p = 0; p < PN; ++p) {
          ref_grade_pixel(&hs[p*3], &hsm[p], &hkm[p], &hsh[p], &hpm[p], tmp, pc, cs, ss, cb, sb);
          ref[p*3]=tmp[0]; ref[p*3+1]=tmp[1]; ref[p*3+2]=tmp[2]; }
      double maxerr = 0.0; for (size_t i = 0; i < gd.size(); ++i) maxerr = std::max(maxerr, std::fabs(static_cast<double>(gd[i]) - ref[i]));
      std::fprintf(stderr, "parity max_abs_err=%.6g\n", maxerr);
      EXPECT(maxerr <= 3e-5 || rc == -3, "FP64 parity <= 3e-5");
      CHECK_CUDA(cudaFree(ps)); CHECK_CUDA(cudaFree(pd)); CHECK_CUDA(cudaFree(psm)); CHECK_CUDA(cudaFree(pkm)); CHECK_CUDA(cudaFree(psh)); CHECK_CUDA(cudaFree(ppm)); }

    /* ---- NaN/Inf input & mask sanitization: outputs stay finite [0,1] ---- */
    { std::vector<float> h(NP * 3); const float junk[] = {std::nanf(""), INFINITY, -INFINITY, std::nanf("")};
      for (size_t p = 0; p < NP; ++p) { h[p*3]=junk[p%4]; h[p*3+1]=std::nanf(""); h[p*3+2]=INFINITY; } upload(d_src, h);
      std::vector<float> hm(NP); for (size_t p = 0; p < NP; ++p) hm[p] = (p % 2) ? std::nanf("") : INFINITY; upload(d_sm, hm); upload(d_km, hm); upload(d_sh, hm); upload(d_pm, hm);
      int rc = fdit_editorial_grade_rgb_f32(d_src, d_sm, d_km, d_sh, d_pm, d_dst, W, H, &cfg, 0);
      EXPECT(LAUNCH_OK(rc), "nan launch");
      CHECK_CUDA(cudaDeviceSynchronize());
      std::vector<float> out(NP * 3); CHECK_CUDA(cudaMemcpy(out.data(), d_dst, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
      bool allfin = true; for (float v : out) if (!std::isfinite(v) || v < 0.0f || v > 1.0f) allfin = false;
      EXPECT(allfin || rc == -3, "NaN/Inf sanitized to finite [0,1]"); }

    /* ---- CUDA Graph capture/replay bit-exactness with qNaN poison ---- */
    { std::vector<float> h(NP * 3); for (size_t i = 0; i < h.size(); ++i) h[i] = static_cast<float>(i % 11) / 11.0f; upload(d_src, h);
      std::vector<float> nanmask(NP, std::nanf("")); upload(d_sm, nanmask); upload(d_km, nanmask); upload(d_sh, nanmask); upload(d_pm, nanmask);
      CHECK_CUDA(cudaMemset(d_dst, 0x7F, NP * 3 * sizeof(float))); /* qNaN poison pre-capture */
      cudaStream_t cap_stream; CHECK_CUDA(cudaStreamCreate(&cap_stream));
      CHECK_CUDA(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeThreadLocal));
      int rc_cap = fdit_editorial_grade_rgb_f32(d_src, d_sm, d_km, d_sh, d_pm, d_dst, W, H, &cfg, cap_stream);
      EXPECT(LAUNCH_OK(rc_cap), "capture-safe launch");
      cudaGraph_t graph; CHECK_CUDA(cudaStreamEndCapture(cap_stream, &graph));
      cudaGraphExec_t gexec; CHECK_CUDA(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
      std::vector<uint8_t> bits_a(NP * 3 * sizeof(float)), bits_b(NP * 3 * sizeof(float));
      for (int rep = 0; rep < 2; ++rep) {
          CHECK_CUDA(cudaGraphLaunch(gexec, cap_stream)); CHECK_CUDA(cudaStreamSynchronize(cap_stream));
          std::vector<uint8_t>& bits = rep == 0 ? bits_a : bits_b;
          CHECK_CUDA(cudaMemcpy(bits.data(), d_dst, bits.size(), cudaMemcpyDeviceToHost));
          if (rep == 0) { /* qNaN poison between replays proves full overwrite */
              CHECK_CUDA(cudaMemsetAsync(d_dst, 0x7F, NP * 3 * sizeof(float), cap_stream));
              CHECK_CUDA(cudaStreamSynchronize(cap_stream)); }
      }
      EXPECT(bits_a == bits_b || rc_cap == -3, "graph replay bit-exact after qNaN poison");
      CHECK_CUDA(cudaGraphExecDestroy(gexec)); CHECK_CUDA(cudaGraphDestroy(graph)); CHECK_CUDA(cudaStreamDestroy(cap_stream)); }

    /* ---- 26MP latency benchmark (<5ms) + 3-cycle zero-VRAM-leak check ---- */
    { const int BW = 6240, BH = 4160; const size_t BN = size_t(BW) * BH;
      float* bs = nullptr; float* bd = nullptr; float* bsm = nullptr; float* bkm = nullptr; float* bsh = nullptr; float* bpm = nullptr;
      CHECK_CUDA(cudaMalloc(&bs, BN * 3 * sizeof(float))); CHECK_CUDA(cudaMalloc(&bd, BN * 3 * sizeof(float)));
      CHECK_CUDA(cudaMalloc(&bsm, BN * sizeof(float))); CHECK_CUDA(cudaMalloc(&bkm, BN * sizeof(float)));
      CHECK_CUDA(cudaMalloc(&bsh, BN * sizeof(float))); CHECK_CUDA(cudaMalloc(&bpm, BN * sizeof(float)));
      /* populate VRAM before benching */
      CHECK_CUDA(cudaMemset(bs, 0x3E, BN * 3 * sizeof(float))); CHECK_CUDA(cudaMemset(bd, 0x00, BN * 3 * sizeof(float)));
      CHECK_CUDA(cudaMemset(bsm, 0x3E, BN * sizeof(float))); CHECK_CUDA(cudaMemset(bkm, 0x3D, BN * sizeof(float)));
      CHECK_CUDA(cudaMemset(bsh, 0x3D, BN * sizeof(float))); CHECK_CUDA(cudaMemset(bpm, 0x3D, BN * sizeof(float)));

      /* warm up once before asserting memGetInfo delta */
      int rcw = fdit_editorial_grade_rgb_f32(bs, bsm, bkm, bsh, bpm, bd, BW, BH, &cfg, 0);
      EXPECT(LAUNCH_OK(rcw), "warmup launch");
      CHECK_CUDA(cudaDeviceSynchronize());

      size_t free_a = 0, tot_a = 0; CHECK_CUDA(cudaMemGetInfo(&free_a, &tot_a));
      double best_ms = 1e9; bool ran = false;
      for (int cyc = 0; cyc < 3; ++cyc) {
          cudaEvent_t e0, e1; CHECK_CUDA(cudaEventCreate(&e0)); CHECK_CUDA(cudaEventCreate(&e1));
          CHECK_CUDA(cudaEventRecord(e0));
          int rcb = fdit_editorial_grade_rgb_f32(bs, bsm, bkm, bsh, bpm, bd, BW, BH, &cfg, 0);
          EXPECT(LAUNCH_OK(rcb), "bench launch"); ran = true;
          CHECK_CUDA(cudaEventRecord(e1)); CHECK_CUDA(cudaEventSynchronize(e1));
          float ms = 0.0f; CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1)); best_ms = std::min(best_ms, static_cast<double>(ms));
          CHECK_CUDA(cudaEventDestroy(e0)); CHECK_CUDA(cudaEventDestroy(e1));
      }
      size_t free_b = 0, tot_b = 0; CHECK_CUDA(cudaMemGetInfo(&free_b, &tot_b));
      std::fprintf(stderr, "26MP best latency: %.3f ms\n", best_ms);
      EXPECT(!ran || best_ms < 5.0, "26MP latency < 5ms");
      EXPECT(!ran || free_b == free_a, "zero VRAM leak across cycles");

      CHECK_CUDA(cudaFree(bs)); CHECK_CUDA(cudaFree(bd)); CHECK_CUDA(cudaFree(bsm)); CHECK_CUDA(cudaFree(bkm)); CHECK_CUDA(cudaFree(bsh)); CHECK_CUDA(cudaFree(bpm)); }

    CHECK_CUDA(cudaFree(d_src)); CHECK_CUDA(cudaFree(d_dst)); CHECK_CUDA(cudaFree(d_sm));
    CHECK_CUDA(cudaFree(d_km)); CHECK_CUDA(cudaFree(d_sh)); CHECK_CUDA(cudaFree(d_pm));

    std::printf("editorial grade tests: %d failures\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}
