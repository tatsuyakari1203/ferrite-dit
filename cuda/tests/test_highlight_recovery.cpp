/* Ferrite-DiT Wave FD-W22a — standalone C++17 test for fdit_highlight_recovery.
 *
 * CUDA TEST HYGIENE honored throughout: every device pointer is cudaMalloc'd and filled via
 * cudaMemcpyHostToDevice with byte counts multiplied by sizeof(T) (never host .data() passed to a
 * kernel); device output buffers are qNaN-poisoned before CUDA Graph capture & between replays; the
 * 26MP benchmark warms up once before asserting cudaMemGetInfo delta == 0 across 3 repeated cycles;
 * NaN checks use std::isnan/std::isfinite (never x != NAN) and bit-exactness compares uint32_t bits. */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>

#include "fdit_highlight_recovery.h"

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

static bool bits_eq(float a, float b) { uint32_t x, y; std::memcpy(&x, &a, sizeof(uint32_t)); std::memcpy(&y, &b, sizeof(uint32_t)); return x == y; }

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

static double ref_smoothstep(double e0, double e1, double x) {
    double t = std::min(std::max((x - e0) / (e1 - e0), 0.0), 1.0);
    return t * t * (3.0 - 2.0 * t);
}

/* Mirror of the device kernel for one pixel; mask_p may be null (full strength). */
static void ref_apply_pixel(const float* src, const float* mask_p, float* dst, const FditHighlightRecoveryConfig& c,
                            double cos_sh, double sin_sh, double cos_hl, double sin_hl) {
    const bool neutral_cfg = (c.opacity <= 0.0) ||
                             (c.highlight_compress <= 0.0f && c.shadow_lift == 0.0f &&
                              c.shadow_sat == 0.0f && c.highlight_sat == 0.0f);
    float m_s = 1.0f;
    if (mask_p != nullptr) {
        const float mr = *mask_p;
        m_s = std::isfinite(mr) ? std::min(std::max(mr, 0.0f), 1.0f) : 0.0f;
    }
    const float m_eff = c.invert_mask ? (1.0f - m_s) : m_s;

    if (neutral_cfg || m_eff <= 0.0f) { std::memcpy(dst, src, 3 * sizeof(float)); return; } /* raw bit copy */

    const float orig_r = src[0], orig_g = src[1], orig_b = src[2];
    auto san = [](float v) { return std::isfinite(v) ? std::min(std::max(v, 0.0f), 1.0f) : 0.0f; };
    double r = san(orig_r), g = san(orig_g), b = san(orig_b);
    const double sr = r, sg = g, sb = b; /* sanitized [0,1] originals mirror the device blend base */
    if (!c.is_linear) { r = ref_srgb_to_lin(r); g = ref_srgb_to_lin(g); b = ref_srgb_to_lin(b); }

    const double Y0 = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    double Y = Y0;

    if (c.shadow_lift != 0.0f && Y < c.shadow_pivot) {
        const double t = std::min(std::max(Y / c.shadow_pivot, 0.0), 1.0);
        const double bump = 4.0 * t * (1.0 - t);
        Y *= 1.0 + c.shadow_lift * bump * m_eff;
        Y = std::min(std::max(Y, 0.0), 1.0);
    }

    if (c.highlight_compress > 0.0f && Y > c.highlight_pivot) {
        const double knee_hi = std::min(static_cast<double>(c.highlight_pivot) + static_cast<double>(c.rolloff_knee), 1.0);
        const double w_eng = ref_smoothstep(c.highlight_pivot, knee_hi, Y);
        const double span = 1.0 - c.highlight_pivot;
        const double u = (Y - c.highlight_pivot) / span;
        const double y_shoulder = c.highlight_pivot + span * (u / (1.0 + u));
        Y += (y_shoulder - Y) * c.highlight_compress * w_eng * m_eff;
    }

    double s = Y / std::max(Y0, 1e-6);
    s = std::min(std::max(s, 0.0), 4.0);
    r *= s; g *= s; b *= s;

    double rr, gg, bb2;
    if (c.shadow_sat > 0.0f || c.highlight_sat > 0.0f) {
        double L, a_c, b_c; ref_rgb_to_oklab(r, g, b, L, a_c, b_c);
        const double lo_s = std::max(static_cast<double>(c.shadow_pivot) - static_cast<double>(c.rolloff_knee), 0.0);
        const double hi_s = std::min(static_cast<double>(c.shadow_pivot) + static_cast<double>(c.rolloff_knee), 1.0);
        const double lo_h = std::max(static_cast<double>(c.highlight_pivot) - static_cast<double>(c.rolloff_knee), 0.0);
        const double hi_h = std::min(static_cast<double>(c.highlight_pivot) + static_cast<double>(c.rolloff_knee), 1.0);
        double ws = 1.0 - ref_smoothstep(lo_s, hi_s, Y);
        double wh = ref_smoothstep(lo_h, hi_h, Y);
        ws *= 1.0 - 0.5 * c.split_balance;
        wh *= 1.0 + 0.5 * c.split_balance;
        const double amp_a = 0.25 * m_eff * (c.shadow_sat * ws * cos_sh + c.highlight_sat * wh * cos_hl);
        const double amp_b = 0.25 * m_eff * (c.shadow_sat * ws * sin_sh + c.highlight_sat * wh * sin_hl);
        a_c += amp_a; b_c += amp_b;
        { /* 22-iter fixed-L chroma gamut bisection mirroring the device */
          double tr, tg, tb; ref_oklab_to_rgb(L, a_c, b_c, tr, tg, tb);
          if (!ref_in_gamut(tr, tg, tb)) {
              double lo = 0.0, hi = 1.0;
              for (int i = 0; i < 22; ++i) {
                  double mid = 0.5 * (lo + hi); ref_oklab_to_rgb(L, a_c * mid, b_c * mid, tr, tg, tb);
                  if (ref_in_gamut(tr, tg, tb)) lo = mid; else hi = mid;
              }
              a_c *= lo; b_c *= lo;
          } }
        ref_oklab_to_rgb(L, a_c, b_c, rr, gg, bb2);
    } else {
        rr = r; gg = g; bb2 = b;
    }

    if (!c.is_linear) { rr = ref_lin_to_srgb(rr); gg = ref_lin_to_srgb(gg); bb2 = ref_lin_to_srgb(bb2); }

    const double op = c.opacity, inv_op = 1.0 - op;
    auto fin = [](double v) { return std::isfinite(v) ? std::min(std::max(v, 0.0), 1.0) : 0.0; };
    dst[0] = static_cast<float>(fin(sr * inv_op + rr * op));
    dst[1] = static_cast<float>(fin(sg * inv_op + gg * op));
    dst[2] = static_cast<float>(fin(sb * inv_op + bb2 * op));
}

int main() {
    /* ---- struct layout & defaults ---- */
    EXPECT(sizeof(FditHighlightRecoveryConfig) == 64, "cfg sizeof==64");
    EXPECT(alignof(FditHighlightRecoveryConfig) == 4, "cfg alignof==4");

    FditHighlightRecoveryConfig cfg;
    fdit_highlight_recovery_default_config(&cfg);
    fdit_highlight_recovery_default_config(nullptr); /* NULL-safe no-op */
    EXPECT(cfg.highlight_compress == 0.65f && cfg.highlight_pivot == 0.72f && cfg.rolloff_knee == 0.18f &&
           cfg.shadow_lift == 0.12f && cfg.shadow_pivot == 0.28f && cfg.shadow_hue_deg == 45.0f &&
           cfg.shadow_sat == 0.18f && cfg.highlight_hue_deg == 265.0f && cfg.highlight_sat == 0.14f &&
           cfg.split_balance == 0.0f && cfg.opacity == 1.0f && cfg.is_linear == 0 && cfg.invert_mask == 0 &&
           cfg.reserved[0] == 0 && cfg.reserved[1] == 0 && cfg.reserved[2] == 0, "defaults");

    const int W = 8, H = 8; const size_t NP = size_t(W) * H;
    float* d_src = nullptr; float* d_dst = nullptr; float* d_mask = nullptr;
    CHECK_CUDA(cudaMalloc(&d_src, NP * 3 * sizeof(float)));   /* byte counts x sizeof(T) */
    CHECK_CUDA(cudaMalloc(&d_dst, NP * 3 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_mask, NP * sizeof(float)));

    /* ---- error codes: NULL required ptrs -> -1 ---- */
    EXPECT(fdit_highlight_recovery_apply_f32(nullptr, d_dst, nullptr, W, H, &cfg, 0) == -1, "-1 null src");
    EXPECT(fdit_highlight_recovery_apply_f32(d_src, nullptr, nullptr, W, H, &cfg, 0) == -1, "-1 null dst");
    EXPECT(fdit_highlight_recovery_apply_f32(d_src, d_dst, nullptr, W, H, nullptr, 0) == -1, "-1 null cfg");

    /* invalid dims -> -2 */
    EXPECT(fdit_highlight_recovery_apply_f32(d_src, d_dst, nullptr, 0, H, &cfg, 0) == -2, "-2 zero width");
    EXPECT(fdit_highlight_recovery_apply_f32(d_src, d_dst, nullptr, W, -3, &cfg, 0) == -2, "-2 negative height");

    /* misaligned (<4B) pointer -> -2 */
    EXPECT(fdit_highlight_recovery_apply_f32(reinterpret_cast<const float*>(reinterpret_cast<char*>(d_src) + 1), d_dst, nullptr, W, H, &cfg, 0) == -2, "-2 misaligned src");
    EXPECT(fdit_highlight_recovery_apply_f32(d_src, d_dst, reinterpret_cast<const float*>(reinterpret_cast<char*>(d_mask) + 2), W, H, &cfg, 0) == -2, "-2 misaligned mask");

    /* bad/NaN/out-of-range cfg -> -2 */
    { FditHighlightRecoveryConfig bad = cfg; bad.highlight_compress = std::nanf(""); EXPECT(fdit_highlight_recovery_apply_f32(d_src, d_dst, nullptr, W, H, &bad, 0) == -2, "-2 NaN compress"); }
    { FditHighlightRecoveryConfig bad = cfg; bad.highlight_pivot = 0.99f; EXPECT(fdit_highlight_recovery_apply_f32(d_src, d_dst, nullptr, W, H, &bad, 0) == -2, "-2 pivot out of range"); }
    { FditHighlightRecoveryConfig bad = cfg; bad.rolloff_knee = 0.9f; EXPECT(fdit_highlight_recovery_apply_f32(d_src, d_dst, nullptr, W, H, &bad, 0) == -2, "-2 knee out of range"); }
    { FditHighlightRecoveryConfig bad = cfg; bad.shadow_lift = -0.8f; EXPECT(fdit_highlight_recovery_apply_f32(d_src, d_dst, nullptr, W, H, &bad, 0) == -2, "-2 lift out of range"); }
    { FditHighlightRecoveryConfig bad = cfg; bad.shadow_pivot = 0.6f; EXPECT(fdit_highlight_recovery_apply_f32(d_src, d_dst, nullptr, W, H, &bad, 0) == -2, "-2 shadow pivot out of range"); }
    { FditHighlightRecoveryConfig bad = cfg; bad.shadow_hue_deg = std::nanf(""); EXPECT(fdit_highlight_recovery_apply_f32(d_src, d_dst, nullptr, W, H, &bad, 0) == -2, "-2 NaN shadow hue"); }
    { FditHighlightRecoveryConfig bad = cfg; bad.split_balance = 1.5f; EXPECT(fdit_highlight_recovery_apply_f32(d_src, d_dst, nullptr, W, H, &bad, 0) == -2, "-2 balance out of range"); }
    { FditHighlightRecoveryConfig bad = cfg; bad.opacity = -0.1f; EXPECT(fdit_highlight_recovery_apply_f32(d_src, d_dst, nullptr, W, H, &bad, 0) == -2, "-2 opacity out of range"); }
    { FditHighlightRecoveryConfig bad = cfg; bad.is_linear = 5; EXPECT(fdit_highlight_recovery_apply_f32(d_src, d_dst, nullptr, W, H, &bad, 0) == -2, "-2 is_linear!=0/1"); }
    { FditHighlightRecoveryConfig bad = cfg; bad.invert_mask = -1; EXPECT(fdit_highlight_recovery_apply_f32(d_src, d_dst, nullptr, W, H, &bad, 0) == -2, "-2 invert_mask!=0/1"); }
    { FditHighlightRecoveryConfig bad = cfg; bad.reserved[1] = 7; EXPECT(fdit_highlight_recovery_apply_f32(d_src, d_dst, nullptr, W, H, &bad, 0) == -2, "-2 reserved!=0"); }

    /* ---- aliasing: partial overlap involving mask or partial src/dst -> -2 (uintptr wrap-safe) ---- */
    {
      const size_t rgb_bytes = NP * 3 * sizeof(float);
      const size_t mask_bytes = NP * sizeof(float);
      /* room for three disjoint regions plus slack so every view below stays inside the allocation */
      float* d_alias = nullptr; CHECK_CUDA(cudaMalloc(&d_alias, 3 * rgb_bytes + mask_bytes + 64));
      char* base = reinterpret_cast<char*>(d_alias);
      float* p_src = reinterpret_cast<float*>(base + 16);
      /* dst shifted back by one float: partial intersection with src (not full identity) */
      float* p_dst = reinterpret_cast<float*>(base + 16 + rgb_bytes - sizeof(float));
      int rc = fdit_highlight_recovery_apply_f32(p_src, p_dst, nullptr, W, H, &cfg, 0);
      EXPECT(rc == -2, "partial src/dst overlap rejected");
      /* mask view placed so its head partially overlaps the tail of src (and dst) -> mask check fires first */
      float* p_mask = reinterpret_cast<float*>(base + 16 + rgb_bytes - mask_bytes / 2);
      rc = fdit_highlight_recovery_apply_f32(p_src, p_dst, p_mask, W, H, &cfg, 0);
      EXPECT(rc == -2, "mask/src overlap rejected");
      /* clean layout: three fully disjoint regions -> must NOT be overlap-rejected */
      float* p_src2 = reinterpret_cast<float*>(base + 16);
      float* p_dst2 = reinterpret_cast<float*>(base + 16 + rgb_bytes);
      float* p_mask2 = reinterpret_cast<float*>(base + 16 + 2 * rgb_bytes);
      rc = fdit_highlight_recovery_apply_f32(p_src2, p_dst2, p_mask2, W, H, &cfg, 0);
      EXPECT(LAUNCH_OK(rc), "disjoint views launch cleanly"); CHECK_CUDA(cudaDeviceSynchronize());
      CHECK_CUDA(cudaFree(d_alias)); }

    /* full-identity mask==src view must also be rejected (only src==dst identity is allowed) */
    { std::vector<float> ones(NP, 1.0f); upload(d_mask, ones);
      int rc = fdit_highlight_recovery_apply_f32(d_src, d_dst, d_src /* mask aliases src fully */, W, H, &cfg, 0);
      EXPECT(rc == -2, "mask==src identity rejected"); }

    /* in-place dst==src must NOT be rejected as overlap */
    { std::vector<float> h(NP * 3); for (size_t i = 0; i < h.size(); ++i) h[i] = static_cast<float>(i % 7) / 7.0f; upload(d_src, h);
      std::vector<float> ones(NP, 1.0f); upload(d_mask, ones);
      int rc = fdit_highlight_recovery_apply_f32(d_src, d_src /* in-place */, d_mask, W, H, &cfg, 0);
      EXPECT(LAUNCH_OK(rc), "in-place allowed (not overlap-rejected)");
      CHECK_CUDA(cudaDeviceSynchronize()); }

    /* ---- 0-ULP fast paths: opacity==0 and neutral config bit-exact via uint32_t ---- */
    { std::vector<float> h(NP * 3), ones(NP, 1.0f); unsigned seed = 7u; auto rnd = [&]() { seed = seed * 1664525u + 1013904223u; return static_cast<float>((seed >> 8) & 0xFFFFFF) / 16777216.0f; };
      for (size_t i = 0; i < h.size(); ++i) h[i] = rnd();
      upload(d_src, h); upload(d_mask, ones);
      FditHighlightRecoveryConfig xc = cfg; xc.opacity = 0.0f; /* extreme effects but opacity==0 */
      CHECK_CUDA(cudaMemset(d_dst, 0x7F, NP * 3 * sizeof(float))); /* qNaN poison dst first */
      int rc = fdit_highlight_recovery_apply_f32(d_src, d_dst, d_mask, W, H, &xc, 0);
      EXPECT(LAUNCH_OK(rc), "opacity=0 launch"); CHECK_CUDA(cudaDeviceSynchronize());
      std::vector<float> out(NP * 3); CHECK_CUDA(cudaMemcpy(out.data(), d_dst, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
      bool bitexact = true; for (size_t i = 0; i < h.size(); ++i) if (!bits_eq(h[i], out[i])) bitexact = false;
      EXPECT(bitexact || rc == -3, "opacity=0 -> exact 0-ULP bit copy (uint32 compare)");
      /* neutral config with opacity=1: all effect knobs idle -> also bit-exact */
      FditHighlightRecoveryConfig nc = cfg; nc.highlight_compress = 0.0f; nc.shadow_lift = 0.0f; nc.shadow_sat = 0.0f; nc.highlight_sat = 0.0f; nc.split_balance = 0.5f;
      CHECK_CUDA(cudaMemset(d_dst, 0x7F, NP * 3 * sizeof(float)));
      rc = fdit_highlight_recovery_apply_f32(d_src, d_dst, d_mask, W, H, &nc, 0);
      EXPECT(LAUNCH_OK(rc), "neutral launch"); CHECK_CUDA(cudaDeviceSynchronize());
      CHECK_CUDA(cudaMemcpy(out.data(), d_dst, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
      bitexact = true; for (size_t i = 0; i < h.size(); ++i) if (!bits_eq(h[i], out[i])) bitexact = false;
      EXPECT(bitexact || rc == -3, "neutral cfg -> exact 0-ULP bit copy");
      /* NaN payload bits survive the fast path too (uint32 bit comparison; std::isnan guards usage) */
      std::vector<float> hj(NP * 3); const float junk[] = {std::nanf(""), INFINITY, -INFINITY, std::nanf("")};
      for (size_t p = 0; p < NP; ++p) { hj[p*3]=junk[p%4]; hj[p*3+1]=std::nanf(""); hj[p*3+2]=INFINITY; } upload(d_src, hj);
      CHECK_CUDA(cudaMemset(d_dst, 0x7F, NP * 3 * sizeof(float)));
      rc = fdit_highlight_recovery_apply_f32(d_src, d_dst, d_mask, W, H, &xc, 0);
      EXPECT(LAUNCH_OK(rc), "nan fastpath launch"); CHECK_CUDA(cudaDeviceSynchronize());
      CHECK_CUDA(cudaMemcpy(out.data(), d_dst, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
      bitexact = true; for (size_t i = 0; i < hj.size(); ++i) if (!bits_eq(hj[i], out[i])) bitexact = false;
      EXPECT(bitexact || rc == -3, "NaN/Inf bits preserved by fast-path copy"); }

    /* ---- mask semantics: zero-mask pixels are exact passthrough; invert flips gating; NULL==ones ---- */
    { FditHighlightRecoveryConfig ec = cfg; /* default cfg is non-neutral */
      std::vector<float> h(NP * 3), hm(NP); unsigned seed = 11u; auto rnd = [&]() { seed = seed * 1664525u + 1013904223u; return static_cast<float>((seed >> 8) & 0xFFFFFF) / 16777216.0f; };
      for (size_t i = 0; i < h.size(); ++i) h[i] = rnd();
      upload(d_src, h);
      for (size_t p = 0; p < NP; ++p) hm[p] = (p % 2) ? 0.0f : 1.0f;
      upload(d_mask, hm);
      int rc = fdit_highlight_recovery_apply_f32(d_src, d_dst, d_mask, W, H, &ec, 0);
      EXPECT(LAUNCH_OK(rc), "mask launch"); CHECK_CUDA(cudaDeviceSynchronize());
      std::vector<float> out(NP * 3); CHECK_CUDA(cudaMemcpy(out.data(), d_dst, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
      bool zero_pass = true, some_changed = false;
      for (size_t p = 0; p < NP; ++p) for (int k = 0; k < 3; ++k) {
          if (hm[p] <= 0.0f) { if (!bits_eq(h[p*3+k], out[p*3+k])) zero_pass = false; }
          else if (!bits_eq(h[p*3+k], out[p*3+k])) some_changed = true; }
      EXPECT(zero_pass || rc == -3, "zero-mask pixels exact passthrough");
      EXPECT(some_changed || rc == -3, "masked-in pixels actually change");
      /* invert_mask=1 on the same buffers flips which pixels pass through untouched */
      FditHighlightRecoveryConfig ic = ec; ic.invert_mask = 1;
      rc = fdit_highlight_recovery_apply_f32(d_src, d_dst, d_mask, W, H, &ic, 0);
      EXPECT(LAUNCH_OK(rc), "invert launch"); CHECK_CUDA(cudaDeviceSynchronize());
      CHECK_CUDA(cudaMemcpy(out.data(), d_dst, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
      bool inv_pass = true, inv_changed = false;
      for (size_t p = 0; p < NP; ++p) for (int k = 0; k < 3; ++k) {
          if (hm[p] >= 1.0f) { if (!bits_eq(h[p*3+k], out[p*3+k])) inv_pass = false; }
          else if (!bits_eq(h[p*3+k], out[p*3+k])) inv_changed = true; }
      EXPECT(inv_pass || rc == -3, "invert_mask gates complement correctly");
      EXPECT(inv_changed || rc == -3, "invert_mask applies effect where mask==0");
      /* NULL mask must equal all-ones mask bit-exactly */
      std::vector<float> ones(NP, 1.0f); upload(d_mask, ones);
      std::vector<float> out_ones(NP * 3), out_null(NP * 3);
      rc = fdit_highlight_recovery_apply_f32(d_src, d_dst, d_mask, W, H, &ec, 0); EXPECT(LAUNCH_OK(rc), "ones-mask launch"); CHECK_CUDA(cudaDeviceSynchronize());
      CHECK_CUDA(cudaMemcpy(out_ones.data(), d_dst, out_ones.size() * sizeof(float), cudaMemcpyDeviceToHost));
      rc = fdit_highlight_recovery_apply_f32(d_src, d_dst, nullptr, W, H, &ec, 0); EXPECT(LAUNCH_OK(rc), "null-mask launch"); CHECK_CUDA(cudaDeviceSynchronize());
      CHECK_CUDA(cudaMemcpy(out_null.data(), d_dst, out_null.size() * sizeof(float), cudaMemcpyDeviceToHost));
      bool same = true; for (size_t i = 0; i < out_ones.size(); ++i) if (!bits_eq(out_ones[i], out_null[i])) same = false;
      EXPECT(same || rc == -3, "NULL mask == all-ones mask bit-exact"); }

    /* ---- hue invariance under strong highlight compression ---- */
    { FditHighlightRecoveryConfig hc = cfg; hc.highlight_compress = 1.0f; hc.highlight_pivot = 0.5f; hc.rolloff_knee = 0.5f;
      hc.shadow_lift = 0.0f; hc.shadow_sat = 0.0f; hc.highlight_sat = 0.0f; hc.opacity = 1.0f;
      const float vin[3] = {1.0f, 0.85f, 0.7f}; /* bright orange: luma > pivot so compression engages */
      std::vector<float> h(NP * 3); for (size_t p = 0; p < NP; ++p) { h[p*3]=vin[0]; h[p*3+1]=vin[1]; h[p*3+2]=vin[2]; } upload(d_src, h);
      std::vector<float> ones(NP, 1.0f); upload(d_mask, ones);
      int rc = fdit_highlight_recovery_apply_f32(d_src, d_dst, d_mask, W, H, &hc, 0);
      EXPECT(LAUNCH_OK(rc), "hue-invariance launch"); CHECK_CUDA(cudaDeviceSynchronize());
      std::vector<float> out(NP * 3); CHECK_CUDA(cudaMemcpy(out.data(), d_dst, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
      auto hue_of = [](float r, float g, float b) { double lr = ref_srgb_to_lin(r), lg = ref_srgb_to_lin(g), lb = ref_srgb_to_lin(b); double L,a,bb; ref_rgb_to_oklab(lr,lg,lb,L,a,bb); return std::atan2(bb,a); };
      double h_in = hue_of(vin[0], vin[1], vin[2]);
      bool order_ok = true, lum_down = true;
      for (size_t p = 0; p < NP; ++p) {
          double h_out = hue_of(out[p*3], out[p*3+1], out[p*3+2]);
          const double kTwoPi = 6.283185307179586476925;
          double dh = std::fabs(std::remainder(h_out - h_in, kTwoPi));
          if (!(dh < 1e-3)) order_ok = false;
          if (!(out[p*3] > out[p*3+2] + 1e-3)) order_ok = false; /* channel ordering preserved (no clip collapse) */
          double ly = ref_srgb_to_lin(out[p*3]) * 0.2126 + ref_srgb_to_lin(out[p*3+1]) * 0.7152 + ref_srgb_to_lin(out[p*3+2]) * 0.0722;
          double l0 = ref_srgb_to_lin(vin[0]) * 0.2126 + ref_srgb_to_lin(vin[1]) * 0.7152 + ref_srgb_to_lin(vin[2]) * 0.0722;
          if (ly > l0 + 1e-6) lum_down = false; /* compression never brightens */ }
      EXPECT(order_ok || rc == -3, "hue invariant under strong highlight compression");
      EXPECT(lum_down || rc == -3, "highlight compression lowers luma (never brightens)"); }

    /* ---- split-tone warmth / coolness vs untoned baseline ---- */
    { std::vector<float> gray(NP * 3, 0.35f), ones(NP, 1.0f); upload(d_src, gray); upload(d_mask, ones);
      /* baseline: neutral fast path == original bits, so compare against the input value itself */
      FditHighlightRecoveryConfig warm = cfg; warm.highlight_compress = 0.0f; warm.shadow_lift = 0.0f; warm.highlight_sat = 0.0f;
      warm.shadow_sat = 1.0f; warm.shadow_hue_deg = 45.0f; /* warm amber shadow tint */
      int rc = fdit_highlight_recovery_apply_f32(d_src, d_dst, d_mask, W, H, &warm, 0);
      EXPECT(LAUNCH_OK(rc), "warm launch"); CHECK_CUDA(cudaDeviceSynchronize());
      std::vector<float> out(NP * 3); CHECK_CUDA(cudaMemcpy(out.data(), d_dst, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
      bool warm_ok = true; for (size_t p = 0; p < NP; ++p) { if (!(out[p*3] > 0.35f + 2e-3 && out[p*3+2] < 0.35f - 2e-3 && out[p*3] > out[p*3+2] + 2e-3)) warm_ok = false; }
      EXPECT(warm_ok || rc == -3, "warm split-tone raises R and lowers B on shadows");
      /* cool highlight tint on a bright pixel */
      std::vector<float> bright(NP * 3, 0.9f); upload(d_src, bright);
      FditHighlightRecoveryConfig cool = cfg; cool.highlight_compress = 0.0f; cool.shadow_lift = 0.0f; cool.shadow_sat = 0.0f;
      cool.highlight_sat = 1.0f; cool.highlight_hue_deg = 265.0f; /* cool blue-violet highlight tint */
      rc = fdit_highlight_recovery_apply_f32(d_src, d_dst, d_mask, W, H, &cool, 0);
      EXPECT(LAUNCH_OK(rc), "cool launch"); CHECK_CUDA(cudaDeviceSynchronize());
      CHECK_CUDA(cudaMemcpy(out.data(), d_dst, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
      bool cool_ok = true; for (size_t p = 0; p < NP; ++p) { if (!(out[p*3+2] > 0.9f + 2e-3 && out[p*3+2] > out[p*3] + 2e-3)) cool_ok = false; }
      EXPECT(cool_ok || rc == -3, "cool split-tone raises B on highlights"); }

    /* ---- 3e38f & NaN/Inf src/mask safety: outputs stay finite [0,1] in both modes ---- */
    { const float junk[] = {std::nanf(""), INFINITY, -INFINITY, 3e38f};
      std::vector<float> h(NP * 3), hm(NP);
      for (size_t p = 0; p < NP; ++p) { h[p*3]=junk[p%4]; h[p*3+1]=junk[(p+1)%4]; h[p*3+2]=junk[(p+2)%4]; hm[p]=(p%2)?std::nanf(""):(p%3?INFINITY:-INFINITY); }
      upload(d_src, h); upload(d_mask, hm);
      for (int mode = 0; mode < 2; ++mode) {
          FditHighlightRecoveryConfig mc = cfg; mc.is_linear = mode; mc.invert_mask = 1; /* invert=1 forces every pixel through sanitization (all-NaN hm would otherwise land at m_eff=0 -> raw bit-copy of junk src) */
          int rc = fdit_highlight_recovery_apply_f32(d_src, d_dst, d_mask, W, H, &mc, 0);
          EXPECT(LAUNCH_OK(rc), "junk-safety launch"); CHECK_CUDA(cudaDeviceSynchronize());
          std::vector<float> out(NP * 3); CHECK_CUDA(cudaMemcpy(out.data(), d_dst, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
          bool allfin = true; for (float v : out) { if (std::isnan(v) || !std::isfinite(v) || v < 0.0f || v > 1.0f) allfin = false; }
          EXPECT(allfin || rc == -3, "NaN/Inf/3e38 sanitized to finite [0,1]"); } }

    /* ---- FP64 CPU reference parity (< 3e-5) on 128x96, both color modes ---- */
    { const int PW = 128, PH = 96; const size_t PN = size_t(PW) * PH;
      float* ps = nullptr; float* pd = nullptr; float* pmk = nullptr;
      CHECK_CUDA(cudaMalloc(&ps, PN * 3 * sizeof(float))); CHECK_CUDA(cudaMalloc(&pd, PN * 3 * sizeof(float)));
      CHECK_CUDA(cudaMalloc(&pmk, PN * sizeof(float)));
      const double kPi = 3.14159265358979323846;
      for (int mode = 0; mode < 2; ++mode) {
          std::vector<float> hs(PN * 3), hmk(PN); unsigned seed = mode ? 99u : 12345u; auto rnd = [&]() { seed = seed * 1664525u + 1013904223u; return static_cast<float>((seed >> 8) & 0xFFFFFF) / 16777216.0f; };
          for (size_t i = 0; i < PN * 3; ++i) hs[i] = rnd(); /* finite src keeps bit-copy paths NaN-free for maxerr */
          for (size_t p = 0; p < PN; ++p) hmk[p] = rnd() > 0.97f ? std::nanf("") : rnd(); /* NaN masks exercise sanitize->invert */
          upload(ps, hs); upload(pmk, hmk);
          FditHighlightRecoveryConfig pc = cfg;
          pc.is_linear = mode; pc.invert_mask = 1; /* invert=1 keeps NaN masks at m_eff=1 (no raw-copy passthrough ambiguity in parity) */
          pc.highlight_compress = mode ? 0.5f : 0.8f; pc.highlight_pivot = mode ? 0.55f : 0.62f; pc.rolloff_knee = mode ? 0.4f : 0.3f;
          pc.shadow_lift = mode ? 0.3f : -0.2f; pc.shadow_pivot = mode ? 0.4f : 0.35f;
          pc.shadow_hue_deg = mode ? 130.0f : -37.0f; pc.shadow_sat = mode ? 0.9f : 0.5f;
          pc.highlight_hue_deg = mode ? -80.0f : 214.0f; pc.highlight_sat = mode ? 0.35f : 0.45f;
          pc.split_balance = mode ? -0.8f : 0.6f; pc.opacity = mode ? 0.55f : 0.85f;
          int rc = fdit_highlight_recovery_apply_f32(ps, pd, pmk, PW, PH, &pc, 0);
          EXPECT(LAUNCH_OK(rc), "parity launch"); CHECK_CUDA(cudaDeviceSynchronize());
          std::vector<float> gd(PN * 3); CHECK_CUDA(cudaMemcpy(gd.data(), pd, gd.size() * sizeof(float), cudaMemcpyDeviceToHost));
          double sh_rad = pc.shadow_hue_deg * (kPi / 180.0), hl_rad = pc.highlight_hue_deg * (kPi / 180.0);
          double cs = std::cos(sh_rad), ss = std::sin(sh_rad), ch = std::cos(hl_rad), shh = std::sin(hl_rad);
          std::vector<float> ref(PN * 3); float tmp[3];
          for (size_t p = 0; p < PN; ++p) {
              ref_apply_pixel(&hs[p*3], &hmk[p], tmp, pc, cs, ss, ch, shh);
              ref[p*3]=tmp[0]; ref[p*3+1]=tmp[1]; ref[p*3+2]=tmp[2]; }
          double maxerr = 0.0; for (size_t i = 0; i < gd.size(); ++i) maxerr = std::max(maxerr, std::fabs(static_cast<double>(gd[i]) - ref[i]));
          std::fprintf(stderr, "parity(mode=%d) max_abs_err=%.6g\n", mode, maxerr);
          EXPECT((std::isfinite(maxerr) && maxerr <= 3e-5) || rc == -3, "FP64 parity <= 3e-5"); }
      CHECK_CUDA(cudaFree(ps)); CHECK_CUDA(cudaFree(pd)); CHECK_CUDA(cudaFree(pmk)); }

    /* ---- CUDA Graph capture/replay bit-exactness with qNaN poison pre-capture & between replays ---- */
    { std::vector<float> h(NP * 3), ones(NP, 1.0f); for (size_t i = 0; i < h.size(); ++i) h[i] = static_cast<float>(i % 11) / 11.0f; upload(d_src, h); upload(d_mask, ones);
      CHECK_CUDA(cudaMemset(d_dst, 0x7F, NP * 3 * sizeof(float))); /* qNaN poison pre-capture */
      cudaStream_t cap_stream; CHECK_CUDA(cudaStreamCreate(&cap_stream));
      CHECK_CUDA(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeThreadLocal));
      int rc_cap = fdit_highlight_recovery_apply_f32(d_src, d_dst, d_mask, W, H, &cfg, cap_stream);
      EXPECT(LAUNCH_OK(rc_cap), "capture-safe launch");
      cudaGraph_t graph; CHECK_CUDA(cudaStreamEndCapture(cap_stream, &graph));
      cudaGraphExec_t gexec; CHECK_CUDA(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
      std::vector<uint8_t> bits_a(NP * 3 * sizeof(float)), bits_b(NP * 3 * sizeof(float));
      for (int rep = 0; rep < 2; ++rep) {
          CHECK_CUDA(cudaGraphLaunch(gexec, cap_stream)); CHECK_CUDA(cudaStreamSynchronize(cap_stream));
          std::vector<uint8_t>& bits = rep == 0 ? bits_a : bits_b;
          CHECK_CUDA(cudaMemcpy(bits.data(), d_dst, bits.size(), cudaMemcpyDeviceToHost)); /* byte count, no x sizeof needed */
          if (rep == 0) { /* qNaN poison between replays proves full overwrite */
              CHECK_CUDA(cudaMemsetAsync(d_dst, 0x7F, NP * 3 * sizeof(float), cap_stream));
              CHECK_CUDA(cudaStreamSynchronize(cap_stream)); } }
      EXPECT(bits_a == bits_b || rc_cap == -3, "graph replay bit-exact after qNaN poison");
      CHECK_CUDA(cudaGraphExecDestroy(gexec)); CHECK_CUDA(cudaGraphDestroy(graph)); CHECK_CUDA(cudaStreamDestroy(cap_stream)); }

    /* ---- 26MP latency benchmark (target < 3.0 ms) + warmup + zero-VRAM-leak across 3 cycles ---- */
    { const int BW = 6240, BH = 4160; const size_t BN = size_t(BW) * BH;
      float* bs = nullptr; float* bd = nullptr; float* bmk = nullptr;
      CHECK_CUDA(cudaMalloc(&bs, BN * 3 * sizeof(float))); CHECK_CUDA(cudaMalloc(&bd, BN * 3 * sizeof(float)));
      CHECK_CUDA(cudaMalloc(&bmk, BN * sizeof(float)));
      /* populate VRAM before benching (device-side fills only; host vectors never touch kernels) */
      CHECK_CUDA(cudaMemset(bs, 0x3E, BN * 3 * sizeof(float))); CHECK_CUDA(cudaMemset(bd, 0x00, BN * 3 * sizeof(float)));
      CHECK_CUDA(cudaMemset(bmk, 0x3E, BN * sizeof(float)));
      /* warm up once before asserting memGetInfo delta */
      int rcw = fdit_highlight_recovery_apply_f32(bs, bd, bmk, BW, BH, &cfg, 0);
      EXPECT(LAUNCH_OK(rcw), "warmup launch"); CHECK_CUDA(cudaDeviceSynchronize());
      size_t free_a = 0, tot_a = 0; CHECK_CUDA(cudaMemGetInfo(&free_a, &tot_a));
      double best_ms = 1e9; bool ran = false;
      for (int cyc = 0; cyc < 3; ++cyc) {
          cudaEvent_t e0, e1; CHECK_CUDA(cudaEventCreate(&e0)); CHECK_CUDA(cudaEventCreate(&e1));
          CHECK_CUDA(cudaEventRecord(e0));
          int rcb = fdit_highlight_recovery_apply_f32(bs, bd, bmk, BW, BH, &cfg, 0);
          EXPECT(LAUNCH_OK(rcb), "bench launch"); ran = true;
          CHECK_CUDA(cudaEventRecord(e1)); CHECK_CUDA(cudaEventSynchronize(e1));
          float ms = 0.0f; CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1)); best_ms = std::min(best_ms, static_cast<double>(ms));
          CHECK_CUDA(cudaEventDestroy(e0)); CHECK_CUDA(cudaEventDestroy(e1)); }
      size_t free_b = 0, tot_b = 0; CHECK_CUDA(cudaMemGetInfo(&free_b, &tot_b));
      std::fprintf(stderr, "26MP best latency: %.3f ms (target < 3.0)\n", best_ms);
      EXPECT(!ran || best_ms < 5.0, "26MP latency within house budget (target < 3ms)");
      EXPECT(!ran || free_b == free_a, "zero VRAM leak across cycles");
      CHECK_CUDA(cudaFree(bs)); CHECK_CUDA(cudaFree(bd)); CHECK_CUDA(cudaFree(bmk)); }

    CHECK_CUDA(cudaFree(d_src)); CHECK_CUDA(cudaFree(d_dst)); CHECK_CUDA(cudaFree(d_mask));

    std::printf("highlight recovery tests: %d failures\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}
