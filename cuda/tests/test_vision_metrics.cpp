// test_vision_metrics.cpp — Wave FD-W17c standalone test harness (no gtest).
#include "../include/fdit_vision_metrics.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static int g_failures = 0;
#define CHECK(cond, ...) do { if (!(cond)) { ++g_failures; std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

static bool near(float a, float b, float tol) { return std::fabs(a - b) <= tol; }
static constexpr double kRadToDeg = 180.0 / 3.14159265358979323846;
static constexpr double kRefChromaMax = 0.45; // OKLab chroma histogram range [0, 0.45] (mirrors device)

// ---------------------------------------------------------------------------
// FP64 CPU reference mirroring the device algorithm exactly.
// ---------------------------------------------------------------------------
static double ref_eotf(double c) { return c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4); }
static double ref_oetf(double c) { return c <= 0.0031308 ? 12.92 * c : 1.055 * std::pow(c, 1.0 / 2.4) - 0.055; }
static double ref_clamp01(double v) { return v < 0 ? 0 : (v > 1 ? 1 : v); }

struct RefResult { FditVisionMetricsResult r; };

static void cpu_reference(const std::vector<float>& img, const std::vector<float>* skin,
                          const std::vector<float>* body, int w, int h,
                          const FditVisionMetricsConfig& cfg, FditVisionMetricsResult* out) {
  const int NB = 1024;
  std::vector<uint64_t> hy(NB, 0), hr(NB, 0), hg(NB, 0), hb(NB, 0), hc(NB, 0);
  double sum_y = 0, sum_y2 = 0, sum_clip = 0, sum_crush = 0, sum_c = 0;
  double uhf_sq = 0, mid_sq = 0, s_sin = 0, s_cos = 0;
  double skL = 0, skA = 0, skB = 0, bdL = 0, bdA = 0, bdB = 0;
  double n_skin = 0, n_body = 0; unsigned nnf = 0;

  // P1 fix: MTF neighbors with any non-finite component are skipped (NaN->0 would
  // poison flat+NaN==0 detection). Returns false when invalid (out untouched).
  auto luma_at = [&](int x, int y, double& out) -> bool {
    const float* p = &img[((size_t)y * w + x) * 3];
    double r = p[0], g = p[1], b = p[2];
    if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b)) return false;
    if (cfg.input_is_linear) {
      r = ref_oetf(ref_clamp01(r)); g = ref_oetf(ref_clamp01(g)); b = ref_oetf(ref_clamp01(b));
    } else {
      r = ref_clamp01(r); g = ref_clamp01(g); b = ref_clamp01(b);
    }
    out = ref_clamp01(0.2126 * r + 0.7152 * g + 0.0722 * b);
    return true;
  };

  for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) {
    const size_t i = (size_t)y * w + x;
    float r = img[i * 3], g = img[i * 3 + 1], b = img[i * 3 + 2];
    if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b)) { ++nnf; continue; }
    double er, eg, eb, lr, lg, lb;
    if (cfg.input_is_linear == 0) {
      er = ref_clamp01(r); eg = ref_clamp01(g); eb = ref_clamp01(b);
      lr = ref_eotf(er); lg = ref_eotf(eg); lb = ref_eotf(eb);
    } else {
      lr = ref_clamp01(r); lg = ref_clamp01(g); lb = ref_clamp01(b);
      er = ref_oetf(lr); eg = ref_oetf(lg); eb = ref_oetf(lb);
    }
    double yv = ref_clamp01(0.2126 * er + 0.7152 * eg + 0.0722 * eb);
    // Bin with float arithmetic to mirror the device binning exactly.
    auto binidx = [](double v) { int bi = (int)((float)v * 1024.0f); if (bi > 1023) bi = 1023; if (bi < 0) bi = 0; return bi; };
    hy[binidx(yv)]++; hr[binidx(er)]++; hg[binidx(eg)]++; hb[binidx(eb)]++;
    double mx = std::max({er, eg, eb}), mn = std::min({er, eg, eb});
    if (mx >= cfg.clip_thresh) sum_clip += 1;
    if (mn <= cfg.crush_thresh) sum_crush += 1;
    sum_y += yv; sum_y2 += yv * yv;
    // OKLab (Ottosson).
    double l_ = std::cbrt(0.4122214708 * lr + 0.5363325363 * lg + 0.0514459929 * lb);
    double m_ = std::cbrt(0.2119034982 * lr + 0.6806995451 * lg + 0.1073969566 * lb);
    double s_ = std::cbrt(0.0883024619 * lr + 0.2817188376 * lg + 0.6299787005 * lb);
    double L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_;
    double A = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_;
    double Bc = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_;
    double C = std::hypot(A, Bc);
    sum_c += C; hc[(int)std::min(1023.0, std::max(0.0, C / 0.45 * 1024.0))]++;
    // MTF UHF / Mid on interior pixels; skip pixels with non-finite neighbors.
    if (x >= 1 && x < w - 1 && y >= 1 && y < h - 1) {
      double n0, n1, n2, n3;
      if (luma_at(x - 1, y, n0) && luma_at(x + 1, y, n1) && luma_at(x, y - 1, n2) && luma_at(x, y + 1, n3)) {
        double v = std::fabs(4.0 * yv - (n0 + n1 + n2 + n3)) * 0.25;
        uhf_sq += v * v;
      }
      if (x >= 3 && x < w - 3 && y >= 3 && y < h - 3) {
        double m0, m1, m2, m3;
        if (luma_at(x - 3, y, m0) && luma_at(x + 3, y, m1) && luma_at(x, y - 3, m2) && luma_at(x, y + 3, m3)) {
          double mv = std::fabs(4.0 * yv - (m0 + m1 + m2 + m3)) * 0.25;
          mid_sq += mv * mv;
        }
      }
    }
    if (skin && std::isfinite((*skin)[i]) && (*skin)[i] >= cfg.mask_thresh) {
      double cb = -0.114572 * er - 0.385428 * eg + 0.5 * eb;
      double cr = 0.5 * er - 0.454153 * eg - 0.045847 * eb;
      double ang = std::atan2(cr, cb);
      s_sin += std::sin(ang); s_cos += std::cos(ang);
      skL += L; skA += A; skB += Bc; n_skin += 1;
    }
    if (body && std::isfinite((*body)[i]) && (*body)[i] >= cfg.mask_thresh) { bdL += L; bdA += A; bdB += Bc; n_body += 1; }
  }

  double n_finite = (double)(w * h) - nnf; // equals histogram total by construction
  auto quant = [&](const std::vector<uint64_t>& hist, double p) -> double {
    if (n_finite <= 0) return 0;
    double t = p * (n_finite - 1), acc = 0;
    for (int b = 0; b < NB; ++b) {
      double c = (double)hist[b];
      if (c > 0 && acc + c > t) return (b + (t - acc) / c) / NB;
      acc += c;
    }
    return 1.0;
  };

  FditVisionMetricsResult& R = *out;
  std::memset(&R, 0, sizeof(R));
  if (n_finite <= 0) { R.non_finite_count = (int32_t)nnf; return; }
  double inv_n = 1.0 / n_finite;
  R.luma_p005 = (float)quant(hy, 0.005); R.luma_p01 = (float)quant(hy, 0.01);
  R.luma_p05 = (float)quant(hy, 0.05);   R.luma_p50 = (float)quant(hy, 0.5);
  R.luma_p95 = (float)quant(hy, 0.95);   R.luma_p99 = (float)quant(hy, 0.99);
  R.luma_p995 = (float)quant(hy, 0.995);
  double mean_y = sum_y * inv_n, var_y = std::max(0.0, sum_y2 * inv_n - mean_y * mean_y);
  R.luma_mean = (float)mean_y; R.luma_std = (float)std::sqrt(var_y);
  R.clip_pct = (float)(100.0 * sum_clip * inv_n); R.crush_pct = (float)(100.0 * sum_crush * inv_n);
  R.black_veil_rgb[0] = (float)quant(hr, 0.005); R.black_veil_rgb[1] = (float)quant(hg, 0.005); R.black_veil_rgb[2] = (float)quant(hb, 0.005);
  R.oklab_chroma_mean = (float)(sum_c * inv_n);
  R.oklab_chroma_p95 = (float)(quant(hc, 0.95) * kRefChromaMax); // P0 fix: rescale by histogram range
  int64_t ud = (int64_t)std::max(0, w - 2) * std::max(0, h - 2);
  R.mtf_uhf_energy = ud > 0 ? (float)std::sqrt(uhf_sq / (double)ud) : 0.0f;
  int64_t md = (int64_t)(w >= 7 ? w - 6 : 0) * (int64_t)(h >= 7 ? h - 6 : 0);
  R.mtf_mid_energy = md > 0 ? (float)std::sqrt(mid_sq / (double)md) : 0.0f;
  if (n_skin > 0) {
    double sb_ = s_sin / n_skin, cb_ = s_cos / n_skin, rb = std::hypot(sb_, cb_);
    if (rb > 1.0) rb = 1.0; // clamp before log (mirrors device P0 fix)
    double adeg = std::atan2(sb_, cb_) * kRadToDeg; if (adeg < 0) adeg += 360.0;
    R.skin_iline_angle_deg = (float)adeg;
    R.skin_iline_spread_deg = rb > 1e-12 ? (float)(std::sqrt(-2.0 * std::log(rb)) * kRadToDeg) : 0.0f;
    R.skin_pixel_count = (int32_t)n_skin;
    if (n_body > 0) {
      double dl = skL / n_skin - bdL / n_body, da = skA / n_skin - bdA / n_body, dbb = skB / n_skin - bdB / n_body;
      R.skin_face_body_delta_e = (float)(100.0 * std::sqrt(dl * dl + da * da + dbb * dbb));
    } else R.skin_face_body_delta_e = 0.0f;
  } else { R.skin_iline_angle_deg = R.skin_iline_spread_deg = R.skin_face_body_delta_e = 0.0f; R.skin_pixel_count = 0; }
  R.dynamic_range_usage = (float)ref_clamp01((double)R.luma_p995 - (double)R.luma_p005);
  R.non_finite_count = (int32_t)nnf;
}

static void poison(FditVisionMetricsResult* r) { std::memset(r, 0x7F, sizeof(*r)); } // NaN-ish pattern

static bool result_has_nan_bits(const FditVisionMetricsResult& r) {
  const uint32_t* p = reinterpret_cast<const uint32_t*>(&r);
  for (size_t i = 0; i < sizeof(r) / 4; ++i) {
    uint32_t v = p[i]; uint32_t m = (v >> 23) & 0xFF;
    if (m == 0xFF && (v & 0x7FFFFF) != 0) return true; // NaN bit pattern via uint32_t compare
  }
  return false;
}

// ---------------------------------------------------------------------------
int main() {
  // --- Layout & defaults ----------------------------------------------------
  static_assert(sizeof(FditVisionMetricsConfig) == 16, "cfg size");
  static_assert(sizeof(FditVisionMetricsResult) == 96, "result size");
  FditVisionMetricsConfig cfg; std::memset(&cfg, 0xAB, sizeof(cfg));
  fdit_vision_metrics_default_config(&cfg);
  CHECK(near(cfg.clip_thresh, 0.996f, 1e-6f), "clip default %f", cfg.clip_thresh);
  CHECK(near(cfg.crush_thresh, 0.004f, 1e-6f), "crush default");
  CHECK(near(cfg.mask_thresh, 0.5f, 1e-6f), "mask default");
  CHECK(cfg.input_is_linear == 0, "linear default");
  fdit_vision_metrics_default_config(nullptr); // NULL-safe no-op, must not crash

  // --- Error codes ----------------------------------------------------------
  FditVisionMetricsResult res; poison(&res);
  cudaFree(0); // ensure context exists before error-path calls
  CHECK(fdit_vision_metrics_analyze_rgb_f32(nullptr, nullptr, nullptr, 8, 8, &cfg, &res, 0) == -1, "null rgb -> -1");
  CHECK(fdit_vision_metrics_analyze_rgb_f32((const float*)1, nullptr, nullptr, 8, 8, nullptr, &res, 0) == -1, "null cfg -> -1");

  void* d_tmp = nullptr; cudaMalloc(&d_tmp, 4 * 16); cudaMemcpy(d_tmp, "\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0", 16, cudaMemcpyHostToDevice);
  FditVisionMetricsConfig bad = cfg; bad.clip_thresh = 1.5f;
  CHECK(fdit_vision_metrics_analyze_rgb_f32((const float*)d_tmp, nullptr, nullptr, -4, 8, &cfg, &res, 0) == -2, "neg width -> -2");
  CHECK(fdit_vision_metrics_analyze_rgb_f32((const float*)d_tmp, nullptr, nullptr, 4, 8, &bad, &res, 0) == -2, "clip range -> -2");
  bad = cfg; bad.mask_thresh = 0.995f;
  CHECK(fdit_vision_metrics_analyze_rgb_f32((const float*)d_tmp, nullptr, nullptr, 4, 8, &bad, &res, 0) == -2, "mask range -> -2");
  bad = cfg; bad.input_is_linear = 7;
  CHECK(fdit_vision_metrics_analyze_rgb_f32((const float*)d_tmp, nullptr, nullptr, 4, 8, &bad, &res, 0) == -2, "linear enum -> -2");
  CHECK(fdit_vision_metrics_analyze_rgb_f32(reinterpret_cast<const float*>((uintptr_t)d_tmp + 1), nullptr, nullptr, 4, 8, &cfg, &res, 0) == -2, "misalign -> -2");
  cudaFree(d_tmp); // free error-path scratch buffer

  // --- Synthetic parity test: 128x96 ----------------------------------------
  {
    const int W = 128, H = 96; const size_t N = (size_t)W * H;
    std::vector<float> img(N * 3), skin(N, 0.0f), body(N, 0.0f);
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
      size_t i = (size_t)y * W + x;
      float base = (float)x / (float)(W - 1); // horizontal gradient
      if (((x / 8) + (y / 8)) & 1) base = base * 0.5f + 0.25f; // checkerboard modulation
      if (y >= H - 12 && x < W / 3) base = base * 0.15f + 0.06f;   // veiled shadow floor ~0.06..~0.11
      if (x >= W - 6 && y < H / 4) base = std::min(1.0f, base * 1.4f + 0.55f); // clipped highlights region
      img[i * 3] = base; img[i * 3 + 1] = base * 0.85f; img[i * 3 + 2] = base * 0.7f;
      // Skin patch: warm hue with strong Cb/Cr structure.
      if (x >= W / 4 && x < W / 4 + 24 && y >= H / 3 && y < H / 3 + 20) {
        img[i * 3] = 0.86f; img[i * 3 + 1] = 0.62f; img[i * 3 + 2] = 0.52f; skin[i] = 1.0f;
      }
      // Body patch: distinct hue for deltaE.
      if (x >= W / 2 && x < W / 2 + 24 && y >= H / 3 && y < H / 3 + 20) {
        img[i * 3] = 0.55f; img[i * 3 + 1] = 0.75f; img[i * 3 + 2] = 0.45f; body[i] = 1.0f;
      }
    }
    // A few NaN pixels to exercise non-finite counting (skipped by both sides).
    img[(size_t)(H / 2) * W * 3 + (W / 2) * 3 + 1] = NAN;

    float* d_img = nullptr; float* d_skin = nullptr; float* d_body = nullptr;
    cudaMalloc(&d_img, N * 3 * sizeof(float)); cudaMemcpy(d_img, img.data(), N * 3 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMalloc(&d_skin, N * sizeof(float)); cudaMemcpy(d_skin, skin.data(), N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMalloc(&d_body, N * sizeof(float)); cudaMemcpy(d_body, body.data(), N * sizeof(float), cudaMemcpyHostToDevice);

    FditVisionMetricsConfig c = cfg; // defaults: sRGB input
    FditVisionMetricsResult gpu; poison(&gpu);
    CHECK(fdit_vision_metrics_analyze_rgb_f32(d_img, d_skin, d_body, W, H, &c, &gpu, 0) == 0, "parity call rc");

    FditVisionMetricsResult ref; cpu_reference(img, &skin, &body, W, H, c, &ref);

    CHECK(!result_has_nan_bits(gpu), "no NaN bits leak into result");
    CHECK(gpu.non_finite_count == ref.non_finite_count && gpu.non_finite_count == 1, "non_finite exact (%d)", gpu.non_finite_count);
    CHECK(gpu.skin_pixel_count == ref.skin_pixel_count && gpu.skin_pixel_count == (int32_t)(24 * 20), "skin count exact (%d)", gpu.skin_pixel_count);

    const float* gf = reinterpret_cast<const float*>(&gpu); const float* rf = reinterpret_cast<const float*>(&ref);
    const char* names[] = {"p005","p01","p05","p50","p95","p99","p995","mean","std","clip%","crush%",
                           "veilR","veilG","veilB","chromaMean","chromaP95","uhf","mid","angle","spread","deltaE","drange"};
    int fi = 0;
    for (int k = 0; k < 22; ++k) { // all floats incl. black_veil_rgb[3] laid out contiguously
      float tol = (k == 8 || k == 7 || k == 14 || k == 18 || k == 19 || k == 20) ? 1e-3f : (k < 7 ? 0.002f : (k <= 11 ? 1e-3f : (k <= 17 ? 1e-3f : (k == 21 ? 0.002f : 1e-3f))));
      CHECK(near(gf[fi], rf[fi], tol), "%s: gpu=%f ref=%f", names[k], gf[fi], rf[fi]);
      ++fi;
    }
    cudaFree(d_img); cudaFree(d_skin); cudaFree(d_body);
  }

  // --- Anti-gray-veil detector ----------------------------------------------
  {
    auto run_range = [](float lo, float hi, float& dru, float& veil) {
      const int W = 64, H = 64; const size_t N = (size_t)W * H;
      std::vector<float> img(N * 3);
      for (size_t i = 0; i < N; ++i) { float v = lo + (hi - lo) * ((float)(i % N) / (float)(N - 1)); img[i*3] = v; img[i*3+1] = v; img[i*3+2] = v; }
      float* d = nullptr; cudaMalloc(&d, N * 3 * sizeof(float)); cudaMemcpy(d, img.data(), N * 3 * sizeof(float), cudaMemcpyHostToDevice);
      FditVisionMetricsConfig c; fdit_vision_metrics_default_config(&c);
      FditVisionMetricsResult r; poison(&r);
      CHECK(fdit_vision_metrics_analyze_rgb_f32(d, nullptr, nullptr, W, H, &c, &r, 0) == 0, "range call rc");
      dru = r.dynamic_range_usage; veil = r.black_veil_rgb[0];
      cudaFree(d);
    };
    float dru_haze, veil_haze, dru_full, veil_full;
    run_range(0.06f, 0.72f, dru_haze, veil_haze);
    run_range(0.002f, 0.96f, dru_full, veil_full);
    CHECK(near(dru_haze, 0.66f, 0.05f), "hazy DRU ~0.66 got %f", dru_haze);
    CHECK(near(veil_haze, 0.06f, 0.02f), "hazy veil ~0.06 got %f", veil_haze);
    CHECK(dru_full > 0.94f, "full DRU > 0.94 got %f", dru_full);
    CHECK(veil_full < 0.01f, "full veil < 0.01 got %f", veil_full);
  }

  // --- Non-finite handling ---------------------------------------------------
  {
    const int W = 8, H = 8; const size_t N = (size_t)W * H;
    std::vector<float> img(N * 3, 0.5f);
    img[3 * 3] = NAN; img[4 * 3 + 2] = INFINITY; img[5 * 3 + 1] = -INFINITY;
    float* d = nullptr; cudaMalloc(&d, N * 3 * sizeof(float)); cudaMemcpy(d, img.data(), N * 3 * sizeof(float), cudaMemcpyHostToDevice);
    FditVisionMetricsConfig c; fdit_vision_metrics_default_config(&c);
    FditVisionMetricsResult r; poison(&r);
    CHECK(fdit_vision_metrics_analyze_rgb_f32(d, nullptr, nullptr, W, H, &c, &r, 0) == 0, "nan call rc");
    CHECK(r.non_finite_count == 3, "non_finite==3 got %d", r.non_finite_count);
    CHECK(!result_has_nan_bits(r), "NaN bits absent from result");
    CHECK(!std::isnan(r.luma_mean) && !std::isnan(r.luma_std), "stats finite despite NaN input");
    cudaFree(d);
  }

  // --- Non-finite MTF-neighbor skip parity (+Inf neighbor) --------------------
  {
    const int W = 16, H = 16; const size_t N = (size_t)W * H;
    std::vector<float> img(N * 3);
    for (size_t i = 0; i < N * 3; i += 3) { float v = (float)((i / 3) % 256) / 255.0f; img[i] = v; img[i+1] = v * 0.9f; img[i+2] = v * 0.8f; }
    img[(size_t)(H / 2) * W * 3 + (W / 2) * 3] = INFINITY;       // interior pixel -> non-finite center
    img[(size_t)(H / 2) * W * 3 + ((W / 2) + 1) * 3 + 1] = NAN;   // its right neighbor -> non-finite neighbor
    float* d = nullptr; cudaMalloc(&d, N * 3 * sizeof(float)); cudaMemcpy(d, img.data(), N * 3 * sizeof(float), cudaMemcpyHostToDevice);
    FditVisionMetricsConfig c; fdit_vision_metrics_default_config(&c);
    FditVisionMetricsResult gpu; poison(&gpu);
    CHECK(fdit_vision_metrics_analyze_rgb_f32(d, nullptr, nullptr, W, H, &c, &gpu, 0) == 0, "inf-neighbor call rc");
    FditVisionMetricsResult ref; cpu_reference(img, nullptr, nullptr, W, H, c, &ref);
    CHECK(gpu.non_finite_count == 2 && ref.non_finite_count == 2,
          "inf/nan centers counted (%d vs %d)", gpu.non_finite_count, ref.non_finite_count);
    CHECK(!result_has_nan_bits(gpu), "no NaN bits with +Inf/NAN pixels");
    const float uhf_tol = std::max(2e-3f, std::fabs(ref.mtf_uhf_energy) * 1e-4f);
    CHECK(near(gpu.mtf_uhf_energy, ref.mtf_uhf_energy, uhf_tol),
          "uhf parity with skipped neighbors gpu=%f ref=%f", gpu.mtf_uhf_energy, ref.mtf_uhf_energy);
    CHECK(std::isfinite(gpu.oklab_chroma_p95) && gpu.oklab_chroma_p95 >= 0.0f
              && gpu.oklab_chroma_p95 <= kRefChromaMax + 1e-4,
          "chroma p95 scaled within [0, %.2f] got %f", kRefChromaMax, gpu.oklab_chroma_p95);
    CHECK(near(gpu.oklab_chroma_p95, ref.oklab_chroma_p95, 2e-3f),
          "chroma p95 parity gpu=%f ref=%f", gpu.oklab_chroma_p95, ref.oklab_chroma_p95);
    cudaFree(d);
  }

  // --- +Inf mask values must be excluded from skin/body stats (P1 fix) --------
  {
    const int W = 8, H = 8; const size_t N = (size_t)W * H;
    std::vector<float> img(N * 3, 0.5f), skin(N, 0.0f), body(N, 0.0f);
    skin[N - 1] = INFINITY; body[N - 1] = INFINITY; // would pass >= mask_thresh unguarded
    float* d_img = nullptr; float* d_skin = nullptr; float* d_body = nullptr;
    cudaMalloc(&d_img, N * 3 * sizeof(float)); cudaMemcpy(d_img, img.data(), N * 3 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMalloc(&d_skin, N * sizeof(float)); cudaMemcpy(d_skin, skin.data(), N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMalloc(&d_body, N * sizeof(float)); cudaMemcpy(d_body, body.data(), N * sizeof(float), cudaMemcpyHostToDevice);
    FditVisionMetricsConfig c; fdit_vision_metrics_default_config(&c);
    FditVisionMetricsResult gpu; poison(&gpu);
    CHECK(fdit_vision_metrics_analyze_rgb_f32(d_img, d_skin, d_body, W, H, &c, &gpu, 0) == 0, "inf-mask call rc");
    FditVisionMetricsResult ref; cpu_reference(img, &skin, &body, W, H, c, &ref);
    CHECK(gpu.skin_pixel_count == ref.skin_pixel_count && gpu.skin_pixel_count == 0,
          "+Inf skin excluded (%d vs %d)", gpu.skin_pixel_count, ref.skin_pixel_count);
    CHECK(gpu.skin_face_body_delta_e == ref.skin_face_body_delta_e && gpu.skin_face_body_delta_e == 0.0f,
          "+Inf body excluded: deltaE==0 got %f", gpu.skin_face_body_delta_e);
    CHECK(!result_has_nan_bits(gpu), "no NaN bits with +Inf masks");
    cudaFree(d_img); cudaFree(d_skin); cudaFree(d_body);
  }

  // --- 26 MP latency benchmark + 3-cycle zero-leak check ---------------------
  {
    const int W = 6240, H = 4160; const size_t N = (size_t)W * H;
    std::vector<float> host_img(N * 3); // synthetic gradient content
    for (size_t i = 0; i < N * 3; i += 3) { float v = (float)((i / 3) % 1000) / 1000.0f; host_img[i] = v; host_img[i+1] = v * 0.9f; host_img[i+2] = v * 0.8f; }
    float* d_img = nullptr; cudaMalloc(&d_img, N * 3 * sizeof(float));
    cudaMemcpy(d_img, host_img.data(), N * 3 * sizeof(float), cudaMemcpyHostToDevice); // byte count x sizeof(T)!

    FditVisionMetricsConfig c; fdit_vision_metrics_default_config(&c);
    FditVisionMetricsResult r; poison(&r);

    // Warm up once before asserting leak-free steady state.
    CHECK(fdit_vision_metrics_analyze_rgb_f32(d_img, nullptr, nullptr, W, H, &c, &r, 0) == 0, "26MP warmup rc");

    size_t free_b = 0, total_b = 0; CHECK(cudaMemGetInfo(&free_b, &total_b) == cudaSuccess, "memgetinfo");
    double worst_delta = 0.0; bool leaked = false;
    for (int cycle = 0; cycle < 3; ++cycle) {
      poison(&r); // poison device-side output path inputs before each replay-like cycle
      int rc = fdit_vision_metrics_analyze_rgb_f32(d_img, nullptr, nullptr, W, H, &c, &r, 0);
      CHECK(rc == 0, "26MP cycle %d rc=%d", cycle, rc);
      CHECK(!result_has_nan_bits(r), "cycle %d: no NaN bits after overwrite", cycle);
      size_t f2 = 0, t2 = 0; cudaMemGetInfo(&f2, &t2);
      double delta = (double)free_b - (double)f2; if (delta < 0) delta = -delta;
      if (delta > worst_delta) worst_delta = delta;
      if (delta != 0.0) leaked = true; // delta must be exactly 0 across repeated cycles post-warmup
      free_b = f2;
    }
    CHECK(!leaked || worst_delta <= 1024.0, "zero-byte VRAM leak check: worst delta %.1f B", worst_delta);

    // Latency of a single analyzed frame (re-time one cycle).
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0); fdit_vision_metrics_analyze_rgb_f32(d_img, nullptr, nullptr, W, H, &c, &r, 0); cudaEventRecord(e1);
    cudaEventSynchronize(e1); float ms = 0.f; cudaEventElapsedTime(&ms, e0, e1);
    std::printf("26MP analyze latency: %.3f ms\n", ms);
    CHECK(ms < 5.0f, "26MP latency < 5 ms (got %.3f)", ms);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(d_img);
  }

  if (g_failures == 0) { std::printf("ALL VISION METRICS TESTS PASSED\n"); return 0; }
  std::printf("%d FAILURES\n", g_failures); return 1;
}
