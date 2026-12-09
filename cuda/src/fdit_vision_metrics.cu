// fdit_vision_metrics.cu — Wave FD-W17c implementation. Pure-CUDA vision telemetry.
// ZERO cudaMalloc inside the API: all device state lives in compact static __device__ buffers.

#include "../include/fdit_vision_metrics.h"

#include <cmath>
#include <cstdint>
#include <mutex>

namespace {

constexpr int kBins = 1024;                 // histogram bins per channel
constexpr double kRadToDeg = 180.0 / 3.14159265358979323846; // portable pi-based conversion
constexpr float kChromaMax = 0.45f;         // OKLab chroma histogram range [0, 0.45]

// ---- IEC 61966-2-1 sRGB transfer functions ---------------------------------
__device__ __forceinline__ float vm_eotf(float c) { // sRGB encoded -> linear
  return c <= 0.04045f ? c * (1.0f / 12.92f) : powf((c + 0.055f) * (1.0f / 1.055f), 2.4f);
}
__device__ __forceinline__ float vm_oetf(float c) { // linear -> sRGB encoded
  return c <= 0.0031308f ? 12.92f * c : 1.055f * powf(c, 1.0f / 2.4f) - 0.055f;
}
__device__ __forceinline__ float vm_clamp01(float v) { return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v); }

// Ottosson OKLab from linear RGB -> L, A, B (C = hypot(A,B)).
__device__ __forceinline__ void vm_oklab(float r, float g, float b, float& L, float& A, float& B) {
  float l = 0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b;
  float m = 0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b;
  float s = 0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b;
  float l_ = cbrtf(l), m_ = cbrtf(m), s_ = cbrtf(s);
  L = 0.2104542553f * l_ + 0.7936177850f * m_ - 0.0040720468f * s_;
  A = 1.9779984951f * l_ - 2.4285922050f * m_ + 0.4505937099f * s_;
  B = 0.0259040371f * l_ + 0.7827717662f * m_ - 0.8086757660f * s_;
}

// Rec.709 Y' at pixel (x,y). P1 fix: returns false when any component is
// non-finite so MTF callers can SKIP such neighbors instead of folding NaN->0
// into the Laplacian sum (which breaks flat+NaN==0 detection).
__device__ __forceinline__ bool vm_luma_at(const float* rgb, int x, int y, int w, int h,
                                           int linear, float& out) {
  const float* p = rgb + ((int64_t)y * w + x) * 3;
  float r = p[0], g = p[1], b = p[2];
  if (!isfinite(r) || !isfinite(g) || !isfinite(b)) return false;
  if (linear) { r = vm_oetf(vm_clamp01(r)); g = vm_oetf(vm_clamp01(g)); b = vm_oetf(vm_clamp01(b)); }
  else        { r = vm_clamp01(r); g = vm_clamp01(g); b = vm_clamp01(b); }
  out = vm_clamp01(0.2126f * r + 0.7152f * g + 0.0722f * b);
  return true;
}

} // namespace

// ---- Device accumulator (~21 KiB, well under the ~32 KiB budget) --------------
struct VmAccum {
  uint32_t hy[kBins], hr[kBins], hg[kBins], hb[kBins], hc[kBins]; // contiguous hist bases
  double sum_y, sum_y2, sum_clip, sum_crush, sum_c;               // FP64 scalar sums
  double uhf_sq, mid_sq;                                          // MTF sum of squares (FP64)
  double skin_sin, skin_cos;                                      // circular skin hue sums
  double skin_L, skin_a, skin_b;                                  // OKLab means (skin mask)
  double body_L, body_a, body_b;                                  // OKLab means (body mask)
  double n_skin, n_body;                                          // mask pixel counts (FP64)
  unsigned int non_finite;                                        // NaN/Inf pixel count
};

static __device__ VmAccum g_vm_acc;
static __device__ FditVisionMetricsResult g_vm_result;

// P0 fix: g_vm_acc/g_vm_result are process-wide static device state shared by
// every stream; concurrent API calls would race on them. Serialize launches.
static std::mutex g_vm_api_mutex;

// Warp-level reduction of one partial (used by k_vm_accumulate's block reduce).
#define VM_WARP_REDUCE(x) \
  do { \
    x += __shfl_down_sync(0xffffffffu, x, 16); \
    x += __shfl_down_sync(0xffffffffu, x, 8); \
    x += __shfl_down_sync(0xffffffffu, x, 4); \
    x += __shfl_down_sync(0xffffffffu, x, 2); \
    x += __shfl_down_sync(0xffffffffu, x, 1); \
  } while (0)

// ---- Kernel 1: zero the static device accumulator ----------------------------
static __global__ void k_vm_zero() {
  uint32_t* w = reinterpret_cast<uint32_t*>(&g_vm_acc);
  const int nwords = static_cast<int>(sizeof(VmAccum) / sizeof(uint32_t));
  for (int i = threadIdx.x; i < nwords; i += blockDim.x) w[i] = 0u;
}

// ---- Kernel 2: accumulate per-pixel statistics -------------------------------
static __global__ void k_vm_accumulate(const float* __restrict__ rgb,
                                       const float* __restrict__ skin_mask,
                                       const float* __restrict__ body_mask,
                                       int w, int h, int64_t n_pix,
                                       FditVisionMetricsConfig cfg) {
  constexpr int kWarpsMax = 8; // launcher contract: blockDim.x <= 256, multiple of 32

  __shared__ uint32_t sh_hist[5 * kBins];   // hy | hr | hg | hb | hc (same order as VmAccum)
  __shared__ double sh_red[17 * kWarpsMax]; // per-field x per-warp FP64 partial sums
  __shared__ unsigned sh_nnf[kWarpsMax];    // per-warp non-finite counts

  const int tid = threadIdx.x;
  const int bd = blockDim.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;

  // Zero shared histogram state.
  for (int i = tid; i < 5 * kBins; i += bd) sh_hist[i] = 0u;
  __syncthreads();

  uint32_t* hy = sh_hist;           // bin targets (contiguous layout matches flush below)
  uint32_t* hr = sh_hist + kBins;
  uint32_t* hg = sh_hist + 2 * kBins;
  uint32_t* hb = sh_hist + 3 * kBins;
  uint32_t* hc = sh_hist + 4 * kBins;

  // P0 fix: private per-thread FP64 accumulators replace the per-pixel shared-
  // memory double atomicAdd storm (dominant cost on sm_80/sm_120). Reduced once
  // per block via warp shuffles after the loop. All scalars -> zero stack frame.
  double p_y = 0.0, p_y2 = 0.0, p_clip = 0.0, p_crush = 0.0, p_c = 0.0;
  double p_uhf = 0.0, p_mid = 0.0;
  double p_sin = 0.0, p_cos = 0.0, p_skL = 0.0, p_skA = 0.0, p_skB = 0.0;
  double p_bdL = 0.0, p_bdA = 0.0, p_bdB = 0.0, p_nskin = 0.0, p_nbody = 0.0;
  unsigned p_nnf = 0u;

  const int stride = gridDim.x * bd;
  for (int64_t idx = (int64_t)blockIdx.x * bd + tid; idx < n_pix; idx += stride) {
    const int x = static_cast<int>(idx % w);
    const int yp = static_cast<int>(idx / w);

    const float* px = rgb + idx * 3;
    float r = px[0], g = px[1], b = px[2];

    if (!isfinite(r) || !isfinite(g) || !isfinite(b)) {
      ++p_nnf; // counted, excluded from every statistic (treated as absent)
      continue;
    }

    // Produce BOTH exact sRGB (R',G',B') and linear (R,G,B).
    float er, eg, eb, lr, lg, lb;
    if (cfg.input_is_linear == 0) {
      er = vm_clamp01(r); eg = vm_clamp01(g); eb = vm_clamp01(b);
      lr = vm_eotf(er);   lg = vm_eotf(eg);   lb = vm_eotf(eb);
    } else {
      lr = vm_clamp01(r); lg = vm_clamp01(g); lb = vm_clamp01(b);
      er = vm_oetf(lr);   eg = vm_oetf(lg);   eb = vm_oetf(lb);
    }

    // sRGB Rec.709 Y' + histograms.
    float yv = vm_clamp01(0.2126f * er + 0.7152f * eg + 0.0722f * eb);
    int biy = static_cast<int>(yv * static_cast<float>(kBins)); if (biy > kBins - 1) biy = kBins - 1; if (biy < 0) biy = 0;
    atomicAdd(hy + biy, 1u);
    int bir = static_cast<int>(er * static_cast<float>(kBins)); if (bir > kBins - 1) bir = kBins - 1; if (bir < 0) bir = 0;
    atomicAdd(hr + bir, 1u);
    int big = static_cast<int>(eg * static_cast<float>(kBins)); if (big > kBins - 1) big = kBins - 1; if (big < 0) big = 0;
    atomicAdd(hg + big, 1u);
    int bib = static_cast<int>(eb * static_cast<float>(kBins)); if (bib > kBins - 1) bib = kBins - 1; if (bib < 0) bib = 0;
    atomicAdd(hb + bib, 1u);

    // Clip / crush flags on encoded channels.
    float mx = fmaxf(er, fmaxf(eg, eb));
    float mn = fminf(er, fminf(eg, eb));
    if (mx >= cfg.clip_thresh) p_clip += 1.0; // sum_clip
    if (mn <= cfg.crush_thresh) p_crush += 1.0; // sum_crush

    // Luma mean/std partial sums.
    p_y += static_cast<double>(yv);                                    // sum_y
    p_y2 += static_cast<double>(yv) * static_cast<double>(yv);         // sum_y2

    // Ottosson OKLab chroma.
    float L, A, Bc;
    vm_oklab(lr, lg, lb, L, A, Bc);
    float C = hypotf(A, Bc);
    p_c += static_cast<double>(C); // sum_c
    int bic = static_cast<int>(C * (static_cast<float>(kBins) / kChromaMax));
    if (bic > kBins - 1) bic = kBins - 1; if (bic < 0) bic = 0;
    atomicAdd(hc + bic, 1u);

    // MTF UHF: 1-px 4-neighbor Laplacian on interior pixels. P1 fix: pixels with
    // any non-finite neighbor are skipped entirely (NaN->0 would poison the sum).
    if (x >= 1 && x < w - 1 && yp >= 1 && yp < h - 1) {
      float n0, n1, n2, n3;
      bool f0 = vm_luma_at(rgb, x - 1, yp, w, h, cfg.input_is_linear, n0);
      bool f1 = vm_luma_at(rgb, x + 1, yp, w, h, cfg.input_is_linear, n1);
      bool f2 = vm_luma_at(rgb, x, yp - 1, w, h, cfg.input_is_linear, n2);
      bool f3 = vm_luma_at(rgb, x, yp + 1, w, h, cfg.input_is_linear, n3);
      if (f0 && f1 && f2 && f3) {
        float lsum = n0 + n1 + n2 + n3;
        float v = fabsf(4.0f * yv - lsum) * 0.25f; // center luma computed above (same encoding path)
        p_uhf += static_cast<double>(v) * static_cast<double>(v); // uhf_sq
      }
      // MTF Mid: 3-px stride Laplacian where offset +-3 stays in bounds.
      if (x >= 3 && x < w - 3 && yp >= 3 && yp < h - 3) {
        float m0, m1, m2, m3;
        bool g0 = vm_luma_at(rgb, x - 3, yp, w, h, cfg.input_is_linear, m0);
        bool g1 = vm_luma_at(rgb, x + 3, yp, w, h, cfg.input_is_linear, m1);
        bool g2 = vm_luma_at(rgb, x, yp - 3, w, h, cfg.input_is_linear, m2);
        bool g3 = vm_luma_at(rgb, x, yp + 3, w, h, cfg.input_is_linear, m3);
        if (g0 && g1 && g2 && g3) {
          float msum = m0 + m1 + m2 + m3;
          float mv = fabsf(4.0f * yv - msum) * 0.25f;
          p_mid += static_cast<double>(mv) * static_cast<double>(mv); // mid_sq
        }
      }
    }

    // Skin mask hue angle + OKLab means; body mask OKLab means.
    if (skin_mask != nullptr && isfinite(skin_mask[idx]) && skin_mask[idx] >= cfg.mask_thresh) {
      float cb = -0.114572f * er - 0.385428f * eg + 0.5f * eb;
      float cr = 0.5f * er - 0.454153f * eg - 0.045847f * eb;
      // P1 fix: sin/cos of atan2(cr,cb) via hypot avoids atan2f/sinf/cosf
      // (32B stack usage on sm_80/120). r==0 contributed sin(atan2(0,0))=cos(0)=0.
      double rb = hypot(static_cast<double>(cr), static_cast<double>(cb));
      if (rb > 0.0) {
        p_sin += static_cast<double>(cr) / rb;   // skin_sin
        p_cos += static_cast<double>(cb) / rb;   // skin_cos
      }
      p_skL += static_cast<double>(L);           // skin_L
      p_skA += static_cast<double>(A);           // skin_a
      p_skB += static_cast<double>(Bc);          // skin_b
      p_nskin += 1.0;                            // n_skin
    }
    if (body_mask != nullptr && isfinite(body_mask[idx]) && body_mask[idx] >= cfg.mask_thresh) {
      p_bdL += static_cast<double>(L);           // body_L
      p_bdA += static_cast<double>(A);           // body_a
      p_bdB += static_cast<double>(Bc);          // body_b
      p_nbody += 1.0;                            // n_body
    }
  }

  __syncthreads(); // all threads finished the pixel loop (histogram-flush safety)

  // P0 fix: warp-shuffle reduction of the private FP64 accumulators, then one
  // cross-warp sum per field and a single global atomicAdd per field per block.
  VM_WARP_REDUCE(p_y); VM_WARP_REDUCE(p_y2); VM_WARP_REDUCE(p_clip); VM_WARP_REDUCE(p_crush);
  VM_WARP_REDUCE(p_c); VM_WARP_REDUCE(p_uhf); VM_WARP_REDUCE(p_mid);
  VM_WARP_REDUCE(p_sin); VM_WARP_REDUCE(p_cos); VM_WARP_REDUCE(p_skL); VM_WARP_REDUCE(p_skA); VM_WARP_REDUCE(p_skB);
  VM_WARP_REDUCE(p_bdL); VM_WARP_REDUCE(p_bdA); VM_WARP_REDUCE(p_bdB); VM_WARP_REDUCE(p_nskin); VM_WARP_REDUCE(p_nbody);
  VM_WARP_REDUCE(p_nnf);

  if (lane == 0) {
    sh_red[0 * kWarpsMax + warp] = p_y;      // field order mirrors the flush below
    sh_red[1 * kWarpsMax + warp] = p_y2;     // sum_y2
    sh_red[2 * kWarpsMax + warp] = p_clip;   // sum_clip
    sh_red[3 * kWarpsMax + warp] = p_crush;  // sum_crush
    sh_red[4 * kWarpsMax + warp] = p_c;      // sum_c
    sh_red[5 * kWarpsMax + warp] = p_uhf;    // uhf_sq
    sh_red[6 * kWarpsMax + warp] = p_mid;    // mid_sq
    sh_red[7 * kWarpsMax + warp] = p_sin;    // skin_sin
    sh_red[8 * kWarpsMax + warp] = p_cos;    // skin_cos
    sh_red[9 * kWarpsMax + warp] = p_skL;    // skin_L
    sh_red[10 * kWarpsMax + warp] = p_skA;   // skin_a
    sh_red[11 * kWarpsMax + warp] = p_skB;   // skin_b
    sh_red[12 * kWarpsMax + warp] = p_bdL;   // body_L
    sh_red[13 * kWarpsMax + warp] = p_bdA;   // body_a
    sh_red[14 * kWarpsMax + warp] = p_bdB;   // body_b
    sh_red[15 * kWarpsMax + warp] = p_nskin; // n_skin
    sh_red[16 * kWarpsMax + warp] = p_nbody; // n_body
    sh_nnf[warp] = p_nnf;
  }
  __syncthreads();

  // Flush histograms via explicit per-channel global atomics (P1 fix: no
  // reinterpret_cast pointer walks across VmAccum fields -> no UB).
  for (int i = tid; i < kBins; i += bd) {
    atomicAdd(&g_vm_acc.hy[i], sh_hist[i]);
    atomicAdd(&g_vm_acc.hr[i], sh_hist[kBins + i]);
    atomicAdd(&g_vm_acc.hg[i], sh_hist[2 * kBins + i]);
    atomicAdd(&g_vm_acc.hb[i], sh_hist[3 * kBins + i]);
    atomicAdd(&g_vm_acc.hc[i], sh_hist[4 * kBins + i]);
  }

  // Flush FP64 fields by explicit named access (single thread per block suffices).
#define VM_FLUSH_FIELD(fld, member) \
  do { \
    double v_ = 0.0; \
    for (int wk_ = 0; wk_ < nwarps_; ++wk_) v_ += sh_red[(fld) * kWarpsMax + wk_]; \
    atomicAdd(&(member), v_); \
  } while (0)

  if (tid == 0) {
    const int nwarps_ = bd >> 5; // blockDim.x is a multiple of 32 by launcher contract
    VM_FLUSH_FIELD(0, g_vm_acc.sum_y);
    VM_FLUSH_FIELD(1, g_vm_acc.sum_y2);
    VM_FLUSH_FIELD(2, g_vm_acc.sum_clip);
    VM_FLUSH_FIELD(3, g_vm_acc.sum_crush);
    VM_FLUSH_FIELD(4, g_vm_acc.sum_c);
    VM_FLUSH_FIELD(5, g_vm_acc.uhf_sq);
    VM_FLUSH_FIELD(6, g_vm_acc.mid_sq);
    VM_FLUSH_FIELD(7, g_vm_acc.skin_sin);
    VM_FLUSH_FIELD(8, g_vm_acc.skin_cos);
    VM_FLUSH_FIELD(9, g_vm_acc.skin_L);
    VM_FLUSH_FIELD(10, g_vm_acc.skin_a);
    VM_FLUSH_FIELD(11, g_vm_acc.skin_b);
    VM_FLUSH_FIELD(12, g_vm_acc.body_L);
    VM_FLUSH_FIELD(13, g_vm_acc.body_a);
    VM_FLUSH_FIELD(14, g_vm_acc.body_b);
    VM_FLUSH_FIELD(15, g_vm_acc.n_skin);
    VM_FLUSH_FIELD(16, g_vm_acc.n_body);
    unsigned nnf_total = 0u;
    for (int wk_ = 0; wk_ < nwarps_; ++wk_) nnf_total += sh_nnf[wk_];
    atomicAdd(&g_vm_acc.non_finite, nnf_total);
  }
#undef VM_FLUSH_FIELD
}
#undef VM_WARP_REDUCE

// ---- Kernel 3: finalize exact FP64 statistics into g_vm_result ---------------
static __device__ double vm_quantile(const uint32_t* hist, double n_total, double p) {
  if (n_total <= 0.0) return 0.0;
  const double t = p * (n_total - 1.0);
  double acc = 0.0;
  for (int b = 0; b < kBins; ++b) {
    const double c = static_cast<double>(hist[b]);
    if (c > 0.0 && acc + c > t) {
      const double frac = (t - acc) / c;
      return (static_cast<double>(b) + frac) / static_cast<double>(kBins);
    }
    acc += c;
  }
  return 1.0; // unreachable when n_total > 0 and p <= 1
}

static __global__ void k_vm_finalize(int w, int h) {
  FditVisionMetricsResult& R = g_vm_result;

  // Total finite pixels = sum of Y' histogram counts.
  double n_finite = 0.0;
  for (int b = 0; b < kBins; ++b) n_finite += static_cast<double>(g_vm_acc.hy[b]);

  R.non_finite_count = static_cast<int32_t>(g_vm_acc.non_finite);

  if (n_finite <= 0.0) { // fully degenerate image: zero every field deterministically
    R.luma_p005 = R.luma_p01 = R.luma_p05 = R.luma_p50 = R.luma_p95 = R.luma_p99 = R.luma_p995 = 0.0f;
    R.luma_mean = R.luma_std = R.clip_pct = R.crush_pct = 0.0f;
    R.black_veil_rgb[0] = R.black_veil_rgb[1] = R.black_veil_rgb[2] = 0.0f;
    R.oklab_chroma_mean = R.oklab_chroma_p95 = 0.0f;
    R.mtf_uhf_energy = R.mtf_mid_energy = 0.0f;
    R.skin_iline_angle_deg = R.skin_iline_spread_deg = R.skin_face_body_delta_e = 0.0f;
    R.dynamic_range_usage = 0.0f;
    R.skin_pixel_count = 0;
    return;
  }

  const double inv_n = 1.0 / n_finite;

  // Luma quantiles (exact interpolated from the 1024-bin histogram).
  R.luma_p005 = static_cast<float>(vm_quantile(g_vm_acc.hy, n_finite, 0.005));
  R.luma_p01  = static_cast<float>(vm_quantile(g_vm_acc.hy, n_finite, 0.01));
  R.luma_p05  = static_cast<float>(vm_quantile(g_vm_acc.hy, n_finite, 0.05));
  R.luma_p50  = static_cast<float>(vm_quantile(g_vm_acc.hy, n_finite, 0.50));
  R.luma_p95  = static_cast<float>(vm_quantile(g_vm_acc.hy, n_finite, 0.95));
  R.luma_p99  = static_cast<float>(vm_quantile(g_vm_acc.hy, n_finite, 0.99));
  R.luma_p995 = static_cast<float>(vm_quantile(g_vm_acc.hy, n_finite, 0.995));

  const double mean_y = g_vm_acc.sum_y * inv_n;
  double var_y = g_vm_acc.sum_y2 * inv_n - mean_y * mean_y;
  if (var_y < 0.0) var_y = 0.0;
  R.luma_mean = static_cast<float>(mean_y);
  R.luma_std = static_cast<float>(sqrt(var_y));

  R.clip_pct = static_cast<float>(100.0 * g_vm_acc.sum_clip * inv_n);
  R.crush_pct = static_cast<float>(100.0 * g_vm_acc.sum_crush * inv_n);

  // Per-channel black floor (p0.5 of encoded channels).
  R.black_veil_rgb[0] = static_cast<float>(vm_quantile(g_vm_acc.hr, n_finite, 0.005));
  R.black_veil_rgb[1] = static_cast<float>(vm_quantile(g_vm_acc.hg, n_finite, 0.005));
  R.black_veil_rgb[2] = static_cast<float>(vm_quantile(g_vm_acc.hb, n_finite, 0.005));

  // OKLab chroma telemetry.
  R.oklab_chroma_mean = static_cast<float>(g_vm_acc.sum_c * inv_n);
  // P0 fix: the chroma histogram spans [0, kChromaMax], so the normalized
  // quantile must be rescaled by kChromaMax to recover real OKLab chroma.
  R.oklab_chroma_p95 = static_cast<float>(vm_quantile(g_vm_acc.hc, n_finite, 0.95) * static_cast<double>(kChromaMax));

  // MTF RMS energies over their respective valid-pixel domains.
  const int64_t uhf_w = (w >= 2) ? (int64_t)(w - 2) : 0;
  const int64_t uhf_h = (h >= 2) ? (int64_t)(h - 2) : 0;
  const int64_t uhf_domain = uhf_w * uhf_h;
  R.mtf_uhf_energy = (uhf_domain > 0)
      ? static_cast<float>(sqrt(g_vm_acc.uhf_sq / static_cast<double>(uhf_domain)))
      : 0.0f;

  const int64_t mid_w = (w >= 7) ? (int64_t)(w - 6) : 0;
  const int64_t mid_h = (h >= 7) ? (int64_t)(h - 6) : 0;
  const int64_t mid_domain = mid_w * mid_h;
  R.mtf_mid_energy = (mid_domain > 0)
      ? static_cast<float>(sqrt(g_vm_acc.mid_sq / static_cast<double>(mid_domain)))
      : 0.0f;

  // Skin hue angle: circular mean + circular std dev.
  if (g_vm_acc.n_skin > 0.0) {
    const double s_bar = g_vm_acc.skin_sin / g_vm_acc.n_skin;
    const double c_bar = g_vm_acc.skin_cos / g_vm_acc.n_skin;
    const double r_bar_raw = sqrt(s_bar * s_bar + c_bar * c_bar);
    // P0 fix: clamp r_bar <= 1.0 before log(); an unclamped r_bar > 1 makes
    // -2*log(r_bar) positive... and fp drift can push sqrt(-2*log) to -nan.
    const double r_bar = (r_bar_raw > 1.0) ? 1.0 : r_bar_raw;
    double ang_deg = atan2(s_bar, c_bar) * kRadToDeg;
    if (ang_deg < 0.0) ang_deg += 360.0;
    R.skin_iline_angle_deg = static_cast<float>(ang_deg);
    R.skin_iline_spread_deg = (r_bar > 1e-12)
        ? static_cast<float>(sqrt(-2.0 * log(r_bar)) * kRadToDeg)
        : 0.0f;
    R.skin_pixel_count = static_cast<int32_t>(g_vm_acc.n_skin);
  } else {
    R.skin_iline_angle_deg = 0.0f;
    R.skin_iline_spread_deg = 0.0f;
    R.skin_pixel_count = 0;
  }

  // OKLab deltaE*100 between skin & body means (0 if either mask absent).
  if (g_vm_acc.n_skin > 0.0 && g_vm_acc.n_body > 0.0) {
    const double sl = g_vm_acc.skin_L / g_vm_acc.n_skin;
    const double sa = g_vm_acc.skin_a / g_vm_acc.n_skin;
    const double sb = g_vm_acc.skin_b / g_vm_acc.n_skin;
    const double bl = g_vm_acc.body_L / g_vm_acc.n_body;
    const double ba = g_vm_acc.body_a / g_vm_acc.n_body;
    const double bb = g_vm_acc.body_b / g_vm_acc.n_body;
    const double dl = sl - bl, da = sa - ba, db = sb - bb;
    R.skin_face_body_delta_e = static_cast<float>(100.0 * sqrt(dl * dl + da * da + db * db));
  } else {
    R.skin_face_body_delta_e = 0.0f;
  }

  // Dynamic range usage.
  R.dynamic_range_usage = vm_clamp01(R.luma_p995 - R.luma_p005);
}

// ---- Host API ---------------------------------------------------------------

void fdit_vision_metrics_default_config(FditVisionMetricsConfig* out_cfg) {
  if (out_cfg == nullptr) return; // NULL-safe no-op
  out_cfg->clip_thresh = 0.996f;
  out_cfg->crush_thresh = 0.004f;
  out_cfg->mask_thresh = 0.5f;
  out_cfg->input_is_linear = 0;
}

int32_t fdit_vision_metrics_analyze_rgb_f32(
    const float* d_rgb_hwc,
    const float* d_skin_mask_hw_opt,
    const float* d_body_skin_mask_hw_opt,
    int32_t width,
    int32_t height,
    const FditVisionMetricsConfig* cfg,
    FditVisionMetricsResult* out_result,
    cudaStream_t stream) {
  // Guard: required pointers.
  if (d_rgb_hwc == nullptr || cfg == nullptr || out_result == nullptr) return -1;

  // Guard: geometry.
  if (width <= 0 || height <= 0) return -2;
  if ((int64_t)width * (int64_t)height > (INT64_MAX / 12)) return -2;
  if ((int64_t)width * (int64_t)height > INT32_MAX) return -2; // P1 fix: keep per-pixel index math int-safe

  // Guard: config sanity.
  if (!std::isfinite(cfg->clip_thresh) || !std::isfinite(cfg->crush_thresh) || !std::isfinite(cfg->mask_thresh)) return -2;
  if (cfg->clip_thresh < 0.90f || cfg->clip_thresh > 1.0f) return -2;
  if (cfg->crush_thresh < 0.0f || cfg->crush_thresh > 0.10f) return -2;
  if (cfg->mask_thresh < 0.01f || cfg->mask_thresh > 0.99f) return -2;
  if (cfg->input_is_linear != 0 && cfg->input_is_linear != 1) return -2;

  // Guard: device pointer alignment (4 bytes).
  if (((uintptr_t)d_rgb_hwc & 3u) != 0) return -2;
  if (d_skin_mask_hw_opt != nullptr && ((uintptr_t)d_skin_mask_hw_opt & 3u) != 0) return -2;
  if (d_body_skin_mask_hw_opt != nullptr && ((uintptr_t)d_body_skin_mask_hw_opt & 3u) != 0) return -2;

  const int64_t n_pix = (int64_t)width * (int64_t)height;

  // P0 fix: serialize against concurrent calls sharing the static device state.
  const std::lock_guard<std::mutex> api_lock(g_vm_api_mutex);

  k_vm_zero<<<1, 256, 0, stream>>>();

  int blocks = static_cast<int>((n_pix + 255) / 256);
  if (blocks < 1) blocks = 1;
  if (blocks > 4096) blocks = 4096;
  k_vm_accumulate<<<blocks, 256, 0, stream>>>(
      d_rgb_hwc, d_skin_mask_hw_opt, d_body_skin_mask_hw_opt, width, height, n_pix, *cfg);

  k_vm_finalize<<<1, 1, 0, stream>>>(width, height);

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return -3;

  err = cudaMemcpyFromSymbolAsync(out_result, g_vm_result, sizeof(*out_result), 0,
                                  cudaMemcpyDeviceToHost, stream);
  if (err != cudaSuccess) return -3;

  err = cudaStreamSynchronize(stream);
  if (err != cudaSuccess) return -3;

  return 0;
}
