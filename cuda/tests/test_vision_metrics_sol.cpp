// test_vision_metrics_sol.cpp — Wave FD-W31l verification suite for the
// Speed-of-Light fdit_vision_metrics_analyze_rgb_f32 path. Pure host C++17:
// NO __global__, NO <<<>>>. Uses ONLY the 2 public FDIT_API exports from
// fdit_vision_metrics.h plus the FDIT_VISION_METRICS_LEGACY env toggle.
//
// CUDA TEST HYGIENE: device buffers only via cudaMalloc + cudaMemcpy with byte
// counts x sizeof(T); host result buffers poisoned with raw 0x7F bytes before
// EVERY call (the API's device-side output state is a static __device__ buffer
// overwritten by k_vm_finalize on every call — poisoning the host sink before
// each capture/replay-like cycle proves full overwrite); one warm-up before
// cudaMemGetInfo delta == 0 assertions across 3 repeated cycles (SoL AND
// legacy); std::isnan (never x != NAN) + uint32_t NaN-bit comparison; no host
// stack pointers ever passed to kernels (everything goes through cudaMalloc'd
// device buffers).
#include "../include/fdit_vision_metrics.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, ...) do { \
    if (cond) { ++g_pass; } \
    else { ++g_fail; std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } \
} while (0)

static void die_on_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::printf("CUDA ERROR %s: %s\n", what, cudaGetErrorString(e)); ++g_fail; }
}

// ---------------------------------------------------------------------------
// Hygiene helpers.
// ---------------------------------------------------------------------------

static uint32_t fbits(float x) { uint32_t b; std::memcpy(&b, &x, sizeof(b)); return b; }

// NaN bit pattern via uint32_t compare (never x != NAN).
static bool f32_is_nan_bits(float x) {
    uint32_t u = fbits(x);
    return ((u >> 23) & 0xFFu) == 0xFFu && (u & 0x7FFFFFu) != 0u;
}

// Scan every float slot of the result struct for NaN bit patterns via uint32_t.
static bool result_has_nan_bits(const FditVisionMetricsResult& r) {
    const uint32_t* p = reinterpret_cast<const uint32_t*>(&r);
    for (size_t i = 0; i < sizeof(r) / sizeof(uint32_t); ++i) {
        uint32_t v = p[i]; uint32_t m = (v >> 23) & 0xFFu;
        if (m == 0xFFu && (v & 0x7FFFFFu) != 0u) return true; // NaN bits via uint32_t compare
    }
    return false;
}

static bool result_all_finite(const FditVisionMetricsResult& r) {
    const float* p = reinterpret_cast<const float*>(&r);
    for (size_t i = 0; i < sizeof(r) / sizeof(float); ++i) {
        if (!std::isfinite(p[i]) || std::isnan(p[i]) || f32_is_nan_bits(p[i])) return false;
    }
    return true; // std::isnan, never x != NAN
}

// Poison the host result sink with raw 0x7F bytes (NaN-ish pattern) before EVERY call.
static void poison(FditVisionMetricsResult* r) { std::memset(r, 0x7F, sizeof(*r)); }

// Dynamic per-call legacy toggle: exactly "1" selects legacy; anything else SoL.
static void set_legacy_env(int mode) { // 0 = unset, 1 = "1", 2 = "0", 3 = garbage "2", 4 = "" empty
#ifdef _WIN32
    const char* val = (mode == 1) ? "1" : (mode == 2) ? "0" : (mode == 3) ? "2" : (mode == 4) ? "" : nullptr;
    if (val) _putenv_s("FDIT_VISION_METRICS_LEGACY", val);
    else _putenv("FDIT_VISION_METRICS_LEGACY="); // remove -> getenv returns NULL
#else
    if (mode == 0) unsetenv("FDIT_VISION_METRICS_LEGACY");
    else {
        const char* val = (mode == 1) ? "1" : (mode == 2) ? "0" : (mode == 3) ? "2" : "";
        setenv("FDIT_VISION_METRICS_LEGACY", val, 1);
    }
#endif
}

// Upload with byte count x sizeof(T) — never .size() alone for non-byte vectors.
static void upload_f32(float* dptr, const std::vector<float>& h) {
    die_on_cuda(cudaMemcpy(dptr, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice), "upload f32");
}

// ---------------------------------------------------------------------------
// Independent FP64 CPU reference mirroring the device algorithm exactly.
// ---------------------------------------------------------------------------

static constexpr double kRadToDeg = 180.0 / 3.14159265358979323846;
static constexpr double kRefChromaMax = 0.45; // OKLab chroma histogram range [0, 0.45]

static double ref_eotf(double c) { return c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4); }
static double ref_oetf(double c) { return c <= 0.0031308 ? 12.92 * c : 1.055 * std::pow(c, 1.0 / 2.4) - 0.055; }
static double ref_clamp01(double v) { return v < 0 ? 0 : (v > 1 ? 1 : v); }

static void cpu_reference(const std::vector<float>& img, const std::vector<float>* skin,
                          const std::vector<float>* body, int w, int h,
                          const FditVisionMetricsConfig& cfg, FditVisionMetricsResult* out) {
    const int NB = 1024;
    std::vector<uint64_t> hy(NB, 0), hr(NB, 0), hg(NB, 0), hb(NB, 0), hc(NB, 0);
    double sum_y = 0, sum_y2 = 0, sum_clip = 0, sum_crush = 0, sum_c = 0;
    double uhf_sq = 0, mid_sq = 0, s_sin = 0, s_cos = 0;
    double skL = 0, skA = 0, skB = 0, bdL = 0, bdA = 0, bdB = 0;
    double n_skin = 0, n_body = 0; unsigned nnf = 0;

    auto luma_at = [&](int x, int y, double& outv) -> bool {
        const float* p = &img[((size_t)y * w + x) * 3];
        double r = p[0], g = p[1], b = p[2];
        if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b)) return false;
        if (cfg.input_is_linear) {
            r = ref_oetf(ref_clamp01(r)); g = ref_oetf(ref_clamp01(g)); b = ref_oetf(ref_clamp01(b));
        } else {
            r = ref_clamp01(r); g = ref_clamp01(g); b = ref_clamp01(b);
        }
        outv = ref_clamp01(0.2126 * r + 0.7152 * g + 0.0722 * b);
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
        auto binidx = [](double v) { int bi = (int)((float)v * 1024.0f); if (bi > 1023) bi = 1023; if (bi < 0) bi = 0; return bi; };
        hy[binidx(yv)]++; hr[binidx(er)]++; hg[binidx(eg)]++; hb[binidx(eb)]++;
        double mx = std::max({er, eg, eb}), mn = std::min({er, eg, eb});
        if (mx >= cfg.clip_thresh) sum_clip += 1;
        if (mn <= cfg.crush_thresh) sum_crush += 1;
        sum_y += yv; sum_y2 += yv * yv;
        double l_ = std::cbrt(0.4122214708 * lr + 0.5363325363 * lg + 0.0514459929 * lb);
        double m_ = std::cbrt(0.2119034982 * lr + 0.6806995451 * lg + 0.1073969566 * lb);
        double s_ = std::cbrt(0.0883024619 * lr + 0.2817188376 * lg + 0.6299787005 * lb);
        double L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_;
        double A = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_;
        double Bc = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_;
        double C = std::hypot(A, Bc);
        sum_c += C; hc[(int)std::min(1023.0, std::max(0.0, C / kRefChromaMax * 1024.0))]++;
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

    double n_finite = (double)(w * h) - (double)nnf; // equals histogram total by construction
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
    R.oklab_chroma_p95 = (float)(quant(hc, 0.95) * kRefChromaMax); // rescale by histogram range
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

// ---------------------------------------------------------------------------
// Full-field comparison: every float field within tolerance, both int fields exact.
// ---------------------------------------------------------------------------

static bool near(float a, float b, float tol) { return std::fabs(a - b) <= tol; }

static void compare_results(const FditVisionMetricsResult& g, const FditVisionMetricsResult& r,
                            const char* tag, int W, int H) {
    // Per-field tolerances: histogram quantiles may shift one bin (1/1024 ~ 0.001)
    // when MUFU approximations flip a boundary pixel; MTF energies are relative.
    const float* gf = reinterpret_cast<const float*>(&g);
    const float* rf = reinterpret_cast<const float*>(&r);
    const char* names[] = {"p005","p01","p05","p50","p95","p99","p995","mean","std","clip%","crush%",
                           "veilR","veilG","veilB","chromaMean","chromaP95","uhf","mid","angle","spread","deltaE","drange"};
    for (int k = 0; k < 22; ++k) { // all floats incl. black_veil_rgb[3] laid out contiguously
        float tol;
        if (k < 7) tol = 0.005f;                       // luma quantiles (bin-shift bound)
        else if (k == 7 || k == 8) tol = 1e-3f;        // luma mean/std
        else if (k == 9 || k == 10) tol = 0.02f;       // clip%/crush% (threshold-flip bound)
        else if (k <= 13) tol = 0.005f;                // black veil quantiles
        else if (k == 14) tol = 2e-3f;                 // chroma mean
        else if (k == 15) tol = 4e-3f;                 // chroma p95 (x0.45 rescale)
        else if (k == 16 || k == 17) {                 // MTF energies: relative + floor
            float refv = std::fabs(rf[k]);
            tol = std::max(1e-4f, refv * 2e-3f);
        }
        else if (k == 18) tol = 0.05f;                 // skin hue angle deg
        else if (k == 19) tol = 0.5f;                  // skin spread deg (log-sensitive near r_bar~1)
        else if (k == 20) tol = 0.05f;                 // deltaE*100
        else tol = 0.005f;                             // dynamic range usage
        CHECK(near(gf[k], rf[k], tol), "%s %dx%d field %s: gpu=%f ref=%f tol=%g",
              tag, W, H, names[k], gf[k], rf[k], (double)tol);
    }
    CHECK(g.skin_pixel_count == r.skin_pixel_count, "%s %dx%d skin_pixel_count exact: %d vs %d",
          tag, W, H, g.skin_pixel_count, r.skin_pixel_count);
    CHECK(g.non_finite_count == r.non_finite_count, "%s %dx%d non_finite_count exact: %d vs %d",
          tag, W, H, g.non_finite_count, r.non_finite_count);
    CHECK(!result_has_nan_bits(g), "%s %dx%d no NaN bits leak into result", tag, W, H);
    CHECK(result_all_finite(g), "%s %dx%d all result fields finite", tag, W, H);
}

// ---------------------------------------------------------------------------
// Synthetic image generator: gradient + checkerboard + shadow floor + clipped
// highlights + warm skin patch with hue jitter + distinct body patch + hostile
// NaN/+Inf/-Inf pixels sprinkled at interior and edge positions.
// ---------------------------------------------------------------------------

static void make_image(int W, int H, bool linear, std::vector<float>& img,
                       std::vector<float>& skin, std::vector<float>& body) {
    const size_t N = (size_t)W * H;
    img.assign(N * 3, 0.5f);
    skin.assign(N, 0.0f);
    body.assign(N, 0.0f);
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
        size_t i = (size_t)y * W + x;
        float base = (float)x / (float)(W > 1 ? W - 1 : 1); // horizontal gradient
        if (((x / 8) + (y / 8)) & 1) base = base * 0.5f + 0.25f; // checkerboard modulation
        if (y >= H - std::min(12, H) && x < std::max(1, W / 3)) base = base * 0.15f + 0.06f; // veiled shadow floor
        if (x >= W - std::min(6, W) && y < std::max(1, H / 4)) base = std::min(1.0f, base * 1.4f + 0.55f); // clipped highlights
        img[i * 3] = base; img[i * 3 + 1] = base * 0.85f; img[i * 3 + 2] = base * 0.7f;
        if (linear) { img[i * 3] *= 0.9f; img[i * 3 + 1] *= 0.8f; img[i * 3 + 2] *= 0.7f; } // linear-light content in [0,1]
        // Skin patch: warm hue with per-pixel jitter so circular spread is stable.
        if (x >= W / 4 && x < W / 4 + std::min(24, W) && y >= H / 3 && y < H / 3 + std::min(20, H)) {
            float jit = (float)((x * 7 + y * 13) % 17) / 17.0f; // hue jitter -> r_bar well below 1
            img[i * 3] = 0.86f + 0.05f * jit; img[i * 3 + 1] = 0.62f - 0.04f * jit; img[i * 3 + 2] = 0.52f + 0.06f * jit;
            skin[i] = 1.0f;
        }
        // Body patch: distinct hue for deltaE.
        if (x >= W / 2 && x < W / 2 + std::min(24, W) && y >= H / 3 && y < H / 3 + std::min(20, H)) {
            img[i * 3] = 0.55f; img[i * 3 + 1] = 0.75f; img[i * 3 + 2] = 0.45f; body[i] = 1.0f;
        }
    }
    // Hostile non-finite pixels: interior NaN, edge +Inf, corner -Inf.
    if (N >= 9) {
        img[((size_t)(H / 2) * W + (W / 2)) * 3 + 1] = std::numeric_limits<float>::quiet_NaN();
        img[3] = std::numeric_limits<float>::infinity();               // top-left corner component
        img[(N - 1) * 3 + 2] = -std::numeric_limits<float>::infinity(); // bottom-right corner component
    }
}

// ---------------------------------------------------------------------------
// One parity case: SoL vs legacy vs independent FP64 CPU reference.
// ---------------------------------------------------------------------------

static void parity_case(int W, int H, bool linear, bool use_skin, bool use_body, const char* tag) {
    const size_t N = (size_t)W * H;
    std::vector<float> img, skin, body;
    make_image(W, H, linear, img, skin, body);

    float* d_img = nullptr; float* d_skin = nullptr; float* d_body = nullptr;
    die_on_cuda(cudaMalloc((void**)&d_img, N * 3 * sizeof(float)), "parity malloc img");
    if (use_skin) die_on_cuda(cudaMalloc((void**)&d_skin, N * sizeof(float)), "parity malloc skin");
    if (use_body) die_on_cuda(cudaMalloc((void**)&d_body, N * sizeof(float)), "parity malloc body");
    upload_f32(d_img, img);
    if (use_skin) upload_f32(d_skin, skin);
    if (use_body) upload_f32(d_body, body);

    FditVisionMetricsConfig c; fdit_vision_metrics_default_config(&c);
    c.input_is_linear = linear ? 1 : 0;

    // SoL run (env unset).
    set_legacy_env(0);
    FditVisionMetricsResult sol; poison(&sol);
    CHECK(fdit_vision_metrics_analyze_rgb_f32(d_img, use_skin ? d_skin : nullptr, use_body ? d_body : nullptr,
                                             W, H, &c, &sol, nullptr) == 0, "%s SoL rc", tag);

    // Legacy run (env exactly "1").
    set_legacy_env(1);
    FditVisionMetricsResult leg; poison(&leg);
    CHECK(fdit_vision_metrics_analyze_rgb_f32(d_img, use_skin ? d_skin : nullptr, use_body ? d_body : nullptr,
                                             W, H, &c, &leg, nullptr) == 0, "%s legacy rc", tag);
    set_legacy_env(0);

    // Independent FP64 CPU reference.
    FditVisionMetricsResult ref; poison(&ref);
    cpu_reference(img, use_skin ? &skin : nullptr, use_body ? &body : nullptr, W, H, c, &ref);

    compare_results(sol, ref, tag, W, H);   // SoL vs FP64 reference
    compare_results(leg, ref, tag, W, H);   // legacy vs FP64 reference (regression guard)
    compare_results(sol, leg, tag, W, H);   // SoL vs legacy

    cudaFree(d_img);
    if (d_skin) cudaFree(d_skin);
    if (d_body) cudaFree(d_body);
}

// ---------------------------------------------------------------------------
int main() {
    std::printf("== test_vision_metrics_sol: parity / hostile / toggle / leak / ABBA ==\n");
    cudaFree(0); // ensure context exists before error-path calls

    // --- [0] Layout & defaults -------------------------------------------------
    static_assert(sizeof(FditVisionMetricsConfig) == 16, "cfg size");
    static_assert(sizeof(FditVisionMetricsResult) == 96, "result size");
    FditVisionMetricsConfig cfg; std::memset(&cfg, 0xAB, sizeof(cfg));
    fdit_vision_metrics_default_config(&cfg);
    CHECK(near(cfg.clip_thresh, 0.996f, 1e-6f), "clip default %f", cfg.clip_thresh);
    CHECK(near(cfg.crush_thresh, 0.004f, 1e-6f), "crush default");
    CHECK(near(cfg.mask_thresh, 0.5f, 1e-6f), "mask default");
    CHECK(cfg.input_is_linear == 0, "linear default");
    fdit_vision_metrics_default_config(nullptr); // NULL-safe no-op, must not crash

    // --- [1] Error-code parity: full -1/-2 surface on BOTH paths ----------------
    {
        void* d_tmp = nullptr;
        die_on_cuda(cudaMalloc(&d_tmp, 4 * 16), "errpath malloc");
        die_on_cuda(cudaMemset(d_tmp, 0, 4 * 16), "errpath memset"); // byte count via memset size

        struct ErrCase { const char* tag; const float* rgb; const float* skin; const float* body; int w; int h; const FditVisionMetricsConfig* c; int expect; };
        std::vector<ErrCase> cases;
        cases.push_back({"null rgb", nullptr, nullptr, nullptr, 8, 8, &cfg, -1});
        cases.push_back({"null cfg", (const float*)d_tmp, nullptr, nullptr, 8, 8, nullptr, -1});
        cases.push_back({"null result", (const float*)d_tmp, nullptr, nullptr, 4, 4, &cfg, -1});
        { FditVisionMetricsConfig b = cfg; b.clip_thresh = 1.5f;  cases.push_back({"clip range", (const float*)d_tmp, nullptr, nullptr, 4, 8, &b, -2}); }
        { FditVisionMetricsConfig b = cfg; b.crush_thresh = -0.1f; cases.push_back({"crush range", (const float*)d_tmp, nullptr, nullptr, 4, 8, &b, -2}); }
        { FditVisionMetricsConfig b = cfg; b.mask_thresh = 0.995f; cases.push_back({"mask range", (const float*)d_tmp, nullptr, nullptr, 4, 8, &b, -2}); }
        { FditVisionMetricsConfig b = cfg; b.input_is_linear = 7;  cases.push_back({"linear enum", (const float*)d_tmp, nullptr, nullptr, 4, 8, &b, -2}); }
        { FditVisionMetricsConfig b = cfg; b.clip_thresh = std::numeric_limits<float>::quiet_NaN(); cases.push_back({"nan clip", (const float*)d_tmp, nullptr, nullptr, 4, 8, &b, -2}); }
        cases.push_back({"neg width", (const float*)d_tmp, nullptr, nullptr, -4, 8, &cfg, -2});
        cases.push_back({"zero height", (const float*)d_tmp, nullptr, nullptr, 4, 0, &cfg, -2});
        cases.push_back({"misalign", reinterpret_cast<const float*>((uintptr_t)d_tmp + 1), nullptr, nullptr, 4, 8, &cfg, -2});
        cases.push_back({"misalign skin", (const float*)d_tmp, reinterpret_cast<const float*>((uintptr_t)d_tmp + 2), nullptr, 4, 8, &cfg, -2});

        for (int mode : {0, 1}) { // unset (SoL) and "1" (legacy): identical rc surface
            set_legacy_env(mode);
            for (size_t k = 0; k < cases.size(); ++k) {
                const ErrCase& ec = cases[k];
                FditVisionMetricsResult res; poison(&res);
                int rc = fdit_vision_metrics_analyze_rgb_f32(ec.rgb, ec.skin, ec.body, ec.w, ec.h,
                                                             ec.c,
                                                             std::strcmp(ec.tag, "null result") == 0 ? nullptr : &res,
                                                             nullptr);
                CHECK(rc == ec.expect, "[1] mode=%d case %s: rc=%d expected %d", mode, ec.tag, rc, ec.expect);
            }
        }
        set_legacy_env(0);
        cudaFree(d_tmp);
    }

    // --- [2] Exhaustive parity: all 8 template combos x non-multiple-of-32 dims --
    {
        const int dims[][2] = { {97, 61}, {257, 193} };
        for (int d = 0; d < 2; ++d) {
            const int W = dims[d][0], H = dims[d][1];
            for (int lin = 0; lin < 2; ++lin)
                for (int sk = 0; sk < 2; ++sk)
                    for (int bd = 0; bd < 2; ++bd) {
                        char tag[96];
                        std::snprintf(tag, sizeof(tag), "[2] %dx%d lin=%d skin=%d body=%d", W, H, lin, sk, bd);
                        parity_case(W, H, lin != 0, sk != 0, bd != 0, tag);
                    }
        }
    }

    // --- [3] Edge MTF domains: 1x1 and 5x5 --------------------------------------
    {
        parity_case(1, 1, false, true, true, "[3] 1x1 sRGB masked");
        parity_case(1, 1, true, false, false, "[3] 1x1 linear nomask");
        parity_case(5, 5, false, true, false, "[3] 5x5 sRGB skin");   // UHF domain exists, Mid domain empty
        parity_case(5, 5, true, true, true, "[3] 5x5 linear masked"); // both MTF domains empty -> exact zeros
    }

    // --- [4] Hostile NaN/Inf/OOB inputs ------------------------------------------
    {
        // Flat + NaN: MTF skips pixels with any non-finite neighbor so flat stays exact 0.0f.
        const int W = 64, H = 64; const size_t N = (size_t)W * H;
        std::vector<float> img(N * 3, 0.37f); // flat gray content
        img[(N / 2) * 3] = std::numeric_limits<float>::quiet_NaN();       // interior NaN center
        img[(N / 2) * 3 + 3] = std::numeric_limits<float>::infinity();    // its right neighbor +Inf
        float* d_img = nullptr; die_on_cuda(cudaMalloc((void**)&d_img, N * 3 * sizeof(float)), "flat malloc");
        upload_f32(d_img, img);
        FditVisionMetricsConfig c; fdit_vision_metrics_default_config(&c);
        for (int mode : {0, 1}) {
            set_legacy_env(mode);
            FditVisionMetricsResult r; poison(&r);
            CHECK(fdit_vision_metrics_analyze_rgb_f32(d_img, nullptr, nullptr, W, H, &c, &r, nullptr) == 0, "[4] flat+NaN rc mode=%d", mode);
            CHECK(r.non_finite_count == 2, "[4] flat+NaN non_finite==2 mode=%d got %d", mode, r.non_finite_count);
            CHECK(!std::isnan(r.mtf_uhf_energy) && !std::isnan(r.mtf_mid_energy), "[4] flat+NaN MTF finite mode=%d", mode);
            CHECK(r.mtf_uhf_energy <= 1e-5f && r.mtf_mid_energy <= 1e-5f,
                  "[4] flat+NaN MTF ~0 mode=%d uhf=%g mid=%g", mode, r.mtf_uhf_energy, r.mtf_mid_energy);
            CHECK(result_all_finite(r), "[4] flat+NaN all fields finite mode=%d", mode);
        }
        set_legacy_env(0);
        cudaFree(d_img);

        // 3x3 flat + NaN at the only MTF-domain pixel: the skip mechanism leaves
        // ZERO contributing pixels -> mtf energies EXACTLY 0.0f on both paths.
        {
            const int W = 3, H = 3; const size_t N = (size_t)W * H;
            std::vector<float> img(N * 3, 0.5f);
            img[(N / 2) * 3 + 1] = std::numeric_limits<float>::quiet_NaN(); // center NaN -> sole UHF pixel skipped; Mid domain empty (w<7)
            float* d_img = nullptr; die_on_cuda(cudaMalloc((void**)&d_img, N * 3 * sizeof(float)), "3x3 malloc");
            upload_f32(d_img, img);
            FditVisionMetricsConfig c; fdit_vision_metrics_default_config(&c);
            for (int mode : {0, 1}) {
                set_legacy_env(mode);
                FditVisionMetricsResult r; poison(&r);
                CHECK(fdit_vision_metrics_analyze_rgb_f32(d_img, nullptr, nullptr, W, H, &c, &r, nullptr) == 0, "[4] 3x3 rc mode=%d", mode);
                CHECK(r.non_finite_count == 1, "[4] 3x3 non_finite==1 mode=%d got %d", mode, r.non_finite_count);
                CHECK(fbits(r.mtf_uhf_energy) == fbits(0.0f), "[4] 3x3 uhf EXACT 0.0f mode=%d got %x", mode, fbits(r.mtf_uhf_energy));
                CHECK(fbits(r.mtf_mid_energy) == fbits(0.0f), "[4] 3x3 mid EXACT 0.0f mode=%d got %x", mode, fbits(r.mtf_mid_energy));
            }
            set_legacy_env(0);
            cudaFree(d_img);
        }

        // All-NaN degenerate image: every field exact zeros, non_finite_count == N.
        {
            const int W = 17, H = 13; const size_t N = (size_t)W * H;
            std::vector<float> img(N * 3);
            for (size_t i = 0; i < N * 3; ++i) img[i] = std::numeric_limits<float>::quiet_NaN();
            float* d_img = nullptr; die_on_cuda(cudaMalloc((void**)&d_img, N * 3 * sizeof(float)), "allnan malloc");
            upload_f32(d_img, img);
            FditVisionMetricsConfig c; fdit_vision_metrics_default_config(&c);
            for (int mode : {0, 1}) {
                set_legacy_env(mode);
                FditVisionMetricsResult r; poison(&r);
                CHECK(fdit_vision_metrics_analyze_rgb_f32(d_img, nullptr, nullptr, W, H, &c, &r, nullptr) == 0, "[4] all-NaN rc mode=%d", mode);
                CHECK(r.non_finite_count == (int32_t)N, "[4] all-NaN count==%zu mode=%d got %d", N, mode, r.non_finite_count);
                bool all_zero = true;
                const float* p = reinterpret_cast<const float*>(&r);
                for (size_t i = 0; i < sizeof(r) / sizeof(float) - 2; ++i) if (p[i] != 0.0f) all_zero = false; // skip the two int32 fields
                CHECK(all_zero, "[4] all-NaN degenerate exact zeros mode=%d", mode);
                CHECK(r.skin_pixel_count == 0 && !result_has_nan_bits(r), "[4] all-NaN skin==0 no NaN bits mode=%d", mode);
            }
            set_legacy_env(0);
            cudaFree(d_img);
        }

        // +Inf / NaN mask values must be excluded from skin/body stats (P1 fix).
        {
            const int W = 8, H = 8; const size_t N = (size_t)W * H;
            std::vector<float> img(N * 3, 0.5f), skin(N, 0.0f), body(N, 0.0f);
            skin[N - 1] = std::numeric_limits<float>::infinity();
            body[N - 1] = std::numeric_limits<float>::quiet_NaN(); // would pass >= mask_thresh unguarded
            float* d_img = nullptr; float* d_skin = nullptr; float* d_body = nullptr;
            die_on_cuda(cudaMalloc((void**)&d_img, N * 3 * sizeof(float)), "mask malloc img");
            die_on_cuda(cudaMalloc((void**)&d_skin, N * sizeof(float)), "mask malloc skin");
            die_on_cuda(cudaMalloc((void**)&d_body, N * sizeof(float)), "mask malloc body");
            upload_f32(d_img, img); upload_f32(d_skin, skin); upload_f32(d_body, body);
            FditVisionMetricsConfig c; fdit_vision_metrics_default_config(&c);
            for (int mode : {0, 1}) {
                set_legacy_env(mode);
                FditVisionMetricsResult r; poison(&r);
                CHECK(fdit_vision_metrics_analyze_rgb_f32(d_img, d_skin, d_body, W, H, &c, &r, nullptr) == 0, "[4] inf-mask rc mode=%d", mode);
                CHECK(r.skin_pixel_count == 0, "[4] +Inf skin excluded mode=%d got %d", mode, r.skin_pixel_count);
                CHECK(r.skin_face_body_delta_e == 0.0f, "[4] NaN body excluded deltaE==0 mode=%d got %f", mode, r.skin_face_body_delta_e);
                CHECK(!result_has_nan_bits(r), "[4] inf-mask no NaN bits mode=%d", mode);
            }
            set_legacy_env(0);
            cudaFree(d_img); cudaFree(d_skin); cudaFree(d_body);
        }
    }

    // --- [5] Dynamic FDIT_VISION_METRICS_LEGACY toggle: 0/1/unset/garbage --------
    {
        const int W = 97, H = 61; const size_t N = (size_t)W * H;
        std::vector<float> img, skin, body;
        make_image(W, H, false, img, skin, body);
        float* d_img = nullptr; float* d_skin = nullptr; float* d_body = nullptr;
        die_on_cuda(cudaMalloc((void**)&d_img, N * 3 * sizeof(float)), "toggle malloc img");
        die_on_cuda(cudaMalloc((void**)&d_skin, N * sizeof(float)), "toggle malloc skin");
        die_on_cuda(cudaMalloc((void**)&d_body, N * sizeof(float)), "toggle malloc body");
        upload_f32(d_img, img); upload_f32(d_skin, skin); upload_f32(d_body, body);
        FditVisionMetricsConfig c; fdit_vision_metrics_default_config(&c);

        FditVisionMetricsResult r_unset, r_zero, r_one, r_garbage, r_empty;
        poison(&r_unset); poison(&r_zero); poison(&r_one); poison(&r_garbage); poison(&r_empty);
        set_legacy_env(0); // unset -> SoL
        CHECK(fdit_vision_metrics_analyze_rgb_f32(d_img, d_skin, d_body, W, H, &c, &r_unset, nullptr) == 0, "[5] unset rc");
        set_legacy_env(2); // "0" -> SoL
        CHECK(fdit_vision_metrics_analyze_rgb_f32(d_img, d_skin, d_body, W, H, &c, &r_zero, nullptr) == 0, "[5] zero rc");
        set_legacy_env(1); // exactly "1" -> legacy
        CHECK(fdit_vision_metrics_analyze_rgb_f32(d_img, d_skin, d_body, W, H, &c, &r_one, nullptr) == 0, "[5] one rc");
        set_legacy_env(3); // garbage "2" -> SoL (only exactly "1" is legacy)
        CHECK(fdit_vision_metrics_analyze_rgb_f32(d_img, d_skin, d_body, W, H, &c, &r_garbage, nullptr) == 0, "[5] garbage rc");
        set_legacy_env(4); // empty string -> SoL
        CHECK(fdit_vision_metrics_analyze_rgb_f32(d_img, d_skin, d_body, W, H, &c, &r_empty, nullptr) == 0, "[5] empty rc");
        set_legacy_env(0);

        compare_results(r_zero, r_unset, "[5] zero==unset", W, H);
        compare_results(r_garbage, r_unset, "[5] garbage==unset", W, H);
        compare_results(r_empty, r_unset, "[5] empty==unset", W, H);
        compare_results(r_one, r_unset, "[5] legacy vs SoL", W, H);

        cudaFree(d_img); cudaFree(d_skin); cudaFree(d_body);
    }

    // --- [6] Zero-byte VRAM leak check x3 (SoL + legacy), warm-up first ----------
    {
        const int W = 640, H = 480; const size_t N = (size_t)W * H;
        std::vector<float> img(N * 3), skin(N), body(N);
        make_image(W, H, false, img, skin, body);
        float* d_img = nullptr; float* d_skin = nullptr; float* d_body = nullptr;
        die_on_cuda(cudaMalloc((void**)&d_img, N * 3 * sizeof(float)), "leak malloc img");
        die_on_cuda(cudaMalloc((void**)&d_skin, N * sizeof(float)), "leak malloc skin");
        die_on_cuda(cudaMalloc((void**)&d_body, N * sizeof(float)), "leak malloc body");
        upload_f32(d_img, img); upload_f32(d_skin, skin); upload_f32(d_body, body);
        FditVisionMetricsConfig c; fdit_vision_metrics_default_config(&c);
        FditVisionMetricsResult r; poison(&r);

        for (int mode : {0, 1}) { // SoL then legacy
            set_legacy_env(mode);
            // Warm up ONCE before any cudaMemGetInfo delta assertion.
            CHECK(fdit_vision_metrics_analyze_rgb_f32(d_img, d_skin, d_body, W, H, &c, &r, nullptr) == 0, "[6] mode=%d warmup rc", mode);
            size_t free_a = 0, total_a = 0;
            die_on_cuda(cudaMemGetInfo(&free_a, &total_a), "[6] memgetinfo a");
            for (int cycle = 0; cycle < 3; ++cycle) { // 3 repeated cycles; poison sink before each
                poison(&r);
                CHECK(fdit_vision_metrics_analyze_rgb_f32(d_img, d_skin, d_body, W, H, &c, &r, nullptr) == 0, "[6] mode=%d cycle %d rc", mode, cycle);
                CHECK(!result_has_nan_bits(r), "[6] mode=%d cycle %d no NaN bits after overwrite", mode, cycle);
            }
            size_t free_b = 0, total_b = 0;
            die_on_cuda(cudaMemGetInfo(&free_b, &total_b), "[6] memgetinfo b");
            long long delta = (long long)free_b - (long long)free_a;
            std::printf("  [6] mode=%d free delta over 3 cycles = %lld bytes\n", mode, delta);
            CHECK(delta == 0, "[6] mode=%d zero VRAM leak: delta == 0 across 3 cycles", mode);
        }
        set_legacy_env(0);
        cudaFree(d_img); cudaFree(d_skin); cudaFree(d_body);
    }

    // --- [7] Honest interleaved ABBA benchmark @ 26MP (6240x4160) -----------------
    {
        const int BW = 6240, BH = 4160; // 26 MP
        const size_t BIG_N = (size_t)BW * BH * 3;
        const size_t BIG_M = (size_t)BW * BH;
        float *d_bimg = nullptr, *d_bskin = nullptr, *d_bbody = nullptr;
        die_on_cuda(cudaMalloc((void**)&d_bimg, BIG_N * sizeof(float)), "[7] malloc img");
        die_on_cuda(cudaMalloc((void**)&d_bskin, BIG_M * sizeof(float)), "[7] malloc skin");
        die_on_cuda(cudaMalloc((void**)&d_bbody, BIG_M * sizeof(float)), "[7] malloc body");

        std::vector<float> bimg(BIG_N), bskin(BIG_M), bbody(BIG_M);
        for (size_t i = 0; i < BIG_N; i += 3) { // synthetic gradient content (byte count x sizeof(T) on upload)
            float v = (float)((i / 3) % 1000) / 1000.0f;
            bimg[i] = v; bimg[i + 1] = v * 0.9f; bimg[i + 2] = v * 0.8f;
        }
        for (size_t i = 0; i < BIG_M; ++i) {
            bskin[i] = ((i % 97) == 0) ? 1.0f : ((i % 5) == 0 ? 0.8f : 0.2f);   // sparse-ish skin mask with NaN-free values
            bbody[i] = ((i % 131) == 0) ? 1.0f : 0.1f;                           // sparse body mask
        }
        upload_f32(d_bimg, bimg); upload_f32(d_bskin, bskin); upload_f32(d_bbody, bbody);

        struct BenchCfg { const char* name; bool linear; bool masked; };
        const BenchCfg bcfs[] = {
            {"sRGB masked (skin+body)", false, true},
            {"sRGB nomask",             false, false},
            {"linear masked (skin+body)", true, true},
            {"linear nomask",           true, false},
        };

        auto run_once = [&](const BenchCfg& bc, FditVisionMetricsResult* out) -> int32_t {
            FditVisionMetricsConfig c; fdit_vision_metrics_default_config(&c);
            c.input_is_linear = bc.linear ? 1 : 0;
            return fdit_vision_metrics_analyze_rgb_f32(d_bimg, bc.masked ? d_bskin : nullptr,
                                                       bc.masked ? d_bbody : nullptr, BW, BH, &c, out, nullptr);
        };
        auto timed_side = [&](const BenchCfg& bc, bool legacy) -> double {
            set_legacy_env(legacy ? 1 : 0);
            cudaEvent_t t0, t1;
            die_on_cuda(cudaEventCreate(&t0), "[7] event0");
            die_on_cuda(cudaEventCreate(&t1), "[7] event1");
            FditVisionMetricsResult r; poison(&r); // poison sink before every timed call
            die_on_cuda(cudaEventRecord(t0), "[7] record t0");
            int32_t rc = run_once(bc, &r);
            CHECK(rc == 0, "[7] bench rc");
            die_on_cuda(cudaEventRecord(t1), "[7] record t1");
            die_on_cuda(cudaEventSynchronize(t1), "[7] event sync");
            float ms = 0.f;
            die_on_cuda(cudaEventElapsedTime(&ms, t0, t1), "[7] elapsed");
            die_on_cuda(cudaEventDestroy(t0), "[7] destroy t0");
            die_on_cuda(cudaEventDestroy(t1), "[7] destroy t1");
            set_legacy_env(0); // always unset after legacy checks
            return (double)ms;
        };

        std::printf("[7] ABBA 26MP benchmark (median of 5 samples/side per config)\n");
        for (const BenchCfg& bc : bcfs) {
            FditVisionMetricsResult wr; poison(&wr);
            // Warm up ONCE per mode before timing (rule 4).
            set_legacy_env(1); CHECK(run_once(bc, &wr) == 0, "[7] warmup L rc"); set_legacy_env(0);
            CHECK(run_once(bc, &wr) == 0, "[7] warmup S rc");

            std::vector<double> leg_s, sol_s;
            for (int rep = 0; rep < 5; ++rep) { // symmetric A B B A ordering per rep
                leg_s.push_back(timed_side(bc, true));
                sol_s.push_back(timed_side(bc, false));
                sol_s.push_back(timed_side(bc, false));
                leg_s.push_back(timed_side(bc, true));
            }
            auto median_of = [](std::vector<double> v) {
                std::sort(v.begin(), v.end());
                const size_t n = v.size();
                return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
            };
            const double leg_med = median_of(leg_s);
            const double sol_med = median_of(sol_s);
            const double speedup = leg_med / sol_med;
            std::printf("  %-28s legacy %8.3f ms | SoL %8.3f ms | speedup %.2fx\n", bc.name, leg_med, sol_med, speedup);
            CHECK(leg_med > 0.0 && sol_med > 0.0, "[7] positive timings for %s", bc.name);
            CHECK(sol_med <= leg_med * 1.05, "[7] SoL not meaningfully slower than legacy for %s", bc.name);
        }

        cudaFree(d_bimg); cudaFree(d_bskin); cudaFree(d_bbody);
    }

    set_legacy_env(0); // leave the environment clean

    std::printf("== test_vision_metrics_sol done: %d passed, %d failed ==\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
