// test_vision3_grain.cpp -- Wave FD-W16c (FM-39) verification suite.
// CUDA TEST HYGIENE: device buffers only via cudaMalloc((void**)&p,...) + cudaMemcpy with byte counts x sizeof(T); outputs poisoned before graph capture & replay; one warm-up before cudaMemGetInfo delta checks; std::isnan + uint32_t NaN-bit checks.
#include "../include/fdit_vision3_grain.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <cstring>
#include <limits>
#include <vector>

static int g_failures = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::printf("FAIL: %s (line %d)\n", msg, __LINE__); ++g_failures; } } while (0)

static void die_on_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::printf("CUDA ERROR %s: %s\n", what, cudaGetErrorString(e)); ++g_failures; }
}

static bool bits_look_like_nan(float x) {
    if (!std::isnan(x)) return false;
    uint32_t bits; std::memcpy(&bits, &x, sizeof(bits));
    return ((bits >> 23) & 0xFFu) == 0xFFu && (bits & 0x7FFFFFu) != 0u; // canonical NaN bit check
}

static uint32_t fbits(float x) { uint32_t b; std::memcpy(&b, &x, sizeof(b)); return b; }

static bool bitwise_eq(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) if (fbits(a[i]) != fbits(b[i])) return false;
    return true;
}

static double max_abs_err(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0;
    size_t n = a.size() < b.size() ? a.size() : b.size();
    for (size_t i = 0; i < n; ++i) { double d = std::fabs((double)a[i] - (double)b[i]); if (d > m) m = d; }
    return m;
}

// ---------------------------------------------------------------------------
// FP64 CPU reference mirroring the GPU algorithm (same integer hash, reflection,
// weights, envelope, soft light, incremental opacity blend).
// ---------------------------------------------------------------------------
namespace ref {

inline int reflect(int v, int n) {
    if (n <= 1) return 0;
    int period = 2 * (n - 1);
    int m = v % period; if (m < 0) m += period;
    if (m >= n) m = period - m;
    return m;
}

inline double hash_normal(int gx, int gy, uint32_t seed_u, int pair_idx) {
    uint32_t s_raw = ((uint32_t)seed_u * 747796405u + (uint32_t)pair_idx * 1597334677u) & 0x7FFFFFFFu;
    uint32_t h1 = (uint32_t)gx * 374761393u + (uint32_t)gy * 668265263u + s_raw;
    h1 = (h1 ^ (uint32_t)((int32_t)h1 >> 13)) * 1274126177u;
    h1 = (h1 ^ (uint32_t)((int32_t)h1 >> 16)) & 0x7FFFFFFFu;
    uint32_t s_raw2 = (s_raw ^ 0x45D9F3Bu) & 0x7FFFFFFFu;
    uint32_t h2 = (uint32_t)gx * 1103515245u + (uint32_t)gy * 1664525u + s_raw2;
    h2 = (h2 ^ (uint32_t)((int32_t)h2 >> 13)) * 1274126177u;
    h2 = (h2 ^ (uint32_t)((int32_t)h2 >> 16)) & 0x7FFFFFFFu;
    const double inv_max = 1.0 / 2147483648.0;
    double u1 = ((double)h1 + 0.5) * inv_max; if (u1 < 1e-7) u1 = 1e-7;
    double r = std::sqrt(-2.0 * std::log(u1));
    double th = ((double)h2 + 0.5) * inv_max * 6.28318530717958647692;
    return r * std::cos(th);
}

inline double clamp01(double x) { return x < 0 ? 0 : (x > 1 ? 1 : x); }
inline double srgb_to_lin(double c) { return c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4); }
inline double lin_to_srgb(double l) { return l <= 0.0031308 ? l * 12.92 : 1.055 * std::pow(l, 1.0 / 2.4) - 0.055; }
inline double smoothstep(double e0, double e1, double x) {
    double t = clamp01((x - e0) / (e1 - e0)); return t * t * (3 - 2 * t);
}
inline double soft_light(double b, double s) {
    if (s <= 0.5) return b - (1 - 2 * s) * b * (1 - b);
    double d = std::sqrt(b < 0 ? 0 : b);
    return b + (2 * s - 1) * (d - b);
}

inline void build_weights(double sig, int& out_r, double (&w)[21]) {
    for (int i = 0; i <= 20; ++i) w[i] = 0;
    if (sig < 0.25) { out_r = 0; w[0] = 1; return; }
    int r = (int)std::ceil(3.0 * sig); if (r < 1) r = 1; if (r > 20) r = 20;
    out_r = r;
    double sum = 0;
    for (int i = 0; i <= r; ++i) { double wi = std::exp(-0.5 * i * i / (sig * sig)); w[i] = wi; sum += (i == 0) ? wi : 2 * wi; }
    for (int i = 0; i <= r; ++i) w[i] /= sum;
}

} // namespace ref

static void cpu_reference(const std::vector<float>& src, std::vector<float>& dst,
                          std::vector<float>* gray50, const std::vector<float>* mask,
                          int W, int H, const FditVision3GrainConfig& cfg) {
    const int eff_w = cfg.full_w > 0 ? cfg.full_w : W;
    const int eff_h = cfg.full_h > 0 ? cfg.full_h : H;

    // Fields for hash pair indices 0..2 (channels) and 3 (luma-referenced shared).
    std::vector<std::vector<double>> field(4, std::vector<double>((size_t)W * H));
    for (int pi = 0; pi < 4; ++pi)
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                int gx = ref::reflect(cfg.tile_x0 + x, eff_w);
                int gy = ref::reflect(cfg.tile_y0 + y, eff_h);
                field[pi][(size_t)y * W + x] = ref::hash_normal(gx, gy, (uint32_t)cfg.seed, pi);
            }

    auto build_set = [&](double sc, int& r1o, int& r2o, double (&w1o)[21], double (&w2o)[21], double& inv_stdo) {
        double a = 0.55 * cfg.size_px * sc, b = 1.45 * cfg.size_px * sc;
        ref::build_weights(std::sqrt(a * a + cfg.mtf_sigma_px * cfg.mtf_sigma_px), r1o, w1o);
        ref::build_weights(std::sqrt(b * b + cfg.mtf_sigma_px * cfg.mtf_sigma_px), r2o, w2o);
        double n2 = 0, n1 = 0, dot = 0;
        for (int k = -r2o; k <= r2o; ++k) {
            int ak = k < 0 ? -k : k;
            n2 += w2o[ak] * w2o[ak];
            if (ak <= r1o) { n1 += w1o[ak] * w1o[ak]; dot += w1o[ak] * w2o[ak]; }
        }
        double omr = 1 - cfg.roughness;
        double var = omr * omr * n2 * n2 + cfg.roughness * cfg.roughness * n1 * n1 + 2 * omr * cfg.roughness * dot * dot;
        double s = std::sqrt(var); if (s < 1e-6) s = 1e-6;
        inv_stdo = 1.0 / s;
    };

    int rY1, rY2; double wY1[21], wY2[21], inv_std_Y;
    build_set(1.0, rY1, rY2, wY1, wY2, inv_std_Y); // luma reference: scale-independent

    int r1[3], r2[3]; double w1[3][21], w2[3][21], inv_std[3];
    for (int c = 0; c < 3; ++c) {
        double sc = cfg.monochrome ? 1.0 : cfg.size_scale_rgb[c];
        build_set(sc, r1[c], r2[c], w1[c], w2[c], inv_std[c]);
    }

    // Luma/chroma grain shares (mirror of GPU precompute).
    double cr_share = cfg.chroma_ratio, a_y, a_c;
    if (cfg.monochrome || cr_share <= 1e-5) { a_y = 1.0; a_c = 0.0; }
    else { double ocr = 1.0 - cr_share; double mn = 1.0 / std::sqrt(ocr * ocr + cr_share * cr_share); a_y = ocr * mn; a_c = cr_share * mn; }

    auto clump_of = [&](const std::vector<double>& fld, int rr1, int rr2, const double* ww1, const double* ww2,
                        double inv_std_v, int y, int x) {
        double v1 = 0, v2 = 0; // separable-equivalent double sum with reflected sampling
        for (int ky = -rr2; ky <= rr2; ++ky) {
            int sy = ref::reflect(y + ky, eff_h);
            double wy2 = ww2[ky < 0 ? -ky : ky];
            double wy1 = (ky >= -rr1 && ky <= rr1) ? ww1[ky < 0 ? -ky : ky] : 0.0;
            for (int kx = -rr2; kx <= rr2; ++kx) {
                int sx = ref::reflect(x + kx, eff_w);
                v2 += wy2 * ww2[kx < 0 ? -kx : kx] * fld[(size_t)sy * W + sx];
                if (wy1 != 0.0) v1 += wy1 * ww1[kx < 0 ? -kx : kx] * fld[(size_t)sy * W + sx];
            }
        }
        double omr = 1 - cfg.roughness;
        return (omr * v2 + cfg.roughness * v1) * inv_std_v;
    };

    double l_peak = cfg.env_alpha / (cfg.env_alpha + cfg.env_beta);
    double peak = std::pow(l_peak / cfg.env_l0, cfg.env_alpha) * std::pow((1 - l_peak) / (1 - cfg.env_l0), cfg.env_beta);
    if (peak < 1e-6) peak = 1e-6;
    double inv_peak = 1.0 / peak;

    double grain_amp = cfg.amount * cfg.strength * 0.16; // Vision3 spec amplitude scale
    double op_norm = ref::clamp01(cfg.opacity * 0.01);

    dst.assign((size_t)W * H * 3, 0.f);
    if (gray50) gray50->assign((size_t)W * H * 3, 0.f);

    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const double n_y = clump_of(field[3], rY1, rY2, wY1, wY2, inv_std_Y, y, x);
            double n_field[3] = {0, 0, 0};
            if (!cfg.monochrome)
                for (int c = 0; c < 3; ++c)
                    n_field[c] = clump_of(field[c], r1[c], r2[c], w1[c], w2[c], inv_std[c], y, x);

            size_t base = ((size_t)y * W + x) * 3;
            double src_lin[3], base_trc[3];
            for (int ch = 0; ch < 3; ++ch) {
                double v = src[base + ch];
                if (!std::isfinite(v)) v = 0;
                if (cfg.input_is_linear) { src_lin[ch] = v; base_trc[ch] = ref::lin_to_srgb(ref::clamp01(v)); }
                else { base_trc[ch] = ref::clamp01(v); src_lin[ch] = ref::srgb_to_lin(base_trc[ch]); }
            }
            double luma = ref::clamp01(0.2126 * src_lin[0] + 0.7152 * src_lin[1] + 0.0722 * src_lin[2]);
            double Lc = ref::clamp01(ref::lin_to_srgb(luma));
            double env = 0;
            if (Lc > 0.015 && Lc < 0.985) {
                double lo = ref::smoothstep(0.015, 0.085, Lc);
                double hi = ref::smoothstep(0.985, 0.87, Lc);
                double shape = std::pow(Lc / cfg.env_l0, cfg.env_alpha) * std::pow((1 - Lc) / (1 - cfg.env_l0), cfg.env_beta);
                env = ref::clamp01(lo * hi * shape * inv_peak); // clamp luminance envelope to [0,1]
            }
            if (mask) { double m = (*mask)[(size_t)y * W + x]; if (!std::isfinite(m)) m = 0; env *= ref::clamp01(m); }
            for (int ch = 0; ch < 3; ++ch) {
                // Mirror GPU a_y/a_c mix: monochrome -> pure luma field; color -> normalized mix.
                double nc = cfg.monochrome ? n_y : (a_y * n_y + a_c * n_field[ch]);
                double g50 = ref::clamp01(nc * env * grain_amp + 0.5);
                if (gray50) (*gray50)[base + ch] = (float)g50;
                double b = base_trc[ch];
                double blended = ref::soft_light(b, g50);
                double out_trc = ref::clamp01(b + (blended - b) * op_norm);
                dst[base + ch] = (float)(cfg.input_is_linear ? ref::srgb_to_lin(out_trc) : out_trc);
            }
        }
    }
}

static void upload(float* dptr, const std::vector<float>& h) {
    die_on_cuda(cudaMemcpy(dptr, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice), "upload");
}

static void download_into(std::vector<float>& h, const float* dptr, size_t count) {
    h.assign(count, 0.f);
    die_on_cuda(cudaMemcpy(h.data(), dptr, count * sizeof(float), cudaMemcpyDeviceToHost), "download");
}

static void poison(float* dptr, size_t count) {
    std::vector<float> nanv(count, std::numeric_limits<float>::quiet_NaN());
    die_on_cuda(cudaMemcpy(dptr, nanv.data(), nanv.size() * sizeof(float), cudaMemcpyHostToDevice), "poison");
}

// ---------------------------------------------------------------------------
int main() {
    // --- Layout & defaults ---
    static_assert(sizeof(FditVision3GrainConfig) == 80, "config size");
    static_assert(alignof(FditVision3GrainConfig) == 4, "config align");
    FditVision3GrainConfig def{};
    fdit_vision3_grain_default_config(&def);
    CHECK(def.amount == 0.40f && def.strength == 1.0f && def.size_px == 1.65f && def.roughness == 0.45f, "defaults A");
    CHECK(def.size_scale_rgb[0] == 0.84f && def.size_scale_rgb[1] == 1.0f && def.size_scale_rgb[2] == 1.32f, "defaults B");
    CHECK(def.mtf_sigma_px == 0.42f && def.env_l0 == 0.48f && def.env_alpha == 1.6f && def.env_beta == 1.73f, "defaults C");
    CHECK(def.opacity == 26.0f && def.seed == 5219 && def.monochrome == 0 && def.input_is_linear == 0, "defaults D");
    fdit_vision3_grain_default_config(nullptr); // NULL-safe no-op

    const int W = 32, H = 24;
    const size_t NRGB = (size_t)W * H * 3;
    const size_t NMASK = (size_t)W * H;
    std::vector<float> src(NRGB), dst(NRGB), gray(NRGB), mask(NMASK, 1.0f);
    for (size_t i = 0; i < NRGB; ++i) src[i] = (float)((i * 37u) % 251) / 250.0f;

    float *d_src, *d_dst, *d_gray, *d_mask;
    die_on_cuda(cudaMalloc((void**)&d_src, NRGB * sizeof(float)), "malloc src");
    die_on_cuda(cudaMalloc((void**)&d_dst, NRGB * sizeof(float)), "malloc dst");
    die_on_cuda(cudaMalloc((void**)&d_gray, NRGB * sizeof(float)), "malloc gray");
    die_on_cuda(cudaMalloc((void**)&d_mask, NMASK * sizeof(float)), "malloc mask");
    upload(d_src, src);
    upload(d_mask, mask);

    // --- NULL guards -> -1 ---
    CHECK(fdit_vision3_grain_rgb_f32(nullptr, d_dst, nullptr, nullptr, W, H, &def, nullptr) == -1, "null src");
    CHECK(fdit_vision3_grain_rgb_f32(d_src, nullptr, nullptr, nullptr, W, H, &def, nullptr) == -1, "null dst");
    CHECK(fdit_vision3_grain_rgb_f32(d_src, d_dst, nullptr, nullptr, W, H, nullptr, nullptr) == -1, "null cfg");

    // --- Range guards -> -2 ---
    {
        FditVision3GrainConfig bad = def; bad.size_px = 9.0f;
        CHECK(fdit_vision3_grain_rgb_f32(d_src, d_dst, nullptr, nullptr, W, H, &bad, nullptr) == -2, "size_px range");
        bad = def; bad.opacity = 101.0f;
        CHECK(fdit_vision3_grain_rgb_f32(d_src, d_dst, nullptr, nullptr, W, H, &bad, nullptr) == -2, "opacity range");
        bad = def; bad.monochrome = 7;
        CHECK(fdit_vision3_grain_rgb_f32(d_src, d_dst, nullptr, nullptr, W, H, &bad, nullptr) == -2, "monochrome enum");
        bad = def; bad.tile_y0 = -1;
        CHECK(fdit_vision3_grain_rgb_f32(d_src, d_dst, nullptr, nullptr, W, H, &bad, nullptr) == -2, "tile_y0 neg");
        bad = def; bad.full_h = 10; // tile_y0 + height > full_h
        CHECK(fdit_vision3_grain_rgb_f32(d_src, d_dst, nullptr, nullptr, W, H, &bad, nullptr) == -2, "full_h bound");
        bad = def; bad.amount = std::numeric_limits<float>::quiet_NaN();
        CHECK(fdit_vision3_grain_rgb_f32(d_src, d_dst, nullptr, nullptr, W, H, &bad, nullptr) == -2, "nan cfg");
        CHECK(fdit_vision3_grain_rgb_f32(d_src, d_dst, nullptr, nullptr, 0, H, &def, nullptr) == -2, "width<=0");
    }

    // --- Misalignment -> -2 ---
    {
        float* mis = reinterpret_cast<float*>(reinterpret_cast<char*>(d_src) + 1);
        CHECK(fdit_vision3_grain_rgb_f32(mis, d_dst, nullptr, nullptr, W - 16, H - 8, &def, nullptr) == -2,
              "misaligned src ptr");
    }

    // --- Overlap guards -> -2 / exact alias allowed ---
    {
        float* big;
        die_on_cuda(cudaMalloc((void**)&big, NRGB * sizeof(float)), "malloc big");
        // Partial src/dst overlap -> -2 (offsets stay inside the allocation)
        CHECK(fdit_vision3_grain_rgb_f32(big, big + 8, nullptr, nullptr, W - 16, H - 8, &def, nullptr) == -2,
              "partial src/dst overlap");
        // Exact alias dst==src allowed -> 0
        CHECK(fdit_vision3_grain_rgb_f32(big, big, nullptr, nullptr, W, H, &def, nullptr) == 0, "exact alias ok");
        // gray50 overlapping dst -> -2 (src parked far away so gray-vs-dst is the trigger)
        CHECK(fdit_vision3_grain_rgb_f32(big + NRGB / 2, big, big + 4, nullptr, W - 16, H - 8, &def, nullptr) == -2,
              "gray50 overlap");
        // mask overlapping src -> -2
        CHECK(fdit_vision3_grain_rgb_f32(big, big + NRGB / 2, nullptr, big + 4, W - 16, H - 8, &def, nullptr) == -2,
              "mask overlap");
        // gray50 overlapping mask -> -2 (src/dst separate; layout: src [0,3072B), dst [3072,6144B),
        // gray [6144,9216B), mask [8192,9216B) with dims W-16 x H-8 -> rgb_bytes=3072B, mask_bytes=1024B)
        CHECK(fdit_vision3_grain_rgb_f32(big /*src*/, big + 768 /*dst*/, big + 1536 /*gray*/, big + 2048 /*mask*/,
                                         W - 16, H - 8, &def, nullptr) == -2,
              "gray50/mask overlap");
        die_on_cuda(cudaFree(big), "free big");
    }

    // --- Identity fast-path: amount=0/strength=0 -> bitwise copy + exact 0.5f gray50 ---
    {
        FditVision3GrainConfig id = def; id.amount = 0.0f; id.strength = 0.0f;
        std::vector<float> got_dst(NRGB), got_gray(NRGB);
        poison(d_dst, NRGB); poison(d_gray, NRGB);
        CHECK(fdit_vision3_grain_rgb_f32(d_src, d_dst, d_gray, nullptr, W, H, &id, nullptr) == 0, "identity rc");
        die_on_cuda(cudaDeviceSynchronize(), "identity sync");
        download_into(got_dst, d_dst, NRGB);
        download_into(got_gray, d_gray, NRGB);
        CHECK(bitwise_eq(got_dst, src), "identity bitwise dst");
        bool all_half = true;
        for (size_t i = 0; i < NRGB; ++i) if (fbits(got_gray[i]) != fbits(0.5f)) { all_half = false; break; }
        CHECK(all_half, "identity gray50 exact 0.5f");
        // In-place identity (dst==src)
        CHECK(fdit_vision3_grain_rgb_f32(d_src, d_src, d_gray, nullptr, W, H, &id, nullptr) == 0, "identity in-place rc");
        die_on_cuda(cudaDeviceSynchronize(), "identity inplace sync");
        download_into(got_dst, d_src, NRGB);
        CHECK(bitwise_eq(got_dst, src), "identity in-place bitwise");
    }

    // --- Zero-endpoint H&D: pure black & white -> env exactly 0 (2x1 image = 6 floats) ---
    {
        const size_t CNT = (size_t)2 * 3; // 2x1 image: only 6 floats are touched by the kernel
        std::vector<float> bw(CNT);
        bw[0] = bw[1] = bw[2] = 0.0f;          // pixel (0,0): pure black
        bw[3] = bw[4] = bw[5] = 1.0f;          // pixel (1,0): pure white
        std::vector<float> pois(CNT, 0.25f);   // distinct dst poison content (bw stays intact)
        float *d_bw_src, *d_bw_dst, *d_bw_gray;
        die_on_cuda(cudaMalloc((void**)&d_bw_src, CNT * sizeof(float)), "malloc bw src");
        die_on_cuda(cudaMalloc((void**)&d_bw_dst, CNT * sizeof(float)), "malloc bw dst");
        die_on_cuda(cudaMalloc((void**)&d_bw_gray, CNT * sizeof(float)), "malloc bw gray");
        upload(d_bw_src, bw);
        upload(d_bw_dst, pois); // poison-ish distinct content to prove dst untouched
        CHECK(fdit_vision3_grain_rgb_f32(d_bw_src, d_bw_dst, d_bw_gray, nullptr, 2, 1, &def, nullptr) == 0, "bw rc");
        die_on_cuda(cudaDeviceSynchronize(), "bw sync");
        std::vector<float> g_dst(CNT), g_gray(CNT);
        download_into(g_dst, d_bw_dst, CNT);
        download_into(g_gray, d_bw_gray, CNT);
        bool gray_half = true;
        for (size_t i = 0; i < CNT; ++i) if (fbits(g_gray[i]) != fbits(0.5f)) gray_half = false;
        CHECK(gray_half, "zero-endpoint gray50 exact 0.5f");
        bool dst_same = true;
        for (size_t i = 0; i < CNT; ++i) if (fbits(g_dst[i]) != fbits(bw[i])) dst_same = false;
        CHECK(dst_same, "zero-endpoint dst unchanged bitwise");
        die_on_cuda(cudaFree(d_bw_src), "free bw src");
        die_on_cuda(cudaFree(d_bw_dst), "free bw dst");
        die_on_cuda(cudaFree(d_bw_gray), "free bw gray");
    }

    // --- Full FP64 CPU reference parity (color / monochrome / linear / masked / opacity=50) ---
    {
        struct Variant { const char* name; FditVision3GrainConfig cfg; bool use_mask; };
        std::vector<Variant> variants;
        {
            Variant v{"color", def, false}; variants.push_back(v);
            v = Variant{"monochrome", def, false}; v.cfg.monochrome = 1; variants.push_back(v);
            v = Variant{"linear", def, false}; v.cfg.input_is_linear = 1; variants.push_back(v);
            v = Variant{"masked", def, true}; variants.push_back(v);
            v = Variant{"opacity50", def, false}; v.cfg.opacity = 50.0f; variants.push_back(v);
            v = Variant{"chroma_zero", def, false}; v.cfg.chroma_ratio = 0.0f; variants.push_back(v);
            v = Variant{"chroma_full", def, false}; v.cfg.chroma_ratio = 1.0f; variants.push_back(v);
        }
        std::vector<float> mrand(NMASK);
        for (size_t i = 0; i < NMASK; ++i) mrand[i] = (float)((i * 53u) % 101) / 100.0f;
        mrand[7] = 0.0f;
        mrand[9] = std::numeric_limits<float>::quiet_NaN(); // sanitize path

        for (size_t vi = 0; vi < variants.size(); ++vi) {
            const Variant& var = variants[vi];
            upload(d_mask, var.use_mask ? mrand : mask);
            std::vector<float> ref_dst, ref_gray;
            cpu_reference(src, ref_dst, &ref_gray, var.use_mask ? &mrand : nullptr, W, H, var.cfg);
            CHECK(fdit_vision3_grain_rgb_f32(d_src, d_dst, d_gray, var.use_mask ? d_mask : nullptr,
                                             W, H, &var.cfg, nullptr) == 0, var.name);
            die_on_cuda(cudaDeviceSynchronize(), var.name);
            std::vector<float> got_dst(NRGB), got_gray(NRGB);
            download_into(got_dst, d_dst, NRGB);
            download_into(got_gray, d_gray, NRGB);
            double err_d = max_abs_err(got_dst, ref_dst);
            double err_g = max_abs_err(got_gray, ref_gray);
            CHECK(err_d < 1e-4 && err_g < 1e-4, var.name);
            if (!(err_d < 1e-4 && err_g < 1e-4))
                std::printf("  [%s] err_dst=%.3e err_gray=%.3e\n", var.name, err_d, err_g);
            bool finite_ok = true;
            for (size_t i = 0; i < NRGB && finite_ok; ++i)
                if (!std::isfinite(got_dst[i]) || bits_look_like_nan(got_dst[i])) finite_ok = false;
            CHECK(finite_ok, var.name);
        }
    }

    // --- chroma_ratio wiring sanity: cr=0 (pure luma mix) vs cr=1 (pure chroma mix) differ ---
    {
        FditVision3GrainConfig c0 = def; c0.chroma_ratio = 0.0f;
        FditVision3GrainConfig c1 = def; c1.chroma_ratio = 1.0f;
        std::vector<float> g0(NRGB), g1(NRGB);
        CHECK(fdit_vision3_grain_rgb_f32(d_src, d_dst, d_gray, nullptr, W, H, &c0, nullptr) == 0, "cr0 rc");
        die_on_cuda(cudaDeviceSynchronize(), "cr0 sync");
        download_into(g0, d_gray, NRGB);
        CHECK(fdit_vision3_grain_rgb_f32(d_src, d_dst, d_gray, nullptr, W, H, &c1, nullptr) == 0, "cr1 rc");
        die_on_cuda(cudaDeviceSynchronize(), "cr1 sync");
        download_into(g1, d_gray, NRGB);
        bool differs = false;
        for (size_t i = 0; i < NRGB; ++i) if (fbits(g0[i]) != fbits(g1[i])) { differs = true; break; }
        CHECK(differs, "chroma_ratio changes gray50 (a_y/a_c wired)");
    }

    // --- 2x2 tile invariance: four 64x48 tiles vs single 128x96 run (< 1e-5) ---
    {
        const int TW = 64, TH = 48, FW = 128, FH = 96;
        const size_t FULL_N = (size_t)FW * FH * 3;
        std::vector<float> fsrc(FULL_N), fdst_full(FULL_N), fgray_full(FULL_N);
        for (size_t i = 0; i < FULL_N; ++i) fsrc[i] = (float)((i * 29u) % 251) / 250.0f;
        float *d_fsrc, *d_fdst, *d_fgray;
        die_on_cuda(cudaMalloc((void**)&d_fsrc, FULL_N * sizeof(float)), "malloc fsrc");
        die_on_cuda(cudaMalloc((void**)&d_fdst, FULL_N * sizeof(float)), "malloc fdst");
        die_on_cuda(cudaMalloc((void**)&d_fgray, FULL_N * sizeof(float)), "malloc fgray");
        upload(d_fsrc, fsrc);
        FditVision3GrainConfig tcfg = def; tcfg.full_w = FW; tcfg.full_h = FH;
        CHECK(fdit_vision3_grain_rgb_f32(d_fsrc, d_fdst, d_fgray, nullptr, FW, FH, &tcfg, nullptr) == 0, "full run rc");
        die_on_cuda(cudaDeviceSynchronize(), "full run sync");
        download_into(fdst_full, d_fdst, FULL_N);

        float *d_tsrc, *d_tdst;
        const size_t TILE_N = (size_t)TW * TH * 3;
        die_on_cuda(cudaMalloc((void**)&d_tsrc, TILE_N * sizeof(float)), "malloc tsrc");
        die_on_cuda(cudaMalloc((void**)&d_tdst, TILE_N * sizeof(float)), "malloc tdst");
        for (int oy = 0; oy < 2; ++oy) {
            for (int ox = 0; ox < 2; ++ox) {
                std::vector<float> tsrc(TILE_N);
                for (int y = 0; y < TH; ++y)
                    for (int x = 0; x < TW; ++x)
                        for (int ch = 0; ch < 3; ++ch)
                            tsrc[((size_t)y * TW + x) * 3 + ch] = fsrc[((size_t)(oy * TH + y) * FW + ox * TW + x) * 3 + ch];
                upload(d_tsrc, tsrc);
                FditVision3GrainConfig ccfg = tcfg;
                ccfg.tile_x0 = ox * TW; ccfg.tile_y0 = oy * TH;
                CHECK(fdit_vision3_grain_rgb_f32(d_tsrc, d_tdst, nullptr, nullptr, TW, TH, &ccfg, nullptr) == 0,
                      "tile rc");
                die_on_cuda(cudaDeviceSynchronize(), "tile sync");
                std::vector<float> tdst(TILE_N);
                download_into(tdst, d_tdst, TILE_N);
                double err = 0;
                for (int y = 0; y < TH; ++y)
                    for (int x = 0; x < TW; ++x)
                        for (int ch = 0; ch < 3; ++ch) {
                            double a = tdst[((size_t)y * TW + x) * 3 + ch];
                            double b = fdst_full[((size_t)(oy * TH + y) * FW + ox * TW + x) * 3 + ch];
                            double d = std::fabs(a - b); if (d > err) err = d;
                        }
                CHECK(err < 1e-5, "tile invariance");
                if (!(err < 1e-5)) std::printf("  [tile %d,%d] err=%.3e\n", ox, oy, err);
            }
        }
        die_on_cuda(cudaFree(d_fsrc), "free fsrc");
        die_on_cuda(cudaFree(d_fdst), "free fdst");
        die_on_cuda(cudaFree(d_fgray), "free fgray");
        die_on_cuda(cudaFree(d_tsrc), "free tsrc");
        die_on_cuda(cudaFree(d_tdst), "free tdst");
    }

    // --- CUDA-Graph capture & replay: bit-exact vs direct run ---
    {
        std::vector<float> ref_dst(NRGB), ref_gray(NRGB);
        CHECK(fdit_vision3_grain_rgb_f32(d_src, d_dst, d_gray, nullptr, W, H, &def, nullptr) == 0, "graph direct rc");
        die_on_cuda(cudaDeviceSynchronize(), "graph direct sync");
        download_into(ref_dst, d_dst, NRGB);
        download_into(ref_gray, d_gray, NRGB);

        poison(d_dst, NRGB); // poison outputs before capture
        poison(d_gray, NRGB);

        cudaStream_t cap_stream;
        die_on_cuda(cudaStreamCreate(&cap_stream), "stream create");
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        die_on_cuda(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeGlobal), "begin capture");
        int32_t rc = fdit_vision3_grain_rgb_f32(d_src, d_dst, d_gray, nullptr, W, H, &def, cap_stream);
        CHECK(rc == 0, "capture call rc");
        die_on_cuda(cudaStreamEndCapture(cap_stream, &graph), "end capture");
        die_on_cuda(cudaGraphInstantiate(&exec, graph, 0ULL), "instantiate");

        poison(d_dst, NRGB); // poison again before replay
        poison(d_gray, NRGB);
        die_on_cuda(cudaGraphLaunch(exec, cap_stream), "graph launch");
        die_on_cuda(cudaStreamSynchronize(cap_stream), "graph sync");

        std::vector<float> got_dst(NRGB), got_gray(NRGB);
        download_into(got_dst, d_dst, NRGB);
        download_into(got_gray, d_gray, NRGB);
        CHECK(bitwise_eq(got_dst, ref_dst), "graph replay dst bit-exact");
        CHECK(bitwise_eq(got_gray, ref_gray), "graph replay gray50 bit-exact");

        die_on_cuda(cudaGraphExecDestroy(exec), "exec destroy");
        die_on_cuda(cudaGraphDestroy(graph), "graph destroy");
        die_on_cuda(cudaStreamDestroy(cap_stream), "stream destroy");
    }

    // --- 26 MP latency benchmark + 3-cycle zero-VRAM-leak check (warm up first) ---
    {
        const int BW = 6240, BH = 4160;
        const size_t BIG_N = (size_t)BW * BH * 3;
        float *d_bsrc, *d_bdst;
        die_on_cuda(cudaMalloc((void**)&d_bsrc, BIG_N * sizeof(float)), "malloc bsrc");
        die_on_cuda(cudaMalloc((void**)&d_bdst, BIG_N * sizeof(float)), "malloc bdst");
        std::vector<float> bsrc(BIG_N);
        for (size_t i = 0; i < BIG_N; ++i) bsrc[i] = (float)((i * 13u) % 251) / 250.0f;
        upload(d_bsrc, bsrc);

        // Warm up once before any memGetInfo delta assertion.
        CHECK(fdit_vision3_grain_rgb_f32(d_bsrc, d_bdst, nullptr, nullptr, BW, BH, &def, nullptr) == 0,
              "26MP warmup rc");
        die_on_cuda(cudaDeviceSynchronize(), "26MP warmup sync");

        size_t free_a = 0, total_a = 0;
        die_on_cuda(cudaMemGetInfo(&free_a, &total_a), "memgetinfo a");
        for (int cycle = 0; cycle < 3; ++cycle) {
            cudaEvent_t t0, t1;
            die_on_cuda(cudaEventCreate(&t0), "event0");
            die_on_cuda(cudaEventCreate(&t1), "event1");
            die_on_cuda(cudaEventRecord(t0), "record t0");
            CHECK(fdit_vision3_grain_rgb_f32(d_bsrc, d_bdst, nullptr, nullptr, BW, BH, &def, nullptr) == 0,
                  "26MP cycle rc");
            die_on_cuda(cudaEventRecord(t1), "record t1");
            die_on_cuda(cudaEventSynchronize(t1), "event sync");
            float ms = 0.f;
            die_on_cuda(cudaEventElapsedTime(&ms, t0, t1), "elapsed time");
            std::printf("  [26MP cycle %d] %.2f ms\n", cycle, ms);
            die_on_cuda(cudaEventDestroy(t0), "destroy t0");
            die_on_cuda(cudaEventDestroy(t1), "destroy t1");
        }
        size_t free_b = 0, total_b = 0;
        die_on_cuda(cudaMemGetInfo(&free_b, &total_b), "memgetinfo b");
        long long delta = (long long)free_b - (long long)free_a;
        CHECK(delta == 0, "zero VRAM leak across 3 cycles");
        if (delta != 0) std::printf("  [vram] delta=%lld bytes\n", delta);

        die_on_cuda(cudaFree(d_bsrc), "free bsrc");
        die_on_cuda(cudaFree(d_bdst), "free bdst");
    }

    die_on_cuda(cudaFree(d_src), "free src");
    die_on_cuda(cudaFree(d_dst), "free dst");
    die_on_cuda(cudaFree(d_gray), "free gray");
    die_on_cuda(cudaFree(d_mask), "free mask");

    if (g_failures == 0) std::printf("test_vision3_grain: ALL PASS\n");
    else std::printf("test_vision3_grain: %d FAILURES\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}
