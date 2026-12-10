/* FD-W31e standalone test: fdit_spatial_lut Speed-of-Light path.
 * [0] Layout pins (sizeof==40, alignof==4), defaults, NULL/shape/range/alignment/
 *     overlap error codes, host zero-effect D2D fast path bit-exactness
 *     (opacity==0 and all-strengths-zero; out-of-place D2D copy + in-place no-op).
 * [1] Exhaustive parity matrix vs FDIT_SPATIAL_LUT_LEGACY=1 AND vs the FP64 double
 *     reference: sizes {1x1, 7x5, 17x31, 64x64, 127x93, 257x193} x K in {1..4} x
 *     is_linear in {0,1} x masks {none, dev_mask+dev_protect, dev_mask_only} x
 *     {out-of-place, in-place} x {smooth, hostile/NaN/Inf/3e38f}; device dst is
 *     poisoned with a real qNaN pattern before EVERY call; max_abs <= 1e-5 and
 *     all finite (std::isnan only); copy-path pixels compared bitwise via uint32.
 * [2] CUDA Graph capture & replay bit-exact parity (poison before each replay,
 *     poison must be fully overwritten) + warm-up then cudaMemGetInfo delta == 0
 *     across 3 repeated cycles (zero-workspace proof).
 * [3] Interleaved ABBA benchmark at 26MP (4160x6240), N=33, linear domain, all
 *     mask bands active: LEGACY->SoL->SoL->LEGACY, 2 warmup + 6 timed rounds ->
 *     12 samples/side (sum divided by 12.0); assert SoL faster at K=4 and K=1.
 * Pure host C++ — no __global__, no <<<>>> launches anywhere in this file. */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>

#include "fdit_spatial_lut.h"

static int g_fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::printf("FAIL %s @%d\n", msg, __LINE__); ++g_fail; } } while (0)
#define CU(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::printf("CUDA %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); ++g_fail; } } while (0)

static uint32_t fbits(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }
static float frombits(uint32_t b) { float f; std::memcpy(&f, &b, 4); return f; }

/* Env toggle helpers: the implementation getenv()s FDIT_SPATIAL_LUT_LEGACY on EVERY call. */
static void set_legacy(int on) {
    if (on) setenv("FDIT_SPATIAL_LUT_LEGACY", "1", 1);
    else    unsetenv("FDIT_SPATIAL_LUT_LEGACY");
}

/* ------------------------------------------------------------------ */
/* FP64 double reference (mirrors the documented semantics exactly)    */
/* ------------------------------------------------------------------ */

static double clamp01d(double v) {
    if (!std::isfinite(v)) return 0.0;
    return v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v);
}
static double lin_to_srgb_d(double c) {
    c = clamp01d(c);
    if (c <= 0.0031308) return 12.92 * c;
    return 1.055 * std::pow(c, 1.0 / 2.4) - 0.055;
}
static double srgb_to_linear_d(double c) {
    c = clamp01d(c);
    if (c <= 0.04045) return c / 12.92;
    return std::pow((c + 0.055) / 1.055, 2.4);
}

static void tetra_ref(const float* lut, int N, double r, double g, double b,
                      double& out_r, double& out_g, double& out_b) {
    const double s = (double)(N - 1);
    const double x = r * s, y = g * s, z = b * s;
    int ri = (int)x; if (ri > N - 2) ri = N - 2; if (ri < 0) ri = 0;
    int gi = (int)y; if (gi > N - 2) gi = N - 2; if (gi < 0) gi = 0;
    int bi = (int)z; if (bi > N - 2) bi = N - 2; if (bi < 0) bi = 0;
    double fr[3] = { x - ri, y - gi, z - bi };
    int ax[3] = { 0, 1, 2 };
#define SW(a_, b_) do { double tf_ = fr[a_]; fr[a_] = fr[b_]; fr[b_] = tf_; \
                        int ti_ = ax[a_]; ax[a_] = ax[b_]; ax[b_] = ti_; } while (0)
    if (fr[0] < fr[1]) SW(0, 1);
    if (fr[1] < fr[2]) SW(1, 2);
    if (fr[0] < fr[1]) SW(0, 1);
#undef SW
    const double w[4] = { 1.0 - fr[0], fr[0] - fr[1], fr[1] - fr[2], fr[2] };
    int off[3] = { ri, gi, bi };
    out_r = out_g = out_b = 0.0;
    for (int v = 0; v < 4; ++v) {
        if (v > 0) off[ax[v - 1]] += 1; /* chain: base, +e_a, +e_a+e_b, +(1,1,1) */
        const size_t base = ((size_t)off[2] * (size_t)N + (size_t)off[1]) * (size_t)N + (size_t)off[0];
        const float* p = lut + base * 3u;
        out_r += w[v] * p[0]; out_g += w[v] * p[1]; out_b += w[v] * p[2];
    }
}

struct RefOut { bool copied; float rgb[3]; };

static RefOut pixel_ref(const float* luts, const float* masks /*nullable*/, const float* protect /*nullable*/,
                        size_t pixels, size_t pix_idx, const float src[3], const FditSpatialLutConfig& cfg) {
    RefOut o{}; o.copied = false;
    const int N = cfg.lut_size, K = cfg.num_luts;

    double pw = 0.0;
    if (protect) pw = clamp01d((double)protect[pix_idx]);

    double w[4] = { 0, 0, 0, 0 };
    for (int k = 0; k < K; ++k) {
        double m = masks ? clamp01d((double)masks[(size_t)k * pixels + pix_idx]) : (k == 0 ? 1.0 : 0.0);
        w[k] = m * (double)cfg.lut_strength[k];
    }
    double sum_w = w[0] + w[1] + w[2] + w[3];
    if (cfg.normalize_weights && sum_w > 1.0) {
        double inv = 1.0 / sum_w;
        for (int k = 0; k < 4; ++k) w[k] *= inv;
        sum_w = 1.0;
    }

    const double alpha = (double)cfg.global_opacity * (1.0 - pw);
    const double eff = clamp01d(sum_w) * alpha;

    /* Strict 0-ULP path: caller compares bits when copied==true. */
    if (pw >= (double)cfg.protect_thresh || eff <= 1e-7) { o.copied = true; return o; }

    double sr = src[0], sg = src[1], sb = src[2];
    if (cfg.input_is_linear) { sr = lin_to_srgb_d(sr); sg = lin_to_srgb_d(sg); sb = lin_to_srgb_d(sb); }
    else { sr = clamp01d(sr); sg = clamp01d(sg); sb = clamp01d(sb); }

    const double resid = 1.0 - clamp01d(sum_w);
    double ar = resid * sr, ag = resid * sg, ab = resid * sb;
    for (int k = 0; k < K; ++k) {
        if (w[k] > 1e-7) {
            const float* lut = luts + (size_t)k * (size_t)N * N * N * 3u;
            double lr, lg, lb;
            tetra_ref(lut, N, sr, sg, sb, lr, lg, lb);
            ar += w[k] * lr; ag += w[k] * lg; ab += w[k] * lb;
        }
    }
    double orr = alpha * ar + (1.0 - alpha) * sr;
    double ogg = alpha * ag + (1.0 - alpha) * sg;
    double obb = alpha * ab + (1.0 - alpha) * sb;
    if (cfg.input_is_linear) { orr = srgb_to_linear_d(orr); ogg = srgb_to_linear_d(ogg); obb = srgb_to_linear_d(obb); }
    o.rgb[0] = (float)orr; o.rgb[1] = (float)ogg; o.rgb[2] = (float)obb;
    return o;
}

/* ------------------------------------------------------------------ */
/* Scene / LUT builders                                                */
/* ------------------------------------------------------------------ */

static void make_identity_lut(int N, std::vector<float>& out) {
    out.assign((size_t)N * N * N * 3u, 0.0f);
    for (int b = 0; b < N; ++b)
        for (int g = 0; g < N; ++g)
            for (int r = 0; r < N; ++r) {
                float* p = &out[((size_t)b * N + g) * (size_t)N * 3u + (size_t)r * 3u];
                p[0] = (float)r / (float)(N - 1);
                p[1] = (float)g / (float)(N - 1);
                p[2] = (float)b / (float)(N - 1);
            }
}

static void fill_nonlinear_lut(int N, int seed, std::vector<float>& out) {
    out.assign((size_t)N * N * N * 3u, 0.0f);
    unsigned st = (unsigned)(seed * 2654435761u + 12345u);
    for (size_t i = 0; i < out.size(); i += 3) {
        st = st * 1664525u + 1013904223u; float a = (float)((st >> 8) & 0xFFFFu) / 65535.0f;
        st = st * 1664525u + 1013904223u; float b = (float)((st >> 8) & 0xFFFFu) / 65535.0f;
        st = st * 1664525u + 1013904223u; float c = (float)((st >> 8) & 0xFFFFu) / 65535.0f;
        out[i + 0] = a * a;
        out[i + 1] = sqrtf(b) * 0.9f + 0.05f;
        out[i + 2] = c * (0.6f + 0.4f * ((seed & 1) ? a : b));
    }
}

static void fill_src(size_t n_floats, std::vector<float>& out, unsigned seed = 777u) {
    out.assign(n_floats, 0.0f);
    unsigned st = seed;
    for (size_t i = 0; i < n_floats; ++i) {
        st = st * 1664525u + 1013904223u;
        out[i] = (float)((st >> 8) & 0xFFFFFFu) / 16777215.0f;
    }
}

static void smooth_scene(int W, int H, bool linear_domain, std::vector<float>& out) {
    out.resize((size_t)W * H * 3);
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
        const size_t i = (size_t)y * W + x;
        const double u = W > 1 ? x / (double)(W - 1) : 0.0;
        const double v = H > 1 ? y / (double)(H - 1) : 0.0;
        double T = 0.22 + 0.30 * u * (1.0 - v) + 0.04 * std::sin(9.0 * u) * std::sin(7.0 * v);
        const double f[3] = { 1.0, 0.92 + 0.06 * u, 1.08 - 0.06 * v };
        for (int ch = 0; ch < 3; ++ch) {
            double cval = T * f[ch];
            cval = cval < 0.0 ? 0.0 : (cval > 1.0 ? 1.0 : cval);
            if (!linear_domain) cval = cval <= 0.0031308 ? 12.92 * cval : 1.055 * std::pow(cval, 1.0 / 2.4) - 0.055;
            out[3 * i + ch] = (float)cval;
        }
    }
}

static void hostile_scene(int W, int H, std::vector<float>& out) {
    out.resize((size_t)W * H * 3);
    static const uint32_t seeds[] = { 0x7FC0DEADu,   /* qNaN payload          */
                                      0x7F800000u,   /* +Inf                  */
                                      0xFF800000u,   /* -Inf                  */
                                      0x7F7FFFFFu,   /* ~3e38f max finite     */
                                      0xBF800000u,   /* -1.0                  */
                                      0x3F800000u,   /* +1.0                  */
                                      0x49742400u,   /* ~1e6 finite           */
                                      0x3E4CCCCDu }; /* ~0.2 smooth-ish       */
    for (size_t i = 0; i < out.size(); ++i) {
        const uint32_t s = seeds[(i * 7u + (i >> 5)) % 8u];
        out[i] = frombits(s);
        if ((i % 13u) == 5u) out[i] *= 0.5f;         /* keep some finite variety */
    }
}

/* Mask bands: disjoint vertical strips + an overlapping strip (sum_w > 1 there)
 * + a dead corner where every plane is zero (eff <= 1e-7 copy path). */
static void build_masks(int W, int H, int K, std::vector<float>& out) {
    const size_t pixels = (size_t)W * H;
    out.assign(pixels * (size_t)K, 0.0f);
    for (size_t y = 0; y < (size_t)H; ++y)
        for (size_t x = 0; x < (size_t)W; ++x) {
            const size_t p = y * (size_t)W + x;
            float band[4] = { 0.f, 0.f, 0.f, 0.f };
            if (x < (size_t)(W / 4)) band[0] = 1.0f;
            else if (x < (size_t)(W / 2)) band[1 % K] = band[1 % K] == 0.f && K > 1 ? 1.0f : band[1 % K];
            if (K >= 2 && x >= (size_t)(W / 4) && x < (size_t)(W / 2)) band[1] = 1.0f;
            if (K >= 3 && x >= (size_t)(W / 2) && x < (size_t)(3 * W / 4)) band[2] = 1.0f;
            if (K >= 4 && x >= (size_t)(3 * W / 4)) band[3] = 1.0f;
            if (K >= 2 && x >= (size_t)(W / 4 - W / 8 > 0 ? W / 4 - W / 8 : 1) && x < (size_t)(W / 4)) { band[0] = 0.7f; band[1] = 0.8f; }
            if (x >= (size_t)(W - W / 4) && y < (size_t)(H / 8 + 1)) { for (int k = 0; k < K; ++k) band[k] = 0.0f; }
            for (int k = 0; k < K; ++k) out[(size_t)k * pixels + p] = band[k];
        }
}

static void build_protect(int W, int H, std::vector<float>& out) {
    const size_t pixels = (size_t)W * H;
    out.assign(pixels, 0.0f);
    if (pixels > 7) out[7] = 1.0f;
    if (pixels > 123) out[123] = 0.9995f;             /* >= default thresh 0.999 */
    if (pixels > 200) out[200] = frombits(0x7FC0DEADu); /* NaN protect -> clamp to 0 */
}

/* Poison a device dst buffer with a REAL qNaN pattern (byte-memset would yield
 * finite floats and make the poison check vacuous). Byte count always scaled by
 * sizeof(T). */
static void poison_dst(float* dst_d, size_t n_floats) {
    const uint32_t kQnanBits = 0x7FC00001u;
    std::vector<float> poison(n_floats);
    for (size_t i = 0; i < n_floats; ++i) std::memcpy(&poison[i], &kQnanBits, sizeof(uint32_t));
    CU(cudaMemcpy(dst_d, poison.data(), n_floats * sizeof(float), cudaMemcpyHostToDevice));
}

/* ------------------------------------------------------------------ */

int main() {
    /* ---- [0] layout pins + defaults ---- */
    static_assert(sizeof(FditSpatialLutConfig) == 40, "sz");
    static_assert(alignof(FditSpatialLutConfig) == 4, "al");
    CHECK(sizeof(FditSpatialLutConfig) == 40 && alignof(FditSpatialLutConfig) == 4, "layout pins");

    FditSpatialLutConfig dflt;
    std::memset(&dflt, 0xAB, sizeof(dflt));
    fdit_spatial_lut_default_config(&dflt);
    CHECK(dflt.lut_size == 33 && dflt.num_luts == 1 &&
          dflt.lut_strength[0] == 1.0f && dflt.lut_strength[1] == 0.0f &&
          dflt.lut_strength[2] == 0.0f && dflt.lut_strength[3] == 0.0f &&
          dflt.global_opacity == 1.0f && dflt.protect_thresh == 0.999f &&
          dflt.normalize_weights == 0 && dflt.input_is_linear == 0, "defaults");
    fdit_spatial_lut_default_config(NULL);                        /* NULL-safe no-op */

    const int TW = 64, TH = 48; const size_t TN = (size_t)TW * TH; const size_t TN3 = TN * 3u;

    /* ---- [0] validation / overlap error codes ---- */
    {
        std::vector<float> lut_h; make_identity_lut(5, lut_h);
        float *src_d, *dst_d, *lut_d;
        CU(cudaMalloc(&src_d, TN3 * sizeof(float)));
        CU(cudaMalloc(&dst_d, TN3 * sizeof(float)));
        CU(cudaMalloc(&lut_d, lut_h.size() * sizeof(float)));
        CU(cudaMemcpy(lut_d, lut_h.data(), lut_h.size() * sizeof(float), cudaMemcpyHostToDevice));

        CHECK(fdit_spatial_lut_apply_rgb_f32(NULL, dst_d, lut_d, NULL, NULL, TW, TH, &dflt, NULL) == -1, "-1 null src");
        CHECK(fdit_spatial_lut_apply_rgb_f32(src_d, NULL, lut_d, NULL, NULL, TW, TH, &dflt, NULL) == -1, "-1 null dst");
        CHECK(fdit_spatial_lut_apply_rgb_f32(src_d, dst_d, NULL, NULL, NULL, TW, TH, &dflt, NULL) == -1, "-1 null luts");
        CHECK(fdit_spatial_lut_apply_rgb_f32(src_d, dst_d, lut_d, NULL, NULL, TW, TH, NULL, NULL) == -1, "-1 null cfg");
        CHECK(fdit_spatial_lut_apply_rgb_f32(src_d, dst_d, lut_d, NULL, NULL, 0, TH, &dflt, NULL) == -2, "-2 zero width");
        CHECK(fdit_spatial_lut_apply_rgb_f32(src_d, dst_d, lut_d, NULL, NULL, TW, -7, &dflt, NULL) == -2, "-2 neg height");
        CHECK(fdit_spatial_lut_apply_rgb_f32(src_d, dst_d, lut_d, NULL, NULL, INT32_MAX, INT32_MAX, &dflt, NULL) == -2, "-2 overflow dims");
        FditSpatialLutConfig bad = dflt; bad.lut_size = 1;
        CHECK(fdit_spatial_lut_apply_rgb_f32(src_d, dst_d, lut_d, NULL, NULL, TW, TH, &bad, NULL) == -2, "-2 N low");
        bad = dflt; bad.lut_size = 66;
        CHECK(fdit_spatial_lut_apply_rgb_f32(src_d, dst_d, lut_d, NULL, NULL, TW, TH, &bad, NULL) == -2, "-2 N high");
        bad = dflt; bad.num_luts = 0;
        CHECK(fdit_spatial_lut_apply_rgb_f32(src_d, dst_d, lut_d, NULL, NULL, TW, TH, &bad, NULL) == -2, "-2 K low");
        bad = dflt; bad.num_luts = 5;
        CHECK(fdit_spatial_lut_apply_rgb_f32(src_d, dst_d, lut_d, NULL, NULL, TW, TH, &bad, NULL) == -2, "-2 K high");
        bad = dflt; bad.lut_strength[2] = NAN;
        CHECK(fdit_spatial_lut_apply_rgb_f32(src_d, dst_d, lut_d, NULL, NULL, TW, TH, &bad, NULL) == -2, "-2 strength NaN");
        bad = dflt; bad.global_opacity = INFINITY;
        CHECK(fdit_spatial_lut_apply_rgb_f32(src_d, dst_d, lut_d, NULL, NULL, TW, TH, &bad, NULL) == -2, "-2 opacity Inf");
        bad = dflt; bad.protect_thresh = 0.4f;
        CHECK(fdit_spatial_lut_apply_rgb_f32(src_d, dst_d, lut_d, NULL, NULL, TW, TH, &bad, NULL) == -2, "-2 thresh low");
        bad = dflt; bad.normalize_weights = 2;
        CHECK(fdit_spatial_lut_apply_rgb_f32(src_d, dst_d, lut_d, NULL, NULL, TW, TH, &bad, NULL) == -2, "-2 norm flag");
        bad = dflt; bad.input_is_linear = 7;
        CHECK(fdit_spatial_lut_apply_rgb_f32(src_d, dst_d, lut_d, NULL, NULL, TW, TH, &bad, NULL) == -2, "-2 linear flag");
        /* misalignment guards */
        CHECK(fdit_spatial_lut_apply_rgb_f32((const float*)((const char*)src_d + 2), dst_d, lut_d, NULL, NULL, (int)(TN3 - 2) / 3, TH, &dflt, NULL) == -2, "-2 misaligned src");
        CHECK(fdit_spatial_lut_apply_rgb_f32(src_d, (float*)((char*)dst_d + 2), lut_d, NULL, NULL, TW, TH, &dflt, NULL) == -2, "-2 misaligned dst");
        /* partial overlap rejection (wrap-safe), dst vs luts */
        CHECK(fdit_spatial_lut_apply_rgb_f32(src_d, src_d + 4, lut_d, NULL, NULL, TW, TH, &dflt, NULL) == -2, "-2 dst partial-overlaps src");
        CHECK(fdit_spatial_lut_apply_rgb_f32(src_d, dst_d, lut_d, NULL, NULL, TW, TH, &dflt, NULL) == 0, "baseline rc");
        CU(cudaDeviceSynchronize());

        CU(cudaFree(src_d)); CU(cudaFree(dst_d)); CU(cudaFree(lut_d));
    }

    /* ---- [0] host zero-effect D2D fast path: bit-exact passthrough ---- */
    for (int leg = 0; leg <= 1; ++leg) {
        set_legacy(leg);
        std::vector<float> lut_h; make_identity_lut(9, lut_h);
        std::vector<float> src_h; fill_src(TN3, src_h, 99u);
        /* sprinkle hostile bits so the bitwise compare covers NaN payloads */
        static const uint32_t seeds[] = { 0x7FC0DEADu, 0x7F800000u, 0xFF800000u, 0x7F7FFFFFu };
        for (size_t i = 0; i < TN3; i += 97u) src_h[i] = frombits(seeds[(i / 97u) % 4u]);

        float *src_d, *dst_d, *lut_d;
        CU(cudaMalloc(&src_d, TN3 * sizeof(float)));
        CU(cudaMalloc(&dst_d, TN3 * sizeof(float)));
        CU(cudaMalloc(&lut_d, lut_h.size() * sizeof(float)));
        CU(cudaMemcpy(src_d, src_h.data(), TN3 * sizeof(float), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(lut_d, lut_h.data(), lut_h.size() * sizeof(float), cudaMemcpyHostToDevice));

        for (int mode = 0; mode < 2; ++mode) {           /* 0: opacity=0, 1: all strengths 0 */
            FditSpatialLutConfig c = dflt;
            c.lut_size = 9; c.num_luts = 2;
            c.lut_strength[0] = 0.8f; c.lut_strength[1] = 0.6f;
            if (mode == 0) c.global_opacity = 0.0f;
            else { c.lut_strength[0] = 0.0f; c.lut_strength[1] = 0.0f; }

            poison_dst(dst_d, TN3);                       /* poison before EVERY call */
            CHECK(fdit_spatial_lut_apply_rgb_f32(src_d, dst_d, lut_d, NULL, NULL, TW, TH, &c, NULL) == 0, "zero-effect rc");
            CU(cudaDeviceSynchronize());
            std::vector<float> dst_h(TN3);
            CU(cudaMemcpy(dst_h.data(), dst_d, TN3 * sizeof(float), cudaMemcpyDeviceToHost));
            bool exact = true;
            for (size_t i = 0; i < TN3; ++i) if (fbits(dst_h[i]) != fbits(src_h[i])) { exact = false; break; } /* NaN bits via uint32 */
            char msg[96];
            std::snprintf(msg, sizeof(msg), "zero-effect mode=%d leg=%d bit-exact D2D copy", mode, leg);
            CHECK(exact, msg);

            /* in-place: dst==src must be a pure no-op (guarded copy skipped) */
            CU(cudaMemcpy(dst_d, src_h.data(), TN3 * sizeof(float), cudaMemcpyHostToDevice));
            CHECK(fdit_spatial_lut_apply_rgb_f32(src_d, src_d, lut_d, NULL, NULL, TW, TH, &c, NULL) == 0, "zero-effect inplace rc");
            CU(cudaDeviceSynchronize());
            CU(cudaMemcpy(dst_h.data(), src_d, TN3 * sizeof(float), cudaMemcpyDeviceToHost));
            exact = true;
            for (size_t i = 0; i < TN3; ++i) if (fbits(dst_h[i]) != fbits(src_h[i])) { exact = false; break; }
            std::snprintf(msg, sizeof(msg), "zero-effect mode=%d leg=%d inplace untouched", mode, leg);
            CHECK(exact, msg);
        }

        /* sanity: the fast path must NOT fire when a strength is nonzero */
        FditSpatialLutConfig c = dflt;
        c.lut_size = 9; c.lut_strength[0] = 1.0f;
        std::vector<float> nl_lut; fill_nonlinear_lut(9, 3, nl_lut);
        CU(cudaMemcpy(lut_d, nl_lut.data(), nl_lut.size() * sizeof(float), cudaMemcpyHostToDevice));
        poison_dst(dst_d, TN3);
        CHECK(fdit_spatial_lut_apply_rgb_f32(src_d, dst_d, lut_d, NULL, NULL, TW, TH, &c, NULL) == 0, "nonzero-strength rc");
        CU(cudaDeviceSynchronize());
        std::vector<float> dst_h(TN3);
        CU(cudaMemcpy(dst_h.data(), dst_d, TN3 * sizeof(float), cudaMemcpyDeviceToHost));
        bool any_diff = false;
        for (size_t i = 0; i < TN3 && !any_diff; ++i) if (fbits(dst_h[i]) != fbits(src_h[i])) any_diff = true;
        CHECK(any_diff, "nonzero strength actually blends (fast path not taken)");

        CU(cudaFree(src_d)); CU(cudaFree(dst_d)); CU(cudaFree(lut_d));
    }
    set_legacy(0);

    /* ================================================================== */
    /* [1] Exhaustive parity matrix vs FDIT_SPATIAL_LUT_LEGACY=1 + FP64 ref */
    /* ================================================================== */
    {
        static const int SIZES[][2] = { {1,1}, {7,5}, {17,31}, {64,64}, {127,93}, {257,193} };
        int combos = 0; double worst_leg = 0.0, worst_ref = 0.0;
        for (int si = 0; si < 6; ++si)
        for (int Kk = 1; Kk <= 4; ++Kk)
        for (int lin = 0; lin <= 1; ++lin)
        for (int mm = 0; mm < 3; ++mm)          /* mask mode: none / dev+protect / dev only */
        for (int ip = 0; ip <= 1; ++ip)         /* in-place dst==src */
        for (int ct = 0; ct <= 1; ++ct) {       /* smooth vs hostile content */
            const int W = SIZES[si][0], H = SIZES[si][1];
            const size_t pixels = (size_t)W * H, n3 = pixels * 3u;
            const int N = (si % 2 == 0) ? 5 : 9;

            std::vector<float> src;
            if (ct) hostile_scene(W, H, src); else smooth_scene(W, H, lin != 0, src);

            std::vector<float> luts; luts.reserve((size_t)Kk * N * N * N * 3u);
            for (int k = 0; k < Kk; ++k) {
                std::vector<float> one;
                fill_nonlinear_lut(N, k + 1 + si, one);
                luts.insert(luts.end(), one.begin(), one.end());
            }

            std::vector<float> masks, prot;
            if (mm >= 1) build_masks(W, H, Kk, masks);
            if (mm == 1) build_protect(W, H, prot);

            FditSpatialLutConfig cfg = dflt;
            cfg.lut_size = N; cfg.num_luts = Kk; cfg.input_is_linear = lin;
            cfg.normalize_weights = (mm == 2 && Kk >= 2) ? 1 : 0;   /* exercise normalization too */
            for (int k = 0; k < 4; ++k) cfg.lut_strength[k] = k < Kk ? (float)(0.55 + 0.15 * k) : 0.0f;

            float *src_d, *dst_d, *lut_d, *masks_d = NULL, *prot_d = NULL;
            CU(cudaMalloc(&src_d, n3 * sizeof(float)));
            CU(cudaMalloc(&dst_d, n3 * sizeof(float)));
            CU(cudaMalloc(&lut_d, luts.size() * sizeof(float)));
            if (!masks.empty()) CU(cudaMalloc(&masks_d, masks.size() * sizeof(float)));
            if (!prot.empty())  CU(cudaMalloc(&prot_d, prot.size() * sizeof(float)));
            CU(cudaMemcpy(src_d, src.data(), n3 * sizeof(float), cudaMemcpyHostToDevice));
            CU(cudaMemcpy(lut_d, luts.data(), luts.size() * sizeof(float), cudaMemcpyHostToDevice));
            if (!masks.empty()) CU(cudaMemcpy(masks_d, masks.data(), masks.size() * sizeof(float), cudaMemcpyHostToDevice));
            if (!prot.empty())  CU(cudaMemcpy(prot_d, prot.data(), prot.size() * sizeof(float), cudaMemcpyHostToDevice));

            std::vector<float> out_sol(n3), out_leg(n3);
            auto run_side = [&](int leg, std::vector<float>& out) -> bool {
                set_legacy(leg);
                /* Re-stage the pristine host source into src_d before EVERY side:
                 * an in-place run mutates src_d on device, so without this refresh
                 * the ip=1 second leg would run on already-blended data. */
                CU(cudaMemcpy(src_d, src.data(), n3 * sizeof(float), cudaMemcpyHostToDevice));
                const float* m_p = masks.empty() ? NULL : masks_d;
                const float* p_p = prot.empty() ? NULL : prot_d;
                poison_dst(dst_d, n3);                         /* poison before EVERY call */
                int rc = fdit_spatial_lut_apply_rgb_f32(src_d, ip ? src_d : dst_d, lut_d, m_p, p_p, W, H, &cfg, NULL);
                CU(cudaDeviceSynchronize());
                set_legacy(0);
                if (rc != 0) { std::printf("FAIL parity rc=%d leg=%d @%d\n", rc, leg, __LINE__); return false; }
                const size_t m = n3;
                CU(cudaMemcpy(out.data(), ip ? src_d : dst_d, m * sizeof(float), cudaMemcpyDeviceToHost));
                return true;
            };

            bool ok = run_side(0, out_sol) && run_side(1, out_leg);
            if (ok) {
                bool finite = true; double max_leg = 0.0, max_ref = 0.0; int bad_bits = 0;
                for (size_t pix = 0; pix < pixels && finite; ++pix) {
                    RefOut ref = pixel_ref(luts.data(), masks.empty() ? NULL : masks.data(),
                                           prot.empty() ? NULL : prot.data(), pixels, pix,
                                           &src[pix * 3u], cfg);
                    for (int ch = 0; ch < 3; ++ch) {
                        const size_t i = pix * 3u + ch;
                        if (ref.copied) {
                            /* copy path: both sides must be bitwise identical to source */
                            if (fbits(out_sol[i]) != fbits(src[i])) ++bad_bits;
                            if (fbits(out_leg[i]) != fbits(src[i])) ++bad_bits;
                        } else {
                            if (std::isnan(out_sol[i]) || std::isnan(out_leg[i])) { finite = false; break; } /* std::isnan only */
                            max_leg = std::max(max_leg, (double)std::fabs(out_sol[i] - out_leg[i]));
                            max_ref = std::max(max_ref, (double)std::fabs(out_sol[i] - ref.rgb[ch]));
                        }
                    }
                }
                if (!finite || bad_bits != 0 || !(max_leg <= 1e-5) || !(max_ref <= 1e-5)) {
                    std::printf("FAIL parity %dx%d K=%d lin=%d mm=%d ip=%d ct=%d leg=%.6g ref=%.6g bits=%d fin=%d @%d\n",
                                W, H, Kk, lin, mm, ip, ct, max_leg, max_ref, bad_bits, (int)finite, __LINE__);
                    ++g_fail;
                }
                worst_leg = std::max(worst_leg, max_leg); worst_ref = std::max(worst_ref, max_ref);
                ++combos;
            }

            CU(cudaFree(src_d)); CU(cudaFree(dst_d)); CU(cudaFree(lut_d));
            if (masks_d) CU(cudaFree(masks_d));
            if (prot_d)  CU(cudaFree(prot_d));
        }
        std::printf("parity combos=%d worst vs legacy=%.3g worst vs FP64 ref=%.3g\n", combos, worst_leg, worst_ref);
        CHECK(combos == 6 * 4 * 2 * 3 * 2 * 2, "parity combo count");
    }

    /* ================================================================== */
    /* [2] CUDA Graph capture & replay bit-exact + zero-VRAM-leak cycles   */
    /* ================================================================== */
    {
        const int W = 48, H = 36, N = 7, Kk = 3; const size_t pixels = (size_t)W * H, n3 = pixels * 3u;
        std::vector<float> src; smooth_scene(W, H, true, src);
        std::vector<float> luts; luts.reserve((size_t)Kk * N * N * N * 3u);
        for (int k = 0; k < Kk; ++k) { std::vector<float> one; fill_nonlinear_lut(N, k + 7, one); luts.insert(luts.end(), one.begin(), one.end()); }
        std::vector<float> masks, prot; build_masks(W, H, Kk, masks); build_protect(W, H, prot);

        FditSpatialLutConfig cfg = dflt;
        cfg.lut_size = N; cfg.num_luts = Kk; cfg.input_is_linear = 1; cfg.normalize_weights = 1;
        for (int k = 0; k < 4; ++k) cfg.lut_strength[k] = k < Kk ? 0.9f - 0.2f * k : 0.0f;

        float *src_d, *dstA_d, *dstB_d, *lut_d, *masks_d, *prot_d;
        CU(cudaMalloc(&src_d, n3 * sizeof(float)));
        CU(cudaMalloc(&dstA_d, n3 * sizeof(float)));
        CU(cudaMalloc(&dstB_d, n3 * sizeof(float)));
        CU(cudaMalloc(&lut_d, luts.size() * sizeof(float)));
        CU(cudaMalloc(&masks_d, masks.size() * sizeof(float)));
        CU(cudaMalloc(&prot_d, prot.size() * sizeof(float)));
        CU(cudaMemcpy(src_d, src.data(), n3 * sizeof(float), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(lut_d, luts.data(), luts.size() * sizeof(float), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(masks_d, masks.data(), masks.size() * sizeof(float), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(prot_d, prot.data(), prot.size() * sizeof(float), cudaMemcpyHostToDevice));

        /* Warm up once (module load etc.) before any timing/leak measurement. */
        CHECK(fdit_spatial_lut_apply_rgb_f32(src_d, dstA_d, lut_d, masks_d, prot_d, W, H, &cfg, NULL) == 0, "graph-test direct run");
        CU(cudaDeviceSynchronize());

        /* Capture the launch into a graph on a non-default stream. */
        cudaStream_t cap_stream; CU(cudaStreamCreate(&cap_stream));
        poison_dst(dstB_d, n3);                              /* poison before capture */
        cudaGraph_t graph;
        CU(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeGlobal));
        CHECK(fdit_spatial_lut_apply_rgb_f32(src_d, dstB_d, lut_d, masks_d, prot_d, W, H, &cfg, cap_stream) == 0, "capture-time apply");
        CU(cudaStreamEndCapture(cap_stream, &graph));
        cudaGraphExec_t exec; CU(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        std::vector<float> outA(n3), outB(n3);
        CU(cudaMemcpy(outA.data(), dstA_d, n3 * sizeof(float), cudaMemcpyDeviceToHost));
        cudaStream_t run_stream; CU(cudaStreamCreate(&run_stream));
        for (int rep = 0; rep < 2; ++rep) {
            poison_dst(dstB_d, n3);                          /* poison before each replay */
            CU(cudaGraphLaunch(exec, run_stream));
            CU(cudaStreamSynchronize(run_stream));
            CU(cudaMemcpy(outB.data(), dstB_d, n3 * sizeof(float), cudaMemcpyDeviceToHost));
            int bit_diff = 0;
            for (size_t i = 0; i < n3; ++i) if (fbits(outA[i]) != fbits(outB[i])) ++bit_diff;
            char msg[96]; std::snprintf(msg, sizeof(msg), "graph replay %d bit-exact vs direct run", rep);
            CHECK(bit_diff == 0, msg);
            bool poisoned_still = false;
            for (size_t i = 0; i < n3 && !poisoned_still; ++i)
                if (std::isnan(outB[i]) && fbits(outB[i]) == 0x7FC00001u) poisoned_still = true;
            CHECK(!poisoned_still, "replay fully overwrote poisoned buffer");
        }

        /* Also capture the zero-effect D2D fast path (memcpy node must be capturable). */
        FditSpatialLutConfig neu = cfg; neu.global_opacity = 0.0f;
        cudaGraph_t g2; cudaGraphExec_t e2;
        CU(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeGlobal));
        CHECK(fdit_spatial_lut_apply_rgb_f32(src_d, dstB_d, lut_d, masks_d, prot_d, W, H, &neu, cap_stream) == 0, "capture fast path");
        CU(cudaStreamEndCapture(cap_stream, &g2));
        CU(cudaGraphInstantiate(&e2, g2, nullptr, nullptr, 0));
        poison_dst(dstB_d, n3);
        CU(cudaGraphLaunch(e2, run_stream));
        CU(cudaStreamSynchronize(run_stream));
        CU(cudaMemcpy(outB.data(), dstB_d, n3 * sizeof(float), cudaMemcpyDeviceToHost));
        std::vector<float> src_h(n3);
        CU(cudaMemcpy(src_h.data(), src_d, n3 * sizeof(float), cudaMemcpyDeviceToHost));
        bool exact = true;
        for (size_t i = 0; i < n3; ++i) if (fbits(outB[i]) != fbits(src_h[i])) { exact = false; break; }
        CHECK(exact, "captured zero-effect fast path replays as bit-exact copy");

        CU(cudaGraphExecDestroy(e2)); CU(cudaGraphDestroy(g2));
        CU(cudaGraphExecDestroy(exec)); CU(cudaGraphDestroy(graph));
        CU(cudaStreamDestroy(cap_stream)); CU(cudaStreamDestroy(run_stream));

        /* ---- zero-workspace proof: warm-up done above; delta == 0 across 3 cycles ---- */
        for (int cyc = 0; cyc < 3; ++cyc) {
            size_t free0 = 0, free1 = 0;
            CU(cudaMemGetInfo(&free0, nullptr));
            CHECK(fdit_spatial_lut_apply_rgb_f32(src_d, dstA_d, lut_d, masks_d, prot_d, W, H, &cfg, NULL) == 0, "leak-cycle apply");
            CU(cudaDeviceSynchronize());
            CU(cudaMemGetInfo(&free1, nullptr));
            const long long delta = (long long)free1 - (long long)free0;
            char msg[96]; std::snprintf(msg, sizeof(msg), "VRAM delta == 0 across cycle %d (got %lld)", cyc, delta);
            CHECK(delta == 0, msg);
        }

        CU(cudaFree(src_d)); CU(cudaFree(dstA_d)); CU(cudaFree(dstB_d));
        CU(cudaFree(lut_d)); CU(cudaFree(masks_d)); CU(cudaFree(prot_d));
    }

    /* ================================================================== */
    /* [3] Interleaved ABBA benchmark at 26MP (4160x6240), N=33           */
    /* ================================================================== */
    {
        const int W = 4160, H = 6240;                        /* 25.98 MP       */
        const size_t pixels = (size_t)W * H, n3 = pixels * 3u;
        const int N = 33;

        std::vector<float> luts; luts.reserve((size_t)4 * N * N * N * 3u);
        for (int k = 0; k < 4; ++k) { std::vector<float> one; fill_nonlinear_lut(N, k + 11, one); luts.insert(luts.end(), one.begin(), one.end()); }
        std::vector<float> masks(pixels * 4u);
        for (size_t y = 0; y < (size_t)H; ++y)
            for (size_t x = 0; x < (size_t)W; ++x) {
                const size_t p = y * (size_t)W + x;
                masks[0 * pixels + p] = 1.0f;
                masks[1 * pixels + p] = (x & 1u) ? 1.0f : 0.5f;   /* every pixel active in >=2 LUTs */
                masks[2 * pixels + p] = (y & 1u) ? 0.75f : 1.0f;
                masks[3 * pixels + p] = ((x + y) & 1u) ? 1.0f : 0.6f;
            }

        float *src_d, *dst_d, *lut_d, *masks_d;
        CU(cudaMalloc(&src_d, n3 * sizeof(float)));
        CU(cudaMalloc(&dst_d, n3 * sizeof(float)));
        CU(cudaMalloc(&lut_d, luts.size() * sizeof(float)));
        CU(cudaMalloc(&masks_d, masks.size() * sizeof(float)));
        /* device-resident source: deterministic pseudo-random in [0,1], linear domain */
        {
            std::vector<float> sh(n3); unsigned st = 1234567u;
            for (size_t i = 0; i < n3; ++i) { st = st * 1664525u + 1013904223u; sh[i] = (float)((st >> 8) & 0xFFFFFFu) / 16777215.0f; }
            CU(cudaMemcpy(src_d, sh.data(), n3 * sizeof(float), cudaMemcpyHostToDevice));
        }
        CU(cudaMemcpy(lut_d, luts.data(), luts.size() * sizeof(float), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(masks_d, masks.data(), masks.size() * sizeof(float), cudaMemcpyHostToDevice));

        auto time_one = [&](const FditSpatialLutConfig& cfg) -> double {
            cudaEvent_t e0, e1; CU(cudaEventCreate(&e0)); CU(cudaEventCreate(&e1));
            CU(cudaEventRecord(e0, 0));
            const int rc = fdit_spatial_lut_apply_rgb_f32(src_d, dst_d, lut_d, masks_d, NULL, W, H, &cfg, 0);
            CU(cudaEventRecord(e1, 0));
            CU(cudaEventSynchronize(e1));
            float ms = 0.0f; CU(cudaEventElapsedTime(&ms, e0, e1));
            CU(cudaEventDestroy(e0)); CU(cudaEventDestroy(e1));
            if (rc != 0) { std::printf("FAIL bench rc=%d @%d\n", rc, __LINE__); ++g_fail; }
            return (double)ms;
        };

        auto run_abba = [&](int Kk) {
            FditSpatialLutConfig cfg = dflt;
            cfg.lut_size = N; cfg.num_luts = Kk; cfg.input_is_linear = 1;   /* MUFU path exercised */
            for (int k = 0; k < 4; ++k) cfg.lut_strength[k] = k < Kk ? (float)(0.9 - 0.15 * k) : 0.0f;

            double leg_acc = 0.0, sol_acc = 0.0; int leg_n = 0, sol_n = 0;
            for (int round = 0; round < 8; ++round) {           /* 2 warmup + 6 timed ABBA blocks */
                set_legacy(1);
                const double tA = time_one(cfg);                /* LEGACY */
                set_legacy(0);
                const double tB = time_one(cfg);                /* SoL    */
                const double tC = time_one(cfg);                /* SoL    */
                set_legacy(1);
                const double tD = time_one(cfg);                /* LEGACY */
                set_legacy(0);
                if (round >= 2) { leg_acc += tA + tD; leg_n += 2; sol_acc += tB + tC; sol_n += 2; }
            }
            CHECK(leg_n == 12 && sol_n == 12, "ABBA sample count == 12/side");
            const double leg_ms = leg_acc / 12.0;               /* divide sum by 12.0 */
            const double sol_ms = sol_acc / 12.0;
            std::printf("ABBA 26MP K=%d: legacy %.3f ms vs SoL %.3f ms (%.2fx)\n",
                        Kk, leg_ms, sol_ms, leg_ms > 0.0 ? leg_ms / sol_ms : 0.0);
            CHECK(sol_ms < leg_ms, "SoL faster than legacy at 26MP");
        };

        run_abba(4);
        run_abba(1);

        CU(cudaFree(src_d)); CU(cudaFree(dst_d)); CU(cudaFree(lut_d)); CU(cudaFree(masks_d));
    }

    std::printf("spatial-lut SoL tests: %d failures\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
