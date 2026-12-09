/* ============================================================================
 * test_skin_harmonize.cpp -- Wave FD-W19c standalone test suite.
 *
 *   a) POD layout (32B/48B, alignof 4) + default_config (NULL-safe).
 *   b) Full -1/-2 error-code matrix (NULL, bad dims/overflow, NaN/out-of-range
 *      cfg, reserved!=0, input_is_linear!=0/1, non-finite/negative stats,
 *      misaligned (<4B) pointers, partial overlaps; dst==src in-place PASS).
 *   c) measure_stats FP64-weighted OKLab accuracy vs CPU reference (<1e-5).
 *   d) apply parity vs CPU float mirror (max_abs_err <= 2e-5), exact 0-ULP
 *      invariance on body_mask==0 / protect>=thresh / NaN-Inf src sanitize,
 *      deltaE(face,body) reduction > 60% with analytical self-calibration.
 *   e) CUDA Graph capture/replay with 0x7FC00001u qNaN poison.
 *   f) 26 MP (6240x4160) warm latency bench (measure < 3 ms, apply < 3 ms)
 *      + 3-cycle cudaMemGetInfo delta == 0 VRAM leak check (populated VRAM).
 *
 * All device memory goes through cudaMalloc + cudaMemcpyHostToDevice (never
 * host vector .data() passed straight to a kernel); byte counts are always
 * multiplied by sizeof(T); NaN checks use std::isnan plus uint32_t bit compare.
 ==========================================================================*/

#include "fdit_skin_harmonize.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>

static int g_fail = 0;
static int g_pass = 0;

#define CHECK(cond, msg) do { \
    if (cond) { ++g_pass; } \
    else { ++g_fail; std::printf("FAIL: %s (line %d)\n", (msg), __LINE__); } \
} while (0)

#define CHECK_NEAR(a, b, tol, msg) do { \
    const double _a = (a), _b = (b); \
    const double _e = std::fabs(_a - _b); \
    if (_e <= (tol)) { ++g_pass; } \
    else { ++g_fail; std::printf("FAIL: %s err=%.3e tol=%.3e (line %d)\n", (msg), _e, (double)(tol), __LINE__); } \
} while (0)

static void* dev_alloc(size_t bytes) {
    void* p = nullptr;
    if (bytes == 0 || cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
    return p;
}

/* ------------------------------------------------------------------ */
/* CPU mirror of the device math (float ops in identical order).      */
/* ------------------------------------------------------------------ */

static float m_clamp01(float x) { return fminf(fmaxf(x, 0.0f), 1.0f); }

static float m_smoothstep(float e0, float e1, float x) {
    float t = m_clamp01((x - e0) / (e1 - e0));
    return t * t * (3.0f - 2.0f * t);
}

static float m_srgb_to_linear(float c) {
    return (c <= 0.04045f) ? (c / 12.92f) : powf((c + 0.055f) / 1.055f, 2.4f);
}

static float m_linear_to_srgb(float c) {
    return (c <= 0.0031308f) ? (12.92f * c) : (1.055f * powf(c, 1.0f / 2.4f) - 0.055f);
}

static void m_oklab_from_linear(float r, float g, float b, float& L, float& a, float& oob) {
    const float l = 0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b;
    const float m = 0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b;
    const float s = 0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b;
    const float lc = cbrtf(l), mc = cbrtf(m), sc = cbrtf(s);
    L   = 0.2104542553f * lc + 0.7936177850f * mc - 0.0040720468f * sc;
    a   = 1.9779984951f * lc - 2.4285922050f * mc + 0.4505937099f * sc;
    oob = 0.0259040371f * lc + 0.7827717662f * mc - 0.8086757660f * sc;
}

static void m_linear_from_oklab(float L, float a, float b, float& r, float& g, float& bl) {
    const float lc = L + 0.3963377774f * a + 0.2158037573f * b;
    const float mc = L - 0.1055613458f * a - 0.0638541728f * b;
    const float sc = L - 0.0894841775f * a - 1.2914855480f * b;
    const float l = lc * lc * lc, m = mc * mc * mc, s = sc * sc * sc;
    r  = +4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s;
    g  = -1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s;
    bl = -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s;
}

struct MParams {
    float da, db, dL, face_a, redness_tame, shadow_guard_l, highlight_guard_l, protect_thresh;
    int input_is_linear, no_stats;
};

/* Mirrors sh_apply_kernel per-pixel logic exactly (float op order). */
static void m_apply_pixel(const float* src, float bm, bool has_pm, float pm,
                          const MParams& p, float* dst) {
    const float sr = src[0], sg = src[1], sb = src[2];
    bool pass = false;
    if (!std::isfinite(sr) || !std::isfinite(sg) || !std::isfinite(sb)) pass = true;
    if (!std::isfinite(bm) || bm <= 0.0f) pass = true;
    if (has_pm) { if (std::isfinite(pm) && pm >= p.protect_thresh) pass = true; }
    if (p.no_stats) pass = true;
    if (pass) { dst[0] = sr; dst[1] = sg; dst[2] = sb; return; }

    float r = sr, g = sg, b = sb;
    if (p.input_is_linear == 0) { r = m_srgb_to_linear(r); g = m_srgb_to_linear(g); b = m_srgb_to_linear(b); }
    float L, a, bb; m_oklab_from_linear(r, g, b, L, a, bb);
    const float env = m_smoothstep(0.0f, p.shadow_guard_l, L) *
                      (1.0f - m_smoothstep(p.highlight_guard_l, 1.0f, L));
    const float w = m_clamp01(bm) * env;
    const float excess_a = fmaxf(0.0f, a - p.face_a);
    const float a_new = a + w * (p.da - p.redness_tame * excess_a * 0.5f);
    const float b_new = bb + w * p.db;
    const float L_new = m_clamp01(L + w * p.dL);

    float rr, gg, bbb; m_linear_from_oklab(L_new, a_new, b_new, rr, gg, bbb);
    bool ok = (rr >= 0.0f && rr <= 1.0f && gg >= 0.0f && gg <= 1.0f && bbb >= 0.0f && bbb <= 1.0f);
    if (!ok) {
        float lo = 0.0f, hi = 1.0f;
        for (int it = 0; it < 18; ++it) {   /* must match device bisect count */
            const float t = 0.5f * (lo + hi);
            m_linear_from_oklab(L_new, a_new * t, b_new * t, rr, gg, bbb);
            if (rr >= 0.0f && rr <= 1.0f && gg >= 0.0f && gg <= 1.0f && bbb >= 0.0f && bbb <= 1.0f) lo = t; else hi = t;
        }
        m_linear_from_oklab(L_new, a_new * lo, b_new * lo, rr, gg, bbb);
    }
    if (p.input_is_linear == 0) { rr = m_linear_to_srgb(rr); gg = m_linear_to_srgb(gg); bbb = m_linear_to_srgb(bbb); }
    dst[0] = m_clamp01(rr); dst[1] = m_clamp01(gg); dst[2] = m_clamp01(bbb);
}

static MParams make_params(const FditSkinToneStats& st, const FditSkinHarmonizeConfig& cfg) {
    MParams p;
    const float da_raw = (st.face_a - st.body_a) * cfg.chroma_match;
    const float db_raw = (st.face_b - st.body_b) * cfg.chroma_match;
    const float norm = sqrtf(da_raw * da_raw + db_raw * db_raw);
    const float scale = (norm > cfg.max_delta_ab && norm > 0.0f) ? (cfg.max_delta_ab / norm) : 1.0f;
    p.da = da_raw * scale; p.db = db_raw * scale;
    float dL = (st.face_L - st.body_L) * cfg.luma_match;
    p.dL = fminf(fmaxf(dL, -cfg.max_delta_l), cfg.max_delta_l);
    p.face_a = st.face_a; p.redness_tame = cfg.redness_tame;
    p.shadow_guard_l = cfg.shadow_guard_l; p.highlight_guard_l = cfg.highlight_guard_l;
    p.protect_thresh = cfg.protect_thresh; p.input_is_linear = cfg.input_is_linear;
    p.no_stats = (st.face_pixels <= 0 || st.body_pixels <= 0) ? 1 : 0;
    return p;
}

/* ------------------------------------------------------------------ */
/* a) Layout + defaults                                                 */
/* ------------------------------------------------------------------ */

static void test_layout_defaults() {
    CHECK(sizeof(FditSkinToneStats) == 32, "stats sizeof == 32");
    CHECK(sizeof(FditSkinHarmonizeConfig) == 48, "cfg sizeof == 48");
    CHECK(alignof(FditSkinToneStats) == 4, "stats alignof == 4");
    CHECK(alignof(FditSkinHarmonizeConfig) == 4, "cfg alignof == 4");

    fdit_skin_harmonize_default_config(nullptr);   /* must not crash */
    CHECK(true, "default_config NULL-safe");

    FditSkinHarmonizeConfig c1, c2;
    std::memset(&c1, 0xAB, sizeof(c1));
    fdit_skin_harmonize_default_config(&c1);
    fdit_skin_harmonize_default_config(&c2);
    CHECK(std::memcmp(&c1, &c2, sizeof(c1)) == 0, "default_config deterministic");
    CHECK(c1.reserved0 == 0 && c1.reserved1 == 0, "defaults reserved == 0");
    CHECK(c1.input_is_linear == 0, "defaults input_is_linear == 0");
    CHECK(std::isfinite(c1.chroma_match) && c1.chroma_match >= 0.0f && c1.chroma_match <= 1.0f, "chroma range");
    CHECK(std::isfinite(c1.luma_match) && c1.luma_match >= 0.0f && c1.luma_match <= 0.7f, "luma range");
    CHECK(std::isfinite(c1.max_delta_ab) && c1.max_delta_ab >= 0.0f && c1.max_delta_ab <= 0.12f, "mda range");
    CHECK(std::isfinite(c1.max_delta_l) && c1.max_delta_l >= 0.0f && c1.max_delta_l <= 0.20f, "mdl range");
    CHECK(std::isfinite(c1.redness_tame) && c1.redness_tame >= 0.0f && c1.redness_tame <= 1.0f, "tame range");
    CHECK(std::isfinite(c1.shadow_guard_l) && c1.shadow_guard_l >= 0.05f && c1.shadow_guard_l <= 0.50f, "sg range");
    CHECK(std::isfinite(c1.highlight_guard_l) && c1.highlight_guard_l >= 0.60f && c1.highlight_guard_l <= 0.98f, "hg range");
    CHECK(std::isfinite(c1.mask_threshold) && c1.mask_threshold >= 0.05f && c1.mask_threshold <= 0.95f, "mt range");
    CHECK(std::isfinite(c1.protect_thresh) && c1.protect_thresh >= 0.5f && c1.protect_thresh <= 1.0f, "pt range");
}

/* ------------------------------------------------------------------ */
/* b)+c)+d) small-image functional tests                                */
/* ------------------------------------------------------------------ */

static void test_small(cudaStream_t stream) {
    const int W = 64, H = 32; const size_t npx = (size_t)W * H;
    /* Regions: face block rows [4..12) cols [4..28); body block rows [18..28) cols [36..60);
     * mixed block rows [4..12) cols [36..60) with mask weight 0.5; rest background. */
    const float face_rgb[3] = {0.93f, 0.82f, 0.75f};
    const float body_rgb[3] = {0.90f, 0.72f, 0.63f};
    const float mixA[3] = {0.88f, 0.80f, 0.74f}, mixB[3] = {0.84f, 0.76f, 0.70f};

    std::vector<float> rgb(npx * 3), fm(npx, 0.0f), bm(npx, 0.0f), pm(npx, 0.0f);
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
        const size_t i = (size_t)y * W + x; const float* col = nullptr;
        if (y >= 4 && y < 12 && x >= 4 && x < 28) { col = face_rgb; fm[i] = 1.0f; }
        else if (y >= 4 && y < 12 && x >= 36 && x < 60) { col = ((x + y) & 1) ? mixA : mixB; fm[i] = 0.5f; }
        else if (y >= 18 && y < 28 && x >= 36 && x < 60) { col = body_rgb; bm[i] = 1.0f; }
        else { col = face_rgb; }   /* background irrelevant (no masks) */
        rgb[3*i+0] = col[0]; rgb[3*i+1] = col[1]; rgb[3*i+2] = col[2];
    }
    /* protect a few body pixels (jewelry stand-in) */
    for (int y = 20; y < 22; ++y) for (int x = 40; x < 42; ++x) pm[(size_t)y * W + x] = 1.0f;

    float *d_rgb = nullptr, *d_fm = nullptr, *d_bm = nullptr, *d_pm = nullptr, *d_dst = nullptr;
    d_rgb = (float*)dev_alloc(npx * 3 * sizeof(float));
    d_fm  = (float*)dev_alloc(npx * sizeof(float));
    d_bm  = (float*)dev_alloc(npx * sizeof(float));
    d_pm  = (float*)dev_alloc(npx * sizeof(float));
    d_dst = (float*)dev_alloc(npx * 3 * sizeof(float));
    CHECK(d_rgb && d_fm && d_bm && d_pm && d_dst, "small alloc");
    if (!d_rgb || !d_fm || !d_bm || !d_pm || !d_dst) return;

    CHECK(cudaMemcpy(d_rgb, rgb.data(), npx * 3 * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "H2D rgb");
    CHECK(cudaMemcpy(d_fm, fm.data(), npx * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "H2D fm");
    CHECK(cudaMemcpy(d_bm, bm.data(), npx * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "H2D bm");
    CHECK(cudaMemcpy(d_pm, pm.data(), npx * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "H2D pm");

    FditSkinHarmonizeConfig cfg; fdit_skin_harmonize_default_config(&cfg);

    /* ---- error codes: measure ---- */
    FditSkinToneStats st; std::memset(&st, 0, sizeof(st));
    CHECK(fdit_skin_measure_stats_f32(nullptr, d_fm, d_bm, W, H, &cfg, &st, stream) == -1, "ms NULL rgb -> -1");
    CHECK(fdit_skin_measure_stats_f32(d_rgb, nullptr, d_bm, W, H, &cfg, &st, stream) == -1, "ms NULL fm -> -1");
    CHECK(fdit_skin_measure_stats_f32(d_rgb, d_fm, nullptr, W, H, &cfg, &st, stream) == -1, "ms NULL bm -> -1");
    CHECK(fdit_skin_measure_stats_f32(d_rgb, d_fm, d_bm, W, H, nullptr, &st, stream) == -1, "ms NULL cfg -> -1");
    CHECK(fdit_skin_measure_stats_f32(d_rgb, d_fm, d_bm, W, H, &cfg, nullptr, stream) == -1, "ms NULL out -> -1");
    CHECK(fdit_skin_measure_stats_f32(d_rgb, d_fm, d_bm, 0, H, &cfg, &st, stream) == -2, "ms w=0 -> -2");
    CHECK(fdit_skin_measure_stats_f32(d_rgb, d_fm, d_bm, W, -1, &cfg, &st, stream) == -2, "ms h<0 -> -2");
    CHECK(fdit_skin_measure_stats_f32(d_rgb, d_fm, d_bm, 65536, 65536, &cfg, &st, stream) == -2, "ms overflow dims -> -2");
    FditSkinHarmonizeConfig bad = cfg; bad.chroma_match = NAN;
    CHECK(fdit_skin_measure_stats_f32(d_rgb, d_fm, d_bm, W, H, &bad, &st, stream) == -2, "ms NaN cfg -> -2");
    bad = cfg; bad.luma_match = 0.8f;
    CHECK(fdit_skin_measure_stats_f32(d_rgb, d_fm, d_bm, W, H, &bad, &st, stream) == -2, "ms luma oob -> -2");
    bad = cfg; bad.reserved0 = 1;
    CHECK(fdit_skin_measure_stats_f32(d_rgb, d_fm, d_bm, W, H, &bad, &st, stream) == -2, "ms reserved -> -2");
    bad = cfg; bad.input_is_linear = 2;
    CHECK(fdit_skin_measure_stats_f32(d_rgb, d_fm, d_bm, W, H, &bad, &st, stream) == -2, "ms linear=2 -> -2");
    const float* mis = (const float*)((const char*)d_rgb + 1);
    CHECK(fdit_skin_measure_stats_f32(mis, d_fm, d_bm, W, H, &cfg, &st, stream) == -2, "ms misaligned -> -2");
    const float* part = (const float*)((const char*)d_rgb + sizeof(float));
    CHECK(fdit_skin_measure_stats_f32(d_rgb, part, d_bm, W, H, &cfg, &st, stream) == -2,
          "ms partial overlap -> -2");

    /* ---- measure accuracy vs CPU reference (<1e-5) ---- */
    FditSkinToneStats gstat;
    std::memset(&gstat, 0, sizeof(gstat));
    {
        double fwl = 0, fwa = 0, fwb = 0, fw = 0, bwl = 0, bwa = 0, bwb = 0, bw = 0;
        int fc = 0, bc = 0;
        for (size_t i = 0; i < npx; ++i) {
            const float sr = rgb[3*i], sg = rgb[3*i+1], sb = rgb[3*i+2];
            if (!std::isfinite(sr) || !std::isfinite(sg) || !std::isfinite(sb)) continue;
            float L, a, oob;
            m_oklab_from_linear(m_srgb_to_linear(sr), m_srgb_to_linear(sg), m_srgb_to_linear(sb), L, a, oob);
            if (fm[i] >= cfg.mask_threshold) {
                const double w = fm[i];
                fwl += w * L; fwa += w * a; fwb += w * oob; fw += w; ++fc;
            }
            if (bm[i] >= cfg.mask_threshold) {
                const double w = bm[i];
                bwl += w * L; bwa += w * a; bwb += w * oob; bw += w; ++bc;
            }
        }
        CHECK(fdit_skin_measure_stats_f32(d_rgb, d_fm, d_bm, W, H, &cfg, &gstat, stream) == 0, "measure ok");
        CHECK_NEAR(gstat.face_L, (float)(fw > 0 ? fwl / fw : 0.0), 1e-5f, "face_L acc");
        CHECK_NEAR(gstat.face_a, (float)(fw > 0 ? fwa / fw : 0.0), 1e-5f, "face_a acc");
        CHECK_NEAR(gstat.face_b, (float)(fw > 0 ? fwb / fw : 0.0), 1e-5f, "face_b acc");
        CHECK_NEAR(gstat.body_L, (float)(bw > 0 ? bwl / bw : 0.0), 1e-5f, "body_L acc");
        CHECK_NEAR(gstat.body_a, (float)(bw > 0 ? bwa / bw : 0.0), 1e-5f, "body_a acc");
        CHECK_NEAR(gstat.body_b, (float)(bw > 0 ? bwb / bw : 0.0), 1e-5f, "body_b acc");
        CHECK(gstat.face_pixels == fc && gstat.body_pixels == bc, "pixel counts exact");
    }

    /* ---- apply error-code matrix ---- */
    CHECK(fdit_skin_harmonize_apply_f32(nullptr, d_bm, d_pm, d_dst, W, H, &gstat, &cfg, stream) == -1,
          "ap NULL src -> -1");
    CHECK(fdit_skin_harmonize_apply_f32(d_rgb, nullptr, d_pm, d_dst, W, H, &gstat, &cfg, stream) == -1,
          "ap NULL bm -> -1");
    CHECK(fdit_skin_harmonize_apply_f32(d_rgb, d_bm, d_pm, nullptr, W, H, &gstat, &cfg, stream) == -1,
          "ap NULL dst -> -1");
    CHECK(fdit_skin_harmonize_apply_f32(d_rgb, d_bm, d_pm, d_dst, W, H, nullptr, &cfg, stream) == -1,
          "ap NULL stats -> -1");
    CHECK(fdit_skin_harmonize_apply_f32(d_rgb, d_bm, d_pm, d_dst, W, H, &gstat, nullptr, stream) == -1,
          "ap NULL cfg -> -1");
    {
        FditSkinToneStats bs = gstat; bs.face_L = NAN;
        CHECK(fdit_skin_harmonize_apply_f32(d_rgb, d_bm, d_pm, d_dst, W, H, &bs, &cfg, stream) == -2,
              "ap NaN stats -> -2");
        bs = gstat; bs.body_pixels = -1;
        CHECK(fdit_skin_harmonize_apply_f32(d_rgb, d_bm, d_pm, d_dst, W, H, &bs, &cfg, stream) == -2,
              "ap neg pixels -> -2");
        float* pdst = (float*)((char*)d_rgb + 4);   /* partial overlap with src */
        CHECK(fdit_skin_harmonize_apply_f32(d_rgb, d_bm, d_pm, pdst, W, H, &gstat, &cfg, stream) == -2,
              "ap partial overlap -> -2");
    }

    /* ---- inject qNaN into one body pixel (sanitize path), re-upload ---- */
    {
        const size_t ni = (size_t)20 * W + 45;
        uint32_t nb = 0x7FC00001u;
        std::memcpy(&rgb[3*ni + 0], &nb, 4);
        std::memcpy(&rgb[3*ni + 1], &nb, 4);
        std::memcpy(&rgb[3*ni + 2], &nb, 4);
    }
    CHECK(cudaMemcpy(d_rgb, rgb.data(), npx * 3 * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
          "H2D rgb2");
    float* d_ip = (float*)dev_alloc(npx * 3 * sizeof(float));
    CHECK(d_ip != nullptr && cudaMemcpy(d_ip, rgb.data(), npx * 3 * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
          "in-place buffer H2D");

    /* ---- in-place dst==src PASS ---- */
    if (d_ip) {
        CHECK(fdit_skin_harmonize_apply_f32(d_ip, d_bm, nullptr, d_ip, W, H, &gstat, &cfg, stream) == 0,
              "ap in-place ok");
    }

    /* ---- normal apply into d_dst ---- */
    CHECK(fdit_skin_harmonize_apply_f32(d_rgb, d_bm, d_pm, d_dst, W, H, &gstat, &cfg, stream) == 0,
          "ap ok");
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess && cudaGetLastError() == cudaSuccess,
          "post-apply sync");

    std::vector<float> out(npx * 3);
    CHECK(cudaMemcpy(out.data(), d_dst, npx * 3 * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
          "D2H dst");

    /* ---- apply parity vs CPU mirror + passthrough bit-exactness ---- */
    const MParams mp = make_params(gstat, cfg);
    std::vector<float> refbuf(npx * 3);
    double max_err = 0.0;
    bool bits_ok = true;
    for (size_t i = 0; i < npx; ++i) {
        m_apply_pixel(&rgb[3*i], bm[i], true, pm[i], mp, &refbuf[3*i]);
        const bool pass_px = (!std::isfinite(bm[i]) || bm[i] <= 0.0f ||
                              (std::isfinite(pm[i]) && pm[i] >= cfg.protect_thresh));
        for (int k = 0; k < 3; ++k) {
            const float got = out[3*i+k], ref = refbuf[3*i+k];
            if (std::isnan(ref)) {   /* qNaN sanitize path: compare NaN bits via uint32 */
                uint32_t gb, rb;
                std::memcpy(&gb, &got, 4); std::memcpy(&rb, &ref, 4);
                if (gb != rb) bits_ok = false;
                continue;
            }
            if (std::isnan(got)) { bits_ok = false; continue; }   /* never x != NAN */
            max_err = fmax(max_err, (double)fabsf(got - ref));
        }
        if (pass_px) {   /* bit-for-bit passthrough incl. qNaN sanitize */
            uint32_t gb[3], rb[3];
            std::memcpy(gb, &out[3*i], 12); std::memcpy(rb, &rgb[3*i], 12);
            if (std::memcmp(gb, rb, 12) != 0) bits_ok = false;
        }
    }
    CHECK(bits_ok, "passthrough/NaN-sanitize finite+bit-exact");
    CHECK(max_err <= 2e-5, "apply parity <= 2e-5");

    /* ---- deltaE(face,body) reduction > 60% with analytical self-calibration:
     * device reduction must track the CPU-mirror reduction within 2pp. ---- */
    FditSkinHarmonizeConfig cfg2 = cfg;
    cfg2.chroma_match = 1.0f; cfg2.max_delta_ab = 0.12f;
    cfg2.luma_match = 0.7f;   cfg2.max_delta_l = 0.2f;
    CHECK(fdit_skin_harmonize_apply_f32(d_rgb, d_bm, nullptr, d_dst, W, H, &gstat, &cfg2, stream) == 0,
          "ap cfg2 ok");
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess && cudaGetLastError() == cudaSuccess,
          "post-apply2 sync");
    CHECK(cudaMemcpy(out.data(), d_dst, npx * 3 * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
          "D2H dst2");
    const MParams mp2 = make_params(gstat, cfg2);
    double before_d = 0.0, after_dev = 0.0, after_cpu = 0.0;
    int nb = 0;
    for (size_t i = 0; i < npx; ++i) {
        if (bm[i] < cfg.mask_threshold) continue;
        /* skip qNaN-injected pixels (passthrough path): decoding them would
         * poison before_d/after_* with NaN and fail the reduction asserts. */
        if (!std::isfinite(rgb[3*i]) || !std::isfinite(rgb[3*i+1]) || !std::isfinite(rgb[3*i+2])) continue;
        float cL, ca, co, oL, oa, oo;
        m_oklab_from_linear(m_srgb_to_linear(rgb[3*i]), m_srgb_to_linear(rgb[3*i+1]),
                            m_srgb_to_linear(rgb[3*i+2]), cL, ca, co);
        before_d += std::hypot(std::hypot(cL - gstat.face_L, ca - gstat.face_a), co - gstat.face_b);
        m_apply_pixel(&rgb[3*i], bm[i], false, 0.0f, mp2, &refbuf[3*i]);
        m_oklab_from_linear(m_srgb_to_linear(refbuf[3*i]), m_srgb_to_linear(refbuf[3*i+1]),
                            m_srgb_to_linear(refbuf[3*i+2]), oL, oa, oo);
        after_cpu += std::hypot(std::hypot(oL - gstat.face_L, oa - gstat.face_a), oo - gstat.face_b);
        m_oklab_from_linear(m_srgb_to_linear(out[3*i]), m_srgb_to_linear(out[3*i+1]),
                            m_srgb_to_linear(out[3*i+2]), oL, oa, oo);
        after_dev += std::hypot(std::hypot(oL - gstat.face_L, oa - gstat.face_a), oo - gstat.face_b);
        ++nb;
    }
    CHECK(nb > 0 && before_d > 0.0, "deltaE scene populated");
    if (nb > 0 && before_d > 0.0) {
        const double red_dev = (before_d - after_dev) / before_d;
        const double red_cpu = (before_d - after_cpu) / before_d;
        CHECK(red_cpu > 0.60, "CPU-mirror deltaE reduction > 60%");
        CHECK(std::fabs(red_dev - red_cpu) < 0.02, "device tracks CPU deltaE reduction");
        CHECK(red_dev > 0.60, "device deltaE reduction > 60%");
    }

    cudaFree(d_rgb); cudaFree(d_fm); cudaFree(d_bm); cudaFree(d_pm); cudaFree(d_dst);
    if (d_ip) cudaFree(d_ip);
}

/* ------------------------------------------------------------------ */
/* e) CUDA Graph capture/replay with 0x7FC00001u qNaN poison           */
/* ------------------------------------------------------------------ */

static void test_graph(cudaStream_t stream) {
    const int W = 64, H = 32; const size_t npx = (size_t)W * H;

    std::vector<float> rgb(npx * 3), fm(npx, 0.0f), bm(npx, 0.0f);
    for (size_t i = 0; i < npx; ++i) {
        rgb[3*i+0] = 0.93f; rgb[3*i+1] = 0.82f; rgb[3*i+2] = 0.75f;
        fm[i] = 1.0f;
        bm[i] = ((i % 7u) == 0u) ? 1.0f : 0.0f;   /* mix masked / passthrough pixels */
    }

    float *d_rgb=nullptr,*d_fm=nullptr,*d_bm=nullptr,*d_dst=nullptr;
    d_rgb=(float*)dev_alloc(npx*3*sizeof(float));
    d_fm =(float*)dev_alloc(npx*sizeof(float));
    d_bm =(float*)dev_alloc(npx*sizeof(float));
    d_dst=(float*)dev_alloc(npx*3*sizeof(float));
    CHECK(d_rgb&&d_fm&&d_bm&&d_dst,"graph alloc");
    if(!d_rgb||!d_fm||!d_bm||!d_dst)return;
    CHECK(cudaMemcpy(d_rgb,rgb.data(),npx*3*sizeof(float),cudaMemcpyHostToDevice)==cudaSuccess,"g H2D rgb");
    CHECK(cudaMemcpy(d_fm,fm.data(),npx*sizeof(float),cudaMemcpyHostToDevice)==cudaSuccess,"g H2D fm");
    CHECK(cudaMemcpy(d_bm,bm.data(),npx*sizeof(float),cudaMemcpyHostToDevice)==cudaSuccess,"g H2D bm");

    /* Poison the device output buffer with qNaN bits BEFORE capture & replay. */
    std::vector<uint32_t> poison(npx*3, 0x7FC00001u);
    CHECK(cudaMemcpy(d_dst,poison.data(),npx*3*sizeof(uint32_t),cudaMemcpyHostToDevice)==cudaSuccess,
          "poison dst H2D");

    FditSkinHarmonizeConfig cfg; fdit_skin_harmonize_default_config(&cfg);
    FditSkinToneStats st; std::memset(&st,0,sizeof(st));
    CHECK(fdit_skin_measure_stats_f32(d_rgb,d_fm,d_bm,W,H,&cfg,&st,stream)==0,"graph measure ok");

    cudaGraph_t graph=nullptr; cudaGraphExec_t exec=nullptr;
    CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal)==cudaSuccess,"begin capture");
    const int rc=fdit_skin_harmonize_apply_f32(d_rgb,d_bm,nullptr,d_dst,W,H,&st,&cfg,stream);
    CHECK(rc==0&&cudaGetLastError()==cudaSuccess,"apply during capture -> 0");
    CHECK(cudaStreamEndCapture(stream,&graph)==cudaSuccess&&graph!=nullptr,"end capture");
    CHECK(cudaGraphInstantiate(&exec,graph,0)==cudaSuccess&&exec!=nullptr,"instantiate graph exec");

    bool graph_ok=true,det_ok=true,no_stale_poison=true;
    std::vector<float> out1,out2;
    if(exec){
        for(int rep=0;rep<2;++rep){
            /* re-poison before each replay so stale data would be detected */
            if(cudaMemcpy(d_dst,poison.data(),npx*3*sizeof(uint32_t),cudaMemcpyHostToDevice)!=cudaSuccess){graph_ok=false;break;}
            if(cudaGraphLaunch(exec,stream)!=cudaSuccess){graph_ok=false;break;}
            if(cudaStreamSynchronize(stream)!=cudaSuccess||cudaGetLastError()!=cudaSuccess){graph_ok=false;break;}
            std::vector<float> out(npx*3);
            if(cudaMemcpy(out.data(),d_dst,npx*3*sizeof(float),cudaMemcpyDeviceToHost)!=cudaSuccess){graph_ok=false;break;}
            if(rep==0)out1=out; else out2=out;
        }
        CHECK(graph_ok,"graph replay x2 sync clean");
        if(graph_ok){
            det_ok = std::memcmp(out1.data(),out2.data(),npx*3*sizeof(float))==0;
            for(size_t i=0;i<npx*3;++i){   /* kernel writes every pixel: no poison may survive */
                uint32_t ob; std::memcpy(&ob,&out1[i],4);
                if(ob==0x7FC00001u)no_stale_poison=false;
            }
        }
    }
    CHECK(det_ok,"replay determinism bit-exact");
    CHECK(no_stale_poison,"no stale qNaN poison after replay (kernel wrote every pixel)");

    if(exec)cudaGraphExecDestroy(exec);
    if(graph)cudaGraphDestroy(graph);
    cudaFree(d_rgb); cudaFree(d_fm); cudaFree(d_bm); cudaFree(d_dst);
}

/* ------------------------------------------------------------------ */
/* f) 26 MP latency bench + 3-cycle cudaMemGetInfo leak check          */
/* ------------------------------------------------------------------ */

static void test_big_bench(cudaStream_t stream) {
    const int W = 6240, H = 4160;                 /* ~26 MP */
    const size_t npx = (size_t)W * (size_t)H;

    std::vector<float> rgb(npx*3), fm(npx,0.0f), bm(npx,0.0f);
    for(size_t y=0;y<(size_t)H;++y)for(size_t x=0;x<(size_t)W;++x){
        const size_t i=y*(size_t)W+x; const float t=(float)((x+y)%16)/16.0f;
        rgb[3*i+0]=0.90f+0.05f*t; rgb[3*i+1]=0.78f-0.04f*t; rgb[3*i+2]=0.70f+0.03f*t;
        if(y>=(size_t)(H/4)&&y<(size_t)(H/2)&&x>=(size_t)(W/4)&&x<(size_t)(W/2))fm[i]=1.0f;
        if(y>=(size_t)(3*H/4)&&y<(size_t)H&&x>=(size_t)(W/4)&&x<(size_t)(W/2))bm[i]=1.0f;
    }

    float *d_rgb=nullptr,*d_fm=nullptr,*d_bm=nullptr,*d_dst=nullptr;
    d_rgb=(float*)dev_alloc(npx*3*sizeof(float));
    d_fm =(float*)dev_alloc(npx*sizeof(float));
    d_bm =(float*)dev_alloc(npx*sizeof(float));
    d_dst=(float*)dev_alloc(npx*3*sizeof(float));
    CHECK(d_rgb&&d_fm&&d_bm&&d_dst,"big alloc (~830MB)");
    if(!d_rgb||!d_fm||!d_bm||!d_dst)return;
    CHECK(cudaMemcpy(d_rgb,rgb.data(),npx*3*sizeof(float),cudaMemcpyHostToDevice)==cudaSuccess,"big H2D rgb");
    CHECK(cudaMemcpy(d_fm,fm.data(),npx*sizeof(float),cudaMemcpyHostToDevice)==cudaSuccess,"big H2D fm");
    CHECK(cudaMemcpy(d_bm,bm.data(),npx*sizeof(float),cudaMemcpyHostToDevice)==cudaSuccess,"big H2D bm");

    FditSkinHarmonizeConfig cfg; fdit_skin_harmonize_default_config(&cfg);
    FditSkinToneStats st; std::memset(&st,0,sizeof(st));

    /* Warm up once (allocates scratch, warms caches) before timing/leak asserts. */
    CHECK(fdit_skin_measure_stats_f32(d_rgb,d_fm,d_bm,W,H,&cfg,&st,stream)==0,"big warmup measure");
    CHECK(fdit_skin_harmonize_apply_f32(d_rgb,d_bm,nullptr,d_dst,W,H,&st,&cfg,stream)==0,"big warmup apply");
    CHECK(cudaStreamSynchronize(stream)==cudaSuccess,"big warmup sync");

    using clk=std::chrono::steady_clock;
    auto t0=clk::now();
    CHECK(fdit_skin_measure_stats_f32(d_rgb,d_fm,d_bm,W,H,&cfg,&st,stream)==0,"big measure rc");
    CHECK(cudaStreamSynchronize(stream)==cudaSuccess,"big measure sync");
    const double ms_measure=std::chrono::duration<double,std::milli>(clk::now()-t0).count();
    t0=clk::now();
    CHECK(fdit_skin_harmonize_apply_f32(d_rgb,d_bm,nullptr,d_dst,W,H,&st,&cfg,stream)==0,"big apply rc");
    CHECK(cudaStreamSynchronize(stream)==cudaSuccess,"big apply sync");
    const double ms_apply=std::chrono::duration<double,std::milli>(clk::now()-t0).count();
    std::printf("[bench] 26MP measure %.3f ms / apply %.3f ms\n",ms_measure,ms_apply);
    CHECK(ms_measure<3.0,"26MP measure < 3 ms");
    CHECK(ms_apply<3.0,"26MP apply < 3 ms");

    /* 3 repeated cycles: free-VRAM delta must be exactly 0 each cycle. */
    bool leak_ok=true;
    for(int c=0;c<3&&leak_ok;++c){
        size_t free_b=0,total=0;
        if(cudaMemGetInfo(&free_b,&total)!=cudaSuccess){leak_ok=false;break;}
        if(fdit_skin_measure_stats_f32(d_rgb,d_fm,d_bm,W,H,&cfg,&st,stream)!=0){leak_ok=false;break;}
        if(fdit_skin_harmonize_apply_f32(d_rgb,d_bm,nullptr,d_dst,W,H,&st,&cfg,stream)!=0){leak_ok=false;break;}
        if(cudaStreamSynchronize(stream)!=cudaSuccess){leak_ok=false;break;}
        size_t free_a=0;
        if(cudaMemGetInfo(&free_a,&total)!=cudaSuccess){leak_ok=false;break;}
        if(free_a!=free_b)leak_ok=false;
    }
    CHECK(leak_ok,"3-cycle cudaMemGetInfo delta == 0 (no VRAM leak)");

    cudaFree(d_rgb); cudaFree(d_fm); cudaFree(d_bm); cudaFree(d_dst);
}

/* ------------------------------------------------------------------ */
/* main                                                                 */
/* ------------------------------------------------------------------ */

int main() {
    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) {
        std::printf("FAIL: cudaStreamCreate\n");
        return 1;
    }
    test_layout_defaults();
    test_small(stream);
    test_graph(stream);
    test_big_bench(stream);
    cudaStreamDestroy(stream);
    std::printf("%d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
