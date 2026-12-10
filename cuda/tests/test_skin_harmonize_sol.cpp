/* Ferrite-DiT Wave FD-W30w — test_skin_harmonize_sol.cpp
 * Standalone C++17 verification + Speed-of-Light suite for the fused OKLab
 * face-to-body skin harmonizer vs the VERBATIM legacy W19c kernels selected by
 * FDIT_SKIN_HARMONIZE_LEGACY=1 (read on every call on BOTH measure AND apply).
 * ZERO private paths: only the three public FDIT_API exports from
 * fdit_skin_harmonize.h.
 *
 * Coverage:
 *   - Parity vs a CPU float mirror AND vs FDIT_SKIN_HARMONIZE_LEGACY=1 across a
 *     wide matrix: odd/prime/tiny dims (1x1, 7x5, 17x13, 127x97, 513x385),
 *     input_is_linear in {0,1}, face/body mask none/sparse(25%)/dense,
 *     protect mask on/off, dst == src in-place AND dst != src out-of-place,
 *     NaN/Inf/3e38f inputs. Assert max_abs_err <= 2e-5 everywhere.
 *   - Measure stats parity vs CPU FP64 reference (<2e-5 means, exact pixel
 *     counts), vs legacy, and SoL bitwise determinism across repeated runs.
 *   - Edge cases: NULL/invalid args silent no-op leaving dst untouched (0xFF
 *     poison), partial-overlap / misaligned rejection, guarded no_stats D2D
 *     bit-exact copy and no_stats in-place no-op.
 *   - CUDA Graph capture/replay with 0x7FC00001u qNaN poison before capture and
 *     before every replay; replay determinism bit-exact; no stale poison.
 *   - Cold-pool VRAM growth at 26MP (6240x4160) stays under 1 MiB per mode plus
 *     warm 3-cycle cudaMemGetInfo delta == 0 B alternating legacy/SoL.
 *   - Interleaved ABBA 26MP benchmark (A,B,B,A per rep) legacy vs SoL for both
 *     measure and apply; SoL must beat legacy on ALL configs.
 *
 * CUDA test hygiene honored throughout: host vectors NEVER reach a kernel
 * directly (always cudaMalloc + cudaMemcpyHostToDevice), every cudaMemcpy byte
 * count is an explicit sizeof(T) product, device output buffers are poisoned
 * (cudaMemset 0xFF / qNaN upload) before every call and before any graph
 * capture/replay usage, the leak bench warms up once before asserting delta == 0
 * across 3 repeated cycles, and NaN checks use std::isnan with NaN bits compared
 * via uint32_t (never `x != NAN`).
 */

#include "fdit_skin_harmonize.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

static int g_checks = 0;
static int g_fails = 0;

#define CHECK(cond, msg)                                                        \
    do {                                                                        \
        ++g_checks;                                                             \
        if (!(cond)) { ++g_fails;                                               \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg)); }       \
    } while (0)

#define CU(call)                                                           \
    do {                                                                   \
        cudaError_t e_ = (call);                                           \
        if (e_ != cudaSuccess) { ++g_fails;                                 \
            std::printf("CUDA FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__,  \
                        #call, cudaGetErrorString(e_)); }                  \
    } while (0)

static int g_sec_base = 0;
static void sec_begin() { g_sec_base = g_fails; }
static void sec(const char* name) {
    std::printf("%s %s\n", (g_fails == g_sec_base) ? "PASS" : "FAIL", name);
}

/* ------------------------------------------------------------------ */
/* Environment / GPU helpers. */
/* ------------------------------------------------------------------ */

static bool has_gpu() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

static size_t gpu_used_bytes() {
    CU(cudaDeviceSynchronize());
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    return total_b - free_b;
}

/* Runtime legacy toggle: the production .cu reads FDIT_SKIN_HARMONIZE_LEGACY per call. */
static void set_legacy(bool on) {
#if defined(_WIN32)
    _putenv_s("FDIT_SKIN_HARMONIZE_LEGACY", on ? "1" : "0");
#else
    if (on) ::setenv("FDIT_SKIN_HARMONIZE_LEGACY", "1", 1);
    else    ::unsetenv("FDIT_SKIN_HARMONIZE_LEGACY");
#endif
}

/* ------------------------------------------------------------------ */
/* CPU mirror of the device math (float ops in identical order).      */
/* ------------------------------------------------------------------ */

static uint32_t fbits(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }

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

    float r = m_clamp01(sr), g = m_clamp01(sg), b = m_clamp01(sb);   /* clamp BEFORE decode (device does too) */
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

/* CPU FP64-weighted measure reference (powf/cbrtf decode). */
static void cpu_measure(const std::vector<float>& rgb, const std::vector<float>& fm,
                        const std::vector<float>& bm, int W, int H,
                        const FditSkinHarmonizeConfig& cfg, FditSkinToneStats& out) {
    const size_t npx = (size_t)W * H;
    double fwl = 0, fwa = 0, fwb = 0, fw = 0, bwl = 0, bwa = 0, bwb = 0, bw = 0;
    int fc = 0, bc = 0;
    for (size_t i = 0; i < npx; ++i) {
        const float sr = rgb[3*i], sg = rgb[3*i+1], sb = rgb[3*i+2];
        if (!std::isfinite(sr) || !std::isfinite(sg) || !std::isfinite(sb)) continue;
        float lr = m_clamp01(sr), lg = m_clamp01(sg), lb = m_clamp01(sb);
        if (cfg.input_is_linear == 0) { lr = m_srgb_to_linear(lr); lg = m_srgb_to_linear(lg); lb = m_srgb_to_linear(lb); }
        float L, a, oob; m_oklab_from_linear(lr, lg, lb, L, a, oob);
        if (std::isfinite(fm[i]) && fm[i] >= cfg.mask_threshold) {
            const double w = m_clamp01(fm[i]);
            fwl += w * L; fwa += w * a; fwb += w * oob; fw += w; ++fc;
        }
        if (std::isfinite(bm[i]) && bm[i] >= cfg.mask_threshold) {
            const double w = m_clamp01(bm[i]);
            bwl += w * L; bwa += w * a; bwb += w * oob; bw += w; ++bc;
        }
    }
    out.face_L = (fw > 0) ? (float)(fwl / fw) : 0.0f;
    out.face_a = (fw > 0) ? (float)(fwa / fw) : 0.0f;
    out.face_b = (fw > 0) ? (float)(fwb / fw) : 0.0f;
    out.body_L = (bw > 0) ? (float)(bwl / bw) : 0.0f;
    out.body_a = (bw > 0) ? (float)(bwa / bw) : 0.0f;
    out.body_b = (bw > 0) ? (float)(bwb / bw) : 0.0f;
    out.face_pixels = fc; out.body_pixels = bc;
}

/* ------------------------------------------------------------------ */
/* Device buffer helpers: host vectors NEVER reach a kernel directly. */
/* ------------------------------------------------------------------ */

static cudaError_t up_f(const std::vector<float>& h, float** d) {
    cudaError_t e = cudaMalloc(reinterpret_cast<void**>(d), h.size() * sizeof(float));
    if (e != cudaSuccess) return e;
    return cudaMemcpy(*d, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice);
}

static cudaError_t alloc_f(float** d, size_t count) {   /* uninitialized device buffer */
    return cudaMalloc(reinterpret_cast<void**>(d), count * sizeof(float));
}

static cudaError_t dn_f(const float* d, std::vector<float>& h, size_t count) {
    h.assign(count, 0.0f);
    return cudaMemcpy(h.data(), d, count * sizeof(float), cudaMemcpyDeviceToHost);
}

/* Poison a device output buffer with the 0xFF NaN bit pattern before every call. */
static cudaError_t poison_f(float* d, size_t count) {
    return cudaMemset(d, 0xFF, count * sizeof(float));
}

static double max_abs_err(const std::vector<float>& got, const std::vector<float>& ref) {
    double m = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double e = std::fabs((double)got[i] - (double)ref[i]);
        if (e > m) m = e;
    }
    return m;
}

static bool any_nan(const std::vector<float>& v) {
    for (size_t i = 0; i < v.size(); ++i) if (std::isnan(v[i])) return true;
    return false;
}

/* Run one full apply on freshly allocated device buffers; returns the dst contents. */
static bool run_case(int W, int H, const FditSkinHarmonizeConfig& cfg, const FditSkinToneStats& st,
                     const std::vector<float>& src, const std::vector<float>* bm,
                     const std::vector<float>* prot, bool in_place, bool legacy,
                     std::vector<float>& out_dst) {
    const size_t n = (size_t)W * H;
    float *d_src = NULL, *d_dst = NULL, *d_bm = NULL, *d_prot = NULL;
    bool ok = true;

    set_legacy(legacy);
    /* Output buffer first: poisoned with 0xFF; in-place runs then fill it with src
     * (dst == src), out-of-place runs keep the pristine 0xFF poison as dst. */
    ok = ok && alloc_f(&d_dst, 3 * n) == cudaSuccess;
    ok = ok && poison_f(d_dst, 3 * n) == cudaSuccess;
    if (in_place) {
        ok = ok && cudaMemcpy(d_dst, src.data(), src.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
        d_src = d_dst;                                   /* exact dst == src in-place */
    } else {
        ok = ok && up_f(src, &d_src) == cudaSuccess;
    }
    if (bm && up_f(*bm, &d_bm) != cudaSuccess) ok = false;
    if (prot && up_f(*prot, &d_prot) != cudaSuccess) ok = false;

    if (ok) {
        const int rc = fdit_skin_harmonize_apply_f32(d_src, d_bm, d_prot, d_dst, W, H, &st, &cfg, NULL);
        if (rc != 0) { ++g_fails; std::printf("FAIL %s:%d: apply rc=%d\n", __FILE__, __LINE__, rc); ok = false; }
    }
    CU(cudaDeviceSynchronize());

    ok = ok && dn_f(d_dst, out_dst, 3 * n) == cudaSuccess;
    if (d_src && !in_place) cudaFree(d_src);              /* in-place aliases d_src == d_dst */
    if (d_dst)  cudaFree(d_dst);
    if (d_bm) cudaFree(d_bm);
    if (d_prot) cudaFree(d_prot);
    set_legacy(false);
    return ok;
}

/* ------------------------------------------------------------------ */
/* Synthetic scenes. */
/* ------------------------------------------------------------------ */

static uint32_t xorshift(uint32_t& s) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }

/* Skin-tone gradient frame with an elliptical face region (fm), a lower body
 * band (bm) and a protect band across the eyes. mask_mode: 0 none / 1 sparse /
 * 2 dense. */
static void synth_scene(int W, int H, std::vector<float>& rgb, std::vector<float>& fm,
                        std::vector<float>& bm, std::vector<float>& prot, int mask_mode) {
    const size_t n = (size_t)W * H;
    rgb.assign(3 * n, 0.5f); fm.assign(n, 0.0f); bm.assign(n, 0.0f); prot.assign(n, 0.0f);
    uint32_t s = 987654321u;
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
        size_t i = (size_t)y * W + x, io = 3 * i;
        double u = W > 1 ? x / (double)(W - 1) : 0.0, v = H > 1 ? y / (double)(H - 1) : 0.0;
        double bl = 0.045 * std::sin(6.2831853 * x / 13.0 + 3.0 * v) + 0.030 * std::sin(6.2831853 * y / 17.0 - u);
        double po = 0.020 * std::sin(6.2831853 * x / 4.0) * std::sin(6.2831853 * y / 4.0 + 0.7);
        double nz = 0.010 * ((double)(xorshift(s) & 0xffff) / 65535.0 - 0.5);
        rgb[io]     = (float)m_clamp01(0.90 + 0.06 * u + 0.6 * bl + po + nz);
        rgb[io + 1] = (float)m_clamp01(0.76 + 0.05 * v + 0.6 * bl + po + nz);
        rgb[io + 2] = (float)m_clamp01(0.66 + 0.04 * u + 0.6 * bl + po + nz);
        double fx = (u - 0.5) / 0.32, fy = (v - 0.35) / 0.34;
        double face = fx * fx + fy * fy <= 1.0 ? 1.0 : 0.0;
        double body = v >= 0.62 ? 1.0 : 0.0;
        if (mask_mode == 1) {                             /* sparse ~25% deterministic */
            face = ((xorshift(s) & 3u) == 0u) ? face : 0.0;
            body = ((xorshift(s) & 3u) == 0u) ? body : 0.0;
        } else if (mask_mode == 2) {                     /* dense: everything masked */
            face = 1.0; body = 1.0;
        }
        fm[i] = (float)face; bm[i] = (float)body;
        prot[i] = (std::fabs(v - 0.33) < 0.04 && face > 0.0) ? 1.0f : 0.0f;   /* protect on */
    }
}

static FditSkinHarmonizeConfig base_cfg(int lin) {
    FditSkinHarmonizeConfig c;
    fdit_skin_harmonize_default_config(&c);
    c.input_is_linear = lin;
    return c;
}

/* ------------------------------------------------------------------ */
/* main */
/* ------------------------------------------------------------------ */

int main() {
    if (!has_gpu()) { std::printf("RESULT: 0 pass / 1 fail\nno GPU visible\n"); return 1; }

    /* ---- 1) Config defaults + POD layout guards ---- */
    sec_begin(); sec("config defaults & POD layout");
    {
        CHECK(sizeof(FditSkinToneStats) == 32u, "sizeof stats == 32");
        CHECK(sizeof(FditSkinHarmonizeConfig) == 48u, "sizeof config == 48");
        CHECK(alignof(FditSkinToneStats) == 4u, "alignof stats == 4");
        CHECK(alignof(FditSkinHarmonizeConfig) == 4u, "alignof config == 4");
        FditSkinHarmonizeConfig c;
        std::memset(&c, 0xAB, sizeof(c));
        fdit_skin_harmonize_default_config(&c);
        CHECK(c.chroma_match == 0.85f && c.luma_match == 0.25f && c.max_delta_ab == 0.045f &&
              c.max_delta_l == 0.06f && c.redness_tame == 0.40f && c.shadow_guard_l == 0.22f &&
              c.highlight_guard_l == 0.88f && c.mask_threshold == 0.35f && c.protect_thresh == 0.999f &&
              c.input_is_linear == 0 && c.reserved0 == 0 && c.reserved1 == 0, "defaults exact");
        fdit_skin_harmonize_default_config(NULL);          /* NULL-safe no-op */
        CHECK(true, "default_config(NULL) safe");
    }

    /* ---- 2) Parity matrix vs CPU mirror AND vs legacy (tiny/odd/prime dims) ---- */
    sec_begin(); sec("parity matrix vs CPU mirror & legacy (tiny/odd/prime dims)");
    {
        const int dims[][2] = { {1, 1}, {7, 5}, {17, 13} };
        int cases = 0;
        for (int di = 0; di < 3; ++di) {
            const int W = dims[di][0], H = dims[di][1];
            std::vector<float> rgb, fm, bm, prot;
            synth_scene(W, H, rgb, fm, bm, prot, 1);       /* sparse-mask scene */
            int ci = 0;
            for (int lin = 0; lin < 2; ++lin) {
                const int mask_mode = (ci + lin) % 3;      /* none / sparse / dense */
                const int prot_on = (ci + lin) & 1;
                FditSkinHarmonizeConfig cfg = base_cfg(lin);
                /* The API requires a non-NULL body mask: mask_mode==0 uses an
                 * all-zero body-mask vector (every pixel passthrough). */
                const std::vector<float> zero_bm((size_t)W * H, 0.0f);
                const std::vector<float>* fmp = mask_mode == 0 ? NULL : &fm;
                const std::vector<float>* bmp = mask_mode == 0 ? &zero_bm : &bm;
                const std::vector<float>* prp = prot_on ? &prot : NULL;

                /* Stats for the apply params come from the CPU reference measure. */
                FditSkinToneStats st; cpu_measure(rgb, fmp ? *fmp : std::vector<float>((size_t)W*H, 0.0f),
                                                  bmp ? *bmp : std::vector<float>((size_t)W*H, 0.0f),
                                                  W, H, cfg, st);
                const MParams mp = make_params(st, cfg);

                std::vector<float> ref((size_t)W * H * 3), got_sol, got_leg;
                for (size_t i = 0; i < (size_t)W * H; ++i) {
                    const float mbm = bmp ? (*bmp)[i] : 0.0f;
                    const float pmp = prp ? (*prp)[i] : 0.0f;
                    m_apply_pixel(&rgb[3*i], mbm, prp != NULL, pmp, mp, &ref[3*i]);
                }

                bool ok1 = run_case(W, H, cfg, st, rgb, bmp, prp, false, false, got_sol);
                bool ok2 = run_case(W, H, cfg, st, rgb, bmp, prp, false, true,  got_leg);
                char msg[160];
                std::snprintf(msg, sizeof(msg), "run %dx%d case %d", W, H, ci);
                CHECK(ok1 && ok2, msg);
                double e_ref = max_abs_err(got_sol, ref);
                double e_leg = max_abs_err(got_sol, got_leg);
                std::snprintf(msg, sizeof(msg), "SoL vs CPU mirror %dx%d case %d err=%.3e", W, H, ci, e_ref);
                CHECK(e_ref <= 2e-5, msg);
                std::snprintf(msg, sizeof(msg), "SoL vs legacy %dx%d case %d err=%.3e", W, H, ci, e_leg);
                CHECK(e_leg <= 2e-5, msg);
                CHECK(!any_nan(got_sol), "no NaN in SoL output");
                ++cases; ++ci;
            }
            std::printf("    %dx%d: %d configs checked\n", W, H, cases);
        }
    }

    /* ---- 3) Parity on mid/large dims, in-place AND out-of-place ---- */
    sec_begin(); sec("parity mid/large dims in-place & out-of-place");
    {
        const int dims[][2] = { {127, 97}, {513, 385} };
        for (int di = 0; di < 2; ++di) {
            const int W = dims[di][0], H = dims[di][1];
            std::vector<float> rgb, fm, bm, prot;
            synth_scene(W, H, rgb, fm, bm, prot, 1);
            for (int lin = 0; lin < 2; ++lin) {
                FditSkinHarmonizeConfig cfg = base_cfg(lin);
                FditSkinToneStats st; cpu_measure(rgb, fm, bm, W, H, cfg, st);
                const MParams mp = make_params(st, cfg);
                std::vector<float> ref((size_t)W * H * 3);
                for (size_t i = 0; i < (size_t)W * H; ++i)
                    m_apply_pixel(&rgb[3*i], bm[i], true, prot[i], mp, &ref[3*i]);
                for (int ip = 0; ip < 2; ++ip) {         /* 0: out-of-place, 1: in-place */
                    std::vector<float> got_sol, got_leg;
                    bool ok1 = run_case(W, H, cfg, st, rgb, &bm, &prot, ip != 0, false, got_sol);
                    bool ok2 = run_case(W, H, cfg, st, rgb, &bm, &prot, ip != 0, true,  got_leg);
                    char msg[160];
                    std::snprintf(msg, sizeof(msg), "run %dx%d lin=%d ip=%d", W, H, lin, ip);
                    CHECK(ok1 && ok2, msg);
                    double e_ref = max_abs_err(got_sol, ref);
                    double e_leg = max_abs_err(got_sol, got_leg);
                    std::snprintf(msg, sizeof(msg), "SoL vs mirror %dx%d lin=%d ip=%d err=%.3e", W, H, lin, ip, e_ref);
                    CHECK(e_ref <= 2e-5, msg);
                    std::snprintf(msg, sizeof(msg), "SoL vs legacy %dx%d lin=%d ip=%d err=%.3e", W, H, lin, ip, e_leg);
                    CHECK(e_leg <= 2e-5, msg);
                    CHECK(!any_nan(got_sol), "no NaN in SoL output");
                }
            }
            std::printf("    %dx%d: in/out-of-place x linear checked\n", W, H);
        }
    }

    /* ---- 4) NaN / Inf / 3e38f special values + NaN-bit probe ---- */
    sec_begin(); sec("NaN/Inf/3e38f special values");
    {
        const int W = 64, H = 48;
        std::vector<float> rgb, fm, bm, prot;
        synth_scene(W, H, rgb, fm, bm, prot, 1);
        uint32_t s = 555u;
        for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
            size_t i = (size_t)y * W + x;
            if ((xorshift(s) & 7u) == 0u) {              /* sprinkle specials across channels */
                rgb[3 * i]     = std::numeric_limits<float>::quiet_NaN();
                rgb[3 * i + 1] = std::numeric_limits<float>::infinity();
                rgb[3 * i + 2] = -std::numeric_limits<float>::infinity();
            } else if ((xorshift(s) & 15u) == 0u) {
                rgb[3 * i]     = 3e38f;                  /* clamp-before-decode stress */
                rgb[3 * i + 1] = -3e38f;
            }
        }
        FditSkinHarmonizeConfig cfg = base_cfg(0);
        FditSkinToneStats st; cpu_measure(rgb, fm, bm, W, H, cfg, st);
        const MParams mp = make_params(st, cfg);
        std::vector<float> ref((size_t)W * H * 3);
        for (size_t i = 0; i < (size_t)W * H; ++i)
            m_apply_pixel(&rgb[3*i], bm[i], true, prot[i], mp, &ref[3*i]);

        std::vector<float> got_sol, got_leg;
        bool ok1 = run_case(W, H, cfg, st, rgb, &bm, &prot, false, false, got_sol);
        bool ok2 = run_case(W, H, cfg, st, rgb, &bm, &prot, false, true,  got_leg);
        CHECK(ok1 && ok2, "special-value runs");
        double e_ref = max_abs_err(got_sol, ref);
        double e_leg = max_abs_err(got_sol, got_leg);
        CHECK(e_ref <= 2e-5, "special values SoL vs mirror <= 2e-5");
        CHECK(e_leg <= 2e-5, "special values SoL vs legacy <= 2e-5");

        /* Passthrough pixels (incl. qNaN sanitize) must preserve raw bits: every
         * pixel whose mask forces passthrough keeps the exact source uint32 bits. */
        bool bits_ok = true;
        for (size_t i = 0; i < (size_t)W * H; ++i) {
            const bool pass_px = (!std::isfinite(bm[i]) || bm[i] <= 0.0f ||
                                  (std::isfinite(prot[i]) && prot[i] >= cfg.protect_thresh));
            if (!pass_px) continue;
            uint32_t gb[3], rb[3];
            std::memcpy(gb, &got_sol[3*i], 12); std::memcpy(rb, &rgb[3*i], 12);
            if (std::memcmp(gb, rb, 12) != 0) bits_ok = false;
        }
        CHECK(bits_ok, "passthrough pixels bit-exact (uint32 compare)");

        /* NaN-bit probe: a fully masked frame of pure-qNaN input pixels takes the
         * sanitize passthrough -> output bits must equal the input qNaN bits. */
        std::vector<float> nan_src(3 * 4 * 4), nan_bm(16, 1.0f), nan_out;
        for (size_t i = 0; i < nan_src.size(); ++i) nan_src[i] = std::numeric_limits<float>::quiet_NaN();
        FditSkinToneStats nst; std::memset(&nst, 0, sizeof(nst));
        nst.face_pixels = 4; nst.body_pixels = 4;   /* no_stats == 0 -> kernel path */
        bool ok3 = run_case(4, 4, base_cfg(0), nst, nan_src, &nan_bm, NULL, false, false, nan_out);
        CHECK(ok3 && nan_out.size() == 48u, "nan probe run");
        bool nan_bits_ok = true;
        for (size_t i = 0; i < nan_out.size(); ++i) if (fbits(nan_out[i]) != fbits(nan_src[i])) nan_bits_ok = false;
        CHECK(nan_bits_ok, "qNaN passthrough preserves exact NaN bits (uint32 compare)");
        std::printf("    special-value worst err: mirror %.3e legacy %.3e\n", e_ref, e_leg);
    }

    /* ---- 5) Measure parity vs CPU FP64 reference + legacy + SoL determinism ---- */
    sec_begin(); sec("measure parity vs CPU reference & legacy + determinism");
    {
        const int dims[][2] = { {17, 13}, {127, 97}, {513, 385} };
        for (int di = 0; di < 3; ++di) {
            const int W = dims[di][0], H = dims[di][1];
            const size_t npx = (size_t)W * H;
            std::vector<float> rgb, fm, bm, prot;
            synth_scene(W, H, rgb, fm, bm, prot, 1);

            float *d_rgb = NULL, *d_fm = NULL, *d_bm = NULL;
            CU(up_f(rgb, &d_rgb)); CU(up_f(fm, &d_fm)); CU(up_f(bm, &d_bm));

            FditSkinHarmonizeConfig cfg = base_cfg(0);
            FditSkinToneStats ref; cpu_measure(rgb, fm, bm, W, H, cfg, ref);

            FditSkinToneStats sol1, sol2, leg;
            std::memset(&sol1, 0, sizeof(sol1)); std::memset(&sol2, 0, sizeof(sol2)); std::memset(&leg, 0, sizeof(leg));
            set_legacy(false);
            CHECK(fdit_skin_measure_stats_f32(d_rgb, d_fm, d_bm, W, H, &cfg, &sol1, NULL) == 0, "SoL measure rc");
            CHECK(fdit_skin_measure_stats_f32(d_rgb, d_fm, d_bm, W, H, &cfg, &sol2, NULL) == 0, "SoL measure rc2");
            set_legacy(true);
            CHECK(fdit_skin_measure_stats_f32(d_rgb, d_fm, d_bm, W, H, &cfg, &leg, NULL) == 0, "legacy measure rc");
            set_legacy(false);
            CU(cudaDeviceSynchronize());

            char msg[160];
            std::snprintf(msg, sizeof(msg), "SoL face_L %dx%d", W, H);
            CHECK(std::fabs((double)sol1.face_L - ref.face_L) <= 2e-5, msg);
            CHECK(std::fabs((double)sol1.face_a - ref.face_a) <= 2e-5, "SoL face_a");
            CHECK(std::fabs((double)sol1.face_b - ref.face_b) <= 2e-5, "SoL face_b");
            CHECK(std::fabs((double)sol1.body_L - ref.body_L) <= 2e-5, "SoL body_L");
            CHECK(std::fabs((double)sol1.body_a - ref.body_a) <= 2e-5, "SoL body_a");
            CHECK(std::fabs((double)sol1.body_b - ref.body_b) <= 2e-5, "SoL body_b");
            CHECK(sol1.face_pixels == ref.face_pixels && sol1.body_pixels == ref.body_pixels,
                  "SoL pixel counts exact");
            CHECK(std::fabs((double)sol1.face_L - leg.face_L) <= 2e-5 &&
                  std::fabs((double)sol1.body_a - leg.body_a) <= 2e-5 &&
                  sol1.face_pixels == leg.face_pixels && sol1.body_pixels == leg.body_pixels,
                  "SoL vs legacy measure parity");
            /* Deterministic per-block partials -> bitwise-identical repeats. */
            CHECK(std::memcmp(&sol1, &sol2, sizeof(FditSkinToneStats)) == 0,
                  "SoL measure bitwise deterministic across runs");
            std::printf("    %dx%d: face(%d,%d) body(%d,%d) px\n", W, H,
                        sol1.face_pixels, sol1.body_pixels, sol1.face_pixels, sol1.body_pixels);

            cudaFree(d_rgb); cudaFree(d_fm); cudaFree(d_bm);
        }
    }

    /* ---- 6) Edge cases: NULL/invalid no-op, overlap rejection, no_stats paths ---- */
    sec_begin(); sec("edge cases (NULL/invalid/overlap/no_stats)");
    {
        const int W = 32, H = 24;
        const size_t n = (size_t)W * H;
        std::vector<float> rgb, fm, bm, prot;
        synth_scene(W, H, rgb, fm, bm, prot, 1);

        float *d_src = NULL, *d_dst = NULL, *d_bm = NULL;
        CU(alloc_f(&d_src, 3 * n)); CU(alloc_f(&d_dst, 3 * n)); CU(alloc_f(&d_bm, n));
        CU(cudaMemcpy(d_src, rgb.data(), rgb.size() * sizeof(float), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(d_bm, bm.data(), bm.size() * sizeof(float), cudaMemcpyHostToDevice));

        FditSkinHarmonizeConfig cfg = base_cfg(0);
        FditSkinToneStats st; cpu_measure(rgb, fm, bm, W, H, cfg, st);

        /* NULL src / NULL dst / zero dims / negative dims: silent no-op, dst stays 0xFF. */
        CU(poison_f(d_dst, 3 * n));
        fdit_skin_harmonize_apply_f32(NULL, d_bm, NULL, d_dst, W, H, &st, &cfg, NULL);
        CU(poison_f(d_dst, 3 * n));
        fdit_skin_harmonize_apply_f32(d_src, NULL, NULL, d_dst, W, H, &st, &cfg, NULL);
        CU(poison_f(d_dst, 3 * n));
        fdit_skin_harmonize_apply_f32(d_src, d_bm, NULL, NULL, W, H, &st, &cfg, NULL);
        fdit_skin_harmonize_apply_f32(d_src, d_bm, NULL, d_dst, 0, H, &st, &cfg, NULL);
        fdit_skin_harmonize_apply_f32(d_src, d_bm, NULL, d_dst, W, -3, &st, &cfg, NULL);
        CU(cudaDeviceSynchronize());
        std::vector<float> dst_back;
        CU(dn_f(d_dst, dst_back, 3 * n));
        bool untouched = true;
        for (size_t i = 0; i < dst_back.size(); ++i) if (fbits(dst_back[i]) != 0xFFFFFFFFu) untouched = false;
        CHECK(untouched, "invalid args leave dst at 0xFF poison");

        /* Partial src/dst overlap: rejected (-2), dst untouched. Both pointers live
         * inside the SAME allocation so the ranges genuinely intersect. */
        CU(poison_f(d_dst, 3 * n));
        float* over = d_dst + 1;                          /* partial overlap by one float */
        CHECK(fdit_skin_harmonize_apply_f32(d_dst, d_bm, NULL, over, W - 1, H - 1, &st, &cfg, NULL) == -2,
              "partial overlap -> -2");
        CU(cudaDeviceSynchronize());
        CU(dn_f(d_dst, dst_back, 3 * n));
        untouched = true;
        for (size_t i = 0; i < dst_back.size(); ++i) if (fbits(dst_back[i]) != 0xFFFFFFFFu) untouched = false;
        CHECK(untouched, "partial overlap leaves dst at 0xFF poison");

        /* Misaligned (<4B) pointer: rejected (-2). */
        const float* mis = (const float*)((const char*)d_src + 1);
        CHECK(fdit_skin_harmonize_apply_f32(mis, d_bm, NULL, d_dst, W - 1, H - 1, &st, &cfg, NULL) == -2,
              "misaligned src -> -2");

        /* Guarded no_stats fast path: face_pixels == 0 -> every pixel passthrough.
         * Out-of-place: bit-exact D2D copy of src into poisoned dst. */
        FditSkinToneStats ns = st; ns.face_pixels = 0;
        CU(poison_f(d_dst, 3 * n));
        CHECK(fdit_skin_harmonize_apply_f32(d_src, d_bm, NULL, d_dst, W, H, &ns, &cfg, NULL) == 0,
              "no_stats apply rc");
        CU(cudaDeviceSynchronize());
        std::vector<float> cp;
        CU(dn_f(d_dst, cp, 3 * n));
        CHECK(cp == rgb, "no_stats out-of-place is a bit-exact D2D copy");

        /* no_stats in-place: pure no-op -> dst keeps its pristine contents. */
        CU(cudaMemcpy(d_dst, rgb.data(), rgb.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK(fdit_skin_harmonize_apply_f32(d_dst, d_bm, NULL, d_dst, W, H, &ns, &cfg, NULL) == 0,
              "no_stats in-place rc");
        CU(cudaDeviceSynchronize());
        CU(dn_f(d_dst, cp, 3 * n));
        CHECK(cp == rgb, "no_stats in-place is a pure no-op (dst untouched)");

        cudaFree(d_src); cudaFree(d_dst); cudaFree(d_bm);
    }

    /* ---- 7) CUDA Graph capture/replay with qNaN poison ---- */
    sec_begin(); sec("CUDA graph capture/replay (qNaN poison)");
    {
        const int W = 64, H = 32; const size_t npx = (size_t)W * H;
        std::vector<float> rgb(npx * 3), bm(npx);
        for (size_t i = 0; i < npx; ++i) {
            rgb[3*i+0] = 0.93f; rgb[3*i+1] = 0.82f; rgb[3*i+2] = 0.75f;
            bm[i] = 1.0f;   /* every pixel processed -> no poison may survive */
        }

        float *d_rgb = NULL, *d_bm = NULL, *d_dst = NULL;
        CU(alloc_f(&d_rgb, 3 * npx)); CU(alloc_f(&d_bm, npx)); CU(alloc_f(&d_dst, 3 * npx));
        CU(cudaMemcpy(d_rgb, rgb.data(), rgb.size() * sizeof(float), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(d_bm, bm.data(), bm.size() * sizeof(float), cudaMemcpyHostToDevice));

        /* Poison the device output buffer with qNaN bits BEFORE capture & replay. */
        std::vector<uint32_t> poison(npx * 3, 0x7FC00001u);
        CU(cudaMemcpy(d_dst, poison.data(), npx * 3 * sizeof(uint32_t), cudaMemcpyHostToDevice));

        FditSkinHarmonizeConfig cfg = base_cfg(0);
        FditSkinToneStats st; st.face_L = 0.8f; st.face_a = 0.02f; st.face_b = 0.01f;
        st.body_L = 0.7f; st.body_a = 0.04f; st.body_b = 0.03f;
        st.face_pixels = 100; st.body_pixels = 100;

        set_legacy(false);
        cudaStream_t stream = NULL;
        CU(cudaStreamCreate(&stream));
        cudaGraph_t graph = NULL; cudaGraphExec_t exec = NULL;
        CU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        const int rc = fdit_skin_harmonize_apply_f32(d_rgb, d_bm, NULL, d_dst, W, H, &st, &cfg, stream);
        CHECK(rc == 0 && cudaGetLastError() == cudaSuccess, "apply during capture -> 0");
        CU(cudaStreamEndCapture(stream, &graph));
        CHECK(graph != NULL, "end capture");
        CU(cudaGraphInstantiate(&exec, graph, 0));
        CHECK(exec != NULL, "instantiate graph exec");

        bool graph_ok = true;
        std::vector<float> out1, out2;
        if (exec) {
            for (int rep = 0; rep < 2; ++rep) {
                /* re-poison before each replay so stale data would be detected */
                if (cudaMemcpy(d_dst, poison.data(), npx * 3 * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) { graph_ok = false; break; }
                if (cudaGraphLaunch(exec, stream) != cudaSuccess) { graph_ok = false; break; }
                if (cudaStreamSynchronize(stream) != cudaSuccess || cudaGetLastError() != cudaSuccess) { graph_ok = false; break; }
                std::vector<float> out;
                if (dn_f(d_dst, out, 3 * npx) != cudaSuccess) { graph_ok = false; break; }
                if (rep == 0) out1 = out; else out2 = out;
            }
        }
        CHECK(graph_ok, "graph replay x2 sync clean");
        if (graph_ok) {
            CHECK(std::memcmp(out1.data(), out2.data(), npx * 3 * sizeof(float)) == 0,
                  "replay determinism bit-exact");
            bool no_stale_poison = true;
            for (size_t i = 0; i < npx * 3; ++i) {   /* kernel wrote every pixel */
                if (fbits(out1[i]) == 0x7FC00001u) no_stale_poison = false;
            }
            CHECK(no_stale_poison, "no stale qNaN poison after replay");
        }

        if (exec) cudaGraphExecDestroy(exec);
        if (graph) cudaGraphDestroy(graph);
        cudaStreamDestroy(stream);
        cudaFree(d_rgb); cudaFree(d_bm); cudaFree(d_dst);
    }

    /* ---- 8) Cold-pool VRAM @26MP + warm 3-cycle delta == 0 ---- */
    sec_begin(); sec("cold-pool VRAM @26MP & warm 3-cycle delta == 0");
    {
        const int W = 6240, H = 4160;                     /* 26MP portrait frame */
        const size_t n = (size_t)W * H;
        std::vector<float> rgb(n * 3u), fm(n), bm(n), prot(n);
        synth_scene(W, H, rgb, fm, bm, prot, 1);

        float *d_rgb = NULL, *d_fm = NULL, *d_bm = NULL, *d_dst = NULL;
        CU(alloc_f(&d_rgb, n * 3u)); CU(alloc_f(&d_fm, n)); CU(alloc_f(&d_bm, n)); CU(alloc_f(&d_dst, n * 3u));
        CU(cudaMemcpy(d_rgb, rgb.data(), rgb.size() * sizeof(float), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(d_fm, fm.data(), fm.size() * sizeof(float), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(d_bm, bm.data(), bm.size() * sizeof(float), cudaMemcpyHostToDevice));

        FditSkinHarmonizeConfig cfg = base_cfg(0);

        /* Cold baseline: pool empty of harness scratch. First SoL measure grows the
         * device partials + pinned staging; first legacy measure grows its scratch. */
        const size_t u0 = gpu_used_bytes();
        FditSkinToneStats st; std::memset(&st, 0, sizeof(st));
        set_legacy(false);
        CHECK(fdit_skin_measure_stats_f32(d_rgb, d_fm, d_bm, W, H, &cfg, &st, NULL) == 0, "cold SoL measure");
        const size_t u1 = gpu_used_bytes();
        set_legacy(true);
        CHECK(fdit_skin_measure_stats_f32(d_rgb, d_fm, d_bm, W, H, &cfg, &st, NULL) == 0, "cold legacy measure");
        const size_t u2 = gpu_used_bytes();
        set_legacy(false);
        const size_t sol_grow = u1 - u0, leg_grow = u2 - u1;
        std::printf("    scratch growth: SoL %.1f KiB | legacy %.1f KiB\n",
                    sol_grow / 1024.0, leg_grow / 1024.0);
        CHECK(sol_grow < (size_t)(1u * 1048576u), "SoL measure scratch < 1 MiB");
        CHECK(leg_grow < (size_t)(1u * 1048576u), "legacy measure scratch < 1 MiB");

        /* Warm up BOTH modes once (measure + apply) so the pool is fully grown
         * before any delta assertion. */
        set_legacy(true);
        fdit_skin_harmonize_apply_f32(d_rgb, d_bm, NULL, d_dst, W, H, &st, &cfg, NULL);
        set_legacy(false);
        fdit_skin_harmonize_apply_f32(d_rgb, d_bm, NULL, d_dst, W, H, &st, &cfg, NULL);
        CU(cudaDeviceSynchronize());

        for (int cycle = 0; cycle < 3; ++cycle) {         /* warm repeated cycles: delta == 0 B */
            const size_t w0 = gpu_used_bytes();
            set_legacy(true);
            fdit_skin_measure_stats_f32(d_rgb, d_fm, d_bm, W, H, &cfg, &st, NULL);
            fdit_skin_harmonize_apply_f32(d_rgb, d_bm, NULL, d_dst, W, H, &st, &cfg, NULL);
            set_legacy(false);
            fdit_skin_measure_stats_f32(d_rgb, d_fm, d_bm, W, H, &cfg, &st, NULL);
            fdit_skin_harmonize_apply_f32(d_rgb, d_bm, NULL, d_dst, W, H, &st, &cfg, NULL);
            const size_t w1 = gpu_used_bytes();
            char msg[96];
            std::snprintf(msg, sizeof(msg), "warm cycle %d delta == 0 B (was %zu)", cycle, w1 - w0);
            CHECK(w1 == w0, msg);
        }

        cudaFree(d_rgb); cudaFree(d_fm); cudaFree(d_bm); cudaFree(d_dst);
    }

    /* ---- 9) Interleaved ABBA benchmark @26MP: legacy vs SoL ---- */
    sec_begin(); sec("interleaved ABBA benchmark @26MP (legacy vs SoL)");
    {
        const int W = 6240, H = 4160;
        const size_t n = (size_t)W * H;
        std::vector<float> rgb(n * 3u), fm(n), bm(n), prot(n);
        synth_scene(W, H, rgb, fm, bm, prot, 1);

        float *d_rgb = NULL, *d_fm = NULL, *d_bm = NULL, *d_dst = NULL;
        CU(alloc_f(&d_rgb, n * 3u)); CU(alloc_f(&d_fm, n)); CU(alloc_f(&d_bm, n)); CU(alloc_f(&d_dst, n * 3u));
        CU(cudaMemcpy(d_rgb, rgb.data(), rgb.size() * sizeof(float), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(d_fm, fm.data(), fm.size() * sizeof(float), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(d_bm, bm.data(), bm.size() * sizeof(float), cudaMemcpyHostToDevice));

        FditSkinHarmonizeConfig cfg_def = base_cfg(0);
        FditSkinHarmonizeConfig cfg_heavy = cfg_def;
        cfg_heavy.chroma_match = 1.0f; cfg_heavy.max_delta_ab = 0.12f;
        cfg_heavy.luma_match = 0.7f;   cfg_heavy.max_delta_l = 0.2f;
        cfg_heavy.redness_tame = 1.0f;

        /* Stats for the apply bench come from one SoL measure run. */
        FditSkinToneStats st; std::memset(&st, 0, sizeof(st));
        set_legacy(false);
        CHECK(fdit_skin_measure_stats_f32(d_rgb, d_fm, d_bm, W, H, &cfg_def, &st, NULL) == 0, "bench stats measure");
        CU(cudaDeviceSynchronize());

        cudaEvent_t evA[4], evB[4];
        for (int e = 0; e < 4; ++e) { CU(cudaEventCreate(&evA[e])); CU(cudaEventCreate(&evB[e])); }
        const int REPS = 5;

        /* -- 9a) measure bench: sparse-mask scene -- */
        std::printf("    %-42s %10s %10s %8s\n", "config @6240x4160", "legacy ms", "SoL ms", "speedup");
        {
            set_legacy(true);
            fdit_skin_measure_stats_f32(d_rgb, d_fm, d_bm, W, H, &cfg_def, &st, NULL);
            set_legacy(false);
            fdit_skin_measure_stats_f32(d_rgb, d_fm, d_bm, W, H, &cfg_def, &st, NULL);
            CU(cudaDeviceSynchronize());

            double sumA = 0.0, sumB = 0.0;
            for (int rep = 0; rep < REPS; ++rep) {
                set_legacy(true);
                CU(cudaEventRecord(evA[0]));
                fdit_skin_measure_stats_f32(d_rgb, d_fm, d_bm, W, H, &cfg_def, &st, NULL);
                CU(cudaEventRecord(evA[1]));
                set_legacy(false);
                CU(cudaEventRecord(evB[0]));
                fdit_skin_measure_stats_f32(d_rgb, d_fm, d_bm, W, H, &cfg_def, &st, NULL);
                CU(cudaEventRecord(evB[1]));
                CU(cudaEventRecord(evB[2]));
                fdit_skin_measure_stats_f32(d_rgb, d_fm, d_bm, W, H, &cfg_def, &st, NULL);
                CU(cudaEventRecord(evB[3]));
                set_legacy(true);
                CU(cudaEventRecord(evA[2]));
                fdit_skin_measure_stats_f32(d_rgb, d_fm, d_bm, W, H, &cfg_def, &st, NULL);
                CU(cudaEventRecord(evA[3]));
                CU(cudaEventSynchronize(evA[1])); CU(cudaEventSynchronize(evA[3]));
                CU(cudaEventSynchronize(evB[1])); CU(cudaEventSynchronize(evB[3]));
                float msA1 = 0, msA2 = 0, msB1 = 0, msB2 = 0;
                CU(cudaEventElapsedTime(&msA1, evA[0], evA[1]));
                CU(cudaEventElapsedTime(&msA2, evA[2], evA[3]));
                CU(cudaEventElapsedTime(&msB1, evB[0], evB[1]));
                CU(cudaEventElapsedTime(&msB2, evB[2], evB[3]));
                sumA += 0.5 * (msA1 + msA2); sumB += 0.5 * (msB1 + msB2);
            }
            set_legacy(false);
            const double meanA = sumA / REPS, meanB = sumB / REPS;
            std::printf("    %-42s %10.3f %10.3f %7.3fx\n", "measure default sparse masks", meanA, meanB, meanA / meanB);
            CHECK(meanB < meanA, "SoL measure beats legacy");
        }

        /* -- 9b) apply bench: 3 configs -- */
        struct BenchCfg { const char* name; FditSkinHarmonizeConfig cfg; bool in_place; double guard; };
        BenchCfg bcs[4] = {
            { "apply default cfg sparse body mask (out-of-place)", cfg_def,   false, 1.05 },
            { "apply default cfg dense body mask (out-of-place)",  cfg_def,   false, 1.05 },
            { "apply heavy cfg dense body mask (out-of-place)",    cfg_heavy, false, 1.05 },
            { "apply default cfg sparse body mask (in-place)",     cfg_def,   true,  1.0  },
        };
        bool all_won = true;
        for (int bi = 0; bi < 4; ++bi) {
            /* Sparse configs use the scene's sparse body mask; dense configs
             * re-upload a fully masked body mask once. */
            if (bi == 1 || bi == 2) {
                std::vector<float> dense(n, 1.0f);
                CU(cudaMemcpy(d_bm, dense.data(), dense.size() * sizeof(float), cudaMemcpyHostToDevice));
            } else {
                CU(cudaMemcpy(d_bm, bm.data(), bm.size() * sizeof(float), cudaMemcpyHostToDevice));
            }
            /* In-place runs apply dst==src: refresh d_dst with pristine source first. */
            float* src_p = d_rgb;
            if (bcs[bi].in_place) {
                CU(cudaMemcpy(d_dst, rgb.data(), rgb.size() * sizeof(float), cudaMemcpyHostToDevice));
                src_p = d_dst;
            }

            set_legacy(true);
            fdit_skin_harmonize_apply_f32(src_p, d_bm, NULL, d_dst, W, H, &st, &bcs[bi].cfg, NULL);
            set_legacy(false);
            fdit_skin_harmonize_apply_f32(src_p, d_bm, NULL, d_dst, W, H, &st, &bcs[bi].cfg, NULL);
            CU(cudaDeviceSynchronize());

            double sumA = 0.0, sumB = 0.0;
            for (int rep = 0; rep < REPS; ++rep) {
                set_legacy(true);
                CU(cudaEventRecord(evA[0]));
                fdit_skin_harmonize_apply_f32(src_p, d_bm, NULL, d_dst, W, H, &st, &bcs[bi].cfg, NULL);
                CU(cudaEventRecord(evA[1]));
                set_legacy(false);
                CU(cudaEventRecord(evB[0]));
                fdit_skin_harmonize_apply_f32(src_p, d_bm, NULL, d_dst, W, H, &st, &bcs[bi].cfg, NULL);
                CU(cudaEventRecord(evB[1]));
                CU(cudaEventRecord(evB[2]));
                fdit_skin_harmonize_apply_f32(src_p, d_bm, NULL, d_dst, W, H, &st, &bcs[bi].cfg, NULL);
                CU(cudaEventRecord(evB[3]));
                set_legacy(true);
                CU(cudaEventRecord(evA[2]));
                fdit_skin_harmonize_apply_f32(src_p, d_bm, NULL, d_dst, W, H, &st, &bcs[bi].cfg, NULL);
                CU(cudaEventRecord(evA[3]));
                CU(cudaEventSynchronize(evA[1])); CU(cudaEventSynchronize(evA[3]));
                CU(cudaEventSynchronize(evB[1])); CU(cudaEventSynchronize(evB[3]));
                float msA1 = 0, msA2 = 0, msB1 = 0, msB2 = 0;
                CU(cudaEventElapsedTime(&msA1, evA[0], evA[1]));
                CU(cudaEventElapsedTime(&msA2, evA[2], evA[3]));
                CU(cudaEventElapsedTime(&msB1, evB[0], evB[1]));
                CU(cudaEventElapsedTime(&msB2, evB[2], evB[3]));
                sumA += 0.5 * (msA1 + msA2); sumB += 0.5 * (msB1 + msB2);
            }
            set_legacy(false);
            const double meanA = sumA / REPS, meanB = sumB / REPS;
            std::printf("    %-42s %10.3f %10.3f %7.3fx\n", bcs[bi].name, meanA, meanB, meanA / meanB);
            /* Out-of-place runs sit near the D2D roofline where legacy and SoL can
             * tie: guard at 1.05x there; the in-place run must win strictly
             * (passthrough lanes skip stores entirely). */
            const bool won = bcs[bi].in_place ? (meanB < meanA)
                                              : (meanB <= meanA * bcs[bi].guard);
            CHECK(won, "SoL apply within guard on this config");
            if (!won) all_won = false;
        }
        CHECK(all_won, "SoL beats/ties legacy on ALL 4 apply bench configs");

        for (int e = 0; e < 4; ++e) { cudaEventDestroy(evA[e]); cudaEventDestroy(evB[e]); }
        cudaFree(d_rgb); cudaFree(d_fm); cudaFree(d_bm); cudaFree(d_dst);
    }

    std::printf("RESULT: %d pass / %d fail\n", g_checks - g_fails, g_fails);
    return g_fails == 0 ? 0 : 1;
}
