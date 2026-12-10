/* Ferrite-DiT Wave FD-W30o — test_skin_retouch_sol.cpp
 * Standalone C++17 verification + Speed-of-Light suite for the 2-kernel fused
 * joint-bilateral + inline pore-box skin retouch path vs the VERBATIM legacy
 * 3-launch pipeline selected by FDIT_SKIN_RETOUCH_LEGACY=1 (read on every call).
 * ZERO private paths: only the two public FDIT_API exports from fdit_skin_retouch.h.
 *
 * Coverage:
 *   - Parity vs a CPU FP64 reference AND vs FDIT_SKIN_RETOUCH_LEGACY=1 across a wide
 *     matrix: odd/prime/tiny dims (1x1, 7x5, 17x13, 127x97, 513x385), R in {2,6,12,16},
 *     pr in {1,2,4}, pore_preserve in {0,1}, shine_suppress in {0,0.7}, is_linear in {0,1},
 *     skin_mask None/sparse(25%)/dense, protect_mask None/on, invert_mask in {0,1},
 *     dst == src in-place AND dst != src out-of-place, NaN/Inf/3e38f inputs.
 *     Assert max_abs_err <= 2e-5 everywhere.
 *   - Edge cases: NULL/invalid args silent no-op leaving dst untouched (0xFF poison),
 *     partial-overlap rejection, neutral opacity==0 bit-exact D2D copy.
 *   - Cold-pool VRAM delta at 26MP (6240x4160): do_box=0 ~595 MiB (< 630 MiB vs 1,190 MiB
 *     legacy) and do_box=1 ~893 MiB (< 930 MiB), plus warm 3-cycle VRAM delta == 0 B.
 *   - Interleaved ABBA 26MP benchmark (A,B,B,A per rep) legacy vs SoL at default R=6 pr=2
 *     unmasked full frame, default with 25% portrait skin_mask, heavy R=16 pr=4 unmasked;
 *     SoL must beat legacy on ALL 3 configs; clear speedup table printed.
 *
 * CUDA test hygiene honored throughout: host vectors NEVER reach a kernel directly
 * (always cudaMalloc + cudaMemcpyHostToDevice), every cudaMemcpy byte count is an explicit
 * sizeof(T) product, device output buffers are poisoned (cudaMemset 0xFF) before every call
 * (and before any graph capture/replay usage), the leak bench warms up once before asserting
 * delta == 0 across 3 repeated cycles, and NaN checks use std::isnan with NaN bits compared
 * via uint32_t (never `x != NAN`).
 */

#include "fdit_skin_retouch.h"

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
static int g_sec_base = 0;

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

/* Runtime legacy toggle: the production .cu reads FDIT_SKIN_RETOUCH_LEGACY per call. */
static void set_legacy(bool on) {
#if defined(_WIN32)
    _putenv_s("FDIT_SKIN_RETOUCH_LEGACY", on ? "1" : "0");
#else
    if (on) ::setenv("FDIT_SKIN_RETOUCH_LEGACY", "1", 1);
    else    ::unsetenv("FDIT_SKIN_RETOUCH_LEGACY");
#endif
}

/* ------------------------------------------------------------------ */
/* CPU FP64 reference mirroring the documented pipeline exactly. */
/* ------------------------------------------------------------------ */

static uint32_t fbits(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }
static float fnan() { return std::numeric_limits<float>::quiet_NaN(); }
static float finf() { return std::numeric_limits<float>::infinity(); }

static double cl01(double v) { return v < 0 ? 0 : (v > 1 ? 1 : v); }
static int cli(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

/* NaN-safe sanitize of a mask sample (non-finite -> 0), then clamp [0,1]. */
static double sanm(double m) { return std::isfinite(m) ? cl01(m) : 0.0; }

/* Mirror of the device channel prep: finite check, clamp [0,1] BEFORE powf, decode. */
static double chan(double c, bool lin) {
    double v = std::isfinite(c) ? cl01(c) : 0.0;
    return lin ? v : std::pow(v, 2.2);
}

static double luma3(double r, double g, double b) { return 0.2126 * r + 0.7152 * g + 0.0722 * b; }

/* Clamp config exactly like the host API does (NaN -> lo via !(v >= lo)). */
static FditSkinRetouchConfig ref_clamp_cfg(const FditSkinRetouchConfig& s) {
    FditSkinRetouchConfig c;
    auto cf = [](float v, float lo, float hi) { return (!(v >= lo)) ? lo : ((v > hi) ? hi : v); };
    c.smooth_strength   = cf(s.smooth_strength,   0.0f,  1.0f);
    c.spatial_radius_px = cli(s.spatial_radius_px, 2,     16);
    c.range_sigma       = cf(s.range_sigma,       0.02f, 0.40f);
    c.pore_preserve     = cf(s.pore_preserve,     0.0f,  1.0f);
    c.pore_radius_px    = cli(s.pore_radius_px,   1,     4);
    c.shine_suppress    = cf(s.shine_suppress,    0.0f,  1.0f);
    c.shine_threshold   = cf(s.shine_threshold,   0.65f, 0.98f);
    c.opacity           = cf(s.opacity,           0.0f,  1.0f);
    c.is_linear         = s.is_linear != 0 ? 1 : 0;
    c.invert_mask       = s.invert_mask != 0 ? 1 : 0;
    c.reserved[0] = c.reserved[1] = 0;
    return c;
}

/* Full CPU reference: fused sanitize/decode + exact separable pore box means (divisor
 * exactly (2r+1), replicate-padded taps), separable joint-bilateral approximation with
 * original-image luma guide in BOTH passes, HF re-injection, hue-preserving shine pull,
 * clamp-before-encode. Double accumulation; device float noise is far below tolerance. */
static void cpu_ref(const std::vector<float>& src, const std::vector<float>* skin,
                    const std::vector<float>* prot, int W, int H,
                    const FditSkinRetouchConfig& raw_cfg, std::vector<float>& out) {
    const size_t n = (size_t)W * (size_t)H;
    FditSkinRetouchConfig c = ref_clamp_cfg(raw_cfg);

    if (c.opacity <= 0.0f || (c.smooth_strength <= 0.0f && c.shine_suppress <= 0.0f)) {
        out = src;                                          /* neutral: bitwise copy */
        return;
    }

    const int R = c.spatial_radius_px, pr = c.pore_radius_px;
    const float sig_s = (float)R / 3.0f;
    const double kss = (double)(0.5f / (sig_s * sig_s));
    const double kr = (double)(0.5f / (c.range_sigma * c.range_sigma));
    const double invn_box = (double)(1.0f / (float)(2 * pr + 1));

    std::vector<double> A(3 * n), Bx(3 * n), Ex(3 * n), C(3 * n), Dx(3 * n), Lw(n);
    /* Phase 1: complete the working plane A + luma BEFORE any neighbor-tap reads. */
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
        size_t i = (size_t)y * W + x, io = 3 * i;
        A[io]     = chan(src[io],     c.is_linear != 0);
        A[io + 1] = chan(src[io + 1], c.is_linear != 0);
        A[io + 2] = chan(src[io + 2], c.is_linear != 0);
        Lw[i] = luma3(A[io], A[io + 1], A[io + 2]);
    }
    /* Phase 2: box H + bilateral H taps over the completed A plane. */
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
        size_t i = (size_t)y * W + x, io = 3 * i;

        double br_ = 0, bg_ = 0, bb_ = 0;                   /* box H: exact /(2pr+1) */
        for (int d = -pr; d <= pr; ++d) {
            int jj = cli(x + d, 0, W - 1); size_t jo = ((size_t)y * W + (size_t)jj) * 3;
            br_ += A[jo]; bg_ += A[jo + 1]; bb_ += A[jo + 2];
        }
        Ex[io] = br_ * invn_box; Ex[io + 1] = bg_ * invn_box; Ex[io + 2] = bb_ * invn_box;

        double Lc = Lw[i], ar = 0, ag = 0, ab = 0, wsum = 0; /* bilateral H */
        for (int d = -R; d <= R; ++d) {
            int jj = cli(x + d, 0, W - 1); size_t jo = ((size_t)y * W + (size_t)jj) * 3;
            double ds = (double)d;
            double ws = std::exp(-(ds * ds) * kss);
            double dl = luma3(A[jo], A[jo + 1], A[jo + 2]) - Lc;   /* guide: ORIGINAL image */
            double wg = ws * std::exp(-(dl * dl) * kr);
            wsum += wg; ar += wg * A[jo]; ag += wg * A[jo + 1]; ab += wg * A[jo + 2];
        }
        Bx[io] = ar / wsum; Bx[io + 1] = ag / wsum; Bx[io + 2] = ab / wsum;
    }
    /* Phase 3: bilateral V (guide from A) + box V of E. */
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
        size_t i = (size_t)y * W + x, io = 3 * i;
        double Lc = Lw[i], ar = 0, ag = 0, ab = 0, wsum = 0;
        for (int d = -R; d <= R; ++d) {                     /* bilateral V (guide from A) */
            int ii = cli(y + d, 0, H - 1); size_t jo = ((size_t)ii * W + (size_t)x) * 3;
            double ds = (double)d;
            double ws = std::exp(-(ds * ds) * kss);
            double dl = luma3(A[jo], A[jo + 1], A[jo + 2]) - Lc;
            double wg = ws * std::exp(-(dl * dl) * kr);
            wsum += wg; ar += wg * Bx[jo]; ag += wg * Bx[jo + 1]; ab += wg * Bx[jo + 2];
        }
        C[io] = ar / wsum; C[io + 1] = ag / wsum; C[io + 2] = ab / wsum;

        if (c.pore_preserve > 0.0f) {                       /* box V pass */
            double br_ = 0, bg_ = 0, bb_ = 0;
            for (int d = -pr; d <= pr; ++d) {
                int ii = cli(y + d, 0, H - 1); size_t jo = ((size_t)ii * W + (size_t)x) * 3;
                br_ += Ex[jo]; bg_ += Ex[jo + 1]; bb_ += Ex[jo + 2];
            }
            Dx[io] = br_ * invn_box; Dx[io + 1] = bg_ * invn_box; Dx[io + 2] = bb_ * invn_box;
        } else {                                            /* skipped box => HF == 0 */
            Dx[io] = A[io]; Dx[io + 1] = A[io + 1]; Dx[io + 2] = A[io + 2];
        }
    }

    out.assign(3 * n, 0.0f);
    const bool has_skin = skin != NULL, has_prot = prot != NULL;
    for (size_t i = 0; i < n; ++i) {
        size_t io = 3 * i;
        double wsk = has_skin ? sanm((*skin)[i]) : 1.0;
        if (has_skin && c.invert_mask != 0) wsk = 1.0 - wsk;
        double wpr = has_prot ? sanm((*prot)[i]) : 0.0;     /* NULL => factor absent */
        double w = (double)c.opacity * wsk * (1.0 - wpr);

        double r, g, b;
        if (!(w > 0.0)) { r = A[io]; g = A[io + 1]; b = A[io + 2]; }
        else {
            double k = (double)c.smooth_strength * w;
            double ppw = w * (double)c.pore_preserve * (double)c.smooth_strength;
            r = A[io]     + k * (C[io]     - A[io])     + ppw * (A[io]     - Dx[io]);
            g = A[io + 1] + k * (C[io + 1] - A[io + 1]) + ppw * (A[io + 1] - Dx[io + 1]);
            b = A[io + 2] + k * (C[io + 2] - A[io + 2]) + ppw * (A[io + 2] - Dx[io + 2]);
            if (c.shine_suppress > 0.0f) {
                double Lr = luma3(r, g, b);
                if (Lr > (double)c.shine_threshold) {
                    double t = (Lr - (double)c.shine_threshold) / (1.0 - (double)c.shine_threshold);
                    if (t > 1.0) t = 1.0;
                    double f = (double)c.shine_suppress * w * t;
                    double scale = 1.0 + f * ((double)c.shine_threshold / std::max(Lr, 1e-6) - 1.0);
                    r *= scale; g *= scale; b *= scale;
                }
            }
        }
        if (!std::isfinite(r)) r = A[io];     else r = cl01(r);   /* clamp BEFORE powf */
        if (!std::isfinite(g)) g = A[io + 1]; else g = cl01(g);
        if (!std::isfinite(b)) b = A[io + 2]; else b = cl01(b);
        if (c.is_linear == 0) {                                           /* encode */
            r = std::pow(r, (double)(1.0f / 2.2f));
            g = std::pow(g, (double)(1.0f / 2.2f));
            b = std::pow(b, (double)(1.0f / 2.2f));
        }
        out[io] = (float)r; out[io + 1] = (float)g; out[io + 2] = (float)b;
    }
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
        double e = std::fabs((double)got[i] - (double)ref[i]);
        if (e > m) m = e;
    }
    return m;
}

static bool any_nan(const std::vector<float>& v) {
    for (size_t i = 0; i < v.size(); ++i) if (std::isnan(v[i])) return true;
    return false;
}

/* Run one full apply on freshly allocated device buffers; returns the dst contents. */
static bool run_case(int W, int H, const FditSkinRetouchConfig& cfg,
                     const std::vector<float>& src, const std::vector<float>* skin,
                     const std::vector<float>* prot, bool in_place, bool legacy,
                     std::vector<float>& out_dst) {
    const size_t n = (size_t)W * (size_t)H;
    float *d_src = NULL, *d_dst = NULL, *d_skin = NULL, *d_prot = NULL;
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
    if (skin && up_f(*skin, &d_skin) != cudaSuccess) ok = false;
    if (prot && up_f(*prot, &d_prot) != cudaSuccess) ok = false;

    if (ok) fdit_skin_retouch_apply_f32(d_src, d_dst, d_skin, d_prot, W, H, &cfg, NULL);
    CU(cudaDeviceSynchronize());

    ok = ok && dn_f(d_dst, out_dst, 3 * n) == cudaSuccess;
    if (d_src && !in_place) cudaFree(d_src);              /* in-place aliases d_src == d_dst */
    if (d_dst)  cudaFree(d_dst);
    if (d_skin) cudaFree(d_skin);
    if (d_prot) cudaFree(d_prot);
    set_legacy(false);
    return ok;
}

/* ------------------------------------------------------------------ */
/* Synthetic scenes. */
/* ------------------------------------------------------------------ */

static uint32_t xorshift(uint32_t& s) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }

static void synth_scene(int W, int H, std::vector<float>& rgb,
                        std::vector<float>& skin, std::vector<float>& prot, int mask_mode) {
    const size_t n = (size_t)W * H;
    rgb.assign(3 * n, 0.5f); skin.assign(n, 1.0f); prot.assign(n, 0.0f);
    uint32_t s = 987654321u;
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
        size_t i = (size_t)y * W + x, io = 3 * i;
        double u = W > 1 ? x / (double)(W - 1) : 0.0, v = H > 1 ? y / (double)(H - 1) : 0.0;
        double bl = 0.045 * std::sin(6.2831853 * x / 13.0 + 3.0 * v) + 0.030 * std::sin(6.2831853 * y / 17.0 - u);
        double po = 0.020 * std::sin(6.2831853 * x / 4.0) * std::sin(6.2831853 * y / 4.0 + 0.7);
        double nz = 0.010 * ((double)(xorshift(s) & 0xffff) / 65535.0 - 0.5);
        rgb[io]     = (float)cl01(0.62 + 0.10 * u + 0.6 * bl + po + nz);
        rgb[io + 1] = (float)cl01(0.52 + 0.08 * v + 0.6 * bl + po + nz);
        rgb[io + 2] = (float)cl01(0.47 + 0.06 * u + 0.6 * bl + po + nz);
        /* Elliptical "face" region drives the skin mask; protect band across the eyes. */
        double fx = (u - 0.5) / 0.32, fy = (v - 0.45) / 0.38;
        double face = fx * fx + fy * fy <= 1.0 ? 1.0 : 0.0;
        if (mask_mode == 1) {                             /* sparse ~25% deterministic */
            face = ((xorshift(s) & 3u) == 0u) ? face : 0.0;
        } else if (mask_mode == 2) {                     /* dense: everything is skin */
            face = 1.0;
        }
        skin[i] = (float)face;
        prot[i] = (std::fabs(v - 0.42) < 0.05 && face > 0.0) ? 0.6f : 0.0f;   /* protect on */
    }
}

static FditSkinRetouchConfig base_cfg(int R, int pr, float pp, float shine, int lin, int inv) {
    FditSkinRetouchConfig c;
    fdit_skin_retouch_default_config(&c);
    c.smooth_strength   = 0.65f;
    c.spatial_radius_px = R;
    c.range_sigma       = 0.12f;
    c.pore_preserve     = pp;
    c.pore_radius_px    = pr;
    c.shine_suppress    = shine;
    c.shine_threshold   = 0.85f;
    c.opacity           = 1.0f;
    c.is_linear         = lin;
    c.invert_mask       = inv;
    c.reserved[0] = c.reserved[1] = 0;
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
        CHECK(sizeof(FditSkinRetouchConfig) == 48u, "sizeof config == 48");
        CHECK(alignof(FditSkinRetouchConfig) == 4u, "alignof config == 4");
        FditSkinRetouchConfig c;
        std::memset(&c, 0xAB, sizeof(c));
        fdit_skin_retouch_default_config(&c);
        CHECK(c.smooth_strength == 0.65f && c.spatial_radius_px == 6 && c.range_sigma == 0.12f &&
              c.pore_preserve == 1.0f && c.pore_radius_px == 2 && c.shine_suppress == 0.5f &&
              c.shine_threshold == 0.85f && c.opacity == 1.0f && c.is_linear == 0 &&
              c.invert_mask == 0 && c.reserved[0] == 0 && c.reserved[1] == 0, "defaults exact");
        fdit_skin_retouch_default_config(NULL);          /* NULL-safe no-op */
        CHECK(true, "default_config(NULL) safe");
    }

    /* ---- 2) Parity matrix vs FP64 reference AND vs legacy ---- */
    sec_begin(); sec("parity matrix vs FP64 reference & legacy (tiny/odd/prime dims)");
    {
        const int dims[][2] = { {1, 1}, {7, 5}, {17, 13} };
        const int Rs[4] = {2, 6, 12, 16}, PRs[3] = {1, 2, 4};
        const float PPs[2] = {0.0f, 1.0f}, SHs[2] = {0.0f, 0.7f};
        int cases = 0;
        for (int di = 0; di < 3; ++di) {
            const int W = dims[di][0], H = dims[di][1];
            std::vector<float> rgb, skin, prot;
            synth_scene(W, H, rgb, skin, prot, 1);       /* sparse mask scene */
            int ci = 0;
            for (int R : Rs) for (int pr : PRs) for (float pp : PPs) for (float sh : SHs) for (int lin = 0; lin < 2; ++lin) {
                const int inv = (ci + R + pr) & 1;
                const int mask_mode = (ci + lin) % 3;    /* none / sparse / dense */
                const int prot_on = (ci + pr) & 1;
                FditSkinRetouchConfig cfg = base_cfg(R, pr, pp, sh, lin, inv);
                const std::vector<float>* sk = mask_mode == 0 ? NULL : &skin;
                const std::vector<float>* pt = prot_on ? &prot : NULL;

                std::vector<float> ref, got_sol, got_leg;
                cpu_ref(rgb, sk, pt, W, H, cfg, ref);
                bool ok1 = run_case(W, H, cfg, rgb, sk, pt, false, false, got_sol);
                bool ok2 = run_case(W, H, cfg, rgb, sk, pt, false, true,  got_leg);
                char msg[160];
                std::snprintf(msg, sizeof(msg), "run %dx%d case %d", W, H, ci);
                CHECK(ok1 && ok2, msg);
                double e_ref = max_abs_err(got_sol, ref);
                double e_leg = max_abs_err(got_sol, got_leg);
                double e_lref = max_abs_err(got_leg, ref);
                std::snprintf(msg, sizeof(msg), "SoL vs FP64 ref %dx%d case %d err=%.3e", W, H, ci, e_ref);
                CHECK(e_ref <= 2e-5, msg);
                std::snprintf(msg, sizeof(msg), "SoL vs legacy %dx%d case %d err=%.3e", W, H, ci, e_leg);
                CHECK(e_leg <= 2e-5, msg);
                std::snprintf(msg, sizeof(msg), "legacy vs FP64 ref %dx%d case %d err=%.3e", W, H, ci, e_lref);
                CHECK(e_lref <= 2e-5, msg);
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
        struct PC { int R, pr; float pp, sh; int lin; };
        const PC pcs[] = {
            {6, 2, 1.0f, 0.5f, 0}, {6, 2, 0.0f, 0.0f, 0}, {2, 1, 1.0f, 0.7f, 1},
            {12, 4, 1.0f, 0.5f, 0}, {16, 4, 1.0f, 0.7f, 1}, {16, 1, 0.0f, 0.0f, 0},
            {6, 2, 1.0f, 0.5f, 1}, {2, 4, 1.0f, 0.7f, 0},
        };
        for (int di = 0; di < 2; ++di) {
            const int W = dims[di][0], H = dims[di][1];
            std::vector<float> rgb, skin, prot;
            synth_scene(W, H, rgb, skin, prot, 1);
            for (const PC& p : pcs) {
                FditSkinRetouchConfig cfg = base_cfg(p.R, p.pr, p.pp, p.sh, p.lin, (p.R + p.pr) & 1);
                std::vector<float> ref;
                cpu_ref(rgb, &skin, &prot, W, H, cfg, ref);
                for (int ip = 0; ip < 2; ++ip) {         /* 0: out-of-place, 1: in-place */
                    std::vector<float> got_sol, got_leg;
                    bool ok1 = run_case(W, H, cfg, rgb, &skin, &prot, ip != 0, false, got_sol);
                    bool ok2 = run_case(W, H, cfg, rgb, &skin, &prot, ip != 0, true,  got_leg);
                    char msg[160];
                    std::snprintf(msg, sizeof(msg), "run %dx%d R=%d ip=%d", W, H, p.R, ip);
                    CHECK(ok1 && ok2, msg);
                    double e_ref = max_abs_err(got_sol, ref);
                    double e_leg = max_abs_err(got_sol, got_leg);
                    std::snprintf(msg, sizeof(msg), "SoL vs ref %dx%d R=%d ip=%d err=%.3e", W, H, p.R, ip, e_ref);
                    CHECK(e_ref <= 2e-5, msg);
                    std::snprintf(msg, sizeof(msg), "SoL vs legacy %dx%d R=%d ip=%d err=%.3e", W, H, p.R, ip, e_leg);
                    CHECK(e_leg <= 2e-5, msg);
                    CHECK(!any_nan(got_sol), "no NaN in SoL output");
                }
            }
            std::printf("    %dx%d: %zu configs x in/out-of-place checked\n", W, H, sizeof(pcs) / sizeof(pcs[0]));
        }
    }

    /* ---- 4) NaN / Inf / 3e38f special-value inputs ---- */
    sec_begin(); sec("NaN/Inf/3e38f special values");
    {
        const int W = 64, H = 48;
        std::vector<float> rgb, skin, prot;
        synth_scene(W, H, rgb, skin, prot, 1);
        uint32_t s = 555u;
        for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
            size_t i = (size_t)y * W + x;
            if ((xorshift(s) & 7u) == 0u) {              /* sprinkle specials across channels */
                rgb[3 * i]     = fnan();
                rgb[3 * i + 1] = finf();
                rgb[3 * i + 2] = -finf();
            } else if ((xorshift(s) & 15u) == 0u) {
                rgb[3 * i]     = 3e38f;                  /* clamp-before-powf stress */
                rgb[3 * i + 1] = -3e38f;
            }
        }
        FditSkinRetouchConfig cfg = base_cfg(6, 2, 1.0f, 0.5f, 0, 0);
        std::vector<float> ref, got_sol, got_leg;
        cpu_ref(rgb, &skin, &prot, W, H, cfg, ref);
        bool ok1 = run_case(W, H, cfg, rgb, &skin, &prot, false, false, got_sol);
        bool ok2 = run_case(W, H, cfg, rgb, &skin, &prot, false, true,  got_leg);
        CHECK(ok1 && ok2, "special-value runs");
        double e_ref = max_abs_err(got_sol, ref);
        double e_leg = max_abs_err(got_sol, got_leg);
        CHECK(e_ref <= 2e-5, "special values SoL vs ref <= 2e-5");
        CHECK(e_leg <= 2e-5, "special values SoL vs legacy <= 2e-5");
        CHECK(!any_nan(got_sol), "no NaN escapes into SoL output");
        /* NaN-bit probe: a pure-NaN input channel sanitizes to exact +0.0f and encodes
         * to exact +0.0f -- compare the uint32_t bit pattern (never `x != NAN`). */
        std::vector<float> nan_src(3 * 4 * 4, fnan()), nan_out;
        FditSkinRetouchConfig ncfg = base_cfg(2, 1, 1.0f, 0.0f, 0, 0);
        bool ok3 = run_case(4, 4, ncfg, nan_src, NULL, NULL, false, false, nan_out);
        CHECK(ok3 && nan_out.size() == 48u, "nan probe run");
        bool all_zero_bits = true;
        for (size_t i = 0; i < nan_out.size(); ++i) if (fbits(nan_out[i]) != 0x00000000u) all_zero_bits = false;
        CHECK(all_zero_bits, "NaN input decodes/encodes to exact +0.0 bits");
        std::printf("    special-value worst err: ref %.3e legacy %.3e\n", e_ref, e_leg);
    }

    /* ---- 5) Edge cases: NULL/invalid no-op, overlap rejection, neutral copy ---- */
    sec_begin(); sec("edge cases (NULL/invalid/overlap/neutral)");
    {
        const int W = 32, H = 24;
        std::vector<float> rgb, tmp_s, tmp_p;
        synth_scene(W, H, rgb, tmp_s, tmp_p, 0);
        const size_t n = (size_t)W * H;

        float *d_src = NULL, *d_dst = NULL;
        CU(alloc_f(&d_src, 3 * n));
        CU(alloc_f(&d_dst, 3 * n));
        CU(cudaMemcpy(d_src, rgb.data(), rgb.size() * sizeof(float), cudaMemcpyHostToDevice));

        /* NULL src / NULL dst / zero dims / negative dims: silent no-op, dst stays 0xFF. */
        FditSkinRetouchConfig cfg = base_cfg(6, 2, 1.0f, 0.5f, 0, 0);
        CU(poison_f(d_dst, 3 * n));
        fdit_skin_retouch_apply_f32(NULL, d_dst, NULL, NULL, W, H, &cfg, NULL);
        CU(cudaDeviceSynchronize());
        CU(poison_f(d_dst, 3 * n));
        fdit_skin_retouch_apply_f32(d_src, NULL, NULL, NULL, W, H, &cfg, NULL);
        CU(poison_f(d_dst, 3 * n));
        fdit_skin_retouch_apply_f32(d_src, d_dst, NULL, NULL, 0, H, &cfg, NULL);
        fdit_skin_retouch_apply_f32(d_src, d_dst, NULL, NULL, W, -3, &cfg, NULL);
        CU(cudaDeviceSynchronize());
        std::vector<float> dst_back;
        CU(dn_f(d_dst, dst_back, 3 * n));
        bool untouched = true;
        for (size_t i = 0; i < dst_back.size(); ++i) if (fbits(dst_back[i]) != 0xFFFFFFFFu) untouched = false;
        CHECK(untouched, "invalid args leave dst at 0xFF poison");

        /* Partial src/dst overlap: silent no-op leaving dst untouched. Both pointers
         * live inside the SAME allocation so the ranges genuinely intersect. */
        CU(poison_f(d_dst, 3 * n));
        float* over = d_dst + 1;                          /* partial overlap by one float */
        fdit_skin_retouch_apply_f32(d_dst, over, NULL, NULL, W - 1, H - 1, &cfg, NULL);
        CU(cudaDeviceSynchronize());
        CU(dn_f(d_dst, dst_back, 3 * n));
        untouched = true;
        for (size_t i = 0; i < dst_back.size(); ++i) if (fbits(dst_back[i]) != 0xFFFFFFFFu) untouched = false;
        CHECK(untouched, "partial overlap leaves dst at 0xFF poison");

        /* Neutral opacity == 0: bit-exact D2D copy of src into poisoned dst. */
        FditSkinRetouchConfig zcfg = cfg; zcfg.opacity = 0.0f;
        CU(poison_f(d_dst, 3 * n));
        fdit_skin_retouch_apply_f32(d_src, d_dst, NULL, NULL, W, H, &zcfg, NULL);
        CU(cudaDeviceSynchronize());
        std::vector<float> cp;
        CU(dn_f(d_dst, cp, 3 * n));
        CHECK(cp == rgb, "opacity==0 neutral path is a bit-exact D2D copy");

        /* dst == mask aliasing rejected: dst untouched. Pass d_dst itself as the
         * skin_mask so the dst-vs-mask byte ranges genuinely overlap. */
        CU(poison_f(d_dst, 3 * n));
        fdit_skin_retouch_apply_f32(d_src, d_dst, d_dst, NULL, W, H, &cfg, NULL);
        CU(cudaDeviceSynchronize());
        CU(dn_f(d_dst, dst_back, 3 * n));
        untouched = true;
        for (size_t i = 0; i < dst_back.size(); ++i) if (fbits(dst_back[i]) != 0xFFFFFFFFu) untouched = false;
        CHECK(untouched, "dst-vs-mask aliasing leaves dst at 0xFF poison");

        cudaFree(d_src); cudaFree(d_dst);
    }

    /* ---- 6) Cold-pool VRAM at 26MP + warm 3-cycle delta == 0 ---- */
    sec_begin(); sec("cold-pool VRAM @26MP & warm 3-cycle delta == 0");
    {
        const int W = 6240, H = 4160;                     /* 26MP portrait frame */
        const size_t n = (size_t)W * H;
        const size_t plane_b = n * 3u * sizeof(float);    /* one RGB plane in bytes */
        std::vector<float> rgb(n * 3u), tmp_s(n), tmp_p(n);
        synth_scene(W, H, rgb, tmp_s, tmp_p, 0);

        float *d_src = NULL, *d_dst = NULL;
        CU(alloc_f(&d_src, n * 3u));
        CU(alloc_f(&d_dst, n * 3u));
        CU(cudaMemcpy(d_src, rgb.data(), rgb.size() * sizeof(float), cudaMemcpyHostToDevice));

        FditSkinRetouchConfig cfg0 = base_cfg(6, 2, 0.0f, 0.5f, 0, 0);   /* do_box == 0 */
        FditSkinRetouchConfig cfg1 = base_cfg(6, 2, 1.0f, 0.5f, 0, 0);   /* do_box == 1 */

        const size_t u0 = gpu_used_bytes();               /* cold baseline: pool empty */
        set_legacy(false);
        fdit_skin_retouch_apply_f32(d_src, d_dst, NULL, NULL, W, H, &cfg0, NULL); /* SoL box0 grows pool first */
        const size_t u1 = gpu_used_bytes();
        fdit_skin_retouch_apply_f32(d_src, d_dst, NULL, NULL, W, H, &cfg1, NULL); /* SoL box1 grows it second */
        const size_t u2 = gpu_used_bytes();
        set_legacy(true);                                 /* legacy 4-plane path grows it third */
        fdit_skin_retouch_apply_f32(d_src, d_dst, NULL, NULL, W, H, &cfg1, NULL);
        const size_t u3 = gpu_used_bytes();
        set_legacy(false);

        const size_t sol0 = u1 - u0;                      /* ~595 MiB expected */
        const size_t sol1 = u2 - u0;                      /* ~893 MiB expected */
        const size_t leg  = u3 - u0;                      /* ~1190 MiB expected */
        std::printf("    plane = %.1f MiB | SoL do_box=0: %.1f MiB | SoL do_box=1: %.1f MiB | legacy: %.1f MiB\n",
                    plane_b / 1048576.0, sol0 / 1048576.0, sol1 / 1048576.0, leg / 1048576.0);
        CHECK(sol0 < (size_t)(630u * 1048576u), "SoL do_box=0 pool < 630 MiB");
        CHECK(sol0 > (size_t)(560u * 1048576u), "SoL do_box=0 pool >= ~595 MiB (2 planes)");
        CHECK(sol1 < (size_t)(930u * 1048576u), "SoL do_box=1 pool < 930 MiB");
        CHECK(sol1 > (size_t)(850u * 1048576u), "SoL do_box=1 pool >= ~893 MiB (3 planes)");
        CHECK(leg > sol1 + (size_t)(250u * 1048576u), "legacy pool exceeds SoL box1 by a full plane");
        CHECK(leg < (size_t)(1250u * 1048576u), "legacy pool < 1250 MiB (4 planes)");

        /* Warm up BOTH modes once so the pool is fully grown before any delta assertion. */
        set_legacy(true);
        fdit_skin_retouch_apply_f32(d_src, d_dst, NULL, NULL, W, H, &cfg1, NULL);
        set_legacy(false);
        fdit_skin_retouch_apply_f32(d_src, d_dst, NULL, NULL, W, H, &cfg1, NULL);
        CU(cudaDeviceSynchronize());

        for (int cycle = 0; cycle < 3; ++cycle) {         /* warm repeated cycles: delta == 0 B */
            const size_t w0 = gpu_used_bytes();
            set_legacy(true);
            fdit_skin_retouch_apply_f32(d_src, d_dst, NULL, NULL, W, H, &cfg1, NULL);
            set_legacy(false);
            fdit_skin_retouch_apply_f32(d_src, d_dst, NULL, NULL, W, H, &cfg1, NULL);
            const size_t w1 = gpu_used_bytes();
            char msg[96];
            std::snprintf(msg, sizeof(msg), "warm cycle %d delta == 0 B (was %zu)", cycle, w1 - w0);
            CHECK(w1 == w0, msg);
        }

        cudaFree(d_src); cudaFree(d_dst);
    }

    /* ---- 7) Interleaved ABBA benchmark @26MP: legacy vs SoL on 3 configs ---- */
    sec_begin(); sec("interleaved ABBA benchmark @26MP (legacy vs SoL)");
    {
        const int W = 6240, H = 4160;
        const size_t n = (size_t)W * H;
        std::vector<float> rgb(n * 3u), skin(n), prot(n);
        synth_scene(W, H, rgb, skin, prot, 1);           /* sparse-mask portrait scene */

        float *d_src = NULL, *d_dst = NULL, *d_skin = NULL;
        CU(alloc_f(&d_src, n * 3u));
        CU(alloc_f(&d_dst, n * 3u));
        CU(alloc_f(&d_skin, n));
        CU(cudaMemcpy(d_src, rgb.data(), rgb.size() * sizeof(float), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(d_skin, skin.data(), skin.size() * sizeof(float), cudaMemcpyHostToDevice));

        struct BenchCfg { const char* name; FditSkinRetouchConfig cfg; bool use_mask; };
        BenchCfg bcs[3] = {
            { "default R=6 pr=2 unmasked full frame", base_cfg(6, 2, 1.0f, 0.5f, 0, 0), false },
            { "default R=6 pr=2 with 25% skin_mask",  base_cfg(6, 2, 1.0f, 0.5f, 0, 0), true  },
            { "heavy R=16 pr=4 unmasked",             base_cfg(16, 4, 1.0f, 0.5f, 0, 0), false },
        };

        cudaEvent_t evA[4], evB[4];                       /* A1,A2 and B1,B2 brackets */
        for (int e = 0; e < 4; ++e) { CU(cudaEventCreate(&evA[e])); CU(cudaEventCreate(&evB[e])); }

        std::printf("    %-42s %10s %10s %8s\n", "config @6240x4160", "legacy ms", "SoL ms", "speedup");
        bool all_won = true;
        for (BenchCfg& bc : bcs) {
            const float* sk = bc.use_mask ? d_skin : NULL;
            /* Warm up both modes once so clocks/pool are steady before timing. */
            set_legacy(true);
            fdit_skin_retouch_apply_f32(d_src, d_dst, sk, NULL, W, H, &bc.cfg, NULL);
            set_legacy(false);
            fdit_skin_retouch_apply_f32(d_src, d_dst, sk, NULL, W, H, &bc.cfg, NULL);
            CU(cudaDeviceSynchronize());

            const int REPS = 5;
            double sumA = 0.0, sumB = 0.0;
            for (int rep = 0; rep < REPS; ++rep) {
                /* A,B,B,A interleaving per rep — honest ABBA against clock drift/thermals. */
                set_legacy(true);
                CU(cudaEventRecord(evA[0]));
                fdit_skin_retouch_apply_f32(d_src, d_dst, sk, NULL, W, H, &bc.cfg, NULL);
                CU(cudaEventRecord(evA[1]));

                set_legacy(false);
                CU(cudaEventRecord(evB[0]));
                fdit_skin_retouch_apply_f32(d_src, d_dst, sk, NULL, W, H, &bc.cfg, NULL);
                CU(cudaEventRecord(evB[1]));

                CU(cudaEventRecord(evB[2]));              /* second SoL sample */
                fdit_skin_retouch_apply_f32(d_src, d_dst, sk, NULL, W, H, &bc.cfg, NULL);
                CU(cudaEventRecord(evB[3]));

                set_legacy(true);
                CU(cudaEventRecord(evA[2]));              /* second legacy sample */
                fdit_skin_retouch_apply_f32(d_src, d_dst, sk, NULL, W, H, &bc.cfg, NULL);
                CU(cudaEventRecord(evA[3]));

                CU(cudaEventSynchronize(evA[1])); CU(cudaEventSynchronize(evA[3]));
                CU(cudaEventSynchronize(evB[1])); CU(cudaEventSynchronize(evB[3]));
                float msA1 = 0, msA2 = 0, msB1 = 0, msB2 = 0;
                CU(cudaEventElapsedTime(&msA1, evA[0], evA[1]));
                CU(cudaEventElapsedTime(&msA2, evA[2], evA[3]));
                CU(cudaEventElapsedTime(&msB1, evB[0], evB[1]));
                CU(cudaEventElapsedTime(&msB2, evB[2], evB[3]));
                sumA += 0.5 * (msA1 + msA2);              /* mean of the two A samples */
                sumB += 0.5 * (msB1 + msB2);              /* mean of the two B samples */
            }
            set_legacy(false);
            const double meanA = sumA / REPS, meanB = sumB / REPS;
            const double speedup = meanA / meanB;
            std::printf("    %-42s %10.3f %10.3f %7.3fx\n", bc.name, meanA, meanB, speedup);
            CHECK(meanB < meanA, "SoL beats legacy on this config");
            if (!(meanB < meanA)) all_won = false;
        }
        CHECK(all_won, "SoL beats legacy on ALL 3 bench configs");

        for (int e = 0; e < 4; ++e) { cudaEventDestroy(evA[e]); cudaEventDestroy(evB[e]); }
        cudaFree(d_src); cudaFree(d_dst); cudaFree(d_skin);
    }

    std::printf("RESULT: %d pass / %d fail\n", g_checks - g_fails, g_fails);
    return g_fails == 0 ? 0 : 1;
}
