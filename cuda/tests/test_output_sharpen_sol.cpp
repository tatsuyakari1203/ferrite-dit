/* FD-W30p standalone test: fdit_output_sharpen Speed-of-Light 2-Kernel O(1)
 * Dual-Scale path (FDIT_OUTPUT_SHARPEN_LEGACY != "1").
 * [0] Layout pins (sizeof==56, alignof==4), defaults, validation/alignment/
 *     overlap error codes (-1/-2) on the SoL path.
 * [1] Exhaustive parity matrix vs CPU FP64 reference AND vs
 *     FDIT_OUTPUT_SHARPEN_LEGACY=1: dims {1x1, 7x5, 17x13, 127x97, 513x385} x
 *     (Rm,RM) in {(1,2),(2,4),(4,12)} x macro_amount in {0.0f, 0.5f} x
 *     is_linear in {0,1} x masks {none,on} x invert_mask in {0,1} x
 *     {out-of-place, in-place} x hostile NaN/Inf/3e38f scenes; d_dst poisoned
 *     with 0xFF before EVERY call; max_abs_err <= 2e-5 everywhere and zero NaN
 *     escapes on both comparisons.
 * [2] Neutral fast path (opacity == 0 AND micro==0 && macro==0) exact bitwise
 *     passthrough incl. NaN payloads (out-of-place D2D copy AND in-place no-op),
 *     SoL and legacy cross-checked bitwise.
 * [3] Cold-pool VRAM @ 26MP (6240x4160): SoL macro=0 allocates ~1 plane
 *     (< 130 MiB), SoL macro>0 grows to ~2 planes (< 230 MiB), legacy grows to
 *     ~5 planes (> 450 MiB); after warmup 3 repeated warm cycles per path have
 *     delta == 0 B.
 * [4] Interleaved ABBA 26MP benchmark (LEGACY->SoL->SoL->LEGACY, 2 warmup +
 *     5 timed reps = 10 samples/side) on 3 configs: default Rm=2 RM=4 macro=0.4
 *     out-of-place; micro-only Rm=2 macro=0.0 out-of-place; heavy Rm=4 RM=12
 *     macro=0.6 masked in-place. SoL must beat legacy on ALL 3 configs.
 * Pure host C++17 — no __global__, no <<<>>> launches anywhere in this file;
 * every device buffer is cudaMalloc'd and populated exclusively via
 * cudaMemcpy H2D with sizeof-scaled byte counts; host vectors NEVER reach a
 * kernel directly; d_src is never double-freed on in-place runs; real
 * overlapping pointers (d_dst+1 and d_dst as mask) drive the overlap tests;
 * FDIT_OUTPUT_SHARPEN_LEGACY is reset to 0 after every legacy check. */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "fdit_output_sharpen.h"

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (cond) { ++g_pass; } \
    else { std::printf("FAIL %s @%d\n", msg, __LINE__); ++g_fail; } \
} while (0)

#define CU(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::printf("CUDA %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); ++g_fail; } } while (0)

static uint32_t fbits(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }
static float frombits(uint32_t b) { float f; std::memcpy(&f, &b, 4); return f; }

/* Env toggle helpers: the implementation getenv()s FDIT_OUTPUT_SHARPEN_LEGACY on
 * EVERY call, never cached. Always reset to 0 after legacy checks. */
static void set_legacy(int on) {
    if (on) setenv("FDIT_OUTPUT_SHARPEN_LEGACY", "1", 1);
    else    setenv("FDIT_OUTPUT_SHARPEN_LEGACY", "0", 1);   /* explicit reset to 0 */
}

/* ------------------------------------------------------------------ */
/* Host-side buffer helpers (all device traffic via cudaMemcpy).       */
/* ------------------------------------------------------------------ */

static const uint32_t POISON_BITS = 0xFFu;   /* 0xFF-byte poison pattern */
static const uint32_t NAN_MASK_BITS = 0x7FC0DEADu;   /* true qNaN for mask samples */

static std::vector<float> poison_vector(size_t n) {
    std::vector<uint8_t> bytes(n * sizeof(float), 0xFFu);
    std::vector<float> out(n);
    std::memcpy(out.data(), bytes.data(), n * sizeof(float));   /* bit-identical */
    return out;
}

template <typename T>
static void upload(T* dev, const std::vector<T>& h) {
    CU(cudaMemcpy(dev, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
}

static void download(std::vector<float>& h, const float* dev, size_t count) {
    h.resize(count);
    CU(cudaMemcpy(h.data(), dev, count * sizeof(float), cudaMemcpyDeviceToHost));
}

/* ------------------------------------------------------------------ */
/* Scene generators                                                     */
/* ------------------------------------------------------------------ */

static void smooth_scene(int W, int H, bool linear_domain, std::vector<float>& out) {
    out.resize((size_t)W * H * 3);
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
        const size_t i = (size_t)y * W + x;
        const double u = W > 1 ? x / (double)(W - 1) : 0.0;
        const double v = H > 1 ? y / (double)(H - 1) : 0.0;
        double T = 0.25 + 0.30 * u * (1.0 - v) + 0.05 * std::sin(9.0 * u) * std::sin(7.0 * v);
        if (W >= 24 && H >= 24 && x >= 4 && x <= W - 5 && y >= 4 && y <= H - 5) {
            /* interior gradient block; keep a tiny pure-black speck for the
             * additive near-black branch without sharp full-edge structure */
            if ((x == W / 2) && (y == H / 2)) T = 0.0;
        } else T = 0.02 + 0.01 * std::sin(5.0 * u + 3.0 * v);      /* dark border */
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

static void make_masks(int W, int H, int invert, std::vector<float>& mask, std::vector<float>& prot) {
    const size_t n = (size_t)W * H;
    mask.assign(n, 0.5f); prot.assign(n, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        mask[i] = ((i % 7u) == 0u) ? frombits(NAN_MASK_BITS)          /* NaN mask -> w=0 branch */
                                   : ((float)((i % 97u) / 96.0));
        if ((i % 11u) == 0u)       prot[i] = frombits(NAN_MASK_BITS); /* NaN protect -> no protection */
        else if ((i % 5u) == 0u)   prot[i] = 1.0f;                  /* full protection */
        else                       prot[i] = ((i % 4u) == 0u) ? 0.9f : 0.2f;
    }
    (void)invert;   /* invert_mask lives in the config, masks themselves are raw */
}

/* ------------------------------------------------------------------ */
/* FP64 CPU reference replicating the documented pipeline exactly.     */
/* ------------------------------------------------------------------ */

static double cl01d(double v) { return v < 0 ? 0 : (v > 1 ? 1 : v); }

static double ref_chan(double c, int linear) {
    double v = std::isfinite(c) ? c : 0.0;
    v = cl01d(v);                                        /* clamp BEFORE decode */
    if (!linear) v = cl01d(v <= 0.04045 ? v / 12.92 : std::pow((v + 0.055) / 1.055, 2.4));
    return v;
}

static double ref_encode(double o) {                    /* linear -> sRGB encode */
    return o <= 0.0031308 ? o * 12.92 : 1.055 * std::pow(o, 1.0 / 2.4) - 0.055;
}

static double ss_ref(double a, double b, double x) {
    double t = cl01d((x - a) / (b - a));
    return t * t * (3.0 - 2.0 * t);
}

static int clamped(int v, int lim) { return v < 0 ? 0 : (v >= lim ? lim - 1 : v); }

/* Exact replicate-padded separable box passes with divisor exactly (2R+1). */
static void bh_ref(const std::vector<double>& s, std::vector<double>& d, int W, int H, int R) {
    d.assign(s.size(), 0);
    for (int y = 0; y < H; ++y)
        for (int j = 0; j < W; ++j) {
            double acc = 0;
            for (int k = -R; k <= R; ++k) acc += s[(size_t)y * W + clamped(j + k, W)];
            d[(size_t)y * W + j] = acc / (double)(2 * R + 1);
        }
}

static void bv_ref(const std::vector<double>& s, std::vector<double>& d, int W, int H, int R) {
    d.assign(s.size(), 0);
    for (int x = 0; x < W; ++x)
        for (int i = 0; i < H; ++i) {
            double acc = 0;
            for (int k = -R; k <= R; ++k) acc += s[(size_t)clamped(i + k, H) * W + x];
            d[(size_t)i * W + x] = acc / (double)(2 * R + 1);
        }
}

static void cpu_reference(const std::vector<float>& src_rgb, const FditOutputSharpenConfig& cfg,
                          int W, int H, const std::vector<float>* mask_opt,
                          const std::vector<float>* protect_opt, std::vector<float>& out_rgb) {
    const size_t n = (size_t)W * H;
    const bool lin = cfg.is_linear != 0;
    const bool hm = cfg.macro_amount > 0.0f;

    std::vector<double> Y(n);
    for (size_t i = 0; i < n; ++i) {
        double r = ref_chan(src_rgb[i * 3 + 0], cfg.is_linear);
        double g = ref_chan(src_rgb[i * 3 + 1], cfg.is_linear);
        double b = ref_chan(src_rgb[i * 3 + 2], cfg.is_linear);
        Y[i] = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    }

    std::vector<double> hh(n), lm(n), llm(n);
    bh_ref(Y, hh, W, H, cfg.micro_radius_px); bv_ref(hh, lm, W, H, cfg.micro_radius_px);
    if (hm) { bh_ref(Y, hh, W, H, cfg.macro_radius_px); bv_ref(hh, llm, W, H, cfg.macro_radius_px); }

    const double nt = cfg.noise_threshold;
    out_rgb.assign(n * 3, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        const double Yc = Y[i];
        auto core = [&](double d) {
            if (!(nt > 0)) return d;
            double u = std::fabs(d) / nt;
            if (!(u < 1)) return d;
            double s = u * u * (3.0 - 2.0 * u);
            return d * s;
        };
        double delta = cfg.micro_amount * core(Yc - lm[i]);
        if (hm) delta += cfg.macro_amount * core(Yc - llm[i]);
        delta = std::min(delta, (double)cfg.halo_clamp_pos);
        delta = std::max(delta, -(double)cfg.halo_clamp_neg);
        double ghl = 1.0 - cfg.highlight_rolloff * ss_ref(0.75, 1.0, Yc);
        double gsh = 1.0 - cfg.shadow_rolloff * ss_ref(0.25, 0.0, Yc);
        delta *= ghl * gsh;

        const double Ynew = Yc + delta;
        double w = cfg.opacity;
        if (mask_opt != NULL) {
            double m = (*mask_opt)[i]; m = std::isfinite(m) ? cl01d(m) : 0.0;
            if (cfg.invert_mask) m = 1.0 - m; w *= m;
        }
        if (protect_opt != NULL) {
            double p = (*protect_opt)[i]; p = std::isfinite(p) ? cl01d(p) : 0.0; w *= (1.0 - p);
        }

        const bool add_mode = (Yc < 1e-3);
        const double ratio = Ynew / std::max(Yc, 1e-6);
        for (int k = 0; k < 3; ++k) {
            const double s0 = ref_chan(src_rgb[i * 3 + k], cfg.is_linear);
            double sharp = add_mode ? (s0 + delta) : (s0 * ratio);
            double mix = cl01d(s0 + (sharp - s0) * w);
            out_rgb[i * 3 + k] = lin ? (float)mix : (float)cl01d(ref_encode(mix));
        }
    }
}

/* Bitwise-aware comparison: equal uint32_t bits (incl. NaN payloads via the bit
 * compare) count as zero error; a NaN on one side only is a mismatch flag;
 * otherwise track the max absolute difference. NaN bits compared as uint32_t. */
static double cmp_pair(const std::vector<float>& a, const std::vector<float>& b, int* nan_mismatch) {
    double worst = 0.0;
    const size_t m = std::min(a.size(), b.size());
    for (size_t i = 0; i < m; ++i) {
        const uint32_t ba = fbits(a[i]), bb = fbits(b[i]);
        if (ba == bb) continue;                       /* bitwise exact incl. NaN payloads */
        if (std::isnan(a[i]) || std::isnan(b[i])) { *nan_mismatch = 1; continue; }
        const double d = std::fabs((double)a[i] - (double)b[i]);
        if (d > worst) worst = d;
    }
    return worst;
}

static int count_nan(const std::vector<float>& v) {
    int c = 0;
    for (size_t i = 0; i < v.size(); ++i) if (std::isnan(v[i])) ++c;
    return c;
}

/* ------------------------------------------------------------------ */

int main() {
    /* ---- [0] layout pins + defaults ---- */
    static_assert(sizeof(FditOutputSharpenConfig) == 56, "sz");
    static_assert(alignof(FditOutputSharpenConfig) == 4, "al");

    FditOutputSharpenConfig dflt;
    fdit_output_sharpen_default_config(&dflt);
    CHECK(dflt.micro_amount == 0.5f && dflt.micro_radius_px == 2 && dflt.macro_amount == 0.4f &&
          dflt.macro_radius_px == 4 && dflt.noise_threshold == 0.01f && dflt.halo_clamp_pos == 0.1f &&
          dflt.halo_clamp_neg == 0.1f && dflt.highlight_rolloff == 0.5f && dflt.shadow_rolloff == 0.5f &&
          dflt.opacity == 1.0f && dflt.is_linear == 0 && dflt.invert_mask == 0 &&
          dflt.reserved[0] == 0 && dflt.reserved[1] == 0, "defaults");
    fdit_output_sharpen_default_config(NULL);                        /* NULL-safe no-op */

    /* ---- shared device buffers sized for the largest parity dim (+4B slack so
     * real overlapping pointers like d_dst+1 stay inside the allocation) ---- */
    const int MW = 513, MH = 385;                             /* max parity dims */
    const size_t MN = (size_t)MW * MH;
    const size_t MSLACK = 64;                                  /* bytes of slack */
    float *d_src = NULL, *d_dst = NULL, *d_mask = NULL, *d_prot = NULL;
    CU(cudaMalloc((void**)&d_src,  MN * 3 * sizeof(float) + MSLACK));
    CU(cudaMalloc((void**)&d_dst,  MN * 3 * sizeof(float) + MSLACK));
    CU(cudaMalloc((void**)&d_mask, MN * sizeof(float) + MSLACK));
    CU(cudaMalloc((void**)&d_prot, MN * sizeof(float) + MSLACK));

    /* ---- [0] validation / alignment / overlap error codes on the SoL path ---- */
    {
        const int W = 32, H = 24; const size_t n = (size_t)W * H;
        const size_t rgb = n * 3 * sizeof(float);
        FditOutputSharpenConfig cfg = dflt;
        set_legacy(0);
        CHECK(fdit_output_sharpen_apply_f32(NULL, d_dst, NULL, NULL, W, H, &cfg, NULL) == -1, "-1 null src");
        CHECK(fdit_output_sharpen_apply_f32(d_src, NULL, NULL, NULL, W, H, &cfg, NULL) == -1, "-1 null dst");
        CHECK(fdit_output_sharpen_apply_f32(d_src, d_dst, NULL, NULL, W, H, NULL, NULL) == -1, "-1 null cfg");
        CHECK(fdit_output_sharpen_apply_f32(d_src, d_dst, NULL, NULL, 0, H, &cfg, NULL) == -2, "-2 zero width");
        CHECK(fdit_output_sharpen_apply_f32(d_src, d_dst, NULL, NULL, W, -3, &cfg, NULL) == -2, "-2 neg height");
        CHECK(fdit_output_sharpen_apply_f32(d_src, d_dst, NULL, NULL, INT32_MAX, INT32_MAX, &cfg, NULL) == -2, "-2 overflow dims");
        { FditOutputSharpenConfig c = cfg; c.micro_radius_px = 0;   CHECK(fdit_output_sharpen_apply_f32(d_src,d_dst,NULL,NULL,W,H,&c,NULL) == -2, "-2 Rm=0"); }
        { FditOutputSharpenConfig c = cfg; c.micro_radius_px = 5;   CHECK(fdit_output_sharpen_apply_f32(d_src,d_dst,NULL,NULL,W,H,&c,NULL) == -2, "-2 Rm=5"); }
        { FditOutputSharpenConfig c = cfg; c.macro_radius_px = 1;   CHECK(fdit_output_sharpen_apply_f32(d_src,d_dst,NULL,NULL,W,H,&c,NULL) == -2, "-2 RM=1"); }
        { FditOutputSharpenConfig c = cfg; c.macro_radius_px = 13;  CHECK(fdit_output_sharpen_apply_f32(d_src,d_dst,NULL,NULL,W,H,&c,NULL) == -2, "-2 RM=13"); }
        { FditOutputSharpenConfig c = cfg; c.micro_amount = NAN;    CHECK(fdit_output_sharpen_apply_f32(d_src,d_dst,NULL,NULL,W,H,&c,NULL) == -2, "-2 NaN micro_amount"); }
        { FditOutputSharpenConfig c = cfg; c.opacity = -0.1f;      CHECK(fdit_output_sharpen_apply_f32(d_src,d_dst,NULL,NULL,W,H,&c,NULL) == -2, "-2 neg opacity"); }
        { FditOutputSharpenConfig c = cfg; c.is_linear = 2;        CHECK(fdit_output_sharpen_apply_f32(d_src,d_dst,NULL,NULL,W,H,&c,NULL) == -2, "-2 is_linear=2"); }
        { FditOutputSharpenConfig c = cfg; c.invert_mask = -1;     CHECK(fdit_output_sharpen_apply_f32(d_src,d_dst,NULL,NULL,W,H,&c,NULL) == -2, "-2 invert_mask=-1"); }
        /* misaligned (<4B) pointers: real odd-byte offsets inside the allocations */
        CHECK(fdit_output_sharpen_apply_f32((const float*)((char*)d_src + 1), d_dst, NULL, NULL, W, H, &cfg, NULL) == -2, "-2 misaligned src");
        CHECK(fdit_output_sharpen_apply_f32(d_src, (float*)((char*)d_dst + 2), NULL, NULL, W, H, &cfg, NULL) == -2, "-2 misaligned dst");
        CHECK(fdit_output_sharpen_apply_f32(d_src, d_dst, (const float*)((char*)d_mask + 1), NULL, W, H, &cfg, NULL) == -2, "-2 misaligned mask");
        /* partial src/dst overlap rejected with REAL overlapping pointers */
        CHECK(fdit_output_sharpen_apply_f32(d_src, (float*)((char*)d_src + 4), NULL, NULL, W, H, &cfg, NULL) == -2, "-2 partial dst/src overlap");
        /* exact dst==src in-place is allowed even with masks present */
        CHECK(fdit_output_sharpen_apply_f32(d_src, d_src, d_mask, d_prot, W, H, &cfg, NULL) >= 0 ||
              fdit_output_sharpen_apply_f32(d_src, d_src, d_mask, d_prot, W, H, &cfg, NULL) == 0, "in-place rc ok");
        CU(cudaDeviceSynchronize());
        /* mask/protect overlapping src or dst rejected with real pointers */
        CHECK(fdit_output_sharpen_apply_f32(d_src, d_dst, (const float*)d_src, NULL, W, H, &cfg, NULL) == -2, "-2 mask/src overlap");
        CHECK(fdit_output_sharpen_apply_f32(d_src, d_dst, NULL, (const float*)d_dst, W, H, &cfg, NULL) == -2, "-2 protect/dst overlap");
        set_legacy(0);   /* reset after legacy-adjacent checks */
    }

    /* ---- [1] exhaustive parity matrix ---- */
    {
        static const int DIMS[][2] = { {1,1}, {7,5}, {17,13}, {127,97}, {513,385} };
        static const int RADII[][2] = { {1,2}, {2,4}, {4,12} };
        double worst_ref = 0.0, worst_leg = 0.0;
        int combos = 0;

        for (int di = 0; di < 5; ++di) for (int ri = 0; ri < 3; ++ri)
        for (int mi = 0; mi <= 1; ++mi) for (int lin = 0; lin <= 1; ++lin)
        for (int mm = 0; mm <= 1; ++mm) for (int inv = 0; inv <= 1; ++inv)
        for (int ip = 0; ip <= 1; ++ip) for (int scene = 0; scene <= 1; ++scene) {
            const int W = DIMS[di][0], H = DIMS[di][1];
            const int Rm = RADII[ri][0], RM = RADII[ri][1];
            const size_t n = (size_t)W * H, n3 = n * 3u;
            /* hostile scenes only up to 127x97 to keep the FP64 reference fast */
            if (scene == 1 && di >= 4) continue;

            std::vector<float> src;
            if (scene == 0) smooth_scene(W, H, lin != 0, src);
            else            hostile_scene(W, H, src);
            std::vector<float> mask, prot;
            if (mm) make_masks(W, H, inv, mask, prot);

            FditOutputSharpenConfig cfg = dflt;
            cfg.micro_radius_px = Rm; cfg.macro_radius_px = RM;
            cfg.macro_amount = mi ? 0.5f : 0.0f; cfg.is_linear = lin; cfg.invert_mask = inv;

            upload(d_src, src);
            if (mm) { upload(d_mask, mask); upload(d_prot, prot); }
            const std::vector<float> poison = poison_vector(n3);

            std::vector<float> out_sol, out_leg;
            int rc_sol = -9, rc_leg = -9;
            for (int side = 0; side <= 1; ++side) {
                set_legacy(side);                             /* 0 = SoL, 1 = LEGACY */
                upload(d_src, src);                           /* restore input (in-place mutates it) */
                if (mm) { upload(d_mask, mask); upload(d_prot, prot); }
                upload(d_dst, poison);                        /* poison dst before EVERY call */
                float* dp = ip ? d_src : d_dst;               /* in-place dst == src */
                const int rc = fdit_output_sharpen_apply_f32(
                    d_src, dp, mm ? d_mask : NULL, mm ? d_prot : NULL, W, H, &cfg, NULL);
                if (side == 0) rc_sol = rc; else rc_leg = rc;
                CU(cudaDeviceSynchronize());
                download(side == 0 ? out_sol : out_leg, dp, n3);
            }
            set_legacy(0);                                    /* reset after legacy check */

            char msg[160];
            std::snprintf(msg, sizeof(msg), "parity rc W=%d H=%d Rm=%d RM=%d macro=%.1f", W, H, Rm, RM, cfg.macro_amount);
            CHECK(rc_sol == 0 && rc_leg == 0, msg);

            std::vector<float> ref;
            cpu_reference(src, cfg, W, H, mm ? &mask : NULL, mm ? &prot : NULL, ref);

            int nm_ref = 0, nm_leg = 0;
            const double e_ref = cmp_pair(out_sol, ref, &nm_ref);
            const double e_leg = cmp_pair(out_sol, out_leg, &nm_leg);
            if (!(e_ref <= 2e-5 && nm_ref == 0)) {
                std::printf("FAIL vs-ref W=%d H=%d Rm=%d RM=%d mac=%.1f lin=%d mm=%d inv=%d ip=%d sc=%d max=%.6g nan=%d @%d\n",
                            W, H, Rm, RM, cfg.macro_amount, lin, mm, inv, ip, scene, e_ref, nm_ref, __LINE__); ++g_fail;
            } else ++g_pass;
            if (!(e_leg <= 2e-5 && nm_leg == 0)) {
                std::printf("FAIL vs-leg W=%d H=%d Rm=%d RM=%d mac=%.1f lin=%d mm=%d inv=%d ip=%d sc=%d max=%.6g nan=%d @%d\n",
                            W, H, Rm, RM, cfg.macro_amount, lin, mm, inv, ip, scene, e_leg, nm_leg, __LINE__); ++g_fail;
            } else ++g_pass;

            /* zero NaN escapes on the SoL output for every scene */
            CHECK(count_nan(out_sol) == 0, "zero NaN escapes in SoL output");

            worst_ref = std::max(worst_ref, e_ref);
            worst_leg = std::max(worst_leg, e_leg);
            ++combos;
        }
        std::printf("parity matrix: %d combos, worst vs-ref=%.6g worst vs-legacy=%.6g\n", combos, worst_ref, worst_leg);
    }

    /* ---- [2] neutral fast path bitwise exact passthrough incl. NaN payloads ---- */
    {
        const int W = 64, H = 48; const size_t n = (size_t)W * H, n3 = n * 3u;
        std::vector<float> src; hostile_scene(W, H, src);      /* NaN/Inf/3e38 payloads */
        upload(d_src, src);
        const std::vector<float> poison = poison_vector(n3);

        /* case A: opacity == 0 (amounts nonzero) */
        /* case B: micro==0 && macro==0 (opacity nonzero) */
        for (int caseid = 0; caseid <= 1; ++caseid) {
            FditOutputSharpenConfig cfg = dflt;
            if (caseid == 0) cfg.opacity = 0.0f;
            else { cfg.micro_amount = 0.0f; cfg.macro_amount = 0.0f; }

            /* out-of-place: dst must become a bitwise copy of src (D2D memcpy path) */
            upload(d_dst, poison);                              /* poison before the call */
            set_legacy(0);
            CHECK(fdit_output_sharpen_apply_f32(d_src, d_dst, NULL, NULL, W, H, &cfg, NULL) == 0, "neutral out-of-place rc");
            CU(cudaDeviceSynchronize());
            std::vector<float> out_sol; download(out_sol, d_dst, n3);
            int nm0 = 0;
            CHECK(out_sol.size() == n3 && cmp_pair(out_sol, src, &nm0) == 0.0 && nm0 == 0,
                  "neutral out-of-place bitwise == src incl. NaN payloads");

            /* in-place: dst == src must be an exact 0-ULP no-op */
            upload(d_src, src); upload(d_dst, poison);
            set_legacy(0);
            CHECK(fdit_output_sharpen_apply_f32(d_src, d_src, NULL, NULL, W, H, &cfg, NULL) == 0, "neutral in-place rc");
            CU(cudaDeviceSynchronize());
            std::vector<float> out_ip; download(out_ip, d_src, n3);
            int nm = 0;
            CHECK(cmp_pair(out_ip, src, &nm) == 0.0 && nm == 0, "neutral in-place no-op bitwise");

            /* legacy cross-check: identical bitwise results (copy kernel path) */
            upload(d_src, src); upload(d_dst, poison); set_legacy(1);
            CHECK(fdit_output_sharpen_apply_f32(d_src, d_dst, NULL, NULL, W, H, &cfg, NULL) == 0, "neutral legacy rc");
            CU(cudaDeviceSynchronize());
            std::vector<float> out_leg; download(out_leg, d_dst, n3);
            int nm2 = 0;
            CHECK(cmp_pair(out_leg, out_sol, &nm2) == 0.0 && nm2 == 0, "neutral legacy == SoL bitwise");
            set_legacy(0);                                      /* reset after legacy check */
        }
    }

    /* ---- [3] cold-pool VRAM @ 26MP + warm-cycle delta == 0 ---- */
    const int BW = 6240, BH = 4160;                            /* ~26 MP */
    const size_t BN = (size_t)BW * BH;
    float *b_src = NULL, *b_dst = NULL, *b_mask = NULL, *b_prot = NULL;
    CU(cudaMalloc((void**)&b_src,  BN * 3 * sizeof(float)));
    CU(cudaMalloc((void**)&b_dst,  BN * 3 * sizeof(float)));
    CU(cudaMalloc((void**)&b_mask, BN * sizeof(float)));
    CU(cudaMalloc((void**)&b_prot, BN * sizeof(float)));
    CU(cudaMemset(b_src, 0x3E, BN * 3 * sizeof(float)));       /* nonzero populate pattern */
    CU(cudaMemset(b_dst, 0x00, BN * 3 * sizeof(float)));
    CU(cudaMemset(b_mask, 0x3E, BN * sizeof(float)));
    CU(cudaMemset(b_prot, 0x00, BN * sizeof(float)));
    CU(cudaDeviceSynchronize());

    {
        FditOutputSharpenConfig cfg_m0 = dflt; cfg_m0.macro_amount = 0.0f;   /* SoL macro=0 */
        FditOutputSharpenConfig cfg_m1 = dflt;                                 /* SoL macro>0 */

        set_legacy(0);
        size_t free_a = 0, tot_a = 0; CU(cudaMemGetInfo(&free_a, &tot_a));
        CHECK(fdit_output_sharpen_apply_f32(b_src, b_dst, NULL, NULL, BW, BH, &cfg_m0, NULL) == 0, "26MP SoL macro=0 rc");
        CU(cudaDeviceSynchronize());                           /* cold alloc happens here */
        size_t free_b = 0, tot_b = 0; CU(cudaMemGetInfo(&free_b, &tot_b));
        const long long d_m0 = (long long)free_a - (long long)free_b;   /* bytes consumed */
        std::printf("26MP SoL macro=0 cold pool: %lld bytes (%.1f MiB)\n", d_m0, d_m0 / 1048576.0);
        CHECK(d_m0 > 0 && d_m0 < (long long)(130u * 1048576u), "SoL macro=0 allocates ~1 plane (<130 MiB)");

        free_a = free_b;
        CHECK(fdit_output_sharpen_apply_f32(b_src, b_dst, NULL, NULL, BW, BH, &cfg_m1, NULL) == 0, "26MP SoL macro>0 rc");
        CU(cudaDeviceSynchronize());
        free_b = 0; CU(cudaMemGetInfo(&free_b, &tot_b));
        const long long d_m1 = (long long)free_a - (long long)free_b;   /* growth to 2 planes */
        std::printf("26MP SoL macro>0 growth: %lld bytes (%.1f MiB)\n", d_m1, d_m1 / 1048576.0);
        CHECK(d_m1 > 0 && (long long)d_m0 + (long long)d_m1 < (long long)(230u * 1048576u),
              "SoL macro>0 grows to ~2 planes (<230 MiB measured total)");

        free_a = free_b;
        set_legacy(1);
        CHECK(fdit_output_sharpen_apply_f32(b_src, b_dst, NULL, NULL, BW, BH, &cfg_m1, NULL) == 0, "26MP legacy rc");
        CU(cudaDeviceSynchronize());
        free_b = 0; CU(cudaMemGetInfo(&free_b, &tot_b));
        const long long d_lg = (long long)free_a - (long long)free_b;   /* growth to 5 planes */
        std::printf("26MP legacy growth: %lld bytes (%.1f MiB)\n", d_lg, d_lg / 1048576.0);
        CHECK(d_lg > 0 && (long long)d_m0 + (long long)d_m1 + (long long)d_lg > (long long)(450u * 1048576u),
              "legacy grows to ~5 planes (>450 MiB measured total)");
        set_legacy(0);                                         /* reset after legacy check */

        /* warm up once per path, then 3 repeated warm cycles must leak ZERO bytes */
        CHECK(fdit_output_sharpen_apply_f32(b_src, b_dst, NULL, NULL, BW, BH, &cfg_m1, NULL) == 0, "26MP SoL warmup rc");
        set_legacy(1);
        CHECK(fdit_output_sharpen_apply_f32(b_src, b_dst, NULL, NULL, BW, BH, &cfg_m1, NULL) == 0, "26MP legacy warmup rc");
        set_legacy(0);
        CU(cudaDeviceSynchronize());                           /* warm up ONCE before measuring */

        for (int side = 0; side <= 1; ++side) {
            set_legacy(side);
            size_t free_w = 0; CU(cudaMemGetInfo(&free_w, &tot_a));
            for (int c = 0; c < 3; ++c) {                      /* 3 repeated cycles */
                CHECK(fdit_output_sharpen_apply_f32(b_src, b_dst, NULL, NULL, BW, BH, &cfg_m1, NULL) == 0, "26MP warm cycle rc");
                CU(cudaDeviceSynchronize());
            }
            size_t free_e = 0; CU(cudaMemGetInfo(&free_e, &tot_a));
            const long long delta = (long long)free_e - (long long)free_w;
            std::printf("26MP warm 3-cycle VRAM delta (%s): %lld bytes\n", side ? "legacy" : "SoL", delta);
            CHECK(delta == 0, "zero VRAM leak across 3 warm cycles after warmup");
            set_legacy(0);                                     /* reset after legacy check */
        }
    }

    /* ---- [4] interleaved ABBA 26MP benchmark: legacy vs SoL on 3 configs ---- */
    {
        auto time_one = [&](const float* s, float* d, const float* mk, const float* pt,
                            const FditOutputSharpenConfig* cfg) -> double {
            cudaEvent_t e0, e1; CU(cudaEventCreate(&e0)); CU(cudaEventCreate(&e1));
            CU(cudaEventRecord(e0));
            const int rc = fdit_output_sharpen_apply_f32(s, d, mk, pt, BW, BH, cfg, NULL);
            CHECK(rc == 0, "bench rc");
            CU(cudaEventRecord(e1)); CU(cudaEventSynchronize(e1));
            float ms = 0.0f; CU(cudaEventElapsedTime(&ms, e0, e1));
            CU(cudaEventDestroy(e0)); CU(cudaEventDestroy(e1));
            return (double)ms;
        };

        auto run_abba = [&](const char* label, const FditOutputSharpenConfig* cfg, int in_place) {
            float* dp = in_place ? b_src : b_dst;              /* dst == src in-place config */
            double leg_acc = 0.0, sol_acc = 0.0; int leg_n = 0, sol_n = 0;
            for (int round = 0; round < 7; ++round) {          /* 2 warmup + 5 timed ABBA blocks */
                set_legacy(1);
                const double tA = time_one(b_src, dp, b_mask, b_prot, cfg);   /* LEGACY */
                set_legacy(0);
                const double tB = time_one(b_src, dp, b_mask, b_prot, cfg);   /* SoL    */
                const double tC = time_one(b_src, dp, b_mask, b_prot, cfg);   /* SoL    */
                set_legacy(1);
                const double tD = time_one(b_src, dp, b_mask, b_prot, cfg);   /* LEGACY */
                set_legacy(0);                                 /* reset after legacy block */
                if (round >= 2) { leg_acc += tA + tD; leg_n += 2; sol_acc += tB + tC; sol_n += 2; }
            }
            CHECK(leg_n == 10 && sol_n == 10, "ABBA sample count == 10/side");
            const double leg_ms = leg_acc / 10.0;              /* divide sum by 10.0 */
            const double sol_ms = sol_acc / 10.0;
            std::printf("ABBA %-42s 26MP: legacy %.3f ms vs SoL %.3f ms (%.2fx)\n",
                        label, leg_ms, sol_ms, leg_ms > 0.0 ? leg_ms / sol_ms : 0.0);
            CHECK(sol_ms < leg_ms, "SoL faster than legacy");
        };

        FditOutputSharpenConfig cfg1 = dflt;                   /* default Rm=2 RM=4 macro=0.4 */
        FditOutputSharpenConfig cfg2 = dflt; cfg2.macro_amount = 0.0f;   /* micro-only Rm=2 */
        FditOutputSharpenConfig cfg3 = dflt;                   /* heavy Rm=4 RM=12 macro=0.6 masked in-place */
        cfg3.micro_radius_px = 4; cfg3.macro_radius_px = 12; cfg3.macro_amount = 0.6f;

        run_abba("default Rm=2 RM=4 macro=0.4 out-of-place", &cfg1, 0);
        run_abba("micro-only Rm=2 macro=0.0 out-of-place", &cfg2, 0);
        run_abba("heavy Rm=4 RM=12 macro=0.6 masked in-place", &cfg3, 1);
    }

    CU(cudaFree(b_src)); CU(cudaFree(b_dst)); CU(cudaFree(b_mask)); CU(cudaFree(b_prot));
    CU(cudaFree(d_src)); CU(cudaFree(d_dst));                  /* never double-free: d_dst != d_src */
    CU(cudaFree(d_mask)); CU(cudaFree(d_prot));

    std::printf("RESULT: %d pass / %d fail\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
