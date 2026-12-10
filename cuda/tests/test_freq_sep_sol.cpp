/* FD-W30n standalone test: fdit_freq_sep Speed-of-Light 2-Kernel O(1) Cascaded
 * 3-Band Frequency Separation path (FDIT_FREQ_SEP_LEGACY != "1").
 * [0] Layout pins (sizeof==48, alignof==4), defaults, workspace formula,
 *     validation/overlap error codes (SoL path must reject identically).
 * [1] Exhaustive parity matrix vs CPU FP64 reference AND vs
 *     FDIT_FREQ_SEP_LEGACY=1: dims {1x1, 3x2, 7x5, 17x13, 127x97, 513x385,
 *     640x480} x (Rp,Rv) in {(1,2),(3,16),(5,24),(8,32)} (incl. Rv > W &
 *     Rv > H!) x input_is_linear in {0,1} x masks {none,on} x {out-of-place,
 *     in-place} x {smooth, hostile NaN/Inf/1e38f} scenes; poison dst with a
 *     qNaN pattern before EVERY call; max_abs_err <= 2e-5 on both comparisons;
 *     protect-locked pixels bitwise exact (uint32_t bit compare).
 * [2] opacity == 0.0f bitwise exact passthrough incl. NaN payloads (in-place
 *     no-op AND out-of-place D2D copy), SoL and legacy cross-checked.
 * [3] CUDA Graph capture/replay bit-exactness (memcmp == 0 vs eager on a
 *     non-null stream; device buffers poisoned before capture & every replay).
 * [4] Warm-up once, then 3-cycle cudaMemGetInfo delta == 0 VRAM leak check at
 *     26MP (6240x4160).
 * [5] Interleaved ABBA 26MP benchmark (LEGACY->SoL->SoL->LEGACY, 2 warmup +
 *     6 timed -> 12 samples/side, sum/12.0) for default Rp=3 Rv=16
 *     out-of-place, Rp=3 Rv=16 + skin+prot in-place, and Rp=8 Rv=32
 *     out-of-place; SoL must beat legacy on ALL 3 configs.
 * Pure host C++17 — no __global__, no <<<>>> launches anywhere in this file;
 * every device buffer is cudaMalloc'd and populated exclusively via
 * cudaMemcpy H2D with sizeof-scaled byte counts. */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "fdit_freq_sep.h"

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

/* Env toggle helpers: the implementation getenv()s FDIT_FREQ_SEP_LEGACY on
 * EVERY call, never cached. */
static void set_legacy(int on) {
    if (on) setenv("FDIT_FREQ_SEP_LEGACY", "1", 1);
    else    unsetenv("FDIT_FREQ_SEP_LEGACY");
}

/* ------------------------------------------------------------------ */
/* Host-side buffer helpers (all device traffic via cudaMemcpy).       */
/* ------------------------------------------------------------------ */

static const uint32_t POISON_BITS = 0x7FC0DEADu;   /* qNaN payload poison pattern */

static std::vector<float> poison_vector(size_t n) {
    std::vector<uint32_t> bits(n);
    for (size_t i = 0; i < n; ++i) bits[i] = POISON_BITS;
    std::vector<float> out(n);
    std::memcpy(out.data(), bits.data(), n * sizeof(uint32_t));   /* bit-identical */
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

static void make_masks(int W, int H, std::vector<float>& skin, std::vector<float>& prot) {
    const size_t n = (size_t)W * H;
    skin.assign(n, 0.5f); prot.assign(n, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        skin[i] = ((i % 7u) == 0u) ? frombits(POISON_BITS)      /* NaN skin -> sm=0 */
                                   : ((float)((i % 97u) / 96.0));
        if ((i % 11u) == 0u)       prot[i] = 1.0f;              /* locked: >= thresh */
        else if ((i % 13u) == 3u)  prot[i] = frombits(POISON_BITS); /* NaN: NOT locked */
        else if ((i % 5u) == 0u)   prot[i] = 0.999f;            /* exactly thresh: locked */
        else                       prot[i] = ((i % 4u) == 0u) ? 0.998f : 0.2f; /* unlocked */
    }
}

/* ------------------------------------------------------------------ */
/* FP64 CPU reference replicating the documented pipeline exactly.     */
/* ------------------------------------------------------------------ */

static double ref_chan(double c, int linear) {
    double v = std::isfinite(c) ? std::min(1.0, std::max(0.0, c)) : 0.0;
    if (!linear) v = (v <= 0.04045) ? v * (1.0 / 12.92)
                                    : std::pow((v + 0.055) / 1.055, 2.4);
    return std::min(1.0, std::max(0.0, v));
}

static double ref_encode(double o) {   /* linear -> sRGB encode (mirrors kernel) */
    return o <= 0.0031308 ? o * 12.92 : 1.055 * std::pow(o, 1.0 / 2.4) - 0.055;
}

static float ref_clamp01(float v) {   /* mirrors fd_fs_clamp01: non-finite -> 0 */
    if (!std::isfinite(v)) return 0.0f;
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

static void ref_box(const std::vector<double>& src, std::vector<double>& dst,
                    int W, int H, int R, bool horiz) {
    dst.assign(src.size(), 0.0);
    const double invn = 1.0 / (double)(2 * R + 1);   /* divisor exactly (2R+1) */
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
        double acc = 0.0;
        for (int d = -R; d <= R; ++d) {
            int xx = horiz ? std::min(W - 1, std::max(0, x + d)) : x;
            int yy = horiz ? y : std::min(H - 1, std::max(0, y + d));
            acc += src[(size_t)yy * W + xx];         /* replicate padding */
        }
        dst[(size_t)y * W + x] = acc * invn;
    }
}

static void cpu_reference(const std::vector<float>& src_rgb, const FditFreqSepConfig& cfg,
                          int W, int H, const std::vector<float>* skin_opt,
                          const std::vector<float>* protect_opt, std::vector<float>& out_rgb) {
    const size_t n = (size_t)W * H;
    std::vector<double> L(n), tmp(n), fine(n), coarse(n);
    for (size_t i = 0; i < n; ++i) {
        double r = ref_chan(src_rgb[i * 3 + 0], cfg.input_is_linear);
        double g = ref_chan(src_rgb[i * 3 + 1], cfg.input_is_linear);
        double b = ref_chan(src_rgb[i * 3 + 2], cfg.input_is_linear);
        L[i] = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    }
    ref_box(L, tmp, W, H, cfg.pore_radius, true);
    ref_box(tmp, fine, W, H, cfg.pore_radius, false);
    ref_box(fine, tmp, W, H, cfg.volume_radius, true);
    ref_box(tmp, coarse, W, H, cfg.volume_radius, false);

    out_rgb.assign(n * 3, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        int passthru = cfg.opacity <= 0.0f ? 1 : 0;
        if (!passthru && protect_opt != NULL) {
            float pv = (*protect_opt)[i];
            if (std::isfinite(pv) && pv >= cfg.protect_thresh) passthru = 1;
        }
        if (passthru) {
            for (int c = 0; c < 3; ++c) {
                uint32_t bits; std::memcpy(&bits, &src_rgb[i * 3 + c], sizeof(bits));
                std::memcpy(&out_rgb[i * 3 + c], &bits, sizeof(bits));
            }
            continue;
        }
        double sm = 0.0;
        if (skin_opt != NULL) {
            float sv = (*skin_opt)[i];
            sm = std::isfinite(sv) ? ref_clamp01(sv) : 0.0;
        }
        double High = L[i] - fine[i], Mid = fine[i] - coarse[i], Low = coarse[i];
        const double halo = (double)cfg.halo_clamp;
        double eff = (double)cfg.mid_clarity * (1.0 - sm + sm * (double)cfg.skin_mid_scale);
        double dm = Mid * eff;
        dm = std::min(halo, std::max(-halo, dm));
        double Lnew = Low + dm + Mid - (double)cfg.low_smooth * sm * Mid * 0.5 + High * (double)cfg.high_gain;
        Lnew = std::min(1.0, std::max(0.0, Lnew));
        for (int c = 0; c < 3; ++c) {
            double cv = ref_chan(src_rgb[i * 3 + c], cfg.input_is_linear);
            double tgt = (L[i] >= 1e-3) ? cv * (Lnew / std::max(L[i], 1e-5)) : cv + (Lnew - L[i]);
            double o = cv + (double)cfg.opacity * (tgt - cv);
            o = ref_clamp01((float)o);
            if (!cfg.input_is_linear) o = ref_clamp01((float)ref_encode(o));   /* sRGB re-encode */
            out_rgb[i * 3 + c] = (float)o;
        }
    }
}

/* Bitwise-aware comparison: equal uint32_t bits (incl. NaN payloads) count as
 * zero error; a NaN on one side only is a mismatch flag; otherwise track the
 * max absolute difference. */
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

/* ------------------------------------------------------------------ */

int main() {
    /* ---- [0] layout pins + defaults + workspace formula ---- */
    static_assert(sizeof(FditFreqSepConfig) == 48, "sz");
    static_assert(alignof(FditFreqSepConfig) == 4, "al");

    FditFreqSepConfig dflt;
    fdit_freq_sep_default_config(&dflt);
    CHECK(dflt.pore_radius == 3 && dflt.volume_radius == 16 && dflt.low_smooth == 0.0f &&
          dflt.mid_clarity == 0.35f && dflt.high_gain == 1.0f && dflt.halo_clamp == 0.12f &&
          dflt.skin_mid_scale == 0.55f && dflt.opacity == 1.0f && dflt.protect_thresh == 0.999f &&
          dflt.input_is_linear == 0 && dflt.reserved0 == 0 && dflt.reserved1 == 0, "defaults");
    fdit_freq_sep_default_config(NULL);                        /* NULL-safe no-op */

    CHECK(fdit_freq_sep_workspace_bytes(64, 48) == (size_t)64 * 48 * 4 * sizeof(float), "ws formula");
    CHECK(fdit_freq_sep_workspace_bytes(0, 5) == 0 && fdit_freq_sep_workspace_bytes(-1, 3) == 0, "ws invalid dims");
    CHECK(fdit_freq_sep_workspace_bytes(INT32_MAX, INT32_MAX) == 0, "ws overflow -> 0");

    /* ---- shared device buffers sized for the largest parity dim ---- */
    const int MW = 640, MH = 480;                              /* max parity dims */
    const size_t MN = (size_t)MW * MH;
    float *d_src = NULL, *d_dst = NULL, *d_ws = NULL, *d_skin = NULL, *d_prot = NULL;
    CU(cudaMalloc((void**)&d_src,  MN * 3 * sizeof(float)));
    CU(cudaMalloc((void**)&d_dst,  MN * 3 * sizeof(float)));
    CU(cudaMalloc((void**)&d_ws,   MN * 4 * sizeof(float)));
    CU(cudaMalloc((void**)&d_skin, MN * sizeof(float)));
    CU(cudaMalloc((void**)&d_prot, MN * sizeof(float)));
    const size_t ws_req = MN * 4 * sizeof(float);

    /* ---- [0] validation / overlap error codes on the SoL path ---- */
    {
        const int W = 32, H = 24; const size_t n = (size_t)W * H;
        const size_t req = n * 4 * sizeof(float);
        FditFreqSepConfig cfg = dflt;
        CHECK(fdit_freq_sep_apply_rgb_f32(NULL, NULL, NULL, d_dst, d_ws, req, W, H, &cfg, NULL) == -1, "-1 null src");
        CHECK(fdit_freq_sep_apply_rgb_f32(d_src, NULL, NULL, NULL, d_ws, req, W, H, &cfg, NULL) == -1, "-1 null dst");
        CHECK(fdit_freq_sep_apply_rgb_f32(d_src, NULL, NULL, d_dst, d_ws, req, W, H, NULL, NULL) == -1, "-1 null cfg");
        CHECK(fdit_freq_sep_apply_rgb_f32(d_src, NULL, NULL, d_dst, d_ws, req, 0, H, &cfg, NULL) == -2, "-2 zero width");
        CHECK(fdit_freq_sep_apply_rgb_f32(d_src, NULL, NULL, d_dst, d_ws, req, W, -3, &cfg, NULL) == -2, "-2 neg height");
        CHECK(fdit_freq_sep_apply_rgb_f32(d_src, NULL, NULL, d_dst, d_ws, req, INT32_MAX, INT32_MAX, &cfg, NULL) == -2, "-2 overflow dims");
        { FditFreqSepConfig c = cfg; c.pore_radius = 0;   CHECK(fdit_freq_sep_apply_rgb_f32(d_src,NULL,NULL,d_dst,d_ws,req,W,H,&c,NULL) == -2, "-2 Rp=0"); }
        { FditFreqSepConfig c = cfg; c.pore_radius = 9;   CHECK(fdit_freq_sep_apply_rgb_f32(d_src,NULL,NULL,d_dst,d_ws,req,W,H,&c,NULL) == -2, "-2 Rp=9"); }
        { FditFreqSepConfig c = cfg; c.volume_radius = c.pore_radius; CHECK(fdit_freq_sep_apply_rgb_f32(d_src,NULL,NULL,d_dst,d_ws,req,W,H,&c,NULL) == -2, "-2 Rv<=Rp"); }
        { FditFreqSepConfig c = cfg; c.volume_radius = 33; CHECK(fdit_freq_sep_apply_rgb_f32(d_src,NULL,NULL,d_dst,d_ws,req,W,H,&c,NULL) == -2, "-2 Rv=33"); }
        { FditFreqSepConfig c = cfg; c.mid_clarity = NAN; CHECK(fdit_freq_sep_apply_rgb_f32(d_src,NULL,NULL,d_dst,d_ws,req,W,H,&c,NULL) == -2, "-2 NaN mid_clarity"); }
        { FditFreqSepConfig c = cfg; c.opacity = -0.1f;   CHECK(fdit_freq_sep_apply_rgb_f32(d_src,NULL,NULL,d_dst,d_ws,req,W,H,&c,NULL) == -2, "-2 neg opacity"); }
        { FditFreqSepConfig c = cfg; c.reserved0 = 1;     CHECK(fdit_freq_sep_apply_rgb_f32(d_src,NULL,NULL,d_dst,d_ws,req,W,H,&c,NULL) == -2, "-2 reserved0"); }
        CHECK(fdit_freq_sep_apply_rgb_f32(d_src, NULL, NULL, d_dst, NULL, req, W, H, &cfg, NULL) == -2, "-2 null ws");
        CHECK(fdit_freq_sep_apply_rgb_f32(d_src, NULL, NULL, d_dst, d_ws, req - 1, W, H, &cfg, NULL) == -2, "-2 undersized ws");
        CHECK(fdit_freq_sep_apply_rgb_f32(d_src, NULL, NULL, (float*)((char*)d_ws + 4), d_ws, req + n * 3 * sizeof(float), W, H, &cfg, NULL) != 0, "-2 dst/ws overlap");
        CHECK(fdit_freq_sep_apply_rgb_f32(d_src, d_skin, NULL, (float*)((char*)d_skin + 4), d_ws, req + n * 3 * sizeof(float) + n * sizeof(float), W, H, &cfg, NULL) != 0, "-2 dst/skin overlap");
    }

    /* ---- [1] exhaustive parity matrix ---- */
    {
        static const int DIMS[][2] = { {1,1}, {3,2}, {7,5}, {17,13}, {127,97}, {513,385}, {640,480} };
        static const int RADII[][2] = { {1,2}, {3,16}, {5,24}, {8,32} };
        double worst_ref = 0.0, worst_leg = 0.0;
        int combos = 0;

        for (int di = 0; di < 7; ++di) for (int ri = 0; ri < 4; ++ri)
        for (int lin = 0; lin <= 1; ++lin) for (int mm = 0; mm <= 1; ++mm)
        for (int ip = 0; ip <= 1; ++ip) for (int scene = 0; scene <= 1; ++scene) {
            const int W = DIMS[di][0], H = DIMS[di][1];
            const int Rp = RADII[ri][0], Rv = RADII[ri][1];
            const size_t n = (size_t)W * H, n3 = n * 3u;
            /* hostile scenes only up to 127x97 to keep the FP64 reference fast */
            if (scene == 1 && di >= 4) continue;

            std::vector<float> src;
            if (scene == 0) smooth_scene(W, H, lin != 0, src);
            else            hostile_scene(W, H, src);
            std::vector<float> skin, prot;
            if (mm) make_masks(W, H, skin, prot);

            FditFreqSepConfig cfg = dflt;
            cfg.pore_radius = Rp; cfg.volume_radius = Rv; cfg.input_is_linear = lin;

            upload(d_src, src);
            if (mm) { upload(d_skin, skin); upload(d_prot, prot); }
            const std::vector<float> poison = poison_vector(n3);

            std::vector<float> out_sol, out_leg;
            int rc_sol = -9, rc_leg = -9;
            for (int side = 0; side <= 1; ++side) {
                set_legacy(side);                             /* 0 = SoL, 1 = LEGACY */
                upload(d_src, src);                           /* restore input (in-place mutates it) */
                if (mm) { upload(d_skin, skin); upload(d_prot, prot); }
                upload(d_dst, poison);                        /* poison dst before EVERY call */
                float* dp = ip ? d_src : d_dst;                /* in-place dst == src */
                const int rc = fdit_freq_sep_apply_rgb_f32(
                    d_src, mm ? d_skin : NULL, mm ? d_prot : NULL, dp, d_ws, ws_req, W, H, &cfg, NULL);
                if (side == 0) rc_sol = rc; else rc_leg = rc;
                CU(cudaDeviceSynchronize());
                download(side == 0 ? out_sol : out_leg, dp, n3);
            }
            set_legacy(0);

            char msg[160];
            std::snprintf(msg, sizeof(msg), "parity rc W=%d H=%d Rp=%d Rv=%d", W, H, Rp, Rv);
            CHECK(rc_sol == 0 && rc_leg == 0, msg);

            std::vector<float> ref;
            cpu_reference(src, cfg, W, H, mm ? &skin : NULL, mm ? &prot : NULL, ref);

            int nm_ref = 0, nm_leg = 0;
            const double e_ref = cmp_pair(out_sol, ref, &nm_ref);
            const double e_leg = cmp_pair(out_sol, out_leg, &nm_leg);
            if (!(e_ref <= 2e-5 && nm_ref == 0)) {
                std::printf("FAIL vs-ref W=%d H=%d Rp=%d Rv=%d lin=%d mm=%d ip=%d sc=%d max=%.6g nan=%d @%d\n",
                            W, H, Rp, Rv, lin, mm, ip, scene, e_ref, nm_ref, __LINE__); ++g_fail;
            } else ++g_pass;
            if (!(e_leg <= 2e-5 && nm_leg == 0)) {
                std::printf("FAIL vs-leg W=%d H=%d Rp=%d Rv=%d lin=%d mm=%d ip=%d sc=%d max=%.6g nan=%d @%d\n",
                            W, H, Rp, Rv, lin, mm, ip, scene, e_leg, nm_leg, __LINE__); ++g_fail;
            } else ++g_pass;

            /* protect-locked pixels must be bitwise exact vs the source bits */
            if (mm) {
                int locked_bits_ok = 1;
                for (size_t i = 0; i < n; ++i) {
                    const float pv = prot[i];
                    if (!std::isfinite(pv) || pv < cfg.protect_thresh) continue;
                    for (int c = 0; c < 3; ++c) {
                        if (fbits(out_sol[i * 3 + c]) != fbits(src[i * 3 + c])) locked_bits_ok = 0;
                    }
                }
                CHECK(locked_bits_ok != 0, "protect-locked pixels bitwise exact");
            }

            worst_ref = std::max(worst_ref, e_ref);
            worst_leg = std::max(worst_leg, e_leg);
            ++combos;
        }
        std::printf("parity matrix: %d combos, worst vs-ref=%.6g worst vs-legacy=%.6g\n", combos, worst_ref, worst_leg);
    }

    /* ---- [2] opacity == 0.0f bitwise exact passthrough incl. NaN payloads ---- */
    {
        const int W = 64, H = 48; const size_t n = (size_t)W * H, n3 = n * 3u;
        std::vector<float> src; hostile_scene(W, H, src);      /* NaN/Inf/1e38 payloads */
        FditFreqSepConfig cfg = dflt; cfg.opacity = 0.0f;
        upload(d_src, src);
        const std::vector<float> poison = poison_vector(n3);

        /* out-of-place: dst must become a bitwise copy of src (D2D memcpy path) */
        upload(d_dst, poison);                                 /* poison before the call */
        set_legacy(0);
        CHECK(fdit_freq_sep_apply_rgb_f32(d_src, NULL, NULL, d_dst, d_ws, ws_req, W, H, &cfg, NULL) == 0, "op0 out-of-place rc");
        CU(cudaDeviceSynchronize());
        std::vector<float> out_sol; download(out_sol, d_dst, n3);
        int nm0 = 0;
        CHECK(out_sol.size() == n3 && cmp_pair(out_sol, src, &nm0) == 0.0 && nm0 == 0,
              "op0 out-of-place bitwise == src incl. NaN payloads");

        /* in-place: dst == src must be an exact 0-ULP no-op */
        upload(d_dst, poison);
        set_legacy(0);
        CHECK(fdit_freq_sep_apply_rgb_f32(d_src, NULL, NULL, d_src, d_ws, ws_req, W, H, &cfg, NULL) == 0, "op0 in-place rc");
        CU(cudaDeviceSynchronize());
        std::vector<float> out_ip; download(out_ip, d_src, n3);
        int nm = 0;
        CHECK(cmp_pair(out_ip, src, &nm) == 0.0 && nm == 0, "op0 in-place no-op bitwise");

        /* legacy cross-check: identical bitwise results */
        upload(d_src, src); upload(d_dst, poison); set_legacy(1);
        CHECK(fdit_freq_sep_apply_rgb_f32(d_src, NULL, NULL, d_dst, d_ws, ws_req, W, H, &cfg, NULL) == 0, "op0 legacy rc");
        CU(cudaDeviceSynchronize());
        std::vector<float> out_leg; download(out_leg, d_dst, n3);
        CHECK(cmp_pair(out_leg, out_sol, &nm) == 0.0 && nm == 0, "op0 legacy == SoL bitwise");
        set_legacy(0);
    }

    /* ---- [3] CUDA Graph capture/replay bit-exactness on a non-null stream ---- */
    {
        const int W = 96, H = 64; const size_t n = (size_t)W * H, n3 = n * 3u;
        std::vector<float> src; smooth_scene(W, H, false, src);
        std::vector<float> skin, prot; make_masks(W, H, skin, prot);
        FditFreqSepConfig cfg = dflt;                          /* default Rp=3 Rv=16 */
        upload(d_src, src); upload(d_skin, skin); upload(d_prot, prot);
        const std::vector<float> poison = poison_vector(n3);

        cudaStream_t stream; CU(cudaStreamCreate(&stream));

        /* eager reference run on the non-null stream */
        set_legacy(0);
        upload(d_dst, poison);                                 /* poison before eager */
        CHECK(fdit_freq_sep_apply_rgb_f32(d_src, d_skin, d_prot, d_dst, d_ws, ws_req, W, H, &cfg, stream) == 0, "graph eager rc");
        CU(cudaStreamSynchronize(stream));
        std::vector<float> eager; download(eager, d_dst, n3);

        /* capture */
        upload(d_dst, poison);                                 /* poison before capture */
        cudaGraph_t graph; cudaGraphExec_t exec;
        CU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        const int rc_cap = fdit_freq_sep_apply_rgb_f32(d_src, d_skin, d_prot, d_dst, d_ws, ws_req, W, H, &cfg, stream);
        CHECK(rc_cap == 0, "graph capture rc");
        CU(cudaStreamEndCapture(stream, &graph));
        CU(cudaGraphInstantiate(&exec, graph, NULL, NULL, 0));

        /* replay twice; each replay must be bitwise identical to eager */
        for (int rep = 0; rep < 2; ++rep) {
            upload(d_dst, poison);                             /* poison before every replay */
            CU(cudaGraphLaunch(exec, stream));
            CU(cudaStreamSynchronize(stream));
            std::vector<float> got; download(got, d_dst, n3);
            CHECK(got.size() == eager.size(), "graph replay size");
            const int same = got.size() == eager.size() &&
                             std::memcmp(got.data(), eager.data(), got.size() * sizeof(float)) == 0;
            CHECK(same != 0, "graph replay memcmp == eager (bit-exact)");
            if (rep == 1) {                                    /* replay determinism */
                upload(d_dst, poison);
                CU(cudaGraphLaunch(exec, stream));
                CU(cudaStreamSynchronize(stream));
                std::vector<float> got2; download(got2, d_dst, n3);
                CHECK(got2.size() == got.size() &&
                      std::memcmp(got2.data(), got.data(), got.size() * sizeof(float)) == 0,
                      "graph replay deterministic across replays");
            }
        }

        CU(cudaGraphExecDestroy(exec)); CU(cudaGraphDestroy(graph));
        CU(cudaStreamDestroy(stream));
    }

    /* ---- [4] 26MP VRAM leak check: warm up once, then delta == 0 over 3 cycles ---- */
    const int BW = 6240, BH = 4160;                            /* ~26 MP */
    const size_t BN = (size_t)BW * BH;
    float *b_src = NULL, *b_dst = NULL, *b_ws = NULL, *b_skin = NULL, *b_prot = NULL;
    CU(cudaMalloc((void**)&b_src,  BN * 3 * sizeof(float)));
    CU(cudaMalloc((void**)&b_dst,  BN * 3 * sizeof(float)));
    CU(cudaMalloc((void**)&b_ws,   BN * 4 * sizeof(float)));
    CU(cudaMalloc((void**)&b_skin, BN * sizeof(float)));
    CU(cudaMalloc((void**)&b_prot, BN * sizeof(float)));
    const size_t b_ws_req = BN * 4 * sizeof(float);
    CU(cudaMemset(b_src, 0x3E, BN * 3 * sizeof(float)));       /* nonzero populate pattern */
    CU(cudaMemset(b_dst, 0x00, BN * 3 * sizeof(float)));
    CU(cudaMemset(b_skin, 0x3E, BN * sizeof(float)));
    CU(cudaMemset(b_prot, 0x00, BN * sizeof(float)));
    CU(cudaDeviceSynchronize());

    {
        FditFreqSepConfig cfg = dflt;                          /* default Rp=3 Rv=16 */
        set_legacy(0);
        CHECK(fdit_freq_sep_apply_rgb_f32(b_src, NULL, NULL, b_dst, b_ws, b_ws_req, BW, BH, &cfg, NULL) == 0, "26MP warmup rc");
        CU(cudaDeviceSynchronize());                           /* warm up ONCE before measuring */

        size_t free_a = 0, tot_a = 0; CU(cudaMemGetInfo(&free_a, &tot_a));
        for (int c = 0; c < 3; ++c) {                          /* 3 repeated cycles */
            CHECK(fdit_freq_sep_apply_rgb_f32(b_src, NULL, NULL, b_dst, b_ws, b_ws_req, BW, BH, &cfg, NULL) == 0, "26MP cycle rc");
            CU(cudaDeviceSynchronize());
        }
        size_t free_b = 0, tot_b = 0; CU(cudaMemGetInfo(&free_b, &tot_b));
        const long long delta = (long long)free_b - (long long)free_a;
        std::printf("26MP warm 3-cycle VRAM delta: %lld bytes\n", delta);
        CHECK(delta == 0, "zero VRAM leak across 3 warm cycles after warmup");
    }

    /* ---- [5] interleaved ABBA 26MP benchmark: legacy vs SoL on 3 configs ---- */
    {
        auto time_one = [&](const float* s, float* d, const FditFreqSepConfig* cfg) -> double {
            cudaEvent_t e0, e1; CU(cudaEventCreate(&e0)); CU(cudaEventCreate(&e1));
            CU(cudaEventRecord(e0));
            const int rc = fdit_freq_sep_apply_rgb_f32(s, b_skin, b_prot, d, b_ws, b_ws_req, BW, BH, cfg, NULL);
            CHECK(rc == 0, "bench rc");
            CU(cudaEventRecord(e1)); CU(cudaEventSynchronize(e1));
            float ms = 0.0f; CU(cudaEventElapsedTime(&ms, e0, e1));
            CU(cudaEventDestroy(e0)); CU(cudaEventDestroy(e1));
            return (double)ms;
        };

        auto run_abba = [&](const char* label, const FditFreqSepConfig* cfg, int in_place) {
            float* dp = in_place ? b_src : b_dst;              /* dst == src in-place config */
            double leg_acc = 0.0, sol_acc = 0.0; int leg_n = 0, sol_n = 0;
            for (int round = 0; round < 8; ++round) {          /* 2 warmup + 6 timed ABBA blocks */
                set_legacy(1);
                const double tA = time_one(b_src, dp, cfg);            /* LEGACY */
                set_legacy(0);
                const double tB = time_one(b_src, dp, cfg);            /* SoL    */
                const double tC = time_one(b_src, dp, cfg);            /* SoL    */
                set_legacy(1);
                const double tD = time_one(b_src, dp, cfg);            /* LEGACY */
                set_legacy(0);
                if (round >= 2) { leg_acc += tA + tD; leg_n += 2; sol_acc += tB + tC; sol_n += 2; }
            }
            CHECK(leg_n == 12 && sol_n == 12, "ABBA sample count == 12/side");
            const double leg_ms = leg_acc / 12.0;               /* divide sum by 12.0 */
            const double sol_ms = sol_acc / 12.0;
            std::printf("ABBA %s 26MP: legacy %.3f ms vs SoL %.3f ms (%.2fx)\n",
                        label, leg_ms, sol_ms, leg_ms > 0.0 ? leg_ms / sol_ms : 0.0);
            CHECK(sol_ms < leg_ms, "SoL faster than legacy");
        };

        FditFreqSepConfig cfg1 = dflt;                         /* default Rp=3 Rv=16 */
        FditFreqSepConfig cfg2 = dflt; cfg2.pore_radius = 3; cfg2.volume_radius = 16;
        FditFreqSepConfig cfg3 = dflt; cfg3.pore_radius = 8; cfg3.volume_radius = 32;   /* O(1) max radius */

        run_abba("Rp=3 Rv=16 out-of-place", &cfg1, 0);
        run_abba("Rp=3 Rv=16 skin+prot in-place", &cfg2, 1);
        run_abba("Rp=8 Rv=32 out-of-place", &cfg3, 0);
    }

    CU(cudaFree(b_src)); CU(cudaFree(b_dst)); CU(cudaFree(b_ws));
    CU(cudaFree(b_skin)); CU(cudaFree(b_prot));
    CU(cudaFree(d_src)); CU(cudaFree(d_dst)); CU(cudaFree(d_ws));
    CU(cudaFree(d_skin)); CU(cudaFree(d_prot));

    std::printf("RESULT: %d pass / %d fail\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
