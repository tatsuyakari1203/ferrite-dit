/* Ferrite-DiT Wave FD-W24a — test_optical_sculpt.cpp
 * Standalone verification suite for the V7 Zero-Silhouette-Mask Optical 3D Sculpt engine
 * (fdit_optical_sculpt). Covers every contract item:
 *   - POD layout pins (sizeof == 64 / alignof == 4) + documented defaults + NULL-safe no-op
 *   - API validation codes (-1 NULL required args, -2 dims/cfg/alignment/partial-overlap)
 *   - Exact 0-ULP passthrough at opacity == 0 (bit patterns compared as uint32_t; NaN/Inf/
 *     3e38f survive untouched; dst == src is a zero-cost no-op)
 *   - CPU golden parity <= 5e-5 over the full pipeline (sRGB decode, OKLab extract, separable
 *     replicate-padded box guided filter, r^4 vignette, edge-stopping fabric relief, face dodge,
 *     anti-veil toe, knee roll-off + min(L0,L_toe) floor, 22-iter chroma gamut bisection,
 *     display-domain opacity blend), including non-finite input sanitization parity
 *   - ZERO silhouette halo jump invariant on a synthetic step-edge disk: |outer_ring - far_ring|
 *     < 0.015 EV (log2 luminance ratio) with the relief term fully active — outside a bright-on-
 *     dark step edge the guided base layer can only sit ABOVE the local value (dL_rel <= 0), so
 *     the lift-only relief branch contributes exact zeros and no mask-coupled ring can form
 *   - Exact 0.00 deg OKLab hue lock on saturated chroma (chroma direction preserved by the single
 *     bisected scale s; angle drift asserted < 0.01 deg computed in double precision)
 *   - Bright-white non-compression floor: with all-ev-nonneg config every pixel satisfies
 *     OKLab L_out >= L_in - tol (the max(L_roll, min(L0,L_toe)) floor) and highlights never burn down
 *   - In-place (dst == src) bitwise identical to out-of-place (uint32 pattern compare)
 *   - Poisoned-output coverage: dst pre-poisoned with the 0xFFFFFFFF NaN pattern before every
 *     compute apply; no NaN may survive when inputs sanitize to finite values
 *   - 0 B VRAM leak: warm up once, then assert cudaMemGetInfo delta == 0 across 3 repeated cycles
 *   - 26MP (6240x4160) latency bench < 8.5 ms (mean of 5 event-timed iterations after warmup)
 * CUDA test hygiene honored throughout: every kernel-facing buffer is cudaMalloc'd device memory
 * uploaded with cudaMemcpyHostToDevice (host vectors NEVER reach a kernel); every cudaMemcpy byte
 * count is an explicit sizeof(T) product; output buffers are poisoned before apply; the leak bench
 * warms up once before asserting delta == 0; NaN checks use std::isnan and NaN-bit comparisons use
 * uint32_t equality (never `x != NAN`).
 */

#include "fdit_optical_sculpt.h"

#include <cuda_runtime.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <cmath>
#include <cstdio>
#include <vector>

/* ------------------------------------------------------------------ */
/* Tiny check harness (house style). */
/* ------------------------------------------------------------------ */

static int g_checks = 0;
static int g_fails  = 0;
static int g_sec_base = 0;

#define CHECK(cond, msg)                                                        \
    do {                                                                        \
        ++g_checks;                                                             \
        if (!(cond)) { ++g_fails;                                               \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg)); }       \
    } while (0)

#define CUDA_OK(call)                                                           \
    do {                                                                        \
        cudaError_t e_ = (call);                                                \
        if (e_ != cudaSuccess) { ++g_fails;                                     \
            std::printf("CUDA FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__,      \
                        #call, cudaGetErrorString(e_)); }                       \
    } while (0)

static void sec_begin() { g_sec_base = g_fails; }
static void sec(const char* name) {
    std::printf("%s %s\n", (g_fails == g_sec_base) ? "PASS" : "FAIL", name);
}

/* Deterministic PRNG (splitmix64) — reproducible test imagery everywhere. */
static uint64_t fd_t_sm64(uint64_t* s) {
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
static float fd_t_unif(uint64_t* s) {                    /* [0,1) */
    return (float)((fd_t_sm64(s) >> 11) * (1.0 / 9007199254740992.0));
}

/* ------------------------------------------------------------------ */
/* Device buffer helpers — ALL kernel-facing memory is cudaMalloc'd here; host vectors are never */
/* passed to any kernel. Every transfer byte count carries an explicit sizeof(T) product.        */
/* ------------------------------------------------------------------ */

static float* dev_upload(const std::vector<float>& h) {
    float* d = nullptr;
    CUDA_OK(cudaMalloc(&d, h.size() * sizeof(float)));          /* explicit sizeof product */
    if (!h.empty()) CUDA_OK(cudaMemcpy(d, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
    return d;
}

static void dev_download(const float* d, std::vector<float>& h, size_t n) {
    h.assign(n, 0.0f);
    if (n) CUDA_OK(cudaMemcpy(h.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost));
}

/* Poison a device float buffer with the 0xFFFFFFFF byte pattern (== quiet-NaN float bits). */
static void dev_poison_nan(float* d, size_t n_floats) {
    CUDA_OK(cudaMemset(d, 0xFF, n_floats * sizeof(float)));     /* explicit sizeof product */
}

/* Upload raw bit patterns (uint32 view) into a device float buffer. */
static float* dev_upload_bits(const std::vector<uint32_t>& bits) {
    float* d = nullptr;
    CUDA_OK(cudaMalloc(&d, bits.size() * sizeof(uint32_t)));    /* == bits.size()*sizeof(float) */
    if (!bits.empty()) CUDA_OK(cudaMemcpy(d, bits.data(), bits.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    return d;
}

static void dev_download_bits(const float* d, std::vector<uint32_t>& bits, size_t n) {
    bits.assign(n, 0u);
    if (n) CUDA_OK(cudaMemcpy(bits.data(), d, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
}

/* ------------------------------------------------------------------ */
/* CPU golden reference — mirrors the device math line-for-line (same constants, same operation   */
/* order, same NaN-safe idioms). Host-only: runs on plain vectors, never touches CUDA.            */
/* ------------------------------------------------------------------ */

static const double FD_T_PI = 3.14159265358979323846;

static inline float t_clamp01(float v) {                 /* mirror fd_os_clamp01 */
    if (!std::isfinite(v)) return 0.0f;
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

/* Argument order pinned to the kernel helper: (e0, e1, x) — every call site passes (lo, hi, value). */
static inline float t_sstep(float e0, float e1, float x) {   /* mirror fd_os_sstep */
    float t = (x - e0) / (e1 - e0);
    t = t < 0.0f ? 0.0f : (t > 1.0f ? 1.0f : t);
    return t * t * (3.0f - 2.0f * t);
}

static inline float t_pow_fast(float x, float y) {           /* mirror fd_os_pow_fast */
    if (!(x > 0.0f)) return 0.0f;
    return exp2f(y * log2f(x));
}

static inline float t_srgb_to_linear(float c) {              /* mirror fd_os_srgb_to_linear */
    return c <= 0.04045f ? c * (1.0f / 12.92f)
                         : t_pow_fast((c + 0.055f) * (1.0f / 1.055f), 2.4f);
}

static inline float t_linear_to_srgb(float c) {              /* mirror fd_os_linear_to_srgb */
    return c <= 0.0031308f ? c * 12.92f
                           : 1.055f * t_pow_fast(c, 1.0f / 2.4f) - 0.055f;
}

static inline void t_oklab_fwd(float r, float g, float b, float& L, float& A, float& B) {
    float l = 0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b;
    float m = 0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b;
    float s = 0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b;
    l = cbrtf(l); m = cbrtf(m); s = cbrtf(s);
    L = 0.2104542553f * l + 0.7936177850f * m - 0.0040720468f * s;
    A = 1.9779984951f * l - 2.4285922050f * m + 0.4505937099f * s;
    B = 0.0259040371f * l + 0.7827717662f * m - 0.8086757660f * s;
}

static inline void t_oklab_inv(float L, float A, float B, float& r, float& g, float& b) {
    float l_ = L + 0.3963377774f * A + 0.2158037573f * B;
    float m_ = L - 0.1055613458f * A - 0.0638541728f * B;
    float s_ = L - 0.0894841775f * A - 1.2914855480f * B;
    float l = l_ * l_ * l_, m = m_ * m_ * m_, s = s_ * s_ * s_;
    r =  4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s;
    g = -1.2684380046f * l + 2.6097574011f * m - 0.3413193963f * s;
    b = -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s;
}

static inline bool t_gamut_ok(float L, float A, float B) {   /* mirror fd_os_gamut_ok */
    float r, g, b;
    t_oklab_inv(L, A, B, r, g, b);
    return r >= 0.0f && r <= 1.0f && g >= 0.0f && g <= 1.0f && b >= 0.0f && b <= 1.0f;
}

/* Separable replicate-padded box passes with exact divisor 1/(2R+1) and ascending tap order —
 * identical semantics to the SMEM kernels (every replicated boundary tap counts as its own term). */
static void t_box_h(const std::vector<float>& in, std::vector<float>& out, int W, int H, int R) {
    const float invn = 1.0f / (float)(2 * R + 1);
    out.assign(in.size(), 0.0f);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            float acc = 0.0f;
            for (int i = x - R; i <= x + R; ++i) {
                int cx = i < 0 ? 0 : (i >= W ? W - 1 : i);
                acc += in[(size_t)y * W + (size_t)cx];
            }
            out[(size_t)y * W + (size_t)x] = acc * invn;
        }
}

static void t_box_v(const std::vector<float>& in, std::vector<float>& out, int W, int H, int R) {
    const float invn = 1.0f / (float)(2 * R + 1);
    out.assign(in.size(), 0.0f);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            float acc = 0.0f;
            for (int j = y - R; j <= y + R; ++j) {
                int cy = j < 0 ? 0 : (j >= H ? H - 1 : j);
                acc += in[(size_t)cy * W + (size_t)x];
            }
            out[(size_t)y * W + (size_t)x] = acc * invn;
        }
}

struct GoldenOut {
    std::vector<float> rgb;         /* final display-domain output [H*W*3] */
};

/* Full pipeline golden: mirrors fd_os_k_hl_src / fd_os_k_boxv / fd_os_k_boxh_ab / fd_os_k_final. */
static GoldenOut cpu_golden(const std::vector<float>& src, const std::vector<float>* dodge,
                            int W, int H, const FditOpticalSculptConfig& cfg) {
    const size_t N = (size_t)W * (size_t)H;
    const int R = cfg.guided_radius;
    const int is_linear = cfg.input_is_linear;

    /* Pass 1/2a: extract L, L*L then horizontal box (mirror of the fused staging kernel). */
    std::vector<float> Lp(N), L2p(N);
    for (size_t p = 0; p < N; ++p) {
        float sr = t_clamp01(src[p * 3 + 0]);
        float sg = t_clamp01(src[p * 3 + 1]);
        float sb = t_clamp01(src[p * 3 + 2]);
        float lr = is_linear ? sr : t_srgb_to_linear(sr);
        float lg = is_linear ? sg : t_srgb_to_linear(sg);
        float lb = is_linear ? sb : t_srgb_to_linear(sb);
        float L, A, B;
        t_oklab_fwd(lr, lg, lb, L, A, B);
        Lp[p] = L; L2p[p] = L * L;
    }
    std::vector<float> hL, hL2;
    t_box_h(Lp, hL, W, H, R);
    t_box_h(L2p, hL2, W, H, R);

    /* Pass 2b: vertical composition -> var/a/b, then re-box (a,b). */
    std::vector<float> vL, vL2;             /* full 2D means of L and L*L */
    t_box_v(hL, vL, W, H, R);
    t_box_v(hL2, vL2, W, H, R);
    std::vector<float> av(N), bv(N), varP(N);
    for (size_t p = 0; p < N; ++p) {
        float m1 = vL[p], m2 = vL2[p];
        float var = m2 - m1 * m1; if (!(var > 0.0f)) var = 0.0f;      /* NaN-safe max(0,.) */
        float a = var / (var + cfg.guided_eps);
        av[p] = a; bv[p] = m1 - a * m1;                                /* b == mean_L - a*mean_L */
        varP[p] = var;
    }
    std::vector<float> ha, hb;
    t_box_h(av, ha, W, H, R);
    t_box_h(bv, hb, W, H, R);
    std::vector<float> ma(N), mb(N);
    t_box_v(ha, ma, W, H, R);
    t_box_v(hb, mb, W, H, R);

    /* Pass 3: fused reconstruct (mirror of fd_os_k_final). */
    GoldenOut go;
    go.rgb.assign(N * 3u, 0.0f);
    const float invW = 1.0f / (float)W, invH = 1.0f / (float)H;
    const float sig2 = cfg.vignette_sigma * cfg.vignette_sigma;

    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const size_t p = (size_t)y * W + (size_t)x;
            const float sr = t_clamp01(src[p * 3 + 0]);
            const float sg = t_clamp01(src[p * 3 + 1]);
            const float sb = t_clamp01(src[p * 3 + 2]);
            const float lr = is_linear ? sr : t_srgb_to_linear(sr);
            const float lg = is_linear ? sg : t_srgb_to_linear(sg);
            const float lb = is_linear ? sb : t_srgb_to_linear(sb);

            float L_in, A_in, B_in;
            t_oklab_fwd(lr, lg, lb, L_in, A_in, B_in);

            const float var_L = varP[p];
            const float L_base = ma[p] * L_in + mb[p];

            const float dx = (float)x * invW - cfg.vignette_cx;   /* contract: dx = x/W - cx */
            const float dy = (float)y * invH - cfg.vignette_cy;
            const float r2 = (dx * dx + dy * dy) / sig2;
            const float ev_vig = cfg.vignette_ev * fminf(1.0f, r2 * r2);

            /* Mirror of the kernel's dual edge guard: direct var_L smoothstep PLUS the eps-adaptive
             * 2R-radius mean_a gate (lo = 0.30*vlo/(vlo+eps), hi = 0.40*vhi/(vhi+eps) — same constants
             * as FD_OS_MA_GATE_*_C) so the (R,2R] base-layer shoulder band can never emit a mask-coupled
             * ring while smooth fabric keeps relief alive — identical branch structure to fd_os_k_final. */
            const float ma_g_lo = 0.30f * cfg.var_edge_lo / (cfg.var_edge_lo + cfg.guided_eps);
            const float ma_g_hi = 0.40f * cfg.var_edge_hi / (cfg.var_edge_hi + cfg.guided_eps);
            const float ma_gate = 1.0f - t_sstep(ma_g_lo, ma_g_hi, ma[p]);
            const float edge_smooth = (1.0f - t_sstep(cfg.var_edge_lo, cfg.var_edge_hi, var_L)) * ma_gate;
            const float w_fabric = t_sstep(0.05f, 0.16f, L_in) * (1.0f - t_sstep(0.45f, 0.65f, L_in));
            const float dL_rel = tanhf((L_in - L_base) / 0.055f);
            const float lift_pos = fmaxf(0.0f, dL_rel) * 0.25f;
            const float ev_relief = cfg.relief_strength * edge_smooth * (w_fabric * dL_rel + (1.0f - w_fabric) * lift_pos);

            float ev_face = 0.0f;
            if (dodge != nullptr) {
                float dv = (*dodge)[p];
                if (!std::isfinite(dv)) dv = 0.0f; else if (dv < 0.0f) dv = 0.0f;
                ev_face = dv * (1.0f - t_sstep(0.83f, 0.93f, L_in));
            }

            const float ev_mid = cfg.global_mid_ev * t_sstep(0.15f, 0.45f, L_in)
                               * (1.0f - t_sstep(0.75f, 0.90f, L_in));

            float ev = ev_vig + ev_mid + ev_relief + ev_face;
            ev = ev < -1.5f ? -1.5f : (ev > 1.5f ? 1.5f : ev);

            float L_db = L_in * exp2f(ev / 3.0f);
            L_db = L_db < 0.0f ? 0.0f : (L_db > 1.15f ? 1.15f : L_db);

            const float tnorm = L_db / 0.10f;
            float L_toe = L_db - cfg.k_toe * L_db * expf(-(tnorm * tnorm));
            if (!(L_toe > 0.0f)) L_toe = 0.0f;

            const float span = fmaxf(0.08f, cfg.L_max - cfg.L_knee);
            float L_roll;
            if (L_toe > cfg.L_knee) L_roll = cfg.L_knee + span * tanhf((L_toe - cfg.L_knee) / span);
            else                    L_roll = L_toe;
            const float floor_min = fminf(L_in, L_toe);
            const float L_out = fmaxf(L_roll, floor_min);

            /* Hoisted fixed-L chroma gamut bisection — identical branch structure to the kernel:
             * bracket tightened to [0, 1] so no negative scale can ever flip the chroma sign (~180 deg
             * hue flip); s == 0 is exact gray and always in gamut. */
            float s_chroma;
            if (t_gamut_ok(L_out, A_in, B_in)) {
                s_chroma = 1.0f;                            /* full chroma fits gamut exactly */
            } else {
                float lo = 0.0f, hi = 1.0f;
                for (int i = 0; i < 22; ++i) {
                    const float mid = 0.5f * (lo + hi);
                    if (t_gamut_ok(L_out, mid * A_in, mid * B_in)) lo = mid; else hi = mid;
                }
                s_chroma = lo;                              /* last verified-valid scale in [0,1] */
            }

            float vr, vg, vb;
            t_oklab_inv(L_out, s_chroma * A_in, s_chroma * B_in, vr, vg, vb);
            vr = t_clamp01(vr); vg = t_clamp01(vg); vb = t_clamp01(vb);
            if (!is_linear) { vr = t_linear_to_srgb(vr); vg = t_linear_to_srgb(vg); vb = t_linear_to_srgb(vb); }

            const float inv_op = 1.0f - cfg.opacity;
            go.rgb[p * 3 + 0] = sr * inv_op + vr * cfg.opacity;
            go.rgb[p * 3 + 1] = sg * inv_op + vg * cfg.opacity;
            go.rgb[p * 3 + 2] = sb * inv_op + vb * cfg.opacity;
        }
    }
    return go;
}

/* Rec.709 linear luminance of a display-domain RGB triple (decode when !is_linear). */
static inline float lin_lum_of(float r, float g, float b, bool is_linear) {
    r = t_clamp01(r); g = t_clamp01(g); b = t_clamp01(b);
    if (!is_linear) { r = t_srgb_to_linear(r); g = t_srgb_to_linear(g); b = t_srgb_to_linear(b); }
    return 0.2126f * r + 0.7152f * g + 0.0722f * b;
}

/* ------------------------------------------------------------------ */
/* Imagery builders. */
/* ------------------------------------------------------------------ */

/* Random structured image with scattered extreme bit patterns injected (sanitize-parity stress). */
static std::vector<float> build_stress_image(int W, int H, uint64_t seed) {
    uint64_t s = seed;
    std::vector<uint32_t> bits((size_t)W * H * 3u);
    for (size_t i = 0; i < bits.size(); ++i) {
        float v = fd_t_unif(&s);
        /* structured component so gradients/edges exist too */
        float u = (float)((i / 3) % (unsigned)W) / (float)W;
        float w = (float)((i / 3) / (unsigned)W) / (float)H;
        v = 0.5f * v + 0.3f * u + 0.2f * w;
        uint32_t b; memcpy(&b, &v, 4); bits[i] = b;
    }
    /* Inject hostile patterns at deterministic strides: NaN, +-Inf, huge finite, negatives, >1. */
    const uint32_t hostile[] = { 0x7fc01234u, 0x7f800000u, 0xff800000u, 0x7e967699u,
                                 0xbf000000u, 0x3fd9999au /*1.7*/, 0x7fc00000u };
    size_t stride = bits.size() / 97u + 1u;
    for (size_t i = 0, k = 0; i < bits.size(); i += stride, ++k) bits[i] = hostile[k % 7u];
    std::vector<float> out(bits.size());
    memcpy(out.data(), bits.data(), bits.size() * sizeof(uint32_t));   /* explicit sizeof product */
    return out;
}

/* Synthetic step-edge disk: bright subject on dark flat background (hard edge == max variance). */
static std::vector<float> build_step_edge_disk(int W, int H, int cx, int cy, int radius,
                                               float bg_enc, float subj_enc) {
    std::vector<float> img((size_t)W * H * 3u);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            const long dx = x - cx, dy = y - cy;
            const bool inside = (dx * dx + dy * dy) <= (long)radius * radius;
            const float v = inside ? subj_enc : bg_enc;
            size_t p = ((size_t)y * W + x) * 3u;
            img[p + 0] = v; img[p + 1] = v; img[p + 2] = v;
        }
    return img;
}

/* Saturated chroma patch grid for the hue-lock probe. */
static std::vector<float> build_sat_image(int W, int H) {
    static const float palette[][3] = {
        { 0.95f, 0.25f, 0.15f }, { 0.20f, 0.60f, 0.95f }, { 0.90f, 0.85f, 0.20f },
        { 0.55f, 0.15f, 0.85f }, { 0.15f, 0.90f, 0.55f }, { 0.98f, 0.45f, 0.75f },
        { 0.85f, 0.35f, 0.10f }, { 0.30f, 0.85f, 0.90f },
    };
    std::vector<float> img((size_t)W * H * 3u);
    const int cols = 4, rows = 2;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            int pi = (y / (H / rows)) % rows;
            int pj = (x / (W / cols)) % cols;
            int idx = pi * cols + pj;                       /* 0..7 patch identity */
            const float* c = palette[idx];
            size_t p = ((size_t)y * W + x) * 3u;
            img[p + 0] = c[0]; img[p + 1] = c[1]; img[p + 2] = c[2];
        }
    return img;
}

/* Bright-patch image for the non-compression floor probe (deterministic dither inside patch). */
static std::vector<float> build_bright_image(int W, int H, uint64_t seed) {
    uint64_t s = seed;
    std::vector<float> img((size_t)W * H * 3u);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            const bool patch = (x >= W / 4 && x < W / 2 && y >= H / 4 && y < H / 2);
            const float base = patch ? (float)(0.93 + fd_t_unif(&s) * 0.04) : (float)(0.33 + fd_t_unif(&s) * 0.04);
            size_t p = ((size_t)y * W + x) * 3u;
            img[p + 0] = base; img[p + 1] = base * 0.98f; img[p + 2] = base * 0.96f;
        }
    return img;
}

/* ------------------------------------------------------------------ */
/* main. */
/* ------------------------------------------------------------------ */

int main() {
    /* ---- layout pins & defaults (pure host — always run) ---- */
    sec_begin();
    static_assert(sizeof(FditOpticalSculptConfig) == 64, "sz");
    static_assert(alignof(FditOpticalSculptConfig) == 4, "al");
    CHECK(sizeof(FditOpticalSculptConfig) == 64 && alignof(FditOpticalSculptConfig) == 4, "layout");

    FditOpticalSculptConfig dflt;
    fdit_optical_sculpt_default_config(&dflt);
    CHECK(dflt.vignette_ev == -0.22f && dflt.vignette_cx == 0.5f && dflt.vignette_cy == 0.45f &&
          dflt.vignette_sigma == 0.70f && dflt.global_mid_ev == 0.032f && dflt.k_toe == 0.11f &&
          dflt.relief_strength == 1.15f && dflt.guided_eps == 0.0028f && dflt.guided_radius == 16 &&
          dflt.var_edge_lo == 0.0014f && dflt.var_edge_hi == 0.0060f && dflt.L_knee == 0.775f &&
          dflt.L_max == 0.966f && dflt.opacity == 1.0f && dflt.input_is_linear == 0 &&
          dflt.reserved0 == 0, "defaults");
    fdit_optical_sculpt_default_config(NULL);                        /* NULL-safe no-op */
    sec("layout+defaults");

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count == 0) {
        std::printf("SKIP: no CUDA device — GPU-dependent sections not executed\n");
        std::printf("TOTAL checks=%d fails=%d\n", g_checks, g_fails);
        return g_fails ? 1 : 0;
    }

    /* ---- validation codes (all probes rejected BEFORE any CUDA deref/copy work) ---- */
    sec_begin();
    {
        const int TW = 64, TH = 48;
        const size_t TN = (size_t)TW * TH;
        float* src = dev_upload(std::vector<float>(TN * 3u, 0.5f));   /* device buffers only */
        float* dst = dev_upload(std::vector<float>(TN * 3u, 0.0f));
        float* dod = dev_upload(std::vector<float>(TN, 0.2f));

        CHECK(fdit_optical_sculpt_apply_rgb_f32(NULL, NULL, dst, TW, TH, &dflt, NULL) == -1, "-1 null src");
        CHECK(fdit_optical_sculpt_apply_rgb_f32(src, NULL, NULL, TW, TH, &dflt, NULL) == -1, "-1 null dst");
        CHECK(fdit_optical_sculpt_apply_rgb_f32(src, NULL, dst, TW, TH, NULL, NULL) == -1, "-1 null cfg");

        CHECK(fdit_optical_sculpt_apply_rgb_f32(src, NULL, dst, 0, TH, &dflt, NULL) == -2, "-2 zero width");
        CHECK(fdit_optical_sculpt_apply_rgb_f32(src, NULL, dst, TW, -7, &dflt, NULL) == -2, "-2 neg height");
        CHECK(fdit_optical_sculpt_apply_rgb_f32(src, NULL, dst, INT32_MAX, INT32_MAX, &dflt, NULL) == -2, "-2 overflow dims");

        /* misaligned device pointers (+1 byte still inside the real allocation) -> -2 */
        CHECK(fdit_optical_sculpt_apply_rgb_f32((const float*)((const char*)src + 1), NULL, dst, TW, TH, &dflt, NULL) == -2, "-2 misaligned src");
        CHECK(fdit_optical_sculpt_apply_rgb_f32(src, NULL, (float*)((char*)dst + 1), TW, TH, &dflt, NULL) == -2, "-2 misaligned dst");
        CHECK(fdit_optical_sculpt_apply_rgb_f32(src, (const float*)((const char*)dod + 1), dst, TW, TH, &dflt, NULL) == -2, "-2 misaligned dodge");

        /* partial overlap probes -> -2 (exact in-place aliasing stays legal; checked later) */
        CHECK(fdit_optical_sculpt_apply_rgb_f32(src, NULL, (float*)((char*)src + 4 * sizeof(float)), TW, TH, &dflt, NULL) == -2, "-2 partial overlap dst/src");
        CHECK(fdit_optical_sculpt_apply_rgb_f32(src, dod, (float*)((char*)dod + sizeof(float)), TW, TH, &dflt, NULL) == -2, "-2 partial overlap dodge/dst");

        /* cfg range mutations -> -2 (each field pushed outside its documented closed range) */
        struct Mut { const char* name; void (*fn)(FditOpticalSculptConfig*); };
        auto m_vig_lo   = [](FditOpticalSculptConfig* c) { c->vignette_ev = -1.6f; };
        auto m_vig_nan  = [](FditOpticalSculptConfig* c) { c->vignette_ev = NAN; };
        auto m_cx_hi    = [](FditOpticalSculptConfig* c) { c->vignette_cx = 1.5f; };
        auto m_sig_lo   = [](FditOpticalSculptConfig* c) { c->vignette_sigma = 0.2f; };
        auto m_mid_hi   = [](FditOpticalSculptConfig* c) { c->global_mid_ev = 0.4f; };
        auto m_toe_neg  = [](FditOpticalSculptConfig* c) { c->k_toe = -0.1f; };
        auto m_rel_hi   = [](FditOpticalSculptConfig* c) { c->relief_strength = 2.5f; };
        auto m_eps_lo   = [](FditOpticalSculptConfig* c) { c->guided_eps = 1e-5f; };
        auto m_rad_lo   = [](FditOpticalSculptConfig* c) { c->guided_radius = 3; };
        auto m_rad_hi   = [](FditOpticalSculptConfig* c) { c->guided_radius = 33; };
        auto m_vlo_hi   = [](FditOpticalSculptConfig* c) { c->var_edge_lo = 0.03f; };
        auto m_vhi_lo   = [](FditOpticalSculptConfig* c) { c->var_edge_hi = 1e-4f; };
        auto m_ord      = [](FditOpticalSculptConfig* c) { c->var_edge_lo = 0.01f; c->var_edge_hi = 0.001f; };
        auto m_knee     = [](FditOpticalSculptConfig* c) { c->L_knee = 0.95f; };
        auto m_lmax     = [](FditOpticalSculptConfig* c) { c->L_max = NAN; };
        auto m_op_inf   = [](FditOpticalSculptConfig* c) { c->opacity = INFINITY; };
        auto m_lin      = [](FditOpticalSculptConfig* c) { c->input_is_linear = 2; };
        auto m_res      = [](FditOpticalSculptConfig* c) { c->reserved0 = 7; };
        auto m_knee_max = [](FditOpticalSculptConfig* c) { c->L_knee = 0.88f; c->L_max = 0.87f; };  /* both in range but knee >= max */
        const Mut muts[] = {
            { "vig lo", m_vig_lo }, { "vig NaN", m_vig_nan }, { "cx hi", m_cx_hi }, { "sig lo", m_sig_lo },
            { "mid hi", m_mid_hi }, { "toe neg", m_toe_neg }, { "rel hi", m_rel_hi }, { "eps lo", m_eps_lo },
            { "rad lo", m_rad_lo }, { "rad hi", m_rad_hi }, { "vlo hi", m_vlo_hi }, { "vhi lo", m_vhi_lo },
            { "vlo>vhi order", m_ord }, { "knee hi", m_knee }, { "lmax NaN", m_lmax },
            { "op Inf", m_op_inf }, { "linear enum", m_lin }, { "reserved!=0", m_res },
            { "knee>=lmax", m_knee_max },
        };
        for (const Mut& m : muts) {
            FditOpticalSculptConfig bad = dflt;
            m.fn(&bad);
            char msg[128]; std::snprintf(msg, sizeof(msg), "-2 cfg mutation: %s", m.name);
            CHECK(fdit_optical_sculpt_apply_rgb_f32(src, NULL, dst, TW, TH, &bad, NULL) == -2, msg);
        }

        CUDA_OK(cudaFree(src)); CUDA_OK(cudaFree(dst)); CUDA_OK(cudaFree(dod));
    }
    sec("validation codes");

    /* ---- exact 0-ULP passthrough at opacity == 0 (bit patterns via uint32_t) ---- */
    sec_begin();
    {
        const int TW = 83, TH = 61;                       /* odd dims: partial tiles everywhere */
        const size_t N3 = (size_t)TW * TH * 3u;
        uint64_t s = 12345;
        std::vector<uint32_t> bits(N3);
        for (size_t i = 0; i < N3; ++i) {
            float v = fd_t_unif(&s);
            uint32_t b; memcpy(&b, &v, 4); bits[i] = b;
        }
        /* sprinkle hostile bit patterns — they must survive the passthrough copy untouched */
        bits[0] = 0x7fc01234u; bits[1] = 0x7f800000u; bits[2] = 0xff800000u;
        bits[N3 / 2] = 0x7e967699u; bits[N3 - 1] = 0x7fa00000u;

        float* src = dev_upload_bits(bits);
        float* dst = dev_upload_bits(std::vector<uint32_t>(N3, 0u));

        FditOpticalSculptConfig pcfg = dflt;
        pcfg.opacity = 0.0f;                              /* <= 0 -> raw D2D bit copy */
        CHECK(fdit_optical_sculpt_apply_rgb_f32(src, NULL, dst, TW, TH, &pcfg, NULL) == 0, "passthrough rc==0");

        std::vector<uint32_t> got;
        dev_download_bits(dst, got, N3);
        CHECK(got == bits, "passthrough 0-ULP bit-exact (uint32 pattern compare incl. NaN bits)");

        /* semantic spot checks with std::isnan / isinf (never `x != NAN`) */
        float f_nan, f_pinf, f_ninf, f_huge;
        memcpy(&f_nan,  &got[0],       sizeof(float));
        memcpy(&f_pinf, &got[1],       sizeof(float));
        memcpy(&f_ninf, &got[2],       sizeof(float));
        memcpy(&f_huge, &got[N3 / 2],  sizeof(float));
        CHECK(std::isnan(f_nan) && std::isinf(f_pinf) && f_pinf > 0.0f &&
              std::isinf(f_ninf) && f_ninf < 0.0f && std::isfinite(f_huge),
              "passthrough hostile patterns preserved");

        /* dst == src passthrough is a zero-cost no-op returning success */
        CHECK(fdit_optical_sculpt_apply_rgb_f32(src, NULL, src, TW, TH, &pcfg, NULL) == 0, "passthrough in-place no-op rc==0");

        /* negative opacity is out of the documented [0,1] range -> rejected before passthrough */
        FditOpticalSculptConfig ncfg = dflt; ncfg.opacity = -0.5f;
        CHECK(fdit_optical_sculpt_apply_rgb_f32(src, NULL, dst, TW, TH, &ncfg, NULL) == -2, "-2 negative opacity rejected");

        CUDA_OK(cudaFree(src)); CUDA_OK(cudaFree(dst));
    }
    sec("passthrough 0-ULP");

    /* ---- CPU golden parity <= 5e-5 (two configs + dodge plane + poison coverage) ---- */
    sec_begin();
    {
        const int W = 97, H = 65;                         /* odd sizes stress replicate padding */
        const size_t N = (size_t)W * H, N3 = N * 3u;

        std::vector<float> src = build_stress_image(W, H, 777u);
        std::vector<float> dod(N);
        {   /* dodge plane with negatives/NaN/large positives inside a face-ish rectangle */
            uint64_t s = 99;
            for (size_t p = 0; p < N; ++p) {
                int x = (int)(p % (size_t)W), y = (int)(p / (size_t)W);
                dod[p] = (x >= 30 && x < 70 && y >= 20 && y < 45) ? (float)(fd_t_unif(&s) * 0.8) : -0.3f;
            }
            dod[5] = NAN; dod[17] = INFINITY; dod[N - 1] = 2.5f;
        }

        float* d_src = dev_upload(src);
        float* d_dod = dev_upload(dod);
        float* d_dst = dev_upload(std::vector<float>(N3, 0.0f));

        /* config A: documented defaults (sRGB domain), with dodge plane active */
        dev_poison_nan(d_dst, N3);                        /* poison BEFORE apply (coverage hygiene) */
        int rcA = fdit_optical_sculpt_apply_rgb_f32(d_src, d_dod, d_dst, W, H, &dflt, NULL);
        CHECK(rcA == 0, "parity A rc==0");
        std::vector<float> gotA; dev_download(d_dst, gotA, N3);

        GoldenOut goldA = cpu_golden(src, &dod, W, H, dflt);
        double maxdiffA = 0.0; size_t nanA = 0; bool rangeA = true;
        for (size_t i = 0; i < N3; ++i) {
            if (std::isnan(gotA[i])) { ++nanA; continue; }
            if (!(gotA[i] >= 0.0f && gotA[i] <= 1.0f)) rangeA = false;   /* blend of two [0,1] values */
            double d = std::fabs((double)gotA[i] - (double)goldA.rgb[i]);
            if (d > maxdiffA) maxdiffA = d;
        }
        CHECK(nanA == 0, "parity A: poisoned dst fully overwritten (no NaN survives)");
        CHECK(rangeA, "parity A: outputs within [0,1]");
        CHECK(maxdiffA <= 5e-5, "parity A max|gpu-golden| <= 5e-5");
        std::printf("     parity A max diff = %.3e\n", maxdiffA);

        /* config B: linear-in/out custom corner settings + radius 5 + partial opacity blend */
        FditOpticalSculptConfig cfgB = dflt;
        cfgB.vignette_ev = -1.5f; cfgB.vignette_cx = 0.0f; cfgB.vignette_cy = 1.0f; cfgB.vignette_sigma = 1.5f;
        cfgB.global_mid_ev = -0.30f; cfgB.k_toe = 0.30f; cfgB.relief_strength = 2.0f;
        cfgB.guided_eps = 0.05f; cfgB.guided_radius = 5;
        cfgB.var_edge_lo = 0.005f; cfgB.var_edge_hi = 0.05f;
        cfgB.L_knee = 0.90f; cfgB.L_max = 0.995f; cfgB.opacity = 0.5f; cfgB.input_is_linear = 1;

        dev_poison_nan(d_dst, N3);
        int rcB = fdit_optical_sculpt_apply_rgb_f32(d_src, d_dod, d_dst, W, H, &cfgB, NULL);
        CHECK(rcB == 0, "parity B rc==0");
        std::vector<float> gotB; dev_download(d_dst, gotB, N3);

        GoldenOut goldB = cpu_golden(src, &dod, W, H, cfgB);
        double maxdiffB = 0.0; size_t nanB = 0; bool rangeB = true;
        for (size_t i = 0; i < N3; ++i) {
            if (std::isnan(gotB[i])) { ++nanB; continue; }
            if (!(gotB[i] >= 0.0f && gotB[i] <= 1.0f)) rangeB = false;
            double d = std::fabs((double)gotB[i] - (double)goldB.rgb[i]);
            if (d > maxdiffB) maxdiffB = d;
        }
        CHECK(nanB == 0, "parity B: poisoned dst fully overwritten (no NaN survives)");
        CHECK(rangeB, "parity B: outputs within [0,1]");
        CHECK(maxdiffB <= 5e-5, "parity B max|gpu-golden| <= 5e-5");
        std::printf("     parity B max diff = %.3e\n", maxdiffB);

        CUDA_OK(cudaFree(d_src)); CUDA_OK(cudaFree(d_dod)); CUDA_OK(cudaFree(d_dst));
    }

    /* ---- tiny-dims parity (7x5, radius 4): extreme partial-tile / clamp-replication stress ---- */
    {
        const int W = 7, H = 5; const size_t N = (size_t)W * H, N3 = N * 3u;
        std::vector<float> src = build_stress_image(W, H, 4242u);
        FditOpticalSculptConfig tc = dflt; tc.guided_radius = 4; tc.opacity = 1.0f;
        float* d_src = dev_upload(src);
        float* d_dst = dev_upload(std::vector<float>(N3, 0.0f));
        dev_poison_nan(d_dst, N3);
        CHECK(fdit_optical_sculpt_apply_rgb_f32(d_src, NULL, d_dst, W, H, &tc, NULL) == 0, "tiny dims rc==0");
        std::vector<float> got; dev_download(d_dst, got, N3);
        GoldenOut gold = cpu_golden(src, nullptr, W, H, tc);
        double maxd = 0.0; bool any_nan = false;
        for (size_t i = 0; i < N3; ++i) {
            if (std::isnan(got[i])) { any_nan = true; break; }
            double d = std::fabs((double)got[i] - (double)gold.rgb[i]); if (d > maxd) maxd = d;
        }
        CHECK(!any_nan && maxd <= 5e-5, "tiny dims parity <= 5e-5");
        std::printf("     tiny-dims max diff = %.3e\n", maxd);
        CUDA_OK(cudaFree(d_src)); CUDA_OK(cudaFree(d_dst));
    }
    sec("cpu golden parity");

    /* ---- ZERO silhouette halo jump invariant on the synthetic step-edge disk ---- */
    sec_begin();
    {
        const int W = 512, H = 384, CX = 256, CY = 192, RS = 96;
        /* Bright subject (encoded ~0.88 -> linear >= 0.65 -> w_fabric == 0 via the upper ramp) on a
         * dark background (encoded ~0.22 -> linear < 0.05 -> w_fabric == 0 via the lower ramp). With
         * vignette/mid/toe neutralized, OUTSIDE the bright-on-dark edge the guided base layer can only
         * sit at or above the local value (window sees the brighter subject or flat bg only), so
         * dL_rel <= 0 and the lift-only relief branch contributes EXACT zeros: any ring-to-ring jump
         * would be a genuine mask-coupled halo (BEN3-style cutout darkening). */
        std::vector<float> img = build_step_edge_disk(W, H, CX, CY, RS, 0.22f, 0.88f);
        const size_t N3 = (size_t)W * H * 3u;

        float* d_src = dev_upload(img);
        double worst_ev[2] = { 0.0, 0.0 }, worst_dark[2] = { 0.0, 0.0 };

        for (int v = 0; v < 2; ++v) {
            FditOpticalSculptConfig vc = dflt;
            vc.vignette_ev = 0.0f; vc.global_mid_ev = 0.0f; vc.k_toe = 0.0f;   /* isolate geometry */
            vc.relief_strength = (v == 1) ? 1.15f : 0.0f;                      /* B: relief fully active */

            float* d_out = dev_upload(std::vector<float>(N3, 0.0f));
            dev_poison_nan(d_out, N3);
            CHECK(fdit_optical_sculpt_apply_rgb_f32(d_src, NULL, d_out, W, H, &vc, NULL) == 0, "halo apply rc==0");

            std::vector<float> out; dev_download(d_out, out, N3);
            std::vector<float> lum(N3 / 3u);
            for (size_t p = 0; p < N3 / 3u; ++p)
                lum[p] = lin_lum_of(out[p * 3 + 0], out[p * 3 + 1], out[p * 3 + 2], false);

            /* distance bins outside the disk edge: [RS+2+8k, RS+2+8(k+1)), k=0..5 (all inside frame) */
            const int NB = 6;
            std::vector<double> binY(NB, 0.0); std::vector<size_t> binN(NB, 0);
            for (int y = 0; y < H; ++y)
                for (int x = 0; x < W; ++x) {
                    const long dx = x - CX, dy = y - CY;
                    const long dlin = (long)(sqrtf((float)(dx * dx + dy * dy)) + 0.5f);
                    if (dlin < RS + 2) continue;                       /* skip interior + immediate edge */
                    const int k = (dlin - (RS + 2)) / 8;
                    if (k < 0 || k >= NB) continue;                    /* beyond measured far field */
                    binY[k] += lum[(size_t)y * W + x]; binN[k] += 1;
                }
            bool ok_bins = true;
            for (int k = 0; k < NB; ++k) if (binN[k] == 0) ok_bins = false;
            CHECK(ok_bins, "halo: all distance bins populated");

            const double farY = binY[NB - 1] / (double)binN[NB - 1];   /* farthest measured ring */
            double worst = 0.0, worst_dark_side = 0.0;
            for (int k = 0; k < NB - 1; ++k) {
                const double yk = binY[k] / (double)binN[k];
                const double evdiff = std::fabs(std::log2(yk / farY)); /* EV-unit ring jump metric */
                if (evdiff > worst) worst = evdiff;
                const double dark = -std::log2(yk / farY);             /* positive == ring darker than far */
                if (dark > worst_dark_side) worst_dark_side = dark;
            }
            worst_ev[v] = worst; worst_dark[v] = worst_dark_side;
            std::printf("     halo variant %c: max |ring-far| EV diff = %.3e (dark-side %.3e)\n",
                        v == 0 ? 'A' : 'B', worst, worst_dark_side);
            CUDA_OK(cudaFree(d_out));
        }
        CHECK(worst_ev[0] < 0.015 && worst_ev[1] < 0.015, "ZERO silhouette halo: |outer_ring - far_ring| < 0.015 EV");
        CHECK(worst_dark[0] < 0.015 && worst_dark[1] < 0.015, "no BEN3-style cutout darkening ring (< 0.015 EV)");
        CUDA_OK(cudaFree(d_src));
    }
    sec("silhouette halo invariant");

    /* ---- ZERO silhouette halo ring probe — dark-hair-on-mid-bg polarity ---- */
    sec_begin();
    {
        const int W = 512, H = 384, CX = 256, CY = 192, RS = 96;
        /* Dark subject (encoded ~0.04) on a mid-gray background (encoded ~0.45): opposite polarity to
         * the bright-on-dark probe above — this exercises the w_fabric > 0 relief band against a hard
         * edge. Geometry neutralized (vignette/mid/toe off) so any ring-to-ring jump is purely
         * mask-coupled: the variance gate must keep the relief term off wherever overlap variance is
         * significant, leaving sub-threshold residuals only where deficits are negligible. */
        std::vector<float> img = build_step_edge_disk(W, H, CX, CY, RS, 0.45f, 0.04f);
        const size_t N3 = (size_t)W * H * 3u;

        FditOpticalSculptConfig hcfg = dflt;               /* relief stays fully active (default) */
        hcfg.vignette_ev = 0.0f; hcfg.global_mid_ev = 0.0f; hcfg.k_toe = 0.0f;

        float* d_src = dev_upload(img);
        float* d_out = dev_upload(std::vector<float>(N3, 0.0f));
        dev_poison_nan(d_out, N3);
        CHECK(fdit_optical_sculpt_apply_rgb_f32(d_src, NULL, d_out, W, H, &hcfg, NULL) == 0, "dark halo apply rc==0");

        std::vector<float> out; dev_download(d_out, out, N3);
        std::vector<float> lum(N3 / 3u);
        for (size_t p = 0; p < N3 / 3u; ++p)
            lum[p] = lin_lum_of(out[p * 3 + 0], out[p * 3 + 1], out[p * 3 + 2], false);

        /* distance bins outside the disk edge: [RS+2+8k, RS+2+8(k+1)), k=0..5 (all inside frame) */
        const int NB = 6;
        std::vector<double> binY(NB, 0.0); std::vector<size_t> binN(NB, 0);
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                const long dx = x - CX, dy = y - CY;
                const long dlin = (long)(sqrtf((float)(dx * dx + dy * dy)) + 0.5f);
                if (dlin < RS + 2) continue;                       /* skip interior + immediate edge */
                const int k = (dlin - (RS + 2)) / 8;
                if (k < 0 || k >= NB) continue;                    /* beyond measured far field */
                binY[k] += lum[(size_t)y * W + x]; binN[k] += 1;
            }
        bool ok_bins = true;
        for (int k = 0; k < NB; ++k) if (binN[k] == 0) ok_bins = false;
        CHECK(ok_bins, "dark halo: all distance bins populated");

        const double farY = binY[NB - 1] / (double)binN[NB - 1];   /* farthest measured ring */
        double worst = 0.0, worst_dark_side = 0.0;
        for (int k = 0; k < NB - 1; ++k) {
            const double yk = binY[k] / (double)binN[k];
            const double evdiff = std::fabs(std::log2(yk / farY)); /* EV-unit ring jump metric */
            if (evdiff > worst) worst = evdiff;
            const double dark = -std::log2(yk / farY);             /* positive == ring darker than far */
            if (dark > worst_dark_side) worst_dark_side = dark;
        }
        std::printf("     dark-halo: max |ring-far| EV diff = %.3e (dark-side %.3e)\n", worst, worst_dark_side);
        CHECK(worst < 0.015 && worst_dark_side < 0.015,
              "ZERO dark-hair halo: |outer_ring - far_ring| < 0.015 EV on mid-bg step edge");

        CUDA_OK(cudaFree(d_src)); CUDA_OK(cudaFree(d_out));
    }
    sec("dark-hair silhouette halo invariant");

    /* ---- fabric fold relief boost: sinusoidal L ripple inside the w_fabric band gains >= 20% ---- */
    sec_begin();
    {
        const int W = 192, H = 64;                         /* 8 full ripple periods (period 24 px) */
        const size_t N = (size_t)W * H, N3 = N * 3u;

        /* Neutral-gray OKLab L equals cbrt(linear) exactly (the l/m/s weights sum to 1), so a target
         * L maps to linear v = L^3 and display code via the inverse sRGB transfer. Ripple:
         * L(x) = 0.3 + 0.03*sin(2*pi*x/24) -> L in [0.27, 0.33], fully inside the fabric band where
         * w_fabric ~ 1 and the eps-adaptive mean_a gate stays OPEN (smooth texture, small var).
         * Geometry terms neutralized so any contrast gain is purely the guided-filter crest boost. */
        std::vector<float> img(N3);
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                const double Lth = 0.3 + 0.03 * sin(2.0 * FD_T_PI * (double)x / 24.0);
                const float vlin = (float)(Lth * Lth * Lth);           /* L == cbrt(vlin) */
                const float enc = vlin <= 0.0031308f ? vlin * 12.92f
                                                     : 1.055f * t_pow_fast(vlin, 1.0f / 2.4f) - 0.055f;
                size_t p = ((size_t)y * W + x) * 3u;
                img[p + 0] = enc; img[p + 1] = enc; img[p + 2] = enc;
            }

        FditOpticalSculptConfig fcfg = dflt;               /* relief fully active (default strength) */
        fcfg.vignette_ev = 0.0f; fcfg.global_mid_ev = 0.0f; fcfg.k_toe = 0.0f;

        float* d_src = dev_upload(img);
        float* d_out = dev_upload(std::vector<float>(N3, 0.0f));
        dev_poison_nan(d_out, N3);
        CHECK(fdit_optical_sculpt_apply_rgb_f32(d_src, NULL, d_out, W, H, &fcfg, NULL) == 0, "fabric boost apply rc==0");
        std::vector<float> got; dev_download(d_out, got, N3);

        /* Per-column mean LINEAR luminance of input vs output over interior columns only (skip a
         * half-period margin at both frame edges so replicate-clamped boundary taps can't skew it). */
        const int X0 = 72, X1 = W - 73;                    /* interior span containing whole periods */
        std::vector<double> col_in(W, 0.0), col_out(W, 0.0);
        bool any_nan = false;
        for (int x = X0; x <= X1; ++x) {
            double si = 0.0, so = 0.0; int cnt = 0;
            for (int y = 0; y < H; ++y) {
                const size_t p = ((size_t)y * W + x);
                for (int c = 0; c < 3; ++c) if (std::isnan(got[p * 3 + (size_t)c])) any_nan = true;
                si += lin_lum_of(img[p * 3 + 0], img[p * 3 + 1], img[p * 3 + 2], false);
                so += lin_lum_of(got[p * 3 + 0], got[p * 3 + 1], got[p * 3 + 2], false);
                ++cnt;
            }
            col_in[x] = si / cnt; col_out[x] = so / cnt;
        }
        CHECK(!any_nan, "fabric boost: no NaN outputs");

        double min_in = col_in[X0], max_in = col_in[X0], min_out = col_out[X0], max_out = col_out[X0];
        for (int x = X0 + 1; x <= X1; ++x) {
            if (col_in[x] < min_in) min_in = col_in[x];
            if (col_in[x] > max_in) max_in = col_in[x];
            if (col_out[x] < min_out) min_out = col_out[x];
            if (col_out[x] > max_out) max_out = col_out[x];
        }
        const double contrast_in = max_in - min_in;
        const double contrast_out = max_out - min_out;
        const double gain = contrast_out / contrast_in;
        std::printf("     fabric boost: contrast in %.4e -> out %.4e (gain %.3fx)\n",
                    contrast_in, contrast_out, gain);
        CHECK(contrast_in > 1e-6 && gain >= 1.20,
              "fabric fold relief: sinusoidal L ripple contrast boosted >= 20%");

        CUDA_OK(cudaFree(d_src)); CUDA_OK(cudaFree(d_out));
    }
    sec("fabric fold relief boost");

    /* ---- exact OKLab hue lock on saturated chroma ---- */
    sec_begin();
    {
        const int W = 128, H = 96; const size_t N = (size_t)W * H, N3 = N * 3u;
        std::vector<float> img = build_sat_image(W, H);
        float* d_src = dev_upload(img);
        float* d_dst = dev_upload(std::vector<float>(N3, 0.0f));
        dev_poison_nan(d_dst, N3);
        CHECK(fdit_optical_sculpt_apply_rgb_f32(d_src, NULL, d_dst, W, H, &dflt, NULL) == 0, "hue apply rc==0");
        std::vector<float> got; dev_download(d_dst, got, N3);

        double worst_drift_deg = 0.0; size_t chroma_px = 0, viol = 0; bool any_nan = false;
        for (size_t p = 0; p < N; ++p) {
            for (int c = 0; c < 3; ++c) if (std::isnan(got[p * 3 + c])) any_nan = true;

            /* input OKLab from sanitized source */
            float ir = t_clamp01(img[p * 3 + 0]), ig = t_clamp01(img[p * 3 + 1]), ib = t_clamp01(img[p * 3 + 2]);
            float Li, Ai, Bi; t_oklab_fwd(t_srgb_to_linear(ir), t_srgb_to_linear(ig), t_srgb_to_linear(ib), Li, Ai, Bi);
            const double mag_in = std::sqrt((double)Ai * Ai + (double)Bi * Bi);
            if (mag_in < 0.05) continue;                                /* neutral pixels: angle undefined */
            ++chroma_px;

            /* output OKLab from GPU result bytes */
            float orr = t_clamp01(got[p * 3 + 0]), ogg = t_clamp01(got[p * 3 + 1]), obb = t_clamp01(got[p * 3 + 2]);
            float Lo, Ao, Bo; t_oklab_fwd(t_srgb_to_linear(orr), t_srgb_to_linear(ogg), t_srgb_to_linear(obb), Lo, Ao, Bo);

            double a_in = std::atan2((double)Bi, (double)Ai);
            double a_out = std::atan2((double)Bo, (double)Ao);
            double d = std::fabs(a_out - a_in);
            if (d > FD_T_PI) d = 2.0 * FD_T_PI - d;
            const double deg = d * (180.0 / FD_T_PI);
            if (deg > worst_drift_deg) worst_drift_deg = deg;
            if (deg >= 0.01) ++viol;                                    /* contract: 0.00 deg at 2-decimal rounding */
        }
        CHECK(!any_nan, "hue test: no NaN outputs");
        CHECK(chroma_px > 64, "hue test has enough saturated pixels");
        CHECK(viol == 0, "exact hue lock: every saturated pixel drifts < 0.01 deg");
        std::printf("     hue lock: %zu chroma px, worst drift = %.3e deg\n", chroma_px, worst_drift_deg);

        CUDA_OK(cudaFree(d_src)); CUDA_OK(cudaFree(d_dst));
    }
    sec("hue lock");

    /* ---- bright-white non-compression floor ---- */
    sec_begin();
    {
        const int W = 160, H = 128; const size_t N = (size_t)W * H, N3 = N * 3u;
        std::vector<float> img = build_bright_image(W, H, 31337u);

        /* Config with EVERY ev contribution nonnegative everywhere: vignette_ev == 0, mid band gain
         * +0.30 >= 0 times sstep products in [0,1], relief off, dodge plane >= 0 -> total ev >= 0 ->
         * L_db >= L_in -> min(L_in,L_toe) == L_in -> the max(L_roll, .) floor guarantees OKLab
         * L_out >= L_in at every pixel: highlights can NEVER burn down (non-compression guarantee). */
        FditOpticalSculptConfig ncfg = dflt;
        ncfg.vignette_ev = 0.0f; ncfg.global_mid_ev = 0.30f; ncfg.k_toe = 0.0f; ncfg.relief_strength = 0.0f;

        std::vector<float> dod(N, 0.4f);                    /* interior-only dodge >= 0 everywhere */
        float* d_src = dev_upload(img);
        float* d_dod = dev_upload(dod);
        float* d_dst = dev_upload(std::vector<float>(N3, 0.0f));
        dev_poison_nan(d_dst, N3);
        CHECK(fdit_optical_sculpt_apply_rgb_f32(d_src, d_dod, d_dst, W, H, &ncfg, NULL) == 0, "noncomp apply rc==0");
        std::vector<float> got; dev_download(d_dst, got, N3);

        double worst_L_viol = 0.0; bool any_nan = false; size_t patch_px = 0; double patch_mean_in = 0.0, patch_mean_out = 0.0;
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                const size_t p = (size_t)y * W + x;
                for (int c = 0; c < 3; ++c) if (std::isnan(got[p * 3 + c])) any_nan = true;

                float Li, Ai, Bi; t_oklab_fwd(t_srgb_to_linear(t_clamp01(img[p * 3 + 0])),
                                              t_srgb_to_linear(t_clamp01(img[p * 3 + 1])),
                                              t_srgb_to_linear(t_clamp01(img[p * 3 + 2])), Li, Ai, Bi);
                float Lo, Ao, Bo; t_oklab_fwd(t_srgb_to_linear(t_clamp01(got[p * 3 + 0])),
                                              t_srgb_to_linear(t_clamp01(got[p * 3 + 1])),
                                              t_srgb_to_linear(t_clamp01(got[p * 3 + 2])), Lo, Ao, Bo);
                const double viol_L = (double)(Li - Lo);              /* > tol means burned-down highlight */
                if (viol_L > worst_L_viol) worst_L_viol = viol_L;

                if (x >= W / 4 && x < W / 2 && y >= H / 4 && y < H / 2) {   /* bright patch aggregate */
                    ++patch_px;
                    patch_mean_in  += lin_lum_of(img[p * 3 + 0], img[p * 3 + 1], img[p * 3 + 2], false);
                    patch_mean_out += lin_lum_of(got[p * 3 + 0], got[p * 3 + 1], got[p * 3 + 2], false);
                }
            }
        CHECK(!any_nan, "noncomp: no NaN outputs");
        CHECK(worst_L_viol <= 1e-5, "noncomp floor: OKLab L_out >= L_in - 1e-5 at EVERY pixel");
        CHECK(patch_px > 0 && patch_mean_out / (double)patch_px >= patch_mean_in / (double)patch_px - 1e-4,
              "noncomp: bright patch mean luminance never drops");
        std::printf("     noncomp: worst L deficit = %.3e (patch %zu px)\n", worst_L_viol, patch_px);

        CUDA_OK(cudaFree(d_src)); CUDA_OK(cudaFree(d_dod)); CUDA_OK(cudaFree(d_dst));
    }
    sec("bright-white non-compression");

    /* ---- in-place (dst == src) bitwise identical to out-of-place ---- */
    sec_begin();
    {
        const int W = 191, H = 77;                          /* odd dims again */
        const size_t N = (size_t)W * H, N3 = N * 3u;
        std::vector<float> src = build_stress_image(W, H, 2024u);
        std::vector<float> dod(N);
        { uint64_t s = 555; for (size_t p = 0; p < N; ++p) dod[p] = fd_t_unif(&s) * 0.6f; }

        float* d_src_oop = dev_upload(src);                 /* out-of-place source copy */
        float* d_src_ip  = dev_upload(src);                 /* in-place source copy */
        float* d_dod     = dev_upload(dod);
        float* d_dst     = dev_upload(std::vector<float>(N3, 0.0f));

        dev_poison_nan(d_dst, N3);
        CHECK(fdit_optical_sculpt_apply_rgb_f32(d_src_oop, d_dod, d_dst, W, H, &dflt, NULL) == 0, "inplace-test oop rc==0");
        CHECK(fdit_optical_sculpt_apply_rgb_f32(d_src_ip, d_dod, d_src_ip, W, H, &dflt, NULL) == 0, "inplace-test ip rc==0");

        std::vector<uint32_t> bits_oop, bits_ip;
        dev_download_bits(d_dst, bits_oop, N3);
        dev_download_bits(d_src_ip, bits_ip, N3);
        CHECK(bits_oop == bits_ip, "in-place == out-of-place bitwise (uint32 pattern compare)");

        CUDA_OK(cudaFree(d_src_oop)); CUDA_OK(cudaFree(d_src_ip)); CUDA_OK(cudaFree(d_dod)); CUDA_OK(cudaFree(d_dst));
    }
    sec("in-place == out-of-place");

    /* ---- CUDA Graph capture/replay: bitwise-stable replays over poisoned dst + 0 B VRAM delta ---- */
    sec_begin();
    {
        const int W = 512, H = 384; const size_t N = (size_t)W * H, N3 = N * 3u;
        std::vector<float> src = build_stress_image(W, H, 90210u);
        std::vector<float> dod(N);
        { uint64_t s = 77; for (size_t p = 0; p < N; ++p) dod[p] = fd_t_unif(&s) * 0.5f; }

        float* d_src = dev_upload(src);
        float* d_dod = dev_upload(dod);
        float* d_dst = dev_upload(std::vector<float>(N3, 0.0f));

        /* eager reference on the default stream */
        CHECK(fdit_optical_sculpt_apply_rgb_f32(d_src, d_dod, d_dst, W, H, &dflt, NULL) == 0, "graph: eager ref rc==0");
        std::vector<uint32_t> ref_bits; dev_download_bits(d_dst, ref_bits, N3);

        cudaStream_t cap = nullptr; CUDA_OK(cudaStreamCreate(&cap));

        /* warm up on the capture stream so the alloc-once scratch pool is fully grown BEFORE capture:
         * pool reuse only during capture -> no cudaMalloc can ever happen mid-capture. */
        CHECK(fdit_optical_sculpt_apply_rgb_f32(d_src, d_dod, d_dst, W, H, &dflt, cap) == 0, "graph: warmup rc==0");
        CUDA_OK(cudaStreamSynchronize(cap));

        dev_poison_nan(d_dst, N3);                          /* poison before capture */
        cudaGraph_t graph = nullptr; cudaGraphExec_t exec = nullptr;
        CUDA_OK(cudaStreamBeginCapture(cap, cudaStreamCaptureModeThreadLocal));
        const int rc_cap = fdit_optical_sculpt_apply_rgb_f32(d_src, d_dod, d_dst, W, H, &dflt, cap);
        CHECK(rc_cap == 0, "graph: captured apply rc==0");
        CUDA_OK(cudaStreamEndCapture(cap, &graph));
        CHECK(graph != nullptr, "graph: EndCapture produced a graph");
        CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));   /* repo-proven overload */

        /* one warm replay before asserting anything (hygiene), then poison + replay x3 cycles with
         * bitwise-stability and exact-zero free-VRAM-delta checks per cycle. */
        dev_poison_nan(d_dst, N3);
        CUDA_OK(cudaGraphLaunch(exec, cap)); CUDA_OK(cudaStreamSynchronize(cap));

        bool rep_ok = true; long long last_delta = -1; std::vector<uint32_t> got;
        for (int cycle = 0; cycle < 3 && rep_ok; ++cycle) {
            size_t free_b = 0, total = 0, free_a = 0;
            if (cudaMemGetInfo(&free_b, &total) != cudaSuccess) { rep_ok = false; break; }
            dev_poison_nan(d_dst, N3);                      /* poison before every replay */
            if (cudaGraphLaunch(exec, cap) != cudaSuccess) { rep_ok = false; break; }
            CUDA_OK(cudaStreamSynchronize(cap));
            if (cudaMemGetInfo(&free_a, &total) != cudaSuccess) { rep_ok = false; break; }
            const long long delta = (long long)free_a - (long long)free_b;   /* must be EXACTLY 0 */
            last_delta = delta;
            if (delta != 0) rep_ok = false;
            dev_download_bits(d_dst, got, N3);
            if (got != ref_bits) rep_ok = false;            /* bitwise-stable replays vs eager ref */
        }
        CHECK(rep_ok && last_delta == 0,
              "graph replay: bitwise-stable outputs + 0 B VRAM delta across 3 cycles");

        CUDA_OK(cudaGraphExecDestroy(exec)); CUDA_OK(cudaGraphDestroy(graph)); CUDA_OK(cudaStreamDestroy(cap));
        CUDA_OK(cudaFree(d_src)); CUDA_OK(cudaFree(d_dod)); CUDA_OK(cudaFree(d_dst));
    }
    sec("CUDA Graph capture/replay");

    /* ---- 0 B VRAM leak across 3 repeated cycles (warm up ONCE first, delta == 0 exactly) ---- */
    sec_begin();
    {
        const int W = 2560, H = 1440;                       /* ~3.7MP: fast cycles, real scratch growth */
        const size_t N = (size_t)W * H, N3 = N * 3u;
        std::vector<float> h_src(N3, 0.4f), h_dst(N3, 0.0f);
        uint64_t s = 8; for (size_t i = 0; i < N3; i += 7u) h_src[i] = fd_t_unif(&s);   /* sparse structure */

        float* d_src = dev_upload(h_src);                   /* ALL allocations happen BEFORE sampling */
        float* d_dst = dev_upload(h_dst);

        FditOpticalSculptConfig lcfg = dflt; lcfg.guided_radius = 16;

        /* warm up once so the alloc-once scratch pool is fully grown before any delta sampling */
        CHECK(fdit_optical_sculpt_apply_rgb_f32(d_src, NULL, d_dst, W, H, &lcfg, NULL) == 0, "leak warmup rc==0");
        CUDA_OK(cudaDeviceSynchronize());

        bool leak_ok = true; long long last_delta = -1;
        for (int cycle = 0; cycle < 3 && leak_ok; ++cycle) {
            size_t free_b = 0, total = 0, free_a = 0;
            if (cudaMemGetInfo(&free_b, &total) != cudaSuccess) { leak_ok = false; break; }
            if (fdit_optical_sculpt_apply_rgb_f32(d_src, NULL, d_dst, W, H, &lcfg, NULL) != 0) { leak_ok = false; break; }
            CUDA_OK(cudaDeviceSynchronize());
            if (cudaMemGetInfo(&free_a, &total) != cudaSuccess) { leak_ok = false; break; }
            const long long delta = (long long)free_a - (long long)free_b;   /* must be EXACTLY 0 */
            last_delta = delta;
            std::printf("     leak cycle %d: delta = %lld B\n", cycle + 1, delta);
            if (delta != 0) leak_ok = false;
        }
        CHECK(leak_ok && last_delta == 0, "0 B VRAM leak across 3 repeated cycles (cudaMemGetInfo delta == 0)");

        CUDA_OK(cudaFree(d_src)); CUDA_OK(cudaFree(d_dst));
    }
    sec("VRAM leak (3 cycles)");

    /* ---- 26MP latency bench < 8.5 ms ---- */
    sec_begin();
    {
        const int W = 6240, H = 4160;                       /* 26MP contract frame */
        const size_t N3 = (size_t)W * H * 3u;

        /* textured + saturated content (not flat): exercises decode/sanitize/gamut-bisection paths at
         * full frame while keeping kernel work data-independent (worst-case BW preserved). */
        std::vector<float> h_src(N3);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const size_t p = ((size_t)y * (size_t)W + (size_t)x) * 3u;
                const int pi = (y / (H / 4)) % 4, pj = (x / (W / 4)) % 4;
                const float t = (float)((x * 7 + y * 13) % 64) / 63.0f;
                h_src[p + 0] = ((pi + pj) & 1) ? (0.2f + 0.6f * t) : (0.8f - 0.6f * t);
                h_src[p + 1] = ((pi ^ pj) & 1) ? (0.8f - 0.6f * t) : (0.2f + 0.6f * t);
                h_src[p + 2] = 0.25f + 0.5f * t;
                if (((p / 3u) % 4096u) == 123u) h_src[p + 0] = NAN;   /* sparse hostile sanitize stress */
            }
        }
        float* d_src = dev_upload(h_src);                   /* explicit sizeof product inside helper */
        float* d_dst = dev_upload(std::vector<float>(N3, 0.0f));
        CHECK(d_src != nullptr && d_dst != nullptr, "bench buffers allocated");

        FditOpticalSculptConfig bcfg = dflt;                /* full default engine load */

        /* two warmup calls + sync so clocks/pool are hot before timing */
        for (int w = 0; w < 2; ++w) {
            CHECK(fdit_optical_sculpt_apply_rgb_f32(d_src, NULL, d_dst, W, H, &bcfg, NULL) == 0, "bench warmup rc==0");
            CUDA_OK(cudaDeviceSynchronize());
        }

        cudaEvent_t t0 = nullptr, t1 = nullptr;
        CUDA_OK(cudaEventCreate(&t0)); CUDA_OK(cudaEventCreate(&t1));
        const int ITERS = 5;
        CUDA_OK(cudaEventRecord(t0));
        for (int i = 0; i < ITERS; ++i) {
            CHECK(fdit_optical_sculpt_apply_rgb_f32(d_src, NULL, d_dst, W, H, &bcfg, NULL) == 0, "bench iter rc==0");
        }
        CUDA_OK(cudaEventRecord(t1));
        CUDA_OK(cudaEventSynchronize(t1));
        float ms_total = 0.0f;
        CUDA_OK(cudaEventElapsedTime(&ms_total, t0, t1));
        const double mean_ms = (double)ms_total / (double)ITERS;
        std::printf("     26MP bench: mean %.3f ms over %d iters (budget 8.5 ms)\n", mean_ms, ITERS);
        CHECK(mean_ms < 8.5, "26MP latency < 8.5 ms");

        /* sanity: sampled output region finite & in range after the timed runs */
        std::vector<float> probe(4u * 3u);                  /* first row's first 4 pixels */
        CUDA_OK(cudaMemcpy(probe.data(), d_dst, 4u * 3u * sizeof(float), cudaMemcpyDeviceToHost));
        bool sane = true;
        for (size_t i = 0; i < probe.size(); ++i) if (!(std::isfinite(probe[i]) && probe[i] >= 0.0f && probe[i] <= 1.0f)) sane = false;
        CHECK(sane, "bench output sanity (finite [0,1])");

        CUDA_OK(cudaEventDestroy(t0)); CUDA_OK(cudaEventDestroy(t1));
        CUDA_OK(cudaFree(d_src)); CUDA_OK(cudaFree(d_dst));
    }
    sec("26MP latency bench");

    std::printf("TOTAL checks=%d fails=%d\n", g_checks, g_fails);
    return g_fails ? 1 : 0;                                 /* scratch pool frees via atexit at exit */
}
