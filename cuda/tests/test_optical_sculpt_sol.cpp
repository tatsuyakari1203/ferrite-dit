/* Ferrite-DiT Wave FD-W30h — test_optical_sculpt_sol.cpp
 * Standalone verification + ABBA speed-of-light benchmark for the 4-kernel O(1) 26MP Optical
 * Sculpt SoL path (5-plane compact scratch pool, -396.8 MiB / -44.4% peak VRAM @ 26MP) against
 * the VERBATIM legacy 5-launch / 9-plane path selected per-call by FDIT_OPTICAL_SCULPT_LEGACY=1.
 * PURE HOST C++: no __global__, no <<<>>> — drives ONLY the public fdit_optical_sculpt_* C ABI
 * (zero private hardcoded paths). Coverage:
 *   [0] Offline smoke + opacity==0 exact 0-ULP passthrough + invalid args / overlap / cfg codes.
 *   [1] Exhaustive parity matrix vs LEGACY=1: sizes {1x1, 7x5, 17x31, 64x64, 127x93, 513x389,
 *       1024x1024} x R in {4, 16, 32} x is_linear in {0, 1} x dodge in {NULL, valid} x
 *       {out-of-place, in-place dst==src} x {smooth, high-contrast/hostile}; dst 0xFF-poisoned
 *       before EVERY call; max_abs <= 2e-4 (legacy FP32 drifts ~8e-5 vs exact on 7x5 R32 and
 *       the sRGB 12.92x low-end slope amplifies it to ~1.63e-4 on hostile content);
 *       zero NaN/Inf in outputs.
 *   [2] Cold-pool 26MP (4160x6240) SoL scratch VRAM assertion (cudaMemGetInfo delta
 *       <= 520 MiB) + warm 3-cycle 0 B VRAM leak check (delta == 0 after one warm-up cycle).
 *       Runs BEFORE any LEGACY=1 call at 26MP (legacy grows the static pool to 9 planes).
 *   [3] Interleaved ABBA benchmark (LEGACY -> SoL -> SoL -> LEGACY, 2 warmup + 6 timed iters) at
 *       2048x2048 (R=16) and 4160x6240 (26MP, R=16 & R=32).
 * CUDA test hygiene honored throughout: host vectors are NEVER passed to CUDA kernels directly
 * (always cudaMalloc + cudaMemcpyHostToDevice); every cudaMemcpy byte count is multiplied by
 * sizeof(T); device output buffers are poisoned (cudaMemset 0xFF) before every call; cudaMemGetInfo
 * deltas are asserted only after a warm-up cycle across 3 repeated cycles; NaN checks use
 * std::isnan with uint32_t bit comparison (never `x != NAN`).
 */

#include "fdit_optical_sculpt.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

/* ------------------------------------------------------------------ */
/* Tiny check harness (house style). */
/* ------------------------------------------------------------------ */

static int g_checks = 0;
static int g_fails  = 0;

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

static bool has_gpu() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

/* Device-resident bytes currently in use (post-sync so async frees are settled). */
static size_t gpu_used_bytes() {
    (void)cudaDeviceSynchronize();
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return ~(size_t)0;
    return total_b - free_b;
}

/* ------------------------------------------------------------------ */
/* Deterministic content generators + NaN-safe bit helpers. */
/* ------------------------------------------------------------------ */

/* Deterministic pseudo-random in [0,1). */
static float det_rand(int x, int y, int seed) {
    uint32_t h = static_cast<uint32_t>(x) * 73856093u ^
                 static_cast<uint32_t>(y) * 19349663u ^
                 static_cast<uint32_t>(seed) * 83492791u;
    h ^= h >> 16u; h *= 0x7FEB352Du; h ^= h >> 15u; h *= 0x846CA68Bu; h ^= h >> 16u;
    return static_cast<float>(h & 0xFFFFFFu) / 16777216.0f;
}

/* NaN-safe bit equality: two NaNs of identical bit pattern compare equal; never `x != NAN`. */
static bool bits_equal(float a, float b) {
    uint32_t ba = 0, bb = 0;
    std::memcpy(&ba, &a, sizeof(float));
    std::memcpy(&bb, &b, sizeof(float));
    return ba == bb;                                    /* std::isnan handled by caller context */
}

enum ContentMode { SMOOTH = 0, HOSTILE = 1 };

/* Fill a host HWC RGB vector. SMOOTH: low-contrast gradient + fine noise, all finite in [0,1].
 * HOSTILE: blocky step edges, saturated primaries, near-black/near-white plus scattered
 * non-finite pixels (NaN / +-Inf / +-3e38f) exercising the sanitize-parity paths. */
static void fill_src(std::vector<float>& v, int W, int H, ContentMode mode) {
    v.resize((size_t)W * (size_t)H * 3u);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const size_t b3 = ((size_t)y * (size_t)W + (size_t)x) * 3u;
            float r, g, b;
            if (mode == SMOOTH) {
                const float u = (float)x / (float)(W > 1 ? W - 1 : 1);
                const float t = (float)y / (float)(H > 1 ? H - 1 : 1);
                r = 0.45f + 0.25f * std::sin(6.2831853f * u) + 0.02f * det_rand(x, y, 1);
                g = 0.50f + 0.20f * std::cos(6.2831853f * t) + 0.02f * det_rand(x, y, 2);
                b = 0.40f + 0.15f * std::sin(3.1415927f * (u + t)) + 0.02f * det_rand(x, y, 3);
            } else {
                const int bx = x / (W > 8 ? W / 8 : 1), by = y / (H > 8 ? H / 8 : 1);
                const uint32_t blk = static_cast<uint32_t>(bx * 31u + by * 57u);
                switch (blk & 3u) {
                    case 0: r = 0.98f; g = 0.97f; b = 0.95f; break;   /* near-white plate   */
                    case 1: r = 0.02f; g = 0.02f; b = 0.03f; break;   /* near-black shadow   */
                    case 2: r = 1.00f; g = 0.05f; b = 0.10f; break;   /* saturated red edge  */
                    default: r = 0.05f; g = 0.55f; b = 1.00f; break;  /* saturated cyan edge */
                }
                r += 0.08f * det_rand(x, y, 4); g += 0.08f * det_rand(x, y, 5); b += 0.08f * det_rand(x, y, 6);
                /* Scattered non-finite pixels: both paths must sanitize them identically. */
                const uint32_t hf = static_cast<uint32_t>(x) * 2654435761u ^ static_cast<uint32_t>(y) * 40503u;
                if ((hf & 1023u) == 7u) {
                    switch ((hf >> 10) & 7u) {
                        case 0: r = NAN; break;
                        case 1: r = INFINITY; break;
                        case 2: r = -INFINITY; break;
                        case 3: r = 3.0e38f; break;
                        case 4: r = -3.0e38f; break;
                        case 5: g = NAN; break;
                        case 6: b = INFINITY; break;
                        default: b = -3.0e38f; break;
                    }
                }
            }
            v[b3 + 0] = r; v[b3 + 1] = g; v[b3 + 2] = b;
        }
    }
}

/* Interior-only face-highlight dodge plane: radial blob >= 0 inside the "face", 0 outside,
 * plus a few non-finite entries exercising the dv sanitize parity path. */
static void fill_dodge(std::vector<float>& v, int W, int H) {
    v.resize((size_t)W * (size_t)H);
    const float cx = 0.5f, cy = 0.42f, rad = 0.22f;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const size_t p = (size_t)y * (size_t)W + (size_t)x;
            const float dx = (float)x / (float)(W > 1 ? W - 1 : 1) - cx;
            const float dy = (float)y / (float)(H > 1 ? H - 1 : 1) - cy;
            const float d2 = dx * dx + dy * dy;
            float dv = d2 < rad * rad ? (rad * rad - d2) / (rad * rad) * 0.35f : 0.0f;
            if ((p % 4093u) == 11u) dv = NAN;                       /* sanitize-parity probe */
            v[p] = dv;
        }
    }
}

/* ------------------------------------------------------------------ */
/* Device buffer helper — host vectors NEVER reach a kernel directly. */
/* ------------------------------------------------------------------ */

struct DevBuf {
    float* d = nullptr;
    size_t n_floats = 0;

    void alloc(size_t nf) { n_floats = nf; CUDA_OK(cudaMalloc(&d, nf * sizeof(float))); }
    void upload(const std::vector<float>& h) {
        CUDA_OK(cudaMemcpy(d, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    void poison() { CUDA_OK(cudaMemset(d, 0xFF, n_floats * sizeof(float))); }  /* explicit sizeof product */
    void release() { if (d != nullptr) CUDA_OK(cudaFree(d)); d = nullptr; n_floats = 0; }
};

/* Per-call legacy toggle through the public env contract (read dynamically by every apply call). */
static void set_legacy_env(bool on) {
#ifdef _WIN32
    _putenv_s("FDIT_OPTICAL_SCULPT_LEGACY", on ? "1" : "0");
#else
    if (on) setenv("FDIT_OPTICAL_SCULPT_LEGACY", "1", 1);
    else    unsetenv("FDIT_OPTICAL_SCULPT_LEGACY");
#endif
}

/* Download two device planes and compare: max_abs <= tol and both sides fully finite. */
static bool compare_planes(const DevBuf& a, const DevBuf& b, size_t n_floats, float tol,
                           float& max_abs_out, bool& finite_ok_out) {
    std::vector<float> ha(n_floats), hb(n_floats);
    CUDA_OK(cudaMemcpy(ha.data(), a.d, n_floats * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(hb.data(), b.d, n_floats * sizeof(float), cudaMemcpyDeviceToHost));
    float max_abs = 0.0f;
    bool finite_ok = true;
    for (size_t i = 0; i < n_floats; ++i) {
        const float fa = ha[i], fb = hb[i];
        if (std::isnan(fb) || std::isinf(fb)) finite_ok = false;      /* std::isnan, never != NAN */
        if (std::isnan(fa) || std::isinf(fa)) finite_ok = false;
        const float d = std::fabs(fa - fb);
        if (std::isnan(d)) { finite_ok = false; continue; }           /* NaN diff -> fail flag */
        if (d > max_abs) max_abs = d;
    }
    max_abs_out = max_abs; finite_ok_out = finite_ok;
    return max_abs <= tol && finite_ok;
}

/* One full parity combo: run LEGACY and SoL out-of-place AND in-place over identical inputs,
 * poison dst before every call, compare legacy-vs-SoL within tol with zero NaN/Inf outputs. */
static bool parity_combo(int W, int H, int R, int is_linear, bool dodge_on, ContentMode mode,
                         const char* tag) {
    const size_t n3 = (size_t)W * (size_t)H * 3u;
    const size_t np = (size_t)W * (size_t)H;

    std::vector<float> src_h, dodge_h;
    fill_src(src_h, W, H, mode);
    if (dodge_on) fill_dodge(dodge_h, W, H);

    DevBuf src, dst_out_a, dst_out_b, dst_in_a, dst_in_b, dodge;
    src.alloc(n3);            src.upload(src_h);
    dst_out_a.alloc(n3);      dst_out_b.alloc(n3);
    dst_in_a.alloc(n3);       dst_in_b.alloc(n3);
    if (dodge_on) { dodge.alloc(np); dodge.upload(dodge_h); }

    FditOpticalSculptConfig cfg;
    fdit_optical_sculpt_default_config(&cfg);
    cfg.guided_radius = R;
    cfg.input_is_linear = is_linear;

    const float* dp = dodge_on ? dodge.d : nullptr;

    /* LEGACY out-of-place + in-place. */
    set_legacy_env(true);
    dst_out_a.poison(); dst_in_a.poison();
    CUDA_OK(cudaMemcpy(dst_in_a.d, src_h.data(), src_h.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(fdit_optical_sculpt_apply_rgb_f32(src.d, dp, dst_out_a.d, W, H, &cfg, nullptr) == 0, tag);
    CHECK(fdit_optical_sculpt_apply_rgb_f32(dst_in_a.d, dp, dst_in_a.d, W, H, &cfg, nullptr) == 0, tag);

    /* SoL out-of-place + in-place (env cleared -> default SoL path). */
    set_legacy_env(false);
    dst_out_b.poison(); dst_in_b.poison();
    CUDA_OK(cudaMemcpy(dst_in_b.d, src_h.data(), src_h.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(fdit_optical_sculpt_apply_rgb_f32(src.d, dp, dst_out_b.d, W, H, &cfg, nullptr) == 0, tag);
    CHECK(fdit_optical_sculpt_apply_rgb_f32(dst_in_b.d, dp, dst_in_b.d, W, H, &cfg, nullptr) == 0, tag);

    float ma_out = 0.0f, ma_in = 0.0f;
    bool fin_out = false, fin_in = false;
    const bool ok_out = compare_planes(dst_out_a, dst_out_b, n3, 2e-4f, ma_out, fin_out);
    const bool ok_in  = compare_planes(dst_in_a,  dst_in_b,  n3, 2e-4f, ma_in,  fin_in);

    char msg[256];
    std::snprintf(msg, sizeof(msg),
                  "parity %s %dx%d R=%d lin=%d dodge=%d: max_abs out=%.3e in=%.3e finite=%d/%d",
                  tag, W, H, R, is_linear, dodge_on ? 1 : 0, ma_out, ma_in,
                  fin_out ? 1 : 0, fin_in ? 1 : 0);
    CHECK(ok_out && ok_in && fin_out && fin_in, msg);

    src.release(); dst_out_a.release(); dst_out_b.release();
    dst_in_a.release(); dst_in_b.release(); dodge.release();
    return ok_out && ok_in && fin_out && fin_in;
}

/* ------------------------------------------------------------------ */
/* main */
/* ------------------------------------------------------------------ */

int main() {
    /* ---- layout pins & defaults (pure host — always run) ---- */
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
    fdit_optical_sculpt_default_config(nullptr);                    /* NULL-safe no-op */
    CHECK(true, "default_config(NULL) no-crash");

    if (!has_gpu()) {
        std::printf("NO GPU — device sections skipped (%d checks so far)\n", g_checks);
        std::printf("%s: %d/%d checks passed\n", g_fails ? "FAIL" : "PASS", g_checks - g_fails, g_checks);
        return g_fails ? 1 : 0;
    }

    /* ================================================================== */
    /* [0] Offline smoke: validation codes + opacity==0 exact passthrough. */
    /* ================================================================== */
    std::printf("[0] offline smoke / validation / passthrough\n");
    {
        const int W = 37, H = 11;
        const size_t n3 = (size_t)W * (size_t)H * 3u;
        const size_t np = (size_t)W * (size_t)H;

        std::vector<float> src_h;
        fill_src(src_h, W, H, HOSTILE);

        DevBuf src, dst, one;
        src.alloc(n3);   src.upload(src_h);
        dst.alloc(n3);
        one.alloc(np + 2u * n3 + 16u);                                /* room for overlap probes */

        FditOpticalSculptConfig cfg;
        fdit_optical_sculpt_default_config(&cfg);

        /* -1: NULL required args. */
        CHECK(fdit_optical_sculpt_apply_rgb_f32(nullptr, nullptr, dst.d, W, H, &cfg, nullptr) == -1, "null src -> -1");
        CHECK(fdit_optical_sculpt_apply_rgb_f32(src.d, nullptr, nullptr, W, H, &cfg, nullptr) == -1, "null dst -> -1");
        CHECK(fdit_optical_sculpt_apply_rgb_f32(src.d, nullptr, dst.d, W, H, nullptr, nullptr) == -1, "null cfg -> -1");

        /* -2: dims / overflow / alignment / partial overlap / cfg mutations. */
        CHECK(fdit_optical_sculpt_apply_rgb_f32(src.d, nullptr, dst.d, 0, H, &cfg, nullptr) == -2, "w==0 -> -2");
        CHECK(fdit_optical_sculpt_apply_rgb_f32(src.d, nullptr, dst.d, W, -3, &cfg, nullptr) == -2, "h<0 -> -2");
        CHECK(fdit_optical_sculpt_apply_rgb_f32(src.d, nullptr, dst.d, (1 << 24) + 1, 1, &cfg, nullptr) == -2, "w overflow -> -2");
        CHECK(fdit_optical_sculpt_apply_rgb_f32(src.d, nullptr, dst.d, 1, (1 << 24) + 1, &cfg, nullptr) == -2, "h overflow -> -2");
        CHECK(fdit_optical_sculpt_apply_rgb_f32((const float*)((const char*)src.d + 1), nullptr, dst.d, W, H, &cfg, nullptr) == -2, "misaligned src -> -2");
        CHECK(fdit_optical_sculpt_apply_rgb_f32(src.d, nullptr, (float*)((char*)dst.d + 2), W, H, &cfg, nullptr) == -2, "misaligned dst -> -2");

        /* Partial overlap: dst offset into the same allocation as src -> -2; exact alias allowed.
         * Layout of `one`: [src region n3][pad 8][dst region n3][pad 8]. */
        float* big = one.d;
        CHECK(fdit_optical_sculpt_apply_rgb_f32(big, nullptr, big + np, W, H, &cfg, nullptr) == -2, "partial overlap dst -> -2");
        /* Dodge partially overlapping the src region -> -2 (src/dst themselves disjoint here). */
        CHECK(fdit_optical_sculpt_apply_rgb_f32(big, big + n3 - 4u, big + n3 + 8u, W, H, &cfg, nullptr) == -2,
              "partial overlap dodge -> -2");

        /* cfg mutations -> -2. */
        struct Mut { const char* name; void (*fn)(FditOpticalSculptConfig*); };
        const Mut muts[] = {
            { "op NaN",   [](FditOpticalSculptConfig* c) { c->opacity = NAN; } },
            { "rad lo",   [](FditOpticalSculptConfig* c) { c->guided_radius = 3; } },
            { "rad hi",   [](FditOpticalSculptConfig* c) { c->guided_radius = 33; } },
            { "vlo>vhi",  [](FditOpticalSculptConfig* c) { c->var_edge_lo = 0.01f; c->var_edge_hi = 0.001f; } },
            { "knee>=lmax", [](FditOpticalSculptConfig* c) { c->L_knee = 0.9f; c->L_max = 0.9f; } },
            { "lin enum", [](FditOpticalSculptConfig* c) { c->input_is_linear = 2; } },
            { "reserved", [](FditOpticalSculptConfig* c) { c->reserved0 = 7; } },
            { "sig lo",   [](FditOpticalSculptConfig* c) { c->vignette_sigma = 0.1f; } },
            { "ev lo",    [](FditOpticalSculptConfig* c) { c->vignette_ev = -2.0f; } },
        };
        for (const Mut& m : muts) {
            FditOpticalSculptConfig mc = dflt;
            m.fn(&mc);
            char msg[128]; std::snprintf(msg, sizeof(msg), "cfg %s -> -2", m.name);
            CHECK(fdit_optical_sculpt_apply_rgb_f32(src.d, nullptr, dst.d, W, H, &mc, nullptr) == -2, msg);
        }

        /* Exact 0-ULP passthrough at opacity == 0: raw bit copy incl. NaN/Inf/3e38 patterns. */
        cfg.opacity = 0.0f;
        dst.poison();                                                 /* poison BEFORE the call */
        CHECK(fdit_optical_sculpt_apply_rgb_f32(src.d, nullptr, dst.d, W, H, &cfg, nullptr) == 0, "op==0 rc==0");
        std::vector<float> got(n3), want(n3);
        CUDA_OK(cudaMemcpy(got.data(), dst.d, n3 * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(want.data(), src.d, n3 * sizeof(float), cudaMemcpyDeviceToHost));
        bool bit_exact = true;
        for (size_t i = 0; i < n3; ++i) if (!bits_equal(got[i], want[i])) bit_exact = false;
        CHECK(bit_exact, "op==0 exact 0-ULP bit passthrough (uint32 pattern compare)");

        /* dst == src at opacity == 0 is a zero-cost no-op (rc 0, bits untouched). */
        CUDA_OK(cudaMemcpy(dst.d, src.d, n3 * sizeof(float), cudaMemcpyDeviceToDevice));
        CHECK(fdit_optical_sculpt_apply_rgb_f32(dst.d, nullptr, dst.d, W, H, &cfg, nullptr) == 0, "op==0 inplace no-op rc==0");

        src.release(); dst.release(); one.release();
    }

    /* ================================================================== */
    /* [1] Exhaustive parity matrix vs FDIT_OPTICAL_SCULPT_LEGACY=1.      */
    /* ================================================================== */
    std::printf("[1] parity matrix vs LEGACY\n");
    {
        const int sizes[][2] = { {1,1}, {7,5}, {17,31}, {64,64}, {127,93}, {513,389}, {1024,1024} };
        const int radii[] = { 4, 16, 32 };
        int combos = 0, ok_combos = 0;
        for (const auto& s : sizes) {
            for (int R : radii) {
                for (int lin = 0; lin <= 1; ++lin) {
                    for (int dg = 0; dg <= 1; ++dg) {
                        for (int mode = SMOOTH; mode <= HOSTILE; ++mode) {
                            char tag[96];
                            std::snprintf(tag, sizeof(tag), "%dx%d/R%d/L%d/D%d/C%s",
                                          s[0], s[1], R, lin, dg, mode == SMOOTH ? "smooth" : "hostile");
                            ++combos;
                            if (parity_combo(s[0], s[1], R, lin, dg != 0,
                                             mode == SMOOTH ? SMOOTH : HOSTILE, tag)) ++ok_combos;
                        }
                    }
                }
            }
        }
        char msg[128]; std::snprintf(msg, sizeof(msg), "parity matrix %d/%d combos max_abs<=2e-4 + finite", ok_combos, combos);
        CHECK(ok_combos == combos, msg);
    }

    /* ================================================================== */
    /* [2] Cold-pool 26MP SoL VRAM assertion + warm 3-cycle leak check.   */
    /*     Runs BEFORE any LEGACY=1 call at 26MP (legacy grows the pool   */
    /*     from 5 planes to 9 planes).                                    */
    /* ================================================================== */
    std::printf("[2] cold-pool 26MP VRAM + leak\n");
    {
        const int W = 4160, H = 6240;                                 /* 26MP frame */
        const size_t n3 = (size_t)W * (size_t)H * 3u;

        DevBuf src26, dst26;
        std::vector<float> src_h;
        fill_src(src_h, W, H, SMOOTH);
        src26.alloc(n3); src26.upload(src_h);
        dst26.alloc(n3); dst26.poison();

        FditOpticalSculptConfig cfg;
        fdit_optical_sculpt_default_config(&cfg);                     /* R=16 default */

        set_legacy_env(false);                                        /* SoL path only here */

        /* Cold-pool growth: first 26MP SoL call grows the static pool to 5 planes. */
        const size_t used0 = gpu_used_bytes();
        CHECK(used0 != ~(size_t)0, "memgetinfo pre-call ok");
        CHECK(fdit_optical_sculpt_apply_rgb_f32(src26.d, nullptr, dst26.d, W, H, &cfg, nullptr) == 0, "26MP SoL cold rc==0");
        const size_t used1 = gpu_used_bytes();
        const size_t delta = used1 > used0 ? used1 - used0 : 0;
        const size_t MiB = 1024u * 1024u;
        char msg[192]; std::snprintf(msg, sizeof(msg), "cold-pool 26MP SoL delta %.1f MiB <= 520 MiB", (double)delta / (double)MiB);
        CHECK(delta <= 520ull * MiB, msg);

        /* Warm-up cycle, then 3 repeated cycles must leak exactly 0 B. */
        dst26.poison();
        CHECK(fdit_optical_sculpt_apply_rgb_f32(src26.d, nullptr, dst26.d, W, H, &cfg, nullptr) == 0, "26MP SoL warmup rc==0");
        const size_t used_a = gpu_used_bytes();
        bool leak_ok = true; size_t last_delta = 0;
        for (int cyc = 0; cyc < 3; ++cyc) {
            dst26.poison();                                           /* poison before every cycle */
            if (fdit_optical_sculpt_apply_rgb_f32(src26.d, nullptr, dst26.d, W, H, &cfg, nullptr) != 0) { leak_ok = false; break; }
            const size_t used_b = gpu_used_bytes();
            last_delta = used_b > used_a ? used_b - used_a : 0;
            if (!leak_ok || last_delta != 0) { leak_ok = false; break; }
        }
        CHECK(leak_ok && last_delta == 0, "0 B VRAM leak across 3 repeated cycles (cudaMemGetInfo delta == 0)");

        src_h.clear(); src_h.shrink_to_fit();
        src26.release(); dst26.release();
    }

    /* ================================================================== */
    /* [3] Interleaved ABBA benchmark: LEGACY -> SoL -> SoL -> LEGACY.     */
    /*     2 warmup + 6 timed iterations per frame config.                 */
    /* ================================================================== */
    std::printf("[3] ABBA benchmark\n");
    {
        struct BenchCfg { int W, H, R; const char* name; DevBuf* src; DevBuf* dst; };

        DevBuf s2k, d2k;
        { std::vector<float> h; fill_src(h, 2048, 2048, SMOOTH); s2k.alloc((size_t)2048 * 2048 * 3u); s2k.upload(h); h.clear(); h.shrink_to_fit(); }
        d2k.alloc((size_t)2048 * 2048 * 3u); d2k.poison();

        BenchCfg cfgs[3] = {
            { 2048, 2048, 16, "2048x2048 R=16", &s2k, &d2k },
            { 4160, 6240, 16, "4160x6240 R=16", nullptr, nullptr },
            { 4160, 6240, 32, "4160x6240 R=32", nullptr, nullptr },
        };

        /* 26MP buffers shared by the two 26MP bench configs (allocated once). */
        DevBuf s26, d26;
        { std::vector<float> h; fill_src(h, 4160, 6240, SMOOTH); s26.alloc((size_t)4160 * 6240 * 3u); s26.upload(h); h.clear(); h.shrink_to_fit(); }
        d26.alloc((size_t)4160 * 6240 * 3u); d26.poison();
        cfgs[1].src = &s26; cfgs[1].dst = &d26;
        cfgs[2].src = &s26; cfgs[2].dst = &d26;

        cudaEvent_t t0 = nullptr, t1 = nullptr;
        CUDA_OK(cudaEventCreate(&t0)); CUDA_OK(cudaEventCreate(&t1));

        for (BenchCfg& bc : cfgs) {
            FditOpticalSculptConfig cfg;
            fdit_optical_sculpt_default_config(&cfg);
            cfg.guided_radius = bc.R;

            double sum_l = 0.0, sum_s = 0.0;                          /* legacy / SoL phase totals */
            bool rc_ok = true;

            auto run_phase = [&](bool legacy, bool timed) -> void {
                set_legacy_env(legacy);
                bc.dst->poison();                                     /* poison before every call */
                if (timed) CUDA_OK(cudaEventRecord(t0));
                const int rc = fdit_optical_sculpt_apply_rgb_f32(
                    bc.src->d, nullptr, bc.dst->d, bc.W, bc.H, &cfg, nullptr);
                if (rc != 0) rc_ok = false;
                if (timed) {
                    CUDA_OK(cudaEventRecord(t1));
                    CUDA_OK(cudaEventSynchronize(t1));
                    float ms = 0.0f;
                    CUDA_OK(cudaEventElapsedTime(&ms, t0, t1));
                    if (legacy) sum_l += (double)ms; else sum_s += (double)ms;
                } else {
                    CUDA_OK(cudaDeviceSynchronize());
                }
            };

            /* 2 warmup iterations of the full ABBA sequence (untimed). */
            for (int it = 0; it < 2; ++it) { run_phase(true, false); run_phase(false, false); run_phase(false, false); run_phase(true, false); }
            /* 6 timed interleaved ABBA iterations: LEGACY -> SoL -> SoL -> LEGACY. */
            for (int it = 0; it < 6; ++it) { run_phase(true, true); run_phase(false, true); run_phase(false, true); run_phase(true, true); }

            CHECK(rc_ok, "ABBA all phases rc==0");
            /* Each timed ABBA iteration runs LEGACY twice and SoL twice -> 12 samples per side. */
            const double mean_l = sum_l / 12.0, mean_s = sum_s / 12.0;
            char msg[256];
            std::snprintf(msg, sizeof(msg), "ABBA %s: legacy %.3f ms vs SoL %.3f ms (%.3fx)",
                          bc.name, mean_l, mean_s, mean_l > 0.0 ? mean_l / mean_s : 0.0);
            std::printf("  %s\n", msg);
            CHECK(mean_s > 0.0 && mean_l > 0.0, "ABBA timings positive");
            /* Every benchmarked frame is R=16 or R=32: the SoL path MUST beat legacy there. */
            CHECK(mean_s < mean_l, "ABBA SoL faster than legacy at R>=16");
        }

        CUDA_OK(cudaEventDestroy(t0)); CUDA_OK(cudaEventDestroy(t1));
        s2k.release(); d2k.release(); s26.release(); d26.release();
    }

    set_legacy_env(false);                                            /* leave env clean */
    std::printf("%s: %d/%d checks passed\n", g_fails ? "FAIL" : "PASS", g_checks - g_fails, g_checks);
    return g_fails ? 1 : 0;
}
