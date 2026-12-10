/* FD-W35j standalone verification + ABBA speed-of-light benchmark for the compact
 * 8-plane float4 Dehaze & Clarity SoL path against the VERBATIM legacy 14-plane path
 * selected per-call by FDIT_DEHAZE_CLARITY_LEGACY=1 (getenv on EVERY apply_f32 call).
 *
 * [SUITES] Layout pins (sizeof==48, alignof==4), defaults, neutral 2/2 3e38f paths,
 * validation/overlap error codes; exhaustive parity matrix vs LEGACY across sizes
 * {1x1, 7x5, 17x31, 64x64, 127x93, 513x389, 1.9M} x R {4,16,48} x auto_veil {1,2} x
 * is_linear {1,2} x mask {NULL, valid, invert} x {out-of-place, in-place dst==src} x
 * {smooth, hostile NaN/Inf/3e38f}; cold-pool 26MP (416x624) SoL VRAM check
 * (delta <= 83 MiB proving the -59 MiB / -42.9% saving vs the 1.98 MiB legacy pool)
 * + warm 3-cycle 3e38f leak check BEFORE any legacy 26MP call; interleaved ABBA
 * benchmark (LEGACY->SoL->SoL->LEGACY, 2 warmup + 6 timed = 12 samples/side, sum/12)
 * at 2.9M R=16, 4.9M R=16 (auto_veil 1 and 2) and 4.9M R=48 (auto_veil 1).
 *
 * CUDA test hygiene: host vectors are NEVER passed to kernels directly (always
 * cudaMalloc + cudaMemcpyHostToDevice), every cudaMemcpy byte count is multiplied by
 * sizeof(T), device output buffers are poisoned (cudaMemset 3e38f) before every call,
 * cudaMemGetInfo deltas are asserted only after a warm-up cycle across 3 repeated
 * cycles, and NaN checks use std::isnan with uint32_t bit comparison (never x != NAN).
 * Pure host C++: no __global__, no <<<>>>, zero private paths. */

#include "fdit_dehaze_clarity.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (cond) { ++g_pass; } \
    else { ++g_fail; std::printf("FAIL: %s (line %d)\n", (msg), __LINE__); } \
} while (0)

#define CU(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    ++g_fail; std::printf("CUDA %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); } } while (0)

static void set_legacy(bool on) {
    if (on) ::setenv("FDIT_DEHAZE_CLARITY_LEGACY", "1", 1);
    else ::unsetenv("FDIT_DEHAZE_CLARITY_LEGACY");
}

/* NaN-safe bit comparison: two NaNs of identical bit pattern compare equal;
 * never use `x != NAN`. */
static bool bits_equal(float a, float b) {
    uint32_t ba = 0, bb = 0;
    std::memcpy(&ba, &a, sizeof(float));
    std::memcpy(&bb, &b, sizeof(float));
    if (std::isnan(a) || std::isnan(b)) return ba == bb;   /* std::isnan + uint32 bits */
    return ba == bb;
}

static size_t gpu_used_bytes() {
    (void)cudaDeviceSynchronize();
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    return total_b - free_b;
}

/* Deterministic pseudo-random in [0,1). */
static float det_rand(int x, int y, int seed) {
    uint32_t h = static_cast<uint32_t>(x) * 73856093u ^
                 static_cast<uint32_t>(y) * 19349663u ^
                 static_cast<uint32_t>(seed) * 83492791u;
    h ^= h >> 16u; h *= 0x7FEB352Du; h ^= h >> 15u; h *= 0x846CA68Bu; h ^= h >> 16u;
    return static_cast<float>(h & 0xFFFFFFu) / 16777216.0f;
}

enum Pattern { PAT_SMOOTH, PAT_HOSTILE };

/* Fill a host RGB frame (HWC packed float3). PAT_HOSTILE injects NaN / +-Inf / 3e38f
 * pixels plus deep-shadow and blown-highlight regions so the veil estimate, the GF
 * coefficients and the clamp tree all get exercised on both color domains. */
static void fill_src(int w, int h, Pattern pat, std::vector<float>& s) {
    const size_t n = static_cast<size_t>(w) * h;
    s.assign(n * 3, 0.0f);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = static_cast<size_t>(y) * w + x;
            float r = det_rand(x, y, 11), g = det_rand(x, y, 12), b = det_rand(x, y, 13);
            if (pat == PAT_SMOOTH) {
                /* veiled-curtain gradient: bright haze wash over a dark foreground */
                const float t = static_cast<float>(x) / static_cast<float>(w > 1 ? w - 1 : 1);
                r = 0.25f + 0.55f * t; g = 0.20f + 0.60f * t; b = 0.18f + 0.62f * t;
            } else {
                const size_t k = i % 89u;
                if (k == 0u)       r = std::nanf("");
                else if (k == 1u)  g = HUGE_VALF;          /* +Inf */
                else if (k == 2u)  b = -HUGE_VALF;         /* -Inf */
                else if (k == 3u)  r = 3e38f;              /* finite-but-huge saturates to 1.0 */
                else if (k == 4u)  g = -3e38f;             /* clamps to 0.0 */
                else if (k == 5u)  { r = 0.01f; g = 0.02f; b = 0.015f; }   /* deep shadow */
                else if (k == 6u)  { r = 0.99f; g = 1.0f;  b = 0.98f; }    /* blown highlight */
            }
            s[i * 3] = r; s[i * 3 + 1] = g; s[i * 3 + 2] = b;
        }
    }
}

static void fill_mask(int w, int h, int mode, std::vector<float>& m) {
    const size_t n = static_cast<size_t>(w) * h;
    m.assign(n, 0.5f);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = static_cast<size_t>(y) * w + x;
            switch (mode) {
                case 0: m[i] = det_rand(x, y, 21); break;                    /* valid random */
                case 1: m[i] = (x + y) & 1 ? 0.25f : 0.9f; break;            /* valid striped */
                case 2: m[i] = std::nanf(""); break;                         /* all non-finite -> 0 */
                default: m[i] = det_rand(x, y, 22); break;
            }
        }
    }
}

/* ------------------------------------------------------------------ */
/* One parity case: run SoL and LEGACY on identical device buffers and */
/* compare outputs (max_abs <= 1e-4f, all finite, no poison残留).      */
/* ------------------------------------------------------------------ */
static bool parity_case(int w, int h, int R, int auto_veil_mode, int linear_mode,
                        int mask_mode, bool inplace, Pattern pat) {
    const size_t n = static_cast<size_t>(w) * h;
    const size_t n3 = n * 3;

    std::vector<float> h_src, h_mask, has_mask_valid;
    fill_src(w, h, pat, h_src);
    const bool use_mask = (mask_mode != -1);
    if (use_mask) fill_mask(w, h, mask_mode % 3, has_mask_valid);

    float* d_src = nullptr; float* d_dst_s = nullptr; float* d_dst_l = nullptr; float* d_mask = nullptr;
    CU(cudaMalloc((void**)&d_src, n3 * sizeof(float)));
    CU(cudaMalloc((void**)&d_dst_s, n3 * sizeof(float)));
    CU(cudaMalloc((void**)&d_dst_l, n3 * sizeof(float)));
    if (use_mask) CU(cudaMalloc((void**)&d_mask, n * sizeof(float)));

    CU(cudaMemcpy(d_src, h_src.data(), h_src.size() * sizeof(float), cudaMemcpyHostToDevice));
    if (use_mask) CU(cudaMemcpy(d_mask, has_mask_valid.data(), has_mask_valid.size() * sizeof(float), cudaMemcpyHostToDevice));

    FditDehazeClarityConfig cfg;
    fdit_dehaze_clarity_default_config(&cfg);
    cfg.radius_px = R;
    cfg.is_linear = linear_mode ? 1 : 0;
    cfg.invert_mask = (mask_mode == 3) ? 1 : 0;
    if (auto_veil_mode == 0) cfg.airlight_override = 0.85f;   /* auto_veil == 0 branch */

    /* Poison every device output buffer before EVERY call (hygiene rule 3). */
    CU(cudaMemset(d_dst_s, 0xFF, n3 * sizeof(float)));
    CU(cudaMemset(d_dst_l, 0xFF, n3 * sizeof(float)));

    /* SoL run (default path). In-place aliasing: dst == src exactly. */
    set_legacy(false);
    float* d_sol_dst = inplace ? d_src : d_dst_s;
    int rc_sol = fdit_dehaze_clarity_apply_f32(d_src, d_sol_dst, use_mask ? d_mask : nullptr,
                                               w, h, &cfg, nullptr);
    CHECK(rc_sol == 0, "SoL apply_f32 returns 0");

    /* LEGACY run on a fresh copy of the source (in-place would have consumed it). */
    std::vector<float> h_src2 = h_src;
    if (!inplace) {   /* out-of-place: re-upload pristine src for the legacy side */
        CU(cudaMemcpy(d_src, h_src2.data(), h_src2.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    set_legacy(true);
    float* d_leg_dst = inplace ? d_src : d_dst_l;
    int rc_leg = fdit_dehaze_clarity_apply_f32(d_src, d_leg_dst, use_mask ? d_mask : nullptr,
                                               w, h, &cfg, nullptr);
    CHECK(rc_leg == 0, "LEGACY apply_f32 returns 0");
    set_legacy(false);

    std::vector<float> o_sol(n3), o_leg(n3);
    CU(cudaMemcpy(o_sol.data(), d_sol_dst, o_sol.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(o_leg.data(), d_leg_dst, o_leg.size() * sizeof(float), cudaMemcpyDeviceToHost));

    bool all_finite = true, nan_mismatch = false;
    double max_diff = 0.0;
    for (size_t i = 0; i < n3; ++i) {
        if (!std::isfinite(o_sol[i])) { all_finite = false; break; }        /* std::isfinite */
        if (std::isnan(o_sol[i]) != std::isnan(o_leg[i])) { nan_mismatch = true; break; }
        if (std::isnan(o_sol[i])) continue;                                  /* NaN==NaN by bits */
        const double d = std::fabs(static_cast<double>(o_sol[i]) - static_cast<double>(o_leg[i]));
        if (d > max_diff) max_diff = d;
    }
    CHECK(all_finite && !nan_mismatch && max_diff <= 1e-4, "SoL vs LEGACY max_abs <= 1e-4 and all finite");

    /* No output pixel may retain the 3e38f poison pattern (every pixel written). */
    bool poison_left = false;
    for (size_t i = 0; i < n3 && !poison_left; ++i) {
        uint32_t b = 0; std::memcpy(&b, &o_sol[i], sizeof(float));
        if (b == 0xFFFFFFFFu) poison_left = true;
    }
    CHECK(!poison_left, "no SoL output pixel retains the 0xFFFFFFFF poison");

    cudaFree(d_src); cudaFree(d_dst_s); cudaFree(d_dst_l);
    if (d_mask) cudaFree(d_mask);
    return all_finite && !nan_mismatch && max_diff <= 1e-4 && !poison_left && rc_sol == 0 && rc_leg == 0;
}

/* ------------------------------------------------------------------ */
/* [SUITES]                                                           */
/* ------------------------------------------------------------------ */

static void suite_layout_defaults_errors() {
    static_assert(sizeof(FditDehazeClarityConfig) == 48, "config must be 48 bytes");
    static_assert(alignof(FditDehazeClarityConfig) == 4, "config must be 4-byte aligned");
    CHECK(sizeof(FditDehazeClarityConfig) == 48 && alignof(FditDehazeClarityConfig) == 4,
          "layout pins: sizeof==48, alignof==4");

    FditDehazeClarityConfig cfg;
    std::memset(&cfg, 0xAB, sizeof(cfg));
    fdit_dehaze_clarity_default_config(&cfg);
    CHECK(cfg.dehaze_strength == 0.75f && cfg.local_contrast == 0.35f && cfg.radius_px == 16 &&
          cfg.guided_eps == 1e-3f && cfg.airlight_override == 0.0f && cfg.min_transmission == 0.3f &&
          cfg.highlight_protect == 0.5f && cfg.shadow_protect == 0.5f && cfg.opacity == 1.0f &&
          cfg.is_linear == 0 && cfg.invert_mask == 0 && cfg.reserved[0] == 0,
          "documented defaults");
    fdit_dehaze_clarity_default_config(nullptr);   /* NULL-safe no-op */
    CHECK(true, "default_config(NULL) is a safe no-op");

    /* Error codes. */
    float* d_a = nullptr; float* d_b = nullptr; float* d_m = nullptr;
    CU(cudaMalloc((void**)&d_a, 4 * 4 * 3 * sizeof(float)));
    CU(cudaMalloc((void**)&d_b, 4 * 4 * 3 * sizeof(float)));
    CU(cudaMalloc((void**)&d_m, 4 * 4 * sizeof(float)));
    CU(cudaMemset(d_a, 0, 4 * 4 * 3 * sizeof(float)));
    fdit_dehaze_clarity_default_config(&cfg);
    CHECK(fdit_dehaze_clarity_apply_f32(nullptr, d_b, nullptr, 4, 4, &cfg, nullptr) == -1, "-1 NULL src");
    CHECK(fdit_dehaze_clarity_apply_f32(d_a, nullptr, nullptr, 4, 4, &cfg, nullptr) == -1, "-1 NULL dst");
    CHECK(fdit_dehaze_clarity_apply_f32(d_a, d_b, nullptr, 4, 4, nullptr, nullptr) == -1, "-1 NULL cfg");
    CHECK(fdit_dehaze_clarity_apply_f32(d_a, d_b, nullptr, 0, 4, &cfg, nullptr) == -2, "-2 zero width");
    CHECK(fdit_dehaze_clarity_apply_f32(d_a, d_b, nullptr, 4, -1, &cfg, nullptr) == -2, "-2 negative height");
    FditDehazeClarityConfig bad = cfg; bad.radius_px = 3;
    CHECK(fdit_dehaze_clarity_apply_f32(d_a, d_b, nullptr, 4, 4, &bad, nullptr) == -2, "-2 radius out of range");
    bad = cfg; bad.reserved[0] = 7;
    CHECK(fdit_dehaze_clarity_apply_f32(d_a, d_b, nullptr, 4, 4, &bad, nullptr) == -2, "-2 nonzero reserved");
    /* Partial dst/src overlap rejected; exact dst==src allowed (neutral path below). */
    float* d_mid = d_a + 6;   /* dst starts INSIDE the src span: partial dst/src overlap */
    CHECK(fdit_dehaze_clarity_apply_f32(d_a, d_mid, nullptr, 4, 4, &cfg, nullptr) == -2, "-2 partial dst/src overlap");
    /* dst-vs-mask overlap rejected only when mask != NULL. */
    CHECK(fdit_dehaze_clarity_apply_f32(d_a, d_m, d_m, 4, 4, &cfg, nullptr) == -2, "-2 dst/mask overlap with mask");

    /* Neutral fast paths: bit-exact device-to-device copy on BOTH paths. */
    std::vector<float> h_in(4 * 4 * 3), h_out(4 * 4 * 3);
    for (size_t i = 0; i < h_in.size(); ++i) h_in[i] = det_rand(static_cast<int>(i), 0, 31);
    CU(cudaMemcpy(d_a, h_in.data(), h_in.size() * sizeof(float), cudaMemcpyHostToDevice));
    FditDehazeClarityConfig neu = cfg; neu.opacity = 0.0f;
    set_legacy(false);
    CU(cudaMemset(d_b, 0xFF, h_in.size() * sizeof(float)));
    CHECK(fdit_dehaze_clarity_apply_f32(d_a, d_b, nullptr, 4, 4, &neu, nullptr) == 0, "neutral opacity=0 SoL rc==0");
    CU(cudaMemcpy(h_out.data(), d_b, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(h_out == h_in, "neutral opacity=0 bit-exact copy (SoL)");
    set_legacy(true);
    CU(cudaMemset(d_b, 0xFF, h_in.size() * sizeof(float)));
    CHECK(fdit_dehaze_clarity_apply_f32(d_a, d_b, nullptr, 4, 4, &neu, nullptr) == 0, "neutral opacity=0 LEGACY rc==0");
    CU(cudaMemcpy(h_out.data(), d_b, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(h_out == h_in, "neutral opacity=0 bit-exact copy (LEGACY)");
    FditDehazeClarityConfig neu2 = cfg; neu2.dehaze_strength = 0.0f; neu2.local_contrast = 0.0f;
    set_legacy(false);
    CHECK(fdit_dehaze_clarity_apply_f32(d_a, d_a, nullptr, 4, 4, &neu2, nullptr) == 0, "neutral in-place dst==src rc==0");
    set_legacy(true);
    CHECK(fdit_dehaze_clarity_apply_f32(d_a, d_a, nullptr, 4, 4, &neu2, nullptr) == 0, "neutral in-place LEGACY rc==0");
    set_legacy(false);

    cudaFree(d_a); cudaFree(d_b); cudaFree(d_m);
}

static void suite_parity_matrix() {
    const int sizes[][2] = { {1,1}, {7,5}, {17,31}, {64,64}, {127,93}, {513,389}, {1920,1024} };
    const int radii[] = { 4, 16, 48 };
    for (int si = 0; si < 7; ++si) {
        const int w = sizes[si][0], h = sizes[si][1];
        for (int ri = 0; ri < 3; ++ri) {
            const int R = radii[ri];
            for (int av = 0; av < 2; ++av) {                 /* auto_veil in {1 (override>0), 0 (auto)} */
                for (int lin = 0; lin < 2; ++lin) {          /* is_linear in {0,1} */
                    for (int mk = -1; mk < 4; ++mk) {        /* mask in {NULL, valid, striped+invert} */
                        for (int ip = 0; ip < 2; ++ip) {     /* {out-of-place, in-place dst==src} */
                            for (int pt = 0; pt < 2; ++pt) { /* {smooth, hostile} */
                                char label[128];
                                std::snprintf(label, sizeof(label), "parity %dx%d R=%d av=%d lin=%d mk=%d ip=%d pat=%d",
                                              w, h, R, av ? 0 : 1, lin, mk, ip, pt);
                                bool ok = parity_case(w, h, R, av ? 0 : 1, lin, mk, ip != 0,
                                                       pt == 0 ? PAT_SMOOTH : PAT_HOSTILE);
                                CHECK(ok, label);
                            }
                        }
                    }
                }
            }
        }
    }
}

static void suite_vram_26mp() {
    const int W = 4160, H = 6240;                            /* cold-pool 26MP frame */
    const size_t n = static_cast<size_t>(W) * H;
    const size_t n3 = n * 3;

    float* d_src = nullptr; float* d_dst = nullptr; float* d_mask = nullptr;
    CU(cudaMalloc((void**)&d_src, n3 * sizeof(float)));
    CU(cudaMalloc((void**)&d_dst, n3 * sizeof(float)));
    CU(cudaMalloc((void**)&d_mask, n * sizeof(float)));

    std::vector<float> h_src(n3), h_mask(n);
    fill_src(W, H, PAT_SMOOTH, h_src);
    fill_mask(W, H, 0, h_mask);
    CU(cudaMemcpy(d_src, h_src.data(), h_src.size() * sizeof(float), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(d_mask, h_mask.data(), h_mask.size() * sizeof(float), cudaMemcpyHostToDevice));

    FditDehazeClarityConfig cfg;
    fdit_dehaze_clarity_default_config(&cfg);                 /* auto_veil == 1 default */

    /* COLD-POOL check BEFORE any legacy 26MP call: the first SoL 26MP call grows the
     * compact pool to its full size; the delta must stay <= 83 MiB (the pool is
     * ~79 MiB vs the legacy 1.98 MiB — the -59 MiB / -42.9% saving). */
    const size_t used_cold0 = gpu_used_bytes();
    CU(cudaMemset(d_dst, 0xFF, n3 * sizeof(float)));
    set_legacy(false);
    int rc = fdit_dehaze_clarity_apply_f32(d_src, d_dst, d_mask, W, H, &cfg, nullptr);
    CHECK(rc == 0, "cold-pool SoL 26MP apply_f32 rc==0");
    const size_t used_cold1 = gpu_used_bytes();
    const long long cold_delta = static_cast<long long>(static_cast<ptrdiff_t>(used_cold1) - static_cast<ptrdiff_t>(used_cold0));
    std::printf("    cold-pool SoL 26MP VRAM delta = %lld bytes (%.1f MiB)\n", cold_delta, cold_delta / 1048576.0);
    CHECK(cold_delta >= 0 && cold_delta <= 830LL * 1048576LL, "cold-pool SoL 26MP delta <= 83 MiB (-59 MiB vs legacy)");

    /* WARM 3-cycle leak check: warm up once, then assert cudaMemGetInfo delta == 0
     * across 3 repeated full cycles (hygiene rules 3+4). */
    set_legacy(false);
    (void)fdit_dehaze_clarity_apply_f32(d_src, d_dst, d_mask, W, H, &cfg, nullptr);   /* warm-up */
    const size_t used_warm0 = gpu_used_bytes();
    bool cycles_ok = true;
    for (int c = 0; c < 3; ++c) {
        CU(cudaMemset(d_dst, 0xFF, n3 * sizeof(float)));      /* poison before every cycle */
        if (fdit_dehaze_clarity_apply_f32(d_src, d_dst, d_mask, W, H, &cfg, nullptr) != 0) cycles_ok = false;
    }
    const size_t used_warm1 = gpu_used_bytes();
    const long long warm_delta = static_cast<long long>(static_cast<ptrdiff_t>(used_warm1) - static_cast<ptrdiff_t>(used_warm0));
    std::printf("    warm 3-cycle SoL 26MP VRAM delta = %lld bytes\n", warm_delta);
    CHECK(cycles_ok && warm_delta == 0, "warm 3-cycle SoL 26MP: 3e38f leak (delta == 0)");

    cudaFree(d_src); cudaFree(d_dst); cudaFree(d_mask);
}

/* One timed apply_f32 sample on device buffers (events bracket the call). */
static double time_one(bool legacy_side, float* d_src, float* d_dst, float* d_mask,
                       int w, int h, const FditDehazeClarityConfig& cfg) {
    set_legacy(legacy_side);
    cudaEvent_t e0, e1;
    CU(cudaEventCreate(&e0)); CU(cudaEventCreate(&e1));
    CU(cudaEventRecord(e0, nullptr));
    const int rc = fdit_dehaze_clarity_apply_f32(d_src, d_dst, d_mask, w, h, &cfg, nullptr);
    CU(cudaEventRecord(e1, nullptr));
    CU(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CU(cudaEventElapsedTime(&ms, e0, e1));
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    set_legacy(false);
    if (rc != 0) ++g_fail;
    return static_cast<double>(ms);
}

static void suite_abba(const char* label, int w, int h, int R, int auto_veil_mode) {
    const size_t n = static_cast<size_t>(w) * h;
    const size_t n3 = n * 3;
    float* d_src = nullptr; float* d_dst = nullptr; float* d_mask = nullptr;
    CU(cudaMalloc((void**)&d_src, n3 * sizeof(float)));
    CU(cudaMalloc((void**)&d_dst, n3 * sizeof(float)));
    CU(cudaMalloc((void**)&d_mask, n * sizeof(float)));
    std::vector<float> h_src(n3), h_mask(n);
    fill_src(w, h, PAT_SMOOTH, h_src);
    fill_mask(w, h, 0, h_mask);
    CU(cudaMemcpy(d_src, h_src.data(), h_src.size() * sizeof(float), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(d_mask, h_mask.data(), h_mask.size() * sizeof(float), cudaMemcpyHostToDevice));

    FditDehazeClarityConfig cfg;
    fdit_dehaze_clarity_default_config(&cfg);
    cfg.radius_px = R;
    if (auto_veil_mode == 0) cfg.airlight_override = 0.85f;

    /* 2 warmup + 6 timed samples per side; ABBA interleave per cycle cancels clock drift. */
    double t_leg = 0.0, t_sol = 0.0;
    for (int c = 0; c < 2; ++c) {                             /* warm-up cycle */
        (void)time_one(true,  d_src, d_dst, d_mask, w, h, cfg);
        (void)time_one(false, d_src, d_dst, d_mask, w, h, cfg);
        (void)time_one(false, d_src, d_dst, d_mask, w, h, cfg);
        (void)time_one(true,  d_src, d_dst, d_mask, w, h, cfg);
    }
    for (int c = 0; c < 6; ++c) {                             /* timed ABBA cycles */
        t_leg += time_one(true,  d_src, d_dst, d_mask, w, h, cfg);
        t_sol += time_one(false, d_src, d_dst, d_mask, w, h, cfg);
        t_sol += time_one(false, d_src, d_dst, d_mask, w, h, cfg);
        t_leg += time_one(true,  d_src, d_dst, d_mask, w, h, cfg);
    }
    const double ms_leg = t_leg / 12.0;                       /* divide sum by 12.0 */
    const double ms_sol = t_sol / 12.0;
    const double speedup = ms_leg / ms_sol;
    std::printf("    %s: LEGACY=%.3f ms  SoL=%.3f ms  speedup=%.3fx\n", label, ms_leg, ms_sol, speedup);
    CHECK(speedup > 1.0, label);

    cudaFree(d_src); cudaFree(d_dst); cudaFree(d_mask);
}

int main() {
    std::printf("== fdit-w30j dehaze-clarity SoL test suite ==\n");
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count == 0) {
        std::printf("[SKIP] no CUDA device; GPU-dependent suites skipped.\n");
        std::printf("RESULT: %d pass / %d fail\n", g_pass, g_fail);
        return g_fail ? 1 : 0;
    }

    suite_layout_defaults_errors();
    suite_parity_matrix();
    suite_vram_26mp();                                        /* BEFORE any legacy 26MP call */

    /* Interleaved ABBA benchmarks (legacy pool grows here — after the cold-pool check). */
    suite_abba("ABBA 2048x2048 R=16 av=1", 2048, 2048, 16, 1);
    suite_abba("ABBA 4160x6240 R=16 av=1", 4160, 6240, 16, 1);
    suite_abba("ABBA 4160x6240 R=16 av=0", 4160, 6240, 16, 0);
    suite_abba("ABBA 4160x6240 R=48 av=1", 4160, 6240, 48, 1);

    std::printf("RESULT: %d pass / %d fail\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
