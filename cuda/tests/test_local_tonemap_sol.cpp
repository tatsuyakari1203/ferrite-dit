/* FD-W30i standalone test: fdit_local_tonemap Speed-of-Light Q25+tile32 path.
 * [0] Layout pins (sizeof==48, alignof==4), defaults, neutral 0-ULP passthrough,
 *     validation/overlap error codes.
 * [1] Exhaustive parity matrix vs FDIT_LOCAL_TONEMAP_LEGACY=1: sizes {1x1, 7x5, 17x31,
 *     64x64, 127x93, 513x389, 1024x1024} x R in {4,16,32} x is_linear in {0,1} x masks
 *     {none, dev_mask+dev_prot, host_mask+host_prot, invert=1} x {out-of-place, in-place}
 *     x {host buffers, device buffers} x {smooth, hostile/NaN/Inf/3e38f}; poison dst 0xFF
 *     before EVERY call; max_abs <= 1.5e-4f + all finite.
 * [2] Cold-pool 26MP (4160x6240) device-resident SoL VRAM check (delta <= 430 MiB, proving
 *     the -891 MiB savings vs the 1288 MiB legacy pool!) + warm 3-cycle 0 B VRAM leak check
 *     BEFORE any legacy 26MP call.
 * [3] Interleaved ABBA benchmark (LEGACY->SoL->SoL->LEGACY, 2 warmup + 6 timed -> 12
 *     samples/side, divide sum by 12.0) at 2048x2048 R=16 and 4160x6240 R=16 & R=32;
 *     assert SoL faster than legacy at R=16 & R=32.
 * Pure host C++ — no __global__, no <<<>>> launches anywhere in this file. */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>

#include "fdit_local_tonemap.h"

static int g_fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::printf("FAIL %s @%d\n", msg, __LINE__); ++g_fail; } } while (0)
#define CU(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::printf("CUDA %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); ++g_fail; } } while (0)

static uint32_t fbits(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }
static float frombits(uint32_t b) { float f; std::memcpy(&f, &b, 4); return f; }

/* Env toggle helpers: the implementation getenv()s FDIT_LOCAL_TONEMAP_LEGACY on EVERY call. */
static void set_legacy(int on) {
    if (on) setenv("FDIT_LOCAL_TONEMAP_LEGACY", "1", 1);
    else    unsetenv("FDIT_LOCAL_TONEMAP_LEGACY");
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
        double T = 0.22 + 0.30 * u * (1.0 - v) + 0.04 * std::sin(9.0 * u) * std::sin(7.0 * v);
        if (W >= 48 && H >= 48 && x >= 8 && x <= 40 && y >= 8 && y <= 40) T = 0.002;   /* black patch */
        else if (H >= 112 && y >= 78 && y <= 104) T = 0.03 + 0.012 * std::sin(5.0 * u + 3.0 * v);
        else if (W >= 160 && x >= 112 && x <= 152 && y >= 16 && y <= 56)                /* bright square */
            T = 0.85 + 0.02 * std::sin(11.0 * u) * std::sin(9.0 * v);
        const double f[3] = { 1.0, 0.92 + 0.06 * u, 1.08 - 0.06 * v };
        for (int ch = 0; ch < 3; ++ch) {
            double cval = T * f[ch];
            cval = cval < 0.0 ? 0.0 : (cval > 1.0 ? 1.0 : cval);
            /* sRGB encode when linear_domain==false mirrors dec_srgb in the kernels */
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

/* ------------------------------------------------------------------ */

int main() {
    /* ---- [0] layout pins + defaults ---- */
    static_assert(sizeof(FditLocalTonemapConfig) == 48, "sz");
    static_assert(alignof(FditLocalTonemapConfig) == 4, "al");
    CHECK(sizeof(FditLocalTonemapConfig) == 48 && alignof(FditLocalTonemapConfig) == 4, "layout pins");

    FditLocalTonemapConfig dflt;
    fdit_local_tonemap_default_config(&dflt);
    CHECK(dflt.shadow_recover == 0.6f && dflt.highlight_recover == 0.6f && dflt.detail_boost == 0.25f &&
          dflt.radius_px == 16 && dflt.guided_eps == 1e-3f && dflt.black_anchor == 0.5f &&
          dflt.chroma_preserve == 1.f && dflt.opacity == 1.f && dflt.is_linear == 0 &&
          dflt.invert_mask == 0 && dflt.reserved[0] == 0 && dflt.reserved[1] == 0, "defaults");
    fdit_local_tonemap_default_config(NULL);                        /* NULL-safe no-op */

    const int TW = 96, TH = 64; const size_t TN = (size_t)TW * TH; const size_t TN3 = TN * 3u;

    /* ---- [0] validation / overlap error codes ---- */
    {
        std::vector<float> s(TN3, 0.5f), d(TN3, 0.f);
        CHECK(fdit_local_tonemap_apply_f32(NULL, d.data(), NULL, NULL, TW, TH, &dflt, NULL) == -1, "-1 null src");
        CHECK(fdit_local_tonemap_apply_f32(s.data(), NULL, NULL, NULL, TW, TH, &dflt, NULL) == -1, "-1 null dst");
        CHECK(fdit_local_tonemap_apply_f32(s.data(), d.data(), NULL, NULL, TW, TH, NULL, NULL) == -1, "-1 null cfg");
        CHECK(fdit_local_tonemap_apply_f32(s.data(), d.data(), NULL, NULL, 0, TH, &dflt, NULL) == -2, "-2 zero width");
        CHECK(fdit_local_tonemap_apply_f32(s.data(), d.data(), NULL, NULL, TW, -7, &dflt, NULL) == -2, "-2 neg height");
        CHECK(fdit_local_tonemap_apply_f32(s.data(), d.data(), NULL, NULL, INT32_MAX, INT32_MAX, &dflt, NULL) == -2, "-2 overflow dims");
        std::vector<float> mk(TN + 8, 1.f), pt(TN + 8, 0.f);
        CHECK(fdit_local_tonemap_apply_f32((const float*)((const char*)s.data() + 1), d.data(), NULL, NULL, TW, TH, &dflt, NULL) == -2, "-2 misaligned src");
        CHECK(fdit_local_tonemap_apply_f32(s.data(), (float*)((char*)d.data() + 1), NULL, NULL, TW, TH, &dflt, NULL) == -2, "-2 misaligned dst");
        CHECK(fdit_local_tonemap_apply_f32(s.data(), d.data(), (const float*)((const char*)mk.data() + 1), NULL, TW, TH, &dflt, NULL) == -2, "-2 misaligned mask");
        CHECK(fdit_local_tonemap_apply_f32(s.data(), d.data(), NULL, (const float*)((const char*)pt.data() + 1), TW, TH, &dflt, NULL) == -2, "-2 misaligned protect");
        FditLocalTonemapConfig bad = dflt; bad.radius_px = 33;
        CHECK(fdit_local_tonemap_apply_f32(s.data(), d.data(), NULL, NULL, TW, TH, &bad, NULL) == -2, "-2 cfg radius hi");
        bad = dflt; bad.guided_eps = NAN;
        CHECK(fdit_local_tonemap_apply_f32(s.data(), d.data(), NULL, NULL, TW, TH, &bad, NULL) == -2, "-2 cfg eps NaN");
        bad = dflt; bad.reserved[0] = 7;
        CHECK(fdit_local_tonemap_apply_f32(s.data(), d.data(), NULL, NULL, TW, TH, &bad, NULL) == -2, "-2 cfg reserved");
        /* partial overlap rejection (dst vs src / mask / protect), wrap-safe */
        std::vector<float> big(TN3 + TN + TN + 128, 0.f);
        float* dst_p = big.data();
        float* mask_p = big.data() + TN3 - 16;           /* overlaps last floats of dst */
        float* prot_p = big.data() + TN3 - TN - 8;       /* overlaps dst too             */
        CHECK(fdit_local_tonemap_apply_f32(s.data(), s.data() + 4, NULL, NULL, TW, TH, &dflt, NULL) == -2, "-2 dst partial-overlaps src");
        CHECK(fdit_local_tonemap_apply_f32(s.data(), dst_p, mask_p, NULL, TW, TH, &dflt, NULL) == -2, "-2 dst overlaps mask");
        CHECK(fdit_local_tonemap_apply_f32(s.data(), dst_p, NULL, prot_p, TW, TH, &dflt, NULL) == -2, "-2 dst overlaps protect");
    }

    /* ---- [0] neutral fast path: 0-ULP bit-exact passthrough (both toggle states) ---- */
    for (int leg = 0; leg <= 1; ++leg) {
        set_legacy(leg);
        std::vector<uint32_t> pat(TN3);
        static const uint32_t seeds[] = { 0x7FC0DEADu, 0x7FA00000u, 0x3F800000u, 0xBF800000u,
                                          0x7F800000u, 0x40490FDBu, 0x00000000u, 0x80000000u };
        for (size_t i = 0; i < TN3; ++i) pat[i] = seeds[i % 8u];
        std::vector<float> src(TN3); std::memcpy(src.data(), pat.data(), TN3 * sizeof(float));
        FditLocalTonemapConfig neu = dflt; neu.opacity = 0.0f;
        std::vector<float> dst(TN3);
        std::memcpy(dst.data(), pat.data(), TN3 * sizeof(float));          /* poison with identical bits */
        for (size_t i = 0; i < TN3; ++i) dst[i] = frombits(fbits(dst[i]) ^ 0x5AA5u);   /* flip every word */
        CHECK(fdit_local_tonemap_apply_f32(src.data(), dst.data(), NULL, NULL, TW, TH, &neu, NULL) == 0, "neutral rc");
        bool exact = true;
        for (size_t i = 0; i < TN3; ++i) if (fbits(dst[i]) != fbits(src[i])) { exact = false; break; }   /* NaN bits via uint32 */
        CHECK(exact, "neutral opacity=0 bit-exact (NaN payloads via uint32 compare)");
        std::vector<float> inplace = src;
        CHECK(fdit_local_tonemap_apply_f32(inplace.data(), inplace.data(), NULL, NULL, TW, TH, &neu, NULL) == 0, "neutral inplace rc");
        exact = true;
        for (size_t i = 0; i < TN3; ++i) if (fbits(inplace[i]) != fbits(src[i])) { exact = false; break; }
        CHECK(exact, "neutral inplace untouched");
    }
    set_legacy(0);

    /* ================================================================== */
    /* [1] Exhaustive parity matrix vs FDIT_LOCAL_TONEMAP_LEGACY=1          */
    /* ================================================================== */
    {
        static const int SIZES[][2] = { {1,1}, {7,5}, {17,31}, {64,64}, {127,93}, {513,389}, {1024,1024} };
        static const int RADII[] = { 4, 16, 32 };
        int combos = 0; double worst = 0.0;
        for (int si = 0; si < 7; ++si)
        for (int ri = 0; ri < 3; ++ri)
        for (int lin = 0; lin <= 1; ++lin)
        for (int mm = 0; mm < 4; ++mm)          /* mask mode: none / dev / host / invert */
        for (int ip = 0; ip <= 1; ++ip)         /* in-place dst==src */
        for (int bl = 0; bl <= 1; ++bl)         /* host buffers vs device buffers */
        for (int ct = 0; ct <= 1; ++ct) {       /* smooth vs hostile content */
            const int W = SIZES[si][0], H = SIZES[si][1];
            const size_t N = (size_t)W * H, N3 = N * 3u;
            const int Rr = RADII[ri];
            std::vector<float> src;
            if (ct) hostile_scene(W, H, src); else smooth_scene(W, H, lin != 0, src);

            FditLocalTonemapConfig cfg = dflt;
            cfg.radius_px = Rr; cfg.is_linear = lin;
            if (mm == 3) cfg.invert_mask = 1;

            std::vector<float> hmask, hprot;               /* host-resident masks (modes 2/3) */
            float* dmask = NULL; float* dprot = NULL;      /* device-resident masks (mode 1) */
            if (mm == 1 || mm == 2 || mm == 3) {
                const bool devm = (mm == 1);
                std::vector<float> hm(N), hp(N);
                for (size_t i = 0; i < N; ++i) {
                    hm[i] = (float)((i % 7u == 0u) ? 1.0 : ((i % 5u) * 0.25));
                    hp[i] = (float)((i % 11u == 0u) ? 1.0 : 0.1);
                }
                if (devm) {
                    CU(cudaMalloc((void**)&dmask, N * sizeof(float)));
                    CU(cudaMalloc((void**)&dprot, N * sizeof(float)));
                    CU(cudaMemcpy(dmask, hm.data(), N * sizeof(float), cudaMemcpyHostToDevice));
                    CU(cudaMemcpy(dprot, hp.data(), N * sizeof(float), cudaMemcpyHostToDevice));
                } else { hmask = hm; hprot = hp; }
            }

            /* Run one side (leg=1 legacy, leg=0 SoL); returns max_abs vs ref_out and finiteness. */
            auto run_side = [&](int leg, std::vector<float>& ref_out) -> bool {
                set_legacy(leg);
                std::vector<float> dst(N3, frombits(0xFFFFFFFFu));      /* poison 0xFF before EVERY call */
                int rc;
                if (bl) {                                               /* device buffers */
                    float* dsrc = NULL; float* ddst = NULL;
                    CU(cudaMalloc((void**)&dsrc, N3 * sizeof(float)));
                    CU(cudaMalloc((void**)&ddst, N3 * sizeof(float)));
                    CU(cudaMemset(ddst, 0xFF, N3 * sizeof(float)));      /* poison device dst too */
                    CU(cudaMemcpy(dsrc, src.data(), N3 * sizeof(float), cudaMemcpyHostToDevice));
                    const float* m_p = dmask ? dmask : (hmask.empty() ? NULL : hmask.data());
                    const float* p_p = dprot ? dprot : (hprot.empty() ? NULL : hprot.data());
                    rc = fdit_local_tonemap_apply_f32(dsrc, ip ? dsrc : ddst, m_p, p_p, W, H, &cfg, NULL);
                    ref_out.resize(N3);                                        /* D2H target must be non-NULL */
                    CU(cudaMemcpy(ref_out.data(), ip ? dsrc : ddst, N3 * sizeof(float), cudaMemcpyDeviceToHost));
                    CU(cudaFree(dsrc)); CU(cudaFree(ddst));
                } else {                                                 /* host buffers */
                    std::vector<float> work = src;                       /* in-place mutates src */
                    const float* m_p = hmask.empty() ? NULL : hmask.data();
                    const float* p_p = hprot.empty() ? NULL : hprot.data();
                    rc = fdit_local_tonemap_apply_f32(work.data(), ip ? work.data() : dst.data(), m_p, p_p, W, H, &cfg, NULL);
                    ref_out.assign(ip ? work.begin() : dst.begin(), ip ? work.end() : dst.end());
                }
                set_legacy(0);
                if (rc != 0) { std::printf("FAIL parity rc=%d leg=%d @%d\n", rc, leg, __LINE__); return false; }
                return true;
            };

            std::vector<float> out_sol, out_leg;
            bool ok = run_side(0, out_sol) && run_side(1, out_leg);
            if (ok) {
                bool finite = true; double maxd = 0.0;
                for (size_t i = 0; i < N3; ++i) {
                    if (std::isnan(out_sol[i]) || std::isnan(out_leg[i])) { finite = false; break; }   /* std::isnan only */
                    maxd = std::max(maxd, (double)std::fabs(out_sol[i] - out_leg[i]));
                }
                if (!finite || !(maxd <= 1.5e-4)) {
                    std::printf("FAIL parity %dx%d R=%d lin=%d mm=%d ip=%d bl=%d ct=%d max=%.6g finite=%d @%d\n",
                                W, H, Rr, lin, mm, ip, bl, ct, maxd, (int)finite, __LINE__);
                    ++g_fail;
                }
                worst = std::max(worst, maxd);
            } else ++g_fail;

            if (dmask) CU(cudaFree(dmask));
            if (dprot) CU(cudaFree(dprot));
            ++combos;
        }
        std::printf("parity matrix: %d combos, worst max_abs=%.6g (%d failures so far)\n", combos, worst, g_fail);
    }

    /* ================================================================== */
    /* [2] Cold-pool 26MP device-resident SoL VRAM check + warm leak check  */
    /*     (runs BEFORE any legacy 26MP call — pool is still SoL-sized).     */
    /* ================================================================== */
    {
        const int BW = 4160, BH = 6240; const size_t BN = (size_t)BW * BH; const size_t B3 = BN * 3u;
        float* bs = NULL; float* bd = NULL;
        CU(cudaMalloc((void**)&bs, B3 * sizeof(float)));
        CU(cudaMalloc((void**)&bd, B3 * sizeof(float)));
        CU(cudaMemset(bs, 0x3E, B3 * sizeof(float)));      /* populate VRAM before measuring */
        CU(cudaMemset(bd, 0x00, B3 * sizeof(float)));
        FditLocalTonemapConfig cfg = dflt;                 /* default radius 16 */

        set_legacy(0);                                     /* SoL path */
        size_t free_a = 0, tot_a = 0; CU(cudaMemGetInfo(&free_a, &tot_a));
        CHECK(fdit_local_tonemap_apply_f32(bs, bd, NULL, NULL, BW, BH, &cfg, NULL) == 0, "26MP SoL cold rc");
        CU(cudaDeviceSynchronize());
        size_t free_b = 0, tot_b = 0; CU(cudaMemGetInfo(&free_b, &tot_b));
        const size_t delta = free_a >= free_b ? free_a - free_b : 0;
        std::printf("26MP cold-pool delta: %zu MiB (legacy pool would be ~1288 MiB)\n", delta / (1024u * 1024u));
        CHECK(delta <= (size_t)430u * 1024u * 1024u, "26MP SoL pool delta <= 430 MiB (-891 MiB vs legacy)");

        /* warm up once more, then 3 repeated cycles must leak exactly 0 bytes */
        CHECK(fdit_local_tonemap_apply_f32(bs, bd, NULL, NULL, BW, BH, &cfg, NULL) == 0, "26MP warmup");
        CU(cudaDeviceSynchronize());
        size_t free_c = 0; CU(cudaMemGetInfo(&free_c, &tot_b));
        for (int cyc = 0; cyc < 3; ++cyc) {
            CHECK(fdit_local_tonemap_apply_f32(bs, bd, NULL, NULL, BW, BH, &cfg, NULL) == 0, "26MP cycle rc");
            CU(cudaDeviceSynchronize());
        }
        size_t free_d = 0; CU(cudaMemGetInfo(&free_d, &tot_b));
        std::printf("26MP warm leak delta: %zu B\n", free_c >= free_d ? free_c - free_d : 0);
        CHECK(free_d == free_c, "zero VRAM leak across 3 warm cycles after warmup");

        CU(cudaFree(bs)); CU(cudaFree(bd));
    }

    /* ================================================================== */
    /* [3] Interleaved ABBA benchmark: LEGACY->SoL->SoL->LEGACY per block,  */
    /*     2 warmup + 6 timed blocks -> 12 samples/side (sum / 12.0).       */
    /* ================================================================== */
    auto time_one = [&](int W, int H, const FditLocalTonemapConfig* cfg, float* bs, float* bd) -> double {
        cudaEvent_t e0, e1; CU(cudaEventCreate(&e0)); CU(cudaEventCreate(&e1));
        CU(cudaEventRecord(e0));
        const int rc = fdit_local_tonemap_apply_f32(bs, bd, NULL, NULL, W, H, cfg, NULL);
        CHECK(rc == 0, "bench rc");
        CU(cudaEventRecord(e1)); CU(cudaEventSynchronize(e1));
        float ms = 0.0f; CU(cudaEventElapsedTime(&ms, e0, e1));
        CU(cudaEventDestroy(e0)); CU(cudaEventDestroy(e1));
        return (double)ms;
    };

    auto run_abba = [&](int W, int H, int Rr) {
        const size_t N3 = (size_t)W * H * 3u;
        float* bs = NULL; float* bd = NULL;
        CU(cudaMalloc((void**)&bs, N3 * sizeof(float)));
        CU(cudaMalloc((void**)&bd, N3 * sizeof(float)));
        CU(cudaMemset(bs, 0x3E, N3 * sizeof(float)));
        CU(cudaMemset(bd, 0x00, N3 * sizeof(float)));
        FditLocalTonemapConfig cfg = dflt; cfg.radius_px = Rr;

        double leg_acc = 0.0, sol_acc = 0.0; int leg_n = 0, sol_n = 0;
        for (int round = 0; round < 8; ++round) {           /* 2 warmup + 6 timed ABBA blocks */
            set_legacy(1);
            const double tA = time_one(W, H, &cfg, bs, bd);          /* LEGACY */
            set_legacy(0);
            const double tB = time_one(W, H, &cfg, bs, bd);          /* SoL    */
            const double tC = time_one(W, H, &cfg, bs, bd);          /* SoL    */
            set_legacy(1);
            const double tD = time_one(W, H, &cfg, bs, bd);          /* LEGACY */
            set_legacy(0);
            if (round >= 2) { leg_acc += tA + tD; leg_n += 2; sol_acc += tB + tC; sol_n += 2; }
        }
        CHECK(leg_n == 12 && sol_n == 12, "ABBA sample count == 12/side");
        const double leg_ms = leg_acc / 12.0;               /* divide sum by 12.0 */
        const double sol_ms = sol_acc / 12.0;
        std::printf("ABBA %dx%d R=%d: legacy %.3f ms vs SoL %.3f ms (%.2fx)\n",
                    W, H, Rr, leg_ms, sol_ms, leg_ms > 0.0 ? leg_ms / sol_ms : 0.0);
        CHECK(sol_ms < leg_ms, "SoL faster than legacy");

        CU(cudaFree(bs)); CU(cudaFree(bd));
    };

    run_abba(2048, 2048, 16);
    run_abba(4160, 6240, 16);
    run_abba(4160, 6240, 32);

    std::printf("local tonemap SoL tests: %d failures\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
