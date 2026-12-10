// test_vision3_grain_sol.cpp -- Wave FD-W30r verification suite for the
// Speed-of-Light fdit_vision3_grain path. Pure host C++17: NO __global__, NO <<<>>>.
// Uses ONLY the 2 public FDIT_API exports from fdit_vision3_grain.h plus the
// FDIT_VISION3_GRAIN_LEGACY env toggle (always unset after legacy checks).
// CUDA TEST HYGIENE: device buffers only via cudaMalloc((void**)&p,...) + cudaMemcpy with
// byte counts x sizeof(T); outputs poisoned with raw 0xFF bytes before EVERY call, before
// graph capture & every replay; one warm-up before cudaMemGetInfo delta checks across 3
// repeated cycles; std::isnan (never x != NAN) + uint32_t NaN-bit comparison; never
// double-free on in-place dst == src.
#include "../include/fdit_vision3_grain.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <limits>
#include <vector>

static int g_failures = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::printf("FAIL: %s (line %d)\n", msg, __LINE__); ++g_failures; } } while (0)

static void die_on_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::printf("CUDA ERROR %s: %s\n", what, cudaGetErrorString(e)); ++g_failures; }
}

static uint32_t fbits(float x) { uint32_t b; std::memcpy(&b, &x, sizeof(b)); return b; }

static bool bitwise_eq(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) if (fbits(a[i]) != fbits(b[i])) return false;
    return true;
}

static double max_abs_err(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0;
    size_t n = a.size() < b.size() ? a.size() : b.size();
    for (size_t i = 0; i < n; ++i) { double d = std::fabs((double)a[i] - (double)b[i]); if (d > m) m = d; }
    return m;
}

static bool any_nan(const std::vector<float>& v) {
    for (size_t i = 0; i < v.size(); ++i) if (std::isnan(v[i])) return true; // std::isnan, never x != NAN
    return false;
}

// FDIT_VISION3_GRAIN_LEGACY toggle: "1" selects the legacy kernels; unset selects SoL.
static void set_legacy(bool on) {
#ifdef _WIN32
    if (on) _putenv_s("FDIT_VISION3_GRAIN_LEGACY", "1");
    else _putenv("FDIT_VISION3_GRAIN_LEGACY="); // remove -> getenv returns NULL
#else
    if (on) setenv("FDIT_VISION3_GRAIN_LEGACY", "1", 1);
    else unsetenv("FDIT_VISION3_GRAIN_LEGACY");
#endif
}

static void upload(float* dptr, const std::vector<float>& h) {
    die_on_cuda(cudaMemcpy(dptr, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice), "upload");
}

static void download_into(std::vector<float>& h, const float* dptr, size_t count) {
    h.assign(count, 0.f);
    die_on_cuda(cudaMemcpy(h.data(), dptr, count * sizeof(float), cudaMemcpyDeviceToHost), "download");
}

static void download_bytes(std::vector<unsigned char>& out, const float* dptr, size_t count_floats) {
    out.assign(count_floats * sizeof(float), 0u); // byte count already includes sizeof(float) per element
    die_on_cuda(cudaMemcpy(out.data(), dptr, out.size(), cudaMemcpyDeviceToHost), "download bytes");
}

// Poison a device float buffer with raw 0xFF bytes (NaN bit pattern) before EVERY call.
static void poison_ff(float* dptr, size_t count_floats) {
    std::vector<unsigned char> ff(count_floats * sizeof(float), 0xFFu);
    die_on_cuda(cudaMemcpy(dptr, ff.data(), ff.size(), cudaMemcpyHostToDevice), "poison 0xFF");
}

// Hostile input pattern: regular ramp + NaN / +Inf / -Inf sprinkled in.
static std::vector<float> make_hostile_src(int W, int H) {
    std::vector<float> s((size_t)W * H * 3);
    for (size_t i = 0; i < s.size(); ++i) {
        float v = (float)((i * 37u) % 251) / 250.0f;
        if (i % 97u == 0u) v = std::numeric_limits<float>::quiet_NaN();      // hostile NaN payload
        else if (i % 89u == 0u) v = std::numeric_limits<float>::infinity();   // hostile +Inf
        else if (i % 83u == 0u) v = -std::numeric_limits<float>::infinity();  // hostile -Inf
        s[i] = v;
    }
    return s;
}

static std::vector<float> make_hostile_mask(int W, int H) {
    std::vector<float> m((size_t)W * H);
    for (size_t i = 0; i < m.size(); ++i) {
        float v = (float)((i * 53u) % 101) / 100.0f;
        if (i % 61u == 0u) v = std::numeric_limits<float>::quiet_NaN(); // kernel sanitize path
        m[i] = v;
    }
    return m;
}

static float median_of(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2]; // upper median of an even-count sample set
}

// ---------------------------------------------------------------------------
int main() {
    FditVision3GrainConfig def{};
    fdit_vision3_grain_default_config(&def);

    set_legacy(false); // SoL path for all validation checks below

    // Max parity dims: 513x385. One persistent buffer set, sub-ranged per combo.
    const int MW = 513, MH = 385;
    const size_t MAX_N = (size_t)MW * MH * 3;
    float *d_src, *d_dst, *d_gray, *d_mask, *d_big;
    die_on_cuda(cudaMalloc((void**)&d_src, MAX_N * sizeof(float)), "malloc src");
    die_on_cuda(cudaMalloc((void**)&d_dst, MAX_N * sizeof(float)), "malloc dst");
    die_on_cuda(cudaMalloc((void**)&d_gray, MAX_N * sizeof(float)), "malloc gray");
    die_on_cuda(cudaMalloc((void**)&d_mask, (size_t)MW * MH * sizeof(float)), "malloc mask");
    die_on_cuda(cudaMalloc((void**)&d_big, MAX_N * sizeof(float)), "malloc big");

    // --- [0] Validation / alignment / overlap error codes on the SoL path ---
    {
        CHECK(fdit_vision3_grain_rgb_f32(nullptr, d_dst, nullptr, nullptr, 8, 8, &def, nullptr) == -1, "[0] null src");
        CHECK(fdit_vision3_grain_rgb_f32(d_src, nullptr, nullptr, nullptr, 8, 8, &def, nullptr) == -1, "[0] null dst");
        CHECK(fdit_vision3_grain_rgb_f32(d_src, d_dst, nullptr, nullptr, 8, 8, nullptr, nullptr) == -1, "[0] null cfg");

        FditVision3GrainConfig bad = def; bad.size_px = 9.0f;
        CHECK(fdit_vision3_grain_rgb_f32(d_src, d_dst, nullptr, nullptr, 8, 8, &bad, nullptr) == -2, "[0] size_px range");
        bad = def; bad.opacity = 101.0f;
        CHECK(fdit_vision3_grain_rgb_f32(d_src, d_dst, nullptr, nullptr, 8, 8, &bad, nullptr) == -2, "[0] opacity range");
        bad = def; bad.monochrome = 7;
        CHECK(fdit_vision3_grain_rgb_f32(d_src, d_dst, nullptr, nullptr, 8, 8, &bad, nullptr) == -2, "[0] monochrome enum");
        bad = def; bad.tile_y0 = -1;
        CHECK(fdit_vision3_grain_rgb_f32(d_src, d_dst, nullptr, nullptr, 8, 8, &bad, nullptr) == -2, "[0] tile_y0 neg");
        bad = def; bad.full_h = 4; // tile_y0 + height > full_h
        CHECK(fdit_vision3_grain_rgb_f32(d_src, d_dst, nullptr, nullptr, 8, 8, &bad, nullptr) == -2, "[0] full_h bound");
        bad = def; bad.amount = std::numeric_limits<float>::quiet_NaN();
        CHECK(fdit_vision3_grain_rgb_f32(d_src, d_dst, nullptr, nullptr, 8, 8, &bad, nullptr) == -2, "[0] nan cfg");
        CHECK(fdit_vision3_grain_rgb_f32(d_src, d_dst, nullptr, nullptr, 0, 8, &def, nullptr) == -2, "[0] width<=0");

        // Misalignment -> -2 (dims kept inside the persistent allocation).
        float* mis = reinterpret_cast<float*>(reinterpret_cast<char*>(d_src) + 1);
        CHECK(fdit_vision3_grain_rgb_f32(mis, d_dst, nullptr, nullptr, MW - 16, MH - 8, &def, nullptr) == -2,
              "[0] misaligned src ptr");

        // Overlap guards on one shared buffer d_big with dims W3 x H3:
        // rgb region R = W3*H3*3 floats; layout budget 3R <= MAX_N.
        const int W3 = 256, H3 = 192;
        const size_t R = (size_t)W3 * H3 * 3; // floats per RGB region
        CHECK(R * 3 <= MAX_N, "[0] overlap layout fits");
        // Partial src/dst overlap -> -2 (offsets stay inside the allocation).
        CHECK(fdit_vision3_grain_rgb_f32(d_big, d_big + 8, nullptr, nullptr, W3, H3, &def, nullptr) == -2,
              "[0] partial src/dst overlap");
        // Exact alias dst==src allowed -> 0 (SoL kernel has no __restrict__ on src/dst).
        poison_ff(d_big + R * 2, R); // poison a dst region to prove the alias call writes it
        CHECK(fdit_vision3_grain_rgb_f32(d_big, d_big, nullptr, nullptr, W3, H3, &def, nullptr) == 0,
              "[0] exact alias ok");
        die_on_cuda(cudaDeviceSynchronize(), "[0] alias sync");
        // gray50 overlapping dst -> -2 (src parked at [2R,3R) so gray-vs-dst is the trigger).
        CHECK(fdit_vision3_grain_rgb_f32(d_big + R * 2, d_big /*dst*/, d_big + R / 2 /*gray*/, nullptr,
                                         W3, H3, &def, nullptr) == -2, "[0] gray50 overlap");
        // mask overlapping src -> -2 (src [0,R), dst [R,2R), mask [R/2,...) hits both).
        CHECK(fdit_vision3_grain_rgb_f32(d_big /*src*/, d_big + R /*dst*/, nullptr, d_big + R / 2 /*mask*/,
                                         W3, H3, &def, nullptr) == -2, "[0] mask overlap");
        // gray50 vs mask overlap -> -2 (src/dst separate; mask inside the gray region tail).
        CHECK(fdit_vision3_grain_rgb_f32(d_big /*src*/, d_big + R /*dst*/, d_big + R * 2 /*gray*/,
                                         d_big + R * 2 + (size_t)W3 * H3 / 2 /*mask*/, W3, H3, &def, nullptr) == -2,
              "[0] gray50/mask overlap");
    }

    // --- [1] Exhaustive parity vs FDIT_VISION3_GRAIN_LEGACY=1 across the full grid ---
    {
        const int dims[5][2] = {{1, 1}, {17, 13}, {64, 48}, {127, 97}, {513, 385}};
        const float sizes[3] = {0.5f, 1.65f, 5.0f};
        int combo = 0;
        for (int di = 0; di < 5; ++di) {
            const int W = dims[di][0], H = dims[di][1];
            const size_t NRGB = (size_t)W * H * 3;
            std::vector<float> src = make_hostile_src(W, H);
            std::vector<float> msk = make_hostile_mask(W, H);
            for (int mono = 0; mono <= 1; ++mono)
            for (int cri = 0; cri < 2; ++cri)
            for (int lin = 0; lin <= 1; ++lin)
            for (int si = 0; si < 3; ++si)
            for (int gray_on = 0; gray_on <= 1; ++gray_on)
            for (int mask_on = 0; mask_on <= 1; ++mask_on)
            for (int inplace = 0; inplace <= 1; ++inplace) {
                ++combo;
                FditVision3GrainConfig c = def;
                c.monochrome = mono;
                c.chroma_ratio = (cri == 0) ? 0.0f : 0.35f;
                c.input_is_linear = lin;
                c.size_px = sizes[si];
                // Tile-seam coordinate invariance: nonzero tile origin + oversized reflect frame.
                c.tile_x0 = 37; c.tile_y0 = 29;
                c.full_w = W + 100; c.full_h = H + 100;

                upload(d_src, src);                       // host vector -> device via cudaMemcpy x sizeof(float)
                if (mask_on) upload(d_mask, msk);

                // LEGACY reference run.
                set_legacy(true);
                float* ldst = inplace ? d_src : d_dst;
                int32_t rc_l = fdit_vision3_grain_rgb_f32(d_src, ldst, gray_on ? d_gray : nullptr,
                                                          mask_on ? d_mask : nullptr, W, H, &c, nullptr);
                CHECK(rc_l == 0, "[1] legacy rc");
                die_on_cuda(cudaDeviceSynchronize(), "[1] legacy sync");
                std::vector<float> leg_dst, leg_gray;
                download_into(leg_dst, ldst, NRGB);
                if (gray_on) download_into(leg_gray, d_gray, NRGB);
                set_legacy(false); // always unset after legacy checks

                // SoL run (restore src first: in-place runs clobber it).
                upload(d_src, src);
                poison_ff(d_dst, NRGB); // poison outputs before EVERY call
                poison_ff(d_gray, NRGB);
                float* sdst = inplace ? d_src : d_dst;
                int32_t rc_s = fdit_vision3_grain_rgb_f32(d_src, sdst, gray_on ? d_gray : nullptr,
                                                          mask_on ? d_mask : nullptr, W, H, &c, nullptr);
                CHECK(rc_s == 0, "[1] sol rc");
                die_on_cuda(cudaDeviceSynchronize(), "[1] sol sync");
                std::vector<float> sol_dst, sol_gray;
                download_into(sol_dst, sdst, NRGB);
                if (gray_on) download_into(sol_gray, d_gray, NRGB);

                double ed = max_abs_err(sol_dst, leg_dst);
                double eg = gray_on ? max_abs_err(sol_gray, leg_gray) : 0.0;
                CHECK(ed <= 2e-5 && eg <= 2e-5, "[1] parity tolerance");
                if (!(ed <= 2e-5 && eg <= 2e-5))
                    std::printf("  [combo %d %dx%d mono=%d cr=%.2f lin=%d size=%.2f gray=%d mask=%d ip=%d] "
                                "err_dst=%.3e err_gray=%.3e\n",
                                combo, W, H, mono, c.chroma_ratio, lin, c.size_px, gray_on, mask_on, inplace, ed, eg);
                CHECK(!any_nan(sol_dst) && !any_nan(leg_dst), "[1] zero NaN escapes dst");
                if (gray_on) CHECK(!any_nan(sol_gray) && !any_nan(leg_gray), "[1] zero NaN escapes gray50");
            }
        }
        std::printf("[1] exhaustive parity: %d combos checked\n", combo);
    }

    // --- [2] Identity fast-path: exact bitwise copy (incl. NaN payloads) + exact 0.5f gray50 ---
    {
        const int W = 64, H = 48;
        const size_t NRGB = (size_t)W * H * 3;
        std::vector<float> src = make_hostile_src(W, H); // includes NaN payloads
        upload(d_src, src);

        FditVision3GrainConfig id1 = def; id1.amount = 0.0f;    // amount == 0 variant
        FditVision3GrainConfig id2 = def; id2.strength = 0.0f;  // strength == 0 variant
        for (int vi = 0; vi < 2; ++vi) {
            const FditVision3GrainConfig& id = (vi == 0) ? id1 : id2;
            // Out-of-place identity.
            poison_ff(d_dst, NRGB); poison_ff(d_gray, NRGB);
            CHECK(fdit_vision3_grain_rgb_f32(d_src, d_dst, d_gray, nullptr, W, H, &id, nullptr) == 0, "[2] identity rc");
            die_on_cuda(cudaDeviceSynchronize(), "[2] identity sync");
            std::vector<float> got_dst, got_gray;
            download_into(got_dst, d_dst, NRGB);
            download_into(got_gray, d_gray, NRGB);
            CHECK(bitwise_eq(got_dst, src), "[2] identity bitwise dst (NaN payloads preserved)");
            bool all_half = true;
            for (size_t i = 0; i < NRGB; ++i) if (fbits(got_gray[i]) != fbits(0.5f)) { all_half = false; break; }
            CHECK(all_half, "[2] identity gray50 exact 0.5f bits");
            // In-place identity: dst==src guard makes it an exact no-op (never double-free).
            poison_ff(d_gray, NRGB);
            CHECK(fdit_vision3_grain_rgb_f32(d_src, d_src, d_gray, nullptr, W, H, &id, nullptr) == 0,
                  "[2] identity in-place rc");
            die_on_cuda(cudaDeviceSynchronize(), "[2] identity inplace sync");
            std::vector<float> got_dst2, got_gray2;
            download_into(got_dst2, d_src, NRGB); // read back from the shared buffer itself
            download_into(got_gray2, d_gray, NRGB);
            CHECK(bitwise_eq(got_dst2, src), "[2] identity in-place bitwise no-op");
            bool all_half2 = true;
            for (size_t i = 0; i < NRGB; ++i) if (fbits(got_gray2[i]) != fbits(0.5f)) { all_half2 = false; break; }
            CHECK(all_half2, "[2] identity in-place gray50 exact 0.5f bits");
        }
    }

    // --- [3] CUDA Graph capture/replay bit-exactness on a non-null stream ---
    {
        const int GW = 127, GH = 97;
        const size_t GN = (size_t)GW * GH * 3;
        std::vector<float> gsrc = make_hostile_src(GW, GH);
        upload(d_src, gsrc);

        cudaStream_t gs;
        die_on_cuda(cudaStreamCreate(&gs), "[3] stream create");

        // Eager reference run on the non-null stream.
        poison_ff(d_dst, GN); poison_ff(d_gray, GN);
        CHECK(fdit_vision3_grain_rgb_f32(d_src, d_dst, d_gray, nullptr, GW, GH, &def, gs) == 0, "[3] eager rc");
        die_on_cuda(cudaStreamSynchronize(gs), "[3] eager sync");
        std::vector<unsigned char> ref_dst_b, ref_gray_b;
        download_bytes(ref_dst_b, d_dst, GN);
        download_bytes(ref_gray_b, d_gray, GN);

        // Poison before capture.
        poison_ff(d_dst, GN); poison_ff(d_gray, GN);

        cudaGraph_t graph;
        cudaGraphExec_t exec;
        die_on_cuda(cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal), "[3] begin capture");
        int32_t rc = fdit_vision3_grain_rgb_f32(d_src, d_dst, d_gray, nullptr, GW, GH, &def, gs);
        CHECK(rc == 0, "[3] capture call rc");
        die_on_cuda(cudaStreamEndCapture(gs, &graph), "[3] end capture");
        die_on_cuda(cudaGraphInstantiate(&exec, graph, 0ULL), "[3] instantiate");

        // Two replays, poisoned before EVERY replay; memcmp == 0 vs eager.
        for (int rep = 0; rep < 2; ++rep) {
            poison_ff(d_dst, GN); poison_ff(d_gray, GN);
            die_on_cuda(cudaGraphLaunch(exec, gs), "[3] graph launch");
            die_on_cuda(cudaStreamSynchronize(gs), "[3] graph sync");
            std::vector<unsigned char> got_dst_b, got_gray_b;
            download_bytes(got_dst_b, d_dst, GN);
            download_bytes(got_gray_b, d_gray, GN);
            CHECK(got_dst_b == ref_dst_b, "[3] graph replay dst memcmp bit-exact");
            CHECK(got_gray_b == ref_gray_b, "[3] graph replay gray50 memcmp bit-exact");
        }

        die_on_cuda(cudaGraphExecDestroy(exec), "[3] exec destroy");
        die_on_cuda(cudaGraphDestroy(graph), "[3] graph destroy");
        die_on_cuda(cudaStreamDestroy(gs), "[3] stream destroy");
    }

    // --- [4] Warm 3-cycle VRAM leak check @ 26MP + [5] interleaved ABBA benchmark ---
    {
        const int BW = 6240, BH = 4160; // 26 MP
        const size_t BIG_N = (size_t)BW * BH * 3;
        const size_t BIG_M = (size_t)BW * BH;
        float *d_bsrc, *d_bdst, *d_bgray, *d_bmask;
        die_on_cuda(cudaMalloc((void**)&d_bsrc, BIG_N * sizeof(float)), "malloc bsrc");
        die_on_cuda(cudaMalloc((void**)&d_bdst, BIG_N * sizeof(float)), "malloc bdst");
        die_on_cuda(cudaMalloc((void**)&d_bgray, BIG_N * sizeof(float)), "malloc bgray");
        die_on_cuda(cudaMalloc((void**)&d_bmask, BIG_M * sizeof(float)), "malloc bmask");

        std::vector<float> bsrc(BIG_N);
        for (size_t i = 0; i < BIG_N; ++i) bsrc[i] = (float)((i * 13u) % 251) / 250.0f;
        upload(d_bsrc, bsrc);
        std::vector<float> bmask(BIG_M);
        for (size_t i = 0; i < BIG_M; ++i) bmask[i] = (float)((i * 29u) % 101) / 100.0f;
        upload(d_bmask, bmask);

        // Warm up ONCE before any cudaMemGetInfo delta assertion.
        CHECK(fdit_vision3_grain_rgb_f32(d_bsrc, d_bdst, nullptr, nullptr, BW, BH, &def, nullptr) == 0,
              "[4] 26MP warmup rc");
        die_on_cuda(cudaDeviceSynchronize(), "[4] 26MP warmup sync");

        size_t free_a = 0, total_a = 0;
        die_on_cuda(cudaMemGetInfo(&free_a, &total_a), "[4] memgetinfo a");
        for (int cycle = 0; cycle < 3; ++cycle) {
            CHECK(fdit_vision3_grain_rgb_f32(d_bsrc, d_bdst, nullptr, nullptr, BW, BH, &def, nullptr) == 0,
                  "[4] 26MP cycle rc");
            die_on_cuda(cudaDeviceSynchronize(), "[4] 26MP cycle sync");
        }
        size_t free_b = 0, total_b = 0;
        die_on_cuda(cudaMemGetInfo(&free_b, &total_b), "[4] memgetinfo b");
        long long delta = (long long)free_b - (long long)free_a;
        CHECK(delta == 0, "[4] zero VRAM leak across 3 cycles");
        if (delta != 0) std::printf("  [vram] delta=%lld bytes\n", delta);

        // --- [5] Interleaved ABBA benchmark: LEGACY -> SoL -> SoL -> LEGACY per rep ---
        struct BenchCfg { const char* name; FditVision3GrainConfig cfg; bool inplace; bool gray; bool mask; };
        std::vector<BenchCfg> bcfgs;
        {
            BenchCfg b{"default color (size=1.65 chroma=0.35) 26MP", def, false, false, false};
            bcfgs.push_back(b);
            b = BenchCfg{"monochrome (size=1.65) 26MP", def, false, false, false};
            b.cfg.monochrome = 1; bcfgs.push_back(b);
            b = BenchCfg{"zero-chroma color (chroma_ratio=0.0) 26MP", def, false, false, false};
            b.cfg.chroma_ratio = 0.0f; bcfgs.push_back(b);
            b = BenchCfg{"heavy large grain (size=4.5, max r2~20) in-place + gray50 + mask 26MP", def, true, true, true};
            b.cfg.size_px = 4.5f; bcfgs.push_back(b);
        }

        auto run_once = [&](const BenchCfg& bc) -> int32_t {
            return fdit_vision3_grain_rgb_f32(d_bsrc, bc.inplace ? d_bsrc : d_bdst,
                                              bc.gray ? d_bgray : nullptr, bc.mask ? d_bmask : nullptr,
                                              BW, BH, &bc.cfg, nullptr);
        };
        auto timed_side = [&](const BenchCfg& bc, bool legacy) -> float {
            if (bc.inplace) upload(d_bsrc, bsrc); // restore input OUTSIDE the timed window
            set_legacy(legacy);
            cudaEvent_t t0, t1;
            die_on_cuda(cudaEventCreate(&t0), "[5] event0");
            die_on_cuda(cudaEventCreate(&t1), "[5] event1");
            die_on_cuda(cudaEventRecord(t0), "[5] record t0");
            int32_t rc = run_once(bc);
            CHECK(rc == 0, "[5] bench rc");
            die_on_cuda(cudaEventRecord(t1), "[5] record t1");
            die_on_cuda(cudaEventSynchronize(t1), "[5] event sync");
            float ms = 0.f;
            die_on_cuda(cudaEventElapsedTime(&ms, t0, t1), "[5] elapsed time");
            die_on_cuda(cudaEventDestroy(t0), "[5] destroy t0");
            die_on_cuda(cudaEventDestroy(t1), "[5] destroy t1");
            set_legacy(false); // always unset after legacy checks
            return ms;
        };

        std::printf("[5] ABBA 26MP benchmark (median of 10 samples/side per config)\n");
        for (size_t bi = 0; bi < bcfgs.size(); ++bi) {
            const BenchCfg& bc = bcfgs[bi];
            // 2 warmup ABBA cycles (untimed).
            for (int w = 0; w < 2; ++w) {
                set_legacy(true); CHECK(run_once(bc) == 0, "[5] warmup L rc"); set_legacy(false);
                CHECK(run_once(bc) == 0, "[5] warmup S rc");
                CHECK(run_once(bc) == 0, "[5] warmup S rc");
                set_legacy(true); CHECK(run_once(bc) == 0, "[5] warmup L rc"); set_legacy(false);
                if (bc.inplace) upload(d_bsrc, bsrc);
            }
            // 5 timed ABBA reps -> 10 samples per side.
            std::vector<float> leg_s, sol_s;
            for (int r = 0; r < 5; ++r) {
                leg_s.push_back(timed_side(bc, true));
                sol_s.push_back(timed_side(bc, false));
                sol_s.push_back(timed_side(bc, false));
                leg_s.push_back(timed_side(bc, true));
            }
            const float leg_med = median_of(leg_s);
            const float sol_med = median_of(sol_s);
            const double speedup = (double)leg_med / (double)sol_med;
            std::printf("  %-62s legacy %8.2f ms | SoL %8.2f ms | speedup %.2fx\n", bc.name, leg_med, sol_med, speedup);
            CHECK(sol_med < leg_med, "[5] SoL beats legacy");
        }

        die_on_cuda(cudaFree(d_bsrc), "free bsrc");
        die_on_cuda(cudaFree(d_bdst), "free bdst");
        die_on_cuda(cudaFree(d_bgray), "free bgray");
        die_on_cuda(cudaFree(d_bmask), "free bmask");
    }

    // Free everything exactly once (in-place runs never own a separate dst buffer).
    die_on_cuda(cudaFree(d_src), "free src");
    die_on_cuda(cudaFree(d_dst), "free dst");
    die_on_cuda(cudaFree(d_gray), "free gray");
    die_on_cuda(cudaFree(d_mask), "free mask");
    die_on_cuda(cudaFree(d_big), "free big");

    if (g_failures == 0) std::printf("test_vision3_grain_sol: ALL PASS\n");
    else std::printf("test_vision3_grain_sol: %d FAILURES\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}
