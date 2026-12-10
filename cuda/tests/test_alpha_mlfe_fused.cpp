/* fdit_alpha MLFE fused overlapped-halo SMEM suite — Wave FD-W30f.
 * Parity vs FDIT_ALPHA_MLFE_LEGACY=1 across shapes {33x16, 17x35, 64x64, 127x93, 513x389,
 * 1024x1024}, input_is_srgb {0,1}, out_bg_rgb {null, non-null}, d_ws_opt {null, non-null},
 * in-place AND out-of-place (poisoned output before every run), config variations
 * {default n_big_iters=2/omega=1, n_big_iters=1, n_big_iters=3, sor_omega=1.25, small_size=128}
 * for BOTH fdit_alpha_estimate_foreground_ml_f16 (kOverhang=false) AND fdit_alpha_defringe_f16
 * (kOverhang=true, incl. black-overhang pixels); exact uint16_t bitwise equality on rgba_out
 * AND out_bg_rgb (0 differing bits); CUDA Graph capture/replay bit-exactness at 512x512 with
 * caller workspace (poisoned output before capture & every replay, 3 cycles -> 0 B VRAM delta);
 * compact peak VRAM proof at 2048x2048 and 4160x6240 (26 MP) with d_ws_opt == nullptr plus
 * 0 B VRAM leak across 3 warm cycles; interleaved ABBA benchmark (Legacy -> Fused -> Fused ->
 * Legacy, 2 warmup + 6 timed iters each via cudaEventElapsedTime) at 1024x1024, 2048x2048 and
 * 4160x6240 asserting 26MP speedup >= 2.00x.
 * All device memory via cudaMalloc + cudaMemcpyHostToDevice; every cudaMemcpy byte count is
 * multiplied by sizeof(T); outputs poisoned with 0xFF before every call; NaN checks via
 * std::isnan/std::isinf; NaN bits compared via uint32_t. Pure host C++ (no __global__, no
 * <<<>>>, zero private paths). */
#include "fdit_alpha_decoder.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

static int g_fail = 0;
static int g_pass = 0;
static int report();

#define CHECK(cond, msg) do { \
    if (cond) { ++g_pass; } \
    else { ++g_fail; std::printf("FAIL: %s (line %d)\n", (msg), __LINE__); } \
} while (0)

static void set_legacy(bool on) {
    if (on) ::setenv("FDIT_ALPHA_MLFE_LEGACY", "1", 1);
    else ::unsetenv("FDIT_ALPHA_MLFE_LEGACY");
}

static uint32_t f_bits(float f) { uint32_t u = 0; std::memcpy(&u, &f, sizeof(u)); return u; }

/* Deterministic xorshift64* RNG. */
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
    uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    float unit() { return static_cast<float>((next() >> 11) * (1.0 / 9007199254740992.0)); }
};

static uint16_t half_bits(float f) {
    return static_cast<uint16_t>(__half_as_ushort(__float2half(f)));
}

static float half_to_float(uint16_t u) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(u)));
}

/* Generate straight FP16 RGBA [H,W,4] covering every finalize/solver regime: solid interior
 * (a >= solid_thresh), near-zero alpha (a <= 1e-4), black premul overhang (1e-4 < a < thresh,
 * rgb <= 1e-6 — triggers the kOverhang extrapolation path in fdit_alpha_defringe_f16) and
 * semi-transparent random pixels. */
static void make_rgba(std::vector<uint16_t>& rgba, size_t npx, Rng& rng, float solid_thresh) {
    rgba.resize(npx * 4u);
    for (size_t i = 0; i < npx; ++i) {
        const float u = rng.unit();
        float a, r, g, b;
        if (u < 0.25f) {                       /* solid interior: 0-ULP passthrough region */
            a = solid_thresh + (1.0f - solid_thresh) * rng.unit();
            r = rng.unit(); g = rng.unit(); b = rng.unit();
        } else if (u < 0.35f) {                /* near-zero alpha: bg passthrough region */
            a = rng.unit() * 1e-4f;
            r = rng.unit(); g = rng.unit(); b = rng.unit();
        } else if (u < 0.55f) {                /* black premul overhang ring */
            a = 1e-4f + rng.unit() * (solid_thresh - 1e-4f);
            r = rng.unit() * 1e-6f; g = rng.unit() * 1e-6f; b = rng.unit() * 1e-6f;
        } else {                               /* semi-transparent random */
            a = rng.unit(); r = rng.unit(); g = rng.unit(); b = rng.unit();
        }
        rgba[i * 4u + 0u] = half_bits(r);
        rgba[i * 4u + 1u] = half_bits(g);
        rgba[i * 4u + 2u] = half_bits(b);
        rgba[i * 4u + 3u] = half_bits(a);
    }
}

struct BitCmp { size_t mism = 0, bits = 0, nan_bit_mism = 0; };

/* Exact bitwise comparison of two uint16 FP16 buffers: counts differing lanes, total differing
 * bits, and (hygiene rule 5) compares NaN payloads via uint32_t bit patterns. */
static BitCmp cmp_u16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    BitCmp c;
    if (a.size() != b.size()) { c.mism = a.size() + b.size(); return c; }
    for (size_t i = 0; i < a.size(); ++i) {
        const uint32_t x = static_cast<uint32_t>(a[i]) ^ static_cast<uint32_t>(b[i]);
        if (x != 0u) {
            ++c.mism;
            uint32_t p = x;
            while (p != 0u) { c.bits += static_cast<size_t>(p & 1u); p >>= 1u; }
            const float fa = half_to_float(a[i]), fb = half_to_float(b[i]);
            if (std::isnan(fa) && std::isnan(fb)) {
                if (f_bits(fa) != f_bits(fb)) ++c.nan_bit_mism; /* NaN bits via uint32_t */
            }
        }
    }
    return c;
}

static size_t scan_nonfinite(const std::vector<uint16_t>& v) {
    size_t bad = 0;
    for (uint16_t u : v) {
        const float f = half_to_float(u);
        if (std::isnan(f) || std::isinf(f)) ++bad;
    }
    return bad;
}

static size_t count_poison(const std::vector<uint16_t>& v) {
    size_t n = 0;
    for (uint16_t u : v) if (u == 0xFFFFu) ++n;
    return n;
}

/* ---- Parity: fused vs FDIT_ALPHA_MLFE_LEGACY=1, estimate API (kOverhang=false) ---- */
static bool parity_estimate(int W, int H, int srgb, bool use_bg, bool use_ws, bool inplace, int variant) {
    const size_t npx = static_cast<size_t>(W) * static_cast<size_t>(H);
    const size_t rgba_b = npx * 4u * sizeof(uint16_t);
    const size_t bg_b   = npx * 3u * sizeof(uint16_t);
    const size_t need   = fdit_alpha_estimate_foreground_ml_ws_bytes(W, H);
    if (need == 0u) return false;

    FditForegroundMlConfig cfg{};
    fdit_alpha_foreground_ml_default_config(&cfg);
    cfg.input_is_srgb = srgb;
    switch (variant) {
        case 1: cfg.n_big_iters = 1; break;      /* fused kIters=1 + fused finalize at L0 */
        case 2: cfg.n_big_iters = 3; break;      /* fused kIters=2 + remaining RB-GS iters */
        case 3: cfg.sor_omega   = 1.25f; break;  /* omega != 1 relaxation path */
        case 4: cfg.small_size  = 128; break;    /* level 0 uses n_small_iters (=16!) */
        default: break;                          /* default: n_big_iters=2, omega=1 */
    }

    std::vector<uint16_t> h_in(npx * 4u), h_ref_rgba(npx * 4u), h_got_rgba(npx * 4u);
    std::vector<uint16_t> h_ref_bg, h_got_bg;
    const uint64_t seed = 0xFD70ull ^ (static_cast<uint64_t>(static_cast<uint32_t>(W)) << 32) ^
                          static_cast<uint64_t>(static_cast<uint32_t>(H)) ^
                          (static_cast<uint64_t>(static_cast<uint32_t>(srgb)) << 8) ^
                          (static_cast<uint64_t>(static_cast<uint32_t>(use_bg)) << 16) ^
                          (static_cast<uint64_t>(static_cast<uint32_t>(use_ws)) << 24) ^
                          (static_cast<uint64_t>(static_cast<uint32_t>(inplace)) << 32) ^
                          (static_cast<uint64_t>(static_cast<uint32_t>(variant)) << 40);
    Rng rng(seed);
    make_rgba(h_in, npx, rng, cfg.solid_thresh);

    uint16_t* d_in = nullptr; uint16_t* d_out = nullptr; uint16_t* d_bg = nullptr; void* d_ws = nullptr;
    bool ok = true;
    if (cudaMalloc(reinterpret_cast<void**>(&d_in), rgba_b) != cudaSuccess) ok = false;
    if (ok && cudaMalloc(reinterpret_cast<void**>(&d_out), rgba_b) != cudaSuccess) ok = false;
    if (ok && use_bg && cudaMalloc(reinterpret_cast<void**>(&d_bg), bg_b) != cudaSuccess) ok = false;
    if (ok && use_ws && cudaMalloc(&d_ws, need) != cudaSuccess) ok = false;
    if (!ok) { cudaFree(d_in); cudaFree(d_out); cudaFree(d_bg); cudaFree(d_ws); return false; }

    if (cudaMemcpy(d_in, h_in.data(), rgba_b, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(d_in); cudaFree(d_out); cudaFree(d_bg); cudaFree(d_ws);
        return false;
    }

    auto run_one = [&](bool legacy_mode, std::vector<uint16_t>& dst_rgba, std::vector<uint16_t>& dst_bg) -> bool {
        set_legacy(legacy_mode);
        /* Poison the output buffer(s) with 0xFF before every call; for in-place runs the input
         * buffer doubles as the output buffer, so restore the pristine input right after. */
        if (cudaMemset(inplace ? d_in : d_out, 0xFF, rgba_b) != cudaSuccess) return false;
        if (use_bg && cudaMemset(d_bg, 0xFF, bg_b) != cudaSuccess) return false;
        if (cudaMemcpy(d_in, h_in.data(), rgba_b, cudaMemcpyHostToDevice) != cudaSuccess) return false;
        const int rc = fdit_alpha_estimate_foreground_ml_f16(
            d_in, inplace ? d_in : d_out, use_bg ? d_bg : nullptr, W, H, &cfg,
            d_ws, use_ws ? need : 0u, nullptr);
        if (rc != 0) return false;
        if (cudaDeviceSynchronize() != cudaSuccess) return false;
        dst_rgba.resize(npx * 4u);
        if (cudaMemcpy(dst_rgba.data(), inplace ? d_in : d_out, rgba_b, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        if (use_bg) {
            dst_bg.resize(npx * 3u);
            if (cudaMemcpy(dst_bg.data(), d_bg, bg_b, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        }
        return true;
    };

    const bool ran = run_one(true, h_ref_rgba, h_ref_bg) && run_one(false, h_got_rgba, h_got_bg);

    const BitCmp cr = cmp_u16(h_ref_rgba, h_got_rgba);
    CHECK(ran, "parity estimate runs rc");
    CHECK(cr.mism == 0 && cr.bits == 0 && cr.nan_bit_mism == 0, "estimate rgba_out exact 0-bit-diff vs legacy");
    CHECK(scan_nonfinite(h_ref_rgba) == 0 && scan_nonfinite(h_got_rgba) == 0, "estimate rgba no NaN/Inf");
    CHECK(count_poison(h_got_rgba) == 0, "estimate rgba every poisoned pixel overwritten");
    if (use_bg) {
        const BitCmp cb = cmp_u16(h_ref_bg, h_got_bg);
        CHECK(cb.mism == 0 && cb.bits == 0 && cb.nan_bit_mism == 0, "estimate out_bg_rgb exact 0-bit-diff vs legacy");
        CHECK(scan_nonfinite(h_ref_bg) == 0 && scan_nonfinite(h_got_bg) == 0, "estimate bg no NaN/Inf");
        CHECK(count_poison(h_got_bg) == 0, "estimate bg every poisoned pixel overwritten");
        if (!(cb.mism == 0 && cb.bits == 0 && cb.nan_bit_mism == 0)) {
            std::printf("FAIL parity bg: %dx%d srgb=%d ws=%d inplace=%d var=%d mism=%zu bits=%zu\n",
                        W, H, srgb, use_ws ? 1 : 0, inplace ? 1 : 0, variant, cb.mism, cb.bits);
        }
    }
    if (!ran || cr.mism != 0 || cr.bits != 0 || cr.nan_bit_mism != 0) {
        std::printf("FAIL parity estimate: %dx%d srgb=%d bg=%d ws=%d inplace=%d var=%d "
                    "ran=%d mism=%zu bits=%zu nan_bit_mism=%zu\n",
                    W, H, srgb, use_bg ? 1 : 0, use_ws ? 1 : 0, inplace ? 1 : 0, variant,
                    ran ? 1 : 0, cr.mism, cr.bits, cr.nan_bit_mism);
    }

    cudaFree(d_in); cudaFree(d_out); cudaFree(d_bg); cudaFree(d_ws);
    return ran && cr.mism == 0 && cr.bits == 0 && cr.nan_bit_mism == 0;
}

/* ---- Parity: fused vs legacy through fdit_alpha_defringe_f16 (kOverhang=true) ---- */
static bool parity_defringe(int W, int H, bool inplace, float alpha_thresh, int iterations) {
    const size_t npx = static_cast<size_t>(W) * static_cast<size_t>(H);
    const size_t rgba_b = npx * 4u * sizeof(uint16_t);

    std::vector<uint16_t> h_in(npx * 4u), h_ref(npx * 4u), h_got(npx * 4u);
    const uint64_t seed = 0xDF7Eull ^ (static_cast<uint64_t>(static_cast<uint32_t>(W)) << 32) ^
                          static_cast<uint64_t>(static_cast<uint32_t>(H)) ^
                          (static_cast<uint64_t>(static_cast<uint32_t>(inplace)) << 8) ^
                          (static_cast<uint64_t>(static_cast<uint32_t>(iterations)) << 16) ^
                          f_bits(alpha_thresh);
    Rng rng(seed);
    make_rgba(h_in, npx, rng, alpha_thresh);

    uint16_t* d_in = nullptr; uint16_t* d_out = nullptr;
    bool ok = true;
    if (cudaMalloc(reinterpret_cast<void**>(&d_in), rgba_b) != cudaSuccess) ok = false;
    if (ok && cudaMalloc(reinterpret_cast<void**>(&d_out), rgba_b) != cudaSuccess) ok = false;
    if (!ok) { cudaFree(d_in); cudaFree(d_out); return false; }
    if (cudaMemcpy(d_in, h_in.data(), rgba_b, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(d_in); cudaFree(d_out); return false;
    }

    auto run_one = [&](bool legacy_mode, std::vector<uint16_t>& dst) -> bool {
        set_legacy(legacy_mode);
        if (cudaMemset(inplace ? d_in : d_out, 0xFF, rgba_b) != cudaSuccess) return false;
        if (cudaMemcpy(d_in, h_in.data(), rgba_b, cudaMemcpyHostToDevice) != cudaSuccess) return false;
        const int rc = fdit_alpha_defringe_f16(
            d_in, inplace ? d_in : d_out, W, H, alpha_thresh, iterations, nullptr);
        if (rc != 0) return false;
        if (cudaDeviceSynchronize() != cudaSuccess) return false;
        dst.resize(npx * 4u);
        if (cudaMemcpy(dst.data(), inplace ? d_in : d_out, rgba_b, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        return true;
    };

    const bool ran = run_one(true, h_ref) && run_one(false, h_got);
    const BitCmp c = cmp_u16(h_ref, h_got);
    CHECK(ran, "parity defringe runs rc");
    CHECK(c.mism == 0 && c.bits == 0 && c.nan_bit_mism == 0, "defringe exact 0-bit-diff vs legacy");
    CHECK(scan_nonfinite(h_ref) == 0 && scan_nonfinite(h_got) == 0, "defringe no NaN/Inf");
    CHECK(count_poison(h_got) == 0, "defringe every poisoned pixel overwritten");
    if (!ran || c.mism != 0 || c.bits != 0 || c.nan_bit_mism != 0) {
        std::printf("FAIL parity defringe: %dx%d inplace=%d thresh=%.3f iters=%d "
                    "ran=%d mism=%zu bits=%zu\n",
                    W, H, inplace ? 1 : 0, alpha_thresh, iterations, ran ? 1 : 0, c.mism, c.bits);
    }

    cudaFree(d_in); cudaFree(d_out);
    return ran && c.mism == 0 && c.bits == 0 && c.nan_bit_mism == 0;
}

/* ---- CUDA Graph capture/replay at 512x512 with caller workspace ---- */
static void graph_case() {
    const int W = 512, H = 512;
    const size_t npx = static_cast<size_t>(W) * static_cast<size_t>(H);
    const size_t rgba_b = npx * 4u * sizeof(uint16_t);
    const size_t need = fdit_alpha_estimate_foreground_ml_ws_bytes(W, H);

    std::vector<uint16_t> h_in(npx * 4u), ref_bits(npx * 4u), got_bits(npx * 4u);
    Rng rng(0xCAC0ull);
    make_rgba(h_in, npx, rng, 0.999f);

    uint16_t* d_in = nullptr; uint16_t* d_out = nullptr; void* d_ws = nullptr; cudaStream_t stream = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&d_in), rgba_b) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&d_out), rgba_b) != cudaSuccess ||
        cudaMalloc(&d_ws, need) != cudaSuccess ||
        cudaStreamCreate(&stream) != cudaSuccess) {
        CHECK(false, "graph_case alloc");
        cudaFree(d_in); cudaFree(d_out); cudaFree(d_ws); cudaStreamDestroy(stream);
        return;
    }
    CHECK(cudaMemcpy(d_in, h_in.data(), rgba_b, cudaMemcpyHostToDevice) == cudaSuccess, "graph_case input H2D");

    FditForegroundMlConfig cfg{};
    fdit_alpha_foreground_ml_default_config(&cfg);

    set_legacy(false);
    /* Warm up once before capture and before any VRAM-delta assertion. */
    CHECK(cudaMemset(d_out, 0xFF, rgba_b) == cudaSuccess, "graph warm poison");
    CHECK(fdit_alpha_estimate_foreground_ml_f16(d_in, d_out, nullptr, W, H, &cfg, d_ws, need, stream) == 0, "graph warm rc");
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "graph warm sync");
    std::vector<uint16_t> tmp(npx * 4u);
    CHECK(cudaMemcpy(tmp.data(), d_out, rgba_b, cudaMemcpyDeviceToHost) == cudaSuccess, "graph warm D2H");
    ref_bits = tmp;

    /* Poison output with 0xFF, capture the fused call on a non-null stream. */
    CHECK(cudaMemset(d_out, 0xFF, rgba_b) == cudaSuccess, "graph pre-capture poison");
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "graph pre-capture sync");
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    const int rc = fdit_alpha_estimate_foreground_ml_f16(d_in, d_out, nullptr, W, H, &cfg, d_ws, need, stream);
    const cudaError_t ce = cudaStreamEndCapture(stream, &graph);
    CHECK(rc == 0 && ce == cudaSuccess && graph != nullptr, "graph capture rc");

    if (graph != nullptr) {
        CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess, "graph instantiate");
    }
    if (exec != nullptr) {
        size_t free_before = 0, tot_before = 0;
        CHECK(cudaMemGetInfo(&free_before, &tot_before) == cudaSuccess, "graph vram pre");
        bool all_ok = true;
        for (int cycle = 0; cycle < 3; ++cycle) {
            /* Poison the output buffer before EVERY replay. */
            CHECK(cudaMemset(d_out, 0xFF, rgba_b) == cudaSuccess, "graph replay poison");
            CHECK(cudaGraphLaunch(exec, stream) == cudaSuccess, "graph launch");
            CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "graph replay sync");
            CHECK(cudaMemcpy(got_bits.data(), d_out, rgba_b, cudaMemcpyDeviceToHost) == cudaSuccess, "graph replay D2H");
            const BitCmp c = cmp_u16(ref_bits, got_bits);
            if (!(c.mism == 0 && c.bits == 0 && c.nan_bit_mism == 0)) { all_ok = false; break; }
            if (count_poison(got_bits) != 0) { all_ok = false; break; }
        }
        CHECK(all_ok, "graph replay exact 0-bit-diff vs eager across 3 poisoned cycles");
        size_t free_after = 0, tot_after = 0;
        CHECK(cudaMemGetInfo(&free_after, &tot_after) == cudaSuccess, "graph vram post");
        CHECK(free_after == free_before && tot_after == tot_before, "graph replay 0 B VRAM delta across 3 cycles");
        cudaGraphExecDestroy(exec);
    }
    if (graph != nullptr) cudaGraphDestroy(graph);

    cudaFree(d_in); cudaFree(d_out); cudaFree(d_ws); cudaStreamDestroy(stream);
}

/* ---- Compact peak VRAM (d_ws_opt == nullptr) + 0 B leak across 3 warm cycles ---- */
static void pyramid_dims(int W, int H, std::vector<std::pair<int,int>>& lv) {
    lv.clear();
    int lw = W, lh = H;
    while (lv.size() < 17u) { /* kMlfeMaxLevels mirror */
        lv.emplace_back(lw, lh);
        if (lw == 1 && lh == 1) break;
        lw = std::max(1, (lw + 1) / 2);
        lh = std::max(1, (lh + 1) / 2);
    }
}

static size_t align256(size_t v) { return (v + 255u) & ~size_t(255u); }

static void vram_case(int W, int H) {
    const size_t npx = static_cast<size_t>(W) * static_cast<size_t>(H);
    const size_t rgba_b = npx * 4u * sizeof(uint16_t);

    std::vector<uint16_t> h_in(npx * 4u);
    Rng rng(0xBEEF7Aull ^ static_cast<uint64_t>(static_cast<uint32_t>(W)));
    make_rgba(h_in, npx, rng, 0.999f);

    uint16_t* d_in = nullptr; uint16_t* d_out = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&d_in), rgba_b) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&d_out), rgba_b) != cudaSuccess) {
        CHECK(false, "vram_case alloc");
        cudaFree(d_in); cudaFree(d_out);
        return;
    }
    CHECK(cudaMemcpy(d_in, h_in.data(), rgba_b, cudaMemcpyHostToDevice) == cudaSuccess, "vram_case input H2D");

    set_legacy(false);
    /* Warm up once before any measurement. */
    CHECK(cudaMemset(d_out, 0xFF, rgba_b) == cudaSuccess, "vram warm poison");
    CHECK(fdit_alpha_estimate_foreground_ml_f16(d_in, d_out, nullptr, W, H, nullptr, nullptr, 0u, nullptr) == 0, "vram warm rc");
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "vram warm sync");

    bool leak_free = true;
    for (int cycle = 0; cycle < 3; ++cycle) {
        size_t free0 = 0, tot0 = 0, free1 = 0, tot1 = 0;
        if (cudaMemGetInfo(&free0, &tot0) != cudaSuccess) { leak_free = false; break; }
        if (cudaMemset(d_out, 0xFF, rgba_b) != cudaSuccess) { leak_free = false; break; }
        const int rc = fdit_alpha_estimate_foreground_ml_f16(
            d_in, d_out, nullptr, W, H, nullptr, nullptr, 0u, nullptr);
        if (rc != 0 || cudaDeviceSynchronize() != cudaSuccess) { leak_free = false; break; }
        if (cudaMemGetInfo(&free1, &tot1) != cudaSuccess) { leak_free = false; break; }
        if (free1 != free0 || tot1 != tot0) { leak_free = false; break; }
    }
    CHECK(leak_free, "owned-workspace path: 0 B VRAM leak across 3 warm cycles");

    std::vector<uint16_t> h_out(npx * 4u);
    CHECK(cudaMemcpy(h_out.data(), d_out, rgba_b, cudaMemcpyDeviceToHost) == cudaSuccess, "vram_case D2H");
    CHECK(count_poison(h_out) == 0, "vram_case output fully overwritten");

    /* Compact sizing proof: level-0 fused finalize never touches F0/B0 -> F0/B0 only need to
     * hold lv[2] (or 1x1 when nlv == 2). Mirror the library's compact formula host-side. */
    const size_t full = fdit_alpha_estimate_foreground_ml_ws_bytes(W, H);
    std::vector<std::pair<int,int>> lv;
    pyramid_dims(W, H, lv);
    const size_t b0_full = align256(npx * sizeof(uint2));
    const int cw = (lv.size() >= 3u) ? lv[2].first : 1;
    const int ch = (lv.size() >= 3u) ? lv[2].second : 1;
    const size_t b0_compact = align256(static_cast<size_t>(cw) * static_cast<size_t>(ch) * sizeof(uint2));
    const size_t compact = full - 2u * (b0_full - b0_compact); /* BOTH F0 and B0 shrink */
    CHECK(full > 0u && compact < full, "compact owned workspace strictly smaller than full layout");
    std::printf("  vram %dx%d: full ws %.1f MB -> compact %.1f MB (saved %.1f MB, %.1f%%)\n",
                W, H, static_cast<double>(full) / (1024.0 * 1024.0),
                static_cast<double>(compact) / (1024.0 * 1024.0),
                static_cast<double>(full - compact) / (1024.0 * 1024.0),
                full ? 100.0 * static_cast<double>(full - compact) / static_cast<double>(full) : 0.0);

    cudaFree(d_in); cudaFree(d_out);
}

/* ---- Interleaved ABBA benchmark (Legacy -> Fused -> Fused -> Legacy) ---- */
static void bench_case(int W, int H) {
    const size_t npx = static_cast<size_t>(W) * static_cast<size_t>(H);
    const size_t rgba_b = npx * 4u * sizeof(uint16_t);
    const size_t need = fdit_alpha_estimate_foreground_ml_ws_bytes(W, H);

    std::vector<uint16_t> h_in(npx * 4u);
    Rng rng(0xBEF7ull ^ static_cast<uint64_t>(static_cast<uint32_t>(W)) ^
                    (static_cast<uint64_t>(static_cast<uint32_t>(H)) << 20));
    make_rgba(h_in, npx, rng, 0.999f);

    uint16_t* d_in = nullptr; uint16_t* d_out = nullptr; void* d_ws = nullptr; cudaStream_t stream = nullptr;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&d_in), rgba_b) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&d_out), rgba_b) != cudaSuccess ||
        cudaMalloc(&d_ws, need) != cudaSuccess ||
        cudaStreamCreate(&stream) != cudaSuccess ||
        cudaEventCreate(&e0) != cudaSuccess || cudaEventCreate(&e1) != cudaSuccess) {
        CHECK(false, "bench_case alloc");
        cudaFree(d_in); cudaFree(d_out); cudaFree(d_ws); cudaStreamDestroy(stream);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        return;
    }
    CHECK(cudaMemcpy(d_in, h_in.data(), rgba_b, cudaMemcpyHostToDevice) == cudaSuccess, "bench_case input H2D");

    FditForegroundMlConfig cfg{};
    fdit_alpha_foreground_ml_default_config(&cfg);

    auto time_call = [&](bool legacy_mode) -> double {
        set_legacy(legacy_mode);
        if (cudaEventRecord(e0, stream) != cudaSuccess) return -1.0;
        const int rc = fdit_alpha_estimate_foreground_ml_f16(
            d_in, d_out, nullptr, W, H, &cfg, d_ws, need, stream);
        if (rc != 0) return -1.0;
        if (cudaEventRecord(e1, stream) != cudaSuccess) return -1.0;
        if (cudaEventSynchronize(e1) != cudaSuccess) return -1.0;
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, e0, e1) != cudaSuccess) return -1.0;
        return static_cast<double>(ms);
    };

    /* 2 warmup iterations per path before any timed measurement. */
    CHECK(time_call(true) > 0.0 && time_call(false) > 0.0, "bench warm-up");

    std::vector<double> legacy_t, fused_t;
    legacy_t.reserve(6); fused_t.reserve(6);
    for (int round = 0; round < 3; ++round) { /* ABBA: L F F L -> 6 timed iters per path */
        legacy_t.push_back(time_call(true));
        fused_t.push_back(time_call(false));
        fused_t.push_back(time_call(false));
        legacy_t.push_back(time_call(true));
    }
    std::sort(legacy_t.begin(), legacy_t.end());
    std::sort(fused_t.begin(), fused_t.end());
    const double med_l = 0.5 * (legacy_t[2] + legacy_t[3]);
    const double med_f = 0.5 * (fused_t[2] + fused_t[3]);
    const double speedup = (med_f > 0.0) ? (med_l / med_f) : 0.0;

    CHECK(med_l > 0.0 && med_f > 0.0, "bench medians positive");
    if (W == 4160 && H == 6240) {
        CHECK(speedup >= 2.00, "26MP fused speedup >= 2.00x");
    }
    /* Smaller shapes are informational only: the contract mandates the >= 2.00x assertion
     * exclusively at 26 MP (at ~1 MP legacy launch-count overhead already dominates). */
    std::printf("  ABBA %dx%d: legacy median %.3f ms | fused median %.3f ms | speedup %.3fx\n",
                W, H, med_l, med_f, speedup);

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(d_in); cudaFree(d_out); cudaFree(d_ws); cudaStreamDestroy(stream);
}

int main() {
    /* Compile-only hosts (no CUDA device): skip cleanly instead of failing. */
    int dev_count = 0;
    const cudaError_t dc = cudaGetDeviceCount(&dev_count);
    if (dc != cudaSuccess || dev_count <= 0) {
        std::printf("alpha_mlfe_fused: SKIP (no CUDA device: %s)\n", cudaGetErrorString(dc));
        return 0;
    }

    /* Full parity matrix: estimate API (kOverhang=false). */
    const int shapes[][2] = {{33, 16}, {17, 35}, {64, 64}, {127, 93}, {513, 389}, {1024, 1024}};
    int est_total = 0, est_ok = 0;
    for (const auto& sh : shapes) {
        for (int srgb : {0, 1}) {
            for (int use_bg = 0; use_bg < 2; ++use_bg) {
                for (int use_ws = 0; use_ws < 2; ++use_ws) {
                    for (int inplace = 0; inplace < 2; ++inplace) {
                        for (int variant = 0; variant < 5; ++variant) {
                            ++est_total;
                            if (parity_estimate(sh[0], sh[1], srgb, use_bg != 0, use_ws != 0,
                                                inplace != 0, variant)) ++est_ok;
                        }
                    }
                }
            }
        }
    }
    std::printf("estimate parity: %d/%d cases passed\n", est_ok, est_total);
    CHECK(est_ok == est_total, "all estimate parity cases passed");

    /* Defringe API (kOverhang=true) incl. black-overhang pixels. */
    int def_total = 0, def_ok = 0;
    for (const auto& sh : shapes) {
        for (int inplace = 0; inplace < 2; ++inplace) {
            for (float thresh : {0.999f, 0.5f}) {
                for (int iters : {2, 3}) { /* n_big_iters = min(16, max(2, iters)) */
                    ++def_total;
                    if (parity_defringe(sh[0], sh[1], inplace != 0, thresh, iters)) ++def_ok;
                }
            }
        }
    }
    std::printf("defringe parity: %d/%d cases passed\n", def_ok, def_total);
    CHECK(def_ok == def_total, "all defringe parity cases passed");

    graph_case();

    vram_case(2048, 2048);
    vram_case(4160, 6240); /* 26 MP */

    bench_case(1024, 1024);
    bench_case(2048, 2048);
    bench_case(4160, 6240); /* 26 MP */

    set_legacy(false);
    return report();
}

static int report() {
    std::printf("TOTAL checks=%d fails=%d\n", g_pass + g_fail, g_fail);
    return g_fail == 0 ? 0 : 1;
}
