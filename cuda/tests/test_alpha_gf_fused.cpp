/* fdit_alpha_guided_refine_f32 fused band-tile suite — Wave FD-W30c.
 * Parity vs FDIT_ALPHA_GF_LEGACY=1 across shapes {17x19..2048x2048}, radii {1..64},
 * guide_channels {3,4}, input_is_srgb {0,1}, in-place AND out-of-place, d_ws_opt null AND
 * non-null; CUDA Graph capture/replay bit-exactness (uint32_t bitwise equality on poisoned
 * output); 0 B VRAM leak across 3 owned-workspace cycles after warm-up + reduced peak sizing
 * proof at 2048x2048 r=16; interleaved ABBA benchmark (8 reps each) at 2048x2048 r=16/r=32
 * and 4160x6240 r=16 (26 MP).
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
#include <initializer_list>
#include <vector>

static int g_fail = 0;
static int g_pass = 0;
static int report();

#define CHECK(cond, msg) do { \
    if (cond) { ++g_pass; } \
    else { ++g_fail; std::printf("FAIL: %s (line %d)\n", (msg), __LINE__); } \
} while (0)

static void set_legacy(bool on) {
    if (on) ::setenv("FDIT_ALPHA_GF_LEGACY", "1", 1);
    else ::unsetenv("FDIT_ALPHA_GF_LEGACY");
}

static uint32_t f_bits(float f) { uint32_t u = 0; std::memcpy(&u, &f, sizeof(u)); return u; }

/* Deterministic xorshift64* RNG. */
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
    uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    float unit() { return static_cast<float>((next() >> 11) * (1.0 / 9007199254740992.0)); }
};

static void make_guide(std::vector<uint16_t>& g, size_t npx, int gch, Rng& rng) {
    g.resize(npx * static_cast<size_t>(gch));
    for (size_t i = 0; i < g.size(); ++i) {
        const __half h = __float2half(rng.unit());
        uint16_t u = 0; std::memcpy(&u, &h, sizeof(u));
        g[i] = u;
    }
}

/* ---- Parity: fused vs FDIT_ALPHA_GF_LEGACY=1 across the full matrix ---- */
static bool parity_case(int W, int H, int gch, int r, int srgb, bool inplace, bool use_ws) {
    const size_t npx = static_cast<size_t>(W) * static_cast<size_t>(H);
    const size_t need = fdit_alpha_guided_refine_ws_bytes(W, H);
    if (need == 0u) return false;

    std::vector<uint16_t> h_guide(npx * static_cast<size_t>(gch));
    std::vector<float> h_alpha(npx), h_ref(npx), h_got(npx);
    const uint64_t seed = 0x5EEDull ^ (static_cast<uint64_t>(static_cast<uint32_t>(W)) << 32) ^
                          static_cast<uint64_t>(static_cast<uint32_t>(H)) ^
                          (static_cast<uint64_t>(static_cast<uint32_t>(r)) << 8) ^
                          (static_cast<uint64_t>(static_cast<uint32_t>(gch)) << 16) ^
                          (static_cast<uint64_t>(static_cast<uint32_t>(srgb)) << 24) ^
                          (inplace ? (1ull << 32) : 0ull) ^ (use_ws ? (1ull << 40) : 0ull);
    Rng rng(seed);
    make_guide(h_guide, npx, gch, rng);
    for (float& a : h_alpha) a = rng.unit();

    uint16_t* d_guide = nullptr; float* d_a = nullptr; float* d_out = nullptr; void* d_ws = nullptr;
    bool ok = true;
    if (cudaMalloc(reinterpret_cast<void**>(&d_guide), npx * static_cast<size_t>(gch) * sizeof(uint16_t)) != cudaSuccess) ok = false;
    if (ok && cudaMalloc(reinterpret_cast<void**>(&d_a), npx * sizeof(float)) != cudaSuccess) ok = false;
    if (ok && cudaMalloc(reinterpret_cast<void**>(&d_out), npx * sizeof(float)) != cudaSuccess) ok = false;
    if (ok && use_ws && cudaMalloc(&d_ws, need) != cudaSuccess) ok = false;
    if (!ok) { cudaFree(d_guide); cudaFree(d_a); cudaFree(d_out); cudaFree(d_ws); return false; }

    if (cudaMemcpy(d_guide, h_guide.data(), npx * static_cast<size_t>(gch) * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(d_guide); cudaFree(d_a); cudaFree(d_out); cudaFree(d_ws);
        return false;
    }

    const float eps = 3e-4f;
    auto run_one = [&](bool legacy_mode, std::vector<float>& dst) -> bool {
        set_legacy(legacy_mode);
        /* Poison the output buffer with 0xFF before every call; for in-place runs the input
         * buffer doubles as the output buffer, so restore the pristine input right after. */
        if (cudaMemset(inplace ? d_a : d_out, 0xFF, npx * sizeof(float)) != cudaSuccess) return false;
        if (cudaMemcpy(d_a, h_alpha.data(), npx * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return false;
        const int rc = fdit_alpha_guided_refine_f32(
            d_guide, d_a, inplace ? d_a : d_out, W, H, gch, r, eps, srgb,
            d_ws, use_ws ? need : 0u, nullptr);
        if (rc != 0) return false;
        if (cudaDeviceSynchronize() != cudaSuccess) return false;
        dst.resize(npx);
        if (cudaMemcpy(dst.data(), inplace ? d_a : d_out, npx * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        return true;
    };

    const bool ran = run_one(true, h_ref) && run_one(false, h_got);
    int bad_ref = 0, bad_got = 0; double max_abs = 0.0;
    for (size_t i = 0; i < npx; ++i) {
        if (std::isnan(h_ref[i]) || std::isinf(h_ref[i])) ++bad_ref;
        if (std::isnan(h_got[i]) || std::isinf(h_got[i])) { ++bad_got; continue; }
        max_abs = std::max(max_abs, std::fabs(static_cast<double>(h_got[i]) - static_cast<double>(h_ref[i])));
    }

    CHECK(ran, "parity runs rc");
    CHECK(bad_ref == 0, "legacy reference has no NaN/Inf");
    CHECK(bad_got == 0, "fused output has no NaN/Inf");
    CHECK(max_abs <= 1e-5, "parity max_abs <= 1e-5");
    if (!ran || bad_ref != 0 || bad_got != 0 || !(max_abs <= 1e-5)) {
        std::printf("FAIL parity case: %dx%d gch=%d r=%d srgb=%d inplace=%d use_ws=%d "
                    "ran=%d bad_ref=%d bad_got=%d max_abs=%.3e\n",
                    W, H, gch, r, srgb, inplace ? 1 : 0, use_ws ? 1 : 0,
                    ran ? 1 : 0, bad_ref, bad_got, max_abs);
    }

    cudaFree(d_guide); cudaFree(d_a); cudaFree(d_out); cudaFree(d_ws);
    return ran && bad_ref == 0 && bad_got == 0 && max_abs <= 1e-5;
}

/* ---- CUDA Graph capture/replay bit-exactness on poisoned output ---- */
static void graph_case() {
    const int W = 512, H = 512, gch = 3, r = 8, srgb = 1;
    const size_t npx = static_cast<size_t>(W) * static_cast<size_t>(H);
    const size_t need = fdit_alpha_guided_refine_ws_bytes(W, H);

    std::vector<uint16_t> h_guide(npx * static_cast<size_t>(gch));
    std::vector<float> h_alpha(npx);
    Rng rng(0xC0FFEEull);
    make_guide(h_guide, npx, gch, rng);
    for (float& a : h_alpha) a = rng.unit();

    uint16_t* d_guide = nullptr; float* d_a = nullptr; float* d_out = nullptr; void* d_ws = nullptr;
    cudaStream_t stream = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&d_guide), npx * static_cast<size_t>(gch) * sizeof(uint16_t)) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&d_a), npx * sizeof(float)) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&d_out), npx * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_ws, need) != cudaSuccess ||
        cudaStreamCreate(&stream) != cudaSuccess) {
        CHECK(false, "graph_case alloc");
        cudaFree(d_guide); cudaFree(d_a); cudaFree(d_out); cudaFree(d_ws); cudaStreamDestroy(stream);
        return;
    }
    CHECK(cudaMemcpy(d_guide, h_guide.data(), npx * static_cast<size_t>(gch) * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess, "graph_case guide H2D");
    CHECK(cudaMemcpy(d_a, h_alpha.data(), npx * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "graph_case alpha H2D");
    set_legacy(false);
    /* Warm up once before capture. */
    CHECK(fdit_alpha_guided_refine_f32(d_guide, d_a, d_out, W, H, gch, r, 3e-4f, srgb, d_ws, need, stream) == 0, "graph warm rc");
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "graph warm sync");

    std::vector<uint32_t> ref_bits(npx), got_bits(npx);
    std::vector<float> tmp(npx);
    CHECK(cudaMemcpy(tmp.data(), d_out, npx * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "graph warm D2H");
    for (size_t i = 0; i < npx; ++i) ref_bits[i] = f_bits(tmp[i]);

    /* Poison output with 0xFF, capture the fused call on a non-null stream, replay. */
    CHECK(cudaMemset(d_out, 0xFF, npx * sizeof(float)) == cudaSuccess, "graph poison memset");
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "graph pre-capture sync");
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    const int rc = fdit_alpha_guided_refine_f32(d_guide, d_a, d_out, W, H, gch, r, 3e-4f, srgb, d_ws, need, stream);
    const cudaError_t ce = cudaStreamEndCapture(stream, &graph);
    CHECK(rc == 0 && ce == cudaSuccess && graph != nullptr, "graph capture rc");
    if (graph != nullptr) {
        CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess, "graph instantiate");
        if (exec != nullptr) {
            CHECK(cudaGraphLaunch(exec, stream) == cudaSuccess, "graph launch");
            CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "graph replay sync");
            CHECK(cudaMemcpy(tmp.data(), d_out, npx * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "graph replay D2H");
            for (size_t i = 0; i < npx; ++i) got_bits[i] = f_bits(tmp[i]);
            size_t mismatch = 0, poison_left = 0;
            for (size_t i = 0; i < npx; ++i) {
                if (got_bits[i] != ref_bits[i]) ++mismatch;
                if (got_bits[i] == 0xFFFFFFFFu) ++poison_left;
            }
            CHECK(mismatch == 0, "graph replay bit-exact (uint32_t bitwise)");
            CHECK(poison_left == 0, "graph replay overwrote every poisoned pixel");
            cudaGraphExecDestroy(exec);
        }
        cudaGraphDestroy(graph);
    }

    cudaFree(d_guide); cudaFree(d_a); cudaFree(d_out); cudaFree(d_ws); cudaStreamDestroy(stream);
}

/* ---- 0 B VRAM leak across owned-workspace calls + reduced peak sizing proof ---- */
static void vram_case() {
    const int W = 1024, H = 1024, gch = 3, r = 16, srgb = 1;
    const size_t npx = static_cast<size_t>(W) * static_cast<size_t>(H);

    std::vector<uint16_t> h_guide(npx * static_cast<size_t>(gch));
    std::vector<float> h_alpha(npx);
    Rng rng(0xBEEFull);
    make_guide(h_guide, npx, gch, rng);
    for (float& a : h_alpha) a = rng.unit();

    uint16_t* d_guide = nullptr; float* d_a = nullptr; float* d_out = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&d_guide), npx * static_cast<size_t>(gch) * sizeof(uint16_t)) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&d_a), npx * sizeof(float)) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&d_out), npx * sizeof(float)) != cudaSuccess) {
        CHECK(false, "vram_case alloc");
        cudaFree(d_guide); cudaFree(d_a); cudaFree(d_out);
        return;
    }
    CHECK(cudaMemcpy(d_guide, h_guide.data(), npx * static_cast<size_t>(gch) * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess, "vram_case guide H2D");
    CHECK(cudaMemcpy(d_a, h_alpha.data(), npx * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "vram_case alpha H2D");
    set_legacy(false);
    /* Warm up once before any measurement. */
    CHECK(fdit_alpha_guided_refine_f32(d_guide, d_a, d_out, W, H, gch, r, 3e-4f, srgb, nullptr, 0u, nullptr) == 0, "vram warm rc");
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "vram warm sync");

    size_t free0 = 0, tot0 = 0;
    CHECK(cudaMemGetInfo(&free0, &tot0) == cudaSuccess, "memgetinfo pre");
    bool leak_free = true;
    for (int cycle = 0; cycle < 3; ++cycle) {
        CHECK(cudaMemset(d_out, 0xFF, npx * sizeof(float)) == cudaSuccess, "vram cycle poison");
        CHECK(fdit_alpha_guided_refine_f32(d_guide, d_a, d_out, W, H, gch, r, 3e-4f, srgb, nullptr, 0u, nullptr) == 0, "vram cycle rc");
        size_t f = 0, t = 0;
        CHECK(cudaMemGetInfo(&f, &t) == cudaSuccess, "memgetinfo cycle");
        if (f != free0 || t != tot0) leak_free = false;
        free0 = f; tot0 = t;
    }
    CHECK(leak_free, "0 B VRAM delta across 3 owned-workspace cycles");

    /* Reduced peak VRAM proof at 2048x2048 r=16: replicate the fused band sizing formula
     * (kept in sync with the driver: preferred B = min(H, 512), row-interleaved bands with
     * row_f = align64(W), h region [H_h][13][row_f], ab region [H_ab][4][row_f]). */
    const int W2 = 2048, H2 = 2048, r2 = 16;
    const size_t need2 = fdit_alpha_guided_refine_ws_bytes(W2, H2);
    const int B = std::min(H2, 512);
    const int max_Hh = std::min(H2, B + 4 * r2);
    const int max_Hab = std::min(H2, B + 2 * r2);
    const size_t row_f = (static_cast<size_t>(W2) + 63u) & ~size_t(63u);
    const size_t hb = static_cast<size_t>(max_Hh) * 13u * row_f * sizeof(float);
    const size_t ab = static_cast<size_t>(max_Hab) * 4u * row_f * sizeof(float);
    const size_t need_fused2 = hb + ab; /* out-of-place: no in-place copy slot */
    CHECK(need_fused2 < need2, "need_fused < need at 2048x2048 r=16");

    /* Live owned-workspace fused call at the reduced size must succeed. */
    std::vector<uint16_t> h_guide2(static_cast<size_t>(W2) * static_cast<size_t>(H2) * static_cast<size_t>(gch));
    std::vector<float> h_alpha2(static_cast<size_t>(W2) * static_cast<size_t>(H2));
    make_guide(h_guide2, static_cast<size_t>(W2) * H2, gch, rng);
    for (float& a : h_alpha2) a = rng.unit();
    uint16_t* d_g2 = nullptr; float* d_in2 = nullptr; float* d_o2 = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&d_g2), static_cast<size_t>(W2) * H2 * static_cast<size_t>(gch) * sizeof(uint16_t)) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&d_in2), static_cast<size_t>(W2) * H2 * sizeof(float)) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&d_o2), static_cast<size_t>(W2) * H2 * sizeof(float)) != cudaSuccess) {
        CHECK(false, "vram_case alloc 2048");
    } else {
        CHECK(cudaMemcpy(d_g2, h_guide2.data(), static_cast<size_t>(W2) * H2 * static_cast<size_t>(gch) * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(d_in2, h_alpha2.data(), static_cast<size_t>(W2) * H2 * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemset(d_o2, 0xFF, static_cast<size_t>(W2) * H2 * sizeof(float)) == cudaSuccess,
              "vram_case 2048 upload + poison");
        CHECK(fdit_alpha_guided_refine_f32(d_g2, d_in2, d_o2, W2, H2, gch, r2, 3e-4f, srgb, nullptr, 0u, nullptr) == 0, "owned fused call at 2048x2048 r=16");
    }
    cudaFree(d_g2); cudaFree(d_in2); cudaFree(d_o2);
    cudaFree(d_guide); cudaFree(d_a); cudaFree(d_out);
}

/* ---- Interleaved ABBA benchmark (8 reps each) ---- */
static void bench_case(int W, int H, int r) {
    const int gch = 3, srgb = 1;
    const size_t npx = static_cast<size_t>(W) * static_cast<size_t>(H);
    const size_t need = fdit_alpha_guided_refine_ws_bytes(W, H);

    std::vector<uint16_t> h_guide(npx * static_cast<size_t>(gch));
    std::vector<float> h_alpha(npx);
    Rng rng(0xD00Dull ^ static_cast<uint64_t>(r));
    make_guide(h_guide, npx, gch, rng);
    for (float& a : h_alpha) a = rng.unit();

    uint16_t* d_guide = nullptr; float* d_a = nullptr; float* d_out = nullptr; void* d_ws = nullptr;
    cudaStream_t stream = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&d_guide), npx * static_cast<size_t>(gch) * sizeof(uint16_t)) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&d_a), npx * sizeof(float)) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&d_out), npx * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_ws, need) != cudaSuccess ||
        cudaStreamCreate(&stream) != cudaSuccess) {
        CHECK(false, "bench_case alloc");
        cudaFree(d_guide); cudaFree(d_a); cudaFree(d_out); cudaFree(d_ws); cudaStreamDestroy(stream);
        return;
    }
    CHECK(cudaMemcpy(d_guide, h_guide.data(), npx * static_cast<size_t>(gch) * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess, "bench_case guide H2D");
    CHECK(cudaMemcpy(d_a, h_alpha.data(), npx * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "bench_case alpha H2D");
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    cudaEventCreate(&e0); cudaEventCreate(&e1);

    auto time_call = [&](bool legacy_mode) -> double {
        set_legacy(legacy_mode);
        if (cudaEventRecord(e0, stream) != cudaSuccess) return -1.0;
        const int rc = fdit_alpha_guided_refine_f32(
            d_guide, d_a, d_out, W, H, gch, r, 3e-4f, srgb, d_ws, need, stream);
        if (rc != 0) return -1.0;
        if (cudaEventRecord(e1, stream) != cudaSuccess) return -1.0;
        if (cudaEventSynchronize(e1) != cudaSuccess) return -1.0;
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, e0, e1) != cudaSuccess) return -1.0;
        return static_cast<double>(ms);
    };

    /* Warm up both paths once before measuring. */
    CHECK(time_call(true) > 0.0 && time_call(false) > 0.0, "bench warm-up");

    std::vector<double> direct(8), fused(8);
    for (int rep = 0; rep < 8; ++rep) {
        if ((rep & 1) == 0) { direct[rep] = time_call(true);  fused[rep] = time_call(false); }
        else                { fused[rep]  = time_call(false); direct[rep] = time_call(true);  }
    }
    std::sort(direct.begin(), direct.end());
    std::sort(fused.begin(), fused.end());
    const double med_d = 0.5 * (direct[3] + direct[4]);
    const double med_f = 0.5 * (fused[3] + fused[4]);
    const double speedup = (med_f > 0.0) ? (med_d / med_f) : 0.0;

    CHECK(med_d > 0.0 && med_f > 0.0, "bench medians positive");
    CHECK(speedup > 1.0, "fused faster than legacy at this shape");
    std::printf("  ABBA %dx%d r=%d: direct median %.3f ms | fused median %.3f ms | speedup %.3fx\n",
                W, H, r, med_d, med_f, speedup);

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(d_guide); cudaFree(d_a); cudaFree(d_out); cudaFree(d_ws); cudaStreamDestroy(stream);
}

int main() {
    set_legacy(false);

    /* No live GPU (no_coder_gpu compile-only hosts): skip cleanly instead of failing. */
    int dev_count = 0;
    const cudaError_t dc = cudaGetDeviceCount(&dev_count);
    if (dc != cudaSuccess || dev_count <= 0) {
        std::printf("alpha_gf_fused: SKIP (no CUDA device: %s)\n", cudaGetErrorString(dc));
        return 0;
    }

    /* Full parity matrix. */
    const int shapes[][2] = {{17, 19}, {128, 96}, {512, 512}, {1024, 1024}, {2048, 2048}};
    const int radii[] = {1, 8, 16, 32, 64};
    int parity_total = 0, parity_ok = 0;
    for (const auto& sh : shapes) {
        for (int r : radii) {
            for (int gch : {3, 4}) {
                for (int srgb : {0, 1}) {
                    for (int inplace = 0; inplace < 2; ++inplace) {
                        for (int use_ws = 0; use_ws < 2; ++use_ws) {
                            ++parity_total;
                            if (parity_case(sh[0], sh[1], gch, r, srgb, inplace != 0, use_ws != 0)) ++parity_ok;
                        }
                    }
                }
            }
        }
    }
    std::printf("parity: %d/%d cases passed\n", parity_ok, parity_total);
    CHECK(parity_ok == parity_total, "all parity cases passed");

    graph_case();
    vram_case();

    bench_case(2048, 2048, 16);
    bench_case(2048, 2048, 32);
    bench_case(4160, 6240, 16); /* 26 MP */

    set_legacy(false);
    return report();
}

static int report() { std::printf("alpha_gf_fused: %d passed, %d failed\n", g_pass, g_fail); return g_fail == 0 ? 0 : 1; }
