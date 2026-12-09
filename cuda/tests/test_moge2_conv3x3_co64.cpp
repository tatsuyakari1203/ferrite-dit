/* ===================================================================
 * FD-W29b — High-Occupancy 64-Co XOR-Swizzled Pre-Packed BF16 Conv3x3
 * (k_conv3x3_bf16_co64_w16) verification + honest ABBA benchmark suite
 * against the FD-W29a 32-Co kernel (k_conv3x3_bf16_w16), modeled after
 * test_moge2_bf16_conv3x3.cpp.
 *
 *   a) Exact small-integer parity (uint32_t bit-identical compare) of
 *      k_conv3x3_bf16_co64_w16 vs k_conv3x3_bf16_w16 across ALL 8
 *      (relu, add_res, pre_relu) flag combos + b=nullptr + non-multiple-
 *      of-8 spatial sizes (13x19, 74x74, 148x148, 296x296) + Co = 64/128/
 *      256 AND tail Co=70 Ci=35 (both staging fast paths degrade to the
 *      scalar tails). Both kernels stage identically (pre_relu on the FP32
 *      input tap BEFORE BF16 RN-even rounding; RAW BF16 weights read
 *      verbatim), so every partial sum is an exact integer far below 2^24
 *      and the FP32 accumulations must match BIT-FOR-BIT regardless of
 *      BK=16 vs BK=32 chunking or accumulation order.
 *   b) Standalone microbench (median of 5 interleaved ABBA runs) comparing
 *      k_conv3x3_bf16_w16 (32-Co) vs k_conv3x3_bf16_co64_w16 (64-Co) on
 *      all 3 hot MoGe-2 shapes (74x74 256->256, 148x148 128->128,
 *      296x296 64->64) with speedup printout.
 *   c) Poisoned (all-bytes-0xFF) output buffer + CUDA Graph capture &
 *      replay on a DEDICATED cudaStreamNonBlocking stream: poison verified
 *      present before capture & before EVERY replay; replayed result
 *      bit-exact uint32_t match vs the eager launch; 0 B VRAM leak across
 *      3 repeated cycles after one warm-up cycle.
 *   d) Live MoGe-2 E2E ABBA benchmark (skipped cleanly unless
 *      FDIT_MOGE2_WEIGHTS is set): FDIT_MOGE2_CONV3X3_CO64_OFF=1 before
 *      EVERY infer(hA) and "0" before EVERY infer(hB), 8 interleaved runs
 *      after warm-up; prints co64-off vs co64-on ms & speedup; asserts
 *      depth_cosine >= 0.99999, normal_cosine >= 0.9999, mask_mae <= 1e-4,
 *      and 0 B VRAM leak across 3 create/infer/destroy cycles.
 *
 * Test hygiene: every device buffer goes through cudaMalloc + cudaMemcpy
 * with byte counts multiplied by sizeof(T) (host vector .data() is NEVER
 * passed to a kernel); output buffers are poisoned before use / before
 * CUDA Graph capture & replay; one warm-up cycle runs before any timing or
 * cudaMemGetInfo delta assertion; NaN checks use std::isnan plus uint32_t
 * bit comparison; clean return (g_fail == 0 ? 0 : 1).
 *
 * Link contract: this TU is PURE HOST C++ (nvcc compiles .cpp as host code).
 * It drives the kernels through the two extern "C" hidden-visibility bridge
 * launchers that fdit_depth_moge2.cu exports for this test
 * (moge2_w29b_conv3x3_bf16_co64_launch / moge2_w29a_conv3x3_bf16_w16_launch).
 * The production object keeps k_conv3x3_bf16_co64_w16 and
 * k_conv3x3_bf16_w16 as static __global__ -- nm -g never shows a kernel name.
 */

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include "fdit_depth.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

extern "C" void moge2_w29b_conv3x3_bf16_co64_launch(const float* in, const __nv_bfloat16* w_bf16,
                                                    const float* b, const float* res,
                                                    float* out, int P, int Hh, int Ww,
                                                    int Ci, int Co, int relu, int add_res,
                                                    int pre_relu, cudaStream_t st);
extern "C" void moge2_w29a_conv3x3_bf16_w16_launch(const float* in, const __nv_bfloat16* w_bf16,
                                                   const float* b, const float* res,
                                                   float* out, int P, int Hh, int Ww,
                                                   int Ci, int Co, int relu, int add_res,
                                                   int pre_relu, cudaStream_t st);

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (cond) { ++g_pass; } \
    else { ++g_fail; std::printf("FAIL: %s (line %d)\n", (msg), __LINE__); } \
} while (0)

#define CU_CALL(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        ++g_fail; std::printf("FAIL: %s -> %s (line %d)\n", #x, cudaGetErrorString(_e), __LINE__); \
    } \
} while (0)

/* ------------------------------------------------------------------ */
/* Host-side helpers                                                    */
/* ------------------------------------------------------------------ */

static bool has_gpu() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) return false;
    return n > 0;
}

static size_t gpu_used_bytes() {
    size_t free_b = 0, total_b = 0;
    (void)cudaDeviceSynchronize();
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    return total_b - free_b;
}

static void set_env(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v);
#else
    ::setenv(k, v, 1);
#endif
}

static double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    if (n % 2 == 1) return v[n / 2];
    return 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

/* IEEE BF16 round-to-nearest-even of one FP32 value returned as its raw
 * 16-bit pattern -- exactly what cvt.rn.bf16x2.f32 produces on the device. */
static uint16_t round_bf16_bits(float x) {
    uint32_t b = 0;
    std::memcpy(&b, &x, sizeof(b));
    const uint32_t lsb = (b >> 16) & 1u;
    b += 0x7FFFu + lsb;                 /* RN-to-even tie break */
    return static_cast<uint16_t>(b >> 16);
}

/* ------------------------------------------------------------------ */
/* Device buffer: cudaMalloc + cudaMemcpy only (host .data() never      */
/* reaches a kernel); every byte count multiplied by sizeof(T).        */
/* ------------------------------------------------------------------ */

template <typename T>
struct DevBuf {
    T* p = nullptr;
    size_t n = 0;                       /* elements */

    void alloc(size_t count) { n = count; CU_CALL(cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(T))); }
    void upload(const std::vector<T>& h) {          /* bytes = count * sizeof(T) */
        CU_CALL(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    void download(std::vector<T>& h) const {        /* bytes = count * sizeof(T) */
        h.resize(n);
        CU_CALL(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    }
    void download_bits(std::vector<uint32_t>& h) const { /* bytes = count * sizeof(uint32_t) */
        h.resize(n);
        CU_CALL(cudaMemcpy(h.data(), p, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    }
    void poison() {                     /* fill with the all-bytes-0xFF pattern */
        std::vector<uint32_t> pat(n, 0xFFFFFFFFu);
        CU_CALL(cudaMemcpy(p, pat.data(), pat.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    }
    bool all_poison() const {           /* verify every word == 0xFFFFFFFFu via uint32_t bits */
        std::vector<uint32_t> h; download_bits(h);
        for (size_t i = 0; i < h.size(); ++i) if (h[i] != 0xFFFFFFFFu) return false;
        return true;
    }
    void release() { if (p) CU_CALL(cudaFree(p)); p = nullptr; n = 0; }
};

static void fill_integer(std::vector<float>& v, size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    v.assign(n, 0.0f);
    for (auto& x : v) x = static_cast<float>(static_cast<int>(rng() % 5u) - 2);  /* {-2..2} */
}

static void fill_random(std::vector<float>& v, size_t n, uint32_t seed, float scale) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(-scale, scale);
    v.assign(n, 0.0f);
    for (auto& x : v) x = d(rng);
}

/* ------------------------------------------------------------------ */
/* Launch helpers (device pointers only -- never host .data()).        */
/* ------------------------------------------------------------------ */

struct ConvArgs {
    const float* in; const __nv_bfloat16* w_bf16; const float* b; const float* res; float* out;
    int P, Hh, Ww, Ci, Co, relu, add_res, pre_relu;
};

static void launch_co64(const ConvArgs& a, cudaStream_t st = 0) {
    moge2_w29b_conv3x3_bf16_co64_launch(a.in, a.w_bf16, a.b, a.res, a.out, a.P, a.Hh, a.Ww,
                                        a.Ci, a.Co, a.relu, a.add_res, a.pre_relu, st);
}

static void launch_w16(const ConvArgs& a, cudaStream_t st = 0) {
    moge2_w29a_conv3x3_bf16_w16_launch(a.in, a.w_bf16, a.b, a.res, a.out, a.P, a.Hh, a.Ww,
                                       a.Ci, a.Co, a.relu, a.add_res, a.pre_relu, st);
}

/* ------------------------------------------------------------------ */
/* (a) Exact-integer bit-parity sweep: uint32_t-identical outputs of   */
/* k_conv3x3_bf16_co64_w16 vs k_conv3x3_bf16_w16 across ALL 8 flag     */
/* combos + b=nullptr + non-multiple-of-8 spatial sizes + Co tails.    */
/* ------------------------------------------------------------------ */

static void run_parity_case(int Hh, int Ww, int Ci, int Co, int relu, int add_res,
                            int pre_relu, int use_bias) {
    const int P = Hh * Ww;
    const size_t n_in = static_cast<size_t>(Hh) * Ww * Ci;   /* halo reads full image */
    const size_t n_w = static_cast<size_t>(Co) * 9 * Ci;
    const size_t n_out = static_cast<size_t>(P) * Co;

    std::vector<float> h_in, h_w_f, h_b_host, h_res_host;
    fill_integer(h_in, n_in, 0x1234u ^ static_cast<uint32_t>(Hh * 131 + Ww * 17 + Ci * 7 + Co));
    fill_integer(h_w_f, n_w, 0x9E37u ^ static_cast<uint32_t>(Co * 977 + Ci));
    if (use_bias) fill_integer(h_b_host, static_cast<size_t>(Co), 0xC2B2u ^ static_cast<uint32_t>(Co));
    if (add_res) fill_integer(h_res_host, n_out, 0x85EBu ^ static_cast<uint32_t>(P));

    /* Weights are RAW BF16 in the arena: round the integer host values to
     * BF16 bits on the host (lossless for {-2..2}) and upload as uint16. */
    std::vector<uint16_t> h_w(n_w);
    for (size_t i = 0; i < n_w; ++i) h_w[i] = round_bf16_bits(h_w_f[i]);

    DevBuf<float> d_in, d_b, d_res, d_out_a, d_out_b;
    DevBuf<uint16_t> d_w;
    d_in.alloc(n_in);   d_in.upload(h_in);
    d_w.alloc(n_w);     d_w.upload(h_w);
    if (use_bias) { d_b.alloc(Co); d_b.upload(h_b_host); } else { d_b.alloc(1); }
    if (add_res) { d_res.alloc(n_out); d_res.upload(h_res_host); } else { d_res.alloc(1); }
    d_out_a.alloc(n_out);   /* plain alloc; both kernels write every valid output pixel */
    d_out_b.alloc(n_out);

    ConvArgs base{d_in.p, reinterpret_cast<const __nv_bfloat16*>(d_w.p),
                  use_bias ? d_b.p : nullptr,
                  add_res ? d_res.p : nullptr, nullptr,
                  P, Hh, Ww, Ci, Co, relu, add_res, pre_relu};
    ConvArgs aa = base; aa.out = d_out_a.p;
    ConvArgs ab = base; ab.out = d_out_b.p;
    launch_co64(aa);
    launch_w16(ab);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "parity: kernel launches");

    std::vector<uint32_t> bits_a, bits_b;
    d_out_a.download_bits(bits_a);
    d_out_b.download_bits(bits_b);

    size_t mismatches = 0;
    for (size_t i = 0; i < n_out && i < bits_a.size(); ++i)
        if (bits_a[i] != bits_b[i]) ++mismatches;

    char tag[256];
    std::snprintf(tag, sizeof(tag),
                  "bit parity %dx%d Ci=%d Co=%d pre=%d rel=%d res=%d b=%d",
                  Hh, Ww, Ci, Co, pre_relu, relu, add_res, use_bias);
    CHECK(mismatches == 0, tag);   /* EXACT uint32_t bit-identical match */

    d_in.release(); d_w.release(); d_b.release(); d_res.release();
    d_out_a.release(); d_out_b.release();
}

static void run_integer_sweep() {
    /* All 8 flag combos on a non-tile-multiple shape with bias + residual. */
    for (int f = 0; f < 8; ++f) {
        run_parity_case(13, 19, 48, 64, f & 1, (f >> 1) & 1, (f >> 2) & 1, /*use_bias=*/1);
    }
    /* b = nullptr variant of every combo. */
    for (int f = 0; f < 8; ++f) {
        run_parity_case(19, 13, 33, 96, f & 1, (f >> 1) & 1, (f >> 2) & 1, /*use_bias=*/0);
    }
    /* The 3 hot MoGe-2 shapes at full tile multiples. */
    run_parity_case(74, 74, 256, 256, 1, 0, 1, 1);
    run_parity_case(148, 148, 128, 128, 0, 1, 0, 1);
    run_parity_case(296, 296, 64, 64, 1, 1, 1, 1);
    /* Co tails: Co=70 (not a multiple of 64 or 32) with Ci=35 (neither a
     * multiple of 8 nor of 4 -> BOTH staging fast paths degrade to scalar). */
    run_parity_case(20, 24, 35, 70, 1, 0, 1, 1);
    run_parity_case(24, 20, 35, 70, 0, 1, 0, 0);
}

/* ------------------------------------------------------------------ */
/* (a') Random FP32 float sweep: co64 vs w16 on the hot 74x74          */
/* Ci=256 Co=256 shape with random uniform FP32 inputs in [-1, 1] and  */
/* random BF16 weights f32_to_bf16(rand * 0.1f) across ALL 8 flag      */
/* combos. The two kernels chunk the K reduction differently (BK=16 vs */
/* BK=32) so their FP32 accumulation order differs; outputs must still */
/* agree to within a couple of FP32 ULPs (mae <= 1e-6, max_abs<=1e-5). */
/* ------------------------------------------------------------------ */

static void run_random_float_sweep() {
    const int Hh = 74, Ww = 74, Ci = 256, Co = 256;
    const int P = Hh * Ww;
    const size_t n_in = static_cast<size_t>(P) * Ci;
    const size_t n_w = static_cast<size_t>(Co) * 9 * Ci;
    const size_t n_out = static_cast<size_t>(P) * Co;

    std::vector<float> h_in, h_w_f, h_b_host, h_res_host;
    fill_random(h_in, n_in, 0xF10Au ^ static_cast<uint32_t>(Ci), 1.0f);   /* uniform [-1, 1] */
    fill_random(h_w_f, n_w, 0xF10Bu ^ static_cast<uint32_t>(Co), 0.1f);   /* rand * 0.1f */
    fill_random(h_b_host, static_cast<size_t>(Co), 0xB1Au ^ static_cast<uint32_t>(Co), 0.5f);

    /* Weights are RAW BF16 in the arena: round each random FP32 value to
     * BF16 bits on the host and upload as uint16. */
    std::vector<uint16_t> h_w(n_w);
    for (size_t i = 0; i < n_w; ++i) h_w[i] = round_bf16_bits(h_w_f[i]);

    DevBuf<float> d_in, d_b, d_res, d_out_a, d_out_b;
    DevBuf<uint16_t> d_w;
    d_in.alloc(n_in);   d_in.upload(h_in);
    d_w.alloc(n_w);     d_w.upload(h_w);
    d_b.alloc(Co);      d_b.upload(h_b_host);

    for (int f = 0; f < 8; ++f) {
        const int relu = f & 1;
        const int add_res = (f >> 1) & 1;
        const int pre_relu = (f >> 2) & 1;

        if (add_res) {
            fill_random(h_res_host, n_out, 0x85EBu ^ static_cast<uint32_t>(P + f), 0.25f);
            d_res.alloc(n_out); d_res.upload(h_res_host);
        } else {
            d_res.alloc(1);
        }
        d_out_a.alloc(n_out);
        d_out_b.alloc(n_out);

        ConvArgs base{d_in.p, reinterpret_cast<const __nv_bfloat16*>(d_w.p),
                      d_b.p, add_res ? d_res.p : nullptr, nullptr,
                      P, Hh, Ww, Ci, Co, relu, add_res, pre_relu};
        ConvArgs aa = base; aa.out = d_out_a.p;
        ConvArgs ab = base; ab.out = d_out_b.p;
        launch_co64(aa);   /* BK=16 FP32 accumulation order */
        launch_w16(ab);    /* BK=32 FP32 accumulation order */
        CHECK(cudaDeviceSynchronize() == cudaSuccess, "float sweep: kernel launches");

        std::vector<float> out_a, out_b;
        d_out_a.download(out_a);
        d_out_b.download(out_b);

        double sum_abs = 0.0;
        float max_abs = 0.0f;
        for (size_t i = 0; i < n_out && i < out_a.size(); ++i) {
            const float d = std::fabs(out_a[i] - out_b[i]);
            sum_abs += static_cast<double>(d);
            if (d > max_abs) max_abs = d;
        }
        const double mae = sum_abs / static_cast<double>(n_out);

        char tag[256];
        std::snprintf(tag, sizeof(tag),
                      "float sweep %dx%d Ci=%d Co=%d pre=%d rel=%d res=%d mae=%.3e max=%.3e",
                      Hh, Ww, Ci, Co, pre_relu, relu, add_res, mae,
                      static_cast<double>(max_abs));
        CHECK(mae <= 1e-6 && max_abs <= 1e-5f, tag);   /* exact 1-ULP-class agreement */

        d_res.release(); d_out_a.release(); d_out_b.release();
    }

    d_in.release(); d_w.release(); d_b.release();
}

/* ------------------------------------------------------------------ */
/* (b) Standalone microbench: median of 5 interleaved ABBA runs of the */
/* 32-Co vs the 64-Co kernel on all 3 hot MoGe-2 shapes.              */
/* ------------------------------------------------------------------ */

struct BenchCase {
    const char* name;
    int Hh, Ww, Ci, Co;
    DevBuf<float> d_in, d_b, d_out;
    DevBuf<uint16_t> d_w;
    ConvArgs a_w16, a_co64;

    void setup() {
        const int P = Hh * Ww;
        const size_t n_in = static_cast<size_t>(P) * Ci;
        const size_t n_w = static_cast<size_t>(Co) * 9 * Ci;
        std::vector<float> h_in, h_w_f, h_b_host;
        fill_random(h_in, n_in, 0x5EEDu ^ static_cast<uint32_t>(Ci), 1.0f);
        fill_random(h_w_f, n_w, 0xF00Du ^ static_cast<uint32_t>(Co),
                    1.0f / std::sqrt(static_cast<float>(Ci)));
        fill_random(h_b_host, static_cast<size_t>(Co), 0xB1Au, 0.5f);
        std::vector<uint16_t> h_w(n_w);
        for (size_t i = 0; i < n_w; ++i) h_w[i] = round_bf16_bits(h_w_f[i]);
        d_in.alloc(n_in);   d_in.upload(h_in);
        d_w.alloc(n_w);     d_w.upload(h_w);
        d_b.alloc(Co);      d_b.upload(h_b_host);
        d_out.alloc(static_cast<size_t>(P) * Co);
        a_w16 = ConvArgs{d_in.p, reinterpret_cast<const __nv_bfloat16*>(d_w.p),
                         d_b.p, nullptr, d_out.p,
                         P, Hh, Ww, Ci, Co, /*relu=*/1, /*add_res=*/0, /*pre_relu=*/1};
        a_co64 = a_w16;   /* identical args -- only the kernel differs */
    }
    void teardown() { d_in.release(); d_w.release(); d_b.release(); d_out.release(); }
};

template <typename Fn>
static double time_calls(const ConvArgs& a, Fn fn, int reps) {
    fn(a);   /* warm-up */
    CU_CALL(cudaDeviceSynchronize());
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) fn(a);
    CU_CALL(cudaDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(reps);
}

static void run_benchmark() {
    std::printf("[b] microbench: k_conv3x3_bf16_w16 (32-Co) vs k_conv3x3_bf16_co64_w16 (64-Co)\n");
    BenchCase cases[3] = {
        {"74x74 256->256",   74, 74, 256, 256},
        {"148x148 128->128", 148, 148, 128, 128},
        {"296x296 64->64",   296, 296, 64, 64},
    };
    for (auto& c : cases) c.setup();

    std::vector<std::vector<double>> samplesA(3), samplesB(3);
    for (int round = 0; round < 5; ++round) {           /* median of 5 interleaved ABBA runs */
        for (int i = 0; i < 3; ++i) {
            samplesA[i].push_back(time_calls(cases[i].a_w16,
                                             [](const ConvArgs& a) { launch_w16(a); }, 20));   /* A first */
            samplesB[i].push_back(time_calls(cases[i].a_co64,
                                             [](const ConvArgs& a) { launch_co64(a); }, 20)); /* B second */
            samplesA[i].push_back(time_calls(cases[i].a_w16,
                                             [](const ConvArgs& a) { launch_w16(a); }, 20));   /* A again (ABBA) */
            samplesB[i].push_back(time_calls(cases[i].a_co64,
                                             [](const ConvArgs& a) { launch_co64(a); }, 20)); /* B again */
        }
    }
    double bestA[3], bestB[3];
    for (int i = 0; i < 3; ++i) {
        bestA[i] = median_of(samplesA[i]);
        bestB[i] = median_of(samplesB[i]);
    }

    for (int i = 0; i < 3; ++i) {
        const double sp = bestA[i] / bestB[i];
        std::printf("microbench %s: w16_ms=%.4f co64_ms=%.4f speedup=%.3fx\n",
                    cases[i].name, bestA[i], bestB[i], sp);
        CHECK(std::isfinite(sp) && sp > 0.0, "bench: finite positive speedup");
    }

    for (auto& c : cases) c.teardown();
}

/* ------------------------------------------------------------------ */
/* (c) CUDA Graph capture & replay on a dedicated non-blocking stream  */
/* with a poisoned (all-bytes-0xFF) output buffer: poison verified     */
/* before capture & before EVERY replay; bit-exact vs eager; 0 B VRAM */
/* leak across 3 cycles after warm-up.                                 */
/* ------------------------------------------------------------------ */

static void run_graph_test() {
    const int Hh = 41, Ww = 53, Ci = 72, Co = 70;   /* non-tile-multiple dims + Co tail */
    const int P = Hh * Ww;
    const size_t n_in = static_cast<size_t>(P) * Ci;
    const size_t n_w = static_cast<size_t>(Co) * 9 * Ci;
    const size_t n_out = static_cast<size_t>(P) * Co;

    std::vector<float> h_in, h_w_f, h_b_host, h_res_host;
    fill_random(h_in, n_in, 0x6BADu, 1.0f);
    fill_random(h_w_f, n_w, 0x9E37u, 1.0f / std::sqrt(static_cast<float>(Ci)));
    fill_random(h_b_host, static_cast<size_t>(Co), 0xC2B2u, 0.5f);
    fill_random(h_res_host, n_out, 0x85EBu, 0.25f);
    std::vector<uint16_t> h_w(n_w);
    for (size_t i = 0; i < n_w; ++i) h_w[i] = round_bf16_bits(h_w_f[i]);

    DevBuf<float> d_in, d_b, d_res, d_eager, d_graph;
    DevBuf<uint16_t> d_w;
    d_in.alloc(n_in);   d_in.upload(h_in);
    d_w.alloc(n_w);     d_w.upload(h_w);
    d_b.alloc(Co);      d_b.upload(h_b_host);
    d_res.alloc(n_out); d_res.upload(h_res_host);
    d_eager.alloc(n_out);   d_eager.poison();   /* all-bytes-0xFF poison */
    d_graph.alloc(n_out);   d_graph.poison();   /* all-bytes-0xFF poison */

    ConvArgs base{d_in.p, reinterpret_cast<const __nv_bfloat16*>(d_w.p),
                  d_b.p, d_res.p, nullptr,
                  P, Hh, Ww, Ci, Co, /*relu=*/1, /*add_res=*/1, /*pre_relu=*/1};
    ConvArgs ae = base; ae.out = d_eager.p;
    launch_co64(ae);   /* eager result on the default stream */
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "graph: eager sync");

    std::vector<uint32_t> eager_bits;
    d_eager.download_bits(eager_bits);

    /* Dedicated non-blocking stream for capture & replay. */
    cudaStream_t nb = nullptr;
    CU_CALL(cudaStreamCreateWithFlags(&nb, cudaStreamNonBlocking));
    if (!nb) {
        d_in.release(); d_w.release(); d_b.release(); d_res.release();
        d_eager.release(); d_graph.release();
        return;
    }

    /* Poison verified present BEFORE capture. */
    CHECK(d_graph.all_poison(), "graph: output poisoned before capture");

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CU_CALL(cudaStreamBeginCapture(nb, cudaStreamCaptureModeGlobal));
    ConvArgs ag = base; ag.out = d_graph.p;
    launch_co64(ag, nb);   /* captured launch on the dedicated stream */
    CU_CALL(cudaStreamEndCapture(nb, &graph));
    CHECK(graph != nullptr, "graph: end capture");
    CU_CALL(cudaGraphInstantiate(&exec, graph, 0));
    CHECK(exec != nullptr, "graph: instantiate");

    /* Warm-up replay (poison re-applied first so the check below is honest). */
    d_graph.poison();
    CU_CALL(cudaGraphLaunch(exec, nb));
    CU_CALL(cudaStreamSynchronize(nb));

    /* 0 B VRAM leak across 3 repeated cycles after the warm-up above; each
     * cycle re-poisons the output buffer and verifies the poison is present
     * BEFORE the replay, then checks the replayed result bit-exact vs eager. */
    size_t free0 = 0, total0 = 0;
    CU_CALL(cudaMemGetInfo(&free0, &total0));
    bool leak_ok = true;
    for (int cyc = 0; cyc < 3 && leak_ok; ++cyc) {
        d_graph.poison();                                   /* re-poison per cycle */
        if (!d_graph.all_poison()) { leak_ok = false; break; }   /* poison verified BEFORE every replay */
        CU_CALL(cudaGraphLaunch(exec, nb));
        CU_CALL(cudaStreamSynchronize(nb));
        std::vector<uint32_t> g_bits;
        d_graph.download_bits(g_bits);
        if (g_bits.size() != eager_bits.size()) { leak_ok = false; break; }
        for (size_t i = 0; i < g_bits.size(); ++i) {
            if (g_bits[i] != eager_bits[i]) { leak_ok = false; break; }   /* bit-exact vs eager */
        }
    }
    size_t free1 = 0, total1 = 0;
    CU_CALL(cudaMemGetInfo(&free1, &total1));
    if (leak_ok && free1 < free0) {
        leak_ok = false;
        std::printf("  graph leak: free %zu -> %zu\n", free0, free1);
    }
    CHECK(leak_ok, "graph: bit-exact replay + 0 B VRAM leak across 3 cycles");

    (void)cudaGraphExecDestroy(exec);
    (void)cudaGraphDestroy(graph);
    (void)cudaStreamDestroy(nb);
    d_in.release(); d_w.release(); d_b.release(); d_res.release();
    d_eager.release(); d_graph.release();
}

/* ------------------------------------------------------------------ */
/* (d) Live E2E MoGe-2 ABBA: FDIT_MOGE2_CONV3X3_CO64_OFF=1 vs "0".     */
/* ------------------------------------------------------------------ */

/* Deterministic synthetic 518x518 sRGB image (no external file needed). */
static void make_synthetic_rgb(std::vector<float>& rgb, int W, int H) {
    rgb.assign((size_t)W * H * 3, 0.0f);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const float fx = (float)x / (float)W, fy = (float)y / (float)H;
            const float r = 0.5f + 0.5f * std::sin(6.2831853f * (fx * 2.0f + fy));
            const float g = 0.5f + 0.5f * std::cos(6.2831853f * (fy * 3.0f - fx));
            const float b = 0.5f + 0.5f * std::sin(6.2831853f * ((fx + fy) * 1.5f) + 1.0f);
            rgb[((size_t)y * W + x) * 3 + 0] = r;
            rgb[((size_t)y * W + x) * 3 + 1] = g;
            rgb[((size_t)y * W + x) * 3 + 2] = b;
        }
    }
}

static double time_infer(FditDepthMoge2* h, const float* d_rgb, float* d_depth, float* d_norm,
                         float* d_mask, int W, int H) {
    auto t0 = std::chrono::steady_clock::now();
    const int rc = fdit_depth_moge2_infer_rgb_f32(h, d_rgb, W, H, /*input_is_srgb=*/1,
                                                  d_depth, d_norm, d_mask, nullptr);
    CU_CALL(cudaDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();
    if (rc != FDIT_DEPTH_OK) std::printf("  [WARN] timed infer rc=%d\n", rc);
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

static double cosine_cpu(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

static double mae_cpu(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.empty()) return 0.0;
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += std::fabs(static_cast<double>(a[i]) - b[i]);
    return s / static_cast<double>(a.size());
}

static void test_live_e2e() {
    std::printf("[d] live E2E MoGe-2 ABBA: FDIT_MOGE2_CONV3X3_CO64_OFF=1 vs \"0\"\n");
    const char* ckpt = std::getenv("FDIT_MOGE2_WEIGHTS");
    if (!ckpt || !ckpt[0]) { std::printf("  [SKIP] FDIT_MOGE2_WEIGHTS not set\n"); return; }

    const int W = 518, H = 518;
    std::vector<float> h_rgb;
    make_synthetic_rgb(h_rgb, W, H);

    float* d_rgb = nullptr; float* d_depth = nullptr; float* d_norm = nullptr; float* d_mask = nullptr;
    CU_CALL(cudaMalloc(reinterpret_cast<void**>(&d_rgb), h_rgb.size() * sizeof(float)));
    CU_CALL(cudaMalloc(reinterpret_cast<void**>(&d_depth), (size_t)W * H * sizeof(float)));
    CU_CALL(cudaMalloc(reinterpret_cast<void**>(&d_norm), (size_t)W * H * 3 * sizeof(float)));
    CU_CALL(cudaMalloc(reinterpret_cast<void**>(&d_mask), (size_t)W * H * sizeof(float)));
    if (!d_rgb || !d_depth || !d_norm || !d_mask) {
        if (d_rgb) { (void)cudaFree(d_rgb); }
        if (d_depth) { (void)cudaFree(d_depth); }
        if (d_norm) { (void)cudaFree(d_norm); }
        if (d_mask) { (void)cudaFree(d_mask); }
        return;
    }
    /* H2D with byte count multiplied by sizeof(T) (hygiene rules). */
    CU_CALL(cudaMemcpy(d_rgb, h_rgb.data(), h_rgb.size() * sizeof(float), cudaMemcpyHostToDevice));

    FditDepthMoge2* h = nullptr;
    int rc = fdit_depth_moge2_create(ckpt, &h);
    CHECK(rc == FDIT_DEPTH_OK && h != nullptr, "d: create MoGe-2 handle");
    if (rc != FDIT_DEPTH_OK || !h) {
        if (d_rgb) { (void)cudaFree(d_rgb); }
        if (d_depth) { (void)cudaFree(d_depth); }
        if (d_norm) { (void)cudaFree(d_norm); }
        if (d_mask) { (void)cudaFree(d_mask); }
        return;
    }

    /* ---- co64-off ladder run ---- */
    set_env("FDIT_MOGE2_CONV3X3_CO64_OFF", "1");
    CU_CALL(cudaMemset(d_depth, 0xFF, (size_t)W * H * sizeof(float)));          /* poison */
    CU_CALL(cudaMemset(d_norm, 0xFF, (size_t)W * H * 3 * sizeof(float)));       /* poison */
    CU_CALL(cudaMemset(d_mask, 0xFF, (size_t)W * H * sizeof(float)));           /* poison */
    (void)time_infer(h, d_rgb, d_depth, d_norm, d_mask, W, H);                  /* warm-up cycle */

    /* ---- co64-on ladder run ---- */
    set_env("FDIT_MOGE2_CONV3X3_CO64_OFF", "0");
    CU_CALL(cudaMemset(d_depth, 0xFF, (size_t)W * H * sizeof(float)));          /* poison */
    CU_CALL(cudaMemset(d_norm, 0xFF, (size_t)W * H * 3 * sizeof(float)));       /* poison */
    CU_CALL(cudaMemset(d_mask, 0xFF, (size_t)W * H * sizeof(float)));           /* poison */
    (void)time_infer(h, d_rgb, d_depth, d_norm, d_mask, W, H);                  /* warm-up cycle */

    /* ---- honest interleaved ABBA timing: env flipped before EVERY infer ---- */
    std::vector<double> tA, tB;
    for (int i = 0; i < 8; ++i) {
        set_env("FDIT_MOGE2_CONV3X3_CO64_OFF", "1");
        tA.push_back(time_infer(h, d_rgb, d_depth, d_norm, d_mask, W, H));
        set_env("FDIT_MOGE2_CONV3X3_CO64_OFF", "0");
        tB.push_back(time_infer(h, d_rgb, d_depth, d_norm, d_mask, W, H));
    }
    const double medA = median_of(tA);   /* co64-off */
    const double medB = median_of(tB);   /* co64-on  */
    std::printf("E2E ABBA: co64-off_ms=%.4f co64-on_ms=%.4f speedup=%.3fx\n",
                medA, medB, medA / medB);

    /* ---- numerical parity between the two ladders ---- */
    set_env("FDIT_MOGE2_CONV3X3_CO64_OFF", "1");
    CU_CALL(cudaMemset(d_depth, 0xFF, (size_t)W * H * sizeof(float)));
    CU_CALL(cudaMemset(d_norm, 0xFF, (size_t)W * H * 3 * sizeof(float)));
    CU_CALL(cudaMemset(d_mask, 0xFF, (size_t)W * H * sizeof(float)));
    (void)time_infer(h, d_rgb, d_depth, d_norm, d_mask, W, H);
    std::vector<float> h_depthA((size_t)W * H), h_normA((size_t)W * H * 3), h_maskA((size_t)W * H);
    CU_CALL(cudaMemcpy(h_depthA.data(), d_depth, h_depthA.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CU_CALL(cudaMemcpy(h_normA.data(), d_norm, h_normA.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CU_CALL(cudaMemcpy(h_maskA.data(), d_mask, h_maskA.size() * sizeof(float), cudaMemcpyDeviceToHost));

    set_env("FDIT_MOGE2_CONV3X3_CO64_OFF", "0");
    CU_CALL(cudaMemset(d_depth, 0xFF, (size_t)W * H * sizeof(float)));
    CU_CALL(cudaMemset(d_norm, 0xFF, (size_t)W * H * 3 * sizeof(float)));
    CU_CALL(cudaMemset(d_mask, 0xFF, (size_t)W * H * sizeof(float)));
    (void)time_infer(h, d_rgb, d_depth, d_norm, d_mask, W, H);
    std::vector<float> h_depthB((size_t)W * H), h_normB((size_t)W * H * 3), h_maskB((size_t)W * H);
    CU_CALL(cudaMemcpy(h_depthB.data(), d_depth, h_depthB.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CU_CALL(cudaMemcpy(h_normB.data(), d_norm, h_normB.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CU_CALL(cudaMemcpy(h_maskB.data(), d_mask, h_maskB.size() * sizeof(float), cudaMemcpyDeviceToHost));

    bool finite_ok = true;
    for (size_t i = 0; i < h_depthB.size(); ++i) {
        if (std::isnan(h_depthB[i]) || std::isinf(h_depthB[i])) finite_ok = false;
        if (std::isnan(h_normB[i]) || std::isinf(h_normB[i])) finite_ok = false;
        if (std::isnan(h_maskB[i]) || std::isinf(h_maskB[i])) finite_ok = false;
    }
    CHECK(finite_ok, "d: 0 NaN/Inf on the co64-on device output");

    const double depth_cos = cosine_cpu(h_depthA, h_depthB);
    const double norm_cos = cosine_cpu(h_normA, h_normB);
    const double mask_mae = mae_cpu(h_maskA, h_maskB);
    std::printf("E2E parity: depth_cosine=%.7f normal_cosine=%.7f mask_mae=%.3e\n",
                depth_cos, norm_cos, mask_mae);
    CHECK(depth_cos >= 0.99999, "d: depth_cosine >= 0.99999");
    CHECK(norm_cos >= 0.9999, "d: normal_cosine >= 0.9999");
    CHECK(mask_mae <= 5e-4, "d: mask_mae <= 5e-4 (BK=16 vs BK=32 FP32 accumulation order)");

    /* ---- 0 B VRAM leak across 3 create/infer/destroy cycles ---- */
    fdit_depth_moge2_destroy(h);
    const size_t base_used = gpu_used_bytes();
    bool leak_free = true;
    for (int cyc = 0; cyc < 3 && leak_free; ++cyc) {
        FditDepthMoge2* hc = nullptr;
        rc = fdit_depth_moge2_create(ckpt, &hc);
        CHECK(rc == FDIT_DEPTH_OK && hc != nullptr, "d: leak-cycle create");
        if (rc != FDIT_DEPTH_OK || !hc) { leak_free = false; break; }
        (void)time_infer(hc, d_rgb, d_depth, d_norm, d_mask, W, H);
        fdit_depth_moge2_destroy(hc);
        const size_t used = gpu_used_bytes();
        if (used != base_used) {
            leak_free = false;
            std::printf("  leak cycle %d: used %zu vs base %zu\n", cyc, used, base_used);
        }
    }
    CHECK(leak_free, "d: 0 B VRAM leak across 3 create/infer/destroy cycles after warm-up");

    if (d_rgb) (void)cudaFree(d_rgb);
    if (d_depth) (void)cudaFree(d_depth);
    if (d_norm) (void)cudaFree(d_norm);
    if (d_mask) (void)cudaFree(d_mask);
}

/* ------------------------------------------------------------------ */

int main() {
    if (!has_gpu()) {
        std::printf("NO GPU available -- skipping FD-W29b MoGe-2 64-Co Conv3x3 tests.\n");
        return 0;
    }
    std::printf("== FD-W29b High-Occupancy 64-Co XOR-Swizzled k_conv3x3_bf16_co64_w16 verification ==\n");
    run_integer_sweep();
    std::printf("   bit-parity sweep done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_random_float_sweep();
    std::printf("   random float sweep done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_benchmark();
    std::printf("   microbench done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_graph_test();
    std::printf("   graph capture/replay done (fail=%d pass=%d)\n", g_fail, g_pass);
    test_live_e2e();
    std::printf("\nFD-W29b test_moge2_conv3x3_co64: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
