/*
 * Ferrite-DiT Wave FD-W26f — standalone verification & ABBA benchmark for the
 * Pure-PTX TF32 Tensor-Core Halo-Tiled Implicit-GEMM k_conv3x3 inside
 * fdit_depth_moge2.cu (mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32).
 *
 *   a) Exact-integer parity (in/w/b/res in {-2,-1,0,1,2} where cvt.rna.tf32.f32
 *      is lossless -> max_abs == 0.0 EXACTLY) across ALL 8 (relu, add_res,
 *      pre_relu) flag combos + b = nullptr + odd shapes (Hh=1,Ww=1; 7x9 Ci=13
 *      Co=19; 17x19 Ci=32 Co=33; P < Hh*Ww guard).
 *   b) Random FP32 TF32 parity (max_abs <= 1e-2 AND cosine >= 0.999999) vs an
 *      independent CPU FP64 reference at real MoGe-2 shapes (148x148 Ci=128
 *      Co=128, 296x296 Ci=64 Co=64, 74x74 Ci=256 Co=256, 37x37 Ci=256 Co=256).
 *   c) NaN propagation & isolation (std::isnan + uint32_t bit inspection, never
 *      x != NAN): a NaN in ONE input pixel propagates ONLY to its 3x3 output
 *      neighborhood; every pixel at Chebyshev distance >= 2 stays finite.
 *   d) CUDA Graph capture & replay on a DEDICATED cudaStreamNonBlocking with a
 *      poisoned (0x7FC0DEADu) output buffer: poison verified present before
 *      replay; replayed result bit-exact vs the eager launch.
 *   e) Interleaved ABBA GPU latency vs the VERBATIM pre-FD-W26f FD-W25b scalar
 *      halo-tiled dim3(16,16) ref kernel (fdit_w26f_conv3x3_w25b_ref_launch) at
 *      148x148 Ci=128 Co=128 AND 296x296 Ci=64 Co=64: speedup >= 1.80x on BOTH
 *      plus 0 B VRAM leak (cudaMemGetInfo delta == 0 across 3 repeated cycles
 *      after one warm-up cycle).
 *
 * Test hygiene: every device buffer goes through cudaMalloc + cudaMemcpy with
 * byte counts multiplied by sizeof(T) (host vector .data() is NEVER passed to a
 * kernel); output buffers are poisoned before use / before CUDA Graph capture &
 * replay; one warm-up cycle runs before any timing or cudaMemGetInfo assertion;
 * NaN checks use std::isnan plus uint32_t bit comparison; every rng() % N is
 * static_cast<int>'ed BEFORE any subtraction.
 *
 * Link contract: this TU is PURE HOST C++ (nvcc compiles .cpp as host code). It
 * drives the kernels through the two extern "C" bridge launchers that
 * fdit_depth_moge2.cu exports for this test (fdit_w26f_conv3x3_opt_launch /
 * fdit_w26f_conv3x3_w25b_ref_launch). The production object keeps k_conv3x3 and
 * the w25b ref kernel as static __global__ -- nm -g never shows a kernel name.
 */

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

extern "C" void fdit_w26f_conv3x3_opt_launch(const float* in, const float* w,
                                             const float* b, const float* res,
                                             float* out, int P, int Hh, int Ww,
                                             int Ci, int Co, int relu, int add_res,
                                             int pre_relu, cudaStream_t st);
extern "C" void fdit_w26f_conv3x3_w25b_ref_launch(const float* in, const float* w,
                                                  const float* b, const float* res,
                                                  float* out, int P, int Hh, int Ww,
                                                  int Ci, int Co, int relu, int add_res,
                                                  int pre_relu, cudaStream_t st);

static int g_fail = 0;
static int g_pass = 0;

#define CHECK(cond, msg) do { \
    if (cond) { ++g_pass; } \
    else { ++g_fail; std::printf("FAIL: %s (line %d)\n", (msg), __LINE__); } \
} while (0)

/* ------------------------------------------------------------------ */
/* Launch helpers (device pointers only -- never host .data()).        */
/* ------------------------------------------------------------------ */

struct ConvArgs {
    const float* in; const float* w; const float* b; const float* res; float* out;
    int P, Hh, Ww, Ci, Co, relu, add_res, pre_relu;
};

static void launch_opt(const ConvArgs& a, cudaStream_t st = 0) {
    fdit_w26f_conv3x3_opt_launch(a.in, a.w, a.b, a.res, a.out, a.P, a.Hh, a.Ww,
                                 a.Ci, a.Co, a.relu, a.add_res, a.pre_relu, st);
}

static void launch_w25b_ref(const ConvArgs& a, cudaStream_t st = 0) {
    fdit_w26f_conv3x3_w25b_ref_launch(a.in, a.w, a.b, a.res, a.out, a.P, a.Hh, a.Ww,
                                      a.Ci, a.Co, a.relu, a.add_res, a.pre_relu, st);
}

/* ------------------------------------------------------------------ */
/* Independent naive CPU reference with FP64 accumulation (replicate   */
/* clamp, pre_relu on the input tap, output relu, residual add,        */
/* optional bias). Iterates p in [0,P) so P < Hh*Ww is handled exactly */
/* like the kernel's guarded stores.                                   */
/* ------------------------------------------------------------------ */

static void cpu_reference(const std::vector<float>& in, const std::vector<float>& w,
                          const std::vector<float>* b, const std::vector<float>* res,
                          std::vector<double>& out, int P, int Hh, int Ww, int Ci, int Co,
                          int relu, int add_res, int pre_relu) {
    out.assign(static_cast<size_t>(P) * Co, 0.0);
    for (int p = 0; p < P; ++p) {
        const int y = p / Ww, x = p % Ww;
        for (int co = 0; co < Co; ++co) {
            double acc = (b != nullptr) ? static_cast<double>((*b)[co]) : 0.0;
            for (int ky = 0; ky < 3; ++ky) {
                int yy = y + ky - 1; yy = std::min(std::max(yy, 0), Hh - 1);
                for (int kx = 0; kx < 3; ++kx) {
                    int xx = x + kx - 1; xx = std::min(std::max(xx, 0), Ww - 1);
                    const float* in_row = &in[(static_cast<size_t>(yy) * Ww + xx) * Ci];
                    const float* w_row = &w[(static_cast<size_t>(co) * 9 + ky * 3 + kx) * Ci];
                    for (int ci = 0; ci < Ci; ++ci) {
                        double av = static_cast<double>(in_row[ci]);
                        if (pre_relu && av < 0.0) av = 0.0;   /* NaN<0 is false: NaN survives */
                        acc += av * static_cast<double>(w_row[ci]);
                    }
                }
            }
            if (relu && acc < 0.0) acc = 0.0;
            if (add_res && res != nullptr) acc += static_cast<double>((*res)[static_cast<size_t>(p) * Co + co]);
            out[static_cast<size_t>(p) * Co + co] = acc;
        }
    }
}

/* ------------------------------------------------------------------ */
/* Device buffer RAII helper: cudaMalloc + cudaMemcpyHostToDevice with */
/* sizeof(T)-multiplied byte counts; poisoned on alloc.                */
/* ------------------------------------------------------------------ */

struct DevBuf {
    float* ptr = nullptr;
    size_t n = 0;

    void alloc(size_t floats, uint32_t poison_bits = 0x7FC0DEADu /* NaN-ish poison */) {
        n = floats;
        if (cudaMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(float)) != cudaSuccess) {
            ptr = nullptr; return;
        }
        if (poison_bits != 0xFFFFFFFFu) {           /* poison via bit pattern */
            std::vector<uint32_t> pat(n, poison_bits);
            (void)cudaMemcpy(ptr, pat.data(), n * sizeof(uint32_t), cudaMemcpyHostToDevice);
        }
    }
    void upload(const std::vector<float>& h) {      /* bytes = count * sizeof(float) */
        (void)cudaMemcpy(ptr, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice);
    }
    void download(std::vector<float>& h) const {
        h.resize(n);
        if (cudaMemcpy(h.data(), ptr, n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
            h.assign(n, 0.0f);
    }
    void download_bits(std::vector<uint32_t>& h) const {   /* bytes = count * sizeof(uint32_t) */
        h.resize(n);
        if (cudaMemcpy(h.data(), ptr, n * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess)
            h.assign(n, 0u);
    }
    void free() { if (ptr) { cudaFree(ptr); ptr = nullptr; } n = 0; }
};

/* ------------------------------------------------------------------ */
/* Deterministic random fill helpers. rng() % N is static_cast<int>'ed */
/* BEFORE any subtraction.                                             */
/* ------------------------------------------------------------------ */

static void fill_random(std::vector<float>& v, size_t n, uint32_t seed, float scale) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(-scale, scale);
    v.assign(n, 0.0f);
    for (auto& x : v) x = d(rng);
}

static void fill_integer(std::vector<float>& v, size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    v.assign(n, 0.0f);
    for (auto& x : v) x = static_cast<float>(static_cast<int>(rng() % 5u) - 2);  /* {-2..2} */
}

static double cosine_sim(const std::vector<double>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::isnan(b[i])) continue;   /* NaN pairs skipped (checked strictly elsewhere) */
        const double av = a[i], bv = static_cast<double>(b[i]);
        dot += av * bv; na += av * av; nb += bv * bv;
    }
    if (na == 0.0 || nb == 0.0) return 1.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

static uint32_t fbits(float f) { uint32_t u; std::memcpy(&u, &f, sizeof(u)); return u; }
static bool is_nan_bits(uint32_t u) {   /* exponent all-ones AND nonzero mantissa */
    return ((u >> 23) & 0xFFu) == 0xFFu && (u & 0x7FFFFFu) != 0u;
}

/* ------------------------------------------------------------------ */
/* (a) Exact-integer parity sweep: max_abs == 0.0 EXACTLY.             */
/* ------------------------------------------------------------------ */

static void run_integer_case(int Hh, int Ww, int Ci, int Co, int P_override,
                             int relu, int add_res, int pre_relu, int use_bias, uint32_t seed) {
    const int P = (P_override > 0) ? P_override : Hh * Ww;
    const size_t n_in = static_cast<size_t>(Hh) * Ww * Ci;   /* halo reads full image */
    const size_t n_w = static_cast<size_t>(Co) * 9 * Ci;
    const size_t n_out = static_cast<size_t>(P) * Co;

    std::vector<float> h_in, h_w, h_b_host, h_res_host;
    fill_integer(h_in, n_in, seed);
    fill_integer(h_w, n_w, seed ^ 0x9E3779B9u);
    if (use_bias) fill_integer(h_b_host, static_cast<size_t>(Co), seed ^ 0xC2B2AE35u);
    if (add_res) fill_integer(h_res_host, n_out, seed ^ 0x85EBCA6Bu);

    DevBuf d_in, d_w, d_b, d_res, d_out;
    d_in.alloc(n_in);  d_in.upload(h_in);
    d_w.alloc(n_w);    d_w.upload(h_w);
    if (use_bias) { d_b.alloc(Co); d_b.upload(h_b_host); } else { d_b.alloc(1); }
    if (add_res) { d_res.alloc(n_out); d_res.upload(h_res_host); } else { d_res.alloc(1); }
    d_out.alloc(n_out);   /* poisoned with 0x7FC0DEAD bits by alloc() */

    ConvArgs a{d_in.ptr, d_w.ptr, use_bias ? d_b.ptr : nullptr,
               add_res ? d_res.ptr : nullptr, d_out.ptr,
               P, Hh, Ww, Ci, Co, relu, add_res, pre_relu};
    launch_opt(a);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "int parity: opt kernel launch");

    std::vector<double> h_ref;
    cpu_reference(h_in, h_w, use_bias ? &h_b_host : nullptr, add_res ? &h_res_host : nullptr,
                  h_ref, P, Hh, Ww, Ci, Co, relu, add_res, pre_relu);
    std::vector<float> h_gpu;
    d_out.download(h_gpu);

    double max_abs = 0.0;
    for (size_t i = 0; i < n_out; ++i) {
        const double e = std::fabs(h_ref[i] - static_cast<double>(h_gpu[i]));
        if (e > max_abs) max_abs = e;
    }
    char tag[192];
    std::snprintf(tag, sizeof(tag),
                  "int parity %dx%d Ci=%d Co=%d P=%d pre=%d rel=%d res=%d b=%d",
                  Hh, Ww, Ci, Co, P, pre_relu, relu, add_res, use_bias);
    CHECK(max_abs == 0.0, tag);   /* EXACT zero: TF32 is lossless on {-2..2} integers */

    d_in.free(); d_w.free(); d_b.free(); d_res.free(); d_out.free();
}

static void run_integer_sweep() {
    struct Shape { int Hh, Ww, Ci, Co, P_override; };
    const Shape shapes[] = {
        {1, 1, 5, 7, 0},            /* degenerate 1x1 image                     */
        {7, 9, 13, 19, 0},          /* odd dims + Ci not multiple of 4 (scalar tail) */
        {17, 19, 32, 33, 0},        /* Co not multiple of 32                    */
        {5, 7, 9, 11, 30},          /* P < Hh*Ww guard (35 pixels -> only 30)   */
        {8, 8, 16, 32, 0},          /* exact tile multiples                     */
    };
    for (const Shape& s : shapes) {
        for (int flags = 0; flags < 8; ++flags) {   /* ALL 8 (relu,add_res,pre_relu) combos */
            const int relu = flags & 1;
            const int add_res = (flags >> 1) & 1;
            const int pre_relu = (flags >> 2) & 1;
            run_integer_case(s.Hh, s.Ww, s.Ci, s.Co, s.P_override,
                             relu, add_res, pre_relu, /*use_bias=*/1, 0x1234u + static_cast<uint32_t>(flags));
            run_integer_case(s.Hh, s.Ww, s.Ci, s.Co, s.P_override,
                             relu, add_res, pre_relu, /*use_bias=*/0, 0xABCDu + static_cast<uint32_t>(flags));
        }
    }
}

/* ------------------------------------------------------------------ */
/* (b) Random FP32 TF32 parity vs CPU FP64 reference at real shapes.   */
/* ------------------------------------------------------------------ */

static void run_fp_case(int Hh, int Ww, int Ci, int Co, int relu, int add_res,
                        int pre_relu, uint32_t seed) {
    const int P = Hh * Ww;
    const size_t n_in = static_cast<size_t>(P) * Ci;
    const size_t n_w = static_cast<size_t>(Co) * 9 * Ci;
    const size_t n_out = static_cast<size_t>(P) * Co;

    std::vector<float> h_in, h_w, h_b_host, h_res_host;
    fill_random(h_in, n_in, seed, 1.0f);
    fill_random(h_w, n_w, seed ^ 0x9E3779B9u, 1.0f / std::sqrt(static_cast<float>(Ci)));
    fill_random(h_b_host, static_cast<size_t>(Co), seed ^ 0xC2B2AE35u, 0.5f);
    fill_random(h_res_host, n_out, seed ^ 0x85EBCA6Bu, 0.25f);

    DevBuf d_in, d_w, d_b, d_res, d_out;
    d_in.alloc(n_in);  d_in.upload(h_in);
    d_w.alloc(n_w);    d_w.upload(h_w);
    d_b.alloc(Co);     d_b.upload(h_b_host);
    d_res.alloc(n_out); d_res.upload(h_res_host);
    d_out.alloc(n_out);   /* poisoned by alloc() */

    ConvArgs a{d_in.ptr, d_w.ptr, d_b.ptr, d_res.ptr, d_out.ptr,
               P, Hh, Ww, Ci, Co, relu, add_res, pre_relu};
    launch_opt(a);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "fp parity: opt kernel launch");

    std::vector<double> h_ref;
    cpu_reference(h_in, h_w, &h_b_host, &h_res_host, h_ref, P, Hh, Ww, Ci, Co,
                  relu, add_res, pre_relu);
    std::vector<float> h_gpu;
    d_out.download(h_gpu);

    double max_abs = 0.0;
    bool nan_seen = false;
    for (size_t i = 0; i < n_out; ++i) {
        if (std::isnan(h_gpu[i])) { nan_seen = true; continue; }
        const double e = std::fabs(h_ref[i] - static_cast<double>(h_gpu[i]));
        if (e > max_abs) max_abs = e;
    }
    char tag[192];
    std::snprintf(tag, sizeof(tag), "fp tf32 parity %dx%d Ci=%d Co=%d rel=%d res=%d pre=%d",
                  Hh, Ww, Ci, Co, relu, add_res, pre_relu);
    CHECK(!nan_seen, tag);
    CHECK(max_abs <= 1e-2, tag);
    const double cos = cosine_sim(h_ref, h_gpu);
    CHECK(cos >= 0.999999, tag);

    d_in.free(); d_w.free(); d_b.free(); d_res.free(); d_out.free();
}

static void run_fp_sweep() {
    /* Cycle the 8 flag combos across the four real MoGe-2 shapes. */
    struct Shape { int Hh, Ww, Ci, Co; };
    const Shape shapes[] = {
        {148, 148, 128, 128},
        {296, 296, 64, 64},
        {74, 74, 256, 256},
        {37, 37, 256, 256},
    };
    for (int i = 0; i < 4; ++i) {
        const int flags = i * 2 + (i >> 1);          /* distinct combo per shape */
        run_fp_case(shapes[i].Hh, shapes[i].Ww, shapes[i].Ci, shapes[i].Co,
                    flags & 1, (flags >> 1) & 1, (flags >> 2) & 1,
                    0xF00Du + static_cast<uint32_t>(i));
    }
    /* Plus the all-on and all-off combos on the smallest shape for coverage. */
    run_fp_case(37, 37, 256, 256, 1, 1, 1, 0xBEEFu);
    run_fp_case(37, 37, 256, 256, 0, 0, 0, 0xCAFEu);
}

/* ------------------------------------------------------------------ */
/* (c) NaN propagation & isolation: one NaN input pixel must poison   */
/* ONLY its 3x3 output neighborhood (Chebyshev distance <= 1).         */
/* ------------------------------------------------------------------ */

static void run_nan_isolation() {
    const int Hh = 37, Ww = 37, Ci = 8, Co = 8;
    const int P = Hh * Ww;
    const size_t n_in = static_cast<size_t>(P) * Ci;
    const size_t n_w = static_cast<size_t>(Co) * 9 * Ci;
    const size_t n_out = static_cast<size_t>(P) * Co;

    std::vector<float> h_in, h_w, h_b_host;
    fill_random(h_in, n_in, 0xBAD0u, 1.0f);
    fill_random(h_w, n_w, 0xBAD1u, 0.5f);
    fill_random(h_b_host, static_cast<size_t>(Co), 0xBAD2u, 0.25f);

    const int ny = 17, nx = 21;                 /* NaN injection pixel */
    h_in[(static_cast<size_t>(ny) * Ww + nx) * Ci + 2] = std::nanf("");

    DevBuf d_in, d_w, d_b, d_out;
    d_in.alloc(n_in); d_in.upload(h_in);
    d_w.alloc(n_w);   d_w.upload(h_w);
    d_b.alloc(Co);    d_b.upload(h_b_host);
    d_out.alloc(n_out);   /* poisoned by alloc() */

    ConvArgs a{d_in.ptr, d_w.ptr, d_b.ptr, nullptr, d_out.ptr,
               P, Hh, Ww, Ci, Co, /*relu=*/1, /*add_res=*/1, /*pre_relu=*/1};
    launch_opt(a);   /* NaN survives relu/pre_relu/add_res: NaN<0 is false */
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "nan isolation: opt kernel launch");

    std::vector<float> h_gpu;
    d_out.download(h_gpu);

    bool nan_set_ok = true, finite_ok = true;
    size_t nan_pixels = 0;
    bool bits_ok = true;
    for (int py = 0; py < Hh; ++py) {
        for (int px = 0; px < Ww; ++px) {
            const int dy = std::abs(py - ny), dx = std::abs(px - nx);
            const bool expect_nan = (dy <= 1 && dx <= 1);   /* 3x3 neighborhood only */
            bool pix_all_nan = true;
            for (int co = 0; co < Co; ++co) {
                const float v = h_gpu[static_cast<size_t>(py) * Ww * Co + px * Co + co];
                if (expect_nan) {
                    if (!std::isnan(v)) { nan_set_ok = false; }
                    else if (!is_nan_bits(fbits(v))) { bits_ok = false; }
                } else {
                    if (std::isnan(v)) finite_ok = false;
                    pix_all_nan = false;
                }
            }
            if (expect_nan && pix_all_nan) ++nan_pixels;
        }
    }
    CHECK(nan_set_ok, "nan isolation: NaN exactly in the 3x3 neighborhood");
    CHECK(finite_ok, "nan isolation: distance >= 2 pixels stay finite");
    CHECK(bits_ok, "nan isolation: NaN bits verified via uint32_t");
    CHECK(nan_pixels == 9, "nan isolation: exactly 9 NaN pixels");

    d_in.free(); d_w.free(); d_b.free(); d_out.free();
}

/* ------------------------------------------------------------------ */
/* (d) CUDA Graph capture & replay on a dedicated non-blocking stream  */
/* with a poisoned output buffer; bit-exact vs eager.                  */
/* ------------------------------------------------------------------ */

static void run_graph_test() {
    const int Hh = 41, Ww = 53, Ci = 20, Co = 40;   /* non-tile-multiple dims */
    const int P = Hh * Ww;
    const size_t n_in = static_cast<size_t>(P) * Ci;
    const size_t n_w = static_cast<size_t>(Co) * 9 * Ci;
    const size_t n_out = static_cast<size_t>(P) * Co;

    std::vector<float> h_in, h_w, h_b_host, h_res_host;
    fill_random(h_in, n_in, 0x6BADu, 1.0f);
    fill_random(h_w, n_w, 0x9E37u, 1.0f / std::sqrt(static_cast<float>(Ci)));
    fill_random(h_b_host, static_cast<size_t>(Co), 0xC2B2u, 0.5f);
    fill_random(h_res_host, n_out, 0x85EBu, 0.25f);

    DevBuf d_in, d_w, d_b, d_res, d_eager, d_graph;
    d_in.alloc(n_in);   d_in.upload(h_in);
    d_w.alloc(n_w);     d_w.upload(h_w);
    d_b.alloc(Co);      d_b.upload(h_b_host);
    d_res.alloc(n_out); d_res.upload(h_res_host);
    d_eager.alloc(n_out);   /* poisoned by alloc() */
    d_graph.alloc(n_out);   /* poisoned by alloc() */

    ConvArgs a{d_in.ptr, d_w.ptr, d_b.ptr, d_res.ptr, d_eager.ptr,
               P, Hh, Ww, Ci, Co, 1, 1, 1};
    launch_opt(a);   /* eager result on the default stream */
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "graph: eager sync");

    std::vector<uint32_t> eager_bits;
    d_eager.download_bits(eager_bits);

    /* Dedicated non-blocking stream for capture & replay. */
    cudaStream_t nb = nullptr;
    CHECK(cudaStreamCreateWithFlags(&nb, cudaStreamNonBlocking) == cudaSuccess,
          "graph: create non-blocking stream");
    if (!nb) { d_in.free(); d_w.free(); d_b.free(); d_res.free(); d_eager.free(); d_graph.free(); return; }

    /* Poison verified present BEFORE capture. */
    std::vector<uint32_t> pre_bits;
    d_graph.download_bits(pre_bits);
    bool poisoned = true;
    for (size_t i = 0; i < pre_bits.size(); ++i) if (pre_bits[i] != 0x7FC0DEADu) { poisoned = false; break; }
    CHECK(poisoned, "graph: output poisoned before capture");

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CHECK(cudaStreamBeginCapture(nb, cudaStreamCaptureModeGlobal) == cudaSuccess,
          "graph: begin capture");
    ConvArgs ag{d_in.ptr, d_w.ptr, d_b.ptr, d_res.ptr, d_graph.ptr,
                P, Hh, Ww, Ci, Co, 1, 1, 1};
    launch_opt(ag, nb);   /* captured launch on the dedicated stream */
    CHECK(cudaStreamEndCapture(nb, &graph) == cudaSuccess && graph != nullptr,
          "graph: end capture");
    CHECK(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess && exec != nullptr,
          "graph: instantiate");

    /* Poison STILL present after capture, before replay. */
    std::vector<uint32_t> mid_bits;
    d_graph.download_bits(mid_bits);
    bool still_poisoned = true;
    for (size_t i = 0; i < mid_bits.size(); ++i) if (mid_bits[i] != 0x7FC0DEADu) { still_poisoned = false; break; }
    CHECK(still_poisoned, "graph: output still poisoned before replay");

    CHECK(cudaGraphLaunch(exec, nb) == cudaSuccess, "graph: launch exec");
    CHECK(cudaStreamSynchronize(nb) == cudaSuccess, "graph: replay sync");

    std::vector<uint32_t> rep_bits;
    d_graph.download_bits(rep_bits);
    bool bit_exact = (rep_bits.size() == eager_bits.size());
    bool wrote_something = false;
    for (size_t i = 0; i < rep_bits.size() && bit_exact; ++i) {
        if (rep_bits[i] != eager_bits[i]) bit_exact = false;
        if (rep_bits[i] != 0x7FC0DEADu) wrote_something = true;
    }
    CHECK(bit_exact, "graph: replay bit-exact vs eager");
    CHECK(wrote_something, "graph: replay actually overwrote the poison");

    if (graph) cudaGraphDestroy(graph);
    if (exec) cudaGraphExecDestroy(exec);
    cudaStreamDestroy(nb);
    d_in.free(); d_w.free(); d_b.free(); d_res.free(); d_eager.free(); d_graph.free();
}

/* ------------------------------------------------------------------ */
/* (e) Interleaved ABBA GPU latency vs the VERBATIM FD-W25b halo-tiled */
/* ref kernel + 0 B VRAM leak across 3 cycles after one warm-up.       */
/* ------------------------------------------------------------------ */

struct BenchCase {
    DevBuf in, w, b, res, out_opt, out_ref;
    ConvArgs a_opt{}, a_ref{};
    const char* name = "";
};

static bool bench_case_init(BenchCase& c, const char* name, int Hh, int Ww, int Ci, int Co) {
    const int P = Hh * Ww;
    const size_t n_in = static_cast<size_t>(P) * Ci;
    const size_t n_w = static_cast<size_t>(Co) * 9 * Ci;
    const size_t n_out = static_cast<size_t>(P) * Co;
    std::vector<float> h_in, h_w, h_b, h_res;
    fill_random(h_in, n_in, 0x5EEDu + static_cast<uint32_t>(Hh), 1.0f);
    fill_random(h_w, n_w, 0x7A11u + static_cast<uint32_t>(Ci), 1.0f / std::sqrt(static_cast<float>(Ci)));
    fill_random(h_b, static_cast<size_t>(Co), 0x3C9u + static_cast<uint32_t>(Co), 0.5f);
    fill_random(h_res, n_out, 0xD00Du + static_cast<uint32_t>(Ww), 0.25f);

    c.name = name;
    c.in.alloc(n_in);   c.in.upload(h_in);
    c.w.alloc(n_w);     c.w.upload(h_w);
    c.b.alloc(Co);      c.b.upload(h_b);
    c.res.alloc(n_out); c.res.upload(h_res);
    c.out_opt.alloc(n_out);   /* poisoned by alloc() */
    c.out_ref.alloc(n_out);   /* poisoned by alloc() */

    c.a_opt = ConvArgs{c.in.ptr, c.w.ptr, c.b.ptr, c.res.ptr, c.out_opt.ptr,
                       P, Hh, Ww, Ci, Co, 1, 1, 1};
    c.a_ref = ConvArgs{c.in.ptr, c.w.ptr, c.b.ptr, c.res.ptr, c.out_ref.ptr,
                       P, Hh, Ww, Ci, Co, 1, 1, 1};
    return c.in.ptr != nullptr && c.out_opt.ptr != nullptr && c.out_ref.ptr != nullptr;
}

static void bench_case_free(BenchCase& c) {
    c.in.free(); c.w.free(); c.b.free(); c.res.free(); c.out_opt.free(); c.out_ref.free();
}

static float time_calls(const ConvArgs& a, void (*launch)(const ConvArgs&, cudaStream_t), int reps) {
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0, 0);
    for (int r = 0; r < reps; ++r) launch(a, 0);
    cudaEventRecord(e1, 0);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return ms / static_cast<float>(reps);
}

static void run_benchmark() {
    BenchCase A{}, B{};
    CHECK(bench_case_init(A, "A 148x148 Ci=128 Co=128", 148, 148, 128, 128), "bench: alloc A");
    CHECK(bench_case_init(B, "B 296x296 Ci=64 Co=64", 296, 296, 64, 64), "bench: alloc B");
    if (!A.in.ptr || !B.in.ptr) { bench_case_free(A); bench_case_free(B); return; }

    const int reps = 8;
    const int rounds = 5;

    /* ONE warm-up cycle before any timing / cudaMemGetInfo assertion. */
    launch_opt(A.a_opt); launch_w25b_ref(A.a_ref);
    launch_opt(B.a_opt); launch_w25b_ref(B.a_ref);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "bench: warm-up sync");

    float bestA_opt = 1e30f, bestA_ref = 1e30f, bestB_opt = 1e30f, bestB_ref = 1e30f;

    /* Interleaved ABBA: opt(A), ref(A), ref(B), opt(B) per round so any
     * clock/thermal drift hits both kernels of a pair equally. */
    for (int r = 0; r < rounds; ++r) {
        const float tAo = time_calls(A.a_opt, launch_opt, reps);
        const float tAr = time_calls(A.a_ref, launch_w25b_ref, reps);
        const float tBr = time_calls(B.a_ref, launch_w25b_ref, reps);
        const float tBo = time_calls(B.a_opt, launch_opt, reps);
        bestA_opt = std::min(bestA_opt, tAo); bestA_ref = std::min(bestA_ref, tAr);
        bestB_opt = std::min(bestB_opt, tBo); bestB_ref = std::min(bestB_ref, tBr);
    }

    const double spA = static_cast<double>(bestA_ref) / static_cast<double>(bestA_opt);
    const double spB = static_cast<double>(bestB_ref) / static_cast<double>(bestB_opt);
    std::printf("ABBA bench A (%s): w25b ref %.3f ms vs tf32 %.3f ms -> speedup %.2fx\n",
                A.name, bestA_ref, bestA_opt, spA);
    std::printf("ABBA bench B (%s): w25b ref %.3f ms vs tf32 %.3f ms -> speedup %.2fx\n",
                B.name, bestB_ref, bestB_opt, spB);
    CHECK(spA >= 1.80, "bench: speedup A >= 1.80x");
    CHECK(spB >= 1.80, "bench: speedup B >= 1.80x");

    /* Sanity: TF32 kernel and the FP32 w25b ref must agree on the bench shapes. */
    launch_opt(A.a_opt); launch_w25b_ref(A.a_ref);
    launch_opt(B.a_opt); launch_w25b_ref(B.a_ref);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "bench: final sync");
    std::vector<float> oa, ra, ob, rb;
    A.out_opt.download(oa); A.out_ref.download(ra);
    B.out_opt.download(ob); B.out_ref.download(rb);
    double maxd = 0.0;
    bool nan_hit = false;
    for (size_t i = 0; i < oa.size(); ++i) {
        if (std::isnan(oa[i]) || std::isnan(ra[i])) { nan_hit = true; break; }
        maxd = std::max(maxd, std::fabs(static_cast<double>(oa[i]) - ra[i]));
    }
    CHECK(!nan_hit, "bench: A opt-vs-w25b-ref no NaNs");
    CHECK(maxd <= 1e-2, "bench: A opt-vs-w25b-ref parity");
    double maxdB = 0.0;
    bool nan_hitB = false;
    for (size_t i = 0; i < ob.size(); ++i) {
        if (std::isnan(ob[i]) || std::isnan(rb[i])) { nan_hitB = true; break; }
        maxdB = std::max(maxdB, std::fabs(static_cast<double>(ob[i]) - rb[i]));
    }
    CHECK(!nan_hitB, "bench: B opt-vs-w25b-ref no NaNs");
    CHECK(maxdB <= 1e-2, "bench: B opt-vs-w25b-ref parity");

    /* 0 B VRAM leak: free-memory delta == 0 across 3 repeated cycles after the
     * warm-up above (no allocations happen inside the cycles). */
    size_t free0 = 0, total0 = 0;
    CHECK(cudaMemGetInfo(&free0, &total0) == cudaSuccess, "bench: memgetinfo base");
    bool leak_ok = true;
    for (int cyc = 0; cyc < 3 && leak_ok; ++cyc) {
        launch_opt(A.a_opt); launch_w25b_ref(A.a_ref);
        launch_opt(B.a_opt); launch_w25b_ref(B.a_ref);
        CHECK(cudaDeviceSynchronize() == cudaSuccess, "bench: cycle sync");
        size_t free1 = 0, total1 = 0;
        if (cudaMemGetInfo(&free1, &total1) != cudaSuccess) { leak_ok = false; break; }
        if (static_cast<long long>(free1) - static_cast<long long>(free0) != 0) leak_ok = false;
        free0 = free1; total0 = total1;
    }
    CHECK(leak_ok, "bench: 0 B VRAM leak across 3 cycles");

    bench_case_free(A);
    bench_case_free(B);
}

/* ------------------------------------------------------------------ */

int main() {
    std::printf("== FD-W26f k_conv3x3 TF32 tensor-core halo-tile verification ==\n");
    run_integer_sweep();
    std::printf("   integer parity sweep done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_fp_sweep();
    std::printf("   fp tf32 parity sweep done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_nan_isolation();
    std::printf("   nan isolation done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_graph_test();
    std::printf("   graph capture/replay done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_benchmark();
    std::printf("   benchmark done (fail=%d pass=%d)\n", g_fail, g_pass);
    if (g_fail == 0) std::printf("ALL PASS (%d checks)\n", g_pass);
    else std::printf("FAILURES: %d (passes: %d)\n", g_fail, g_pass);
    return (g_fail == 0) ? 0 : 1;
}
