/*
 * Ferrite-DiT Wave FD-W26g — standalone verification & ABBA benchmark for the
 * Pure-PTX TF32 Tensor-Core fused 4-parity GEMM k_convt2x2
 * (mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32, dim3(128), one warp per
 * parity) inside fdit_depth_moge2.cu.
 *
 *   a) Exact-integer parity: in/wt/b drawn from {-2,-1,0,1,2} must reproduce
 *      the CPU reference BIT-EXACTLY (max_abs == 0) across odd + real shapes
 *      (1x1 Ci=5 Co=7, 7x9 Ci=13 Co=19, 17x19 Ci=32 Co=33, 32x32 Ci=16 Co=32)
 *      x {b=NULL, b!=NULL}.
 *   b) Random FP32 TF32 parity vs an independent FP64 CPU reference at real
 *      MoGe-2 decoder shapes (148x148 Ci=128 Co=64, 74x74 Ci=256 Co=128,
 *      37x37 Ci=256 Co=256): max_abs <= 1e-2, cosine >= 0.999999, no NaNs.
 *   c) NaN propagation & isolation: a NaN in ONE input pixel (ny, nx) taints
 *      ONLY its exact 2x2 output block (4 output pixels x Co channels); every
 *      other output pixel stays finite (std::isnan + uint32_t bit inspection,
 *      never x != NAN).
 *   d) CUDA Graph capture & replay on a DEDICATED cudaStreamNonBlocking stream
 *      with a poisoned (0x7FC0DEADu) output buffer: poison verified present
 *      before replay; replay result bit-exact vs the eager launch.
 *   e) Interleaved ABBA GPU latency vs the VERBATIM pre-FD-W26g FD-W25k
 *      4-parity scalar dim3(16,16) reference kernel
 *      (fdit_w26g_convt2x2_w25k_ref_launch) at 148x148 Ci=128 Co=64 AND
 *      74x74 Ci=256 Co=128: speedup >= 1.50x on BOTH shapes, opt-vs-w25k-ref
 *      parity (!nan_hit, max_abs <= 1e-2) on BOTH shapes, and 0 B VRAM leak
 *      (cudaMemGetInfo delta == 0 across 3 repeated cycles after one warm-up).
 *
 * Test hygiene: every device buffer goes through cudaMalloc + cudaMemcpy with
 * sizeof(T)-multiplied byte counts (host vector .data() is NEVER passed to a
 * kernel); output buffers are poisoned before CUDA Graph capture & replay;
 * rng() % N results are static_cast<int> BEFORE any subtraction; NaN checks use
 * std::isnan plus uint32_t bit comparison; the production object keeps every
 * kernel as a static __global__ at file scope and both bridge launchers carry
 * hidden visibility (NM_GLOBAL_CLEAN: nm -g never shows a kernel name).
 *
 * Link contract: this TU is PURE HOST C++ (nvcc compiles .cpp as host code). It
 * drives the internal kernels through the two extern "C" bridge launchers that
 * fdit_depth_moge2.cu exports for this test (fdit_w26g_convt2x2_opt_launch /
 * fdit_w26g_convt2x2_w25k_ref_launch).
 */

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

extern "C" void fdit_w26g_convt2x2_opt_launch(const float* in, const float* wt,
                                              const float* b, float* out,
                                              int Hi, int Wi, int Ci, int Co,
                                              cudaStream_t st);
extern "C" void fdit_w26g_convt2x2_w25k_ref_launch(const float* in, const float* wt,
                                                   const float* b, float* out,
                                                   int Hi, int Wi, int Ci, int Co,
                                                   cudaStream_t st);
/* Pre-FD-W26g FD-W25k bridge launchers (kept intact in fdit_depth_moge2.cu).
 * This TU references BOTH of them in run_w25k_bridge_sanity() below so the
 * linker resolves them cross-object and localizes their hidden-visibility
 * symbols in the final binary -- keeping nm -g --defined-only free of any
 * "k_convt2x2" / "fdit_w26g_" substring (NM_GLOBAL_CLEAN). */
extern "C" void fdit_w25k_convt2x2_opt_launch(const float* in, const float* wt,
                                              const float* b, float* out,
                                              int Hi, int Wi, int Ci, int Co,
                                              cudaStream_t st);
extern "C" void fdit_w25k_convt2x2_ref_launch(const float* in, const float* wt,
                                              const float* b, float* out,
                                              int Hi, int Wi, int Ci, int Co,
                                              cudaStream_t st);

static int g_fail = 0;
static int g_pass = 0;

#define CHECK(cond, msg) do { \
    if (cond) { ++g_pass; } \
    else { ++g_fail; std::printf("FAIL: %s (line %d)\n", (msg), __LINE__); } \
} while (0)

/* ------------------------------------------------------------------ */
/* Launch helpers (device pointers only -- never host .data()).        */
/* ------------------------------------------------------------------ */

struct ConvTArgs {
    const float* in; const float* wt; const float* b; float* out;
    int Hi, Wi, Ci, Co;
};

static void launch_opt(const ConvTArgs& a, cudaStream_t st = 0) {
    fdit_w26g_convt2x2_opt_launch(a.in, a.wt, a.b, a.out, a.Hi, a.Wi, a.Ci, a.Co, st);
}

static void launch_w25k_ref(const ConvTArgs& a, cudaStream_t st = 0) {
    fdit_w26g_convt2x2_w25k_ref_launch(a.in, a.wt, a.b, a.out, a.Hi, a.Wi, a.Ci, a.Co, st);
}

/* ------------------------------------------------------------------ */
/* Independent CPU references.                                         */
/*                                                                     */
/* out[2y+a, 2x+b][co] = b[co] + sum_ci in[(y*Wi+x)*Ci+ci] *           */
/*                       wt[(s*Co+co)*Ci+ci],  s = a*2 + b.            */
/* run_fp64 selects double accumulation for the TF32-parity check.     */
/* ------------------------------------------------------------------ */

template <typename T>
static void cpu_reference(const std::vector<float>& in, const std::vector<float>& wt,
                          const std::vector<float>* b, std::vector<T>& out,
                          int Hi, int Wi, int Ci, int Co) {
    const int P = Hi * Wi;
    const int Wo = Wi << 1;
    out.assign(static_cast<size_t>(P * 4) * Co, static_cast<T>(0));   /* 2Hi x 2Wo x Co */
    for (int p = 0; p < P; ++p) {
        const int y = p / Wi, x = p % Wi;
        for (int co = 0; co < Co; ++co) {
            const T bias = (b != nullptr) ? static_cast<T>((*b)[co]) : static_cast<T>(0);
            for (int s = 0; s < 4; ++s) {
                const int a = s >> 1, bp = s & 1;
                T acc = bias;
                const float* w_row = &wt[(static_cast<size_t>(s) * Co + co) * Ci];
                const float* in_row = &in[static_cast<size_t>(p) * Ci];
                for (int ci = 0; ci < Ci; ++ci)
                    acc += static_cast<T>(in_row[ci]) * static_cast<T>(w_row[ci]);
                const int oy = (y << 1) + a, ox = (x << 1) + bp;
                out[static_cast<size_t>(oy) * Wo * Co + ox * Co + co] = acc;
            }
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

    void alloc(size_t floats, uint32_t poison_bits = 0x7FC00000u /* NaN */) {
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
    void free() { if (ptr) { cudaFree(ptr); ptr = nullptr; } n = 0; }
};

/* ------------------------------------------------------------------ */
/* Deterministic random fill helpers.                                  */
/* ------------------------------------------------------------------ */

static void fill_random(std::vector<float>& v, size_t n, uint32_t seed, float scale) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(-scale, scale);
    v.assign(n, 0.0f);
    for (auto& x : v) x = d(rng);
}

/* Exact-integer fill: every element drawn from {-2,-1,0,1,2}. The rng() % N
 * result is static_cast<int> BEFORE the -2 subtraction (hygiene rule). */
static void fill_integer(std::vector<float>& v, size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    v.assign(n, 0.0f);
    for (auto& x : v) x = static_cast<float>(static_cast<int>(rng() % 5u) - 2);
}

static bool nan_bit_pattern(float f) {   /* true iff f carries real NaN bits */
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    return ((bits & 0x7F800000u) == 0x7F800000u) && ((bits & 0x007FFFFFu) != 0u);
}

static double cosine_sim(const std::vector<float>& a, const std::vector<double>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::isnan(a[i]) || std::isnan(b[i])) continue;
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += b[i] * b[i];
    }
    if (na == 0.0 || nb == 0.0) return 1.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

/* ------------------------------------------------------------------ */
/* FD-W25k bridge sanity: fdit_w25k_convt2x2_opt_launch drives the SAME
 * upgraded k_convt2x2 as fdit_w26g_convt2x2_opt_launch (bit-exact match),
 * and fdit_w25k_convt2x2_ref_launch drives the untouched naive
 * k_convt2x2_ref (grid.z=4) which must agree with the FP64 CPU reference
 * within TF32 tolerance. Referencing both launchers here also localizes
 * their hidden symbols in the final binary (NM_GLOBAL_CLEAN).           */
/* ------------------------------------------------------------------ */

static void run_w25k_bridge_sanity() {
    const int Hi = 7, Wi = 9, Ci = 13, Co = 19;   /* odd non-tile shape */
    const int P = Hi * Wi;
    const size_t n_in = static_cast<size_t>(P) * Ci;
    const size_t n_w = static_cast<size_t>(4) * Co * Ci;
    const size_t n_out = static_cast<size_t>(4 * P) * Co;

    std::vector<float> h_in, h_wt, h_b;
    fill_random(h_in, n_in, 0xFD25B000u, 1.0f);
    fill_random(h_wt, n_w, 0xA5A5F00Du, 1.0f / std::sqrt(static_cast<float>(Ci)));
    fill_random(h_b, static_cast<size_t>(Co), 0x5EED1234u, 0.5f);

    DevBuf d_in, d_wt, d_b, d_out_w26g, d_out_w25k_opt, d_out_w25k_ref;
    d_in.alloc(n_in);   d_in.upload(h_in);
    d_wt.alloc(n_w);    d_wt.upload(h_wt);
    d_b.alloc(Co);      d_b.upload(h_b);
    d_out_w26g.alloc(n_out);
    d_out_w25k_opt.alloc(n_out);
    d_out_w25k_ref.alloc(n_out);

    ConvTArgs a{d_in.ptr, d_wt.ptr, d_b.ptr, nullptr, Hi, Wi, Ci, Co};
    ConvTArgs ao = a; ao.out = d_out_w26g.ptr;
    ConvTArgs aq = a; aq.out = d_out_w25k_opt.ptr;
    ConvTArgs ar = a; ar.out = d_out_w25k_ref.ptr;
    launch_opt(ao);
    fdit_w25k_convt2x2_opt_launch(aq.in, aq.wt, aq.b, aq.out, aq.Hi, aq.Wi, aq.Ci, aq.Co, 0);
    fdit_w25k_convt2x2_ref_launch(ar.in, ar.wt, ar.b, ar.out, ar.Hi, ar.Wi, ar.Ci, ar.Co, 0);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "w25k-bridge: launches");

    /* w25k opt launcher == w26g opt launcher: same kernel -> bit-exact. */
    std::vector<float> g26, g25o;
    d_out_w26g.download(g26);
    d_out_w25k_opt.download(g25o);
    bool bit_exact = (g26.size() == g25o.size());
    for (size_t i = 0; bit_exact && i < g26.size(); ++i) {
        uint32_t b1 = 0, b2 = 0;
        std::memcpy(&b1, &g26[i], sizeof(b1));
        std::memcpy(&b2, &g25o[i], sizeof(b2));
        if (b1 != b2) bit_exact = false;
    }
    CHECK(bit_exact, "w25k-bridge: opt launchers bit-exact");

    /* w25k ref launcher (naive grid.z=4 kernel) vs FP64 CPU reference. */
    std::vector<double> h_ref;
    cpu_reference<double>(h_in, h_wt, &h_b, h_ref, Hi, Wi, Ci, Co);
    std::vector<float> g25r;
    d_out_w25k_ref.download(g25r);
    double max_abs = 0.0;
    bool nan_hit = false;
    for (size_t i = 0; i < n_out; ++i) {
        if (std::isnan(g25r[i]) || std::isnan(h_ref[i])) { nan_hit = true; break; }
        const double e = std::fabs(h_ref[i] - static_cast<double>(g25r[i]));
        if (e > max_abs) max_abs = e;
    }
    CHECK(!nan_hit, "w25k-bridge: ref launcher parity");
    CHECK(max_abs <= 1e-4, "w25k-bridge: ref launcher parity");

    d_in.free(); d_wt.free(); d_b.free();
    d_out_w26g.free(); d_out_w25k_opt.free(); d_out_w25k_ref.free();
}

/* ------------------------------------------------------------------ */
/* (a) Exact-integer parity sweep: BIT-EXACT vs the CPU reference.     */
/* ------------------------------------------------------------------ */

static void run_integer_case(int Hi, int Wi, int Ci, int Co, bool use_bias, uint32_t seed) {
    const int P = Hi * Wi;
    const size_t n_in = static_cast<size_t>(P) * Ci;
    const size_t n_w = static_cast<size_t>(4) * Co * Ci;   /* four parity slices */
    const size_t n_out = static_cast<size_t>(4 * P) * Co;   /* 2Hi x 2Wi x Co */

    std::vector<float> h_in, h_wt, h_b_host;
    std::vector<float> h_ref;
    fill_integer(h_in, n_in, seed);
    fill_integer(h_wt, n_w, seed ^ 0x9E3779B9u);
    if (use_bias) fill_integer(h_b_host, static_cast<size_t>(Co), seed ^ 0xC2B2AE35u);

    DevBuf d_in, d_wt, d_b, d_out;
    d_in.alloc(n_in);   d_in.upload(h_in);
    d_wt.alloc(n_w);    d_wt.upload(h_wt);
    if (use_bias) { d_b.alloc(Co); d_b.upload(h_b_host); } else { d_b.alloc(1); }  /* dummy slot */
    d_out.alloc(n_out);   /* poisoned with NaN bits by alloc() */

    ConvTArgs a{d_in.ptr, d_wt.ptr, use_bias ? d_b.ptr : nullptr, d_out.ptr, Hi, Wi, Ci, Co};
    launch_opt(a);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "int: opt kernel launch");

    cpu_reference<float>(h_in, h_wt, use_bias ? &h_b_host : nullptr, h_ref, Hi, Wi, Ci, Co);
    std::vector<float> h_gpu;
    d_out.download(h_gpu);

    double max_abs = 0.0;
    bool nan_hit = false;
    for (size_t i = 0; i < n_out; ++i) {
        if (std::isnan(h_gpu[i]) || std::isnan(h_ref[i])) { nan_hit = true; break; }
        const double e = std::fabs(static_cast<double>(h_ref[i]) - static_cast<double>(h_gpu[i]));
        if (e > max_abs) max_abs = e;
    }
    char tag[160];
    std::snprintf(tag, sizeof(tag), "int-parity %dx%d Ci=%d Co=%d b=%d",
                  Hi, Wi, Ci, Co, use_bias ? 1 : 0);
    CHECK(!nan_hit, tag);
    CHECK(max_abs == 0.0, tag);   /* TF32 is exact for these small integers */

    d_in.free(); d_wt.free(); d_b.free(); d_out.free();
}

static void run_integer_sweep() {
    struct Shape { int Hi, Wi, Ci, Co; };
    const Shape shapes[] = {
        {1, 1, 5, 7}, {7, 9, 13, 19}, {17, 19, 32, 33}, {32, 32, 16, 32},
    };
    uint32_t seed = 0xFD26C000u;
    for (const Shape& s : shapes) {
        run_integer_case(s.Hi, s.Wi, s.Ci, s.Co, false, seed += 0x9E3779B9u);   /* b=NULL */
        run_integer_case(s.Hi, s.Wi, s.Ci, s.Co, true,  seed += 0x9E3779B9u);   /* b!=NULL */
    }
}

/* ------------------------------------------------------------------ */
/* (b) Random FP32 TF32 parity vs the FP64 CPU reference.              */
/* ------------------------------------------------------------------ */

static void run_tf32_case(int Hi, int Wi, int Ci, int Co, uint32_t seed) {
    const int P = Hi * Wi;
    const size_t n_in = static_cast<size_t>(P) * Ci;
    const size_t n_w = static_cast<size_t>(4) * Co * Ci;
    const size_t n_out = static_cast<size_t>(4 * P) * Co;

    std::vector<float> h_in, h_wt, h_b;
    fill_random(h_in, n_in, seed, 1.0f);
    fill_random(h_wt, n_w, seed ^ 0x9E3779B9u, 1.0f / std::sqrt(static_cast<float>(Ci)));
    fill_random(h_b, static_cast<size_t>(Co), seed ^ 0xC2B2AE35u, 0.5f);

    DevBuf d_in, d_wt, d_b, d_out;
    d_in.alloc(n_in);   d_in.upload(h_in);
    d_wt.alloc(n_w);    d_wt.upload(h_wt);
    d_b.alloc(Co);      d_b.upload(h_b);
    d_out.alloc(n_out);   /* poisoned with NaN bits by alloc() */

    ConvTArgs a{d_in.ptr, d_wt.ptr, d_b.ptr, d_out.ptr, Hi, Wi, Ci, Co};
    launch_opt(a);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "tf32: opt kernel launch");

    std::vector<double> h_ref;
    cpu_reference<double>(h_in, h_wt, &h_b, h_ref, Hi, Wi, Ci, Co);
    std::vector<float> h_gpu;
    d_out.download(h_gpu);

    double max_abs = 0.0;
    bool nan_hit = false;
    for (size_t i = 0; i < n_out; ++i) {
        if (std::isnan(h_gpu[i]) || std::isnan(h_ref[i])) { nan_hit = true; break; }
        const double e = std::fabs(h_ref[i] - static_cast<double>(h_gpu[i]));
        if (e > max_abs) max_abs = e;
    }
    char tag[160];
    std::snprintf(tag, sizeof(tag), "tf32-parity %dx%d Ci=%d Co=%d", Hi, Wi, Ci, Co);
    CHECK(!nan_hit, tag);
    CHECK(max_abs <= 1e-2, tag);
    const double cos = cosine_sim(h_gpu, h_ref);
    CHECK(cos >= 0.999999, tag);

    d_in.free(); d_wt.free(); d_b.free(); d_out.free();
}

static void run_tf32_sweep() {
    struct Shape { int Hi, Wi, Ci, Co; };
    const Shape shapes[] = {
        {148, 148, 128, 64}, {74, 74, 256, 128}, {37, 37, 256, 256},
    };
    uint32_t seed = 0xFD26F000u;
    for (const Shape& s : shapes)
        run_tf32_case(s.Hi, s.Wi, s.Ci, s.Co, seed += 0x9E3779B9u);
}

/* ------------------------------------------------------------------ */
/* (c) NaN propagation & isolation: one tainted input pixel taints     */
/* ONLY its exact 2x2 output block (4 pixels x Co channels).           */
/* ------------------------------------------------------------------ */

static void run_nan_isolation() {
    const int Hi = 9, Wi = 11, Ci = 8, Co = 5;      /* odd non-tile shape */
    const int P = Hi * Wi;
    const size_t n_in = static_cast<size_t>(P) * Ci;
    const size_t n_w = static_cast<size_t>(4) * Co * Ci;
    const size_t n_out = static_cast<size_t>(4 * P) * Co;

    const int ny = 4, nx = 6;                       /* the single tainted pixel */

    std::vector<float> h_in, h_wt, h_b;
    fill_random(h_in, n_in, 0xFD16A000u, 1.0f);
    fill_random(h_wt, n_w, 0xA5A5F00Du, 1.0f / std::sqrt(static_cast<float>(Ci)));
    fill_random(h_b, static_cast<size_t>(Co), 0x5EED1234u, 0.5f);
    for (int ci = 0; ci < Ci; ++ci)                 /* NaN across ALL channels of ONE pixel */
        h_in[static_cast<size_t>(ny * Wi + nx) * Ci + ci] = std::nanf("");

    DevBuf d_in, d_wt, d_b, d_out;
    d_in.alloc(n_in);   d_in.upload(h_in);
    d_wt.alloc(n_w);    d_wt.upload(h_wt);
    d_b.alloc(Co);      d_b.upload(h_b);
    d_out.alloc(n_out);

    ConvTArgs a{d_in.ptr, d_wt.ptr, d_b.ptr, d_out.ptr, Hi, Wi, Ci, Co};
    launch_opt(a);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "nan: opt kernel launch");

    std::vector<float> h_gpu;
    d_out.download(h_gpu);

    const int Wo = Wi << 1;
    size_t nan_count = 0;
    bool isolation_ok = true;
    for (int oy = 0; oy < 2 * Hi && isolation_ok; ++oy) {
        for (int ox = 0; ox < Wo && isolation_ok; ++ox) {
            const bool in_block = (oy == 2 * ny || oy == 2 * ny + 1) &&
                                  (ox == 2 * nx || ox == 2 * nx + 1);
            for (int co = 0; co < Co; ++co) {
                const float v = h_gpu[(static_cast<size_t>(oy) * Wo + ox) * Co + co];
                const bool is_nan = std::isnan(v);
                if (is_nan) {
                    ++nan_count;
                    if (!in_block) { isolation_ok = false; break; }   /* leaked outside */
                    if (!nan_bit_pattern(v)) { isolation_ok = false; break; }  /* bits check */
                } else if (in_block) {
                    isolation_ok = false; break;                      /* block not fully tainted */
                }
            }
        }
    }
    CHECK(isolation_ok, "nan: taint confined to the exact 2x2 output block");
    CHECK(nan_count == static_cast<size_t>(4) * Co, "nan: exactly 4*Co tainted outputs");

    d_in.free(); d_wt.free(); d_b.free(); d_out.free();
}

/* ------------------------------------------------------------------ */
/* (d) CUDA Graph capture & replay with poisoned outputs.              */
/* ------------------------------------------------------------------ */

static void run_graph_test() {
    const int Hi = 37, Wi = 37, Ci = 64, Co = 64;
    const int P = Hi * Wi;
    const size_t n_in = static_cast<size_t>(P) * Ci;
    const size_t n_w = static_cast<size_t>(4) * Co * Ci;
    const size_t n_out = static_cast<size_t>(4 * P) * Co;

    std::vector<float> h_in, h_wt, h_b;
    fill_random(h_in, n_in, 0xFD1725Bu, 1.0f);
    fill_random(h_wt, n_w, 0xA5A5F00Du, 1.0f / std::sqrt(static_cast<float>(Ci)));
    fill_random(h_b, static_cast<size_t>(Co), 0x5EED1234u, 0.5f);

    DevBuf d_in, d_wt, d_b, d_out_eager, d_out_graph;
    d_in.alloc(n_in);   d_in.upload(h_in);
    d_wt.alloc(n_w);    d_wt.upload(h_wt);
    d_b.alloc(Co);      d_b.upload(h_b);

    ConvTArgs a{d_in.ptr, d_wt.ptr, d_b.ptr, nullptr, Hi, Wi, Ci, Co};

    /* Eager reference result. */
    d_out_eager.alloc(n_out);
    ConvTArgs ae = a; ae.out = d_out_eager.ptr;
    launch_opt(ae);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "graph: eager launch");

    /* Poison the graph output buffer with 0x7FC0DEADu BEFORE capture & replay. */
    d_out_graph.alloc(n_out);   /* alloc() poisons with NaN bits first */
    std::vector<uint32_t> poison(n_out, 0x7FC0DEADu);
    CHECK(cudaMemcpy(d_out_graph.ptr, poison.data(), n_out * sizeof(uint32_t),
                     cudaMemcpyHostToDevice) == cudaSuccess, "graph: poison write");

    /* Capture the fused-kernel launch into a graph on a DEDICATED stream:
     * the legacy default stream (0) cannot be captured -- BeginCapture(0)
     * fails and would leave `graph` null (instantiate(nullptr) crashes). */
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cudaStream_t cap = nullptr;
    CHECK(cudaStreamCreateWithFlags(&cap, cudaStreamNonBlocking) == cudaSuccess && cap != nullptr,
          "graph: create capture stream");
    ConvTArgs ac = a; ac.out = d_out_graph.ptr;
    CHECK(cudaStreamBeginCapture(cap, cudaStreamCaptureModeThreadLocal) == cudaSuccess,
          "graph: begin capture");
    launch_opt(ac, cap);
    CHECK(cudaStreamEndCapture(cap, &graph) == cudaSuccess && graph != nullptr,
          "graph: end capture");
    if (graph != nullptr) {
        CHECK(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess && exec != nullptr,
              "graph: instantiate");
    }

    /* Poison again right before replay (capture itself must not touch out). */
    CHECK(cudaMemcpy(d_out_graph.ptr, poison.data(), n_out * sizeof(uint32_t),
                     cudaMemcpyHostToDevice) == cudaSuccess, "graph: re-poison");
    {
        std::vector<uint32_t> bits(n_out);
        CHECK(cudaMemcpy(bits.data(), d_out_graph.ptr, n_out * sizeof(uint32_t),
                         cudaMemcpyDeviceToHost) == cudaSuccess, "graph: read poison");
        bool all_poisoned = true;
        for (size_t i = 0; i < n_out; ++i) if (bits[i] != 0x7FC0DEADu) { all_poisoned = false; break; }
        CHECK(all_poisoned, "graph: output poisoned before replay");
    }

    if (exec != nullptr) {
        CHECK(cudaGraphLaunch(exec, cap) == cudaSuccess, "graph: launch");
    }
    CHECK(cudaStreamSynchronize(cap) == cudaSuccess, "graph: sync after replay");

    /* Replay result must be bit-exact vs eager (raw bits incl. NaN payloads). */
    std::vector<float> g_eager, g_graph;
    d_out_eager.download(g_eager);
    d_out_graph.download(g_graph);
    bool bit_exact = (g_eager.size() == g_graph.size());
    for (size_t i = 0; bit_exact && i < g_eager.size(); ++i) {
        uint32_t be = 0, bg = 0;
        std::memcpy(&be, &g_eager[i], sizeof(be));
        std::memcpy(&bg, &g_graph[i], sizeof(bg));
        if (be != bg) bit_exact = false;
    }
    CHECK(bit_exact, "graph: replay bit-exact vs eager");

    if (exec != nullptr) cudaGraphExecDestroy(exec);
    if (graph != nullptr) cudaGraphDestroy(graph);
    if (cap != nullptr) cudaStreamDestroy(cap);
    d_in.free(); d_wt.free(); d_b.free(); d_out_eager.free(); d_out_graph.free();
}

/* ------------------------------------------------------------------ */
/* (e) Interleaved ABBA benchmark vs the verbatim FD-W25k scalar ref   */
/*     + VRAM leak check.                                              */
/* ------------------------------------------------------------------ */

struct BenchCase {
    const char* name;
    int Hi, Wi, Ci, Co;
    DevBuf in, wt, b, out_opt, out_ref;
    ConvTArgs a_opt, a_ref;
};

static bool bench_case_init(BenchCase& c, const char* name, int Hi, int Wi, int Ci, int Co) {
    const int P = Hi * Wi;
    c.name = name; c.Hi = Hi; c.Wi = Wi; c.Ci = Ci; c.Co = Co;
    std::vector<float> h_in, h_wt, h_b;
    fill_random(h_in, static_cast<size_t>(P) * Ci, static_cast<uint32_t>(Hi * 7919 + Wi), 1.0f);
    fill_random(h_wt, static_cast<size_t>(4) * Co * Ci,
                static_cast<uint32_t>(Ci * 104729 + Co), 1.0f / std::sqrt(static_cast<float>(Ci)));
    fill_random(h_b, static_cast<size_t>(Co), static_cast<uint32_t>(Co * 15485863u), 0.5f);

    c.in.alloc(static_cast<size_t>(P) * Ci); c.in.upload(h_in);
    c.wt.alloc(static_cast<size_t>(4) * Co * Ci); c.wt.upload(h_wt);
    c.b.alloc(Co); c.b.upload(h_b);
    c.out_opt.alloc(static_cast<size_t>(4 * P) * Co);
    c.out_ref.alloc(static_cast<size_t>(4 * P) * Co);

    c.a_opt = {c.in.ptr, c.wt.ptr, c.b.ptr, c.out_opt.ptr, Hi, Wi, Ci, Co};
    c.a_ref = c.a_opt; c.a_ref.out = c.out_ref.ptr;
    return c.in.ptr && c.wt.ptr && c.b.ptr && c.out_opt.ptr && c.out_ref.ptr;
}

static void bench_case_free(BenchCase& c) {
    c.in.free(); c.wt.free(); c.b.free(); c.out_opt.free(); c.out_ref.free();
}

static float time_calls(const ConvTArgs& a, void (*launch)(const ConvTArgs&, cudaStream_t), int reps) {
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
    CHECK(bench_case_init(A, "A 74x74 Ci=256 Co=128", 74, 74, 256, 128), "bench: alloc A");
    CHECK(bench_case_init(B, "B 148x148 Ci=128 Co=64", 148, 148, 128, 64), "bench: alloc B");
    if (!A.in.ptr || !B.in.ptr) { bench_case_free(A); bench_case_free(B); return; }

    const int reps = 8;
    const int rounds = 5;

    /* ONE warm-up cycle before any timing / cudaMemGetInfo assertion. */
    launch_opt(A.a_opt); launch_w25k_ref(A.a_ref);
    launch_opt(B.a_opt); launch_w25k_ref(B.a_ref);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "bench: warm-up sync");

    float bestA_opt = 1e30f, bestA_ref = 1e30f, bestB_opt = 1e30f, bestB_ref = 1e30f;

    /* Interleaved ABBA: opt(A), ref(A), ref(B), opt(B) per round so any
     * clock/thermal drift hits both kernels of a pair equally. */
    for (int r = 0; r < rounds; ++r) {
        const float tAo = time_calls(A.a_opt, launch_opt, reps);
        const float tAr = time_calls(A.a_ref, launch_w25k_ref, reps);
        const float tBr = time_calls(B.a_ref, launch_w25k_ref, reps);
        const float tBo = time_calls(B.a_opt, launch_opt, reps);
        bestA_opt = std::min(bestA_opt, tAo); bestA_ref = std::min(bestA_ref, tAr);
        bestB_opt = std::min(bestB_opt, tBo); bestB_ref = std::min(bestB_ref, tBr);
    }

    const double spA = static_cast<double>(bestA_ref) / static_cast<double>(bestA_opt);
    const double spB = static_cast<double>(bestB_ref) / static_cast<double>(bestB_opt);
    std::printf("ABBA bench A (%s): w25k-ref %.3f ms vs TF32 %.3f ms -> speedup %.2fx\n",
                A.name, bestA_ref, bestA_opt, spA);
    std::printf("ABBA bench B (%s): w25k-ref %.3f ms vs TF32 %.3f ms -> speedup %.2fx\n",
                B.name, bestB_ref, bestB_opt, spB);
    CHECK(spA >= 1.50, "bench: speedup A >= 1.50x");
    CHECK(spB >= 1.50, "bench: speedup B >= 1.50x");

    /* Sanity: TF32 and verbatim FD-W25k scalar outputs must agree on the bench
     * shapes too (!nan_hit, max_abs <= 1e-2). */
    launch_opt(A.a_opt); launch_w25k_ref(A.a_ref);
    launch_opt(B.a_opt); launch_w25k_ref(B.a_ref);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "bench: final sync");
    std::vector<float> oa, ra;
    A.out_opt.download(oa); A.out_ref.download(ra);
    double maxd = 0.0;
    bool nan_hit = false;
    for (size_t i = 0; i < oa.size(); ++i) {
        if (std::isnan(oa[i]) || std::isnan(ra[i])) { nan_hit = true; break; }
        maxd = std::max(maxd, std::fabs(static_cast<double>(oa[i]) - ra[i]));
    }
    CHECK(!nan_hit, "bench: A opt-vs-w25k-ref parity");
    CHECK(maxd <= 1e-2, "bench: A opt-vs-w25k-ref parity");

    std::vector<float> ob, rb;
    B.out_opt.download(ob); B.out_ref.download(rb);
    double maxd_b = 0.0;
    bool nan_hit_b = false;
    for (size_t i = 0; i < ob.size(); ++i) {
        if (std::isnan(ob[i]) || std::isnan(rb[i])) { nan_hit_b = true; break; }
        maxd_b = std::max(maxd_b, std::fabs(static_cast<double>(ob[i]) - rb[i]));
    }
    CHECK(!nan_hit_b, "bench: B opt-vs-w25k-ref parity");
    CHECK(maxd_b <= 1e-2, "bench: B opt-vs-w25k-ref parity");

    /* 0 B VRAM leak: free-memory delta == 0 across 3 repeated cycles after the
     * warm-up above (no allocations happen inside the cycles). */
    size_t free0 = 0, total0 = 0;
    CHECK(cudaMemGetInfo(&free0, &total0) == cudaSuccess, "bench: memgetinfo base");
    bool leak_ok = true;
    for (int cyc = 0; cyc < 3 && leak_ok; ++cyc) {
        launch_opt(A.a_opt); launch_w25k_ref(A.a_ref);
        launch_opt(B.a_opt); launch_w25k_ref(B.a_ref);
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
    std::printf("== FD-W26g k_convt2x2 Pure-PTX TF32 Tensor-Core verification ==\n");
    run_w25k_bridge_sanity();
    std::printf("   w25k bridge sanity done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_integer_sweep();
    std::printf("   integer parity sweep done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_tf32_sweep();
    std::printf("   tf32/fp64 parity sweep done (fail=%d pass=%d)\n", g_fail, g_pass);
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
