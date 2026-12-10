/*
 * Ferrite-DiT Wave FD-W32g — Speed-of-Light standalone verification & ABBA benchmark suite
 * for cuda/src/fdit_flux3_ops.cu (SoL SMEM-tiled BF16 transpose + channel-batched masked Euler
 * kernels vs legacy kernels via FDIT_FLUX3_OPS_LEGACY).
 *
 * CUDA test hygiene honored throughout: host vectors NEVER reach a kernel directly (always
 * cudaMalloc + cudaMemcpyHostToDevice with explicit sizeof(T) byte counts), device output buffers
 * are poisoned before every graph capture/replay usage, the leak bench warms up once before
 * asserting cudaMemGetInfo delta == 0 across 3 repeated cycles, and NaN checks use std::isnan with
 * NaN bits compared via uint32_t (never `x != NAN`).
 */

#include "ferrite_dit_api.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

static int g_checks = 0;
static int g_fails  = 0;

#define CHECK(cond, ...) do { \
    ++g_checks; \
    if (!(cond)) { ++g_fails; std::printf("  FAIL: "); std::printf(__VA_ARGS__); std::printf("\n"); } \
} while (0)

static void set_legacy(int on) {
    ::setenv("FDIT_FLUX3_OPS_LEGACY", on ? "1" : "0", 1);
}

static float f32_bits_to_f32(uint32_t u) { float v; std::memcpy(&v, &u, sizeof(v)); return v; }
static uint32_t f32_to_bits(float v) { uint32_t u; std::memcpy(&u, &v, sizeof(u)); return u; }

/* Host FP32 -> BF16 round-to-nearest-even (matches __float2bfloat16_rn for finite inputs). */
static uint16_t host_f32_to_bf16(float v) {
    const uint32_t bits = f32_to_bits(v);
    const uint32_t lsb = (bits >> 16u) & 1u;
    const uint32_t rounded = bits + 0x7FFFu + lsb;
    return static_cast<uint16_t>(rounded >> 16u);
}

struct DevBuf {
    void* p = nullptr;
    size_t bytes = 0;
    cudaError_t alloc(size_t n) { reset(); cudaError_t e = cudaMalloc(&p, n); if (e == cudaSuccess) bytes = n; else (void)cudaGetLastError(); return e; }
    void reset() { if (p) { cudaFree(p); p = nullptr; bytes = 0; } }
    ~DevBuf() { reset(); }
    DevBuf() = default;
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
};

static void poison(void* dev, size_t bytes, unsigned char pat) {
    CHECK(cudaMemset(dev, pat, bytes * sizeof(unsigned char)) == cudaSuccess, "poison memset");
}

static void h2d(void* dst, const void* src, size_t elems, size_t esz) {
    CHECK(cudaMemcpy(dst, src, elems * esz, cudaMemcpyHostToDevice) == cudaSuccess, "H2D copy");
}

static void d2h(void* dst, const void* src, size_t elems, size_t esz) {
    CHECK(cudaMemcpy(dst, src, elems * esz, cudaMemcpyDeviceToHost) == cudaSuccess, "D2H copy");
}

static void compare_u16_exact(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b, const char* what) {
    CHECK(a.size() == b.size(), "%s size", what);
    size_t bad = 0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) { ++bad; if (bad == 1) std::printf("  FAIL: %s first diff at %zu: %04x vs %04x\n", what, i, a[i], b[i]); }
    }
    CHECK(bad == 0, "%s mismatches %zu", what, bad);
}

static void compare_u32_exact(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b, const char* what) {
    CHECK(a.size() == b.size(), "%s size", what);
    size_t bad = 0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) { ++bad; if (bad == 1) std::printf("  FAIL: %s first diff at %zu: %08x vs %08x\n", what, i, a[i], b[i]); }
    }
    CHECK(bad == 0, "%s mismatches %zu", what, bad);
}

/* NaN hygiene: std::isnan classification must agree and NaN payload bits must match via uint32_t. */
static void check_nan_hygiene(const std::vector<float>& a, const std::vector<float>& b, const char* what) {
    size_t nan_a = 0, mismatch = 0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        const bool na = std::isnan(a[i]), nb = std::isnan(b[i]);
        if (na) ++nan_a;
        if (na != nb || (na && f32_to_bits(a[i]) != f32_to_bits(b[i]))) ++mismatch;
    }
    CHECK(mismatch == 0, "%s NaN hygiene mismatches %zu (nan_a=%zu)", what, mismatch, nan_a);
}

/* ------------------------------------------------------------------ Host fillers */

static const uint16_t kSpecialBf16[8] = {
    0x7FC0u, 0xFFC0u, /* quiet NaN +/- */
    0x0001u, 0x8001u, /* subnormal +/- */
    0x7F80u, 0xFF80u, /* Inf +/- */
    0x7F7Fu, 0x0080u  /* max normal, min subnormal */
};

static void fill_transpose_host(std::vector<uint16_t>& v, int32_t rows, int32_t cols) {
    v.resize(static_cast<size_t>(rows) * cols);
    uint32_t s = 0x12345678u;
    for (size_t i = 0; i < v.size(); ++i) {
        s = s * 1664525u + 1013904223u;
        if ((i % 997u) == 0u) {
            v[i] = kSpecialBf16[(i / 997u) & 7u]; /* hostile bit patterns round-trip via raw copy */
        } else {
            const float t = static_cast<float>(s >> 8u) * (1.0f / 16777216.0f);
            v[i] = host_f32_to_bf16((t - 0.5f) * 6.0f);
        }
    }
}

/* ------------------------------------------------------------------ Transpose parity */

static void test_transpose_parity(int32_t rows, int32_t cols) {
    char tag[64]; std::snprintf(tag, sizeof(tag), "transpose %dx%d", rows, cols);
    const size_t n = static_cast<size_t>(rows) * cols;
    std::vector<uint16_t> hin(n), hexp(n);
    fill_transpose_host(hin, rows, cols);
    for (int32_t r = 0; r < rows; ++r) {
        for (int32_t c = 0; c < cols; ++c) {
            hexp[static_cast<size_t>(c) * rows + r] = hin[static_cast<size_t>(r) * cols + c];
        }
    }

    DevBuf din, dout_a, dout_b, dout_c;
    const size_t ib = n * sizeof(uint16_t);
    din.alloc(ib); dout_a.alloc(ib); dout_b.alloc(ib); dout_c.alloc(ib);
    h2d(din.p, hin.data(), n, sizeof(uint16_t));

    /* Legacy reference run (poisoned output first -> no stale data can masquerade as a hit). */
    set_legacy(1);
    poison(dout_a.p, ib, 0xDE);
    CHECK(fdit_transpose_2d_bf16(din.p, dout_a.p, rows, cols, nullptr) == cudaSuccess, "legacy rc");
    std::vector<uint16_t> oa(n), ob(n), oc(n);
    d2h(oa.data(), dout_a.p, n, sizeof(uint16_t));
    compare_u16_exact(oa, hexp, "legacy vs host expected");

    /* SoL run on a freshly poisoned buffer. */
    set_legacy(0);
    poison(dout_b.p, ib, 0xAD);
    CHECK(fdit_transpose_2d_bf16(din.p, dout_b.p, rows, cols, nullptr) == cudaSuccess, "sol rc");
    d2h(ob.data(), dout_b.p, n, sizeof(uint16_t));
    compare_u16_exact(ob, hexp, "sol vs host expected 0-BIT-DIFF");
    compare_u16_exact(ob, oa, "sol vs legacy 0-BIT-DIFF");

    /* Determinism: second SoL run into another poisoned buffer must be bit-identical. */
    poison(dout_c.p, ib, 0x5C);
    CHECK(fdit_transpose_2d_bf16(din.p, dout_c.p, rows, cols, nullptr) == cudaSuccess, "sol rc det");
    d2h(oc.data(), dout_c.p, n, sizeof(uint16_t));
    compare_u16_exact(oc, ob, "sol determinism");

    /* CUDA graph capture + poisoned replay (output depends only on the fixed input). */
    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) { CHECK(false, "stream create"); return; }
    cudaGraph_t graph = nullptr; cudaGraphExec_t exec = nullptr;
    set_legacy(0);
    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { CHECK(false, "begin capture"); }
    else if (fdit_transpose_2d_bf16(din.p, dout_b.p, rows, cols, stream) != cudaSuccess ||
             cudaStreamEndCapture(stream, &graph) != cudaSuccess || graph == nullptr) {
        CHECK(false, "end capture");
        (void)cudaStreamEndCapture(stream, &graph);
    } else if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != cudaSuccess) {
        CHECK(false, "instantiate");
    } else {
        std::vector<uint16_t> snap(n);
        poison(dout_b.p, ib, 0x11);
        CHECK(cudaGraphLaunch(exec, stream) == cudaSuccess, "graph launch snap");
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "graph sync snap");
        d2h(snap.data(), dout_b.p, n, sizeof(uint16_t));
        compare_u16_exact(snap, hexp, "graph snapshot vs host expected");
        for (int rep = 0; rep < 3; ++rep) {
            poison(dout_b.p, ib, static_cast<unsigned char>(0x20 + rep));
            CHECK(cudaGraphLaunch(exec, stream) == cudaSuccess, "graph replay %d", rep);
            CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "graph replay sync %d", rep);
            std::vector<uint16_t> cur(n);
            d2h(cur.data(), dout_b.p, n, sizeof(uint16_t));
            compare_u16_exact(cur, snap, "graph replay 0-BIT-DIFF");
        }
    }
    if (exec) cudaGraphExecDestroy(exec);
    if (graph) cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
}

/* ------------------------------------------------------------------ Masked Euler parity */

struct EulerCfg {
    int32_t channels, hw;
    bool detail, noise, xnext;
    int mask_mode; /* 0 mixed, 1 all-active, 2 all-locked, 3 all-fractional, 4 all-NaN */
    float dt, next_sigma;
    const char* name;
};

static float euler_mask_value(int mask_mode, int32_t p, float dt, float next_sigma) {
    const float step_span = fmaxf(-dt, 0.0f);
    const float cur_sigma = next_sigma + step_span;
    switch (mask_mode) {
        case 0:
            switch (p % 6) {
                case 0: return -1.0f;                                    /* locked: m <= 0 */
                case 1: return std::numeric_limits<float>::quiet_NaN();  /* locked: NaN mask */
                case 2: return next_sigma - 0.1f;                        /* locked: next_sigma >= m */
                case 3: return next_sigma + 0.5f * step_span;            /* fractional blend */
                case 4: return cur_sigma + 1.0f;                         /* fully active */
                default: return next_sigma + 0.25f * step_span;          /* fractional blend */
            }
        case 1: return cur_sigma + 5.0f;                 /* fully active everywhere */
        case 2: return -2.0f;                           /* locked everywhere */
        case 3: return next_sigma + 0.5f * step_span;   /* fractional everywhere */
        default: return std::numeric_limits<float>::quiet_NaN(); /* NaN everywhere */
    }
}

struct EulerHost {
    std::vector<float> x, dm, dtm;
    std::vector<uint16_t> vel, vd, xs, no;
};

static void fill_euler_host(EulerHost& h, const EulerCfg& c) {
    const int64_t total = static_cast<int64_t>(c.channels) * c.hw;
    h.x.resize(static_cast<size_t>(total));
    h.vel.resize(static_cast<size_t>(total));
    h.vd.resize(static_cast<size_t>(total));
    h.xs.resize(static_cast<size_t>(total));
    h.no.resize(static_cast<size_t>(total));
    h.dm.resize(c.hw);
    h.dtm.resize(c.hw);
    uint32_t s = 0xC0FFEEu;
    auto rnd = [&]() { s = s * 1664525u + 1013904223u; return static_cast<float>(s >> 8u) * (1.0f / 16777216.0f); };
    for (int64_t i = 0; i < total; ++i) {
        h.x[static_cast<size_t>(i)] = (rnd() - 0.5f) * 4.0f;
        h.vel[static_cast<size_t>(i)] = host_f32_to_bf16((rnd() - 0.5f) * 2.0f);
        h.vd[static_cast<size_t>(i)] = host_f32_to_bf16((rnd() - 0.5f) * 2.0f);
        h.xs[static_cast<size_t>(i)] = host_f32_to_bf16((rnd() - 0.5f) * 4.0f);
        h.no[static_cast<size_t>(i)] = host_f32_to_bf16(rnd() - 0.5f);
    }
    for (int32_t p = 0; p < c.hw; ++p) {
        h.dm[p] = euler_mask_value(c.mask_mode, p, c.dt, c.next_sigma);
        const float t = rnd();
        h.dtm[p] = (p % 4u == 0u) ? std::min(1.0f, std::max(0.0f, t)) : ((p % 4u == 1u) ? -0.5f : ((p % 4u == 2u) ? 1.5f : t));
    }
}

struct EulerSide {
    DevBuf x, vel, vd, dtm, xs, no, dm, xn;
    void alloc(const EulerHost& h) {
        const int64_t total = static_cast<int64_t>(h.x.size());
        x.alloc(static_cast<size_t>(total) * sizeof(float));
        vel.alloc(static_cast<size_t>(total) * sizeof(uint16_t));
        vd.alloc(static_cast<size_t>(total) * sizeof(uint16_t));
        xs.alloc(static_cast<size_t>(total) * sizeof(uint16_t));
        no.alloc(static_cast<size_t>(total) * sizeof(uint16_t));
        dm.alloc(h.dm.size() * sizeof(float));
        dtm.alloc(h.dtm.size() * sizeof(float));
        xn.alloc(static_cast<size_t>(total) * sizeof(uint16_t));
        h2d(x.p, h.x.data(), h.x.size(), sizeof(float));
        h2d(vel.p, h.vel.data(), h.vel.size(), sizeof(uint16_t));
        h2d(vd.p, h.vd.data(), h.vd.size(), sizeof(uint16_t));
        h2d(dtm.p, h.dtm.data(), h.dtm.size(), sizeof(float));
        h2d(xs.p, h.xs.data(), h.xs.size(), sizeof(uint16_t));
        h2d(no.p, h.no.data(), h.no.size(), sizeof(uint16_t));
        h2d(dm.p, h.dm.data(), h.dm.size(), sizeof(float));
    }
};

static int run_euler(const EulerCfg& c, EulerSide& s, cudaStream_t stream) {
    return fdit_euler_step_masked_f32_bf16(
        static_cast<float*>(s.x.p), s.vel.p,
        c.detail ? static_cast<const void*>(s.vd.p) : nullptr,
        c.detail ? static_cast<const float*>(s.dtm.p) : nullptr,
        s.xs.p, c.noise ? s.no.p : nullptr,
        static_cast<const float*>(s.dm.p),
        c.xnext ? s.xn.p : nullptr,
        c.dt, c.next_sigma, c.channels, c.hw, stream);
}

static void test_euler_parity(const EulerCfg& c) {
    const int64_t total = static_cast<int64_t>(c.channels) * c.hw;
    EulerHost h; fill_euler_host(h, c);
    EulerSide a, b;
    a.alloc(h); b.alloc(h);

    /* Legacy reference. */
    set_legacy(1);
    poison(a.xn.p, static_cast<size_t>(total) * sizeof(uint16_t), 0xDE);
    CHECK(run_euler(c, a, nullptr) == 0, "legacy rc %s", c.name);
    std::vector<uint32_t> xa(total), xb(total);
    std::vector<uint16_t> na(total), nb(total);
    d2h(xa.data(), a.x.p, xa.size(), sizeof(uint32_t));
    if (c.xnext) d2h(na.data(), a.xn.p, na.size(), sizeof(uint16_t));

    /* SoL run on independently poisoned buffers. */
    set_legacy(0);
    poison(b.xn.p, static_cast<size_t>(total) * sizeof(uint16_t), 0xAD);
    CHECK(run_euler(c, b, nullptr) == 0, "sol rc %s", c.name);
    d2h(xb.data(), b.x.p, xb.size(), sizeof(uint32_t));
    if (c.xnext) d2h(nb.data(), b.xn.p, nb.size(), sizeof(uint16_t));

    compare_u32_exact(xb, xa, "euler x_f32 0-BIT-DIFF");
    if (c.xnext) compare_u16_exact(nb, na, "euler x_next_bf16 0-BIT-DIFF");

    /* NaN hygiene: classification + payload bits via uint32_t (never `x != NAN`). */
    std::vector<float> fa(static_cast<size_t>(total)), fb(static_cast<size_t>(total));
    for (int64_t i = 0; i < total; ++i) { fa[static_cast<size_t>(i)] = f32_bits_to_f32(xa[static_cast<size_t>(i)]); fb[static_cast<size_t>(i)] = f32_bits_to_f32(xb[static_cast<size_t>(i)]); }
    check_nan_hygiene(fa, fb, "euler NaN hygiene");

    /* Determinism: second SoL run must be bit-identical (x_f32 is in-place: restore the pristine input first). */
    h2d(b.x.p, h.x.data(), h.x.size(), sizeof(float));
    poison(b.xn.p, static_cast<size_t>(total) * sizeof(uint16_t), 0x5C);
    CHECK(run_euler(c, b, nullptr) == 0, "sol rc det %s", c.name);
    std::vector<uint32_t> xc(total);
    d2h(xc.data(), b.x.p, xc.size(), sizeof(uint32_t));
    compare_u32_exact(xc, xb, "euler determinism");
    if (c.xnext) {
        std::vector<uint16_t> nc(total);
        d2h(nc.data(), b.xn.p, nc.size(), sizeof(uint16_t));
        compare_u16_exact(nc, nb, "euler x_next determinism");
    }

    /* CUDA graph capture + poisoned replay (x_f32 is in-place: re-upload the pristine input each rep). */
    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) { CHECK(false, "stream create"); return; }
    cudaGraph_t graph = nullptr; cudaGraphExec_t exec = nullptr;
    set_legacy(0);
    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { CHECK(false, "begin capture"); }
    else if (run_euler(c, b, stream) != cudaSuccess || cudaStreamEndCapture(stream, &graph) != cudaSuccess || graph == nullptr) {
        CHECK(false, "end capture");
        (void)cudaStreamEndCapture(stream, &graph);
    } else if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != cudaSuccess) {
        CHECK(false, "instantiate");
    } else {
        std::vector<uint32_t> snap_x(total);
        std::vector<uint16_t> snap_n(total);
        h2d(b.x.p, h.x.data(), h.x.size(), sizeof(float));
        poison(b.xn.p, static_cast<size_t>(total) * sizeof(uint16_t), 0x11);
        CHECK(cudaGraphLaunch(exec, stream) == cudaSuccess, "graph launch snap");
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "graph sync snap");
        d2h(snap_x.data(), b.x.p, snap_x.size(), sizeof(uint32_t));
        if (c.xnext) d2h(snap_n.data(), b.xn.p, snap_n.size(), sizeof(uint16_t));
        compare_u32_exact(snap_x, xb, "graph snapshot x_f32");
        for (int rep = 0; rep < 3; ++rep) {
            h2d(b.x.p, h.x.data(), h.x.size(), sizeof(float)); /* restore in-place input */
            poison(b.xn.p, static_cast<size_t>(total) * sizeof(uint16_t), static_cast<unsigned char>(0x20 + rep));
            CHECK(cudaGraphLaunch(exec, stream) == cudaSuccess, "graph replay %d", rep);
            CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "graph replay sync %d", rep);
            std::vector<uint32_t> cur_x(total);
            d2h(cur_x.data(), b.x.p, cur_x.size(), sizeof(uint32_t));
            compare_u32_exact(cur_x, snap_x, "graph replay x_f32 0-BIT-DIFF");
            if (c.xnext) {
                std::vector<uint16_t> cur_n(total);
                d2h(cur_n.data(), b.xn.p, cur_n.size(), sizeof(uint16_t));
                compare_u16_exact(cur_n, snap_n, "graph replay x_next 0-BIT-DIFF");
            }
        }
    }
    if (exec) cudaGraphExecDestroy(exec);
    if (graph) cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
}

/* ------------------------------------------------------------------ VRAM leak audit */

static void test_vram_leak_audit() {
    std::printf("[vram leak audit]\n");
    const int32_t tr = 2048, tc = 2048;
    const int32_t ch = 128, hw = 4096;
    EulerCfg ec; ec.channels = ch; ec.hw = hw; ec.detail = true; ec.noise = true; ec.xnext = true;
    ec.mask_mode = 0; ec.dt = -0.48f; ec.next_sigma = 0.48f; ec.name = "leak";

    auto cycle = [&]() {
        std::vector<uint16_t> hin(static_cast<size_t>(tr) * tc);
        fill_transpose_host(hin, tr, tc);
        EulerHost h; fill_euler_host(h, ec);
        DevBuf din, dout;
        const size_t tib = hin.size() * sizeof(uint16_t);
        din.alloc(tib); dout.alloc(tib);
        h2d(din.p, hin.data(), hin.size(), sizeof(uint16_t));
        set_legacy(0);
        (void)fdit_transpose_2d_bf16(din.p, dout.p, tr, tc, nullptr);
        EulerSide s; s.alloc(h);
        (void)run_euler(ec, s, nullptr);
        std::vector<uint16_t> back(hin.size());
        d2h(back.data(), dout.p, back.size(), sizeof(uint16_t));
        din.reset(); dout.reset(); s.x.reset(); s.vel.reset(); s.vd.reset(); s.dtm.reset(); s.xs.reset(); s.no.reset(); s.dm.reset(); s.xn.reset();
    };

    cycle(); /* warm up once before asserting delta == 0 */
    for (int cyc = 0; cyc < 3; ++cyc) {
        size_t free_a = 0, free_b = 0, tot_a = 0, tot_b = 0;
        CHECK(cudaMemGetInfo(&free_a, &tot_a) == cudaSuccess, "memgetinfo pre %d", cyc);
        cycle();
        CHECK(cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess, "memgetinfo post %d", cyc);
        CHECK(free_a == free_b, "vram leak cycle %d: delta %lld B", cyc, (long long)(free_a - free_b));
    }
}

/* ------------------------------------------------------------------ ABBA benchmark */

template <typename Fn>
static double time_ms(cudaStream_t stream, int reps, Fn fn) {
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    fn(stream); /* warm */
    cudaEventRecord(e0, stream);
    for (int i = 0; i < reps; ++i) fn(stream);
    cudaEventRecord(e1, stream);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return static_cast<double>(ms) / reps;
}

int main() {
    std::printf("=== fdit_flux3_ops SoL transpose/euler verification suite ===\n");

    /* ---- Transpose parity: edge & large shapes incl. non-multiples of 32 and primes ---- */
    test_transpose_parity(1, 1);
    test_transpose_parity(7, 13);
    test_transpose_parity(33, 65);
    test_transpose_parity(127, 257);
    test_transpose_parity(1024, 3072);
    test_transpose_parity(4096, 4096);
    test_transpose_parity(4096, 12288);

    /* ---- Masked Euler parity: locked / fractional / active / NaN / detail / noise / odd dims ---- */
    const EulerCfg cfgs[] = {
        {17, 333,   true,  true,  true,  0, -0.48f, 0.48f, "odd dims mixed all paths"},
        {17, 333,   false, false, false, 0, -0.48f, 0.48f, "odd dims minimal no extras"},
        {128, 4096, true,  true,  true,  0, -0.48f, 0.48f, "FLUX production mixed"},
        {128, 4096, false, true,  true,  1, -0.48f, 0.48f, "FLUX fully active no detail"},
        {128, 16384,true,  false, false, 3, -0.48f, 0.48f, "FLUX fractional no noise no x_next"},
        {8, 256,    false, false, true,  2, -0.48f, 0.48f, "locked only with x_next"},
        {3, 5,      true,  true,  true,  4, -0.48f, 0.48f, "tiny NaN-everywhere"},
        {64, 1024,  false, false, true,  0, -0.48f, 0.48f, "mixed without detail/noise"},
        {128, 4096, true,  true,  true,  1, -0.25f, 0.90f, "zero-step-span edge dt=-0.25"},
    };
    for (const EulerCfg& c : cfgs) test_euler_parity(c);

    /* ---- VRAM leak audit ---- */
    test_vram_leak_audit();

    /* ---- ABBA benchmark ---- */
    {
        std::printf("\n=== ABBA benchmark (A-B-B-A x2 = 8 timed reps/mode) ===\n");
        cudaStream_t stream = nullptr;
        cudaStreamCreate(&stream);
        std::printf("%-32s %12s %12s %8s\n", "config", "legacy(ms)", "sol(ms)", "speedup");

        /* Transpose benches on the two largest shapes. */
        const int32_t tshapes[2][2] = {{4096, 4096}, {4096, 12288}};
        for (int k = 0; k < 2; ++k) {
            const int32_t rows = tshapes[k][0], cols = tshapes[k][1];
            std::vector<uint16_t> hin(static_cast<size_t>(rows) * cols);
            fill_transpose_host(hin, rows, cols);
            DevBuf din, dout;
            const size_t ib = hin.size() * sizeof(uint16_t);
            din.alloc(ib); dout.alloc(ib);
            h2d(din.p, hin.data(), hin.size(), sizeof(uint16_t));
            auto runT = [&](int legacy_on) { return [&, legacy_on](cudaStream_t s) {
                set_legacy(legacy_on != 0);
                (void)fdit_transpose_2d_bf16(din.p, dout.p, rows, cols, s);
            }; };
            double a1 = time_ms(stream, 4, runT(1)), b1 = time_ms(stream, 4, runT(0));
            double b2 = time_ms(stream, 4, runT(0)), a2 = time_ms(stream, 4, runT(1));
            char name[64]; std::snprintf(name, sizeof(name), "transpose %dx%d", rows, cols);
            std::printf("%-32s %12.3f %12.3f %8.3f\n", name, std::min(a1,a2), std::min(b1,b2), std::min(a1,a2)/std::min(b1,b2));
        }

        /* Masked Euler benches on FLUX production dims. */
        const int32_t ehw[2] = {4096, 16384};
        for (int k = 0; k < 2; ++k) {
            EulerCfg ec; ec.channels = 128; ec.hw = ehw[k]; ec.detail = true; ec.noise = true; ec.xnext = true;
            ec.mask_mode = 0; ec.dt = -0.48f; ec.next_sigma = 0.48f; ec.name = "bench";
            EulerHost h; fill_euler_host(h, ec);
            EulerSide s; s.alloc(h);
            auto runE = [&](int legacy_on) { return [&, legacy_on](cudaStream_t st) {
                set_legacy(legacy_on != 0);
                (void)run_euler(ec, s, st);
            }; };
            double a1 = time_ms(stream, 4, runE(1)), b1 = time_ms(stream, 4, runE(0));
            double b2 = time_ms(stream, 4, runE(0)), a2 = time_ms(stream, 4, runE(1));
            char name[64]; std::snprintf(name, sizeof(name), "euler_masked 128x%d", ehw[k]);
            std::printf("%-32s %12.3f %12.3f %8.3f\n", name, std::min(a1,a2), std::min(b1,b2), std::min(a1,a2)/std::min(b1,b2));
        }
        cudaStreamDestroy(stream);
    }

    set_legacy(0);
    std::printf("SUMMARY: %d checks, %d failures -> %s\n", g_checks, g_fails, g_fails == 0 ? "PASS" : "FAIL");
    return g_fails == 0 ? 0 : 1;
}
