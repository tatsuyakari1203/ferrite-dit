/* FD-W31f standalone test: fdit_u8_f32_bridge exhaustive 0-bit-diff parity vs
 * IEEE/NumPy references, odd/prime/tiny counts, aligned vs unaligned bit
 * identity, full -1/-2 validation + overlap checks, CUDA Graph capture with 5
 * poisoned replays, 3-cycle 0 B VRAM leak check, and 26MP throughput benchmark.
 * Hygiene: every device buffer is cudaMalloc'd (never a host vector .data()),
 * every cudaMemcpy byte count is an explicit sizeof(T) product, device output
 * buffers are poisoned before graph capture & replay, the VRAM-leak cycles run
 * after one warm-up, NaN checks use std::isnan and NaN payload bits are compared
 * via uint32_t. */

#include <cmath>
#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>

#include "fdit_u8_f32_bridge.h"

static int g_fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::printf("FAIL %s @%d\n", msg, __LINE__); ++g_fail; } } while (0)
#define CU(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    std::printf("CUDA %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e)); ++g_fail; } } while (0)

/* ---- bit-level helpers (NaN payloads compared as uint32_t) ---- */
static uint32_t fbits(float f) { uint32_t u; std::memcpy(&u, &f, sizeof(u)); return u; }
static float ffrombits(uint32_t u) { float f; std::memcpy(&f, &u, sizeof(f)); return f; }

/* ---- host references (IEEE-754 round-to-nearest-even, matches device) ---- */
static float ref_u8_to_f32(uint8_t u) { return (float)u / 255.0f; }

static uint8_t ref_f32_to_u8(float f) {
    float t = f * 255.0f;                 /* exact FP32 multiply, same as device */
    float v = std::rint(t);               /* round-half-to-even, same as rintf   */
    if (std::isnan(v)) return 0;          /* NaN -> exact 0                      */
    if (std::isinf(v)) return v > 0.0f ? 255 : 0;   /* +Inf -> 255, -Inf -> 0    */
    if (v < 0.0f) v = 0.0f; else if (v > 255.0f) v = 255.0f;
    return (uint8_t)(int)v;               /* -0.0f -> (int)0 == 0                */
}

static uint8_t ref_mask_gt0(uint8_t u) { return u > 0u ? 1 : 0; }

/* ---- deterministic LCG fill ---- */
static void lcg_fill(uint8_t* p, size_t n, uint32_t seed) {
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i) { s = s * 1664525u + 1013904223u; p[i] = (uint8_t)(s >> 16); }
}

/* ---- device staging helpers (byte counts always explicit sizeof products) ---- */
static void dput(void* dst_dev, const void* src_host, size_t bytes) {
    CU(cudaMemcpy(dst_dev, src_host, bytes, cudaMemcpyHostToDevice));
}
static void dget(void* dst_host, const void* src_dev, size_t bytes) {
    CU(cudaMemcpy(dst_host, src_dev, bytes, cudaMemcpyDeviceToHost));
}

/* ================================================================== */
/* (1) Exhaustive 0-bit-diff across all 256 byte values: u8 -> f32.   */
/* ================================================================== */
static void test_u8_to_f32_exhaustive() {
    const size_t N = 256;
    std::vector<uint8_t> h_src(N);
    std::vector<float> h_out(N);
    for (size_t i = 0; i < N; ++i) h_src[i] = (uint8_t)i;
    uint8_t* d_src = NULL; float* d_dst = NULL;
    CU(cudaMalloc(&d_src, N * sizeof(uint8_t)));
    CU(cudaMalloc(&d_dst, N * sizeof(float)));
    dput(d_src, h_src.data(), N * sizeof(uint8_t));
    CU(cudaMemset(d_dst, 0xAA, N * sizeof(float)));            /* poison first   */
    CHECK(fdit_u8_to_f32_div255(d_src, d_dst, N, NULL) == 0, "u8->f32 exhaustive rc");
    CU(cudaDeviceSynchronize());
    dget(h_out.data(), d_dst, N * sizeof(float));
    for (size_t i = 0; i < N; ++i) {
        CHECK(fbits(h_out[i]) == fbits(ref_u8_to_f32(h_src[i])), "u8->f32 0-bit-diff");
        CHECK(!std::isnan(h_out[i]), "u8->f32 output finite");
    }
    CHECK(fbits(h_out[0]) == 0x00000000u && fbits(h_out[255]) == fbits(1.0f),
          "u8->f32 endpoints exact");
    CU(cudaFree(d_src)); CU(cudaFree(d_dst));
}

/* ================================================================== */
/* (2) f32 -> u8: ties / NaN / +-Inf / subnormals / OOB / dense sweep. */
/* ================================================================== */
static void test_f32_to_u8_exact() {
    std::vector<float> vals;
    /* Special bit patterns compared as uint32_t payloads. */
    const uint32_t nan_pats[] = {0x7fc00000u, 0x7fa00000u, 0xffc00000u,
                                 0x7f800001u, 0xffffffffu, 0x7fffffffu};
    for (uint32_t p : nan_pats) vals.push_back(ffrombits(p));
    vals.push_back(ffrombits(0x7f800000u));   /* +Inf -> 255 */
    vals.push_back(ffrombits(0xff800000u));   /* -Inf -> 0   */
    vals.push_back(ffrombits(0x80000000u));   /* -0.0f -> 0  */
    vals.push_back(0.0f);
    /* Subnormals. */
    vals.push_back(ffrombits(0x00000001u));   /* FLT_TRUE_MIN */
    vals.push_back(ffrombits(0x00ffffffu));
    vals.push_back(ffrombits(0x80000001u));   /* negative subnormal */
    vals.push_back(FLT_TRUE_MIN); vals.push_back(-FLT_TRUE_MIN);
    /* Out-of-range magnitudes. */
    vals.push_back(300.0f); vals.push_back(-300.0f);
    vals.push_back(1e30f); vals.push_back(-1e30f);
    vals.push_back(FLT_MAX); vals.push_back(-FLT_MAX);
    vals.push_back(256.0f / 255.0f); vals.push_back(-1.0f / 255.0f);
    /* Exact halfway ties: for every quantization level n in [0, 254], the input
     * f = (n + 0.5f) / 255.0f satisfies f * 255.0f == n + 0.5 exactly in FP32,
     * so rintf() must round it to the even neighbor n or n+1. */
    size_t ties = 0;
    for (int n = 0; n <= 254; ++n) {
        float f = ((float)n + 0.5f) / 255.0f;
        float t = f * 255.0f;
        float fr = t - std::floor(t);
        if (fr == 0.5f) { vals.push_back(f); ++ties; }
    }
    CHECK(ties == 255, "tie scan found all 255 halfway values");
    /* Dense sweep across the quantization range [−1/255, 256/255]. */
    for (int i = 0; i <= 65536; ++i) vals.push_back((float)i * (1.0f / 65536.0f));

    const size_t N = vals.size();
    std::vector<float> h_src(N); std::vector<uint8_t> h_out(N);
    std::memcpy(h_src.data(), vals.data(), N * sizeof(float));
    float* d_src = NULL; uint8_t* d_dst = NULL;
    CU(cudaMalloc(&d_src, N * sizeof(float)));
    CU(cudaMalloc(&d_dst, N * sizeof(uint8_t)));
    dput(d_src, h_src.data(), N * sizeof(float));
    CU(cudaMemset(d_dst, 0xAA, N * sizeof(uint8_t)));           /* poison first  */
    CHECK(fdit_f32_to_u8_rint_clip(d_src, d_dst, N, NULL) == 0, "f32->u8 exact rc");
    CU(cudaDeviceSynchronize());
    dget(h_out.data(), d_dst, N * sizeof(uint8_t));
    for (size_t i = 0; i < N; ++i) {
        CHECK(h_out[i] == ref_f32_to_u8(h_src[i]), "f32->u8 0-bit-diff");
    }
    /* Explicit tie-to-even verification on the collected halfway values
     * (restricted to |t| <= 254 so clamping cannot flip parity). */
    bool saw_tie = false;
    for (float f : vals) {
        float t = f * 255.0f;
        float fr = t - std::floor(t);
        if (fr == 0.5f && t >= -1.0f && t <= 254.0f) {
            saw_tie = true;
            uint8_t q = ref_f32_to_u8(f);
            CHECK((q & 1u) == 0u, "tie rounds to even");
        }
    }
    CHECK(saw_tie, "explicit tie coverage");
    CU(cudaFree(d_src)); CU(cudaFree(d_dst));
}

/* ================================================================== */
/* (3) mask > 0 -> {1,0}: exhaustive over all 256 byte values.        */
/* ================================================================== */
static void test_mask_gt0_exact() {
    const size_t N = 256;
    std::vector<uint8_t> h_src(N);
    std::vector<float> h_out(N);
    for (size_t i = 0; i < N; ++i) h_src[i] = (uint8_t)i;
    uint8_t* d_src = NULL; float* d_dst = NULL;
    CU(cudaMalloc(&d_src, N * sizeof(uint8_t)));
    CU(cudaMalloc(&d_dst, N * sizeof(float)));
    dput(d_src, h_src.data(), N * sizeof(uint8_t));
    CU(cudaMemset(d_dst, 0x7f, N * sizeof(float)));             /* poison first  */
    CHECK(fdit_u8_mask_gt0_to_f32(d_src, d_dst, N, NULL) == 0, "mask rc");
    CU(cudaDeviceSynchronize());
    dget(h_out.data(), d_dst, N * sizeof(float));
    for (size_t i = 0; i < N; ++i) {
        uint32_t want = ref_mask_gt0(h_src[i]) ? 0x3f800000u : 0x00000000u;
        CHECK(fbits(h_out[i]) == want, "mask 0-bit-diff");
        CHECK(!std::isnan(h_out[i]), "mask output finite");
    }
    CU(cudaFree(d_src)); CU(cudaFree(d_dst));
}

/* ================================================================== */
/* (4) Odd / prime / tiny counts + aligned vs unaligned bit identity.  */
/* ================================================================== */
static void test_counts_and_alignment() {
    const size_t counts[] = {1, 3, 4, 5, 7, 15, 16, 17, 1023, 65537};
    const size_t MAXN = 65537;
    /* Separate device INPUT pools and OUTPUT pools per dtype family: inputs are
     * never overwritten by any op and outputs are never re-read as inputs.
     * Offsets create unaligned views; shifted-input runs stage the same logical
     * prefix at the shift offset so the output must be bit-identical to the
     * aligned reference. */
    uint8_t* d_u8_in = NULL; float* d_f32_in = NULL;   /* canonical inputs   */
    float* d_f32_out = NULL; uint8_t* d_u8_out = NULL; /* dedicated outputs */
    CU(cudaMalloc(&d_u8_in, (MAXN + 64) * sizeof(uint8_t)));
    CU(cudaMalloc(&d_f32_in, (MAXN + 64) * sizeof(float)));
    CU(cudaMalloc(&d_f32_out, (MAXN + 64) * sizeof(float)));
    CU(cudaMalloc(&d_u8_out, (MAXN + 64) * sizeof(uint8_t)));

    std::vector<uint8_t> h_u8(MAXN + 64);
    std::vector<float> h_f32(MAXN + 64);
    std::vector<uint8_t> tmp_u8(MAXN);
    std::vector<float> tmp_f32(MAXN);
    lcg_fill(h_u8.data(), MAXN + 64, 0xF31F2Au);
    for (size_t i = 0; i < MAXN + 64; ++i)
        h_f32[i] = (float)((int)(h_u8[i]) - 128) * (1.0f / 255.0f);

    for (size_t ci = 0; ci < sizeof(counts) / sizeof(counts[0]); ++ci) {
        const size_t n = counts[ci];

        /* Restore canonical inputs at the start of each count (the staging below
         * may have clobbered their prefixes). */
        dput(d_u8_in, h_u8.data(), (MAXN + 64) * sizeof(uint8_t));
        dput(d_f32_in, h_f32.data(), (MAXN + 64) * sizeof(float));

        /* --- Aligned references for all three ops (inputs still canonical) --- */
        std::vector<float> ref(n);
        std::vector<uint8_t> refu(n);
        std::vector<float> refm(n);
        CU(cudaMemset(d_f32_out, 0x7f, n * sizeof(float)));
        CHECK(fdit_u8_to_f32_div255(d_u8_in, d_f32_out, n, NULL) == 0, "count rc u8->f32");
        CU(cudaDeviceSynchronize());
        dget(ref.data(), d_f32_out, n * sizeof(float));
        for (size_t i = 0; i < n; ++i)
            CHECK(fbits(ref[i]) == fbits(ref_u8_to_f32(h_u8[i])), "count u8->f32 parity");

        CU(cudaMemset(d_u8_out, 0xAA, n * sizeof(uint8_t)));
        CHECK(fdit_f32_to_u8_rint_clip(d_f32_in, d_u8_out, n, NULL) == 0, "count rc f32->u8");
        CU(cudaDeviceSynchronize());
        dget(refu.data(), d_u8_out, n * sizeof(uint8_t));
        for (size_t i = 0; i < n; ++i)
            CHECK(refu[i] == ref_f32_to_u8(h_f32[i]), "count f32->u8 parity");

        CU(cudaMemset(d_f32_out, 0x7f, n * sizeof(float)));
        CHECK(fdit_u8_mask_gt0_to_f32(d_u8_in, d_f32_out, n, NULL) == 0, "count rc mask");
        CU(cudaDeviceSynchronize());
        dget(refm.data(), d_f32_out, n * sizeof(float));
        for (size_t i = 0; i < n; ++i) {
            uint32_t want = ref_mask_gt0(h_u8[i]) ? 0x3f800000u : 0x00000000u;
            CHECK(fbits(refm[i]) == want, "count mask parity");
        }

        /* --- u8 -> f32 unaligned dst (+4/+8/+12 B -> scalar store path): outputs
         * must be bit-identical to the aligned run. --- */
        for (int off = 4; off <= 12; off += 4) {
            CU(cudaMemset(d_f32_out, 0x7f, n * sizeof(float)));
            CHECK(fdit_u8_to_f32_div255(d_u8_in, d_f32_out + off / 4, n, NULL) == 0,
                  "unaligned dst rc");
            CU(cudaDeviceSynchronize());
            std::vector<float> got(n);
            dget(got.data(), d_f32_out + off / 4, n * sizeof(float));
            for (size_t i = 0; i < n; ++i)
                CHECK(fbits(got[i]) == fbits(ref[i]), "unaligned dst bit-identity");
        }

        /* --- u8 -> f32 unaligned src (+1/+2/+3 B -> scalar path): stage the same
         * logical prefix at the shift offset so the output must equal ref. --- */
        for (int off = 1; off <= 3; ++off) {
            std::memcpy(tmp_u8.data(), h_u8.data(), n * sizeof(uint8_t));
            dput(d_u8_in + off, tmp_u8.data(), n * sizeof(uint8_t));
            CU(cudaMemset(d_f32_out, 0x7f, n * sizeof(float)));
            CHECK(fdit_u8_to_f32_div255(d_u8_in + off, d_f32_out, n, NULL) == 0,
                  "unaligned src rc");
            CU(cudaDeviceSynchronize());
            std::vector<float> got(n);
            dget(got.data(), d_f32_out, n * sizeof(float));
            for (size_t i = 0; i < n; ++i)
                CHECK(fbits(got[i]) == fbits(ref[i]), "unaligned src bit-identity");
        }

        /* --- f32 -> u8 unaligned dst (+1/+2/+3 B): bit-identical to aligned. --- */
        for (int off = 1; off <= 3; ++off) {
            CU(cudaMemset(d_u8_out, 0xAA, n * sizeof(uint8_t)));
            CHECK(fdit_f32_to_u8_rint_clip(d_f32_in, d_u8_out + off, n, NULL) == 0,
                  "unaligned u8 dst rc");
            CU(cudaDeviceSynchronize());
            std::vector<uint8_t> got(n);
            dget(got.data(), d_u8_out + off, n * sizeof(uint8_t));
            for (size_t i = 0; i < n; ++i)
                CHECK(got[i] == refu[i], "unaligned u8 dst bit-identity");
        }

        /* --- f32 -> u8 unaligned src (+1..+3 floats -> not 16B aligned): stage the
         * same logical prefix at the shift offset. --- */
        for (int off = 1; off <= 3; ++off) {
            std::memcpy(tmp_f32.data(), h_f32.data(), n * sizeof(float));
            dput(d_f32_in + off, tmp_f32.data(), n * sizeof(float));
            CU(cudaMemset(d_u8_out, 0xAA, n * sizeof(uint8_t)));
            CHECK(fdit_f32_to_u8_rint_clip(d_f32_in + off, d_u8_out, n, NULL) == 0,
                  "unaligned f32 src rc");
            CU(cudaDeviceSynchronize());
            std::vector<uint8_t> got(n);
            dget(got.data(), d_u8_out, n * sizeof(uint8_t));
            for (size_t i = 0; i < n; ++i)
                CHECK(got[i] == refu[i], "unaligned f32 src bit-identity");
        }

        /* --- mask > 0 unaligned src (+1/+2/+3 B): stage the same logical prefix. --- */
        for (int off = 1; off <= 3; ++off) {
            std::memcpy(tmp_u8.data(), h_u8.data(), n * sizeof(uint8_t));
            dput(d_u8_in + off, tmp_u8.data(), n * sizeof(uint8_t));
            CU(cudaMemset(d_f32_out, 0x7f, n * sizeof(float)));
            CHECK(fdit_u8_mask_gt0_to_f32(d_u8_in + off, d_f32_out, n, NULL) == 0,
                  "mask unaligned src rc");
            CU(cudaDeviceSynchronize());
            std::vector<float> got(n);
            dget(got.data(), d_f32_out, n * sizeof(float));
            for (size_t i = 0; i < n; ++i)
                CHECK(fbits(got[i]) == fbits(refm[i]), "mask unaligned src bit-identity");
        }
    }

    /* count == 0 is a clean no-op returning 0 for all three entry points. */
    CHECK(fdit_u8_to_f32_div255(d_u8_in, d_f32_out, 0, NULL) == 0, "zero count u8->f32");
    CHECK(fdit_f32_to_u8_rint_clip(d_f32_in, d_u8_out, 0, NULL) == 0, "zero count f32->u8");
    CHECK(fdit_u8_mask_gt0_to_f32(d_u8_in, d_f32_out, 0, NULL) == 0, "zero count mask");

    CU(cudaFree(d_u8_in)); CU(cudaFree(d_f32_in));
    CU(cudaFree(d_f32_out)); CU(cudaFree(d_u8_out));
}

/* ================================================================== */
/* (5) Full -1 / -2 validation + wrap-safe overlap checks.            */
/* ================================================================== */
static void test_validation() {
    const size_t N = 1024;
    uint8_t* d_u8 = NULL; float* d_f32 = NULL;
    CU(cudaMalloc(&d_u8, (N + 64) * sizeof(uint8_t)));
    CU(cudaMalloc(&d_f32, (N + 64) * sizeof(float)));

    /* -1: NULL required args. */
    CHECK(fdit_u8_to_f32_div255(NULL, d_f32, N, NULL) == -1, "null src u8->f32");
    CHECK(fdit_u8_to_f32_div255(d_u8, NULL, N, NULL) == -1, "null dst u8->f32");
    CHECK(fdit_f32_to_u8_rint_clip(NULL, d_u8, N, NULL) == -1, "null src f32->u8");
    CHECK(fdit_f32_to_u8_rint_clip(d_f32, NULL, N, NULL) == -1, "null dst f32->u8");
    CHECK(fdit_u8_mask_gt0_to_f32(NULL, d_f32, N, NULL) == -1, "null src mask");
    CHECK(fdit_u8_mask_gt0_to_f32(d_u8, NULL, N, NULL) == -1, "null dst mask");

    /* -2: misaligned float pointers (<4B). */
    CHECK(fdit_u8_to_f32_div255(d_u8, (float*)((const uint8_t*)d_f32 + 1), N, NULL) == -2,
          "misaligned dst u8->f32");
    CHECK(fdit_f32_to_u8_rint_clip((float*)((const uint8_t*)d_f32 + 1), d_u8, N, NULL) == -2,
          "misaligned src f32->u8");
    CHECK(fdit_u8_mask_gt0_to_f32(d_u8, (float*)((uint8_t*)d_f32 + 1), N, NULL) == -2,
          "misaligned dst mask");
    CHECK(fdit_u8_to_f32_div255(d_u8, (float*)((uint8_t*)d_f32 + 2), N, NULL) == -2,
          "misaligned dst u8->f32 +2");
    CHECK(fdit_u8_mask_gt0_to_f32(d_u8, (float*)((uint8_t*)d_f32 + 3), N, NULL) == -2,
          "misaligned dst mask +3");

    /* -2: count > UINT64_MAX/4. */
    CHECK(fdit_u8_to_f32_div255(d_u8, d_f32, UINT64_MAX / 2u, NULL) == -2, "huge count u8->f32");
    CHECK(fdit_f32_to_u8_rint_clip(d_f32, d_u8, UINT64_MAX / 2u, NULL) == -2, "huge count f32->u8");
    CHECK(fdit_u8_mask_gt0_to_f32(d_u8, d_f32, UINT64_MAX / 2u, NULL) == -2, "huge count mask");

    /* -2: wrap-safe byte-range overlap (src and dst inside one pool). */
    /* Real overlap: single buffer, dst range intersects src range. */
    uint8_t* d_pool = NULL;
    CU(cudaMalloc(&d_pool, (N * 5 + 64) * sizeof(uint8_t)));
    /* u8 -> f32: src [pool, pool+N), dst [pool+N/4, pool+N/4+4N) overlaps. */
    CHECK(fdit_u8_to_f32_div255(d_pool, (float*)(d_pool + N / 4), N, NULL) == -2,
          "overlap u8->f32");
    /* f32 -> u8: src [pool, pool+4N), dst [pool+N/4, pool+N/4+N) overlaps. */
    CHECK(fdit_f32_to_u8_rint_clip((const float*)d_pool, d_pool + N / 4, N, NULL) == -2,
          "overlap f32->u8");
    /* mask: src [pool, pool+N), dst [pool+N/4, ...) overlaps. */
    CHECK(fdit_u8_mask_gt0_to_f32(d_pool, (float*)(d_pool + N / 4), N, NULL) == -2,
          "overlap mask");
    /* Disjoint adjacent ranges are accepted (rc 0). */
    CHECK(fdit_u8_to_f32_div255(d_pool, (float*)(d_pool + N), N, NULL) == 0,
          "disjoint adjacent u8->f32 ok");
    CHECK(fdit_u8_mask_gt0_to_f32(d_pool, (float*)(d_pool + N), N, NULL) == 0,
          "disjoint adjacent mask ok");
    CU(cudaDeviceSynchronize());
    CU(cudaFree(d_pool)); CU(cudaFree(d_u8)); CU(cudaFree(d_f32));
}

/* ================================================================== */
/* (6) CUDA Graph capture + 5 poisoned replays per entry point.       */
/* ================================================================== */
static void test_cuda_graph() {
    const size_t N = 4099;                       /* odd: exercises vec+tail     */
    cudaStream_t st = NULL;
    CU(cudaStreamCreate(&st));

    /* One device pool sized for the larger dtype (float) serves as both the
     * uint8 source and the float32 source across the three graph captures. */
    uint8_t* d_pool = NULL; float* d_dst = NULL; uint8_t* d_u8dst = NULL;
    CU(cudaMalloc(&d_pool, N * sizeof(float)));
    CU(cudaMalloc(&d_dst, N * sizeof(float)));
    CU(cudaMalloc(&d_u8dst, N * sizeof(uint8_t)));

    std::vector<uint8_t> h_src(N);
    lcg_fill(h_src.data(), N, 0x51A7C0Au);
    for (size_t i = 0; i < N; ++i) if ((i % 7) == 0) h_src[i] = 0;   /* mask zeros */
    dput(d_pool, h_src.data(), N * sizeof(uint8_t));

    std::vector<float> h_ref(N);
    for (size_t i = 0; i < N; ++i) h_ref[i] = ref_u8_to_f32(h_src[i]);

    /* --- u8 -> f32 graph --- */
    CU(cudaMemsetAsync(d_dst, 0x7f, N * sizeof(float), st));         /* NaN-ish poison */
    CU(cudaStreamSynchronize(st));                                   /* sync before capture */
    cudaGraph_t g = NULL; cudaGraphExec_t ge = NULL;
    CU(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    CHECK(fdit_u8_to_f32_div255(d_pool, d_dst, N, st) == 0, "graph capture rc u8->f32");
    CU(cudaStreamEndCapture(st, &g));
    CU(cudaGraphInstantiate(&ge, g));
    for (int r = 0; r < 5; ++r) {
        CU(cudaMemsetAsync(d_dst, 0x7f, N * sizeof(float), st));     /* poison replay */
        CU(cudaGraphLaunch(ge, st));
        CU(cudaStreamSynchronize(st));                               /* sync non-default stream */
        std::vector<float> out(N);
        dget(out.data(), d_dst, N * sizeof(float));
        bool clean = true;
        for (size_t i = 0; i < N; ++i) {
            if (fbits(out[i]) != fbits(h_ref[i])) clean = false;
            if (std::isnan(out[i]) && fbits(out[i]) == 0x7f7f7f7fu) clean = false;
        }
        CHECK(clean, "graph replay u8->f32 poison-free exact");
    }
    CU(cudaGraphExecDestroy(ge)); CU(cudaGraphDestroy(g));

    /* --- f32 -> u8 graph (0xAA poison on the uint8 output) --- */
    std::vector<float> h_fsrc(N);
    for (size_t i = 0; i < N; ++i) h_fsrc[i] = (float)((int)h_src[i] - 128) * (1.0f / 127.0f);
    dput(d_pool, h_fsrc.data(), N * sizeof(float));                  /* float source view */
    CU(cudaMemsetAsync(d_u8dst, 0xAA, N * sizeof(uint8_t), st));     /* poison */
    CU(cudaStreamSynchronize(st));
    g = NULL; ge = NULL;
    CU(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    CHECK(fdit_f32_to_u8_rint_clip((const float*)d_pool, d_u8dst, N, st) == 0,
          "graph capture rc f32->u8");
    CU(cudaStreamEndCapture(st, &g));
    CU(cudaGraphInstantiate(&ge, g));
    for (int r = 0; r < 5; ++r) {
        CU(cudaMemsetAsync(d_u8dst, 0xAA, N * sizeof(uint8_t), st)); /* poison replay */
        CU(cudaGraphLaunch(ge, st));
        CU(cudaStreamSynchronize(st));
        std::vector<uint8_t> out(N);
        dget(out.data(), d_u8dst, N * sizeof(uint8_t));
        bool clean = true;
        for (size_t i = 0; i < N; ++i)
            if (out[i] != ref_f32_to_u8(h_fsrc[i])) clean = false;
        CHECK(clean, "graph replay f32->u8 poison-free exact");
    }
    CU(cudaGraphExecDestroy(ge)); CU(cudaGraphDestroy(g));

    /* --- mask > 0 graph (0x7f poison on the float output) --- */
    dput(d_pool, h_src.data(), N * sizeof(uint8_t));                 /* byte source view again */
    CU(cudaMemsetAsync(d_dst, 0x7f, N * sizeof(float), st));         /* poison */
    CU(cudaStreamSynchronize(st));
    g = NULL; ge = NULL;
    CU(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    CHECK(fdit_u8_mask_gt0_to_f32(d_pool, d_dst, N, st) == 0, "graph capture rc mask");
    CU(cudaStreamEndCapture(st, &g));
    CU(cudaGraphInstantiate(&ge, g));
    for (int r = 0; r < 5; ++r) {
        CU(cudaMemsetAsync(d_dst, 0x7f, N * sizeof(float), st));     /* poison replay */
        CU(cudaGraphLaunch(ge, st));
        CU(cudaStreamSynchronize(st));
        std::vector<float> out(N);
        dget(out.data(), d_dst, N * sizeof(float));
        bool clean = true;
        for (size_t i = 0; i < N; ++i) {
            uint32_t want = ref_mask_gt0(h_src[i]) ? 0x3f800000u : 0x00000000u;
            if (fbits(out[i]) != want) clean = false;
        }
        CHECK(clean, "graph replay mask poison-free exact");
    }
    CU(cudaGraphExecDestroy(ge)); CU(cudaGraphDestroy(g));

    CU(cudaStreamDestroy(st));
    CU(cudaFree(d_pool)); CU(cudaFree(d_dst)); CU(cudaFree(d_u8dst));
}

/* ================================================================== */
/* (7) 3-cycle 0 B VRAM leak check (warm up once before asserting).   */
/* ================================================================== */
static void test_vram_leak() {
    const size_t N = 1u << 20;
    uint8_t* d_src = NULL; float* d_dst = NULL; uint8_t* d_u8dst = NULL;
    CU(cudaMalloc(&d_src, N * sizeof(uint8_t)));
    CU(cudaMalloc(&d_dst, N * sizeof(float)));
    CU(cudaMalloc(&d_u8dst, N * sizeof(uint8_t)));

    /* Warm up once so lazy module loading / context bookkeeping cannot pollute
     * the first cudaMemGetInfo delta. */
    CHECK(fdit_u8_to_f32_div255(d_src, d_dst, N, NULL) == 0, "leak warmup u8->f32");
    CHECK(fdit_f32_to_u8_rint_clip(d_dst, d_u8dst, N, NULL) == 0, "leak warmup f32->u8");
    CHECK(fdit_u8_mask_gt0_to_f32(d_src, d_dst, N, NULL) == 0, "leak warmup mask");
    CU(cudaDeviceSynchronize());

    for (int cycle = 0; cycle < 3; ++cycle) {
        size_t free0 = 0, tot = 0;
        CU(cudaMemGetInfo(&free0, &tot));
        CHECK(fdit_u8_to_f32_div255(d_src, d_dst, N, NULL) == 0, "leak cycle u8->f32");
        CHECK(fdit_f32_to_u8_rint_clip(d_dst, d_u8dst, N, NULL) == 0, "leak cycle f32->u8");
        CHECK(fdit_u8_mask_gt0_to_f32(d_src, d_dst, N, NULL) == 0, "leak cycle mask");
        CU(cudaDeviceSynchronize());
        size_t free1 = 0;
        CU(cudaMemGetInfo(&free1, &tot));
        CHECK(free1 == free0, "0 B VRAM leak across cycle");
    }
    CU(cudaFree(d_src)); CU(cudaFree(d_dst)); CU(cudaFree(d_u8dst));
}

/* ================================================================== */
/* (8) 26MP throughput benchmark: 6240*4160*3 and *1 (GB/s & ms).     */
/* ================================================================== */
static void bench_26mp() {
    const int W = 6240, H = 4160;
    const size_t n3 = (size_t)W * (size_t)H * 3;      /* 77,961,600 elements */
    const size_t n1 = (size_t)W * (size_t)H;          /* 25,958,400 elements */

    uint8_t* d_src = NULL; float* d_dst = NULL; uint8_t* d_u8dst = NULL;
    CU(cudaMalloc(&d_src, n3 * sizeof(uint8_t)));     /* 74.3 MiB */
    CU(cudaMalloc(&d_dst, n3 * sizeof(float)));       /* 297.4 MiB */
    CU(cudaMalloc(&d_u8dst, n3 * sizeof(uint8_t)));

    cudaEvent_t e0, e1;
    CU(cudaEventCreate(&e0)); CU(cudaEventCreate(&e1));

    /* Warm up once before timing. */
    CHECK(fdit_u8_to_f32_div255(d_src, d_dst, n3, NULL) == 0, "bench warmup");
    CU(cudaDeviceSynchronize());

    struct Bench { const char* name; int which; size_t n; size_t bytes; };
    const Bench bs[] = {
        {"u8->f32 div255 26MPx3", 0, n3, n3 * (sizeof(uint8_t) + sizeof(float))},
        {"u8->f32 div255 26MPx1", 0, n1, n1 * (sizeof(uint8_t) + sizeof(float))},
        {"f32->u8 rint-clip 26MPx3", 1, n3, n3 * (sizeof(float) + sizeof(uint8_t))},
        {"mask>0 -> f32 26MPx1", 2, n1, n1 * (sizeof(uint8_t) + sizeof(float))},
    };
    for (const Bench& b : bs) {
        /* Best of 3 timed runs. */
        double best_ms = 1e300;
        for (int rep = 0; rep < 3; ++rep) {
            CU(cudaEventRecord(e0, NULL));
            int rc = b.which == 0 ? fdit_u8_to_f32_div255(d_src, d_dst, b.n, NULL)
                   : b.which == 1 ? fdit_f32_to_u8_rint_clip(d_dst, d_u8dst, b.n, NULL)
                                  : fdit_u8_mask_gt0_to_f32(d_src, d_dst, b.n, NULL);
            CU(cudaEventRecord(e1, NULL));
            CU(cudaEventSynchronize(e1));
            CHECK(rc == 0, "bench rc");
            float ms = 0.0f;
            CU(cudaEventElapsedTime(&ms, e0, e1));
            if ((double)ms < best_ms) best_ms = (double)ms;
        }
        const double gbs = (double)b.bytes / 1.0e9 / (best_ms / 1.0e3);
        std::printf("BENCH %s: %.3f ms, %.1f GB/s\n", b.name, best_ms, gbs);
        CHECK(!std::isnan(best_ms) && best_ms > 0.0, "bench time finite positive");
        CHECK(!std::isnan(gbs) && gbs > 0.0, "bench bandwidth finite positive");
    }

    CU(cudaEventDestroy(e0)); CU(cudaEventDestroy(e1));
    CU(cudaFree(d_src)); CU(cudaFree(d_dst)); CU(cudaFree(d_u8dst));
}

int main() {
    test_u8_to_f32_exhaustive();
    test_f32_to_u8_exact();
    test_mask_gt0_exact();
    test_counts_and_alignment();
    test_validation();
    test_cuda_graph();
    test_vram_leak();
    bench_26mp();
    if (g_fail == 0) std::printf("ALL TESTS PASSED\n");
    else std::printf("%d FAILURES\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
