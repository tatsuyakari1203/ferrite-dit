/*
 * Ferrite-DiT Phase E — Zero-Dependency High-Speed Fused-Epilogue IMMA GEMMs (sm_86 + sm_120).
 *
 * Includes:
 *   1. fdit_launch_int8_gemm_fused_bf16 : INT8 x INT8 -> fused (sx*sw) [+ residual] -> BF16
 *        - BM=128, BN=128, BK=64, 8 warps (256 thr), 3-stage cp.async.cg (.L2::128B)
 *        - Software-pipelined ldmatrix.x4 B-fragment prefetch (hides LDSM latency behind 4x IMMA!)
 *        - SMEM-staged coalesced uint4 (16-B / 8-BF16) epilogue reusing dead s_a+s_b (0 extra SMEM!)
 *   2. fdit_w4a8_gemm_bf16 : Fused IN-REGISTER 4-bit Lloyd-Max W4A8 unpack + IMMA INT8 GEMM!
 *   3. fdit_w6a8_gemm_bf16 : Fused IN-REGISTER 6-bit uniform W6A8 unpack + IMMA INT8 GEMM!
 *        - Both eliminate the 54-96 MiB d_w_unpack global DRAM round-trip completely!
 *        - Overlaps packed weight loads (2x / 1.33x smaller than INT8!) with 32 IMMA ops/K-tile!
 *        - Bit-exact match to unpack_w{4,6}a8_g16 + fdit_int8_gemm_bf16 (FP8 E4M3 NaN-safe).
 */
#include "ferrite_dit_api.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <atomic>

namespace {

constexpr int kGM = 128;
constexpr int kGN = 128;
constexpr int kGK = 64;
constexpr int kStages = 3;

static __device__ __forceinline__ int swz4(int r, int c16) {
    return c16 ^ ((r >> 1) & 3);
}

static __device__ __forceinline__ int8_t q_i8_safe(float v, float s) {
    float x = v * s;
    if (!isfinite(x)) return 0;
    x = fminf(fmaxf(rintf(x), -127.0f), 127.0f);
    return static_cast<int8_t>(static_cast<int>(x));
}

/* Branchless bit-exact FP8 E4M3FN -> FP32 (verified across all 256 codes against __nv_cvt_fp8_to_halfraw). */
static __device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
    uint32_t sign = static_cast<uint32_t>(b & 0x80u) << 24;
    uint32_t mag  = static_cast<uint32_t>(b & 0x7Fu);
    float f_norm = __uint_as_float(sign | ((mag + 960u) << 20));
    float f_sub  = __uint_as_float(sign | 0x3B000000u) * static_cast<float>(mag);
    float f = (mag < 8u) ? f_sub : f_norm;
    if (mag == 127u) f = __uint_as_float(sign | 0x7FC00000u);
    return f;
}

static __device__ __forceinline__ int32_t cvt_rni_clamp_i8(float x) {
    x = fminf(fmaxf(x, -127.0f), 127.0f);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    int32_t iv;
    asm("cvt.rni.s32.f32 %0, %1;" : "=r"(iv) : "f"(x));
    return iv;
#else
    return static_cast<int32_t>(rintf(x));
#endif
}

static __device__ __forceinline__ uint32_t pack4_i8(int32_t v0, int32_t v1, int32_t v2, int32_t v3) {
    uint32_t p01 = __byte_perm(static_cast<uint32_t>(v0), static_cast<uint32_t>(v1), 0x0040u);
    uint32_t p23 = __byte_perm(static_cast<uint32_t>(v2), static_cast<uint32_t>(v3), 0x0040u);
    return __byte_perm(p01, p23, 0x5410u);
}

static __device__ __forceinline__ uint2 ldg_u2_sched(const void* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint2 r;
    asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
    return r;
#else
    return *reinterpret_cast<const uint2*>(p);
#endif
}

static __device__ __forceinline__ uint4 ldg_u4_sched(const void* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 r;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
#else
    return *reinterpret_cast<const uint4*>(p);
#endif
}

static __device__ __forceinline__ uint32_t ldg_u16_sched(const void* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t r;
    asm volatile("ld.global.nc.u16 %0, [%1];" : "=r"(r) : "l"(p));
    return r;
#else
    return static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p));
#endif
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (__CUDA_ARCH__ < 1200)
static __device__ __forceinline__ uint4 lds_u4_sched(const uint4* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    uint4 r;
    asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(addr));
    return r;
}
#endif

static __device__ __forceinline__ void cp_async_cg_16_pred(void* smem_dst, const void* gmem_src, int pred) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_sz = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                 :: "r"(s_addr), "l"(gmem_src), "r"(src_sz) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_dst) = pred ? *reinterpret_cast<const uint4*>(gmem_src)
                                               : make_uint4(0u, 0u, 0u, 0u);
#endif
}

static __device__ __forceinline__ void cp_async_cg_16(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n"
                 :: "r"(s_addr), "l"(gmem_src) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

static __device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int kKeep>
static __device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(kKeep) : "memory");
#endif
}

static __device__ __forceinline__ void ldmatrix_x4(uint32_t r[4], const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(s_addr));
#else
    (void)smem_ptr;
    r[0] = r[1] = r[2] = r[3] = 0u;
#endif
}

static __device__ __forceinline__ void mma_m16n8k32_s8(
    int32_t d[4], const uint32_t a[4], uint32_t b0, uint32_t b1, const int32_t c[4])
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
#else
    (void)a; (void)b0; (void)b1;
    d[0] = c[0]; d[1] = c[1]; d[2] = c[2]; d[3] = c[3];
#endif
}

/* Compute 32 IMMA ops for one BK=64 stage with explicit b0..b3 register-pipelined ldmatrix prefetch
 * (eliminates bf_cur=bf_nxt MOVs and issues 2-deep B prefetch ahead of 4x IMMA; 0 spill, 2 CTAs/SM!). */
static __device__ __forceinline__ void compute_stage_bk64(
    const uint4 s_a_stage[kGM][kGK / 16],
    const uint4 s_b_stage[kGN][kGK / 16],
    int am0_r, int am1_r, int bn0_r, int ldm_c,
    int32_t acc[2][8][4])
{
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        int kc = ks * 2 + ldm_c;
        uint32_t a0[4], a1[4], b0[4], b1[4], b2[4], b3[4];
        ldmatrix_x4(a0, &s_a_stage[am0_r][swz4(am0_r, kc)]);
        ldmatrix_x4(a1, &s_a_stage[am1_r][swz4(am1_r, kc)]);
        ldmatrix_x4(b0, &s_b_stage[bn0_r +  0][swz4(bn0_r +  0, kc)]);
        ldmatrix_x4(b1, &s_b_stage[bn0_r + 16][swz4(bn0_r + 16, kc)]);

        mma_m16n8k32_s8(acc[0][0], a0, b0[0], b0[2], acc[0][0]);
        mma_m16n8k32_s8(acc[0][1], a0, b0[1], b0[3], acc[0][1]);
        mma_m16n8k32_s8(acc[1][0], a1, b0[0], b0[2], acc[1][0]);
        mma_m16n8k32_s8(acc[1][1], a1, b0[1], b0[3], acc[1][1]);

        ldmatrix_x4(b2, &s_b_stage[bn0_r + 32][swz4(bn0_r + 32, kc)]);
        mma_m16n8k32_s8(acc[0][2], a0, b1[0], b1[2], acc[0][2]);
        mma_m16n8k32_s8(acc[0][3], a0, b1[1], b1[3], acc[0][3]);
        mma_m16n8k32_s8(acc[1][2], a1, b1[0], b1[2], acc[1][2]);
        mma_m16n8k32_s8(acc[1][3], a1, b1[1], b1[3], acc[1][3]);

        ldmatrix_x4(b3, &s_b_stage[bn0_r + 48][swz4(bn0_r + 48, kc)]);
        mma_m16n8k32_s8(acc[0][4], a0, b2[0], b2[2], acc[0][4]);
        mma_m16n8k32_s8(acc[0][5], a0, b2[1], b2[3], acc[0][5]);
        mma_m16n8k32_s8(acc[1][4], a1, b2[0], b2[2], acc[1][4]);
        mma_m16n8k32_s8(acc[1][5], a1, b2[1], b2[3], acc[1][5]);

        mma_m16n8k32_s8(acc[0][6], a0, b3[0], b3[2], acc[0][6]);
        mma_m16n8k32_s8(acc[0][7], a0, b3[1], b3[3], acc[0][7]);
        mma_m16n8k32_s8(acc[1][6], a1, b3[0], b3[2], acc[1][6]);
        mma_m16n8k32_s8(acc[1][7], a1, b3[1], b3[3], acc[1][7]);
    }
}

static __device__ __forceinline__ uint32_t add_bf16x2_u32(uint32_t a, uint32_t b) {
    __nv_bfloat162 ha, hb;
    memcpy(&ha, &a, 4); memcpy(&hb, &b, 4);
    float2 fa = __bfloat1622float2(ha);
    float2 fb = __bfloat1622float2(hb);
    __nv_bfloat162 hc = __floats2bfloat162_rn(fa.x + fb.x, fa.y + fb.y);
    uint32_t u;
    memcpy(&u, &hc, 4);
    return u;
}

/* SMEM-staged coalesced uint4 (16-B = 8 BF16) epilogue reusing dead 32 KiB+ SMEM (0 extra SMEM!). */
template <bool kHasResidual>
static __device__ __forceinline__ void store_epilogue_smem_u4(
    uint32_t* s_epi_u32, /* [128][64] uint32_t = 32,768 B (128x128 BF16, 16-B aligned!) */
    const int32_t acc[2][8][4],
    const float* __restrict__ scale_x,
    const float* __restrict__ scale_w,
    const __nv_bfloat16* residual,
    __nv_bfloat16* out,
    int32_t m_base, int32_t n_base,
    int32_t M, int32_t N,
    int tid, int wm, int wn, int g, int t2)
{
    __syncthreads(); /* Ensure all warps finished reading s_a / s_b before aliasing s_epi! */

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int lr0 = wm * 32 + mi * 16 + g;
        int lr1 = lr0 + 8;
        int32_t gr0 = m_base + lr0;
        int32_t gr1 = m_base + lr1;
        float sx0 = (gr0 < M) ? scale_x[gr0] : 0.0f;
        float sx1 = (gr1 < M) ? scale_x[gr1] : 0.0f;

        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            int lc = wn * 64 + ni * 8 + t2; /* even, 0..126 */
            float2 sw2 = *reinterpret_cast<const float2*>(scale_w + n_base + lc);
            __nv_bfloat162 h0 = __floats2bfloat162_rn(
                static_cast<float>(acc[mi][ni][0]) * (sx0 * sw2.x),
                static_cast<float>(acc[mi][ni][1]) * (sx0 * sw2.y));
            __nv_bfloat162 h1 = __floats2bfloat162_rn(
                static_cast<float>(acc[mi][ni][2]) * (sx1 * sw2.x),
                static_cast<float>(acc[mi][ni][3]) * (sx1 * sw2.y));
            uint32_t u0, u1;
            memcpy(&u0, &h0, 4); memcpy(&u1, &h1, 4);
            /* XOR-swizzle on 16-B chunk avoids bank conflicts on both STS.32 and LDS.128! */
            int c16 = lc >> 3; /* 0..15 */
            int sub = (lc >> 1) & 3;
            s_epi_u32[(lr0 * 16 + (c16 ^ (lr0 & 7))) * 4 + sub] = u0;
            s_epi_u32[(lr1 * 16 + (c16 ^ (lr1 & 7))) * 4 + sub] = u1;
        }
    }
    __syncthreads();

    /* Coalesced 16-byte STG.E.128 sweep: 128*128 BF16 = 2048 uint4 = 8 uint4/thread! */
    const uint4* s_u4 = reinterpret_cast<const uint4*>(s_epi_u32);
    const int64_t N64 = static_cast<int64_t>(N);
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int idx = tid + it * 256; /* 0..2047 */
        int lr  = idx >> 4;       /* 0..127 */
        int c16 = idx & 15;       /* 0..15 (x8 BF16) */
        int32_t gr = m_base + lr;
        if (gr < M) {
            uint4 v = s_u4[lr * 16 + (c16 ^ (lr & 7))];
            int64_t goff = static_cast<int64_t>(gr) * N64 + n_base + (c16 << 3);
            if constexpr (kHasResidual) {
                uint4 r = *reinterpret_cast<const uint4*>(residual + goff);
                v.x = add_bf16x2_u32(v.x, r.x);
                v.y = add_bf16x2_u32(v.y, r.y);
                v.z = add_bf16x2_u32(v.z, r.z);
                v.w = add_bf16x2_u32(v.w, r.w);
            }
            *reinterpret_cast<uint4*>(out + goff) = v;
        }
    }
}

/* Fallback 4-byte epilogue when out/residual is only 4-byte aligned (not 16-byte aligned).
 * SMEM-staged uint32 sweep reusing dead s_a/s_b (0 extra SMEM) -> zero register spill. */
template <bool kHasResidual>
static __device__ __forceinline__ void store_epilogue_u32(
    uint32_t* s_epi_u32, /* [128][64] uint32_t = 32,768 B */
    const int32_t acc[2][8][4],
    const float* __restrict__ scale_x,
    const float* __restrict__ scale_w,
    const __nv_bfloat16* residual,
    __nv_bfloat16* out,
    int32_t m_base, int32_t n_base,
    int32_t M, int32_t N,
    int tid, int wm, int wn, int g, int t2)
{
    __syncthreads(); /* Ensure all warps finished reading s_a / s_b before aliasing s_epi! */

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int lr0 = wm * 32 + mi * 16 + g;
        int lr1 = lr0 + 8;
        int32_t gr0 = m_base + lr0;
        int32_t gr1 = m_base + lr1;
        float sx0 = (gr0 < M) ? scale_x[gr0] : 0.0f;
        float sx1 = (gr1 < M) ? scale_x[gr1] : 0.0f;
        const int b0 = lr0 * 64, x0 = (lr0 & 7); /* precomputed row base + swizzle key */
        const int b1 = lr1 * 64, x1 = (lr1 & 7);

        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            int lc = wn * 64 + ni * 8 + t2; /* even, 0..126 */
            float2 sw2 = *reinterpret_cast<const float2*>(scale_w + n_base + lc);
            __nv_bfloat162 h0 = __floats2bfloat162_rn(
                static_cast<float>(acc[mi][ni][0]) * (sx0 * sw2.x),
                static_cast<float>(acc[mi][ni][1]) * (sx0 * sw2.y));
            __nv_bfloat162 h1 = __floats2bfloat162_rn(
                static_cast<float>(acc[mi][ni][2]) * (sx1 * sw2.x),
                static_cast<float>(acc[mi][ni][3]) * (sx1 * sw2.y));
            uint32_t u0, u1;
            memcpy(&u0, &h0, 4); memcpy(&u1, &h1, 4);
            /* XOR-swizzle on 16-B chunk avoids bank conflicts on both STS.32 and LDS.32! */
            int c16 = lc >> 3; /* 0..15 */
            int sub = (lc >> 1) & 3;
            s_epi_u32[b0 + ((c16 ^ x0) << 2) + sub] = u0;
            s_epi_u32[b1 + ((c16 ^ x1) << 2) + sub] = u1;
        }
    }
    __syncthreads();

    /* Coalesced 4-byte STG.E.32 sweep: 128*128 BF16 = 8192 uint32 = 32 uint32/thread! */
    const uint32_t* s_u32 = s_epi_u32;
    const int64_t N64 = static_cast<int64_t>(N);
    #pragma unroll 4
    for (int it = 0; it < 32; ++it) {
        int idx = tid + it * 256; /* 0..8191 */
        int lr  = idx >> 6;       /* 0..127 */
        int c   = idx & 63;       /* 0..63 (x2 BF16) */
        int32_t gr = m_base + lr;
        int c16 = c >> 2, sub = c & 3;
        uint32_t v = s_u32[lr * 64 + ((c16 ^ (lr & 7)) << 2) + sub];
        int64_t goff = static_cast<int64_t>(gr) * N64 + n_base + (c << 1);
        if (gr < M) {
            if constexpr (kHasResidual) v = add_bf16x2_u32(v, *reinterpret_cast<const uint32_t*>(residual + goff));
            *reinterpret_cast<uint32_t*>(out + goff) = v;
        }
    }
}

static __device__ __forceinline__ bool swizzle_cta(
    int32_t grid_m, int32_t grid_n, int32_t& bm, int32_t& bn)
{
    constexpr int kGroupM = 8;
    const int32_t pid = static_cast<int32_t>(blockIdx.x);
    const int32_t num_pid_in_group = kGroupM * grid_n;
    const int32_t group_id = pid / num_pid_in_group;
    const int32_t first_bm = group_id * kGroupM;
    const int32_t g_sz_m = (first_bm + kGroupM <= grid_m) ? kGroupM : (grid_m - first_bm);
    const int32_t in_group = pid - group_id * num_pid_in_group;
    bm = first_bm + (in_group % g_sz_m);
    bn = in_group / g_sz_m;
    return (bm < grid_m && bn < grid_n);
}

/* ---- 1. Pure INT8 Fused-Epilogue IMMA GEMM (3-stage cp.async, 48 KiB SMEM, 2 CTAs/SM!) ---- */
template <bool kHasResidual, bool kAlign16Out>
__global__ void __launch_bounds__(256, 2)
int8_gemm_bf16_fused_kernel(
    const int8_t* __restrict__ q_x,
    const int8_t* __restrict__ q_w,
    const float* __restrict__ scale_x,
    const float* __restrict__ scale_w,
    const __nv_bfloat16* residual,
    __nv_bfloat16* out,
    int32_t M, int32_t N, int32_t K,
    int32_t grid_m, int32_t grid_n)
{
    int32_t bm = 0, bn = 0;
    if (!swizzle_cta(grid_m, grid_n, bm, bn)) return;
    const int32_t m_base = bm * kGM;
    const int32_t n_base = bn * kGN;

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 1, wn = warp & 1;
    const int g = lane >> 2, t2 = (lane & 3) << 1;

    __shared__ __align__(16) union {
        struct {
            uint4 a[kStages][kGM][kGK / 16];
            uint4 b[kStages][kGN][kGK / 16];
        } ab;
        uint32_t epi[kGM * (kGN / 2)];
    } smem;

    const int r0_ld = tid >> 2, r1_ld = r0_ld + 64, c_ld = tid & 3;
    const int swz_r0 = swz4(r0_ld, c_ld), swz_r1 = swz4(r1_ld, c_ld);
    const int32_t gm0 = m_base + r0_ld, gm1 = m_base + r1_ld;
    const int p_a0 = (gm0 < M) ? 1 : 0, p_a1 = (gm1 < M) ? 1 : 0;
    const int64_t K64 = static_cast<int64_t>(K);
    const int8_t* g_a0 = q_x + static_cast<int64_t>(p_a0 ? gm0 : (M - 1)) * K64 + (c_ld << 4);
    const int8_t* g_a1 = q_x + static_cast<int64_t>(p_a1 ? gm1 : (M - 1)) * K64 + (c_ld << 4);
    const int8_t* g_b0 = q_w + static_cast<int64_t>(n_base + r0_ld) * K64 + (c_ld << 4);
    const int8_t* g_b1 = q_w + static_cast<int64_t>(n_base + r1_ld) * K64 + (c_ld << 4);

    const int32_t num_k = K >> 6;
    auto issue_stage = [&](int stage, int32_t kt) {
        if (kt < num_k) {
            int64_t k_off = static_cast<int64_t>(kt) << 6;
            cp_async_cg_16_pred(&smem.ab.a[stage][r0_ld][swz_r0], g_a0 + k_off, p_a0);
            cp_async_cg_16_pred(&smem.ab.a[stage][r1_ld][swz_r1], g_a1 + k_off, p_a1);
            cp_async_cg_16(&smem.ab.b[stage][r0_ld][swz_r0], g_b0 + k_off);
            cp_async_cg_16(&smem.ab.b[stage][r1_ld][swz_r1], g_b1 + k_off);
        }
        cp_async_commit();
    };

    issue_stage(0, 0);
    issue_stage(1, 1);

    int32_t acc[2][8][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0;

    const int ldm_r = lane & 15, ldm_c = lane >> 4;
    const int am0_r = wm * 32 + ldm_r, am1_r = am0_r + 16, bn0_r = wn * 64 + ldm_r;

    int cur = 0, nxt = 2;
    for (int32_t kt = 0; kt < num_k; ++kt) {
        cp_async_wait<1>();
        __syncthreads();
        issue_stage(nxt, kt + 2);
        compute_stage_bk64(smem.ab.a[cur], smem.ab.b[cur], am0_r, am1_r, bn0_r, ldm_c, acc);
        cur = (cur == 2) ? 0 : (cur + 1);
        nxt = (nxt == 2) ? 0 : (nxt + 1);
    }
    cp_async_wait<0>();

    if constexpr (kAlign16Out) {
        store_epilogue_smem_u4<kHasResidual>(smem.epi, acc, scale_x, scale_w, residual, out,
                                             m_base, n_base, M, N, tid, wm, wn, g, t2);
    } else {
        store_epilogue_u32<kHasResidual>(smem.epi, acc, scale_x, scale_w, residual, out,
                                         m_base, n_base, M, N, tid, wm, wn, g, t2);
    }
}

/* ---- Unpack helpers matching unpack_w{4,6}a8_g16_kernel bit-for-bit! ---- */

/* 4-nibble lookup in a 16-byte register LUT (lut.x..w = bytes 0..15) using 3x PRMT + SHL + 2x LOP3. */
static __device__ __forceinline__ uint32_t lut4_lookup_4nibs(uint4 lut, uint32_t nibs, uint32_t sel) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t lo, hi, m, mk, dst;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo) : "r"(lut.x), "r"(lut.y), "r"(sel));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi) : "r"(lut.z), "r"(lut.w), "r"(sel));
    /* Bit 3 of each nib sign-extends 0x80 -> 0xFF (vs 0x80 when bit 3 == 0). */
    asm("prmt.b32 %0, %1, %1, %2;" : "=r"(m)  : "r"(0x80808080u), "r"(nibs));
    uint32_t m2 = m << 1;
    /* Expand per-byte {0x80, 0xFF} -> {0x00, 0xFF}: (m & 0x7F7F7F7F) | (m2 & ~0x7F7F7F7F), LUT 0xE4. */
    asm("lop3.b32 %0, %1, %2, %3, 0xE4;" : "=r"(mk)  : "r"(m), "r"(m2), "r"(0x7F7F7F7Fu));
    /* Select per-byte: (hi & mk) | (lo & ~mk), LUT 0xE4. */
    asm("lop3.b32 %0, %1, %2, %3, 0xE4;" : "=r"(dst) : "r"(hi), "r"(lo), "r"(mk));
    return dst;
#else
    (void)sel;
    uint32_t words[4] = {lut.x, lut.y, lut.z, lut.w};
    uint32_t out = 0u;
    for (int i = 0; i < 4; ++i) {
        uint32_t n = (nibs >> (i * 4)) & 15u;
        uint32_t byte_val = (words[n >> 2] >> ((n & 3u) * 8u)) & 0xFFu;
        out |= (byte_val << (i * 8));
    }
    return out;
#endif
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (__CUDA_ARCH__ < 1200)
static __device__ __forceinline__ uint4 unpack_w4_lut(uint2 raw, uint32_t sr_b, const uint4 s_lut[256]) {
    uint4 lut = s_lut[sr_b];
    uint32_t sx = raw.x & 0x77777777u;
    uint32_t sy = raw.y & 0x77777777u;
    uint32_t d0 = lut4_lookup_4nibs(lut, raw.x, sx);
    uint32_t d1 = lut4_lookup_4nibs(lut, raw.x >> 16, sx >> 16);
    uint32_t d2 = lut4_lookup_4nibs(lut, raw.y, sy);
    uint32_t d3 = lut4_lookup_4nibs(lut, raw.y >> 16, sy >> 16);
    return make_uint4(d0, d1, d2, d3);
}
#endif

/* Compact 2x uint2 store loop keeps sm_120 & unaligned kVec16=false at 0 B stack frame & 0 spills. */
static __device__ __forceinline__ void unpack_w4_lut_store(
    uint4* dst, uint2 raw, uint32_t sr_b, const uint4 s_lut[256])
{
    uint4 lut = s_lut[sr_b];
    uint2* dst2 = reinterpret_cast<uint2*>(dst);
    #pragma unroll 1
    for (int i = 0; i < 2; ++i) {
        uint32_t rw = (i == 0) ? raw.x : raw.y;
        uint32_t s  = rw & 0x77777777u;
        uint32_t d0 = lut4_lookup_4nibs(lut, rw, s);
        uint32_t d1 = lut4_lookup_4nibs(lut, rw >> 16, s >> 16);
        dst2[i] = make_uint2(d0, d1);
    }
}

/* Zero-I2FP bit-exact W6 group-16 unpack using IEEE-754 2^23 magic + exact FMA + cvt.rni.s32.f32.
 * Proof of 0-ULP exactness across all 256 FP8 E4M3FN x 64 W6 codes:
 *   - 8388640 = 2^23 + 32 has 19 significant bits; FP8 E4M3FN sr has <= 4 significant bits.
 *   - 19 + 4 = 23 <= 24-bit FP32 significand => bias = -8388640.0f * sr is exact (0 rounding).
 *   - fmaf(2^23 + c, sr, -8388640.0f * sr) evaluates (c - 32) * sr with infinite-precision FMA. */
static __device__ __forceinline__ uint4 unpack_w6_group16(uint2 lo_raw, uint32_t hi_raw, uint32_t sr_b) {
    if ((sr_b & 0x7Fu) == 0x7Fu) return make_uint4(0u, 0u, 0u, 0u);
    float sr = fp8_e4m3_to_f32(static_cast<uint8_t>(sr_b));
    float bias = -8388640.0f * sr;
    uint32_t lo_w[2] = {lo_raw.x, lo_raw.y};
    uint32_t dst_w[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        uint32_t lb = lo_w[q >> 1] >> ((q & 1) * 16);
        uint32_t hb = hi_raw >> (q * 8);
        uint32_t c0 = 0x4B000000u | (lb & 15u)         | ((hb & 3u) << 4);
        uint32_t c1 = 0x4B000000u | ((lb >> 4) & 15u)  | ((hb & 12u) << 2);
        uint32_t c2 = 0x4B000000u | ((lb >> 8) & 15u)  | (hb & 48u);
        uint32_t c3 = 0x4B000000u | ((lb >> 12) & 15u) | ((hb >> 2) & 48u);
        dst_w[q] = pack4_i8(
            cvt_rni_clamp_i8(fmaf(__uint_as_float(c0), sr, bias)),
            cvt_rni_clamp_i8(fmaf(__uint_as_float(c1), sr, bias)),
            cvt_rni_clamp_i8(fmaf(__uint_as_float(c2), sr, bias)),
            cvt_rni_clamp_i8(fmaf(__uint_as_float(c3), sr, bias)));
    }
    return make_uint4(dst_w[0], dst_w[1], dst_w[2], dst_w[3]);
}

/* Compute one ks-half (16 IMMAs) with consecutive B-register layout (0 IMAD.MOV shuffles!). */
static __device__ __forceinline__ void compute_ks_half_bopt(
    const uint4 s_a_stage[kGM][kGK / 16],
    const uint4 s_b_stage[kGN][kGK / 16],
    int ks, int am0_r, int am1_r, int a_c, int bn0_r, int b_c,
    int32_t acc[2][8][4])
{
    int kac = ks * 2 + a_c;
    int kbc = ks * 2 + b_c;
    uint32_t a0[4], a1[4], b0[4], b1[4], b2[4], b3[4];
    ldmatrix_x4(a0, &s_a_stage[am0_r][swz4(am0_r, kac)]);
    ldmatrix_x4(a1, &s_a_stage[am1_r][swz4(am1_r, kac)]);
    ldmatrix_x4(b0, &s_b_stage[bn0_r +  0][swz4(bn0_r +  0, kbc)]);
    ldmatrix_x4(b1, &s_b_stage[bn0_r + 16][swz4(bn0_r + 16, kbc)]);

    mma_m16n8k32_s8(acc[0][0], a0, b0[0], b0[1], acc[0][0]);
    mma_m16n8k32_s8(acc[0][1], a0, b0[2], b0[3], acc[0][1]);
    mma_m16n8k32_s8(acc[1][0], a1, b0[0], b0[1], acc[1][0]);
    mma_m16n8k32_s8(acc[1][1], a1, b0[2], b0[3], acc[1][1]);

    ldmatrix_x4(b2, &s_b_stage[bn0_r + 32][swz4(bn0_r + 32, kbc)]);
    mma_m16n8k32_s8(acc[0][2], a0, b1[0], b1[1], acc[0][2]);
    mma_m16n8k32_s8(acc[0][3], a0, b1[2], b1[3], acc[0][3]);
    mma_m16n8k32_s8(acc[1][2], a1, b1[0], b1[1], acc[1][2]);
    mma_m16n8k32_s8(acc[1][3], a1, b1[2], b1[3], acc[1][3]);

    ldmatrix_x4(b3, &s_b_stage[bn0_r + 48][swz4(bn0_r + 48, kbc)]);
    mma_m16n8k32_s8(acc[0][4], a0, b2[0], b2[1], acc[0][4]);
    mma_m16n8k32_s8(acc[0][5], a0, b2[2], b2[3], acc[0][5]);
    mma_m16n8k32_s8(acc[1][4], a1, b2[0], b2[1], acc[1][4]);
    mma_m16n8k32_s8(acc[1][5], a1, b2[2], b2[3], acc[1][5]);

    mma_m16n8k32_s8(acc[0][6], a0, b3[0], b3[1], acc[0][6]);
    mma_m16n8k32_s8(acc[0][7], a0, b3[2], b3[3], acc[0][7]);
    mma_m16n8k32_s8(acc[1][6], a1, b3[0], b3[1], acc[1][6]);
    mma_m16n8k32_s8(acc[1][7], a1, b3[2], b3[3], acc[1][7]);
}

/* Compute BK=64 stage with consecutive B-register layout (b[0..1], b[2..3] -> 0 IMAD.MOV shuffles!). */
static __device__ __forceinline__ void compute_stage_bk64_bopt(
    const uint4 s_a_stage[kGM][kGK / 16],
    const uint4 s_b_stage[kGN][kGK / 16],
    int am0_r, int am1_r, int a_c, int bn0_r, int b_c,
    int32_t acc[2][8][4])
{
    compute_ks_half_bopt(s_a_stage, s_b_stage, 0, am0_r, am1_r, a_c, bn0_r, b_c, acc);
    compute_ks_half_bopt(s_a_stage, s_b_stage, 1, am0_r, am1_r, a_c, bn0_r, b_c, acc);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (__CUDA_ARCH__ < 1200)
/* Ampere (sm_80/sm_86): overlap PRMT-LUT W4 unpack inside the back half of each ks-half!
 * Pinned after IMMA 0..7 + all 6 ldmatrix so global LDG latency stays hidden behind Tensor Cores. */
static __device__ __forceinline__ void compute_ks_and_unpack_w4(
    const uint4 s_a_stage[kGM][kGK / 16],
    const uint4 s_b_stage[kGN][kGK / 16],
    int ks, int am0_r, int am1_r, int a_c, int bn0_r, int b_c,
    int32_t acc[2][8][4],
    uint4* s_b_nxt_dst, uint2 lo_n, uint32_t s_n, const uint4 s_lut[256])
{
    int kac = ks * 2 + a_c;
    int kbc = ks * 2 + b_c;
    uint32_t a0[4], a1[4], b0[4], b1[4], b2[4], b3[4];
    ldmatrix_x4(a0, &s_a_stage[am0_r][swz4(am0_r, kac)]);
    ldmatrix_x4(a1, &s_a_stage[am1_r][swz4(am1_r, kac)]);
    ldmatrix_x4(b0, &s_b_stage[bn0_r +  0][swz4(bn0_r +  0, kbc)]);
    ldmatrix_x4(b1, &s_b_stage[bn0_r + 16][swz4(bn0_r + 16, kbc)]);

    mma_m16n8k32_s8(acc[0][0], a0, b0[0], b0[1], acc[0][0]);
    mma_m16n8k32_s8(acc[0][1], a0, b0[2], b0[3], acc[0][1]);
    mma_m16n8k32_s8(acc[1][0], a1, b0[0], b0[1], acc[1][0]);
    mma_m16n8k32_s8(acc[1][1], a1, b0[2], b0[3], acc[1][1]);

    ldmatrix_x4(b2, &s_b_stage[bn0_r + 32][swz4(bn0_r + 32, kbc)]);
    mma_m16n8k32_s8(acc[0][2], a0, b1[0], b1[1], acc[0][2]);
    mma_m16n8k32_s8(acc[0][3], a0, b1[2], b1[3], acc[0][3]);
    mma_m16n8k32_s8(acc[1][2], a1, b1[0], b1[1], acc[1][2]);
    mma_m16n8k32_s8(acc[1][3], a1, b1[2], b1[3], acc[1][3]);

    ldmatrix_x4(b3, &s_b_stage[bn0_r + 48][swz4(bn0_r + 48, kbc)]);

    asm volatile("" : "+r"(lo_n.x), "+r"(lo_n.y), "+r"(s_n));
    uint4 lut = lds_u4_sched(&s_lut[s_n]);

    mma_m16n8k32_s8(acc[0][4], a0, b2[0], b2[1], acc[0][4]);
    uint32_t sx = lo_n.x & 0x77777777u;
    uint32_t d0 = lut4_lookup_4nibs(lut, lo_n.x, sx);
    mma_m16n8k32_s8(acc[0][5], a0, b2[2], b2[3], acc[0][5]);
    uint32_t d1 = lut4_lookup_4nibs(lut, lo_n.x >> 16, sx >> 16);
    mma_m16n8k32_s8(acc[1][4], a1, b2[0], b2[1], acc[1][4]);
    uint32_t sy = lo_n.y & 0x77777777u;
    uint32_t d2 = lut4_lookup_4nibs(lut, lo_n.y, sy);
    mma_m16n8k32_s8(acc[1][5], a1, b2[2], b2[3], acc[1][5]);
    uint32_t d3 = lut4_lookup_4nibs(lut, lo_n.y >> 16, sy >> 16);

    *s_b_nxt_dst = make_uint4(d0, d1, d2, d3);

    mma_m16n8k32_s8(acc[0][6], a0, b3[0], b3[1], acc[0][6]);
    mma_m16n8k32_s8(acc[0][7], a0, b3[2], b3[3], acc[0][7]);
    mma_m16n8k32_s8(acc[1][6], a1, b3[0], b3[1], acc[1][6]);
    mma_m16n8k32_s8(acc[1][7], a1, b3[2], b3[3], acc[1][7]);
}
#endif

/* ---- 2. Fused In-Register W4A8 Dequant + IMMA INT8 GEMM (0 d_w_unpack VRAM!) ----
 * Precomputes exact 4 KiB SMEM LUT s_lut[256][16] (all FP8 E4M3FN x 16 codebook entries) ONCE per CTA
 * using warp-register shuffle codebook (zero s_cb SMEM), then unpacks 4 weights/6 ALU ops via PRMT+LOP3
 * overlapped directly inside the IMMA K-loop (36 KiB SMEM -> 2 CTAs/SM on sm_80/86/120, STACK:0!). */
template <bool kHasResidual, bool kVec16>
__global__ void __launch_bounds__(256, 2)
w4a8_gemm_bf16_fused_kernel(
    const int8_t* __restrict__ q_x,       /* [M, K] */
    const uint8_t* __restrict__ q_w,      /* [N, K/2] */
    const uint8_t* __restrict__ s_rel,    /* [N, K/16] FP8 E4M3FN */
    const float* __restrict__ codebook,   /* [16] F32 (NULL -> uniform i-8) */
    const float* __restrict__ scale_x,    /* [M] */
    const float* __restrict__ scale_w,    /* [N] */
    const __nv_bfloat16* residual,        /* [M, N] or NULL */
    __nv_bfloat16* out,                   /* [M, N] 16-B aligned */
    int32_t M, int32_t N, int32_t K,
    int32_t grid_m, int32_t grid_n)
{
    int32_t bm = 0, bn = 0;
    if (!swizzle_cta(grid_m, grid_n, bm, bn)) return;
    const int32_t m_base = bm * kGM;
    const int32_t n_base = bn * kGN;

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 1, wn = warp & 1;
    const int g = lane >> 2, t2 = (lane & 3) << 1;

    /* 32 KiB double-buffered A/B + 4 KiB exact FP8xCodebook LUT = 36 KiB (2 CTAs/SM with MaxShared!). */
    __shared__ __align__(16) union {
        struct {
            uint4 a[2][kGM][kGK / 16];
            uint4 b[2][kGN][kGK / 16];
        } ab;
        uint32_t epi[kGM * (kGN / 2)];
    } smem;
    __shared__ __align__(16) uint4 s_lut[256];

    /* Build exact 4 KiB s_lut[0..255][0..15] once per CTA (16 q_i8_safe/thread via warp-shuffle reg_cb). */
    {
        float reg_cb = codebook ? codebook[lane & 15] : (static_cast<float>(lane & 15) - 8.0f);
        float sr_tid = fp8_e4m3_to_f32(static_cast<uint8_t>(tid));
        uint32_t lw[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            float c0 = __shfl_sync(0xFFFFFFFFu, reg_cb, q * 4 + 0, 16);
            float c1 = __shfl_sync(0xFFFFFFFFu, reg_cb, q * 4 + 1, 16);
            float c2 = __shfl_sync(0xFFFFFFFFu, reg_cb, q * 4 + 2, 16);
            float c3 = __shfl_sync(0xFFFFFFFFu, reg_cb, q * 4 + 3, 16);
            lw[q] = pack4_i8(q_i8_safe(c0, sr_tid), q_i8_safe(c1, sr_tid),
                             q_i8_safe(c2, sr_tid), q_i8_safe(c3, sr_tid));
        }
        s_lut[tid] = make_uint4(lw[0], lw[1], lw[2], lw[3]);
    }

    const int r0_ld = tid >> 2, r1_ld = r0_ld + 64, c_ld = tid & 3;
    const int swz_a0 = swz4(r0_ld, c_ld), swz_a1 = swz4(r1_ld, c_ld);
    const int32_t gm0 = m_base + r0_ld, gm1 = m_base + r1_ld;
    const int p_a0 = (gm0 < M) ? 1 : 0, p_a1 = (gm1 < M) ? 1 : 0;

    /* Map 256 threads to 128 B-rows x 2 halves (16 B packed W4 = 32 B unpacked INT8 / thread). */
    const int b_row = tid >> 1, b_half = tid & 1;
    const int swz_b0 = swz4(b_row, b_half * 2 + 0);
    const int swz_b1 = swz4(b_row, b_half * 2 + 1);

    const int64_t K64 = static_cast<int64_t>(K);
    const int64_t w_stride = K64 >> 1;
    const int64_t sr_stride = K64 >> 4;

    const int8_t* g_a0 = q_x + static_cast<int64_t>(p_a0 ? gm0 : (M - 1)) * K64 + (c_ld << 4);
    const int8_t* g_a1 = q_x + static_cast<int64_t>(p_a1 ? gm1 : (M - 1)) * K64 + (c_ld << 4);
    const uint8_t* g_w = q_w + static_cast<int64_t>(n_base + b_row) * w_stride + (b_half << 4);
    const uint8_t* g_s = s_rel + static_cast<int64_t>(n_base + b_row) * sr_stride + (b_half << 1);

    const int32_t num_k = K >> 6;

    /* Prologue: issue stage-0 global loads BEFORE s_lut __syncthreads so LDG overlaps sync! */
    cp_async_cg_16_pred(&smem.ab.a[0][r0_ld][swz_a0], g_a0, p_a0);
    cp_async_cg_16_pred(&smem.ab.a[0][r1_ld][swz_a1], g_a1, p_a1);
    cp_async_commit();
    uint4 v0;
    uint32_t s16_0;
    if constexpr (kVec16) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (__CUDA_ARCH__ < 1200)
        v0 = ldg_u4_sched(g_w);
        s16_0 = ldg_u16_sched(g_s);
#else
        v0 = __ldg(reinterpret_cast<const uint4*>(g_w));
        s16_0 = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(g_s)));
#endif
    } else {
        uint2 a = __ldg(reinterpret_cast<const uint2*>(g_w));
        uint2 b = __ldg(reinterpret_cast<const uint2*>(g_w + 8));
        v0 = make_uint4(a.x, a.y, b.x, b.y);
        s16_0 = static_cast<uint32_t>(__ldg(g_s)) | (static_cast<uint32_t>(__ldg(g_s + 1)) << 8);
    }
    __syncthreads(); /* Ensure s_lut[0..255] is fully visible before first unpack! */

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (__CUDA_ARCH__ < 1200)
    if constexpr (kVec16) {
        smem.ab.b[0][b_row][swz_b0] = unpack_w4_lut(make_uint2(v0.x, v0.y), s16_0 & 0xFFu, s_lut);
        smem.ab.b[0][b_row][swz_b1] = unpack_w4_lut(make_uint2(v0.z, v0.w), s16_0 >> 8, s_lut);
    } else {
        unpack_w4_lut_store(&smem.ab.b[0][b_row][swz_b0], make_uint2(v0.x, v0.y), s16_0 & 0xFFu, s_lut);
        unpack_w4_lut_store(&smem.ab.b[0][b_row][swz_b1], make_uint2(v0.z, v0.w), s16_0 >> 8, s_lut);
    }
#else
    unpack_w4_lut_store(&smem.ab.b[0][b_row][swz_b0], make_uint2(v0.x, v0.y), s16_0 & 0xFFu, s_lut);
    unpack_w4_lut_store(&smem.ab.b[0][b_row][swz_b1], make_uint2(v0.z, v0.w), s16_0 >> 8, s_lut);
#endif
    cp_async_wait<0>();
    __syncthreads();

    int32_t acc[2][8][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0;

    const int ldm_r = lane & 15, a_c = lane >> 4;
    const int am0_r = wm * 32 + ldm_r, am1_r = am0_r + 16;
    const int bn0_r = wn * 64 + ((lane & 7) | ((lane >> 1) & 8));
    const int b_c = (lane >> 3) & 1;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (__CUDA_ARCH__ < 1200)
    if constexpr (kVec16) {
        auto step_stage = [&](int cur, int nxt, int64_t kn) {
            cp_async_cg_16_pred(&smem.ab.a[nxt][r0_ld][swz_a0], g_a0 + (kn << 6), p_a0);
            cp_async_cg_16_pred(&smem.ab.a[nxt][r1_ld][swz_a1], g_a1 + (kn << 6), p_a1);
            cp_async_commit();
            uint4 v = ldg_u4_sched(g_w + (kn << 5));
            uint32_t s16 = ldg_u16_sched(g_s + (kn << 2));
            compute_ks_and_unpack_w4(smem.ab.a[cur], smem.ab.b[cur], 0, am0_r, am1_r, a_c, bn0_r, b_c, acc,
                                     &smem.ab.b[nxt][b_row][swz_b0], make_uint2(v.x, v.y), s16 & 0xFFu, s_lut);
            compute_ks_and_unpack_w4(smem.ab.a[cur], smem.ab.b[cur], 1, am0_r, am1_r, a_c, bn0_r, b_c, acc,
                                     &smem.ab.b[nxt][b_row][swz_b1], make_uint2(v.z, v.w), s16 >> 8, s_lut);
            cp_async_wait<0>();
            __syncthreads();
        };

        /* Unroll by 2 on Ampere (sm_80/sm_86) so stage indices fold into constant SMEM immediates! */
        int32_t kt = 0;
        for (; kt + 2 < num_k; kt += 2) {
            step_stage(0, 1, static_cast<int64_t>(kt + 1));
            step_stage(1, 0, static_cast<int64_t>(kt + 2));
        }
        if (kt + 1 < num_k) {
            step_stage(0, 1, static_cast<int64_t>(kt + 1));
            compute_stage_bk64_bopt(smem.ab.a[1], smem.ab.b[1], am0_r, am1_r, a_c, bn0_r, b_c, acc);
        } else {
            compute_stage_bk64_bopt(smem.ab.a[0], smem.ab.b[0], am0_r, am1_r, a_c, bn0_r, b_c, acc);
        }
    } else
#endif
    {
        for (int32_t kt = 0; kt + 1 < num_k; ++kt) {
            int cur = kt & 1;
            int nxt = cur ^ 1;
            int64_t kn = static_cast<int64_t>(kt + 1);
            cp_async_cg_16_pred(&smem.ab.a[nxt][r0_ld][swz_a0], g_a0 + (kn << 6), p_a0);
            cp_async_cg_16_pred(&smem.ab.a[nxt][r1_ld][swz_a1], g_a1 + (kn << 6), p_a1);
            cp_async_commit();
            uint4 v;
            uint32_t s16;
            if constexpr (kVec16) {
                v = __ldg(reinterpret_cast<const uint4*>(g_w + (kn << 5)));
                s16 = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(g_s + (kn << 2))));
            } else {
                uint2 a = __ldg(reinterpret_cast<const uint2*>(g_w + (kn << 5)));
                uint2 b = __ldg(reinterpret_cast<const uint2*>(g_w + (kn << 5) + 8));
                v = make_uint4(a.x, a.y, b.x, b.y);
                s16 = static_cast<uint32_t>(__ldg(g_s + (kn << 2))) |
                      (static_cast<uint32_t>(__ldg(g_s + (kn << 2) + 1)) << 8);
            }
            compute_stage_bk64_bopt(smem.ab.a[cur], smem.ab.b[cur], am0_r, am1_r, a_c, bn0_r, b_c, acc);
            unpack_w4_lut_store(&smem.ab.b[nxt][b_row][swz_b0], make_uint2(v.x, v.y), s16 & 0xFFu, s_lut);
            unpack_w4_lut_store(&smem.ab.b[nxt][b_row][swz_b1], make_uint2(v.z, v.w), s16 >> 8, s_lut);
            cp_async_wait<0>();
            __syncthreads();
        }
        compute_stage_bk64_bopt(smem.ab.a[(num_k - 1) & 1], smem.ab.b[(num_k - 1) & 1],
                                am0_r, am1_r, a_c, bn0_r, b_c, acc);
    }

    store_epilogue_smem_u4<kHasResidual>(smem.epi, acc, scale_x, scale_w, residual, out,
                                         m_base, n_base, M, N, tid, wm, wn, g, t2);
}

/* ---- 3. Fused In-Register W6A8 Dequant + IMMA INT8 GEMM (0 d_w_unpack VRAM!) ----
 * Zero-I2FP IEEE-754 2^23 + exact FMA + cvt.rni.s32.f32 unpack with single-row coalesced B loads
 * and consecutive B-register LDSM layout (32 KiB SMEM -> 2 CTAs/SM on sm_80/86/120, STACK:0!). */
template <bool kHasResidual, bool kVec16>
__global__ void __launch_bounds__(256, 2)
w6a8_gemm_bf16_fused_kernel(
    const int8_t* __restrict__ q_x,       /* [M, K] */
    const uint8_t* __restrict__ q_w,      /* [N, 3*K/4] */
    const uint8_t* __restrict__ s_rel,    /* [N, K/16] FP8 E4M3FN */
    const float* __restrict__ scale_x,    /* [M] */
    const float* __restrict__ scale_w,    /* [N] */
    const __nv_bfloat16* residual,        /* [M, N] or NULL */
    __nv_bfloat16* out,                   /* [M, N] 16-B aligned */
    int32_t M, int32_t N, int32_t K,
    int32_t grid_m, int32_t grid_n)
{
    int32_t bm = 0, bn = 0;
    if (!swizzle_cta(grid_m, grid_n, bm, bn)) return;
    const int32_t m_base = bm * kGM;
    const int32_t n_base = bn * kGN;

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 1, wn = warp & 1;
    const int g = lane >> 2, t2 = (lane & 3) << 1;

    __shared__ __align__(16) union {
        struct {
            uint4 a[2][kGM][kGK / 16];
            uint4 b[2][kGN][kGK / 16];
        } ab;
        uint32_t epi[kGM * (kGN / 2)];
    } smem;

    const int r0_ld = tid >> 2, r1_ld = r0_ld + 64, c_ld = tid & 3;
    const int swz_a0 = swz4(r0_ld, c_ld);
    const int32_t gm0 = m_base + r0_ld, gm1 = m_base + r1_ld;
    const int p_a0 = (gm0 < M) ? 1 : 0, p_a1 = (gm1 < M) ? 1 : 0;

    const int b_row = tid >> 1, b_half = tid & 1;
    const int swz_b0 = swz4(b_row, b_half * 2);

    const int64_t K64 = static_cast<int64_t>(K);
    const int64_t w_stride = (K64 * 3LL) >> 2;
    const int64_t sr_stride = K64 >> 4;

    const int8_t* g_a0 = q_x + static_cast<int64_t>(p_a0 ? gm0 : (M - 1)) * K64 + (c_ld << 4);
    const int8_t* g_a1 = q_x + static_cast<int64_t>(p_a1 ? gm1 : (M - 1)) * K64 + (c_ld << 4);
    const uint8_t* g_w = q_w + static_cast<int64_t>(n_base + b_row) * w_stride + (b_half << 4);
    const int32_t h_delta = (K >> 1) - (b_half << 3);
    const uint8_t* g_s = s_rel + static_cast<int64_t>(n_base + b_row) * sr_stride + (b_half << 1);

    const int32_t num_k = K >> 6;

    /* Prologue: load & unpack stage 0. */
    cp_async_cg_16_pred(&smem.ab.a[0][r0_ld][swz_a0], g_a0, p_a0);
    cp_async_cg_16_pred(&smem.ab.a[0][r1_ld][swz_a0], g_a1, p_a1);
    cp_async_commit();
    {
        uint4 v;
        uint2 hh = ldg_u2_sched(g_w + h_delta);
        uint32_t s16;
        if constexpr (kVec16) {
            v = ldg_u4_sched(g_w);
            s16 = ldg_u16_sched(g_s);
        } else {
            uint2 a = __ldg(reinterpret_cast<const uint2*>(g_w));
            uint2 b = __ldg(reinterpret_cast<const uint2*>(g_w + 8));
            v = make_uint4(a.x, a.y, b.x, b.y);
            s16 = static_cast<uint32_t>(__ldg(g_s)) | (static_cast<uint32_t>(__ldg(g_s + 1)) << 8);
        }
        smem.ab.b[0][b_row][swz_b0]     = unpack_w6_group16(make_uint2(v.x, v.y), hh.x, s16 & 0xFFu);
        smem.ab.b[0][b_row][swz_b0 ^ 1] = unpack_w6_group16(make_uint2(v.z, v.w), hh.y, s16 >> 8);
    }
    cp_async_wait<0>();
    __syncthreads();

    int32_t acc[2][8][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0;

    const int ldm_r = lane & 15, a_c = lane >> 4;
    const int am0_r = wm * 32 + ldm_r, am1_r = am0_r + 16;
    const int bn0_r = wn * 64 + ((lane & 7) | ((lane >> 1) & 8));
    const int b_c = (lane >> 3) & 1;

    for (int32_t kt = 0; kt + 1 < num_k; ++kt) {
        int cur = kt & 1;
        int nxt = cur ^ 1;
        int64_t kn = static_cast<int64_t>(kt + 1);
        cp_async_cg_16_pred(&smem.ab.a[nxt][r0_ld][swz_a0], g_a0 + (kn << 6), p_a0);
        cp_async_cg_16_pred(&smem.ab.a[nxt][r1_ld][swz_a0], g_a1 + (kn << 6), p_a1);
        cp_async_commit();
        uint4 v;
        uint2 hh = ldg_u2_sched(g_w + h_delta + (kn << 4));
        uint32_t s16;
        if constexpr (kVec16) {
            v = ldg_u4_sched(g_w + (kn << 5));
            s16 = ldg_u16_sched(g_s + (kn << 2));
        } else {
            uint2 a = __ldg(reinterpret_cast<const uint2*>(g_w + (kn << 5)));
            uint2 b = __ldg(reinterpret_cast<const uint2*>(g_w + (kn << 5) + 8));
            v = make_uint4(a.x, a.y, b.x, b.y);
            s16 = static_cast<uint32_t>(__ldg(g_s + (kn << 2))) |
                  (static_cast<uint32_t>(__ldg(g_s + (kn << 2) + 1)) << 8);
        }
        compute_stage_bk64_bopt(smem.ab.a[cur], smem.ab.b[cur], am0_r, am1_r, a_c, bn0_r, b_c, acc);
        smem.ab.b[nxt][b_row][swz_b0]     = unpack_w6_group16(make_uint2(v.x, v.y), hh.x, s16 & 0xFFu);
        smem.ab.b[nxt][b_row][swz_b0 ^ 1] = unpack_w6_group16(make_uint2(v.z, v.w), hh.y, s16 >> 8);
        cp_async_wait<0>();
        __syncthreads();
    }
    compute_stage_bk64_bopt(smem.ab.a[(num_k - 1) & 1], smem.ab.b[(num_k - 1) & 1],
                            am0_r, am1_r, a_c, bn0_r, b_c, acc);

    store_epilogue_smem_u4<kHasResidual>(smem.epi, acc, scale_x, scale_w, residual, out,
                                         m_base, n_base, M, N, tid, wm, wn, g, t2);
}

static std::atomic<int> g_gemm_carveout_set[16];

static void ensure_gemm_carveout() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return;
    if (dev >= 0 && dev < 16 && g_gemm_carveout_set[dev].load(std::memory_order_acquire) == 1) return;
    (void)cudaFuncSetAttribute(int8_gemm_bf16_fused_kernel<false, true>,
        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(int8_gemm_bf16_fused_kernel<true, true>,
        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(int8_gemm_bf16_fused_kernel<false, false>,
        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(int8_gemm_bf16_fused_kernel<true, false>,
        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(w4a8_gemm_bf16_fused_kernel<false, true>,
        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(w4a8_gemm_bf16_fused_kernel<true, true>,
        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(w4a8_gemm_bf16_fused_kernel<false, false>,
        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(w4a8_gemm_bf16_fused_kernel<true, false>,
        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(w6a8_gemm_bf16_fused_kernel<false, true>,
        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(w6a8_gemm_bf16_fused_kernel<true, true>,
        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(w6a8_gemm_bf16_fused_kernel<false, false>,
        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(w6a8_gemm_bf16_fused_kernel<true, false>,
        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    if (dev >= 0 && dev < 16) g_gemm_carveout_set[dev].store(1, std::memory_order_release);
}

} /* namespace */

/* Internal launcher called by fdit_int8_gemm_bf16 when M>=256, N%128==0, K%64==0, 16-B aligned. */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((visibility("hidden")))
#endif
cudaError_t fdit_launch_int8_gemm_fused_bf16(
    const int8_t* q_x,
    const int8_t* q_w,
    const float* scale_x,
    const float* scale_w,
    const void* residual_bf16,
    void* out_bf16,
    int32_t M,
    int32_t N,
    int32_t K,
    cudaStream_t stream)
{
    int64_t grid_m64 = (static_cast<int64_t>(M) + kGM - 1) / kGM;
    int64_t grid_n64 = static_cast<int64_t>(N) / kGN;
    if (grid_m64 <= 0 || grid_n64 <= 0 || grid_m64 > 0x7fffffffLL || grid_n64 > 0x7fffffffLL)
        return cudaErrorInvalidValue;
    int64_t total_ctas = grid_m64 * grid_n64;
    if (total_ctas <= 0 || total_ctas > 0x7fffffffLL) return cudaErrorInvalidValue;
    int32_t grid_m = static_cast<int32_t>(grid_m64);
    int32_t grid_n = static_cast<int32_t>(grid_n64);
    ensure_gemm_carveout();

    const bool a16 = ((reinterpret_cast<uintptr_t>(out_bf16) & 15u) == 0u) &&
        (residual_bf16 == nullptr || ((reinterpret_cast<uintptr_t>(residual_bf16) & 15u) == 0u));
    auto* res_p = static_cast<const __nv_bfloat16*>(residual_bf16);
    auto* out_p = static_cast<__nv_bfloat16*>(out_bf16);
    uint32_t g = static_cast<uint32_t>(total_ctas);

    if (res_p != nullptr) {
        if (a16) int8_gemm_bf16_fused_kernel<true, true><<<g, 256, 0, stream>>>(q_x, q_w, scale_x, scale_w, res_p, out_p, M, N, K, grid_m, grid_n);
        else     int8_gemm_bf16_fused_kernel<true, false><<<g, 256, 0, stream>>>(q_x, q_w, scale_x, scale_w, res_p, out_p, M, N, K, grid_m, grid_n);
    } else {
        if (a16) int8_gemm_bf16_fused_kernel<false, true><<<g, 256, 0, stream>>>(q_x, q_w, scale_x, scale_w, nullptr, out_p, M, N, K, grid_m, grid_n);
        else     int8_gemm_bf16_fused_kernel<false, false><<<g, 256, 0, stream>>>(q_x, q_w, scale_x, scale_w, nullptr, out_p, M, N, K, grid_m, grid_n);
    }
    return cudaGetLastError();
}

extern "C" {

FDIT_API cudaError_t fdit_w4a8_gemm_bf16(
    const int8_t* q_x,
    const void* q_w4,
    const void* s_rel_fp8,
    const float* codebook_f32,
    const float* scale_x,
    const float* scale_w,
    const void* residual_bf16,
    void* out_bf16,
    int32_t M, int32_t N, int32_t K,
    cudaStream_t stream)
{
    if (!q_x || !q_w4 || !s_rel_fp8 || !scale_x || !scale_w || !out_bf16)
        return cudaErrorInvalidValue;
    if (M <= 0 || N <= 0 || K <= 0 || (N & 127) != 0 || (K & 63) != 0)
        return cudaErrorInvalidValue;
    if (((reinterpret_cast<uintptr_t>(q_x) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(q_w4) & 7u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(scale_w) & 7u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(out_bf16) & 15u) != 0u) ||
        (residual_bf16 != nullptr && (reinterpret_cast<uintptr_t>(residual_bf16) & 15u) != 0u))
        return cudaErrorMisalignedAddress;
    ensure_gemm_carveout();
    int64_t gm = (static_cast<int64_t>(M) + kGM - 1) / kGM;
    int64_t gn = static_cast<int64_t>(N) / kGN;
    int64_t tot = gm * gn;
    if (tot <= 0 || tot > 0x7fffffffLL) return cudaErrorInvalidValue;
    auto* rp = static_cast<const __nv_bfloat16*>(residual_bf16);
    auto* op = static_cast<__nv_bfloat16*>(out_bf16);
    const bool vec16 = ((reinterpret_cast<uintptr_t>(q_w4) & 15u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(s_rel_fp8) & 1u) == 0u);
    uint32_t g = static_cast<uint32_t>(tot);
    if (rp) {
        if (vec16) w4a8_gemm_bf16_fused_kernel<true, true><<<g, 256, 0, stream>>>(
            q_x, static_cast<const uint8_t*>(q_w4), static_cast<const uint8_t*>(s_rel_fp8),
            codebook_f32, scale_x, scale_w, rp, op, M, N, K, static_cast<int32_t>(gm), static_cast<int32_t>(gn));
        else       w4a8_gemm_bf16_fused_kernel<true, false><<<g, 256, 0, stream>>>(
            q_x, static_cast<const uint8_t*>(q_w4), static_cast<const uint8_t*>(s_rel_fp8),
            codebook_f32, scale_x, scale_w, rp, op, M, N, K, static_cast<int32_t>(gm), static_cast<int32_t>(gn));
    } else {
        if (vec16) w4a8_gemm_bf16_fused_kernel<false, true><<<g, 256, 0, stream>>>(
            q_x, static_cast<const uint8_t*>(q_w4), static_cast<const uint8_t*>(s_rel_fp8),
            codebook_f32, scale_x, scale_w, nullptr, op, M, N, K, static_cast<int32_t>(gm), static_cast<int32_t>(gn));
        else       w4a8_gemm_bf16_fused_kernel<false, false><<<g, 256, 0, stream>>>(
            q_x, static_cast<const uint8_t*>(q_w4), static_cast<const uint8_t*>(s_rel_fp8),
            codebook_f32, scale_x, scale_w, nullptr, op, M, N, K, static_cast<int32_t>(gm), static_cast<int32_t>(gn));
    }
    return cudaGetLastError();
}

FDIT_API cudaError_t fdit_w6a8_gemm_bf16(
    const int8_t* q_x,
    const void* q_w6,
    const void* s_rel_fp8,
    const float* scale_x,
    const float* scale_w,
    const void* residual_bf16,
    void* out_bf16,
    int32_t M, int32_t N, int32_t K,
    cudaStream_t stream)
{
    if (!q_x || !q_w6 || !s_rel_fp8 || !scale_x || !scale_w || !out_bf16)
        return cudaErrorInvalidValue;
    if (M <= 0 || N <= 0 || K <= 0 || (N & 127) != 0 || (K & 63) != 0)
        return cudaErrorInvalidValue;
    if (((reinterpret_cast<uintptr_t>(q_x) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(q_w6) & 7u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(scale_w) & 7u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(out_bf16) & 15u) != 0u) ||
        (residual_bf16 != nullptr && (reinterpret_cast<uintptr_t>(residual_bf16) & 15u) != 0u))
        return cudaErrorMisalignedAddress;
    ensure_gemm_carveout();
    int64_t gm = (static_cast<int64_t>(M) + kGM - 1) / kGM;
    int64_t gn = static_cast<int64_t>(N) / kGN;
    int64_t tot = gm * gn;
    if (tot <= 0 || tot > 0x7fffffffLL) return cudaErrorInvalidValue;
    auto* rp = static_cast<const __nv_bfloat16*>(residual_bf16);
    auto* op = static_cast<__nv_bfloat16*>(out_bf16);
    const bool vec16 = ((reinterpret_cast<uintptr_t>(q_w6) & 15u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(s_rel_fp8) & 1u) == 0u);
    uint32_t g = static_cast<uint32_t>(tot);
    if (rp) {
        if (vec16) w6a8_gemm_bf16_fused_kernel<true, true><<<g, 256, 0, stream>>>(
            q_x, static_cast<const uint8_t*>(q_w6), static_cast<const uint8_t*>(s_rel_fp8),
            scale_x, scale_w, rp, op, M, N, K, static_cast<int32_t>(gm), static_cast<int32_t>(gn));
        else       w6a8_gemm_bf16_fused_kernel<true, false><<<g, 256, 0, stream>>>(
            q_x, static_cast<const uint8_t*>(q_w6), static_cast<const uint8_t*>(s_rel_fp8),
            scale_x, scale_w, rp, op, M, N, K, static_cast<int32_t>(gm), static_cast<int32_t>(gn));
    } else {
        if (vec16) w6a8_gemm_bf16_fused_kernel<false, true><<<g, 256, 0, stream>>>(
            q_x, static_cast<const uint8_t*>(q_w6), static_cast<const uint8_t*>(s_rel_fp8),
            scale_x, scale_w, nullptr, op, M, N, K, static_cast<int32_t>(gm), static_cast<int32_t>(gn));
        else       w6a8_gemm_bf16_fused_kernel<false, false><<<g, 256, 0, stream>>>(
            q_x, static_cast<const uint8_t*>(q_w6), static_cast<const uint8_t*>(s_rel_fp8),
            scale_x, scale_w, nullptr, op, M, N, K, static_cast<int32_t>(gm), static_cast<int32_t>(gn));
    }
    return cudaGetLastError();
}

} /* extern "C" */
