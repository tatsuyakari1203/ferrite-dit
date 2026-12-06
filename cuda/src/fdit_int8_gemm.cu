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

static __device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
    __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3);
    __half h;
    memcpy(&h, &hr, sizeof(h));
    return __half2float(h);
}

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
static __device__ __forceinline__ uint4 unpack_w4_group16(uint2 raw, uint8_t sr_b, const float s_cb[16]) {
    float sr = fp8_e4m3_to_f32(sr_b);
    uint32_t words[2] = {raw.x, raw.y};
    uint32_t dst_w[4];
    #pragma unroll
    for (int w = 0; w < 2; ++w) {
        uint32_t bytes = words[w];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t b0 = (bytes >> (h * 16)) & 0xFFu;
            uint32_t b1 = (bytes >> (h * 16 + 8)) & 0xFFu;
            int8_t v0 = q_i8_safe(s_cb[b0 & 15u], sr);
            int8_t v1 = q_i8_safe(s_cb[(b0 >> 4) & 15u], sr);
            int8_t v2 = q_i8_safe(s_cb[b1 & 15u], sr);
            int8_t v3 = q_i8_safe(s_cb[(b1 >> 4) & 15u], sr);
            dst_w[w * 2 + h] =
                static_cast<uint32_t>(static_cast<uint8_t>(v0)) |
                (static_cast<uint32_t>(static_cast<uint8_t>(v1)) << 8) |
                (static_cast<uint32_t>(static_cast<uint8_t>(v2)) << 16) |
                (static_cast<uint32_t>(static_cast<uint8_t>(v3)) << 24);
        }
    }
    return make_uint4(dst_w[0], dst_w[1], dst_w[2], dst_w[3]);
}

static __device__ __forceinline__ uint4 unpack_w6_group16(uint2 lo_raw, uint32_t hi_raw, uint8_t sr_b) {
    float sr = fp8_e4m3_to_f32(sr_b);
    uint32_t lo_w[2] = {lo_raw.x, lo_raw.y};
    uint32_t dst_w[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        uint32_t lb = (lo_w[q >> 1] >> ((q & 1) * 16)) & 0xFFFFu;
        uint32_t hb = (hi_raw >> (q * 8)) & 0xFFu;
        uint32_t c0 = (lb & 15u)         | ((hb & 3u) << 4);
        uint32_t c1 = ((lb >> 4) & 15u)  | (((hb >> 2) & 3u) << 4);
        uint32_t c2 = ((lb >> 8) & 15u)  | (((hb >> 4) & 3u) << 4);
        uint32_t c3 = ((lb >> 12) & 15u) | (((hb >> 6) & 3u) << 4);
        int8_t v0 = q_i8_safe(static_cast<float>(static_cast<int32_t>(c0) - 32), sr);
        int8_t v1 = q_i8_safe(static_cast<float>(static_cast<int32_t>(c1) - 32), sr);
        int8_t v2 = q_i8_safe(static_cast<float>(static_cast<int32_t>(c2) - 32), sr);
        int8_t v3 = q_i8_safe(static_cast<float>(static_cast<int32_t>(c3) - 32), sr);
        dst_w[q] =
            static_cast<uint32_t>(static_cast<uint8_t>(v0)) |
            (static_cast<uint32_t>(static_cast<uint8_t>(v1)) << 8) |
            (static_cast<uint32_t>(static_cast<uint8_t>(v2)) << 16) |
            (static_cast<uint32_t>(static_cast<uint8_t>(v3)) << 24);
    }
    return make_uint4(dst_w[0], dst_w[1], dst_w[2], dst_w[3]);
}

/* ---- 2. Fused In-Register W4A8 / W6A8 Dequant + IMMA INT8 GEMM (0 d_w_unpack VRAM!) ---- */
template <int kBits, bool kHasResidual>
__global__ void __launch_bounds__(256, 2)
wxa8_gemm_bf16_fused_kernel(
    const int8_t* __restrict__ q_x,       /* [M, K] */
    const uint8_t* __restrict__ q_w,      /* W4: [N, K/2], W6: [N, 3*K/4] */
    const uint8_t* __restrict__ s_rel,    /* [N, K/16] FP8 E4M3FN */
    const float* __restrict__ codebook,   /* [16] F32 (W4 only, NULL -> uniform) */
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

    /* 2 stages = 32,768 B (fits 2 CTAs/SM in DEFAULT 48 KiB SMEM on both sm_86 & sm_120!) */
    __shared__ __align__(16) union {
        struct {
            uint4 a[2][kGM][kGK / 16];
            uint4 b[2][kGN][kGK / 16];
        } ab;
        uint32_t epi[kGM * (kGN / 2)];
    } smem;
    [[maybe_unused]] __shared__ float s_cb[16];
    if constexpr (kBits == 4) {
        if (tid < 16) s_cb[tid] = codebook ? codebook[tid] : (static_cast<float>(tid) - 8.0f);
        __syncthreads();
    }

    const int r0_ld = tid >> 2, r1_ld = r0_ld + 64, c_ld = tid & 3;
    const int swz_r0 = swz4(r0_ld, c_ld), swz_r1 = swz4(r1_ld, c_ld);
    const int32_t gm0 = m_base + r0_ld, gm1 = m_base + r1_ld;
    const int p_a0 = (gm0 < M) ? 1 : 0, p_a1 = (gm1 < M) ? 1 : 0;

    const int64_t K64 = static_cast<int64_t>(K);
    const int64_t w_stride = (kBits == 4) ? (K64 >> 1) : ((K64 * 3LL) >> 2);
    const int64_t sr_stride = K64 >> 4;

    const int8_t* g_a0 = q_x + static_cast<int64_t>(p_a0 ? gm0 : (M - 1)) * K64 + (c_ld << 4);
    const int8_t* g_a1 = q_x + static_cast<int64_t>(p_a1 ? gm1 : (M - 1)) * K64 + (c_ld << 4);
    const uint8_t* g_w0 = q_w + static_cast<int64_t>(n_base + r0_ld) * w_stride + (static_cast<int64_t>(c_ld) << 3);
    const uint8_t* g_w1 = q_w + static_cast<int64_t>(n_base + r1_ld) * w_stride + (static_cast<int64_t>(c_ld) << 3);
    [[maybe_unused]] const uint8_t* g_h0 = q_w + static_cast<int64_t>(n_base + r0_ld) * w_stride + (K64 >> 1) + (static_cast<int64_t>(c_ld) << 2);
    [[maybe_unused]] const uint8_t* g_h1 = q_w + static_cast<int64_t>(n_base + r1_ld) * w_stride + (K64 >> 1) + (static_cast<int64_t>(c_ld) << 2);
    const uint8_t* g_s0 = s_rel + static_cast<int64_t>(n_base + r0_ld) * sr_stride + c_ld;
    const uint8_t* g_s1 = s_rel + static_cast<int64_t>(n_base + r1_ld) * sr_stride + c_ld;

    const int32_t num_k = K >> 6;

    /* Prologue: load & unpack stage 0 (q_w validated 8-B aligned; K%64==0 => w_stride%16==0!) */
    cp_async_cg_16_pred(&smem.ab.a[0][r0_ld][swz_r0], g_a0, p_a0);
    cp_async_cg_16_pred(&smem.ab.a[0][r1_ld][swz_r1], g_a1, p_a1);
    cp_async_commit();
    {
        uint2 lo0 = __ldg(reinterpret_cast<const uint2*>(g_w0));
        uint2 lo1 = __ldg(reinterpret_cast<const uint2*>(g_w1));
        uint8_t s0 = __ldg(g_s0), s1 = __ldg(g_s1);
        if constexpr (kBits == 4) {
            smem.ab.b[0][r0_ld][swz_r0] = unpack_w4_group16(lo0, s0, s_cb);
            smem.ab.b[0][r1_ld][swz_r1] = unpack_w4_group16(lo1, s1, s_cb);
        } else {
            uint32_t h0 = __ldg(reinterpret_cast<const uint32_t*>(g_h0));
            uint32_t h1 = __ldg(reinterpret_cast<const uint32_t*>(g_h1));
            smem.ab.b[0][r0_ld][swz_r0] = unpack_w6_group16(lo0, h0, s0);
            smem.ab.b[0][r1_ld][swz_r1] = unpack_w6_group16(lo1, h1, s1);
        }
    }
    cp_async_wait<0>();
    __syncthreads();

    int32_t acc[2][8][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0;

    const int ldm_r = lane & 15, ldm_c = lane >> 4;
    const int am0_r = wm * 32 + ldm_r, am1_r = am0_r + 16, bn0_r = wn * 64 + ldm_r;

    for (int32_t kt = 0; kt < num_k; ++kt) {
        int cur = kt & 1;
        int nxt = cur ^ 1;
        uint2 lo0_n{}, lo1_n{};
        [[maybe_unused]] uint32_t h0_n = 0u, h1_n = 0u;
        uint8_t s0_n = 0u, s1_n = 0u;
        bool has_nxt = (kt + 1 < num_k);
        if (has_nxt) {
            int64_t k_next = static_cast<int64_t>(kt + 1);
            cp_async_cg_16_pred(&smem.ab.a[nxt][r0_ld][swz_r0], g_a0 + (k_next << 6), p_a0);
            cp_async_cg_16_pred(&smem.ab.a[nxt][r1_ld][swz_r1], g_a1 + (k_next << 6), p_a1);
            cp_async_commit();
            /* Issue compact packed W4/W6 global loads (LDG.E.64/32) BEFORE 32 IMMAs! */
            int64_t lo_off = k_next << 5; /* 32 bytes / K-tile of 64 */
            lo0_n = __ldg(reinterpret_cast<const uint2*>(g_w0 + lo_off));
            lo1_n = __ldg(reinterpret_cast<const uint2*>(g_w1 + lo_off));
            s0_n = __ldg(g_s0 + (k_next << 2));
            s1_n = __ldg(g_s1 + (k_next << 2));
            if constexpr (kBits == 6) {
                int64_t hi_off = k_next << 4; /* 16 bytes / K-tile of 64 */
                h0_n = __ldg(reinterpret_cast<const uint32_t*>(g_h0 + hi_off));
                h1_n = __ldg(reinterpret_cast<const uint32_t*>(g_h1 + hi_off));
            }
        }

        compute_stage_bk64(smem.ab.a[cur], smem.ab.b[cur], am0_r, am1_r, bn0_r, ldm_c, acc);

        if (has_nxt) {
            if constexpr (kBits == 4) {
                smem.ab.b[nxt][r0_ld][swz_r0] = unpack_w4_group16(lo0_n, s0_n, s_cb);
                smem.ab.b[nxt][r1_ld][swz_r1] = unpack_w4_group16(lo1_n, s1_n, s_cb);
            } else {
                smem.ab.b[nxt][r0_ld][swz_r0] = unpack_w6_group16(lo0_n, h0_n, s0_n);
                smem.ab.b[nxt][r1_ld][swz_r1] = unpack_w6_group16(lo1_n, h1_n, s1_n);
            }
            cp_async_wait<0>();
            __syncthreads();
        }
    }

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
    (void)cudaFuncSetAttribute(wxa8_gemm_bf16_fused_kernel<4, false>,
        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(wxa8_gemm_bf16_fused_kernel<4, true>,
        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(wxa8_gemm_bf16_fused_kernel<6, false>,
        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(wxa8_gemm_bf16_fused_kernel<6, true>,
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
    if (rp) wxa8_gemm_bf16_fused_kernel<4, true><<<static_cast<uint32_t>(tot), 256, 0, stream>>>(
        q_x, static_cast<const uint8_t*>(q_w4), static_cast<const uint8_t*>(s_rel_fp8),
        codebook_f32, scale_x, scale_w, rp, op, M, N, K, static_cast<int32_t>(gm), static_cast<int32_t>(gn));
    else    wxa8_gemm_bf16_fused_kernel<4, false><<<static_cast<uint32_t>(tot), 256, 0, stream>>>(
        q_x, static_cast<const uint8_t*>(q_w4), static_cast<const uint8_t*>(s_rel_fp8),
        codebook_f32, scale_x, scale_w, nullptr, op, M, N, K, static_cast<int32_t>(gm), static_cast<int32_t>(gn));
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
    if (rp) wxa8_gemm_bf16_fused_kernel<6, true><<<static_cast<uint32_t>(tot), 256, 0, stream>>>(
        q_x, static_cast<const uint8_t*>(q_w6), static_cast<const uint8_t*>(s_rel_fp8),
        nullptr, scale_x, scale_w, rp, op, M, N, K, static_cast<int32_t>(gm), static_cast<int32_t>(gn));
    else    wxa8_gemm_bf16_fused_kernel<6, false><<<static_cast<uint32_t>(tot), 256, 0, stream>>>(
        q_x, static_cast<const uint8_t*>(q_w6), static_cast<const uint8_t*>(s_rel_fp8),
        nullptr, scale_x, scale_w, nullptr, op, M, N, K, static_cast<int32_t>(gm), static_cast<int32_t>(gn));
    return cudaGetLastError();
}

} /* extern "C" */
