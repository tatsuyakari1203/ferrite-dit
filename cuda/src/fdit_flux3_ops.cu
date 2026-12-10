/*
 * Ferrite-DiT Phase B — Standalone Flux3 CUDA Operators (sm_86 + sm_120, Win/Linux).
 *
 * Includes:
 *   1. cuBLASLt IMMA INT8 GEMM (s8 x s8 -> s32) + fused per-row (sx * sw) [+ residual] -> BF16.
 *   2. cuBLASLt BF16 GEMM (bf16 x bf16 -> fp32 acc -> bf16) for unquantized layers.
 *   3. Register-resident fused RMSNorm(128) + 4-axis RoPE ([32,32,32,32]) on packed qkv.
 *   4. WMMA BF16->FP32 online-softmax tiled FlashAttention (D=128, zero O(N^2) VRAM!).
 *   5. Gated residual add, AdaLN->BF16, SiLU, Add, 2D transpose.
 */
#include "ferrite_dit_api.h"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <atomic>
#include <cmath>
#include <mutex>
#include <unordered_map>

namespace {

/* Phase K-5: deterministic per-block partial-sum ring for FBC delta-L1 (zero atomicAdd, zero cudaMalloc,
 * capture-safe). 8 slots x 512 blocks x 2 floats = 32 KiB of device .bss. */
constexpr int32_t kFbcMaxBlocks = 512;
constexpr int32_t kFbcRingSlots = 8;
static __device__ float g_fbc_part[kFbcRingSlots][kFbcMaxBlocks * 2];
static std::atomic<uint32_t> g_fbc_slot_seq{0u};

static __device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

/* Portable device -inf without MSVC UCRT INFINITY overflow macro (#221-D under NVCC). */
static __device__ __forceinline__ float neg_inf_f32() {
    return __int_as_float(static_cast<int>(0xff800000u));
}

static __device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

/* ---- 1. Fused INT32 -> BF16 dequantization epilogue (optional residual add, in-place safe) ---- */
__global__ void dequant_i32_to_bf16_vec4_kernel(
    const int32_t* __restrict__ acc,
    const float* __restrict__ sx,
    const float* __restrict__ sw,
    const __nv_bfloat16* residual,
    __nv_bfloat16* out,
    int32_t M,
    int32_t N)
{
    int64_t idx4 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int32_t n4 = N >> 2;
    int64_t total4 = static_cast<int64_t>(M) * n4;
    if (idx4 >= total4) return;
    int32_t row = static_cast<int32_t>(idx4 / n4);
    int32_t col = static_cast<int32_t>(idx4 - static_cast<int64_t>(row) * n4) << 2;
    int64_t off = static_cast<int64_t>(row) * N + col;

    float s_row = sx[row];
    int4 iv = *reinterpret_cast<const int4*>(acc + off);
    float4 wv = *reinterpret_cast<const float4*>(sw + col);

    float f0 = static_cast<float>(iv.x) * (s_row * wv.x);
    float f1 = static_cast<float>(iv.y) * (s_row * wv.y);
    float f2 = static_cast<float>(iv.z) * (s_row * wv.z);
    float f3 = static_cast<float>(iv.w) * (s_row * wv.w);

    if (residual != nullptr) {
        uint2 rraw = *reinterpret_cast<const uint2*>(residual + off);
        __nv_bfloat162 r0, r1;
        memcpy(&r0, &rraw.x, sizeof(r0));
        memcpy(&r1, &rraw.y, sizeof(r1));
        float2 rf0 = __bfloat1622float2(r0);
        float2 rf1 = __bfloat1622float2(r1);
        /* Match comfy_kitchen epilogue: round GEMM output to BF16 before residual add! */
        f0 = __bfloat162float(__float2bfloat16(f0)) + rf0.x;
        f1 = __bfloat162float(__float2bfloat16(f1)) + rf0.y;
        f2 = __bfloat162float(__float2bfloat16(f2)) + rf1.x;
        f3 = __bfloat162float(__float2bfloat16(f3)) + rf1.y;
    }

    __nv_bfloat162 o0 = __floats2bfloat162_rn(f0, f1);
    __nv_bfloat162 o1 = __floats2bfloat162_rn(f2, f3);
    uint2 oraw;
    memcpy(&oraw.x, &o0, sizeof(o0));
    memcpy(&oraw.y, &o1, sizeof(o1));
    *reinterpret_cast<uint2*>(out + off) = oraw;
}

__global__ void dequant_i32_to_bf16_scalar_kernel(
    const int32_t* __restrict__ acc,
    const float* __restrict__ sx,
    const float* __restrict__ sw,
    const __nv_bfloat16* residual,
    __nv_bfloat16* out,
    int32_t M,
    int32_t N)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(M) * N;
    if (idx >= total) return;
    int32_t row = static_cast<int32_t>(idx / N);
    int32_t col = static_cast<int32_t>(idx - static_cast<int64_t>(row) * N);
    float v = static_cast<float>(acc[idx]) * (sx[row] * sw[col]);
    if (residual != nullptr) {
        v = __bfloat162float(__float2bfloat16(v)) + __bfloat162float(residual[idx]);
    }
    out[idx] = __float2bfloat16(v);
}

/* Heuristic algo cache keyed by (dev, kind, M, N, K, ws_bytes) (#282 P2-1). */
struct GemmKey {
    int32_t dev;
    int32_t kind; /* 0 = INT8, 1 = BF16 */
    int32_t M, N, K;
    size_t ws_bytes;
    bool operator==(const GemmKey& o) const {
        return dev == o.dev && kind == o.kind && M == o.M && N == o.N && K == o.K && ws_bytes == o.ws_bytes;
    }
};

struct GemmKeyHash {
    size_t operator()(const GemmKey& k) const {
        uint64_t h = (static_cast<uint64_t>(k.dev) << 4) ^ static_cast<uint64_t>(k.kind);
        h = (h * 1315423911ULL) ^ static_cast<uint64_t>(k.M);
        h = (h * 1315423911ULL) ^ static_cast<uint64_t>(k.N);
        h = (h * 1315423911ULL) ^ static_cast<uint64_t>(k.K);
        h = (h * 1315423911ULL) ^ static_cast<uint64_t>(k.ws_bytes);
        return static_cast<size_t>(h);
    }
};

static std::mutex g_algo_mu;
static std::unordered_map<GemmKey, cublasLtMatmulAlgo_t, GemmKeyHash> g_algo_cache;

struct RopeOmegaLut {
    float om[16];
};

/* Compile-time-resolved LUT read: full 16-way switch keeps every access at a constant index so the
 * host FP64 omega values live in scalar registers (no dynamic lut.om[i] -> no STACK/LOCAL spill!). */
__device__ __forceinline__ float rope_omega_at(const RopeOmegaLut& lut, int32_t idx) {
    switch (idx) {
        case 0:  return lut.om[0];
        case 1:  return lut.om[1];
        case 2:  return lut.om[2];
        case 3:  return lut.om[3];
        case 4:  return lut.om[4];
        case 5:  return lut.om[5];
        case 6:  return lut.om[6];
        case 7:  return lut.om[7];
        case 8:  return lut.om[8];
        case 9:  return lut.om[9];
        case 10: return lut.om[10];
        case 11: return lut.om[11];
        case 12: return lut.om[12];
        case 13: return lut.om[13];
        case 14: return lut.om[14];
        default: return lut.om[15];
    }
}

/* ---- 2. Fused RMSNorm(128, eps) + 4-axis RoPE ([32,32,32,32]) on packed qkv [N, 3*H*128] ----
 * Optional 192 B device LUT d_omega_lut48 = [base[16], y[16], x[16]] for zero-recapture DyPE! */
__global__ void qknorm_rope_4d_qkv_kernel(
    __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ q_scale,
    const __nv_bfloat16* __restrict__ k_scale,
    const float* __restrict__ pos4,
    int32_t N,
    int32_t num_heads,
    float eps,
    RopeOmegaLut lut,
    const float* __restrict__ d_omega_lut48 = nullptr)
{
    /* 1 warp (32 lanes x 4 floats = 128) handles one (token, head, is_k) vector! */
    int64_t work = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int64_t total = static_cast<int64_t>(N) * num_heads * 2;
    if (work >= total) return;

    int32_t lane = threadIdx.x & 31;
    int32_t is_k = static_cast<int32_t>(work & 1);
    int64_t th = work >> 1;
    int32_t head = static_cast<int32_t>(th % num_heads);
    int32_t tok  = static_cast<int32_t>(th / num_heads);

    int32_t Hdim = num_heads * 128;
    int64_t base = static_cast<int64_t>(tok) * (3 * Hdim) + (is_k ? Hdim : 0) + head * 128 + lane * 4;
    const __nv_bfloat16* w_sc = (is_k ? k_scale : q_scale) + lane * 4;

    uint2 xraw = *reinterpret_cast<const uint2*>(qkv + base);
    uint2 sraw = *reinterpret_cast<const uint2*>(w_sc);
    __nv_bfloat162 x0, x1, s0, s1;
    memcpy(&x0, &xraw.x, sizeof(x0));
    memcpy(&x1, &xraw.y, sizeof(x1));
    memcpy(&s0, &sraw.x, sizeof(s0));
    memcpy(&s1, &sraw.y, sizeof(s1));
    float2 fx0 = __bfloat1622float2(x0);
    float2 fx1 = __bfloat1622float2(x1);
    float2 fs0 = __bfloat1622float2(s0);
    float2 fs1 = __bfloat1622float2(s1);

    float ss = fx0.x * fx0.x + fx0.y * fx0.y + fx1.x * fx1.x + fx1.y * fx1.y;
    float inv_rms = rsqrtf(warp_sum(ss) * (1.0f / 128.0f) + eps);

    float v0 = fx0.x * inv_rms * fs0.x;
    float v1 = fx0.y * inv_rms * fs0.y;
    float v2 = fx1.x * inv_rms * fs1.x;
    float v3 = fx1.y * inv_rms * fs1.y;

    /* 4 axes of 32 dims = 8 lanes per axis (lane >> 3); each lane holds 2 complex pairs! */
    int32_t axis = lane >> 3;          /* 0..3 */
    int32_t pair0 = (lane & 7) * 2;    /* 0,2,4,...,14 */
    int32_t pair1 = pair0 + 1;         /* 1,3,5,...,15 */
    float p = pos4[static_cast<int64_t>(tok) * 4 + axis];

    float om0, om1;
    if (d_omega_lut48 != nullptr) {
        int32_t row_off = (axis == 1) ? 16 : ((axis == 2) ? 32 : 0);
        om0 = d_omega_lut48[row_off + pair0];
        om1 = d_omega_lut48[row_off + pair1];
    } else {
        om0 = rope_omega_at(lut, pair0);
        om1 = rope_omega_at(lut, pair1);
    }
    float sn0, cs0, sn1, cs1;
    __sincosf(p * om0, &sn0, &cs0);
    __sincosf(p * om1, &sn1, &cs1);

    float r0 = v0 * cs0 - v1 * sn0;
    float r1 = v0 * sn0 + v1 * cs0;
    float r2 = v2 * cs1 - v3 * sn1;
    float r3 = v2 * sn1 + v3 * cs1;

    __nv_bfloat162 o0 = __floats2bfloat162_rn(r0, r1);
    __nv_bfloat162 o1 = __floats2bfloat162_rn(r2, r3);
    uint2 oraw;
    memcpy(&oraw.x, &o0, sizeof(o0));
    memcpy(&oraw.y, &o1, sizeof(o1));
    *reinterpret_cast<uint2*>(qkv + base) = oraw;
}

/* ---- 3. Register-Only mma.sync.m16n8k16 FlashAttention-2 (D=128, sm_80/86/89/120!) ----
 * Grid: (ceil(N / 64), num_heads). Block: 128 threads (4 warps x 16 query rows).
 * Zero SMEM for S, P, or O rescaling! Both softmax & O accumulation stay 100% in registers!
 * SMEM = s_k[64][136] + s_v[64][136] bf16 = 34,816 B (< 48 KiB -> 2 CTAs/SM occupancy!).
 */
constexpr int kFA_Br = 64;
constexpr int kFA_Bc = 64;
constexpr int kFA_D  = 128;
constexpr int kFA_LD = 136; /* +8 bf16 padding to avoid SMEM bank conflicts on V loads */

static __device__ __forceinline__ void mma_m16n8k16_bf16(
    float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4])
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
#else
    (void)a; (void)b;
    d[0] = c[0]; d[1] = c[1]; d[2] = c[2]; d[3] = c[3];
#endif
}

static __device__ __forceinline__ uint32_t pack_bf16x2_u32(float f0, float f1) {
    __nv_bfloat162 h = __floats2bfloat162_rn(f0, f1);
    uint32_t u;
    memcpy(&u, &h, sizeof(u));
    return u;
}

static __device__ __forceinline__ uint32_t load_bf16x2_u32(const __nv_bfloat16* p) {
    uint32_t u;
    memcpy(&u, p, sizeof(u));
    return u;
}

static __device__ __forceinline__ uint32_t pack_two_bf16(__nv_bfloat16 a, __nv_bfloat16 b) {
    uint16_t ua, ub;
    memcpy(&ua, &a, sizeof(ua));
    memcpy(&ub, &b, sizeof(ub));
    return static_cast<uint32_t>(ua) | (static_cast<uint32_t>(ub) << 16);
}

template <bool kHasRef = false, bool kEmitLse = false>
__global__ void __launch_bounds__(128, 2)
flash_attn_mma_qkv_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ out,
    int32_t N,
    int32_t num_heads,
    const __nv_bfloat16* __restrict__ kv_ref = nullptr,
    int32_t N_ref = 0,
    float* __restrict__ out_lse_log2 = nullptr)
{
    const int32_t q_blk = blockIdx.x;
    const int32_t head  = blockIdx.y;
    const int32_t tid   = threadIdx.x;
    const int32_t warp  = tid >> 5;
    const int32_t lane  = tid & 31;
    const int32_t g     = lane >> 2;        /* 0..7 */
    const int32_t t     = (lane & 3) << 1;  /* 0, 2, 4, 6 */

    const int32_t Hdim = num_heads * kFA_D;
    const int32_t stride_qkv = 3 * Hdim;
    const int32_t q_row0 = q_blk * kFA_Br;
    /* Multiply in log2 domain so we can use fast hardware exp2f! (1/sqrt(128) * log2(e)) */
    const float scale_log2 = 0.08838834764831844f * 1.4426950408889634f;

    __shared__ __align__(16) __nv_bfloat16 s_k[kFA_Bc][kFA_LD];
    __shared__ __align__(16) __nv_bfloat16 s_v[kFA_Bc][kFA_LD];

    /* 1. Stage Q [64, 128] once through s_k, then keep Q permanently in 32 registers/thread! */
    for (int i = tid; i < (kFA_Br * kFA_D) / 8; i += 128) {
        int r = i >> 4;
        int c = (i & 15) << 3;
        int gr = q_row0 + r;
        uint4 qv = (gr < N)
            ? *reinterpret_cast<const uint4*>(qkv + static_cast<int64_t>(gr) * stride_qkv + head * kFA_D + c)
            : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&s_k[r][c]) = qv;
    }
    __syncthreads();

    uint32_t q_reg[8][4];
    const int wr0 = warp * 16 + g;
    const int wr1 = wr0 + 8;
    #pragma unroll
    for (int kd = 0; kd < 8; ++kd) {
        int c0 = kd * 16 + t;
        q_reg[kd][0] = load_bf16x2_u32(&s_k[wr0][c0]);
        q_reg[kd][1] = load_bf16x2_u32(&s_k[wr1][c0]);
        q_reg[kd][2] = load_bf16x2_u32(&s_k[wr0][c0 + 8]);
        q_reg[kd][3] = load_bf16x2_u32(&s_k[wr1][c0 + 8]);
    }
    __syncthreads();

    /* 2. Output accumulator O[16, 128] = 16 tiles of m16n8 (64 floats) in registers! */
    float o_reg[16][4];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        o_reg[j][0] = 0.0f; o_reg[j][1] = 0.0f; o_reg[j][2] = 0.0f; o_reg[j][3] = 0.0f;
    }
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f;

    const int32_t N_kv = kHasRef ? (N + N_ref) : N;
    const int32_t num_ktiles = (N_kv + kFA_Bc - 1) / kFA_Bc;
    for (int32_t kt = 0; kt < num_ktiles; ++kt) {
        const int32_t k_row0 = kt * kFA_Bc;
        /* Coalesced 16-byte loads of K[64,128] and V[64,128] */
        for (int i = tid; i < (kFA_Bc * kFA_D) / 8; i += 128) {
            int r = i >> 4;
            int c = (i & 15) << 3;
            int gr = k_row0 + r;
            uint4 kv = make_uint4(0, 0, 0, 0);
            uint4 vv = make_uint4(0, 0, 0, 0);
            if (gr < N) {
                int64_t off = static_cast<int64_t>(gr) * stride_qkv + head * kFA_D + c;
                kv = *reinterpret_cast<const uint4*>(qkv + off + Hdim);
                vv = *reinterpret_cast<const uint4*>(qkv + off + 2 * Hdim);
            } else if constexpr (kHasRef) {
                if (gr < N_kv) {
                    int64_t roff = static_cast<int64_t>(gr - N) * (2 * Hdim) + head * kFA_D + c;
                    kv = *reinterpret_cast<const uint4*>(kv_ref + roff);
                    vv = *reinterpret_cast<const uint4*>(kv_ref + roff + Hdim);
                }
            }
            *reinterpret_cast<uint4*>(&s_k[r][c]) = kv;
            *reinterpret_cast<uint4*>(&s_v[r][c]) = vv;
        }
        __syncthreads();

        /* S[16, 64] = Q[16, 128] @ K^T[128, 64] = 8 tiles of m16n8 in registers! */
        float s_reg[8][4];
        #pragma unroll
        for (int jb = 0; jb < 8; ++jb) {
            s_reg[jb][0] = 0.0f; s_reg[jb][1] = 0.0f; s_reg[jb][2] = 0.0f; s_reg[jb][3] = 0.0f;
            int kr = jb * 8 + g;
            #pragma unroll
            for (int kd = 0; kd < 8; ++kd) {
                int kc = kd * 16 + t;
                uint32_t kb[2];
                kb[0] = load_bf16x2_u32(&s_k[kr][kc]);
                kb[1] = load_bf16x2_u32(&s_k[kr][kc + 8]);
                mma_m16n8k16_bf16(s_reg[jb], q_reg[kd], kb, s_reg[jb]);
            }
        }

        /* Mask out-of-bounds key columns and find row max across 4-lane quad (masks 1, 2) */
        float rm0 = -1e30f, rm1 = -1e30f;
        #pragma unroll
        for (int jb = 0; jb < 8; ++jb) {
            int c_a = k_row0 + jb * 8 + t;
            int c_b = c_a + 1;
            float v0a = (c_a < N_kv) ? (s_reg[jb][0] * scale_log2) : neg_inf_f32();
            float v0b = (c_b < N_kv) ? (s_reg[jb][1] * scale_log2) : neg_inf_f32();
            float v1a = (c_a < N_kv) ? (s_reg[jb][2] * scale_log2) : neg_inf_f32();
            float v1b = (c_b < N_kv) ? (s_reg[jb][3] * scale_log2) : neg_inf_f32();
            s_reg[jb][0] = v0a; s_reg[jb][1] = v0b; s_reg[jb][2] = v1a; s_reg[jb][3] = v1b;
            rm0 = fmaxf(rm0, fmaxf(v0a, v0b));
            rm1 = fmaxf(rm1, fmaxf(v1a, v1b));
        }
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

        float m0_new = fmaxf(m0, rm0);
        float m1_new = fmaxf(m1, rm1);
        float a0 = (kt > 0) ? exp2f(m0 - m0_new) : 0.0f;
        float a1 = (kt > 0) ? exp2f(m1 - m1_new) : 0.0f;
        m0 = m0_new;
        m1 = m1_new;

        /* Rescale O accumulator 100% IN REGISTERS (0 SMEM traffic!!) */
        if (kt > 0) {
            #pragma unroll
            for (int od = 0; od < 16; ++od) {
                o_reg[od][0] *= a0; o_reg[od][1] *= a0;
                o_reg[od][2] *= a1; o_reg[od][3] *= a1;
            }
        }

        /* Compute P = exp2(S - m_new), rowsum, and pack P directly into m16n8k16 A fragments! */
        float ps0 = 0.0f, ps1 = 0.0f;
        uint32_t p_reg[4][4];
        #pragma unroll
        for (int kp = 0; kp < 4; ++kp) {
            int j0 = kp * 2;
            int j1 = j0 + 1;
            float p00 = isfinite(s_reg[j0][0]) ? exp2f(s_reg[j0][0] - m0) : 0.0f;
            float p01 = isfinite(s_reg[j0][1]) ? exp2f(s_reg[j0][1] - m0) : 0.0f;
            float p10 = isfinite(s_reg[j0][2]) ? exp2f(s_reg[j0][2] - m1) : 0.0f;
            float p11 = isfinite(s_reg[j0][3]) ? exp2f(s_reg[j0][3] - m1) : 0.0f;
            float q00 = isfinite(s_reg[j1][0]) ? exp2f(s_reg[j1][0] - m0) : 0.0f;
            float q01 = isfinite(s_reg[j1][1]) ? exp2f(s_reg[j1][1] - m0) : 0.0f;
            float q10 = isfinite(s_reg[j1][2]) ? exp2f(s_reg[j1][2] - m1) : 0.0f;
            float q11 = isfinite(s_reg[j1][3]) ? exp2f(s_reg[j1][3] - m1) : 0.0f;
            ps0 += (p00 + p01) + (q00 + q01);
            ps1 += (p10 + p11) + (q10 + q11);
            p_reg[kp][0] = pack_bf16x2_u32(p00, p01);
            p_reg[kp][1] = pack_bf16x2_u32(p10, p11);
            p_reg[kp][2] = pack_bf16x2_u32(q00, q01);
            p_reg[kp][3] = pack_bf16x2_u32(q10, q11);
        }
        ps0 += __shfl_xor_sync(0xffffffffu, ps0, 1);
        ps0 += __shfl_xor_sync(0xffffffffu, ps0, 2);
        ps1 += __shfl_xor_sync(0xffffffffu, ps1, 1);
        ps1 += __shfl_xor_sync(0xffffffffu, ps1, 2);
        l0 = l0 * a0 + ps0;
        l1 = l1 * a1 + ps1;

        /* O[16, 128] += P[16, 64] @ V[64, 128] via native mma.sync.m16n8k16! */
        #pragma unroll
        for (int kp = 0; kp < 4; ++kp) {
            int vr = kp * 16 + t;
            #pragma unroll
            for (int od = 0; od < 16; ++od) {
                int vc = od * 8 + g;
                uint32_t vb[2];
                vb[0] = pack_two_bf16(s_v[vr][vc],     s_v[vr + 1][vc]);
                vb[1] = pack_two_bf16(s_v[vr + 8][vc], s_v[vr + 9][vc]);
                mma_m16n8k16_bf16(o_reg[od], p_reg[kp], vb, o_reg[od]);
            }
        }
        __syncthreads();
    }

    /* 3. Normalize by 1/l and store BF16x2 directly to global memory (0 SMEM epilogue!) */
    const float inv_l0 = 1.0f / fmaxf(l0, 1e-30f);
    const float inv_l1 = 1.0f / fmaxf(l1, 1e-30f);
    const int32_t gr0 = q_row0 + wr0;
    const int32_t gr1 = q_row0 + wr1;
    if constexpr (kEmitLse) {
        if ((lane & 3) == 0 && out_lse_log2 != nullptr) {
            if (gr0 < N) out_lse_log2[static_cast<int64_t>(gr0) * num_heads + head] = m0 + log2f(fmaxf(l0, 1e-30f));
            if (gr1 < N) out_lse_log2[static_cast<int64_t>(gr1) * num_heads + head] = m1 + log2f(fmaxf(l1, 1e-30f));
        }
    }
    #pragma unroll
    for (int od = 0; od < 16; ++od) {
        int col = head * kFA_D + od * 8 + t;
        if (gr0 < N) {
            uint32_t u0 = pack_bf16x2_u32(o_reg[od][0] * inv_l0, o_reg[od][1] * inv_l0);
            memcpy(out + static_cast<int64_t>(gr0) * Hdim + col, &u0, sizeof(u0));
        }
        if (gr1 < N) {
            uint32_t u1 = pack_bf16x2_u32(o_reg[od][2] * inv_l1, o_reg[od][3] * inv_l1);
            memcpy(out + static_cast<int64_t>(gr1) * Hdim + col, &u1, sizeof(u1));
        }
    }
}

/* ===== FM-36 E1-v2c Slice 2: Attentive Eraser (AAS+SS, arXiv:2412.12974) FA2 MMA kernel.
 * Mirrors flash_attn_mma_qkv_bf16_kernel 100% (same register-resident online softmax & O
 * accumulation, same mma fragment layout) and adds a per-key-column additive logit bias
 * tagged from the sanitized latent mask (FM-36 P1-1: the soft [0,1] mask weight is
 * PRESERVED as a continuous tag -- never hard-binarized at 0.5):
 *   s_kmask[j]: target img keys -> soft weight w_j in [0,1]; aligned ref[0] keys -> 2 + w_j;
 *               text keys -> -1.0f; neutral / OOB -> -2.0f.
 * Query rows: target img -> soft weight qm in [0,1]; txt / ref rows -> qm = -1.0f (untouched).
 * kFgOnly == true  (bg_to_fg_bias == 0): fast tile early-exit via __syncthreads_or(has_fg)
 *   and writes ONLY qm > 0 rows (+ their out_lse_log2 when nag_on) after the standard
 *   run_attn, so every bg/txt/ref row stays 0-ULP bit-exact.
 * kFgOnly == false (bg_to_fg_bias > 0): replaces run_attn in 1 exact BF16 MMA pass.
 * SMEM = s_k/s_v (34,816 B) + s_kmask[64] (256 B) = 35,072 B < 48 KiB, STACK:0 LOCAL:0.
 * Finite suppress_bias <= 80.0f guarantees zero NaN even on an all-ones mask. */
static __device__ __forceinline__ float eraser_soft_w(
    const float* __restrict__ d_mask, int32_t mi, int32_t mask_len)
{
    return (mi >= 0 && mi < mask_len) ? fminf(fmaxf(d_mask[mi], 0.0f), 1.0f) : 0.0f;
}

static __device__ __forceinline__ float eraser_ktag(
    int32_t j, int32_t N_kv, const float* __restrict__ d_mask, int32_t mask_len,
    int32_t n_img, int32_t q_img_off, int32_t t_lo, int32_t t_hi,
    int32_t r0_lo, int32_t r0_hi)
{
    if (j >= N_kv) return -2.0f;                                /* OOB / kv-ref cache -> neutral */
    if (j >= q_img_off && j < q_img_off + n_img)                /* target image keys */
        return eraser_soft_w(d_mask, j - q_img_off, mask_len);
    if (j >= r0_lo && j < r0_hi)                                /* aligned ref[0] keys */
        return 2.0f + eraser_soft_w(d_mask, j - r0_lo, mask_len);
    if (j >= t_lo && j < t_hi) return -1.0f;                    /* text keys */
    return -2.0f;                                               /* other refs / neutral */
}

static __device__ __forceinline__ float eraser_qtag(
    int32_t i, const float* __restrict__ d_mask, int32_t mask_len, int32_t n_img, int32_t q_img_off)
{
    if (i >= q_img_off && i < q_img_off + n_img)
        return eraser_soft_w(d_mask, i - q_img_off, mask_len);
    return -1.0f;                                               /* txt / ref queries untouched */
}

/* FM-36 P0-3: scores live in the log2 domain (exp2f softmax), so every natural-log bias must be
 * scaled by log2(e) to act as an exact e^b weight ratio. FM-36 P0-4: txt_suppress_bias only
 * fires on FOREGROUND queries (qm > 0); bg/txt/ref queries stay untouched on text keys.
 * FM-36 hop-2 P0: TRUE ERASURE POLARITY (AAS+SS) -- erased-region (fg, qm > 0) queries must
 * AVOID the erased object: suppress_bias DECREMENTES foreground/object keys while
 * activate_bias INCREMENTES background keys, so attention flows from the erased region into
 * the surrounding background instead of locking the object in. FM-36 P1-1: both tags are the
 * continuous soft mask weight w in [0,1], so the AAS decrement scales by the key's erasure
 * weight wk and the SS activation by (1 - wk). FM-36 P0-2: ss_scale is a TEMPERATURE on the
 * fg pre-softmax logits (scaled by 1/(1+ss_scale) in the kernel), NOT a divisor on act_bias. */
static __device__ __forceinline__ float eraser_bias(
    float qm, float kt, float sup_bias, float act_ss, float bg2fg_bias, float txt_sup_bias,
    bool has_ref0)
{
    constexpr float kEraserLog2E = 1.4426950408889634f;
    if (qm < 0.0f) return 0.0f;                                 /* non-target query rows */
    if (kt == -2.0f) return 0.0f;                               /* neutral / OOB columns */
    if (kt == -1.0f) return (qm > 0.0f) ? (-txt_sup_bias * kEraserLog2E) : 0.0f; /* fg query -> text key */
    const bool is_ref0 = (kt >= 2.0f);                          /* aligned ref[0] source-object key */
    const float wk = is_ref0 ? (kt - 2.0f) : kt;                /* erased-object weight of the key in [0,1] */
    /* FM-36 hop-6 P1-1b: AAS decrement + SS activation COMBINED into one continuous function of
     * wk -- the old `if (wk > 0.0f)` split jumped at wk=0+ (bias -> 0 vs act_ss) and made the
     * (1 - wk) SS term dead for every partial key. Now bias(wk) = -sup*wk + act*(1-wk) is exact
     * at wk=0 (pure activation) and wk=1 (pure suppression), and stays live in between.
     * FM-36 E1-v2c calib: when an aligned ref[0] exists, target x_t self-keys get a 0.15x
     * attenuated suppression so intra-mask texture coherence survives; ref[0] object keys keep
     * the FULL -sup*wk to stop copy-pasting the erased object, and ref-less erasure
     * (r0_hi == r0_lo) keeps full suppression on x_t. */
    if (qm > 0.0f) {
        const float eff_sup = (has_ref0 && !is_ref0) ? (0.15f * sup_bias) : sup_bias;
        return (-eff_sup * wk + act_ss * (1.0f - wk)) * kEraserLog2E;
    }
    return -bg2fg_bias * wk * kEraserLog2E;                     /* bg2fg>0 full-pass rows (qm == 0) */
}

template <bool kFgOnly>
__global__ void __launch_bounds__(128, 2)
flash_attn_mma_eraser_qkv_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ out,
    int32_t N,
    int32_t num_heads,
    const __nv_bfloat16* __restrict__ kv_ref,
    int32_t N_ref,
    float* __restrict__ out_lse_log2,
    const float* __restrict__ d_mask,
    int32_t mask_len,
    int32_t n_img,
    int32_t q_img_off,
    int32_t t_lo,
    int32_t t_hi,
    int32_t r0_lo,
    int32_t r0_hi,
    float sup_bias,
    float act_bias,
    float ss_scale,
    float bg2fg_bias,
    float txt_sup_bias)
{
    const int32_t q_blk = blockIdx.x;
    const int32_t head  = blockIdx.y;
    const int32_t tid   = threadIdx.x;
    const int32_t warp  = tid >> 5;
    const int32_t lane  = tid & 31;
    const int32_t g     = lane >> 2;        /* 0..7 */
    const int32_t t     = (lane & 3) << 1;  /* 0, 2, 4, 6 */

    const int32_t Hdim = num_heads * kFA_D;
    const int32_t stride_qkv = 3 * Hdim;
    const int32_t q_row0 = q_blk * kFA_Br;
    /* Multiply in log2 domain so we can use fast hardware exp2f! (1/sqrt(128) * log2(e)) */
    const float scale_log2 = 0.08838834764831844f * 1.4426950408889634f;

    __shared__ __align__(16) __nv_bfloat16 s_k[kFA_Bc][kFA_LD];
    __shared__ __align__(16) __nv_bfloat16 s_v[kFA_Bc][kFA_LD];
    __shared__ float s_kmask[kFA_Bc];   /* +256 B -> 35,072 B total < 48 KiB */

    /* 1. Stage Q [64, 128] once through s_k, then keep Q permanently in 32 registers/thread! */
    for (int i = tid; i < (kFA_Br * kFA_D) / 8; i += 128) {
        int r = i >> 4;
        int c = (i & 15) << 3;
        int gr = q_row0 + r;
        uint4 qv = (gr < N)
            ? *reinterpret_cast<const uint4*>(qkv + static_cast<int64_t>(gr) * stride_qkv + head * kFA_D + c)
            : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&s_k[r][c]) = qv;
    }
    __syncthreads();

    uint32_t q_reg[8][4];
    const int wr0 = warp * 16 + g;
    const int wr1 = wr0 + 8;
    const int32_t gr0 = q_row0 + wr0;
    const int32_t gr1 = q_row0 + wr1;
    /* FM-36: query tags + fg-only tile early exit (uniform across the block!). */
    const float qm0 = eraser_qtag(gr0, d_mask, mask_len, n_img, q_img_off);
    const float qm1 = eraser_qtag(gr1, d_mask, mask_len, n_img, q_img_off);
    const bool has_fg = __syncthreads_or((qm0 > 0.0f) || (qm1 > 0.0f));
    if constexpr (kFgOnly) {
        if (!has_fg) return;   /* tile holds no fg queries -> rows already 0-ULP exact */
    }
    /* FM-36 P0-2: SS is a TEMPERATURE on the fg pre-softmax logits -- scale them by
     * 1/(1+ss_scale) instead of dividing act_bias by it. */
    const float ss_temp = 1.0f / (1.0f + ss_scale);
    #pragma unroll
    for (int kd = 0; kd < 8; ++kd) {
        int c0 = kd * 16 + t;
        q_reg[kd][0] = load_bf16x2_u32(&s_k[wr0][c0]);
        q_reg[kd][1] = load_bf16x2_u32(&s_k[wr1][c0]);
        q_reg[kd][2] = load_bf16x2_u32(&s_k[wr0][c0 + 8]);
        q_reg[kd][3] = load_bf16x2_u32(&s_k[wr1][c0 + 8]);
    }
    __syncthreads();

    /* 2. Output accumulator O[16, 128] = 16 tiles of m16n8 (64 floats) in registers! */
    float o_reg[16][4];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        o_reg[j][0] = 0.0f; o_reg[j][1] = 0.0f; o_reg[j][2] = 0.0f; o_reg[j][3] = 0.0f;
    }
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f;

    const int32_t N_kv = N + N_ref;
    const int32_t num_ktiles = (N_kv + kFA_Bc - 1) / kFA_Bc;
    for (int32_t kt = 0; kt < num_ktiles; ++kt) {
        const int32_t k_row0 = kt * kFA_Bc;
        /* Coalesced 16-byte loads of K[64,128] and V[64,128] */
        for (int i = tid; i < (kFA_Bc * kFA_D) / 8; i += 128) {
            int r = i >> 4;
            int c = (i & 15) << 3;
            int gr = k_row0 + r;
            uint4 kv = make_uint4(0, 0, 0, 0);
            uint4 vv = make_uint4(0, 0, 0, 0);
            if (gr < N) {
                int64_t off = static_cast<int64_t>(gr) * stride_qkv + head * kFA_D + c;
                kv = *reinterpret_cast<const uint4*>(qkv + off + Hdim);
                vv = *reinterpret_cast<const uint4*>(qkv + off + 2 * Hdim);
            } else if (gr < N_kv) {
                int64_t roff = static_cast<int64_t>(gr - N) * (2 * Hdim) + head * kFA_D + c;
                kv = *reinterpret_cast<const uint4*>(kv_ref + roff);
                vv = *reinterpret_cast<const uint4*>(kv_ref + roff + Hdim);
            }
            *reinterpret_cast<uint4*>(&s_k[r][c]) = kv;
            *reinterpret_cast<uint4*>(&s_v[r][c]) = vv;
        }
        /* FM-36: tag this key tile's columns (covered by the sync below). */
        if (tid < kFA_Bc) {
            s_kmask[tid] = eraser_ktag(
                k_row0 + tid, N_kv, d_mask, mask_len, n_img, q_img_off, t_lo, t_hi, r0_lo, r0_hi);
        }
        __syncthreads();

        /* S[16, 64] = Q[16, 128] @ K^T[128, 64] = 8 tiles of m16n8 in registers! */
        float s_reg[8][4];
        #pragma unroll
        for (int jb = 0; jb < 8; ++jb) {
            s_reg[jb][0] = 0.0f; s_reg[jb][1] = 0.0f; s_reg[jb][2] = 0.0f; s_reg[jb][3] = 0.0f;
            int kr = jb * 8 + g;
            #pragma unroll
            for (int kd = 0; kd < 8; ++kd) {
                int kc = kd * 16 + t;
                uint32_t kb[2];
                kb[0] = load_bf16x2_u32(&s_k[kr][kc]);
                kb[1] = load_bf16x2_u32(&s_k[kr][kc + 8]);
                mma_m16n8k16_bf16(s_reg[jb], q_reg[kd], kb, s_reg[jb]);
            }
        }

        /* Mask out-of-bounds key columns, apply the FM-36 AAS+SS bias, and find the row max. */
        float rm0 = -1e30f, rm1 = -1e30f;
        #pragma unroll
        for (int jb = 0; jb < 8; ++jb) {
            int c_a = k_row0 + jb * 8 + t;
            int c_b = c_a + 1;
            float v0a = (c_a < N_kv) ? (s_reg[jb][0] * scale_log2) : -INFINITY;
            float v0b = (c_b < N_kv) ? (s_reg[jb][1] * scale_log2) : -INFINITY;
            float v1a = (c_a < N_kv) ? (s_reg[jb][2] * scale_log2) : -INFINITY;
            float v1b = (c_b < N_kv) ? (s_reg[jb][3] * scale_log2) : -INFINITY;
            /* FM-36 additive bias: exact identity (skipped entirely) when every bias is 0. */
            const bool has_ref0 = (r0_hi > r0_lo); /* aligned ref[0] present -> attenuate x_t self-suppression */
            if (sup_bias != 0.0f || act_bias != 0.0f || ss_scale != 0.0f ||
                bg2fg_bias != 0.0f || txt_sup_bias != 0.0f) {
                const float ta = s_kmask[jb * 8 + t];
                const float tb = s_kmask[jb * 8 + t + 1];
                /* FM-36 P0-2: temperature-scale the fg pre-softmax logits BEFORE any bias. */
                if (qm0 > 0.0f) { v0a *= ss_temp; v0b *= ss_temp; }
                if (qm1 > 0.0f) { v1a *= ss_temp; v1b *= ss_temp; }
                v0a += eraser_bias(qm0, ta, sup_bias, act_bias, bg2fg_bias, txt_sup_bias, has_ref0);
                v0b += eraser_bias(qm0, tb, sup_bias, act_bias, bg2fg_bias, txt_sup_bias, has_ref0);
                v1a += eraser_bias(qm1, ta, sup_bias, act_bias, bg2fg_bias, txt_sup_bias, has_ref0);
                v1b += eraser_bias(qm1, tb, sup_bias, act_bias, bg2fg_bias, txt_sup_bias, has_ref0);
            }
            s_reg[jb][0] = v0a; s_reg[jb][1] = v0b; s_reg[jb][2] = v1a; s_reg[jb][3] = v1b;
            rm0 = fmaxf(rm0, fmaxf(v0a, v0b));
            rm1 = fmaxf(rm1, fmaxf(v1a, v1b));
        }
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

        float m0_new = fmaxf(m0, rm0);
        float m1_new = fmaxf(m1, rm1);
        float a0 = (kt > 0) ? exp2f(m0 - m0_new) : 0.0f;
        float a1 = (kt > 0) ? exp2f(m1 - m1_new) : 0.0f;
        m0 = m0_new;
        m1 = m1_new;

        /* Rescale O accumulator 100% IN REGISTERS (0 SMEM traffic!!) */
        if (kt > 0) {
            #pragma unroll
            for (int od = 0; od < 16; ++od) {
                o_reg[od][0] *= a0; o_reg[od][1] *= a0;
                o_reg[od][2] *= a1; o_reg[od][3] *= a1;
            }
        }

        /* Compute P = exp2(S - m_new), rowsum, and pack P directly into m16n8k16 A fragments! */
        float ps0 = 0.0f, ps1 = 0.0f;
        uint32_t p_reg[4][4];
        #pragma unroll
        for (int kp = 0; kp < 4; ++kp) {
            int j0 = kp * 2;
            int j1 = j0 + 1;
            float p00 = isfinite(s_reg[j0][0]) ? exp2f(s_reg[j0][0] - m0) : 0.0f;
            float p01 = isfinite(s_reg[j0][1]) ? exp2f(s_reg[j0][1] - m0) : 0.0f;
            float p10 = isfinite(s_reg[j0][2]) ? exp2f(s_reg[j0][2] - m1) : 0.0f;
            float p11 = isfinite(s_reg[j0][3]) ? exp2f(s_reg[j0][3] - m1) : 0.0f;
            float q00 = isfinite(s_reg[j1][0]) ? exp2f(s_reg[j1][0] - m0) : 0.0f;
            float q01 = isfinite(s_reg[j1][1]) ? exp2f(s_reg[j1][1] - m0) : 0.0f;
            float q10 = isfinite(s_reg[j1][2]) ? exp2f(s_reg[j1][2] - m1) : 0.0f;
            float q11 = isfinite(s_reg[j1][3]) ? exp2f(s_reg[j1][3] - m1) : 0.0f;
            ps0 += (p00 + p01) + (q00 + q01);
            ps1 += (p10 + p11) + (q10 + q11);
            p_reg[kp][0] = pack_bf16x2_u32(p00, p01);
            p_reg[kp][1] = pack_bf16x2_u32(p10, p11);
            p_reg[kp][2] = pack_bf16x2_u32(q00, q01);
            p_reg[kp][3] = pack_bf16x2_u32(q10, q11);
        }
        ps0 += __shfl_xor_sync(0xffffffffu, ps0, 1);
        ps0 += __shfl_xor_sync(0xffffffffu, ps0, 2);
        ps1 += __shfl_xor_sync(0xffffffffu, ps1, 1);
        ps1 += __shfl_xor_sync(0xffffffffu, ps1, 2);
        l0 = l0 * a0 + ps0;
        l1 = l1 * a1 + ps1;

        /* O[16, 128] += P[16, 64] @ V[64, 128] via native mma.sync.m16n8k16! */
        #pragma unroll
        for (int kp = 0; kp < 4; ++kp) {
            int vr = kp * 16 + t;
            #pragma unroll
            for (int od = 0; od < 16; ++od) {
                int vc = od * 8 + g;
                uint32_t vb[2];
                vb[0] = pack_two_bf16(s_v[vr][vc],     s_v[vr + 1][vc]);
                vb[1] = pack_two_bf16(s_v[vr + 8][vc], s_v[vr + 9][vc]);
                mma_m16n8k16_bf16(o_reg[od], p_reg[kp], vb, o_reg[od]);
            }
        }
        __syncthreads();
    }

    /* 3. Normalize by 1/l and store BF16x2 directly to global memory (0 SMEM epilogue!).
     * kFgOnly: ONLY qm > 0 rows are written (+ their lse) -> bg/txt/ref stay 0-ULP exact. */
    const float inv_l0 = 1.0f / fmaxf(l0, 1e-30f);
    const float inv_l1 = 1.0f / fmaxf(l1, 1e-30f);
    if constexpr (!kFgOnly) { (void)has_fg; }
    if (out_lse_log2 != nullptr && (lane & 3) == 0) {
        if (gr0 < N && (!kFgOnly || qm0 > 0))
            out_lse_log2[static_cast<int64_t>(gr0) * num_heads + head] = m0 + log2f(fmaxf(l0, 1e-30f));
        if (gr1 < N && (!kFgOnly || qm1 > 0))
            out_lse_log2[static_cast<int64_t>(gr1) * num_heads + head] = m1 + log2f(fmaxf(l1, 1e-30f));
    }
    #pragma unroll
    for (int od = 0; od < 16; ++od) {
        int col = head * kFA_D + od * 8 + t;
        if (gr0 < N && (!kFgOnly || qm0 > 0)) {
            uint32_t u0 = pack_bf16x2_u32(o_reg[od][0] * inv_l0, o_reg[od][1] * inv_l0);
            memcpy(out + static_cast<int64_t>(gr0) * Hdim + col, &u0, sizeof(u0));
        }
        if (gr1 < N && (!kFgOnly || qm1 > 0)) {
            uint32_t u1 = pack_bf16x2_u32(o_reg[od][2] * inv_l1, o_reg[od][3] * inv_l1);
            memcpy(out + static_cast<int64_t>(gr1) * Hdim + col, &u1, sizeof(u1));
        }
    }
}

/* Phase L-1a: vectorized slice copy qkv[t, Hdim..3*Hdim) -> kv_out[t, 0..2*Hdim) in BF16. */
__global__ void extract_kv_from_qkv_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ kv_out,
    int32_t N,
    int32_t Hdim)
{
    const int32_t kv_u4 = (2 * Hdim) >> 3;
    const int32_t qkv_u4 = (3 * Hdim) >> 3;
    const int32_t h_u4 = Hdim >> 3;
    const int64_t total = static_cast<int64_t>(N) * kv_u4;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const uint4* src = reinterpret_cast<const uint4*>(qkv);
    uint4* dst = reinterpret_cast<uint4*>(kv_out);
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        int32_t row = static_cast<int32_t>(idx / kv_u4);
        int32_t col = static_cast<int32_t>(idx - static_cast<int64_t>(row) * kv_u4);
        dst[idx] = src[static_cast<int64_t>(row) * qkv_u4 + h_u4 + col];
    }
}

/* Phase S1-b: Untwist RoPE (arXiv:2602.05013) during ref [K,V] extraction.
 * Copies V verbatim and applies exact inverse partial 2D rotation (-beta[j] * p_{y,x} * omega[j])
 * to K spatial axes 1 (Y) and 2 (X) BEFORE KV cache storage / channel smoothing.
 * neg_beta_om.om[j] stores (-beta[j] * omega[j]) precomputed in host FP64 (STACK:0 LOCAL:0). */
__global__ void extract_kv_untwist_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const float* __restrict__ pos4,
    __nv_bfloat16* __restrict__ kv_out,
    int32_t N,
    int32_t num_heads,
    RopeOmegaLut neg_beta_om)
{
    const int64_t work = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int64_t total = static_cast<int64_t>(N) * num_heads;
    if (work >= total) return;

    const int32_t lane = threadIdx.x & 31;
    const int32_t head = static_cast<int32_t>(work % num_heads);
    const int32_t tok  = static_cast<int32_t>(work / num_heads);
    const int32_t Hdim = num_heads * 128;
    const int64_t src_k = static_cast<int64_t>(tok) * (3 * Hdim) + Hdim + head * 128 + lane * 4;
    const int64_t dst_k = static_cast<int64_t>(tok) * (2 * Hdim) + head * 128 + lane * 4;

    /* Copy V verbatim. */
    *reinterpret_cast<uint2*>(kv_out + dst_k + Hdim) = *reinterpret_cast<const uint2*>(qkv + src_k + Hdim);

    uint2 kraw = *reinterpret_cast<const uint2*>(qkv + src_k);
    const int32_t axis = lane >> 3; /* 0=ref_idx, 1=y, 2=x, 3=txt */
    if (axis == 1 || axis == 2) {
        const int32_t pair0 = (lane & 7) * 2;
        const float bo0 = rope_omega_at(neg_beta_om, pair0);
        const float bo1 = rope_omega_at(neg_beta_om, pair0 + 1);
        if (bo0 != 0.0f || bo1 != 0.0f) {
            const float p = pos4[static_cast<int64_t>(tok) * 4 + axis];
            __nv_bfloat162 k0, k1;
            memcpy(&k0, &kraw.x, 4);
            memcpy(&k1, &kraw.y, 4);
            float2 fk0 = __bfloat1622float2(k0);
            float2 fk1 = __bfloat1622float2(k1);
            float sn0 = 0.0f, cs0 = 1.0f, sn1 = 0.0f, cs1 = 1.0f;
            if (bo0 != 0.0f) __sincosf(p * bo0, &sn0, &cs0);
            if (bo1 != 0.0f) __sincosf(p * bo1, &sn1, &cs1);
            __nv_bfloat162 o0 = __floats2bfloat162_rn(fk0.x * cs0 - fk0.y * sn0, fk0.x * sn0 + fk0.y * cs0);
            __nv_bfloat162 o1 = __floats2bfloat162_rn(fk1.x * cs1 - fk1.y * sn1, fk1.x * sn1 + fk1.y * cs1);
            memcpy(&kraw.x, &o0, 4);
            memcpy(&kraw.y, &o1, 4);
        }
    }
    *reinterpret_cast<uint2*>(kv_out + dst_k) = kraw;
}

/* Phase S1-b: Lightweight NAG (Normalized Attention Guidance, arXiv:2505.21179) micro-FA2 kernel.
 * Separate from fdit_sage_attn.cu so SageAttention's inner MMA registers stay 100% untouched!
 *   - kApply == false: writes cross-attention Z_pos = softmax(Q_img @ K_kv^T / sqrt(128)) @ V_kv -> tmp_pos.
 *   - kApply == true:  computes Z_neg against neg K/V, forms Z_txt_tilde = Z_pos + phi*(Z_pos - Z_neg),
 *                      clamps per-head 128-dim L1 norm ||Z_txt_tilde||_1 <= tau * ||Z_pos||_1 via 2-step
 *                      quad butterfly (0 SMEM!) -> Z_txt_hat, and applies additive text-space Eq. 3-5:
 *                      Z_out = Z_joint + alpha*(Z_txt_hat - Z_pos) -> attn_img (leaves image self-attn intact). */
template <bool kApply>
__global__ void __launch_bounds__(128, 2)
nag_cross_attn_mma_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv_img,  /* [N_img, 3*H], reads Q from [0..H) */
    const __nv_bfloat16* __restrict__ qkv_kv,   /* [N_kv,  3*H], reads K=[H..2H), V=[2H..3H) */
    __nv_bfloat16* __restrict__ tmp_pos,        /* [N_img, H]: write when !kApply, read when kApply */
    __nv_bfloat16* __restrict__ attn_img,       /* [N_img, H]: in-place update when kApply */
    float* __restrict__ lse_pos,                /* [N_img, num_heads] log2 LSE of Z_pos (optional) */
    const float* __restrict__ lse_joint,        /* [N_img, num_heads] log2 LSE of Z_joint (optional) */
    int32_t N_img,
    int32_t N_kv,
    int32_t num_heads,
    float phi,    /* nag_scale - 1.0f */
    float tau,    /* L1 norm-ratio clamp */
    float alpha)  /* blend weight in (0, 1] */
{
    const int32_t q_blk = static_cast<int32_t>(blockIdx.x);
    const int32_t head  = static_cast<int32_t>(blockIdx.y);
    const int32_t tid   = static_cast<int32_t>(threadIdx.x);
    const int32_t warp  = tid >> 5;
    const int32_t lane  = tid & 31;
    const int32_t g     = lane >> 2;
    const int32_t t     = (lane & 3) << 1;

    const int32_t Hdim = num_heads * kFA_D;
    const int32_t stride_qkv = 3 * Hdim;
    const int32_t q_row0 = q_blk * kFA_Br;
    const float scale_log2 = 0.08838834764831844f * 1.4426950408889634f;

    __shared__ __align__(16) __nv_bfloat16 s_k[kFA_Bc][kFA_LD];
    __shared__ __align__(16) __nv_bfloat16 s_v[kFA_Bc][kFA_LD];

    for (int i = tid; i < (kFA_Br * kFA_D) / 8; i += 128) {
        int r = i >> 4;
        int c = (i & 15) << 3;
        int gr = q_row0 + r;
        uint4 qv = (gr < N_img)
            ? *reinterpret_cast<const uint4*>(qkv_img + static_cast<int64_t>(gr) * stride_qkv + head * kFA_D + c)
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&s_k[r][c]) = qv;
    }
    __syncthreads();

    uint32_t q_reg[8][4];
    const int wr0 = warp * 16 + g;
    const int wr1 = wr0 + 8;
    #pragma unroll
    for (int kd = 0; kd < 8; ++kd) {
        int c0 = kd * 16 + t;
        q_reg[kd][0] = load_bf16x2_u32(&s_k[wr0][c0]);
        q_reg[kd][1] = load_bf16x2_u32(&s_k[wr1][c0]);
        q_reg[kd][2] = load_bf16x2_u32(&s_k[wr0][c0 + 8]);
        q_reg[kd][3] = load_bf16x2_u32(&s_k[wr1][c0 + 8]);
    }
    __syncthreads();

    float o_reg[16][4];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        o_reg[j][0] = 0.0f; o_reg[j][1] = 0.0f; o_reg[j][2] = 0.0f; o_reg[j][3] = 0.0f;
    }
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f;

    const int32_t num_ktiles = (N_kv + kFA_Bc - 1) / kFA_Bc;
    for (int32_t kt = 0; kt < num_ktiles; ++kt) {
        const int32_t k_row0 = kt * kFA_Bc;
        for (int i = tid; i < (kFA_Bc * kFA_D) / 8; i += 128) {
            int r = i >> 4;
            int c = (i & 15) << 3;
            int gr = k_row0 + r;
            uint4 kv = make_uint4(0u, 0u, 0u, 0u);
            uint4 vv = make_uint4(0u, 0u, 0u, 0u);
            if (gr < N_kv) {
                int64_t off = static_cast<int64_t>(gr) * stride_qkv + head * kFA_D + c;
                kv = *reinterpret_cast<const uint4*>(qkv_kv + off + Hdim);
                vv = *reinterpret_cast<const uint4*>(qkv_kv + off + 2 * Hdim);
            }
            *reinterpret_cast<uint4*>(&s_k[r][c]) = kv;
            *reinterpret_cast<uint4*>(&s_v[r][c]) = vv;
        }
        __syncthreads();

        float s_reg[8][4];
        #pragma unroll
        for (int jb = 0; jb < 8; ++jb) {
            s_reg[jb][0] = 0.0f; s_reg[jb][1] = 0.0f; s_reg[jb][2] = 0.0f; s_reg[jb][3] = 0.0f;
            int kr = jb * 8 + g;
            #pragma unroll
            for (int kd = 0; kd < 8; ++kd) {
                int kc = kd * 16 + t;
                uint32_t kb[2];
                kb[0] = load_bf16x2_u32(&s_k[kr][kc]);
                kb[1] = load_bf16x2_u32(&s_k[kr][kc + 8]);
                mma_m16n8k16_bf16(s_reg[jb], q_reg[kd], kb, s_reg[jb]);
            }
        }

        float rm0 = -1e30f, rm1 = -1e30f;
        #pragma unroll
        for (int jb = 0; jb < 8; ++jb) {
            int c_a = k_row0 + jb * 8 + t;
            int c_b = c_a + 1;
            float v0a = (c_a < N_kv) ? (s_reg[jb][0] * scale_log2) : -INFINITY;
            float v0b = (c_b < N_kv) ? (s_reg[jb][1] * scale_log2) : -INFINITY;
            float v1a = (c_a < N_kv) ? (s_reg[jb][2] * scale_log2) : -INFINITY;
            float v1b = (c_b < N_kv) ? (s_reg[jb][3] * scale_log2) : -INFINITY;
            s_reg[jb][0] = v0a; s_reg[jb][1] = v0b; s_reg[jb][2] = v1a; s_reg[jb][3] = v1b;
            rm0 = fmaxf(rm0, fmaxf(v0a, v0b));
            rm1 = fmaxf(rm1, fmaxf(v1a, v1b));
        }
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

        float m0_new = fmaxf(m0, rm0);
        float m1_new = fmaxf(m1, rm1);
        float a0 = (kt > 0 && isfinite(m0) && isfinite(m0_new)) ? exp2f(m0 - m0_new) : 0.0f;
        float a1 = (kt > 0 && isfinite(m1) && isfinite(m1_new)) ? exp2f(m1 - m1_new) : 0.0f;
        m0 = m0_new;
        m1 = m1_new;
        if (kt > 0) {
            #pragma unroll
            for (int od = 0; od < 16; ++od) {
                o_reg[od][0] *= a0; o_reg[od][1] *= a0;
                o_reg[od][2] *= a1; o_reg[od][3] *= a1;
            }
        }

        float ps0 = 0.0f, ps1 = 0.0f;
        uint32_t p_reg[4][4];
        #pragma unroll
        for (int kp = 0; kp < 4; ++kp) {
            int j0 = kp * 2, j1 = j0 + 1;
            float p00 = isfinite(s_reg[j0][0]) ? exp2f(s_reg[j0][0] - m0) : 0.0f;
            float p01 = isfinite(s_reg[j0][1]) ? exp2f(s_reg[j0][1] - m0) : 0.0f;
            float p10 = isfinite(s_reg[j0][2]) ? exp2f(s_reg[j0][2] - m1) : 0.0f;
            float p11 = isfinite(s_reg[j0][3]) ? exp2f(s_reg[j0][3] - m1) : 0.0f;
            float q00 = isfinite(s_reg[j1][0]) ? exp2f(s_reg[j1][0] - m0) : 0.0f;
            float q01 = isfinite(s_reg[j1][1]) ? exp2f(s_reg[j1][1] - m0) : 0.0f;
            float q10 = isfinite(s_reg[j1][2]) ? exp2f(s_reg[j1][2] - m1) : 0.0f;
            float q11 = isfinite(s_reg[j1][3]) ? exp2f(s_reg[j1][3] - m1) : 0.0f;
            ps0 += (p00 + p01) + (q00 + q01);
            ps1 += (p10 + p11) + (q10 + q11);
            p_reg[kp][0] = pack_bf16x2_u32(p00, p01);
            p_reg[kp][1] = pack_bf16x2_u32(p10, p11);
            p_reg[kp][2] = pack_bf16x2_u32(q00, q01);
            p_reg[kp][3] = pack_bf16x2_u32(q10, q11);
        }
        ps0 += __shfl_xor_sync(0xffffffffu, ps0, 1);
        ps0 += __shfl_xor_sync(0xffffffffu, ps0, 2);
        ps1 += __shfl_xor_sync(0xffffffffu, ps1, 1);
        ps1 += __shfl_xor_sync(0xffffffffu, ps1, 2);
        l0 = l0 * a0 + ps0;
        l1 = l1 * a1 + ps1;

        #pragma unroll
        for (int kp = 0; kp < 4; ++kp) {
            int vr = kp * 16 + t;
            #pragma unroll
            for (int od = 0; od < 16; ++od) {
                int vc = od * 8 + g;
                uint32_t vb[2];
                vb[0] = pack_two_bf16(s_v[vr][vc],     s_v[vr + 1][vc]);
                vb[1] = pack_two_bf16(s_v[vr + 8][vc], s_v[vr + 9][vc]);
                mma_m16n8k16_bf16(o_reg[od], p_reg[kp], vb, o_reg[od]);
            }
        }
        __syncthreads();
    }

    const float inv_l0 = 1.0f / fmaxf(l0, 1e-30f);
    const float inv_l1 = 1.0f / fmaxf(l1, 1e-30f);
    const int32_t gr0 = q_row0 + wr0;
    const int32_t gr1 = q_row0 + wr1;

    if constexpr (!kApply) {
        (void)attn_img; (void)lse_joint; (void)phi; (void)tau; (void)alpha;
        if ((lane & 3) == 0 && lse_pos != nullptr) {
            if (gr0 < N_img) lse_pos[static_cast<int64_t>(gr0) * num_heads + head] = m0 + log2f(fmaxf(l0, 1e-30f));
            if (gr1 < N_img) lse_pos[static_cast<int64_t>(gr1) * num_heads + head] = m1 + log2f(fmaxf(l1, 1e-30f));
        }
        #pragma unroll
        for (int od = 0; od < 16; ++od) {
            int col = head * kFA_D + od * 8 + t;
            if (gr0 < N_img) {
                uint32_t u0 = pack_bf16x2_u32(o_reg[od][0] * inv_l0, o_reg[od][1] * inv_l0);
                memcpy(tmp_pos + static_cast<int64_t>(gr0) * Hdim + col, &u0, 4);
            }
            if (gr1 < N_img) {
                uint32_t u1 = pack_bf16x2_u32(o_reg[od][2] * inv_l1, o_reg[od][3] * inv_l1);
                memcpy(tmp_pos + static_cast<int64_t>(gr1) * Hdim + col, &u1, 4);
            }
        }
    } else {
        auto unpack2 = [](const __nv_bfloat16* p) -> float2 {
            uint32_t u;
            memcpy(&u, p, 4);
            __nv_bfloat162 h;
            memcpy(&h, &u, 4);
            return __bfloat1622float2(h);
        };
        /* Exact additive NAG in text cross-attention space (arXiv:2505.21179 Eq. 3-5):
         *   z_txt_tilde = z_pos + phi * (z_pos - z_neg)
         *   z_txt_hat   = z_txt_tilde * min(1, tau * ||z_pos||_1 / ||z_txt_tilde||_1)
         *   z_out       = z_joint + alpha * (z_txt_hat - z_pos)
         * Crucially NEVER shrinks z_joint (image-to-image self-attention stays 100% intact!). */
        float np0 = 0.0f, nt0 = 0.0f, np1 = 0.0f, nt1 = 0.0f;
        #pragma unroll
        for (int od = 0; od < 16; ++od) {
            int col = head * kFA_D + od * 8 + t;
            if (gr0 < N_img) {
                int64_t off = static_cast<int64_t>(gr0) * Hdim + col;
                float2 zp = unpack2(tmp_pos + off);
                float t0 = zp.x + phi * (zp.x - o_reg[od][0] * inv_l0);
                float t1 = zp.y + phi * (zp.y - o_reg[od][1] * inv_l0);
                o_reg[od][0] = t0; o_reg[od][1] = t1;
                np0 += fabsf(zp.x) + fabsf(zp.y);
                nt0 += fabsf(t0) + fabsf(t1);
            }
            if (gr1 < N_img) {
                int64_t off = static_cast<int64_t>(gr1) * Hdim + col;
                float2 zp = unpack2(tmp_pos + off);
                float t0 = zp.x + phi * (zp.x - o_reg[od][2] * inv_l1);
                float t1 = zp.y + phi * (zp.y - o_reg[od][3] * inv_l1);
                o_reg[od][2] = t0; o_reg[od][3] = t1;
                np1 += fabsf(zp.x) + fabsf(zp.y);
                nt1 += fabsf(t0) + fabsf(t1);
            }
        }
        /* 4-lane quad owns all 128 elements of head vector -> exact per-head L1 norm, 0 SMEM! */
        np0 += __shfl_xor_sync(0xffffffffu, np0, 1); np0 += __shfl_xor_sync(0xffffffffu, np0, 2);
        nt0 += __shfl_xor_sync(0xffffffffu, nt0, 1); nt0 += __shfl_xor_sync(0xffffffffu, nt0, 2);
        np1 += __shfl_xor_sync(0xffffffffu, np1, 1); np1 += __shfl_xor_sync(0xffffffffu, np1, 2);
        nt1 += __shfl_xor_sync(0xffffffffu, nt1, 1); nt1 += __shfl_xor_sync(0xffffffffu, nt1, 2);
        const bool ok0 = isfinite(nt0) && isfinite(np0);
        const bool ok1 = isfinite(nt1) && isfinite(np1);
        const float lim0 = tau * np0;
        const float lim1 = tau * np1;
        const float sc0 = (ok0 && isfinite(lim0) && nt0 > lim0 && nt0 > 1e-6f) ? (lim0 / nt0) : 1.0f;
        const float sc1 = (ok1 && isfinite(lim1) && nt1 > lim1 && nt1 > 1e-6f) ? (lim1 / nt1) : 1.0f;
        /* [FM-36] Exact joint-softmax text-mass weight w_txt = exp2(lse_pos - lse_joint) in [0, 1].
         * Because Z_joint = w_txt * Z_pos + (1 - w_txt) * Z_img, replacing Z_pos -> (1-alpha)*Z_pos + alpha*Z_hat
         * yields Z_out = Z_joint + (alpha * w_txt) * (Z_hat - Z_pos), preventing 4-50x over-amplification! */
        float w_txt0 = 1.0f, w_txt1 = 1.0f;
        if (lse_pos != nullptr && lse_joint != nullptr) {
            if (gr0 < N_img) {
                const int64_t li = static_cast<int64_t>(gr0) * num_heads + head;
                const float lp = __ldg(&lse_pos[li]);
                const float lj = __ldg(&lse_joint[li]);
                const float df = lp - lj;
                w_txt0 = (isfinite(lp) && isfinite(lj))
                             ? ((df >= 0.0f) ? 1.0f : ((df < -80.0f) ? 0.0f : exp2f(df)))
                             : 0.0f;
            }
            if (gr1 < N_img) {
                const int64_t li = static_cast<int64_t>(gr1) * num_heads + head;
                const float lp = __ldg(&lse_pos[li]);
                const float lj = __ldg(&lse_joint[li]);
                const float df = lp - lj;
                w_txt1 = (isfinite(lp) && isfinite(lj))
                             ? ((df >= 0.0f) ? 1.0f : ((df < -80.0f) ? 0.0f : exp2f(df)))
                             : 0.0f;
            }
        }
        const float aw0 = alpha * w_txt0;
        const float aw1 = alpha * w_txt1;
        #pragma unroll
        for (int od = 0; od < 16; ++od) {
            int col = head * kFA_D + od * 8 + t;
            if (gr0 < N_img && ok0) {
                int64_t off = static_cast<int64_t>(gr0) * Hdim + col;
                float2 zp = unpack2(tmp_pos + off);
                float2 zj = unpack2(attn_img + off);
                float y0 = zj.x + aw0 * (o_reg[od][0] * sc0 - zp.x);
                float y1 = zj.y + aw0 * (o_reg[od][1] * sc0 - zp.y);
                uint32_t u0 = pack_bf16x2_u32(y0, y1);
                memcpy(attn_img + off, &u0, 4);
            }
            if (gr1 < N_img && ok1) {
                int64_t off = static_cast<int64_t>(gr1) * Hdim + col;
                float2 zp = unpack2(tmp_pos + off);
                float2 zj = unpack2(attn_img + off);
                float y0 = zj.x + aw1 * (o_reg[od][2] * sc1 - zp.x);
                float y1 = zj.y + aw1 * (o_reg[od][3] * sc1 - zp.y);
                uint32_t u1 = pack_bf16x2_u32(y0, y1);
                memcpy(attn_img + off, &u1, 4);
            }
        }
    }
}

/* ---- 4. Small glue kernels ---- */
__global__ void gated_residual_add_vec8_kernel(
    __nv_bfloat16* x,
    const __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ gate,
    int32_t rows,
    int32_t K)
{
    int32_t k8 = K >> 3;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(rows) * k8;
    if (idx >= total) return;
    int32_t row = static_cast<int32_t>(idx / k8);
    int32_t c8  = static_cast<int32_t>(idx - static_cast<int64_t>(row) * k8);
    int64_t off = (static_cast<int64_t>(row) * k8 + c8) << 3;

    uint4 xr = *reinterpret_cast<const uint4*>(x + off);
    uint4 or_ = *reinterpret_cast<const uint4*>(out + off);
    uint4 gr = *reinterpret_cast<const uint4*>(gate + (c8 << 3));

    auto fma_pair = [](uint32_t xu, uint32_t ou, uint32_t gu) -> uint32_t {
        __nv_bfloat162 xh, oh, gh;
        memcpy(&xh, &xu, 4); memcpy(&oh, &ou, 4); memcpy(&gh, &gu, 4);
        float2 xf = __bfloat1622float2(xh);
        float2 of = __bfloat1622float2(oh);
        float2 gf = __bfloat1622float2(gh);
        __nv_bfloat162 yh = __floats2bfloat162_rn(fmaf(of.x, gf.x, xf.x), fmaf(of.y, gf.y, xf.y));
        uint32_t yu;
        memcpy(&yu, &yh, 4);
        return yu;
    };
    uint4 yr = make_uint4(
        fma_pair(xr.x, or_.x, gr.x), fma_pair(xr.y, or_.y, gr.y),
        fma_pair(xr.z, or_.z, gr.z), fma_pair(xr.w, or_.w, gr.w));
    *reinterpret_cast<uint4*>(x + off) = yr;
}

__global__ void gated_residual_add_kernel(
    __nv_bfloat16* x,
    const __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ gate,
    int32_t rows,
    int32_t K)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(rows) * K;
    if (idx >= total) return;
    int32_t col = static_cast<int32_t>(idx % K);
    float xv = __bfloat162float(x[idx]);
    float ov = __bfloat162float(out[idx]);
    float gv = __bfloat162float(gate[col]);
    x[idx] = __float2bfloat16(fmaf(ov, gv, xv));
}

__global__ void adaln_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ scale,
    const __nv_bfloat16* __restrict__ shift,
    __nv_bfloat16* __restrict__ out,
    int32_t K,
    float eps)
{
    int32_t row = blockIdx.x;
    int32_t tid = threadIdx.x;
    int32_t warp = tid >> 5;
    int32_t lane = tid & 31;
    int32_t n_warps = blockDim.x >> 5;
    const __nv_bfloat16* xr = x + static_cast<int64_t>(row) * K;
    __nv_bfloat16* yr = out + static_cast<int64_t>(row) * K;

    __shared__ float s_sum[16];
    float ls = 0.0f;
    for (int c = tid; c < K; c += blockDim.x) ls += __bfloat162float(xr[c]);
    ls = warp_sum(ls);
    if (lane == 0) s_sum[warp] = ls;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < n_warps) ? s_sum[lane] : 0.0f;
        w = warp_sum(w);
        if (lane == 0) s_sum[0] = w;
    }
    __syncthreads();
    float mean = s_sum[0] / static_cast<float>(K);
    __syncthreads();

    float lv = 0.0f;
    for (int c = tid; c < K; c += blockDim.x) {
        float d = __bfloat162float(xr[c]) - mean;
        lv = fmaf(d, d, lv);
    }
    lv = warp_sum(lv);
    if (lane == 0) s_sum[warp] = lv;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < n_warps) ? s_sum[lane] : 0.0f;
        w = warp_sum(w);
        if (lane == 0) s_sum[0] = w;
    }
    __syncthreads();
    float istd = rsqrtf(s_sum[0] / static_cast<float>(K) + eps);
    __syncthreads();

    for (int c = tid; c < K; c += blockDim.x) {
        float nv = (__bfloat162float(xr[c]) - mean) * istd;
        float sc = 1.0f + __bfloat162float(scale[c]);
        float sh = __bfloat162float(shift[c]);
        yr[c] = __float2bfloat16(fmaf(nv, sc, sh));
    }
}

/* ---- K-21c-4: bit-exact vectorized AdaLN (blockDim=256, gridDim=M, K<=4096, K%16==0).
 * Same stride-256 two-pass LayerNorm reduction order as adaln_bf16_kernel -> 0-ULP parity.
 * x and out MUST NOT alias (host checks x != out). ---- */
__global__ void adaln_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ scale,
    const __nv_bfloat16* __restrict__ shift,
    __nv_bfloat16* __restrict__ out,
    int32_t K,
    float eps)
{
    const int32_t ng = K >> 4;
    const int32_t g = static_cast<int32_t>(threadIdx.x);
    const int32_t k0 = g << 4;
    const int64_t row_off = static_cast<int64_t>(blockIdx.x) * K;
    __shared__ __nv_bfloat16 s_x[4096];
    if (g < ng) {
        const __nv_bfloat16* xp = x + row_off + k0;
        uint4 xr0 = *reinterpret_cast<const uint4*>(xp);
        uint4 xr1 = *reinterpret_cast<const uint4*>(xp + 8);
        *reinterpret_cast<uint4*>(s_x + k0)     = xr0;
        *reinterpret_cast<uint4*>(s_x + k0 + 8) = xr1;
    }
    __syncthreads();

    /* Bit-exact adaln_bf16_kernel reduction: element-wise stride-256 sum + xor-butterfly warp_sum. */
    const int32_t tid = g;
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t n_warps = blockDim.x >> 5;
    __shared__ float s_sum[8];
    float ls = 0.0f;
    for (int c = tid; c < K; c += 256) ls += __bfloat162float(s_x[c]);
    ls = warp_sum(ls);
    if (lane == 0) s_sum[warp] = ls;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < n_warps) ? s_sum[lane] : 0.0f;
        w = warp_sum(w);
        if (lane == 0) s_sum[0] = w;
    }
    __syncthreads();
    float mean = s_sum[0] / static_cast<float>(K);
    __syncthreads();

    /* Pass 2: exact two-pass variance, same order as adaln_bf16_kernel. */
    float lv = 0.0f;
    for (int c = tid; c < K; c += 256) {
        float d = __bfloat162float(s_x[c]) - mean;
        lv = fmaf(d, d, lv);
    }
    lv = warp_sum(lv);
    if (lane == 0) s_sum[warp] = lv;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < n_warps) ? s_sum[lane] : 0.0f;
        w = warp_sum(w);
        if (lane == 0) s_sum[0] = w;
    }
    __syncthreads();
    float istd = rsqrtf(s_sum[0] / static_cast<float>(K) + eps);
    __syncthreads();

    if (g >= ng) return;

    /* Pass 3: exact AdaLN epilogue, 2x uint4 loads/stores per thread. */
    const __nv_bfloat16* sxp = s_x + k0;
    const __nv_bfloat16* scp = scale + k0;
    const __nv_bfloat16* shp = shift + k0;
    uint4 sc0 = *reinterpret_cast<const uint4*>(scp);
    uint4 sc1 = *reinterpret_cast<const uint4*>(scp + 8);
    uint4 sh0 = *reinterpret_cast<const uint4*>(shp);
    uint4 sh1 = *reinterpret_cast<const uint4*>(shp + 8);
    uint4 xv0 = *reinterpret_cast<const uint4*>(sxp);
    uint4 xv1 = *reinterpret_cast<const uint4*>(sxp + 8);
    auto norm_pair = [](uint32_t xu, uint32_t scu, uint32_t shu, float mean, float istd) -> uint32_t {
        __nv_bfloat162 xh, sh_, sc_;
        memcpy(&xh, &xu, 4); memcpy(&sc_, &scu, 4); memcpy(&sh_, &shu, 4);
        float2 xf = __bfloat1622float2(xh);
        float2 scf = __bfloat1622float2(sc_);
        float2 shf = __bfloat1622float2(sh_);
        float nvx = (xf.x - mean) * istd;
        float nvy = (xf.y - mean) * istd;
        __nv_bfloat162 yh = make_bfloat162(
            __float2bfloat16(fmaf(nvx, 1.0f + scf.x, shf.x)),
            __float2bfloat16(fmaf(nvy, 1.0f + scf.y, shf.y)));
        uint32_t yu;
        memcpy(&yu, &yh, 4);
        return yu;
    };
    uint4 yr0 = make_uint4(norm_pair(xv0.x, sc0.x, sh0.x, mean, istd),
                           norm_pair(xv0.y, sc0.y, sh0.y, mean, istd),
                           norm_pair(xv0.z, sc0.z, sh0.z, mean, istd),
                           norm_pair(xv0.w, sc0.w, sh0.w, mean, istd));
    uint4 yr1 = make_uint4(norm_pair(xv1.x, sc1.x, sh1.x, mean, istd),
                           norm_pair(xv1.y, sc1.y, sh1.y, mean, istd),
                           norm_pair(xv1.z, sc1.z, sh1.z, mean, istd),
                           norm_pair(xv1.w, sc1.w, sh1.w, mean, istd));
    __nv_bfloat16* yp = out + row_off + k0;
    *reinterpret_cast<uint4*>(yp)     = yr0;
    *reinterpret_cast<uint4*>(yp + 8) = yr1;
}

/* ---- K-21c-4: fused gated_residual_add + AdaLN (blockDim=256, gridDim=M).
 * IN-PLACE safe on `out` (each CTA owns exclusive row r = blockIdx.x: reads out[r,:] into
 * registers BEFORE the first __syncthreads(), writes normalized out[r,:] AFTER the variance
 * __syncthreads()). x and out MUST NOT alias (host checks x != out); `out` is read AND written,
 * so it deliberately carries NO __restrict__. Bit-exact vs gated_residual_add_vec8_kernel +
 * adaln_bf16_vec8_kernel (same fmaf rounding + same stride-256 two-pass LayerNorm). ---- */
__global__ void gated_res_adaln_bf16_vec8_kernel(
    __nv_bfloat16* x,              /* IN/OUT [M, K] */
    __nv_bfloat16* out,            /* IN residual delta / OUT normalized [M, K] */
    const __nv_bfloat16* gate0,
    const __nv_bfloat16* gate1,    /* nullable (paired with scale1/shift1) */
    const __nv_bfloat16* scale0,
    const __nv_bfloat16* shift0,
    const __nv_bfloat16* scale1,   /* nullable */
    const __nv_bfloat16* shift1,   /* nullable */
    int32_t span0_len,
    int32_t K,
    float eps)
{
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    const int32_t ng = K >> 4;
    const int32_t g = static_cast<int32_t>(threadIdx.x);
    const bool is_s1 = (scale1 != nullptr && r >= span0_len);
    const __nv_bfloat16* gp   = is_s1 ? gate1 : gate0;
    const __nv_bfloat16* sc_p = is_s1 ? scale1 : scale0;
    const __nv_bfloat16* sh_p = is_s1 ? shift1 : shift0;
    const int32_t k0 = g << 4;
    const int64_t row_off = static_cast<int64_t>(r) * K;
    __shared__ __nv_bfloat16 s_x[4096];

    if (g < ng) {
        __nv_bfloat16* xp  = x + row_off + k0;
        const __nv_bfloat16* op  = out + row_off + k0;
        const __nv_bfloat16* gpp = gp + k0;
        uint4 xr0 = *reinterpret_cast<const uint4*>(xp);
        uint4 xr1 = *reinterpret_cast<const uint4*>(xp + 8);
        uint4 or0 = *reinterpret_cast<const uint4*>(op);
        uint4 or1 = *reinterpret_cast<const uint4*>(op + 8);
        uint4 gr0 = *reinterpret_cast<const uint4*>(gpp);
        uint4 gr1 = *reinterpret_cast<const uint4*>(gpp + 8);

        /* Exact gated_residual_add_vec8_kernel rounding: fmaf(out, gate, x) -> rn bf16. */
        auto fma_pair = [](uint32_t xu, uint32_t ou, uint32_t gu) -> uint32_t {
            __nv_bfloat162 xh, oh, gh;
            memcpy(&xh, &xu, 4); memcpy(&oh, &ou, 4); memcpy(&gh, &gu, 4);
            float2 xf = __bfloat1622float2(xh);
            float2 of = __bfloat1622float2(oh);
            float2 gf = __bfloat1622float2(gh);
            __nv_bfloat162 yh = __floats2bfloat162_rn(fmaf(of.x, gf.x, xf.x), fmaf(of.y, gf.y, xf.y));
            uint32_t yu;
            memcpy(&yu, &yh, 4);
            return yu;
        };
        uint4 yr0 = make_uint4(fma_pair(xr0.x, or0.x, gr0.x), fma_pair(xr0.y, or0.y, gr0.y),
                               fma_pair(xr0.z, or0.z, gr0.z), fma_pair(xr0.w, or0.w, gr0.w));
        uint4 yr1 = make_uint4(fma_pair(xr1.x, or1.x, gr1.x), fma_pair(xr1.y, or1.y, gr1.y),
                               fma_pair(xr1.z, or1.z, gr1.z), fma_pair(xr1.w, or1.w, gr1.w));
        *reinterpret_cast<uint4*>(xp)      = yr0;
        *reinterpret_cast<uint4*>(xp + 8)  = yr1;
        *reinterpret_cast<uint4*>(s_x + k0)     = yr0;
        *reinterpret_cast<uint4*>(s_x + k0 + 8) = yr1;
    }
    __syncthreads();

    /* Bit-exact adaln_bf16_kernel reduction: element-wise stride-256 sum + xor-butterfly warp_sum. */
    const int32_t tid = g;
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t n_warps = blockDim.x >> 5;
    __shared__ float s_sum[8];
    float ls = 0.0f;
    for (int c = tid; c < K; c += 256) ls += __bfloat162float(s_x[c]);
    ls = warp_sum(ls);
    if (lane == 0) s_sum[warp] = ls;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < n_warps) ? s_sum[lane] : 0.0f;
        w = warp_sum(w);
        if (lane == 0) s_sum[0] = w;
    }
    __syncthreads();
    float mean = s_sum[0] / static_cast<float>(K);
    __syncthreads();

    /* Pass 2: exact two-pass variance, same order as adaln_bf16_kernel. */
    float lv = 0.0f;
    for (int c = tid; c < K; c += 256) {
        float d = __bfloat162float(s_x[c]) - mean;
        lv = fmaf(d, d, lv);
    }
    lv = warp_sum(lv);
    if (lane == 0) s_sum[warp] = lv;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < n_warps) ? s_sum[lane] : 0.0f;
        w = warp_sum(w);
        if (lane == 0) s_sum[0] = w;
    }
    __syncthreads();
    float istd = rsqrtf(s_sum[0] / static_cast<float>(K) + eps);
    __syncthreads();

    if (g >= ng) return;

    /* Pass 3: exact AdaLN epilogue on the gated-residual row, 2x uint4 loads/stores. */
    const __nv_bfloat16* sxp = s_x + k0;
    const __nv_bfloat16* scp = sc_p + k0;
    const __nv_bfloat16* shp = sh_p + k0;
    uint4 sc0 = *reinterpret_cast<const uint4*>(scp);
    uint4 sc1 = *reinterpret_cast<const uint4*>(scp + 8);
    uint4 sh0 = *reinterpret_cast<const uint4*>(shp);
    uint4 sh1 = *reinterpret_cast<const uint4*>(shp + 8);
    uint4 xv0 = *reinterpret_cast<const uint4*>(sxp);
    uint4 xv1 = *reinterpret_cast<const uint4*>(sxp + 8);
    auto norm_pair = [](uint32_t xu, uint32_t scu, uint32_t shu, float mean, float istd) -> uint32_t {
        __nv_bfloat162 xh, sh_, sc_;
        memcpy(&xh, &xu, 4); memcpy(&sc_, &scu, 4); memcpy(&sh_, &shu, 4);
        float2 xf = __bfloat1622float2(xh);
        float2 scf = __bfloat1622float2(sc_);
        float2 shf = __bfloat1622float2(sh_);
        float nvx = (xf.x - mean) * istd;
        float nvy = (xf.y - mean) * istd;
        __nv_bfloat162 yh = make_bfloat162(
            __float2bfloat16(fmaf(nvx, 1.0f + scf.x, shf.x)),
            __float2bfloat16(fmaf(nvy, 1.0f + scf.y, shf.y)));
        uint32_t yu;
        memcpy(&yu, &yh, 4);
        return yu;
    };
    uint4 yr0 = make_uint4(norm_pair(xv0.x, sc0.x, sh0.x, mean, istd),
                           norm_pair(xv0.y, sc0.y, sh0.y, mean, istd),
                           norm_pair(xv0.z, sc0.z, sh0.z, mean, istd),
                           norm_pair(xv0.w, sc0.w, sh0.w, mean, istd));
    uint4 yr1 = make_uint4(norm_pair(xv1.x, sc1.x, sh1.x, mean, istd),
                           norm_pair(xv1.y, sc1.y, sh1.y, mean, istd),
                           norm_pair(xv1.z, sc1.z, sh1.z, mean, istd),
                           norm_pair(xv1.w, sc1.w, sh1.w, mean, istd));
    __nv_bfloat16* yp = out + row_off + k0;
    *reinterpret_cast<uint4*>(yp)     = yr0;
    *reinterpret_cast<uint4*>(yp + 8) = yr1;
}

__global__ void silu_bf16_kernel(const __nv_bfloat16* in, __nv_bfloat16* out, int32_t n) {
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2bfloat16(silu_f32(__bfloat162float(in[i])));
}

__global__ void add_bf16_kernel(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, int32_t n) {
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i]));
}

/* Vectorized 8-wide (uint4 = 8 bf16) elementwise kernels. Identical per-element float math as the
 * scalar variants -> bit-exact parity; one 16B load/store per thread cuts memory instructions 8x.
 * Host guards 16B alignment + n%8==0; odd/unaligned lengths fall back to the scalar kernels. */
__global__ void silu_bf16_vec8_kernel(const __nv_bfloat16* __restrict__ in, __nv_bfloat16* __restrict__ out, int32_t n8) {
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    uint4 v = *reinterpret_cast<const uint4*>(in + static_cast<int64_t>(i) * 8);
    __nv_bfloat16 e[8];
    memcpy(e, &v, sizeof(v));
    __nv_bfloat16 o[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) o[k] = __float2bfloat16(silu_f32(__bfloat162float(e[k])));
    uint4 ov;
    memcpy(&ov, o, sizeof(ov));
    *reinterpret_cast<uint4*>(out + static_cast<int64_t>(i) * 8) = ov;
}

__global__ void add_bf16_vec8_kernel(const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b, __nv_bfloat16* __restrict__ out, int32_t n8) {
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    uint4 va = *reinterpret_cast<const uint4*>(a + static_cast<int64_t>(i) * 8);
    uint4 vb = *reinterpret_cast<const uint4*>(b + static_cast<int64_t>(i) * 8);
    __nv_bfloat16 ea[8], eb[8], o[8];
    memcpy(ea, &va, sizeof(va));
    memcpy(eb, &vb, sizeof(vb));
    #pragma unroll
    for (int k = 0; k < 8; ++k) o[k] = __float2bfloat16(__bfloat162float(ea[k]) + __bfloat162float(eb[k]));
    uint4 ov;
    memcpy(&ov, o, sizeof(ov));
    *reinterpret_cast<uint4*>(out + static_cast<int64_t>(i) * 8) = ov;
}

__global__ void sub_bf16_vec8_kernel(const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b, __nv_bfloat16* __restrict__ out, int32_t n8) {
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    uint4 va = *reinterpret_cast<const uint4*>(a + static_cast<int64_t>(i) * 8);
    uint4 vb = *reinterpret_cast<const uint4*>(b + static_cast<int64_t>(i) * 8);
    __nv_bfloat16 ea[8], eb[8], o[8];
    memcpy(ea, &va, sizeof(va));
    memcpy(eb, &vb, sizeof(vb));
    #pragma unroll
    for (int k = 0; k < 8; ++k) o[k] = __float2bfloat16(__bfloat162float(ea[k]) - __bfloat162float(eb[k]));
    uint4 ov;
    memcpy(&ov, o, sizeof(ov));
    *reinterpret_cast<uint4*>(out + static_cast<int64_t>(i) * 8) = ov;
}

__global__ void transpose_2d_bf16_kernel(const __nv_bfloat16* __restrict__ in, __nv_bfloat16* __restrict__ out, int32_t rows, int32_t cols) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(rows) * cols;
    if (idx >= total) return;
    int32_t r = static_cast<int32_t>(idx / cols);
    int32_t c = static_cast<int32_t>(idx - static_cast<int64_t>(r) * cols);
    out[static_cast<int64_t>(c) * rows + r] = in[idx];
}

} /* namespace */

/* ===========================================================================================
 * Wave FD-W32g — Speed-of-Light SMEM-tiled 2D BF16 transpose & channel-batched masked Euler step.
 *
 * Dynamic per-call toggle: FDIT_FLUX3_OPS_LEGACY=1 -> legacy kernels, anything else -> SoL kernels.
 * Deliberately NOT cached (zero static state) so tests can flip the mode in-process between calls. */
static inline bool flux3_ops_use_legacy() {
    const char* e = std::getenv("FDIT_FLUX3_OPS_LEGACY");
    return (e != nullptr && e[0] == '1' && e[1] == '\0');
}

/* SoL transpose: 32x32 tile, blockDim (32,8), padded SMEM stride 33 -> zero 32-way bank conflicts,
 * 100% coalesced global reads/writes, raw uint16_t bit copy (NaN/subnormal BF16 round-trips exactly).
 * 0-BIT-DIFF vs transpose_2d_bf16_kernel for every shape (incl. non-multiples of 32 and primes). */
static __global__ void __launch_bounds__(256) transpose_2d_bf16_sol_kernel(
    const uint16_t* __restrict__ in, uint16_t* __restrict__ out, int32_t rows, int32_t cols)
{
    __shared__ uint16_t sm[32][33];
    const int32_t x = blockIdx.x * 32 + threadIdx.x;
    const int32_t y0 = blockIdx.y * 32 + threadIdx.y;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int32_t y = y0 + k * 8;
        if (x < cols && y < rows) sm[threadIdx.y + k * 8][threadIdx.x] = in[static_cast<int64_t>(y) * cols + x];
    }
    __syncthreads();
    const int32_t ox = blockIdx.y * 32 + threadIdx.x;
    const int32_t oy0 = blockIdx.x * 32 + threadIdx.y;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int32_t oy = oy0 + k * 8;
        if (ox < rows && oy < cols) out[static_cast<int64_t>(oy) * rows + ox] = sm[threadIdx.x][threadIdx.y + k * 8];
    }
}

/* SoL masked Euler step: 2D grid, each thread owns pixel p and an 8-channel slice [c0, c1).
 * Zero 64-bit i % hw modulo; diff_mask/detail_mask/lock condition evaluated ONCE per pixel for all
 * channels; identical FP32 FMA expressions as euler_step_masked_kernel -> EXACT 0-BIT-DIFF across
 * locked, active, fractional, NaN-mask and detail-blend paths. */
static __global__ void __launch_bounds__(256) euler_step_masked_sol_kernel(
    float* __restrict__ x_f32,
    const __nv_bfloat16* __restrict__ vel,
    const __nv_bfloat16* __restrict__ vel_detail,
    const float* __restrict__ detail_mask,
    const __nv_bfloat16* __restrict__ x_src,
    const __nv_bfloat16* __restrict__ noise,
    const float* __restrict__ diff_mask,
    __nv_bfloat16* __restrict__ x_next,
    float dt,
    float next_sigma,
    int32_t channels,
    int32_t hw)
{
    const int32_t p = blockIdx.x * 256 + threadIdx.x;
    if (p >= hw) return;
    const int32_t c0 = blockIdx.y * 8;
    const int32_t c1 = min(c0 + 8, channels);
    const float w_src = 1.0f - next_sigma;
    /* [FM-36] Soft fractional activation mirrors euler_step_masked_kernel byte-for-byte. */
    const float step_span = fmaxf(-dt, 0.0f);
    const float cur_sigma = next_sigma + step_span;
    bool locked = false;
    float active = 1.0f;
    if (diff_mask != nullptr && x_src != nullptr) {
        const float m = diff_mask[p];
        if (!isfinite(m) || m <= 0.0f || next_sigma >= m) {
            locked = true;
        } else if (m < cur_sigma && step_span > 1e-6f) {
            active = fminf(fmaxf((m - next_sigma) / step_span, 0.0f), 1.0f);
        }
    }
    const bool has_detail = (vel_detail != nullptr && detail_mask != nullptr);
    const float dm = has_detail ? fminf(fmaxf(detail_mask[p], 0.0f), 1.0f) : 0.0f;
    for (int32_t c = c0; c < c1; ++c) {
        const int64_t i = static_cast<int64_t>(c) * hw + p;
        if (locked) {
            const float xs = __bfloat162float(x_src[i]);
            const float ns = (noise != nullptr && next_sigma > 0.0f) ? __bfloat162float(noise[i]) : 0.0f;
            const float xv_lock = fmaf(next_sigma, ns, w_src * xs);
            x_f32[i] = xv_lock;
            if (x_next != nullptr) x_next[i] = __float2bfloat16_rn(xv_lock);
            continue;
        }
        float v = __bfloat162float(vel[i]);
        if (has_detail) {
            const float vd = __bfloat162float(vel_detail[i]);
            v = fmaf(dm, vd - v, v);
        }
        float xv = fmaf(dt, v, x_f32[i]);
        if (active < 1.0f) {
            const float xs = __bfloat162float(x_src[i]);
            const float ns = (noise != nullptr && next_sigma > 0.0f) ? __bfloat162float(noise[i]) : 0.0f;
            const float x_ref = fmaf(next_sigma, ns, w_src * xs);
            xv = fmaf(active, xv - x_ref, x_ref);
        }
        x_f32[i] = xv;
        if (x_next != nullptr) x_next[i] = __float2bfloat16_rn(xv);
    }
}

/* K-21c-4: hidden C++ helper (NOT part of the 50 FDIT_API fdit_* exports): fused
 * gated_residual_add + AdaLN for the BF16 path (Step 0 / FDIT_NVFP4_1PASS=0 / FLUX.2). */
namespace fdit_detail {
#if defined(__GNUC__) || defined(__clang__)
__attribute__((visibility("hidden")))
#endif
cudaError_t gated_res_adaln_bf16(
    void* x_bf16, void* out_bf16,
    const void* gate0_bf16, const void* gate1_bf16,
    const void* scale0_bf16, const void* shift0_bf16,
    const void* scale1_bf16, const void* shift1_bf16,
    int32_t span0_len, int32_t M, int32_t K, float eps, cudaStream_t stream)
{
    if (!x_bf16 || !out_bf16 || !gate0_bf16 || !scale0_bf16 || !shift0_bf16 ||
        x_bf16 == out_bf16 || M <= 0 || K <= 0 || K > 4096 || (K & 15) != 0 ||
        !isfinite(eps) || !(eps > 0.0f) || span0_len < 0 || span0_len > M)
        return cudaErrorInvalidValue;
    const bool has_s1 = (scale1_bf16 != nullptr);
    if ((has_s1 != (shift1_bf16 != nullptr)) || (has_s1 != (gate1_bf16 != nullptr)))
        return cudaErrorInvalidValue;
    uintptr_t al = reinterpret_cast<uintptr_t>(x_bf16) | reinterpret_cast<uintptr_t>(out_bf16) |
                   reinterpret_cast<uintptr_t>(gate0_bf16) | reinterpret_cast<uintptr_t>(scale0_bf16) |
                   reinterpret_cast<uintptr_t>(shift0_bf16);
    if (has_s1)
        al |= reinterpret_cast<uintptr_t>(gate1_bf16) | reinterpret_cast<uintptr_t>(scale1_bf16) |
              reinterpret_cast<uintptr_t>(shift1_bf16);
    if ((al & 15u) != 0u) return cudaErrorMisalignedAddress;
    gated_res_adaln_bf16_vec8_kernel<<<static_cast<uint32_t>(M), 256, 0, stream>>>(
        static_cast<__nv_bfloat16*>(x_bf16),
        static_cast<__nv_bfloat16*>(out_bf16),
        static_cast<const __nv_bfloat16*>(gate0_bf16),
        static_cast<const __nv_bfloat16*>(gate1_bf16),
        static_cast<const __nv_bfloat16*>(scale0_bf16),
        static_cast<const __nv_bfloat16*>(shift0_bf16),
        static_cast<const __nv_bfloat16*>(scale1_bf16),
        static_cast<const __nv_bfloat16*>(shift1_bf16),
        span0_len, K, eps);
    return cudaGetLastError();
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((visibility("hidden")))
#endif
cudaError_t flash_attn_qkv_kvcache_bf16(
    const void* qkv_bf16,
    const void* kv_ref_bf16,
    void* out_bf16,
    int32_t N_q,
    int32_t N_ref,
    int32_t num_heads,
    cudaStream_t stream,
    float* out_lse_log2)
{
    if (!qkv_bf16 || !out_bf16 || N_q <= 0 || N_ref < 0 || num_heads <= 0 || num_heads > 65535)
        return cudaErrorInvalidValue;
    if ((reinterpret_cast<uintptr_t>(qkv_bf16) & 15u) != 0u)
        return cudaErrorMisalignedAddress;
    if (out_lse_log2 != nullptr && (reinterpret_cast<uintptr_t>(out_lse_log2) & 3u) != 0u)
        return cudaErrorMisalignedAddress;
    if (N_ref == 0 || kv_ref_bf16 == nullptr) {
        dim3 grid(static_cast<uint32_t>((N_q + kFA_Br - 1) / kFA_Br), static_cast<uint32_t>(num_heads));
        if (out_lse_log2 != nullptr) {
            flash_attn_mma_qkv_bf16_kernel<false, true><<<grid, 128, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(qkv_bf16),
                static_cast<__nv_bfloat16*>(out_bf16),
                N_q, num_heads, nullptr, 0, out_lse_log2);
        } else {
            flash_attn_mma_qkv_bf16_kernel<false, false><<<grid, 128, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(qkv_bf16),
                static_cast<__nv_bfloat16*>(out_bf16),
                N_q, num_heads);
        }
        return cudaGetLastError();
    }
    if ((reinterpret_cast<uintptr_t>(kv_ref_bf16) & 15u) != 0u)
        return cudaErrorMisalignedAddress;
    dim3 grid(static_cast<uint32_t>((N_q + kFA_Br - 1) / kFA_Br), static_cast<uint32_t>(num_heads));
    if (out_lse_log2 != nullptr) {
        flash_attn_mma_qkv_bf16_kernel<true, true><<<grid, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(qkv_bf16),
            static_cast<__nv_bfloat16*>(out_bf16),
            N_q, num_heads,
            static_cast<const __nv_bfloat16*>(kv_ref_bf16),
            N_ref, out_lse_log2);
    } else {
        flash_attn_mma_qkv_bf16_kernel<true, false><<<grid, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(qkv_bf16),
            static_cast<__nv_bfloat16*>(out_bf16),
            N_q, num_heads,
            static_cast<const __nv_bfloat16*>(kv_ref_bf16),
            N_ref);
    }
    return cudaGetLastError();
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((visibility("hidden")))
#endif
/* FM-36 E1-v2c Slice 2: Attentive Eraser (AAS+SS) FA2 launcher.
 * kFgOnly == (bg_to_fg_bias == 0.0f): fast tile early-exit writing ONLY qm > 0 rows
 * (run after the standard run_attn so bg/txt/ref rows stay 0-ULP bit-exact);
 * kFgOnly == false replaces run_attn in 1 exact BF16 MMA pass.
 * Layout: key columns [q_img_off, q_img_off+n_img) are target-image tokens tagged from
 * d_mask; [r0_lo, r0_hi) is the aligned ref[0] region (2+m_j); [t_lo, t_hi) is text (-1);
 * everything else / OOB is neutral (-2). Query rows follow the same q_img_off mapping. */
cudaError_t flash_attn_eraser_qkv_bf16(
    const void* qkv_bf16,
    const void* kv_ref_bf16,
    void* out_bf16,
    int32_t N_q,
    int32_t N_ref,
    int32_t num_heads,
    const float* d_mask,
    int32_t mask_len,
    int32_t n_img,
    int32_t q_img_off,
    int32_t t_lo,
    int32_t t_hi,
    int32_t r0_lo,
    int32_t r0_hi,
    float sup_bias,
    float act_bias,
    float ss_scale,
    float bg_to_fg_bias,
    float txt_suppress_bias,
    cudaStream_t stream,
    float* out_lse_log2)
{
    if (!qkv_bf16 || !out_bf16 || !d_mask || N_q <= 0 || N_ref < 0 ||
        num_heads <= 0 || num_heads > 65535 || n_img < 0 || q_img_off < 0 ||
        t_lo < 0 || t_hi < t_lo || r0_lo < 0 || r0_hi < r0_lo)
        return cudaErrorInvalidValue;
    /* FM-36 P1-2: mask_len bounds EVERY d_mask read (target img keys, aligned ref[0] keys and
     * target img queries); layout ranges must fit the query/key space; N_q + N_ref is computed
     * in int32 inside the kernel, so guard the int64 sum against INT32_MAX overflow. */
    if (mask_len < 0 || n_img > mask_len || q_img_off + n_img > N_q || t_hi > N_q ||
        r0_hi > N_q + N_ref || (r0_hi - r0_lo) > mask_len ||
        static_cast<int64_t>(N_q) + static_cast<int64_t>(N_ref) > INT32_MAX)
        return cudaErrorInvalidValue;
    if (!std::isfinite(sup_bias) || sup_bias < 0.0f || sup_bias > 80.0f ||
        !std::isfinite(act_bias) || act_bias < 0.0f || act_bias > 40.0f ||
        !std::isfinite(ss_scale) || ss_scale < 0.0f || ss_scale > 10.0f ||
        !std::isfinite(bg_to_fg_bias) || bg_to_fg_bias < 0.0f || bg_to_fg_bias > 80.0f ||
        !std::isfinite(txt_suppress_bias) || txt_suppress_bias < 0.0f || txt_suppress_bias > 80.0f)
        return cudaErrorInvalidValue;
    if ((reinterpret_cast<uintptr_t>(qkv_bf16) & 15u) != 0u)
        return cudaErrorMisalignedAddress;
    if ((reinterpret_cast<uintptr_t>(d_mask) & 3u) != 0u)
        return cudaErrorMisalignedAddress;
    if (out_lse_log2 != nullptr && (reinterpret_cast<uintptr_t>(out_lse_log2) & 3u) != 0u)
        return cudaErrorMisalignedAddress;
    if (N_ref > 0 && kv_ref_bf16 == nullptr)
        return cudaErrorInvalidValue;
    if (N_ref > 0 && (reinterpret_cast<uintptr_t>(kv_ref_bf16) & 15u) != 0u)
        return cudaErrorMisalignedAddress;
    dim3 grid(static_cast<uint32_t>((N_q + kFA_Br - 1) / kFA_Br), static_cast<uint32_t>(num_heads));
    if (bg_to_fg_bias == 0.0f) {
        flash_attn_mma_eraser_qkv_bf16_kernel<true><<<grid, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(qkv_bf16),
            static_cast<__nv_bfloat16*>(out_bf16),
            N_q, num_heads,
            static_cast<const __nv_bfloat16*>(kv_ref_bf16),
            N_ref, out_lse_log2, d_mask, mask_len,
            n_img, q_img_off, t_lo, t_hi, r0_lo, r0_hi,
            sup_bias, act_bias, ss_scale, bg_to_fg_bias, txt_suppress_bias);
    } else {
        flash_attn_mma_eraser_qkv_bf16_kernel<false><<<grid, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(qkv_bf16),
            static_cast<__nv_bfloat16*>(out_bf16),
            N_q, num_heads,
            static_cast<const __nv_bfloat16*>(kv_ref_bf16),
            N_ref, out_lse_log2, d_mask, mask_len,
            n_img, q_img_off, t_lo, t_hi, r0_lo, r0_hi,
            sup_bias, act_bias, ss_scale, bg_to_fg_bias, txt_suppress_bias);
    }
    return cudaGetLastError();
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((visibility("hidden")))
#endif
cudaError_t extract_kv_from_qkv_bf16(
    const void* qkv_bf16,
    void* kv_out_bf16,
    int32_t N,
    int32_t Hdim,
    cudaStream_t stream)
{
    if (!qkv_bf16 || !kv_out_bf16 || N <= 0 || Hdim <= 0 || (Hdim & 7) != 0)
        return cudaErrorInvalidValue;
    if (((reinterpret_cast<uintptr_t>(qkv_bf16) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(kv_out_bf16) & 15u) != 0u))
        return cudaErrorMisalignedAddress;
    int64_t total_u4 = static_cast<int64_t>(N) * ((2 * Hdim) >> 3);
    int64_t grid = (total_u4 + 255) / 256;
    if (grid > 65535) grid = 65535;
    extract_kv_from_qkv_bf16_vec8_kernel<<<static_cast<uint32_t>(grid), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(qkv_bf16),
        static_cast<__nv_bfloat16*>(kv_out_bf16),
        N, Hdim);
    return cudaGetLastError();
}

/* Phase S1-b: Untwist RoPE variant (falls back bit-exact to vec8 copy when beta == 0). */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((visibility("hidden")))
#endif
cudaError_t extract_kv_from_qkv_untwist_bf16(
    const void* qkv_bf16,
    const float* pos4_f32,
    void* kv_out_bf16,
    int32_t N,
    int32_t num_heads,
    float theta,
    float beta,
    float high_freq_frac,
    cudaStream_t stream)
{
    if (beta <= 0.0f) {
        return extract_kv_from_qkv_bf16(qkv_bf16, kv_out_bf16, N, num_heads * 128, stream);
    }
    if (!qkv_bf16 || !pos4_f32 || !kv_out_bf16 || N <= 0 || num_heads <= 0 ||
        !isfinite(theta) || !(theta > 0.0f) || !isfinite(beta)) {
        return cudaErrorInvalidValue;
    }
    if (((reinterpret_cast<uintptr_t>(qkv_bf16) & 7u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(kv_out_bf16) & 7u) != 0u)) {
        return cudaErrorMisalignedAddress;
    }
    if (beta > 1.0f) beta = 1.0f;
    float hf = (high_freq_frac > 0.0f && isfinite(high_freq_frac)) ? high_freq_frac : 1.0f;
    if (hf > 1.0f) hf = 1.0f;
    RopeOmegaLut nb{};
    const double lt_d = log(static_cast<double>(theta));
    const double cut = static_cast<double>(hf) * 16.0;
    for (int j = 0; j < 16; ++j) {
        double om = exp(-lt_d * (static_cast<double>(j) / 16.0));
        double w = 0.0;
        if (hf >= 0.9999f) {
            w = 1.0;
        } else if (static_cast<double>(j) + 0.5 <= cut) {
            w = 1.0;
        } else if (static_cast<double>(j) < cut + 2.0) {
            /* Smooth 2-band linear taper at the high/low frequency boundary. */
            w = 1.0 - (static_cast<double>(j) + 0.5 - cut) / 2.5;
            if (w < 0.0) w = 0.0;
            if (w > 1.0) w = 1.0;
        }
        nb.om[j] = (w > 0.0) ? static_cast<float>(-static_cast<double>(beta) * w * om) : 0.0f;
    }
    const int64_t total_warps = static_cast<int64_t>(N) * num_heads;
    constexpr int wpb = 8;
    int64_t grid = (total_warps + wpb - 1) / wpb;
    if (grid > 0x7fffffffLL) return cudaErrorInvalidValue;
    extract_kv_untwist_bf16_kernel<<<static_cast<uint32_t>(grid), wpb * 32, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(qkv_bf16),
        pos4_f32,
        static_cast<__nv_bfloat16*>(kv_out_bf16),
        N, num_heads, nb);
    return cudaGetLastError();
}

/* Phase S1-b: DyPE zero-recapture RoPE helper reading 192 B device LUT [base[16], y[16], x[16]]. */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((visibility("hidden")))
#endif
cudaError_t qknorm_rope_4d_qkv_lut_bf16(
    void* qkv_bf16,
    const void* q_scale_bf16,
    const void* k_scale_bf16,
    const float* pos4_f32,
    const float* d_omega_lut48,
    int32_t N,
    int32_t num_heads,
    float eps,
    float theta,
    cudaStream_t stream)
{
    if (!d_omega_lut48) {
        return fdit_qknorm_rope_4d_qkv_bf16(qkv_bf16, q_scale_bf16, k_scale_bf16, pos4_f32, N, num_heads, eps, theta, stream);
    }
    if (!qkv_bf16 || !q_scale_bf16 || !k_scale_bf16 || !pos4_f32) return cudaErrorInvalidValue;
    if (N <= 0 || num_heads <= 0 || !(eps > 0.0f) || !isfinite(eps)) return cudaErrorInvalidValue;
    if (((reinterpret_cast<uintptr_t>(qkv_bf16) & 7u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(q_scale_bf16) & 7u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(k_scale_bf16) & 7u) != 0u))
        return cudaErrorMisalignedAddress;
    const int64_t total_warps = static_cast<int64_t>(N) * num_heads * 2;
    constexpr int wpb = 8;
    const int64_t grid = (total_warps + wpb - 1) / wpb;
    if (grid > 0x7fffffffLL) return cudaErrorInvalidValue;
    RopeOmegaLut unused_lut{};
    qknorm_rope_4d_qkv_kernel<<<static_cast<uint32_t>(grid), wpb * 32, 0, stream>>>(
        static_cast<__nv_bfloat16*>(qkv_bf16),
        static_cast<const __nv_bfloat16*>(q_scale_bf16),
        static_cast<const __nv_bfloat16*>(k_scale_bf16),
        pos4_f32, N, num_heads, eps, unused_lut, d_omega_lut48);
    return cudaGetLastError();
}

/* Phase S1-b: NAG micro-FA2 cross-attention guidance (in-place update on attn_img [N_img, H]). */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((visibility("hidden")))
#endif
cudaError_t nag_apply_cross_attn_bf16(
    const void* qkv_img_bf16,
    const void* qkv_pos_bf16,
    const void* qkv_neg_bf16,
    void* tmp_pos_bf16,
    void* attn_img_bf16,
    int32_t N_img,
    int32_t N_pos,
    int32_t N_neg,
    int32_t num_heads,
    float nag_scale,
    float nag_tau,
    float nag_alpha,
    cudaStream_t stream,
    float* lse_pos_f32,
    const float* lse_joint_f32)
{
    if (!qkv_img_bf16 || !qkv_pos_bf16 || !qkv_neg_bf16 || !tmp_pos_bf16 || !attn_img_bf16)
        return cudaErrorInvalidValue;
    if (lse_joint_f32 != nullptr && lse_pos_f32 == nullptr)
        return cudaErrorInvalidValue;
    if (N_img <= 0 || N_pos <= 0 || N_neg <= 0 || num_heads <= 0 || num_heads > 65535)
        return cudaErrorInvalidValue;
    if (!std::isfinite(nag_scale) || !std::isfinite(nag_tau) || !std::isfinite(nag_alpha) ||
        !(nag_tau > 0.0f))
        return cudaErrorInvalidValue;
    if (((reinterpret_cast<uintptr_t>(qkv_img_bf16) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(qkv_pos_bf16) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(qkv_neg_bf16) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(tmp_pos_bf16) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(attn_img_bf16) & 15u) != 0u) ||
        (lse_pos_f32 != nullptr && (reinterpret_cast<uintptr_t>(lse_pos_f32) & 3u) != 0u) ||
        (lse_joint_f32 != nullptr && (reinterpret_cast<uintptr_t>(lse_joint_f32) & 3u) != 0u))
        return cudaErrorMisalignedAddress;
    const float phi = nag_scale - 1.0f;
    if (phi <= 0.0f || nag_alpha <= 0.0f) return cudaSuccess;
    dim3 grid(static_cast<uint32_t>((N_img + kFA_Br - 1) / kFA_Br), static_cast<uint32_t>(num_heads));
    nag_cross_attn_mma_bf16_kernel<false><<<grid, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(qkv_img_bf16),
        static_cast<const __nv_bfloat16*>(qkv_pos_bf16),
        static_cast<__nv_bfloat16*>(tmp_pos_bf16),
        nullptr,
        lse_pos_f32,
        nullptr,
        N_img, N_pos, num_heads, 0.0f, nag_tau, nag_alpha);
    cudaError_t err1 = cudaGetLastError();
    if (err1 != cudaSuccess) return err1;
    nag_cross_attn_mma_bf16_kernel<true><<<grid, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(qkv_img_bf16),
        static_cast<const __nv_bfloat16*>(qkv_neg_bf16),
        static_cast<__nv_bfloat16*>(tmp_pos_bf16),
        static_cast<__nv_bfloat16*>(attn_img_bf16),
        lse_pos_f32,
        lse_joint_f32,
        N_img, N_neg, num_heads, phi, nag_tau, nag_alpha);
    return cudaGetLastError();
}
} /* namespace fdit_detail */

/* Internal zero-dep fused-epilogue IMMA INT8 GEMM (src/fdit_int8_gemm.cu). */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((visibility("hidden")))
#endif
cudaError_t fdit_launch_int8_gemm_fused_bf16(
    const int8_t* q_x, const int8_t* q_w,
    const float* scale_x, const float* scale_w,
    const void* residual_bf16, void* out_bf16,
    int32_t M, int32_t N, int32_t K, cudaStream_t stream);

extern "C" {

FDIT_API cudaError_t fdit_int8_gemm_bf16(
    void* cublaslt_handle,
    const int8_t* q_x,
    const int8_t* q_w,
    const float* scale_x,
    const float* scale_w,
    const void* residual_bf16,
    void* out_bf16,
    int32_t* scratch_i32,
    void* lt_ws,
    size_t lt_ws_bytes,
    int32_t M,
    int32_t N,
    int32_t K,
    cudaStream_t stream)
{
    if (!q_x || !q_w || !scale_x || !scale_w || !out_bf16)
        return cudaErrorInvalidValue;
    if (M <= 0 || N <= 0 || K <= 0 || (K & 3) != 0)
        return cudaErrorInvalidValue;

    /* Fast path: pure PTX mma.sync.m16n8k32.s8 with fused (sx*sw) [+ residual] -> BF16 epilogue! */
    const bool fused_ok = (M >= 256) && ((N & 127) == 0) && ((K & 63) == 0) &&
        ((reinterpret_cast<uintptr_t>(q_x) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(q_w) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(scale_w) & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out_bf16) & 3u) == 0u) &&
        (residual_bf16 == nullptr || ((reinterpret_cast<uintptr_t>(residual_bf16) & 3u) == 0u));
    if (fused_ok) {
        return fdit_launch_int8_gemm_fused_bf16(
            q_x, q_w, scale_x, scale_w, residual_bf16, out_bf16, M, N, K, stream);
    }

    if (!cublaslt_handle || !scratch_i32)
        return cudaErrorInvalidValue;

    cublasLtHandle_t lt = static_cast<cublasLtHandle_t>(cublaslt_handle);
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr;
    cublasStatus_t st = CUBLAS_STATUS_SUCCESS;

    /* Row-major C[M,N] = X[M,K] @ W[N,K]^T  <==>  Col-major C[N,M] = W^T[N,K] @ X[K,M] */
    cublasOperation_t op_t = CUBLAS_OP_T;
    cublasOperation_t op_n = CUBLAS_OP_N;
    st = cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32I, CUDA_R_32I);
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t));
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n));
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_8I, K, N, K);
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_8I, K, M, K);
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&c_desc, CUDA_R_32I, N, M, N);

    if (st == CUBLAS_STATUS_SUCCESS) {
        int cur_dev = 0;
        (void)cudaGetDevice(&cur_dev);
        GemmKey key{cur_dev, 0, M, N, K, lt_ws ? lt_ws_bytes : 0u};
        cublasLtMatmulAlgo_t algo{};
        bool found = false;
        {
            std::lock_guard<std::mutex> lk(g_algo_mu);
            auto it = g_algo_cache.find(key);
            if (it != g_algo_cache.end()) { algo = it->second; found = true; }
        }
        if (!found) {
            cublasLtMatmulPreference_t pref = nullptr;
            st = cublasLtMatmulPreferenceCreate(&pref);
            if (st == CUBLAS_STATUS_SUCCESS) {
                st = cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lt_ws_bytes, sizeof(lt_ws_bytes));
            }
            cublasLtMatmulHeuristicResult_t res{};
            int n_ret = 0;
            if (st == CUBLAS_STATUS_SUCCESS) {
                st = cublasLtMatmulAlgoGetHeuristic(lt, op_desc, a_desc, b_desc, c_desc, c_desc, pref, 1, &res, &n_ret);
            }
            if (pref) cublasLtMatmulPreferenceDestroy(pref);
            if (st == CUBLAS_STATUS_SUCCESS && n_ret > 0) {
                algo = res.algo;
                found = true;
                std::lock_guard<std::mutex> lk(g_algo_mu);
                g_algo_cache[key] = algo;
            }
        }
        if (st == CUBLAS_STATUS_SUCCESS) {
            int32_t alpha = 1, beta = 0;
            st = cublasLtMatmul(
                lt, op_desc, &alpha,
                q_w, a_desc,
                q_x, b_desc,
                &beta,
                scratch_i32, c_desc,
                scratch_i32, c_desc,
                found ? &algo : nullptr,
                lt_ws, lt_ws_bytes,
                stream);
        }
    }

    if (c_desc) cublasLtMatrixLayoutDestroy(c_desc);
    if (b_desc) cublasLtMatrixLayoutDestroy(b_desc);
    if (a_desc) cublasLtMatrixLayoutDestroy(a_desc);
    if (op_desc) cublasLtMatmulDescDestroy(op_desc);
    if (st != CUBLAS_STATUS_SUCCESS) return cudaErrorUnknown;

    const bool vec4_ok = ((N & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(scratch_i32) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(scale_w) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out_bf16) & 7u) == 0u) &&
        (residual_bf16 == nullptr || ((reinterpret_cast<uintptr_t>(residual_bf16) & 7u) == 0u));

    if (vec4_ok) {
        int64_t total4 = static_cast<int64_t>(M) * (N >> 2);
        int64_t grid = (total4 + 255) / 256;
        dequant_i32_to_bf16_vec4_kernel<<<static_cast<uint32_t>(grid), 256, 0, stream>>>(
            scratch_i32, scale_x, scale_w,
            static_cast<const __nv_bfloat16*>(residual_bf16),
            static_cast<__nv_bfloat16*>(out_bf16), M, N);
    } else {
        int64_t total = static_cast<int64_t>(M) * N;
        int64_t grid = (total + 255) / 256;
        dequant_i32_to_bf16_scalar_kernel<<<static_cast<uint32_t>(grid), 256, 0, stream>>>(
            scratch_i32, scale_x, scale_w,
            static_cast<const __nv_bfloat16*>(residual_bf16),
            static_cast<__nv_bfloat16*>(out_bf16), M, N);
    }
    return cudaGetLastError();
}

FDIT_API cudaError_t fdit_bf16_gemm_bf16(
    void* cublaslt_handle,
    const void* x_bf16,
    const void* w_bf16,
    void* out_bf16,
    void* lt_ws,
    size_t lt_ws_bytes,
    int32_t M,
    int32_t N,
    int32_t K,
    cudaStream_t stream)
{
    if (!cublaslt_handle || !x_bf16 || !w_bf16 || !out_bf16 || M <= 0 || N <= 0 || K <= 0)
        return cudaErrorInvalidValue;

    cublasLtHandle_t lt = static_cast<cublasLtHandle_t>(cublaslt_handle);
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr;
    cublasOperation_t op_t = CUBLAS_OP_T, op_n = CUBLAS_OP_N;
    cublasStatus_t st = cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t));
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n));
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_16BF, K, N, K);
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_16BF, K, M, K);
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&c_desc, CUDA_R_16BF, N, M, N);

    if (st == CUBLAS_STATUS_SUCCESS) {
        float alpha = 1.0f, beta = 0.0f;
        st = cublasLtMatmul(
            lt, op_desc, &alpha,
            w_bf16, a_desc,
            x_bf16, b_desc,
            &beta,
            out_bf16, c_desc,
            out_bf16, c_desc,
            nullptr, lt_ws, lt_ws_bytes, stream);
    }
    if (c_desc) cublasLtMatrixLayoutDestroy(c_desc);
    if (b_desc) cublasLtMatrixLayoutDestroy(b_desc);
    if (a_desc) cublasLtMatrixLayoutDestroy(a_desc);
    if (op_desc) cublasLtMatmulDescDestroy(op_desc);
    return (st == CUBLAS_STATUS_SUCCESS) ? cudaSuccess : cudaErrorUnknown;
}

FDIT_API cudaError_t fdit_qknorm_rope_4d_qkv_bf16(
    void* qkv_bf16,
    const void* q_scale_bf16,
    const void* k_scale_bf16,
    const float* pos4_f32,
    int32_t N,
    int32_t num_heads,
    float eps,
    float theta,
    cudaStream_t stream)
{
    if (!qkv_bf16 || !q_scale_bf16 || !k_scale_bf16 || !pos4_f32) return cudaErrorInvalidValue;
    if (N <= 0 || num_heads <= 0 || !(eps > 0.0f) || !isfinite(eps) || !(theta > 0.0f) || !isfinite(theta))
        return cudaErrorInvalidValue;
    if (((reinterpret_cast<uintptr_t>(qkv_bf16) & 7u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(q_scale_bf16) & 7u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(k_scale_bf16) & 7u) != 0u))
        return cudaErrorMisalignedAddress;
    int64_t total_warps = static_cast<int64_t>(N) * num_heads * 2;
    constexpr int wpb = 8;
    int64_t grid = (total_warps + wpb - 1) / wpb;
    if (grid > 0x7fffffffLL) return cudaErrorInvalidValue;
    RopeOmegaLut lut{};
    const double lt_d = log(static_cast<double>(theta));
    for (int j = 0; j < 16; ++j) {
        lut.om[j] = static_cast<float>(exp(-lt_d * (static_cast<double>(j) / 16.0)));
    }
    qknorm_rope_4d_qkv_kernel<<<static_cast<uint32_t>(grid), wpb * 32, 0, stream>>>(
        static_cast<__nv_bfloat16*>(qkv_bf16),
        static_cast<const __nv_bfloat16*>(q_scale_bf16),
        static_cast<const __nv_bfloat16*>(k_scale_bf16),
        pos4_f32, N, num_heads, eps, lut);
    return cudaGetLastError();
}

FDIT_API cudaError_t fdit_flash_attn_qkv_bf16(
    const void* qkv_bf16,
    void* out_bf16,
    int32_t N,
    int32_t num_heads,
    cudaStream_t stream)
{
    if (!qkv_bf16 || !out_bf16 || N <= 0 || num_heads <= 0 || num_heads > 65535)
        return cudaErrorInvalidValue;
    if (((reinterpret_cast<uintptr_t>(qkv_bf16) & 15u) != 0u))
        return cudaErrorMisalignedAddress;
    dim3 grid(static_cast<uint32_t>((N + kFA_Br - 1) / kFA_Br), static_cast<uint32_t>(num_heads));
    flash_attn_mma_qkv_bf16_kernel<false><<<grid, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(qkv_bf16),
        static_cast<__nv_bfloat16*>(out_bf16),
        N, num_heads);
    return cudaGetLastError();
}

FDIT_API cudaError_t fdit_gated_residual_add_bf16(
    void* x_bf16, const void* out_bf16, const void* gate_bf16, int32_t rows, int32_t K, cudaStream_t stream)
{
    if (!x_bf16 || !out_bf16 || !gate_bf16 || rows <= 0 || K <= 0) return cudaErrorInvalidValue;
    const bool vec8_ok = ((K & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out_bf16) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(gate_bf16) & 15u) == 0u);
    if (vec8_ok) {
        int64_t total8 = static_cast<int64_t>(rows) * (K >> 3);
        int64_t grid = (total8 + 255) / 256;
        if (grid > 0x7fffffffLL) return cudaErrorInvalidValue;
        gated_residual_add_vec8_kernel<<<static_cast<uint32_t>(grid), 256, 0, stream>>>(
            static_cast<__nv_bfloat16*>(x_bf16),
            static_cast<const __nv_bfloat16*>(out_bf16),
            static_cast<const __nv_bfloat16*>(gate_bf16),
            rows, K);
        return cudaGetLastError();
    }
    int64_t total = static_cast<int64_t>(rows) * K;
    int64_t grid = (total + 255) / 256;
    if (grid > 0x7fffffffLL) return cudaErrorInvalidValue;
    gated_residual_add_kernel<<<static_cast<uint32_t>(grid), 256, 0, stream>>>(
        static_cast<__nv_bfloat16*>(x_bf16),
        static_cast<const __nv_bfloat16*>(out_bf16),
        static_cast<const __nv_bfloat16*>(gate_bf16),
        rows, K);
    return cudaGetLastError();
}

FDIT_API cudaError_t fdit_adaln_bf16(
    const void* x_bf16, const void* mod_scale_bf16, const void* mod_shift_bf16,
    void* out_bf16, int32_t M, int32_t K, float eps, cudaStream_t stream)
{
    if (!x_bf16 || !mod_scale_bf16 || !mod_shift_bf16 || !out_bf16 || x_bf16 == out_bf16 ||
        M <= 0 || K <= 0 || !(eps > 0.0f) || !isfinite(eps))
        return cudaErrorInvalidValue;
    /* K-21c-4: vectorized bit-exact path (K<=4096, K%16==0, all pointers 16B aligned). */
    const bool vec8_ok = (K <= 4096) && ((K & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(mod_scale_bf16) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(mod_shift_bf16) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out_bf16) & 15u) == 0u);
    if (vec8_ok) {
        adaln_bf16_vec8_kernel<<<static_cast<uint32_t>(M), 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x_bf16),
            static_cast<const __nv_bfloat16*>(mod_scale_bf16),
            static_cast<const __nv_bfloat16*>(mod_shift_bf16),
            static_cast<__nv_bfloat16*>(out_bf16),
            K, eps);
        return cudaGetLastError();
    }
    adaln_bf16_kernel<<<static_cast<uint32_t>(M), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x_bf16),
        static_cast<const __nv_bfloat16*>(mod_scale_bf16),
        static_cast<const __nv_bfloat16*>(mod_shift_bf16),
        static_cast<__nv_bfloat16*>(out_bf16),
        K, eps);
    return cudaGetLastError();
}

FDIT_API cudaError_t fdit_silu_bf16(const void* in_bf16, void* out_bf16, int32_t n, cudaStream_t stream) {
    if (!in_bf16 || !out_bf16 || n <= 0) return cudaErrorInvalidValue;
    const bool vec_ok = ((n & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(in_bf16) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out_bf16) & 15u) == 0u);
    if (vec_ok) {
        int32_t n8 = n >> 3;
        int64_t grid = (static_cast<int64_t>(n8) + 255) / 256;
        if (grid > 0x7fffffffLL) return cudaErrorInvalidValue;
        silu_bf16_vec8_kernel<<<static_cast<uint32_t>(grid), 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(in_bf16), static_cast<__nv_bfloat16*>(out_bf16), n8);
        return cudaGetLastError();
    }
    int64_t grid = (static_cast<int64_t>(n) + 255) / 256;
    if (grid > 0x7fffffffLL) return cudaErrorInvalidValue;
    silu_bf16_kernel<<<static_cast<uint32_t>(grid), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(in_bf16), static_cast<__nv_bfloat16*>(out_bf16), n);
    return cudaGetLastError();
}

__global__ void sub_bf16_kernel(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    int32_t n)
{
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = __float2bfloat16(__bfloat162float(a[i]) - __bfloat162float(b[i]));
    }
}

__global__ void fbc_delta_l1_kernel(
    const __nv_bfloat16* __restrict__ after_b0,
    const __nv_bfloat16* __restrict__ before_b0,
    const __nv_bfloat16* __restrict__ prev_delta,
    float* __restrict__ out_sums2,
    int32_t slot,
    int32_t n)
{
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    float s_diff = 0.0f;
    float s_ref = 0.0f;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        float cur = __bfloat162float(after_b0[i]) - __bfloat162float(before_b0[i]);
        float prv = __bfloat162float(prev_delta[i]);
        s_diff += fabsf(cur - prv);
        s_ref  += fabsf(prv);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s_diff += __shfl_down_sync(0xffffffffu, s_diff, off);
        s_ref  += __shfl_down_sync(0xffffffffu, s_ref, off);
    }
    __shared__ float sd[8], sr[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) { sd[warp] = s_diff; sr[warp] = s_ref; }
    __syncthreads();
    if (warp == 0) {
        int nw = blockDim.x >> 5;
        float bd = (lane < nw) ? sd[lane] : 0.0f;
        float br = (lane < nw) ? sr[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            bd += __shfl_down_sync(0xffffffffu, bd, off);
            br += __shfl_down_sync(0xffffffffu, br, off);
        }
        if (lane == 0) {
            if (gridDim.x == 1) {
                out_sums2[0] = bd;
                out_sums2[1] = br;
            } else {
                g_fbc_part[slot][blockIdx.x * 2 + 0] = bd;
                g_fbc_part[slot][blockIdx.x * 2 + 1] = br;
            }
        }
    }
}

/* Vectorized 8-wide (uint4) FBC delta-L1 reduction: identical per-element fabs math, one 16B load per
 * array per thread. Reduction order shifts slightly vs the scalar strided loop but stays cos>=0.999999. */
__global__ void fbc_delta_l1_vec8_kernel(
    const __nv_bfloat16* __restrict__ after_b0,
    const __nv_bfloat16* __restrict__ before_b0,
    const __nv_bfloat16* __restrict__ prev_delta,
    float* __restrict__ out_sums2,
    int32_t slot,
    int32_t n8)
{
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    float s_diff = 0.0f;
    float s_ref = 0.0f;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n8; i += stride) {
        int64_t base = i * 8;
        uint4 va = *reinterpret_cast<const uint4*>(after_b0 + base);
        uint4 vb = *reinterpret_cast<const uint4*>(before_b0 + base);
        uint4 vp = *reinterpret_cast<const uint4*>(prev_delta + base);
        __nv_bfloat16 ea[8], eb[8], ep[8];
        memcpy(ea, &va, sizeof(va));
        memcpy(eb, &vb, sizeof(vb));
        memcpy(ep, &vp, sizeof(vp));
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float cur = __bfloat162float(ea[k]) - __bfloat162float(eb[k]);
            float prv = __bfloat162float(ep[k]);
            s_diff += fabsf(cur - prv);
            s_ref  += fabsf(prv);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s_diff += __shfl_down_sync(0xffffffffu, s_diff, off);
        s_ref  += __shfl_down_sync(0xffffffffu, s_ref, off);
    }
    __shared__ float sd[8], sr[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) { sd[warp] = s_diff; sr[warp] = s_ref; }
    __syncthreads();
    if (warp == 0) {
        int nw = blockDim.x >> 5;
        float bd = (lane < nw) ? sd[lane] : 0.0f;
        float br = (lane < nw) ? sr[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            bd += __shfl_down_sync(0xffffffffu, bd, off);
            br += __shfl_down_sync(0xffffffffu, br, off);
        }
        if (lane == 0) {
            if (gridDim.x == 1) {
                out_sums2[0] = bd;
                out_sums2[1] = br;
            } else {
                g_fbc_part[slot][blockIdx.x * 2 + 0] = bd;
                g_fbc_part[slot][blockIdx.x * 2 + 1] = br;
            }
        }
    }
}

/* Phase K-5 Stage 2: deterministic ascending double-precision reduction of per-block partials.
 * One warp (32 lanes): lane t accumulates blocks t, t+32, t+64, ... in ascending order, then a
 * shfl_down tree folds lanes 0..31 in ascending order. No atomicAdd, no serial single-thread loop. */
__global__ void fbc_delta_l1_reduce_kernel(int32_t slot, int32_t n_blocks, float* __restrict__ sums2) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x);
    const float* p = &g_fbc_part[slot][0];
    double sd = 0.0, sr = 0.0;
    for (int32_t b = lane; b < n_blocks; b += 32) {
        sd += static_cast<double>(p[b * 2 + 0]);
        sr += static_cast<double>(p[b * 2 + 1]);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sd += __shfl_down_sync(0xffffffffu, sd, off);
        sr += __shfl_down_sync(0xffffffffu, sr, off);
    }
    if (lane == 0) {
        sums2[0] = static_cast<float>(sd);
        sums2[1] = static_cast<float>(sr);
    }
}

FDIT_API cudaError_t fdit_add_bf16(const void* a_bf16, const void* b_bf16, void* out_bf16, int32_t n, cudaStream_t stream) {
    if (!a_bf16 || !b_bf16 || !out_bf16 || n <= 0) return cudaErrorInvalidValue;
    const bool vec_ok = ((n & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(a_bf16) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(b_bf16) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out_bf16) & 15u) == 0u);
    if (vec_ok) {
        int32_t n8 = n >> 3;
        int64_t grid = (static_cast<int64_t>(n8) + 255) / 256;
        if (grid > 0x7fffffffLL) return cudaErrorInvalidValue;
        add_bf16_vec8_kernel<<<static_cast<uint32_t>(grid), 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(a_bf16),
            static_cast<const __nv_bfloat16*>(b_bf16),
            static_cast<__nv_bfloat16*>(out_bf16), n8);
        return cudaGetLastError();
    }
    int64_t grid = (static_cast<int64_t>(n) + 255) / 256;
    if (grid > 0x7fffffffLL) return cudaErrorInvalidValue;
    add_bf16_kernel<<<static_cast<uint32_t>(grid), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(a_bf16),
        static_cast<const __nv_bfloat16*>(b_bf16),
        static_cast<__nv_bfloat16*>(out_bf16), n);
    return cudaGetLastError();
}

FDIT_API cudaError_t fdit_sub_bf16(const void* a_bf16, const void* b_bf16, void* out_bf16, int32_t n, cudaStream_t stream) {
    if (!a_bf16 || !b_bf16 || !out_bf16 || n <= 0) return cudaErrorInvalidValue;
    const bool vec_ok = ((n & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(a_bf16) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(b_bf16) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out_bf16) & 15u) == 0u);
    if (vec_ok) {
        int32_t n8 = n >> 3;
        int64_t grid = (static_cast<int64_t>(n8) + 255) / 256;
        if (grid > 0x7fffffffLL) return cudaErrorInvalidValue;
        sub_bf16_vec8_kernel<<<static_cast<uint32_t>(grid), 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(a_bf16),
            static_cast<const __nv_bfloat16*>(b_bf16),
            static_cast<__nv_bfloat16*>(out_bf16), n8);
        return cudaGetLastError();
    }
    int64_t grid = (static_cast<int64_t>(n) + 255) / 256;
    if (grid > 0x7fffffffLL) return cudaErrorInvalidValue;
    sub_bf16_kernel<<<static_cast<uint32_t>(grid), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(a_bf16),
        static_cast<const __nv_bfloat16*>(b_bf16),
        static_cast<__nv_bfloat16*>(out_bf16), n);
    return cudaGetLastError();
}

FDIT_API cudaError_t fdit_fbc_delta_l1_bf16(
    const void* after_b0_bf16,
    const void* before_b0_bf16,
    const void* prev_delta_bf16,
    float* sums2_dev_f32,
    int32_t n,
    cudaStream_t stream)
{
    if (!after_b0_bf16 || !before_b0_bf16 || !prev_delta_bf16 || !sums2_dev_f32 || n <= 0)
        return cudaErrorInvalidValue;
    if ((reinterpret_cast<uintptr_t>(sums2_dev_f32) & 3u) != 0u) return cudaErrorMisalignedAddress;
    const int32_t slot = static_cast<int32_t>(g_fbc_slot_seq.fetch_add(1u, std::memory_order_relaxed) % static_cast<uint32_t>(kFbcRingSlots));
    const bool vec_ok = ((n & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(after_b0_bf16) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(before_b0_bf16) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(prev_delta_bf16) & 15u) == 0u);
    if (vec_ok) {
        int32_t n8 = n >> 3;
        int64_t blocks = (static_cast<int64_t>(n8) + 255LL) / 256LL;
        if (blocks > kFbcMaxBlocks) blocks = kFbcMaxBlocks;
        fbc_delta_l1_vec8_kernel<<<static_cast<uint32_t>(blocks), 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(after_b0_bf16),
            static_cast<const __nv_bfloat16*>(before_b0_bf16),
            static_cast<const __nv_bfloat16*>(prev_delta_bf16),
            sums2_dev_f32, slot, n8);
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        if (blocks > 1) {
            fbc_delta_l1_reduce_kernel<<<1, 32, 0, stream>>>(slot, static_cast<int32_t>(blocks), sums2_dev_f32);
            return cudaGetLastError();
        }
        return e;
    }
    int64_t blocks = (static_cast<int64_t>(n) + 255LL) / 256LL;
    if (blocks > kFbcMaxBlocks) blocks = kFbcMaxBlocks;
    fbc_delta_l1_kernel<<<static_cast<uint32_t>(blocks), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(after_b0_bf16),
        static_cast<const __nv_bfloat16*>(before_b0_bf16),
        static_cast<const __nv_bfloat16*>(prev_delta_bf16),
        sums2_dev_f32, slot, n);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    if (blocks > 1) {
        fbc_delta_l1_reduce_kernel<<<1, 32, 0, stream>>>(slot, static_cast<int32_t>(blocks), sums2_dev_f32);
        return cudaGetLastError();
    }
    return e;
}

FDIT_API cudaError_t fdit_transpose_2d_bf16(const void* in_bf16, void* out_bf16, int32_t rows, int32_t cols, cudaStream_t stream) {
    if (!in_bf16 || !out_bf16 || rows <= 0 || cols <= 0 || in_bf16 == out_bf16) return cudaErrorInvalidValue;
    if (flux3_ops_use_legacy()) {
        int64_t total = static_cast<int64_t>(rows) * cols;
        transpose_2d_bf16_kernel<<<static_cast<uint32_t>((total + 255) / 256), 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(in_bf16), static_cast<__nv_bfloat16*>(out_bf16), rows, cols);
    } else {
        const dim3 grid(static_cast<uint32_t>((cols + 31) / 32), static_cast<uint32_t>((rows + 31) / 32));
        transpose_2d_bf16_sol_kernel<<<grid, dim3(32, 8), 0, stream>>>(
            static_cast<const uint16_t*>(in_bf16), static_cast<uint16_t*>(out_bf16), rows, cols);
    }
    return cudaGetLastError();
}

/* ---- Phase J-5: fused GPU Euler denoising step (no PCIe round-trips) ---- */
__global__ void euler_step_vec8_kernel(float* __restrict__ x_f32,
                                       const __nv_bfloat16* __restrict__ vel,
                                       __nv_bfloat16* __restrict__ x_next,
                                       float dt, int64_t n_groups) {
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t g = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         g < n_groups; g += stride) {
        float4 xa = reinterpret_cast<float4*>(x_f32)[g * 2];
        float4 xb = reinterpret_cast<float4*>(x_f32)[(g * 2) + 1];
        uint4 vb = reinterpret_cast<const uint4*>(vel)[g];
        const __nv_bfloat16* v = reinterpret_cast<const __nv_bfloat16*>(&vb);
        float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        __nv_bfloat16 on[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            xv[k] += dt * __bfloat162float(v[k]);
            on[k] = __float2bfloat16_rn(xv[k]);
        }
        reinterpret_cast<float4*>(x_f32)[g * 2] = make_float4(xv[0], xv[1], xv[2], xv[3]);
        reinterpret_cast<float4*>(x_f32)[(g * 2) + 1] = make_float4(xv[4], xv[5], xv[6], xv[7]);
        if (x_next != nullptr) {
            uint4 ov;
            memcpy(&ov, on, sizeof(ov));
            reinterpret_cast<uint4*>(x_next)[g] = ov;
        }
    }
}

__global__ void euler_step_vec4_kernel(float* __restrict__ x_f32,
                                       const __nv_bfloat16* __restrict__ vel,
                                       __nv_bfloat16* __restrict__ x_next,
                                       float dt, int64_t n_groups) {
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t g = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         g < n_groups; g += stride) {
        float4 xa = reinterpret_cast<float4*>(x_f32)[g];
        uint2 vb = reinterpret_cast<const uint2*>(vel)[g];
        const __nv_bfloat16* v = reinterpret_cast<const __nv_bfloat16*>(&vb);
        float xv[4] = {xa.x, xa.y, xa.z, xa.w};
        __nv_bfloat16 on[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            xv[k] += dt * __bfloat162float(v[k]);
            on[k] = __float2bfloat16_rn(xv[k]);
        }
        reinterpret_cast<float4*>(x_f32)[g] = make_float4(xv[0], xv[1], xv[2], xv[3]);
        if (x_next != nullptr) {
            uint2 ov;
            memcpy(&ov, on, sizeof(ov));
            reinterpret_cast<uint2*>(x_next)[g] = ov;
        }
    }
}

__global__ void euler_step_scalar_kernel(float* __restrict__ x_f32,
                                         const __nv_bfloat16* __restrict__ vel,
                                         __nv_bfloat16* __restrict__ x_next,
                                         float dt, int64_t n) {
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        float xv = x_f32[i] + dt * __bfloat162float(vel[i]);
        x_f32[i] = xv;
        if (x_next != nullptr) x_next[i] = __float2bfloat16_rn(xv);
    }
}

FDIT_API int fdit_euler_step_f32_bf16(float* x_f32, const void* vel_bf16,
                                      void* x_next_bf16, float dt,
                                      int64_t n, cudaStream_t stream) {
    if (x_f32 == nullptr || vel_bf16 == nullptr || n < 0 || !isfinite(dt)) return -1;
    if (n == 0) return 0;
    const __nv_bfloat16* vel = static_cast<const __nv_bfloat16*>(vel_bf16);
    __nv_bfloat16* x_next = static_cast<__nv_bfloat16*>(x_next_bf16);
    uintptr_t ax = reinterpret_cast<uintptr_t>(x_f32);
    uintptr_t av = reinterpret_cast<uintptr_t>(vel);
    uintptr_t an = reinterpret_cast<uintptr_t>(x_next);
    if (((ax & 3u) != 0u) || ((av & 1u) != 0u) || (an != 0u && (an & 1u) != 0u)) {
        return static_cast<int>(cudaErrorMisalignedAddress);
    }
    bool al8 = ((ax & 31u) == 0u) && ((av & 15u) == 0u) && (an == 0u || (an & 15u) == 0u);
    bool al4 = ((ax & 15u) == 0u) && ((av & 7u) == 0u) && (an == 0u || (an & 7u) == 0u);
    int64_t grid;
    if ((n % 8) == 0 && al8) {
        int64_t groups = n >> 3;
        grid = (groups + 255) / 256; if (grid > 65535) grid = 65535;
        euler_step_vec8_kernel<<<static_cast<uint32_t>(grid), 256, 0, stream>>>(x_f32, vel, x_next, dt, groups);
    } else if ((n % 4) == 0 && al4) {
        int64_t groups = n >> 2;
        grid = (groups + 255) / 256; if (grid > 65535) grid = 65535;
        euler_step_vec4_kernel<<<static_cast<uint32_t>(grid), 256, 0, stream>>>(x_f32, vel, x_next, dt, groups);
    } else {
        grid = (n + 255) / 256; if (grid > 65535) grid = 65535;
        euler_step_scalar_kernel<<<static_cast<uint32_t>(grid), 256, 0, stream>>>(x_f32, vel, x_next, dt, n);
    }
    return static_cast<int>(cudaGetLastError());
}

__global__ void euler_step_masked_kernel(
    float* __restrict__ x_f32,
    const __nv_bfloat16* __restrict__ vel,
    const __nv_bfloat16* __restrict__ vel_detail,
    const float* __restrict__ detail_mask,
    const __nv_bfloat16* __restrict__ x_src,
    const __nv_bfloat16* __restrict__ noise,
    const float* __restrict__ diff_mask,
    __nv_bfloat16* __restrict__ x_next,
    float dt,
    float next_sigma,
    int64_t total,
    int32_t hw)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const float w_src = 1.0f - next_sigma;
    /* [FM-36] Soft fractional activation for DiffDiffusion on few-step schedules (e.g. T=4):
     *   dt = next_sigma - cur_sigma <= 0  =>  step_span = -dt = cur_sigma - next_sigma.
     *   - m <= 0 or next_sigma >= m : 0-ULP locked noisy source x_ref.
     *   - m >= cur_sigma            : full Euler step x_edit = x + dt * v.
     *   - next_sigma < m < cur_sigma: smooth linear blend active = (m - next_sigma) / step_span
     *     (e.g. m=0.01 on final step 0.48->0.0 gets active=2.1% instead of a hard 100% dt=-0.48 cliff!). */
    const float step_span = fmaxf(-dt, 0.0f);
    const float cur_sigma = next_sigma + step_span;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride) {
        const int32_t p = static_cast<int32_t>(i % hw);
        float active = 1.0f;
        if (diff_mask != nullptr && x_src != nullptr) {
            const float m = diff_mask[p];
            if (!isfinite(m) || m <= 0.0f || next_sigma >= m) {
                const float xs = __bfloat162float(x_src[i]);
                const float ns = (noise != nullptr && next_sigma > 0.0f) ? __bfloat162float(noise[i]) : 0.0f;
                const float xv_lock = fmaf(next_sigma, ns, w_src * xs);
                x_f32[i] = xv_lock;
                if (x_next != nullptr) x_next[i] = __float2bfloat16_rn(xv_lock);
                continue;
            }
            if (m < cur_sigma && step_span > 1e-6f) {
                active = fminf(fmaxf((m - next_sigma) / step_span, 0.0f), 1.0f);
            }
        }
        float v = __bfloat162float(vel[i]);
        if (vel_detail != nullptr && detail_mask != nullptr) {
            float dm = fminf(fmaxf(detail_mask[p], 0.0f), 1.0f);
            float vd = __bfloat162float(vel_detail[i]);
            v = fmaf(dm, vd - v, v);
        }
        float xv = fmaf(dt, v, x_f32[i]);
        if (active < 1.0f) {
            const float xs = __bfloat162float(x_src[i]);
            const float ns = (noise != nullptr && next_sigma > 0.0f) ? __bfloat162float(noise[i]) : 0.0f;
            const float x_ref = fmaf(next_sigma, ns, w_src * xs);
            xv = fmaf(active, xv - x_ref, x_ref);
        }
        x_f32[i] = xv;
        if (x_next != nullptr) x_next[i] = __float2bfloat16_rn(xv);
    }
}

FDIT_API int fdit_euler_step_masked_f32_bf16(
    float* x_f32,
    const void* vel_bf16,
    const void* vel_detail_bf16,
    const float* detail_mask_f32,
    const void* x_src_bf16,
    const void* noise_bf16,
    const float* diff_mask_f32,
    void* x_next_bf16,
    float dt,
    float next_sigma,
    int32_t channels,
    int32_t hw,
    cudaStream_t stream)
{
    if (!x_f32 || !vel_bf16 || channels <= 0 || hw <= 0 || !std::isfinite(dt) || !std::isfinite(next_sigma))
        return -1;
    if ((diff_mask_f32 != nullptr && x_src_bf16 == nullptr) ||
        ((vel_detail_bf16 != nullptr) != (detail_mask_f32 != nullptr)))
        return -1;
    if (diff_mask_f32 == nullptr && vel_detail_bf16 == nullptr) {
        return fdit_euler_step_f32_bf16(
            x_f32, vel_bf16, x_next_bf16, dt, static_cast<int64_t>(channels) * hw, stream);
    }
    if (flux3_ops_use_legacy()) {
        const int64_t total = static_cast<int64_t>(channels) * hw;
        int64_t grid = (total + 255) / 256;
        if (grid > 65535) grid = 65535;
        euler_step_masked_kernel<<<static_cast<uint32_t>(grid), 256, 0, stream>>>(
            x_f32,
            static_cast<const __nv_bfloat16*>(vel_bf16),
            static_cast<const __nv_bfloat16*>(vel_detail_bf16),
            detail_mask_f32,
            static_cast<const __nv_bfloat16*>(x_src_bf16),
            static_cast<const __nv_bfloat16*>(noise_bf16),
            diff_mask_f32,
            static_cast<__nv_bfloat16*>(x_next_bf16),
            dt, next_sigma, total, hw);
    } else {
        const dim3 grid(static_cast<uint32_t>((hw + 255) / 256), static_cast<uint32_t>((channels + 7) / 8));
        euler_step_masked_sol_kernel<<<grid, 256, 0, stream>>>(
            x_f32,
            static_cast<const __nv_bfloat16*>(vel_bf16),
            static_cast<const __nv_bfloat16*>(vel_detail_bf16),
            detail_mask_f32,
            static_cast<const __nv_bfloat16*>(x_src_bf16),
            static_cast<const __nv_bfloat16*>(noise_bf16),
            diff_mask_f32,
            static_cast<__nv_bfloat16*>(x_next_bf16),
            dt, next_sigma, channels, hw);
    }
    return static_cast<int>(cudaGetLastError());
}

} /* extern "C" */
