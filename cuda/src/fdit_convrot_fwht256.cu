/*
 * Ferrite-DiT Phase B — Register-Only Warp-Shuffle Regular Hadamard (FWHT-256)
 * & Fused AdaLN / SwiGLU -> ConvRot -> Rowwise INT8 Quantization Kernels.
 *
 * Dual-arch portable: sm_86 (RTX 3060 8/12GB) + sm_120 (RTX 5060 Ti 16GB),
 * zero POSIX headers, MSVC/clang-cl (Windows .dll) & GCC/Clang (Linux .so) clean.
 *
 * Algebraic identity for 4-point Regular Hadamard H_4 = [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]]:
 *   y_q = (x_0 + x_1 + x_2 + x_3) - 2 * x_{3 - q} = sum(x) - 2 * x_{q ^ 3}
 * Because (3 - q) == (q ^ 3) for all q in {0, 1, 2, 3}, every cross-lane radix-4 stage
 * executes in ONLY 2 __shfl_xor_sync + 2 FADD + 1 FMA with 0 bytes of shared memory!
 */
#include "ferrite_dit_api.h"

#include <atomic>
#include <cuda_bf16.h>
#include <cstdlib>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

namespace {

constexpr int kGroupSize = 256;
constexpr int kMaxWarpsPerBlock = 16;  /* 512 threads max; handles K up to 4096 w/ 1 pass, loops for 9216+ */

static __device__ __forceinline__ void fwht256_regular_warp(float v[8]) {
    /* Stage 0: stride 1 (bits b1, b0 in-register) — 0 shuffles */
    {
        float s0 = (v[0] + v[3]) + (v[1] + v[2]);
        float t0 = fmaf(-2.0f, v[3], s0);
        float t1 = fmaf(-2.0f, v[2], s0);
        float t2 = fmaf(-2.0f, v[1], s0);
        float t3 = fmaf(-2.0f, v[0], s0);
        v[0] = t0; v[1] = t1; v[2] = t2; v[3] = t3;

        float s1 = (v[4] + v[7]) + (v[5] + v[6]);
        float u0 = fmaf(-2.0f, v[7], s1);
        float u1 = fmaf(-2.0f, v[6], s1);
        float u2 = fmaf(-2.0f, v[5], s1);
        float u3 = fmaf(-2.0f, v[4], s1);
        v[4] = u0; v[5] = u1; v[6] = u2; v[7] = u3;
    }

    /* Stage 1: stride 4 (bit b2 in-reg k vs k+4, bit b3 across lane^1) — 1 shuffle/elem */
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float a = v[k];
        float b = v[k + 4];
        float b_opp = __shfl_xor_sync(0xffffffffu, b, 1);
        float a_opp = __shfl_xor_sync(0xffffffffu, a, 1);
        float s = (a + b) + (a_opp + b_opp);
        v[k]     = fmaf(-2.0f, b_opp, s);
        v[k + 4] = fmaf(-2.0f, a_opp, s);
    }

    /* Stage 2: stride 16 (lane bits 2,1 -> masks 4,2; q^3 -> mask 6) — 2 shuffles/elem */
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float x = v[r];
        float xf = __shfl_xor_sync(0xffffffffu, x, 6);
        float s = x + xf;
        s += __shfl_xor_sync(0xffffffffu, s, 2);
        v[r] = fmaf(-2.0f, xf, s);
    }

    /* Stage 3: stride 64 (lane bits 4,3 -> masks 16,8; q^3 -> mask 24) + norm 1/16 */
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float x = v[r];
        float xf = __shfl_xor_sync(0xffffffffu, x, 24);
        float s = x + xf;
        s += __shfl_xor_sync(0xffffffffu, s, 8);
        v[r] = fmaf(-2.0f, xf, s) * 0.0625f;
    }
}

static __device__ __forceinline__ float warp_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

static __device__ __forceinline__ float warp_reduce_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

static __device__ __forceinline__ void load_bf16x8(const __nv_bfloat16* ptr, float out[8]) {
    uint4 raw = *reinterpret_cast<const uint4*>(ptr);
    __nv_bfloat162 h0, h1, h2, h3;
    memcpy(&h0, &raw.x, sizeof(h0));
    memcpy(&h1, &raw.y, sizeof(h1));
    memcpy(&h2, &raw.z, sizeof(h2));
    memcpy(&h3, &raw.w, sizeof(h3));
    float2 f0 = __bfloat1622float2(h0);
    float2 f1 = __bfloat1622float2(h1);
    float2 f2 = __bfloat1622float2(h2);
    float2 f3 = __bfloat1622float2(h3);
    out[0] = f0.x; out[1] = f0.y;
    out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y;
    out[6] = f3.x; out[7] = f3.y;
}

static __device__ __forceinline__ int8_t quant_i8_round(float v, float inv_scale) {
    float s = v * inv_scale;
    if (!isfinite(s)) return 0; /* #263 P1-2: never map NaN/Inf silently to -127 */
    s = rintf(s);
    s = fminf(fmaxf(s, -127.0f), 127.0f);
    return static_cast<int8_t>(static_cast<int>(s));
}

static __device__ __forceinline__ void store_i8x8(int8_t* ptr, const float v[8], float inv_scale) {
    uint32_t p0 =
        (static_cast<uint32_t>(static_cast<uint8_t>(quant_i8_round(v[0], inv_scale)))) |
        (static_cast<uint32_t>(static_cast<uint8_t>(quant_i8_round(v[1], inv_scale))) << 8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(quant_i8_round(v[2], inv_scale))) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(quant_i8_round(v[3], inv_scale))) << 24);
    uint32_t p1 =
        (static_cast<uint32_t>(static_cast<uint8_t>(quant_i8_round(v[4], inv_scale)))) |
        (static_cast<uint32_t>(static_cast<uint8_t>(quant_i8_round(v[5], inv_scale))) << 8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(quant_i8_round(v[6], inv_scale))) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(quant_i8_round(v[7], inv_scale))) << 24);
    uint2 packed;
    packed.x = p0;
    packed.y = p1;
    *reinterpret_cast<uint2*>(ptr) = packed;
}

static __device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

static __device__ __forceinline__ float block_reduce_max(float v, int warp, int lane, int n_warps, float* smem) {
    v = warp_reduce_max(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < n_warps) ? smem[lane] : 0.0f;
        w = warp_reduce_max(w);
        if (lane == 0) smem[0] = w;
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads(); /* #263 P0: close SMEM WAR race before caller may reuse smem */
    return res;
}

static __device__ __forceinline__ float block_reduce_sum(float v, int warp, int lane, int n_warps, float* smem) {
    v = warp_reduce_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < n_warps) ? smem[lane] : 0.0f;
        w = warp_reduce_sum(w);
        if (lane == 0) smem[0] = w;
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads(); /* #263 P0: close SMEM WAR race before caller may reuse smem */
    return res;
}

/* 1. Pure F32 FWHT-256: 1 warp per 256-element group (in-place safe: no __restrict__ #263 P2-1) */
__global__ void fwht256_f32_kernel(const float* x_in, float* y_out, int64_t total_groups) {
    int64_t g = (static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (g >= total_groups) return;
    int lane = threadIdx.x & 31;
    int64_t off = g * kGroupSize + lane * 8;
    float4 a = *reinterpret_cast<const float4*>(x_in + off);
    float4 b = *reinterpret_cast<const float4*>(x_in + off + 4);
    float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    fwht256_regular_warp(v);
    *reinterpret_cast<float4*>(y_out + off)     = make_float4(v[0], v[1], v[2], v[3]);
    *reinterpret_cast<float4*>(y_out + off + 4) = make_float4(v[4], v[5], v[6], v[7]);
}

/* 2. Fast single-pass ConvRot + Rowwise INT8 for K <= 4096 (FLUX.3 H=3072 = 12 warps, FLUX.2 H=4096 = 16 warps!) */
__global__ void convrot_quant_i8_1pass_kernel(
    const __nv_bfloat16* __restrict__ x,
    int8_t* __restrict__ q_out,
    float* __restrict__ scale_out,
    int32_t K)
{
    int row = blockIdx.x;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n_warps = blockDim.x >> 5;
    int col = warp * kGroupSize + lane * 8;

    float v[8];
    load_bf16x8(x + static_cast<int64_t>(row) * K + col, v);
    fwht256_regular_warp(v);

    float amax = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) amax = fmaxf(amax, fabsf(v[r]));

    __shared__ float s_red[kMaxWarpsPerBlock];
    float row_max = block_reduce_max(amax, warp, lane, n_warps, s_red);
    float scale = fmaxf(row_max * (1.0f / 127.0f), 1e-30f);
    if (threadIdx.x == 0) scale_out[row] = scale;
    store_i8x8(q_out + static_cast<int64_t>(row) * K + col, v, 1.0f / scale);
}

/* 2b. General multi-group ConvRot + Rowwise INT8 for arbitrary K % 256 == 0 (e.g. K=9216, 16384) */
__global__ void convrot_quant_i8_multi_kernel(
    const __nv_bfloat16* __restrict__ x,
    int8_t* __restrict__ q_out,
    float* __restrict__ scale_out,
    int32_t K)
{
    int row = blockIdx.x;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n_warps = blockDim.x >> 5;
    int n_groups = K / kGroupSize;
    const __nv_bfloat16* x_row = x + static_cast<int64_t>(row) * K;
    int8_t* q_row = q_out + static_cast<int64_t>(row) * K;

    extern __shared__ float s_buf[];
    float* s_red = s_buf;
    float* s_rot = s_buf + kMaxWarpsPerBlock; /* [K] floats cached in SMEM so we never run FWHT twice! */

    float amax = 0.0f;
    for (int g = warp; g < n_groups; g += n_warps) {
        int col = g * kGroupSize + lane * 8;
        float v[8];
        load_bf16x8(x_row + col, v);
        fwht256_regular_warp(v);
        #pragma unroll
        for (int r = 0; r < 8; ++r) amax = fmaxf(amax, fabsf(v[r]));
        *reinterpret_cast<float4*>(s_rot + col)     = make_float4(v[0], v[1], v[2], v[3]);
        *reinterpret_cast<float4*>(s_rot + col + 4) = make_float4(v[4], v[5], v[6], v[7]);
    }
    float row_max = block_reduce_max(amax, warp, lane, n_warps, s_red);
    float scale = fmaxf(row_max * (1.0f / 127.0f), 1e-30f);
    float inv_scale = 1.0f / scale;
    if (threadIdx.x == 0) scale_out[row] = scale;

    for (int g = warp; g < n_groups; g += n_warps) {
        int col = g * kGroupSize + lane * 8;
        float4 a = *reinterpret_cast<const float4*>(s_rot + col);
        float4 b = *reinterpret_cast<const float4*>(s_rot + col + 4);
        float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        store_i8x8(q_row + col, v, inv_scale);
    }
}

/* 3. Triple-fused AdaLN -> Regular FWHT-256 -> Rowwise INT8 (1-pass register resident, K <= 4096!) */
__global__ void adaln_convrot_quant_i8_1pass_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ mod_scale,
    const __nv_bfloat16* __restrict__ mod_shift,
    int8_t* __restrict__ q_out,
    float* __restrict__ scale_out,
    int32_t K,
    float eps)
{
    int row = blockIdx.x;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n_warps = blockDim.x >> 5;
    int col = warp * kGroupSize + lane * 8;

    float v[8], ms[8], mb[8];
    load_bf16x8(x + static_cast<int64_t>(row) * K + col, v);
    load_bf16x8(mod_scale + col, ms);
    load_bf16x8(mod_shift + col, mb);

    float l_sum = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) l_sum += v[r];

    __shared__ float s_red[kMaxWarpsPerBlock];
    float mean = block_reduce_sum(l_sum, warp, lane, n_warps, s_red) / static_cast<float>(K);

    float l_var = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float d = v[r] - mean;
        v[r] = d;
        l_var = fmaf(d, d, l_var);
    }
    float inv_std = rsqrtf(block_reduce_sum(l_var, warp, lane, n_warps, s_red) / static_cast<float>(K) + eps);

    /* AdaLN modulation: norm * (1 + scale) + shift */
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        v[r] = fmaf(v[r] * inv_std, 1.0f + ms[r], mb[r]);
    }

    fwht256_regular_warp(v);

    float amax = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) amax = fmaxf(amax, fabsf(v[r]));
    float row_max = block_reduce_max(amax, warp, lane, n_warps, s_red);
    float scale = fmaxf(row_max * (1.0f / 127.0f), 1e-30f);
    if (threadIdx.x == 0) scale_out[row] = scale;
    store_i8x8(q_out + static_cast<int64_t>(row) * K + col, v, 1.0f / scale);
}

/* 4. Triple-fused SwiGLU ([gate | up] -> silu(gate)*up) -> Regular FWHT-256 -> Rowwise INT8 */
__global__ void swiglu_convrot_quant_i8_kernel(
    const __nv_bfloat16* __restrict__ x_gu,
    int8_t* __restrict__ q_out,
    float* __restrict__ scale_out,
    int32_t K)
{
    int row = blockIdx.x;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n_warps = blockDim.x >> 5;
    int n_groups = K / kGroupSize;
    const __nv_bfloat16* gate_row = x_gu + static_cast<int64_t>(row) * (2 * static_cast<int64_t>(K));
    const __nv_bfloat16* up_row   = gate_row + K;
    int8_t* q_row = q_out + static_cast<int64_t>(row) * K;

    extern __shared__ float s_buf[];
    float* s_red = s_buf;
    float* s_rot = s_buf + kMaxWarpsPerBlock;

    float amax = 0.0f;
    for (int g = warp; g < n_groups; g += n_warps) {
        int col = g * kGroupSize + lane * 8;
        float vg[8], vu[8], v[8];
        load_bf16x8(gate_row + col, vg);
        load_bf16x8(up_row + col, vu);
        #pragma unroll
        for (int r = 0; r < 8; ++r) v[r] = silu_f32(vg[r]) * vu[r];
        fwht256_regular_warp(v);
        #pragma unroll
        for (int r = 0; r < 8; ++r) amax = fmaxf(amax, fabsf(v[r]));
        *reinterpret_cast<float4*>(s_rot + col)     = make_float4(v[0], v[1], v[2], v[3]);
        *reinterpret_cast<float4*>(s_rot + col + 4) = make_float4(v[4], v[5], v[6], v[7]);
    }

    float row_max = block_reduce_max(amax, warp, lane, n_warps, s_red);
    float scale = fmaxf(row_max * (1.0f / 127.0f), 1e-30f);
    float inv_scale = 1.0f / scale;
    if (threadIdx.x == 0) scale_out[row] = scale;

    for (int g = warp; g < n_groups; g += n_warps) {
        int col = g * kGroupSize + lane * 8;
        float4 a = *reinterpret_cast<const float4*>(s_rot + col);
        float4 b = *reinterpret_cast<const float4*>(s_rot + col + 4);
        float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        store_i8x8(q_row + col, v, inv_scale);
    }
}

/* 5. Triple-fused Concat+SwiGLU ([attn | silu(gate)*up]) -> Regular FWHT-256 -> Joint Rowwise INT8 */
__global__ void concat_swiglu_convrot_quant_i8_kernel(
    const __nv_bfloat16* __restrict__ attn,
    const __nv_bfloat16* __restrict__ mlp_gu,
    int8_t* __restrict__ q_out,
    float* __restrict__ scale_out,
    int32_t H,
    int32_t mlp_h)
{
    int row = blockIdx.x;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n_warps = blockDim.x >> 5;
    int g_attn = H / kGroupSize;
    int g_mlp  = mlp_h / kGroupSize;
    int g_tot  = g_attn + g_mlp;
    int64_t K_tot = static_cast<int64_t>(H) + static_cast<int64_t>(mlp_h);

    const __nv_bfloat16* a_row    = attn + static_cast<int64_t>(row) * H;
    const __nv_bfloat16* gate_row = mlp_gu + static_cast<int64_t>(row) * (2LL * mlp_h);
    const __nv_bfloat16* up_row   = gate_row + mlp_h;
    int8_t* q_row = q_out + static_cast<int64_t>(row) * K_tot;

    extern __shared__ float s_buf[];
    float* s_red = s_buf;
    float* s_rot = s_buf + kMaxWarpsPerBlock;

    float amax = 0.0f;
    for (int g = warp; g < g_tot; g += n_warps) {
        float v[8];
        if (g < g_attn) {
            int col = g * kGroupSize + lane * 8;
            load_bf16x8(a_row + col, v);
        } else {
            int col = (g - g_attn) * kGroupSize + lane * 8;
            float vg[8], vu[8];
            load_bf16x8(gate_row + col, vg);
            load_bf16x8(up_row + col, vu);
            #pragma unroll
            for (int r = 0; r < 8; ++r) v[r] = silu_f32(vg[r]) * vu[r];
        }
        fwht256_regular_warp(v);
        #pragma unroll
        for (int r = 0; r < 8; ++r) amax = fmaxf(amax, fabsf(v[r]));
        int dst = g * kGroupSize + lane * 8;
        *reinterpret_cast<float4*>(s_rot + dst)     = make_float4(v[0], v[1], v[2], v[3]);
        *reinterpret_cast<float4*>(s_rot + dst + 4) = make_float4(v[4], v[5], v[6], v[7]);
    }

    float row_max = block_reduce_max(amax, warp, lane, n_warps, s_red);
    float scale = fmaxf(row_max * (1.0f / 127.0f), 1e-30f);
    float inv_scale = 1.0f / scale;
    if (threadIdx.x == 0) scale_out[row] = scale;

    for (int g = warp; g < g_tot; g += n_warps) {
        int col = g * kGroupSize + lane * 8;
        float4 a = *reinterpret_cast<const float4*>(s_rot + col);
        float4 b = *reinterpret_cast<const float4*>(s_rot + col + 4);
        float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        store_i8x8(q_row + col, v, inv_scale);
    }
}

static bool aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

/* Capture-safe per-device dynamic SMEM opt-in cache (#263 P1-1). */
template <typename KernelFn>
static cudaError_t ensure_dyn_smem(KernelFn fn, size_t smem, std::atomic<int> (&cache)[16]) {
    if (smem > static_cast<size_t>(INT_MAX)) return cudaErrorInvalidValue;
    if (smem <= 49152u) return cudaSuccess;
    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess) return err;
    int req = static_cast<int>(smem);
    if (dev >= 0 && dev < 16 && cache[dev].load(std::memory_order_relaxed) >= req) {
        return cudaSuccess;
    }
    int max_optin = 0;
    err = cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    if (err != cudaSuccess) return err;
    if (req > max_optin) return cudaErrorInvalidValue;
    err = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, req);
    if (err != cudaSuccess) return err;
    if (dev >= 0 && dev < 16) {
        int prev = cache[dev].load(std::memory_order_relaxed);
        while (prev < req && !cache[dev].compare_exchange_weak(prev, req, std::memory_order_relaxed)) {}
    }
    return cudaSuccess;
}

static std::atomic<int> g_smem_multi[16];
static std::atomic<int> g_smem_swiglu[16];
static std::atomic<int> g_smem_cat_swiglu[16];

} /* namespace */

/* ======================================================================
 * Wave FD-W32k — Zero-Dynamic-SMEM Register-Resident Speed-of-Light path.
 * Up to 3 groups/warp (<= 24 FP32 registers/thread via explicit scalar
 * arrays v0[8], v1[8], v2[8] — NEVER runtime-indexed local arrays!) across
 * up to 32 warps (1024 threads/CTA): EVERY production dimension up to
 * K = 24,576 (96 groups of 256) runs 100% REGISTER-RESIDENT with only
 * 132 B static SMEM (disjoint s_red[32] + s_out), 0 B dynamic SMEM, ZERO
 * cudaFuncSetAttribute opt-in, 2-4x occupancy, ZERO SMEM round-trip for
 * s_rot, and EXACT 0-bit-diff vs the legacy dynamic-SMEM kernels.
 * Dynamic per-call rollback: FDIT_CONVROT_SOL_LEGACY=1 (getenv on EVERY
 * API call, never cached in a static bool).
 * ==================================================================== */

static bool fdit_convrot_sol_legacy() {
    const char* env = std::getenv("FDIT_CONVROT_SOL_LEGACY");
    return (env != nullptr) && (env[0] == '1');
}

/* Disjoint s_red[32] + s_out block max reduction: only 2 __syncthreads()
 * since s_out never aliases s_red[0..31] (no trailing WAR barrier needed).
 * Supports n_warps up to 32. Bit-identical tree to legacy block_reduce_max. */
static __device__ __forceinline__ float block_reduce_max_sol(
    float v, int warp, int lane, int n_warps, float* s_red, float* s_out)
{
    v = warp_reduce_max(v);
    if (lane == 0) s_red[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < n_warps) ? s_red[lane] : 0.0f;
        w = warp_reduce_max(w);
        if (lane == 0) *s_out = w;
    }
    __syncthreads();
    return *s_out;
}

/* Disjoint s_red[32] + s_out block sum reduction (AdaLN mean/var). */
static __device__ __forceinline__ float block_reduce_sum_sol(
    float v, int warp, int lane, int n_warps, float* s_red, float* s_out)
{
    v = warp_reduce_sum(v);
    if (lane == 0) s_red[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < n_warps) ? s_red[lane] : 0.0f;
        w = warp_reduce_sum(w);
        if (lane == 0) *s_out = w;
    }
    __syncthreads();
    return *s_out;
}

/* Host-side SoL dispatch rule for n_groups = K / 256 — maximizes warps/SM
 * under the 65,536 regs/SM hardware budget (measured on sm_120: kGPW=1 uses
 * 32-34 regs, kGPW=2 uses 40-47 regs, kGPW=3 uses 51-53 regs):
 *   n_groups <= 16 -> kGPW=1, n_warps = n_groups        (1..16 warps, 3-4 CTAs/SM)
 *   n_groups <= 40 -> kGPW=2, n_warps = (n + 1) / 2     (9..20 warps, 2-3 CTAs/SM)
 *   n_groups <= 48 -> kGPW=3, n_warps = (n + 2) / 3     (14..16 warps, 2 CTAs/SM)
 *   n_groups <= 64 -> kGPW=2, n_warps = (n + 1) / 2     (25..32 warps, 1 CTA/SM)
 *   n_groups <= 96 -> kGPW=3, n_warps = (n + 2) / 3     (22..32 warps, 1 CTA/SM) */
static int sol_kgpw(int n_groups) {
    if (n_groups <= 16) return 1;
    if (n_groups <= 40) return 2;
    if (n_groups <= 48) return 3;
    if (n_groups <= 64) return 2;
    return 3;
}
static int sol_n_warps(int n_groups, int kgpw) {
    if (kgpw <= 1) return n_groups;
    if (kgpw == 2) return (n_groups + 1) / 2;
    return (n_groups + 2) / 3;
}

/* SoL-1: register-resident ConvRot + Rowwise INT8 for ALL K <= 24,576. */
template <int kGPW>
static __global__ void convrot_quant_i8_reg_sol_kernel(
    const __nv_bfloat16* __restrict__ x,
    int8_t* __restrict__ q_out,
    float* __restrict__ scale_out,
    int32_t K)
{
    const int row      = blockIdx.x;
    const int warp     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int n_warps  = blockDim.x >> 5;
    const int n_groups = K / kGroupSize;
    const __nv_bfloat16* x_row = x + static_cast<int64_t>(row) * K;
    int8_t* q_row = q_out + static_cast<int64_t>(row) * K;

    float v0[8];
    [[maybe_unused]] float v1[8];
    [[maybe_unused]] float v2[8];

    float amax = 0.0f;
    {
        const int col = warp * kGroupSize + lane * 8; /* g0 = warp < n_groups always */
        load_bf16x8(x_row + col, v0);
        fwht256_regular_warp(v0);
        #pragma unroll
        for (int r = 0; r < 8; ++r) amax = fmaxf(amax, fabsf(v0[r]));
    }
    if constexpr (kGPW >= 2) {
        const int g1 = warp + n_warps;
        if (g1 < n_groups) {
            const int col = g1 * kGroupSize + lane * 8;
            load_bf16x8(x_row + col, v1);
            fwht256_regular_warp(v1);
            #pragma unroll
            for (int r = 0; r < 8; ++r) amax = fmaxf(amax, fabsf(v1[r]));
        }
    }
    if constexpr (kGPW >= 3) {
        const int g2 = warp + 2 * n_warps;
        if (g2 < n_groups) {
            const int col = g2 * kGroupSize + lane * 8;
            load_bf16x8(x_row + col, v2);
            fwht256_regular_warp(v2);
            #pragma unroll
            for (int r = 0; r < 8; ++r) amax = fmaxf(amax, fabsf(v2[r]));
        }
    }

    __shared__ float s_red[32];
    __shared__ float s_out;
    const float row_max = block_reduce_max_sol(amax, warp, lane, n_warps, s_red, &s_out);
    const float scale = fmaxf(row_max * (1.0f / 127.0f), 1e-30f);
    const float inv_scale = 1.0f / scale;
    if (threadIdx.x == 0) scale_out[row] = scale;

    store_i8x8(q_row + warp * kGroupSize + lane * 8, v0, inv_scale);
    if constexpr (kGPW >= 2) {
        const int g1 = warp + n_warps;
        if (g1 < n_groups) store_i8x8(q_row + g1 * kGroupSize + lane * 8, v1, inv_scale);
    }
    if constexpr (kGPW >= 3) {
        const int g2 = warp + 2 * n_warps;
        if (g2 < n_groups) store_i8x8(q_row + g2 * kGroupSize + lane * 8, v2, inv_scale);
    }
}

/* SoL-2: register-resident SwiGLU -> ConvRot -> Rowwise INT8 for ALL K <= 24,576. */
template <int kGPW>
static __global__ void swiglu_convrot_quant_i8_reg_sol_kernel(
    const __nv_bfloat16* __restrict__ x_gu,
    int8_t* __restrict__ q_out,
    float* __restrict__ scale_out,
    int32_t K)
{
    const int row      = blockIdx.x;
    const int warp     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int n_warps  = blockDim.x >> 5;
    const int n_groups = K / kGroupSize;
    const __nv_bfloat16* gate_row = x_gu + static_cast<int64_t>(row) * (2LL * K);
    const __nv_bfloat16* up_row   = gate_row + K;
    int8_t* q_row = q_out + static_cast<int64_t>(row) * K;

    float v0[8];
    [[maybe_unused]] float v1[8];
    [[maybe_unused]] float v2[8];

    float amax = 0.0f;
    {
        const int col = warp * kGroupSize + lane * 8;
        float vg[8], vu[8];
        load_bf16x8(gate_row + col, vg);
        load_bf16x8(up_row + col, vu);
        #pragma unroll
        for (int r = 0; r < 8; ++r) v0[r] = silu_f32(vg[r]) * vu[r];
        fwht256_regular_warp(v0);
        #pragma unroll
        for (int r = 0; r < 8; ++r) amax = fmaxf(amax, fabsf(v0[r]));
    }
    if constexpr (kGPW >= 2) {
        const int g1 = warp + n_warps;
        if (g1 < n_groups) {
            const int col = g1 * kGroupSize + lane * 8;
            float vg[8], vu[8];
            load_bf16x8(gate_row + col, vg);
            load_bf16x8(up_row + col, vu);
            #pragma unroll
            for (int r = 0; r < 8; ++r) v1[r] = silu_f32(vg[r]) * vu[r];
            fwht256_regular_warp(v1);
            #pragma unroll
            for (int r = 0; r < 8; ++r) amax = fmaxf(amax, fabsf(v1[r]));
        }
    }
    if constexpr (kGPW >= 3) {
        const int g2 = warp + 2 * n_warps;
        if (g2 < n_groups) {
            const int col = g2 * kGroupSize + lane * 8;
            float vg[8], vu[8];
            load_bf16x8(gate_row + col, vg);
            load_bf16x8(up_row + col, vu);
            #pragma unroll
            for (int r = 0; r < 8; ++r) v2[r] = silu_f32(vg[r]) * vu[r];
            fwht256_regular_warp(v2);
            #pragma unroll
            for (int r = 0; r < 8; ++r) amax = fmaxf(amax, fabsf(v2[r]));
        }
    }

    __shared__ float s_red[32];
    __shared__ float s_out;
    const float row_max = block_reduce_max_sol(amax, warp, lane, n_warps, s_red, &s_out);
    const float scale = fmaxf(row_max * (1.0f / 127.0f), 1e-30f);
    const float inv_scale = 1.0f / scale;
    if (threadIdx.x == 0) scale_out[row] = scale;

    store_i8x8(q_row + warp * kGroupSize + lane * 8, v0, inv_scale);
    if constexpr (kGPW >= 2) {
        const int g1 = warp + n_warps;
        if (g1 < n_groups) store_i8x8(q_row + g1 * kGroupSize + lane * 8, v1, inv_scale);
    }
    if constexpr (kGPW >= 3) {
        const int g2 = warp + 2 * n_warps;
        if (g2 < n_groups) store_i8x8(q_row + g2 * kGroupSize + lane * 8, v2, inv_scale);
    }
}

/* Concat-group loader for the SoL concat kernel (attn passthrough | SwiGLU). */
static __device__ __forceinline__ void concat_load_group_sol(
    const __nv_bfloat16* a_row,
    const __nv_bfloat16* gate_row,
    const __nv_bfloat16* up_row,
    int g, int g_attn, int lane, float out[8])
{
    if (g < g_attn) {
        const int col = g * kGroupSize + lane * 8;
        load_bf16x8(a_row + col, out);
    } else {
        const int col = (g - g_attn) * kGroupSize + lane * 8;
        float vg[8], vu[8];
        load_bf16x8(gate_row + col, vg);
        load_bf16x8(up_row + col, vu);
        #pragma unroll
        for (int r = 0; r < 8; ++r) out[r] = silu_f32(vg[r]) * vu[r];
    }
}

/* SoL-3: register-resident Concat+SwiGLU -> ConvRot -> Joint Rowwise INT8. */
template <int kGPW>
static __global__ void concat_swiglu_convrot_quant_i8_reg_sol_kernel(
    const __nv_bfloat16* __restrict__ attn,
    const __nv_bfloat16* __restrict__ mlp_gu,
    int8_t* __restrict__ q_out,
    float* __restrict__ scale_out,
    int32_t H,
    int32_t mlp_h)
{
    const int row     = blockIdx.x;
    const int warp    = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;
    const int g_attn  = H / kGroupSize;
    const int g_mlp   = mlp_h / kGroupSize;
    const int g_tot   = g_attn + g_mlp;
    const int64_t K_tot = static_cast<int64_t>(H) + static_cast<int64_t>(mlp_h);

    const __nv_bfloat16* a_row    = attn + static_cast<int64_t>(row) * H;
    const __nv_bfloat16* gate_row = mlp_gu + static_cast<int64_t>(row) * (2LL * mlp_h);
    const __nv_bfloat16* up_row   = gate_row + mlp_h;
    int8_t* q_row = q_out + static_cast<int64_t>(row) * K_tot;

    float v0[8];
    [[maybe_unused]] float v1[8];
    [[maybe_unused]] float v2[8];

    float amax = 0.0f;
    {
        const int g0 = warp; /* always < g_tot since n_warps <= g_tot */
        concat_load_group_sol(a_row, gate_row, up_row, g0, g_attn, lane, v0);
        fwht256_regular_warp(v0);
        #pragma unroll
        for (int r = 0; r < 8; ++r) amax = fmaxf(amax, fabsf(v0[r]));
    }
    if constexpr (kGPW >= 2) {
        const int g1 = warp + n_warps;
        if (g1 < g_tot) {
            concat_load_group_sol(a_row, gate_row, up_row, g1, g_attn, lane, v1);
            fwht256_regular_warp(v1);
            #pragma unroll
            for (int r = 0; r < 8; ++r) amax = fmaxf(amax, fabsf(v1[r]));
        }
    }
    if constexpr (kGPW >= 3) {
        const int g2 = warp + 2 * n_warps;
        if (g2 < g_tot) {
            concat_load_group_sol(a_row, gate_row, up_row, g2, g_attn, lane, v2);
            fwht256_regular_warp(v2);
            #pragma unroll
            for (int r = 0; r < 8; ++r) amax = fmaxf(amax, fabsf(v2[r]));
        }
    }

    __shared__ float s_red[32];
    __shared__ float s_out;
    const float row_max = block_reduce_max_sol(amax, warp, lane, n_warps, s_red, &s_out);
    const float scale = fmaxf(row_max * (1.0f / 127.0f), 1e-30f);
    const float inv_scale = 1.0f / scale;
    if (threadIdx.x == 0) scale_out[row] = scale;

    store_i8x8(q_row + warp * kGroupSize + lane * 8, v0, inv_scale);
    if constexpr (kGPW >= 2) {
        const int g1 = warp + n_warps;
        if (g1 < g_tot) store_i8x8(q_row + g1 * kGroupSize + lane * 8, v1, inv_scale);
    }
    if constexpr (kGPW >= 3) {
        const int g2 = warp + 2 * n_warps;
        if (g2 < g_tot) store_i8x8(q_row + g2 * kGroupSize + lane * 8, v2, inv_scale);
    }
}

/* SoL-4: register-resident AdaLN -> ConvRot -> Rowwise INT8 (K <= 8192 by
 * construction; disjoint s_red_sum/s_red_var/s_red_max[32] + 3 scalar
 * broadcast slots => zero trailing WAR barriers, EXACT 0-bit-diff). */
static __global__ void adaln_convrot_quant_i8_sol_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ mod_scale,
    const __nv_bfloat16* __restrict__ mod_shift,
    int8_t* __restrict__ q_out,
    float* __restrict__ scale_out,
    int32_t K,
    float eps)
{
    const int row   = blockIdx.x;
    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;
    const int col   = warp * kGroupSize + lane * 8;

    float v[8], ms[8], mb[8];
    load_bf16x8(x + static_cast<int64_t>(row) * K + col, v);
    load_bf16x8(mod_scale + col, ms);
    load_bf16x8(mod_shift + col, mb);

    float l_sum = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) l_sum += v[r];

    __shared__ float s_red_sum[32];
    __shared__ float s_out_sum;
    __shared__ float s_red_var[32];
    __shared__ float s_out_var;
    __shared__ float s_red_max[32];
    __shared__ float s_out_max;

    const float mean = block_reduce_sum_sol(l_sum, warp, lane, n_warps, s_red_sum, &s_out_sum)
                     / static_cast<float>(K);

    float l_var = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float d = v[r] - mean;
        v[r] = d;
        l_var = fmaf(d, d, l_var);
    }
    const float inv_std = rsqrtf(block_reduce_sum_sol(l_var, warp, lane, n_warps, s_red_var, &s_out_var)
                                 / static_cast<float>(K) + eps);

    /* AdaLN modulation: norm * (1 + scale) + shift */
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        v[r] = fmaf(v[r] * inv_std, 1.0f + ms[r], mb[r]);
    }

    fwht256_regular_warp(v);

    float amax = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) amax = fmaxf(amax, fabsf(v[r]));
    const float row_max = block_reduce_max_sol(amax, warp, lane, n_warps, s_red_max, &s_out_max);
    const float scale = fmaxf(row_max * (1.0f / 127.0f), 1e-30f);
    if (threadIdx.x == 0) scale_out[row] = scale;
    store_i8x8(q_out + static_cast<int64_t>(row) * K + col, v, 1.0f / scale);
}

extern "C" {

FDIT_API cudaError_t fdit_fwht256_f32(
    const float* x_in, float* y_out, int32_t M, int32_t K, cudaStream_t stream)
{
    if (!x_in || !y_out || M <= 0 || K <= 0 || (K % kGroupSize) != 0) return cudaErrorInvalidValue;
    if (!aligned16(x_in) || !aligned16(y_out)) return cudaErrorMisalignedAddress;
    int64_t total_groups = static_cast<int64_t>(M) * (K / kGroupSize);
    constexpr int warps_per_blk = 8;
    int64_t grid = (total_groups + warps_per_blk - 1) / warps_per_blk;
    if (grid > 0x7fffffffLL) return cudaErrorInvalidValue;
    fwht256_f32_kernel<<<static_cast<uint32_t>(grid), warps_per_blk * 32, 0, stream>>>(x_in, y_out, total_groups);
    return cudaGetLastError();
}

FDIT_API cudaError_t fdit_convrot_quant_i8_bf16(
    const void* x_bf16, int8_t* q_out, float* scale_out, int32_t M, int32_t K, cudaStream_t stream)
{
    if (!x_bf16 || !q_out || !scale_out || M <= 0 || K <= 0 || (K % kGroupSize) != 0)
        return cudaErrorInvalidValue;
    if (!aligned16(x_bf16) || ((reinterpret_cast<uintptr_t>(q_out) & 7u) != 0u))
        return cudaErrorMisalignedAddress;
    int n_groups = K / kGroupSize;
    if (!fdit_convrot_sol_legacy() && n_groups <= 96) {
        const int kgpw = sol_kgpw(n_groups);
        const uint32_t thr = static_cast<uint32_t>(sol_n_warps(n_groups, kgpw)) * 32u;
        if (kgpw == 1) {
            convrot_quant_i8_reg_sol_kernel<1><<<static_cast<uint32_t>(M), thr, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(x_bf16), q_out, scale_out, K);
        } else if (kgpw == 2) {
            convrot_quant_i8_reg_sol_kernel<2><<<static_cast<uint32_t>(M), thr, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(x_bf16), q_out, scale_out, K);
        } else {
            convrot_quant_i8_reg_sol_kernel<3><<<static_cast<uint32_t>(M), thr, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(x_bf16), q_out, scale_out, K);
        }
        return cudaGetLastError();
    }
    if (n_groups <= kMaxWarpsPerBlock) {
        convrot_quant_i8_1pass_kernel<<<static_cast<uint32_t>(M), n_groups * 32, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x_bf16), q_out, scale_out, K);
    } else {
        size_t smem = (static_cast<size_t>(kMaxWarpsPerBlock) + static_cast<size_t>(K)) * sizeof(float);
        cudaError_t err = ensure_dyn_smem(convrot_quant_i8_multi_kernel, smem, g_smem_multi);
        if (err != cudaSuccess) return err;
        convrot_quant_i8_multi_kernel<<<static_cast<uint32_t>(M), kMaxWarpsPerBlock * 32, smem, stream>>>(
            static_cast<const __nv_bfloat16*>(x_bf16), q_out, scale_out, K);
    }
    return cudaGetLastError();
}

FDIT_API cudaError_t fdit_adaln_convrot_quant_i8_bf16(
    const void* x_bf16, const void* mod_scale_bf16, const void* mod_shift_bf16,
    int8_t* q_out, float* scale_out, int32_t M, int32_t K, float eps, cudaStream_t stream)
{
    if (!x_bf16 || !mod_scale_bf16 || !mod_shift_bf16 || !q_out || !scale_out)
        return cudaErrorInvalidValue;
    if (M <= 0 || K <= 0 || (K % kGroupSize) != 0 || !(eps > 0.0f) || !isfinite(eps))
        return cudaErrorInvalidValue;
    if (!aligned16(x_bf16) || !aligned16(mod_scale_bf16) || !aligned16(mod_shift_bf16) ||
        ((reinterpret_cast<uintptr_t>(q_out) & 7u) != 0u))
        return cudaErrorMisalignedAddress;
    int n_groups = K / kGroupSize;
    if (n_groups > kMaxWarpsPerBlock) return cudaErrorInvalidValue;
    if (!fdit_convrot_sol_legacy()) {
        adaln_convrot_quant_i8_sol_kernel<<<static_cast<uint32_t>(M), n_groups * 32, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x_bf16),
            static_cast<const __nv_bfloat16*>(mod_scale_bf16),
            static_cast<const __nv_bfloat16*>(mod_shift_bf16),
            q_out, scale_out, K, eps);
        return cudaGetLastError();
    }
    adaln_convrot_quant_i8_1pass_kernel<<<static_cast<uint32_t>(M), n_groups * 32, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x_bf16),
        static_cast<const __nv_bfloat16*>(mod_scale_bf16),
        static_cast<const __nv_bfloat16*>(mod_shift_bf16),
        q_out, scale_out, K, eps);
    return cudaGetLastError();
}

FDIT_API cudaError_t fdit_swiglu_convrot_quant_i8_bf16(
    const void* x_gate_up_bf16, int8_t* q_out, float* scale_out, int32_t M, int32_t K, cudaStream_t stream)
{
    if (!x_gate_up_bf16 || !q_out || !scale_out || M <= 0 || K <= 0 || (K % kGroupSize) != 0)
        return cudaErrorInvalidValue;
    if (!aligned16(x_gate_up_bf16) || ((reinterpret_cast<uintptr_t>(q_out) & 7u) != 0u))
        return cudaErrorMisalignedAddress;
    int n_groups = K / kGroupSize;
    if (!fdit_convrot_sol_legacy() && n_groups <= 96) {
        const int kgpw = sol_kgpw(n_groups);
        const uint32_t thr = static_cast<uint32_t>(sol_n_warps(n_groups, kgpw)) * 32u;
        if (kgpw == 1) {
            swiglu_convrot_quant_i8_reg_sol_kernel<1><<<static_cast<uint32_t>(M), thr, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(x_gate_up_bf16), q_out, scale_out, K);
        } else if (kgpw == 2) {
            swiglu_convrot_quant_i8_reg_sol_kernel<2><<<static_cast<uint32_t>(M), thr, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(x_gate_up_bf16), q_out, scale_out, K);
        } else {
            swiglu_convrot_quant_i8_reg_sol_kernel<3><<<static_cast<uint32_t>(M), thr, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(x_gate_up_bf16), q_out, scale_out, K);
        }
        return cudaGetLastError();
    }
    size_t smem = (static_cast<size_t>(kMaxWarpsPerBlock) + static_cast<size_t>(K)) * sizeof(float);
    cudaError_t err = ensure_dyn_smem(swiglu_convrot_quant_i8_kernel, smem, g_smem_swiglu);
    if (err != cudaSuccess) return err;
    int n_warps = (K / kGroupSize < kMaxWarpsPerBlock) ? (K / kGroupSize) : kMaxWarpsPerBlock;
    swiglu_convrot_quant_i8_kernel<<<static_cast<uint32_t>(M), n_warps * 32, smem, stream>>>(
        static_cast<const __nv_bfloat16*>(x_gate_up_bf16), q_out, scale_out, K);
    return cudaGetLastError();
}

FDIT_API cudaError_t fdit_concat_swiglu_convrot_quant_i8_bf16(
    const void* attn_bf16, const void* mlp_gu_bf16,
    int8_t* q_out, float* scale_out,
    int32_t M, int32_t H, int32_t mlp_h, cudaStream_t stream)
{
    if (!attn_bf16 || !mlp_gu_bf16 || !q_out || !scale_out)
        return cudaErrorInvalidValue;
    if (attn_bf16 == q_out || mlp_gu_bf16 == q_out)
        return cudaErrorInvalidValue;
    if (M <= 0 || H <= 0 || mlp_h <= 0 || (H % kGroupSize) != 0 || (mlp_h % kGroupSize) != 0)
        return cudaErrorInvalidValue;
    if (!aligned16(attn_bf16) || !aligned16(mlp_gu_bf16) || ((reinterpret_cast<uintptr_t>(q_out) & 7u) != 0u))
        return cudaErrorMisalignedAddress;
    uint64_t k_tot = static_cast<uint64_t>(H) + static_cast<uint64_t>(mlp_h);
    if (k_tot > (1ULL << 20)) return cudaErrorInvalidValue;
    int g_tot = static_cast<int>(k_tot / kGroupSize);
    if (!fdit_convrot_sol_legacy() && g_tot <= 96) {
        const int kgpw = sol_kgpw(g_tot);
        const uint32_t thr = static_cast<uint32_t>(sol_n_warps(g_tot, kgpw)) * 32u;
        if (kgpw == 1) {
            concat_swiglu_convrot_quant_i8_reg_sol_kernel<1><<<static_cast<uint32_t>(M), thr, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(attn_bf16),
                static_cast<const __nv_bfloat16*>(mlp_gu_bf16),
                q_out, scale_out, H, mlp_h);
        } else if (kgpw == 2) {
            concat_swiglu_convrot_quant_i8_reg_sol_kernel<2><<<static_cast<uint32_t>(M), thr, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(attn_bf16),
                static_cast<const __nv_bfloat16*>(mlp_gu_bf16),
                q_out, scale_out, H, mlp_h);
        } else {
            concat_swiglu_convrot_quant_i8_reg_sol_kernel<3><<<static_cast<uint32_t>(M), thr, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(attn_bf16),
                static_cast<const __nv_bfloat16*>(mlp_gu_bf16),
                q_out, scale_out, H, mlp_h);
        }
        return cudaGetLastError();
    }
    size_t smem = (static_cast<size_t>(kMaxWarpsPerBlock) + static_cast<size_t>(k_tot)) * sizeof(float);
    cudaError_t err = ensure_dyn_smem(concat_swiglu_convrot_quant_i8_kernel, smem, g_smem_cat_swiglu);
    if (err != cudaSuccess) return err;
    int n_warps = (g_tot < kMaxWarpsPerBlock) ? g_tot : kMaxWarpsPerBlock;
    concat_swiglu_convrot_quant_i8_kernel<<<static_cast<uint32_t>(M), n_warps * 32, smem, stream>>>(
        static_cast<const __nv_bfloat16*>(attn_bf16),
        static_cast<const __nv_bfloat16*>(mlp_gu_bf16),
        q_out, scale_out, H, mlp_h);
    return cudaGetLastError();
}

} /* extern "C" */
