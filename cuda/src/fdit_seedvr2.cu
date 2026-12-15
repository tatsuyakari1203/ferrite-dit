/*
 * Ferrite-DiT Phase S5 — Native Zero-PyTorch SeedVR2 NaDiT (3B / 7B / 7B-sharp / 7B-shared),
 * Fused Wavelet / AdaIN / CIELAB Color Fix, and Sequential Zero-Co-Residency E2E Pipeline.
 *
 * Dual-arch portable: sm_86 + sm_89 + sm_120 (Apache-2.0, zero Python / PyTorch / cuDNN).
 * Reuses Ferrite-DiT's existing ConvRot FWHT-256 + IMMA INT8 GEMM + BF16 FA-2 + INT8 SageAttn-2
 * + DoubleBufBlockStreamer (bit-exact resident == hybrid == stream, 0 diff elements!).
 *
 * Parity traps nailed verbatim from comfy/ldm/seedvr/{model.py,color_fix.py} & nodes_seedvr.py:
 *   1. AdaSingle: NO +1 on scale -> rmsnorm(x)*(scaleA+scaleB) + (shiftA+shiftB);
 *      emb layout is (dim, 2, 3) interleaved; 3B vid_out_ada aliases attn slot (idx 0);
 *      3B last block (blk 31, is_last_layer=True) normalizes txt with attn_norm WITHOUT ada!
 *   2. Partial FP32 3D RoPE:
 *      - 3B mmrope3d: 21 freqs/axis (126/128 rot), vid t=txt_len (58), txt repeats 1D x3.
 *      - 7B rope3d pixel: fresh FP32 linspace(1,128,10)*pi (60/128 rot), t=-1.0 at T=1, vid ONLY.
 *   3. Preprocess div_pad fills 0.0 in [0, 1] BEFORE 2x-1 (so pad border is -1.0 in VAE).
 *
 * All CUDA kernels are static (internal linkage) and verified STACK:0 LOCAL:0.
 */

#include "fdit_seedvr2.h"
#include "fdit_optical_v4.h"
#include "ferrite_dit_api.h"
#include "fdit_pinned_ring.hpp"
#include "fdit_safetensors.hpp"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr int32_t kGroupSize     = 256;
constexpr int32_t kMaxWarps      = 16;
constexpr int32_t kHeadDim       = 128;
constexpr int32_t kSinDim        = 256;
constexpr float   kNormEps       = 1e-5f;
constexpr double  kPiD           = 3.14159265358979323846;
constexpr double  k720pRefArea   = 45.0 * 80.0; /* 3600 */
constexpr size_t  kAlign256      = 256u;
constexpr size_t  kLtWsBytes     = 8u * 1024u * 1024u;
constexpr int32_t kWaveletLevels = 5;
constexpr int32_t kMaxImgDim     = 32768;
constexpr int32_t kMaxLatDim     = 4096;
constexpr int32_t kMaxTxtLen     = 4096;
constexpr float   kD65X          = 0.95047f;
constexpr float   kD65Z          = 1.08883f;
constexpr float   kLabDelta      = 6.0f / 29.0f;
constexpr float   kLabKappa      = (29.0f / 3.0f) * (29.0f / 3.0f) * (29.0f / 3.0f);

static inline bool ptr_ranges_overlap(const void* a, size_t an, const void* b, size_t bn) {
    if (!a || !b || an == 0u || bn == 0u) return false;
    const uintptr_t aa = reinterpret_cast<uintptr_t>(a);
    const uintptr_t bb = reinterpret_cast<uintptr_t>(b);
    return (aa < bb) ? ((bb - aa) < an) : ((aa - bb) < bn);
}

static inline float clamp01_safe(float v) {
    if (!std::isfinite(v) || v <= 0.0f) return 0.0f;
    return (v >= 1.0f) ? 1.0f : v;
}

static inline float clamp11_safe(float v) {
    if (!std::isfinite(v)) return 0.0f;
    if (v <= -1.0f) return -1.0f;
    return (v >= 1.0f) ? 1.0f : v;
}

/* FD-W32a dynamic per-call opt-out: reads the env on EVERY color_fix call so the
 * untouched legacy kernels / CPU ADAIN / CPU LAB paths stay selectable at runtime. */
static inline bool svr2_colorfix_use_legacy() {
    const char* e = getenv("FDIT_SVR2_COLORFIX_LEGACY");
    return (e != nullptr && e[0] == '1' && e[1] == '\0');
}

/* FD-W32c dynamic per-call opt-out: reads the env on EVERY resize call so the
 * untouched legacy single-threaded path stays selectable at runtime (zero caching!). */
static inline bool svr2_resize_use_legacy() {
    const char* e = getenv("FDIT_SVR2_RESIZE_LEGACY");
    return (e != nullptr && e[0] == '1' && e[1] == '\0');
}

struct SyncOnErr {
    cudaStream_t stream = nullptr;
    fdit::DoubleBufBlockStreamer* streamer = nullptr;
    bool armed = false;
    bool streamer_active = false;
    ~SyncOnErr() {
        if (armed) {
            (void)cudaStreamSynchronize(stream);
            if (streamer && streamer_active) streamer->reset_idle();
        }
    }
};

static inline size_t align_up(size_t x, size_t a = kAlign256) {
    return (x + a - 1u) & ~(a - 1u);
}

static inline uint32_t div_up_u32(int64_t n, int32_t d) {
    return static_cast<uint32_t>((n + d - 1) / d);
}

static inline double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static inline size_t query_used_vram_bytes() {
    size_t free_b = 0u, total_b = 0u;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b > total_b) return 0u;
    return total_b - free_b;
}

/* Exact Python 3 round-half-to-even (independent of host FPU rounding mode). */
static inline int32_t py_round_even(double x) {
    const double f = floor(x);
    const double d = x - f;
    if (d < 0.5) return static_cast<int32_t>(f);
    if (d > 0.5) return static_cast<int32_t>(f + 1.0);
    const int64_t fi = static_cast<int64_t>(f);
    return static_cast<int32_t>((fi & 1LL) ? (fi + 1LL) : fi);
}

/* Portable host FP16/BF16 <-> FP32 helpers. */
static inline float host_f16_to_f32(uint16_t h) {
    const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x03FFu;
    uint32_t bits = 0u;
    if (e == 0u) {
        if (m == 0u) bits = s;
        else {
            uint32_t mant = m;
            int32_t exp = -14;
            while ((mant & 0x0400u) == 0u) { mant <<= 1; --exp; }
            mant &= 0x03FFu;
            bits = s | (static_cast<uint32_t>(exp + 127) << 23) | (mant << 13);
        }
    } else if (e == 31u) {
        bits = s | 0x7F800000u | (m << 13);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.0f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline float host_bf16_to_f32(uint16_t b) {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline uint16_t host_f32_to_bf16(float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

static inline float read_f32(const uint8_t* ptr, const std::string& dt, size_t idx) {
    if (dt == "F16") { uint16_t u = 0; memcpy(&u, ptr + idx * 2u, 2u); return host_f16_to_f32(u); }
    if (dt == "BF16") { uint16_t u = 0; memcpy(&u, ptr + idx * 2u, 2u); return host_bf16_to_f32(u); }
    float v = 0.0f; memcpy(&v, ptr + idx * 4u, 4u); return v;
}

static inline size_t dt_bytes(const std::string& dt) {
    if (dt == "I8" || dt == "U8") return 1u;
    if (dt == "F16" || dt == "BF16") return 2u;
    if (dt == "F32") return 4u;
    return 0u;
}

/* Capture-safe per-device dynamic SMEM opt-in cache. */
template <typename KernelFn>
static cudaError_t ensure_dyn_smem(KernelFn fn, size_t smem, std::atomic<int> (&cache)[16]) {
    if (smem > static_cast<size_t>(INT_MAX)) return cudaErrorInvalidValue;
    if (smem <= 49152u) return cudaSuccess;
    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess) return err;
    int req = static_cast<int>(smem);
    if (dev >= 0 && dev < 16 && cache[dev].load(std::memory_order_relaxed) >= req) return cudaSuccess;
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

static std::atomic<int> g_gelu_smem_cache[16];

/* ============================================================================
 * CUDA Kernels (all static, STACK:0 LOCAL:0, zero SMEM WAR hazards)
 * ============================================================================ */

__device__ __forceinline__ void svr2_fwht256_regular_warp(float v[8]) {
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
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float x = v[r];
        float xf = __shfl_xor_sync(0xffffffffu, x, 6);
        float s = x + xf;
        s += __shfl_xor_sync(0xffffffffu, s, 2);
        v[r] = fmaf(-2.0f, xf, s);
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float x = v[r];
        float xf = __shfl_xor_sync(0xffffffffu, x, 24);
        float s = x + xf;
        s += __shfl_xor_sync(0xffffffffu, s, 8);
        v[r] = fmaf(-2.0f, xf, s) * 0.0625f;
    }
}

__device__ __forceinline__ float svr2_warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float svr2_warp_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ float svr2_block_sum(float v, int warp, int lane, int n_warps, float* s_red) {
    v = svr2_warp_sum(v);
    if (lane == 0) s_red[warp] = v;
    __syncthreads();
    float tot = (lane < n_warps) ? s_red[lane] : 0.0f;
    tot = svr2_warp_sum(tot);
    if (warp == 0 && lane == 0) s_red[kMaxWarps] = tot;
    __syncthreads();
    return s_red[kMaxWarps];
}

__device__ __forceinline__ float svr2_block_max(float v, int warp, int lane, int n_warps, float* s_red) {
    v = svr2_warp_max(v);
    if (lane == 0) s_red[warp] = v;
    __syncthreads();
    float mx = (lane < n_warps) ? s_red[lane] : 0.0f;
    mx = svr2_warp_max(mx);
    if (warp == 0 && lane == 0) s_red[kMaxWarps] = mx;
    __syncthreads();
    return s_red[kMaxWarps];
}

__device__ __forceinline__ void svr2_load_bf16x8(const __nv_bfloat16* p, float out[8]) {
    const uint4 raw = *reinterpret_cast<const uint4*>(p);
    __nv_bfloat162 h0, h1, h2, h3;
    memcpy(&h0, &raw.x, 4); memcpy(&h1, &raw.y, 4);
    memcpy(&h2, &raw.z, 4); memcpy(&h3, &raw.w, 4);
    const float2 f0 = __bfloat1622float2(h0);
    const float2 f1 = __bfloat1622float2(h1);
    const float2 f2 = __bfloat1622float2(h2);
    const float2 f3 = __bfloat1622float2(h3);
    out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
}

__device__ __forceinline__ void svr2_store_bf16x8(__nv_bfloat16* p, const float v[8]) {
    const __nv_bfloat162 h0 = __floats2bfloat162_rn(v[0], v[1]);
    const __nv_bfloat162 h1 = __floats2bfloat162_rn(v[2], v[3]);
    const __nv_bfloat162 h2 = __floats2bfloat162_rn(v[4], v[5]);
    const __nv_bfloat162 h3 = __floats2bfloat162_rn(v[6], v[7]);
    uint4 u;
    memcpy(&u.x, &h0, 4); memcpy(&u.y, &h1, 4);
    memcpy(&u.z, &h2, 4); memcpy(&u.w, &h3, 4);
    *reinterpret_cast<uint4*>(p) = u;
}

__device__ __forceinline__ int8_t svr2_q_i8(float v, float inv_scale) {
    float s = v * inv_scale;
    if (!isfinite(s)) return 0;
    s = fminf(fmaxf(rintf(s), -127.0f), 127.0f);
    return static_cast<int8_t>(static_cast<int>(s));
}

__device__ __forceinline__ void svr2_store_i8x8(int8_t* dst, const float v[8], float inv_s) {
    uint32_t w0 = 0u, w1 = 0u;
    w0 |= static_cast<uint32_t>(static_cast<uint8_t>(svr2_q_i8(v[0], inv_s)));
    w0 |= static_cast<uint32_t>(static_cast<uint8_t>(svr2_q_i8(v[1], inv_s))) << 8;
    w0 |= static_cast<uint32_t>(static_cast<uint8_t>(svr2_q_i8(v[2], inv_s))) << 16;
    w0 |= static_cast<uint32_t>(static_cast<uint8_t>(svr2_q_i8(v[3], inv_s))) << 24;
    w1 |= static_cast<uint32_t>(static_cast<uint8_t>(svr2_q_i8(v[4], inv_s)));
    w1 |= static_cast<uint32_t>(static_cast<uint8_t>(svr2_q_i8(v[5], inv_s))) << 8;
    w1 |= static_cast<uint32_t>(static_cast<uint8_t>(svr2_q_i8(v[6], inv_s))) << 16;
    w1 |= static_cast<uint32_t>(static_cast<uint8_t>(svr2_q_i8(v[7], inv_s))) << 24;
    *reinterpret_cast<uint2*>(dst) = make_uint2(w0, w1);
}

/* Triple-fused [optional gather] -> RMSNorm(eps) -> [optional AdaSingle scale*x+shift, NO +1!]
 * -> Regular FWHT-256 -> Rowwise symmetric INT8 + F32 scale.
 * Note: scale_f32 = scaleA + scaleB, shift_f32 = shiftA + shiftB (NULL for unmodulated 3B blk 31 txt!).
 * K in {2560, 3072} (exact multiples of 256, n_warps = K/256 = 10 or 12 <= 16 -> 1 pass in regs!). */
__global__ static void svr2_adarms_convrot_i8_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const int32_t* __restrict__ gather_idx, /* nullable */
    const float* __restrict__ scale_f32,    /* nullable: scaleA + scaleB (NO +1!) */
    const float* __restrict__ shift_f32,    /* nullable: shiftA + shiftB */
    int8_t* __restrict__ q_out,
    float* __restrict__ scale_out,
    int32_t K,
    float eps)
{
    __shared__ float s_red[kMaxWarps + 1];
    const int32_t out_row = static_cast<int32_t>(blockIdx.x);
    const int32_t src_row = gather_idx ? gather_idx[out_row] : out_row;
    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t n_warps = static_cast<int32_t>(blockDim.x >> 5); /* == K / 256 */
    const int32_t col = warp * kGroupSize + lane * 8;

    const __nv_bfloat16* x_row = x_bf16 + static_cast<size_t>(src_row) * K;
    float v[8];
    svr2_load_bf16x8(x_row + col, v);

    float lsq = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) lsq = fmaf(v[r], v[r], lsq);
    const float sum_sq = svr2_block_sum(lsq, warp, lane, n_warps, s_red);
    const float inv_rms = rsqrtf(sum_sq / static_cast<float>(K) + eps);

    if (scale_f32 != nullptr && shift_f32 != nullptr) {
        const float4 sc0 = *reinterpret_cast<const float4*>(scale_f32 + col);
        const float4 sc1 = *reinterpret_cast<const float4*>(scale_f32 + col + 4);
        const float4 sh0 = *reinterpret_cast<const float4*>(shift_f32 + col);
        const float4 sh1 = *reinterpret_cast<const float4*>(shift_f32 + col + 4);
        v[0] = fmaf(v[0] * inv_rms, sc0.x, sh0.x);
        v[1] = fmaf(v[1] * inv_rms, sc0.y, sh0.y);
        v[2] = fmaf(v[2] * inv_rms, sc0.z, sh0.z);
        v[3] = fmaf(v[3] * inv_rms, sc0.w, sh0.w);
        v[4] = fmaf(v[4] * inv_rms, sc1.x, sh1.x);
        v[5] = fmaf(v[5] * inv_rms, sc1.y, sh1.y);
        v[6] = fmaf(v[6] * inv_rms, sc1.z, sh1.z);
        v[7] = fmaf(v[7] * inv_rms, sc1.w, sh1.w);
    } else {
        #pragma unroll
        for (int r = 0; r < 8; ++r) v[r] *= inv_rms;
    }

    svr2_fwht256_regular_warp(v);

    float amax = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) amax = fmaxf(amax, fabsf(v[r]));
    __syncthreads(); /* separate s_red reuse from block_sum */
    const float row_max = svr2_block_max(amax, warp, lane, n_warps, s_red);
    const float sc = isfinite(row_max) ? fmaxf(row_max * (1.0f / 127.0f), 1e-30f) : 1.0f;
    const float inv_sc = 1.0f / sc;
    if (threadIdx.x == 0) scale_out[out_row] = sc;

    svr2_store_i8x8(q_out + static_cast<size_t>(out_row) * K + col, v, inv_sc);
}

/* Triple-fused Bias + GELU("tanh") -> Regular FWHT-256 -> Rowwise INT8 (for 7B / 7B-sharp MLP).
 * Dynamic SMEM = (kMaxWarps + 4 + K) * sizeof(float) (49,232 B at K=12288; 16-B aligned, opt-in cached). */
__global__ static void svr2_bias_gelu_convrot_i8_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const float* __restrict__ bias_f32, /* nullable */
    int8_t* __restrict__ q_out,
    float* __restrict__ scale_out,
    int32_t K)
{
    extern __shared__ float s_mem[];
    float* s_red = s_mem;
    float* s_rot = s_mem + (kMaxWarps + 4);
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t n_warps = static_cast<int32_t>(blockDim.x >> 5);
    const int32_t n_groups = K / kGroupSize;

    const __nv_bfloat16* x_row = x_bf16 + static_cast<size_t>(row) * K;
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kGeluCoeff   = 0.044715f;

    float amax = 0.0f;
    for (int32_t g = warp; g < n_groups; g += n_warps) {
        const int32_t col = g * kGroupSize + lane * 8;
        float v[8];
        svr2_load_bf16x8(x_row + col, v);
        if (bias_f32 != nullptr) {
            const float4 b0 = *reinterpret_cast<const float4*>(bias_f32 + col);
            const float4 b1 = *reinterpret_cast<const float4*>(bias_f32 + col + 4);
            v[0] += b0.x; v[1] += b0.y; v[2] += b0.z; v[3] += b0.w;
            v[4] += b1.x; v[5] += b1.y; v[6] += b1.z; v[7] += b1.w;
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float xv = v[r];
            if (!isfinite(xv)) {
                v[r] = (xv > 0.0f) ? xv : 0.0f;
            } else {
                const float inner = kSqrt2OverPi * fmaf(kGeluCoeff, xv * xv * xv, xv);
                v[r] = 0.5f * xv * (1.0f + tanhf(inner));
            }
        }
        svr2_fwht256_regular_warp(v);
        #pragma unroll
        for (int r = 0; r < 8; ++r) amax = fmaxf(amax, fabsf(v[r]));
        *reinterpret_cast<float4*>(s_rot + col)     = make_float4(v[0], v[1], v[2], v[3]);
        *reinterpret_cast<float4*>(s_rot + col + 4) = make_float4(v[4], v[5], v[6], v[7]);
    }

    const float row_max = svr2_block_max(amax, warp, lane, n_warps, s_red);
    const float sc = isfinite(row_max) ? fmaxf(row_max * (1.0f / 127.0f), 1e-30f) : 1.0f;
    const float inv_sc = 1.0f / sc;
    if (threadIdx.x == 0) scale_out[row] = sc;

    int8_t* q_row = q_out + static_cast<size_t>(row) * K;
    for (int32_t g = warp; g < n_groups; g += n_warps) {
        const int32_t col = g * kGroupSize + lane * 8;
        const float4 a = *reinterpret_cast<const float4*>(s_rot + col);
        const float4 b = *reinterpret_cast<const float4*>(s_rot + col + 4);
        const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        svr2_store_i8x8(q_row + col, v, inv_sc);
    }
}

/* Fused [optional scatter] x[dst_row] += gate * (y[src_row] + optional bias). */
__global__ static void svr2_scatter_bias_gated_add_kernel(
    __nv_bfloat16* __restrict__ x_bf16,
    const __nv_bfloat16* __restrict__ y_bf16,
    const int32_t* __restrict__ scatter_idx, /* nullable */
    const float* __restrict__ bias_f32,      /* nullable */
    const float* __restrict__ gate_f32,      /* gateA + gateB */
    int32_t rows,
    int32_t K)
{
    const int32_t k8 = K >> 3;
    const int64_t total = static_cast<int64_t>(rows) * k8;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int32_t r = static_cast<int32_t>(idx / k8);
    const int32_t col = static_cast<int32_t>(idx - static_cast<int64_t>(r) * k8) << 3;
    const int32_t dr = scatter_idx ? scatter_idx[r] : r;

    float xv[8], yv[8];
    svr2_load_bf16x8(x_bf16 + static_cast<size_t>(dr) * K + col, xv);
    svr2_load_bf16x8(y_bf16 + static_cast<size_t>(r) * K + col, yv);
    const float4 g0 = *reinterpret_cast<const float4*>(gate_f32 + col);
    const float4 g1 = *reinterpret_cast<const float4*>(gate_f32 + col + 4);
    if (bias_f32 != nullptr) {
        const float4 b0 = *reinterpret_cast<const float4*>(bias_f32 + col);
        const float4 b1 = *reinterpret_cast<const float4*>(bias_f32 + col + 4);
        yv[0] += b0.x; yv[1] += b0.y; yv[2] += b0.z; yv[3] += b0.w;
        yv[4] += b1.x; yv[5] += b1.y; yv[6] += b1.z; yv[7] += b1.w;
    }
    xv[0] = fmaf(yv[0], g0.x, xv[0]); xv[1] = fmaf(yv[1], g0.y, xv[1]);
    xv[2] = fmaf(yv[2], g0.z, xv[2]); xv[3] = fmaf(yv[3], g0.w, xv[3]);
    xv[4] = fmaf(yv[4], g1.x, xv[4]); xv[5] = fmaf(yv[5], g1.y, xv[5]);
    xv[6] = fmaf(yv[6], g1.z, xv[6]); xv[7] = fmaf(yv[7], g1.w, xv[7]);
    svr2_store_bf16x8(x_bf16 + static_cast<size_t>(dr) * K + col, xv);
}

/* In-place bias add on BF16 [rows, K] (K % 8 == 0). */
__global__ static void svr2_add_bias_bf16_kernel(
    __nv_bfloat16* __restrict__ x_bf16,
    const float* __restrict__ bias_f32,
    int32_t rows,
    int32_t K)
{
    const int32_t k8 = K >> 3;
    const int64_t total = static_cast<int64_t>(rows) * k8;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int32_t r = static_cast<int32_t>(idx / k8);
    const int32_t col = static_cast<int32_t>(idx - static_cast<int64_t>(r) * k8) << 3;
    float v[8];
    svr2_load_bf16x8(x_bf16 + static_cast<size_t>(r) * K + col, v);
    const float4 b0 = *reinterpret_cast<const float4*>(bias_f32 + col);
    const float4 b1 = *reinterpret_cast<const float4*>(bias_f32 + col + 4);
    v[0] += b0.x; v[1] += b0.y; v[2] += b0.z; v[3] += b0.w;
    v[4] += b1.x; v[5] += b1.y; v[6] += b1.z; v[7] += b1.w;
    svr2_store_bf16x8(x_bf16 + static_cast<size_t>(r) * K + col, v);
}

/* 3B final affine RMSNorm(eps) + AdaSingle (scaleA_attn + out_scale) * x + (shiftA_attn + out_shift). */
__global__ static void svr2_out_norm_ada_bf16_kernel(
    __nv_bfloat16* __restrict__ x_bf16,
    const float* __restrict__ norm_w_f32,
    const float* __restrict__ scale_f32, /* scaleA_attn + out_scale (NO +1!) */
    const float* __restrict__ shift_f32, /* shiftA_attn + out_shift */
    int32_t K,
    float eps)
{
    __shared__ float s_red[kMaxWarps + 1];
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t n_warps = static_cast<int32_t>(blockDim.x >> 5);
    const int32_t col = warp * kGroupSize + lane * 8;
    __nv_bfloat16* xr = x_bf16 + static_cast<size_t>(row) * K;
    float v[8];
    svr2_load_bf16x8(xr + col, v);
    float lsq = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) lsq = fmaf(v[r], v[r], lsq);
    const float inv_rms = rsqrtf(svr2_block_sum(lsq, warp, lane, n_warps, s_red) / static_cast<float>(K) + eps);
    const float4 nw0 = *reinterpret_cast<const float4*>(norm_w_f32 + col);
    const float4 nw1 = *reinterpret_cast<const float4*>(norm_w_f32 + col + 4);
    const float4 sc0 = *reinterpret_cast<const float4*>(scale_f32 + col);
    const float4 sc1 = *reinterpret_cast<const float4*>(scale_f32 + col + 4);
    const float4 sh0 = *reinterpret_cast<const float4*>(shift_f32 + col);
    const float4 sh1 = *reinterpret_cast<const float4*>(shift_f32 + col + 4);
    v[0] = fmaf(v[0] * inv_rms * nw0.x, sc0.x, sh0.x);
    v[1] = fmaf(v[1] * inv_rms * nw0.y, sc0.y, sh0.y);
    v[2] = fmaf(v[2] * inv_rms * nw0.z, sc0.z, sh0.z);
    v[3] = fmaf(v[3] * inv_rms * nw0.w, sc0.w, sh0.w);
    v[4] = fmaf(v[4] * inv_rms * nw1.x, sc1.x, sh1.x);
    v[5] = fmaf(v[5] * inv_rms * nw1.y, sc1.y, sh1.y);
    v[6] = fmaf(v[6] * inv_rms * nw1.z, sc1.z, sh1.z);
    v[7] = fmaf(v[7] * inv_rms * nw1.w, sc1.w, sh1.w);
    svr2_store_bf16x8(xr + col, v);
}

/* Compute AdaSingle modulation vectors:
 *   dst_scale[c] = emb[c*6 + slot*3 + 1] + scaleB[c]
 *   dst_shift[c] = emb[c*6 + slot*3 + 0] + shiftB[c]
 *   dst_gate[c]  = emb[c*6 + slot*3 + 2] + gateB[c] (if gateB != NULL) */
__global__ static void svr2_combine_ada_kernel(
    const float* __restrict__ emb_f32, /* [6 * D], layout (D, 2, 3) */
    int32_t slot,                      /* 0=attn (also 3B vid_out_ada!), 1=mlp */
    const float* __restrict__ shiftB,
    const float* __restrict__ scaleB,
    const float* __restrict__ gateB,   /* nullable */
    float* __restrict__ out_shift,
    float* __restrict__ out_scale,
    float* __restrict__ out_gate,      /* nullable */
    int32_t D)
{
    const int32_t c = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= D) return;
    const int32_t base = c * 6 + slot * 3;
    out_shift[c] = emb_f32[base + 0] + shiftB[c];
    out_scale[c] = emb_f32[base + 1] + scaleB[c];
    if (out_gate && gateB) out_gate[c] = emb_f32[base + 2] + gateB[c];
}

/* Fused per-head QK-RMSNorm(128, eps=1e-5) + partial FP32 3D RoPE on qkv [N, 3*H*128].
 * One 32-lane warp handles one (token, q_or_k, head) vector of 128 dims (4 dims = 2 pairs / lane!).
 *   rope_mode == 0: QK-norm only (7B txt)
 *   rope_mode == 1: 3B mmrope3d vid (21 freqs/axis = 63 pairs = 126 dims; t=txt_len, h=dy, w=dx)
 *   rope_mode == 2: 3B mmrope3d txt (21 freqs repeated x3 = 63 pairs = 126 dims; pos=tok)
 *   rope_mode == 3: 7B rope3d pixel vid (10 freqs/axis = 30 pairs = 60 dims; t=-1.0, h/w linspace[-1,1]) */
struct RopeFreqLut {
    float f[32];
};
static_assert(sizeof(RopeFreqLut) == 32u * sizeof(float), "RopeFreqLut must hold 32 floats");

__global__ static void svr2_qknorm_rope3d_kernel(
    __nv_bfloat16* __restrict__ qkv_bf16,
    const float* __restrict__ norm_q_f32, /* [128] */
    const float* __restrict__ norm_k_f32, /* [128] */
    int32_t N,
    int32_t win_h,
    int32_t win_w,
    int32_t txt_len,
    int32_t num_heads,
    int32_t rope_mode,
    float eps,
    const float* __restrict__ rope_freqs) /* [32] in small_arena (__ldg constant cache, 0B stack) */
{
    const int64_t wid = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int64_t total_warps = static_cast<int64_t>(N) * num_heads * 2;
    if (wid >= total_warps) return;

    const int32_t h_idx = static_cast<int32_t>(wid % num_heads);
    const int64_t tmp = wid / num_heads;
    const int32_t is_k = static_cast<int32_t>(tmp & 1);
    const int32_t tok = static_cast<int32_t>(tmp >> 1);

    const int32_t D = num_heads * kHeadDim;
    __nv_bfloat16* vec = qkv_bf16 + static_cast<size_t>(tok) * (3 * D) +
                         static_cast<size_t>(is_k) * D + static_cast<size_t>(h_idx) * kHeadDim;
    const float* nw = is_k ? norm_k_f32 : norm_q_f32;

    const int32_t d0 = lane * 4;
    const uint2 raw = *reinterpret_cast<const uint2*>(vec + d0);
    __nv_bfloat162 bh0, bh1;
    memcpy(&bh0, &raw.x, 4); memcpy(&bh1, &raw.y, 4);
    const float2 f0 = __bfloat1622float2(bh0);
    const float2 f1 = __bfloat1622float2(bh1);

    float lsq = f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
    const float inv_rms = rsqrtf(svr2_warp_sum(lsq) * (1.0f / 128.0f) + eps);
    const float4 wv = *reinterpret_cast<const float4*>(nw + d0);

    float x0 = f0.x * inv_rms * wv.x;
    float x1 = f0.y * inv_rms * wv.y;
    float x2 = f1.x * inv_rms * wv.z;
    float x3 = f1.y * inv_rms * wv.w;

    auto rot_pair = [&](int32_t p, float& a, float& b) {
        float ang = 0.0f;
        bool do_rot = false;
        if (rope_mode == 1) {
            if (p < 63) {
                do_rot = true;
                if (p < 21) ang = static_cast<float>(txt_len) * __ldg(rope_freqs + p);
                else if (p < 42) ang = static_cast<float>(tok / win_w) * __ldg(rope_freqs + (p - 21));
                else ang = static_cast<float>(tok % win_w) * __ldg(rope_freqs + (p - 42));
            }
        } else if (rope_mode == 2) {
            if (p < 63) {
                do_rot = true;
                const int32_t fi = (p < 21) ? p : ((p < 42) ? (p - 21) : (p - 42));
                ang = static_cast<float>(tok) * __ldg(rope_freqs + fi);
            }
        } else if (rope_mode == 3) {
            if (p < 30) {
                do_rot = true;
                if (p < 10) {
                    ang = -1.0f * __ldg(rope_freqs + p); /* T=1 -> linspace(-1, 1, 1) = -1.0f! */
                } else if (p < 20) {
                    const int32_t dy = tok / win_w;
                    const float ph = (win_h > 1) ? (-1.0f + 2.0f * static_cast<float>(dy) / static_cast<float>(win_h - 1)) : -1.0f;
                    ang = ph * __ldg(rope_freqs + (p - 10));
                } else {
                    const int32_t dx = tok % win_w;
                    const float pw = (win_w > 1) ? (-1.0f + 2.0f * static_cast<float>(dx) / static_cast<float>(win_w - 1)) : -1.0f;
                    ang = pw * __ldg(rope_freqs + (p - 20));
                }
            }
        }
        if (do_rot) {
            /* Double-precision Cody-Waite reduction mod 2*pi + hardware SFU __sincosf:
             * exact to <5e-7 rad for |ang| <= 1e6 (SeedVR2 max is 128*pi = 402.12),
             * avoids libdevice Payne-Hanek fallback so ptxas emits 0 bytes stack frame! */
            const double q = nearbyint(static_cast<double>(ang) * 0.15915494309189533577);
            const float r = static_cast<float>(static_cast<double>(ang) - q * 6.28318530717958647692);
            float s = 0.0f, c = 1.0f;
            __sincosf(r, &s, &c);
            const float na = a * c - b * s;
            const float nb = a * s + b * c;
            a = na; b = nb;
        }
    };

    if (rope_mode != 0) {
        rot_pair(lane * 2,     x0, x1);
        rot_pair(lane * 2 + 1, x2, x3);
    }

    const __nv_bfloat162 o0 = __floats2bfloat162_rn(x0, x1);
    const __nv_bfloat162 o1 = __floats2bfloat162_rn(x2, x3);
    uint2 out_u;
    memcpy(&out_u.x, &o0, 4); memcpy(&out_u.y, &o1, 4);
    *reinterpret_cast<uint2*>(vec + d0) = out_u;
}

/* Accumulate BF16 [txt_len, D] into FP32 sum [txt_len, D] (for txt_out mean across windows). */
__global__ static void svr2_accum_bf16_to_f32_kernel(
    float* __restrict__ sum_f32,
    const __nv_bfloat16* __restrict__ add_bf16,
    int64_t n)
{
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) sum_f32[i] += __bfloat162float(add_bf16[i]);
}

__global__ static void svr2_scale_f32_to_bf16_kernel(
    const float* __restrict__ sum_f32,
    __nv_bfloat16* __restrict__ out_bf16,
    float inv_count,
    int64_t n)
{
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out_bf16[i] = __float2bfloat16_rn(sum_f32[i] * inv_count);
}

/* Separable a-trous [0.25, 0.5, 0.25] horizontal / vertical wavelet blur (64-bit size_t safe!). */
__global__ static void svr2_wavelet_blur_h_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int32_t h,
    int32_t w,
    int32_t radius)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w || y >= h) return;
    const int32_t xl = (x - radius < 0) ? 0 : (x - radius);
    const int32_t xr = (x + radius >= w) ? (w - 1) : (x + radius);
    const size_t row = static_cast<size_t>(y) * w;
    dst[row + x] = 0.25f * src[row + xl] + 0.5f * src[row + x] + 0.25f * src[row + xr];
}

__global__ static void svr2_wavelet_blur_v_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int32_t h,
    int32_t w,
    int32_t radius)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w || y >= h) return;
    const int32_t yt = (y - radius < 0) ? 0 : (y - radius);
    const int32_t yb = (y + radius >= h) ? (h - 1) : (y + radius);
    dst[static_cast<size_t>(y) * w + x] =
        0.25f * src[static_cast<size_t>(yt) * w + x] +
        0.50f * src[static_cast<size_t>(y)  * w + x] +
        0.25f * src[static_cast<size_t>(yb) * w + x];
}

__global__ static void svr2_wavelet_reconstruct_kernel(
    const float* __restrict__ content,
    const float* __restrict__ low_c,
    const float* __restrict__ low_s,
    float* __restrict__ out,
    size_t n)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = (content[i] - low_c[i]) + low_s[i];
        out[i] = isfinite(v) ? fminf(fmaxf(v, -1.0f), 1.0f) : 0.0f;
    }
}

/* ============================================================================
 * FD-W32a Speed-of-Light color-fix kernels (ALL static __global__, internal linkage).
 *
 * The 5-level a-trous [0.25, 0.5, 0.25] filter is EXACTLY linear, so
 *   content - F(content) + F(style) == content + F(style - content):
 * one float4 sub kernel builds the difference strip once, ONE fused SMEM 2D
 * a-trous H+V kernel runs each of the 5 levels (half the filter chains of the
 * legacy separable pair), and the final level fuses the clamped reconstruction
 * epilogue -- svr2_wavelet_reconstruct_kernel is never launched on the SoL path.
 * ==========================================================================*/

static __device__ __forceinline__ float svr2_clamp01_dev(float v) {
    if (!isfinite(v) || v <= 0.0f) return 0.0f;
    return (v >= 1.0f) ? 1.0f : v;
}

/* Fused 2D SMEM a-trous H+V blur for any radius <= 16: cooperatively loads the
 * (BH + 2r) x (BW + 2r) tile with exact clamped border replication, runs the
 * horizontal [0.25, 0.5, 0.25] pass into sHor, then the vertical pass writing
 * rows [out_y0, out_y0 + out_nr) only.
 * SMEM: sTile[40][64] = 10,240 B + sHor[40][32] = 5,120 B = 15.36 KB total. */
__global__ static void svr2_wavelet_2d_sol_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int32_t h,
    int32_t w,
    int32_t radius,
    int32_t out_y0,
    int32_t out_nr)
{
    constexpr int32_t BW = 32;
    constexpr int32_t BH = 8;
    constexpr int32_t KR = 16; /* max supported radius */
    __shared__ float sTile[BH + 2 * KR][BW + 2 * KR]; /* 40 x 64 = 10,240 B */
    __shared__ float sHor [BH + 2 * KR][BW];          /* 40 x 32 =  5,120 B */

    const int32_t bx = static_cast<int32_t>(blockIdx.x);
    const int32_t by = static_cast<int32_t>(blockIdx.y);
    const int32_t tid = static_cast<int32_t>(threadIdx.y) * BW + threadIdx.x; /* 0..255 */

    const int32_t oy  = out_y0 + by * BH;   /* first output row of this block */
    const int32_t th  = BH + 2 * radius;    /* tile rows used */
    const int32_t tw  = BW + 2 * radius;    /* tile cols used */
    const int32_t ty0 = oy - radius;        /* first tile row (unclamped) */
    const int32_t tx0 = bx * BW - radius;   /* first tile col (unclamped) */

    /* Cooperative clamped tile load: exact [0, h-1] / [0, w-1] border replication. */
    for (int32_t t = tid; t < th * tw; t += 256) {
        const int32_t tr = t / tw;
        const int32_t tc = t - tr * tw;
        int32_t sy = ty0 + tr; sy = (sy < 0) ? 0 : ((sy >= h) ? (h - 1) : sy);
        int32_t sx = tx0 + tc; sx = (sx < 0) ? 0 : ((sx >= w) ? (w - 1) : sx);
        sTile[tr][tc] = src[static_cast<size_t>(sy) * w + sx];
    }
    __syncthreads();

    /* Horizontal [0.25, 0.5, 0.25] for all th rows x BW cols. */
    for (int32_t t = tid; t < th * BW; t += 256) {
        const int32_t tr = t >> 5;
        const int32_t tc = t & 31;
        sHor[tr][tc] = 0.25f * sTile[tr][tc]
                     + 0.50f * sTile[tr][tc + radius]
                     + 0.25f * sTile[tr][tc + 2 * radius];
    }
    __syncthreads();

    /* Vertical pass + optional fused reconstruction epilogue (1 thread / output pixel). */
    const int32_t oy_l = tid >> 5; /* 0..7 */
    const int32_t ox_l = tid & 31; /* 0..31 */
    const int32_t y = oy + oy_l;
    const int32_t x = bx * BW + ox_l;
    if (y < out_y0 + out_nr && x < w) {
        dst[static_cast<size_t>(y) * w + x] = 0.25f * sHor[oy_l][ox_l]
                                            + 0.50f * sHor[oy_l + radius][ox_l]
                                            + 0.25f * sHor[oy_l + 2 * radius][ox_l];
    }
}

/* sRGB[0,1] -> D65 CIELAB on GPU: EXACT host rgb01_to_lab constants & branches. */
__global__ static void svr2_rgb01_to_lab_sol_kernel(
    const float* __restrict__ r_in,
    const float* __restrict__ g_in,
    const float* __restrict__ b_in,
    float* __restrict__ L_out,
    float* __restrict__ a_out,
    float* __restrict__ b_out,
    size_t n)
{
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float r = svr2_clamp01_dev((r_in[i] + 1.0f) * 0.5f);
        const float g = svr2_clamp01_dev((g_in[i] + 1.0f) * 0.5f);
        const float b = svr2_clamp01_dev((b_in[i] + 1.0f) * 0.5f);
        const float rl = (r > 0.04045f) ? powf((r + 0.055f) / 1.055f, 2.4f) : (r / 12.92f);
        const float gl = (g > 0.04045f) ? powf((g + 0.055f) / 1.055f, 2.4f) : (g / 12.92f);
        const float bl = (b > 0.04045f) ? powf((b + 0.055f) / 1.055f, 2.4f) : (b / 12.92f);
        const float x = (0.4124564f * rl + 0.3575761f * gl + 0.1804375f * bl) / kD65X;
        const float y = (0.2126729f * rl + 0.7151522f * gl + 0.0721750f * bl);
        const float z = (0.0193339f * rl + 0.1191920f * gl + 0.9503041f * bl) / kD65Z;
        constexpr float eps3 = kLabDelta * kLabDelta * kLabDelta;
        const float fx = (x > eps3) ? cbrtf(x) : ((kLabKappa * x + 16.0f) / 116.0f);
        const float fy = (y > eps3) ? cbrtf(y) : ((kLabKappa * y + 16.0f) / 116.0f);
        const float fz = (z > eps3) ? cbrtf(z) : ((kLabKappa * z + 16.0f) / 116.0f);
        L_out[i] = 116.0f * fy - 16.0f;
        a_out[i] = 500.0f * (fx - fy);
        b_out[i] = 200.0f * (fy - fz);
    }
}

/* D65 CIELAB -> sRGB[0,1] -> [-1,1] on GPU: EXACT host lab_to_rgb01 constants. */
__global__ static void svr2_lab_to_rgb01_sol_kernel(
    const float* __restrict__ L_in,
    const float* __restrict__ a_in,
    const float* __restrict__ b_in,
    float* __restrict__ r_out,
    float* __restrict__ g_out,
    float* __restrict__ b_out,
    size_t n)
{
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float L = L_in[i], a = a_in[i], lb = b_in[i];
        const float fy = (L + 16.0f) / 116.0f;
        const float fx = a / 500.0f + fy;
        const float fz = fy - lb / 200.0f;
        const float x = ((fx > kLabDelta) ? (fx * fx * fx) : ((116.0f * fx - 16.0f) / kLabKappa)) * kD65X;
        const float y = ((fy > kLabDelta) ? (fy * fy * fy) : ((116.0f * fy - 16.0f) / kLabKappa));
        const float z = ((fz > kLabDelta) ? (fz * fz * fz) : ((116.0f * fz - 16.0f) / kLabKappa)) * kD65Z;
        const float rl =  3.2404542f * x - 1.5371385f * y - 0.4985314f * z;
        const float gl = -0.9692660f * x + 1.8760108f * y + 0.0415560f * z;
        const float bl =  0.0556434f * x - 0.2040259f * y + 1.0572252f * z;
        auto enc = [](float c) -> float {
            const float s = (c > 0.0031308f) ? (1.055f * powf(fmaxf(0.0f, c), 1.0f / 2.4f) - 0.055f) : (12.92f * c);
            return fminf(1.0f, fmaxf(0.0f, s));
        };
        r_out[i] = enc(rl) * 2.0f - 1.0f;
        g_out[i] = enc(gl) * 2.0f - 1.0f;
        b_out[i] = enc(bl) * 2.0f - 1.0f;
    }
}

/* ============================================================================
 * Window Scheduling (exact comfy/ldm/seedvr/model.py:114-167)
 * ============================================================================ */

struct WinBox {
    int32_t y0, y1, x0, x1;
    int32_t h() const { return y1 - y0; }
    int32_t w() const { return x1 - x0; }
    int32_t len() const { return (y1 - y0) * (x1 - x0); }
};

static std::vector<WinBox> build_windows_720p(int32_t h, int32_t w, bool shifted) {
    const double scale = sqrt(k720pRefArea / (static_cast<double>(h) * static_cast<double>(w)));
    const int32_t rh = std::max(1, py_round_even(static_cast<double>(h) * scale));
    const int32_t rw = std::max(1, py_round_even(static_cast<double>(w) * scale));
    const int32_t wh = std::max(1, (rh + 2) / 3);
    const int32_t ww = std::max(1, (rw + 2) / 3);

    std::vector<WinBox> out;
    if (!shifted) {
        const int32_t nh = (h + wh - 1) / wh;
        const int32_t nw = (w + ww - 1) / ww;
        for (int32_t iw = 0; iw < nw; ++iw) {
            const int32_t x0 = iw * ww;
            const int32_t x1 = std::min((iw + 1) * ww, w);
            if (x1 <= x0) continue;
            for (int32_t ih = 0; ih < nh; ++ih) {
                const int32_t y0 = ih * wh;
                const int32_t y1 = std::min((ih + 1) * wh, h);
                if (y1 <= y0) continue;
                out.push_back({y0, y1, x0, x1});
            }
        }
    } else {
        const double sh = (wh < h) ? 0.5 : 0.0;
        const double sw = (ww < w) ? 0.5 : 0.0;
        const int32_t nh = (sh > 0.0) ? (static_cast<int32_t>(ceil((static_cast<double>(h) - sh) / wh)) + 1) : 1;
        const int32_t nw = (sw > 0.0) ? (static_cast<int32_t>(ceil((static_cast<double>(w) - sw) / ww)) + 1) : 1;
        for (int32_t iw = 0; iw < nw; ++iw) {
            const int32_t x0 = std::max(static_cast<int32_t>((static_cast<double>(iw) - sw) * ww), 0);
            const int32_t x1 = std::min(static_cast<int32_t>((static_cast<double>(iw) - sw + 1.0) * ww), w);
            if (x1 <= x0) continue;
            for (int32_t ih = 0; ih < nh; ++ih) {
                const int32_t y0 = std::max(static_cast<int32_t>((static_cast<double>(ih) - sh) * wh), 0);
                const int32_t y1 = std::min(static_cast<int32_t>((static_cast<double>(ih) - sh + 1.0) * wh), h);
                if (y1 <= y0) continue;
                out.push_back({y0, y1, x0, x1});
            }
        }
    }
    return out;
}

/* ============================================================================
 * Per-Block Contiguous Layout (identical offsets for Resident & Streamed!)
 * ============================================================================ */

struct BranchOffsets {
    size_t attn_shift = 0, attn_scale = 0, attn_gate = 0;
    size_t mlp_shift = 0,  mlp_scale = 0,  mlp_gate = 0;
    size_t norm_q = 0, norm_k = 0;
    size_t qkv_w = 0, qkv_sw = 0;
    size_t out_w = 0, out_sw = 0, out_b = 0;
    size_t mlp_in_w = 0, mlp_in_sw = 0, mlp_in_b = 0; /* swiglu: [2*H, D] fused [gate|up] */
    size_t mlp_out_w = 0, mlp_out_sw = 0, mlp_out_b = 0;
};

struct BlockLayout {
    bool shared = false;
    bool has_mlp_bias = false;
    bool is_swiglu = false;
    BranchOffsets vid;
    BranchOffsets txt;
    size_t total_bytes = 0;
};

static BranchOffsets compute_branch_offsets(size_t& cur, int32_t D, int32_t H, bool is_swiglu, bool has_mlp_bias) {
    BranchOffsets o{};
    auto put = [&](size_t nb) -> size_t { size_t p = align_up(cur); cur = p + nb; return p; };
    o.attn_shift = put(static_cast<size_t>(D) * 4u);
    o.attn_scale = put(static_cast<size_t>(D) * 4u);
    o.attn_gate  = put(static_cast<size_t>(D) * 4u);
    o.mlp_shift  = put(static_cast<size_t>(D) * 4u);
    o.mlp_scale  = put(static_cast<size_t>(D) * 4u);
    o.mlp_gate   = put(static_cast<size_t>(D) * 4u);
    o.norm_q     = put(static_cast<size_t>(kHeadDim) * 4u);
    o.norm_k     = put(static_cast<size_t>(kHeadDim) * 4u);
    o.qkv_w      = put(static_cast<size_t>(3 * D) * D);
    o.qkv_sw     = put(static_cast<size_t>(3 * D) * 4u);
    o.out_w      = put(static_cast<size_t>(D) * D);
    o.out_sw     = put(static_cast<size_t>(D) * 4u);
    o.out_b      = put(static_cast<size_t>(D) * 4u);
    const int32_t in_rows = is_swiglu ? (2 * H) : H;
    o.mlp_in_w   = put(static_cast<size_t>(in_rows) * D);
    o.mlp_in_sw  = put(static_cast<size_t>(in_rows) * 4u);
    if (has_mlp_bias) o.mlp_in_b = put(static_cast<size_t>(in_rows) * 4u);
    o.mlp_out_w  = put(static_cast<size_t>(D) * H);
    o.mlp_out_sw = put(static_cast<size_t>(D) * 4u);
    if (has_mlp_bias) o.mlp_out_b = put(static_cast<size_t>(D) * 4u);
    return o;
}

static BlockLayout compute_block_layout(int32_t D, int32_t H, bool shared, bool is_swiglu, bool has_mlp_bias) {
    BlockLayout bl{};
    bl.shared = shared;
    bl.is_swiglu = is_swiglu;
    bl.has_mlp_bias = has_mlp_bias;
    size_t cur = 0u;
    bl.vid = compute_branch_offsets(cur, D, H, is_swiglu, has_mlp_bias);
    if (!shared) bl.txt = compute_branch_offsets(cur, D, H, is_swiglu, has_mlp_bias);
    else         bl.txt = bl.vid;
    bl.total_bytes = align_up(cur);
    return bl;
}

static bool copy_tensor_f32(const uint8_t* fd, uint64_t db,
                            const std::unordered_map<std::string, fdit::StTensorInfo>& tm,
                            const std::string& name, size_t n, float* dst) {
    auto it = tm.find(name);
    if (it == tm.end()) return false;
    const auto& ti = it->second;
    const size_t bs = dt_bytes(ti.dtype);
    const uint64_t n64 = static_cast<uint64_t>(n);
    if (bs < 2u || ti.end < ti.begin || n64 > UINT64_MAX / static_cast<uint64_t>(bs) ||
        (ti.end - ti.begin) != n64 * static_cast<uint64_t>(bs)) {
        return false;
    }
    const uint8_t* src = fd + db + ti.begin;
    if (ti.dtype == "F32") {
        memcpy(dst, src, n * 4u);
    } else {
        for (size_t i = 0; i < n; ++i) dst[i] = read_f32(src, ti.dtype, i);
    }
    return true;
}

static bool copy_tensor_i8(const uint8_t* fd, uint64_t db,
                           const std::unordered_map<std::string, fdit::StTensorInfo>& tm,
                           const std::string& name, size_t n, int8_t* dst) {
    auto it = tm.find(name);
    if (it == tm.end()) return false;
    const auto& ti = it->second;
    if (ti.dtype != "I8" || ti.end < ti.begin || (ti.end - ti.begin) != static_cast<uint64_t>(n)) return false;
    memcpy(dst, fd + db + ti.begin, n);
    return true;
}

static bool pack_branch(uint8_t* slab, const BranchOffsets& o,
                        const uint8_t* fd, uint64_t db,
                        const std::unordered_map<std::string, fdit::StTensorInfo>& tm,
                        int32_t blk_idx, const char* tag,
                        int32_t D, int32_t H, bool is_swiglu, bool has_mlp_bias) {
    const std::string bp = "blocks." + std::to_string(blk_idx) + ".";
    const std::string tg(tag);
    auto f32 = [&](const std::string& k, size_t n, size_t off) {
        return copy_tensor_f32(fd, db, tm, bp + k, n, reinterpret_cast<float*>(slab + off));
    };
    auto i8 = [&](const std::string& k, size_t n, size_t off) {
        return copy_tensor_i8(fd, db, tm, bp + k, n, reinterpret_cast<int8_t*>(slab + off));
    };

    if (!f32("ada." + tg + ".attn_shift", D, o.attn_shift)) return false;
    if (!f32("ada." + tg + ".attn_scale", D, o.attn_scale)) return false;
    if (!f32("ada." + tg + ".attn_gate",  D, o.attn_gate))  return false;
    if (!f32("ada." + tg + ".mlp_shift",  D, o.mlp_shift))  return false;
    if (!f32("ada." + tg + ".mlp_scale",  D, o.mlp_scale))  return false;
    if (!f32("ada." + tg + ".mlp_gate",   D, o.mlp_gate))   return false;
    if (!f32("attn.norm_q." + tg + ".weight", kHeadDim, o.norm_q)) return false;
    if (!f32("attn.norm_k." + tg + ".weight", kHeadDim, o.norm_k)) return false;

    if (!i8 ("attn.proj_qkv." + tg + ".weight",       static_cast<size_t>(3 * D) * D, o.qkv_w))  return false;
    if (!f32("attn.proj_qkv." + tg + ".weight_scale", static_cast<size_t>(3 * D),     o.qkv_sw)) return false;
    if (!i8 ("attn.proj_out." + tg + ".weight",       static_cast<size_t>(D) * D,     o.out_w))  return false;
    if (!f32("attn.proj_out." + tg + ".weight_scale", static_cast<size_t>(D),         o.out_sw)) return false;
    if (!f32("attn.proj_out." + tg + ".bias",         static_cast<size_t>(D),         o.out_b))  return false;

    if (is_swiglu) {
        /* Fused [gate | up] row concat -> single GEMM + fdit_swiglu_convrot_quant_i8_bf16! */
        const size_t mat_n = static_cast<size_t>(H) * D;
        if (!i8 ("mlp." + tg + ".proj_in_gate.weight",       mat_n, o.mlp_in_w))          return false;
        if (!i8 ("mlp." + tg + ".proj_in.weight",            mat_n, o.mlp_in_w + mat_n))  return false;
        if (!f32("mlp." + tg + ".proj_in_gate.weight_scale", H,     o.mlp_in_sw))         return false;
        if (!f32("mlp." + tg + ".proj_in.weight_scale",      H,     o.mlp_in_sw + static_cast<size_t>(H) * 4u)) return false;
    } else {
        if (!i8 ("mlp." + tg + ".proj_in.weight",       static_cast<size_t>(H) * D, o.mlp_in_w))  return false;
        if (!f32("mlp." + tg + ".proj_in.weight_scale", static_cast<size_t>(H),     o.mlp_in_sw)) return false;
        if (has_mlp_bias && !f32("mlp." + tg + ".proj_in.bias", static_cast<size_t>(H), o.mlp_in_b)) return false;
    }
    if (!i8 ("mlp." + tg + ".proj_out.weight",       static_cast<size_t>(D) * H, o.mlp_out_w))  return false;
    if (!f32("mlp." + tg + ".proj_out.weight_scale", static_cast<size_t>(D),     o.mlp_out_sw)) return false;
    if (has_mlp_bias && !f32("mlp." + tg + ".proj_out.bias", static_cast<size_t>(D), o.mlp_out_b)) return false;
    return true;
}

/* Exact CPU FP32 TimeEmbedding (M=1, saves ~130 MiB VRAM vs storing emb_in on GPU!). */
struct HostTimeEmb {
    int32_t dim = 0;
    std::vector<float> w_in, b_in;   /* [dim, 256], [dim] */
    std::vector<float> w_hid, b_hid; /* [dim, dim], [dim] */
    std::vector<uint16_t> w_out_f16; /* [6*dim, dim] kept as F16 on host to save RAM */
    std::string w_out_dt;
    std::vector<float> b_out;        /* [6*dim] */
    bool has_cache = false;
    float cached_t = 0.0f;
    std::vector<float> cached_emb;   /* [6*dim] */

    void eval(float timestep, std::vector<float>& out) {
        if (has_cache && cached_t == timestep) {
            out = cached_emb;
            return;
        }
        constexpr int32_t half = kSinDim / 2; /* 128 */
        float sin_emb[kSinDim];
        /* get_timestep_embedding(256, flip_sin_to_cos=False, downscale_freq_shift=0) */
        const double lscale = log(10000.0) / static_cast<double>(half);
        for (int32_t i = 0; i < half; ++i) {
            const float freq = static_cast<float>(exp(-static_cast<double>(i) * lscale));
            const float ang = timestep * freq;
            sin_emb[i]        = sinf(ang);
            sin_emb[half + i] = cosf(ang);
        }
        std::vector<float> h1(static_cast<size_t>(dim)), h2(static_cast<size_t>(dim));
        for (int32_t o = 0; o < dim; ++o) {
            const float* wr = w_in.data() + static_cast<size_t>(o) * kSinDim;
            float acc = b_in[o];
            for (int32_t k = 0; k < kSinDim; ++k) acc += wr[k] * sin_emb[k];
            h1[o] = acc / (1.0f + expf(-acc)); /* SiLU */
        }
        for (int32_t o = 0; o < dim; ++o) {
            const float* wr = w_hid.data() + static_cast<size_t>(o) * dim;
            float acc = b_hid[o];
            for (int32_t k = 0; k < dim; ++k) acc += wr[k] * h1[k];
            h2[o] = acc / (1.0f + expf(-acc)); /* SiLU */
        }
        const int32_t out_d = 6 * dim;
        cached_emb.resize(static_cast<size_t>(out_d));
        const bool is_bf16 = (w_out_dt == "BF16");
        for (int32_t o = 0; o < out_d; ++o) {
            const uint16_t* wr = w_out_f16.data() + static_cast<size_t>(o) * dim;
            float acc = b_out[o];
            if (is_bf16) {
                for (int32_t k = 0; k < dim; ++k) acc += host_bf16_to_f32(wr[k]) * h2[k];
            } else {
                for (int32_t k = 0; k < dim; ++k) acc += host_f16_to_f32(wr[k]) * h2[k];
            }
            cached_emb[o] = acc;
        }
        cached_t = timestep;
        has_cache = true;
        out = cached_emb;
    }
};

/* ============================================================================
 * Fast Exact IEEE-754 Float 4-Pass 8-Bit Radix Sort (for CIELAB quantile match)
 * ============================================================================ */

static inline uint32_t f32_to_sort_key(float v) {
    if (v == 0.0f) v = 0.0f; /* canonicalize -0.0f -> +0.0f */
    uint32_t u = 0u;
    memcpy(&u, &v, 4u);
    const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

static inline float sort_key_to_f32(uint32_t k) {
    const uint32_t mask = (k & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    uint32_t u = k ^ mask;
    float v = 0.0f;
    memcpy(&v, &u, 4u);
    return v;
}

static void radix_sort_keys_only(std::vector<uint32_t>& keys) {
    const size_t n = keys.size();
    if (n <= 1u) return;
    std::vector<uint32_t> tmp(n);
    uint32_t* src = keys.data();
    uint32_t* dst = tmp.data();
    for (int shift = 0; shift < 32; shift += 8) {
        size_t cnt[256] = {0};
        for (size_t i = 0; i < n; ++i) ++cnt[(src[i] >> shift) & 0xFFu];
        size_t sum = 0u;
        for (int b = 0; b < 256; ++b) { size_t c = cnt[b]; cnt[b] = sum; sum += c; }
        for (size_t i = 0; i < n; ++i) dst[cnt[(src[i] >> shift) & 0xFFu]++] = src[i];
        std::swap(src, dst);
    }
}

static void radix_sort_pairs_u32(std::vector<uint32_t>& keys, std::vector<uint32_t>& vals) {
    const size_t n = keys.size();
    if (n <= 1u) return;
    std::vector<uint32_t> tk(n), tv(n);
    uint32_t *sk = keys.data(), *dk = tk.data();
    uint32_t *sv = vals.data(), *dv = tv.data();
    for (int shift = 0; shift < 32; shift += 8) {
        size_t cnt[256] = {0};
        for (size_t i = 0; i < n; ++i) ++cnt[(sk[i] >> shift) & 0xFFu];
        size_t sum = 0u;
        for (int b = 0; b < 256; ++b) { size_t c = cnt[b]; cnt[b] = sum; sum += c; }
        for (size_t i = 0; i < n; ++i) {
            const size_t pos = cnt[(sk[i] >> shift) & 0xFFu]++;
            dk[pos] = sk[i];
            dv[pos] = sv[i];
        }
        std::swap(sk, dk);
        std::swap(sv, dv);
    }
}

/* Exact quantile histogram match (matches color_fix.py:_histogram_matching_channel).
 * For n == n_ref: out[src_idx[rank]] = ref_sorted[rank] (no separate argsort needed!). */
static void histogram_match_channel_inplace(float* src, const float* ref, size_t n, float blend_orig) {
    if (n == 0u) return;
    std::vector<uint32_t> rk(n);
    for (size_t i = 0; i < n; ++i) rk[i] = f32_to_sort_key(ref[i]);
    radix_sort_keys_only(rk);

    if (n <= static_cast<size_t>(UINT32_MAX)) {
        std::vector<uint32_t> sk(n), si(n);
        for (size_t i = 0; i < n; ++i) {
            sk[i] = f32_to_sort_key(src[i]);
            si[i] = static_cast<uint32_t>(i);
        }
        radix_sort_pairs_u32(sk, si);
        if (blend_orig <= 0.0f) {
            for (size_t r = 0; r < n; ++r) src[si[r]] = sort_key_to_f32(rk[r]);
        } else {
            const float bw = 1.0f - blend_orig;
            for (size_t r = 0; r < n; ++r) {
                const size_t p = si[r];
                src[p] = src[p] * blend_orig + sort_key_to_f32(rk[r]) * bw;
            }
        }
    } else {
        std::vector<size_t> si(n);
        for (size_t i = 0; i < n; ++i) si[i] = i;
        std::sort(si.begin(), si.end(), [&](size_t a, size_t b) {
            return f32_to_sort_key(src[a]) < f32_to_sort_key(src[b]);
        });
        const float bw = 1.0f - blend_orig;
        for (size_t r = 0; r < n; ++r) {
            const size_t p = si[r];
            src[p] = (blend_orig <= 0.0f) ? sort_key_to_f32(rk[r]) : (src[p] * blend_orig + sort_key_to_f32(rk[r]) * bw);
        }
    }
}

/* Strip-wise GPU 5-level a-trous wavelet reconstruction: O(W * strip_h) VRAM even at 16K! */
static int32_t run_wavelet_gpu(
    const float* content_nchw,
    const float* style_nchw,
    int32_t H,
    int32_t W,
    float* out_nchw,
    cudaStream_t stream)
{
    const int32_t max_safe_r = std::max(1, std::min(H, W) / 8);
    int32_t radii[kWaveletLevels];
    int32_t halo = 0;
    for (int i = 0; i < kWaveletLevels; ++i) {
        radii[i] = std::min(1 << i, max_safe_r);
        halo += radii[i];
    }
    const size_t plane = static_cast<size_t>(H) * W;
    /* Keep strip buffer <= ~16 MiB per plane (4 planes = 64 MiB total max!) and grd.y <= 65535. */
    const int32_t grid_y_cap = std::max(1, 65535 * 8 - 2 * halo);
    int32_t max_strip_rows = std::max(64, static_cast<int32_t>((4u * 1024u * 1024u) / std::max(1, W)));
    if (max_strip_rows > grid_y_cap) max_strip_rows = grid_y_cap;
    const int32_t strip_core = std::min(H, max_strip_rows);
    const int32_t max_sh = std::min(H, strip_core + 2 * halo);
    const size_t buf_elems = static_cast<size_t>(max_sh) * W;

    /* For in-place multi-strip mode (out == content), preserve unmodified bottom `halo` rows
     * before D2H overwrites them so the next strip's top halo stays exact! */
    const bool in_place_multi = (out_nchw == content_nchw) && (H > strip_core) && (halo > 0);
    std::vector<float> halo_prev, halo_next;
    if (in_place_multi) {
        const size_t halo_elems = static_cast<size_t>(halo) * static_cast<size_t>(W);
        halo_prev.resize(halo_elems);
        halo_next.resize(halo_elems);
    }

    float *d_a = nullptr, *d_b = nullptr, *d_orig = nullptr, *d_lowc = nullptr;
    if (cudaMalloc(&d_a,    buf_elems * 4u) != cudaSuccess ||
        cudaMalloc(&d_b,    buf_elems * 4u) != cudaSuccess ||
        cudaMalloc(&d_orig, buf_elems * 4u) != cudaSuccess ||
        cudaMalloc(&d_lowc, buf_elems * 4u) != cudaSuccess) {
        cudaFree(d_a); cudaFree(d_b); cudaFree(d_orig); cudaFree(d_lowc);
        return FDIT_SVR2_ERR_OOM;
    }

    const dim3 blk(32, 8);
    cudaError_t ce = cudaSuccess;
    for (int32_t ch = 0; ch < 3 && ce == cudaSuccess; ++ch) {
        const float* cp = content_nchw + ch * plane;
        const float* sp = style_nchw   + ch * plane;
        float*       op = out_nchw     + ch * plane;

        for (int32_t y0 = 0; y0 < H && ce == cudaSuccess; y0 += strip_core) {
            const int32_t y1 = std::min(H, y0 + strip_core);
            const int32_t sy0 = std::max(0, y0 - halo);
            const int32_t sy1 = std::min(H, y1 + halo);
            const int32_t sh = sy1 - sy0;
            const size_t s_elems = static_cast<size_t>(sh) * W;
            const dim3 grd(static_cast<uint32_t>((W + 31) / 32), static_cast<uint32_t>((sh + 7) / 8));

            /* Blur content strip 5 levels (replicate border at sy0==0 / sy1==H is exact). */
            const int32_t top_n = y0 - sy0;
            if (in_place_multi && top_n > 0) {
                const size_t top_elems = static_cast<size_t>(top_n) * W;
                const size_t rem_elems = static_cast<size_t>(sy1 - y0) * W;
                ce = cudaMemcpyAsync(d_orig, halo_prev.data(), top_elems * 4u, cudaMemcpyHostToDevice, stream);
                if (ce == cudaSuccess) {
                    ce = cudaMemcpyAsync(d_orig + top_elems, cp + static_cast<size_t>(y0) * W,
                                         rem_elems * 4u, cudaMemcpyHostToDevice, stream);
                }
            } else {
                ce = cudaMemcpyAsync(d_orig, cp + static_cast<size_t>(sy0) * W,
                                     s_elems * 4u, cudaMemcpyHostToDevice, stream);
            }
            if (ce != cudaSuccess) break;

            if (in_place_multi && y1 < H) {
                /* strip_core >= 64 > max(halo)=31, so [y1 - halo, y1) lies inside unmodified [y0, y1). */
                const int32_t save_n = std::min(halo, y1 - y0);
                memcpy(halo_next.data(), cp + static_cast<size_t>(y1 - save_n) * W,
                       static_cast<size_t>(save_n) * W * sizeof(float));
            }

            ce = cudaMemcpyAsync(d_a, d_orig, s_elems * 4u, cudaMemcpyDeviceToDevice, stream);
            if (ce != cudaSuccess) break;
            for (int lv = 0; lv < kWaveletLevels; ++lv) {
                svr2_wavelet_blur_h_kernel<<<grd, blk, 0, stream>>>(d_a, d_b, sh, W, radii[lv]);
                svr2_wavelet_blur_v_kernel<<<grd, blk, 0, stream>>>(d_b, d_a, sh, W, radii[lv]);
            }
            ce = cudaGetLastError();
            if (ce != cudaSuccess) break;
            std::swap(d_lowc, d_a);

            /* Blur style strip 5 levels. */
            ce = cudaMemcpyAsync(d_a, sp + static_cast<size_t>(sy0) * W, s_elems * 4u, cudaMemcpyHostToDevice, stream);
            if (ce != cudaSuccess) break;
            for (int lv = 0; lv < kWaveletLevels; ++lv) {
                svr2_wavelet_blur_h_kernel<<<grd, blk, 0, stream>>>(d_a, d_b, sh, W, radii[lv]);
                svr2_wavelet_blur_v_kernel<<<grd, blk, 0, stream>>>(d_b, d_a, sh, W, radii[lv]);
            }
            ce = cudaGetLastError();
            if (ce != cudaSuccess) break;

            /* Reconstruct core rows [y0, y1). */
            const size_t core_off = static_cast<size_t>(y0 - sy0) * W;
            const size_t core_n   = static_cast<size_t>(y1 - y0) * W;
            svr2_wavelet_reconstruct_kernel<<<static_cast<uint32_t>((core_n + 255u) / 256u), 256, 0, stream>>>(
                d_orig + core_off, d_lowc + core_off, d_a + core_off, d_b, core_n);
            ce = cudaGetLastError();
            if (ce != cudaSuccess) break;
            ce = cudaMemcpyAsync(op + static_cast<size_t>(y0) * W, d_b, core_n * 4u, cudaMemcpyDeviceToHost, stream);
            if (ce != cudaSuccess) break;
            if (in_place_multi) {
                /* Drain H2D(halo_prev) & D2H(op) before swapping/reusing strip halo buffers. */
                ce = cudaStreamSynchronize(stream);
                if (ce != cudaSuccess) break;
                halo_prev.swap(halo_next);
            }
        }
    }
    const cudaError_t sync_ce = cudaStreamSynchronize(stream);
    if (ce == cudaSuccess) ce = sync_ce;
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_orig); cudaFree(d_lowc);
    return (ce == cudaSuccess) ? FDIT_SVR2_OK : FDIT_SVR2_ERR_CUDA;
}

/* FD-W32a Speed-of-Light strip-wise GPU wavelet: the exact linearity identity
 * content - F(content) + F(style) == content + F(style - content) lets the HOST
 * build each strip's diff = style - content once (handling in_place_multi top
 * halo_prev rows), so ONLY the diff crosses PCIe (-33% vs shipping content+style)
 * into a TWO-buffer pool [d_a | d_b] (-33% VRAM vs the legacy four allocations).
 * Five fused SMEM 2D a-trous levels ping-pong a->b->a->b->a leaving F(diff) in d_b
 * core rows; the D2H ships only those core rows and the host applies
 * op = clamp11_safe(content + F(diff)) -- no sub kernel, no reconstruct launch.
 * In-place multi-strip halo safety (halo_prev/halo_next) is preserved exactly. */
static int32_t run_wavelet_gpu_sol(
    const float* content_nchw,
    const float* style_nchw,
    int32_t H,
    int32_t W,
    float* out_nchw,
    cudaStream_t stream)
{
    const int32_t max_safe_r = std::max(1, std::min(H, W) / 8);
    int32_t radii[kWaveletLevels];
    int32_t halo = 0;
    for (int i = 0; i < kWaveletLevels; ++i) {
        radii[i] = std::min(1 << i, max_safe_r);
        halo += radii[i];
    }
    const size_t plane = static_cast<size_t>(H) * W;
    /* Keep strip buffer <= ~16 MiB per plane (3 planes pooled = 48 MiB max!) and grd.y <= 65535. */
    const int32_t grid_y_cap = std::max(1, 65535 * 8 - 2 * halo);
    int32_t max_strip_rows = std::max(64, static_cast<int32_t>((4u * 1024u * 1024u) / std::max(1, W)));
    if (max_strip_rows > grid_y_cap) max_strip_rows = grid_y_cap;
    const int32_t strip_core = std::min(H, max_strip_rows);
    const int32_t max_sh = std::min(H, strip_core + 2 * halo);
    const size_t buf_elems = static_cast<size_t>(max_sh) * W;
    const size_t pad_elems = (buf_elems + 3u) & ~static_cast<size_t>(3); /* float4-aligned pool offsets */

    /* For in-place multi-strip mode (out == content), preserve unmodified bottom `halo` rows
     * before D2H overwrites them so the next strip's top halo stays exact! */
    const bool in_place_multi = (out_nchw == content_nchw) && (H > strip_core) && (halo > 0);
    std::vector<float> halo_prev, halo_next;
    if (in_place_multi) {
        const size_t halo_elems = static_cast<size_t>(halo) * static_cast<size_t>(W);
        halo_prev.resize(halo_elems);
        halo_next.resize(halo_elems);
    }

    /* Single pooled allocation: [d_a | d_b] -- one cudaMalloc, two strip buffers only! */
    float* pool = nullptr;
    if (cudaMalloc(&pool, pad_elems * 2u * sizeof(float)) != cudaSuccess) return FDIT_SVR2_ERR_OOM;
    float* d_a = pool;
    float* d_b = pool + pad_elems;

    /* One uninitialized host staging buffer reused for BOTH the H2D diff strip and the
     * D2H F(diff) core rows across every channel & strip: zero per-strip malloc /
     * zero-fill overhead (buf_elems >= s_elems always). */
    std::unique_ptr<float[]> diff(new float[buf_elems]);

    cudaError_t ce = cudaSuccess;
    for (int32_t ch = 0; ch < 3 && ce == cudaSuccess; ++ch) {
        const float* cp = content_nchw + ch * plane;
        const float* sp = style_nchw   + ch * plane;
        float*       op = out_nchw     + ch * plane;

        for (int32_t y0 = 0; y0 < H && ce == cudaSuccess; y0 += strip_core) {
            const int32_t y1 = std::min(H, y0 + strip_core);
            const int32_t sy0 = std::max(0, y0 - halo);
            const int32_t sy1 = std::min(H, y1 + halo);
            const int32_t sh = sy1 - sy0;
            const size_t s_elems = static_cast<size_t>(sh) * W;

            /* Host-side strip diff = style - content (exact linearity identity);
             * in_place_multi splices the saved top halo_prev rows before they are
             * overwritten by the upcoming host epilogue into op. */
            const int32_t top_n = y0 - sy0;
            const float* spb = sp + static_cast<size_t>(sy0) * W;
            const float* cpb = cp + static_cast<size_t>(sy0) * W;
            float* diffp = diff.get();
            if (in_place_multi && top_n > 0) {
                /* Top halo rows: content comes from halo_prev (unmodified), style is intact. */
                const size_t split = static_cast<size_t>(top_n) * W;
                for (size_t i = 0; i < split; ++i) diffp[i] = spb[i] - halo_prev[i];
                for (size_t i = split; i < s_elems; ++i) diffp[i] = spb[i] - cpb[i];
            } else {
                for (size_t i = 0; i < s_elems; ++i) diffp[i] = spb[i] - cpb[i];
            }

            if (in_place_multi && y1 < H) {
                /* strip_core >= 64 > max(halo)=31, so [y1 - halo, y1) lies inside unmodified [y0, y1). */
                const int32_t save_n = std::min(halo, y1 - y0);
                memcpy(halo_next.data(), cp + static_cast<size_t>(y1 - save_n) * W,
                       static_cast<size_t>(save_n) * W * sizeof(float));
            }

            /* ONLY the diff strip crosses PCIe (-33% vs content+style). */
            ce = cudaMemcpyAsync(d_a, diffp, s_elems * sizeof(float), cudaMemcpyHostToDevice, stream);
            if (ce != cudaSuccess) break;

            /* 5 fused 2D a-trous levels; parity ping-pong a->b->a->b->a leaves F(diff)
             * in d_b. Levels 0..3 blur the full strip; level 4 covers ONLY the core
             * rows [y0 - sy0, y1 - sy0). */
            for (int lv = 0; lv < kWaveletLevels && ce == cudaSuccess; ++lv) {
                float* srcb = (lv & 1) ? d_b : d_a;
                float* dstb = (lv & 1) ? d_a : d_b;
                const bool last = (lv == kWaveletLevels - 1);
                const int32_t out_y0 = last ? (y0 - sy0) : 0;
                const int32_t out_nr = last ? (y1 - y0) : sh;
                const dim3 grd(static_cast<uint32_t>((W + 31) / 32), static_cast<uint32_t>((out_nr + 7) / 8));
                svr2_wavelet_2d_sol_kernel<<<grd, dim3(32, 8), 0, stream>>>(
                    srcb, dstb, sh, W, radii[lv], out_y0, out_nr);
                ce = cudaGetLastError();
            }
            if (ce != cudaSuccess) break;

            /* D2H only the core rows of F(diff) from d_b, then host-side clamped epilogue. */
            const size_t core_off = static_cast<size_t>(y0 - sy0) * W;
            const size_t core_n   = static_cast<size_t>(y1 - y0) * W;
            ce = cudaMemcpyAsync(diffp, d_b + core_off, core_n * sizeof(float), cudaMemcpyDeviceToHost, stream);
            if (ce != cudaSuccess) break;
            ce = cudaStreamSynchronize(stream); /* drain before the host reads diffp */
            if (ce != cudaSuccess) break;
            {
                const float* cptr = cp + static_cast<size_t>(y0) * W;
                float* optr = op + static_cast<size_t>(y0) * W;
                for (size_t i = 0; i < core_n; ++i) optr[i] = clamp11_safe(cptr[i] + diffp[i]);
            }
            if (in_place_multi) halo_prev.swap(halo_next); /* stream already drained above */
        }
    }
    const cudaError_t sync_ce = cudaStreamSynchronize(stream);
    if (ce == cudaSuccess) ce = sync_ce;
    cudaFree(pool);
    return (ce == cudaSuccess) ? FDIT_SVR2_OK : FDIT_SVR2_ERR_CUDA;
}

static inline void rgb01_to_lab(float r, float g, float b, float& L, float& a, float& lb) {
    const float rl = (r > 0.04045f) ? powf((r + 0.055f) / 1.055f, 2.4f) : (r / 12.92f);
    const float gl = (g > 0.04045f) ? powf((g + 0.055f) / 1.055f, 2.4f) : (g / 12.92f);
    const float bl = (b > 0.04045f) ? powf((b + 0.055f) / 1.055f, 2.4f) : (b / 12.92f);
    const float x = (0.4124564f * rl + 0.3575761f * gl + 0.1804375f * bl) / kD65X;
    const float y = (0.2126729f * rl + 0.7151522f * gl + 0.0721750f * bl);
    const float z = (0.0193339f * rl + 0.1191920f * gl + 0.9503041f * bl) / kD65Z;
    constexpr float eps3 = kLabDelta * kLabDelta * kLabDelta;
    const float fx = (x > eps3) ? cbrtf(x) : ((kLabKappa * x + 16.0f) / 116.0f);
    const float fy = (y > eps3) ? cbrtf(y) : ((kLabKappa * y + 16.0f) / 116.0f);
    const float fz = (z > eps3) ? cbrtf(z) : ((kLabKappa * z + 16.0f) / 116.0f);
    L  = 116.0f * fy - 16.0f;
    a  = 500.0f * (fx - fy);
    lb = 200.0f * (fy - fz);
}

static inline void lab_to_rgb01(float L, float a, float lb, float& r, float& g, float& b) {
    const float fy = (L + 16.0f) / 116.0f;
    const float fx = a / 500.0f + fy;
    const float fz = fy - lb / 200.0f;
    const float x = ((fx > kLabDelta) ? (fx * fx * fx) : ((116.0f * fx - 16.0f) / kLabKappa)) * kD65X;
    const float y = ((fy > kLabDelta) ? (fy * fy * fy) : ((116.0f * fy - 16.0f) / kLabKappa));
    const float z = ((fz > kLabDelta) ? (fz * fz * fz) : ((116.0f * fz - 16.0f) / kLabKappa)) * kD65Z;
    const float rl =  3.2404542f * x - 1.5371385f * y - 0.4985314f * z;
    const float gl = -0.9692660f * x + 1.8760108f * y + 0.0415560f * z;
    const float bl =  0.0556434f * x - 0.2040259f * y + 1.0572252f * z;
    auto enc = [](float c) -> float {
        float s = (c > 0.0031308f) ? (1.055f * powf(std::max(0.0f, c), 1.0f / 2.4f) - 0.055f) : (12.92f * c);
        return std::min(1.0f, std::max(0.0f, s));
    };
    r = enc(rl); g = enc(gl); b = enc(bl);
}

/* FD-W32a Speed-of-Light AdaIN: the single-pass E[X^2]-E[X]^2 GPU stats suffered
 * catastrophic cancellation on huge-magnitude inputs (3e38f sanitize) AND were
 * PCIe-bound at 4MP, so the SoL path runs the EXACT legacy two-pass FP64 math
 * (mean, then sum((x-cm)^2), eps=1e-5 -> bit-exact scale/shift, non-finite x
 * sanitized to 0.0f before scale+shift) on THREE concurrent std::thread channels
 * writing disjoint out slices: 0 B VRAM, 0 PCIe, exception-safe join-before-rethrow. */
static int32_t run_adain_cpu_sol(
    const float* content_nchw,
    const float* style_nchw,
    int32_t H,
    int32_t W,
    float* out_nchw,
    cudaStream_t stream)
{
    (void)stream; /* pure CPU path: no device traffic at all */
    constexpr double eps = 1e-5;
    const size_t plane = static_cast<size_t>(H) * static_cast<size_t>(W);

    std::vector<std::thread> th;
    std::vector<std::exception_ptr> errs(3);
    auto chan = [&](int32_t ch) {
        try {
            const float* cp = content_nchw + static_cast<size_t>(ch) * plane;
            const float* sp = style_nchw   + static_cast<size_t>(ch) * plane;
            float*       op = out_nchw     + static_cast<size_t>(ch) * plane;
            double cm = 0.0, sm = 0.0;
            for (size_t i = 0; i < plane; ++i) {
                const float cv_f = cp[i];
                const float sv_f = sp[i];
                cm += std::isfinite(cv_f) ? static_cast<double>(cv_f) : 0.0;
                sm += std::isfinite(sv_f) ? static_cast<double>(sv_f) : 0.0;
            }
            cm /= static_cast<double>(plane);
            sm /= static_cast<double>(plane);
            if (!std::isfinite(cm)) cm = 0.0;
            if (!std::isfinite(sm)) sm = 0.0;
            double cv = 0.0, sv = 0.0;
            for (size_t i = 0; i < plane; ++i) {
                const float cv_f = cp[i];
                const float sv_f = sp[i];
                const double dc = (std::isfinite(cv_f) ? static_cast<double>(cv_f) : 0.0) - cm;
                const double ds = (std::isfinite(sv_f) ? static_cast<double>(sv_f) : 0.0) - sm;
                cv += dc * dc;
                sv += ds * ds;
            }
            const double cvar = (std::isfinite(cv) && cv >= 0.0) ? (cv / static_cast<double>(plane)) : 0.0;
            const double svar = (std::isfinite(sv) && sv >= 0.0) ? (sv / static_cast<double>(plane)) : 0.0;
            const double cstd = sqrt(cvar + eps);
            const double sstd = sqrt(svar + eps);
            const double ratio = (std::isfinite(cstd) && std::isfinite(sstd) && cstd > 0.0) ? (sstd / cstd) : 1.0;
            const float scale = std::isfinite(ratio) ? static_cast<float>(ratio) : 1.0f;
            const double sh_d = sm - cm * ratio;
            const float shift = std::isfinite(sh_d) ? static_cast<float>(sh_d) : 0.0f;
            for (size_t i = 0; i < plane; ++i) {
                const float x = std::isfinite(cp[i]) ? cp[i] : 0.0f;
                op[i] = clamp11_safe(x * scale + shift);
            }
        } catch (...) { errs[ch] = std::current_exception(); }
    };
    try {
        th.emplace_back(chan, 0);
        th.emplace_back(chan, 1);
        th.emplace_back(chan, 2);
    } catch (...) {
        for (auto& t : th) if (t.joinable()) t.join();
        throw;
    }
    for (auto& t : th) t.join();
    for (const auto& e : errs) if (e) std::rethrow_exception(e);
    return FDIT_SVR2_OK;
}

/* Run the 2-or-3 independent histogram-match channels concurrently with std::thread.
 * Exception-safe: every worker stores its exception_ptr into a pre-sized slot and ALL
 * threads join before any rethrow, so std::terminate can NEVER trigger (even if a
 * thread constructor itself throws bad_alloc). */
static void svr2_histogram_match_parallel(
    std::vector<float>& ca, const std::vector<float>& sa,
    std::vector<float>& cb, const std::vector<float>& sb,
    std::vector<float>& cL, const std::vector<float>& sL,
    size_t plane, float lw)
{
    std::vector<std::thread> th;
    std::vector<std::exception_ptr> errs(3);
    try {
        th.emplace_back([&]() {
            try { histogram_match_channel_inplace(ca.data(), sa.data(), plane, 0.0f); }
            catch (...) { errs[0] = std::current_exception(); }
        });
        th.emplace_back([&]() {
            try { histogram_match_channel_inplace(cb.data(), sb.data(), plane, 0.0f); }
            catch (...) { errs[1] = std::current_exception(); }
        });
        if (lw < 1.0f) {
            th.emplace_back([&]() {
                try { histogram_match_channel_inplace(cL.data(), sL.data(), plane, lw); }
                catch (...) { errs[2] = std::current_exception(); }
            });
        }
    } catch (...) {
        for (auto& t : th) if (t.joinable()) t.join();
        throw;
    }
    for (auto& t : th) t.join();
    for (const auto& e : errs) if (e) std::rethrow_exception(e);
}

/* FD-W32a Speed-of-Light hybrid GPU + parallel-CPU LAB color fix:
 * Step 1 SoL wavelet -> Step 2 GPU sRGB<->D65 CIELAB -> Step 3 concurrent CPU
 * quantile histogram match on a/b(+L) -> Step 4 GPU CIELAB->sRGB epilogue. */
static int32_t run_lab_colorfix_gpu_sol(
    const float* content_nchw,
    const float* style_nchw,
    int32_t H,
    int32_t W,
    float lw,
    float* out_nchw,
    cudaStream_t stream)
{
    const size_t plane = static_cast<size_t>(H) * static_cast<size_t>(W);
    const size_t trip_bytes = 3u * plane * sizeof(float);

    /* Step 1: SoL wavelet reconstruction into the host wav buffer. */
    std::vector<float> wav(3u * plane);
    int32_t rc = run_wavelet_gpu_sol(content_nchw, style_nchw, H, W, wav.data(), stream);
    if (rc != FDIT_SVR2_OK) return rc;

    /* Pooled device memory (ONE cudaMalloc): [style->out | wav | lab_c | lab_s]. */
    float* pool = nullptr;
    if (cudaMalloc(&pool, 12u * plane * sizeof(float)) != cudaSuccess) return FDIT_SVR2_ERR_OOM;
    struct Svr2LabPoolFree { float* p; cudaStream_t s; ~Svr2LabPoolFree() { cudaStreamSynchronize(s); cudaFree(p); } } pf{pool, stream};
    float* d_style = pool;              /* step-2 style input, reused as step-4 out buffer */
    float* d_wav   = pool + 3u * plane; /* step-1 wavelet result */
    float* d_lc    = pool + 6u * plane; /* content L/a/b */
    float* d_ls    = pool + 9u * plane; /* style L/a/b */

    cudaError_t ce = cudaMemcpyAsync(d_style, style_nchw, trip_bytes, cudaMemcpyHostToDevice, stream);
    if (ce == cudaSuccess) ce = cudaMemcpyAsync(d_wav, wav.data(), trip_bytes, cudaMemcpyHostToDevice, stream);
    if (ce != cudaSuccess) return FDIT_SVR2_ERR_CUDA;

    /* Step 2: sRGB -> D65 CIELAB on GPU for BOTH the wavelet result and the style. */
    const dim3 grd(static_cast<uint32_t>((plane + 255u) / 256u));
    svr2_rgb01_to_lab_sol_kernel<<<grd, 256, 0, stream>>>(
        d_wav, d_wav + plane, d_wav + 2u * plane, d_lc, d_lc + plane, d_lc + 2u * plane, plane);
    svr2_rgb01_to_lab_sol_kernel<<<grd, 256, 0, stream>>>(
        d_style, d_style + plane, d_style + 2u * plane, d_ls, d_ls + plane, d_ls + 2u * plane, plane);
    ce = cudaGetLastError();
    if (ce != cudaSuccess) return FDIT_SVR2_ERR_CUDA;

    /* D2H the six LAB planes for CPU quantile histogram matching. */
    std::vector<float> cL(plane), ca(plane), cb(plane), sL(plane), sa(plane), sb(plane);
    ce = cudaMemcpyAsync(cL.data(), d_lc, plane * sizeof(float), cudaMemcpyDeviceToHost, stream);
    if (ce == cudaSuccess) ce = cudaMemcpyAsync(ca.data(), d_lc + plane, plane * sizeof(float), cudaMemcpyDeviceToHost, stream);
    if (ce == cudaSuccess) ce = cudaMemcpyAsync(cb.data(), d_lc + 2u * plane, plane * sizeof(float), cudaMemcpyDeviceToHost, stream);
    if (ce == cudaSuccess) ce = cudaMemcpyAsync(sL.data(), d_ls, plane * sizeof(float), cudaMemcpyDeviceToHost, stream);
    if (ce == cudaSuccess) ce = cudaMemcpyAsync(sa.data(), d_ls + plane, plane * sizeof(float), cudaMemcpyDeviceToHost, stream);
    if (ce == cudaSuccess) ce = cudaMemcpyAsync(sb.data(), d_ls + 2u * plane, plane * sizeof(float), cudaMemcpyDeviceToHost, stream);
    if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
    if (ce != cudaSuccess) return FDIT_SVR2_ERR_CUDA;

    /* Step 3: concurrent quantile histogram match on a, b (+ L when lw < 1). */
    svr2_histogram_match_parallel(ca, sa, cb, sb, cL, sL, plane, lw);

    /* H2D the matched channels back into the d_lc slots (same-stream ordering makes
     * the sync below redundant: the step-4 kernel cannot start before these copies). */
    ce = cudaMemcpyAsync(d_lc, cL.data(), plane * sizeof(float), cudaMemcpyHostToDevice, stream);
    if (ce == cudaSuccess) ce = cudaMemcpyAsync(d_lc + plane, ca.data(), plane * sizeof(float), cudaMemcpyHostToDevice, stream);
    if (ce == cudaSuccess) ce = cudaMemcpyAsync(d_lc + 2u * plane, cb.data(), plane * sizeof(float), cudaMemcpyHostToDevice, stream);
    if (ce != cudaSuccess) return FDIT_SVR2_ERR_CUDA;

    /* Step 4: D65 CIELAB -> sRGB -> [-1,1] on GPU straight into the out buffer. */
    svr2_lab_to_rgb01_sol_kernel<<<grd, 256, 0, stream>>>(
        d_lc, d_lc + plane, d_lc + 2u * plane, d_style, d_style + plane, d_style + 2u * plane, plane);
    ce = cudaGetLastError();
    if (ce == cudaSuccess) ce = cudaMemcpyAsync(out_nchw, d_style, trip_bytes, cudaMemcpyDeviceToHost, stream);
    if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
    return (ce == cudaSuccess) ? FDIT_SVR2_OK : FDIT_SVR2_ERR_CUDA;
}

/* Clamped Mitchell-Netravali (B=1/3, C=1/3) separable resize (RGB8 HWC -> NCHW FP32 [0,1])
 * with scaled support radius r = 2 * max(1, src/dst) (anti-aliased downscaling!) and
 * positive-lobe local [min, max] anti-ringing clamp (ar_strength in [0, 1]). */
static inline float mitchell_netravali(float x) {
    constexpr float B = 1.0f / 3.0f;
    constexpr float C = 1.0f / 3.0f;
    x = fabsf(x);
    if (x >= 2.0f) return 0.0f;
    const float x2 = x * x;
    const float x3 = x2 * x;
    if (x < 1.0f) {
        return ((12.0f - 9.0f * B - 6.0f * C) * x3 +
                (-18.0f + 12.0f * B + 6.0f * C) * x2 +
                (6.0f - 2.0f * B)) * (1.0f / 6.0f);
    }
    return ((-B - 6.0f * C) * x3 +
            (6.0f * B + 30.0f * C) * x2 +
            (-12.0f * B - 48.0f * C) * x +
            (8.0f * B + 24.0f * C)) * (1.0f / 6.0f);
}

static inline float p6_srgb_to_lin_h(float c) {
    if (c <= 0.0f) return 0.0f;
    if (c >= 1.0f) return 1.0f;
    if (c <= 0.04045f) return c * (1.0f / 12.92f);
    return powf((c + 0.055f) * (1.0f / 1.055f), 2.4f);
}

static inline float p6_lin_to_srgb_h(float c) {
    if (c <= 0.0f) return 0.0f;
    if (c >= 1.0f) return 1.0f;
    if (c <= 0.0031308f) return c * 12.92f;
    return 1.055f * powf(c, 1.0f / 2.4f) - 0.055f;
}

static inline bool p6_ptr_overlap(const void* a, size_t na, const void* b, size_t nb) {
    if (!a || !b || na == 0u || nb == 0u) return false;
    const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
    const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
    return (pa < pb) ? (na > static_cast<size_t>(pb - pa))
                     : (nb > static_cast<size_t>(pa - pb));
}

static inline bool p6_safe_mul(size_t a, size_t b, size_t& out) {
    if (a != 0u && b > (std::numeric_limits<size_t>::max)() / a) return false;
    out = a * b;
    return true;
}

/* FD-W32c shared tap-table builder: IDENTICAL arithmetic for the legacy AND the
 * SoL multi-threaded paths (guarantees 0-ULP bit-exact parity by construction). */
struct Svr2ResizeTapTable {
    std::vector<int32_t> start;
    std::vector<int32_t> count;
    std::vector<size_t>  offset;
    std::vector<float>   weights;
};

static void svr2_resize_build_taps(int32_t n_in, int32_t n_out, Svr2ResizeTapTable& tt) {
    const float ratio = static_cast<float>(n_in) / static_cast<float>(n_out);
    const float fscale = std::max(1.0f, ratio);
    const float inv_fs = 1.0f / fscale;
    const float radius = 2.0f * fscale;
    const int32_t max_k = std::min(n_in, static_cast<int32_t>(ceilf(2.0f * radius)) + 2);
    tt.start.resize(static_cast<size_t>(n_out));
    tt.count.resize(static_cast<size_t>(n_out));
    tt.offset.resize(static_cast<size_t>(n_out));
    tt.weights.reserve(static_cast<size_t>(n_out) * static_cast<size_t>(std::max(1, max_k)));
    std::vector<float> row_w;
    for (int32_t i = 0; i < n_out; ++i) {
        const float center = (static_cast<float>(i) + 0.5f) * ratio - 0.5f;
        const int32_t k0_raw = static_cast<int32_t>(floorf(center - radius));
        const int32_t k1_raw = static_cast<int32_t>(ceilf(center + radius));
        const int32_t c0 = std::min(n_in - 1, std::max(0, k0_raw));
        const int32_t c1 = std::min(n_in - 1, std::max(0, k1_raw));
        const int32_t span = c1 - c0 + 1;
        row_w.assign(static_cast<size_t>(span), 0.0f);
        float sum = 0.0f;
        /* Fold OOB clamped border tap weights directly into [0, n_in - 1]. */
        for (int32_t k = k0_raw; k <= k1_raw; ++k) {
            const float w = mitchell_netravali((center - static_cast<float>(k)) * inv_fs);
            if (w == 0.0f) continue;
            const int32_t ck = std::min(n_in - 1, std::max(0, k));
            row_w[static_cast<size_t>(ck - c0)] += w;
            sum += w;
        }
        /* Trim leading & trailing exact-zero taps cleanly. */
        int32_t lo = 0, hi = span - 1;
        while (lo < hi && row_w[static_cast<size_t>(lo)] == 0.0f) ++lo;
        while (hi > lo && row_w[static_cast<size_t>(hi)] == 0.0f) --hi;
        const float inv = (fabsf(sum) > 1e-8f) ? (1.0f / sum) : 1.0f;
        tt.start[static_cast<size_t>(i)] = c0 + lo;
        tt.offset[static_cast<size_t>(i)] = tt.weights.size();
        const int32_t cnt = hi - lo + 1;
        for (int32_t j = lo; j <= hi; ++j) {
            tt.weights.push_back(row_w[static_cast<size_t>(j)] * inv);
        }
        tt.count[static_cast<size_t>(i)] = cnt;
    }
}

/* FD-W32c exception-safe parallel row-stripe runner: splits [0, n_rows) into
 * min(n_threads, n_rows) contiguous stripes; every worker catches into a
 * pre-sized std::vector<std::exception_ptr>; ALL threads join even if
 * emplace_back throws; first worker exception rethrown after join. */
template <typename StripeFn>
static void svr2_resize_run_stripes(int32_t n_rows, uint32_t n_threads, StripeFn&& fn) {
    const uint32_t active = std::min<uint32_t>(n_threads, static_cast<uint32_t>(n_rows));
    if (active <= 1u) { fn(0, n_rows); return; }
    std::vector<std::exception_ptr> errs(active);
    std::vector<std::thread> th;
    th.reserve(active);
    try {
        for (uint32_t t = 0; t < active; ++t) {
            th.emplace_back([&, t]() {
                try {
                    const int64_t base = static_cast<int64_t>(n_rows);
                    const int64_t act  = static_cast<int64_t>(active);
                    const int32_t y0 = static_cast<int32_t>((base * static_cast<int64_t>(t)) / act);
                    const int32_t y1 = static_cast<int32_t>((base * static_cast<int64_t>(t + 1u)) / act);
                    fn(y0, y1);
                } catch (...) {
                    errs[t] = std::current_exception();
                }
            });
        }
    } catch (...) {
        const std::exception_ptr launch_err = std::current_exception();
        for (std::thread& x : th) { if (x.joinable()) x.join(); }
        for (const std::exception_ptr& e : errs) { if (e) std::rethrow_exception(e); }
        std::rethrow_exception(launch_err);
    }
    for (std::thread& x : th) x.join();
    for (const std::exception_ptr& e : errs) { if (e) std::rethrow_exception(e); }
}

/* FD-W32c SoL multi-threaded path (default when !svr2_resize_use_legacy()):
 * identical loop order / arithmetic / ar clamp / [0,1] clamp / sRGB transfer as
 * the legacy single-threaded body -> 0-ULP bit-exact (uint32 bit-identical). */
static void svr2_resize_sol(
    const uint8_t* src, int32_t sw, int32_t sh,
    float* dst_nchw_01, int32_t dw, int32_t dh,
    float ar_strength, bool linear_light)
{
    const size_t total_px = std::max(static_cast<size_t>(sw) * static_cast<size_t>(sh),
                                     static_cast<size_t>(dw) * static_cast<size_t>(dh));
    uint32_t n_threads = std::min<uint32_t>(8u,
                            std::max<uint32_t>(1u, std::thread::hardware_concurrency()));
    if (total_px < 32768u || n_threads <= 1u) n_threads = 1u;

    if (sw == dw && sh == dh) {
        const size_t d_plane = static_cast<size_t>(dw) * static_cast<size_t>(dh);
        svr2_resize_run_stripes(sh, n_threads, [&](int32_t y0, int32_t y1) {
            for (int32_t y = y0; y < y1; ++y) {
                const uint8_t* sr = src + static_cast<size_t>(y) * static_cast<size_t>(sw) * 3u;
                float* o0 = dst_nchw_01 + static_cast<size_t>(y) * static_cast<size_t>(dw);
                float* o1 = o0 + d_plane;
                float* o2 = o1 + d_plane;
                for (int32_t x = 0; x < dw; ++x) {
                    const size_t i3 = static_cast<size_t>(x) * 3u;
                    o0[x] = static_cast<float>(sr[i3 + 0u]) * (1.0f / 255.0f);
                    o1[x] = static_cast<float>(sr[i3 + 1u]) * (1.0f / 255.0f);
                    o2[x] = static_cast<float>(sr[i3 + 2u]) * (1.0f / 255.0f);
                }
            }
        });
        return;
    }

    const float ar = std::min(1.0f, std::max(0.0f, ar_strength));
    float lut[256];
    for (int i = 0; i < 256; ++i) {
        const float s = static_cast<float>(i) * (1.0f / 255.0f);
        lut[i] = linear_light ? p6_srgb_to_lin_h(s) : s;
    }

    Svr2ResizeTapTable tx{}, ty{};
    svr2_resize_build_taps(sw, dw, tx);
    svr2_resize_build_taps(sh, dh, ty);

    /* UNINITIALIZED tmp buffer via unique_ptr<float[]> (eliminates the
     * multi-tens-of-MB zero-fill memset of the legacy std::vector<float>!). */
    std::unique_ptr<float[]> tmp(new float[static_cast<size_t>(sh) * static_cast<size_t>(dw) * 3u]);

    /* Separable horizontal pass across sh row stripes -> tmp [sh, dw, 3]. */
    svr2_resize_run_stripes(sh, n_threads, [&](int32_t y0, int32_t y1) {
        for (int32_t y = y0; y < y1; ++y) {
            const uint8_t* sr = src + static_cast<size_t>(y) * static_cast<size_t>(sw) * 3u;
            float* dr = tmp.get() + static_cast<size_t>(y) * static_cast<size_t>(dw) * 3u;
            for (int32_t x = 0; x < dw; ++x) {
                const int32_t k0 = tx.start[static_cast<size_t>(x)];
                const int32_t cnt = tx.count[static_cast<size_t>(x)];
                const float* w = tx.weights.data() + tx.offset[static_cast<size_t>(x)];
                float r = 0.f, g = 0.f, bl = 0.f;
                float r_lo = 1.f, r_hi = 0.f, g_lo = 1.f, g_hi = 0.f, b_lo = 1.f, b_hi = 0.f;
                bool has_pos = false;
                for (int32_t j = 0; j < cnt; ++j) {
                    const float wk = w[j];
                    if (wk == 0.0f) continue;
                    const int32_t px = std::min(sw - 1, std::max(0, k0 + j));
                    const size_t p3 = static_cast<size_t>(px) * 3u;
                    const float vr = lut[sr[p3 + 0u]];
                    const float vg = lut[sr[p3 + 1u]];
                    const float vb = lut[sr[p3 + 2u]];
                    r  += wk * vr;
                    g  += wk * vg;
                    bl += wk * vb;
                    if (wk > 0.0f) {
                        if (!has_pos) {
                            r_lo = r_hi = vr; g_lo = g_hi = vg; b_lo = b_hi = vb;
                            has_pos = true;
                        } else {
                            r_lo = std::min(r_lo, vr); r_hi = std::max(r_hi, vr);
                            g_lo = std::min(g_lo, vg); g_hi = std::max(g_hi, vg);
                            b_lo = std::min(b_lo, vb); b_hi = std::max(b_hi, vb);
                        }
                    }
                }
                if (has_pos && ar > 0.0f) {
                    const float rc = std::min(r_hi, std::max(r_lo, r));
                    const float gc = std::min(g_hi, std::max(g_lo, g));
                    const float bc = std::min(b_hi, std::max(b_lo, bl));
                    r  += ar * (rc - r);
                    g  += ar * (gc - g);
                    bl += ar * (bc - bl);
                }
                const size_t x3 = static_cast<size_t>(x) * 3u;
                dr[x3 + 0u] = std::min(1.0f, std::max(0.0f, r));
                dr[x3 + 1u] = std::min(1.0f, std::max(0.0f, g));
                dr[x3 + 2u] = std::min(1.0f, std::max(0.0f, bl));
            }
        }
    });

    /* Separable vertical pass across dh row stripes -> dst_nchw_01 [3, dh, dw]. */
    const size_t d_plane = static_cast<size_t>(dw) * static_cast<size_t>(dh);
    svr2_resize_run_stripes(dh, n_threads, [&](int32_t y0, int32_t y1) {
        for (int32_t y = y0; y < y1; ++y) {
            const int32_t k0 = ty.start[static_cast<size_t>(y)];
            const int32_t cnt = ty.count[static_cast<size_t>(y)];
            const float* wy = ty.weights.data() + ty.offset[static_cast<size_t>(y)];
            float* o0 = dst_nchw_01 + static_cast<size_t>(y) * static_cast<size_t>(dw);
            float* o1 = o0 + d_plane;
            float* o2 = o1 + d_plane;
            for (int32_t x = 0; x < dw; ++x) {
                const size_t x3 = static_cast<size_t>(x) * 3u;
                float r = 0.f, g = 0.f, bl = 0.f;
                float r_lo = 1.f, r_hi = 0.f, g_lo = 1.f, g_hi = 0.f, b_lo = 1.f, b_hi = 0.f;
                bool has_pos = false;
                for (int32_t j = 0; j < cnt; ++j) {
                    const float wk = wy[j];
                    if (wk == 0.0f) continue;
                    const int32_t py = std::min(sh - 1, std::max(0, k0 + j));
                    const float* row = tmp.get() + static_cast<size_t>(py) * static_cast<size_t>(dw) * 3u;
                    const float vr = row[x3 + 0u];
                    const float vg = row[x3 + 1u];
                    const float vb = row[x3 + 2u];
                    r  += wk * vr;
                    g  += wk * vg;
                    bl += wk * vb;
                    if (wk > 0.0f) {
                        if (!has_pos) {
                            r_lo = r_hi = vr; g_lo = g_hi = vg; b_lo = b_hi = vb;
                            has_pos = true;
                        } else {
                            r_lo = std::min(r_lo, vr); r_hi = std::max(r_hi, vr);
                            g_lo = std::min(g_lo, vg); g_hi = std::max(g_hi, vg);
                            b_lo = std::min(b_lo, vb); b_hi = std::max(b_hi, vb);
                        }
                    }
                }
                if (has_pos && ar > 0.0f) {
                    const float rc = std::min(r_hi, std::max(r_lo, r));
                    const float gc = std::min(g_hi, std::max(g_lo, g));
                    const float bc = std::min(b_hi, std::max(b_lo, bl));
                    r  += ar * (rc - r);
                    g  += ar * (gc - g);
                    bl += ar * (bc - bl);
                }
                r  = std::min(1.0f, std::max(0.0f, r));
                g  = std::min(1.0f, std::max(0.0f, g));
                bl = std::min(1.0f, std::max(0.0f, bl));
                o0[x] = linear_light ? p6_lin_to_srgb_h(r)  : r;
                o1[x] = linear_light ? p6_lin_to_srgb_h(g)  : g;
                o2[x] = linear_light ? p6_lin_to_srgb_h(bl) : bl;
            }
        }
    });
}

static void resize_mitchell_rgb8_to_f32_01(
    const uint8_t* src, int32_t sw, int32_t sh,
    float* dst_nchw_01, int32_t dw, int32_t dh,
    float ar_strength = 0.85f,
    bool linear_light = true)
{
    const size_t d_plane = static_cast<size_t>(dw) * static_cast<size_t>(dh);
    /* FD-W32c: default SoL multi-threaded path; legacy stays fully intact behind
     * FDIT_SVR2_RESIZE_LEGACY=1 (env read on EVERY call, zero caching). */
    if (!svr2_resize_use_legacy()) {
        svr2_resize_sol(src, sw, sh, dst_nchw_01, dw, dh, ar_strength, linear_light);
        return;
    }
    if (sw == dw && sh == dh) {
        for (size_t i = 0; i < d_plane; ++i) {
            dst_nchw_01[i]                  = static_cast<float>(src[i * 3u + 0u]) * (1.0f / 255.0f);
            dst_nchw_01[d_plane + i]        = static_cast<float>(src[i * 3u + 1u]) * (1.0f / 255.0f);
            dst_nchw_01[2u * d_plane + i]   = static_cast<float>(src[i * 3u + 2u]) * (1.0f / 255.0f);
        }
        return;
    }

    const float ar = std::min(1.0f, std::max(0.0f, ar_strength));
    float lut[256];
    for (int i = 0; i < 256; ++i) {
        const float s = static_cast<float>(i) * (1.0f / 255.0f);
        lut[i] = linear_light ? p6_srgb_to_lin_h(s) : s;
    }

    Svr2ResizeTapTable tx{}, ty{};
    svr2_resize_build_taps(sw, dw, tx);
    svr2_resize_build_taps(sh, dh, ty);

    /* Separable horizontal pass -> tmp [sh, dw, 3]. */
    std::vector<float> tmp(static_cast<size_t>(sh) * static_cast<size_t>(dw) * 3u);
    for (int32_t y = 0; y < sh; ++y) {
        const uint8_t* sr = src + static_cast<size_t>(y) * static_cast<size_t>(sw) * 3u;
        float* dr = tmp.data() + static_cast<size_t>(y) * static_cast<size_t>(dw) * 3u;
        for (int32_t x = 0; x < dw; ++x) {
            const int32_t k0 = tx.start[static_cast<size_t>(x)];
            const int32_t cnt = tx.count[static_cast<size_t>(x)];
            const float* w = tx.weights.data() + tx.offset[static_cast<size_t>(x)];
            float r = 0.f, g = 0.f, bl = 0.f;
            float r_lo = 1.f, r_hi = 0.f, g_lo = 1.f, g_hi = 0.f, b_lo = 1.f, b_hi = 0.f;
            bool has_pos = false;
            for (int32_t j = 0; j < cnt; ++j) {
                const float wk = w[j];
                if (wk == 0.0f) continue;
                const int32_t px = std::min(sw - 1, std::max(0, k0 + j));
                const size_t p3 = static_cast<size_t>(px) * 3u;
                const float vr = lut[sr[p3 + 0u]];
                const float vg = lut[sr[p3 + 1u]];
                const float vb = lut[sr[p3 + 2u]];
                r  += wk * vr;
                g  += wk * vg;
                bl += wk * vb;
                if (wk > 0.0f) {
                    if (!has_pos) {
                        r_lo = r_hi = vr; g_lo = g_hi = vg; b_lo = b_hi = vb;
                        has_pos = true;
                    } else {
                        r_lo = std::min(r_lo, vr); r_hi = std::max(r_hi, vr);
                        g_lo = std::min(g_lo, vg); g_hi = std::max(g_hi, vg);
                        b_lo = std::min(b_lo, vb); b_hi = std::max(b_hi, vb);
                    }
                }
            }
            if (has_pos && ar > 0.0f) {
                const float rc = std::min(r_hi, std::max(r_lo, r));
                const float gc = std::min(g_hi, std::max(g_lo, g));
                const float bc = std::min(b_hi, std::max(b_lo, bl));
                r  += ar * (rc - r);
                g  += ar * (gc - g);
                bl += ar * (bc - bl);
            }
            const size_t x3 = static_cast<size_t>(x) * 3u;
            dr[x3 + 0u] = std::min(1.0f, std::max(0.0f, r));
            dr[x3 + 1u] = std::min(1.0f, std::max(0.0f, g));
            dr[x3 + 2u] = std::min(1.0f, std::max(0.0f, bl));
        }
    }

    /* Separable vertical pass -> dst_nchw_01 [3, dh, dw] in sRGB [0, 1]. */
    for (int32_t y = 0; y < dh; ++y) {
        const int32_t k0 = ty.start[static_cast<size_t>(y)];
        const int32_t cnt = ty.count[static_cast<size_t>(y)];
        const float* wy = ty.weights.data() + ty.offset[static_cast<size_t>(y)];
        float* o0 = dst_nchw_01 + static_cast<size_t>(y) * static_cast<size_t>(dw);
        float* o1 = o0 + d_plane;
        float* o2 = o1 + d_plane;
        for (int32_t x = 0; x < dw; ++x) {
            const size_t x3 = static_cast<size_t>(x) * 3u;
            float r = 0.f, g = 0.f, bl = 0.f;
            float r_lo = 1.f, r_hi = 0.f, g_lo = 1.f, g_hi = 0.f, b_lo = 1.f, b_hi = 0.f;
            bool has_pos = false;
            for (int32_t j = 0; j < cnt; ++j) {
                const float wk = wy[j];
                if (wk == 0.0f) continue;
                const int32_t py = std::min(sh - 1, std::max(0, k0 + j));
                const float* row = tmp.data() + static_cast<size_t>(py) * static_cast<size_t>(dw) * 3u;
                const float vr = row[x3 + 0u];
                const float vg = row[x3 + 1u];
                const float vb = row[x3 + 2u];
                r  += wk * vr;
                g  += wk * vg;
                bl += wk * vb;
                if (wk > 0.0f) {
                    if (!has_pos) {
                        r_lo = r_hi = vr; g_lo = g_hi = vg; b_lo = b_hi = vb;
                        has_pos = true;
                    } else {
                        r_lo = std::min(r_lo, vr); r_hi = std::max(r_hi, vr);
                        g_lo = std::min(g_lo, vg); g_hi = std::max(g_hi, vg);
                        b_lo = std::min(b_lo, vb); b_hi = std::max(b_hi, vb);
                    }
                }
            }
            if (has_pos && ar > 0.0f) {
                const float rc = std::min(r_hi, std::max(r_lo, r));
                const float gc = std::min(g_hi, std::max(g_lo, g));
                const float bc = std::min(b_hi, std::max(b_lo, bl));
                r  += ar * (rc - r);
                g  += ar * (gc - g);
                bl += ar * (bc - bl);
            }
            r  = std::min(1.0f, std::max(0.0f, r));
            g  = std::min(1.0f, std::max(0.0f, g));
            bl = std::min(1.0f, std::max(0.0f, bl));
            o0[x] = linear_light ? p6_lin_to_srgb_h(r)  : r;
            o1[x] = linear_light ? p6_lin_to_srgb_h(g)  : g;
            o2[x] = linear_light ? p6_lin_to_srgb_h(bl) : bl;
        }
    }
}

/* Shared P6 GPU latent soft-knee kernels (1 CTA per channel -> 0 stack/local, 0 extra malloc!). */
__global__ static void p6_latent_soft_knee_kernel(
    float* __restrict__ lat,
    size_t plane,
    float knee_sigma,
    float knee_width_sigma)
{
    __shared__ double s_sq[8];
    __shared__ float s_rms;
    const size_t ch = static_cast<size_t>(blockIdx.x);
    float* ptr = lat + ch * plane;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;

    double lsq = 0.0;
    for (size_t i = static_cast<size_t>(tid); i < plane; i += static_cast<size_t>(blockDim.x)) {
        const float v = ptr[i];
        if (isfinite(v)) {
            const double dv = static_cast<double>(v);
            lsq += dv * dv;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lsq += __shfl_xor_sync(0xffffffffu, lsq, off);
    }
    if (lane == 0) s_sq[warp] = lsq;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        for (int w = 0; w < 8; ++w) tot += s_sq[w];
        const double ms = (plane > 0u && isfinite(tot)) ? (tot / static_cast<double>(plane)) : 0.0;
        s_rms = (ms > 0.0 && isfinite(ms)) ? static_cast<float>(sqrt(ms)) : 0.0f;
    }
    __syncthreads();

    const float rms = s_rms;
    if (!(rms > 0.0f) || !isfinite(rms)) {
        for (size_t i = static_cast<size_t>(tid); i < plane; i += static_cast<size_t>(blockDim.x)) {
            if (!isfinite(ptr[i])) ptr[i] = 0.0f;
        }
        return;
    }
    constexpr float kMaxF = 3.402823466e+38f;
    const double td = static_cast<double>(knee_sigma) * static_cast<double>(rms);
    const double sd = fmax(static_cast<double>(knee_width_sigma) * static_cast<double>(rms), 1e-6);
    const bool t_huge = (!isfinite(td) || td >= static_cast<double>(kMaxF));
    const bool s_huge = (!isfinite(sd) || sd >= static_cast<double>(kMaxF));
    const double cap_d = td + sd;
    const float inf_cap = (!isfinite(cap_d) || cap_d >= static_cast<double>(kMaxF))
                        ? kMaxF : static_cast<float>(cap_d);
    const double inv_sd = s_huge ? 0.0 : (1.0 / sd);

    for (size_t i = static_cast<size_t>(tid); i < plane; i += static_cast<size_t>(blockDim.x)) {
        const float z = ptr[i];
        if (!isfinite(z)) {
            ptr[i] = isnan(z) ? 0.0f : copysignf(inf_cap, z);
            continue;
        }
        if (t_huge || s_huge) continue; /* lim_{s->inf} s*tanh((az-t)/s) = az-t (no Inf*0 NaN!) */
        const double az = static_cast<double>(fabsf(z));
        if (az > td) {
            const double ex_d = (az - td) * inv_sd;
            if (ex_d >= 1e-4) {
                const float ex_f = fminf(static_cast<float>(ex_d), 20.0f);
                const double out_d = td + sd * static_cast<double>(tanhf(ex_f));
                const float out_f = (!isfinite(out_d) || out_d >= static_cast<double>(kMaxF))
                                  ? kMaxF : static_cast<float>(out_d);
                ptr[i] = copysignf(out_f, z);
            }
        }
    }
}

static std::mutex g_svr2_opt_mtx;
static FditSeedvr2OptConfig g_svr2_opt_cfg = {
    /*input_noise_scale=*/0.0f,
    /*latent_noise_scale=*/0.0f,
    /*latent_soft_knee_sigma=*/0.0f,
    /*latent_soft_knee_width=*/1.0f,
    /*resize_ar_strength=*/0.85f,
    /*resize_linear_light=*/1
};

static bool validate_svr2_opt_cfg(const FditSeedvr2OptConfig& c) {
    if (!std::isfinite(c.input_noise_scale) || c.input_noise_scale < 0.0f) return false;
    if (!std::isfinite(c.latent_noise_scale) || c.latent_noise_scale < 0.0f) return false;
    if (!std::isfinite(c.latent_soft_knee_sigma) || c.latent_soft_knee_sigma < 0.0f) return false;
    if (!std::isfinite(c.latent_soft_knee_width) || c.latent_soft_knee_width <= 0.0f) return false;
    if (!std::isfinite(c.resize_ar_strength) || c.resize_ar_strength < 0.0f || c.resize_ar_strength > 1.0f) return false;
    return true;
}

static inline int32_t resolve_seedvr2_knobs_impl(
    const FditSeedVr2UpscaleParams* params_in,
    float& out_noise_scale,
    float& out_lab_lum_weight)
{
    FditSeedVr2UpscaleParams p{};
    fdit_seedvr2_upscale_default_params(&p);
    if (params_in) p = *params_in;
    if (!std::isfinite(p.noise_scale) || !std::isfinite(p.lab_lum_weight)) {
        return FDIT_SVR2_ERR_ARG;
    }
    /* Negative values act as unset sentinel -> defaults (1.0f / 0.8f); exact 0.0f IS HONORED! */
    out_noise_scale    = (p.noise_scale < 0.0f) ? 1.0f : p.noise_scale;
    out_lab_lum_weight = (p.lab_lum_weight < 0.0f) ? 0.8f : std::min(1.0f, p.lab_lum_weight);
    return FDIT_SVR2_OK;
}

/* Portable deterministic SplitMix64 + Box-Muller N(0, 1) generator. */
static inline uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void fill_normal_f32(float* dst, size_t n, uint64_t seed, float scale) {
    uint64_t st = seed ^ 0xA5A5A5A55A5A5A5AULL;
    size_t i = 0u;
    while (i < n) {
        const double u1 = std::max(1e-12, (static_cast<double>(splitmix64(st) >> 11) + 0.5) * (1.0 / 9007199254740992.0));
        const double u2 = static_cast<double>(splitmix64(st) >> 11) * (1.0 / 9007199254740992.0);
        const double r = sqrt(-2.0 * log(u1)) * static_cast<double>(scale);
        const double th = 2.0 * kPiD * u2;
        dst[i++] = static_cast<float>(r * cos(th));
        if (i < n) dst[i++] = static_cast<float>(r * sin(th));
    }
}

} /* namespace */

/* ============================================================================
 * FditSeedVr2Dit Engine State
 * ============================================================================ */

struct FditSeedVr2Dit {
    cublasLtHandle_t lt = nullptr;
    int32_t arch = 0;
    int32_t dim = 0;
    int32_t num_layers = 0;
    int32_t mm_layers = 0;
    int32_t num_heads = 0;
    int32_t mlp_hidden = 0;
    bool is_swiglu = false;
    bool has_mlp_bias = false;
    bool rope_pixel = false;
    bool is_last_vid_only = false;
    bool has_out_norm = false;
    int32_t attn_mode = FDIT_SVR2_ATTN_FA2;
    int32_t mlp_chunk = 4096;
    int32_t attn_chunk = 4096;

    RopeFreqLut rope_lut{};
    HostTimeEmb time_emb;

    /* Embedded default conditioning [txt_len, 5120] on host (FP32). */
    int32_t emb_txt_len = 58;
    std::vector<float> default_txt_f32;

    /* Small unquantized persistent GPU arena: vid_in, txt_in, vid_out, vid_out_norm/ada, emb_dev. */
    void* small_arena = nullptr;
    size_t small_arena_bytes = 0u;
    const __nv_bfloat16* d_vid_in_w = nullptr;  /* [dim, 136] (padded from 132) */
    const float*         d_vid_in_b = nullptr;  /* [dim] */
    const __nv_bfloat16* d_txt_in_w = nullptr;  /* [dim, 5120] */
    const float*         d_txt_in_b = nullptr;  /* [dim] */
    const __nv_bfloat16* d_vid_out_w = nullptr; /* [64, dim] */
    const float*         d_vid_out_b = nullptr; /* [64] */
    const float*         d_out_norm_w = nullptr;/* [dim] (3B only) */
    const float*         d_out_scale = nullptr; /* [dim] (3B only) */
    const float*         d_out_shift = nullptr; /* [dim] (3B only) */
    const float*         d_rope_freqs = nullptr;/* [32] */
    float*               d_emb = nullptr;       /* [6*dim] */
    float*               d_mod_shift = nullptr; /* [dim] */
    float*               d_mod_scale = nullptr; /* [dim] */
    float*               d_mod_gate  = nullptr; /* [dim] */
    float*               d_mod_shift_t = nullptr; /* [dim] */
    float*               d_mod_scale_t = nullptr; /* [dim] */
    float*               d_mod_gate_t  = nullptr; /* [dim] */

    /* Transformer blocks: first `resident_count` on GPU, rest pinned host + DoubleBufBlockStreamer! */
    std::vector<BlockLayout> layouts;
    int32_t resident_count = 0;
    std::vector<void*> resident_dev;
    std::vector<std::unique_ptr<fdit::PinnedHostBlock>> streamed_host;
    fdit::DoubleBufBlockStreamer streamer;

    FditSeedVr2DitStats stats{};
};

/* Helper: run one INT8 linear [M, K] @ [N, K]^T -> BF16 [M, N] (uses fast pure-PTX when M>=256). */
static cudaError_t run_i8_linear(
    cublasLtHandle_t lt,
    const int8_t* q_x,
    const int8_t* q_w,
    const float* sx,
    const float* sw,
    __nv_bfloat16* out_bf16,
    int32_t* scratch_i32,
    void* lt_ws,
    int32_t M,
    int32_t N,
    int32_t K,
    cudaStream_t stm)
{
    return fdit_int8_gemm_bf16(
        lt, q_x, q_w, sx, sw, nullptr, out_bf16, scratch_i32, lt_ws, kLtWsBytes, M, N, K, stm);
}

/* Transient forward workspace (freed at end of forward -> zero lingering scratch!). */
struct DitScratch {
    void* buf = nullptr;
    size_t bytes = 0u;
    __nv_bfloat16* vid = nullptr;           /* [L, D] */
    __nv_bfloat16* txt = nullptr;           /* [txt_len, D] */
    __nv_bfloat16* txt_qkv = nullptr;       /* [txt_len, 3*D] */
    float*         txt_sum = nullptr;       /* [txt_len, D] */
    __nv_bfloat16* txt_out = nullptr;       /* [txt_len, D] */
    __nv_bfloat16* chunk_big = nullptr;     /* max(S_attn*3*D, S_mlp*(swiglu?2*H:H)) */
    __nv_bfloat16* chunk_d = nullptr;       /* max(S_attn, S_mlp) * D */
    int8_t*        q_x = nullptr;           /* max(S_attn*D, S_mlp*max(D, H)) */
    float*         s_x = nullptr;           /* max(S_attn, S_mlp, txt_len) */
    __nv_bfloat16* win_qkv = nullptr;       /* (max_win + txt_len) * 3 * D */
    __nv_bfloat16* win_out = nullptr;       /* (max_win + txt_len) * D */
    int32_t*       idx_dev = nullptr;       /* S_attn */
    int32_t*       scratch_i32 = nullptr;   /* max(255, txt_len) * max(3*D, in_rows) */
    void*          sage_ws = nullptr;
    size_t         sage_ws_bytes = 0u;
    void*          lt_ws = nullptr;

    int32_t alloc(int32_t L, int32_t txt_len, int32_t D, int32_t H, bool is_swiglu,
                  int32_t num_heads, int32_t s_attn, int32_t s_mlp, int32_t max_win, bool need_sage) {
        free_all();
        const int32_t in_rows = is_swiglu ? (2 * H) : H;
        const int32_t s_attn_t = std::max(s_attn, txt_len);
        const int32_t s_mlp_t  = std::max(s_mlp, txt_len);
        const int32_t s_max = std::max(s_attn_t, s_mlp_t);
        const size_t big_elems = std::max(
            static_cast<size_t>(s_attn_t) * (3u * static_cast<size_t>(D)),
            static_cast<size_t>(s_mlp_t) * static_cast<size_t>(in_rows));
        const size_t qx_elems = std::max(
            static_cast<size_t>(s_attn_t) * static_cast<size_t>(D),
            static_cast<size_t>(s_mlp_t) * static_cast<size_t>(std::max(D, H)));
        const int32_t win_seq = max_win + txt_len;
        const size_t i32_m = static_cast<size_t>(std::max(255, txt_len));
        const size_t i32_n = static_cast<size_t>(std::max(3 * D, in_rows));
        sage_ws_bytes = need_sage ? fdit_sage_attn_workspace_bytes(win_seq, num_heads, 0) : 0u;

        size_t off = 0u;
        auto add = [&](size_t nb) -> size_t { size_t p = align_up(off); off = p + nb; return p; };
        size_t ovid = add(static_cast<size_t>(L) * D * 2u);
        size_t otxt = add(static_cast<size_t>(txt_len) * D * 2u);
        size_t otq  = add(static_cast<size_t>(txt_len) * 3u * D * 2u);
        size_t ots  = add(static_cast<size_t>(txt_len) * D * 4u);
        size_t oto  = add(static_cast<size_t>(txt_len) * D * 2u);
        size_t obig = add(big_elems * 2u);
        size_t ocd  = add(static_cast<size_t>(s_max) * D * 2u);
        size_t oqx  = add(qx_elems);
        size_t osx  = add(static_cast<size_t>(s_max) * 4u);
        size_t owq  = add(static_cast<size_t>(win_seq) * 3u * D * 2u);
        size_t owo  = add(static_cast<size_t>(win_seq) * D * 2u);
        size_t oidx = add(static_cast<size_t>(s_attn) * 4u);
        size_t oi32 = add(i32_m * i32_n * 4u);
        size_t osg  = (sage_ws_bytes > 0u) ? add(sage_ws_bytes) : 0u;
        size_t olt  = add(kLtWsBytes);

        if (cudaMalloc(&buf, off) != cudaSuccess) { buf = nullptr; bytes = 0u; return FDIT_SVR2_ERR_OOM; }
        bytes = off;
        uint8_t* b = static_cast<uint8_t*>(buf);
        vid         = reinterpret_cast<__nv_bfloat16*>(b + ovid);
        txt         = reinterpret_cast<__nv_bfloat16*>(b + otxt);
        txt_qkv     = reinterpret_cast<__nv_bfloat16*>(b + otq);
        txt_sum     = reinterpret_cast<float*>(b + ots);
        txt_out     = reinterpret_cast<__nv_bfloat16*>(b + oto);
        chunk_big   = reinterpret_cast<__nv_bfloat16*>(b + obig);
        chunk_d     = reinterpret_cast<__nv_bfloat16*>(b + ocd);
        q_x         = reinterpret_cast<int8_t*>(b + oqx);
        s_x         = reinterpret_cast<float*>(b + osx);
        win_qkv     = reinterpret_cast<__nv_bfloat16*>(b + owq);
        win_out     = reinterpret_cast<__nv_bfloat16*>(b + owo);
        idx_dev     = reinterpret_cast<int32_t*>(b + oidx);
        scratch_i32 = reinterpret_cast<int32_t*>(b + oi32);
        sage_ws     = (sage_ws_bytes > 0u) ? (b + osg) : nullptr;
        lt_ws       = b + olt;
        return FDIT_SVR2_OK;
    }

    void free_all() { if (buf) { cudaFree(buf); buf = nullptr; } bytes = 0u; }
    ~DitScratch() { free_all(); }
};

/* ============================================================================
 * Public C ABI: NaDiT Engine
 * ============================================================================ */

extern "C" {

FDIT_API void fdit_seedvr2_dit_default_config(FditSeedVr2DitConfig* cfg) {
    if (!cfg) return;
    cfg->residency_mode = FDIT_SVR2_MODE_AUTO;
    cfg->hybrid_resident_blocks = 0;
    cfg->attn_mode = FDIT_SVR2_ATTN_FA2;
    cfg->mlp_chunk_tokens = 4096;
    cfg->attn_chunk_tokens = 4096;
    cfg->use_negative_cond = 0;
}

FDIT_API int32_t fdit_seedvr2_dit_create(
    const char* safetensors_path,
    const FditSeedVr2DitConfig* cfg_in,
    FditSeedVr2Dit** out_dit)
{
    if (!safetensors_path || !out_dit) return FDIT_SVR2_ERR_ARG;
    *out_dit = nullptr;

    try {
    struct DitDeleter {
        void operator()(FditSeedVr2Dit* p) const noexcept { fdit_seedvr2_dit_destroy(p); }
    };

    FditSeedVr2DitConfig cfg{};
    fdit_seedvr2_dit_default_config(&cfg);
    if (cfg_in) cfg = *cfg_in;

    const double t0 = now_ms();
    fdit::MappedFile mf;
    if (!mf.open_ro(safetensors_path)) return FDIT_SVR2_ERR_IO;
    uint64_t db = 0u;
    std::unordered_map<std::string, fdit::StTensorInfo> tm;
    if (!fdit::parse_safetensors_header(mf.data, mf.size, db, tm)) return FDIT_SVR2_ERR_FORMAT;

    std::unique_ptr<FditSeedVr2Dit, DitDeleter> dit(new (std::nothrow) FditSeedVr2Dit());
    if (!dit) return FDIT_SVR2_ERR_OOM;

    /* Auto-detect variant from safetensors keys. */
    if (tm.count("blocks.35.mlp.vid.proj_out.weight")) {
        dit->arch = FDIT_SVR2_ARCH_7B;
        dit->dim = 3072; dit->num_layers = 36; dit->mm_layers = 36;
        dit->num_heads = 24; dit->mlp_hidden = 12288;
        dit->is_swiglu = false; dit->has_mlp_bias = true;
        dit->rope_pixel = true; dit->is_last_vid_only = false;
    } else if (tm.count("blocks.35.mlp.all.proj_in_gate.weight")) {
        dit->arch = FDIT_SVR2_ARCH_7B_SHARED;
        dit->dim = 3072; dit->num_layers = 36; dit->mm_layers = 10;
        dit->num_heads = 24; dit->mlp_hidden = 8192;
        dit->is_swiglu = true; dit->has_mlp_bias = false;
        dit->rope_pixel = true; dit->is_last_vid_only = false;
    } else if (tm.count("blocks.31.mlp.all.proj_in_gate.weight")) {
        dit->arch = FDIT_SVR2_ARCH_3B;
        dit->dim = 2560; dit->num_layers = 32; dit->mm_layers = 10;
        dit->num_heads = 20; dit->mlp_hidden = 6912;
        dit->is_swiglu = true; dit->has_mlp_bias = false;
        dit->rope_pixel = false; dit->is_last_vid_only = true;
    } else {
        return FDIT_SVR2_ERR_FORMAT;
    }
    dit->has_out_norm = (tm.count("vid_out_norm.weight") > 0u);
    dit->attn_mode = (cfg.attn_mode == FDIT_SVR2_ATTN_SAGE_INT8) ? FDIT_SVR2_ATTN_SAGE_INT8 : FDIT_SVR2_ATTN_FA2;
    dit->mlp_chunk  = (cfg.mlp_chunk_tokens  > 0) ? cfg.mlp_chunk_tokens  : 4096;
    dit->attn_chunk = (cfg.attn_chunk_tokens > 0) ? cfg.attn_chunk_tokens : 4096;

    if (cublasLtCreate(&dit->lt) != CUBLAS_STATUS_SUCCESS) {
        return FDIT_SVR2_ERR_CUDA;
    }

    /* Setup RoPE frequency LUT (exact match to comfy/ldm/seedvr/model.py!). */
    memset(&dit->rope_lut, 0, sizeof(dit->rope_lut));
    if (dit->rope_pixel) {
        /* 7B NaRotaryEmbedding3d.get_freqs constructs fresh FP32 linspace(1, 128, 10) * pi! */
        for (int i = 0; i < 10; ++i) {
            dit->rope_lut.f[i] = static_cast<float>((1.0 + (127.0 * i) / 9.0) * kPiD);
        }
    } else {
        /* 3B mmrope3d loads F16 checkpoint buffer blocks.0.attn.rope.rope.freqs (21 freqs). */
        if (!copy_tensor_f32(mf.data, db, tm, "blocks.0.attn.rope.rope.freqs", 21u, dit->rope_lut.f)) {
            for (int i = 0; i < 21; ++i) {
                dit->rope_lut.f[i] = static_cast<float>(1.0 / pow(10000.0, (2.0 * i) / 42.0));
            }
        }
    }

    /* Load embedded positive / negative conditioning [1..kMaxTxtLen, 5120]; validate before resize! */
    const std::string ckey = cfg.use_negative_cond ? "negative_conditioning" : "positive_conditioning";
    auto itc = tm.find(ckey);
    if (itc == tm.end() || itc->second.shape.size() != 2 || itc->second.shape[1] != 5120) {
        return FDIT_SVR2_ERR_FORMAT;
    }
    const int64_t cond_rows = itc->second.shape[0];
    const size_t cond_bs = dt_bytes(itc->second.dtype);
    if (cond_rows < 1 || cond_rows > kMaxTxtLen || cond_bs < 2u || itc->second.end < itc->second.begin) {
        return FDIT_SVR2_ERR_FORMAT;
    }
    const uint64_t cond_elems = static_cast<uint64_t>(cond_rows) * 5120ULL;
    if ((itc->second.end - itc->second.begin) != cond_elems * static_cast<uint64_t>(cond_bs)) {
        return FDIT_SVR2_ERR_FORMAT;
    }
    dit->emb_txt_len = static_cast<int32_t>(cond_rows);
    dit->default_txt_f32.resize(static_cast<size_t>(cond_elems));
    if (!copy_tensor_f32(mf.data, db, tm, ckey, dit->default_txt_f32.size(), dit->default_txt_f32.data())) {
        return FDIT_SVR2_ERR_FORMAT;
    }

    /* Load TimeEmbedding onto host (FP32 exact eval, saves ~130 MiB GPU VRAM!). */
    const int32_t D = dit->dim;
    dit->time_emb.dim = D;
    dit->time_emb.w_in.resize(static_cast<size_t>(D) * kSinDim);
    dit->time_emb.b_in.resize(static_cast<size_t>(D));
    dit->time_emb.w_hid.resize(static_cast<size_t>(D) * D);
    dit->time_emb.b_hid.resize(static_cast<size_t>(D));
    dit->time_emb.b_out.resize(static_cast<size_t>(6 * D));
    if (!copy_tensor_f32(mf.data, db, tm, "emb_in.proj_in.weight",  dit->time_emb.w_in.size(),  dit->time_emb.w_in.data()) ||
        !copy_tensor_f32(mf.data, db, tm, "emb_in.proj_in.bias",    dit->time_emb.b_in.size(),  dit->time_emb.b_in.data()) ||
        !copy_tensor_f32(mf.data, db, tm, "emb_in.proj_hid.weight", dit->time_emb.w_hid.size(), dit->time_emb.w_hid.data()) ||
        !copy_tensor_f32(mf.data, db, tm, "emb_in.proj_hid.bias",   dit->time_emb.b_hid.size(), dit->time_emb.b_hid.data()) ||
        !copy_tensor_f32(mf.data, db, tm, "emb_in.proj_out.bias",   dit->time_emb.b_out.size(), dit->time_emb.b_out.data())) {
        return FDIT_SVR2_ERR_FORMAT;
    }
    auto iteo = tm.find("emb_in.proj_out.weight");
    if (iteo == tm.end() || (iteo->second.dtype != "F16" && iteo->second.dtype != "BF16") ||
        iteo->second.end < iteo->second.begin ||
        (iteo->second.end - iteo->second.begin) != static_cast<uint64_t>(6 * D) * D * 2u) {
        return FDIT_SVR2_ERR_FORMAT;
    }
    dit->time_emb.w_out_dt = iteo->second.dtype;
    dit->time_emb.w_out_f16.resize(static_cast<size_t>(6 * D) * D);
    memcpy(dit->time_emb.w_out_f16.data(), mf.data + db + iteo->second.begin,
           dit->time_emb.w_out_f16.size() * 2u);

    /* Pack small persistent GPU arena (vid_in, txt_in, vid_out, optional out_norm/ada, emb/mod). */
    std::vector<uint8_t> small_h;
    auto salloc = [&](size_t nb) -> size_t {
        size_t o = align_up(small_h.size());
        small_h.resize(o + nb, 0u);
        return o;
    };
    const size_t o_viw = salloc(static_cast<size_t>(D) * 136u * 2u); /* pad 132 -> 136 */
    const size_t o_vib = salloc(static_cast<size_t>(D) * 4u);
    const size_t o_tiw = salloc(static_cast<size_t>(D) * 5120u * 2u);
    const size_t o_tib = salloc(static_cast<size_t>(D) * 4u);
    const size_t o_vow = salloc(64u * D * 2u);
    const size_t o_vob = salloc(64u * 4u);
    const size_t o_onw = dit->has_out_norm ? salloc(static_cast<size_t>(D) * 4u) : 0u;
    const size_t o_osc = dit->has_out_norm ? salloc(static_cast<size_t>(D) * 4u) : 0u;
    const size_t o_osh = dit->has_out_norm ? salloc(static_cast<size_t>(D) * 4u) : 0u;
    const size_t o_rfq = salloc(sizeof(dit->rope_lut.f));
    const size_t o_emb = salloc(static_cast<size_t>(6 * D) * 4u);
    const size_t o_ms  = salloc(static_cast<size_t>(D) * 4u);
    const size_t o_mc  = salloc(static_cast<size_t>(D) * 4u);
    const size_t o_mg  = salloc(static_cast<size_t>(D) * 4u);
    const size_t o_mst = salloc(static_cast<size_t>(D) * 4u);
    const size_t o_mct = salloc(static_cast<size_t>(D) * 4u);
    const size_t o_mgt = salloc(static_cast<size_t>(D) * 4u);

    auto load_bf16_mat = [&](const std::string& k, int32_t rows, int32_t cols, int32_t cols_pad, size_t off) -> bool {
        if (rows < 0 || cols < 0 || cols_pad < cols) return false;
        auto it = tm.find(k);
        if (it == tm.end()) return false;
        const auto& ti = it->second;
        const size_t bs = dt_bytes(ti.dtype);
        const uint64_t r64 = static_cast<uint64_t>(rows);
        const uint64_t c64 = static_cast<uint64_t>(cols);
        if (bs < 2u || ti.end < ti.begin) return false;
        if (r64 != 0u && c64 > (UINT64_MAX / static_cast<uint64_t>(bs)) / r64) return false;
        if ((ti.end - ti.begin) != r64 * c64 * static_cast<uint64_t>(bs)) return false;
        uint16_t* dst = reinterpret_cast<uint16_t*>(small_h.data() + off);
        const uint8_t* src = mf.data + db + ti.begin;
        for (int32_t r = 0; r < rows; ++r) {
            for (int32_t c = 0; c < cols; ++c) {
                dst[static_cast<size_t>(r) * cols_pad + c] =
                    host_f32_to_bf16(read_f32(src, ti.dtype, static_cast<size_t>(r) * cols + c));
            }
        }
        return true;
    };

    if (!load_bf16_mat("vid_in.proj.weight",  D, 132, 136, o_viw) ||
        !copy_tensor_f32(mf.data, db, tm, "vid_in.proj.bias",  D, reinterpret_cast<float*>(small_h.data() + o_vib)) ||
        !load_bf16_mat("txt_in.weight",       D, 5120, 5120, o_tiw) ||
        !copy_tensor_f32(mf.data, db, tm, "txt_in.bias",       D, reinterpret_cast<float*>(small_h.data() + o_tib)) ||
        !load_bf16_mat("vid_out.proj.weight", 64, D, D, o_vow) ||
        !copy_tensor_f32(mf.data, db, tm, "vid_out.proj.bias", 64, reinterpret_cast<float*>(small_h.data() + o_vob))) {
        return FDIT_SVR2_ERR_FORMAT;
    }
    if (dit->has_out_norm) {
        if (!copy_tensor_f32(mf.data, db, tm, "vid_out_norm.weight",   D, reinterpret_cast<float*>(small_h.data() + o_onw)) ||
            !copy_tensor_f32(mf.data, db, tm, "vid_out_ada.out_scale", D, reinterpret_cast<float*>(small_h.data() + o_osc)) ||
            !copy_tensor_f32(mf.data, db, tm, "vid_out_ada.out_shift", D, reinterpret_cast<float*>(small_h.data() + o_osh))) {
            return FDIT_SVR2_ERR_FORMAT;
        }
    }

    memcpy(small_h.data() + o_rfq, dit->rope_lut.f, sizeof(dit->rope_lut.f));

    dit->small_arena_bytes = align_up(small_h.size());
    if (cudaMalloc(&dit->small_arena, dit->small_arena_bytes) != cudaSuccess ||
        cudaMemcpy(dit->small_arena, small_h.data(), small_h.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
        return FDIT_SVR2_ERR_OOM;
    }
    uint8_t* sb = static_cast<uint8_t*>(dit->small_arena);
    dit->d_vid_in_w    = reinterpret_cast<const __nv_bfloat16*>(sb + o_viw);
    dit->d_vid_in_b    = reinterpret_cast<const float*>(sb + o_vib);
    dit->d_txt_in_w    = reinterpret_cast<const __nv_bfloat16*>(sb + o_tiw);
    dit->d_txt_in_b    = reinterpret_cast<const float*>(sb + o_tib);
    dit->d_vid_out_w   = reinterpret_cast<const __nv_bfloat16*>(sb + o_vow);
    dit->d_vid_out_b   = reinterpret_cast<const float*>(sb + o_vob);
    dit->d_out_norm_w  = dit->has_out_norm ? reinterpret_cast<const float*>(sb + o_onw) : nullptr;
    dit->d_out_scale   = dit->has_out_norm ? reinterpret_cast<const float*>(sb + o_osc) : nullptr;
    dit->d_out_shift   = dit->has_out_norm ? reinterpret_cast<const float*>(sb + o_osh) : nullptr;
    dit->d_rope_freqs  = reinterpret_cast<const float*>(sb + o_rfq);
    dit->d_emb         = reinterpret_cast<float*>(sb + o_emb);
    dit->d_mod_shift   = reinterpret_cast<float*>(sb + o_ms);
    dit->d_mod_scale   = reinterpret_cast<float*>(sb + o_mc);
    dit->d_mod_gate    = reinterpret_cast<float*>(sb + o_mg);
    dit->d_mod_shift_t = reinterpret_cast<float*>(sb + o_mst);
    dit->d_mod_scale_t = reinterpret_cast<float*>(sb + o_mct);
    dit->d_mod_gate_t  = reinterpret_cast<float*>(sb + o_mgt);

    /* Compute per-block slab layouts & choose residency count. */
    dit->layouts.resize(static_cast<size_t>(dit->num_layers));
    size_t max_blk_bytes = 0u, total_blk_bytes = 0u;
    for (int32_t i = 0; i < dit->num_layers; ++i) {
        const bool shared = (i >= dit->mm_layers);
        dit->layouts[i] = compute_block_layout(D, dit->mlp_hidden, shared, dit->is_swiglu, dit->has_mlp_bias);
        max_blk_bytes = std::max(max_blk_bytes, dit->layouts[i].total_bytes);
        total_blk_bytes += dit->layouts[i].total_bytes;
    }

    int32_t res_n = 0;
    if (cfg.residency_mode == FDIT_SVR2_MODE_RESIDENT) {
        res_n = dit->num_layers;
    } else if (cfg.residency_mode == FDIT_SVR2_MODE_STREAM) {
        res_n = 0;
    } else if (cfg.residency_mode == FDIT_SVR2_MODE_HYBRID) {
        res_n = std::max(0, std::min(dit->num_layers, cfg.hybrid_resident_blocks));
    } else {
        /* AUTO: keep all resident if free VRAM >= total + 1.375 GiB headroom; else pack hybrid. */
        size_t free_b = 0u, total_b = 0u;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            const size_t reserve = 1408ULL * 1024ULL * 1024ULL;
            if (free_b >= reserve && free_b - reserve >= total_blk_bytes) {
                res_n = dit->num_layers;
            } else {
                const size_t stream_buf = 2u * align_up(max_blk_bytes);
                const size_t budget = (free_b > reserve && free_b - reserve > stream_buf)
                                          ? (free_b - reserve - stream_buf) : 0u;
                size_t used = 0u;
                while (res_n < dit->num_layers && dit->layouts[res_n].total_bytes <= budget - used) {
                    used += dit->layouts[res_n].total_bytes;
                    ++res_n;
                }
            }
        }
    }
    dit->resident_count = res_n;

    std::vector<uint8_t> staging_h;
    if (res_n > 0) staging_h.resize(max_blk_bytes);
    size_t res_vram_bytes = 0u;
    size_t pinned_bytes = 0u;

    dit->resident_dev.resize(static_cast<size_t>(res_n), nullptr);
    dit->streamed_host.resize(static_cast<size_t>(dit->num_layers - res_n));

    if (dit->num_layers > 0) {
        fdit::prefetch_tensors_by_prefix(mf, db, tm, "blocks.0.");
    }
    for (int32_t i = 0; i < dit->num_layers; ++i) {
        if (i + 1 < dit->num_layers) {
            fdit::prefetch_tensors_by_prefix(mf, db, tm, "blocks." + std::to_string(i + 1) + ".");
        }
        const auto& bl = dit->layouts[i];
        uint8_t* dst = nullptr;
        if (i < res_n) {
            dst = staging_h.data();
        } else {
            auto pb = std::make_unique<fdit::PinnedHostBlock>();
            if (pb->alloc(bl.total_bytes) != cudaSuccess) {
                return FDIT_SVR2_ERR_OOM;
            }
            dst = static_cast<uint8_t*>(pb->ptr);
            pinned_bytes += pb->bytes;
            dit->streamed_host[static_cast<size_t>(i - res_n)] = std::move(pb);
        }
        bool ok = false;
        if (bl.shared) {
            ok = pack_branch(dst, bl.vid, mf.data, db, tm, i, "all", D, dit->mlp_hidden, dit->is_swiglu, dit->has_mlp_bias);
        } else {
            ok = pack_branch(dst, bl.vid, mf.data, db, tm, i, "vid", D, dit->mlp_hidden, dit->is_swiglu, dit->has_mlp_bias) &&
                 pack_branch(dst, bl.txt, mf.data, db, tm, i, "txt", D, dit->mlp_hidden, dit->is_swiglu, dit->has_mlp_bias);
        }
        if (!ok) {
            return FDIT_SVR2_ERR_FORMAT;
        }
        if (i < res_n) {
            void* dp = nullptr;
            if (cudaMalloc(&dp, bl.total_bytes) != cudaSuccess ||
                cudaMemcpy(dp, dst, bl.total_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                if (dp) cudaFree(dp);
                return FDIT_SVR2_ERR_OOM;
            }
            dit->resident_dev[i] = dp;
            res_vram_bytes += bl.total_bytes;
        }
    }

    size_t streamer_bytes = 0u;
    if (res_n < dit->num_layers) {
        if (dit->streamer.init(max_blk_bytes) != cudaSuccess) {
            return FDIT_SVR2_ERR_OOM;
        }
        streamer_bytes = 2u * dit->streamer.slot_bytes();
    }

    dit->stats.load_ms = now_ms() - t0;
    dit->stats.weights_vram_bytes = dit->small_arena_bytes + res_vram_bytes;
    dit->stats.streamer_vram_bytes = streamer_bytes;
    dit->stats.pinned_host_bytes = pinned_bytes;
    dit->stats.arch = dit->arch;
    dit->stats.vid_dim = D;
    dit->stats.num_layers = dit->num_layers;
    dit->stats.mm_layers = dit->mm_layers;
    dit->stats.num_heads = dit->num_heads;
    dit->stats.head_dim = kHeadDim;
    dit->stats.mlp_hidden = dit->mlp_hidden;
    dit->stats.resident_blocks = res_n;
    dit->stats.streamed_blocks = dit->num_layers - res_n;
    dit->stats.txt_len = dit->emb_txt_len;
    *out_dit = dit.release();
    return FDIT_SVR2_OK;
    } catch (const std::bad_alloc&) {
        return FDIT_SVR2_ERR_OOM;
    } catch (...) {
        return FDIT_SVR2_ERR_CUDA;
    }
}

FDIT_API void fdit_seedvr2_dit_set_attn_mode(FditSeedVr2Dit* dit, int32_t attn_mode) {
    if (!dit) return;
    dit->attn_mode = (attn_mode == FDIT_SVR2_ATTN_SAGE_INT8) ? FDIT_SVR2_ATTN_SAGE_INT8 : FDIT_SVR2_ATTN_FA2;
}

FDIT_API int32_t fdit_seedvr2_dit_forward_f32(
    FditSeedVr2Dit* dit,
    const float* x_t_nchw_f32_host,
    const float* z_cond_nchw_f32_host,
    int32_t lat_h,
    int32_t lat_w,
    float timestep,
    const float* optional_txt_f32_host,
    int32_t optional_txt_len,
    float* out_vel_nchw_f32_host,
    cudaStream_t stream)
{
    if (!dit || !x_t_nchw_f32_host || !z_cond_nchw_f32_host || !out_vel_nchw_f32_host)
        return FDIT_SVR2_ERR_ARG;
    if (lat_h <= 0 || lat_w <= 0 || lat_h > kMaxLatDim || lat_w > kMaxLatDim ||
        (lat_h & 1) != 0 || (lat_w & 1) != 0)
        return FDIT_SVR2_ERR_ARG;
    if (!std::isfinite(timestep)) return FDIT_SVR2_ERR_ARG;
    const float* txt_src = optional_txt_f32_host ? optional_txt_f32_host : dit->default_txt_f32.data();
    const int32_t txt_len = optional_txt_f32_host ? optional_txt_len : dit->emb_txt_len;
    if (txt_len <= 0 || txt_len > kMaxTxtLen) return FDIT_SVR2_ERR_ARG;

    try {
    const double t0 = now_ms();
    const int32_t ph = lat_h / 2;
    const int32_t pw = lat_w / 2;
    const int32_t L = ph * pw;
    const int32_t D = dit->dim;
    const int32_t H = dit->mlp_hidden;
    const int32_t n_warps_d = D / kGroupSize; /* 10 (3B) or 12 (7B) */

    /* Build even & odd shifted 720p window lists once per forward. */
    auto wins_even = build_windows_720p(ph, pw, false);
    auto wins_odd  = build_windows_720p(ph, pw, true);
    int32_t max_win = 1;
    for (const auto& wb : wins_even) max_win = std::max(max_win, wb.len());
    for (const auto& wb : wins_odd)  max_win = std::max(max_win, wb.len());

    const int32_t s_attn = std::min(L, std::max(dit->attn_chunk, max_win));
    const int32_t s_mlp  = std::min(L, std::max(256, dit->mlp_chunk));
    const bool use_sage = (dit->attn_mode == FDIT_SVR2_ATTN_SAGE_INT8);

    DitScratch sc;
    int32_t rc = sc.alloc(L, txt_len, D, H, dit->is_swiglu, dit->num_heads, s_attn, s_mlp, max_win, use_sage);
    if (rc != FDIT_SVR2_OK) return rc;
    dit->stats.scratch_vram_bytes = sc.bytes;

    /* Evaluate TimeEmbedding in FP32 on CPU & upload [6*D] floats. */
    std::vector<float> emb_h;
    dit->time_emb.eval(timestep, emb_h);
    SyncOnErr sync_guard{stream, nullptr, true, false};
    cudaError_t ce = cudaMemcpyAsync(dit->d_emb, emb_h.data(), static_cast<size_t>(6 * D) * 4u,
                                     cudaMemcpyHostToDevice, stream);
    if (ce != cudaSuccess) return FDIT_SVR2_ERR_CUDA;

    /* txt_in projection: [txt_len, 5120] -> [txt_len, D]. */
    {
        std::vector<uint16_t> txt_bf16_h(static_cast<size_t>(txt_len) * 5120u);
        for (size_t i = 0; i < txt_bf16_h.size(); ++i) txt_bf16_h[i] = host_f32_to_bf16(txt_src[i]);
        __nv_bfloat16* d_tin = nullptr;
        ce = cudaMalloc(&d_tin, txt_bf16_h.size() * 2u);
        if (ce != cudaSuccess) return FDIT_SVR2_ERR_OOM;
        ce = cudaMemcpyAsync(d_tin, txt_bf16_h.data(), txt_bf16_h.size() * 2u, cudaMemcpyHostToDevice, stream);
        if (ce == cudaSuccess) {
            ce = fdit_bf16_gemm_bf16(dit->lt, d_tin, dit->d_txt_in_w, sc.txt, sc.lt_ws, kLtWsBytes,
                                     txt_len, D, 5120, stream);
        }
        if (ce == cudaSuccess) {
            svr2_add_bias_bf16_kernel<<<div_up_u32(static_cast<int64_t>(txt_len) * (D >> 3), 256), 256, 0, stream>>>(
                sc.txt, dit->d_txt_in_b, txt_len, D);
            ce = cudaGetLastError();
        }
        const cudaError_t sc_ce = cudaStreamSynchronize(stream);
        if (ce == cudaSuccess) ce = sc_ce;
        cudaFree(d_tin);
        if (ce != cudaSuccess) return FDIT_SVR2_ERR_CUDA;
    }

    /* Patchify [x_t(16), z_cond(16), 1.0(1)] (1,2,2) -> [L, 136] BF16 (chunked!) -> vid_in [L, D]. */
    {
        const size_t lat_plane = static_cast<size_t>(lat_h) * lat_w;
        const int32_t patch_chunk = std::min(L, std::max(1024, s_attn));
        std::vector<uint16_t> pin_h(static_cast<size_t>(patch_chunk) * 136u, 0u);
        const uint16_t one_bf16 = host_f32_to_bf16(1.0f);
        for (int32_t t0_p = 0; t0_p < L; t0_p += patch_chunk) {
            const int32_t m = std::min(patch_chunk, L - t0_p);
            for (int32_t r = 0; r < m; ++r) {
                const int32_t tok = t0_p + r;
                const int32_t py = tok / pw;
                const int32_t px = tok - py * pw;
                uint16_t* dst = pin_h.data() + static_cast<size_t>(r) * 136u;
                for (int32_t dy = 0; dy < 2; ++dy) {
                    for (int32_t dx = 0; dx < 2; ++dx) {
                        const size_t sp = static_cast<size_t>(py * 2 + dy) * lat_w + (px * 2 + dx);
                        uint16_t* dp = dst + (dy * 2 + dx) * 33;
                        for (int32_t c = 0; c < 16; ++c) dp[c]      = host_f32_to_bf16(x_t_nchw_f32_host[c * lat_plane + sp]);
                        for (int32_t c = 0; c < 16; ++c) dp[16 + c] = host_f32_to_bf16(z_cond_nchw_f32_host[c * lat_plane + sp]);
                        dp[32] = one_bf16;
                    }
                }
                dst[132] = dst[133] = dst[134] = dst[135] = 0u;
            }
            /* Reuse sc.chunk_big as temporary patch upload buffer (m * 136 << big_elems). */
            ce = cudaMemcpyAsync(sc.chunk_big, pin_h.data(), static_cast<size_t>(m) * 136u * 2u,
                                 cudaMemcpyHostToDevice, stream);
            if (ce == cudaSuccess) {
                ce = fdit_bf16_gemm_bf16(dit->lt, sc.chunk_big, dit->d_vid_in_w,
                                         sc.vid + static_cast<size_t>(t0_p) * D,
                                         sc.lt_ws, kLtWsBytes, m, D, 136, stream);
            }
            if (ce == cudaSuccess) {
                svr2_add_bias_bf16_kernel<<<div_up_u32(static_cast<int64_t>(m) * (D >> 3), 256), 256, 0, stream>>>(
                    sc.vid + static_cast<size_t>(t0_p) * D, dit->d_vid_in_b, m, D);
                ce = cudaGetLastError();
            }
            const cudaError_t sc_ce = cudaStreamSynchronize(stream);
            if (ce == cudaSuccess) ce = sc_ce;
            if (ce != cudaSuccess) return FDIT_SVR2_ERR_CUDA;
        }
    }

    /* Precompute GELU dynamic SMEM opt-in once if 7B (16-B aligned s_rot offset). */
    const size_t gelu_smem = static_cast<size_t>(kMaxWarps + 4 + H) * sizeof(float);
    if (!dit->is_swiglu) {
        ce = ensure_dyn_smem(svr2_bias_gelu_convrot_i8_kernel, gelu_smem, g_gelu_smem_cache);
        if (ce != cudaSuccess) return FDIT_SVR2_ERR_CUDA;
    }

    /* Prebuild window batches for even & odd layers (token index arrays on host). */
    struct WinBatch {
        size_t w_begin, w_end;
        std::vector<int32_t> orig_idx;
    };
    auto make_batches = [&](const std::vector<WinBox>& wins) {
        std::vector<WinBatch> bs;
        size_t wi = 0u;
        while (wi < wins.size()) {
            WinBatch wb{};
            wb.w_begin = wi;
            int32_t acc_tok = 0;
            while (wi < wins.size() && (acc_tok == 0 || acc_tok + wins[wi].len() <= s_attn)) {
                acc_tok += wins[wi].len();
                ++wi;
            }
            wb.w_end = wi;
            wb.orig_idx.reserve(static_cast<size_t>(acc_tok));
            for (size_t k = wb.w_begin; k < wb.w_end; ++k) {
                const auto& b = wins[k];
                for (int32_t y = b.y0; y < b.y1; ++y) {
                    for (int32_t x = b.x0; x < b.x1; ++x) {
                        wb.orig_idx.push_back(y * pw + x);
                    }
                }
            }
            bs.push_back(std::move(wb));
        }
        return bs;
    };
    auto batches_even = make_batches(wins_even);
    auto batches_odd  = make_batches(wins_odd);
    /* Drain stream before batches_even / batches_odd unwind on any early error or throw! */
    SyncOnErr batch_sync_guard{stream, &dit->streamer, true, false};

    /* Prime async double-buffered streamer if any blocks are streamed. */
    const int32_t res_n = dit->resident_count;
    if (res_n < dit->num_layers) {
        dit->streamer.reset_idle();
        batch_sync_guard.streamer_active = true;
        ce = dit->streamer.prefetch(0, dit->streamed_host[0]->ptr, dit->layouts[res_n].total_bytes);
        if (ce != cudaSuccess) return FDIT_SVR2_ERR_CUDA;
    }

    /* Execute all transformer blocks (0 .. num_layers - 1). */
    for (int32_t i = 0; i < dit->num_layers; ++i) {
        const auto& bl = dit->layouts[i];
        const bool is_streamed = (i >= res_n);
        const int slot_id = (i - res_n) & 1;
        void* blk_ptr = nullptr;
        if (!is_streamed) {
            blk_ptr = dit->resident_dev[i];
        } else {
            if (i + 1 < dit->num_layers) {
                const int nxt_slot = (i + 1 - res_n) & 1;
                ce = dit->streamer.prefetch(nxt_slot,
                                            dit->streamed_host[static_cast<size_t>(i + 1 - res_n)]->ptr,
                                            dit->layouts[i + 1].total_bytes);
                if (ce != cudaSuccess) return FDIT_SVR2_ERR_CUDA;
            }
            ce = dit->streamer.acquire(slot_id, stream, &blk_ptr);
            if (ce != cudaSuccess) return FDIT_SVR2_ERR_CUDA;
        }
        const uint8_t* bp = static_cast<const uint8_t*>(blk_ptr);
        auto pf32 = [&](size_t off) { return reinterpret_cast<const float*>(bp + off); };
        auto pi8  = [&](size_t off) { return reinterpret_cast<const int8_t*>(bp + off); };

        const bool last_vid_only = (i == dit->num_layers - 1) && dit->is_last_vid_only;
        const auto& wins    = ((i & 1) == 0) ? wins_even    : wins_odd;
        const auto& batches = ((i & 1) == 0) ? batches_even : batches_odd;
        const int32_t d_blk = (D + 255) / 256;

        /* --- 1. Attention modulation (slot = 0) --- */
        svr2_combine_ada_kernel<<<static_cast<uint32_t>(d_blk), 256, 0, stream>>>(
            dit->d_emb, 0, pf32(bl.vid.attn_shift), pf32(bl.vid.attn_scale), pf32(bl.vid.attn_gate),
            dit->d_mod_shift, dit->d_mod_scale, dit->d_mod_gate, D);
        const float *t_sh = dit->d_mod_shift, *t_sc = dit->d_mod_scale, *t_gt = dit->d_mod_gate;
        if (!bl.shared && !last_vid_only) {
            svr2_combine_ada_kernel<<<static_cast<uint32_t>(d_blk), 256, 0, stream>>>(
                dit->d_emb, 0, pf32(bl.txt.attn_shift), pf32(bl.txt.attn_scale), pf32(bl.txt.attn_gate),
                dit->d_mod_shift_t, dit->d_mod_scale_t, dit->d_mod_gate_t, D);
            t_sh = dit->d_mod_shift_t; t_sc = dit->d_mod_scale_t; t_gt = dit->d_mod_gate_t;
        }

        /* --- 2. txt QKV + QK-Norm (+ 3B mmrope3d txt) ONCE per block ---
         * Trap nailed: on 3B last layer (last_vid_only=true), txt is RMSNorm'd WITHOUT AdaSingle! */
        svr2_adarms_convrot_i8_kernel<<<static_cast<uint32_t>(txt_len), static_cast<uint32_t>(n_warps_d * 32), 0, stream>>>(
            sc.txt, nullptr,
            last_vid_only ? nullptr : t_sc,
            last_vid_only ? nullptr : t_sh,
            sc.q_x, sc.s_x, D, kNormEps);
        ce = run_i8_linear(dit->lt, sc.q_x, pi8(bl.txt.qkv_w), sc.s_x, pf32(bl.txt.qkv_sw),
                           sc.txt_qkv, sc.scratch_i32, sc.lt_ws, txt_len, 3 * D, D, stream);
        if (ce != cudaSuccess) return FDIT_SVR2_ERR_CUDA;
        {
            const int64_t tw = static_cast<int64_t>(txt_len) * dit->num_heads * 2;
            const int32_t txt_rope_mode = dit->rope_pixel ? 0 : 2;
            svr2_qknorm_rope3d_kernel<<<div_up_u32(tw, 8), 256, 0, stream>>>(
                sc.txt_qkv, pf32(bl.txt.norm_q), pf32(bl.txt.norm_k),
                txt_len, 1, 1, txt_len, dit->num_heads, txt_rope_mode, kNormEps, dit->d_rope_freqs);
        }
        if (!last_vid_only) {
            ce = cudaMemsetAsync(sc.txt_sum, 0, static_cast<size_t>(txt_len) * D * 4u, stream);
            if (ce != cudaSuccess) return FDIT_SVR2_ERR_CUDA;
        }

        /* --- 3. Window-batched vid Attention (O(1) scratch VRAM even at 8K/16K!) --- */
        const int32_t vid_rope_mode = dit->rope_pixel ? 3 : 1;
        for (const auto& wb : batches) {
            const int32_t bm = static_cast<int32_t>(wb.orig_idx.size());
            ce = cudaMemcpyAsync(sc.idx_dev, wb.orig_idx.data(),
                                 static_cast<size_t>(bm) * 4u, cudaMemcpyHostToDevice, stream);
            if (ce != cudaSuccess) return FDIT_SVR2_ERR_CUDA;

            /* Fused gather + AdaRMSNorm + FWHT-256 + INT8 quant */
            svr2_adarms_convrot_i8_kernel<<<static_cast<uint32_t>(bm), static_cast<uint32_t>(n_warps_d * 32), 0, stream>>>(
                sc.vid, sc.idx_dev, dit->d_mod_scale, dit->d_mod_shift, sc.q_x, sc.s_x, D, kNormEps);
            ce = run_i8_linear(dit->lt, sc.q_x, pi8(bl.vid.qkv_w), sc.s_x, pf32(bl.vid.qkv_sw),
                               sc.chunk_big, sc.scratch_i32, sc.lt_ws, bm, 3 * D, D, stream);
            if (ce != cudaSuccess) return FDIT_SVR2_ERR_CUDA;

            int32_t off_w = 0;
            for (size_t wk = wb.w_begin; wk < wb.w_end; ++wk) {
                const auto& box = wins[wk];
                const int32_t nw = box.len();
                const int32_t seq = nw + txt_len;
                __nv_bfloat16* vqkv = sc.chunk_big + static_cast<size_t>(off_w) * (3 * D);

                const int64_t vw = static_cast<int64_t>(nw) * dit->num_heads * 2;
                svr2_qknorm_rope3d_kernel<<<div_up_u32(vw, 8), 256, 0, stream>>>(
                    vqkv, pf32(bl.vid.norm_q), pf32(bl.vid.norm_k),
                    nw, box.h(), box.w(), txt_len, dit->num_heads, vid_rope_mode, kNormEps, dit->d_rope_freqs);

                /* Concat [vid_win, txt] into win_qkv [seq, 3*D]. */
                ce = cudaMemcpyAsync(sc.win_qkv, vqkv, static_cast<size_t>(nw) * 3u * D * 2u,
                                     cudaMemcpyDeviceToDevice, stream);
                if (ce == cudaSuccess) {
                    ce = cudaMemcpyAsync(sc.win_qkv + static_cast<size_t>(nw) * (3 * D),
                                         sc.txt_qkv, static_cast<size_t>(txt_len) * 3u * D * 2u,
                                         cudaMemcpyDeviceToDevice, stream);
                }
                if (ce != cudaSuccess) return FDIT_SVR2_ERR_CUDA;

                if (use_sage) {
                    ce = fdit_sage_attn_qkv_bf16(sc.win_qkv, sc.win_out, sc.sage_ws, sc.sage_ws_bytes,
                                                 seq, dit->num_heads, 0, 0.0f, stream);
                } else {
                    ce = fdit_flash_attn_qkv_bf16(sc.win_qkv, sc.win_out, seq, dit->num_heads, stream);
                }
                if (ce != cudaSuccess) return FDIT_SVR2_ERR_CUDA;

                ce = cudaMemcpyAsync(sc.chunk_d + static_cast<size_t>(off_w) * D,
                                     sc.win_out, static_cast<size_t>(nw) * D * 2u,
                                     cudaMemcpyDeviceToDevice, stream);
                if (ce != cudaSuccess) return FDIT_SVR2_ERR_CUDA;

                if (!last_vid_only) {
                    const int64_t tn = static_cast<int64_t>(txt_len) * D;
                    svr2_accum_bf16_to_f32_kernel<<<div_up_u32(tn, 256), 256, 0, stream>>>(
                        sc.txt_sum, sc.win_out + static_cast<size_t>(nw) * D, tn);
                }
                off_w += nw;
            }

            /* proj_out.vid + bias + gated residual scatter-add back to sc.vid */
            ce = fdit_convrot_quant_i8_bf16(sc.chunk_d, sc.q_x, sc.s_x, bm, D, stream);
            if (ce == cudaSuccess) {
                ce = run_i8_linear(dit->lt, sc.q_x, pi8(bl.vid.out_w), sc.s_x, pf32(bl.vid.out_sw),
                                   sc.chunk_big, sc.scratch_i32, sc.lt_ws, bm, D, D, stream);
            }
            if (ce != cudaSuccess) return FDIT_SVR2_ERR_CUDA;
            svr2_scatter_bias_gated_add_kernel<<<div_up_u32(static_cast<int64_t>(bm) * (D >> 3), 256), 256, 0, stream>>>(
                sc.vid, sc.chunk_big, sc.idx_dev, pf32(bl.vid.out_b), dit->d_mod_gate, bm, D);
        }

        /* txt_out = mean across all windows -> proj_out.txt + bias + gated residual */
        if (!last_vid_only) {
            const int64_t tn = static_cast<int64_t>(txt_len) * D;
            const float inv_nw = 1.0f / static_cast<float>(wins.size());
            svr2_scale_f32_to_bf16_kernel<<<div_up_u32(tn, 256), 256, 0, stream>>>(sc.txt_sum, sc.txt_out, inv_nw, tn);
            ce = fdit_convrot_quant_i8_bf16(sc.txt_out, sc.q_x, sc.s_x, txt_len, D, stream);
            if (ce == cudaSuccess) {
                ce = run_i8_linear(dit->lt, sc.q_x, pi8(bl.txt.out_w), sc.s_x, pf32(bl.txt.out_sw),
                                   sc.chunk_d, sc.scratch_i32, sc.lt_ws, txt_len, D, D, stream);
            }
            if (ce != cudaSuccess) return FDIT_SVR2_ERR_CUDA;
            svr2_scatter_bias_gated_add_kernel<<<div_up_u32(static_cast<int64_t>(txt_len) * (D >> 3), 256), 256, 0, stream>>>(
                sc.txt, sc.chunk_d, nullptr, pf32(bl.txt.out_b), t_gt, txt_len, D);
        }

        /* --- 4. MLP modulation (slot = 1) --- */
        svr2_combine_ada_kernel<<<static_cast<uint32_t>(d_blk), 256, 0, stream>>>(
            dit->d_emb, 1, pf32(bl.vid.mlp_shift), pf32(bl.vid.mlp_scale), pf32(bl.vid.mlp_gate),
            dit->d_mod_shift, dit->d_mod_scale, dit->d_mod_gate, D);

        auto run_mlp_span = [&](__nv_bfloat16* x_span, int32_t rows, const BranchOffsets& bo,
                                const float* m_sc, const float* m_sh, const float* m_gt) -> cudaError_t {
            svr2_adarms_convrot_i8_kernel<<<static_cast<uint32_t>(rows), static_cast<uint32_t>(n_warps_d * 32), 0, stream>>>(
                x_span, nullptr, m_sc, m_sh, sc.q_x, sc.s_x, D, kNormEps);
            const int32_t in_rows = dit->is_swiglu ? (2 * H) : H;
            cudaError_t e = run_i8_linear(dit->lt, sc.q_x, pi8(bo.mlp_in_w), sc.s_x, pf32(bo.mlp_in_sw),
                                          sc.chunk_big, sc.scratch_i32, sc.lt_ws, rows, in_rows, D, stream);
            if (e != cudaSuccess) return e;
            if (dit->is_swiglu) {
                e = fdit_swiglu_convrot_quant_i8_bf16(sc.chunk_big, sc.q_x, sc.s_x, rows, H, stream);
            } else {
                const int32_t gw = std::min(kMaxWarps, H / kGroupSize);
                svr2_bias_gelu_convrot_i8_kernel<<<static_cast<uint32_t>(rows), static_cast<uint32_t>(gw * 32), gelu_smem, stream>>>(
                    sc.chunk_big, dit->has_mlp_bias ? pf32(bo.mlp_in_b) : nullptr, sc.q_x, sc.s_x, H);
                e = cudaGetLastError();
            }
            if (e != cudaSuccess) return e;
            e = run_i8_linear(dit->lt, sc.q_x, pi8(bo.mlp_out_w), sc.s_x, pf32(bo.mlp_out_sw),
                              sc.chunk_d, sc.scratch_i32, sc.lt_ws, rows, D, H, stream);
            if (e != cudaSuccess) return e;
            svr2_scatter_bias_gated_add_kernel<<<div_up_u32(static_cast<int64_t>(rows) * (D >> 3), 256), 256, 0, stream>>>(
                x_span, sc.chunk_d, nullptr, dit->has_mlp_bias ? pf32(bo.mlp_out_b) : nullptr, m_gt, rows, D);
            return cudaGetLastError();
        };

        /* Token-chunked vid MLP (S = 4096 / 8192; balance tail so cm >= 256 for fused IMMA). */
        for (int32_t off = 0; off < L; ) {
            const int32_t rem = L - off;
            const int32_t cm = (rem > s_mlp && (rem - s_mlp) < 256 && rem >= 512)
                                   ? (rem - 256) : std::min(s_mlp, rem);
            ce = run_mlp_span(sc.vid + static_cast<size_t>(off) * D, cm, bl.vid,
                              dit->d_mod_scale, dit->d_mod_shift, dit->d_mod_gate);
            if (ce != cudaSuccess) return FDIT_SVR2_ERR_CUDA;
            off += cm;
        }
        /* txt MLP (skipped on 3B last layer; also skippable on 7B last layer since txt isn't used after!). */
        if (!last_vid_only && i + 1 < dit->num_layers) {
            const float *tm_sh = dit->d_mod_shift, *tm_sc = dit->d_mod_scale, *tm_gt = dit->d_mod_gate;
            if (!bl.shared) {
                svr2_combine_ada_kernel<<<static_cast<uint32_t>(d_blk), 256, 0, stream>>>(
                    dit->d_emb, 1, pf32(bl.txt.mlp_shift), pf32(bl.txt.mlp_scale), pf32(bl.txt.mlp_gate),
                    dit->d_mod_shift_t, dit->d_mod_scale_t, dit->d_mod_gate_t, D);
                tm_sh = dit->d_mod_shift_t; tm_sc = dit->d_mod_scale_t; tm_gt = dit->d_mod_gate_t;
            }
            ce = run_mlp_span(sc.txt, txt_len, bl.txt, tm_sc, tm_sh, tm_gt);
            if (ce != cudaSuccess) return FDIT_SVR2_ERR_CUDA;
        }

        if (is_streamed) {
            ce = dit->streamer.release(slot_id, stream);
            if (ce != cudaSuccess) return FDIT_SVR2_ERR_CUDA;
        }
    }

    /* 3B final affine vid_out_norm + vid_out_ada (aliases attn slot idx 0!). */
    if (dit->has_out_norm) {
        const int32_t d_blk = (D + 255) / 256;
        svr2_combine_ada_kernel<<<static_cast<uint32_t>(d_blk), 256, 0, stream>>>(
            dit->d_emb, 0, dit->d_out_shift, dit->d_out_scale, nullptr,
            dit->d_mod_shift, dit->d_mod_scale, nullptr, D);
        svr2_out_norm_ada_bf16_kernel<<<static_cast<uint32_t>(L), static_cast<uint32_t>(n_warps_d * 32), 0, stream>>>(
            sc.vid, dit->d_out_norm_w, dit->d_mod_scale, dit->d_mod_shift, D, kNormEps);
    }

    /* Chunked vid_out projection [L, D] -> [L, 64] + bias -> unpatchify [16, lat_h, lat_w]. */
    {
        const size_t lat_plane = static_cast<size_t>(lat_h) * lat_w;
        const int32_t out_chunk = std::min(L, std::max(1024, s_attn));
        std::vector<uint16_t> pout_h(static_cast<size_t>(out_chunk) * 64u);
        for (int32_t t0_p = 0; t0_p < L; t0_p += out_chunk) {
            const int32_t m = std::min(out_chunk, L - t0_p);
            ce = fdit_bf16_gemm_bf16(dit->lt, sc.vid + static_cast<size_t>(t0_p) * D,
                                     dit->d_vid_out_w, sc.chunk_big, sc.lt_ws, kLtWsBytes,
                                     m, 64, D, stream);
            if (ce == cudaSuccess) {
                svr2_add_bias_bf16_kernel<<<div_up_u32(static_cast<int64_t>(m) * 8, 256), 256, 0, stream>>>(
                    sc.chunk_big, dit->d_vid_out_b, m, 64);
                ce = cudaMemcpyAsync(pout_h.data(), sc.chunk_big, static_cast<size_t>(m) * 64u * 2u,
                                     cudaMemcpyDeviceToHost, stream);
            }
            const cudaError_t sc_ce = cudaStreamSynchronize(stream);
            if (ce == cudaSuccess) ce = sc_ce;
            if (ce != cudaSuccess) return FDIT_SVR2_ERR_CUDA;

            for (int32_t r = 0; r < m; ++r) {
                const int32_t tok = t0_p + r;
                const int32_t py = tok / pw;
                const int32_t px = tok - py * pw;
                const uint16_t* sp = pout_h.data() + static_cast<size_t>(r) * 64u;
                for (int32_t dy = 0; dy < 2; ++dy) {
                    for (int32_t dx = 0; dx < 2; ++dx) {
                        const size_t dp = static_cast<size_t>(py * 2 + dy) * lat_w + (px * 2 + dx);
                        const uint16_t* gp = sp + (dy * 2 + dx) * 16;
                        for (int32_t c = 0; c < 16; ++c) {
                            out_vel_nchw_f32_host[c * lat_plane + dp] = host_bf16_to_f32(gp[c]);
                        }
                    }
                }
            }
        }
    }

    batch_sync_guard.armed = false;
    sync_guard.armed = false;
    if (res_n < dit->num_layers) dit->streamer.reset_idle();
    dit->stats.last_forward_ms = now_ms() - t0;
    dit->stats.last_num_windows_even = static_cast<int32_t>(wins_even.size());
    dit->stats.last_num_windows_odd  = static_cast<int32_t>(wins_odd.size());
    return FDIT_SVR2_OK;
    } catch (const std::bad_alloc&) {
        return FDIT_SVR2_ERR_OOM;
    } catch (...) {
        return FDIT_SVR2_ERR_CUDA;
    }
}

FDIT_API int32_t fdit_seedvr2_dit_get_stats(const FditSeedVr2Dit* dit, FditSeedVr2DitStats* out_stats) {
    if (!dit || !out_stats) return FDIT_SVR2_ERR_ARG;
    *out_stats = dit->stats;
    return FDIT_SVR2_OK;
}

FDIT_API void fdit_seedvr2_dit_destroy(FditSeedVr2Dit* dit) {
    if (!dit) return;
    dit->streamer.destroy();
    dit->streamed_host.clear();
    for (void* p : dit->resident_dev) { if (p) cudaFree(p); }
    dit->resident_dev.clear();
    if (dit->small_arena) { cudaFree(dit->small_arena); dit->small_arena = nullptr; }
    if (dit->lt) { cublasLtDestroy(dit->lt); dit->lt = nullptr; }
    delete dit;
}

/* ============================================================================
 * Public C ABI: Color Correction (exact comfy.ldm.seedvr.color_fix math)
 * ============================================================================ */

FDIT_API int32_t fdit_seedvr2_color_fix_f32(
    const float* content_nchw_f32_host,
    const float* style_nchw_f32_host,
    int32_t height,
    int32_t width,
    int32_t method,
    float lab_lum_weight,
    float* out_nchw_f32_host,
    cudaStream_t stream)
{
    if (!content_nchw_f32_host || !out_nchw_f32_host ||
        height <= 0 || width <= 0 || height > kMaxImgDim || width > kMaxImgDim)
        return FDIT_SVR2_ERR_ARG;

    try {
    const size_t plane = static_cast<size_t>(height) * static_cast<size_t>(width);
    const size_t total_bytes = 3u * plane * sizeof(float);

    if (out_nchw_f32_host != content_nchw_f32_host &&
        ptr_ranges_overlap(out_nchw_f32_host, total_bytes, content_nchw_f32_host, total_bytes)) {
        return FDIT_SVR2_ERR_ARG;
    }
    if (style_nchw_f32_host != nullptr &&
        ptr_ranges_overlap(out_nchw_f32_host, total_bytes, style_nchw_f32_host, total_bytes)) {
        return FDIT_SVR2_ERR_ARG;
    }

    if (method == FDIT_SVR2_COLOR_NONE) {
        if (out_nchw_f32_host != content_nchw_f32_host) {
            memcpy(out_nchw_f32_host, content_nchw_f32_host, total_bytes);
        }
        return FDIT_SVR2_OK;
    }
    if (!style_nchw_f32_host) return FDIT_SVR2_ERR_ARG;

    /* FD-W32a dynamic per-call opt-out: legacy kernels / CPU ADAIN / CPU LAB stay
     * fully intact behind FDIT_SVR2_COLORFIX_LEGACY=1; default is the SoL path. */
    const bool use_legacy = svr2_colorfix_use_legacy();

    if (method == FDIT_SVR2_COLOR_WAVELET) {
        if (!use_legacy) {
            return run_wavelet_gpu_sol(content_nchw_f32_host, style_nchw_f32_host, height, width, out_nchw_f32_host, stream);
        }
        return run_wavelet_gpu(content_nchw_f32_host, style_nchw_f32_host, height, width, out_nchw_f32_host, stream);
    }

    if (method == FDIT_SVR2_COLOR_ADAIN) {
        if (!use_legacy) {
            return run_adain_cpu_sol(content_nchw_f32_host, style_nchw_f32_host, height, width, out_nchw_f32_host, stream);
        }
        constexpr double eps = 1e-5;
        for (int32_t ch = 0; ch < 3; ++ch) {
            const float* cp = content_nchw_f32_host + ch * plane;
            const float* sp = style_nchw_f32_host   + ch * plane;
            float*       op = out_nchw_f32_host     + ch * plane;
            double cm = 0.0, sm = 0.0;
            for (size_t i = 0; i < plane; ++i) {
                const float cv_f = cp[i];
                const float sv_f = sp[i];
                cm += std::isfinite(cv_f) ? static_cast<double>(cv_f) : 0.0;
                sm += std::isfinite(sv_f) ? static_cast<double>(sv_f) : 0.0;
            }
            cm /= static_cast<double>(plane);
            sm /= static_cast<double>(plane);
            if (!std::isfinite(cm)) cm = 0.0;
            if (!std::isfinite(sm)) sm = 0.0;
            double cv = 0.0, sv = 0.0;
            for (size_t i = 0; i < plane; ++i) {
                const float cv_f = cp[i];
                const float sv_f = sp[i];
                const double dc = (std::isfinite(cv_f) ? static_cast<double>(cv_f) : 0.0) - cm;
                const double ds = (std::isfinite(sv_f) ? static_cast<double>(sv_f) : 0.0) - sm;
                cv += dc * dc;
                sv += ds * ds;
            }
            const double cvar = (std::isfinite(cv) && cv >= 0.0) ? (cv / static_cast<double>(plane)) : 0.0;
            const double svar = (std::isfinite(sv) && sv >= 0.0) ? (sv / static_cast<double>(plane)) : 0.0;
            const double cstd = sqrt(cvar + eps);
            const double sstd = sqrt(svar + eps);
            const double ratio = (std::isfinite(cstd) && std::isfinite(sstd) && cstd > 0.0) ? (sstd / cstd) : 1.0;
            const float scale = std::isfinite(ratio) ? static_cast<float>(ratio) : 1.0f;
            const double sh_d = sm - cm * ratio;
            const float shift = std::isfinite(sh_d) ? static_cast<float>(sh_d) : 0.0f;
            for (size_t i = 0; i < plane; ++i) {
                const float x = std::isfinite(cp[i]) ? cp[i] : 0.0f;
                op[i] = clamp11_safe(x * scale + shift);
            }
        }
        return FDIT_SVR2_OK;
    }

    if (method == FDIT_SVR2_COLOR_LAB) {
        if (!std::isfinite(lab_lum_weight)) return FDIT_SVR2_ERR_ARG;
        const float lw = (lab_lum_weight < 0.0f) ? 0.8f : std::min(1.0f, lab_lum_weight);
        if (!use_legacy) {
            return run_lab_colorfix_gpu_sol(content_nchw_f32_host, style_nchw_f32_host, height, width, lw, out_nchw_f32_host, stream);
        }
        /* Step 1: exact wavelet_reconstruction first! */
        std::vector<float> wav(3u * plane);
        int32_t rc = run_wavelet_gpu(content_nchw_f32_host, style_nchw_f32_host, height, width, wav.data(), stream);
        if (rc != FDIT_SVR2_OK) return rc;

        /* Step 2: convert [0,1] sRGB -> D65 CIELAB. */
        std::vector<float> cL(plane), ca(plane), cb(plane);
        std::vector<float> sL(plane), sa(plane), sb(plane);
        const float *wr = wav.data(), *wg = wr + plane, *wb = wg + plane;
        const float *sr = style_nchw_f32_host, *sg = sr + plane, *sbl = sg + plane;
        for (size_t i = 0; i < plane; ++i) {
            const float r0 = clamp01_safe((wr[i] + 1.0f) * 0.5f);
            const float g0 = clamp01_safe((wg[i] + 1.0f) * 0.5f);
            const float b0 = clamp01_safe((wb[i] + 1.0f) * 0.5f);
            rgb01_to_lab(r0, g0, b0, cL[i], ca[i], cb[i]);
            const float r1 = clamp01_safe((sr[i]  + 1.0f) * 0.5f);
            const float g1 = clamp01_safe((sg[i]  + 1.0f) * 0.5f);
            const float b1 = clamp01_safe((sbl[i] + 1.0f) * 0.5f);
            rgb01_to_lab(r1, g1, b1, sL[i], sa[i], sb[i]);
        }
        wav.clear(); wav.shrink_to_fit();

        /* Step 3: exact quantile histogram match on a, b, and (if lw < 1) L. */
        histogram_match_channel_inplace(ca.data(), sa.data(), plane, 0.0f);
        sa.clear(); sa.shrink_to_fit();
        histogram_match_channel_inplace(cb.data(), sb.data(), plane, 0.0f);
        sb.clear(); sb.shrink_to_fit();
        if (lw < 1.0f) {
            histogram_match_channel_inplace(cL.data(), sL.data(), plane, lw);
        }
        sL.clear(); sL.shrink_to_fit();

        /* Step 4: D65 CIELAB -> [0,1] sRGB -> [-1, 1]. */
        float *orr = out_nchw_f32_host, *ogg = orr + plane, *obb = ogg + plane;
        for (size_t i = 0; i < plane; ++i) {
            float r = 0.f, g = 0.f, b = 0.f;
            lab_to_rgb01(cL[i], ca[i], cb[i], r, g, b);
            orr[i] = r * 2.0f - 1.0f;
            ogg[i] = g * 2.0f - 1.0f;
            obb[i] = b * 2.0f - 1.0f;
        }
        return FDIT_SVR2_OK;
    }

    return FDIT_SVR2_ERR_ARG;
    } catch (const std::bad_alloc&) {
        return FDIT_SVR2_ERR_OOM;
    } catch (...) {
        return FDIT_SVR2_ERR_CUDA;
    }
}

/* ============================================================================
 * Public C ABI: End-to-End Sequential Zero-Co-Residency 1-Step Upscaler
 * ============================================================================ */

FDIT_API void fdit_seedvr2_upscale_default_params(FditSeedVr2UpscaleParams* params) {
    if (!params) return;
    memset(params, 0, sizeof(*params));
    params->seed = 42ULL;
    params->noise_scale = 1.0f;
    params->color_fix = FDIT_SVR2_COLOR_WAVELET; /* [FM-36] Fast GPU wavelet (~45ms vs ~1.3s CPU LAB) */
    params->lab_lum_weight = 0.8f;
    params->residency_mode = FDIT_SVR2_MODE_AUTO;
    params->attn_mode = FDIT_SVR2_ATTN_FA2;
    params->vae_enc_tile_px = 512;
    params->vae_enc_overlap_px = 64;
    params->vae_dec_tile_lat = 64;
    params->vae_dec_overlap_lat = 8;
    params->mlp_chunk_tokens = 4096;
    params->attn_chunk_tokens = 4096;
}

FDIT_API void fdit_seedvr2_opt_default_config(FditSeedvr2OptConfig* cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->input_noise_scale      = 0.0f;
    cfg->latent_noise_scale     = 0.0f;
    cfg->latent_soft_knee_sigma = 0.0f;
    cfg->latent_soft_knee_width = 1.0f;
    cfg->resize_ar_strength     = 0.85f;
    cfg->resize_linear_light    = 1;
}

FDIT_API int32_t fdit_seedvr2_set_default_opt_config(const FditSeedvr2OptConfig* cfg) {
    try {
        FditSeedvr2OptConfig next{};
        fdit_seedvr2_opt_default_config(&next);
        if (cfg) {
            if (!validate_svr2_opt_cfg(*cfg)) return FDIT_OPT_ERR_ARG;
            next = *cfg;
        }
        std::lock_guard<std::mutex> lk(g_svr2_opt_mtx);
        g_svr2_opt_cfg = next;
        return FDIT_OPT_OK;
    } catch (...) {
        return FDIT_OPT_ERR_INTERNAL;
    }
}

FDIT_API int32_t fdit_seedvr2_get_default_opt_config(FditSeedvr2OptConfig* out_cfg) {
    if (!out_cfg) return FDIT_OPT_ERR_ARG;
    try {
        std::lock_guard<std::mutex> lk(g_svr2_opt_mtx);
        *out_cfg = g_svr2_opt_cfg;
        return FDIT_OPT_OK;
    } catch (...) {
        return FDIT_OPT_ERR_INTERNAL;
    }
}

FDIT_API int32_t fdit_seedvr2_resolve_upscale_knobs(
    const FditSeedVr2UpscaleParams* params_in,
    float* out_noise_scale,
    float* out_lab_lum_weight)
{
    if (!out_noise_scale || !out_lab_lum_weight) return FDIT_OPT_ERR_ARG;
    float ns = 1.0f, lw = 0.8f;
    const int32_t rc = resolve_seedvr2_knobs_impl(params_in, ns, lw);
    if (rc != FDIT_SVR2_OK) return FDIT_OPT_ERR_ARG;
    *out_noise_scale = ns;
    *out_lab_lum_weight = lw;
    return FDIT_OPT_OK;
}

FDIT_API int32_t fdit_seedvr2_resize_mitchell_rgb8_to_f32(
    const uint8_t* src_rgb8_hwc_host,
    int32_t src_w,
    int32_t src_h,
    float* dst_nchw_f32_host,
    int32_t dst_w,
    int32_t dst_h,
    float ar_strength,
    int32_t linear_light)
{
    try {
        if (!src_rgb8_hwc_host || !dst_nchw_f32_host) return FDIT_OPT_ERR_ARG;
        if ((reinterpret_cast<uintptr_t>(dst_nchw_f32_host) & 3u) != 0u) return FDIT_OPT_ERR_ARG;
        if (src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0 ||
            src_w > kMaxImgDim || src_h > kMaxImgDim ||
            dst_w > kMaxImgDim || dst_h > kMaxImgDim) {
            return FDIT_OPT_ERR_ARG;
        }
        if (static_cast<int64_t>(src_w) > 64LL * static_cast<int64_t>(dst_w) ||
            static_cast<int64_t>(src_h) > 64LL * static_cast<int64_t>(dst_h)) {
            return FDIT_OPT_ERR_ARG;
        }
        if (!std::isfinite(ar_strength) || ar_strength < 0.0f || ar_strength > 1.0f) {
            return FDIT_OPT_ERR_ARG;
        }
        size_t s_px = 0u, s_b = 0u, d_px = 0u, d_b = 0u, tmp_px = 0u, tmp_b = 0u;
        if (!p6_safe_mul(static_cast<size_t>(src_w), static_cast<size_t>(src_h), s_px) ||
            !p6_safe_mul(s_px, 3u, s_b) ||
            !p6_safe_mul(static_cast<size_t>(dst_w), static_cast<size_t>(dst_h), d_px) ||
            !p6_safe_mul(d_px, 3u * sizeof(float), d_b) ||
            !p6_safe_mul(static_cast<size_t>(src_h), static_cast<size_t>(dst_w), tmp_px) ||
            !p6_safe_mul(tmp_px, 3u * sizeof(float), tmp_b)) {
            return FDIT_OPT_ERR_ARG;
        }
        (void)tmp_b;
        if (p6_ptr_overlap(src_rgb8_hwc_host, s_b, dst_nchw_f32_host, d_b)) {
            return FDIT_OPT_ERR_ARG;
        }
        resize_mitchell_rgb8_to_f32_01(src_rgb8_hwc_host, src_w, src_h,
                                       dst_nchw_f32_host, dst_w, dst_h,
                                       ar_strength, linear_light != 0);
        return FDIT_OPT_OK;
    } catch (const std::bad_alloc&) {
        return FDIT_OPT_ERR_OOM;
    } catch (...) {
        return FDIT_OPT_ERR_INTERNAL;
    }
}

FDIT_API int32_t fdit_seedvr2_latent_soft_knee_f32(
    float* lat_nchw_f32,
    int32_t channels,
    int32_t lat_h,
    int32_t lat_w,
    float knee_sigma,
    float knee_width_sigma,
    int32_t is_device_ptr,
    cudaStream_t stream)
{
    try {
        if (!lat_nchw_f32 || (reinterpret_cast<uintptr_t>(lat_nchw_f32) & 3u) != 0u ||
            channels <= 0 || channels > 1024 ||
            lat_h <= 0 || lat_w <= 0 || lat_h > kMaxImgDim || lat_w > kMaxImgDim) {
            return FDIT_OPT_ERR_ARG;
        }
        if (!std::isfinite(knee_sigma) || knee_sigma < 0.0f ||
            !std::isfinite(knee_width_sigma) || knee_width_sigma <= 0.0f) {
            return FDIT_OPT_ERR_ARG;
        }
        if (knee_sigma == 0.0f) return FDIT_OPT_OK; /* disabled -> exact 0 change */
        size_t plane = 0u, tot = 0u;
        if (!p6_safe_mul(static_cast<size_t>(lat_h), static_cast<size_t>(lat_w), plane) ||
            !p6_safe_mul(plane, static_cast<size_t>(channels), tot)) {
            return FDIT_OPT_ERR_ARG;
        }
        (void)tot;
        if (is_device_ptr != 0) {
            p6_latent_soft_knee_kernel<<<static_cast<uint32_t>(channels), 256u, 0, stream>>>(
                lat_nchw_f32, plane, knee_sigma, knee_width_sigma);
            return (cudaGetLastError() == cudaSuccess) ? FDIT_OPT_OK : FDIT_OPT_ERR_CUDA;
        }
        /* Host FP32 path: per-channel RMS sigma, exact 0 change inside [-t, +t]. */
        for (int32_t c = 0; c < channels; ++c) {
            float* ptr = lat_nchw_f32 + static_cast<size_t>(c) * plane;
            double sq = 0.0;
            for (size_t i = 0u; i < plane; ++i) {
                const float v = ptr[i];
                if (std::isfinite(v)) {
                    const double dv = static_cast<double>(v);
                    sq += dv * dv;
                }
            }
            const double ms = (plane > 0u && std::isfinite(sq)) ? (sq / static_cast<double>(plane)) : 0.0;
            const float rms = (ms > 0.0 && std::isfinite(ms)) ? static_cast<float>(std::sqrt(ms)) : 0.0f;
            if (!(rms > 0.0f) || !std::isfinite(rms)) {
                for (size_t i = 0u; i < plane; ++i) {
                    if (!std::isfinite(ptr[i])) ptr[i] = 0.0f;
                }
                continue;
            }
            constexpr float kMaxF = 3.402823466e+38f;
            const double td = static_cast<double>(knee_sigma) * static_cast<double>(rms);
            const double sd = std::max(static_cast<double>(knee_width_sigma) * static_cast<double>(rms), 1e-6);
            const bool t_huge = (!std::isfinite(td) || td >= static_cast<double>(kMaxF));
            const bool s_huge = (!std::isfinite(sd) || sd >= static_cast<double>(kMaxF));
            const double cap_d = td + sd;
            const float inf_cap = (!std::isfinite(cap_d) || cap_d >= static_cast<double>(kMaxF))
                                ? kMaxF : static_cast<float>(cap_d);
            const double inv_sd = s_huge ? 0.0 : (1.0 / sd);
            for (size_t i = 0u; i < plane; ++i) {
                const float z = ptr[i];
                if (!std::isfinite(z)) {
                    ptr[i] = std::isnan(z) ? 0.0f : std::copysign(inf_cap, z);
                    continue;
                }
                if (t_huge || s_huge) continue; /* lim_{s->inf} s*tanh((az-t)/s) = az-t (no Inf*0 NaN!) */
                const double az = static_cast<double>(fabsf(z));
                if (az > td) {
                    const double ex_d = (az - td) * inv_sd;
                    if (ex_d >= 1e-4) {
                        const float ex_f = std::min(static_cast<float>(ex_d), 20.0f);
                        const double out_d = td + sd * static_cast<double>(tanhf(ex_f));
                        const float out_f = (!std::isfinite(out_d) || out_d >= static_cast<double>(kMaxF))
                                          ? kMaxF : static_cast<float>(out_d);
                        ptr[i] = std::copysign(out_f, z);
                    }
                }
            }
        }
        return FDIT_OPT_OK;
    } catch (...) {
        return FDIT_OPT_ERR_INTERNAL;
    }
}

FDIT_API int32_t fdit_seedvr2_upscale_rgb8_opt(
    const char* dit_safetensors_path,
    const char* vae_safetensors_path,
    const uint8_t* in_rgb8_hwc_host,
    int32_t in_width,
    int32_t in_height,
    const FditSeedVr2UpscaleParams* params_in,
    const FditSeedvr2OptConfig* opt_cfg_in,
    uint8_t* out_rgb8_hwc_host,
    FditSeedVr2UpscaleStats* out_stats,
    cudaStream_t stream)
{
    if (!dit_safetensors_path || !vae_safetensors_path || !in_rgb8_hwc_host || !out_rgb8_hwc_host)
        return FDIT_SVR2_ERR_ARG;
    if (in_width < 2 || in_height < 2 || in_width > kMaxImgDim || in_height > kMaxImgDim)
        return FDIT_SVR2_ERR_ARG;

    try {
    struct VaeDeleter {
        void operator()(FditSeedVr2Vae* p) const noexcept { fdit_seedvr2_vae_destroy(p); }
    };
    struct DitDeleter {
        void operator()(FditSeedVr2Dit* p) const noexcept { fdit_seedvr2_dit_destroy(p); }
    };

    FditSeedVr2UpscaleParams p{};
    fdit_seedvr2_upscale_default_params(&p);
    if (params_in) p = *params_in;

    FditSeedvr2OptConfig opt{};
    if (opt_cfg_in) {
        opt = *opt_cfg_in;
    } else {
        std::lock_guard<std::mutex> lk(g_svr2_opt_mtx);
        opt = g_svr2_opt_cfg;
    }
    if (!validate_svr2_opt_cfg(opt)) return FDIT_SVR2_ERR_ARG;

    float noise_scale = 1.0f;
    float resolved_lw = 0.8f;
    if (!std::isfinite(p.noise_scale)) return FDIT_SVR2_ERR_ARG;
    if (p.color_fix == FDIT_SVR2_COLOR_LAB && !std::isfinite(p.lab_lum_weight)) return FDIT_SVR2_ERR_ARG;
    if (std::isfinite(p.lab_lum_weight)) {
        if (resolve_seedvr2_knobs_impl(&p, noise_scale, resolved_lw) != FDIT_SVR2_OK) {
            return FDIT_SVR2_ERR_ARG;
        }
    } else {
        noise_scale = (p.noise_scale < 0.0f) ? 1.0f : p.noise_scale;
    }

    const int32_t tw = (p.target_width  > 0) ? p.target_width  : in_width;
    const int32_t th = (p.target_height > 0) ? p.target_height : in_height;
    if (tw < 2 || th < 2 || tw > kMaxImgDim || th > kMaxImgDim) return FDIT_SVR2_ERR_ARG;
    if (static_cast<int64_t>(in_width)  > 64LL * static_cast<int64_t>(tw) ||
        static_cast<int64_t>(in_height) > 64LL * static_cast<int64_t>(th)) {
        return FDIT_SVR2_ERR_ARG;
    }
    const int32_t ow = tw & ~1; /* exact nodes_seedvr.py:219-221 floor to even */
    const int32_t oh = th & ~1;
    const int32_t pw = (tw + 15) & ~15;
    const int32_t ph = (th + 15) & ~15;
    const int32_t lat_w = pw / 8;
    const int32_t lat_h = ph / 8;
    if (lat_w > kMaxLatDim || lat_h > kMaxLatDim) return FDIT_SVR2_ERR_ARG;

    FditSeedVr2UpscaleStats st{};
    st.out_width = ow; st.out_height = oh;
    st.pad_width = pw; st.pad_height = ph;
    const double t_all = now_ms();
    const size_t base_vram = query_used_vram_bytes();

    /* Stage 0: clamped Mitchell-Netravali (B=1/3, C=1/3) resize -> div_pad(0.0, 16) -> 2x-1. */
    const double t_rs = now_ms();
    const size_t t_plane = static_cast<size_t>(th) * static_cast<size_t>(tw);
    const size_t p_plane = static_cast<size_t>(ph) * static_cast<size_t>(pw);
    std::vector<float> ref_raw(3u * t_plane);
    resize_mitchell_rgb8_to_f32_01(in_rgb8_hwc_host, in_width, in_height, ref_raw.data(), tw, th,
                                   opt.resize_ar_strength, opt.resize_linear_light != 0);

    std::vector<float> pad_raw(3u * p_plane, -1.0f); /* 0.0 in [0,1] -> 2*0 - 1 = -1.0! */
    for (int32_t ch = 0; ch < 3; ++ch) {
        const float* sr = ref_raw.data() + static_cast<size_t>(ch) * t_plane;
        float*       dr = pad_raw.data() + static_cast<size_t>(ch) * p_plane;
        for (int32_t y = 0; y < th; ++y) {
            const float* srow = sr + static_cast<size_t>(y) * static_cast<size_t>(tw);
            float*       drow = dr + static_cast<size_t>(y) * static_cast<size_t>(pw);
            for (int32_t x = 0; x < tw; ++x) drow[x] = srow[x] * 2.0f - 1.0f;
        }
    }
    /* Optional input_noise_scale on active [th, tw] pixels (pad border stays exact -1.0f!). */
    if (opt.input_noise_scale > 0.0f) {
        std::vector<float> in_n(3u * t_plane);
        fill_normal_f32(in_n.data(), in_n.size(), p.seed ^ 0x1B873593ULL, opt.input_noise_scale);
        for (int32_t ch = 0; ch < 3; ++ch) {
            const float* nr = in_n.data() + static_cast<size_t>(ch) * t_plane;
            float*       dr = pad_raw.data() + static_cast<size_t>(ch) * p_plane;
            for (int32_t y = 0; y < th; ++y) {
                const float* nrow = nr + static_cast<size_t>(y) * static_cast<size_t>(tw);
                float*       drow = dr + static_cast<size_t>(y) * static_cast<size_t>(pw);
                for (int32_t x = 0; x < tw; ++x) drow[x] = clamp11_safe(drow[x] + nrow[x]);
            }
        }
    }
    /* Convert ref_raw in-place to [-1, 1] for color_fix (or free if NONE!). */
    if (p.color_fix == FDIT_SVR2_COLOR_NONE) {
        ref_raw.clear(); ref_raw.shrink_to_fit();
    } else {
        for (size_t i = 0; i < ref_raw.size(); ++i) ref_raw[i] = ref_raw[i] * 2.0f - 1.0f;
    }
    st.resize_pad_ms = now_ms() - t_rs;

    /* Stage 1: VAE encode (encoder ONLY!) -> free encoder immediately. */
    const size_t lat_n = 16u * static_cast<size_t>(lat_h) * static_cast<size_t>(lat_w);
    std::vector<float> z_cond(lat_n);
    {
        FditSeedVr2Vae* enc_raw = nullptr;
        int32_t rc = fdit_seedvr2_vae_create(vae_safetensors_path, FDIT_SVR2_VAE_LOAD_ENC, &enc_raw);
        if (rc != FDIT_SVR2_OK) return rc;
        std::unique_ptr<FditSeedVr2Vae, VaeDeleter> enc(enc_raw);
        FditSeedVr2VaeStats vs{};
        fdit_seedvr2_vae_get_stats(enc.get(), &vs);
        st.vae_enc_load_ms = vs.load_ms;
        rc = fdit_seedvr2_vae_encode_f32(enc.get(), pad_raw.data(), ph, pw,
                                         p.vae_enc_tile_px, p.vae_enc_overlap_px,
                                         z_cond.data(), nullptr, stream);
        fdit_seedvr2_vae_get_stats(enc.get(), &vs);
        st.vae_enc_ms = vs.last_encode_ms;
        st.peak_vram_enc_bytes = vs.enc_weights_vram_bytes + vs.peak_scratch_vram_bytes;
        if (rc != FDIT_SVR2_OK) return rc;
    }
    pad_raw.clear(); pad_raw.shrink_to_fit();
    for (size_t i = 0; i < lat_n; ++i) z_cond[i] *= FDIT_SVR2_VAE_SCALE;

    /* Optional latent_noise_scale (0.05..0.12 softens 7B-sharp adversarial crunch on portraits!). */
    if (opt.latent_noise_scale > 0.0f) {
        std::vector<float> ln(lat_n);
        fill_normal_f32(ln.data(), lat_n, p.seed ^ 0x85EBCA6BULL, opt.latent_noise_scale);
        for (size_t i = 0; i < lat_n; ++i) z_cond[i] += ln[i];
    }

    /* Stage 2: 1-step NaDiT flow (x_1 ~ N(0,I), t=1000, x_0 = x_1 - 1.0 * v) -> free NaDiT immediately. */
    std::vector<float> x_1(lat_n), vel(lat_n);
    fill_normal_f32(x_1.data(), lat_n, p.seed, noise_scale);
    {
        FditSeedVr2DitConfig dc{};
        fdit_seedvr2_dit_default_config(&dc);
        dc.residency_mode = p.residency_mode;
        dc.hybrid_resident_blocks = p.hybrid_resident_blocks;
        dc.attn_mode = p.attn_mode;
        dc.mlp_chunk_tokens = p.mlp_chunk_tokens;
        dc.attn_chunk_tokens = p.attn_chunk_tokens;

        FditSeedVr2Dit* dit_raw = nullptr;
        int32_t rc = fdit_seedvr2_dit_create(dit_safetensors_path, &dc, &dit_raw);
        if (rc != FDIT_SVR2_OK) return rc;
        std::unique_ptr<FditSeedVr2Dit, DitDeleter> dit(dit_raw);
        rc = fdit_seedvr2_dit_forward_f32(dit.get(), x_1.data(), z_cond.data(), lat_h, lat_w,
                                          FDIT_SVR2_DEFAULT_T, nullptr, 0, vel.data(), stream);
        FditSeedVr2DitStats ds{};
        fdit_seedvr2_dit_get_stats(dit.get(), &ds);
        st.dit_load_ms = ds.load_ms;
        st.dit_forward_ms = ds.last_forward_ms;
        st.dit_arch = ds.arch;
        st.resident_blocks = ds.resident_blocks;
        st.streamed_blocks = ds.streamed_blocks;
        st.peak_vram_dit_bytes = ds.weights_vram_bytes + ds.streamer_vram_bytes + ds.scratch_vram_bytes;
        if (rc != FDIT_SVR2_OK) return rc;
    }
    z_cond.clear(); z_cond.shrink_to_fit();

    /* x_0 = (x_1 - 1.0 * v) / 0.9152 */
    const float inv_vae_scale = 1.0f / FDIT_SVR2_VAE_SCALE;
    for (size_t i = 0; i < lat_n; ++i) x_1[i] = (x_1[i] - vel[i]) * inv_vae_scale;
    vel.clear(); vel.shrink_to_fit();

    /* Optional pre-decode latent soft-knee outlier spike clamp (0 change inside [-t, +t]). */
    if (opt.latent_soft_knee_sigma > 0.0f) {
        const int32_t krc = fdit_seedvr2_latent_soft_knee_f32(
            x_1.data(), 16, lat_h, lat_w,
            opt.latent_soft_knee_sigma, opt.latent_soft_knee_width,
            /*is_device_ptr=*/0, stream);
        if (krc != FDIT_OPT_OK) return FDIT_SVR2_ERR_ARG;
    }

    /* Stage 3: O(1) row-strip Hann VAE decode -> unpad straight to [th, tw] -> free decoder. */
    std::vector<float> dec_raw;
    if (p.color_fix != FDIT_SVR2_COLOR_NONE) dec_raw.resize(3u * t_plane);
    {
        FditSeedVr2Vae* dec_raw_h = nullptr;
        int32_t rc = fdit_seedvr2_vae_create(vae_safetensors_path, FDIT_SVR2_VAE_LOAD_DEC, &dec_raw_h);
        if (rc != FDIT_SVR2_OK) return rc;
        std::unique_ptr<FditSeedVr2Vae, VaeDeleter> dec(dec_raw_h);
        FditSeedVr2VaeStats vs{};
        fdit_seedvr2_vae_get_stats(dec.get(), &vs);
        st.vae_dec_load_ms = vs.load_ms;

        struct UnpadCtx {
            float* dec_nchw;
            uint8_t* out_rgb8;
            int32_t th, tw, oh, ow;
            size_t t_plane;
        } uctx{dec_raw.empty() ? nullptr : dec_raw.data(), out_rgb8_hwc_host, th, tw, oh, ow, t_plane};

        auto ucb = [](int32_t y0, int32_t nr, int32_t w_pad, const float* hwc, void* u) -> int32_t {
            UnpadCtx* c = static_cast<UnpadCtx*>(u);
            for (int32_t r = 0; r < nr; ++r) {
                const int32_t y = y0 + r;
                const float* sp = hwc + static_cast<size_t>(r) * static_cast<size_t>(w_pad) * 3u;
                if (c->dec_nchw) {
                    if (y >= c->th) break;
                    float* d0 = c->dec_nchw + static_cast<size_t>(y) * static_cast<size_t>(c->tw);
                    float* d1 = d0 + c->t_plane;
                    float* d2 = d1 + c->t_plane;
                    for (int32_t x = 0; x < c->tw; ++x) {
                        const size_t x3 = static_cast<size_t>(x) * 3u;
                        /* Clamp decoded image to [-1, 1] matching ComfyUI IMAGE [0,1] -> 2x-1 boundary. */
                        d0[x] = clamp11_safe(sp[x3 + 0u]);
                        d1[x] = clamp11_safe(sp[x3 + 1u]);
                        d2[x] = clamp11_safe(sp[x3 + 2u]);
                    }
                } else {
                    if (y >= c->oh) break;
                    uint8_t* dp = c->out_rgb8 + static_cast<size_t>(y) * static_cast<size_t>(c->ow) * 3u;
                    const size_t ow3 = static_cast<size_t>(c->ow) * 3u;
                    for (size_t x = 0; x < ow3; ++x) {
                        const float v = clamp01_safe((sp[x] + 1.0f) * 0.5f);
                        dp[x] = static_cast<uint8_t>(lroundf(v * 255.0f));
                    }
                }
            }
            return FDIT_SVR2_OK;
        };

        rc = fdit_seedvr2_vae_decode_stream(dec.get(), x_1.data(), lat_h, lat_w,
                                            p.vae_dec_tile_lat, p.vae_dec_overlap_lat,
                                            ucb, &uctx, stream);
        fdit_seedvr2_vae_get_stats(dec.get(), &vs);
        st.vae_dec_ms = vs.last_decode_ms;
        st.peak_vram_dec_bytes = vs.dec_weights_vram_bytes + vs.peak_scratch_vram_bytes;
        if (rc != FDIT_SVR2_OK) return rc;
    }
    x_1.clear(); x_1.shrink_to_fit();

    /* Stage 4: Color correction (on [-1, 1]) + floor-to-even RGB8 conversion. */
    if (p.color_fix != FDIT_SVR2_COLOR_NONE) {
        const double t_cf = now_ms();
        const float lw = resolved_lw; /* exact 0.0f honored; negative -> 0.8f! */
        int32_t rc = fdit_seedvr2_color_fix_f32(dec_raw.data(), ref_raw.data(), th, tw,
                                                p.color_fix, lw, dec_raw.data(), stream);
        st.color_fix_ms = now_ms() - t_cf;
        if (rc != FDIT_SVR2_OK) return rc;

        const float *r0 = dec_raw.data(), *r1 = r0 + t_plane, *r2 = r1 + t_plane;
        for (int32_t y = 0; y < oh; ++y) {
            uint8_t* dp = out_rgb8_hwc_host + static_cast<size_t>(y) * static_cast<size_t>(ow) * 3u;
            const size_t row = static_cast<size_t>(y) * static_cast<size_t>(tw);
            for (int32_t x = 0; x < ow; ++x) {
                const size_t x3 = static_cast<size_t>(x) * 3u;
                const float vr = clamp01_safe((r0[row + x] + 1.0f) * 0.5f);
                const float vg = clamp01_safe((r1[row + x] + 1.0f) * 0.5f);
                const float vb = clamp01_safe((r2[row + x] + 1.0f) * 0.5f);
                dp[x3 + 0u] = static_cast<uint8_t>(lroundf(vr * 255.0f));
                dp[x3 + 1u] = static_cast<uint8_t>(lroundf(vg * 255.0f));
                dp[x3 + 2u] = static_cast<uint8_t>(lroundf(vb * 255.0f));
            }
        }
    }

    (void)base_vram;
    st.peak_vram_overall_bytes = std::max(st.peak_vram_enc_bytes,
                                          std::max(st.peak_vram_dit_bytes, st.peak_vram_dec_bytes));
    st.total_ms = now_ms() - t_all;
    if (out_stats) *out_stats = st;
    return FDIT_SVR2_OK;
    } catch (const std::bad_alloc&) {
        return FDIT_SVR2_ERR_OOM;
    } catch (...) {
        return FDIT_SVR2_ERR_CUDA;
    }
}

FDIT_API int32_t fdit_seedvr2_upscale_rgb8(
    const char* dit_safetensors_path,
    const char* vae_safetensors_path,
    const uint8_t* in_rgb8_hwc_host,
    int32_t in_width,
    int32_t in_height,
    const FditSeedVr2UpscaleParams* params_in,
    uint8_t* out_rgb8_hwc_host,
    FditSeedVr2UpscaleStats* out_stats,
    cudaStream_t stream)
{
    return fdit_seedvr2_upscale_rgb8_opt(
        dit_safetensors_path, vae_safetensors_path,
        in_rgb8_hwc_host, in_width, in_height,
        params_in, nullptr, out_rgb8_hwc_host, out_stats, stream);
}

} /* extern "C" */
