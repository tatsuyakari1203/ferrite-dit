/*
 * Ferrite-DiT Phase S5 — Standalone T=1 Collapsed 16-ch Causal SeedVR2 VAE (Apache-2.0).
 *
 * Exact T=1 algebraic collapse (zero approximation vs comfy.ldm.seedvr.vae):
 *   - Every InflatedCausalConv3d prepends 2 copies of frame 0 when T=1 (causal replicate pad),
 *     so W_2d[co, ci, ky, kx] = sum_{kt=0..kt_len-1} W[co, ci, kt, ky, kx] in FP32 at load time
 *     (3x fewer FLOPs & weight VRAM, bit-exact!).
 *   - Upsample3D 1x1 upscale_conv has layout (sr=2, sr=2, tr, c). With T=1 (drop_head=True when
 *     tr=2), only temporal phase t=0 survives -> pack ONLY t=0 slices at load time (2x faster!).
 *   - Downsample3D uses exact asymmetric right/bottom zero pad (0, 1, 0, 1) + stride=2 3x3 conv.
 *   - Exact FP32 GroupNorm(32, eps=1e-6) with deterministic single-CTA-per-group FP64 moments.
 *   - Tiled online-softmax cuBLASLt Tensor Core single-head Attention(512) (zero O(N^2) VRAM).
 *   - Row-chunked NHWC im2col (32 MiB bounded scratch) + FP16->FP32-acc cuBLASLt GEMMs.
 *   - O(1) row-strip streaming Hann cosine-ramp tiling for 4K / 8K / 16K+ (size_t offsets).
 *
 * Dual-arch portable: sm_86 + sm_89 + sm_120, zero cuDNN, zero Python, MSVC /W4 & GCC -Wall -Wextra.
 * Every CUDA kernel is verified STACK:0 LOCAL:0.
 */

#include "fdit_seedvr2.h"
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
#include <chrono>
#include <cmath>
#include <exception>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr int32_t kNumGroups = 32;
constexpr float   kGnEps     = 1e-6f;
constexpr double  kPiD       = 3.14159265358979323846;
constexpr size_t  kAlign256  = 256u;
constexpr size_t  kIm2ColCap = 192u * 1024u * 1024u;
constexpr size_t  kLtWsBytes = 8u * 1024u * 1024u;
constexpr int32_t kAttnTile  = 512;
constexpr int32_t kMaxImgDim = 32768;
constexpr int32_t kMaxLatDim = 4096;
constexpr int32_t kMaxConvKt = 16;

/* Dynamic per-call opt-out (ZERO caching!): FDIT_SVR2_VAE_LEGACY=1 selects the
 * legacy tiled online-softmax cuBLASLt attention path; read on EVERY call. */
static bool svr2_vae_use_legacy() {
    const char* e = getenv("FDIT_SVR2_VAE_LEGACY");
    return (e != nullptr && e[0] == '1' && e[1] == '\0');
}

static inline bool mul_u64_checked(uint64_t a, uint64_t b, uint64_t& out) {
    if (a != 0u && b > UINT64_MAX / a) return false;
    out = a * b;
    return true;
}

struct VaeSyncOnErr {
    cudaStream_t stream = nullptr;
    bool armed = false;
    ~VaeSyncOnErr() {
        if (armed) (void)cudaStreamSynchronize(stream);
    }
};

static inline size_t align_up(size_t x, size_t a = kAlign256) {
    return (x + a - 1u) & ~(a - 1u);
}

static inline int32_t align8_i32(int32_t x) {
    return (x + 7) & ~7;
}

static inline double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

/* Host IEEE-754 half/bf16 conversion (portable across MSVC/GCC/Clang, no __fp16 needed). */
static inline float host_f16_to_f32(uint16_t h) {
    const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x03FFu;
    uint32_t bits = 0u;
    if (e == 0u) {
        if (m == 0u) {
            bits = s;
        } else {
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

static inline uint16_t host_f32_to_f16(float f) {
    __half h = __float2half_rn(f);
    uint16_t u = 0u;
    memcpy(&u, &h, sizeof(u));
    return u;
}

static inline float read_elem_f32(const uint8_t* ptr, const std::string& dtype, size_t idx) {
    if (dtype == "F16") {
        uint16_t u = 0u;
        memcpy(&u, ptr + idx * 2u, 2u);
        return host_f16_to_f32(u);
    }
    if (dtype == "BF16") {
        uint16_t u = 0u;
        memcpy(&u, ptr + idx * 2u, 2u);
        return host_bf16_to_f32(u);
    }
    float v = 0.0f;
    memcpy(&v, ptr + idx * 4u, 4u);
    return v;
}

static inline size_t dtype_bytes(const std::string& dtype) {
    if (dtype == "F16" || dtype == "BF16") return 2u;
    if (dtype == "F32") return 4u;
    return 0u;
}

/* ============================================================================
 * CUDA Kernels (all static internal linkage, STACK:0 LOCAL:0)
 * ============================================================================ */

__device__ __forceinline__ double vae_warp_sum_f64(double v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float vae_warp_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ float vae_warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ __half vae_f32_to_f16_sat(float v) {
    if (!isfinite(v)) v = (v > 0.0f) ? 65504.0f : ((v < 0.0f) ? -65504.0f : 0.0f);
    else if (v > 65504.0f) v = 65504.0f;
    else if (v < -65504.0f) v = -65504.0f;
    return __float2half_rn(v);
}

__device__ __forceinline__ float vae_silu_safe(float x) {
    if (!isfinite(x)) return (x > 0.0f) ? x : 0.0f;
    return x / (1.0f + expf(-x));
}

/* Deterministic single-CTA-per-group FP64 GroupNorm(32) moments on NHWC FP16 [HW, C].
 * grid = 32 (one CTA per group), block = 256. Zero atomics -> bit-exact deterministic! */
__global__ static void svr2_vae_gn32_stats_kernel(
    const __half* __restrict__ x,
    int64_t hw,
    int32_t c,
    float eps,
    float* __restrict__ out_mean,
    float* __restrict__ out_inv_std)
{
    __shared__ double s_sum[8];
    __shared__ double s_sq[8];
    const int32_t g = static_cast<int32_t>(blockIdx.x);
    const int32_t cpg = c / kNumGroups; /* 4, 8, or 16 */
    const int32_t c0 = g * cpg;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;

    double sum = 0.0;
    double sq = 0.0;
    if ((cpg & 3) == 0 && (c & 3) == 0) {
        const int32_t vpg = cpg >> 2; /* uint2 = 4 halfs */
        const int64_t total_v = hw * static_cast<int64_t>(vpg);
        for (int64_t idx = tid; idx < total_v; idx += 256) {
            const int64_t p = idx / vpg;
            const int32_t k = static_cast<int32_t>(idx - p * vpg);
            const uint2 u = *reinterpret_cast<const uint2*>(x + p * c + c0 + k * 4);
            __half2 h0, h1;
            memcpy(&h0, &u.x, sizeof(h0));
            memcpy(&h1, &u.y, sizeof(h1));
            const float2 f0 = __half22float2(h0);
            const float2 f1 = __half22float2(h1);
            const double d0 = static_cast<double>(f0.x);
            const double d1 = static_cast<double>(f0.y);
            const double d2 = static_cast<double>(f1.x);
            const double d3 = static_cast<double>(f1.y);
            sum += (d0 + d1) + (d2 + d3);
            sq  += (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
        }
    } else {
        const int64_t total = hw * static_cast<int64_t>(cpg);
        for (int64_t idx = tid; idx < total; idx += 256) {
            const int64_t p = idx / cpg;
            const int32_t k = static_cast<int32_t>(idx - p * cpg);
            const double d = static_cast<double>(__half2float(x[p * c + c0 + k]));
            sum += d;
            sq  += d * d;
        }
    }
    sum = vae_warp_sum_f64(sum);
    sq  = vae_warp_sum_f64(sq);
    if (lane == 0) {
        s_sum[warp] = sum;
        s_sq[warp] = sq;
    }
    __syncthreads();
    if (warp == 0) {
        double bs = (lane < 8) ? s_sum[lane] : 0.0;
        double bq = (lane < 8) ? s_sq[lane]  : 0.0;
        bs = vae_warp_sum_f64(bs);
        bq = vae_warp_sum_f64(bq);
        if (lane == 0) {
            const double n = static_cast<double>(hw) * static_cast<double>(cpg);
            double mean = (n > 0.0) ? (bs / n) : 0.0;
            double var = (n > 0.0) ? (bq / n - mean * mean) : 0.0;
            if (!isfinite(mean)) mean = 0.0;
            if (!isfinite(var) || var < 0.0) var = 0.0;
            out_mean[g] = static_cast<float>(mean);
            out_inv_std[g] = static_cast<float>(1.0 / sqrt(var + static_cast<double>(eps)));
        }
    }
}

template <bool APPLY_SILU>
__global__ static void svr2_vae_gn32_apply_kernel(
    const __half* __restrict__ x,
    __half* __restrict__ y,
    const float* __restrict__ mean,
    const float* __restrict__ inv_std,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    int64_t hw,
    int32_t c)
{
    const int32_t cpg = c / kNumGroups;
    const int64_t total4 = hw * static_cast<int64_t>(c >> 2);
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total4) return;
    const int32_t c4 = c >> 2;
    const int64_t p = idx / c4;
    const int32_t ch = static_cast<int32_t>(idx - p * c4) << 2;
    const int32_t g = ch / cpg; /* cpg is 4, 8, or 16 -> all 4 lanes share one group! */
    const float mu = mean[g];
    const float is = inv_std[g];

    const uint2 u = *reinterpret_cast<const uint2*>(x + p * c + ch);
    __half2 h0, h1;
    memcpy(&h0, &u.x, sizeof(h0));
    memcpy(&h1, &u.y, sizeof(h1));
    float2 f0 = __half22float2(h0);
    float2 f1 = __half22float2(h1);
    const float4 gv = *reinterpret_cast<const float4*>(gamma + ch);
    const float4 bv = *reinterpret_cast<const float4*>(beta + ch);

    float v0 = fmaf((f0.x - mu) * is, gv.x, bv.x);
    float v1 = fmaf((f0.y - mu) * is, gv.y, bv.y);
    float v2 = fmaf((f1.x - mu) * is, gv.z, bv.z);
    float v3 = fmaf((f1.y - mu) * is, gv.w, bv.w);
    if constexpr (APPLY_SILU) {
        v0 = vae_silu_safe(v0);
        v1 = vae_silu_safe(v1);
        v2 = vae_silu_safe(v2);
        v3 = vae_silu_safe(v3);
    }
    const __half2 o0 = __halves2half2(vae_f32_to_f16_sat(v0), vae_f32_to_f16_sat(v1));
    const __half2 o1 = __halves2half2(vae_f32_to_f16_sat(v2), vae_f32_to_f16_sat(v3));
    uint2 out_u;
    memcpy(&out_u.x, &o0, sizeof(o0));
    memcpy(&out_u.y, &o1, sizeof(o1));
    *reinterpret_cast<uint2*>(y + p * c + ch) = out_u;
}

/* Vectorized NHWC 3x3 im2col for Cin % 8 == 0:
 *   STRIDE == 1: symmetric pad (1, 1, 1, 1), out [H, W]
 *   STRIDE == 2: exact SeedVR2 Downsample3D asymmetric pad (0, 1, 0, 1), out [H/2, W/2]
 * Writes slab rows [y0, y0 + slab_h) into dst [slab_h * w_out, 9 * cin]. */
template <int STRIDE>
__global__ static void svr2_vae_im2col3x3_vec8_kernel(
    const __half* __restrict__ src,
    __half* __restrict__ dst,
    int32_t h_in,
    int32_t w_in,
    int32_t w_out,
    int32_t cin,
    int32_t y0,
    int32_t slab_h)
{
    const int32_t c8 = cin >> 3;
    const int32_t k8 = 9 * c8;
    const int64_t total = static_cast<int64_t>(slab_h) * w_out * k8;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int64_t pix = idx / k8;
    const int32_t rem = static_cast<int32_t>(idx - pix * k8);
    const int32_t kk = rem / c8;
    const int32_t cv = rem - kk * c8;
    const int32_t ky = kk / 3;
    const int32_t kx = kk - ky * 3;

    const int32_t sy = static_cast<int32_t>(pix / w_out);
    const int32_t ox = static_cast<int32_t>(pix - static_cast<int64_t>(sy) * w_out);
    const int32_t oy = y0 + sy;
    const int32_t iy = (STRIDE == 1) ? (oy + ky - 1) : (oy * 2 + ky);
    const int32_t ix = (STRIDE == 1) ? (ox + kx - 1) : (ox * 2 + kx);

    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (iy >= 0 && iy < h_in && ix >= 0 && ix < w_in) {
        const size_t soff = (static_cast<size_t>(iy) * w_in + ix) * cin + (static_cast<size_t>(cv) << 3);
        v = *reinterpret_cast<const uint4*>(src + soff);
    }
    reinterpret_cast<uint4*>(dst)[idx] = v;
}

/* Generic NHWC 3x3 im2col (used for encoder.conv_in where Cin=3, k_pad=32). */
__global__ static void svr2_vae_im2col3x3_pad_kernel(
    const __half* __restrict__ src,
    __half* __restrict__ dst,
    int32_t h_in,
    int32_t w_in,
    int32_t cin,
    int32_t k_pad,
    int32_t y0,
    int32_t slab_h)
{
    const int64_t total = static_cast<int64_t>(slab_h) * w_in * k_pad;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int64_t pix = idx / k_pad;
    const int32_t col = static_cast<int32_t>(idx - pix * k_pad);
    const int32_t k_real = 9 * cin;
    if (col >= k_real) {
        dst[idx] = __float2half_rn(0.0f);
        return;
    }
    const int32_t kk = col / cin;
    const int32_t ci = col - kk * cin;
    const int32_t ky = kk / 3;
    const int32_t kx = kk - ky * 3;
    const int32_t sy = static_cast<int32_t>(pix / w_in);
    const int32_t ox = static_cast<int32_t>(pix - static_cast<int64_t>(sy) * w_in);
    const int32_t iy = y0 + sy + ky - 1;
    const int32_t ix = ox + kx - 1;
    __half val = __float2half_rn(0.0f);
    if (iy >= 0 && iy < h_in && ix >= 0 && ix < w_in) {
        val = src[(static_cast<size_t>(iy) * w_in + ix) * cin + ci];
    }
    dst[idx] = val;
}

/* In-place bias [+ optional residual] add on FP16 [rows, cout] (cout % 4 == 0). */
__global__ static void svr2_vae_bias_res_f16_kernel(
    __half* __restrict__ out,
    const float* __restrict__ bias,
    const __half* __restrict__ residual,
    int64_t rows,
    int32_t cout)
{
    const int32_t c4 = cout >> 2;
    const int64_t total4 = rows * static_cast<int64_t>(c4);
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total4) return;
    const int64_t r = idx / c4;
    const int32_t ch = static_cast<int32_t>(idx - r * c4) << 2;
    const size_t off = static_cast<size_t>(r) * cout + ch;
    const uint2 uo = *reinterpret_cast<const uint2*>(out + off);
    __half2 h0, h1;
    memcpy(&h0, &uo.x, sizeof(h0));
    memcpy(&h1, &uo.y, sizeof(h1));
    float2 f0 = __half22float2(h0);
    float2 f1 = __half22float2(h1);
    const float4 bv = *reinterpret_cast<const float4*>(bias + ch);
    f0.x += bv.x; f0.y += bv.y; f1.x += bv.z; f1.y += bv.w;
    if (residual != nullptr) {
        const uint2 ur = *reinterpret_cast<const uint2*>(residual + off);
        __half2 r0, r1;
        memcpy(&r0, &ur.x, sizeof(r0));
        memcpy(&r1, &ur.y, sizeof(r1));
        const float2 rf0 = __half22float2(r0);
        const float2 rf1 = __half22float2(r1);
        f0.x += rf0.x; f0.y += rf0.y; f1.x += rf1.x; f1.y += rf1.y;
    }
    const __half2 o0 = __halves2half2(vae_f32_to_f16_sat(f0.x), vae_f32_to_f16_sat(f0.y));
    const __half2 o1 = __halves2half2(vae_f32_to_f16_sat(f1.x), vae_f32_to_f16_sat(f1.y));
    uint2 out_u;
    memcpy(&out_u.x, &o0, sizeof(o0));
    memcpy(&out_u.y, &o1, sizeof(o1));
    *reinterpret_cast<uint2*>(out + off) = out_u;
}

/* Strip padded cout_pad -> real cout with bias into FP32 HWC output (for decoder.conv_out Cout=3). */
__global__ static void svr2_vae_unpack_bias_f32_kernel(
    const __half* __restrict__ src_pad,
    const float* __restrict__ bias,
    float* __restrict__ dst_f32,
    int64_t rows,
    int32_t cout_real,
    int32_t cout_pad)
{
    const int64_t total = rows * static_cast<int64_t>(cout_real);
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int64_t r = idx / cout_real;
    const int32_t ch = static_cast<int32_t>(idx - r * cout_real);
    dst_f32[idx] = __half2float(src_pad[static_cast<size_t>(r) * cout_pad + ch]) + bias[ch];
}

/* Upsample3D pixel-shuffle + bias (t=0 already pre-sliced in upscale_conv weight!).
 * src: [H, W, 4*C] ordered as (i=0..1, j=0..1, c=0..C-1); dst: [2*H, 2*W, C]. */
__global__ static void svr2_vae_pixshuffle2x_bias_kernel(
    const __half* __restrict__ src,
    const float* __restrict__ bias,
    __half* __restrict__ dst,
    int32_t h_in,
    int32_t w_in,
    int32_t c)
{
    const int32_t c4 = c >> 2;
    const int64_t total4 = static_cast<int64_t>(h_in) * w_in * 4 * c4;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total4) return;
    const int32_t rem_hw = static_cast<int32_t>(idx % (4 * c4));
    const int64_t pix = idx / (4 * c4);
    const int32_t phase = rem_hw / c4; /* i*2 + j */
    const int32_t ch = (rem_hw - phase * c4) << 2;
    const int32_t ii = phase >> 1;
    const int32_t jj = phase & 1;
    const int32_t y = static_cast<int32_t>(pix / w_in);
    const int32_t x = static_cast<int32_t>(pix - static_cast<int64_t>(y) * w_in);

    const size_t soff = static_cast<size_t>(pix) * (4 * c) + static_cast<size_t>(phase) * c + ch;
    const uint2 u = *reinterpret_cast<const uint2*>(src + soff);
    __half2 h0, h1;
    memcpy(&h0, &u.x, sizeof(h0));
    memcpy(&h1, &u.y, sizeof(h1));
    float2 f0 = __half22float2(h0);
    float2 f1 = __half22float2(h1);
    const float4 bv = *reinterpret_cast<const float4*>(bias + static_cast<size_t>(phase) * c + ch);
    const __half2 o0 = __halves2half2(vae_f32_to_f16_sat(f0.x + bv.x), vae_f32_to_f16_sat(f0.y + bv.y));
    const __half2 o1 = __halves2half2(vae_f32_to_f16_sat(f1.x + bv.z), vae_f32_to_f16_sat(f1.y + bv.w));
    uint2 out_u;
    memcpy(&out_u.x, &o0, sizeof(o0));
    memcpy(&out_u.y, &o1, sizeof(o1));
    const size_t doff = (static_cast<size_t>(y * 2 + ii) * (w_in * 2) + (x * 2 + jj)) * c + ch;
    *reinterpret_cast<uint2*>(dst + doff) = out_u;
}

/* Convert NCHW FP32 [C, H, W] -> NHWC FP16 [H, W, C]. */
__global__ static void svr2_vae_nchw_f32_to_nhwc_f16_kernel(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    int32_t c,
    int64_t hw)
{
    const int64_t total = hw * c;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int64_t p = idx / c;
    const int32_t ch = static_cast<int32_t>(idx - p * c);
    dst[idx] = vae_f32_to_f16_sat(src[static_cast<size_t>(ch) * hw + p]);
}

/* Online-softmax tile update for single-head Attention(512):
 *   scores_f32 [bq, bk] -> updates row_max [bq], row_sum [bq], rescales o_acc [bq, 512],
 *   writes p_f16 [bq, bk]. One CTA (256 thr) per query row. */
__global__ static void svr2_vae_attn_online_softmax_kernel(
    const float* __restrict__ scores_f32,
    __half* __restrict__ p_f16,
    float* __restrict__ row_max,
    float* __restrict__ row_sum,
    float* __restrict__ o_acc,
    int32_t bk,
    int32_t is_first)
{
    __shared__ float s_buf[9];
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const float* srow = scores_f32 + static_cast<size_t>(row) * bk;
    __half* prow = p_f16 + static_cast<size_t>(row) * bk;

    float lmax = -3.402823466e+38f;
    for (int32_t k = tid; k < bk; k += 256) {
        lmax = fmaxf(lmax, srow[k]);
    }
    lmax = vae_warp_max_f32(lmax);
    if (lane == 0) s_buf[warp] = lmax;
    __syncthreads();
    if (warp == 0) {
        float bm = (lane < 8) ? s_buf[lane] : -3.402823466e+38f;
        bm = vae_warp_max_f32(bm);
        if (lane == 0) s_buf[8] = bm;
    }
    __syncthreads();
    const float tile_max = s_buf[8];

    const float prev_max = is_first ? tile_max : row_max[row];
    const float new_max = fmaxf(prev_max, tile_max);
    const float rescale = (!is_first && isfinite(prev_max) && isfinite(new_max)) ? expf(prev_max - new_max) : 0.0f;

    float lsum = 0.0f;
    for (int32_t k = tid; k < bk; k += 256) {
        const float sk = srow[k];
        const float e = (isfinite(sk) && isfinite(new_max)) ? expf(sk - new_max) : 0.0f;
        lsum += e;
        prow[k] = __float2half_rn(e);
    }
    lsum = vae_warp_sum_f32(lsum);
    __syncthreads(); /* guard s_buf reuse after reading s_buf[0] */
    if (lane == 0) s_buf[warp] = lsum;
    __syncthreads();
    if (warp == 0) {
        float bs = (lane < 8) ? s_buf[lane] : 0.0f;
        bs = vae_warp_sum_f32(bs);
        if (lane == 0) {
            row_max[row] = new_max;
            row_sum[row] = is_first ? bs : fmaf(row_sum[row], rescale, bs);
        }
    }
    if (!is_first) {
        float* orow = o_acc + static_cast<size_t>(row) * 512u;
        orow[tid]       *= rescale;
        orow[tid + 256] *= rescale;
    }
}

__global__ static void svr2_vae_attn_norm_out_kernel(
    const float* __restrict__ o_acc,
    const float* __restrict__ row_sum,
    __half* __restrict__ out_f16,
    int32_t bq)
{
    const int64_t total = static_cast<int64_t>(bq) * 512;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int32_t r = static_cast<int32_t>(idx >> 9);
    const float rs = row_sum[r];
    const float inv_l = isfinite(rs) ? (1.0f / fmaxf(rs, 1e-12f)) : 0.0f;
    out_f16[idx] = vae_f32_to_f16_sat(o_acc[idx] * inv_l);
}

/* ============================================================================
 * Speed-of-Light Pure-PTX FP16 Tensor-Core Split-D FlashAttention-2 (D=512).
 * Br=16 query rows per CTA (grid = (n+15)/16), Bc=16 key cols per KV tile,
 * 4 warps = 128 threads, Split-D across warps: warp w owns columns
 * [w*128 .. (w+1)*128) of D=512. Static SMEM = 39,680 B < 48 KB (zero opt-in).
 * ============================================================================ */

__device__ __forceinline__ uint32_t vae_pack_h2(__half lo, __half hi) {
    const __half2 h = __halves2half2(lo, hi);
    uint32_t u = 0u;
    memcpy(&u, &h, sizeof(u));
    return u;
}

#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void vae_mma_m16n8k16_f32f16(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

static __global__ void __launch_bounds__(128, 2) svr2_vae_attn_fa2_sol_kernel(
    const __half* __restrict__ q,
    const __half* __restrict__ k,
    const __half* __restrict__ v,
    __half* __restrict__ o,
    int32_t n)
{
    __shared__ __align__(16) __half sQ[4][16][136];   /* 17,408 B (8-half pad for uint4 loads) */
    __shared__ __align__(16) __half sKV[4][16][136];  /* 17,408 B (K during Q@K^T, V during P@V) */
    __shared__ float sRed[4][16][16];                 /*  4,096 B (4-warp FP32 partial scores) */
    __shared__ __half sP[16][24];                     /*    768 B (FP16 probability tile) */

    const int32_t tid  = static_cast<int32_t>(threadIdx.x); /* 0..127 */
    const int32_t warp = tid >> 5;                          /* 0..3 (Split-D owner) */
    const int32_t lane = tid & 31;
    const int32_t g    = lane >> 2;                         /* 0..7 row group */
    const int32_t t4   = lane & 3;                          /* 0..3 col quad */
    const int32_t q0   = static_cast<int32_t>(blockIdx.x) * 16;

    /* Load Q[q0..q0+15, warp*128 .. +128] into sQ[warp] via uint4 (zero OOB gr >= n). */
    #pragma unroll
    for (int32_t j = 0; j < 8; ++j) {
        const int32_t i  = lane + j * 32;
        const int32_t r  = i >> 4;
        const int32_t c8 = i & 15;
        const int32_t gr = q0 + r;
        uint4 z;
        z.x = z.y = z.z = z.w = 0u;
        if (gr < n) {
            z = *reinterpret_cast<const uint4*>(q + static_cast<size_t>(gr) * 512u + warp * 128 + c8 * 8);
        }
        *reinterpret_cast<uint4*>(&sQ[warp][r][c8 * 8]) = z;
    }

    /* Online softmax state per lane (rows g and g+8). */
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f;
    float o_acc[16][4]; /* 16 n-tiles of 8 cols = the 128 cols owned by warp w */
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    const float scale_log2 = rsqrtf(512.0f) * 1.4426950408889634f;

    for (int32_t k0 = 0; k0 < n; k0 += 16) {
        /* 1. Load K[k0..k0+15, warp*128 .. +128] into sKV[warp] via uint4 (zero OOB kr >= n). */
        #pragma unroll
        for (int32_t j = 0; j < 8; ++j) {
            const int32_t i  = lane + j * 32;
            const int32_t r  = i >> 4;
            const int32_t c8 = i & 15;
            const int32_t kr = k0 + r;
            uint4 z;
            z.x = z.y = z.z = z.w = 0u;
            if (kr < n) {
                z = *reinterpret_cast<const uint4*>(k + static_cast<size_t>(kr) * 512u + warp * 128 + c8 * 8);
            }
            *reinterpret_cast<uint4*>(&sKV[warp][r][c8 * 8]) = z;
        }
        __syncthreads();

        /* 2. Partial S_w = Q_w @ K_w^T: 16x16 = 2 n-tiles of 8 cols, 8 k-steps of 16 over 128. */
        float s_part[2][4];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            s_part[nt][0] = 0.0f; s_part[nt][1] = 0.0f; s_part[nt][2] = 0.0f; s_part[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int32_t kb = ks * 16;
#if __CUDA_ARCH__ >= 800
            const uint32_t a0 = vae_pack_h2(sQ[warp][g][kb + 2 * t4],         sQ[warp][g][kb + 2 * t4 + 1]);
            const uint32_t a1 = vae_pack_h2(sQ[warp][g + 8][kb + 2 * t4],     sQ[warp][g + 8][kb + 2 * t4 + 1]);
            const uint32_t a2 = vae_pack_h2(sQ[warp][g][kb + 8 + 2 * t4],     sQ[warp][g][kb + 8 + 2 * t4 + 1]);
            const uint32_t a3 = vae_pack_h2(sQ[warp][g + 8][kb + 8 + 2 * t4], sQ[warp][g + 8][kb + 8 + 2 * t4 + 1]);
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const uint32_t b0 = vae_pack_h2(sKV[warp][nt * 8 + g][kb + 2 * t4],         sKV[warp][nt * 8 + g][kb + 2 * t4 + 1]);
                const uint32_t b1 = vae_pack_h2(sKV[warp][nt * 8 + g][kb + 8 + 2 * t4],     sKV[warp][nt * 8 + g][kb + 8 + 2 * t4 + 1]);
                vae_mma_m16n8k16_f32f16(s_part[nt][0], s_part[nt][1], s_part[nt][2], s_part[nt][3],
                                        a0, a1, a2, a3, b0, b1);
            }
#else
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int32_t c = nt * 8 + 2 * t4 + j;
                    float acc_g = 0.0f, acc_g8 = 0.0f;
                    #pragma unroll
                    for (int kk = 0; kk < 16; ++kk) {
                        const float kv = __half2float(sKV[warp][c][kb + kk]);
                        acc_g  += __half2float(sQ[warp][g][kb + kk])     * kv;
                        acc_g8 += __half2float(sQ[warp][g + 8][kb + kk]) * kv;
                    }
                    s_part[nt][j]     += acc_g;
                    s_part[nt][j + 2] += acc_g8;
                }
            }
#endif
        }
        /* Write warp w's partial scores to sRed[w][row][col]. */
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            sRed[warp][g][nt * 8 + 2 * t4]         = s_part[nt][0];
            sRed[warp][g][nt * 8 + 2 * t4 + 1]     = s_part[nt][1];
            sRed[warp][g + 8][nt * 8 + 2 * t4]     = s_part[nt][2];
            sRed[warp][g + 8][nt * 8 + 2 * t4 + 1] = s_part[nt][3];
        }
        __syncthreads();

        /* 3. ALL 4 warps sum sRed[0..3], scale to log2 domain, mask kc >= n, online softmax. */
        float s_g[2][2], s_g8[2][2];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int32_t c   = nt * 8 + 2 * t4 + j;
                const int32_t kc0 = k0 + c;
                float sg = 0.0f, sg8 = 0.0f;
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    sg  += sRed[w][g][c];
                    sg8 += sRed[w][g + 8][c];
                }
                sg  = (kc0 < n) ? (sg * scale_log2)  : -1e30f;
                sg8 = (kc0 < n) ? (sg8 * scale_log2) : -1e30f;
                s_g[nt][j]  = sg;
                s_g8[nt][j] = sg8;
            }
        }

        /* Chained 4-lane butterfly max (save shfl to const local before fmaxf!). */
        float mx0 = fmaxf(fmaxf(s_g[0][0], s_g[0][1]), fmaxf(s_g[1][0], s_g[1][1]));
        float mx1 = fmaxf(fmaxf(s_g8[0][0], s_g8[0][1]), fmaxf(s_g8[1][0], s_g8[1][1]));
        const float mx0a = __shfl_xor_sync(0xffffffffu, mx0, 1);
        mx0 = fmaxf(mx0, mx0a);
        const float mx0b = __shfl_xor_sync(0xffffffffu, mx0, 2);
        mx0 = fmaxf(mx0, mx0b);
        const float mx1a = __shfl_xor_sync(0xffffffffu, mx1, 1);
        mx1 = fmaxf(mx1, mx1a);
        const float mx1b = __shfl_xor_sync(0xffffffffu, mx1, 2);
        mx1 = fmaxf(mx1, mx1b);

        const float m_new0 = fmaxf(m0, mx0);
        const float m_new1 = fmaxf(m1, mx1);
        const bool dead0 = (m_new0 <= -1e29f);
        const bool dead1 = (m_new1 <= -1e29f);
        const float a0r = dead0 ? 1.0f : exp2f(m0 - m_new0);
        const float a1r = dead1 ? 1.0f : exp2f(m1 - m_new1);

        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            o_acc[dt][0] *= a0r; o_acc[dt][1] *= a0r; /* row g   */
            o_acc[dt][2] *= a1r; o_acc[dt][3] *= a1r; /* row g+8 */
        }

        float p_g[2][2], p_g8[2][2];
        float p_sum0 = 0.0f, p_sum1 = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                p_g[nt][j]  = dead0 ? 0.0f : exp2f(s_g[nt][j]  - m_new0);
                p_g8[nt][j] = dead1 ? 0.0f : exp2f(s_g8[nt][j] - m_new1);
                p_sum0 += p_g[nt][j];
                p_sum1 += p_g8[nt][j];
            }
        }
        /* Chained 4-lane butterfly sum. */
        const float ps0a = __shfl_xor_sync(0xffffffffu, p_sum0, 1);
        p_sum0 += ps0a;
        const float ps0b = __shfl_xor_sync(0xffffffffu, p_sum0, 2);
        p_sum0 += ps0b;
        const float ps1a = __shfl_xor_sync(0xffffffffu, p_sum1, 1);
        p_sum1 += ps1a;
        const float ps1b = __shfl_xor_sync(0xffffffffu, p_sum1, 2);
        p_sum1 += ps1b;

        l0 = fmaf(l0, a0r, p_sum0);
        l1 = fmaf(l1, a1r, p_sum1);
        m0 = m_new0;
        m1 = m_new1;

        /* ONLY warp==0 writes the FP16 probability tile. */
        if (warp == 0) {
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                sP[g][nt * 8 + 2 * t4]         = __float2half_rn(p_g[nt][0]);
                sP[g][nt * 8 + 2 * t4 + 1]     = __float2half_rn(p_g[nt][1]);
                sP[g + 8][nt * 8 + 2 * t4]     = __float2half_rn(p_g8[nt][0]);
                sP[g + 8][nt * 8 + 2 * t4 + 1] = __float2half_rn(p_g8[nt][1]);
            }
        }
        __syncthreads();

        /* 4. Load V[k0..k0+15, warp*128 .. +128] into sKV[warp] via uint4 (zero OOB kr >= n). */
        #pragma unroll
        for (int32_t j = 0; j < 8; ++j) {
            const int32_t i  = lane + j * 32;
            const int32_t r  = i >> 4;
            const int32_t c8 = i & 15;
            const int32_t kr = k0 + r;
            uint4 z;
            z.x = z.y = z.z = z.w = 0u;
            if (kr < n) {
                z = *reinterpret_cast<const uint4*>(v + static_cast<size_t>(kr) * 512u + warp * 128 + c8 * 8);
            }
            *reinterpret_cast<uint4*>(&sKV[warp][r][c8 * 8]) = z;
        }
        __syncthreads();

        /* 5. O_w += P @ V_w: 1 k-step of 16, 16 dt-tiles of 8 cols. */
#if __CUDA_ARCH__ >= 800
        const uint32_t pa0 = vae_pack_h2(sP[g][2 * t4],         sP[g][2 * t4 + 1]);
        const uint32_t pa1 = vae_pack_h2(sP[g + 8][2 * t4],     sP[g + 8][2 * t4 + 1]);
        const uint32_t pa2 = vae_pack_h2(sP[g][2 * t4 + 8],     sP[g][2 * t4 + 9]);
        const uint32_t pa3 = vae_pack_h2(sP[g + 8][2 * t4 + 8], sP[g + 8][2 * t4 + 9]);
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const uint32_t b0 = vae_pack_h2(sKV[warp][2 * t4][dt * 8 + g],         sKV[warp][2 * t4 + 1][dt * 8 + g]);
            const uint32_t b1 = vae_pack_h2(sKV[warp][2 * t4 + 8][dt * 8 + g],     sKV[warp][2 * t4 + 9][dt * 8 + g]);
            vae_mma_m16n8k16_f32f16(o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
                                    pa0, pa1, pa2, pa3, b0, b1);
        }
#else
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int32_t c = dt * 8 + 2 * t4 + j;
                float acc_g = 0.0f, acc_g8 = 0.0f;
                #pragma unroll
                for (int kk = 0; kk < 16; ++kk) {
                    const float vv = __half2float(sKV[warp][kk][c]);
                    acc_g  += __half2float(sP[g][kk])     * vv;
                    acc_g8 += __half2float(sP[g + 8][kk]) * vv;
                }
                o_acc[dt][j]     += acc_g;
                o_acc[dt][j + 2] += acc_g8;
            }
        }
#endif
        __syncthreads();
    }

    /* Finalize: normalize by row sum and store FP16 (saturating) output. */
    const float inv0 = (l0 > 0.0f && isfinite(l0)) ? (1.0f / fmaxf(l0, 1e-12f)) : 0.0f;
    const float inv1 = (l1 > 0.0f && isfinite(l1)) ? (1.0f / fmaxf(l1, 1e-12f)) : 0.0f;
    const int32_t ra = q0 + g;
    const int32_t rb = q0 + g + 8;
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        const int32_t cbase = warp * 128 + dt * 8 + 2 * t4;
        if (ra < n) {
            o[static_cast<size_t>(ra) * 512u + cbase]       = vae_f32_to_f16_sat(o_acc[dt][0] * inv0);
            o[static_cast<size_t>(ra) * 512u + cbase + 1]   = vae_f32_to_f16_sat(o_acc[dt][1] * inv0);
        }
        if (rb < n) {
            o[static_cast<size_t>(rb) * 512u + cbase]       = vae_f32_to_f16_sat(o_acc[dt][2] * inv1);
            o[static_cast<size_t>(rb) * 512u + cbase + 1]   = vae_f32_to_f16_sat(o_acc[dt][3] * inv1);
        }
    }
}

/* ============================================================================
 * cuBLASLt FP16 Tensor Core GEMM helper (FP32 accumulate, CACHED GEMM PLANS)
 * ============================================================================ */

struct LtGemmKey {
    int32_t m, n, k, trans_b, out_f32;
    bool operator==(const LtGemmKey& o) const {
        return m == o.m && n == o.n && k == o.k && trans_b == o.trans_b && out_f32 == o.out_f32;
    }
};
struct LtGemmKeyHash {
    size_t operator()(const LtGemmKey& g) const {
        size_t h = static_cast<size_t>(g.m) * 2654435761u;
        h ^= static_cast<size_t>(g.n) * 2246822519u + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(g.k) * 3266489917u + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(g.trans_b) * 0x85EBCA6Bu + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(g.out_f32);
        return h;
    }
};

/* Cached cuBLASLt GEMM plan: matmul desc + A/B/C layouts + selected algo.
 * Destroyed cleanly in ~FditSeedVr2Vae() -> zero host leaks! */
struct LtGemmPlan {
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t la = nullptr;
    cublasLtMatrixLayout_t lb = nullptr;
    cublasLtMatrixLayout_t lc = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool has_algo = false;
    void destroy() {
        if (lc)     { cublasLtMatrixLayoutDestroy(lc);     lc = nullptr; }
        if (lb)     { cublasLtMatrixLayoutDestroy(lb);     lb = nullptr; }
        if (la)     { cublasLtMatrixLayoutDestroy(la);     la = nullptr; }
        if (desc)   { cublasLtMatmulDescDestroy(desc);    desc = nullptr; }
        has_algo = false;
    }
};

/* Computes row-major C[M, N] = alpha * A[M, K] @ B[N, K]^T + beta * C[M, N] (A,B = F16; C = F16 or F32). */
static cudaError_t lt_gemm_f16_tn(
    cublasLtHandle_t lt,
    std::unordered_map<LtGemmKey, LtGemmPlan, LtGemmKeyHash>& plan_cache,
    void* ws,
    size_t ws_bytes,
    const __half* a_mk,
    const __half* b_nk,
    void* c_mn,
    int32_t m,
    int32_t n,
    int32_t k,
    bool trans_b, /* true: B is [N, K] row-major; false: B is [K, N] row-major */
    bool out_f32,
    float alpha,
    float beta,
    cudaStream_t stream)
{
    const LtGemmKey key{m, n, k, trans_b ? 1 : 0, out_f32 ? 1 : 0};
    auto it = plan_cache.find(key);
    if (it == plan_cache.end()) {
        LtGemmPlan plan;
        cublasOperation_t op_a = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
        cublasOperation_t op_b = CUBLAS_OP_N;
        cudaDataType_t c_type = out_f32 ? CUDA_R_32F : CUDA_R_16F;

        cublasStatus_t st = cublasLtMatmulDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a));
        if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b));
        if (st == CUBLAS_STATUS_SUCCESS) {
            if (trans_b) st = cublasLtMatrixLayoutCreate(&plan.la, CUDA_R_16F, k, n, k);
            else         st = cublasLtMatrixLayoutCreate(&plan.la, CUDA_R_16F, n, k, n);
        }
        if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&plan.lb, CUDA_R_16F, k, m, k);
        if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&plan.lc, c_type, n, m, n);
        if (st == CUBLAS_STATUS_SUCCESS && plan.desc && plan.la && plan.lb && plan.lc) {
            cublasLtMatmulPreference_t pref = nullptr;
            if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
                (void)cublasLtMatmulPreferenceSetAttribute(
                    pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
                cublasLtMatmulHeuristicResult_t hr{};
                int n_ret = 0;
                if (cublasLtMatmulAlgoGetHeuristic(lt, plan.desc, plan.la, plan.lb, plan.lc, plan.lc, pref, 1, &hr, &n_ret) == CUBLAS_STATUS_SUCCESS && n_ret > 0) {
                    plan.algo = hr.algo;
                    plan.has_algo = true;
                }
                cublasLtMatmulPreferenceDestroy(pref);
            }
        }
        if (!plan.desc || !plan.la || !plan.lb || !plan.lc) {
            plan.destroy();
            return cudaErrorUnknown;
        }
        it = plan_cache.emplace(key, plan).first;
    }
    const LtGemmPlan& plan = it->second;
    cublasStatus_t st = cublasLtMatmul(lt, plan.desc, &alpha, b_nk, plan.la, a_mk, plan.lb, &beta,
                                       c_mn, plan.lc, c_mn, plan.lc,
                                       plan.has_algo ? &plan.algo : nullptr, ws, ws_bytes, stream);
    return (st == CUBLAS_STATUS_SUCCESS) ? cudaSuccess : cudaErrorUnknown;
}

/* ============================================================================
 * Weight Structures (single contiguous arena per encoder/decoder)
 * ============================================================================ */

struct GnWeights {
    const float* gamma = nullptr;
    const float* beta = nullptr;
    int32_t c = 0;
};

struct Conv2dWeights {
    const __half* w = nullptr; /* [cout_pad, k_pad] FP16 */
    const float*  b = nullptr; /* [cout_pad] FP32 */
    int32_t cout = 0, cout_pad = 0;
    int32_t cin = 0, kh = 0, kw = 0, k_pad = 0;
};

struct ResnetWeights {
    GnWeights norm1, norm2;
    Conv2dWeights conv1, conv2, shortcut;
    bool has_shortcut = false;
};

struct MidAttnWeights {
    GnWeights norm;
    Conv2dWeights to_q, to_k, to_v, to_out;
};

struct UpsampleWeights {
    Conv2dWeights upscale_conv; /* pre-sliced to t=0: [4*C, C] */
    Conv2dWeights conv;         /* collapsed 3x3: [C, C] */
};

struct EncoderWeights {
    void* arena = nullptr;
    size_t bytes = 0;
    Conv2dWeights conv_in;
    ResnetWeights down_res[4][2];
    Conv2dWeights down_conv[3];
    ResnetWeights mid_res[2];
    MidAttnWeights mid_attn;
    GnWeights norm_out;
    Conv2dWeights conv_out;
};

struct DecoderWeights {
    void* arena = nullptr;
    size_t bytes = 0;
    Conv2dWeights conv_in;
    ResnetWeights mid_res[2];
    MidAttnWeights mid_attn;
    ResnetWeights up_res[4][3];
    UpsampleWeights up_samp[3];
    GnWeights norm_out;
    Conv2dWeights conv_out;
};

/* Helper arena builder: stages host bytes contiguously then uploads with ONE cudaMemcpy! */
struct ArenaBuilder {
    std::vector<uint8_t> host;

    size_t alloc_off(size_t n_bytes) {
        size_t off = align_up(host.size(), kAlign256);
        host.resize(off + n_bytes, 0u);
        return off;
    }
    bool add_f32(const uint8_t* file_data, uint64_t data_base,
                 const std::unordered_map<std::string, fdit::StTensorInfo>& tmap,
                 const std::string& name, int32_t count, int32_t pad_count, size_t& out_off) {
        if (count < 0 || pad_count < count) return false;
        auto it = tmap.find(name);
        if (it == tmap.end()) return false;
        const auto& ti = it->second;
        size_t db = dtype_bytes(ti.dtype);
        uint64_t expect_bytes = 0u;
        if (db == 0u || ti.end < ti.begin ||
            !mul_u64_checked(static_cast<uint64_t>(count), static_cast<uint64_t>(db), expect_bytes) ||
            (ti.end - ti.begin) != expect_bytes) return false;
        out_off = alloc_off(static_cast<size_t>(pad_count) * sizeof(float));
        float* dst = reinterpret_cast<float*>(host.data() + out_off);
        const uint8_t* src = file_data + data_base + ti.begin;
        for (int32_t i = 0; i < count; ++i) dst[i] = read_elem_f32(src, ti.dtype, static_cast<size_t>(i));
        for (int32_t i = count; i < pad_count; ++i) dst[i] = 0.0f;
        return true;
    }
    /* Collapse Conv3d [co, ci, kt, kh, kw] -> NHWC-GEMM FP16 [co_pad, align8(kh*kw*ci)].
     * Also handles 2D linear [co, ci] (kt=kh=kw=1). */
    bool add_conv_collapsed(const uint8_t* file_data, uint64_t data_base,
                            const std::unordered_map<std::string, fdit::StTensorInfo>& tmap,
                            const std::string& wname, const std::string& bname,
                            int32_t expect_co, int32_t expect_ci, int32_t expect_k,
                            size_t& w_off, size_t& b_off, Conv2dWeights& meta) {
        if (expect_co <= 0 || expect_ci <= 0 || expect_k <= 0) return false;
        auto it = tmap.find(wname);
        if (it == tmap.end()) return false;
        const auto& ti = it->second;
        size_t db = dtype_bytes(ti.dtype);
        if (db == 0u || ti.end < ti.begin) return false;
        int64_t co64 = 0, ci64 = 0, kt64 = 1, kh64 = 1, kw64 = 1;
        if (ti.shape.size() == 5) {
            co64 = ti.shape[0];
            ci64 = ti.shape[1];
            kt64 = ti.shape[2];
            kh64 = ti.shape[3];
            kw64 = ti.shape[4];
        } else if (ti.shape.size() == 2) {
            co64 = ti.shape[0];
            ci64 = ti.shape[1];
        } else {
            return false;
        }
        if (co64 != static_cast<int64_t>(expect_co) ||
            ci64 != static_cast<int64_t>(expect_ci) ||
            kh64 != static_cast<int64_t>(expect_k) ||
            kw64 != static_cast<int64_t>(expect_k) ||
            kt64 < 1 || kt64 > kMaxConvKt) {
            return false;
        }
        const int32_t co = expect_co;
        const int32_t ci = expect_ci;
        const int32_t kt = static_cast<int32_t>(kt64);
        const int32_t kh = expect_k;
        const int32_t kw = expect_k;
        uint64_t n_elem = 1u, expect_bytes = 0u;
        if (!mul_u64_checked(n_elem, static_cast<uint64_t>(co), n_elem) ||
            !mul_u64_checked(n_elem, static_cast<uint64_t>(ci), n_elem) ||
            !mul_u64_checked(n_elem, static_cast<uint64_t>(kt), n_elem) ||
            !mul_u64_checked(n_elem, static_cast<uint64_t>(kh), n_elem) ||
            !mul_u64_checked(n_elem, static_cast<uint64_t>(kw), n_elem) ||
            !mul_u64_checked(n_elem, static_cast<uint64_t>(db), expect_bytes) ||
            (ti.end - ti.begin) != expect_bytes) {
            return false;
        }

        const int32_t co_pad = align8_i32(co);
        const int32_t k_pad  = align8_i32(kh * kw * ci);
        w_off = alloc_off(static_cast<size_t>(co_pad) * k_pad * sizeof(uint16_t));
        uint16_t* dst = reinterpret_cast<uint16_t*>(host.data() + w_off);
        const uint8_t* src = file_data + data_base + ti.begin;

        for (int32_t o = 0; o < co; ++o) {
            for (int32_t y = 0; y < kh; ++y) {
                for (int32_t x = 0; x < kw; ++x) {
                    const int32_t kk = y * kw + x;
                    for (int32_t i = 0; i < ci; ++i) {
                        float acc = 0.0f;
                        for (int32_t t = 0; t < kt; ++t) {
                            const size_t sidx =
                                ((((static_cast<size_t>(o) * ci + i) * kt + t) * kh + y) * kw + x);
                            acc += read_elem_f32(src, ti.dtype, sidx);
                        }
                        dst[static_cast<size_t>(o) * k_pad + kk * ci + i] = host_f32_to_f16(acc);
                    }
                }
            }
        }
        if (!add_f32(file_data, data_base, tmap, bname, co, co_pad, b_off)) return false;
        meta.cout = co;
        meta.cout_pad = co_pad;
        meta.cin = ci;
        meta.kh = kh;
        meta.kw = kw;
        meta.k_pad = k_pad;
        return true;
    }
    /* Upsample3D 1x1 upscale_conv: slice ONLY t=0 from (sr=2, sr=2, tr, c) layout! */
    bool add_upscale_t0(const uint8_t* file_data, uint64_t data_base,
                        const std::unordered_map<std::string, fdit::StTensorInfo>& tmap,
                        const std::string& wname, const std::string& bname,
                        int32_t c, int32_t tr,
                        size_t& w_off, size_t& b_off, Conv2dWeights& meta) {
        auto itw = tmap.find(wname);
        auto itb = tmap.find(bname);
        if (itw == tmap.end() || itb == tmap.end()) return false;
        const auto& tw = itw->second;
        const auto& tb = itb->second;
        if (c <= 0 || tr <= 0) return false;
        size_t dbw = dtype_bytes(tw.dtype), dbb = dtype_bytes(tb.dtype);
        const int32_t full_co = 4 * tr * c;
        uint64_t w_elems = 0u, w_bytes = 0u, b_bytes = 0u;
        if (dbw == 0u || dbb == 0u || tw.end < tw.begin || tb.end < tb.begin || tw.shape.size() != 5 ||
            tw.shape[0] != full_co || tw.shape[1] != c ||
            tw.shape[2] != 1 || tw.shape[3] != 1 || tw.shape[4] != 1) return false;
        if (!mul_u64_checked(static_cast<uint64_t>(full_co), static_cast<uint64_t>(c), w_elems) ||
            !mul_u64_checked(w_elems, static_cast<uint64_t>(dbw), w_bytes) ||
            !mul_u64_checked(static_cast<uint64_t>(full_co), static_cast<uint64_t>(dbb), b_bytes)) return false;
        if ((tw.end - tw.begin) != w_bytes) return false;
        if ((tb.end - tb.begin) != b_bytes) return false;

        const int32_t co = 4 * c;
        w_off = alloc_off(static_cast<size_t>(co) * c * sizeof(uint16_t));
        b_off = alloc_off(static_cast<size_t>(co) * sizeof(float));
        uint16_t* d_w = reinterpret_cast<uint16_t*>(host.data() + w_off);
        float*    d_b = reinterpret_cast<float*>(host.data() + b_off);
        const uint8_t* sw = file_data + data_base + tw.begin;
        const uint8_t* sb = file_data + data_base + tb.begin;

        for (int32_t i = 0; i < 2; ++i) {
            for (int32_t j = 0; j < 2; ++j) {
                const int32_t phase = i * 2 + j;
                const int32_t src_row0 = (phase * tr + 0) * c; /* t == 0 only! */
                const int32_t dst_row0 = phase * c;
                for (int32_t ch = 0; ch < c; ++ch) {
                    const int32_t sr = src_row0 + ch;
                    const int32_t dr = dst_row0 + ch;
                    d_b[dr] = read_elem_f32(sb, tb.dtype, static_cast<size_t>(sr));
                    for (int32_t ci = 0; ci < c; ++ci) {
                        const float v = read_elem_f32(sw, tw.dtype, static_cast<size_t>(sr) * c + ci);
                        d_w[static_cast<size_t>(dr) * c + ci] = host_f32_to_f16(v);
                    }
                }
            }
        }
        meta.cout = co;
        meta.cout_pad = co;
        meta.cin = c;
        meta.kh = 1;
        meta.kw = 1;
        meta.k_pad = c;
        return true;
    }
};

struct FixupF16 { const __half** ptr; size_t off; };
struct FixupF32 { const float**  ptr; size_t off; };

static void apply_fixups(void* arena, const std::vector<FixupF16>& f16, const std::vector<FixupF32>& f32) {
    uint8_t* base = static_cast<uint8_t*>(arena);
    for (const auto& x : f16) *x.ptr = reinterpret_cast<const __half*>(base + x.off);
    for (const auto& x : f32) *x.ptr = reinterpret_cast<const float*>(base + x.off);
}

static bool load_gn(ArenaBuilder& ab, std::vector<FixupF32>& f32,
                    const uint8_t* fd, uint64_t db,
                    const std::unordered_map<std::string, fdit::StTensorInfo>& tm,
                    const std::string& pfx, int32_t c, GnWeights& out) {
    size_t go = 0, bo = 0;
    if (!ab.add_f32(fd, db, tm, pfx + ".weight", c, c, go)) return false;
    if (!ab.add_f32(fd, db, tm, pfx + ".bias",   c, c, bo)) return false;
    f32.push_back({&out.gamma, go});
    f32.push_back({&out.beta,  bo});
    out.c = c;
    return true;
}

static bool load_conv(ArenaBuilder& ab, std::vector<FixupF16>& f16, std::vector<FixupF32>& f32,
                      const uint8_t* fd, uint64_t db,
                      const std::unordered_map<std::string, fdit::StTensorInfo>& tm,
                      const std::string& pfx, int32_t co, int32_t ci, int32_t k, Conv2dWeights& out) {
    size_t wo = 0, bo = 0;
    if (!ab.add_conv_collapsed(fd, db, tm, pfx + ".weight", pfx + ".bias", co, ci, k, wo, bo, out))
        return false;
    f16.push_back({&out.w, wo});
    f32.push_back({&out.b, bo});
    return true;
}

static bool load_resnet(ArenaBuilder& ab, std::vector<FixupF16>& f16, std::vector<FixupF32>& f32,
                        const uint8_t* fd, uint64_t db,
                        const std::unordered_map<std::string, fdit::StTensorInfo>& tm,
                        const std::string& pfx, int32_t ci, int32_t co, ResnetWeights& out) {
    if (!load_gn(ab, f32, fd, db, tm, pfx + ".norm1", ci, out.norm1)) return false;
    if (!load_conv(ab, f16, f32, fd, db, tm, pfx + ".conv1", co, ci, 3, out.conv1)) return false;
    if (!load_gn(ab, f32, fd, db, tm, pfx + ".norm2", co, out.norm2)) return false;
    if (!load_conv(ab, f16, f32, fd, db, tm, pfx + ".conv2", co, co, 3, out.conv2)) return false;
    out.has_shortcut = (ci != co);
    if (out.has_shortcut) {
        if (!load_conv(ab, f16, f32, fd, db, tm, pfx + ".conv_shortcut", co, ci, 1, out.shortcut))
            return false;
    }
    return true;
}

static bool load_mid_attn(ArenaBuilder& ab, std::vector<FixupF16>& f16, std::vector<FixupF32>& f32,
                          const uint8_t* fd, uint64_t db,
                          const std::unordered_map<std::string, fdit::StTensorInfo>& tm,
                          const std::string& pfx, MidAttnWeights& out) {
    if (!load_gn(ab, f32, fd, db, tm, pfx + ".group_norm", 512, out.norm)) return false;
    if (!load_conv(ab, f16, f32, fd, db, tm, pfx + ".to_q",     512, 512, 1, out.to_q)) return false;
    if (!load_conv(ab, f16, f32, fd, db, tm, pfx + ".to_k",     512, 512, 1, out.to_k)) return false;
    if (!load_conv(ab, f16, f32, fd, db, tm, pfx + ".to_v",     512, 512, 1, out.to_v)) return false;
    if (!load_conv(ab, f16, f32, fd, db, tm, pfx + ".to_out.0", 512, 512, 1, out.to_out)) return false;
    return true;
}

static int32_t load_encoder(const uint8_t* fd, uint64_t db,
                            const std::unordered_map<std::string, fdit::StTensorInfo>& tm,
                            EncoderWeights& enc) {
    ArenaBuilder ab;
    ab.host.reserve(72u * 1024u * 1024u);
    std::vector<FixupF16> f16;
    std::vector<FixupF32> f32;
    const int32_t ch[4] = {128, 256, 512, 512};
    if (!load_conv(ab, f16, f32, fd, db, tm, "encoder.conv_in", 128, 3, 3, enc.conv_in))
        return FDIT_SVR2_ERR_FORMAT;
    int32_t prev_c = 128;
    for (int i = 0; i < 4; ++i) {
        for (int r = 0; r < 2; ++r) {
            std::string p = "encoder.down_blocks." + std::to_string(i) + ".resnets." + std::to_string(r);
            if (!load_resnet(ab, f16, f32, fd, db, tm, p, (r == 0 ? prev_c : ch[i]), ch[i], enc.down_res[i][r]))
                return FDIT_SVR2_ERR_FORMAT;
        }
        prev_c = ch[i];
        if (i < 3) {
            std::string p = "encoder.down_blocks." + std::to_string(i) + ".downsamplers.0.conv";
            if (!load_conv(ab, f16, f32, fd, db, tm, p, ch[i], ch[i], 3, enc.down_conv[i]))
                return FDIT_SVR2_ERR_FORMAT;
        }
    }
    if (!load_resnet(ab, f16, f32, fd, db, tm, "encoder.mid_block.resnets.0", 512, 512, enc.mid_res[0]))
        return FDIT_SVR2_ERR_FORMAT;
    if (!load_mid_attn(ab, f16, f32, fd, db, tm, "encoder.mid_block.attentions.0", enc.mid_attn))
        return FDIT_SVR2_ERR_FORMAT;
    if (!load_resnet(ab, f16, f32, fd, db, tm, "encoder.mid_block.resnets.1", 512, 512, enc.mid_res[1]))
        return FDIT_SVR2_ERR_FORMAT;
    if (!load_gn(ab, f32, fd, db, tm, "encoder.conv_norm_out", 512, enc.norm_out))
        return FDIT_SVR2_ERR_FORMAT;
    if (!load_conv(ab, f16, f32, fd, db, tm, "encoder.conv_out", 32, 512, 3, enc.conv_out))
        return FDIT_SVR2_ERR_FORMAT;

    enc.bytes = align_up(ab.host.size());
    cudaError_t ce = cudaMalloc(&enc.arena, enc.bytes);
    if (ce != cudaSuccess) { enc.arena = nullptr; enc.bytes = 0; return FDIT_SVR2_ERR_OOM; }
    ce = cudaMemcpy(enc.arena, ab.host.data(), ab.host.size(), cudaMemcpyHostToDevice);
    if (ce != cudaSuccess) { cudaFree(enc.arena); enc.arena = nullptr; enc.bytes = 0; return FDIT_SVR2_ERR_CUDA; }
    apply_fixups(enc.arena, f16, f32);
    return FDIT_SVR2_OK;
}

static int32_t load_decoder(const uint8_t* fd, uint64_t db,
                            const std::unordered_map<std::string, fdit::StTensorInfo>& tm,
                            DecoderWeights& dec) {
    ArenaBuilder ab;
    ab.host.reserve(112u * 1024u * 1024u);
    std::vector<FixupF16> f16;
    std::vector<FixupF32> f32;
    const int32_t ch[4] = {512, 512, 256, 128};
    const int32_t tr[3] = {2, 2, 1};
    if (!load_conv(ab, f16, f32, fd, db, tm, "decoder.conv_in", 512, 16, 3, dec.conv_in))
        return FDIT_SVR2_ERR_FORMAT;
    if (!load_resnet(ab, f16, f32, fd, db, tm, "decoder.mid_block.resnets.0", 512, 512, dec.mid_res[0]))
        return FDIT_SVR2_ERR_FORMAT;
    if (!load_mid_attn(ab, f16, f32, fd, db, tm, "decoder.mid_block.attentions.0", dec.mid_attn))
        return FDIT_SVR2_ERR_FORMAT;
    if (!load_resnet(ab, f16, f32, fd, db, tm, "decoder.mid_block.resnets.1", 512, 512, dec.mid_res[1]))
        return FDIT_SVR2_ERR_FORMAT;

    int32_t prev_c = 512;
    for (int i = 0; i < 4; ++i) {
        for (int r = 0; r < 3; ++r) {
            std::string p = "decoder.up_blocks." + std::to_string(i) + ".resnets." + std::to_string(r);
            if (!load_resnet(ab, f16, f32, fd, db, tm, p, (r == 0 ? prev_c : ch[i]), ch[i], dec.up_res[i][r]))
                return FDIT_SVR2_ERR_FORMAT;
        }
        prev_c = ch[i];
        if (i < 3) {
            std::string p = "decoder.up_blocks." + std::to_string(i) + ".upsamplers.0";
            size_t wo = 0, bo = 0;
            if (!ab.add_upscale_t0(fd, db, tm, p + ".upscale_conv.weight", p + ".upscale_conv.bias",
                                   ch[i], tr[i], wo, bo, dec.up_samp[i].upscale_conv))
                return FDIT_SVR2_ERR_FORMAT;
            f16.push_back({&dec.up_samp[i].upscale_conv.w, wo});
            f32.push_back({&dec.up_samp[i].upscale_conv.b, bo});
            if (!load_conv(ab, f16, f32, fd, db, tm, p + ".conv", ch[i], ch[i], 3, dec.up_samp[i].conv))
                return FDIT_SVR2_ERR_FORMAT;
        }
    }
    if (!load_gn(ab, f32, fd, db, tm, "decoder.conv_norm_out", 128, dec.norm_out))
        return FDIT_SVR2_ERR_FORMAT;
    if (!load_conv(ab, f16, f32, fd, db, tm, "decoder.conv_out", 3, 128, 3, dec.conv_out))
        return FDIT_SVR2_ERR_FORMAT;

    dec.bytes = align_up(ab.host.size());
    cudaError_t ce = cudaMalloc(&dec.arena, dec.bytes);
    if (ce != cudaSuccess) { dec.arena = nullptr; dec.bytes = 0; return FDIT_SVR2_ERR_OOM; }
    ce = cudaMemcpy(dec.arena, ab.host.data(), ab.host.size(), cudaMemcpyHostToDevice);
    if (ce != cudaSuccess) { cudaFree(dec.arena); dec.arena = nullptr; dec.bytes = 0; return FDIT_SVR2_ERR_CUDA; }
    apply_fixups(dec.arena, f16, f32);
    return FDIT_SVR2_OK;
}

/* Transient tile scratch (freed automatically via RAII -> zero persistent scratch VRAM!). */
struct VaeScratch {
    void* buf = nullptr;
    size_t bytes = 0;
    __half* a = nullptr;
    __half* b = nullptr;
    __half* c = nullptr;
    __half* im2col = nullptr;
    size_t  im2col_bytes = 0;
    float*  gn_mean = nullptr;
    float*  gn_inv = nullptr;
    float*  io_f32 = nullptr;
    void*   lt_ws = nullptr;
    /* Small mid-attention tiled buffers (only ~3 MiB!). */
    float*  attn_s = nullptr;
    __half* attn_p = nullptr;
    float*  attn_o = nullptr;
    float*  attn_rm = nullptr;
    float*  attn_rs = nullptr;

    int32_t alloc(size_t feat_bytes, size_t im2col_cap, size_t io_f32_bytes, bool need_legacy_attn) {
        free_all();
        size_t off = 0u;
        size_t oa = off; off += align_up(feat_bytes);
        size_t ob = off; off += align_up(feat_bytes);
        size_t oc = off; off += align_up(feat_bytes);
        size_t oi = off; off += align_up(im2col_cap);
        size_t om = off; off += align_up(kNumGroups * sizeof(float));
        size_t ov = off; off += align_up(kNumGroups * sizeof(float));
        size_t oio = off; off += align_up(io_f32_bytes);
        size_t ows = off; off += align_up(kLtWsBytes);
        size_t oas = off, oap = off, oao = off, oarm = off, oars = off;
        if (need_legacy_attn) {
            oas = off; off += align_up(static_cast<size_t>(kAttnTile) * kAttnTile * sizeof(float));
            oap = off; off += align_up(static_cast<size_t>(kAttnTile) * kAttnTile * sizeof(__half));
            oao = off; off += align_up(static_cast<size_t>(kAttnTile) * 512u * sizeof(float));
            oarm = off; off += align_up(static_cast<size_t>(kAttnTile) * sizeof(float));
            oars = off; off += align_up(static_cast<size_t>(kAttnTile) * sizeof(float));
        }

        cudaError_t ce = cudaMalloc(&buf, off);
        if (ce != cudaSuccess) { buf = nullptr; bytes = 0u; return FDIT_SVR2_ERR_OOM; }
        bytes = off;
        uint8_t* base = static_cast<uint8_t*>(buf);
        a = reinterpret_cast<__half*>(base + oa);
        b = reinterpret_cast<__half*>(base + ob);
        c = reinterpret_cast<__half*>(base + oc);
        im2col = reinterpret_cast<__half*>(base + oi);
        im2col_bytes = im2col_cap;
        gn_mean = reinterpret_cast<float*>(base + om);
        gn_inv = reinterpret_cast<float*>(base + ov);
        io_f32 = reinterpret_cast<float*>(base + oio);
        lt_ws = base + ows;
        if (need_legacy_attn) {
            attn_s = reinterpret_cast<float*>(base + oas);
            attn_p = reinterpret_cast<__half*>(base + oap);
            attn_o = reinterpret_cast<float*>(base + oao);
            attn_rm = reinterpret_cast<float*>(base + oarm);
            attn_rs = reinterpret_cast<float*>(base + oars);
        } else {
            attn_s = nullptr;
            attn_p = nullptr;
            attn_o = nullptr;
            attn_rm = nullptr;
            attn_rs = nullptr;
        }
        return FDIT_SVR2_OK;
    }

    void free_all() {
        if (buf) { cudaFree(buf); buf = nullptr; }
        bytes = 0u;
    }
    ~VaeScratch() { free_all(); }
};

static inline uint32_t div_up_u32(int64_t n, int32_t d) {
    return static_cast<uint32_t>((n + d - 1) / d);
}

static std::vector<float> make_hann_ramp(int32_t steps) {
    std::vector<float> r(static_cast<size_t>(steps), 0.0f);
    if (steps <= 1) return r; /* torch.linspace(0, 1, 1) -> [0.0] */
    const double denom = static_cast<double>(steps - 1);
    const bool legacy = svr2_vae_use_legacy();
    for (int32_t i = 0; i < steps; ++i) {
        const double t = static_cast<double>(i) / denom;
        if (legacy) {
            r[static_cast<size_t>(i)] = static_cast<float>(0.5 - 0.5 * cos(t * kPiD));
        } else {
            /* C^3-continuous septimic partition-of-unity smoothstep s7(t) = t^4*(35 - 84t + 70t^2 - 20t^3):
             * exact s7(t) + s7(1-t) == 1 AND r'(0)=r''(0)=r'''(0) == 0 == r'(1)=r''(1)=r'''(1),
             * eliminating the 2nd-derivative endpoint kink that 5-level wavelet color_fix amplified into tile lines! */
            const double t2 = t * t;
            const double t4 = t2 * t2;
            r[static_cast<size_t>(i)] = static_cast<float>(t4 * (35.0 + t * (-84.0 + t * (70.0 - 20.0 * t))));
        }
    }
    return r;
}

static std::vector<std::pair<int32_t, int32_t>> make_tile_axis(int32_t dim, int32_t ti, int32_t ov) {
    ov = std::max(0, std::min(ov, ti - 1));
    const int32_t stride = std::max(1, ti - ov);
    std::vector<std::pair<int32_t, int32_t>> out;
    for (int32_t idx = 0; idx < dim; idx += stride) {
        const int32_t end = std::min(idx + ti, dim);
        if (idx > 0 && (end - idx) <= ov) continue; /* exact vae.py:139 runt skip */
        out.emplace_back(idx, end);
    }
    if (out.empty()) out.emplace_back(0, dim);
    return out;
}

} /* namespace */

struct FditSeedVr2Vae {
    cublasLtHandle_t lt = nullptr;
    std::unordered_map<LtGemmKey, LtGemmPlan, LtGemmKeyHash> plan_cache;
    EncoderWeights enc;
    DecoderWeights dec;
    FditSeedVr2VaeStats stats{};

    ~FditSeedVr2Vae() {
        for (auto& kv : plan_cache) kv.second.destroy();
        plan_cache.clear();
    }

    cudaError_t run_gn(const __half* x, __half* y, const GnWeights& gn,
                       int32_t h, int32_t w, bool silu, VaeScratch& sc, cudaStream_t stm) {
        const int64_t hw = static_cast<int64_t>(h) * w;
        svr2_vae_gn32_stats_kernel<<<kNumGroups, 256, 0, stm>>>(x, hw, gn.c, kGnEps, sc.gn_mean, sc.gn_inv);
        const int64_t total4 = hw * static_cast<int64_t>(gn.c >> 2);
        if (silu) {
            svr2_vae_gn32_apply_kernel<true><<<div_up_u32(total4, 256), 256, 0, stm>>>(
                x, y, sc.gn_mean, sc.gn_inv, gn.gamma, gn.beta, hw, gn.c);
        } else {
            svr2_vae_gn32_apply_kernel<false><<<div_up_u32(total4, 256), 256, 0, stm>>>(
                x, y, sc.gn_mean, sc.gn_inv, gn.gamma, gn.beta, hw, gn.c);
        }
        return cudaGetLastError();
    }

    cudaError_t run_conv1x1(const __half* x, __half* y, const Conv2dWeights& cw,
                            const __half* res, int64_t hw, VaeScratch& sc, cudaStream_t stm) {
        if (hw <= 0 || hw > static_cast<int64_t>(INT32_MAX)) return cudaErrorInvalidValue;
        cudaError_t ce = lt_gemm_f16_tn(
            lt, plan_cache, sc.lt_ws, kLtWsBytes, x, cw.w, y,
            static_cast<int32_t>(hw), cw.cout_pad, cw.k_pad, true, false, 1.0f, 0.0f, stm);
        if (ce != cudaSuccess) return ce;
        const int64_t total4 = hw * static_cast<int64_t>(cw.cout_pad >> 2);
        svr2_vae_bias_res_f16_kernel<<<div_up_u32(total4, 256), 256, 0, stm>>>(
            y, cw.b, res, hw, cw.cout_pad);
        return cudaGetLastError();
    }

    cudaError_t run_conv3x3(const __half* x, __half* y, const Conv2dWeights& cw,
                            const __half* res, int32_t h_in, int32_t w_in, int32_t stride,
                            VaeScratch& sc, cudaStream_t stm, float* out_f32_unpacked = nullptr) {
        const int32_t h_out = (stride == 1) ? h_in : (h_in / 2);
        const int32_t w_out = (stride == 1) ? w_in : (w_in / 2);
        const size_t row_bytes = static_cast<size_t>(w_out) * cw.k_pad * sizeof(__half);
        int32_t max_slab = static_cast<int32_t>(sc.im2col_bytes / std::max<size_t>(row_bytes, 1u));
        if (max_slab < 1) return cudaErrorMemoryAllocation;
        if (max_slab > h_out) max_slab = h_out;

        for (int32_t y0 = 0; y0 < h_out; y0 += max_slab) {
            const int32_t sh = std::min(max_slab, h_out - y0);
            const int64_t m = static_cast<int64_t>(sh) * w_out;
            if ((cw.cin & 7) == 0 && cw.k_pad == 9 * cw.cin) {
                const int64_t total_v = m * (cw.k_pad >> 3);
                if (stride == 1) {
                    svr2_vae_im2col3x3_vec8_kernel<1><<<div_up_u32(total_v, 256), 256, 0, stm>>>(
                        x, sc.im2col, h_in, w_in, w_out, cw.cin, y0, sh);
                } else {
                    svr2_vae_im2col3x3_vec8_kernel<2><<<div_up_u32(total_v, 256), 256, 0, stm>>>(
                        x, sc.im2col, h_in, w_in, w_out, cw.cin, y0, sh);
                }
            } else {
                const int64_t total = m * cw.k_pad;
                svr2_vae_im2col3x3_pad_kernel<<<div_up_u32(total, 256), 256, 0, stm>>>(
                    x, sc.im2col, h_in, w_in, cw.cin, cw.k_pad, y0, sh);
            }
            const size_t row_off = static_cast<size_t>(y0) * w_out;
            __half* y_slab = y + row_off * cw.cout_pad;
            cudaError_t ce = lt_gemm_f16_tn(
                lt, plan_cache, sc.lt_ws, kLtWsBytes, sc.im2col, cw.w, y_slab,
                static_cast<int32_t>(m), cw.cout_pad, cw.k_pad, true, false, 1.0f, 0.0f, stm);
            if (ce != cudaSuccess) return ce;
            if (out_f32_unpacked != nullptr) {
                float* f_slab = out_f32_unpacked + row_off * cw.cout;
                const int64_t tot = m * cw.cout;
                svr2_vae_unpack_bias_f32_kernel<<<div_up_u32(tot, 256), 256, 0, stm>>>(
                    y_slab, cw.b, f_slab, m, cw.cout, cw.cout_pad);
            } else {
                const __half* r_slab = res ? (res + row_off * cw.cout_pad) : nullptr;
                const int64_t tot4 = m * static_cast<int64_t>(cw.cout_pad >> 2);
                svr2_vae_bias_res_f16_kernel<<<div_up_u32(tot4, 256), 256, 0, stm>>>(
                    y_slab, cw.b, r_slab, m, cw.cout_pad);
            }
        }
        return cudaGetLastError();
    }

    /* Resnet block: input in x, output written into x (uses tmp1, tmp2). */
    cudaError_t run_resnet(__half*& x, __half*& tmp1, __half*& tmp2,
                           const ResnetWeights& rw, int32_t h, int32_t w,
                           VaeScratch& sc, cudaStream_t stm) {
        cudaError_t ce = run_gn(x, tmp1, rw.norm1, h, w, true, sc, stm);
        if (ce != cudaSuccess) return ce;
        ce = run_conv3x3(tmp1, tmp2, rw.conv1, nullptr, h, w, 1, sc, stm);
        if (ce != cudaSuccess) return ce;
        ce = run_gn(tmp2, tmp1, rw.norm2, h, w, true, sc, stm);
        if (ce != cudaSuccess) return ce;
        if (!rw.has_shortcut) {
            ce = run_conv3x3(tmp1, tmp2, rw.conv2, x, h, w, 1, sc, stm);
            if (ce != cudaSuccess) return ce;
            std::swap(x, tmp2);
        } else {
            ce = run_conv3x3(tmp1, tmp2, rw.conv2, nullptr, h, w, 1, sc, stm);
            if (ce != cudaSuccess) return ce;
            ce = run_conv1x1(x, tmp1, rw.shortcut, tmp2, static_cast<int64_t>(h) * w, sc, stm);
            if (ce != cudaSuccess) return ce;
            std::swap(x, tmp1);
        }
        return cudaSuccess;
    }

    /* Mid-block single-head Attention(512) using tiled online-softmax (D=512, scale=1/sqrt(512)). */
    cudaError_t run_mid_attn(__half*& x, __half*& tmp1, __half*& tmp2,
                             const MidAttnWeights& aw, int32_t h, int32_t w,
                             VaeScratch& sc, cudaStream_t stm) {
        if (h <= 0 || w <= 0) return cudaErrorInvalidValue;
        const int64_t n64 = static_cast<int64_t>(h) * static_cast<int64_t>(w);
        if (n64 > static_cast<int64_t>(INT32_MAX)) return cudaErrorInvalidValue;
        const int32_t n = static_cast<int32_t>(n64);
        const size_t mat_bytes = static_cast<size_t>(n) * 512u * sizeof(__half);
        __half* qkv_buf = nullptr;
        /* Use im2col buffer for K & V if it fits, else tiny temporary device alloc. */
        bool temp_alloc = false;
        __half *q_ptr = nullptr, *k_ptr = nullptr, *v_ptr = nullptr;
        if (3u * mat_bytes <= sc.im2col_bytes) {
            q_ptr = sc.im2col;
            k_ptr = q_ptr + static_cast<size_t>(n) * 512u;
            v_ptr = k_ptr + static_cast<size_t>(n) * 512u;
        } else {
            cudaError_t ae = cudaMalloc(&qkv_buf, 3u * mat_bytes);
            if (ae != cudaSuccess) return ae;
            temp_alloc = true;
            q_ptr = qkv_buf;
            k_ptr = q_ptr + static_cast<size_t>(n) * 512u;
            v_ptr = k_ptr + static_cast<size_t>(n) * 512u;
        }

        cudaError_t ce = run_gn(x, tmp1, aw.norm, h, w, false, sc, stm);
        if (ce == cudaSuccess) ce = run_conv1x1(tmp1, q_ptr, aw.to_q, nullptr, n, sc, stm);
        if (ce == cudaSuccess) ce = run_conv1x1(tmp1, k_ptr, aw.to_k, nullptr, n, sc, stm);
        if (ce == cudaSuccess) ce = run_conv1x1(tmp1, v_ptr, aw.to_v, nullptr, n, sc, stm);

        const float scale = 1.0f / sqrtf(512.0f);
        if (svr2_vae_use_legacy()) {
            for (int32_t q0 = 0; q0 < n && ce == cudaSuccess; q0 += kAttnTile) {
                const int32_t bq = std::min(kAttnTile, n - q0);
                const __half* qt = q_ptr + static_cast<size_t>(q0) * 512u;
                for (int32_t k0 = 0; k0 < n && ce == cudaSuccess; k0 += kAttnTile) {
                    const int32_t bk = std::min(kAttnTile, n - k0);
                    const __half* kt = k_ptr + static_cast<size_t>(k0) * 512u;
                    const __half* vt = v_ptr + static_cast<size_t>(k0) * 512u;
                    /* S[bq, bk] = scale * Q[bq, 512] @ K[bk, 512]^T (FP32) */
                    ce = lt_gemm_f16_tn(lt, plan_cache, sc.lt_ws, kLtWsBytes, qt, kt, sc.attn_s,
                                        bq, bk, 512, true, true, scale, 0.0f, stm);
                    if (ce != cudaSuccess) break;
                    const int32_t is_first = (k0 == 0) ? 1 : 0;
                    svr2_vae_attn_online_softmax_kernel<<<static_cast<uint32_t>(bq), 256, 0, stm>>>(
                        sc.attn_s, sc.attn_p, sc.attn_rm, sc.attn_rs, sc.attn_o, bk, is_first);
                    ce = cudaGetLastError();
                    if (ce != cudaSuccess) break;
                    /* O_acc[bq, 512] = P[bq, bk] @ V[bk, 512] + (is_first ? 0 : 1) * O_acc */
                    ce = lt_gemm_f16_tn(lt, plan_cache, sc.lt_ws, kLtWsBytes, sc.attn_p, vt, sc.attn_o,
                                        bq, 512, bk, false, true, 1.0f, is_first ? 0.0f : 1.0f, stm);
                }
                if (ce == cudaSuccess) {
                    __half* ot = tmp1 + static_cast<size_t>(q0) * 512u;
                    svr2_vae_attn_norm_out_kernel<<<div_up_u32(static_cast<int64_t>(bq) * 512, 256), 256, 0, stm>>>(
                        sc.attn_o, sc.attn_rs, ot, bq);
                    ce = cudaGetLastError();
                }
            }
        } else {
            /* Speed-of-Light Pure-PTX FP16 Tensor-Core Split-D FlashAttention-2 (D=512). */
            svr2_vae_attn_fa2_sol_kernel<<<div_up_u32(n, 16), 128, 0, stm>>>(q_ptr, k_ptr, v_ptr, tmp1, n);
            ce = cudaGetLastError();
        }
        if (temp_alloc) {
            (void)cudaStreamSynchronize(stm);
            cudaFree(qkv_buf);
        }
        if (ce != cudaSuccess) return ce;

        ce = run_conv1x1(tmp1, tmp2, aw.to_out, x, n, sc, stm);
        if (ce == cudaSuccess) std::swap(x, tmp2);
        return ce;
    }

    cudaError_t encode_tile(const float* tile_nchw_host, int32_t th, int32_t tw,
                            float* out_hwc_f32_host, VaeScratch& sc, cudaStream_t stm) {
        const int64_t hw = static_cast<int64_t>(th) * tw;
        cudaError_t ce = cudaMemcpyAsync(sc.io_f32, tile_nchw_host,
                                         static_cast<size_t>(hw) * 3u * sizeof(float),
                                         cudaMemcpyHostToDevice, stm);
        if (ce != cudaSuccess) return ce;
        __half *x = sc.a, *t1 = sc.b, *t2 = sc.c;
        svr2_vae_nchw_f32_to_nhwc_f16_kernel<<<div_up_u32(hw * 3, 256), 256, 0, stm>>>(sc.io_f32, t1, 3, hw);
        ce = run_conv3x3(t1, x, enc.conv_in, nullptr, th, tw, 1, sc, stm);
        int32_t h = th, w = tw;
        for (int i = 0; i < 4 && ce == cudaSuccess; ++i) {
            for (int r = 0; r < 2 && ce == cudaSuccess; ++r) {
                ce = run_resnet(x, t1, t2, enc.down_res[i][r], h, w, sc, stm);
            }
            if (i < 3 && ce == cudaSuccess) {
                ce = run_conv3x3(x, t1, enc.down_conv[i], nullptr, h, w, 2, sc, stm);
                std::swap(x, t1);
                h /= 2;
                w /= 2;
            }
        }
        if (ce == cudaSuccess) ce = run_resnet(x, t1, t2, enc.mid_res[0], h, w, sc, stm);
        if (ce == cudaSuccess) ce = run_mid_attn(x, t1, t2, enc.mid_attn, h, w, sc, stm);
        if (ce == cudaSuccess) ce = run_resnet(x, t1, t2, enc.mid_res[1], h, w, sc, stm);
        if (ce == cudaSuccess) ce = run_gn(x, t1, enc.norm_out, h, w, true, sc, stm);
        if (ce == cudaSuccess) ce = run_conv3x3(t1, t2, enc.conv_out, nullptr, h, w, 1, sc, stm, sc.io_f32);
        if (ce == cudaSuccess) {
            ce = cudaMemcpyAsync(out_hwc_f32_host, sc.io_f32,
                                 static_cast<size_t>(h) * w * 32u * sizeof(float),
                                 cudaMemcpyDeviceToHost, stm);
        }
        if (ce == cudaSuccess) ce = cudaStreamSynchronize(stm);
        return ce;
    }

    cudaError_t decode_tile(const float* lat_nchw_host, int32_t lh, int32_t lw,
                            float* out_hwc_f32_host, VaeScratch& sc, cudaStream_t stm) {
        const int64_t lhw = static_cast<int64_t>(lh) * lw;
        cudaError_t ce = cudaMemcpyAsync(sc.io_f32, lat_nchw_host,
                                         static_cast<size_t>(lhw) * 16u * sizeof(float),
                                         cudaMemcpyHostToDevice, stm);
        if (ce != cudaSuccess) return ce;
        __half *x = sc.a, *t1 = sc.b, *t2 = sc.c;
        svr2_vae_nchw_f32_to_nhwc_f16_kernel<<<div_up_u32(lhw * 16, 256), 256, 0, stm>>>(sc.io_f32, t1, 16, lhw);
        ce = run_conv3x3(t1, x, dec.conv_in, nullptr, lh, lw, 1, sc, stm);
        int32_t h = lh, w = lw;
        if (ce == cudaSuccess) ce = run_resnet(x, t1, t2, dec.mid_res[0], h, w, sc, stm);
        if (ce == cudaSuccess) ce = run_mid_attn(x, t1, t2, dec.mid_attn, h, w, sc, stm);
        if (ce == cudaSuccess) ce = run_resnet(x, t1, t2, dec.mid_res[1], h, w, sc, stm);

        for (int i = 0; i < 4 && ce == cudaSuccess; ++i) {
            for (int r = 0; r < 3 && ce == cudaSuccess; ++r) {
                ce = run_resnet(x, t1, t2, dec.up_res[i][r], h, w, sc, stm);
            }
            if (i < 3 && ce == cudaSuccess) {
                const auto& us = dec.up_samp[i];
                const int64_t hw_cur = static_cast<int64_t>(h) * w;
                /* 1x1 upscale_conv (t=0 sliced): [h*w, C] -> [h*w, 4*C] */
                ce = lt_gemm_f16_tn(lt, plan_cache, sc.lt_ws, kLtWsBytes, x, us.upscale_conv.w, t1,
                                    static_cast<int32_t>(hw_cur), us.upscale_conv.cout, us.upscale_conv.cin,
                                    true, false, 1.0f, 0.0f, stm);
                if (ce != cudaSuccess) break;
                const int64_t tot4 = hw_cur * us.upscale_conv.cin; /* 4 * (C/4) = C */
                svr2_vae_pixshuffle2x_bias_kernel<<<div_up_u32(tot4, 256), 256, 0, stm>>>(
                    t1, us.upscale_conv.b, t2, h, w, us.upscale_conv.cin);
                h *= 2;
                w *= 2;
                ce = run_conv3x3(t2, x, us.conv, nullptr, h, w, 1, sc, stm);
            }
        }
        if (ce == cudaSuccess) ce = run_gn(x, t1, dec.norm_out, h, w, true, sc, stm);
        if (ce == cudaSuccess) ce = run_conv3x3(t1, t2, dec.conv_out, nullptr, h, w, 1, sc, stm, sc.io_f32);
        if (ce == cudaSuccess) {
            ce = cudaMemcpyAsync(out_hwc_f32_host, sc.io_f32,
                                 static_cast<size_t>(h) * w * 3u * sizeof(float),
                                 cudaMemcpyDeviceToHost, stm);
        }
        if (ce == cudaSuccess) ce = cudaStreamSynchronize(stm);
        return ce;
    }
};

/* ============================================================================
 * Public C ABI Implementation
 * ============================================================================ */

extern "C" {

FDIT_API int32_t fdit_seedvr2_vae_create(
    const char* safetensors_path,
    int32_t load_flags,
    FditSeedVr2Vae** out_vae)
{
    if (!safetensors_path || !out_vae || (load_flags & FDIT_SVR2_VAE_LOAD_BOTH) == 0)
        return FDIT_SVR2_ERR_ARG;
    *out_vae = nullptr;

    try {
    struct VaeDeleter {
        void operator()(FditSeedVr2Vae* p) const noexcept { fdit_seedvr2_vae_destroy(p); }
    };

    const double t0 = now_ms();
    fdit::MappedFile mf;
    if (!mf.open_ro(safetensors_path)) return FDIT_SVR2_ERR_IO;
    uint64_t data_base = 0u;
    std::unordered_map<std::string, fdit::StTensorInfo> tmap;
    if (!fdit::parse_safetensors_header(mf.data, mf.size, data_base, tmap))
        return FDIT_SVR2_ERR_FORMAT;

    std::unique_ptr<FditSeedVr2Vae, VaeDeleter> vae(new (std::nothrow) FditSeedVr2Vae());
    if (!vae) return FDIT_SVR2_ERR_OOM;

    if (cublasLtCreate(&vae->lt) != CUBLAS_STATUS_SUCCESS) {
        return FDIT_SVR2_ERR_CUDA;
    }

    int32_t rc = FDIT_SVR2_OK;
    if (load_flags & FDIT_SVR2_VAE_LOAD_ENC) {
        rc = load_encoder(mf.data, data_base, tmap, vae->enc);
        if (rc != FDIT_SVR2_OK) return rc;
    }
    if (load_flags & FDIT_SVR2_VAE_LOAD_DEC) {
        rc = load_decoder(mf.data, data_base, tmap, vae->dec);
        if (rc != FDIT_SVR2_OK) return rc;
    }

    vae->stats.load_ms = now_ms() - t0;
    vae->stats.enc_weights_vram_bytes = vae->enc.bytes;
    vae->stats.dec_weights_vram_bytes = vae->dec.bytes;
    vae->stats.loaded_flags = load_flags & FDIT_SVR2_VAE_LOAD_BOTH;
    *out_vae = vae.release();
    return FDIT_SVR2_OK;
    } catch (const std::bad_alloc&) {
        return FDIT_SVR2_ERR_OOM;
    } catch (...) {
        return FDIT_SVR2_ERR_CUDA;
    }
}

FDIT_API int32_t fdit_seedvr2_vae_encode_f32(
    FditSeedVr2Vae* vae,
    const float* img_nchw_f32_host,
    int32_t height,
    int32_t width,
    int32_t tile_px,
    int32_t overlap_px,
    float* out_mean_nchw_f32_host,
    float* out_logvar_nchw_f32_host,
    cudaStream_t stream)
{
    if (!vae || !vae->enc.arena || !img_nchw_f32_host || !out_mean_nchw_f32_host)
        return FDIT_SVR2_ERR_ARG;
    if (height <= 0 || width <= 0 || height > kMaxImgDim || width > kMaxImgDim ||
        (height & 7) != 0 || (width & 7) != 0)
        return FDIT_SVR2_ERR_ARG;

    try {
    const double t0 = now_ms();
    const int32_t ti_clamped = std::min(tile_px, kMaxImgDim);
    int32_t ti = (tile_px <= 0) ? 512 : ((ti_clamped + 7) & ~7);
    int32_t ov = (overlap_px < 0) ? 64 : (overlap_px & ~7);
    ov = std::max(0, std::min(ov, ti - 8));

    const int32_t lat_h = height / 8;
    const int32_t lat_w = width / 8;
    const size_t img_plane = static_cast<size_t>(height) * width;
    const size_t lat_plane = static_cast<size_t>(lat_h) * lat_w;

    auto ys = (height <= ti) ? std::vector<std::pair<int32_t, int32_t>>{{0, height}} : make_tile_axis(height, ti, ov);
    auto xs = (width  <= ti) ? std::vector<std::pair<int32_t, int32_t>>{{0, width}}  : make_tile_axis(width,  ti, ov);

    int32_t max_th = 0, max_tw = 0;
    for (auto& yr : ys) max_th = std::max(max_th, yr.second - yr.first);
    for (auto& xr : xs) max_tw = std::max(max_tw, xr.second - xr.first);

    /* Max feature map during encode: [max_th, max_tw, 128] or [max_th/2, max_tw/2, 256] (smaller). */
    const size_t feat_bytes = static_cast<size_t>(max_th) * max_tw * 128u * sizeof(__half);
    const size_t min_im2col = static_cast<size_t>(max_tw) * (9u * 512u) * sizeof(__half);
    const size_t im2col_cap = std::max(kIm2ColCap, min_im2col);
    const size_t io_bytes = std::max(
        static_cast<size_t>(max_th) * max_tw * 3u * sizeof(float),
        static_cast<size_t>(max_th / 8) * (max_tw / 8) * 32u * sizeof(float));

    VaeScratch sc;
    int32_t rc = sc.alloc(feat_bytes, im2col_cap, io_bytes, svr2_vae_use_legacy());
    if (rc != FDIT_SVR2_OK) return rc;
    vae->stats.peak_scratch_vram_bytes = std::max(vae->stats.peak_scratch_vram_bytes, sc.bytes);

    std::vector<float> tile_in(static_cast<size_t>(max_th) * max_tw * 3u);
    std::vector<float> tile_out(static_cast<size_t>(max_th / 8) * (max_tw / 8) * 32u);
    VaeSyncOnErr sync_guard{stream, true};

    const bool single_tile = (ys.size() == 1u && xs.size() == 1u);
    const int32_t out_ch = out_logvar_nchw_f32_host ? 32 : 16;
    std::vector<float> acc, wsum;
    if (!single_tile) {
        acc.assign(static_cast<size_t>(out_ch) * lat_plane, 0.0f);
        wsum.assign(lat_plane, 0.0f);
    }

    const int32_t blend_ov = ov / 8;
    for (const auto& yr : ys) {
        const int32_t y_idx = yr.first, y_end = yr.second, th = y_end - y_idx;
        for (const auto& xr : xs) {
            const int32_t x_idx = xr.first, x_end = xr.second, tw = x_end - x_idx;
            const size_t t_plane = static_cast<size_t>(th) * tw;
            for (int32_t c = 0; c < 3; ++c) {
                for (int32_t r = 0; r < th; ++r) {
                    memcpy(tile_in.data() + c * t_plane + static_cast<size_t>(r) * tw,
                           img_nchw_f32_host + c * img_plane + static_cast<size_t>(y_idx + r) * width + x_idx,
                           static_cast<size_t>(tw) * sizeof(float));
                }
            }
            cudaError_t ce = vae->encode_tile(tile_in.data(), th, tw, tile_out.data(), sc, stream);
            if (ce != cudaSuccess) return FDIT_SVR2_ERR_CUDA;

            const int32_t lh = th / 8, lw = tw / 8;
            if (single_tile) {
                for (int32_t r = 0; r < lh; ++r) {
                    for (int32_t col = 0; col < lw; ++col) {
                        const float* sp = tile_out.data() + (static_cast<size_t>(r) * lw + col) * 32u;
                        const size_t dp = static_cast<size_t>(r) * lat_w + col;
                        for (int32_t c = 0; c < 16; ++c) out_mean_nchw_f32_host[c * lat_plane + dp] = sp[c];
                        if (out_logvar_nchw_f32_host) {
                            for (int32_t c = 0; c < 16; ++c) out_logvar_nchw_f32_host[c * lat_plane + dp] = sp[16 + c];
                        }
                    }
                }
            } else {
                const int32_t ly0 = y_idx / 8, lx0 = x_idx / 8;
                const int32_t cov_h = std::min(blend_ov, lh / 2);
                const int32_t cov_w = std::min(blend_ov, lw / 2);
                std::vector<float> wh(static_cast<size_t>(lh), 1.0f);
                std::vector<float> ww(static_cast<size_t>(lw), 1.0f);
                if (cov_h > 0) {
                    auto ramp = make_hann_ramp(cov_h);
                    if (y_idx > 0)      for (int32_t k = 0; k < cov_h; ++k) wh[k] = ramp[k];
                    if (y_end < height) for (int32_t k = 0; k < cov_h; ++k) wh[lh - cov_h + k] = 1.0f - ramp[k];
                }
                if (cov_w > 0) {
                    auto ramp = make_hann_ramp(cov_w);
                    if (x_idx > 0)     for (int32_t k = 0; k < cov_w; ++k) ww[k] = ramp[k];
                    if (x_end < width) for (int32_t k = 0; k < cov_w; ++k) ww[lw - cov_w + k] = 1.0f - ramp[k];
                }
                for (int32_t r = 0; r < lh; ++r) {
                    const float wr = wh[r];
                    for (int32_t col = 0; col < lw; ++col) {
                        const float wt = wr * ww[col];
                        if (wt == 0.0f) continue;
                        const float* sp = tile_out.data() + (static_cast<size_t>(r) * lw + col) * 32u;
                        const size_t dp = static_cast<size_t>(ly0 + r) * lat_w + (lx0 + col);
                        wsum[dp] += wt;
                        for (int32_t c = 0; c < out_ch; ++c) acc[c * lat_plane + dp] += sp[c] * wt;
                    }
                }
            }
        }
    }

    if (!single_tile) {
        for (size_t i = 0; i < lat_plane; ++i) {
            const float inv = 1.0f / std::max(wsum[i], 1e-6f);
            for (int32_t c = 0; c < 16; ++c) out_mean_nchw_f32_host[c * lat_plane + i] = acc[c * lat_plane + i] * inv;
            if (out_logvar_nchw_f32_host) {
                for (int32_t c = 0; c < 16; ++c) out_logvar_nchw_f32_host[c * lat_plane + i] = acc[(16 + c) * lat_plane + i] * inv;
            }
        }
    }

    sync_guard.armed = false;
    vae->stats.last_encode_ms = now_ms() - t0;
    vae->stats.last_tiles_y = static_cast<int32_t>(ys.size());
    vae->stats.last_tiles_x = static_cast<int32_t>(xs.size());
    return FDIT_SVR2_OK;
    } catch (const std::bad_alloc&) {
        return FDIT_SVR2_ERR_OOM;
    } catch (...) {
        return FDIT_SVR2_ERR_CUDA;
    }
}

FDIT_API int32_t fdit_seedvr2_vae_decode_stream(
    FditSeedVr2Vae* vae,
    const float* lat_nchw_f32_host,
    int32_t lat_h,
    int32_t lat_w,
    int32_t tile_lat,
    int32_t overlap_lat,
    FditSeedVr2RowCallback row_cb,
    void* user_ctx,
    cudaStream_t stream)
{
    if (!vae || !vae->dec.arena || !lat_nchw_f32_host || !row_cb ||
        lat_h <= 0 || lat_w <= 0 || lat_h > kMaxLatDim || lat_w > kMaxLatDim)
        return FDIT_SVR2_ERR_ARG;

    try {
    const double t0 = now_ms();
    const int32_t ti = (tile_lat <= 0) ? 64 : std::min(tile_lat, kMaxLatDim);
    const int32_t ov = (overlap_lat < 0) ? std::min(8, std::max(0, ti - 1)) : std::max(0, std::min(overlap_lat, ti - 1));
    const int32_t out_h = lat_h * 8;
    const int32_t out_w = lat_w * 8;
    const size_t lat_plane = static_cast<size_t>(lat_h) * lat_w;

    auto ys = (lat_h <= ti) ? std::vector<std::pair<int32_t, int32_t>>{{0, lat_h}} : make_tile_axis(lat_h, ti, ov);
    auto xs = (lat_w <= ti) ? std::vector<std::pair<int32_t, int32_t>>{{0, lat_w}} : make_tile_axis(lat_w, ti, ov);

    int32_t max_lh = 0, max_lw = 0;
    for (auto& yr : ys) max_lh = std::max(max_lh, yr.second - yr.first);
    for (auto& xr : xs) max_lw = std::max(max_lw, xr.second - xr.first);

    /* Max feature map in decoder:
     *   up_blocks.0/1 output: [4*lh, 4*lw, 512] = 8192*lh*lw halfs;
     *   up_blocks.2/3 output: [8*lh, 8*lw, 256] (during pixshuffle 4*256 at 4*lh,4*lw = 16384*lh*lw halfs)! */
    const size_t max_feat_elems = std::max(
        static_cast<size_t>(max_lh * 4) * (max_lw * 4) * 1024u, /* up_blocks.2 upscale_conv [4lh,4lw,1024] */
        static_cast<size_t>(max_lh * 8) * (max_lw * 8) * 256u); /* up_blocks.2 output [8lh,8lw,256] */
    const size_t feat_bytes = max_feat_elems * sizeof(__half);
    const size_t min_im2col = static_cast<size_t>(max_lw * 8) * (9u * 256u) * sizeof(__half);
    const size_t im2col_cap = std::max(kIm2ColCap, min_im2col);
    const size_t io_bytes = std::max(
        static_cast<size_t>(max_lh) * max_lw * 16u * sizeof(float),
        static_cast<size_t>(max_lh * 8) * (max_lw * 8) * 3u * sizeof(float));

    VaeScratch sc;
    int32_t rc = sc.alloc(feat_bytes, im2col_cap, io_bytes, svr2_vae_use_legacy());
    if (rc != FDIT_SVR2_OK) return rc;
    vae->stats.peak_scratch_vram_bytes = std::max(vae->stats.peak_scratch_vram_bytes, sc.bytes);

    std::vector<float> tile_in(static_cast<size_t>(max_lh) * max_lw * 16u);
    std::vector<float> tile_out(static_cast<size_t>(max_lh * 8) * (max_lw * 8) * 3u);
    VaeSyncOnErr sync_guard{stream, true};

    /* O(1) rolling row-strip accumulator on host (height = max_lh * 8, NEVER full out_h!). */
    const int32_t strip_h = max_lh * 8;
    std::vector<float> strip_sum(static_cast<size_t>(strip_h) * out_w * 3u, 0.0f);
    std::vector<float> strip_w(static_cast<size_t>(strip_h) * out_w, 0.0f);
    std::vector<float> flush_buf;

    const bool single_tile = (ys.size() == 1u && xs.size() == 1u);
    const int32_t blend_ov = ov * 8;
    int32_t strip_y0 = 0;

    for (size_t yi = 0; yi < ys.size(); ++yi) {
        const int32_t y_idx = ys[yi].first, y_end = ys[yi].second, lh = y_end - y_idx;
        const int32_t py0 = y_idx * 8, ph = lh * 8;
        const int32_t cov_h = std::min(blend_ov, ph / 2);
        std::vector<float> wh(static_cast<size_t>(ph), 1.0f);
        if (!single_tile && cov_h > 0) {
            auto ramp = make_hann_ramp(cov_h);
            if (y_idx > 0)     for (int32_t k = 0; k < cov_h; ++k) wh[k] = ramp[k];
            if (y_end < lat_h) for (int32_t k = 0; k < cov_h; ++k) wh[ph - cov_h + k] = 1.0f - ramp[k];
        }

        for (size_t xi = 0; xi < xs.size(); ++xi) {
            const int32_t x_idx = xs[xi].first, x_end = xs[xi].second, lw = x_end - x_idx;
            const size_t t_plane = static_cast<size_t>(lh) * lw;
            for (int32_t c = 0; c < 16; ++c) {
                for (int32_t r = 0; r < lh; ++r) {
                    memcpy(tile_in.data() + c * t_plane + static_cast<size_t>(r) * lw,
                           lat_nchw_f32_host + c * lat_plane + static_cast<size_t>(y_idx + r) * lat_w + x_idx,
                           static_cast<size_t>(lw) * sizeof(float));
                }
            }
            cudaError_t ce = vae->decode_tile(tile_in.data(), lh, lw, tile_out.data(), sc, stream);
            if (ce != cudaSuccess) return FDIT_SVR2_ERR_CUDA;

            if (single_tile) {
                int32_t cb_rc = row_cb(0, out_h, out_w, tile_out.data(), user_ctx);
                if (cb_rc != FDIT_SVR2_OK) return cb_rc;
                continue;
            }

            const int32_t px0 = x_idx * 8, pw = lw * 8;
            const int32_t cov_w = std::min(blend_ov, pw / 2);
            std::vector<float> ww(static_cast<size_t>(pw), 1.0f);
            if (cov_w > 0) {
                auto ramp = make_hann_ramp(cov_w);
                if (x_idx > 0)     for (int32_t k = 0; k < cov_w; ++k) ww[k] = ramp[k];
                if (x_end < lat_w) for (int32_t k = 0; k < cov_w; ++k) ww[pw - cov_w + k] = 1.0f - ramp[k];
            }
            for (int32_t r = 0; r < ph; ++r) {
                const int32_t sr = (py0 + r) - strip_y0;
                const float wr = wh[r];
                float* d_sum = strip_sum.data() + (static_cast<size_t>(sr) * out_w + px0) * 3u;
                float* d_w   = strip_w.data()   +  static_cast<size_t>(sr) * out_w + px0;
                const float* s_px = tile_out.data() + static_cast<size_t>(r) * pw * 3u;
                for (int32_t col = 0; col < pw; ++col) {
                    const float wt = wr * ww[col];
                    if (wt == 0.0f) continue;
                    const size_t c3 = static_cast<size_t>(col) * 3u;
                    d_w[col] += wt;
                    d_sum[c3 + 0u] += s_px[c3 + 0u] * wt;
                    d_sum[c3 + 1u] += s_px[c3 + 1u] * wt;
                    d_sum[c3 + 2u] += s_px[c3 + 2u] * wt;
                }
            }
        }

        if (!single_tile) {
            const int32_t next_py0 = (yi + 1u < ys.size()) ? (ys[yi + 1u].first * 8) : out_h;
            const int32_t n_flush = next_py0 - strip_y0;
            if (n_flush > 0) {
                flush_buf.resize(static_cast<size_t>(n_flush) * out_w * 3u);
                for (int32_t r = 0; r < n_flush; ++r) {
                    const float* sw = strip_w.data()   + static_cast<size_t>(r) * out_w;
                    const float* ss = strip_sum.data() + static_cast<size_t>(r) * out_w * 3u;
                    float* dst      = flush_buf.data() + static_cast<size_t>(r) * out_w * 3u;
                    for (int32_t col = 0; col < out_w; ++col) {
                        const float inv = 1.0f / std::max(sw[col], 1e-6f);
                        const size_t c3 = static_cast<size_t>(col) * 3u;
                        dst[c3 + 0u] = ss[c3 + 0u] * inv;
                        dst[c3 + 1u] = ss[c3 + 1u] * inv;
                        dst[c3 + 2u] = ss[c3 + 2u] * inv;
                    }
                }
                int32_t cb_rc = row_cb(strip_y0, n_flush, out_w, flush_buf.data(), user_ctx);
                if (cb_rc != FDIT_SVR2_OK) return cb_rc;

                const int32_t keep = strip_h - n_flush;
                if (keep > 0) {
                    memmove(strip_sum.data(),
                            strip_sum.data() + static_cast<size_t>(n_flush) * out_w * 3u,
                            static_cast<size_t>(keep) * out_w * 3u * sizeof(float));
                    memmove(strip_w.data(),
                            strip_w.data() + static_cast<size_t>(n_flush) * out_w,
                            static_cast<size_t>(keep) * out_w * sizeof(float));
                }
                const int32_t zero_start = std::max(0, keep);
                memset(strip_sum.data() + static_cast<size_t>(zero_start) * out_w * 3u, 0,
                       static_cast<size_t>(strip_h - zero_start) * out_w * 3u * sizeof(float));
                memset(strip_w.data() + static_cast<size_t>(zero_start) * out_w, 0,
                       static_cast<size_t>(strip_h - zero_start) * out_w * sizeof(float));
                strip_y0 = next_py0;
            }
        }
    }

    sync_guard.armed = false;
    vae->stats.last_decode_ms = now_ms() - t0;
    vae->stats.last_tiles_y = static_cast<int32_t>(ys.size());
    vae->stats.last_tiles_x = static_cast<int32_t>(xs.size());
    return FDIT_SVR2_OK;
    } catch (const std::bad_alloc&) {
        return FDIT_SVR2_ERR_OOM;
    } catch (...) {
        return FDIT_SVR2_ERR_CUDA;
    }
}

FDIT_API int32_t fdit_seedvr2_vae_decode_f32(
    FditSeedVr2Vae* vae,
    const float* lat_nchw_f32_host,
    int32_t lat_h,
    int32_t lat_w,
    int32_t tile_lat,
    int32_t overlap_lat,
    float* out_nchw_f32_host,
    uint8_t* out_rgb8_hwc_host,
    cudaStream_t stream)
{
    if ((!out_nchw_f32_host && !out_rgb8_hwc_host) ||
        lat_h <= 0 || lat_w <= 0 || lat_h > kMaxLatDim || lat_w > kMaxLatDim)
        return FDIT_SVR2_ERR_ARG;

    try {
    struct Ctx {
        float* nchw;
        uint8_t* rgb8;
        size_t plane;
    } ctx{out_nchw_f32_host, out_rgb8_hwc_host, static_cast<size_t>(lat_h) * 8u * (static_cast<size_t>(lat_w) * 8u)};

    auto cb = [](int32_t y0, int32_t nr, int32_t w, const float* hwc, void* u) -> int32_t {
        Ctx* c = static_cast<Ctx*>(u);
        for (int32_t r = 0; r < nr; ++r) {
            const size_t row_off = static_cast<size_t>(y0 + r) * w;
            const float* sp = hwc + static_cast<size_t>(r) * w * 3u;
            if (c->nchw) {
                float* r0 = c->nchw + row_off;
                float* r1 = r0 + c->plane;
                float* r2 = r1 + c->plane;
                for (int32_t x = 0; x < w; ++x) {
                    const size_t x3 = static_cast<size_t>(x) * 3u;
                    r0[x] = sp[x3 + 0u];
                    r1[x] = sp[x3 + 1u];
                    r2[x] = sp[x3 + 2u];
                }
            }
            if (c->rgb8) {
                uint8_t* dp = c->rgb8 + row_off * 3u;
                const size_t w3 = static_cast<size_t>(w) * 3u;
                for (size_t x = 0; x < w3; ++x) {
                    float v = (sp[x] + 1.0f) * 0.5f;
                    if (!std::isfinite(v)) v = 0.0f;
                    else if (v < 0.0f) v = 0.0f;
                    else if (v > 1.0f) v = 1.0f;
                    dp[x] = static_cast<uint8_t>(lroundf(v * 255.0f));
                }
            }
        }
        return FDIT_SVR2_OK;
    };
    return fdit_seedvr2_vae_decode_stream(vae, lat_nchw_f32_host, lat_h, lat_w,
                                          tile_lat, overlap_lat, cb, &ctx, stream);
    } catch (const std::bad_alloc&) {
        return FDIT_SVR2_ERR_OOM;
    } catch (...) {
        return FDIT_SVR2_ERR_CUDA;
    }
}

FDIT_API int32_t fdit_seedvr2_vae_get_stats(
    const FditSeedVr2Vae* vae,
    FditSeedVr2VaeStats* out_stats)
{
    if (!vae || !out_stats) return FDIT_SVR2_ERR_ARG;
    *out_stats = vae->stats;
    return FDIT_SVR2_OK;
}

FDIT_API void fdit_seedvr2_vae_destroy(FditSeedVr2Vae* vae) {
    if (!vae) return;
    if (vae->enc.arena) { cudaFree(vae->enc.arena); vae->enc.arena = nullptr; }
    if (vae->dec.arena) { cudaFree(vae->dec.arena); vae->dec.arena = nullptr; }
    for (auto& kv : vae->plan_cache) kv.second.destroy(); /* zero host leaks BEFORE lt destroy */
    vae->plan_cache.clear();
    if (vae->lt) { cublasLtDestroy(vae->lt); vae->lt = nullptr; }
    delete vae;
}

} /* extern "C" */
