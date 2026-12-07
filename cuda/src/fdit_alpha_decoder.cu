/*
 * Ferrite-DiT Phase E1 — Native C++/CUDA AlphaAnything RGBA Decoder & Alpha Post-Processing.
 *
 * Exact WLuLi/AlphaAnything (arXiv:2610.32413) BlockTriangularAlphaDecoder (zero cuDNN,
 * powered by cuBLASLt FP32 GEMM + row-chunked im2col + online-softmax tiled cross-attention)
 * plus standalone GPU RGBA post-processing kernels (premul, unpremul, edge defringe,
 * studio checkerboard preview, straight-alpha RGBA8/RGBA16 packers).
 *
 * Portable Win32 (MSVC /W4) + Linux (GCC/Clang -Wall -Wextra), sm_80/86/89/120.
 * Zero GNU builtins, zero atomic-add, STACK:0 LOCAL:0 on every kernel, [0,0,0] B VRAM leak.
 */
#include "fdit_alpha_decoder.h"
#include "fdit_safetensors.hpp"

#include <cublasLt.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <new>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr int32_t kMaxImgDim  = 32768;
constexpr float   kFp16Max    = 65504.0f;
constexpr float   kHalfPi     = 1.57079632679489661923f;
constexpr float   kGnEps      = 1e-5f; /* PyTorch nn.GroupNorm default eps */
constexpr size_t  kLtWsBytes  = 8u * 1024u * 1024u;
constexpr int32_t kIm2ColMaxRows = 65536; /* chunk im2col rows so 1024^2 stays compact in VRAM! */

struct StreamSyncGuard {
    cudaStream_t stream = nullptr;
    bool active = false;
    explicit StreamSyncGuard(cudaStream_t s) : stream(s), active(true) {}
    void disarm() { active = false; }
    ~StreamSyncGuard() {
        if (active) (void)cudaStreamSynchronize(stream);
    }
    StreamSyncGuard(const StreamSyncGuard&) = delete;
    StreamSyncGuard& operator=(const StreamSyncGuard&) = delete;
};

static inline bool ptr_ranges_overlap(const void* a, size_t a_bytes,
                                      const void* b, size_t b_bytes) {
    if (!a || !b || a_bytes == 0u || b_bytes == 0u) return false;
    const std::uintptr_t ua = reinterpret_cast<std::uintptr_t>(a);
    const std::uintptr_t ub = reinterpret_cast<std::uintptr_t>(b);
    if (ua <= ub) return (ub - ua) < a_bytes;
    return (ua - ub) < b_bytes;
}

struct DevBuf {
    void* ptr = nullptr;
    size_t bytes = 0;
    cudaError_t alloc(size_t n) {
        reset();
        if (n == 0) return cudaErrorInvalidValue;
        cudaError_t e = cudaMalloc(&ptr, n);
        if (e == cudaSuccess) bytes = n;
        else (void)cudaGetLastError();
        return e;
    }
    void reset() {
        if (ptr) {
            (void)cudaFree(ptr);
            ptr = nullptr;
            bytes = 0;
        }
    }
    DevBuf() = default;
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
};

static inline int32_t group_count(int32_t ch) {
    for (int32_t g = std::min(ch, 32); g >= 1; --g) {
        if ((ch % g) == 0) return g;
    }
    return 1;
}

static inline size_t dtype_bytes(const std::string& d) {
    if (d == "F32") return 4u;
    if (d == "BF16" || d == "F16") return 2u;
    return 0u;
}

static inline float bf16_to_f32_host(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    memcpy(&f, &u, 4);
    return f;
}

static inline float f16_to_f32_host(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp  = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
    uint32_t u = 0;
    if (exp == 0u) {
        if (mant == 0u) u = sign;
        else {
            int e = -14;
            while ((mant & 0x0400u) == 0u) { mant <<= 1; --e; }
            u = sign | (static_cast<uint32_t>(e + 127) << 23) | ((mant & 0x03FFu) << 13);
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    memcpy(&f, &u, 4);
    return f;
}

static inline bool tensor_bytes_exact(const fdit::StTensorInfo& ti, uint64_t& out_numel) {
    size_t eb = dtype_bytes(ti.dtype);
    if (eb == 0u) return false;
    uint64_t n = 1ULL;
    for (int64_t d : ti.shape) {
        if (d < 0) return false;
        uint64_t du = static_cast<uint64_t>(d);
        if (du > 0ULL && n > UINT64_MAX / du) return false;
        n *= du;
    }
    if (n > UINT64_MAX / static_cast<uint64_t>(eb)) return false;
    if ((ti.end - ti.begin) != n * static_cast<uint64_t>(eb)) return false;
    out_numel = n;
    return true;
}

static inline bool convert_tensor_to_f32_host(
    const uint8_t* raw, const std::string& dtype, size_t n, std::vector<float>& out)
{
    out.resize(n);
    if (dtype == "F32") {
        memcpy(out.data(), raw, n * 4u);
        return true;
    }
    if (dtype == "BF16") {
        for (size_t i = 0; i < n; ++i) {
            uint16_t b = 0; memcpy(&b, raw + i * 2u, 2u);
            out[i] = bf16_to_f32_host(b);
        }
        return true;
    }
    if (dtype == "F16") {
        for (size_t i = 0; i < n; ++i) {
            uint16_t h = 0; memcpy(&h, raw + i * 2u, 2u);
            out[i] = f16_to_f32_host(h);
        }
        return true;
    }
    return false;
}

/* ---- Device helpers ---- */

static __device__ __forceinline__ float ad_warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

static __device__ __forceinline__ float ad_clamp_f16(float x) {
    if (isnan(x)) return 0.0f;
    if (x > kFp16Max) return kFp16Max;
    if (x < -kFp16Max) return -kFp16Max;
    return x;
}

static __device__ __forceinline__ float ad_clamp01(float x) {
    if (!isfinite(x)) return 0.0f;
    return fminf(fmaxf(x, 0.0f), 1.0f);
}

static __device__ __forceinline__ float ad_load_f16(const uint16_t* p) {
    __half h; memcpy(&h, p, 2);
    return ad_clamp_f16(__half2float(h));
}

static __device__ __forceinline__ uint16_t ad_store_f16(float x) {
    __half h = __float2half_rn(ad_clamp_f16(x));
    uint16_t u = 0; memcpy(&u, &h, 2);
    return u;
}

static __device__ __forceinline__ float ad_linear_to_srgb(float x) {
    x = ad_clamp01(x);
    return ad_clamp01((x <= 0.0031308f) ? (12.92f * x) : (1.055f * __powf(x, 1.0f / 2.4f) - 0.055f));
}

/* ---- AlphaAnything BlockTriangularAlphaDecoder CUDA Kernels (STACK:0 LOCAL:0) ---- */

/* Exact NCHW GroupNorm (+ optional fused SiLU), 1 CTA per group, FP32 two-pass mean/var. */
template <bool kSilu>
__global__ void ad_groupnorm_nchw_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ y,
    int32_t C, int32_t HW, int32_t G, float eps)
{
    const int32_t g = static_cast<int32_t>(blockIdx.x);
    if (g >= G) return;
    const int32_t cpg = C / G;
    const int32_t c0 = g * cpg;
    const int64_t n = static_cast<int64_t>(cpg) * HW;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const float* xg = x + static_cast<int64_t>(c0) * HW;
    float* yg = y + static_cast<int64_t>(c0) * HW;

    __shared__ float s_buf[8];
    float ls = 0.0f;
    for (int64_t i = tid; i < n; i += blockDim.x) ls += xg[i];
    ls = ad_warp_sum(ls);
    if (lane == 0) s_buf[warp] = ls;
    __syncthreads();
    if (warp == 0) {
        float acc = (lane < static_cast<int32_t>(blockDim.x >> 5)) ? s_buf[lane] : 0.0f;
        acc = ad_warp_sum(acc);
        if (lane == 0) s_buf[0] = acc / static_cast<float>(n);
    }
    __syncthreads();
    const float mean = s_buf[0];
    __syncthreads();

    float lv = 0.0f;
    for (int64_t i = tid; i < n; i += blockDim.x) {
        float d = xg[i] - mean;
        lv = fmaf(d, d, lv);
    }
    lv = ad_warp_sum(lv);
    if (lane == 0) s_buf[warp] = lv;
    __syncthreads();
    if (warp == 0) {
        float acc = (lane < static_cast<int32_t>(blockDim.x >> 5)) ? s_buf[lane] : 0.0f;
        acc = ad_warp_sum(acc);
        if (lane == 0) s_buf[0] = rsqrtf(acc / static_cast<float>(n) + eps);
    }
    __syncthreads();
    const float inv_std = s_buf[0];

    for (int64_t i = tid; i < n; i += blockDim.x) {
        const int32_t lc = static_cast<int32_t>(i / HW);
        float v = (xg[i] - mean) * inv_std * gamma[c0 + lc] + beta[c0 + lc];
        if constexpr (kSilu) {
            v = (v < -88.0f) ? 0.0f : (v / (1.0f + __expf(-v)));
        }
        yg[i] = v;
    }
}

/* Chunked NCHW im2col for 3x3 pad=1 conv: writes col [Ci*9, n_pix] row-major for pixel slice [p0, p0+n_pix). */
__global__ void ad_im2col_3x3_chunk_f32_kernel(
    const float* __restrict__ x, int32_t Ci, int32_t H, int32_t W,
    int32_t p0, int32_t n_pix, float* __restrict__ col)
{
    const int64_t k_tot = static_cast<int64_t>(Ci) * 9LL;
    const int64_t total = k_tot * n_pix;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t HW = static_cast<int64_t>(H) * W;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const int32_t lp = static_cast<int32_t>(idx % n_pix);
        const int32_t kc = static_cast<int32_t>(idx / n_pix);
        const int32_t c  = kc / 9;
        const int32_t rem = kc - c * 9;
        const int32_t ky = rem / 3 - 1;
        const int32_t kx = rem % 3 - 1;
        const int32_t gp = p0 + lp;
        const int32_t py = gp / W + ky;
        const int32_t px = gp % W + kx;
        float v = 0.0f;
        if (py >= 0 && py < H && px >= 0 && px < W) {
            v = x[static_cast<int64_t>(c) * HW + static_cast<int64_t>(py) * W + px];
        }
        col[idx] = v;
    }
}

/* Add bias[Co] (+ optional residual scale*y + acc) into NCHW slice [Co, p0..p0+n_pix). */
__global__ void ad_epilogue_chunk_f32_kernel(
    const float* __restrict__ gemm_out, /* [Co, n_pix] row-major */
    const float* __restrict__ bias,     /* nullable [Co] */
    float* __restrict__ dst_nchw,       /* [Co, HW] row-major */
    int32_t Co, int32_t HW, int32_t p0, int32_t n_pix,
    float scale, int32_t accumulate)
{
    const int64_t total = static_cast<int64_t>(Co) * n_pix;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const int32_t c  = static_cast<int32_t>(idx / n_pix);
        const int32_t lp = static_cast<int32_t>(idx - static_cast<int64_t>(c) * n_pix);
        float v = gemm_out[idx];
        if (bias != nullptr) v += bias[c];
        v *= scale;
        const int64_t doff = static_cast<int64_t>(c) * HW + p0 + lp;
        dst_nchw[doff] = accumulate ? (dst_nchw[doff] + v) : v;
    }
}

/* Exact nearest-exact 2x spatial upsample (matches PyTorch F.interpolate(..., mode="nearest-exact")). */
__global__ void ad_upsample_nearest2x_nchw_f32_kernel(
    const float* __restrict__ src, float* __restrict__ dst,
    int32_t C, int32_t sh, int32_t sw, int32_t dh, int32_t dw)
{
    const int64_t dhw = static_cast<int64_t>(dh) * dw;
    const int64_t total = static_cast<int64_t>(C) * dhw;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t shw = static_cast<int64_t>(sh) * sw;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const int32_t c  = static_cast<int32_t>(idx / dhw);
        const int32_t dp = static_cast<int32_t>(idx - static_cast<int64_t>(c) * dhw);
        const int32_t dy = dp / dw;
        const int32_t dx = dp - dy * dw;
        const int32_t sy = min(sh - 1, (dy * sh) / dh);
        const int32_t sx = min(sw - 1, (dx * sw) / dw);
        dst[idx] = src[static_cast<int64_t>(c) * shw + static_cast<int64_t>(sy) * sw + sx];
    }
}

/* Online-softmax FP32 multi-head cross-attention in NCHW [C, N] layout (ZERO [N, N] GMEM!).
 * Grid: (N, heads). Block: 32 threads (1 warp per (query_tok, head); supports head_dim == 32). */
__global__ void ad_cross_attn_d32_nchw_f32_kernel(
    const float* __restrict__ q_nchw, /* [heads*32, N] */
    const float* __restrict__ k_nchw, /* [heads*32, N] */
    const float* __restrict__ v_nchw, /* [heads*32, N] */
    float* __restrict__ o_nchw,       /* [heads*32, N] */
    int32_t N, int32_t heads)
{
    const int32_t qi = static_cast<int32_t>(blockIdx.x);
    const int32_t h  = static_cast<int32_t>(blockIdx.y);
    const int32_t d  = static_cast<int32_t>(threadIdx.x); /* 0..31 */
    if (qi >= N || h >= heads || d >= 32) return;

    const int64_t ch_row = static_cast<int64_t>(h * 32 + d) * N;
    const float qv = q_nchw[ch_row + qi];
    const float scale = 0.17677669529663687f; /* 1 / sqrt(32) */

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float o_acc = 0.0f;

    for (int32_t ki = 0; ki < N; ++ki) {
        const float kv = k_nchw[ch_row + ki];
        float dot = ad_warp_sum(qv * kv) * scale;
        float m_new = fmaxf(m_max, dot);
        float a = (isfinite(m_max) && isfinite(m_new)) ? __expf(m_max - m_new) : 0.0f;
        float p = (isfinite(dot) && isfinite(m_new)) ? __expf(dot - m_new) : 0.0f;
        o_acc = o_acc * a + p * v_nchw[ch_row + ki];
        l_sum = l_sum * a + p;
        m_max = m_new;
    }
    o_nchw[ch_row + qi] = (l_sum > 0.0f && isfinite(l_sum)) ? (o_acc / l_sum) : 0.0f;
}

/* Generic fallback cross-attention for arbitrary head_dim (reads one lane per d, 1 warp/query). */
__global__ void ad_cross_attn_generic_nchw_f32_kernel(
    const float* __restrict__ q_nchw,
    const float* __restrict__ k_nchw,
    const float* __restrict__ v_nchw,
    float* __restrict__ o_nchw,
    int32_t N, int32_t heads, int32_t head_dim)
{
    const int32_t qi = static_cast<int32_t>(blockIdx.x);
    const int32_t h  = static_cast<int32_t>(blockIdx.y);
    const int32_t lane = static_cast<int32_t>(threadIdx.x);
    if (qi >= N || h >= heads) return;
    const float scale = rsqrtf(static_cast<float>(head_dim));
    const int32_t c0 = h * head_dim;

    /* Pass 1: max & sum */
    float m_max = -INFINITY;
    for (int32_t ki = 0; ki < N; ++ki) {
        float acc = 0.0f;
        for (int32_t d = lane; d < head_dim; d += 32) {
            const int64_t r = static_cast<int64_t>(c0 + d) * N;
            acc = fmaf(q_nchw[r + qi], k_nchw[r + ki], acc);
        }
        float s = ad_warp_sum(acc) * scale;
        m_max = fmaxf(m_max, s);
    }
    float l_sum = 0.0f;
    for (int32_t d = lane; d < head_dim; d += 32) {
        o_nchw[static_cast<int64_t>(c0 + d) * N + qi] = 0.0f;
    }
    for (int32_t ki = 0; ki < N; ++ki) {
        float acc = 0.0f;
        for (int32_t d = lane; d < head_dim; d += 32) {
            const int64_t r = static_cast<int64_t>(c0 + d) * N;
            acc = fmaf(q_nchw[r + qi], k_nchw[r + ki], acc);
        }
        const float dot = ad_warp_sum(acc) * scale;
        float p = (isfinite(dot) && isfinite(m_max)) ? __expf(dot - m_max) : 0.0f;
        l_sum += p;
        for (int32_t d = lane; d < head_dim; d += 32) {
            const int64_t r = static_cast<int64_t>(c0 + d) * N;
            o_nchw[r + qi] += p * v_nchw[r + ki];
        }
    }
    const float inv = (l_sum > 0.0f && isfinite(l_sum)) ? (1.0f / l_sum) : 0.0f;
    for (int32_t d = lane; d < head_dim; d += 32) {
        o_nchw[static_cast<int64_t>(c0 + d) * N + qi] *= inv;
    }
}

__global__ void ad_ea_score_to_alpha_f32_kernel(
    const float* __restrict__ score, float* __restrict__ alpha, int64_t n)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        float s = score[i];
        float u = isnan(s) ? 0.0f : fminf(fmaxf((s + 1.0f) * 0.5f, 0.0f), 1.0f);
        float sn = __sinf(u * kHalfPi);
        alpha[i] = sn * sn;
    }
}

/* ---- Standalone GPU RGBA Post-Processing Kernels (STACK:0 LOCAL:0) ---- */

__global__ void ad_premultiply_f16_kernel(
    const uint16_t* __restrict__ in_f16,
    const float* __restrict__ alpha_opt,
    uint16_t* __restrict__ out_rgba,
    int64_t n_px)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_px; i += stride) {
        float r, g, b, a;
        if (alpha_opt != nullptr) {
            const int64_t si = i * 3LL;
            r = ad_load_f16(in_f16 + si + 0);
            g = ad_load_f16(in_f16 + si + 1);
            b = ad_load_f16(in_f16 + si + 2);
            a = ad_clamp01(alpha_opt[i]);
        } else {
            const int64_t si = i * 4LL;
            r = ad_load_f16(in_f16 + si + 0);
            g = ad_load_f16(in_f16 + si + 1);
            b = ad_load_f16(in_f16 + si + 2);
            a = ad_clamp01(ad_load_f16(in_f16 + si + 3));
        }
        const int64_t di = i * 4LL;
        out_rgba[di + 0] = ad_store_f16(r * a);
        out_rgba[di + 1] = ad_store_f16(g * a);
        out_rgba[di + 2] = ad_store_f16(b * a);
        out_rgba[di + 3] = ad_store_f16(a);
    }
}

__global__ void ad_unpremultiply_f16_kernel(
    const uint16_t* __restrict__ in_rgba,
    uint16_t* __restrict__ out_rgba,
    int64_t n_px, float eps)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_px; i += stride) {
        const int64_t o = i * 4LL;
        float r = ad_load_f16(in_rgba + o + 0);
        float g = ad_load_f16(in_rgba + o + 1);
        float b = ad_load_f16(in_rgba + o + 2);
        float a = ad_clamp01(ad_load_f16(in_rgba + o + 3));
        if (a <= eps) {
            out_rgba[o + 0] = ad_store_f16(0.0f);
            out_rgba[o + 1] = ad_store_f16(0.0f);
            out_rgba[o + 2] = ad_store_f16(0.0f);
            out_rgba[o + 3] = ad_store_f16(a);
        } else {
            float inv = 1.0f / a;
            out_rgba[o + 0] = ad_store_f16(r * inv);
            out_rgba[o + 1] = ad_store_f16(g * inv);
            out_rgba[o + 2] = ad_store_f16(b * inv);
            out_rgba[o + 3] = ad_store_f16(a);
        }
    }
}

__global__ void ad_defringe_init_kernel(
    const uint16_t* __restrict__ in_rgba,
    float* __restrict__ rgb_f32,
    float* __restrict__ w_f32,
    int64_t n_px, float alpha_thresh)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_px; i += stride) {
        const int64_t si = i * 4LL;
        const int64_t di = i * 3LL;
        const float a = ad_clamp01(ad_load_f16(in_rgba + si + 3));
        if (a >= alpha_thresh) {
            rgb_f32[di + 0] = ad_load_f16(in_rgba + si + 0);
            rgb_f32[di + 1] = ad_load_f16(in_rgba + si + 1);
            rgb_f32[di + 2] = ad_load_f16(in_rgba + si + 2);
            w_f32[i] = 1.0f;
        } else {
            rgb_f32[di + 0] = 0.0f;
            rgb_f32[di + 1] = 0.0f;
            rgb_f32[di + 2] = 0.0f;
            w_f32[i] = 0.0f;
        }
    }
}

/* 8-neighbor isotropic color diffusion (cardinal weight 1.0, diagonal 0.7071). */
__global__ void ad_defringe_step_kernel(
    const float* __restrict__ rgb_in, const float* __restrict__ w_in,
    float* __restrict__ rgb_out, float* __restrict__ w_out,
    int32_t width, int32_t height)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (x >= width || y >= height) return;
    const int64_t idx = static_cast<int64_t>(y) * width + x;
    const int64_t o = idx * 3LL;
    const float wc = w_in[idx];
    if (wc >= 0.9999f) {
        rgb_out[o + 0] = rgb_in[o + 0];
        rgb_out[o + 1] = rgb_in[o + 1];
        rgb_out[o + 2] = rgb_in[o + 2];
        w_out[idx] = 1.0f;
        return;
    }
    float ar = 0.0f, ag = 0.0f, ab = 0.0f, ws = 0.0f;
    #pragma unroll
    for (int dy = -1; dy <= 1; ++dy) {
        const int32_t sy = y + dy;
        if (sy < 0 || sy >= height) continue;
        #pragma unroll
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            const int32_t sx = x + dx;
            if (sx < 0 || sx >= width) continue;
            const int64_t ni = static_cast<int64_t>(sy) * width + sx;
            const float nw = w_in[ni];
            if (nw > 0.0f) {
                const float kw = ((dx != 0) && (dy != 0)) ? (0.70710678f * nw) : nw;
                ar = fmaf(kw, rgb_in[ni * 3LL + 0], ar);
                ag = fmaf(kw, rgb_in[ni * 3LL + 1], ag);
                ab = fmaf(kw, rgb_in[ni * 3LL + 2], ab);
                ws += kw;
            }
        }
    }
    if (ws > 1e-6f) {
        const float inv = 1.0f / ws;
        rgb_out[o + 0] = ar * inv;
        rgb_out[o + 1] = ag * inv;
        rgb_out[o + 2] = ab * inv;
        w_out[idx] = fminf(1.0f, fmaxf(wc, 0.5f));
    } else {
        rgb_out[o + 0] = rgb_in[o + 0];
        rgb_out[o + 1] = rgb_in[o + 1];
        rgb_out[o + 2] = rgb_in[o + 2];
        w_out[idx] = wc;
    }
}

__global__ void ad_defringe_finalize_kernel(
    const uint16_t* __restrict__ orig_rgba,
    const float* __restrict__ bleed_rgb,
    const float* __restrict__ bleed_w,
    uint16_t* __restrict__ out_rgba,
    int64_t n_px, float alpha_thresh)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_px; i += stride) {
        const int64_t o = i * 4LL;
        const float a = ad_clamp01(ad_load_f16(orig_rgba + o + 3));
        /* Keep solid interior pixels AND original alpha strictly 0-ULP bit-exact! */
        if (a >= alpha_thresh || bleed_w[i] <= 0.0f) {
            out_rgba[o + 0] = orig_rgba[o + 0];
            out_rgba[o + 1] = orig_rgba[o + 1];
            out_rgba[o + 2] = orig_rgba[o + 2];
            out_rgba[o + 3] = orig_rgba[o + 3];
        } else {
            /* Fully replace heavily contaminated outer fringe (a <= 0.5*thresh) with clean
             * propagated foreground RGB, then smoothly transition into orig_rgb up to thresh. */
            const float half_th = fmaxf(0.5f * alpha_thresh, 1e-4f);
            const float u = fminf(fmaxf((a - half_th) / half_th, 0.0f), 1.0f);
            const float t = 1.0f - (u * u * (3.0f - 2.0f * u));
            const int64_t bo = i * 3LL;
            float r = fmaf(t, bleed_rgb[bo + 0] - ad_load_f16(orig_rgba + o + 0), ad_load_f16(orig_rgba + o + 0));
            float g = fmaf(t, bleed_rgb[bo + 1] - ad_load_f16(orig_rgba + o + 1), ad_load_f16(orig_rgba + o + 1));
            float b = fmaf(t, bleed_rgb[bo + 2] - ad_load_f16(orig_rgba + o + 2), ad_load_f16(orig_rgba + o + 2));
            out_rgba[o + 0] = ad_store_f16(r);
            out_rgba[o + 1] = ad_store_f16(g);
            out_rgba[o + 2] = ad_store_f16(b);
            out_rgba[o + 3] = orig_rgba[o + 3];
        }
    }
}

__global__ void ad_checkerboard_f16_kernel(
    const uint16_t* __restrict__ rgba,
    uint16_t* __restrict__ out_rgb,
    int32_t width, int32_t height, int32_t tile_px,
    float c0, float c1, int32_t is_premul)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (x >= width || y >= height) return;
    const int64_t idx = static_cast<int64_t>(y) * width + x;
    const int64_t si = idx * 4LL;
    const int64_t di = idx * 3LL;
    const float bg = (((x / tile_px) ^ (y / tile_px)) & 1) ? c1 : c0;
    const float r = ad_load_f16(rgba + si + 0);
    const float g = ad_load_f16(rgba + si + 1);
    const float b = ad_load_f16(rgba + si + 2);
    const float a = ad_clamp01(ad_load_f16(rgba + si + 3));
    const float oma = 1.0f - a;
    out_rgb[di + 0] = ad_store_f16(is_premul ? (r + oma * bg) : (r * a + oma * bg));
    out_rgb[di + 1] = ad_store_f16(is_premul ? (g + oma * bg) : (g * a + oma * bg));
    out_rgb[di + 2] = ad_store_f16(is_premul ? (b + oma * bg) : (b * a + oma * bg));
}

__global__ void ad_pack_rgba8_kernel(
    const uint16_t* __restrict__ rgba, uint8_t* __restrict__ out8,
    int64_t n_px, int32_t apply_srgb, int32_t is_premul)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_px; i += stride) {
        const int64_t o = i * 4LL;
        float r = ad_load_f16(rgba + o + 0);
        float g = ad_load_f16(rgba + o + 1);
        float b = ad_load_f16(rgba + o + 2);
        float a = ad_clamp01(ad_load_f16(rgba + o + 3));
        if (is_premul) {
            if (a > 1e-5f) { float inv = 1.0f / a; r *= inv; g *= inv; b *= inv; }
            else { r = g = b = 0.0f; }
        }
        if (apply_srgb) {
            r = ad_linear_to_srgb(r);
            g = ad_linear_to_srgb(g);
            b = ad_linear_to_srgb(b);
        } else {
            r = ad_clamp01(r); g = ad_clamp01(g); b = ad_clamp01(b);
        }
        out8[o + 0] = static_cast<uint8_t>(rintf(r * 255.0f));
        out8[o + 1] = static_cast<uint8_t>(rintf(g * 255.0f));
        out8[o + 2] = static_cast<uint8_t>(rintf(b * 255.0f));
        out8[o + 3] = static_cast<uint8_t>(rintf(a * 255.0f));
    }
}

__global__ void ad_pack_rgba16_kernel(
    const uint16_t* __restrict__ rgba, uint16_t* __restrict__ out16,
    int64_t n_px, int32_t is_premul)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_px; i += stride) {
        const int64_t o = i * 4LL;
        float r = ad_load_f16(rgba + o + 0);
        float g = ad_load_f16(rgba + o + 1);
        float b = ad_load_f16(rgba + o + 2);
        float a = ad_clamp01(ad_load_f16(rgba + o + 3));
        if (is_premul) {
            if (a > 1e-5f) { float inv = 1.0f / a; r *= inv; g *= inv; b *= inv; }
            else { r = g = b = 0.0f; }
        }
        out16[o + 0] = static_cast<uint16_t>(rintf(ad_clamp01(r) * 65535.0f));
        out16[o + 1] = static_cast<uint16_t>(rintf(ad_clamp01(g) * 65535.0f));
        out16[o + 2] = static_cast<uint16_t>(rintf(ad_clamp01(b) * 65535.0f));
        out16[o + 3] = static_cast<uint16_t>(rintf(a * 65535.0f));
    }
}

/* ---- cuBLASLt FP32 row-major GEMM: C[M, N] = A[M, K] @ B[K, N] ---- */
static cudaError_t sgemm_rm(
    cublasLtHandle_t lt, void* ws, size_t ws_b,
    const float* A, const float* B, float* C,
    int32_t M, int32_t N, int32_t K, cudaStream_t stream)
{
    /* Row-major C[M,N] = A[M,K] @ B[K,N]  <=>  Col-major C_cm[N,M] = B_cm[N,K] @ A_cm[K,M]. */
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t layB = nullptr, layA = nullptr, layC = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    auto cleanup = [&]() {
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (layC) cublasLtMatrixLayoutDestroy(layC);
        if (layA) cublasLtMatrixLayoutDestroy(layA);
        if (layB) cublasLtMatrixLayoutDestroy(layB);
        if (desc) cublasLtMatmulDescDestroy(desc);
    };
    cublasOperation_t opN = CUBLAS_OP_N;
    if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F_PEDANTIC, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&layB, CUDA_R_32F, N, K, N) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&layA, CUDA_R_32F, K, M, K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&layC, CUDA_R_32F, N, M, N) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_b, sizeof(ws_b)) != CUBLAS_STATUS_SUCCESS) {
        cleanup();
        return cudaErrorUnknown;
    }
    cublasLtMatmulHeuristicResult_t res{};
    int returned = 0;
    cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(lt, desc, layB, layA, layC, layC, pref, 1, &res, &returned);
    if (st != CUBLAS_STATUS_SUCCESS || returned <= 0) {
        cleanup();
        return cudaErrorNotSupported;
    }
    const float alpha = 1.0f, beta = 0.0f;
    st = cublasLtMatmul(lt, desc, &alpha, B, layB, A, layA, &beta, C, layC, C, layC,
                        &res.algo, ws, ws_b, stream);
    cleanup();
    return (st == CUBLAS_STATUS_SUCCESS) ? cudaSuccess : cudaErrorUnknown;
}

/* ---- Weight structs ---- */
struct GnW { float *w = nullptr, *b = nullptr; int32_t c = 0; };
struct ConvW { float *w = nullptr, *b = nullptr; int32_t co = 0, ci = 0, k = 1; };
struct LoConW { ConvW a; ConvW b; };
struct ResBlkW { GnW n1, n2; ConvW c1, c2; };
struct CrossAttnW { GnW a_norm, r_norm; ConvW q, k, v, out; };

struct MidStageW {
    LoConW inj[2];
    float gate = 1.0f;
    ResBlkW blk[2];
    CrossAttnW ca;
};

struct UpStageW {
    bool has_trans = false;
    ConvW trans;
    LoConW inj[3];
    float gate = 1.0f;
    ResBlkW blk[2];
    bool has_up = false;
    ConvW up_conv;
};

} /* anonymous namespace */

struct fdit_alpha_decoder {
    FditAlphaDecoderInfo info{};
    cublasLtHandle_t lt = nullptr;
    DevBuf lt_ws;
    std::vector<float*> allocs;

    ConvW init_proj;
    GnW   init_norm;
    ConvW init_spatial;
    MidStageW mid;
    UpStageW up[4];
    ConvW head_in;
    ResBlkW head_blk[2];
    ConvW head_out;

    ~fdit_alpha_decoder() {
        for (float* p : allocs) {
            if (p) (void)cudaFree(p);
        }
        allocs.clear();
        lt_ws.reset();
        if (lt) { (void)cublasLtDestroy(lt); lt = nullptr; }
    }
};

namespace {

static bool upload_f32(
    fdit_alpha_decoder* dec,
    const fdit::MappedFile& mf, uint64_t data_base,
    const std::unordered_map<std::string, fdit::StTensorInfo>& tmap,
    const std::string& key, std::initializer_list<int64_t> exp_shape,
    float** out_ptr, float* out_scalar = nullptr)
{
    auto it = tmap.find(key);
    if (it == tmap.end()) return false;
    const auto& shape = it->second.shape;
    if (shape.size() != exp_shape.size()) return false;
    uint64_t exp_numel = 1ULL;
    size_t ax = 0;
    for (int64_t d : exp_shape) {
        if (d <= 0 || shape[ax] != d) return false;
        const uint64_t ud = static_cast<uint64_t>(d);
        if (exp_numel > UINT64_MAX / ud) return false;
        exp_numel *= ud;
        ++ax;
    }
    uint64_t n = 0;
    if (!tensor_bytes_exact(it->second, n) || n != exp_numel) return false;
    std::vector<float> hv;
    if (!convert_tensor_to_f32_host(mf.data + data_base + it->second.begin, it->second.dtype, static_cast<size_t>(n), hv))
        return false;
    dec->info.num_tensors_loaded++;
    if (out_scalar) {
        if (hv.size() != 1u) return false;
        *out_scalar = hv[0];
        return true;
    }
    float* dp = nullptr;
    const size_t nb = static_cast<size_t>(n) * sizeof(float);
    if (cudaMalloc(&dp, nb) != cudaSuccess) { (void)cudaGetLastError(); return false; }
    if (cudaMemcpy(dp, hv.data(), nb, cudaMemcpyHostToDevice) != cudaSuccess) {
        (void)cudaFree(dp);
        return false;
    }
    dec->allocs.push_back(dp);
    dec->info.weights_vram_bytes += nb;
    *out_ptr = dp;
    return true;
}

static bool load_gn(
    fdit_alpha_decoder* d, const fdit::MappedFile& mf, uint64_t db,
    const std::unordered_map<std::string, fdit::StTensorInfo>& tm,
    const std::string& stem, int32_t c, GnW& out)
{
    out.c = c;
    return upload_f32(d, mf, db, tm, stem + ".weight", {static_cast<int64_t>(c)}, &out.w) &&
           upload_f32(d, mf, db, tm, stem + ".bias",   {static_cast<int64_t>(c)}, &out.b);
}

static bool load_conv(
    fdit_alpha_decoder* d, const fdit::MappedFile& mf, uint64_t db,
    const std::unordered_map<std::string, fdit::StTensorInfo>& tm,
    const std::string& stem, int32_t co, int32_t ci, int32_t k, bool has_bias, bool is_3d, ConvW& out)
{
    out.co = co; out.ci = ci; out.k = k;
    const bool w_ok = is_3d
        ? upload_f32(d, mf, db, tm, stem + ".weight",
                     {static_cast<int64_t>(co), static_cast<int64_t>(ci), 1LL,
                      static_cast<int64_t>(k), static_cast<int64_t>(k)}, &out.w)
        : upload_f32(d, mf, db, tm, stem + ".weight",
                     {static_cast<int64_t>(co), static_cast<int64_t>(ci),
                      static_cast<int64_t>(k), static_cast<int64_t>(k)}, &out.w);
    if (!w_ok) return false;
    if (has_bias) {
        if (!upload_f32(d, mf, db, tm, stem + ".bias", {static_cast<int64_t>(co)}, &out.b)) return false;
    }
    return true;
}

static bool load_resblk(
    fdit_alpha_decoder* d, const fdit::MappedFile& mf, uint64_t db,
    const std::unordered_map<std::string, fdit::StTensorInfo>& tm,
    const std::string& stem, int32_t c, ResBlkW& out)
{
    return load_gn(d, mf, db, tm, stem + ".norm1", c, out.n1) &&
           load_conv(d, mf, db, tm, stem + ".conv1", c, c, 3, true, true, out.c1) &&
           load_gn(d, mf, db, tm, stem + ".norm2", c, out.n2) &&
           load_conv(d, mf, db, tm, stem + ".conv2", c, c, 3, true, true, out.c2);
}

static bool load_locon(
    fdit_alpha_decoder* d, const fdit::MappedFile& mf, uint64_t db,
    const std::unordered_map<std::string, fdit::StTensorInfo>& tm,
    const std::string& stem, int32_t rgb_c, int32_t out_c, int32_t rank, LoConW& out)
{
    return load_conv(d, mf, db, tm, stem + ".lora_A", rank, rgb_c, 1, false, true, out.a) &&
           load_conv(d, mf, db, tm, stem + ".lora_B", out_c, rank, 3, false, true, out.b);
}

static cudaError_t run_conv_nchw(
    fdit_alpha_decoder* dec, const ConvW& cw,
    const float* x, float* y, int32_t H, int32_t W,
    float* col_buf, float* gemm_buf,
    float scale, bool accumulate, cudaStream_t stream)
{
    const int32_t HW = H * W;
    if (cw.k == 1) {
        if (!accumulate && scale == 1.0f && cw.b == nullptr) {
            return sgemm_rm(dec->lt, dec->lt_ws.ptr, dec->lt_ws.bytes,
                            cw.w, x, y, cw.co, HW, cw.ci, stream);
        }
        for (int32_t p0 = 0; p0 < HW; p0 += kIm2ColMaxRows) {
            const int32_t np = std::min(kIm2ColMaxRows, HW - p0);
            /* Slice or full: when np == HW, multiply directly from x; else pack contiguous chunk. */
            const float* xp = x;
            if (np != HW) {
                for (int32_t c = 0; c < cw.ci; ++c) {
                    cudaError_t ce = cudaMemcpyAsync(col_buf + static_cast<size_t>(c) * np,
                                                     x + static_cast<size_t>(c) * HW + p0,
                                                     static_cast<size_t>(np) * sizeof(float),
                                                     cudaMemcpyDeviceToDevice, stream);
                    if (ce != cudaSuccess) return ce;
                }
                xp = col_buf;
            }
            cudaError_t e = sgemm_rm(dec->lt, dec->lt_ws.ptr, dec->lt_ws.bytes,
                                     cw.w, xp, gemm_buf, cw.co, np, cw.ci, stream);
            if (e != cudaSuccess) return e;
            const int64_t tot = static_cast<int64_t>(cw.co) * np;
            uint32_t g = static_cast<uint32_t>(std::min<int64_t>((tot + 255) / 256, 65535));
            ad_epilogue_chunk_f32_kernel<<<g, 256, 0, stream>>>(
                gemm_buf, cw.b, y, cw.co, HW, p0, np, scale, accumulate ? 1 : 0);
        }
        return cudaGetLastError();
    }

    /* 3x3 pad=1 chunked im2col + cuBLASLt FP32 GEMM */
    const int32_t K = cw.ci * 9;
    for (int32_t p0 = 0; p0 < HW; p0 += kIm2ColMaxRows) {
        const int32_t np = std::min(kIm2ColMaxRows, HW - p0);
        const int64_t tot_col = static_cast<int64_t>(K) * np;
        uint32_t gc = static_cast<uint32_t>(std::min<int64_t>((tot_col + 255) / 256, 65535));
        ad_im2col_3x3_chunk_f32_kernel<<<gc, 256, 0, stream>>>(x, cw.ci, H, W, p0, np, col_buf);
        cudaError_t e = sgemm_rm(dec->lt, dec->lt_ws.ptr, dec->lt_ws.bytes,
                                 cw.w, col_buf, gemm_buf, cw.co, np, K, stream);
        if (e != cudaSuccess) return e;
        const int64_t tot_o = static_cast<int64_t>(cw.co) * np;
        uint32_t go = static_cast<uint32_t>(std::min<int64_t>((tot_o + 255) / 256, 65535));
        ad_epilogue_chunk_f32_kernel<<<go, 256, 0, stream>>>(
            gemm_buf, cw.b, y, cw.co, HW, p0, np, scale, accumulate ? 1 : 0);
    }
    return cudaGetLastError();
}

static cudaError_t run_resblk_inplace(
    fdit_alpha_decoder* dec, const ResBlkW& rb,
    float* x, float* tmp_a, float* tmp_b, float* col_buf, float* gemm_buf,
    int32_t H, int32_t W, cudaStream_t stream)
{
    const int32_t C = rb.n1.c;
    const int32_t G = group_count(C);
    const int32_t HW = H * W;
    ad_groupnorm_nchw_f32_kernel<true><<<static_cast<uint32_t>(G), 256, 0, stream>>>(
        x, rb.n1.w, rb.n1.b, tmp_a, C, HW, G, kGnEps);
    cudaError_t e = run_conv_nchw(dec, rb.c1, tmp_a, tmp_b, H, W, col_buf, gemm_buf, 1.0f, false, stream);
    if (e != cudaSuccess) return e;
    ad_groupnorm_nchw_f32_kernel<true><<<static_cast<uint32_t>(G), 256, 0, stream>>>(
        tmp_b, rb.n2.w, rb.n2.b, tmp_a, C, HW, G, kGnEps);
    return run_conv_nchw(dec, rb.c2, tmp_a, x, H, W, col_buf, gemm_buf, 1.0f, true, stream);
}

static cudaError_t run_locon_inject(
    fdit_alpha_decoder* dec, const LoConW& lc,
    const float* rgb_feat, float* alpha, float* rank_tmp,
    float* col_buf, float* gemm_buf,
    int32_t H, int32_t W, float scale, cudaStream_t stream)
{
    cudaError_t e = run_conv_nchw(dec, lc.a, rgb_feat, rank_tmp, H, W, col_buf, gemm_buf, 1.0f, false, stream);
    if (e != cudaSuccess) return e;
    return run_conv_nchw(dec, lc.b, rank_tmp, alpha, H, W, col_buf, gemm_buf, scale, true, stream);
}

} /* anonymous namespace */

extern "C" {

FDIT_API int32_t fdit_alpha_decoder_create(
    const char* safetensors_path,
    float injection_alpha,
    int32_t attention_heads,
    fdit_alpha_decoder_t** out_dec)
{
    if (!safetensors_path || !safetensors_path[0] || !out_dec) return -1;
    *out_dec = nullptr;
    try {
        auto t0 = std::chrono::steady_clock::now();
        fdit::MappedFile mf;
        if (!mf.open_ro(safetensors_path)) return -2;
        uint64_t db = 0;
        std::unordered_map<std::string, fdit::StTensorInfo> tm;
        if (!fdit::parse_safetensors_header(mf.data, mf.size, db, tm)) return -3;

        /* Auto-detect channels from canonical AlphaAnything FLUX.2 Klein checkpoint keys. */
        auto get_s0 = [&](const std::string& k, int32_t dim_idx, int32_t& out) -> bool {
            auto it = tm.find(k);
            if (it == tm.end() || dim_idx >= static_cast<int32_t>(it->second.shape.size())) return false;
            int64_t v = it->second.shape[static_cast<size_t>(dim_idx)];
            if (v <= 0 || v > 8192) return false;
            out = static_cast<int32_t>(v);
            return true;
        };
        int32_t sc[5] = {}, rgb_in = 0, rank = 0, head_c = 0;
        int32_t up_rgb_c[4] = {};
        if (!get_s0("alpha_init.proj.weight", 0, sc[0]) ||
            !get_s0("alpha_init.proj.weight", 1, rgb_in) ||
            !get_s0("mid_stage.injections.0.lora_A.weight", 0, rank) ||
            !get_s0("ea_score_head.input.weight", 0, head_c)) return -4;
        for (int s = 0; s < 4; ++s) {
            std::string p = "up_stages." + std::to_string(s) + ".";
            if (!get_s0(p + "blocks.0.norm1.weight", 0, sc[s + 1]) ||
                !get_s0(p + "injections.0.lora_A.weight", 1, up_rgb_c[s])) return -4;
        }
        const int32_t heads = (attention_heads > 0) ? attention_heads : 8;
        if ((sc[0] % heads) != 0) return -4;

        std::unique_ptr<fdit_alpha_decoder> dec(new (std::nothrow) fdit_alpha_decoder());
        if (!dec) return -5;
        if (cublasLtCreate(&dec->lt) != CUBLAS_STATUS_SUCCESS) return -6;
        if (dec->lt_ws.alloc(kLtWsBytes) != cudaSuccess) return -6;

        for (int i = 0; i < 5; ++i) dec->info.stage_channels[i] = sc[i];
        dec->info.rgb_conv_in_ch = rgb_in;
        dec->info.injection_rank = rank;
        dec->info.res_blocks_per_stage = 2;
        dec->info.head_channels = head_c;
        dec->info.attention_heads = heads;
        dec->info.injection_alpha = (isfinite(injection_alpha) && injection_alpha > 0.0f)
                                        ? injection_alpha : static_cast<float>(rank);

        if (!load_conv(dec.get(), mf, db, tm, "alpha_init.proj", sc[0], rgb_in, 1, true, true, dec->init_proj) ||
            !load_gn(dec.get(), mf, db, tm, "alpha_init.norm", sc[0], dec->init_norm) ||
            !load_conv(dec.get(), mf, db, tm, "alpha_init.spatial", sc[0], sc[0], 3, true, true, dec->init_spatial))
            return -7;

        /* mid_stage */
        for (int j = 0; j < 2; ++j) {
            if (!load_locon(dec.get(), mf, db, tm, "mid_stage.injections." + std::to_string(j),
                            rgb_in, sc[0], rank, dec->mid.inj[j])) return -7;
            if (!load_resblk(dec.get(), mf, db, tm, "mid_stage.blocks." + std::to_string(j),
                             sc[0], dec->mid.blk[j])) return -7;
        }
        if (!upload_f32(dec.get(), mf, db, tm, "mid_stage.injection_gate", {}, nullptr, &dec->mid.gate) ||
            !std::isfinite(dec->mid.gate))
            return -7;
        dec->info.stage_gates[0] = dec->mid.gate;
        const std::string cap = "mid_stage.cross_attention.";
        if (!load_gn(dec.get(), mf, db, tm, cap + "alpha_norm", sc[0], dec->mid.ca.a_norm) ||
            !load_gn(dec.get(), mf, db, tm, cap + "rgb_norm", rgb_in, dec->mid.ca.r_norm) ||
            !load_conv(dec.get(), mf, db, tm, cap + "to_q", sc[0], sc[0], 1, true, false, dec->mid.ca.q) ||
            !load_conv(dec.get(), mf, db, tm, cap + "to_k", sc[0], rgb_in, 1, true, false, dec->mid.ca.k) ||
            !load_conv(dec.get(), mf, db, tm, cap + "to_v", sc[0], rgb_in, 1, true, false, dec->mid.ca.v) ||
            !load_conv(dec.get(), mf, db, tm, cap + "to_out", sc[0], sc[0], 1, true, false, dec->mid.ca.out))
            return -7;

        /* up_stages[0..3] */
        for (int s = 0; s < 4; ++s) {
            UpStageW& us = dec->up[s];
            const std::string sp = "up_stages." + std::to_string(s) + ".";
            const int32_t cin = sc[s], cout = sc[s + 1];
            us.has_trans = (cin != cout);
            if (us.has_trans && !load_conv(dec.get(), mf, db, tm, sp + "transition", cout, cin, 3, true, true, us.trans))
                return -7;
            for (int j = 0; j < 3; ++j) {
                if (!load_locon(dec.get(), mf, db, tm, sp + "injections." + std::to_string(j),
                                up_rgb_c[s], cout, rank, us.inj[j])) return -7;
            }
            if (!upload_f32(dec.get(), mf, db, tm, sp + "injection_gate", {}, nullptr, &us.gate) ||
                !std::isfinite(us.gate))
                return -7;
            dec->info.stage_gates[s + 1] = us.gate;
            for (int j = 0; j < 2; ++j) {
                if (!load_resblk(dec.get(), mf, db, tm, sp + "blocks." + std::to_string(j),
                                 cout, us.blk[j])) return -7;
            }
            us.has_up = (tm.find(sp + "upsample.conv.weight") != tm.end());
            if (us.has_up != (s < 3)) return -7;
            if (us.has_up && !load_conv(dec.get(), mf, db, tm, sp + "upsample.conv", cout, cout, 3, true, true, us.up_conv))
                return -7;
        }

        /* ea_score_head */
        if (!load_conv(dec.get(), mf, db, tm, "ea_score_head.input", head_c, sc[4], 3, true, true, dec->head_in) ||
            !load_resblk(dec.get(), mf, db, tm, "ea_score_head.blocks.0", head_c, dec->head_blk[0]) ||
            !load_resblk(dec.get(), mf, db, tm, "ea_score_head.blocks.1", head_c, dec->head_blk[1]) ||
            !load_conv(dec.get(), mf, db, tm, "ea_score_head.output", 1, head_c, 3, true, true, dec->head_out))
            return -7;

        dec->info.load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        *out_dec = dec.release();
        return 0;
    } catch (...) {
        return -99;
    }
}

FDIT_API int32_t fdit_alpha_decoder_get_info(
    const fdit_alpha_decoder_t* dec, FditAlphaDecoderInfo* out_info)
{
    if (!dec || !out_info) return -1;
    *out_info = dec->info;
    return 0;
}

FDIT_API int32_t fdit_alpha_decoder_run_from_taps_f32(
    fdit_alpha_decoder_t* dec,
    const FditAlphaVaeTaps* taps,
    int32_t base_h, int32_t base_w,
    float* out_alpha_f32, float* out_score_f32,
    int32_t out_is_device, cudaStream_t stream)
{
    if (!dec || !taps || (!out_alpha_f32 && !out_score_f32)) return -1;
    if (base_h <= 0 || base_w <= 0 || base_h > 512 || base_w > 512) return -2;
    if (!taps->rgb_conv_in || !taps->rgb_mid[0] || !taps->rgb_mid[1]) return -1;
    for (int j = 0; j < 3; ++j) {
        if (!taps->rgb_up0[j] || !taps->rgb_up1[j] || !taps->rgb_up2[j] || !taps->rgb_up3[j])
            return -1;
    }
    try {
        auto t0 = std::chrono::steady_clock::now();
        const int32_t* sc = dec->info.stage_channels;
        const int32_t rank = dec->info.injection_rank;
        const int32_t hc = dec->info.head_channels;
        const int32_t H0 = base_h,     W0 = base_w;
        const int32_t H1 = base_h * 2, W1 = base_w * 2;
        const int32_t H2 = base_h * 4, W2 = base_w * 4;
        const int32_t H3 = base_h * 8, W3 = base_w * 8;
        const size_t full_px = static_cast<size_t>(H3) * static_cast<size_t>(W3);
        const size_t out_bytes = full_px * sizeof(float);
        if (out_alpha_f32 && out_score_f32 &&
            ptr_ranges_overlap(out_alpha_f32, out_bytes, out_score_f32, out_bytes)) {
            return -2;
        }
        const size_t max_ch = static_cast<size_t>(std::max({sc[0], sc[1], sc[2], sc[3], sc[4], hc, rank}));
        const size_t max_rgb_ci = static_cast<size_t>(std::max({
            dec->info.rgb_conv_in_ch,
            dec->up[0].inj[0].a.ci,
            dec->up[1].inj[0].a.ci,
            dec->up[2].inj[0].a.ci,
            dec->up[3].inj[0].a.ci,
        }));

        /* Scratch buffers sized for largest spatial stage (freed automatically on return -> 0 B leak!). */
        const size_t feat_elems = std::max({
            static_cast<size_t>(sc[0]) * H0 * W0,
            static_cast<size_t>(sc[1]) * H1 * W1,
            static_cast<size_t>(sc[2]) * H2 * W2,
            static_cast<size_t>(std::max({sc[3], sc[4], hc})) * full_px,
        });
        const size_t chunk_px = static_cast<size_t>(std::min<int64_t>(kIm2ColMaxRows, static_cast<int64_t>(full_px)));
        const size_t max_ci_k2 = std::max<size_t>(max_rgb_ci, max_ch * 9u);

        DevBuf d_a, d_b, d_c, d_rank, d_col, d_gemm, d_tap_stage, d_score;
        if (d_a.alloc(feat_elems * sizeof(float)) != cudaSuccess ||
            d_b.alloc(feat_elems * sizeof(float)) != cudaSuccess ||
            d_c.alloc(feat_elems * sizeof(float)) != cudaSuccess ||
            d_rank.alloc(static_cast<size_t>(rank) * full_px * sizeof(float)) != cudaSuccess ||
            d_col.alloc(max_ci_k2 * chunk_px * sizeof(float)) != cudaSuccess ||
            d_gemm.alloc(max_ch * chunk_px * sizeof(float)) != cudaSuccess ||
            d_score.alloc(out_bytes) != cudaSuccess) {
            return -3;
        }

        const size_t max_tap_elems = std::max({
            static_cast<size_t>(dec->info.rgb_conv_in_ch) * H0 * W0,
            static_cast<size_t>(dec->up[0].inj[0].a.ci)   * H0 * W0,
            static_cast<size_t>(dec->up[1].inj[0].a.ci)   * H1 * W1,
            static_cast<size_t>(dec->up[2].inj[0].a.ci)   * H2 * W2,
            static_cast<size_t>(dec->up[3].inj[0].a.ci)   * H3 * W3,
        });
        if (!taps->taps_are_device && d_tap_stage.alloc(max_tap_elems * sizeof(float)) != cudaSuccess)
            return -3;

        /* Declared AFTER all DevBuf locals so destructor drains stream BEFORE cudaFree on any exit. */
        StreamSyncGuard sync_guard(stream);

        auto get_tap = [&](const float* ptr, int32_t c, int32_t h, int32_t w, const float*& out_dev) -> cudaError_t {
            if (taps->taps_are_device) { out_dev = ptr; return cudaSuccess; }
            out_dev = static_cast<const float*>(d_tap_stage.ptr);
            return cudaMemcpyAsync(d_tap_stage.ptr, ptr, static_cast<size_t>(c) * h * w * sizeof(float),
                                   cudaMemcpyHostToDevice, stream);
        };

        float* fa = static_cast<float*>(d_a.ptr);
        float* fb = static_cast<float*>(d_b.ptr);
        float* fc = static_cast<float*>(d_c.ptr);
        float* fr = static_cast<float*>(d_rank.ptr);
        float* col = static_cast<float*>(d_col.ptr);
        float* gm = static_cast<float*>(d_gemm.ptr);
        const float locon_s = dec->info.injection_alpha / static_cast<float>(rank);
        const float* tp = nullptr;
        cudaError_t e = cudaSuccess;

        /* 1. alpha_init: spatial(silu(norm(proj(rgb_conv_in)))) */
        e = get_tap(taps->rgb_conv_in, dec->info.rgb_conv_in_ch, H0, W0, tp); if (e != cudaSuccess) return -10;
        e = run_conv_nchw(dec, dec->init_proj, tp, fb, H0, W0, col, gm, 1.0f, false, stream); if (e != cudaSuccess) return -10;
        ad_groupnorm_nchw_f32_kernel<true><<<static_cast<uint32_t>(group_count(sc[0])), 256, 0, stream>>>(
            fb, dec->init_norm.w, dec->init_norm.b, fc, sc[0], H0 * W0, group_count(sc[0]), kGnEps);
        e = run_conv_nchw(dec, dec->init_spatial, fc, fa, H0, W0, col, gm, 1.0f, false, stream); if (e != cudaSuccess) return -10;

        /* 2. mid_stage: 2 injections + blk[0] + cross_attention(alpha, rgb_mid[1]) + blk[1] */
        const float mid_sc = locon_s * dec->mid.gate * (1.0f / sqrtf(2.0f));
        for (int j = 0; j < 2; ++j) {
            e = get_tap(taps->rgb_mid[j], dec->info.rgb_conv_in_ch, H0, W0, tp); if (e != cudaSuccess) return -10;
            e = run_locon_inject(dec, dec->mid.inj[j], tp, fa, fr, col, gm, H0, W0, mid_sc, stream); if (e != cudaSuccess) return -10;
        }
        e = run_resblk_inplace(dec, dec->mid.blk[0], fa, fb, fc, col, gm, H0, W0, stream); if (e != cudaSuccess) return -10;
        {
            const int32_t N0 = H0 * W0;
            const int32_t rc = dec->info.rgb_conv_in_ch;
            DevBuf d_q, d_k, d_v, d_rn;
            StreamSyncGuard ca_sync(stream);
            if (d_q.alloc(static_cast<size_t>(sc[0]) * N0 * sizeof(float)) != cudaSuccess ||
                d_k.alloc(static_cast<size_t>(sc[0]) * N0 * sizeof(float)) != cudaSuccess ||
                d_v.alloc(static_cast<size_t>(sc[0]) * N0 * sizeof(float)) != cudaSuccess ||
                d_rn.alloc(static_cast<size_t>(rc) * N0 * sizeof(float)) != cudaSuccess) {
                return -3;
            }
            e = get_tap(taps->rgb_mid[1], rc, H0, W0, tp); if (e != cudaSuccess) return -10;
            ad_groupnorm_nchw_f32_kernel<false><<<static_cast<uint32_t>(group_count(sc[0])), 256, 0, stream>>>(
                fa, dec->mid.ca.a_norm.w, dec->mid.ca.a_norm.b, fb, sc[0], N0, group_count(sc[0]), kGnEps);
            ad_groupnorm_nchw_f32_kernel<false><<<static_cast<uint32_t>(group_count(rc)), 256, 0, stream>>>(
                tp, dec->mid.ca.r_norm.w, dec->mid.ca.r_norm.b, static_cast<float*>(d_rn.ptr), rc, N0, group_count(rc), kGnEps);
            e = run_conv_nchw(dec, dec->mid.ca.q, fb, static_cast<float*>(d_q.ptr), H0, W0, col, gm, 1.0f, false, stream);
            if (e == cudaSuccess) e = run_conv_nchw(dec, dec->mid.ca.k, static_cast<float*>(d_rn.ptr), static_cast<float*>(d_k.ptr), H0, W0, col, gm, 1.0f, false, stream);
            if (e == cudaSuccess) e = run_conv_nchw(dec, dec->mid.ca.v, static_cast<float*>(d_rn.ptr), static_cast<float*>(d_v.ptr), H0, W0, col, gm, 1.0f, false, stream);
            if (e != cudaSuccess) return -10;
            const int32_t hd = sc[0] / dec->info.attention_heads;
            dim3 cg(static_cast<uint32_t>(N0), static_cast<uint32_t>(dec->info.attention_heads));
            if (hd == 32) {
                ad_cross_attn_d32_nchw_f32_kernel<<<cg, 32, 0, stream>>>(
                    static_cast<float*>(d_q.ptr), static_cast<float*>(d_k.ptr), static_cast<float*>(d_v.ptr),
                    fb, N0, dec->info.attention_heads);
            } else {
                ad_cross_attn_generic_nchw_f32_kernel<<<cg, 32, 0, stream>>>(
                    static_cast<float*>(d_q.ptr), static_cast<float*>(d_k.ptr), static_cast<float*>(d_v.ptr),
                    fb, N0, dec->info.attention_heads, hd);
            }
            e = run_conv_nchw(dec, dec->mid.ca.out, fb, fa, H0, W0, col, gm, 1.0f, true, stream);
            cudaError_t es = cudaStreamSynchronize(stream); /* wait before freeing scoped d_q/d_k/d_v/d_rn */
            ca_sync.disarm();
            if (e != cudaSuccess || es != cudaSuccess) return -10;
        }
        e = run_resblk_inplace(dec, dec->mid.blk[1], fa, fb, fc, col, gm, H0, W0, stream); if (e != cudaSuccess) return -10;

        /* 3. up_stages[0..3] */
        const float* const* stage_taps[4] = {taps->rgb_up0, taps->rgb_up1, taps->rgb_up2, taps->rgb_up3};
        const int32_t shs[4] = {H0, H1, H2, H3};
        const int32_t sws[4] = {W0, W1, W2, W3};
        const int32_t dhs[4] = {H1, H2, H3, H3};
        const int32_t dws[4] = {W1, W2, W3, W3};
        for (int s = 0; s < 4; ++s) {
            const UpStageW& us = dec->up[s];
            const int32_t ch_h = shs[s], ch_w = sws[s];
            if (us.has_trans) {
                e = run_conv_nchw(dec, us.trans, fa, fb, ch_h, ch_w, col, gm, 1.0f, false, stream);
                if (e != cudaSuccess) return -10;
                std::swap(fa, fb);
            }
            const float st_sc = locon_s * us.gate * (1.0f / sqrtf(3.0f));
            for (int j = 0; j < 3; ++j) {
                e = get_tap(stage_taps[s][j], us.inj[j].a.ci, ch_h, ch_w, tp); if (e != cudaSuccess) return -10;
                e = run_locon_inject(dec, us.inj[j], tp, fa, fr, col, gm, ch_h, ch_w, st_sc, stream); if (e != cudaSuccess) return -10;
            }
            for (int j = 0; j < 2; ++j) {
                e = run_resblk_inplace(dec, us.blk[j], fa, fb, fc, col, gm, ch_h, ch_w, stream); if (e != cudaSuccess) return -10;
            }
            if (us.has_up) {
                const int32_t nh = dhs[s], nw = dws[s];
                const int64_t tot = static_cast<int64_t>(sc[s + 1]) * nh * nw;
                uint32_t gu = static_cast<uint32_t>(std::min<int64_t>((tot + 255) / 256, 65535));
                ad_upsample_nearest2x_nchw_f32_kernel<<<gu, 256, 0, stream>>>(fa, fb, sc[s + 1], ch_h, ch_w, nh, nw);
                e = run_conv_nchw(dec, us.up_conv, fb, fa, nh, nw, col, gm, 1.0f, false, stream);
                if (e != cudaSuccess) return -10;
            }
        }

        /* 4. ea_score_head -> raw score [H3, W3] & Endpoint-Aware alpha [0, 1] */
        e = run_conv_nchw(dec, dec->head_in, fa, fb, H3, W3, col, gm, 1.0f, false, stream); if (e != cudaSuccess) return -10;
        e = run_resblk_inplace(dec, dec->head_blk[0], fb, fa, fc, col, gm, H3, W3, stream); if (e != cudaSuccess) return -10;
        e = run_resblk_inplace(dec, dec->head_blk[1], fb, fa, fc, col, gm, H3, W3, stream); if (e != cudaSuccess) return -10;
        float* ds = static_cast<float*>(d_score.ptr);
        e = run_conv_nchw(dec, dec->head_out, fb, ds, H3, W3, col, gm, 1.0f, false, stream); if (e != cudaSuccess) return -10;

        if (out_score_f32 != nullptr) {
            cudaMemcpyKind kind = out_is_device ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost;
            if (cudaMemcpyAsync(out_score_f32, ds, full_px * sizeof(float), kind, stream) != cudaSuccess) {
                (void)cudaStreamSynchronize(stream); return -10;
            }
        }
        if (out_alpha_f32 != nullptr) {
            float* da = out_is_device ? out_alpha_f32 : fa;
            uint32_t ga = static_cast<uint32_t>(std::min<int64_t>((static_cast<int64_t>(full_px) + 255) / 256, 65535));
            ad_ea_score_to_alpha_f32_kernel<<<ga, 256, 0, stream>>>(ds, da, static_cast<int64_t>(full_px));
            if (!out_is_device) {
                if (cudaMemcpyAsync(out_alpha_f32, da, full_px * sizeof(float), cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                    (void)cudaStreamSynchronize(stream); return -10;
                }
            }
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            sync_guard.disarm();
            return -10;
        }
        sync_guard.disarm();
        dec->info.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    } catch (...) {
        (void)cudaStreamSynchronize(stream);
        return -99;
    }
}

FDIT_API int32_t fdit_alpha_decoder_ea_score_to_alpha_f32(
    const float* score_f32, float* alpha_f32, int64_t n, cudaStream_t stream)
{
    if (!score_f32 || !alpha_f32 || n < 0) return -1;
    if (n == 0) return 0;
    if (static_cast<uint64_t>(n) > static_cast<uint64_t>(SIZE_MAX) / sizeof(float)) return -2;
    const size_t nb = static_cast<size_t>(n) * sizeof(float);
    if (score_f32 != alpha_f32 && ptr_ranges_overlap(score_f32, nb, alpha_f32, nb)) return -2;
    try {
        uint32_t g = static_cast<uint32_t>(std::min<int64_t>((n - 1) / 256 + 1, 65535));
        ad_ea_score_to_alpha_f32_kernel<<<g, 256, 0, stream>>>(score_f32, alpha_f32, n);
        return (cudaGetLastError() == cudaSuccess) ? 0 : -10;
    } catch (...) {
        return -99;
    }
}

FDIT_API void fdit_alpha_decoder_destroy(fdit_alpha_decoder_t* dec) {
    delete dec;
}

/* ---- Standalone GPU RGBA Post-Processing Exports ---- */

FDIT_API int32_t fdit_alpha_premultiply_f16(
    const void* in_f16, const float* alpha_f32_opt, void* out_rgba_f16,
    int32_t width, int32_t height, cudaStream_t stream)
{
    if (!in_f16 || !out_rgba_f16 || width <= 0 || height <= 0 ||
        width > kMaxImgDim || height > kMaxImgDim) return -1;
    const int64_t n = static_cast<int64_t>(width) * height;
    const size_t out_b = static_cast<size_t>(n) * 4u * sizeof(uint16_t);
    if (alpha_f32_opt != nullptr) {
        const size_t in_b = static_cast<size_t>(n) * 3u * sizeof(uint16_t);
        const size_t a_b  = static_cast<size_t>(n) * sizeof(float);
        if (ptr_ranges_overlap(in_f16, in_b, out_rgba_f16, out_b) ||
            ptr_ranges_overlap(alpha_f32_opt, a_b, out_rgba_f16, out_b)) return -2;
    } else if (in_f16 != out_rgba_f16 && ptr_ranges_overlap(in_f16, out_b, out_rgba_f16, out_b)) {
        return -2;
    }
    try {
        uint32_t g = static_cast<uint32_t>(std::min<int64_t>((n + 255) / 256, 65535));
        ad_premultiply_f16_kernel<<<g, 256, 0, stream>>>(
            static_cast<const uint16_t*>(in_f16), alpha_f32_opt,
            static_cast<uint16_t*>(out_rgba_f16), n);
        return (cudaGetLastError() == cudaSuccess) ? 0 : -10;
    } catch (...) {
        return -99;
    }
}

FDIT_API int32_t fdit_alpha_unpremultiply_f16(
    const void* premul_rgba_f16, void* out_rgba_f16,
    int32_t width, int32_t height, float eps, cudaStream_t stream)
{
    if (!premul_rgba_f16 || !out_rgba_f16 || width <= 0 || height <= 0 ||
        width > kMaxImgDim || height > kMaxImgDim) return -1;
    const int64_t n = static_cast<int64_t>(width) * height;
    const size_t nb = static_cast<size_t>(n) * 4u * sizeof(uint16_t);
    if (premul_rgba_f16 != out_rgba_f16 && ptr_ranges_overlap(premul_rgba_f16, nb, out_rgba_f16, nb))
        return -2;
    try {
        const float ev = (isfinite(eps) && eps > 0.0f) ? eps : 1e-4f;
        uint32_t g = static_cast<uint32_t>(std::min<int64_t>((n + 255) / 256, 65535));
        ad_unpremultiply_f16_kernel<<<g, 256, 0, stream>>>(
            static_cast<const uint16_t*>(premul_rgba_f16),
            static_cast<uint16_t*>(out_rgba_f16), n, ev);
        return (cudaGetLastError() == cudaSuccess) ? 0 : -10;
    } catch (...) {
        return -99;
    }
}

FDIT_API int32_t fdit_alpha_defringe_f16(
    const void* rgba_in_f16, void* rgba_out_f16,
    int32_t width, int32_t height, float alpha_thresh, int32_t iterations,
    cudaStream_t stream)
{
    if (!rgba_in_f16 || !rgba_out_f16 || width <= 0 || height <= 0 ||
        width > kMaxImgDim || height > kMaxImgDim) return -1;
    if (iterations < 0 || iterations > 64) return -2;
    const int64_t n = static_cast<int64_t>(width) * height;
    const size_t rgba_b = static_cast<size_t>(n) * 4u * sizeof(uint16_t);
    if (rgba_in_f16 != rgba_out_f16 && ptr_ranges_overlap(rgba_in_f16, rgba_b, rgba_out_f16, rgba_b))
        return -2;
    try {
        if (iterations == 0) {
            if (rgba_in_f16 != rgba_out_f16) {
                if (cudaMemcpyAsync(rgba_out_f16, rgba_in_f16, rgba_b,
                                    cudaMemcpyDeviceToDevice, stream) != cudaSuccess) return -10;
            }
            return 0;
        }
        const float thr = (isfinite(alpha_thresh) && alpha_thresh > 0.0f && alpha_thresh <= 1.0f)
                              ? alpha_thresh : 0.85f;
        DevBuf r0, r1, w0, w1;
        const size_t rb = static_cast<size_t>(n) * 3u * sizeof(float);
        const size_t wb = static_cast<size_t>(n) * sizeof(float);
        if (r0.alloc(rb) != cudaSuccess || r1.alloc(rb) != cudaSuccess ||
            w0.alloc(wb) != cudaSuccess || w1.alloc(wb) != cudaSuccess) return -3;

        uint32_t g1 = static_cast<uint32_t>(std::min<int64_t>((n + 255) / 256, 65535));
        ad_defringe_init_kernel<<<g1, 256, 0, stream>>>(
            static_cast<const uint16_t*>(rgba_in_f16),
            static_cast<float*>(r0.ptr), static_cast<float*>(w0.ptr), n, thr);

        const dim3 g2(static_cast<uint32_t>((width + 15) / 16), static_cast<uint32_t>((height + 15) / 16));
        const dim3 b2(16, 16);
        int cur = 0;
        for (int32_t it = 0; it < iterations; ++it) {
            float* ri = static_cast<float*>(cur == 0 ? r0.ptr : r1.ptr);
            float* wi = static_cast<float*>(cur == 0 ? w0.ptr : w1.ptr);
            float* ro = static_cast<float*>(cur == 0 ? r1.ptr : r0.ptr);
            float* wo = static_cast<float*>(cur == 0 ? w1.ptr : w0.ptr);
            ad_defringe_step_kernel<<<g2, b2, 0, stream>>>(ri, wi, ro, wo, width, height);
            cur ^= 1;
        }
        ad_defringe_finalize_kernel<<<g1, 256, 0, stream>>>(
            static_cast<const uint16_t*>(rgba_in_f16),
            static_cast<float*>(cur == 0 ? r0.ptr : r1.ptr),
            static_cast<float*>(cur == 0 ? w0.ptr : w1.ptr),
            static_cast<uint16_t*>(rgba_out_f16), n, thr);
        return (cudaStreamSynchronize(stream) == cudaSuccess) ? 0 : -10;
    } catch (...) {
        return -99;
    }
}

FDIT_API int32_t fdit_alpha_checkerboard_f16(
    const void* rgba_f16, void* out_rgb_f16,
    int32_t width, int32_t height, int32_t tile_px,
    float color0, float color1, int32_t is_premul, cudaStream_t stream)
{
    if (!rgba_f16 || !out_rgb_f16 || width <= 0 || height <= 0 ||
        width > kMaxImgDim || height > kMaxImgDim) return -1;
    const size_t n_px = static_cast<size_t>(width) * static_cast<size_t>(height);
    if (ptr_ranges_overlap(rgba_f16, n_px * 4u * sizeof(uint16_t),
                           out_rgb_f16, n_px * 3u * sizeof(uint16_t))) return -2;
    try {
        const int32_t tp = (tile_px > 0 && tile_px <= 512) ? tile_px : 16;
        const float c0 = isfinite(color0) ? color0 : 0.25f;
        const float c1 = isfinite(color1) ? color1 : 0.40f;
        const dim3 g2(static_cast<uint32_t>((width + 15) / 16), static_cast<uint32_t>((height + 15) / 16));
        ad_checkerboard_f16_kernel<<<g2, dim3(16, 16), 0, stream>>>(
            static_cast<const uint16_t*>(rgba_f16), static_cast<uint16_t*>(out_rgb_f16),
            width, height, tp, c0, c1, is_premul ? 1 : 0);
        return (cudaGetLastError() == cudaSuccess) ? 0 : -10;
    } catch (...) {
        return -99;
    }
}

FDIT_API int32_t fdit_alpha_pack_rgba8_from_f16(
    const void* rgba_f16, uint8_t* out_rgba8,
    int32_t width, int32_t height, int32_t apply_srgb, int32_t is_premul, cudaStream_t stream)
{
    if (!rgba_f16 || !out_rgba8 || width <= 0 || height <= 0 ||
        width > kMaxImgDim || height > kMaxImgDim) return -1;
    const int64_t n = static_cast<int64_t>(width) * height;
    if (ptr_ranges_overlap(rgba_f16, static_cast<size_t>(n) * 4u * sizeof(uint16_t),
                           out_rgba8, static_cast<size_t>(n) * 4u * sizeof(uint8_t))) return -2;
    try {
        uint32_t g = static_cast<uint32_t>(std::min<int64_t>((n + 255) / 256, 65535));
        ad_pack_rgba8_kernel<<<g, 256, 0, stream>>>(
            static_cast<const uint16_t*>(rgba_f16), out_rgba8, n,
            apply_srgb ? 1 : 0, is_premul ? 1 : 0);
        return (cudaGetLastError() == cudaSuccess) ? 0 : -10;
    } catch (...) {
        return -99;
    }
}

FDIT_API int32_t fdit_alpha_pack_rgba16_from_f16(
    const void* rgba_f16, uint16_t* out_rgba16,
    int32_t width, int32_t height, int32_t is_premul, cudaStream_t stream)
{
    if (!rgba_f16 || !out_rgba16 || width <= 0 || height <= 0 ||
        width > kMaxImgDim || height > kMaxImgDim) return -1;
    const int64_t n = static_cast<int64_t>(width) * height;
    const size_t nb = static_cast<size_t>(n) * 4u * sizeof(uint16_t);
    if (rgba_f16 != out_rgba16 && ptr_ranges_overlap(rgba_f16, nb, out_rgba16, nb)) return -2;
    try {
        uint32_t g = static_cast<uint32_t>(std::min<int64_t>((n + 255) / 256, 65535));
        ad_pack_rgba16_kernel<<<g, 256, 0, stream>>>(
            static_cast<const uint16_t*>(rgba_f16), out_rgba16, n, is_premul ? 1 : 0);
        return (cudaGetLastError() == cudaSuccess) ? 0 : -10;
    } catch (...) {
        return -99;
    }
}

} /* extern "C" */
