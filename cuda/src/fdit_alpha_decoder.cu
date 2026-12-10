/*
 * Ferrite-DiT Phase E1 / FM-36 E1-c — Native C++/CUDA AlphaAnything RGBA Decoder (FP16 NHWC
 * Tensor Core) & Production Hair-Level Matting / Foreground Color Unmixing.
 *
 * Components:
 *   1. WLuLi/AlphaAnything (arXiv:2610.32413) BlockTriangularAlphaDecoder (zero cuDNN):
 *      - FP16 NHWC weights (~23.7 MiB, 2x smaller) + cuBLASLt CUBLAS_COMPUTE_32F Tensor Cores
 *      - Cached cuBLASLt matmul plans (zero per-call descriptor/heuristic overhead)
 *      - Persistent scratch arena inside fdit_alpha_decoder (zero per-call cudaMalloc churn,
 *        zero mid-pass cudaStreamSynchronize, [0,0,0] B leak on destroy!)
 *      - Vectorized uint4 (8x FP16) 3x3 NHWC im2col & direct zero-copy 1x1 conv GEMM
 *      - Single-read Welford/Chan deterministic NHWC GroupNorm (+ fused SiLU, zero atomicAdd)
 *      - Tiled cuBLASLt FP16 Tensor Core FP32-softmax cross-attention (+ SMEM d=32/generic fallback)
 *   2. Fast Multi-Level Foreground Estimation (Germer et al. 2020, arXiv:2006.14970):
 *      - Exact cancellation-free 2x2 closed-form update:
 *          res = (I - a*Fbar - om*Bbar) / (a^2 + om^2 + s),  F = Fbar + a*res,  B = Bbar + om*res
 *      - Single-CTA persistent FP32 SMEM solver for coarse pyramid levels (<= 32x32)
 *      - Full-occupancy stride-2 Red-Black Gauss-Seidel (zero idle checkerboard threads!)
 *      - Strictly linear RGB when input_is_srgb=1; 0-ULP lossless solid interior & alpha
 *      - Optional caller workspace for zero-malloc async / CUDA-Graph capture
 *   3. Fast Color Guided Filter (He et al. 2013):
 *      - Exact 3x3 RGB covariance + Cramer's rule inverse via O(1) pure-FP32 Knuth TwoSum (~48-bit)
 *        separable box filters (zero 1:64 FP64 instructions)
 *   4. Standalone GPU RGBA utilities (premul, unpremul, upgraded MLFE defringe, checkerboard,
 *      straight-alpha RGBA8/RGBA16 packers).
 *
 * Portable Win32 (MSVC /W4) + Linux (GCC/Clang -Wall -Wextra -Werror), sm_80/86/89/120.
 * Zero GNU builtins, zero atomicAdd, STACK:0 LOCAL:0 on every kernel, [0,0,0] B VRAM leak.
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
#include <cstdlib>
#include <initializer_list>
#include <memory>
#include <new>
#include <string>
#include <unordered_map>
#include <vector>

/* FD-W30f fused overlapped-halo SMEM MLFE level kernel: defined at file scope OUTSIDE the
 * anonymous namespace below (static => zero new T symbols in nm -g --defined-only). */
template <bool kOverhang, bool kFinalize, int32_t kIters>
static __global__ void __launch_bounds__(256, 2) ad_mlfe_level_fused_kernel(
    const uint2* __restrict__ I_cur,
    const uint2* __restrict__ F_prev,
    const uint2* __restrict__ B_prev,
    uint2* F_cur,
    uint2* B_cur,
    const uint16_t* orig_rgba,
    uint16_t* out_rgba,
    uint16_t* __restrict__ out_bg_rgb,
    int32_t w, int32_t h, int32_t pw, int32_t ph,
    float reg_eps, float grad_w, float solid_thresh, float omega,
    int32_t out_is_srgb);

namespace {

constexpr int32_t kMaxImgDim     = 32768;
constexpr float   kFp16Max       = 65504.0f;
constexpr float   kHalfPi        = 1.57079632679489661923f;
constexpr float   kGnEps         = 1e-5f;  /* PyTorch nn.GroupNorm default eps */
constexpr size_t  kLtWsBytes     = 16u * 1024u * 1024u;
constexpr int32_t kIm2ColMaxRows = 8192;
constexpr int32_t kGnMaxSlices   = 64;
constexpr int32_t kMlfeMaxLevels = 17;
constexpr int32_t kMlfeSmemCap   = 32;
constexpr int32_t kGfStripLen    = 64;

static inline int32_t im2col_chunk_rows(int32_t ci) {
    /* Power-of-2 L2-resident chunking (col[np, 9*ci] FP16 <= 18 MiB < 32 MiB L2!). */
    if (ci <= 128) return 8192;
    if (ci <= 256) return 4096;
    if (ci <= 512) return 2048;
    const int32_t k = std::max(1, ci * 9);
    const int32_t r = (9437184 / k) & ~127;
    return std::max(256, std::min(8192, r));
}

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

static inline bool safe_mul_sz(size_t a, size_t b, size_t& out) {
    if (a != 0u && b > SIZE_MAX / a) return false;
    out = a * b;
    return true;
}

static inline bool safe_add_sz(size_t a, size_t b, size_t& out) {
    if (b > SIZE_MAX - a) return false;
    out = a + b;
    return true;
}

static inline bool safe_align256_sz(size_t v, size_t& out) {
    if (v > SIZE_MAX - 255u) return false;
    out = (v + 255u) & ~size_t(255u);
    return true;
}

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
    cudaError_t ensure(size_t n) {
        if (n <= bytes && ptr != nullptr) return cudaSuccess;
        return alloc(n);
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

static inline uint16_t f32_to_f16_host(float f) {
    if (!std::isfinite(f)) return (f > 0.0f) ? 0x7BFFu : ((f < 0.0f) ? 0xFBFFu : 0x0000u);
    if (f > kFp16Max) f = kFp16Max;
    if (f < -kFp16Max) f = -kFp16Max;
    uint32_t u = 0;
    memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 127;
    uint32_t mant = u & 0x007FFFFFu;
    if (exp < -24) return static_cast<uint16_t>(sign);
    if (exp < -14) {
        mant |= 0x00800000u;
        const int32_t sh = -14 - exp + 13;
        const uint32_t half_bit = 1u << (sh - 1);
        const uint32_t rem = mant & ((1u << sh) - 1u);
        uint32_t m = mant >> sh;
        if (rem > half_bit || (rem == half_bit && (m & 1u))) ++m;
        return static_cast<uint16_t>(sign | m);
    }
    if (exp > 15) return static_cast<uint16_t>(sign | 0x7BFFu);
    const uint32_t rem = mant & 0x1FFFu;
    uint32_t m = mant >> 13;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
        ++m;
        if (m == 0x0400u) { m = 0u; ++exp; }
    }
    if (exp > 15) return static_cast<uint16_t>(sign | 0x7BFFu);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp + 15) << 10) | m);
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

/* ---- Device helpers (zero powf / zero stack spill!) ---- */

static __device__ __forceinline__ float ad_warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

struct ChanStats {
    float n;
    float mean;
    float m2;
};

static __device__ __forceinline__ ChanStats ad_chan_merge(ChanStats a, ChanStats b) {
    if (b.n <= 0.0f) return a;
    if (a.n <= 0.0f) return b;
    const float tot = a.n + b.n;
    const float d = b.mean - a.mean;
    const float mean = a.mean + d * (b.n / tot);
    const float m2 = a.m2 + b.m2 + d * d * (a.n * b.n / tot);
    return ChanStats{tot, mean, m2};
}

static __device__ __forceinline__ ChanStats ad_warp_chan_reduce(ChanStats v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        ChanStats o;
        o.n    = __shfl_xor_sync(0xffffffffu, v.n, mask);
        o.mean = __shfl_xor_sync(0xffffffffu, v.mean, mask);
        o.m2   = __shfl_xor_sync(0xffffffffu, v.m2, mask);
        v = ad_chan_merge(v, o);
    }
    return v;
}

static __device__ __forceinline__ float ad_warp_max(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, mask));
    }
    return v;
}

/* Error-free FP32 double-float (Knuth TwoSum, ~48-bit mantissa, zero 1:64 FP64 penalty!). */
struct Df32 { float hi, lo; };

static __device__ __forceinline__ Df32 df_add(Df32 a, float b) {
    const float s = __fadd_rn(a.hi, b);
    const float v = __fsub_rn(s, a.hi);
    const float e = __fadd_rn(__fsub_rn(a.hi, __fsub_rn(s, v)), __fsub_rn(b, v));
    return Df32{s, __fadd_rn(a.lo, e)};
}

static __device__ __forceinline__ Df32 df_merge(Df32 a, Df32 b) {
    Df32 r = df_add(a, b.hi);
    r.lo = __fadd_rn(r.lo, b.lo);
    const float s = __fadd_rn(r.hi, r.lo);
    return Df32{s, __fsub_rn(r.lo, __fsub_rn(s, r.hi))};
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

static __device__ __forceinline__ float ad_load_f16_u(uint16_t u) {
    __half h; memcpy(&h, &u, 2);
    return ad_clamp_f16(__half2float(h));
}

static __device__ __forceinline__ float ad_load_f16(const uint16_t* p) {
    return ad_load_f16_u(*p);
}

static __device__ __forceinline__ uint16_t ad_store_f16(float x) {
    __half h = __float2half_rn(ad_clamp_f16(x));
    uint16_t u = 0; memcpy(&u, &h, 2);
    return u;
}

static __device__ __forceinline__ uint2 ad_pack_h4(float x, float y, float z, float w) {
    __half2 h0 = __floats2half2_rn(ad_clamp_f16(x), ad_clamp_f16(y));
    __half2 h1 = __floats2half2_rn(ad_clamp_f16(z), ad_clamp_f16(w));
    uint2 u;
    memcpy(&u.x, &h0, 4);
    memcpy(&u.y, &h1, 4);
    return u;
}

static __device__ __forceinline__ float4 ad_unpack_h4(uint2 u) {
    __half2 h0, h1;
    memcpy(&h0, &u.x, 4);
    memcpy(&h1, &u.y, 4);
    float2 f0 = __half22float2(h0);
    float2 f1 = __half22float2(h1);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

static __device__ __forceinline__ float ad_srgb_to_linear(float x) {
    x = ad_clamp01(x);
    if (x <= 0.04045f) return x * (1.0f / 12.92f);
    const float u = fmaxf((x + 0.055f) * (1.0f / 1.055f), 1e-7f);
    return ad_clamp01(exp2f(2.4f * log2f(u)));
}

static __device__ __forceinline__ float ad_linear_to_srgb(float x) {
    x = ad_clamp01(x);
    if (x <= 0.0031308f) return ad_clamp01(12.92f * x);
    return ad_clamp01(1.055f * exp2f((1.0f / 2.4f) * log2f(fmaxf(x, 1e-7f))) - 0.055f);
}

/* ============================================================================
 * Part 1: AlphaAnything BlockTriangularAlphaDecoder — FP16 NHWC Kernels
 * ============================================================================ */

/* Convert read-only NCHW FP32 [C, HW] tap -> coalesced NHWC FP16 [HW, C] via 16x16 SMEM tile. */
__global__ void ad_nchw_f32_to_nhwc_f16_kernel(
    const float* __restrict__ src_nchw,
    __half* __restrict__ dst_nhwc,
    int32_t C, int32_t HW)
{
    __shared__ float s_tile[16][17]; /* +1 pad avoids bank conflict */
    const int32_t tx = static_cast<int32_t>(threadIdx.x); /* 0..15 */
    const int32_t ty = static_cast<int32_t>(threadIdx.y); /* 0..15 */
    const int32_t p0 = static_cast<int32_t>(blockIdx.x) * 16;
    const int32_t c0 = static_cast<int32_t>(blockIdx.y) * 16;

    const int32_t gp_in = p0 + tx;
    const int32_t gc_in = c0 + ty;
    if (gp_in < HW && gc_in < C) {
        s_tile[ty][tx] = src_nchw[static_cast<int64_t>(gc_in) * HW + gp_in];
    }
    __syncthreads();

    const int32_t gc_out = c0 + tx;
    const int32_t gp_out = p0 + ty;
    if (gp_out < HW && gc_out < C) {
        dst_nhwc[static_cast<int64_t>(gp_out) * C + gc_out] =
            __float2half_rn(ad_clamp_f16(s_tile[tx][ty]));
    }
}

/* Fast 100%-coalesced NHWC GroupNorm stage 1 for C <= 512 (1 thread per channel, 0 atomicAdd!). */
__global__ void ad_gn_nhwc_stats_coal_f16_kernel(
    const __half* __restrict__ x,
    ChanStats* __restrict__ partials, /* [G, n_slices] */
    int32_t C, int32_t HW, int32_t G, int32_t n_slices)
{
    __shared__ float s_n[512], s_m[512], s_m2[512];
    const int32_t s = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    if (s >= n_slices) return;
    const int32_t p_beg = static_cast<int32_t>((static_cast<int64_t>(HW) * s) / n_slices);
    const int32_t p_end = static_cast<int32_t>((static_cast<int64_t>(HW) * (s + 1)) / n_slices);

    if (tid < C) {
        ChanStats acc{0.0f, 0.0f, 0.0f};
        float b_sum = 0.0f, b_sq = 0.0f, b_ref = 0.0f;
        int32_t b_cnt = 0;
        const __half* xp = x + static_cast<int64_t>(p_beg) * C + tid;
        for (int32_t p = p_beg; p < p_end; ++p, xp += C) {
            const float v = __half2float(__ldg(xp));
            if (b_cnt == 0) b_ref = v;
            const float d = v - b_ref;
            b_sum += d;
            b_sq = fmaf(d, d, b_sq);
            if (++b_cnt == 32) {
                const float dm = b_sum * (1.0f / 32.0f);
                const float bm2 = fmaxf(b_sq - b_sum * dm, 0.0f);
                acc = ad_chan_merge(acc, ChanStats{32.0f, b_ref + dm, bm2});
                b_sum = 0.0f; b_sq = 0.0f; b_cnt = 0;
            }
        }
        if (b_cnt > 0) {
            const float fn = static_cast<float>(b_cnt);
            const float dm = b_sum / fn;
            const float bm2 = fmaxf(b_sq - b_sum * dm, 0.0f);
            acc = ad_chan_merge(acc, ChanStats{fn, b_ref + dm, bm2});
        }
        s_n[tid] = acc.n; s_m[tid] = acc.mean; s_m2[tid] = acc.m2;
    }
    __syncthreads();
    if (tid < G) {
        const int32_t cpg = C / G;
        const int32_t c0 = tid * cpg;
        ChanStats gv{0.0f, 0.0f, 0.0f};
        for (int32_t lc = 0; lc < cpg; ++lc) {
            gv = ad_chan_merge(gv, ChanStats{s_n[c0 + lc], s_m[c0 + lc], s_m2[c0 + lc]});
        }
        partials[static_cast<int64_t>(tid) * n_slices + s] = gv;
    }
}

/* Fast 100%-coalesced NHWC GroupNorm stage 2 (+ fused SiLU) for C <= 512 (gamma/beta in regs!). */
template <bool kSilu>
__global__ void ad_gn_nhwc_apply_coal_f16_kernel(
    const __half* __restrict__ x,
    const ChanStats* __restrict__ partials,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    __half* __restrict__ y,
    int32_t C, int32_t HW, int32_t G, int32_t n_slices, float eps)
{
    __shared__ float s_mean[32], s_inv[32];
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    if (tid < G) {
        ChanStats sv{0.0f, 0.0f, 0.0f};
        const ChanStats* gp = partials + static_cast<int64_t>(tid) * n_slices;
        for (int32_t s = 0; s < n_slices; ++s) {
            sv = ad_chan_merge(sv, gp[s]);
        }
        const float inv_n = (sv.n > 0.0f) ? (1.0f / sv.n) : 0.0f;
        s_mean[tid] = sv.mean;
        s_inv[tid]  = rsqrtf(fmaxf(sv.m2 * inv_n, 0.0f) + eps);
    }
    __syncthreads();
    if (tid >= C) return;

    const int32_t g = tid / (C / G);
    const float gw = __ldg(&gamma[tid]) * s_inv[g];
    const float gb = __ldg(&beta[tid]) - s_mean[g] * gw;

    const int32_t p_beg = static_cast<int32_t>((static_cast<int64_t>(HW) * blockIdx.x) / gridDim.x);
    const int32_t p_end = static_cast<int32_t>((static_cast<int64_t>(HW) * (blockIdx.x + 1)) / gridDim.x);
    const __half* xp = x + static_cast<int64_t>(p_beg) * C + tid;
    __half* yp = y + static_cast<int64_t>(p_beg) * C + tid;
    for (int32_t p = p_beg; p < p_end; ++p, xp += C, yp += C) {
        float v = fmaf(__half2float(__ldg(xp)), gw, gb);
        if constexpr (kSilu) {
            v = (v < -88.0f) ? 0.0f : (v / (1.0f + __expf(-v)));
        }
        *yp = __float2half_rn(ad_clamp_f16(v));
    }
}

/* Generic fallback Stage 1 for C > 512. */
__global__ void ad_gn_nhwc_stats_f16_kernel(
    const __half* __restrict__ x,
    ChanStats* __restrict__ partials, /* [G, n_slices] */
    int32_t C, int32_t HW, int32_t G, int32_t n_slices)
{
    const int32_t s = static_cast<int32_t>(blockIdx.x);
    const int32_t g = static_cast<int32_t>(blockIdx.y);
    if (s >= n_slices || g >= G) return;
    const int32_t cpg = C / G;
    const int32_t c0 = g * cpg;
    const int32_t p_beg = static_cast<int32_t>((static_cast<int64_t>(HW) * s) / n_slices);
    const int32_t p_end = static_cast<int32_t>((static_cast<int64_t>(HW) * (s + 1)) / n_slices);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;

    ChanStats acc{0.0f, 0.0f, 0.0f};
    /* Batch 16 pixels at a time shifted by first sample for fast divide-free precision! */
    float b_sum = 0.0f, b_sq = 0.0f, b_ref = 0.0f;
    int32_t b_cnt = 0;
    for (int32_t p = p_beg + tid; p < p_end; p += static_cast<int32_t>(blockDim.x)) {
        const __half* xp = x + static_cast<int64_t>(p) * C + c0;
        if (b_cnt == 0) b_ref = __half2float(__ldg(xp));
        for (int32_t lc = 0; lc < cpg; ++lc) {
            const float d = __half2float(__ldg(xp + lc)) - b_ref;
            b_sum += d;
            b_sq = fmaf(d, d, b_sq);
        }
        b_cnt += cpg;
        if (b_cnt >= 16 * cpg) {
            const float fn = static_cast<float>(b_cnt);
            const float dm = b_sum / fn;
            const float bm2 = fmaxf(b_sq - b_sum * dm, 0.0f);
            acc = ad_chan_merge(acc, ChanStats{fn, b_ref + dm, bm2});
            b_sum = 0.0f; b_sq = 0.0f; b_cnt = 0;
        }
    }
    if (b_cnt > 0) {
        const float fn = static_cast<float>(b_cnt);
        const float dm = b_sum / fn;
        const float bm2 = fmaxf(b_sq - b_sum * dm, 0.0f);
        acc = ad_chan_merge(acc, ChanStats{fn, b_ref + dm, bm2});
    }

    acc = ad_warp_chan_reduce(acc);
    __shared__ float s_n[8], s_m[8], s_m2[8];
    if (lane == 0) { s_n[warp] = acc.n; s_m[warp] = acc.mean; s_m2[warp] = acc.m2; }
    __syncthreads();
    if (warp == 0) {
        ChanStats wv{0.0f, 0.0f, 0.0f};
        if (lane < static_cast<int32_t>(blockDim.x >> 5)) {
            wv = ChanStats{s_n[lane], s_m[lane], s_m2[lane]};
        }
        wv = ad_warp_chan_reduce(wv);
        if (lane == 0) {
            partials[static_cast<int64_t>(g) * n_slices + s] = wv;
        }
    }
}

/* Stage 2 of deterministic NHWC GroupNorm (+ optional fused SiLU): reduces <=16 partials inline. */
template <bool kSilu>
__global__ void ad_gn_nhwc_apply_f16_kernel(
    const __half* __restrict__ x,
    const ChanStats* __restrict__ partials,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    __half* __restrict__ y,
    int32_t C, int32_t HW, int32_t G, int32_t n_slices, float eps)
{
    const int32_t g = static_cast<int32_t>(blockIdx.y);
    if (g >= G) return;
    const int32_t cpg = C / G;
    const int32_t c0 = g * cpg;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    __shared__ float s_mean, s_inv;
    if (tid < 32) {
        ChanStats sv{0.0f, 0.0f, 0.0f};
        for (int32_t s = tid; s < n_slices; s += 32) {
            sv = ad_chan_merge(sv, partials[static_cast<int64_t>(g) * n_slices + s]);
        }
        sv = ad_warp_chan_reduce(sv);
        if (tid == 0) {
            const float inv_n = (sv.n > 0.0f) ? (1.0f / sv.n) : 0.0f;
            s_mean = sv.mean;
            s_inv  = rsqrtf(fmaxf(sv.m2 * inv_n, 0.0f) + eps);
        }
    }
    __syncthreads();
    const float mean = s_mean;
    const float inv_std = s_inv;

    const int32_t stride = static_cast<int32_t>(gridDim.x) * static_cast<int32_t>(blockDim.x);
    for (int32_t p = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + tid;
         p < HW; p += stride) {
        const __half* xp = x + static_cast<int64_t>(p) * C + c0;
        __half* yp = y + static_cast<int64_t>(p) * C + c0;
        for (int32_t lc = 0; lc < cpg; ++lc) {
            float v = (__half2float(__ldg(xp + lc)) - mean) * inv_std * __ldg(&gamma[c0 + lc]) + __ldg(&beta[c0 + lc]);
            if constexpr (kSilu) {
                v = (v < -88.0f) ? 0.0f : (v / (1.0f + __expf(-v)));
            }
            yp[lc] = __float2half_rn(ad_clamp_f16(v));
        }
    }
}

/* Division-free vectorized uint4 (8x FP16) L2-resident 3x3 pad=1 NHWC im2col:
 * 16 threads/pixel when ci8 <= 16 (Ci <= 128), 32 threads/pixel otherwise -> zero 64-bit div,
 * 100% coalesced 128-B/256-B bursts straight into L2 cache! */
template <int32_t kSubSz>
__global__ void ad_im2col_3x3_nhwc_f16_vec8_kernel(
    const __half* __restrict__ x, int32_t Ci, int32_t H, int32_t W,
    int32_t p0, int32_t n_pix, __half* __restrict__ col)
{
    constexpr int32_t kPixPerCta = 128 / kSubSz;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t sub_id = tid / kSubSz;
    const int32_t sub_lane = tid & (kSubSz - 1);
    const int32_t lp = static_cast<int32_t>(blockIdx.x) * kPixPerCta + sub_id;
    if (lp >= n_pix) return;

    const int32_t ci8 = Ci >> 3;
    const int32_t gp = p0 + lp;
    const int32_t py0 = gp / W;
    const int32_t px0 = gp - py0 * W;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    uint4* dst_base = reinterpret_cast<uint4*>(col) + static_cast<int64_t>(lp) * (ci8 * 9);
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    #pragma unroll
    for (int32_t ky = -1; ky <= 1; ++ky) {
        const int32_t py = py0 + ky;
        const bool y_ok = (py >= 0 && py < H);
        const int64_t row_off = static_cast<int64_t>(py) * W;
        #pragma unroll
        for (int32_t kx = -1; kx <= 1; ++kx) {
            const int32_t px = px0 + kx;
            const int32_t tap = (ky + 1) * 3 + (kx + 1);
            uint4* dst = dst_base + static_cast<int64_t>(tap) * ci8;
            if (y_ok && px >= 0 && px < W) {
                const uint4* src = x4 + (row_off + px) * ci8;
                for (int32_t cv = sub_lane; cv < ci8; cv += kSubSz) {
                    dst[cv] = __ldg(src + cv);
                }
            } else {
                for (int32_t cv = sub_lane; cv < ci8; cv += kSubSz) {
                    dst[cv] = zero4;
                }
            }
        }
    }
}

/* Scalar fallback for non-multiple-of-8 Ci. */
__global__ void ad_im2col_3x3_nhwc_f16_scalar_kernel(
    const __half* __restrict__ x, int32_t Ci, int32_t H, int32_t W,
    int32_t p0, int32_t n_pix, __half* __restrict__ col)
{
    const int32_t K = Ci * 9;
    const int64_t total = static_cast<int64_t>(n_pix) * K;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        const int32_t lp = static_cast<int32_t>(idx / K);
        const int32_t rem = static_cast<int32_t>(idx - static_cast<int64_t>(lp) * K);
        const int32_t tap = rem / Ci;
        const int32_t c   = rem - tap * Ci;
        const int32_t ky  = tap / 3 - 1;
        const int32_t kx  = tap % 3 - 1;
        const int32_t gp  = p0 + lp;
        const int32_t py  = gp / W + ky;
        const int32_t px  = gp % W + kx;
        col[idx] = (py >= 0 && py < H && px >= 0 && px < W)
                       ? __ldg(&x[(static_cast<int64_t>(py) * W + px) * Ci + c])
                       : __float2half_rn(0.0f);
    }
}

/* Add scaled FP32 bias[Co] in-place to NHWC FP16 [n_pix, Co] (called only when bias != nullptr). */
__global__ void ad_add_bias_nhwc_f16_kernel(
    __half* __restrict__ y, const float* __restrict__ bias,
    int32_t Co, int32_t n_pix, float scale)
{
    const int64_t total = static_cast<int64_t>(n_pix) * Co;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        const int32_t c = static_cast<int32_t>(idx % Co);
        const float v = __half2float(y[idx]) + __ldg(&bias[c]) * scale;
        y[idx] = __float2half_rn(ad_clamp_f16(v));
    }
}

/* Extract unpadded columns [0..Co) from padded FP32 GEMM output [n_pix, Co_pad] + bias -> dst_f32. */
__global__ void ad_extract_score_col0_f32_kernel(
    const float* __restrict__ gemm_f32, const float* __restrict__ bias,
    float* __restrict__ dst_f32, int32_t co_pad, int32_t n_pix)
{
    const float bv = bias ? __ldg(&bias[0]) : 0.0f;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n_pix; i += stride) {
        dst_f32[i] = gemm_f32[i * co_pad] + bv;
    }
}

/* Extract unpadded NHWC FP16 [n_pix, Co] from padded [n_pix, Co_pad] (+ optional bias & accumulate). */
__global__ void ad_extract_nhwc_f16_kernel(
    const __half* __restrict__ src_pad, const float* __restrict__ bias,
    __half* __restrict__ dst, int32_t Co, int32_t co_pad, int32_t n_pix,
    float scale, int32_t accumulate)
{
    const int64_t total = static_cast<int64_t>(n_pix) * Co;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        const int32_t lp = static_cast<int32_t>(idx / Co);
        const int32_t c  = static_cast<int32_t>(idx - static_cast<int64_t>(lp) * Co);
        float v = __half2float(src_pad[static_cast<int64_t>(lp) * co_pad + c]);
        if (bias) v += __ldg(&bias[c]) * scale;
        if (accumulate) v += __half2float(dst[idx]);
        dst[idx] = __float2half_rn(ad_clamp_f16(v));
    }
}

/* Exact nearest-exact 2x spatial upsample in NHWC FP16 (vectorized uint4 when C % 8 == 0!). */
__global__ void ad_upsample_nearest2x_nhwc_f16_vec8_kernel(
    const __half* __restrict__ src, __half* __restrict__ dst,
    int32_t C, int32_t sh, int32_t sw, int32_t dh, int32_t dw)
{
    const int32_t c8 = C >> 3;
    const int64_t dhw = static_cast<int64_t>(dh) * dw;
    const int64_t total8 = dhw * c8;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total8; idx += stride) {
        const int32_t dp = static_cast<int32_t>(idx / c8);
        const int32_t cv = static_cast<int32_t>(idx - static_cast<int64_t>(dp) * c8);
        const int32_t dy = dp / dw;
        const int32_t dx = dp - dy * dw;
        const int32_t sy = min(sh - 1, (dy * sh) / dh);
        const int32_t sx = min(sw - 1, (dx * sw) / dw);
        d4[idx] = __ldg(&s4[(static_cast<int64_t>(sy) * sw + sx) * c8 + cv]);
    }
}

__global__ void ad_upsample_nearest2x_nhwc_f16_scalar_kernel(
    const __half* __restrict__ src, __half* __restrict__ dst,
    int32_t C, int32_t sh, int32_t sw, int32_t dh, int32_t dw)
{
    const int64_t dhw = static_cast<int64_t>(dh) * dw;
    const int64_t total = dhw * C;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        const int32_t dp = static_cast<int32_t>(idx / C);
        const int32_t c  = static_cast<int32_t>(idx - static_cast<int64_t>(dp) * C);
        const int32_t dy = dp / dw;
        const int32_t dx = dp - dy * dw;
        const int32_t sy = min(sh - 1, (dy * sh) / dh);
        const int32_t sx = min(sw - 1, (dx * sw) / dw);
        dst[idx] = __ldg(&src[(static_cast<int64_t>(sy) * sw + sx) * C + c]);
    }
}

/* Tiled SMEM coalesced NHWC FP16 online-softmax multi-head cross-attention (head_dim == 32).
 * 4 warps = 128 threads/CTA, 1 warp per query token, 32-key SMEM tiles (4 KB SMEM).
 * Zero divergent barriers; FP32 online-softmax accumulation with exp2f! */
__global__ void ad_cross_attn_d32_nhwc_f16_kernel(
    const __half* __restrict__ q_nhwc, /* [N, heads*32] */
    const __half* __restrict__ k_nhwc, /* [N, heads*32] */
    const __half* __restrict__ v_nhwc, /* [N, heads*32] */
    __half* __restrict__ o_nhwc,       /* [N, heads*32] */
    int32_t N, int32_t heads)
{
    __shared__ __half s_k[32][32];
    __shared__ __half s_v[32][32];
    const int32_t tid  = static_cast<int32_t>(threadIdx.x); /* 0..127 */
    const int32_t warp = tid >> 5;                          /* 0..3 */
    const int32_t d    = tid & 31;                          /* 0..31 */
    const int32_t h    = static_cast<int32_t>(blockIdx.y);
    const int32_t qi   = static_cast<int32_t>(blockIdx.x) * 4 + warp;
    const int32_t C    = heads * 32;
    const int32_t c_off = h * 32 + d;
    const float scale_log2 = 0.17677669529663687f * 1.4426950408889634f; /* log2(e) / sqrt(32) */

    const float qv = (qi < N) ? __half2float(__ldg(&q_nhwc[static_cast<int64_t>(qi) * C + c_off])) : 0.0f;
    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o_acc = 0.0f;

    for (int32_t k0 = 0; k0 < N; k0 += 32) {
        const int32_t n_live = min(32, N - k0);
        #pragma unroll
        for (int32_t r = warp; r < 32; r += 4) {
            const int32_t ki = k0 + r;
            if (ki < N) {
                const int64_t off = static_cast<int64_t>(ki) * C + c_off;
                s_k[r][d] = __ldg(&k_nhwc[off]);
                s_v[r][d] = __ldg(&v_nhwc[off]);
            }
        }
        __syncthreads();

        for (int32_t j = 0; j < n_live; ++j) {
            const float kv = __half2float(s_k[j][d]);
            const float dot = ad_warp_sum(qv * kv) * scale_log2;
            const float m_new = (l_sum > 0.0f) ? fmaxf(m_max, dot) : dot;
            const float a = (l_sum > 0.0f && isfinite(m_max) && isfinite(m_new)) ? exp2f(m_max - m_new) : 0.0f;
            const float p = (isfinite(dot) && isfinite(m_new)) ? exp2f(dot - m_new) : 0.0f;
            o_acc = fmaf(o_acc, a, p * __half2float(s_v[j][d]));
            l_sum = fmaf(l_sum, a, p);
            m_max = m_new;
        }
        __syncthreads();
    }

    if (qi < N) {
        const float ov = (l_sum > 0.0f && isfinite(l_sum)) ? (o_acc / l_sum) : 0.0f;
        o_nhwc[static_cast<int64_t>(qi) * C + c_off] = __float2half_rn(ad_clamp_f16(ov));
    }
}

/* Generic NHWC FP16 cross-attention fallback for arbitrary head_dim != 32 (1 warp per query). */
__global__ void ad_cross_attn_generic_nhwc_f16_kernel(
    const __half* __restrict__ q_nhwc,
    const __half* __restrict__ k_nhwc,
    const __half* __restrict__ v_nhwc,
    __half* __restrict__ o_nhwc,
    int32_t N, int32_t heads, int32_t head_dim)
{
    const int32_t qi = static_cast<int32_t>(blockIdx.x);
    const int32_t h  = static_cast<int32_t>(blockIdx.y);
    const int32_t lane = static_cast<int32_t>(threadIdx.x);
    if (qi >= N || h >= heads) return;
    const int32_t C = heads * head_dim;
    const int32_t c0 = h * head_dim;
    const float scale = rsqrtf(static_cast<float>(head_dim));
    const __half* qp = q_nhwc + static_cast<int64_t>(qi) * C + c0;

    float m_max = -INFINITY;
    for (int32_t ki = 0; ki < N; ++ki) {
        const __half* kp = k_nhwc + static_cast<int64_t>(ki) * C + c0;
        float acc = 0.0f;
        for (int32_t d = lane; d < head_dim; d += 32) {
            acc = fmaf(__half2float(__ldg(qp + d)), __half2float(__ldg(kp + d)), acc);
        }
        m_max = fmaxf(m_max, ad_warp_sum(acc) * scale);
    }
    __half* op = o_nhwc + static_cast<int64_t>(qi) * C + c0;
    for (int32_t d0 = 0; d0 < head_dim; d0 += 32) {
        const int32_t d = d0 + lane;
        const bool active_d = (d < head_dim);
        float l_sum = 0.0f, o_acc = 0.0f;
        for (int32_t ki = 0; ki < N; ++ki) {
            const __half* kp = k_nhwc + static_cast<int64_t>(ki) * C + c0;
            float acc = 0.0f;
            for (int32_t dd = lane; dd < head_dim; dd += 32) {
                acc = fmaf(__half2float(__ldg(qp + dd)), __half2float(__ldg(kp + dd)), acc);
            }
            const float dot = ad_warp_sum(acc) * scale;
            const float p = (isfinite(dot) && isfinite(m_max)) ? __expf(dot - m_max) : 0.0f;
            l_sum += p;
            if (active_d) {
                o_acc = fmaf(p, __half2float(__ldg(&v_nhwc[static_cast<int64_t>(ki) * C + c0 + d])), o_acc);
            }
        }
        if (active_d) {
            const float ov = (l_sum > 0.0f && isfinite(l_sum)) ? (o_acc / l_sum) : 0.0f;
            op[d] = __float2half_rn(ad_clamp_f16(ov));
        }
    }
}

/* Transpose helpers for tiled cuBLASLt FP16 Tensor Core cross-attention:
 * [N, H*d] -> [H, N, d] (for Q, K), [N, H*d] -> [H, d, N] (for V), [H, N, d] -> [N, H*d] (for O). */
__global__ void ad_nhwc_to_hnd_f16_kernel(
    const __half* __restrict__ src, __half* __restrict__ dst,
    int32_t N, int32_t H, int32_t D)
{
    const int64_t tot = static_cast<int64_t>(N) * H * D;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int32_t C = H * D;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < tot; i += stride) {
        const int32_t n = static_cast<int32_t>(i / C);
        const int32_t rem = static_cast<int32_t>(i - static_cast<int64_t>(n) * C);
        const int32_t h = rem / D;
        const int32_t d = rem - h * D;
        dst[(static_cast<int64_t>(h) * N + n) * D + d] = __ldg(&src[i]);
    }
}

__global__ void ad_nhwc_to_hdn_f16_kernel(
    const __half* __restrict__ src, __half* __restrict__ dst,
    int32_t N, int32_t H, int32_t D)
{
    const int64_t tot = static_cast<int64_t>(N) * H * D;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int32_t C = H * D;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < tot; i += stride) {
        const int32_t n = static_cast<int32_t>(i / C);
        const int32_t rem = static_cast<int32_t>(i - static_cast<int64_t>(n) * C);
        const int32_t h = rem / D;
        const int32_t d = rem - h * D;
        dst[(static_cast<int64_t>(h) * D + d) * N + n] = __ldg(&src[i]);
    }
}

__global__ void ad_hnd_to_nhwc_f16_kernel(
    const __half* __restrict__ src, __half* __restrict__ dst,
    int32_t N, int32_t H, int32_t D)
{
    const int64_t tot = static_cast<int64_t>(N) * H * D;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int32_t C = H * D;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < tot; i += stride) {
        const int32_t n = static_cast<int32_t>(i / C);
        const int32_t rem = static_cast<int32_t>(i - static_cast<int64_t>(n) * C);
        const int32_t h = rem / D;
        const int32_t d = rem - h * D;
        dst[i] = __ldg(&src[(static_cast<int64_t>(h) * N + n) * D + d]);
    }
}

/* Exact FP32 row softmax [rows, cols] -> FP16 [rows, cols] (1 CTA of 256 threads per row). */
__global__ void ad_row_softmax_f32_to_f16_kernel(
    const float* __restrict__ scores_f32, __half* __restrict__ probs_f16,
    int32_t rows, int32_t cols)
{
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= rows) return;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const float* srow = scores_f32 + static_cast<int64_t>(r) * cols;
    __half* prow = probs_f16 + static_cast<int64_t>(r) * cols;

    float local_max = -INFINITY;
    for (int32_t c = tid; c < cols; c += 256) {
        const float v = __ldg(&srow[c]);
        if (isfinite(v)) local_max = fmaxf(local_max, v);
    }
    local_max = ad_warp_max(local_max);
    __shared__ float s_buf[8];
    if (lane == 0) s_buf[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? s_buf[lane] : -INFINITY;
        m = ad_warp_max(m);
        if (lane == 0) s_buf[0] = m;
    }
    __syncthreads();
    const float rmax = s_buf[0];

    constexpr float kLog2E = 1.44269504088896340736f;
    float local_sum = 0.0f;
    if (isfinite(rmax)) {
        for (int32_t c = tid; c < cols; c += 256) {
            const float v = __ldg(&srow[c]);
            const float p = isfinite(v) ? exp2f((v - rmax) * kLog2E) : 0.0f;
            local_sum += p;
        }
    }
    local_sum = ad_warp_sum(local_sum);
    /* FD-W29f WAR-race fix: the sum reduction lives in its OWN disjoint
     * slots s_sum[0..7] so Warp 0 never clobbers s_buf[0] (the max
     * broadcast) while Warps 1..7 are still reading rmax = s_buf[0].
     * Zero extra barriers. */
    __shared__ float s_sum[8];
    if (lane == 0) s_sum[warp] = local_sum;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? s_sum[lane] : 0.0f;
        s = ad_warp_sum(s);
        if (lane == 0) s_sum[0] = (s > 0.0f && isfinite(s)) ? (1.0f / s) : 0.0f;
    }
    __syncthreads();
    const float inv_sum = s_sum[0];

    for (int32_t c = tid; c < cols; c += 256) {
        const float v = __ldg(&srow[c]);
        const float p = (inv_sum > 0.0f && isfinite(v)) ? (exp2f((v - rmax) * kLog2E) * inv_sum) : 0.0f;
        prow[c] = __float2half_rn(p);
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

/* ============================================================================
 * Part 2: Germer et al. 2020 Fast Multi-Level Foreground Estimation (MLFE)
 * ============================================================================ */

/* Ingest straight FP16 RGBA [H,W,4] -> packed half4 uint2 {Ir, Ig, Ib, alpha} in linear (or raw) light. */
__global__ void ad_mlfe_ingest_kernel(
    const uint16_t* __restrict__ in_rgba,
    uint2* __restrict__ dst_I,
    int64_t n_px, int32_t in_is_srgb)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_px; i += stride) {
        const int64_t o = i * 4LL;
        /* FD-W30f: single LDG.64 fast path when the caller buffer is 8-byte aligned (the public
         * API only guarantees 2-byte alignment, so guard with a 4x uint16_t fallback). */
        uint16_t q0, q1, q2, q3;
        if ((((uintptr_t)in_rgba & 7u) == 0u)) {
            const uint2 raw = reinterpret_cast<const uint2*>(in_rgba)[i];
            q0 = static_cast<uint16_t>(raw.x & 0xFFFFu);
            q1 = static_cast<uint16_t>(raw.x >> 16);
            q2 = static_cast<uint16_t>(raw.y & 0xFFFFu);
            q3 = static_cast<uint16_t>(raw.y >> 16);
        } else {
            q0 = in_rgba[o + 0]; q1 = in_rgba[o + 1]; q2 = in_rgba[o + 2]; q3 = in_rgba[o + 3];
        }
        float r = ad_clamp01(ad_load_f16_u(q0));
        float g = ad_clamp01(ad_load_f16_u(q1));
        float b = ad_clamp01(ad_load_f16_u(q2));
        float a = ad_clamp01(ad_load_f16_u(q3));
        if (in_is_srgb) {
            r = ad_srgb_to_linear(r);
            g = ad_srgb_to_linear(g);
            b = ad_srgb_to_linear(b);
        }
        dst_I[i] = ad_pack_h4(r, g, b, a);
    }
}

/* 2x2 box downsample for I={r,g,b,a} pyramid (exact odd-edge normalization).
 * When kOverhang=true (legacy defringe only), avoids diluting valid pixels with pure-zero overhang. */
template <bool kOverhang>
__global__ void ad_mlfe_ds2_I_kernel(
    const uint2* __restrict__ src, uint2* __restrict__ dst,
    int32_t sw, int32_t sh, int32_t dw, int32_t dh, float solid_thresh)
{
    const int32_t dx = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t dy = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (dx >= dw || dy >= dh) return;
    const int32_t x0 = dx * 2, y0 = dy * 2;
    float sr = 0.f, sg = 0.f, sb = 0.f, sa = 0.f, cnt = 0.f;
    float fr = 0.f, fg = 0.f, fb = 0.f, fa = 0.f, fcnt = 0.f;
    #pragma unroll
    for (int32_t oy = 0; oy < 2; ++oy) {
        const int32_t sy = y0 + oy;
        if (sy >= sh) break;
        const int64_t row = static_cast<int64_t>(sy) * sw;
        #pragma unroll
        for (int32_t ox = 0; ox < 2; ++ox) {
            const int32_t sx = x0 + ox;
            if (sx >= sw) break;
            const float4 v = ad_unpack_h4(__ldg(&src[row + sx]));
            sr += v.x; sg += v.y; sb += v.z; sa += v.w; cnt += 1.f;
            if constexpr (kOverhang) {
                const bool is_ov = (v.w > 1e-4f) && (v.w < solid_thresh) &&
                                   (fmaxf(v.x, fmaxf(v.y, v.z)) <= 1e-6f);
                if (!is_ov) { fr += v.x; fg += v.y; fb += v.z; fa += v.w; fcnt += 1.f; }
            }
        }
    }
    if constexpr (kOverhang) {
        if (fcnt > 0.f) {
            const float inv = 1.f / fcnt;
            dst[static_cast<int64_t>(dy) * dw + dx] = ad_pack_h4(fr * inv, fg * inv, fb * inv, fa * inv);
            return;
        }
    } else {
        (void)solid_thresh;
    }
    const float inv = (cnt > 0.f) ? (1.f / cnt) : 0.f;
    dst[static_cast<int64_t>(dy) * dw + dx] = ad_pack_h4(sr * inv, sg * inv, sb * inv, sa * inv);
}

static __device__ __forceinline__ float4 ad_sample_bilinear_h4(
    const uint2* __restrict__ p, int32_t W, int32_t H, float fx, float fy)
{
    fx = fminf(fmaxf(fx, 0.0f), static_cast<float>(W - 1));
    fy = fminf(fmaxf(fy, 0.0f), static_cast<float>(H - 1));
    const int32_t x0 = static_cast<int32_t>(floorf(fx));
    const int32_t y0 = static_cast<int32_t>(floorf(fy));
    const int32_t x1 = min(x0 + 1, W - 1);
    const int32_t y1 = min(y0 + 1, H - 1);
    const float tx = fx - static_cast<float>(x0);
    const float ty = fy - static_cast<float>(y0);
    const float4 a = ad_unpack_h4(__ldg(&p[static_cast<int64_t>(y0) * W + x0]));
    const float4 b = ad_unpack_h4(__ldg(&p[static_cast<int64_t>(y0) * W + x1]));
    const float4 c = ad_unpack_h4(__ldg(&p[static_cast<int64_t>(y1) * W + x0]));
    const float4 d = ad_unpack_h4(__ldg(&p[static_cast<int64_t>(y1) * W + x1]));
    auto bl = [&](float va, float vb, float vc, float vd) {
        const float top = fmaf(tx, vb - va, va);
        const float bot = fmaf(tx, vd - vc, vc);
        return fmaf(ty, bot - top, top);
    };
    return make_float4(bl(a.x, b.x, c.x, d.x), bl(a.y, b.y, c.y, d.y),
                       bl(a.z, b.z, c.z, d.z), 0.0f);
}

/* Bilinear upsample (F_prev, B_prev) [pw, ph] -> (F_cur, B_cur) [dw, dh]. */
__global__ void ad_mlfe_upsample_fb_kernel(
    const uint2* __restrict__ F_prev, const uint2* __restrict__ B_prev,
    uint2* __restrict__ F_cur, uint2* __restrict__ B_cur,
    int32_t pw, int32_t ph, int32_t dw, int32_t dh)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (x >= dw || y >= dh) return;
    const float fx = (static_cast<float>(x) + 0.5f) * 0.5f - 0.5f;
    const float fy = (static_cast<float>(y) + 0.5f) * 0.5f - 0.5f;
    const float4 fv = ad_sample_bilinear_h4(F_prev, pw, ph, fx, fy);
    const float4 bv = ad_sample_bilinear_h4(B_prev, pw, ph, fx, fy);
    const int64_t di = static_cast<int64_t>(y) * dw + x;
    F_cur[di] = ad_pack_h4(fv.x, fv.y, fv.z, 0.0f);
    B_cur[di] = ad_pack_h4(bv.x, bv.y, bv.z, 0.0f);
}

/* Cancellation-free closed-form Germer 2020 2x2 variational update (identical to Eq. 9!). */
template <bool kOverhang>
static __device__ __forceinline__ void ad_mlfe_solve_pixel(
    float Ir, float Ig, float Ib, float a,
    float s, float sFr, float sFg, float sFb, float sBr, float sBg, float sBb,
    float curFr, float curFg, float curFb, float curBr, float curBg, float curBb,
    float solid_thresh, float omega,
    float& outFr, float& outFg, float& outFb, float& outBr, float& outBg, float& outBb)
{
    float nFr, nFg, nFb, nBr, nBg, nBb;
    if (s <= 0.0f) {
        nFr = Ir; nFg = Ig; nFb = Ib;
        nBr = Ir; nBg = Ig; nBb = Ib;
    } else {
        const float inv_s = 1.0f / s;
        const float fbr = sFr * inv_s, fbg = sFg * inv_s, fbb = sFb * inv_s;
        const float bbr = sBr * inv_s, bbg = sBg * inv_s, bbb = sBb * inv_s;
        if constexpr (kOverhang) {
            if (a > 1e-4f && a < solid_thresh && fmaxf(Ir, fmaxf(Ig, Ib)) <= 1e-6f) {
                nFr = fbr; nFg = fbg; nFb = fbb;
                nBr = bbr; nBg = bbg; nBb = bbb;
            } else {
                const float om = 1.0f - a;
                /* denom = a^2 + (1-a)^2 + s >= 0.5 ALWAYS -> zero catastrophic cancellation! */
                const float inv_den = 1.0f / (fmaf(a, a, fmaf(om, om, s)));
                const float rr = (Ir - fmaf(a, fbr, om * bbr)) * inv_den;
                const float rg = (Ig - fmaf(a, fbg, om * bbg)) * inv_den;
                const float rb = (Ib - fmaf(a, fbb, om * bbb)) * inv_den;
                nFr = ad_clamp01(fmaf(a, rr, fbr));
                nFg = ad_clamp01(fmaf(a, rg, fbg));
                nFb = ad_clamp01(fmaf(a, rb, fbb));
                nBr = ad_clamp01(fmaf(om, rr, bbr));
                nBg = ad_clamp01(fmaf(om, rg, bbg));
                nBb = ad_clamp01(fmaf(om, rb, bbb));
            }
        } else {
            (void)solid_thresh;
            const float om = 1.0f - a;
            const float inv_den = 1.0f / (fmaf(a, a, fmaf(om, om, s)));
            const float rr = (Ir - fmaf(a, fbr, om * bbr)) * inv_den;
            const float rg = (Ig - fmaf(a, fbg, om * bbg)) * inv_den;
            const float rb = (Ib - fmaf(a, fbb, om * bbb)) * inv_den;
            nFr = ad_clamp01(fmaf(a, rr, fbr));
            nFg = ad_clamp01(fmaf(a, rg, fbg));
            nFb = ad_clamp01(fmaf(a, rb, fbb));
            nBr = ad_clamp01(fmaf(om, rr, bbr));
            nBg = ad_clamp01(fmaf(om, rg, bbg));
            nBb = ad_clamp01(fmaf(om, rb, bbb));
        }
    }
    if (omega != 1.0f) {
        outFr = ad_clamp01(fmaf(omega, nFr - curFr, curFr));
        outFg = ad_clamp01(fmaf(omega, nFg - curFg, curFg));
        outFb = ad_clamp01(fmaf(omega, nFb - curFb, curFb));
        outBr = ad_clamp01(fmaf(omega, nBr - curBr, curBr));
        outBg = ad_clamp01(fmaf(omega, nBg - curBg, curBg));
        outBb = ad_clamp01(fmaf(omega, nBb - curBb, curBb));
    } else {
        outFr = nFr; outFg = nFg; outFb = nFb;
        outBr = nBr; outBg = nBg; outBb = nBb;
    }
}

/* Single-CTA persistent FP32 SMEM solver for coarse pyramid levels (w <= 32 && h <= 32).
 * Runs bilinear upsample (when has_prev != 0) + ALL n_iters red-black sweeps in 1 launch (32 KB SMEM)! */
template <bool kOverhang>
__global__ void ad_mlfe_small_smem_kernel(
    const uint2* __restrict__ I_cur,
    const uint2* __restrict__ F_prev,
    const uint2* __restrict__ B_prev,
    uint2* __restrict__ F_out,
    uint2* __restrict__ B_out,
    int32_t pw, int32_t ph, int32_t w, int32_t h, int32_t has_prev,
    int32_t n_iters, float reg_eps, float grad_w, float solid_thresh, float omega)
{
    __shared__ uint2 s_I[1024];  /*  8 KB */
    __shared__ float s_Fr[1024]; /*  4 KB */
    __shared__ float s_Fg[1024]; /*  4 KB */
    __shared__ float s_Fb[1024]; /*  4 KB */
    __shared__ float s_Br[1024]; /*  4 KB */
    __shared__ float s_Bg[1024]; /*  4 KB */
    __shared__ float s_Bb[1024]; /*  4 KB -> 32 KB total */

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t n = w * h;
    for (int32_t i = tid; i < n; i += static_cast<int32_t>(blockDim.x)) {
        const uint2 iv = __ldg(&I_cur[i]);
        s_I[i] = iv;
        if (has_prev) {
            const int32_t y = i / w;
            const int32_t x = i - y * w;
            const float fx = (static_cast<float>(x) + 0.5f) * 0.5f - 0.5f;
            const float fy = (static_cast<float>(y) + 0.5f) * 0.5f - 0.5f;
            const float4 fv = ad_sample_bilinear_h4(F_prev, pw, ph, fx, fy);
            const float4 bv = ad_sample_bilinear_h4(B_prev, pw, ph, fx, fy);
            s_Fr[i] = fv.x; s_Fg[i] = fv.y; s_Fb[i] = fv.z;
            s_Br[i] = bv.x; s_Bg[i] = bv.y; s_Bb[i] = bv.z;
        } else {
            const float4 f = ad_unpack_h4(iv);
            s_Fr[i] = f.x; s_Fg[i] = f.y; s_Fb[i] = f.z;
            s_Br[i] = f.x; s_Bg[i] = f.y; s_Bb[i] = f.z;
        }
    }
    __syncthreads();

    for (int32_t it = 0; it < n_iters; ++it) {
        #pragma unroll
        for (int32_t par = 0; par < 2; ++par) {
            for (int32_t i = tid; i < n; i += static_cast<int32_t>(blockDim.x)) {
                const int32_t y = i / w;
                const int32_t x = i - y * w;
                if (((x + y) & 1) != par) continue;
                const float4 iv = ad_unpack_h4(s_I[i]);
                const float a = iv.w;
                float s = 0.f, sFr = 0.f, sFg = 0.f, sFb = 0.f, sBr = 0.f, sBg = 0.f, sBb = 0.f;
                auto add_nb = [&](int32_t ni) {
                    const float an = ad_unpack_h4(s_I[ni]).w;
                    const float da = fmaf(grad_w, fabsf(a - an), reg_eps);
                    s += da;
                    sFr = fmaf(da, s_Fr[ni], sFr);
                    sFg = fmaf(da, s_Fg[ni], sFg);
                    sFb = fmaf(da, s_Fb[ni], sFb);
                    sBr = fmaf(da, s_Br[ni], sBr);
                    sBg = fmaf(da, s_Bg[ni], sBg);
                    sBb = fmaf(da, s_Bb[ni], sBb);
                };
                if (x > 0)     add_nb(i - 1);
                if (x + 1 < w) add_nb(i + 1);
                if (y > 0)     add_nb(i - w);
                if (y + 1 < h) add_nb(i + w);
                float oFr, oFg, oFb, oBr, oBg, oBb;
                ad_mlfe_solve_pixel<kOverhang>(
                    iv.x, iv.y, iv.z, a,
                    s, sFr, sFg, sFb, sBr, sBg, sBb,
                    s_Fr[i], s_Fg[i], s_Fb[i], s_Br[i], s_Bg[i], s_Bb[i],
                    solid_thresh, omega, oFr, oFg, oFb, oBr, oBg, oBb);
                s_Fr[i] = oFr; s_Fg[i] = oFg; s_Fb[i] = oFb;
                s_Br[i] = oBr; s_Bg[i] = oBg; s_Bb[i] = oBb;
            }
            __syncthreads();
        }
    }

    for (int32_t i = tid; i < n; i += static_cast<int32_t>(blockDim.x)) {
        F_out[i] = ad_pack_h4(s_Fr[i], s_Fg[i], s_Fb[i], 0.0f);
        B_out[i] = ad_pack_h4(s_Br[i], s_Bg[i], s_Bb[i], 0.0f);
    }
}

/* Full-occupancy in-place Red-Black Gauss-Seidel step (stride-2 x => zero idle checkerboard threads!).
 * Strictly reads opposite-parity neighbors and writes same-parity pixels -> zero race hazards. */
template <int32_t kParity, bool kOverhang>
__global__ void ad_mlfe_rb_step_kernel(
    const uint2* __restrict__ I_cur,
    uint2* F_cur,
    uint2* B_cur,
    int32_t w, int32_t h,
    float reg_eps, float grad_w, float solid_thresh, float omega)
{
    const int32_t gx = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t y  = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (y >= h) return;
    const int32_t x = gx * 2 + ((y ^ kParity) & 1);
    if (x >= w) return;
    const int64_t i = static_cast<int64_t>(y) * w + x;
    const float4 iv = ad_unpack_h4(__ldg(&I_cur[i]));
    const float a = iv.w;

    float s = 0.f, sFr = 0.f, sFg = 0.f, sFb = 0.f, sBr = 0.f, sBg = 0.f, sBb = 0.f;
    auto add_nb = [&](int64_t ni) {
        const float an = ad_unpack_h4(__ldg(&I_cur[ni])).w;
        const float da = fmaf(grad_w, fabsf(a - an), reg_eps);
        const float4 fn = ad_unpack_h4(F_cur[ni]);
        const float4 bn = ad_unpack_h4(B_cur[ni]);
        s += da;
        sFr = fmaf(da, fn.x, sFr);
        sFg = fmaf(da, fn.y, sFg);
        sFb = fmaf(da, fn.z, sFb);
        sBr = fmaf(da, bn.x, sBr);
        sBg = fmaf(da, bn.y, sBg);
        sBb = fmaf(da, bn.z, sBb);
    };
    if (x > 0)     add_nb(i - 1);
    if (x + 1 < w) add_nb(i + 1);
    if (y > 0)     add_nb(i - w);
    if (y + 1 < h) add_nb(i + w);

    float cFr = 0.f, cFg = 0.f, cFb = 0.f, cBr = 0.f, cBg = 0.f, cBb = 0.f;
    if (omega != 1.0f) {
        const float4 cf = ad_unpack_h4(F_cur[i]);
        const float4 cb = ad_unpack_h4(B_cur[i]);
        cFr = cf.x; cFg = cf.y; cFb = cf.z;
        cBr = cb.x; cBg = cb.y; cBb = cb.z;
    }
    float oFr, oFg, oFb, oBr, oBg, oBb;
    ad_mlfe_solve_pixel<kOverhang>(
        iv.x, iv.y, iv.z, a,
        s, sFr, sFg, sFb, sBr, sBg, sBb,
        cFr, cFg, cFb, cBr, cBg, cBb,
        solid_thresh, omega, oFr, oFg, oFb, oBr, oBg, oBb);
    F_cur[i] = ad_pack_h4(oFr, oFg, oFb, 0.0f);
    B_cur[i] = ad_pack_h4(oBr, oBg, oBb, 0.0f);
}

/* Finalize MLFE output: 0-ULP lossless solid interior (alpha >= solid_thresh) & 0-ULP alpha!
 * Safe when orig_rgba == out_rgba (in-place pointwise). */
__global__ void ad_mlfe_finalize_kernel(
    const uint16_t* orig_rgba,
    const uint2* __restrict__ F_lin,
    const uint2* __restrict__ B_lin,
    uint16_t* out_rgba,
    uint16_t* __restrict__ out_bg_rgb,
    int64_t n_px, float solid_thresh, int32_t out_is_srgb)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_px; i += stride) {
        const int64_t o4 = i * 4LL;
        /* FD-W30f: single LDG.64 fast path when the caller buffer is 8-byte aligned (the public
         * API only guarantees 2-byte alignment, so guard with a 4x uint16_t fallback). */
        uint16_t u0, u1, u2, ua;
        if ((((uintptr_t)orig_rgba & 7u) == 0u)) {
            const uint2 raw = reinterpret_cast<const uint2*>(orig_rgba)[i];
            u0 = static_cast<uint16_t>(raw.x & 0xFFFFu);
            u1 = static_cast<uint16_t>(raw.x >> 16);
            u2 = static_cast<uint16_t>(raw.y & 0xFFFFu);
            ua = static_cast<uint16_t>(raw.y >> 16);
        } else {
            u0 = orig_rgba[o4 + 0]; u1 = orig_rgba[o4 + 1]; u2 = orig_rgba[o4 + 2]; ua = orig_rgba[o4 + 3];
        }
        __half ha; memcpy(&ha, &ua, 2);
        const float a = ad_clamp01(__half2float(ha));

        if (a >= solid_thresh) {
            out_rgba[o4 + 0] = u0;
            out_rgba[o4 + 1] = u1;
            out_rgba[o4 + 2] = u2;
            out_rgba[o4 + 3] = ua;
        } else {
            const float4 fv = ad_unpack_h4(__ldg(&F_lin[i]));
            float r = ad_clamp01(fv.x), g = ad_clamp01(fv.y), b = ad_clamp01(fv.z);
            if (out_is_srgb) {
                r = ad_linear_to_srgb(r);
                g = ad_linear_to_srgb(g);
                b = ad_linear_to_srgb(b);
            }
            out_rgba[o4 + 0] = ad_store_f16(r);
            out_rgba[o4 + 1] = ad_store_f16(g);
            out_rgba[o4 + 2] = ad_store_f16(b);
            out_rgba[o4 + 3] = ua;
        }

        if (out_bg_rgb != nullptr) {
            const int64_t o3 = i * 3LL;
            if (a <= 1e-4f) {
                out_bg_rgb[o3 + 0] = u0;
                out_bg_rgb[o3 + 1] = u1;
                out_bg_rgb[o3 + 2] = u2;
            } else {
                const float4 bv = ad_unpack_h4(__ldg(&B_lin[i]));
                float r = ad_clamp01(bv.x), g = ad_clamp01(bv.y), b = ad_clamp01(bv.z);
                if (out_is_srgb) {
                    r = ad_linear_to_srgb(r);
                    g = ad_linear_to_srgb(g);
                    b = ad_linear_to_srgb(b);
                }
                out_bg_rgb[o3 + 0] = ad_store_f16(r);
                out_bg_rgb[o3 + 1] = ad_store_f16(g);
                out_bg_rgb[o3 + 2] = ad_store_f16(b);
            }
        }
    }
}


/* ============================================================================
 * Part 3: Exact Color Guided Filter (He et al. 2013, 3x3 RGB covariance)
 * ============================================================================ */

static __device__ __forceinline__ float ad_gf_load_ch(
    const uint16_t* __restrict__ guide, int32_t gch, int64_t px, int32_t ch, int32_t is_srgb)
{
    float v = ad_clamp01(ad_load_f16(guide + px * gch + ch));
    return is_srgb ? ad_srgb_to_linear(v) : v;
}

/* 100%-coalesced pure-FP32 TwoSum prefix-sum horizontal box filter (r <= 64, zero FP64!).
 * 256 threads load [x0 - 64, x0 + 191] coalesced, scan in ~48-bit Df32, output [x0, x0 + 127].
 * Mode: 0 = I[cA], 1 = alpha, 2 = I[cA]*I[cB], 3 = I[cA]*alpha, 4 = plane A */
__global__ void ad_gf_box_h_tile_kernel(
    const uint16_t* __restrict__ guide,
    const float* __restrict__ alpha,
    const float* __restrict__ plane,
    float* __restrict__ dst,
    int32_t W, int32_t H, int32_t gch, int32_t r, int32_t is_srgb,
    int32_t mode, int32_t cA, int32_t cB)
{
    __shared__ float s_whi[8], s_wlo[8], s_hi[256], s_lo[256];
    const int32_t tx = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tx >> 5;
    const int32_t lane = tx & 31;
    const int32_t x0 = static_cast<int32_t>(blockIdx.x) * 128;
    const int32_t y  = static_cast<int32_t>(blockIdx.y);
    if (y >= H || x0 >= W) return;
    const int64_t row = static_cast<int64_t>(y) * W;
    const int32_t gx = x0 - 64 + tx;

    float val = 0.0f;
    if (gx >= 0 && gx < W) {
        const int64_t px = row + gx;
        if (mode == 0) {
            val = ad_gf_load_ch(guide, gch, px, cA, is_srgb);
        } else if (mode == 1) {
            val = ad_clamp01(__ldg(&alpha[px]));
        } else if (mode == 2) {
            const float va = ad_gf_load_ch(guide, gch, px, cA, is_srgb);
            const float vb = (cA == cB) ? va : ad_gf_load_ch(guide, gch, px, cB, is_srgb);
            val = va * vb;
        } else if (mode == 3) {
            val = ad_gf_load_ch(guide, gch, px, cA, is_srgb) * ad_clamp01(__ldg(&alpha[px]));
        } else {
            const float pv = __ldg(&plane[px]);
            val = isfinite(pv) ? pv : 0.0f;
        }
    }

    Df32 cur{val, 0.0f};
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const float ohi = __shfl_up_sync(0xffffffffu, cur.hi, off);
        const float olo = __shfl_up_sync(0xffffffffu, cur.lo, off);
        if (lane >= off) cur = df_merge(Df32{ohi, olo}, cur);
    }
    if (lane == 31) { s_whi[warp] = cur.hi; s_wlo[warp] = cur.lo; }
    __syncthreads();
    if (warp == 0) {
        Df32 wv = (lane < 8) ? Df32{s_whi[lane], s_wlo[lane]} : Df32{0.0f, 0.0f};
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const float ohi = __shfl_up_sync(0xffffffffu, wv.hi, off);
            const float olo = __shfl_up_sync(0xffffffffu, wv.lo, off);
            if (lane >= off) wv = df_merge(Df32{ohi, olo}, wv);
        }
        if (lane < 8) { s_whi[lane] = wv.hi; s_wlo[lane] = wv.lo; }
    }
    __syncthreads();
    if (warp > 0) cur = df_merge(Df32{s_whi[warp - 1], s_wlo[warp - 1]}, cur);
    s_hi[tx] = cur.hi;
    s_lo[tx] = cur.lo;
    __syncthreads();

    if (tx < 128) {
        const int32_t x = x0 + tx;
        if (x < W) {
            const int32_t lo_x = max(0, x - r);
            const int32_t hi_x = min(W - 1, x + r);
            const int32_t lo_i = lo_x - (x0 - 64);
            const int32_t hi_i = hi_x - (x0 - 64);
            const Df32 hs{s_hi[hi_i], s_lo[hi_i]};
            const Df32 ls = (lo_i > 0) ? Df32{s_hi[lo_i - 1], s_lo[lo_i - 1]} : Df32{0.0f, 0.0f};
            const Df32 diff = df_merge(hs, Df32{-ls.hi, -ls.lo});
            dst[row + x] = (diff.hi + diff.lo) / static_cast<float>(hi_x - lo_x + 1);
        }
    }
}

/* Coalesced O(1) vertical sliding-window box filter (pure-FP32 TwoSum accumulator, zero FP64!). */
__global__ void ad_gf_box_v_strip_kernel(
    const float* __restrict__ src, float* __restrict__ dst,
    int32_t W, int32_t H, int32_t r)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t y0 = static_cast<int32_t>(blockIdx.y) * kGfStripLen;
    if (x >= W || y0 >= H) return;
    const int32_t y1 = min(y0 + kGfStripLen, H);

    int32_t lo = max(0, y0 - r);
    int32_t hi = min(H - 1, y0 + r);
    Df32 sum{0.0f, 0.0f};
    for (int32_t y = lo; y <= hi; ++y) sum = df_add(sum, __ldg(&src[static_cast<int64_t>(y) * W + x]));
    dst[static_cast<int64_t>(y0) * W + x] = (sum.hi + sum.lo) / static_cast<float>(hi - lo + 1);

    for (int32_t y = y0 + 1; y < y1; ++y) {
        const int32_t nlo = max(0, y - r);
        const int32_t nhi = min(H - 1, y + r);
        if (nlo > lo) sum = df_add(sum, -__ldg(&src[static_cast<int64_t>(lo) * W + x]));
        if (nhi > hi) sum = df_add(sum,  __ldg(&src[static_cast<int64_t>(nhi) * W + x]));
        lo = nlo; hi = nhi;
        dst[static_cast<int64_t>(y) * W + x] = (sum.hi + sum.lo) / static_cast<float>(hi - lo + 1);
    }
}

/* Solve symmetric SPD 3x3 (Cov(I) + eps*I) * a = Cov(I, p), b = mean_p - a . mean_I.
 * Writes (a_r, a_g, a_b, b) directly in-place over (mIr, mIg, mIb, mp) (pointwise safe!). */
__global__ void ad_gf_solve_3x3_kernel(
    float* mIr, float* mIg, float* mIb, float* mp,
    const float* __restrict__ mrr, const float* __restrict__ mrg, const float* __restrict__ mrb,
    const float* __restrict__ mgg, const float* __restrict__ mgb, const float* __restrict__ mbb,
    const float* __restrict__ mrp, const float* __restrict__ mgp, const float* __restrict__ mbp,
    int64_t n_px, float eps)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_px; i += stride) {
        const float ir = mIr[i], ig = mIg[i], ib = mIb[i], p = mp[i];
        const float s00 = fmaxf(__ldg(&mrr[i]) - ir * ir, 0.0f) + eps;
        const float s01 = __ldg(&mrg[i]) - ir * ig;
        const float s02 = __ldg(&mrb[i]) - ir * ib;
        const float s11 = fmaxf(__ldg(&mgg[i]) - ig * ig, 0.0f) + eps;
        const float s12 = __ldg(&mgb[i]) - ig * ib;
        const float s22 = fmaxf(__ldg(&mbb[i]) - ib * ib, 0.0f) + eps;
        const float cr = __ldg(&mrp[i]) - ir * p;
        const float cg = __ldg(&mgp[i]) - ig * p;
        const float cb = __ldg(&mbp[i]) - ib * p;

        /* Symmetric cofactor inverse of 3x3 matrix */
        const float c00 = s11 * s22 - s12 * s12;
        const float c01 = s02 * s12 - s01 * s22;
        const float c02 = s01 * s12 - s02 * s11;
        const float c11 = s00 * s22 - s02 * s02;
        const float c12 = s02 * s01 - s00 * s12;
        const float c22 = s00 * s11 - s01 * s01;
        const float det = s00 * c00 + s01 * c01 + s02 * c02;
        float ar = 0.f, ag = 0.f, ab = 0.f;
        if (isfinite(det) && det > 1e-18f) {
            const float inv_d = 1.0f / det;
            ar = (c00 * cr + c01 * cg + c02 * cb) * inv_d;
            ag = (c01 * cr + c11 * cg + c12 * cb) * inv_d;
            ab = (c02 * cr + c12 * cg + c22 * cb) * inv_d;
            if (!isfinite(ar) || !isfinite(ag) || !isfinite(ab)) { ar = ag = ab = 0.f; }
        }
        mIr[i] = ar;
        mIg[i] = ag;
        mIb[i] = ab;
        mp[i]  = p - (ar * ir + ag * ig + ab * ib);
    }
}

__global__ void ad_gf_apply_kernel(
    const uint16_t* __restrict__ guide,
    const float* __restrict__ ma_r, const float* __restrict__ ma_g,
    const float* __restrict__ ma_b, const float* __restrict__ mb,
    float* __restrict__ out_alpha,
    int64_t n_px, int32_t gch, int32_t is_srgb)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_px; i += stride) {
        const float r = ad_gf_load_ch(guide, gch, i, 0, is_srgb);
        const float g = ad_gf_load_ch(guide, gch, i, 1, is_srgb);
        const float b = ad_gf_load_ch(guide, gch, i, 2, is_srgb);
        const float q = fmaf(__ldg(&ma_r[i]), r, fmaf(__ldg(&ma_g[i]), g, fmaf(__ldg(&ma_b[i]), b, __ldg(&mb[i]))));
        out_alpha[i] = ad_clamp01(q);
    }
}

/* ---- FD-W30c: 4-Kernel L2-Band-Tiled Fused Color Guided Filter ---- */

/* Shared 256-thread warp+block Df32 prefix-sum horizontal box scan (EXACT same arithmetic as
 * ad_gf_box_h_tile_kernel): writes one plane row mean to dst_row[x] for tx < 128 && x0 + tx < W.
 * Ends with __syncthreads() so callers can reuse the same 2,112 B SMEM across planes in sequence! */
static __device__ __forceinline__ void ad_gf_scan_store_h(
    float val, float* dst_row, int32_t tx, int32_t x0, int32_t W, int32_t r,
    float* s_whi, float* s_wlo, float* s_hi, float* s_lo)
{
    const int32_t warp = tx >> 5;
    const int32_t lane = tx & 31;
    Df32 cur{val, 0.0f};
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const float ohi = __shfl_up_sync(0xffffffffu, cur.hi, off);
        const float olo = __shfl_up_sync(0xffffffffu, cur.lo, off);
        if (lane >= off) cur = df_merge(Df32{ohi, olo}, cur);
    }
    if (lane == 31) { s_whi[warp] = cur.hi; s_wlo[warp] = cur.lo; }
    __syncthreads();
    if (warp == 0) {
        Df32 wv = (lane < 8) ? Df32{s_whi[lane], s_wlo[lane]} : Df32{0.0f, 0.0f};
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const float ohi = __shfl_up_sync(0xffffffffu, wv.hi, off);
            const float olo = __shfl_up_sync(0xffffffffu, wv.lo, off);
            if (lane >= off) wv = df_merge(Df32{ohi, olo}, wv);
        }
        if (lane < 8) { s_whi[lane] = wv.hi; s_wlo[lane] = wv.lo; }
    }
    __syncthreads();
    if (warp > 0) cur = df_merge(Df32{s_whi[warp - 1], s_wlo[warp - 1]}, cur);
    s_hi[tx] = cur.hi;
    s_lo[tx] = cur.lo;
    __syncthreads();

    if (tx < 128) {
        const int32_t x = x0 + tx;
        if (x < W) {
            const int32_t lo_x = max(0, x - r);
            const int32_t hi_x = min(W - 1, x + r);
            const int32_t lo_i = lo_x - (x0 - 64);
            const int32_t hi_i = hi_x - (x0 - 64);
            const Df32 hs{s_hi[hi_i], s_lo[hi_i]};
            const Df32 ls = (lo_i > 0) ? Df32{s_hi[lo_i - 1], s_lo[lo_i - 1]} : Df32{0.0f, 0.0f};
            const Df32 diff = df_merge(hs, Df32{-ls.hi, -ls.lo});
            dst_row[x] = (diff.hi + diff.lo) / static_cast<float>(hi_x - lo_x + 1);
        }
    }
    __syncthreads();
}

/* Band kernel 1/4: load (r, g, b, p) ONCE per thread and emit all 13 horizontal box planes
 * (r, g, b, p, r*r, r*g, r*b, g*g, g*b, b*b, r*p, g*p, b*p) for band rows [y_h0, y_h0 + H_h).
 * Row-interleaved layout [H_h][13][row_f] (row_f = align64(W)) kills TLB thrash! */
static __global__ void __launch_bounds__(256, 2) ad_gf_box_h13_kernel(
    const uint16_t* __restrict__ guide,
    const float* __restrict__ alpha,
    float* __restrict__ h_base,
    size_t row_f,
    int32_t W, int32_t H, int32_t gch, int32_t r, int32_t is_srgb,
    int32_t y_h0, int32_t H_h)
{
    __shared__ float s_whi[8], s_wlo[8], s_hi[256], s_lo[256];
    const int32_t tx = static_cast<int32_t>(threadIdx.x);
    const int32_t x0 = static_cast<int32_t>(blockIdx.x) * 128;
    const int32_t ry = static_cast<int32_t>(blockIdx.y);
    const int32_t gy = y_h0 + ry;
    if (gy >= H || ry >= H_h) return;
    const int64_t row = static_cast<int64_t>(gy) * W;
    const int32_t gx = x0 - 64 + tx;

    float vr = 0.0f, vg = 0.0f, vb = 0.0f, vp = 0.0f;
    if (gx >= 0 && gx < W) {
        const int64_t px = row + gx;
        vr = ad_gf_load_ch(guide, gch, px, 0, is_srgb);
        vg = ad_gf_load_ch(guide, gch, px, 1, is_srgb);
        vb = ad_gf_load_ch(guide, gch, px, 2, is_srgb);
        vp = ad_clamp01(__ldg(&alpha[px]));
    }

    const size_t roff = static_cast<size_t>(ry) * 13u * row_f;
    ad_gf_scan_store_h(vr,       h_base + roff + 0u  * row_f, tx, x0, W, r, s_whi, s_wlo, s_hi, s_lo);
    ad_gf_scan_store_h(vg,       h_base + roff + 1u  * row_f, tx, x0, W, r, s_whi, s_wlo, s_hi, s_lo);
    ad_gf_scan_store_h(vb,       h_base + roff + 2u  * row_f, tx, x0, W, r, s_whi, s_wlo, s_hi, s_lo);
    ad_gf_scan_store_h(vp,       h_base + roff + 3u  * row_f, tx, x0, W, r, s_whi, s_wlo, s_hi, s_lo);
    ad_gf_scan_store_h(vr * vr,  h_base + roff + 4u  * row_f, tx, x0, W, r, s_whi, s_wlo, s_hi, s_lo);
    ad_gf_scan_store_h(vr * vg,  h_base + roff + 5u  * row_f, tx, x0, W, r, s_whi, s_wlo, s_hi, s_lo);
    ad_gf_scan_store_h(vr * vb,  h_base + roff + 6u  * row_f, tx, x0, W, r, s_whi, s_wlo, s_hi, s_lo);
    ad_gf_scan_store_h(vg * vg,  h_base + roff + 7u  * row_f, tx, x0, W, r, s_whi, s_wlo, s_hi, s_lo);
    ad_gf_scan_store_h(vg * vb,  h_base + roff + 8u  * row_f, tx, x0, W, r, s_whi, s_wlo, s_hi, s_lo);
    ad_gf_scan_store_h(vb * vb,  h_base + roff + 9u  * row_f, tx, x0, W, r, s_whi, s_wlo, s_hi, s_lo);
    ad_gf_scan_store_h(vr * vp,  h_base + roff + 10u * row_f, tx, x0, W, r, s_whi, s_wlo, s_hi, s_lo);
    ad_gf_scan_store_h(vg * vp,  h_base + roff + 11u * row_f, tx, x0, W, r, s_whi, s_wlo, s_hi, s_lo);
    ad_gf_scan_store_h(vb * vp,  h_base + roff + 12u * row_f, tx, x0, W, r, s_whi, s_wlo, s_hi, s_lo);
}

/* Band kernel 2/4: vertical sliding-window box filter over the 13 horizontal planes + exact
 * symmetric cofactor 3x3 SPD solve (same arithmetic as ad_gf_solve_3x3_kernel), writing
 * (a_r, a_g, a_b, b) to ab_base planes {0..3} for band rows [y_ab0, y_ab0 + H_ab).
 * CRITICAL FOR 0 B SPILLS: all 13 accumulators are EXPLICIT named Df32 scalars! */
static __global__ void __launch_bounds__(256, 2) ad_gf_box_v13_solve_kernel(
    const float* __restrict__ h_base,
    size_t row_f,
    float* __restrict__ ab_base,
    int32_t W, int32_t H, int32_t r,
    float eps,
    int32_t y_h0, int32_t y_ab0, int32_t H_ab)
{
    constexpr int32_t kFusedStripLen = 128; /* fused-path vertical strip (128 rows) */
    const int32_t x = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
    if (x >= W) return;
    const int32_t ay0 = static_cast<int32_t>(blockIdx.y) * kFusedStripLen;
    if (ay0 >= H_ab) return;
    const int32_t ay1 = min(ay0 + kFusedStripLen, H_ab);

    const int32_t gy0 = y_ab0 + ay0;
    int32_t lo = max(0, gy0 - r);
    int32_t hi = min(H - 1, gy0 + r);

    Df32 sIr{0.0f, 0.0f}, sIg{0.0f, 0.0f}, sIb{0.0f, 0.0f}, sp{0.0f, 0.0f};
    Df32 srr{0.0f, 0.0f}, srg{0.0f, 0.0f}, srb{0.0f, 0.0f};
    Df32 sgg{0.0f, 0.0f}, sgb{0.0f, 0.0f}, sbb{0.0f, 0.0f};
    Df32 srp{0.0f, 0.0f}, sgp{0.0f, 0.0f}, sbp{0.0f, 0.0f};

    for (int32_t sy = lo; sy <= hi; ++sy) {
        const float* hr = h_base + static_cast<size_t>(sy - y_h0) * 13u * row_f + x;
        sIr = df_add(sIr, __ldg(hr));
        sIg = df_add(sIg, __ldg(hr + row_f));
        sIb = df_add(sIb, __ldg(hr + 2u * row_f));
        sp  = df_add(sp,  __ldg(hr + 3u * row_f));
        srr = df_add(srr, __ldg(hr + 4u * row_f));
        srg = df_add(srg, __ldg(hr + 5u * row_f));
        srb = df_add(srb, __ldg(hr + 6u * row_f));
        sgg = df_add(sgg, __ldg(hr + 7u * row_f));
        sgb = df_add(sgb, __ldg(hr + 8u * row_f));
        sbb = df_add(sbb, __ldg(hr + 9u * row_f));
        srp = df_add(srp, __ldg(hr + 10u * row_f));
        sgp = df_add(sgp, __ldg(hr + 11u * row_f));
        sbp = df_add(sbp, __ldg(hr + 12u * row_f));
    }

    for (int32_t ay = ay0; ay < ay1; ++ay) {
        /* Exact division by count (matches legacy ad_gf_box_v_strip_kernel bit-for-bit!). */
        const float cnt = static_cast<float>(hi - lo + 1);
        const float ir  = (sIr.hi + sIr.lo) / cnt;
        const float ig  = (sIg.hi + sIg.lo) / cnt;
        const float ib  = (sIb.hi + sIb.lo) / cnt;
        const float p   = (sp.hi  + sp.lo)  / cnt;
        const float mrr = (srr.hi + srr.lo) / cnt;
        const float mrg = (srg.hi + srg.lo) / cnt;
        const float mrb = (srb.hi + srb.lo) / cnt;
        const float mgg = (sgg.hi + sgg.lo) / cnt;
        const float mgb = (sgb.hi + sgb.lo) / cnt;
        const float mbb = (sbb.hi + sbb.lo) / cnt;
        const float mrp = (srp.hi + srp.lo) / cnt;
        const float mgp = (sgp.hi + sgp.lo) / cnt;
        const float mbp = (sbp.hi + sbp.lo) / cnt;

        const float s00 = fmaxf(mrr - ir * ir, 0.0f) + eps;
        const float s01 = mrg - ir * ig;
        const float s02 = mrb - ir * ib;
        const float s11 = fmaxf(mgg - ig * ig, 0.0f) + eps;
        const float s12 = mgb - ig * ib;
        const float s22 = fmaxf(mbb - ib * ib, 0.0f) + eps;
        const float cr = mrp - ir * p;
        const float cg = mgp - ig * p;
        const float cb = mbp - ib * p;

        /* Symmetric cofactor inverse of 3x3 matrix (identical to ad_gf_solve_3x3_kernel) */
        const float c00 = s11 * s22 - s12 * s12;
        const float c01 = s02 * s12 - s01 * s22;
        const float c02 = s01 * s12 - s02 * s11;
        const float c11 = s00 * s22 - s02 * s02;
        const float c12 = s02 * s01 - s00 * s12;
        const float c22 = s00 * s11 - s01 * s01;
        const float det = s00 * c00 + s01 * c01 + s02 * c02;
        float ar = 0.f, ag = 0.f, ab = 0.f;
        if (isfinite(det) && det > 1e-18f) {
            const float inv_d = 1.0f / det;
            ar = (c00 * cr + c01 * cg + c02 * cb) * inv_d;
            ag = (c01 * cr + c11 * cg + c12 * cb) * inv_d;
            ab = (c02 * cr + c12 * cg + c22 * cb) * inv_d;
            if (!isfinite(ar) || !isfinite(ag) || !isfinite(ab)) { ar = ag = ab = 0.f; }
        }

        float* dst = ab_base + static_cast<size_t>(ay) * 4u * row_f + x;
        dst[0u]            = ar;
        dst[row_f]         = ag;
        dst[2u * row_f]    = ab;
        dst[3u * row_f]    = p - (ar * ir + ag * ig + ab * ib);

        if (ay + 1 < ay1) {
            const int32_t nlo = max(0, (y_ab0 + ay + 1) - r);
            const int32_t nhi = min(H - 1, (y_ab0 + ay + 1) + r);
            if (nlo > lo) {
                const float* hr = h_base + static_cast<size_t>(lo - y_h0) * 13u * row_f + x;
                sIr = df_add(sIr, -__ldg(hr));
                sIg = df_add(sIg, -__ldg(hr + row_f));
                sIb = df_add(sIb, -__ldg(hr + 2u * row_f));
                sp  = df_add(sp,  -__ldg(hr + 3u * row_f));
                srr = df_add(srr, -__ldg(hr + 4u * row_f));
                srg = df_add(srg, -__ldg(hr + 5u * row_f));
                srb = df_add(srb, -__ldg(hr + 6u * row_f));
                sgg = df_add(sgg, -__ldg(hr + 7u * row_f));
                sgb = df_add(sgb, -__ldg(hr + 8u * row_f));
                sbb = df_add(sbb, -__ldg(hr + 9u * row_f));
                srp = df_add(srp, -__ldg(hr + 10u * row_f));
                sgp = df_add(sgp, -__ldg(hr + 11u * row_f));
                sbp = df_add(sbp, -__ldg(hr + 12u * row_f));
            }
            if (nhi > hi) {
                const float* hr = h_base + static_cast<size_t>(nhi - y_h0) * 13u * row_f + x;
                sIr = df_add(sIr, __ldg(hr));
                sIg = df_add(sIg, __ldg(hr + row_f));
                sIb = df_add(sIb, __ldg(hr + 2u * row_f));
                sp  = df_add(sp,  __ldg(hr + 3u * row_f));
                srr = df_add(srr, __ldg(hr + 4u * row_f));
                srg = df_add(srg, __ldg(hr + 5u * row_f));
                srb = df_add(srb, __ldg(hr + 6u * row_f));
                sgg = df_add(sgg, __ldg(hr + 7u * row_f));
                sgb = df_add(sgb, __ldg(hr + 8u * row_f));
                sbb = df_add(sbb, __ldg(hr + 9u * row_f));
                srp = df_add(srp, __ldg(hr + 10u * row_f));
                sgp = df_add(sgp, __ldg(hr + 11u * row_f));
                sbp = df_add(sbp, __ldg(hr + 12u * row_f));
            }
            lo = nlo; hi = nhi;
        }
    }
}

/* Band kernel 3/4: horizontal box filter of the 4 solved planes (a_r, a_g, a_b, b), clamping
 * non-finite to 0 like legacy mode 4, into dead row-interleaved h_base rows [0, H_ab)
 * at [H_ab][4][row_f] (reuses the head of the 13-plane region; fully consumed by then). */
static __global__ void __launch_bounds__(256, 2) ad_gf_box_h4_kernel(
    const float* __restrict__ ab_base,
    size_t row_f,
    float* __restrict__ h_base,
    int32_t W, int32_t r, int32_t H_ab)
{
    __shared__ float s_whi[8], s_wlo[8], s_hi[256], s_lo[256];
    const int32_t tx = static_cast<int32_t>(threadIdx.x);
    const int32_t x0 = static_cast<int32_t>(blockIdx.x) * 128;
    const int32_t ay = static_cast<int32_t>(blockIdx.y);
    if (ay >= H_ab) return;
    const int32_t gx = x0 - 64 + tx;

    float va = 0.0f, vg = 0.0f, vb = 0.0f, vbb = 0.0f;
    if (gx >= 0 && gx < W) {
        const float* p = ab_base + static_cast<size_t>(ay) * 4u * row_f + gx;
        const float a_r = p[0u];
        const float a_g = p[row_f];
        const float a_b = p[2u * row_f];
        const float b   = p[3u * row_f];
        va  = isfinite(a_r) ? a_r : 0.0f;
        vg  = isfinite(a_g) ? a_g : 0.0f;
        vb  = isfinite(a_b) ? a_b : 0.0f;
        vbb = isfinite(b)   ? b   : 0.0f;
    }

    const size_t roff = static_cast<size_t>(ay) * 4u * row_f;
    ad_gf_scan_store_h(va,  h_base + roff + 0u * row_f, tx, x0, W, r, s_whi, s_wlo, s_hi, s_lo);
    ad_gf_scan_store_h(vg,  h_base + roff + 1u * row_f, tx, x0, W, r, s_whi, s_wlo, s_hi, s_lo);
    ad_gf_scan_store_h(vb,  h_base + roff + 2u * row_f, tx, x0, W, r, s_whi, s_wlo, s_hi, s_lo);
    ad_gf_scan_store_h(vbb, h_base + roff + 3u * row_f, tx, x0, W, r, s_whi, s_wlo, s_hi, s_lo);
}

/* Band kernel 4/4: vertical sliding-window box filter over the 4 smoothed planes + final apply.
 * CRITICAL FOR 0 B SPILLS: all 4 accumulators are EXPLICIT named Df32 scalars! */
static __global__ void __launch_bounds__(256, 2) ad_gf_box_v4_apply_kernel(
    const uint16_t* __restrict__ guide,
    const float* __restrict__ h_base,
    size_t row_f,
    float* __restrict__ alpha_out,
    int32_t W, int32_t H, int32_t gch, int32_t r, int32_t is_srgb,
    int32_t y_ab0, int32_t y_out0, int32_t H_out)
{
    constexpr int32_t kFusedStripLen = 128; /* fused-path vertical strip (128 rows) */
    const int32_t x = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
    if (x >= W) return;
    const int32_t oy0 = static_cast<int32_t>(blockIdx.y) * kFusedStripLen;
    if (oy0 >= H_out) return;
    const int32_t oy1 = min(oy0 + kFusedStripLen, H_out);

    const int32_t gy0 = y_out0 + oy0;
    int32_t lo = max(0, gy0 - r);
    int32_t hi = min(H - 1, gy0 + r);

    Df32 sar{0.0f, 0.0f}, sag{0.0f, 0.0f}, sab{0.0f, 0.0f}, sb{0.0f, 0.0f};
    for (int32_t sy = lo; sy <= hi; ++sy) {
        const float* hr = h_base + static_cast<size_t>(sy - y_ab0) * 4u * row_f + x;
        sar = df_add(sar, __ldg(hr));
        sag = df_add(sag, __ldg(hr + row_f));
        sab = df_add(sab, __ldg(hr + 2u * row_f));
        sb  = df_add(sb,  __ldg(hr + 3u * row_f));
    }

    for (int32_t oy = oy0; oy < oy1; ++oy) {
        const int32_t gy = y_out0 + oy;
        const float cnt = static_cast<float>(hi - lo + 1);
        const float mar = (sar.hi + sar.lo) / cnt;
        const float mag = (sag.hi + sag.lo) / cnt;
        const float mab = (sab.hi + sab.lo) / cnt;
        const float mb  = (sb.hi  + sb.lo)  / cnt;
        const int64_t px = static_cast<int64_t>(gy) * W + x;
        const float rr = ad_gf_load_ch(guide, gch, px, 0, is_srgb);
        const float gg = ad_gf_load_ch(guide, gch, px, 1, is_srgb);
        const float bb = ad_gf_load_ch(guide, gch, px, 2, is_srgb);
        const float q = fmaf(mar, rr, fmaf(mag, gg, fmaf(mab, bb, mb)));
        alpha_out[px] = ad_clamp01(q);

        if (oy + 1 < oy1) {
            const int32_t nlo = max(0, gy + 1 - r);
            const int32_t nhi = min(H - 1, gy + 1 + r);
            if (nlo > lo) {
                const float* hr = h_base + static_cast<size_t>(lo - y_ab0) * 4u * row_f + x;
                sar = df_add(sar, -__ldg(hr));
                sag = df_add(sag, -__ldg(hr + row_f));
                sab = df_add(sab, -__ldg(hr + 2u * row_f));
                sb  = df_add(sb,  -__ldg(hr + 3u * row_f));
            }
            if (nhi > hi) {
                const float* hr = h_base + static_cast<size_t>(nhi - y_ab0) * 4u * row_f + x;
                sar = df_add(sar, __ldg(hr));
                sag = df_add(sag, __ldg(hr + row_f));
                sab = df_add(sab, __ldg(hr + 2u * row_f));
                sb  = df_add(sb,  __ldg(hr + 3u * row_f));
            }
            lo = nlo; hi = nhi;
        }
    }
}

/* ============================================================================
 * Part 4: Standalone GPU RGBA Post-Processing Kernels (STACK:0 LOCAL:0)
 * ============================================================================ */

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

/* ---- Cached cuBLASLt FP16 Tensor Core GEMM Plans (CUBLAS_COMPUTE_32F) ---- */

struct LtGemmKey {
    int32_t M, N, K, flags; /* bit0 = out_f32, bit1 = bias_f16 */
    bool operator==(const LtGemmKey& o) const {
        return M == o.M && N == o.N && K == o.K && flags == o.flags;
    }
};

struct LtGemmKeyHash {
    size_t operator()(const LtGemmKey& k) const {
        uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(k.M));
        h = (h * 0x9E3779B97F4A7C15ULL) ^ static_cast<uint64_t>(static_cast<uint32_t>(k.N));
        h = (h * 0x9E3779B97F4A7C15ULL) ^ static_cast<uint64_t>(static_cast<uint32_t>(k.K));
        h = (h * 0x9E3779B97F4A7C15ULL) ^ static_cast<uint64_t>(k.flags);
        return static_cast<size_t>(h ^ (h >> 33));
    }
};

struct CachedLtPlan {
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t layB = nullptr;
    cublasLtMatrixLayout_t layA = nullptr;
    cublasLtMatrixLayout_t layC = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool has_algo = false;
    bool has_bias = false;
    void destroy() {
        if (layC) { (void)cublasLtMatrixLayoutDestroy(layC); layC = nullptr; }
        if (layA) { (void)cublasLtMatrixLayoutDestroy(layA); layA = nullptr; }
        if (layB) { (void)cublasLtMatrixLayoutDestroy(layB); layB = nullptr; }
        if (desc) { (void)cublasLtMatmulDescDestroy(desc); desc = nullptr; }
        has_algo = false;
        has_bias = false;
    }
};

/* ---- Weight structs (FP16 NHWC conv weights + FP32/FP16 bias) ---- */
struct GnW { float *w = nullptr, *b = nullptr; int32_t c = 0; };
struct ConvW {
    __half* w_f16 = nullptr; /* [co_pad, k*k*ci] row-major ordered [ky, kx, ci] */
    __half* b_f16 = nullptr; /* [co_pad] FP16 padded bias for fused CUBLASLT_EPILOGUE_BIAS */
    float*  b = nullptr;     /* [co] FP32 (nullable, used for head_out & scaled/fallback path) */
    int32_t co = 0, co_pad = 0, ci = 0, k = 1;
};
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

struct MlfeLevel {
    int32_t w = 0, h = 0;
    size_t off_I = 0;
};

static bool compute_mlfe_layout(
    int32_t W, int32_t H,
    MlfeLevel levels[kMlfeMaxLevels], int32_t& out_nlv,
    size_t& off_F0, size_t& off_B0, size_t& off_F1, size_t& off_B1, size_t& total_bytes)
{
    if (W <= 0 || H <= 0 || W > kMaxImgDim || H > kMaxImgDim) return false;
    size_t cur = 0u;
    int32_t lw = W, lh = H, nlv = 0;
    while (nlv < kMlfeMaxLevels) {
        size_t np = 0u, nb = 0u, nba = 0u;
        if (!safe_mul_sz(static_cast<size_t>(lw), static_cast<size_t>(lh), np) ||
            !safe_mul_sz(np, sizeof(uint2), nb) ||
            !safe_align256_sz(nb, nba)) return false;
        levels[nlv].w = lw;
        levels[nlv].h = lh;
        levels[nlv].off_I = cur;
        if (!safe_add_sz(cur, nba, cur)) return false;
        ++nlv;
        if (lw == 1 && lh == 1) break;
        lw = std::max(1, (lw + 1) / 2);
        lh = std::max(1, (lh + 1) / 2);
    }
    out_nlv = nlv;
    size_t np0 = 0u, b0_raw = 0u, b0 = 0u;
    if (!safe_mul_sz(static_cast<size_t>(W), static_cast<size_t>(H), np0) ||
        !safe_mul_sz(np0, sizeof(uint2), b0_raw) || !safe_align256_sz(b0_raw, b0)) return false;
    const int32_t w1 = (nlv > 1) ? levels[1].w : 1;
    const int32_t h1 = (nlv > 1) ? levels[1].h : 1;
    size_t np1 = 0u, b1_raw = 0u, b1 = 0u;
    if (!safe_mul_sz(static_cast<size_t>(w1), static_cast<size_t>(h1), np1) ||
        !safe_mul_sz(np1, sizeof(uint2), b1_raw) || !safe_align256_sz(b1_raw, b1)) return false;
    off_F0 = cur; if (!safe_add_sz(cur, b0, cur)) return false;
    off_B0 = cur; if (!safe_add_sz(cur, b0, cur)) return false;
    off_F1 = cur; if (!safe_add_sz(cur, b1, cur)) return false;
    off_B1 = cur; if (!safe_add_sz(cur, b1, cur)) return false;
    return safe_align256_sz(cur, total_bytes);
}

template <bool kOverhang>
static int32_t run_mlfe_impl(
    const void* rgba_in_f16, void* rgba_out_f16, void* out_bg_rgb_f16_opt,
    int32_t width, int32_t height, const FditForegroundMlConfig& cfg,
    void* d_ws_opt, size_t ws_bytes, cudaStream_t stream)
{
    MlfeLevel lv[kMlfeMaxLevels];
    int32_t nlv = 0;
    size_t off_F0 = 0u, off_B0 = 0u, off_F1 = 0u, off_B1 = 0u, need = 0u;
    if (!compute_mlfe_layout(width, height, lv, nlv, off_F0, off_B0, off_F1, off_B1, need))
        return -2;

    const size_t npx = static_cast<size_t>(width) * static_cast<size_t>(height);
    const size_t rgba_b = npx * 4u * sizeof(uint16_t);
    const size_t bg_b = npx * 3u * sizeof(uint16_t);

    if (rgba_in_f16 != rgba_out_f16 && ptr_ranges_overlap(rgba_in_f16, rgba_b, rgba_out_f16, rgba_b))
        return -2;
    if (out_bg_rgb_f16_opt != nullptr) {
        if (ptr_ranges_overlap(out_bg_rgb_f16_opt, bg_b, rgba_in_f16, rgba_b) ||
            ptr_ranges_overlap(out_bg_rgb_f16_opt, bg_b, rgba_out_f16, rgba_b)) return -2;
    }

    /* FD-W30f runtime opt-out: FDIT_ALPHA_MLFE_LEGACY=1 runs the untouched verbatim legacy
     * upsample + per-parity RB-GS + finalize ladder. Pure host-side, never cached in a static
     * bool so a single test process can switch via setenv/unsetenv (CUDA Graph safe). */
    const char* mlfe_env = std::getenv("FDIT_ALPHA_MLFE_LEGACY");
    const bool legacy = (mlfe_env != nullptr && mlfe_env[0] == '1');

    /* Level-0 fused-finalize eligibility. IMPORTANT: level 0 uses
     * n_it_0 = (max(width,height) <= cfg.small_size) ? cfg.n_small_iters : cfg.n_big_iters —
     * cfg.small_size can be up to 256, so NEVER assume small_size == 32! */
    bool fused_l0_finalize = false;
    if (!legacy && nlv >= 2 && (width > kMlfeSmemCap || height > kMlfeSmemCap)) {
        const int32_t n_it_0 = (std::max(width, height) <= cfg.small_size) ? cfg.n_small_iters : cfg.n_big_iters;
        fused_l0_finalize = (n_it_0 == 1 || n_it_0 == 2);
    }

    /* Compact owned-workspace sizing: when level 0 fuses its finalize it NEVER touches F0/B0,
     * so even levels k >= 2 only need F0/B0 sized for lv[2] (or 1x1 when nlv == 2). */
    size_t alloc_need = need;
    if (d_ws_opt == nullptr && fused_l0_finalize) {
        size_t b0_raw = 0u, b0_full = 0u;
        if (!safe_mul_sz(npx, sizeof(uint2), b0_raw) || !safe_align256_sz(b0_raw, b0_full)) return -2;
        const int32_t cw = (nlv >= 3) ? lv[2].w : 1;
        const int32_t ch = (nlv >= 3) ? lv[2].h : 1;
        size_t bc_raw = 0u, b0_compact = 0u;
        if (!safe_mul_sz(static_cast<size_t>(cw), static_cast<size_t>(ch), bc_raw) ||
            !safe_mul_sz(bc_raw, sizeof(uint2), bc_raw) ||
            !safe_align256_sz(bc_raw, b0_compact)) return -2;
        const size_t delta = b0_full - b0_compact;
        off_B0 -= delta;          /* F0 region shrinks by delta */
        off_F1 -= 2u * delta;     /* B0 region also shrinks by delta -> F1/B1 shift by 2*delta */
        off_B1 -= 2u * delta;
        alloc_need = need - 2u * delta;
    }

    DevBuf owned_ws;
    uint8_t* base = nullptr;
    if (d_ws_opt != nullptr) {
        if ((reinterpret_cast<uintptr_t>(d_ws_opt) & 15u) != 0u || ws_bytes < need) return -2;
        if (ptr_ranges_overlap(d_ws_opt, need, rgba_in_f16, rgba_b) ||
            ptr_ranges_overlap(d_ws_opt, need, rgba_out_f16, rgba_b) ||
            (out_bg_rgb_f16_opt && ptr_ranges_overlap(d_ws_opt, need, out_bg_rgb_f16_opt, bg_b))) {
            return -2;
        }
        base = static_cast<uint8_t*>(d_ws_opt);
    } else {
        if (owned_ws.alloc(alloc_need) != cudaSuccess) return -3;
        base = static_cast<uint8_t*>(owned_ws.ptr);
    }
    StreamSyncGuard sync_guard(stream);
    if (d_ws_opt != nullptr) sync_guard.disarm(); /* caller-owned workspace stays async / CUDA-Graph safe! */

    auto I_at = [&](int32_t k) -> uint2* { return reinterpret_cast<uint2*>(base + lv[k].off_I); };
    uint2* F0 = reinterpret_cast<uint2*>(base + off_F0);
    uint2* B0 = reinterpret_cast<uint2*>(base + off_B0);
    uint2* F1 = reinterpret_cast<uint2*>(base + off_F1);
    uint2* B1 = reinterpret_cast<uint2*>(base + off_B1);

    /* 1. Ingest level 0 (linearizing sRGB if requested) */
    const uint32_t g1 = static_cast<uint32_t>(std::min<size_t>((npx + 255u) / 256u, 65535u));
    ad_mlfe_ingest_kernel<<<g1, 256, 0, stream>>>(
        static_cast<const uint16_t*>(rgba_in_f16), I_at(0),
        static_cast<int64_t>(npx), cfg.input_is_srgb ? 1 : 0);

    /* 2. Build 2x2 box pyramid down to 1x1 */
    const dim3 b16(16u, 16u);
    for (int32_t k = 0; k + 1 < nlv; ++k) {
        const dim3 gd(static_cast<uint32_t>((lv[k + 1].w + 15) / 16),
                      static_cast<uint32_t>((lv[k + 1].h + 15) / 16));
        ad_mlfe_ds2_I_kernel<kOverhang><<<gd, b16, 0, stream>>>(
            I_at(k), I_at(k + 1), lv[k].w, lv[k].h, lv[k + 1].w, lv[k + 1].h, cfg.solid_thresh);
    }

    /* 3. Coarse-to-fine relaxation: slot (k & 1) == 0 -> (F0, B0), slot 1 -> (F1, B1)
     * so level 0 ALWAYS lands in (F0, B0) without any final copy! */
    const dim3 b32x8(32u, 8u);
    for (int32_t k = nlv - 1; k >= 0; --k) {
        const int32_t w = lv[k].w, h = lv[k].h;
        const bool is_coarsest = (k == nlv - 1);
        uint2* Fc = ((k & 1) == 0) ? F0 : F1;
        uint2* Bc = ((k & 1) == 0) ? B0 : B1;
        const uint2* Fp = is_coarsest ? nullptr : (((k & 1) == 0) ? F1 : F0);
        const uint2* Bp = is_coarsest ? nullptr : (((k & 1) == 0) ? B1 : B0);
        const int32_t pw = is_coarsest ? 0 : lv[k + 1].w;
        const int32_t ph = is_coarsest ? 0 : lv[k + 1].h;
        const int32_t n_it = (std::max(w, h) <= cfg.small_size) ? cfg.n_small_iters : cfg.n_big_iters;

        if (w <= kMlfeSmemCap && h <= kMlfeSmemCap) {
            /* Single-CTA persistent FP32 SMEM solver: 1 launch for upsample + all RB-GS sweeps! */
            ad_mlfe_small_smem_kernel<kOverhang><<<1u, 256u, 0, stream>>>(
                I_at(k), Fp, Bp, Fc, Bc, pw, ph, w, h, is_coarsest ? 0 : 1,
                n_it, cfg.reg_eps, cfg.grad_weight, cfg.solid_thresh, cfg.sor_omega);
        } else if (!legacy && !is_coarsest) {
            /* FD-W30f fused overlapped-halo SMEM kernel: bilinear upsample + first
             * min(n_it, 2) RB-GS iterations (+ inline finalize at level 0 when eligible)
             * in ONE launch -> EXACT 0-BIT-DIFF vs the legacy ladder. */
            const dim3 gf(static_cast<uint32_t>((w + 31) / 32), static_cast<uint32_t>((h + 15) / 16));
            const bool do_fin = (k == 0 && fused_l0_finalize);
            if (n_it >= 2) {
                if (do_fin) {
                    ad_mlfe_level_fused_kernel<kOverhang, true, 2><<<gf, 256, 0, stream>>>(
                        I_at(k), Fp, Bp, Fc, Bc,
                        static_cast<const uint16_t*>(rgba_in_f16),
                        static_cast<uint16_t*>(rgba_out_f16),
                        static_cast<uint16_t*>(out_bg_rgb_f16_opt),
                        w, h, pw, ph,
                        cfg.reg_eps, cfg.grad_weight, cfg.solid_thresh, cfg.sor_omega,
                        cfg.input_is_srgb ? 1 : 0);
                } else {
                    ad_mlfe_level_fused_kernel<kOverhang, false, 2><<<gf, 256, 0, stream>>>(
                        I_at(k), Fp, Bp, Fc, Bc,
                        nullptr, nullptr, nullptr,
                        w, h, pw, ph,
                        cfg.reg_eps, cfg.grad_weight, cfg.solid_thresh, cfg.sor_omega, 0);
                    const int32_t hw_half = (w + 1) / 2;
                    const dim3 grb(static_cast<uint32_t>((hw_half + 31) / 32), static_cast<uint32_t>((h + 7) / 8));
                    for (int32_t it = 2; it < n_it; ++it) {
                        ad_mlfe_rb_step_kernel<0, kOverhang><<<grb, b32x8, 0, stream>>>(
                            I_at(k), Fc, Bc, w, h, cfg.reg_eps, cfg.grad_weight, cfg.solid_thresh, cfg.sor_omega);
                        ad_mlfe_rb_step_kernel<1, kOverhang><<<grb, b32x8, 0, stream>>>(
                            I_at(k), Fc, Bc, w, h, cfg.reg_eps, cfg.grad_weight, cfg.solid_thresh, cfg.sor_omega);
                    }
                }
            } else {
                if (do_fin) {
                    ad_mlfe_level_fused_kernel<kOverhang, true, 1><<<gf, 256, 0, stream>>>(
                        I_at(k), Fp, Bp, Fc, Bc,
                        static_cast<const uint16_t*>(rgba_in_f16),
                        static_cast<uint16_t*>(rgba_out_f16),
                        static_cast<uint16_t*>(out_bg_rgb_f16_opt),
                        w, h, pw, ph,
                        cfg.reg_eps, cfg.grad_weight, cfg.solid_thresh, cfg.sor_omega,
                        cfg.input_is_srgb ? 1 : 0);
                } else {
                    ad_mlfe_level_fused_kernel<kOverhang, false, 1><<<gf, 256, 0, stream>>>(
                        I_at(k), Fp, Bp, Fc, Bc,
                        nullptr, nullptr, nullptr,
                        w, h, pw, ph,
                        cfg.reg_eps, cfg.grad_weight, cfg.solid_thresh, cfg.sor_omega, 0);
                }
            }
        } else {
            if (!is_coarsest) {
                const dim3 gu(static_cast<uint32_t>((w + 31) / 32), static_cast<uint32_t>((h + 7) / 8));
                ad_mlfe_upsample_fb_kernel<<<gu, b32x8, 0, stream>>>(Fp, Bp, Fc, Bc, pw, ph, w, h);
            } else {
                const size_t nb = static_cast<size_t>(w) * static_cast<size_t>(h) * sizeof(uint2);
                (void)cudaMemcpyAsync(Fc, I_at(k), nb, cudaMemcpyDeviceToDevice, stream);
                (void)cudaMemcpyAsync(Bc, I_at(k), nb, cudaMemcpyDeviceToDevice, stream);
            }
            const int32_t hw_half = (w + 1) / 2;
            const dim3 grb(static_cast<uint32_t>((hw_half + 31) / 32), static_cast<uint32_t>((h + 7) / 8));
            for (int32_t it = 0; it < n_it; ++it) {
                ad_mlfe_rb_step_kernel<0, kOverhang><<<grb, b32x8, 0, stream>>>(
                    I_at(k), Fc, Bc, w, h, cfg.reg_eps, cfg.grad_weight, cfg.solid_thresh, cfg.sor_omega);
                ad_mlfe_rb_step_kernel<1, kOverhang><<<grb, b32x8, 0, stream>>>(
                    I_at(k), Fc, Bc, w, h, cfg.reg_eps, cfg.grad_weight, cfg.solid_thresh, cfg.sor_omega);
            }
        }
    }

    /* 4. Finalize straight RGBA (0-ULP interior & alpha) + optional background B
     * (skipped when level 0 already fused its finalize into the SMEM kernel). */
    if (!fused_l0_finalize) {
        ad_mlfe_finalize_kernel<<<g1, 256, 0, stream>>>(
            static_cast<const uint16_t*>(rgba_in_f16), F0, B0,
            static_cast<uint16_t*>(rgba_out_f16),
            static_cast<uint16_t*>(out_bg_rgb_f16_opt),
            static_cast<int64_t>(npx), cfg.solid_thresh, cfg.input_is_srgb ? 1 : 0);
    }

    if (cudaGetLastError() != cudaSuccess) return -10;
    if (d_ws_opt == nullptr) {
        const cudaError_t se = cudaStreamSynchronize(stream);
        sync_guard.disarm();
        if (se != cudaSuccess) return -10;
    }
    return 0;
}

} /* anonymous namespace */

/* ============================================================================
 * FD-W31z: Speed-of-Light Pure-PTX FP16 Tensor-Core FlashAttention-2 for the
 * AlphaAnything mid_stage cross-attention. Unified NHWC-direct kernel template:
 * reads Q/K/V DIRECTLY from NHWC [N, heads*kHD] (stride C = heads*kHD, head offset
 * h*kHD) and writes O DIRECTLY back to NHWC with ad_clamp_f16 + !isfinite guard ->
 * ZERO transpose kernels, ZERO scratch allocations (s_qh/s_kh/s_vht/s_attn_s/
 * s_attn_p), ZERO sequential per-head host loop, ONE kernel launch for ALL heads.
 * Br=64 query rows / Bc=32 keys per CTA tile, 4 warps (16 query rows each), online
 * base-2 softmax, mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 on sm>=80 with
 * an exact scalar FP32 fallback on sm<80. Static __global__ at file scope OUTSIDE
 * the anonymous namespace above => internal linkage => zero new exported symbols
 * (exact existing C ABI preserved). Works for ANY N >= 1 (odd N included!).
 * ============================================================================ */

/* Dynamic per-call opt-out: FDIT_ALPHA_ATTN_LEGACY=1 restores the legacy path.
 * Read on EVERY fdit_alpha_decoder_run_from_taps_f32 call (zero caching!). */
static inline bool ad_cross_attn_use_legacy() {
    const char* e = std::getenv("FDIT_ALPHA_ATTN_LEGACY");
    return (e != nullptr && e[0] == '1' && e[1] == '\0');
}

/* Pack two FP16 into one .b32 mma register (low half = first element along K). */
static __device__ __forceinline__ uint32_t ad_fa2_pack2(const __half lo, const __half hi) {
    const __half2 h = __halves2half2(lo, hi);
    uint32_t u = 0u;
    memcpy(&u, &h, 4);
    return u;
}

/* Pure-PTX m16n8k16 row.col f32.f16.f16.f32 Tensor Core MMA (sm>=80 only). */
static __device__ __forceinline__ void ad_fa2_mma_m16n8k16(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)c0; (void)c1; (void)c2; (void)c3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

template <int kHD>
static __global__ void __launch_bounds__(128, 2) ad_cross_attn_fa2_sol_kernel(
    const __half* __restrict__ q_nhwc, /* [N, heads*kHD] NHWC-direct! */
    const __half* __restrict__ k_nhwc, /* [N, heads*kHD] NHWC-direct! */
    const __half* __restrict__ v_nhwc, /* [N, heads*kHD] NHWC-direct! */
    __half* __restrict__ o_nhwc,       /* [N, heads*kHD] NHWC-direct! */
    int32_t N, int32_t heads)
{
    constexpr int32_t Br   = 64;          /* query rows per CTA */
    constexpr int32_t Bc   = 32;          /* key columns per KV tile */
    constexpr int32_t kPad = 8;           /* SMEM row padding (bank-conflict-free uint4 stores) */
    constexpr int32_t kU4  = kHD / 8;     /* uint4 (8x FP16) chunks per NHWC row */
    constexpr int32_t kKt  = kHD / 16;    /* head-dim k-steps for Q@K^T */
    constexpr int32_t kDv  = kHD / 8;     /* head-dim n-tiles for P@V / O accumulator */

    __shared__ __half sQ[Br][kHD + kPad];   /* <= 9.0 KB (kHD=64) / 5.0 KB (kHD=32) */
    __shared__ __half sKV[Bc][kHD + kPad];  /* reused: K during Q@K^T, V during P@V */
    __shared__ __half sP[Br][Bc + kPad];    /* 5.0 KB FP16 probability tile */

    const int32_t tid  = static_cast<int32_t>(threadIdx.x); /* 0..127 */
    const int32_t warp = tid >> 5;                          /* 0..3 */
    const int32_t lane = tid & 31;
    const int32_t g    = lane >> 2;                         /* fragment row group 0..7 */
    const int32_t t4   = lane & 3;                          /* fragment col pair 0..3 */
    const int32_t h    = static_cast<int32_t>(blockIdx.y);
    const int32_t q0   = static_cast<int32_t>(blockIdx.x) * Br;
    const int32_t C    = heads * kHD;                       /* NHWC row stride */
    const int32_t c_off = h * kHD;                          /* head offset within row */
    const float scale_log2 = rsqrtf(static_cast<float>(kHD)) * 1.4426950408889634f;

    /* ---- Q tile [Br, kHD]: direct NHWC uint4 loads (zero transposes!) ---- */
    {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        for (int32_t idx = tid; idx < Br * kU4; idx += 128) {
            const int32_t r  = idx / kU4;
            const int32_t c8 = idx - r * kU4;
            const int32_t gr = q0 + r;
            uint4 v = z4;
            if (gr < N) {
                v = *reinterpret_cast<const uint4*>(
                    q_nhwc + static_cast<int64_t>(gr) * C + c_off + c8 * 8);
            }
            *reinterpret_cast<uint4*>(&sQ[r][c8 * 8]) = v;
        }
    }

    float o_acc[kDv][4];   /* per-thread O fragment (rows g / g+8 of this warp's 16 rows) */
    #pragma unroll
    for (int32_t dt = 0; dt < kDv; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }
    float m0 = -1e30f, m1 = -1e30f;   /* online softmax max per fragment row */
    float l0 = 0.0f,   l1 = 0.0f;     /* online softmax sum per fragment row */

    for (int32_t k0 = 0; k0 < N; k0 += Bc) {
        /* ---- K tile -> sKV (direct NHWC uint4 loads, OOB keys zeroed) ---- */
        {
            const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
            for (int32_t idx = tid; idx < Bc * kU4; idx += 128) {
                const int32_t r  = idx / kU4;
                const int32_t c8 = idx - r * kU4;
                const int32_t kr = k0 + r;
                uint4 v = z4;
                if (kr < N) {
                    v = *reinterpret_cast<const uint4*>(
                        k_nhwc + static_cast<int64_t>(kr) * C + c_off + c8 * 8);
                }
                *reinterpret_cast<uint4*>(&sKV[r][c8 * 8]) = v;
            }
        }
        __syncthreads();

        /* ---- S = Q @ K^T: per-warp [16 rows x 32 keys] mma fragments ---- */
        float s_frag[4][4];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        #pragma unroll
        for (int32_t nt = 0; nt < 4; ++nt) {
            s_frag[nt][0] = 0.0f; s_frag[nt][1] = 0.0f; s_frag[nt][2] = 0.0f; s_frag[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int32_t kt = 0; kt < kKt; ++kt) {
            const int32_t kk = kt * 16;
            #pragma unroll
            for (int32_t nt = 0; nt < 4; ++nt) {
                const int32_t r0 = warp * 16 + g;
                const int32_t kr = nt * 8 + g;
                const uint32_t a0 = ad_fa2_pack2(sQ[r0][kk + 2*t4],         sQ[r0][kk + 2*t4 + 1]);
                const uint32_t a1 = ad_fa2_pack2(sQ[r0 + 8][kk + 2*t4],     sQ[r0 + 8][kk + 2*t4 + 1]);
                const uint32_t a2 = ad_fa2_pack2(sQ[r0][kk + 2*t4 + 8],     sQ[r0][kk + 2*t4 + 9]);
                const uint32_t a3 = ad_fa2_pack2(sQ[r0 + 8][kk + 2*t4 + 8], sQ[r0 + 8][kk + 2*t4 + 9]);
                const uint32_t b0 = ad_fa2_pack2(sKV[kr][kk + 2*t4],        sKV[kr][kk + 2*t4 + 1]);
                const uint32_t b1 = ad_fa2_pack2(sKV[kr][kk + 2*t4 + 8],    sKV[kr][kk + 2*t4 + 9]);
                ad_fa2_mma_m16n8k16(s_frag[nt][0], s_frag[nt][1], s_frag[nt][2], s_frag[nt][3],
                                    a0, a1, a2, a3, b0, b1);
            }
        }
#else
        /* Exact scalar FP32 fallback for sm < 80 (same fragment positions). */
        #pragma unroll
        for (int32_t nt = 0; nt < 4; ++nt) {
            const int32_t r0  = warp * 16 + g;
            const int32_t kc0 = nt * 8 + 2 * t4;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma unroll
            for (int32_t d = 0; d < kHD; ++d) {
                const float qa = __half2float(sQ[r0][d]);
                const float qb = __half2float(sQ[r0 + 8][d]);
                const float ka = __half2float(sKV[kc0][d]);
                const float kb = __half2float(sKV[kc0 + 1][d]);
                s0 = fmaf(qa, ka, s0);
                s1 = fmaf(qa, kb, s1);
                s2 = fmaf(qb, ka, s2);
                s3 = fmaf(qb, kb, s3);
            }
            s_frag[nt][0] = s0; s_frag[nt][1] = s1; s_frag[nt][2] = s2; s_frag[nt][3] = s3;
        }
#endif

        /* ---- Scale ONCE after the ks loop + mask OOB keys (k >= N) to -1e30f ---- */
        float mt0 = -1e30f, mt1 = -1e30f;
        #pragma unroll
        for (int32_t nt = 0; nt < 4; ++nt) {
            const int32_t kc = k0 + nt * 8 + 2 * t4;
            float v0 = s_frag[nt][0] * scale_log2;
            float v1 = s_frag[nt][1] * scale_log2;
            float v2 = s_frag[nt][2] * scale_log2;
            float v3 = s_frag[nt][3] * scale_log2;
            if (kc >= N)     { v0 = -1e30f; v2 = -1e30f; }
            if (kc + 1 >= N) { v1 = -1e30f; v3 = -1e30f; }
            s_frag[nt][0] = v0; s_frag[nt][1] = v1; s_frag[nt][2] = v2; s_frag[nt][3] = v3;
            mt0 = fmaxf(mt0, fmaxf(v0, v1));
            mt1 = fmaxf(mt1, fmaxf(v2, v3));
        }
        /* Chained 4-lane butterfly max (update me BEFORE xor-2!). */
        const float sh1a = __shfl_xor_sync(0xffffffffu, mt0, 1);
        mt0 = fmaxf(mt0, sh1a);
        const float sh2a = __shfl_xor_sync(0xffffffffu, mt0, 2);
        mt0 = fmaxf(mt0, sh2a);
        const float sh1b = __shfl_xor_sync(0xffffffffu, mt1, 1);
        mt1 = fmaxf(mt1, sh1b);
        const float sh2b = __shfl_xor_sync(0xffffffffu, mt1, 2);
        mt1 = fmaxf(mt1, sh2b);

        const float m_new0 = fmaxf(m0, mt0);
        const float m_new1 = fmaxf(m1, mt1);
        const bool dead0 = (m_new0 <= -1e29f);
        const bool dead1 = (m_new1 <= -1e29f);
        const float a0r = dead0 ? 1.0f : exp2f(m0 - m_new0);
        const float a1r = dead1 ? 1.0f : exp2f(m1 - m_new1);

        #pragma unroll
        for (int32_t dt = 0; dt < kDv; ++dt) {
            o_acc[dt][0] *= a0r; o_acc[dt][1] *= a0r;
            o_acc[dt][2] *= a1r; o_acc[dt][3] *= a1r;
        }

        /* ---- P = exp2(S - m_new) -> sP (FP16) + per-row sums ---- */
        float p_sum0 = 0.0f, p_sum1 = 0.0f;
        #pragma unroll
        for (int32_t nt = 0; nt < 4; ++nt) {
            const float p0 = dead0 ? 0.0f : exp2f(s_frag[nt][0] - m_new0);
            const float p1 = dead0 ? 0.0f : exp2f(s_frag[nt][1] - m_new0);
            const float p2 = dead1 ? 0.0f : exp2f(s_frag[nt][2] - m_new1);
            const float p3 = dead1 ? 0.0f : exp2f(s_frag[nt][3] - m_new1);
            const int32_t r0 = warp * 16 + g;
            sP[r0][nt * 8 + 2 * t4]         = __float2half_rn(p0);
            sP[r0][nt * 8 + 2 * t4 + 1]     = __float2half_rn(p1);
            sP[r0 + 8][nt * 8 + 2 * t4]       = __float2half_rn(p2);
            sP[r0 + 8][nt * 8 + 2 * t4 + 1]   = __float2half_rn(p3);
            p_sum0 += p0 + p1;
            p_sum1 += p2 + p3;
        }
        /* Chained 4-lane butterfly sum (shuffled value bound to a const local!). */
        const float ps1a = __shfl_xor_sync(0xffffffffu, p_sum0, 1);
        p_sum0 += ps1a;
        const float ps2a = __shfl_xor_sync(0xffffffffu, p_sum0, 2);
        p_sum0 += ps2a;
        const float ps1b = __shfl_xor_sync(0xffffffffu, p_sum1, 1);
        p_sum1 += ps1b;
        const float ps2b = __shfl_xor_sync(0xffffffffu, p_sum1, 2);
        p_sum1 += ps2b;

        l0 = fmaf(l0, a0r, p_sum0);
        l1 = fmaf(l1, a1r, p_sum1);
        m0 = m_new0;
        m1 = m_new1;

        __syncthreads();   /* all warps done reading sKV (=K) before V overwrites it */

        /* ---- V tile -> sKV (overwrite K; direct NHWC uint4 loads) ---- */
        {
            const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
            for (int32_t idx = tid; idx < Bc * kU4; idx += 128) {
                const int32_t r  = idx / kU4;
                const int32_t c8 = idx - r * kU4;
                const int32_t kr = k0 + r;
                uint4 v = z4;
                if (kr < N) {
                    v = *reinterpret_cast<const uint4*>(
                        v_nhwc + static_cast<int64_t>(kr) * C + c_off + c8 * 8);
                }
                *reinterpret_cast<uint4*>(&sKV[r][c8 * 8]) = v;
            }
        }
        __syncthreads();

        /* ---- O += P @ V: per-warp [16 rows x kHD] mma fragments ---- */
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        #pragma unroll
        for (int32_t kt = 0; kt < 2; ++kt) {          /* Bc=32 keys -> 2 k-steps of 16 */
            const int32_t kk = kt * 16;
            #pragma unroll
            for (int32_t dt = 0; dt < kDv; ++dt) {
                const int32_t r0 = warp * 16 + g;
                const int32_t dc = dt * 8 + g;        /* B fragment head-dim column */
                const uint32_t a0 = ad_fa2_pack2(sP[r0][kk + 2*t4],         sP[r0][kk + 2*t4 + 1]);
                const uint32_t a1 = ad_fa2_pack2(sP[r0 + 8][kk + 2*t4],     sP[r0 + 8][kk + 2*t4 + 1]);
                const uint32_t a2 = ad_fa2_pack2(sP[r0][kk + 2*t4 + 8],     sP[r0][kk + 2*t4 + 9]);
                const uint32_t a3 = ad_fa2_pack2(sP[r0 + 8][kk + 2*t4 + 8], sP[r0 + 8][kk + 2*t4 + 9]);
                const uint32_t b0 = ad_fa2_pack2(sKV[kk + 2*t4][dc],        sKV[kk + 2*t4 + 1][dc]);
                const uint32_t b1 = ad_fa2_pack2(sKV[kk + 2*t4 + 8][dc],    sKV[kk + 2*t4 + 9][dc]);
                ad_fa2_mma_m16n8k16(o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
                                    a0, a1, a2, a3, b0, b1);
            }
        }
#else
        /* Exact scalar FP32 fallback for sm < 80 (same fragment positions). */
        #pragma unroll
        for (int32_t dt = 0; dt < kDv; ++dt) {
            const int32_t r0 = warp * 16 + g;
            const int32_t oc = dt * 8 + 2 * t4;       /* O fragment head-dim columns */
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma unroll
            for (int32_t k = 0; k < Bc; ++k) {
                const float pa = __half2float(sP[r0][k]);
                const float pb = __half2float(sP[r0 + 8][k]);
                const float va = __half2float(sKV[k][oc]);
                const float vb = __half2float(sKV[k][oc + 1]);
                s0 = fmaf(pa, va, s0);
                s1 = fmaf(pa, vb, s1);
                s2 = fmaf(pb, va, s2);
                s3 = fmaf(pb, vb, s3);
            }
            o_acc[dt][0] += s0; o_acc[dt][1] += s1; o_acc[dt][2] += s2; o_acc[dt][3] += s3;
        }
#endif
        __syncthreads();   /* all warps done reading sKV (=V) before next K overwrites it */
    }

    /* ---- Finalize: O / l per fragment row, clamp + finite guard, NHWC-direct store ---- */
    #pragma unroll
    for (int32_t dt = 0; dt < kDv; ++dt) {
        const int32_t oc = dt * 8 + 2 * t4;
        const int32_t ra = q0 + warp * 16 + g;
        const int32_t rb = ra + 8;
        const float inv0 = (l0 > 0.0f && isfinite(l0)) ? (1.0f / l0) : 0.0f;
        const float inv1 = (l1 > 0.0f && isfinite(l1)) ? (1.0f / l1) : 0.0f;
        if (ra < N) {
            float va = o_acc[dt][0] * inv0;
            float vb = o_acc[dt][1] * inv0;
            if (!isfinite(va)) va = 0.0f;
            if (!isfinite(vb)) vb = 0.0f;
            o_nhwc[static_cast<int64_t>(ra) * C + c_off + oc]     = __float2half_rn(ad_clamp_f16(va));
            o_nhwc[static_cast<int64_t>(ra) * C + c_off + oc + 1] = __float2half_rn(ad_clamp_f16(vb));
        }
        if (rb < N) {
            float va = o_acc[dt][2] * inv1;
            float vb = o_acc[dt][3] * inv1;
            if (!isfinite(va)) va = 0.0f;
            if (!isfinite(vb)) vb = 0.0f;
            o_nhwc[static_cast<int64_t>(rb) * C + c_off + oc]     = __float2half_rn(ad_clamp_f16(va));
            o_nhwc[static_cast<int64_t>(rb) * C + c_off + oc + 1] = __float2half_rn(ad_clamp_f16(vb));
        }
    }
}

/* Explicit instantiations: kHD == 32 (attention_heads=8 @ sc0=256) AND kHD == 64
 * (attention_heads=4 @ sc0=256). Any other hd falls through to the legacy path. */
template __global__ void ad_cross_attn_fa2_sol_kernel<32>(
    const __half*, const __half*, const __half*, __half*, int32_t, int32_t);
template __global__ void ad_cross_attn_fa2_sol_kernel<64>(
    const __half*, const __half*, const __half*, __half*, int32_t, int32_t);

/* ============================================================================
 * FD-W30f: Exact 0-BIT-DIFF overlapped-halo SMEM multi-step fused MLFE level kernel.
 * One CTA fuses bilinear upsample + 2*kIters red-black Gauss-Seidel half-steps +
 * (optionally kFinalize) the full finalize ladder for a TX x TY core tile. Static
 * SMEM holds packed half4 uint2 tiles so intermediate FP16 rounding is bit-for-bit
 * identical to the legacy global F_cur/B_cur write-back ladder. The H_RAD = 2*kIters
 * halo keeps the dependence cone of every core pixel inside the tile, and the
 * onion-peel shrinking active box (margin m = step + 1) reproduces the exact legacy
 * update order -> EXACT 0-BIT-DIFF vs the verbatim legacy ladder.
 * ============================================================================ */
template <bool kOverhang, bool kFinalize, int32_t kIters>
static __global__ void __launch_bounds__(256, 2) ad_mlfe_level_fused_kernel(
    const uint2* __restrict__ I_cur,
    const uint2* __restrict__ F_prev,
    const uint2* __restrict__ B_prev,
    uint2* F_cur,
    uint2* B_cur,
    const uint16_t* orig_rgba,
    uint16_t* out_rgba,
    uint16_t* __restrict__ out_bg_rgb,
    int32_t w, int32_t h, int32_t pw, int32_t ph,
    float reg_eps, float grad_w, float solid_thresh, float omega,
    int32_t out_is_srgb)
{
    constexpr int32_t H_RAD  = (kIters == 1) ? 2 : 4;
    constexpr int32_t TX     = 32;
    constexpr int32_t TY     = 16;
    constexpr int32_t SW     = TX + 2 * H_RAD;   /* 36 (kIters=1) / 40 (kIters=2) */
    constexpr int32_t SH     = TY + 2 * H_RAD;   /* 20 / 24 */
    constexpr int32_t SW_PAD = SW + 1;           /* 37 / 41 padded stride */

    __shared__ uint2 s_I[SH][SW_PAD];            /* 17,760 B total (kIters=1) */
    __shared__ uint2 s_F[SH][SW_PAD];            /* 23,616 B total (kIters=2) */
    __shared__ uint2 s_B[SH][SW_PAD];

    const int32_t x0 = static_cast<int32_t>(blockIdx.x) * TX;
    const int32_t y0 = static_cast<int32_t>(blockIdx.y) * TY;

    /* Cooperative overlapped-halo tile load (all 256 threads). */
    for (int32_t idx = static_cast<int32_t>(threadIdx.x); idx < SW * SH; idx += 256) {
        const int32_t ly = idx / SW;
        const int32_t lx = idx - ly * SW;
        const int32_t gx = x0 - H_RAD + lx;
        const int32_t gy = y0 - H_RAD + ly;
        if (gx >= 0 && gx < w && gy >= 0 && gy < h) {
            s_I[ly][lx] = __ldg(&I_cur[static_cast<int64_t>(gy) * w + gx]);
            const float fx = ((static_cast<float>(gx) + 0.5f) * 0.5f) - 0.5f;
            const float fy = ((static_cast<float>(gy) + 0.5f) * 0.5f) - 0.5f;
            const float4 fv = ad_sample_bilinear_h4(F_prev, pw, ph, fx, fy);
            const float4 bv = ad_sample_bilinear_h4(B_prev, pw, ph, fx, fy);
            s_F[ly][lx] = ad_pack_h4(fv.x, fv.y, fv.z, 0.0f);
            s_B[ly][lx] = ad_pack_h4(bv.x, bv.y, bv.z, 0.0f);
        } else {
            const uint2 z = make_uint2(0u, 0u);
            s_I[ly][lx] = z; s_F[ly][lx] = z; s_B[ly][lx] = z;
        }
    }
    __syncthreads();

    /* 2*kIters red-black Gauss-Seidel half-steps with onion-peel shrinking active box:
     * at half-step `step` the active box excludes `m = step + 1` pixels from every edge,
     * so the core tile is updated last with fully-converged halo neighbors. Neighbor order
     * (left, right, up, down) and global bounds checks mirror ad_mlfe_rb_step_kernel exactly. */
    #pragma unroll
    for (int32_t step = 0; step < 2 * kIters; ++step) {
        const int32_t par = step & 1;
        const int32_t m   = step + 1;
        const int32_t aw  = SW - 2 * m;   /* always even: SW is even and 2*m is even */
        const int32_t ah  = SH - 2 * m;
        const int32_t ahw = aw >> 1;      /* exactly aw/2 active columns per row -> zero idle lanes */
        for (int32_t idx = static_cast<int32_t>(threadIdx.x); idx < ah * ahw; idx += 256) {
            const int32_t ly = m + idx / ahw;
            const int32_t k  = idx - (idx / ahw) * ahw;
            const int32_t gy = y0 - H_RAD + ly;
            /* First active lx >= m: parity of lx so that ((x0 - H_RAD + lx) + gy) & 1 == par,
             * then stride 2 across the row (RB half-steps update independent same-parity
             * pixels, so iteration order within a step never changes the bits). */
            const int32_t req = (par ^ ((x0 - H_RAD) & 1) ^ (gy & 1)) & 1;
            int32_t lx = m + ((req ^ (m & 1)) & 1);
            lx += 2 * k;
            const int32_t gx = x0 - H_RAD + lx;
            if (gx >= 0 && gx < w && gy >= 0 && gy < h) {
                const float4 iv = ad_unpack_h4(s_I[ly][lx]);
                const float a = iv.w;
                float s = 0.f, sFr = 0.f, sFg = 0.f, sFb = 0.f, sBr = 0.f, sBg = 0.f, sBb = 0.f;
                auto add_nb = [&](int32_t nlx, int32_t nly) {
                    const float an = ad_unpack_h4(s_I[nly][nlx]).w;
                    const float da = fmaf(grad_w, fabsf(a - an), reg_eps);
                    const float4 fn = ad_unpack_h4(s_F[nly][nlx]);
                    const float4 bn = ad_unpack_h4(s_B[nly][nlx]);
                    s += da;
                    sFr = fmaf(da, fn.x, sFr);
                    sFg = fmaf(da, fn.y, sFg);
                    sFb = fmaf(da, fn.z, sFb);
                    sBr = fmaf(da, bn.x, sBr);
                    sBg = fmaf(da, bn.y, sBg);
                    sBb = fmaf(da, bn.z, sBb);
                };
                if (gx > 0)     add_nb(lx - 1, ly);
                if (gx + 1 < w) add_nb(lx + 1, ly);
                if (gy > 0)     add_nb(lx, ly - 1);
                if (gy + 1 < h) add_nb(lx, ly + 1);
                float cFr = 0.f, cFg = 0.f, cFb = 0.f, cBr = 0.f, cBg = 0.f, cBb = 0.f;
                if (omega != 1.0f) {
                    const float4 cf = ad_unpack_h4(s_F[ly][lx]);
                    const float4 cb = ad_unpack_h4(s_B[ly][lx]);
                    cFr = cf.x; cFg = cf.y; cFb = cf.z;
                    cBr = cb.x; cBg = cb.y; cBb = cb.z;
                }
                float oFr, oFg, oFb, oBr, oBg, oBb;
                ad_mlfe_solve_pixel<kOverhang>(
                    iv.x, iv.y, iv.z, a,
                    s, sFr, sFg, sFb, sBr, sBg, sBb,
                    cFr, cFg, cFb, cBr, cBg, cBb,
                    solid_thresh, omega, oFr, oFg, oFb, oBr, oBg, oBb);
                s_F[ly][lx] = ad_pack_h4(oFr, oFg, oFb, 0.0f);
                s_B[ly][lx] = ad_pack_h4(oBr, oBg, oBb, 0.0f);
            }
        }
        __syncthreads();
    }

    /* Write-out of the TX x TY core tile (all 256 threads). */
    for (int32_t idx = static_cast<int32_t>(threadIdx.x); idx < TX * TY; idx += 256) {
        const int32_t cy = idx >> 5;
        const int32_t cx = idx & 31;
        const int32_t gx = x0 + cx;
        const int32_t gy = y0 + cy;
        if (gx < w && gy < h) {
            const int32_t lx = cx + H_RAD;
            const int32_t ly = cy + H_RAD;
            const int64_t i  = static_cast<int64_t>(gy) * w + gx;
            if constexpr (!kFinalize) {
                /* 100% coalesced contiguous writes (identical bits to legacy F_cur/B_cur). */
                F_cur[i] = s_F[ly][lx];
                B_cur[i] = s_B[ly][lx];
            } else {
                /* Inline EXACT ad_mlfe_finalize_kernel logic for pixel i straight from SMEM.
                 * NO __restrict__ on orig_rgba/out_rgba so in-place orig_rgba == out_rgba is
                 * 100% safe and 0-bit-diff. */
                const uint2 fu = s_F[ly][lx];
                const uint2 bu = s_B[ly][lx];
                const int64_t o4 = i * 4LL;
                uint16_t u0, u1, u2, ua;
                if ((((uintptr_t)orig_rgba & 7u) == 0u)) {
                    const uint2 raw = reinterpret_cast<const uint2*>(orig_rgba)[i];
                    u0 = static_cast<uint16_t>(raw.x & 0xFFFFu);
                    u1 = static_cast<uint16_t>(raw.x >> 16);
                    u2 = static_cast<uint16_t>(raw.y & 0xFFFFu);
                    ua = static_cast<uint16_t>(raw.y >> 16);
                } else {
                    u0 = orig_rgba[o4 + 0]; u1 = orig_rgba[o4 + 1];
                    u2 = orig_rgba[o4 + 2]; ua = orig_rgba[o4 + 3];
                }
                __half ha; memcpy(&ha, &ua, 2);
                const float a = ad_clamp01(__half2float(ha));
                if (a >= solid_thresh) {
                    /* 0-ULP lossless solid interior passthrough. */
                    if ((((uintptr_t)out_rgba & 7u) == 0u)) {
                        uint2 raw;
                        raw.x = static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16);
                        raw.y = static_cast<uint32_t>(u2) | (static_cast<uint32_t>(ua) << 16);
                        reinterpret_cast<uint2*>(out_rgba)[i] = raw;
                    } else {
                        out_rgba[o4 + 0] = u0; out_rgba[o4 + 1] = u1;
                        out_rgba[o4 + 2] = u2; out_rgba[o4 + 3] = ua;
                    }
                } else {
                    const float4 fv = ad_unpack_h4(fu);
                    float r = ad_clamp01(fv.x), g = ad_clamp01(fv.y), b = ad_clamp01(fv.z);
                    if (out_is_srgb) {
                        r = ad_linear_to_srgb(r);
                        g = ad_linear_to_srgb(g);
                        b = ad_linear_to_srgb(b);
                    }
                    const uint16_t v0 = ad_store_f16(r);
                    const uint16_t v1 = ad_store_f16(g);
                    const uint16_t v2 = ad_store_f16(b);
                    if ((((uintptr_t)out_rgba & 7u) == 0u)) {
                        uint2 raw;
                        raw.x = static_cast<uint32_t>(v0) | (static_cast<uint32_t>(v1) << 16);
                        raw.y = static_cast<uint32_t>(v2) | (static_cast<uint32_t>(ua) << 16);
                        reinterpret_cast<uint2*>(out_rgba)[i] = raw;
                    } else {
                        out_rgba[o4 + 0] = v0; out_rgba[o4 + 1] = v1;
                        out_rgba[o4 + 2] = v2; out_rgba[o4 + 3] = ua;
                    }
                }
                if (out_bg_rgb != nullptr) {
                    const int64_t o3 = i * 3LL;
                    if (a <= 1e-4f) {
                        out_bg_rgb[o3 + 0] = u0;
                        out_bg_rgb[o3 + 1] = u1;
                        out_bg_rgb[o3 + 2] = u2;
                    } else {
                        const float4 bv = ad_unpack_h4(bu);
                        float r = ad_clamp01(bv.x), g = ad_clamp01(bv.y), b = ad_clamp01(bv.z);
                        if (out_is_srgb) {
                            r = ad_linear_to_srgb(r);
                            g = ad_linear_to_srgb(g);
                            b = ad_linear_to_srgb(b);
                        }
                        out_bg_rgb[o3 + 0] = ad_store_f16(r);
                        out_bg_rgb[o3 + 1] = ad_store_f16(g);
                        out_bg_rgb[o3 + 2] = ad_store_f16(b);
                    }
                }
            }
        }
    }
    (void)F_cur; (void)B_cur;      /* unused when kFinalize */
    (void)orig_rgba; (void)out_rgba; (void)out_bg_rgb; (void)out_is_srgb; /* unused when !kFinalize */
}

struct fdit_alpha_decoder {
    FditAlphaDecoderInfo info{};
    cublasLtHandle_t lt = nullptr;
    DevBuf lt_ws;
    std::vector<void*> allocs;
    std::unordered_map<LtGemmKey, CachedLtPlan, LtGemmKeyHash> lt_cache;

    /* Persistent scratch arena (grown lazily, freed in ~fdit_alpha_decoder -> [0,0,0] B leak!) */
    DevBuf s_a, s_b, s_c, s_rank, s_col, s_pad_out, s_tap_f16, s_tap_stage, s_score;
    DevBuf s_q, s_k, s_v, s_rn, s_gn_part;
    DevBuf s_qh, s_kh, s_vht, s_attn_s, s_attn_p;

    ConvW init_proj;
    GnW   init_norm;
    ConvW init_spatial;
    MidStageW mid;
    UpStageW up[4];
    ConvW head_in;
    ResBlkW head_blk[2];
    ConvW head_out;

    ~fdit_alpha_decoder() {
        for (auto& kv : lt_cache) kv.second.destroy();
        lt_cache.clear();
        s_a.reset(); s_b.reset(); s_c.reset(); s_rank.reset(); s_col.reset();
        s_pad_out.reset(); s_tap_f16.reset(); s_tap_stage.reset(); s_score.reset();
        s_q.reset(); s_k.reset(); s_v.reset(); s_rn.reset(); s_gn_part.reset();
        s_qh.reset(); s_kh.reset(); s_vht.reset(); s_attn_s.reset(); s_attn_p.reset();
        for (void* p : allocs) {
            if (p) (void)cudaFree(p);
        }
        allocs.clear();
        lt_ws.reset();
        if (lt) { (void)cublasLtDestroy(lt); lt = nullptr; }
    }
};

namespace {

/* Row-major C[M, N] = alpha * A[M, K] @ B^T[K, N] + beta * C[M, N] (+ optional fused bias_f16[N]).
 * A: FP16 [M, K], B: FP16 [N, K], C: FP16 (or FP32 if out_f32=true) [M, N], compute: CUBLAS_COMPUTE_32F.
 * Sets *out_bias_fused=true if CUBLASLT_EPILOGUE_BIAS fused bias_f16 inside the GEMM epilogue. */
static cudaError_t hgemm_nt_rm_cached(
    fdit_alpha_decoder* dec,
    const __half* A, const __half* B, void* C,
    int32_t M, int32_t N, int32_t K,
    float alpha, float beta, bool out_f32, cudaStream_t stream,
    const __half* bias_f16 = nullptr, bool* out_bias_fused = nullptr)
{
    const bool want_bias = (bias_f16 != nullptr && !out_f32);
    const int32_t flags = (out_f32 ? 1 : 0) | (want_bias ? 2 : 0);
    const LtGemmKey key{M, N, K, flags};
    auto it = dec->lt_cache.find(key);
    if (it == dec->lt_cache.end()) {
        CachedLtPlan plan;
        cublasOperation_t opT = CUBLAS_OP_T;
        cublasOperation_t opN = CUBLAS_OP_N;
        const cudaDataType_t c_type = out_f32 ? CUDA_R_32F : CUDA_R_16F;
        cublasLtMatmulPreference_t pref = nullptr;
        const size_t ws_b = dec->lt_ws.bytes;
        bool ok =
            cublasLtMatmulDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&plan.layB, CUDA_R_16F, K, N, K) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&plan.layA, CUDA_R_16F, K, M, K) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&plan.layC, c_type, N, M, N) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_b, sizeof(ws_b)) == CUBLAS_STATUS_SUCCESS;
        if (ok && want_bias) {
            cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_BIAS;
            cudaDataType_t btype = CUDA_R_16F;
            const void* bp = static_cast<const void*>(bias_f16);
            if (cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi)) == CUBLAS_STATUS_SUCCESS) {
                if (cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &btype, sizeof(btype)) == CUBLAS_STATUS_SUCCESS &&
                    cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bp, sizeof(bp)) == CUBLAS_STATUS_SUCCESS) {
                    cublasLtMatmulHeuristicResult_t res{};
                    int returned = 0;
                    if (cublasLtMatmulAlgoGetHeuristic(
                            dec->lt, plan.desc, plan.layB, plan.layA, plan.layC, plan.layC, pref, 1, &res, &returned) == CUBLAS_STATUS_SUCCESS &&
                        returned > 0) {
                        plan.algo = res.algo;
                        plan.has_algo = true;
                        plan.has_bias = true;
                    }
                }
                if (!plan.has_bias) {
                    cublasLtEpilogue_t def_epi = CUBLASLT_EPILOGUE_DEFAULT;
                    (void)cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &def_epi, sizeof(def_epi));
                }
            }
        }
        if (ok && !plan.has_algo) {
            cublasLtMatmulHeuristicResult_t res{};
            int returned = 0;
            cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(
                dec->lt, plan.desc, plan.layB, plan.layA, plan.layC, plan.layC, pref, 1, &res, &returned);
            if (hs == CUBLAS_STATUS_SUCCESS && returned > 0) {
                plan.algo = res.algo;
                plan.has_algo = true;
            } else {
                ok = false;
            }
        }
        if (pref) (void)cublasLtMatmulPreferenceDestroy(pref);
        if (!ok) {
            plan.destroy();
            return cudaErrorNotSupported;
        }
        try {
            it = dec->lt_cache.emplace(key, plan).first;
        } catch (...) {
            plan.destroy();
            throw;
        }
    }
    CachedLtPlan& p = it->second;
    if (p.has_bias) {
        const void* bp = static_cast<const void*>(bias_f16);
        if (cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bp, sizeof(bp)) != CUBLAS_STATUS_SUCCESS) {
            return cudaErrorUnknown;
        }
    }
    if (out_bias_fused) *out_bias_fused = p.has_bias;
    cublasStatus_t st = cublasLtMatmul(
        dec->lt, p.desc, &alpha, B, p.layB, A, p.layA, &beta,
        C, p.layC, C, p.layC, &p.algo, dec->lt_ws.ptr, dec->lt_ws.bytes, stream);
    return (st == CUBLAS_STATUS_SUCCESS) ? cudaSuccess : cudaErrorUnknown;
}

static bool fetch_tensor_f32_host(
    fdit_alpha_decoder* dec,
    const fdit::MappedFile& mf, uint64_t data_base,
    const std::unordered_map<std::string, fdit::StTensorInfo>& tmap,
    const std::string& key, std::initializer_list<int64_t> exp_shape,
    std::vector<float>& out_hv)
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
    if (!convert_tensor_to_f32_host(mf.data + data_base + it->second.begin, it->second.dtype,
                                    static_cast<size_t>(n), out_hv)) {
        return false;
    }
    dec->info.num_tensors_loaded++;
    return true;
}

static bool upload_f32(
    fdit_alpha_decoder* dec,
    const fdit::MappedFile& mf, uint64_t data_base,
    const std::unordered_map<std::string, fdit::StTensorInfo>& tmap,
    const std::string& key, std::initializer_list<int64_t> exp_shape,
    float** out_ptr, float* out_scalar = nullptr)
{
    std::vector<float> hv;
    if (!fetch_tensor_f32_host(dec, mf, data_base, tmap, key, exp_shape, hv)) return false;
    if (out_scalar) {
        if (hv.size() != 1u) return false;
        *out_scalar = hv[0];
        return true;
    }
    float* dp = nullptr;
    const size_t nb = hv.size() * sizeof(float);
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

/* Reorder conv weights [Co, Ci, k, k] -> FP16 NHWC [co_pad, k, k, Ci] (pad Co to mult of 8 for TC!). */
static bool load_conv(
    fdit_alpha_decoder* d, const fdit::MappedFile& mf, uint64_t db,
    const std::unordered_map<std::string, fdit::StTensorInfo>& tm,
    const std::string& stem, int32_t co, int32_t ci, int32_t k, bool has_bias, bool is_3d, ConvW& out)
{
    out.co = co;
    out.co_pad = (co + 7) & ~7;
    out.ci = ci;
    out.k = k;
    std::vector<float> hv;
    const bool w_ok = is_3d
        ? fetch_tensor_f32_host(d, mf, db, tm, stem + ".weight",
                                {static_cast<int64_t>(co), static_cast<int64_t>(ci), 1LL,
                                 static_cast<int64_t>(k), static_cast<int64_t>(k)}, hv)
        : fetch_tensor_f32_host(d, mf, db, tm, stem + ".weight",
                                {static_cast<int64_t>(co), static_cast<int64_t>(ci),
                                 static_cast<int64_t>(k), static_cast<int64_t>(k)}, hv);
    if (!w_ok) return false;

    const int32_t kk = k * k;
    const int32_t K = kk * ci;
    std::vector<uint16_t> h_f16(static_cast<size_t>(out.co_pad) * static_cast<size_t>(K), 0u);
    for (int32_t oc = 0; oc < co; ++oc) {
        const float* s_oc = hv.data() + static_cast<size_t>(oc) * static_cast<size_t>(K);
        uint16_t* d_oc = h_f16.data() + static_cast<size_t>(oc) * static_cast<size_t>(K);
        if (kk == 1) {
            for (int32_t ic = 0; ic < ci; ++ic) d_oc[ic] = f32_to_f16_host(s_oc[ic]);
        } else {
            for (int32_t tap = 0; tap < kk; ++tap) {
                uint16_t* d_t = d_oc + static_cast<size_t>(tap) * static_cast<size_t>(ci);
                for (int32_t ic = 0; ic < ci; ++ic) {
                    d_t[ic] = f32_to_f16_host(s_oc[static_cast<size_t>(ic) * kk + tap]);
                }
            }
        }
    }
    __half* dp = nullptr;
    const size_t nb = h_f16.size() * sizeof(uint16_t);
    if (cudaMalloc(&dp, nb) != cudaSuccess) { (void)cudaGetLastError(); return false; }
    if (cudaMemcpy(dp, h_f16.data(), nb, cudaMemcpyHostToDevice) != cudaSuccess) {
        (void)cudaFree(dp);
        return false;
    }
    d->allocs.push_back(dp);
    d->info.weights_vram_bytes += nb;
    out.w_f16 = dp;

    if (has_bias) {
        std::vector<float> hb;
        if (!fetch_tensor_f32_host(d, mf, db, tm, stem + ".bias", {static_cast<int64_t>(co)}, hb)) return false;
        float* db_f32 = nullptr;
        const size_t nbf = hb.size() * sizeof(float);
        if (cudaMalloc(&db_f32, nbf) != cudaSuccess) { (void)cudaGetLastError(); return false; }
        if (cudaMemcpy(db_f32, hb.data(), nbf, cudaMemcpyHostToDevice) != cudaSuccess) {
            (void)cudaFree(db_f32);
            return false;
        }
        d->allocs.push_back(db_f32);
        d->info.weights_vram_bytes += nbf;
        out.b = db_f32;

        std::vector<uint16_t> hb16(static_cast<size_t>(out.co_pad), 0u);
        for (int32_t oc = 0; oc < co; ++oc) hb16[static_cast<size_t>(oc)] = f32_to_f16_host(hb[static_cast<size_t>(oc)]);
        __half* db_f16 = nullptr;
        const size_t nbh = hb16.size() * sizeof(uint16_t);
        if (cudaMalloc(&db_f16, nbh) != cudaSuccess) { (void)cudaGetLastError(); return false; }
        if (cudaMemcpy(db_f16, hb16.data(), nbh, cudaMemcpyHostToDevice) != cudaSuccess) {
            (void)cudaFree(db_f16);
            return false;
        }
        d->allocs.push_back(db_f16);
        d->info.weights_vram_bytes += nbh;
        out.b_f16 = db_f16;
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

template <bool kSilu>
static void run_gn_nhwc(
    fdit_alpha_decoder* dec, const GnW& gn,
    const __half* x, __half* y, int32_t HW, cudaStream_t stream)
{
    const int32_t C = gn.c;
    const int32_t G = group_count(C);
    const int32_t n_slices = std::min(kGnMaxSlices, std::max(1, (HW + 511) / 512));
    ChanStats* part = static_cast<ChanStats*>(dec->s_gn_part.ptr);
    if (C <= 512 && G <= 32) {
        const uint32_t bdim = static_cast<uint32_t>((C + 31) & ~31);
        ad_gn_nhwc_stats_coal_f16_kernel<<<static_cast<uint32_t>(n_slices), bdim, 0, stream>>>(
            x, part, C, HW, G, n_slices);
        const uint32_t ga = static_cast<uint32_t>(std::min<int32_t>(std::max(1, (HW + 15) / 16), 2048));
        ad_gn_nhwc_apply_coal_f16_kernel<kSilu><<<ga, bdim, 0, stream>>>(
            x, part, gn.w, gn.b, y, C, HW, G, n_slices, kGnEps);
    } else {
        ad_gn_nhwc_stats_f16_kernel<<<dim3(static_cast<uint32_t>(n_slices), static_cast<uint32_t>(G)), 256, 0, stream>>>(
            x, part, C, HW, G, n_slices);
        const uint32_t gx = static_cast<uint32_t>(std::min<int32_t>((HW + 255) / 256, 2048));
        ad_gn_nhwc_apply_f16_kernel<kSilu><<<dim3(gx, static_cast<uint32_t>(G)), 256, 0, stream>>>(
            x, part, gn.w, gn.b, y, C, HW, G, n_slices, kGnEps);
    }
}

static inline void launch_im2col_3x3_nhwc(
    const __half* x, int32_t ci, int32_t H, int32_t W,
    int32_t p0, int32_t np, __half* col, cudaStream_t stream)
{
    if ((ci & 7) == 0) {
        const int32_t ci8 = ci >> 3;
        if (ci8 <= 16) {
            const uint32_t gc = static_cast<uint32_t>((np + 7) / 8);
            ad_im2col_3x3_nhwc_f16_vec8_kernel<16><<<gc, 128, 0, stream>>>(x, ci, H, W, p0, np, col);
        } else {
            const uint32_t gc = static_cast<uint32_t>((np + 3) / 4);
            ad_im2col_3x3_nhwc_f16_vec8_kernel<32><<<gc, 128, 0, stream>>>(x, ci, H, W, p0, np, col);
        }
    } else {
        const int64_t tot = static_cast<int64_t>(np) * (ci * 9);
        const uint32_t gc = static_cast<uint32_t>(std::min<int64_t>((tot + 255) / 256, 65535));
        ad_im2col_3x3_nhwc_f16_scalar_kernel<<<gc, 256, 0, stream>>>(x, ci, H, W, p0, np, col);
    }
}

static cudaError_t run_conv_nhwc(
    fdit_alpha_decoder* dec, const ConvW& cw,
    const __half* x, __half* y, int32_t H, int32_t W,
    float scale, bool accumulate, cudaStream_t stream)
{
    const int32_t HW = H * W;
    const bool is_padded = (cw.co != cw.co_pad);
    const float beta = accumulate ? 1.0f : 0.0f;
    const __half* fuse_bias = (scale == 1.0f && cw.b_f16 != nullptr) ? cw.b_f16 : nullptr;

    if (cw.k == 1) {
        if (!is_padded) {
            bool fused = false;
            cudaError_t e = hgemm_nt_rm_cached(
                dec, x, cw.w_f16, y, HW, cw.co, cw.ci, scale, beta, false, stream, fuse_bias, &fused);
            if (e != cudaSuccess) return e;
            if (cw.b != nullptr && !fused) {
                const int64_t tot = static_cast<int64_t>(HW) * cw.co;
                uint32_t g = static_cast<uint32_t>(std::min<int64_t>((tot + 255) / 256, 65535));
                ad_add_bias_nhwc_f16_kernel<<<g, 256, 0, stream>>>(y, cw.b, cw.co, HW, scale);
            }
            return cudaGetLastError();
        }
        __half* pad_buf = static_cast<__half*>(dec->s_pad_out.ptr);
        for (int32_t p0 = 0; p0 < HW; p0 += kIm2ColMaxRows) {
            const int32_t np = std::min(kIm2ColMaxRows, HW - p0);
            cudaError_t e = hgemm_nt_rm_cached(
                dec, x + static_cast<size_t>(p0) * cw.ci, cw.w_f16, pad_buf,
                np, cw.co_pad, cw.ci, scale, 0.0f, false, stream);
            if (e != cudaSuccess) return e;
            const int64_t tot = static_cast<int64_t>(np) * cw.co;
            uint32_t g = static_cast<uint32_t>(std::min<int64_t>((tot + 255) / 256, 65535));
            ad_extract_nhwc_f16_kernel<<<g, 256, 0, stream>>>(
                pad_buf, cw.b, y + static_cast<size_t>(p0) * cw.co,
                cw.co, cw.co_pad, np, scale, accumulate ? 1 : 0);
        }
        return cudaGetLastError();
    }

    /* L2-resident 3x3 pad=1 chunked vectorized NHWC im2col + fused-bias FP16 Tensor Core GEMM */
    __half* col = static_cast<__half*>(dec->s_col.ptr);
    __half* pad_buf = static_cast<__half*>(dec->s_pad_out.ptr);
    const int32_t K = cw.ci * 9;
    const int32_t chunk_r = im2col_chunk_rows(cw.ci);
    for (int32_t p0 = 0; p0 < HW; p0 += chunk_r) {
        const int32_t np = std::min(chunk_r, HW - p0);
        launch_im2col_3x3_nhwc(x, cw.ci, H, W, p0, np, col, stream);
        __half* y_slice = y + static_cast<size_t>(p0) * cw.co;
        if (!is_padded) {
            bool fused = false;
            cudaError_t e = hgemm_nt_rm_cached(
                dec, col, cw.w_f16, y_slice, np, cw.co, K, scale, beta, false, stream, fuse_bias, &fused);
            if (e != cudaSuccess) return e;
            if (cw.b != nullptr && !fused) {
                const int64_t tot = static_cast<int64_t>(np) * cw.co;
                uint32_t g = static_cast<uint32_t>(std::min<int64_t>((tot + 255) / 256, 65535));
                ad_add_bias_nhwc_f16_kernel<<<g, 256, 0, stream>>>(y_slice, cw.b, cw.co, np, scale);
            }
        } else {
            cudaError_t e = hgemm_nt_rm_cached(
                dec, col, cw.w_f16, pad_buf, np, cw.co_pad, K, scale, 0.0f, false, stream);
            if (e != cudaSuccess) return e;
            const int64_t tot = static_cast<int64_t>(np) * cw.co;
            uint32_t g = static_cast<uint32_t>(std::min<int64_t>((tot + 255) / 256, 65535));
            ad_extract_nhwc_f16_kernel<<<g, 256, 0, stream>>>(
                pad_buf, cw.b, y_slice, cw.co, cw.co_pad, np, scale, accumulate ? 1 : 0);
        }
    }
    return cudaGetLastError();
}

/* Final 3x3 conv (Co == 1) outputting full FP32 score via padded N=8 Tensor Core GEMM. */
static cudaError_t run_head_out_f32(
    fdit_alpha_decoder* dec, const ConvW& cw,
    const __half* x, float* dst_score_f32, int32_t H, int32_t W, cudaStream_t stream)
{
    const int32_t HW = H * W;
    __half* col = static_cast<__half*>(dec->s_col.ptr);
    float* pad_f32 = static_cast<float*>(dec->s_pad_out.ptr);
    const int32_t K = cw.ci * 9;
    const int32_t chunk_r = im2col_chunk_rows(cw.ci);
    for (int32_t p0 = 0; p0 < HW; p0 += chunk_r) {
        const int32_t np = std::min(chunk_r, HW - p0);
        launch_im2col_3x3_nhwc(x, cw.ci, H, W, p0, np, col, stream);
        cudaError_t e = hgemm_nt_rm_cached(
            dec, col, cw.w_f16, pad_f32, np, cw.co_pad, K, 1.0f, 0.0f, true, stream);
        if (e != cudaSuccess) return e;
        uint32_t go = static_cast<uint32_t>(std::min<int64_t>((static_cast<int64_t>(np) + 255) / 256, 65535));
        ad_extract_score_col0_f32_kernel<<<go, 256, 0, stream>>>(
            pad_f32, cw.b, dst_score_f32 + p0, cw.co_pad, np);
    }
    return cudaGetLastError();
}

static cudaError_t run_resblk_inplace_nhwc(
    fdit_alpha_decoder* dec, const ResBlkW& rb,
    __half* x, __half* tmp_a, __half* tmp_b,
    int32_t H, int32_t W, cudaStream_t stream)
{
    const int32_t HW = H * W;
    run_gn_nhwc<true>(dec, rb.n1, x, tmp_a, HW, stream);
    cudaError_t e = run_conv_nhwc(dec, rb.c1, tmp_a, tmp_b, H, W, 1.0f, false, stream);
    if (e != cudaSuccess) return e;
    run_gn_nhwc<true>(dec, rb.n2, tmp_b, tmp_a, HW, stream);
    return run_conv_nhwc(dec, rb.c2, tmp_a, x, H, W, 1.0f, true, stream);
}

static cudaError_t run_locon_inject_nhwc(
    fdit_alpha_decoder* dec, const LoConW& lc,
    const __half* rgb_nhwc, __half* alpha, __half* rank_tmp,
    int32_t H, int32_t W, float scale, cudaStream_t stream)
{
    cudaError_t e = run_conv_nhwc(dec, lc.a, rgb_nhwc, rank_tmp, H, W, 1.0f, false, stream);
    if (e != cudaSuccess) return e;
    return run_conv_nhwc(dec, lc.b, rank_tmp, alpha, H, W, scale, true, stream);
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
        dec->info.injection_alpha = (std::isfinite(injection_alpha) && injection_alpha > 0.0f)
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
        const int32_t rc = dec->info.rgb_conv_in_ch;
        const int32_t H0 = base_h,     W0 = base_w;
        const int32_t H1 = base_h * 2, W1 = base_w * 2;
        const int32_t H2 = base_h * 4, W2 = base_w * 4;
        const int32_t H3 = base_h * 8, W3 = base_w * 8;
        const size_t px0 = static_cast<size_t>(H0) * static_cast<size_t>(W0);
        const size_t px1 = static_cast<size_t>(H1) * static_cast<size_t>(W1);
        const size_t px2 = static_cast<size_t>(H2) * static_cast<size_t>(W2);
        const size_t full_px = static_cast<size_t>(H3) * static_cast<size_t>(W3);
        const size_t out_bytes = full_px * sizeof(float);
        if (out_alpha_f32 && out_score_f32 &&
            ptr_ranges_overlap(out_alpha_f32, out_bytes, out_score_f32, out_bytes)) {
            return -2;
        }

        /* Ensure persistent FP16 NHWC scratch arena (zero per-call cudaMalloc in steady state!). */
        const size_t feat_elems = std::max({
            static_cast<size_t>(sc[0]) * px0,
            static_cast<size_t>(sc[1]) * px1,
            static_cast<size_t>(sc[2]) * px2,
            static_cast<size_t>(std::max({sc[3], sc[4], hc})) * full_px,
        });
        auto col_need = [](int32_t ci, size_t hw) -> size_t {
            const size_t cr = std::min<size_t>(static_cast<size_t>(im2col_chunk_rows(ci)), hw);
            return static_cast<size_t>(ci) * 9u * cr;
        };
        const size_t max_col_elems = std::max({
            col_need(rc, px0),
            col_need(sc[0], px0), col_need(sc[1], px0), col_need(rank, px0),
            col_need(dec->up[0].inj[0].a.ci, px0),
            col_need(dec->up[1].inj[0].a.ci, px1), col_need(sc[1], px1), col_need(sc[2], px1),
            col_need(dec->up[2].inj[0].a.ci, px2), col_need(sc[2], px2), col_need(sc[3], px2),
            col_need(dec->up[3].inj[0].a.ci, full_px), col_need(sc[3], full_px),
            col_need(sc[4], full_px), col_need(hc, full_px), col_need(rank, full_px),
        });
        auto cpx = [](size_t p) { return std::min<size_t>(static_cast<size_t>(kIm2ColMaxRows), p); };
        const size_t max_co_pad = static_cast<size_t>((std::max({sc[0], sc[1], sc[2], sc[3], sc[4], hc, rank}) + 7) & ~7);
        const size_t pad_out_bytes = std::max(
            static_cast<size_t>(dec->head_out.co_pad) * cpx(full_px) * sizeof(float),
            max_co_pad * cpx(full_px) * sizeof(__half));
        const size_t max_tap_elems = std::max({
            static_cast<size_t>(rc) * px0,
            static_cast<size_t>(dec->up[0].inj[0].a.ci) * px0,
            static_cast<size_t>(dec->up[1].inj[0].a.ci) * px1,
            static_cast<size_t>(dec->up[2].inj[0].a.ci) * px2,
            static_cast<size_t>(dec->up[3].inj[0].a.ci) * full_px,
        });
        const size_t gn_part_bytes = 32u * static_cast<size_t>(kGnMaxSlices) * sizeof(ChanStats);

        if (dec->s_a.ensure(std::max(feat_elems * sizeof(__half), out_bytes)) != cudaSuccess ||
            dec->s_b.ensure(feat_elems * sizeof(__half)) != cudaSuccess ||
            dec->s_c.ensure(feat_elems * sizeof(__half)) != cudaSuccess ||
            dec->s_rank.ensure(static_cast<size_t>(rank) * full_px * sizeof(__half)) != cudaSuccess ||
            dec->s_col.ensure(max_col_elems * sizeof(__half)) != cudaSuccess ||
            dec->s_pad_out.ensure(pad_out_bytes) != cudaSuccess ||
            dec->s_tap_f16.ensure(max_tap_elems * sizeof(__half)) != cudaSuccess ||
            dec->s_score.ensure(out_bytes) != cudaSuccess ||
            dec->s_q.ensure(static_cast<size_t>(sc[0]) * px0 * sizeof(__half)) != cudaSuccess ||
            dec->s_k.ensure(static_cast<size_t>(sc[0]) * px0 * sizeof(__half)) != cudaSuccess ||
            dec->s_v.ensure(static_cast<size_t>(sc[0]) * px0 * sizeof(__half)) != cudaSuccess ||
            dec->s_rn.ensure(static_cast<size_t>(rc) * px0 * sizeof(__half)) != cudaSuccess ||
            dec->s_gn_part.ensure(gn_part_bytes) != cudaSuccess) {
            return -3;
        }
        if (!taps->taps_are_device && dec->s_tap_stage.ensure(max_tap_elems * sizeof(float)) != cudaSuccess)
            return -3;

        /* Quiesce async kernels / H2D DMAs on ANY early error return or exception before caller
         * frees host taps or calls fdit_alpha_decoder_destroy(dec). */
        StreamSyncGuard sync_guard(stream);

        auto load_tap_nhwc = [&](const float* ptr, int32_t c, int32_t h, int32_t w,
                                 __half* dst_nhwc) -> cudaError_t {
            const int32_t hw = h * w;
            const float* src_dev = ptr;
            if (!taps->taps_are_device) {
                cudaError_t ce = cudaMemcpyAsync(dec->s_tap_stage.ptr, ptr,
                                                 static_cast<size_t>(c) * static_cast<size_t>(hw) * sizeof(float),
                                                 cudaMemcpyHostToDevice, stream);
                if (ce != cudaSuccess) return ce;
                src_dev = static_cast<const float*>(dec->s_tap_stage.ptr);
            }
            const dim3 gt(static_cast<uint32_t>((hw + 15) / 16), static_cast<uint32_t>((c + 15) / 16));
            ad_nchw_f32_to_nhwc_f16_kernel<<<gt, dim3(16u, 16u), 0, stream>>>(src_dev, dst_nhwc, c, hw);
            return cudaGetLastError();
        };

        __half* fa = static_cast<__half*>(dec->s_a.ptr);
        __half* fb = static_cast<__half*>(dec->s_b.ptr);
        __half* fc = static_cast<__half*>(dec->s_c.ptr);
        __half* fr = static_cast<__half*>(dec->s_rank.ptr);
        __half* tap_h = static_cast<__half*>(dec->s_tap_f16.ptr);
        const float locon_s = dec->info.injection_alpha / static_cast<float>(rank);
        cudaError_t e = cudaSuccess;

        /* 1. alpha_init: spatial(silu(norm(proj(rgb_conv_in)))) */
        e = load_tap_nhwc(taps->rgb_conv_in, rc, H0, W0, tap_h); if (e != cudaSuccess) return -10;
        e = run_conv_nhwc(dec, dec->init_proj, tap_h, fb, H0, W0, 1.0f, false, stream); if (e != cudaSuccess) return -10;
        run_gn_nhwc<true>(dec, dec->init_norm, fb, fc, H0 * W0, stream);
        e = run_conv_nhwc(dec, dec->init_spatial, fc, fa, H0, W0, 1.0f, false, stream); if (e != cudaSuccess) return -10;

        /* 2. mid_stage: 2 injections + blk[0] + cross_attention(alpha, rgb_mid[1]) + blk[1] */
        const float mid_sc = locon_s * dec->mid.gate * (1.0f / sqrtf(2.0f));
        for (int j = 0; j < 2; ++j) {
            e = load_tap_nhwc(taps->rgb_mid[j], rc, H0, W0, tap_h); if (e != cudaSuccess) return -10;
            e = run_locon_inject_nhwc(dec, dec->mid.inj[j], tap_h, fa, fr, H0, W0, mid_sc, stream);
            if (e != cudaSuccess) return -10;
        }
        e = run_resblk_inplace_nhwc(dec, dec->mid.blk[0], fa, fb, fc, H0, W0, stream); if (e != cudaSuccess) return -10;
        {
            /* Note: tap_h STILL holds rgb_mid[1] from loop iteration j==1 -> skip duplicate H2D/transpose! */
            const int32_t N0 = H0 * W0;
            __half* dq  = static_cast<__half*>(dec->s_q.ptr);
            __half* dk  = static_cast<__half*>(dec->s_k.ptr);
            __half* dv  = static_cast<__half*>(dec->s_v.ptr);
            __half* drn = static_cast<__half*>(dec->s_rn.ptr);
            run_gn_nhwc<false>(dec, dec->mid.ca.a_norm, fa, fb, N0, stream);
            run_gn_nhwc<false>(dec, dec->mid.ca.r_norm, tap_h, drn, N0, stream);
            e = run_conv_nhwc(dec, dec->mid.ca.q, fb, dq, H0, W0, 1.0f, false, stream);
            if (e == cudaSuccess) e = run_conv_nhwc(dec, dec->mid.ca.k, drn, dk, H0, W0, 1.0f, false, stream);
            if (e == cudaSuccess) e = run_conv_nhwc(dec, dec->mid.ca.v, drn, dv, H0, W0, 1.0f, false, stream);
            if (e != cudaSuccess) return -10;
            const int32_t hd = sc[0] / dec->info.attention_heads;
            const int32_t n_heads = dec->info.attention_heads;
            if (!ad_cross_attn_use_legacy() && (hd == 32 || hd == 64)) {
                /* FD-W31z Speed-of-Light Pure-PTX FP16 Tensor-Core FlashAttention-2:
                 * NHWC-direct Q/K/V/O, ZERO transposes, ZERO scratch allocations
                 * (s_qh/s_kh/s_vht/s_attn_s/s_attn_p untouched!), ONE kernel launch
                 * for ALL heads, ANY N >= 1 (odd N included)! */
                dim3 cg(static_cast<uint32_t>((N0 + 63) / 64), static_cast<uint32_t>(n_heads));
                if (hd == 32) {
                    ad_cross_attn_fa2_sol_kernel<32><<<cg, 128, 0, stream>>>(dq, dk, dv, fb, N0, n_heads);
                } else {
                    ad_cross_attn_fa2_sol_kernel<64><<<cg, 128, 0, stream>>>(dq, dk, dv, fb, N0, n_heads);
                }
                e = cudaGetLastError();
                if (e != cudaSuccess) return -10;
            } else if (N0 >= 256 && (N0 & 7) == 0 && (hd & 7) == 0) {
                /* Tiled cuBLASLt FP16 Tensor Core cross-attention with exact FP32 score softmax! */
                int32_t bq = std::min(N0, std::max(64, (4 * 1024 * 1024) / N0));
                bq = std::max(8, bq & ~7);
                const size_t qkv_b = static_cast<size_t>(sc[0]) * static_cast<size_t>(N0) * sizeof(__half);
                const size_t tile_n = static_cast<size_t>(bq) * static_cast<size_t>(N0);
                if (dec->s_qh.ensure(qkv_b) != cudaSuccess ||
                    dec->s_kh.ensure(qkv_b) != cudaSuccess ||
                    dec->s_vht.ensure(qkv_b) != cudaSuccess ||
                    dec->s_attn_s.ensure(tile_n * sizeof(float)) != cudaSuccess ||
                    dec->s_attn_p.ensure(tile_n * sizeof(__half)) != cudaSuccess) {
                    return -3;
                }
                __half* qh  = static_cast<__half*>(dec->s_qh.ptr);
                __half* kh  = static_cast<__half*>(dec->s_kh.ptr);
                __half* vht = static_cast<__half*>(dec->s_vht.ptr);
                float*  sf  = static_cast<float*>(dec->s_attn_s.ptr);
                __half* pf  = static_cast<__half*>(dec->s_attn_p.ptr);
                const int64_t qkv_tot = static_cast<int64_t>(N0) * sc[0];
                const uint32_t gt = static_cast<uint32_t>(std::min<int64_t>((qkv_tot + 255) / 256, 65535));
                ad_nhwc_to_hnd_f16_kernel<<<gt, 256, 0, stream>>>(dq, qh,  N0, n_heads, hd);
                ad_nhwc_to_hnd_f16_kernel<<<gt, 256, 0, stream>>>(dk, kh,  N0, n_heads, hd);
                ad_nhwc_to_hdn_f16_kernel<<<gt, 256, 0, stream>>>(dv, vht, N0, n_heads, hd);
                const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));
                const size_t h_stride = static_cast<size_t>(N0) * static_cast<size_t>(hd);
                /* Write O_h into dq (no longer needed after qh transpose!) */
                __half* oh_buf = dq;
                for (int32_t hi = 0; hi < n_heads; ++hi) {
                    const __half* q_hi = qh  + static_cast<size_t>(hi) * h_stride;
                    const __half* k_hi = kh  + static_cast<size_t>(hi) * h_stride;
                    const __half* v_hi = vht + static_cast<size_t>(hi) * h_stride;
                    __half* o_hi = oh_buf + static_cast<size_t>(hi) * h_stride;
                    for (int32_t q0 = 0; q0 < N0; q0 += bq) {
                        const int32_t np = std::min(bq, N0 - q0);
                        e = hgemm_nt_rm_cached(
                            dec, q_hi + static_cast<size_t>(q0) * hd, k_hi, sf,
                            np, N0, hd, attn_scale, 0.0f, true, stream);
                        if (e != cudaSuccess) return -10;
                        ad_row_softmax_f32_to_f16_kernel<<<static_cast<uint32_t>(np), 256, 0, stream>>>(sf, pf, np, N0);
                        e = hgemm_nt_rm_cached(
                            dec, pf, v_hi, o_hi + static_cast<size_t>(q0) * hd,
                            np, hd, N0, 1.0f, 0.0f, false, stream);
                        if (e != cudaSuccess) return -10;
                    }
                }
                ad_hnd_to_nhwc_f16_kernel<<<gt, 256, 0, stream>>>(oh_buf, fb, N0, n_heads, hd);
            } else if (hd == 32) {
                dim3 cg(static_cast<uint32_t>((N0 + 3) / 4), static_cast<uint32_t>(n_heads));
                ad_cross_attn_d32_nhwc_f16_kernel<<<cg, 128, 0, stream>>>(
                    dq, dk, dv, fb, N0, n_heads);
            } else {
                dim3 cg(static_cast<uint32_t>(N0), static_cast<uint32_t>(n_heads));
                ad_cross_attn_generic_nhwc_f16_kernel<<<cg, 32, 0, stream>>>(
                    dq, dk, dv, fb, N0, n_heads, hd);
            }
            e = run_conv_nhwc(dec, dec->mid.ca.out, fb, fa, H0, W0, 1.0f, true, stream);
            if (e != cudaSuccess) return -10;
        }
        e = run_resblk_inplace_nhwc(dec, dec->mid.blk[1], fa, fb, fc, H0, W0, stream); if (e != cudaSuccess) return -10;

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
                e = run_conv_nhwc(dec, us.trans, fa, fb, ch_h, ch_w, 1.0f, false, stream);
                if (e != cudaSuccess) return -10;
                std::swap(fa, fb);
            }
            const float st_sc = locon_s * us.gate * (1.0f / sqrtf(3.0f));
            for (int j = 0; j < 3; ++j) {
                e = load_tap_nhwc(stage_taps[s][j], us.inj[j].a.ci, ch_h, ch_w, tap_h);
                if (e != cudaSuccess) return -10;
                e = run_locon_inject_nhwc(dec, us.inj[j], tap_h, fa, fr, ch_h, ch_w, st_sc, stream);
                if (e != cudaSuccess) return -10;
            }
            for (int j = 0; j < 2; ++j) {
                e = run_resblk_inplace_nhwc(dec, us.blk[j], fa, fb, fc, ch_h, ch_w, stream);
                if (e != cudaSuccess) return -10;
            }
            if (us.has_up) {
                const int32_t nh = dhs[s], nw = dws[s];
                const int32_t cu = sc[s + 1];
                if ((cu & 7) == 0) {
                    const int64_t tot8 = static_cast<int64_t>(nh) * nw * (cu >> 3);
                    uint32_t gu = static_cast<uint32_t>(std::min<int64_t>((tot8 + 255) / 256, 65535));
                    ad_upsample_nearest2x_nhwc_f16_vec8_kernel<<<gu, 256, 0, stream>>>(fa, fb, cu, ch_h, ch_w, nh, nw);
                } else {
                    const int64_t tot = static_cast<int64_t>(nh) * nw * cu;
                    uint32_t gu = static_cast<uint32_t>(std::min<int64_t>((tot + 255) / 256, 65535));
                    ad_upsample_nearest2x_nhwc_f16_scalar_kernel<<<gu, 256, 0, stream>>>(fa, fb, cu, ch_h, ch_w, nh, nw);
                }
                e = run_conv_nhwc(dec, us.up_conv, fb, fa, nh, nw, 1.0f, false, stream);
                if (e != cudaSuccess) return -10;
            }
        }

        /* 4. ea_score_head -> raw FP32 score [H3, W3] & Endpoint-Aware physical alpha [0, 1] */
        e = run_conv_nhwc(dec, dec->head_in, fa, fb, H3, W3, 1.0f, false, stream); if (e != cudaSuccess) return -10;
        e = run_resblk_inplace_nhwc(dec, dec->head_blk[0], fb, fa, fc, H3, W3, stream); if (e != cudaSuccess) return -10;
        e = run_resblk_inplace_nhwc(dec, dec->head_blk[1], fb, fa, fc, H3, W3, stream); if (e != cudaSuccess) return -10;
        float* ds = static_cast<float*>(dec->s_score.ptr);
        e = run_head_out_f32(dec, dec->head_out, fb, ds, H3, W3, stream); if (e != cudaSuccess) return -10;

        if (out_score_f32 != nullptr) {
            cudaMemcpyKind kind = out_is_device ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost;
            if (cudaMemcpyAsync(out_score_f32, ds, out_bytes, kind, stream) != cudaSuccess) {
                return -10;
            }
        }
        if (out_alpha_f32 != nullptr) {
            float* da = out_is_device ? out_alpha_f32 : static_cast<float*>(dec->s_a.ptr);
            uint32_t ga = static_cast<uint32_t>(std::min<int64_t>((static_cast<int64_t>(full_px) + 255) / 256, 65535));
            ad_ea_score_to_alpha_f32_kernel<<<ga, 256, 0, stream>>>(ds, da, static_cast<int64_t>(full_px));
            if (!out_is_device) {
                if (cudaMemcpyAsync(out_alpha_f32, da, out_bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                    return -10;
                }
            }
        }
        sync_guard.disarm();
        if (cudaStreamSynchronize(stream) != cudaSuccess) return -10;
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

/* ---- FM-36 E1-c: Germer 2020 Multi-Level Foreground Estimation & Guided Filter Exports ---- */

FDIT_API void fdit_alpha_foreground_ml_default_config(FditForegroundMlConfig* cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->input_is_srgb = 1;
    cfg->reg_eps       = 1e-5f;
    cfg->grad_weight   = 1.0f;
    cfg->solid_thresh  = 0.999f;
    cfg->n_small_iters = 16;
    cfg->n_big_iters   = 2;
    cfg->small_size    = 32;
    cfg->sor_omega     = 1.0f;
}

FDIT_API size_t fdit_alpha_estimate_foreground_ml_ws_bytes(int32_t width, int32_t height) {
    MlfeLevel lv[kMlfeMaxLevels];
    int32_t nlv = 0;
    size_t oF0 = 0u, oB0 = 0u, oF1 = 0u, oB1 = 0u, tot = 0u;
    if (!compute_mlfe_layout(width, height, lv, nlv, oF0, oB0, oF1, oB1, tot)) return 0u;
    return tot;
}

FDIT_API int32_t fdit_alpha_estimate_foreground_ml_f16(
    const void* rgba_in_f16,
    void* rgba_out_f16,
    void* out_bg_rgb_f16_opt,
    int32_t width,
    int32_t height,
    const FditForegroundMlConfig* cfg_opt,
    void* d_ws_opt,
    size_t ws_bytes,
    cudaStream_t stream)
{
    if (!rgba_in_f16 || !rgba_out_f16 || width <= 0 || height <= 0 ||
        width > kMaxImgDim || height > kMaxImgDim) return -1;
    if ((reinterpret_cast<uintptr_t>(rgba_in_f16) & 1u) != 0u ||
        (reinterpret_cast<uintptr_t>(rgba_out_f16) & 1u) != 0u ||
        (out_bg_rgb_f16_opt && (reinterpret_cast<uintptr_t>(out_bg_rgb_f16_opt) & 1u) != 0u)) {
        return -2;
    }
    try {
        FditForegroundMlConfig cfg{};
        fdit_alpha_foreground_ml_default_config(&cfg);
        if (cfg_opt) cfg = *cfg_opt;
        if (!std::isfinite(cfg.reg_eps) || !(cfg.reg_eps > 0.0f) || cfg.reg_eps > 100.0f ||
            !std::isfinite(cfg.grad_weight) || cfg.grad_weight < 0.0f || cfg.grad_weight > 1000.0f ||
            !std::isfinite(cfg.solid_thresh) || !(cfg.solid_thresh > 0.0f) || cfg.solid_thresh > 1.0f ||
            !std::isfinite(cfg.sor_omega) || cfg.sor_omega < 0.5f || cfg.sor_omega > 1.5f ||
            cfg.n_small_iters < 1 || cfg.n_small_iters > 64 ||
            cfg.n_big_iters < 1 || cfg.n_big_iters > 32 ||
            cfg.small_size < 4 || cfg.small_size > 256) {
            return -2;
        }
        return run_mlfe_impl<false>(
            rgba_in_f16, rgba_out_f16, out_bg_rgb_f16_opt,
            width, height, cfg, d_ws_opt, ws_bytes, stream);
    } catch (...) {
        return -99;
    }
}

FDIT_API size_t fdit_alpha_guided_refine_ws_bytes(int32_t width, int32_t height) {
    if (width <= 0 || height <= 0 || width > kMaxImgDim || height > kMaxImgDim) return 0u;
    size_t np = 0u, pb_raw = 0u, pb = 0u, tot = 0u;
    if (!safe_mul_sz(static_cast<size_t>(width), static_cast<size_t>(height), np) ||
        !safe_mul_sz(np, sizeof(float), pb_raw) ||
        !safe_align256_sz(pb_raw, pb) ||
        !safe_mul_sz(pb, 14u, tot)) return 0u;
    return tot;
}

FDIT_API int32_t fdit_alpha_guided_refine_f32(
    const void* guide_rgb_f16,
    const float* alpha_in_f32,
    float* alpha_out_f32,
    int32_t width,
    int32_t height,
    int32_t guide_channels,
    int32_t radius,
    float eps,
    int32_t input_is_srgb,
    void* d_ws_opt,
    size_t ws_bytes,
    cudaStream_t stream)
{
    if (!guide_rgb_f16 || !alpha_in_f32 || !alpha_out_f32 ||
        width <= 0 || height <= 0 || width > kMaxImgDim || height > kMaxImgDim) return -1;
    if ((guide_channels != 3 && guide_channels != 4) ||
        radius < 1 || radius > 64 ||
        !std::isfinite(eps) || !(eps > 0.0f) || eps > 100.0f) return -2;
    if ((reinterpret_cast<uintptr_t>(guide_rgb_f16) & 1u) != 0u ||
        (reinterpret_cast<uintptr_t>(alpha_in_f32) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(alpha_out_f32) & 3u) != 0u) return -2;

    const size_t need = fdit_alpha_guided_refine_ws_bytes(width, height);
    if (need == 0u) return -2;
    const size_t npx = static_cast<size_t>(width) * static_cast<size_t>(height);
    const size_t g_b = npx * static_cast<size_t>(guide_channels) * sizeof(uint16_t);
    const size_t a_b = npx * sizeof(float);
    if (alpha_in_f32 != alpha_out_f32 && ptr_ranges_overlap(alpha_in_f32, a_b, alpha_out_f32, a_b)) return -2;
    if (ptr_ranges_overlap(guide_rgb_f16, g_b, alpha_out_f32, a_b)) return -2;

    /* FD-W30c runtime opt-out: FDIT_ALPHA_GF_LEGACY=1 runs the untouched legacy 36-kernel ladder. */
    const char* gf_env = std::getenv("FDIT_ALPHA_GF_LEGACY");
    const bool legacy = (gf_env != nullptr && gf_env[0] == '1');

    /* FD-W30c fused band-tile sizing (zero public ABI change; ws_bytes formula untouched).
     * Row-interleaved band layout: h region [H_h][13][row_f], ab region [H_ab][4][row_f]
     * with row_f = align64(W) — kills TLB thrash vs plane-major strides. */
    int32_t band_B = 0;
    size_t row_f_sz = 0u, h_region_b = 0u, ab_region_b = 0u, pb_copy = 0u, need_band = 0u, need_fused = 0u;
    bool need_acopy = false;
    auto fit_band = [&](int32_t b) -> bool {
        const int32_t max_Hh  = std::min(height, b + 4 * radius);
        const int32_t max_Hab = std::min(height, b + 2 * radius);
        const size_t row_f   = (static_cast<size_t>(width) + 63u) & ~size_t(63u); /* align64 floats */
        const size_t hb      = static_cast<size_t>(max_Hh) * 13u * row_f * sizeof(float);
        const size_t ab      = static_cast<size_t>(max_Hab) * 4u * row_f * sizeof(float);
        /* In-place multi-band aliasing guard: band k must never overwrite band k+1's top halo. */
        need_acopy = (alpha_in_f32 == alpha_out_f32) && (b < height);
        pb_copy = need_acopy ? ((a_b + 255u) & ~size_t(255u)) : 0u;
        need_band = hb + ab;
        need_fused = need_band + pb_copy;
        band_B = b; row_f_sz = row_f; h_region_b = hb; ab_region_b = ab;
        return need_fused <= need;
    };

    bool fused = false;
    if (!legacy) {
        const int32_t b0 = std::min(height, 512);
        if (fit_band(b0)) {
            fused = true;
        } else {
            /* Preferred band does not fit (small H with huge r): shrink B so even tiny images
             * with large radius still take the fused path instead of the legacy ladder. */
            const int32_t shrinks[3] = {256, 128, 64};
            for (int i = 0; i < 3 && !fused; ++i) {
                if (shrinks[i] < b0 && fit_band(shrinks[i])) fused = true;
            }
        }
    }

    try {
        DevBuf owned_ws;
        uint8_t* base = nullptr;
        if (d_ws_opt != nullptr) {
            if ((reinterpret_cast<uintptr_t>(d_ws_opt) & 15u) != 0u || ws_bytes < need) return -2;
            if (ptr_ranges_overlap(d_ws_opt, need, guide_rgb_f16, g_b) ||
                ptr_ranges_overlap(d_ws_opt, need, alpha_in_f32, a_b) ||
                ptr_ranges_overlap(d_ws_opt, need, alpha_out_f32, a_b)) return -2;
            base = static_cast<uint8_t*>(d_ws_opt);
        } else {
            /* Fused path allocates ONLY need_fused bytes (~1.35 GiB VRAM saved at 26 MP!). */
            const size_t alloc_b = fused ? need_fused : need;
            if (owned_ws.alloc(alloc_b) != cudaSuccess) return -3;
            base = static_cast<uint8_t*>(owned_ws.ptr);
        }
        StreamSyncGuard sync_guard(stream);
        if (d_ws_opt != nullptr) sync_guard.disarm();

        const uint16_t* g_ptr = static_cast<const uint16_t*>(guide_rgb_f16);
        const int32_t srgb = input_is_srgb ? 1 : 0;

        if (fused) {
            float* h_base  = reinterpret_cast<float*>(base);
            float* ab_base = reinterpret_cast<float*>(base + h_region_b);
            const float* alpha_src = alpha_in_f32;
            if (need_acopy) {
                /* One-shot D2D snapshot so multi-band in-place never clobbers a future band's halo.
                 * Reserved tail slot after the h region + ab region (== need_band). */
                float* alpha_copy = reinterpret_cast<float*>(base + need_band);
                if (cudaMemcpyAsync(alpha_copy, alpha_in_f32, a_b, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) return -10;
                alpha_src = alpha_copy;
            }
            const size_t row_f = row_f_sz;
            constexpr int32_t kFusedStripLen = 128; /* matches v13_solve / v4_apply strips */
            for (int32_t y_out0 = 0; y_out0 < height; y_out0 += band_B) {
                const int32_t H_out = std::min(band_B, height - y_out0);
                const int32_t y_h0  = std::max(0, y_out0 - 2 * radius);
                const int32_t H_h   = std::min(height, y_out0 + H_out + 2 * radius) - y_h0;
                const int32_t y_ab0 = std::max(0, y_out0 - radius);
                const int32_t H_ab  = std::min(height, y_out0 + H_out + radius) - y_ab0;
                ad_gf_box_h13_kernel<<<dim3(static_cast<uint32_t>((width + 127) / 128),
                                            static_cast<uint32_t>(H_h)), 256, 0, stream>>>(
                    g_ptr, alpha_src, h_base, row_f,
                    width, height, guide_channels, radius, srgb, y_h0, H_h);
                ad_gf_box_v13_solve_kernel<<<dim3(static_cast<uint32_t>((width + 255) / 256),
                                                 static_cast<uint32_t>((H_ab + kFusedStripLen - 1) / kFusedStripLen)), 256, 0, stream>>>(
                    h_base, row_f, ab_base,
                    width, height, radius, eps, y_h0, y_ab0, H_ab);
                ad_gf_box_h4_kernel<<<dim3(static_cast<uint32_t>((width + 127) / 128),
                                           static_cast<uint32_t>(H_ab)), 256, 0, stream>>>(
                    ab_base, row_f, h_base, width, radius, H_ab);
                ad_gf_box_v4_apply_kernel<<<dim3(static_cast<uint32_t>((width + 255) / 256),
                                                static_cast<uint32_t>((H_out + kFusedStripLen - 1) / kFusedStripLen)), 256, 0, stream>>>(
                    g_ptr, h_base, row_f, alpha_out_f32,
                    width, height, guide_channels, radius, srgb, y_ab0, y_out0, H_out);
            }
        } else {
            size_t pb = 0u;
            (void)safe_align256_sz(a_b, pb);
            auto pl = [&](size_t idx) -> float* { return reinterpret_cast<float*>(base + idx * pb); };
            float* tmp = pl(0u);
            float* mIr = pl(1u); float* mIg = pl(2u); float* mIb = pl(3u); float* mp  = pl(4u);
            float* mrr = pl(5u); float* mrg = pl(6u); float* mrb = pl(7u);
            float* mgg = pl(8u); float* mgb = pl(9u); float* mbb = pl(10u);
            float* mrp = pl(11u); float* mgp = pl(12u); float* mbp = pl(13u);

            const dim3 gh(static_cast<uint32_t>((width + 127) / 128),
                          static_cast<uint32_t>(height));
            const dim3 gv(static_cast<uint32_t>((width + 255) / 256),
                          static_cast<uint32_t>((height + kGfStripLen - 1) / kGfStripLen));
            auto box_filter = [&](int32_t mode, int32_t cA, int32_t cB, const float* src_pl, float* dst_pl) {
                ad_gf_box_h_tile_kernel<<<gh, 256, 0, stream>>>(
                    g_ptr, alpha_in_f32, src_pl, tmp, width, height, guide_channels, radius, srgb, mode, cA, cB);
                ad_gf_box_v_strip_kernel<<<gv, 256, 0, stream>>>(tmp, dst_pl, width, height, radius);
            };

            box_filter(0, 0, 0, nullptr, mIr);
            box_filter(0, 1, 0, nullptr, mIg);
            box_filter(0, 2, 0, nullptr, mIb);
            box_filter(1, 0, 0, nullptr, mp);
            box_filter(2, 0, 0, nullptr, mrr);
            box_filter(2, 0, 1, nullptr, mrg);
            box_filter(2, 0, 2, nullptr, mrb);
            box_filter(2, 1, 1, nullptr, mgg);
            box_filter(2, 1, 2, nullptr, mgb);
            box_filter(2, 2, 2, nullptr, mbb);
            box_filter(3, 0, 0, nullptr, mrp);
            box_filter(3, 1, 0, nullptr, mgp);
            box_filter(3, 2, 0, nullptr, mbp);

            const uint32_t g1 = static_cast<uint32_t>(std::min<size_t>((npx + 255u) / 256u, 65535u));
            ad_gf_solve_3x3_kernel<<<g1, 256, 0, stream>>>(
                mIr, mIg, mIb, mp, mrr, mrg, mrb, mgg, mgb, mbb, mrp, mgp, mbp,
                static_cast<int64_t>(npx), eps);

            /* Smooth (a_r, a_g, a_b, b) stored in (mIr, mIg, mIb, mp) -> write into dead (mrr, mrg, mrb, mgg) */
            box_filter(4, 0, 0, mIr, mrr);
            box_filter(4, 0, 0, mIg, mrg);
            box_filter(4, 0, 0, mIb, mrb);
            box_filter(4, 0, 0, mp,  mgg);

            ad_gf_apply_kernel<<<g1, 256, 0, stream>>>(
                g_ptr, mrr, mrg, mrb, mgg, alpha_out_f32,
                static_cast<int64_t>(npx), guide_channels, srgb);
        }

        if (cudaGetLastError() != cudaSuccess) return -10;
        if (d_ws_opt == nullptr) {
            const cudaError_t se = cudaStreamSynchronize(stream);
            sync_guard.disarm();
            if (se != cudaSuccess) return -10;
        }
        return 0;
    } catch (...) {
        return -99;
    }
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
        const float ev = (std::isfinite(eps) && eps > 0.0f) ? eps : 1e-4f;
        uint32_t g = static_cast<uint32_t>(std::min<int64_t>((n + 255) / 256, 65535));
        ad_unpremultiply_f16_kernel<<<g, 256, 0, stream>>>(
            static_cast<const uint16_t*>(premul_rgba_f16),
            static_cast<uint16_t*>(out_rgba_f16), n, ev);
        return (cudaGetLastError() == cudaSuccess) ? 0 : -10;
    } catch (...) {
        return -99;
    }
}

/* [FM-36 E1-c] Upgraded to Germer 2020 Multi-Level Foreground Estimation (with zero-RGB overhang
 * extrapolation for backward compat on dead-black premul fringe rings like test_edit_e1). */
FDIT_API int32_t fdit_alpha_defringe_f16(
    const void* rgba_in_f16, void* rgba_out_f16,
    int32_t width, int32_t height, float alpha_thresh, int32_t iterations,
    cudaStream_t stream)
{
    if (!rgba_in_f16 || !rgba_out_f16 || width <= 0 || height <= 0 ||
        width > kMaxImgDim || height > kMaxImgDim) return -1;
    if (((reinterpret_cast<uintptr_t>(rgba_in_f16) |
          reinterpret_cast<uintptr_t>(rgba_out_f16)) & 1u) != 0u) return -2;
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
        FditForegroundMlConfig cfg{};
        fdit_alpha_foreground_ml_default_config(&cfg);
        cfg.input_is_srgb = 0; /* Preserve linear-RGB contract of existing fdit_alpha_defringe_f16 API */
        cfg.solid_thresh = (std::isfinite(alpha_thresh) && alpha_thresh > 0.0f && alpha_thresh <= 1.0f)
                               ? alpha_thresh : 0.999f;
        cfg.n_small_iters = 16;
        cfg.n_big_iters   = std::min(16, std::max(2, iterations));
        cfg.small_size    = 32;
        return run_mlfe_impl<true>(
            rgba_in_f16, rgba_out_f16, nullptr,
            width, height, cfg, nullptr, 0u, stream);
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
        const float c0 = std::isfinite(color0) ? color0 : 0.25f;
        const float c1 = std::isfinite(color1) ? color1 : 0.40f;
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
