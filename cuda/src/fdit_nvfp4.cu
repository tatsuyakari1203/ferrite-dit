/*
 * Ferrite-DiT Phase F — Native sm_120 (Blackwell) NVFP4 (W4A4 E2M1 + UE4M3 g16) Kernels.
 *
 * Zero external dependencies (uses CUDA Toolkit 12.8+/13.x cuBLASLt CUDA_R_4F_E2M1 +
 * CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3 directly!).
 *
 * Portability:
 *   - Compiles cleanly on both sm_86 (Ampere RTX 3060) and sm_120 (Blackwell RTX 5060 Ti),
 *     Windows (MSVC / clang-cl) and Linux (GCC / Clang), zero GNU builtins.
 *   - fdit_nvfp4_gemm_bf16 enforces a cached per-device runtime guard (cc >= 120), cleanly
 *     returning cudaErrorNotSupported on sm_86 so RTX 3060 stays on INT8 / W6A8 / W4A8.
 *   - Quantization supports optional SmoothQuant per-channel inverse scale inv_smooth[K]
 *     (NO FWHT-256 rotation — preserves NVFP4 g16 micro-block outlier isolation!).
 *   - Zero host synchronization: dynamic tensor scale and cuBLASLt alpha/beta live on device!
 */
#include "ferrite_dit_api.h"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
  #ifdef _MSC_VER
    #pragma warning(push)
    #pragma warning(disable: 4100) /* CUDA 12.8 cuda_fp4.hpp unreferenced formal parameter under /W4 */
  #endif
  #include <cuda_fp4.h>
  #ifdef _MSC_VER
    #pragma warning(pop)
  #endif
  #define FDIT_HAS_CUDA_NVFP4 1
#else
  #define FDIT_HAS_CUDA_NVFP4 0
#endif

#include <math.h>
#include <stdint.h>
#include <string.h>

#include <atomic>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#ifdef _WIN32
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #include <windows.h> /* MoveFileExW / MultiByteToWideChar for UTF-8 atomic cache I/O. */
#endif
#include <string>
#include <unordered_map>
#include <vector>
#ifdef _WIN32
  #include <direct.h>
  #include <process.h>
#else
  #include <sys/stat.h>
  #include <unistd.h>
#endif

#if defined(__GNUC__) || defined(__clang__)
#define FDIT_DETAIL_HIDDEN __attribute__((visibility("hidden")))
#else
#define FDIT_DETAIL_HIDDEN
#endif

namespace {

constexpr float kNvfp4E2M1Max = 6.0f;
constexpr float kNvfp4E4M3Max = 448.0f;
constexpr float kNvfp4Denom   = kNvfp4E2M1Max * kNvfp4E4M3Max; /* 2688.0f */
constexpr float kNvfp4MinTs   = 1e-12f;

static __device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

static __device__ __forceinline__ float abs_finite(float x) {
    return isfinite(x) ? fabsf(x) : 0.0f;
}

static __device__ __forceinline__ void atomic_max_pos_f32(uint32_t* addr, float val) {
    if (!(val > 0.0f) || !isfinite(val)) return;
    uint32_t bits;
    memcpy(&bits, &val, 4);
    atomicMax(addr, bits); /* Valid for non-negative IEEE-754 floats! */
}

/* Bit-exact clone of fdit_flux3_ops.cu warp_sum (xor butterfly) so fused AdaLN matches adaln_bf16_kernel. */
static __device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

static __device__ __forceinline__ float warp_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float o = __shfl_xor_sync(0xffffffffu, v, off);
        v = fmaxf(v, o);
    }
    return v;
}

/* Convert float -> FP8 E4M3FN byte (saturated, non-negative finite). */
static __device__ __forceinline__ uint8_t f32_to_ue4m3_sat(float v, float* out_rounded) {
    if (!(v > 0.0f) || !isfinite(v)) {
        *out_rounded = 0.0f;
        return 0u;
    }
    if (v > kNvfp4E4M3Max) v = kNvfp4E4M3Max;
    __nv_fp8_storage_t st = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
    __half_raw hr = __nv_cvt_fp8_to_halfraw(st, __NV_E4M3);
    __half h;
    memcpy(&h, &hr, sizeof(h));
    *out_rounded = __half2float(h);
    return static_cast<uint8_t>(st);
}

/* Portable IEEE round-to-nearest-even float -> E2M1 nibble (0..15).
 * Uses hardware PTX cvt.rn.satfinite.e2m1x2.f32 when compiled with sm_100a/sm_120a,
 * otherwise exact branchless ties-to-even predicate cascade (compiles cleanly on sm_86 & sm_120!). */
static __device__ __forceinline__ uint8_t cvt_f32x2_to_e2m1x2(float v0_even, float v1_odd) {
    if (!isfinite(v0_even)) v0_even = 0.0f;
    if (!isfinite(v1_odd))  v1_odd  = 0.0f;
#if FDIT_HAS_CUDA_NVFP4 && (defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL))
    unsigned short storage = 0;
    asm volatile(
        "{ .reg .b8 __tmp_fp4;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 __tmp_fp4, %2, %1;\n"
        "  mov.b16 %0, {__tmp_fp4, 0}; }\n"
        : "=h"(storage)
        : "f"(v0_even), "f"(v1_odd));
    return static_cast<uint8_t>(storage & 0xFFu);
#else
    auto one = [](float x) -> uint8_t {
        uint32_t xb;
        memcpy(&xb, &x, 4);
        uint32_t sign = (xb >> 28) & 8u;
        float a = fabsf(x);
        /* Midpoints of {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0} with exact IEEE ties-to-even! */
        uint32_t mag = static_cast<uint32_t>(a >  0.25f)
                     + static_cast<uint32_t>(a >= 0.75f)
                     + static_cast<uint32_t>(a >  1.25f)
                     + static_cast<uint32_t>(a >= 1.75f)
                     + static_cast<uint32_t>(a >  2.50f)
                     + static_cast<uint32_t>(a >= 3.50f)
                     + static_cast<uint32_t>(a >  5.00f);
        return static_cast<uint8_t>(sign | mag);
    };
    /* Standard CUDA_R_4F_E2M1 byte layout: low nibble = even (k+0), high nibble = odd (k+1). */
    return static_cast<uint8_t>(one(v0_even) | (one(v1_odd) << 4));
#endif
}

/* cuBLASLt 32x4x4 (128x4 tile = 512 B) block scale swizzle index. */
static __device__ __forceinline__ size_t swizzle_bscale_idx(int32_t r, int32_t c, int32_t n_col_blocks) {
    size_t rb     = static_cast<size_t>(r >> 7);
    size_t r_in   = static_cast<size_t>(r & 127);
    size_t cb     = static_cast<size_t>(c >> 2);
    size_t c_in   = static_cast<size_t>(c & 3);
    size_t r_sub  = r_in >> 5;  /* 0..3 */
    size_t r_lane = r_in & 31;  /* 0..31 */
    size_t blk    = rb * static_cast<size_t>(n_col_blocks) + cb;
    return (blk << 9) + (r_lane << 4) + (r_sub << 2) + c_in;
}

static __device__ __forceinline__ void load_bf16x8(const __nv_bfloat16* p, float out[8]) {
    uint4 u = *reinterpret_cast<const uint4*>(p);
    uint32_t ws[4] = {u.x, u.y, u.z, u.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        __nv_bfloat162 h;
        memcpy(&h, &ws[i], 4);
        float2 f = __bfloat1622float2(h);
        out[i * 2 + 0] = f.x;
        out[i * 2 + 1] = f.y;
    }
}

static __device__ __forceinline__ void pack_16_to_nvfp4(
    const float vals[16], float ts, uint2* out_u2, uint8_t* out_bs)
{
    float m = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) m = fmaxf(m, abs_finite(vals[i]));
    float raw_bs = (m / kNvfp4E2M1Max) / ts;
    float bs_rnd = 0.0f;
    uint8_t bs_u8 = f32_to_ue4m3_sat(raw_bs, &bs_rnd);
    *out_bs = bs_u8;
    float tot = ts * bs_rnd;
    float inv = (tot > 0.0f && isfinite(tot)) ? (1.0f / tot) : 0.0f;
    uint8_t b[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        b[i] = cvt_f32x2_to_e2m1x2(vals[i * 2 + 0] * inv, vals[i * 2 + 1] * inv);
    }
    uint32_t w0 = static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 8) |
                  (static_cast<uint32_t>(b[2]) << 16) | (static_cast<uint32_t>(b[3]) << 24);
    uint32_t w1 = static_cast<uint32_t>(b[4]) | (static_cast<uint32_t>(b[5]) << 8) |
                  (static_cast<uint32_t>(b[6]) << 16) | (static_cast<uint32_t>(b[7]) << 24);
    *out_u2 = make_uint2(w0, w1);
}

/* ---- Pass 1: fast global absmax (optional * inv_smooth[K]) ---- */
__global__ void nvfp4_absmax_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ inv_s,
    uint32_t* __restrict__ max_u32,
    int32_t M, int32_t K)
{
    int64_t vec_k = K >> 3;
    int64_t total = static_cast<int64_t>(M) * vec_k;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    float local_m = 0.0f;
    for (int64_t i = idx; i < total; i += stride) {
        float vx[8];
        load_bf16x8(x + (i << 3), vx);
        if (inv_s != nullptr) {
            int32_t k0 = static_cast<int32_t>((i % vec_k) << 3);
            float vs[8];
            load_bf16x8(inv_s + k0, vs);
            #pragma unroll
            for (int j = 0; j < 8; ++j) local_m = fmaxf(local_m, abs_finite(vx[j] * vs[j]));
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) local_m = fmaxf(local_m, abs_finite(vx[j]));
        }
    }
    local_m = warp_max_f32(local_m);
    __shared__ float s_w[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) s_w[warp] = local_m;
    __syncthreads();
    if (warp == 0) {
        float bm = (lane < (blockDim.x >> 5)) ? s_w[lane] : 0.0f;
        bm = warp_max_f32(bm);
        if (lane == 0) atomic_max_pos_f32(max_u32, bm);
    }
}

/* Convert accumulated global max_u32 -> tensor_scale = max(max / 2688.0, 1e-12). */
__global__ void nvfp4_finalize_tscale_kernel(uint32_t* max_to_ts) {
    uint32_t bits = *max_to_ts;
    float mx = 0.0f;
    memcpy(&mx, &bits, 4);
    float ts = (isfinite(mx) && mx > 0.0f) ? fmaxf(mx / kNvfp4Denom, kNvfp4MinTs) : 1.0f;
    uint32_t ob;
    memcpy(&ob, &ts, 4);
    *max_to_ts = ob;
}

/* ---- Pass 2: quantize 16-elem groups -> E2M1 [M_pad, K/2] + swizzled UE4M3 [pad128(M), K/16] ---- */
__global__ void nvfp4_quant_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ inv_s,
    const float* __restrict__ d_tscale,
    uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ bs_out,
    int32_t M, int32_t M_pad16, int32_t M_pad128, int32_t K)
{
    int32_t ng = K >> 4;
    int32_t n_col_blocks = (ng + 3) >> 2;
    /* #395 P1: map row to blockIdx.x (max 2^31-1) so 4096x4096 (M_pad128=65664 > 65535) never fails! */
    int32_t r = static_cast<int32_t>(blockIdx.x);
    int32_t g = static_cast<int32_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    if (g >= ng || r >= M_pad128) return;

    size_t bs_idx = swizzle_bscale_idx(r, g, n_col_blocks);
    if (r >= M) {
        bs_out[bs_idx] = 0u;
        if (r < M_pad16) {
            *reinterpret_cast<uint2*>(q_out + (static_cast<int64_t>(r) * ng + g) * 8LL) = make_uint2(0u, 0u);
        }
        return;
    }

    float ts = *d_tscale;
    if (!isfinite(ts) || !(ts > 0.0f)) ts = 1.0f;
    int32_t k0 = g << 4;
    const __nv_bfloat16* xp = x + static_cast<int64_t>(r) * K + k0;
    float v[16];
    load_bf16x8(xp,     v);
    load_bf16x8(xp + 8, v + 8);
    if (inv_s != nullptr) {
        float s[16];
        load_bf16x8(inv_s + k0,     s);
        load_bf16x8(inv_s + k0 + 8, s + 8);
        #pragma unroll
        for (int i = 0; i < 16; ++i) v[i] *= s[i];
    }
    uint2 q_u2;
    uint8_t bs_u8;
    pack_16_to_nvfp4(v, ts, &q_u2, &bs_u8);
    *reinterpret_cast<uint2*>(q_out + (static_cast<int64_t>(r) * ng + g) * 8LL) = q_u2;
    bs_out[bs_idx] = bs_u8;
}

/* ---- Fused SwiGLU ([M, 2*K] -> silu(gate)*up [* inv_s]) -> absmax + quant ---- */
/* K-22a: division-free 2D row/column grid-stride (blockIdx.x = row, threadIdx.x = col).
 * max is associative+commutative so this is 0-ULP identical to the old i/vk grid-stride. */
__global__ void nvfp4_swiglu_absmax_kernel(
    const __nv_bfloat16* __restrict__ gu,
    const __nv_bfloat16* __restrict__ inv_s,
    uint32_t* __restrict__ max_u32,
    int32_t M, int32_t K)
{
    int32_t vk = K >> 3;
    float lm = 0.0f;
    for (int32_t r = static_cast<int32_t>(blockIdx.x); r < M; r += static_cast<int32_t>(gridDim.x)) {
        const __nv_bfloat16* row = gu + static_cast<int64_t>(r) * (2LL * K);
        for (int32_t c = static_cast<int32_t>(threadIdx.x); c < vk; c += static_cast<int32_t>(blockDim.x)) {
            int32_t k0 = c << 3;
            float ga[8], up[8], vs[8];
            load_bf16x8(row + k0, ga);
            load_bf16x8(row + K + k0, up);
            if (inv_s) load_bf16x8(inv_s + k0, vs);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float y = silu_f32(ga[j]) * up[j];
                if (inv_s) y *= vs[j];
                lm = fmaxf(lm, abs_finite(y));
            }
        }
    }
    lm = warp_max_f32(lm);
    __shared__ float s_w[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) s_w[warp] = lm;
    __syncthreads();
    if (warp == 0) {
        float bm = (lane < (blockDim.x >> 5)) ? s_w[lane] : 0.0f;
        bm = warp_max_f32(bm);
        if (lane == 0) atomic_max_pos_f32(max_u32, bm);
    }
}

__global__ void nvfp4_swiglu_quant_kernel(
    const __nv_bfloat16* __restrict__ gu,
    const __nv_bfloat16* __restrict__ inv_s,
    const float* __restrict__ d_tscale,
    uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ bs_out,
    int32_t M, int32_t M_pad16, int32_t M_pad128, int32_t K)
{
    int32_t ng = K >> 4;
    int32_t n_col_blocks = (ng + 3) >> 2;
    /* #395 P1: map row to blockIdx.x (max 2^31-1) so 4096x4096 (M_pad128=65664 > 65535) never fails! */
    int32_t r = static_cast<int32_t>(blockIdx.x);
    int32_t g = static_cast<int32_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    if (g >= ng || r >= M_pad128) return;

    size_t bs_idx = swizzle_bscale_idx(r, g, n_col_blocks);
    if (r >= M) {
        bs_out[bs_idx] = 0u;
        if (r < M_pad16)
            *reinterpret_cast<uint2*>(q_out + (static_cast<int64_t>(r) * ng + g) * 8LL) = make_uint2(0u, 0u);
        return;
    }
    float ts = *d_tscale;
    if (!isfinite(ts) || !(ts > 0.0f)) ts = 1.0f;
    int32_t k0 = g << 4;
    const __nv_bfloat16* row = gu + static_cast<int64_t>(r) * (2LL * K);
    float ga[16], up[16], v[16];
    load_bf16x8(row + k0, ga);         load_bf16x8(row + k0 + 8, ga + 8);
    load_bf16x8(row + K + k0, up);     load_bf16x8(row + K + k0 + 8, up + 8);
    if (inv_s) {
        float s[16];
        load_bf16x8(inv_s + k0, s); load_bf16x8(inv_s + k0 + 8, s + 8);
        #pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = silu_f32(ga[i]) * up[i] * s[i];
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = silu_f32(ga[i]) * up[i];
    }
    uint2 q_u2;
    uint8_t bs_u8;
    pack_16_to_nvfp4(v, ts, &q_u2, &bs_u8);
    *reinterpret_cast<uint2*>(q_out + (static_cast<int64_t>(r) * ng + g) * 8LL) = q_u2;
    bs_out[bs_idx] = bs_u8;
}

/* ---- Fused Concat+SwiGLU ([attn[M,H] | silu(gate)*up[M,mlp_h]] [* inv_s]) -> NVFP4 ---- */
__global__ void nvfp4_concat_swiglu_absmax_kernel(
    const __nv_bfloat16* __restrict__ attn,
    const __nv_bfloat16* __restrict__ mlp_gu,
    const __nv_bfloat16* __restrict__ inv_s,
    uint32_t* __restrict__ max_u32,
    int32_t M, int32_t H, int32_t mlp_h)
{
    int32_t K = H + mlp_h;
    int32_t vk = K >> 3;
    /* K-22a: division-free 2D row/column grid-stride; max is associative+commutative -> 0-ULP identical. */
    float lm = 0.0f;
    for (int32_t r = static_cast<int32_t>(blockIdx.x); r < M; r += static_cast<int32_t>(gridDim.x)) {
        for (int32_t c = static_cast<int32_t>(threadIdx.x); c < vk; c += static_cast<int32_t>(blockDim.x)) {
            int32_t k0 = c << 3;
            float y[8], vs[8];
            if (k0 < H) {
                load_bf16x8(attn + static_cast<int64_t>(r) * H + k0, y);
            } else {
                int32_t m0 = k0 - H;
                const __nv_bfloat16* row = mlp_gu + static_cast<int64_t>(r) * (2LL * mlp_h);
                float ga[8], up[8];
                load_bf16x8(row + m0, ga);
                load_bf16x8(row + mlp_h + m0, up);
                #pragma unroll
                for (int j = 0; j < 8; ++j) y[j] = silu_f32(ga[j]) * up[j];
            }
            if (inv_s) {
                load_bf16x8(inv_s + k0, vs);
                #pragma unroll
                for (int j = 0; j < 8; ++j) lm = fmaxf(lm, abs_finite(y[j] * vs[j]));
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) lm = fmaxf(lm, abs_finite(y[j]));
            }
        }
    }
    lm = warp_max_f32(lm);
    __shared__ float s_w[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) s_w[warp] = lm;
    __syncthreads();
    if (warp == 0) {
        float bm = (lane < (blockDim.x >> 5)) ? s_w[lane] : 0.0f;
        bm = warp_max_f32(bm);
        if (lane == 0) atomic_max_pos_f32(max_u32, bm);
    }
}

__global__ void nvfp4_concat_swiglu_quant_kernel(
    const __nv_bfloat16* __restrict__ attn,
    const __nv_bfloat16* __restrict__ mlp_gu,
    const __nv_bfloat16* __restrict__ inv_s,
    const float* __restrict__ d_tscale,
    uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ bs_out,
    int32_t M, int32_t M_pad16, int32_t M_pad128, int32_t H, int32_t mlp_h)
{
    int32_t K = H + mlp_h;
    int32_t ng = K >> 4;
    int32_t n_col_blocks = (ng + 3) >> 2;
    /* #395 P1: map row to blockIdx.x (max 2^31-1) so 4096x4096 (M_pad128=65664 > 65535) never fails! */
    int32_t r = static_cast<int32_t>(blockIdx.x);
    int32_t g = static_cast<int32_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    if (g >= ng || r >= M_pad128) return;

    size_t bs_idx = swizzle_bscale_idx(r, g, n_col_blocks);
    if (r >= M) {
        bs_out[bs_idx] = 0u;
        if (r < M_pad16)
            *reinterpret_cast<uint2*>(q_out + (static_cast<int64_t>(r) * ng + g) * 8LL) = make_uint2(0u, 0u);
        return;
    }
    float ts = *d_tscale;
    if (!isfinite(ts) || !(ts > 0.0f)) ts = 1.0f;
    int32_t k0 = g << 4;
    float v[16];
    if (k0 < H) {
        const __nv_bfloat16* ap = attn + static_cast<int64_t>(r) * H + k0;
        load_bf16x8(ap, v); load_bf16x8(ap + 8, v + 8);
    } else {
        int32_t m0 = k0 - H;
        const __nv_bfloat16* row = mlp_gu + static_cast<int64_t>(r) * (2LL * mlp_h);
        float ga[16], up[16];
        load_bf16x8(row + m0, ga);             load_bf16x8(row + m0 + 8, ga + 8);
        load_bf16x8(row + mlp_h + m0, up);     load_bf16x8(row + mlp_h + m0 + 8, up + 8);
        #pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = silu_f32(ga[i]) * up[i];
    }
    if (inv_s) {
        float s[16];
        load_bf16x8(inv_s + k0, s); load_bf16x8(inv_s + k0 + 8, s + 8);
        #pragma unroll
        for (int i = 0; i < 16; ++i) v[i] *= s[i];
    }
    uint2 q_u2;
    uint8_t bs_u8;
    pack_16_to_nvfp4(v, ts, &q_u2, &bs_u8);
    *reinterpret_cast<uint2*>(q_out + (static_cast<int64_t>(r) * ng + g) * 8LL) = q_u2;
    bs_out[bs_idx] = bs_u8;
}

/* ---- K-22a: speculative power-of-2 ts0 1-pass SwiGLU / Concat+SwiGLU NVFP4 quant ---- */

/* Convert accumulated global max_u32 -> true_ts; write layer_ts_out = true_ts*1.25f (if non-null)
 * and used_ts = (true_ts <= ts0) ? ts0 : true_ts back into max_to_used_ts. */
__global__ void nvfp4_finalize_spec_tscale_kernel(
    uint32_t* max_to_used_ts,
    float* layer_ts_out, /* nullable: if non-null, writes true_ts * 1.25f */
    float ts0)
{
    uint32_t bits = *max_to_used_ts;
    float mx = 0.0f;
    memcpy(&mx, &bits, 4);
    float true_ts = (isfinite(mx) && mx > 0.0f) ? fmaxf(mx / kNvfp4Denom, kNvfp4MinTs) : 1.0f;
    if (layer_ts_out != nullptr) *layer_ts_out = true_ts * 1.25f;
    float used_ts = (true_ts <= ts0) ? ts0 : true_ts;
    uint32_t ob;
    memcpy(&ob, &used_ts, 4);
    *max_to_used_ts = ob;
}

/* 1-pass spec quant: reads gu ONCE, quantizes with ts0 AND records exact global max via atomic.
 * NOTE: threads with g >= ng must NOT return before __syncthreads() (zero deadlock on tail CTAs). */
__global__ void nvfp4_swiglu_quant_spec_kernel(
    const __nv_bfloat16* __restrict__ gu,
    const __nv_bfloat16* __restrict__ inv_s,
    uint32_t* __restrict__ max_u32,
    uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ bs_out,
    int32_t M, int32_t M_pad16, int32_t M_pad128, int32_t K, float ts0)
{
    int32_t ng = K >> 4;
    int32_t n_col_blocks = (ng + 3) >> 2;
    int32_t r = static_cast<int32_t>(blockIdx.x);
    int32_t g = static_cast<int32_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    if (r >= M_pad128) return;
    if (r >= M) {
        if (g < ng) {
            size_t bs_idx = swizzle_bscale_idx(r, g, n_col_blocks);
            bs_out[bs_idx] = 0u;
            if (r < M_pad16)
                *reinterpret_cast<uint2*>(q_out + (static_cast<int64_t>(r) * ng + g) * 8LL) = make_uint2(0u, 0u);
        }
        return; /* uniform across all 256 threads in CTA (r == blockIdx.x) */
    }
    float lm = 0.0f;
    if (g < ng) {
        size_t bs_idx = swizzle_bscale_idx(r, g, n_col_blocks);
        int32_t k0 = g << 4;
        const __nv_bfloat16* row = gu + static_cast<int64_t>(r) * (2LL * K);
        float ga[16], up[16], v[16];
        load_bf16x8(row + k0, ga);         load_bf16x8(row + k0 + 8, ga + 8);
        load_bf16x8(row + K + k0, up);     load_bf16x8(row + K + k0 + 8, up + 8);
        if (inv_s) {
            float s[16];
            load_bf16x8(inv_s + k0, s); load_bf16x8(inv_s + k0 + 8, s + 8);
            #pragma unroll
            for (int i = 0; i < 16; ++i) v[i] = silu_f32(ga[i]) * up[i] * s[i];
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) v[i] = silu_f32(ga[i]) * up[i];
        }
        #pragma unroll
        for (int i = 0; i < 16; ++i) lm = fmaxf(lm, abs_finite(v[i]));
        uint2 q_u2;
        uint8_t bs_u8;
        pack_16_to_nvfp4(v, ts0, &q_u2, &bs_u8);
        *reinterpret_cast<uint2*>(q_out + (static_cast<int64_t>(r) * ng + g) * 8LL) = q_u2;
        bs_out[bs_idx] = bs_u8;
    }
    /* CTA-wide max reduction (unconditional for all 256 threads -> zero deadlock / race-free). */
    lm = warp_max_f32(lm);
    __shared__ float s_w[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) s_w[warp] = lm;
    __syncthreads();
    if (warp == 0) {
        float bm = (lane < 8) ? s_w[lane] : 0.0f;
        bm = warp_max_f32(bm);
        if (lane == 0 && bm > 0.0f) atomic_max_pos_f32(max_u32, bm);
    }
}

/* Zero-host-sync overflow fallback: identical to nvfp4_swiglu_quant_kernel but re-quants with the
 * finalized ts only when an overflow occurred (*d_tscale > ts0); otherwise instant uniform no-op. */
__global__ void nvfp4_swiglu_quant_if_overflow_kernel(
    const __nv_bfloat16* __restrict__ gu,
    const __nv_bfloat16* __restrict__ inv_s,
    const float* __restrict__ d_tscale,
    uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ bs_out,
    int32_t M, int32_t M_pad16, int32_t M_pad128, int32_t K, float ts0)
{
    float ts_chk = *d_tscale;
    if (!(ts_chk > ts0)) return; /* no overflow: spec output already exact */

    int32_t ng = K >> 4;
    int32_t n_col_blocks = (ng + 3) >> 2;
    int32_t r = static_cast<int32_t>(blockIdx.x);
    int32_t g = static_cast<int32_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    if (g >= ng || r >= M_pad128) return;

    size_t bs_idx = swizzle_bscale_idx(r, g, n_col_blocks);
    if (r >= M) {
        bs_out[bs_idx] = 0u;
        if (r < M_pad16)
            *reinterpret_cast<uint2*>(q_out + (static_cast<int64_t>(r) * ng + g) * 8LL) = make_uint2(0u, 0u);
        return;
    }
    float ts = ts_chk;
    if (!isfinite(ts) || !(ts > 0.0f)) ts = 1.0f;
    int32_t k0 = g << 4;
    const __nv_bfloat16* row = gu + static_cast<int64_t>(r) * (2LL * K);
    float ga[16], up[16], v[16];
    load_bf16x8(row + k0, ga);         load_bf16x8(row + k0 + 8, ga + 8);
    load_bf16x8(row + K + k0, up);     load_bf16x8(row + K + k0 + 8, up + 8);
    if (inv_s) {
        float s[16];
        load_bf16x8(inv_s + k0, s); load_bf16x8(inv_s + k0 + 8, s + 8);
        #pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = silu_f32(ga[i]) * up[i] * s[i];
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = silu_f32(ga[i]) * up[i];
    }
    uint2 q_u2;
    uint8_t bs_u8;
    pack_16_to_nvfp4(v, ts, &q_u2, &bs_u8);
    *reinterpret_cast<uint2*>(q_out + (static_cast<int64_t>(r) * ng + g) * 8LL) = q_u2;
    bs_out[bs_idx] = bs_u8;
}

/* Concat+SwiGLU spec quant: [attn[M,H] | swiglu(mlp_gu[M,2*mlp_h])] [* inv_s], 1-pass with ts0. */
__global__ void nvfp4_concat_swiglu_quant_spec_kernel(
    const __nv_bfloat16* __restrict__ attn,
    const __nv_bfloat16* __restrict__ mlp_gu,
    const __nv_bfloat16* __restrict__ inv_s,
    uint32_t* __restrict__ max_u32,
    uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ bs_out,
    int32_t M, int32_t M_pad16, int32_t M_pad128, int32_t H, int32_t mlp_h, float ts0)
{
    int32_t K = H + mlp_h;
    int32_t ng = K >> 4;
    int32_t n_col_blocks = (ng + 3) >> 2;
    int32_t r = static_cast<int32_t>(blockIdx.x);
    int32_t g = static_cast<int32_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    if (r >= M_pad128) return;
    if (r >= M) {
        if (g < ng) {
            size_t bs_idx = swizzle_bscale_idx(r, g, n_col_blocks);
            bs_out[bs_idx] = 0u;
            if (r < M_pad16)
                *reinterpret_cast<uint2*>(q_out + (static_cast<int64_t>(r) * ng + g) * 8LL) = make_uint2(0u, 0u);
        }
        return; /* uniform across all 256 threads in CTA */
    }
    float lm = 0.0f;
    if (g < ng) {
        size_t bs_idx = swizzle_bscale_idx(r, g, n_col_blocks);
        int32_t k0 = g << 4;
        float v[16];
        if (k0 < H) {
            const __nv_bfloat16* ap = attn + static_cast<int64_t>(r) * H + k0;
            load_bf16x8(ap, v); load_bf16x8(ap + 8, v + 8);
        } else {
            int32_t m0 = k0 - H;
            const __nv_bfloat16* row = mlp_gu + static_cast<int64_t>(r) * (2LL * mlp_h);
            float ga[16], up[16];
            load_bf16x8(row + m0, ga);             load_bf16x8(row + m0 + 8, ga + 8);
            load_bf16x8(row + mlp_h + m0, up);     load_bf16x8(row + mlp_h + m0 + 8, up + 8);
            #pragma unroll
            for (int i = 0; i < 16; ++i) v[i] = silu_f32(ga[i]) * up[i];
        }
        if (inv_s) {
            float s[16];
            load_bf16x8(inv_s + k0, s); load_bf16x8(inv_s + k0 + 8, s + 8);
            #pragma unroll
            for (int i = 0; i < 16; ++i) v[i] *= s[i];
        }
        #pragma unroll
        for (int i = 0; i < 16; ++i) lm = fmaxf(lm, abs_finite(v[i]));
        uint2 q_u2;
        uint8_t bs_u8;
        pack_16_to_nvfp4(v, ts0, &q_u2, &bs_u8);
        *reinterpret_cast<uint2*>(q_out + (static_cast<int64_t>(r) * ng + g) * 8LL) = q_u2;
        bs_out[bs_idx] = bs_u8;
    }
    lm = warp_max_f32(lm);
    __shared__ float s_w[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) s_w[warp] = lm;
    __syncthreads();
    if (warp == 0) {
        float bm = (lane < 8) ? s_w[lane] : 0.0f;
        bm = warp_max_f32(bm);
        if (lane == 0 && bm > 0.0f) atomic_max_pos_f32(max_u32, bm);
    }
}

/* K-22b2: 1-pass SwiGLU NVFP4 quant writing columns [col_ng0 .. col_ng0 + mlp_h/16) into a wider
 * [M_pad, out_ng] concat buffer whose [0 .. col_ng0) attn columns were already emitted in-kernel
 * by sage_attn_qkv_nvfp4_bf16 (skips 4.15 GB of d_attn BF16 write+read on FLUX.2 Klein 9B!). */
__global__ void nvfp4_swiglu_quant_coloff_kernel(
    const __nv_bfloat16* __restrict__ mlp_gu,
    const __nv_bfloat16* __restrict__ inv_s_mlp, /* nullable: points to inv_s + H */
    const float* __restrict__ d_tscale,
    uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ bs_out,
    int32_t M, int32_t M_pad16, int32_t M_pad128,
    int32_t mlp_h, int32_t col_ng0, int32_t out_ng)
{
    int32_t mlp_ng = mlp_h >> 4;
    int32_t g_m = static_cast<int32_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    int32_t r = static_cast<int32_t>(blockIdx.x);
    if (g_m >= mlp_ng || r >= M_pad128) return;
    int32_t g_out = col_ng0 + g_m;
    int32_t n_col_blocks = (out_ng + 3) >> 2;
    size_t bs_idx = swizzle_bscale_idx(r, g_out, n_col_blocks);
    if (r >= M) {
        bs_out[bs_idx] = 0u;
        if (r < M_pad16)
            *reinterpret_cast<uint2*>(q_out + (static_cast<int64_t>(r) * out_ng + g_out) * 8LL) = make_uint2(0u, 0u);
        return;
    }
    float ts = *d_tscale;
    if (!isfinite(ts) || !(ts > 0.0f)) ts = 1.0f;
    int32_t m0 = g_m << 4;
    const __nv_bfloat16* row = mlp_gu + static_cast<int64_t>(r) * (2LL * mlp_h);
    float ga[16], up[16], v[16];
    load_bf16x8(row + m0, ga);         load_bf16x8(row + m0 + 8, ga + 8);
    load_bf16x8(row + mlp_h + m0, up); load_bf16x8(row + mlp_h + m0 + 8, up + 8);
    if (inv_s_mlp) {
        float s[16];
        load_bf16x8(inv_s_mlp + m0, s); load_bf16x8(inv_s_mlp + m0 + 8, s + 8);
        #pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = silu_f32(ga[i]) * up[i] * s[i];
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = silu_f32(ga[i]) * up[i];
    }
    uint2 q_u2;
    uint8_t bs_u8;
    pack_16_to_nvfp4(v, ts, &q_u2, &bs_u8);
    *reinterpret_cast<uint2*>(q_out + (static_cast<int64_t>(r) * out_ng + g_out) * 8LL) = q_u2;
    bs_out[bs_idx] = bs_u8;
}

/* Concat+SwiGLU zero-host-sync overflow fallback re-quant. */
__global__ void nvfp4_concat_swiglu_quant_if_overflow_kernel(
    const __nv_bfloat16* __restrict__ attn,
    const __nv_bfloat16* __restrict__ mlp_gu,
    const __nv_bfloat16* __restrict__ inv_s,
    const float* __restrict__ d_tscale,
    uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ bs_out,
    int32_t M, int32_t M_pad16, int32_t M_pad128, int32_t H, int32_t mlp_h, float ts0)
{
    float ts_chk = *d_tscale;
    if (!(ts_chk > ts0)) return; /* no overflow: spec output already exact */

    int32_t K = H + mlp_h;
    int32_t ng = K >> 4;
    int32_t n_col_blocks = (ng + 3) >> 2;
    int32_t r = static_cast<int32_t>(blockIdx.x);
    int32_t g = static_cast<int32_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    if (g >= ng || r >= M_pad128) return;

    size_t bs_idx = swizzle_bscale_idx(r, g, n_col_blocks);
    if (r >= M) {
        bs_out[bs_idx] = 0u;
        if (r < M_pad16)
            *reinterpret_cast<uint2*>(q_out + (static_cast<int64_t>(r) * ng + g) * 8LL) = make_uint2(0u, 0u);
        return;
    }
    float ts = ts_chk;
    if (!isfinite(ts) || !(ts > 0.0f)) ts = 1.0f;
    int32_t k0 = g << 4;
    float v[16];
    if (k0 < H) {
        const __nv_bfloat16* ap = attn + static_cast<int64_t>(r) * H + k0;
        load_bf16x8(ap, v); load_bf16x8(ap + 8, v + 8);
    } else {
        int32_t m0 = k0 - H;
        const __nv_bfloat16* row = mlp_gu + static_cast<int64_t>(r) * (2LL * mlp_h);
        float ga[16], up[16];
        load_bf16x8(row + m0, ga);             load_bf16x8(row + m0 + 8, ga + 8);
        load_bf16x8(row + mlp_h + m0, up);     load_bf16x8(row + mlp_h + m0 + 8, up + 8);
        #pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = silu_f32(ga[i]) * up[i];
    }
    if (inv_s) {
        float s[16];
        load_bf16x8(inv_s + k0, s); load_bf16x8(inv_s + k0 + 8, s + 8);
        #pragma unroll
        for (int i = 0; i < 16; ++i) v[i] *= s[i];
    }
    uint2 q_u2;
    uint8_t bs_u8;
    pack_16_to_nvfp4(v, ts, &q_u2, &bs_u8);
    *reinterpret_cast<uint2*>(q_out + (static_cast<int64_t>(r) * ng + g) * 8LL) = q_u2;
    bs_out[bs_idx] = bs_u8;
}

/* ---- Fused AdaLN + NVFP4 1-pass quant (register-resident, ng <= 256) ---- */
__global__ void nvfp4_adaln_quant_1pass_reg_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ scale0,
    const __nv_bfloat16* __restrict__ shift0,
    const __nv_bfloat16* __restrict__ scale1,
    const __nv_bfloat16* __restrict__ shift1,
    int32_t span0_len,
    const __nv_bfloat16* __restrict__ inv_s,
    const float* __restrict__ d_tscale,
    uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ bs_out,
    int32_t M, int32_t M_pad16, int32_t M_pad128, int32_t K, float eps)
{
    int32_t ng = K >> 4;
    int32_t n_col_blocks = (ng + 3) >> 2;
    int32_t r = static_cast<int32_t>(blockIdx.x);
    int32_t g = static_cast<int32_t>(threadIdx.x);
    if (r >= M_pad128) return;

    if (r >= M) {
        if (g < ng) {
            bs_out[swizzle_bscale_idx(r, g, n_col_blocks)] = 0u;
            if (r < M_pad16)
                *reinterpret_cast<uint2*>(q_out + (static_cast<int64_t>(r) * ng + g) * 8LL) = make_uint2(0u, 0u);
        }
        return;
    }

    /* Pass 1: load x once into registers (kept warm for Pass 3). */
    int32_t k0 = g << 4;
    const __nv_bfloat16* xp = x + static_cast<int64_t>(r) * K + k0;
    float v[16];
    if (g < ng) {
        load_bf16x8(xp,     v);
        load_bf16x8(xp + 8, v + 8);
    }
    /* Bit-exact adaln_bf16_kernel reduction: element-wise stride-256 sum + xor-butterfly warp_sum. */
    const __nv_bfloat16* xr = x + static_cast<int64_t>(r) * K;
    float ls2 = 0.0f;
    for (int32_t c = threadIdx.x; c < K; c += blockDim.x) ls2 += __bfloat162float(xr[c]);
    ls2 = warp_sum(ls2);
    __shared__ float s_w[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int n_warps = blockDim.x >> 5;
    if (lane == 0) s_w[warp] = ls2;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < n_warps) ? s_w[lane] : 0.0f;
        w = warp_sum(w);
        if (lane == 0) s_w[0] = w;
    }
    __syncthreads();
    float mean = s_w[0] / static_cast<float>(K);
    __syncthreads();

    /* Pass 2: exact two-pass variance, same order as adaln_bf16_kernel. */
    float lv = 0.0f;
    for (int32_t c = threadIdx.x; c < K; c += blockDim.x) {
        float d = __bfloat162float(xr[c]) - mean;
        lv = fmaf(d, d, lv);
    }
    lv = warp_sum(lv);
    if (lane == 0) s_w[warp] = lv;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < n_warps) ? s_w[lane] : 0.0f;
        w = warp_sum(w);
        if (lane == 0) s_w[0] = w;
    }
    __syncthreads();
    float istd = rsqrtf(s_w[0] / static_cast<float>(K) + eps);
    __syncthreads();

    if (g >= ng) return;

    /* Pass 3: AdaLN + optional inv_smooth + quantize/pack. */
    const __nv_bfloat16* sc_p = (scale1 != nullptr && r >= span0_len) ? scale1 : scale0;
    const __nv_bfloat16* sh_p = (scale1 != nullptr && r >= span0_len) ? shift1 : shift0;
    float y[16];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        float sc_t[8], sh_t[8];
        load_bf16x8(sc_p + k0 + h * 8, sc_t);
        load_bf16x8(sh_p + k0 + h * 8, sh_t);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int i = h * 8 + j;
            y[i] = fmaf((v[i] - mean) * istd, 1.0f + sc_t[j], sh_t[j]);
            y[i] = __bfloat162float(__float2bfloat16(y[i]));
        }
    }
    if (inv_s != nullptr) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            float s_t[8];
            load_bf16x8(inv_s + k0 + h * 8, s_t);
            #pragma unroll
            for (int j = 0; j < 8; ++j) y[h * 8 + j] *= s_t[j];
        }
    }
    float ts = *d_tscale;
    if (!isfinite(ts) || !(ts > 0.0f)) ts = 1.0f;
    uint2 q_u2;
    uint8_t bs_u8;
    pack_16_to_nvfp4(y, ts, &q_u2, &bs_u8);
    *reinterpret_cast<uint2*>(q_out + (static_cast<int64_t>(r) * ng + g) * 8LL) = q_u2;
    bs_out[swizzle_bscale_idx(r, g, n_col_blocks)] = bs_u8;
}

/* ---- K-21c-1: Fused gated_residual_add + AdaLN + NVFP4 1-pass quant (register-resident two-pass LayerNorm) ---- */
__global__ void nvfp4_gated_res_adaln_quant_1pass_reg_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ gate0,
    const __nv_bfloat16* __restrict__ gate1,
    const __nv_bfloat16* __restrict__ scale0,
    const __nv_bfloat16* __restrict__ shift0,
    const __nv_bfloat16* __restrict__ scale1,
    const __nv_bfloat16* __restrict__ shift1,
    int32_t span0_len,
    const __nv_bfloat16* __restrict__ inv_s,
    const float* __restrict__ d_tscale,
    uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ bs_out,
    int32_t M, int32_t M_pad16, int32_t M_pad128, int32_t K, float eps)
{
    int32_t ng = K >> 4;
    int32_t n_col_blocks = (ng + 3) >> 2;
    int32_t r = static_cast<int32_t>(blockIdx.x);
    int32_t g = static_cast<int32_t>(threadIdx.x);
    if (r >= M_pad128) return;

    if (r >= M) {
        if (g < ng) {
            bs_out[swizzle_bscale_idx(r, g, n_col_blocks)] = 0u;
            if (r < M_pad16)
                *reinterpret_cast<uint2*>(q_out + (static_cast<int64_t>(r) * ng + g) * 8LL) = make_uint2(0u, 0u);
        }
        return;
    }

    bool is_s1 = (scale1 != nullptr && r >= span0_len);
    const __nv_bfloat16* gp = is_s1 ? gate1 : gate0;
    const __nv_bfloat16* sc_p = is_s1 ? scale1 : scale0;
    const __nv_bfloat16* sh_p = is_s1 ? shift1 : shift0;

    int32_t k0 = g << 4;
    __shared__ __nv_bfloat16 s_x[4096];
    float v[16];
    if (g < ng) {
        const __nv_bfloat16* xp = x + static_cast<int64_t>(r) * K + k0;
        const __nv_bfloat16* op = out + static_cast<int64_t>(r) * K + k0;
        const __nv_bfloat16* gpp = gp + k0;

        uint4 xr0 = *reinterpret_cast<const uint4*>(xp);
        uint4 xr1 = *reinterpret_cast<const uint4*>(xp + 8);
        uint4 or0 = *reinterpret_cast<const uint4*>(op);
        uint4 or1 = *reinterpret_cast<const uint4*>(op + 8);
        uint4 gr0 = *reinterpret_cast<const uint4*>(gpp);
        uint4 gr1 = *reinterpret_cast<const uint4*>(gpp + 8);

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

        *reinterpret_cast<uint4*>(x + static_cast<int64_t>(r) * K + k0) = yr0;
        *reinterpret_cast<uint4*>(x + static_cast<int64_t>(r) * K + k0 + 8) = yr1;
        *reinterpret_cast<uint4*>(s_x + k0)     = yr0;
        *reinterpret_cast<uint4*>(s_x + k0 + 8) = yr1;

        auto unpack_pair = [](uint32_t yu, float& a, float& b) {
            __nv_bfloat162 yb;
            memcpy(&yb, &yu, 4);
            float2 yf = __bfloat1622float2(yb);
            a = yf.x; b = yf.y;
        };
        unpack_pair(yr0.x, v[0],  v[1]);  unpack_pair(yr0.y, v[2],  v[3]);
        unpack_pair(yr0.z, v[4],  v[5]);  unpack_pair(yr0.w, v[6],  v[7]);
        unpack_pair(yr1.x, v[8],  v[9]);  unpack_pair(yr1.y, v[10], v[11]);
        unpack_pair(yr1.z, v[12], v[13]); unpack_pair(yr1.w, v[14], v[15]);
    }

    /* Bit-exact stride-256 two-pass LayerNorm via 8 KiB SMEM (0 global re-reads, 0-ULP vs adaln_bf16_kernel!). */
    __syncthreads();
    float ls = 0.0f;
    for (int32_t c = threadIdx.x; c < K; c += blockDim.x) ls += __bfloat162float(s_x[c]);
    ls = warp_sum(ls);
    __shared__ float s_w[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int n_warps = blockDim.x >> 5;
    if (lane == 0) s_w[warp] = ls;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < n_warps) ? s_w[lane] : 0.0f;
        w = warp_sum(w);
        if (lane == 0) s_w[0] = w;
    }
    __syncthreads();
    float mean = s_w[0] / static_cast<float>(K);
    __syncthreads();

    float lv = 0.0f;
    for (int32_t c = threadIdx.x; c < K; c += blockDim.x) {
        float d = __bfloat162float(s_x[c]) - mean;
        lv = fmaf(d, d, lv);
    }
    lv = warp_sum(lv);
    if (lane == 0) s_w[warp] = lv;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < n_warps) ? s_w[lane] : 0.0f;
        w = warp_sum(w);
        if (lane == 0) s_w[0] = w;
    }
    __syncthreads();
    float istd = rsqrtf(s_w[0] / static_cast<float>(K) + eps);
    __syncthreads();

    if (g >= ng) return;

    /* Pass 3: AdaLN + optional inv_smooth + quantize/pack. */
    float y[16];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        float sc_t[8], sh_t[8];
        load_bf16x8(sc_p + k0 + h * 8, sc_t);
        load_bf16x8(sh_p + k0 + h * 8, sh_t);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int i = h * 8 + j;
            y[i] = fmaf((v[i] - mean) * istd, 1.0f + sc_t[j], sh_t[j]);
            y[i] = __bfloat162float(__float2bfloat16(y[i]));
        }
    }
    if (inv_s != nullptr) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            float s_t[8];
            load_bf16x8(inv_s + k0 + h * 8, s_t);
            #pragma unroll
            for (int j = 0; j < 8; ++j) y[h * 8 + j] *= s_t[j];
        }
    }
    float ts = *d_tscale;
    if (!isfinite(ts) || !(ts > 0.0f)) ts = 1.0f;
    uint2 q_u2;
    uint8_t bs_u8;
    pack_16_to_nvfp4(y, ts, &q_u2, &bs_u8);
    *reinterpret_cast<uint2*>(q_out + (static_cast<int64_t>(r) * ng + g) * 8LL) = q_u2;
    bs_out[swizzle_bscale_idx(r, g, n_col_blocks)] = bs_u8;
}

/* ---- Fused AdaLN + NVFP4 1-pass quant (generic fallback, ng > 256) ---- */
__global__ void nvfp4_adaln_quant_1pass_wide_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ scale0,
    const __nv_bfloat16* __restrict__ shift0,
    const __nv_bfloat16* __restrict__ scale1,
    const __nv_bfloat16* __restrict__ shift1,
    int32_t span0_len,
    const __nv_bfloat16* __restrict__ inv_s,
    const float* __restrict__ d_tscale,
    uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ bs_out,
    int32_t M, int32_t M_pad16, int32_t M_pad128, int32_t K, float eps)
{
    int32_t ng = K >> 4;
    int32_t n_col_blocks = (ng + 3) >> 2;
    int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= M_pad128) return;

    if (r >= M) {
        for (int32_t g = threadIdx.x; g < ng; g += blockDim.x) {
            bs_out[swizzle_bscale_idx(r, g, n_col_blocks)] = 0u;
            if (r < M_pad16)
                *reinterpret_cast<uint2*>(q_out + (static_cast<int64_t>(r) * ng + g) * 8LL) = make_uint2(0u, 0u);
        }
        return;
    }

    /* Bit-exact adaln_bf16_kernel reduction: element-wise stride-256 sum + xor-butterfly warp_sum. */
    const __nv_bfloat16* xr = x + static_cast<int64_t>(r) * K;
    float ls = 0.0f;
    for (int32_t c = threadIdx.x; c < K; c += blockDim.x) ls += __bfloat162float(xr[c]);
    ls = warp_sum(ls);
    __shared__ float s_w[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int n_warps = blockDim.x >> 5;
    if (lane == 0) s_w[warp] = ls;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < n_warps) ? s_w[lane] : 0.0f;
        w = warp_sum(w);
        if (lane == 0) s_w[0] = w;
    }
    __syncthreads();
    float mean = s_w[0] / static_cast<float>(K);
    __syncthreads();

    /* Pass 2: variance, same order as adaln_bf16_kernel. */
    float lv = 0.0f;
    for (int32_t c = threadIdx.x; c < K; c += blockDim.x) {
        float d = __bfloat162float(xr[c]) - mean;
        lv = fmaf(d, d, lv);
    }
    lv = warp_sum(lv);
    if (lane == 0) s_w[warp] = lv;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < n_warps) ? s_w[lane] : 0.0f;
        w = warp_sum(w);
        if (lane == 0) s_w[0] = w;
    }
    __syncthreads();
    float istd = rsqrtf(s_w[0] / static_cast<float>(K) + eps);
    __syncthreads();

    /* Pass 3: AdaLN + quantize/pack. */
    const __nv_bfloat16* sc_p = (scale1 != nullptr && r >= span0_len) ? scale1 : scale0;
    const __nv_bfloat16* sh_p = (scale1 != nullptr && r >= span0_len) ? shift1 : shift0;
    float ts = *d_tscale;
    if (!isfinite(ts) || !(ts > 0.0f)) ts = 1.0f;
    for (int32_t g = threadIdx.x; g < ng; g += blockDim.x) {
        int32_t k0 = g << 4;
        const __nv_bfloat16* xp = x + static_cast<int64_t>(r) * K + k0;
        float v[16];
        load_bf16x8(xp,     v);
        load_bf16x8(xp + 8, v + 8);
        float y[16];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            float sc_t[8], sh_t[8];
            load_bf16x8(sc_p + k0 + h * 8, sc_t);
            load_bf16x8(sh_p + k0 + h * 8, sh_t);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int i = h * 8 + j;
                y[i] = fmaf((v[i] - mean) * istd, 1.0f + sc_t[j], sh_t[j]);
                y[i] = __bfloat162float(__float2bfloat16(y[i]));
            }
        }
        if (inv_s != nullptr) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                float s_t[8];
                load_bf16x8(inv_s + k0 + h * 8, s_t);
                #pragma unroll
                for (int j = 0; j < 8; ++j) y[h * 8 + j] *= s_t[j];
            }
        }
        uint2 q_u2;
        uint8_t bs_u8;
        pack_16_to_nvfp4(y, ts, &q_u2, &bs_u8);
        *reinterpret_cast<uint2*>(q_out + (static_cast<int64_t>(r) * ng + g) * 8LL) = q_u2;
        bs_out[swizzle_bscale_idx(r, g, n_col_blocks)] = bs_u8;
    }
}

__global__ void nvfp4_prep_alpha_beta_kernel(
    const float* __restrict__ tscale_x, float tscale_w, float beta_val, float* __restrict__ ab_out)
{
    float tx = *tscale_x;
    float a = tx * tscale_w;
    ab_out[0] = isfinite(a) ? a : 0.0f;
    ab_out[1] = beta_val;
}

__global__ void nvfp4_scale_copy_kernel(
    const float* __restrict__ src, float* __restrict__ dst, float mult)
{
    float v = (*src) * mult;
    *dst = (isfinite(v) && v > 0.0f) ? v : 1.0f;
}

/* Cached per-device compute capability (major*10 + minor). */
static std::atomic<int> g_dev_cc[16];

static int get_device_cc(int dev) {
    if (dev >= 0 && dev < 16) {
        int c = g_dev_cc[dev].load(std::memory_order_acquire);
        if (c > 0) return c;
    }
    int maj = 0, min = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess)
        return 0;
    int cc = maj * 10 + min;
    if (dev >= 0 && dev < 16) g_dev_cc[dev].store(cc, std::memory_order_release);
    return cc;
}

#if FDIT_HAS_CUDA_NVFP4
struct Nvfp4AlgoKey {
    int32_t dev, M, N, K, has_res;
    bool operator==(const Nvfp4AlgoKey& o) const {
        return dev == o.dev && M == o.M && N == o.N && K == o.K && has_res == o.has_res;
    }
};
struct Nvfp4CachedAlgo {
    cublasLtMatmulAlgo_t algo{};
    size_t ws_size = 0; /* #395 P2-1: record required workspace so smaller-ws callers re-query safely */
};
struct Nvfp4AlgoKeyHash {
    size_t operator()(const Nvfp4AlgoKey& k) const {
        uint64_t h = static_cast<uint64_t>(k.dev) * 0x9e3779b97f4a7c15ULL;
        h ^= static_cast<uint64_t>(k.M) * 0xbf58476d1ce4e5b9ULL;
        h ^= static_cast<uint64_t>(k.N) * 0x94d049bb133111ebULL;
        h ^= (static_cast<uint64_t>(k.K) << 1) | static_cast<uint64_t>(k.has_res & 1);
        return static_cast<size_t>(h ^ (h >> 30));
    }
};
static std::mutex g_algo_mu;
static std::mutex g_disk_mu; /* guards the shared .tmp.<pid> disk cache file across threads. */
static std::unordered_map<Nvfp4AlgoKey, Nvfp4CachedAlgo, Nvfp4AlgoKeyHash> g_algo_cache;

/* ---- J-6: persistent cuBLASLt NVFP4 autotune winner disk cache ----
 * Stores the heuristic INDEX (not raw algo bytes) keyed by a strict hardware/driver/CUDA
 * tuple so upgrades never load a stale algo. Atomic write; silently skips I/O on failure. */
static uint64_t nvfp4_algo_sig(const cublasLtMatmulAlgo_t& a) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int i = 0; i < 8; ++i) { h ^= static_cast<uint64_t>(a.data[i]); h *= 0x100000001b3ULL; }
    return h;
}

#ifdef _WIN32
static std::wstring nvfp4_utf8_to_wide(const std::string& s) {
    if (s.empty()) return std::wstring();
    int wl = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (wl <= 1) return std::wstring();
    std::wstring w(static_cast<size_t>(wl - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, &w[0], wl);
    return w;
}
static std::string nvfp4_wide_to_utf8(const wchar_t* ws) {
    if (!ws || !*ws) return std::string();
    int ul = WideCharToMultiByte(CP_UTF8, 0, ws, -1, nullptr, 0, nullptr, nullptr);
    if (ul <= 1) return std::string();
    std::string u(static_cast<size_t>(ul - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, ws, -1, &u[0], ul, nullptr, nullptr);
    return u;
}
#endif

static FILE* nvfp4_fopen_utf8(const std::string& path, const char* mode) {
#ifdef _WIN32
    std::wstring wp = nvfp4_utf8_to_wide(path);
    std::wstring wm = nvfp4_utf8_to_wide(mode);
    if (wp.empty() || wm.empty()) return nullptr;
    return _wfopen(wp.c_str(), wm.c_str());
#else
    return fopen(path.c_str(), mode);
#endif
}

static void nvfp4_remove_utf8(const std::string& path) {
#ifdef _WIN32
    std::wstring wp = nvfp4_utf8_to_wide(path);
    if (!wp.empty()) _wremove(wp.c_str());
#else
    remove(path.c_str());
#endif
}

static std::string nvfp4_cache_path() {
#ifdef _WIN32
    const wchar_t* wenv = _wgetenv(L"FDIT_NVFP4_ALGO_CACHE");
    if (wenv) {
        std::string s = nvfp4_wide_to_utf8(wenv);
        if (s.empty() || s == "0" || s == "off") return std::string(); /* explicit disable */
        return s;
    }
    const wchar_t* wla = _wgetenv(L"LOCALAPPDATA");
    std::string la = nvfp4_wide_to_utf8(wla);
    if (la.empty()) return std::string();
    return la + "\\ferrite-dit\\nvfp4_lt_v1.txt";
#else
    const char* env = std::getenv("FDIT_NVFP4_ALGO_CACHE");
    if (env) {
        std::string s(env);
        if (s.empty() || s == "0" || s == "off") return std::string(); /* explicit disable */
        return s;
    }
    const char* xdg = std::getenv("XDG_CACHE_HOME");
    const char* home = std::getenv("HOME");
    std::string base = (xdg && *xdg) ? std::string(xdg)
                   : ((home && *home) ? std::string(home) + "/.cache" : std::string());
    if (base.empty()) return std::string();
    return base + "/ferrite-dit/nvfp4_lt_v1.txt";
#endif
}

static void nvfp4_mkdir_parents(const std::string& p) {
    for (size_t i = 1; i < p.size(); ++i) {
        if (p[i] == '/' || p[i] == '\\') {
            std::string d = p.substr(0, i);
#ifdef _WIN32
            if (d.size() == 2 && d[1] == ':') continue;
            std::wstring wd = nvfp4_utf8_to_wide(d);
            if (!wd.empty()) _wmkdir(wd.c_str());
#else
            mkdir(d.c_str(), 0755);
#endif
        }
    }
}

static std::string nvfp4_disk_key(int cc_maj, int cc_min, int smc, int M, int N, int K, int flags, int n_ret) {
    char buf[256];
    snprintf(buf, sizeof(buf), "FDIT_NVFP4_LT_V1_%d_%d_%d_%d_%d_%d_%d_%d_%d_%d",
             cc_maj, cc_min, smc, (int)cublasLtGetVersion(), (int)CUDART_VERSION, M, N, K, flags, n_ret);
    return std::string(buf);
}

static bool nvfp4_disk_load(const std::string& key, int& out_idx, uint64_t& out_sig) {
    const std::string path = nvfp4_cache_path();
    if (path.empty()) return false;
    std::lock_guard<std::mutex> lk(g_disk_mu);
    FILE* f = nvfp4_fopen_utf8(path, "rb");
    if (!f) return false;
    char line[512], k[256];
    long idx = 0; unsigned long long sig = 0;
    int count = 0; bool found = false;
    while (fgets(line, sizeof(line), f)) {
        if (++count > 4096) break; /* cap parsed entries; reject malformed cleanly */
        if (sscanf(line, "%255s %ld %llx", k, &idx, &sig) == 3 && key == k && idx >= 0 && idx <= INT_MAX) {
            out_idx = static_cast<int>(idx); out_sig = static_cast<uint64_t>(sig); found = true; break;
        }
    }
    fclose(f);
    return found;
}

static bool nvfp4_atomic_rename(const std::string& tmp, const std::string& dst) {
#ifdef _WIN32
    std::wstring wt = nvfp4_utf8_to_wide(tmp);
    std::wstring wd = nvfp4_utf8_to_wide(dst);
    if (wt.empty() || wd.empty()) return false;
    return MoveFileExW(wt.c_str(), wd.c_str(), MOVEFILE_REPLACE_EXISTING) != 0;
#else
    return rename(tmp.c_str(), dst.c_str()) == 0;
#endif
}

static void nvfp4_disk_save(const std::string& key, int idx, uint64_t sig) {
    const std::string path = nvfp4_cache_path();
    if (path.empty()) return;
    std::lock_guard<std::mutex> lk(g_disk_mu);
    nvfp4_mkdir_parents(path);

    /* Load existing valid entries (cap 4096), drop any stale line for this key. */
    std::vector<std::string> lines;
    {
        FILE* f = nvfp4_fopen_utf8(path, "rb");
        if (f) {
            char line[512]; int count = 0;
            while (fgets(line, sizeof(line), f) && ++count <= 4096) {
                char k[256]; long li = 0; unsigned long long ls = 0;
                if (sscanf(line, "%255s %ld %llx", k, &li, &ls) == 3 && li >= 0 && li <= INT_MAX && key != k && lines.size() < 4095) {
                    std::string s(line);
                    if (!s.empty() && s.back() != '\n') s.push_back('\n');
                    lines.push_back(s);
                }
            }
            fclose(f);
        }
    }

    char nl[512];
    snprintf(nl, sizeof(nl), "%s %d %llx\n", key.c_str(), idx, static_cast<unsigned long long>(sig));
    lines.push_back(std::string(nl));

    int pid = 0;
#ifdef _WIN32
    pid = _getpid();
#else
    pid = static_cast<int>(getpid());
#endif
    const std::string tmp = path + ".tmp." + std::to_string(pid);
    FILE* out = nvfp4_fopen_utf8(tmp, "wb");
    if (!out) return;
    bool ok = true;
    for (const std::string& s : lines) { if (fprintf(out, "%s", s.c_str()) < 0) { ok = false; break; } }
    int ff = fflush(out); int fc = fclose(out); if (ff != 0 || fc != 0) ok = false;
    if (ok && nvfp4_atomic_rename(tmp, path)) return;
    nvfp4_remove_utf8(tmp); /* clean up temp file on failure */
}
#endif

static constexpr int32_t kNvfp4MaxM = 16777216;
static constexpr int32_t kNvfp4MaxK = 1048576;

static int32_t round_up_i32(int32_t x, int32_t a) {
    int64_t r = ((static_cast<int64_t>(x) + static_cast<int64_t>(a) - 1LL) / static_cast<int64_t>(a)) * static_cast<int64_t>(a);
    return static_cast<int32_t>(r);
}

} /* namespace */

/* =====================================================================
 * FD-W32l Speed-of-Light NVFP4 kernels — file-scope static __global__ OUTSIDE
 * namespace { (internal linkage => ZERO new global symbols; nm -g stays exact
 * 11/11 fdit_* C ABI exports). Legacy kernels above stay verbatim for dynamic
 * per-call rollback via getenv("FDIT_NVFP4_SOL_LEGACY") == "1" (re-read on
 * EVERY public/detail call — never cached in a static bool!).
 * ===================================================================== */

static bool nvfp4_sol_legacy_enabled() {
    const char* e = std::getenv("FDIT_NVFP4_SOL_LEGACY");
    return (e != nullptr && e[0] == '1' && e[1] == '\0');
}

/* Zero-waste blockDim for the quant-family SoL kernels: smallest POWER-OF-2 of
 * {32, 64, 128, 256} that is >= ng (grid.y == 1 -> zero idle tail lanes);
 * for ng > 256 use 128 when ng % 128 == 0 (exact multi-CTA coverage) else 256.
 * Power-of-2 only (no 192) keeps all 4 SM sub-partitions equally loaded; always a
 * multiple of 32 so every 4-lane bscale group stays inside one warp. */
static int32_t nvfp4_sol_quant_bd(int32_t ng) {
    if (ng > 256) return ((ng & 127) == 0) ? 128 : 256;
    if (ng <= 32)  return 32;
    if (ng <= 64)  return 64;
    if (ng <= 128) return 128;
    return 256;
}

/* Pack 4 consecutive lanes (g&3 == 0,1,2,3) into ONE 4B-aligned uint32_t STG.32 via
 * __shfl_down_sync(0xFFFFFFFFu, b0, 1/2/3). CRITICAL: NEVER return early on g >= ng
 * before calling this — all 32 lanes of every warp MUST execute the shuffle!
 * Writes only when g < ng && (threadIdx.x & 3) == 0 (ng is a multiple of 4 and warp
 * bases are multiples of 32, so every 4-lane group lives inside one warp). */
static __device__ __forceinline__ void nvfp4_store_bscale_u32_4lane(
    uint8_t* bs_out, int32_t r, int32_t g, int32_t ng, int32_t n_col_blocks, uint8_t bs_u8)
{
    uint32_t b0 = static_cast<uint32_t>(bs_u8);
    uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, b0, 1);
    uint32_t b2 = __shfl_down_sync(0xFFFFFFFFu, b0, 2);
    uint32_t b3 = __shfl_down_sync(0xFFFFFFFFu, b0, 3);
    if (g < ng && (threadIdx.x & 3) == 0) {
        uint32_t packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        *reinterpret_cast<uint32_t*>(bs_out + swizzle_bscale_idx(r, g, n_col_blocks)) = packed;
    }
}

/* (1) Division-free absmax (kills the legacy 64-bit i % vec_k modulo), templated on
 * kHasInvS so each specialization drops the dead branch entirely (regs ~40 -> ~22).
 * Max is associative+commutative over the same element multiset -> exact
 * 0-bit-diff vs legacy nvfp4_absmax_bf16_kernel. */
template <bool kHasInvS>
static __global__ void nvfp4_absmax_bf16_sol_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ inv_s,
    uint32_t* __restrict__ max_u32,
    int32_t M, int32_t K)
{
    int32_t vk = K >> 3;
    float lm = 0.0f;
    if (!kHasInvS) {
        /* Flat division-free 1D grid-stride over ALL vec-8 chunks (no row mapping at all).
         * Max is associative+commutative over the same element multiset -> exact 0-bit-diff. */
        int64_t total  = static_cast<int64_t>(M) * static_cast<int64_t>(vk);
        int64_t idx    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
        for (int64_t i = idx; i < total; i += stride) {
            float vx[8];
            load_bf16x8(x + (i << 3), vx);
            #pragma unroll
            for (int j = 0; j < 8; ++j) lm = fmaxf(lm, abs_finite(vx[j]));
        }
    } else {
        /* 2D row/col grid-stride: bd=256 when vk % 256 == 0 else bd=128 (4 warps);
         * vk is a multiple of 16 so K=3072/6144 give exactly vk/bd full iterations
         * per row -> 0% idle lanes either way. */
        for (int32_t r = static_cast<int32_t>(blockIdx.x); r < M; r += static_cast<int32_t>(gridDim.x)) {
            const __nv_bfloat16* row = x + static_cast<int64_t>(r) * K;
            for (int32_t c = static_cast<int32_t>(threadIdx.x); c < vk; c += static_cast<int32_t>(blockDim.x)) {
                int32_t k0 = c << 3;
                float vx[8], vs[8];
                load_bf16x8(row + k0, vx);
                load_bf16x8(inv_s + k0, vs);
                #pragma unroll
                for (int j = 0; j < 8; ++j) lm = fmaxf(lm, abs_finite(vx[j] * vs[j]));
            }
        }
    }
    lm = warp_max_f32(lm);
    __shared__ float s_w[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) s_w[warp] = lm;
    __syncthreads();
    if (warp == 0) {
        float bm = (lane < (blockDim.x >> 5)) ? s_w[lane] : 0.0f;
        bm = warp_max_f32(bm);
        if (lane == 0) atomic_max_pos_f32(max_u32, bm);
    }
}

/* (2) SoL quant: identical per-group math to legacy (exact 0-bit-diff) but coalesced
 * nvfp4_store_bscale_u32_4lane STG.32 block-scale stores on active AND padding rows. */
static __global__ void nvfp4_quant_bf16_sol_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ inv_s,
    const float* __restrict__ d_tscale,
    uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ bs_out,
    int32_t M, int32_t M_pad16, int32_t M_pad128, int32_t K)
{
    int32_t ng = K >> 4;
    int32_t n_col_blocks = (ng + 3) >> 2;
    int32_t r = static_cast<int32_t>(blockIdx.x); /* uniform across the whole CTA */
    int32_t g = static_cast<int32_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    if (r >= M_pad128) return;

    if (r >= M) { /* padding row: zero bscale via coalesced STG.32 + zero q rows */
        nvfp4_store_bscale_u32_4lane(bs_out, r, g, ng, n_col_blocks, 0u);
        if (g < ng && r < M_pad16)
            *reinterpret_cast<uint2*>(q_out + (static_cast<int64_t>(r) * ng + g) * 8LL) = make_uint2(0u, 0u);
        return;
    }

    float ts = *d_tscale;
    if (!isfinite(ts) || !(ts > 0.0f)) ts = 1.0f;
    int32_t k0 = g << 4;
    uint8_t bs_u8 = 0u;
    uint2 q_u2;
    if (g < ng) {
        float v[16];
        const __nv_bfloat16* xp = x + static_cast<int64_t>(r) * K + k0;
        load_bf16x8(xp,     v);
        load_bf16x8(xp + 8, v + 8);
        if (inv_s != nullptr) {
            float s[16];
            load_bf16x8(inv_s + k0,     s);
            load_bf16x8(inv_s + k0 + 8, s + 8);
            #pragma unroll
            for (int i = 0; i < 16; ++i) v[i] *= s[i];
        }
        pack_16_to_nvfp4(v, ts, &q_u2, &bs_u8);
        *reinterpret_cast<uint2*>(q_out + (static_cast<int64_t>(r) * ng + g) * 8LL) = q_u2;
    }
    nvfp4_store_bscale_u32_4lane(bs_out, r, g, ng, n_col_blocks, bs_u8); /* all lanes stay alive */
}

/* (3) SoL fused SwiGLU quant: exact 0-bit-diff vs legacy + coalesced STG.32 bscale. */
static __global__ void nvfp4_swiglu_quant_sol_kernel(
    const __nv_bfloat16* __restrict__ gu,
    const __nv_bfloat16* __restrict__ inv_s,
    const float* __restrict__ d_tscale,
    uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ bs_out,
    int32_t M, int32_t M_pad16, int32_t M_pad128, int32_t K)
{
    int32_t ng = K >> 4;
    int32_t n_col_blocks = (ng + 3) >> 2;
    int32_t r = static_cast<int32_t>(blockIdx.x); /* uniform across the whole CTA */
    int32_t g = static_cast<int32_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    if (r >= M_pad128) return;

    if (r >= M) {
        nvfp4_store_bscale_u32_4lane(bs_out, r, g, ng, n_col_blocks, 0u);
        if (g < ng && r < M_pad16)
            *reinterpret_cast<uint2*>(q_out + (static_cast<int64_t>(r) * ng + g) * 8LL) = make_uint2(0u, 0u);
        return;
    }

    float ts = *d_tscale;
    if (!isfinite(ts) || !(ts > 0.0f)) ts = 1.0f;
    int32_t k0 = g << 4;
    uint8_t bs_u8 = 0u;
    uint2 q_u2;
    if (g < ng) {
        const __nv_bfloat16* row = gu + static_cast<int64_t>(r) * (2LL * K);
        float v[16];
        /* 2x8 half-group loop: only ga[8]/up[8] live at once (regs ~61 -> ~42),
         * element-wise op order identical -> exact 0-bit-diff. */
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            float ga[8], up[8];
            load_bf16x8(row + k0 + h * 8, ga);
            load_bf16x8(row + K + k0 + h * 8, up);
            if (inv_s != nullptr) {
                float s[8];
                load_bf16x8(inv_s + k0 + h * 8, s);
                #pragma unroll
                for (int j = 0; j < 8; ++j) v[h * 8 + j] = silu_f32(ga[j]) * up[j] * s[j];
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) v[h * 8 + j] = silu_f32(ga[j]) * up[j];
            }
        }
        pack_16_to_nvfp4(v, ts, &q_u2, &bs_u8);
        *reinterpret_cast<uint2*>(q_out + (static_cast<int64_t>(r) * ng + g) * 8LL) = q_u2;
    }
    nvfp4_store_bscale_u32_4lane(bs_out, r, g, ng, n_col_blocks, bs_u8);
}

/* (4) SoL fused Concat+SwiGLU quant: exact 0-bit-diff vs legacy + coalesced STG.32 bscale. */
static __global__ void nvfp4_concat_swiglu_quant_sol_kernel(
    const __nv_bfloat16* __restrict__ attn,
    const __nv_bfloat16* __restrict__ mlp_gu,
    const __nv_bfloat16* __restrict__ inv_s,
    const float* __restrict__ d_tscale,
    uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ bs_out,
    int32_t M, int32_t M_pad16, int32_t M_pad128, int32_t H, int32_t mlp_h)
{
    int32_t K = H + mlp_h;
    int32_t ng = K >> 4;
    int32_t n_col_blocks = (ng + 3) >> 2;
    int32_t r = static_cast<int32_t>(blockIdx.x); /* uniform across the whole CTA */
    int32_t g = static_cast<int32_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    if (r >= M_pad128) return;

    if (r >= M) {
        nvfp4_store_bscale_u32_4lane(bs_out, r, g, ng, n_col_blocks, 0u);
        if (g < ng && r < M_pad16)
            *reinterpret_cast<uint2*>(q_out + (static_cast<int64_t>(r) * ng + g) * 8LL) = make_uint2(0u, 0u);
        return;
    }

    float ts = *d_tscale;
    if (!isfinite(ts) || !(ts > 0.0f)) ts = 1.0f;
    int32_t k0 = g << 4;
    uint8_t bs_u8 = 0u;
    uint2 q_u2;
    if (g < ng) {
        float v[16];
        if (k0 < H) { /* H is a multiple of 64 -> no group straddles the attn/mlp boundary */
            const __nv_bfloat16* ap = attn + static_cast<int64_t>(r) * H + k0;
            load_bf16x8(ap, v); load_bf16x8(ap + 8, v + 8);
        } else {
            int32_t m0 = k0 - H;
            const __nv_bfloat16* row = mlp_gu + static_cast<int64_t>(r) * (2LL * mlp_h);
            /* 2x8 half-group loop: only ga[8]/up[8] live at once (regs ~61 -> ~42),
             * element-wise op order identical -> exact 0-bit-diff. */
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                float ga[8], up[8];
                load_bf16x8(row + m0 + h * 8, ga);
                load_bf16x8(row + mlp_h + m0 + h * 8, up);
                #pragma unroll
                for (int j = 0; j < 8; ++j) v[h * 8 + j] = silu_f32(ga[j]) * up[j];
            }
        }
        if (inv_s != nullptr) {
            float s[16];
            load_bf16x8(inv_s + k0, s); load_bf16x8(inv_s + k0 + 8, s + 8);
            #pragma unroll
            for (int i = 0; i < 16; ++i) v[i] *= s[i];
        }
        pack_16_to_nvfp4(v, ts, &q_u2, &bs_u8);
        *reinterpret_cast<uint2*>(q_out + (static_cast<int64_t>(r) * ng + g) * 8LL) = q_u2;
    }
    nvfp4_store_bscale_u32_4lane(bs_out, r, g, ng, n_col_blocks, bs_u8);
}

/* (5) SoL fused AdaLN 1-pass quant, register-resident (ng <= 256, K <= 4096):
 * loads v[0..15] ONCE via 2x uint4 (load_bf16x8), computes Pass-1 mean AND Pass-2
 * two-pass variance DIRECTLY FROM REGISTERS (3x -> 1x DRAM!), disjoint SMEM
 * s_sum[8]/s_var[8]/s_bcast[2] (72 B, 4 barriers, zero WAR race). */
static __global__ void nvfp4_adaln_quant_1pass_reg_sol_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ scale0,
    const __nv_bfloat16* __restrict__ shift0,
    const __nv_bfloat16* __restrict__ scale1,
    const __nv_bfloat16* __restrict__ shift1,
    int32_t span0_len,
    const __nv_bfloat16* __restrict__ inv_s,
    const float* __restrict__ d_tscale,
    uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ bs_out,
    int32_t M, int32_t M_pad16, int32_t M_pad128, int32_t K, float eps)
{
    int32_t ng = K >> 4;
    int32_t n_col_blocks = (ng + 3) >> 2;
    int32_t r = static_cast<int32_t>(blockIdx.x); /* uniform across the whole CTA */
    int32_t g = static_cast<int32_t>(threadIdx.x);
    if (r >= M_pad128) return;

    if (r >= M) {
        nvfp4_store_bscale_u32_4lane(bs_out, r, g, ng, n_col_blocks, 0u);
        if (g < ng && r < M_pad16)
            *reinterpret_cast<uint2*>(q_out + (static_cast<int64_t>(r) * ng + g) * 8LL) = make_uint2(0u, 0u);
        return;
    }

    /* Load x ONCE into registers (kept warm for Pass 3 — eliminates both redundant DRAM reads). */
    int32_t k0 = g << 4;
    float v[16];
    if (g < ng) {
        const __nv_bfloat16* xp = x + static_cast<int64_t>(r) * K + k0;
        load_bf16x8(xp,     v);
        load_bf16x8(xp + 8, v + 8);
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = 0.0f;
    }

    /* Pass 1: mean straight from v[0..15] registers. */
    float ls = 0.0f;
    if (g < ng) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) ls += v[i];
    }
    ls = warp_sum(ls);
    __shared__ float s_sum[8];
    __shared__ float s_var[8];
    __shared__ float s_bcast[2];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) s_sum[warp] = ls;
    __syncthreads(); /* barrier 1 */
    if (warp == 0) {
        float w = (lane < 8) ? s_sum[lane] : 0.0f;
        w = warp_sum(w);
        if (lane == 0) s_bcast[0] = w;
    }
    __syncthreads(); /* barrier 2 */
    float mean = s_bcast[0] / static_cast<float>(K);

    /* Pass 2: exact two-pass variance from the SAME registers (g >= ng adds 0.0f!). */
    float lv = 0.0f;
    if (g < ng) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) { float d = v[i] - mean; lv = fmaf(d, d, lv); }
    }
    lv = warp_sum(lv);
    if (lane == 0) s_var[warp] = lv;
    __syncthreads(); /* barrier 3 */
    if (warp == 0) {
        float w = (lane < 8) ? s_var[lane] : 0.0f;
        w = warp_sum(w);
        if (lane == 0) s_bcast[1] = w;
    }
    __syncthreads(); /* barrier 4 */
    float istd = rsqrtf(s_bcast[1] / static_cast<float>(K) + eps);

    /* Pass 3: AdaLN + optional inv_smooth + quantize/pack (all 256 threads stay alive). */
    uint8_t bs_u8 = 0u;
    if (g < ng) {
        const __nv_bfloat16* sc_p = (scale1 != nullptr && r >= span0_len) ? scale1 : scale0;
        const __nv_bfloat16* sh_p = (scale1 != nullptr && r >= span0_len) ? shift1 : shift0;
        float y[16];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            float sc_t[8], sh_t[8];
            load_bf16x8(sc_p + k0 + h * 8, sc_t);
            load_bf16x8(sh_p + k0 + h * 8, sh_t);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int i = h * 8 + j;
                y[i] = fmaf((v[i] - mean) * istd, 1.0f + sc_t[j], sh_t[j]);
                y[i] = __bfloat162float(__float2bfloat16(y[i]));
            }
        }
        if (inv_s != nullptr) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                float s_t[8];
                load_bf16x8(inv_s + k0 + h * 8, s_t);
                #pragma unroll
                for (int j = 0; j < 8; ++j) y[h * 8 + j] *= s_t[j];
            }
        }
        float ts = *d_tscale;
        if (!isfinite(ts) || !(ts > 0.0f)) ts = 1.0f;
        uint2 q_u2;
        pack_16_to_nvfp4(y, ts, &q_u2, &bs_u8);
        *reinterpret_cast<uint2*>(q_out + (static_cast<int64_t>(r) * ng + g) * 8LL) = q_u2;
    }
    nvfp4_store_bscale_u32_4lane(bs_out, r, g, ng, n_col_blocks, bs_u8);
}

/* (6) SoL gated_residual_add + AdaLN 1-pass quant: eliminates the entire 8 KiB s_x[4096]
 * SMEM array and both scalar LDS.16 loops — yr via fma_pair, x written via 2x uint4,
 * unpacked into v[0..15] registers, mean + two-pass variance straight from registers
 * via disjoint s_sum[8]/s_var[8]/s_bcast[2] (72 B SMEM vs 8,224 B!). */
static __global__ void nvfp4_gated_res_adaln_quant_1pass_reg_sol_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ gate0,
    const __nv_bfloat16* __restrict__ gate1,
    const __nv_bfloat16* __restrict__ scale0,
    const __nv_bfloat16* __restrict__ shift0,
    const __nv_bfloat16* __restrict__ scale1,
    const __nv_bfloat16* __restrict__ shift1,
    int32_t span0_len,
    const __nv_bfloat16* __restrict__ inv_s,
    const float* __restrict__ d_tscale,
    uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ bs_out,
    int32_t M, int32_t M_pad16, int32_t M_pad128, int32_t K, float eps)
{
    int32_t ng = K >> 4;
    int32_t n_col_blocks = (ng + 3) >> 2;
    int32_t r = static_cast<int32_t>(blockIdx.x); /* uniform across the whole CTA */
    int32_t g = static_cast<int32_t>(threadIdx.x);
    if (r >= M_pad128) return;

    if (r >= M) {
        nvfp4_store_bscale_u32_4lane(bs_out, r, g, ng, n_col_blocks, 0u);
        if (g < ng && r < M_pad16)
            *reinterpret_cast<uint2*>(q_out + (static_cast<int64_t>(r) * ng + g) * 8LL) = make_uint2(0u, 0u);
        return;
    }

    bool is_s1 = (scale1 != nullptr && r >= span0_len);
    const __nv_bfloat16* gp   = is_s1 ? gate1 : gate0;
    const __nv_bfloat16* sc_p = is_s1 ? scale1 : scale0;
    const __nv_bfloat16* sh_p = is_s1 ? shift1 : shift0;

    int32_t k0 = g << 4;
    float v[16];
    if (g < ng) {
        const __nv_bfloat16* xp  = x   + static_cast<int64_t>(r) * K + k0;
        const __nv_bfloat16* op  = out + static_cast<int64_t>(r) * K + k0;
        const __nv_bfloat16* gpp = gp  + k0;

        uint4 xr0 = *reinterpret_cast<const uint4*>(xp);
        uint4 xr1 = *reinterpret_cast<const uint4*>(xp + 8);
        uint4 or0 = *reinterpret_cast<const uint4*>(op);
        uint4 or1 = *reinterpret_cast<const uint4*>(op + 8);
        uint4 gr0 = *reinterpret_cast<const uint4*>(gpp);
        uint4 gr1 = *reinterpret_cast<const uint4*>(gpp + 8);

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

        *reinterpret_cast<uint4*>(x + static_cast<int64_t>(r) * K + k0)     = yr0;
        *reinterpret_cast<uint4*>(x + static_cast<int64_t>(r) * K + k0 + 8) = yr1;

        auto unpack_pair = [](uint32_t yu, float& a, float& b) {
            __nv_bfloat162 yb;
            memcpy(&yb, &yu, 4);
            float2 yf = __bfloat1622float2(yb);
            a = yf.x; b = yf.y;
        };
        unpack_pair(yr0.x, v[0],  v[1]);  unpack_pair(yr0.y, v[2],  v[3]);
        unpack_pair(yr0.z, v[4],  v[5]);  unpack_pair(yr0.w, v[6],  v[7]);
        unpack_pair(yr1.x, v[8],  v[9]);  unpack_pair(yr1.y, v[10], v[11]);
        unpack_pair(yr1.z, v[12], v[13]); unpack_pair(yr1.w, v[14], v[15]);
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = 0.0f;
    }

    /* Pass 1: mean straight from v[0..15] registers (no s_x SMEM array at all!). */
    float ls = 0.0f;
    if (g < ng) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) ls += v[i];
    }
    ls = warp_sum(ls);
    __shared__ float s_sum[8];
    __shared__ float s_var[8];
    __shared__ float s_bcast[2];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) s_sum[warp] = ls;
    __syncthreads(); /* barrier 1 */
    if (warp == 0) {
        float w = (lane < 8) ? s_sum[lane] : 0.0f;
        w = warp_sum(w);
        if (lane == 0) s_bcast[0] = w;
    }
    __syncthreads(); /* barrier 2 */
    float mean = s_bcast[0] / static_cast<float>(K);

    /* Pass 2: exact two-pass variance from the SAME registers (g >= ng adds 0.0f!). */
    float lv = 0.0f;
    if (g < ng) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) { float d = v[i] - mean; lv = fmaf(d, d, lv); }
    }
    lv = warp_sum(lv);
    if (lane == 0) s_var[warp] = lv;
    __syncthreads(); /* barrier 3 */
    if (warp == 0) {
        float w = (lane < 8) ? s_var[lane] : 0.0f;
        w = warp_sum(w);
        if (lane == 0) s_bcast[1] = w;
    }
    __syncthreads(); /* barrier 4 */
    float istd = rsqrtf(s_bcast[1] / static_cast<float>(K) + eps);

    /* Pass 3: AdaLN + optional inv_smooth + quantize/pack (all 256 threads stay alive). */
    uint8_t bs_u8 = 0u;
    if (g < ng) {
        float y[16];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            float sc_t[8], sh_t[8];
            load_bf16x8(sc_p + k0 + h * 8, sc_t);
            load_bf16x8(sh_p + k0 + h * 8, sh_t);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int i = h * 8 + j;
                y[i] = fmaf((v[i] - mean) * istd, 1.0f + sc_t[j], sh_t[j]);
                y[i] = __bfloat162float(__float2bfloat16(y[i]));
            }
        }
        if (inv_s != nullptr) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                float s_t[8];
                load_bf16x8(inv_s + k0 + h * 8, s_t);
                #pragma unroll
                for (int j = 0; j < 8; ++j) y[h * 8 + j] *= s_t[j];
            }
        }
        float ts = *d_tscale;
        if (!isfinite(ts) || !(ts > 0.0f)) ts = 1.0f;
        uint2 q_u2;
        pack_16_to_nvfp4(y, ts, &q_u2, &bs_u8);
        *reinterpret_cast<uint2*>(q_out + (static_cast<int64_t>(r) * ng + g) * 8LL) = q_u2;
    }
    nvfp4_store_bscale_u32_4lane(bs_out, r, g, ng, n_col_blocks, bs_u8);
}

/* (7) SoL AdaLN 1-pass wide fallback (ng > 256, e.g. K=6144): vectorized uint4
 * load_bf16x8 Pass 1 & Pass 2 (8x fewer loads vs scalar xr[c]) + disjoint
 * s_sum[8]/s_var[8]/s_bcast[2]; Pass-3 loop bound ng_pad32 with coalesced STG.32. */
static __global__ void nvfp4_adaln_quant_1pass_wide_sol_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ scale0,
    const __nv_bfloat16* __restrict__ shift0,
    const __nv_bfloat16* __restrict__ scale1,
    const __nv_bfloat16* __restrict__ shift1,
    int32_t span0_len,
    const __nv_bfloat16* __restrict__ inv_s,
    const float* __restrict__ d_tscale,
    uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ bs_out,
    int32_t M, int32_t M_pad16, int32_t M_pad128, int32_t K, float eps)
{
    int32_t ng = K >> 4;
    int32_t n_col_blocks = (ng + 3) >> 2;
    int32_t ng_pad32 = (ng + 31) & ~31; /* whole warps only -> shuffle-safe loop exit */
    int32_t r = static_cast<int32_t>(blockIdx.x); /* uniform across the whole CTA */
    if (r >= M_pad128) return;

    if (r >= M) {
        for (int32_t g = threadIdx.x; g < ng_pad32; g += blockDim.x) {
            nvfp4_store_bscale_u32_4lane(bs_out, r, g, ng, n_col_blocks, 0u);
            if (g < ng && r < M_pad16)
                *reinterpret_cast<uint2*>(q_out + (static_cast<int64_t>(r) * ng + g) * 8LL) = make_uint2(0u, 0u);
        }
        return;
    }

    const __nv_bfloat16* xr = x + static_cast<int64_t>(r) * K;
    int32_t vk = K >> 3;

    /* Pass 1: vectorized uint4 load_bf16x8 mean. */
    float ls = 0.0f;
    for (int32_t c8 = threadIdx.x; c8 < vk; c8 += blockDim.x) {
        float t[8];
        load_bf16x8(xr + (c8 << 3), t);
        #pragma unroll
        for (int j = 0; j < 8; ++j) ls += t[j];
    }
    ls = warp_sum(ls);
    __shared__ float s_sum[8];
    __shared__ float s_var[8];
    __shared__ float s_bcast[2];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) s_sum[warp] = ls;
    __syncthreads(); /* barrier 1 */
    if (warp == 0) {
        float w = (lane < 8) ? s_sum[lane] : 0.0f;
        w = warp_sum(w);
        if (lane == 0) s_bcast[0] = w;
    }
    __syncthreads(); /* barrier 2 */
    float mean = s_bcast[0] / static_cast<float>(K);

    /* Pass 2: vectorized two-pass variance. */
    float lv = 0.0f;
    for (int32_t c8 = threadIdx.x; c8 < vk; c8 += blockDim.x) {
        float t[8];
        load_bf16x8(xr + (c8 << 3), t);
        #pragma unroll
        for (int j = 0; j < 8; ++j) { float d = t[j] - mean; lv = fmaf(d, d, lv); }
    }
    lv = warp_sum(lv);
    if (lane == 0) s_var[warp] = lv;
    __syncthreads(); /* barrier 3 */
    if (warp == 0) {
        float w = (lane < 8) ? s_var[lane] : 0.0f;
        w = warp_sum(w);
        if (lane == 0) s_bcast[1] = w;
    }
    __syncthreads(); /* barrier 4 */
    float istd = rsqrtf(s_bcast[1] / static_cast<float>(K) + eps);

    /* Pass 3: AdaLN + quantize/pack with ng_pad32 bound + coalesced STG.32 bscale. */
    const __nv_bfloat16* sc_p = (scale1 != nullptr && r >= span0_len) ? scale1 : scale0;
    const __nv_bfloat16* sh_p = (scale1 != nullptr && r >= span0_len) ? shift1 : shift0;
    float ts = *d_tscale;
    if (!isfinite(ts) || !(ts > 0.0f)) ts = 1.0f;
    for (int32_t g = threadIdx.x; g < ng_pad32; g += blockDim.x) {
        uint8_t bs_u8 = 0u;
        if (g < ng) {
            int32_t k0 = g << 4;
            const __nv_bfloat16* xp = x + static_cast<int64_t>(r) * K + k0;
            float v[16];
            load_bf16x8(xp,     v);
            load_bf16x8(xp + 8, v + 8);
            float y[16];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                float sc_t[8], sh_t[8];
                load_bf16x8(sc_p + k0 + h * 8, sc_t);
                load_bf16x8(sh_p + k0 + h * 8, sh_t);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int i = h * 8 + j;
                    y[i] = fmaf((v[i] - mean) * istd, 1.0f + sc_t[j], sh_t[j]);
                    y[i] = __bfloat162float(__float2bfloat16(y[i]));
                }
            }
            if (inv_s != nullptr) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    float s_t[8];
                    load_bf16x8(inv_s + k0 + h * 8, s_t);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) y[h * 8 + j] *= s_t[j];
                }
            }
            uint2 q_u2;
            pack_16_to_nvfp4(y, ts, &q_u2, &bs_u8);
            *reinterpret_cast<uint2*>(q_out + (static_cast<int64_t>(r) * ng + g) * 8LL) = q_u2;
        }
        nvfp4_store_bscale_u32_4lane(bs_out, r, g, ng, n_col_blocks, bs_u8);
    }
}

extern "C" {

FDIT_API size_t fdit_nvfp4_bscale_bytes(int32_t rows, int32_t K) {
    if (rows <= 0 || K <= 0 || (K & 63) != 0 || rows > 16777216 || K > 1048576) return 0u;
    size_t pr = ((static_cast<size_t>(rows) + 127u) / 128u) * 128u;
    size_t pc = ((static_cast<size_t>(K) / 16u + 3u) / 4u) * 4u;
    return pr * pc;
}

FDIT_API int32_t fdit_nvfp4_is_supported(void) {
#if FDIT_HAS_CUDA_NVFP4
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    return (get_device_cc(dev) >= 120) ? 1 : 0;
#else
    return 0;
#endif
}

FDIT_API cudaError_t fdit_nvfp4_quant_bf16(
    const void* x_bf16,
    const void* inv_smooth_bf16,
    void* q_out_u8,
    void* bscale_out_u8,
    float* tscale_dev_f32,
    int32_t M,
    int32_t K,
    cudaStream_t stream)
{
    if (!x_bf16 || !q_out_u8 || !bscale_out_u8 || !tscale_dev_f32) return cudaErrorInvalidValue;
    if (x_bf16 == q_out_u8 || x_bf16 == bscale_out_u8 || q_out_u8 == bscale_out_u8 ||
        (inv_smooth_bf16 != nullptr && (inv_smooth_bf16 == q_out_u8 || inv_smooth_bf16 == bscale_out_u8)))
        return cudaErrorInvalidValue;
    if (M <= 0 || K <= 0 || (K & 63) != 0 || M > kNvfp4MaxM || K > kNvfp4MaxK) return cudaErrorInvalidValue;
    if (((reinterpret_cast<uintptr_t>(x_bf16) & 15u) != 0u) ||
        (inv_smooth_bf16 != nullptr && (reinterpret_cast<uintptr_t>(inv_smooth_bf16) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(q_out_u8) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(bscale_out_u8) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(tscale_dev_f32) & 3u) != 0u))
        return cudaErrorMisalignedAddress;

    cudaError_t e = cudaMemsetAsync(tscale_dev_f32, 0, sizeof(float), stream);
    if (e != cudaSuccess) return e;
    if (nvfp4_sol_legacy_enabled()) {
        int64_t total_vec = static_cast<int64_t>(M) * (K >> 3);
        int64_t blocks = (total_vec + 255LL) / 256LL;
        if (blocks > 1024LL) blocks = 1024LL;
        nvfp4_absmax_bf16_kernel<<<static_cast<uint32_t>(blocks), 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x_bf16),
            static_cast<const __nv_bfloat16*>(inv_smooth_bf16),
            reinterpret_cast<uint32_t*>(tscale_dev_f32), M, K);
    } else {
        /* FD-W32l SoL: flat 1D grid-stride when inv_s==NULL; 2D row/col grid-stride
         * when inv_s!=NULL with bd=256 if vk % 256 == 0 else bd=128 -> 0% idle lanes. */
        uint32_t blocks = static_cast<uint32_t>(M < 1024 ? M : 1024);
        if (inv_smooth_bf16 != nullptr) {
            int32_t vk = K >> 3;
            uint32_t bd = ((vk & 255) == 0) ? 256u : 128u;
            nvfp4_absmax_bf16_sol_kernel<true><<<blocks, bd, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(x_bf16),
                static_cast<const __nv_bfloat16*>(inv_smooth_bf16),
                reinterpret_cast<uint32_t*>(tscale_dev_f32), M, K);
        } else {
            nvfp4_absmax_bf16_sol_kernel<false><<<blocks, 256u, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(x_bf16),
                static_cast<const __nv_bfloat16*>(inv_smooth_bf16),
                reinterpret_cast<uint32_t*>(tscale_dev_f32), M, K);
        }
    }
    nvfp4_finalize_tscale_kernel<<<1, 1, 0, stream>>>(reinterpret_cast<uint32_t*>(tscale_dev_f32));

    int32_t m_pad16  = round_up_i32(M, 16);
    int32_t m_pad128 = round_up_i32(M, 128);
    int32_t ng = K >> 4;
    int32_t gx = (ng + 255) / 256;
    dim3 grid(static_cast<uint32_t>(m_pad128), static_cast<uint32_t>(gx));
    if (nvfp4_sol_legacy_enabled()) {
        nvfp4_quant_bf16_kernel<<<grid, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x_bf16),
            static_cast<const __nv_bfloat16*>(inv_smooth_bf16),
            tscale_dev_f32,
            static_cast<uint8_t*>(q_out_u8),
            static_cast<uint8_t*>(bscale_out_u8),
            M, m_pad16, m_pad128, K);
    } else {
        int32_t bd = nvfp4_sol_quant_bd(ng); /* zero-waste blockDim */
        dim3 sgrid(static_cast<uint32_t>(m_pad128), static_cast<uint32_t>((ng + bd - 1) / bd));
        nvfp4_quant_bf16_sol_kernel<<<sgrid, static_cast<uint32_t>(bd), 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x_bf16),
            static_cast<const __nv_bfloat16*>(inv_smooth_bf16),
            tscale_dev_f32,
            static_cast<uint8_t*>(q_out_u8),
            static_cast<uint8_t*>(bscale_out_u8),
            M, m_pad16, m_pad128, K);
    }
    return cudaGetLastError();
}

FDIT_API cudaError_t fdit_swiglu_nvfp4_quant_bf16(
    const void* x_gate_up_bf16,
    const void* inv_smooth_bf16,
    void* q_out_u8,
    void* bscale_out_u8,
    float* tscale_dev_f32,
    int32_t M,
    int32_t K,
    cudaStream_t stream)
{
    if (!x_gate_up_bf16 || !q_out_u8 || !bscale_out_u8 || !tscale_dev_f32) return cudaErrorInvalidValue;
    if (x_gate_up_bf16 == q_out_u8 || x_gate_up_bf16 == bscale_out_u8 || q_out_u8 == bscale_out_u8 ||
        (inv_smooth_bf16 != nullptr && (inv_smooth_bf16 == q_out_u8 || inv_smooth_bf16 == bscale_out_u8)))
        return cudaErrorInvalidValue;
    if (M <= 0 || K <= 0 || (K & 63) != 0 || M > kNvfp4MaxM || K > kNvfp4MaxK) return cudaErrorInvalidValue;
    if (((reinterpret_cast<uintptr_t>(x_gate_up_bf16) & 15u) != 0u) ||
        (inv_smooth_bf16 != nullptr && (reinterpret_cast<uintptr_t>(inv_smooth_bf16) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(q_out_u8) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(bscale_out_u8) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(tscale_dev_f32) & 3u) != 0u))
        return cudaErrorMisalignedAddress;

    cudaError_t e = cudaMemsetAsync(tscale_dev_f32, 0, sizeof(float), stream);
    if (e != cudaSuccess) return e;
    /* K-22a: 2D row/col grid-stride -> one CTA per row chunk, capped at 1024. */
    uint32_t blocks = static_cast<uint32_t>(M < 1024 ? M : 1024);
    nvfp4_swiglu_absmax_kernel<<<blocks, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x_gate_up_bf16),
        static_cast<const __nv_bfloat16*>(inv_smooth_bf16),
        reinterpret_cast<uint32_t*>(tscale_dev_f32), M, K);
    nvfp4_finalize_tscale_kernel<<<1, 1, 0, stream>>>(reinterpret_cast<uint32_t*>(tscale_dev_f32));

    int32_t m_pad16  = round_up_i32(M, 16);
    int32_t m_pad128 = round_up_i32(M, 128);
    int32_t ng = K >> 4;
    dim3 grid(static_cast<uint32_t>(m_pad128), static_cast<uint32_t>((ng + 255) / 256));
    if (nvfp4_sol_legacy_enabled()) {
        nvfp4_swiglu_quant_kernel<<<grid, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x_gate_up_bf16),
            static_cast<const __nv_bfloat16*>(inv_smooth_bf16),
            tscale_dev_f32,
            static_cast<uint8_t*>(q_out_u8),
            static_cast<uint8_t*>(bscale_out_u8),
            M, m_pad16, m_pad128, K);
    } else {
        int32_t bd = nvfp4_sol_quant_bd(ng); /* zero-waste blockDim */
        dim3 sgrid(static_cast<uint32_t>(m_pad128), static_cast<uint32_t>((ng + bd - 1) / bd));
        nvfp4_swiglu_quant_sol_kernel<<<sgrid, static_cast<uint32_t>(bd), 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x_gate_up_bf16),
            static_cast<const __nv_bfloat16*>(inv_smooth_bf16),
            tscale_dev_f32,
            static_cast<uint8_t*>(q_out_u8),
            static_cast<uint8_t*>(bscale_out_u8),
            M, m_pad16, m_pad128, K);
    }
    return cudaGetLastError();
}

FDIT_API cudaError_t fdit_concat_swiglu_nvfp4_quant_bf16(
    const void* attn_bf16,
    const void* mlp_gu_bf16,
    const void* inv_smooth_bf16,
    void* q_out_u8,
    void* bscale_out_u8,
    float* tscale_dev_f32,
    int32_t M,
    int32_t H,
    int32_t mlp_h,
    cudaStream_t stream)
{
    if (!attn_bf16 || !mlp_gu_bf16 || !q_out_u8 || !bscale_out_u8 || !tscale_dev_f32) return cudaErrorInvalidValue;
    if (attn_bf16 == q_out_u8 || attn_bf16 == bscale_out_u8 ||
        mlp_gu_bf16 == q_out_u8 || mlp_gu_bf16 == bscale_out_u8 ||
        q_out_u8 == bscale_out_u8 ||
        (inv_smooth_bf16 != nullptr && (inv_smooth_bf16 == q_out_u8 || inv_smooth_bf16 == bscale_out_u8)))
        return cudaErrorInvalidValue;
    if (M <= 0 || H <= 0 || mlp_h <= 0 || (H & 63) != 0 || (mlp_h & 63) != 0 || M > kNvfp4MaxM)
        return cudaErrorInvalidValue;
    int64_t K64 = static_cast<int64_t>(H) + static_cast<int64_t>(mlp_h);
    if (K64 > kNvfp4MaxK) return cudaErrorInvalidValue;
    if (((reinterpret_cast<uintptr_t>(attn_bf16) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(mlp_gu_bf16) & 15u) != 0u) ||
        (inv_smooth_bf16 != nullptr && (reinterpret_cast<uintptr_t>(inv_smooth_bf16) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(q_out_u8) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(bscale_out_u8) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(tscale_dev_f32) & 3u) != 0u))
        return cudaErrorMisalignedAddress;

    int32_t K = static_cast<int32_t>(K64);
    cudaError_t e = cudaMemsetAsync(tscale_dev_f32, 0, sizeof(float), stream);
    if (e != cudaSuccess) return e;
    /* K-22a: 2D row/col grid-stride -> one CTA per row chunk, capped at 1024. */
    uint32_t blocks = static_cast<uint32_t>(M < 1024 ? M : 1024);
    nvfp4_concat_swiglu_absmax_kernel<<<blocks, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(attn_bf16),
        static_cast<const __nv_bfloat16*>(mlp_gu_bf16),
        static_cast<const __nv_bfloat16*>(inv_smooth_bf16),
        reinterpret_cast<uint32_t*>(tscale_dev_f32), M, H, mlp_h);
    nvfp4_finalize_tscale_kernel<<<1, 1, 0, stream>>>(reinterpret_cast<uint32_t*>(tscale_dev_f32));

    int32_t m_pad16  = round_up_i32(M, 16);
    int32_t m_pad128 = round_up_i32(M, 128);
    int32_t ng = K >> 4;
    dim3 grid(static_cast<uint32_t>(m_pad128), static_cast<uint32_t>((ng + 255) / 256));
    if (nvfp4_sol_legacy_enabled()) {
        nvfp4_concat_swiglu_quant_kernel<<<grid, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(attn_bf16),
            static_cast<const __nv_bfloat16*>(mlp_gu_bf16),
            static_cast<const __nv_bfloat16*>(inv_smooth_bf16),
            tscale_dev_f32,
            static_cast<uint8_t*>(q_out_u8),
            static_cast<uint8_t*>(bscale_out_u8),
            M, m_pad16, m_pad128, H, mlp_h);
    } else {
        int32_t bd = nvfp4_sol_quant_bd(ng); /* zero-waste blockDim */
        dim3 sgrid(static_cast<uint32_t>(m_pad128), static_cast<uint32_t>((ng + bd - 1) / bd));
        nvfp4_concat_swiglu_quant_sol_kernel<<<sgrid, static_cast<uint32_t>(bd), 0, stream>>>(
            static_cast<const __nv_bfloat16*>(attn_bf16),
            static_cast<const __nv_bfloat16*>(mlp_gu_bf16),
            static_cast<const __nv_bfloat16*>(inv_smooth_bf16),
            tscale_dev_f32,
            static_cast<uint8_t*>(q_out_u8),
            static_cast<uint8_t*>(bscale_out_u8),
            M, m_pad16, m_pad128, H, mlp_h);
    }
    return cudaGetLastError();
}

FDIT_API cudaError_t fdit_nvfp4_quant_1pass_bf16(
    const void* x_bf16,
    const void* inv_smooth_bf16,
    void* q_out_u8,
    void* bscale_out_u8,
    const float* cached_tscale_dev_f32,
    int32_t M,
    int32_t K,
    cudaStream_t stream)
{
    if (!x_bf16 || !q_out_u8 || !bscale_out_u8 || !cached_tscale_dev_f32) return cudaErrorInvalidValue;
    if (x_bf16 == q_out_u8 || x_bf16 == bscale_out_u8 || q_out_u8 == bscale_out_u8 ||
        (inv_smooth_bf16 != nullptr && (inv_smooth_bf16 == q_out_u8 || inv_smooth_bf16 == bscale_out_u8)))
        return cudaErrorInvalidValue;
    if (M <= 0 || K <= 0 || (K & 63) != 0 || M > kNvfp4MaxM || K > kNvfp4MaxK) return cudaErrorInvalidValue;
    if (((reinterpret_cast<uintptr_t>(x_bf16) & 15u) != 0u) ||
        (inv_smooth_bf16 != nullptr && (reinterpret_cast<uintptr_t>(inv_smooth_bf16) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(q_out_u8) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(bscale_out_u8) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(cached_tscale_dev_f32) & 3u) != 0u))
        return cudaErrorMisalignedAddress;
    int32_t m_pad16  = round_up_i32(M, 16);
    int32_t m_pad128 = round_up_i32(M, 128);
    int32_t ng = K >> 4;
    dim3 grid(static_cast<uint32_t>(m_pad128), static_cast<uint32_t>((ng + 255) / 256));
    if (nvfp4_sol_legacy_enabled()) {
        nvfp4_quant_bf16_kernel<<<grid, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x_bf16),
            static_cast<const __nv_bfloat16*>(inv_smooth_bf16),
            cached_tscale_dev_f32,
            static_cast<uint8_t*>(q_out_u8),
            static_cast<uint8_t*>(bscale_out_u8),
            M, m_pad16, m_pad128, K);
    } else {
        int32_t bd = nvfp4_sol_quant_bd(ng); /* zero-waste blockDim */
        dim3 sgrid(static_cast<uint32_t>(m_pad128), static_cast<uint32_t>((ng + bd - 1) / bd));
        nvfp4_quant_bf16_sol_kernel<<<sgrid, static_cast<uint32_t>(bd), 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x_bf16),
            static_cast<const __nv_bfloat16*>(inv_smooth_bf16),
            cached_tscale_dev_f32,
            static_cast<uint8_t*>(q_out_u8),
            static_cast<uint8_t*>(bscale_out_u8),
            M, m_pad16, m_pad128, K);
    }
    return cudaGetLastError();
}

FDIT_API cudaError_t fdit_swiglu_nvfp4_quant_1pass_bf16(
    const void* x_gate_up_bf16,
    const void* inv_smooth_bf16,
    void* q_out_u8,
    void* bscale_out_u8,
    const float* cached_tscale_dev_f32,
    int32_t M,
    int32_t K,
    cudaStream_t stream)
{
    if (!x_gate_up_bf16 || !q_out_u8 || !bscale_out_u8 || !cached_tscale_dev_f32) return cudaErrorInvalidValue;
    if (x_gate_up_bf16 == q_out_u8 || x_gate_up_bf16 == bscale_out_u8 || q_out_u8 == bscale_out_u8 ||
        (inv_smooth_bf16 != nullptr && (inv_smooth_bf16 == q_out_u8 || inv_smooth_bf16 == bscale_out_u8)))
        return cudaErrorInvalidValue;
    if (M <= 0 || K <= 0 || (K & 63) != 0 || M > kNvfp4MaxM || K > kNvfp4MaxK) return cudaErrorInvalidValue;
    if (((reinterpret_cast<uintptr_t>(x_gate_up_bf16) & 15u) != 0u) ||
        (inv_smooth_bf16 != nullptr && (reinterpret_cast<uintptr_t>(inv_smooth_bf16) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(q_out_u8) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(bscale_out_u8) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(cached_tscale_dev_f32) & 3u) != 0u))
        return cudaErrorMisalignedAddress;
    int32_t m_pad16  = round_up_i32(M, 16);
    int32_t m_pad128 = round_up_i32(M, 128);
    int32_t ng = K >> 4;
    dim3 grid(static_cast<uint32_t>(m_pad128), static_cast<uint32_t>((ng + 255) / 256));
    if (nvfp4_sol_legacy_enabled()) {
        nvfp4_swiglu_quant_kernel<<<grid, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x_gate_up_bf16),
            static_cast<const __nv_bfloat16*>(inv_smooth_bf16),
            cached_tscale_dev_f32,
            static_cast<uint8_t*>(q_out_u8),
            static_cast<uint8_t*>(bscale_out_u8),
            M, m_pad16, m_pad128, K);
    } else {
        int32_t bd = nvfp4_sol_quant_bd(ng); /* zero-waste blockDim */
        dim3 sgrid(static_cast<uint32_t>(m_pad128), static_cast<uint32_t>((ng + bd - 1) / bd));
        nvfp4_swiglu_quant_sol_kernel<<<sgrid, static_cast<uint32_t>(bd), 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x_gate_up_bf16),
            static_cast<const __nv_bfloat16*>(inv_smooth_bf16),
            cached_tscale_dev_f32,
            static_cast<uint8_t*>(q_out_u8),
            static_cast<uint8_t*>(bscale_out_u8),
            M, m_pad16, m_pad128, K);
    }
    return cudaGetLastError();
}

FDIT_API cudaError_t fdit_concat_swiglu_nvfp4_quant_1pass_bf16(
    const void* attn_bf16,
    const void* mlp_gu_bf16,
    const void* inv_smooth_bf16,
    void* q_out_u8,
    void* bscale_out_u8,
    const float* cached_tscale_dev_f32,
    int32_t M,
    int32_t H,
    int32_t mlp_h,
    cudaStream_t stream)
{
    if (!attn_bf16 || !mlp_gu_bf16 || !q_out_u8 || !bscale_out_u8 || !cached_tscale_dev_f32) return cudaErrorInvalidValue;
    if (attn_bf16 == q_out_u8 || attn_bf16 == bscale_out_u8 ||
        mlp_gu_bf16 == q_out_u8 || mlp_gu_bf16 == bscale_out_u8 ||
        q_out_u8 == bscale_out_u8 ||
        (inv_smooth_bf16 != nullptr && (inv_smooth_bf16 == q_out_u8 || inv_smooth_bf16 == bscale_out_u8)))
        return cudaErrorInvalidValue;
    if (M <= 0 || H <= 0 || mlp_h <= 0 || (H & 63) != 0 || (mlp_h & 63) != 0 || M > kNvfp4MaxM)
        return cudaErrorInvalidValue;
    int64_t K64 = static_cast<int64_t>(H) + static_cast<int64_t>(mlp_h);
    if (K64 > kNvfp4MaxK) return cudaErrorInvalidValue;
    if (((reinterpret_cast<uintptr_t>(attn_bf16) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(mlp_gu_bf16) & 15u) != 0u) ||
        (inv_smooth_bf16 != nullptr && (reinterpret_cast<uintptr_t>(inv_smooth_bf16) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(q_out_u8) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(bscale_out_u8) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(cached_tscale_dev_f32) & 3u) != 0u))
        return cudaErrorMisalignedAddress;
    int32_t K = static_cast<int32_t>(K64);
    int32_t m_pad16  = round_up_i32(M, 16);
    int32_t m_pad128 = round_up_i32(M, 128);
    int32_t ng = K >> 4;
    dim3 grid(static_cast<uint32_t>(m_pad128), static_cast<uint32_t>((ng + 255) / 256));
    if (nvfp4_sol_legacy_enabled()) {
        nvfp4_concat_swiglu_quant_kernel<<<grid, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(attn_bf16),
            static_cast<const __nv_bfloat16*>(mlp_gu_bf16),
            static_cast<const __nv_bfloat16*>(inv_smooth_bf16),
            cached_tscale_dev_f32,
            static_cast<uint8_t*>(q_out_u8),
            static_cast<uint8_t*>(bscale_out_u8),
            M, m_pad16, m_pad128, H, mlp_h);
    } else {
        int32_t bd = nvfp4_sol_quant_bd(ng); /* zero-waste blockDim */
        dim3 sgrid(static_cast<uint32_t>(m_pad128), static_cast<uint32_t>((ng + bd - 1) / bd));
        nvfp4_concat_swiglu_quant_sol_kernel<<<sgrid, static_cast<uint32_t>(bd), 0, stream>>>(
            static_cast<const __nv_bfloat16*>(attn_bf16),
            static_cast<const __nv_bfloat16*>(mlp_gu_bf16),
            static_cast<const __nv_bfloat16*>(inv_smooth_bf16),
            cached_tscale_dev_f32,
            static_cast<uint8_t*>(q_out_u8),
            static_cast<uint8_t*>(bscale_out_u8),
            M, m_pad16, m_pad128, H, mlp_h);
    }
    return cudaGetLastError();
}

FDIT_API cudaError_t fdit_adaln_nvfp4_quant_1pass_bf16(
    const void* x_bf16,
    const void* scale0_bf16,
    const void* shift0_bf16,
    const void* scale1_bf16,
    const void* shift1_bf16,
    int32_t span0_len,
    const void* inv_smooth_bf16,
    void* q_out_u8,
    void* bscale_out_u8,
    const float* cached_tscale_dev_f32,
    int32_t M,
    int32_t K,
    float eps,
    cudaStream_t stream)
{
    if (!x_bf16 || !scale0_bf16 || !shift0_bf16 || !q_out_u8 || !bscale_out_u8 || !cached_tscale_dev_f32)
        return cudaErrorInvalidValue;
    if ((scale1_bf16 == nullptr) != (shift1_bf16 == nullptr)) return cudaErrorInvalidValue;
    if (scale1_bf16 != nullptr && (span0_len < 0 || span0_len > M)) return cudaErrorInvalidValue;
    if (M <= 0 || K <= 0 || (K & 63) != 0 || M > kNvfp4MaxM || K > kNvfp4MaxK || !isfinite(eps) || eps < 0.0f)
        return cudaErrorInvalidValue;
    if (q_out_u8 == bscale_out_u8 ||
        x_bf16 == q_out_u8 || scale0_bf16 == q_out_u8 || shift0_bf16 == q_out_u8 ||
        scale1_bf16 == q_out_u8 || shift1_bf16 == q_out_u8 ||
        (inv_smooth_bf16 != nullptr && inv_smooth_bf16 == q_out_u8) ||
        x_bf16 == bscale_out_u8 || scale0_bf16 == bscale_out_u8 || shift0_bf16 == bscale_out_u8 ||
        scale1_bf16 == bscale_out_u8 || shift1_bf16 == bscale_out_u8 ||
        (inv_smooth_bf16 != nullptr && inv_smooth_bf16 == bscale_out_u8))
        return cudaErrorInvalidValue;
    if (((reinterpret_cast<uintptr_t>(x_bf16) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(scale0_bf16) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(shift0_bf16) & 15u) != 0u) ||
        (scale1_bf16 != nullptr && (reinterpret_cast<uintptr_t>(scale1_bf16) & 15u) != 0u) ||
        (shift1_bf16 != nullptr && (reinterpret_cast<uintptr_t>(shift1_bf16) & 15u) != 0u) ||
        (inv_smooth_bf16 != nullptr && (reinterpret_cast<uintptr_t>(inv_smooth_bf16) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(q_out_u8) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(bscale_out_u8) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(cached_tscale_dev_f32) & 3u) != 0u))
        return cudaErrorMisalignedAddress;

    int32_t m_pad16  = round_up_i32(M, 16);
    int32_t m_pad128 = round_up_i32(M, 128);
    int32_t ng = K >> 4;
    int32_t span_eff = (scale1_bf16 != nullptr) ? span0_len : M;
    bool legacy = nvfp4_sol_legacy_enabled();
    if (ng <= 256) {
        int32_t bd = 256; /* match adaln_bf16_kernel blockDim for bit-exact reduction order */
        if (legacy) {
            nvfp4_adaln_quant_1pass_reg_kernel<<<static_cast<uint32_t>(m_pad128), static_cast<uint32_t>(bd), 0, stream>>>(
                static_cast<const __nv_bfloat16*>(x_bf16),
                static_cast<const __nv_bfloat16*>(scale0_bf16),
                static_cast<const __nv_bfloat16*>(shift0_bf16),
                static_cast<const __nv_bfloat16*>(scale1_bf16),
                static_cast<const __nv_bfloat16*>(shift1_bf16),
                span_eff,
                static_cast<const __nv_bfloat16*>(inv_smooth_bf16),
                cached_tscale_dev_f32,
                static_cast<uint8_t*>(q_out_u8),
                static_cast<uint8_t*>(bscale_out_u8),
                M, m_pad16, m_pad128, K, eps);
        } else {
            nvfp4_adaln_quant_1pass_reg_sol_kernel<<<static_cast<uint32_t>(m_pad128), static_cast<uint32_t>(bd), 0, stream>>>(
                static_cast<const __nv_bfloat16*>(x_bf16),
                static_cast<const __nv_bfloat16*>(scale0_bf16),
                static_cast<const __nv_bfloat16*>(shift0_bf16),
                static_cast<const __nv_bfloat16*>(scale1_bf16),
                static_cast<const __nv_bfloat16*>(shift1_bf16),
                span_eff,
                static_cast<const __nv_bfloat16*>(inv_smooth_bf16),
                cached_tscale_dev_f32,
                static_cast<uint8_t*>(q_out_u8),
                static_cast<uint8_t*>(bscale_out_u8),
                M, m_pad16, m_pad128, K, eps);
        }
    } else {
        if (legacy) {
            nvfp4_adaln_quant_1pass_wide_kernel<<<static_cast<uint32_t>(m_pad128), 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(x_bf16),
                static_cast<const __nv_bfloat16*>(scale0_bf16),
                static_cast<const __nv_bfloat16*>(shift0_bf16),
                static_cast<const __nv_bfloat16*>(scale1_bf16),
                static_cast<const __nv_bfloat16*>(shift1_bf16),
                span_eff,
                static_cast<const __nv_bfloat16*>(inv_smooth_bf16),
                cached_tscale_dev_f32,
                static_cast<uint8_t*>(q_out_u8),
                static_cast<uint8_t*>(bscale_out_u8),
                M, m_pad16, m_pad128, K, eps);
        } else {
            nvfp4_adaln_quant_1pass_wide_sol_kernel<<<static_cast<uint32_t>(m_pad128), 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(x_bf16),
                static_cast<const __nv_bfloat16*>(scale0_bf16),
                static_cast<const __nv_bfloat16*>(shift0_bf16),
                static_cast<const __nv_bfloat16*>(scale1_bf16),
                static_cast<const __nv_bfloat16*>(shift1_bf16),
                span_eff,
                static_cast<const __nv_bfloat16*>(inv_smooth_bf16),
                cached_tscale_dev_f32,
                static_cast<uint8_t*>(q_out_u8),
                static_cast<uint8_t*>(bscale_out_u8),
                M, m_pad16, m_pad128, K, eps);
        }
    }
    return cudaGetLastError();
}

FDIT_API cudaError_t fdit_nvfp4_scale_copy_dev(
    const float* src_tscale_dev_f32, float* dst_tscale_dev_f32, float mult, cudaStream_t stream)
{
    if (!src_tscale_dev_f32 || !dst_tscale_dev_f32 || !isfinite(mult) || !(mult > 0.0f))
        return cudaErrorInvalidValue;
    if (((reinterpret_cast<uintptr_t>(src_tscale_dev_f32) & 3u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(dst_tscale_dev_f32) & 3u) != 0u))
        return cudaErrorMisalignedAddress;
    nvfp4_scale_copy_kernel<<<1, 1, 0, stream>>>(src_tscale_dev_f32, dst_tscale_dev_f32, mult);
    return cudaGetLastError();
}

FDIT_API cudaError_t fdit_nvfp4_gemm_bf16(
    void* cublaslt_handle,
    const void* q_x_u8,
    const void* q_w_u8,
    const void* bs_x_u8,
    const void* bs_w_u8,
    const float* tscale_x_dev_f32,
    float tscale_w_host_f32,
    float* alpha_beta_dev_2f32,
    const void* residual_bf16,
    void* out_bf16,
    void* lt_ws,
    size_t lt_ws_bytes,
    int32_t M,
    int32_t N,
    int32_t K,
    cudaStream_t stream)
{
#if !FDIT_HAS_CUDA_NVFP4
    (void)cublaslt_handle; (void)q_x_u8; (void)q_w_u8; (void)bs_x_u8; (void)bs_w_u8;
    (void)tscale_x_dev_f32; (void)tscale_w_host_f32; (void)alpha_beta_dev_2f32;
    (void)residual_bf16; (void)out_bf16; (void)lt_ws; (void)lt_ws_bytes;
    (void)M; (void)N; (void)K; (void)stream;
    return cudaErrorNotSupported;
#else
    if (!cublaslt_handle || !q_x_u8 || !q_w_u8 || !bs_x_u8 || !bs_w_u8 ||
        !tscale_x_dev_f32 || !alpha_beta_dev_2f32 || !out_bf16)
        return cudaErrorInvalidValue;
    if (M <= 0 || N <= 0 || K <= 0 || (N & 15) != 0 || (K & 63) != 0 ||
        M > kNvfp4MaxM || N > kNvfp4MaxM || K > kNvfp4MaxK)
        return cudaErrorInvalidValue;
    if (!isfinite(tscale_w_host_f32) || tscale_w_host_f32 < 0.0f)
        return cudaErrorInvalidValue;
    if (((reinterpret_cast<uintptr_t>(q_x_u8) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(q_w_u8) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(bs_x_u8) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(bs_w_u8) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(out_bf16) & 15u) != 0u) ||
        (residual_bf16 != nullptr && (reinterpret_cast<uintptr_t>(residual_bf16) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(tscale_x_dev_f32) & 3u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(alpha_beta_dev_2f32) & 3u) != 0u))
        return cudaErrorMisalignedAddress;

    int dev = 0;
    cudaError_t ce = cudaGetDevice(&dev);
    if (ce != cudaSuccess) return ce;
    if (get_device_cc(dev) < 120) return cudaErrorNotSupported;

    nvfp4_prep_alpha_beta_kernel<<<1, 1, 0, stream>>>(
        tscale_x_dev_f32, tscale_w_host_f32, residual_bf16 ? 1.0f : 0.0f, alpha_beta_dev_2f32);

    cublasLtHandle_t lt = reinterpret_cast<cublasLtHandle_t>(cublaslt_handle);
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr, layD = nullptr;
    cublasStatus_t st = CUBLAS_STATUS_SUCCESS;

    auto cleanup = [&]() {
        if (layD) cublasLtMatrixLayoutDestroy(layD);
        if (layC) cublasLtMatrixLayoutDestroy(layC);
        if (layB) cublasLtMatrixLayoutDestroy(layB);
        if (layA) cublasLtMatrixLayoutDestroy(layA);
        if (desc) cublasLtMatmulDescDestroy(desc);
    };

    st = cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    if (st != CUBLAS_STATUS_SUCCESS) { cleanup(); return cudaErrorUnknown; }

    cublasOperation_t opT = CUBLAS_OP_T;
    cublasOperation_t opN = CUBLAS_OP_N;
    cublasLtPointerMode_t pmode = CUBLASLT_POINTER_MODE_DEVICE;
    cublasLtMatmulMatrixScale_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;

    if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pmode, sizeof(pmode)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &bs_w_u8, sizeof(bs_w_u8)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &bs_x_u8, sizeof(bs_x_u8)) != CUBLAS_STATUS_SUCCESS)
    {
        cleanup();
        return cudaErrorNotSupported;
    }

    /* Row-major D[M, N] = X[M, K] @ W[N, K]^T <=> Col-major D_cm[N, M] = W_cm[K, N]^T @ X_cm[K, M]. */
    if (cublasLtMatrixLayoutCreate(&layA, CUDA_R_4F_E2M1, K, N, K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&layB, CUDA_R_4F_E2M1, K, M, K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&layC, CUDA_R_16BF,    N, M, N) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&layD, CUDA_R_16BF,    N, M, N) != CUBLAS_STATUS_SUCCESS)
    {
        cleanup();
        return cudaErrorInvalidValue;
    }

    const size_t ws_cap = lt_ws ? lt_ws_bytes : 0u;
    Nvfp4AlgoKey key{dev, M, N, K, residual_bf16 ? 1 : 0};
    cublasLtMatmulAlgo_t algo{};
    size_t algo_ws = 0u;
    bool found = false;
    {
        std::lock_guard<std::mutex> lk(g_algo_mu);
        auto it = g_algo_cache.find(key);
        if (it != g_algo_cache.end() && it->second.ws_size <= ws_cap) {
            algo = it->second.algo;
            algo_ws = it->second.ws_size;
            found = true;
        }
    }
    if (!found) {
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulHeuristicResult_t res[16]{};
        int n_ret = 0;
        if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
            cleanup();
            return cudaErrorUnknown;
        }
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_cap, sizeof(ws_cap));
        cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(lt, desc, layA, layB, layC, layD, pref, 16, res, &n_ret);
        cublasLtMatmulPreferenceDestroy(pref);
        if (hs != CUBLAS_STATUS_SUCCESS || n_ret <= 0) {
            cleanup();
            return cudaErrorNotSupported;
        }
        algo = res[0].algo;
        algo_ws = res[0].workspaceSize;
        int chosen_idx = 0;

        /* Capture-safe: never do disk I/O or timing inside a CUDA Graph capture. */
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusActive;
        const bool can_io = (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
                             cap_st == cudaStreamCaptureStatusNone);

        /* Strict cache key: hardware/driver/CUDA upgrades must never load a stale algo. */
        int cc_maj = 0, cc_min = 0, smc = 0;
        (void)cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, dev);
        (void)cudaDeviceGetAttribute(&cc_min, cudaDevAttrComputeCapabilityMinor, dev);
        (void)cudaDeviceGetAttribute(&smc, cudaDevAttrMultiProcessorCount, dev);
        const std::string dkey = nvfp4_disk_key(cc_maj, cc_min, smc, M, N, K,
                                                residual_bf16 ? 1 : 0, n_ret);

        bool disk_hit = false;
        /* Autotune large-K (linear2 K=16384/9216) AND wide-N/large-FLOP GEMMs
         * (FLUX.2 dbl_gu/sgl_mlp N=24576, qkv N=12288; FLUX.3 mlp_in N=18432, qkv N=9216). */
        const bool want_tune = (n_ret > 1 && M >= 512 && (K >= 8192 || N >= 9216));
        if (can_io && want_tune) {
            int bi = -1; uint64_t sig = 0;
            if (nvfp4_disk_load(dkey, bi, sig) &&
                bi >= 0 && bi < n_ret && res[bi].state == CUBLAS_STATUS_SUCCESS &&
                res[bi].workspaceSize <= ws_cap && nvfp4_algo_sig(res[bi].algo) == sig) {
                algo = res[bi].algo;
                algo_ws = res[bi].workspaceSize;
                chosen_idx = bi;
                disk_hit = true;
            }
        }

        /* One-time capture-safe mini-autotune for large-K GEMMs (e.g. FLUX.2 linear2 K=16384 where
         * cuBLASLt heuristic[0] gives 201 TOPS vs heuristic[2] 373 TOPS = 1.86x faster, 0 MiB ws!). */
        bool did_tune = false;
        if (!disk_hit && want_tune && residual_bf16 != out_bf16 && can_io) {
            cudaEvent_t ev_s = nullptr, ev_e = nullptr;
            if (cudaEventCreate(&ev_s) == cudaSuccess && cudaEventCreate(&ev_e) == cudaSuccess) {
                const void* c_probe = residual_bf16 ? residual_bf16 : out_bf16;
                float best_ms = 1e30f;
                for (int ai = 0; ai < n_ret; ++ai) {
                    if (res[ai].workspaceSize > ws_cap) continue;
                    if (cublasLtMatmul(lt, desc, alpha_beta_dev_2f32, q_w_u8, layA, q_x_u8, layB,
                                       alpha_beta_dev_2f32 + 1, c_probe, layC, out_bf16, layD,
                                       &res[ai].algo, lt_ws, ws_cap, stream) != CUBLAS_STATUS_SUCCESS) {
                        (void)cudaGetLastError(); /* #395 P2-1: clear any sticky error from failed probe */
                        continue;
                    }
                    cudaEventRecord(ev_s, stream);
                    cublasStatus_t s1 = cublasLtMatmul(lt, desc, alpha_beta_dev_2f32, q_w_u8, layA, q_x_u8, layB,
                                                       alpha_beta_dev_2f32 + 1, c_probe, layC, out_bf16, layD,
                                                       &res[ai].algo, lt_ws, ws_cap, stream);
                    cublasStatus_t s2 = cublasLtMatmul(lt, desc, alpha_beta_dev_2f32, q_w_u8, layA, q_x_u8, layB,
                                                       alpha_beta_dev_2f32 + 1, c_probe, layC, out_bf16, layD,
                                                       &res[ai].algo, lt_ws, ws_cap, stream);
                    cudaEventRecord(ev_e, stream);
                    if (s1 == CUBLAS_STATUS_SUCCESS && s2 == CUBLAS_STATUS_SUCCESS &&
                        cudaEventSynchronize(ev_e) == cudaSuccess) {
                        float ms = 1e30f;
                        /* Strict deterministic hysteresis: switch away from heur[0] only when an
                         * alternate algo is genuinely >=3% faster; noise-tied algos keep heur[0]. */
                        if (cudaEventElapsedTime(&ms, ev_s, ev_e) == cudaSuccess) {
                            did_tune = true;
                            if (best_ms == 1e30f || ms < best_ms * 0.97f) {
                                best_ms = ms;
                                algo = res[ai].algo;
                                algo_ws = res[ai].workspaceSize;
                                chosen_idx = ai;
                            }
                        }
                    } else {
                        (void)cudaGetLastError();
                    }
                }
            }
            if (ev_e) cudaEventDestroy(ev_e);
            if (ev_s) cudaEventDestroy(ev_s);
        }

        if (did_tune) {
            nvfp4_disk_save(dkey, chosen_idx, nvfp4_algo_sig(algo));
        }

        std::lock_guard<std::mutex> lk(g_algo_mu);
        if (g_algo_cache.size() < 2048u) {
            auto it = g_algo_cache.find(key);
            if (it == g_algo_cache.end()) {
                g_algo_cache.emplace(key, Nvfp4CachedAlgo{algo, algo_ws});
            }
        }
    }
    (void)algo_ws;

    const void* c_ptr = residual_bf16 ? residual_bf16 : out_bf16;
    st = cublasLtMatmul(
        lt, desc,
        alpha_beta_dev_2f32,     /* device alpha = tscale_x * tscale_w */
        q_w_u8, layA,
        q_x_u8, layB,
        alpha_beta_dev_2f32 + 1, /* device beta = 1.0 or 0.0 */
        c_ptr, layC,
        out_bf16, layD,
        &algo,
        lt_ws, lt_ws ? lt_ws_bytes : 0u,
        stream);
    cleanup();
    if (st != CUBLAS_STATUS_SUCCESS) return cudaErrorUnknown;
    return cudaGetLastError();
#endif
}

} /* extern "C" */
namespace fdit_detail {

FDIT_DETAIL_HIDDEN cudaError_t gated_res_adaln_nvfp4_quant_1pass_bf16(
    __nv_bfloat16* x,
    const __nv_bfloat16* out,
    const __nv_bfloat16* gate0,
    const __nv_bfloat16* gate1,
    const __nv_bfloat16* scale0,
    const __nv_bfloat16* shift0,
    const __nv_bfloat16* scale1,
    const __nv_bfloat16* shift1,
    int32_t span0_len,
    const __nv_bfloat16* inv_s,
    const float* d_tscale,
    uint8_t* q_out,
    uint8_t* bs_out,
    int32_t M, int32_t K, float eps, cudaStream_t stream)
{
    if (!x || !out || !gate0 || !scale0 || !shift0 || !d_tscale || !q_out || !bs_out)
        return cudaErrorInvalidValue;
    if ((scale1 == nullptr) != (shift1 == nullptr) || (scale1 == nullptr) != (gate1 == nullptr))
        return cudaErrorInvalidValue;
    if (scale1 != nullptr && (span0_len < 0 || span0_len > M))
        return cudaErrorInvalidValue;
    if (M <= 0 || K <= 0 || (K & 63) != 0 || (K >> 4) > 256 || M > kNvfp4MaxM || !isfinite(eps) || eps < 0.0f)
        return cudaErrorInvalidValue;
    if (x == out || q_out == bs_out ||
        x == reinterpret_cast<__nv_bfloat16*>(q_out) || x == reinterpret_cast<__nv_bfloat16*>(bs_out) ||
        out == reinterpret_cast<const __nv_bfloat16*>(q_out) || out == reinterpret_cast<const __nv_bfloat16*>(bs_out) ||
        gate0 == reinterpret_cast<const __nv_bfloat16*>(q_out) || gate0 == reinterpret_cast<const __nv_bfloat16*>(bs_out) ||
        scale0 == reinterpret_cast<const __nv_bfloat16*>(q_out) || scale0 == reinterpret_cast<const __nv_bfloat16*>(bs_out) ||
        shift0 == reinterpret_cast<const __nv_bfloat16*>(q_out) || shift0 == reinterpret_cast<const __nv_bfloat16*>(bs_out) ||
        (gate1 && (gate1 == reinterpret_cast<const __nv_bfloat16*>(q_out) || gate1 == reinterpret_cast<const __nv_bfloat16*>(bs_out))) ||
        (scale1 && (scale1 == reinterpret_cast<const __nv_bfloat16*>(q_out) || scale1 == reinterpret_cast<const __nv_bfloat16*>(bs_out))) ||
        (shift1 && (shift1 == reinterpret_cast<const __nv_bfloat16*>(q_out) || shift1 == reinterpret_cast<const __nv_bfloat16*>(bs_out))) ||
        (inv_s && (inv_s == reinterpret_cast<const __nv_bfloat16*>(q_out) || inv_s == reinterpret_cast<const __nv_bfloat16*>(bs_out))))
        return cudaErrorInvalidValue;
    if (((reinterpret_cast<uintptr_t>(x) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(out) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(gate0) & 15u) != 0u) ||
        (gate1 && ((reinterpret_cast<uintptr_t>(gate1) & 15u) != 0u)) ||
        ((reinterpret_cast<uintptr_t>(scale0) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(shift0) & 15u) != 0u) ||
        (scale1 && ((reinterpret_cast<uintptr_t>(scale1) & 15u) != 0u)) ||
        (shift1 && ((reinterpret_cast<uintptr_t>(shift1) & 15u) != 0u)) ||
        (inv_s && ((reinterpret_cast<uintptr_t>(inv_s) & 15u) != 0u)) ||
        ((reinterpret_cast<uintptr_t>(q_out) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(bs_out) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(d_tscale) & 3u) != 0u))
        return cudaErrorMisalignedAddress;

    int32_t m_pad16  = round_up_i32(M, 16);
    int32_t m_pad128 = round_up_i32(M, 128);
    int32_t span_eff = (scale1 != nullptr) ? span0_len : M;
    if (nvfp4_sol_legacy_enabled()) {
        nvfp4_gated_res_adaln_quant_1pass_reg_kernel<<<static_cast<uint32_t>(m_pad128), 256, 0, stream>>>(
            x, out, gate0, gate1, scale0, shift0, scale1, shift1, span_eff, inv_s, d_tscale, q_out, bs_out,
            M, m_pad16, m_pad128, K, eps);
    } else {
        nvfp4_gated_res_adaln_quant_1pass_reg_sol_kernel<<<static_cast<uint32_t>(m_pad128), 256, 0, stream>>>(
            x, out, gate0, gate1, scale0, shift0, scale1, shift1, span_eff, inv_s, d_tscale, q_out, bs_out,
            M, m_pad16, m_pad128, K, eps);
    }
    return cudaGetLastError();
}

/* K-22a: speculative power-of-2 ts0 1-pass SwiGLU NVFP4 quant (Step-0 record path). */
FDIT_DETAIL_HIDDEN cudaError_t swiglu_nvfp4_quant_spec_bf16(
    const void* gu, const void* inv_s, void* q_out, void* bs_out,
    float* tscale_dev_f32, float* layer_ts_out, float ts0, int32_t M, int32_t K, cudaStream_t stream)
{
    if (!gu || !q_out || !bs_out || !tscale_dev_f32) return cudaErrorInvalidValue;
    if (gu == q_out || gu == bs_out || q_out == bs_out ||
        (inv_s != nullptr && (inv_s == q_out || inv_s == bs_out)))
        return cudaErrorInvalidValue;
    if (M <= 0 || K <= 0 || (K & 63) != 0 || M > kNvfp4MaxM || K > kNvfp4MaxK) return cudaErrorInvalidValue;
    if (!isfinite(ts0) || !(ts0 > 0.0f)) return cudaErrorInvalidValue;
    if (((reinterpret_cast<uintptr_t>(gu) & 15u) != 0u) ||
        (inv_s != nullptr && (reinterpret_cast<uintptr_t>(inv_s) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(q_out) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(bs_out) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(tscale_dev_f32) & 3u) != 0u))
        return cudaErrorMisalignedAddress;

    cudaError_t e = cudaMemsetAsync(tscale_dev_f32, 0, sizeof(float), stream);
    if (e != cudaSuccess) return e;
    int32_t m_pad16  = round_up_i32(M, 16);
    int32_t m_pad128 = round_up_i32(M, 128);
    int32_t ng = K >> 4;
    dim3 grid(static_cast<uint32_t>(m_pad128), static_cast<uint32_t>((ng + 255) / 256));
    nvfp4_swiglu_quant_spec_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(gu),
        static_cast<const __nv_bfloat16*>(inv_s),
        reinterpret_cast<uint32_t*>(tscale_dev_f32),
        static_cast<uint8_t*>(q_out),
        static_cast<uint8_t*>(bs_out),
        M, m_pad16, m_pad128, K, ts0);
    nvfp4_finalize_spec_tscale_kernel<<<1, 1, 0, stream>>>(
        reinterpret_cast<uint32_t*>(tscale_dev_f32), layer_ts_out, ts0);
    nvfp4_swiglu_quant_if_overflow_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(gu),
        static_cast<const __nv_bfloat16*>(inv_s),
        tscale_dev_f32,
        static_cast<uint8_t*>(q_out),
        static_cast<uint8_t*>(bs_out),
        M, m_pad16, m_pad128, K, ts0);
    return cudaGetLastError();
}

/* K-22a: speculative power-of-2 ts0 1-pass Concat+SwiGLU NVFP4 quant (FLUX.2 Step-0 record path). */
FDIT_DETAIL_HIDDEN cudaError_t concat_swiglu_nvfp4_quant_spec_bf16(
    const void* attn, const void* mlp_gu, const void* inv_s, void* q_out, void* bs_out,
    float* tscale_dev_f32, float* layer_ts_out, float ts0, int32_t M, int32_t H, int32_t mlp_h,
    cudaStream_t stream)
{
    if (!attn || !mlp_gu || !q_out || !bs_out || !tscale_dev_f32) return cudaErrorInvalidValue;
    if (attn == q_out || attn == bs_out ||
        mlp_gu == q_out || mlp_gu == bs_out ||
        q_out == bs_out ||
        (inv_s != nullptr && (inv_s == q_out || inv_s == bs_out)))
        return cudaErrorInvalidValue;
    if (M <= 0 || H <= 0 || mlp_h <= 0 || (H & 63) != 0 || (mlp_h & 63) != 0 || M > kNvfp4MaxM)
        return cudaErrorInvalidValue;
    int64_t K64 = static_cast<int64_t>(H) + static_cast<int64_t>(mlp_h);
    if (K64 > kNvfp4MaxK) return cudaErrorInvalidValue;
    if (!isfinite(ts0) || !(ts0 > 0.0f)) return cudaErrorInvalidValue;
    if (((reinterpret_cast<uintptr_t>(attn) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(mlp_gu) & 15u) != 0u) ||
        (inv_s != nullptr && (reinterpret_cast<uintptr_t>(inv_s) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(q_out) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(bs_out) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(tscale_dev_f32) & 3u) != 0u))
        return cudaErrorMisalignedAddress;

    int32_t K = static_cast<int32_t>(K64);
    cudaError_t e = cudaMemsetAsync(tscale_dev_f32, 0, sizeof(float), stream);
    if (e != cudaSuccess) return e;
    int32_t m_pad16  = round_up_i32(M, 16);
    int32_t m_pad128 = round_up_i32(M, 128);
    int32_t ng = K >> 4;
    dim3 grid(static_cast<uint32_t>(m_pad128), static_cast<uint32_t>((ng + 255) / 256));
    nvfp4_concat_swiglu_quant_spec_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(attn),
        static_cast<const __nv_bfloat16*>(mlp_gu),
        static_cast<const __nv_bfloat16*>(inv_s),
        reinterpret_cast<uint32_t*>(tscale_dev_f32),
        static_cast<uint8_t*>(q_out),
        static_cast<uint8_t*>(bs_out),
        M, m_pad16, m_pad128, H, mlp_h, ts0);
    nvfp4_finalize_spec_tscale_kernel<<<1, 1, 0, stream>>>(
        reinterpret_cast<uint32_t*>(tscale_dev_f32), layer_ts_out, ts0);
    nvfp4_concat_swiglu_quant_if_overflow_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(attn),
        static_cast<const __nv_bfloat16*>(mlp_gu),
        static_cast<const __nv_bfloat16*>(inv_s),
        tscale_dev_f32,
        static_cast<uint8_t*>(q_out),
        static_cast<uint8_t*>(bs_out),
        M, m_pad16, m_pad128, H, mlp_h, ts0);
    return cudaGetLastError();
}

FDIT_DETAIL_HIDDEN cudaError_t swiglu_nvfp4_quant_1pass_coloff_bf16(
    const void* mlp_gu, const void* inv_s_full, const float* d_tscale,
    void* q_out, void* bs_out, int32_t M, int32_t H, int32_t mlp_h, cudaStream_t stream)
{
    if (!mlp_gu || !d_tscale || !q_out || !bs_out) return cudaErrorInvalidValue;
    if (mlp_gu == q_out || mlp_gu == bs_out || q_out == bs_out ||
        (inv_s_full != nullptr && (inv_s_full == q_out || inv_s_full == bs_out)))
        return cudaErrorInvalidValue;
    if (M <= 0 || H <= 0 || mlp_h <= 0 || (H & 63) != 0 || (mlp_h & 63) != 0 || M > kNvfp4MaxM)
        return cudaErrorInvalidValue;
    int64_t K64 = static_cast<int64_t>(H) + static_cast<int64_t>(mlp_h);
    if (K64 > kNvfp4MaxK) return cudaErrorInvalidValue;
    if (((reinterpret_cast<uintptr_t>(mlp_gu) & 15u) != 0u) ||
        (inv_s_full != nullptr && (reinterpret_cast<uintptr_t>(inv_s_full) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(q_out) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(bs_out) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(d_tscale) & 3u) != 0u))
        return cudaErrorMisalignedAddress;
    const __nv_bfloat16* inv_mlp = inv_s_full
        ? (static_cast<const __nv_bfloat16*>(inv_s_full) + H) : nullptr;
    int32_t m_pad16  = round_up_i32(M, 16);
    int32_t m_pad128 = round_up_i32(M, 128);
    int32_t mlp_ng   = mlp_h >> 4;
    int32_t col_ng0  = H >> 4;
    int32_t out_ng   = static_cast<int32_t>(K64) >> 4;
    dim3 grid(static_cast<uint32_t>(m_pad128), static_cast<uint32_t>((mlp_ng + 255) / 256));
    nvfp4_swiglu_quant_coloff_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(mlp_gu), inv_mlp, d_tscale,
        static_cast<uint8_t*>(q_out), static_cast<uint8_t*>(bs_out),
        M, m_pad16, m_pad128, mlp_h, col_ng0, out_ng);
    return cudaGetLastError();
}

__global__ void nvfp4_swap_nibbles_u4_kernel(uint4* __restrict__ data, size_t n_vec) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_vec) return;
    uint4 v = data[i];
    v.x = ((v.x & 0x0F0F0F0Fu) << 4) | ((v.x >> 4) & 0x0F0F0F0Fu);
    v.y = ((v.y & 0x0F0F0F0Fu) << 4) | ((v.y >> 4) & 0x0F0F0F0Fu);
    v.z = ((v.z & 0x0F0F0F0Fu) << 4) | ((v.z >> 4) & 0x0F0F0F0Fu);
    v.w = ((v.w & 0x0F0F0F0Fu) << 4) | ((v.w >> 4) & 0x0F0F0F0Fu);
    data[i] = v;
}

__global__ void nvfp4_swap_nibbles_u8_kernel(uint8_t* __restrict__ data, size_t nbytes) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= nbytes) return;
    uint8_t b = data[i];
    data[i] = static_cast<uint8_t>((b >> 4) | ((b & 0x0Fu) << 4));
}

/* Convert ComfyUI/BFL hi_first packed E2M1 nibbles -> native cuBLASLt lo_first in-place on device. */
FDIT_DETAIL_HIDDEN cudaError_t nvfp4_swap_nibbles_inplace(void* data, size_t nbytes, cudaStream_t stream) {
    if (!data || nbytes == 0u) return cudaSuccess;
    constexpr size_t kThreads = 256u;
    if (((reinterpret_cast<uintptr_t>(data) & 15u) == 0u) && ((nbytes & 15u) == 0u)) {
        const size_t n_vec = nbytes >> 4;
        const size_t blocks = (n_vec + kThreads - 1u) / kThreads;
        nvfp4_swap_nibbles_u4_kernel<<<static_cast<uint32_t>(blocks), static_cast<uint32_t>(kThreads), 0, stream>>>(
            static_cast<uint4*>(data), n_vec);
    } else {
        const size_t blocks = (nbytes + kThreads - 1u) / kThreads;
        nvfp4_swap_nibbles_u8_kernel<<<static_cast<uint32_t>(blocks), static_cast<uint32_t>(kThreads), 0, stream>>>(
            static_cast<uint8_t*>(data), nbytes);
    }
    return cudaGetLastError();
}

} /* namespace fdit_detail */
