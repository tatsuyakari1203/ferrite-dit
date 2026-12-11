/*
 * Ferrite-DiT Phase G — Standalone Zero-Python / Zero-cuDNN Hann Tiled BF16 FLUX.2/FLUX.3 VAE Decoder.
 *
 * Portable across Windows (MSVC / clang-cl) and Linux (GCC / Clang), sm_86 (RTX 3060 8/12GB) + sm_120 (RTX 5060 Ti).
 * Architecture (flux2-vae.safetensors decoder-only, ~94.6 MiB BF16 weights):
 *   1. Exact FP32 BatchNorm de-normalization (eps=1e-4) + 2x2 unpatchify [128,H,W] -> NHWC [2H,2W,32].
 *   2. NHWC channels-last execution: zero-copy 1x1 convs via cuBLASLt BF16 Tensor Core GEMMs,
 *      row-chunked (GN+SiLU slab -> uint4 im2col) 3x3 convs (zero redundant expf, bounded 48 MiB scratch!),
 *      and fused 2x nearest-upsample im2col (eliminates full-res upsample intermediate buffer!).
 *   3. Exact FP32 GroupNorm(32, eps=1e-6) with strided Global GroupNorm (mean, var) sync across tiles.
 *   4. Tiled online-softmax cuBLASLt BF16 Tensor Core mid.attn_1 (D=512, 14 MiB fixed scratch for ANY N!).
 *   5. Border-aware 2D raised-cosine Hann ramp accumulated on host CPU (< 1 GiB GPU VRAM at 4096x4096!).
 */
#include "ferrite_dit_api.h"
#include "fdit_vae_ext.h"
#include "fdit_optical_v4.h"
#include "fdit_safetensors.hpp"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <cstdlib>
#include <deque>
#include <exception>
#include <limits>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include <stdio.h>
#include <limits.h>
#ifdef _WIN32
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #include <windows.h> /* MoveFileExW / MultiByteToWideChar for UTF-8 atomic cache I/O. */
  #include <direct.h>
  #include <process.h>
#else
  #include <sys/stat.h>
  #include <unistd.h>
#endif

namespace {

constexpr int32_t kNumGroups = 32;
static_assert(kNumGroups == 32, "vae_gn32_reduce_kernel assumes exactly one 32-lane warp per group");
constexpr int32_t kNumGnLayers = 30; /* 2(mb1)+1(attn)+2(mb2)+4*3*2(up3..0)+1(norm_out) */
constexpr float   kBnEps = 1e-4f;
constexpr float   kGnEps = 1e-6f;
constexpr float   kPiF   = 3.14159265358979323846f;
constexpr size_t  kAlign = 256u;

/* Portable device -inf without MSVC UCRT INFINITY overflow macro (#221-D under NVCC). */
static __device__ __forceinline__ float neg_inf_f32() {
    return __int_as_float(static_cast<int>(0xff800000u));
}

static inline size_t align_up(size_t x, size_t a = kAlign) {
    return (x + a - 1u) & ~(a - 1u);
}

/* L2-adaptive im2col cap: >=40 MiB L2 (A100/H100/RTX PRO) prefers 48 MiB, smaller keeps 24 MiB. */
static inline size_t default_im2col_cap_bytes(int l2_bytes) {
    return (l2_bytes >= (40 << 20)) ? (size_t)(48ULL << 20) : (size_t)(24ULL << 20);
}

/* Portable trailing-zero count for positive power-of-two (MSVC + GCC + Clang). */
static inline int32_t ctz_pow2_i32(int32_t v) {
    int32_t s = 0;
    while (v > 1) { v >>= 1; ++s; }
    return s;
}

/* K-16b: strict env toggle (exact "1" match); read dynamically per call for clean runtime A/B. */
static inline bool vae_no_wino_u2() {
    const char* e = std::getenv("FDIT_VAE_NO_WINO_U2");
    return (e != nullptr && e[0] == '1' && e[1] == '\0');
}

/* K-17a: FP16 Tensor Core arch gate. Datacenter 1:1 archs (sm_80 A100, sm_90 H100, sm_100 B200)
 * stay on exact BF16 C32F; GeForce/RTX 2:1 archs (sm_86/89/120+) get FP16 C16F. Read per-call for A/B. */
static inline bool is_fp16_fast_arch(int32_t cc_major, int32_t cc_minor) {
    return (cc_major == 8 && cc_minor >= 6) || (cc_major >= 12);
}

/* K-17a: Winograd FP16 toggle. FDIT_VAE_WINO_FP16: "0"->off, "1"->on, unset->is_fp16_fast_arch. */
static inline bool vae_use_wino_fp16(int32_t cc_major, int32_t cc_minor) {
    const char* e = std::getenv("FDIT_VAE_WINO_FP16");
    if (e != nullptr) {
        if (e[0] == '0' && e[1] == '\0') return false;
        if (e[0] == '1' && e[1] == '\0') return true;
    }
    return is_fp16_fast_arch(cc_major, cc_minor);
}

/* K-17a: mid.attn_1 FP16 toggle. FDIT_VAE_MID_FP16: "0"->off, "1"->on, unset->is_fp16_fast_arch.
 * Always disabled when FDIT_VAE_CONV_MODE=="im2col" (golden-reference path stays pure BF16). */
static inline bool vae_use_mid_fp16(int32_t cc_major, int32_t cc_minor) {
    if (const char* s = std::getenv("FDIT_VAE_CONV_MODE")) {
        if (strcmp(s, "im2col") == 0) return false;
    }
    const char* e = std::getenv("FDIT_VAE_MID_FP16");
    if (e != nullptr) {
        if (e[0] == '0' && e[1] == '\0') return false;
        if (e[0] == '1' && e[1] == '\0') return true;
    }
    return is_fp16_fast_arch(cc_major, cc_minor);
}

/* K-18a: strict env toggle (exact "1" match); read dynamically per call for clean runtime A/B. */
static inline bool vae_no_tail_slab() {
    const char* e = std::getenv("FDIT_VAE_NO_TAIL_SLAB");
    return (e != nullptr && e[0] == '1' && e[1] == '\0');
}

/* K-18a: Winograd 512->512 tail slab size in MiB (FDIT_VAE_WINO_SLAB_512_MB), default 32 (exact 32 MiB L2 fit). */
static inline int32_t vae_wino_slab_512_mb() {
    const char* e = std::getenv("FDIT_VAE_WINO_SLAB_512_MB");
    if (e != nullptr && e[0] >= '0' && e[0] <= '9') {
        long v = strtol(e, nullptr, 10);
        if (v >= 16 && v <= 160) return static_cast<int32_t>(v);
    }
    return 32;
}

/* K-19a: strict env toggle (exact "1" match); disables in-place bottom-to-top upsample. */
static inline bool vae_no_inplace_up() {
    const char* e = std::getenv("FDIT_VAE_NO_INPLACE_UP");
    return (e != nullptr && e[0] == '1' && e[1] == '\0');
}

/* K-20a: strict env toggle (exact "1" match); disables producer-fused GroupNorm-32 epilogue. */
static inline bool vae_no_fused_gn() {
    const char* e = std::getenv("FDIT_VAE_NO_FUSED_GN");
    return (e != nullptr && e[0] == '1' && e[1] == '\0');
}

/* ---- CUDA Kernels (all STACK:0 LOCAL:0, sm_86 + sm_120) ---- */

__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ double warp_sum_f64(double v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ int32_t ctz_pow2_dev_i32(int32_t v) {
    int32_t s = 0;
    while (v > 1) { v >>= 1; ++s; }
    return s;
}

__device__ __forceinline__ float silu_f32(float x) {
    /* MUFU.EX2 fast path (__expf) instead of libdevice expf; PSNR gate verified. */
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float silu_fast_f32(float x) {
    /* Exact on 65,533 / 65,536 (99.995%) finite BF16 values; skips 16-insn IEEE div. */
    return __fdividef(x, 1.0f + __expf(-x));
}

static inline bool vae_no_wino_u4() {
    const char* e = std::getenv("FDIT_VAE_NO_WINO_U4");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
}

/* W-4: Per-tile CUDA Graph cache toggle. FDIT_VAE_CUDA_GRAPH: "0"->off, "1"->on (all tiles),
 * unset->auto (ON for multi-tile 2K/4K decodes where 25-49 tiles amortize capture for -115 ms net gain;
 * OFF for single-tile 1K decodes to avoid ~35 ms capture overhead on image #2). */
static inline bool vae_use_cuda_graph(bool multi_tile) {
    const char* e = std::getenv("FDIT_VAE_CUDA_GRAPH");
    if (e != nullptr && e[0] == '0' && e[1] == '\0') return false;
    if (e != nullptr && e[0] == '1' && e[1] == '\0') return true;
    return multi_tile;
}

static inline uint32_t vae_float_bits(float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static inline uint32_t vae_graph_env_sig(int32_t cc_major, int32_t cc_minor) {
    uint32_t cm = 0u;
    if (const char* s = std::getenv("FDIT_VAE_CONV_MODE")) {
        if (strcmp(s, "igemm") == 0)       cm = 1u;
        else if (strcmp(s, "wino") == 0)   cm = 2u;
        else if (strcmp(s, "im2col") == 0) cm = 3u;
    }
    uint32_t slab_mb = static_cast<uint32_t>(vae_wino_slab_512_mb()) & 0xFFu;
    return cm
        | (vae_use_wino_fp16(cc_major, cc_minor) ? (1u << 2) : 0u)
        | (vae_use_mid_fp16(cc_major, cc_minor)  ? (1u << 3) : 0u)
        | (vae_no_wino_u2()     ? (1u << 4) : 0u)
        | (vae_no_wino_u4()     ? (1u << 5) : 0u)
        | (vae_no_tail_slab()   ? (1u << 6) : 0u)
        | (vae_no_inplace_up()  ? (1u << 7) : 0u)
        | (vae_no_fused_gn()    ? (1u << 8) : 0u)
        | (slab_mb << 16);
}

/* [128, th, tw] NCHW BF16 -> (z * bn_std + bn_mean) -> unpatchify 2x2 -> [2*th, 2*tw, 32] NHWC BF16.
 * Matches ComfyUI: rearrange("... (c pi pj) i j -> ... c (i pi) (j pj)", pi=2, pj=2). */
__global__ void vae_bn_unpatchify_kernel(
    const __nv_bfloat16* __restrict__ z_nchw,
    const float* __restrict__ bn_mean,
    const float* __restrict__ bn_std,
    __nv_bfloat16* __restrict__ out_nhwc,
    int32_t th, int32_t tw)
{
    int64_t total = static_cast<int64_t>(th) * tw * 128LL;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int32_t c128 = static_cast<int32_t>(idx & 127LL);
    int64_t pix = idx >> 7;
    int32_t y = static_cast<int32_t>(pix / tw);
    int32_t x = static_cast<int32_t>(pix - static_cast<int64_t>(y) * tw);

    int32_t c  = c128 >> 2;
    int32_t pi = (c128 >> 1) & 1;
    int32_t pj = c128 & 1;
    int32_t oy = (y << 1) + pi;
    int32_t ox = (x << 1) + pj;
    int32_t ow = tw << 1;

    float zv = __bfloat162float(z_nchw[(static_cast<int64_t>(c128) * th + y) * tw + x]);
    float val = zv * bn_std[c128] + bn_mean[c128];
    out_nhwc[(static_cast<int64_t>(oy) * ow + ox) * 32LL + c] = __float2bfloat16(val);
}

/* Extract strided proxy or contiguous tile from device NCHW [128, lh, lw] -> [128, th, tw]. */
__global__ void vae_extract_latent_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int32_t lh, int32_t lw,
    int32_t y0, int32_t x0,
    int32_t sy, int32_t sx,
    int32_t th, int32_t tw)
{
    int64_t total = static_cast<int64_t>(128) * th * tw;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int32_t tx = static_cast<int32_t>(idx % tw);
    int64_t t1 = idx / tw;
    int32_t ty = static_cast<int32_t>(t1 % th);
    int32_t ch = static_cast<int32_t>(t1 / th);
    int32_t py = y0 + ty * sy;
    int32_t px = x0 + tx * sx;
    dst[idx] = src[(static_cast<int64_t>(ch) * lh + py) * lw + px];
}

/* S0-b: Extract latent tile from device NCHW [128, lh, lw] with optional toroidal modulo wrap. */
__global__ void vae_extract_latent_wrap_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int32_t lh, int32_t lw,
    int32_t y0, int32_t x0,
    int32_t sy, int32_t sx,
    int32_t th, int32_t tw,
    int32_t wrap_y, int32_t wrap_x)
{
    int64_t total = static_cast<int64_t>(128) * th * tw;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int32_t tx = static_cast<int32_t>(idx % tw);
    int64_t t1 = idx / tw;
    int32_t ty = static_cast<int32_t>(t1 % th);
    int32_t ch = static_cast<int32_t>(t1 / th);
    int32_t py = y0 + ty * sy;
    int32_t px = x0 + tx * sx;
    if (wrap_y != 0) { py %= lh; if (py < 0) py += lh; }
    if (wrap_x != 0) { px %= lw; if (px < 0) px += lw; }
    dst[idx] = src[(static_cast<int64_t>(ch) * lh + py) * lw + px];
}

/* S0-b: Extract RGB F32 [img_h, img_w, 3] -> NHWC padded-8 BF16 [th, tw, 8] (scaled x*2-1, ch 3..7 = 0). */
__global__ void vae_rgb_f32_to_nhwc8_bf16_kernel(
    const float* __restrict__ src_rgb,
    __nv_bfloat16* __restrict__ dst_nhwc8,
    int32_t img_h, int32_t img_w,
    int32_t y0, int32_t x0,
    int32_t sy, int32_t sx,
    int32_t th, int32_t tw,
    int32_t wrap_y, int32_t wrap_x)
{
    int64_t total = static_cast<int64_t>(th) * tw;
    int64_t p = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= total) return;
    int32_t ty = static_cast<int32_t>(p / tw);
    int32_t tx = static_cast<int32_t>(p - static_cast<int64_t>(ty) * tw);
    int32_t py = y0 + ty * sy;
    int32_t px = x0 + tx * sx;
    if (wrap_y != 0) { py %= img_h; if (py < 0) py += img_h; }
    else { if (py < 0) py = 0; else if (py >= img_h) py = img_h - 1; }
    if (wrap_x != 0) { px %= img_w; if (px < 0) px += img_w; }
    else { if (px < 0) px = 0; else if (px >= img_w) px = img_w - 1; }
    const float* sp = src_rgb + (static_cast<int64_t>(py) * img_w + px) * 3LL;
    __nv_bfloat16 b0 = __float2bfloat16(sp[0] * 2.0f - 1.0f);
    __nv_bfloat16 b1 = __float2bfloat16(sp[1] * 2.0f - 1.0f);
    __nv_bfloat16 b2 = __float2bfloat16(sp[2] * 2.0f - 1.0f);
    uint16_t u0, u1, u2;
    memcpy(&u0, &b0, 2); memcpy(&u1, &b1, 2); memcpy(&u2, &b2, 2);
    uint4 out4 = make_uint4(
        static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16),
        static_cast<uint32_t>(u2), 0u, 0u);
    reinterpret_cast<uint4*>(dst_nhwc8)[p] = out4;
}

/* S0-b: Extract RGB uint8 [img_h, img_w, 3] -> NHWC padded-8 BF16 [th, tw, 8] (scaled x*(2/255)-1). */
__global__ void vae_rgb_u8_to_nhwc8_bf16_kernel(
    const uint8_t* __restrict__ src_rgb,
    __nv_bfloat16* __restrict__ dst_nhwc8,
    int32_t img_h, int32_t img_w,
    int32_t y0, int32_t x0,
    int32_t sy, int32_t sx,
    int32_t th, int32_t tw,
    int32_t wrap_y, int32_t wrap_x)
{
    int64_t total = static_cast<int64_t>(th) * tw;
    int64_t p = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= total) return;
    int32_t ty = static_cast<int32_t>(p / tw);
    int32_t tx = static_cast<int32_t>(p - static_cast<int64_t>(ty) * tw);
    int32_t py = y0 + ty * sy;
    int32_t px = x0 + tx * sx;
    if (wrap_y != 0) { py %= img_h; if (py < 0) py += img_h; }
    else { if (py < 0) py = 0; else if (py >= img_h) py = img_h - 1; }
    if (wrap_x != 0) { px %= img_w; if (px < 0) px += img_w; }
    else { if (px < 0) px = 0; else if (px >= img_w) px = img_w - 1; }
    const uint8_t* sp = src_rgb + (static_cast<int64_t>(py) * img_w + px) * 3LL;
    constexpr float kInv255 = 1.0f / 255.0f;
    __nv_bfloat16 b0 = __float2bfloat16(static_cast<float>(sp[0]) * kInv255 * 2.0f - 1.0f);
    __nv_bfloat16 b1 = __float2bfloat16(static_cast<float>(sp[1]) * kInv255 * 2.0f - 1.0f);
    __nv_bfloat16 b2 = __float2bfloat16(static_cast<float>(sp[2]) * kInv255 * 2.0f - 1.0f);
    uint16_t u0, u1, u2;
    memcpy(&u0, &b0, 2); memcpy(&u1, &b1, 2); memcpy(&u2, &b2, 2);
    uint4 out4 = make_uint4(
        static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16),
        static_cast<uint32_t>(u2), 0u, 0u);
    reinterpret_cast<uint4*>(dst_nhwc8)[p] = out4;
}

/* S0-b: Asymmetric pad (left=0, right=1, top=0, bottom=1) 3x3 stride-2 im2col for LDM Downsample.
 * Exact match to F.pad(x, (0,1,0,1), constant=0) + Conv2d(k=3, stride=2, pad=0). C % 8 == 0. */
__global__ void vae_im2col_3x3_s2_asym_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ col,
    int32_t H, int32_t W, int32_t C,
    int32_t oy0, int32_t oh_chunk, int32_t OW)
{
    const int32_t cv = C >> 3;
    const int64_t dy = blockIdx.z;
    if (dy >= oh_chunk) return;
    const int64_t row_vecs = static_cast<int64_t>(OW) * cv;
    const int64_t t = static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    if (t >= row_vecs) return;
    const int32_t ox = static_cast<int32_t>(t / cv);
    const int32_t c_idx = static_cast<int32_t>(t - static_cast<int64_t>(ox) * cv);
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint4* d4 = reinterpret_cast<uint4*>(col);
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    const int32_t oy = oy0 + static_cast<int32_t>(dy);
    const int64_t dst_base = (dy * static_cast<int64_t>(OW) + ox) * (9LL * cv) + c_idx;
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        const int32_t kh = k / 3;
        const int32_t kw = k - kh * 3;
        const int32_t iy = (oy << 1) + kh;
        const int32_t ix = (ox << 1) + kw;
        if (iy < H && ix < W) {
            d4[dst_base + static_cast<int64_t>(k) * cv] =
                s4[(static_cast<int64_t>(iy) * W + ix) * cv + c_idx];
        } else {
            d4[dst_base + static_cast<int64_t>(k) * cv] = zero4;
        }
    }
}

/* S0-b: Exact FLUX.2 encoder tail: posterior.mode() (first 32 of 64 ch in NHWC [2*th, 2*tw, 64])
 * -> 2x2 patchify (c, pi, pj) -> c128=(c<<2)|(pi<<1)|pj -> BatchNorm (z - mean) / std
 * -> NCHW [128, th, tw] into either F32 (out_f32) or BF16 (out_bf16). */
__global__ void vae_patch_bn_kernel(
    const __nv_bfloat16* __restrict__ in_nhwc64,
    const float* __restrict__ bn_mean,
    const float* __restrict__ bn_std,
    float* __restrict__ out_f32,
    __nv_bfloat16* __restrict__ out_bf16,
    int32_t th, int32_t tw)
{
    const int64_t total = static_cast<int64_t>(128) * th * tw;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int32_t x = static_cast<int32_t>(idx % tw);
    const int64_t t1 = idx / tw;
    const int32_t y = static_cast<int32_t>(t1 % th);
    const int32_t c128 = static_cast<int32_t>(t1 / th);
    const int32_t c  = c128 >> 2;
    const int32_t pi = (c128 >> 1) & 1;
    const int32_t pj = c128 & 1;
    const int32_t iy = (y << 1) + pi;
    const int32_t ix = (x << 1) + pj;
    const int32_t iw = tw << 1;
    const float zv = __bfloat162float(in_nhwc64[(static_cast<int64_t>(iy) * iw + ix) * 64LL + c]);
    const float val = (zv - bn_mean[c128]) / bn_std[c128];
    if (out_f32 != nullptr) out_f32[idx] = val;
    if (out_bf16 != nullptr) out_bf16[idx] = __float2bfloat16(val);
}

/* ============================================================================
 * Wave FD-W7a1: FLUX.1 / Z-Image-Turbo 16-ch VAE affine scaling (STACK:0 LOCAL:0).
 * ComfyUI/Diffusers AutoencoderKL constants for FLUX.1 & Z-Image-Turbo ae.safetensors:
 *   scaling_factor = 0.3611, shift_factor = 0.1159.
 * Latent is [16, H/8, W/8] NCHW directly (NO 2x2 pixel-unshuffle like FLUX.2's
 * packed [128, H/16, W/16]); the decoder upsamples 8x total via up.3..up.1.
 * ========================================================================= */
constexpr float kFlux1Scaling = 0.3611f;
constexpr float kFlux1Shift   = 0.1159f;

/* Extract a [z_ch, th, tw] NCHW BF16 latent tile from [z_ch, lh, lw] with optional toroidal wrap. */
__global__ void vae_extract_latent_ch_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int32_t z_ch, int32_t lh, int32_t lw,
    int32_t y0, int32_t x0,
    int32_t sy, int32_t sx,
    int32_t th, int32_t tw,
    int32_t wrap_y, int32_t wrap_x)
{
    const int64_t total = static_cast<int64_t>(z_ch) * th * tw;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int32_t tx = static_cast<int32_t>(idx % tw);
    const int64_t t1 = idx / tw;
    const int32_t ty = static_cast<int32_t>(t1 % th);
    const int32_t ch = static_cast<int32_t>(t1 / th);
    int32_t py = y0 + ty * sy;
    int32_t px = x0 + tx * sx;
    if (wrap_y != 0) { py %= lh; if (py < 0) py += lh; }
    if (wrap_x != 0) { px %= lw; if (px < 0) px += lw; }
    dst[idx] = src[(static_cast<int64_t>(ch) * lh + py) * lw + px];
}

/* Decode affine: [16, th, tw] NCHW BF16 -> [th, tw, 16] NHWC BF16: z_dec = z / scaling + shift. */
__global__ void vae_flux1_dec_affine_kernel(
    const __nv_bfloat16* __restrict__ z_nchw,
    __nv_bfloat16* __restrict__ out_nhwc,
    int32_t th, int32_t tw,
    float scaling_factor, float shift_factor)
{
    const int64_t total = static_cast<int64_t>(16) * th * tw;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int32_t x = static_cast<int32_t>(idx % tw);
    const int64_t t1 = idx / tw;
    const int32_t y = static_cast<int32_t>(t1 % th);
    const int32_t c = static_cast<int32_t>(t1 / th);
    const float zv = __bfloat162float(z_nchw[(static_cast<int64_t>(c) * th + y) * tw + x]);
    out_nhwc[(static_cast<int64_t>(y) * tw + x) * 16LL + c] =
        __float2bfloat16(zv / scaling_factor + shift_factor);
}

/* Encode affine: [th, tw, 32] NHWC BF16 (first 16 ch = posterior mean/mode) -> [16, th, tw] NCHW
 * F32 (+ optional BF16): z_enc = (mean - shift) * scaling. */
__global__ void vae_flux1_enc_affine_kernel(
    const __nv_bfloat16* __restrict__ in_nhwc32,
    float* __restrict__ out_f32,
    __nv_bfloat16* __restrict__ out_bf16,
    int32_t th, int32_t tw,
    float scaling_factor, float shift_factor)
{
    const int64_t total = static_cast<int64_t>(16) * th * tw;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int32_t x = static_cast<int32_t>(idx % tw);
    const int64_t t1 = idx / tw;
    const int32_t y = static_cast<int32_t>(t1 % th);
    const int32_t c = static_cast<int32_t>(t1 / th);
    const float mv = __bfloat162float(in_nhwc32[(static_cast<int64_t>(y) * tw + x) * 32LL + c]);
    const float zv = (mv - shift_factor) * scaling_factor;
    if (out_f32 != nullptr) out_f32[idx] = zv;
    if (out_bf16 != nullptr) out_bf16[idx] = __float2bfloat16(zv);
}

/* S0-b: Disjoint F32 [n] -> IEEE-754 FP16 (uint16_t bits) [n] for 0-ms single-tile EXR export. */
__global__ void vae_f32_to_f16_kernel(
    const float* __restrict__ src,
    uint16_t* __restrict__ dst,
    int64_t n)
{
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    __half h = __float2half_rn(src[i]);
    uint16_t u;
    memcpy(&u, &h, 2);
    dst[i] = u;
}

/* Coalesced NHWC GroupNorm-32 stats: grid=(nslices,1), 256 threads read contiguous uint4 across rows.
 * Covers C in {128,256} only (C%8==0, base ptr 16B aligned): TPR=C/8 <= 32 threads per pixel, each
 * thread loads one uint4 (8xBF16). C=128: g0=2*lane (two adjacent groups); C=256: g0=lane.
 * Float accumulators flush to double every 32 px.
 * Fixed-order shared-memory reduction -> psum/psq [nslices][32]. ZERO atomicAdd. */
__global__ void vae_gn32_stats_coalesced_kernel(
    const __nv_bfloat16* __restrict__ x,
    double* __restrict__ psum, double* __restrict__ psq,
    int32_t npix, int32_t C)
{
    const int32_t slice = blockIdx.x, nslices = gridDim.x;
    const int32_t tpr = C >> 3;                 /* threads per pixel: 16 (C=128) or 32 (C=256) */
    const int32_t ppb = blockDim.x / tpr;       /* pixels per block iteration */
    const int32_t lane = threadIdx.x & (tpr - 1);
    const int32_t pidx = threadIdx.x / tpr;
    /* group(s) owned by this thread's uint4 (unique owner: tpr <= 32) */
    const int32_t g0 = (C == 128) ? (lane << 1) : lane;

    float ps[2] = {0.f, 0.f}, pq[2] = {0.f, 0.f};
    double ds[2] = {0.0, 0.0}, dq[2] = {0.0, 0.0};
    int32_t fcnt = 0;
    for (int64_t p = static_cast<int64_t>(slice) * ppb + pidx; p < npix; p += static_cast<int64_t>(nslices) * ppb) {
        const uint4 u = reinterpret_cast<const uint4*>(x + p * C)[lane];
        const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&u);
        #pragma unroll
        for (int j = 0; j < 8; ++j) { float vd = __bfloat162float(b[j]); if (j < 4) { ps[0] += vd; pq[0] += vd * vd; } else { ps[1] += vd; pq[1] += vd * vd; } }
        if (C != 128) { /* single-group cases: fold half-1 into half-0 */
            ps[0] += ps[1]; pq[0] += pq[1]; ps[1] = pq[1] = 0.f;
        }
        if (++fcnt == 32) {
            ds[0] += (double)ps[0]; dq[0] += (double)pq[0];
            if (C == 128) { ds[1] += (double)ps[1]; dq[1] += (double)pq[1]; }
            ps[0] = ps[1] = pq[0] = pq[1] = 0.f; fcnt = 0;
        }
    }
    ds[0] += (double)ps[0]; dq[0] += (double)pq[0];
    if (C == 128) { ds[1] += (double)ps[1]; dq[1] += (double)pq[1]; }

    /* Deterministic block reduction per owned group: warp tree -> shared[warp] -> warp0 tree. */
    __shared__ double sh_s[8][32], sh_q[8][32];   /* per-group SMEM, blockDim.x == 256 -> nwarp == 8 */
    const int32_t wl   = threadIdx.x & 31;
    const int32_t warp = threadIdx.x >> 5;
    if (C == 128) {
        /* Lanes 0..15 and 16..31 hold matching groups for two distinct pixels in this warp. */
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            ds[k] += __shfl_down_sync(0xffffffffu, ds[k], 16);
            dq[k] += __shfl_down_sync(0xffffffffu, dq[k], 16);
        }
        if (wl < 16) {
            sh_s[warp][g0]     = ds[0];
            sh_q[warp][g0]     = dq[0];
            sh_s[warp][g0 + 1] = ds[1];
            sh_q[warp][g0 + 1] = dq[1];
        }
    } else if (C == 512) {
        /* C == 512: tpr == 64, 4 pixels per 256-thread CTA. lane = threadIdx.x & 63; group g = lane >> 1
         * (adjacent lanes 2g/2g+1 hold the 2 uint4 halves of group g). Fold even/odd pair via shfl_down(1)
         * within each warp (warp covers lanes 0..31 or 32..63 of one pixel -> never mixes groups!), then
         * ONLY even lanes write sh_s[row_in_cta][g] with row_in_cta = threadIdx.x >> 6 (0..3). */
        const int32_t g = lane >> 1;
        ds[0] += __shfl_down_sync(0xffffffffu, ds[0], 1);
        dq[0] += __shfl_down_sync(0xffffffffu, dq[0], 1);
        const int32_t row_in_cta = threadIdx.x >> 6; /* 0..3 */
        if ((wl & 1) == 0) {
            sh_s[row_in_cta][g] = ds[0];
            sh_q[row_in_cta][g] = dq[0];
        }
    } else {
        /* C == 256: tpr == 32, wl == lane == g0 (0..31), 1 pixel per warp -> no intra-warp shuffle! */
        sh_s[warp][g0] = ds[0];
        sh_q[warp][g0] = dq[0];
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        const int32_t g = threadIdx.x;
        const int32_t nrows = (C == 512) ? (blockDim.x >> 6) : (blockDim.x >> 5); /* fixed-order sum over CTA rows */
        double ts = 0.0, tq = 0.0;
        #pragma unroll
        for (int w = 0; w < nrows; ++w) {
            ts += sh_s[w][g];
            tq += sh_q[w][g];
        }
        psum[static_cast<int64_t>(slice) * kNumGroups + g] = ts;
        psq[static_cast<int64_t>(slice) * kNumGroups + g]  = tq;
    }
}

/* K-20a: coalesced stage-1 CTA reduction over producer-fused per-CTA (sum[32], sq[32]) partials.
 * grid=(nslices,1), block=256 (8 warps). Warp w owns stride cta = blockIdx.x*8 + w; lane g accumulates
 * double over cta_sum[cta*32+g] / cta_sq[cta*32+g]. Fixed-order shared reduction -> psum/psq [nslices][32].
 * ZERO atomicAdd -> 100% deterministic. Layout matches vae_gn32_reduce_kernel (psum[slice*32+g]). */
__global__ void vae_gn32_reduce_cta_stage1_kernel(
    const float* __restrict__ cta_sum,   /* [nctas, 32] */
    const float* __restrict__ cta_sq,    /* [nctas, 32] */
    double* __restrict__ psum,           /* [nslices][32] */
    double* __restrict__ psq,            /* [nslices][32] */
    int32_t nctas)
{
    const int32_t g    = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * 8;
    double ds = 0.0, dq = 0.0;
    for (int64_t cta = static_cast<int64_t>(blockIdx.x) * 8 + warp; cta < nctas; cta += stride) {
        ds += static_cast<double>(cta_sum[cta * 32 + g]);
        dq += static_cast<double>(cta_sq[cta * 32 + g]);
    }
    __shared__ double sh_s[8][32], sh_q[8][32];
    sh_s[warp][g] = ds;
    sh_q[warp][g] = dq;
    __syncthreads();
    if (warp == 0) {
        double ts = 0.0, tq = 0.0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {   /* fixed ascending order -> deterministic */
            ts += sh_s[w][g];
            tq += sh_q[w][g];
        }
        psum[static_cast<int64_t>(blockIdx.x) * kNumGroups + g] = ts;
        psq[static_cast<int64_t>(blockIdx.x) * kNumGroups + g]  = tq;
    }
}

/* Fallback: strided per-(group,slice) kernel for any C / unaligned pointers. */
__global__ void vae_gn32_stats_kernel(
    const __nv_bfloat16* __restrict__ x,
    double* __restrict__ psum, /* [nslices][32] */
    double* __restrict__ psq,  /* [nslices][32] */
    int32_t npix, int32_t C)
{
    const int32_t g      = static_cast<int32_t>(blockIdx.y);
    const int32_t slice  = static_cast<int32_t>(blockIdx.x);
    const int32_t nslices = static_cast<int32_t>(gridDim.x);
    const int32_t cpg = C >> 5;          /* channels per group in {4,8,16} */
    const int32_t c0  = g * cpg;
    const int64_t stride = static_cast<int64_t>(nslices) * blockDim.x;

    double acc_s = 0.0, acc_q = 0.0;
    /* GeForce sm_86/sm_120 run per-pixel double FMA at 1/64 throughput: accumulate each pixel in
     * float and flush to double once per 32 pixels (fixed order -> deterministic, no cancellation). */
    float ps = 0.f, pq = 0.f;
    int32_t fcnt = 0;
    for (int64_t p = static_cast<int64_t>(slice) * blockDim.x + threadIdx.x; p < npix; p += stride) {
        const __nv_bfloat16* row = x + p * static_cast<int64_t>(C) + c0;
        if ((cpg & 7) == 0 && cpg >= 8 &&
            ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u)) {
            const uint4* r4 = reinterpret_cast<const uint4*>(row);
            const int nv = cpg >> 3;     /* 1 or 2 uint4 per pixel */
            #pragma unroll 2
            for (int v = 0; v < nv; ++v) {
                uint4 u = r4[v];
                const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&u);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float vd = __bfloat162float(b[j]);
                    ps += vd; pq += vd * vd;
                }
            }
        } else if (cpg == 4 && ((reinterpret_cast<uintptr_t>(row) & 7u) == 0u)) {
            /* uint2 branch: C == 128 (cpg == 4), the biggest 1024^2 feature maps (8-B aligned). */
            const uint2* r2 = reinterpret_cast<const uint2*>(row);
            uint2 u = r2[0];
            const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float vd = __bfloat162float(b[j]);
                ps += vd; pq += vd * vd;
            }
        } else {
            #pragma unroll
            for (int lc = 0; lc < 16; ++lc) {
                if (lc >= cpg) break;
                float vd = __bfloat162float(row[lc]);
                ps += vd; pq += vd * vd;
            }
        }
        if (++fcnt == 32) { acc_s += (double)ps; acc_q += (double)pq; ps = pq = 0.f; fcnt = 0; }
    }
    acc_s += (double)ps; acc_q += (double)pq;
    /* Deterministic block reduction (fixed lane/warp order). */
    acc_s = warp_sum_f64(acc_s);
    acc_q = warp_sum_f64(acc_q);
    __shared__ double sh_s[8], sh_q[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) { sh_s[warp] = acc_s; sh_q[warp] = acc_q; }
    __syncthreads();
    if (warp == 0) {
        int nw = (blockDim.x + 31) >> 5;
        double bs = (lane < nw) ? sh_s[lane] : 0.0;
        double bq = (lane < nw) ? sh_q[lane] : 0.0;
        bs = warp_sum_f64(bs);
        bq = warp_sum_f64(bq);
        if (lane == 0) {
            psum[slice * kNumGroups + g] = bs;
            psq[slice * kNumGroups + g]  = bq;
        }
    }
}

/* Stage-2: fixed-order reduce over slices -> per-group sum & summed-squared-deviation (SSD).
 * SSD = sumsq - sum*sum/n (>=0 clamp kills catastrophic cancellation) so the existing affine
 * kernel (lv = var_in * inv_n) yields E[x^2]-E[x]^2 exactly. ZERO atomicAdd -> 100% bit-exact. */
__global__ void vae_gn32_reduce_kernel(
    const double* __restrict__ psum,
    const double* __restrict__ psq,
    float* __restrict__ sum_out, /* [32] */
    float* __restrict__ var_out, /* [32] */
    int32_t nslices, int32_t npix, int32_t C)
{
    const int32_t g = static_cast<int32_t>(blockIdx.x);   /* 1 warp per group */
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    if (g >= kNumGroups || lane >= 32) return;
    const double n = static_cast<double>(npix) * (C >> 5);
    double s = 0.0, q = 0.0;
    for (int32_t sl = lane; sl < nslices; sl += 32) {   /* fixed ascending order per lane -> deterministic */
        s += psum[sl * kNumGroups + g];
        q += psq[sl * kNumGroups + g];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {            /* fixed-order warp tree reduction */
        s += __shfl_down_sync(0xffffffffu, s, off);
        q += __shfl_down_sync(0xffffffffu, q, off);
    }
    if (lane == 0) {
        double ssd = q - (s * s) / n;
        if (ssd < 0.0) ssd = 0.0;
        sum_out[g] = static_cast<float>(s);
        var_out[g] = static_cast<float>(ssd);
    }
}

/* Finalize per-group stats (supports mode: 0=off, 1=record, 2=apply blend) & build per-channel affine. */
__global__ void vae_gn32_affine_kernel(
    const float* __restrict__ sum_in,
    const float* __restrict__ var_in,
    float* __restrict__ global_mean, /* [32] or nullptr */
    float* __restrict__ global_var,  /* [32] or nullptr */
    const float* __restrict__ gn_w,  /* [C] */
    const float* __restrict__ gn_b,  /* [C] */
    float* __restrict__ eff_scale,   /* [C] */
    float* __restrict__ eff_bias,    /* [C] */
    int32_t npix, int32_t C,
    int32_t mode, float alpha)
{
    int32_t c = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= C) return;
    int32_t cpg = C >> 5;
    int32_t g = c / cpg;
    float inv_n = 1.0f / static_cast<float>(static_cast<int64_t>(npix) * cpg);
    float lm = sum_in[g] * inv_n;
    float lv = var_in[g] * inv_n;
    float m = lm, v = lv;
    if (mode == 1 && global_mean && global_var) {
        if (c == g * cpg) {
            global_mean[g] = lm;
            global_var[g] = lv;
        }
    } else if (mode == 2 && global_mean && global_var) {
        m = alpha * global_mean[g] + (1.0f - alpha) * lm;
        v = alpha * global_var[g] + (1.0f - alpha) * lv;
    }
    float rstd = rsqrtf(fmaxf(v, 0.0f) + kGnEps);
    float s = rstd * gn_w[c];
    eff_scale[c] = s;
    eff_bias[c] = gn_b[c] - m * s;
}

/* Apply precomputed GroupNorm affine (+ optional SiLU) on rows [row_start .. row_start+nrows) of NHWC [H,W,C].
 * Rounds GroupNorm output through BF16 before SiLU to match PyTorch tiled_vae_flux2 1:1. */
__global__ void vae_apply_gn_rows_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ eff_scale,
    const float* __restrict__ eff_bias,
    __nv_bfloat16* __restrict__ dst,
    int32_t W, int32_t C, int32_t row_start, int32_t nrows, int32_t do_silu)
{
    int64_t total = static_cast<int64_t>(nrows) * W * C;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const __nv_bfloat16* x_base = x + static_cast<int64_t>(row_start) * W * C;
    for (int64_t i = idx; i < total; i += stride) {
        int32_t c = static_cast<int32_t>(i % C);
        float v = __bfloat162float(x_base[i]) * eff_scale[c] + eff_bias[c];
        __nv_bfloat16 vb = __float2bfloat16(v);
        if (do_silu) {
            float vf = __bfloat162float(vb);
            dst[i] = __float2bfloat16(silu_f32(vf));
        } else {
            dst[i] = vb;
        }
    }
}

/* Vectorized uint4 (8xBF16) GroupNorm affine apply for power-of-two C (bitmask c = i & (C-1)).
 * Requires 16-B aligned x/dst and C % 8 == 0 (always true here: C in {128,256,512}). */
template <bool FastSilu = false>
__global__ void vae_apply_gn_rows_u4_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ eff_scale,
    const float* __restrict__ eff_bias,
    __nv_bfloat16* __restrict__ dst,
    int32_t W, int32_t C, int32_t row_start, int32_t nrows, int32_t do_silu)
{
    const int32_t cv = C >> 3;                   /* uint4 vectors per pixel (power of two: host-guarded) */
    const int32_t vmask = cv - 1;                /* bitmask index (cv & (cv-1)) == 0 && cv > 0 */
    int64_t total = static_cast<int64_t>(nrows) * W * cv;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const uint4* x4 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(row_start) * W * C);
    uint4* d4 = reinterpret_cast<uint4*>(dst); /* dst is a 0-based [slab_h,W,C] slab (no row_start offset) */
    for (int64_t i = idx; i < total; i += stride) {
        int32_t vc = static_cast<int32_t>(i & vmask);   /* bitmask (cv power of two) */
        int32_t c0 = vc << 3;                    /* first channel of this uint4 (no wrap: C%8==0) */
        uint4 u = x4[i];
        float4 s0 = *reinterpret_cast<const float4*>(eff_scale + c0);
        float4 s1 = *reinterpret_cast<const float4*>(eff_scale + c0 + 4);
        float4 b0 = *reinterpret_cast<const float4*>(eff_bias + c0);
        float4 b1 = *reinterpret_cast<const float4*>(eff_bias + c0 + 4);
        auto proc_pair = [&](uint32_t uw, float sx, float sy, float bx, float by) -> uint32_t {
            __nv_bfloat162 h;
            memcpy(&h, &uw, 4);
            float2 f = __bfloat1622float2(h);
            __nv_bfloat16 vbx = __float2bfloat16(f.x * sx + bx);
            __nv_bfloat16 vby = __float2bfloat16(f.y * sy + by);
            if (do_silu) {
                float fx = __bfloat162float(vbx);
                float fy = __bfloat162float(vby);
                if constexpr (FastSilu) {
                    fx = silu_fast_f32(fx);
                    fy = silu_fast_f32(fy);
                } else {
                    fx = silu_f32(fx);
                    fy = silu_f32(fy);
                }
                vbx = __float2bfloat16(fx);
                vby = __float2bfloat16(fy);
            }
            __nv_bfloat162 oh = make_bfloat162(vbx, vby);
            uint32_t ow;
            memcpy(&ow, &oh, 4);
            return ow;
        };
        d4[i] = make_uint4(
            proc_pair(u.x, s0.x, s0.y, b0.x, b0.y),
            proc_pair(u.y, s0.z, s0.w, b0.z, b0.w),
            proc_pair(u.z, s1.x, s1.y, b1.x, b1.y),
            proc_pair(u.w, s1.z, s1.w, b1.z, b1.w));
    }
}

/* Vectorized uint4 (8 BF16) im2col 3x3 (pad=1, stride=1) from NHWC slab [slab_h, W, C]
 * covering source rows [slab_y0 .. slab_y0 + slab_h) into col [out_h, W, 9*C].
 * Requires C divisible by 8 and 16-B aligned pointers (always true: C in {32,128,256,512}). */
__global__ void vae_im2col_3x3_slab_kernel(
    const __nv_bfloat16* __restrict__ slab,
    __nv_bfloat16* __restrict__ col,
    int32_t H_full, int32_t W, int32_t C,
    int32_t y0, int32_t out_h, int32_t slab_y0)
{
    int32_t cv = C >> 3; /* number of uint4 (8 BF16) vectors per pixel */
    int64_t row_vecs = static_cast<int64_t>(9) * cv;
    int64_t total = static_cast<int64_t>(out_h) * W * row_vecs;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const uint4* s4 = reinterpret_cast<const uint4*>(slab);
    uint4* d4 = reinterpret_cast<uint4*>(col);
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    for (int64_t i = idx; i < total; i += stride) {
        int32_t vc = static_cast<int32_t>(i % row_vecs);
        int64_t pix = i / row_vecs;
        int32_t ox = static_cast<int32_t>(pix % W);
        int32_t dy = static_cast<int32_t>(pix / W);
        int32_t k = vc / cv;
        int32_t c_idx = vc - k * cv;
        int32_t kh = k / 3;
        int32_t kw = k - kh * 3;
        int32_t sy = (y0 + dy) + kh - 1;
        int32_t sx = ox + kw - 1;
        if (sy < 0 || sy >= H_full || sx < 0 || sx >= W) {
            d4[i] = zero4;
        } else {
            int32_t ls = sy - slab_y0;
            d4[i] = s4[(static_cast<int64_t>(ls) * W + sx) * cv + c_idx];
        }
    }
}

/* Fused 2x nearest-neighbor upsample + 3x3 pad=1 im2col directly from NHWC [Hin, Win, C]
 * into col [out_h, 2*Win, 9*C] (eliminates 512 MiB full-res upsample intermediate buffer!). */
__global__ void vae_im2col_3x3_upsample2x_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ col,
    int32_t Hin, int32_t Win, int32_t C,
    int32_t y0, int32_t out_h)
{
    int32_t Hout = Hin << 1;
    int32_t Wout = Win << 1;
    int32_t cv = C >> 3;
    int64_t row_vecs = static_cast<int64_t>(9) * cv;
    int64_t total = static_cast<int64_t>(out_h) * Wout * row_vecs;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint4* d4 = reinterpret_cast<uint4*>(col);
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    for (int64_t i = idx; i < total; i += stride) {
        int32_t vc = static_cast<int32_t>(i % row_vecs);
        int64_t pix = i / row_vecs;
        int32_t ox = static_cast<int32_t>(pix % Wout);
        int32_t dy = static_cast<int32_t>(pix / Wout);
        int32_t k = vc / cv;
        int32_t c_idx = vc - k * cv;
        int32_t kh = k / 3;
        int32_t kw = k - kh * 3;
        int32_t uy = (y0 + dy) + kh - 1;
        int32_t ux = ox + kw - 1;
        if (uy < 0 || uy >= Hout || ux < 0 || ux >= Wout) {
            d4[i] = zero4;
        } else {
            d4[i] = s4[(static_cast<int64_t>(uy >> 1) * Win + (ux >> 1)) * cv + c_idx];
        }
    }
}

/* Div/mod-free structured-grid im2col 3x3 (J-2b): blockIdx.z = output row dy, blockIdx.y*blockDim.x+threadIdx.x
 * = linear (ox, c_idx) within the row (t = ox<<cvsh | c_idx, cv power of two -> shift/mask only). kh/kw come from
 * an unrolled k=0..8 loop so every index is a constant-folded shift/add. Host guards gridDim.y/z <= 65535 and
 * falls back to the grid-stride kernels above otherwise. int64 address math keeps 4096^2 overflow-free. */
__global__ void vae_im2col_3x3_slab_struct_kernel(
    const __nv_bfloat16* __restrict__ slab,
    __nv_bfloat16* __restrict__ col,
    int32_t H_full, int32_t W, int32_t C,
    int32_t y0, int32_t out_h, int32_t slab_y0, int32_t cvsh)
{
    const int32_t cv = C >> 3;
    const int32_t vmask = cv - 1;               /* cv power of two (host-guarded) */
    const int64_t dy = blockIdx.z;              /* output row */
    if (dy >= out_h) return;
    const int32_t t = blockIdx.y * blockDim.x + threadIdx.x;   /* (ox, c_idx) within row */
    if (t >= W * cv) return;
    const int32_t ox = t >> cvsh;
    const int32_t c_idx = t & vmask;
    const uint4* s4 = reinterpret_cast<const uint4*>(slab);
    uint4* d4 = reinterpret_cast<uint4*>(col);
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    const int64_t row_base = dy * static_cast<int64_t>(W) * (9 * cv);
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        const int32_t kh = k / 3;               /* k unrolled -> constant-folded */
        const int32_t kw = k - kh * 3;
        const int32_t sy = (y0 + static_cast<int32_t>(dy)) + kh - 1;
        const int32_t sx = ox + kw - 1;
        const int64_t d_idx = row_base + static_cast<int64_t>(ox) * (9 * cv) + k * cv + c_idx;
        if (sy < 0 || sy >= H_full || sx < 0 || sx >= W) {
            d4[d_idx] = zero4;
        } else {
            const int32_t ls = sy - slab_y0;
            d4[d_idx] = s4[(static_cast<int64_t>(ls) * W + sx) * cv + c_idx];
        }
    }
}

/* Div/mod-free structured-grid fused 2x-upsample + 3x3 im2col (J-2b), same layout as the slab struct kernel. */
__global__ void vae_im2col_3x3_upsample2x_struct_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ col,
    int32_t Hin, int32_t Win, int32_t C,
    int32_t y0, int32_t out_h, int32_t cvsh)
{
    const int32_t Hout = Hin << 1;
    const int32_t Wout = Win << 1;
    const int32_t cv = C >> 3;
    const int32_t vmask = cv - 1;
    const int64_t dy = blockIdx.z;
    if (dy >= out_h) return;
    const int32_t t = blockIdx.y * blockDim.x + threadIdx.x;
    if (t >= Wout * cv) return;
    const int32_t ox = t >> cvsh;
    const int32_t c_idx = t & vmask;
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint4* d4 = reinterpret_cast<uint4*>(col);
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    const int64_t row_base = dy * static_cast<int64_t>(Wout) * (9 * cv);
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        const int32_t kh = k / 3;
        const int32_t kw = k - kh * 3;
        const int32_t uy = (y0 + static_cast<int32_t>(dy)) + kh - 1;
        const int32_t ux = ox + kw - 1;
        const int64_t d_idx = row_base + static_cast<int64_t>(ox) * (9 * cv) + k * cv + c_idx;
        if (uy < 0 || uy >= Hout || ux < 0 || ux >= Wout) {
            d4[d_idx] = zero4;
        } else {
            d4[d_idx] = s4[(static_cast<int64_t>(uy >> 1) * Win + (ux >> 1)) * cv + c_idx];
        }
    }
}

/* ---- Winograd F(2x2, 3x3) kernels (Lavin & Gray 2016), K-2b low-register rewrite ----
 * Each thread owns 2 BF16 lanes (__nv_bfloat162 = uint32_t) -> REG <= 64, STACK:0 LOCAL:0 on sm_80/86/120.
 * Structured zero-div grid when cvv = C>>1 is a power-of-two <= 256 (all FLUX.2 VAE layers);
 * clean grid-stride fallback (cvsh < 0) keeps arbitrary valid (C >= 128, C % 8 == 0) correct. */

static __device__ __forceinline__ float2 ld_bf16x2_f2(const __nv_bfloat16* p) {
    uint32_t u = *reinterpret_cast<const uint32_t*>(p);
    __nv_bfloat162_raw hr{static_cast<unsigned short>(u & 0xFFFFu), static_cast<unsigned short>(u >> 16)}; __nv_bfloat162 h(hr);
    return __bfloat1622float2(h);
}
static __device__ __forceinline__ void st_f2_bf16x2(__nv_bfloat16* p, float2 f) {
    __nv_bfloat162 h = __float22bfloat162_rn(f);
    uint32_t u; memcpy(&u, &h, 4);
    *reinterpret_cast<uint32_t*>(p) = u;
}

/* K-16b: 4-lane BF16 vector load/store (uint2 -> LDG.E.64/STG.E.64). Identical per-lane
 * __float22bfloat162_rn rounding as the bf16x2 path -> guaranteed 0-ULP bit-exact. */
static __device__ __forceinline__ float4 ld_bf16x4_f4(const __nv_bfloat16* p) {
    uint2 u = *reinterpret_cast<const uint2*>(p);
    __nv_bfloat162_raw hr0{static_cast<unsigned short>(u.x & 0xFFFFu), static_cast<unsigned short>(u.x >> 16)};
    __nv_bfloat162_raw hr1{static_cast<unsigned short>(u.y & 0xFFFFu), static_cast<unsigned short>(u.y >> 16)};
    __nv_bfloat162 h0(hr0), h1(hr1);
    float2 f0 = __bfloat1622float2(h0), f1 = __bfloat1622float2(h1);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}
static __device__ __forceinline__ void st_f4_bf16x4(__nv_bfloat16* p, float4 f) {
    __nv_bfloat162 h0 = __float22bfloat162_rn(make_float2(f.x, f.y));
    __nv_bfloat162 h1 = __float22bfloat162_rn(make_float2(f.z, f.w));
    uint2 u;
    memcpy(&u.x, &h0, 4); memcpy(&u.y, &h1, 4);
    *reinterpret_cast<uint2*>(p) = u;
}

/* K-17a: FP16 vector load/store helpers (uint2 -> LDG.E.64/STG.E.64). Exact power-of-2 exponent
 * scaling keeps Winograd intermediates inside FP16 range: U,V scaled by kWinoScale=0.25 at store,
 * M unscaled by kWinoUnscale=16.0 at load (0.25*0.25*16 == 1.0, zero rounding error on the scale). */
constexpr float kWinoScale   = 0.25f;
constexpr float kWinoUnscale = 16.0f;

static __device__ __forceinline__ float2 ld_f16x2_f2(const __half* p) {
    uint32_t u = *reinterpret_cast<const uint32_t*>(p);
    __half2_raw hr{static_cast<unsigned short>(u & 0xFFFFu), static_cast<unsigned short>(u >> 16)}; __half2 h(hr);
    return __half22float2(h);
}
static __device__ __forceinline__ void st_f2_f16x2(__half* p, float2 f) {
    /* Clamp to +/-65504 before RN conversion so inf never reaches the TC GEMM. */
    f.x = fminf(fmaxf(f.x, -65504.0f), 65504.0f);
    f.y = fminf(fmaxf(f.y, -65504.0f), 65504.0f);
    __half2 h = __float22half2_rn(f);
    uint32_t u; memcpy(&u, &h, 4);
    *reinterpret_cast<uint32_t*>(p) = u;
}
static __device__ __forceinline__ float4 ld_f16x4_f4(const __half* p) {
    uint2 u = *reinterpret_cast<const uint2*>(p);   /* single LDG.E.64 */
    const __half* h0 = reinterpret_cast<const __half*>(&u.x);
    const __half* h1 = reinterpret_cast<const __half*>(&u.y);
    float2 f0 = ld_f16x2_f2(h0), f1 = ld_f16x2_f2(h1);   /* 2x __half22float2 */
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}
static __device__ __forceinline__ void st_f4_f16x4(__half* p, float4 f) {
    f.x = fminf(fmaxf(f.x, -65504.0f), 65504.0f);
    f.y = fminf(fmaxf(f.y, -65504.0f), 65504.0f);
    f.z = fminf(fmaxf(f.z, -65504.0f), 65504.0f);
    f.w = fminf(fmaxf(f.w, -65504.0f), 65504.0f);
    __half2 h0 = __float22half2_rn(make_float2(f.x, f.y));
    __half2 h1 = __float22half2_rn(make_float2(f.z, f.w));
    uint2 u;
    memcpy(&u.x, &h0, 4); memcpy(&u.y, &h1, 4);
    *reinterpret_cast<uint2*>(p) = u;
}

/* Filter transform U = G g G^T (3x3 -> 4x4) from OHWI BF16 [Cout_pad, 9*Cin] into [16, Cout, Cin] BF16.
 * Body: one (co, ci2-pair) lane; holds only float2 t[3][4] (24 floats). FP32 math, BF16 store. */
__device__ __forceinline__ void wino23_filter_body(
    const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ U,
    int32_t Cout, int32_t Cin, int32_t co, int32_t ci2)
{
    float2 t[3][4];
    #pragma unroll
    for (int kh = 0; kh < 3; ++kh) {
        const float2 a = ld_bf16x2_f2(w + (static_cast<int64_t>(co) * 9 + kh * 3 + 0) * Cin + ci2 * 2);
        const float2 b = ld_bf16x2_f2(w + (static_cast<int64_t>(co) * 9 + kh * 3 + 1) * Cin + ci2 * 2);
        const float2 c = ld_bf16x2_f2(w + (static_cast<int64_t>(co) * 9 + kh * 3 + 2) * Cin + ci2 * 2);
        t[kh][0] = a;
        t[kh][1] = make_float2(0.5f * (a.x + b.x + c.x), 0.5f * (a.y + b.y + c.y));
        t[kh][2] = make_float2(0.5f * (a.x - b.x + c.x), 0.5f * (a.y - b.y + c.y));
        t[kh][3] = c;
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float2 v0 = t[0][c], v1 = t[1][c], v2 = t[2][c];
            float2 res;
            if (r == 0)      res = v0;
            else if (r == 1) res = make_float2(0.5f * (v0.x + v1.x + v2.x), 0.5f * (v0.y + v1.y + v2.y));
            else if (r == 2) res = make_float2(0.5f * (v0.x - v1.x + v2.x), 0.5f * (v0.y - v1.y + v2.y));
            else             res = v2;
            st_f2_bf16x2(U + (static_cast<int64_t>(r * 4 + c) * Cout + co) * Cin + ci2 * 2, res);
        }
    }
}

__global__ void vae_wino23_filter_kernel(
    const __nv_bfloat16* __restrict__ w,   /* [Cout, 9*Cin] row-major OHWI */
    __nv_bfloat16* __restrict__ U,         /* [16, Cout, Cin] row-major */
    int32_t Cout, int32_t Cin, int32_t cvsh)
{
    const int32_t cvv = Cin >> 1;
    if (cvsh >= 0) {
        const int32_t rpb = 256 >> cvsh;                       /* co rows per block */
        const int32_t co = blockIdx.x * rpb + (threadIdx.x >> cvsh);
        if (co >= Cout) return;
        wino23_filter_body(w, U, Cout, Cin, co, threadIdx.x & (cvv - 1));
    } else {
        const int64_t total = static_cast<int64_t>(Cout) * cvv;
        for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             i < total; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
            const int32_t co = static_cast<int32_t>(i / cvv);
            wino23_filter_body(w, U, Cout, Cin, co, static_cast<int32_t>(i - static_cast<int64_t>(co) * cvv));
        }
    }
}

/* Input transform V = B^T d B (4x4 -> 4x4) from GN+SiLU slab [slab_h, W, Cin] into [16, P, Cin] BF16.
 * Tile (lty,tx) covers output [2*lty..2*lty+1, 2*tx..2*tx+1]; OOB reads exact 0.0f (zero-pad AFTER GN+SiLU).
 * Body: one (tile, ci2-pair) lane; row-streamed float2 t[4][4] (32 floats), no d[4][4] array. */
__device__ __forceinline__ void wino23_input_body(
    const __nv_bfloat16* __restrict__ slab, __nv_bfloat16* __restrict__ V,
    int32_t H, int32_t W, int32_t Cin, int32_t tw, int32_t th_t,
    int32_t lty, int32_t tx, int32_t ci2, int32_t ty0, int32_t slab_y0)
{
    const int32_t p = lty * tw + tx;
    const int32_t P = th_t * tw;
    float2 t[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int32_t y = 2 * (ty0 + lty) - 1 + r;
        const bool yok = (y >= 0 && y < H);
        const int64_t rowoff = yok ? static_cast<int64_t>(y - slab_y0) * W : 0;
        float2 d[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int32_t x = 2 * tx - 1 + c;
            if (yok && x >= 0 && x < W) {
                d[c] = ld_bf16x2_f2(slab + (rowoff + x) * Cin + ci2 * 2);
            } else {
                d[c] = make_float2(0.0f, 0.0f);
            }
        }
        const float2 d0 = d[0], d1 = d[1], d2 = d[2], d3 = d[3];
        t[r][0] = make_float2(d0.x - d2.x, d0.y - d2.y);
        t[r][1] = make_float2(d1.x + d2.x, d1.y + d2.y);
        t[r][2] = make_float2(d2.x - d1.x, d2.y - d1.y);
        t[r][3] = make_float2(d1.x - d3.x, d1.y - d3.y);
    }
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float2 v0 = t[0][c], v1 = t[1][c], v2 = t[2][c], v3 = t[3][c];
        st_f2_bf16x2(V + (static_cast<int64_t>(0 * 4 + c) * P + p) * Cin + ci2 * 2,
                     make_float2(v0.x - v2.x, v0.y - v2.y));
        st_f2_bf16x2(V + (static_cast<int64_t>(1 * 4 + c) * P + p) * Cin + ci2 * 2,
                     make_float2(v1.x + v2.x, v1.y + v2.y));
        st_f2_bf16x2(V + (static_cast<int64_t>(2 * 4 + c) * P + p) * Cin + ci2 * 2,
                     make_float2(v2.x - v1.x, v2.y - v1.y));
        st_f2_bf16x2(V + (static_cast<int64_t>(3 * 4 + c) * P + p) * Cin + ci2 * 2,
                     make_float2(v1.x - v3.x, v1.y - v3.y));
    }
}

__global__ void vae_wino23_input_kernel(
    const __nv_bfloat16* __restrict__ slab,   /* 0-based [slab_h, W, Cin], starts at row slab_y0 */
    __nv_bfloat16* __restrict__ V,            /* [16, P, Cin] row-major, P = th_t*tw */
    int32_t H, int32_t W, int32_t Cin, int32_t tw, int32_t th_t, int32_t ty0, int32_t slab_y0, int32_t cvsh)
{
    const int32_t cvv = Cin >> 1;
    if (cvsh >= 0) {
        const int32_t tpb = 256 >> cvsh;                       /* tiles per block */
        const int32_t tx = blockIdx.x * tpb + (threadIdx.x >> cvsh);
        if (tx >= tw) return;
        wino23_input_body(slab, V, H, W, Cin, tw, th_t, blockIdx.y, tx,
                          threadIdx.x & (cvv - 1), ty0, slab_y0);
    } else {
        const int64_t total = static_cast<int64_t>(th_t) * tw * cvv;
        for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             i < total; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
            const int32_t p = static_cast<int32_t>(i / cvv);
            const int32_t lty = p / tw;
            wino23_input_body(slab, V, H, W, Cin, tw, th_t, lty, p - lty * tw,
                              static_cast<int32_t>(i - static_cast<int64_t>(p) * cvv), ty0, slab_y0);
        }
    }
}

/* Output inverse transform Y = A^T m A (4x4 -> 2x2) + F32 bias + optional BF16 residual -> NHWC [H, W, Cout].
 * Body: one (tile, co2-pair) lane; row-streamed float2 t[4][2] (16 floats), no m[4][4] array. */
__device__ __forceinline__ void wino23_output_body(
    const __nv_bfloat16* __restrict__ M,      /* [16, P, Cout] row-major */
    const float* __restrict__ bias,           /* [Cout] F32 */
    const __nv_bfloat16* __restrict__ residual, /* [H, W, Cout] or nullptr */
    __nv_bfloat16* __restrict__ out,          /* [H, W, Cout] */
    int32_t H, int32_t W, int32_t Cout, int32_t tw, int32_t th_t,
    int32_t lty, int32_t tx, int32_t co2, int32_t ty0)
{
    const int32_t p = lty * tw + tx;
    const int32_t P = th_t * tw;
    float2 t[4][2];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float2 m[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            m[c] = ld_bf16x2_f2(M + (static_cast<int64_t>(r * 4 + c) * P + p) * Cout + co2 * 2);
        }
        t[r][0] = make_float2(m[0].x + m[1].x + m[2].x, m[0].y + m[1].y + m[2].y);
        t[r][1] = make_float2(m[1].x - m[2].x - m[3].x, m[1].y - m[2].y - m[3].y);
    }
    const float b0 = bias[co2 * 2], b1 = bias[co2 * 2 + 1];
    #pragma unroll
    for (int dy = 0; dy < 2; ++dy) {
        #pragma unroll
        for (int dx = 0; dx < 2; ++dx) {
            const int32_t oy = 2 * (ty0 + lty) + dy;
            const int32_t ox = 2 * tx + dx;
            const int64_t base = (static_cast<int64_t>(oy) * W + ox) * Cout + static_cast<int64_t>(co2) * 2;
            float2 res;
            if (dy == 0) res = make_float2(t[0][dx].x + t[1][dx].x + t[2][dx].x,
                                           t[0][dx].y + t[1][dx].y + t[2][dx].y);
            else         res = make_float2(t[1][dx].x - t[2][dx].x - t[3][dx].x,
                                           t[1][dx].y - t[2][dx].y - t[3][dx].y);
            res.x += b0; res.y += b1;
            if (residual) {
                const float2 rv = ld_bf16x2_f2(residual + base);
                res.x += rv.x; res.y += rv.y;
            }
            st_f2_bf16x2(out + base, res);
        }
    }
}

__global__ void vae_wino23_output_kernel(
    const __nv_bfloat16* __restrict__ M,      /* [16, P, Cout] row-major */
    const float* __restrict__ bias,           /* [Cout] F32 */
    const __nv_bfloat16* __restrict__ residual, /* [H, W, Cout] or nullptr */
    __nv_bfloat16* __restrict__ out,          /* [H, W, Cout] */
    int32_t H, int32_t W, int32_t Cout, int32_t tw, int32_t th_t, int32_t ty0, int32_t cvsh)
{
    const int32_t cvv = Cout >> 1;
    if (cvsh >= 0) {
        const int32_t tpb = 256 >> cvsh;                       /* tiles per block */
        const int32_t tx = blockIdx.x * tpb + (threadIdx.x >> cvsh);
        if (tx >= tw) return;
        wino23_output_body(M, bias, residual, out, H, W, Cout, tw, th_t,
                           blockIdx.y, tx, threadIdx.x & (cvv - 1), ty0);
    } else {
        const int64_t total = static_cast<int64_t>(th_t) * tw * cvv;
        for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             i < total; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
            const int32_t p = static_cast<int32_t>(i / cvv);
            const int32_t lty = p / tw;
            wino23_output_body(M, bias, residual, out, H, W, Cout, tw, th_t,
                               lty, p - lty * tw, static_cast<int32_t>(i - static_cast<int64_t>(p) * cvv), ty0);
        }
    }
}

/* ---- K-6: Sparse Winograd F(2x2,3x3) for 2x nearest upsample (9 batches!) ----
 * In 2x nearest upsample every 2x2 output tile sees a 4x4 input patch with row1==row2 and col1==col2,
 * so Winograd batches 2 (d2-d1) vanish -> only 9 of 16 batches survive. Absorbing the factor 2 into G's
 * middle row gives exact {-1,0,+1} integer-only matrices (tiny BF16 dynamic range, 4.0x fewer FLOPs). */

/* Filter transform U = G_u g G_u^T (3x3 -> 3x3, batch=9) from OHWI BF16 [Cout_pad, 9*Cin] into [9, Cout, Cin]. */
__device__ __forceinline__ void wino23_up_filter_body(
    const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ U,
    int32_t Cout, int32_t Cin, int32_t co, int32_t ci2)
{
    float2 t[3][3];
    #pragma unroll
    for (int kh = 0; kh < 3; ++kh) {
        const float2 a = ld_bf16x2_f2(w + (static_cast<int64_t>(co) * 9 + kh * 3 + 0) * Cin + ci2 * 2);
        const float2 b = ld_bf16x2_f2(w + (static_cast<int64_t>(co) * 9 + kh * 3 + 1) * Cin + ci2 * 2);
        const float2 c = ld_bf16x2_f2(w + (static_cast<int64_t>(co) * 9 + kh * 3 + 2) * Cin + ci2 * 2);
        t[kh][0] = a;
        t[kh][1] = make_float2(a.x + b.x + c.x, a.y + b.y + c.y);
        t[kh][2] = c;
    }
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            const float2 v0 = t[0][c], v1 = t[1][c], v2 = t[2][c];
            float2 res;
            if (r == 0)      res = v0;
            else if (r == 1) res = make_float2(v0.x + v1.x + v2.x, v0.y + v1.y + v2.y);
            else             res = v2;
            st_f2_bf16x2(U + (static_cast<int64_t>(r * 3 + c) * Cout + co) * Cin + ci2 * 2, res);
        }
    }
}

__global__ void vae_wino23_up_filter_kernel(
    const __nv_bfloat16* __restrict__ w,   /* [Cout, 9*Cin] row-major OHWI */
    __nv_bfloat16* __restrict__ U,         /* [9, Cout, Cin] row-major */
    int32_t Cout, int32_t Cin, int32_t cvsh)
{
    const int32_t cvv = Cin >> 1;
    if (cvsh >= 0) {
        const int32_t rpb = 256 >> cvsh;                       /* co rows per block */
        const int32_t co = blockIdx.x * rpb + (threadIdx.x >> cvsh);
        if (co >= Cout) return;
        wino23_up_filter_body(w, U, Cout, Cin, co, threadIdx.x & (cvv - 1));
    } else {
        const int64_t total = static_cast<int64_t>(Cout) * cvv;
        for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             i < total; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
            const int32_t co = static_cast<int32_t>(i / cvv);
            wino23_up_filter_body(w, U, Cout, Cin, co, static_cast<int32_t>(i - static_cast<int64_t>(co) * cvv));
        }
    }
}

/* Input transform V = B_u^T d B_u (3x3 source patch -> 3x3, batch=9) from src [Hin, Win, Cin].
 * Tile (lty,tx) covers output [2*lty..2*lty+1, 2*tx..2*tx+1]; OOB reads exact 0.0f (zero-pad AFTER upsample). */
__device__ __forceinline__ void wino23_up_input_body(
    const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ V,
    int32_t Hin, int32_t Win, int32_t Cin, int32_t tw, int32_t th_t,
    int32_t ty_base, int32_t lty, int32_t tx, int32_t ci2)
{
    const int32_t p = lty * tw + tx;
    const int32_t P = th_t * tw;
    const int32_t gy = ty_base + lty;
    float2 t[3][3];
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        const int32_t y = gy + r - 1;
        const bool yok = (y >= 0 && y < Hin);
        const int64_t rowoff = yok ? static_cast<int64_t>(y) * Win : 0;
        float2 d[3];
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            const int32_t x = tx + c - 1;
            if (yok && x >= 0 && x < Win) {
                d[c] = ld_bf16x2_f2(src + (rowoff + x) * Cin + ci2 * 2);
            } else {
                d[c] = make_float2(0.0f, 0.0f);
            }
        }
        t[r][0] = make_float2(d[0].x - d[1].x, d[0].y - d[1].y);
        t[r][1] = d[1];
        t[r][2] = make_float2(d[1].x - d[2].x, d[1].y - d[2].y);
    }
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        const float2 v0 = t[0][c], v1 = t[1][c], v2 = t[2][c];
        st_f2_bf16x2(V + (static_cast<int64_t>(0 * 3 + c) * P + p) * Cin + ci2 * 2,
                     make_float2(v0.x - v1.x, v0.y - v1.y));
        st_f2_bf16x2(V + (static_cast<int64_t>(1 * 3 + c) * P + p) * Cin + ci2 * 2, v1);
        st_f2_bf16x2(V + (static_cast<int64_t>(2 * 3 + c) * P + p) * Cin + ci2 * 2,
                     make_float2(v1.x - v2.x, v1.y - v2.y));
    }
}

__global__ void vae_wino23_up_input_kernel(
    const __nv_bfloat16* __restrict__ src,   /* 0-based [Hin, Win, Cin] */
    __nv_bfloat16* __restrict__ V,            /* [9, P, Cin] row-major, P = th_t*tw */
    int32_t Hin, int32_t Win, int32_t Cin, int32_t tw, int32_t th_t, int32_t ty_base, int32_t cvsh)
{
    const int32_t cvv = Cin >> 1;
    if (cvsh >= 0) {
        const int32_t tpb = 256 >> cvsh;                       /* tiles per block */
        const int32_t tx = blockIdx.x * tpb + (threadIdx.x >> cvsh);
        if (tx >= tw) return;
        wino23_up_input_body(src, V, Hin, Win, Cin, tw, th_t, ty_base, blockIdx.y, tx, threadIdx.x & (cvv - 1));
    } else {
        const int64_t total = static_cast<int64_t>(th_t) * tw * cvv;
        for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             i < total; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
            const int32_t p = static_cast<int32_t>(i / cvv);
            const int32_t lty = p / tw;
            wino23_up_input_body(src, V, Hin, Win, Cin, tw, th_t, ty_base, lty, p - lty * tw,
                                 static_cast<int32_t>(i - static_cast<int64_t>(p) * cvv));
        }
    }
}

/* Output inverse transform Y = A_u^T m A_u (3x3 -> 2x2) + F32 bias -> NHWC [Hout, Wout, Cout]. */
__device__ __forceinline__ void wino23_up_output_body(
    const __nv_bfloat16* __restrict__ M,      /* [9, P, Cout] row-major */
    const float* __restrict__ bias,           /* [Cout] F32 */
    __nv_bfloat16* __restrict__ out,          /* [Hout, Wout, Cout] */
    int32_t Wout, int32_t Cout, int32_t tw, int32_t th_t, int32_t ty_base,
    int32_t lty, int32_t tx, int32_t co2)
{
    const int32_t p = lty * tw + tx;
    const int32_t P = th_t * tw;
    float2 t[3][2];
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        float2 m[3];
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            m[c] = ld_bf16x2_f2(M + (static_cast<int64_t>(r * 3 + c) * P + p) * Cout + co2 * 2);
        }
        t[r][0] = make_float2(m[0].x + m[1].x, m[0].y + m[1].y);
        t[r][1] = make_float2(m[1].x - m[2].x, m[1].y - m[2].y);
    }
    const float b0 = bias[co2 * 2], b1 = bias[co2 * 2 + 1];
    #pragma unroll
    for (int dy = 0; dy < 2; ++dy) {
        #pragma unroll
        for (int dx = 0; dx < 2; ++dx) {
            const int32_t oy = 2 * (ty_base + lty) + dy;
            const int32_t ox = 2 * tx + dx;
            const int64_t base = (static_cast<int64_t>(oy) * Wout + ox) * Cout + static_cast<int64_t>(co2) * 2;
            float2 res;
            if (dy == 0) res = make_float2(t[0][dx].x + t[1][dx].x + b0, t[0][dx].y + t[1][dx].y + b1);
            else         res = make_float2(t[1][dx].x - t[2][dx].x + b0, t[1][dx].y - t[2][dx].y + b1);
            st_f2_bf16x2(out + base, res);
        }
    }
}

__global__ void vae_wino23_up_output_kernel(
    const __nv_bfloat16* __restrict__ M,      /* [9, P, Cout] row-major */
    const float* __restrict__ bias,           /* [Cout] F32 */
    __nv_bfloat16* __restrict__ out,          /* [Hout, Wout, Cout] */
    int32_t Wout, int32_t Cout, int32_t tw, int32_t th_t, int32_t ty_base, int32_t cvsh)
{
    const int32_t cvv = Cout >> 1;
    if (cvsh >= 0) {
        const int32_t tpb = 256 >> cvsh;                       /* tiles per block */
        const int32_t tx = blockIdx.x * tpb + (threadIdx.x >> cvsh);
        if (tx >= tw) return;
        wino23_up_output_body(M, bias, out, Wout, Cout, tw, th_t, ty_base, blockIdx.y, tx, threadIdx.x & (cvv - 1));
    } else {
        const int64_t total = static_cast<int64_t>(th_t) * tw * cvv;
        for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             i < total; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
            const int32_t p = static_cast<int32_t>(i / cvv);
            const int32_t lty = p / tw;
            wino23_up_output_body(M, bias, out, Wout, Cout, tw, th_t, ty_base, lty, p - lty * tw,
                                  static_cast<int32_t>(i - static_cast<int64_t>(p) * cvv));
        }
    }
}

/* ---- K-16b: uint2 (4x bf16, LDG.E.64/STG.E.64) vectorized Winograd kernels ----
 * Same exact FP32 arithmetic order as the bf16x2 bodies -> 0-ULP bit-exact.
 * Dispatched only when C%4==0, cvv4=C>>2 pow2<=256, grid dims <=65535, and all
 * BF16 pointers 8-byte aligned (+ bias 16-byte aligned for output kernels). */

__global__ void vae_wino23_input_u2_kernel(
    const __nv_bfloat16* __restrict__ slab,   /* 0-based [slab_h, W, Cin], starts at row slab_y0 */
    __nv_bfloat16* __restrict__ V,            /* [16, P, Cin] row-major, P = th_t*tw */
    int32_t H, int32_t W, int32_t Cin, int32_t tw, int32_t th_t, int32_t ty0, int32_t slab_y0, int32_t cvsh4)
{
    const int32_t cvv4 = Cin >> 2;
    const int32_t tpb = 256 >> cvsh4;                       /* tiles per block */
    const int32_t tx = blockIdx.x * tpb + (threadIdx.x >> cvsh4);
    if (tx >= tw) return;
    const int32_t ci4 = threadIdx.x & (cvv4 - 1);
    const int32_t lty = blockIdx.y;
    const int32_t p = lty * tw + tx;
    const int32_t P = th_t * tw;
    const int64_t p_stride = static_cast<int64_t>(P) * Cin;
    __nv_bfloat16* v_base = V + static_cast<int64_t>(p) * Cin + ci4 * 4;

    const int32_t y0 = 2 * (ty0 + lty) - 1;
    const int32_t x0 = 2 * tx - 1;
    const bool interior = (y0 >= 0 && y0 + 3 < H && x0 >= 0 && x0 + 3 < W);

    /* Load all 16 uint2 (4x bf16, LDG.E.64) pixels once into raw[4][4] (32 regs), then do the
     * exact B^T d B 2D transform: rows r=0..3 then cols c=0..3 on the lo bf16x2 half -> vlo[16],
     * then the same on the hi half reusing t[4][4], emitting STG.E.64 (vlo,vhi). 0-ULP bit-exact. */
    auto u32_to_f2 = [](uint32_t u) -> float2 {
        __nv_bfloat162_raw hr{static_cast<unsigned short>(u & 0xFFFFu), static_cast<unsigned short>(u >> 16)}; __nv_bfloat162 h(hr); return __bfloat1622float2(h);
    };
    auto f2_to_u32 = [](float2 f) -> uint32_t {
        __nv_bfloat162 h = __float22bfloat162_rn(f); uint32_t u; memcpy(&u, &h, 4); return u;
    };

    uint2 raw[4][4];
    if (interior) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const __nv_bfloat16* rp = slab + (static_cast<int64_t>(y0 + r - slab_y0) * W + x0) * Cin + ci4 * 4;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                raw[r][c] = *reinterpret_cast<const uint2*>(rp + static_cast<int64_t>(c) * Cin);
            }
        }
    } else {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int32_t y = y0 + r;
            const bool yok = (y >= 0 && y < H);
            const int64_t rowoff = yok ? static_cast<int64_t>(y - slab_y0) * W : 0;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int32_t x = x0 + c;
                raw[r][c] = (yok && x >= 0 && x < W)
                    ? *reinterpret_cast<const uint2*>(slab + (rowoff + x) * Cin + ci4 * 4)
                    : make_uint2(0u, 0u);
            }
        }
    }

    /* lo bf16x2 half: rows then cols -> vlo[16]. */
    float2 t[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float2 d0 = u32_to_f2(raw[r][0].x), d1 = u32_to_f2(raw[r][1].x),
                     d2 = u32_to_f2(raw[r][2].x), d3 = u32_to_f2(raw[r][3].x);
        t[r][0] = make_float2(d0.x - d2.x, d0.y - d2.y);
        t[r][1] = make_float2(d1.x + d2.x, d1.y + d2.y);
        t[r][2] = make_float2(d2.x - d1.x, d2.y - d1.y);
        t[r][3] = make_float2(d1.x - d3.x, d1.y - d3.y);
    }
    uint32_t vlo[16];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float2 v0 = t[0][c], v1 = t[1][c], v2 = t[2][c], v3 = t[3][c];
        vlo[0 * 4 + c] = f2_to_u32(make_float2(v0.x - v2.x, v0.y - v2.y));
        vlo[1 * 4 + c] = f2_to_u32(make_float2(v1.x + v2.x, v1.y + v2.y));
        vlo[2 * 4 + c] = f2_to_u32(make_float2(v2.x - v1.x, v2.y - v1.y));
        vlo[3 * 4 + c] = f2_to_u32(make_float2(v1.x - v3.x, v1.y - v3.y));
    }

    /* hi bf16x2 half reusing t[4][4], emit STG.E.64 combining vlo + vhi. */
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float2 d0 = u32_to_f2(raw[r][0].y), d1 = u32_to_f2(raw[r][1].y),
                     d2 = u32_to_f2(raw[r][2].y), d3 = u32_to_f2(raw[r][3].y);
        t[r][0] = make_float2(d0.x - d2.x, d0.y - d2.y);
        t[r][1] = make_float2(d1.x + d2.x, d1.y + d2.y);
        t[r][2] = make_float2(d2.x - d1.x, d2.y - d1.y);
        t[r][3] = make_float2(d1.x - d3.x, d1.y - d3.y);
    }
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float2 v0 = t[0][c], v1 = t[1][c], v2 = t[2][c], v3 = t[3][c];
        *reinterpret_cast<uint2*>(v_base + (0 * 4 + c) * p_stride) =
            make_uint2(vlo[0 * 4 + c], f2_to_u32(make_float2(v0.x - v2.x, v0.y - v2.y)));
        *reinterpret_cast<uint2*>(v_base + (1 * 4 + c) * p_stride) =
            make_uint2(vlo[1 * 4 + c], f2_to_u32(make_float2(v1.x + v2.x, v1.y + v2.y)));
        *reinterpret_cast<uint2*>(v_base + (2 * 4 + c) * p_stride) =
            make_uint2(vlo[2 * 4 + c], f2_to_u32(make_float2(v2.x - v1.x, v2.y - v1.y)));
        *reinterpret_cast<uint2*>(v_base + (3 * 4 + c) * p_stride) =
            make_uint2(vlo[3 * 4 + c], f2_to_u32(make_float2(v1.x - v3.x, v1.y - v3.y)));
    }
}

/* K-21a: shared rounded-BF16 GN accumulation + per-CTA SMEM GroupNorm-32 reduction helpers.
 * Extracted verbatim from the K-20a FP16 EmitGn epilogues so BF16 and FP16 kernels share one
 * exact FP32 addition order (FP16 output stays 100% bit-identical to K-20a). */
__device__ __forceinline__ void vae_accum_rounded_bf16x4(float4 res, float& ts, float& tq) {
    /* Accumulate the EXACT rounded BF16 values written to out (== DRAM re-read). */
    const __nv_bfloat162 qo0 = __floats2bfloat162_rn(res.x, res.y);
    const __nv_bfloat162 qo1 = __floats2bfloat162_rn(res.z, res.w);
    const float2 rf0 = __bfloat1622float2(qo0);
    const float2 rf1 = __bfloat1622float2(qo1);
    ts += (rf0.x + rf0.y) + (rf1.x + rf1.y);
    tq += (rf0.x * rf0.x + rf0.y * rf0.y) + (rf1.x * rf1.x + rf1.y * rf1.y);
}

__device__ __forceinline__ void vae_wino_emit_gn32_cta(
    float ts, float tq, int32_t Cout, int32_t tpb, int32_t ty_global,
    float* __restrict__ gn_sum_cta, float* __restrict__ gn_sq_cta) {
    /* Per-CTA SMEM reduction (2 KiB, zero occupancy hit). tpb == 8/4/2 rows for Cout 128/256/512. */
    __shared__ float s_s[8][32], s_q[8][32];
    const int32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (Cout == 128) {
        s_s[warp][lane] = ts; s_q[warp][lane] = tq;          /* tpb = 8 rows */
    } else if (Cout == 256) {
        ts += __shfl_xor_sync(0xffffffffu, ts, 1); tq += __shfl_xor_sync(0xffffffffu, tq, 1);
        if ((lane & 1) == 0) { const int32_t g = ((warp & 1) << 4) | (lane >> 1); s_s[warp >> 1][g] = ts; s_q[warp >> 1][g] = tq; }
    } else {                                                  /* Cout == 512 */
        ts += __shfl_xor_sync(0xffffffffu, ts, 1); tq += __shfl_xor_sync(0xffffffffu, tq, 1);
        ts += __shfl_xor_sync(0xffffffffu, ts, 2); tq += __shfl_xor_sync(0xffffffffu, tq, 2);
        if ((lane & 3) == 0) { const int32_t g = ((warp & 3) << 3) | (lane >> 2); s_s[warp >> 2][g] = ts; s_q[warp >> 2][g] = tq; }
    }
    __syncthreads();
    if (warp == 0) {
        const int32_t g = lane;
        float gs = 0.0f, gq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { if (k < tpb) { gs += s_s[k][g]; gq += s_q[k][g]; } }
        const int64_t cta_id = static_cast<int64_t>(ty_global) * gridDim.x + blockIdx.x;
        gn_sum_cta[cta_id * 32 + g] = gs;
        gn_sq_cta[cta_id * 32 + g]  = gq;
    }
}

template <bool HasRes, bool EmitGn = false>
__global__ void vae_wino23_output_u2_kernel(
    const __nv_bfloat16* __restrict__ M,      /* [16, P, Cout] row-major */
    const float* __restrict__ bias,           /* [Cout] F32, 16-byte aligned */
    const __nv_bfloat16* __restrict__ residual, /* [H, W, Cout] or nullptr */
    __nv_bfloat16* __restrict__ out,          /* [H, W, Cout] */
    int32_t H, int32_t W, int32_t Cout, int32_t tw, int32_t th_t, int32_t ty0, int32_t cvsh4,
    float* __restrict__ gn_sum_cta = nullptr, float* __restrict__ gn_sq_cta = nullptr)
{
    const int32_t cvv4 = Cout >> 2;
    const int32_t tpb = 256 >> cvsh4;                       /* tiles per block */
    const int32_t tx = blockIdx.x * tpb + (threadIdx.x >> cvsh4);
    if (!EmitGn && tx >= tw) return;   /* zero-overhead early exit when GN epilogue off */
    const int32_t co4 = threadIdx.x & (cvv4 - 1);
    const int32_t lty = blockIdx.y;
    const int32_t p = lty * tw + tx;
    const int32_t P = th_t * tw;
    const int64_t p_stride = static_cast<int64_t>(P) * Cout;
    const __nv_bfloat16* m_base = M + static_cast<int64_t>(p) * Cout + co4 * 4;

    [[maybe_unused]] float ts = 0.0f, tq = 0.0f;
    if ((!EmitGn) || (tx < tw)) {
        float4 t[4][2];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float4 m[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                m[c] = ld_bf16x4_f4(m_base + (r * 4 + c) * p_stride);
            }
            t[r][0] = make_float4((m[0].x + m[1].x) + m[2].x, (m[0].y + m[1].y) + m[2].y,
                                  (m[0].z + m[1].z) + m[2].z, (m[0].w + m[1].w) + m[2].w);
            t[r][1] = make_float4((m[1].x - m[2].x) - m[3].x, (m[1].y - m[2].y) - m[3].y,
                                  (m[1].z - m[2].z) - m[3].z, (m[1].w - m[2].w) - m[3].w);
        }
        const float4 b = *reinterpret_cast<const float4*>(bias + co4 * 4);
        #pragma unroll
        for (int dy = 0; dy < 2; ++dy) {
            #pragma unroll
            for (int dx = 0; dx < 2; ++dx) {
                const int32_t oy = 2 * (ty0 + lty) + dy;
                const int32_t ox = 2 * tx + dx;
                const int64_t base = (static_cast<int64_t>(oy) * W + ox) * Cout + static_cast<int64_t>(co4) * 4;
                float4 res;
                if (dy == 0) res = make_float4((t[0][dx].x + t[1][dx].x) + t[2][dx].x,
                                               (t[0][dx].y + t[1][dx].y) + t[2][dx].y,
                                               (t[0][dx].z + t[1][dx].z) + t[2][dx].z,
                                               (t[0][dx].w + t[1][dx].w) + t[2][dx].w);
                else         res = make_float4((t[1][dx].x - t[2][dx].x) - t[3][dx].x,
                                               (t[1][dx].y - t[2][dx].y) - t[3][dx].y,
                                               (t[1][dx].z - t[2][dx].z) - t[3][dx].z,
                                               (t[1][dx].w - t[2][dx].w) - t[3][dx].w);
                res.x += b.x; res.y += b.y; res.z += b.z; res.w += b.w;
                if (HasRes) {
                    const float4 rv = ld_bf16x4_f4(residual + base);
                    res.x += rv.x; res.y += rv.y; res.z += rv.z; res.w += rv.w;
                }
                st_f4_bf16x4(out + base, res);
                if constexpr (EmitGn) vae_accum_rounded_bf16x4(res, ts, tq);
            }
        }
    }
    if constexpr (EmitGn) vae_wino_emit_gn32_cta(ts, tq, Cout, tpb, ty0 + lty, gn_sum_cta, gn_sq_cta);
}

__global__ void vae_wino23_up_input_u2_kernel(
    const __nv_bfloat16* __restrict__ src,   /* 0-based [Hin, Win, Cin] */
    __nv_bfloat16* __restrict__ V,            /* [9, P, Cin] row-major, P = th_t*tw */
    int32_t Hin, int32_t Win, int32_t Cin, int32_t tw, int32_t th_t, int32_t ty_base, int32_t cvsh4)
{
    const int32_t cvv4 = Cin >> 2;
    const int32_t tpb = 256 >> cvsh4;                       /* tiles per block */
    const int32_t tx = blockIdx.x * tpb + (threadIdx.x >> cvsh4);
    if (tx >= tw) return;
    const int32_t ci4 = threadIdx.x & (cvv4 - 1);
    const int32_t lty = blockIdx.y;
    const int32_t p = lty * tw + tx;
    const int32_t P = th_t * tw;
    const int64_t p_stride = static_cast<int64_t>(P) * Cin;
    __nv_bfloat16* v_base = V + static_cast<int64_t>(p) * Cin + ci4 * 4;

    const int32_t gy = ty_base + lty;
    const int32_t iy0 = gy - 1;
    const int32_t ix0 = tx - 1;
    const bool interior = (iy0 >= 0 && iy0 + 2 < Hin && ix0 >= 0 && ix0 + 2 < Win);

    float4 t[3][3];
    if (interior) {
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            const int64_t rowoff = static_cast<int64_t>(iy0 + r) * Win;
            const __nv_bfloat16* row_ptr = src + (rowoff + ix0) * Cin + ci4 * 4;
            float4 d[3];
            #pragma unroll
            for (int c = 0; c < 3; ++c) d[c] = ld_bf16x4_f4(row_ptr + c * Cin);
            t[r][0] = make_float4(d[0].x - d[1].x, d[0].y - d[1].y, d[0].z - d[1].z, d[0].w - d[1].w);
            t[r][1] = d[1];
            t[r][2] = make_float4(d[1].x - d[2].x, d[1].y - d[2].y, d[1].z - d[2].z, d[1].w - d[2].w);
        }
    } else {
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            const int32_t y = iy0 + r;
            const bool yok = (y >= 0 && y < Hin);
            const int64_t rowoff = yok ? static_cast<int64_t>(y) * Win : 0;
            float4 d[3];
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                const int32_t x = ix0 + c;
                if (yok && x >= 0 && x < Win) {
                    d[c] = ld_bf16x4_f4(src + (rowoff + x) * Cin + ci4 * 4);
                } else {
                    d[c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
            t[r][0] = make_float4(d[0].x - d[1].x, d[0].y - d[1].y, d[0].z - d[1].z, d[0].w - d[1].w);
            t[r][1] = d[1];
            t[r][2] = make_float4(d[1].x - d[2].x, d[1].y - d[2].y, d[1].z - d[2].z, d[1].w - d[2].w);
        }
    }
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        const float4 v0 = t[0][c], v1 = t[1][c], v2 = t[2][c];
        st_f4_bf16x4(v_base + (0 * 3 + c) * p_stride,
                     make_float4(v0.x - v1.x, v0.y - v1.y, v0.z - v1.z, v0.w - v1.w));
        st_f4_bf16x4(v_base + (1 * 3 + c) * p_stride, v1);
        st_f4_bf16x4(v_base + (2 * 3 + c) * p_stride,
                     make_float4(v1.x - v2.x, v1.y - v2.y, v1.z - v2.z, v1.w - v2.w));
    }
}

template <bool EmitGn = false>
__global__ void vae_wino23_up_output_u2_kernel(
    const __nv_bfloat16* __restrict__ M,      /* [9, P, Cout] row-major */
    const float* __restrict__ bias,           /* [Cout] F32, 16-byte aligned */
    __nv_bfloat16* __restrict__ out,          /* [Hout, Wout, Cout] */
    int32_t Wout, int32_t Cout, int32_t tw, int32_t th_t, int32_t ty_base, int32_t cvsh4,
    float* __restrict__ gn_sum_cta = nullptr, float* __restrict__ gn_sq_cta = nullptr)
{
    const int32_t cvv4 = Cout >> 2;
    const int32_t tpb = 256 >> cvsh4;                       /* tiles per block */
    const int32_t tx = blockIdx.x * tpb + (threadIdx.x >> cvsh4);
    if (!EmitGn && tx >= tw) return;   /* zero-overhead early exit when GN epilogue off */
    const int32_t co4 = threadIdx.x & (cvv4 - 1);
    const int32_t lty = blockIdx.y;
    const int32_t p = lty * tw + tx;
    const int32_t P = th_t * tw;
    const int64_t p_stride = static_cast<int64_t>(P) * Cout;
    const __nv_bfloat16* m_base = M + static_cast<int64_t>(p) * Cout + co4 * 4;

    [[maybe_unused]] float ts = 0.0f, tq = 0.0f;
    if ((!EmitGn) || (tx < tw)) {
        float4 t[3][2];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            float4 m[3];
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                m[c] = ld_bf16x4_f4(m_base + (r * 3 + c) * p_stride);
            }
            t[r][0] = make_float4(m[0].x + m[1].x, m[0].y + m[1].y, m[0].z + m[1].z, m[0].w + m[1].w);
            t[r][1] = make_float4(m[1].x - m[2].x, m[1].y - m[2].y, m[1].z - m[2].z, m[1].w - m[2].w);
        }
        const float4 b = *reinterpret_cast<const float4*>(bias + co4 * 4);
        #pragma unroll
        for (int dy = 0; dy < 2; ++dy) {
            #pragma unroll
            for (int dx = 0; dx < 2; ++dx) {
                const int32_t oy = 2 * (ty_base + lty) + dy;
                const int32_t ox = 2 * tx + dx;
                const int64_t base = (static_cast<int64_t>(oy) * Wout + ox) * Cout + static_cast<int64_t>(co4) * 4;
                float4 res;
                if (dy == 0) res = make_float4(t[0][dx].x + t[1][dx].x + b.x, t[0][dx].y + t[1][dx].y + b.y,
                                               t[0][dx].z + t[1][dx].z + b.z, t[0][dx].w + t[1][dx].w + b.w);
                else         res = make_float4(t[1][dx].x - t[2][dx].x + b.x, t[1][dx].y - t[2][dx].y + b.y,
                                               t[1][dx].z - t[2][dx].z + b.z, t[1][dx].w - t[2][dx].w + b.w);
                st_f4_bf16x4(out + base, res);
                if constexpr (EmitGn) vae_accum_rounded_bf16x4(res, ts, tq);
            }
        }
    }
    if constexpr (EmitGn) vae_wino_emit_gn32_cta(ts, tq, Cout, tpb, ty_base + lty, gn_sum_cta, gn_sq_cta);
}

/* ---- K-17a: FP16 C16F Winograd F(2x2,3x3) kernels (GeForce 2:1 TC path) ----
 * Same FP32 arithmetic order as the BF16 bodies; U,V stored scaled by kWinoScale=0.25,
 * M unscaled by kWinoUnscale=16.0 before bias+residual (0.25*0.25*16==1, exact pow2).
 * All STACK:0 LOCAL:0 on sm_80/86/120; zero atomicAdd; deterministic. */

__device__ __forceinline__ void wino23_filter_body_f16(
    const __nv_bfloat16* __restrict__ w, __half* __restrict__ U,
    int32_t Cout, int32_t Cin, int32_t co, int32_t ci2)
{
    float2 t[3][4];
    #pragma unroll
    for (int kh = 0; kh < 3; ++kh) {
        const float2 a = ld_bf16x2_f2(w + (static_cast<int64_t>(co) * 9 + kh * 3 + 0) * Cin + ci2 * 2);
        const float2 b = ld_bf16x2_f2(w + (static_cast<int64_t>(co) * 9 + kh * 3 + 1) * Cin + ci2 * 2);
        const float2 c = ld_bf16x2_f2(w + (static_cast<int64_t>(co) * 9 + kh * 3 + 2) * Cin + ci2 * 2);
        t[kh][0] = a;
        t[kh][1] = make_float2(0.5f * (a.x + b.x + c.x), 0.5f * (a.y + b.y + c.y));
        t[kh][2] = make_float2(0.5f * (a.x - b.x + c.x), 0.5f * (a.y - b.y + c.y));
        t[kh][3] = c;
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float2 v0 = t[0][c], v1 = t[1][c], v2 = t[2][c];
            float2 res;
            if (r == 0)      res = v0;
            else if (r == 1) res = make_float2(0.5f * (v0.x + v1.x + v2.x), 0.5f * (v0.y + v1.y + v2.y));
            else if (r == 2) res = make_float2(0.5f * (v0.x - v1.x + v2.x), 0.5f * (v0.y - v1.y + v2.y));
            else             res = v2;
            st_f2_f16x2(U + (static_cast<int64_t>(r * 4 + c) * Cout + co) * Cin + ci2 * 2,
                        make_float2(res.x * kWinoScale, res.y * kWinoScale));
        }
    }
}

__global__ void vae_wino23_filter_f16_kernel(
    const __nv_bfloat16* __restrict__ w,   /* [Cout, 9*Cin] row-major OHWI */
    __half* __restrict__ U,                /* [16, Cout, Cin] row-major, x0.25 */
    int32_t Cout, int32_t Cin, int32_t cvsh)
{
    const int32_t cvv = Cin >> 1;
    if (cvsh >= 0) {
        const int32_t rpb = 256 >> cvsh;
        const int32_t co = blockIdx.x * rpb + (threadIdx.x >> cvsh);
        if (co >= Cout) return;
        wino23_filter_body_f16(w, U, Cout, Cin, co, threadIdx.x & (cvv - 1));
    } else {
        const int64_t total = static_cast<int64_t>(Cout) * cvv;
        for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             i < total; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
            const int32_t co = static_cast<int32_t>(i / cvv);
            wino23_filter_body_f16(w, U, Cout, Cin, co, static_cast<int32_t>(i - static_cast<int64_t>(co) * cvv));
        }
    }
}

__global__ void vae_wino23_input_u2_f16_kernel(
    const __nv_bfloat16* __restrict__ slab,   /* 0-based [slab_h, W, Cin], starts at row slab_y0 */
    __half* __restrict__ V,                   /* [16, P, Cin] row-major, x0.25 */
    int32_t H, int32_t W, int32_t Cin, int32_t tw, int32_t th_t, int32_t ty0, int32_t slab_y0, int32_t cvsh4)
{
    const int32_t cvv4 = Cin >> 2;
    const int32_t tpb = 256 >> cvsh4;
    const int32_t tx = blockIdx.x * tpb + (threadIdx.x >> cvsh4);
    if (tx >= tw) return;
    const int32_t ci4 = threadIdx.x & (cvv4 - 1);
    const int32_t lty = blockIdx.y;
    const int32_t p = lty * tw + tx;
    const int32_t P = th_t * tw;
    const int64_t p_stride = static_cast<int64_t>(P) * Cin;
    __half* v_base = V + static_cast<int64_t>(p) * Cin + ci4 * 4;

    const int32_t y0 = 2 * (ty0 + lty) - 1;
    const int32_t x0 = 2 * tx - 1;
    const bool interior = (y0 >= 0 && y0 + 3 < H && x0 >= 0 && x0 + 3 < W);

    auto u32_to_f2 = [](uint32_t u) -> float2 {
        __nv_bfloat162_raw hr{static_cast<unsigned short>(u & 0xFFFFu), static_cast<unsigned short>(u >> 16)}; __nv_bfloat162 h(hr); return __bfloat1622float2(h);
    };
    auto f2_to_u32 = [](float2 f) -> uint32_t {
        f.x = fminf(fmaxf(f.x, -65504.0f), 65504.0f);
        f.y = fminf(fmaxf(f.y, -65504.0f), 65504.0f);
        __half2 h = __float22half2_rn(f); uint32_t u; memcpy(&u, &h, 4); return u;
    };

    uint2 raw[4][4];
    if (interior) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const __nv_bfloat16* rp = slab + (static_cast<int64_t>(y0 + r - slab_y0) * W + x0) * Cin + ci4 * 4;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                raw[r][c] = *reinterpret_cast<const uint2*>(rp + static_cast<int64_t>(c) * Cin);
            }
        }
    } else {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int32_t y = y0 + r;
            const bool yok = (y >= 0 && y < H);
            const int64_t rowoff = yok ? static_cast<int64_t>(y - slab_y0) * W : 0;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int32_t x = x0 + c;
                raw[r][c] = (yok && x >= 0 && x < W)
                    ? *reinterpret_cast<const uint2*>(slab + (rowoff + x) * Cin + ci4 * 4)
                    : make_uint2(0u, 0u);
            }
        }
    }

    /* lo bf16x2 half: rows then cols -> vlo[16], scaled by kWinoScale. */
    float2 t[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float2 d0 = u32_to_f2(raw[r][0].x), d1 = u32_to_f2(raw[r][1].x),
                     d2 = u32_to_f2(raw[r][2].x), d3 = u32_to_f2(raw[r][3].x);
        t[r][0] = make_float2(d0.x - d2.x, d0.y - d2.y);
        t[r][1] = make_float2(d1.x + d2.x, d1.y + d2.y);
        t[r][2] = make_float2(d2.x - d1.x, d2.y - d1.y);
        t[r][3] = make_float2(d1.x - d3.x, d1.y - d3.y);
    }
    uint32_t vlo[16];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float2 v0 = t[0][c], v1 = t[1][c], v2 = t[2][c], v3 = t[3][c];
        vlo[0 * 4 + c] = f2_to_u32(make_float2((v0.x - v2.x) * kWinoScale, (v0.y - v2.y) * kWinoScale));
        vlo[1 * 4 + c] = f2_to_u32(make_float2((v1.x + v2.x) * kWinoScale, (v1.y + v2.y) * kWinoScale));
        vlo[2 * 4 + c] = f2_to_u32(make_float2((v2.x - v1.x) * kWinoScale, (v2.y - v1.y) * kWinoScale));
        vlo[3 * 4 + c] = f2_to_u32(make_float2((v1.x - v3.x) * kWinoScale, (v1.y - v3.y) * kWinoScale));
    }

    /* hi bf16x2 half reusing t[4][4], emit STG.E.64 combining vlo + vhi. */
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float2 d0 = u32_to_f2(raw[r][0].y), d1 = u32_to_f2(raw[r][1].y),
                     d2 = u32_to_f2(raw[r][2].y), d3 = u32_to_f2(raw[r][3].y);
        t[r][0] = make_float2(d0.x - d2.x, d0.y - d2.y);
        t[r][1] = make_float2(d1.x + d2.x, d1.y + d2.y);
        t[r][2] = make_float2(d2.x - d1.x, d2.y - d1.y);
        t[r][3] = make_float2(d1.x - d3.x, d1.y - d3.y);
    }
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float2 v0 = t[0][c], v1 = t[1][c], v2 = t[2][c], v3 = t[3][c];
        *reinterpret_cast<uint2*>(v_base + (0 * 4 + c) * p_stride) =
            make_uint2(vlo[0 * 4 + c], f2_to_u32(make_float2((v0.x - v2.x) * kWinoScale, (v0.y - v2.y) * kWinoScale)));
        *reinterpret_cast<uint2*>(v_base + (1 * 4 + c) * p_stride) =
            make_uint2(vlo[1 * 4 + c], f2_to_u32(make_float2((v1.x + v2.x) * kWinoScale, (v1.y + v2.y) * kWinoScale)));
        *reinterpret_cast<uint2*>(v_base + (2 * 4 + c) * p_stride) =
            make_uint2(vlo[2 * 4 + c], f2_to_u32(make_float2((v2.x - v1.x) * kWinoScale, (v2.y - v1.y) * kWinoScale)));
        *reinterpret_cast<uint2*>(v_base + (3 * 4 + c) * p_stride) =
            make_uint2(vlo[3 * 4 + c], f2_to_u32(make_float2((v1.x - v3.x) * kWinoScale, (v1.y - v3.y) * kWinoScale)));
    }
}

/* K-22d: 4x4 input kept at uint2 (u4 requires >=96 regs -> 33% occupancy regression on sm_120). */

/* K-20a: EmitGn fuses a deterministic zero-atomic GroupNorm-32 epilogue. When EmitGn==true the kernel
 * accumulates the ROUNDED BF16 values it just stored (matching vae_gn32_stats_coalesced reading DRAM),
 * reduces per-CTA via 2 KiB SMEM, and writes coalesced gn_sum_cta/gn_sq_cta [cta_id*32+g]. Odd tiles
 * (tx >= tw) must NOT early-return before __syncthreads() (deadlock-free guard). REG <= 64, STACK:0. */
template <bool HasRes, bool EmitGn = false>
__global__ void vae_wino23_output_u2_f16_kernel(
    const __half* __restrict__ M,            /* [16, P, Cout] row-major, x0.0625 */
    const float* __restrict__ bias,          /* [Cout] F32, 16-byte aligned */
    const __nv_bfloat16* __restrict__ residual, /* [H, W, Cout] or nullptr */
    __nv_bfloat16* __restrict__ out,         /* [H, W, Cout] */
    int32_t H, int32_t W, int32_t Cout, int32_t tw, int32_t th_t, int32_t ty0, int32_t cvsh4,
    float* __restrict__ gn_sum_cta = nullptr, float* __restrict__ gn_sq_cta = nullptr)
{
    const int32_t cvv4 = Cout >> 2;
    const int32_t tpb = 256 >> cvsh4;
    const int32_t tx = blockIdx.x * tpb + (threadIdx.x >> cvsh4);
    if (!EmitGn && tx >= tw) return;   /* zero-overhead early exit when GN epilogue off */
    const int32_t co4 = threadIdx.x & (cvv4 - 1);
    const int32_t lty = blockIdx.y;
    const int32_t p = lty * tw + tx;
    const int32_t P = th_t * tw;
    const int64_t p_stride = static_cast<int64_t>(P) * Cout;
    const __half* m_base = M + static_cast<int64_t>(p) * Cout + co4 * 4;

    [[maybe_unused]] float ts = 0.0f, tq = 0.0f;
    if ((!EmitGn) || (tx < tw)) {
        float4 t[4][2];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float4 m[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                m[c] = ld_f16x4_f4(m_base + (r * 4 + c) * p_stride);
            }
            /* Unscale M by kWinoUnscale=16 before the inverse transform. */
            t[r][0] = make_float4(((m[0].x + m[1].x) + m[2].x) * kWinoUnscale,
                                  ((m[0].y + m[1].y) + m[2].y) * kWinoUnscale,
                                  ((m[0].z + m[1].z) + m[2].z) * kWinoUnscale,
                                  ((m[0].w + m[1].w) + m[2].w) * kWinoUnscale);
            t[r][1] = make_float4(((m[1].x - m[2].x) - m[3].x) * kWinoUnscale,
                                  ((m[1].y - m[2].y) - m[3].y) * kWinoUnscale,
                                  ((m[1].z - m[2].z) - m[3].z) * kWinoUnscale,
                                  ((m[1].w - m[2].w) - m[3].w) * kWinoUnscale);
        }
        const float4 b = *reinterpret_cast<const float4*>(bias + co4 * 4);
        #pragma unroll
        for (int dy = 0; dy < 2; ++dy) {
            #pragma unroll
            for (int dx = 0; dx < 2; ++dx) {
                const int32_t oy = 2 * (ty0 + lty) + dy;
                const int32_t ox = 2 * tx + dx;
                const int64_t base = (static_cast<int64_t>(oy) * W + ox) * Cout + static_cast<int64_t>(co4) * 4;
                float4 res;
                if (dy == 0) res = make_float4((t[0][dx].x + t[1][dx].x) + t[2][dx].x,
                                               (t[0][dx].y + t[1][dx].y) + t[2][dx].y,
                                               (t[0][dx].z + t[1][dx].z) + t[2][dx].z,
                                               (t[0][dx].w + t[1][dx].w) + t[2][dx].w);
                else         res = make_float4((t[1][dx].x - t[2][dx].x) - t[3][dx].x,
                                               (t[1][dx].y - t[2][dx].y) - t[3][dx].y,
                                               (t[1][dx].z - t[2][dx].z) - t[3][dx].z,
                                               (t[1][dx].w - t[2][dx].w) - t[3][dx].w);
                res.x += b.x; res.y += b.y; res.z += b.z; res.w += b.w;
                if (HasRes) {
                    const float4 rv = ld_bf16x4_f4(residual + base);
                    res.x += rv.x; res.y += rv.y; res.z += rv.z; res.w += rv.w;
                }
                st_f4_bf16x4(out + base, res);
                if constexpr (EmitGn) vae_accum_rounded_bf16x4(res, ts, tq);
            }
        }
    }

    if constexpr (EmitGn) vae_wino_emit_gn32_cta(ts, tq, Cout, tpb, ty0 + lty, gn_sum_cta, gn_sq_cta);
}

/* K-17a: sparse 9-batch Upsample2x FP16 Winograd variants. */
__device__ __forceinline__ void wino23_up_filter_body_f16(
    const __nv_bfloat16* __restrict__ w, __half* __restrict__ U,
    int32_t Cout, int32_t Cin, int32_t co, int32_t ci2)
{
    float2 t[3][3];
    #pragma unroll
    for (int kh = 0; kh < 3; ++kh) {
        const float2 a = ld_bf16x2_f2(w + (static_cast<int64_t>(co) * 9 + kh * 3 + 0) * Cin + ci2 * 2);
        const float2 b = ld_bf16x2_f2(w + (static_cast<int64_t>(co) * 9 + kh * 3 + 1) * Cin + ci2 * 2);
        const float2 c = ld_bf16x2_f2(w + (static_cast<int64_t>(co) * 9 + kh * 3 + 2) * Cin + ci2 * 2);
        t[kh][0] = a;
        t[kh][1] = make_float2(a.x + b.x + c.x, a.y + b.y + c.y);
        t[kh][2] = c;
    }
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            const float2 v0 = t[0][c], v1 = t[1][c], v2 = t[2][c];
            float2 res;
            if (r == 0)      res = v0;
            else if (r == 1) res = make_float2(v0.x + v1.x + v2.x, v0.y + v1.y + v2.y);
            else             res = v2;
            st_f2_f16x2(U + (static_cast<int64_t>(r * 3 + c) * Cout + co) * Cin + ci2 * 2,
                        make_float2(res.x * kWinoScale, res.y * kWinoScale));
        }
    }
}

__global__ void vae_wino23_up_filter_f16_kernel(
    const __nv_bfloat16* __restrict__ w,   /* [Cout, 9*Cin] row-major OHWI */
    __half* __restrict__ U,                /* [9, Cout, Cin] row-major, x0.25 */
    int32_t Cout, int32_t Cin, int32_t cvsh)
{
    const int32_t cvv = Cin >> 1;
    if (cvsh >= 0) {
        const int32_t rpb = 256 >> cvsh;
        const int32_t co = blockIdx.x * rpb + (threadIdx.x >> cvsh);
        if (co >= Cout) return;
        wino23_up_filter_body_f16(w, U, Cout, Cin, co, threadIdx.x & (cvv - 1));
    } else {
        const int64_t total = static_cast<int64_t>(Cout) * cvv;
        for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             i < total; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
            const int32_t co = static_cast<int32_t>(i / cvv);
            wino23_up_filter_body_f16(w, U, Cout, Cin, co, static_cast<int32_t>(i - static_cast<int64_t>(co) * cvv));
        }
    }
}

__global__ void vae_wino23_up_input_u2_f16_kernel(
    const __nv_bfloat16* __restrict__ src,   /* 0-based [Hin, Win, Cin] */
    __half* __restrict__ V,                  /* [9, P, Cin] row-major, x0.25 */
    int32_t Hin, int32_t Win, int32_t Cin, int32_t tw, int32_t th_t, int32_t ty_base, int32_t cvsh4)
{
    const int32_t cvv4 = Cin >> 2;
    const int32_t tpb = 256 >> cvsh4;
    const int32_t tx = blockIdx.x * tpb + (threadIdx.x >> cvsh4);
    if (tx >= tw) return;
    const int32_t ci4 = threadIdx.x & (cvv4 - 1);
    const int32_t lty = blockIdx.y;
    const int32_t p = lty * tw + tx;
    const int32_t P = th_t * tw;
    const int64_t p_stride = static_cast<int64_t>(P) * Cin;
    __half* v_base = V + static_cast<int64_t>(p) * Cin + ci4 * 4;

    const int32_t gy = ty_base + lty;
    const int32_t iy0 = gy - 1;
    const int32_t ix0 = tx - 1;
    const bool interior = (iy0 >= 0 && iy0 + 2 < Hin && ix0 >= 0 && ix0 + 2 < Win);

    float4 t[3][3];
    if (interior) {
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            const int64_t rowoff = static_cast<int64_t>(iy0 + r) * Win;
            const __nv_bfloat16* row_ptr = src + (rowoff + ix0) * Cin + ci4 * 4;
            float4 d[3];
            #pragma unroll
            for (int c = 0; c < 3; ++c) d[c] = ld_bf16x4_f4(row_ptr + c * Cin);
            t[r][0] = make_float4(d[0].x - d[1].x, d[0].y - d[1].y, d[0].z - d[1].z, d[0].w - d[1].w);
            t[r][1] = d[1];
            t[r][2] = make_float4(d[1].x - d[2].x, d[1].y - d[2].y, d[1].z - d[2].z, d[1].w - d[2].w);
        }
    } else {
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            const int32_t y = iy0 + r;
            const bool yok = (y >= 0 && y < Hin);
            const int64_t rowoff = yok ? static_cast<int64_t>(y) * Win : 0;
            float4 d[3];
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                const int32_t x = ix0 + c;
                if (yok && x >= 0 && x < Win) {
                    d[c] = ld_bf16x4_f4(src + (rowoff + x) * Cin + ci4 * 4);
                } else {
                    d[c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
            t[r][0] = make_float4(d[0].x - d[1].x, d[0].y - d[1].y, d[0].z - d[1].z, d[0].w - d[1].w);
            t[r][1] = d[1];
            t[r][2] = make_float4(d[1].x - d[2].x, d[1].y - d[2].y, d[1].z - d[2].z, d[1].w - d[2].w);
        }
    }
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        const float4 v0 = t[0][c], v1 = t[1][c], v2 = t[2][c];
        st_f4_f16x4(v_base + (0 * 3 + c) * p_stride,
                     make_float4((v0.x - v1.x) * kWinoScale, (v0.y - v1.y) * kWinoScale,
                                 (v0.z - v1.z) * kWinoScale, (v0.w - v1.w) * kWinoScale));
        st_f4_f16x4(v_base + (1 * 3 + c) * p_stride,
                     make_float4(v1.x * kWinoScale, v1.y * kWinoScale, v1.z * kWinoScale, v1.w * kWinoScale));
        st_f4_f16x4(v_base + (2 * 3 + c) * p_stride,
                     make_float4((v1.x - v2.x) * kWinoScale, (v1.y - v2.y) * kWinoScale,
                                 (v1.z - v2.z) * kWinoScale, (v1.w - v2.w) * kWinoScale));
    }
}

/* K-22d: Vectorized uint4 (8 ch/thread) sparse-9-batch upsample input transform. Bit-exact vs u2_f16 kernel.
 * In-place overwrite per half h=.x/.y/.z/.w on raw[3][3] uint4 (36 regs), then 9 STG.E.128 stores. */
__global__ void vae_wino23_up_input_u4_f16_kernel(
    const __nv_bfloat16* __restrict__ src,   /* 0-based [Hin, Win, Cin] */
    __half* __restrict__ V,                  /* [9, P, Cin] row-major, x0.25 */
    int32_t Hin, int32_t Win, int32_t Cin, int32_t tw, int32_t th_t, int32_t ty_base, int32_t cvsh8)
{
    const int32_t cvv8 = Cin >> 3;
    const int32_t tpb = 256 >> cvsh8;
    const int32_t tx = blockIdx.x * tpb + (threadIdx.x >> cvsh8);
    if (tx >= tw) return;
    const int32_t ci8 = threadIdx.x & (cvv8 - 1);
    const int32_t lty = blockIdx.y;
    const int32_t p = lty * tw + tx;
    const int32_t P = th_t * tw;
    const int64_t p_stride = static_cast<int64_t>(P) * Cin;
    __half* v_base = V + static_cast<int64_t>(p) * Cin + ci8 * 8;

    const int32_t gy = ty_base + lty;
    const int32_t iy0 = gy - 1;
    const int32_t ix0 = tx - 1;
    const bool interior = (iy0 >= 0 && iy0 + 2 < Hin && ix0 >= 0 && ix0 + 2 < Win);

    auto f2_to_u32 = [](float2 f) -> uint32_t {
        f.x = fminf(fmaxf(f.x, -65504.0f), 65504.0f);
        f.y = fminf(fmaxf(f.y, -65504.0f), 65504.0f);
        __half2 h = __float22half2_rn(f); uint32_t u; memcpy(&u, &h, 4); return u;
    };

    uint4 raw[3][3];
    if (interior) {
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            const __nv_bfloat16* row_ptr = src + (static_cast<int64_t>(iy0 + r) * Win + ix0) * Cin + ci8 * 8;
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                raw[r][c] = *reinterpret_cast<const uint4*>(row_ptr + static_cast<int64_t>(c) * Cin);
            }
        }
    } else {
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            const int32_t y = iy0 + r;
            const bool yok = (y >= 0 && y < Hin);
            const int64_t rowoff = yok ? static_cast<int64_t>(y) * Win : 0;
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                const int32_t x = ix0 + c;
                raw[r][c] = (yok && x >= 0 && x < Win)
                    ? *reinterpret_cast<const uint4*>(src + (rowoff + x) * Cin + ci8 * 8)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }

    /* Bit-exact vs u2: transform each channel-pair h with the same row/col transform as
     * vae_wino23_up_input_u2_f16_kernel, store in res[h][r*3+c], pack uint4 per m=r*3+c. */
    auto u32_to_f2 = [](uint32_t u) -> float2 {
        __nv_bfloat162_raw hr{static_cast<unsigned short>(u & 0xFFFFu), static_cast<unsigned short>(u >> 16)}; __nv_bfloat162 h(hr); return __bfloat1622float2(h);
    };
    uint32_t res[4][9];
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        float2 t[3][3];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            const float2 da = u32_to_f2(h == 0 ? raw[r][0].x : h == 1 ? raw[r][0].y : h == 2 ? raw[r][0].z : raw[r][0].w);
            const float2 db = u32_to_f2(h == 0 ? raw[r][1].x : h == 1 ? raw[r][1].y : h == 2 ? raw[r][1].z : raw[r][1].w);
            const float2 dc = u32_to_f2(h == 0 ? raw[r][2].x : h == 1 ? raw[r][2].y : h == 2 ? raw[r][2].z : raw[r][2].w);
            t[r][0] = make_float2(da.x - db.x, da.y - db.y);
            t[r][1] = db;
            t[r][2] = make_float2(db.x - dc.x, db.y - dc.y);
        }
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            const float2 v0 = t[0][c], v1 = t[1][c], v2 = t[2][c];
            res[h][0 * 3 + c] = f2_to_u32(make_float2((v0.x - v1.x) * kWinoScale, (v0.y - v1.y) * kWinoScale));
            res[h][1 * 3 + c] = f2_to_u32(make_float2(v1.x * kWinoScale, v1.y * kWinoScale));
            res[h][2 * 3 + c] = f2_to_u32(make_float2((v1.x - v2.x) * kWinoScale, (v1.y - v2.y) * kWinoScale));
        }
    }

    /* Emit 9 STG.E.128 (uint4) stores: m = r_out*3 + c_out; component j = res[j][m]. */
    #pragma unroll
    for (int m = 0; m < 9; ++m) {
        *reinterpret_cast<uint4*>(v_base + m * p_stride) = make_uint4(res[0][m], res[1][m], res[2][m], res[3][m]);
    }
}

/* K-20a: EmitGn fused GroupNorm-32 epilogue for the sparse-9-batch upsample output kernel.
 * Same deadlock-free odd-tile guard + rounded-BF16 accumulation as vae_wino23_output_u2_f16_kernel. */
template <bool EmitGn = false>
__global__ void vae_wino23_up_output_u2_f16_kernel(
    const __half* __restrict__ M,            /* [9, P, Cout] row-major, x0.0625 */
    const float* __restrict__ bias,          /* [Cout] F32, 16-byte aligned */
    __nv_bfloat16* __restrict__ out,         /* [Hout, Wout, Cout] */
    int32_t Wout, int32_t Cout, int32_t tw, int32_t th_t, int32_t ty_base, int32_t cvsh4,
    float* __restrict__ gn_sum_cta = nullptr, float* __restrict__ gn_sq_cta = nullptr)
{
    const int32_t cvv4 = Cout >> 2;
    const int32_t tpb = 256 >> cvsh4;
    const int32_t tx = blockIdx.x * tpb + (threadIdx.x >> cvsh4);
    if (!EmitGn && tx >= tw) return;
    const int32_t co4 = threadIdx.x & (cvv4 - 1);
    const int32_t lty = blockIdx.y;
    const int32_t p = lty * tw + tx;
    const int32_t P = th_t * tw;
    const int64_t p_stride = static_cast<int64_t>(P) * Cout;
    const __half* m_base = M + static_cast<int64_t>(p) * Cout + co4 * 4;

    [[maybe_unused]] float ts = 0.0f, tq = 0.0f;
    if ((!EmitGn) || (tx < tw)) {
        float4 t[3][2];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            float4 m[3];
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                m[c] = ld_f16x4_f4(m_base + (r * 3 + c) * p_stride);
            }
            t[r][0] = make_float4((m[0].x + m[1].x) * kWinoUnscale, (m[0].y + m[1].y) * kWinoUnscale,
                                  (m[0].z + m[1].z) * kWinoUnscale, (m[0].w + m[1].w) * kWinoUnscale);
            t[r][1] = make_float4((m[1].x - m[2].x) * kWinoUnscale, (m[1].y - m[2].y) * kWinoUnscale,
                                  (m[1].z - m[2].z) * kWinoUnscale, (m[1].w - m[2].w) * kWinoUnscale);
        }
        const float4 b = *reinterpret_cast<const float4*>(bias + co4 * 4);
        #pragma unroll
        for (int dy = 0; dy < 2; ++dy) {
            #pragma unroll
            for (int dx = 0; dx < 2; ++dx) {
                const int32_t oy = 2 * (ty_base + lty) + dy;
                const int32_t ox = 2 * tx + dx;
                const int64_t base = (static_cast<int64_t>(oy) * Wout + ox) * Cout + static_cast<int64_t>(co4) * 4;
                float4 res;
                if (dy == 0) res = make_float4(t[0][dx].x + t[1][dx].x + b.x, t[0][dx].y + t[1][dx].y + b.y,
                                               t[0][dx].z + t[1][dx].z + b.z, t[0][dx].w + t[1][dx].w + b.w);
                else         res = make_float4(t[1][dx].x - t[2][dx].x + b.x, t[1][dx].y - t[2][dx].y + b.y,
                                               t[1][dx].z - t[2][dx].z + b.z, t[1][dx].w - t[2][dx].w + b.w);
                st_f4_bf16x4(out + base, res);
                if constexpr (EmitGn) vae_accum_rounded_bf16x4(res, ts, tq);
            }
        }
    }

    if constexpr (EmitGn) vae_wino_emit_gn32_cta(ts, tq, Cout, tpb, ty_base + lty, gn_sum_cta, gn_sq_cta);
}

/* ------------------------------------------------------------------------ */
/* K-4: BF16 Tensor Core Implicit-GEMM 3x3 conv (zero cuDNN, zero im2col).  */
/* Reads slab_ptr directly via cp.async.cg.16 into swizzled SMEM double      */
/* buffer, mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32, fused        */
/* F32 bias + optional BF16 residual epilogue.                               */
/* ------------------------------------------------------------------------ */
__device__ __forceinline__ void ig_cp_async_cg_16(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s_addr), "l"(gmem_src) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

__device__ __forceinline__ void ig_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int kKeep>
__device__ __forceinline__ void ig_cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(kKeep) : "memory");
#endif
}

__device__ __forceinline__ void ig_ldmatrix_x4(uint32_t r[4], const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s_addr) : "memory");
#else
    (void)smem_ptr;
    r[0] = r[1] = r[2] = r[3] = 0u;
#endif
}

__device__ __forceinline__ void ig_mma_m16n8k16_bf16(
    float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1, const float c[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

/* swz4(row, col_u4) = col_u4 ^ (row & 3): bank-conflict-free for cp.async & ldmatrix.x4. */
__device__ __forceinline__ int ig_swz4(int row, int col_u4) { return col_u4 ^ (row & 3); }

template <bool EmitGn = false>
__global__ __launch_bounds__(256, 2) void vae_conv3x3_igemm_bf16_kernel(
    const __nv_bfloat16* __restrict__ slab,   /* 0-based [slab_h, W, Cin] */
    const __nv_bfloat16* __restrict__ w,      /* OHWI row-major [Cout, 9*Cin] */
    const float* __restrict__ bias,           /* [Cout] F32 */
    const __nv_bfloat16* __restrict__ residual, /* optional [H, W, Cout] */
    __nv_bfloat16* __restrict__ out,          /* [H, W, Cout] */
    int32_t H, int32_t W, int32_t Cin, int32_t Cout,
    int32_t y0, int32_t m_pix, int32_t slab_y0,
    float* __restrict__ gn_sum_cta = nullptr, float* __restrict__ gn_sq_cta = nullptr, int32_t cta_base = 0)
{
    constexpr int BM = 128, BN = 128, BK = 32;
    __shared__ alignas(16) uint4 sA[2][BM][BK / 8];
    __shared__ alignas(16) uint4 sB[2][BN][BK / 8];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp >> 1;   /* 0..3 -> 32 pixels each */
    const int warp_n = warp & 1;    /* 0..1 -> 64 out channels each */

    const int32_t m0 = static_cast<int32_t>(blockIdx.x) * BM;
    const int32_t n0 = static_cast<int32_t>(blockIdx.y) * BN;

    /* Precompute output (oy, ox) ONCE: zero divisions inside the K-loop. */
    int32_t oy_a[2], ox_a[2];
    bool valid_a[2];
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 256;
        const int ar = idx >> 2;
        const int ac = idx & 3;
        (void)ar; (void)ac;
        const int32_t m_idx = m0 + ar;
        const bool v = (m_idx < m_pix);
        const int32_t dy = v ? (m_idx / W) : 0;
        oy_a[it] = y0 + dy;
        ox_a[it] = v ? (m_idx - dy * W) : 0;
        valid_a[it] = v;
    }

    float acc[2][8][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni)
            #pragma unroll
            for (int q = 0; q < 4; ++q) acc[mi][ni][q] = 0.0f;

    const int k_blocks = Cin >> 5;
    const int n_steps = 9 * k_blocks;
    int kh = 0, kw = 0, kb = 0;

    /* Stage one K-step into SMEM buffer `buf`. */
    auto stage = [&](int buf, int kh_, int kw_, int tap, int kbase) {
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 256;
            const int ar = idx >> 2;
            const int ac = idx & 3;
            const int32_t iy = oy_a[it] + kh_ - 1;
            const int32_t ix = ox_a[it] + kw_ - 1;
            if (valid_a[it] && iy >= 0 && iy < H && ix >= 0 && ix < W) {
                ig_cp_async_cg_16(&sA[buf][ar][ig_swz4(ar, ac)],
                    slab + ((static_cast<int64_t>(iy - slab_y0) * W + ix) * Cin + kbase + ac * 8));
            } else {
                sA[buf][ar][ig_swz4(ar, ac)] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 256;
            const int br = idx >> 2;   /* co = n0 + br, always in-bounds: Cout % 128 == 0 */
            const int bc = idx & 3;
            ig_cp_async_cg_16(&sB[buf][br][ig_swz4(br, bc)],
                w + ((static_cast<int64_t>(n0 + br) * 9 + tap) * Cin + kbase + bc * 8));
        }
    };

    /* Prologue: issue step 0 into buf=0. */
    stage(0, 0, 0, 0, 0);
    ig_cp_async_commit();

    int buf = 0;
    for (int step = 0; step < n_steps; ++step) {
        if (step + 1 < n_steps) {
            /* Advance tap counters for the NEXT step (no div/mod). */
            int nkh = kh, nkw = kw, nkb = kb + 1;
            if (nkb == k_blocks) { nkb = 0; nkw += 1; if (nkw == 3) { nkw = 0; nkh += 1; } }
            stage(buf ^ 1, nkh, nkw, nkh * 3 + nkw, nkb << 5);
            ig_cp_async_commit();
            ig_cp_async_wait<1>();
        } else {
            ig_cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int c0_u4 = kk * 2;
            uint32_t a_frag[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int r = warp_m * 32 + mi * 16 + (lane & 15);
                const int c = c0_u4 + (lane >> 4);
                ig_ldmatrix_x4(a_frag[mi], &sA[buf][r][ig_swz4(r, c)]);
            }
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                uint32_t bf[4];
                const int nr = warp_n * 64 + nj * 16 + (lane & 15);
                const int nc = c0_u4 + (lane >> 4);
                ig_ldmatrix_x4(bf, &sB[buf][nr][ig_swz4(nr, nc)]);
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    ig_mma_m16n8k16_bf16(acc[mi][nj * 2 + 0], a_frag[mi], bf[0], bf[2], acc[mi][nj * 2 + 0]);
                    ig_mma_m16n8k16_bf16(acc[mi][nj * 2 + 1], a_frag[mi], bf[1], bf[3], acc[mi][nj * 2 + 1]);
                }
            }
        }
        __syncthreads();
        buf ^= 1;

        /* Advance tap counters for the next iteration. */
        if (++kb == k_blocks) { kb = 0; if (++kw == 3) { kw = 0; ++kh; } }
    }

    /* Fused epilogue: F32 bias + optional BF16 residual. */
    const int g = lane >> 2;          /* 0..7 */
    const int t2 = (lane & 3) << 1;   /* 0,2,4,6 */
    if constexpr (EmitGn) {
        /* K-21d: zero-atomic producer-fused GroupNorm-32 epilogue (Cout==128 -> gridDim.y==1, n0==0).
         * Reuse the dead sA buffer: 4*32 floats = 512 B each, total 1 KiB << 16 KiB sA. +0 B SMEM. */
        float* s_gn_s = reinterpret_cast<float*>(&sA[0][0][0]);
        float* s_gn_q = s_gn_s + 128;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            float gs = 0.0f, gq = 0.0f;   /* only 2 scalar accumulators live at once -> STACK:0 */
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int r0 = m0 + warp_m * 32 + mi * 16 + g;
                const int r1 = r0 + 8;
                const int co = n0 + warp_n * 64 + ni * 8 + t2;
                const float b0 = bias[co], b1 = bias[co + 1];
                if (r0 < m_pix) {
                    float f[2] = {acc[mi][ni][0] + b0, acc[mi][ni][1] + b1};
                    if (residual) {
                        const float2 rv = ld_bf16x2_f2(residual + (static_cast<int64_t>(y0) * W + r0) * Cout + co);
                        f[0] += rv.x; f[1] += rv.y;
                    }
                    st_f2_bf16x2(out + (static_cast<int64_t>(y0) * W + r0) * Cout + co, {f[0], f[1]});
                    const __nv_bfloat162 qh = __floats2bfloat162_rn(f[0], f[1]);
                    const float2 rf = __bfloat1622float2(qh);
                    gs += rf.x + rf.y;
                    gq += rf.x * rf.x + rf.y * rf.y;
                }
                if (r1 < m_pix) {
                    float f[2] = {acc[mi][ni][2] + b0, acc[mi][ni][3] + b1};
                    if (residual) {
                        const float2 rv = ld_bf16x2_f2(residual + (static_cast<int64_t>(y0) * W + r1) * Cout + co);
                        f[0] += rv.x; f[1] += rv.y;
                    }
                    st_f2_bf16x2(out + (static_cast<int64_t>(y0) * W + r1) * Cout + co, {f[0], f[1]});
                    const __nv_bfloat162 qh = __floats2bfloat162_rn(f[0], f[1]);
                    const float2 rf = __bfloat1622float2(qh);
                    gs += rf.x + rf.y;
                    gq += rf.x * rf.x + rf.y * rf.y;
                }
            }
            /* Fold pair {0,1}+{2,3} and {4,5}+{6,7}: 4 channels = 1 GN-32 group (128/32 = 4). */
            gs += __shfl_xor_sync(0xffffffffu, gs, 1);
            gq += __shfl_xor_sync(0xffffffffu, gq, 1);
            /* Fold all 8 rows g = 0..7. */
            gs += __shfl_xor_sync(0xffffffffu, gs, 4);
            gq += __shfl_xor_sync(0xffffffffu, gq, 4);
            gs += __shfl_xor_sync(0xffffffffu, gs, 8);
            gq += __shfl_xor_sync(0xffffffffu, gq, 8);
            gs += __shfl_xor_sync(0xffffffffu, gs, 16);
            gq += __shfl_xor_sync(0xffffffffu, gq, 16);
            if (lane == 0 || lane == 2) {
                const int grp = warp_n * 16 + ni * 2 + (lane >> 1);
                s_gn_s[warp_m * 32 + grp] = gs;
                s_gn_q[warp_m * 32 + grp] = gq;
            }
        }
        __syncthreads();
        if (warp == 0) {
            /* Fixed ascending sum across k = 0..3 -> deterministic. */
            float ts = ((s_gn_s[0 * 32 + lane] + s_gn_s[1 * 32 + lane]) + s_gn_s[2 * 32 + lane]) + s_gn_s[3 * 32 + lane];
            float tq = ((s_gn_q[0 * 32 + lane] + s_gn_q[1 * 32 + lane]) + s_gn_q[2 * 32 + lane]) + s_gn_q[3 * 32 + lane];
            const int64_t cta_id = static_cast<int64_t>(cta_base) + blockIdx.x;
            gn_sum_cta[cta_id * 32 + lane] = ts;
            gn_sq_cta[cta_id * 32 + lane] = tq;
        }
    } else {
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = m0 + warp_m * 32 + mi * 16 + g;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int co = n0 + warp_n * 64 + ni * 8 + t2;
                const float b0 = bias[co], b1 = bias[co + 1];
                if (r0 < m_pix) {
                    float f0[2] = {acc[mi][ni][0] + b0, acc[mi][ni][1] + b1};
                    if (residual) {
                        const float2 rv = ld_bf16x2_f2(residual + (static_cast<int64_t>(y0) * W + r0) * Cout + co);
                        f0[0] += rv.x; f0[1] += rv.y;
                    }
                    st_f2_bf16x2(out + (static_cast<int64_t>(y0) * W + r0) * Cout + co, {f0[0], f0[1]});
                }
                if (r1 < m_pix) {
                    float f1[2] = {acc[mi][ni][2] + b0, acc[mi][ni][3] + b1};
                    if (residual) {
                        const float2 rv = ld_bf16x2_f2(residual + (static_cast<int64_t>(y0) * W + r1) * Cout + co);
                        f1[0] += rv.x; f1[1] += rv.y;
                    }
                    st_f2_bf16x2(out + (static_cast<int64_t>(y0) * W + r1) * Cout + co, {f1[0], f1[1]});
                }
            }
        }
    }
}

__global__ void vae_add_bias_bf16_kernel(
    __nv_bfloat16* __restrict__ out,
    const float* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    int32_t npix, int32_t C)
{
    int64_t total = static_cast<int64_t>(npix) * C;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = idx; i < total; i += stride) {
        int32_t c = static_cast<int32_t>(i % C);
        float v = __bfloat162float(out[i]) + bias[c];
        if (residual) v += __bfloat162float(residual[i]);
        out[i] = __float2bfloat16(v);
    }
}

/* Extract padded [npix, 8] BF16 conv_out -> add bias[0..2] -> (v+1)*0.5 [optional clamp 0..1] -> F32 [npix, 3]. */
__global__ void vae_conv_out_rgb_kernel(
    const __nv_bfloat16* __restrict__ pad8,
    const float* __restrict__ bias3,
    float* __restrict__ rgb_f32,
    int32_t npix,
    int32_t clamp_rgb = 1)
{
    int64_t p = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= npix) return;
    const __nv_bfloat16* sp = pad8 + p * 8LL;
    float* dp = rgb_f32 + p * 3LL;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        float v = __bfloat162float(sp[c]) + bias3[c];
        v = (v + 1.0f) * 0.5f;
        dp[c] = (clamp_rgb != 0) ? fminf(fmaxf(v, 0.0f), 1.0f) : v;
    }
}

/* K-7: im2col-fallback conv_out variant writing packed rgb8 (bit-exact with f32 path + CPU nearbyintf). */
__global__ void vae_conv_out_rgb_u8_kernel(
    const __nv_bfloat16* __restrict__ pad8,
    const float* __restrict__ bias3,
    uint8_t* __restrict__ rgb_u8,
    int32_t npix)
{
    int64_t p = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= npix) return;
    const __nv_bfloat16* sp = pad8 + p * 8LL;
    uint8_t* dp = rgb_u8 + p * 3LL;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        float v = __bfloat162float(sp[c]) + bias3[c];
        v = (v + 1.0f) * 0.5f;
        v = fminf(fmaxf(v, 0.0f), 1.0f);
        int iv = __float2int_rn(v * 255.0f);
        if (iv < 0) iv = 0;
        if (iv > 255) iv = 255;
        dp[c] = static_cast<uint8_t>(iv);
    }
}

/* K-7: Direct fused GN+SiLU + 3x3 conv (Cin=128 -> Cout=3) -> rgb_f32 or rgb_u8. Zero im2col!
 * Block = 256 threads = 8 warps split-K BF16 Tensor Core (ig_mma_m16n8k16_bf16), 16 pixels/row,
 * sliding DR=32 consecutive output rows with 3-slot sIn ring buffer and 2-barrier double-buffered sRed. */
__global__ void vae_conv_out_3x3_direct_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ wgt,   /* [3][9*128] OHWI row-major */
    const float* __restrict__ bias3,
    const float* __restrict__ eff_s,         /* d_gn_eff_s [128] */
    const float* __restrict__ eff_b,         /* d_gn_eff_b [128] */
    float* __restrict__ rgb_f32,             /* [H, W, 3] (one of the two is null) */
    uint8_t* __restrict__ rgb_u8,            /* [H, W, 3] */
    int32_t H, int32_t W,
    int32_t clamp_rgb = 1)
{
    constexpr int DR = 32;                   /* output rows per block */
    constexpr int PIX = 16;                  /* output pixels per row */
    constexpr int kW = PIX + 2;              /* 18 input pixels (16 + 2 halo) */

    const int tid = threadIdx.x;
    const int warp = tid >> 5;               /* 0..7 */
    const int lane = tid & 31;
    const int gid = lane >> 2;               /* 0..7 */
    const int t4 = lane & 3;                 /* 0..3 */

    const int ox0 = blockIdx.x * PIX;
    const int oy0 = blockIdx.y * DR;

    /* Static SMEM: 19,648 B total. */
    __shared__ uint32_t sIn[3][8][kW][9];    /* ring rows x warps x pixels x (16 BF16 + 1 pad) */
    __shared__ float sEs[128], sEb[128];     /* GN affine, loaded once */
    __shared__ float sRed[2][8][16][3];      /* double-buffered warp reduction */

    /* Load GN affine once. */
    if (tid < 128) { sEs[tid] = eff_s[tid]; sEb[tid] = eff_b[tid]; }
    __syncthreads();   /* make sEs/sEb visible to ALL threads before load_row reads them (fixes NON-DET race) */

    /* Preload weight tiles into registers: wb0[9], wb1[9] (18 regs). ZERO sW SMEM. */
    uint32_t wb0[9], wb1[9];
    #pragma unroll
    for (int tap = 0; tap < 9; ++tap) {
        if (gid < 3) {
            const uint32_t* wp32 = reinterpret_cast<const uint32_t*>(
                wgt + static_cast<int64_t>(gid) * (9 * 128) + tap * 128 + warp * 16);
            wb0[tap] = wp32[t4];
            wb1[tap] = wp32[t4 + 4];
        } else {
            wb0[tap] = 0u;
            wb1[tap] = 0u;
        }
    }

    /* Load one global row iy into ring slot: kW sx x 16 sc, zero-pad OOB AFTER GN+SiLU. */
    auto load_row = [&](int iy, int slot) {
        for (int k = tid; k < kW * 16; k += 256) {
            const int sx = k >> 4;
            const int sc = k & 15;
            const int w_id = sc >> 1;
            const int half = sc & 1;
            const int ix = ox0 - 1 + sx;
            uint32_t p[4] = {0u, 0u, 0u, 0u};
            if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
                const uint4 u = *reinterpret_cast<const uint4*>(
                    x + (static_cast<int64_t>(iy) * W + ix) * 128 + sc * 8);
                __nv_bfloat16 vb[8], ob[8];
                memcpy(vb, &u, sizeof(u));
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int c = sc * 8 + j;
                    float v = fmaf(__bfloat162float(vb[j]), sEs[c], sEb[c]);
                    __nv_bfloat16 rb = __float2bfloat16(v);          /* BF16 round before SiLU (matches golden ref) */
                    ob[j] = __float2bfloat16(silu_f32(__bfloat162float(rb)));
                }
                memcpy(p, ob, 16);
            }
            uint32_t* dst = &sIn[slot][w_id][sx][half * 4];
            dst[0] = p[0]; dst[1] = p[1]; dst[2] = p[2]; dst[3] = p[3];
        }
    };

    const float b0_val = bias3[0], b1_val = bias3[1], b2_val = bias3[2];
    load_row(oy0 - 1, 0);
    load_row(oy0, 1);

    /* Outer dr loop NOT unrolled: keep code size compact and REG <= 64. */
    for (int dr = 0; dr < DR; ++dr) {
        const int oy = oy0 + dr;
        if (oy >= H) break;                  /* uniform across block: barrier-safe */
        load_row(oy + 1, (dr + 2) % 3);
        __syncthreads();                     /* sIn[(dr+2)%3] ready AND tid<16 done reading sRed[dr&1] from dr-2 */

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int kh = 0; kh < 3; ++kh) {
            const int slot = (dr + kh) % 3;
            #pragma unroll
            for (int kw = 0; kw < 3; ++kw) {
                const int tap = kh * 3 + kw;
                const int r0 = gid + kw;
                const int r1 = r0 + 8;
                uint32_t a[4] = {
                    sIn[slot][warp][r0][t4],
                    sIn[slot][warp][r1][t4],
                    sIn[slot][warp][r0][t4 + 4],
                    sIn[slot][warp][r1][t4 + 4]
                };
                ig_mma_m16n8k16_bf16(d, a, wb0[tap], wb1[tap], d);
            }
        }

        /* Write co=0,1,2 partials to sRed[rb]. */
        const int rb = dr & 1;
        if (t4 == 0) {
            sRed[rb][warp][gid][0] = d[0];
            sRed[rb][warp][gid][1] = d[1];
            sRed[rb][warp][gid + 8][0] = d[2];
            sRed[rb][warp][gid + 8][1] = d[3];
        } else if (t4 == 1) {
            sRed[rb][warp][gid][2] = d[0];
            sRed[rb][warp][gid + 8][2] = d[2];
        }
        __syncthreads();                     /* all warps done reading sIn[dr%3] AND writing sRed[rb] */

        /* tid < 16: fixed-order ascending warp sum, BF16 round before bias, clamp, store. */
        if (tid < 16) {
            const int ox = ox0 + tid;
            if (ox < W) {
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
                for (int w = 0; w < 8; ++w) {
                    s0 += sRed[rb][w][tid][0];
                    s1 += sRed[rb][w][tid][1];
                    s2 += sRed[rb][w][tid][2];
                }
                float r = (__bfloat162float(__float2bfloat16(s0)) + b0_val + 1.0f) * 0.5f;
                float g = (__bfloat162float(__float2bfloat16(s1)) + b1_val + 1.0f) * 0.5f;
                float b = (__bfloat162float(__float2bfloat16(s2)) + b2_val + 1.0f) * 0.5f;
                if (clamp_rgb != 0 || rgb_u8 != nullptr) {
                    r = fminf(fmaxf(r, 0.0f), 1.0f);
                    g = fminf(fmaxf(g, 0.0f), 1.0f);
                    b = fminf(fmaxf(b, 0.0f), 1.0f);
                }
                const int64_t p = static_cast<int64_t>(oy) * W + ox;
                if (rgb_u8 != nullptr) {
                    int ir = __float2int_rn(r * 255.0f), ig = __float2int_rn(g * 255.0f), ib = __float2int_rn(b * 255.0f);
                    if (ir < 0) ir = 0; if (ir > 255) ir = 255;
                    if (ig < 0) ig = 0; if (ig > 255) ig = 255;
                    if (ib < 0) ib = 0; if (ib > 255) ib = 255;
                    rgb_u8[p * 3 + 0] = static_cast<uint8_t>(ir);
                    rgb_u8[p * 3 + 1] = static_cast<uint8_t>(ig);
                    rgb_u8[p * 3 + 2] = static_cast<uint8_t>(ib);
                } else {
                    rgb_f32[p * 3 + 0] = r;
                    rgb_f32[p * 3 + 1] = g;
                    rgb_f32[p * 3 + 2] = b;
                }
            }
        }
    }
}

/* Online softmax step for mid.attn_1: S_f32 [qb, kb] -> P_bf16 [qb, kb] + update row_m/row_l/row_alpha. */
__global__ void vae_online_softmax_kernel(
    const float* __restrict__ S,
    __nv_bfloat16* __restrict__ P,
    float* __restrict__ row_m,
    float* __restrict__ row_l,
    float* __restrict__ row_alpha,
    int32_t qb, int32_t kb, float scale)
{
    int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= qb) return;
    const float* sr = S + static_cast<int64_t>(r) * kb;
    __nv_bfloat16* pr = P + static_cast<int64_t>(r) * kb;

    float lm = neg_inf_f32();
    for (int32_t j = threadIdx.x; j < kb; j += blockDim.x) {
        float v = sr[j] * scale;
        lm = fmaxf(lm, v);
    }
    lm = warp_max_f32(lm);
    __shared__ float sw[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) sw[warp] = lm;
    __syncthreads();
    __shared__ float s_new_m;
    if (warp == 0) {
        float bm = (lane < (blockDim.x >> 5)) ? sw[lane] : neg_inf_f32();
        bm = warp_max_f32(bm);
        if (lane == 0) {
            float old_m = row_m[r];
            float old_l = row_l[r];
            float nm = fmaxf(old_m, bm);
            s_new_m = nm;
            row_alpha[r] = (old_l > 0.0f && isfinite(nm)) ? expf(old_m - nm) : 0.0f;
            row_m[r] = nm;
        }
    }
    __syncthreads();
    float nm = s_new_m;

    float ls = 0.0f;
    for (int32_t j = threadIdx.x; j < kb; j += blockDim.x) {
        float e = isfinite(nm) ? expf(sr[j] * scale - nm) : 0.0f;
        ls += e;
        pr[j] = __float2bfloat16(e);
    }
    ls = warp_sum_f32(ls);
    if (lane == 0) sw[warp] = ls;
    __syncthreads();
    if (warp == 0) {
        float bs = (lane < (blockDim.x >> 5)) ? sw[lane] : 0.0f;
        bs = warp_sum_f32(bs);
        if (lane == 0) {
            row_l[r] = row_l[r] * row_alpha[r] + bs;
        }
    }
}

__global__ void vae_attn_init_rows_kernel(float* row_m, float* row_l, int32_t qb) {
    int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < qb) { row_m[i] = neg_inf_f32(); row_l[i] = 0.0f; }
}

__global__ void vae_attn_accum_kernel(
    float* __restrict__ o_acc,
    const float* __restrict__ o_tmp,
    const float* __restrict__ row_alpha,
    int32_t qb, int32_t D)
{
    /* K-11a: vectorized float4 path when D is a power-of-two multiple of 4 and both buffers 16B-aligned;
     * row index via shift (ctz_pow2_i32(D>>2)) -> ZERO 64-bit idx/D division. Scalar fallback otherwise. */
    const bool vec = (D > 0) && ((D & 3) == 0) && ((D & (D - 1)) == 0) &&
                     ((((uintptr_t)o_acc) | ((uintptr_t)o_tmp)) & 15u) == 0u;
    if (vec) {
        const int32_t sh = ctz_pow2_dev_i32(D >> 2);
        const int64_t total4 = static_cast<int64_t>(qb) * (D >> 2);
        const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx >= total4) return;
        const int32_t r = static_cast<int32_t>(idx >> sh);
        const float ra = row_alpha[r];
        const float4 a = reinterpret_cast<const float4*>(o_acc)[idx];
        const float4 t = reinterpret_cast<const float4*>(o_tmp)[idx];
        float4 o;
        o.x = a.x * ra + t.x; o.y = a.y * ra + t.y; o.z = a.z * ra + t.z; o.w = a.w * ra + t.w;
        reinterpret_cast<float4*>(o_acc)[idx] = o;
        return;
    }
    int64_t total = static_cast<int64_t>(qb) * D;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int32_t r = static_cast<int32_t>(idx / D);
    o_acc[idx] = o_acc[idx] * row_alpha[r] + o_tmp[idx];
}

__global__ void vae_attn_finalize_kernel(
    const float* __restrict__ o_acc,
    const float* __restrict__ row_l,
    __nv_bfloat16* __restrict__ out_bf16,
    int32_t qb, int32_t D)
{
    int64_t total = static_cast<int64_t>(qb) * D;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int32_t r = static_cast<int32_t>(idx / D);
    float inv_l = 1.0f / fmaxf(row_l[r], 1e-30f);
    out_bf16[idx] = __float2bfloat16(o_acc[idx] * inv_l);
}

/* ---- K-17a: overflow-proof scaled FP16 mid.attn_1 helpers ----
 * BF16 Q/K/V are amax-reduced on device (zero host sync), then converted in-place to
 * scaled FP16 so every FP16 C16F GEMM operand stays well inside +/-65504. */

/* Stage-1: fixed 128 CTAs x 256 threads grid-stride max|x| over BF16 -> d_amax_part[cta].
 * Zero atomicAdd: each CTA reduces via warp shuffle + shared, lane 0 owns its slot. */
__global__ void vae_bf16_amax_stage1_kernel(
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ d_amax_part,
    int64_t ne)
{
    const int32_t tid = threadIdx.x;
    float m = 0.0f;
    /* K-18a: uint4 fast path (8 bf16/thread, LDG.E.128). */
    if ((ne & 7) == 0 && (((uintptr_t)x & 15u) == 0u)) {
        const int64_t nv = ne >> 3;
        for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid; i < nv;
             i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
            const uint4 u = reinterpret_cast<const uint4*>(x)[i];
            const __nv_bfloat16_raw b[8] = {
                {static_cast<unsigned short>(u.x & 0xFFFFu)}, {static_cast<unsigned short>(u.x >> 16)},
                {static_cast<unsigned short>(u.y & 0xFFFFu)}, {static_cast<unsigned short>(u.y >> 16)},
                {static_cast<unsigned short>(u.z & 0xFFFFu)}, {static_cast<unsigned short>(u.z >> 16)},
                {static_cast<unsigned short>(u.w & 0xFFFFu)}, {static_cast<unsigned short>(u.w >> 16)} };
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float a = fabsf(__bfloat162float(__nv_bfloat16(b[k]))); if (isfinite(a)) m = fmaxf(m, a);
            }
        }
    } else {
        for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid; i < ne;
             i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
            float a = fabsf(__bfloat162float(x[i])); if (isfinite(a)) m = fmaxf(m, a);
        }
    }
    m = warp_max_f32(m);
    __shared__ float sw[8];
    const int32_t lane = tid & 31, warp = tid >> 5;
    if (lane == 0) sw[warp] = m;
    __syncthreads();
    if (warp == 0) {
        float bm = (lane < (blockDim.x >> 5)) ? sw[lane] : 0.0f;
        bm = warp_max_f32(bm);
        if (lane == 0) d_amax_part[blockIdx.x] = bm;
    }
}

/* Stage-2: single CTA reduces d_amax_part[128] -> scale = target_max / max(amax, eps). */
__global__ void vae_amax_reduce_scale_kernel(
    const float* __restrict__ d_amax_part,
    float* __restrict__ out_sc,
    float target_max)
{
    const int32_t tid = threadIdx.x;
    float m = (tid < 128) ? d_amax_part[tid] : 0.0f;
    m = warp_max_f32(m);
    __shared__ float sw[4];
    const int32_t lane = tid & 31, warp = tid >> 5;
    if (lane == 0) sw[warp] = m;
    __syncthreads();
    if (tid == 0) {
        float bm = fmaxf(fmaxf(sw[0], sw[1]), fmaxf(sw[2], sw[3]));
        out_sc[0] = (isfinite(bm) && bm > 1e-6f) ? (target_max / bm) : 1.0f;
    }
}

/* In-place BF16 -> scaled FP16: read 2B BF16, *scale, write 2B FP16 at same address. */
__global__ void vae_bf16_to_scaled_f16_inplace_kernel(
    uint16_t* __restrict__ buf,          /* BF16 bits in, FP16 bits out (in-place) */
    const float* __restrict__ sc,
    int64_t ne)
{
    const float s = sc[0];
    /* K-18a: uint4 fast path (8 bf16->8 f16 in-place, LDG/STG.E.128). */
    if ((ne & 7) == 0 && (((uintptr_t)buf & 15u) == 0u)) {
        const int64_t nv = ne >> 3;
        for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < nv;
             i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
            const uint4 u = reinterpret_cast<const uint4*>(buf)[i];
            const unsigned short b[8] = {
                static_cast<unsigned short>(u.x & 0xFFFFu), static_cast<unsigned short>(u.x >> 16),
                static_cast<unsigned short>(u.y & 0xFFFFu), static_cast<unsigned short>(u.y >> 16),
                static_cast<unsigned short>(u.z & 0xFFFFu), static_cast<unsigned short>(u.z >> 16),
                static_cast<unsigned short>(u.w & 0xFFFFu), static_cast<unsigned short>(u.w >> 16) };
            unsigned short hb[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint32_t uu = static_cast<uint32_t>(b[k]) << 16;   /* BF16 -> F32 bits */
                float f = 0.0f; memcpy(&f, &uu, 4);
                f *= s;
                if (isnan(f)) f = 0.0f;
                else if (!isfinite(f)) f = (f > 0.0f) ? 65504.0f : -65504.0f;
                else if (f > 65504.0f) f = 65504.0f; else if (f < -65504.0f) f = -65504.0f;
                hb[k] = __half_as_ushort(__float2half_rn(f));
            }
            uint4 ou;
            ou.x = static_cast<unsigned int>(hb[0]) | (static_cast<unsigned int>(hb[1]) << 16);
            ou.y = static_cast<unsigned int>(hb[2]) | (static_cast<unsigned int>(hb[3]) << 16);
            ou.z = static_cast<unsigned int>(hb[4]) | (static_cast<unsigned int>(hb[5]) << 16);
            ou.w = static_cast<unsigned int>(hb[6]) | (static_cast<unsigned int>(hb[7]) << 16);
            reinterpret_cast<uint4*>(buf)[i] = ou;
        }
        return;
    }
    /* K-17a bugfix: grid-stride loop (cblk capped at 4096; N*D up to 8,388,608) + finite clamp. */
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < ne;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        uint16_t b = buf[idx];
        uint32_t u = static_cast<uint32_t>(b) << 16;   /* BF16 -> F32 bits */
        float f = 0.0f; memcpy(&f, &u, 4);
        f *= s;
        if (isnan(f)) f = 0.0f;
        else if (!isfinite(f)) f = (f > 0.0f) ? 65504.0f : -65504.0f;
        else if (f > 65504.0f) f = 65504.0f; else if (f < -65504.0f) f = -65504.0f;
        __half h = __float2half_rn(f);
        uint16_t hb = __half_as_ushort(h);
        buf[idx] = hb;
    }
}

/* Online softmax step, FP16 variant: S_f16 [qb,kb] -> P_f16 [qb,kb] + row_m/row_l/row_alpha. */
__global__ void vae_online_softmax_f16_kernel(
    const __half* __restrict__ S,
    __half* __restrict__ P,
    float* __restrict__ row_m,
    float* __restrict__ row_l,
    float* __restrict__ row_alpha,
    int32_t qb, int32_t kb, float scale,
    const float* __restrict__ d_qsc, const float* __restrict__ d_ksc)
{
    int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= qb) return;
    /* K-17a bugfix: unscale Q*K^T by 1/(qsc*ksc) on device (zero host sync). */
    float denom = d_qsc[0] * d_ksc[0];
    const float eff_scale = (isfinite(denom) && denom > 0.0f) ? (scale / denom) : scale;
    const __half* sr = S + static_cast<int64_t>(r) * kb;
    __half* pr = P + static_cast<int64_t>(r) * kb;

    /* K-18a: uint4 fast path (8 elems/thread, LDG.E.128) when kb%8==0 and S/P 16B-aligned. */
    const bool vecF = ((kb & 7) == 0) && ((((uintptr_t)S | (uintptr_t)P) & 15u) == 0u);
    float lm = neg_inf_f32();
    if (vecF) {
        const int32_t nv = kb >> 3;
        for (int32_t j = threadIdx.x; j < nv; j += blockDim.x) {
            const uint4 u = reinterpret_cast<const uint4*>(sr)[j];
            const __half2_raw hr[4] = {
                {static_cast<unsigned short>(u.x & 0xFFFFu), static_cast<unsigned short>(u.x >> 16)},
                {static_cast<unsigned short>(u.y & 0xFFFFu), static_cast<unsigned short>(u.y >> 16)},
                {static_cast<unsigned short>(u.z & 0xFFFFu), static_cast<unsigned short>(u.z >> 16)},
                {static_cast<unsigned short>(u.w & 0xFFFFu), static_cast<unsigned short>(u.w >> 16)} };
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 f = __half22float2(__half2(hr[k]));
                lm = fmaxf(lm, fmaxf(f.x, f.y));
            }
        }
        if (lm > neg_inf_f32() && isfinite(lm)) lm *= eff_scale;   /* eff_scale > 0: scale once after max */
    } else {
        for (int32_t j = threadIdx.x; j < kb; j += blockDim.x) {
            float v = __half2float(sr[j]) * eff_scale;
            lm = fmaxf(lm, v);
        }
    }
    lm = warp_max_f32(lm);
    __shared__ float sw[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) sw[warp] = lm;
    __syncthreads();
    __shared__ float s_new_m;
    if (warp == 0) {
        float bm = (lane < (blockDim.x >> 5)) ? sw[lane] : neg_inf_f32();
        bm = warp_max_f32(bm);
        if (lane == 0) {
            float old_m = row_m[r];
            float old_l = row_l[r];
            float nm = fmaxf(old_m, bm);
            s_new_m = nm;
            row_alpha[r] = (old_l > 0.0f && isfinite(nm)) ? expf(old_m - nm) : 0.0f;
            row_m[r] = nm;
        }
    }
    __syncthreads();
    float nm = s_new_m;

    float ls = 0.0f;
    if (vecF) {
        const float kLog2E = 1.4426950408889634f;
        const float sc2 = eff_scale * kLog2E;
        const float nm2 = nm * kLog2E;
        const int32_t nv = kb >> 3;
        for (int32_t j = threadIdx.x; j < nv; j += blockDim.x) {
            const uint4 u = reinterpret_cast<const uint4*>(sr)[j];
            const __half2_raw hr[4] = {
                {static_cast<unsigned short>(u.x & 0xFFFFu), static_cast<unsigned short>(u.x >> 16)},
                {static_cast<unsigned short>(u.y & 0xFFFFu), static_cast<unsigned short>(u.y >> 16)},
                {static_cast<unsigned short>(u.z & 0xFFFFu), static_cast<unsigned short>(u.z >> 16)},
                {static_cast<unsigned short>(u.w & 0xFFFFu), static_cast<unsigned short>(u.w >> 16)} };
            const float v[8] = {
                __low2float(__half2(hr[0])), __high2float(__half2(hr[0])),
                __low2float(__half2(hr[1])), __high2float(__half2(hr[1])),
                __low2float(__half2(hr[2])), __high2float(__half2(hr[2])),
                __low2float(__half2(hr[3])), __high2float(__half2(hr[3])) };
            const float e[8] = {
                isfinite(nm) ? exp2f(fmaf(v[0], sc2, -nm2)) : 0.0f, isfinite(nm) ? exp2f(fmaf(v[1], sc2, -nm2)) : 0.0f,
                isfinite(nm) ? exp2f(fmaf(v[2], sc2, -nm2)) : 0.0f, isfinite(nm) ? exp2f(fmaf(v[3], sc2, -nm2)) : 0.0f,
                isfinite(nm) ? exp2f(fmaf(v[4], sc2, -nm2)) : 0.0f, isfinite(nm) ? exp2f(fmaf(v[5], sc2, -nm2)) : 0.0f,
                isfinite(nm) ? exp2f(fmaf(v[6], sc2, -nm2)) : 0.0f, isfinite(nm) ? exp2f(fmaf(v[7], sc2, -nm2)) : 0.0f };
            ls += e[0] + e[1] + e[2] + e[3] + e[4] + e[5] + e[6] + e[7];
            uint4 ou;
            __half2_raw o[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const __half2 h = __float22half2_rn(make_float2(e[2 * k], e[2 * k + 1]));
                o[k] = __half2_raw(h);
            }
            ou.x = static_cast<unsigned int>(o[0].x) | (static_cast<unsigned int>(o[0].y) << 16);
            ou.y = static_cast<unsigned int>(o[1].x) | (static_cast<unsigned int>(o[1].y) << 16);
            ou.z = static_cast<unsigned int>(o[2].x) | (static_cast<unsigned int>(o[2].y) << 16);
            ou.w = static_cast<unsigned int>(o[3].x) | (static_cast<unsigned int>(o[3].y) << 16);
            reinterpret_cast<uint4*>(pr)[j] = ou;
        }
    } else {
        for (int32_t j = threadIdx.x; j < kb; j += blockDim.x) {
            float e = isfinite(nm) ? expf(__half2float(sr[j]) * eff_scale - nm) : 0.0f;
            ls += e;
            pr[j] = __float2half_rn(e);
        }
    }
    ls = warp_sum_f32(ls);
    if (lane == 0) sw[warp] = ls;
    __syncthreads();
    if (warp == 0) {
        float bs = (lane < (blockDim.x >> 5)) ? sw[lane] : 0.0f;
        bs = warp_sum_f32(bs);
        if (lane == 0) {
            row_l[r] = row_l[r] * row_alpha[r] + bs;
        }
    }
}

/* Accumulate FP32 o_acc from FP16 o_tmp with row_alpha rescale (K-17a PV path). */
__global__ void vae_attn_accum_f16_kernel(
    float* __restrict__ o_acc,
    const __half* __restrict__ o_tmp,
    const float* __restrict__ row_alpha,
    int32_t qb, int32_t D)
{
    const bool vec = (D > 0) && ((D & 3) == 0) && ((D & (D - 1)) == 0) &&
                     ((((uintptr_t)o_acc) & 15u) == 0u) && ((((uintptr_t)o_tmp) & 7u) == 0u);
    if (vec) {
        const int32_t sh = ctz_pow2_dev_i32(D >> 2);
        const int64_t total4 = static_cast<int64_t>(qb) * (D >> 2);
        const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx >= total4) return;
        const int32_t r = static_cast<int32_t>(idx >> sh);
        const float ra = row_alpha[r];
        const float4 a = reinterpret_cast<const float4*>(o_acc)[idx];
        const uint2 t2 = reinterpret_cast<const uint2*>(o_tmp)[idx];
        __half2_raw hr0{static_cast<unsigned short>(t2.x & 0xFFFFu), static_cast<unsigned short>(t2.x >> 16)};
        __half2_raw hr1{static_cast<unsigned short>(t2.y & 0xFFFFu), static_cast<unsigned short>(t2.y >> 16)};
        __half2 h0(hr0), h1(hr1);
        float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        float4 o;
        o.x = a.x * ra + f0.x; o.y = a.y * ra + f0.y; o.z = a.z * ra + f1.x; o.w = a.w * ra + f1.y;
        reinterpret_cast<float4*>(o_acc)[idx] = o;
        return;
    }
    int64_t total = static_cast<int64_t>(qb) * D;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int32_t r = static_cast<int32_t>(idx / D);
    o_acc[idx] = o_acc[idx] * row_alpha[r] + __half2float(o_tmp[idx]);
}

/* Finalize scaled FP16 attention: FP32 o_acc / row_l -> BF16 out (K-17a). */
__global__ void vae_attn_finalize_scaled_kernel(
    const float* __restrict__ o_acc,
    const float* __restrict__ row_l,
    __nv_bfloat16* __restrict__ out_bf16,
    int32_t qb, int32_t D,
    const float* __restrict__ d_vsc)
{
    int64_t total = static_cast<int64_t>(qb) * D;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int32_t r = static_cast<int32_t>(idx / D);
    float inv_l = 1.0f / fmaxf(row_l[r], 1e-30f);
    /* K-17a bugfix: unscale O by 1/vsc on device (zero host sync). */
    float vs = d_vsc[0]; float inv_v = (isfinite(vs) && vs > 0.0f) ? (1.0f / vs) : 1.0f;
    out_bf16[idx] = __float2bfloat16(o_acc[idx] * inv_l * inv_v);
}

/* ---- Weight Structs ---- */
struct GnW {
    float* w = nullptr;
    float* b = nullptr;
    int32_t C = 0;
};

struct ConvW {
    __nv_bfloat16* w = nullptr; /* [Cout_pad, K] row-major (K=Cin for 1x1, 9*Cin OHWI for 3x3) */
    float* b = nullptr;         /* [Cout] F32 (separate bias-add path) */
    __nv_bfloat16* b_bf16 = nullptr; /* [Cout] BF16 (fused CUBLASLT_EPILOGUE_BIAS path) */
    int32_t c_out = 0;
    int32_t c_out_pad = 0;
    int32_t c_in = 0;
    int32_t ksz = 3;
};

struct ResBlockW {
    GnW norm1, norm2;
    ConvW conv1, conv2;
    bool has_shortcut = false;
    ConvW shortcut;
};

struct AttnBlockW {
    GnW norm;
    ConvW q, k, v, proj_out;
};

struct UpLevelW {
    ResBlockW block[3];
    bool has_upsample = false;
    ConvW upsample;
};

struct DownLevelW {
    ResBlockW block[2];
    bool has_downsample = false;
    ConvW downsample;
};

/* S0-b: tile descriptor supporting both border-clamped linear and toroidal circular tiling. */
struct VaeTileSpan {
    int32_t start;   /* latent start (may be negative for single wrapped halo tile) */
    int32_t len;     /* latent span length */
    int32_t fade_l;  /* left fade in latent units */
    int32_t fade_r;  /* right fade in latent units */
};

static std::vector<VaeTileSpan> make_tile_spans(int32_t total, int32_t tile, int32_t overlap, bool circular) {
    std::vector<VaeTileSpan> out;
    if (!circular) {
        std::vector<int32_t> starts;
        if (total <= tile) {
            starts.push_back(0);
        } else {
            int32_t stride = (tile - overlap > 0) ? (tile - overlap) : 1;
            for (int32_t s = 0; s < total - tile; s += stride) starts.push_back(s);
            if (starts.empty() || starts.back() + tile < total) starts.push_back(total - tile);
        }
        out.reserve(starts.size());
        for (size_t i = 0; i < starts.size(); ++i) {
            int32_t s = starts[i];
            int32_t e = (s + tile < total) ? (s + tile) : total;
            int32_t fl = (i > 0u) ? overlap : 0;
            int32_t fr = (i + 1u < starts.size()) ? overlap : 0;
            out.push_back(VaeTileSpan{s, e - s, fl, fr});
        }
        return out;
    }
    /* Circular toroidal axis: every edge pixel gets real modulo halo + uniform symmetric Hann fades. */
    if (total <= 1 || tile <= 1) {
        out.push_back(VaeTileSpan{0, total, 0, 0});
        return out;
    }
    int32_t ov = (overlap > 0) ? overlap : std::min(12, std::max(1, tile / 4));
    if (ov >= tile) ov = tile - 1;
    int32_t ov_eff = std::min(ov, std::max(1, total / 2));
    if (total + 2 * ov_eff <= tile) {
        out.push_back(VaeTileSpan{-ov_eff, total + 2 * ov_eff, ov_eff, ov_eff});
        return out;
    }
    int32_t len = (tile < total) ? tile : total;
    int32_t step = (len - ov_eff > 0) ? (len - ov_eff) : 1;
    int32_t nt = (total + step - 1) / step;
    if (nt < 2) nt = 2;
    out.reserve(static_cast<size_t>(nt));
    for (int32_t i = 0; i < nt; ++i) {
        int32_t s = static_cast<int32_t>((static_cast<int64_t>(i) * total) / nt);
        out.push_back(VaeTileSpan{s, len, ov_eff, ov_eff});
    }
    return out;
}

static inline uint16_t f32_to_f16_rn(float f) {
    uint32_t x = 0u;
    memcpy(&x, &f, 4u);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp  = (x >> 23) & 0xFFu;
    const uint32_t mant = x & 0x7FFFFFu;
    if (exp == 255u) {
        if (mant != 0u) return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13));
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    const int32_t hexp = static_cast<int32_t>(exp) - 127 + 15;
    if (hexp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (hexp <= 0) {
        if (hexp < -10) return static_cast<uint16_t>(sign);
        const uint32_t m = mant | 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - hexp);
        const uint32_t half_bit = 1u << (shift - 1u);
        const uint32_t rem_mask = (1u << shift) - 1u;
        uint32_t q = m >> shift;
        const uint32_t rem = m & rem_mask;
        if (rem > half_bit || (rem == half_bit && (q & 1u) != 0u)) ++q;
        return static_cast<uint16_t>(sign | q);
    }
    uint32_t q = (static_cast<uint32_t>(hexp) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u) != 0u)) ++q;
    return static_cast<uint16_t>(sign | q);
}

static inline int32_t pos_mod_i32(int32_t a, int32_t m) {
    int32_t r = a % m;
    return (r < 0) ? (r + m) : r;
}

/* Cached cuBLASLt BF16 GEMM (C/D either BF16 or F32, optional opA/opB, optional fused bias epilogue). */
struct VaeGemmKey {
    int32_t M, N, K, flags; /* bit0: out_f32, bit1: pv_mode (P@V), bit2: beta1, bit3: epilogue_bias, bit4/5: batch, bit6: fp16_c16f (K-17a) */
    bool operator==(const VaeGemmKey& o) const {
        return M == o.M && N == o.N && K == o.K && flags == o.flags;
    }
};
struct VaeGemmHash {
    size_t operator()(const VaeGemmKey& k) const {
        uint64_t h = static_cast<uint64_t>(k.M) * 0x9e3779b97f4a7c15ULL;
        h ^= static_cast<uint64_t>(k.N) * 0xbf58476d1ce4e5b9ULL;
        h ^= static_cast<uint64_t>(k.K) * 0x94d049bb133111ebULL;
        h ^= static_cast<uint64_t>(k.flags);
        return static_cast<size_t>(h ^ (h >> 30));
    }
};
/* Cached descriptor + layouts + best algo for one GEMM shape (destroyed with the engine). */
struct VaeCachedAlgo {
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr, layD = nullptr;
    cublasLtMatmulAlgo_t algo{};
    size_t ws_size = 0;
    bool fused_bias = false; /* CUBLASLT_EPILOGUE_BIAS heuristic succeeded */
};

static std::vector<int32_t> make_tile_starts(int32_t total, int32_t tile, int32_t overlap) {
    if (total <= tile) return {0};
    int32_t stride = tile - overlap;
    if (stride < 1) stride = 1;
    std::vector<int32_t> starts;
    for (int32_t s = 0; s < total - tile; s += stride) starts.push_back(s);
    if (starts.empty() || starts.back() + tile < total) starts.push_back(total - tile);
    return starts;
}

static std::vector<float> make_1d_hann_ramp(int32_t len, int32_t fade_l, int32_t fade_r) {
    std::vector<float> w(static_cast<size_t>(len), 1.0f);
    if (fade_l > 0) {
        int32_t fl = (fade_l < len) ? fade_l : len;
        for (int32_t i = 0; i < fl; ++i) {
            float t = (static_cast<float>(i) + 0.5f) / static_cast<float>(fade_l);
            float s = sinf(0.5f * kPiF * t);
            w[static_cast<size_t>(i)] = s * s;
        }
    }
    if (fade_r > 0) {
        int32_t fr = (fade_r < len) ? fade_r : len;
        for (int32_t i = 0; i < fr; ++i) {
            float t = (static_cast<float>(i) + 0.5f) / static_cast<float>(fade_r);
            float c = cosf(0.5f * kPiF * t);
            w[static_cast<size_t>(len - fade_r + i)] *= (c * c);
        }
    }
    return w;
}

static bool read_as_f32(const uint8_t* raw, const fdit::StTensorInfo& info, size_t n_elems, std::vector<float>& out) {
    uint64_t nb = info.end - info.begin;
    out.resize(n_elems);
    if (info.dtype == "F32") {
        if (nb != static_cast<uint64_t>(n_elems) * 4ULL) return false;
        memcpy(out.data(), raw + info.begin, n_elems * 4u);
        return true;
    }
    if (info.dtype == "BF16") {
        if (nb != static_cast<uint64_t>(n_elems) * 2ULL) return false;
        const uint8_t* p = raw + info.begin;
        for (size_t i = 0; i < n_elems; ++i) {
            uint16_t b = 0;
            memcpy(&b, p + i * 2u, 2u);
            uint32_t u = static_cast<uint32_t>(b) << 16;
            float f = 0.0f;
            memcpy(&f, &u, 4u);
            out[i] = f;
        }
        return true;
    }
    return false;
}

static inline uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, 4u);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u); /* NaN */
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

/* ---- K-13a: persistent cuBLASLt VAE autotune winner disk cache ----
 * Stores the heuristic INDEX (not raw algo bytes) keyed by a strict hardware/driver/CUDA
 * tuple so upgrades never load a stale algo. Atomic write; silently skips I/O on failure. */
static uint64_t vae_algo_sig(const cublasLtMatmulAlgo_t& a) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int i = 0; i < 8; ++i) { h ^= static_cast<uint64_t>(a.data[i]); h *= 0x100000001b3ULL; }
    return h;
}

#ifdef _WIN32
static std::wstring vae_utf8_to_wide(const std::string& s) {
    if (s.empty()) return std::wstring();
    int wl = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (wl <= 1) return std::wstring();
    std::wstring w(static_cast<size_t>(wl - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, &w[0], wl);
    return w;
}
static std::string vae_wide_to_utf8(const wchar_t* ws) {
    if (!ws || !*ws) return std::string();
    int ul = WideCharToMultiByte(CP_UTF8, 0, ws, -1, nullptr, 0, nullptr, nullptr);
    if (ul <= 1) return std::string();
    std::string u(static_cast<size_t>(ul - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, ws, -1, &u[0], ul, nullptr, nullptr);
    return u;
}
#endif

static FILE* vae_fopen_utf8(const std::string& path, const char* mode) {
#ifdef _WIN32
    std::wstring wp = vae_utf8_to_wide(path);
    std::wstring wm = vae_utf8_to_wide(mode);
    if (wp.empty() || wm.empty()) return nullptr;
    return _wfopen(wp.c_str(), wm.c_str());
#else
    return fopen(path.c_str(), mode);
#endif
}

static void vae_remove_utf8(const std::string& path) {
#ifdef _WIN32
    std::wstring wp = vae_utf8_to_wide(path);
    if (!wp.empty()) _wremove(wp.c_str());
#else
    remove(path.c_str());
#endif
}

static std::string vae_cache_path() {
#ifdef _WIN32
    const wchar_t* wenv = _wgetenv(L"FDIT_VAE_ALGO_CACHE");
    if (wenv) {
        std::string s = vae_wide_to_utf8(wenv);
        if (s.empty() || s == "0" || s == "off") return std::string(); /* explicit disable */
        return s;
    }
    const wchar_t* wla = _wgetenv(L"LOCALAPPDATA");
    std::string la = vae_wide_to_utf8(wla);
    if (la.empty()) return std::string();
    return la + "\\ferrite-dit\\vae_lt_v1.txt";
#else
    const char* env = std::getenv("FDIT_VAE_ALGO_CACHE");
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
    return base + "/ferrite-dit/vae_lt_v1.txt";
#endif
}

static void vae_mkdir_parents(const std::string& p) {
    for (size_t i = 1; i < p.size(); ++i) {
        if (p[i] == '/' || p[i] == '\\') {
            std::string d = p.substr(0, i);
#ifdef _WIN32
            if (d.size() == 2 && d[1] == ':') continue;
            std::wstring wd = vae_utf8_to_wide(d);
            if (!wd.empty()) _wmkdir(wd.c_str());
#else
            mkdir(d.c_str(), 0755);
#endif
        }
    }
}

static std::string vae_disk_key(int cc_maj, int cc_min, int smc, int batch, int M, int N, int K, int flags, int n_ret) {
    char buf[256];
    snprintf(buf, sizeof(buf), "FDIT_VAE_LT_V1_%d_%d_%d_%d_%d_%d_%d_%d_%d_%d_%d",
             cc_maj, cc_min, smc, (int)cublasLtGetVersion(), (int)CUDART_VERSION, batch, M, N, K, flags, n_ret);
    return std::string(buf);
}

/* Process-wide in-memory mirror of the disk cache: one fopen per path change so all ~15
 * batched shapes in a decode hit RAM. Tests switching FDIT_VAE_ALGO_CACHE mid-process always reload. */
static std::mutex g_vae_disk_mu;
static std::string g_vae_disk_loaded_path;
static std::unordered_map<std::string, std::pair<int, uint64_t>> g_vae_disk_map;

static void vae_disk_reload_locked(const std::string& path) {
    g_vae_disk_map.clear();
    FILE* f = vae_fopen_utf8(path, "rb");
    if (!f) { g_vae_disk_loaded_path = path; return; }
    char line[512], k[256];
    long idx = 0; unsigned long long sig = 0;
    int count = 0;
    while (fgets(line, sizeof(line), f)) {
        if (++count > 4096) break; /* cap parsed entries; reject malformed cleanly */
        if (sscanf(line, "%255s %ld %llx", k, &idx, &sig) == 3 && idx >= 0 && idx <= INT_MAX) {
            g_vae_disk_map[k] = {static_cast<int>(idx), static_cast<uint64_t>(sig)};
        }
    }
    fclose(f);
    g_vae_disk_loaded_path = path;
}

static bool vae_disk_load(const std::string& key, int& out_idx, uint64_t& out_sig) {
    const std::string path = vae_cache_path();
    if (path.empty()) return false;
    std::lock_guard<std::mutex> lk(g_vae_disk_mu);
    if (path != g_vae_disk_loaded_path) vae_disk_reload_locked(path); /* reload ONCE on path change */
    auto it = g_vae_disk_map.find(key);
    if (it == g_vae_disk_map.end()) return false;
    if (it->second.first < 0 || it->second.first > INT_MAX) return false;
    out_idx = it->second.first; out_sig = it->second.second;
    return true;
}

static bool vae_atomic_rename(const std::string& tmp, const std::string& dst) {
#ifdef _WIN32
    std::wstring wt = vae_utf8_to_wide(tmp);
    std::wstring wd = vae_utf8_to_wide(dst);
    if (wt.empty() || wd.empty()) return false;
    return MoveFileExW(wt.c_str(), wd.c_str(), MOVEFILE_REPLACE_EXISTING) != 0;
#else
    return rename(tmp.c_str(), dst.c_str()) == 0;
#endif
}

static void vae_disk_save(const std::string& key, int idx, uint64_t sig) {
    const std::string path = vae_cache_path();
    if (path.empty()) return;
    std::lock_guard<std::mutex> lk(g_vae_disk_mu);
    if (path != g_vae_disk_loaded_path) vae_disk_reload_locked(path);
    vae_mkdir_parents(path);

    /* Update in-memory map (cap 4096 or existing key). */
    if (g_vae_disk_map.size() < 4096u || g_vae_disk_map.count(key)) g_vae_disk_map[key] = {idx, sig};

    /* Merge existing valid lines from disk, dropping stale line for this key. */
    std::vector<std::string> lines;
    {
        FILE* f = vae_fopen_utf8(path, "rb");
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
    FILE* out = vae_fopen_utf8(tmp, "wb");
    if (!out) return;
    bool ok = true;
    for (const std::string& s : lines) { if (fprintf(out, "%s", s.c_str()) < 0) { ok = false; break; } }
    int ff = fflush(out); int fc = fclose(out); if (ff != 0 || fc != 0) ok = false;
    if (ok && vae_atomic_rename(tmp, path)) return;
    vae_remove_utf8(tmp); /* clean up temp file on failure */
}

} /* namespace */

/* K-14c: per-device one-time claim mask for the overlapped cuBLASLt warmup thread. */
static std::atomic<uint64_t> g_vae_lt_warmed_mask{0};

/* K-18a: hidden C++ helper (NOT FDIT_API!) for marking a device's LT warmup claimed. */
namespace fdit_detail {
#if defined(__GNUC__) || defined(__clang__)
__attribute__((visibility("hidden")))
#endif
void vae_mark_lt_warmed(int dev_id) {
    if (dev_id >= 0 && dev_id < 64) {
        g_vae_lt_warmed_mask.fetch_or(1ULL << dev_id, std::memory_order_release);
    }
}
} /* namespace fdit_detail */

/* K-14c: one-time cuBLASLt warmup body (runs on a background thread overlapped with the
 * Phase-2 weight transpose/H2D). Loads the BF16->BF16 (+bias) and BF16->F32 cubins lazily
 * so the first fdit_flux2_vae_decode_hann_rgb8 no longer pays ~88 ms of cold cubin loading.
 * Operands are zeroed non-overlapping 256B-aligned slices of the VAE's own lt_ws via
 * cudaMemsetAsync (values irrelevant, shapes drive cubin selection); sub-workspace = ws + 2 MiB .. end.
 * Returns true iff all 3 matmuls ran successfully. Never throws out of the loop body. */
static bool vae_lt_warmup(cublasLtHandle_t lt, void* ws, size_t ws_bytes) {
    if (!lt || !ws || ws_bytes < (4ULL << 20)) return false;
    char* base = reinterpret_cast<char*>(ws);
    void* A    = base;                 /* [0, 256 KiB)          */
    void* B    = base + (256u << 10);  /* [256 KiB, 512 KiB)    */
    void* C    = base + (512u << 10);  /* [512 KiB, 1 MiB)      */
    void* bias = base + (1024u << 10); /* [1 MiB, 1 MiB + 4 KiB) */
    void* sub_ws = base + (2u << 20);
    const size_t sub_ws_bytes = ws_bytes - (2u << 20);

    cudaStream_t wst = nullptr;
    if (cudaStreamCreateWithFlags(&wst, cudaStreamNonBlocking) != cudaSuccess) { (void)cudaGetLastError(); return false; }
    if (cudaMemsetAsync(base, 0, (1024u << 10) + 4096u, wst) != cudaSuccess) { cudaStreamDestroy(wst); (void)cudaGetLastError(); return false; }

    struct WC { int32_t M, N, K; bool out_f32, pv, bias, fp16; };
    const WC calls[4] = {
        { 256, 128, 128, false, false, true,  false },  /* BF16 -> BF16 + EPILOGUE_BIAS */
        { 256, 256, 512, true,  false, false, false },  /* BF16 -> F32 QK^T             */
        { 256, 512, 256, true,  true,  false, false },  /* BF16 -> F32 PV               */
        { 256, 128, 128, false, false, false, true  },  /* K-17a: FP16 -> FP16 C16F     */
    };

    /* K-19a: Arch-scoped warmup - skip unused entries based on compute capability. */
    int dev_id = 0;
    cudaGetDevice(&dev_id);
    int cc_maj = 0, cc_min = 0;
    cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, dev_id);
    cudaDeviceGetAttribute(&cc_min, cudaDevAttrComputeCapabilityMinor, dev_id);
    const bool is_fp16_arch = is_fp16_fast_arch(cc_maj, cc_min);

    bool all_ok = true;
    for (const WC& c : calls) {
        /* Skip BF16->F32 attn entries on fp16-fast arch unless env vars force them. */
        if (is_fp16_arch && c.out_f32) {
            const char* mid_fp16 = std::getenv("FDIT_VAE_MID_FP16");
            const char* wino_fp16 = std::getenv("FDIT_VAE_WINO_FP16");
            const char* conv_mode = std::getenv("FDIT_VAE_CONV_MODE");
            bool force_attn = (mid_fp16 && mid_fp16[0] == '0' && mid_fp16[1] == '\0') ||
                              (wino_fp16 && wino_fp16[0] == '0' && wino_fp16[1] == '\0') ||
                              (conv_mode && strcmp(conv_mode, "im2col") == 0);
            if (!force_attn) continue;
        }
        /* Skip FP16 C16F entry on datacenter arch. */
        if (!is_fp16_arch && c.fp16) continue;

        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr, layD = nullptr;
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulHeuristicResult_t hr{};
        int n_ret = 0;
        bool ok = false;
        cublasOperation_t opA = c.pv ? CUBLAS_OP_N : CUBLAS_OP_T;
        cublasOperation_t opB = CUBLAS_OP_N;
        cudaDataType_t dt_in  = c.fp16 ? CUDA_R_16F : CUDA_R_16BF;
        cudaDataType_t dt_out = c.fp16 ? CUDA_R_16F : (c.out_f32 ? CUDA_R_32F : CUDA_R_16BF);
        cublasComputeType_t ct = c.fp16 ? CUBLAS_COMPUTE_16F : CUBLAS_COMPUTE_32F;
        cudaDataType_t     stp = c.fp16 ? CUDA_R_16F : CUDA_R_32F;
        do {
            if (cublasLtMatmulDescCreate(&desc, ct, stp) != CUBLAS_STATUS_SUCCESS) break;
            if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA)) != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB)) != CUBLAS_STATUS_SUCCESS) break;
            if (c.bias) {
                cublasLtEpilogue_t ep = CUBLASLT_EPILOGUE_BIAS;
                cudaDataType_t bdt = CUDA_R_16BF;
                const void* bp = bias;
                if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep)) != CUBLAS_STATUS_SUCCESS ||
                    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bdt, sizeof(bdt)) != CUBLAS_STATUS_SUCCESS ||
                    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bp, sizeof(bp)) != CUBLAS_STATUS_SUCCESS) break;
            }
            cublasStatus_t ls = c.pv
                ? cublasLtMatrixLayoutCreate(&layA, dt_in, c.N, c.K, c.N)
                : cublasLtMatrixLayoutCreate(&layA, dt_in, c.K, c.N, c.K);
            if (ls != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatrixLayoutCreate(&layB, dt_in, c.K, c.M, c.K) != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatrixLayoutCreate(&layC, dt_out, c.N, c.M, c.N) != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatrixLayoutCreate(&layD, dt_out, c.N, c.M, c.N) != CUBLAS_STATUS_SUCCESS) break;
            if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) break;
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &sub_ws_bytes, sizeof(sub_ws_bytes));
            if (cublasLtMatmulAlgoGetHeuristic(lt, desc, layA, layB, layC, layD, pref, 1, &hr, &n_ret) != CUBLAS_STATUS_SUCCESS || n_ret <= 0) break;
            if (hr.state != CUBLAS_STATUS_SUCCESS || hr.workspaceSize > sub_ws_bytes) break;
            /* K-17a: FP16 warmup uses raw IEEE-754 binary16 bits (0x3c00=1.0h, 0x0000=0.0h) for MSVC+GCC portability. */
            const uint16_t ha_bits = 0x3c00u, hb_bits = 0x0000u;
            const float fa = 1.0f, fb = 0.0f;
            const void* pa = c.fp16 ? static_cast<const void*>(&ha_bits) : static_cast<const void*>(&fa);
            const void* pb = c.fp16 ? static_cast<const void*>(&hb_bits) : static_cast<const void*>(&fb);
            if (cublasLtMatmul(lt, desc, pa, A, layA, B, layB, pb, C, layC, C /*in-place D*/, layD,
                               &hr.algo, sub_ws, sub_ws_bytes, wst) != CUBLAS_STATUS_SUCCESS) break;
            ok = true;
        } while (false);
        /* Destroy pref/layA/layB/layC/layD/desc on every path (0 B leak). */
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (layA) cublasLtMatrixLayoutDestroy(layA);
        if (layB) cublasLtMatrixLayoutDestroy(layB);
        if (layC) cublasLtMatrixLayoutDestroy(layC);
        if (layD) cublasLtMatrixLayoutDestroy(layD);
        if (desc) cublasLtMatmulDescDestroy(desc);
        if (!ok) all_ok = false;
    }
    if (cudaStreamSynchronize(wst) != cudaSuccess) all_ok = false;
    cudaStreamDestroy(wst);
    (void)cudaGetLastError();   /* clear any non-fatal CUDA error inside warmup */
    return all_ok;
}

/* Wave FD-W33c raw-32ch decoder front end: FP32 NCHW [32, th, tw] tile of already-denormalized
 * latents (e.g. fdit_ideogram46_unpack_out_latent_f32 output) -> BF16 NHWC [th, tw, 32]. Skips
 * bn_mean/bn_std de-normalization AND the 2x2 unpatchify entirely (Ideogram 4.6's VAE stores
 * bn.* in (pi,pj,c) order while FLUX.2 stores (c,pi,pj), so unpacking to raw [32, lh, lw] first
 * gives exact 0-ULP parity on ideogram46_vae_bf16.safetensors!). */
static __global__ void vae_raw32_f32_to_bf16_nhwc_kernel(
    const float* __restrict__ z_nchw,
    __nv_bfloat16* __restrict__ out_nhwc,
    int32_t th, int32_t tw)
{
    const int64_t total = static_cast<int64_t>(th) * tw * 32LL;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int32_t c = static_cast<int32_t>(idx & 31LL);
    const int64_t pix = idx >> 5;
    const int32_t y = static_cast<int32_t>(pix / tw);
    const int32_t x = static_cast<int32_t>(pix - static_cast<int64_t>(y) * tw);
    out_nhwc[pix * 32LL + c] = __float2bfloat16(z_nchw[(static_cast<int64_t>(c) * th + y) * tw + x]);
}

/* Wave FD-W33c: strided sub-tile extract from a device FP32 NCHW [32, lat_h, lat_w] latent into
 * a tile-local FP32 NCHW [32, th, tw] staging buffer (d_z_tile reinterpreted as float*). */
static __global__ void vae_extract_raw32_f32_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int32_t lat_h, int32_t lat_w,
    int32_t y0, int32_t x0, int32_t sy, int32_t sx,
    int32_t th, int32_t tw)
{
    const int64_t tplane = static_cast<int64_t>(th) * tw;
    const int64_t total = 32LL * tplane;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int32_t c = static_cast<int32_t>(idx / tplane);
    const int64_t rem = idx - static_cast<int64_t>(c) * tplane;
    const int32_t y = static_cast<int32_t>(rem / tw);
    const int32_t x = static_cast<int32_t>(rem - static_cast<int64_t>(y) * tw);
    dst[idx] = src[(static_cast<int64_t>(c) * lat_h + (y0 + y * sy)) * lat_w + (x0 + x * sx)];
}

struct FditFlux2Vae {
    cublasLtHandle_t lt = nullptr;
    void* lt_ws = nullptr;
    size_t lt_ws_bytes = 8ULL << 20; /* 8 MiB cuBLASLt workspace */
    /* K-14c: overlapped one-time cuBLASLt warmup thread (joined in ~FditFlux2Vae as the very
     * first line and on the happy path of fdit_flux2_vae_create before load_ms is recorded). */
    std::thread lt_warmup_thread;
    std::unordered_map<VaeGemmKey, VaeCachedAlgo, VaeGemmHash> algo_cache;
    uint64_t algo_cache_clears = 0;

    /* W-4: Per-tile CUDA Graph cache (max 8 entries, LRU eviction; destroyed in free_scratch / dtor). */
    static constexpr int kTileGraphCacheSize = 8;
    struct TileGraphKey {
        int32_t th = 0;
        int32_t tw = 0;
        int32_t gn_mode = 0;
        uint32_t gn_alpha_bits = 0;
        int32_t need_rgb = 0;
        int32_t has_rgb8_out = 0;
        uintptr_t rgb8_out_ptr = 0;
        uint32_t env_sig = 0;
        bool operator==(const TileGraphKey& o) const {
            return th == o.th && tw == o.tw && gn_mode == o.gn_mode &&
                   gn_alpha_bits == o.gn_alpha_bits && need_rgb == o.need_rgb &&
                   has_rgb8_out == o.has_rgb8_out && rgb8_out_ptr == o.rgb8_out_ptr &&
                   env_sig == o.env_sig;
        }
    };
    struct TileGraphEntry {
        bool occupied = false;
        TileGraphKey key{};
        bool warmed = false;
        bool capture_failed = false;
        cudaGraphExec_t exec = nullptr;
        uint64_t last_use = 0;
    };
    TileGraphEntry tile_graphs[kTileGraphCacheSize]{};
    uint64_t tile_graph_lru = 0;
    cudaStream_t graph_stream = nullptr;
    cudaEvent_t  graph_sync_ev = nullptr;

    void free_tile_graphs() {
        bool any_exec = false;
        for (int i = 0; i < kTileGraphCacheSize; ++i) {
            if (tile_graphs[i].exec) { any_exec = true; break; }
        }
        if (any_exec && graph_stream) {
            (void)cudaStreamSynchronize(graph_stream);
        }
        for (int i = 0; i < kTileGraphCacheSize; ++i) {
            if (tile_graphs[i].exec) {
                (void)cudaGraphExecDestroy(tile_graphs[i].exec);
                tile_graphs[i].exec = nullptr;
            }
            tile_graphs[i].occupied = false;
            tile_graphs[i].warmed = false;
            tile_graphs[i].capture_failed = false;
            tile_graphs[i].last_use = 0;
            tile_graphs[i].key = TileGraphKey{};
        }
        tile_graph_lru = 0;
        if (graph_stream) {
            (void)cudaStreamSynchronize(graph_stream);
            (void)cudaStreamDestroy(graph_stream);
            graph_stream = nullptr;
        }
        if (graph_sync_ev) {
            (void)cudaEventDestroy(graph_sync_ev);
            graph_sync_ev = nullptr;
        }
    }

    std::vector<void*> weight_allocs;
    size_t weights_bytes = 0;

    float* d_bn_mean = nullptr; /* [128] */
    float* d_bn_std  = nullptr; /* [128] */
    /* Wave FD-W7a1: FLUX.1 / Z-Image-Turbo 16-ch VAE (no bn.*, decoder.conv_in [512,16,3,3]). */
    bool    is_flux1_16ch      = false;
    int32_t z_channels         = 128;   /* latent channels: 128 (FLUX.2 packed) | 16 (FLUX.1) */
    float   scaling_factor     = kFlux1Scaling;
    float   shift_factor       = kFlux1Shift;
    bool    has_post_quant_conv = true;  /* decoder post_quant_conv: optional in ae.safetensors */
    bool    has_enc_quant_conv  = true;  /* encoder quant_conv: optional in ae.safetensors */
    ConvW post_quant_conv;      /* 32 -> 32, 1x1 (FLUX.2) | C -> C, 1x1 (FLUX.1, optional) */
    ConvW conv_in;              /* 32 -> 512, 3x3 (FLUX.2) | 16 -> 512, 3x3 (FLUX.1) */
    ResBlockW mid_b1;           /* 512 -> 512 */
    AttnBlockW mid_attn;        /* 512 */
    ResBlockW mid_b2;           /* 512 -> 512 */
    UpLevelW up[4];             /* up[3], up[2], up[1], up[0] */
    GnW norm_out;               /* 128 */
    ConvW conv_out;             /* 128 -> 3 (padded to 8), 3x3 */

    /* S0-b: Lazily-loaded FLUX.2 VAE encoder weights (~69 MiB BF16; 0 B in decode-only mode!). */
    std::string model_path;
    bool encoder_loaded = false;
    std::vector<void*> enc_weight_allocs;
    size_t enc_weights_bytes = 0;
    ConvW enc_conv_in;          /* 3 (padded to 8) -> 128, 3x3 */
    DownLevelW enc_down[4];     /* down[0..3], 2 resblocks each, down[0..2] have stride-2 conv */
    ResBlockW enc_mid_b1;       /* 512 -> 512 */
    AttnBlockW enc_mid_attn;    /* 512 */
    ResBlockW enc_mid_b2;       /* 512 -> 512 */
    GnW enc_norm_out;           /* 512 */
    ConvW enc_conv_out;         /* 512 -> 64, 3x3 */
    ConvW enc_quant_conv;       /* 64 -> 64, 1x1 */
    FditFlux2VaeExtStats ext_stats{};
    int32_t despike_enable = 0;
    FditVaeDespikeConfig despike_cfg{};

    void free_encoder_weights() {
        for (void* p : enc_weight_allocs) cudaFree(p);
        enc_weight_allocs.clear();
        enc_weights_bytes = 0;
        encoder_loaded = false;
        enc_conv_in = ConvW{};
        for (int i = 0; i < 4; ++i) enc_down[i] = DownLevelW{};
        enc_mid_b1 = ResBlockW{};
        enc_mid_attn = AttnBlockW{};
        enc_mid_b2 = ResBlockW{};
        enc_norm_out = GnW{};
        enc_conv_out = ConvW{};
        enc_quant_conv = ConvW{};
        has_enc_quant_conv = true;
        ext_stats.enc_weights_vram_bytes = 0;
        ext_stats.encoder_loaded = 0;
    }

    /* Fixed tiny GroupNorm stats buffers (~16 KiB) */
    float* d_gn_sum = nullptr;      /* [32] */
    float* d_gn_var = nullptr;      /* [32] */
    float* d_gn_eff_s = nullptr;    /* [512] */
    float* d_gn_eff_b = nullptr;    /* [512] */
    float* d_gn_gmean = nullptr;    /* [30 * 32] */
    float* d_gn_gvar  = nullptr;    /* [30 * 32] */
    double* d_gn_psum = nullptr;    /* [128 * 32] per-slice partial sums (deterministic GN) */
    double* d_gn_psq  = nullptr;    /* [128 * 32] per-slice partial sum-of-squares */

    /* Reusable tile activation scratch */
    size_t cap_pix = 0;     /* max (th*16) * (tw*16) */
    size_t cap_z_elems = 0; /* max 128 * th * tw */
    size_t im2col_bytes = 0;
    size_t scratch_bytes = 0;
    /* K-18a: byte sizes of d_buf_a / d_buf_b (tail-slab borrowing, +0.0 MiB VRAM). */
    size_t buf_a_bytes = 0;
    size_t buf_b_bytes = 0;
    /* K-20a: byte size of d_rgb_tile (GN stats buffer candidate, +0.0 MiB VRAM). */
    size_t rgb_tile_bytes = 0;
    /* K-20a: cached producer-fused GroupNorm-32 stats descriptor (zero-atomic, deterministic). */
    const void* gn_stat_ptr = nullptr;   /* tensor whose per-CTA sums are cached */
    int32_t gn_stat_H = 0, gn_stat_W = 0, gn_stat_C = 0, gn_stat_nctas = 0;
    const float* gn_stat_sum = nullptr;  /* [nctas, 32] */
    const float* gn_stat_sq  = nullptr;  /* [nctas, 32] */
    void clear_gn_stat() { gn_stat_ptr = nullptr; gn_stat_nctas = 0; gn_stat_sum = nullptr; gn_stat_sq = nullptr; }
    /* K-20a: prior tile's async d_rgb_tile D2H event (waited before reusing d_rgb_tile as GN buffer). */
    cudaEvent_t pending_rgb_ev = nullptr;
    __nv_bfloat16* d_buf_a = nullptr;  /* cap_pix * 256 * 2 (512M @ tile=64, 288M @ tile=48) */
    __nv_bfloat16* d_buf_b = nullptr;  /* cap_pix * 128 * 2 (256M @ tile=64, 144M @ tile=48) */
    uint8_t*       d_im2col = nullptr; /* L2-adaptive 24 MiB (<40 MiB L2) / 48 MiB (>=40 MiB L2) chunked norm-slab + im2col / online-softmax */
    __nv_bfloat16* d_z_tile = nullptr; /* [128, th, tw] */
    float*         d_rgb_tile = nullptr; /* [cap_pix, 3] F32 (12M @ tile=64, 6.75M @ tile=48) */

    FditFlux2VaeStats stats{};

    /* K-10a: per-instance compute-capability major (8 = Ampere/A100 sm_80, >=12 = Blackwell sm_120).
     * Initialized once in fdit_flux2_vae_create via cudaGetDevice + cudaDeviceGetAttribute; per-instance
     * so multi-GPU is safe. Drives the per-arch auto 128->128 conv routing in run_conv3x3. */
    int32_t cc_major = 8;
    int32_t cc_minor = 0;   /* K-13a: compute-capability minor for disk cache key. */
    int32_t sm_count = 0;   /* K-13a: SM count for disk cache key. */

    /* K-10a: lazily-allocated host/stream helpers for overlapped multi-tile pinned D2H + async Hann blend.
     * Cleanly destroyed in free_scratch() / ~FditFlux2Vae() (0 B GPU/host leak!). */
    cudaStream_t d2h_stream = nullptr;                  /* cudaStreamNonBlocking */
    cudaEvent_t ev_tile_ready = nullptr;                /* cudaEventDisableTiming */
    cudaEvent_t ev_d2h_done[2] = {nullptr, nullptr};    /* cudaEventDisableTiming */
    float* h_pin_rgb[2] = {nullptr, nullptr};           /* cudaHostAlloc pinned (pageable malloc fallback) */
    bool h_pin_is_pinned[2] = {false, false};
    size_t h_pin_cap_floats = 0;                        /* max_tile_pix * 3 per slot */

    void free_host_helpers() {
        if (d2h_stream) { (void)cudaStreamSynchronize(d2h_stream); cudaStreamDestroy(d2h_stream);   d2h_stream = nullptr; }
        if (ev_tile_ready){ cudaEventDestroy(ev_tile_ready); ev_tile_ready = nullptr; }
        for (int i = 0; i < 2; ++i) {
            if (ev_d2h_done[i]) { cudaEventDestroy(ev_d2h_done[i]); ev_d2h_done[i] = nullptr; }
            if (h_pin_rgb[i]) {
                if (h_pin_is_pinned[i]) cudaFreeHost(h_pin_rgb[i]);
                else std::free(h_pin_rgb[i]);
                h_pin_rgb[i] = nullptr; h_pin_is_pinned[i] = false;
            }
        }
        h_pin_cap_floats = 0;
    }

    bool ensure_host_helpers(size_t max_tile_pix) {
        size_t need = max_tile_pix * 3u;
        if (d2h_stream != nullptr && need <= h_pin_cap_floats) return true;
        free_host_helpers();
        if (cudaStreamCreateWithFlags(&d2h_stream, cudaStreamNonBlocking) != cudaSuccess) { free_host_helpers(); return false; }
        if (cudaEventCreateWithFlags(&ev_tile_ready, cudaEventDisableTiming) != cudaSuccess) { free_host_helpers(); return false; }
        for (int i = 0; i < 2; ++i) {
            if (cudaEventCreateWithFlags(&ev_d2h_done[i], cudaEventDisableTiming) != cudaSuccess) { free_host_helpers(); return false; }
            void* p = nullptr;
            if (cudaHostAlloc(&p, need * sizeof(float), cudaHostAllocDefault) == cudaSuccess) {
                h_pin_rgb[i] = static_cast<float*>(p); h_pin_is_pinned[i] = true;
            } else {
                p = std::malloc(need * sizeof(float));
                if (!p) { free_host_helpers(); return false; }
                h_pin_rgb[i] = static_cast<float*>(p); h_pin_is_pinned[i] = false;
            }
        }
        h_pin_cap_floats = need;
        return true;
    }

    void free_scratch() {
        free_tile_graphs(); /* W-4: destroy cached tile graphs before freeing/reallocating scratch ptrs */
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_buf_a); cf(d_buf_b); cf(d_im2col); cf(d_z_tile); cf(d_rgb_tile);
        cap_pix = 0; cap_z_elems = 0; im2col_bytes = 0; scratch_bytes = 0;
        buf_a_bytes = 0; buf_b_bytes = 0;   /* K-18a */
        rgb_tile_bytes = 0; clear_gn_stat(); pending_rgb_ev = nullptr; /* K-20a */
        free_host_helpers();   /* K-10a: 0 B GPU/host leak on scratch teardown */
    }

    bool ensure_scratch(int32_t max_th, int32_t max_tw) {
        /* Wave FD-W7a1: FLUX.1 16-ch pixel tiles are th*8 x tw*8 (spatial scale 8x); FLUX.2 keeps 16x. */
        const size_t px_scale = is_flux1_16ch ? 8u : 16u;
        size_t need_pix = static_cast<size_t>(max_th) * px_scale * static_cast<size_t>(max_tw) * px_scale;
        size_t need_z = static_cast<size_t>(z_channels) * static_cast<size_t>(max_th) * static_cast<size_t>(max_tw);
        /* Need enough im2col for at least 1 row of up.0 (W=scale*tw, Cin=256) or up.1 (W=scale*tw/2, Cin=512),
         * plus 3 halo rows, and >= 16 MiB for online-softmax mid.attn_1 (512x4096 F32/BF16 tiles). */
        size_t w_full = static_cast<size_t>(max_tw) * px_scale;
        size_t min_col_up0 = align_up(3u * w_full * 256u * 2u) + align_up(w_full * 9u * 256u * 2u);
        size_t min_col_up1 = align_up(3u * (w_full / 2u) * 512u * 2u) + align_up((w_full / 2u) * 9u * 512u * 2u);
        /* Query active device L2 once; safe fallback to 24 MiB on any CUDA error. */
        static const size_t need_im2col_base = [] {
            int dev = 0, l2 = 0;
            if (cudaGetDevice(&dev) != cudaSuccess) return (size_t)(24ULL << 20);
            if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) != cudaSuccess) return (size_t)(24ULL << 20);
            return default_im2col_cap_bytes(l2);
        }();
        size_t need_im2col = need_im2col_base;
        if (min_col_up0 > need_im2col) need_im2col = align_up(min_col_up0, 1ULL << 20);
        if (min_col_up1 > need_im2col) need_im2col = align_up(min_col_up1, 1ULL << 20);

        if (need_pix <= cap_pix && need_z <= cap_z_elems && need_im2col <= im2col_bytes) return true;
        free_scratch();
        size_t ba = align_up(need_pix * 256u * 2u);
        size_t bb = align_up(need_pix * 128u * 2u);
        size_t zb = align_up(need_z * 2u);
        size_t rb = align_up(need_pix * 3u * sizeof(float));
        bool ok =
            (cudaMalloc(&d_buf_a, ba) == cudaSuccess) &&
            (cudaMalloc(&d_buf_b, bb) == cudaSuccess) &&
            (cudaMalloc(&d_im2col, need_im2col) == cudaSuccess) &&
            (cudaMalloc(&d_z_tile, zb) == cudaSuccess) &&
            (cudaMalloc(&d_rgb_tile, rb) == cudaSuccess);
        if (!ok) { free_scratch(); return false; }
        cap_pix = need_pix;
        cap_z_elems = need_z;
        im2col_bytes = need_im2col;
        buf_a_bytes = ba;   /* K-18a: tail-slab bookkeeping (+0.0 MiB VRAM) */
        buf_b_bytes = bb;
        rgb_tile_bytes = rb;   /* K-20a: GN stats buffer candidate size */
        scratch_bytes = ba + bb + need_im2col + zb + rb + lt_ws_bytes;
        return true;
    }

    /* K-18a: mathematically airtight tail-slab picker using uintptr_t total ordering (no UB
     * on unrelated pointer comparisons). Borrows dead tail bytes of d_buf_a/d_buf_b (+0 MiB VRAM). */
    struct TailSlab { uint8_t* base; size_t cap; };
    TailSlab pick_disjoint_tail_slab(const void* p0, size_t n0, const void* p1, size_t n1,
                                     const void* p2, size_t n2, size_t want_bytes,
                                     const void* p3 = nullptr, size_t n3 = 0) {
        const void* ops[4] = { p0, p1, p2, p3 };
        const size_t osz[4] = { n0, n1, n2, n3 };
        struct Cand { void* base; size_t bytes; };
        const Cand cands[2] = { { d_buf_a, buf_a_bytes }, { d_buf_b, buf_b_bytes } };
        for (const Cand& c : cands) {
            if (c.base == nullptr || c.bytes == 0 || want_bytes > c.bytes) continue;
            const uintptr_t blo = reinterpret_cast<uintptr_t>(c.base);
            if (c.bytes > UINTPTR_MAX - blo) continue;
            const uintptr_t bhi = blo + c.bytes;
            uintptr_t used_end = blo;
            bool bad_op = false;
            for (int i = 0; i < 4; ++i) {
                if (ops[i] == nullptr || osz[i] == 0) continue;
                const uintptr_t plo = reinterpret_cast<uintptr_t>(ops[i]);
                if (osz[i] > UINTPTR_MAX - plo) { bad_op = true; break; }
                const uintptr_t phi = plo + osz[i];
                if (plo < bhi && phi > blo) {
                    const uintptr_t e = (phi < bhi) ? phi : bhi;
                    if (e > used_end) used_end = e;
                }
            }
            if (bad_op) continue;
            const size_t used_aligned = align_up(static_cast<size_t>(used_end - blo));
            if (used_aligned >= c.bytes || (c.bytes - used_aligned) < want_bytes) continue;
            const uintptr_t tail_lo = blo + used_aligned;
            const uintptr_t tail_hi = tail_lo + want_bytes;
            bool clash = false;
            for (int i = 0; i < 4; ++i) {
                if (ops[i] == nullptr || osz[i] == 0) continue;
                const uintptr_t plo = reinterpret_cast<uintptr_t>(ops[i]);
                const uintptr_t phi = plo + osz[i];
                if (plo < tail_hi && phi > tail_lo) { clash = true; break; }
            }
            if (!clash) return TailSlab{ static_cast<uint8_t*>(c.base) + used_aligned, want_bytes };
        }
        return TailSlab{ d_im2col, im2col_bytes };
    }

    /* K-20a: allocate a disjoint slab for producer-fused GN per-CTA partials (+0.0 MiB VRAM).
     * Prefers dead tails of d_buf_a/d_buf_b (protecting the given live ranges); falls back to the
     * unused d_rgb_tile only when no tail fits and need_bytes <= rgb_tile_bytes, consuming
     * pending_rgb_ev first so the prior tile's async d_rgb_tile D2H finishes with 0 stall overlap.
     * Returns nullptr when no buffer fits -> caller skips GN emission (falls back to coalesced stats). */
    uint8_t* try_alloc_gn_slab(size_t need_bytes, const void* p0, size_t n0, const void* p1, size_t n1,
                               const void* p2, size_t n2, cudaStream_t stream) {
        if (need_bytes == 0 || d_buf_a == nullptr) return nullptr;
        TailSlab ts = pick_disjoint_tail_slab(p0, n0, p1, n1, p2, n2, need_bytes);
        if (ts.base != nullptr && ts.base != d_im2col && ts.cap >= need_bytes) return ts.base;
        if (d_rgb_tile != nullptr && need_bytes <= rgb_tile_bytes) {
            if (pending_rgb_ev != nullptr) {
                if (cudaStreamWaitEvent(stream, pending_rgb_ev, 0) != cudaSuccess) return nullptr;
                pending_rgb_ev = nullptr;
            }
            return reinterpret_cast<uint8_t*>(d_rgb_tile);
        }
        return nullptr;
    }

    /* Row-major D[M, N] = X[M, K] @ W[N, K]^T (when pv_mode==false)
     * or        D[M, N] = X[M, K] @ V[K, N]   (when pv_mode==true, for mid.attn_1 P @ V!). */
    /* Destroy every non-null cached cuBLASLt handle (0 B leak on eviction/teardown). */
    void destroy_cached_algo(VaeCachedAlgo& s) {
        if (s.layD) cublasLtMatrixLayoutDestroy(s.layD);
        if (s.layC) cublasLtMatrixLayoutDestroy(s.layC);
        if (s.layB) cublasLtMatrixLayoutDestroy(s.layB);
        if (s.layA) cublasLtMatrixLayoutDestroy(s.layA);
        if (s.desc) cublasLtMatmulDescDestroy(s.desc);
        s.layD = s.layC = s.layB = s.layA = nullptr;
        s.desc = nullptr;
    }

    void cleanup_algo_cache() {
        for (auto& kv : algo_cache) destroy_cached_algo(kv.second);
        algo_cache.clear();
        ++algo_cache_clears;
    }

    /* Row-major D[M, N] = X[M, K] @ W[N, K]^T (pv_mode==false) or X[M, K] @ V[K, N] (pv_mode==true).
     * Optional fused BF16 bias epilogue; returns bias_applied so callers can skip the fallback kernel.
     * K-17a: fp16_c16f selects a full FP16 C16F Tensor Core GEMM (dt_in/dt_out=CUDA_R_16F,
     * computeType=CUBLAS_COMPUTE_16F, scaleType=CUDA_R_16F); requires want_bias==false && out_f32==false. */
    cudaError_t run_gemm(
        const __nv_bfloat16* X, const __nv_bfloat16* W_or_V,
        void* D, int32_t M, int32_t N, int32_t K,
        bool out_f32, bool pv_mode, bool beta1, const __nv_bfloat16* bias_bf16, cudaStream_t stream,
        bool* bias_applied = nullptr, int32_t batch = 1, bool fp16_c16f = false)
    {
        if (batch != 1 && batch != 9 && batch != 16) return cudaErrorInvalidValue;
        if (bias_applied) *bias_applied = false;
        const bool want_bias = (bias_bf16 != nullptr);
        if (fp16_c16f && (want_bias || out_f32)) return cudaErrorInvalidValue;
        /* Cache-key fix: encode batch distinctly so batch=9 (bit5=32) never collides with batch=16 (bit4=16).
         * K-17a: fp16_c16f lives on bit6 (64) — bit3 stays exclusively want_bias to avoid key collisions. */
        int32_t flags = (out_f32 ? 1 : 0) | (pv_mode ? 2 : 0) | (beta1 ? 4 : 0) | (want_bias ? 8 : 0)
                      | ((batch == 16) ? 16 : 0) | ((batch == 9) ? 32 : 0) | (fp16_c16f ? 64 : 0);
        VaeGemmKey key{M, N, K, flags};
        auto it = algo_cache.find(key);
        VaeCachedAlgo* slot = nullptr;
        if (it != algo_cache.end() && it->second.ws_size <= lt_ws_bytes && it->second.desc != nullptr) {
            slot = &it->second;                       /* cache hit: reuse desc/layouts/algo */
        } else {
            if (it != algo_cache.end()) { destroy_cached_algo(it->second); algo_cache.erase(it); }
            if (algo_cache.size() >= 256u) cleanup_algo_cache();   /* cap 256 entries, 0 B leak */
            VaeCachedAlgo fresh{};
            cublasOperation_t opA = pv_mode ? CUBLAS_OP_N : CUBLAS_OP_T;
            cublasOperation_t opB = CUBLAS_OP_N;
            cudaDataType_t dt_in  = fp16_c16f ? CUDA_R_16F : CUDA_R_16BF;
            cudaDataType_t dt_out = fp16_c16f ? CUDA_R_16F : (out_f32 ? CUDA_R_32F : CUDA_R_16BF);
            /* K-17a bugfix: real CUBLAS_COMPUTE_16F + CUDA_R_16F when fp16_c16f (was wrongly COMPUTE_32F). */
            cublasComputeType_t ct = fp16_c16f ? CUBLAS_COMPUTE_16F : CUBLAS_COMPUTE_32F;
            cudaDataType_t     st_ = fp16_c16f ? CUDA_R_16F : CUDA_R_32F;
            if (cublasLtMatmulDescCreate(&fresh.desc, ct, st_) != CUBLAS_STATUS_SUCCESS) {
                destroy_cached_algo(fresh); return cudaErrorUnknown;
            }
            if (cublasLtMatmulDescSetAttribute(fresh.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA)) != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatmulDescSetAttribute(fresh.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB)) != CUBLAS_STATUS_SUCCESS) {
                destroy_cached_algo(fresh); return cudaErrorUnknown;
            }
            if (want_bias) {
                cublasLtEpilogue_t ep = CUBLASLT_EPILOGUE_BIAS;
                cudaDataType_t bdt = CUDA_R_16BF;
                const void* bp = bias_bf16;
                if (cublasLtMatmulDescSetAttribute(fresh.desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep)) != CUBLAS_STATUS_SUCCESS ||
                    cublasLtMatmulDescSetAttribute(fresh.desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bdt, sizeof(bdt)) != CUBLAS_STATUS_SUCCESS ||
                    cublasLtMatmulDescSetAttribute(fresh.desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bp, sizeof(bp)) != CUBLAS_STATUS_SUCCESS) {
                    destroy_cached_algo(fresh); return cudaErrorInvalidValue;
                }
            }
            cublasStatus_t ls = pv_mode
                ? cublasLtMatrixLayoutCreate(&fresh.layA, dt_in, N, K, N)
                : cublasLtMatrixLayoutCreate(&fresh.layA, dt_in, K, N, K);
            if (ls != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatrixLayoutCreate(&fresh.layB, dt_in, K, M, K) != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatrixLayoutCreate(&fresh.layC, dt_out, N, M, N) != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatrixLayoutCreate(&fresh.layD, dt_out, N, M, N) != CUBLAS_STATUS_SUCCESS) {
                destroy_cached_algo(fresh); return cudaErrorInvalidValue;
            }
            if (batch > 1) {
                /* Strided-batched (Winograd): A=U stride N*K, B=X stride M*K, C/D stride M*N. */
                int32_t bc = batch;
                int64_t sa = static_cast<int64_t>(N) * K;
                int64_t sb = static_cast<int64_t>(M) * K;
                int64_t sc = static_cast<int64_t>(M) * N;
                bool bok =
                    cublasLtMatrixLayoutSetAttribute(fresh.layA, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)) == CUBLAS_STATUS_SUCCESS &&
                    cublasLtMatrixLayoutSetAttribute(fresh.layA, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sa, sizeof(sa)) == CUBLAS_STATUS_SUCCESS &&
                    cublasLtMatrixLayoutSetAttribute(fresh.layB, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)) == CUBLAS_STATUS_SUCCESS &&
                    cublasLtMatrixLayoutSetAttribute(fresh.layB, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sb, sizeof(sb)) == CUBLAS_STATUS_SUCCESS &&
                    cublasLtMatrixLayoutSetAttribute(fresh.layC, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)) == CUBLAS_STATUS_SUCCESS &&
                    cublasLtMatrixLayoutSetAttribute(fresh.layC, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sc, sizeof(sc)) == CUBLAS_STATUS_SUCCESS &&
                    cublasLtMatrixLayoutSetAttribute(fresh.layD, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)) == CUBLAS_STATUS_SUCCESS &&
                    cublasLtMatrixLayoutSetAttribute(fresh.layD, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sc, sizeof(sc)) == CUBLAS_STATUS_SUCCESS;
                if (!bok) { destroy_cached_algo(fresh); return cudaErrorInvalidValue; }
            }
            cublasLtMatmulPreference_t pref = nullptr;
            constexpr int kMaxCand = 8;
            const bool tune_shape = (batch > 1) || (fp16_c16f && M >= 512 && K >= 512);
            const int req = tune_shape ? kMaxCand : 1;
            cublasLtMatmulHeuristicResult_t cands[kMaxCand]{};
            int n_ret = 0;
            bool ok = false;
            if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
                cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lt_ws_bytes, sizeof(lt_ws_bytes));
                cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(lt, fresh.desc, fresh.layA, fresh.layB, fresh.layC, fresh.layD, pref, req, cands, &n_ret);
                cublasLtMatmulPreferenceDestroy(pref);
                int best_idx = -1; float best_ms = -1.0f;
                if (hs == CUBLAS_STATUS_SUCCESS && n_ret > 0) {
                    for (int i = 0; i < n_ret; ++i) {
                        if (cands[i].state == CUBLAS_STATUS_SUCCESS && cands[i].workspaceSize <= lt_ws_bytes) { best_idx = i; break; }
                    }
                    if (best_idx >= 0) { fresh.algo = cands[best_idx].algo; fresh.ws_size = cands[best_idx].workspaceSize; ok = true; }
                }
                /* Strided-batched (batch > 1) or K-17a FP16 big-shape heuristic autotune: micro-benchmark valid candidates.
                 * Deterministic 3% hysteresis prevents jitter flipping. Cold tune runs once per shape. */
                if (ok && tune_shape && n_ret > 1 && !beta1 && !want_bias && D != X && D != W_or_V && M >= 64) {
                    const char* nt = std::getenv("FDIT_VAE_LT_NO_TUNE");
                    if (!(nt && nt[0] == '1' && nt[1] == '\0')) {
                        /* K-13a: check persistent disk cache first; skip micro-benchmark on hit. */
                        const std::string dkey = vae_disk_key(cc_major, cc_minor, sm_count, batch, M, N, K, flags, n_ret);
                        int cached_idx = -1; uint64_t cached_sig = 0;
                        bool disk_hit = vae_disk_load(dkey, cached_idx, cached_sig);
                        if (disk_hit && cached_idx >= 0 && cached_idx < n_ret &&
                            cands[cached_idx].state == CUBLAS_STATUS_SUCCESS &&
                            cands[cached_idx].workspaceSize <= lt_ws_bytes &&
                            vae_algo_sig(cands[cached_idx].algo) == cached_sig) {
                            best_idx = cached_idx; /* skip event micro-benchmark entirely */
                        } else {
                            cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
                            const bool capturing = (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
                                                    cap_st != cudaStreamCaptureStatusNone);
                            if (!capturing) {
                                /* Non-captured: event-based micro-benchmark with 3% hysteresis. */
                                cudaEvent_t ev0 = nullptr, ev1 = nullptr;
                                if (cudaEventCreate(&ev0) == cudaSuccess && cudaEventCreate(&ev1) == cudaSuccess) {
                                    for (int i = 0; i < n_ret; ++i) {
                                        if (cands[i].state != CUBLAS_STATUS_SUCCESS || cands[i].workspaceSize > lt_ws_bytes) continue;
                                        /* K-17a bugfix: FP16 scalars for COMPUTE_16F; FP32 otherwise. */
                                        const uint16_t ha_bits = 0x3c00u, hb_bits = 0x0000u;
                                        const float fa = 1.0f, fb = 0.0f;
                                        const void* pa = fp16_c16f ? static_cast<const void*>(&ha_bits) : static_cast<const void*>(&fa);
                                        const void* pb = fp16_c16f ? static_cast<const void*>(&hb_bits) : static_cast<const void*>(&fb);
                                        /* 1 warmup call. */
                                        if (cublasLtMatmul(lt, fresh.desc, pa, W_or_V, fresh.layA, X, fresh.layB, pb,
                                                           D, fresh.layC, D, fresh.layD, &cands[i].algo, lt_ws, lt_ws_bytes, stream)
                                            != CUBLAS_STATUS_SUCCESS) continue;
                                        if (cudaEventRecord(ev0, stream) != cudaSuccess) break;
                                        /* 2 timed calls. */
                                        if (cublasLtMatmul(lt, fresh.desc, pa, W_or_V, fresh.layA, X, fresh.layB, pb,
                                                           D, fresh.layC, D, fresh.layD, &cands[i].algo, lt_ws, lt_ws_bytes, stream)
                                            != CUBLAS_STATUS_SUCCESS) continue;
                                        if (cublasLtMatmul(lt, fresh.desc, pa, W_or_V, fresh.layA, X, fresh.layB, pb,
                                                           D, fresh.layC, D, fresh.layD, &cands[i].algo, lt_ws, lt_ws_bytes, stream)
                                            != CUBLAS_STATUS_SUCCESS) continue;
                                        if (cudaEventRecord(ev1, stream) != cudaSuccess || cudaEventSynchronize(ev1) != cudaSuccess) break;
                                        float ms = 0.0f;
                                        if (cudaEventElapsedTime(&ms, ev0, ev1) != cudaSuccess || !(ms > 0.0f)) continue;
                                        if (best_ms < 0.0f || ms < best_ms * 0.97f) { best_ms = ms; best_idx = i; }
                                    }
                                }
                                if (ev0) cudaEventDestroy(ev0);
                                if (ev1) cudaEventDestroy(ev1);
                            }
                            const bool did_tune = (best_ms > 0.0f && best_idx >= 0);
                            if (did_tune) vae_disk_save(dkey, best_idx, vae_algo_sig(cands[best_idx].algo));
                        }
                        if (best_idx >= 0) { fresh.algo = cands[best_idx].algo; fresh.ws_size = cands[best_idx].workspaceSize; }
                    }
                }
            }
            if (!ok && want_bias) {
                /* EPILOGUE_BIAS unsupported for this shape: build a plain EPILOGUE_DEFAULT slot
                 * cached directly under `key` so subsequent bias-requests hit the cache (no thrash).
                 * Single ownership per key -> cleanup_algo_cache never double-destroys. */
                destroy_cached_algo(fresh);
                if (algo_cache.size() >= 256u) cleanup_algo_cache();
                VaeCachedAlgo pfresh{};
                if (cublasLtMatmulDescCreate(&pfresh.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
                    destroy_cached_algo(pfresh); return cudaErrorUnknown;
                }
                if (cublasLtMatmulDescSetAttribute(pfresh.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA)) != CUBLAS_STATUS_SUCCESS ||
                    cublasLtMatmulDescSetAttribute(pfresh.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB)) != CUBLAS_STATUS_SUCCESS) {
                    destroy_cached_algo(pfresh); return cudaErrorUnknown;
                }
                cublasStatus_t pl = pv_mode
                    ? cublasLtMatrixLayoutCreate(&pfresh.layA, CUDA_R_16BF, N, K, N)
                    : cublasLtMatrixLayoutCreate(&pfresh.layA, CUDA_R_16BF, K, N, K);
                if (pl != CUBLAS_STATUS_SUCCESS ||
                    cublasLtMatrixLayoutCreate(&pfresh.layB, CUDA_R_16BF, K, M, K) != CUBLAS_STATUS_SUCCESS ||
                    cublasLtMatrixLayoutCreate(&pfresh.layC, dt_out, N, M, N) != CUBLAS_STATUS_SUCCESS ||
                    cublasLtMatrixLayoutCreate(&pfresh.layD, dt_out, N, M, N) != CUBLAS_STATUS_SUCCESS) {
                    destroy_cached_algo(pfresh); return cudaErrorInvalidValue;
                }
                cublasLtMatmulPreference_t ppref = nullptr;
                cublasLtMatmulHeuristicResult_t pres{};
                int pn_ret = 0;
                bool pok = false;
                if (cublasLtMatmulPreferenceCreate(&ppref) == CUBLAS_STATUS_SUCCESS) {
                    cublasLtMatmulPreferenceSetAttribute(ppref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lt_ws_bytes, sizeof(lt_ws_bytes));
                    cublasStatus_t phs = cublasLtMatmulAlgoGetHeuristic(lt, pfresh.desc, pfresh.layA, pfresh.layB, pfresh.layC, pfresh.layD, ppref, 1, &pres, &pn_ret);
                    cublasLtMatmulPreferenceDestroy(ppref);
                    if (phs == CUBLAS_STATUS_SUCCESS && pn_ret > 0) { pfresh.algo = pres.algo; pfresh.ws_size = pres.workspaceSize; pok = true; }
                }
                if (!pok) { destroy_cached_algo(pfresh); return cudaErrorNotSupported; }
                pfresh.fused_bias = false;   /* plain EPILOGUE_DEFAULT slot cached under `key` */
                algo_cache.emplace(key, pfresh);
                slot = &algo_cache.at(key);   /* re-lookup: no dangling ptr across insertions */
            } else if (!ok) {
                destroy_cached_algo(fresh); return cudaErrorNotSupported;
            } else {
                fresh.fused_bias = want_bias;
                algo_cache.emplace(key, fresh);
                slot = &algo_cache.at(key);   /* re-lookup: no dangling ptr across insertions */
            }
        }
        /* Refresh per-layer bias pointer on the cached desc (cheap host-side attribute update). */
        if (want_bias && slot->fused_bias) {
            const void* bp = bias_bf16;
            if (cublasLtMatmulDescSetAttribute(slot->desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bp, sizeof(bp)) != CUBLAS_STATUS_SUCCESS)
                return cudaErrorInvalidValue;
            if (bias_applied) *bias_applied = true;
        } else if (want_bias && !slot->fused_bias) {
            /* Plain EPILOGUE_DEFAULT slot (heuristic rejected EPILOGUE_BIAS for this shape):
             * caller must run vae_add_bias_bf16_kernel fallback; bias_applied stays false. */
        }
        /* K-17a bugfix: FP16 scalars for COMPUTE_16F; FP32 otherwise. */
        const uint16_t ha_bits = 0x3c00u, hb_bits = beta1 ? 0x3c00u : 0x0000u;
        const float fa = 1.0f, fb = beta1 ? 1.0f : 0.0f;
        const void* pa = fp16_c16f ? static_cast<const void*>(&ha_bits) : static_cast<const void*>(&fa);
        const void* pb = fp16_c16f ? static_cast<const void*>(&hb_bits) : static_cast<const void*>(&fb);
        cublasStatus_t st = cublasLtMatmul(
            lt, slot->desc, pa, W_or_V, slot->layA, X, slot->layB, pb, D, slot->layC, D, slot->layD,
            &slot->algo, lt_ws, lt_ws_bytes, stream);
        return (st == CUBLAS_STATUS_SUCCESS) ? cudaSuccess : cudaErrorUnknown;
    }

    cudaError_t prepare_gn(const __nv_bfloat16* x, int32_t H, int32_t W, const GnW& gn,
                           int32_t gn_idx, int32_t gn_mode, float gn_alpha, cudaStream_t stream)
    {
        int32_t npix = H * W;
        /* Stage-1: single-pass coalesced uint4 stats -> per-slice partials (deterministic). */
        int64_t per_grp = static_cast<int64_t>(npix) * (gn.C >> 5);
        int64_t gx = (per_grp + 255LL) / 256LL;
        if (gx > 128LL) gx = 128LL;
        /* K-20a: producer-fused path — when the previous wino f16 output kernel already emitted this
         * exact tensor's per-CTA (sum[32], sq[32]) partials, reduce them with the zero-atomic stage-1
         * kernel instead of re-reading DRAM. Cache hit requires identical ptr/H/W/C and nctas > 0. */
        const bool fused_hit = (!vae_no_fused_gn()) &&
                               (x == gn_stat_ptr) && (H == gn_stat_H) && (W == gn_stat_W) &&
                               (gn.C == gn_stat_C) && (gn_stat_nctas > 0);
        if (fused_hit) {
            int32_t nslices = static_cast<int32_t>(std::min<int64_t>(128LL, (static_cast<int64_t>(gn_stat_nctas) + 7LL) / 8LL));
            if (nslices < 1) nslices = 1;
            vae_gn32_reduce_cta_stage1_kernel<<<static_cast<uint32_t>(nslices), 256, 0, stream>>>(
                gn_stat_sum, gn_stat_sq, d_gn_psum, d_gn_psq, gn_stat_nctas);
            clear_gn_stat();
            gx = nslices;
        /* Coalesced path covers C in {128,256,512}: tpr<=64 so each uint4 belongs to exactly one group
         * (C==512: adjacent lane pair folds via shfl_down(1), even lanes own the group slot). */
        } else if ((gn.C == 128 || gn.C == 256 || gn.C == 512) && (gn.C % 8 == 0) && (reinterpret_cast<uintptr_t>(x) & 15u) == 0u) {
            vae_gn32_stats_coalesced_kernel<<<dim3(static_cast<uint32_t>(gx), 1u), 256, 0, stream>>>(x, d_gn_psum, d_gn_psq, npix, gn.C);
        } else {
            dim3 grid(static_cast<uint32_t>(gx), static_cast<uint32_t>(kNumGroups));
            vae_gn32_stats_kernel<<<grid, 256, 0, stream>>>(x, d_gn_psum, d_gn_psq, npix, gn.C);
        }
        /* Stage-2: fixed-order reduce over slices -> sum & SSD (zero atomicAdd). */
        vae_gn32_reduce_kernel<<<static_cast<uint32_t>(kNumGroups), 32, 0, stream>>>(d_gn_psum, d_gn_psq, d_gn_sum, d_gn_var,
                                                              static_cast<int32_t>(gx), npix, gn.C);
        float* gm = (gn_idx >= 0 && gn_idx < kNumGnLayers) ? (d_gn_gmean + gn_idx * kNumGroups) : nullptr;
        float* gv = (gn_idx >= 0 && gn_idx < kNumGnLayers) ? (d_gn_gvar + gn_idx * kNumGroups) : nullptr;
        vae_gn32_affine_kernel<<<(gn.C + 63) / 64, 64, 0, stream>>>(
            d_gn_sum, d_gn_var, gm, gv, gn.w, gn.b, d_gn_eff_s, d_gn_eff_b, npix, gn.C, gn_mode, gn_alpha);
        return cudaGetLastError();
    }

    /* Winograd F(2x2,3x3) fast path for 3x3 convs with Cin,Cout >= 128 (mult of 8), even H,W.
     * Returns: 0 = fallback before any launch, 1 = handled ok, -1 = CUDA error in *err_out. */
    int run_conv3x3_winograd23(
        const __nv_bfloat16* x, __nv_bfloat16* out, int32_t H, int32_t W,
        const ConvW& cv, const GnW* opt_gn, int32_t gn_idx, int32_t gn_mode, float gn_alpha,
        const __nv_bfloat16* residual, cudaStream_t stream, cudaError_t* err_out,
        bool want_gn = false, float* gn_sum_cta = nullptr, float* gn_sq_cta = nullptr,
        bool* emitted_gn = nullptr)
    {
        (void)gn_idx; (void)gn_mode; (void)gn_alpha;   /* GN affine prepared by caller via prepare_gn */
        if (emitted_gn) *emitted_gn = false;
        const int32_t Cin = cv.c_in, Cout = cv.c_out;
        const int32_t tw = W >> 1, th_total = H >> 1;
        if (tw < 1 || th_total < 1) return 0;
        const size_t u_bytes = align_up(16ULL * static_cast<size_t>(Cout) * Cin * 2ULL);
        const size_t slack = 4096u;
        if (u_bytes + slack >= im2col_bytes) return 0;
        const size_t avail = im2col_bytes - u_bytes - slack;
        /* Layout [U][V][shared(norm_slab | M)]: V(16*tw*Cin) + max(M(16*tw*Cout), GN slab(2*W*Cin)). */
        const size_t v_row = 16ULL * tw * static_cast<size_t>(Cin) * 2ULL;
        const size_t m_row = 16ULL * tw * static_cast<size_t>(Cout) * 2ULL;
        const size_t gn_row = opt_gn ? (2ULL * static_cast<size_t>(W) * static_cast<size_t>(Cin) * 2ULL) : 0ULL;
        const size_t per_trow = v_row + ((m_row > gn_row) ? m_row : gn_row);
        int32_t th_chunk = static_cast<int32_t>(avail / per_trow);
        if (th_chunk < 1) return 0;
        if (th_chunk > th_total) th_chunk = th_total;
        /* Clamp so worst-case chunk (slab_h <= 2*th+2 rows) fits in avail (V + shared, 256B-aligned). */
        while (th_chunk >= 1) {
            int32_t sh = (2 * th_chunk + 2 < H) ? (2 * th_chunk + 2) : H;
            size_t v_b = align_up(16ULL * static_cast<size_t>(th_chunk) * tw * Cin * 2ULL);
            size_t m_b = align_up(16ULL * static_cast<size_t>(th_chunk) * tw * static_cast<size_t>(Cout) * 2ULL);
            size_t n_b = opt_gn ? align_up(static_cast<size_t>(sh) * static_cast<size_t>(W) * Cin * 2ULL) : 0ULL;
            size_t need = v_b + ((m_b > n_b) ? m_b : n_b);
            if (need <= avail) break;
            --th_chunk;
        }
        if (th_chunk < 1) return 0;

        /* K-17a: FP16 C16F Winograd path (GeForce 2:1 TC). Requires u2-shaped Cin/Cout (pow2 cvv4<=256,
         * C%4==0) + 8B-aligned pointers; otherwise fall through to the BF16 path below. */
        if (vae_use_wino_fp16(cc_major, cc_minor)) {
            const int32_t cvv4_in = Cin >> 2, cvv4_out = Cout >> 2;
            const bool f16_ok = (Cin & 3) == 0 && cvv4_in > 0 && ((cvv4_in & (cvv4_in - 1)) == 0) && cvv4_in <= 256 &&
                                (Cout & 3) == 0 && cvv4_out > 0 && ((cvv4_out & (cvv4_out - 1)) == 0) && cvv4_out <= 256 &&
                                tw <= 65535 && th_total <= 65535 &&
                                ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(out)) & 7u) == 0u &&
                                ((residual == nullptr) || ((reinterpret_cast<uintptr_t>(residual) & 7u) == 0u)) &&
                                ((reinterpret_cast<uintptr_t>(cv.b) & 15u) == 0u);
            if (f16_ok) {
                /* K-18a: borrow dead tail bytes of d_buf_a/d_buf_b for L2-optimal 512->512 Winograd
                 * slab (+0.0 MiB VRAM). Fixes the 4 KiB slack P=384->768 wave-tail cliff on small-L2
                 * archs (im2col < 40 MiB); sm_80 A100 (48 MiB) & BF16 fallback stay untouched. */
                uint8_t* slab_base = d_im2col;
                size_t slab_cap = im2col_bytes;
                int32_t th_chunk_f16 = th_chunk;
                if (!vae_no_tail_slab() && im2col_bytes < (40ULL << 20) && Cin == 512 && Cout == 512) {
                    const size_t want_bytes = (size_t(vae_wino_slab_512_mb()) << 20) + 16384u;
                    if (want_bytes > im2col_bytes) {
                        const size_t x_bytes   = size_t(H) * W * Cin * 2u;
                        const size_t out_bytes = size_t(H) * W * Cout * 2u;
                        const size_t res_bytes = (residual != nullptr) ? out_bytes : 0u;
                        /* K-20a fix: exclude caller's [gn_sum_cta, gn_sum_cta + gn_need) so 512->512 Winograd
                         * tail slab (U/V/M) never aliases the producer-fused GN per-CTA partials! */
                        size_t gn_bytes = 0u;
                        if (want_gn && gn_sum_cta != nullptr && gn_sq_cta != nullptr) {
                            const int32_t tpb_g = 256 >> ctz_pow2_i32(cvv4_out);
                            const int64_t nctas_g = static_cast<int64_t>(th_total) * ((tw + tpb_g - 1) / tpb_g);
                            gn_bytes = static_cast<size_t>(nctas_g) * 32u * sizeof(float) * 2u;
                        }
                        TailSlab ts = pick_disjoint_tail_slab(x, x_bytes, out, out_bytes, residual, res_bytes,
                                                              want_bytes, gn_bytes ? gn_sum_cta : nullptr, gn_bytes);
                        if (ts.cap >= want_bytes && ts.cap > u_bytes + slack) {
                            const size_t avail_f16 = ts.cap - u_bytes - slack;
                            int32_t tc = static_cast<int32_t>(avail_f16 / per_trow);
                            if (tc > th_total) tc = th_total;
                            while (tc >= 1) {
                                int32_t sh = (2 * tc + 2 < H) ? (2 * tc + 2) : H;
                                size_t v_b = align_up(16ULL * static_cast<size_t>(tc) * tw * Cin * 2ULL);
                                size_t m_b = align_up(16ULL * static_cast<size_t>(tc) * tw * static_cast<size_t>(Cout) * 2ULL);
                                size_t n_b = opt_gn ? align_up(static_cast<size_t>(sh) * static_cast<size_t>(W) * Cin * 2ULL) : 0ULL;
                                if (u_bytes + v_b + ((m_b > n_b) ? m_b : n_b) <= ts.cap) break;
                                --tc;
                            }
                            if (tc > th_chunk) {
                                slab_base = ts.base;
                                slab_cap = ts.cap;
                                th_chunk_f16 = tc;
                            }
                        }
                    }
                }
                __half* U = reinterpret_cast<__half*>(slab_base);
                {
                    /* K-17a bugfix: f16 filter kernels index ci2 pairs (Cin>>1), not Cin>>2! */
                    const int32_t cvv = Cin >> 1;
                    const bool p2 = (cvv > 0) && ((cvv & (cvv - 1)) == 0) && (cvv <= 256);
                    const int32_t cvsh = p2 ? ctz_pow2_i32(cvv) : -1;
                    const int32_t gx = p2
                        ? ((Cout + (256 >> cvsh) - 1) / (256 >> cvsh))
                        : static_cast<int32_t>(std::min<int64_t>((static_cast<int64_t>(Cout) * cvv + 255LL) / 256LL, 65535LL));
                    vae_wino23_filter_f16_kernel<<<static_cast<uint32_t>(gx), 256, 0, stream>>>(cv.w, U, Cout, Cin, cvsh);
                }
                cudaError_t fe = cudaGetLastError();
                if (fe != cudaSuccess) { *err_out = fe; return -1; }
                for (int32_t ty0 = 0; ty0 < th_total; ty0 += th_chunk_f16) {
                    int32_t th_t = th_total - ty0;
                    if (th_t > th_chunk_f16) th_t = th_chunk_f16;
                    const int32_t P = th_t * tw;
                    int32_t slab_y0 = (ty0 > 0) ? (2 * ty0 - 1) : 0;
                    int32_t slab_y1 = (2 * (ty0 + th_t) + 1 < H) ? (2 * (ty0 + th_t) + 1) : H;
                    int32_t slab_h = slab_y1 - slab_y0;
                    const size_t v_b = align_up(16ULL * static_cast<size_t>(P) * Cin * 2ULL);
                    const size_t m_b = align_up(16ULL * static_cast<size_t>(P) * static_cast<size_t>(Cout) * 2ULL);
                    const size_t n_b = opt_gn ? align_up(static_cast<size_t>(slab_h) * static_cast<size_t>(W) * Cin * 2ULL) : 0ULL;
                    const size_t shared_b = (m_b > n_b) ? m_b : n_b;
                    if (u_bytes + v_b + shared_b > slab_cap) {
                        if (ty0 == 0) return 0;
                        *err_out = cudaErrorMemoryAllocation;
                        return -1;
                    }
                    __half* V = reinterpret_cast<__half*>(slab_base + u_bytes);
                    __nv_bfloat16* shared_ptr = reinterpret_cast<__nv_bfloat16*>(slab_base + u_bytes + v_b);
                    const __nv_bfloat16* slab_ptr = x + static_cast<int64_t>(slab_y0) * W * Cin;
                    if (opt_gn) {
                        __nv_bfloat16* norm_slab = shared_ptr;
                        int64_t ne = static_cast<int64_t>(slab_h) * W * Cin;
                        int blk_u4 = (int)(((ne >> 3) + 255) / 256);
                        if (blk_u4 > 4096) blk_u4 = 4096;
                        const __nv_bfloat16* u4_x = x + static_cast<int64_t>(slab_y0) * W * Cin;
                        if ((Cin & (Cin - 1)) == 0 && (Cin & 7) == 0 &&
                            ((((uintptr_t)u4_x | (uintptr_t)norm_slab) & 15u) == 0u)) {
                            if (!vae_no_wino_u4()) {
                                vae_apply_gn_rows_u4_kernel<true><<<static_cast<uint32_t>(blk_u4), 256, 0, stream>>>(
                                    x, d_gn_eff_s, d_gn_eff_b, norm_slab, W, Cin, slab_y0, slab_h, /*do_silu=*/1);
                            } else {
                                vae_apply_gn_rows_u4_kernel<false><<<static_cast<uint32_t>(blk_u4), 256, 0, stream>>>(
                                    x, d_gn_eff_s, d_gn_eff_b, norm_slab, W, Cin, slab_y0, slab_h, /*do_silu=*/1);
                            }
                        } else {
                            int64_t blk = (ne + 255LL) / 256LL;
                            if (blk > 4096LL) blk = 4096LL;
                            vae_apply_gn_rows_kernel<<<static_cast<uint32_t>(blk), 256, 0, stream>>>(
                                x, d_gn_eff_s, d_gn_eff_b, norm_slab, W, Cin, slab_y0, slab_h, /*do_silu=*/1);
                        }
                        slab_ptr = norm_slab;
                    }
                    __half* M = reinterpret_cast<__half*>(shared_ptr);
                    {
                        const int32_t cvsh4 = ctz_pow2_i32(cvv4_in);
                        const int32_t tpb = 256 >> cvsh4;
                        dim3 grid(static_cast<uint32_t>((tw + tpb - 1) / tpb), static_cast<uint32_t>(th_t), 1u);
                        vae_wino23_input_u2_f16_kernel<<<grid, 256, 0, stream>>>(
                            slab_ptr, V, H, W, Cin, tw, th_t, ty0, slab_y0, cvsh4);
                    }
                    fe = cudaGetLastError();
                    if (fe != cudaSuccess) { *err_out = fe; return -1; }
                    fe = run_gemm(reinterpret_cast<const __nv_bfloat16*>(V), reinterpret_cast<const __nv_bfloat16*>(U),
                                  M, P, Cout, Cin, false, false, false, nullptr, stream, nullptr, /*batch=*/16,
                                  /*fp16_c16f=*/true);
                    if (fe != cudaSuccess) { *err_out = fe; return -1; }
                    {
                        const int32_t cvsh4 = ctz_pow2_i32(cvv4_out);
                        const int32_t tpb = 256 >> cvsh4;
                        dim3 grid(static_cast<uint32_t>((tw + tpb - 1) / tpb), static_cast<uint32_t>(th_t), 1u);
                        /* K-20a: fuse GN-32 epilogue only for supported Cout and when buffers provided. */
                        const bool emit_gn = want_gn && !vae_no_fused_gn() && gn_sum_cta != nullptr && gn_sq_cta != nullptr &&
                                             (Cout == 128 || Cout == 256 || Cout == 512);
                        if (emit_gn) {
                            if (residual != nullptr) {
                                vae_wino23_output_u2_f16_kernel<true, true><<<grid, 256, 0, stream>>>(
                                    M, cv.b, residual, out, H, W, Cout, tw, th_t, ty0, cvsh4, gn_sum_cta, gn_sq_cta);
                            } else {
                                vae_wino23_output_u2_f16_kernel<false, true><<<grid, 256, 0, stream>>>(
                                    M, cv.b, residual, out, H, W, Cout, tw, th_t, ty0, cvsh4, gn_sum_cta, gn_sq_cta);
                            }
                        } else if (residual != nullptr) {
                            vae_wino23_output_u2_f16_kernel<true, false><<<grid, 256, 0, stream>>>(
                                M, cv.b, residual, out, H, W, Cout, tw, th_t, ty0, cvsh4);
                        } else {
                            vae_wino23_output_u2_f16_kernel<false, false><<<grid, 256, 0, stream>>>(
                                M, cv.b, residual, out, H, W, Cout, tw, th_t, ty0, cvsh4);
                        }
                    }
                    fe = cudaGetLastError();
                    if (fe != cudaSuccess) { *err_out = fe; return -1; }
                }
                /* K-20a: publish the producer-fused GN cache descriptor for `out` iff we emitted. */
                if (want_gn && !vae_no_fused_gn() && gn_sum_cta != nullptr && gn_sq_cta != nullptr &&
                    (Cout == 128 || Cout == 256 || Cout == 512)) {
                    const int32_t tpb_o = 256 >> ctz_pow2_i32(Cout >> 2);
                    const int32_t gdx = (tw + tpb_o - 1) / tpb_o;
                    gn_stat_ptr = out;
                    gn_stat_H = H; gn_stat_W = W; gn_stat_C = Cout;
                    gn_stat_nctas = static_cast<int32_t>(static_cast<int64_t>(th_total) * gdx);
                    gn_stat_sum = gn_sum_cta; gn_stat_sq = gn_sq_cta;
                    if (emitted_gn) *emitted_gn = true;
                }
                return 1;
            }
        }

        /* Filter transform once into head of d_im2col. */
        __nv_bfloat16* U = reinterpret_cast<__nv_bfloat16*>(d_im2col);
        {
            const int32_t cvv_f = Cin >> 1;
            if (((cvv_f & (cvv_f - 1)) == 0) && cvv_f <= 256 && Cout <= 65535) {
                const int32_t cvsh = ctz_pow2_i32(cvv_f);
                const int32_t rpb = 256 >> cvsh;
                const int32_t gx = (Cout + rpb - 1) / rpb;
                vae_wino23_filter_kernel<<<static_cast<uint32_t>(gx), 256, 0, stream>>>(cv.w, U, Cout, Cin, cvsh);
            } else {
                int64_t tot = static_cast<int64_t>(Cout) * cvv_f;
                int64_t blk = (tot + 255LL) / 256LL;
                if (blk > 65535LL) blk = 65535LL;
                vae_wino23_filter_kernel<<<static_cast<uint32_t>(blk), 256, 0, stream>>>(cv.w, U, Cout, Cin, -1);
            }
        }
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { *err_out = e; return -1; }

        const bool allow_u2 = !vae_no_wino_u2();
        const int32_t cvv_in = Cin >> 1, cvv_out = Cout >> 1;
        /* K-21a: fuse GN-32 epilogue into the BF16 Winograd output kernel when possible. */
        const bool can_emit_gn = want_gn && !vae_no_fused_gn() && gn_sum_cta != nullptr && gn_sq_cta != nullptr &&
                                 (Cout == 128 || Cout == 256 || Cout == 512);
        bool all_emitted = can_emit_gn; int32_t chunks_run = 0;
        for (int32_t ty0 = 0; ty0 < th_total; ty0 += th_chunk) {
            int32_t th_t = th_total - ty0;
            if (th_t > th_chunk) th_t = th_chunk;
            const int32_t P = th_t * tw;
            int32_t slab_y0 = (ty0 > 0) ? (2 * ty0 - 1) : 0;
            int32_t slab_y1 = (2 * (ty0 + th_t) + 1 < H) ? (2 * (ty0 + th_t) + 1) : H;
            int32_t slab_h = slab_y1 - slab_y0;

            const size_t v_b = align_up(16ULL * static_cast<size_t>(P) * Cin * 2ULL);
            const size_t m_b = align_up(16ULL * static_cast<size_t>(P) * static_cast<size_t>(Cout) * 2ULL);
            const size_t n_b = opt_gn ? align_up(static_cast<size_t>(slab_h) * static_cast<size_t>(W) * Cin * 2ULL) : 0ULL;
            const size_t shared_b = (m_b > n_b) ? m_b : n_b;
            if (u_bytes + v_b + shared_b > im2col_bytes) {
                if (ty0 == 0) return 0;
                *err_out = cudaErrorMemoryAllocation;
                return -1;
            }
            __nv_bfloat16* V = reinterpret_cast<__nv_bfloat16*>(d_im2col + u_bytes);
            __nv_bfloat16* shared_ptr = reinterpret_cast<__nv_bfloat16*>(d_im2col + u_bytes + v_b);
            const __nv_bfloat16* slab_ptr = x + static_cast<int64_t>(slab_y0) * W * Cin;
            if (opt_gn) {
                __nv_bfloat16* norm_slab = shared_ptr;
                int64_t ne = static_cast<int64_t>(slab_h) * W * Cin;
                int blk_u4 = (int)(((ne >> 3) + 255) / 256);
                if (blk_u4 > 4096) blk_u4 = 4096;
                const __nv_bfloat16* u4_x = x + static_cast<int64_t>(slab_y0) * W * Cin;
                if ((Cin & (Cin - 1)) == 0 && (Cin & 7) == 0 &&
                    ((((uintptr_t)u4_x | (uintptr_t)norm_slab) & 15u) == 0u)) {
                    vae_apply_gn_rows_u4_kernel<<<static_cast<uint32_t>(blk_u4), 256, 0, stream>>>(
                        x, d_gn_eff_s, d_gn_eff_b, norm_slab, W, Cin, slab_y0, slab_h, /*do_silu=*/1);
                } else {
                    int64_t blk = (ne + 255LL) / 256LL;
                    if (blk > 4096LL) blk = 4096LL;
                    vae_apply_gn_rows_kernel<<<static_cast<uint32_t>(blk), 256, 0, stream>>>(
                        x, d_gn_eff_s, d_gn_eff_b, norm_slab, W, Cin, slab_y0, slab_h, /*do_silu=*/1);
                }
                slab_ptr = norm_slab;
            }
            /* M aliases the dead norm_slab region: written by run_gemm(V,U,M) strictly after
             * vae_wino23_input_kernel completes on the same stream, read by the output kernel. */
            __nv_bfloat16* M = shared_ptr;

            /* Input transform. */
            {
                const int32_t cvv4_in = Cin >> 2;
                if (allow_u2 && (Cin & 3) == 0 && cvv4_in > 0 &&
                    ((cvv4_in & (cvv4_in - 1)) == 0) && cvv4_in <= 256 &&
                    tw <= 65535 && th_t <= 65535 &&
                    ((((uintptr_t)slab_ptr | (uintptr_t)V) & 7u) == 0u)) {
                    const int32_t cvsh4 = ctz_pow2_i32(cvv4_in);
                    const int32_t tpb = 256 >> cvsh4;
                    dim3 grid(static_cast<uint32_t>((tw + tpb - 1) / tpb), static_cast<uint32_t>(th_t), 1u);
                    vae_wino23_input_u2_kernel<<<grid, 256, 0, stream>>>(
                        slab_ptr, V, H, W, Cin, tw, th_t, ty0, slab_y0, cvsh4);
                } else if (((cvv_in & (cvv_in - 1)) == 0) && cvv_in <= 256 && tw <= 65535 && th_t <= 65535) {
                    const int32_t cvsh = ctz_pow2_i32(cvv_in);
                    const int32_t tpb = 256 >> cvsh;
                    dim3 grid(static_cast<uint32_t>((tw + tpb - 1) / tpb), static_cast<uint32_t>(th_t), 1u);
                    vae_wino23_input_kernel<<<grid, 256, 0, stream>>>(
                        slab_ptr, V, H, W, Cin, tw, th_t, ty0, slab_y0, cvsh);
                } else {
                    int64_t tot = static_cast<int64_t>(P) * cvv_in;
                    int64_t blk = (tot + 255LL) / 256LL;
                    if (blk > 65535LL) blk = 65535LL;
                    vae_wino23_input_kernel<<<static_cast<uint32_t>(blk), 256, 0, stream>>>(
                        slab_ptr, V, H, W, Cin, tw, th_t, ty0, slab_y0, -1);
                }
            }
            e = cudaGetLastError();
            if (e != cudaSuccess) { *err_out = e; return -1; }

            /* Strided-batched GEMM: M[b,P,Cout] = V[b,P,Cin] @ U[b,Cout,Cin]^T. */
            e = run_gemm(V, U, M, P, Cout, Cin, false, false, false, nullptr, stream, nullptr, /*batch=*/16);
            if (e != cudaSuccess) { *err_out = e; return -1; }

            /* Output inverse transform + bias + residual. */
            {
                const int32_t cvv4_out = Cout >> 2;
                const bool res_ok = (residual == nullptr) || (((uintptr_t)residual & 7u) == 0u);
                if (allow_u2 && (Cout & 3) == 0 && cvv4_out > 0 &&
                    ((cvv4_out & (cvv4_out - 1)) == 0) && cvv4_out <= 256 &&
                    tw <= 65535 && th_t <= 65535 && res_ok &&
                    ((((uintptr_t)M | (uintptr_t)out) & 7u) == 0u && ((uintptr_t)cv.b & 15u) == 0u)) {
                    const int32_t cvsh4 = ctz_pow2_i32(cvv4_out);
                    const int32_t tpb = 256 >> cvsh4;
                    dim3 grid(static_cast<uint32_t>((tw + tpb - 1) / tpb), static_cast<uint32_t>(th_t), 1u);
                    if (can_emit_gn) {
                        if (residual != nullptr) {
                            vae_wino23_output_u2_kernel<true, true><<<grid, 256, 0, stream>>>(
                                M, cv.b, residual, out, H, W, Cout, tw, th_t, ty0, cvsh4, gn_sum_cta, gn_sq_cta);
                        } else {
                            vae_wino23_output_u2_kernel<false, true><<<grid, 256, 0, stream>>>(
                                M, cv.b, residual, out, H, W, Cout, tw, th_t, ty0, cvsh4, gn_sum_cta, gn_sq_cta);
                        }
                    } else if (residual != nullptr) {
                        vae_wino23_output_u2_kernel<true, false><<<grid, 256, 0, stream>>>(
                            M, cv.b, residual, out, H, W, Cout, tw, th_t, ty0, cvsh4);
                    } else {
                        vae_wino23_output_u2_kernel<false, false><<<grid, 256, 0, stream>>>(
                            M, cv.b, residual, out, H, W, Cout, tw, th_t, ty0, cvsh4);
                    }
                } else if (((cvv_out & (cvv_out - 1)) == 0) && cvv_out <= 256 && tw <= 65535 && th_t <= 65535) {
                    all_emitted = false;
                    const int32_t cvsh = ctz_pow2_i32(cvv_out);
                    const int32_t tpb = 256 >> cvsh;
                    dim3 grid(static_cast<uint32_t>((tw + tpb - 1) / tpb), static_cast<uint32_t>(th_t), 1u);
                    vae_wino23_output_kernel<<<grid, 256, 0, stream>>>(
                        M, cv.b, residual, out, H, W, Cout, tw, th_t, ty0, cvsh);
                } else {
                    all_emitted = false;
                    int64_t tot = static_cast<int64_t>(P) * cvv_out;
                    int64_t blk = (tot + 255LL) / 256LL;
                    if (blk > 65535LL) blk = 65535LL;
                    vae_wino23_output_kernel<<<static_cast<uint32_t>(blk), 256, 0, stream>>>(
                        M, cv.b, residual, out, H, W, Cout, tw, th_t, ty0, -1);
                }
            }
            e = cudaGetLastError();
            if (e != cudaSuccess) { *err_out = e; return -1; }
            ++chunks_run;
        }
        /* K-21a: publish the producer-fused GN cache descriptor for `out` iff every chunk emitted. */
        if (chunks_run > 0 && all_emitted) {
            const int32_t tpb_o = 256 >> ctz_pow2_i32(Cout >> 2);
            const int32_t gdx = (tw + tpb_o - 1) / tpb_o;
            gn_stat_ptr = out;
            gn_stat_H = H; gn_stat_W = W; gn_stat_C = Cout;
            gn_stat_nctas = static_cast<int32_t>(static_cast<int64_t>(th_total) * gdx);
            gn_stat_sum = gn_sum_cta; gn_stat_sq = gn_sq_cta;
            if (emitted_gn) *emitted_gn = true;
        }
        return 1;
    }

    /* Row-chunked Conv3x3 with optional fused GroupNorm+SiLU slab (NO extra full-tensor norm buffer!). */
    cudaError_t run_conv3x3(
        const __nv_bfloat16* x, __nv_bfloat16* out, int32_t H, int32_t W,
        const ConvW& cv, const GnW* opt_gn, int32_t gn_idx, int32_t gn_mode, float gn_alpha,
        const __nv_bfloat16* residual, bool out_rgb_f32, float* rgb_out, cudaStream_t stream,
        uint8_t* opt_rgb8_out = nullptr, bool want_gn = false, bool clamp_rgb = true)
    {
        cudaError_t e = cudaSuccess;
        /* Dynamic conv-mode switch: FDIT_VAE_CONV_MODE = auto (default) | igemm | wino | im2col.
         * auto routes BW-bound 128->128 (up0_res) to BF16 TC Implicit-GEMM and math-bound >=256
         * layers to Winograd F(2x2,3x3), with im2col fallback for small/odd shapes. */
        enum ConvMode { kCmAuto = 0, kCmIgemm = 1, kCmWino = 2, kCmIm2col = 3 };
        ConvMode cm = kCmAuto;
        if (const char* s = std::getenv("FDIT_VAE_CONV_MODE")) {
            if (strcmp(s, "igemm") == 0)       cm = kCmIgemm;
            else if (strcmp(s, "wino") == 0)   cm = kCmWino;
            else if (strcmp(s, "im2col") == 0) cm = kCmIm2col;
        }
        const bool prefer_igemm_128 = (cc_major < 12);
        const bool try_igemm = (cm == kCmIgemm) || (cm == kCmAuto && prefer_igemm_128 && cv.c_in == 128 && cv.c_out == 128);
        const bool try_wino  = (cm == kCmWino)  || (cm == kCmAuto && !try_igemm);
        if (opt_gn) {
            e = prepare_gn(x, H, W, *opt_gn, gn_idx, gn_mode, gn_alpha, stream);
            if (e != cudaSuccess) return e;
        }
        /* Winograd F(2x2,3x3) fast path (zero cuDNN, reuses d_im2col, 0 extra VRAM). */
        if (try_wino && !out_rgb_f32 && cv.ksz == 3 && cv.c_in >= 128 && cv.c_out >= 128 &&
            (cv.c_in & 7) == 0 && (cv.c_out & 7) == 0 && cv.c_out == cv.c_out_pad &&
            H >= 2 && W >= 2 && (H & 1) == 0 && (W & 1) == 0) {
            /* K-20a: allocate a disjoint GN stats slab when the caller wants fused GN emission. */
            float* gn_sum = nullptr; float* gn_sq = nullptr;
            if (want_gn && !vae_no_fused_gn() && (!vae_no_wino_u2() || vae_use_wino_fp16(cc_major, cc_minor)) &&
                (cv.c_out == 128 || cv.c_out == 256 || cv.c_out == 512)) {
                const size_t x_bytes   = size_t(H) * W * cv.c_in * 2u;
                const size_t out_bytes = size_t(H) * W * cv.c_out * 2u;
                const size_t res_bytes = (residual != nullptr) ? out_bytes : 0u;
                const int32_t tw_o = W >> 1, th_o = H >> 1;
                const int32_t tpb_o = 256 >> ctz_pow2_i32(cv.c_out >> 2);
                const int64_t nctas = static_cast<int64_t>(th_o) * ((tw_o + tpb_o - 1) / tpb_o);
                const size_t need = static_cast<size_t>(nctas) * 32u * sizeof(float) * 2u;
                uint8_t* base = try_alloc_gn_slab(need, x, x_bytes, out, out_bytes, residual, res_bytes, stream);
                if (base != nullptr) {
                    gn_sum = reinterpret_cast<float*>(base);
                    gn_sq  = reinterpret_cast<float*>(base + static_cast<size_t>(nctas) * 32u * sizeof(float));
                }
            }
            cudaError_t werr = cudaSuccess;
            bool emitted = false;
            int wres = run_conv3x3_winograd23(x, out, H, W, cv, opt_gn, gn_idx, gn_mode, gn_alpha, residual, stream, &werr,
                                              want_gn && gn_sum != nullptr, gn_sum, gn_sq, &emitted);
            if (wres == 1) { if (!emitted) clear_gn_stat(); return cudaSuccess; }
            if (wres == -1) { clear_gn_stat(); return werr; }
        }
        /* K-20a: any non-emitting conv path invalidates a stale GN cache descriptor for `out`. */
        clear_gn_stat();
        /* K-4: BF16 Tensor Core Implicit-GEMM fast path (zero cuDNN, zero im2col scratch). */
        if (try_igemm && !out_rgb_f32 && cv.ksz == 3 && cv.c_in >= 128 && cv.c_out >= 128 &&
            (cv.c_in & 31) == 0 && (cv.c_out & 127) == 0 && cv.c_out == cv.c_out_pad) {
            const size_t row_in_bytes_ig = static_cast<size_t>(W) * static_cast<size_t>(cv.c_in) * 2u;
            const size_t halo_bytes_ig = opt_gn ? align_up(2u * row_in_bytes_ig) : 0u;
            const size_t avail_ig = (im2col_bytes > halo_bytes_ig + row_in_bytes_ig + 1024u)
                                    ? (im2col_bytes - halo_bytes_ig - 1024u) : 0u;
            if (opt_gn && avail_ig == 0u) { /* cannot fit even 1 row + halo: fall through to im2col */ }
            else {
            int32_t h_chunk_ig = opt_gn ? static_cast<int32_t>(avail_ig / row_in_bytes_ig) : H;
            if (h_chunk_ig < 1) h_chunk_ig = 1;           /* fallback handled by caller below */
            if (h_chunk_ig > H) h_chunk_ig = H;
            /* K-21d: producer-fused GN-32 emission for Cout==128 IGEMM path. */
            bool ig_emit_gn = want_gn && !vae_no_fused_gn() && cv.c_out == 128;
            float* ig_gn_sum = nullptr; float* ig_gn_sq = nullptr;
            int32_t ig_cta_base = 0;
            if (ig_emit_gn) {
                int64_t total_ctas = 0;
                for (int32_t y0 = 0; y0 < H; y0 += h_chunk_ig) {
                    const int32_t ch = std::min(h_chunk_ig, H - y0);
                    total_ctas += (static_cast<int64_t>(ch) * W + 127) / 128;
                }
                const size_t need = static_cast<size_t>(total_ctas) * 32u * sizeof(float) * 2u;
                const size_t x_bytes   = size_t(H) * W * cv.c_in * 2u;
                const size_t out_bytes = size_t(H) * W * cv.c_out * 2u;
                const size_t res_bytes = (residual != nullptr) ? out_bytes : 0u;
                uint8_t* base = try_alloc_gn_slab(need, x, x_bytes, out, out_bytes, residual, res_bytes, stream);
                if (base != nullptr) {
                    ig_gn_sum = reinterpret_cast<float*>(base);
                    ig_gn_sq  = reinterpret_cast<float*>(base + static_cast<size_t>(total_ctas) * 32u * sizeof(float));
                } else {
                    ig_emit_gn = false;   /* slab alloc failed -> fall back to non-emitting */
                }
            }
            bool ig_all_emitted = true;
            for (int32_t y0 = 0; y0 < H; y0 += h_chunk_ig) {
                int32_t ch = H - y0;
                if (ch > h_chunk_ig) ch = h_chunk_ig;
                int32_t slab_y0 = (y0 > 0) ? (y0 - 1) : 0;
                int32_t slab_y1 = (y0 + ch < H) ? (y0 + ch + 1) : H;
                int32_t slab_h = slab_y1 - slab_y0;
                size_t off = 0;
                const __nv_bfloat16* slab_ptr = x + static_cast<int64_t>(slab_y0) * W * cv.c_in;
                if (opt_gn) {
                    __nv_bfloat16* norm_slab = reinterpret_cast<__nv_bfloat16*>(d_im2col + off);
                    off = align_up(off + static_cast<size_t>(slab_h) * row_in_bytes_ig);
                    int64_t ne = static_cast<int64_t>(slab_h) * W * cv.c_in;
                    int64_t blk_u4 = (int)(((ne >> 3) + 255) / 256);
                    if (blk_u4 > 4096) blk_u4 = 4096;
                    const __nv_bfloat16* u4_x = x + static_cast<int64_t>(slab_y0) * W * cv.c_in;
                    if ((cv.c_in & (cv.c_in - 1)) == 0 && (cv.c_in & 7) == 0 &&
                        ((((uintptr_t)u4_x | (uintptr_t)norm_slab) & 15u) == 0u)) {
                        vae_apply_gn_rows_u4_kernel<<<static_cast<uint32_t>(blk_u4), 256, 0, stream>>>(
                            x, d_gn_eff_s, d_gn_eff_b, norm_slab, W, cv.c_in, slab_y0, slab_h, /*do_silu=*/1);
                    } else {
                        int64_t blk = (ne + 255LL) / 256LL;
                        if (blk > 4096LL) blk = 4096LL;
                        vae_apply_gn_rows_kernel<<<static_cast<uint32_t>(blk), 256, 0, stream>>>(
                            x, d_gn_eff_s, d_gn_eff_b, norm_slab, W, cv.c_in, slab_y0, slab_h, /*do_silu=*/1);
                    }
                    slab_ptr = norm_slab;
                }
                const int64_t mp64 = static_cast<int64_t>(ch) * W;
                dim3 igrid(static_cast<uint32_t>((mp64 + 127LL) / 128LL), static_cast<uint32_t>(cv.c_out / 128), 1u);
                if (ig_emit_gn && ig_gn_sum != nullptr && ig_gn_sq != nullptr) {
                    vae_conv3x3_igemm_bf16_kernel<true><<<igrid, 256, 0, stream>>>(
                        slab_ptr, cv.w, cv.b, residual, out,
                        H, W, cv.c_in, cv.c_out, y0, static_cast<int32_t>(mp64), slab_y0,
                        ig_gn_sum, ig_gn_sq, ig_cta_base);
                } else {
                    vae_conv3x3_igemm_bf16_kernel<<<igrid, 256, 0, stream>>>(
                        slab_ptr, cv.w, cv.b, residual, out,
                        H, W, cv.c_in, cv.c_out, y0, static_cast<int32_t>(mp64), slab_y0);
                }
                cudaError_t ie = cudaGetLastError();
                if (ie != cudaSuccess) { ig_all_emitted = false; return ie; }
                ig_cta_base += static_cast<int32_t>(igrid.x);
            }
            /* K-21d: publish GN cache descriptor iff all chunks emitted. */
            if (ig_emit_gn && ig_all_emitted && ig_gn_sum != nullptr && ig_gn_sq != nullptr) {
                gn_stat_ptr = out;
                gn_stat_H = H; gn_stat_W = W; gn_stat_C = 128;
                gn_stat_nctas = ig_cta_base;
                gn_stat_sum = ig_gn_sum; gn_stat_sq = ig_gn_sq;
            } else {
                clear_gn_stat();
            }
            return cudaSuccess;
            } /* avail_ig == 0 -> fall through to im2col */
        }
        /* K-7 fix1: Direct fused GN+SiLU + 3x3 conv_out (128->3) fast path: warp split-K BF16 Tensor Core, DR=32 rows/block. */
        if (out_rgb_f32 && cv.ksz == 3 && cv.c_in == 128 && cv.c_out == 3 && opt_gn != nullptr &&
            H >= 1 && W >= 1 && cm != kCmIm2col &&
            (((uintptr_t)x | (uintptr_t)cv.w) & 15u) == 0u && (H + 31) / 32 <= 65535) {
            dim3 dgrid(static_cast<uint32_t>((W + 15) / 16), static_cast<uint32_t>((H + 31) / 32), 1u);
            vae_conv_out_3x3_direct_kernel<<<dgrid, 256, 0, stream>>>(
                x, cv.w, cv.b, d_gn_eff_s, d_gn_eff_b, opt_rgb8_out ? nullptr : rgb_out, opt_rgb8_out, H, W,
                clamp_rgb ? 1 : 0);
            e = cudaGetLastError();
            return e;
        }
        const size_t row_in_bytes  = static_cast<size_t>(W) * static_cast<size_t>(cv.c_in) * 2u;
        const size_t row_col_bytes = static_cast<size_t>(W) * static_cast<size_t>(cv.c_in) * 9u * 2u;
        const size_t row_pad_bytes = out_rgb_f32 ? (static_cast<size_t>(W) * 8u * 2u) : 0u;
        const size_t halo_bytes    = opt_gn ? align_up(2u * row_in_bytes) : 0u;
        const size_t per_row_bytes = (opt_gn ? row_in_bytes : 0u) + row_col_bytes + row_pad_bytes;
        const size_t avail = (im2col_bytes > halo_bytes + 1024u) ? (im2col_bytes - halo_bytes - 1024u) : 0u;
        int32_t h_chunk = static_cast<int32_t>(avail / per_row_bytes);
        if (h_chunk < 1) h_chunk = 1;
        if (h_chunk > H) h_chunk = H;

        for (int32_t y0 = 0; y0 < H; y0 += h_chunk) {
            int32_t ch = H - y0;
            if (ch > h_chunk) ch = h_chunk;
            int32_t slab_y0 = (y0 > 0) ? (y0 - 1) : 0;
            int32_t slab_y1 = (y0 + ch < H) ? (y0 + ch + 1) : H;
            int32_t slab_h  = slab_y1 - slab_y0;

            size_t off = 0;
            const __nv_bfloat16* slab_ptr = x + static_cast<int64_t>(slab_y0) * W * cv.c_in;
            if (opt_gn) {
                __nv_bfloat16* norm_slab = reinterpret_cast<__nv_bfloat16*>(d_im2col + off);
                off = align_up(off + static_cast<size_t>(slab_h) * row_in_bytes);
                int64_t ne = static_cast<int64_t>(slab_h) * W * cv.c_in;
                int64_t blk = (ne + 255LL) / 256LL;
                if (blk > 4096LL) blk = 4096LL;
                /* u4 kernel processes ne>>3 uint4 vectors -> size grid to the vector count, not 8x scalar. */
                int blk_u4 = (int)(((ne >> 3) + 255) / 256);
                if (blk_u4 > 4096) blk_u4 = 4096;
                const __nv_bfloat16* u4_x = x + static_cast<int64_t>(slab_y0) * W * cv.c_in;
                const __nv_bfloat16* u4_d = norm_slab; /* 0-based slab, no row_start offset */
                if ((cv.c_in & (cv.c_in - 1)) == 0 && (cv.c_in & 7) == 0 &&
                    ((((uintptr_t)u4_x | (uintptr_t)u4_d) & 15u) == 0u)) {
                    vae_apply_gn_rows_u4_kernel<<<static_cast<uint32_t>(blk_u4), 256, 0, stream>>>(
                        x, d_gn_eff_s, d_gn_eff_b, norm_slab, W, cv.c_in, slab_y0, slab_h, /*do_silu=*/1);
                } else {
                    vae_apply_gn_rows_kernel<<<static_cast<uint32_t>(blk), 256, 0, stream>>>(
                        x, d_gn_eff_s, d_gn_eff_b, norm_slab, W, cv.c_in, slab_y0, slab_h, /*do_silu=*/1);
                }
                slab_ptr = norm_slab;
            }
            __nv_bfloat16* col_ptr = reinterpret_cast<__nv_bfloat16*>(d_im2col + off);
            off = align_up(off + static_cast<size_t>(ch) * row_col_bytes);
            const int32_t cvv = cv.c_in >> 3;   /* uint4 vectors per pixel (power of two) */
            const int64_t rowpix = static_cast<int64_t>(W) * cvv;
            const int64_t yblk64 = (rowpix + 255LL) / 256LL;
            if (cvv > 0 && ch > 0 && ch <= 65535 && yblk64 > 0 && yblk64 <= 65535 && (256 % cvv) == 0) {
                /* Div/mod-free structured grid: z = output row, y = (ox,c_idx) chunks. */
                dim3 sgrid(1u, static_cast<uint32_t>(yblk64), static_cast<uint32_t>(ch));
                vae_im2col_3x3_slab_struct_kernel<<<sgrid, 256, 0, stream>>>(
                    slab_ptr, col_ptr, H, W, cv.c_in, y0, ch, slab_y0, ctz_pow2_i32(cvv));
            } else {
                int64_t col_vecs = static_cast<int64_t>(ch) * W * 9LL * cvv;
                int64_t cblk = (col_vecs + 255LL) / 256LL;
                if (cblk > 8192LL) cblk = 8192LL;
                vae_im2col_3x3_slab_kernel<<<static_cast<uint32_t>(cblk), 256, 0, stream>>>(
                    slab_ptr, col_ptr, H, W, cv.c_in, y0, ch, slab_y0);
            }

            int32_t m_pix = ch * W;
            if (out_rgb_f32) {
                __nv_bfloat16* pad8 = reinterpret_cast<__nv_bfloat16*>(d_im2col + off);
                e = run_gemm(col_ptr, cv.w, pad8, m_pix, cv.c_out_pad, 9 * cv.c_in, false, false, false, nullptr, stream);
                if (e != cudaSuccess) return e;
                if (opt_rgb8_out != nullptr) {
                    /* Single-tile rgb8 path: write u8 straight from pad8 (no f32 intermediate, no aliasing). */
                    vae_conv_out_rgb_u8_kernel<<<(m_pix + 255) / 256, 256, 0, stream>>>(
                        pad8, cv.b, opt_rgb8_out + static_cast<int64_t>(y0) * W * 3LL, m_pix);
                } else {
                    vae_conv_out_rgb_kernel<<<(m_pix + 255) / 256, 256, 0, stream>>>(
                        pad8, cv.b, rgb_out + static_cast<int64_t>(y0) * W * 3LL, m_pix, clamp_rgb ? 1 : 0);
                }
            } else {
                __nv_bfloat16* dst_p = out + static_cast<int64_t>(y0) * W * cv.c_out;
                const __nv_bfloat16* res_p = residual ? (residual + static_cast<int64_t>(y0) * W * cv.c_out) : nullptr;
                const bool use_beta1 = (res_p != nullptr && res_p == dst_p);
                /* Fuse the conv bias only when beta==1 (C==D==residual, D = A*B + residual + bias) or no
                 * residual: otherwise pass nullptr so bias_applied==false and vae_add_bias_bf16_kernel
                 * adds BOTH bias and res_p (fusing would silently drop the residual). */
                const __nv_bfloat16* gemm_bias = (res_p == nullptr || use_beta1) ? cv.b_bf16 : nullptr;
                bool bias_applied = false;
                e = run_gemm(col_ptr, cv.w, dst_p, m_pix, cv.c_out, 9 * cv.c_in, false, false, use_beta1,
                             gemm_bias, stream, &bias_applied);
                if (e != cudaSuccess) return e;
                if (!bias_applied) {
                    int64_t oe = static_cast<int64_t>(m_pix) * cv.c_out;
                    int64_t oblk = (oe + 255LL) / 256LL;
                    if (oblk > 4096LL) oblk = 4096LL;
                    vae_add_bias_bf16_kernel<<<static_cast<uint32_t>(oblk), 256, 0, stream>>>(
                        dst_p, cv.b, use_beta1 ? nullptr : res_p, m_pix, cv.c_out);
                }
            }
            e = cudaGetLastError();
            if (e != cudaSuccess) return e;
        }
        return cudaSuccess;
    }

    /* K-6: Sparse Winograd F(2x2,3x3) fast path for fused 2x-upsample + 3x3 conv (9 batches, integer-only).
     * Returns: 0 = fallback before any launch, 1 = handled ok, -1 = CUDA error in *err_out.
     * K-19a: when prefix_buf != nullptr, runs in-place descending order with per-chunk src selection. */
    int run_upsample_conv3x3_winograd23(
        const __nv_bfloat16* src, __nv_bfloat16* dst, int32_t Hin, int32_t Win,
        const ConvW& cv, cudaStream_t stream, cudaError_t* err_out,
        const __nv_bfloat16* prefix_buf = nullptr, int32_t prefix_rows = 0,
        bool want_gn = false, float* gn_sum_cta = nullptr, float* gn_sq_cta = nullptr,
        bool* emitted_gn = nullptr)
    {
        (void)prefix_rows;
        if (emitted_gn) *emitted_gn = false;
        const int32_t Cin = cv.c_in, Cout = cv.c_out;
        const int32_t tw = Win, th_total = Hin;
        if (tw < 1 || th_total < 1) return 0;
        const size_t u_bytes = align_up(9ULL * static_cast<size_t>(Cout) * Cin * 2ULL);
        const size_t slack = 4096u;
        if (u_bytes + slack >= im2col_bytes) return 0;
        const size_t avail = im2col_bytes - u_bytes - slack;
        const size_t per_trow = 9ULL * static_cast<size_t>(Win)
                              * (static_cast<size_t>(Cin) + static_cast<size_t>(Cout)) * 2ULL;
        int32_t th_chunk = static_cast<int32_t>(avail / per_trow);
        if (th_chunk > th_total) th_chunk = th_total;
        while (th_chunk >= 1) {
            size_t need = align_up(9ULL * static_cast<size_t>(th_chunk) * static_cast<size_t>(Win) * Cin * 2ULL)
                        + align_up(9ULL * static_cast<size_t>(th_chunk) * static_cast<size_t>(Win) * static_cast<size_t>(Cout) * 2ULL);
            if (need <= avail) break;
            --th_chunk;
        }
        if (th_chunk < 1) return 0;

        /* K-17a: FP16 C16F sparse-9-batch Winograd path (GeForce 2:1 TC). */
        if (vae_use_wino_fp16(cc_major, cc_minor)) {
            const int32_t cvv4_in = Cin >> 2, cvv4_out = Cout >> 2;
            const bool f16_ok = (Cin & 3) == 0 && cvv4_in > 0 && ((cvv4_in & (cvv4_in - 1)) == 0) && cvv4_in <= 256 &&
                                (Cout & 3) == 0 && cvv4_out > 0 && ((cvv4_out & (cvv4_out - 1)) == 0) && cvv4_out <= 256 &&
                                tw <= 65535 && th_total <= 65535 &&
                                ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 7u) == 0u &&
                                ((reinterpret_cast<uintptr_t>(cv.b) & 15u) == 0u);
            if (f16_ok) {
                __half* U = reinterpret_cast<__half*>(d_im2col);
                {
                    /* K-17a bugfix: f16 filter kernels index ci2 pairs (Cin>>1), not Cin>>2! */
                    const int32_t cvv = Cin >> 1;
                    const bool p2 = (cvv > 0) && ((cvv & (cvv - 1)) == 0) && (cvv <= 256);
                    const int32_t cvsh = p2 ? ctz_pow2_i32(cvv) : -1;
                    const int32_t gx = p2
                        ? ((Cout + (256 >> cvsh) - 1) / (256 >> cvsh))
                        : static_cast<int32_t>(std::min<int64_t>((static_cast<int64_t>(Cout) * cvv + 255LL) / 256LL, 65535LL));
                    vae_wino23_up_filter_f16_kernel<<<static_cast<uint32_t>(gx), 256, 0, stream>>>(cv.w, U, Cout, Cin, cvsh);
                }
                cudaError_t fe = cudaGetLastError();
                if (fe != cudaSuccess) { *err_out = fe; return -1; }
                const int32_t n_chunks = (th_total + th_chunk - 1) / th_chunk;
                for (int32_t ci = 0; ci < n_chunks; ++ci) {
                    const int32_t idx = (prefix_buf != nullptr) ? (n_chunks - 1 - ci) : ci;
                    const int32_t ty0 = idx * th_chunk;
                    int32_t th_t = th_total - ty0;
                    if (th_t > th_chunk) th_t = th_chunk;
                    const int64_t read_hi = std::min<int64_t>(Hin, static_cast<int64_t>(ty0) + th_t + 1);
                    const __nv_bfloat16* chunk_src = (prefix_buf != nullptr && 4LL * ty0 < read_hi) ? prefix_buf : src;
                    const int32_t P = th_t * tw;
                    size_t off = u_bytes;
                    __half* V = reinterpret_cast<__half*>(d_im2col + off);
                    off = align_up(off + 9ULL * P * Cin * 2ULL);
                    __half* M = reinterpret_cast<__half*>(d_im2col + off);
                    if (off + align_up(9ULL * P * static_cast<size_t>(Cout) * 2ULL) > im2col_bytes) {
                        if (ci == 0) return 0;
                        *err_out = cudaErrorMemoryAllocation;
                        return -1;
                    }
                    {
                        if (!vae_no_wino_u4() && (Cin >= 128) && (Cin <= 512) && ((Cin & (Cin - 1)) == 0) &&
                            ((((uintptr_t)chunk_src | (uintptr_t)V) & 15u) == 0u)) {
                            const int32_t cvsh8 = ctz_pow2_i32(Cin >> 3);
                            const int32_t tpb = 256 >> cvsh8;
                            dim3 grid(static_cast<uint32_t>((tw + tpb - 1) / tpb), static_cast<uint32_t>(th_t), 1u);
                            vae_wino23_up_input_u4_f16_kernel<<<grid, 256, 0, stream>>>(chunk_src, V, Hin, Win, Cin, tw, th_t, ty0, cvsh8);
                        } else {
                            const int32_t cvsh4 = ctz_pow2_i32(cvv4_in);
                            const int32_t tpb = 256 >> cvsh4;
                            dim3 grid(static_cast<uint32_t>((tw + tpb - 1) / tpb), static_cast<uint32_t>(th_t), 1u);
                            vae_wino23_up_input_u2_f16_kernel<<<grid, 256, 0, stream>>>(chunk_src, V, Hin, Win, Cin, tw, th_t, ty0, cvsh4);
                        }
                    }
                    fe = cudaGetLastError();
                    if (fe != cudaSuccess) { *err_out = fe; return -1; }
                    fe = run_gemm(reinterpret_cast<const __nv_bfloat16*>(V), reinterpret_cast<const __nv_bfloat16*>(U),
                                  M, P, Cout, Cin, false, false, false, nullptr, stream, nullptr, /*batch=*/9,
                                  /*fp16_c16f=*/true);
                    if (fe != cudaSuccess) { *err_out = fe; return -1; }
                    {
                        const int32_t cvsh4 = ctz_pow2_i32(cvv4_out);
                        const int32_t tpb = 256 >> cvsh4;
                        dim3 grid(static_cast<uint32_t>((tw + tpb - 1) / tpb), static_cast<uint32_t>(th_t), 1u);
                        /* K-20a: fuse GN-32 epilogue for supported Cout when buffers provided. */
                        const bool emit_gn = want_gn && !vae_no_fused_gn() && gn_sum_cta != nullptr && gn_sq_cta != nullptr &&
                                             (Cout == 128 || Cout == 256 || Cout == 512);
                        if (emit_gn) {
                            vae_wino23_up_output_u2_f16_kernel<true><<<grid, 256, 0, stream>>>(
                                M, cv.b, dst, Win << 1, Cout, tw, th_t, ty0, cvsh4, gn_sum_cta, gn_sq_cta);
                        } else {
                            vae_wino23_up_output_u2_f16_kernel<false><<<grid, 256, 0, stream>>>(
                                M, cv.b, dst, Win << 1, Cout, tw, th_t, ty0, cvsh4);
                        }
                    }
                    fe = cudaGetLastError();
                    if (fe != cudaSuccess) { *err_out = fe; return -1; }
                }
                /* K-20a: publish the producer-fused GN cache descriptor for `dst` iff we emitted. */
                if (want_gn && !vae_no_fused_gn() && gn_sum_cta != nullptr && gn_sq_cta != nullptr &&
                    (Cout == 128 || Cout == 256 || Cout == 512)) {
                    const int32_t tpb_o = 256 >> ctz_pow2_i32(Cout >> 2);
                    const int32_t gdx = (tw + tpb_o - 1) / tpb_o;
                    gn_stat_ptr = dst;
                    gn_stat_H = Hin << 1; gn_stat_W = Win << 1; gn_stat_C = Cout;   /* output dims match next prepare_gn */
                    gn_stat_nctas = static_cast<int32_t>(static_cast<int64_t>(th_total) * gdx);
                    gn_stat_sum = gn_sum_cta; gn_stat_sq = gn_sq_cta;
                    if (emitted_gn) *emitted_gn = true;
                }
                return 1;
            }
        }

        /* Filter transform once into head of d_im2col. */
        __nv_bfloat16* U = reinterpret_cast<__nv_bfloat16*>(d_im2col);
        {
            const int32_t cvv_f = Cin >> 1;
            if (((cvv_f & (cvv_f - 1)) == 0) && cvv_f <= 256 && Cout <= 65535) {
                const int32_t cvsh = ctz_pow2_i32(cvv_f);
                const int32_t rpb = 256 >> cvsh;
                const int32_t gx = (Cout + rpb - 1) / rpb;
                vae_wino23_up_filter_kernel<<<static_cast<uint32_t>(gx), 256, 0, stream>>>(cv.w, U, Cout, Cin, cvsh);
            } else {
                int64_t tot = static_cast<int64_t>(Cout) * cvv_f;
                int64_t blk = (tot + 255LL) / 256LL;
                if (blk > 65535LL) blk = 65535LL;
                vae_wino23_up_filter_kernel<<<static_cast<uint32_t>(blk), 256, 0, stream>>>(cv.w, U, Cout, Cin, -1);
            }
        }
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { *err_out = e; return -1; }

        const bool allow_u2 = !vae_no_wino_u2();
        const int32_t cvv_in = Cin >> 1, cvv_out = Cout >> 1;
        /* K-21a: fuse GN-32 epilogue into the BF16 upsample Winograd output kernel when possible. */
        const bool can_emit_gn = want_gn && !vae_no_fused_gn() && gn_sum_cta != nullptr && gn_sq_cta != nullptr &&
                                 (Cout == 128 || Cout == 256 || Cout == 512);
        bool all_emitted = can_emit_gn; int32_t chunks_run = 0;
        const int32_t n_chunks_bf = (th_total + th_chunk - 1) / th_chunk;
        for (int32_t ci = 0; ci < n_chunks_bf; ++ci) {
            const int32_t idx = (prefix_buf != nullptr) ? (n_chunks_bf - 1 - ci) : ci;
            const int32_t ty0 = idx * th_chunk;
            int32_t th_t = th_total - ty0;
            if (th_t > th_chunk) th_t = th_chunk;
            const int64_t read_hi = std::min<int64_t>(Hin, static_cast<int64_t>(ty0) + th_t + 1);
            const __nv_bfloat16* chunk_src = (prefix_buf != nullptr && 4LL * ty0 < read_hi) ? prefix_buf : src;
            const int32_t P = th_t * tw;

            size_t off = u_bytes;
            __nv_bfloat16* V = reinterpret_cast<__nv_bfloat16*>(d_im2col + off);
            off = align_up(off + 9ULL * P * Cin * 2ULL);
            __nv_bfloat16* M = reinterpret_cast<__nv_bfloat16*>(d_im2col + off);
            if (off + align_up(9ULL * P * static_cast<size_t>(Cout) * 2ULL) > im2col_bytes) {
                if (ci == 0) return 0;
                *err_out = cudaErrorMemoryAllocation;
                return -1;
            }

            /* Input transform. */
            {
                const int32_t cvv4_in = Cin >> 2;
                if (allow_u2 && (Cin & 3) == 0 && cvv4_in > 0 &&
                    ((cvv4_in & (cvv4_in - 1)) == 0) && cvv4_in <= 256 &&
                    tw <= 65535 && th_t <= 65535 &&
                    ((((uintptr_t)chunk_src | (uintptr_t)V) & 7u) == 0u)) {
                    const int32_t cvsh4 = ctz_pow2_i32(cvv4_in);
                    const int32_t tpb = 256 >> cvsh4;
                    dim3 grid(static_cast<uint32_t>((tw + tpb - 1) / tpb), static_cast<uint32_t>(th_t), 1u);
                    vae_wino23_up_input_u2_kernel<<<grid, 256, 0, stream>>>(chunk_src, V, Hin, Win, Cin, tw, th_t, ty0, cvsh4);
                } else if (((cvv_in & (cvv_in - 1)) == 0) && cvv_in <= 256 && tw <= 65535 && th_t <= 65535) {
                    const int32_t cvsh = ctz_pow2_i32(cvv_in);
                    const int32_t tpb = 256 >> cvsh;
                    dim3 grid(static_cast<uint32_t>((tw + tpb - 1) / tpb), static_cast<uint32_t>(th_t), 1u);
                    vae_wino23_up_input_kernel<<<grid, 256, 0, stream>>>(chunk_src, V, Hin, Win, Cin, tw, th_t, ty0, cvsh);
                } else {
                    int64_t tot = static_cast<int64_t>(P) * cvv_in;
                    int64_t blk = (tot + 255LL) / 256LL;
                    if (blk > 65535LL) blk = 65535LL;
                    vae_wino23_up_input_kernel<<<static_cast<uint32_t>(blk), 256, 0, stream>>>(chunk_src, V, Hin, Win, Cin, tw, th_t, ty0, -1);
                }
            }
            e = cudaGetLastError();
            if (e != cudaSuccess) { *err_out = e; return -1; }

            /* Strided-batched GEMM: M[b,P,Cout] = V[b,P,Cin] @ U[b,Cout,Cin]^T. */
            e = run_gemm(V, U, M, P, Cout, Cin, false, false, false, nullptr, stream, nullptr, /*batch=*/9);
            if (e != cudaSuccess) { *err_out = e; return -1; }

            /* Output inverse transform + bias. */
            {
                const int32_t cvv4_out = Cout >> 2;
                if (allow_u2 && (Cout & 3) == 0 && cvv4_out > 0 &&
                    ((cvv4_out & (cvv4_out - 1)) == 0) && cvv4_out <= 256 &&
                    tw <= 65535 && th_t <= 65535 &&
                    ((((uintptr_t)M | (uintptr_t)dst) & 7u) == 0u && ((uintptr_t)cv.b & 15u) == 0u)) {
                    const int32_t cvsh4 = ctz_pow2_i32(cvv4_out);
                    const int32_t tpb = 256 >> cvsh4;
                    dim3 grid(static_cast<uint32_t>((tw + tpb - 1) / tpb), static_cast<uint32_t>(th_t), 1u);
                    if (can_emit_gn) {
                        vae_wino23_up_output_u2_kernel<true><<<grid, 256, 0, stream>>>(
                            M, cv.b, dst, Win << 1, Cout, tw, th_t, ty0, cvsh4, gn_sum_cta, gn_sq_cta);
                    } else {
                        vae_wino23_up_output_u2_kernel<false><<<grid, 256, 0, stream>>>(
                            M, cv.b, dst, Win << 1, Cout, tw, th_t, ty0, cvsh4);
                    }
                } else if (((cvv_out & (cvv_out - 1)) == 0) && cvv_out <= 256 && tw <= 65535 && th_t <= 65535) {
                    all_emitted = false;
                    const int32_t cvsh = ctz_pow2_i32(cvv_out);
                    const int32_t tpb = 256 >> cvsh;
                    dim3 grid(static_cast<uint32_t>((tw + tpb - 1) / tpb), static_cast<uint32_t>(th_t), 1u);
                    vae_wino23_up_output_kernel<<<grid, 256, 0, stream>>>(M, cv.b, dst, Win << 1, Cout, tw, th_t, ty0, cvsh);
                } else {
                    all_emitted = false;
                    int64_t tot = static_cast<int64_t>(P) * cvv_out;
                    int64_t blk = (tot + 255LL) / 256LL;
                    if (blk > 65535LL) blk = 65535LL;
                    vae_wino23_up_output_kernel<<<static_cast<uint32_t>(blk), 256, 0, stream>>>(M, cv.b, dst, Win << 1, Cout, tw, th_t, ty0, -1);
                }
            }
            e = cudaGetLastError();
            if (e != cudaSuccess) { *err_out = e; return -1; }
            ++chunks_run;
        }
        /* K-21a: publish the producer-fused GN cache descriptor for `dst` iff every chunk emitted. */
        if (chunks_run > 0 && all_emitted) {
            const int32_t tpb_o = 256 >> ctz_pow2_i32(Cout >> 2);
            const int32_t gdx = (tw + tpb_o - 1) / tpb_o;
            gn_stat_ptr = dst;
            gn_stat_H = Hin << 1; gn_stat_W = Win << 1; gn_stat_C = Cout;   /* output dims match next prepare_gn */
            gn_stat_nctas = static_cast<int32_t>(static_cast<int64_t>(th_total) * gdx);
            gn_stat_sum = gn_sum_cta; gn_stat_sq = gn_sq_cta;
            if (emitted_gn) *emitted_gn = true;
        }
        return 1;
    }

    /* Fused 2x nearest upsample + 3x3 conv from src [Hin, Win, C] -> dst [2*Hin, 2*Win, C]. */
    cudaError_t run_upsample_conv3x3(
        const __nv_bfloat16* src, __nv_bfloat16* dst, int32_t Hin, int32_t Win,
        const ConvW& cv, cudaStream_t stream, bool want_gn = false)
    {
        /* K-6: 9-batch sparse Winograd fast path (skip when FDIT_VAE_CONV_MODE=im2col golden ref). */
        {
            bool use_wino = true;
            if (const char* s = std::getenv("FDIT_VAE_CONV_MODE")) {
                if (strcmp(s, "im2col") == 0) use_wino = false;
            }
            if (use_wino && cv.ksz == 3 && cv.c_in >= 128 && cv.c_out >= 128
                && (cv.c_in & 7) == 0 && (cv.c_out & 7) == 0 && cv.c_out == cv.c_out_pad
                && Hin >= 1 && Win >= 1) {
                /* K-20a: allocate disjoint GN stats slab for fused emission on dst. */
                float* gn_sum = nullptr; float* gn_sq = nullptr;
                if (want_gn && !vae_no_fused_gn() && (!vae_no_wino_u2() || vae_use_wino_fp16(cc_major, cc_minor)) &&
                    (cv.c_out == 128 || cv.c_out == 256 || cv.c_out == 512)) {
                    const size_t src_bytes = size_t(Hin) * Win * cv.c_in * 2u;
                    const size_t dst_bytes = size_t(Hin << 1) * (Win << 1) * cv.c_out * 2u;
                    const int32_t tpb_o = 256 >> ctz_pow2_i32(cv.c_out >> 2);
                    const int64_t nctas = static_cast<int64_t>(Hin) * ((Win + tpb_o - 1) / tpb_o);
                    const size_t need = static_cast<size_t>(nctas) * 32u * sizeof(float) * 2u;
                    uint8_t* base = try_alloc_gn_slab(need, src, src_bytes, dst, dst_bytes, nullptr, 0, stream);
                    if (base != nullptr) {
                        gn_sum = reinterpret_cast<float*>(base);
                        gn_sq  = reinterpret_cast<float*>(base + static_cast<size_t>(nctas) * 32u * sizeof(float));
                    }
                }
                cudaError_t werr = cudaSuccess;
                bool emitted = false;
                int wr = run_upsample_conv3x3_winograd23(src, dst, Hin, Win, cv, stream, &werr,
                                                         nullptr, 0, want_gn && gn_sum != nullptr, gn_sum, gn_sq, &emitted);
                if (wr == 1) { if (!emitted) clear_gn_stat(); return cudaSuccess; }
                if (wr == -1) { clear_gn_stat(); return werr; }
            }
        }
        /* K-20a: im2col fallback writes dst without GN emission — invalidate stale descriptor. */
        clear_gn_stat();
        int32_t Hout = Hin << 1;
        int32_t Wout = Win << 1;
        size_t row_col_bytes = static_cast<size_t>(Wout) * static_cast<size_t>(cv.c_in) * 9u * 2u;
        int32_t h_chunk = static_cast<int32_t>(im2col_bytes / row_col_bytes);
        if (h_chunk < 1) h_chunk = 1;
        if (h_chunk > Hout) h_chunk = Hout;
        __nv_bfloat16* col_ptr = reinterpret_cast<__nv_bfloat16*>(d_im2col);
        for (int32_t y0 = 0; y0 < Hout; y0 += h_chunk) {
            int32_t ch = Hout - y0;
            if (ch > h_chunk) ch = h_chunk;
            const int32_t cvv = cv.c_in >> 3;
            const int64_t rowpix = static_cast<int64_t>(Wout) * cvv;
            const int64_t yblk64 = (rowpix + 255LL) / 256LL;
            if (cvv > 0 && ch > 0 && ch <= 65535 && yblk64 > 0 && yblk64 <= 65535 && (256 % cvv) == 0) {
                dim3 sgrid(1u, static_cast<uint32_t>(yblk64), static_cast<uint32_t>(ch));
                vae_im2col_3x3_upsample2x_struct_kernel<<<sgrid, 256, 0, stream>>>(
                    src, col_ptr, Hin, Win, cv.c_in, y0, ch, ctz_pow2_i32(cvv));
            } else {
                int64_t vecs = static_cast<int64_t>(ch) * Wout * 9LL * cvv;
                int64_t blk = (vecs + 255LL) / 256LL;
                if (blk > 8192LL) blk = 8192LL;
                vae_im2col_3x3_upsample2x_kernel<<<static_cast<uint32_t>(blk), 256, 0, stream>>>(
                    src, col_ptr, Hin, Win, cv.c_in, y0, ch);
            }
            int32_t m_pix = ch * Wout;
            __nv_bfloat16* dp = dst + static_cast<int64_t>(y0) * Wout * cv.c_out;
            bool bias_applied = false;
            cudaError_t e = run_gemm(col_ptr, cv.w, dp, m_pix, cv.c_out, 9 * cv.c_in, false, false, false,
                                     cv.b_bf16, stream, &bias_applied);
            if (e != cudaSuccess) return e;
            if (!bias_applied) {
                int64_t oe = static_cast<int64_t>(m_pix) * cv.c_out;
                int64_t oblk = (oe + 255LL) / 256LL;
                if (oblk > 4096LL) oblk = 4096LL;
                vae_add_bias_bf16_kernel<<<static_cast<uint32_t>(oblk), 256, 0, stream>>>(dp, cv.b, nullptr, m_pix, cv.c_out);
            }
            e = cudaGetLastError();
            if (e != cudaSuccess) return e;
        }
        return cudaSuccess;
    }

    /* K-19a: In-place bottom-to-top upsample helper. Returns 1=handled in-place,
     * 0=fallback before touching buf_a, -1=CUDA error in *err_out. */
    int run_upsample_conv3x3_inplace(__nv_bfloat16* buf_a, __nv_bfloat16* buf_b, int32_t H, int32_t W,
                                      const ConvW& cv, cudaStream_t stream, cudaError_t* err_out,
                                      bool want_gn = false) {
        if (vae_no_inplace_up()) return 0;
        if (cv.ksz != 3 || cv.c_in != cv.c_out || cv.c_in < 128 || cv.c_out < 128) return 0;
        if ((cv.c_in & 7) != 0 || (cv.c_out & 7) != 0 || cv.c_out != cv.c_out_pad) return 0;
        if (H < 1 || W < 1) return 0;
        if (const char* s = std::getenv("FDIT_VAE_CONV_MODE")) {
            if (strcmp(s, "im2col") == 0) return 0;
        }

        /* prefix_rows over the SAME forward chunk indices that winograd23 reverses:
         * unsafe chunks (4*ty0 < read_hi) read the buf_b snapshot instead of buf_a. */
        const size_t u_bytes = align_up(9ULL * static_cast<size_t>(cv.c_out) * cv.c_in * 2ULL);
        const size_t slack = 4096u;
        if (u_bytes + slack >= im2col_bytes) return 0;
        const size_t avail = im2col_bytes - u_bytes - slack;
        const size_t per_trow = 9ULL * static_cast<size_t>(W) * (static_cast<size_t>(cv.c_in) + static_cast<size_t>(cv.c_out)) * 2ULL;
        int32_t th_chunk = static_cast<int32_t>(avail / per_trow);
        if (th_chunk > H) th_chunk = H;
        while (th_chunk >= 1) {
            size_t need = align_up(9ULL * static_cast<size_t>(th_chunk) * static_cast<size_t>(W) * cv.c_in * 2ULL)
                        + align_up(9ULL * static_cast<size_t>(th_chunk) * static_cast<size_t>(W) * static_cast<size_t>(cv.c_out) * 2ULL);
            if (need <= avail) break;
            --th_chunk;
        }
        if (th_chunk < 1) return 0;

        const int32_t n_chunks = (H + th_chunk - 1) / th_chunk;
        int32_t prefix_rows = 0, prev_read_hi = 0;
        for (int32_t idx = 0; idx < n_chunks; ++idx) {
            const int32_t ty0 = idx * th_chunk;
            const int32_t th_t = (H - ty0 < th_chunk) ? (H - ty0) : th_chunk;
            const int64_t read_hi = std::min<int64_t>(H, static_cast<int64_t>(ty0) + th_t + 1);
            if (4LL * ty0 < read_hi) {
                /* Unsafe: reads buf_b snapshot, exempt from clobber checks. */
                if (read_hi > prefix_rows) prefix_rows = static_cast<int32_t>(read_hi);
            } else {
                /* Safe: reads buf_a. Winograd runs descending, so this chunk's write region
                 * [4*ty0, 4*(ty0+th_t)) in input-row bytes must not clobber any EARLIER-processed
                 * (larger-ty0) safe chunk's read region [ty0j, rhj). Since rhj <= ty0+1 <= 4*ty0
                 * for ty0 >= 1, only prev_read_hi matters. */
                if (4LL * ty0 < prev_read_hi) return 0; /* clobber -> fallback */
                prev_read_hi = static_cast<int32_t>(read_hi);
            }
        }
        if (prefix_rows <= 0 || prefix_rows >= H) return 0;

        /* Copy only prefix rows to buf_b, then run winograd in descending order. */
        const size_t prefix_b = static_cast<size_t>(prefix_rows) * W * cv.c_in * 2u;
        if (prefix_b > buf_b_bytes) return 0;
        cudaError_t e = cudaMemcpyAsync(buf_b, buf_a, prefix_b, cudaMemcpyDeviceToDevice, stream);
        if (e != cudaSuccess) { *err_out = e; return -1; }

        /* K-20a: allocate disjoint GN stats slab for fused emission on buf_a (in-place output). */
        float* gn_sum = nullptr; float* gn_sq = nullptr;
        if (want_gn && !vae_no_fused_gn() && (!vae_no_wino_u2() || vae_use_wino_fp16(cc_major, cc_minor)) &&
            (cv.c_out == 128 || cv.c_out == 256 || cv.c_out == 512)) {
            const size_t out_bytes = size_t(H << 1) * (W << 1) * cv.c_out * 2u;
            const int32_t tpb_o = 256 >> ctz_pow2_i32(cv.c_out >> 2);
            const int64_t nctas = static_cast<int64_t>(H) * ((W + tpb_o - 1) / tpb_o);
            const size_t need = static_cast<size_t>(nctas) * 32u * sizeof(float) * 2u;
            uint8_t* base = try_alloc_gn_slab(need, buf_a, out_bytes, buf_b, prefix_b, nullptr, 0, stream);
            if (base != nullptr) {
                gn_sum = reinterpret_cast<float*>(base);
                gn_sq  = reinterpret_cast<float*>(base + static_cast<size_t>(nctas) * 32u * sizeof(float));
            }
        }
        bool emitted = false;
        int wr = run_upsample_conv3x3_winograd23(buf_a, buf_a, H, W, cv, stream, err_out, buf_b, prefix_rows,
                                                 want_gn && gn_sum != nullptr, gn_sum, gn_sq, &emitted);
        if (wr != 1 || !emitted) clear_gn_stat();
        return wr; /* winograd23 returns 0 only BEFORE any write to buf_a. */
    }

    cudaError_t run_conv1x1(
        const __nv_bfloat16* x, __nv_bfloat16* out, int32_t npix,
        const ConvW& cv, bool add_to_out, cudaStream_t stream)
    {
        /* K-20a: overwriting the cached GN stats tensor invalidates the descriptor. */
        if (out == gn_stat_ptr) clear_gn_stat();
        bool bias_applied = false;
        cudaError_t e = run_gemm(x, cv.w, out, npix, cv.c_out, cv.c_in, false, false, add_to_out,
                                 cv.b_bf16, stream, &bias_applied);
        if (e != cudaSuccess) return e;
        if (!bias_applied) {
            int64_t oe = static_cast<int64_t>(npix) * cv.c_out;
            int64_t oblk = (oe + 255LL) / 256LL;
            if (oblk > 4096LL) oblk = 4096LL;
            vae_add_bias_bf16_kernel<<<static_cast<uint32_t>(oblk), 256, 0, stream>>>(out, cv.b, nullptr, npix, cv.c_out);
        }
        return cudaGetLastError();
    }

    /* ResBlock: input in d_buf_a [H, W, Cin] -> output in d_buf_a [H, W, Cout] using d_buf_b as h! */
    cudaError_t run_resblock(
        const ResBlockW& rb, int32_t H, int32_t W,
        int32_t& gn_cursor, int32_t gn_mode, float gn_alpha, cudaStream_t stream,
        bool conv2_want_gn = true)
    {
        int32_t g1 = gn_cursor++;
        int32_t g2 = gn_cursor++;
        /* 1. h (d_buf_b) = conv1(silu(norm1(x in d_buf_a))) — K-20a: emit fused GN stats for norm2. */
        cudaError_t e = run_conv3x3(d_buf_a, d_buf_b, H, W, rb.conv1, &rb.norm1, g1, gn_mode, gn_alpha,
                                    nullptr, false, nullptr, stream, /*opt_rgb8_out=*/nullptr, /*want_gn=*/true);
        if (e != cudaSuccess) return e;

        /* 2. Handle nin_shortcut for both shrinking (decoder: 512->256, 256->128) and
         *    expanding (encoder: 128->256, 256->512) channel transitions with zero extra VRAM. */
        const __nv_bfloat16* res_ptr = d_buf_a;
        if (rb.has_shortcut) {
            const int32_t npix = H * W;
            if (rb.shortcut.c_in < rb.shortcut.c_out) {
                /* S0-b encoder expanding shortcut (128->256 @ H/2, 256->512 @ H/4): place output
                 * in disjoint upper tail of d_buf_a (single GEMM, zero D2D copy!). */
                const size_t dst_b = static_cast<size_t>(npix) * static_cast<size_t>(rb.shortcut.c_out) * 2u;
                const size_t off_b = align_up(dst_b);
                if (off_b + dst_b <= buf_a_bytes) {
                    __nv_bfloat16* tmp = d_buf_a + (off_b / 2u);
                    e = run_conv1x1(d_buf_a, tmp, npix, rb.shortcut, false, stream);
                    if (e != cudaSuccess) return e;
                    res_ptr = tmp;
                } else {
                    /* Safe back-to-front chunked staging via d_im2col when d_buf_a tail is tight. */
                    int32_t chunk_pix = static_cast<int32_t>(im2col_bytes / (static_cast<size_t>(rb.shortcut.c_out) * 2u));
                    if (chunk_pix < 1) chunk_pix = 1;
                    if (chunk_pix > npix) chunk_pix = npix;
                    __nv_bfloat16* stg = reinterpret_cast<__nv_bfloat16*>(d_im2col);
                    for (int32_t p1 = npix; p1 > 0; ) {
                        int32_t cp = (p1 < chunk_pix) ? p1 : chunk_pix;
                        int32_t p0 = p1 - cp;
                        e = run_conv1x1(d_buf_a + static_cast<int64_t>(p0) * rb.shortcut.c_in,
                                        stg, cp, rb.shortcut, false, stream);
                        if (e != cudaSuccess) return e;
                        e = cudaMemcpyAsync(d_buf_a + static_cast<int64_t>(p0) * rb.shortcut.c_out, stg,
                                            static_cast<size_t>(cp) * static_cast<size_t>(rb.shortcut.c_out) * 2u,
                                            cudaMemcpyDeviceToDevice, stream);
                        if (e != cudaSuccess) return e;
                        p1 = p0;
                    }
                }
            } else {
                int32_t chunk_pix = static_cast<int32_t>(im2col_bytes / (static_cast<size_t>(rb.shortcut.c_out) * 2u));
                if (chunk_pix < 1) chunk_pix = 1;
                if (chunk_pix > npix) chunk_pix = npix;
                __nv_bfloat16* stg = reinterpret_cast<__nv_bfloat16*>(d_im2col);
                /* K-10a: when c_in >= 2*c_out and p0 > 0, direct writes to d_buf_a are strictly disjoint
                 * from unread input -> zero-copy (no stg staging, no D2D memcpy). */
                const bool zero_copy_ok = (rb.shortcut.c_in >= 2 * rb.shortcut.c_out);
                for (int32_t p0 = 0; p0 < npix; ) {
                    if (zero_copy_ok && p0 > 0) {
                        int32_t cp = npix - p0;
                        if (cp > p0) cp = p0;   /* disjointness: (p0+cp)*c_out <= 2*p0*c_out <= p0*c_in */
                        e = run_conv1x1(d_buf_a + static_cast<int64_t>(p0) * rb.shortcut.c_in,
                                        d_buf_a + static_cast<int64_t>(p0) * rb.shortcut.c_out,
                                        cp, rb.shortcut, false, stream);
                        if (e != cudaSuccess) return e;
                        p0 += cp;
                        continue;
                    }
                    int32_t cp = npix - p0;
                    if (cp > chunk_pix) cp = chunk_pix;
                    const __nv_bfloat16* xp = d_buf_a + static_cast<int64_t>(p0) * rb.shortcut.c_in;
                    e = run_conv1x1(xp, stg, cp, rb.shortcut, false, stream);
                    if (e != cudaSuccess) return e;
                    __nv_bfloat16* dp = d_buf_a + static_cast<int64_t>(p0) * rb.shortcut.c_out;
                    e = cudaMemcpyAsync(dp, stg, static_cast<size_t>(cp) * static_cast<size_t>(rb.shortcut.c_out) * 2u,
                                        cudaMemcpyDeviceToDevice, stream);
                    if (e != cudaSuccess) return e;
                    p0 += cp;
                }
            }
        }

        /* 3. d_buf_a = conv2(silu(norm2(h in d_buf_b))) + res_ptr — K-20a: emit fused GN stats for next norm. */
        return run_conv3x3(d_buf_b, d_buf_a, H, W, rb.conv2, &rb.norm2, g2, gn_mode, gn_alpha,
                           res_ptr, false, nullptr, stream, /*opt_rgb8_out=*/nullptr, conv2_want_gn);
    }

    /* Mid self-attention (D=512, single head, exact FP32 online softmax via cuBLASLt BF16 Tensor Cores!).
     * Input/output in d_buf_a [H, W, 512]; Q, K, V, norm packed in d_buf_b (4*16=64 MiB <= 256 MiB!). */
    cudaError_t run_mid_attn(int32_t H, int32_t W, int32_t& gn_cursor, int32_t gn_mode, float gn_alpha, cudaStream_t stream) {
        return run_mid_attn_block(mid_attn, H, W, gn_cursor, gn_mode, gn_alpha, stream);
    }

    cudaError_t run_mid_attn_block(const AttnBlockW& attn, int32_t H, int32_t W, int32_t& gn_cursor, int32_t gn_mode, float gn_alpha, cudaStream_t stream) {
        const int32_t N = H * W;
        const int32_t D = 512;
        int32_t gi = gn_cursor++;
        cudaError_t e = prepare_gn(d_buf_a, H, W, attn.norm, gi, gn_mode, gn_alpha, stream);
        if (e != cudaSuccess) return e;
        /* K-20a: proj_out later overwrites d_buf_a via run_conv1x1 — invalidate any cached descriptor. */
        clear_gn_stat();

        size_t stride_e = align_up(static_cast<size_t>(N) * D * 2u) / 2u;
        __nv_bfloat16* d_q    = d_buf_b;
        __nv_bfloat16* d_k    = d_buf_b + stride_e;
        __nv_bfloat16* d_v    = d_buf_b + 2u * stride_e;
        __nv_bfloat16* d_norm = d_buf_b + 3u * stride_e;

        int64_t ne = static_cast<int64_t>(N) * D;
        int64_t blk = (ne + 255LL) / 256LL;
        if (blk > 4096LL) blk = 4096LL;
        int blk_u4 = (int)(((ne >> 3) + 255) / 256);   /* u4 grid sized to vector count */
        if (blk_u4 > 4096) blk_u4 = 4096;
        if ((D & (D - 1)) == 0 && (D & 7) == 0 &&
            ((((uintptr_t)d_buf_a | (uintptr_t)d_norm) & 15u) == 0u)) {
            vae_apply_gn_rows_u4_kernel<<<static_cast<uint32_t>(blk_u4), 256, 0, stream>>>(
                d_buf_a, d_gn_eff_s, d_gn_eff_b, d_norm, W, D, 0, H, /*do_silu=*/0);
        } else {
            vae_apply_gn_rows_kernel<<<static_cast<uint32_t>(blk), 256, 0, stream>>>(
                d_buf_a, d_gn_eff_s, d_gn_eff_b, d_norm, W, D, 0, H, /*do_silu=*/0);
        }

        e = run_conv1x1(d_norm, d_q, N, attn.q, false, stream); if (e != cudaSuccess) return e;
        e = run_conv1x1(d_norm, d_k, N, attn.k, false, stream); if (e != cudaSuccess) return e;
        e = run_conv1x1(d_norm, d_v, N, attn.v, false, stream); if (e != cudaSuccess) return e;

        /* K-17a: overflow-proof scaled FP16 C16F mid.attn_1 (GeForce 2:1 TC path, zero host sync).
         * Q/K/V amax-reduced on device -> per-tensor scale -> in-place BF16->scaled FP16 convert,
         * then FP16 C16F QKT/PV GEMMs + FP16 online softmax + FP32 accumulate + BF16 finalize.
         * All scratch lives inside d_im2col (>=24 MiB guaranteed): kQBlk=1024 needs ~19.1 MiB. */
        /* K-17a bugfix: verify the FP16 slab actually fits in d_im2col before committing; else BF16 path. */
        const int32_t kKBlkF_chk = 4096;
        auto end_off_for = [&](int32_t qb, int32_t kb) -> size_t {
            return align_up(128u * 4u) + 3u * align_up(4u)
                + 2u * align_up(size_t(qb) * kb * 2u)
                + align_up(size_t(qb) * D * 2u) + align_up(size_t(qb) * D * 4u)
                + 3u * align_up(size_t(qb) * 4u);
        };
        int32_t kQBlkF_chk = (im2col_bytes >= (20ULL << 20)) ? 1024 : 512;
        uint8_t* mid_base = d_im2col;
        size_t mid_cap = im2col_bytes;
        /* K-18a: borrow dead tail of d_buf_a/d_buf_b for kQBlkF=2048 on exact 2048-mult tiles (+0 MiB VRAM). */
        if (!vae_no_tail_slab() && N >= 8192 && (N & 2047) == 0) {
            const size_t want = end_off_for(2048, kKBlkF_chk);
            TailSlab ts = pick_disjoint_tail_slab(d_buf_a, size_t(N) * D * 2u, d_buf_b, 4u * stride_e * 2u, nullptr, 0, want);
            if (ts.cap >= want) { mid_base = ts.base; mid_cap = ts.cap; kQBlkF_chk = 2048; }
        }
        const size_t end_off_chk = end_off_for(kQBlkF_chk, kKBlkF_chk);
        if (vae_use_mid_fp16(cc_major, cc_minor) && end_off_chk <= mid_cap) {
            const int32_t kQBlkF = kQBlkF_chk;
            const int32_t kKBlkF = kKBlkF_chk;
            size_t off = 0;
            float* d_amax_part = reinterpret_cast<float*>(mid_base + off); off = align_up(off + 128u * 4u);
            float* d_qsc = reinterpret_cast<float*>(mid_base + off); off = align_up(off + 4u);
            float* d_ksc = reinterpret_cast<float*>(mid_base + off); off = align_up(off + 4u);
            float* d_vsc = reinterpret_cast<float*>(mid_base + off); off = align_up(off + 4u);
            __half* d_s_h    = reinterpret_cast<__half*>(mid_base + off); off = align_up(off + size_t(kQBlkF) * kKBlkF * 2u);
            __half* d_p_h    = reinterpret_cast<__half*>(mid_base + off); off = align_up(off + size_t(kQBlkF) * kKBlkF * 2u);
            __half* d_otmp_h = reinterpret_cast<__half*>(mid_base + off); off = align_up(off + size_t(kQBlkF) * D * 2u);
            float* d_o_acc   = reinterpret_cast<float*>(mid_base + off); off = align_up(off + size_t(kQBlkF) * D * 4u);
            float* d_rm = reinterpret_cast<float*>(mid_base + off); off = align_up(off + size_t(kQBlkF) * 4u);
            float* d_rl = reinterpret_cast<float*>(mid_base + off); off = align_up(off + size_t(kQBlkF) * 4u);
            float* d_ra = reinterpret_cast<float*>(mid_base + off);

            int64_t cblk = (ne + 255LL) / 256LL; if (cblk > 4096LL) cblk = 4096LL;
            struct { __nv_bfloat16* p; float* sc; float tmax; } conv[3] = {
                { d_q, d_qsc, 8.0f }, { d_k, d_ksc, 8.0f }, { d_v, d_vsc, 4.0f } };
            for (int ci = 0; ci < 3; ++ci) {
                vae_bf16_amax_stage1_kernel<<<128, 256, 0, stream>>>(conv[ci].p, d_amax_part, ne);
                vae_amax_reduce_scale_kernel<<<1, 128, 0, stream>>>(d_amax_part, conv[ci].sc, conv[ci].tmax);
                vae_bf16_to_scaled_f16_inplace_kernel<<<static_cast<uint32_t>(cblk), 256, 0, stream>>>(
                    reinterpret_cast<uint16_t*>(conv[ci].p), conv[ci].sc, ne);
            }
            e = cudaGetLastError(); if (e != cudaSuccess) return e;

            const __half* qh = reinterpret_cast<const __half*>(d_q);
            const __half* kh = reinterpret_cast<const __half*>(d_k);
            const __half* vh = reinterpret_cast<const __half*>(d_v);
            const float scaleF = rsqrtf(static_cast<float>(D));
            __nv_bfloat16* d_aoutF = d_norm; /* reuse dead d_norm */
            for (int32_t q0 = 0; q0 < N; q0 += kQBlkF) {
                int32_t qb = (N - q0 < kQBlkF) ? (N - q0) : kQBlkF;
                vae_attn_init_rows_kernel<<<(qb + 63) / 64, 64, 0, stream>>>(d_rm, d_rl, qb);
                /* FP16 PV writes FP16 o_tmp -> FP32 accum always runs; zero o_acc so alpha=0 first block is exact. */
                if (cudaMemsetAsync(d_o_acc, 0, size_t(qb) * D * 4u, stream) != cudaSuccess) return cudaErrorUnknown;
                const __half* qp = qh + static_cast<int64_t>(q0) * D;
                for (int32_t k0 = 0; k0 < N; k0 += kKBlkF) {
                    int32_t kb = (N - k0 < kKBlkF) ? (N - k0) : kKBlkF;
                    const __half* kp = kh + static_cast<int64_t>(k0) * D;
                    const __half* vp = vh + static_cast<int64_t>(k0) * D;
                    e = run_gemm(reinterpret_cast<const __nv_bfloat16*>(qp), reinterpret_cast<const __nv_bfloat16*>(kp),
                                 d_s_h, qb, kb, D, /*out_f32=*/false, /*pv_mode=*/false, /*beta1=*/false,
                                 nullptr, stream, nullptr, /*batch=*/1, /*fp16_c16f=*/true);
                    if (e != cudaSuccess) return e;
                    vae_online_softmax_f16_kernel<<<static_cast<uint32_t>(qb), 256, 0, stream>>>(
                        d_s_h, d_p_h, d_rm, d_rl, d_ra, qb, kb, scaleF, d_qsc, d_ksc);
                    e = run_gemm(reinterpret_cast<const __nv_bfloat16*>(d_p_h), reinterpret_cast<const __nv_bfloat16*>(vp),
                                 d_otmp_h, qb, D, kb, /*out_f32=*/false, /*pv_mode=*/true, /*beta1=*/false,
                                 nullptr, stream, nullptr, /*batch=*/1, /*fp16_c16f=*/true);
                    if (e != cudaSuccess) return e;
                    const bool dvecF = (D > 0) && ((D & 3) == 0) && ((D & (D - 1)) == 0) &&
                                       ((((uintptr_t)d_o_acc) & 15u) == 0u) && ((((uintptr_t)d_otmp_h) & 7u) == 0u);
                    const int64_t qdF = dvecF ? (static_cast<int64_t>(qb) * (D >> 2)) : (static_cast<int64_t>(qb) * D);
                    vae_attn_accum_f16_kernel<<<static_cast<uint32_t>((qdF + 255) / 256), 256, 0, stream>>>(
                        d_o_acc, d_otmp_h, d_ra, qb, D);
                }
                int32_t qd = qb * D;
                vae_attn_finalize_scaled_kernel<<<(qd + 255) / 256, 256, 0, stream>>>(
                    d_o_acc, d_rl, d_aoutF + static_cast<int64_t>(q0) * D, qb, D, d_vsc);
                e = cudaGetLastError();
                if (e != cudaSuccess) return e;
            }
            /* proj_out + residual into d_buf_a */
            return run_conv1x1(d_aoutF, d_buf_a, N, attn.proj_out, /*add_to_out=*/true, stream);
        }

        /* Partition d_im2col (~14.01 MiB total <= 48 MiB) for tiled online-softmax attention! */
        constexpr int32_t kQBlk = 512;
        constexpr int32_t kKBlk = 4096;
        size_t off = 0;
        float* d_s         = reinterpret_cast<float*>(mid_base + off); off = align_up(off + size_t(kQBlk) * kKBlk * 4u);
        __nv_bfloat16* d_p = reinterpret_cast<__nv_bfloat16*>(mid_base + off); off = align_up(off + size_t(kQBlk) * kKBlk * 2u);
        float* d_o_acc     = reinterpret_cast<float*>(mid_base + off); off = align_up(off + size_t(kQBlk) * D * 4u);
        float* d_o_tmp     = reinterpret_cast<float*>(mid_base + off); off = align_up(off + size_t(kQBlk) * D * 4u);
        float* d_rm        = reinterpret_cast<float*>(mid_base + off); off = align_up(off + size_t(kQBlk) * 4u);
        float* d_rl        = reinterpret_cast<float*>(mid_base + off); off = align_up(off + size_t(kQBlk) * 4u);
        float* d_ra        = reinterpret_cast<float*>(mid_base + off);

        const float scale = rsqrtf(static_cast<float>(D));
        __nv_bfloat16* d_aout = d_norm; /* reuse dead d_norm */
        for (int32_t q0 = 0; q0 < N; q0 += kQBlk) {
            int32_t qb = (N - q0 < kQBlk) ? (N - q0) : kQBlk;
            vae_attn_init_rows_kernel<<<(qb + 63) / 64, 64, 0, stream>>>(d_rm, d_rl, qb);
            /* K-11a: k0==0 GEMM writes d_o_acc directly (beta=0) -> skip memset AND accum kernel. */
            const __nv_bfloat16* qp = d_q + static_cast<int64_t>(q0) * D;
            for (int32_t k0 = 0; k0 < N; k0 += kKBlk) {
                int32_t kb = (N - k0 < kKBlk) ? (N - k0) : kKBlk;
                const __nv_bfloat16* kp = d_k + static_cast<int64_t>(k0) * D;
                const __nv_bfloat16* vp = d_v + static_cast<int64_t>(k0) * D;
                e = run_gemm(qp, kp, d_s, qb, kb, D, /*out_f32=*/true, /*pv_mode=*/false, /*beta1=*/false, nullptr, stream);
                if (e != cudaSuccess) return e;
                vae_online_softmax_kernel<<<static_cast<uint32_t>(qb), 256, 0, stream>>>(
                    d_s, d_p, d_rm, d_rl, d_ra, qb, kb, scale);
                e = run_gemm(d_p, vp, (k0 == 0) ? d_o_acc : d_o_tmp, qb, D, kb, /*out_f32=*/true, /*pv_mode=*/true, /*beta1=*/false, nullptr, stream);
                if (e != cudaSuccess) return e;
                if (k0 > 0) {
                    /* K-11a fix: 4x-fewer idle threads when the kernel's float4 vec path applies (D pow2-mult-of-4, 16B-aligned). */
                    const bool dvec = (D > 0) && ((D & 3) == 0) && ((D & (D - 1)) == 0) &&
                                      ((((uintptr_t)d_o_acc) | ((uintptr_t)d_o_tmp)) & 15u) == 0u;
                    const int64_t qd = dvec ? (static_cast<int64_t>(qb) * (D >> 2)) : (static_cast<int64_t>(qb) * D);
                    vae_attn_accum_kernel<<<static_cast<uint32_t>((qd + 255) / 256), 256, 0, stream>>>(d_o_acc, d_o_tmp, d_ra, qb, D);
                }
            }
            int32_t qd = qb * D;
            vae_attn_finalize_kernel<<<(qd + 255) / 256, 256, 0, stream>>>(
                d_o_acc, d_rl, d_aout + static_cast<int64_t>(q0) * D, qb, D);
            e = cudaGetLastError();
            if (e != cudaSuccess) return e;
        }
        /* proj_out + residual into d_buf_a */
        return run_conv1x1(d_aout, d_buf_a, N, attn.proj_out, /*add_to_out=*/true, stream);
    }

    /* S0-b: LDM asymmetric pad (0,1,0,1) stride-2 3x3 downsample: d_buf_a [H,W,C] -> d_buf_a [H/2,W/2,C]. */
    cudaError_t run_downsample_conv3x3(int32_t H, int32_t W, const ConvW& cv, cudaStream_t stream) {
        clear_gn_stat();
        const int32_t OH = H >> 1;
        const int32_t OW = W >> 1;
        const int32_t C = cv.c_in;
        const size_t row_col_bytes = static_cast<size_t>(OW) * static_cast<size_t>(C) * 9u * 2u;
        const size_t avail = (im2col_bytes > 1024u) ? (im2col_bytes - 1024u) : 0u;
        int32_t oh_chunk = (row_col_bytes > 0u) ? static_cast<int32_t>(avail / row_col_bytes) : 1;
        if (oh_chunk < 1) oh_chunk = 1;
        if (oh_chunk > OH) oh_chunk = OH;
        if (oh_chunk > 65535) oh_chunk = 65535;
        __nv_bfloat16* col_ptr = reinterpret_cast<__nv_bfloat16*>(d_im2col);
        const int64_t row_vecs = static_cast<int64_t>(OW) * (C >> 3);
        const uint32_t yblk = static_cast<uint32_t>((row_vecs + 255LL) / 256LL);
        for (int32_t oy0 = 0; oy0 < OH; oy0 += oh_chunk) {
            int32_t ch = (OH - oy0 < oh_chunk) ? (OH - oy0) : oh_chunk;
            dim3 sgrid(1u, yblk, static_cast<uint32_t>(ch));
            vae_im2col_3x3_s2_asym_kernel<<<sgrid, 256, 0, stream>>>(
                d_buf_a, col_ptr, H, W, C, oy0, ch, OW);
            cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) return e;
            const int32_t m_pix = ch * OW;
            __nv_bfloat16* dst_p = d_buf_b + static_cast<int64_t>(oy0) * OW * cv.c_out;
            bool bias_applied = false;
            e = run_gemm(col_ptr, cv.w, dst_p, m_pix, cv.c_out, 9 * C, false, false, false,
                         cv.b_bf16, stream, &bias_applied);
            if (e != cudaSuccess) return e;
            if (!bias_applied) {
                int64_t oe = static_cast<int64_t>(m_pix) * cv.c_out;
                int64_t oblk = (oe + 255LL) / 256LL;
                if (oblk > 4096LL) oblk = 4096LL;
                vae_add_bias_bf16_kernel<<<static_cast<uint32_t>(oblk), 256, 0, stream>>>(
                    dst_p, cv.b, nullptr, m_pix, cv.c_out);
                e = cudaGetLastError();
                if (e != cudaSuccess) return e;
            }
        }
        const size_t out_bytes = static_cast<size_t>(OH) * static_cast<size_t>(OW) * static_cast<size_t>(cv.c_out) * 2u;
        return cudaMemcpyAsync(d_buf_a, d_buf_b, out_bytes, cudaMemcpyDeviceToDevice, stream);
    }

    /* S0-b: Encode NHWC padded-8 BF16 tile already staged in d_buf_b [th*16, tw*16, 8]
     * -> NCHW [128, th, tw] into out_f32 (typically d_rgb_tile) and/or out_bf16 (typically d_z_tile). */
    cudaError_t encode_tile(int32_t th, int32_t tw, int32_t gn_mode, float gn_alpha,
                            bool need_lat, float* out_f32, __nv_bfloat16* out_bf16, cudaStream_t stream) {
        pending_rgb_ev = nullptr;
        clear_gn_stat();
        /* Wave FD-W7a1: FLUX.1 latent tile [16, th, tw] <-> pixel tile [th*8, tw*8] (encoder
         * downsamples 8x total); FLUX.2 pixel tile is [th*16, tw*16] (8x + 2x2 patchify). */
        int32_t H = is_flux1_16ch ? th * 8 : th * 16;
        int32_t W = is_flux1_16ch ? tw * 8 : tw * 16;
        /* conv_in: [H, W, 8] in d_buf_b -> [H, W, 128] in d_buf_a */
        cudaError_t e = run_conv3x3(d_buf_b, d_buf_a, H, W, enc_conv_in, nullptr, -1, 0, 0.0f,
                                    nullptr, false, nullptr, stream, nullptr, /*want_gn=*/false);
        if (e != cudaSuccess) return e;

        int32_t gn_cur = 0;
        for (int lvl = 0; lvl < 4; ++lvl) {
            e = run_resblock(enc_down[lvl].block[0], H, W, gn_cur, gn_mode, gn_alpha, stream, true);
            if (e != cudaSuccess) return e;
            const bool want_after_b1 = !enc_down[lvl].has_downsample;
            e = run_resblock(enc_down[lvl].block[1], H, W, gn_cur, gn_mode, gn_alpha, stream, want_after_b1);
            if (e != cudaSuccess) return e;
            if (enc_down[lvl].has_downsample) {
                e = run_downsample_conv3x3(H, W, enc_down[lvl].downsample, stream);
                if (e != cudaSuccess) return e;
                H >>= 1;
                W >>= 1;
            }
        }
        e = run_resblock(enc_mid_b1, H, W, gn_cur, gn_mode, gn_alpha, stream, true);
        if (e != cudaSuccess) return e;
        e = run_mid_attn_block(enc_mid_attn, H, W, gn_cur, gn_mode, gn_alpha, stream);
        if (e != cudaSuccess) return e;
        e = run_resblock(enc_mid_b2, H, W, gn_cur, gn_mode, gn_alpha, stream, true);
        if (e != cudaSuccess) return e;

        const int32_t gn_last = gn_cur++; /* 22 total GN layers <= kNumGnLayers(30) */
        if (!need_lat) {
            return prepare_gn(d_buf_a, H, W, enc_norm_out, gn_last, gn_mode, gn_alpha, stream);
        }
        if (is_flux1_16ch) {
            /* Wave FD-W7a1: norm_out + SiLU + conv_out (512 -> 32): d_buf_a -> d_buf_b; optional
             * quant_conv (C->C 1x1) skipped cleanly when absent; first 16 ch = posterior mean. */
            e = run_conv3x3(d_buf_a, d_buf_b, H, W, enc_conv_out, &enc_norm_out, gn_last, gn_mode, gn_alpha,
                            nullptr, false, nullptr, stream, nullptr, /*want_gn=*/false);
            if (e != cudaSuccess) return e;
            const __nv_bfloat16* latent_src = d_buf_b;
            if (has_enc_quant_conv) {
                e = run_conv1x1(d_buf_b, d_buf_a, H * W, enc_quant_conv, false, stream);
                if (e != cudaSuccess) return e;
                latent_src = d_buf_a;
            }
            /* z_enc = (mean - shift) * scaling -> NCHW [16, th, tw] F32 (+ optional BF16). */
            const int64_t total = static_cast<int64_t>(16) * th * tw;
            vae_flux1_enc_affine_kernel<<<static_cast<uint32_t>((total + 255LL) / 256LL), 256, 0, stream>>>(
                latent_src, out_f32, out_bf16, th, tw, scaling_factor, shift_factor);
            return cudaGetLastError();
        }
        /* norm_out + SiLU + conv_out (512 -> 64): d_buf_a -> d_buf_b */
        e = run_conv3x3(d_buf_a, d_buf_b, H, W, enc_conv_out, &enc_norm_out, gn_last, gn_mode, gn_alpha,
                        nullptr, false, nullptr, stream, nullptr, /*want_gn=*/false);
        if (e != cudaSuccess) return e;
        /* quant_conv (64 -> 64 1x1): d_buf_b -> d_buf_a */
        e = run_conv1x1(d_buf_b, d_buf_a, H * W, enc_quant_conv, false, stream);
        if (e != cudaSuccess) return e;
        /* posterior.mode() (ch 0..31) + 2x2 patchify + BatchNorm -> NCHW [128, th, tw] */
        const int64_t total = static_cast<int64_t>(128) * th * tw;
        vae_patch_bn_kernel<<<static_cast<uint32_t>((total + 255LL) / 256LL), 256, 0, stream>>>(
            d_buf_a, d_bn_mean, d_bn_std, out_f32, out_bf16, th, tw);
        return cudaGetLastError();
    }

    /* S0-b: Lazy single-blob BF16 loader for encoder.* weights (~69 MiB VRAM). */
    int32_t ensure_encoder_loaded() {
        if (encoder_loaded) return 0;
        if (model_path.empty()) return -2;
        auto t0 = std::chrono::steady_clock::now();
        fdit::MappedFile mf;
        if (!mf.open_ro(model_path.c_str())) return -2;
        uint64_t data_base = 0;
        std::unordered_map<std::string, fdit::StTensorInfo> hdr;
        if (!fdit::parse_safetensors_header(mf.data, mf.size, data_base, hdr)) return -3;

        const uint8_t* raw = mf.data + data_base;
        size_t total_bytes = 0;
        size_t acct_bytes = 0;
        struct Patch { void** target; size_t offset; };
        std::vector<Patch> patches;
        struct SmallCopy { size_t offset; std::vector<uint8_t> data; };
        std::vector<SmallCopy> small_copies;
        struct ConvJob { fdit::StTensorInfo info; size_t w_off; int32_t co, ci_src, ci_pad, ksz; };
        std::vector<ConvJob> conv_jobs;

        auto reserve = [&](size_t nb) -> size_t {
            if (total_bytes > SIZE_MAX - kAlign) return SIZE_MAX;
            const size_t off = align_up(total_bytes);
            if (off > SIZE_MAX - nb) return SIZE_MAX;
            total_bytes = off + nb;
            return off;
        };
        auto stage_small = [&](const void* src, size_t nb, void** dst_field) -> bool {
            const size_t off = reserve(nb);
            if (off == SIZE_MAX) return false;
            SmallCopy sc; sc.offset = off; sc.data.resize(nb);
            if (nb > 0u) memcpy(sc.data.data(), src, nb);
            small_copies.push_back(std::move(sc));
            patches.push_back(Patch{dst_field, off});
            acct_bytes += nb;
            return true;
        };
        auto load_vec_f32 = [&](const std::string& key, int32_t len, std::vector<float>& out) -> bool {
            auto it = hdr.find(key);
            if (it == hdr.end() || it->second.shape.size() != 1 || it->second.shape[0] != len) return false;
            return read_as_f32(raw, it->second, static_cast<size_t>(len), out);
        };
        auto load_gn = [&](const std::string& prefix, int32_t C, GnW& dst) -> bool {
            std::vector<float> hw, hb;
            if (!load_vec_f32(prefix + ".weight", C, hw) || !load_vec_f32(prefix + ".bias", C, hb)) return false;
            if (!stage_small(hw.data(), hw.size() * 4u, reinterpret_cast<void**>(&dst.w)) ||
                !stage_small(hb.data(), hb.size() * 4u, reinterpret_cast<void**>(&dst.b))) return false;
            dst.C = C;
            return true;
        };
        auto load_conv_padin = [&](const std::string& prefix, int32_t co, int32_t ci_src, int32_t ci_pad,
                                   int32_t ksz, ConvW& dst) -> bool {
            auto iw = hdr.find(prefix + ".weight");
            if (iw == hdr.end() || iw->second.shape.size() != 4) return false;
            if (iw->second.shape[0] != co || iw->second.shape[1] != ci_src ||
                iw->second.shape[2] != ksz || iw->second.shape[3] != ksz) return false;
            size_t nw = static_cast<size_t>(co) * static_cast<size_t>(ci_src) * static_cast<size_t>(ksz * ksz);
            if (iw->second.end < iw->second.begin || iw->second.end > mf.size - data_base) return false;
            const uint64_t nb_src = iw->second.end - iw->second.begin;
            const bool ok_dt =
                (iw->second.dtype == "F32"  && nb_src == static_cast<uint64_t>(nw) * 4ULL) ||
                (iw->second.dtype == "BF16" && nb_src == static_cast<uint64_t>(nw) * 2ULL) ||
                (iw->second.dtype == "F16"  && nb_src == static_cast<uint64_t>(nw) * 2ULL);
            if (!ok_dt) return false;
            std::vector<float> hb;
            if (!load_vec_f32(prefix + ".bias", co, hb)) return false;
            const int32_t K = ksz * ksz * ci_pad;
            const size_t w_bytes = static_cast<size_t>(co) * static_cast<size_t>(K) * 2u;
            const size_t w_off = reserve(w_bytes);
            if (w_off == SIZE_MAX) return false;
            conv_jobs.push_back(ConvJob{iw->second, w_off, co, ci_src, ci_pad, ksz});
            patches.push_back(Patch{reinterpret_cast<void**>(&dst.w), w_off});
            acct_bytes += w_bytes;
            std::vector<uint16_t> b_bf16(static_cast<size_t>(co), 0u);
            for (int32_t o = 0; o < co; ++o) b_bf16[static_cast<size_t>(o)] = f32_to_bf16_rn(hb[static_cast<size_t>(o)]);
            if (!stage_small(hb.data(), hb.size() * 4u, reinterpret_cast<void**>(&dst.b)) ||
                !stage_small(b_bf16.data(), b_bf16.size() * 2u, reinterpret_cast<void**>(&dst.b_bf16))) return false;
            dst.c_out = co; dst.c_out_pad = co; dst.c_in = ci_pad; dst.ksz = ksz;
            return true;
        };
        auto load_res_enc = [&](const std::string& p, int32_t ci, int32_t co, ResBlockW& rb) -> bool {
            if (!load_gn(p + ".norm1", ci, rb.norm1) ||
                !load_conv_padin(p + ".conv1", co, ci, ci, 3, rb.conv1) ||
                !load_gn(p + ".norm2", co, rb.norm2) ||
                !load_conv_padin(p + ".conv2", co, co, co, 3, rb.conv2)) return false;
            rb.has_shortcut = (ci != co);
            if (rb.has_shortcut) {
                if (co != 2 * ci) return false;
                if (!load_conv_padin(p + ".nin_shortcut", co, ci, ci, 1, rb.shortcut)) return false;
            }
            return true;
        };

        /* 1. conv_in: 3 (padded to 8 for 16B-aligned uint4 im2col + BF16 TC GEMM) -> 128 */
        if (!load_conv_padin("encoder.conv_in", 128, 3, 8, 3, enc_conv_in)) { free_encoder_weights(); return -6; }
        /* 2. down.0..3 (ch_mult = [1, 2, 4, 4], 2 resblocks each) */
        const int32_t ci_lvl[4] = {128, 128, 256, 512};
        const int32_t co_lvl[4] = {128, 256, 512, 512};
        for (int lvl = 0; lvl < 4; ++lvl) {
            std::string lp = "encoder.down." + std::to_string(lvl);
            if (!load_res_enc(lp + ".block.0", ci_lvl[lvl], co_lvl[lvl], enc_down[lvl].block[0]) ||
                !load_res_enc(lp + ".block.1", co_lvl[lvl], co_lvl[lvl], enc_down[lvl].block[1])) {
                free_encoder_weights(); return -8;
            }
            enc_down[lvl].has_downsample = (lvl < 3);
            if (lvl < 3) {
                if (!load_conv_padin(lp + ".downsample.conv", co_lvl[lvl], co_lvl[lvl], co_lvl[lvl], 3,
                                     enc_down[lvl].downsample)) {
                    free_encoder_weights(); return -8;
                }
            }
        }
        /* 3. mid */
        if (!load_res_enc("encoder.mid.block_1", 512, 512, enc_mid_b1) ||
            !load_gn("encoder.mid.attn_1.norm", 512, enc_mid_attn.norm) ||
            !load_conv_padin("encoder.mid.attn_1.q", 512, 512, 512, 1, enc_mid_attn.q) ||
            !load_conv_padin("encoder.mid.attn_1.k", 512, 512, 512, 1, enc_mid_attn.k) ||
            !load_conv_padin("encoder.mid.attn_1.v", 512, 512, 512, 1, enc_mid_attn.v) ||
            !load_conv_padin("encoder.mid.attn_1.proj_out", 512, 512, 512, 1, enc_mid_attn.proj_out) ||
            !load_res_enc("encoder.mid.block_2", 512, 512, enc_mid_b2)) {
            free_encoder_weights(); return -7;
        }
        /* 4. norm_out + conv_out + quant_conv (optional; supports encoder.quant_conv or quant_conv) */
        if (is_flux1_16ch) {
            /* Wave FD-W7a1: FLUX.1 conv_out is 512->32 (mean+logvar); quant_conv optional. */
            bool has_eqc = (hdr.find("encoder.quant_conv.weight") != hdr.end());
            if (!has_eqc) has_eqc = (hdr.find("quant_conv.weight") != hdr.end());
            const std::string qc_key = (hdr.find("encoder.quant_conv.weight") != hdr.end()) ? "encoder.quant_conv" : "quant_conv";
            if (!load_gn("encoder.norm_out", 512, enc_norm_out) ||
                !load_conv_padin("encoder.conv_out", 32, 512, 512, 3, enc_conv_out)) {
                free_encoder_weights(); return -9;
            }
            if (has_eqc) {
                auto qw = hdr.find(qc_key + ".weight");
                const bool ok_shape = (qw != hdr.end() && qw->second.shape.size() == 4 &&
                                       qw->second.shape[0] == qw->second.shape[1] &&
                                       qw->second.shape[2] == 1 && qw->second.shape[3] == 1);
                const int32_t qc = ok_shape ? static_cast<int32_t>(qw->second.shape[0]) : 0;
                /* Wave FD-W7a1: FLUX.1 encoder quant_conv is exactly [32, 32, 1, 1] (mean+logvar). */
                if (qc != 32 || !load_conv_padin(qc_key, qc, qc, qc, 1, enc_quant_conv)) { free_encoder_weights(); return -9; }
                has_enc_quant_conv = true;
            } else {
                has_enc_quant_conv = false;   /* skip cleanly when absent from the header */
            }
        } else {
            const bool has_eqc = (hdr.find("encoder.quant_conv.weight") != hdr.end());
            const std::string qc_key = has_eqc ? "encoder.quant_conv" : "quant_conv";
            if (!load_gn("encoder.norm_out", 512, enc_norm_out) ||
                !load_conv_padin("encoder.conv_out", 64, 512, 512, 3, enc_conv_out) ||
                !load_conv_padin(qc_key, 64, 64, 64, 1, enc_quant_conv)) {
                free_encoder_weights(); return -9;
            }
            has_enc_quant_conv = true;
        }

        std::unique_ptr<uint8_t[]> h_blob(new (std::nothrow) uint8_t[total_bytes]);
        if (!h_blob) { free_encoder_weights(); return -5; }
        void* d_blob = nullptr;
        if (cudaMalloc(&d_blob, total_bytes) != cudaSuccess) { free_encoder_weights(); return -5; }
        enc_weight_allocs.push_back(d_blob);

        for (const SmallCopy& sc : small_copies) {
            if (!sc.data.empty()) memcpy(h_blob.get() + sc.offset, sc.data.data(), sc.data.size());
        }
        std::atomic<size_t> next_j{0};
        std::atomic<bool> ok{true};
        const size_t nthr = std::min<size_t>(8u, std::min<size_t>(conv_jobs.size(),
            std::max<size_t>(1u, static_cast<size_t>(std::thread::hardware_concurrency()))));
        std::vector<std::thread> workers;
        workers.reserve(nthr);
        auto worker = [&]() {
            try {
                for (;;) {
                    const size_t ji = next_j.fetch_add(1u);
                    if (ji >= conv_jobs.size()) break;
                    const ConvJob& job = conv_jobs[ji];
                    const int32_t taps = job.ksz * job.ksz;
                    const int32_t K = taps * job.ci_pad;
                    uint16_t* dst_w = reinterpret_cast<uint16_t*>(h_blob.get() + job.w_off);
                    if (job.ci_pad > job.ci_src) {
                        memset(dst_w, 0, static_cast<size_t>(job.co) * static_cast<size_t>(K) * 2u);
                    }
                    const uint8_t* src_b = raw + job.info.begin;
                    if (job.info.dtype == "F32") {
                        for (int32_t o = 0; o < job.co; ++o) {
                            uint16_t* dp = dst_w + static_cast<size_t>(o) * K;
                            for (int32_t i = 0; i < job.ci_src; ++i) {
                                const uint8_t* sr = src_b + (static_cast<size_t>(o) * job.ci_src + i) * static_cast<size_t>(taps) * 4u;
                                for (int32_t tp = 0; tp < taps; ++tp) {
                                    float fv; memcpy(&fv, sr + tp * 4u, 4u);
                                    dp[tp * job.ci_pad + i] = f32_to_bf16_rn(fv);
                                }
                            }
                        }
                    } else if (job.info.dtype == "BF16") {
                        for (int32_t o = 0; o < job.co; ++o) {
                            uint16_t* dp = dst_w + static_cast<size_t>(o) * K;
                            for (int32_t i = 0; i < job.ci_src; ++i) {
                                const uint8_t* sr = src_b + (static_cast<size_t>(o) * job.ci_src + i) * static_cast<size_t>(taps) * 2u;
                                for (int32_t tp = 0; tp < taps; ++tp) {
                                    uint16_t u; memcpy(&u, sr + tp * 2u, 2u);
                                    dp[tp * job.ci_pad + i] = u;
                                }
                            }
                        }
                    } else {
                        std::vector<float> hw;
                        if (!read_as_f32(raw, job.info, static_cast<size_t>(job.co) * job.ci_src * taps, hw)) {
                            ok.store(false); continue;
                        }
                        for (int32_t o = 0; o < job.co; ++o) {
                            uint16_t* dp = dst_w + static_cast<size_t>(o) * K;
                            for (int32_t i = 0; i < job.ci_src; ++i) {
                                const size_t sb = (static_cast<size_t>(o) * job.ci_src + i) * static_cast<size_t>(taps);
                                for (int32_t tp = 0; tp < taps; ++tp) {
                                    dp[tp * job.ci_pad + i] = f32_to_bf16_rn(hw[sb + static_cast<size_t>(tp)]);
                                }
                            }
                        }
                    }
                }
            } catch (...) { ok.store(false); }
        };
        try { for (size_t t = 0; t < nthr; ++t) workers.emplace_back(worker); }
        catch (...) { ok.store(false); }
        for (std::thread& w : workers) w.join();
        if (!ok.load()) { free_encoder_weights(); return -6; }

        cudaStream_t up_st = nullptr;
        cudaError_t ue = cudaSuccess;
        if (cudaStreamCreateWithFlags(&up_st, cudaStreamNonBlocking) == cudaSuccess) {
            ue = cudaMemcpyAsync(d_blob, h_blob.get(), total_bytes, cudaMemcpyHostToDevice, up_st);
            if (ue == cudaSuccess) ue = cudaStreamSynchronize(up_st);
            cudaStreamDestroy(up_st);
        } else {
            (void)cudaGetLastError();
            ue = cudaMemcpy(d_blob, h_blob.get(), total_bytes, cudaMemcpyHostToDevice);
        }
        if (ue != cudaSuccess) { free_encoder_weights(); return -5; }
        for (const Patch& pt : patches) *pt.target = static_cast<uint8_t*>(d_blob) + pt.offset;

        enc_weights_bytes = acct_bytes;
        encoder_loaded = true;
        ext_stats.encode_load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        ext_stats.enc_weights_vram_bytes = enc_weights_bytes;
        ext_stats.encoder_loaded = 1;
        return 0;
    }

    /* Decode contiguous device tile d_z_tile [128, th, tw] -> d_rgb_tile [th*16, tw*16, 3] F32 in [0,1].
     * When need_rgb == false (GN record pass), runs through norm_out stats and skips conv_out! */
    cudaError_t decode_tile(int32_t th, int32_t tw, int32_t gn_mode, float gn_alpha, bool need_rgb, cudaStream_t stream, uint8_t* opt_rgb8_out = nullptr, cudaEvent_t wait_rgb_free_ev = nullptr, bool clamp_rgb = true) {
        /* K-20a: track prior tile's async d_rgb_tile D2H; invalidate any stale GN cache descriptor. */
        pending_rgb_ev = wait_rgb_free_ev;
        clear_gn_stat();
        /* Wave FD-W7a1: FLUX.1 16-ch latent tile is [16, th, tw] at pixel/8 resolution (NO 2x2
         * unpatchify); FLUX.2 keeps [128, th, tw] -> BN de-norm -> 2x2 unpatchify -> [2th, 2tw, 32]. */
        int32_t H = is_flux1_16ch ? th : th * 2;
        int32_t W = is_flux1_16ch ? tw : tw * 2;
        cudaError_t e = cudaSuccess;
        if (is_flux1_16ch) {
            const int64_t zn = static_cast<int64_t>(16) * th * tw;
            /* Optional post_quant_conv path: affine -> buf_a, pqc buf_a -> buf_b, conv_in buf_b -> buf_a.
             * Without pqc: affine writes buf_b directly so conv_in never aliases in/out. */
            __nv_bfloat16* aff_out = has_post_quant_conv ? d_buf_a : d_buf_b;
            vae_flux1_dec_affine_kernel<<<static_cast<uint32_t>((zn + 255LL) / 256LL), 256, 0, stream>>>(
                d_z_tile, aff_out, th, tw, scaling_factor, shift_factor);
            e = cudaGetLastError();
            if (e != cudaSuccess) return e;
            if (has_post_quant_conv) {
                /* Optional post_quant_conv (C->C 1x1): buf_a -> buf_b. */
                e = run_conv1x1(d_buf_a, d_buf_b, H * W, post_quant_conv, false, stream);
                if (e != cudaSuccess) return e;
            }
            /* conv_in (C->512 3x3): pqc output (buf_b; affine wrote buf_b directly when pqc absent)
             * -> buf_a. Never aliases in/out. */
            e = run_conv3x3(d_buf_b, d_buf_a, H, W, conv_in, nullptr, -1, 0, 0.0f, nullptr, false, nullptr, stream);
            if (e != cudaSuccess) return e;
        } else {
            int64_t zn = static_cast<int64_t>(th) * tw * 128LL;
            vae_bn_unpatchify_kernel<<<static_cast<uint32_t>((zn + 255LL) / 256LL), 256, 0, stream>>>(
                d_z_tile, d_bn_mean, d_bn_std, d_buf_a, th, tw);
            e = cudaGetLastError();
            if (e != cudaSuccess) return e;

            /* post_quant_conv (32->32 1x1): buf_a -> buf_b */
            e = run_conv1x1(d_buf_a, d_buf_b, H * W, post_quant_conv, false, stream);
            if (e != cudaSuccess) return e;
            /* conv_in (32->512 3x3): buf_b -> buf_a */
            e = run_conv3x3(d_buf_b, d_buf_a, H, W, conv_in, nullptr, -1, 0, 0.0f, nullptr, false, nullptr, stream);
            if (e != cudaSuccess) return e;
        }

        int32_t gn_cur = 0;
        e = run_resblock(mid_b1, H, W, gn_cur, gn_mode, gn_alpha, stream); if (e != cudaSuccess) return e;
        e = run_mid_attn(H, W, gn_cur, gn_mode, gn_alpha, stream);         if (e != cudaSuccess) return e;
        e = run_resblock(mid_b2, H, W, gn_cur, gn_mode, gn_alpha, stream); if (e != cudaSuccess) return e;

        for (int lvl = 3; lvl >= 0; --lvl) {
            for (int bi = 0; bi < 3; ++bi) {
                /* K-20a: skip collecting conv2 GN stats when the very next op is an upsample that
                 * overwrites d_buf_a before any norm consumes them (bi==2 && has_upsample). */
                const bool conv2_want_gn = !(bi == 2 && up[lvl].has_upsample);
                e = run_resblock(up[lvl].block[bi], H, W, gn_cur, gn_mode, gn_alpha, stream, conv2_want_gn);
                if (e != cudaSuccess) return e;
            }
            if (up[lvl].has_upsample) {
                /* K-19a: Try in-place bottom-to-top upsample first; fall back to full copy if not eligible. */
                cudaError_t ierr = cudaSuccess;
                int iwr = run_upsample_conv3x3_inplace(d_buf_a, d_buf_b, H, W, up[lvl].upsample, stream, &ierr, /*want_gn=*/true);
                if (iwr == -1) return ierr;
                if (iwr == 0) {
                    /* Original path: save compact source [H, W, C] into d_buf_b, then fused upsample+conv -> d_buf_a. */
                    size_t src_b = static_cast<size_t>(H) * static_cast<size_t>(W) * static_cast<size_t>(up[lvl].upsample.c_in) * 2u;
                    e = cudaMemcpyAsync(d_buf_b, d_buf_a, src_b, cudaMemcpyDeviceToDevice, stream);
                    if (e != cudaSuccess) return e;
                    e = run_upsample_conv3x3(d_buf_b, d_buf_a, H, W, up[lvl].upsample, stream, /*want_gn=*/true);
                    if (e != cudaSuccess) return e;
                }
                H <<= 1;
                W <<= 1;
            }
        }
        int32_t gn_last = gn_cur++;
        if (!need_rgb) {
            return prepare_gn(d_buf_a, H, W, norm_out, gn_last, gn_mode, gn_alpha, stream);
        }
        /* K-10a/K-20a: wait for prior tile's d_rgb_tile D2H to finish before conv_out overwrites it.
         * If a GN buffer already consumed pending_rgb_ev earlier, this is a no-op. */
        if (pending_rgb_ev != nullptr) {
            e = cudaStreamWaitEvent(stream, pending_rgb_ev, 0);
            pending_rgb_ev = nullptr;
            if (e != cudaSuccess) return e;
        }
        if (despike_enable == 0) {
            return run_conv3x3(d_buf_a, nullptr, H, W, conv_out, &norm_out, gn_last, gn_mode, gn_alpha,
                               nullptr, /*out_rgb_f32=*/true, d_rgb_tile, stream, opt_rgb8_out, /*want_gn=*/false, clamp_rgb);
        }
        e = run_conv3x3(d_buf_a, nullptr, H, W, conv_out, &norm_out, gn_last, gn_mode, gn_alpha,
                        nullptr, /*out_rgb_f32=*/true, d_rgb_tile, stream, nullptr, /*want_gn=*/false, clamp_rgb);
        if (e != cudaSuccess) return e;
        FditVaeDespikeConfig dcfg = despike_cfg;
        dcfg.input_is_linear = 0; /* d_rgb_tile is sRGB [0,1] */
        const size_t dws_need = fdit_vae_despike_ws_bytes(W, H, dcfg.mode);
        const bool can_borrow_b = (d_buf_b != nullptr && dws_need > 0u && buf_b_bytes >= dws_need);
        const int32_t drc = fdit_vae_despike_rgb_f32(
            d_rgb_tile, d_rgb_tile, W, H, &dcfg,
            can_borrow_b ? static_cast<void*>(d_buf_b) : nullptr,
            can_borrow_b ? buf_b_bytes : 0u,
            nullptr, stream);
        if (drc != FDIT_OPT_OK) return cudaErrorUnknown;
        if (opt_rgb8_out != nullptr) {
            /* opt_rgb8_out may alias d_rgb_tile; stage through idle d_buf_b (+0 B VRAM!). */
            uint8_t* d_tmp_u8 = reinterpret_cast<uint8_t*>(d_buf_b);
            const int32_t qrc = fdit_quantize_rgb_f32_to_u8_tpdf(
                d_rgb_tile, d_tmp_u8, W, H, /*input_is_linear=*/0, 0, 0, 0u,
                FDIT_DITHER_NONE, stream);
            if (qrc != FDIT_OPT_OK) return cudaErrorUnknown;
            const size_t nbytes = static_cast<size_t>(H) * static_cast<size_t>(W) * 3u;
            if (opt_rgb8_out != d_tmp_u8) {
                e = cudaMemcpyAsync(opt_rgb8_out, d_tmp_u8, nbytes, cudaMemcpyDeviceToDevice, stream);
                if (e != cudaSuccess) return e;
            }
        }
        return cudaSuccess;
    }

    /* Wave FD-W33c raw-32ch front end: d_z_tile holds an FP32 NCHW [32, th, tw] tile of
     * already-denormalized latents (SKIP bn de-norm + 2x2 unpatchify); convert -> BF16 NHWC,
     * optional post_quant_conv (32->32 1x1), conv_in (32->512 3x3), then the IDENTICAL
     * resblock/mid/up/conv_out tail as decode_tile at spatial scale 8 (H = th, W = tw). */
    cudaError_t decode_tile_raw32(int32_t th, int32_t tw, int32_t gn_mode, float gn_alpha, bool need_rgb, cudaStream_t stream, uint8_t* opt_rgb8_out = nullptr, cudaEvent_t wait_rgb_free_ev = nullptr, bool clamp_rgb = true) {
        pending_rgb_ev = wait_rgb_free_ev;
        clear_gn_stat();
        int32_t H = th;
        int32_t W = tw;
        cudaError_t e = cudaSuccess;
        const int64_t zn = static_cast<int64_t>(32) * th * tw;
        /* Optional post_quant_conv path mirrors the FLUX.1 branch: convert writes buf_a when pqc
         * is present (pqc buf_a -> buf_b), else buf_b directly so conv_in never aliases in/out. */
        __nv_bfloat16* aff_out = has_post_quant_conv ? d_buf_a : d_buf_b;
        vae_raw32_f32_to_bf16_nhwc_kernel<<<static_cast<uint32_t>((zn + 255LL) / 256LL), 256, 0, stream>>>(
            reinterpret_cast<const float*>(d_z_tile), aff_out, th, tw);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        if (has_post_quant_conv) {
            e = run_conv1x1(d_buf_a, d_buf_b, H * W, post_quant_conv, false, stream);
            if (e != cudaSuccess) return e;
        }
        e = run_conv3x3(d_buf_b, d_buf_a, H, W, conv_in, nullptr, -1, 0, 0.0f, nullptr, false, nullptr, stream);
        if (e != cudaSuccess) return e;

        int32_t gn_cur = 0;
        e = run_resblock(mid_b1, H, W, gn_cur, gn_mode, gn_alpha, stream); if (e != cudaSuccess) return e;
        e = run_mid_attn(H, W, gn_cur, gn_mode, gn_alpha, stream);         if (e != cudaSuccess) return e;
        e = run_resblock(mid_b2, H, W, gn_cur, gn_mode, gn_alpha, stream); if (e != cudaSuccess) return e;

        for (int lvl = 3; lvl >= 0; --lvl) {
            for (int bi = 0; bi < 3; ++bi) {
                const bool conv2_want_gn = !(bi == 2 && up[lvl].has_upsample);
                e = run_resblock(up[lvl].block[bi], H, W, gn_cur, gn_mode, gn_alpha, stream, conv2_want_gn);
                if (e != cudaSuccess) return e;
            }
            if (up[lvl].has_upsample) {
                cudaError_t ierr = cudaSuccess;
                int iwr = run_upsample_conv3x3_inplace(d_buf_a, d_buf_b, H, W, up[lvl].upsample, stream, &ierr, /*want_gn=*/true);
                if (iwr == -1) return ierr;
                if (iwr == 0) {
                    size_t src_b = static_cast<size_t>(H) * static_cast<size_t>(W) * static_cast<size_t>(up[lvl].upsample.c_in) * 2u;
                    e = cudaMemcpyAsync(d_buf_b, d_buf_a, src_b, cudaMemcpyDeviceToDevice, stream);
                    if (e != cudaSuccess) return e;
                    e = run_upsample_conv3x3(d_buf_b, d_buf_a, H, W, up[lvl].upsample, stream, /*want_gn=*/true);
                    if (e != cudaSuccess) return e;
                }
                H <<= 1;
                W <<= 1;
            }
        }
        int32_t gn_last = gn_cur++;
        if (!need_rgb) {
            return prepare_gn(d_buf_a, H, W, norm_out, gn_last, gn_mode, gn_alpha, stream);
        }
        if (pending_rgb_ev != nullptr) {
            e = cudaStreamWaitEvent(stream, pending_rgb_ev, 0);
            pending_rgb_ev = nullptr;
            if (e != cudaSuccess) return e;
        }
        if (despike_enable == 0) {
            return run_conv3x3(d_buf_a, nullptr, H, W, conv_out, &norm_out, gn_last, gn_mode, gn_alpha,
                               nullptr, /*out_rgb_f32=*/true, d_rgb_tile, stream, opt_rgb8_out, /*want_gn=*/false, clamp_rgb);
        }
        e = run_conv3x3(d_buf_a, nullptr, H, W, conv_out, &norm_out, gn_last, gn_mode, gn_alpha,
                        nullptr, /*out_rgb_f32=*/true, d_rgb_tile, stream, nullptr, /*want_gn=*/false, clamp_rgb);
        if (e != cudaSuccess) return e;
        FditVaeDespikeConfig dcfg = despike_cfg;
        dcfg.input_is_linear = 0; /* d_rgb_tile is sRGB [0,1] */
        const size_t dws_need = fdit_vae_despike_ws_bytes(W, H, dcfg.mode);
        const bool can_borrow_b = (d_buf_b != nullptr && dws_need > 0u && buf_b_bytes >= dws_need);
        const int32_t drc = fdit_vae_despike_rgb_f32(
            d_rgb_tile, d_rgb_tile, W, H, &dcfg,
            can_borrow_b ? static_cast<void*>(d_buf_b) : nullptr,
            can_borrow_b ? buf_b_bytes : 0u,
            nullptr, stream);
        if (drc != FDIT_OPT_OK) return cudaErrorUnknown;
        if (opt_rgb8_out != nullptr) {
            uint8_t* d_tmp_u8 = reinterpret_cast<uint8_t*>(d_buf_b);
            const int32_t qrc = fdit_quantize_rgb_f32_to_u8_tpdf(
                d_rgb_tile, d_tmp_u8, W, H, /*input_is_linear=*/0, 0, 0, 0u,
                FDIT_DITHER_NONE, stream);
            if (qrc != FDIT_OPT_OK) return cudaErrorUnknown;
            const size_t nbytes = static_cast<size_t>(H) * static_cast<size_t>(W) * 3u;
            if (opt_rgb8_out != d_tmp_u8) {
                e = cudaMemcpyAsync(opt_rgb8_out, d_tmp_u8, nbytes, cudaMemcpyDeviceToDevice, stream);
                if (e != cudaSuccess) return e;
            }
        }
        return cudaSuccess;
    }

    /* W-4: Per-tile CUDA Graph capture & replay wrapper around decode_tile().
     * Caller MUST wait on any prior tile's external D2H event on `stream` BEFORE calling this
     * so no external cross-stream cudaStreamWaitEvent is ever captured inside a reusable graph. */
    cudaError_t decode_tile_graphed(
        int32_t th, int32_t tw, int32_t gn_mode, float gn_alpha, bool need_rgb,
        cudaStream_t stream, uint8_t* opt_rgb8_out = nullptr, bool multi_tile = true)
    {
        if (!vae_use_cuda_graph(multi_tile)) {
            return decode_tile(th, tw, gn_mode, gn_alpha, need_rgb, stream, opt_rgb8_out, nullptr);
        }
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusActive;
        if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) {
            return decode_tile(th, tw, gn_mode, gn_alpha, need_rgb, stream, opt_rgb8_out, nullptr);
        }

        const TileGraphKey key{
            th, tw, gn_mode, vae_float_bits(gn_alpha),
            need_rgb ? 1 : 0,
            (opt_rgb8_out != nullptr) ? 1 : 0,
            reinterpret_cast<uintptr_t>(opt_rgb8_out),
            vae_graph_env_sig(cc_major, cc_minor)
        };

        int slot_idx = -1;
        for (int i = 0; i < kTileGraphCacheSize; ++i) {
            if (tile_graphs[i].occupied && tile_graphs[i].key == key) {
                slot_idx = i;
                break;
            }
        }
        if (slot_idx < 0) {
            for (int i = 0; i < kTileGraphCacheSize; ++i) {
                if (!tile_graphs[i].occupied) { slot_idx = i; break; }
            }
            if (slot_idx < 0) {
                slot_idx = 0;
                for (int i = 1; i < kTileGraphCacheSize; ++i) {
                    if (tile_graphs[i].last_use < tile_graphs[slot_idx].last_use) slot_idx = i;
                }
                if (tile_graphs[slot_idx].exec) {
                    if (graph_stream) (void)cudaStreamSynchronize(graph_stream);
                    (void)cudaStreamSynchronize(stream);
                    (void)cudaGraphExecDestroy(tile_graphs[slot_idx].exec);
                    tile_graphs[slot_idx].exec = nullptr;
                }
            }
            TileGraphEntry& fresh = tile_graphs[slot_idx];
            fresh.occupied = true;
            fresh.key = key;
            fresh.warmed = false;
            fresh.capture_failed = false;
            fresh.exec = nullptr;
        }
        TileGraphEntry& entry = tile_graphs[slot_idx];
        entry.last_use = ++tile_graph_lru;

        /* Tile 0 (cold key) or failed capture: run eagerly on caller stream (0 overhead on 1-shot 1K). */
        if (!entry.warmed || entry.capture_failed) {
            const uint64_t clears_before = algo_cache_clears;
            cudaError_t er = decode_tile(th, tw, gn_mode, gn_alpha, need_rgb, stream, opt_rgb8_out, nullptr);
            clear_gn_stat();
            if (er == cudaSuccess && !entry.capture_failed && algo_cache_clears == clears_before) {
                entry.warmed = true;
            }
            return er;
        }

        /* Legacy default stream (nullptr) cannot be captured: hand off to reusable non-blocking stream. */
        cudaStream_t gstream = stream;
        if (gstream == nullptr) {
            if (!graph_stream) {
                if (cudaStreamCreateWithFlags(&graph_stream, cudaStreamNonBlocking) != cudaSuccess) {
                    (void)cudaGetLastError();
                    return decode_tile(th, tw, gn_mode, gn_alpha, need_rgb, stream, opt_rgb8_out, nullptr);
                }
            }
            if (!graph_sync_ev) {
                if (cudaEventCreateWithFlags(&graph_sync_ev, cudaEventDisableTiming) != cudaSuccess) {
                    (void)cudaGetLastError();
                    return decode_tile(th, tw, gn_mode, gn_alpha, need_rgb, stream, opt_rgb8_out, nullptr);
                }
            }
            if (cudaEventRecord(graph_sync_ev, nullptr) != cudaSuccess ||
                cudaStreamWaitEvent(graph_stream, graph_sync_ev, 0) != cudaSuccess) {
                (void)cudaGetLastError();
                return decode_tile(th, tw, gn_mode, gn_alpha, need_rgb, stream, opt_rgb8_out, nullptr);
            }
            gstream = graph_stream;
        }

        if (!entry.exec) {
            cudaError_t eb = cudaStreamBeginCapture(gstream, cudaStreamCaptureModeThreadLocal);
            if (eb == cudaSuccess) {
                cudaError_t drc = decode_tile(th, tw, gn_mode, gn_alpha, need_rgb, gstream, opt_rgb8_out, nullptr);
                clear_gn_stat();
                cudaGraph_t raw_g = nullptr;
                cudaError_t ee = cudaStreamEndCapture(gstream, &raw_g);
                if (drc == cudaSuccess && ee == cudaSuccess && raw_g != nullptr) {
                    cudaError_t ei = cudaGraphInstantiate(&entry.exec, raw_g, 0);
                    (void)cudaGraphDestroy(raw_g);
                    if (ei != cudaSuccess) {
                        entry.exec = nullptr;
                        entry.capture_failed = true;
                        (void)cudaGetLastError();
                    }
                } else {
                    if (raw_g) (void)cudaGraphDestroy(raw_g);
                    entry.capture_failed = true;
                    (void)cudaGetLastError();
                }
            } else {
                entry.capture_failed = true;
                (void)cudaGetLastError();
            }
            if (!entry.exec) {
                cudaError_t er = decode_tile(th, tw, gn_mode, gn_alpha, need_rgb, gstream, opt_rgb8_out, nullptr);
                clear_gn_stat();
                if (stream == nullptr && er == cudaSuccess) {
                    cudaError_t es = cudaEventRecord(graph_sync_ev, gstream);
                    if (es != cudaSuccess) return es;
                    es = cudaStreamWaitEvent(nullptr, graph_sync_ev, 0);
                    if (es != cudaSuccess) return es;
                }
                return er;
            }
        }

        clear_gn_stat();
        pending_rgb_ev = nullptr;
        cudaError_t el = cudaGraphLaunch(entry.exec, gstream);
        if (el != cudaSuccess) return el;
        if (stream == nullptr) {
            cudaError_t es = cudaEventRecord(graph_sync_ev, gstream);
            if (es != cudaSuccess) return es;
            es = cudaStreamWaitEvent(nullptr, graph_sync_ev, 0);
            if (es != cudaSuccess) return es;
        }
        return cudaSuccess;
    }

    ~FditFlux2Vae() {
        /* K-14c: VERY FIRST LINE - join the warmup thread before touching lt/lt_ws (0 B leak). */
        if (lt_warmup_thread.joinable()) lt_warmup_thread.join();
        free_scratch();
        free_encoder_weights();
        cleanup_algo_cache();   /* destroy all cached cuBLASLt desc/layouts (0 B leak) */
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_gn_sum); cf(d_gn_var); cf(d_gn_eff_s); cf(d_gn_eff_b); cf(d_gn_gmean); cf(d_gn_gvar);
        cf(d_gn_psum); cf(d_gn_psq);
        cf(lt_ws);
        for (void* p : weight_allocs) cudaFree(p);
        weight_allocs.clear();
        if (lt) { cublasLtDestroy(lt); lt = nullptr; }
    }
};

extern "C" {

FDIT_API int32_t fdit_flux2_vae_create(const char* safetensors_path, FditFlux2Vae** out_vae) {
    if (!safetensors_path || !out_vae) return -1;
    *out_vae = nullptr;

    FditFlux2Vae* vae = nullptr;
    try {
        auto t0 = std::chrono::steady_clock::now();
        uint64_t data_base = 0;
        std::unordered_map<std::string, fdit::StTensorInfo> hdr;
        fdit::MappedFile mf;
        size_t file_size = 0;
#ifdef _WIN32
        const char* env_mmap = std::getenv("FDIT_WIN_MMAP_LOAD");
        const bool use_win_pread = !(env_mmap && env_mmap[0] == '1' && env_mmap[1] == '\0');
        fdit::WinFileReader win_rf;
        if (use_win_pread) {
            if (!win_rf.open_ro(safetensors_path)) return -2;
            if (!win_rf.parse_header(data_base, hdr)) return -3;
            file_size = win_rf.size;
        } else {
            if (!mf.open_ro(safetensors_path)) return -2;
            if (!fdit::parse_safetensors_header(mf.data, mf.size, data_base, hdr)) return -3;
            file_size = mf.size;
        }
#else
        if (!mf.open_ro(safetensors_path)) return -2;
        if (!fdit::parse_safetensors_header(mf.data, mf.size, data_base, hdr)) return -3;
        file_size = mf.size;
#endif

        vae = new (std::nothrow) FditFlux2Vae();
        if (!vae) return -4;
        if (cublasLtCreate(&vae->lt) != CUBLAS_STATUS_SUCCESS) { delete vae; return -4; }
        if (cudaMalloc(&vae->lt_ws, vae->lt_ws_bytes) != cudaSuccess) { delete vae; return -5; }

        /* K-14c: spawn the one-time per-device overlapped cuBLASLt warmup BEFORE the Phase-2
         * 8-thread transpose & cudaMemcpy. Guards: FDIT_NO_LT_WARMUP=1 opt-out; >=4 MiB ws;
         * valid device id; per-device claim bit. Main thread must NOT touch vae->lt / vae->lt_ws
         * until the thread is joined (dtor + happy path). On spawn throw or warmup failure, clear
         * the guard bit so a later create retries. */
        {
            const char* ew = std::getenv("FDIT_NO_LT_WARMUP");
            const bool no_warm = (ew && ew[0] == '1' && ew[1] == '\0');
            int dev = -1;
            if (!no_warm && vae->lt_ws_bytes >= (4ULL << 20) &&
                cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
                const uint64_t bit = 1ULL << dev;
                if ((g_vae_lt_warmed_mask.fetch_or(bit, std::memory_order_acq_rel) & bit) == 0ULL) {
                    try {
                        vae->lt_warmup_thread = std::thread([lt = vae->lt, ws = vae->lt_ws, ws_bytes = vae->lt_ws_bytes, bit, dev]() {
                            bool ok = false;
                            try { ok = (cudaSetDevice(dev) == cudaSuccess) && vae_lt_warmup(lt, ws, ws_bytes); } catch (...) { ok = false; }
                            (void)cudaGetLastError();
                            if (!ok) g_vae_lt_warmed_mask.fetch_and(~bit, std::memory_order_acq_rel);
                        });
                    } catch (...) {
                        g_vae_lt_warmed_mask.fetch_and(~bit, std::memory_order_acq_rel);
                    }
                }
            }
        }
        /* K-10a: per-instance compute-capability major (safe fallback 8 on any CUDA error). */
        {
            int dev = 0, cc = 0;
            int vmin = 0, vsm = 0;
            if (cudaGetDevice(&dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&cc, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                cc > 0) {
                vae->cc_major = cc;
            } else {
                vae->cc_major = 8;
            }
            if (cudaDeviceGetAttribute(&vmin, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) vmin = 0;
            if (cudaDeviceGetAttribute(&vsm, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) vsm = 0;
            vae->cc_minor = vmin;
            vae->sm_count = vsm;
        }

        const uint8_t* raw = mf.data ? (mf.data + data_base) : nullptr;
        /* K-11a fix: two-phase deferred packer. Phase 1 validates headers + reserves offsets (ZERO big allocs);
         * phase 2 does ONE uninit host alloc + ONE cudaMalloc + ONE parallel transpose pool + ONE cudaMemcpy. */
        size_t total_bytes = 0;
        struct Patch { void** target; size_t offset; };
        std::vector<Patch> patches;
        struct SmallCopy { size_t offset; std::vector<uint8_t> data; };
        std::vector<SmallCopy> small_copies;   /* tiny bn/gn/bias tensors, total < 1 MiB */
        struct ConvJob { fdit::StTensorInfo info; size_t w_off; int32_t co, co_pad, ci, ksz; };
        std::vector<ConvJob> conv_jobs;

        auto reserve = [&](size_t nb) -> size_t {
            if (total_bytes > SIZE_MAX - kAlign) return SIZE_MAX;
            const size_t off = align_up(total_bytes);
            if (off > SIZE_MAX - nb) return SIZE_MAX;   /* align_up overflow guard */
            total_bytes = off + nb;
            return off;
        };
        auto stage_small = [&](const void* src, size_t nb, void** dst_field) -> bool {
            const size_t off = reserve(nb);
            if (off == SIZE_MAX) return false;
            SmallCopy sc; sc.offset = off; sc.data.resize(nb);
            if (nb > 0u) memcpy(sc.data.data(), src, nb);
            small_copies.push_back(std::move(sc));
            patches.push_back(Patch{dst_field, off});
            vae->weights_bytes += nb;   /* preserve exact reported byte count */
            return true;
        };

        auto load_vec_f32 = [&](const std::string& key, int32_t len, std::vector<float>& out) -> bool {
            auto it = hdr.find(key);
            if (it == hdr.end() || it->second.shape.size() != 1 || it->second.shape[0] != len) return false;
#ifdef _WIN32
            if (use_win_pread) {
                const uint64_t nb = it->second.end - it->second.begin;
                if (nb > (64ULL << 20)) return false;
                std::vector<uint8_t> tmp(static_cast<size_t>(nb));
                if (!win_rf.pread_exact(data_base + it->second.begin, tmp.data(), tmp.size())) return false;
                fdit::StTensorInfo local_info = it->second;
                local_info.begin = 0;
                local_info.end = nb;
                return read_as_f32(tmp.data(), local_info, static_cast<size_t>(len), out);
            }
#endif
            return read_as_f32(raw, it->second, static_cast<size_t>(len), out);
        };

        auto load_gn = [&](const std::string& prefix, int32_t C, GnW& dst) -> bool {
            std::vector<float> hw, hb;
            if (!load_vec_f32(prefix + ".weight", C, hw) || !load_vec_f32(prefix + ".bias", C, hb)) return false;
            if (!stage_small(hw.data(), hw.size() * 4u, reinterpret_cast<void**>(&dst.w)) ||
                !stage_small(hb.data(), hb.size() * 4u, reinterpret_cast<void**>(&dst.b))) return false;
            dst.C = C;
            return true;
        };

        auto load_conv = [&](const std::string& prefix, int32_t co, int32_t ci, int32_t ksz,
                             int32_t co_pad, ConvW& dst) -> bool {
            auto iw = hdr.find(prefix + ".weight");
            if (iw == hdr.end() || iw->second.shape.size() != 4) return false;
            if (iw->second.shape[0] != co || iw->second.shape[1] != ci ||
                iw->second.shape[2] != ksz || iw->second.shape[3] != ksz) return false;
            size_t nw = static_cast<size_t>(co) * ci * ksz * ksz;
            if (iw->second.end < iw->second.begin || iw->second.end > file_size - data_base) return false;
            const uint64_t nb_src = iw->second.end - iw->second.begin;
            const bool is_f32 = (iw->second.dtype == "F32") && (nb_src == static_cast<uint64_t>(nw) * 4ULL);
            const bool is_bf16 = (iw->second.dtype == "BF16") && (nb_src == static_cast<uint64_t>(nw) * 2ULL);
            const bool is_f16 = (iw->second.dtype == "F16") && (nb_src == static_cast<uint64_t>(nw) * 2ULL);
            if (!is_f32 && !is_bf16 && !is_f16) return false;
            std::vector<float> hb;
            if (!load_vec_f32(prefix + ".bias", co, hb)) return false;

            /* Phase 1: reserve 256B-aligned w_off for BF16 [co_pad, K]; conversion deferred to phase-2 pool. */
            const int32_t K = ksz * ksz * ci;
            const size_t w_off = reserve(static_cast<size_t>(co_pad) * K * 2u);
            if (w_off == SIZE_MAX) return false;
            conv_jobs.push_back(ConvJob{iw->second, w_off, co, co_pad, ci, ksz});
            patches.push_back(Patch{reinterpret_cast<void**>(&dst.w), w_off});
            vae->weights_bytes += static_cast<size_t>(co_pad) * K * 2u;   /* exact same accounting */

            std::vector<uint16_t> b_bf16(static_cast<size_t>(co), 0u);
            for (int32_t o = 0; o < co; ++o) b_bf16[static_cast<size_t>(o)] = f32_to_bf16_rn(hb[static_cast<size_t>(o)]);
            if (!stage_small(hb.data(), hb.size() * 4u, reinterpret_cast<void**>(&dst.b)) ||
                !stage_small(b_bf16.data(), b_bf16.size() * 2u, reinterpret_cast<void**>(&dst.b_bf16))) return false;
            dst.c_out = co;
            dst.c_out_pad = co_pad;
            dst.c_in = ci;
            dst.ksz = ksz;
            return true;
        };

        auto load_res = [&](const std::string& p, int32_t ci, int32_t co, ResBlockW& rb) -> bool {
            bool ok = load_gn(p + ".norm1", ci, rb.norm1) &&
                      load_conv(p + ".conv1", co, ci, 3, co, rb.conv1) &&
                      load_gn(p + ".norm2", co, rb.norm2) &&
                      load_conv(p + ".conv2", co, co, 3, co, rb.conv2);
            if (!ok) return false;
            rb.has_shortcut = (ci != co);
            if (rb.has_shortcut) {
                if (ci != 2 * co) return false;
                if (!load_conv(p + ".nin_shortcut", co, ci, 1, co, rb.shortcut)) return false;
            }
            return true;
        };

        /* Wave FD-W7a1: auto-detect the 16-ch FLUX.1 / Z-Image-Turbo VAE (ae.safetensors):
         * bn.* stats absent AND decoder.conv_in.weight == [512, 16, 3, 3]. The existing 32-ch
         * FLUX.2 path (bn.* + post_quant_conv/quant_conv) stays 100% bit-exact. */
        {
            const bool has_bn = (hdr.find("bn.running_mean") != hdr.end());
            auto ci_it = hdr.find("decoder.conv_in.weight");
            const bool ci_16 = (ci_it != hdr.end() && ci_it->second.shape.size() == 4 &&
                                ci_it->second.shape[0] == 512 && ci_it->second.shape[1] == 16 &&
                                ci_it->second.shape[2] == 3 && ci_it->second.shape[3] == 3);
            if (!has_bn && ci_16) { vae->is_flux1_16ch = true; vae->z_channels = 16; }
        }

        /* 1. BatchNorm stats (128 channels; skipped for the 16-ch FLUX.1 model) */
        if (!vae->is_flux1_16ch) {
            std::vector<float> bn_m, bn_v;
            if (!load_vec_f32("bn.running_mean", 128, bn_m) || !load_vec_f32("bn.running_var", 128, bn_v)) {
                delete vae; return -6;
            }
            std::vector<float> bn_s(128);
            for (int i = 0; i < 128; ++i) {
                if (!isfinite(bn_m[i]) || !isfinite(bn_v[i]) || bn_v[i] < 0.0f) { delete vae; return -6; }
                bn_s[i] = sqrtf(bn_v[i] + kBnEps);
            }
            if (!stage_small(bn_m.data(), 128 * 4u, reinterpret_cast<void**>(&vae->d_bn_mean)) ||
                !stage_small(bn_s.data(), 128 * 4u, reinterpret_cast<void**>(&vae->d_bn_std))) { delete vae; return -5; }
        }

        /* 2. post_quant_conv (optional; supports decoder.post_quant_conv / post_quant_conv) + conv_in */
        if (vae->is_flux1_16ch) {
            bool has_pqc = (hdr.find("decoder.post_quant_conv.weight") != hdr.end());
            std::string pqc_key = "decoder.post_quant_conv";
            if (!has_pqc && hdr.find("post_quant_conv.weight") != hdr.end()) { has_pqc = true; pqc_key = "post_quant_conv"; }
            if (has_pqc) {
                auto pw = hdr.find(pqc_key + ".weight");
                const bool ok_shape = (pw != hdr.end() && pw->second.shape.size() == 4 &&
                                       pw->second.shape[0] == pw->second.shape[1] &&
                                       pw->second.shape[2] == 1 && pw->second.shape[3] == 1);
                const int32_t pc = ok_shape ? static_cast<int32_t>(pw->second.shape[0]) : 0;
                /* Wave FD-W7a1: FLUX.1 post_quant_conv is exactly [16, 16, 1, 1]. */
                if (pc != 16 || !load_conv(pqc_key, pc, pc, 1, pc, vae->post_quant_conv)) { delete vae; return -6; }
                vae->has_post_quant_conv = true;
            } else {
                vae->has_post_quant_conv = false;   /* skip cleanly when absent from the header */
            }
            if (!load_conv("decoder.conv_in", 512, 16, 3, 512, vae->conv_in)) { delete vae; return -6; }
        } else {
            bool has_dec_pqc = (hdr.find("decoder.post_quant_conv.weight") != hdr.end());
            std::string pqc_key = has_dec_pqc ? "decoder.post_quant_conv" : "post_quant_conv";
            if (!load_conv(pqc_key, 32, 32, 1, 32, vae->post_quant_conv) ||
                !load_conv("decoder.conv_in", 512, 32, 3, 512, vae->conv_in)) {
                delete vae; return -6;
            }
        }

        /* 3. mid */
        if (!load_res("decoder.mid.block_1", 512, 512, vae->mid_b1) ||
            !load_gn("decoder.mid.attn_1.norm", 512, vae->mid_attn.norm) ||
            !load_conv("decoder.mid.attn_1.q", 512, 512, 1, 512, vae->mid_attn.q) ||
            !load_conv("decoder.mid.attn_1.k", 512, 512, 1, 512, vae->mid_attn.k) ||
            !load_conv("decoder.mid.attn_1.v", 512, 512, 1, 512, vae->mid_attn.v) ||
            !load_conv("decoder.mid.attn_1.proj_out", 512, 512, 1, 512, vae->mid_attn.proj_out) ||
            !load_res("decoder.mid.block_2", 512, 512, vae->mid_b2)) {
            delete vae; return -7;
        }

        /* 4. up.3..0 */
        const int32_t ch_in_lvl[4]  = {256, 512, 512, 512};
        const int32_t ch_out_lvl[4] = {128, 256, 512, 512};
        for (int lvl = 3; lvl >= 0; --lvl) {
            std::string lp = "decoder.up." + std::to_string(lvl);
            int32_t ci = ch_in_lvl[lvl], co = ch_out_lvl[lvl];
            if (!load_res(lp + ".block.0", ci, co, vae->up[lvl].block[0]) ||
                !load_res(lp + ".block.1", co, co, vae->up[lvl].block[1]) ||
                !load_res(lp + ".block.2", co, co, vae->up[lvl].block[2])) {
                delete vae; return -8;
            }
            vae->up[lvl].has_upsample = (lvl > 0);
            if (lvl > 0) {
                if (!load_conv(lp + ".upsample.conv", co, co, 3, co, vae->up[lvl].upsample)) {
                    delete vae; return -8;
                }
            }
        }

        /* 5. norm_out + conv_out (pad 3 -> 8 for 16-B aligned BF16 Tensor Core GEMM!) */
        if (!load_gn("decoder.norm_out", 128, vae->norm_out) ||
            !load_conv("decoder.conv_out", 3, 128, 3, 8, vae->conv_out)) {
            delete vae; return -9;
        }

        /* K-11a fix: phase 2 — ONE uninit host blob + ONE cudaMalloc + ONE parallel transpose pool + ONE cudaMemcpy. */
        if (total_bytes > 0u) {
            std::unique_ptr<uint8_t[]> h_blob(new (std::nothrow) uint8_t[total_bytes]);
            if (!h_blob) { delete vae; return -5; }
            void* d_blob = nullptr;
            if (cudaMalloc(&d_blob, total_bytes) != cudaSuccess) { delete vae; return -5; }
            vae->weight_allocs.push_back(d_blob);   /* ANY later failure frees d_blob with 0 leak */

            for (const SmallCopy& sc : small_copies) memcpy(h_blob.get() + sc.offset, sc.data.data(), sc.data.size());

            struct ConvSlice { size_t job_idx; int32_t o_lo, o_hi; };
            std::vector<ConvSlice> slices;
            for (size_t ji = 0; ji < conv_jobs.size(); ++ji) {
                const ConvJob& j = conv_jobs[ji];
                const bool direct = (j.info.dtype == "F32" || j.info.dtype == "BF16");
                if (!direct) {
                    slices.push_back(ConvSlice{ji, 0, j.co});   /* single slice: read_as_f32 called once per job */
                } else {
                    for (int32_t o = 0; o < j.co; o += 64) slices.push_back(ConvSlice{ji, o, std::min(o + 64, j.co)});
                }
                if (j.co_pad > j.co) slices.push_back(ConvSlice{ji, j.co, j.co_pad});   /* pad-row zeroing */
            }

            std::atomic<size_t> next_idx{0};
            std::atomic<bool> ok{true};
            const size_t nthreads = std::min<size_t>(8u, std::min<size_t>(slices.size(),
                std::max<size_t>(1u, static_cast<size_t>(std::thread::hardware_concurrency()))));
            std::vector<std::thread> workers;
            workers.reserve(nthreads);
            auto worker = [&]() {
#ifdef _WIN32
              HANDLE wh = use_win_pread ? win_rf.open_worker_handle() : INVALID_HANDLE_VALUE;
              struct HandleGuard { HANDLE h; ~HandleGuard() { if (h != INVALID_HANDLE_VALUE) CloseHandle(h); } } hg{wh};
              std::vector<uint8_t> slice_buf;
              if (use_win_pread && wh == INVALID_HANDLE_VALUE) { ok.store(false); return; }
#endif
              try {
                for (;;) {
                    const size_t s = next_idx.fetch_add(1u);
                    if (s >= slices.size()) break;
                    const ConvSlice& sl = slices[s];
                    const ConvJob& job = conv_jobs[sl.job_idx];
                    uint16_t* dst_w = reinterpret_cast<uint16_t*>(h_blob.get() + job.w_off);
                    const int32_t K = job.ksz * job.ksz * job.ci;
                    if (sl.o_lo >= job.co) {   /* pad rows co..co_pad-1: zero only */
                        const int32_t hi = std::min(sl.o_hi, job.co_pad);
                        memset(dst_w + static_cast<size_t>(sl.o_lo) * K, 0, static_cast<size_t>(hi - sl.o_lo) * K * 2u);
                        continue;
                    }
                    const uint8_t* src_b = nullptr;
                    int32_t o_base = 0;
#ifdef _WIN32
                    if (use_win_pread) {
                        const size_t elem_sz = (job.info.dtype == "F32") ? 4u : 2u;
                        const size_t row_bytes = static_cast<size_t>(K) * elem_sz;
                        const size_t slice_bytes = static_cast<size_t>(sl.o_hi - sl.o_lo) * row_bytes;
                        slice_buf.resize(slice_bytes);
                        const uint64_t f_off = data_base + job.info.begin + static_cast<uint64_t>(sl.o_lo) * row_bytes;
                        if (!fdit::WinFileReader::pread_handle(wh, f_off, slice_buf.data(), slice_bytes)) {
                            ok.store(false);
                            continue;
                        }
                        src_b = slice_buf.data();
                        o_base = sl.o_lo;
                    } else
#endif
                    {
                        src_b = raw + job.info.begin;
                        o_base = 0;
                    }
                    if (job.info.dtype == "F32") {
                        for (int32_t o = sl.o_lo; o < sl.o_hi; ++o) {
                            uint16_t* do_p = dst_w + static_cast<size_t>(o) * K;
                            const size_t ro = static_cast<size_t>(o - o_base);
                            if (job.ksz == 1) {
                                for (int32_t i = 0; i < job.ci; ++i) {
                                    float fv; memcpy(&fv, src_b + (ro * job.ci + i) * 4u, 4u);
                                    do_p[i] = f32_to_bf16_rn(fv);
                                }
                            } else {
                                for (int32_t i = 0; i < job.ci; ++i) {
                                    const uint8_t* srow = src_b + ((ro * job.ci + i) * static_cast<size_t>(job.ksz * job.ksz)) * 4u;
                                    for (int32_t tap = 0; tap < job.ksz * job.ksz; ++tap) {
                                        float fv; memcpy(&fv, srow + tap * 4u, 4u);
                                        do_p[tap * job.ci + i] = f32_to_bf16_rn(fv);
                                    }
                                }
                            }
                        }
                    } else if (job.info.dtype == "BF16") {
                        for (int32_t o = sl.o_lo; o < sl.o_hi; ++o) {
                            uint16_t* do_p = dst_w + static_cast<size_t>(o) * K;
                            const size_t ro = static_cast<size_t>(o - o_base);
                            if (job.ksz == 1) {
                                for (int32_t i = 0; i < job.ci; ++i) {
                                    uint16_t u; memcpy(&u, src_b + (ro * job.ci + i) * 2u, 2u);
                                    do_p[i] = u;
                                }
                            } else {
                                for (int32_t i = 0; i < job.ci; ++i) {
                                    const uint8_t* srow = src_b + ((ro * job.ci + i) * static_cast<size_t>(job.ksz * job.ksz)) * 2u;
                                    for (int32_t tap = 0; tap < job.ksz * job.ksz; ++tap) {
                                        uint16_t u; memcpy(&u, srow + tap * 2u, 2u);
                                        do_p[tap * job.ci + i] = u;
                                    }
                                }
                            }
                        }
                    } else {
                        /* rare fallback (F16 etc.): read_as_f32 once per job, single-slice only */
                        std::vector<float> hw;
                        fdit::StTensorInfo local_info = job.info;
                        const uint8_t* base_p = raw;
#ifdef _WIN32
                        if (use_win_pread) {
                            local_info.begin = 0;
                            local_info.end = job.info.end - job.info.begin;
                            base_p = src_b;
                        }
#endif
                        if (!read_as_f32(base_p, local_info, static_cast<size_t>(job.co) * job.ci * job.ksz * job.ksz, hw)) { ok.store(false); continue; }
                        for (int32_t o = sl.o_lo; o < sl.o_hi; ++o) {
                            uint16_t* do_p = dst_w + static_cast<size_t>(o) * K;
                            for (int32_t kh = 0; kh < job.ksz; ++kh) {
                                for (int32_t kw = 0; kw < job.ksz; ++kw) {
                                    const int32_t kbase = (kh * job.ksz + kw) * job.ci;
                                    for (int32_t i = 0; i < job.ci; ++i) {
                                        const size_t src_i = ((static_cast<size_t>(o) * job.ci + i) * job.ksz + kh) * job.ksz + kw;
                                        do_p[kbase + i] = f32_to_bf16_rn(hw[src_i]);
                                    }
                                }
                            }
                        }
                    }
                }
              } catch (...) { ok.store(false); }   /* allocation exception in a thread must not terminate() */
            };
            try {
                for (size_t t = 0; t < nthreads; ++t) workers.emplace_back(worker);
            } catch (...) {
                ok.store(false);   /* all spawned threads still joined below -> 0 leak */
            }
            for (std::thread& w : workers) w.join();

            if (!ok.load()) { delete vae; return -6; }
            /* K-18c: upload 94.8 MiB weight blob on a non-blocking stream so overlapped preload
             * (K-17d) never synchronizes with or stalls the caller's default DiT compute stream. */
            bool used_default_stream = false;
            cudaStream_t up_st = nullptr;
            cudaError_t ue = cudaSuccess;
            if (cudaStreamCreateWithFlags(&up_st, cudaStreamNonBlocking) == cudaSuccess) {
                ue = cudaMemcpyAsync(d_blob, h_blob.get(), total_bytes, cudaMemcpyHostToDevice, up_st);
                if (ue == cudaSuccess) ue = cudaStreamSynchronize(up_st);
                cudaStreamDestroy(up_st);
            } else {
                (void)cudaGetLastError();
                used_default_stream = true;
                ue = cudaMemcpy(d_blob, h_blob.get(), total_bytes, cudaMemcpyHostToDevice);
            }
            if (ue != cudaSuccess) { delete vae; return -5; }
            for (const Patch& pt : patches) {
                *pt.target = static_cast<uint8_t*>(d_blob) + pt.offset;
            }
            if (used_default_stream && cudaStreamSynchronize(nullptr) != cudaSuccess) { delete vae; return -10; }
        }

        /* 6. Fixed GN reduction scratch */
        bool gok =
            (cudaMalloc(&vae->d_gn_sum, kNumGroups * sizeof(float)) == cudaSuccess) &&
            (cudaMalloc(&vae->d_gn_var, kNumGroups * sizeof(float)) == cudaSuccess) &&
            (cudaMalloc(&vae->d_gn_eff_s, 512 * sizeof(float)) == cudaSuccess) &&
            (cudaMalloc(&vae->d_gn_eff_b, 512 * sizeof(float)) == cudaSuccess) &&
            (cudaMalloc(&vae->d_gn_gmean, kNumGnLayers * kNumGroups * sizeof(float)) == cudaSuccess) &&
            (cudaMalloc(&vae->d_gn_gvar,  kNumGnLayers * kNumGroups * sizeof(float)) == cudaSuccess) &&
            (cudaMalloc(&vae->d_gn_psum, 128u * kNumGroups * sizeof(double)) == cudaSuccess) &&
            (cudaMalloc(&vae->d_gn_psq,  128u * kNumGroups * sizeof(double)) == cudaSuccess);
        if (!gok) { delete vae; return -5; }

        /* K-14c: join the warmup thread on the happy path before recording load_ms. */
        if (vae->lt_warmup_thread.joinable()) vae->lt_warmup_thread.join();

        vae->model_path = safetensors_path;
        vae->stats.load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        vae->stats.weights_vram_bytes = vae->weights_bytes;
        *out_vae = vae;
        return 0;
    } catch (...) {
        delete vae;
        return -99;
    }
}

FDIT_API int32_t fdit_flux2_vae_decode_hann_rgb8(
    FditFlux2Vae* vae,
    const void* latent_bf16,
    int32_t is_device_ptr,
    int32_t lat_h,
    int32_t lat_w,
    int32_t tile_latent,
    int32_t overlap_latent,
    int32_t sync_groupnorm,
    float gn_blend_alpha,
    uint8_t* out_rgb8_host,
    cudaStream_t stream)
{
    if (!vae || !latent_bf16 || !out_rgb8_host) return -1;
    /* #460 P2-4: lat_h/lat_w <= 1024 (up to 16384x16384; multi-tile host acc+wsum is ~16 B/px,
     * i.e. 256 MiB @ 4096^2 and up to ~4.3 GiB @ 16384^2, caught cleanly via std::bad_alloc -> -99). */
    if (lat_h <= 0 || lat_w <= 0 || lat_h > 1024 || lat_w > 1024) return -1;
    if (!isfinite(gn_blend_alpha)) return -1;
    if (gn_blend_alpha < 0.0f) gn_blend_alpha = 0.0f;
    if (gn_blend_alpha > 1.0f) gn_blend_alpha = 1.0f;

    if (tile_latent <= 0) tile_latent = 64;
    if (tile_latent < 8) tile_latent = 8;
    if (tile_latent > 256) tile_latent = 256;
    if (overlap_latent < 0) overlap_latent = 12;
    if (overlap_latent >= tile_latent) overlap_latent = tile_latent - 1;

    try {
        auto t0 = std::chrono::steady_clock::now();
        /* Wave FD-W7a1: FLUX.1 16-ch latent is [16, H/8, W/8] (spatial scale 8x). */
        const int32_t kScale = vae->is_flux1_16ch ? 8 : 16;
        const int32_t out_h = lat_h * kScale;
        const int32_t out_w = lat_w * kScale;

        std::vector<int32_t> ys = make_tile_starts(lat_h, tile_latent, overlap_latent);
        std::vector<int32_t> xs = make_tile_starts(lat_w, tile_latent, overlap_latent);
        const bool multi_tile = (ys.size() * xs.size()) > 1u;
        const bool do_sync_gn = multi_tile && (sync_groupnorm != 0);

        int32_t max_th = (lat_h < tile_latent) ? lat_h : tile_latent;
        int32_t max_tw = (lat_w < tile_latent) ? lat_w : tile_latent;
        int32_t sh = 1, sw = 1, ph = 0, pw = 0;
        if (do_sync_gn) {
            sh = (lat_h + 47) / 48; if (sh < 1) sh = 1;
            sw = (lat_w + 47) / 48; if (sw < 1) sw = 1;
            ph = (lat_h + sh - 1) / sh;
            pw = (lat_w + sw - 1) / sw;
            if (ph > max_th) max_th = ph;
            if (pw > max_tw) max_tw = pw;
        }
        if (!vae->ensure_scratch(max_th, max_tw)) return -3;

        std::vector<uint16_t> h_tile_stage;
        auto upload_sub = [&](int32_t y0, int32_t x0, int32_t sy, int32_t sx, int32_t th, int32_t tw) -> cudaError_t {
            if (vae->is_flux1_16ch) {
                /* Wave FD-W7a1: strictly BF16 latent [z_ch, lh, lw] -> tile-local d_z_tile. */
                const int64_t tot = static_cast<int64_t>(vae->z_channels) * th * tw;
                if (is_device_ptr != 0) {
                    vae_extract_latent_ch_kernel<<<static_cast<uint32_t>((tot + 255LL) / 256LL), 256, 0, stream>>>(
                        static_cast<const __nv_bfloat16*>(latent_bf16), vae->d_z_tile, vae->z_channels, lat_h, lat_w,
                        y0, x0, sy, sx, th, tw, 0, 0);
                    return cudaGetLastError();
                }
                const uint16_t* hs = static_cast<const uint16_t*>(latent_bf16);
                const size_t plane = static_cast<size_t>(lat_h) * static_cast<size_t>(lat_w);
                const size_t tplane = static_cast<size_t>(th) * static_cast<size_t>(tw);
                h_tile_stage.resize(static_cast<size_t>(vae->z_channels) * tplane);
                for (int32_t c = 0; c < vae->z_channels; ++c) {
                    const uint16_t* sc = hs + static_cast<size_t>(c) * plane;
                    uint16_t* dc = h_tile_stage.data() + static_cast<size_t>(c) * tplane;
                    for (int32_t ty = 0; ty < th; ++ty) {
                        const uint16_t* sr = sc + static_cast<size_t>(y0 + ty * sy) * static_cast<size_t>(lat_w) + static_cast<size_t>(x0);
                        uint16_t* dr = dc + static_cast<size_t>(ty) * static_cast<size_t>(tw);
                        if (sx == 1) {
                            memcpy(dr, sr, static_cast<size_t>(tw) * 2u);
                        } else {
                            for (int32_t tx = 0; tx < tw; ++tx) dr[tx] = sr[tx * sx];
                        }
                    }
                }
                cudaError_t ce = cudaMemcpyAsync(vae->d_z_tile, h_tile_stage.data(),
                                                 h_tile_stage.size() * 2u, cudaMemcpyHostToDevice, stream);
                if (ce != cudaSuccess) return ce;
                return cudaStreamSynchronize(stream);
            }
            if (is_device_ptr != 0) {
                int64_t tot = static_cast<int64_t>(128) * th * tw;
                vae_extract_latent_kernel<<<static_cast<uint32_t>((tot + 255LL) / 256LL), 256, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(latent_bf16), vae->d_z_tile,
                    lat_h, lat_w, y0, x0, sy, sx, th, tw);
                return cudaGetLastError();
            }
            const uint16_t* hs = static_cast<const uint16_t*>(latent_bf16);
            h_tile_stage.resize(static_cast<size_t>(128) * th * tw);
            for (int32_t c = 0; c < 128; ++c) {
                const uint16_t* sc = hs + static_cast<size_t>(c) * static_cast<size_t>(lat_h) * static_cast<size_t>(lat_w);
                uint16_t* dc = h_tile_stage.data() + static_cast<size_t>(c) * static_cast<size_t>(th) * static_cast<size_t>(tw);
                for (int32_t ty = 0; ty < th; ++ty) {
                    const uint16_t* sr = sc + static_cast<size_t>(y0 + ty * sy) * static_cast<size_t>(lat_w) + static_cast<size_t>(x0);
                    uint16_t* dr = dc + static_cast<size_t>(ty) * static_cast<size_t>(tw);
                    if (sx == 1) {
                        memcpy(dr, sr, static_cast<size_t>(tw) * 2u);
                    } else {
                        for (int32_t tx = 0; tx < tw; ++tx) dr[tx] = sr[tx * sx];
                    }
                }
            }
            cudaError_t ce = cudaMemcpyAsync(vae->d_z_tile, h_tile_stage.data(),
                                             h_tile_stage.size() * 2u, cudaMemcpyHostToDevice, stream);
            if (ce != cudaSuccess) return ce;
            return cudaStreamSynchronize(stream);
        };

        /* 1. Optional variance-preserving strided proxy pass for global GroupNorm stats */
        int32_t gn_mode = 0;
        if (do_sync_gn) {
            cudaError_t e = upload_sub(0, 0, sh, sw, ph, pw);
            if (e != cudaSuccess) return -10;
            e = vae->decode_tile_graphed(ph, pw, /*gn_mode=*/1, gn_blend_alpha, /*need_rgb=*/false, stream, nullptr, /*multi_tile=*/false);
            if (e != cudaSuccess) return -11;
            gn_mode = 2;
        }

        auto f_to_u8 = [](float v) -> uint8_t {
            if (v <= 0.0f) return 0u;
            if (v >= 1.0f) return 255u;
            int iv = static_cast<int>(nearbyintf(v * 255.0f));
            if (iv < 0) iv = 0;
            if (iv > 255) iv = 255;
            return static_cast<uint8_t>(iv);
        };

        std::vector<float> h_rgb_tile;
        if (!multi_tile) {
            cudaError_t e = upload_sub(0, 0, 1, 1, lat_h, lat_w);
            if (e != cudaSuccess) return -12;
            /* K-7: single-tile on-GPU rgb8 pack into d_rgb_tile (np*3*4 B >= np*3 B): zero extra VRAM. */
            uint8_t* d_rgb8 = reinterpret_cast<uint8_t*>(vae->d_rgb_tile);
            e = vae->decode_tile_graphed(lat_h, lat_w, 0, 0.0f, true, stream, d_rgb8, /*multi_tile=*/false);
            if (e != cudaSuccess) return -13;
            size_t np = static_cast<size_t>(out_h) * out_w;
            e = cudaMemcpyAsync(out_rgb8_host, d_rgb8, np * 3u, cudaMemcpyDeviceToHost, stream);
            if (e != cudaSuccess) return -14;
            e = cudaStreamSynchronize(stream);
            if (e != cudaSuccess) return -14;
        } else {
            /* K-10a: overlapped double-buffered pinned D2H + async sequential CPU Hann blend. */
            size_t full_pix = static_cast<size_t>(out_h) * out_w;
            /* calloc-backed RAII acc/wsum (OS demand-zero pages; exact same FP accumulation order). */
            std::unique_ptr<float, decltype(&std::free)> acc(
                static_cast<float*>(std::calloc(full_pix * 3u, sizeof(float))), &std::free);
            std::unique_ptr<float, decltype(&std::free)> wsum(
                static_cast<float*>(std::calloc(full_pix, sizeof(float))), &std::free);
            if (!acc || !wsum) return -23;

            /* Max tile pixel count for pinned host buffers. */
            size_t max_tile_pix = 0;
            for (size_t yi = 0; yi < ys.size(); ++yi) {
                int32_t y0 = ys[yi];
                int32_t y1 = (y0 + tile_latent < lat_h) ? (y0 + tile_latent) : lat_h;
                for (size_t xi = 0; xi < xs.size(); ++xi) {
                    int32_t x0 = xs[xi];
                    int32_t x1 = (x0 + tile_latent < lat_w) ? (x0 + tile_latent) : lat_w;
                    size_t tp = static_cast<size_t>(y1 - y0) * kScale * static_cast<size_t>(x1 - x0) * kScale;
                    if (tp > max_tile_pix) max_tile_pix = tp;
                }
            }
            if (!vae->ensure_host_helpers(max_tile_pix)) return -23;

            struct BlendJob { int32_t slot; int32_t py0, px0, pth, ptw;
                              std::vector<float> wy, wx; cudaEvent_t d2h_ev; };
            std::deque<BlendJob> jobs;
            std::mutex mtx; std::condition_variable cv;
            bool slot_busy[2] = {false, false};
            bool stop = false; std::atomic<bool> blend_err{false};

            std::thread blender([&]() {
                for (;;) {
                    BlendJob j;
                    {
                        std::unique_lock<std::mutex> lk(mtx);
                        cv.wait(lk, [&]{ return stop || !jobs.empty(); });
                        if (stop && jobs.empty()) break;
                        j = std::move(jobs.front()); jobs.pop_front();
                    }
                    cudaError_t se = cudaEventSynchronize(j.d2h_ev);
                    if (se != cudaSuccess) { blend_err.store(true); }
                    else {
                        const float* src = vae->h_pin_rgb[j.slot];
                        for (int32_t dy = 0; dy < j.pth; ++dy) {
                            float rwy = j.wy[static_cast<size_t>(dy)];
                            const float* sr = src + static_cast<size_t>(dy) * static_cast<size_t>(j.ptw) * 3u;
                            size_t dst_row = static_cast<size_t>(j.py0 + dy) * static_cast<size_t>(out_w) + static_cast<size_t>(j.px0);
                            float* ar = acc.get() + dst_row * 3u;
                            float* wr = wsum.get() + dst_row;
                            for (int32_t dx = 0; dx < j.ptw; ++dx) {
                                float w = rwy * j.wx[static_cast<size_t>(dx)];
                                const size_t d3 = static_cast<size_t>(dx) * 3u;
                                ar[d3 + 0u] += sr[d3 + 0u] * w;
                                ar[d3 + 1u] += sr[d3 + 1u] * w;
                                ar[d3 + 2u] += sr[d3 + 2u] * w;
                                wr[dx] += w;
                            }
                        }
                    }
                    { std::lock_guard<std::mutex> lk(mtx); slot_busy[j.slot] = false; }
                    cv.notify_all();
                }
            });

            /* RAII teardown: always join blender + drain d2h_stream. */
            struct Guard { bool* s; std::condition_variable* c; std::thread* t; cudaStream_t* ds; std::mutex* m;
                           void finish() { if (t && t->joinable()) { { std::lock_guard<std::mutex> lk(*m); *s = true; } c->notify_all(); t->join(); } if (ds && *ds) (void)cudaStreamSynchronize(*ds); }
                           ~Guard() { finish(); } }
                guard{&stop, &cv, &blender, &vae->d2h_stream, &mtx};

            cudaEvent_t prev_d2h_ev = nullptr; bool has_prev_d2h = false;
            size_t tile_idx = 0;
            for (size_t yi = 0; yi < ys.size(); ++yi) {
                int32_t y0 = ys[yi];
                int32_t y1 = (y0 + tile_latent < lat_h) ? (y0 + tile_latent) : lat_h;
                int32_t th = y1 - y0;
                int32_t py0 = y0 * kScale, pth = th * kScale;
                int32_t fade_t = (yi > 0) ? (overlap_latent * kScale) : 0;
                int32_t fade_b = (yi + 1u < ys.size()) ? (overlap_latent * kScale) : 0;
                std::vector<float> wy = make_1d_hann_ramp(pth, fade_t, fade_b);

                for (size_t xi = 0; xi < xs.size(); ++xi) {
                    int32_t x0 = xs[xi];
                    int32_t x1 = (x0 + tile_latent < lat_w) ? (x0 + tile_latent) : lat_w;
                    int32_t tw = x1 - x0;
                    int32_t px0 = x0 * kScale, ptw = tw * kScale;
                    int32_t fade_l = (xi > 0) ? (overlap_latent * kScale) : 0;
                    int32_t fade_r = (xi + 1u < xs.size()) ? (overlap_latent * kScale) : 0;
                    std::vector<float> wx = make_1d_hann_ramp(ptw, fade_l, fade_r);

                    int32_t slot = static_cast<int32_t>(tile_idx & 1u);
                    /* Wait for blender to finish previous use of this slot. */
                    { std::unique_lock<std::mutex> lk(mtx);
                      cv.wait(lk, [&]{ return !slot_busy[slot] || stop || blend_err.load(); }); }
                    if (blend_err.load()) return -22;

                    cudaError_t e = upload_sub(y0, x0, 1, 1, th, tw);
                    if (e != cudaSuccess) return -20;
                    if (vae_use_cuda_graph(/*multi_tile=*/true)) {
                        /* W-4: hoist prior tile's D2H wait OUTSIDE graph capture so no external
                         * cross-stream cudaStreamWaitEvent is ever captured inside a reusable graph. */
                        if (has_prev_d2h) {
                            e = cudaStreamWaitEvent(stream, prev_d2h_ev, 0);
                            if (e != cudaSuccess) return -21;
                        }
                        e = vae->decode_tile_graphed(th, tw, gn_mode, gn_blend_alpha, true, stream, nullptr, /*multi_tile=*/true);
                    } else {
                        e = vae->decode_tile(th, tw, gn_mode, gn_blend_alpha, true, stream, nullptr,
                                             has_prev_d2h ? prev_d2h_ev : nullptr);
                    }
                    if (e != cudaSuccess) return -21;

                    size_t tnp = static_cast<size_t>(pth) * ptw;
                    e = cudaEventRecord(vae->ev_tile_ready, stream);
                    if (e != cudaSuccess) return -22;
                    e = cudaStreamWaitEvent(vae->d2h_stream, vae->ev_tile_ready, 0);
                    if (e != cudaSuccess) return -22;
                    e = cudaMemcpyAsync(vae->h_pin_rgb[slot], vae->d_rgb_tile, tnp * 3u * sizeof(float),
                                        cudaMemcpyDeviceToHost, vae->d2h_stream);
                    if (e != cudaSuccess) return -22;
                    e = cudaEventRecord(vae->ev_d2h_done[slot], vae->d2h_stream);
                    if (e != cudaSuccess) return -22;
#ifdef _WIN32
                    /* Flush WDDM queues so async tile D2H overlaps with next tile compute. */
                    (void)cudaStreamQuery(stream);
                    (void)cudaStreamQuery(vae->d2h_stream);
#endif

                    { std::lock_guard<std::mutex> lk(mtx);
                      slot_busy[slot] = true;
                      jobs.push_back({slot, py0, px0, pth, ptw, wy, wx, vae->ev_d2h_done[slot]}); }
                    cv.notify_all();

                    prev_d2h_ev = vae->ev_d2h_done[slot]; has_prev_d2h = true;
                    ++tile_idx;
                }
            }
            /* Explicit join before f_to_u8 reads acc/wsum; idempotent (dtor re-runs finish()). */
            guard.finish();
            if (blend_err.load()) return -22;

            /* Parallel f_to_u8 for large images. */
            if (full_pix >= (1u << 20)) {
                unsigned n_threads = std::min(4u, std::max(1u, std::thread::hardware_concurrency()));
                std::vector<std::thread> ths;
                size_t chunk = (full_pix + n_threads - 1) / n_threads;
                for (unsigned t = 0; t < n_threads; ++t) {
                    size_t ps = static_cast<size_t>(t) * chunk;
                    if (ps >= full_pix) break;
                    size_t pe = ps + chunk; if (pe > full_pix) pe = full_pix;
                    ths.emplace_back([&, ps, pe]() {
                        for (size_t p = ps; p < pe; ++p) {
                            float iw = 1.0f / ((wsum.get()[p] > 1e-6f) ? wsum.get()[p] : 1e-6f);
                            out_rgb8_host[p*3+0] = f_to_u8(acc.get()[p*3+0] * iw);
                            out_rgb8_host[p*3+1] = f_to_u8(acc.get()[p*3+1] * iw);
                            out_rgb8_host[p*3+2] = f_to_u8(acc.get()[p*3+2] * iw);
                        }
                    });
                }
                for (auto& th : ths) th.join();
            } else {
                for (size_t p = 0; p < full_pix; ++p) {
                    float iw = 1.0f / ((wsum.get()[p] > 1e-6f) ? wsum.get()[p] : 1e-6f);
                    out_rgb8_host[p*3+0] = f_to_u8(acc.get()[p*3+0] * iw);
                    out_rgb8_host[p*3+1] = f_to_u8(acc.get()[p*3+1] * iw);
                    out_rgb8_host[p*3+2] = f_to_u8(acc.get()[p*3+2] * iw);
                }
            }
        }

        vae->stats.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        vae->stats.weights_vram_bytes = vae->weights_bytes;
        vae->stats.scratch_vram_bytes = vae->scratch_bytes;
        vae->stats.tiles_x = static_cast<int32_t>(xs.size());
        vae->stats.tiles_y = static_cast<int32_t>(ys.size());
        vae->stats.tile_latent = tile_latent;
        vae->stats.overlap_latent = overlap_latent;
        vae->stats.sync_groupnorm = do_sync_gn ? 1 : 0;
        return 0;
    } catch (...) {
        (void)cudaStreamSynchronize(stream);
        return -99;
    }
}

/* Wave FD-W33c: decode already-denormalized 32-channel NCHW FP32 latents [32, lat_h, lat_w]
 * (e.g. fdit_ideogram46_unpack_out_latent_f32 output) straight through the 32-channel decoder
 * (post_quant_conv if present -> conv_in -> 8x Hann-tiled upsample), SKIPPING bn_mean/bn_std and
 * the 2x2 unpatchify. RGB output is [lat_h*8, lat_w*8, 3] HWC uint8 on host (lat_h/lat_w are the
 * ALREADY 32-ch spatial dims at scale 8, like is_flux1_16ch). sync_groupnorm uses the fixed
 * 0.5f Hann GN blend alpha matching the multi-tile convention of fdit_flux2_vae_decode_hann_rgb8. */
FDIT_API int32_t fdit_flux2_vae_decode_raw32_hann_rgb8(
    FditFlux2Vae* vae,
    const float* latent_f32_nchw,
    int32_t is_device_ptr,
    int32_t lat_h,
    int32_t lat_w,
    int32_t tile_latent,
    int32_t overlap_latent,
    int32_t sync_groupnorm,
    uint8_t* out_rgb8_hwc,
    cudaStream_t stream)
{
    if (!vae || vae->is_flux1_16ch) return -1;
    if (!latent_f32_nchw || !out_rgb8_hwc) return -1;
    if (lat_h <= 0 || lat_w <= 0 || lat_h > 1024 || lat_w > 1024) return -1;
    if (tile_latent < 16) return -1;
    if (overlap_latent < 0) return -1;
    if (tile_latent > 256) tile_latent = 256;
    if (overlap_latent >= tile_latent) overlap_latent = tile_latent - 1;
    const float gn_blend_alpha = 0.5f;

    try {
        auto t0 = std::chrono::steady_clock::now();
        /* Raw-32ch latents are already at pixel/8 resolution (spatial scale 8x, NO unpatchify). */
        const int32_t kScale = 8;
        const int32_t out_h = lat_h * kScale;
        const int32_t out_w = lat_w * kScale;

        std::vector<int32_t> ys = make_tile_starts(lat_h, tile_latent, overlap_latent);
        std::vector<int32_t> xs = make_tile_starts(lat_w, tile_latent, overlap_latent);
        const bool multi_tile = (ys.size() * xs.size()) > 1u;
        const bool do_sync_gn = multi_tile && (sync_groupnorm != 0);

        int32_t max_th = (lat_h < tile_latent) ? lat_h : tile_latent;
        int32_t max_tw = (lat_w < tile_latent) ? lat_w : tile_latent;
        int32_t sh = 1, sw = 1, ph = 0, pw = 0;
        if (do_sync_gn) {
            sh = (lat_h + 47) / 48; if (sh < 1) sh = 1;
            sw = (lat_w + 47) / 48; if (sw < 1) sw = 1;
            ph = (lat_h + sh - 1) / sh;
            pw = (lat_w + sw - 1) / sw;
            if (ph > max_th) max_th = ph;
            if (pw > max_tw) max_tw = pw;
        }
        if (!vae->ensure_scratch(max_th, max_tw)) return -3;

        std::vector<float> h_tile_stage;
        auto upload_sub = [&](int32_t y0, int32_t x0, int32_t sy, int32_t sx, int32_t th, int32_t tw) -> cudaError_t {
            if (is_device_ptr != 0) {
                const int64_t tot = static_cast<int64_t>(32) * th * tw;
                vae_extract_raw32_f32_kernel<<<static_cast<uint32_t>((tot + 255LL) / 256LL), 256, 0, stream>>>(
                    latent_f32_nchw, reinterpret_cast<float*>(vae->d_z_tile),
                    lat_h, lat_w, y0, x0, sy, sx, th, tw);
                return cudaGetLastError();
            }
            const size_t tplane = static_cast<size_t>(th) * static_cast<size_t>(tw);
            h_tile_stage.resize(static_cast<size_t>(32) * tplane);
            for (int32_t c = 0; c < 32; ++c) {
                const float* sc = latent_f32_nchw + static_cast<size_t>(c) * static_cast<size_t>(lat_h) * static_cast<size_t>(lat_w);
                float* dc = h_tile_stage.data() + static_cast<size_t>(c) * tplane;
                for (int32_t ty = 0; ty < th; ++ty) {
                    const float* sr = sc + static_cast<size_t>(y0 + ty * sy) * static_cast<size_t>(lat_w) + static_cast<size_t>(x0);
                    float* dr = dc + static_cast<size_t>(ty) * static_cast<size_t>(tw);
                    if (sx == 1) {
                        memcpy(dr, sr, static_cast<size_t>(tw) * sizeof(float));
                    } else {
                        for (int32_t tx = 0; tx < tw; ++tx) dr[tx] = sr[static_cast<size_t>(tx) * sx];
                    }
                }
            }
            cudaError_t ce = cudaMemcpyAsync(vae->d_z_tile, h_tile_stage.data(),
                                             h_tile_stage.size() * sizeof(float), cudaMemcpyHostToDevice, stream);
            if (ce != cudaSuccess) return ce;
            return cudaStreamSynchronize(stream);
        };

        /* 1. Optional variance-preserving strided proxy pass for global GroupNorm stats. */
        int32_t gn_mode = 0;
        if (do_sync_gn) {
            cudaError_t e = upload_sub(0, 0, sh, sw, ph, pw);
            if (e != cudaSuccess) return -10;
            e = vae->decode_tile_raw32(ph, pw, /*gn_mode=*/1, gn_blend_alpha, /*need_rgb=*/false, stream);
            if (e != cudaSuccess) return -11;
            gn_mode = 2;
        }

        auto f_to_u8 = [](float v) -> uint8_t {
            if (v <= 0.0f) return 0u;
            if (v >= 1.0f) return 255u;
            int iv = static_cast<int>(nearbyintf(v * 255.0f));
            if (iv < 0) iv = 0;
            if (iv > 255) iv = 255;
            return static_cast<uint8_t>(iv);
        };

        if (!multi_tile) {
            cudaError_t e = upload_sub(0, 0, 1, 1, lat_h, lat_w);
            if (e != cudaSuccess) return -12;
            /* Single-tile on-GPU rgb8 pack into d_rgb_tile (np*3*4 B >= np*3 B): zero extra VRAM. */
            uint8_t* d_rgb8 = reinterpret_cast<uint8_t*>(vae->d_rgb_tile);
            e = vae->decode_tile_raw32(lat_h, lat_w, 0, 0.0f, true, stream, d_rgb8);
            if (e != cudaSuccess) return -13;
            size_t np = static_cast<size_t>(out_h) * out_w;
            e = cudaMemcpyAsync(out_rgb8_hwc, d_rgb8, np * 3u, cudaMemcpyDeviceToHost, stream);
            if (e != cudaSuccess) return -14;
            e = cudaStreamSynchronize(stream);
            if (e != cudaSuccess) return -14;
        } else {
            /* K-10a: overlapped double-buffered pinned D2H + async sequential CPU Hann blend. */
            size_t full_pix = static_cast<size_t>(out_h) * out_w;
            std::unique_ptr<float, decltype(&std::free)> acc(
                static_cast<float*>(std::calloc(full_pix * 3u, sizeof(float))), &std::free);
            std::unique_ptr<float, decltype(&std::free)> wsum(
                static_cast<float*>(std::calloc(full_pix, sizeof(float))), &std::free);
            if (!acc || !wsum) return -23;

            size_t max_tile_pix = 0;
            for (size_t yi = 0; yi < ys.size(); ++yi) {
                int32_t y0 = ys[yi];
                int32_t y1 = (y0 + tile_latent < lat_h) ? (y0 + tile_latent) : lat_h;
                for (size_t xi = 0; xi < xs.size(); ++xi) {
                    int32_t x0 = xs[xi];
                    int32_t x1 = (x0 + tile_latent < lat_w) ? (x0 + tile_latent) : lat_w;
                    size_t tp = static_cast<size_t>(y1 - y0) * kScale * static_cast<size_t>(x1 - x0) * kScale;
                    if (tp > max_tile_pix) max_tile_pix = tp;
                }
            }
            if (!vae->ensure_host_helpers(max_tile_pix)) return -23;

            struct BlendJob { int32_t slot; int32_t py0, px0, pth, ptw;
                              std::vector<float> wy, wx; cudaEvent_t d2h_ev; };
            std::deque<BlendJob> jobs;
            std::mutex mtx; std::condition_variable cv;
            bool slot_busy[2] = {false, false};
            bool stop = false; std::atomic<bool> blend_err{false};

            std::thread blender([&]() {
                for (;;) {
                    BlendJob j;
                    {
                        std::unique_lock<std::mutex> lk(mtx);
                        cv.wait(lk, [&]{ return stop || !jobs.empty(); });
                        if (stop && jobs.empty()) break;
                        j = std::move(jobs.front()); jobs.pop_front();
                    }
                    cudaError_t se = cudaEventSynchronize(j.d2h_ev);
                    if (se != cudaSuccess) { blend_err.store(true); }
                    else {
                        const float* src = vae->h_pin_rgb[j.slot];
                        for (int32_t dy = 0; dy < j.pth; ++dy) {
                            float rwy = j.wy[static_cast<size_t>(dy)];
                            const float* sr = src + static_cast<size_t>(dy) * static_cast<size_t>(j.ptw) * 3u;
                            size_t dst_row = static_cast<size_t>(j.py0 + dy) * static_cast<size_t>(out_w) + static_cast<size_t>(j.px0);
                            float* ar = acc.get() + dst_row * 3u;
                            float* wr = wsum.get() + dst_row;
                            for (int32_t dx = 0; dx < j.ptw; ++dx) {
                                float w = rwy * j.wx[static_cast<size_t>(dx)];
                                const size_t d3 = static_cast<size_t>(dx) * 3u;
                                ar[d3 + 0u] += sr[d3 + 0u] * w;
                                ar[d3 + 1u] += sr[d3 + 1u] * w;
                                ar[d3 + 2u] += sr[d3 + 2u] * w;
                                wr[dx] += w;
                            }
                        }
                    }
                    { std::lock_guard<std::mutex> lk(mtx); slot_busy[j.slot] = false; }
                    cv.notify_all();
                }
            });

            /* RAII teardown: always join blender + drain d2h_stream. */
            struct Guard { bool* s; std::condition_variable* c; std::thread* t; cudaStream_t* ds; std::mutex* m;
                           void finish() { if (t && t->joinable()) { { std::lock_guard<std::mutex> lk(*m); *s = true; } c->notify_all(); t->join(); } if (ds && *ds) (void)cudaStreamSynchronize(*ds); }
                           ~Guard() { finish(); } }
                    guard{&stop, &cv, &blender, &vae->d2h_stream, &mtx};

            cudaEvent_t prev_d2h_ev = nullptr; bool has_prev_d2h = false;
            size_t tile_idx = 0;
            for (size_t yi = 0; yi < ys.size(); ++yi) {
                int32_t y0 = ys[yi];
                int32_t y1 = (y0 + tile_latent < lat_h) ? (y0 + tile_latent) : lat_h;
                int32_t th = y1 - y0;
                int32_t py0 = y0 * kScale, pth = th * kScale;
                int32_t fade_t = (yi > 0) ? (overlap_latent * kScale) : 0;
                int32_t fade_b = (yi + 1u < ys.size()) ? (overlap_latent * kScale) : 0;
                std::vector<float> wy = make_1d_hann_ramp(pth, fade_t, fade_b);

                for (size_t xi = 0; xi < xs.size(); ++xi) {
                    int32_t x0 = xs[xi];
                    int32_t x1 = (x0 + tile_latent < lat_w) ? (x0 + tile_latent) : lat_w;
                    int32_t tw = x1 - x0;
                    int32_t px0 = x0 * kScale, ptw = tw * kScale;
                    int32_t fade_l = (xi > 0) ? (overlap_latent * kScale) : 0;
                    int32_t fade_r = (xi + 1u < xs.size()) ? (overlap_latent * kScale) : 0;
                    std::vector<float> wx = make_1d_hann_ramp(ptw, fade_l, fade_r);

                    int32_t slot = static_cast<int32_t>(tile_idx & 1u);
                    { std::unique_lock<std::mutex> lk(mtx);
                      cv.wait(lk, [&]{ return !slot_busy[slot] || stop || blend_err.load(); }); }
                    if (blend_err.load()) return -22;

                    cudaError_t e = upload_sub(y0, x0, 1, 1, th, tw);
                    if (e != cudaSuccess) return -20;
                    e = vae->decode_tile_raw32(th, tw, gn_mode, gn_blend_alpha, true, stream, nullptr,
                                               has_prev_d2h ? prev_d2h_ev : nullptr);
                    if (e != cudaSuccess) return -21;

                    size_t tnp = static_cast<size_t>(pth) * ptw;
                    e = cudaEventRecord(vae->ev_tile_ready, stream);
                    if (e != cudaSuccess) return -22;
                    e = cudaStreamWaitEvent(vae->d2h_stream, vae->ev_tile_ready, 0);
                    if (e != cudaSuccess) return -22;
                    e = cudaMemcpyAsync(vae->h_pin_rgb[slot], vae->d_rgb_tile, tnp * 3u * sizeof(float),
                                        cudaMemcpyDeviceToHost, vae->d2h_stream);
                    if (e != cudaSuccess) return -22;
                    e = cudaEventRecord(vae->ev_d2h_done[slot], vae->d2h_stream);
                    if (e != cudaSuccess) return -22;
#ifdef _WIN32
                    /* Flush WDDM queues so async tile D2H overlaps with next tile compute. */
                    (void)cudaStreamQuery(stream);
                    (void)cudaStreamQuery(vae->d2h_stream);
#endif

                    { std::lock_guard<std::mutex> lk(mtx);
                      slot_busy[slot] = true;
                      jobs.push_back({slot, py0, px0, pth, ptw, wy, wx, vae->ev_d2h_done[slot]}); }
                    cv.notify_all();

                    prev_d2h_ev = vae->ev_d2h_done[slot]; has_prev_d2h = true;
                    ++tile_idx;
                }
            }
            guard.finish();
            if (blend_err.load()) return -22;

            /* Parallel f_to_u8 for large images. */
            if (full_pix >= (1u << 20)) {
                unsigned n_threads = std::min(4u, std::max(1u, std::thread::hardware_concurrency()));
                std::vector<std::thread> ths;
                size_t chunk = (full_pix + n_threads - 1) / n_threads;
                for (unsigned t = 0; t < n_threads; ++t) {
                    size_t ps = static_cast<size_t>(t) * chunk;
                    if (ps >= full_pix) break;
                    size_t pe = ps + chunk; if (pe > full_pix) pe = full_pix;
                    ths.emplace_back([&, ps, pe]() {
                        for (size_t p = ps; p < pe; ++p) {
                            float iw = 1.0f / ((wsum.get()[p] > 1e-6f) ? wsum.get()[p] : 1e-6f);
                            out_rgb8_hwc[p*3+0] = f_to_u8(acc.get()[p*3+0] * iw);
                            out_rgb8_hwc[p*3+1] = f_to_u8(acc.get()[p*3+1] * iw);
                            out_rgb8_hwc[p*3+2] = f_to_u8(acc.get()[p*3+2] * iw);
                        }
                    });
                }
                for (auto& th : ths) th.join();
            } else {
                for (size_t p = 0; p < full_pix; ++p) {
                    float iw = 1.0f / ((wsum.get()[p] > 1e-6f) ? wsum.get()[p] : 1e-6f);
                    out_rgb8_hwc[p*3+0] = f_to_u8(acc.get()[p*3+0] * iw);
                    out_rgb8_hwc[p*3+1] = f_to_u8(acc.get()[p*3+1] * iw);
                    out_rgb8_hwc[p*3+2] = f_to_u8(acc.get()[p*3+2] * iw);
                }
            }
        }

        vae->stats.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        vae->stats.weights_vram_bytes = vae->weights_bytes;
        vae->stats.scratch_vram_bytes = vae->scratch_bytes;
        vae->stats.tiles_x = static_cast<int32_t>(xs.size());
        vae->stats.tiles_y = static_cast<int32_t>(ys.size());
        vae->stats.tile_latent = tile_latent;
        vae->stats.overlap_latent = overlap_latent;
        vae->stats.sync_groupnorm = do_sync_gn ? 1 : 0;
        return 0;
    } catch (...) {
        (void)cudaStreamSynchronize(stream);
        return -99;
    }
}

FDIT_API int32_t fdit_flux2_vae_get_stats(const FditFlux2Vae* vae, FditFlux2VaeStats* out_stats) {
    if (!vae || !out_stats) return -1;
    *out_stats = vae->stats;
    return 0;
}

FDIT_API void fdit_flux2_vae_destroy(FditFlux2Vae* vae) {
    delete vae;
}

} /* extern "C" */

/* ============================================================================
 * Phase S0-b + 8K O(1) Streaming VAE + Halo-Wrap Circular PBR Extensions
 * ============================================================================ */
namespace {

enum class VaeDecodeOutMode : int32_t {
    kRgb8 = 0,
    kRgb16 = 1,
    kStripStream = 2,
};

static inline uint8_t vae_f_to_u8(float v) {
    if (v <= 0.0f) return 0u;
    if (v >= 1.0f) return 255u;
    int iv = static_cast<int>(nearbyintf(v * 255.0f));
    if (iv < 0) iv = 0;
    if (iv > 255) iv = 255;
    return static_cast<uint8_t>(iv);
}

static int32_t decode_hann_core(
    FditFlux2Vae* vae,
    const void* latent_bf16,
    int32_t is_device_ptr,
    int32_t lat_h,
    int32_t lat_w,
    int32_t tile_latent,
    int32_t overlap_latent,
    int32_t sync_groupnorm,
    float gn_blend_alpha,
    bool clamp_rgb,
    bool circ_x,
    bool circ_y,
    VaeDecodeOutMode mode,
    uint8_t* out_rgb8_host,
    uint16_t* out_rgb16_host,
    FditVaeEmitRowsFn emit_rows,
    void* emit_user,
    cudaStream_t stream)
{
    if (!vae || !latent_bf16) return -1;
    if (mode == VaeDecodeOutMode::kRgb8 && !out_rgb8_host) return -1;
    if (mode == VaeDecodeOutMode::kRgb16 && !out_rgb16_host) return -1;
    if (mode == VaeDecodeOutMode::kStripStream && !emit_rows) return -1;
    /* Strip stream supports up to 32768x32768 (lat <= 2048); full-canvas up to 16384x16384 (lat <= 1024). */
    const int32_t max_lat = (mode == VaeDecodeOutMode::kStripStream) ? 2048 : 1024;
    if (lat_h <= 0 || lat_w <= 0 || lat_h > max_lat || lat_w > max_lat) return -1;
    if (!isfinite(gn_blend_alpha)) return -1;
    if (gn_blend_alpha < 0.0f) gn_blend_alpha = 0.0f;
    if (gn_blend_alpha > 1.0f) gn_blend_alpha = 1.0f;

    if (tile_latent <= 0) tile_latent = 64;
    if (tile_latent < 8) tile_latent = 8;
    if (tile_latent > 256) tile_latent = 256;
    if (overlap_latent < 0) overlap_latent = 12;
    if (overlap_latent >= tile_latent) overlap_latent = tile_latent - 1;

    try {
        auto t0 = std::chrono::steady_clock::now();
        /* Wave FD-W7a1: FLUX.1 16-ch latent is [16, H/8, W/8] (spatial scale 8x, NO 2x2
         * unpatchify); FLUX.2 keeps the packed [128, H/16, W/16] 16x scale. */
        const int32_t kScale = vae->is_flux1_16ch ? 8 : 16;
        const int32_t out_h = lat_h * kScale;
        const int32_t out_w = lat_w * kScale;
        const size_t full_pix = static_cast<size_t>(out_h) * static_cast<size_t>(out_w);

        std::vector<VaeTileSpan> yt = make_tile_spans(lat_h, tile_latent, overlap_latent, circ_y);
        std::vector<VaeTileSpan> xt = make_tile_spans(lat_w, tile_latent, overlap_latent, circ_x);
        const bool multi_tile = (yt.size() * xt.size()) > 1u;
        const bool any_circ = circ_x || circ_y;
        const bool do_sync_gn = multi_tile && (sync_groupnorm != 0);

        int32_t max_th = 1, max_tw = 1;
        for (const VaeTileSpan& s : yt) if (s.len > max_th) max_th = s.len;
        for (const VaeTileSpan& s : xt) if (s.len > max_tw) max_tw = s.len;
        int32_t sh = 1, sw = 1, ph = 0, pw = 0;
        if (do_sync_gn) {
            sh = (lat_h + 47) / 48; if (sh < 1) sh = 1;
            sw = (lat_w + 47) / 48; if (sw < 1) sw = 1;
            ph = (lat_h + sh - 1) / sh;
            pw = (lat_w + sw - 1) / sw;
            if (ph > max_th) max_th = ph;
            if (pw > max_tw) max_tw = pw;
        }
        if (!vae->ensure_scratch(max_th, max_tw)) return -3;

        std::vector<uint16_t> h_tile_stage;
        auto upload_sub = [&](int32_t y0, int32_t x0, int32_t sy, int32_t sx,
                              int32_t th, int32_t tw, bool wy_wrap, bool wx_wrap) -> cudaError_t {
            if (vae->is_flux1_16ch) {
                /* Wave FD-W7a1: strictly BF16 latent [z_ch, lh, lw] -> tile-local d_z_tile. */
                const int64_t tot = static_cast<int64_t>(vae->z_channels) * th * tw;
                if (is_device_ptr != 0) {
                    vae_extract_latent_ch_kernel<<<static_cast<uint32_t>((tot + 255LL) / 256LL), 256, 0, stream>>>(
                        static_cast<const __nv_bfloat16*>(latent_bf16), vae->d_z_tile, vae->z_channels, lat_h, lat_w,
                        y0, x0, sy, sx, th, tw, wy_wrap ? 1 : 0, wx_wrap ? 1 : 0);
                    return cudaGetLastError();
                }
                const uint16_t* hs = static_cast<const uint16_t*>(latent_bf16);
                const size_t plane = static_cast<size_t>(lat_h) * static_cast<size_t>(lat_w);
                const size_t tplane = static_cast<size_t>(th) * static_cast<size_t>(tw);
                h_tile_stage.resize(static_cast<size_t>(vae->z_channels) * tplane);
                for (int32_t c = 0; c < vae->z_channels; ++c) {
                    const uint16_t* sc = hs + static_cast<size_t>(c) * plane;
                    uint16_t* dc = h_tile_stage.data() + static_cast<size_t>(c) * tplane;
                    for (int32_t ty = 0; ty < th; ++ty) {
                        int32_t gy = y0 + ty * sy;
                        if (wy_wrap) gy = pos_mod_i32(gy, lat_h);
                        const uint16_t* sr = sc + static_cast<size_t>(gy) * static_cast<size_t>(lat_w);
                        uint16_t* dr = dc + static_cast<size_t>(ty) * static_cast<size_t>(tw);
                        if (sx == 1 && !wx_wrap) {
                            memcpy(dr, sr + static_cast<size_t>(x0), static_cast<size_t>(tw) * 2u);
                        } else {
                            for (int32_t tx = 0; tx < tw; ++tx) {
                                int32_t gx = x0 + tx * sx;
                                if (wx_wrap) gx = pos_mod_i32(gx, lat_w);
                                dr[tx] = sr[gx];
                            }
                        }
                    }
                }
                cudaError_t ce = cudaMemcpyAsync(vae->d_z_tile, h_tile_stage.data(),
                                                 h_tile_stage.size() * 2u, cudaMemcpyHostToDevice, stream);
                if (ce != cudaSuccess) return ce;
                return cudaStreamSynchronize(stream);
            }
            if (is_device_ptr != 0) {
                const int64_t tot = static_cast<int64_t>(128) * th * tw;
                if (wy_wrap || wx_wrap) {
                    vae_extract_latent_wrap_kernel<<<static_cast<uint32_t>((tot + 255LL) / 256LL), 256, 0, stream>>>(
                        static_cast<const __nv_bfloat16*>(latent_bf16), vae->d_z_tile,
                        lat_h, lat_w, y0, x0, sy, sx, th, tw, wy_wrap ? 1 : 0, wx_wrap ? 1 : 0);
                } else {
                    vae_extract_latent_kernel<<<static_cast<uint32_t>((tot + 255LL) / 256LL), 256, 0, stream>>>(
                        static_cast<const __nv_bfloat16*>(latent_bf16), vae->d_z_tile,
                        lat_h, lat_w, y0, x0, sy, sx, th, tw);
                }
                return cudaGetLastError();
            }
            const uint16_t* hs = static_cast<const uint16_t*>(latent_bf16);
            const size_t plane = static_cast<size_t>(lat_h) * static_cast<size_t>(lat_w);
            const size_t tplane = static_cast<size_t>(th) * static_cast<size_t>(tw);
            h_tile_stage.resize(static_cast<size_t>(128) * tplane);
            for (int32_t c = 0; c < 128; ++c) {
                const uint16_t* sc = hs + static_cast<size_t>(c) * plane;
                uint16_t* dc = h_tile_stage.data() + static_cast<size_t>(c) * tplane;
                for (int32_t ty = 0; ty < th; ++ty) {
                    int32_t gy = y0 + ty * sy;
                    if (wy_wrap) gy = pos_mod_i32(gy, lat_h);
                    const uint16_t* sr = sc + static_cast<size_t>(gy) * static_cast<size_t>(lat_w);
                    uint16_t* dr = dc + static_cast<size_t>(ty) * static_cast<size_t>(tw);
                    if (sx == 1 && !wx_wrap) {
                        memcpy(dr, sr + static_cast<size_t>(x0), static_cast<size_t>(tw) * 2u);
                    } else if (sx == 1 && wx_wrap) {
                        int32_t gx0 = pos_mod_i32(x0, lat_w);
                        int32_t rem = tw;
                        int32_t dx = 0;
                        while (rem > 0) {
                            int32_t chunk = (lat_w - gx0 < rem) ? (lat_w - gx0) : rem;
                            memcpy(dr + static_cast<size_t>(dx), sr + static_cast<size_t>(gx0),
                                   static_cast<size_t>(chunk) * 2u);
                            dx += chunk;
                            rem -= chunk;
                            gx0 = 0;
                        }
                    } else {
                        for (int32_t tx = 0; tx < tw; ++tx) {
                            int32_t gx = x0 + tx * sx;
                            if (wx_wrap) gx = pos_mod_i32(gx, lat_w);
                            dr[tx] = sr[gx];
                        }
                    }
                }
            }
            cudaError_t ce = cudaMemcpyAsync(vae->d_z_tile, h_tile_stage.data(),
                                             h_tile_stage.size() * 2u, cudaMemcpyHostToDevice, stream);
            if (ce != cudaSuccess) return ce;
            return cudaStreamSynchronize(stream);
        };

        /* 1. Optional strided proxy pass for global GroupNorm stats (--vae-sync-gn 1) */
        int32_t gn_mode = 0;
        if (do_sync_gn) {
            cudaError_t e = upload_sub(0, 0, sh, sw, ph, pw, false, false);
            if (e != cudaSuccess) return -10;
            e = vae->decode_tile(ph, pw, /*gn_mode=*/1, gn_blend_alpha, /*need_rgb=*/false, stream);
            if (e != cudaSuccess) return -11;
            gn_mode = 2;
        }

        size_t peak_strip_bytes = 0u;
        if (!multi_tile && !any_circ) {
            /* Single-tile fast path (0 extra host blend allocation). */
            cudaError_t e = upload_sub(0, 0, 1, 1, lat_h, lat_w, false, false);
            if (e != cudaSuccess) return -12;
            if (mode == VaeDecodeOutMode::kRgb8) {
                uint8_t* d_rgb8 = reinterpret_cast<uint8_t*>(vae->d_rgb_tile);
                e = vae->decode_tile(lat_h, lat_w, 0, 0.0f, true, stream, d_rgb8, nullptr, true);
                if (e != cudaSuccess) return -13;
                e = cudaMemcpyAsync(out_rgb8_host, d_rgb8, full_pix * 3u, cudaMemcpyDeviceToHost, stream);
                if (e != cudaSuccess) return -14;
                e = cudaStreamSynchronize(stream);
                if (e != cudaSuccess) return -14;
            } else if (mode == VaeDecodeOutMode::kRgb16) {
                e = vae->decode_tile(lat_h, lat_w, 0, 0.0f, true, stream, nullptr, nullptr, clamp_rgb);
                if (e != cudaSuccess) return -13;
                /* Convert disjointly into idle d_buf_b (cap_pix*256 B >> cap_pix*6 B, +0 B VRAM!). */
                uint16_t* d_rgb16 = reinterpret_cast<uint16_t*>(vae->d_buf_b);
                const int64_t n3 = static_cast<int64_t>(full_pix) * 3LL;
                vae_f32_to_f16_kernel<<<static_cast<uint32_t>((n3 + 255LL) / 256LL), 256, 0, stream>>>(
                    vae->d_rgb_tile, d_rgb16, n3);
                e = cudaGetLastError();
                if (e != cudaSuccess) return -13;
                e = cudaMemcpyAsync(out_rgb16_host, d_rgb16, full_pix * 3u * 2u, cudaMemcpyDeviceToHost, stream);
                if (e != cudaSuccess) return -14;
                e = cudaStreamSynchronize(stream);
                if (e != cudaSuccess) return -14;
            } else {
                if (!vae->ensure_host_helpers(full_pix)) return -23;
                e = vae->decode_tile(lat_h, lat_w, 0, 0.0f, true, stream, nullptr, nullptr, clamp_rgb);
                if (e != cudaSuccess) return -13;
                e = cudaMemcpyAsync(vae->h_pin_rgb[0], vae->d_rgb_tile, full_pix * 3u * sizeof(float),
                                    cudaMemcpyDeviceToHost, stream);
                if (e != cudaSuccess) return -14;
                e = cudaStreamSynchronize(stream);
                if (e != cudaSuccess) return -14;
                peak_strip_bytes = full_pix * 3u * sizeof(float);
                emit_rows(0, out_h, out_w, vae->h_pin_rgb[0], emit_user);
            }
        } else {
            /* Tile-row execution order: for circular_y with >=2 rows, execute all wrapping rows
             * [first_wrap .. ny-1] first so streaming retires [0, out_h) in strict ascending order
             * (even when overlap_latent >= tile_latent/2 causes multiple wrapping rows) while
             * staying 0-ULP bit-exact with full-canvas circular Hann decode! */
            const size_t ny = yt.size();
            const size_t nx = xt.size();
            size_t first_wrap = ny;
            if (circ_y && ny >= 2u) {
                for (size_t i = 0; i < ny; ++i) {
                    if (yt[i].start + yt[i].len > lat_h) { first_wrap = i; break; }
                }
            }
            const size_t n_wrap = ny - first_wrap;
            std::vector<size_t> row_order;
            row_order.reserve(ny);
            for (size_t i = first_wrap; i < ny; ++i) row_order.push_back(i);
            for (size_t i = 0; i < first_wrap; ++i) row_order.push_back(i);

            const bool is_stream = (mode == VaeDecodeOutMode::kStripStream);
            const int32_t max_pth = max_th * kScale;
            const bool use_tail = is_stream && circ_y && (n_wrap > 0u) && (first_wrap > 0u);
            const int32_t tail_y0 = use_tail ? (yt[first_wrap].start * kScale) : out_h;
            const int32_t tail_h  = use_tail ? (out_h - tail_y0) : 0;
            const int32_t band_h  = is_stream
                ? ((circ_y && ny == 1u) ? out_h : ((max_pth < out_h) ? max_pth : out_h))
                : out_h;

            const size_t band_pix = static_cast<size_t>(band_h) * static_cast<size_t>(out_w);
            const size_t tail_pix = static_cast<size_t>(tail_h) * static_cast<size_t>(out_w);
            if (band_pix > SIZE_MAX / (3u * sizeof(float))) return -23;
            std::unique_ptr<float, decltype(&std::free)> band_acc(
                static_cast<float*>(std::calloc(band_pix * 3u, sizeof(float))), &std::free);
            std::unique_ptr<float, decltype(&std::free)> band_wsum(
                static_cast<float*>(std::calloc(band_pix, sizeof(float))), &std::free);
            if (!band_acc || !band_wsum) return -23;

            std::unique_ptr<float, decltype(&std::free)> tail_acc(nullptr, &std::free);
            std::unique_ptr<float, decltype(&std::free)> tail_wsum(nullptr, &std::free);
            if (use_tail && tail_pix > 0u) {
                tail_acc.reset(static_cast<float*>(std::calloc(tail_pix * 3u, sizeof(float))));
                tail_wsum.reset(static_cast<float*>(std::calloc(tail_pix, sizeof(float))));
                if (!tail_acc || !tail_wsum) return -23;
            }
            peak_strip_bytes = (band_pix + tail_pix) * 4u * sizeof(float);

            size_t max_tile_pix = 0u;
            for (const VaeTileSpan& sy : yt) {
                for (const VaeTileSpan& sx : xt) {
                    size_t tp = static_cast<size_t>(sy.len) * kScale * static_cast<size_t>(sx.len) * kScale;
                    if (tp > max_tile_pix) max_tile_pix = tp;
                }
            }
            if (!vae->ensure_host_helpers(max_tile_pix)) return -23;

            struct BlendJob {
                int32_t slot;
                int32_t py0, px0, pth, ptw;
                std::vector<float> wy, wx;
                cudaEvent_t d2h_ev;
                int32_t retire_end;
                bool emit_tail;
            };
            std::deque<BlendJob> jobs;
            std::mutex mtx;
            std::condition_variable cv;
            bool slot_busy[2] = {false, false};
            bool stop = false;
            std::atomic<bool> blend_err{false};
            int32_t emitted_y = 0;

            auto norm_rows_inplace = [&](float* acc_p, const float* w_p, int32_t nrows) {
                const size_t np = static_cast<size_t>(nrows) * static_cast<size_t>(out_w);
                for (size_t p = 0; p < np; ++p) {
                    const float wv = w_p[p];
                    const float iw = 1.0f / ((wv > 1e-6f) ? wv : 1e-6f);
                    const size_t p3 = p * 3u;
                    acc_p[p3 + 0u] *= iw;
                    acc_p[p3 + 1u] *= iw;
                    acc_p[p3 + 2u] *= iw;
                }
            };

            std::thread blender([&]() {
                for (;;) {
                    BlendJob j;
                    {
                        std::unique_lock<std::mutex> lk(mtx);
                        cv.wait(lk, [&] { return stop || !jobs.empty(); });
                        if (stop && jobs.empty()) break;
                        j = std::move(jobs.front());
                        jobs.pop_front();
                    }
                    cudaError_t se = cudaEventSynchronize(j.d2h_ev);
                    if (se != cudaSuccess || blend_err.load()) {
                        blend_err.store(true);
                    } else {
                        try {
                            const float* src = vae->h_pin_rgb[j.slot];
                            const size_t ow_sz = static_cast<size_t>(out_w);
                            const size_t ptw_sz = static_cast<size_t>(j.ptw);
                            for (int32_t dy = 0; dy < j.pth; ++dy) {
                                const float rwy = j.wy[static_cast<size_t>(dy)];
                                const float* sr = src + static_cast<size_t>(dy) * ptw_sz * 3u;
                                int32_t gy = j.py0 + dy;
                                if (circ_y) gy = pos_mod_i32(gy, out_h);
                                float* ar = nullptr;
                                float* wr = nullptr;
                                if (use_tail && gy >= tail_y0) {
                                    const size_t row_off = static_cast<size_t>(gy - tail_y0) * ow_sz;
                                    ar = tail_acc.get() + row_off * 3u;
                                    wr = tail_wsum.get() + row_off;
                                } else {
                                    const int32_t ry = is_stream ? (gy % band_h) : gy;
                                    const size_t row_off = static_cast<size_t>(ry) * ow_sz;
                                    ar = band_acc.get() + row_off * 3u;
                                    wr = band_wsum.get() + row_off;
                                }
                                if (!circ_x) {
                                    float* ad = ar + static_cast<size_t>(j.px0) * 3u;
                                    float* wd = wr + static_cast<size_t>(j.px0);
                                    for (int32_t dx = 0; dx < j.ptw; ++dx) {
                                        const float w = rwy * j.wx[static_cast<size_t>(dx)];
                                        const size_t d3 = static_cast<size_t>(dx) * 3u;
                                        ad[d3 + 0u] += sr[d3 + 0u] * w;
                                        ad[d3 + 1u] += sr[d3 + 1u] * w;
                                        ad[d3 + 2u] += sr[d3 + 2u] * w;
                                        wd[dx] += w;
                                    }
                                } else {
                                    int32_t gx = pos_mod_i32(j.px0, out_w);
                                    for (int32_t dx = 0; dx < j.ptw; ++dx) {
                                        const float w = rwy * j.wx[static_cast<size_t>(dx)];
                                        const size_t s3 = static_cast<size_t>(dx) * 3u;
                                        const size_t g3 = static_cast<size_t>(gx) * 3u;
                                        ar[g3 + 0u] += sr[s3 + 0u] * w;
                                        ar[g3 + 1u] += sr[s3 + 1u] * w;
                                        ar[g3 + 2u] += sr[s3 + 2u] * w;
                                        wr[gx] += w;
                                        if (++gx == out_w) gx = 0;
                                    }
                                }
                            }
                            if (is_stream && j.retire_end > emitted_y) {
                                while (emitted_y < j.retire_end) {
                                    const int32_t r0 = emitted_y % band_h;
                                    const int32_t rem = j.retire_end - emitted_y;
                                    const int32_t cnt = (rem < band_h - r0) ? rem : (band_h - r0);
                                    const size_t off = static_cast<size_t>(r0) * ow_sz;
                                    float* ap = band_acc.get() + off * 3u;
                                    float* wp = band_wsum.get() + off;
                                    norm_rows_inplace(ap, wp, cnt);
                                    emit_rows(emitted_y, cnt, out_w, ap, emit_user);
                                    const size_t cp = static_cast<size_t>(cnt) * ow_sz;
                                    memset(ap, 0, cp * 3u * sizeof(float));
                                    memset(wp, 0, cp * sizeof(float));
                                    emitted_y += cnt;
                                }
                            }
                            if (is_stream && j.emit_tail && tail_h > 0) {
                                norm_rows_inplace(tail_acc.get(), tail_wsum.get(), tail_h);
                                emit_rows(tail_y0, tail_h, out_w, tail_acc.get(), emit_user);
                                emitted_y = out_h;
                            }
                        } catch (...) {
                            blend_err.store(true);
                        }
                    }
                    {
                        std::lock_guard<std::mutex> lk(mtx);
                        slot_busy[j.slot] = false;
                    }
                    cv.notify_all();
                }
            });

            struct Guard {
                bool* s; std::condition_variable* c; std::thread* t; cudaStream_t* ds; std::mutex* m;
                void finish() {
                    if (t && t->joinable()) {
                        { std::lock_guard<std::mutex> lk(*m); *s = true; }
                        c->notify_all();
                        t->join();
                    }
                    if (ds && *ds) (void)cudaStreamSynchronize(*ds);
                }
                ~Guard() { finish(); }
            } guard{&stop, &cv, &blender, &vae->d2h_stream, &mtx};

            cudaEvent_t prev_d2h_ev = nullptr;
            bool has_prev_d2h = false;
            size_t tile_idx = 0u;
            for (size_t oi = 0; oi < ny; ++oi) {
                const size_t yi = row_order[oi];
                const VaeTileSpan& sy = yt[yi];
                const int32_t py0 = sy.start * kScale;
                const int32_t pth = sy.len * kScale;
                std::vector<float> wy = make_1d_hann_ramp(pth, sy.fade_l * kScale, sy.fade_r * kScale);

                int32_t row_retire = -1;
                bool row_emit_tail = false;
                if (is_stream) {
                    if (!use_tail) {
                        row_retire = (oi + 1u < ny) ? (yt[row_order[oi + 1u]].start * kScale) : out_h;
                    } else if (oi >= n_wrap) {
                        if (oi + 1u < ny) {
                            const int32_t nxt = yt[row_order[oi + 1u]].start * kScale;
                            row_retire = (nxt < tail_y0) ? nxt : tail_y0;
                        } else {
                            row_retire = tail_y0;
                            row_emit_tail = true;
                        }
                    }
                }

                for (size_t xi = 0; xi < nx; ++xi) {
                    const VaeTileSpan& sx = xt[xi];
                    const int32_t px0 = sx.start * kScale;
                    const int32_t ptw = sx.len * kScale;
                    std::vector<float> wx = make_1d_hann_ramp(ptw, sx.fade_l * kScale, sx.fade_r * kScale);

                    const int32_t slot = static_cast<int32_t>(tile_idx & 1u);
                    {
                        std::unique_lock<std::mutex> lk(mtx);
                        cv.wait(lk, [&] { return !slot_busy[slot] || stop || blend_err.load(); });
                    }
                    if (blend_err.load()) return -22;

                    cudaError_t e = upload_sub(sy.start, sx.start, 1, 1, sy.len, sx.len, circ_y, circ_x);
                    if (e != cudaSuccess) return -20;
                    e = vae->decode_tile(sy.len, sx.len, gn_mode, gn_blend_alpha, true, stream, nullptr,
                                         has_prev_d2h ? prev_d2h_ev : nullptr, clamp_rgb);
                    if (e != cudaSuccess) return -21;

                    const size_t tnp = static_cast<size_t>(pth) * static_cast<size_t>(ptw);
                    e = cudaEventRecord(vae->ev_tile_ready, stream);
                    if (e != cudaSuccess) return -22;
                    e = cudaStreamWaitEvent(vae->d2h_stream, vae->ev_tile_ready, 0);
                    if (e != cudaSuccess) return -22;
                    e = cudaMemcpyAsync(vae->h_pin_rgb[slot], vae->d_rgb_tile, tnp * 3u * sizeof(float),
                                        cudaMemcpyDeviceToHost, vae->d2h_stream);
                    if (e != cudaSuccess) return -22;
                    e = cudaEventRecord(vae->ev_d2h_done[slot], vae->d2h_stream);
                    if (e != cudaSuccess) return -22;

                    const bool last_x = (xi + 1u == nx);
                    {
                        std::lock_guard<std::mutex> lk(mtx);
                        slot_busy[slot] = true;
                        jobs.push_back(BlendJob{
                            slot, py0, px0, pth, ptw, wy, std::move(wx), vae->ev_d2h_done[slot],
                            last_x ? row_retire : -1, last_x && row_emit_tail});
                    }
                    cv.notify_all();
                    prev_d2h_ev = vae->ev_d2h_done[slot];
                    has_prev_d2h = true;
                    ++tile_idx;
                }
            }
            guard.finish();
            if (blend_err.load()) return -22;

            if (!is_stream) {
                auto convert_range = [&](size_t ps, size_t pe) {
                    const float* ap = band_acc.get();
                    const float* wp = band_wsum.get();
                    if (mode == VaeDecodeOutMode::kRgb8) {
                        for (size_t p = ps; p < pe; ++p) {
                            const float iw = 1.0f / ((wp[p] > 1e-6f) ? wp[p] : 1e-6f);
                            const size_t p3 = p * 3u;
                            out_rgb8_host[p3 + 0u] = vae_f_to_u8(ap[p3 + 0u] * iw);
                            out_rgb8_host[p3 + 1u] = vae_f_to_u8(ap[p3 + 1u] * iw);
                            out_rgb8_host[p3 + 2u] = vae_f_to_u8(ap[p3 + 2u] * iw);
                        }
                    } else {
                        for (size_t p = ps; p < pe; ++p) {
                            const float iw = 1.0f / ((wp[p] > 1e-6f) ? wp[p] : 1e-6f);
                            const size_t p3 = p * 3u;
                            out_rgb16_host[p3 + 0u] = f32_to_f16_rn(ap[p3 + 0u] * iw);
                            out_rgb16_host[p3 + 1u] = f32_to_f16_rn(ap[p3 + 1u] * iw);
                            out_rgb16_host[p3 + 2u] = f32_to_f16_rn(ap[p3 + 2u] * iw);
                        }
                    }
                };
                if (full_pix >= (1u << 20)) {
                    unsigned n_threads = std::min(4u, std::max(1u, std::thread::hardware_concurrency()));
                    std::vector<std::thread> ths;
                    const size_t chunk = (full_pix + n_threads - 1u) / n_threads;
                    for (unsigned t = 0; t < n_threads; ++t) {
                        const size_t ps = static_cast<size_t>(t) * chunk;
                        if (ps >= full_pix) break;
                        const size_t pe = (ps + chunk < full_pix) ? (ps + chunk) : full_pix;
                        ths.emplace_back(convert_range, ps, pe);
                    }
                    for (auto& th : ths) th.join();
                } else {
                    convert_range(0u, full_pix);
                }
            }
        }

        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        vae->stats.decode_ms = ms;
        vae->stats.weights_vram_bytes = vae->weights_bytes;
        vae->stats.scratch_vram_bytes = vae->scratch_bytes;
        vae->stats.tiles_x = static_cast<int32_t>(xt.size());
        vae->stats.tiles_y = static_cast<int32_t>(yt.size());
        vae->stats.tile_latent = tile_latent;
        vae->stats.overlap_latent = overlap_latent;
        vae->stats.sync_groupnorm = do_sync_gn ? 1 : 0;
        vae->ext_stats.decode_ms = ms;
        vae->ext_stats.peak_strip_host_bytes = peak_strip_bytes;
        vae->ext_stats.tiles_x = static_cast<int32_t>(xt.size());
        vae->ext_stats.tiles_y = static_cast<int32_t>(yt.size());
        vae->ext_stats.circular_x = circ_x ? 1 : 0;
        vae->ext_stats.circular_y = circ_y ? 1 : 0;
        return 0;
    } catch (...) {
        (void)cudaStreamSynchronize(stream);
        return -99;
    }
}

template <typename PixT>
static int32_t encode_hann_core(
    FditFlux2Vae* vae,
    const PixT* rgb_in,
    int32_t is_device_in,
    int32_t img_h,
    int32_t img_w,
    int32_t tile_latent,
    int32_t overlap_latent,
    int32_t sync_groupnorm,
    float gn_blend_alpha,
    bool circ_x,
    bool circ_y,
    void* out_latent_bf16,
    int32_t is_device_out,
    cudaStream_t stream)
{
    if (!vae || !rgb_in || !out_latent_bf16) return -1;
    /* Wave FD-W7a1: 16-ch FLUX.1 latents are [., H/8, W/8] -> accept any multiple of 8; FLUX.2 keeps 16. */
    const int32_t dim_mask = vae->is_flux1_16ch ? 7 : 15;
    if (img_h <= 0 || img_w <= 0 || (img_h & dim_mask) != 0 || (img_w & dim_mask) != 0) return -1;
    if (img_h > 16384 || img_w > 16384) return -1;
    if (!isfinite(gn_blend_alpha)) return -1;
    if (gn_blend_alpha < 0.0f) gn_blend_alpha = 0.0f;
    if (gn_blend_alpha > 1.0f) gn_blend_alpha = 1.0f;

    if (tile_latent <= 0) tile_latent = 64;
    if (tile_latent < 8) tile_latent = 8;
    if (tile_latent > 256) tile_latent = 256;
    if (overlap_latent < 0) overlap_latent = 12;
    if (overlap_latent >= tile_latent) overlap_latent = tile_latent - 1;

    try {
        int32_t lrc = vae->ensure_encoder_loaded();
        if (lrc != 0) return lrc;

        auto t0 = std::chrono::steady_clock::now();
        /* Wave FD-W7a1: FLUX.1 16-ch latent is [16, H/8, W/8] (spatial scale 8x); FLUX.2 keeps
         * the packed [128, H/16, W/16] 16x scale. */
        const int32_t kScale = vae->is_flux1_16ch ? 8 : 16;
        const int32_t lat_h = img_h / kScale;
        const int32_t lat_w = img_w / kScale;

        std::vector<VaeTileSpan> yt = make_tile_spans(lat_h, tile_latent, overlap_latent, circ_y);
        std::vector<VaeTileSpan> xt = make_tile_spans(lat_w, tile_latent, overlap_latent, circ_x);
        const bool multi_tile = (yt.size() * xt.size()) > 1u;
        const bool any_circ = circ_x || circ_y;
        const bool do_sync_gn = multi_tile && (sync_groupnorm != 0);

        int32_t max_th = 1, max_tw = 1;
        for (const VaeTileSpan& s : yt) if (s.len > max_th) max_th = s.len;
        for (const VaeTileSpan& s : xt) if (s.len > max_tw) max_tw = s.len;
        int32_t sh = 1, sw = 1, ph = 0, pw = 0;
        if (do_sync_gn) {
            sh = (lat_h + 47) / 48; if (sh < 1) sh = 1;
            sw = (lat_w + 47) / 48; if (sw < 1) sw = 1;
            ph = (lat_h + sh - 1) / sh;
            pw = (lat_w + sw - 1) / sw;
            if (ph > max_th) max_th = ph;
            if (pw > max_tw) max_tw = pw;
        }
        if (!vae->ensure_scratch(max_th, max_tw)) return -3;

        std::vector<PixT> h_rgb_stage;
        auto upload_rgb = [&](int32_t py0, int32_t px0, int32_t sy, int32_t sx,
                              int32_t pth, int32_t ptw, bool wy_wrap, bool wx_wrap) -> cudaError_t {
            const int64_t npix = static_cast<int64_t>(pth) * ptw;
            const uint32_t grid = static_cast<uint32_t>((npix + 255LL) / 256LL);
            if (is_device_in != 0) {
                if constexpr (sizeof(PixT) == 4) {
                    vae_rgb_f32_to_nhwc8_bf16_kernel<<<grid, 256, 0, stream>>>(
                        reinterpret_cast<const float*>(rgb_in), vae->d_buf_b,
                        img_h, img_w, py0, px0, sy, sx, pth, ptw, wy_wrap ? 1 : 0, wx_wrap ? 1 : 0);
                } else {
                    vae_rgb_u8_to_nhwc8_bf16_kernel<<<grid, 256, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(rgb_in), vae->d_buf_b,
                        img_h, img_w, py0, px0, sy, sx, pth, ptw, wy_wrap ? 1 : 0, wx_wrap ? 1 : 0);
                }
                return cudaGetLastError();
            }
            const size_t t_elems = static_cast<size_t>(npix) * 3u;
            h_rgb_stage.resize(t_elems);
            const size_t iw_sz = static_cast<size_t>(img_w);
            for (int32_t ty = 0; ty < pth; ++ty) {
                int32_t gy = py0 + ty * sy;
                if (wy_wrap) gy = pos_mod_i32(gy, img_h);
                else if (gy < 0) gy = 0;
                else if (gy >= img_h) gy = img_h - 1;
                const PixT* sr = rgb_in + static_cast<size_t>(gy) * iw_sz * 3u;
                PixT* dr = h_rgb_stage.data() + static_cast<size_t>(ty) * static_cast<size_t>(ptw) * 3u;
                if (sx == 1 && !wx_wrap && px0 >= 0 && px0 + ptw <= img_w) {
                    memcpy(dr, sr + static_cast<size_t>(px0) * 3u, static_cast<size_t>(ptw) * 3u * sizeof(PixT));
                } else if (sx == 1 && wx_wrap) {
                    int32_t gx0 = pos_mod_i32(px0, img_w);
                    int32_t rem = ptw, dx = 0;
                    while (rem > 0) {
                        int32_t chunk = (img_w - gx0 < rem) ? (img_w - gx0) : rem;
                        memcpy(dr + static_cast<size_t>(dx) * 3u, sr + static_cast<size_t>(gx0) * 3u,
                               static_cast<size_t>(chunk) * 3u * sizeof(PixT));
                        dx += chunk; rem -= chunk; gx0 = 0;
                    }
                } else {
                    for (int32_t tx = 0; tx < ptw; ++tx) {
                        int32_t gx = px0 + tx * sx;
                        if (wx_wrap) gx = pos_mod_i32(gx, img_w);
                        else if (gx < 0) gx = 0;
                        else if (gx >= img_w) gx = img_w - 1;
                        const size_t s3 = static_cast<size_t>(gx) * 3u;
                        const size_t d3 = static_cast<size_t>(tx) * 3u;
                        dr[d3 + 0u] = sr[s3 + 0u];
                        dr[d3 + 1u] = sr[s3 + 1u];
                        dr[d3 + 2u] = sr[s3 + 2u];
                    }
                }
            }
            /* Stage directly into idle d_rgb_tile (cap_pix*12 B >= t_elems*sizeof(PixT), +0 B VRAM!). */
            cudaError_t ce = cudaMemcpyAsync(vae->d_rgb_tile, h_rgb_stage.data(),
                                             t_elems * sizeof(PixT), cudaMemcpyHostToDevice, stream);
            if (ce != cudaSuccess) return ce;
            if constexpr (sizeof(PixT) == 4) {
                vae_rgb_f32_to_nhwc8_bf16_kernel<<<grid, 256, 0, stream>>>(
                    vae->d_rgb_tile, vae->d_buf_b, pth, ptw, 0, 0, 1, 1, pth, ptw, 0, 0);
            } else {
                vae_rgb_u8_to_nhwc8_bf16_kernel<<<grid, 256, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(vae->d_rgb_tile), vae->d_buf_b,
                    pth, ptw, 0, 0, 1, 1, pth, ptw, 0, 0);
            }
            ce = cudaGetLastError();
            if (ce != cudaSuccess) return ce;
            return cudaStreamSynchronize(stream);
        };

        int32_t gn_mode = 0;
        if (do_sync_gn) {
            cudaError_t e = upload_rgb(0, 0, sh, sw, ph * kScale, pw * kScale, false, false);
            if (e != cudaSuccess) return -10;
            e = vae->encode_tile(ph, pw, /*gn_mode=*/1, gn_blend_alpha, /*need_lat=*/false, nullptr, nullptr, stream);
            if (e != cudaSuccess) return -11;
            gn_mode = 2;
        }

        const size_t lat_plane = static_cast<size_t>(lat_h) * static_cast<size_t>(lat_w);
        const size_t lat_total = static_cast<size_t>(vae->z_channels) * lat_plane;
        if (!multi_tile && !any_circ) {
            cudaError_t e = upload_rgb(0, 0, 1, 1, img_h, img_w, false, false);
            if (e != cudaSuccess) return -12;
            /* Wave FD-W7a1: strictly BF16 latent for BOTH models; FLUX.1 differs only in
             * z_channels=16 / kScale=8 (lat_total already accounts for z_channels). */
            if (is_device_out != 0) {
                e = vae->encode_tile(lat_h, lat_w, 0, 0.0f, true, nullptr,
                                     static_cast<__nv_bfloat16*>(out_latent_bf16), stream);
                if (e != cudaSuccess) return -13;
            } else {
                e = vae->encode_tile(lat_h, lat_w, 0, 0.0f, true, nullptr, vae->d_z_tile, stream);
                if (e != cudaSuccess) return -13;
                e = cudaMemcpyAsync(out_latent_bf16, vae->d_z_tile, lat_total * 2u,
                                    cudaMemcpyDeviceToHost, stream);
                if (e != cudaSuccess) return -14;
                e = cudaStreamSynchronize(stream);
                if (e != cudaSuccess) return -14;
            }
        } else {
            std::unique_ptr<float, decltype(&std::free)> acc(
                static_cast<float*>(std::calloc(lat_total, sizeof(float))), &std::free);
            std::unique_ptr<float, decltype(&std::free)> wsum(
                static_cast<float*>(std::calloc(lat_plane, sizeof(float))), &std::free);
            if (!acc || !wsum) return -23;
            std::vector<float> h_z_tile;

            for (size_t yi = 0; yi < yt.size(); ++yi) {
                const VaeTileSpan& sy = yt[yi];
                std::vector<float> wy = make_1d_hann_ramp(sy.len, sy.fade_l, sy.fade_r);
                for (size_t xi = 0; xi < xt.size(); ++xi) {
                    const VaeTileSpan& sx = xt[xi];
                    std::vector<float> wx = make_1d_hann_ramp(sx.len, sx.fade_l, sx.fade_r);
                    cudaError_t e = upload_rgb(sy.start * kScale, sx.start * kScale, 1, 1,
                                               sy.len * kScale, sx.len * kScale, circ_y, circ_x);
                    if (e != cudaSuccess) return -20;
                    /* Write FP32 latent [128, th, tw] directly into idle d_rgb_tile (6x larger!). */
                    e = vae->encode_tile(sy.len, sx.len, gn_mode, gn_blend_alpha, true,
                                         vae->d_rgb_tile, nullptr, stream);
                    if (e != cudaSuccess) return -21;
                    const size_t tplane = static_cast<size_t>(sy.len) * static_cast<size_t>(sx.len);
                    const size_t tz = static_cast<size_t>(vae->z_channels) * tplane;
                    h_z_tile.resize(tz);
                    e = cudaMemcpyAsync(h_z_tile.data(), vae->d_rgb_tile, tz * sizeof(float),
                                        cudaMemcpyDeviceToHost, stream);
                    if (e != cudaSuccess) return -22;
                    e = cudaStreamSynchronize(stream);
                    if (e != cudaSuccess) return -22;

                    for (int32_t dy = 0; dy < sy.len; ++dy) {
                        const int32_t gy = circ_y ? pos_mod_i32(sy.start + dy, lat_h) : (sy.start + dy);
                        const float rwy = wy[static_cast<size_t>(dy)];
                        float* wr = wsum.get() + static_cast<size_t>(gy) * static_cast<size_t>(lat_w);
                        for (int32_t dx = 0; dx < sx.len; ++dx) {
                            const int32_t gx = circ_x ? pos_mod_i32(sx.start + dx, lat_w) : (sx.start + dx);
                            wr[gx] += rwy * wx[static_cast<size_t>(dx)];
                        }
                    }
                    for (int32_t c = 0; c < vae->z_channels; ++c) {
                        const float* sc = h_z_tile.data() + static_cast<size_t>(c) * tplane;
                        float* dc = acc.get() + static_cast<size_t>(c) * lat_plane;
                        for (int32_t dy = 0; dy < sy.len; ++dy) {
                            const int32_t gy = circ_y ? pos_mod_i32(sy.start + dy, lat_h) : (sy.start + dy);
                            const float rwy = wy[static_cast<size_t>(dy)];
                            const float* sr = sc + static_cast<size_t>(dy) * static_cast<size_t>(sx.len);
                            float* dr = dc + static_cast<size_t>(gy) * static_cast<size_t>(lat_w);
                            for (int32_t dx = 0; dx < sx.len; ++dx) {
                                const int32_t gx = circ_x ? pos_mod_i32(sx.start + dx, lat_w) : (sx.start + dx);
                                dr[gx] += sr[dx] * (rwy * wx[static_cast<size_t>(dx)]);
                            }
                        }
                    }
                }
            }

            /* Wave FD-W7a1: strictly BF16 latent output for BOTH models (z_channels-aware). */
            std::vector<uint16_t> h_out_tmp;
            uint16_t* dst_u16 = (is_device_out == 0) ? static_cast<uint16_t*>(out_latent_bf16) : nullptr;
            if (is_device_out != 0) {
                h_out_tmp.resize(lat_total);
                dst_u16 = h_out_tmp.data();
            }
            const float* wp = wsum.get();
            const float* ap = acc.get();
            for (int32_t c = 0; c < vae->z_channels; ++c) {
                const float* ac = ap + static_cast<size_t>(c) * lat_plane;
                uint16_t* dc = dst_u16 + static_cast<size_t>(c) * lat_plane;
                for (size_t p = 0; p < lat_plane; ++p) {
                    const float iw = 1.0f / ((wp[p] > 1e-6f) ? wp[p] : 1e-6f);
                    dc[p] = f32_to_bf16_rn(ac[p] * iw);
                }
            }
            if (is_device_out != 0) {
                cudaError_t ce = cudaMemcpyAsync(out_latent_bf16, h_out_tmp.data(), lat_total * 2u,
                                                 cudaMemcpyHostToDevice, stream);
                if (ce != cudaSuccess) return -24;
                ce = cudaStreamSynchronize(stream);
                if (ce != cudaSuccess) return -24;
            }
        }

        vae->ext_stats.encode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        vae->ext_stats.tiles_x = static_cast<int32_t>(xt.size());
        vae->ext_stats.tiles_y = static_cast<int32_t>(yt.size());
        vae->ext_stats.circular_x = circ_x ? 1 : 0;
        vae->ext_stats.circular_y = circ_y ? 1 : 0;
        vae->stats.scratch_vram_bytes = vae->scratch_bytes;
        return 0;
    } catch (...) {
        (void)cudaStreamSynchronize(stream);
        return -99;
    }
}

} /* namespace */

extern "C" {

FDIT_API int32_t fdit_flux2_vae_load_encoder(FditFlux2Vae* vae) {
    if (!vae) return -1;
    try { return vae->ensure_encoder_loaded(); }
    catch (...) { vae->free_encoder_weights(); return -99; }
}

FDIT_API void fdit_flux2_vae_unload_encoder(FditFlux2Vae* vae) {
    if (vae) vae->free_encoder_weights();
}

FDIT_API int32_t fdit_flux2_vae_encode_f32(
    FditFlux2Vae* vae, const float* rgb_f32, int32_t is_device_in,
    int32_t img_h, int32_t img_w, int32_t tile_latent, int32_t overlap_latent,
    int32_t sync_groupnorm, float gn_blend_alpha, int32_t circular_x, int32_t circular_y,
    void* out_latent_bf16, int32_t is_device_out, cudaStream_t stream)
{
    return encode_hann_core<float>(
        vae, rgb_f32, is_device_in, img_h, img_w, tile_latent, overlap_latent,
        sync_groupnorm, gn_blend_alpha, circular_x != 0, circular_y != 0,
        out_latent_bf16, is_device_out, stream);
}

FDIT_API int32_t fdit_flux2_vae_encode_u8(
    FditFlux2Vae* vae, const uint8_t* rgb_u8, int32_t is_device_in,
    int32_t img_h, int32_t img_w, int32_t tile_latent, int32_t overlap_latent,
    int32_t sync_groupnorm, float gn_blend_alpha, int32_t circular_x, int32_t circular_y,
    void* out_latent_bf16, int32_t is_device_out, cudaStream_t stream)
{
    return encode_hann_core<uint8_t>(
        vae, rgb_u8, is_device_in, img_h, img_w, tile_latent, overlap_latent,
        sync_groupnorm, gn_blend_alpha, circular_x != 0, circular_y != 0,
        out_latent_bf16, is_device_out, stream);
}

FDIT_API int32_t fdit_flux2_vae_decode_hann_f16(
    FditFlux2Vae* vae, const void* latent_bf16, int32_t is_device_ptr,
    int32_t lat_h, int32_t lat_w, int32_t tile_latent, int32_t overlap_latent,
    int32_t sync_groupnorm, float gn_blend_alpha, int32_t clamp_01,
    int32_t circular_x, int32_t circular_y, uint16_t* out_rgb16_host, cudaStream_t stream)
{
    return decode_hann_core(
        vae, latent_bf16, is_device_ptr, lat_h, lat_w, tile_latent, overlap_latent,
        sync_groupnorm, gn_blend_alpha, clamp_01 != 0, circular_x != 0, circular_y != 0,
        VaeDecodeOutMode::kRgb16, nullptr, out_rgb16_host, nullptr, nullptr, stream);
}

FDIT_API int32_t fdit_flux2_vae_decode_strip_stream(
    FditFlux2Vae* vae, const void* latent_bf16, int32_t is_device_ptr,
    int32_t lat_h, int32_t lat_w, int32_t tile_latent, int32_t overlap_latent,
    int32_t sync_groupnorm, float gn_blend_alpha, int32_t clamp_01,
    int32_t circular_x, int32_t circular_y, FditVaeEmitRowsFn emit_rows, void* user,
    cudaStream_t stream)
{
    return decode_hann_core(
        vae, latent_bf16, is_device_ptr, lat_h, lat_w, tile_latent, overlap_latent,
        sync_groupnorm, gn_blend_alpha, clamp_01 != 0, circular_x != 0, circular_y != 0,
        VaeDecodeOutMode::kStripStream, nullptr, nullptr, emit_rows, user, stream);
}

FDIT_API int32_t fdit_flux2_vae_decode_hann_rgb8_ext(
    FditFlux2Vae* vae, const void* latent_bf16, int32_t is_device_ptr,
    int32_t lat_h, int32_t lat_w, int32_t tile_latent, int32_t overlap_latent,
    int32_t sync_groupnorm, float gn_blend_alpha, int32_t circular_x, int32_t circular_y,
    uint8_t* out_rgb8_host, cudaStream_t stream)
{
    return decode_hann_core(
        vae, latent_bf16, is_device_ptr, lat_h, lat_w, tile_latent, overlap_latent,
        sync_groupnorm, gn_blend_alpha, true, circular_x != 0, circular_y != 0,
        VaeDecodeOutMode::kRgb8, out_rgb8_host, nullptr, nullptr, nullptr, stream);
}

FDIT_API int32_t fdit_flux2_vae_get_ext_stats(const FditFlux2Vae* vae, FditFlux2VaeExtStats* out_stats) {
    if (!vae || !out_stats) return -1;
    *out_stats = vae->ext_stats;
    return 0;
}

} /* extern "C" */

/* ============================================================================
 * Wave 1 Lane A (P5): Native GPU 8-Neighbor BFL VAE Firefly Despiker +
 *                     TPDF 8-Bit Quantization Dithering
 * ============================================================================ */
namespace {

static constexpr int32_t kP5MaxDim = 65536;

static inline bool p5_safe_mul(size_t a, size_t b, size_t& out) {
    if (a != 0u && b > (std::numeric_limits<size_t>::max)() / a) return false;
    out = a * b;
    return true;
}

static inline bool p5_ptr_overlap(const void* a, size_t na, const void* b, size_t nb) {
    if (!a || !b || na == 0u || nb == 0u) return false;
    const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
    const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
    return (pa < pb) ? (na > static_cast<size_t>(pb - pa))
                     : (nb > static_cast<size_t>(pa - pb));
}

__device__ __forceinline__ float p5_clamp01(float v) {
    if (!isfinite(v)) return (v > 0.0f) ? 1.0f : 0.0f;
    return fminf(fmaxf(v, 0.0f), 1.0f);
}

__device__ __forceinline__ float p5_srgb_to_lin(float c) {
    c = p5_clamp01(c);
    if (c <= 0.04045f) return c * (1.0f / 12.92f);
    return exp2f(2.4f * log2f((c + 0.055f) * (1.0f / 1.055f)));
}

__device__ __forceinline__ float p5_lin_to_srgb(float c) {
    c = p5_clamp01(c);
    if (c <= 0.0031308f) return c * 12.92f;
    return p5_clamp01(1.055f * exp2f((1.0f / 2.4f) * log2f(c)) - 0.055f);
}

__device__ __forceinline__ float3 p5_lin_to_oklab(float r, float g, float b) {
    const float l = fmaxf(0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b, 0.0f);
    const float m = fmaxf(0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b, 0.0f);
    const float s = fmaxf(0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b, 0.0f);
    const float l_ = cbrtf(l);
    const float m_ = cbrtf(m);
    const float s_ = cbrtf(s);
    return make_float3(
        0.2104542553f * l_ + 0.7936177850f * m_ - 0.0040720468f * s_,
        1.9779984951f * l_ - 2.4285922050f * m_ + 0.4505937099f * s_,
        0.0259040371f * l_ + 0.7827717662f * m_ - 0.8086757660f * s_);
}

__device__ __forceinline__ float3 p5_oklab_to_lin(float L, float a, float b) {
    const float l_ = L + 0.3963377774f * a + 0.2158037573f * b;
    const float m_ = L - 0.1055613458f * a - 0.0638541728f * b;
    const float s_ = L - 0.0894841775f * a - 1.2914855480f * b;
    const float l = l_ * l_ * l_;
    const float m = m_ * m_ * m_;
    const float s = s_ * s_ * s_;
    return make_float3(
        p5_clamp01( 4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s),
        p5_clamp01(-1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s),
        p5_clamp01(-0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s));
}

__device__ __forceinline__ void p5_cswap(float& a, float& b) {
    const float lo = fminf(a, b);
    const float hi = fmaxf(a, b);
    a = lo;
    b = hi;
}

/* Register-only exact Batcher 8-element sorting network (19 compare-swaps, 0 stack/local!). */
__device__ __forceinline__ float p5_median8(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7)
{
    p5_cswap(v0, v1); p5_cswap(v2, v3); p5_cswap(v4, v5); p5_cswap(v6, v7);
    p5_cswap(v0, v2); p5_cswap(v1, v3); p5_cswap(v4, v6); p5_cswap(v5, v7);
    p5_cswap(v1, v2); p5_cswap(v5, v6);
    p5_cswap(v0, v4); p5_cswap(v1, v5); p5_cswap(v2, v6); p5_cswap(v3, v7);
    p5_cswap(v2, v4); p5_cswap(v3, v5);
    p5_cswap(v1, v2); p5_cswap(v3, v4); p5_cswap(v5, v6);
    return 0.5f * (v3 + v4);
}

__device__ __forceinline__ float p5_median9(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7, float v8)
{
    p5_cswap(v0, v1); p5_cswap(v2, v3); p5_cswap(v4, v5); p5_cswap(v6, v7);
    p5_cswap(v0, v2); p5_cswap(v1, v3); p5_cswap(v4, v6); p5_cswap(v5, v7);
    p5_cswap(v1, v2); p5_cswap(v5, v6);
    p5_cswap(v0, v4); p5_cswap(v1, v5); p5_cswap(v2, v6); p5_cswap(v3, v7);
    p5_cswap(v2, v4); p5_cswap(v3, v5);
    p5_cswap(v1, v2); p5_cswap(v3, v4); p5_cswap(v5, v6);
    return fminf(fmaxf(v8, v3), v4);
}

__device__ __forceinline__ float p5_median5(float v0, float v1, float v2, float v3, float v4) {
    p5_cswap(v0, v1); p5_cswap(v3, v4);
    p5_cswap(v2, v4); p5_cswap(v2, v3);
    p5_cswap(v0, v3); p5_cswap(v0, v2);
    p5_cswap(v1, v4); p5_cswap(v1, v3);
    p5_cswap(v1, v2);
    return v2;
}

/* Single-pass shared-memory tiled 8-neighbor isolated 1-px BFL VAE emerald/chroma despiker.
 * d_in and d_out MUST be strictly disjoint device buffers (when a caller passes d_in == d_out
 * to fdit_vae_despike_rgb_f32, the host stages a clean D2D snapshot into d_ws and passes d_ws
 * as d_in with in_place=1 so halo reads never race cross-CTA writes while unflagged pixels
 * still skip redundant global writes to d_out). */
__global__ static void p5_despike_isolated_8n_kernel(
    const float* __restrict__ d_in,
    float* __restrict__ d_out,
    int32_t W,
    int32_t H,
    int32_t in_is_linear,
    int32_t in_place,
    float dgr_thresh,
    float dgb_thresh,
    float emerald_cos_min,
    float emerald_vec_min,
    int32_t enable_oklab_impulse,
    float oklab_ab_thresh,
    float accent_chroma_tol,
    float lin_emerald_thresh,
    float spread_max,
    unsigned long long* __restrict__ d_cnt)
{
    /* CTA = 32x8 threads -> 34x10 tile with 1-px clamped halo (34*10*12 B = 4,080 B SMEM). */
    __shared__ float s_r[10][34];
    __shared__ float s_g[10][34];
    __shared__ float s_b[10][34];
    __shared__ unsigned int s_hits;

    const int32_t tx = static_cast<int32_t>(threadIdx.x);
    const int32_t ty = static_cast<int32_t>(threadIdx.y);
    const int32_t bx = static_cast<int32_t>(blockIdx.x) * 32;
    const int32_t by = static_cast<int32_t>(blockIdx.y) * 8;
    const int32_t tid = ty * 32 + tx;

    if (d_cnt && tid == 0) s_hits = 0u;

    /* Cooperative load of 34 * 10 = 340 halo+interior pixels by 256 threads (2 iterations). */
    for (int32_t idx = tid; idx < 340; idx += 256) {
        const int32_t ly = idx / 34;
        const int32_t lx = idx - ly * 34;
        const int32_t gy = min(max(by + ly - 1, 0), H - 1);
        const int32_t gx = min(max(bx + lx - 1, 0), W - 1);
        const size_t p3 = (static_cast<size_t>(gy) * static_cast<size_t>(W) + static_cast<size_t>(gx)) * 3u;
        s_r[ly][lx] = p5_clamp01(d_in[p3 + 0u]);
        s_g[ly][lx] = p5_clamp01(d_in[p3 + 1u]);
        s_b[ly][lx] = p5_clamp01(d_in[p3 + 2u]);
    }
    __syncthreads();

    const int32_t gx = bx + tx;
    const int32_t gy = by + ty;
    if (gx < W && gy < H) {
        const int32_t cx = tx + 1;
        const int32_t cy = ty + 1;

        const float r_c = s_r[cy][cx];
        const float g_c = s_g[cy][cx];
        const float b_c = s_b[cy][cx];

        const float sr = in_is_linear ? p5_lin_to_srgb(r_c) : r_c;
        const float sg = in_is_linear ? p5_lin_to_srgb(g_c) : g_c;
        const float sb = in_is_linear ? p5_lin_to_srgb(b_c) : b_c;
        const float gr_c = sg - sr;
        const float gb_c = sg - sb;

        /* Load 8 neighbors (order: NW, N, NE, W, E, SW, S, SE). */
        const float nr0 = s_r[cy - 1][cx - 1], ng0 = s_g[cy - 1][cx - 1], nb0 = s_b[cy - 1][cx - 1];
        const float nr1 = s_r[cy - 1][cx    ], ng1 = s_g[cy - 1][cx    ], nb1 = s_b[cy - 1][cx    ];
        const float nr2 = s_r[cy - 1][cx + 1], ng2 = s_g[cy - 1][cx + 1], nb2 = s_b[cy - 1][cx + 1];
        const float nr3 = s_r[cy    ][cx - 1], ng3 = s_g[cy    ][cx - 1], nb3 = s_b[cy    ][cx - 1];
        const float nr4 = s_r[cy    ][cx + 1], ng4 = s_g[cy    ][cx + 1], nb4 = s_b[cy    ][cx + 1];
        const float nr5 = s_r[cy + 1][cx - 1], ng5 = s_g[cy + 1][cx - 1], nb5 = s_b[cy + 1][cx - 1];
        const float nr6 = s_r[cy + 1][cx    ], ng6 = s_g[cy + 1][cx    ], nb6 = s_b[cy + 1][cx    ];
        const float nr7 = s_r[cy + 1][cx + 1], ng7 = s_g[cy + 1][cx + 1], nb7 = s_b[cy + 1][cx + 1];

        auto to_s = [&](float v) -> float { return in_is_linear ? p5_lin_to_srgb(v) : v; };
        const float snr0 = to_s(nr0), sng0 = to_s(ng0), snb0 = to_s(nb0);
        const float snr1 = to_s(nr1), sng1 = to_s(ng1), snb1 = to_s(nb1);
        const float snr2 = to_s(nr2), sng2 = to_s(ng2), snb2 = to_s(nb2);
        const float snr3 = to_s(nr3), sng3 = to_s(ng3), snb3 = to_s(nb3);
        const float snr4 = to_s(nr4), sng4 = to_s(ng4), snb4 = to_s(nb4);
        const float snr5 = to_s(nr5), sng5 = to_s(ng5), snb5 = to_s(nb5);
        const float snr6 = to_s(nr6), sng6 = to_s(ng6), snb6 = to_s(nb6);
        const float snr7 = to_s(nr7), sng7 = to_s(ng7), snb7 = to_s(nb7);

        const float gr0 = sng0 - snr0, gr1 = sng1 - snr1, gr2 = sng2 - snr2, gr3 = sng3 - snr3;
        const float gr4 = sng4 - snr4, gr5 = sng5 - snr5, gr6 = sng6 - snr6, gr7 = sng7 - snr7;
        const float gb0 = sng0 - snb0, gb1 = sng1 - snb1, gb2 = sng2 - snb2, gb3 = sng3 - snb3;
        const float gb4 = sng4 - snb4, gb5 = sng5 - snb5, gb6 = sng6 - snb6, gb7 = sng7 - snb7;

        const float max8_gr = fmaxf(fmaxf(fmaxf(gr0, gr1), fmaxf(gr2, gr3)),
                                    fmaxf(fmaxf(gr4, gr5), fmaxf(gr6, gr7)));
        const float min8_gr = fminf(fminf(fminf(gr0, gr1), fminf(gr2, gr3)),
                                    fminf(fminf(gr4, gr5), fminf(gr6, gr7)));
        const float max8_gb = fmaxf(fmaxf(fmaxf(gb0, gb1), fmaxf(gb2, gb3)),
                                    fmaxf(fmaxf(gb4, gb5), fmaxf(gb6, gb7)));

        const float ex_gr = gr_c - max8_gr;
        const float ex_gb = gb_c - max8_gb;
        const bool spread_ok = (spread_max <= 0.0f) || ((max8_gr - min8_gr) <= spread_max);

        bool is_spike = spread_ok && (ex_gr > dgr_thresh) && (ex_gb > dgb_thresh);

        /* Normalized BFL flux2-vae ch=51/29 emerald direction: [-1.0, +0.43, -0.18] / 1.103313. */
        if (!is_spike && emerald_cos_min > 0.0f && spread_ok && ex_gr > 0.5f * dgr_thresh && ex_gr > 0.0f) {
            const float mr = p5_median8(snr0, snr1, snr2, snr3, snr4, snr5, snr6, snr7);
            const float mg = p5_median8(sng0, sng1, sng2, sng3, sng4, sng5, sng6, sng7);
            const float mb = p5_median8(snb0, snb1, snb2, snb3, snb4, snb5, snb6, snb7);
            const float dr = sr - mr;
            const float dg = sg - mg;
            const float db = sb - mb;
            const float dn = sqrtf(dr * dr + dg * dg + db * db);
            if (dn > emerald_vec_min) {
                const float cos_em = (-0.906361f * dr + 0.389735f * dg - 0.163145f * db) / dn;
                if (cos_em >= emerald_cos_min) {
                    is_spike = true;
                }
            }
        }

        /* Linear-RGB opposite-sign isolated emerald-green firefly trigger (dG > +t && dR < -t). */
        if (!is_spike && lin_emerald_thresh > 0.0f && spread_ok && ex_gr > 0.0f) {
            auto to_l = [&](float v) -> float { return in_is_linear ? v : p5_srgb_to_lin(v); };
            const float lr_c = to_l(r_c);
            const float lg_c = to_l(g_c);
            const float lmr = p5_median8(to_l(nr0), to_l(nr1), to_l(nr2), to_l(nr3),
                                         to_l(nr4), to_l(nr5), to_l(nr6), to_l(nr7));
            const float lmg = p5_median8(to_l(ng0), to_l(ng1), to_l(ng2), to_l(ng3),
                                         to_l(ng4), to_l(ng5), to_l(ng6), to_l(ng7));
            if ((lg_c - lmg) > lin_emerald_thresh && (lr_c - lmr) < -lin_emerald_thresh) {
                is_spike = true;
            }
        }

        /* Optional general isolated 1-px Oklab (a*, b*) chroma impulse check with generalized
         * 3x3 chroma-region guard (protects vivid blue/green/gold/red accents, not just red lips!). */
        if (!is_spike && enable_oklab_impulse != 0 && in_place == 0) {
            auto to_ok = [&](float rv, float gv, float bv) -> float3 {
                return in_is_linear
                    ? p5_lin_to_oklab(rv, gv, bv)
                    : p5_lin_to_oklab(p5_srgb_to_lin(rv), p5_srgb_to_lin(gv), p5_srgb_to_lin(bv));
            };
            const float3 oc = to_ok(r_c, g_c, b_c);
            const float3 o0 = to_ok(nr0, ng0, nb0);
            const float3 o1 = to_ok(nr1, ng1, nb1);
            const float3 o2 = to_ok(nr2, ng2, nb2);
            const float3 o3 = to_ok(nr3, ng3, nb3);
            const float3 o4 = to_ok(nr4, ng4, nb4);
            const float3 o5 = to_ok(nr5, ng5, nb5);
            const float3 o6 = to_ok(nr6, ng6, nb6);
            const float3 o7 = to_ok(nr7, ng7, nb7);
            int32_t sim_cnt = 1; /* center pixel matches itself */
            if (accent_chroma_tol > 0.0f) {
                const float tol2 = accent_chroma_tol * accent_chroma_tol;
                auto m_ok = [&](float3 o) -> int32_t {
                    const float da = o.y - oc.y, db = o.z - oc.z;
                    return ((da * da + db * db) < tol2) ? 1 : 0;
                };
                sim_cnt += m_ok(o0) + m_ok(o1) + m_ok(o2) + m_ok(o3)
                         + m_ok(o4) + m_ok(o5) + m_ok(o6) + m_ok(o7);
            }
            if (!(accent_chroma_tol > 0.0f && sim_cnt >= 3)) {
                const float mina = fminf(fminf(fminf(o0.y, o1.y), fminf(o2.y, o3.y)),
                                         fminf(fminf(o4.y, o5.y), fminf(o6.y, o7.y)));
                const float maxa = fmaxf(fmaxf(fmaxf(o0.y, o1.y), fmaxf(o2.y, o3.y)),
                                         fmaxf(fmaxf(o4.y, o5.y), fmaxf(o6.y, o7.y)));
                const float minb = fminf(fminf(fminf(o0.z, o1.z), fminf(o2.z, o3.z)),
                                         fminf(fminf(o4.z, o5.z), fminf(o6.z, o7.z)));
                const float maxb = fmaxf(fmaxf(fmaxf(o0.z, o1.z), fmaxf(o2.z, o3.z)),
                                         fmaxf(fmaxf(o4.z, o5.z), fmaxf(o6.z, o7.z)));
                if ((oc.y - maxa) > oklab_ab_thresh || (mina - oc.y) > oklab_ab_thresh ||
                    (oc.z - maxb) > oklab_ab_thresh || (minb - oc.z) > oklab_ab_thresh) {
                    is_spike = true;
                }
            }
        }

        const size_t p3 = (static_cast<size_t>(gy) * static_cast<size_t>(W) + static_cast<size_t>(gx)) * 3u;
        if (is_spike) {
            d_out[p3 + 0u] = p5_median8(nr0, nr1, nr2, nr3, nr4, nr5, nr6, nr7);
            d_out[p3 + 1u] = p5_median8(ng0, ng1, ng2, ng3, ng4, ng5, ng6, ng7);
            d_out[p3 + 2u] = p5_median8(nb0, nb1, nb2, nb3, nb4, nb5, nb6, nb7);
            if (d_cnt) atomicAdd(&s_hits, 1u);
        } else if (in_place == 0) {
            d_out[p3 + 0u] = r_c;
            d_out[p3 + 1u] = g_c;
            d_out[p3 + 2u] = b_c;
        }
    }

    if (d_cnt) {
        __syncthreads();
        if (tid == 0 && s_hits > 0u) atomicAdd(d_cnt, static_cast<unsigned long long>(s_hits));
    }
}

/* Stage-0 V4 multi-pass Oklab helpers (3x3 + 3x3 + separable 5x5 impulse median). */
__global__ static void p5_rgb_to_oklab_planar_kernel(
    const float* __restrict__ rgb, float* __restrict__ L, float* __restrict__ a, float* __restrict__ b,
    int32_t W, int32_t H, int32_t in_is_linear)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t n = static_cast<size_t>(W) * static_cast<size_t>(H);
    if (i >= n) return;
    float r = p5_clamp01(rgb[i * 3u + 0u]);
    float g = p5_clamp01(rgb[i * 3u + 1u]);
    float bl = p5_clamp01(rgb[i * 3u + 2u]);
    if (!in_is_linear) { r = p5_srgb_to_lin(r); g = p5_srgb_to_lin(g); bl = p5_srgb_to_lin(bl); }
    const float3 ok = p5_lin_to_oklab(r, g, bl);
    L[i] = ok.x; a[i] = ok.y; b[i] = ok.z;
}

__global__ static void p5_oklab_planar_to_rgb_kernel(
    const float* __restrict__ L, const float* __restrict__ a, const float* __restrict__ b,
    float* __restrict__ rgb, int32_t W, int32_t H, int32_t out_is_linear)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t n = static_cast<size_t>(W) * static_cast<size_t>(H);
    if (i >= n) return;
    float3 c = p5_oklab_to_lin(L[i], a[i], b[i]);
    if (!out_is_linear) { c.x = p5_lin_to_srgb(c.x); c.y = p5_lin_to_srgb(c.y); c.z = p5_lin_to_srgb(c.z); }
    rgb[i * 3u + 0u] = c.x; rgb[i * 3u + 1u] = c.y; rgb[i * 3u + 2u] = c.z;
}

__global__ static void p5_oklab_med3_impulse_kernel(
    const float* __restrict__ Li, const float* __restrict__ ai, const float* __restrict__ bi,
    float* __restrict__ Lo, float* __restrict__ ao, float* __restrict__ bo,
    int32_t W, int32_t H, float thr_ab, float thr_l, float accent_tol, float lin_em_thr,
    int32_t despike_l, unsigned long long* __restrict__ d_cnt)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t y = static_cast<int32_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    auto at = [&](const float* p, int32_t yy, int32_t xx) -> float {
        const int32_t cy = min(max(yy, 0), H - 1);
        const int32_t cx = min(max(xx, 0), W - 1);
        return p[static_cast<size_t>(cy) * static_cast<size_t>(W) + static_cast<size_t>(cx)];
    };
    const size_t i = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x);
    const float ac = ai[i], bc = bi[i], lc = Li[i];
    const float a0 = at(ai, y-1, x-1), a1 = at(ai, y-1, x), a2 = at(ai, y-1, x+1);
    const float a3 = at(ai, y,   x-1),                      a4 = at(ai, y,   x+1);
    const float a5 = at(ai, y+1, x-1), a6 = at(ai, y+1, x), a7 = at(ai, y+1, x+1);
    const float b0 = at(bi, y-1, x-1), b1 = at(bi, y-1, x), b2 = at(bi, y-1, x+1);
    const float b3 = at(bi, y,   x-1),                      b4 = at(bi, y,   x+1);
    const float b5 = at(bi, y+1, x-1), b6 = at(bi, y+1, x), b7 = at(bi, y+1, x+1);

    /* Generalized 3x3 chroma-region guard: >= 3 similar-chroma pixels => real colored accent, skip! */
    bool is_accent = false;
    if (accent_tol > 0.0f) {
        const float tol2 = accent_tol * accent_tol;
        auto sim = [&](float av, float bv) -> int32_t {
            const float da = av - ac, db = bv - bc;
            return ((da * da + db * db) < tol2) ? 1 : 0;
        };
        const int32_t cnt = 1 + sim(a0, b0) + sim(a1, b1) + sim(a2, b2) + sim(a3, b3)
                              + sim(a4, b4) + sim(a5, b5) + sim(a6, b6) + sim(a7, b7);
        if (cnt >= 3) is_accent = true;
    }

    const float ma = p5_median9(a0, a1, a2, a3, a4, a5, a6, a7, ac);
    const float mb = p5_median9(b0, b1, b2, b3, b4, b5, b6, b7, bc);
    bool bad = !is_accent && ((fabsf(ac - ma) > thr_ab) || (fabsf(bc - mb) > thr_ab));

    /* Always catch isolated 1-2 px opposite-sign emerald firefly (dG > +0.04 && dR < -0.04 in linear). */
    if (!bad && !is_accent && lin_em_thr > 0.0f && (ac - ma) < -0.010f) {
        const float ml = p5_median9(
            at(Li, y-1, x-1), at(Li, y-1, x), at(Li, y-1, x+1),
            at(Li, y,   x-1), at(Li, y,   x+1),
            at(Li, y+1, x-1), at(Li, y+1, x), at(Li, y+1, x+1), lc);
        const float3 rc = p5_oklab_to_lin(lc, ac, bc);
        const float3 rm = p5_oklab_to_lin(ml, ma, mb);
        if ((rc.y - rm.y) > lin_em_thr && (rc.x - rm.x) < -lin_em_thr) bad = true;
    }

    ao[i] = bad ? ma : ac;
    bo[i] = bad ? mb : bc;
    if (Lo) {
        if (bad && despike_l) {
            const float ml = p5_median9(
                at(Li, y-1, x-1), at(Li, y-1, x), at(Li, y-1, x+1),
                at(Li, y,   x-1), at(Li, y,   x+1),
                at(Li, y+1, x-1), at(Li, y+1, x), at(Li, y+1, x+1), lc);
            Lo[i] = (fabsf(lc - ml) > thr_l) ? ml : lc;
        } else {
            Lo[i] = lc;
        }
    }
    if (bad && d_cnt) atomicAdd(d_cnt, 1ULL);
}

__global__ static void p5_med5_horiz_kernel(
    const float* __restrict__ src, float* __restrict__ dst, int32_t W, int32_t H)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t y = static_cast<int32_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const float* row = src + static_cast<size_t>(y) * static_cast<size_t>(W);
    dst[static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)] = p5_median5(
        row[max(x - 2, 0)], row[max(x - 1, 0)], row[x], row[min(x + 1, W - 1)], row[min(x + 2, W - 1)]);
}

__global__ static void p5_oklab_med5_vert_apply_kernel(
    const float* __restrict__ ai, const float* __restrict__ bi,
    const float* __restrict__ ah, const float* __restrict__ bh,
    float* __restrict__ ao, float* __restrict__ bo,
    int32_t W, int32_t H, float accent_tol,
    unsigned long long* __restrict__ d_cnt)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t y = static_cast<int32_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    auto at2 = [&](const float* p, int32_t yy, int32_t xx) -> float {
        return p[static_cast<size_t>(min(max(yy, 0), H - 1)) * static_cast<size_t>(W) +
                 static_cast<size_t>(min(max(xx, 0), W - 1))];
    };
    auto atv = [&](const float* p, int32_t yy) -> float {
        return p[static_cast<size_t>(min(max(yy, 0), H - 1)) * static_cast<size_t>(W) + static_cast<size_t>(x)];
    };
    const size_t i = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x);
    const float ac = ai[i], bc = bi[i];
    bool is_accent = false;
    if (accent_tol > 0.0f) {
        const float tol2 = accent_tol * accent_tol;
        int32_t cnt = 0;
        #pragma unroll
        for (int32_t dy = -1; dy <= 1; ++dy) {
            #pragma unroll
            for (int32_t dx = -1; dx <= 1; ++dx) {
                const float da = at2(ai, y + dy, x + dx) - ac;
                const float db = at2(bi, y + dy, x + dx) - bc;
                if ((da * da + db * db) < tol2) ++cnt;
            }
        }
        if (cnt >= 3) is_accent = true;
    }
    const float ma5 = p5_median5(atv(ah, y-2), atv(ah, y-1), atv(ah, y), atv(ah, y+1), atv(ah, y+2));
    const float mb5 = p5_median5(atv(bh, y-2), atv(bh, y-1), atv(bh, y), atv(bh, y+1), atv(bh, y+2));
    const float da = ac - ma5;
    const float db = bc - mb5;
    bool bad5 = !is_accent &&
        (((fabsf(da) > 0.022f) && (da < -0.016f)) || (fabsf(da) > 0.032f) || (fabsf(db) > 0.032f));
    ao[i] = bad5 ? ma5 : ac;
    bo[i] = bad5 ? mb5 : bc;
    if (bad5 && d_cnt) atomicAdd(d_cnt, 1ULL);
}

/* Counter-based Philox-2x32-4 for exact strip-invariant unbiased TPDF dithering. */
__device__ __forceinline__ uint2 p5_philox2(uint32_t x, uint32_t y, uint32_t c_seed) {
    uint32_t l = x ^ (c_seed * 0x9E3779B1u);
    uint32_t r = y ^ ((c_seed + 0x85EBCA77u) * 0xC2B2AE3Du);
    uint32_t k = c_seed ^ 0xD2511F53u;
    #pragma unroll
    for (int round = 0; round < 4; ++round) {
        const uint32_t hi = __umulhi(0xD256D193u, l);
        const uint32_t lo = 0xD256D193u * l;
        l = hi ^ r ^ k;
        r = lo;
        k += 0x9E3779B9u;
    }
    return make_uint2(l, r);
}

__device__ __forceinline__ float p5_ign(float x, float y) {
    const float t = 0.06711056f * x + 0.00583715f * y;
    const float f1 = t - floorf(t);
    const float u = 52.9829189f * f1;
    return u - floorf(u);
}

__global__ static void p5_quantize_tpdf_kernel(
    const float* __restrict__ d_in,
    uint8_t* __restrict__ d_out,
    int32_t W,
    int32_t H,
    int32_t input_is_linear,
    int32_t x_off,
    int32_t y_off,
    uint32_t seed,
    int32_t dither_mode)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t y = static_cast<int32_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const size_t p3 = (static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)) * 3u;
    const uint32_t gx = static_cast<uint32_t>(static_cast<int64_t>(x) + static_cast<int64_t>(x_off));
    const uint32_t gy = static_cast<uint32_t>(static_cast<int64_t>(y) + static_cast<int64_t>(y_off));

    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        float v = p5_clamp01(d_in[p3 + static_cast<size_t>(c)]);
        if (input_is_linear) v = p5_lin_to_srgb(v);
        uint8_t q = 0u;
        if (v <= 0.0f) {
            q = 0u;
        } else if (v >= 1.0f) {
            q = 255u;
        } else if (dither_mode == FDIT_DITHER_NONE) {
            q = static_cast<uint8_t>(__float2int_rn(fminf(fmaxf(v * 255.0f, 0.0f), 255.0f)));
        } else {
            float t = 0.0f;
            if (dither_mode == FDIT_DITHER_TPDF_IGN) {
                const float fx = static_cast<float>((gx + ((seed * 13u + static_cast<uint32_t>(c) * 101u) & 2047u)) & 8191u);
                const float fy = static_cast<float>((gy + ((seed * 29u + static_cast<uint32_t>(c) * 211u) & 2047u)) & 8191u);
                const float u = p5_ign(fx, fy);
                /* Exact inverse-CDF triangular PDF mapping from uniform IGN u in [0,1) -> [-1,+1]
                 * (unbiased E[t]=0, Var=1/6, preserves full high-pass blue-noise spectrum!). */
                const float orig = u * 2.0f - 1.0f;
                t = copysignf(1.0f - sqrtf(fmaxf(1.0f - fabsf(orig), 0.0f)), orig);
            } else {
                const uint32_t cs = seed ^ (static_cast<uint32_t>(c + 1) * 0xA3C59AC3u);
                const uint2 h = p5_philox2(gx, gy, cs);
                const float u1 = static_cast<float>(h.x >> 8) * (1.0f / 16777216.0f);
                const float u2 = static_cast<float>(h.y >> 8) * (1.0f / 16777216.0f);
                t = u1 - u2; /* Triangular PDF in (-1, +1) LSB */
            }
            const float fv = floorf(v * 255.0f + 0.5f + t);
            q = static_cast<uint8_t>(fminf(fmaxf(fv, 0.0f), 255.0f));
        }
        d_out[p3 + static_cast<size_t>(c)] = q;
    }
}

} /* namespace */

/* ============================================================================
 * Wave FD-W32h Speed-of-Light P5 Despike (FDIT_DESPIKE_STAGE0_V4) & TPDF U8
 * Quantizer. All new SoL kernels are file-scope static __global__ OUTSIDE any
 * anonymous namespace; every legacy kernel above stays intact and reachable
 * when FDIT_VAE_P5_LEGACY=1 (re-read via std::getenv on EVERY API call).
 * ============================================================================ */

/* ---- A. Fast SFU + Halley helpers (~1 ULP cbrt, SFU exp2/log2 sRGB) ---- */
/* CUDA 13 ships no __exp2f device builtin; bind the SFU EX2 approx instruction
 * so the contract formulas below read exactly as specified. */
static __device__ __forceinline__ float p5_ex2_approx(float x) {
    float r;
    asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

static __device__ __forceinline__ float p5_cbrt_fast(float x) {
    if (x <= 0.0f) return 0.0f;
    const float y = p5_ex2_approx(0.3333333333f * __log2f(x));
    const float y3 = y * y * y;
    return y * (y3 + 2.0f * x) / (2.0f * y3 + x); /* 1 Halley iteration */
}

static __device__ __forceinline__ float p5_srgb_to_lin_fast(float c) {
    c = p5_clamp01(c);
    return (c <= 0.04045f) ? (c * (1.0f / 12.92f))
                           : p5_ex2_approx(2.4f * __log2f((c + 0.055f) * (1.0f / 1.055f)));
}

static __device__ __forceinline__ float p5_lin_to_srgb_fast(float c) {
    c = p5_clamp01(c);
    return (c <= 0.0031308f) ? (c * 12.92f)
                             : p5_clamp01(1.055f * p5_ex2_approx((1.0f / 2.4f) * __log2f(c)) - 0.055f);
}

static __device__ __forceinline__ float3 p5_lin_to_oklab_fast(float r, float g, float b) {
    const float l = fmaxf(0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b, 0.0f);
    const float m = fmaxf(0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b, 0.0f);
    const float s = fmaxf(0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b, 0.0f);
    const float l_ = p5_cbrt_fast(l);
    const float m_ = p5_cbrt_fast(m);
    const float s_ = p5_cbrt_fast(s);
    return make_float3(
        0.2104542553f * l_ + 0.7936177850f * m_ - 0.0040720468f * s_,
        1.9779984951f * l_ - 2.4285922050f * m_ + 0.4505937099f * s_,
        0.0259040371f * l_ + 0.7827717662f * m_ - 0.8086757660f * s_);
}

/* ---- B. SoL RGB -> planar Oklab: 4 pixels/thread, 3 x float4 LDG.E.128 loads and
 * float4 L/a/b stores when np % 4 == 0 and every pointer is 16B aligned; clean
 * scalar tail otherwise (fast_path == 0). ---- */
static __global__ void p5_rgb_to_oklab_planar_sol_kernel(
    const float* __restrict__ rgb, float* __restrict__ L, float* __restrict__ a, float* __restrict__ b,
    int32_t W, int32_t H, int32_t in_is_linear, int32_t fast_path)
{
    const size_t n = static_cast<size_t>(W) * static_cast<size_t>(H);
    const size_t i4 = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4u;
    if (fast_path != 0) {
        if (i4 >= n) return;
        const size_t q = i4 >> 2;
        const float4 v0 = reinterpret_cast<const float4*>(rgb)[q * 3u + 0u];
        const float4 v1 = reinterpret_cast<const float4*>(rgb)[q * 3u + 1u];
        const float4 v2 = reinterpret_cast<const float4*>(rgb)[q * 3u + 2u];
        /* 4 RGB pixels in 3 float4s: v0={R0,G0,B0,R1}, v1={G1,B1,R2,G2}, v2={B2,R3,G3,B3}. */
        float rr[4] = {v0.x, v0.w, v1.z, v2.y};
        float gg[4] = {v0.y, v1.x, v1.w, v2.z};
        float bb[4] = {v0.z, v1.y, v2.x, v2.w};
        float LL[4], AA[4], BB[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float r = p5_clamp01(rr[k]);
            float g = p5_clamp01(gg[k]);
            float bl = p5_clamp01(bb[k]);
            if (!in_is_linear) {
                r = p5_srgb_to_lin_fast(r); g = p5_srgb_to_lin_fast(g); bl = p5_srgb_to_lin_fast(bl);
            }
            const float3 ok = p5_lin_to_oklab_fast(r, g, bl);
            LL[k] = ok.x; AA[k] = ok.y; BB[k] = ok.z;
        }
        reinterpret_cast<float4*>(L)[q] = make_float4(LL[0], LL[1], LL[2], LL[3]);
        reinterpret_cast<float4*>(a)[q] = make_float4(AA[0], AA[1], AA[2], AA[3]);
        reinterpret_cast<float4*>(b)[q] = make_float4(BB[0], BB[1], BB[2], BB[3]);
    } else {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const size_t i = i4 + static_cast<size_t>(k);
            if (i >= n) return;
            float r = p5_clamp01(rgb[i * 3u + 0u]);
            float g = p5_clamp01(rgb[i * 3u + 1u]);
            float bl = p5_clamp01(rgb[i * 3u + 2u]);
            if (!in_is_linear) {
                r = p5_srgb_to_lin_fast(r); g = p5_srgb_to_lin_fast(g); bl = p5_srgb_to_lin_fast(bl);
            }
            const float3 ok = p5_lin_to_oklab_fast(r, g, bl);
            L[i] = ok.x; a[i] = ok.y; b[i] = ok.z;
        }
    }
}

/* ---- C. SoL 3x3 Oklab impulse despike: 32x8 pixel tiles with a 1-px clamped
 * halo SMEM tile (s_L/s_a/s_b [10][34] = 4,080 B) and CTA-reduced d_cnt
 * atomicAdd (ONE atomic per CTA instead of per pixel). Bit-identical to the
 * legacy p5_oklab_med3_impulse_kernel evaluation order. ---- */
static __global__ __launch_bounds__(256) void p5_oklab_med3_impulse_sol_kernel(
    const float* __restrict__ Li, const float* __restrict__ ai, const float* __restrict__ bi,
    float* __restrict__ Lo, float* __restrict__ ao, float* __restrict__ bo,
    int32_t W, int32_t H, float thr_ab, float thr_l, float accent_tol, float lin_em_thr,
    int32_t despike_l, unsigned long long* __restrict__ d_cnt)
{
    __shared__ float s_L[10][34];
    __shared__ float s_a[10][34];
    __shared__ float s_b[10][34];
    __shared__ unsigned int s_hits;

    const int32_t tx = static_cast<int32_t>(threadIdx.x);
    const int32_t ty = static_cast<int32_t>(threadIdx.y);
    const int32_t bx = static_cast<int32_t>(blockIdx.x) * 32;
    const int32_t by = static_cast<int32_t>(blockIdx.y) * 8;
    const int32_t tid = ty * 32 + tx;

    if (tid == 0) s_hits = 0u;

    /* Cooperative load of 34 * 10 = 340 clamped halo+interior elements by 256 threads (2 iterations). */
    for (int32_t idx = tid; idx < 340; idx += 256) {
        const int32_t ly = idx / 34;
        const int32_t lx = idx - ly * 34;
        const int32_t gy = min(max(by + ly - 1, 0), H - 1);
        const int32_t gx = min(max(bx + lx - 1, 0), W - 1);
        const size_t p = static_cast<size_t>(gy) * static_cast<size_t>(W) + static_cast<size_t>(gx);
        s_L[ly][lx] = Li[p];
        s_a[ly][lx] = ai[p];
        s_b[ly][lx] = bi[p];
    }
    __syncthreads();

    const int32_t gx = bx + tx;
    const int32_t gy = by + ty;
    if (gx < W && gy < H) {
        const int32_t cx = tx + 1;
        const int32_t cy = ty + 1;
        const float ac = s_a[cy][cx], bc = s_b[cy][cx], lc = s_L[cy][cx];
        const float a0 = s_a[cy - 1][cx - 1], a1 = s_a[cy - 1][cx], a2 = s_a[cy - 1][cx + 1];
        const float a3 = s_a[cy    ][cx - 1],                      a4 = s_a[cy    ][cx + 1];
        const float a5 = s_a[cy + 1][cx - 1], a6 = s_a[cy + 1][cx], a7 = s_a[cy + 1][cx + 1];
        const float b0 = s_b[cy - 1][cx - 1], b1 = s_b[cy - 1][cx], b2 = s_b[cy - 1][cx + 1];
        const float b3 = s_b[cy    ][cx - 1],                      b4 = s_b[cy    ][cx + 1];
        const float b5 = s_b[cy + 1][cx - 1], b6 = s_b[cy + 1][cx], b7 = s_b[cy + 1][cx + 1];

        /* Generalized 3x3 chroma-region guard: >= 3 similar-chroma pixels => real colored accent, skip! */
        bool is_accent = false;
        if (accent_tol > 0.0f) {
            const float tol2 = accent_tol * accent_tol;
            auto sim = [&](float av, float bv) -> int32_t {
                const float da = av - ac, db = bv - bc;
                return ((da * da + db * db) < tol2) ? 1 : 0;
            };
            const int32_t cnt = 1 + sim(a0, b0) + sim(a1, b1) + sim(a2, b2) + sim(a3, b3)
                                  + sim(a4, b4) + sim(a5, b5) + sim(a6, b6) + sim(a7, b7);
            if (cnt >= 3) is_accent = true;
        }

        const float ma = p5_median9(a0, a1, a2, a3, a4, a5, a6, a7, ac);
        const float mb = p5_median9(b0, b1, b2, b3, b4, b5, b6, b7, bc);
        bool bad = !is_accent && ((fabsf(ac - ma) > thr_ab) || (fabsf(bc - mb) > thr_ab));

        /* Always catch isolated 1-2 px opposite-sign emerald firefly (dG > +0.04 && dR < -0.04 in linear). */
        if (!bad && !is_accent && lin_em_thr > 0.0f && (ac - ma) < -0.010f) {
            const float ml = p5_median9(
                s_L[cy - 1][cx - 1], s_L[cy - 1][cx], s_L[cy - 1][cx + 1],
                s_L[cy    ][cx - 1],                      s_L[cy    ][cx + 1],
                s_L[cy + 1][cx - 1], s_L[cy + 1][cx], s_L[cy + 1][cx + 1], lc);
            const float3 rc = p5_oklab_to_lin(lc, ac, bc);
            const float3 rm = p5_oklab_to_lin(ml, ma, mb);
            if ((rc.y - rm.y) > lin_em_thr && (rc.x - rm.x) < -lin_em_thr) bad = true;
        }

        ao[static_cast<size_t>(gy) * static_cast<size_t>(W) + static_cast<size_t>(gx)] = bad ? ma : ac;
        bo[static_cast<size_t>(gy) * static_cast<size_t>(W) + static_cast<size_t>(gx)] = bad ? mb : bc;
        if (Lo) {
            if (bad && despike_l) {
                const float ml = p5_median9(
                    s_L[cy - 1][cx - 1], s_L[cy - 1][cx], s_L[cy - 1][cx + 1],
                    s_L[cy    ][cx - 1],                      s_L[cy    ][cx + 1],
                    s_L[cy + 1][cx - 1], s_L[cy + 1][cx], s_L[cy + 1][cx + 1], lc);
                Lo[static_cast<size_t>(gy) * static_cast<size_t>(W) + static_cast<size_t>(gx)] =
                    (fabsf(lc - ml) > thr_l) ? ml : lc;
            } else {
                Lo[static_cast<size_t>(gy) * static_cast<size_t>(W) + static_cast<size_t>(gx)] = lc;
            }
        }
        if (bad && d_cnt) atomicAdd(&s_hits, 1u);
    }

    if (d_cnt) {
        __syncthreads();
        if (tid == 0 && s_hits > 0u) atomicAdd(d_cnt, static_cast<unsigned long long>(s_hits));
    }
}

/* ---- D. SoL fused separable 5x5 Oklab med5 vertical apply + planar->RGB:
 * ONE kernel replacing p5_med5_horiz x2 + p5_oklab_med5_vert_apply +
 * p5_oklab_planar_to_rgb (eliminates 3 launches and 624 MB of intermediate
 * DRAM traffic at 26 MP). SMEM: s_a/s_b [12][36] + s_ah/s_bh [12][32]
 * = 6,528 B + s_hits (4 B) = 6,532 B total. Bit-identical to the legacy
 * vert_apply evaluation order. ---- */
static __global__ __launch_bounds__(256) void p5_oklab_med5_to_rgb_sol_kernel(
    const float* __restrict__ L1, const float* __restrict__ a0, const float* __restrict__ b0,
    int32_t W, int32_t H, float accent_tol, int32_t out_is_linear,
    float* __restrict__ d_out_rgb_f32, unsigned long long* __restrict__ d_cnt)
{
    __shared__ float s_a[12][36];
    __shared__ float s_b[12][36];
    __shared__ float s_ah[12][32];
    __shared__ float s_bh[12][32];
    __shared__ unsigned int s_hits;

    const int32_t tx = static_cast<int32_t>(threadIdx.x);
    const int32_t ty = static_cast<int32_t>(threadIdx.y);
    const int32_t bx = static_cast<int32_t>(blockIdx.x) * 32;
    const int32_t by = static_cast<int32_t>(blockIdx.y) * 8;
    const int32_t tid = ty * 32 + tx;

    if (tid == 0) s_hits = 0u;

    /* Step 1: cooperative load of 12 * 36 = 432 clamped halo+interior pixels of a0, b0. */
    for (int32_t idx = tid; idx < 432; idx += 256) {
        const int32_t ly = idx / 36;
        const int32_t lx = idx - ly * 36;
        const int32_t gy = min(max(by + ly - 2, 0), H - 1);
        const int32_t gx = min(max(bx + lx - 2, 0), W - 1);
        const size_t p = static_cast<size_t>(gy) * static_cast<size_t>(W) + static_cast<size_t>(gx);
        s_a[ly][lx] = a0[p];
        s_b[ly][lx] = b0[p];
    }
    __syncthreads();

    /* Step 2: cooperative horizontal 5-tap medians (12 * 32 = 384 per plane). */
    for (int32_t idx = tid; idx < 384; idx += 256) {
        const int32_t r = idx >> 5;
        const int32_t c = idx & 31;
        s_ah[r][c] = p5_median5(s_a[r][c], s_a[r][c + 1], s_a[r][c + 2], s_a[r][c + 3], s_a[r][c + 4]);
        s_bh[r][c] = p5_median5(s_b[r][c], s_b[r][c + 1], s_b[r][c + 2], s_b[r][c + 3], s_b[r][c + 4]);
    }
    __syncthreads();

    /* Step 3: in-bounds threads own (gx, gy) and fuse vert-apply + planar->RGB. */
    const int32_t gx = bx + tx;
    const int32_t gy = by + ty;
    if (gx < W && gy < H) {
        const float ac = s_a[ty + 2][tx + 2];
        const float bc = s_b[ty + 2][tx + 2];

        bool is_accent = false;
        if (accent_tol > 0.0f) {
            const float tol2 = accent_tol * accent_tol;
            int32_t cnt = 0;
            #pragma unroll
            for (int32_t dy = -1; dy <= 1; ++dy) {
                #pragma unroll
                for (int32_t dx = -1; dx <= 1; ++dx) {
                    const float da = s_a[ty + 2 + dy][tx + 2 + dx] - ac;
                    const float db = s_b[ty + 2 + dy][tx + 2 + dx] - bc;
                    if ((da * da + db * db) < tol2) ++cnt;
                }
            }
            if (cnt >= 3) is_accent = true;
        }

        const float ma5 = p5_median5(s_ah[ty    ][tx], s_ah[ty + 1][tx], s_ah[ty + 2][tx],
                                     s_ah[ty + 3][tx], s_ah[ty + 4][tx]);
        const float mb5 = p5_median5(s_bh[ty    ][tx], s_bh[ty + 1][tx], s_bh[ty + 2][tx],
                                     s_bh[ty + 3][tx], s_bh[ty + 4][tx]);
        const float da = ac - ma5;
        const float db = bc - mb5;
        const bool bad5 = !is_accent &&
            (((fabsf(da) > 0.022f) && (da < -0.016f)) || (fabsf(da) > 0.032f) || (fabsf(db) > 0.032f));

        if (bad5 && d_cnt) atomicAdd(&s_hits, 1u);

        const size_t i = static_cast<size_t>(gy) * static_cast<size_t>(W) + static_cast<size_t>(gx);
        const float lc = L1[i];
        const float3 c = p5_oklab_to_lin(lc, bad5 ? ma5 : ac, bad5 ? mb5 : bc);
        if (out_is_linear == 0) {
            d_out_rgb_f32[i * 3u + 0u] = p5_lin_to_srgb_fast(c.x);
            d_out_rgb_f32[i * 3u + 1u] = p5_lin_to_srgb_fast(c.y);
            d_out_rgb_f32[i * 3u + 2u] = p5_lin_to_srgb_fast(c.z);
        } else {
            d_out_rgb_f32[i * 3u + 0u] = c.x;
            d_out_rgb_f32[i * 3u + 1u] = c.y;
            d_out_rgb_f32[i * 3u + 2u] = c.z;
        }
    }

    if (d_cnt) {
        __syncthreads();
        if (tid == 0 && s_hits > 0u) atomicAdd(d_cnt, static_cast<unsigned long long>(s_hits));
    }
}

/* ---- E. SoL TPDF U8 quantizer: exact per-pixel legacy logic with SFU-fast
 * sRGB and __fsqrt_rn IGN inverse-CDF. Fast path packs 4 horizontal pixels
 * per thread into 3 x float4 LDG.E.128 loads and 3 aligned STG.E.32 words. ---- */
static __device__ __forceinline__ uint8_t p5_quant_one_sol(
    float v, int32_t input_is_linear, uint32_t gx, uint32_t gy,
    uint32_t seed, int32_t dither_mode, uint32_t c)
{
    if (input_is_linear) v = p5_lin_to_srgb_fast(v);
    uint8_t q = 0u;
    if (v <= 0.0f) {
        q = 0u;
    } else if (v >= 1.0f) {
        q = 255u;
    } else if (dither_mode == FDIT_DITHER_NONE) {
        q = static_cast<uint8_t>(__float2int_rn(fminf(fmaxf(v * 255.0f, 0.0f), 255.0f)));
    } else {
        float t = 0.0f;
        if (dither_mode == FDIT_DITHER_TPDF_IGN) {
            const float fx = static_cast<float>((gx + ((seed * 13u + c * 101u) & 2047u)) & 8191u);
            const float fy = static_cast<float>((gy + ((seed * 29u + c * 211u) & 2047u)) & 8191u);
            const float u = p5_ign(fx, fy);
            /* Exact inverse-CDF triangular PDF mapping from uniform IGN u in [0,1) -> [-1,+1]. */
            const float orig = u * 2.0f - 1.0f;
            t = copysignf(1.0f - __fsqrt_rn(fmaxf(1.0f - fabsf(orig), 0.0f)), orig);
        } else {
            const uint32_t cs = seed ^ ((c + 1u) * 0xA3C59AC3u);
            const uint2 h = p5_philox2(gx, gy, cs);
            const float u1 = static_cast<float>(h.x >> 8) * (1.0f / 16777216.0f);
            const float u2 = static_cast<float>(h.y >> 8) * (1.0f / 16777216.0f);
            t = u1 - u2; /* Triangular PDF in (-1, +1) LSB */
        }
        const float fv = floorf(v * 255.0f + 0.5f + t);
        q = static_cast<uint8_t>(fminf(fmaxf(fv, 0.0f), 255.0f));
    }
    return q;
}

static __global__ __launch_bounds__(256) void p5_quantize_tpdf_sol_kernel(
    const float* __restrict__ d_in,
    uint8_t* __restrict__ d_out,
    int32_t W,
    int32_t H,
    int32_t input_is_linear,
    int32_t x_off,
    int32_t y_off,
    uint32_t seed,
    int32_t dither_mode)
{
    const int32_t tx = static_cast<int32_t>(threadIdx.x);
    const int32_t ty = static_cast<int32_t>(threadIdx.y);
    const int32_t x0 = (static_cast<int32_t>(blockIdx.x) * 32 + tx) * 4;
    const int32_t y = static_cast<int32_t>(blockIdx.y) * 8 + ty;
    if (x0 >= W || y >= H) return;

    const size_t p3 = (static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x0)) * 3u;
    const float4 v0 = reinterpret_cast<const float4*>(d_in)[(p3 >> 2) + 0u];
    const float4 v1 = reinterpret_cast<const float4*>(d_in)[(p3 >> 2) + 1u];
    const float4 v2 = reinterpret_cast<const float4*>(d_in)[(p3 >> 2) + 2u];

    uint8_t q[12];
    q[0]  = p5_quant_one_sol(p5_clamp01(v0.x), input_is_linear,
               static_cast<uint32_t>(x0 + 0) + static_cast<uint32_t>(x_off),
               static_cast<uint32_t>(y) + static_cast<uint32_t>(y_off), seed, dither_mode, 0u);
    q[1]  = p5_quant_one_sol(p5_clamp01(v0.y), input_is_linear,
               static_cast<uint32_t>(x0 + 0) + static_cast<uint32_t>(x_off),
               static_cast<uint32_t>(y) + static_cast<uint32_t>(y_off), seed, dither_mode, 1u);
    q[2]  = p5_quant_one_sol(p5_clamp01(v0.z), input_is_linear,
               static_cast<uint32_t>(x0 + 0) + static_cast<uint32_t>(x_off),
               static_cast<uint32_t>(y) + static_cast<uint32_t>(y_off), seed, dither_mode, 2u);
    q[3]  = p5_quant_one_sol(p5_clamp01(v0.w), input_is_linear,
               static_cast<uint32_t>(x0 + 1) + static_cast<uint32_t>(x_off),
               static_cast<uint32_t>(y) + static_cast<uint32_t>(y_off), seed, dither_mode, 0u);
    q[4]  = p5_quant_one_sol(p5_clamp01(v1.x), input_is_linear,
               static_cast<uint32_t>(x0 + 1) + static_cast<uint32_t>(x_off),
               static_cast<uint32_t>(y) + static_cast<uint32_t>(y_off), seed, dither_mode, 1u);
    q[5]  = p5_quant_one_sol(p5_clamp01(v1.y), input_is_linear,
               static_cast<uint32_t>(x0 + 1) + static_cast<uint32_t>(x_off),
               static_cast<uint32_t>(y) + static_cast<uint32_t>(y_off), seed, dither_mode, 2u);
    q[6]  = p5_quant_one_sol(p5_clamp01(v1.z), input_is_linear,
               static_cast<uint32_t>(x0 + 2) + static_cast<uint32_t>(x_off),
               static_cast<uint32_t>(y) + static_cast<uint32_t>(y_off), seed, dither_mode, 0u);
    q[7]  = p5_quant_one_sol(p5_clamp01(v1.w), input_is_linear,
               static_cast<uint32_t>(x0 + 2) + static_cast<uint32_t>(x_off),
               static_cast<uint32_t>(y) + static_cast<uint32_t>(y_off), seed, dither_mode, 1u);
    q[8]  = p5_quant_one_sol(p5_clamp01(v2.x), input_is_linear,
               static_cast<uint32_t>(x0 + 2) + static_cast<uint32_t>(x_off),
               static_cast<uint32_t>(y) + static_cast<uint32_t>(y_off), seed, dither_mode, 2u);
    q[9]  = p5_quant_one_sol(p5_clamp01(v2.y), input_is_linear,
               static_cast<uint32_t>(x0 + 3) + static_cast<uint32_t>(x_off),
               static_cast<uint32_t>(y) + static_cast<uint32_t>(y_off), seed, dither_mode, 0u);
    q[10] = p5_quant_one_sol(p5_clamp01(v2.z), input_is_linear,
               static_cast<uint32_t>(x0 + 3) + static_cast<uint32_t>(x_off),
               static_cast<uint32_t>(y) + static_cast<uint32_t>(y_off), seed, dither_mode, 1u);
    q[11] = p5_quant_one_sol(p5_clamp01(v2.w), input_is_linear,
               static_cast<uint32_t>(x0 + 3) + static_cast<uint32_t>(x_off),
               static_cast<uint32_t>(y) + static_cast<uint32_t>(y_off), seed, dither_mode, 2u);

    /* Pack the 12 output bytes into 3 little-endian 32-bit words (STG.E.32 coalesced). */
    const uint32_t w0 = static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 8) |
                        (static_cast<uint32_t>(q[2]) << 16) | (static_cast<uint32_t>(q[3]) << 24);
    const uint32_t w1 = static_cast<uint32_t>(q[4]) | (static_cast<uint32_t>(q[5]) << 8) |
                        (static_cast<uint32_t>(q[6]) << 16) | (static_cast<uint32_t>(q[7]) << 24);
    const uint32_t w2 = static_cast<uint32_t>(q[8]) | (static_cast<uint32_t>(q[9]) << 8) |
                        (static_cast<uint32_t>(q[10]) << 16) | (static_cast<uint32_t>(q[11]) << 24);
    reinterpret_cast<uint32_t*>(d_out)[p3 >> 2] = w0;
    reinterpret_cast<uint32_t*>(d_out)[(p3 >> 2) + 1u] = w1;
    reinterpret_cast<uint32_t*>(d_out)[(p3 >> 2) + 2u] = w2;
}

/* Clean scalar/per-pixel SoL fallback for odd W or unaligned pointers. */
static __global__ __launch_bounds__(256) void p5_quantize_tpdf_scalar_sol_kernel(
    const float* __restrict__ d_in,
    uint8_t* __restrict__ d_out,
    int32_t W,
    int32_t H,
    int32_t input_is_linear,
    int32_t x_off,
    int32_t y_off,
    uint32_t seed,
    int32_t dither_mode)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t y = static_cast<int32_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const size_t p3 = (static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)) * 3u;
    const uint32_t gx = static_cast<uint32_t>(static_cast<int64_t>(x) + static_cast<int64_t>(x_off));
    const uint32_t gy = static_cast<uint32_t>(static_cast<int64_t>(y) + static_cast<int64_t>(y_off));
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        d_out[p3 + static_cast<size_t>(c)] = p5_quant_one_sol(
            p5_clamp01(d_in[p3 + static_cast<size_t>(c)]), input_is_linear,
            gx, gy, seed, dither_mode, static_cast<uint32_t>(c));
    }
}

extern "C" {

FDIT_API void fdit_vae_despike_default_config(FditVaeDespikeConfig* cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->mode                 = FDIT_DESPIKE_ISOLATED_8N;
    cfg->input_is_linear      = 0;
    cfg->dgr_thresh           = 14.0f / 255.0f;
    cfg->dgb_thresh           = 6.0f / 255.0f;
    cfg->emerald_cos_min      = 0.72f;
    cfg->emerald_vec_min      = 0.055f;
    cfg->enable_oklab_impulse = 0;
    cfg->oklab_ab_thresh      = 0.018f;
    cfg->oklab_l_thresh       = 0.055f;
    cfg->lip_guard_a          = 0.058f;
    cfg->neighbor_spread_max  = 0.0f;
    cfg->accent_chroma_tol    = 0.025f;
    cfg->lin_emerald_thresh   = 0.04f;
}

FDIT_API size_t fdit_vae_despike_ws_bytes(int32_t width, int32_t height, int32_t mode) {
    if (width <= 0 || height <= 0 || width > kP5MaxDim || height > kP5MaxDim) return 0u;
    size_t np = 0u;
    if (!p5_safe_mul(static_cast<size_t>(width), static_cast<size_t>(height), np)) return 0u;
    if (mode == FDIT_DESPIKE_ISOLATED_8N) {
        size_t rgb_b = 0u;
        if (!p5_safe_mul(np, 3u * sizeof(float), rgb_b)) return 0u;
        if (rgb_b > (std::numeric_limits<size_t>::max)() - 255u) return 0u;
        return (rgb_b + 255u) & ~static_cast<size_t>(255u);
    }
    if (mode == FDIT_DESPIKE_STAGE0_V4) {
        size_t bytes = 0u;
        /* 7 planar FP32 buffers (L0, a0, b0, L1, a1, b1, b2) + 256 B alignment pad per plane */
        if (!p5_safe_mul(np, 7u * sizeof(float), bytes)) return 0u;
        if (bytes > (std::numeric_limits<size_t>::max)() - 2048u) return 0u;
        return bytes + 2048u;
    }
    return 0u;
}

FDIT_API int32_t fdit_vae_despike_rgb_f32(
    const float* d_in_rgb_f32,
    float* d_out_rgb_f32,
    int32_t width,
    int32_t height,
    const FditVaeDespikeConfig* cfg_in,
    void* d_ws,
    size_t ws_bytes,
    uint64_t* out_replaced_count_host,
    cudaStream_t stream)
{
    try {
        if (!d_in_rgb_f32 || !d_out_rgb_f32 ||
            width <= 0 || height <= 0 || width > kP5MaxDim || height > kP5MaxDim) {
            return FDIT_OPT_ERR_ARG;
        }
        if ((reinterpret_cast<uintptr_t>(d_in_rgb_f32) & 3u) != 0u ||
            (reinterpret_cast<uintptr_t>(d_out_rgb_f32) & 3u) != 0u ||
            (d_ws != nullptr && (reinterpret_cast<uintptr_t>(d_ws) & 15u) != 0u)) {
            return FDIT_OPT_ERR_ARG;
        }
        FditVaeDespikeConfig cfg{};
        fdit_vae_despike_default_config(&cfg);
        if (cfg_in) cfg = *cfg_in;
        if (cfg.mode != FDIT_DESPIKE_ISOLATED_8N && cfg.mode != FDIT_DESPIKE_STAGE0_V4) {
            return FDIT_OPT_ERR_ARG;
        }
        if (!std::isfinite(cfg.dgr_thresh) || !std::isfinite(cfg.dgb_thresh) ||
            !std::isfinite(cfg.emerald_cos_min) || !std::isfinite(cfg.emerald_vec_min) ||
            !std::isfinite(cfg.oklab_ab_thresh) || !std::isfinite(cfg.oklab_l_thresh) ||
            !std::isfinite(cfg.lip_guard_a) || !std::isfinite(cfg.neighbor_spread_max) ||
            !std::isfinite(cfg.accent_chroma_tol) || !std::isfinite(cfg.lin_emerald_thresh)) {
            return FDIT_OPT_ERR_ARG;
        }
        if (cfg.dgr_thresh <= 0.0f || cfg.dgb_thresh < 0.0f ||
            cfg.emerald_vec_min < 0.0f || cfg.oklab_ab_thresh <= 0.0f || cfg.oklab_l_thresh <= 0.0f) {
            return FDIT_OPT_ERR_ARG;
        }

        size_t np = 0u, rgb_bytes = 0u;
        if (!p5_safe_mul(static_cast<size_t>(width), static_cast<size_t>(height), np) ||
            !p5_safe_mul(np, 3u * sizeof(float), rgb_bytes)) {
            return FDIT_OPT_ERR_ARG;
        }
        const bool in_place = (d_in_rgb_f32 == d_out_rgb_f32);
        if (!in_place && p5_ptr_overlap(d_in_rgb_f32, rgb_bytes, d_out_rgb_f32, rgb_bytes)) {
            return FDIT_OPT_ERR_ARG;
        }

        unsigned long long* d_cnt = nullptr;
        void* owned_ws = nullptr;
        /* Dynamic per-call rollback: FDIT_VAE_P5_LEGACY=1 selects the untouched legacy
         * kernel chain; re-read via std::getenv on EVERY call so tests can flip
         * SoL <-> LEGACY in-process (never cached in a static bool). */
        const char* p5_legacy_env = std::getenv("FDIT_VAE_P5_LEGACY");
        const bool p5_legacy = (p5_legacy_env != nullptr && strcmp(p5_legacy_env, "1") == 0);
        struct DevGuard {
            void*& ws;
            unsigned long long*& cnt;
            cudaStream_t s;
            bool need_sync;
            ~DevGuard() {
                if (need_sync && (ws || cnt)) (void)cudaStreamSynchronize(s);
                if (cnt) { cudaFree(cnt); cnt = nullptr; }
                if (ws)  { cudaFree(ws);  ws = nullptr;  }
            }
        } dg{owned_ws, d_cnt, stream, true};

        if (out_replaced_count_host) {
            *out_replaced_count_host = 0u;
            if (cudaMalloc(&d_cnt, sizeof(unsigned long long)) != cudaSuccess) return FDIT_OPT_ERR_OOM;
            if (cudaMemsetAsync(d_cnt, 0, sizeof(unsigned long long), stream) != cudaSuccess) {
                return FDIT_OPT_ERR_CUDA;
            }
        }

        if (cfg.mode == FDIT_DESPIKE_ISOLATED_8N) {
            const float* src_ptr = d_in_rgb_f32;
            if (in_place) {
                /* ALWAYS stage an immutable source snapshot when d_in == d_out so cross-CTA
                 * 1-px halo reads are 100% race-free, bit-exact with out-of-place, and UB-free. */
                if (d_ws) {
                    if (ws_bytes < rgb_bytes) return FDIT_OPT_ERR_ARG;
                    if (p5_ptr_overlap(d_ws, rgb_bytes, d_out_rgb_f32, rgb_bytes)) return FDIT_OPT_ERR_ARG;
                    src_ptr = static_cast<const float*>(d_ws);
                } else {
                    if (cudaMalloc(&owned_ws, rgb_bytes) != cudaSuccess) return FDIT_OPT_ERR_OOM;
                    src_ptr = static_cast<const float*>(owned_ws);
                }
                if (cudaMemcpyAsync(const_cast<float*>(src_ptr), d_in_rgb_f32, rgb_bytes,
                                    cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                    return FDIT_OPT_ERR_CUDA;
                }
            }
            const dim3 block(32u, 8u);
            const dim3 grid(static_cast<uint32_t>((width + 31) / 32),
                            static_cast<uint32_t>((height + 7) / 8));
            p5_despike_isolated_8n_kernel<<<grid, block, 0, stream>>>(
                src_ptr, d_out_rgb_f32, width, height,
                cfg.input_is_linear != 0 ? 1 : 0,
                in_place ? 1 : 0,
                cfg.dgr_thresh, cfg.dgb_thresh,
                cfg.emerald_cos_min, cfg.emerald_vec_min,
                cfg.enable_oklab_impulse != 0 ? 1 : 0,
                cfg.oklab_ab_thresh, cfg.accent_chroma_tol, cfg.lin_emerald_thresh,
                cfg.neighbor_spread_max, d_cnt);
            if (cudaGetLastError() != cudaSuccess) return FDIT_OPT_ERR_CUDA;
        } else {
            /* FDIT_DESPIKE_STAGE0_V4: 3x3 + 3x3 + separable 5x5 Oklab impulse despike
             * with generalized 3x3 chroma-region accent guard (0 dilution on vivid 5x5 accents!). */
            const size_t need = fdit_vae_despike_ws_bytes(width, height, FDIT_DESPIKE_STAGE0_V4);
            if (need == 0u) return FDIT_OPT_ERR_OOM;
            uint8_t* base = nullptr;
            if (d_ws) {
                if (ws_bytes < need) return FDIT_OPT_ERR_ARG;
                if (p5_ptr_overlap(d_ws, need, d_in_rgb_f32, rgb_bytes) ||
                    p5_ptr_overlap(d_ws, need, d_out_rgb_f32, rgb_bytes)) {
                    return FDIT_OPT_ERR_ARG;
                }
                base = static_cast<uint8_t*>(d_ws);
            } else {
                if (cudaMalloc(&owned_ws, need) != cudaSuccess) return FDIT_OPT_ERR_OOM;
                base = static_cast<uint8_t*>(owned_ws);
            }
            const size_t pbytes = (np * sizeof(float) + 255u) & ~static_cast<size_t>(255u);
            float* L0 = reinterpret_cast<float*>(base + 0u * pbytes);
            float* a0 = reinterpret_cast<float*>(base + 1u * pbytes);
            float* b0 = reinterpret_cast<float*>(base + 2u * pbytes);
            float* L1 = reinterpret_cast<float*>(base + 3u * pbytes);
            float* a1 = reinterpret_cast<float*>(base + 4u * pbytes);
            float* b1 = reinterpret_cast<float*>(base + 5u * pbytes);
            float* b2 = reinterpret_cast<float*>(base + 6u * pbytes);

            if (!p5_legacy) {
                /* Wave FD-W32h Speed-of-Light chain: SFU/Halley planar conversion,
                 * SMEM-tiled 32x8 med3 impulse (CTA-reduced counter), and ONE fused
                 * med5-vert-apply + planar->RGB kernel (zero intermediate DRAM). */
                const int32_t lin = cfg.input_is_linear != 0 ? 1 : 0;
                const int32_t planar_fast = ((np & 3u) == 0u &&
                    ((reinterpret_cast<uintptr_t>(d_in_rgb_f32) & 15u) == 0u) &&
                    ((reinterpret_cast<uintptr_t>(L0) & 15u) == 0u) &&
                    ((reinterpret_cast<uintptr_t>(a0) & 15u) == 0u) &&
                    ((reinterpret_cast<uintptr_t>(b0) & 15u) == 0u)) ? 1 : 0;
                const dim3 gplan(static_cast<uint32_t>((np + 1023u) / 1024u));
                p5_rgb_to_oklab_planar_sol_kernel<<<gplan, 256u, 0, stream>>>(
                    d_in_rgb_f32, L0, a0, b0, width, height, lin, planar_fast);
                const dim3 b3(32u, 8u);
                const dim3 g3(static_cast<uint32_t>((width + 31) / 32),
                              static_cast<uint32_t>((height + 7) / 8));
                /* Pass 1: 3x3 Oklab impulse (a*, b* + conditional L*) */
                p5_oklab_med3_impulse_sol_kernel<<<g3, b3, 0, stream>>>(
                    L0, a0, b0, L1, a1, b1, width, height,
                    cfg.oklab_ab_thresh, cfg.oklab_l_thresh, cfg.accent_chroma_tol,
                    cfg.lin_emerald_thresh, 1, d_cnt);
                /* Pass 2: 3x3 adjacent 2-px pair cleanup (thr <= 0.015) */
                const float thr2 = std::min(cfg.oklab_ab_thresh, 0.015f);
                p5_oklab_med3_impulse_sol_kernel<<<g3, b3, 0, stream>>>(
                    L1, a1, b1, nullptr, a0, b0, width, height,
                    thr2, cfg.oklab_l_thresh, cfg.accent_chroma_tol,
                    cfg.lin_emerald_thresh, 0, d_cnt);
                /* Pass 3: fused separable 5x5 vertical apply + planar->RGB (race-free:
                 * reads only ws planes L1/a0/b0 written by passes 1-2). */
                p5_oklab_med5_to_rgb_sol_kernel<<<g3, b3, 0, stream>>>(
                    L1, a0, b0, width, height, cfg.accent_chroma_tol,
                    cfg.input_is_linear != 0 ? 1 : 0, d_out_rgb_f32, d_cnt);
                if (cudaGetLastError() != cudaSuccess) return FDIT_OPT_ERR_CUDA;
                goto p5_done;
            }

            const uint32_t g1d = static_cast<uint32_t>((np + 255u) / 256u);
            const dim3 b2d(16u, 16u);
            const dim3 g2d(static_cast<uint32_t>((width + 15) / 16),
                           static_cast<uint32_t>((height + 15) / 16));
            p5_rgb_to_oklab_planar_kernel<<<g1d, 256u, 0, stream>>>(
                d_in_rgb_f32, L0, a0, b0, width, height, cfg.input_is_linear != 0 ? 1 : 0);
            /* Pass 1: 3x3 Oklab impulse (a*, b* + conditional L*) */
            p5_oklab_med3_impulse_kernel<<<g2d, b2d, 0, stream>>>(
                L0, a0, b0, L1, a1, b1, width, height,
                cfg.oklab_ab_thresh, cfg.oklab_l_thresh, cfg.accent_chroma_tol,
                cfg.lin_emerald_thresh, 1, d_cnt);
            /* Pass 2: 3x3 adjacent 2-px pair cleanup (thr <= 0.015) */
            const float thr2 = std::min(cfg.oklab_ab_thresh, 0.015f);
            p5_oklab_med3_impulse_kernel<<<g2d, b2d, 0, stream>>>(
                L1, a1, b1, nullptr, a0, b0, width, height,
                thr2, cfg.oklab_l_thresh, cfg.accent_chroma_tol,
                cfg.lin_emerald_thresh, 0, d_cnt);
            /* Pass 3: separable 5x5 targeted emerald/chroma clump cleanup (non-aliasing L0, b2!) */
            p5_med5_horiz_kernel<<<g2d, b2d, 0, stream>>>(a0, a1, width, height);
            p5_med5_horiz_kernel<<<g2d, b2d, 0, stream>>>(b0, b1, width, height);
            p5_oklab_med5_vert_apply_kernel<<<g2d, b2d, 0, stream>>>(
                a0, b0, a1, b1, L0, b2, width, height, cfg.accent_chroma_tol, d_cnt);
            p5_oklab_planar_to_rgb_kernel<<<g1d, 256u, 0, stream>>>(
                L1, L0, b2, d_out_rgb_f32, width, height, cfg.input_is_linear != 0 ? 1 : 0);
            if (cudaGetLastError() != cudaSuccess) return FDIT_OPT_ERR_CUDA;
        }

p5_done:

        if (out_replaced_count_host) {
            unsigned long long h_cnt = 0ULL;
            if (cudaMemcpyAsync(&h_cnt, d_cnt, sizeof(unsigned long long),
                                cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                cudaStreamSynchronize(stream) != cudaSuccess) {
                return FDIT_OPT_ERR_CUDA;
            }
            *out_replaced_count_host = static_cast<uint64_t>(h_cnt);
            dg.need_sync = false;
        } else if (owned_ws) {
            if (cudaStreamSynchronize(stream) != cudaSuccess) return FDIT_OPT_ERR_CUDA;
            dg.need_sync = false;
        } else {
            dg.need_sync = false; /* CUDA-Graph capture-safe zero-sync path! */
        }
        return FDIT_OPT_OK;
    } catch (const std::bad_alloc&) {
        return FDIT_OPT_ERR_OOM;
    } catch (...) {
        return FDIT_OPT_ERR_INTERNAL;
    }
}

FDIT_API int32_t fdit_flux2_vae_set_despike(
    FditFlux2Vae* vae,
    int32_t enable,
    const FditVaeDespikeConfig* cfg)
{
    if (!vae) return FDIT_OPT_ERR_ARG;
    FditVaeDespikeConfig next{};
    fdit_vae_despike_default_config(&next);
    if (cfg) {
        if (cfg->mode != FDIT_DESPIKE_ISOLATED_8N && cfg->mode != FDIT_DESPIKE_STAGE0_V4) {
            return FDIT_OPT_ERR_ARG;
        }
        if (!std::isfinite(cfg->dgr_thresh) || cfg->dgr_thresh <= 0.0f ||
            !std::isfinite(cfg->dgb_thresh) || cfg->dgb_thresh < 0.0f ||
            !std::isfinite(cfg->emerald_cos_min) || !std::isfinite(cfg->emerald_vec_min) ||
            cfg->emerald_vec_min < 0.0f ||
            !std::isfinite(cfg->oklab_ab_thresh) || cfg->oklab_ab_thresh <= 0.0f ||
            !std::isfinite(cfg->oklab_l_thresh) || cfg->oklab_l_thresh <= 0.0f ||
            !std::isfinite(cfg->lip_guard_a) || !std::isfinite(cfg->neighbor_spread_max) ||
            !std::isfinite(cfg->accent_chroma_tol) || !std::isfinite(cfg->lin_emerald_thresh)) {
            return FDIT_OPT_ERR_ARG;
        }
        next = *cfg;
    }
    vae->despike_cfg = next;
    vae->despike_enable = (enable != 0) ? 1 : 0;
    vae->free_tile_graphs(); /* W-4: config change invalidates cached 2K/4K tile graphs */
    return FDIT_OPT_OK;
}

FDIT_API int32_t fdit_flux2_vae_get_despike(const FditFlux2Vae* vae) {
    if (!vae) return FDIT_OPT_ERR_ARG;
    return vae->despike_enable ? 1 : 0;
}

FDIT_API int32_t fdit_quantize_rgb_f32_to_u8_tpdf(
    const float* d_in_rgb_f32,
    uint8_t* d_out_rgb_u8,
    int32_t width,
    int32_t height,
    int32_t input_is_linear,
    int32_t x_offset,
    int32_t y_offset,
    uint32_t seed,
    int32_t dither_mode,
    cudaStream_t stream)
{
    try {
        if (!d_in_rgb_f32 || !d_out_rgb_u8 ||
            (reinterpret_cast<uintptr_t>(d_in_rgb_f32) & 3u) != 0u ||
            width <= 0 || height <= 0 || width > kP5MaxDim || height > kP5MaxDim) {
            return FDIT_OPT_ERR_ARG;
        }
        if (dither_mode != FDIT_DITHER_TPDF_PHILOX &&
            dither_mode != FDIT_DITHER_TPDF_IGN &&
            dither_mode != FDIT_DITHER_NONE) {
            return FDIT_OPT_ERR_ARG;
        }
        size_t np = 0u, in_bytes = 0u, out_bytes = 0u;
        if (!p5_safe_mul(static_cast<size_t>(width), static_cast<size_t>(height), np) ||
            !p5_safe_mul(np, 3u * sizeof(float), in_bytes) ||
            !p5_safe_mul(np, 3u, out_bytes)) {
            return FDIT_OPT_ERR_ARG;
        }
        if (p5_ptr_overlap(d_in_rgb_f32, in_bytes, d_out_rgb_u8, out_bytes)) {
            return FDIT_OPT_ERR_ARG;
        }
        /* Dynamic per-call rollback: FDIT_VAE_P5_LEGACY=1 selects the untouched legacy
         * quantize kernel; re-read via std::getenv on EVERY call (never cached). */
        const char* p5_legacy_env = std::getenv("FDIT_VAE_P5_LEGACY");
        const bool p5_legacy = (p5_legacy_env != nullptr && strcmp(p5_legacy_env, "1") == 0);
        if (!p5_legacy) {
            const int32_t lin = input_is_linear != 0 ? 1 : 0;
            if ((width & 3) == 0 &&
                ((reinterpret_cast<uintptr_t>(d_in_rgb_f32) & 15u) == 0u) &&
                ((reinterpret_cast<uintptr_t>(d_out_rgb_u8) & 3u) == 0u)) {
                const dim3 block(32u, 8u);
                const dim3 grid(static_cast<uint32_t>((width + 127) / 128),
                                static_cast<uint32_t>((height + 7) / 8));
                p5_quantize_tpdf_sol_kernel<<<grid, block, 0, stream>>>(
                    d_in_rgb_f32, d_out_rgb_u8, width, height,
                    lin, x_offset, y_offset, seed, dither_mode);
            } else {
                const dim3 block(32u, 8u);
                const dim3 grid(static_cast<uint32_t>((width + 31) / 32),
                                static_cast<uint32_t>((height + 7) / 8));
                p5_quantize_tpdf_scalar_sol_kernel<<<grid, block, 0, stream>>>(
                    d_in_rgb_f32, d_out_rgb_u8, width, height,
                    lin, x_offset, y_offset, seed, dither_mode);
            }
            return (cudaGetLastError() == cudaSuccess) ? FDIT_OPT_OK : FDIT_OPT_ERR_CUDA;
        }
        const dim3 block(32u, 8u);
        const dim3 grid(static_cast<uint32_t>((width + 31) / 32),
                        static_cast<uint32_t>((height + 7) / 8));
        p5_quantize_tpdf_kernel<<<grid, block, 0, stream>>>(
            d_in_rgb_f32, d_out_rgb_u8, width, height,
            input_is_linear != 0 ? 1 : 0,
            x_offset, y_offset, seed, dither_mode);
        return (cudaGetLastError() == cudaSuccess) ? FDIT_OPT_OK : FDIT_OPT_ERR_CUDA;
    } catch (...) {
        return FDIT_OPT_ERR_INTERNAL;
    }
}

} /* extern "C" */
