/*
 * Ferrite-DiT Wave FD-W7a2 — Native Zero-cuDNN Z-Image-Turbo / Base / Edit 6B S3-DiT Engine.
 * Tongyi-MAI Apache-2.0. Exact verified ComfyUI NextDiT math (see fdit_zimage.h).
 *
 * Zero PyTorch / zero cuDNN / zero Python at runtime: reuses fdit_sage_attn (INT8 Sage-2),
 * fdit_nvfp4 (W4A4 E2M1 + UE4M3 g16), fdit_int8_gemm / fdit_bf16_gemm (cuBLASLt IMMA),
 * fdit_convrot_fwht256 (Regular Hadamard ConvRot un-rotation), fdit_qwen3_te caption features
 * (extract_layers={35}, cap_feat_dim=2560) and the 16-ch VAE decoder.
 *
 * Dual safetensors loader: auto-detects BOTH the ComfyUI single-file `[model.diffusion_model.]`
 * layout AND the Diffusers `all_x_embedder.*` / `to_q,to_k,to_v` concat layout; supports BF16 +
 * quantized NVFP4 / W4A8 / INT8-ConvRot weights (dequantized to resident BF16 at load time) with
 * Linux `madvise(MADV_DONTNEED)` page-cache release after resident upload.
 */

#include "ferrite_dit_api.h"
#include "fdit_zimage.h"
#include "fdit_safetensors.hpp"

#ifdef __linux__
  #include <sys/mman.h>
  #include <unistd.h>
#endif

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <chrono>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

/* Device-visible scalar helpers (constexpr ARRAYS are not reliably visible in nvcc
 * device code; scalars/switches are). 3D RoPE axes_dims=[32,48,48], E2M1 magnitude LUT. */
__device__ __forceinline__ int32_t zi_axis_off(int32_t a) { return (a == 0) ? 0 : ((a == 1) ? 32 : 80); }
__device__ __forceinline__ int32_t zi_axis_dim(int32_t a) { return (a == 0) ? 32 : ((a == 1) ? 48 : 48); }
__device__ __forceinline__ float zi_e2m1_val(uint8_t nib) {
    switch (nib & 7u) {
        case 0u: return 0.0f; case 1u: return 0.5f; case 2u: return 1.0f; case 3u: return 1.5f;
        case 4u: return 2.0f; case 5u: return 3.0f; case 6u: return 4.0f;
        default: return 6.0f;
    }
}

/* ---- Verified architecture constants (Tongyi-MAI/Z-Image-Turbo / ComfyUI NextDiT) ---- */
constexpr int32_t kDim        = 3840;   /* model dim */
constexpr int32_t kNLayers    = 30;     /* main modulated layers */
constexpr int32_t kNRefiner   = 2;      /* noise_refiner[0..1] + context_refiner[0..1] */
constexpr int32_t kNHeads     = 30;     /* n_heads == n_kv_heads */
constexpr int32_t kHeadDim    = 128;    /* 30 * 128 == 3840 */
constexpr int32_t kInCh       = 16;     /* 16-ch VAE latent channels */
constexpr int32_t kPatch      = 2;      /* patch_size 2 -> token dim 4*16 = 64 */
constexpr int32_t kTokDim     = kInCh * kPatch * kPatch; /* 64 */
constexpr int32_t kCapDim     = 2560;   /* cap_feat_dim (Qwen3 TE extract_layers={35}) */
constexpr int32_t kMlpH       = 10240;  /* SwiGLU hidden_dim */
constexpr float   kNormEps    = 1e-5f;  /* norm_eps */
constexpr int32_t kFreqDim    = 256;    /* sinusoidal freq_dim */
constexpr float   kMaxPeriod  = 10000.0f;
constexpr float   kRopeTheta  = 256.0f; /* rope_theta */
constexpr float   kShiftDef   = 3.0f;   /* static RF shift */
constexpr int32_t kPadMult    = 32;     /* right-pad tokens to multiples of 32 */

constexpr size_t kLtWsBytes = 32u << 20; /* 32 MiB cuBLASLt workspace */

/* Linear upload formats (stats only — everything dequantizes to resident BF16). */
enum ZiFmt : int32_t { kFmtBF16 = 0, kFmtNVFP4 = 1, kFmtW4A8 = 2, kFmtINT8 = 3 };

struct ZiLinear {
    void*    dev_w    = nullptr;  /* BF16 [N,K] | INT8 [N,K] | packed U8 [N,K/2] row-major */
    void*    dev_bias = nullptr;  /* BF16 [N] or NULL */
    void*    dev_scale = nullptr; /* INT8: F32 [N] row scales; NVFP4: swizzled UE4M3 bscale */
    float    tscale   = 1.0f;     /* NVFP4 global tensor scale (host scalar, folded into GEMM alpha) */
    int32_t  convrot  = 0;        /* INT8 ConvRot: online FWHT-256 activation rotation + INT8 quant */
    int32_t  N = 0, K = 0;
    int32_t  fmt = kFmtBF16;
};

struct ZiBlock {
    ZiLinear adaLN;      /* [15360, 256] + bias (modulated blocks only) */
    ZiLinear qkv;        /* [3*3840, 3840] + bias (concat to_q|to_k|to_v or qkv) */
    ZiLinear qkv_q, qkv_k, qkv_v; /* separate quantized to_q/to_k/to_v trio (NVFP4 tscale mismatch) */
    int32_t  qkv_trio = 0;        /* 1 when b.qkv is empty and the trio drives the QKV GEMMs */
    ZiLinear norm_q;     /* [128] per-head RMSNorm weight on Q (or NULL) */
    ZiLinear norm_k;     /* [128] per-head RMSNorm weight on K (or NULL) */
    ZiLinear out;        /* [3840, 3840] + bias (to_out) */
    ZiLinear w1, w2, w3; /* SwiGLU FFN: w2(silu(w1(x)) * w3(x)), no bias */
    ZiLinear n1, n2, f1, f2; /* sandwich norms: attn_norm1/2 + ffn_norm1/2 */
    int32_t  modulated = 1;
};

} /* anonymous namespace */

/* Global-scope definition matching the header's `typedef struct fdit_zimage fdit_zimage_t`. */
struct fdit_zimage {
    fdit::MappedFile          mmap_file;
    uint64_t                  data_base_off = 0;
    std::unordered_map<std::string, fdit::StTensorInfo> st_map;

    int32_t fmt        = 0;   /* 0 ComfyUI single-file, 1 Diffusers */
    int32_t variant    = 0;   /* 0 Turbo, 1 Base, 2 Edit */
    int32_t n_layers   = kNLayers;
    int32_t n_refiner  = kNRefiner;
    int32_t attn_mode  = FDIT_ZI_ATTN_SAGE_INT8;
    float   shift      = kShiftDef;
    int32_t steps      = 8;
    float   cfg_scale  = 1.0f;

    /* Resident BF16 weights. */
    ZiLinear x_embed;      /* [3840, 64] (+bias) patch embedder */
    ZiLinear cap_norm;     /* [2560] RMSNorm weight (cap_embedder.norm) */
    ZiLinear cap_lin;      /* [3840, 2560] + bias */
    ZiLinear t_mlp0;       /* [1024, 256] + bias */
    ZiLinear t_mlp2;       /* [256, 1024] + bias */
    ZiLinear final_adaLN;  /* [3840, 256] + bias (HAS SiLU!) */
    ZiLinear final_lin;    /* [64, 3840] + bias */
    ZiLinear cap_pad_tok;  /* [3840] or zero */
    ZiLinear x_pad_tok;    /* [3840] or zero */
    std::vector<ZiBlock> blocks;     /* noise_refiner[0..1] + layers[0..29] (modulated) */
    std::vector<ZiBlock> ctx_blocks; /* context_refiner[0..1] (unmodulated) */

    int32_t bf16_linears = 0, nvfp4_linears = 0, w4a8_linears = 0, int8_linears = 0;

    /* Runtime handles / scratch. */
    cublasLtHandle_t lt = nullptr;
    void*     lt_ws = nullptr;
    size_t    lt_ws_bytes = 0;
    cudaStream_t stream = nullptr;      /* internal default stream handle (0 = legacy) */

    /* Activation scratch (grown on demand in forward). */
    void* d_cap_in   = nullptr; size_t cap_in_cap   = 0;  /* [cap_len, 2560] BF16 */
    void* d_cap_ref  = nullptr; size_t cap_ref_cap  = 0;  /* [cap_pad, 3840] BF16 */
    void* d_x_tok    = nullptr; size_t x_tok_cap    = 0;  /* [x_pad, 3840] BF16 */
    void* d_seq      = nullptr; size_t seq_cap      = 0;  /* [Ntot, 3840] BF16 */
    void* d_pos      = nullptr; size_t pos_cap      = 0;  /* [Ntot, 3] F32 */
    void* d_qkv      = nullptr; size_t qkv_cap      = 0;  /* [Ntot, 3*3840] BF16 */
    void* d_attn_out = nullptr; size_t attn_cap     = 0;  /* [Ntot, 3840] BF16 */
    void* d_gu       = nullptr; size_t gu_cap       = 0;  /* [Ntot, 2*10240] BF16 */
    void* d_tmp      = nullptr; size_t tmp_cap      = 0;  /* general [M, K] BF16 scratch */
    void* d_tmp2     = nullptr; size_t tmp2_cap     = 0;
    void* d_trio     = nullptr; size_t trio_cap     = 0;  /* [M, 3*3840] BF16 trio-QKV GEMM scratch */
    void* d_c        = nullptr; size_t c_cap      = 0;   /* [256] BF16 timestep embedding c */
    void* d_f32      = nullptr; size_t f32_cap      = 0;  /* F32 scratch (dequant / vel) */
    void* d_attn_ws  = nullptr; size_t attn_ws_bytes = 0;
    void* d_latent   = nullptr; size_t latent_cap   = 0;  /* [16, h, w] F32 */
    void* d_vel_bf16 = nullptr; size_t vel_cap      = 0;  /* [16, h, w] BF16 */
    void* d_vel_f32  = nullptr; size_t vel32_cap    = 0;  /* [16, h, w] F32 velocity */
    void* d_vel_u    = nullptr; size_t velu_cap     = 0;  /* [16, h, w] F32 CFG-uncond velocity */
    void* d_zero_cap = nullptr; size_t zero_cap_cap = 0;  /* [cap_len, kCapDim] BF16 CFG zero-caption */

    /* Resident quantized-GEMM scratch (INT8 ConvRot IMMA + NVFP4 block-scaled TC). */
    void*   d_xq_i8  = nullptr; size_t xq_cap       = 0;  /* [M, K] INT8 rotated act quant */
    void*   d_xsc    = nullptr; size_t xsc_cap      = 0;  /* [M] F32 per-token act scales */
    void*   d_i32_acc = nullptr; size_t i32_cap     = 0;  /* [M, N] INT32 cuBLASLt IMMA accumulator */
    void*   d_xq_u8  = nullptr; size_t xqu_cap      = 0;  /* [pad128(M), K/2] packed E2M1 act */
    void*   d_nv_bs  = nullptr; size_t nvbs_cap     = 0;  /* swizzled UE4M3 act block scales */
    float*  d_nv_ts  = nullptr;                    /* [1] F32 dynamic act tensor scale (device) */
    float*  d_nv_ab  = nullptr;                    /* [2] F32 device alpha/beta for cuBLASLt */
    void*   d_fbtile = nullptr; size_t fbt_cap      = 0;  /* sm_86 NVFP4 fallback: dequant tile */
    void*   d_fbout  = nullptr; size_t fbout_cap    = 0;  /* sm_86 NVFP4 fallback: tile GEMM out */
    int32_t native_nvfp4 = 0;                      /* 1 when cc >= 120 FP4 Tensor Cores active */

    FditFlux2Vae* vae = nullptr;

    double load_ms = 0.0, fwd_ms = 0.0, sample_ms = 0.0, decode_ms = 0.0;
    int32_t is_loaded = 0;
};

namespace {

/* ------------------------------------------------------------------ */
/* Small elementwise / norm kernels (all capture-safe, stream-launched). */
/* ------------------------------------------------------------------ */

__global__ void zi_rmsnorm_rows_bf16(
    const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ w, int32_t M, int32_t D, float eps)
{
    const int32_t row = blockIdx.x;
    if (row >= M) return;
    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * D;
    float ss = 0.0f;
    for (int32_t i = threadIdx.x; i < D; i += blockDim.x) {
        float v = __bfloat162float(xr[i]);
        ss += v * v;
    }
    /* Block reduction. */
    __shared__ float red[32];
    for (int32_t off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = (threadIdx.x < (blockDim.x + 31) / 32) ? red[threadIdx.x] : 0.0f;
        for (int32_t off = 16; off > 0; off >>= 1) t += __shfl_down_sync(0xffffffffu, t, off);
        if (threadIdx.x == 0) red[0] = t;
    }
    __syncthreads();
    const float inv = rsqrtf(red[0] / static_cast<float>(D) + eps);
    for (int32_t i = threadIdx.x; i < D; i += blockDim.x) {
        float v = __bfloat162float(xr[i]) * inv;
        if (w != nullptr) v *= __bfloat162float(w[i]);
        y[static_cast<size_t>(row) * D + i] = __float2bfloat16_rn(v);
    }
}

/* LayerNorm row (optional affine w/b) fused with *(1+scale) modulation span. */
__global__ void zi_ln_mod_bf16(
    const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ b,
    const __nv_bfloat16* __restrict__ mod_scale, int32_t M, int32_t D, float eps)
{
    const int32_t row = blockIdx.x;
    if (row >= M) return;
    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * D;
    float ss = 0.0f;
    for (int32_t i = threadIdx.x; i < D; i += blockDim.x) {
        float v = __bfloat162float(xr[i]);
        ss += v; /* MEAN pass sums v (NOT v*v!) */
    }
    __shared__ float red[32];
    /* FD-W29f WAR-race fix: the variance reduction gets its OWN disjoint
     * slots red_var[0..31] so Warp 0 never clobbers red[0] (the mean
     * broadcast) while other warps are still reading it. Zero extra
     * barriers, bit-exact FP32 accumulation order. */
    __shared__ float red_var[32];
    for (int32_t off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = (threadIdx.x < (blockDim.x + 31) / 32) ? red[threadIdx.x] : 0.0f;
        for (int32_t off = 16; off > 0; off >>= 1) t += __shfl_down_sync(0xffffffffu, t, off);
        if (threadIdx.x == 0) red[0] = t;
    }
    __syncthreads();
    const float mean = red[0] / static_cast<float>(D);
    /* Second pass for variance. */
    float vs = 0.0f;
    for (int32_t i = threadIdx.x; i < D; i += blockDim.x) {
        float v = __bfloat162float(xr[i]) - mean;
        vs += v * v;
    }
    for (int32_t off = 16; off > 0; off >>= 1) vs += __shfl_down_sync(0xffffffffu, vs, off);
    if ((threadIdx.x & 31) == 0) red_var[threadIdx.x >> 5] = vs;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = (threadIdx.x < (blockDim.x + 31) / 32) ? red_var[threadIdx.x] : 0.0f;
        for (int32_t off = 16; off > 0; off >>= 1) t += __shfl_down_sync(0xffffffffu, t, off);
        if (threadIdx.x == 0) red_var[0] = t;
    }
    __syncthreads();
    const float inv = rsqrtf(red_var[0] / static_cast<float>(D) + eps);
    for (int32_t i = threadIdx.x; i < D; i += blockDim.x) {
        float v = (__bfloat162float(xr[i]) - mean) * inv;
        if (w != nullptr) v = v * __bfloat162float(w[i]) + (b != nullptr ? __bfloat162float(b[i]) : 0.0f);
        if (mod_scale != nullptr) v *= (1.0f + __bfloat162float(mod_scale[i]));
        y[static_cast<size_t>(row) * D + i] = __float2bfloat16_rn(v);
    }
}

/* RMSNorm(D, eps) * weight * optional (1+mod_scale) modulation span — Z-Image block
 * sandwich norms are RMSNorm(3840, 1e-5), NOT LayerNorm. */
__global__ void zi_rmsnorm_mod_bf16(
    const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ mod_scale,
    int32_t M, int32_t D, float eps)
{
    const int32_t row = blockIdx.x;
    if (row >= M) return;
    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * D;
    float ss = 0.0f;
    for (int32_t i = threadIdx.x; i < D; i += blockDim.x) {
        float v = __bfloat162float(xr[i]);
        ss += v * v;
    }
    __shared__ float red[32];
    for (int32_t off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = (threadIdx.x < (blockDim.x + 31) / 32) ? red[threadIdx.x] : 0.0f;
        for (int32_t off = 16; off > 0; off >>= 1) t += __shfl_down_sync(0xffffffffu, t, off);
        if (threadIdx.x == 0) red[0] = t;
    }
    __syncthreads();
    const float inv = rsqrtf(red[0] / static_cast<float>(D) + eps);
    for (int32_t i = threadIdx.x; i < D; i += blockDim.x) {
        float v = __bfloat162float(xr[i]) * inv;
        if (w != nullptr) v *= __bfloat162float(w[i]);
        if (mod_scale != nullptr) v *= (1.0f + __bfloat162float(mod_scale[i]));
        y[static_cast<size_t>(row) * D + i] = __float2bfloat16_rn(v);
    }
}

/* In-place per-head RMSNorm(128, eps)*w on the Q and K spans of fused qkv [N, 3*H*128]. */
__global__ void zi_qk_headnorm_rope3d_bf16(
    __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ wq, const __nv_bfloat16* __restrict__ wk,
    const float* __restrict__ pos3, int32_t N, int32_t H, float eps, float log2_theta)
{
    /* One block per (token, head); 64 threads handle the 64 rotation pairs. */
    const int32_t tok = blockIdx.x;
    const int32_t head = blockIdx.y;
    if (tok >= N) return;
    const int32_t lane = threadIdx.x; /* 0..63 -> pair index */
    __shared__ float red[2];

    const size_t base_q = static_cast<size_t>(tok) * (3 * H * kHeadDim) + head * kHeadDim;
    const size_t base_k = base_q + H * kHeadDim;

    /* ---- RMSNorm Q ---- */
    {
        const __nv_bfloat16* p = qkv + base_q;
        float ss = 0.0f;
        for (int32_t i = lane; i < kHeadDim; i += 64) { float v = __bfloat162float(p[i]); ss += v * v; }
        for (int32_t off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
        if ((lane & 31) == 0) red[lane >> 5] = ss;
        __syncthreads();
        if (lane == 0) { float t = red[0] + red[1]; red[0] = rsqrtf(t / kHeadDim + eps); }
        __syncthreads();
        const float inv = red[0];
        for (int32_t i = lane; i < kHeadDim; i += 64) {
            float v = __bfloat162float(p[i]) * inv;
            if (wq != nullptr) v *= __bfloat162float(wq[i]);
            qkv[base_q + i] = __float2bfloat16_rn(v);
        }
    }
    __syncthreads();
    /* ---- RMSNorm K ---- */
    {
        const __nv_bfloat16* p = qkv + base_k;
        float ss = 0.0f;
        for (int32_t i = lane; i < kHeadDim; i += 64) { float v = __bfloat162float(p[i]); ss += v * v; }
        for (int32_t off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
        if ((lane & 31) == 0) red[lane >> 5] = ss;
        __syncthreads();
        if (lane == 0) { float t = red[0] + red[1]; red[0] = rsqrtf(t / kHeadDim + eps); }
        __syncthreads();
        const float inv = red[0];
        for (int32_t i = lane; i < kHeadDim; i += 64) {
            float v = __bfloat162float(p[i]) * inv;
            if (wk != nullptr) v *= __bfloat162float(wk[i]);
            qkv[base_k + i] = __float2bfloat16_rn(v);
        }
    }
    __syncthreads();

    /* ---- 3D RoPE axes_dims=[32,48,48], theta=256: pairs within each axis segment. ---- */
    const float p0 = pos3[tok * 3 + 0];
    const float p1 = pos3[tok * 3 + 1];
    const float p2 = pos3[tok * 3 + 2];
    for (int32_t pair = lane; pair < kHeadDim / 2; pair += 64) {
        int32_t axis = 0, off = 0, dim = 0;
        int32_t rem = pair * 2;
        if (rem < zi_axis_off(1)) { axis = 0; }
        else if (rem < zi_axis_off(2)) { axis = 1; }
        else { axis = 2; }
        off = zi_axis_off(axis); dim = zi_axis_dim(axis);
        const int32_t li = rem - off;          /* local index within axis segment */
        const int32_t fi = li >> 1;            /* freq index */
        /* exp2f form of theta^(-2*fi/dim) (no powf spill -> STACK:0). */
        const float inv_freq = exp2f((-2.0f * static_cast<float>(fi) / static_cast<float>(dim)) * log2_theta);
        const float pos = (axis == 0) ? p0 : ((axis == 1) ? p1 : p2);
        const float ang = pos * inv_freq;
        float c = 0.0f, s = 0.0f;
        __sincosf(ang, &s, &c); /* fast intrinsic: no libdevice spill -> STACK:0 */
        /* Pair start INSIDE the axis segment (off + local pair) — without `off` the
         * axis-1/2 spans would race over elements 0..47 and leave 48..127 unrotated! */
        const int32_t base = off + (li & ~1);
        for (int32_t span = 0; span < 2; ++span) {
            const size_t bq = base_q + (span == 0 ? 0 : H * kHeadDim);
            __nv_bfloat16* p = qkv + bq;
            const float x0 = __bfloat162float(p[base]);
            const float x1 = __bfloat162float(p[base + 1]);
            p[base]     = __float2bfloat16_rn(x0 * c - x1 * s);
            p[base + 1] = __float2bfloat16_rn(x0 * s + x1 * c);
        }
    }
}

/* silu(gate)*up elementwise (gate half overwritten in place). */
__global__ void zi_silu_mul_kernel(__nv_bfloat16* __restrict__ gu, const __nv_bfloat16* __restrict__ up_half,
                                   int32_t M, int32_t H) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int64_t>(M) * H) return;
    const float g = __bfloat162float(gu[idx]);
    const float u = __bfloat162float(up_half[idx]);
    gu[idx] = __float2bfloat16_rn(g / (1.0f + expf(-g)) * u);
}

/* Broadcast pad-token rows kernel (rows x D). */
__global__ void zi_broadcast_pad_kernel(__nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ tok,
                                        int32_t rows, int32_t D) {
    const int32_t row = blockIdx.x;
    if (row >= rows) return;
    for (int32_t i = threadIdx.x; i < D; i += blockDim.x) {
        dst[static_cast<size_t>(row) * D + i] = tok[i];
    }
}

/* x += tanh(gate) * y over rows*D elements (gate broadcast per column). */
__global__ void zi_tanh_gate_add_bf16(
    __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ gate, int32_t rows, int32_t D)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(rows) * D;
    if (idx >= total) return;
    const int32_t col = static_cast<int32_t>(idx % D);
    /* NULL gate (unmodulated blocks) => identity gate tanh(0)->1 semantics: x += y. */
    const float g = (gate != nullptr) ? tanhf(__bfloat162float(gate[col])) : 1.0f;
    x[idx] = __float2bfloat16_rn(__bfloat162float(x[idx]) + g * __bfloat162float(y[idx]));
}

/* Channel-innermost patchify: latent F32 [16, h, w] -> tokens BF16 [Nx, 64],
 * tok[n=(py*W2+px), (ply*2+plx)*16 + c] = latent[c, py*2+ply, px*2+plx]. */
__global__ void zi_patchify_f32_bf16(
    const float* __restrict__ lat, __nv_bfloat16* __restrict__ tok,
    int32_t h, int32_t w)
{
    const int32_t W2 = w / kPatch;
    const int32_t n = blockIdx.x;             /* token index py*W2 + px */
    if (n >= (h / kPatch) * W2) return;
    const int32_t py = n / W2, px = n % W2;
    for (int32_t j = threadIdx.x; j < kTokDim; j += blockDim.x) {
        const int32_t ply = j / (kInCh * kPatch);      /* 0..1 */
        const int32_t rem = j % (kInCh * kPatch);
        const int32_t plx = rem / kInCh;               /* 0..1 */
        const int32_t c   = rem % kInCh;
        const float v = lat[(static_cast<size_t>(c) * h + (py * kPatch + ply)) * w + (px * kPatch + plx)];
        tok[static_cast<size_t>(n) * kTokDim + j] = __float2bfloat16_rn(v);
    }
}

/* NEGATED unpatchify: out BF16 [Nx, 64] -> vel F32 [16, h, w], v = -out. */
__global__ void zi_unpatchify_negate_bf16_f32(
    const __nv_bfloat16* __restrict__ out, float* __restrict__ vel,
    int32_t h, int32_t w)
{
    const int32_t W2 = w / kPatch;
    const int32_t n = blockIdx.x;
    if (n >= (h / kPatch) * W2) return;
    const int32_t py = n / W2, px = n % W2;
    for (int32_t j = threadIdx.x; j < kTokDim; j += blockDim.x) {
        const int32_t ply = j / (kInCh * kPatch);
        const int32_t rem = j % (kInCh * kPatch);
        const int32_t plx = rem / kInCh;
        const int32_t c   = rem % kInCh;
        const float v = -__bfloat162float(out[static_cast<size_t>(n) * kTokDim + j]);
        vel[(static_cast<size_t>(c) * h + (py * kPatch + ply)) * w + (px * kPatch + plx)] = v;
    }
}

/* RF Euler step: x[i] += dt * v[i] (F32, capture-safe). */
__global__ void zi_euler_f32(float* __restrict__ x, const float* __restrict__ v, float dt, int64_t n) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    x[idx] += dt * v[idx];
}

/* CFG blend: v = uncond + s*(cond - uncond) (F32). */
__global__ void zi_cfg_blend_f32(float* __restrict__ v, const float* __restrict__ v_uncond, float s, int64_t n) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    v[idx] = v_uncond[idx] + s * (v[idx] - v_uncond[idx]);
}

/* ---- Dequant kernels (load-time, quantized -> resident BF16) ---- */

__device__ __forceinline__ float zi_ue4m3_decode(uint8_t u) {
    __nv_fp8_storage_t st = static_cast<__nv_fp8_storage_t>(u);
    __half_raw hr = __nv_cvt_fp8_to_halfraw(st, __NV_E4M3);
    return __half2float(hr);
}

/* cuBLASLt 32x4x4 (128x4 tile) block-scale swizzle index (mirrors fdit_nvfp4.cu). */
__device__ __forceinline__ size_t zi_swizzle_idx(int32_t r, int32_t c, int32_t n_col_blocks) {
    size_t rb = static_cast<size_t>(r >> 7), r_in = static_cast<size_t>(r & 127);
    size_t cb = static_cast<size_t>(c >> 2), c_in = static_cast<size_t>(c & 3);
    size_t r_sub = r_in >> 5, r_lane = r_in & 31;
    size_t blk = rb * static_cast<size_t>(n_col_blocks) + cb;
    return (blk << 9) + (r_lane << 4) + (r_sub << 2) + c_in;
}

/* INT8 ConvRot: w_f32[n,k] = q[n,k] * scale[n] (row-major [N, K], per-row scale; then
 * optional Regular FWHT-256 un-rotation in-place by the caller). */
__global__ void zi_deq_i8_scale_f32(const int8_t* __restrict__ q, const float* __restrict__ sc,
                                    float* __restrict__ out, int32_t N, int32_t K) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(N) * K;
    if (idx >= total) return;
    out[idx] = static_cast<float>(q[idx]) * sc[static_cast<int32_t>(idx / K)];
}

/* F32 -> BF16 convert. */
__global__ void zi_f32_to_bf16(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, int64_t n) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    out[idx] = __float2bfloat16_rn(in[idx]);
}

/* NVFP4: qdata U8 [N, K/2] (lo nibble = even k, hi = odd k) * swizzled UE4M3 bscale * tscale -> BF16. */
__global__ void zi_deq_nvfp4_bf16(const uint8_t* __restrict__ qd, const uint8_t* __restrict__ bs,
                                  float tscale, __nv_bfloat16* __restrict__ out, int32_t N, int32_t K)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(N) * K;
    if (idx >= total) return;
    const int32_t r = static_cast<int32_t>(idx / K);
    const int32_t k = static_cast<int32_t>(idx % K);
    const int32_t n_col_blocks = ((K / 16) + 3) / 4;
    const uint8_t byte = qd[(static_cast<size_t>(r) * K + k) >> 1];
    const uint8_t nib = (k & 1) ? static_cast<uint8_t>(byte >> 4) : static_cast<uint8_t>(byte & 0xF);
    const float mag = zi_e2m1_val(nib);
    const float sgn = (nib & 8u) ? -1.0f : 1.0f;
    const float bs_f = zi_ue4m3_decode(bs[zi_swizzle_idx(r, k >> 4, n_col_blocks)]);
    out[idx] = __float2bfloat16_rn(sgn * mag * bs_f * tscale);
}

/* Linear [N, K/16] UE4M3 block scales -> cuBLASLt 32x4x4 swizzled layout (Schema B loader). */
__global__ void zi_swizzle_bscale_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
                                         int32_t N, int32_t K) {
    const int32_t ng = K >> 4; /* K/16 column blocks */
    const int32_t n_col_blocks = (ng + 3) / 4;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(N) * ng;
    if (idx >= total) return;
    const int32_t r = static_cast<int32_t>(idx / ng);
    const int32_t g = static_cast<int32_t>(idx - static_cast<int64_t>(r) * ng);
    dst[zi_swizzle_idx(r, g, n_col_blocks)] = src[idx];
}

/* Fused QKV concat: three [M, D] BF16 spans -> one row-major [M, 3*D] buffer. */
__global__ void zi_concat_qkv_bf16(__nv_bfloat16* __restrict__ dst,
                                   const __nv_bfloat16* __restrict__ q,
                                   const __nv_bfloat16* __restrict__ k,
                                   const __nv_bfloat16* __restrict__ v,
                                   int32_t M, int32_t D) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(M) * (3 * D);
    if (idx >= total) return;
    const int64_t row = idx / (3 * D);
    const int64_t col = idx - row * (3 * D);
    const int64_t sr = row * D;
    __nv_bfloat16 val;
    if (col < D)          val = q[sr + col];
    else if (col < 2 * D) val = k[sr + (col - D)];
    else                  val = v[sr + (col - 2 * D)];
    dst[idx] = val;
}

/* Bias add on a fused [M, 3*D] QKV buffer from three [D] bias spans (nullable => zero span). */
__global__ void zi_bias_add_qkv_trio_bf16(__nv_bfloat16* __restrict__ out,
                                          const __nv_bfloat16* __restrict__ bq,
                                          const __nv_bfloat16* __restrict__ bk,
                                          const __nv_bfloat16* __restrict__ bv,
                                          int32_t M, int32_t D) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(M) * (3 * D);
    if (idx >= total) return;
    const int64_t col = idx % (3 * D);
    float b = 0.0f;
    if (col < D)         { if (bq != nullptr) b = __bfloat162float(bq[col]); }
    else if (col < 2*D)  { if (bk != nullptr) b = __bfloat162float(bk[col - D]); }
    else                 { if (bv != nullptr) b = __bfloat162float(bv[col - 2*D]); }
    out[idx] = __float2bfloat16_rn(__bfloat162float(out[idx]) + b);
}

/* ================================================================== */
/* FD-W32d Speed-of-Light fused uint4 kernels (static __global__ =>     */
/* internal linkage, zero extra exported symbols). Selected by the      */
/* dynamic per-call opt-out zi_use_legacy() below.                      */
/* ================================================================== */

/* Dynamic per-call opt-out: getenv("FDIT_ZIMAGE_LEGACY") == "1" read on EVERY
 * fdit_zimage_forward_f32 / zi_run_block call (ZERO caching!). */
static bool zi_use_legacy() {
    const char* e = ::getenv("FDIT_ZIMAGE_LEGACY");
    return (e != nullptr) && (e[0] == '1') && (e[1] == '\0');
}

/* uint32 <-> bf16 pair bit casts (register-local memcpy -> no spills, no struct-member deps). */
static __device__ __forceinline__ float zi_u16_to_f(unsigned short s) {
    __nv_bfloat16 h; memcpy(&h, &s, 2); return __bfloat162float(h);
}
static __device__ __forceinline__ unsigned short zi_f_to_u16(float f) {
    __nv_bfloat16 h = __float2bfloat16_rn(f); unsigned short s; memcpy(&s, &h, 2); return s;
}
/* uint4 (8x BF16) <-> 8 FP32 registers. */
static __device__ __forceinline__ void zi_u4_to_f8(const uint4& c, float* v) {
    v[0] = zi_u16_to_f(static_cast<unsigned short>(c.x & 0xFFFFu));
    v[1] = zi_u16_to_f(static_cast<unsigned short>(c.x >> 16));
    v[2] = zi_u16_to_f(static_cast<unsigned short>(c.y & 0xFFFFu));
    v[3] = zi_u16_to_f(static_cast<unsigned short>(c.y >> 16));
    v[4] = zi_u16_to_f(static_cast<unsigned short>(c.z & 0xFFFFu));
    v[5] = zi_u16_to_f(static_cast<unsigned short>(c.z >> 16));
    v[6] = zi_u16_to_f(static_cast<unsigned short>(c.w & 0xFFFFu));
    v[7] = zi_u16_to_f(static_cast<unsigned short>(c.w >> 16));
}
static __device__ __forceinline__ uint4 zi_f8_to_u4(const float* v) {
    uint4 r;
    r.x = static_cast<uint32_t>(zi_f_to_u16(v[0])) | (static_cast<uint32_t>(zi_f_to_u16(v[1])) << 16);
    r.y = static_cast<uint32_t>(zi_f_to_u16(v[2])) | (static_cast<uint32_t>(zi_f_to_u16(v[3])) << 16);
    r.z = static_cast<uint32_t>(zi_f_to_u16(v[4])) | (static_cast<uint32_t>(zi_f_to_u16(v[5])) << 16);
    r.w = static_cast<uint32_t>(zi_f_to_u16(v[6])) | (static_cast<uint32_t>(zi_f_to_u16(v[7])) << 16);
    return r;
}
/* Block-wide sum reduction over blockDim.x == 256 threads (8 warps). */
static __device__ __forceinline__ float zi_block_sum_256(float ss, int32_t tid, float* red) {
    for (int32_t off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float t = (tid < 8) ? red[tid] : 0.0f;
        for (int32_t off = 16; off > 0; off >>= 1) t += __shfl_down_sync(0xffffffffu, t, off);
        if (tid == 0) red[0] = t;
    }
    __syncthreads();
    return red[0];
}

/* (a) 1-pass register-cached uint4 RMSNorm + optional weight + optional *(1+mod_scale).
 * D % 8 == 0 && D <= 4096, blockDim.x == 256: at most 2 uint4 loads/thread held in
 * registers -> ZERO second DRAM read of x. Replaces zi_rmsnorm_mod_bf16 AND
 * zi_rmsnorm_rows_bf16 (mod_scale == nullptr). */
static __global__ void zi_rmsnorm_mod_u4_sol_kernel(
    const uint4* __restrict__ x, uint4* __restrict__ y,
    const uint4* __restrict__ w, const uint4* __restrict__ mod_scale,
    int32_t M, int32_t D8, float eps)
{
    const int32_t row = blockIdx.x;
    if (row >= M) return;
    const int32_t tid = threadIdx.x;
    const bool has0 = tid < D8;
    const bool has1 = (tid + 256) < D8;
    const uint4* xr = x + static_cast<size_t>(row) * D8;
    float v0[8], v1[8];
    float ss = 0.0f;
    if (has0) { const uint4 c = xr[tid]; zi_u4_to_f8(c, v0);
        for (int32_t j = 0; j < 8; ++j) ss += v0[j] * v0[j]; }
    if (has1) { const uint4 c = xr[tid + 256]; zi_u4_to_f8(c, v1);
        for (int32_t j = 0; j < 8; ++j) ss += v1[j] * v1[j]; }
    __shared__ float red[32];
    const float total = zi_block_sum_256(ss, tid, red);
    const float inv = rsqrtf(total / static_cast<float>(D8 * 8) + eps);
    uint4* yr = y + static_cast<size_t>(row) * D8;
    if (has0) {
        float wf[8], mf[8];
        if (w != nullptr)         zi_u4_to_f8(w[tid], wf);
        if (mod_scale != nullptr) zi_u4_to_f8(mod_scale[tid], mf);
        float o[8];
        for (int32_t j = 0; j < 8; ++j) {
            float v = v0[j] * inv;
            if (w != nullptr)         v *= wf[j];
            if (mod_scale != nullptr) v *= (1.0f + mf[j]);
            o[j] = v;
        }
        yr[tid] = zi_f8_to_u4(o);
    }
    if (has1) {
        float wf[8], mf[8];
        if (w != nullptr)         zi_u4_to_f8(w[tid + 256], wf);
        if (mod_scale != nullptr) zi_u4_to_f8(mod_scale[tid + 256], mf);
        float o[8];
        for (int32_t j = 0; j < 8; ++j) {
            float v = v1[j] * inv;
            if (w != nullptr)         v *= wf[j];
            if (mod_scale != nullptr) v *= (1.0f + mf[j]);
            o[j] = v;
        }
        yr[tid + 256] = zi_f8_to_u4(o);
    }
}

/* (b) FUSED 1-pass register-cached uint4 sandwich post-RMSNorm +
 * seq += (gate ? tanh(gate) : 1.0f) * norm(y). Loads y[row] ONCE via uint4,
 * block-reduces sum_sq -> inv = rsqrtf(sum_sq/D + eps), applies inv*w, loads
 * seq[row] via uint4, adds the gated norm and stores seq[row] via uint4.
 * Replaces BOTH (zi_rmsnorm_mod_bf16 + zi_tanh_gate_add_bf16) pairs in
 * zi_run_block AND BOTH (zi_rmsnorm_mod_bf16 + fdit_add_bf16) pairs in the
 * context_refiner (gate == nullptr) — eliminates the scratch write+read and
 * the 64-bit idx % D modulo. */
static __global__ void zi_sandwich_rmsnorm_gate_add_u4_sol_kernel(
    uint4* __restrict__ seq, const uint4* __restrict__ y,
    const uint4* __restrict__ w, const uint4* __restrict__ gate,
    int32_t M, int32_t D8, float eps)
{
    const int32_t row = blockIdx.x;
    if (row >= M) return;
    const int32_t tid = threadIdx.x;
    const bool has0 = tid < D8;
    const bool has1 = (tid + 256) < D8;
    const uint4* yr = y + static_cast<size_t>(row) * D8;
    float v0[8], v1[8];
    float ss = 0.0f;
    if (has0) { const uint4 c = yr[tid]; zi_u4_to_f8(c, v0);
        for (int32_t j = 0; j < 8; ++j) ss += v0[j] * v0[j]; }
    if (has1) { const uint4 c = yr[tid + 256]; zi_u4_to_f8(c, v1);
        for (int32_t j = 0; j < 8; ++j) ss += v1[j] * v1[j]; }
    __shared__ float red[32];
    const float total = zi_block_sum_256(ss, tid, red);
    const float inv = rsqrtf(total / static_cast<float>(D8 * 8) + eps);
    uint4* sr = seq + static_cast<size_t>(row) * D8;
    if (has0) {
        const uint4 sc = sr[tid];
        float sv[8], nv[8], wv[8], gv[8];
        zi_u4_to_f8(sc, sv);
        if (w != nullptr)    zi_u4_to_f8(w[tid], wv);
        if (gate != nullptr) zi_u4_to_f8(gate[tid], gv);
        for (int32_t j = 0; j < 8; ++j) {
            /* Match legacy intermediate BF16 rounding of norm(y) before the gated add
             * (zero DRAM cost; avoids NVFP4 E2M1 quantization boundary flips). */
            const float nrm = __bfloat162float(__float2bfloat16_rn(v0[j] * inv * ((w != nullptr) ? wv[j] : 1.0f)));
            const float g = (gate != nullptr) ? tanhf(gv[j]) : 1.0f;
            nv[j] = sv[j] + g * nrm;
        }
        sr[tid] = zi_f8_to_u4(nv);
    }
    if (has1) {
        const uint4 sc = sr[tid + 256];
        float sv[8], nv[8], wv[8], gv[8];
        zi_u4_to_f8(sc, sv);
        if (w != nullptr)    zi_u4_to_f8(w[tid + 256], wv);
        if (gate != nullptr) zi_u4_to_f8(gate[tid + 256], gv);
        for (int32_t j = 0; j < 8; ++j) {
            /* Match legacy intermediate BF16 rounding of norm(y) before the gated add. */
            const float nrm = __bfloat162float(__float2bfloat16_rn(v1[j] * inv * ((w != nullptr) ? wv[j] : 1.0f)));
            const float g = (gate != nullptr) ? tanhf(gv[j]) : 1.0f;
            nv[j] = sv[j] + g * nrm;
        }
        sr[tid + 256] = zi_f8_to_u4(nv);
    }
}

/* (c) 1-pass register-cached uint4 LayerNorm + optional affine w/b + optional
 * *(1+mod_scale). blockDim.x == 256, <= 2 uint4s/thread in registers: reads x
 * ONCE, block-reduces sum -> mean, computes var IN REGISTERS -> block-reduces
 * var through the DISJOINT red_var[32] slots (WAR-race free), writes the
 * normalized+modulated output via uint4. ZERO extra DRAM reads. */
static __global__ void zi_ln_mod_u4_sol_kernel(
    const uint4* __restrict__ x, uint4* __restrict__ y,
    const uint4* __restrict__ w, const uint4* __restrict__ b,
    const uint4* __restrict__ mod_scale,
    int32_t M, int32_t D8, float eps)
{
    const int32_t row = blockIdx.x;
    if (row >= M) return;
    const int32_t tid = threadIdx.x;
    const bool has0 = tid < D8;
    const bool has1 = (tid + 256) < D8;
    const uint4* xr = x + static_cast<size_t>(row) * D8;
    float v0[8], v1[8];
    float ss = 0.0f;
    if (has0) { const uint4 c = xr[tid]; zi_u4_to_f8(c, v0);
        for (int32_t j = 0; j < 8; ++j) ss += v0[j]; }
    if (has1) { const uint4 c = xr[tid + 256]; zi_u4_to_f8(c, v1);
        for (int32_t j = 0; j < 8; ++j) ss += v1[j]; }
    __shared__ float red[32];
    __shared__ float red_var[32]; /* disjoint slots: no WAR race on red[0] */
    const float mean = zi_block_sum_256(ss, tid, red) / static_cast<float>(D8 * 8);
    float vs = 0.0f;
    if (has0) { for (int32_t j = 0; j < 8; ++j) { const float d = v0[j] - mean; vs += d * d; } }
    if (has1) { for (int32_t j = 0; j < 8; ++j) { const float d = v1[j] - mean; vs += d * d; } }
    const float var = zi_block_sum_256(vs, tid, red_var);
    const float inv = rsqrtf(var / static_cast<float>(D8 * 8) + eps);
    uint4* yr = y + static_cast<size_t>(row) * D8;
    if (has0) {
        float wf[8], bf[8], mf[8];
        if (w != nullptr)         zi_u4_to_f8(w[tid], wf);
        if (b != nullptr)         zi_u4_to_f8(b[tid], bf);
        if (mod_scale != nullptr) zi_u4_to_f8(mod_scale[tid], mf);
        float o[8];
        for (int32_t j = 0; j < 8; ++j) {
            float v = (v0[j] - mean) * inv;
            if (w != nullptr)         v = v * wf[j];
            if (b != nullptr)         v = v + bf[j];
            if (mod_scale != nullptr) v *= (1.0f + mf[j]);
            o[j] = v;
        }
        yr[tid] = zi_f8_to_u4(o);
    }
    if (has1) {
        float wf[8], bf[8], mf[8];
        if (w != nullptr)         zi_u4_to_f8(w[tid + 256], wf);
        if (b != nullptr)         zi_u4_to_f8(b[tid + 256], bf);
        if (mod_scale != nullptr) zi_u4_to_f8(mod_scale[tid + 256], mf);
        float o[8];
        for (int32_t j = 0; j < 8; ++j) {
            float v = (v1[j] - mean) * inv;
            if (w != nullptr)         v = v * wf[j];
            if (b != nullptr)         v = v + bf[j];
            if (mod_scale != nullptr) v *= (1.0f + mf[j]);
            o[j] = v;
        }
        yr[tid + 256] = zi_f8_to_u4(o);
    }
}

/* 3D RoPE rotation of ONE pair (x0 at element rem, x1 at rem+1) within the
 * axes_dims=[32,48,48] segment layout, theta=256 (exp2f + __sincosf forms). */
static __device__ __forceinline__ void zi_rope_pair(float& x0, float& x1, int32_t rem,
                                                    float p0, float p1, float p2, float log2_theta) {
    const int32_t axis = (rem < zi_axis_off(1)) ? 0 : ((rem < zi_axis_off(2)) ? 1 : 2);
    const int32_t off = zi_axis_off(axis);
    const int32_t dim = zi_axis_dim(axis);
    const int32_t li = rem - off;
    const int32_t fi = li >> 1;
    const float inv_freq = exp2f((-2.0f * static_cast<float>(fi) / static_cast<float>(dim)) * log2_theta);
    const float pos = (axis == 0) ? p0 : ((axis == 1) ? p1 : p2);
    const float ang = pos * inv_freq;
    float s = 0.0f, c = 0.0f;
    __sincosf(ang, &s, &c);
    const float nx0 = x0 * c - x1 * s;
    const float nx1 = x0 * s + x1 * c;
    x0 = nx0; x1 = nx1;
}

/* (d) Warp-per-head in-register QK-RMSNorm + 3D RoPE. 4 warps = 128 threads
 * handle 4 heads per CTA: grid = dim3(M, (H + 3) / 4). Each lane owns 4
 * contiguous elements (col = lane * 4 -> two adjacent rotation pairs) via ONE
 * 64-bit uint2 load/store; warp-butterfly sum_sq (__shfl_xor_sync, ZERO SMEM,
 * ZERO __syncthreads()); scale by inv = rsqrtf(sum_sq/128 + eps) * wq/wk;
 * apply 3D RoPE to both pairs in registers; store uint2 back. 1 load + 1
 * store instead of 4 DRAM passes. */
static __global__ void zi_qk_headnorm_rope3d_warp_sol_kernel(
    __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ wq, const __nv_bfloat16* __restrict__ wk,
    const float* __restrict__ pos3, int32_t N, int32_t H, float eps, float log2_theta)
{
    const int32_t tok = blockIdx.x;
    if (tok >= N) return;
    const int32_t warp = threadIdx.x >> 5;   /* 0..3 */
    const int32_t lane = threadIdx.x & 31;   /* 0..31 */
    const int32_t head = static_cast<int32_t>(blockIdx.y) * 4 + warp;
    if (head >= H) return;
    const size_t base_q = static_cast<size_t>(tok) * (3 * H * kHeadDim) + static_cast<size_t>(head) * kHeadDim;
    const size_t base_k = base_q + static_cast<size_t>(H) * kHeadDim;
    const int32_t col = lane * 4;
    const float p0 = pos3[tok * 3 + 0];
    const float p1 = pos3[tok * 3 + 1];
    const float p2 = pos3[tok * 3 + 2];

    /* ---- Q: norm + rope in registers ---- */
    {
        const uint2 u = *reinterpret_cast<const uint2*>(qkv + base_q + col);
        float v[4];
        v[0] = zi_u16_to_f(static_cast<unsigned short>(u.x & 0xFFFFu));
        v[1] = zi_u16_to_f(static_cast<unsigned short>(u.x >> 16));
        v[2] = zi_u16_to_f(static_cast<unsigned short>(u.y & 0xFFFFu));
        v[3] = zi_u16_to_f(static_cast<unsigned short>(u.y >> 16));
        float ss = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
        for (int32_t off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
        const float inv = rsqrtf(ss / static_cast<float>(kHeadDim) + eps);
        float r[4];
        for (int32_t j = 0; j < 4; ++j) {
            r[j] = v[j] * inv;
            if (wq != nullptr) r[j] *= __bfloat162float(wq[col + j]);
            /* Match legacy intermediate BF16 rounding of norm(q) before 3D RoPE. */
            r[j] = __bfloat162float(__float2bfloat16_rn(r[j]));
        }
        /* Pair pA = 2*lane (elems col+0, col+1); pair pB = 2*lane+1 (elems col+2, col+3).
         * Axis boundaries (32, 80) are multiples of 4 so pA & pB share an axis —
         * still verified independently per pair inside zi_rope_pair. */
        zi_rope_pair(r[0], r[1], col,     p0, p1, p2, log2_theta);
        zi_rope_pair(r[2], r[3], col + 2, p0, p1, p2, log2_theta);
        uint2 o;
        __nv_bfloat16 b0 = __float2bfloat16_rn(r[0]), b1 = __float2bfloat16_rn(r[1]);
        __nv_bfloat16 b2 = __float2bfloat16_rn(r[2]), b3 = __float2bfloat16_rn(r[3]);
        unsigned short x0, x1, y0, y1;
        memcpy(&x0, &b0, 2); memcpy(&x1, &b1, 2); memcpy(&y0, &b2, 2); memcpy(&y1, &b3, 2);
        o.x = static_cast<unsigned int>(x0) | (static_cast<unsigned int>(x1) << 16);
        o.y = static_cast<unsigned int>(y0) | (static_cast<unsigned int>(y1) << 16);
        *reinterpret_cast<uint2*>(qkv + base_q + col) = o;
    }
    /* ---- K: norm + rope in registers ---- */
    {
        const uint2 u = *reinterpret_cast<const uint2*>(qkv + base_k + col);
        float v[4];
        v[0] = zi_u16_to_f(static_cast<unsigned short>(u.x & 0xFFFFu));
        v[1] = zi_u16_to_f(static_cast<unsigned short>(u.x >> 16));
        v[2] = zi_u16_to_f(static_cast<unsigned short>(u.y & 0xFFFFu));
        v[3] = zi_u16_to_f(static_cast<unsigned short>(u.y >> 16));
        float ss = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
        for (int32_t off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
        const float inv = rsqrtf(ss / static_cast<float>(kHeadDim) + eps);
        float r[4];
        for (int32_t j = 0; j < 4; ++j) {
            r[j] = v[j] * inv;
            if (wk != nullptr) r[j] *= __bfloat162float(wk[col + j]);
            /* Match legacy intermediate BF16 rounding of norm(k) before 3D RoPE. */
            r[j] = __bfloat162float(__float2bfloat16_rn(r[j]));
        }
        zi_rope_pair(r[0], r[1], col,     p0, p1, p2, log2_theta);
        zi_rope_pair(r[2], r[3], col + 2, p0, p1, p2, log2_theta);
        uint2 o;
        __nv_bfloat16 b0 = __float2bfloat16_rn(r[0]), b1 = __float2bfloat16_rn(r[1]);
        __nv_bfloat16 b2 = __float2bfloat16_rn(r[2]), b3 = __float2bfloat16_rn(r[3]);
        unsigned short x0, x1, y0, y1;
        memcpy(&x0, &b0, 2); memcpy(&x1, &b1, 2); memcpy(&y0, &b2, 2); memcpy(&y1, &b3, 2);
        o.x = static_cast<unsigned int>(x0) | (static_cast<unsigned int>(x1) << 16);
        o.y = static_cast<unsigned int>(y0) | (static_cast<unsigned int>(y1) << 16);
        *reinterpret_cast<uint2*>(qkv + base_k + col) = o;
    }
}

/* (e) uint4 (8x BF16 = 128-bit) vectorized silu(gate) * up for H % 8 == 0
 * (8x fewer threads, 128-bit coalesced LDG/STG). */
static __global__ void zi_silu_mul_u4_sol_kernel(
    uint4* __restrict__ gu, const uint4* __restrict__ up_half, int64_t total8)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total8) return;
    const uint4 g4 = gu[idx];
    const uint4 u4 = up_half[idx];
    float gv[8], uv[8], ov[8];
    zi_u4_to_f8(g4, gv);
    zi_u4_to_f8(u4, uv);
    for (int32_t j = 0; j < 8; ++j) {
        const float g = gv[j];
        ov[j] = g / (1.0f + expf(-g)) * uv[j];
    }
    gu[idx] = zi_f8_to_u4(ov);
}

/* (f) 2D-grid uint4 kernels — ZERO 64-bit integer division/modulo.
 * Fused QKV concat: three [M, D] BF16 spans -> one row-major [M, 3*D] buffer. */
static __global__ void zi_concat_qkv_u4_sol_kernel(
    uint4* __restrict__ dst, const uint4* __restrict__ q,
    const uint4* __restrict__ k, const uint4* __restrict__ v,
    int32_t M, int32_t D8)
{
    const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D8) return;
    const int32_t row = blockIdx.y;
    if (row >= M) return;
    const size_t dr = static_cast<size_t>(row) * (3 * D8);
    const size_t sr = static_cast<size_t>(row) * D8;
    dst[dr + c]             = q[sr + c];
    dst[dr + D8 + c]        = k[sr + c];
    dst[dr + 2 * D8 + c]    = v[sr + c];
}

/* Bias add on a fused [M, 3*D] QKV buffer from three [D] bias spans
 * (nullable => zero span). */
static __global__ void zi_bias_add_qkv_trio_u4_sol_kernel(
    uint4* __restrict__ out, const uint4* __restrict__ bq,
    const uint4* __restrict__ bk, const uint4* __restrict__ bv,
    int32_t M, int32_t D8)
{
    const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D8) return;
    const int32_t row = blockIdx.y;
    if (row >= M) return;
    const size_t dr = static_cast<size_t>(row) * (3 * D8);
    /* Q span (null bias span => ZERO unnecessary DRAM reads/writes). */
    if (bq != nullptr) {
        float ov[8]; zi_u4_to_f8(out[dr + c], ov);
        { float bv[8]; zi_u4_to_f8(bq[c], bv);
          for (int32_t j = 0; j < 8; ++j) ov[j] += bv[j]; }
        out[dr + c] = zi_f8_to_u4(ov);
    }
    /* K span. */
    if (bk != nullptr) {
        float ov[8]; zi_u4_to_f8(out[dr + D8 + c], ov);
        { float bv[8]; zi_u4_to_f8(bk[c], bv);
          for (int32_t j = 0; j < 8; ++j) ov[j] += bv[j]; }
        out[dr + D8 + c] = zi_f8_to_u4(ov);
    }
    /* V span. */
    if (bv != nullptr) {
        float ov[8]; zi_u4_to_f8(out[dr + 2 * D8 + c], ov);
        { float bvv[8]; zi_u4_to_f8(bv[c], bvv);
          for (int32_t j = 0; j < 8; ++j) ov[j] += bvv[j]; }
        out[dr + 2 * D8 + c] = zi_f8_to_u4(ov);
    }
}

/* Bias add on a plain [M, N] buffer from an [N] bias span. */
static __global__ void zi_bias_add_u4_sol_kernel(
    uint4* __restrict__ out, const uint4* __restrict__ bias, int32_t M, int32_t N8)
{
    const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= N8) return;
    const int32_t row = blockIdx.y;
    if (row >= M) return;
    const size_t o = static_cast<size_t>(row) * N8 + c;
    float ov[8], bv[8];
    zi_u4_to_f8(out[o], ov);
    zi_u4_to_f8(bias[c], bv);
    for (int32_t j = 0; j < 8; ++j) ov[j] += bv[j];
    out[o] = zi_f8_to_u4(ov);
}

/* W4A8 unpacked INT8 [N,K] * per-row channel scale -> BF16. */
__global__ void zi_deq_i8_channel_bf16(const int8_t* __restrict__ q, const float* __restrict__ s_ch,
                                       __nv_bfloat16* __restrict__ out, int32_t N, int32_t K) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(N) * K;
    if (idx >= total) return;
    const int32_t r = static_cast<int32_t>(idx / K);
    out[idx] = __float2bfloat16_rn(static_cast<float>(q[idx]) * s_ch[r]);
}

/* ------------------------------------------------------------------ */
/* Loader helpers. */
/* ------------------------------------------------------------------ */

static int32_t zi_upload_bf16(fdit_zimage* z, const void* host_src, size_t elem_count, void** dst, size_t* cap) {
    (void)z; /* reserved for future per-engine arena accounting */
    const size_t bytes = elem_count * sizeof(__nv_bfloat16);
    size_t dummy_cap = 0;
    size_t& cur = (cap != nullptr) ? *cap : dummy_cap;
    if (cur < bytes || *dst == nullptr) {
        if (*dst != nullptr) cudaFree(*dst);
        if (cudaMalloc(dst, bytes) != cudaSuccess) return FDIT_ZI_ERR_CUDA;
        cur = bytes;
    }
    if (cudaMemcpy(*dst, host_src, bytes, cudaMemcpyHostToDevice) != cudaSuccess) return FDIT_ZI_ERR_CUDA;
    return FDIT_ZI_OK;
}

/* cudaMalloc-once + blocking H2D copy (loader upload helper; host ptrs never reach kernels). */
static int32_t zi_alloc_copy(void** p, const void* src, size_t bytes) {
    if (*p == nullptr) { if (cudaMalloc(p, bytes) != cudaSuccess) return FDIT_ZI_ERR_CUDA; }
    if (cudaMemcpy(*p, src, bytes, cudaMemcpyHostToDevice) != cudaSuccess) return FDIT_ZI_ERR_CUDA;
    return FDIT_ZI_OK;
}

/* Upload NVFP4 block scales into lin.dev_scale, normalizing a linear [N, K/16] UE4M3 tensor
 * into the cuBLASLt 32x4x4-swizzled tile layout when its byte count says it is NOT already
 * swizzled (Schema A sidecars ship swizzled; some Schema B exports ship linear). */
static int32_t zi_load_bscale(ZiLinear& lin, int32_t N, int32_t K, const uint8_t* base,
                              const fdit::StTensorInfo* bsi) {
    const size_t bs_bytes = static_cast<size_t>(bsi->end - bsi->begin);
    const size_t bs_swz = fdit_nvfp4_bscale_bytes(N, K);
    /* Schema A sidecars ship pre-swizzled scales: byte count == swizzled size -> direct copy
     * (no re-swizzle; the source layout already matches the cuBLASLt 32x4x4 tile order).
     * Zero-pad first so pad rows (N not a multiple of 128) read as zero scales. */
    if (bs_bytes == bs_swz) {
        if (cudaMalloc(&lin.dev_scale, bs_swz) != cudaSuccess) return FDIT_ZI_ERR_CUDA;
        if (cudaMemset(lin.dev_scale, 0, bs_swz) != cudaSuccess) { cudaFree(lin.dev_scale); lin.dev_scale = nullptr; return FDIT_ZI_ERR_CUDA; }
        if (cudaMemcpy(lin.dev_scale, base + bsi->begin, bs_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(lin.dev_scale); lin.dev_scale = nullptr; return FDIT_ZI_ERR_CUDA;
        }
        return FDIT_ZI_OK;
    }
    /* Linear [N, K/16] UE4M3 sidecar: zero-pad the swizzled destination, then swizzle the
     * linear source into it (pad rows stay zero for the cuBLASLt 32x4x4 layout). */
    if (bs_bytes == static_cast<size_t>(N) * static_cast<size_t>(K / 16)) {
        if (cudaMalloc(&lin.dev_scale, bs_swz) != cudaSuccess) return FDIT_ZI_ERR_CUDA;
        if (cudaMemset(lin.dev_scale, 0, bs_swz) != cudaSuccess) { cudaFree(lin.dev_scale); lin.dev_scale = nullptr; return FDIT_ZI_ERR_CUDA; }
        void* dlin = nullptr;
        if (cudaMalloc(&dlin, bs_bytes) != cudaSuccess) { cudaFree(lin.dev_scale); lin.dev_scale = nullptr; return FDIT_ZI_ERR_CUDA; }
        if (cudaMemcpy(dlin, base + bsi->begin, bs_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(dlin); cudaFree(lin.dev_scale); lin.dev_scale = nullptr; return FDIT_ZI_ERR_CUDA;
        }
        zi_swizzle_bscale_kernel<<<(static_cast<int64_t>(N) * (K / 16) + 255) / 256, 256>>>(
            static_cast<const uint8_t*>(dlin), static_cast<uint8_t*>(lin.dev_scale), N, K);
        const cudaError_t ke = cudaDeviceSynchronize();
        cudaFree(dlin);
        if (ke != cudaSuccess) { cudaFree(lin.dev_scale); lin.dev_scale = nullptr; return FDIT_ZI_ERR_CUDA; }
        return FDIT_ZI_OK;
    }
    return FDIT_ZI_ERR_FORMAT;
}

/* Convert an mmap'd tensor (F32/BF16/F16/FP8) to a host BF16 staging vector. */
static int32_t zi_stage_bf16(const fdit::StTensorInfo& ti, const uint8_t* base, std::vector<__nv_bfloat16>& out) {
    const size_t n = ti.shape.empty() ? 1 : ([](const std::vector<int64_t>& s) {
        size_t m = 1; for (int64_t v : s) m *= static_cast<size_t>(v); return m;
    })(ti.shape);
    out.resize(n);
    const uint8_t* p = base + ti.begin;
    if (ti.dtype == "BF16") {
        for (size_t i = 0; i < n; ++i) { uint16_t u; memcpy(&u, p + i * 2, 2); out[i] = *reinterpret_cast<__nv_bfloat16*>(&u); }
    } else if (ti.dtype == "F32") {
        for (size_t i = 0; i < n; ++i) { float f; memcpy(&f, p + i * 4, 4); out[i] = __float2bfloat16_rn(f); }
    } else if (ti.dtype == "F16") {
        for (size_t i = 0; i < n; ++i) { uint16_t u; memcpy(&u, p + i * 2, 2); __half_raw hr; hr.x = u; __half h(hr); out[i] = __float2bfloat16_rn(__half2float(h)); }
    } else if (ti.dtype == "F8_E4M3" || ti.dtype == "F8_E4M3FN") {
        for (size_t i = 0; i < n; ++i) {
            __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(p[i]), __NV_E4M3);
            out[i] = __float2bfloat16_rn(__half2float(hr));
        }
    } else {
        return FDIT_ZI_ERR_FORMAT;
    }
    return FDIT_ZI_OK;
}

#ifdef __linux__
static void zi_madvise_dontneed_range(const void* mmap_base, uint64_t lo, uint64_t hi) {
    if (mmap_base == nullptr || hi <= lo) return;
    const uint8_t* base_u8 = static_cast<const uint8_t*>(mmap_base);
    const uint64_t page = 4096ULL;
    /* Align lo UP and hi DOWN so the advised range never crosses a page boundary
     * (data+data_base_off is generally NOT page-aligned -> madvise EINVAL). */
    const uint64_t start = (lo + page - 1ULL) & ~(page - 1ULL);
    const uint64_t end = hi & ~(page - 1ULL);
    if (end <= start) return;
    (void)::madvise(reinterpret_cast<void*>(const_cast<uint8_t*>(base_u8 + start)),
                    static_cast<size_t>(end - start), MADV_DONTNEED);
}
#endif

struct ZiLoader {
    fdit_zimage* z = nullptr;
    const fdit::StTensorInfo* find(const std::vector<const char*>& aliases) const {
        for (const char* a : aliases) {
            auto it = z->st_map.find(a);
            if (it != z->st_map.end()) return &it->second;
        }
        return nullptr;
    }
    /* Same as find() but reports WHICH alias matched (sidecar stems must follow the
     * matched key, not blindly w_aliases[0]!). */
    const fdit::StTensorInfo* find_matched(const std::vector<const char*>& aliases, const char** out_key) const {
        for (const char* a : aliases) {
            auto it = z->st_map.find(a);
            if (it != z->st_map.end()) { if (out_key != nullptr) *out_key = a; return &it->second; }
        }
        return nullptr;
    }
    /* Upload one linear stem (weight [+ bias]) into `lin`, dequantizing NVFP4/W4A8/INT8 to BF16. */
    int32_t load_linear(const std::vector<const char*>& w_aliases, ZiLinear& lin, int32_t want_bias = 1) {
        const char* matched = nullptr;
        const fdit::StTensorInfo* wti = find_matched(w_aliases, &matched);
        const uint8_t* base = z->mmap_file.data + z->data_base_off;
        const std::string stem0 = (matched != nullptr) ? std::string(matched) : std::string(w_aliases[0]);
        /* Only strip the ".weight" suffix when it is actually present (ends_with guard).
         * Non-const: re-pointed at the matched sidecar stem for NVFP4 bias lookup. */
        std::string stem = (stem0.size() > 7 && stem0.compare(stem0.size() - 7, 7, ".weight") == 0)
                           ? stem0.substr(0, stem0.size() - 7) : stem0;

        /* Quantized sidecar detection: try EVERY alias stem (the matched key may not be
         * w_aliases[0], e.g. "all_x_embedder.2-1" vs "x_embedder"). */
        std::vector<std::string> stems;
        for (const char* a : w_aliases) {
            const std::string s(a);
            if (s.size() > 7 && s.compare(s.size() - 7, 7, ".weight") == 0) stems.push_back(s.substr(0, s.size() - 7));
        }
        if (stems.empty()) stems.push_back(stem);
        const fdit::StTensorInfo* qd_nv = nullptr;
        const fdit::StTensorInfo* bs_nv = nullptr;
        const fdit::StTensorInfo* ts_nv = nullptr;
        for (const std::string& st : stems) {
            if (qd_nv == nullptr) qd_nv = find({(st + ".qdata_nvfp4").c_str()});
            if (bs_nv == nullptr) bs_nv = find({(st + ".bscale_nvfp4").c_str()});
            if (ts_nv == nullptr) ts_nv = find({(st + ".tscale_nvfp4").c_str()});
            if (qd_nv != nullptr && bs_nv != nullptr && ts_nv != nullptr) { stem = st; break; }
        }
        const fdit::StTensorInfo* qd_w4 = find({(stem + ".qdata_w4a8").c_str(), (stem + ".weight_qdata").c_str()});
        const fdit::StTensorInfo* sr_w4 = find({(stem + ".weight_s_rel").c_str()});
        const fdit::StTensorInfo* sc_w4 = find({(stem + ".weight_s_channel").c_str()});
        const fdit::StTensorInfo* cb_w4 = find({(stem + ".weight_codebook").c_str()});
        const fdit::StTensorInfo* sc_i8 = find({(stem + ".weight_scale").c_str()});
        /* Schema B (ComfyUI / ModelOpt NVFP4): .weight U8 [N, K/2] + .weight_scale F8_E4M3
         * [N, K/16] block scales + .weight_scale_2 F32 global tensor scale (+ optional
         * .input_scale). Battle-tested convention (fdit_qwen3_te.cu): weight_scale byte count
         * == fdit_nvfp4_bscale_bytes(N, K) (swizzled), and comfy_kitchen packs the EVEN element
         * in the HIGH nibble -> host-side nibble swap at upload time. */
        const fdit::StTensorInfo* ws2_nv = find({(stem + ".weight_scale_2").c_str()});
        const bool schema_b = (wti != nullptr && wti->dtype == "U8" && ws2_nv != nullptr &&
                               ws2_nv->dtype == "F32" && (ws2_nv->end - ws2_nv->begin) >= 4 &&
                               sc_i8 != nullptr && (sc_i8->dtype == "F8_E4M3" || sc_i8->dtype == "F8_E4M3FN") &&
                               sc_i8->shape.size() == 2);

        /* N/K derivation. W4A8 packed qdata lives in `.weight` ITSELF (K = shape[1] * 2
         * nibbles/byte) with weight_s_rel/weight_s_channel sidecars; NVFP4 ships separate
         * qdata_nvfp4 [N, K/2] (Schema A) or packed .weight U8 [N, K/2] (Schema B); raw
         * checkpoints carry the true [N, K] .weight shape. */
        int32_t N = 0, K = 0;
        if (schema_b) {
            if (wti->shape.size() != 2) return FDIT_ZI_ERR_FORMAT;
            N = static_cast<int32_t>(wti->shape[0]);
            K = static_cast<int32_t>(wti->shape[1]) * 2; /* packed 2 x E2M1 nibbles per byte */
        } else if (sr_w4 != nullptr && sc_w4 != nullptr) {
            const fdit::StTensorInfo* src = (wti != nullptr) ? wti : qd_w4;
            if (src == nullptr || src->shape.size() != 2) return FDIT_ZI_ERR_FORMAT;
            N = static_cast<int32_t>(src->shape[0]);
            K = static_cast<int32_t>(src->shape[1]) * 2; /* packed 2 x W4 nibbles per byte */
        } else if (qd_nv != nullptr && bs_nv != nullptr && ts_nv != nullptr) {
            const fdit::StTensorInfo* src = (wti != nullptr && wti->dtype == "U8") ? wti : qd_nv;
            if (src->shape.size() != 2) return FDIT_ZI_ERR_FORMAT;
            N = static_cast<int32_t>(src->shape[0]);
            K = static_cast<int32_t>(src->shape[1]) * 2; /* packed 2 x E2M1 nibbles per byte */
        } else if (wti != nullptr) {
            std::vector<int64_t> shp = wti->shape;
            if (shp.size() == 2) { N = static_cast<int32_t>(shp[0]); K = static_cast<int32_t>(shp[1]); }
            else if (shp.size() == 1) { N = static_cast<int32_t>(shp[0]); K = 1; }
            else return FDIT_ZI_ERR_FORMAT;
        } else {
            return FDIT_ZI_ERR_FORMAT;
        }
        lin.N = N; lin.K = K;

        const size_t elems = static_cast<size_t>(N) * K;
        std::vector<__nv_bfloat16> host; /* empty; resized ONLY by W4A8 / legacy INT8 / zi_stage_bf16 */
        bool uploaded = false; /* resident branches upload dev_w/dev_scale themselves */

        if (qd_nv && bs_nv && ts_nv) {
            /* RESIDENT NVFP4 Schema A (Ferrite quantize_mixed_nvfp4.py): keep the packed U8
             * qdata [N, K/2] + swizzled UE4M3 block scales + host tscale in VRAM (~4-bit
             * weights!) and run the native Blackwell FP4 block-scaled TC GEMM on forward
             * (sm_120) or the clean tiled dequant-BF16 fallback (sm_86). Zero load-time
             * dequant pass — this is what cuts the 4.2 GiB NVFP4 checkpoint load from ~14 s. */
            if ((K & 63) != 0 || (N & 15) != 0) return FDIT_ZI_ERR_FORMAT; /* native FP4 TC requirements */
            const fdit::StTensorInfo* qdt = qd_nv;
            if (qdt == nullptr || qdt->shape.size() != 2) return FDIT_ZI_ERR_FORMAT;
            if (ts_nv->dtype != "F32" || static_cast<size_t>(ts_nv->end - ts_nv->begin) < 4) return FDIT_ZI_ERR_FORMAT;
            const size_t qw_bytes = static_cast<size_t>(qdt->shape[0]) * static_cast<size_t>(qdt->shape[1]);
            if (qw_bytes != elems / 2) return FDIT_ZI_ERR_FORMAT; /* packed E2M1: 2 nibbles/byte */
            if (zi_alloc_copy(&lin.dev_w, base + qdt->begin, qw_bytes) != FDIT_ZI_OK) return FDIT_ZI_ERR_CUDA;
            const int32_t rc_bs = zi_load_bscale(lin, N, K, base, bs_nv);
            if (rc_bs != FDIT_ZI_OK) { cudaFree(lin.dev_w); lin.dev_w = nullptr; return rc_bs; }
            float ts_host = 1.0f; memcpy(&ts_host, base + ts_nv->begin, 4);
            lin.tscale = ts_host;
            lin.fmt = kFmtNVFP4; z->nvfp4_linears++;
            uploaded = true;
        } else if (schema_b) {
            /* RESIDENT NVFP4 Schema B (ComfyUI / ModelOpt): comfy_kitchen packs the EVEN element
             * in the HIGH nibble (hi_first) -> swap nibble pairs on the host during upload so
             * the native GEMM's lo=even convention holds. .weight_scale_2 = global tscale;
             * optional .input_scale is unused (activations are dynamically quantized). */
            if ((K & 63) != 0 || (N & 15) != 0) return FDIT_ZI_ERR_FORMAT;
            if (ws2_nv->dtype != "F32" || static_cast<size_t>(ws2_nv->end - ws2_nv->begin) < 4) return FDIT_ZI_ERR_FORMAT;
            if (static_cast<size_t>(wti->end - wti->begin) != elems / 2) return FDIT_ZI_ERR_FORMAT; /* packed U8: elems/2 bytes */
            if (sc_i8->shape[1] != static_cast<int64_t>(K / 16)) return FDIT_ZI_ERR_FORMAT;
            std::vector<uint8_t> swapped(elems / 2);
            const uint8_t* wp = base + wti->begin;
            for (size_t i = 0; i < swapped.size(); ++i) {
                const uint8_t b = wp[i];
                swapped[i] = static_cast<uint8_t>(((b & 0x0Fu) << 4) | ((b >> 4) & 0x0Fu));
            }
            if (zi_alloc_copy(&lin.dev_w, swapped.data(), swapped.size()) != FDIT_ZI_OK) return FDIT_ZI_ERR_CUDA;
            const int32_t rc_bs = zi_load_bscale(lin, N, K, base, sc_i8);
            if (rc_bs != FDIT_ZI_OK) { cudaFree(lin.dev_w); lin.dev_w = nullptr; return rc_bs; }
            float ts_host = 1.0f; memcpy(&ts_host, base + ws2_nv->begin, 4);
            lin.tscale = ts_host;
            lin.fmt = kFmtNVFP4; z->nvfp4_linears++;
            uploaded = true;
        } else if (sr_w4 && sc_w4) {
            /* W4A8: unpack grouped W4A8 -> INT8 on GPU, then scale by per-row channel scale.
             * Packed qdata is the `.weight` tensor itself (or a .qdata_w4a8 sidecar). */
            host.resize(elems); /* dequant target staging buffer */
            void *dq = nullptr, *dsr = nullptr, *dcb = nullptr, *di8 = nullptr, *dsc = nullptr;
            const fdit::StTensorInfo* qdt = (wti != nullptr) ? wti : qd_w4;
            if (qdt == nullptr) return FDIT_ZI_ERR_FORMAT;
            if (cudaMalloc(&dq, static_cast<size_t>(qdt->shape[0]) * qdt->shape[1]) != cudaSuccess) return FDIT_ZI_ERR_CUDA;
            if (cudaMemcpy(dq, base + qdt->begin, static_cast<size_t>(qdt->shape[0]) * qdt->shape[1], cudaMemcpyHostToDevice) != cudaSuccess) { cudaFree(dq); return FDIT_ZI_ERR_CUDA; }
            const size_t sr_bytes = static_cast<size_t>(sr_w4->end - sr_w4->begin);
            if (cudaMalloc(&dsr, sr_bytes) != cudaSuccess) { cudaFree(dq); return FDIT_ZI_ERR_CUDA; }
            if (cudaMemcpy(dsr, base + sr_w4->begin, sr_bytes, cudaMemcpyHostToDevice) != cudaSuccess) { cudaFree(dq); cudaFree(dsr); return FDIT_ZI_ERR_CUDA; }
            float* cb_f32 = nullptr;
            if (cb_w4 != nullptr) {
                if (cudaMalloc(&dcb, static_cast<size_t>(cb_w4->end - cb_w4->begin)) != cudaSuccess) { cudaFree(dq); cudaFree(dsr); return FDIT_ZI_ERR_CUDA; }
                if (cudaMemcpy(dcb, base + cb_w4->begin, static_cast<size_t>(cb_w4->end - cb_w4->begin), cudaMemcpyHostToDevice) != cudaSuccess) { cudaFree(dq); cudaFree(dsr); cudaFree(dcb); return FDIT_ZI_ERR_CUDA; }
                cb_f32 = static_cast<float*>(dcb);
            }
            if (cudaMalloc(&di8, elems * sizeof(int8_t)) != cudaSuccess) { cudaFree(dq); cudaFree(dsr); cudaFree(dcb); return FDIT_ZI_ERR_CUDA; }
            if (fdit_unpack_w4a8_to_i8(dq, dsr, cb_f32, static_cast<int8_t*>(di8), N, K, 0) != cudaSuccess) { cudaFree(dq); cudaFree(dsr); cudaFree(dcb); cudaFree(di8); return FDIT_ZI_ERR_CUDA; }
            const size_t sc_bytes = static_cast<size_t>(sc_w4->end - sc_w4->begin);
            if (cudaMalloc(&dsc, sc_bytes) != cudaSuccess) { cudaFree(dq); cudaFree(dsr); cudaFree(dcb); cudaFree(di8); return FDIT_ZI_ERR_CUDA; }
            if (cudaMemcpy(dsc, base + sc_w4->begin, sc_bytes, cudaMemcpyHostToDevice) != cudaSuccess) { cudaFree(dq); cudaFree(dsr); cudaFree(dcb); cudaFree(di8); cudaFree(dsc); return FDIT_ZI_ERR_CUDA; }
            void* d_out = nullptr;
            if (cudaMalloc(&d_out, elems * sizeof(__nv_bfloat16)) != cudaSuccess) { cudaFree(dq); cudaFree(dsr); cudaFree(dcb); cudaFree(di8); cudaFree(dsc); return FDIT_ZI_ERR_CUDA; }
            zi_deq_i8_channel_bf16<<<(elems + 255) / 256, 256>>>(
                static_cast<const int8_t*>(di8), static_cast<const float*>(dsc),
                static_cast<__nv_bfloat16*>(d_out), N, K);
            if (cudaDeviceSynchronize() != cudaSuccess) { cudaFree(dq); cudaFree(dsr); cudaFree(dcb); cudaFree(di8); cudaFree(dsc); cudaFree(d_out); return FDIT_ZI_ERR_CUDA; }
            if (cudaMemcpy(host.data(), d_out, elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost) != cudaSuccess) { cudaFree(dq); cudaFree(dsr); cudaFree(dcb); cudaFree(di8); cudaFree(dsc); cudaFree(d_out); return FDIT_ZI_ERR_CUDA; }
            cudaFree(dq); cudaFree(dsr); cudaFree(dcb); cudaFree(di8); cudaFree(dsc); cudaFree(d_out);
            lin.fmt = kFmtW4A8; z->w4a8_linears++;
        } else if (sc_i8 && wti != nullptr && wti->dtype == "I8") {
            /* ComfyUI ConvRot flag: {"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}. */
            bool convrot = false;
            const fdit::StTensorInfo* cq = find({(stem + ".comfy_quant").c_str()});
            if (cq != nullptr) {
                /* Scan the WHOLE comfy_quant JSON (convrot may sit at any offset). */
                const uint8_t* cp = base + cq->begin;
                const size_t clen = static_cast<size_t>(cq->end - cq->begin);
                const std::string cj(reinterpret_cast<const char*>(cp), clen);
                convrot = (cj.find("\"convrot\": true") != std::string::npos) ||
                          (cj.find("\"convrot\":true") != std::string::npos);
            }
            if (convrot && (K % 256) == 0 && sc_i8->dtype == "F32") {
                /* RESIDENT INT8 ConvRot linear: weight_i8 [N, K] INT8 + F32 weight_scale [N]
                 * stay resident in VRAM (1 byte/param -> ~50% weight-VRAM cut vs BF16 and ZERO
                 * load-time dequant). Forward applies the online FWHT-256 activation rotation
                 * (matching the load-time weight un-rotation; both are the orthonormal
                 * H_4^{kron 4}/16 Regular Hadamard basis) + dynamic per-token symmetric INT8
                 * quant -> INT8 Tensor Core GEMM -> fused scale_x[m]*scale_w[n] epilogue.
                 * Mathematically equivalent to the old dequant+un-rotate BF16 path up to INT8
                 * activation quantization noise (cosine >= 0.999 verified in test_zimage.cpp). */
                const size_t scb = static_cast<size_t>(sc_i8->end - sc_i8->begin);
                if (static_cast<size_t>(wti->end - wti->begin) != elems) return FDIT_ZI_ERR_FORMAT; /* INT8: 1 B/param */
                if (scb != 4 && scb != static_cast<size_t>(N) * sizeof(float)) return FDIT_ZI_ERR_FORMAT;
                if (zi_alloc_copy(&lin.dev_w, base + wti->begin, elems) != FDIT_ZI_OK) return FDIT_ZI_ERR_CUDA;
                if (scb == 4) {
                    /* Tensorwise scalar scale -> broadcast to F32 [N] row scales. */
                    float s = 1.0f; memcpy(&s, base + sc_i8->begin, 4);
                    std::vector<float> sb(static_cast<size_t>(N), s);
                    if (zi_alloc_copy(&lin.dev_scale, sb.data(), N * sizeof(float)) != FDIT_ZI_OK) {
                        cudaFree(lin.dev_w); lin.dev_w = nullptr; return FDIT_ZI_ERR_CUDA;
                    }
                } else {
                    if (zi_alloc_copy(&lin.dev_scale, base + sc_i8->begin, scb) != FDIT_ZI_OK) {
                        cudaFree(lin.dev_w); lin.dev_w = nullptr; return FDIT_ZI_ERR_CUDA;
                    }
                }
                lin.convrot = 1;
                lin.fmt = kFmtINT8; z->int8_linears++;
                uploaded = true;
            } else {
                /* Legacy load-time dequant path (non-ConvRot INT8 / vector weights): dequant
                 * q*scale -> F32, optional Regular FWHT-256 un-rotation, -> BF16. */
                host.resize(elems); /* dequant target staging buffer */
                void* dq = nullptr; void* dsc2 = nullptr; void* df32 = nullptr; void* d_out = nullptr;
                if (cudaMalloc(&dq, elems) != cudaSuccess) return FDIT_ZI_ERR_CUDA;
                if (cudaMemcpy(dq, base + wti->begin, elems, cudaMemcpyHostToDevice) != cudaSuccess) { cudaFree(dq); return FDIT_ZI_ERR_CUDA; }
                const size_t scb = static_cast<size_t>(sc_i8->end - sc_i8->begin);
                if (cudaMalloc(&dsc2, scb) != cudaSuccess) { cudaFree(dq); return FDIT_ZI_ERR_CUDA; }
                if (cudaMemcpy(dsc2, base + sc_i8->begin, scb, cudaMemcpyHostToDevice) != cudaSuccess) { cudaFree(dq); cudaFree(dsc2); return FDIT_ZI_ERR_CUDA; }
                if (cudaMalloc(&df32, elems * sizeof(float)) != cudaSuccess) { cudaFree(dq); cudaFree(dsc2); return FDIT_ZI_ERR_CUDA; }
                zi_deq_i8_scale_f32<<<(elems + 255) / 256, 256>>>(
                    static_cast<const int8_t*>(dq), static_cast<const float*>(dsc2), static_cast<float*>(df32), N, K);
                if (convrot && (K % 256) == 0) {
                    if (fdit_fwht256_f32(static_cast<float*>(df32), static_cast<float*>(df32), N, K, 0) != cudaSuccess) {
                        cudaFree(dq); cudaFree(dsc2); cudaFree(df32); return FDIT_ZI_ERR_CUDA;
                    }
                }
                if (cudaMalloc(&d_out, elems * sizeof(__nv_bfloat16)) != cudaSuccess) { cudaFree(dq); cudaFree(dsc2); cudaFree(df32); return FDIT_ZI_ERR_CUDA; }
                zi_f32_to_bf16<<<(elems + 255) / 256, 256>>>(static_cast<const float*>(df32), static_cast<__nv_bfloat16*>(d_out), elems);
                if (cudaDeviceSynchronize() != cudaSuccess) { cudaFree(dq); cudaFree(dsc2); cudaFree(df32); cudaFree(d_out); return FDIT_ZI_ERR_CUDA; }
                if (cudaMemcpy(host.data(), d_out, elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost) != cudaSuccess) { cudaFree(dq); cudaFree(dsc2); cudaFree(df32); cudaFree(d_out); return FDIT_ZI_ERR_CUDA; }
                cudaFree(dq); cudaFree(dsc2); cudaFree(df32); cudaFree(d_out);
                lin.fmt = kFmtINT8; z->int8_linears++;
            }
        } else {
            /* Raw F32 / BF16 / F16 / FP8 weight. */
            if (wti == nullptr) return FDIT_ZI_ERR_FORMAT;
            int32_t rc = zi_stage_bf16(*wti, base, host);
            if (rc != FDIT_ZI_OK) return rc;
            lin.fmt = kFmtBF16; z->bf16_linears++;
        }

        if (!uploaded) {
            if (zi_upload_bf16(z, host.data(), elems, &lin.dev_w, nullptr) != FDIT_ZI_OK) return FDIT_ZI_ERR_CUDA;
        }
        /* NOTE: zi_upload_bf16 with cap==nullptr always mallocs; track arena bytes below. */

        /* Bias. */
        if (want_bias) {
            std::vector<const char*> b_aliases;
            std::string b = stem + ".bias";
            b_aliases.push_back(b.c_str());
            const fdit::StTensorInfo* bti = find(b_aliases);
            if (bti != nullptr && bti->dtype != "F32" && bti->dtype != "BF16" && bti->dtype != "F16") {
                /* ignore exotic bias dtypes */
            }
            if (bti != nullptr) {
                std::vector<__nv_bfloat16> bh;
                if (zi_stage_bf16(*bti, base, bh) == FDIT_ZI_OK) {
                    zi_upload_bf16(z, bh.data(), static_cast<size_t>(N), &lin.dev_bias, nullptr);
                }
            }
        }
        return FDIT_ZI_OK;
    }
};

} /* anonymous namespace */

/* ------------------------------------------------------------------ */
/* Public C ABI. */
/* ------------------------------------------------------------------ */

FDIT_API void fdit_zimage_default_config(FditZImageConfig* cfg) {
    if (cfg == nullptr) return;
    cfg->shift     = kShiftDef;   /* 3.0 */
    cfg->steps     = 8;           /* Turbo CFG-free default */
    cfg->cfg_scale = 1.0f;        /* 1.0 = CFG-free (Turbo); >1 enables Base/Edit CFG */
    cfg->attn_mode = FDIT_ZI_ATTN_SAGE_INT8;
    cfg->vae_path  = nullptr;
}

namespace {

int32_t zi_free_all(fdit_zimage* z) {
    cudaError_t e = cudaSuccess;
    auto ACC = [&e](cudaError_t r) { if (r != cudaSuccess) e = r; };
    auto FREE = [&e, &ACC](void*& p) { if (p != nullptr) { ACC(cudaFree(p)); p = nullptr; } };
    FREE(z->d_cap_in); FREE(z->d_cap_ref); FREE(z->d_x_tok); FREE(z->d_seq); FREE(z->d_pos);
    FREE(z->d_qkv); FREE(z->d_attn_out); FREE(z->d_gu); FREE(z->d_tmp); FREE(z->d_tmp2); FREE(z->d_c);
    FREE(z->d_f32); FREE(z->d_attn_ws); FREE(z->d_latent); FREE(z->d_vel_bf16); FREE(z->d_vel_f32); FREE(z->d_vel_u);
    FREE(z->d_trio); FREE(z->d_xq_i8); FREE(z->d_xsc); FREE(z->d_i32_acc); FREE(z->d_xq_u8); FREE(z->d_nv_bs);
    FREE(z->d_fbtile); FREE(z->d_fbout); FREE(z->d_zero_cap); z->zero_cap_cap = 0;
    if (z->d_nv_ts != nullptr) { ACC(cudaFree(z->d_nv_ts)); z->d_nv_ts = nullptr; }
    if (z->d_nv_ab != nullptr) { ACC(cudaFree(z->d_nv_ab)); z->d_nv_ab = nullptr; }
    auto free_lin = [&e, &ACC](ZiLinear& l) {
        if (l.dev_w != nullptr) { ACC(cudaFree(l.dev_w)); l.dev_w = nullptr; }
        if (l.dev_bias != nullptr) { ACC(cudaFree(l.dev_bias)); l.dev_bias = nullptr; }
        if (l.dev_scale != nullptr) { ACC(cudaFree(l.dev_scale)); l.dev_scale = nullptr; }
    };
    free_lin(z->x_embed); free_lin(z->cap_norm); free_lin(z->cap_lin);
    free_lin(z->t_mlp0); free_lin(z->t_mlp2); free_lin(z->final_adaLN); free_lin(z->final_lin);
    free_lin(z->cap_pad_tok); free_lin(z->x_pad_tok);
    for (auto& b : z->blocks) { free_lin(b.adaLN); free_lin(b.qkv); free_lin(b.qkv_q); free_lin(b.qkv_k); free_lin(b.qkv_v); free_lin(b.norm_q); free_lin(b.norm_k); free_lin(b.out); free_lin(b.w1); free_lin(b.w2); free_lin(b.w3); free_lin(b.n1); free_lin(b.n2); free_lin(b.f1); free_lin(b.f2); }
    for (auto& b : z->ctx_blocks) { free_lin(b.adaLN); free_lin(b.qkv); free_lin(b.qkv_q); free_lin(b.qkv_k); free_lin(b.qkv_v); free_lin(b.norm_q); free_lin(b.norm_k); free_lin(b.out); free_lin(b.w1); free_lin(b.w2); free_lin(b.w3); free_lin(b.n1); free_lin(b.n2); free_lin(b.f1); free_lin(b.f2); }
    if (z->lt_ws != nullptr) { ACC(cudaFree(z->lt_ws)); z->lt_ws = nullptr; }
    if (z->vae != nullptr) { fdit_flux2_vae_destroy(z->vae); z->vae = nullptr; }
    if (z->lt != nullptr) { cublasLtDestroy(z->lt); z->lt = nullptr; }
    return (e == cudaSuccess) ? FDIT_ZI_OK : FDIT_ZI_ERR_CUDA;
}

/* Grow-on-demand device scratch helper (defined in the forward section below). */
int32_t zi_ensure(void** p, size_t* cap, size_t need);

/* GEMM helper: out[M, N] = x[M, K] @ w[N, K]^T. Dispatches on the RESIDENT weight format:
 *   - kFmtINT8 ConvRot: online FWHT-256 activation rotation + dynamic per-token INT8 quant
 *     -> INT8 Tensor Core GEMM with fused scale_x[m]*scale_w[n] epilogue (exact match to the
 *     old load-time dequant+un-rotate BF16 path up to INT8 activation quantization noise).
 *   - kFmtNVFP4: native sm_120 block-scaled FP4 TC GEMM (cc >= 120), else a clean tiled
 *     dequant-to-BF16 fallback GEMM on sm_86.
 *   - otherwise: resident BF16 cuBLASLt GEMM (raw / load-time-dequantized W4A8 weights). */
int32_t zi_gemm(fdit_zimage* z, const void* x, const ZiLinear& w, void* out, int32_t M, cudaStream_t s) {
    if (w.dev_w == nullptr || w.N <= 0 || w.K <= 0) return FDIT_ZI_ERR_FORMAT;

    if (w.fmt == kFmtINT8 && w.convrot && w.dev_scale != nullptr) {
        /* Resident INT8 ConvRot linear (weight_i8 [N,K] + F32 weight_scale [N] in VRAM). */
        if (zi_ensure(&z->d_xq_i8, &z->xq_cap, static_cast<size_t>(M) * w.K) != FDIT_ZI_OK) return FDIT_ZI_ERR_OOM;
        if (zi_ensure(&z->d_xsc, &z->xsc_cap, static_cast<size_t>(M) * sizeof(float)) != FDIT_ZI_OK) return FDIT_ZI_ERR_OOM;
        int8_t* qx = static_cast<int8_t*>(z->d_xq_i8);
        float* sx = static_cast<float*>(z->d_xsc);
        if (fdit_convrot_quant_i8_bf16(x, qx, sx, M, w.K, s) != cudaSuccess) return FDIT_ZI_ERR_CUDA;
        /* Fused mma.sync.m16n8k32.s8 fast path (M>=256, N%128==0, K%64==0, 16B aligned) needs
         * no int32 accumulator; otherwise cuBLASLt IMMA requires scratch_i32[M*N]. */
        int32_t* acc = nullptr;
        const bool fused = (M >= 256) && ((w.N & 127) == 0) && ((w.K & 63) == 0);
        if (!fused) {
            if (zi_ensure(&z->d_i32_acc, &z->i32_cap,
                          static_cast<size_t>(M) * static_cast<size_t>(w.N) * sizeof(int32_t)) != FDIT_ZI_OK)
                return FDIT_ZI_ERR_OOM;
            acc = static_cast<int32_t*>(z->d_i32_acc);
        }
        if (fdit_int8_gemm_bf16(z->lt, qx, static_cast<const int8_t*>(w.dev_w), sx,
                                static_cast<const float*>(w.dev_scale), nullptr, out, acc,
                                z->lt_ws, z->lt_ws_bytes, M, w.N, w.K, s) != cudaSuccess)
            return FDIT_ZI_ERR_CUDA;
        return FDIT_ZI_OK;
    }

    if (w.fmt == kFmtNVFP4 && w.dev_scale != nullptr) {
        if (z->native_nvfp4) {
            /* Native Blackwell sm_120 NVFP4 block-scaled Tensor Core GEMM (W4A4 E2M1 + UE4M3 g16). */
            const int32_t m_pad128 = ((M + 127) / 128) * 128;
            if (zi_ensure(&z->d_xq_u8, &z->xqu_cap,
                          static_cast<size_t>(m_pad128) * static_cast<size_t>(w.K / 2)) != FDIT_ZI_OK)
                return FDIT_ZI_ERR_OOM;
            const size_t bs_need = fdit_nvfp4_bscale_bytes(M, w.K);
            if (bs_need == 0 || zi_ensure(&z->d_nv_bs, &z->nvbs_cap, bs_need) != FDIT_ZI_OK) return FDIT_ZI_ERR_OOM;
            if (z->d_nv_ts == nullptr && cudaMalloc(&z->d_nv_ts, sizeof(float)) != cudaSuccess) return FDIT_ZI_ERR_OOM;
            if (z->d_nv_ab == nullptr && cudaMalloc(&z->d_nv_ab, 2 * sizeof(float)) != cudaSuccess) return FDIT_ZI_ERR_OOM;
            if (fdit_nvfp4_quant_bf16(x, nullptr, z->d_xq_u8, z->d_nv_bs, z->d_nv_ts, M, w.K, s) != cudaSuccess)
                return FDIT_ZI_ERR_CUDA;
            if (fdit_nvfp4_gemm_bf16(z->lt, z->d_xq_u8, w.dev_w, z->d_nv_bs, w.dev_scale, z->d_nv_ts, w.tscale,
                                     z->d_nv_ab, nullptr, out, z->lt_ws, z->lt_ws_bytes,
                                     M, w.N, w.K, s) != cudaSuccess)
                return FDIT_ZI_ERR_CUDA;
            return FDIT_ZI_OK;
        }
        /* sm_86 fallback: dequantize N-tiles of the resident packed weights to a BF16 scratch
         * tile and run the battle-tested BF16 cuBLASLt GEMM per tile (strided D2D into out). */
        constexpr int32_t kTile = 512; /* multiple of 128 -> swizzled row-block aligned */
        if (zi_ensure(&z->d_fbtile, &z->fbt_cap,
                      static_cast<size_t>(kTile) * static_cast<size_t>(w.K) * sizeof(__nv_bfloat16)) != FDIT_ZI_OK)
            return FDIT_ZI_ERR_OOM;
        if (zi_ensure(&z->d_fbout, &z->fbout_cap,
                      static_cast<size_t>(M) * static_cast<size_t>(kTile) * sizeof(__nv_bfloat16)) != FDIT_ZI_OK)
            return FDIT_ZI_ERR_OOM;
        const int32_t ng = w.K >> 4;
        const int32_t ncb = (ng + 3) / 4;
        for (int32_t n0 = 0; n0 < w.N; n0 += kTile) {
            const int32_t tn = (w.N - n0 < kTile) ? (w.N - n0) : kTile;
            const uint8_t* qd = static_cast<const uint8_t*>(w.dev_w) + static_cast<size_t>(n0) * static_cast<size_t>(w.K / 2);
            const uint8_t* bs = static_cast<const uint8_t*>(w.dev_scale) +
                                static_cast<size_t>(static_cast<uint32_t>(n0) >> 7) * static_cast<size_t>(ncb) * 512u;
            zi_deq_nvfp4_bf16<<<(static_cast<int64_t>(tn) * w.K + 255) / 256, 256, 0, s>>>(
                qd, bs, w.tscale, static_cast<__nv_bfloat16*>(z->d_fbtile), tn, w.K);
            if (fdit_bf16_gemm_bf16(z->lt, x, z->d_fbtile, z->d_fbout, z->lt_ws, z->lt_ws_bytes,
                                    M, tn, w.K, s) != cudaSuccess) return FDIT_ZI_ERR_CUDA;
            if (cudaMemcpy2DAsync(static_cast<__nv_bfloat16*>(out) + n0, w.N * sizeof(__nv_bfloat16),
                                  z->d_fbout, tn * sizeof(__nv_bfloat16),
                                  tn * sizeof(__nv_bfloat16), M,
                                  cudaMemcpyDeviceToDevice, s) != cudaSuccess) return FDIT_ZI_ERR_CUDA;
        }
        return FDIT_ZI_OK;
    }

    if (fdit_bf16_gemm_bf16(z->lt, x, static_cast<const void*>(w.dev_w), out, z->lt_ws, z->lt_ws_bytes,
                            M, w.N, w.K, s) != cudaSuccess) return FDIT_ZI_ERR_CUDA;
    return FDIT_ZI_OK;
}

__global__ void zi_bias_add_bf16(__nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ bias,
                                 int32_t M, int32_t N) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int64_t>(M) * N) return;
    out[idx] = __float2bfloat16_rn(__bfloat162float(out[idx]) + __bfloat162float(bias[idx % N]));
}

int32_t zi_linear_bias(fdit_zimage* z, const ZiLinear& w, void* out, int32_t M, cudaStream_t s) {
    (void)z; /* bias add is engine-agnostic */
    if (w.dev_bias == nullptr) return FDIT_ZI_OK;
    if (!zi_use_legacy() && (w.N % 8) == 0) {
        const int32_t N8 = w.N / 8;
        const dim3 g((N8 + 255) / 256, M);
        zi_bias_add_u4_sol_kernel<<<g, 256, 0, s>>>(
            static_cast<uint4*>(out), static_cast<const uint4*>(w.dev_bias), M, N8);
        return FDIT_ZI_OK;
    }
    const int64_t total = static_cast<int64_t>(M) * w.N;
    zi_bias_add_bf16<<<(total + 255) / 256, 256, 0, s>>>(
        static_cast<__nv_bfloat16*>(out), static_cast<const __nv_bfloat16*>(w.dev_bias), M, w.N);
    return FDIT_ZI_OK;
}

/* QKV GEMM: fused b.qkv linear OR the separate quantized to_q/to_k/to_v trio (three GEMMs +
 * concat kernel into d_qkv [M, 3*3840]). Used by both zi_run_block and the context-refiner. */
int32_t zi_qkv_gemm(fdit_zimage* z, ZiBlock& b, const void* x, int32_t M, cudaStream_t s) {
    if (!b.qkv_trio) return zi_gemm(z, x, b.qkv, z->d_qkv, M, s);
    const size_t need = static_cast<size_t>(M) * 3u * kDim * sizeof(__nv_bfloat16);
    if (zi_ensure(&z->d_trio, &z->trio_cap, need) != FDIT_ZI_OK) return FDIT_ZI_ERR_OOM;
    __nv_bfloat16* t = static_cast<__nv_bfloat16*>(z->d_trio);
    if (zi_gemm(z, x, b.qkv_q, t, M, s) != FDIT_ZI_OK) return FDIT_ZI_ERR_CUDA;
    if (zi_gemm(z, x, b.qkv_k, t + static_cast<size_t>(M) * kDim, M, s) != FDIT_ZI_OK) return FDIT_ZI_ERR_CUDA;
    if (zi_gemm(z, x, b.qkv_v, t + static_cast<size_t>(M) * kDim * 2u, M, s) != FDIT_ZI_OK) return FDIT_ZI_ERR_CUDA;
    if (!zi_use_legacy()) {
        const int32_t D8 = kDim / 8;
        const dim3 g((D8 + 255) / 256, M);
        zi_concat_qkv_u4_sol_kernel<<<g, 256, 0, s>>>(
            static_cast<uint4*>(z->d_qkv),
            reinterpret_cast<const uint4*>(t),
            reinterpret_cast<const uint4*>(t + static_cast<size_t>(M) * kDim),
            reinterpret_cast<const uint4*>(t + static_cast<size_t>(M) * kDim * 2u), M, D8);
        return FDIT_ZI_OK;
    }
    const int64_t total = static_cast<int64_t>(M) * (3 * kDim);
    zi_concat_qkv_bf16<<<(total + 255) / 256, 256, 0, s>>>(
        static_cast<__nv_bfloat16*>(z->d_qkv), t,
        t + static_cast<size_t>(M) * kDim, t + static_cast<size_t>(M) * kDim * 2u, M, kDim);
    return FDIT_ZI_OK;
}

/* QKV bias add: fused b.qkv bias OR the three per-projection bias spans of a trio. */
int32_t zi_qkv_bias(fdit_zimage* z, ZiBlock& b, int32_t M, cudaStream_t s) {
    if (!b.qkv_trio) return zi_linear_bias(z, b.qkv, z->d_qkv, M, s);
    if (b.qkv_q.dev_bias == nullptr && b.qkv_k.dev_bias == nullptr && b.qkv_v.dev_bias == nullptr) return FDIT_ZI_OK;
    if (!zi_use_legacy()) {
        const int32_t D8 = kDim / 8;
        const dim3 g((D8 + 255) / 256, M);
        zi_bias_add_qkv_trio_u4_sol_kernel<<<g, 256, 0, s>>>(
            static_cast<uint4*>(z->d_qkv),
            static_cast<const uint4*>(b.qkv_q.dev_bias),
            static_cast<const uint4*>(b.qkv_k.dev_bias),
            static_cast<const uint4*>(b.qkv_v.dev_bias), M, D8);
        return FDIT_ZI_OK;
    }
    const int64_t total = static_cast<int64_t>(M) * (3 * kDim);
    zi_bias_add_qkv_trio_bf16<<<(total + 255) / 256, 256, 0, s>>>(
        static_cast<__nv_bfloat16*>(z->d_qkv),
        static_cast<const __nv_bfloat16*>(b.qkv_q.dev_bias),
        static_cast<const __nv_bfloat16*>(b.qkv_k.dev_bias),
        static_cast<const __nv_bfloat16*>(b.qkv_v.dev_bias), M, kDim);
    return FDIT_ZI_OK;
}

/* Attention dispatch on fused qkv [Ntot, 3*H*128]. */
int32_t zi_attn(fdit_zimage* z, int32_t Ntot, cudaStream_t s) {
    const int32_t H = kNHeads;
    if (z->attn_mode == FDIT_ZI_ATTN_FLASH_BF16) {
        return (fdit_flash_attn_qkv_bf16(z->d_qkv, z->d_attn_out, Ntot, H, s) == cudaSuccess) ? FDIT_ZI_OK : FDIT_ZI_ERR_CUDA;
    }
    const int32_t sol = (z->attn_mode == FDIT_ZI_ATTN_SPARGE) ? 1 : 0;
    size_t need = fdit_sage_attn_workspace_bytes(Ntot, H, sol);
    if (need > z->attn_ws_bytes) {
        if (z->d_attn_ws != nullptr) cudaFree(z->d_attn_ws);
        z->d_attn_ws = nullptr; z->attn_ws_bytes = 0;
        if (cudaMalloc(&z->d_attn_ws, need) != cudaSuccess) return FDIT_ZI_ERR_OOM;
        z->attn_ws_bytes = need;
    }
    cudaError_t e;
    if (z->attn_mode == FDIT_ZI_ATTN_SPARGE) {
        e = fdit_sage_attn_qkv_sparge_bf16(z->d_qkv, z->d_attn_out, z->d_attn_ws, z->attn_ws_bytes,
                                           Ntot, H, 2.5f, 0.55f, s);
    } else {
        e = fdit_sage_attn_qkv_bf16(z->d_qkv, z->d_attn_out, z->d_attn_ws, z->attn_ws_bytes,
                                    Ntot, H, sol, 2.5f, s);
    }
    return (e == cudaSuccess) ? FDIT_ZI_OK : FDIT_ZI_ERR_CUDA;
}

/* One modulated / unmodulated block pass over seq [M, DIM]. */
int32_t zi_run_block(fdit_zimage* z, ZiBlock& b, void* seq, int32_t M,
                     const __nv_bfloat16* mod /* [15360] or NULL */, void* scratch_a, void* scratch_b,
                     cudaStream_t s) {
    /* FD-W32d: dynamic per-call opt-out (getenv read on EVERY call, zero caching). */
    const bool legacy = zi_use_legacy();
    const int32_t D8 = kDim / 8;
    /* Sandwich norm1 (RMSNorm 3840,1e-5) + (1+scale_msa) -> qkv gemm -> headnorm+rope3d
     * -> attention -> out proj -> SANDWICH norm2 -> tanh-gate add. */
    if (legacy) {
        zi_rmsnorm_mod_bf16<<<M, 256, 0, s>>>(static_cast<const __nv_bfloat16*>(seq), static_cast<__nv_bfloat16*>(scratch_a),
                                         static_cast<const __nv_bfloat16*>(b.n1.dev_w),
                                         (mod != nullptr) ? reinterpret_cast<const __nv_bfloat16*>(mod) : nullptr,
                                         M, kDim, kNormEps);
    } else {
        zi_rmsnorm_mod_u4_sol_kernel<<<M, 256, 0, s>>>(
            static_cast<const uint4*>(seq), static_cast<uint4*>(scratch_a),
            static_cast<const uint4*>(b.n1.dev_w),
            (mod != nullptr) ? reinterpret_cast<const uint4*>(mod) : nullptr,
            M, D8, kNormEps);
    }
    if (zi_qkv_gemm(z, b, scratch_a, M, s) != FDIT_ZI_OK) return FDIT_ZI_ERR_CUDA;
    if (zi_qkv_bias(z, b, M, s) != FDIT_ZI_OK) return FDIT_ZI_ERR_CUDA;
    /* positions live in d_pos [M, 3]. */
    if (legacy) {
        zi_qk_headnorm_rope3d_bf16<<<dim3(M, kNHeads), 64, 0, s>>>(
            static_cast<__nv_bfloat16*>(z->d_qkv),
            static_cast<const __nv_bfloat16*>(b.norm_q.dev_w), static_cast<const __nv_bfloat16*>(b.norm_k.dev_w),
            static_cast<const float*>(z->d_pos), M, kNHeads, kNormEps, log2f(kRopeTheta));
    } else {
        zi_qk_headnorm_rope3d_warp_sol_kernel<<<dim3(M, (kNHeads + 3) / 4), 128, 0, s>>>(
            static_cast<__nv_bfloat16*>(z->d_qkv),
            static_cast<const __nv_bfloat16*>(b.norm_q.dev_w), static_cast<const __nv_bfloat16*>(b.norm_k.dev_w),
            static_cast<const float*>(z->d_pos), M, kNHeads, kNormEps, log2f(kRopeTheta));
    }
    if (zi_attn(z, M, s) != FDIT_ZI_OK) return FDIT_ZI_ERR_CUDA;
    /* out projection. */
    if (zi_gemm(z, z->d_attn_out, b.out, scratch_b, M, s) != FDIT_ZI_OK) return FDIT_ZI_ERR_CUDA;
    zi_linear_bias(z, b.out, scratch_b, M, s);
    /* SANDWICH norm2 on the attn output (scratch_a is free: norm1 output was consumed). */
    if (legacy) {
        zi_rmsnorm_mod_bf16<<<M, 256, 0, s>>>(static_cast<const __nv_bfloat16*>(scratch_b), static_cast<__nv_bfloat16*>(scratch_a),
                                         static_cast<const __nv_bfloat16*>(b.n2.dev_w), nullptr,
                                         M, kDim, kNormEps);
        /* x += tanh(gate_msa) * norm2(attn_proj). */
        {
            const int64_t total = static_cast<int64_t>(M) * kDim;
            const __nv_bfloat16* gate = (mod != nullptr)
                ? reinterpret_cast<const __nv_bfloat16*>(mod) + kDim : nullptr;
            zi_tanh_gate_add_bf16<<<(total + 255) / 256, 256, 0, s>>>(
                static_cast<__nv_bfloat16*>(seq), static_cast<const __nv_bfloat16*>(scratch_a),
                gate, M, kDim);
        }
    } else {
        /* FUSED: seq += (gate ? tanh(gate) : 1) * rmsnorm(scratch_b) — no scratch round-trip. */
        const __nv_bfloat16* gate = (mod != nullptr)
            ? reinterpret_cast<const __nv_bfloat16*>(mod) + kDim : nullptr;
        zi_sandwich_rmsnorm_gate_add_u4_sol_kernel<<<M, 256, 0, s>>>(
            static_cast<uint4*>(seq), static_cast<const uint4*>(scratch_b),
            static_cast<const uint4*>(b.n2.dev_w),
            (gate != nullptr) ? reinterpret_cast<const uint4*>(gate) : nullptr,
            M, D8, kNormEps);
    }
    /* ffn: norm1 (RMSNorm) + (1+scale_mlp) -> w1/w3 -> silu*mul -> w2 -> norm2 -> tanh-gate add. */
    if (legacy) {
        zi_rmsnorm_mod_bf16<<<M, 256, 0, s>>>(static_cast<const __nv_bfloat16*>(seq), static_cast<__nv_bfloat16*>(scratch_a),
                                         static_cast<const __nv_bfloat16*>(b.f1.dev_w),
                                         (mod != nullptr) ? reinterpret_cast<const __nv_bfloat16*>(mod) + 2 * kDim : nullptr,
                                         M, kDim, kNormEps);
    } else {
        zi_rmsnorm_mod_u4_sol_kernel<<<M, 256, 0, s>>>(
            static_cast<const uint4*>(seq), static_cast<uint4*>(scratch_a),
            static_cast<const uint4*>(b.f1.dev_w),
            (mod != nullptr) ? reinterpret_cast<const uint4*>(mod + 2 * kDim) : nullptr,
            M, D8, kNormEps);
    }
    /* w1 (gate) and w3 (up) share the same input: two GEMMs into [M, 2*kMlpH] halves. */
    if (zi_gemm(z, scratch_a, b.w1, static_cast<__nv_bfloat16*>(z->d_gu), M, s) != FDIT_ZI_OK) return FDIT_ZI_ERR_CUDA;
    if (zi_gemm(z, scratch_a, b.w3, static_cast<__nv_bfloat16*>(z->d_gu) + static_cast<size_t>(M) * kMlpH, M, s) != FDIT_ZI_OK) return FDIT_ZI_ERR_CUDA;
    /* silu(gate) * up in-place on the gate half. */
    {
        const int64_t total = static_cast<int64_t>(M) * kMlpH;
        if (legacy) {
            /* fused kernel: reuse fdit_silu_bf16 on gate half then multiply — single custom kernel below. */
            zi_silu_mul_kernel<<<(total + 255) / 256, 256, 0, s>>>(
                static_cast<__nv_bfloat16*>(z->d_gu), static_cast<const __nv_bfloat16*>(z->d_gu) + static_cast<size_t>(M) * kMlpH,
                M, kMlpH);
        } else {
            zi_silu_mul_u4_sol_kernel<<<static_cast<int32_t>((total / 8 + 255) / 256), 256, 0, s>>>(
                static_cast<uint4*>(z->d_gu),
                reinterpret_cast<const uint4*>(static_cast<__nv_bfloat16*>(z->d_gu) + static_cast<size_t>(M) * kMlpH),
                total / 8);
        }
    }
    /* w2: [kMlpH -> kDim]. */
    if (zi_gemm(z, z->d_gu, b.w2, scratch_b, M, s) != FDIT_ZI_OK) return FDIT_ZI_ERR_CUDA;
    /* SANDWICH norm2 on the FFN output. */
    if (legacy) {
        zi_rmsnorm_mod_bf16<<<M, 256, 0, s>>>(static_cast<const __nv_bfloat16*>(scratch_b), static_cast<__nv_bfloat16*>(scratch_a),
                                         static_cast<const __nv_bfloat16*>(b.f2.dev_w), nullptr,
                                         M, kDim, kNormEps);
        {
            const int64_t total = static_cast<int64_t>(M) * kDim;
            const __nv_bfloat16* gate = (mod != nullptr)
                ? reinterpret_cast<const __nv_bfloat16*>(mod) + 3 * kDim : nullptr;
            zi_tanh_gate_add_bf16<<<(total + 255) / 256, 256, 0, s>>>(
                static_cast<__nv_bfloat16*>(seq), static_cast<const __nv_bfloat16*>(scratch_a),
                gate, M, kDim);
        }
    } else {
        const __nv_bfloat16* gate = (mod != nullptr)
            ? reinterpret_cast<const __nv_bfloat16*>(mod) + 3 * kDim : nullptr;
        zi_sandwich_rmsnorm_gate_add_u4_sol_kernel<<<M, 256, 0, s>>>(
            static_cast<uint4*>(seq), static_cast<const uint4*>(scratch_b),
            static_cast<const uint4*>(b.f2.dev_w),
            (gate != nullptr) ? reinterpret_cast<const uint4*>(gate) : nullptr,
            M, D8, kNormEps);
    }
    return FDIT_ZI_OK;
}

} /* anonymous namespace */

FDIT_API int32_t fdit_zimage_create(const char* safetensors_path, const FditZImageConfig* cfg_in,
                                    fdit_zimage_t** out_z) {
    if (safetensors_path == nullptr || out_z == nullptr) return FDIT_ZI_ERR_ARG;
    const auto t0 = std::chrono::steady_clock::now();
    FditZImageConfig cfg;
    fdit_zimage_default_config(&cfg);
    if (cfg_in != nullptr) {
        if (cfg_in->shift > 0.0f) cfg.shift = cfg_in->shift;
        if (cfg_in->steps > 0) cfg.steps = cfg_in->steps;
        if (cfg_in->cfg_scale > 0.0f) cfg.cfg_scale = cfg_in->cfg_scale;
        cfg.attn_mode = (cfg_in->attn_mode >= FDIT_ZI_ATTN_FLASH_BF16 && cfg_in->attn_mode <= FDIT_ZI_ATTN_SPARGE)
                        ? cfg_in->attn_mode : FDIT_ZI_ATTN_SAGE_INT8;
        cfg.vae_path = cfg_in->vae_path;
    }

    fdit_zimage* z = new (std::nothrow) fdit_zimage();
    if (z == nullptr) return FDIT_ZI_ERR_OOM;
    z->shift = cfg.shift; z->steps = cfg.steps; z->cfg_scale = cfg.cfg_scale; z->attn_mode = cfg.attn_mode;

    /* 1) mmap + header parse. */
    if (!z->mmap_file.open_ro(safetensors_path)) { delete z; return FDIT_ZI_ERR_IO; }
    if (!fdit::parse_safetensors_header(z->mmap_file.data, z->mmap_file.size, z->data_base_off, z->st_map)) {
        z->mmap_file.close_file(); delete z; return FDIT_ZI_ERR_FORMAT;
    }

    /* 2) Format auto-detect: ComfyUI single-file `[model.diffusion_model.]` vs Diffusers. */
    bool comfy_prefixed = false;
    for (const auto& kv : z->st_map) {
        if (kv.first.compare(0, 22, "model.diffusion_model.") == 0) { comfy_prefixed = true; break; }
    }
    z->fmt = comfy_prefixed ? 0 : 1;
    auto strip = [](const std::string& k) -> std::string {
        return (k.compare(0, 22, "model.diffusion_model.") == 0) ? k.substr(22) : k;
    };
    std::unordered_map<std::string, fdit::StTensorInfo> smap;
    smap.reserve(z->st_map.size());
    for (const auto& kv : z->st_map) {
        if (kv.first == "__metadata__") continue;
        smap.emplace(strip(kv.first), kv.second);
    }
    z->st_map = std::move(smap);

    /* Diffusers detection: `to_q/to_k/to_v` concat keys or `all_x_embedder`. */
    bool diffusers = false;
    for (const auto& kv : z->st_map) {
        if (kv.first.find("to_q") != std::string::npos || kv.first.find("all_x_embedder") != std::string::npos) { diffusers = true; break; }
    }
    if (diffusers) z->fmt = 1;

    /* Variant heuristic: presence of CFG-capable keys (Base/Edit ship guidance embeddings). */
    z->variant = 0;

    /* 3) Layer counts. */
    int32_t max_layer = -1, max_noise = -1, max_ctx = -1;
    for (const auto& kv : z->st_map) {
        const std::string& k = kv.first;
        size_t p;
        if ((p = k.find("layers.")) != std::string::npos && k.find("noise_refiner") == std::string::npos && k.find("context_refiner") == std::string::npos) {
            int32_t idx = atoi(k.c_str() + p + 7);
            max_layer = std::max(max_layer, idx);
        } else if ((p = k.find("noise_refiner.")) != std::string::npos) {
            max_noise = std::max(max_noise, atoi(k.c_str() + p + 14));
        } else if ((p = k.find("context_refiner.")) != std::string::npos) {
            max_ctx = std::max(max_ctx, atoi(k.c_str() + p + 16));
        }
    }
    z->n_layers  = (max_layer >= 0) ? (max_layer + 1) : kNLayers;
    z->n_refiner = std::max({(max_noise + 1), (max_ctx + 1), kNRefiner});

    /* 4) cuBLASLt handle + workspace. */
    if (cublasLtCreate(&z->lt) != CUBLAS_STATUS_SUCCESS) { z->mmap_file.close_file(); delete z; return FDIT_ZI_ERR_CUDA; }
    if (cudaMalloc(&z->lt_ws, kLtWsBytes) != cudaSuccess) { cublasLtDestroy(z->lt); z->mmap_file.close_file(); delete z; return FDIT_ZI_ERR_CUDA; }
    z->lt_ws_bytes = kLtWsBytes;
    /* Native Blackwell sm_120 FP4 Tensor Cores active? (cached once; drives zi_gemm dispatch). */
    z->native_nvfp4 = fdit_nvfp4_is_supported();

    /* 5) Load weights. */
    ZiLoader ld; ld.z = z;
    const uint8_t* base = z->mmap_file.data + z->data_base_off;

    auto load_block = [&](ZiBlock& b, const std::string& prefix, bool modulated) -> int32_t {
        b.modulated = modulated ? 1 : 0;
        const std::string ada = prefix + "adaLN_modulation.0.weight";
        if (modulated) {
            if (ld.load_linear({ada.c_str()}, b.adaLN) != FDIT_ZI_OK) return FDIT_ZI_ERR_FORMAT;
        }
        /* QKV: single fused qkv weight (attn./attention.) OR Diffusers to_q/to_k/to_v concat. */
        std::string qkvw = prefix + "attn.qkv.weight";
        std::string qkvw2 = prefix + "attention.qkv.weight";
        std::string tq = prefix + "attn.to_q.weight", tk = prefix + "attn.to_k.weight", tv = prefix + "attn.to_v.weight";
        std::string tq2 = prefix + "attention.to_q.weight", tk2 = prefix + "attention.to_k.weight", tv2 = prefix + "attention.to_v.weight";
        const fdit::StTensorInfo* qti = ld.find({qkvw.c_str(), qkvw2.c_str()});
        if (qti != nullptr) {
            if (ld.load_linear({qkvw.c_str(), qkvw2.c_str()}, b.qkv) != FDIT_ZI_OK) return FDIT_ZI_ERR_FORMAT;
        } else {
            /* Concat to_q|to_k|to_v into one [3*DIM, K] device buffer at load time
             * (row-major [N_out=3*DIM, K]: gemm output columns [q | k | v] per token
             * == fused qkv layout [N, 3*H*128] consumed by flash/sage attention).
             * Stage EACH projection separately then append — zi_stage_bf16 RESIZES
             * (overwrites from index 0), so one shared vector would clobber q/k!
             * QUANTIZED projections (U8/I8 dtype or NVFP4/W4A8 sidecars — which may ship
             * sidecar-only without a .weight tensor) go through the FULL loader and are
             * either fused device-side (compatible resident formats) or kept as a trio for
             * forward-time three-GEMM + concat (NVFP4 per-projection tscale mismatch!). */
            const fdit::StTensorInfo* a = ld.find({tq.c_str(), tq2.c_str()});
            const fdit::StTensorInfo* c = ld.find({tk.c_str(), tk2.c_str()});
            const fdit::StTensorInfo* d = ld.find({tv.c_str(), tv2.c_str()});
            auto has_q_side = [&ld](const std::string& stem_w) {
                std::string s = stem_w;
                if (s.size() > 7 && s.compare(s.size() - 7, 7, ".weight") == 0) s = s.substr(0, s.size() - 7);
                return ld.find({(s + ".qdata_nvfp4").c_str(), (s + ".weight_scale_2").c_str(),
                                (s + ".weight_s_rel").c_str()}) != nullptr;
            };
            const bool quant_proj =
                ((a != nullptr) && (a->dtype == "U8" || a->dtype == "I8")) ||
                ((c != nullptr) && (c->dtype == "U8" || c->dtype == "I8")) ||
                ((d != nullptr) && (d->dtype == "U8" || d->dtype == "I8")) ||
                has_q_side(tq) || has_q_side(tk) || has_q_side(tv) ||
                has_q_side(tq2) || has_q_side(tk2) || has_q_side(tv2);
            if (!quant_proj) {
                if (a == nullptr || c == nullptr || d == nullptr) return FDIT_ZI_ERR_FORMAT;
                if (a->shape.size() != 2) return FDIT_ZI_ERR_FORMAT;
                const int32_t Kq = static_cast<int32_t>(a->shape[1]);
                std::vector<__nv_bfloat16> qa, ka, va;
                if (zi_stage_bf16(*a, base, qa) != FDIT_ZI_OK) return FDIT_ZI_ERR_FORMAT;
                if (zi_stage_bf16(*c, base, ka) != FDIT_ZI_OK) return FDIT_ZI_ERR_FORMAT;
                if (zi_stage_bf16(*d, base, va) != FDIT_ZI_OK) return FDIT_ZI_ERR_FORMAT;
                if (qa.size() != static_cast<size_t>(kDim) * Kq ||
                    ka.size() != static_cast<size_t>(kDim) * Kq ||
                    va.size() != static_cast<size_t>(kDim) * Kq) return FDIT_ZI_ERR_FORMAT;
                std::vector<__nv_bfloat16> cat;
                cat.reserve(qa.size() + ka.size() + va.size());
                cat.insert(cat.end(), qa.begin(), qa.end());
                cat.insert(cat.end(), ka.begin(), ka.end());
                cat.insert(cat.end(), va.begin(), va.end());
                ZiLinear tmp;
                tmp.N = static_cast<int32_t>(cat.size()) / Kq; /* 3*DIM rows */
                tmp.K = Kq;
                tmp.fmt = kFmtBF16;
                z->bf16_linears++;
                if (zi_upload_bf16(z, cat.data(), cat.size(), &tmp.dev_w, nullptr) != FDIT_ZI_OK) return FDIT_ZI_ERR_CUDA;
                b.qkv = tmp;
            } else {
                ZiLinear ql, kl, vl;
                if (ld.load_linear({tq.c_str(), tq2.c_str()}, ql) != FDIT_ZI_OK) return FDIT_ZI_ERR_FORMAT;
                if (ld.load_linear({tk.c_str(), tk2.c_str()}, kl) != FDIT_ZI_OK) return FDIT_ZI_ERR_FORMAT;
                if (ld.load_linear({tv.c_str(), tv2.c_str()}, vl) != FDIT_ZI_OK) return FDIT_ZI_ERR_FORMAT;
                if (ql.N <= 0 || ql.N != kl.N || kl.N != vl.N || ql.K != kl.K || kl.K != vl.K)
                    return FDIT_ZI_ERR_FORMAT;
                const int32_t Np = ql.N;
                const bool fuse_ok =
                    (ql.fmt == kFmtBF16 && kl.fmt == kFmtBF16 && vl.fmt == kFmtBF16) ||
                    (ql.fmt == kFmtINT8 && kl.fmt == kFmtINT8 && vl.fmt == kFmtINT8 &&
                     ql.convrot == 1 && kl.convrot == 1 && vl.convrot == 1) ||
                    (ql.fmt == kFmtNVFP4 && kl.fmt == kFmtNVFP4 && vl.fmt == kFmtNVFP4 &&
                     (Np % 128) == 0 && ql.tscale == kl.tscale && kl.tscale == vl.tscale);
                if (fuse_ok) {
                    /* Device-side row-major concat of the three projections into one fused
                     * linear. NVFP4 bscale concat is valid because every Np is a multiple of
                     * 128 -> each projection's swizzled buffer starts/ends on a row-block
                     * boundary, so sequential D2D copies tile the fused swizzle exactly. */
                    ZiLinear fused;
                    fused.N = 3 * Np; fused.K = ql.K; fused.fmt = ql.fmt;
                    fused.convrot = ql.convrot; fused.tscale = ql.tscale;
                    auto fail_fuse = [&]() -> int32_t {
                        cudaFree(fused.dev_w); cudaFree(fused.dev_scale); cudaFree(fused.dev_bias);
                        cudaFree(ql.dev_w); cudaFree(kl.dev_w); cudaFree(vl.dev_w);
                        if (ql.dev_scale != nullptr) { cudaFree(ql.dev_scale); cudaFree(kl.dev_scale); cudaFree(vl.dev_scale); }
                        cudaFree(ql.dev_bias); cudaFree(kl.dev_bias); cudaFree(vl.dev_bias);
                        return FDIT_ZI_ERR_CUDA;
                    };
                    size_t prow = 0; /* per-projection weight bytes */
                    if (ql.fmt == kFmtBF16)      prow = static_cast<size_t>(Np) * ql.K * sizeof(__nv_bfloat16);
                    else if (ql.fmt == kFmtINT8) prow = static_cast<size_t>(Np) * ql.K * sizeof(int8_t);
                    else                         prow = static_cast<size_t>(Np) * (ql.K / 2);
                    bool ok = (cudaMalloc(&fused.dev_w, 3 * prow) == cudaSuccess);
                    if (ok) {
                        ok = cudaMemcpy(fused.dev_w, ql.dev_w, prow, cudaMemcpyDeviceToDevice) == cudaSuccess &&
                             cudaMemcpy(static_cast<char*>(fused.dev_w) + prow, kl.dev_w, prow, cudaMemcpyDeviceToDevice) == cudaSuccess &&
                             cudaMemcpy(static_cast<char*>(fused.dev_w) + 2 * prow, vl.dev_w, prow, cudaMemcpyDeviceToDevice) == cudaSuccess;
                    }
                    if (ok && (ql.fmt == kFmtINT8 || ql.fmt == kFmtNVFP4)) {
                        const size_t sprow = (ql.fmt == kFmtINT8) ? static_cast<size_t>(Np) * sizeof(float)
                                                                  : fdit_nvfp4_bscale_bytes(Np, ql.K);
                        ok = (sprow != 0) && (cudaMalloc(&fused.dev_scale, 3 * sprow) == cudaSuccess);
                        if (ok) {
                            ok = cudaMemcpy(fused.dev_scale, ql.dev_scale, sprow, cudaMemcpyDeviceToDevice) == cudaSuccess &&
                                 cudaMemcpy(static_cast<char*>(fused.dev_scale) + sprow, kl.dev_scale, sprow, cudaMemcpyDeviceToDevice) == cudaSuccess &&
                                 cudaMemcpy(static_cast<char*>(fused.dev_scale) + 2 * sprow, vl.dev_scale, sprow, cudaMemcpyDeviceToDevice) == cudaSuccess;
                        }
                    }
                    /* Bias concat [3*Np] BF16 (nullable spans -> zero-filled). */
                    const __nv_bfloat16* bq = static_cast<const __nv_bfloat16*>(ql.dev_bias);
                    const __nv_bfloat16* bk = static_cast<const __nv_bfloat16*>(kl.dev_bias);
                    const __nv_bfloat16* bv = static_cast<const __nv_bfloat16*>(vl.dev_bias);
                    if (ok && (bq != nullptr || bk != nullptr || bv != nullptr)) {
                        ok = (cudaMalloc(&fused.dev_bias, static_cast<size_t>(3 * Np) * sizeof(__nv_bfloat16)) == cudaSuccess);
                        if (ok) {
                            ok = cudaMemset(fused.dev_bias, 0, static_cast<size_t>(3 * Np) * sizeof(__nv_bfloat16)) == cudaSuccess;
                            const size_t bb = static_cast<size_t>(Np) * sizeof(__nv_bfloat16);
                            __nv_bfloat16* db = static_cast<__nv_bfloat16*>(fused.dev_bias);
                            if (ok && bq) ok = cudaMemcpy(db, bq, bb, cudaMemcpyDeviceToDevice) == cudaSuccess;
                            if (ok && bk) ok = cudaMemcpy(db + Np, bk, bb, cudaMemcpyDeviceToDevice) == cudaSuccess;
                            if (ok && bv) ok = cudaMemcpy(db + 2 * Np, bv, bb, cudaMemcpyDeviceToDevice) == cudaSuccess;
                        }
                    }
                    if (!ok) return fail_fuse();
                    b.qkv = fused;
                    /* The per-projection buffers are now owned by `fused` — release them so
                     * zi_free_all never double-frees (ql/kl/vl are scope-local). */
                    cudaFree(ql.dev_w); cudaFree(kl.dev_w); cudaFree(vl.dev_w);
                    if (ql.dev_scale != nullptr) { cudaFree(ql.dev_scale); cudaFree(kl.dev_scale); cudaFree(vl.dev_scale); }
                    cudaFree(ql.dev_bias); cudaFree(kl.dev_bias); cudaFree(vl.dev_bias);
                } else {
                    /* NVFP4 per-projection tscale mismatch (or mixed formats): keep the trio;
                     * zi_qkv_gemm runs three resident GEMMs + concat into d_qkv at forward. */
                    b.qkv_trio = 1; b.qkv_q = ql; b.qkv_k = kl; b.qkv_v = vl;
                }
            }
        }
        /* Per-head QK RMSNorm weights. */
        std::string nq = prefix + "attn.norm_q.weight";
        std::string nq2 = prefix + "attn.q_norm.weight";
        std::string nq3 = prefix + "q_norm.weight";
        std::string nq4 = prefix + "norm_q.weight";
        std::string nq5 = prefix + "attention.q_norm.weight";
        std::string nq6 = prefix + "attention.norm_q.weight";
        std::string nk = prefix + "attn.norm_k.weight";
        std::string nk2 = prefix + "attn.k_norm.weight";
        std::string nk3 = prefix + "k_norm.weight";
        std::string nk4 = prefix + "norm_k.weight";
        std::string nk5 = prefix + "attention.k_norm.weight";
        std::string nk6 = prefix + "attention.norm_k.weight";
        ZiLinear nql, nkl;
        ld.load_linear({nq.c_str(), nq2.c_str(), nq3.c_str(), nq4.c_str(), nq5.c_str(), nq6.c_str()}, nql, 0);
        ld.load_linear({nk.c_str(), nk2.c_str(), nk3.c_str(), nk4.c_str(), nk5.c_str(), nk6.c_str()}, nkl, 0);
        b.norm_q = nql; b.norm_k = nkl;
        /* to_out (ComfyUI wraps it in a Sequential: to_out.0!). */
        std::string ow = prefix + "attn.to_out.weight";
        std::string ow0 = prefix + "attn.to_out.0.weight";
        std::string ow2 = prefix + "attention.to_out.weight";
        std::string ow3 = prefix + "attention.to_out.0.weight";
        std::string ow4 = prefix + "attn.out.weight";
        std::string ow5 = prefix + "attention.out.weight";
        if (ld.load_linear({ow.c_str(), ow0.c_str(), ow2.c_str(), ow3.c_str(), ow4.c_str(), ow5.c_str()}, b.out) != FDIT_ZI_OK) return FDIT_ZI_ERR_FORMAT;
        /* SwiGLU FFN: w1/w2/w3 OR net.0.proj (concat w1|w3) + net.2 (ffn.* or feed_forward.*). */
        std::string w1 = prefix + "ffn.w1.weight", w2 = prefix + "ffn.w2.weight", w3 = prefix + "ffn.w3.weight";
        std::string p0 = prefix + "ffn.net.0.proj.weight", p2 = prefix + "ffn.net.2.weight";
        std::string w1b = prefix + "feed_forward.w1.weight", w2b = prefix + "feed_forward.w2.weight", w3b = prefix + "feed_forward.w3.weight";
        std::string p0b = prefix + "feed_forward.net.0.proj.weight", p2b = prefix + "feed_forward.net.2.weight";
        if (ld.find({w1.c_str(), w1b.c_str()}) != nullptr) {
            if (ld.load_linear({w1.c_str(), w1b.c_str()}, b.w1, 0) != FDIT_ZI_OK) return FDIT_ZI_ERR_FORMAT;
            if (ld.load_linear({w2.c_str(), w2b.c_str()}, b.w2, 0) != FDIT_ZI_OK) return FDIT_ZI_ERR_FORMAT;
            if (ld.load_linear({w3.c_str(), w3b.c_str()}, b.w3, 0) != FDIT_ZI_OK) return FDIT_ZI_ERR_FORMAT;
        } else {
            /* net.0.proj is [2*kMlpH, kDim] concat of (w1 | w3): split at load time. */
            const fdit::StTensorInfo* pt = ld.find({p0.c_str(), p0b.c_str()});
            if (pt == nullptr) return FDIT_ZI_ERR_FORMAT;
            std::vector<__nv_bfloat16> full;
            if (zi_stage_bf16(*pt, base, full) != FDIT_ZI_OK) return FDIT_ZI_ERR_FORMAT;
            if (pt->shape.size() != 2 || pt->shape[1] != kDim) return FDIT_ZI_ERR_FORMAT;
            const int32_t rows = static_cast<int32_t>(pt->shape[0]) / 2; /* [2*kMlpH, kDim] split */
            ZiLinear l1, l3;
            l1.N = rows; l1.K = kDim; l1.fmt = kFmtBF16; z->bf16_linears += 2;
            l3.N = rows; l3.K = kDim; l3.fmt = kFmtBF16;
            if (zi_upload_bf16(z, full.data(), static_cast<size_t>(rows) * kDim, &l1.dev_w, nullptr) != FDIT_ZI_OK) return FDIT_ZI_ERR_CUDA;
            if (zi_upload_bf16(z, full.data() + static_cast<size_t>(rows) * kDim, static_cast<size_t>(rows) * kDim, &l3.dev_w, nullptr) != FDIT_ZI_OK) return FDIT_ZI_ERR_CUDA;
            b.w1 = l1; b.w3 = l3;
            if (ld.load_linear({p2.c_str(), p2b.c_str()}, b.w2, 0) != FDIT_ZI_OK) return FDIT_ZI_ERR_FORMAT;
        }
        /* Sandwich norms. */
        std::string a1 = prefix + "attn_norm1.weight", a2 = prefix + "attn_norm2.weight";
        std::string f1 = prefix + "ffn_norm1.weight",  f2 = prefix + "ffn_norm2.weight";
        std::string a1b = prefix + "norm1.weight", a2b = prefix + "norm2.weight";
        std::string a1c = prefix + "attention_norm1.weight", a2c = prefix + "attention_norm2.weight";
        ld.load_linear({a1.c_str(), a1b.c_str(), a1c.c_str()}, b.n1, 0);
        ld.load_linear({a2.c_str(), a2b.c_str(), a2c.c_str()}, b.n2, 0);
        std::string f1b = prefix + "ffn_norm1.weight";
        std::string f2b = prefix + "ffn_norm2.weight";
        ld.load_linear({f1.c_str(), f1b.c_str()}, b.f1, 0);
        ld.load_linear({f2.c_str(), f2b.c_str()}, b.f2, 0);
        return FDIT_ZI_OK;
    };

    z->blocks.resize(z->n_refiner + z->n_layers);
    for (int32_t i = 0; i < z->n_refiner; ++i) {
        if (load_block(z->blocks[i], "noise_refiner." + std::to_string(i) + ".", true) != FDIT_ZI_OK) { zi_free_all(z); z->mmap_file.close_file(); delete z; return FDIT_ZI_ERR_FORMAT; }
    }
    for (int32_t i = 0; i < z->n_layers; ++i) {
        if (load_block(z->blocks[z->n_refiner + i], "layers." + std::to_string(i) + ".", true) != FDIT_ZI_OK) { zi_free_all(z); z->mmap_file.close_file(); delete z; return FDIT_ZI_ERR_FORMAT; }
    }
    z->ctx_blocks.resize(z->n_refiner);
    for (int32_t i = 0; i < z->n_refiner; ++i) {
        if (load_block(z->ctx_blocks[i], "context_refiner." + std::to_string(i) + ".", false) != FDIT_ZI_OK) { zi_free_all(z); z->mmap_file.close_file(); delete z; return FDIT_ZI_ERR_FORMAT; }
    }

    /* Embedders. */
    {
        std::vector<const char*> xe = {"x_embedder.weight", "patch_embed.proj.weight", "all_x_embedder.weight",
                                       "all_x_embedder.2-1.weight", "all_x_embedder.2.weight", "all_x_embedder.1.weight",
                                       "all_x_embedder.proj.weight", "x_embedder.proj.weight", "img_in.weight", "x_in.weight"};
        if (ld.load_linear(xe, z->x_embed) != FDIT_ZI_OK) { zi_free_all(z); z->mmap_file.close_file(); delete z; return FDIT_ZI_ERR_FORMAT; }
        std::vector<const char*> cn = {"cap_embedder.norm.weight", "cap_norm.weight", "all_cap_embedder.norm.weight",
                                       "cap_embedder.0.weight",
                                       "all_cap_embedder.1.norm.weight", "cap_embed.norm.weight", "txt_norm.weight"};
        ZiLinear cnl; ld.load_linear(cn, cnl, 0); z->cap_norm = cnl;
        std::vector<const char*> cl = {"cap_embedder.linear.weight", "cap_in.weight", "all_cap_embedder.linear.weight",
                                       "all_cap_embedder.2.linear.weight", "cap_embed.linear.weight", "txt_in.weight",
                                       "cap_embedder.1.weight"};
        if (ld.load_linear(cl, z->cap_lin) != FDIT_ZI_OK) { zi_free_all(z); z->mmap_file.close_file(); delete z; return FDIT_ZI_ERR_FORMAT; }
        std::vector<const char*> t0 = {"t_embedder.mlp.0.weight", "time_in.0.weight"};
        if (ld.load_linear(t0, z->t_mlp0) != FDIT_ZI_OK) { zi_free_all(z); z->mmap_file.close_file(); delete z; return FDIT_ZI_ERR_FORMAT; }
        std::vector<const char*> t2 = {"t_embedder.mlp.2.weight", "time_in.2.weight"};
        if (ld.load_linear(t2, z->t_mlp2) != FDIT_ZI_OK) { zi_free_all(z); z->mmap_file.close_file(); delete z; return FDIT_ZI_ERR_FORMAT; }
        std::vector<const char*> fa = {"final_layer.adaLN_modulation.1.weight", "final_layer.adaLN_modulation.0.weight",
                                       "all_final_layer.2-1.adaLN_modulation.1.weight",
                                       "all_final_layer.2-1", "all_final_layer.2.weight", "all_final_layer.1.weight",
                                       "final_layer.adaLN_modulation.weight", "final_layer.modulation.weight"};
        if (ld.load_linear(fa, z->final_adaLN) != FDIT_ZI_OK) { zi_free_all(z); z->mmap_file.close_file(); delete z; return FDIT_ZI_ERR_FORMAT; }
        std::vector<const char*> fl = {"final_layer.linear.weight", "proj_out.weight", "final_layer.proj.weight",
                                       "final_layer.proj_out.weight", "all_final_layer.2-1.linear.weight",
                                       "all_final_layer.2.linear.weight", "all_final_layer.1.linear.weight"};
        if (ld.load_linear(fl, z->final_lin) != FDIT_ZI_OK) { zi_free_all(z); z->mmap_file.close_file(); delete z; return FDIT_ZI_ERR_FORMAT; }
        /* Pad tokens (optional learned embeddings; zero otherwise). */
        std::vector<const char*> cpt = {"cap_pad_token", "cap_pad_token.weight"};
        ZiLinear cptl; ld.load_linear(cpt, cptl, 0); z->cap_pad_tok = cptl;
        std::vector<const char*> xpt = {"x_pad_token", "x_pad_token.weight"};
        ZiLinear xptl; ld.load_linear(xpt, xptl, 0); z->x_pad_tok = xptl;
    }

    /* 6) Optional VAE for generate_rgb8. */
    if (cfg.vae_path != nullptr && cfg.vae_path[0] != '\0') {
        if (fdit_flux2_vae_create(cfg.vae_path, &z->vae) != 0) { zi_free_all(z); z->mmap_file.close_file(); delete z; return FDIT_ZI_ERR_IO; }
    }

    /* 7) Linux MADV_DONTNEED: drop page-cache pages of every uploaded tensor region. */
#ifdef __linux__
    for (const auto& kv : z->st_map) {
        /* begin/end are offsets relative to the DATA base (post-header); clamp to the
         * mapped data extent so round-up never touches unmapped pages. */
        const uint64_t lo = std::min<uint64_t>(z->data_base_off + kv.second.begin, z->mmap_file.size);
        const uint64_t hi = std::min<uint64_t>(z->data_base_off + kv.second.end, z->mmap_file.size);
        zi_madvise_dontneed_range(z->mmap_file.data, lo, hi);
    }
#endif

    z->is_loaded = 1;
    const auto t1 = std::chrono::steady_clock::now();
    z->load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    *out_z = z;
    return FDIT_ZI_OK;
}

FDIT_API int32_t fdit_zimage_set_attn_mode(fdit_zimage_t* z, int32_t mode) {
    if (z == nullptr || !z->is_loaded) return FDIT_ZI_ERR_ARG;
    if (mode < FDIT_ZI_ATTN_FLASH_BF16 || mode > FDIT_ZI_ATTN_SPARGE) return FDIT_ZI_ERR_ARG;
    z->attn_mode = mode;
    return FDIT_ZI_OK;
}

namespace {

/* Grow-on-demand device scratch helper (never passes host pointers to kernels!). */
int32_t zi_ensure(void** p, size_t* cap, size_t need) {
    if (*cap >= need && *p != nullptr) return FDIT_ZI_OK;
    if (*p != nullptr) cudaFree(*p);
    *p = nullptr;
    if (cudaMalloc(p, need) != cudaSuccess) return FDIT_ZI_ERR_OOM;
    *cap = need; /* track capacity so repeat calls never re-malloc! */
    return FDIT_ZI_OK;
}

/* Device-side forward: dev_x / dev_vel are CUDA DEVICE pointers ([16, lat_h, lat_w] F32). */
int32_t zi_forward_impl(fdit_zimage* z, const void* cap_emb_bf16, int32_t cap_is_device, int32_t cap_len,
                        const float* dev_x, int32_t lat_h, int32_t lat_w, float sigma,
                        float* dev_vel, cudaStream_t s) {
    if (z == nullptr || !z->is_loaded) return FDIT_ZI_ERR_ARG;
    if (cap_emb_bf16 == nullptr || cap_len <= 0 || dev_x == nullptr || dev_vel == nullptr) return FDIT_ZI_ERR_ARG;
    if (lat_h <= 0 || lat_w <= 0 || (lat_h % kPatch) != 0 || (lat_w % kPatch) != 0) return FDIT_ZI_ERR_ARG;

    const int32_t Nx = (lat_h / kPatch) * (lat_w / kPatch);
    const int32_t cap_pad = ((cap_len + kPadMult - 1) / kPadMult) * kPadMult;
    const int32_t x_pad   = ((Nx + kPadMult - 1) / kPadMult) * kPadMult;
    const int32_t Ntot    = cap_pad + x_pad;

    /* Scratch grow-on-demand. */
    auto ensure = [](void** p, size_t* cap, size_t need) -> int32_t {
        if (*cap >= need && *p != nullptr) return FDIT_ZI_OK;
        if (*p != nullptr) cudaFree(*p);
        *p = nullptr;
        if (cudaMalloc(p, need) != cudaSuccess) return FDIT_ZI_ERR_OOM;
        *cap = need; /* track capacity so repeat calls never re-malloc! */
        return FDIT_ZI_OK;
    };
    if (ensure(&z->d_cap_in, &z->cap_in_cap, static_cast<size_t>(cap_len) * kCapDim * sizeof(__nv_bfloat16)) != FDIT_ZI_OK) return FDIT_ZI_ERR_OOM;
    if (ensure(&z->d_cap_ref, &z->cap_ref_cap, static_cast<size_t>(cap_pad) * kDim * sizeof(__nv_bfloat16)) != FDIT_ZI_OK) return FDIT_ZI_ERR_OOM;
    if (ensure(&z->d_x_tok, &z->x_tok_cap, static_cast<size_t>(x_pad) * kDim * sizeof(__nv_bfloat16)) != FDIT_ZI_OK) return FDIT_ZI_ERR_OOM;
    if (ensure(&z->d_seq, &z->seq_cap, static_cast<size_t>(Ntot) * kDim * sizeof(__nv_bfloat16)) != FDIT_ZI_OK) return FDIT_ZI_ERR_OOM;
    if (ensure(&z->d_pos, &z->pos_cap, static_cast<size_t>(Ntot) * 3 * sizeof(float)) != FDIT_ZI_OK) return FDIT_ZI_ERR_OOM;
    if (ensure(&z->d_qkv, &z->qkv_cap, static_cast<size_t>(Ntot) * 3 * kDim * sizeof(__nv_bfloat16)) != FDIT_ZI_OK) return FDIT_ZI_ERR_OOM;
    if (ensure(&z->d_attn_out, &z->attn_cap, static_cast<size_t>(Ntot) * kDim * sizeof(__nv_bfloat16)) != FDIT_ZI_OK) return FDIT_ZI_ERR_OOM;
    if (ensure(&z->d_gu, &z->gu_cap, static_cast<size_t>(Ntot) * 2 * kMlpH * sizeof(__nv_bfloat16)) != FDIT_ZI_OK) return FDIT_ZI_ERR_OOM;
    if (ensure(&z->d_tmp, &z->tmp_cap, static_cast<size_t>(Ntot) * kDim * sizeof(__nv_bfloat16)) != FDIT_ZI_OK) return FDIT_ZI_ERR_OOM;
    if (ensure(&z->d_tmp2, &z->tmp2_cap, static_cast<size_t>(Ntot) * kMlpH * sizeof(__nv_bfloat16)) != FDIT_ZI_OK) return FDIT_ZI_ERR_OOM;
    if (ensure(&z->d_c, &z->c_cap, static_cast<size_t>(kFreqDim) * sizeof(__nv_bfloat16)) != FDIT_ZI_OK) return FDIT_ZI_ERR_OOM;
    const int64_t lat_elems = static_cast<int64_t>(kInCh) * lat_h * lat_w;
    if (ensure(&z->d_latent, &z->latent_cap, static_cast<size_t>(lat_elems) * sizeof(float)) != FDIT_ZI_OK) return FDIT_ZI_ERR_OOM;
    if (ensure(&z->d_vel_bf16, &z->vel_cap, static_cast<size_t>(lat_elems) * sizeof(__nv_bfloat16)) != FDIT_ZI_OK) return FDIT_ZI_ERR_OOM;

    /* 1) Upload caption features (host -> device with explicit sizeof!). */
    if (!cap_is_device) {
        if (cudaMemcpyAsync(z->d_cap_in, cap_emb_bf16, static_cast<size_t>(cap_len) * kCapDim * sizeof(__nv_bfloat16),
                            cudaMemcpyHostToDevice, s) != cudaSuccess) return FDIT_ZI_ERR_CUDA;
    } else {
        if (cudaMemcpyAsync(z->d_cap_in, cap_emb_bf16, static_cast<size_t>(cap_len) * kCapDim * sizeof(__nv_bfloat16),
                            cudaMemcpyDeviceToDevice, s) != cudaSuccess) return FDIT_ZI_ERR_CUDA;
    }

    /* 2) cap_embedder: RMSNorm(2560, 1e-5) -> Linear(2560->3840, bias). */
    if (zi_use_legacy()) {
        zi_rmsnorm_rows_bf16<<<cap_len, 256, 0, s>>>(static_cast<const __nv_bfloat16*>(z->d_cap_in),
            static_cast<__nv_bfloat16*>(z->d_tmp), static_cast<const __nv_bfloat16*>(z->cap_norm.dev_w),
            cap_len, kCapDim, kNormEps);
    } else {
        zi_rmsnorm_mod_u4_sol_kernel<<<cap_len, 256, 0, s>>>(
            static_cast<const uint4*>(z->d_cap_in), static_cast<uint4*>(z->d_tmp),
            static_cast<const uint4*>(z->cap_norm.dev_w), nullptr,
            cap_len, kCapDim / 8, kNormEps);
    }
    if (zi_gemm(z, z->d_tmp, z->cap_lin, z->d_cap_ref, cap_len, s) != FDIT_ZI_OK) return FDIT_ZI_ERR_CUDA;
    zi_linear_bias(z, z->cap_lin, z->d_cap_ref, cap_len, s);

    /* 3) Patchify latent -> [Nx, 64] -> x_embedder Linear(64->3840). */
    zi_patchify_f32_bf16<<<Nx, 64, 0, s>>>(dev_x, static_cast<__nv_bfloat16*>(z->d_tmp2), lat_h, lat_w);
    if (zi_gemm(z, z->d_tmp2, z->x_embed, z->d_x_tok, Nx, s) != FDIT_ZI_OK) return FDIT_ZI_ERR_CUDA;
    zi_linear_bias(z, z->x_embed, z->d_x_tok, Nx, s);

    /* 4) Timestep: t_in=(1-sigma)*1000 -> sinusoidal(256, 10000) -> mlp.0 -> SiLU -> mlp.2. */
    const float t_in = (1.0f - sigma) * 1000.0f;
    std::vector<__nv_bfloat16> c_h(kFreqDim);
    /* CONCAT layout [cos(0..127) | sin(0..127)] — NOT interleaved [sin, cos]! */
    for (int32_t j = 0; j < kFreqDim / 2; ++j) {
        const float w = powf(kMaxPeriod, -2.0f * static_cast<float>(j) / static_cast<float>(kFreqDim));
        c_h[j]               = __float2bfloat16_rn(cosf(t_in * w));
        c_h[kFreqDim / 2 + j] = __float2bfloat16_rn(sinf(t_in * w));
    }
    if (zi_upload_bf16(z, c_h.data(), kFreqDim, &z->d_f32, nullptr) != FDIT_ZI_OK) return FDIT_ZI_ERR_CUDA;
    /* d_f32 doubles as the [1, 256] c buffer (BF16). */
    if (zi_gemm(z, z->d_f32, z->t_mlp0, z->d_tmp, 1, s) != FDIT_ZI_OK) return FDIT_ZI_ERR_CUDA;
    zi_linear_bias(z, z->t_mlp0, z->d_tmp, 1, s);
    fdit_silu_bf16(z->d_tmp, z->d_tmp, 1 * 1024, s);
    if (zi_gemm(z, z->d_tmp, z->t_mlp2, z->d_c, 1, s) != FDIT_ZI_OK) return FDIT_ZI_ERR_CUDA;
    zi_linear_bias(z, z->t_mlp2, z->d_c, 1, s);
    /* c [256] now lives in the dedicated d_c buffer (survives all block scratch reuse). */

    /* 4b) Positions: caption i -> (i+1, 0, 0); image (r,c) -> (cap_pad+1, r, c); pads -> (0,0,0).
     * Uploaded BEFORE context_refiner so its RoPE kernel sees valid positions. */
    std::vector<float> pos(static_cast<size_t>(Ntot) * 3, 0.0f);
    {
        for (int32_t i = 0; i < cap_len; ++i) { pos[i * 3 + 0] = static_cast<float>(i + 1); }
        const int32_t W2p = lat_w / kPatch;
        for (int32_t n = 0; n < Nx; ++n) {
            const int32_t r = n / W2p, c = n % W2p;
            float* p = pos.data() + static_cast<size_t>(cap_pad + n) * 3;
            p[0] = static_cast<float>(cap_pad + 1);
            p[1] = static_cast<float>(r);
            p[2] = static_cast<float>(c);
        }
        /* Blocking copy: `pos` is a stack vector destroyed at scope exit — an async
         * copy would read freed host memory (host UAF)! */
        if (cudaMemcpy(z->d_pos, pos.data(), static_cast<size_t>(Ntot) * 3 * sizeof(float),
                       cudaMemcpyHostToDevice) != cudaSuccess) return FDIT_ZI_ERR_CUDA;
    }

    /* 4c) noise_refiner[0..1]: MODULATED refinement of X TOKENS ONLY, BEFORE the
     * [cap|x] concat! Runs on d_x_tok [Nx, DIM] with image-grid positions (cap_pad+1, r, c)
     * uploaded into d_pos rows [0..Nx); the full joint positions are re-uploaded after. */
    {
        std::vector<float> pos_x(static_cast<size_t>(Nx) * 3, 0.0f);
        const int32_t W2x = lat_w / kPatch;
        for (int32_t n = 0; n < Nx; ++n) {
            pos_x[n * 3 + 0] = static_cast<float>(cap_pad + 1);
            pos_x[n * 3 + 1] = static_cast<float>(n / W2x);
            pos_x[n * 3 + 2] = static_cast<float>(n % W2x);
        }
        if (cudaMemcpy(z->d_pos, pos_x.data(), static_cast<size_t>(Nx) * 3 * sizeof(float),
                       cudaMemcpyHostToDevice) != cudaSuccess) return FDIT_ZI_ERR_CUDA;
        for (int32_t i = 0; i < z->n_refiner; ++i) {
            ZiBlock& b = z->blocks[i];
            /* adaLN_modulation.0 (NO SiLU!) 256->15360 + bias -> [scale_msa, gate_msa, scale_mlp, gate_mlp]. */
            if (zi_gemm(z, z->d_c, b.adaLN, z->d_tmp, 1, s) != FDIT_ZI_OK) return FDIT_ZI_ERR_CUDA;
            zi_linear_bias(z, b.adaLN, z->d_tmp, 1, s);
            if (zi_run_block(z, b, z->d_x_tok, Nx, static_cast<const __nv_bfloat16*>(z->d_tmp),
                            z->d_attn_out, z->d_tmp2, s) != FDIT_ZI_OK) return FDIT_ZI_ERR_CUDA;
        }
        /* Restore the full joint [cap|x] positions for context_refiner + main layers. */
        if (cudaMemcpy(z->d_pos, pos.data(), static_cast<size_t>(Ntot) * 3 * sizeof(float),
                       cudaMemcpyHostToDevice) != cudaSuccess) return FDIT_ZI_ERR_CUDA;
    }

    /* 5) context_refiner[0..1]: unmodulated x += norm2(op(norm1(x))) on cap tokens
     * (RMSNorm sandwich: n1/f1 pre-op, n2/f2 post-op). */
    for (int32_t i = 0; i < z->n_refiner; ++i) {
        ZiBlock& b = z->ctx_blocks[i];
        const bool legacy = zi_use_legacy();
        const int32_t D8 = kDim / 8;
        if (legacy) {
            zi_rmsnorm_mod_bf16<<<cap_len, 256, 0, s>>>(static_cast<const __nv_bfloat16*>(z->d_cap_ref),
                static_cast<__nv_bfloat16*>(z->d_tmp), static_cast<const __nv_bfloat16*>(b.n1.dev_w), nullptr, cap_len, kDim, kNormEps);
        } else {
            zi_rmsnorm_mod_u4_sol_kernel<<<cap_len, 256, 0, s>>>(
                static_cast<const uint4*>(z->d_cap_ref), static_cast<uint4*>(z->d_tmp),
                static_cast<const uint4*>(b.n1.dev_w), nullptr, cap_len, D8, kNormEps);
        }
        if (zi_qkv_gemm(z, b, z->d_tmp, cap_len, s) != FDIT_ZI_OK) return FDIT_ZI_ERR_CUDA;
        if (zi_qkv_bias(z, b, cap_len, s) != FDIT_ZI_OK) return FDIT_ZI_ERR_CUDA;
        if (legacy) {
            zi_qk_headnorm_rope3d_bf16<<<dim3(cap_len, kNHeads), 64, 0, s>>>(
                static_cast<__nv_bfloat16*>(z->d_qkv), static_cast<const __nv_bfloat16*>(b.norm_q.dev_w),
                static_cast<const __nv_bfloat16*>(b.norm_k.dev_w), static_cast<const float*>(z->d_pos),
                cap_len, kNHeads, kNormEps, log2f(kRopeTheta));
        } else {
            zi_qk_headnorm_rope3d_warp_sol_kernel<<<dim3(cap_len, (kNHeads + 3) / 4), 128, 0, s>>>(
                static_cast<__nv_bfloat16*>(z->d_qkv), static_cast<const __nv_bfloat16*>(b.norm_q.dev_w),
                static_cast<const __nv_bfloat16*>(b.norm_k.dev_w), static_cast<const float*>(z->d_pos),
                cap_len, kNHeads, kNormEps, log2f(kRopeTheta));
        }
        if (zi_attn(z, cap_len, s) != FDIT_ZI_OK) return FDIT_ZI_ERR_CUDA;
        if (zi_gemm(z, z->d_attn_out, b.out, z->d_tmp2, cap_len, s) != FDIT_ZI_OK) return FDIT_ZI_ERR_CUDA;
        zi_linear_bias(z, b.out, z->d_tmp2, cap_len, s);
        /* SANDWICH norm2 on the attn output (d_tmp free: norm1 output consumed). */
        if (legacy) {
            zi_rmsnorm_mod_bf16<<<cap_len, 256, 0, s>>>(static_cast<const __nv_bfloat16*>(z->d_tmp2),
                static_cast<__nv_bfloat16*>(z->d_tmp), static_cast<const __nv_bfloat16*>(b.n2.dev_w), nullptr, cap_len, kDim, kNormEps);
            fdit_add_bf16(z->d_cap_ref, z->d_tmp, z->d_cap_ref, static_cast<int32_t>(cap_len) * kDim, s);
        } else {
            /* FUSED: d_cap_ref += rmsnorm(d_tmp2) — no d_tmp round-trip, no 64-bit modulo. */
            zi_sandwich_rmsnorm_gate_add_u4_sol_kernel<<<cap_len, 256, 0, s>>>(
                static_cast<uint4*>(z->d_cap_ref), static_cast<const uint4*>(z->d_tmp2),
                static_cast<const uint4*>(b.n2.dev_w), nullptr, cap_len, D8, kNormEps);
        }
        /* FFN. */
        if (legacy) {
            zi_rmsnorm_mod_bf16<<<cap_len, 256, 0, s>>>(static_cast<const __nv_bfloat16*>(z->d_cap_ref),
                static_cast<__nv_bfloat16*>(z->d_tmp), static_cast<const __nv_bfloat16*>(b.f1.dev_w), nullptr, cap_len, kDim, kNormEps);
        } else {
            zi_rmsnorm_mod_u4_sol_kernel<<<cap_len, 256, 0, s>>>(
                static_cast<const uint4*>(z->d_cap_ref), static_cast<uint4*>(z->d_tmp),
                static_cast<const uint4*>(b.f1.dev_w), nullptr, cap_len, D8, kNormEps);
        }
        if (zi_gemm(z, z->d_tmp, b.w1, static_cast<__nv_bfloat16*>(z->d_gu), cap_len, s) != FDIT_ZI_OK) return FDIT_ZI_ERR_CUDA;
        if (zi_gemm(z, z->d_tmp, b.w3, static_cast<__nv_bfloat16*>(z->d_gu) + static_cast<size_t>(cap_len) * kMlpH, cap_len, s) != FDIT_ZI_OK) return FDIT_ZI_ERR_CUDA;
        {
            const int64_t total = static_cast<int64_t>(cap_len) * kMlpH;
            if (legacy) {
                zi_silu_mul_kernel<<<(total + 255) / 256, 256, 0, s>>>(
                    static_cast<__nv_bfloat16*>(z->d_gu),
                    static_cast<const __nv_bfloat16*>(z->d_gu) + static_cast<size_t>(cap_len) * kMlpH, cap_len, kMlpH);
            } else {
                zi_silu_mul_u4_sol_kernel<<<static_cast<int32_t>((total / 8 + 255) / 256), 256, 0, s>>>(
                    static_cast<uint4*>(z->d_gu),
                    reinterpret_cast<const uint4*>(static_cast<__nv_bfloat16*>(z->d_gu) + static_cast<size_t>(cap_len) * kMlpH),
                    total / 8);
            }
        }
        if (zi_gemm(z, z->d_gu, b.w2, z->d_tmp2, cap_len, s) != FDIT_ZI_OK) return FDIT_ZI_ERR_CUDA;
        /* SANDWICH norm2 on the FFN output. */
        if (legacy) {
            zi_rmsnorm_mod_bf16<<<cap_len, 256, 0, s>>>(static_cast<const __nv_bfloat16*>(z->d_tmp2),
                static_cast<__nv_bfloat16*>(z->d_tmp), static_cast<const __nv_bfloat16*>(b.f2.dev_w), nullptr, cap_len, kDim, kNormEps);
            fdit_add_bf16(z->d_cap_ref, z->d_tmp, z->d_cap_ref, static_cast<int32_t>(cap_len) * kDim, s);
        } else {
            zi_sandwich_rmsnorm_gate_add_u4_sol_kernel<<<cap_len, 256, 0, s>>>(
                static_cast<uint4*>(z->d_cap_ref), static_cast<const uint4*>(z->d_tmp2),
                static_cast<const uint4*>(b.f2.dev_w), nullptr, cap_len, D8, kNormEps);
        }
    }

    /* 6) Concat [cap_refined | x_refined] (cap FIRST!) + right-pad to multiples of 32. */
    {
        /* d_seq rows [0, cap_pad): cap refined (+ cap_pad_token pads); [cap_pad, Ntot): x (+ x_pad_token pads). */
        const __nv_bfloat16* cpt = (z->cap_pad_tok.dev_w != nullptr)
            ? static_cast<const __nv_bfloat16*>(z->cap_pad_tok.dev_w) : nullptr;
        const __nv_bfloat16* xpt = (z->x_pad_tok.dev_w != nullptr)
            ? static_cast<const __nv_bfloat16*>(z->x_pad_tok.dev_w) : nullptr;
        /* Copy cap span. */
        if (cudaMemcpyAsync(z->d_seq, z->d_cap_ref, static_cast<size_t>(cap_len) * kDim * sizeof(__nv_bfloat16),
                            cudaMemcpyDeviceToDevice, s) != cudaSuccess) return FDIT_ZI_ERR_CUDA;
        if (cap_pad > cap_len && cpt != nullptr) {
            /* Fill pad rows with cap_pad_token (broadcast kernel via memset-like copy). */
            zi_broadcast_pad_kernel<<<(cap_pad - cap_len), 256, 0, s>>>(
                static_cast<__nv_bfloat16*>(z->d_seq) + static_cast<size_t>(cap_len) * kDim, cpt,
                cap_pad - cap_len, kDim);
        } else if (cap_pad > cap_len) {
            cudaMemsetAsync(static_cast<__nv_bfloat16*>(z->d_seq) + static_cast<size_t>(cap_len) * kDim, 0,
                            static_cast<size_t>(cap_pad - cap_len) * kDim * sizeof(__nv_bfloat16), s);
        }
        /* Copy x span. */
        if (cudaMemcpyAsync(static_cast<__nv_bfloat16*>(z->d_seq) + static_cast<size_t>(cap_pad) * kDim, z->d_x_tok,
                            static_cast<size_t>(Nx) * kDim * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, s) != cudaSuccess) return FDIT_ZI_ERR_CUDA;
        if (x_pad > Nx && xpt != nullptr) {
            zi_broadcast_pad_kernel<<<(x_pad - Nx), 256, 0, s>>>(
                static_cast<__nv_bfloat16*>(z->d_seq) + static_cast<size_t>(cap_pad + Nx) * kDim, xpt,
                x_pad - Nx, kDim);
        } else if (x_pad > Nx) {
            cudaMemsetAsync(static_cast<__nv_bfloat16*>(z->d_seq) + static_cast<size_t>(cap_pad + Nx) * kDim, 0,
                            static_cast<size_t>(x_pad - Nx) * kDim * sizeof(__nv_bfloat16), s);
        }
    }

    /* 7) layers[0..n-1]: modulated blocks on the joint [cap|x] sequence.
     * (noise_refiner[0..1] already ran on X TOKENS ONLY in step 4c, BEFORE concat!) */
    for (int32_t bi = z->n_refiner; bi < z->n_refiner + z->n_layers; ++bi) {
        ZiBlock& b = z->blocks[bi];
        /* adaLN_modulation.0 (NO SiLU!) 256->15360 + bias -> [scale_msa, gate_msa, scale_mlp, gate_mlp]. */
        if (zi_gemm(z, z->d_c, b.adaLN, z->d_tmp, 1, s) != FDIT_ZI_OK) return FDIT_ZI_ERR_CUDA;
        zi_linear_bias(z, b.adaLN, z->d_tmp, 1, s);
        if (zi_run_block(z, b, z->d_seq, Ntot, static_cast<const __nv_bfloat16*>(z->d_tmp), z->d_attn_out, z->d_tmp2, s) != FDIT_ZI_OK) return FDIT_ZI_ERR_CUDA;
    }

    /* 8) Final layer on x span: adaLN (HAS SiLU!) -> LayerNorm(affine=false, eps=1e-6) -> *(1+scale)
     *    -> Linear(3840->64, bias) -> NEGATED unpatchify. */
    {
        __nv_bfloat16* x_span = static_cast<__nv_bfloat16*>(z->d_seq) + static_cast<size_t>(cap_pad) * kDim;
        /* c_final = Linear(SiLU(c)) [3840] — SiLU BEFORE the adaLN Linear (HAS SiLU!). */
        fdit_silu_bf16(z->d_c, z->d_tmp2, kFreqDim, s);
        if (zi_gemm(z, z->d_tmp2, z->final_adaLN, z->d_tmp, 1, s) != FDIT_ZI_OK) return FDIT_ZI_ERR_CUDA;
        zi_linear_bias(z, z->final_adaLN, z->d_tmp, 1, s);
        /* LayerNorm(3840, affine=false, eps=1e-6) * (1+scale). */
        if (zi_use_legacy()) {
            zi_ln_mod_bf16<<<Nx, 256, 0, s>>>(x_span, static_cast<__nv_bfloat16*>(z->d_x_tok),
                nullptr, nullptr, static_cast<const __nv_bfloat16*>(z->d_tmp), Nx, kDim, 1e-6f);
        } else {
            zi_ln_mod_u4_sol_kernel<<<Nx, 256, 0, s>>>(
                reinterpret_cast<const uint4*>(x_span), static_cast<uint4*>(z->d_x_tok),
                nullptr, nullptr, static_cast<const uint4*>(z->d_tmp), Nx, kDim / 8, 1e-6f);
        }
        /* Linear(3840->64, bias) -> [Nx, 64]. */
        if (zi_gemm(z, z->d_x_tok, z->final_lin, static_cast<__nv_bfloat16*>(z->d_tmp2), Nx, s) != FDIT_ZI_OK) return FDIT_ZI_ERR_CUDA;
        zi_linear_bias(z, z->final_lin, static_cast<__nv_bfloat16*>(z->d_tmp2), Nx, s);
        /* v_rf = -unpatchify(out) -> F32 latent-shaped device velocity. */
        zi_unpatchify_negate_bf16_f32<<<Nx, 64, 0, s>>>(
            static_cast<const __nv_bfloat16*>(z->d_tmp2), dev_vel, lat_h, lat_w);
    }

    if (cudaStreamSynchronize(s) != cudaSuccess) return FDIT_ZI_ERR_CUDA;
    return FDIT_ZI_OK;
}

} /* anonymous namespace */

FDIT_API int32_t fdit_zimage_forward_f32(fdit_zimage_t* z, const void* cap_emb_bf16, int32_t cap_is_device,
                                         int32_t cap_len, const float* x_latent_f32, int32_t lat_h, int32_t lat_w,
                                         float sigma, float* out_vel_f32, cudaStream_t stream) {
    if (z == nullptr || x_latent_f32 == nullptr || out_vel_f32 == nullptr) return FDIT_ZI_ERR_ARG;
    if (lat_h <= 0 || lat_w <= 0 || (lat_h % kPatch) != 0 || (lat_w % kPatch) != 0) return FDIT_ZI_ERR_ARG;
    const auto t0 = std::chrono::steady_clock::now();
    const int64_t lat_elems = static_cast<int64_t>(kInCh) * lat_h * lat_w;
    /* Host latent in / host velocity out: explicit H2D + D2H with sizeof (never kernel-side!). */
    if (zi_ensure(&z->d_latent, &z->latent_cap, static_cast<size_t>(lat_elems) * sizeof(float)) != FDIT_ZI_OK) return FDIT_ZI_ERR_OOM;
    if (zi_ensure(&z->d_vel_f32, &z->vel32_cap, static_cast<size_t>(lat_elems) * sizeof(float)) != FDIT_ZI_OK) return FDIT_ZI_ERR_OOM;
    if (cudaMemcpyAsync(z->d_latent, x_latent_f32, static_cast<size_t>(lat_elems) * sizeof(float),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess) return FDIT_ZI_ERR_CUDA;
    const int32_t rc = zi_forward_impl(z, cap_emb_bf16, cap_is_device, cap_len,
                                       static_cast<const float*>(z->d_latent), lat_h, lat_w,
                                       sigma, static_cast<float*>(z->d_vel_f32), stream);
    if (rc == FDIT_ZI_OK) {
        /* Blocking D2H: the caller reads out_vel_f32 immediately after this returns. */
        if (cudaMemcpy(out_vel_f32, z->d_vel_f32, static_cast<size_t>(lat_elems) * sizeof(float),
                       cudaMemcpyDeviceToHost) != cudaSuccess) return FDIT_ZI_ERR_CUDA;
    }
    const auto t1 = std::chrono::steady_clock::now();
    z->fwd_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return rc;
}

FDIT_API int32_t fdit_zimage_sample_f32(fdit_zimage_t* z, const void* cap_emb_bf16, int32_t cap_is_device,
                                        int32_t cap_len, const float* x_init_f32, int32_t lat_h, int32_t lat_w,
                                        uint32_t seed, float* out_latent_f32, cudaStream_t stream) {
    if (z == nullptr || out_latent_f32 == nullptr) return FDIT_ZI_ERR_ARG;
    if (lat_h <= 0 || lat_w <= 0 || (lat_h % kPatch) != 0 || (lat_w % kPatch) != 0) return FDIT_ZI_ERR_ARG;
    const auto t0 = std::chrono::steady_clock::now();

    const int64_t n = static_cast<int64_t>(kInCh) * lat_h * lat_w;

    /* Device resident latent + velocity buffers (host pointers never reach kernels!). */
    if (zi_ensure(&z->d_latent, &z->latent_cap, static_cast<size_t>(n) * sizeof(float)) != FDIT_ZI_OK) return FDIT_ZI_ERR_OOM;
    if (zi_ensure(&z->d_vel_f32, &z->vel32_cap, static_cast<size_t>(n) * sizeof(float)) != FDIT_ZI_OK) return FDIT_ZI_ERR_OOM;
    if (z->cfg_scale > 1.0f && cap_len > 0) {
        if (zi_ensure(&z->d_vel_u, &z->velu_cap, static_cast<size_t>(n) * sizeof(float)) != FDIT_ZI_OK) return FDIT_ZI_ERR_OOM;
        const size_t zero_bytes = static_cast<size_t>(cap_len) * kCapDim * sizeof(__nv_bfloat16);
        if (zi_ensure(&z->d_zero_cap, &z->zero_cap_cap, zero_bytes) != FDIT_ZI_OK) return FDIT_ZI_ERR_OOM;
        if (cudaMemsetAsync(z->d_zero_cap, 0, zero_bytes, stream) != cudaSuccess) return FDIT_ZI_ERR_CUDA;
    }

    /* Initial latent: caller-provided (I2I / Edit renoise) or seeded Gaussian noise. */
    if (x_init_f32 != nullptr) {
        if (cudaMemcpyAsync(z->d_latent, x_init_f32, static_cast<size_t>(n) * sizeof(float),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) return FDIT_ZI_ERR_CUDA;
    } else {
        std::vector<float> noise(static_cast<size_t>(n));
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (auto& v : noise) v = nd(rng);
        /* Blocking copy: `noise` is a stack vector destroyed at scope exit (host UAF!). */
        if (cudaMemcpy(z->d_latent, noise.data(), static_cast<size_t>(n) * sizeof(float),
                       cudaMemcpyHostToDevice) != cudaSuccess) return FDIT_ZI_ERR_CUDA;
    }

    /* RF sigma schedule with static shift: sigma(t) = (shift*t)/(1+(shift-1)*t), t in [0, 1]. */
    const int32_t steps = z->steps;
    std::vector<float> sigmas(steps + 1);
    for (int32_t i = 0; i <= steps; ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(steps);
        sigmas[i] = (z->shift * t) / (1.0f + (z->shift - 1.0f) * t);
    }
    /* Sample from sigma=1 (t=1) down to sigma=0 (t=0): reverse order. */
    for (int32_t i = steps - 1; i >= 0; --i) {
        const float sigma_cur = sigmas[i + 1];
        const float sigma_next = sigmas[i];
        /* Forward at current sigma -> NEGATED velocity v_rf (device buffers). */
        int32_t rc = zi_forward_impl(z, cap_emb_bf16, cap_is_device, cap_len,
                                     static_cast<const float*>(z->d_latent), lat_h, lat_w,
                                     sigma_cur, static_cast<float*>(z->d_vel_f32), stream);
        if (rc != FDIT_ZI_OK) return rc;
        /* Optional CFG (Base / Edit): v = uncond + cfg*(cond - uncond) with zero-caption uncond. */
        if (z->cfg_scale > 1.0f && cap_len > 0) {
            /* Zero-caption uncond pass into a DEDICATED device velocity buffer — d_tmp is
             * block scratch and would be overwritten inside forward (UAF/corruption)! */
            rc = zi_forward_impl(z, z->d_zero_cap, 1, cap_len,
                                 static_cast<const float*>(z->d_latent), lat_h, lat_w,
                                 sigma_cur, static_cast<float*>(z->d_vel_u), stream);
            if (rc != FDIT_ZI_OK) return rc;
            zi_cfg_blend_f32<<<(n + 255) / 256, 256, 0, stream>>>(
                static_cast<float*>(z->d_vel_f32), static_cast<const float*>(z->d_vel_u), z->cfg_scale, n);
        }
        /* RF Euler: x' = x + (sigma' - sigma) * v_rf (all device). */
        const float dt = sigma_next - sigma_cur;
        zi_euler_f32<<<(n + 255) / 256, 256, 0, stream>>>(
            static_cast<float*>(z->d_latent), static_cast<const float*>(z->d_vel_f32), dt, n);
    }

    /* Final latent D2H to the caller's host buffer. */
    if (cudaMemcpyAsync(out_latent_f32, z->d_latent, static_cast<size_t>(n) * sizeof(float),
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess) return FDIT_ZI_ERR_CUDA;
    if (cudaStreamSynchronize(stream) != cudaSuccess) return FDIT_ZI_ERR_CUDA;
    const auto t1 = std::chrono::steady_clock::now();
    z->sample_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return FDIT_ZI_OK;
}

FDIT_API int32_t fdit_zimage_get_stats(const fdit_zimage_t* z, FditZImageStats* out_stats) {
    if (z == nullptr || out_stats == nullptr) return FDIT_ZI_ERR_ARG;
    out_stats->load_ms = z->load_ms;
    out_stats->fwd_ms = z->fwd_ms;
    out_stats->sample_ms = z->sample_ms;
    out_stats->decode_ms = z->decode_ms;
    /* VRAM stats: sum every resident ZiLinear weight (+bias) and all activation scratch. */
    auto lin_bytes = [](const ZiLinear& l) -> size_t {
        size_t b = 0;
        switch (l.fmt) {
            case kFmtINT8: /* resident ConvRot INT8: 1 byte/param + F32 [N] row scales;
                              * legacy INT8 dequantizes to BF16 at load -> 2 bytes/param. */
                if (l.convrot && l.dev_scale != nullptr) {
                    b = static_cast<size_t>(l.N) * static_cast<size_t>(l.K) +
                        static_cast<size_t>(l.N) * sizeof(float);
                } else {
                    b = static_cast<size_t>(l.N) * static_cast<size_t>(l.K) * sizeof(__nv_bfloat16);
                }
                break;
            case kFmtNVFP4: /* resident packed E2M1: 0.5 byte/param + swizzled UE4M3 bscales */
                b = static_cast<size_t>(l.N) * static_cast<size_t>(l.K / 2) +
                    (l.dev_scale != nullptr ? fdit_nvfp4_bscale_bytes(l.N, l.K) : 0u);
                break;
            default: /* resident BF16 (raw or load-time-dequantized W4A8) */
                b = static_cast<size_t>(l.N) * static_cast<size_t>(l.K) * sizeof(__nv_bfloat16);
                break;
        }
        if (l.dev_bias != nullptr) b += static_cast<size_t>(l.N) * sizeof(__nv_bfloat16);
        return b;
    };
    auto blk_bytes = [&lin_bytes](const ZiBlock& b) -> size_t {
        return lin_bytes(b.adaLN) + lin_bytes(b.qkv) + lin_bytes(b.qkv_q) + lin_bytes(b.qkv_k) + lin_bytes(b.qkv_v) +
               lin_bytes(b.norm_q) + lin_bytes(b.norm_k) +
               lin_bytes(b.out) + lin_bytes(b.w1) + lin_bytes(b.w2) + lin_bytes(b.w3) +
               lin_bytes(b.n1) + lin_bytes(b.n2) + lin_bytes(b.f1) + lin_bytes(b.f2);
    };
    size_t wb = lin_bytes(z->x_embed) + lin_bytes(z->cap_norm) + lin_bytes(z->cap_lin) +
                lin_bytes(z->t_mlp0) + lin_bytes(z->t_mlp2) + lin_bytes(z->final_adaLN) +
                lin_bytes(z->final_lin) + lin_bytes(z->cap_pad_tok) + lin_bytes(z->x_pad_tok);
    for (const auto& b : z->blocks) wb += blk_bytes(b);
    for (const auto& b : z->ctx_blocks) wb += blk_bytes(b);
    out_stats->weights_vram_bytes = wb;
    out_stats->scratch_vram_bytes = z->cap_in_cap + z->cap_ref_cap + z->x_tok_cap + z->seq_cap +
        z->pos_cap + z->qkv_cap + z->attn_cap + z->gu_cap + z->tmp_cap + z->tmp2_cap + z->c_cap +
        z->latent_cap + z->vel_cap + z->vel32_cap + z->velu_cap + z->attn_ws_bytes + z->lt_ws_bytes +
                z->trio_cap + z->xq_cap + z->xsc_cap + z->i32_cap + z->xqu_cap + z->nvbs_cap + z->fbt_cap + z->fbout_cap +
        z->zero_cap_cap;
    out_stats->fmt = z->fmt;
    out_stats->variant = z->variant;
    out_stats->n_layers = z->n_layers;
    out_stats->n_refiner_layers = z->n_refiner;
    out_stats->n_heads = kNHeads;
    out_stats->head_dim = kHeadDim;
    out_stats->dim = kDim;
    out_stats->bf16_linears = z->bf16_linears;
    out_stats->nvfp4_linears = z->nvfp4_linears;
    out_stats->w4a8_linears = z->w4a8_linears;
    out_stats->int8_linears = z->int8_linears;
    out_stats->attn_mode = z->attn_mode;
    int32_t cc = 0;
    cudaDeviceGetAttribute(&cc, cudaDevAttrComputeCapabilityMajor, 0);
    out_stats->native_nvfp4_hw = (cc >= 12) ? 1 : 0;
    out_stats->is_loaded = z->is_loaded;
    return FDIT_ZI_OK;
}

FDIT_API void fdit_zimage_destroy(fdit_zimage_t* z) {
    if (z == nullptr) return;
    zi_free_all(z);
    z->mmap_file.close_file();
    delete z;
}

FDIT_API int32_t fdit_zimage_generate_rgb8(fdit_zimage_t* z, const void* cap_emb_bf16, int32_t cap_is_device,
                                           int32_t cap_len, int32_t lat_h, int32_t lat_w, uint32_t seed,
                                           uint8_t* out_rgb8_host, int32_t out_w, int32_t out_h,
                                           cudaStream_t stream) {
    /* caller-provided RGB8 buffer extent (lat_h/lat_w drive the VAE tile grid). */
    if (z == nullptr || out_rgb8_host == nullptr) return FDIT_ZI_ERR_ARG;
    if (out_w <= 0 || out_h <= 0) return FDIT_ZI_ERR_ARG;
    if (lat_h <= 0 || lat_w <= 0 || (lat_h % kPatch) != 0 || (lat_w % kPatch) != 0) return FDIT_ZI_ERR_ARG;
    if (z->vae == nullptr) return FDIT_ZI_ERR_FORMAT; /* cfg->vae_path required at create time */
    const auto t0 = std::chrono::steady_clock::now();

    /* 1) Sample the 16-ch latent. */
    const int64_t n = static_cast<int64_t>(kInCh) * lat_h * lat_w;
    std::vector<float> latent(static_cast<size_t>(n));
    int32_t rc = fdit_zimage_sample_f32(z, cap_emb_bf16, cap_is_device, cap_len, nullptr, lat_h, lat_w, seed,
                                        latent.data(), stream);
    if (rc != FDIT_ZI_OK) return rc;

    /* 2) F32 -> BF16 NCHW [1, 16, lat_h, lat_w] device latent + VAE Hann-tiled decode to host RGB8. */
    std::vector<__nv_bfloat16> lat_bf16(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) lat_bf16[static_cast<size_t>(i)] = __float2bfloat16_rn(latent[static_cast<size_t>(i)]);
    void* d_lat = nullptr;
    if (cudaMalloc(&d_lat, static_cast<size_t>(n) * sizeof(__nv_bfloat16)) != cudaSuccess) return FDIT_ZI_ERR_CUDA;
    /* Blocking H2D: lat_bf16 is a stack vector destroyed at function exit. */
    if (cudaMemcpy(d_lat, lat_bf16.data(), static_cast<size_t>(n) * sizeof(__nv_bfloat16),
                   cudaMemcpyHostToDevice) != cudaSuccess) { cudaFree(d_lat); return FDIT_ZI_ERR_CUDA; }
    const int32_t dr = fdit_flux2_vae_decode_hann_rgb8(z->vae, d_lat, 1, lat_h, lat_w, 64, 12, 1, 0.0f,
                                                       out_rgb8_host, stream);
    cudaFree(d_lat);
    if (dr != 0) return FDIT_ZI_ERR_CUDA;

    const auto t1 = std::chrono::steady_clock::now();
    z->decode_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return FDIT_ZI_OK;
}
