/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Ferrite-DiT Phase L-4a — Native MiniMax H3 Image 24-Layer 2D ViT VAE Decoder.
 *
 * Architecture:
 *   - 24 latent channels, spatial ratio = 16 (single frame T = 1).
 *   - Optional latent denorm: z = z * LATENTS_STD + LATENTS_MEAN.
 *   - post_quant_conv (24 -> 24, 1x1) + x_embedder (24 -> 1024).
 *   - Appends 4 learned register tokens + 1 zero token (5 suffix tokens; coords (0,0)).
 *   - 24 Transformer blocks (dim=1024, 16 heads x 64 dim, SwiGLU ffn=4096, eps=1e-5,
 *     all linears with bias, residual scaling via scale1/scale2).
 *   - Head-interleaved to_qkv [B, L, 16, 3*64], non-affine QK-RMSNorm(64),
 *     2D partial split-half RoPE (rot_dim=32, theta=100.0, angle_scale=2*pi).
 *   - Final affine LayerNorm(1024, 1e-5) + proj_out(1024 -> 768) + unpatchify [3,16,16].
 *   - Semantic 256px / 64px linear-blend row-strip tiling + ImageNet finalize -> [0, 1].
 *   - Identical contiguous per-block slab layout across RESIDENT / HYBRID / STREAM
 *     (fdit::DoubleBufBlockStreamer) -> bit-exact (0 diff elems) across all modes.
 *
 * Clean-room Apache-2.0, zero PyTorch / cuDNN runtime deps, STACK:0 LOCAL:0 across
 * sm_80, sm_86, sm_89, and sm_120.
 */

#include "fdit_minimax_h3.h"
#include "fdit_pinned_ring.hpp"
#include "fdit_safetensors.hpp"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr int32_t kLatCh        = 24;
constexpr int32_t kVaeRatio     = 16;
constexpr int32_t kDim          = 1024;
constexpr int32_t kHeads        = 16;
constexpr int32_t kHeadDim      = 64;
constexpr int32_t kFfnDim       = 4096;
constexpr int32_t kNumReg       = 4;
constexpr int32_t kNumSuffix    = kNumReg + 1; /* 4 register + 1 zero token */
constexpr int32_t kPatchOutDim  = 3 * kVaeRatio * kVaeRatio; /* 768 */
constexpr float   kNormEps      = 1e-5f;
constexpr float   kAttnScale    = 0.125f; /* 1 / sqrt(64) */
constexpr int32_t kDefaultTile  = 256;
constexpr int32_t kDefaultOv    = 64;
constexpr int32_t kDefaultBatch = 4;
constexpr int32_t kMaxImgDim    = 32768;
constexpr int32_t kMaxLatDim    = kMaxImgDim / kVaeRatio; /* 2048 */
constexpr int32_t kMaxTilePx    = 2048;
constexpr int32_t kFastAttnMaxL = 512;
constexpr size_t  kAlign        = 256u;
constexpr size_t  kLtWsBytes    = 8u << 20; /* 8 MiB cuBLASLt workspace */
constexpr double  kTwoPiD       = 6.283185307179586476925286766559;
constexpr double  kInvTwoPiD    = 0.15915494309189533576888376337251;

/* Verified 24-channel latent normalization statistics & ImageNet pixel scaling. */
constexpr float kLatentsMean[kLatCh] = {
     0.858090341091156f,  -0.9606591463088989f,   1.0661640167236328f, -0.5090325474739075f,
    -0.2727581858634949f, -1.3675414323806763f,  -0.2553254961967468f, -0.26907554268836975f,
    -0.5376840829849243f, -0.0464097298681736f,   0.6657370328903198f,  0.19690127670764923f,
    -0.5460608005523682f, -0.4035342037677765f,  -0.23683024942874908f, 0.25928452610969543f,
    -0.30133944749832153f, 0.211341992020607f,   -1.1206848621368408f,  0.3581933379173279f,
    -0.04225143790245056f, 0.2604829967021942f,   0.22864092886447906f, 0.7056031823158264f
};

constexpr float kLatentsStd[kLatCh] = {
    1.2223774194717407f,  1.2767263650894165f,  1.68317747116088865f, 1.7549455165863037f,
    1.5636216402053833f,  2.194143533706665f,   0.96531379222869875f, 1.05698859691619875f,
    0.841948926448822f,   0.7729952931404114f,  1.8955937623977661f,  0.946841835975647f,
    0.7996809482574463f,  0.44988900423049925f, 0.7197399735450745f,  0.69362932443618775f,
    2.961095094680786f,   2.7694199085235595f,  3.0496184825897215f,  2.1088054180145265f,
    3.276226282119751f,   3.1627357006073f,     2.28168129920959475f, 2.6127843856811525f
};

constexpr float kImgMean[3] = {0.485f, 0.456f, 0.406f};
constexpr float kImgStd[3]  = {0.229f, 0.224f, 0.225f};

static inline double now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

/* FD-W31x dynamic per-call opt-out: FDIT_MINIMAX_VAE_LEGACY="1" selects the legacy kernel set;
 * read on EVERY decode call so the flag can be toggled between calls without re-creating. */
static inline bool h3_vae_use_legacy() {
    const char* e = std::getenv("FDIT_MINIMAX_VAE_LEGACY");
    return (e != nullptr) && (e[0] == '1') && (e[1] == '\0');
}

static inline bool safe_mul_size(size_t a, size_t b, size_t& out) {
    if (a != 0u && b > (std::numeric_limits<size_t>::max)() / a) return false;
    out = a * b;
    return true;
}

static inline bool safe_add_size(size_t a, size_t b, size_t& out) {
    if (b > (std::numeric_limits<size_t>::max)() - a) return false;
    out = a + b;
    return true;
}

static inline bool safe_align_up(size_t v, size_t& out) {
    size_t t = 0u;
    if (!safe_add_size(v, kAlign - 1u, t)) return false;
    out = t & ~(kAlign - 1u);
    return true;
}

static inline bool ptr_ranges_overlap(const void* a, size_t na, const void* b, size_t nb) {
    if (!a || !b || na == 0u || nb == 0u) return false;
    const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
    const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
    return (pa < pb) ? (na > static_cast<size_t>(pb - pa))
                     : (nb > static_cast<size_t>(pa - pb));
}

struct VaeDeleter {
    void operator()(FditMinimaxH3Vae* p) const noexcept {
        fdit_minimax_h3_vae_destroy(p);
    }
};
using VaePtr = std::unique_ptr<FditMinimaxH3Vae, VaeDeleter>;

static inline size_t dtype_elem_bytes(const std::string& dt) {
    if (dt == "F32" || dt == "I32" || dt == "U32") return 4u;
    if (dt == "F16" || dt == "BF16" || dt == "I16" || dt == "U16") return 2u;
    if (dt == "I8" || dt == "U8" || dt == "F8_E4M3" || dt == "F8_E5M2" || dt == "BOOL") return 1u;
    if (dt == "F64" || dt == "I64" || dt == "U64") return 8u;
    return 0u;
}

/* Wrap-free tensor byte-count & non-overlapping data_offsets validation. */
static bool validate_safetensors_map(
    const std::unordered_map<std::string, fdit::StTensorInfo>& tm,
    uint64_t payload_bytes)
{
    std::vector<std::pair<uint64_t, uint64_t>> spans;
    spans.reserve(tm.size());
    for (const auto& kv : tm) {
        const auto& ti = kv.second;
        if (ti.end < ti.begin || ti.end > payload_bytes) return false;
        const size_t eb = dtype_elem_bytes(ti.dtype);
        if (eb == 0u) return false;
        size_t elems = 1u;
        for (int64_t d : ti.shape) {
            if (d < 0) return false;
            if (!safe_mul_size(elems, static_cast<size_t>(d), elems)) return false;
        }
        size_t expected_bytes = 0u;
        if (!safe_mul_size(elems, eb, expected_bytes)) return false;
        if (static_cast<uint64_t>(expected_bytes) != (ti.end - ti.begin)) return false;
        if (ti.end > ti.begin) spans.emplace_back(ti.begin, ti.end);
    }
    std::sort(spans.begin(), spans.end());
    for (size_t i = 1u; i < spans.size(); ++i) {
        if (spans[i].first < spans[i - 1u].second) return false;
    }
    return true;
}

static inline float host_f16_to_f32(uint16_t h) {
    const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x03FFu;
    uint32_t u = 0u;
    if (e == 0u) {
        if (m == 0u) {
            u = s;
        } else {
            uint32_t mm = m;
            uint32_t ee = 127u - 14u;
            while ((mm & 0x0400u) == 0u) { mm <<= 1; --ee; }
            mm &= 0x03FFu;
            u = s | (ee << 23) | (mm << 13);
        }
    } else if (e == 31u) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + (127u - 15u)) << 23) | (m << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, 4u);
    return out;
}

static inline uint16_t host_f32_to_f16(float f) {
    if (std::isnan(f)) return 0u;
    if (f > 65504.0f) f = 65504.0f;
    else if (f < -65504.0f) f = -65504.0f;
    __half h = __float2half_rn(f);
    uint16_t u = 0u;
    std::memcpy(&u, &h, 2u);
    return u;
}

static inline float host_bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &u, 4u);
    return out;
}

static bool copy_tensor_as_f16(
    const uint8_t* base,
    const std::unordered_map<std::string, fdit::StTensorInfo>& tm,
    const std::string& key,
    const std::vector<int64_t>& expected_shape,
    uint16_t* dst)
{
    auto it = tm.find(key);
    if (it == tm.end()) return false;
    const auto& ti = it->second;
    if (ti.shape != expected_shape) return false;
    size_t n = 1u;
    for (int64_t d : expected_shape) {
        if (d < 0 || !safe_mul_size(n, static_cast<size_t>(d), n)) return false;
    }
    const uint8_t* src = base + ti.begin;
    if (ti.dtype == "F16") {
        std::memcpy(dst, src, n * 2u);
        return true;
    }
    if (ti.dtype == "BF16") {
        for (size_t i = 0u; i < n; ++i) {
            uint16_t b = 0u;
            std::memcpy(&b, src + i * 2u, 2u);
            dst[i] = host_f32_to_f16(host_bf16_to_f32(b));
        }
        return true;
    }
    if (ti.dtype == "F32") {
        for (size_t i = 0u; i < n; ++i) {
            float v = 0.0f;
            std::memcpy(&v, src + i * 4u, 4u);
            dst[i] = host_f32_to_f16(v);
        }
        return true;
    }
    return false;
}

static bool copy_tensor_as_f32(
    const uint8_t* base,
    const std::unordered_map<std::string, fdit::StTensorInfo>& tm,
    const std::string& key,
    const std::vector<int64_t>& expected_shape,
    float* dst)
{
    auto it = tm.find(key);
    if (it == tm.end()) return false;
    const auto& ti = it->second;
    if (ti.shape != expected_shape) return false;
    size_t n = 1u;
    for (int64_t d : expected_shape) {
        if (d < 0 || !safe_mul_size(n, static_cast<size_t>(d), n)) return false;
    }
    const uint8_t* src = base + ti.begin;
    if (ti.dtype == "F32") {
        std::memcpy(dst, src, n * 4u);
        return true;
    }
    if (ti.dtype == "F16") {
        for (size_t i = 0u; i < n; ++i) {
            uint16_t h = 0u;
            std::memcpy(&h, src + i * 2u, 2u);
            dst[i] = host_f16_to_f32(h);
        }
        return true;
    }
    if (ti.dtype == "BF16") {
        for (size_t i = 0u; i < n; ++i) {
            uint16_t b = 0u;
            std::memcpy(&b, src + i * 2u, 2u);
            dst[i] = host_bf16_to_f32(b);
        }
        return true;
    }
    return false;
}

static inline uint32_t div_up_u32(size_t n, uint32_t d) {
    return static_cast<uint32_t>((n + static_cast<size_t>(d) - 1u) / static_cast<size_t>(d));
}

/* ============================================================================
 * CUDA Kernels (all static, STACK:0 LOCAL:0, zero SMEM WAR hazards)
 * ============================================================================ */

__device__ __forceinline__ float vae_warp_sum_f32(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float vae_warp_max_f32(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ void vae_exact_sincosf(float ang, float& s, float& c) {
    const double q = nearbyint(static_cast<double>(ang) * kInvTwoPiD);
    const float r = static_cast<float>(static_cast<double>(ang) - q * kTwoPiD);
    __sincosf(r, &s, &c);
}

/* Fused post_quant_conv (24x24 1x1) on tile batch [B, th*tw, 24] F16 -> [B, th*tw, 24] F16. */
__global__ static void h3_vae_post_quant_kernel(
    const __half* __restrict__ in_f16,  /* [M, 24] */
    const float* __restrict__ w_f32,    /* [24, 24] */
    const float* __restrict__ b_f32,    /* [24] */
    __half* __restrict__ out_f16,       /* [M, 24] */
    int32_t M)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(M) * kLatCh;
    if (idx >= tot) return;
    const size_t row = idx / kLatCh;
    const int32_t oc = static_cast<int32_t>(idx - row * kLatCh);
    const __half* xr = in_f16 + row * kLatCh;
    const float* wr = w_f32 + static_cast<size_t>(oc) * kLatCh;
    float acc = __ldg(b_f32 + oc);
    #pragma unroll
    for (int32_t ic = 0; ic < kLatCh; ++ic) {
        acc = fmaf(__half2float(xr[ic]), __ldg(wr + ic), acc);
    }
    out_f16[idx] = __float2half_rn(acc);
}

/* Pack x_embedder output [B*np, 1024] + bias + 4 register tokens + 1 zero token into [B*(np+5), 1024]. */
__global__ static void h3_vae_embed_pack_kernel(
    const __half* __restrict__ emb_in,   /* [B*np, 1024] */
    const float* __restrict__ emb_bias,  /* [1024] */
    const __half* __restrict__ reg_toks, /* [4, 1024] */
    __half* __restrict__ out_h,          /* [B*L, 1024] where L = np + 5 */
    int32_t B,
    int32_t np,
    int32_t L)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(B) * static_cast<size_t>(L) * kDim;
    if (idx >= tot) return;
    const size_t row = idx / kDim;
    const int32_t c  = static_cast<int32_t>(idx - row * kDim);
    const int32_t b  = static_cast<int32_t>(row / static_cast<size_t>(L));
    const int32_t t  = static_cast<int32_t>(row - static_cast<size_t>(b) * static_cast<size_t>(L));
    if (t < np) {
        const size_t srow = static_cast<size_t>(b) * static_cast<size_t>(np) + static_cast<size_t>(t);
        out_h[idx] = __float2half_rn(__half2float(emb_in[srow * kDim + c]) + __ldg(emb_bias + c));
    } else if (t < np + kNumReg) {
        out_h[idx] = reg_toks[static_cast<size_t>(t - np) * kDim + c];
    } else {
        out_h[idx] = __float2half_rn(0.0f);
    }
}

/* Affine RMSNorm(1024, eps=1e-5): 1 CTA of 256 threads (8 warps, 4 elems/thread) per row. */
__global__ static void h3_vae_rmsnorm1024_kernel(
    const __half* __restrict__ x_in,
    const float* __restrict__ w_f32,
    __half* __restrict__ y_out,
    float eps)
{
    __shared__ float s_sum[9];
    const size_t row = static_cast<size_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t c0 = tid * 4;

    const __half* xr = x_in + row * kDim + c0;
    uint2 raw;
    std::memcpy(&raw, xr, sizeof(raw));
    __half2 h0, h1;
    std::memcpy(&h0, &raw.x, 4u);
    std::memcpy(&h1, &raw.y, 4u);
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);

    float lsq = f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
    lsq = vae_warp_sum_f32(lsq);
    if (lane == 0) s_sum[warp] = lsq;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? s_sum[lane] : 0.0f;
        t = vae_warp_sum_f32(t);
        if (lane == 0) {
            const float ms = t * (1.0f / static_cast<float>(kDim)) + eps;
            s_sum[8] = (isfinite(ms) && ms > 0.0f) ? rsqrtf(ms) : 0.0f;
        }
    }
    __syncthreads();
    const float irms = s_sum[8];

    const float4 wv = *reinterpret_cast<const float4*>(w_f32 + c0);
    const __half2 o0 = __floats2half2_rn(f0.x * irms * wv.x, f0.y * irms * wv.y);
    const __half2 o1 = __floats2half2_rn(f1.x * irms * wv.z, f1.y * irms * wv.w);
    uint2 out_u;
    std::memcpy(&out_u.x, &o0, 4u);
    std::memcpy(&out_u.y, &o1, 4u);
    *reinterpret_cast<uint2*>(y_out + row * kDim + c0) = out_u;
}

/* FD-W31x SoL affine RMSNorm(1024, eps=1e-5): 1 CTA of exactly 128 threads per row with uint4
 * (8-half) coalesced loads & stores (vs the legacy 256-thread / uint2 kernel). */
__global__ static void h3_vae_rmsnorm1024_sol_kernel(
    const __half* __restrict__ x_in,
    const float* __restrict__ w_f32,
    __half* __restrict__ y_out,
    float eps)
{
    __shared__ float s_sum[4];
    const size_t row = static_cast<size_t>(blockIdx.x);
    const int32_t tid  = static_cast<int32_t>(threadIdx.x); /* exactly 128 threads */
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t c0   = tid * 8;

    const uint4 raw = *reinterpret_cast<const uint4*>(x_in + row * kDim + c0);
    float2 f[4];
    {
        const uint32_t wds[4] = {raw.x, raw.y, raw.z, raw.w};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            __half2 hh;
            std::memcpy(&hh, &wds[u], 4u);
            f[u] = __half22float2(hh);
        }
    }
    float lsq = f[0].x * f[0].x + f[0].y * f[0].y + f[1].x * f[1].x + f[1].y * f[1].y +
                f[2].x * f[2].x + f[2].y * f[2].y + f[3].x * f[3].x + f[3].y * f[3].y;
    lsq = vae_warp_sum_f32(lsq);
    if (lane == 0) s_sum[warp] = lsq;
    __syncthreads();
    if (tid == 0) {
        const float t = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
        const float ms = t * (1.0f / static_cast<float>(kDim)) + eps;
        s_sum[0] = (isfinite(ms) && ms > 0.0f) ? rsqrtf(ms) : 0.0f;
    }
    __syncthreads();
    const float irms = s_sum[0];

    const float4 wv0 = *reinterpret_cast<const float4*>(w_f32 + c0);
    const float4 wv1 = *reinterpret_cast<const float4*>(w_f32 + c0 + 4);
    uint4 out_u;
    {
        const __half2 o0 = __floats2half2_rn(f[0].x * irms * wv0.x, f[0].y * irms * wv0.y);
        const __half2 o1 = __floats2half2_rn(f[1].x * irms * wv0.z, f[1].y * irms * wv0.w);
        const __half2 o2 = __floats2half2_rn(f[2].x * irms * wv1.x, f[2].y * irms * wv1.y);
        const __half2 o3 = __floats2half2_rn(f[3].x * irms * wv1.z, f[3].y * irms * wv1.w);
        std::memcpy(&out_u.x, &o0, 4u);
        std::memcpy(&out_u.y, &o1, 4u);
        std::memcpy(&out_u.z, &o2, 4u);
        std::memcpy(&out_u.w, &o3, 4u);
    }
    *reinterpret_cast<uint4*>(y_out + row * kDim + c0) = out_u;
}

/* Fused QKV bias + head-interleaved [B,L,16,3,64] de-interleave -> [B*16,L,64] Q,K,V
 * + non-affine per-head RMSNorm(64, eps=1e-5) + 2D partial split-half RoPE (rot_dim=32, scale=2*pi).
 * One 32-lane warp handles one (b, tok, head) across head_dim=64 (lane owns l and l+32). */
__global__ static void h3_vae_qkv_rmsnorm_rope2d_kernel(
    const __half* __restrict__ qkv_in,   /* [B*L, 16 * 3 * 64] head-interleaved! */
    const float* __restrict__ qkv_bias,  /* [3072] */
    const float* __restrict__ inv_freq,  /* [8] = 100^(-k/8) */
    __half* __restrict__ q_out,          /* [B*16, L, 64] */
    __half* __restrict__ k_out,          /* [B*16, L, 64] */
    __half* __restrict__ v_out,          /* [B*16, L, 64] */
    int32_t B,
    int32_t L,
    int32_t th,
    int32_t tw,
    float eps)
{
    const size_t wid = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const size_t total_warps = static_cast<size_t>(B) * static_cast<size_t>(L) * kHeads;
    if (wid >= total_warps) return;

    const int32_t h  = static_cast<int32_t>(wid % kHeads);
    const size_t bt  = wid / kHeads;
    const int32_t b  = static_cast<int32_t>(bt / static_cast<size_t>(L));
    const int32_t tok = static_cast<int32_t>(bt - static_cast<size_t>(b) * static_cast<size_t>(L));
    const int32_t np = th * tw;

    const size_t h_off = static_cast<size_t>(h) * (3 * kHeadDim);
    const __half* src = qkv_in + bt * (3 * kDim) + h_off;
    const float*  bs  = qkv_bias + h_off;

    float q0 = __half2float(src[lane])                + __ldg(bs + lane);
    float q1 = __half2float(src[lane + 32])           + __ldg(bs + lane + 32);
    float k0 = __half2float(src[kHeadDim + lane])     + __ldg(bs + kHeadDim + lane);
    float k1 = __half2float(src[kHeadDim + lane + 32])+ __ldg(bs + kHeadDim + lane + 32);
    const float v0 = __half2float(src[2 * kHeadDim + lane])      + __ldg(bs + 2 * kHeadDim + lane);
    const float v1 = __half2float(src[2 * kHeadDim + lane + 32]) + __ldg(bs + 2 * kHeadDim + lane + 32);

    const float q_ms = vae_warp_sum_f32(q0 * q0 + q1 * q1) * (1.0f / 64.0f) + eps;
    const float k_ms = vae_warp_sum_f32(k0 * k0 + k1 * k1) * (1.0f / 64.0f) + eps;
    const float q_irms = (isfinite(q_ms) && q_ms > 0.0f) ? rsqrtf(q_ms) : 0.0f;
    const float k_irms = (isfinite(k_ms) && k_ms > 0.0f) ? rsqrtf(k_ms) : 0.0f;
    q0 *= q_irms; q1 *= q_irms;
    k0 *= k_irms; k1 *= k_irms;

    /* 2D partial split-half RoPE on dims [0..31] (pairs (p, p+16) for p=0..15).
     * Suffix tokens (tok >= np) have coord (0, 0) -> identity rotation. */
    if (tok < np) {
        const int32_t iy = tok / tw;
        const int32_t ix = tok - iy * tw;
        const float cy = 2.0f * ((static_cast<float>(iy) + 0.5f) / static_cast<float>(th)) - 1.0f;
        const float cx = 2.0f * ((static_cast<float>(ix) + 0.5f) / static_cast<float>(tw)) - 1.0f;
        const int32_t p = lane & 15;
        const float coord = (p < 8) ? cy : cx;
        const float freq  = __ldg(inv_freq + (p & 7));
        const float ang   = static_cast<float>(kTwoPiD) * coord * freq;
        float s = 0.0f, c = 1.0f;
        vae_exact_sincosf(ang, s, c);

        const float qp = __shfl_xor_sync(0xffffffffu, q0, 16);
        const float kp = __shfl_xor_sync(0xffffffffu, k0, 16);
        if (lane < 16) {
            q0 = fmaf(q0, c, -qp * s);
            k0 = fmaf(k0, c, -kp * s);
        } else {
            q0 = fmaf(qp, s, q0 * c);
            k0 = fmaf(kp, s, k0 * c);
        }
    }

    const size_t dst_off = (static_cast<size_t>(b * kHeads + h) * static_cast<size_t>(L) +
                            static_cast<size_t>(tok)) * kHeadDim;
    q_out[dst_off + lane]      = __float2half_rn(q0);
    q_out[dst_off + lane + 32] = __float2half_rn(q1);
    k_out[dst_off + lane]      = __float2half_rn(k0);
    k_out[dst_off + lane + 32] = __float2half_rn(k1);
    v_out[dst_off + lane]      = __float2half_rn(v0);
    v_out[dst_off + lane + 32] = __float2half_rn(v1);
}

/* Rowwise FP32 -> FP16 softmax for S[B*H*L, L] (used when L <= kFastAttnMaxL).
 * 1 CTA of 128 threads (4 warps) per row -> exact FP32 stability. */
__global__ static void h3_vae_softmax_f32_to_f16_kernel(
    const float* __restrict__ s_f32,
    __half* __restrict__ p_f16,
    int32_t L)
{
    __shared__ float s_red[5];
    const size_t row = static_cast<size_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const float* sr = s_f32 + row * static_cast<size_t>(L);
    __half* pr = p_f16 + row * static_cast<size_t>(L);

    float lmax = -INFINITY;
    for (int32_t c = tid; c < L; c += blockDim.x) {
        const float sk = sr[c];
        if (isfinite(sk)) lmax = fmaxf(lmax, sk);
    }
    lmax = vae_warp_max_f32(lmax);
    if (lane == 0) s_red[warp] = lmax;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 4) ? s_red[lane] : -INFINITY;
        m = vae_warp_max_f32(m);
        if (lane == 0) s_red[4] = m;
    }
    __syncthreads();
    const float rmax = s_red[4];

    float lsum = 0.0f;
    for (int32_t c = tid; c < L; c += blockDim.x) {
        const float sk = sr[c];
        lsum += (isfinite(sk) && isfinite(rmax)) ? expf(sk - rmax) : 0.0f;
    }
    lsum = vae_warp_sum_f32(lsum);
    __syncthreads(); /* avoid WAR on s_red[0..3] */
    if (lane == 0) s_red[warp] = lsum;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 4) ? s_red[lane] : 0.0f;
        s = vae_warp_sum_f32(s);
        if (lane == 0) s_red[4] = (s > 0.0f && isfinite(s)) ? (1.0f / s) : 0.0f;
    }
    __syncthreads();
    const float inv_sum = s_red[4];

    for (int32_t c = tid; c < L; c += blockDim.x) {
        const float sk = sr[c];
        const float p = (isfinite(sk) && isfinite(rmax)) ? (expf(sk - rmax) * inv_sum) : 0.0f;
        pr[c] = __float2half_rn(p);
    }
}

/* O(L)-memory warp-per-query online-softmax fallback for arbitrary large custom tiles (L > 512). */
__global__ static void h3_vae_attn_online_fallback_kernel(
    const __half* __restrict__ q,
    const __half* __restrict__ k,
    const __half* __restrict__ v,
    __half* __restrict__ out, /* [B*L, 1024] directly! */
    int32_t B,
    int32_t L)
{
    const size_t wid = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const size_t total = static_cast<size_t>(B) * kHeads * static_cast<size_t>(L);
    if (wid >= total) return;

    const int32_t qi = static_cast<int32_t>(wid % static_cast<size_t>(L));
    const size_t bh  = wid / static_cast<size_t>(L);
    const int32_t h  = static_cast<int32_t>(bh % kHeads);
    const int32_t b  = static_cast<int32_t>(bh / kHeads);

    const __half* q_ptr = q + (bh * static_cast<size_t>(L) + static_cast<size_t>(qi)) * kHeadDim;
    const float q0 = __half2float(q_ptr[lane]);
    const float q1 = __half2float(q_ptr[lane + 32]);

    float m = -INFINITY;
    float l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f;
    const __half* kb = k + bh * static_cast<size_t>(L) * kHeadDim;
    const __half* vb = v + bh * static_cast<size_t>(L) * kHeadDim;

    for (int32_t ki = 0; ki < L; ++ki) {
        const __half* kp = kb + static_cast<size_t>(ki) * kHeadDim;
        const float dot = vae_warp_sum_f32(q0 * __half2float(kp[lane]) + q1 * __half2float(kp[lane + 32])) * kAttnScale;
        if (!isfinite(dot)) continue;
        const float nm = isfinite(m) ? fmaxf(m, dot) : dot;
        const float alpha = (l > 0.0f && isfinite(m) && isfinite(nm)) ? expf(m - nm) : 0.0f;
        const float p = isfinite(nm) ? expf(dot - nm) : 0.0f;
        const __half* vp = vb + static_cast<size_t>(ki) * kHeadDim;
        o0 = fmaf(o0, alpha, p * __half2float(vp[lane]));
        o1 = fmaf(o1, alpha, p * __half2float(vp[lane + 32]));
        l = fmaf(l, alpha, p);
        m = nm;
    }
    const float inv_l = (l > 0.0f && isfinite(l)) ? (1.0f / l) : 0.0f;
    float r0 = o0 * inv_l;
    float r1 = o1 * inv_l;
    if (!isfinite(r0)) r0 = 0.0f;
    if (!isfinite(r1)) r1 = 0.0f;
    __half* dst = out + (static_cast<size_t>(b) * static_cast<size_t>(L) + static_cast<size_t>(qi)) * kDim + h * kHeadDim;
    dst[lane]      = __float2half_rn(r0);
    dst[lane + 32] = __float2half_rn(r1);
}

/* Transpose [B*16, L, 64] -> [B*L, 1024] with nan_to_num (matches vae.py:348). */
__global__ static void h3_vae_transpose_attn_out_kernel(
    const __half* __restrict__ o_bhl, /* [B*16, L, 64] */
    __half* __restrict__ o_bld,       /* [B*L, 1024] */
    int32_t B,
    int32_t L)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(B) * static_cast<size_t>(L) * kDim;
    if (idx >= tot) return;
    const size_t bt = idx / kDim;
    const int32_t d = static_cast<int32_t>(idx - bt * kDim);
    const int32_t h = d >> 6;
    const int32_t hd = d & 63;
    const int32_t b = static_cast<int32_t>(bt / static_cast<size_t>(L));
    const int32_t tok = static_cast<int32_t>(bt - static_cast<size_t>(b) * static_cast<size_t>(L));
    const size_t src = (static_cast<size_t>(b * kHeads + h) * static_cast<size_t>(L) +
                        static_cast<size_t>(tok)) * kHeadDim + static_cast<size_t>(hd);
    float v = __half2float(o_bhl[src]);
    if (!isfinite(v)) v = 0.0f;
    o_bld[idx] = __float2half_rn(v);
}

/* ============================================================================
 * FD-W31x Speed-of-Light Pure-PTX FP16 Tensor-Core FlashAttention-2 (unified L)
 * ============================================================================ */

/* ONE unified kernel for BOTH L <= 512 and L > 512 — replaces Q@K^T + softmax + P@V + transpose
 * AND the slow scalar L > 512 fallback. grid dim3(div_up(L, 64), B * kHeads) x dim3(128):
 * 4 warps, Br = 64 query rows, Bc = 32 keys/tile. Reused SMEM sQ[64][72] + sKV[32][72] +
 * sP[64][40] ~= 18.9 KB. Scores are scaled ONCE after the ks = 0..3 loop by
 * kAttnScale * log2(e) (base-2 domain), OOB keys k >= L are masked to -1e30f, and the result is
 * written straight into out_bld[(b*L + row)*kDim + h*kHeadDim + col] in FP16 with a fused
 * nan_to_num — eliminating the attn_o transpose completely. */
__global__ static void __launch_bounds__(128, 2)
h3_vae_attn_fa2_sol_kernel(
    const __half* __restrict__ q,   /* [B*16, L, 64] */
    const __half* __restrict__ k,   /* [B*16, L, 64] */
    const __half* __restrict__ v,   /* [B*16, L, 64] */
    __half* __restrict__ out_bld,   /* [B*L, 1024] head-interleaved output! */
    int32_t B,
    int32_t L)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) __half sQ[64][72];
    __shared__ __align__(16) __half sKV[32][72];
    __shared__ __align__(16) __half sP[64][40];

    const int tid     = threadIdx.x;      /* dim3(128): 4 warps linear */
    const int warp_id = tid >> 5;         /* one warp per 16 query rows */
    const int lane    = tid & 31;
    const int g       = lane >> 2;        /* MMA row group 0..7 */
    const int t4      = lane & 3;         /* MMA column quad 0..3 */
    const int bh      = static_cast<int>(blockIdx.y);
    const int b       = bh >> 4;          /* kHeads == 16 */
    const int h       = bh & 15;
    const int q_block = static_cast<int>(blockIdx.x) * 64;
    const int r0l     = warp_id * 16 + g; /* sQ-local row of this lane's MMA row r0 */
    const int r0      = q_block + r0l;
    const int r1      = r0 + 8;

    const size_t qkv_base = static_cast<size_t>(static_cast<size_t>(bh) * static_cast<size_t>(L)) *
                            static_cast<size_t>(kHeadDim);

    /* Phase 1: cooperative Q tile load — ONE uint4 (8 halves) per idx over 64*8 chunks; OOB rows
     * zero-padded. sQ rows are 144 B apart and every seg*8 offset is 16 B -> uint4 aligned. */
    for (int idx = tid; idx < 64 * 8; idx += 128) {
        const int row = idx >> 3;
        const int seg = idx & 7;
        uint4 gv = make_uint4(0u, 0u, 0u, 0u);
        if (q_block + row < L) {
            gv = *reinterpret_cast<const uint4*>(q + qkv_base +
                 static_cast<size_t>(q_block + row) * static_cast<size_t>(kHeadDim) + seg * 8);
        }
        *reinterpret_cast<uint4*>(&sQ[row][seg * 8]) = gv;
    }
    __syncthreads();

    /* O accumulators: o_acc[dt][e], dt = output-dim tile (8 x 8 dims across D = 64). */
    float o_acc[8][4];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt)
        o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f;
    const float scale_log2 = kAttnScale * 1.4426950408889634f;

    /* ---- KV tile loop: Bc = 32 keys/values per tile ---- */
    for (int kv_start = 0; kv_start < L; kv_start += 32) {
        /* Cooperative K tile load into sKV: c = tid >> 2 (key row), dc = (tid&3)*16 (dim offset);
         * two uint4 loads per thread cover the full 64-dim head; OOB rows zero-filled. */
        const int c  = tid >> 2;
        const int dc = (tid & 3) * 16;
        {
            const int jg = kv_start + c;
            uint4 g0 = make_uint4(0u, 0u, 0u, 0u), g1 = g0;
            if (jg < L) {
                const __half* kp = k + qkv_base + static_cast<size_t>(jg) * static_cast<size_t>(kHeadDim) + dc;
                g0 = *reinterpret_cast<const uint4*>(kp);
                g1 = *reinterpret_cast<const uint4*>(kp + 8);
            }
            uint4* dst = reinterpret_cast<uint4*>(&sKV[c][dc]);
            dst[0] = g0; dst[1] = g1;
        }
        __syncthreads();

        /* S = Q@K^T via mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32: A frags rebuilt from
         * sQ ON THE FLY (a0=(g,2*t4), a1=(g+8,2*t4), a2=(g,2*t4+8), a3=(g+8,2*t4+8)), B frags are
         * adjacent SMEM FP16 pairs along the head dim: K[nt*8+g, kk+2*t4] & [.., kk+2*t4+8].
         * C layout: s[nt][e] holds keys nt*8 + t4*2 (+1), rows r0 / r0+8. */
        float s[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int kk = ks * 16;
            const bool ok0 = (r0 < L), ok1 = (r1 < L);
            const uint32_t a0 = ok0 ? *reinterpret_cast<const uint32_t*>(&sQ[r0l][kk + t4 * 2]) : 0u;
            const uint32_t a1 = ok1 ? *reinterpret_cast<const uint32_t*>(&sQ[r0l + 8][kk + t4 * 2]) : 0u;
            const uint32_t a2 = ok0 ? *reinterpret_cast<const uint32_t*>(&sQ[r0l][kk + t4 * 2 + 8]) : 0u;
            const uint32_t a3 = ok1 ? *reinterpret_cast<const uint32_t*>(&sQ[r0l + 8][kk + t4 * 2 + 8]) : 0u;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sKV[nt * 8 + g][kk + t4 * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sKV[nt * 8 + g][kk + t4 * 2 + 8]);
                float d0 = s[nt][0], d1 = s[nt][1], d2 = s[nt][2], d3 = s[nt][3];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                s[nt][0] = d0; s[nt][1] = d1; s[nt][2] = d2; s[nt][3] = d3;
            }
        }
        /* Base-2 domain: scale the fp32 S accumulator ONCE after the ks loop (raw FP16 operands
         * never carry the scale). */
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s[nt][0] *= scale_log2; s[nt][1] *= scale_log2;
            s[nt][2] *= scale_log2; s[nt][3] *= scale_log2;
        }
        /* Mask OOB keys k >= L to -1e30f. */
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int k_even = kv_start + nt * 8 + t4 * 2;
            const int k_odd  = k_even + 1;
            if (k_even >= L) { s[nt][0] = -1e30f; s[nt][2] = -1e30f; }
            if (k_odd  >= L) { s[nt][1] = -1e30f; s[nt][3] = -1e30f; }
        }

        /* SINGLE-pass online softmax on exp2f — one 4-lane xor-1/xor-2 butterfly max per row pair
         * (shuffled value bound to a const local BEFORE any ternary; pm updated BEFORE sh2). */
        float me0 = -1e30f, me1 = -1e30f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            me0 = fmaxf(me0, fmaxf(s[nt][0], s[nt][1]));
            me1 = fmaxf(me1, fmaxf(s[nt][2], s[nt][3]));
        }
        me0 = fmaxf(me0, __shfl_xor_sync(0xffffffffu, me0, 1));
        me0 = fmaxf(me0, __shfl_xor_sync(0xffffffffu, me0, 2));
        me1 = fmaxf(me1, __shfl_xor_sync(0xffffffffu, me1, 1));
        me1 = fmaxf(me1, __shfl_xor_sync(0xffffffffu, me1, 2));
        const float m_new0 = fmaxf(m0, me0);
        const float m_new1 = fmaxf(m1, me1);
        const float alpha0 = (m0 <= -1e29f) ? 0.0f : exp2f(m0 - m_new0);
        const float alpha1 = (m1 <= -1e29f) ? 0.0f : exp2f(m1 - m_new1);
        const bool dead0 = (m_new0 <= -1e29f);
        const bool dead1 = (m_new1 <= -1e29f);
        float le0 = 0.0f, le1 = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float p0 = dead0 ? 0.0f : exp2f(s[nt][0] - m_new0);
            const float p1 = dead0 ? 0.0f : exp2f(s[nt][1] - m_new0);
            const float p2 = dead1 ? 0.0f : exp2f(s[nt][2] - m_new1);
            const float p3 = dead1 ? 0.0f : exp2f(s[nt][3] - m_new1);
            s[nt][0] = p0; s[nt][1] = p1; s[nt][2] = p2; s[nt][3] = p3;  /* in-place P */
            le0 += p0 + p1;
            le1 += p2 + p3;
        }
        le0 += __shfl_xor_sync(0xffffffffu, le0, 1);
        le0 += __shfl_xor_sync(0xffffffffu, le0, 2);
        le1 += __shfl_xor_sync(0xffffffffu, le1, 1);
        le1 += __shfl_xor_sync(0xffffffffu, le1, 2);
        l0 = l0 * alpha0 + le0;
        l1 = l1 * alpha1 + le1;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            o_acc[dt][0] *= alpha0; o_acc[dt][1] *= alpha0;
            o_acc[dt][2] *= alpha1; o_acc[dt][3] *= alpha1;
        }
        m0 = m_new0; m1 = m_new1;

        /* Stage P into sP[64][40] from the C-frag: c0/c1 -> row r0l keys nt*8+2*t4(+1),
         * c2/c3 -> row r0l+8. One aligned 32-bit half2 word per (row, key pair). */
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const __half2 pc0 = __floats2half2_rn(s[nt][0], s[nt][1]);
            const __half2 pc2 = __floats2half2_rn(s[nt][2], s[nt][3]);
            uint32_t w0, w2;
            std::memcpy(&w0, &pc0, 4u);
            std::memcpy(&w2, &pc2, 4u);
            *reinterpret_cast<uint32_t*>(&sP[r0l][nt * 8 + t4 * 2])     = w0;
            *reinterpret_cast<uint32_t*>(&sP[r0l + 8][nt * 8 + t4 * 2]) = w2;
        }

        /* Barrier FIRST so every warp has finished reading the K tile from sKV AND all sP writes
         * are visible before any thread overwrites sKV with V / reads sP across lanes. */
        __syncthreads();

        /* Cooperative V tile load into the SAME sKV buffer. */
        {
            const int jg = kv_start + c;
            uint4 g0 = make_uint4(0u, 0u, 0u, 0u), g1 = g0;
            if (jg < L) {
                const __half* vp = v + qkv_base + static_cast<size_t>(jg) * static_cast<size_t>(kHeadDim) + dc;
                g0 = *reinterpret_cast<const uint4*>(vp);
                g1 = *reinterpret_cast<const uint4*>(vp + 8);
            }
            uint4* dst = reinterpret_cast<uint4*>(&sKV[c][dc]);
            dst[0] = g0; dst[1] = g1;
        }
        __syncthreads();

        /* O += P @ V via mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32: A frags read from sP
         * (a0=(r0l, kt*16+2*t4), a1=(r0l+8, ..), a2/a3 at +8), B operand is V^T — key pairs
         * (V[kt*16+2*t4, dt*8+g], V[kt*16+2*t4+1, dt*8+g]) packed into b0 and +8/+9 into b1. */
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&sP[r0l][kt * 16 + t4 * 2]);
            const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&sP[r0l + 8][kt * 16 + t4 * 2]);
            const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&sP[r0l][kt * 16 + t4 * 2 + 8]);
            const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&sP[r0l + 8][kt * 16 + t4 * 2 + 8]);
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const uint32_t u_lo0 = static_cast<uint32_t>(__half_as_ushort(sKV[kt * 16 + t4 * 2][dt * 8 + g]));
                const uint32_t u_hi0 = static_cast<uint32_t>(__half_as_ushort(sKV[kt * 16 + t4 * 2 + 1][dt * 8 + g]));
                const uint32_t u_lo1 = static_cast<uint32_t>(__half_as_ushort(sKV[kt * 16 + t4 * 2 + 8][dt * 8 + g]));
                const uint32_t u_hi1 = static_cast<uint32_t>(__half_as_ushort(sKV[kt * 16 + t4 * 2 + 9][dt * 8 + g]));
                const uint32_t b0 = u_lo0 | (u_hi0 << 16);
                const uint32_t b1 = u_lo1 | (u_hi1 << 16);
                float d0 = o_acc[dt][0], d1 = o_acc[dt][1], d2 = o_acc[dt][2], d3 = o_acc[dt][3];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(b0), "r"(b1));
                o_acc[dt][0] = d0; o_acc[dt][1] = d1; o_acc[dt][2] = d2; o_acc[dt][3] = d3;
            }
        }
        __syncthreads();   /* before the next K tile overwrites sKV / next P stage overwrites sP */
    }

    /* ---- epilogue: lane owns (row r0/r1, col dt*8 + t4*2..+1). Normalize by inv_l, fused
     * nan_to_num (!isfinite(v) ? 0.0f : v), pack half2 and store as ONE aligned 32-bit word
     * straight into out_bld[(b*L + row)*kDim + h*kHeadDim + col]. ---- */
    {
        const float inv_l0 = (l0 > 0.0f && isfinite(l0)) ? 1.0f / l0 : 0.0f;
        const float inv_l1 = (l1 > 0.0f && isfinite(l1)) ? 1.0f / l1 : 0.0f;
        __half* obase0 = out_bld + (static_cast<size_t>(b) * static_cast<size_t>(L) +
                                    static_cast<size_t>(r0)) * static_cast<size_t>(kDim) +
                         static_cast<size_t>(h) * static_cast<size_t>(kHeadDim);
        __half* obase1 = out_bld + (static_cast<size_t>(b) * static_cast<size_t>(L) +
                                    static_cast<size_t>(r1)) * static_cast<size_t>(kDim) +
                         static_cast<size_t>(h) * static_cast<size_t>(kHeadDim);
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const int col = dt * 8 + t4 * 2;
            float v0 = o_acc[dt][0] * inv_l0, v1 = o_acc[dt][1] * inv_l0;
            float v2 = o_acc[dt][2] * inv_l1, v3 = o_acc[dt][3] * inv_l1;
            if (!isfinite(v0)) v0 = 0.0f;
            if (!isfinite(v1)) v1 = 0.0f;
            if (!isfinite(v2)) v2 = 0.0f;
            if (!isfinite(v3)) v3 = 0.0f;
            const __half2 ph0 = __floats2half2_rn(v0, v1);
            const __half2 ph1 = __floats2half2_rn(v2, v3);
            uint32_t w0, w1;
            std::memcpy(&w0, &ph0, 4u);
            std::memcpy(&w1, &ph1, 4u);
            if (r0 < L) *reinterpret_cast<uint32_t*>(obase0 + col) = w0;
            if (r1 < L) *reinterpret_cast<uint32_t*>(obase1 + col) = w1;
        }
    }
#else
    /* ---- exact scalar FP32 CUDA-core fallback for sm < 80: identical grid geometry, warp-per-row
     * streaming that mirrors h3_vae_attn_online_fallback_kernel verbatim (plus fused nan_to_num and
     * the direct head-interleaved output layout) so results match on every arch. ---- */
    (void)B;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int bh = static_cast<int>(blockIdx.y);
    const int b = bh >> 4;
    const int h = bh & 15;
    const size_t qkv_base = static_cast<size_t>(static_cast<size_t>(bh) * static_cast<size_t>(L)) *
                            static_cast<size_t>(kHeadDim);
    const float qs = kAttnScale;
    for (int i = warp_id; i < 64; i += 4) {
        const int row = static_cast<int>(blockIdx.x) * 64 + i;
        if (row >= L) continue;
        const __half* qp = q + qkv_base + static_cast<size_t>(row) * static_cast<size_t>(kHeadDim);
        const float q0 = __half2float(qp[lane]);
        const float q1 = __half2float(qp[lane + 32]);
        float m = -INFINITY;
        float l = 0.0f;
        float o0 = 0.0f, o1 = 0.0f;
        const __half* kb = k + qkv_base;
        const __half* vb = v + qkv_base;
        for (int ki = 0; ki < L; ++ki) {
            const __half* kp = kb + static_cast<size_t>(ki) * static_cast<size_t>(kHeadDim);
            const float dot = vae_warp_sum_f32(q0 * __half2float(kp[lane]) +
                                               q1 * __half2float(kp[lane + 32])) * qs;
            if (!isfinite(dot)) continue;
            const float nm = isfinite(m) ? fmaxf(m, dot) : dot;
            const float alpha = (l > 0.0f && isfinite(m) && isfinite(nm)) ? expf(m - nm) : 0.0f;
            const float p = isfinite(nm) ? expf(dot - nm) : 0.0f;
            const __half* vp = vb + static_cast<size_t>(ki) * static_cast<size_t>(kHeadDim);
            o0 = fmaf(o0, alpha, p * __half2float(vp[lane]));
            o1 = fmaf(o1, alpha, p * __half2float(vp[lane + 32]));
            l = fmaf(l, alpha, p);
            m = nm;
        }
        const float inv_l = (l > 0.0f && isfinite(l)) ? (1.0f / l) : 0.0f;
        float r0v = o0 * inv_l;
        float r1v = o1 * inv_l;
        if (!isfinite(r0v)) r0v = 0.0f;
        if (!isfinite(r1v)) r1v = 0.0f;
        __half* dst = out_bld + (static_cast<size_t>(b) * static_cast<size_t>(L) +
                                 static_cast<size_t>(row)) * static_cast<size_t>(kDim) +
                     static_cast<size_t>(h) * static_cast<size_t>(kHeadDim);
        dst[lane]      = __float2half_rn(r0v);
        dst[lane + 32] = __float2half_rn(r1v);
    }
#endif
}

/* x[row, c] += (y[row, c] + bias[c]) * scale[c]. */
__global__ static void h3_vae_bias_scale_res_kernel(
    __half* __restrict__ x,
    const __half* __restrict__ y,
    const float* __restrict__ bias,
    const float* __restrict__ scale,
    size_t M)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = M * (kDim / 4u);
    if (idx >= tot) return;
    const size_t row = idx / (kDim / 4u);
    const int32_t c0 = static_cast<int32_t>((idx - row * (kDim / 4u)) * 4u);
    const size_t off = row * kDim + static_cast<size_t>(c0);

    uint2 rx, ry;
    std::memcpy(&rx, x + off, 8u);
    std::memcpy(&ry, y + off, 8u);
    __half2 x0, x1, y0, y1;
    std::memcpy(&x0, &rx.x, 4u); std::memcpy(&x1, &rx.y, 4u);
    std::memcpy(&y0, &ry.x, 4u); std::memcpy(&y1, &ry.y, 4u);
    const float2 fx0 = __half22float2(x0), fx1 = __half22float2(x1);
    const float2 fy0 = __half22float2(y0), fy1 = __half22float2(y1);
    const float4 bv = *reinterpret_cast<const float4*>(bias + c0);
    const float4 sv = *reinterpret_cast<const float4*>(scale + c0);

    const __half2 o0 = __floats2half2_rn(fmaf(fy0.x + bv.x, sv.x, fx0.x),
                                         fmaf(fy0.y + bv.y, sv.y, fx0.y));
    const __half2 o1 = __floats2half2_rn(fmaf(fy1.x + bv.z, sv.z, fx1.x),
                                         fmaf(fy1.y + bv.w, sv.w, fx1.y));
    uint2 out_u;
    std::memcpy(&out_u.x, &o0, 4u);
    std::memcpy(&out_u.y, &o1, 4u);
    *reinterpret_cast<uint2*>(x + off) = out_u;
}

/* Fused bias + SwiGLU: gu[M, 8192] + b[8192] -> act[M, 4096] = silu(gate) * up. */
__global__ static void h3_vae_bias_swiglu_kernel(
    const __half* __restrict__ gu,
    const float* __restrict__ bias,
    __half* __restrict__ act,
    size_t M)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = M * static_cast<size_t>(kFfnDim);
    if (idx >= tot) return;
    const size_t row = idx / static_cast<size_t>(kFfnDim);
    const int32_t c  = static_cast<int32_t>(idx - row * static_cast<size_t>(kFfnDim));
    const size_t base = row * (2u * static_cast<size_t>(kFfnDim));
    const float g = __half2float(gu[base + c])           + __ldg(bias + c);
    const float u = __half2float(gu[base + kFfnDim + c]) + __ldg(bias + kFfnDim + c);
    const float sg = !isfinite(g) ? ((g > 0.0f) ? g : 0.0f)
                                  : ((g < -88.0f) ? 0.0f : (g / (1.0f + expf(-g))));
    const float prod = sg * u;
    act[idx] = __float2half_rn(isfinite(prod) ? prod : 0.0f);
}

/* FD-W31x SoL fused bias + SwiGLU with half2 / float2 vectorization:
 * gu[M, 8192] + b[8192] -> act[M, 4096] = silu(gate) * up (one half2 pair per thread). */
__global__ static void h3_vae_bias_swiglu_sol_kernel(
    const __half* __restrict__ gu,
    const float* __restrict__ bias,
    __half* __restrict__ act,
    size_t M)
{
    constexpr size_t kFfnHalf = static_cast<size_t>(kFfnDim) / 2u; /* 2048 pairs per row */
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; /* pair index */
    const size_t tot = M * kFfnHalf;
    if (idx >= tot) return;
    const size_t row = idx / kFfnHalf;
    const int32_t c2 = static_cast<int32_t>((idx - row * kFfnHalf) * 2u); /* even column */
    const size_t base = row * (2u * static_cast<size_t>(kFfnDim));

    const __half2 gh = *reinterpret_cast<const __half2*>(gu + base + c2);
    const __half2 uh = *reinterpret_cast<const __half2*>(gu + base + static_cast<size_t>(kFfnDim) + c2);
    const float2 gb = *reinterpret_cast<const float2*>(bias + c2);
    const float2 ub = *reinterpret_cast<const float2*>(bias + static_cast<size_t>(kFfnDim) + c2);
    const float2 gf = __half22float2(gh);
    const float2 uf = __half22float2(uh);
    const float g0 = gf.x + gb.x, g1 = gf.y + gb.y;
    const float u0 = uf.x + ub.x, u1 = uf.y + ub.y;
    auto silu = [](float x) -> float {
        return !isfinite(x) ? ((x > 0.0f) ? x : 0.0f)
                            : ((x < -88.0f) ? 0.0f : (x / (1.0f + expf(-x))));
    };
    float p0 = silu(g0) * u0;
    float p1 = silu(g1) * u1;
    if (!isfinite(p0)) p0 = 0.0f;
    if (!isfinite(p1)) p1 = 0.0f;
    const __half2 o = __floats2half2_rn(p0, p1);
    *reinterpret_cast<__half2*>(act + row * static_cast<size_t>(kFfnDim) + c2) = o;
}

/* Final affine LayerNorm(1024, eps=1e-5) on first np spatial tokens of each tile:
 * h[B*L, 1024] -> out[B*np, 1024]. Uses FP64 variance sum for exact determinism. */
__global__ static void h3_vae_layernorm_spatial_kernel(
    const __half* __restrict__ h_in,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    __half* __restrict__ out,
    int32_t np,
    int32_t L,
    float eps)
{
    __shared__ double s_m[8];
    __shared__ double s_v[8];
    __shared__ float s_params[2];
    const int32_t b   = static_cast<int32_t>(blockIdx.x / static_cast<uint32_t>(np));
    const int32_t tok = static_cast<int32_t>(blockIdx.x - static_cast<uint32_t>(b) * static_cast<uint32_t>(np));
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t c0 = tid * 4;

    const size_t srow = static_cast<size_t>(b) * static_cast<size_t>(L) + static_cast<size_t>(tok);
    uint2 raw;
    std::memcpy(&raw, h_in + srow * kDim + c0, 8u);
    __half2 h0, h1;
    std::memcpy(&h0, &raw.x, 4u); std::memcpy(&h1, &raw.y, 4u);
    const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);

    double sum = static_cast<double>(f0.x) + static_cast<double>(f0.y) +
                 static_cast<double>(f1.x) + static_cast<double>(f1.y);
    double sum2 = static_cast<double>(f0.x) * f0.x + static_cast<double>(f0.y) * f0.y +
                  static_cast<double>(f1.x) * f1.x + static_cast<double>(f1.y) * f1.y;
    for (int off = 16; off > 0; off >>= 1) {
        sum  += __shfl_xor_sync(0xffffffffu, sum, off);
        sum2 += __shfl_xor_sync(0xffffffffu, sum2, off);
    }
    if (lane == 0) { s_m[warp] = sum; s_v[warp] = sum2; }
    __syncthreads();
    if (tid == 0) {
        double tm = 0.0, tv = 0.0;
        for (int w = 0; w < 8; ++w) { tm += s_m[w]; tv += s_v[w]; }
        if (isfinite(tm) && isfinite(tv)) {
            const double inv_d = 1.0 / static_cast<double>(kDim);
            const double mean = tm * inv_d;
            const double var = fmax(tv * inv_d - mean * mean, 0.0);
            const double denom = sqrt(var + static_cast<double>(eps));
            if (isfinite(mean) && isfinite(denom) && denom > 0.0) {
                s_params[0] = static_cast<float>(mean);
                s_params[1] = static_cast<float>(1.0 / denom);
            } else {
                s_params[0] = 0.0f;
                s_params[1] = 0.0f;
            }
        } else {
            s_params[0] = 0.0f;
            s_params[1] = 0.0f;
        }
    }
    __syncthreads();
    const float mean = s_params[0];
    const float istd = s_params[1];
    const float4 gv = *reinterpret_cast<const float4*>(gamma + c0);
    const float4 bv = *reinterpret_cast<const float4*>(beta + c0);

    const __half2 o0 = __floats2half2_rn(fmaf((f0.x - mean) * istd, gv.x, bv.x),
                                         fmaf((f0.y - mean) * istd, gv.y, bv.y));
    const __half2 o1 = __floats2half2_rn(fmaf((f1.x - mean) * istd, gv.z, bv.z),
                                         fmaf((f1.y - mean) * istd, gv.w, bv.w));
    uint2 out_u;
    std::memcpy(&out_u.x, &o0, 4u); std::memcpy(&out_u.y, &o1, 4u);
    const size_t drow = static_cast<size_t>(blockIdx.x);
    *reinterpret_cast<uint2*>(out + drow * kDim + c0) = out_u;
}

/* Add proj_out bias & unpatchify [B, th, tw, 3, 16, 16] F16 -> [B, 3, th*16, tw*16] F32. */
__global__ static void h3_vae_unpatchify_f32_kernel(
    const __half* __restrict__ proj,  /* [B*th*tw, 768] */
    const float* __restrict__ bias,   /* [768] */
    float* __restrict__ out_f32,      /* [B, 3, th*16, tw*16] */
    int32_t B,
    int32_t th,
    int32_t tw)
{
    const int32_t ph = th * kVaeRatio;
    const int32_t pw = tw * kVaeRatio;
    const size_t tile_elems = 3u * static_cast<size_t>(ph) * static_cast<size_t>(pw);
    const size_t tot = static_cast<size_t>(B) * tile_elems;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= tot) return;

    const int32_t b = static_cast<int32_t>(idx / tile_elems);
    const size_t rem = idx - static_cast<size_t>(b) * tile_elems;
    const size_t plane = static_cast<size_t>(ph) * static_cast<size_t>(pw);
    const int32_t c = static_cast<int32_t>(rem / plane);
    const size_t sp = rem - static_cast<size_t>(c) * plane;
    const int32_t y = static_cast<int32_t>(sp / static_cast<size_t>(pw));
    const int32_t x = static_cast<int32_t>(sp - static_cast<size_t>(y) * static_cast<size_t>(pw));

    const int32_t ty = y >> 4, py = y & 15;
    const int32_t tx = x >> 4, px = x & 15;
    const size_t tok = (static_cast<size_t>(b) * static_cast<size_t>(th) + static_cast<size_t>(ty)) *
                       static_cast<size_t>(tw) + static_cast<size_t>(tx);
    const int32_t feat = (c * kVaeRatio + py) * kVaeRatio + px;
    out_f32[idx] = __half2float(proj[tok * kPatchOutDim + feat]) + __ldg(bias + feat);
}

/* ============================================================================
 * cuBLASLt FP16 GEMM Helpers (CUBLAS_COMPUTE_32F, row-major wrappers)
 * ============================================================================ */

static cudaError_t lt_f16_gemm(
    cublasLtHandle_t lt,
    const __half* x,  /* [M, K] row-major */
    const __half* w,  /* [N, K] row-major */
    __half* y,        /* [M, N] row-major */
    void* ws,
    int32_t M,
    int32_t N,
    int32_t K,
    cudaStream_t stream)
{
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasStatus_t st = cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    if (st == CUBLAS_STATUS_SUCCESS) {
        cublasOperation_t op_t = CUBLAS_OP_T, op_n = CUBLAS_OP_N;
        st = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t));
        if (st == CUBLAS_STATUS_SUCCESS)
            st = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n));
    }
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&la, CUDA_R_16F, K, N, K);
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&lb, CUDA_R_16F, K, M, K);
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&lc, CUDA_R_16F, N, M, N);
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatmulPreferenceCreate(&pref);
    if (st == CUBLAS_STATUS_SUCCESS) {
        size_t mws = kLtWsBytes;
        st = cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &mws, sizeof(mws));
    }
    cublasLtMatmulHeuristicResult_t res{};
    int returned = 0;
    if (st == CUBLAS_STATUS_SUCCESS) {
        st = cublasLtMatmulAlgoGetHeuristic(lt, desc, la, lb, lc, lc, pref, 1, &res, &returned);
    }
    if (st == CUBLAS_STATUS_SUCCESS && returned > 0) {
        const float alpha = 1.0f, beta = 0.0f;
        st = cublasLtMatmul(lt, desc, &alpha, w, la, x, lb, &beta, y, lc, y, lc,
                            &res.algo, ws, kLtWsBytes, stream);
    } else if (st == CUBLAS_STATUS_SUCCESS) {
        st = CUBLAS_STATUS_NOT_SUPPORTED;
    }
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (lc) cublasLtMatrixLayoutDestroy(lc);
    if (lb) cublasLtMatrixLayoutDestroy(lb);
    if (la) cublasLtMatrixLayoutDestroy(la);
    if (desc) cublasLtMatmulDescDestroy(desc);
    return (st == CUBLAS_STATUS_SUCCESS) ? cudaSuccess : cudaErrorUnknown;
}

static cudaError_t lt_f16_strided_batched(
    cublasLtHandle_t lt,
    bool trans_b_rm,       /* true: Y = X @ B^T; false: Y = X @ B (row-major) */
    const __half* x_rm,    /* [batch, M, K] */
    const __half* b_rm,    /* trans: [batch, N, K]; notrans: [batch, K, N] */
    void* y_rm,            /* [batch, M, N] */
    cudaDataType_t y_type, /* CUDA_R_32F or CUDA_R_16F */
    void* ws,
    int32_t batch,
    int32_t M,
    int32_t N,
    int32_t K,
    float alpha,
    cudaStream_t stream)
{
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasStatus_t st = cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    if (st == CUBLAS_STATUS_SUCCESS) {
        cublasOperation_t op_a = trans_b_rm ? CUBLAS_OP_T : CUBLAS_OP_N;
        cublasOperation_t op_b = CUBLAS_OP_N;
        st = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a));
        if (st == CUBLAS_STATUS_SUCCESS)
            st = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b));
    }
    const uint64_t a_rows = trans_b_rm ? static_cast<uint64_t>(K) : static_cast<uint64_t>(N);
    const uint64_t a_cols = trans_b_rm ? static_cast<uint64_t>(N) : static_cast<uint64_t>(K);
    const int64_t  a_ld   = static_cast<int64_t>(a_rows);
    const int64_t  sa     = static_cast<int64_t>(N) * static_cast<int64_t>(K);
    const int64_t  sb     = static_cast<int64_t>(M) * static_cast<int64_t>(K);
    const int64_t  sc     = static_cast<int64_t>(M) * static_cast<int64_t>(N);
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&la, CUDA_R_16F, a_rows, a_cols, a_ld);
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&lb, CUDA_R_16F, K, M, K);
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&lc, y_type, N, M, N);
    auto set_batch = [&](cublasLtMatrixLayout_t ly, int64_t stride) {
        if (st == CUBLAS_STATUS_SUCCESS)
            st = cublasLtMatrixLayoutSetAttribute(ly, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
        if (st == CUBLAS_STATUS_SUCCESS)
            st = cublasLtMatrixLayoutSetAttribute(ly, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride));
    };
    set_batch(la, sa);
    set_batch(lb, sb);
    set_batch(lc, sc);
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatmulPreferenceCreate(&pref);
    if (st == CUBLAS_STATUS_SUCCESS) {
        size_t mws = kLtWsBytes;
        st = cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &mws, sizeof(mws));
    }
    cublasLtMatmulHeuristicResult_t res{};
    int returned = 0;
    if (st == CUBLAS_STATUS_SUCCESS) {
        st = cublasLtMatmulAlgoGetHeuristic(lt, desc, la, lb, lc, lc, pref, 1, &res, &returned);
    }
    if (st == CUBLAS_STATUS_SUCCESS && returned > 0) {
        const float beta = 0.0f;
        st = cublasLtMatmul(lt, desc, &alpha, b_rm, la, x_rm, lb, &beta, y_rm, lc, y_rm, lc,
                            &res.algo, ws, kLtWsBytes, stream);
    } else if (st == CUBLAS_STATUS_SUCCESS) {
        st = CUBLAS_STATUS_NOT_SUPPORTED;
    }
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (lc) cublasLtMatrixLayoutDestroy(lc);
    if (lb) cublasLtMatrixLayoutDestroy(lb);
    if (la) cublasLtMatrixLayoutDestroy(la);
    if (desc) cublasLtMatmulDescDestroy(desc);
    return (st == CUBLAS_STATUS_SUCCESS) ? cudaSuccess : cudaErrorUnknown;
}

/* ============================================================================
 * FD-W31x cached cuBLASLt GEMM plans (keyed by shape -> zero per-call heuristic cost)
 * ============================================================================ */

struct LtPlanKey {
    uint32_t kind;    /* 0 = dense FP16 GEMM; 1 = strided batched notrans; 2 = strided batched trans */
    uint32_t y_type;  /* CUDA_R_32F / CUDA_R_16F (kinds 1/2 only) */
    uint32_t batch;   /* kinds 1/2 only */
    uint32_t M, N, K;
};

static inline bool operator==(const LtPlanKey& a, const LtPlanKey& b) {
    return a.kind == b.kind && a.y_type == b.y_type && a.batch == b.batch &&
           a.M == b.M && a.N == b.N && a.K == b.K;
}

struct LtPlanKeyHash {
    size_t operator()(const LtPlanKey& k) const noexcept {
        size_t h = static_cast<size_t>(k.kind) * 0x9E3779B97F4A7C15ull;
        h ^= (static_cast<size_t>(k.y_type) << 56) | (static_cast<size_t>(k.batch) << 40);
        h ^= static_cast<size_t>(k.M) * 0xC2B2AE3D27D4EB4Full;
        h ^= static_cast<size_t>(k.N) * 0x165667B19E3779F9ull;
        h ^= static_cast<size_t>(k.K) * 0x27D4EB2F165667C5ull;
        h ^= h >> 29;
        return h;
    }
};

struct LtPlan {
    cublasLtMatmulDesc_t   desc = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    cublasLtMatmulAlgo_t   algo{};
};

static void lt_plan_destroy(LtPlan& pl) {
    if (pl.lc)   cublasLtMatrixLayoutDestroy(pl.lc);
    if (pl.lb)   cublasLtMatrixLayoutDestroy(pl.lb);
    if (pl.la)   cublasLtMatrixLayoutDestroy(pl.la);
    if (pl.desc) cublasLtMatmulDescDestroy(pl.desc);
    pl.lc = nullptr; pl.lb = nullptr; pl.la = nullptr; pl.desc = nullptr;
}

/* ============================================================================
 * Per-Block Slab Layout (identical for RESIDENT & STREAM -> bit-exact 0 diff!)
 * ============================================================================ */

struct VaeBlockLayout {
    size_t norm1 = 0;
    size_t qkv_w = 0, qkv_b = 0;
    size_t out_w = 0, out_b = 0;
    size_t scale1 = 0;
    size_t norm2 = 0;
    size_t w1_w = 0, w1_b = 0;
    size_t w2_w = 0, w2_b = 0;
    size_t scale2 = 0;
    size_t total_bytes = 0;
};

static bool compute_vae_block_layout(VaeBlockLayout& bl) {
    size_t cur = 0u;
    auto alloc = [&](size_t nb, size_t& off) -> bool {
        if (!safe_align_up(cur, off)) return false;
        return safe_add_size(off, nb, cur);
    };
    if (!alloc(kDim * 4u, bl.norm1)) return false;
    if (!alloc(static_cast<size_t>(3 * kDim) * kDim * 2u, bl.qkv_w)) return false;
    if (!alloc(static_cast<size_t>(3 * kDim) * 4u, bl.qkv_b)) return false;
    if (!alloc(static_cast<size_t>(kDim) * kDim * 2u, bl.out_w)) return false;
    if (!alloc(kDim * 4u, bl.out_b)) return false;
    if (!alloc(kDim * 4u, bl.scale1)) return false;
    if (!alloc(kDim * 4u, bl.norm2)) return false;
    if (!alloc(static_cast<size_t>(2 * kFfnDim) * kDim * 2u, bl.w1_w)) return false;
    if (!alloc(static_cast<size_t>(2 * kFfnDim) * 4u, bl.w1_b)) return false;
    if (!alloc(static_cast<size_t>(kDim) * kFfnDim * 2u, bl.w2_w)) return false;
    if (!alloc(kDim * 4u, bl.w2_b)) return false;
    if (!alloc(kDim * 4u, bl.scale2)) return false;
    return safe_align_up(cur, bl.total_bytes);
}

/* Semantic tiling splitter matching vae.py:686-708 verbatim. */
struct TilePlan {
    std::vector<int32_t> starts;
    std::vector<int32_t> lens;
    std::vector<int32_t> overlaps;
};

static TilePlan split_tiles_exact(int32_t input_len, int32_t tile_size, int32_t overlap_min) {
    TilePlan tp;
    if (tile_size >= input_len) {
        tp.starts.push_back(0);
        tp.lens.push_back(input_len);
        return tp;
    }
    int32_t N = (input_len + tile_size - 1) / tile_size;
    int32_t remaining = 0;
    while (true) {
        const int64_t sum_ov = static_cast<int64_t>(overlap_min) * (N - 1);
        const int64_t rem64 = static_cast<int64_t>(tile_size) * N - sum_ov - input_len;
        if (rem64 < 0) {
            ++N;
        } else {
            remaining = static_cast<int32_t>(rem64);
            break;
        }
    }
    tp.overlaps.assign(static_cast<size_t>(N - 1), overlap_min);
    const int32_t rem_units = remaining / kVaeRatio;
    for (int32_t i = 0; i < rem_units; ++i) {
        tp.overlaps[static_cast<size_t>(i % (N - 1))] += kVaeRatio;
    }
    tp.starts.reserve(static_cast<size_t>(N));
    tp.starts.push_back(0);
    for (int32_t i = 0; i < N - 1; ++i) {
        tp.starts.push_back(tp.starts.back() + tile_size - tp.overlaps[static_cast<size_t>(i)]);
    }
    tp.lens.assign(static_cast<size_t>(N), tile_size);
    return tp;
}

/* Transient decode scratch workspace (aliased attention / FFN buffers -> ~39 MiB at B=4!). */
struct VaeScratch {
    void* buf = nullptr;
    size_t bytes = 0u;
    void*   lt_ws = nullptr;
    __half* lat_in = nullptr;    /* [B*np, 24] */
    __half* lat_pq = nullptr;    /* [B*np, 24] */
    __half* h = nullptr;         /* [B*L, 1024] */
    __half* h_norm = nullptr;    /* [B*L, 1024] */
    __half* qkv_or_act = nullptr;/* max(B*L*3072, B*L*4096) F16 */
    __half* q = nullptr;         /* [B*16*L*64] F16 */
    __half* k = nullptr;         /* [B*16*L*64] F16 */
    __half* v = nullptr;         /* [B*16*L*64] F16 */
    __half* attn_o = nullptr;    /* [B*16*L*64] F16 (aliases proj_out [B*np*768]) */
    float*  s_or_ff = nullptr;   /* max(fast ? B*16*L*L*4 : 0, B*L*8192*2) bytes */
    __half* p_f16 = nullptr;     /* fast ? B*16*L*L*2 : 0 */
    float*  tile_out = nullptr;  /* [B*3*th*16*tw*16] F32 */
    bool    fast_attn = false;

    void release() {
        if (buf) { cudaFree(buf); buf = nullptr; }
        bytes = 0u;
    }
    ~VaeScratch() { release(); }

    cudaError_t init(int32_t B, int32_t th, int32_t tw, bool use_legacy) {
        release();
        if (B <= 0 || th <= 0 || tw <= 0) return cudaErrorInvalidValue;
        size_t np = 0u, L = 0u, bl = 0u, bnp = 0u;
        size_t ph = 0u, pw = 0u, tile_hw = 0u;
        if (!safe_mul_size(static_cast<size_t>(th), static_cast<size_t>(tw), np) ||
            !safe_add_size(np, static_cast<size_t>(kNumSuffix), L) ||
            !safe_mul_size(static_cast<size_t>(B), L, bl) ||
            !safe_mul_size(static_cast<size_t>(B), np, bnp) ||
            !safe_mul_size(static_cast<size_t>(th), static_cast<size_t>(kVaeRatio), ph) ||
            !safe_mul_size(static_cast<size_t>(tw), static_cast<size_t>(kVaeRatio), pw) ||
            !safe_mul_size(ph, pw, tile_hw)) {
            return cudaErrorMemoryAllocation;
        }
        fast_attn = (L <= static_cast<size_t>(kFastAttnMaxL));

        size_t cur = 0u;
        auto alloc = [&](size_t nb, size_t& off) -> bool {
            if (!safe_align_up(cur, off)) return false;
            return safe_add_size(off, nb, cur);
        };
        size_t b_li = 0u, b_qkv = 0u, b_act = 0u, b_bhl = 0u, b_proj = 0u;
        size_t b_s = 0u, b_ff = 0u, b_p = 0u, b_to = 0u, b_tmp = 0u;
        if (!safe_mul_size(bnp, static_cast<size_t>(kLatCh) * 2u, b_li) ||
            !safe_mul_size(bl, 3u * static_cast<size_t>(kDim) * 2u, b_qkv) ||
            !safe_mul_size(bl, static_cast<size_t>(kFfnDim) * 2u, b_act) ||
            !safe_mul_size(bl, static_cast<size_t>(kDim) * 2u, b_bhl) ||
            !safe_mul_size(bnp, static_cast<size_t>(kPatchOutDim) * 2u, b_proj) ||
            !safe_mul_size(bl, 2u * static_cast<size_t>(kFfnDim) * 2u, b_ff) ||
            !safe_mul_size(static_cast<size_t>(B), 3u * 4u, b_tmp) ||
            !safe_mul_size(b_tmp, tile_hw, b_to)) {
            return cudaErrorMemoryAllocation;
        }
        if (use_legacy && fast_attn) {
            size_t bh = 0u, ll = 0u, bhll = 0u;
            if (!safe_mul_size(static_cast<size_t>(B), static_cast<size_t>(kHeads), bh) ||
                !safe_mul_size(L, L, ll) ||
                !safe_mul_size(bh, ll, bhll) ||
                !safe_mul_size(bhll, 4u, b_s) ||
                !safe_mul_size(bhll, 2u, b_p)) {
                return cudaErrorMemoryAllocation;
            }
        }
        const size_t b_qkv_act = std::max(b_qkv, b_act);
        size_t o_ws, o_li, o_lp, o_h, o_hn, o_qa, o_q, o_k, o_v, o_ao, o_sf, o_pf = 0u, o_to;

        if (!alloc(kLtWsBytes, o_ws) ||
            !alloc(b_li, o_li) ||
            !alloc(b_li, o_lp) ||
            !alloc(b_bhl, o_h) ||
            !alloc(b_bhl, o_hn) ||
            !alloc(b_qkv_act, o_qa) ||
            !alloc(b_bhl, o_q) ||
            !alloc(b_bhl, o_k) ||
            !alloc(b_bhl, o_v) ||
            !alloc(std::max(b_bhl, b_proj), o_ao) ||
            !alloc(std::max(b_s, b_ff), o_sf) ||
            (b_p > 0u && !alloc(b_p, o_pf)) ||
            !alloc(b_to, o_to) ||
            !safe_align_up(cur, bytes)) {
            return cudaErrorMemoryAllocation;
        }
        cudaError_t ce = cudaMalloc(&buf, bytes);
        if (ce != cudaSuccess) { buf = nullptr; bytes = 0u; return ce; }
        uint8_t* p = static_cast<uint8_t*>(buf);
        lt_ws      = p + o_ws;
        lat_in     = reinterpret_cast<__half*>(p + o_li);
        lat_pq     = reinterpret_cast<__half*>(p + o_lp);
        h          = reinterpret_cast<__half*>(p + o_h);
        h_norm     = reinterpret_cast<__half*>(p + o_hn);
        qkv_or_act = reinterpret_cast<__half*>(p + o_qa);
        q          = reinterpret_cast<__half*>(p + o_q);
        k          = reinterpret_cast<__half*>(p + o_k);
        v          = reinterpret_cast<__half*>(p + o_v);
        attn_o     = reinterpret_cast<__half*>(p + o_ao);
        s_or_ff    = reinterpret_cast<float*>(p + o_sf);
        p_f16      = b_p > 0u ? reinterpret_cast<__half*>(p + o_pf) : nullptr;
        tile_out   = reinterpret_cast<float*>(p + o_to);
        return cudaSuccess;
    }
};

} /* namespace */

struct FditMinimaxH3Vae {
    cublasLtHandle_t lt = nullptr;
    int32_t num_layers = 0;
    int32_t tile_px = kDefaultTile;
    int32_t tile_ov_min = kDefaultOv;
    int32_t tile_batch = kDefaultBatch;
    int32_t resident_count = 0;

    VaeBlockLayout blk_layout{};

    void* small_arena = nullptr;
    size_t small_arena_bytes = 0u;
    const float*  d_pq_w = nullptr;       /* [24, 24] F32 */
    const float*  d_pq_b = nullptr;       /* [24] F32 */
    const __half* d_xemb_w = nullptr;     /* [1024, 24] F16 */
    const float*  d_xemb_b = nullptr;     /* [1024] F32 */
    const __half* d_reg_toks = nullptr;   /* [4, 1024] F16 */
    const float*  d_norm_out_w = nullptr; /* [1024] F32 */
    const float*  d_norm_out_b = nullptr; /* [1024] F32 */
    const __half* d_proj_w = nullptr;     /* [768, 1024] F16 */
    const float*  d_proj_b = nullptr;     /* [768] F32 */
    const float*  d_inv_freq = nullptr;   /* [8] F32 */

    std::vector<void*> resident_dev;
    std::vector<std::unique_ptr<fdit::PinnedHostBlock>> streamed_host;
    fdit::DoubleBufBlockStreamer streamer;

    /* FD-W31x cached cuBLASLt GEMM plans keyed by (kind, y_type, batch, M, N, K). */
    std::unordered_map<LtPlanKey, LtPlan, LtPlanKeyHash> lt_plans;

    FditMinimaxH3VaeStats stats{};
};

namespace {

/* FD-W31x cached dense FP16 GEMM (same math as lt_f16_gemm, but desc/layouts/algo are created
 * ONCE per (M, N, K) and reused across every tile batch — zero per-call heuristic cost). */
static cudaError_t lt_f16_gemm_cached(
    FditMinimaxH3Vae* vae,
    const __half* x,  /* [M, K] row-major */
    const __half* w,  /* [N, K] row-major */
    __half* y,        /* [M, N] row-major */
    void* ws,
    int32_t M,
    int32_t N,
    int32_t K,
    cudaStream_t stream)
{
    const LtPlanKey key{0u, 0u, 0u, static_cast<uint32_t>(M), static_cast<uint32_t>(N), static_cast<uint32_t>(K)};
    auto it = vae->lt_plans.find(key);
    if (it == vae->lt_plans.end()) {
        LtPlan pl;
        cublasStatus_t st = cublasLtMatmulDescCreate(&pl.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        if (st == CUBLAS_STATUS_SUCCESS) {
            cublasOperation_t op_t = CUBLAS_OP_T, op_n = CUBLAS_OP_N;
            st = cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t));
            if (st == CUBLAS_STATUS_SUCCESS)
                st = cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n));
        }
        if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&pl.la, CUDA_R_16F, K, N, K);
        if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&pl.lb, CUDA_R_16F, K, M, K);
        if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&pl.lc, CUDA_R_16F, N, M, N);
        if (st == CUBLAS_STATUS_SUCCESS) {
            cublasLtMatmulPreference_t pref = nullptr;
            st = cublasLtMatmulPreferenceCreate(&pref);
            if (st == CUBLAS_STATUS_SUCCESS) {
                size_t mws = kLtWsBytes;
                st = cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &mws, sizeof(mws));
            }
            cublasLtMatmulHeuristicResult_t res{};
            int returned = 0;
            if (st == CUBLAS_STATUS_SUCCESS)
                st = cublasLtMatmulAlgoGetHeuristic(vae->lt, pl.desc, pl.la, pl.lb, pl.lc, pl.lc, pref, 1, &res, &returned);
            if (st == CUBLAS_STATUS_SUCCESS && returned > 0) pl.algo = res.algo;
            else st = CUBLAS_STATUS_NOT_SUPPORTED;
            cublasLtMatmulPreferenceDestroy(pref);
        }
        if (st != CUBLAS_STATUS_SUCCESS) {
            lt_plan_destroy(pl);
            return cudaErrorUnknown;
        }
        it = vae->lt_plans.emplace(key, pl).first;
    }
    const LtPlan& pl = it->second;
    const float alpha = 1.0f, beta = 0.0f;
    const cublasStatus_t st = cublasLtMatmul(vae->lt, pl.desc, &alpha, w, pl.la, x, pl.lb, &beta,
                                             y, pl.lc, y, pl.lc, &pl.algo, ws, kLtWsBytes, stream);
    return (st == CUBLAS_STATUS_SUCCESS) ? cudaSuccess : cudaErrorUnknown;
}


static int32_t decode_tile_batch(
    FditMinimaxH3Vae* vae,
    VaeScratch& sc,
    const std::vector<uint16_t>& h_lat_batch,
    int32_t B,
    int32_t th,
    int32_t tw,
    bool use_legacy,
    float* h_tiles_out,
    cudaStream_t stream)
{
    const int32_t np = th * tw;
    const int32_t L  = np + kNumSuffix;
    const int32_t bnp = B * np;
    const int32_t bl  = B * L;

    /* FD-W31x: SoL path uses cached cuBLASLt plans; legacy path keeps the original helpers. */
    auto gemm = [&](const __half* x, const __half* w, __half* y, int32_t M, int32_t N, int32_t K) -> cudaError_t {
        return use_legacy ? lt_f16_gemm(vae->lt, x, w, y, sc.lt_ws, M, N, K, stream)
                          : lt_f16_gemm_cached(vae, x, w, y, sc.lt_ws, M, N, K, stream);
    };

    /* Caller owns sc, h_lat_batch, and h_tiles_out; sync GPU + drain streamer on any early exit. */
    struct VaeSyncOnErr {
        cudaStream_t s;
        fdit::DoubleBufBlockStreamer* st;
        bool primed;
        bool armed;
        ~VaeSyncOnErr() {
            if (armed) {
                (void)cudaStreamSynchronize(s);
                if (primed && st) st->reset_idle();
            }
        }
    } sync_guard{stream, &vae->streamer, false, true};

    cudaError_t ce = cudaMemcpyAsync(sc.lat_in, h_lat_batch.data(),
                                     static_cast<size_t>(bnp) * kLatCh * 2u,
                                     cudaMemcpyHostToDevice, stream);
    if (ce != cudaSuccess) return FDIT_H3_ERR_CUDA;

    /* 1. post_quant_conv (24 -> 24, 1x1) */
    h3_vae_post_quant_kernel<<<div_up_u32(static_cast<size_t>(bnp) * kLatCh, 256u), 256u, 0, stream>>>(
        sc.lat_in, vae->d_pq_w, vae->d_pq_b, sc.lat_pq, bnp);
    ce = cudaGetLastError();
    if (ce != cudaSuccess) return FDIT_H3_ERR_CUDA;

    /* 2. x_embedder (24 -> 1024) + append 4 register tokens + 1 zero token */
    ce = gemm(sc.lat_pq, vae->d_xemb_w, sc.h_norm, bnp, kDim, kLatCh);
    if (ce != cudaSuccess) return FDIT_H3_ERR_CUDA;
    h3_vae_embed_pack_kernel<<<div_up_u32(static_cast<size_t>(bl) * kDim, 256u), 256u, 0, stream>>>(
        sc.h_norm, vae->d_xemb_b, vae->d_reg_toks, sc.h, B, np, L);
    ce = cudaGetLastError();
    if (ce != cudaSuccess) return FDIT_H3_ERR_CUDA;

    /* Prime double-buffered streamer if any blocks are streamed. */
    const int32_t res_n = vae->resident_count;
    const auto& lo = vae->blk_layout;
    if (res_n < vae->num_layers) {
        vae->streamer.reset_idle();
        sync_guard.primed = true;
        ce = vae->streamer.prefetch(0, vae->streamed_host[0]->ptr, lo.total_bytes);
        if (ce != cudaSuccess) return FDIT_H3_ERR_CUDA;
    }

    /* 3. 24 Transformer blocks */
    for (int32_t i = 0; i < vae->num_layers; ++i) {
        void* blk_ptr = nullptr;
        int slot_id = -1;
        if (i < res_n) {
            blk_ptr = vae->resident_dev[static_cast<size_t>(i)];
        } else {
            slot_id = (i - res_n) & 1;
            if (i + 1 < vae->num_layers) {
                const int nxt = (i + 1 - res_n) & 1;
                ce = vae->streamer.prefetch(nxt, vae->streamed_host[static_cast<size_t>(i + 1 - res_n)]->ptr,
                                            lo.total_bytes);
                if (ce != cudaSuccess) return FDIT_H3_ERR_CUDA;
            }
            ce = vae->streamer.acquire(slot_id, stream, &blk_ptr);
            if (ce != cudaSuccess) return FDIT_H3_ERR_CUDA;
        }

        const uint8_t* bp = static_cast<const uint8_t*>(blk_ptr);
        auto pf32 = [&](size_t o) { return reinterpret_cast<const float*>(bp + o); };
        auto pf16 = [&](size_t o) { return reinterpret_cast<const __half*>(bp + o); };

        /* norm1 -> to_qkv */
        if (use_legacy) {
            h3_vae_rmsnorm1024_kernel<<<static_cast<uint32_t>(bl), 256u, 0, stream>>>(
                sc.h, pf32(lo.norm1), sc.h_norm, kNormEps);
        } else {
            h3_vae_rmsnorm1024_sol_kernel<<<static_cast<uint32_t>(bl), 128u, 0, stream>>>(
                sc.h, pf32(lo.norm1), sc.h_norm, kNormEps);
        }
        ce = gemm(sc.h_norm, pf16(lo.qkv_w), sc.qkv_or_act, bl, 3 * kDim, kDim);
        if (ce != cudaSuccess) return FDIT_H3_ERR_CUDA;

        /* Fused bias + head-interleaved split + non-affine QK-RMSNorm + 2D split-half RoPE */
        const size_t qkv_warps = static_cast<size_t>(bl) * kHeads;
        h3_vae_qkv_rmsnorm_rope2d_kernel<<<div_up_u32(qkv_warps, 8u), 256u, 0, stream>>>(
            sc.qkv_or_act, pf32(lo.qkv_b), vae->d_inv_freq, sc.q, sc.k, sc.v, B, L, th, tw, kNormEps);

        /* Attention */
        if (!use_legacy) {
            /* FD-W31x SoL: ONE unified Pure-PTX FP16 FA2 kernel for ALL L (<=512 AND >512),
             * writing head-interleaved FP16 straight into h_norm — no attn_o transpose. */
            const uint32_t fa2_grid_x = div_up_u32(static_cast<size_t>(L), 64u);
            h3_vae_attn_fa2_sol_kernel<<<dim3(fa2_grid_x, static_cast<uint32_t>(B * kHeads)), 128u, 0, stream>>>(
                sc.q, sc.k, sc.v, sc.h_norm, B, L);
            ce = cudaGetLastError();
            if (ce != cudaSuccess) return FDIT_H3_ERR_CUDA;
        } else if (sc.fast_attn) {
            const int32_t bh = B * kHeads;
            ce = lt_f16_strided_batched(vae->lt, true, sc.q, sc.k, sc.s_or_ff, CUDA_R_32F,
                                        sc.lt_ws, bh, L, L, kHeadDim, kAttnScale, stream);
            if (ce != cudaSuccess) return FDIT_H3_ERR_CUDA;
            h3_vae_softmax_f32_to_f16_kernel<<<static_cast<uint32_t>(static_cast<size_t>(bh) * static_cast<size_t>(L)), 128u, 0, stream>>>(
                sc.s_or_ff, sc.p_f16, L);
            ce = lt_f16_strided_batched(vae->lt, false, sc.p_f16, sc.v, sc.attn_o, CUDA_R_16F,
                                        sc.lt_ws, bh, L, kHeadDim, L, 1.0f, stream);
            if (ce != cudaSuccess) return FDIT_H3_ERR_CUDA;
            h3_vae_transpose_attn_out_kernel<<<div_up_u32(static_cast<size_t>(bl) * kDim, 256u), 256u, 0, stream>>>(
                sc.attn_o, sc.h_norm, B, L);
        } else {
            h3_vae_attn_online_fallback_kernel<<<div_up_u32(qkv_warps, 8u), 256u, 0, stream>>>(
                sc.q, sc.k, sc.v, sc.h_norm, B, L);
        }

        /* to_out + bias + scale1 residual */
        ce = gemm(sc.h_norm, pf16(lo.out_w), sc.qkv_or_act, bl, kDim, kDim);
        if (ce != cudaSuccess) return FDIT_H3_ERR_CUDA;
        h3_vae_bias_scale_res_kernel<<<div_up_u32(static_cast<size_t>(bl) * (kDim / 4u), 256u), 256u, 0, stream>>>(
            sc.h, sc.qkv_or_act, pf32(lo.out_b), pf32(lo.scale1), static_cast<size_t>(bl));

        /* norm2 -> ff.w1 -> bias+SwiGLU -> ff.w2 + bias + scale2 residual */
        if (use_legacy) {
            h3_vae_rmsnorm1024_kernel<<<static_cast<uint32_t>(bl), 256u, 0, stream>>>(
                sc.h, pf32(lo.norm2), sc.h_norm, kNormEps);
        } else {
            h3_vae_rmsnorm1024_sol_kernel<<<static_cast<uint32_t>(bl), 128u, 0, stream>>>(
                sc.h, pf32(lo.norm2), sc.h_norm, kNormEps);
        }
        __half* ff_gu = reinterpret_cast<__half*>(sc.s_or_ff);
        ce = gemm(sc.h_norm, pf16(lo.w1_w), ff_gu, bl, 2 * kFfnDim, kDim);
        if (ce != cudaSuccess) return FDIT_H3_ERR_CUDA;
        if (use_legacy) {
            h3_vae_bias_swiglu_kernel<<<div_up_u32(static_cast<size_t>(bl) * kFfnDim, 256u), 256u, 0, stream>>>(
                ff_gu, pf32(lo.w1_b), sc.qkv_or_act, static_cast<size_t>(bl));
        } else {
            h3_vae_bias_swiglu_sol_kernel<<<div_up_u32(static_cast<size_t>(bl) * (kFfnDim / 2u), 256u), 256u, 0, stream>>>(
                ff_gu, pf32(lo.w1_b), sc.qkv_or_act, static_cast<size_t>(bl));
        }
        ce = gemm(sc.qkv_or_act, pf16(lo.w2_w), sc.h_norm, bl, kDim, kFfnDim);
        if (ce != cudaSuccess) return FDIT_H3_ERR_CUDA;
        h3_vae_bias_scale_res_kernel<<<div_up_u32(static_cast<size_t>(bl) * (kDim / 4u), 256u), 256u, 0, stream>>>(
            sc.h, sc.h_norm, pf32(lo.w2_b), pf32(lo.scale2), static_cast<size_t>(bl));

        if (slot_id >= 0) {
            ce = vae->streamer.release(slot_id, stream);
            if (ce != cudaSuccess) return FDIT_H3_ERR_CUDA;
        }
    }

    /* 4. Final affine LayerNorm(1024, 1e-5) on spatial tokens only (drop 5 suffix tokens) */
    h3_vae_layernorm_spatial_kernel<<<static_cast<uint32_t>(bnp), 256u, 0, stream>>>(
        sc.h, vae->d_norm_out_w, vae->d_norm_out_b, sc.h_norm, np, L, kNormEps);
    ce = gemm(sc.h_norm, vae->d_proj_w, sc.attn_o, bnp, kPatchOutDim, kDim);
    if (ce != cudaSuccess) return FDIT_H3_ERR_CUDA;

    const size_t out_elems = static_cast<size_t>(B) * 3u *
                             static_cast<size_t>(th * kVaeRatio) * static_cast<size_t>(tw * kVaeRatio);
    h3_vae_unpatchify_f32_kernel<<<div_up_u32(out_elems, 256u), 256u, 0, stream>>>(
        sc.attn_o, vae->d_proj_b, sc.tile_out, B, th, tw);
    ce = cudaMemcpyAsync(h_tiles_out, sc.tile_out, out_elems * sizeof(float),
                         cudaMemcpyDeviceToHost, stream);
    if (ce != cudaSuccess) return FDIT_H3_ERR_CUDA;
    ce = cudaStreamSynchronize(stream);
    if (res_n < vae->num_layers) vae->streamer.reset_idle();
    sync_guard.armed = false;
    return (ce == cudaSuccess) ? FDIT_H3_OK : FDIT_H3_ERR_CUDA;
}

static int32_t decode_internal(
    FditMinimaxH3Vae* vae,
    const float* lat_nchw_f32_host,
    int32_t lat_h,
    int32_t lat_w,
    int32_t skip_latent_denorm,
    float* out_nchw_f32_host,
    uint8_t* out_rgb8_hwc_host,
    FditMinimaxH3RowCallback row_cb,
    void* user_ctx,
    cudaStream_t stream)
{
    if (!vae || !lat_nchw_f32_host || lat_h <= 0 || lat_w <= 0) return FDIT_H3_ERR_ARG;
    if (!out_nchw_f32_host && !out_rgb8_hwc_host && !row_cb) return FDIT_H3_ERR_ARG;
    if (lat_h > kMaxLatDim || lat_w > kMaxLatDim) return FDIT_H3_ERR_ARG;

    const int32_t H = lat_h * kVaeRatio;
    const int32_t W = lat_w * kVaeRatio;
    size_t lat_plane = 0u, lat_elems = 0u, lat_bytes = 0u;
    size_t hw_check = 0u, tot_check = 0u, out_f32_bytes = 0u;
    if (!safe_mul_size(static_cast<size_t>(lat_h), static_cast<size_t>(lat_w), lat_plane) ||
        !safe_mul_size(lat_plane, static_cast<size_t>(kLatCh), lat_elems) ||
        !safe_mul_size(lat_elems, sizeof(float), lat_bytes) ||
        !safe_mul_size(static_cast<size_t>(H), static_cast<size_t>(W), hw_check) ||
        !safe_mul_size(hw_check, 3u, tot_check) ||
        !safe_mul_size(tot_check, sizeof(float), out_f32_bytes)) {
        return FDIT_H3_ERR_ARG;
    }
    const size_t out_rgb_bytes = tot_check;
    if (ptr_ranges_overlap(out_nchw_f32_host, out_f32_bytes, lat_nchw_f32_host, lat_bytes) ||
        ptr_ranges_overlap(out_rgb8_hwc_host, out_rgb_bytes, lat_nchw_f32_host, lat_bytes) ||
        ptr_ranges_overlap(out_nchw_f32_host, out_f32_bytes, out_rgb8_hwc_host, out_rgb_bytes)) {
        return FDIT_H3_ERR_ARG;
    }

    const double t0 = now_ms();
    /* FD-W31x dynamic per-call opt-out (read on EVERY decode call). */
    const bool use_legacy = h3_vae_use_legacy();
    const TilePlan yp = split_tiles_exact(H, vae->tile_px, vae->tile_ov_min);
    const TilePlan xp = split_tiles_exact(W, vae->tile_px, vae->tile_ov_min);
    const size_t ny = yp.starts.size();
    const size_t nx = xp.starts.size();

    /* All tiles share identical (th, tw) because split_tiles returns either [input_len] or [tile_size]*N. */
    const int32_t th = yp.lens[0] / kVaeRatio;
    const int32_t tw = xp.lens[0] / kVaeRatio;
    const int32_t ph = yp.lens[0];
    const int32_t pw = xp.lens[0];
    const int32_t max_b = std::min(vae->tile_batch, static_cast<int32_t>(nx));

    VaeScratch sc;
    cudaError_t ce = sc.init(max_b, th, tw, use_legacy);
    if (ce != cudaSuccess) return FDIT_H3_ERR_OOM;
    vae->stats.peak_scratch_vram_bytes = std::max(vae->stats.peak_scratch_vram_bytes, sc.bytes);

    size_t tile_plane = 0u, tile_elems = 0u, np_tile = 0u, b_lat_elems = 0u, b_tile_elems = 0u;
    if (!safe_mul_size(static_cast<size_t>(ph), static_cast<size_t>(pw), tile_plane) ||
        !safe_mul_size(tile_plane, 3u, tile_elems) ||
        !safe_mul_size(static_cast<size_t>(th), static_cast<size_t>(tw), np_tile) ||
        !safe_mul_size(static_cast<size_t>(max_b), np_tile, b_lat_elems) ||
        !safe_mul_size(b_lat_elems, static_cast<size_t>(kLatCh), b_lat_elems) ||
        !safe_mul_size(static_cast<size_t>(max_b), tile_elems, b_tile_elems)) {
        return FDIT_H3_ERR_OOM;
    }

    std::vector<uint16_t> h_lat_batch(b_lat_elems);
    std::vector<float> h_tile_batch(b_tile_elems);
    std::vector<float> strip;      /* [3, y_ov_prev, W] */
    std::vector<float> new_strip;  /* [3, y_ov_cur, W] */
    std::vector<float> left_tail;  /* [3, ph, x_ov_prev] */
    std::vector<float> row_band_hwc; /* [out_h, W, 3] for row_cb */

    int32_t out_y = 0;
    for (size_t i = 0u; i < ny; ++i) {
        const int32_t zi = yp.starts[i] / kVaeRatio;
        const int32_t y_ov_prev = (i > 0u) ? yp.overlaps[i - 1u] : 0;
        const int32_t y_ov_next = (i + 1u < ny) ? yp.overlaps[i] : 0;
        const int32_t emit_h = ph - y_ov_next;

        if (y_ov_next > 0) {
            new_strip.resize(3u * static_cast<size_t>(y_ov_next) * static_cast<size_t>(W));
        }
        if (row_cb) {
            row_band_hwc.resize(static_cast<size_t>(emit_h) * static_cast<size_t>(W) * 3u);
        }

        int32_t out_x = 0;
        for (size_t j0 = 0u; j0 < nx; j0 += static_cast<size_t>(max_b)) {
            const int32_t nb = static_cast<int32_t>(std::min(static_cast<size_t>(max_b), nx - j0));

            /* Pack latent tile batch [nb, th*tw, 24] F16 with optional z = z * std + mean. */
            for (int32_t bi = 0; bi < nb; ++bi) {
                const int32_t zj = xp.starts[j0 + static_cast<size_t>(bi)] / kVaeRatio;
                uint16_t* dst = h_lat_batch.data() +
                                static_cast<size_t>(bi) * static_cast<size_t>(th * tw) * kLatCh;
                for (int32_t ty = 0; ty < th; ++ty) {
                    for (int32_t tx = 0; tx < tw; ++tx) {
                        const size_t sp = static_cast<size_t>(zi + ty) * static_cast<size_t>(lat_w) +
                                          static_cast<size_t>(zj + tx);
                        uint16_t* dp = dst + (static_cast<size_t>(ty) * static_cast<size_t>(tw) +
                                              static_cast<size_t>(tx)) * kLatCh;
                        for (int32_t c = 0; c < kLatCh; ++c) {
                            float zv = lat_nchw_f32_host[static_cast<size_t>(c) * lat_plane + sp];
                            if (!std::isfinite(zv)) zv = 0.0f;
                            if (!skip_latent_denorm) zv = zv * kLatentsStd[c] + kLatentsMean[c];
                            dp[c] = host_f32_to_f16(zv);
                        }
                    }
                }
            }

            const int32_t rc = decode_tile_batch(vae, sc, h_lat_batch, nb, th, tw, use_legacy,
                                                 h_tile_batch.data(), stream);
            if (rc != FDIT_H3_OK) return rc;

            /* Sequential linear blend matching vae.py:793-814 verbatim! */
            for (int32_t bi = 0; bi < nb; ++bi) {
                const size_t j = j0 + static_cast<size_t>(bi);
                const int32_t x_pos = xp.starts[j];
                const int32_t x_ov_prev = (j > 0u) ? xp.overlaps[j - 1u] : 0;
                const int32_t x_ov_next = (j + 1u < nx) ? xp.overlaps[j] : 0;
                const int32_t emit_w = pw - x_ov_next;
                float* tile = h_tile_batch.data() + static_cast<size_t>(bi) * tile_elems;

                /* 1) Vertical blend against previous row's already-horizontally-blended bottom strip.
                 * [FM-36] C1 half-sample Hann ramp eliminates the C0 linear-ramp d2y seam kink (+12.9..17.3%). */
                if (i > 0u && y_ov_prev > 0) {
                    const int32_t be = std::min(ph, y_ov_prev);
                    const float inv_be = 1.0f / static_cast<float>(be);
                    constexpr float kHannPi = 3.14159265358979323846f;
                    for (int32_t c = 0; c < 3; ++c) {
                        const float* sp_c = strip.data() + static_cast<size_t>(c) *
                                            static_cast<size_t>(y_ov_prev) * static_cast<size_t>(W);
                        float* tp_c = tile + static_cast<size_t>(c) * tile_plane;
                        for (int32_t y = 0; y < be; ++y) {
                            const float wb = 0.5f * (1.0f - std::cos(kHannPi * (static_cast<float>(y) + 0.5f) * inv_be));
                            const float wa = 1.0f - wb;
                            const float* sr = sp_c + static_cast<size_t>(y_ov_prev - be + y) *
                                              static_cast<size_t>(W) + static_cast<size_t>(x_pos);
                            float* tr = tp_c + static_cast<size_t>(y) * static_cast<size_t>(pw);
                            for (int32_t x = 0; x < pw; ++x) {
                                tr[x] = sr[x] * wa + tr[x] * wb;
                            }
                        }
                    }
                }

                /* 2) Horizontal blend against left neighbor's already-vertically-blended right tail. */
                if (j > 0u && x_ov_prev > 0) {
                    const int32_t be = std::min(pw, x_ov_prev);
                    const float inv_be = 1.0f / static_cast<float>(be);
                    constexpr float kHannPi = 3.14159265358979323846f;
                    for (int32_t c = 0; c < 3; ++c) {
                        const float* lp_c = left_tail.data() + static_cast<size_t>(c) *
                                            static_cast<size_t>(ph) * static_cast<size_t>(x_ov_prev);
                        float* tp_c = tile + static_cast<size_t>(c) * tile_plane;
                        for (int32_t y = 0; y < ph; ++y) {
                            const float* lr = lp_c + static_cast<size_t>(y) * static_cast<size_t>(x_ov_prev) +
                                              static_cast<size_t>(x_ov_prev - be);
                            float* tr = tp_c + static_cast<size_t>(y) * static_cast<size_t>(pw);
                            for (int32_t x = 0; x < be; ++x) {
                                const float wb = 0.5f * (1.0f - std::cos(kHannPi * (static_cast<float>(x) + 0.5f) * inv_be));
                                const float wa = 1.0f - wb;
                                tr[x] = lr[x] * wa + tr[x] * wb;
                            }
                        }
                    }
                }

                /* 3) Clone right overlap into left_tail BEFORE trimming right columns. */
                if (x_ov_next > 0) {
                    left_tail.resize(3u * static_cast<size_t>(ph) * static_cast<size_t>(x_ov_next));
                    for (int32_t c = 0; c < 3; ++c) {
                        const float* tp_c = tile + static_cast<size_t>(c) * tile_plane;
                        float* lp_c = left_tail.data() + static_cast<size_t>(c) *
                                      static_cast<size_t>(ph) * static_cast<size_t>(x_ov_next);
                        for (int32_t y = 0; y < ph; ++y) {
                            std::memcpy(lp_c + static_cast<size_t>(y) * static_cast<size_t>(x_ov_next),
                                        tp_c + static_cast<size_t>(y) * static_cast<size_t>(pw) +
                                        static_cast<size_t>(pw - x_ov_next),
                                        static_cast<size_t>(x_ov_next) * sizeof(float));
                        }
                    }
                }

                /* 4) Save trimmed bottom overlap into new_strip for next tile row. */
                if (y_ov_next > 0) {
                    for (int32_t c = 0; c < 3; ++c) {
                        const float* tp_c = tile + static_cast<size_t>(c) * tile_plane;
                        float* ns_c = new_strip.data() + static_cast<size_t>(c) *
                                      static_cast<size_t>(y_ov_next) * static_cast<size_t>(W);
                        for (int32_t y = 0; y < y_ov_next; ++y) {
                            std::memcpy(ns_c + static_cast<size_t>(y) * static_cast<size_t>(W) +
                                        static_cast<size_t>(out_x),
                                        tp_c + static_cast<size_t>(emit_h + y) * static_cast<size_t>(pw),
                                        static_cast<size_t>(emit_w) * sizeof(float));
                        }
                    }
                }

                /* 5) Finalize ImageNet -> [0, 1] and emit into requested output sinks. */
                auto finalize = [](float v, int32_t c) -> float {
                    float f = v * kImgStd[c] + kImgMean[c];
                    if (!std::isfinite(f)) return 0.0f;
                    return (f < 0.0f) ? 0.0f : ((f > 1.0f) ? 1.0f : f);
                };

                if (out_nchw_f32_host) {
                    for (int32_t c = 0; c < 3; ++c) {
                        const float* tp_c = tile + static_cast<size_t>(c) * tile_plane;
                        float* dst_c = out_nchw_f32_host + static_cast<size_t>(c) * hw_check;
                        for (int32_t y = 0; y < emit_h; ++y) {
                            const float* sr = tp_c + static_cast<size_t>(y) * static_cast<size_t>(pw);
                            float* dr = dst_c + static_cast<size_t>(out_y + y) * static_cast<size_t>(W) +
                                        static_cast<size_t>(out_x);
                            for (int32_t x = 0; x < emit_w; ++x) dr[x] = finalize(sr[x], c);
                        }
                    }
                }
                if (out_rgb8_hwc_host) {
                    const float* r0 = tile;
                    const float* g0 = tile + tile_plane;
                    const float* b0 = tile + 2u * tile_plane;
                    for (int32_t y = 0; y < emit_h; ++y) {
                        const size_t sy = static_cast<size_t>(y) * static_cast<size_t>(pw);
                        uint8_t* dr = out_rgb8_hwc_host +
                                      (static_cast<size_t>(out_y + y) * static_cast<size_t>(W) +
                                       static_cast<size_t>(out_x)) * 3u;
                        for (int32_t x = 0; x < emit_w; ++x) {
                            const size_t ux = static_cast<size_t>(x);
                            const size_t x3 = ux * 3u;
                            dr[x3 + 0u] = static_cast<uint8_t>(std::lrintf(finalize(r0[sy + ux], 0) * 255.0f));
                            dr[x3 + 1u] = static_cast<uint8_t>(std::lrintf(finalize(g0[sy + ux], 1) * 255.0f));
                            dr[x3 + 2u] = static_cast<uint8_t>(std::lrintf(finalize(b0[sy + ux], 2) * 255.0f));
                        }
                    }
                }
                if (row_cb) {
                    const float* r0 = tile;
                    const float* g0 = tile + tile_plane;
                    const float* b0 = tile + 2u * tile_plane;
                    for (int32_t y = 0; y < emit_h; ++y) {
                        const size_t sy = static_cast<size_t>(y) * static_cast<size_t>(pw);
                        float* dr = row_band_hwc.data() +
                                    (static_cast<size_t>(y) * static_cast<size_t>(W) +
                                     static_cast<size_t>(out_x)) * 3u;
                        for (int32_t x = 0; x < emit_w; ++x) {
                            const size_t ux = static_cast<size_t>(x);
                            const size_t x3 = ux * 3u;
                            dr[x3 + 0u] = finalize(r0[sy + ux], 0);
                            dr[x3 + 1u] = finalize(g0[sy + ux], 1);
                            dr[x3 + 2u] = finalize(b0[sy + ux], 2);
                        }
                    }
                }
                out_x += emit_w;
            }
        }

        if (row_cb) {
            const int32_t cb_rc = row_cb(out_y, emit_h, W, row_band_hwc.data(), user_ctx);
            if (cb_rc != FDIT_H3_OK) return cb_rc;
        }
        strip.swap(new_strip);
        out_y += emit_h;
    }

    vae->stats.last_decode_ms = now_ms() - t0;
    vae->stats.last_tiles_x = static_cast<int32_t>(nx);
    vae->stats.last_tiles_y = static_cast<int32_t>(ny);
    return FDIT_H3_OK;
}

} /* namespace */

extern "C" {

FDIT_API void fdit_minimax_h3_vae_default_config(FditMinimaxH3VaeConfig* cfg) {
    if (!cfg) return;
    std::memset(cfg, 0, sizeof(*cfg));
    cfg->residency_mode = FDIT_H3_MODE_AUTO;
    cfg->hybrid_resident_blocks = 0;
    cfg->tile_px = kDefaultTile;
    cfg->tile_overlap_min_px = kDefaultOv;
    cfg->tile_batch = kDefaultBatch;
}

FDIT_API int32_t fdit_minimax_h3_vae_create(
    const char* safetensors_path,
    const FditMinimaxH3VaeConfig* cfg_in,
    FditMinimaxH3Vae** out_vae)
{
    try {
        if (!safetensors_path || !safetensors_path[0] || !out_vae) return FDIT_H3_ERR_ARG;
        *out_vae = nullptr;

        FditMinimaxH3VaeConfig cfg{};
        fdit_minimax_h3_vae_default_config(&cfg);
        if (cfg_in) cfg = *cfg_in;
        if (cfg.residency_mode < FDIT_H3_MODE_AUTO || cfg.residency_mode > FDIT_H3_MODE_HYBRID) {
            return FDIT_H3_ERR_ARG;
        }
        const int32_t tile_px = (cfg.tile_px <= 0) ? kDefaultTile : cfg.tile_px;
        const int32_t ov_min  = (cfg.tile_overlap_min_px < 0) ? kDefaultOv : cfg.tile_overlap_min_px;
        const int32_t tbatch  = (cfg.tile_batch <= 0) ? kDefaultBatch : std::min(cfg.tile_batch, 16);
        if (tile_px > kMaxTilePx || (tile_px % kVaeRatio) != 0 ||
            (ov_min % kVaeRatio) != 0 || ov_min >= tile_px) {
            return FDIT_H3_ERR_ARG;
        }

        const double t0 = now_ms();
        fdit::MappedFile mf;
        if (!mf.open_ro(safetensors_path)) return FDIT_H3_ERR_IO;
        uint64_t db = 0u;
        std::unordered_map<std::string, fdit::StTensorInfo> tm;
        if (!fdit::parse_safetensors_header(mf.data, mf.size, db, tm)) return FDIT_H3_ERR_FORMAT;
        if (!validate_safetensors_map(tm, static_cast<uint64_t>(mf.size) - db)) return FDIT_H3_ERR_FORMAT;

        /* Detect number of 2D ViT decoder layers (expected 24). */
        int32_t n_layers = 0;
        while (tm.find("decoder.transformer_blocks." + std::to_string(n_layers) + ".norm1.weight") != tm.end()) {
            ++n_layers;
            if (n_layers > 256) return FDIT_H3_ERR_FORMAT;
        }
        if (n_layers <= 0) return FDIT_H3_ERR_FORMAT;

        VaePtr vae(new (std::nothrow) FditMinimaxH3Vae());
        if (!vae) return FDIT_H3_ERR_OOM;
        vae->num_layers = n_layers;
        vae->tile_px = tile_px;
        vae->tile_ov_min = ov_min;
        vae->tile_batch = tbatch;

        if (cublasLtCreate(&vae->lt) != CUBLAS_STATUS_SUCCESS) {
            return FDIT_H3_ERR_CUDA;
        }
        if (!compute_vae_block_layout(vae->blk_layout)) {
            return FDIT_H3_ERR_FORMAT;
        }

        const uint8_t* payload = mf.data + db;

        /* Pack small persistent arena (post_quant_conv, x_embedder, register_tokens, norm_out, proj_out, inv_freq). */
        std::vector<uint8_t> sh;
        auto salloc = [&](size_t nb, size_t& off) -> bool {
            size_t next = 0u;
            if (!safe_align_up(sh.size(), off) || !safe_add_size(off, nb, next)) return false;
            sh.resize(next, 0u);
            return true;
        };
        size_t o_pqw, o_pqb, o_xew, o_xeb, o_reg, o_now, o_nob, o_prw, o_prb, o_ifq;
        if (!salloc(kLatCh * kLatCh * 4u, o_pqw) ||
            !salloc(kLatCh * 4u, o_pqb) ||
            !salloc(static_cast<size_t>(kDim) * kLatCh * 2u, o_xew) ||
            !salloc(kDim * 4u, o_xeb) ||
            !salloc(static_cast<size_t>(kNumReg) * kDim * 2u, o_reg) ||
            !salloc(kDim * 4u, o_now) ||
            !salloc(kDim * 4u, o_nob) ||
            !salloc(static_cast<size_t>(kPatchOutDim) * kDim * 2u, o_prw) ||
            !salloc(kPatchOutDim * 4u, o_prb) ||
            !salloc(8u * 4u, o_ifq)) {
            fdit_minimax_h3_vae_destroy(vae.release());
            return FDIT_H3_ERR_OOM;
        }

        /* Accept post_quant_conv.weight as 2D [24,24,1,1] (MiniMaxH3ImageVAE) or 3D [24,24,1,1,1]. */
        bool ok_pq = copy_tensor_as_f32(payload, tm, "post_quant_conv.weight", {kLatCh, kLatCh, 1, 1},
                                        reinterpret_cast<float*>(sh.data() + o_pqw)) ||
                     copy_tensor_as_f32(payload, tm, "post_quant_conv.weight", {kLatCh, kLatCh, 1, 1, 1},
                                        reinterpret_cast<float*>(sh.data() + o_pqw));
        if (!ok_pq ||
            !copy_tensor_as_f32(payload, tm, "post_quant_conv.bias", {kLatCh},
                                reinterpret_cast<float*>(sh.data() + o_pqb)) ||
            !copy_tensor_as_f16(payload, tm, "decoder.x_embedder.weight", {kDim, kLatCh},
                                reinterpret_cast<uint16_t*>(sh.data() + o_xew)) ||
            !copy_tensor_as_f32(payload, tm, "decoder.x_embedder.bias", {kDim},
                                reinterpret_cast<float*>(sh.data() + o_xeb)) ||
            !copy_tensor_as_f16(payload, tm, "decoder.register_tokens", {1, kNumReg, kDim},
                                reinterpret_cast<uint16_t*>(sh.data() + o_reg)) ||
            !copy_tensor_as_f32(payload, tm, "decoder.norm_out.weight", {kDim},
                                reinterpret_cast<float*>(sh.data() + o_now)) ||
            !copy_tensor_as_f32(payload, tm, "decoder.norm_out.bias", {kDim},
                                reinterpret_cast<float*>(sh.data() + o_nob)) ||
            !copy_tensor_as_f16(payload, tm, "decoder.proj_out.weight", {kPatchOutDim, kDim},
                                reinterpret_cast<uint16_t*>(sh.data() + o_prw)) ||
            !copy_tensor_as_f32(payload, tm, "decoder.proj_out.bias", {kPatchOutDim},
                                reinterpret_cast<float*>(sh.data() + o_prb))) {
            fdit_minimax_h3_vae_destroy(vae.release());
            return FDIT_H3_ERR_FORMAT;
        }
        float* ifq = reinterpret_cast<float*>(sh.data() + o_ifq);
        for (int k = 0; k < 8; ++k) {
            ifq[k] = static_cast<float>(1.0 / std::pow(100.0, static_cast<double>(k) * 0.125));
        }

        if (!safe_align_up(sh.size(), vae->small_arena_bytes) ||
            cudaMalloc(&vae->small_arena, vae->small_arena_bytes) != cudaSuccess ||
            cudaMemcpy(vae->small_arena, sh.data(), sh.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
            fdit_minimax_h3_vae_destroy(vae.release());
            return FDIT_H3_ERR_OOM;
        }
        uint8_t* sb = static_cast<uint8_t*>(vae->small_arena);
        vae->d_pq_w       = reinterpret_cast<const float*>(sb + o_pqw);
        vae->d_pq_b       = reinterpret_cast<const float*>(sb + o_pqb);
        vae->d_xemb_w     = reinterpret_cast<const __half*>(sb + o_xew);
        vae->d_xemb_b     = reinterpret_cast<const float*>(sb + o_xeb);
        vae->d_reg_toks   = reinterpret_cast<const __half*>(sb + o_reg);
        vae->d_norm_out_w = reinterpret_cast<const float*>(sb + o_now);
        vae->d_norm_out_b = reinterpret_cast<const float*>(sb + o_nob);
        vae->d_proj_w     = reinterpret_cast<const __half*>(sb + o_prw);
        vae->d_proj_b     = reinterpret_cast<const float*>(sb + o_prb);
        vae->d_inv_freq   = reinterpret_cast<const float*>(sb + o_ifq);

        /* Determine block residency count. */
        const size_t blk_b = vae->blk_layout.total_bytes;
        size_t total_blk_b = 0u;
        if (!safe_mul_size(blk_b, static_cast<size_t>(n_layers), total_blk_b)) {
            return FDIT_H3_ERR_OOM;
        }
        int32_t res_n = n_layers;
        if (cfg.residency_mode == FDIT_H3_MODE_RESIDENT) {
            res_n = n_layers;
        } else if (cfg.residency_mode == FDIT_H3_MODE_STREAM) {
            res_n = 0;
        } else if (cfg.residency_mode == FDIT_H3_MODE_HYBRID) {
            res_n = std::max(0, std::min(n_layers, cfg.hybrid_resident_blocks));
        } else {
            size_t free_b = 0u, tot_b = 0u;
            if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess) {
                const size_t headroom = 512u << 20;
                size_t two_blk = 0u;
                const bool ok_two = safe_mul_size(blk_b, 2u, two_blk);
                if (free_b >= headroom && (free_b - headroom) >= total_blk_b) {
                    res_n = n_layers;
                } else if (ok_two && blk_b > 0u && free_b > headroom && (free_b - headroom) > two_blk) {
                    const size_t nfit = ((free_b - headroom) - two_blk) / blk_b;
                    res_n = (nfit >= static_cast<size_t>(n_layers)) ? n_layers : static_cast<int32_t>(nfit);
                } else {
                    res_n = 0;
                }
            }
        }
        vae->resident_count = res_n;
        vae->resident_dev.assign(static_cast<size_t>(res_n), nullptr);
        vae->streamed_host.resize(static_cast<size_t>(n_layers - res_n));

        std::vector<uint8_t> staging;
        if (res_n > 0) staging.resize(blk_b);
        size_t res_vram = 0u, pin_bytes = 0u;
        const auto& lo = vae->blk_layout;

        for (int32_t i = 0; i < n_layers; ++i) {
            uint8_t* dst = nullptr;
            if (i < res_n) {
                dst = staging.data();
                std::memset(dst, 0, blk_b);
            } else {
                auto pb = std::unique_ptr<fdit::PinnedHostBlock>(new (std::nothrow) fdit::PinnedHostBlock());
                if (!pb || pb->alloc(blk_b) != cudaSuccess) {
                    fdit_minimax_h3_vae_destroy(vae.release());
                    return FDIT_H3_ERR_OOM;
                }
                dst = static_cast<uint8_t*>(pb->ptr);
                std::memset(dst, 0, blk_b);
                pin_bytes += pb->bytes;
                vae->streamed_host[static_cast<size_t>(i - res_n)] = std::move(pb);
            }

            const std::string p = "decoder.transformer_blocks." + std::to_string(i) + ".";
            const bool ok =
                copy_tensor_as_f32(payload, tm, p + "norm1.weight", {kDim}, reinterpret_cast<float*>(dst + lo.norm1)) &&
                copy_tensor_as_f16(payload, tm, p + "attn.to_qkv.weight", {3 * kDim, kDim}, reinterpret_cast<uint16_t*>(dst + lo.qkv_w)) &&
                copy_tensor_as_f32(payload, tm, p + "attn.to_qkv.bias", {3 * kDim}, reinterpret_cast<float*>(dst + lo.qkv_b)) &&
                copy_tensor_as_f16(payload, tm, p + "attn.to_out.weight", {kDim, kDim}, reinterpret_cast<uint16_t*>(dst + lo.out_w)) &&
                copy_tensor_as_f32(payload, tm, p + "attn.to_out.bias", {kDim}, reinterpret_cast<float*>(dst + lo.out_b)) &&
                copy_tensor_as_f32(payload, tm, p + "scale1", {kDim}, reinterpret_cast<float*>(dst + lo.scale1)) &&
                copy_tensor_as_f32(payload, tm, p + "norm2.weight", {kDim}, reinterpret_cast<float*>(dst + lo.norm2)) &&
                copy_tensor_as_f16(payload, tm, p + "ff.w1.weight", {2 * kFfnDim, kDim}, reinterpret_cast<uint16_t*>(dst + lo.w1_w)) &&
                copy_tensor_as_f32(payload, tm, p + "ff.w1.bias", {2 * kFfnDim}, reinterpret_cast<float*>(dst + lo.w1_b)) &&
                copy_tensor_as_f16(payload, tm, p + "ff.w2.weight", {kDim, kFfnDim}, reinterpret_cast<uint16_t*>(dst + lo.w2_w)) &&
                copy_tensor_as_f32(payload, tm, p + "ff.w2.bias", {kDim}, reinterpret_cast<float*>(dst + lo.w2_b)) &&
                copy_tensor_as_f32(payload, tm, p + "scale2", {kDim}, reinterpret_cast<float*>(dst + lo.scale2));
            if (!ok) {
                fdit_minimax_h3_vae_destroy(vae.release());
                return FDIT_H3_ERR_FORMAT;
            }
            if (i < res_n) {
                void* dp = nullptr;
                if (cudaMalloc(&dp, blk_b) != cudaSuccess ||
                    cudaMemcpy(dp, dst, blk_b, cudaMemcpyHostToDevice) != cudaSuccess) {
                    if (dp) cudaFree(dp);
                    fdit_minimax_h3_vae_destroy(vae.release());
                    return FDIT_H3_ERR_OOM;
                }
                vae->resident_dev[static_cast<size_t>(i)] = dp;
                res_vram += blk_b;
            }
        }

        size_t st_vram = 0u;
        if (res_n < n_layers) {
            if (vae->streamer.init(blk_b) != cudaSuccess) {
                fdit_minimax_h3_vae_destroy(vae.release());
                return FDIT_H3_ERR_OOM;
            }
            st_vram = 2u * vae->streamer.slot_bytes();
        }

        vae->stats.load_ms = now_ms() - t0;
        vae->stats.weights_vram_bytes = vae->small_arena_bytes + res_vram;
        vae->stats.streamer_vram_bytes = st_vram;
        vae->stats.pinned_host_bytes = pin_bytes;
        vae->stats.num_layers = n_layers;
        vae->stats.dim = kDim;
        vae->stats.num_heads = kHeads;
        vae->stats.head_dim = kHeadDim;
        vae->stats.resident_blocks = res_n;
        vae->stats.streamed_blocks = n_layers - res_n;
        *out_vae = vae.release();
        return FDIT_H3_OK;
    } catch (const std::bad_alloc&) {
        return FDIT_H3_ERR_OOM;
    } catch (...) {
        return FDIT_H3_ERR_INTERNAL;
    }
}

FDIT_API int32_t fdit_minimax_h3_vae_decode_f32(
    FditMinimaxH3Vae* vae,
    const float* lat_nchw_f32_host,
    int32_t lat_h,
    int32_t lat_w,
    int32_t skip_latent_denorm,
    float* out_nchw_f32_host,
    uint8_t* out_rgb8_hwc_host,
    cudaStream_t stream)
{
    try {
        if (!out_nchw_f32_host && !out_rgb8_hwc_host) return FDIT_H3_ERR_ARG;
        return decode_internal(vae, lat_nchw_f32_host, lat_h, lat_w, skip_latent_denorm,
                               out_nchw_f32_host, out_rgb8_hwc_host, nullptr, nullptr, stream);
    } catch (const std::bad_alloc&) {
        return FDIT_H3_ERR_OOM;
    } catch (...) {
        return FDIT_H3_ERR_INTERNAL;
    }
}

FDIT_API int32_t fdit_minimax_h3_vae_decode_stream(
    FditMinimaxH3Vae* vae,
    const float* lat_nchw_f32_host,
    int32_t lat_h,
    int32_t lat_w,
    int32_t skip_latent_denorm,
    FditMinimaxH3RowCallback row_cb,
    void* user_ctx,
    cudaStream_t stream)
{
    try {
        if (!row_cb) return FDIT_H3_ERR_ARG;
        return decode_internal(vae, lat_nchw_f32_host, lat_h, lat_w, skip_latent_denorm,
                               nullptr, nullptr, row_cb, user_ctx, stream);
    } catch (const std::bad_alloc&) {
        return FDIT_H3_ERR_OOM;
    } catch (...) {
        return FDIT_H3_ERR_INTERNAL;
    }
}

FDIT_API int32_t fdit_minimax_h3_vae_get_stats(
    const FditMinimaxH3Vae* vae,
    FditMinimaxH3VaeStats* out_stats)
{
    if (!vae || !out_stats) return FDIT_H3_ERR_ARG;
    *out_stats = vae->stats;
    return FDIT_H3_OK;
}

FDIT_API void fdit_minimax_h3_vae_destroy(FditMinimaxH3Vae* vae) {
    if (!vae) return;
    vae->streamer.destroy();
    vae->streamed_host.clear();
    for (void* p : vae->resident_dev) {
        if (p) cudaFree(p);
    }
    vae->resident_dev.clear();
    /* FD-W31x: destroy every cached cuBLASLt plan descriptor cleanly (0 B VRAM leak). */
    for (auto& kv : vae->lt_plans) lt_plan_destroy(kv.second);
    vae->lt_plans.clear();
    if (vae->small_arena) { cudaFree(vae->small_arena); vae->small_arena = nullptr; }
    if (vae->lt) { cublasLtDestroy(vae->lt); vae->lt = nullptr; }
    delete vae;
}

} /* extern "C" */
