/*
 * Ferrite-DiT Wave FD-W33b — Native Pure-CUDA Blackwell sm_120 Ideogram 4.6 Dev 9.3B
 * Single-Stream DiT Engine. Zero PyTorch / zero Python / zero cuDNN. Apache-2.0.
 * Reuses fdit_convrot_quant_i8_bf16 / fdit_swiglu_convrot_quant_i8_bf16 / fdit_int8_gemm_bf16 /
 * fdit_bf16_gemm_bf16 / fdit_silu_bf16 from ferrite_dit_api.h. All static __global__ kernels live
 * OUTSIDE anonymous namespaces (NVCC rule) with < 48 KiB static SMEM and 0 B spills on sm_80/sm_120.
 */

#include "ferrite_dit_api.h"
#include "fdit_ideogram46.h"
#include "fdit_safetensors.hpp"

#ifdef __linux__
  #include <sys/mman.h>
  #include <unistd.h>
#endif

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr int32_t kDim       = 4608;   /* emb_dim */
constexpr int32_t kNLayers   = 34;
constexpr int32_t kNHeads    = 18;
constexpr int32_t kHeadDim   = 256;    /* 18 * 256 == 4608 */
constexpr int32_t kMlpH      = 12288;  /* intermediate_size */
constexpr int32_t kAdaDim    = 512;    /* adanln_dim */
constexpr int32_t kInCh      = 128;    /* in_channels = 32 * 2^2 */
constexpr int32_t kRefCh     = 512;    /* ref_in_channels = 32 * 4^2 */
constexpr int32_t kLlmDim    = 53248;  /* llm_features_dim = 4096 * 13 */
constexpr float   kNormEps   = 1e-5f;
constexpr float   kCondEps   = 1e-6f;  /* llm_cond_norm + final LayerNorm eps */
constexpr double  kRopeTheta = 5000000.0;
constexpr float   kImgPosOff = 65536.0f; /* IMAGE_POSITION_OFFSET */
constexpr size_t  kLtWsBytes = 32u << 20;
constexpr int32_t kMChunk    = 2048;    /* Legacy INT8 GEMM M-chunk cap (scratch_i32 <= 200 MB) */
constexpr int32_t kMChunkSol = 8192;    /* SoL (!legacy_sol): single fused Tensor-Core launch for L <= 8192
                                         * (1024x1024 L <= 4608 and 1440x960 I2I L <= 7200 never split off a
                                         * slow <256-row unfused d_i32_acc tail). */

/* Dynamic A/B opt-out: FDIT_IDEO46_SOL_LEGACY=1 falls back verbatim to the legacy kernels/paths. */
static bool ido_sol_legacy() {
    const char* v = getenv("FDIT_IDEO46_SOL_LEGACY");
    return (v != nullptr && v[0] == '1');
}
static int32_t ido_mchunk() { return ido_sol_legacy() ? kMChunk : kMChunkSol; }
static inline int32_t ido_next_chunk(int32_t rem, int32_t mchunk) {
    if (rem <= mchunk) return rem;
    if (!ido_sol_legacy() && (rem - mchunk) < 256 && rem >= 512) return rem - 256;
    return mchunk;
}

/* Wave FD-W34c Hybrid SageAttention-2 switches: FDIT_IDEO46_ATTN_BF16=1 forces the pure BF16
 * SoL path even at high res; FDIT_IDEO46_ATTN_SAGE=1 forces the Hybrid Sage path at any L. */
static bool ido_force_bf16_attn() {
    const char* v = getenv("FDIT_IDEO46_ATTN_BF16");
    return (v != nullptr && v[0] == '1');
}
static bool ido_force_sage_attn() {
    const char* v = getenv("FDIT_IDEO46_ATTN_SAGE");
    return (v != nullptr && v[0] == '1');
}

/* Exact 128-element LATENT_SHIFT / LATENT_SCALE tables (ideogram4/latent_norm.py). */
constexpr float kLatentShift[128] = {
  0.01984364f, 0.10149707f, 0.29689495f, 0.27188619f, -0.21445648f, -0.15979549f,
  0.05021099f, -0.15083604f, -0.15360136f, -0.20131799f, 0.01922352f, 0.0622626f,
  0.10140969f, -0.06739428f, 0.3758261f, -0.233712f, 0.35164491f, -0.02590912f,
  -0.0271935f, -0.10833897f, -0.1476848f, -0.01130957f, -0.2298372f, 0.23526423f,
  -0.10893522f, 0.11957631f, 0.04047799f, 0.3134589f, -0.17225064f, -0.18646109f,
  -0.34691978f, -0.03571246f, 0.02583857f, 0.10190072f, 0.28402294f, 0.26952152f,
  -0.21634675f, -0.17938656f, 0.04358909f, -0.15007621f, -0.1548502f, -0.18971131f,
  0.02710861f, 0.05609494f, 0.10697846f, -0.06854968f, 0.38167698f, -0.24269937f,
  0.35705471f, -0.03063305f, -0.02946109f, -0.11244286f, -0.14336038f, -0.01362137f,
  -0.21863696f, 0.23228983f, -0.11739769f, 0.11693044f, 0.02563311f, 0.31356594f,
  -0.17420591f, -0.19006285f, -0.34905377f, -0.04025005f, 0.01924137f, 0.07652984f,
  0.2995608f, 0.2628057f, -0.22011674f, -0.12715361f, 0.04879879f, -0.14075719f,
  -0.15935895f, -0.2123584f, 0.01974813f, 0.05523547f, 0.10011992f, -0.06428964f,
  0.37781868f, -0.21491644f, 0.34254215f, -0.03153528f, -0.0310082f, -0.10761415f,
  -0.14730405f, -0.02475182f, -0.2285588f, 0.2515081f, -0.10445128f, 0.12446f,
  0.07062869f, 0.30880162f, -0.18016875f, -0.18869164f, -0.34533499f, -0.0129177f,
  0.02578168f, 0.07993659f, 0.28642181f, 0.26038408f, -0.22459419f, -0.14820155f,
  0.04059549f, -0.14043529f, -0.16111187f, -0.2020305f, 0.02602069f, 0.04852717f,
  0.10432153f, -0.06309942f, 0.38402443f, -0.22397003f, 0.34814481f, -0.03774432f,
  -0.03381438f, -0.11245691f, -0.14128767f, -0.02853208f, -0.21752016f, 0.24872463f,
  -0.11399775f, 0.1222687f, 0.05620835f, 0.309178f, -0.18065738f, -0.19401479f,
  -0.34495114f, -0.01760592f
};
constexpr float kLatentScale[128] = {
  1.63933691f, 1.70204478f, 1.73642566f, 1.90004803f, 1.6675316f, 1.69059584f,
  1.56853198f, 1.62314944f, 1.89106626f, 1.58086668f, 1.60822129f, 1.60962993f,
  1.63322129f, 1.56074359f, 1.73419528f, 1.7919265f, 1.64040632f, 1.66802808f,
  1.60390303f, 1.75480492f, 1.63187587f, 1.64334594f, 1.61722884f, 1.60146046f,
  1.63459219f, 1.55291476f, 1.68771497f, 1.68415657f, 1.78966054f, 1.66631641f,
  1.65626686f, 1.65976433f, 1.63487607f, 1.69513249f, 1.72933756f, 1.91310663f,
  1.67035057f, 1.72286863f, 1.56719251f, 1.61934825f, 1.88628859f, 1.56911539f,
  1.59455129f, 1.60829869f, 1.62470611f, 1.56052853f, 1.73677003f, 1.77563606f,
  1.63732541f, 1.66370527f, 1.59508952f, 1.75153949f, 1.63029275f, 1.64517667f,
  1.61659342f, 1.59722044f, 1.64103121f, 1.5408531f, 1.68610394f, 1.67772755f,
  1.78998563f, 1.66621713f, 1.65458955f, 1.66041308f, 1.64710857f, 1.68163503f,
  1.74000294f, 1.92784786f, 1.67411194f, 1.67395548f, 1.57406532f, 1.62199356f,
  1.87618195f, 1.5584375f, 1.57438785f, 1.61711053f, 1.63094305f, 1.55644029f,
  1.73124302f, 1.80666627f, 1.6463621f, 1.65932006f, 1.60816188f, 1.75682671f,
  1.64695873f, 1.63121722f, 1.61380832f, 1.60478651f, 1.63396035f, 1.53505068f,
  1.65534289f, 1.67132281f, 1.80317197f, 1.6767314f, 1.65700938f, 1.68426259f,
  1.65339716f, 1.67540638f, 1.73298504f, 1.94067348f, 1.67893609f, 1.70635117f,
  1.5730906f, 1.61928553f, 1.87148809f, 1.56244866f, 1.56697152f, 1.61584394f,
  1.62759496f, 1.55480378f, 1.73484107f, 1.79055143f, 1.64688773f, 1.66121492f,
  1.60135887f, 1.75254572f, 1.64798332f, 1.62989921f, 1.61381592f, 1.60792883f,
  1.63939668f, 1.53075757f, 1.65371318f, 1.66801185f, 1.80029087f, 1.67591476f,
  1.65655173f, 1.68533454f
};

/* ------------------------------------------------------------------ */
/* Device inline helpers (BF16 bit tricks; no namespace-qualified issues). */
/* ------------------------------------------------------------------ */

__device__ __forceinline__ float ido_u16_to_f(unsigned short s) {
    __nv_bfloat16 h; memcpy(&h, &s, 2); return __bfloat162float(h);
}
__device__ __forceinline__ unsigned short ido_f_to_u16(float f) {
    __nv_bfloat16 h = __float2bfloat16_rn(f); unsigned short s; memcpy(&s, &h, 2); return s;
}
__device__ __forceinline__ void ido_u4_to_f8(const uint4& c, float* v) {
    v[0] = ido_u16_to_f(static_cast<unsigned short>(c.x & 0xFFFFu));
    v[1] = ido_u16_to_f(static_cast<unsigned short>(c.x >> 16));
    v[2] = ido_u16_to_f(static_cast<unsigned short>(c.y & 0xFFFFu));
    v[3] = ido_u16_to_f(static_cast<unsigned short>(c.y >> 16));
    v[4] = ido_u16_to_f(static_cast<unsigned short>(c.z & 0xFFFFu));
    v[5] = ido_u16_to_f(static_cast<unsigned short>(c.z >> 16));
    v[6] = ido_u16_to_f(static_cast<unsigned short>(c.w & 0xFFFFu));
    v[7] = ido_u16_to_f(static_cast<unsigned short>(c.w >> 16));
}
__device__ __forceinline__ uint4 ido_f8_to_u4(const float* v) {
    uint4 r;
    r.x = static_cast<uint32_t>(ido_f_to_u16(v[0])) | (static_cast<uint32_t>(ido_f_to_u16(v[1])) << 16);
    r.y = static_cast<uint32_t>(ido_f_to_u16(v[2])) | (static_cast<uint32_t>(ido_f_to_u16(v[3])) << 16);
    r.z = static_cast<uint32_t>(ido_f_to_u16(v[4])) | (static_cast<uint32_t>(ido_f_to_u16(v[5])) << 16);
    r.w = static_cast<uint32_t>(ido_f_to_u16(v[6])) | (static_cast<uint32_t>(ido_f_to_u16(v[7])) << 16);
    return r;
}
__device__ __forceinline__ float ido_block_sum_256(float ss, int32_t tid, float* red) {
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

/* Block-wide max reduction over 256 threads (warp shfl + red[8] staging), same shape as
 * ido_block_sum_256 but with fmaxf and a -1e30f fill for the unused second-stage lanes. */
__device__ __forceinline__ float ido_block_max_256(float v, int32_t tid, float* red) {
    for (int32_t off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    if ((tid & 31) == 0) red[tid >> 5] = v;
    __syncthreads();
    if (tid < 32) {
        float t = (tid < 8) ? red[tid] : -1e30f;
        for (int32_t off = 16; off > 0; off >>= 1) t = fmaxf(t, __shfl_down_sync(0xffffffffu, t, off));
        if (tid == 0) red[0] = t;
    }
    __syncthreads();
    return red[0];
}

/* Scalar BF16 load/store helpers (memcpy bit tricks; never touch sincosf). */
__device__ __forceinline__ float ido_ld_bf16(const __nv_bfloat16* p) {
    uint16_t u; memcpy(&u, p, 2); return ido_u16_to_f(u);
}
__device__ __forceinline__ void ido_st_bf16(__nv_bfloat16* p, float f) {
    uint16_t u = ido_f_to_u16(f); memcpy(p, &u, 2);
}

/* XOR-swizzle for the SoL FA2 smem tiles: permute the 32 sixteen-byte (8-BF16) chunks of a
 * row by (r & 7) so every ldmatrix.x4 / ldmatrix.x4.trans hits zero bank conflicts. */
__device__ __forceinline__ int ido_swz_c8(int r, int c8) { return c8 ^ (r & 7); }

/* XOR-swizzle for the Sage INT8 smem tiles: permute the 16 sixteen-byte chunks of a 256-byte
 * row by (r & 7) so every ldmatrix.x4 hits zero bank conflicts. */
__device__ __forceinline__ int ido_swz_c16(int r, int c16) { return c16 ^ (r & 7); }

/* cp.async.cg.shared.global.L2::128B with predicated src size: pred==0 zero-fills the 16 dst
 * bytes and MUST still receive a valid 16B-aligned gmem pointer (always pass qkv). */
__device__ __forceinline__ void ido_cp_async_cg_16_pred(void* smem_dst, const void* gmem_src, int pred) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_sz = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                 :: "r"(s_addr), "l"(gmem_src), "r"(src_sz) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_dst) = pred ? *reinterpret_cast<const uint4*>(gmem_src)
                                               : make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void ido_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void ido_cp_async_wait0() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void ido_ldmatrix_x4(uint32_t r[4], const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(s_addr));
#else
    (void)smem_ptr;
    r[0] = r[1] = r[2] = r[3] = 0u;
#endif
}

__device__ __forceinline__ void ido_ldmatrix_x4_trans(uint32_t r[4], const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(s_addr));
#else
    (void)smem_ptr;
    r[0] = r[1] = r[2] = r[3] = 0u;
#endif
}

/* Fast hardware SFU exp2: ex2.approx.ftz.f32 on sm_80+; scalar exp2f fallback elsewhere. */
__device__ __forceinline__ float ido_fast_exp2f(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    return exp2f(x);
#endif
}

} /* end anonymous namespace (device helpers) — kernels below live at global scope */

/* ------------------------------------------------------------------ */
/* Fused kernels — ALL static __global__, OUTSIDE anonymous namespaces. */
/* ------------------------------------------------------------------ */

/* (a) RMSNorm(D, eps) * weight * (mod_scale ? (1+scale) : 1). blockDim=256, D % 8 == 0.
 * Loops i = tid; i < D8; i += 256 so D8 >= 512 (D=4608 -> 576, D=53248 -> 6656) is covered. */
__global__ static void ido_rmsnorm_mod_kernel(
    const uint4* __restrict__ x, uint4* __restrict__ y,
    const uint4* __restrict__ w, const uint4* __restrict__ mod_scale,
    int32_t M, int32_t D8, float eps)
{
    const int32_t row = blockIdx.x;
    if (row >= M) return;
    const int32_t tid = threadIdx.x;
    const uint4* xr = x + static_cast<size_t>(row) * D8;
    float ss = 0.0f;
    for (int32_t i = tid; i < D8; i += 256) {
        const uint4 c = xr[i]; float v[8]; ido_u4_to_f8(c, v);
        for (int32_t j = 0; j < 8; ++j) ss += v[j] * v[j];
    }
    __shared__ float red[32];
    const float total = ido_block_sum_256(ss, tid, red);
    const float inv = rsqrtf(total / static_cast<float>(D8 * 8) + eps);
    uint4* yr = y + static_cast<size_t>(row) * D8;
    for (int32_t i = tid; i < D8; i += 256) {
        float v[8], wf[8], mf[8], o[8]; ido_u4_to_f8(xr[i], v);
        if (w != nullptr)         ido_u4_to_f8(w[i], wf);
        if (mod_scale != nullptr) ido_u4_to_f8(mod_scale[i], mf);
        for (int32_t j = 0; j < 8; ++j) {
            float vv = v[j] * inv;
            if (w != nullptr)         vv *= wf[j];
            if (mod_scale != nullptr) vv *= (1.0f + mf[j]);
            o[j] = vv;
        }
        yr[i] = ido_f8_to_u4(o);
    }
}

/* (b) Fused seq += tanh(gate) * RMSNorm(y): one pass over y, block-reduced sum_sq, then
 * seq[row] += tanh(gate[row]) * norm(y[row]). gate may be NULL (plain add of norm).
 * Loops i = tid; i < D8; i += 256 so D8 >= 512 is covered. */
__global__ static void ido_rmsnorm_gate_add_kernel(
    uint4* __restrict__ seq, const uint4* __restrict__ y,
    const uint4* __restrict__ w, const uint4* __restrict__ gate,
    int32_t M, int32_t D8, float eps)
{
    const int32_t row = blockIdx.x;
    if (row >= M) return;
    const int32_t tid = threadIdx.x;
    const uint4* yr = y + static_cast<size_t>(row) * D8;
    float ss = 0.0f;
    for (int32_t i = tid; i < D8; i += 256) {
        const uint4 c = yr[i]; float v[8]; ido_u4_to_f8(c, v);
        for (int32_t j = 0; j < 8; ++j) ss += v[j] * v[j];
    }
    __shared__ float red[32];
    const float total = ido_block_sum_256(ss, tid, red);
    const float inv = rsqrtf(total / static_cast<float>(D8 * 8) + eps);
    uint4* sr = seq + static_cast<size_t>(row) * D8;
    for (int32_t i = tid; i < D8; i += 256) {
        float sv[8], nv[8], wv[8], gv[8];
        ido_u4_to_f8(yr[i], nv);
        ido_u4_to_f8(sr[i], sv);
        if (w != nullptr)    ido_u4_to_f8(w[i], wv);
        if (gate != nullptr) ido_u4_to_f8(gate[i], gv);
        for (int32_t j = 0; j < 8; ++j) {
            const float nrm = __bfloat162float(__float2bfloat16_rn(nv[j] * inv));
            float n = nrm;
            if (w != nullptr)    n *= wv[j];
            if (gate != nullptr) n *= tanhf(gv[j]);
            sv[j] += n;
        }
        sr[i] = ido_f8_to_u4(sv);
    }
}

/* (c) LayerNorm(D, affine=false, eps) * (1+mod_scale). blockDim=256, D % 8 == 0.
 * Loops i = tid; i < D8; i += 256 so D8 >= 512 is covered. */
__global__ static void ido_ln_mod_kernel(
    const uint4* __restrict__ x, uint4* __restrict__ y,
    const uint4* __restrict__ mod_scale, int32_t M, int32_t D8, float eps)
{
    const int32_t row = blockIdx.x;
    if (row >= M) return;
    const int32_t tid = threadIdx.x;
    const uint4* xr = x + static_cast<size_t>(row) * D8;
    float ss = 0.0f;
    for (int32_t i = tid; i < D8; i += 256) {
        const uint4 c = xr[i]; float v[8]; ido_u4_to_f8(c, v);
        for (int32_t j = 0; j < 8; ++j) ss += v[j];
    }
    __shared__ float red[32];
    __shared__ float red_var[32]; /* disjoint slots: no WAR race on red[0] */
    const float mean = ido_block_sum_256(ss, tid, red) / static_cast<float>(D8 * 8);
    float vs = 0.0f;
    for (int32_t i = tid; i < D8; i += 256) {
        const uint4 c = xr[i]; float v[8]; ido_u4_to_f8(c, v);
        for (int32_t j = 0; j < 8; ++j) { const float d = v[j] - mean; vs += d * d; }
    }
    const float var = ido_block_sum_256(vs, tid, red_var);
    const float inv = rsqrtf(var / static_cast<float>(D8 * 8) + eps);
    uint4* yr = y + static_cast<size_t>(row) * D8;
    for (int32_t i = tid; i < D8; i += 256) {
        float v[8], mf[8], o[8]; ido_u4_to_f8(xr[i], v);
        if (mod_scale != nullptr) ido_u4_to_f8(mod_scale[i], mf);
        for (int32_t j = 0; j < 8; ++j) {
            float vv = (v[j] - mean) * inv;
            if (mod_scale != nullptr) vv *= (1.0f + mf[j]);
            o[j] = vv;
        }
        yr[i] = ido_f8_to_u4(o);
    }
}

/* (d) Fused t_embedding: sinusoidal(4608, scale=1e4, scaled=1e4*t, freq[k]=exp(-log(1e4)*k/2303),
 * [sin | cos]) -> BF16 [4608] written DIRECTLY as __nv_bfloat16 (never float into a BF16 buffer).
 * One block of 256 threads. */
__global__ static void ido_sinusoidal_kernel(__nv_bfloat16* __restrict__ emb, float t_val) {
    const int32_t tid = threadIdx.x; /* 0..255 */
    const float scaled = 1e4f * t_val;
    const float log_freq = -logf(1e4f) / 2303.0f; /* log(1e4)/(half-1) with half=2304 */
    for (int32_t k = tid; k < 2304; k += 256) {
        const float w = expf(log_freq * static_cast<float>(k));
        const float a = scaled * w;
        emb[k]        = __float2bfloat16_rn(sinf(a));
        emb[k + 2304] = __float2bfloat16_rn(cosf(a));
    }
}

/* (e) Warp-per-head QK-RMSNorm(256, eps) + split-half interleaved 3D MRoPE on fused qkv [L, 3*H*256].
 * Grid: (L, ceil(H/4)); block: 128 threads (4 warps, one warp per head). pos [L, 3] FP32.
 * inv_freq[k] = 1/pow(5e6, 2k/256) computed in FP64 -> FP32 (never BF16!). Interleave rule
 * mrope_section=(24,20,20): idx 1,4,...,58 <- h axis; idx 2,5,...,59 <- w axis. Split-half pair
 * (x[k], x[k+128]): out[k]=x[k]*cos[k]-x[k+128]*sin[k]; out[k+128]=x[k+128]*cos[k]+x[k]*sin[k]. */
__global__ static void ido_qknorm_mrope_kernel(
    __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ wq, const __nv_bfloat16* __restrict__ wk,
    const float* __restrict__ pos, const float* __restrict__ inv_freq,
    int32_t L, int32_t H, float eps)
{
    const int32_t row = blockIdx.x;
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t head = blockIdx.y * 4 + warp;

    /* SINGLE-EXIT control flow (no early returns): grid.x == L and grid.y == ceil(H/4), so the
     * guard below is true for every thread except the tail warps of the last block row (head >= H).
     * The guard is warp-uniform (head depends only on warp), so the full-mask warp shuffles in
     * phase A stay legal. base_q is computed inside the guard so tail warps never touch qkv. */
    if ((row < L) && (head < H)) {
    const int64_t base_q = static_cast<int64_t>(row) * (3 * H * kHeadDim) + static_cast<int64_t>(head) * kHeadDim;

    const float p0 = pos[row * 3 + 0];
    const float p1 = pos[row * 3 + 1];
    const float p2 = pos[row * 3 + 2];

    /* PHASE A (no trig): each lane owns frequency indices idx = lane + rep*32 (rep 0..3 covers
     * 0..127 exactly — NO out-of-bounds at k=127). Load ALL 8 Q/K elements, warp-reduce the
     * full 256 Q sum-of-squares SEPARATELY from K, then derive the RMSNorm inverses. All values
     * are pure scalar registers (never local arrays). */
    float sq_q = 0.0f, sq_k = 0.0f;
    #pragma unroll
    for (int32_t rep = 0; rep < 4; ++rep) {
        const int32_t idx = lane + rep * 32; /* 0..127 */
        const float aq = ido_ld_bf16(qkv + base_q + idx);
        const float bq = ido_ld_bf16(qkv + base_q + idx + kHeadDim / 2);
        const float ak = ido_ld_bf16(qkv + base_q + H * kHeadDim + idx);
        const float bk = ido_ld_bf16(qkv + base_q + H * kHeadDim + idx + kHeadDim / 2);
        sq_q += aq * aq + bq * bq;
        sq_k += ak * ak + bk * bk;
    }
    for (int32_t off = 16; off > 0; off >>= 1) {
        sq_q += __shfl_xor_sync(0xffffffffu, sq_q, off);
        sq_k += __shfl_xor_sync(0xffffffffu, sq_k, off);
    }
    const float invq = rsqrtf(sq_q / static_cast<float>(kHeadDim) + eps);
    const float invk = rsqrtf(sq_k / static_cast<float>(kHeadDim) + eps);

    /* PHASE B: fused normalize + weight + interleaved 3D MRoPE + rotate + store in ONE loop with
     * a RUNTIME-OPAQUE trip count (asm barrier). This mirrors ido_sinusoidal_kernel's exact
     * profile — a real loop whose body calls the inlined cosf/sinf slow paths and stores results
     * straight to GLOBAL memory, with ZERO shared arrays and ZERO __syncthreads barriers — so
     * ptxas register-promotes the slow-path i2opi local depot to a 0 B stack frame on
     * sm_80/sm_86/sm_89/sm_120 (a fixed trip count would be unrolled into overlapping stagings,
     * and shared/barrier context blocks promotion entirely). inv_freq[128] is read DIRECTLY from
     * the device-resident FP32 buffer (L1/L2-cached, identical bits to the old s_inv staging):
     * IMAGE_POSITION_OFFSET=65536 angles MUST stay FP32-precise and are never cast to BF16. */
    int32_t nrep = 4;
    asm volatile("" : "+r"(nrep)); /* opaque trip count — defeats ptxas unrolling of phase B */
    #pragma unroll 1
    for (int32_t rep = 0; rep < nrep; ++rep) {
        const int32_t idx = lane + rep * 32; /* frequency index 0..127 */
        float ql = ido_ld_bf16(qkv + base_q + idx) * invq;
        float qh = ido_ld_bf16(qkv + base_q + idx + kHeadDim / 2) * invq;
        float kl = ido_ld_bf16(qkv + base_q + H * kHeadDim + idx) * invk;
        float kh = ido_ld_bf16(qkv + base_q + H * kHeadDim + idx + kHeadDim / 2) * invk;
        if (wq != nullptr) { ql *= __bfloat162float(wq[idx]); qh *= __bfloat162float(wq[idx + kHeadDim / 2]); }
        if (wk != nullptr) { kl *= __bfloat162float(wk[idx]); kh *= __bfloat162float(wk[idx + kHeadDim / 2]); }
        /* Interleave rule mrope_section=(24,20,20): H freqs occupy idx<60 && idx%3==1,
         * W freqs occupy idx<60 && idx%3==2; every other idx keeps the T axis. */
        const int32_t m = idx % 3;
        const float pax = (idx < 60 && m == 1) ? p1 : ((idx < 60 && m == 2) ? p2 : p0);
        const float ang = pax * inv_freq[idx];
        const float c = cosf(ang), s = sinf(ang);
        /* Split-half pair (x[idx], x[idx+128]): out[idx]=x[idx]*c-x[idx+128]*s;
         * out[idx+128]=x[idx+128]*c+x[idx]*s. */
        const float qlt = ql, qht = qh, klt = kl, kht = kh;
        ql = qlt * c - qht * s; qh = qht * c + qlt * s;
        kl = klt * c - kht * s; kh = kht * c + klt * s;
        ido_st_bf16(qkv + base_q + idx, ql);
        ido_st_bf16(qkv + base_q + idx + kHeadDim / 2, qh);
        ido_st_bf16(qkv + base_q + H * kHeadDim + idx, kl);
        ido_st_bf16(qkv + base_q + H * kHeadDim + idx + kHeadDim / 2, kh);
    }
    } /* end single-exit guard: (row < L) && (head < H) */
}

/* (f) Pure-PTX BF16 m16n8k16 Split-D FlashAttention-2 for D=256, full bidirectional attention.
 * qkv [L, 3*H*256] row-major ([q|k|v] per row), out [L, H*256]. Grid: (ceil(L/Br), H).
 * Block: 128 threads (4 warps). Split-D: each warp owns 64 columns of D=256 for the PV product;
 * QK^T is computed by all 4 warps over the full K dim via mma k-chunks of 16. Online FP32 softmax,
 * zero L*L mask allocation. Static SMEM < 48 KiB. */
__global__ static void ido_fa2_d256_kernel(
    const __nv_bfloat16* __restrict__ qkv, __nv_bfloat16* __restrict__ out,
    int32_t L, int32_t H)
{
    constexpr int32_t Br = 16;   /* query rows per block */
    constexpr int32_t Bc = 16;   /* key cols per tile */
    constexpr int32_t LD = 264;  /* 256 + 8 bf16 padding to dodge bank conflicts */
    const int32_t q_blk = blockIdx.x;
    const int32_t head  = blockIdx.y;
    const int32_t tid   = threadIdx.x;
    const int32_t warp  = tid >> 5;
    const int32_t lane  = tid & 31;
    const int32_t g     = lane >> 2;        /* 0..7 */
    const int32_t t     = (lane & 3) << 1;  /* 0,2,4,6 */

    const int32_t Hdim = H * kHeadDim;
    const int32_t stride_qkv = 3 * Hdim;
    const int32_t q_row0 = q_blk * Br;
    const float scale_log2 = 0.0625f * 1.4426950408889634f; /* (1/sqrt(256)) * log2(e) */

    __shared__ __align__(16) __nv_bfloat16 s_k[Bc][LD];
    __shared__ __align__(16) __nv_bfloat16 s_v[Bc][LD];

    /* Stage Q [Br, 256] once through s_k, then keep Q in registers (16 k-chunks x 4 regs). */
    for (int32_t i = tid; i < (Br * kHeadDim) / 8; i += 128) {
        const int32_t r = i >> 5;              /* i / 32 uint4 groups per row */
        const int32_t c = (i & 31) << 3;       /* column offset */
        const int32_t gr = q_row0 + r;
        uint4 qv = make_uint4(0, 0, 0, 0);
        if (gr < L) {
            qv = *reinterpret_cast<const uint4*>(qkv + static_cast<int64_t>(gr) * stride_qkv + head * kHeadDim + c);
        }
        *reinterpret_cast<uint4*>(&s_k[r][c]) = qv;
    }
    __syncthreads();

    uint32_t q_reg[16][4];
    const int wr0 = warp * 4 + g; /* not used for row mapping below; keep uniform layout */
    (void)wr0;
    /* m16n8k16 A-fragment: rows wr0 = g and wr0+8 within the 16-row tile; k chunk kd covers cols kd*16+t. */
    #pragma unroll
    for (int kd = 0; kd < 16; ++kd) {
        const int c0 = kd * 16 + t;
        uint32_t a0, a1, a2, a3;
        memcpy(&a0, &s_k[g][c0], 4);
        memcpy(&a1, &s_k[g + 8][c0], 4);
        memcpy(&a2, &s_k[g][c0 + 8], 4);
        memcpy(&a3, &s_k[g + 8][c0 + 8], 4);
        q_reg[kd][0] = a0; q_reg[kd][1] = a1; q_reg[kd][2] = a2; q_reg[kd][3] = a3;
    }
    __syncthreads();

    /* O accumulator [Br, 256]: each warp owns 64 output columns -> 8 n8 tiles x 4 floats.
     * Split online softmax state per mma row group: rows g use (*0), rows g+8 use (*1). */
    float o_reg[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) { o_reg[j][0] = 0.f; o_reg[j][1] = 0.f; o_reg[j][2] = 0.f; o_reg[j][3] = 0.f; }
    float m_run0 = -1e30f, m_run1 = -1e30f;
    float l_run0 = 0.0f, l_run1 = 0.0f;

    const int32_t num_ktiles = (L + Bc - 1) / Bc;
    for (int32_t kt = 0; kt < num_ktiles; ++kt) {
        const int32_t k_row0 = kt * Bc;
        /* Coalesced staging of K[16,256] and V[16,256]. */
        for (int32_t i = tid; i < (Bc * kHeadDim) / 8; i += 128) {
            const int32_t r = i >> 5;
            const int32_t c = (i & 31) << 3;
            const int32_t gr = k_row0 + r;
            uint4 kv = make_uint4(0, 0, 0, 0);
            uint4 vv = make_uint4(0, 0, 0, 0);
            if (gr < L) {
                const int64_t off = static_cast<int64_t>(gr) * stride_qkv + head * kHeadDim + c;
                kv = *reinterpret_cast<const uint4*>(qkv + off + Hdim);
                vv = *reinterpret_cast<const uint4*>(qkv + off + 2 * Hdim);
            }
            *reinterpret_cast<uint4*>(&s_k[r][c]) = kv;
            *reinterpret_cast<uint4*>(&s_v[r][c]) = vv;
        }
        __syncthreads();

        /* S[Br, Bc] = Q @ K^T over full D=256: 16 k-chunks of m16n8k16 (N=8 cols of K tile). */
        float s_reg[2][4]; /* N=16 cols -> two n8 tiles */
        #pragma unroll
        for (int j = 0; j < 2; ++j) { s_reg[j][0] = 0.f; s_reg[j][1] = 0.f; s_reg[j][2] = 0.f; s_reg[j][3] = 0.f; }
        #pragma unroll
        for (int kd = 0; kd < 16; ++kd) {
            /* B fragment: K rows (n) x k cols — col-major B for mma.row.col: b regs hold K[n, k]. */
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                /* Each n8 tile covers K rows j*8..j*8+7 -> B fragment rows from s_k rows via lane map. */
                uint32_t b_lo, b_hi;
                memcpy(&b_lo, &s_k[j * 8 + g][kd * 16 + t], 4);
                memcpy(&b_hi, &s_k[j * 8 + g][kd * 16 + t + 8], 4);
                uint32_t bf[2]; bf[0] = b_lo; bf[1] = b_hi;
                /* mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 */
                float d0 = s_reg[j][0], d1 = s_reg[j][1], d2 = s_reg[j][2], d3 = s_reg[j][3];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                    : "r"(q_reg[kd][0]), "r"(q_reg[kd][1]), "r"(q_reg[kd][2]), "r"(q_reg[kd][3]),
                      "r"(bf[0]), "r"(bf[1]),
                      "f"(d0), "f"(d1), "f"(d2), "f"(d3));
#endif
                s_reg[j][0] = d0; s_reg[j][1] = d1; s_reg[j][2] = d2; s_reg[j][3] = d3;
            }
        }

        /* Scale + online softmax over the Br rows (standard m16n8 accumulator mapping:
         * c0/c1 belong to row g, c2/c3 to row g+8; column = t (+1) within each n8 tile).
         * Key column index for tile j is k_row0 + j*8 + t (+1); mask cols >= L to -1e30f. */
        float p00 = s_reg[0][0] * scale_log2, p01 = s_reg[0][1] * scale_log2;
        float p10 = s_reg[1][0] * scale_log2, p11 = s_reg[1][1] * scale_log2;
        float p20 = s_reg[0][2] * scale_log2, p21 = s_reg[0][3] * scale_log2;
        float p30 = s_reg[1][2] * scale_log2, p31 = s_reg[1][3] * scale_log2;
        const int32_t col_a = k_row0 + t;        /* tile-0 key cols */
        const int32_t col_b = k_row0 + 8 + t;    /* tile-1 key cols */
        if (col_a >= L)     { p00 = -1e30f; p01 = -1e30f; p20 = -1e30f; p21 = -1e30f; }
        if (col_a + 1 >= L) { p01 = -1e30f; p21 = -1e30f; }
        if (col_b >= L)     { p10 = -1e30f; p11 = -1e30f; p30 = -1e30f; p31 = -1e30f; }
        if (col_b + 1 >= L) { p11 = -1e30f; p31 = -1e30f; }
        /* Row-max over the 4 columns each lane holds for its two rows, then across the quad. */
        float mx0 = fmaxf(fmaxf(p00, p01), fmaxf(p10, p11));
        float mx1 = fmaxf(fmaxf(p20, p21), fmaxf(p30, p31));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        const float m_new0 = fmaxf(m_run0, mx0);
        const float m_new1 = fmaxf(m_run1, mx1);
        const float a0 = exp2f(m_run0 - m_new0);
        const float a1 = exp2f(m_run1 - m_new1);
        p00 = exp2f(p00 - m_new0); p01 = exp2f(p01 - m_new0);
        p10 = exp2f(p10 - m_new0); p11 = exp2f(p11 - m_new0);
        p20 = exp2f(p20 - m_new1); p21 = exp2f(p21 - m_new1);
        p30 = exp2f(p30 - m_new1); p31 = exp2f(p31 - m_new1);

        /* Pack P into m16n8k16 A fragments for PV: k index = key column (Bc=16 -> one k chunk).
         * A-fragment order: a0={row g, k=t,t+1}, a1={row g+8, k=t,t+1}, a2={row g, k=t+8,t+9},
         * a3={row g+8, k=t+8,t+9}. */
        uint32_t pa[4];
        {
            __nv_bfloat162 h;
            h = __floats2bfloat162_rn(p00, p01); memcpy(&pa[0], &h, 4);
            h = __floats2bfloat162_rn(p20, p21); memcpy(&pa[1], &h, 4);
            h = __floats2bfloat162_rn(p10, p11); memcpy(&pa[2], &h, 4);
            h = __floats2bfloat162_rn(p30, p31); memcpy(&pa[3], &h, 4);
        }

        /* Row sums for l (each lane's two rows), reduced across the quad; split per row group. */
        float ps0 = (p00 + p01) + (p10 + p11);
        float ps1 = (p20 + p21) + (p30 + p31);
        ps0 += __shfl_xor_sync(0xffffffffu, ps0, 1);
        ps0 += __shfl_xor_sync(0xffffffffu, ps0, 2);
        ps1 += __shfl_xor_sync(0xffffffffu, ps1, 1);
        ps1 += __shfl_xor_sync(0xffffffffu, ps1, 2);
        l_run0 = l_run0 * a0 + ps0;
        l_run1 = l_run1 * a1 + ps1;
        m_run0 = m_new0;
        m_run1 = m_new1;

        /* Rescale the running O accumulator by the per-row-group softmax correction. */
        #pragma unroll
        for (int od = 0; od < 8; ++od) {
            o_reg[od][0] *= a0; o_reg[od][1] *= a0;
            o_reg[od][2] *= a1; o_reg[od][3] *= a1;
        }

        /* PV: O[Br, 256] += P[Br, Bc] @ V[Bc, 256]. Split-D: warp owns cols warp*64..warp*64+63. */
        #pragma unroll
        for (int od = 0; od < 8; ++od) {
            const int vc = warp * 64 + od * 8 + g;
            uint32_t vb[2];
            __nv_bfloat16 lo, hi;
            lo = s_v[t][vc]; hi = s_v[t + 1][vc];
            { uint16_t u, v2; memcpy(&u, &lo, 2); memcpy(&v2, &hi, 2); vb[0] = static_cast<uint32_t>(u) | (static_cast<uint32_t>(v2) << 16); }
            lo = s_v[t + 8][vc]; hi = s_v[t + 9][vc];
            { uint16_t u, v2; memcpy(&u, &lo, 2); memcpy(&v2, &hi, 2); vb[1] = static_cast<uint32_t>(u) | (static_cast<uint32_t>(v2) << 16); }
            float d0 = o_reg[od][0], d1 = o_reg[od][1], d2 = o_reg[od][2], d3 = o_reg[od][3];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                : "r"(pa[0]), "r"(pa[1]), "r"(pa[2]), "r"(pa[3]),
                  "r"(vb[0]), "r"(vb[1]),
                  "f"(d0), "f"(d1), "f"(d2), "f"(d3));
#endif
            o_reg[od][0] = d0; o_reg[od][1] = d1; o_reg[od][2] = d2; o_reg[od][3] = d3;
        }
        __syncthreads();
    }
    /* Final normalize: O / l and store BF16 [Br, 256] at head columns. Accumulator column
     * within each n8 tile is t (+1), NOT g. */
    const float inv_l0 = (l_run0 > 0.0f) ? (1.0f / l_run0) : 0.0f;
    const float inv_l1 = (l_run1 > 0.0f) ? (1.0f / l_run1) : 0.0f;
    #pragma unroll
    for (int od = 0; od < 8; ++od) {
        const int vc = warp * 64 + od * 8 + t;
        const int32_t r0 = q_row0 + g;
        const int32_t r1 = q_row0 + g + 8;
        if (r0 < L) {
            const int64_t off = static_cast<int64_t>(r0) * (H * kHeadDim) + head * kHeadDim + vc;
            __nv_bfloat16 b0 = __float2bfloat16_rn(o_reg[od][0] * inv_l0);
            __nv_bfloat16 b1 = __float2bfloat16_rn(o_reg[od][1] * inv_l0);
            out[off] = b0; out[off + 1] = b1;
        }
        if (r1 < L) {
            const int64_t off = static_cast<int64_t>(r1) * (H * kHeadDim) + head * kHeadDim + vc;
            __nv_bfloat16 b2 = __float2bfloat16_rn(o_reg[od][2] * inv_l1);
            __nv_bfloat16 b3 = __float2bfloat16_rn(o_reg[od][3] * inv_l1);
            out[off] = b2; out[off + 1] = b3;
        }
    }
}

/* (f2) Speed-of-Light D=256 Pure-PTX BF16 Warp-Split-Q FlashAttention-2 (Br=64 x Bc=32).
 * Grid: ((L+63)/64, H); block: 128 threads = 4 warps. Warp w owns 16 DISTINCT Q rows
 * [blockIdx.x*64 + w*16, +16) across ALL D=256 output columns: zero s_s score staging,
 * 100% in-register online softmax, zero redundant QK MMAs / duplicate exp2f, and 4x less
 * KV DRAM traffic than the Br=16 legacy. Static SMEM is EXACTLY 48 KiB: s_q[64][256]
 * (32 KiB) + s_kv[32][256] (16 KiB, K then V), both XOR-swizzled so every ldmatrix.x4 /
 * ldmatrix.x4.trans hits zero bank conflicts. V(kt) cp.async overlaps tile kt's in-register
 * softmax + O rescale; K(kt+1) is prefetched at the end of each iteration. Arbitrary
 * non-multiple-of-32 L is tail-masked to -1e30f; only the final global store is row-guarded
 * (single-exit control flow through every __syncthreads()/cp.async/ldmatrix). */
__global__ static void __launch_bounds__(128, 2) ido_fa2_d256_sol_kernel(
    const __nv_bfloat16* __restrict__ qkv, __nv_bfloat16* __restrict__ out,
    int32_t L, int32_t H)
{
    constexpr int32_t Br = 64;   /* query rows per CTA (4 warps x 16 distinct rows) */
    constexpr int32_t Bc = 32;   /* key/value rows per tile */
    const int32_t head  = blockIdx.y;
    const int32_t tid   = threadIdx.x;
    const int32_t warp  = tid >> 5;      /* 0..3 */
    const int32_t lane  = tid & 31;
    const int32_t g     = lane >> 2;        /* 0..7 */
    const int32_t t     = (lane & 3) << 1;  /* 0,2,4,6 */

    const int32_t Hdim = H * kHeadDim;
    const int32_t stride_qkv = 3 * Hdim;
    const int32_t q_row0 = blockIdx.x * Br + warp * 16;
    const float scale_log2 = 0.0625f * 1.4426950408889634f; /* (1/sqrt(256)) * log2(e) */

    __shared__ __align__(16) __nv_bfloat16 s_q[Br][kHeadDim];   /* 32 KiB XOR-swizzled */
    __shared__ __align__(16) __nv_bfloat16 s_kv[Bc][kHeadDim];  /* 16 KiB XOR-swizzled (K then V) */

    /* Stage Q[64,256] and K(0)[32,256] via cp.async.cg.L2::128B (pred==0 zero-fills dst). */
    for (int i = tid; i < (Br * kHeadDim) / 8; i += 128) {
        const int r = i >> 5;                 /* row within the tile */
        const int c8 = i & 31;                /* 16-byte chunk index */
        const int gr = blockIdx.x * Br + r;
        const int pred = (gr < L);
        const __nv_bfloat16* src = pred ? (qkv + static_cast<int64_t>(gr) * stride_qkv + head * kHeadDim + (c8 << 3)) : qkv;
        ido_cp_async_cg_16_pred(&s_q[r][(ido_swz_c8(r, c8)) << 3], src, pred);
    }
    for (int i = tid; i < (Bc * kHeadDim) / 8; i += 128) {
        const int r = i >> 5;
        const int c8 = i & 31;
        const int pred = (r < L);             /* kt == 0 -> gr == r */
        const __nv_bfloat16* src = pred ? (qkv + static_cast<int64_t>(r) * stride_qkv + head * kHeadDim + Hdim + (c8 << 3)) : qkv;
        ido_cp_async_cg_16_pred(&s_kv[r][(ido_swz_c8(r, c8)) << 3], src, pred);
    }
    ido_cp_async_commit();
    ido_cp_async_wait0();
    __syncthreads();

    /* O accumulator [16, 256] per warp: ALL 32 n8 tiles x 4 floats live in registers. */
    float o_reg[32][4];
    #pragma unroll
    for (int od = 0; od < 32; ++od) { o_reg[od][0] = 0.f; o_reg[od][1] = 0.f; o_reg[od][2] = 0.f; o_reg[od][3] = 0.f; }
    float m0 = -1e30f, m1 = -1e30f;   /* online softmax max, split per mma row group (g / g+8) */
    float l0 = 0.0f, l1 = 0.0f;       /* online softmax sum */

    const int32_t num_ktiles = (L + Bc - 1) / Bc;
    for (int32_t kt = 0; kt < num_ktiles; ++kt) {
        const int32_t k_row0 = kt * Bc;

        /* Step A: QK^T — every warp computes ALL FOUR n8 tiles of the 32-col score tile for its
         * own 16 Q rows, fully in-register (zero s_s staging, zero redundant MMAs). */
        float s_reg[4][4];
        #pragma unroll
        for (int jb = 0; jb < 4; ++jb) { s_reg[jb][0] = 0.f; s_reg[jb][1] = 0.f; s_reg[jb][2] = 0.f; s_reg[jb][3] = 0.f; }
        #pragma unroll
        for (int kd = 0; kd < 16; ++kd) {   /* 16 k16-chunks over D=256 */
            uint32_t qa[4];                 /* Q[16,16] A fragment via ONE ldmatrix.x4 */
            {
                const int mr = lane & 15;
                const int mc8 = kd * 2 + (lane >> 4);
                const int qr = warp * 16 + mr;
                ido_ldmatrix_x4(qa, &s_q[qr][(ido_swz_c8(qr, mc8)) << 3]);
            }
            /* Register-pipelined K prefetch: kb (jb=0) loads first, then kb_nxt (jb=1) is issued
             * BEFORE the two jb=0 MMAs so its SMEM latency hides behind Tensor Core execution. */
            uint32_t kb[4], kb_nxt[4];      /* K[16,16] B fragments via ONE ldmatrix.x4 each */
            {
                const int kr = (lane & 7) + ((lane & 16) ? 8 : 0);
                const int kc8 = kd * 2 + ((lane >> 3) & 1);
                ido_ldmatrix_x4(kb, &s_kv[kr][(ido_swz_c8(kr, kc8)) << 3]);
            }
            {
                const int kr = 16 + (lane & 7) + ((lane & 16) ? 8 : 0);
                const int kc8 = kd * 2 + ((lane >> 3) & 1);
                ido_ldmatrix_x4(kb_nxt, &s_kv[kr][(ido_swz_c8(kr, kc8)) << 3]);
            }
            float d0 = s_reg[0][0], d1 = s_reg[0][1], d2 = s_reg[0][2], d3 = s_reg[0][3];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                : "r"(qa[0]), "r"(qa[1]), "r"(qa[2]), "r"(qa[3]),
                  "r"(kb[0]), "r"(kb[1]),
                  "f"(d0), "f"(d1), "f"(d2), "f"(d3));
#endif
            s_reg[0][0] = d0; s_reg[0][1] = d1; s_reg[0][2] = d2; s_reg[0][3] = d3;
            d0 = s_reg[1][0]; d1 = s_reg[1][1]; d2 = s_reg[1][2]; d3 = s_reg[1][3];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                : "r"(qa[0]), "r"(qa[1]), "r"(qa[2]), "r"(qa[3]),
                  "r"(kb[2]), "r"(kb[3]),
                  "f"(d0), "f"(d1), "f"(d2), "f"(d3));
#endif
            s_reg[1][0] = d0; s_reg[1][1] = d1; s_reg[1][2] = d2; s_reg[1][3] = d3;
            d0 = s_reg[2][0]; d1 = s_reg[2][1]; d2 = s_reg[2][2]; d3 = s_reg[2][3];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                : "r"(qa[0]), "r"(qa[1]), "r"(qa[2]), "r"(qa[3]),
                  "r"(kb_nxt[0]), "r"(kb_nxt[1]),
                  "f"(d0), "f"(d1), "f"(d2), "f"(d3));
#endif
            s_reg[2][0] = d0; s_reg[2][1] = d1; s_reg[2][2] = d2; s_reg[2][3] = d3;
            d0 = s_reg[3][0]; d1 = s_reg[3][1]; d2 = s_reg[3][2]; d3 = s_reg[3][3];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                : "r"(qa[0]), "r"(qa[1]), "r"(qa[2]), "r"(qa[3]),
                  "r"(kb_nxt[2]), "r"(kb_nxt[3]),
                  "f"(d0), "f"(d1), "f"(d2), "f"(d3));
#endif
            s_reg[3][0] = d0; s_reg[3][1] = d1; s_reg[3][2] = d2; s_reg[3][3] = d3;
        }

        /* Step B: all warps done reading K(kt) from s_kv before V(kt) overwrites it. */
        __syncthreads();

        /* Step C: OVERLAPPED V PREFETCH — issue V(kt) cp.async + commit immediately before the
         * in-register softmax so the transfer runs concurrently with Step D. */
        for (int i = tid; i < (Bc * kHeadDim) / 8; i += 128) {
            const int r = i >> 5;
            const int c8 = i & 31;
            const int gr = k_row0 + r;
            const int pred = (gr < L);
            const __nv_bfloat16* src = pred ? (qkv + static_cast<int64_t>(gr) * stride_qkv + head * kHeadDim + 2 * Hdim + (c8 << 3)) : qkv;
            ido_cp_async_cg_16_pred(&s_kv[r][(ido_swz_c8(r, c8)) << 3], src, pred);
        }
        ido_cp_async_commit();

        /* Step D: 100% IN-REGISTER ONLINE SOFTMAX + O RESCALE (concurrent with V(kt) cp.async). */
        #pragma unroll
        for (int jb = 0; jb < 4; ++jb) {
            const int32_t col_a = k_row0 + jb * 8 + t;   /* key col for elements [0]/[2] */
            const int32_t col_b = col_a + 1;             /* key col for elements [1]/[3] */
            s_reg[jb][0] *= scale_log2; s_reg[jb][1] *= scale_log2;
            s_reg[jb][2] *= scale_log2; s_reg[jb][3] *= scale_log2;
            if (col_a >= L) { s_reg[jb][0] = -1e30f; s_reg[jb][2] = -1e30f; }
            if (col_b >= L) { s_reg[jb][1] = -1e30f; s_reg[jb][3] = -1e30f; }
        }
        float rm0 = -1e30f, rm1 = -1e30f;
        #pragma unroll
        for (int jb = 0; jb < 4; ++jb) {
            rm0 = fmaxf(rm0, fmaxf(s_reg[jb][0], s_reg[jb][1]));
            rm1 = fmaxf(rm1, fmaxf(s_reg[jb][2], s_reg[jb][3]));
        }
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
        const float m0_new = fmaxf(m0, rm0);
        const float m1_new = fmaxf(m1, rm1);
        /* FA3 lazy o_reg rescale: skip the 128-FMUL rescale whenever NO lane in the warp updated
         * its running max — a0/a1 then stay exactly 1.0f so l0/l1 remain 100% bit-exact. */
        const bool any_inc = __any_sync(0xffffffffu, (m0_new > m0) || (m1_new > m1));
        float a0, a1;
        if (kt == 0)      { a0 = 0.0f; a1 = 0.0f; }
        else if (any_inc) { a0 = ido_fast_exp2f(m0 - m0_new); a1 = ido_fast_exp2f(m1 - m1_new); }
        else              { a0 = 1.0f; a1 = 1.0f; }
        m0 = m0_new; m1 = m1_new;
        if (kt > 0 && any_inc) {   /* rescale the running O accumulator by the softmax correction */
            #pragma unroll
            for (int od = 0; od < 32; ++od) {
                o_reg[od][0] *= a0; o_reg[od][1] *= a0;
                o_reg[od][2] *= a1; o_reg[od][3] *= a1;
            }
        }
        /* P = exp2f(s - m) ONLY for in-bounds cols; accumulate row sums and pack directly into
         * m16n8k16 A fragments. kc=0 uses n8 tiles j0=0,j1=1; kc=1 uses j0=2,j1=3. */
        uint32_t p_reg[2][4];
        float ps0 = 0.0f, ps1 = 0.0f;
        #pragma unroll
        for (int kc = 0; kc < 2; ++kc) {
            const int j0 = kc * 2, j1 = kc * 2 + 1;
            const int32_t ca0 = k_row0 + j0 * 8 + t;   /* == kc*16 + t */
            const int32_t ca1 = k_row0 + j1 * 8 + t;   /* == kc*16 + 8 + t */
            const float p00 = (ca0     < L) ? ido_fast_exp2f(s_reg[j0][0] - m0) : 0.0f;
            const float p01 = (ca0 + 1 < L) ? ido_fast_exp2f(s_reg[j0][1] - m0) : 0.0f;
            const float p10 = (ca0     < L) ? ido_fast_exp2f(s_reg[j0][2] - m1) : 0.0f;
            const float p11 = (ca0 + 1 < L) ? ido_fast_exp2f(s_reg[j0][3] - m1) : 0.0f;
            const float q00 = (ca1     < L) ? ido_fast_exp2f(s_reg[j1][0] - m0) : 0.0f;
            const float q01 = (ca1 + 1 < L) ? ido_fast_exp2f(s_reg[j1][1] - m0) : 0.0f;
            const float q10 = (ca1     < L) ? ido_fast_exp2f(s_reg[j1][2] - m1) : 0.0f;
            const float q11 = (ca1 + 1 < L) ? ido_fast_exp2f(s_reg[j1][3] - m1) : 0.0f;
            __nv_bfloat162 h;
            h = __floats2bfloat162_rn(p00, p01); memcpy(&p_reg[kc][0], &h, 4);
            h = __floats2bfloat162_rn(p10, p11); memcpy(&p_reg[kc][1], &h, 4);
            h = __floats2bfloat162_rn(q00, q01); memcpy(&p_reg[kc][2], &h, 4);
            h = __floats2bfloat162_rn(q10, q11); memcpy(&p_reg[kc][3], &h, 4);
            ps0 += (p00 + p01) + (q00 + q01);
            ps1 += (p10 + p11) + (q10 + q11);
        }
        ps0 += __shfl_xor_sync(0xffffffffu, ps0, 1);
        ps0 += __shfl_xor_sync(0xffffffffu, ps0, 2);
        ps1 += __shfl_xor_sync(0xffffffffu, ps1, 1);
        ps1 += __shfl_xor_sync(0xffffffffu, ps1, 2);
        l0 = l0 * a0 + ps0;
        l1 = l1 * a1 + ps1;

        /* Step E: V(kt) is now resident in s_kv. */
        ido_cp_async_wait0();
        __syncthreads();

        /* Step F: PV — O[Br,256] += P[Br,Bc] @ V[Bc,256]; ALL 32 n8 tiles per warp via ONE
         * ldmatrix.x4.trans per pair of n8 tiles (transposed B fragments). */
        #pragma unroll
        for (int kc = 0; kc < 2; ++kc) {          /* two k16-chunks of Bc=32 */
            /* Register-pipelined V prefetch: vb_cur (od2=0) preloaded, then each iteration issues
             * the NEXT V-tile ldmatrix.x4.trans BEFORE its two MMAs so SMEM latency hides behind
             * Tensor Core execution. */
            uint32_t vb_cur[4], vb_nxt[4];
            {
                const int vr = kc * 16 + (lane & 15);
                const int vc8 = (lane >> 4);      /* od2 == 0 */
                ido_ldmatrix_x4_trans(vb_cur, &s_kv[vr][(ido_swz_c8(vr, vc8)) << 3]);
            }
            #pragma unroll
            for (int od2 = 0; od2 < 16; ++od2) {   /* 16 pairs of n8 tiles = 32 n8 tiles */
                if (od2 + 1 < 16) {
                    const int vr = kc * 16 + (lane & 15);
                    const int vc8 = (od2 + 1) * 2 + (lane >> 4);
                    ido_ldmatrix_x4_trans(vb_nxt, &s_kv[vr][(ido_swz_c8(vr, vc8)) << 3]);
                }
                float d0 = o_reg[od2 * 2][0], d1 = o_reg[od2 * 2][1], d2 = o_reg[od2 * 2][2], d3 = o_reg[od2 * 2][3];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                    : "r"(p_reg[kc][0]), "r"(p_reg[kc][1]), "r"(p_reg[kc][2]), "r"(p_reg[kc][3]),
                      "r"(vb_cur[0]), "r"(vb_cur[1]),
                      "f"(d0), "f"(d1), "f"(d2), "f"(d3));
#endif
                o_reg[od2 * 2][0] = d0; o_reg[od2 * 2][1] = d1; o_reg[od2 * 2][2] = d2; o_reg[od2 * 2][3] = d3;
                d0 = o_reg[od2 * 2 + 1][0]; d1 = o_reg[od2 * 2 + 1][1]; d2 = o_reg[od2 * 2 + 1][2]; d3 = o_reg[od2 * 2 + 1][3];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                    : "r"(p_reg[kc][0]), "r"(p_reg[kc][1]), "r"(p_reg[kc][2]), "r"(p_reg[kc][3]),
                      "r"(vb_cur[2]), "r"(vb_cur[3]),
                      "f"(d0), "f"(d1), "f"(d2), "f"(d3));
#endif
                o_reg[od2 * 2 + 1][0] = d0; o_reg[od2 * 2 + 1][1] = d1; o_reg[od2 * 2 + 1][2] = d2; o_reg[od2 * 2 + 1][3] = d3;
                if (od2 + 1 < 16) {
                    #pragma unroll
                    for (int vi = 0; vi < 4; ++vi) vb_cur[vi] = vb_nxt[vi];
                }
            }
        }

        /* Step G: all warps done reading V(kt); prefetch K(kt+1) into s_kv. */
        __syncthreads();
        if (kt + 1 < num_ktiles) {
            for (int i = tid; i < (Bc * kHeadDim) / 8; i += 128) {
                const int r = i >> 5;
                const int c8 = i & 31;
                const int gr = (kt + 1) * Bc + r;
                const int pred = (gr < L);
                const __nv_bfloat16* src = pred ? (qkv + static_cast<int64_t>(gr) * stride_qkv + head * kHeadDim + Hdim + (c8 << 3)) : qkv;
                ido_cp_async_cg_16_pred(&s_kv[r][(ido_swz_c8(r, c8)) << 3], src, pred);
            }
            ido_cp_async_commit();
            ido_cp_async_wait0();
            __syncthreads();
        }
    }
    /* Epilogue: normalize O / l and store ALL 32 n8 tiles as coalesced 4-byte BF16x2 at the
     * head's columns. Only the final global store is row-guarded (single-exit flow above). */
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    #pragma unroll
    for (int od = 0; od < 32; ++od) {
        const int vc = od * 8 + t;   /* accumulator column within each n8 tile is t (+1) */
        const int32_t r0 = q_row0 + g;
        const int32_t r1 = q_row0 + g + 8;
        if (r0 < L) {
            const int64_t off = static_cast<int64_t>(r0) * Hdim + head * kHeadDim + vc;
            __nv_bfloat162 h = __floats2bfloat162_rn(o_reg[od][0] * inv_l0, o_reg[od][1] * inv_l0);
            uint32_t pk; memcpy(&pk, &h, 4);
            *reinterpret_cast<uint32_t*>(out + off) = pk;
        }
        if (r1 < L) {
            const int64_t off = static_cast<int64_t>(r1) * Hdim + head * kHeadDim + vc;
            __nv_bfloat162 h = __floats2bfloat162_rn(o_reg[od][2] * inv_l1, o_reg[od][3] * inv_l1);
            uint32_t pk; memcpy(&pk, &h, 4);
            *reinterpret_cast<uint32_t*>(out + off) = pk;
        }
    }
}

/* Per-device one-time SMEM carveout: request the max shared-memory carveout so sm_120 hosts
 * 2 CTAs/SM of the 48 KiB-static SoL FA2 kernel (96 KiB <= 100 KiB per SM). */
static std::atomic<int> g_ido_fa2_carveout[16];

static void ido_ensure_fa2_sol_carveout() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return;
    int expected = 0;
    if (!g_ido_fa2_carveout[dev].compare_exchange_strong(expected, 1)) return; /* one-time */
    (void)cudaFuncSetAttribute(ido_fa2_d256_sol_kernel,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
}

/* ------------------------------------------------------------------ */
/* Wave FD-W34c — Hybrid SageAttention-2 D=256 kernels.                 */
/* ------------------------------------------------------------------ */

/* (f3a) Smooth-K K-mean accumulation: grid=(H, 16), block=256 (tid = d in 0..255). Each block
 * strides rows r = blockIdx.y; r += 16 accumulating the head's K column sum and stores its OWN
 * deterministic partial into k_part[(h*16 + blockIdx.y)*256 + d] (no atomicAdd — every slot is
 * written exactly once, so no zeroing is needed and the reduction order in the consumer is fixed). */
__global__ static void ido_sage_kmean_accum_kernel(
    const __nv_bfloat16* __restrict__ qkv, float* __restrict__ k_part,
    int32_t L, int32_t H)
{
    const int32_t h = blockIdx.x;
    const int32_t d = threadIdx.x;
    const int32_t Hdim = H * kHeadDim;
    const int32_t stride_qkv = 3 * Hdim;
    float sum = 0.0f;
    for (int32_t r = static_cast<int32_t>(blockIdx.y); r < L; r += 16) {
        sum += __bfloat162float(qkv[static_cast<int64_t>(r) * stride_qkv + Hdim + h * kHeadDim + d]);
    }
    k_part[(static_cast<int64_t>(h) * 16 + blockIdx.y) * kHeadDim + d] = sum / static_cast<float>(L);
}

/* (f3b) Head-contiguous per-block INT8 Smooth-K quantization: grid=((L+63)/64, H), block=256.
 * Each CTA owns rows [blk*64, blk*64+64) of one head: Phase Q computes the block-wide max-abs
 * over all 64x256 Q elements and writes head-contiguous q_i8 + per-block scale_q; Phase K does
 * the same over (K - k_mean). Tail rows r >= L are zero-filled so no garbage ever reaches the
 * QK MMAs. Clamped rounding: qv = clamp(__float2int_rn(v * inv_s), -127, 127). */
__global__ static void ido_sage_quant_qk_kernel(
    const __nv_bfloat16* __restrict__ qkv, const float* __restrict__ k_part,
    int8_t* __restrict__ q_i8, int8_t* __restrict__ k_i8,
    float* __restrict__ q_scale, float* __restrict__ k_scale,
    int32_t L, int32_t H)
{
    const int32_t blk = blockIdx.x;
    const int32_t h   = blockIdx.y;
    const int32_t tid = threadIdx.x;          /* column d in 0..255 */
    const int32_t r0  = blk * 64;
    const int32_t num_blk = (L + 63) / 64;
    const int32_t L_pad = num_blk * 64;
    const int32_t Hdim = H * kHeadDim;
    const int32_t stride_qkv = 3 * Hdim;

    __shared__ float s_km[256];
    __shared__ float red[8];

    /* Deterministic K-mean: fixed-order sum of the 16 per-block partials (bit-exact across
     * repeated launches — no atomicAdd ordering variance). */
    {
        float km = 0.0f;
        for (int32_t i = 0; i < 16; ++i)
            km += k_part[(static_cast<int64_t>(h) * 16 + i) * kHeadDim + tid];
        s_km[tid] = km;
    }
    __syncthreads();

    /* Phase Q: block-wide max-abs over Q[r0..r0+63, h, 0..255] (r < L only). */
    float q_max = 0.0f;
    for (int32_t lr = 0; lr < 64; ++lr) {
        const int32_t r = r0 + lr;
        if (r < L) {
            const float v = __bfloat162float(qkv[static_cast<int64_t>(r) * stride_qkv + h * kHeadDim + tid]);
            q_max = fmaxf(q_max, fabsf(v));
        }
    }
    const float scale_q = fmaxf(ido_block_max_256(q_max, tid, red) / 127.0f, 1e-8f);
    const float inv_q = 1.0f / scale_q;
    if (tid == 0) q_scale[h * num_blk + blk] = scale_q;
    for (int32_t lr = 0; lr < 64; ++lr) {
        const int32_t r = r0 + lr;
        int qv = 0;
        if (r < L) {
            const float v = __bfloat162float(qkv[static_cast<int64_t>(r) * stride_qkv + h * kHeadDim + tid]);
            qv = __float2int_rn(v * inv_q);
            qv = qv > 127 ? 127 : (qv < -127 ? -127 : qv);
        }
        q_i8[static_cast<int64_t>(h) * L_pad * 256 + static_cast<int64_t>(r) * 256 + tid] = static_cast<int8_t>(qv);
    }

    /* Phase K: block-wide max-abs over (K[r0..r0+63, h, d] - k_mean[h*256 + d]). */
    float k_max = 0.0f;
    for (int32_t lr = 0; lr < 64; ++lr) {
        const int32_t r = r0 + lr;
        if (r < L) {
            const float v = __bfloat162float(qkv[static_cast<int64_t>(r) * stride_qkv + Hdim + h * kHeadDim + tid]) - s_km[tid];
            k_max = fmaxf(k_max, fabsf(v));
        }
    }
    const float scale_k = fmaxf(ido_block_max_256(k_max, tid, red) / 127.0f, 1e-8f);
    const float inv_k = 1.0f / scale_k;
    if (tid == 0) k_scale[h * num_blk + blk] = scale_k;
    for (int32_t lr = 0; lr < 64; ++lr) {
        const int32_t r = r0 + lr;
        int qv = 0;
        if (r < L) {
            const float v = __bfloat162float(qkv[static_cast<int64_t>(r) * stride_qkv + Hdim + h * kHeadDim + tid]) - s_km[tid];
            qv = __float2int_rn(v * inv_k);
            qv = qv > 127 ? 127 : (qv < -127 ? -127 : qv);
        }
        k_i8[static_cast<int64_t>(h) * L_pad * 256 + static_cast<int64_t>(r) * 256 + tid] = static_cast<int8_t>(qv);
    }
}

/* (f3c) Hybrid SageAttention-2 D=256 kernel: Br=64 x Bc=64, 4 warps = 128 threads,
 * __launch_bounds__(128, 2), EXACTLY 48 KiB static SMEM (2 CTAs/SM): s_q[64][256] i8 +
 * s_k[64][256] i8 + s_v[32][256] bf16 (V streamed in two 32-row halves). INT8 Smooth-K QK^T
 * via m16n8k32.s8 Tensor Core MMAs; FULL LOSSLESS BF16 PV via m16n8k16.bf16 MMAs. V_half0
 * cp.async overlaps the QK/softmax; K(kt+1) cp.async overlaps PV_half0; wait0 at Step 7 drains
 * BOTH K(kt+1) and V_half1. Arbitrary non-multiple-of-64 L is tail-masked to -1e30f. */
__global__ static void __launch_bounds__(128, 2) ido_fa2_d256_sage_kernel(
    const __nv_bfloat16* __restrict__ qkv, __nv_bfloat16* __restrict__ out,
    const int8_t* __restrict__ q_i8, const int8_t* __restrict__ k_i8,
    const float* __restrict__ q_scale, const float* __restrict__ k_scale,
    int32_t L, int32_t H)
{
    constexpr int32_t Br = 64;   /* query rows per CTA (4 warps x 16 distinct rows) */
    constexpr int32_t Bc = 64;   /* key/value rows per tile */
    const int32_t head  = blockIdx.y;
    const int32_t tid   = threadIdx.x;
    const int32_t warp  = tid >> 5;      /* 0..3 */
    const int32_t lane  = tid & 31;
    const int32_t g     = lane >> 2;        /* 0..7 */
    const int32_t t     = (lane & 3) << 1;  /* 0,2,4,6 */

    const int32_t Hdim = H * kHeadDim;
    const int32_t stride_qkv = 3 * Hdim;
    const int32_t q_row0 = blockIdx.x * Br + warp * 16;
    const int32_t num_ktiles = (L + Bc - 1) / Bc;
    const int64_t L_pad = static_cast<int64_t>(num_ktiles) * 64;

    __shared__ __align__(16) int8_t s_q[Br][kHeadDim];        /* 16 KiB XOR-swizzled c16 */
    __shared__ __align__(16) int8_t s_k[Bc][kHeadDim];        /* 16 KiB XOR-swizzled c16 */
    __shared__ __align__(16) __nv_bfloat16 s_v[32][kHeadDim]; /* 16 KiB XOR-swizzled c8 */

    /* Stage Q[64,256] i8 and K(0)[64,256] i8 via cp.async.cg.L2::128B (pred==0 zero-fills dst). */
    for (int i = tid; i < (Br * kHeadDim) / 16; i += 128) {
        const int r = i >> 4;
        const int c16 = i & 15;
        const int gr = blockIdx.x * Br + r;
        const int pred = (gr < L);
        const int8_t* src = pred ? (q_i8 + static_cast<int64_t>(head) * L_pad * 256 + static_cast<int64_t>(gr) * 256 + (c16 << 4)) : q_i8;
        ido_cp_async_cg_16_pred(&s_q[r][(ido_swz_c16(r, c16)) << 4], src, pred);
    }
    for (int i = tid; i < (Bc * kHeadDim) / 16; i += 128) {
        const int r = i >> 4;
        const int c16 = i & 15;
        const int pred = (r < L);             /* kt == 0 -> gr == r */
        const int8_t* src = pred ? (k_i8 + static_cast<int64_t>(head) * L_pad * 256 + static_cast<int64_t>(r) * 256 + (c16 << 4)) : k_i8;
        ido_cp_async_cg_16_pred(&s_k[r][(ido_swz_c16(r, c16)) << 4], src, pred);
    }
    ido_cp_async_commit();
    ido_cp_async_wait0();
    __syncthreads();

    const float sq = q_scale[head * num_ktiles + blockIdx.x];

    /* O accumulator [16, 256] per warp: ALL 32 n8 tiles x 4 floats live in registers. */
    float o_reg[32][4];
    #pragma unroll
    for (int od = 0; od < 32; ++od) { o_reg[od][0] = 0.f; o_reg[od][1] = 0.f; o_reg[od][2] = 0.f; o_reg[od][3] = 0.f; }
    float m0 = -1e30f, m1 = -1e30f;   /* online softmax max, split per mma row group (g / g+8) */
    float l0 = 0.0f, l1 = 0.0f;       /* online softmax sum */

    for (int32_t kt = 0; kt < num_ktiles; ++kt) {
        const int32_t k_row0 = kt * Bc;

        /* Step 1: OVERLAP V_half0 — issue cp.async for V rows k_row0+0..31 from qkv into s_v. */
        for (int i = tid; i < (32 * kHeadDim) / 8; i += 128) {
            const int r = i >> 5;
            const int c8 = i & 31;
            const int gr = k_row0 + r;
            const int pred = (gr < L);
            const __nv_bfloat16* src = pred ? (qkv + static_cast<int64_t>(gr) * stride_qkv + head * kHeadDim + 2 * Hdim + (c8 << 3)) : qkv;
            ido_cp_async_cg_16_pred(&s_v[r][(ido_swz_c8(r, c8)) << 3], src, pred);
        }
        ido_cp_async_commit();

        /* Step 2: INT8 QK^T — 64 m16n8k32.s8 MMAs (8 n8-tiles over all 64 K cols). */
        int32_t s_i32[8][4];
        #pragma unroll
        for (int j = 0; j < 8; ++j) { s_i32[j][0] = 0; s_i32[j][1] = 0; s_i32[j][2] = 0; s_i32[j][3] = 0; }
        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) {   /* 8 k32-chunks over D=256 */
            uint32_t qa[4];                /* Q[16,32] A fragment via ONE ldmatrix.x4 */
            {
                const int mr = lane & 15;
                const int mc16 = kd * 2 + (lane >> 4);
                const int qr = warp * 16 + mr;
                ido_ldmatrix_x4(qa, &s_q[qr][(ido_swz_c16(qr, mc16)) << 4]);
            }
            #pragma unroll
            for (int jb = 0; jb < 4; ++jb) {   /* 4 pairs = 8 n8-tiles of K rows */
                uint32_t kb[4];               /* K[16,32] B fragments via ONE ldmatrix.x4 */
                {
                    const int kr = jb * 16 + (lane & 7) + ((lane & 16) ? 8 : 0);
                    const int kc16 = kd * 2 + ((lane >> 3) & 1);
                    ido_ldmatrix_x4(kb, &s_k[kr][(ido_swz_c16(kr, kc16)) << 4]);
                }
                int32_t d0 = s_i32[jb * 2][0], d1 = s_i32[jb * 2][1], d2 = s_i32[jb * 2][2], d3 = s_i32[jb * 2][3];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                    : "r"(qa[0]), "r"(qa[1]), "r"(qa[2]), "r"(qa[3]),
                      "r"(kb[0]), "r"(kb[1]),
                      "r"(d0), "r"(d1), "r"(d2), "r"(d3));
#endif
                s_i32[jb * 2][0] = d0; s_i32[jb * 2][1] = d1; s_i32[jb * 2][2] = d2; s_i32[jb * 2][3] = d3;
                d0 = s_i32[jb * 2 + 1][0]; d1 = s_i32[jb * 2 + 1][1]; d2 = s_i32[jb * 2 + 1][2]; d3 = s_i32[jb * 2 + 1][3];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                    : "r"(qa[0]), "r"(qa[1]), "r"(qa[2]), "r"(qa[3]),
                      "r"(kb[2]), "r"(kb[3]),
                      "r"(d0), "r"(d1), "r"(d2), "r"(d3));
#endif
                s_i32[jb * 2 + 1][0] = d0; s_i32[jb * 2 + 1][1] = d1; s_i32[jb * 2 + 1][2] = d2; s_i32[jb * 2 + 1][3] = d3;
            }
        }

        /* Step 3: in-register online softmax + FA3 lazy o_reg rescale + pack p_reg[4][4]. */
        const float qk_scale = sq * k_scale[head * num_ktiles + kt] * (0.0625f * 1.4426950408889634f);
        float s_f[8][4];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int32_t col_a = k_row0 + j * 8 + t;   /* key col for elements [0]/[2] */
            const int32_t col_b = col_a + 1;             /* key col for elements [1]/[3] */
            float v0 = static_cast<float>(s_i32[j][0]) * qk_scale;
            float v1 = static_cast<float>(s_i32[j][1]) * qk_scale;
            float v2 = static_cast<float>(s_i32[j][2]) * qk_scale;
            float v3 = static_cast<float>(s_i32[j][3]) * qk_scale;
            if (col_a >= L) { v0 = -1e30f; v2 = -1e30f; }
            if (col_b >= L) { v1 = -1e30f; v3 = -1e30f; }
            s_f[j][0] = v0; s_f[j][1] = v1; s_f[j][2] = v2; s_f[j][3] = v3;
        }
        float rm0 = -1e30f, rm1 = -1e30f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            rm0 = fmaxf(rm0, fmaxf(s_f[j][0], s_f[j][1]));
            rm1 = fmaxf(rm1, fmaxf(s_f[j][2], s_f[j][3]));
        }
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
        const float m0_new = fmaxf(m0, rm0);
        const float m1_new = fmaxf(m1, rm1);
        /* FA3 lazy o_reg rescale: skip the 128-FMUL rescale whenever NO lane in the warp updated
         * its running max — a0/a1 then stay exactly 1.0f so l0/l1 remain 100% bit-exact. */
        const bool any_inc = __any_sync(0xffffffffu, (m0_new > m0) || (m1_new > m1));
        float a0, a1;
        if (kt == 0)      { a0 = 0.0f; a1 = 0.0f; }
        else if (any_inc) { a0 = ido_fast_exp2f(m0 - m0_new); a1 = ido_fast_exp2f(m1 - m1_new); }
        else              { a0 = 1.0f; a1 = 1.0f; }
        m0 = m0_new; m1 = m1_new;
        if (kt > 0 && any_inc) {   /* rescale the running O accumulator by the softmax correction */
            #pragma unroll
            for (int od = 0; od < 32; ++od) {
                o_reg[od][0] *= a0; o_reg[od][1] *= a0;
                o_reg[od][2] *= a1; o_reg[od][3] *= a1;
            }
        }
        /* P = exp2f(s - m) ONLY for in-bounds cols; rows g use m0 (elements [0]/[1]), rows g+8
         * use m1 (elements [2]/[3]). kc=0..3 cover the four k16 chunks of Bc=64. */
        uint32_t p_reg[4][4];
        float ps0 = 0.0f, ps1 = 0.0f;
        #pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
            const int j0 = kc * 2, j1 = kc * 2 + 1;
            const int32_t ca0 = k_row0 + j0 * 8 + t;   /* == kc*16 + t */
            const int32_t ca1 = k_row0 + j1 * 8 + t;   /* == kc*16 + 8 + t */
            const float p00 = (ca0     < L) ? ido_fast_exp2f(s_f[j0][0] - m0) : 0.0f;
            const float p01 = (ca0 + 1 < L) ? ido_fast_exp2f(s_f[j0][1] - m0) : 0.0f;
            const float p10 = (ca0     < L) ? ido_fast_exp2f(s_f[j0][2] - m1) : 0.0f;
            const float p11 = (ca0 + 1 < L) ? ido_fast_exp2f(s_f[j0][3] - m1) : 0.0f;
            const float q00 = (ca1     < L) ? ido_fast_exp2f(s_f[j1][0] - m0) : 0.0f;
            const float q01 = (ca1 + 1 < L) ? ido_fast_exp2f(s_f[j1][1] - m0) : 0.0f;
            const float q10 = (ca1     < L) ? ido_fast_exp2f(s_f[j1][2] - m1) : 0.0f;
            const float q11 = (ca1 + 1 < L) ? ido_fast_exp2f(s_f[j1][3] - m1) : 0.0f;
            __nv_bfloat162 h;
            h = __floats2bfloat162_rn(p00, p01); memcpy(&p_reg[kc][0], &h, 4);
            h = __floats2bfloat162_rn(p10, p11); memcpy(&p_reg[kc][1], &h, 4);
            h = __floats2bfloat162_rn(q00, q01); memcpy(&p_reg[kc][2], &h, 4);
            h = __floats2bfloat162_rn(q10, q11); memcpy(&p_reg[kc][3], &h, 4);
            ps0 += (p00 + p01) + (q00 + q01);
            ps1 += (p10 + p11) + (q10 + q11);
        }
        ps0 += __shfl_xor_sync(0xffffffffu, ps0, 1);
        ps0 += __shfl_xor_sync(0xffffffffu, ps0, 2);
        ps1 += __shfl_xor_sync(0xffffffffu, ps1, 1);
        ps1 += __shfl_xor_sync(0xffffffffu, ps1, 2);
        l0 = l0 * a0 + ps0;
        l1 = l1 * a1 + ps1;

        /* Step 4: V_half0 is now resident in s_v AND all warps are done reading s_k. */
        ido_cp_async_wait0();
        __syncthreads();

        /* Step 5: OVERLAP K(kt+1) — runs 100% in parallel with PV_half0 below. */
        if (kt + 1 < num_ktiles) {
            for (int i = tid; i < (Bc * kHeadDim) / 16; i += 128) {
                const int r = i >> 4;
                const int c16 = i & 15;
                const int gr = (kt + 1) * Bc + r;
                const int pred = (gr < L);
                const int8_t* src = pred ? (k_i8 + static_cast<int64_t>(head) * L_pad * 256 + static_cast<int64_t>(gr) * 256 + (c16 << 4)) : k_i8;
                ido_cp_async_cg_16_pred(&s_k[r][(ido_swz_c16(r, c16)) << 4], src, pred);
            }
            ido_cp_async_commit();
        }

        /* Step 6: PV_half0 — FULL LOSSLESS BF16. O[Br,256] += P[Br,32] @ V_half0[32,256];
         * ALL 32 n8 tiles per warp via ONE ldmatrix.x4.trans per pair of n8 tiles with
         * vb_cur/vb_nxt register prefetch (proven 0-spill pattern from the SoL kernel). */
        #pragma unroll
        for (int kc = 0; kc < 2; ++kc) {
            uint32_t vb_cur[4], vb_nxt[4];
            {
                const int vr = kc * 16 + (lane & 15);
                const int vc8 = (lane >> 4);      /* od2 == 0 */
                ido_ldmatrix_x4_trans(vb_cur, &s_v[vr][(ido_swz_c8(vr, vc8)) << 3]);
            }
            #pragma unroll
            for (int od2 = 0; od2 < 16; ++od2) {   /* 16 pairs of n8 tiles = 32 n8 tiles */
                if (od2 + 1 < 16) {
                    const int vr = kc * 16 + (lane & 15);
                    const int vc8 = (od2 + 1) * 2 + (lane >> 4);
                    ido_ldmatrix_x4_trans(vb_nxt, &s_v[vr][(ido_swz_c8(vr, vc8)) << 3]);
                }
                float d0 = o_reg[od2 * 2][0], d1 = o_reg[od2 * 2][1], d2 = o_reg[od2 * 2][2], d3 = o_reg[od2 * 2][3];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                    : "r"(p_reg[kc][0]), "r"(p_reg[kc][1]), "r"(p_reg[kc][2]), "r"(p_reg[kc][3]),
                      "r"(vb_cur[0]), "r"(vb_cur[1]),
                      "f"(d0), "f"(d1), "f"(d2), "f"(d3));
#endif
                o_reg[od2 * 2][0] = d0; o_reg[od2 * 2][1] = d1; o_reg[od2 * 2][2] = d2; o_reg[od2 * 2][3] = d3;
                d0 = o_reg[od2 * 2 + 1][0]; d1 = o_reg[od2 * 2 + 1][1]; d2 = o_reg[od2 * 2 + 1][2]; d3 = o_reg[od2 * 2 + 1][3];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                    : "r"(p_reg[kc][0]), "r"(p_reg[kc][1]), "r"(p_reg[kc][2]), "r"(p_reg[kc][3]),
                      "r"(vb_cur[2]), "r"(vb_cur[3]),
                      "f"(d0), "f"(d1), "f"(d2), "f"(d3));
#endif
                o_reg[od2 * 2 + 1][0] = d0; o_reg[od2 * 2 + 1][1] = d1; o_reg[od2 * 2 + 1][2] = d2; o_reg[od2 * 2 + 1][3] = d3;
                if (od2 + 1 < 16) {
                    #pragma unroll
                    for (int vi = 0; vi < 4; ++vi) vb_cur[vi] = vb_nxt[vi];
                }
            }
        }

        /* Step 7: all warps done reading V_half0; prefetch V_half1 (rows k_row0+32..63).
         * wait0 below drains BOTH the K(kt+1) group and the V_half1 group. */
        __syncthreads();
        for (int i = tid; i < (32 * kHeadDim) / 8; i += 128) {
            const int r = i >> 5;
            const int c8 = i & 31;
            const int gr = k_row0 + 32 + r;
            const int pred = (gr < L);
            const __nv_bfloat16* src = pred ? (qkv + static_cast<int64_t>(gr) * stride_qkv + head * kHeadDim + 2 * Hdim + (c8 << 3)) : qkv;
            ido_cp_async_cg_16_pred(&s_v[r][(ido_swz_c8(r, c8)) << 3], src, pred);
        }
        ido_cp_async_commit();
        ido_cp_async_wait0();
        __syncthreads();

        /* Step 8: PV_half1 — FULL LOSSLESS BF16 (p_reg[2 + kc]). */
        #pragma unroll
        for (int kc = 0; kc < 2; ++kc) {
            uint32_t vb_cur[4], vb_nxt[4];
            {
                const int vr = kc * 16 + (lane & 15);
                const int vc8 = (lane >> 4);      /* od2 == 0 */
                ido_ldmatrix_x4_trans(vb_cur, &s_v[vr][(ido_swz_c8(vr, vc8)) << 3]);
            }
            #pragma unroll
            for (int od2 = 0; od2 < 16; ++od2) {   /* 16 pairs of n8 tiles = 32 n8 tiles */
                if (od2 + 1 < 16) {
                    const int vr = kc * 16 + (lane & 15);
                    const int vc8 = (od2 + 1) * 2 + (lane >> 4);
                    ido_ldmatrix_x4_trans(vb_nxt, &s_v[vr][(ido_swz_c8(vr, vc8)) << 3]);
                }
                float d0 = o_reg[od2 * 2][0], d1 = o_reg[od2 * 2][1], d2 = o_reg[od2 * 2][2], d3 = o_reg[od2 * 2][3];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                    : "r"(p_reg[2 + kc][0]), "r"(p_reg[2 + kc][1]), "r"(p_reg[2 + kc][2]), "r"(p_reg[2 + kc][3]),
                      "r"(vb_cur[0]), "r"(vb_cur[1]),
                      "f"(d0), "f"(d1), "f"(d2), "f"(d3));
#endif
                o_reg[od2 * 2][0] = d0; o_reg[od2 * 2][1] = d1; o_reg[od2 * 2][2] = d2; o_reg[od2 * 2][3] = d3;
                d0 = o_reg[od2 * 2 + 1][0]; d1 = o_reg[od2 * 2 + 1][1]; d2 = o_reg[od2 * 2 + 1][2]; d3 = o_reg[od2 * 2 + 1][3];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                    : "r"(p_reg[2 + kc][0]), "r"(p_reg[2 + kc][1]), "r"(p_reg[2 + kc][2]), "r"(p_reg[2 + kc][3]),
                      "r"(vb_cur[2]), "r"(vb_cur[3]),
                      "f"(d0), "f"(d1), "f"(d2), "f"(d3));
#endif
                o_reg[od2 * 2 + 1][0] = d0; o_reg[od2 * 2 + 1][1] = d1; o_reg[od2 * 2 + 1][2] = d2; o_reg[od2 * 2 + 1][3] = d3;
                if (od2 + 1 < 16) {
                    #pragma unroll
                    for (int vi = 0; vi < 4; ++vi) vb_cur[vi] = vb_nxt[vi];
                }
            }
        }

        /* Step 9: all warps done reading V_half1 before the next tile writes V_half0. */
        __syncthreads();
    }
    /* Epilogue: normalize O / l and store ALL 32 n8 tiles as coalesced 4-byte BF16x2 at the
     * head's columns. Only the final global store is row-guarded (single-exit flow above). */
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    #pragma unroll
    for (int od = 0; od < 32; ++od) {
        const int vc = od * 8 + t;   /* accumulator column within each n8 tile is t (+1) */
        const int32_t r0 = q_row0 + g;
        const int32_t r1 = q_row0 + g + 8;
        if (r0 < L) {
            const int64_t off = static_cast<int64_t>(r0) * Hdim + head * kHeadDim + vc;
            __nv_bfloat162 h = __floats2bfloat162_rn(o_reg[od][0] * inv_l0, o_reg[od][1] * inv_l0);
            uint32_t pk; memcpy(&pk, &h, 4);
            *reinterpret_cast<uint32_t*>(out + off) = pk;
        }
        if (r1 < L) {
            const int64_t off = static_cast<int64_t>(r1) * Hdim + head * kHeadDim + vc;
            __nv_bfloat162 h = __floats2bfloat162_rn(o_reg[od][2] * inv_l1, o_reg[od][3] * inv_l1);
            uint32_t pk; memcpy(&pk, &h, 4);
            *reinterpret_cast<uint32_t*>(out + off) = pk;
        }
    }
}

/* Per-device one-time SMEM carveout for the Sage kernel: request the max shared-memory carveout
 * so sm_120 hosts 2 CTAs/SM of the 48 KiB-static Hybrid Sage kernel (96 KiB <= 100 KiB per SM). */
static std::atomic<int> g_ido_fa2_sage_carveout[16];

static void ido_ensure_fa2_sage_carveout() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return;
    int expected = 0;
    if (!g_ido_fa2_sage_carveout[dev].compare_exchange_strong(expected, 1)) return; /* one-time */
    (void)cudaFuncSetAttribute(ido_fa2_d256_sage_kernel,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
}

/* (g) Scalar FP32 reference attention kernel (FDIT_IDEO46_ATTN_REF=1 parity escape hatch). */
__global__ static void ido_fa2_ref_kernel(
    const __nv_bfloat16* __restrict__ qkv, __nv_bfloat16* __restrict__ out,
    int32_t L, int32_t H)
{
    const int32_t row = blockIdx.x;
    const int32_t head = blockIdx.y;
    if (row >= L) return;
    const int32_t Hdim = H * kHeadDim;
    const int64_t base = static_cast<int64_t>(row) * (3 * Hdim) + head * kHeadDim;
    const float scale = 0.0625f;

    /* Pass 1: scores + running max/sum (scores recomputed in pass 2; no host containers in device code). */
    float m_run = -1e30f, l_run = 0.0f;
    for (int32_t j = 0; j < L; ++j) {
        const int64_t kj = static_cast<int64_t>(j) * (3 * Hdim) + head * kHeadDim;
        float s = 0.0f;
        for (int32_t d = 0; d < kHeadDim; ++d) s += __bfloat162float(qkv[base + d]) * __bfloat162float(qkv[kj + Hdim + d]);
        s *= scale;
        const float m_new = fmaxf(m_run, s);
        l_run = l_run * expf(m_run - m_new) + expf(s - m_new);
        m_run = m_new;
    }
    /* Pass 2: weighted V accumulation, one thread per output dim chunk via stride. */
    for (int32_t d = threadIdx.x; d < kHeadDim; d += blockDim.x) {
        float acc = 0.0f;
        for (int32_t j = 0; j < L; ++j) {
            const int64_t kj = static_cast<int64_t>(j) * (3 * Hdim) + head * kHeadDim;
            float s = 0.0f;
            for (int32_t dd = 0; dd < kHeadDim; ++dd) s += __bfloat162float(qkv[base + dd]) * __bfloat162float(qkv[kj + Hdim + dd]);
            s *= scale;
            acc += expf(s - m_run) * __bfloat162float(qkv[kj + 2 * Hdim + d]);
        }
        out[static_cast<int64_t>(row) * Hdim + head * kHeadDim + d] = __float2bfloat16_rn(acc / l_run);
    }
}

/* (h) Fused indicator add: h[row] += embed_image_indicator[idx[row]] + reference_latent_indicator[idx2[row]]. */
__global__ static void ido_indicator_add_kernel(
    uint4* __restrict__ h, const uint4* __restrict__ emb_img, const uint4* __restrict__ ref_ind,
    const int32_t* __restrict__ img_idx, const int32_t* __restrict__ ref_idx,
    int32_t L, int32_t D8)
{
    const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D8) return;
    const int32_t row = blockIdx.y;
    if (row >= L) return;
    const size_t o = static_cast<size_t>(row) * D8 + c;
    float hv[8], a[8], b[8];
    ido_u4_to_f8(h[o], hv);
    const int32_t ii = (img_idx != nullptr) ? img_idx[row] : 0;
    const int32_t ri = (ref_idx != nullptr) ? ref_idx[row] : 0;
    ido_u4_to_f8(emb_img[static_cast<size_t>(ii) * D8 + c], a);
    ido_u4_to_f8(ref_ind[static_cast<size_t>(ri) * D8 + c], b);
    for (int32_t j = 0; j < 8; ++j) hv[j] += a[j] + b[j];
    h[o] = ido_f8_to_u4(hv);
}

/* (i) Build packed sequence rows: image tokens -> input_proj(z)*mask + indicators handled later;
 * here: seq[row] = z_bf16[row] for image rows (already projected+biased by GEMM path). */

/* (j) Fused per-block mod unpack is unnecessary: adaln_modulation GEMM writes [L? no, 1, 18432]
 * directly; mod pointers offset into it. */

/* (k) Final velocity: BF16 [num_img, 128] -> F32 [num_img, 128]. */
__global__ static void ido_bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ in, float* __restrict__ out, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = __bfloat162float(in[i]);
}

/* (l) Euler step: z += v * delta (F32 [n]). */
__global__ static void ido_euler_step_kernel(float* __restrict__ z, const float* __restrict__ v, float delta, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    z[i] += v[i] * delta;
}

/* (l2) Damped 2nd-order Adams-Bashforth / Multistep step: z += c_cur * v_cur + c_prev * v_prev (F32 [n]). */
__global__ static void ido_ab2_step_kernel(
    float* __restrict__ z,
    const float* __restrict__ v_cur,
    const float* __restrict__ v_prev,
    float c_cur,
    float c_prev,
    int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    z[i] += c_cur * v_cur[i] + c_prev * v_prev[i];
}

/* ------------------------------------------------------------------ */
/* Engine struct + loader helpers. */
/* ------------------------------------------------------------------ */

namespace {

struct IdoLinear {
    void*    dev_w    = nullptr;  /* BF16 [N,K] | INT8 [N,K] row-major */
    void*    dev_bias = nullptr;  /* BF16 [N] or NULL */
    void*    dev_scale = nullptr; /* INT8: F32 [N] row scales */
    int32_t  convrot  = 0;
    int32_t  N = 0, K = 0;
    int32_t  fmt = 0;             /* 0 BF16, 1 INT8 ConvRot */
};

struct IdoBlock {
    IdoLinear qkv;   /* [13824, 4608] */
    IdoLinear o;     /* [4608, 4608] */
    IdoLinear w13;   /* [24576, 4608] load-time concat of w1|w3 */
    IdoLinear w2;    /* [4608, 12288] */
    IdoLinear ada;   /* [18432, 512] + bias */
    IdoLinear norm_q, norm_k;      /* [256] each */
    IdoLinear n1, n2, f1, f2;      /* [4608] each */
};

} /* end anonymous namespace — structs only; kernels above are at global scope */

/* Global-scope definition matching the header's `typedef struct fdit_ideogram46 fdit_ideogram46_t`. */
struct fdit_ideogram46 {
    fdit::MappedFile          mmap_file;
    uint64_t                  data_base_off = 0;
    std::unordered_map<std::string, fdit::StTensorInfo> st_map;

    int32_t steps = 12;
    double  mu = 1.25, std_dev = 2.25, alpha = 0.25;

    IdoLinear input_proj;   /* [4608, 128] + bias */
    IdoLinear ref_proj;     /* [4608, 512] + bias */
    IdoLinear llm_norm;     /* [53248] RMSNorm weight */
    IdoLinear llm_proj;     /* [4608, 53248] + bias (host-mmap resident only!) */
    std::vector<__nv_bfloat16> llm_proj_host; /* transient host copy for set_conditioning uploads */
    size_t llm_w_cap = 0;
    IdoLinear t_mlp_in;     /* [4608, 4608] + bias */
    IdoLinear t_mlp_out;    /* [4608, 4608] + bias */
    IdoLinear ada_proj;     /* [512, 4608] + bias */
    IdoLinear emb_img;      /* [2, 4608] embedding rows */
    IdoLinear ref_ind;      /* [2, 4608] embedding rows */
    IdoLinear final_ada;    /* [4608, 512] + bias */
    IdoLinear final_lin;    /* [128, 4608] + bias */
    std::vector<IdoBlock> blocks;

    /* Reference grid layout recorded at set_conditioning time: per-reference (gh_i, gw_i) grids
     * (supporting heterogeneous aspect ratios / resolutions per official Ideogram4_6Pipeline)
     * with per-ref shifted t/h/w base offsets so the min position == num_txt. */
    int32_t num_ref_images = 0;
    std::vector<int32_t> ref_grid_hs;
    std::vector<int32_t> ref_grid_ws;
    std::vector<int32_t> ref_grid_offs;

    /* d_pos / d_idx geometry cache across Euler steps: rebuilt/uploaded ONLY when geometry or
     * conditioning changes (set_conditioning invalidates by resetting cached_grid_h to -1). */
    int32_t cached_grid_h = -1, cached_grid_w = -1;
    int32_t cached_cond_len = -1, cached_num_txt = -1, cached_ref_count = -1;
    size_t cached_pos_cap = 0, cached_idx_cap = 0;

    cublasLtHandle_t lt = nullptr;
    void* lt_ws = nullptr;

    /* Conditioning cache [num_txt + num_ref, 4608] BF16 (resident across all Euler steps). */
    void* d_cond = nullptr; size_t cond_cap = 0;
    int32_t num_txt = 0, num_ref = 0, cond_len = 0;

    /* Activation scratch. */
    void* d_seq = nullptr; size_t seq_cap = 0;      /* [L, 4608] BF16 */
    void* d_tmp = nullptr; size_t tmp_cap = 0;      /* [L, 4608] BF16 */
    void* d_qkv = nullptr; size_t qkv_cap = 0;     /* [L, 13824] BF16; ALIASED as chunked FFN gate|up [mchunk, 24576] after attention */
    void* d_attn = nullptr; size_t attn_cap = 0;   /* [L, 4608] BF16 */
    void* d_pos = nullptr; size_t pos_cap = 0;     /* [L, 3] F32 */
    float* d_inv_freq = nullptr;                   /* [128] F32 MRoPE inv_freq = 1/pow(theta, 2k/256) */
    void* d_idx = nullptr; size_t idx_cap = 0;     /* [L] i32 img idx + [L] i32 ref idx (packed) */
    void* d_mod = nullptr; size_t mod_cap = 0;     /* [18432] BF16 per-block mod (reused) */
    void* d_adaln_in = nullptr; size_t adaln_cap = 0; /* [512] BF16 */
    void* d_temb = nullptr; size_t temb_cap = 0;   /* [4608] BF16 sinusoidal */
    void* d_xq_i8 = nullptr; size_t xq_cap = 0;    /* [M_chunk, K] INT8 */
    void* d_xsc = nullptr; size_t xsc_cap = 0;     /* [M_chunk] F32 */
    void* d_i32_acc = nullptr; size_t i32_cap = 0;/* [M_chunk, N] INT32 */
    void* d_zimg = nullptr; size_t zimg_cap = 0;   /* [num_img, 128] F32 latent */
    void* d_vout = nullptr; size_t vout_cap = 0;   /* [num_img, 128] F32 velocity */
    void* d_vprev = nullptr; size_t vprev_cap = 0; /* [num_img, 128] F32 prev velocity (AB2) */
    void* d_fin = nullptr; size_t fin_cap = 0;     /* [num_img, 4608] BF16 final-layer scratch */
    void* d_finb = nullptr; size_t finb_cap = 0;   /* [num_img, 128] BF16 final linear out */
    void* d_sage_qk = nullptr; size_t sage_qk_cap = 0;   /* [2][H][L_pad][256] INT8 Smooth-K Q/K */
    void* d_sage_meta = nullptr; size_t sage_meta_cap = 0; /* F32 k_mean[H*256] + per-block q/k scales */

    double load_ms = 0.0, fwd_ms = 0.0, sample_ms = 0.0, cond_ms = 0.0;
    int32_t is_loaded = 0;
    int32_t int8_linears = 0, bf16_linears = 0, quantized = 0;
};

namespace {

int32_t ido_ensure(void** p, size_t* cap, size_t need) {
    if (*cap >= need && *p != nullptr) return FDIT_IDO46_OK;
    if (*p != nullptr) cudaFree(*p);
    *p = nullptr;
    if (cudaMalloc(p, need) != cudaSuccess) return FDIT_IDO46_ERR_OOM;
    *cap = need;
    return FDIT_IDO46_OK;
}

int32_t ido_alloc_copy(void** p, const void* src, size_t bytes) {
    if (*p == nullptr) { if (cudaMalloc(p, bytes) != cudaSuccess) return FDIT_IDO46_ERR_CUDA; }
    if (cudaMemcpy(*p, src, bytes, cudaMemcpyHostToDevice) != cudaSuccess) return FDIT_IDO46_ERR_CUDA;
    return FDIT_IDO46_OK;
}

#ifdef __linux__
static void ido_madvise_dontneed_range(const void* mmap_base, uint64_t lo, uint64_t hi) {
    if (mmap_base == nullptr || hi <= lo) return;
    const uint8_t* base_u8 = static_cast<const uint8_t*>(mmap_base);
    const uintptr_t page_mask = ~static_cast<uintptr_t>(sysconf(_SC_PAGESIZE) - 1);
    const uintptr_t start = reinterpret_cast<uintptr_t>(base_u8 + lo) & page_mask;
    const uintptr_t end_raw = reinterpret_cast<uintptr_t>(base_u8 + hi);
    const uintptr_t end = (end_raw & page_mask) ? (end_raw + (sysconf(_SC_PAGESIZE) - 1)) & page_mask : end_raw;
    if (end > start) {
        (void)::madvise(reinterpret_cast<void*>(start), static_cast<size_t>(end - start), MADV_DONTNEED);
    }
}
#endif

/* Chunked INT8 ConvRot GEMM: out[M,N] = convrot_quant(x[M,K]) @ w[N,K]^T with scale epilogue.
 * M chunked at kMChunk so scratch_i32 stays <= 200 MB even at 4K resolution. */
int32_t ido_int8_gemm_chunked(fdit_ideogram46* e, const void* x_bf16, const IdoLinear& w, void* out,
                              int32_t M, cudaStream_t s) {
    if (w.dev_w == nullptr || w.N <= 0 || w.K <= 0) return FDIT_IDO46_ERR_FORMAT;
    const int32_t mchunk = ido_mchunk();
    for (int32_t m0 = 0; m0 < M; ) {
        const int32_t mc = ido_next_chunk(M - m0, mchunk);
        const __nv_bfloat16* xp = static_cast<const __nv_bfloat16*>(x_bf16) + static_cast<size_t>(m0) * w.K;
        __nv_bfloat16* op = static_cast<__nv_bfloat16*>(out) + static_cast<size_t>(m0) * w.N;
        if (ido_ensure(&e->d_xq_i8, &e->xq_cap, static_cast<size_t>(mc) * w.K) != FDIT_IDO46_OK) return FDIT_IDO46_ERR_OOM;
        if (ido_ensure(&e->d_xsc, &e->xsc_cap, static_cast<size_t>(mc) * sizeof(float)) != FDIT_IDO46_OK) return FDIT_IDO46_ERR_OOM;
        if (fdit_convrot_quant_i8_bf16(xp, static_cast<int8_t*>(e->d_xq_i8), static_cast<float*>(e->d_xsc),
                                       mc, w.K, s) != cudaSuccess) return FDIT_IDO46_ERR_CUDA;
        int32_t* acc = nullptr;
        const bool fused = (mc >= 256) && ((w.N & 127) == 0) && ((w.K & 63) == 0);
        if (!fused) {
            if (ido_ensure(&e->d_i32_acc, &e->i32_cap,
                          static_cast<size_t>(mc) * static_cast<size_t>(w.N) * sizeof(int32_t)) != FDIT_IDO46_OK)
                return FDIT_IDO46_ERR_OOM;
            acc = static_cast<int32_t*>(e->d_i32_acc);
        }
        if (fdit_int8_gemm_bf16(e->lt, static_cast<const int8_t*>(e->d_xq_i8),
                                static_cast<const int8_t*>(w.dev_w), static_cast<const float*>(e->d_xsc),
                                static_cast<const float*>(w.dev_scale), nullptr, op, acc,
                                e->lt_ws, kLtWsBytes, mc, w.N, w.K, s) != cudaSuccess)
            return FDIT_IDO46_ERR_CUDA;
        m0 += mc;
    }
    return FDIT_IDO46_OK;
}

int32_t ido_bf16_gemm(fdit_ideogram46* e, const void* x, const IdoLinear& w, void* out, int32_t M, cudaStream_t s) {
    if (w.fmt == 1 && w.convrot && w.dev_scale != nullptr) {
        return ido_int8_gemm_chunked(e, x, w, out, M, s);
    }
    if (fdit_bf16_gemm_bf16(e->lt, x, static_cast<const void*>(w.dev_w), out, e->lt_ws, kLtWsBytes,
                            M, w.N, w.K, s) != cudaSuccess) return FDIT_IDO46_ERR_CUDA;
    return FDIT_IDO46_OK;
}

} /* end anonymous namespace (host GEMM helpers above) */

/* Bias add kernel at global scope (NVCC rule: static __global__ outside anon ns). */
__global__ static void ido_bias_add_kernel(uint4* __restrict__ out, const uint4* __restrict__ bias,
                                           int32_t M, int32_t N8) {
    const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= N8) return;
    const int32_t row = blockIdx.y;
    if (row >= M) return;
    const size_t o = static_cast<size_t>(row) * N8 + c;
    float ov[8], bv[8];
    ido_u4_to_f8(out[o], ov);
    ido_u4_to_f8(bias[c], bv);
    for (int32_t j = 0; j < 8; ++j) ov[j] += bv[j];
    out[o] = ido_f8_to_u4(ov);
}

/* Dedicated F32 -> BF16 RMSNorm kernel for llm_cond_norm(53248, eps=1e-6): reads F32 features,
 * writes normalized BF16 directly (no host round-trip). Loops i = tid; i < D; i += 256. */
__global__ static void ido_rmsnorm_f32_to_bf16_kernel(
    const float* __restrict__ x, __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ w, int32_t M, int32_t D, float eps)
{
    const int32_t row = blockIdx.x;
    if (row >= M) return;
    const int32_t tid = threadIdx.x;
    const float* xr = x + static_cast<size_t>(row) * D;
    float ss = 0.0f;
    for (int32_t i = tid; i < D; i += 256) { const float v = xr[i]; ss += v * v; }
    __shared__ float red[32];
    const float total = ido_block_sum_256(ss, tid, red);
    const float inv = rsqrtf(total / static_cast<float>(D) + eps);
    __nv_bfloat16* yr = y + static_cast<size_t>(row) * D;
    for (int32_t i = tid; i < D; i += 256) {
        float v = xr[i] * inv;
        if (w != nullptr) v *= __bfloat162float(w[i]);
        yr[i] = __float2bfloat16_rn(v);
    }
}

/* F32 -> BF16 elementwise conversion kernel (dev_zimg staging before input_proj GEMM). */
__global__ static void ido_f32_to_bf16_kernel(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = __float2bfloat16_rn(in[i]);
}

namespace { /* reopen anonymous namespace for host-side helpers below */


int32_t ido_bias_add(fdit_ideogram46* e, IdoLinear& l, void* out, int32_t M, cudaStream_t s) {
    (void)e;
    if (l.dev_bias == nullptr || M <= 0) return FDIT_IDO46_OK;
    const int32_t N8 = l.N / 8;
    dim3 grid((N8 + 255) / 256, M);
    ido_bias_add_kernel<<<grid, 256, 0, s>>>(static_cast<uint4*>(out), static_cast<const uint4*>(l.dev_bias), M, N8);
    return cudaSuccess == cudaGetLastError() ? FDIT_IDO46_OK : FDIT_IDO46_ERR_CUDA;
}


/* ------------------------------------------------------------------ */
/* Loader. */
/* ------------------------------------------------------------------ */

struct IdoLoader {
    fdit_ideogram46* e = nullptr;
    cudaStream_t stream = nullptr; /* temporary zero-copy loader stream (synced ONCE before
                                    * MADV_DONTNEED + close_file in fdit_ideogram46_create) */

    const fdit::StTensorInfo* find(const std::vector<const char*>& keys) const {
        for (const char* k : keys) {
            auto it = e->st_map.find(k);
            if (it != e->st_map.end()) return &it->second;
        }
        return nullptr;
    }

    size_t numel(const fdit::StTensorInfo& ti) const {
        size_t m = 1; for (int64_t v : ti.shape) m *= static_cast<size_t>(v); return m;
    }

    /* Load BF16/F32 weight tensor -> resident BF16 dev_w. Resident BF16 weights upload
     * ZERO-COPY: the mmap bytes are already in BF16 layout, so cudaMemcpyAsync streams them
     * straight from mmap_file.data + data_base_off + wti->begin on the loader stream (no scalar
     * byte-by-byte host vector copy loop). F32/F16 keep the host conversion path. */
    int32_t load_bf16(const char* key, IdoLinear& lin, int32_t want_bias = 0) {
        const fdit::StTensorInfo* wti = find({key});
        if (wti == nullptr) return FDIT_IDO46_ERR_FORMAT;
        const size_t n = numel(*wti);
        const uint8_t* base = e->mmap_file.data + e->data_base_off;
        const uint8_t* p = base + wti->begin;
        if (wti->dtype == "BF16") {
            if (lin.dev_w == nullptr) {
                if (cudaMalloc(&lin.dev_w, n * sizeof(__nv_bfloat16)) != cudaSuccess) return FDIT_IDO46_ERR_CUDA;
            }
            if (cudaMemcpyAsync(lin.dev_w, p, n * sizeof(__nv_bfloat16),
                                cudaMemcpyHostToDevice, stream) != cudaSuccess) return FDIT_IDO46_ERR_CUDA;
        } else {
            std::vector<__nv_bfloat16> host(n);
            if (wti->dtype == "F32") {
                for (size_t i = 0; i < n; ++i) { float f; memcpy(&f, p + i * 4, 4); host[i] = __float2bfloat16_rn(f); }
            } else if (wti->dtype == "F16") {
                for (size_t i = 0; i < n; ++i) { uint16_t u; memcpy(&u, p + i * 2, 2); host[i] = __float2bfloat16_rn(static_cast<float>(*reinterpret_cast<const __half*>(&u))); }
            } else {
                return FDIT_IDO46_ERR_FORMAT;
            }
            if (ido_alloc_copy(&lin.dev_w, host.data(), n * sizeof(__nv_bfloat16)) != FDIT_IDO46_OK) return FDIT_IDO46_ERR_CUDA;
        }
        lin.N = static_cast<int32_t>(wti->shape.empty() ? 1 : wti->shape[0]);
        lin.K = static_cast<int32_t>(wti->shape.size() > 1 ? wti->shape[1] : 1);
        lin.fmt = 0; lin.convrot = 0;
        e->bf16_linears++;
        if (want_bias) {
            std::string bk = std::string(key);
            if (bk.size() > 7 && bk.compare(bk.size() - 7, 7, ".weight") == 0) bk = bk.substr(0, bk.size() - 7);
            const fdit::StTensorInfo* bti = find({(bk + ".bias").c_str()});
            if (bti != nullptr) {
                const size_t bn = numel(*bti);
                std::vector<__nv_bfloat16> bh(bn);
                const uint8_t* bp = base + bti->begin;
                if (bti->dtype == "BF16") {
                    for (size_t i = 0; i < bn; ++i) { uint16_t u; memcpy(&u, bp + i * 2, 2); bh[i] = *reinterpret_cast<__nv_bfloat16*>(&u); }
                } else if (bti->dtype == "F32") {
                    for (size_t i = 0; i < bn; ++i) { float f; memcpy(&f, bp + i * 4, 4); bh[i] = __float2bfloat16_rn(f); }
                } else return FDIT_IDO46_ERR_FORMAT;
                if (ido_alloc_copy(&lin.dev_bias, bh.data(), bn * sizeof(__nv_bfloat16)) != FDIT_IDO46_OK) return FDIT_IDO46_ERR_CUDA;
            }
        }
        return FDIT_IDO46_OK;
    }

    /* Load INT8 ConvRot weight (+ optional F32 [N,1] weight_scale). Falls back to BF16 when the
     * .weight_scale sidecar is absent (graceful unquantized checkpoint support). */
    int32_t load_maybe_quant(const char* stem, IdoLinear& lin, int32_t want_bias = 0) {
        const std::string wk = std::string(stem) + ".weight";
        const fdit::StTensorInfo* wti = find({wk.c_str()});
        if (wti == nullptr) return FDIT_IDO46_ERR_FORMAT;
        const fdit::StTensorInfo* sc = find({(std::string(stem) + ".weight_scale").c_str()});
        const uint8_t* base = e->mmap_file.data + e->data_base_off;
        const size_t n = numel(*wti);
        if (sc != nullptr && wti->dtype == "I8" && sc->dtype == "F32") {
            const size_t scn = numel(*sc);
            if (static_cast<size_t>(wti->end - wti->begin) != n) return FDIT_IDO46_ERR_FORMAT; /* I8: 1 B/param */
            /* Zero-copy fast bulk INT8 upload straight from the mmap on the loader stream. */
            if (lin.dev_w == nullptr) {
                if (cudaMalloc(&lin.dev_w, n) != cudaSuccess) return FDIT_IDO46_ERR_CUDA;
            }
            if (cudaMemcpyAsync(lin.dev_w, base + wti->begin, n,
                                cudaMemcpyHostToDevice, stream) != cudaSuccess) return FDIT_IDO46_ERR_CUDA;
            /* weight_scale [N, 1] F32 -> flatten to [N] (bulk memcpy: F32 bytes are the scale bits). */
            std::vector<float> scales(scn);
            const uint8_t* sp = base + sc->begin;
            memcpy(scales.data(), sp, scn * sizeof(float));
            if (ido_alloc_copy(&lin.dev_scale, scales.data(), scn * sizeof(float)) != FDIT_IDO46_OK) return FDIT_IDO46_ERR_CUDA;
            lin.N = static_cast<int32_t>(wti->shape[0]);
            lin.K = static_cast<int32_t>(wti->shape.size() > 1 ? wti->shape[1] : 1);
            lin.fmt = 1; lin.convrot = 1;
            e->int8_linears++; e->quantized = 1;
            if (want_bias) {
                const fdit::StTensorInfo* bti = find({(std::string(stem) + ".bias").c_str()});
                if (bti != nullptr) {
                    const size_t bn = numel(*bti);
                    std::vector<__nv_bfloat16> bh(bn);
                    const uint8_t* bp = base + bti->begin;
                    if (bti->dtype == "BF16") { for (size_t i = 0; i < bn; ++i) { uint16_t u; memcpy(&u, bp + i * 2, 2); bh[i] = *reinterpret_cast<__nv_bfloat16*>(&u); } }
                    else if (bti->dtype == "F32") { for (size_t i = 0; i < bn; ++i) { float f; memcpy(&f, bp + i * 4, 4); bh[i] = __float2bfloat16_rn(f); } }
                    else return FDIT_IDO46_ERR_FORMAT;
                    if (ido_alloc_copy(&lin.dev_bias, bh.data(), bn * sizeof(__nv_bfloat16)) != FDIT_IDO46_OK) return FDIT_IDO46_ERR_CUDA;
                }
            }
            return FDIT_IDO46_OK;
        }
        /* Unquantized BF16 fallback. */
        return load_bf16(wk.c_str(), lin, want_bias);
    }

    /* Load a [D] norm/embedding weight as BF16 (no bias). */
    int32_t load_vec(const char* key, IdoLinear& lin) { return load_bf16(key, lin, 0); }
};

int32_t ido_free_all(fdit_ideogram46* e) {
    cudaError_t err = cudaSuccess;
    auto FREE = [&err](void*& p) { if (p != nullptr) { cudaError_t r = cudaFree(p); if (r != cudaSuccess) err = r; p = nullptr; } };
    FREE(e->d_cond); FREE(e->d_seq); FREE(e->d_tmp); FREE(e->d_qkv);
    FREE(e->d_attn); FREE(e->d_pos); FREE(e->d_idx); FREE(e->d_mod); FREE(e->d_adaln_in); FREE(e->d_temb);
    if (e->d_inv_freq != nullptr) { cudaError_t r = cudaFree(e->d_inv_freq); if (r != cudaSuccess) err = r; e->d_inv_freq = nullptr; }
    FREE(e->d_xq_i8); FREE(e->d_xsc); FREE(e->d_i32_acc); FREE(e->d_zimg); FREE(e->d_vout); FREE(e->d_vprev); FREE(e->d_fin); FREE(e->d_finb);
    FREE(e->d_sage_qk); FREE(e->d_sage_meta);
    auto free_lin = [&err](IdoLinear& l) {
        if (l.dev_w != nullptr) { cudaError_t r = cudaFree(l.dev_w); if (r != cudaSuccess) err = r; l.dev_w = nullptr; }
        if (l.dev_bias != nullptr) { cudaError_t r = cudaFree(l.dev_bias); if (r != cudaSuccess) err = r; l.dev_bias = nullptr; }
        if (l.dev_scale != nullptr) { cudaError_t r = cudaFree(l.dev_scale); if (r != cudaSuccess) err = r; l.dev_scale = nullptr; }
    };
    free_lin(e->input_proj); free_lin(e->ref_proj); free_lin(e->llm_norm); free_lin(e->llm_proj);
    free_lin(e->t_mlp_in); free_lin(e->t_mlp_out); free_lin(e->ada_proj); free_lin(e->emb_img);
    free_lin(e->ref_ind); free_lin(e->final_ada); free_lin(e->final_lin);
    for (auto& b : e->blocks) { free_lin(b.qkv); free_lin(b.o); free_lin(b.w13); free_lin(b.w2); free_lin(b.ada);
                                free_lin(b.norm_q); free_lin(b.norm_k); free_lin(b.n1); free_lin(b.n2); free_lin(b.f1); free_lin(b.f2); }
    if (e->lt_ws != nullptr) { cudaError_t r = cudaFree(e->lt_ws); if (r != cudaSuccess) err = r; e->lt_ws = nullptr; }
    if (e->lt != nullptr) { cublasLtDestroy(e->lt); e->lt = nullptr; }
    return (err == cudaSuccess) ? FDIT_IDO46_OK : FDIT_IDO46_ERR_CUDA;
}

/* Hybrid SageAttention-2 pipeline over one D=256 attention call: Smooth-K K-mean -> head-
 * contiguous per-block INT8 Q/K quantization -> INT8 QK^T + lossless BF16 PV FA kernel.
 * Scratch buffers are engine-owned (pqk/pmeta/qk_cap/meta_cap grow via ido_ensure) or temporary
 * (caller passes fresh locals and frees them — 0 B leak). */
int32_t ido_sage_attention(const void* qkv_dev, void* out_dev, int32_t L, int32_t H, cudaStream_t s,
                           void** pqk, size_t* qk_cap, void** pmeta, size_t* meta_cap) {
    const int32_t num_blk = (L + 63) / 64;
    const int64_t L_pad = static_cast<int64_t>(num_blk) * 64;
    const size_t qk_bytes = static_cast<size_t>(2) * static_cast<size_t>(H)
                          * static_cast<size_t>(L_pad) * static_cast<size_t>(kHeadDim);
    const size_t meta_bytes = static_cast<size_t>(H)
                            * (static_cast<size_t>(16) * static_cast<size_t>(kHeadDim)
                               + static_cast<size_t>(2) * static_cast<size_t>(num_blk))
                            * sizeof(float);
    if (ido_ensure(pqk, qk_cap, qk_bytes) != FDIT_IDO46_OK) return FDIT_IDO46_ERR_OOM;
    if (ido_ensure(pmeta, meta_cap, meta_bytes) != FDIT_IDO46_OK) return FDIT_IDO46_ERR_OOM;
    int8_t* q_i8 = static_cast<int8_t*>(*pqk);
    int8_t* k_i8 = q_i8 + static_cast<size_t>(H) * static_cast<size_t>(L_pad) * static_cast<size_t>(kHeadDim);
    float* meta = static_cast<float*>(*pmeta);
    float* k_part = meta;   /* [H][16][256] deterministic per-block partial sums */
    float* q_scale = meta + static_cast<size_t>(H) * static_cast<size_t>(16) * static_cast<size_t>(kHeadDim);
    float* k_scale = q_scale + static_cast<size_t>(H) * static_cast<size_t>(num_blk);
    const __nv_bfloat16* qkv = static_cast<const __nv_bfloat16*>(qkv_dev);
    __nv_bfloat16* out = static_cast<__nv_bfloat16*>(out_dev);

    ido_sage_kmean_accum_kernel<<<dim3(static_cast<uint32_t>(H), 16), 256, 0, s>>>(qkv, k_part, L, H);
    ido_sage_quant_qk_kernel<<<dim3(static_cast<uint32_t>(num_blk), static_cast<uint32_t>(H)), 256, 0, s>>>(
        qkv, k_part, q_i8, k_i8, q_scale, k_scale, L, H);
    ido_ensure_fa2_sage_carveout();
    ido_fa2_d256_sage_kernel<<<dim3(static_cast<uint32_t>(num_blk), static_cast<uint32_t>(H)), 128, 0, s>>>(
        qkv, out, q_i8, k_i8, q_scale, k_scale, L, H);
    return (cudaGetLastError() == cudaSuccess) ? FDIT_IDO46_OK : FDIT_IDO46_ERR_CUDA;
}

/* Forward implementation over the packed sequence. sync_after=true synchronizes the stream
 * before returning (fdit_ideogram46_forward_f32); sync_after=false defers the sync to the caller
 * (fdit_ideogram46_sample_f32 synchronizes ONCE after all Euler steps). */
int32_t ido_forward_impl(fdit_ideogram46* e, const float* dev_zimg, int32_t grid_h, int32_t grid_w,
                         float t_val, float* dev_vout, cudaStream_t s, bool sync_after) {
    const int32_t num_img = grid_h * grid_w;
    const int32_t L = e->cond_len + num_img;
    const int32_t D8 = kDim / 8;      /* 576 */
    const int32_t mchunk = ido_mchunk();

    if (ido_ensure(&e->d_seq, &e->seq_cap, static_cast<size_t>(L) * kDim * sizeof(__nv_bfloat16)) != FDIT_IDO46_OK) return FDIT_IDO46_ERR_OOM;
    if (ido_ensure(&e->d_tmp, &e->tmp_cap, static_cast<size_t>(L) * kDim * sizeof(__nv_bfloat16)) != FDIT_IDO46_OK) return FDIT_IDO46_ERR_OOM;
    /* d_qkv doubles as the chunked FFN gate|up scratch: it is 100% dead after attention finishes
     * in each block, so the FFN w13 output aliases it (saves the separate d_gu/d_tmp2 buffers). */
    const size_t qkv_elems = std::max(static_cast<size_t>(L) * 3 * kDim,
                                      static_cast<size_t>(std::min(L, mchunk)) * 2 * kMlpH);
    if (ido_ensure(&e->d_qkv, &e->qkv_cap, qkv_elems * sizeof(__nv_bfloat16)) != FDIT_IDO46_OK) return FDIT_IDO46_ERR_OOM;
    if (ido_ensure(&e->d_attn, &e->attn_cap, static_cast<size_t>(L) * kDim * sizeof(__nv_bfloat16)) != FDIT_IDO46_OK) return FDIT_IDO46_ERR_OOM;
    if (ido_ensure(&e->d_pos, &e->pos_cap, static_cast<size_t>(L) * 3 * sizeof(float)) != FDIT_IDO46_OK) return FDIT_IDO46_ERR_OOM;
    if (ido_ensure(&e->d_idx, &e->idx_cap, static_cast<size_t>(L) * 2 * sizeof(int32_t)) != FDIT_IDO46_OK) return FDIT_IDO46_ERR_OOM;
    if (ido_ensure(&e->d_mod, &e->mod_cap, 18432 * sizeof(__nv_bfloat16)) != FDIT_IDO46_OK) return FDIT_IDO46_ERR_OOM;
    if (ido_ensure(&e->d_adaln_in, &e->adaln_cap, kAdaDim * sizeof(__nv_bfloat16)) != FDIT_IDO46_OK) return FDIT_IDO46_ERR_OOM;
    if (ido_ensure(&e->d_temb, &e->temb_cap, kDim * sizeof(__nv_bfloat16)) != FDIT_IDO46_OK) return FDIT_IDO46_ERR_OOM;
    if (ido_ensure(&e->d_fin, &e->fin_cap, static_cast<size_t>(num_img) * kDim * sizeof(__nv_bfloat16)) != FDIT_IDO46_OK) return FDIT_IDO46_ERR_OOM;
    if (ido_ensure(&e->d_finb, &e->finb_cap, static_cast<size_t>(num_img) * kInCh * sizeof(__nv_bfloat16)) != FDIT_IDO46_OK) return FDIT_IDO46_ERR_OOM;

    /* 1) Positions + indicator indices: cached across Euler steps — rebuilt/uploaded ONLY when
     * geometry or conditioning changes (cache key includes grid dims, cond_len, num_txt, ref count
     * AND the device buffer capacities, so any realloc forces a rebuild). */
    const bool cache_hit = (e->cached_grid_h == grid_h && e->cached_grid_w == grid_w &&
                            e->cached_cond_len == e->cond_len && e->cached_num_txt == e->num_txt &&
                            e->cached_ref_count == e->num_ref &&
                            e->cached_pos_cap == e->pos_cap && e->cached_idx_cap == e->idx_cap);
    if (!cache_hit) {
        std::vector<float> pos(static_cast<size_t>(L) * 3, 0.0f);
        std::vector<int32_t> img_idx(static_cast<size_t>(L), 0), ref_idx(static_cast<size_t>(L), 0);
        for (int32_t i = 0; i < e->num_txt; ++i) { pos[i*3+0] = (float)i; pos[i*3+1] = (float)i; pos[i*3+2] = (float)i; }
        {
            /* Reference tokens: anchored at num_txt, each ref gi advances next_start by
             * 1 + max(gh_i, gw_i), shifted so min == num_txt. Heterogeneous per-reference
             * (gh_i, gw_i) grids and shifted offsets were recorded by set_conditioning(_v2). */
            int32_t r = e->num_txt;
            for (size_t gi = 0; gi < e->ref_grid_offs.size(); ++gi) {
                const int32_t off = e->ref_grid_offs[gi];
                const int32_t rgh = e->ref_grid_hs[gi];
                const int32_t rgw = e->ref_grid_ws[gi];
                const int32_t n = rgh * rgw;
                for (int32_t j = 0; j < n; ++j) {
                    const int32_t row = j / rgw, col = j % rgw;
                    pos[r*3+0] = (float)off; pos[r*3+1] = (float)(off + row); pos[r*3+2] = (float)(off + col);
                    ref_idx[r] = 1; img_idx[r] = 0;
                    ++r;
                }
            }
        }
        for (int32_t i = 0; i < num_img; ++i) {
            const int32_t row = i / grid_w, col = i % grid_w;
            pos[(e->cond_len + i)*3+0] = kImgPosOff;
            pos[(e->cond_len + i)*3+1] = kImgPosOff + (float)row;
            pos[(e->cond_len + i)*3+2] = kImgPosOff + (float)col;
            img_idx[e->cond_len + i] = 1; ref_idx[e->cond_len + i] = 0;
        }
        if (cudaMemcpy(e->d_pos, pos.data(), static_cast<size_t>(L) * 3 * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return FDIT_IDO46_ERR_CUDA;
        if (cudaMemcpy(e->d_idx, img_idx.data(), static_cast<size_t>(L) * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) return FDIT_IDO46_ERR_CUDA;
        if (cudaMemcpy(static_cast<int32_t*>(e->d_idx) + L, ref_idx.data(), static_cast<size_t>(L) * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) return FDIT_IDO46_ERR_CUDA;
        e->cached_grid_h = grid_h; e->cached_grid_w = grid_w;
        e->cached_cond_len = e->cond_len; e->cached_num_txt = e->num_txt; e->cached_ref_count = e->num_ref;
        e->cached_pos_cap = e->pos_cap; e->cached_idx_cap = e->idx_cap;
    }

    /* 2) Image tokens: convert F32 latent -> BF16 staging (d_tmp head), then input_proj(z)
     * [num_img, 128 -> 4608] + bias into seq rows [cond_len, L). */
    {
        const int64_t zn = static_cast<int64_t>(num_img) * kInCh;
        ido_f32_to_bf16_kernel<<<static_cast<uint32_t>((zn + 255) / 256), 256, 0, s>>>(
            dev_zimg, static_cast<__nv_bfloat16*>(e->d_tmp), zn);
        __nv_bfloat16* seq_img = static_cast<__nv_bfloat16*>(e->d_seq) + static_cast<size_t>(e->cond_len) * kDim;
        if (ido_bf16_gemm(e, e->d_tmp, e->input_proj, seq_img, num_img, s) != FDIT_IDO46_OK) return FDIT_IDO46_ERR_CUDA;
        ido_bias_add(e, e->input_proj, seq_img, num_img, s);
    }

    /* 3) t_embedding: sinusoidal -> mlp_in -> SiLU -> mlp_out -> adaln_proj -> SiLU -> adaln_input [512]. */
    ido_sinusoidal_kernel<<<1, 256, 0, s>>>(static_cast<__nv_bfloat16*>(e->d_temb), t_val);
    if (ido_bf16_gemm(e, e->d_temb, e->t_mlp_in, e->d_tmp, 1, s) != FDIT_IDO46_OK) return FDIT_IDO46_ERR_CUDA;
    ido_bias_add(e, e->t_mlp_in, e->d_tmp, 1, s);
    if (fdit_silu_bf16(e->d_tmp, e->d_tmp, kDim, s) != cudaSuccess) return FDIT_IDO46_ERR_CUDA;
    /* mlp_out writes into d_mod (never alias d_tmp: cuBLASLt out == in is undefined). */
    if (ido_bf16_gemm(e, e->d_tmp, e->t_mlp_out, e->d_mod, 1, s) != FDIT_IDO46_OK) return FDIT_IDO46_ERR_CUDA;
    ido_bias_add(e, e->t_mlp_out, e->d_mod, 1, s);
    if (ido_bf16_gemm(e, e->d_mod, e->ada_proj, e->d_adaln_in, 1, s) != FDIT_IDO46_OK) return FDIT_IDO46_ERR_CUDA;
    ido_bias_add(e, e->ada_proj, e->d_adaln_in, 1, s);
    if (fdit_silu_bf16(e->d_adaln_in, e->d_adaln_in, kAdaDim, s) != cudaSuccess) return FDIT_IDO46_ERR_CUDA;

    /* 4) Sequence assembly: h = cond_cache rows [0, cond_len) + image rows already in place.
     * Indicators were added ONCE inside set_conditioning for cond rows; here add
     * embed_image_indicator[1] + reference_latent_indicator[0] to OUTPUT IMAGE tokens only. */
    if (cudaMemcpyAsync(e->d_seq, e->d_cond, static_cast<size_t>(e->cond_len) * kDim * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, s) != cudaSuccess) return FDIT_IDO46_ERR_CUDA;
    {
        const int32_t threads = 256;
        dim3 grid((D8 + threads - 1) / threads, num_img);
        ido_indicator_add_kernel<<<grid, threads, 0, s>>>(
            static_cast<uint4*>(e->d_seq) + static_cast<size_t>(e->cond_len) * D8,
            static_cast<const uint4*>(e->emb_img.dev_w),
            static_cast<const uint4*>(e->ref_ind.dev_w),
            static_cast<const int32_t*>(e->d_idx) + e->cond_len,
            static_cast<const int32_t*>(e->d_idx) + L + e->cond_len,
            num_img, D8);
    }

    /* 5) 34 transformer blocks. */
    for (int32_t li = 0; li < kNLayers; ++li) {
        IdoBlock& b = e->blocks[static_cast<size_t>(li)];
        /* mod = ada(adaln_input): [1, 512] -> [18432] + bias (NO extra SiLU!). */
        if (ido_bf16_gemm(e, e->d_adaln_in, b.ada, e->d_mod, 1, s) != FDIT_IDO46_OK) return FDIT_IDO46_ERR_CUDA;
        ido_bias_add(e, b.ada, e->d_mod, 1, s);
        const __nv_bfloat16* mod = static_cast<const __nv_bfloat16*>(e->d_mod);

        /* attn: RMSNorm1(4608,1e-5)*weight*(1+scale_msa) -> qkv INT8 GEMM [L, 13824]. */
        ido_rmsnorm_mod_kernel<<<L, 256, 0, s>>>(
            static_cast<const uint4*>(e->d_seq), static_cast<uint4*>(e->d_tmp),
            static_cast<const uint4*>(b.n1.dev_w), reinterpret_cast<const uint4*>(mod),
            L, D8, kNormEps);
        if (ido_bf16_gemm(e, e->d_tmp, b.qkv, e->d_qkv, L, s) != FDIT_IDO46_OK) return FDIT_IDO46_ERR_CUDA;

        /* Fused warp-per-head QK-RMSNorm(256) + split-half interleaved 3D MRoPE. */
        {
            dim3 grid(L, (kNHeads + 3) / 4);
            ido_qknorm_mrope_kernel<<<grid, 128, 0, s>>>(
                static_cast<__nv_bfloat16*>(e->d_qkv),
                static_cast<const __nv_bfloat16*>(b.norm_q.dev_w), static_cast<const __nv_bfloat16*>(b.norm_k.dev_w),
                static_cast<const float*>(e->d_pos), static_cast<const float*>(e->d_inv_freq), L, kNHeads, kNormEps);
        }

        /* D=256 Pure-PTX BF16 FA2 (or scalar FP32 reference when FDIT_IDEO46_ATTN_REF=1).
         * High-res (L >= 12288) or FDIT_IDEO46_ATTN_SAGE=1 runs the Hybrid SageAttention-2 path
         * unless FDIT_IDEO46_ATTN_BF16=1 forces the pure BF16 SoL kernel. */
        {
            const char* ref_env = getenv("FDIT_IDEO46_ATTN_REF");
            const bool use_ref = (ref_env != nullptr && ref_env[0] == '1');
            dim3 grid((L + 15) / 16, kNHeads);
            if (use_ref) {
                ido_fa2_ref_kernel<<<dim3(L, kNHeads), 256, 0, s>>>(
                    static_cast<const __nv_bfloat16*>(e->d_qkv), static_cast<__nv_bfloat16*>(e->d_attn), L, kNHeads);
            } else if (!ido_sol_legacy() && !ido_force_bf16_attn() && (L >= 12288 || ido_force_sage_attn())) {
                if (ido_sage_attention(e->d_qkv, e->d_attn, L, kNHeads, s,
                                       &e->d_sage_qk, &e->sage_qk_cap,
                                       &e->d_sage_meta, &e->sage_meta_cap) != FDIT_IDO46_OK)
                    return FDIT_IDO46_ERR_CUDA;
            } else if (!ido_sol_legacy()) {
                ido_ensure_fa2_sol_carveout();
                dim3 sgrid((L + 63) / 64, kNHeads);
                ido_fa2_d256_sol_kernel<<<sgrid, 128, 0, s>>>(
                    static_cast<const __nv_bfloat16*>(e->d_qkv), static_cast<__nv_bfloat16*>(e->d_attn), L, kNHeads);
            } else {
                ido_fa2_d256_kernel<<<grid, 128, 0, s>>>(
                    static_cast<const __nv_bfloat16*>(e->d_qkv), static_cast<__nv_bfloat16*>(e->d_attn), L, kNHeads);
            }
        }

        /* o GEMM [L, 4608] into d_tmp -> x += tanh(gate_msa) * RMSNorm2(attn_out). */
        if (ido_bf16_gemm(e, e->d_attn, b.o, e->d_tmp, L, s) != FDIT_IDO46_OK) return FDIT_IDO46_ERR_CUDA;
        ido_rmsnorm_gate_add_kernel<<<L, 256, 0, s>>>(
            static_cast<uint4*>(e->d_seq), static_cast<const uint4*>(e->d_tmp),
            static_cast<const uint4*>(b.n2.dev_w), reinterpret_cast<const uint4*>(mod + kDim),
            L, D8, kNormEps);

        /* ffn: RMSNorm_ffn1(x)*(1+scale_mlp) -> w13 INT8 GEMM [L, 24576] -> SwiGLU ConvRot INT8 [L,12288]
         * -> w2 INT8 GEMM [L, 4608] -> x += tanh(gate_mlp) * RMSNorm_ffn2(w2_out). */
        ido_rmsnorm_mod_kernel<<<L, 256, 0, s>>>(
            static_cast<const uint4*>(e->d_seq), static_cast<uint4*>(e->d_tmp),
            static_cast<const uint4*>(b.f1.dev_w), reinterpret_cast<const uint4*>(mod + 2 * kDim),
            L, D8, kNormEps);
        /* Chunked FFN: fuse w13 -> SwiGLU -> w2 inside ONE mchunk loop so the chunked gate|up
         * buffer aliases dead d_qkv storage (attention is fully done in this block). x_chunk rows
         * of d_tmp are read by the w13 GEMM before the w2 GEMM overwrites them on stream s. */
        for (int32_t m0 = 0; m0 < L; ) {
            const int32_t mc = ido_next_chunk(L - m0, mchunk);
            const __nv_bfloat16* x_chunk = static_cast<const __nv_bfloat16*>(e->d_tmp) + static_cast<size_t>(m0) * kDim;
            if (ido_bf16_gemm(e, x_chunk, b.w13, e->d_qkv, mc, s) != FDIT_IDO46_OK) return FDIT_IDO46_ERR_CUDA;
            if (ido_ensure(&e->d_xq_i8, &e->xq_cap, static_cast<size_t>(mc) * kMlpH) != FDIT_IDO46_OK) return FDIT_IDO46_ERR_OOM;
            if (ido_ensure(&e->d_xsc, &e->xsc_cap, static_cast<size_t>(mc) * sizeof(float)) != FDIT_IDO46_OK) return FDIT_IDO46_ERR_OOM;
            if (fdit_swiglu_convrot_quant_i8_bf16(
                    static_cast<const __nv_bfloat16*>(e->d_qkv),
                    static_cast<int8_t*>(e->d_xq_i8), static_cast<float*>(e->d_xsc),
                    mc, kMlpH, s) != cudaSuccess) return FDIT_IDO46_ERR_CUDA;
            int32_t* acc = nullptr;
            const bool fused = (mc >= 256) && ((b.w2.N & 127) == 0) && ((b.w2.K & 63) == 0);
            if (!fused) {
                if (ido_ensure(&e->d_i32_acc, &e->i32_cap, static_cast<size_t>(mc) * b.w2.N * sizeof(int32_t)) != FDIT_IDO46_OK) return FDIT_IDO46_ERR_OOM;
                acc = static_cast<int32_t*>(e->d_i32_acc);
            }
            if (fdit_int8_gemm_bf16(e->lt, static_cast<const int8_t*>(e->d_xq_i8),
                                    static_cast<const int8_t*>(b.w2.dev_w),
                                    static_cast<const float*>(e->d_xsc),
                                    static_cast<const float*>(b.w2.dev_scale), nullptr,
                                    static_cast<__nv_bfloat16*>(e->d_tmp) + static_cast<size_t>(m0) * kDim, acc,
                                    e->lt_ws, kLtWsBytes, mc, b.w2.N, b.w2.K, s) != cudaSuccess)
                return FDIT_IDO46_ERR_CUDA;
            m0 += mc;
        }
        ido_rmsnorm_gate_add_kernel<<<L, 256, 0, s>>>(
            static_cast<uint4*>(e->d_seq), static_cast<const uint4*>(e->d_tmp),
            static_cast<const uint4*>(b.f2.dev_w), reinterpret_cast<const uint4*>(mod + 3 * kDim),
            L, D8, kNormEps);
    }

    /* 6) Final layer on image tokens ONLY: final_scale = 1 + final_ada(SiLU(adaln_input));
     * LayerNorm(4608, affine=false, eps=1e-6) * final_scale -> final_linear(4608->128, bias) -> F32 v. */
    {
        /* SiLU already applied to adaln_input above (adaln_input = SiLU(ada_proj(t_cond))).
         * final_layer.adaln_modulation takes c = adaln_input and applies SiLU AGAIN per the model:
         * scale = 1 + adaln_modulation(F.silu(c)). Re-run SiLU into d_tmp for the final mod. */
        if (fdit_silu_bf16(e->d_adaln_in, e->d_tmp, kAdaDim, s) != cudaSuccess) return FDIT_IDO46_ERR_CUDA;
        if (ido_bf16_gemm(e, e->d_tmp, e->final_ada, e->d_mod, 1, s) != FDIT_IDO46_OK) return FDIT_IDO46_ERR_CUDA;
        ido_bias_add(e, e->final_ada, e->d_mod, 1, s);
    }
    {
        const __nv_bfloat16* seq_img = static_cast<const __nv_bfloat16*>(e->d_seq) + static_cast<size_t>(e->cond_len) * kDim;
        ido_ln_mod_kernel<<<num_img, 256, 0, s>>>(
            reinterpret_cast<const uint4*>(seq_img), static_cast<uint4*>(e->d_fin),
            reinterpret_cast<const uint4*>(e->d_mod), num_img, D8, kCondEps);
        if (ido_bf16_gemm(e, e->d_fin, e->final_lin, e->d_finb, num_img, s) != FDIT_IDO46_OK) return FDIT_IDO46_ERR_CUDA;
        ido_bias_add(e, e->final_lin, e->d_finb, num_img, s);
        const int64_t n = static_cast<int64_t>(num_img) * kInCh;
        ido_bf16_to_f32_kernel<<<static_cast<uint32_t>((n + 255) / 256), 256, 0, s>>>(
            static_cast<const __nv_bfloat16*>(e->d_finb), dev_vout, n);
    }

    if (sync_after) {
        if (cudaStreamSynchronize(s) != cudaSuccess) return FDIT_IDO46_ERR_CUDA;
    }
    return FDIT_IDO46_OK;
}

} /* anonymous namespace */

/* ------------------------------------------------------------------ */
/* Public C ABI. */
/* ------------------------------------------------------------------ */

FDIT_API void fdit_ideogram46_default_config(FditIdeogram46Config* cfg) {
    if (cfg == nullptr) return;
    cfg->steps = 12;
    cfg->mu = 1.25;
    cfg->std = 2.25;
    cfg->alpha = 0.25;
}

FDIT_API int32_t fdit_ideogram46_build_schedule_f32(
    int32_t width, int32_t height, int32_t num_steps,
    double mu, double std_dev, double alpha, float* out_t_steps_plus_1) {
    if (out_t_steps_plus_1 == nullptr || num_steps <= 0 || width <= 0 || height <= 0) return FDIT_IDO46_ERR_ARG;

    /* Acklam FP64 ndtri with clean u=0 -> -inf / u=1 -> +inf handling. */
    auto ndtri = [](double p) -> double {
        if (p <= 0.0) return -INFINITY;
        if (p >= 1.0) return INFINITY;
        static const double a[6] = {-3.969683028665376e+01, 2.209460984245205e+02,
                                    -2.759285104469687e+02, 1.383577518672690e+02,
                                    -3.066479806614716e+01, 2.506628277459239e+00};
        static const double b[5] = {-5.447609879822406e+01, 1.615858368580409e+02,
                                    -1.556989798598866e+02, 6.680131188771972e+01,
                                    -1.328068155288572e+01};
        static const double c[6] = {-7.784894002430293e-03, -3.223964580411365e-01,
                                    -2.400758277161838e+00, -2.549732539343734e+00,
                                    4.374664141464968e+00,  2.938163982698783e+00};
        static const double d[4] = {7.784695709041462e-03, 3.224671290700398e-01,
                                    2.445134137142996e+00, 3.754408661907416e+00};
        const double p_low = 0.02425, p_high = 1.0 - p_low;
        double q, r;
        if (p < p_low) {
            q = sqrt(-2.0 * log(p));
            return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) /
                   ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0);
        } else if (p <= p_high) {
            q = p - 0.5; r = q * q;
            return ((((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q) /
                   (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0);
        }
        q = sqrt(-2.0 * log(1.0 - p));
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) /
                ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0);
    };

    const double mean = mu + alpha * log(static_cast<double>(width * height) / (512.0 * 512.0));
    const double t_min = 1.0 / (1.0 + exp(9.0));
    const double t_max = 1.0 / (1.0 + exp(-7.5));
    for (int32_t k = 0; k <= num_steps; ++k) {
        const double u = static_cast<double>(k) / static_cast<double>(num_steps);
        const double z = ndtri(u);
        double y = mean + std_dev * z;
        if (std::isinf(z)) y = (z > 0.0) ? INFINITY : -INFINITY; /* clamp handles inf cleanly */
        double t_raw;
        if (std::isinf(y)) {
            t_raw = (y > 0.0) ? t_min : t_max; /* expit(inf)=1 -> 1-1=... clamp below fixes both */
        } else {
            t_raw = 1.0 - 1.0 / (1.0 + exp(-y));
        }
        t_raw = std::min(std::max(t_raw, t_min), t_max);
        out_t_steps_plus_1[k] = static_cast<float>(t_raw);
    }
    return FDIT_IDO46_OK;
}

FDIT_API int32_t fdit_ideogram46_pack_ref_latent_f32(
    const float* z_f32, int32_t lh, int32_t lw, float* out_tokens_f32) {
    if (z_f32 == nullptr || out_tokens_f32 == nullptr) return FDIT_IDO46_ERR_ARG;
    if (lh <= 0 || lw <= 0 || (lh % 4) != 0 || (lw % 4) != 0) return FDIT_IDO46_ERR_ARG;
    const int32_t gh = lh / 4, gw = lw / 4;
    /* Normalize per channel: slot index s in [0,128) maps to (patch_row=s/32, patch_col=(s%32)/... )
     * per the pipeline: shift.view(2,2,32).permute(2,0,1) -> channel c, patch (pr,pc) uses
     * table index pr*64 + pc*32 + c? NO: view(2,2,32) means index = pr*(2*32) + pc*32 + c with
     * (pr,pc) in [0,2)^2 — but refs use reference_patch_size=4 -> view(4,4,32): index = pr*128? 
     * The live test uses view(2,2,32) for the OUTPUT latent and the ref encoder uses
     * shift.view(patch_size, patch_size, ae_channels) with patch_size=2 for refs too in the live
     * harness (reference_patch_size handled by 4x4 packing of a 2x2-normalized latent). We follow
     * the documented contract: normalize with the 128-table tiled over 2x2 slots
     * (slot = (pr&1)*64 + (pc&1)*32 + c), then pack each 4x4 patch as
     * (patch_row, patch_col, channel) fastest-last. */
    for (int32_t pr = 0; pr < 4; ++pr) {
        for (int32_t pc = 0; pc < 4; ++pc) {
            for (int32_t c = 0; c < 32; ++c) {
                const int32_t slot = (pr & 1) * 64 + (pc & 1) * 32 + c; /* tile 2x2 normalization slots */
                for (int32_t gy = 0; gy < gh; ++gy) {
                    for (int32_t gx = 0; gx < gw; ++gx) {
                        const int32_t y = gy * 4 + pr, x = gx * 4 + pc;
                        const float zv = z_f32[(static_cast<size_t>(c) * lh + y) * lw + x];
                        const float nz = (zv - kLatentShift[slot]) / kLatentScale[slot];
                        out_tokens_f32[(static_cast<size_t>(gy * gw + gx) * 512) + pr * 128 + pc * 32 + c] = nz;
                    }
                }
            }
        }
    }
    return FDIT_IDO46_OK;
}

FDIT_API int32_t fdit_ideogram46_unpack_out_latent_f32(
    const float* tokens_f32, int32_t gh, int32_t gw, float* out_f32) {
    if (tokens_f32 == nullptr || out_f32 == nullptr) return FDIT_IDO46_ERR_ARG;
    if (gh <= 0 || gw <= 0) return FDIT_IDO46_ERR_ARG;
    /* Output latents are packed with patch_size=2 -> token dim 128 = 32*2*2. This function
     * inverts the 2x2 OUTPUT packing [gh*gw, 128] into NCHW [32, gh*2, gw*2]. */
    const int32_t lh = gh * 2, lw = gw * 2;
    for (int32_t pr = 0; pr < 2; ++pr) {
        for (int32_t pc = 0; pc < 2; ++pc) {
            for (int32_t c = 0; c < 32; ++c) {
                const int32_t slot = pr * 64 + pc * 32 + c; /* (pr&1)*64+(pc&1)*32+c with pr,pc<2 */
                for (int32_t gy = 0; gy < gh; ++gy) {
                    for (int32_t gx = 0; gx < gw; ++gx) {
                        const float tv = tokens_f32[(static_cast<size_t>(gy * gw + gx) * 128) + pr * 64 + pc * 32 + c];
                        const float zv = tv * kLatentScale[slot] + kLatentShift[slot];
                        const int32_t y = gy * 2 + pr, x = gx * 2 + pc;
                        out_f32[(static_cast<size_t>(c) * lh + y) * lw + x] = zv;
                    }
                }
            }
        }
    }
    return FDIT_IDO46_OK;
}

FDIT_API int32_t fdit_ideogram46_create(const char* safetensors_path, const FditIdeogram46Config* cfg_in,
                                        fdit_ideogram46_t** out_e) {
    if (safetensors_path == nullptr || out_e == nullptr) return FDIT_IDO46_ERR_ARG;
    const auto t0 = std::chrono::steady_clock::now();
    FditIdeogram46Config cfg;
    fdit_ideogram46_default_config(&cfg);
    if (cfg_in != nullptr) {
        if (cfg_in->steps > 0) cfg.steps = cfg_in->steps;
        cfg.mu = cfg_in->mu; cfg.std = cfg_in->std; cfg.alpha = cfg_in->alpha;
    }

    fdit_ideogram46* e = new (std::nothrow) fdit_ideogram46();
    if (e == nullptr) return FDIT_IDO46_ERR_OOM;
    e->steps = cfg.steps; e->mu = cfg.mu; e->std_dev = cfg.std; e->alpha = cfg.alpha;

    /* 1) mmap + header parse. */
    if (!e->mmap_file.open_ro(safetensors_path)) { delete e; return FDIT_IDO46_ERR_IO; }
#ifdef __linux__
    /* Zero-Copy Fast Bulk Weight Loader: sequential access hint right after mmap so the kernel
     * readaheads the full 9.3 GiB weight region in one linear sweep. */
    ::madvise(const_cast<void*>(static_cast<const void*>(e->mmap_file.data)), e->mmap_file.size, MADV_SEQUENTIAL);
#endif
    if (!fdit::parse_safetensors_header(e->mmap_file.data, e->mmap_file.size, e->data_base_off, e->st_map)) {
        e->mmap_file.close_file(); delete e; return FDIT_IDO46_ERR_FORMAT;
    }

    /* 2) cuBLASLt handle + workspace. */
    if (cublasLtCreate(&e->lt) != CUBLAS_STATUS_SUCCESS) { e->mmap_file.close_file(); delete e; return FDIT_IDO46_ERR_CUDA; }
    if (cudaMalloc(&e->lt_ws, kLtWsBytes) != cudaSuccess) { cublasLtDestroy(e->lt); e->mmap_file.close_file(); delete e; return FDIT_IDO46_ERR_CUDA; }

    /* 3) Load weights on a temporary zero-copy loader stream (synced ONCE before MADV_DONTNEED
     * + close_file below). */
    IdoLoader ld; ld.e = e;
    cudaStream_t loader = nullptr;
    if (cudaStreamCreate(&loader) != cudaSuccess) { ido_free_all(e); e->mmap_file.close_file(); delete e; return FDIT_IDO46_ERR_CUDA; }
    ld.stream = loader;
    auto FAIL = [&]() -> int32_t {
        if (loader != nullptr) { cudaStreamSynchronize(loader); cudaStreamDestroy(loader); loader = nullptr; }
        ido_free_all(e); e->mmap_file.close_file(); delete e; return FDIT_IDO46_ERR_FORMAT;
    };

    if (ld.load_maybe_quant("input_proj", e->input_proj, 1) != FDIT_IDO46_OK) return FAIL();
    if (ld.load_maybe_quant("ref_latent_proj", e->ref_proj, 1) != FDIT_IDO46_OK) return FAIL();
    if (ld.load_vec("llm_cond_norm.weight", e->llm_norm) != FDIT_IDO46_OK) return FAIL();
    /* llm_cond_proj.weight (490 MB BF16): stage on a HOST vector, upload transiently in
     * set_conditioning only — resident DiT VRAM stays ~9.45 GB. Keep the host copy alive. */
    {
        const fdit::StTensorInfo* wti = ld.find({"llm_cond_proj.weight"});
        if (wti == nullptr) return FAIL();
        const size_t n = ld.numel(*wti);
        const uint8_t* base = e->mmap_file.data + e->data_base_off;
        std::vector<__nv_bfloat16> host(n);
        const uint8_t* p = base + wti->begin;
        if (wti->dtype == "BF16") {
            /* BF16 bytes are already the host layout: bulk memcpy instead of the scalar loop. */
            memcpy(host.data(), p, n * sizeof(__nv_bfloat16));
        } else if (wti->dtype == "F32") {
            for (size_t i = 0; i < n; ++i) { float f; memcpy(&f, p + i * 4, 4); host[i] = __float2bfloat16_rn(f); }
        } else return FAIL();
        e->llm_proj_host.assign(host.begin(), host.end());
        e->llm_proj.N = static_cast<int32_t>(wti->shape[0]);
        e->llm_proj.K = static_cast<int32_t>(wti->shape.size() > 1 ? wti->shape[1] : 1);
        e->llm_proj.fmt = 0;
        const fdit::StTensorInfo* bti = ld.find({"llm_cond_proj.bias"});
        if (bti != nullptr) {
            const size_t bn = ld.numel(*bti);
            std::vector<__nv_bfloat16> bh(bn);
            const uint8_t* bp = base + bti->begin;
            if (bti->dtype == "BF16") { for (size_t i = 0; i < bn; ++i) { uint16_t u; memcpy(&u, bp + i * 2, 2); bh[i] = *reinterpret_cast<__nv_bfloat16*>(&u); } }
            else if (bti->dtype == "F32") { for (size_t i = 0; i < bn; ++i) { float f; memcpy(&f, bp + i * 4, 4); bh[i] = __float2bfloat16_rn(f); } }
            else return FAIL();
            if (ido_alloc_copy(&e->llm_proj.dev_bias, bh.data(), bn * sizeof(__nv_bfloat16)) != FDIT_IDO46_OK) return FAIL();
        }
        e->bf16_linears++;
    }
    if (ld.load_maybe_quant("t_embedding.mlp_in", e->t_mlp_in, 1) != FDIT_IDO46_OK) return FAIL();
    if (ld.load_maybe_quant("t_embedding.mlp_out", e->t_mlp_out, 1) != FDIT_IDO46_OK) return FAIL();
    if (ld.load_maybe_quant("adaln_proj", e->ada_proj, 1) != FDIT_IDO46_OK) return FAIL();
    if (ld.load_vec("embed_image_indicator.weight", e->emb_img) != FDIT_IDO46_OK) return FAIL();
    if (ld.load_vec("reference_latent_indicator.weight", e->ref_ind) != FDIT_IDO46_OK) return FAIL();
    if (ld.load_maybe_quant("final_layer.adaln_modulation", e->final_ada, 1) != FDIT_IDO46_OK) return FAIL();
    if (ld.load_maybe_quant("final_layer.linear", e->final_lin, 1) != FDIT_IDO46_OK) return FAIL();

    e->blocks.resize(static_cast<size_t>(kNLayers));
    fdit::prefetch_tensors_by_prefix(e->mmap_file, e->data_base_off, e->st_map, "layers.0.");
    for (int32_t li = 0; li < kNLayers; ++li) {
        if (li + 1 < kNLayers) {
            fdit::prefetch_tensors_by_prefix(e->mmap_file, e->data_base_off, e->st_map,
                                             "layers." + std::to_string(li + 1) + ".");
        }
        IdoBlock& b = e->blocks[static_cast<size_t>(li)];
        const std::string pre = "layers." + std::to_string(li) + ".";
        if (ld.load_maybe_quant((pre + "attention.qkv").c_str(), b.qkv, 0) != FDIT_IDO46_OK) return FAIL();
        if (ld.load_maybe_quant((pre + "attention.o").c_str(), b.o, 0) != FDIT_IDO46_OK) return FAIL();
        /* Load-time w1 + w3 concatenation: w13 [24576, 4608] + scale_w13 [24576]. */
        {
            const fdit::StTensorInfo* w1 = ld.find({(pre + "feed_forward.w1.weight").c_str()});
            const fdit::StTensorInfo* w3 = ld.find({(pre + "feed_forward.w3.weight").c_str()});
            if (w1 == nullptr || w3 == nullptr) return FAIL();
            const fdit::StTensorInfo* s1 = ld.find({(pre + "feed_forward.w1.weight_scale").c_str()});
            const fdit::StTensorInfo* s3 = ld.find({(pre + "feed_forward.w3.weight_scale").c_str()});
            const uint8_t* base = e->mmap_file.data + e->data_base_off;
            const bool q = (s1 != nullptr && s3 != nullptr && w1->dtype == "I8" && w3->dtype == "I8");
            if (q) {
                const size_t n1 = ld.numel(*w1), n3 = ld.numel(*w3);
                if (static_cast<size_t>(w1->end - w1->begin) != n1 || static_cast<size_t>(w3->end - w3->begin) != n3)
                    return FAIL();
                /* Zero-copy fused w1|w3 INT8 concatenation: two cudaMemcpyAsync calls straight
                 * from the mmap into ONE device buffer (no 113 MB host cat vector per layer). */
                if (cudaMalloc(&b.w13.dev_w, n1 + n3) != cudaSuccess) return FAIL();
                if (cudaMemcpyAsync(b.w13.dev_w, base + w1->begin, n1,
                                    cudaMemcpyHostToDevice, loader) != cudaSuccess) return FAIL();
                if (cudaMemcpyAsync(static_cast<int8_t*>(b.w13.dev_w) + n1, base + w3->begin, n3,
                                    cudaMemcpyHostToDevice, loader) != cudaSuccess) return FAIL();
                std::vector<float> sc(ld.numel(*s1) + ld.numel(*s3));
                const size_t c1 = ld.numel(*s1), c3 = ld.numel(*s3);
                memcpy(sc.data(), base + s1->begin, c1 * sizeof(float));
                memcpy(sc.data() + c1, base + s3->begin, c3 * sizeof(float));
                if (ido_alloc_copy(&b.w13.dev_scale, sc.data(), sc.size() * sizeof(float)) != FDIT_IDO46_OK) return FAIL();
                b.w13.N = static_cast<int32_t>(w1->shape[0] + w3->shape[0]);
                b.w13.K = static_cast<int32_t>(w1->shape[1]);
                b.w13.fmt = 1; b.w13.convrot = 1;
                e->int8_linears++; e->quantized = 1;
            } else {
                /* BF16 fallback: concat host-side. */
                const size_t n1 = ld.numel(*w1), n3 = ld.numel(*w3);
                std::vector<__nv_bfloat16> cat(n1 + n3);
                const uint8_t* p1 = base + w1->begin; const uint8_t* p3 = base + w3->begin;
                auto stage = [&](const uint8_t* p, size_t n, __nv_bfloat16* dst) {
                    for (size_t i = 0; i < n; ++i) { uint16_t u; memcpy(&u, p + i * 2, 2); dst[i] = *reinterpret_cast<__nv_bfloat16*>(&u); }
                };
                stage(p1, n1, cat.data()); stage(p3, n3, cat.data() + n1);
                if (ido_alloc_copy(&b.w13.dev_w, cat.data(), cat.size() * sizeof(__nv_bfloat16)) != FDIT_IDO46_OK) return FAIL();
                b.w13.N = static_cast<int32_t>(w1->shape[0] + w3->shape[0]);
                b.w13.K = static_cast<int32_t>(w1->shape[1]);
                b.w13.fmt = 0; b.w13.convrot = 0;
                e->bf16_linears++;
            }
        }
        if (ld.load_maybe_quant((pre + "feed_forward.w2").c_str(), b.w2, 0) != FDIT_IDO46_OK) return FAIL();
        if (ld.load_maybe_quant((pre + "adaln_modulation").c_str(), b.ada, 1) != FDIT_IDO46_OK) return FAIL();
        if (ld.load_vec((pre + "attention.norm_q.weight").c_str(), b.norm_q) != FDIT_IDO46_OK) return FAIL();
        if (ld.load_vec((pre + "attention.norm_k.weight").c_str(), b.norm_k) != FDIT_IDO46_OK) return FAIL();
        if (ld.load_vec((pre + "attention_norm1.weight").c_str(), b.n1) != FDIT_IDO46_OK) return FAIL();
        if (ld.load_vec((pre + "attention_norm2.weight").c_str(), b.n2) != FDIT_IDO46_OK) return FAIL();
        if (ld.load_vec((pre + "ffn_norm1.weight").c_str(), b.f1) != FDIT_IDO46_OK) return FAIL();
        if (ld.load_vec((pre + "ffn_norm2.weight").c_str(), b.f2) != FDIT_IDO46_OK) return FAIL();
    }

    /* 3b) Host-precomputed FP32 MRoPE inv_freq[128] = 1/pow(5e6, 2k/256) uploaded once.
     * FP64 -> FP32 exactly once on the host; the kernel only reads it (0 B stack on sm_80). */
    {
        float inv_freq_h[128];
        for (int32_t k = 0; k < 128; ++k) {
            const double denom = pow(kRopeTheta, (2.0 * static_cast<double>(k)) / 256.0);
            inv_freq_h[k] = static_cast<float>(1.0 / denom);
        }
        if (cudaMalloc(&e->d_inv_freq, 128 * sizeof(float)) != cudaSuccess) return FAIL();
        if (cudaMemcpy(e->d_inv_freq, inv_freq_h, 128 * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
            return FAIL();
    }

    /* 4) Sync the zero-copy loader stream ONCE, then Linux page-cache release of the FULL mmap'd
     * weight region and close the mapping: every tensor has already been copied to device/host
     * staging, so the pages can be discarded immediately (llm_cond_proj lives in llm_proj_host,
     * not in the mapping). */
    const bool loader_sync_ok = (cudaStreamSynchronize(loader) == cudaSuccess);
    cudaStreamDestroy(loader); loader = nullptr; /* destroy on BOTH success and error paths */
    if (!loader_sync_ok) return FAIL();
#ifdef __linux__
    ido_madvise_dontneed_range(e->mmap_file.data, 0, e->mmap_file.size);
#endif
    e->mmap_file.close_file();

    e->is_loaded = 1;
    const auto t1 = std::chrono::steady_clock::now();
    e->load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    *out_e = e;
    return FDIT_IDO46_OK;
}

FDIT_API void fdit_ideogram46_destroy(fdit_ideogram46_t* e) {
    if (e == nullptr) return;
    ido_free_all(e);
    e->mmap_file.close_file();
    delete e;
}

FDIT_API int32_t fdit_ideogram46_set_conditioning_v2(
    fdit_ideogram46_t* e,
    const float* llm_features_f32, int32_t num_txt,
    const float* ref_tokens_f32, int32_t num_ref,
    const int32_t* ref_grids_hw, int32_t num_ref_images,
    cudaStream_t stream) {
    if (e == nullptr || !e->is_loaded) return FDIT_IDO46_ERR_ARG;
    if (num_txt < 0 || num_ref < 0 || (num_txt == 0 && llm_features_f32 != nullptr) ||
        (num_ref == 0 && ref_tokens_f32 != nullptr)) return FDIT_IDO46_ERR_ARG;
    if (num_txt > 0 && llm_features_f32 == nullptr) return FDIT_IDO46_ERR_ARG;
    if (num_ref > 0 && (ref_tokens_f32 == nullptr || ref_grids_hw == nullptr || num_ref_images <= 0))
        return FDIT_IDO46_ERR_ARG;
    if (num_ref == 0 && num_ref_images != 0) return FDIT_IDO46_ERR_ARG;
    const auto t0 = std::chrono::steady_clock::now();

    const int32_t cond_len = num_txt + num_ref;
    if (cond_len <= 0) return FDIT_IDO46_ERR_ARG;

    /* Validate per-reference (gh_i, gw_i) grids and compute official Qwen-VL 3D MRoPE offsets
     * (each ref advances next_start by 1 + max(gh_i, gw_i), shifted so min == num_txt). */
    int64_t sum_ref = 0;
    for (int32_t gi = 0; gi < num_ref_images; ++gi) {
        const int32_t gh = ref_grids_hw[gi * 2 + 0];
        const int32_t gw = ref_grids_hw[gi * 2 + 1];
        if (gh <= 0 || gw <= 0) return FDIT_IDO46_ERR_ARG;
        sum_ref += static_cast<int64_t>(gh) * static_cast<int64_t>(gw);
    }
    if (sum_ref != static_cast<int64_t>(num_ref)) return FDIT_IDO46_ERR_ARG;

    e->num_ref_images = num_ref_images;
    e->ref_grid_hs.clear();
    e->ref_grid_ws.clear();
    e->ref_grid_offs.clear();
    if (num_ref > 0) {
        e->ref_grid_hs.reserve(static_cast<size_t>(num_ref_images));
        e->ref_grid_ws.reserve(static_cast<size_t>(num_ref_images));
        e->ref_grid_offs.reserve(static_cast<size_t>(num_ref_images));
        int32_t next_start = 0;
        for (int32_t gi = 0; gi < num_ref_images; ++gi) {
            const int32_t gh = ref_grids_hw[gi * 2 + 0];
            const int32_t gw = ref_grids_hw[gi * 2 + 1];
            const int32_t offset = next_start + 1;
            e->ref_grid_hs.push_back(gh);
            e->ref_grid_ws.push_back(gw);
            /* Raw min position across refs is 1 (first ref offset); shift by num_txt - 1. */
            e->ref_grid_offs.push_back(num_txt - 1 + offset);
            next_start = offset + std::max(gh, gw);
        }
    }

    /* Transient upload of llm_cond_proj.weight (490 MB BF16) — freed right after projecting! */
    if (num_txt > 0) {
        if (ido_ensure(&e->llm_proj.dev_w, &e->llm_w_cap,
                       static_cast<size_t>(e->llm_proj.N) * e->llm_proj.K * sizeof(__nv_bfloat16)) != FDIT_IDO46_OK)
            return FDIT_IDO46_ERR_OOM;
        if (cudaMemcpy(e->llm_proj.dev_w, e->llm_proj_host.data(),
                       static_cast<size_t>(e->llm_proj.N) * e->llm_proj.K * sizeof(__nv_bfloat16),
                       cudaMemcpyHostToDevice) != cudaSuccess) return FDIT_IDO46_ERR_CUDA;
    }

    if (ido_ensure(&e->d_cond, &e->cond_cap, static_cast<size_t>(cond_len) * kDim * sizeof(__nv_bfloat16)) != FDIT_IDO46_OK)
        return FDIT_IDO46_ERR_OOM;
    const size_t tmp_need_bytes = std::max(
        static_cast<size_t>(std::max(cond_len, 2 * num_txt)) * kLlmDim * sizeof(float),
        static_cast<size_t>(num_ref) * kRefCh * (sizeof(float) + sizeof(__nv_bfloat16)));
    if (ido_ensure(&e->d_tmp, &e->tmp_cap, tmp_need_bytes) != FDIT_IDO46_OK)
        return FDIT_IDO46_ERR_OOM;

    __nv_bfloat16* d_cond = static_cast<__nv_bfloat16*>(e->d_cond);

    /* Text tokens: llm_cond_norm(53248, eps=1e-6) -> llm_cond_proj(53248->4608, bias).
     * Indicators are added ONCE in the unified pass below (no duplicate add here). */
    if (num_txt > 0) {
        float* d_llm = static_cast<float*>(e->d_tmp);
        if (cudaMemcpyAsync(d_llm, llm_features_f32, static_cast<size_t>(num_txt) * kLlmDim * sizeof(float),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) return FDIT_IDO46_ERR_CUDA;
        __nv_bfloat16* d_llm_bf16 = reinterpret_cast<__nv_bfloat16*>(
            reinterpret_cast<char*>(e->d_tmp) + static_cast<size_t>(num_txt) * kLlmDim * sizeof(float));
        ido_rmsnorm_f32_to_bf16_kernel<<<num_txt, 256, 0, stream>>>(
            d_llm, d_llm_bf16, static_cast<const __nv_bfloat16*>(e->llm_norm.dev_w),
            num_txt, kLlmDim, kCondEps);
        if (fdit_bf16_gemm_bf16(e->lt, d_llm_bf16, e->llm_proj.dev_w, d_cond,
                                e->lt_ws, kLtWsBytes, num_txt, e->llm_proj.N, e->llm_proj.K,
                                stream) != cudaSuccess) return FDIT_IDO46_ERR_CUDA;
        {
            const int32_t N8 = kDim / 8;
            dim3 grid((N8 + 255) / 256, num_txt);
            ido_bias_add_kernel<<<grid, 256, 0, stream>>>(
                reinterpret_cast<uint4*>(d_cond), static_cast<const uint4*>(e->llm_proj.dev_bias), num_txt, N8);
        }
    }

    /* Ref tokens: device F32 -> BF16 conversion into disjoint d_tmp tail -> ref_latent_proj(512->4608, bias). */
    if (num_ref > 0) {
        const int64_t rn = static_cast<int64_t>(num_ref) * kRefCh;
        float* d_ref_f32 = static_cast<float*>(e->d_tmp);
        __nv_bfloat16* d_ref_bf16 = reinterpret_cast<__nv_bfloat16*>(
            reinterpret_cast<char*>(e->d_tmp) + static_cast<size_t>(rn) * sizeof(float));
        if (cudaMemcpyAsync(d_ref_f32, ref_tokens_f32, static_cast<size_t>(rn) * sizeof(float),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) return FDIT_IDO46_ERR_CUDA;
        ido_f32_to_bf16_kernel<<<static_cast<uint32_t>((rn + 255) / 256), 256, 0, stream>>>(
            d_ref_f32, d_ref_bf16, rn);
        __nv_bfloat16* d_ref_out = d_cond + static_cast<size_t>(num_txt) * kDim;
        if (ido_bf16_gemm(e, d_ref_bf16, e->ref_proj, d_ref_out, num_ref, stream) != FDIT_IDO46_OK)
            return FDIT_IDO46_ERR_CUDA;
        ido_bias_add(e, e->ref_proj, d_ref_out, num_ref, stream);
    }

    /* Indicator embeddings: text rows get emb_img[0] + ref_ind[0]; ref rows get emb_img[0] + ref_ind[1]. */
    {
        const int32_t N8 = kDim / 8;
        std::vector<int32_t> img_idx(static_cast<size_t>(cond_len), 0);
        std::vector<int32_t> ref_idx(static_cast<size_t>(cond_len), 0);
        for (int32_t i = num_txt; i < cond_len; ++i) ref_idx[i] = 1;
        if (ido_ensure(&e->d_idx, &e->idx_cap, static_cast<size_t>(cond_len) * 2 * sizeof(int32_t)) != FDIT_IDO46_OK)
            return FDIT_IDO46_ERR_OOM;
        if (cudaMemcpy(e->d_idx, img_idx.data(), static_cast<size_t>(cond_len) * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess)
            return FDIT_IDO46_ERR_CUDA;
        if (cudaMemcpy(static_cast<int32_t*>(e->d_idx) + cond_len, ref_idx.data(), static_cast<size_t>(cond_len) * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess)
            return FDIT_IDO46_ERR_CUDA;
        ido_indicator_add_kernel<<<dim3((N8 + 255) / 256, cond_len), 256, 0, stream>>>(
            reinterpret_cast<uint4*>(d_cond), static_cast<const uint4*>(e->emb_img.dev_w),
            static_cast<const uint4*>(e->ref_ind.dev_w),
            static_cast<const int32_t*>(e->d_idx), static_cast<const int32_t*>(e->d_idx) + cond_len,
            cond_len, N8);
    }

    /* Free the transient llm_cond_proj upload right after projecting! */
    if (e->llm_proj.dev_w != nullptr) { cudaFree(e->llm_proj.dev_w); e->llm_proj.dev_w = nullptr; e->llm_w_cap = 0; }

    e->num_txt = num_txt; e->num_ref = num_ref; e->cond_len = cond_len;
    /* Invalidate the d_pos / d_idx geometry cache: conditioning changed. */
    e->cached_grid_h = -1; e->cached_grid_w = -1; e->cached_cond_len = -1;
    e->cached_num_txt = -1; e->cached_ref_count = -1;
    if (cudaStreamSynchronize(stream) != cudaSuccess) return FDIT_IDO46_ERR_CUDA;
    const auto t1 = std::chrono::steady_clock::now();
    e->cond_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return FDIT_IDO46_OK;
}

FDIT_API int32_t fdit_ideogram46_set_conditioning(
    fdit_ideogram46_t* e,
    const float* llm_features_f32, int32_t num_txt,
    const float* ref_tokens_f32, int32_t num_ref,
    int32_t ref_grid_h, int32_t ref_grid_w, int32_t num_ref_images,
    cudaStream_t stream) {
    if (num_ref > 0) {
        if (ref_grid_h <= 0 || ref_grid_w <= 0 || num_ref_images <= 0 ||
            num_ref != num_ref_images * ref_grid_h * ref_grid_w)
            return FDIT_IDO46_ERR_ARG;
        std::vector<int32_t> grids_hw(static_cast<size_t>(num_ref_images) * 2);
        for (int32_t gi = 0; gi < num_ref_images; ++gi) {
            grids_hw[static_cast<size_t>(gi) * 2 + 0] = ref_grid_h;
            grids_hw[static_cast<size_t>(gi) * 2 + 1] = ref_grid_w;
        }
        return fdit_ideogram46_set_conditioning_v2(
            e, llm_features_f32, num_txt, ref_tokens_f32, num_ref,
            grids_hw.data(), num_ref_images, stream);
    }
    return fdit_ideogram46_set_conditioning_v2(
        e, llm_features_f32, num_txt, nullptr, 0, nullptr, 0, stream);
}

FDIT_API int32_t fdit_ideogram46_forward_f32(
    fdit_ideogram46_t* e,
    const float* z_img_f32, int32_t grid_h, int32_t grid_w,
    float t,
    float* out_v_f32,
    cudaStream_t stream) {
    if (e == nullptr || !e->is_loaded) return FDIT_IDO46_ERR_ARG;
    if (z_img_f32 == nullptr || out_v_f32 == nullptr) return FDIT_IDO46_ERR_ARG;
    if (grid_h <= 0 || grid_w <= 0) return FDIT_IDO46_ERR_ARG;
    if (e->cond_len <= 0) return FDIT_IDO46_ERR_ARG;
    const auto t0 = std::chrono::steady_clock::now();
    const int32_t num_img = grid_h * grid_w;

    /* Host latent in / host velocity out: explicit H2D + D2H with sizeof (never kernel-side!). */
    if (ido_ensure(&e->d_zimg, &e->zimg_cap, static_cast<size_t>(num_img) * kInCh * sizeof(float)) != FDIT_IDO46_OK)
        return FDIT_IDO46_ERR_OOM;
    if (ido_ensure(&e->d_vout, &e->vout_cap, static_cast<size_t>(num_img) * kInCh * sizeof(float)) != FDIT_IDO46_OK)
        return FDIT_IDO46_ERR_OOM;
    if (cudaMemcpy(e->d_zimg, z_img_f32, static_cast<size_t>(num_img) * kInCh * sizeof(float),
                   cudaMemcpyHostToDevice) != cudaSuccess) return FDIT_IDO46_ERR_CUDA;

    const int32_t rc = ido_forward_impl(e, static_cast<const float*>(e->d_zimg), grid_h, grid_w,
                                        t, static_cast<float*>(e->d_vout), stream, true);
    if (rc == FDIT_IDO46_OK) {
        if (cudaMemcpy(out_v_f32, e->d_vout, static_cast<size_t>(num_img) * kInCh * sizeof(float),
                       cudaMemcpyDeviceToHost) != cudaSuccess) return FDIT_IDO46_ERR_CUDA;
    }
    const auto t1 = std::chrono::steady_clock::now();
    e->fwd_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return rc;
}

FDIT_API int32_t fdit_ideogram46_sample_ex_f32(
    fdit_ideogram46_t* e,
    const float* z_init_f32, int32_t grid_h, int32_t grid_w,
    uint32_t seed,
    int32_t sampler_mode,
    float* out_z_f32,
    cudaStream_t stream) {
    if (e == nullptr || !e->is_loaded) return FDIT_IDO46_ERR_ARG;
    if (out_z_f32 == nullptr) return FDIT_IDO46_ERR_ARG;
    if (grid_h <= 0 || grid_w <= 0) return FDIT_IDO46_ERR_ARG;
    if (e->cond_len <= 0) return FDIT_IDO46_ERR_ARG;

    bool use_ab2 = false;
    if (sampler_mode == FDIT_IDO46_SAMPLER_AUTO) {
        const char* ab2_env = getenv("FDIT_IDEO46_SAMPLER_AB2");
        use_ab2 = (ab2_env != nullptr && ab2_env[0] == '1');
    } else if (sampler_mode == FDIT_IDO46_SAMPLER_EULER) {
        use_ab2 = false;
    } else if (sampler_mode == FDIT_IDO46_SAMPLER_AB2) {
        use_ab2 = true;
    } else {
        return FDIT_IDO46_ERR_ARG;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const int32_t num_img = grid_h * grid_w;
    const int64_t n = static_cast<int64_t>(num_img) * kInCh;

    /* V4_6_TURBO_12 schedule. */
    std::vector<float> t_steps(static_cast<size_t>(e->steps) + 1);
    int32_t rc = fdit_ideogram46_build_schedule_f32(grid_w * 16, grid_h * 16, e->steps,
                                                    e->mu, e->std_dev, e->alpha, t_steps.data());
    if (rc != FDIT_IDO46_OK) return rc;

    if (ido_ensure(&e->d_zimg, &e->zimg_cap, static_cast<size_t>(n) * sizeof(float)) != FDIT_IDO46_OK)
        return FDIT_IDO46_ERR_OOM;
    if (ido_ensure(&e->d_vout, &e->vout_cap, static_cast<size_t>(n) * sizeof(float)) != FDIT_IDO46_OK)
        return FDIT_IDO46_ERR_OOM;
    if (use_ab2 && e->steps > 2) {
        if (ido_ensure(&e->d_vprev, &e->vprev_cap, static_cast<size_t>(n) * sizeof(float)) != FDIT_IDO46_OK)
            return FDIT_IDO46_ERR_OOM;
    }

    /* Initial latent: caller-provided or seeded Gaussian noise. */
    if (z_init_f32 != nullptr) {
        if (cudaMemcpy(e->d_zimg, z_init_f32, static_cast<size_t>(n) * sizeof(float),
                       cudaMemcpyHostToDevice) != cudaSuccess) return FDIT_IDO46_ERR_CUDA;
    } else {
        std::vector<float> noise(static_cast<size_t>(n));
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (auto& v : noise) v = nd(rng);
        if (cudaMemcpy(e->d_zimg, noise.data(), static_cast<size_t>(n) * sizeof(float),
                       cudaMemcpyHostToDevice) != cudaSuccess) return FDIT_IDO46_ERR_CUDA;
    }

    /* Integrate k = steps down to 1:
     *   - k == steps (first step) and k == 1 (final tiny step) always run exact Euler z += dt_k * v_k
     *   - 1 < k < steps runs damped 2nd-order Adams-Bashforth multistep when use_ab2 is true. */
    float* v_cur = static_cast<float*>(e->d_vout);
    float* v_prev = static_cast<float*>(e->d_vprev);
    float dt_prev = 0.0f;
    bool has_v_prev = false;
    const uint32_t step_blocks = static_cast<uint32_t>((n + 255) / 256);

    for (int32_t k = e->steps; k >= 1; --k) {
        const float t_val = t_steps[static_cast<size_t>(k)];
        const float s_val = t_steps[static_cast<size_t>(k) - 1];
        rc = ido_forward_impl(e, static_cast<const float*>(e->d_zimg), grid_h, grid_w,
                              t_val, v_cur, stream, false);
        if (rc != FDIT_IDO46_OK) return rc;
        const float dt_k = s_val - t_val;
        if (use_ab2 && has_v_prev && k < e->steps && k > 1 && std::fabs(dt_prev) >= 1e-12f) {
            const double r_raw = static_cast<double>(dt_k) / static_cast<double>(dt_prev);
            const double r = std::min(std::max(r_raw, 0.0), 1.5);
            const double w = 0.5 * 0.65 * r; /* damp = 0.65 */
            const float c_cur = static_cast<float>(static_cast<double>(dt_k) * (1.0 + w));
            const float c_prev = static_cast<float>(static_cast<double>(dt_k) * (-w));
            ido_ab2_step_kernel<<<step_blocks, 256, 0, stream>>>(
                static_cast<float*>(e->d_zimg), v_cur, v_prev, c_cur, c_prev, n);
        } else {
            ido_euler_step_kernel<<<step_blocks, 256, 0, stream>>>(
                static_cast<float*>(e->d_zimg), v_cur, dt_k, n);
        }
        if (use_ab2 && e->steps > 2 && k > 1) {
            std::swap(v_cur, v_prev);
            dt_prev = dt_k;
            has_v_prev = true;
        }
    }

    /* ONE synchronization after all integration steps (forward_impl no longer syncs per step). */
    if (cudaStreamSynchronize(stream) != cudaSuccess) return FDIT_IDO46_ERR_CUDA;

    if (cudaMemcpy(out_z_f32, e->d_zimg, static_cast<size_t>(n) * sizeof(float),
                   cudaMemcpyDeviceToHost) != cudaSuccess) return FDIT_IDO46_ERR_CUDA;
    const auto t1 = std::chrono::steady_clock::now();
    e->sample_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return FDIT_IDO46_OK;
}

FDIT_API int32_t fdit_ideogram46_sample_f32(
    fdit_ideogram46_t* e,
    const float* z_init_f32, int32_t grid_h, int32_t grid_w,
    uint32_t seed,
    float* out_z_f32,
    cudaStream_t stream) {
    return fdit_ideogram46_sample_ex_f32(
        e, z_init_f32, grid_h, grid_w, seed, FDIT_IDO46_SAMPLER_AUTO, out_z_f32, stream);
}

FDIT_API int32_t fdit_ideogram46_get_stats(const fdit_ideogram46_t* e, FditIdeogram46Stats* out_stats) {
    if (e == nullptr || out_stats == nullptr) return FDIT_IDO46_ERR_ARG;
    out_stats->load_ms = e->load_ms;
    out_stats->fwd_ms = e->fwd_ms;
    out_stats->sample_ms = e->sample_ms;
    out_stats->cond_ms = e->cond_ms;
    auto lin_bytes = [](const IdoLinear& l) -> size_t {
        size_t b = 0;
        if (l.fmt == 1 && l.convrot && l.dev_scale != nullptr) {
            b = static_cast<size_t>(l.N) * static_cast<size_t>(l.K) + static_cast<size_t>(l.N) * sizeof(float);
        } else if (l.dev_w != nullptr) {
            b = static_cast<size_t>(l.N) * static_cast<size_t>(l.K) * sizeof(__nv_bfloat16);
        }
        if (l.dev_bias != nullptr) b += static_cast<size_t>(l.N) * sizeof(__nv_bfloat16);
        return b;
    };
    size_t wb = lin_bytes(e->input_proj) + lin_bytes(e->ref_proj) + lin_bytes(e->llm_norm) +
                lin_bytes(e->llm_proj) + lin_bytes(e->t_mlp_in) + lin_bytes(e->t_mlp_out) +
                lin_bytes(e->ada_proj) + lin_bytes(e->emb_img) + lin_bytes(e->ref_ind) +
                lin_bytes(e->final_ada) + lin_bytes(e->final_lin);
    for (const auto& b : e->blocks) {
        wb += lin_bytes(b.qkv) + lin_bytes(b.o) + lin_bytes(b.w13) + lin_bytes(b.w2) + lin_bytes(b.ada) +
              lin_bytes(b.norm_q) + lin_bytes(b.norm_k) + lin_bytes(b.n1) + lin_bytes(b.n2) +
              lin_bytes(b.f1) + lin_bytes(b.f2);
    }
    out_stats->weights_vram_bytes = wb;
    out_stats->scratch_vram_bytes = e->cond_cap + e->seq_cap + e->tmp_cap +
        e->qkv_cap + e->attn_cap + e->pos_cap + e->idx_cap + e->mod_cap + e->adaln_cap + e->temb_cap +
        e->xq_cap + e->xsc_cap + e->i32_cap + e->zimg_cap + e->vout_cap + e->vprev_cap + e->fin_cap + e->finb_cap +
        e->sage_qk_cap + e->sage_meta_cap + kLtWsBytes;
    out_stats->num_layers = kNLayers;
    out_stats->num_heads = kNHeads;
    out_stats->head_dim = kHeadDim;
    out_stats->emb_dim = kDim;
    out_stats->int8_linears = e->int8_linears;
    out_stats->bf16_linears = e->bf16_linears;
    out_stats->quantized = e->quantized;
    out_stats->is_loaded = e->is_loaded;
    return FDIT_IDO46_OK;
}

/* ------------------------------------------------------------------ */
/* Snapback: exact diff_snapback semantics in clean C++17 (zero OpenCV). */
/* ------------------------------------------------------------------ */

namespace {

/* Separable Gaussian blur on a [w*h] F32 plane (reflect-101 boundary like cv2.BORDER_DEFAULT
 * approximated by clamp-to-edge; sigma<=0 skips). */
void snapback_gaussian_blur(std::vector<float>& d, int32_t w, int32_t h, float sigma) {
    if (sigma <= 0.0f || w <= 0 || h <= 0) return;
    const int32_t rad = std::max(1, static_cast<int32_t>(ceil(sigma * 3.0f)));
    std::vector<float> ker(2 * rad + 1);
    double sum = 0.0;
    for (int32_t i = -rad; i <= rad; ++i) { const double v = exp(-0.5 * (double(i)*double(i)) / double(sigma*sigma)); ker[i + rad] = (float)v; sum += v; }
    for (auto& v : ker) v /= (float)sum;
    std::vector<float> tmp(static_cast<size_t>(w) * h);
    /* Horizontal. */
    for (int32_t y = 0; y < h; ++y) {
        const float* row = d.data() + static_cast<size_t>(y) * w;
        float* outp = tmp.data() + static_cast<size_t>(y) * w;
        for (int32_t x = 0; x < w; ++x) {
            float acc = 0.0f;
            for (int32_t i = -rad; i <= rad; ++i) {
                int32_t xx = x + i;
                xx = std::min(std::max(xx, 0), w - 1);
                acc += ker[i + rad] * row[xx];
            }
            outp[x] = acc;
        }
    }
    /* Vertical. */
    for (int32_t x = 0; x < w; ++x) {
        for (int32_t y = 0; y < h; ++y) {
            float acc = 0.0f;
            for (int32_t i = -rad; i <= rad; ++i) {
                int32_t yy = y + i;
                yy = std::min(std::max(yy, 0), h - 1);
                acc += ker[i + rad] * tmp[static_cast<size_t>(yy) * w + x];
            }
            d[static_cast<size_t>(y) * w + x] = acc;
        }
    }
}

/* Felzenszwalb-Huttenlocher exact O(N) L2 Euclidean distance transform: distance from each
 * pixel to the nearest CORE pixel (seed f = core ? 0 : INF, matching cv2.distanceTransform(1-core)).
 * Parabola lower envelope stores int32 vertex indices v[max(w,h)]; the column pass uses a
 * separate col_out(h) buffer so rows and columns never alias. */
void snapback_edt_felzenszwalb(const std::vector<uint8_t>& core, int32_t w, int32_t h, std::vector<float>& dist) {
    const int64_t n = static_cast<int64_t>(w) * h;
    std::vector<double> f(static_cast<size_t>(n)), d2(static_cast<size_t>(n));
    const double INF = 1e300;
    for (int64_t i = 0; i < n; ++i) f[i] = (core[i] != 0u) ? 0.0 : INF;
    /* 1D transforms along rows then columns; int32 parabola vertex indices, max(w,h) slots. */
    const int32_t max_len = std::max(w, h);
    std::vector<int32_t> v(max_len);
    std::vector<double> z(max_len + 1);
    auto dt1d = [&](double* out, const double* inp, int32_t len) {
        int32_t k = 0;
        v[0] = 0; z[0] = -INF; z[1] = INF;
        for (int32_t q = 1; q < len; ++q) {
            double s = ((inp[q] + double(q)*double(q)) - (inp[v[k]] + double(v[k])*double(v[k]))) /
                       (2.0 * double(q - v[k]));
            while (s <= z[k]) {
                --k;
                s = ((inp[q] + double(q)*double(q)) - (inp[v[k]] + double(v[k])*double(v[k]))) /
                    (2.0 * double(q - v[k]));
            }
            ++k; v[k] = q; z[k] = s; z[k+1] = INF;
        }
        k = 0;
        for (int32_t q = 0; q < len; ++q) {
            while (z[k+1] < double(q)) ++k;
            const int32_t dk = q - v[k];
            out[q] = double(dk) * double(dk) + inp[v[k]];
        }
    };
    for (int32_t y = 0; y < h; ++y) dt1d(d2.data() + static_cast<size_t>(y) * w, f.data() + static_cast<size_t>(y) * w, w);
    /* Column pass through a SEPARATE col_out(h) buffer (no row/col aliasing). */
    std::vector<double> col_in(h), col_out(h);
    for (int32_t x = 0; x < w; ++x) {
        for (int32_t y = 0; y < h; ++y) col_in[y] = d2[static_cast<size_t>(y) * w + x];
        dt1d(col_out.data(), col_in.data(), h);
        for (int32_t y = 0; y < h; ++y) d2[static_cast<size_t>(y) * w + x] = col_out[y];
    }
    dist.assign(static_cast<size_t>(n), 0.0f);
    for (int64_t i = 0; i < n; ++i) dist[i] = static_cast<float>(sqrt(std::max(d2[i], 0.0)));
}

/* sRGB <-> CIE-Lab (D65) matching cv2.COLOR_RGB2LAB / cv2.COLOR_LAB2RGB. */
void snapback_srgb_to_lab(float r, float g, float b, float& L, float& A, float& B) {
    auto lin = [](float c) { return (c <= 0.04045f) ? c / 12.92f : powf((c + 0.055f) / 1.055f, 2.4f); };
    const float rl = lin(r), gl = lin(g), bl = lin(b);
    float x = (0.4124564f*rl + 0.3575761f*gl + 0.1804375f*bl) / 0.95047f;
    float y = (0.2126729f*rl + 0.7151522f*gl + 0.0721750f*bl);
    float z = (0.0193339f*rl + 0.1191920f*gl + 0.9503041f*bl) / 1.08883f;
    auto f = [](float t) { return (t > 0.008856f) ? cbrtf(t) : (7.787f * t + 16.0f / 116.0f); };
    const float fx = f(x), fy = f(y), fz = f(z);
    L = 116.0f * fy - 16.0f; A = 500.0f * (fx - fy); B = 200.0f * (fy - fz);
}

void snapback_lab_to_srgb(float L, float A, float B, float& r, float& g, float& b) {
    const float fy = (L + 16.0f) / 116.0f, fx = fy + A / 500.0f, fz = fy - B / 200.0f;
    auto finv = [](float t) { const float t3 = t*t*t; return (t3 > 0.008856f) ? t3 : (t - 16.0f/116.0f) / 7.787f; };
    const float x = finv(fx) * 0.95047f, y = finv(fy), z = finv(fz) * 1.08883f;
    float rl =  3.2404542f*x - 1.5371385f*y - 0.4985314f*z;
    float gl = -0.9692660f*x + 1.8760108f*y + 0.0415560f*z;
    float bl =  0.0556434f*x - 0.2040259f*y + 1.0572252f*z;
    auto gam = [](float c) { c = std::min(std::max(c, 0.0f), 1.0f); return (c <= 0.0031308f) ? 12.92f*c : 1.055f*powf(c, 1.0f/2.4f) - 0.055f; };
    r = gam(rl); g = gam(gl); b = gam(bl);
}

} /* anonymous namespace */

/* Direct launch of the engine's D=256 Pure-PTX BF16 m16n8k16 Split-D FlashAttention-2 kernel.
 * qkv_bf16: device [L, 3*H*256] row-major ([q|k|v] per row); out_bf16: device [L, H*256].
 * Exposed for unit parity verification against the FP32 reference (cos >= 0.9999). */
FDIT_API int32_t fdit_ideogram46_attn_d256_bf16(
    const void* qkv_bf16, void* out_bf16, int32_t L, int32_t H, cudaStream_t stream) {
    if (qkv_bf16 == nullptr || out_bf16 == nullptr) return FDIT_IDO46_ERR_ARG;
    if (L <= 0 || H <= 0 || H > 65535) return FDIT_IDO46_ERR_ARG;
    if ((reinterpret_cast<uintptr_t>(qkv_bf16) & 15u) != 0u) return FDIT_IDO46_ERR_ARG;
    if (!ido_sol_legacy() && !ido_force_bf16_attn() && ido_force_sage_attn()) {
        /* Hybrid SageAttention-2 path with temporary device buffers — allocated & freed cleanly
         * before returning (0 B VRAM leak); every alloc error-checked via ido_ensure. */
        void* tqk = nullptr; size_t tqk_cap = 0;
        void* tmeta = nullptr; size_t tmeta_cap = 0;
        const int32_t src = ido_sage_attention(qkv_bf16, out_bf16, L, H, stream,
                                               &tqk, &tqk_cap, &tmeta, &tmeta_cap);
        /* Drain the caller's stream BEFORE freeing the temporary sage buffers so no in-flight
         * kernel can race the cudaFree (async free race). */
        (void)cudaStreamSynchronize(stream);
        if (tqk != nullptr) cudaFree(tqk);
        if (tmeta != nullptr) cudaFree(tmeta);
        return src;
    }
    if (!ido_sol_legacy()) {
        ido_ensure_fa2_sol_carveout();
        dim3 sgrid((L + 63) / 64, static_cast<uint32_t>(H));
        ido_fa2_d256_sol_kernel<<<sgrid, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(qkv_bf16), static_cast<__nv_bfloat16*>(out_bf16), L, H);
    } else {
        dim3 grid((L + 15) / 16, static_cast<uint32_t>(H));
        ido_fa2_d256_kernel<<<grid, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(qkv_bf16), static_cast<__nv_bfloat16*>(out_bf16), L, H);
    }
    return (cudaGetLastError() == cudaSuccess) ? FDIT_IDO46_OK : FDIT_IDO46_ERR_CUDA;
}

FDIT_API int32_t fdit_ideogram46_snapback_ex_rgb8(
    const uint8_t* out_rgb8, const uint8_t* ref_rgb8,
    const uint8_t* mask_u8, const uint8_t* change_ref_rgb8,
    int32_t width, int32_t height,
    float change_thr, float blur_sigma, float feather_px, int32_t shade_match,
    uint8_t* dst_rgb8) {
    if (out_rgb8 == nullptr || ref_rgb8 == nullptr || dst_rgb8 == nullptr) return FDIT_IDO46_ERR_ARG;
    if (width <= 0 || height <= 0) return FDIT_IDO46_ERR_ARG;
    const int64_t n = static_cast<int64_t>(width) * height;
    const uint8_t* cref = (change_ref_rgb8 != nullptr) ? change_ref_rgb8 : ref_rgb8;

    /* Copy ref_rgb8 defensively in case dst_rgb8 aliases out_rgb8 or ref_rgb8. */
    std::vector<uint8_t> ref_copy(ref_rgb8, ref_rgb8 + n * 3);

    /* d = mean abs diff over RGB against change_reference (defaults to reference). */
    std::vector<float> d(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        const float o0 = out_rgb8[i*3+0], o1 = out_rgb8[i*3+1], o2 = out_rgb8[i*3+2];
        const float r0 = cref[i*3+0],     r1 = cref[i*3+1],     r2 = cref[i*3+2];
        d[i] = (fabsf(o0-r0) + fabsf(o1-r1) + fabsf(o2-r2)) / 3.0f;
    }
    snapback_gaussian_blur(d, width, height, blur_sigma);

    /* core = (d >= change_thr) | (mask > 127). */
    std::vector<uint8_t> core(static_cast<size_t>(n), 0u);
    for (int64_t i = 0; i < n; ++i) {
        const bool m_on = (mask_u8 != nullptr) && (mask_u8[i] > 127u);
        core[i] = (d[i] >= change_thr || m_on) ? 1u : 0u;
    }

    /* Feather alpha via exact O(N) EDT (distance to nearest core pixel) + smoothstep. */
    std::vector<float> a(static_cast<size_t>(n), 0.0f);
    std::vector<float> dist;
    if (feather_px > 0.0f || shade_match) {
        snapback_edt_felzenszwalb(core, width, height, dist);
    }
    if (feather_px > 0.0f) {
        for (int64_t i = 0; i < n; ++i) {
            float av = 1.0f - dist[i] / feather_px;
            av = std::min(std::max(av, 0.0f), 1.0f);
            a[i] = av * av * (3.0f - 2.0f * av);
        }
    } else {
        for (int64_t i = 0; i < n; ++i) a[i] = static_cast<float>(core[i]);
    }

    /* Optional ring CIE-Lab mean shade shift against ref_copy. */
    std::vector<float> out_f(static_cast<size_t>(n) * 3);
    for (int64_t i = 0; i < n * 3; ++i) out_f[i] = static_cast<float>(out_rgb8[i]);
    if (shade_match) {
        int64_t core_count = 0;
        for (int64_t i = 0; i < n; ++i) core_count += core[i];
        if (core_count > 0) {
            const float ring_rad = std::max(1.0f, roundf(feather_px));
            std::vector<uint8_t> ring(static_cast<size_t>(n), 0u);
            for (int64_t i = 0; i < n; ++i) {
                ring[i] = (!core[i] && dist[i] <= ring_rad) ? 1u : 0u;
            }
            int64_t ring_count = 0;
            for (int64_t i = 0; i < n; ++i) ring_count += ring[i];
            if (ring_count > 50) {
                double mo[3] = {0,0,0}, mr[3] = {0,0,0};
                for (int64_t i = 0; i < n; ++i) {
                    if (!ring[i]) continue;
                    float L, A, B;
                    snapback_srgb_to_lab(out_f[i*3]/255.0f, out_f[i*3+1]/255.0f, out_f[i*3+2]/255.0f, L, A, B);
                    mo[0] += L; mo[1] += A; mo[2] += B;
                    snapback_srgb_to_lab(ref_copy[i*3]/255.0f, ref_copy[i*3+1]/255.0f, ref_copy[i*3+2]/255.0f, L, A, B);
                    mr[0] += L; mr[1] += A; mr[2] += B;
                }
                const double inv = 1.0 / double(ring_count);
                const double sh[3] = {mr[0]*inv - mo[0]*inv, mr[1]*inv - mo[1]*inv, mr[2]*inv - mo[2]*inv};
                for (int64_t i = 0; i < n; ++i) {
                    float L, A, B;
                    snapback_srgb_to_lab(out_f[i*3]/255.0f, out_f[i*3+1]/255.0f, out_f[i*3+2]/255.0f, L, A, B);
                    L += (float)sh[0]; A += (float)sh[1]; B += (float)sh[2];
                    float r, g, b;
                    snapback_lab_to_srgb(L, A, B, r, g, b);
                    out_f[i*3] = r * 255.0f; out_f[i*3+1] = g * 255.0f; out_f[i*3+2] = b * 255.0f;
                }
            }
        }
    }

    /* Blend dst = ref*(1-a) + out*a, clip + round to uint8. */
    for (int64_t i = 0; i < n; ++i) {
        const float av = a[i];
        for (int32_t c = 0; c < 3; ++c) {
            const float v = ref_copy[i*3+c] * (1.0f - av) + out_f[i*3+c] * av;
            dst_rgb8[i*3+c] = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, roundf(v))));
        }
    }
    return FDIT_IDO46_OK;
}

FDIT_API int32_t fdit_ideogram46_snapback_rgb8(
    const uint8_t* out_rgb8, const uint8_t* ref_rgb8,
    int32_t width, int32_t height,
    float change_thr, float blur_sigma, float feather_px, int32_t shade_match,
    uint8_t* dst_rgb8) {
    return fdit_ideogram46_snapback_ex_rgb8(
        out_rgb8, ref_rgb8, nullptr, nullptr, width, height,
        change_thr, blur_sigma, feather_px, shade_match, dst_rgb8);
}