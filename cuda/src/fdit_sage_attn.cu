/*
 * Ferrite-DiT Phase C v2 — High-Speed Native C++/CUDA INT8 SageAttention FlashAttention-2
 * (Br=128, Bc=64, 8 warps, XOR-swizzled SMEM, 2-stage cp.async.cg, ldmatrix.x4 / x4.trans,
 *  mma.sync.aligned.m16n8k32.s8 QK^T + K-mean smoothing + FP16-inner/FP32-outer PV
 *  + fast ex2.approx.ftz + optional Sol-Attn pooled coarse block-skip tau!)
 * AND bit-exact W4A8/W6A8 Weight Unpack.
 *
 * Dual-arch sm_86 (RTX 3060 8/12GB) + sm_120 (RTX 5060 Ti 16GB), zero external deps,
 * Windows (MSVC/clang-cl .dll) & Linux (GCC/Clang .so) clean.
 */
#include "ferrite_dit_api.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <cstdlib>
#include <atomic>

/* K-16a: internal C++ helpers shared with fdit_flux3_engine.cpp via namespace fdit_detail.
 * Hidden visibility keeps them out of the FDIT_API export table (exactly 50 fdit_* exports). */
#if defined(__GNUC__) || defined(__clang__)
#define FDIT_DETAIL_HIDDEN __attribute__((visibility("hidden")))
#else
#define FDIT_DETAIL_HIDDEN
#endif

namespace {

constexpr int kSG_Br = 128;
constexpr int kSG_Bc = 64;
constexpr int kSG_D  = 128;

/* Wave FD-W12a: SageAttention-2++ 2x-rate FP8-PV constants.
 * S_P=64 scales the softmax probabilities into the e4m3 domain; S_V=4 bounds |vs|<=~4 so the
 * FP16 MMA accumulator obeys |o| <= 64 * l_max(~70 after the l>64 m-shift guard) * 4.25 < 32768
 * for ALL N (NEVER scale P*448 AND V*448 together: 448*448=200704 overflows FP16's 65504!). */
constexpr float kSageFP8PScale = 64.0f;
constexpr float kVMinInit = 3.402823466e+38F;   /* +FLT_MAX: partial_v_min empty-chunk sentinel */
constexpr float kVMaxInit = -3.402823466e+38F;  /* -FLT_MAX: partial_v_max_ch empty-chunk sentinel */

static __device__ __forceinline__ int swz8(int r, int c16) {
    /* For 128 B/row (8 uint4) or 256 B/row (16 uint4): XOR with r&7 eliminates all bank conflicts! */
    return c16 ^ (r & 7);
}

/* Wave FD-W12a: FP8 V-tile swizzle for 64 B/row (4 uint4) channel-major s_v rows and the
 * matching v_fp8[H,n_kt,128,64] transpose-store / cp.async staging. */
static __device__ __forceinline__ int swz4(int r, int c) {
    return c ^ ((r >> 1) & 3);
}

/* Wave FD-W12a: intra-16-row permutation for FP8-PV token storage. sage_compute_qk_softmax packs
 * the per-thread owned softmax columns {tig*2,tig*2+1} U {8+tig*2,8+tig*2+1} straight into the
 * m16n8k32 e4m3 A-fragment registers (ZERO shuffles), which presents hardware-k h the logical
 * column M(h)=[0,1,8,9,2,3,10,11,4,5,12,13,6,7,14,15]; storing V row r at perm16(r) makes the
 * NON-transposed ldmatrix B-side read back exactly M(h), so the product is exact. */
static __device__ __forceinline__ int perm16(int k) {
    return (k & ~15) | ((k & 6) << 1) | ((k & 8) >> 2) | (k & 1);
}

static __device__ __forceinline__ float warp_sum_f(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

static __device__ __forceinline__ float warp_max_f(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

/* K-16a: exact copy of RopeOmegaLut / rope_omega_at from fdit_flux3_ops.cu so the fused
 * RoPE kernel is 0-ULP identical to fdit_qknorm_rope_4d_qkv_bf16. Compile-time 16-way switch
 * keeps all 16 host FP64 omegas in scalar registers (STACK:0 LOCAL:0). */
struct SageRopeOmegaLut {
    float om[16];
};

__device__ __forceinline__ float sage_rope_omega_at(const SageRopeOmegaLut& lut, int32_t idx) {
    switch (idx) {
        case 0:  return lut.om[0];
        case 1:  return lut.om[1];
        case 2:  return lut.om[2];
        case 3:  return lut.om[3];
        case 4:  return lut.om[4];
        case 5:  return lut.om[5];
        case 6:  return lut.om[6];
        case 7:  return lut.om[7];
        case 8:  return lut.om[8];
        case 9:  return lut.om[9];
        case 10: return lut.om[10];
        case 11: return lut.om[11];
        case 12: return lut.om[12];
        case 13: return lut.om[13];
        case 14: return lut.om[14];
        default: return lut.om[15];
    }
}

static __device__ __forceinline__ float fast_exp2f(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    return exp2f(x);
#endif
}

static __device__ __forceinline__ int8_t q_i8(float v, float inv_s) {
    float x = v * inv_s;
    if (!isfinite(x)) return 0;
    x = fminf(fmaxf(rintf(x), -127.0f), 127.0f);
    return static_cast<int8_t>(static_cast<int>(x));
}

template <int kOff>
static __device__ __forceinline__ void cp_async_cg_16_off(uint32_t smem_addr, const void* gmem_base) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.cg.shared.global.L2::128B [%0 + %2], [%1 + %2], 16;\n"
                 :: "r"(smem_addr), "l"(gmem_base), "n"(kOff) : "memory");
#else
    (void)smem_addr; (void)gmem_base;
#endif
}

static __device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int kKeep>
static __device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(kKeep) : "memory");
#endif
}

static __device__ __forceinline__ void ldmatrix_x4(uint32_t r[4], const void* smem_ptr) {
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

static __device__ __forceinline__ void ldmatrix_x4_trans(uint32_t r[4], const void* smem_ptr) {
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

static __device__ __forceinline__ void mma_m16n8k32_s8(
    int32_t d[4], const uint32_t a[4], uint32_t b0, uint32_t b1, const int32_t c[4])
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
#else
    (void)a; (void)b0; (void)b1;
    d[0] = c[0]; d[1] = c[1]; d[2] = c[2]; d[3] = c[3];
#endif
}

static __device__ __forceinline__ void mma_m16n8k16_f16(
    uint32_t d[2], const uint32_t a[4], uint32_t b0, uint32_t b1, const uint32_t c[2])
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};\n"
        : "=r"(d[0]), "=r"(d[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1),
          "r"(c[0]), "r"(c[1]));
#else
    (void)a; (void)b0; (void)b1;
    d[0] = c[0]; d[1] = c[1];
#endif
}

/* Wave FD-W12a: SageAttention-2++ FP8-PV PTX helpers (sm_89/sm_120 native; software fallback
 * keeps sm_80/86 compiles clean — the FP8 kernels are only ever LAUNCHED on cc>=89 devices). */
static __device__ __forceinline__ uint32_t cvt_f32x4_e4m3x4(float a, float b, float c, float d) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    /* cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2 puts %2 in low byte [7:0] and %1 in high byte [15:8].
     * Result byte order low->high = a,b,c,d (first logical column in the lowest byte). */
    uint16_t lo, hi;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(b), "f"(a));
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(d), "f"(c));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
#else
    auto sat8 = [](float x) -> uint8_t {
        if (!isfinite(x)) return 0u;
        return static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
    };
    return static_cast<uint32_t>(sat8(a)) |
           (static_cast<uint32_t>(sat8(b)) << 8) |
           (static_cast<uint32_t>(sat8(c)) << 16) |
           (static_cast<uint32_t>(sat8(d)) << 24);
#endif
}

static __device__ __forceinline__ void mma_m16n8k32_fp8_f16(
    uint32_t d[2], const uint32_t a[4], uint32_t b0, uint32_t b1, const uint32_t c[2])
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};\n"
        : "=r"(d[0]), "=r"(d[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1),
          "r"(c[0]), "r"(c[1]));
#else
    (void)a; (void)b0; (void)b1;
    d[0] = c[0]; d[1] = c[1];
#endif
}

static __device__ __forceinline__ uint32_t pack_f16x2_u32(float f0, float f1) {
    __half2 h = __floats2half2_rn(f0, f1);
    uint32_t u;
    memcpy(&u, &h, sizeof(u));
    return u;
}

static __device__ __forceinline__ uint32_t pack_bf16x2_u32(float f0, float f1) {
    __nv_bfloat162 h = __floats2bfloat162_rn(f0, f1);
    uint32_t u;
    memcpy(&u, &h, sizeof(u));
    return u;
}

static __device__ __forceinline__ uint32_t hmul2_u32(uint32_t a, uint32_t b) {
    __half2 ha, hb;
    memcpy(&ha, &a, 4); memcpy(&hb, &b, 4);
    __half2 hc = __hmul2(ha, hb);
    uint32_t u;
    memcpy(&u, &hc, 4);
    return u;
}

/* ---- Pass 1a: Parallel multi-block per-chunk K partial sums [n_chunks, H, 128] + V max [H].
 * Deterministic: each chunk writes its own slice (no atomicAdd); stage 1b reduces in fixed order.
 * K-13b: 4 warps/block, each warp = one (chunk, head) slice; uint2 LDG.E.64 vector loads
 * (4 contiguous BF16 per lane), same ascending-t order -> bit-exact vs scalar version. ---- */
__global__ void sage_k_mean_parallel_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    float* __restrict__ partial_k_mean, /* [n_chunks, H, 128] per-chunk partial sums */
    uint32_t* __restrict__ partial_v_max, /* [n_chunks, H] per-chunk |V| max bits (K-16a: no atomicMax!) */
    float* __restrict__ partial_v_mean,   /* [n_chunks, H, 128] W12a: per-chunk channel V sums (*inv_N) */
    float* __restrict__ partial_v_min,    /* [n_chunks, H, 128] W12a: per-chunk channel V min (+FLT_MAX empty) */
    float* __restrict__ partial_v_max_ch, /* [n_chunks, H, 128] W12a: per-chunk channel V max (-FLT_MAX empty) */
    int32_t N,
    int32_t num_heads,
    float inv_N,
    int32_t n_chunks)
{
    int32_t head = blockIdx.y;
    int32_t w    = threadIdx.x >> 5;   /* warp 0..3 */
    int32_t lane = threadIdx.x & 31;   /* 0..31 */
    int32_t chunk = blockIdx.x * 4 + w;
    if (chunk >= n_chunks) return;

    int32_t t_per = (N + n_chunks - 1) / n_chunks;
    int32_t t0 = chunk * t_per;
    int32_t t1 = t0 + t_per;
    if (t1 > N) t1 = N;
    if (t0 >= t1) {
        /* K-16a: explicit zero writes so no stale workspace bytes ever leak into the reduce. */
        *reinterpret_cast<float4*>(partial_k_mean + (static_cast<int64_t>(chunk) * num_heads + head) * kSG_D + lane * 4)
            = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (lane == 0) partial_v_max[static_cast<int64_t>(chunk) * num_heads + head] = 0u;
        /* W12a: empty chunks MUST write neutral per-channel V sentinels for the reduce. */
        int64_t voff = (static_cast<int64_t>(chunk) * num_heads + head) * kSG_D + lane * 4;
        *reinterpret_cast<float4*>(partial_v_mean + voff) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        *reinterpret_cast<float4*>(partial_v_min + voff) = make_float4(kVMinInit, kVMinInit, kVMinInit, kVMinInit);
        *reinterpret_cast<float4*>(partial_v_max_ch + voff) = make_float4(kVMaxInit, kVMaxInit, kVMaxInit, kVMaxInit);
        return;
    }

    int32_t Hdim = num_heads * kSG_D;
    int64_t stride = static_cast<int64_t>(3) * Hdim;
    int64_t k_col = static_cast<int64_t>(Hdim) + static_cast<int64_t>(head) * kSG_D + lane * 4;
    int64_t v_col = k_col + Hdim;
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    float vm = 0.0f;
    /* W12a: per-channel V smoothing stats (isfinite-guarded; disjoint lanes -> no reduction). */
    float vs0 = 0.0f, vs1 = 0.0f, vs2 = 0.0f, vs3 = 0.0f;
    float nmin0 = kVMinInit, nmin1 = kVMinInit, nmin2 = kVMinInit, nmin3 = kVMinInit;
    float nmax0 = kVMaxInit, nmax1 = kVMaxInit, nmax2 = kVMaxInit, nmax3 = kVMaxInit;
    for (int32_t t = t0; t < t1; ++t) {
        int64_t row_off = static_cast<int64_t>(t) * stride;
        uint2 kraw = *reinterpret_cast<const uint2*>(qkv + row_off + k_col);
        __nv_bfloat162 kh0, kh1;
        memcpy(&kh0, &kraw.x, 4); memcpy(&kh1, &kraw.y, 4);
        float2 kf0 = __bfloat1622float2(kh0), kf1 = __bfloat1622float2(kh1);
        sum0 += kf0.x; sum1 += kf0.y; sum2 += kf1.x; sum3 += kf1.y;

        uint2 vraw = *reinterpret_cast<const uint2*>(qkv + row_off + v_col);
        __nv_bfloat162 vh0, vh1;
        memcpy(&vh0, &vraw.x, 4); memcpy(&vh1, &vraw.y, 4);
        float2 vf0 = __bfloat1622float2(vh0), vf1 = __bfloat1622float2(vh1);
        /* fix1: per-element isfinite guard — exact NaN/Inf parity with the original scalar kernel. */
        float a0 = fabsf(vf0.x); if (isfinite(a0)) vm = fmaxf(vm, a0);
        float a1 = fabsf(vf0.y); if (isfinite(a1)) vm = fmaxf(vm, a1);
        float a2 = fabsf(vf1.x); if (isfinite(a2)) vm = fmaxf(vm, a2);
        float a3 = fabsf(vf1.y); if (isfinite(a3)) vm = fmaxf(vm, a3);
        if (isfinite(vf0.x)) { vs0 += vf0.x; nmin0 = fminf(nmin0, vf0.x); nmax0 = fmaxf(nmax0, vf0.x); }
        if (isfinite(vf0.y)) { vs1 += vf0.y; nmin1 = fminf(nmin1, vf0.y); nmax1 = fmaxf(nmax1, vf0.y); }
        if (isfinite(vf1.x)) { vs2 += vf1.x; nmin2 = fminf(nmin2, vf1.x); nmax2 = fmaxf(nmax2, vf1.x); }
        if (isfinite(vf1.y)) { vs3 += vf1.y; nmin3 = fminf(nmin3, vf1.y); nmax3 = fmaxf(nmax3, vf1.y); }
    }
    float4 outv = make_float4(sum0 * inv_N, sum1 * inv_N, sum2 * inv_N, sum3 * inv_N);
    *reinterpret_cast<float4*>(partial_k_mean + (static_cast<int64_t>(chunk) * num_heads + head) * kSG_D + lane * 4) = outv;

    vm = warp_max_f(vm);
    if (lane == 0) {
        uint32_t bits;
        memcpy(&bits, &vm, 4);
        partial_v_max[static_cast<int64_t>(chunk) * num_heads + head] = bits; /* K-16a: deterministic per-chunk slot (reduce takes max) */
    }
    int64_t voff = (static_cast<int64_t>(chunk) * num_heads + head) * kSG_D + lane * 4;
    *reinterpret_cast<float4*>(partial_v_mean + voff) = make_float4(vs0 * inv_N, vs1 * inv_N, vs2 * inv_N, vs3 * inv_N);
    *reinterpret_cast<float4*>(partial_v_min + voff) = make_float4(nmin0, nmin1, nmin2, nmin3);
    *reinterpret_cast<float4*>(partial_v_max_ch + voff) = make_float4(nmax0, nmax1, nmax2, nmax3);
}

/* ---- Pass 1b: Deterministic fast reduce of per-chunk K partial sums -> k_mean [H, 128].
 * Fixed ascending chunk order; zero host sync; cudaStreamIsCapturing-safe. ---- */
__global__ void sage_k_mean_reduce_kernel(
    const float* __restrict__ partial_k_mean, /* [n_chunks, H, 128] */
    float* __restrict__ k_mean,               /* [H, 128] */
    const uint32_t* __restrict__ partial_v_max, /* [n_chunks, H] (K-16a) */
    uint32_t* __restrict__ v_max_u32,         /* [H] */
    int32_t n_chunks,
    int32_t num_heads,
    const float* __restrict__ partial_v_mean,   /* W12a: [n_chunks,H,128] per-chunk channel sums (*inv_N) */
    const float* __restrict__ partial_v_min,    /* W12a: [n_chunks,H,128] (+FLT_MAX empty sentinels) */
    const float* __restrict__ partial_v_max_ch, /* W12a: [n_chunks,H,128] (-FLT_MAX empty sentinels) */
    float* __restrict__ v_mean,                 /* W12a: [H, 128] out */
    float* __restrict__ v_scale)                /* W12a: [H, 128] out = max(vmax-vmean, vmean-vmin)*0.25 floor 1e-6 */
{
    int32_t hd4 = blockIdx.x * blockDim.x + threadIdx.x; /* 0..H*32-1 */
    if (hd4 >= num_heads * (kSG_D >> 2)) return;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    /* W12a: deterministic ascending-chunk reduce of the per-channel V smoothing stats. */
    float4 vacc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 vmin = make_float4(kVMinInit, kVMinInit, kVMinInit, kVMinInit);
    float4 vmax = make_float4(kVMaxInit, kVMaxInit, kVMaxInit, kVMaxInit);
    for (int32_t c = 0; c < n_chunks; ++c) {
        int64_t soff = (static_cast<int64_t>(c) * num_heads) * kSG_D + hd4 * 4;
        float4 v = *reinterpret_cast<const float4*>(partial_k_mean + soff);
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        float4 vmv = *reinterpret_cast<const float4*>(partial_v_mean + soff);
        vacc.x += vmv.x; vacc.y += vmv.y; vacc.z += vmv.z; vacc.w += vmv.w;
        float4 vmn = *reinterpret_cast<const float4*>(partial_v_min + soff);
        vmin.x = fminf(vmin.x, vmn.x); vmin.y = fminf(vmin.y, vmn.y);
        vmin.z = fminf(vmin.z, vmn.z); vmin.w = fminf(vmin.w, vmn.w);
        float4 vmx = *reinterpret_cast<const float4*>(partial_v_max_ch + soff);
        vmax.x = fmaxf(vmax.x, vmx.x); vmax.y = fmaxf(vmax.y, vmx.y);
        vmax.z = fmaxf(vmax.z, vmx.z); vmax.w = fmaxf(vmax.w, vmx.w);
    }
    *reinterpret_cast<float4*>(k_mean + hd4 * 4) = acc;
    /* W12a: v_mean + per-channel FP8-PV scale (S_V=4 => |vs| <= ~4 keeps the FP16 acc safe). */
    *reinterpret_cast<float4*>(v_mean + hd4 * 4) = vacc;
    float4 vsc = make_float4(
        fmaxf(fmaxf(vmax.x - vacc.x, vacc.x - vmin.x) * 0.25f, 1e-6f),
        fmaxf(fmaxf(vmax.y - vacc.y, vacc.y - vmin.y) * 0.25f, 1e-6f),
        fmaxf(fmaxf(vmax.z - vacc.z, vacc.z - vmin.z) * 0.25f, 1e-6f),
        fmaxf(fmaxf(vmax.w - vacc.w, vacc.w - vmin.w) * 0.25f, 1e-6f));
    *reinterpret_cast<float4*>(v_scale + hd4 * 4) = vsc;

    /* K-16a: deterministic ascending-chunk max of |V| bits (positive IEEE-754 floats are
     * monotone under unsigned uint32_t compare). hd4_total = num_heads*32 >= num_heads
     * covers every head exactly once. */
    if (hd4 < num_heads) {
        uint32_t mx = 0u;
        for (int32_t c = 0; c < n_chunks; ++c) {
            uint32_t v = partial_v_max[static_cast<int64_t>(c) * num_heads + hd4];
            if (v > mx) mx = v;
        }
        v_max_u32[hd4] = mx;
    }
}

/* ---- K-16a: Fused QKNorm + 4-axis RoPE + SageAttention k_mean/v_max stats.
 * One launch does RoPE in-place AND writes per-chunk partial_k_mean/partial_v_max, eliminating
 * the separate K DRAM re-read, halving pos4/__sincosf calls, and merging txt+img launches.
 * 64 threads/block (2 warps/CTA), chunk = blockIdx.x*2 + warp. Arithmetic is 0-ULP identical to
 * qknorm_rope_4d_qkv_kernel (ops) + sage_k_mean_parallel_kernel (this file). ---- */
__global__ void qknorm_rope_4d_qkv_sage_stats_kernel(
    __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ txt_q_scale, const __nv_bfloat16* __restrict__ txt_k_scale,
    const __nv_bfloat16* __restrict__ img_q_scale, const __nv_bfloat16* __restrict__ img_k_scale,
    const float* __restrict__ pos4,
    float* __restrict__ partial_k_mean, uint32_t* __restrict__ partial_v_max,
    float* __restrict__ partial_v_mean, float* __restrict__ partial_v_min,
    float* __restrict__ partial_v_max_ch,
    int32_t n_txt, int32_t N, int32_t num_heads, float eps, float inv_N, int32_t n_chunks,
    SageRopeOmegaLut lut,
    const float* __restrict__ d_omega_lut48 = nullptr)
{
    int32_t head = blockIdx.y;
    int32_t w = threadIdx.x >> 5;   /* warp 0..1 */
    int32_t lane = threadIdx.x & 31;
    int32_t chunk = blockIdx.x * 2 + w;
    if (chunk >= n_chunks) return;

    int32_t t_per = (N + n_chunks - 1) / n_chunks;
    int32_t t0 = chunk * t_per;
    int32_t t1 = t0 + t_per;
    if (t1 > N) t1 = N;

    if (t0 >= t1) {
        *reinterpret_cast<float4*>(partial_k_mean + (static_cast<int64_t>(chunk) * num_heads + head) * kSG_D + lane * 4)
            = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (lane == 0) partial_v_max[static_cast<int64_t>(chunk) * num_heads + head] = 0u;
        /* W12a: empty-chunk neutral sentinels for the per-channel V reduce. */
        int64_t voff = (static_cast<int64_t>(chunk) * num_heads + head) * kSG_D + lane * 4;
        *reinterpret_cast<float4*>(partial_v_mean + voff) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        *reinterpret_cast<float4*>(partial_v_min + voff) = make_float4(kVMinInit, kVMinInit, kVMinInit, kVMinInit);
        *reinterpret_cast<float4*>(partial_v_max_ch + voff) = make_float4(kVMaxInit, kVMaxInit, kVMaxInit, kVMaxInit);
        return;
    }

    /* Hoist once per warp: RoPE geometry + column offsets + accumulators. */
    int32_t axis = lane >> 3;          /* 0..3 */
    int32_t pair0 = (lane & 7) * 2;    /* 0,2,...,14 */
    int32_t pair1 = pair0 + 1;         /* 1,3,...,15 */
    float om0, om1;
    if (d_omega_lut48 != nullptr) {
        int32_t ro = (axis == 1) ? 16 : ((axis == 2) ? 32 : 0);
        om0 = d_omega_lut48[ro + pair0];
        om1 = d_omega_lut48[ro + pair1];
    } else {
        om0 = sage_rope_omega_at(lut, pair0);
        om1 = sage_rope_omega_at(lut, pair1);
    }
    int32_t Hdim = num_heads * kSG_D;
    int64_t stride = static_cast<int64_t>(3) * Hdim;
    int64_t q_col = static_cast<int64_t>(head) * kSG_D + lane * 4;
    int64_t k_col = q_col + Hdim;
    int64_t v_col = k_col + Hdim;
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f, vm = 0.0f;
    /* W12a: per-channel V smoothing stats accumulators (isfinite-guarded). */
    float vs0 = 0.0f, vs1 = 0.0f, vs2 = 0.0f, vs3 = 0.0f;
    float nmin0 = kVMinInit, nmin1 = kVMinInit, nmin2 = kVMinInit, nmin3 = kVMinInit;
    float nmax0 = kVMaxInit, nmax1 = kVMaxInit, nmax2 = kVMaxInit, nmax3 = kVMaxInit;

    auto run_span = [&](int32_t ta, int32_t tb, float2 qfs0, float2 qfs1, float2 kfs0, float2 kfs1) {
        for (int32_t t = ta; t < tb; ++t) {
            int64_t row_off = static_cast<int64_t>(t) * stride;
            uint2 qraw = *reinterpret_cast<const uint2*>(qkv + row_off + q_col);
            uint2 kraw = *reinterpret_cast<const uint2*>(qkv + row_off + k_col);
            uint2 vraw = *reinterpret_cast<const uint2*>(qkv + row_off + v_col);
            float p = pos4[static_cast<int64_t>(t) * 4 + axis];

            /* ONE __sincosf pair shared between Q and K (halves SFU calls). */
            float sn0, cs0, sn1, cs1;
            __sincosf(p * om0, &sn0, &cs0);
            __sincosf(p * om1, &sn1, &cs1);

            /* Q: exact same arithmetic as qknorm_rope_4d_qkv_kernel. */
            __nv_bfloat162 qh0, qh1;
            memcpy(&qh0, &qraw.x, 4); memcpy(&qh1, &qraw.y, 4);
            float2 qx0 = __bfloat1622float2(qh0), qx1 = __bfloat1622float2(qh1);
            float ss_q = qx0.x * qx0.x + qx0.y * qx0.y + qx1.x * qx1.x + qx1.y * qx1.y;
            float inv_q = rsqrtf(warp_sum_f(ss_q) * (1.0f / 128.0f) + eps);
            float qv0 = qx0.x * inv_q * qfs0.x;
            float qv1 = qx0.y * inv_q * qfs0.y;
            float qv2 = qx1.x * inv_q * qfs1.x;
            float qv3 = qx1.y * inv_q * qfs1.y;
            float qr0 = qv0 * cs0 - qv1 * sn0;
            float qr1 = qv0 * sn0 + qv1 * cs0;
            float qr2 = qv2 * cs1 - qv3 * sn1;
            float qr3 = qv2 * sn1 + qv3 * cs1;
            __nv_bfloat162 qo0 = __floats2bfloat162_rn(qr0, qr1);
            __nv_bfloat162 qo1 = __floats2bfloat162_rn(qr2, qr3);
            uint2 qout;
            memcpy(&qout.x, &qo0, 4); memcpy(&qout.y, &qo1, 4);
            *reinterpret_cast<uint2*>(qkv + row_off + q_col) = qout;

            /* K: exact same arithmetic; accumulate the ROUNDED BF16 back to float (0-ULP
             * identical to re-reading post-RoPE K from DRAM). */
            __nv_bfloat162 kh0, kh1;
            memcpy(&kh0, &kraw.x, 4); memcpy(&kh1, &kraw.y, 4);
            float2 kx0 = __bfloat1622float2(kh0), kx1 = __bfloat1622float2(kh1);
            float ss_k = kx0.x * kx0.x + kx0.y * kx0.y + kx1.x * kx1.x + kx1.y * kx1.y;
            float inv_k = rsqrtf(warp_sum_f(ss_k) * (1.0f / 128.0f) + eps);
            float kv0 = kx0.x * inv_k * kfs0.x;
            float kv1 = kx0.y * inv_k * kfs0.y;
            float kv2 = kx1.x * inv_k * kfs1.x;
            float kv3 = kx1.y * inv_k * kfs1.y;
            float kr0 = kv0 * cs0 - kv1 * sn0;
            float kr1 = kv0 * sn0 + kv1 * cs0;
            float kr2 = kv2 * cs1 - kv3 * sn1;
            float kr3 = kv2 * sn1 + kv3 * cs1;
            __nv_bfloat162 ko0 = __floats2bfloat162_rn(kr0, kr1);
            __nv_bfloat162 ko1 = __floats2bfloat162_rn(kr2, kr3);
            uint2 kout;
            memcpy(&kout.x, &ko0, 4); memcpy(&kout.y, &ko1, 4);
            *reinterpret_cast<uint2*>(qkv + row_off + k_col) = kout;
            float2 kf0 = __bfloat1622float2(ko0), kf1 = __bfloat1622float2(ko1);
            sum0 += kf0.x; sum1 += kf0.y; sum2 += kf1.x; sum3 += kf1.y;

            /* V: per-element isfinite guard (exact parity with sage_k_mean_parallel_kernel). */
            __nv_bfloat162 vh0, vh1;
            memcpy(&vh0, &vraw.x, 4); memcpy(&vh1, &vraw.y, 4);
            float2 vf0 = __bfloat1622float2(vh0), vf1 = __bfloat1622float2(vh1);
            float a0 = fabsf(vf0.x); if (isfinite(a0)) vm = fmaxf(vm, a0);
            float a1 = fabsf(vf0.y); if (isfinite(a1)) vm = fmaxf(vm, a1);
            float a2 = fabsf(vf1.x); if (isfinite(a2)) vm = fmaxf(vm, a2);
            float a3 = fabsf(vf1.y); if (isfinite(a3)) vm = fmaxf(vm, a3);
            if (isfinite(vf0.x)) { vs0 += vf0.x; nmin0 = fminf(nmin0, vf0.x); nmax0 = fmaxf(nmax0, vf0.x); }
            if (isfinite(vf0.y)) { vs1 += vf0.y; nmin1 = fminf(nmin1, vf0.y); nmax1 = fmaxf(nmax1, vf0.y); }
            if (isfinite(vf1.x)) { vs2 += vf1.x; nmin2 = fminf(nmin2, vf1.x); nmax2 = fmaxf(nmax2, vf1.x); }
            if (isfinite(vf1.y)) { vs3 += vf1.y; nmin3 = fminf(nmin3, vf1.y); nmax3 = fmaxf(nmax3, vf1.y); }
        }
    };

    /* Branch-free txt/img span split at n_txt. */
    int32_t split = (n_txt <= t0) ? t0 : ((n_txt < t1) ? n_txt : t1);
    if (t0 < split) {
        const __nv_bfloat16* tq = txt_q_scale + lane * 4;
        const __nv_bfloat16* tk = txt_k_scale + lane * 4;
        uint2 sqraw = *reinterpret_cast<const uint2*>(tq);
        uint2 skraw = *reinterpret_cast<const uint2*>(tk);
        __nv_bfloat162 sq0, sq1, sk0, sk1;
        memcpy(&sq0, &sqraw.x, 4); memcpy(&sq1, &sqraw.y, 4);
        memcpy(&sk0, &skraw.x, 4); memcpy(&sk1, &skraw.y, 4);
        float2 qfs0 = __bfloat1622float2(sq0), qfs1 = __bfloat1622float2(sq1);
        float2 kfs0 = __bfloat1622float2(sk0), kfs1 = __bfloat1622float2(sk1);
        run_span(t0, split, qfs0, qfs1, kfs0, kfs1);
    }
    if (split < t1) {
        const __nv_bfloat16* iq = img_q_scale + lane * 4;
        const __nv_bfloat16* ik = img_k_scale + lane * 4;
        uint2 sqraw = *reinterpret_cast<const uint2*>(iq);
        uint2 skraw = *reinterpret_cast<const uint2*>(ik);
        __nv_bfloat162 sq0, sq1, sk0, sk1;
        memcpy(&sq0, &sqraw.x, 4); memcpy(&sq1, &sqraw.y, 4);
        memcpy(&sk0, &skraw.x, 4); memcpy(&sk1, &skraw.y, 4);
        float2 qfs0 = __bfloat1622float2(sq0), qfs1 = __bfloat1622float2(sq1);
        float2 kfs0 = __bfloat1622float2(sk0), kfs1 = __bfloat1622float2(sk1);
        run_span(split, t1, qfs0, qfs1, kfs0, kfs1);
    }

    float4 outv = make_float4(sum0 * inv_N, sum1 * inv_N, sum2 * inv_N, sum3 * inv_N);
    *reinterpret_cast<float4*>(partial_k_mean + (static_cast<int64_t>(chunk) * num_heads + head) * kSG_D + lane * 4) = outv;

    vm = warp_max_f(vm);
    if (lane == 0) {
        uint32_t bits;
        memcpy(&bits, &vm, 4);
        partial_v_max[static_cast<int64_t>(chunk) * num_heads + head] = bits;
    }
    int64_t voff = (static_cast<int64_t>(chunk) * num_heads + head) * kSG_D + lane * 4;
    *reinterpret_cast<float4*>(partial_v_mean + voff) = make_float4(vs0 * inv_N, vs1 * inv_N, vs2 * inv_N, vs3 * inv_N);
    *reinterpret_cast<float4*>(partial_v_min + voff) = make_float4(nmin0, nmin1, nmin2, nmin3);
    *reinterpret_cast<float4*>(partial_v_max_ch + voff) = make_float4(nmax0, nmax1, nmax2, nmax3);
}

static __host__ __device__ __forceinline__ size_t align256(size_t x) { return (x + 255u) & ~size_t(255u); }

/* ---- K-21c-3: fused QKNorm+RoPE+stats WITH in-place INT8 Q pre-quantization. ZERO SMEM, 64 thr/blk.
 * Keeps the EXACT same t0..t1 chunk split as qknorm_rope_4d_qkv_sage_stats_kernel so partial_k_mean
 * and partial_v_max are 0-ULP bit-exact for ALL N. Quantizes post-RoPE BF16 Q to INT8 in-place
 * (first 128 B of each token-head's 256 B Q slot). Zero-atomic left/right q_summary slots handle
 * Q-tile boundary splits cleanly (since t1-t0 >= 128 whenever n_chunks > 1, at most 2 chunks touch
 * any 128-token Q-tile). ---- */
template <bool kUseDevLut, int kMinBlks = 10>
__global__ void __launch_bounds__(64, kMinBlks)
qknorm_rope_4d_qkv_sage_stats_q_kernel(
    __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ txt_q_scale, const __nv_bfloat16* __restrict__ txt_k_scale,
    const __nv_bfloat16* __restrict__ img_q_scale, const __nv_bfloat16* __restrict__ img_k_scale,
    const float* __restrict__ pos4,
    float* __restrict__ partial_k_mean, uint32_t* __restrict__ partial_v_max,
    float* __restrict__ partial_v_mean, float* __restrict__ partial_v_min,
    float* __restrict__ partial_v_max_ch,
    uint8_t* __restrict__ q_meta, int32_t write_qsum,
    int32_t n_txt, int32_t N, int32_t num_heads, float eps, float inv_N, int32_t n_chunks,
    SageRopeOmegaLut lut,
    const float* __restrict__ d_omega_lut48)
{
    int32_t head = blockIdx.y;
    int32_t w = threadIdx.x >> 5;
    int32_t lane = threadIdx.x & 31;
    int32_t chunk = blockIdx.x * 2 + w;
    if (chunk >= n_chunks) return;

    int32_t t_per = (N + n_chunks - 1) / n_chunks;
    int32_t t0_ch = chunk * t_per;
    int32_t t1_ch = t0_ch + t_per;
    if (t1_ch > N) t1_ch = N;
    if (t0_ch >= t1_ch) {
        *reinterpret_cast<float4*>(partial_k_mean + (static_cast<int64_t>(chunk) * num_heads + head) * kSG_D + lane * 4)
            = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (lane == 0) partial_v_max[static_cast<int64_t>(chunk) * num_heads + head] = 0u;
        /* W12a: empty-chunk neutral sentinels for the per-channel V reduce. */
        int64_t voff = (static_cast<int64_t>(chunk) * num_heads + head) * kSG_D + lane * 4;
        *reinterpret_cast<float4*>(partial_v_mean + voff) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        *reinterpret_cast<float4*>(partial_v_min + voff) = make_float4(kVMinInit, kVMinInit, kVMinInit, kVMinInit);
        *reinterpret_cast<float4*>(partial_v_max_ch + voff) = make_float4(kVMaxInit, kVMaxInit, kVMaxInit, kVMaxInit);
        return;
    }
    int32_t n_qt = (N + kSG_Br - 1) / kSG_Br;
    int32_t qt0 = t0_ch / kSG_Br;
    int32_t qt1 = (t1_ch - 1) / kSG_Br + 1;

    int32_t axis = lane >> 3;
    int32_t pair0 = (lane & 7) * 2;
    int32_t Hdim = num_heads * kSG_D;
    int64_t stride = static_cast<int64_t>(3) * Hdim;
    int32_t q_col = head * kSG_D + lane * 4;
    int32_t N_pad = ((N + kSG_Bc - 1) / kSG_Bc) * kSG_Bc;
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f, vm = 0.0f;
    float qm0 = 0.0f, qm1 = 0.0f, qm2 = 0.0f, qm3 = 0.0f;
    /* W12a: per-channel V smoothing stats accumulators (isfinite-guarded). */
    float vs0 = 0.0f, vs1 = 0.0f, vs2 = 0.0f, vs3 = 0.0f;
    float nmin0 = kVMinInit, nmin1 = kVMinInit, nmin2 = kVMinInit, nmin3 = kVMinInit;
    float nmax0 = kVMaxInit, nmax1 = kVMaxInit, nmax2 = kVMaxInit, nmax3 = kVMaxInit;

    auto run_span = [&](int32_t ta, int32_t tb, uint2 sqraw, uint2 skraw) {
        float om0, om1;
        if constexpr (kUseDevLut) {
            (void)lut;
            const int32_t ro = (axis == 1) ? 16 : ((axis == 2) ? 32 : 0);
            om0 = __ldg(&d_omega_lut48[ro + pair0]);
            om1 = __ldg(&d_omega_lut48[ro + pair0 + 1]);
        } else {
            (void)d_omega_lut48;
            om0 = sage_rope_omega_at(lut, pair0);
            om1 = sage_rope_omega_at(lut, pair0 + 1);
        }
        const float scale_log2 = 0.08838834764831844f * 1.4426950408889634f;
        const int64_t h_base = static_cast<int64_t>(head) * N_pad;
        for (int32_t t = ta; t < tb; ++t) {
            __nv_bfloat16* row_q = qkv + static_cast<int64_t>(t) * stride + q_col;
            uint2 qraw = *reinterpret_cast<const uint2*>(row_q);
            uint2 kraw = *reinterpret_cast<const uint2*>(row_q + Hdim);
            uint2 vraw = *reinterpret_cast<const uint2*>(row_q + Hdim * 2);
            float p = pos4[static_cast<int64_t>(t) * 4 + axis];

            float sn0, cs0, sn1, cs1;
            __sincosf(p * om0, &sn0, &cs0);
            __sincosf(p * om1, &sn1, &cs1);

            /* Q: exact same arithmetic as qknorm_rope_4d_qkv_kernel. */
            __nv_bfloat162 qh0, qh1, sq0, sq1;
            memcpy(&qh0, &qraw.x, 4); memcpy(&qh1, &qraw.y, 4);
            memcpy(&sq0, &sqraw.x, 4); memcpy(&sq1, &sqraw.y, 4);
            float2 qx0 = __bfloat1622float2(qh0), qx1 = __bfloat1622float2(qh1);
            float2 qfs0 = __bfloat1622float2(sq0), qfs1 = __bfloat1622float2(sq1);
            float ss_q = qx0.x * qx0.x + qx0.y * qx0.y + qx1.x * qx1.x + qx1.y * qx1.y;
            float inv_q = rsqrtf(warp_sum_f(ss_q) * (1.0f / 128.0f) + eps);
            float qv0 = qx0.x * inv_q * qfs0.x;
            float qv1 = qx0.y * inv_q * qfs0.y;
            float qv2 = qx1.x * inv_q * qfs1.x;
            float qv3 = qx1.y * inv_q * qfs1.y;
            float qr0 = qv0 * cs0 - qv1 * sn0;
            float qr1 = qv0 * sn0 + qv1 * cs0;
            float qr2 = qv2 * cs1 - qv3 * sn1;
            float qr3 = qv2 * sn1 + qv3 * cs1;
            __nv_bfloat162 qo0 = __floats2bfloat162_rn(qr0, qr1);
            __nv_bfloat162 qo1 = __floats2bfloat162_rn(qr2, qr3);
            /* In-place INT8 Q pre-quantization (0-ULP identical to re-reading post-RoPE BF16 Q). */
            float2 qf0 = __bfloat1622float2(qo0), qf1 = __bfloat1622float2(qo1);
            float amax = warp_max_f(fmaxf(fmaxf(fabsf(qf0.x), fabsf(qf0.y)), fmaxf(fabsf(qf1.x), fabsf(qf1.y))));
            float sc = fmaxf(amax * (1.0f / 127.0f), 1e-30f);
            float inv_sc = 1.0f / sc;
            if (lane == 0) reinterpret_cast<float*>(q_meta)[h_base + t] = sc * scale_log2;
            uint32_t pq =
                static_cast<uint32_t>(static_cast<uint8_t>(q_i8(qf0.x, inv_sc))) |
                (static_cast<uint32_t>(static_cast<uint8_t>(q_i8(qf0.y, inv_sc))) << 8) |
                (static_cast<uint32_t>(static_cast<uint8_t>(q_i8(qf1.x, inv_sc))) << 16) |
                (static_cast<uint32_t>(static_cast<uint8_t>(q_i8(qf1.y, inv_sc))) << 24);
            int8_t* q_i8_row = reinterpret_cast<int8_t*>(row_q - lane * 4);
            __syncwarp();
            *reinterpret_cast<uint32_t*>(q_i8_row + lane * 4) = pq;
            if (write_qsum) { qm0 += qf0.x; qm1 += qf0.y; qm2 += qf1.x; qm3 += qf1.y; }

            /* K: exact same arithmetic; accumulate the ROUNDED BF16 back to float. */
            __nv_bfloat162 kh0, kh1, sk0, sk1;
            memcpy(&kh0, &kraw.x, 4); memcpy(&kh1, &kraw.y, 4);
            memcpy(&sk0, &skraw.x, 4); memcpy(&sk1, &skraw.y, 4);
            float2 kx0 = __bfloat1622float2(kh0), kx1 = __bfloat1622float2(kh1);
            float2 kfs0 = __bfloat1622float2(sk0), kfs1 = __bfloat1622float2(sk1);
            float ss_k = kx0.x * kx0.x + kx0.y * kx0.y + kx1.x * kx1.x + kx1.y * kx1.y;
            float inv_k = rsqrtf(warp_sum_f(ss_k) * (1.0f / 128.0f) + eps);
            float kv0 = kx0.x * inv_k * kfs0.x;
            float kv1 = kx0.y * inv_k * kfs0.y;
            float kv2 = kx1.x * inv_k * kfs1.x;
            float kv3 = kx1.y * inv_k * kfs1.y;
            float kr0 = kv0 * cs0 - kv1 * sn0;
            float kr1 = kv0 * sn0 + kv1 * cs0;
            float kr2 = kv2 * cs1 - kv3 * sn1;
            float kr3 = kv2 * sn1 + kv3 * cs1;
            __nv_bfloat162 ko0 = __floats2bfloat162_rn(kr0, kr1);
            __nv_bfloat162 ko1 = __floats2bfloat162_rn(kr2, kr3);
            uint2 kout;
            memcpy(&kout.x, &ko0, 4); memcpy(&kout.y, &ko1, 4);
            *reinterpret_cast<uint2*>(row_q + Hdim) = kout;
            float2 kf0 = __bfloat1622float2(ko0), kf1 = __bfloat1622float2(ko1);
            sum0 += kf0.x; sum1 += kf0.y; sum2 += kf1.x; sum3 += kf1.y;

            /* V: per-element isfinite guard (issued in parallel with Q/K for DRAM MLP). */
            __nv_bfloat162 vh0, vh1;
            memcpy(&vh0, &vraw.x, 4); memcpy(&vh1, &vraw.y, 4);
            float2 vf0 = __bfloat1622float2(vh0), vf1 = __bfloat1622float2(vh1);
            float a0 = fabsf(vf0.x); if (isfinite(a0)) vm = fmaxf(vm, a0);
            float a1 = fabsf(vf0.y); if (isfinite(a1)) vm = fmaxf(vm, a1);
            float a2 = fabsf(vf1.x); if (isfinite(a2)) vm = fmaxf(vm, a2);
            float a3 = fabsf(vf1.y); if (isfinite(a3)) vm = fmaxf(vm, a3);
            if (isfinite(vf0.x)) { vs0 += vf0.x; nmin0 = fminf(nmin0, vf0.x); nmax0 = fmaxf(nmax0, vf0.x); }
            if (isfinite(vf0.y)) { vs1 += vf0.y; nmin1 = fminf(nmin1, vf0.y); nmax1 = fmaxf(nmax1, vf0.y); }
            if (isfinite(vf1.x)) { vs2 += vf1.x; nmin2 = fminf(nmin2, vf1.x); nmax2 = fmaxf(nmax2, vf1.x); }
            if (isfinite(vf1.y)) { vs3 += vf1.y; nmin3 = fminf(nmin3, vf1.y); nmax3 = fmaxf(nmax3, vf1.y); }
        }
    };

    for (int32_t qt = qt0; qt < qt1; ++qt) {
        int32_t tile_lo = qt * kSG_Br;
        int32_t tile_hi = (tile_lo + kSG_Br < N) ? (tile_lo + kSG_Br) : N;
        int32_t t0 = (t0_ch > tile_lo) ? t0_ch : tile_lo;
        int32_t t1 = (t1_ch < tile_hi) ? t1_ch : tile_hi;
        qm0 = 0.0f; qm1 = 0.0f; qm2 = 0.0f; qm3 = 0.0f;
        int32_t sp = (n_txt <= t0) ? t0 : ((n_txt < t1) ? n_txt : t1);
        if (t0 < sp) {
            run_span(t0, sp,
                     *reinterpret_cast<const uint2*>(txt_q_scale + lane * 4),
                     *reinterpret_cast<const uint2*>(txt_k_scale + lane * 4));
        }
        if (sp < t1) {
            run_span(sp, t1,
                     *reinterpret_cast<const uint2*>(img_q_scale + lane * 4),
                     *reinterpret_cast<const uint2*>(img_k_scale + lane * 4));
        }
        if (write_qsum) {
            size_t Hsz = static_cast<size_t>(num_heads);
            size_t qsc_b = align256(Hsz * static_cast<size_t>(N_pad) * sizeof(float));
            size_t qsm_b = align256(Hsz * static_cast<size_t>(n_qt) * kSG_D * sizeof(float));
            float* qs_l = reinterpret_cast<float*>(q_meta + qsc_b);
            float* qs_r = reinterpret_cast<float*>(q_meta + qsc_b + qsm_b);
            int64_t qoff = (static_cast<int64_t>(head) * n_qt + qt) * kSG_D + lane * 4;
            float4 qv = make_float4(qm0, qm1, qm2, qm3);
            if (t0 == tile_lo) {
                *reinterpret_cast<float4*>(qs_l + qoff) = qv;
                if (t1 == tile_hi) {
                    *reinterpret_cast<float4*>(qs_r + qoff) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            } else {
                *reinterpret_cast<float4*>(qs_r + qoff) = qv;
            }
        }
    }

    float4 outv = make_float4(sum0 * inv_N, sum1 * inv_N, sum2 * inv_N, sum3 * inv_N);
    *reinterpret_cast<float4*>(partial_k_mean + (static_cast<int64_t>(chunk) * num_heads + head) * kSG_D + lane * 4) = outv;

    vm = warp_max_f(vm);
    if (lane == 0) {
        uint32_t bits;
        memcpy(&bits, &vm, 4);
        partial_v_max[static_cast<int64_t>(chunk) * num_heads + head] = bits;
    }
    int64_t voff = (static_cast<int64_t>(chunk) * num_heads + head) * kSG_D + lane * 4;
    *reinterpret_cast<float4*>(partial_v_mean + voff) = make_float4(vs0 * inv_N, vs1 * inv_N, vs2 * inv_N, vs3 * inv_N);
    *reinterpret_cast<float4*>(partial_v_min + voff) = make_float4(nmin0, nmin1, nmin2, nmin3);
    *reinterpret_cast<float4*>(partial_v_max_ch + voff) = make_float4(nmax0, nmax1, nmax2, nmax3);
}

/* ---- Pass 2: Pre-quantize K -> INT8 [H, N_pad, 128] (smoothed by -k_mean, per-token scale)
 *              + normalize & convert V -> FP16 [H, N_pad, 128] (|V_f16| <= 4.0) + optional Sol summaries.
 * Wave FD-W12a: kFp8Pv=true swaps the FP16-V output for a SageAttention-2++ e4m3 transpose:
 * vs=(v-v_mean)*inv_v_sc quantized into s_v8[64][132] at row perm16(r), then coalesced-uint4
 * transpose-stored into v_fp8[H,n_kt,128,64] REUSING the v_f16 workspace pointer (4x smaller). ---- */
template <bool kFp8Pv>
__global__ void sage_prep_kv_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const float* __restrict__ k_mean,
    const uint32_t* __restrict__ v_max_u32,
    const float* __restrict__ v_mean_ch,   /* W12a: [H,128] per-channel V mean (kFp8Pv only) */
    const float* __restrict__ v_scale_ch,  /* W12a: [H,128] per-channel V scale (kFp8Pv only) */
    int8_t* __restrict__ k_i8,
    float* __restrict__ k_scale,
    __half* __restrict__ v_f16,
    float* __restrict__ v_head_scale, /* [H]: multiply output by this once in epilogue! */
    float* __restrict__ k_summary,
    float* __restrict__ v_summary,
    float* __restrict__ k_sim,       /* optional [H, n_kt] SpargeAttn self-similarity ||mean(K)||/mean(||K||) */
    int32_t N,
    int32_t N_pad,
    int32_t num_heads)
{
    int32_t kt = blockIdx.x;
    int32_t head = blockIdx.y;
    int32_t tid = threadIdx.x; /* 128 threads = 4 warps */
    int32_t warp = tid >> 5;
    int32_t lane = tid & 31;
    int32_t Hdim = num_heads * kSG_D;
    int64_t stride = static_cast<int64_t>(3) * Hdim;
    int32_t t0 = kt * kSG_Bc;
    int32_t n_kt = N_pad / kSG_Bc;

    __shared__ float s_km[kSG_D];
    s_km[tid] = k_mean[static_cast<int64_t>(head) * kSG_D + tid];
    /* K-1: per-warp fixed slots replace warp-order atomicAdd races -> bit-exact centroids. */
    __shared__ float s_ksum[4][kSG_D];
    __shared__ float s_vsum[4][kSG_D];
    __shared__ float s_knorm[4];
    __shared__ float s_kmean_sq[4];
    /* W12a: FP8-PV staging tile — row q holds token perm16^-1(q), 132 B stride kills bank conflicts. */
    __shared__ uint8_t s_v8[kSG_Bc][132];
    __syncthreads();

    uint32_t vm_bits = v_max_u32[head];
    float vmax;
    memcpy(&vmax, &vm_bits, 4);
    /* Scale V into [-4, +4] so FP16 PV MMA accumulator stays strictly inside sweet spot & never overflows! */
    float v_sc = fmaxf(vmax * 0.25f, 1e-6f);
    float inv_v_sc = 1.0f / v_sc;
    if constexpr (!kFp8Pv) {
        if (kt == 0 && tid == 0) v_head_scale[head] = v_sc;
    }
    /* W12a: per-channel FP8-PV smoothing (S_V=4 => |vs| <= ~4; v_scale >= 1e-6 keeps inv finite). */
    const int64_t vch_off = static_cast<int64_t>(head) * kSG_D + lane * 4;
    float4 vmc4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 ivs4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (kFp8Pv) {
        vmc4 = *reinterpret_cast<const float4*>(v_mean_ch + vch_off);
        float4 vsc4 = *reinterpret_cast<const float4*>(v_scale_ch + vch_off);
        ivs4.x = 1.0f / fmaxf(vsc4.x, 1e-6f);
        ivs4.y = 1.0f / fmaxf(vsc4.y, 1e-6f);
        ivs4.z = 1.0f / fmaxf(vsc4.z, 1e-6f);
        ivs4.w = 1.0f / fmaxf(vsc4.w, 1e-6f);
    }
    /* Silence set-but-unused across template instantiations. */
    (void)v_sc; (void)inv_v_sc; (void)vmc4; (void)ivs4;

    const float km0 = s_km[lane * 4 + 0];
    const float km1 = s_km[lane * 4 + 1];
    const float km2 = s_km[lane * 4 + 2];
    const float km3 = s_km[lane * 4 + 3];
    float acc_k0 = 0.0f, acc_k1 = 0.0f, acc_k2 = 0.0f, acc_k3 = 0.0f;
    float acc_v0 = 0.0f, acc_v1 = 0.0f, acc_v2 = 0.0f, acc_v3 = 0.0f;
    float acc_knorm = 0.0f;

    int64_t h_base = static_cast<int64_t>(head) * N_pad;
    for (int32_t r = warp; r < kSG_Bc; r += 4) {
        int32_t gr = t0 + r;
        int64_t dst_row = (h_base + gr) * kSG_D + lane * 4;
        if (gr < N) {
            int64_t koff = static_cast<int64_t>(gr) * stride + Hdim + static_cast<int64_t>(head) * kSG_D + lane * 4;
            uint2 kraw = *reinterpret_cast<const uint2*>(qkv + koff);
            __nv_bfloat162 kh0, kh1;
            memcpy(&kh0, &kraw.x, 4); memcpy(&kh1, &kraw.y, 4);
            float2 kf0 = __bfloat1622float2(kh0), kf1 = __bfloat1622float2(kh1);
            float k0 = kf0.x - km0, k1 = kf0.y - km1, k2 = kf1.x - km2, k3 = kf1.y - km3;
            float amax = fmaxf(fmaxf(fabsf(k0), fabsf(k1)), fmaxf(fabsf(k2), fabsf(k3)));
            amax = warp_max_f(amax);
            float sc = fmaxf(amax * (1.0f / 127.0f), 1e-30f);
            float inv_sc = 1.0f / sc;
            if (lane == 0) k_scale[h_base + gr] = sc;
            uint32_t pk =
                static_cast<uint32_t>(static_cast<uint8_t>(q_i8(k0, inv_sc))) |
                (static_cast<uint32_t>(static_cast<uint8_t>(q_i8(k1, inv_sc))) << 8) |
                (static_cast<uint32_t>(static_cast<uint8_t>(q_i8(k2, inv_sc))) << 16) |
                (static_cast<uint32_t>(static_cast<uint8_t>(q_i8(k3, inv_sc))) << 24);
            *reinterpret_cast<uint32_t*>(k_i8 + dst_row) = pk;

            uint2 vraw = *reinterpret_cast<const uint2*>(qkv + koff + Hdim);
            __nv_bfloat162 vh0, vh1;
            memcpy(&vh0, &vraw.x, 4); memcpy(&vh1, &vraw.y, 4);
            float2 vf0 = __bfloat1622float2(vh0), vf1 = __bfloat1622float2(vh1);
            float vs0, vs1, vs2, vs3;
            if constexpr (kFp8Pv) {
                /* W12a: per-channel smoothed V -> e4m3 (non-finite -> 0, satfinite clamps the rest). */
                vs0 = (vf0.x - vmc4.x) * ivs4.x; if (!isfinite(vs0)) vs0 = 0.0f;
                vs1 = (vf0.y - vmc4.y) * ivs4.y; if (!isfinite(vs1)) vs1 = 0.0f;
                vs2 = (vf1.x - vmc4.z) * ivs4.z; if (!isfinite(vs2)) vs2 = 0.0f;
                vs3 = (vf1.y - vmc4.w) * ivs4.w; if (!isfinite(vs3)) vs3 = 0.0f;
                uint32_t vp8 = cvt_f32x4_e4m3x4(vs0, vs1, vs2, vs3);
                *reinterpret_cast<uint32_t*>(&s_v8[perm16(r)][lane * 4]) = vp8;
            } else {
                vs0 = vf0.x * inv_v_sc; vs1 = vf0.y * inv_v_sc;
                vs2 = vf1.x * inv_v_sc; vs3 = vf1.y * inv_v_sc;
                uint2 vo;
                vo.x = pack_f16x2_u32(vs0, vs1);
                vo.y = pack_f16x2_u32(vs2, vs3);
                *reinterpret_cast<uint2*>(v_f16 + dst_row) = vo;
            }

            if (k_summary != nullptr) {
                acc_k0 += k0; acc_k1 += k1; acc_k2 += k2; acc_k3 += k3;
                acc_v0 += vs0; acc_v1 += vs1; acc_v2 += vs2; acc_v3 += vs3;
                if (k_sim != nullptr) {
                    /* #395 P2-4: k_sim measures dispersion on K-mean-subtracted keys (relative to head mean). */
                    float kn2 = warp_sum_f(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
                    if (lane == 0) acc_knorm += sqrtf(fmaxf(kn2, 0.0f));
                }
            }
        } else {
            if (lane == 0) k_scale[h_base + gr] = 0.0f;
            *reinterpret_cast<uint32_t*>(k_i8 + dst_row) = 0u;
            if constexpr (kFp8Pv) {
                /* W12a: padded rows quantize to exact zero in the permuted FP8 tile. */
                *reinterpret_cast<uint32_t*>(&s_v8[perm16(r)][lane * 4]) = 0u;
            } else {
                *reinterpret_cast<uint2*>(v_f16 + dst_row) = make_uint2(0u, 0u);
            }
        }
    }
    if constexpr (kFp8Pv) {
        /* W12a: coalesced-uint4 transpose s_v8[q][c] -> v_fp8[c][q] ([H,n_kt,128,64], reusing v_f16). */
        __syncthreads();
        const uint8_t* s_v8_b = reinterpret_cast<const uint8_t*>(s_v8);
        uint8_t* dst = reinterpret_cast<uint8_t*>(v_f16)
                    + (static_cast<int64_t>(head) * n_kt + kt) * static_cast<int64_t>(kSG_D) * kSG_Bc;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int L = tid + it * 128;      /* 0..511 uint4 slots */
            const int c = L >> 2;              /* channel row 0..127 */
            const int q0 = (L & 3) << 4;       /* token-position start 0..48 */
            uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
            #pragma unroll
            for (int i = 0; i < 4; ++i) w0 |= static_cast<uint32_t>(s_v8_b[(q0 + i) * 132 + c]) << (i * 8);
            #pragma unroll
            for (int i = 0; i < 4; ++i) w1 |= static_cast<uint32_t>(s_v8_b[(q0 + 4 + i) * 132 + c]) << (i * 8);
            #pragma unroll
            for (int i = 0; i < 4; ++i) w2 |= static_cast<uint32_t>(s_v8_b[(q0 + 8 + i) * 132 + c]) << (i * 8);
            #pragma unroll
            for (int i = 0; i < 4; ++i) w3 |= static_cast<uint32_t>(s_v8_b[(q0 + 12 + i) * 132 + c]) << (i * 8);
            *reinterpret_cast<uint4*>(dst + c * kSG_Bc + q0) = make_uint4(w0, w1, w2, w3);
        }
    }
    if (k_summary != nullptr) {
        /* K-1: unconditional per-warp stores (no zero-init needed: every slot written before barrier). */
        s_ksum[warp][lane * 4 + 0] = acc_k0;
        s_ksum[warp][lane * 4 + 1] = acc_k1;
        s_ksum[warp][lane * 4 + 2] = acc_k2;
        s_ksum[warp][lane * 4 + 3] = acc_k3;
        s_vsum[warp][lane * 4 + 0] = acc_v0;
        s_vsum[warp][lane * 4 + 1] = acc_v1;
        s_vsum[warp][lane * 4 + 2] = acc_v2;
        s_vsum[warp][lane * 4 + 3] = acc_v3;
        if (k_sim != nullptr && lane == 0) s_knorm[warp] = acc_knorm;
        __syncthreads();
        int32_t live = N - t0;
        if (live > kSG_Bc) live = kSG_Bc;
        float inv_live = (live > 0) ? (1.0f / static_cast<float>(live)) : 0.0f;
        int64_t soff = (static_cast<int64_t>(head) * n_kt + kt) * kSG_D + tid;
        /* K-1: strict ascending warp-order FP32 reduction -> deterministic centroids. */
        float km_sum = ((s_ksum[0][tid] + s_ksum[1][tid]) + s_ksum[2][tid]) + s_ksum[3][tid];
        float vm_sum = ((s_vsum[0][tid] + s_vsum[1][tid]) + s_vsum[2][tid]) + s_vsum[3][tid];
        float km_val = km_sum * inv_live;
        k_summary[soff] = km_val;
        v_summary[soff] = vm_sum * inv_live;
        if (k_sim != nullptr) {
            float sq = warp_sum_f(km_val * km_val);
            if (lane == 0) s_kmean_sq[warp] = sq;
            __syncthreads();
            if (tid == 0) {
                float kn_sum = ((s_knorm[0] + s_knorm[1]) + s_knorm[2]) + s_knorm[3];
                float mean_norm = sqrtf(fmaxf(s_kmean_sq[0] + s_kmean_sq[1] + s_kmean_sq[2] + s_kmean_sq[3], 0.0f));
                float avg_norm  = kn_sum * inv_live;
                float r_sim = (avg_norm > 1e-6f) ? fminf(mean_norm / avg_norm, 1.0f) : 1.0f;
                k_sim[static_cast<int64_t>(head) * n_kt + kt] = isfinite(r_sim) ? r_sim : 0.0f;
            }
        }
    }
}

/* ---- Phase L-1a: Rectangular KV-cache variants for FLUX.2 multi-reference causal editing.
 * Zero-ref path (sage_k_mean_parallel_kernel / sage_prep_kv_kernel) is untouched (0-ULP identical).
 * Reads K/V from qkv[0..N_q, H..3H) for t < N_q and from kv_ref[0..N_ref, 0..2H) for t >= N_q. ---- */
__global__ void sage_k_mean_kvcache_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ kv_ref,
    float* __restrict__ partial_k_mean,
    uint32_t* __restrict__ partial_v_max,
    float* __restrict__ partial_v_mean,
    float* __restrict__ partial_v_min,
    float* __restrict__ partial_v_max_ch,
    int32_t N_q,
    int32_t N_ref,
    int32_t num_heads,
    float inv_Nkv,
    int32_t n_chunks)
{
    int32_t warp = threadIdx.x >> 5;
    int32_t lane = threadIdx.x & 31;
    int32_t chunk = blockIdx.x * 4 + warp;
    int32_t head = blockIdx.y;
    if (chunk >= n_chunks) return;

    int32_t N_kv = N_q + N_ref;
    int32_t t_per = (N_kv + n_chunks - 1) / n_chunks;
    int32_t t0 = chunk * t_per;
    int32_t t1 = t0 + t_per;
    if (t1 > N_kv) t1 = N_kv;
    if (t0 >= t1) {
        *reinterpret_cast<float4*>(partial_k_mean + (static_cast<int64_t>(chunk) * num_heads + head) * kSG_D + lane * 4)
            = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (lane == 0) partial_v_max[static_cast<int64_t>(chunk) * num_heads + head] = 0u;
        /* W12a: empty-chunk neutral sentinels for the per-channel V reduce. */
        int64_t voff = (static_cast<int64_t>(chunk) * num_heads + head) * kSG_D + lane * 4;
        *reinterpret_cast<float4*>(partial_v_mean + voff) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        *reinterpret_cast<float4*>(partial_v_min + voff) = make_float4(kVMinInit, kVMinInit, kVMinInit, kVMinInit);
        *reinterpret_cast<float4*>(partial_v_max_ch + voff) = make_float4(kVMaxInit, kVMaxInit, kVMaxInit, kVMaxInit);
        return;
    }

    int32_t Hdim = num_heads * kSG_D;
    int64_t stride_qkv = static_cast<int64_t>(3) * Hdim;
    int64_t stride_ref = static_cast<int64_t>(2) * Hdim;
    int64_t hc = static_cast<int64_t>(head) * kSG_D + lane * 4;
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    float vm = 0.0f;
    /* W12a: per-channel V smoothing stats accumulators (isfinite-guarded). */
    float vs0 = 0.0f, vs1 = 0.0f, vs2 = 0.0f, vs3 = 0.0f;
    float nmin0 = kVMinInit, nmin1 = kVMinInit, nmin2 = kVMinInit, nmin3 = kVMinInit;
    float nmax0 = kVMaxInit, nmax1 = kVMaxInit, nmax2 = kVMaxInit, nmax3 = kVMaxInit;
    int32_t split = (t1 < N_q) ? t1 : N_q;
    for (int32_t t = t0; t < split; ++t) {
        const __nv_bfloat16* rp = qkv + static_cast<int64_t>(t) * stride_qkv + Hdim + hc;
        uint2 kraw = *reinterpret_cast<const uint2*>(rp);
        uint2 vraw = *reinterpret_cast<const uint2*>(rp + Hdim);
        __nv_bfloat162 kh0, kh1, vh0, vh1;
        memcpy(&kh0, &kraw.x, 4); memcpy(&kh1, &kraw.y, 4);
        memcpy(&vh0, &vraw.x, 4); memcpy(&vh1, &vraw.y, 4);
        float2 kf0 = __bfloat1622float2(kh0), kf1 = __bfloat1622float2(kh1);
        sum0 += kf0.x; sum1 += kf0.y; sum2 += kf1.x; sum3 += kf1.y;
        float2 vf0 = __bfloat1622float2(vh0), vf1 = __bfloat1622float2(vh1);
        float a0 = fabsf(vf0.x); if (isfinite(a0)) vm = fmaxf(vm, a0);
        float a1 = fabsf(vf0.y); if (isfinite(a1)) vm = fmaxf(vm, a1);
        float a2 = fabsf(vf1.x); if (isfinite(a2)) vm = fmaxf(vm, a2);
        float a3 = fabsf(vf1.y); if (isfinite(a3)) vm = fmaxf(vm, a3);
        if (isfinite(vf0.x)) { vs0 += vf0.x; nmin0 = fminf(nmin0, vf0.x); nmax0 = fmaxf(nmax0, vf0.x); }
        if (isfinite(vf0.y)) { vs1 += vf0.y; nmin1 = fminf(nmin1, vf0.y); nmax1 = fmaxf(nmax1, vf0.y); }
        if (isfinite(vf1.x)) { vs2 += vf1.x; nmin2 = fminf(nmin2, vf1.x); nmax2 = fmaxf(nmax2, vf1.x); }
        if (isfinite(vf1.y)) { vs3 += vf1.y; nmin3 = fminf(nmin3, vf1.y); nmax3 = fmaxf(nmax3, vf1.y); }
    }
    int32_t r0 = (t0 > N_q) ? t0 : N_q;
    for (int32_t t = r0; t < t1; ++t) {
        const __nv_bfloat16* rp = kv_ref + static_cast<int64_t>(t - N_q) * stride_ref + hc;
        uint2 kraw = *reinterpret_cast<const uint2*>(rp);
        uint2 vraw = *reinterpret_cast<const uint2*>(rp + Hdim);
        __nv_bfloat162 kh0, kh1, vh0, vh1;
        memcpy(&kh0, &kraw.x, 4); memcpy(&kh1, &kraw.y, 4);
        memcpy(&vh0, &vraw.x, 4); memcpy(&vh1, &vraw.y, 4);
        float2 kf0 = __bfloat1622float2(kh0), kf1 = __bfloat1622float2(kh1);
        sum0 += kf0.x; sum1 += kf0.y; sum2 += kf1.x; sum3 += kf1.y;
        float2 vf0 = __bfloat1622float2(vh0), vf1 = __bfloat1622float2(vh1);
        float a0 = fabsf(vf0.x); if (isfinite(a0)) vm = fmaxf(vm, a0);
        float a1 = fabsf(vf0.y); if (isfinite(a1)) vm = fmaxf(vm, a1);
        float a2 = fabsf(vf1.x); if (isfinite(a2)) vm = fmaxf(vm, a2);
        float a3 = fabsf(vf1.y); if (isfinite(a3)) vm = fmaxf(vm, a3);
        if (isfinite(vf0.x)) { vs0 += vf0.x; nmin0 = fminf(nmin0, vf0.x); nmax0 = fmaxf(nmax0, vf0.x); }
        if (isfinite(vf0.y)) { vs1 += vf0.y; nmin1 = fminf(nmin1, vf0.y); nmax1 = fmaxf(nmax1, vf0.y); }
        if (isfinite(vf1.x)) { vs2 += vf1.x; nmin2 = fminf(nmin2, vf1.x); nmax2 = fmaxf(nmax2, vf1.x); }
        if (isfinite(vf1.y)) { vs3 += vf1.y; nmin3 = fminf(nmin3, vf1.y); nmax3 = fmaxf(nmax3, vf1.y); }
    }
    float4 outv = make_float4(sum0 * inv_Nkv, sum1 * inv_Nkv, sum2 * inv_Nkv, sum3 * inv_Nkv);
    *reinterpret_cast<float4*>(partial_k_mean + (static_cast<int64_t>(chunk) * num_heads + head) * kSG_D + lane * 4) = outv;
    vm = warp_max_f(vm);
    if (lane == 0) {
        uint32_t bits;
        memcpy(&bits, &vm, 4);
        partial_v_max[static_cast<int64_t>(chunk) * num_heads + head] = bits;
    }
    int64_t voff = (static_cast<int64_t>(chunk) * num_heads + head) * kSG_D + lane * 4;
    *reinterpret_cast<float4*>(partial_v_mean + voff) = make_float4(vs0 * inv_Nkv, vs1 * inv_Nkv, vs2 * inv_Nkv, vs3 * inv_Nkv);
    *reinterpret_cast<float4*>(partial_v_min + voff) = make_float4(nmin0, nmin1, nmin2, nmin3);
    *reinterpret_cast<float4*>(partial_v_max_ch + voff) = make_float4(nmax0, nmax1, nmax2, nmax3);
}

template <bool kFp8Pv>
__global__ void sage_prep_kv_kvcache_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ kv_ref,
    const float* __restrict__ k_mean,
    const uint32_t* __restrict__ v_max_u32,
    const float* __restrict__ v_mean_ch,
    const float* __restrict__ v_scale_ch,
    int8_t* __restrict__ k_i8,
    float* __restrict__ k_scale,
    __half* __restrict__ v_f16,
    float* __restrict__ v_head_scale,
    float* __restrict__ k_summary,
    float* __restrict__ v_summary,
    float* __restrict__ k_sim,
    int32_t N_q,
    int32_t N_ref,
    int32_t N_kv_pad,
    int32_t num_heads)
{
    int32_t kt = blockIdx.x;
    int32_t head = blockIdx.y;
    int32_t tid = threadIdx.x;
    int32_t warp = tid >> 5;
    int32_t lane = tid & 31;
    int32_t Hdim = num_heads * kSG_D;
    int64_t stride_qkv = static_cast<int64_t>(3) * Hdim;
    int64_t stride_ref = static_cast<int64_t>(2) * Hdim;
    int32_t N_kv = N_q + N_ref;
    int32_t t0 = kt * kSG_Bc;
    int32_t n_kt = N_kv_pad / kSG_Bc;

    __shared__ float s_km[kSG_D];
    s_km[tid] = k_mean[static_cast<int64_t>(head) * kSG_D + tid];
    __shared__ float s_ksum[4][kSG_D];
    __shared__ float s_vsum[4][kSG_D];
    __shared__ float s_knorm[4];
    __shared__ float s_kmean_sq[4];
    /* W12a: FP8-PV staging tile — row q holds token perm16^-1(q), 132 B stride kills bank conflicts. */
    __shared__ uint8_t s_v8[kSG_Bc][132];
    __syncthreads();

    uint32_t vm_bits = v_max_u32[head];
    float vmax;
    memcpy(&vmax, &vm_bits, 4);
    float v_sc = fmaxf(vmax * 0.25f, 1e-6f);
    float inv_v_sc = 1.0f / v_sc;
    if constexpr (!kFp8Pv) {
        if (kt == 0 && tid == 0) v_head_scale[head] = v_sc;
    }
    /* W12a: per-channel FP8-PV smoothing (S_V=4 => |vs| <= ~4; v_scale >= 1e-6 keeps inv finite). */
    const int64_t vch_off = static_cast<int64_t>(head) * kSG_D + lane * 4;
    float4 vmc4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 ivs4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (kFp8Pv) {
        vmc4 = *reinterpret_cast<const float4*>(v_mean_ch + vch_off);
        float4 vsc4 = *reinterpret_cast<const float4*>(v_scale_ch + vch_off);
        ivs4.x = 1.0f / fmaxf(vsc4.x, 1e-6f);
        ivs4.y = 1.0f / fmaxf(vsc4.y, 1e-6f);
        ivs4.z = 1.0f / fmaxf(vsc4.z, 1e-6f);
        ivs4.w = 1.0f / fmaxf(vsc4.w, 1e-6f);
    }
    /* Silence set-but-unused across template instantiations. */
    (void)v_sc; (void)inv_v_sc; (void)vmc4; (void)ivs4;

    const float km0 = s_km[lane * 4 + 0];
    const float km1 = s_km[lane * 4 + 1];
    const float km2 = s_km[lane * 4 + 2];
    const float km3 = s_km[lane * 4 + 3];
    float acc_k0 = 0.0f, acc_k1 = 0.0f, acc_k2 = 0.0f, acc_k3 = 0.0f;
    float acc_v0 = 0.0f, acc_v1 = 0.0f, acc_v2 = 0.0f, acc_v3 = 0.0f;
    float acc_knorm = 0.0f;

    int64_t h_base = static_cast<int64_t>(head) * N_kv_pad;
    int64_t hc = static_cast<int64_t>(head) * kSG_D + lane * 4;
    for (int32_t r = warp; r < kSG_Bc; r += 4) {
        int32_t gr = t0 + r;
        int64_t dst_row = (h_base + gr) * kSG_D + lane * 4;
        if (gr < N_kv) {
            const __nv_bfloat16* kp = (gr < N_q)
                ? (qkv + static_cast<int64_t>(gr) * stride_qkv + Hdim + hc)
                : (kv_ref + static_cast<int64_t>(gr - N_q) * stride_ref + hc);
            uint2 kraw = *reinterpret_cast<const uint2*>(kp);
            __nv_bfloat162 kh0, kh1;
            memcpy(&kh0, &kraw.x, 4); memcpy(&kh1, &kraw.y, 4);
            float2 kf0 = __bfloat1622float2(kh0), kf1 = __bfloat1622float2(kh1);
            float k0 = kf0.x - km0, k1 = kf0.y - km1, k2 = kf1.x - km2, k3 = kf1.y - km3;
            float amax = fmaxf(fmaxf(fabsf(k0), fabsf(k1)), fmaxf(fabsf(k2), fabsf(k3)));
            amax = warp_max_f(amax);
            float sc = fmaxf(amax * (1.0f / 127.0f), 1e-30f);
            float inv_sc = 1.0f / sc;
            if (lane == 0) k_scale[h_base + gr] = sc;
            uint32_t pk =
                static_cast<uint32_t>(static_cast<uint8_t>(q_i8(k0, inv_sc))) |
                (static_cast<uint32_t>(static_cast<uint8_t>(q_i8(k1, inv_sc))) << 8) |
                (static_cast<uint32_t>(static_cast<uint8_t>(q_i8(k2, inv_sc))) << 16) |
                (static_cast<uint32_t>(static_cast<uint8_t>(q_i8(k3, inv_sc))) << 24);
            *reinterpret_cast<uint32_t*>(k_i8 + dst_row) = pk;

            uint2 vraw = *reinterpret_cast<const uint2*>(kp + Hdim);
            __nv_bfloat162 vh0, vh1;
            memcpy(&vh0, &vraw.x, 4); memcpy(&vh1, &vraw.y, 4);
            float2 vf0 = __bfloat1622float2(vh0), vf1 = __bfloat1622float2(vh1);
            float vs0, vs1, vs2, vs3;
            if constexpr (kFp8Pv) {
                /* W12a: per-channel smoothed V -> e4m3 (non-finite -> 0, satfinite clamps the rest). */
                vs0 = (vf0.x - vmc4.x) * ivs4.x; if (!isfinite(vs0)) vs0 = 0.0f;
                vs1 = (vf0.y - vmc4.y) * ivs4.y; if (!isfinite(vs1)) vs1 = 0.0f;
                vs2 = (vf1.x - vmc4.z) * ivs4.z; if (!isfinite(vs2)) vs2 = 0.0f;
                vs3 = (vf1.y - vmc4.w) * ivs4.w; if (!isfinite(vs3)) vs3 = 0.0f;
                uint32_t vp8 = cvt_f32x4_e4m3x4(vs0, vs1, vs2, vs3);
                *reinterpret_cast<uint32_t*>(&s_v8[perm16(r)][lane * 4]) = vp8;
            } else {
                vs0 = vf0.x * inv_v_sc; vs1 = vf0.y * inv_v_sc;
                vs2 = vf1.x * inv_v_sc; vs3 = vf1.y * inv_v_sc;
                uint2 vo;
                vo.x = pack_f16x2_u32(vs0, vs1);
                vo.y = pack_f16x2_u32(vs2, vs3);
                *reinterpret_cast<uint2*>(v_f16 + dst_row) = vo;
            }

            if (k_summary != nullptr) {
                acc_k0 += k0; acc_k1 += k1; acc_k2 += k2; acc_k3 += k3;
                acc_v0 += vs0; acc_v1 += vs1; acc_v2 += vs2; acc_v3 += vs3;
                if (k_sim != nullptr) {
                    float kn2 = warp_sum_f(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
                    if (lane == 0) acc_knorm += sqrtf(fmaxf(kn2, 0.0f));
                }
            }
        } else {
            if (lane == 0) k_scale[h_base + gr] = 0.0f;
            *reinterpret_cast<uint32_t*>(k_i8 + dst_row) = 0u;
            if constexpr (kFp8Pv) {
                /* W12a: padded rows quantize to exact zero in the permuted FP8 tile. */
                *reinterpret_cast<uint32_t*>(&s_v8[perm16(r)][lane * 4]) = 0u;
            } else {
                *reinterpret_cast<uint2*>(v_f16 + dst_row) = make_uint2(0u, 0u);
            }
        }
    }
    if constexpr (kFp8Pv) {
        /* W12a: coalesced-uint4 transpose s_v8[q][c] -> v_fp8[c][q] ([H,n_kt,128,64], reusing v_f16). */
        __syncthreads();
        const uint8_t* s_v8_b = reinterpret_cast<const uint8_t*>(s_v8);
        uint8_t* dst = reinterpret_cast<uint8_t*>(v_f16)
                    + (static_cast<int64_t>(head) * n_kt + kt) * static_cast<int64_t>(kSG_D) * kSG_Bc;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int L = tid + it * 128;      /* 0..511 uint4 slots */
            const int c = L >> 2;              /* channel row 0..127 */
            const int q0 = (L & 3) << 4;       /* token-position start 0..48 */
            uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
            #pragma unroll
            for (int i = 0; i < 4; ++i) w0 |= static_cast<uint32_t>(s_v8_b[(q0 + i) * 132 + c]) << (i * 8);
            #pragma unroll
            for (int i = 0; i < 4; ++i) w1 |= static_cast<uint32_t>(s_v8_b[(q0 + 4 + i) * 132 + c]) << (i * 8);
            #pragma unroll
            for (int i = 0; i < 4; ++i) w2 |= static_cast<uint32_t>(s_v8_b[(q0 + 8 + i) * 132 + c]) << (i * 8);
            #pragma unroll
            for (int i = 0; i < 4; ++i) w3 |= static_cast<uint32_t>(s_v8_b[(q0 + 12 + i) * 132 + c]) << (i * 8);
            *reinterpret_cast<uint4*>(dst + c * kSG_Bc + q0) = make_uint4(w0, w1, w2, w3);
        }
    }
    if (k_summary != nullptr) {
        s_ksum[warp][lane * 4 + 0] = acc_k0;
        s_ksum[warp][lane * 4 + 1] = acc_k1;
        s_ksum[warp][lane * 4 + 2] = acc_k2;
        s_ksum[warp][lane * 4 + 3] = acc_k3;
        s_vsum[warp][lane * 4 + 0] = acc_v0;
        s_vsum[warp][lane * 4 + 1] = acc_v1;
        s_vsum[warp][lane * 4 + 2] = acc_v2;
        s_vsum[warp][lane * 4 + 3] = acc_v3;
        if (k_sim != nullptr && lane == 0) s_knorm[warp] = acc_knorm;
        __syncthreads();
        int32_t live = N_kv - t0;
        if (live > kSG_Bc) live = kSG_Bc;
        float inv_live = (live > 0) ? (1.0f / static_cast<float>(live)) : 0.0f;
        int64_t soff = (static_cast<int64_t>(head) * n_kt + kt) * kSG_D + tid;
        float km_sum = ((s_ksum[0][tid] + s_ksum[1][tid]) + s_ksum[2][tid]) + s_ksum[3][tid];
        float vm_sum = ((s_vsum[0][tid] + s_vsum[1][tid]) + s_vsum[2][tid]) + s_vsum[3][tid];
        float km_val = km_sum * inv_live;
        k_summary[soff] = km_val;
        v_summary[soff] = vm_sum * inv_live;
        if (k_sim != nullptr) {
            float sq = warp_sum_f(km_val * km_val);
            if (lane == 0) s_kmean_sq[warp] = sq;
            __syncthreads();
            if (tid == 0) {
                float kn_sum = ((s_knorm[0] + s_knorm[1]) + s_knorm[2]) + s_knorm[3];
                float mean_norm = sqrtf(fmaxf(s_kmean_sq[0] + s_kmean_sq[1] + s_kmean_sq[2] + s_kmean_sq[3], 0.0f));
                float avg_norm  = kn_sum * inv_live;
                float r_sim = (avg_norm > 1e-6f) ? fminf(mean_norm / avg_norm, 1.0f) : 1.0f;
                k_sim[static_cast<int64_t>(head) * n_kt + kt] = isfinite(r_sim) ? r_sim : 0.0f;
            }
        }
    }
}

/* Dynamic SMEM byte sizes (K-15a: both paths are 1-stage zero-SMEM staggered cp.async):
 *   Dense (1-stage staggered):       s_k[1][64][128](8192)  + s_v[1][64][128](16384)
 *                                    + s_ksc[64](256) + s_qsc[128](512) = 25,344 B (24.75 KiB)
 *   Sol   (1-stage + centroids):     s_k[1][64][128](8192)  + s_v[1][64][128](16384)
 *                                    + s_ksc[64](256) + s_qsc[128](512) + s_qmean[128](512)
 *                                    + s_ps[16](64) + s_pscore[512](2048) = 27,968 B
 */
constexpr size_t kSmemDenseBytes = 1u * 8192u + 1u * 16384u + 1u * 256u + 512u;
constexpr size_t kSmemSolBytes   = 1u * 8192u + 1u * 16384u + 1u * 256u + 512u + 512u + 64u + 2048u;

/* Wave FD-W12a: FP8-PV SMEM budgets — s_v shrinks 16384 -> 8192 B ([64 tok][64 ch] e4m3);
 * Q staging (16,384 B) & the kEmitNvfp4 warp-private slices (max offset 16,384 B) still fit! */
constexpr size_t kSmemDenseFp8Bytes = 1u * 8192u + 1u * 8192u + 1u * 256u + 512u;          /* 17,152 B */
/* W12a P0: +tail so the Sol&&!kPreQuantQ per-warp q-mean scratch can alias s_ps @17,664 B and end at 21,760 B
 * (s_ps/s_pscore/q-mean-scratch lifetimes are disjoint, separated by __syncthreads()). */
constexpr size_t kSmemSolFp8Bytes   = kSmemDenseFp8Bytes + 512u + 4096u;                    /* 21,760 B */

/* K-13b: SMEM score cache for SOL prologue (covers up to N=32768 tokens). */
constexpr int kSolScoreCap = 512;
static_assert((1u * (8192u + 16384u) + 1u * 256u + 512u) % 16u == 0u,
              "s_qmean must be 16-byte aligned for float4 loads");

/* ---- Shared inline tile compute: QK^T (m16n8k32.s8, kd-outer 8-way ILP!)
 *      -> online softmax (exact m-shift overflow guard!)
 *      -> PV (2x-rate FP16 MMA accumulating DIRECTLY into packed FP16 o_reg[16][2], kp-outer 16-way ILP!) ---- */
/* K-14a: QK^T + online softmax half (touches ONLY sk_stage/s_ksc — NEVER sv_stage!).
 * Wave FD-W12a: kFp8Pv=true switches the m-shift guard to l>64 (S_P=64 keeps |o_fp16|<=32768)
 * and packs s_reg[8][4] straight into the e4m3 A-fragment p_reg[0..1][0..3] (ZERO shuffles). */
template <bool kCheckMask, bool kFp8Pv>
static __device__ __forceinline__ void sage_compute_qk_softmax(
    const uint4* __restrict__ sk_stage,
    const float* __restrict__ s_ksc,
    const uint32_t q_reg[4][4],
    float qsc0, float qsc1,
    int32_t k_row0, int32_t N,
    int lane, int t2,
    float& m0, float& m1,
    float& l0, float& l1,
    uint32_t o_reg[16][2],
    uint32_t p_reg[4][4])
{
    const int ldm_r = lane & 15;
    const int ldm_c = lane >> 4;

    float s_reg[8][4];
    float rm0 = -1e30f, rm1 = -1e30f;

    /* Compute 2 n8 tiles (16 K cols) at a time so int32 acc uses 8 regs instead of 32
     * (enables REG:128 / 2 CTAs per SM: +14% dense & +32% Sol vs 1 CTA/SM on sm_120). */
    #pragma unroll
    for (int jb2 = 0; jb2 < 4; ++jb2) {
        int32_t acc0[4] = {0, 0, 0, 0};
        int32_t acc1[4] = {0, 0, 0, 0};
        int kr = jb2 * 16 + ldm_r;
        #pragma unroll
        for (int kd = 0; kd < 4; ++kd) {
            int kc = kd * 2 + ldm_c;
            uint32_t kf[4];
            ldmatrix_x4(kf, &sk_stage[kr * 8 + swz8(kr, kc)]);
            mma_m16n8k32_s8(acc0, q_reg[kd], kf[0], kf[2], acc0);
            mma_m16n8k32_s8(acc1, q_reg[kd], kf[1], kf[3], acc1);
        }
        int j0 = jb2 * 2;
        int j1 = j0 + 1;
        int c0 = j0 * 8 + t2;
        int c1 = j1 * 8 + t2;
        float2 ks0 = *reinterpret_cast<const float2*>(&s_ksc[c0]);
        float2 ks1 = *reinterpret_cast<const float2*>(&s_ksc[c1]);
        float v00 = static_cast<float>(acc0[0]) * (qsc0 * ks0.x);
        float v01 = static_cast<float>(acc0[1]) * (qsc0 * ks0.y);
        float v10 = static_cast<float>(acc0[2]) * (qsc1 * ks0.x);
        float v11 = static_cast<float>(acc0[3]) * (qsc1 * ks0.y);
        float w00 = static_cast<float>(acc1[0]) * (qsc0 * ks1.x);
        float w01 = static_cast<float>(acc1[1]) * (qsc0 * ks1.y);
        float w10 = static_cast<float>(acc1[2]) * (qsc1 * ks1.x);
        float w11 = static_cast<float>(acc1[3]) * (qsc1 * ks1.y);
        if constexpr (kCheckMask) {
            if (k_row0 + c0     >= N) { v00 = -1e30f; v10 = -1e30f; }
            if (k_row0 + c0 + 1 >= N) { v01 = -1e30f; v11 = -1e30f; }
            if (k_row0 + c1     >= N) { w00 = -1e30f; w10 = -1e30f; }
            if (k_row0 + c1 + 1 >= N) { w01 = -1e30f; w11 = -1e30f; }
        }
        s_reg[j0][0] = v00; s_reg[j0][1] = v01; s_reg[j0][2] = v10; s_reg[j0][3] = v11;
        s_reg[j1][0] = w00; s_reg[j1][1] = w01; s_reg[j1][2] = w10; s_reg[j1][3] = w11;
        rm0 = fmaxf(rm0, fmaxf(fmaxf(v00, v01), fmaxf(w00, w01)));
        rm1 = fmaxf(rm1, fmaxf(fmaxf(v10, v11), fmaxf(w10, w11)));
    }

    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

    /* Exact mathematically invariant m-shift guard: FP16-PV keeps l <= ~640 (|o| <= 2560 << 65504);
     * W12a FP8-PV scales P by S_P=64 -> guard at l>64 keeps |o_fp16| <= ~32768 for ALL N. */
    const float l_shift_guard = kFp8Pv ? 64.0f : 512.0f;
    float m0_new = fmaxf(m0, rm0) + ((l0 > l_shift_guard) ? 4.0f : 0.0f);
    float m1_new = fmaxf(m1, rm1) + ((l1 > l_shift_guard) ? 4.0f : 0.0f);
    float a0 = (l0 > 0.0f) ? fast_exp2f(m0 - m0_new) : 0.0f;
    float a1 = (l1 > 0.0f) ? fast_exp2f(m1 - m1_new) : 0.0f;
    m0 = m0_new;
    m1 = m1_new;

    uint32_t a0_h2 = pack_f16x2_u32(a0, a0);
    uint32_t a1_h2 = pack_f16x2_u32(a1, a1);
    #pragma unroll
    for (int od = 0; od < 16; ++od) {
        o_reg[od][0] = hmul2_u32(o_reg[od][0], a0_h2);
        o_reg[od][1] = hmul2_u32(o_reg[od][1], a1_h2);
    }

    /* Convert s_reg[8][4] (32 regs) -> PV A-operand BEFORE PV so s_reg dies immediately! */
    float ps0 = 0.0f, ps1 = 0.0f;
    if constexpr (kFp8Pv) {
        /* W12a: direct zero-shuffle pack into p_reg[2][4] with S_P=64 scaling via 8x packed
         * cvt_f32x4_e4m3x4 (one per A-register word). perm16(k)&3 == k_bit0|(k_bit3<<1), t2 even,
         * and cc confined to one aligned 8-block per j make word r of k-group kp take exactly
         * q[kp*4+(r>>1)*2 .. +1][(r&1)*2 .. +1] in ascending byte order (verified vs perm_inv). */
        #pragma unroll
        for (int kp = 0; kp < 2; ++kp) {
            const int jb = kp * 4;   /* first n-tile of this k-group */
            float q[4][4];           /* q[jj][e]: softmax prob of n-tile jb+jj under m-slot e */
            #pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float mv = (e < 2) ? m0 : m1;
                    q[jj][e] = fast_exp2f(s_reg[jb + jj][e] - mv);
                    if (e < 2) ps0 += q[jj][e]; else ps1 += q[jj][e];
                }
            }
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int b0 = (r >> 1) * 2, e0 = (r & 1) * 2;
                p_reg[kp][r] = cvt_f32x4_e4m3x4(
                    q[b0 + 0][e0]     * kSageFP8PScale, q[b0 + 0][e0 + 1] * kSageFP8PScale,
                    q[b0 + 1][e0]     * kSageFP8PScale, q[b0 + 1][e0 + 1] * kSageFP8PScale);
            }
        }
    } else {
        #pragma unroll
        for (int kp = 0; kp < 4; ++kp) {
            int j0 = kp * 2, j1 = j0 + 1;
            float p00 = fast_exp2f(s_reg[j0][0] - m0);
            float p01 = fast_exp2f(s_reg[j0][1] - m0);
            float p10 = fast_exp2f(s_reg[j0][2] - m1);
            float p11 = fast_exp2f(s_reg[j0][3] - m1);
            float q00 = fast_exp2f(s_reg[j1][0] - m0);
            float q01 = fast_exp2f(s_reg[j1][1] - m0);
            float q10 = fast_exp2f(s_reg[j1][2] - m1);
            float q11 = fast_exp2f(s_reg[j1][3] - m1);
            ps0 += (p00 + p01) + (q00 + q01);
            ps1 += (p10 + p11) + (q10 + q11);
            p_reg[kp][0] = pack_f16x2_u32(p00, p01);
            p_reg[kp][1] = pack_f16x2_u32(p10, p11);
            p_reg[kp][2] = pack_f16x2_u32(q00, q01);
            p_reg[kp][3] = pack_f16x2_u32(q10, q11);
        }
    }
    ps0 += __shfl_xor_sync(0xffffffffu, ps0, 1);
    ps0 += __shfl_xor_sync(0xffffffffu, ps0, 2);
    ps1 += __shfl_xor_sync(0xffffffffu, ps1, 1);
    ps1 += __shfl_xor_sync(0xffffffffu, ps1, 2);
    l0 = l0 * a0 + ps0;
    l1 = l1 * a1 + ps1;
}

/* K-14a: PV half (touches ONLY sv_stage/p_reg — NEVER sk_stage/s_ksc!).
 * Wave FD-W12a: kFp8Pv=true runs the 2x-rate e4m3 PV on the channel-major [128 ch][64 tok] tile
 * with NON-transposed ldmatrix_x4 (NEVER .trans on FP8 — it transposes b16 pairs!). */
template <bool kFp8Pv>
static __device__ __forceinline__ void sage_compute_pv(
    const uint4* __restrict__ sv_stage,
    const uint32_t p_reg[4][4],
    int lane,
    uint32_t o_reg[16][2])
{
    if constexpr (kFp8Pv) {
        /* Per-lane ldmatrix addresses: lanes 0-7 -> X.b0, 8-15 -> Y.b0, 16-23 -> X.b1, 24-31 -> Y.b1
         * (X/Y = the two adjacent n8 channel tiles of od2). */
        #pragma unroll
        for (int kp = 0; kp < 2; ++kp) {
            #pragma unroll
            for (int od2 = 0; od2 < 8; ++od2) {
                const int c0n = od2 * 16;                                        /* first channel row */
                const int rr = c0n + (lane & 7) + (((lane >> 3) & 1) << 3);      /* channel row 0..127 */
                const int tokoff = kp * 32 + (((lane >> 4) & 1) << 4);           /* token byte offset */
                const int c = tokoff >> 4;                                       /* uint4 index in row */
                uint32_t vf[4];
                ldmatrix_x4(vf, &sv_stage[rr * 4 + swz4(rr, c)]);
                mma_m16n8k32_fp8_f16(o_reg[od2 * 2 + 0], p_reg[kp], vf[0], vf[2], o_reg[od2 * 2 + 0]);
                mma_m16n8k32_fp8_f16(o_reg[od2 * 2 + 1], p_reg[kp], vf[1], vf[3], o_reg[od2 * 2 + 1]);
            }
        }
    } else {
        const int ldm_r = lane & 15;
        const int ldm_c = lane >> 4;
        #pragma unroll
        for (int kp = 0; kp < 4; ++kp) {
            int vr = kp * 16 + ldm_r;
            #pragma unroll
            for (int od2 = 0; od2 < 8; ++od2) {
                int c16 = od2 * 2 + ldm_c;
                uint32_t vf[4];
                ldmatrix_x4_trans(vf, &sv_stage[vr * 16 + swz8(vr, c16)]);
                mma_m16n8k16_f16(o_reg[od2 * 2 + 0], p_reg[kp], vf[0], vf[1], o_reg[od2 * 2 + 0]);
                mma_m16n8k16_f16(o_reg[od2 * 2 + 1], p_reg[kp], vf[2], vf[3], o_reg[od2 * 2 + 1]);
            }
        }
    }
}

template <bool kCheckMask, bool kFp8Pv>
static __device__ __forceinline__ void sage_compute_tile(
    const uint4* __restrict__ sk_stage,
    const uint4* __restrict__ sv_stage,
    const float* __restrict__ s_ksc,
    const uint32_t q_reg[4][4],
    float qsc0, float qsc1,
    int32_t k_row0, int32_t N,
    int lane, int t2,
    float& m0, float& m1,
    float& l0, float& l1,
    uint32_t o_reg[16][2])
{
    uint32_t p_reg[kFp8Pv ? 2 : 4][4];   /* W12a P1: FP8 uses only the first two A-fragments -> shrink footprint */
    sage_compute_qk_softmax<kCheckMask, kFp8Pv>(sk_stage, s_ksc, q_reg, qsc0, qsc1,
                                                k_row0, N, lane, t2, m0, m1, l0, l1, o_reg, p_reg);
    sage_compute_pv<kFp8Pv>(sv_stage, p_reg, lane, o_reg);
}

/* ---- K-22b: fused NVFP4 1-pass quantization epilogue helpers (bit-exact clone of fdit_nvfp4.cu) ---- */
struct SageNvfp4Out {
    uint8_t* q_out;
    uint8_t* bs_out;
    const __nv_bfloat16* inv_s; /* nullable [Hdim] */
    const float* d_tscale;      /* device float [1] */
    int32_t out_ng;             /* output row stride in 16-elem groups */
};

static __device__ __forceinline__ float sage_nv_abs_finite(float x) {
    return isfinite(x) ? fabsf(x) : 0.0f;
}

static __device__ __forceinline__ uint8_t sage_nv_f32_to_ue4m3_sat(float v, float* out_rounded) {
    if (!(v > 0.0f) || !isfinite(v)) { *out_rounded = 0.0f; return 0u; }
    if (v > 448.0f) v = 448.0f;
    __nv_fp8_storage_t st = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
    __half_raw hr = __nv_cvt_fp8_to_halfraw(st, __NV_E4M3);
    __half h;
    memcpy(&h, &hr, sizeof(h));
    *out_rounded = __half2float(h);
    return static_cast<uint8_t>(st);
}

static __device__ __forceinline__ uint8_t sage_nv_cvt_f32x2_to_e2m1x2(float v0_even, float v1_odd) {
    if (!isfinite(v0_even)) v0_even = 0.0f;
    if (!isfinite(v1_odd))  v1_odd  = 0.0f;
#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL)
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
        uint32_t mag = static_cast<uint32_t>(a >  0.25f)
                     + static_cast<uint32_t>(a >= 0.75f)
                     + static_cast<uint32_t>(a >  1.25f)
                     + static_cast<uint32_t>(a >= 1.75f)
                     + static_cast<uint32_t>(a >  2.50f)
                     + static_cast<uint32_t>(a >= 3.50f)
                     + static_cast<uint32_t>(a >  5.00f);
        return static_cast<uint8_t>(sign | mag);
    };
    return static_cast<uint8_t>(one(v0_even) | (one(v1_odd) << 4));
#endif
}

static __device__ __forceinline__ size_t sage_nv_swizzle_bscale_idx(int32_t r, int32_t c, int32_t n_col_blocks) {
    size_t rb     = static_cast<size_t>(r >> 7);
    size_t r_in   = static_cast<size_t>(r & 127);
    size_t cb     = static_cast<size_t>(c >> 2);
    size_t c_in   = static_cast<size_t>(c & 3);
    size_t r_sub  = r_in >> 5;
    size_t r_lane = r_in & 31;
    size_t blk    = rb * static_cast<size_t>(n_col_blocks) + cb;
    return (blk << 9) + (r_lane << 4) + (r_sub << 2) + c_in;
}

/* K-22b: quantize one warp's private 8x128 BF16 SMEM tile (2,048 B inside dead smem_raw)
 * to 0-ULP bit-exact NVFP4 E2M1 + swizzled UE4M3. All 32 lanes emit coalesced 64-B stores
 * with #pragma unroll 1 -> keeps full 2 CTAs/SM (__launch_bounds__(256, 2)) & STACK:0! */
static __device__ __forceinline__ void sage_quant_smem_8x128_nvfp4(
    const uint8_t* sw_b, int32_t row_base, int32_t head, int32_t N,
    int32_t m_pad16, int32_t n_col_blocks, float ts, int lane, const SageNvfp4Out& nv_out)
{
    auto unpack_u4 = [](uint4 u, float dst[8]) {
        uint32_t ws[4] = {u.x, u.y, u.z, u.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            __nv_bfloat162 h;
            memcpy(&h, &ws[i], 4);
            float2 f = __bfloat1622float2(h);
            dst[i * 2 + 0] = f.x;
            dst[i * 2 + 1] = f.y;
        }
    };
    #pragma unroll 1
    for (int it = 0; it < 2; ++it) {
        const int idx = it * 32 + lane; /* 0..63 = 8 rows x 8 groups */
        const int r_loc = idx >> 3;
        const int gp    = idx & 7;
        const int32_t gr    = row_base + r_loc;
        const int32_t g_col = head * 8 + gp;
        const size_t bs_idx = sage_nv_swizzle_bscale_idx(gr, g_col, n_col_blocks);
        if (gr >= N) {
            nv_out.bs_out[bs_idx] = 0u;
            if (gr < m_pad16) {
                *reinterpret_cast<uint2*>(
                    nv_out.q_out + (static_cast<int64_t>(gr) * nv_out.out_ng + g_col) * 8LL) = make_uint2(0u, 0u);
            }
            continue;
        }
        float v[16];
        const uint8_t* rp = sw_b + (r_loc * kSG_D + gp * 16) * 2;
        unpack_u4(*reinterpret_cast<const uint4*>(rp),      v);
        unpack_u4(*reinterpret_cast<const uint4*>(rp + 16), v + 8);
        if (nv_out.inv_s != nullptr) {
            const __nv_bfloat16* sp = nv_out.inv_s + head * kSG_D + gp * 16;
            float s[16];
            unpack_u4(*reinterpret_cast<const uint4*>(sp),     s);
            unpack_u4(*reinterpret_cast<const uint4*>(sp + 8), s + 8);
            #pragma unroll
            for (int i = 0; i < 16; ++i) v[i] *= s[i];
        }
        float m = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) m = fmaxf(m, sage_nv_abs_finite(v[i]));
        float bs_rnd = 0.0f;
        uint8_t bs_u8 = sage_nv_f32_to_ue4m3_sat((m / 6.0f) / ts, &bs_rnd);
        float tot = ts * bs_rnd;
        float inv = (tot > 0.0f && isfinite(tot)) ? (1.0f / tot) : 0.0f;
        uint8_t b[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            b[i] = sage_nv_cvt_f32x2_to_e2m1x2(v[i * 2 + 0] * inv, v[i * 2 + 1] * inv);
        }
        uint32_t w0 = static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 8) |
                      (static_cast<uint32_t>(b[2]) << 16) | (static_cast<uint32_t>(b[3]) << 24);
        uint32_t w1 = static_cast<uint32_t>(b[4]) | (static_cast<uint32_t>(b[5]) << 8) |
                      (static_cast<uint32_t>(b[6]) << 16) | (static_cast<uint32_t>(b[7]) << 24);
        *reinterpret_cast<uint2*>(
            nv_out.q_out + (static_cast<int64_t>(gr) * nv_out.out_ng + g_col) * 8LL) = make_uint2(w0, w1);
        nv_out.bs_out[bs_idx] = bs_u8;
    }
}

/* ---- Pass 3: Br=128, Bc=64, 8-warp (256-thr) Native INT8 SageAttention Kernel ---- */
template <bool kUseSol, bool kPreQuantQ = false, bool kEmitNvfp4 = false, bool kRect = false,
          bool kEmitLse = false, bool kFp8Pv = false>
__global__ void __launch_bounds__(256, 2)
sage_attn_int8_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const int8_t* __restrict__ k_i8,
    const float* __restrict__ k_scale,
    const __half* __restrict__ v_f16,
    const float* __restrict__ v_head_scale,
    const float* __restrict__ k_summary,
    const float* __restrict__ v_summary,
    const float* __restrict__ k_sim,
    __nv_bfloat16* __restrict__ out,
    int32_t N,
    int32_t N_pad,
    int32_t num_heads,
    float sol_tau,
    float k_sim_thr,
    const uint8_t* __restrict__ q_meta = nullptr,
    SageNvfp4Out nv_out = {},
    [[maybe_unused]] int32_t N_kv = 0,
    [[maybe_unused]] float* __restrict__ out_lse_log2 = nullptr,
    [[maybe_unused]] const float* __restrict__ d_sol_tau = nullptr,
    [[maybe_unused]] const float* __restrict__ v_mean_ch = nullptr,
    [[maybe_unused]] const float* __restrict__ v_scale_ch = nullptr)
{
    extern __shared__ uint8_t smem_raw[];
    constexpr int kBufs = 1; /* K-15a: both dense & SOL use 1-stage zero-SMEM staggered pipeline. */
    uint4* s_k = reinterpret_cast<uint4*>(smem_raw);                              /* [kBufs][64][8] uint4 */
    uint4* s_v = reinterpret_cast<uint4*>(smem_raw + kBufs * 8192u);   /* FP16: [kBufs][64][16] u4; W12a FP8: [kBufs][64 ch rows][4] u4 */
    /* W12a P0: FP8-PV shrinks s_v to 8 KiB -> s_ksc must sit right behind it (NOT the FP16 24 KiB mark!). */
    constexpr uint32_t kVSmemBytes = kFp8Pv ? 8192u : 16384u;
    float* s_ksc = reinterpret_cast<float*>(smem_raw + kBufs * (8192u + kVSmemBytes)); /* [kBufs][64] */
    float* s_qsc = s_ksc + kBufs * kSG_Bc;                                        /* [128] */
    float* s_qmean = kUseSol ? (s_qsc + kSG_Br) : nullptr;                        /* [128] */
    float* s_ps    = kUseSol ? (s_qmean + kSG_D) : nullptr;                       /* [16]: [0..7] sum_p, [8..15] sum_p2 */
    [[maybe_unused]] float* s_pscore = kUseSol ? (s_ps + 16) : nullptr;           /* [kSolScoreCap] */

    const int32_t q_blk = blockIdx.x;
    const int32_t head  = blockIdx.y;
    const int tid   = threadIdx.x; /* 0..255 */
    const int warp  = tid >> 5;    /* 0..7 */
    const int lane  = tid & 31;    /* 0..31 */
    const int g     = lane >> 2;   /* 0..7 */
    const int t2    = (lane & 3) << 1;

    const int32_t Hdim = num_heads * kSG_D;
    const int64_t stride_qkv = static_cast<int64_t>(3) * Hdim;
    const int32_t q_row0 = q_blk * kSG_Br;
    const int32_t n_kt = N_pad / kSG_Bc;
    [[maybe_unused]] const float scale_log2 = 0.08838834764831844f * 1.4426950408889634f;

    /* 1. Prologue: stage INT8 Q[128, 128] -> first 16,384 B of smem_raw (swizzled for XOR-free ldmatrix!) */
    if constexpr (kPreQuantQ) {
        /* K-21c-3: load pre-quantized INT8 Q (128 B/row via 4x LDG.E.128 per thread), q_scale, & q_summary. */
        const uint8_t* qkv_b = reinterpret_cast<const uint8_t*>(qkv);
        const int64_t row_bytes = stride_qkv * 2;
        const int64_t head_bytes = static_cast<int64_t>(head) * (kSG_D * 2);
        const int r_in_w = lane >> 3; /* 0..3 (4 rows per warp) */
        const int c16    = lane & 7;  /* 0..7 (8 x 16B = 128B per row) */
        uint4* sq_u4_w = reinterpret_cast<uint4*>(smem_raw);
        #pragma unroll
        for (int r0 = 0; r0 < kSG_Br; r0 += 32) {
            int r = r0 + warp * 4 + r_in_w;
            int32_t gr = q_row0 + r;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (gr < N) {
                v = *reinterpret_cast<const uint4*>(
                    qkv_b + static_cast<int64_t>(gr) * row_bytes + head_bytes + c16 * 16);
            }
            sq_u4_w[r * 8 + swz8(r, c16)] = v;
        }
        if (tid < kSG_Br) {
            int32_t gr = q_row0 + tid;
            s_qsc[tid] = (gr < N) ? reinterpret_cast<const float*>(q_meta)[static_cast<int64_t>(head) * N_pad + gr] : 0.0f;
        }
    } else {
        int8_t* sq_bytes = reinterpret_cast<int8_t*>(smem_raw);
        [[maybe_unused]] float qm_acc0 = 0.0f, qm_acc1 = 0.0f, qm_acc2 = 0.0f, qm_acc3 = 0.0f;
        for (int r = warp; r < kSG_Br; r += 8) {
            int32_t gr = q_row0 + r;
            int c16 = lane >> 2; /* 0..7 */
            int sub = lane & 3;  /* 0..3 (x4 bytes inside 16-B chunk) */
            int swz_off = (r * 8 + swz8(r, c16)) * 16 + sub * 4;
            if (gr < N) {
                int64_t qoff = static_cast<int64_t>(gr) * stride_qkv + static_cast<int64_t>(head) * kSG_D + lane * 4;
                uint2 qraw = *reinterpret_cast<const uint2*>(qkv + qoff);
                __nv_bfloat162 h0, h1;
                memcpy(&h0, &qraw.x, 4); memcpy(&h1, &qraw.y, 4);
                float2 f0 = __bfloat1622float2(h0), f1 = __bfloat1622float2(h1);
                float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
                amax = warp_max_f(amax);
                float sc = fmaxf(amax * (1.0f / 127.0f), 1e-30f);
                float inv_sc = 1.0f / sc;
                if (lane == 0) s_qsc[r] = sc * scale_log2;
                uint32_t pq =
                    static_cast<uint32_t>(static_cast<uint8_t>(q_i8(f0.x, inv_sc))) |
                    (static_cast<uint32_t>(static_cast<uint8_t>(q_i8(f0.y, inv_sc))) << 8) |
                    (static_cast<uint32_t>(static_cast<uint8_t>(q_i8(f1.x, inv_sc))) << 16) |
                    (static_cast<uint32_t>(static_cast<uint8_t>(q_i8(f1.y, inv_sc))) << 24);
                *reinterpret_cast<uint32_t*>(sq_bytes + swz_off) = pq;
                if constexpr (kUseSol) {
                    qm_acc0 += f0.x; qm_acc1 += f0.y; qm_acc2 += f1.x; qm_acc3 += f1.y;
                }
            } else {
                if (lane == 0) s_qsc[r] = 0.0f;
                *reinterpret_cast<uint32_t*>(sq_bytes + swz_off) = 0u;
            }
        }
        if constexpr (kUseSol) {
            /* K-1/W12a P0: per-warp q-mean slots (8*128*4 = 4096 B). FP16 aliases the dead gap
             * [16384, 24576); FP8-Sol packs tight -> alias onto s_ps (kSmemSolFp8Bytes=21,760 B). */
            float* s_qm_w = reinterpret_cast<float*>(kFp8Pv ? static_cast<void*>(s_ps)
                                                            : reinterpret_cast<void*>(smem_raw + 16384u));
            if constexpr (!kFp8Pv) {
                static_assert(8192u + 16384u >= 16384u + 8u * kSG_D * sizeof(float),
                              "s_qm_w alias must fit inside the dead SMEM gap before s_ksc");
            }
            /* K-1: unconditional per-warp stores -> bit-exact q-mean (no atomicAdd race). */
            s_qm_w[warp * kSG_D + lane * 4 + 0] = qm_acc0;
            s_qm_w[warp * kSG_D + lane * 4 + 1] = qm_acc1;
            s_qm_w[warp * kSG_D + lane * 4 + 2] = qm_acc2;
            s_qm_w[warp * kSG_D + lane * 4 + 3] = qm_acc3;
        }
    }
    __syncthreads();

    /* Load Q_i8[16, 128] per warp via 4 bank-conflict-free ldmatrix.x4 instructions! */
    uint32_t q_reg[4][4];
    const int ldm_r = lane & 15;
    const int ldm_c = lane >> 4;
    const int qr = warp * 16 + ldm_r;
    const uint4* sq_u4 = reinterpret_cast<const uint4*>(smem_raw);
    #pragma unroll
    for (int kd = 0; kd < 4; ++kd) {
        ldmatrix_x4(q_reg[kd], &sq_u4[qr * 8 + swz8(qr, kd * 2 + ldm_c)]);
    }
    const int wr0 = warp * 16 + g;
    const int wr1 = wr0 + 8;

    [[maybe_unused]] float sol_thr = -1e30f;
    if constexpr (kUseSol) {
        int32_t qlive = N - q_row0;
        if (qlive > kSG_Br) qlive = kSG_Br;
        float inv_ql = (qlive > 0) ? (1.0f / static_cast<float>(qlive)) : 0.0f;
        if constexpr (kPreQuantQ) {
            if (tid < kSG_D) {
                size_t Hsz = static_cast<size_t>(num_heads);
                int32_t n_qt = (N + kSG_Br - 1) / kSG_Br;
                size_t qsc_bytes = align256(Hsz * static_cast<size_t>(N_pad) * sizeof(float));
                size_t qsm_bytes = align256(Hsz * static_cast<size_t>(n_qt) * kSG_D * sizeof(float));
                const float* q_sum_l = reinterpret_cast<const float*>(q_meta + qsc_bytes);
                const float* q_sum_r = reinterpret_cast<const float*>(q_meta + qsc_bytes + qsm_bytes);
                int64_t qoff = (static_cast<int64_t>(head) * n_qt + q_blk) * kSG_D + tid;
                s_qmean[tid] = (q_sum_l[qoff] + q_sum_r[qoff]) * inv_ql;
            }
        } else {
            /* K-1/W12a P0: strict ascending warp-order FP32 reduction of per-warp q-mean slots
             * (same alias as the store site: dead gap for FP16, s_ps tail for FP8-Sol). */
            float* s_qm_w = reinterpret_cast<float*>(kFp8Pv ? static_cast<void*>(s_ps)
                                                            : reinterpret_cast<void*>(smem_raw + 16384u));
            if (tid < kSG_D) {
                float qs = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) qs += s_qm_w[w * kSG_D + tid];
                s_qmean[tid] = qs * inv_ql;
            }
        }
        __syncthreads();

        /* K-13b: Parallel 8-warp prologue — eliminates ~276 __syncthreads() barriers.
 * Each warp handles kt = warp, warp+8, ...; lane loads 4 scalars from s_qmean & k_summary.
 * fix1: exact per-group warp_sum_f dot (0-ULP identical to baseline p0+p1+p2+p3)*scale_log2. */
        const float qm0 = s_qmean[lane + 0], qm1 = s_qmean[lane + 32],
                    qm2 = s_qmean[lane + 64], qm3 = s_qmean[lane + 96]; /* hoist once, 4 regs */
        float w_sum_p = 0.0f, w_sum_p2 = 0.0f;
        int64_t hb_sum = static_cast<int64_t>(head) * n_kt;
        for (int32_t kt = warp; kt < n_kt; kt += 8) {
            const float* ksp = k_summary + (hb_sum + kt) * kSG_D;
            float p0 = warp_sum_f(qm0 * ksp[lane + 0]);
            float p1 = warp_sum_f(qm1 * ksp[lane + 32]);
            float p2 = warp_sum_f(qm2 * ksp[lane + 64]);
            float p3 = warp_sum_f(qm3 * ksp[lane + 96]);
            float sc = (p0 + p1 + p2 + p3) * scale_log2;
            if (lane == 0) {
                w_sum_p += sc;
                w_sum_p2 += sc * sc;
                if (kt < kSolScoreCap) s_pscore[kt] = sc;
            }
        }
        __syncthreads(); /* publish s_pscore before the ascending reduction reads it */
        float sum_p, sum_p2;
        if (n_kt <= kSolScoreCap) {
            /* fix1: strict ascending per-thread FP32 reduction over s_pscore — 0-ULP
             * bit-identical to the original scalar baseline; uniform SMEM broadcast, no extra barrier. */
            sum_p = 0.0f; sum_p2 = 0.0f;
            for (int32_t kt = 0; kt < n_kt; ++kt) {
                float sc = s_pscore[kt];
                sum_p += sc;
                sum_p2 += sc * sc;
            }
        } else {
            /* Huge N (>32,768): deterministic 8-warp reduction via s_ps[0..15]. */
            if (lane == 0) {
                s_ps[warp] = w_sum_p;
                s_ps[8 + warp] = w_sum_p2;
            }
            __syncthreads();
            sum_p = ((s_ps[0] + s_ps[1]) + s_ps[2] + s_ps[3]) + ((s_ps[4] + s_ps[5]) + s_ps[6] + s_ps[7]);
            sum_p2 = ((s_ps[8] + s_ps[9]) + s_ps[10] + s_ps[11]) + ((s_ps[12] + s_ps[13]) + s_ps[14] + s_ps[15]);
        }
        float mean_p = sum_p / static_cast<float>(n_kt);
        float var_p = fmaxf(sum_p2 / static_cast<float>(n_kt) - mean_p * mean_p, 1e-6f);
        const float eff_tau = (d_sol_tau != nullptr) ? __ldg(d_sol_tau) : sol_tau;
        sol_thr = mean_p + eff_tau * sqrtf(var_p);
    }
    __syncthreads(); /* All warps done reading Q from smem_raw before K/V cp.async overwrites it! */

    const float qsc0 = s_qsc[wr0];
    const float qsc1 = s_qsc[wr1];

    uint32_t o_reg[16][2];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        o_reg[j][0] = 0u; o_reg[j][1] = 0u;
    }
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f;

    const int64_t h_base = static_cast<int64_t>(head) * N_pad;

    /* K-15a: shared 1-stage staggered cp.async helpers (dense & SOL). */
    auto issue_k = [&](int32_t kt) {
        const int32_t k_row0 = kt * kSG_Bc;
        const int r0 = tid >> 3, c0 = tid & 7;
        const uint32_t sk_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_k[r0 * 8 + swz8(r0, c0)]));
        const int8_t* kp = k_i8 + (h_base + k_row0 + r0) * kSG_D + (c0 << 4);
        cp_async_cg_16_off<0>(sk_addr, kp);
        cp_async_cg_16_off<4096>(sk_addr, kp);
        cp_async_commit();
        if (tid < kSG_Bc) s_ksc[tid] = k_scale[h_base + k_row0 + tid];
    };
    auto issue_v = [&](int32_t kt) {
        const int32_t k_row0 = kt * kSG_Bc;
        if constexpr (kFp8Pv) {
            /* W12a: channel-major FP8 tile [128 ch][64 tok] e4m3 (8 KiB): r0 = channel row 0..63
             * (+64 via the 4096 B offset on BOTH smem & gmem), swz4 kills bank conflicts. */
            const int r0 = tid >> 2, c0 = tid & 3;
            const uint32_t sv_addr = static_cast<uint32_t>(
                __cvta_generic_to_shared(&s_v[r0 * 4 + swz4(r0, c0)]));
            const uint8_t* vp = reinterpret_cast<const uint8_t*>(v_f16)
                              + (static_cast<int64_t>(head) * n_kt + kt) * static_cast<int64_t>(kSG_D) * kSG_Bc
                              + static_cast<int64_t>(r0) * kSG_Bc + (c0 << 4);
            cp_async_cg_16_off<0>(sv_addr, vp);
            cp_async_cg_16_off<4096>(sv_addr, vp);
            cp_async_commit();
        } else {
            const int r0 = tid >> 4, c0 = tid & 15;
            const uint32_t sv_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_v[r0 * 16 + swz8(r0, c0)]));
            const __half* vp = v_f16 + (h_base + k_row0 + r0) * kSG_D + (c0 << 3);
            cp_async_cg_16_off<0>(sv_addr, vp);
            cp_async_cg_16_off<4096>(sv_addr, vp);
            cp_async_cg_16_off<8192>(sv_addr, vp);
            cp_async_cg_16_off<12288>(sv_addr, vp);
            cp_async_commit();
        }
        (void)k_row0;
    };

    const int32_t k_len = kRect ? N_kv : N;
    if constexpr (!kUseSol) {
        /* K-15a: 1-stage zero-SMEM staggered K/V cp.async pipeline (dense).
         * s_k/s_ksc are DEAD during PV; s_v is DEAD during QK^T+softmax -> overlap both. */
        issue_k(0);
        for (int32_t kt = 0; kt < n_kt; ++kt) {
            const int32_t k_row0 = kt * kSG_Bc;
            /* Wait K(kt) landed AND all warps done reading s_v(kt-1). */
            cp_async_wait<0>();
            __syncthreads();
            /* Stream V(kt) (16 KiB) into dead s_v while computing QK^T + softmax(kt). */
            issue_v(kt);
            uint32_t p_reg[kFp8Pv ? 2 : 4][4];
            if (k_row0 + kSG_Bc <= k_len) {
                sage_compute_qk_softmax<false, kFp8Pv>(s_k, s_ksc, q_reg, qsc0, qsc1,
                                               k_row0, k_len, lane, t2, m0, m1, l0, l1, o_reg, p_reg);
            } else {
                sage_compute_qk_softmax<true, kFp8Pv>(s_k, s_ksc, q_reg, qsc0, qsc1,
                                              k_row0, k_len, lane, t2, m0, m1, l0, l1, o_reg, p_reg);
            }
            /* Wait V(kt) landed AND all warps done reading s_k/s_ksc(kt). */
            cp_async_wait<0>();
            __syncthreads();
            /* Stream K(kt+1) (8 KiB) + s_ksc into dead s_k/s_ksc while computing PV(kt). */
            if (kt + 1 < n_kt) issue_k(kt + 1);
            sage_compute_pv<kFp8Pv>(s_v, p_reg, lane, o_reg);
        }
    } else {
        /* Sol-Attn block-skipping path (force exact on diagonal pair & sink/tail text blocks!) */
        const int32_t q_kt0 = q_blk * 2;
        const int32_t q_kt1 = q_kt0 + 1;

        /* K-14a: staggered zero-SMEM K/V cp.async pipelining (SOL path only).
         * s_k/s_ksc are DEAD during PV; s_v is DEAD during QK^T+softmax -> overlap both. */
        /* Uniform tile-exactness predicate: every thread in the CTA sees the identical decision. */
        auto tile_is_exact_cached = [&](int32_t t) -> bool {
            if (t == q_kt0 || t == q_kt1 || t < 2 || t >= n_kt - 2) return true;
            if (k_sim != nullptr && k_sim[static_cast<int64_t>(head) * n_kt + t] < k_sim_thr) return true;
            if (t < kSolScoreCap && !(s_pscore[t] < sol_thr)) return true;
            return false;
        };

        if (n_kt <= kSolScoreCap) {
            /* Fast path (N <= 32,768): all scores already published in SMEM s_pscore. */
            int32_t pref_kt = -1;
            for (int32_t t = 0; t < n_kt; ++t) {
                if (tile_is_exact_cached(t)) { pref_kt = t; break; }
            }
            if (pref_kt >= 0) issue_k(pref_kt); /* stream K(pref) while prologue/skipped tiles run */
            for (int32_t kt = 0; kt < n_kt; ++kt) {
                if (kt != pref_kt) {
                    /* Skipped tile: v_summary update only — touches NO s_k/s_ksc/s_v, so the
                     * in-flight issue_k(pref_kt) keeps streaming with ZERO barriers. */
                    float pscore = s_pscore[kt];
                    int32_t live = k_len - kt * kSG_Bc;
                    if (live > kSG_Bc) live = kSG_Bc;
                    const float skip_guard = kFp8Pv ? 64.0f : 512.0f;
                    float m0_new = fmaxf(m0, pscore) + ((l0 > skip_guard) ? 4.0f : 0.0f);
                    float m1_new = fmaxf(m1, pscore) + ((l1 > skip_guard) ? 4.0f : 0.0f);
                    float a0 = (l0 > 0.0f) ? fast_exp2f(m0 - m0_new) : 0.0f;
                    float a1 = (l1 > 0.0f) ? fast_exp2f(m1 - m1_new) : 0.0f;
                    float w0 = static_cast<float>(live) * fast_exp2f(pscore - m0_new);
                    float w1 = static_cast<float>(live) * fast_exp2f(pscore - m1_new);
                    m0 = m0_new; m1 = m1_new;
                    l0 = l0 * a0 + w0;
                    l1 = l1 * a1 + w1;
                    /* W12a: exact tiles carry S_P=64-scaled P in o_reg -> skipped-tile mean updates
                     * scale w by the same factor (l/LSE stay on the UNSCALED prob scale). */
                    const float w0s = kFp8Pv ? (w0 * kSageFP8PScale) : w0;
                    const float w1s = kFp8Pv ? (w1 * kSageFP8PScale) : w1;
                    const int64_t soff = (static_cast<int64_t>(head) * n_kt + kt) * kSG_D;
                    #pragma unroll
                    for (int od = 0; od < 16; ++od) {
                        int c = od * 8 + t2;
                        float2 vv = *reinterpret_cast<const float2*>(&v_summary[soff + c]);
                        __half2 h0, h1;
                        memcpy(&h0, &o_reg[od][0], 4);
                        memcpy(&h1, &o_reg[od][1], 4);
                        float2 f0 = __half22float2(h0);
                        float2 f1 = __half22float2(h1);
                        o_reg[od][0] = pack_f16x2_u32(fmaf(w0s, vv.x, f0.x * a0), fmaf(w0s, vv.y, f0.y * a0));
                        o_reg[od][1] = pack_f16x2_u32(fmaf(w1s, vv.x, f1.x * a1), fmaf(w1s, vv.y, f1.y * a1));
                    }
                    continue;
                }
                /* EXACT tile kt == pref_kt. */
                const int32_t k_row0 = kt * kSG_Bc;
                /* Step 1: wait prefetched K(kt) AND all warps finished reading s_v of prev exact tile. */
                cp_async_wait<0>();
                __syncthreads();
                /* Step 2: stream V(kt) (16 KiB) into dead s_v while we compute QK^T + softmax. */
                issue_v(kt);
                /* Step 3: QK^T + online softmax -> p_reg (touches ONLY s_k/s_ksc, never s_v). */
                uint32_t p_reg[kFp8Pv ? 2 : 4][4];
                if (k_row0 + kSG_Bc <= k_len) {
                    sage_compute_qk_softmax<false, kFp8Pv>(s_k, s_ksc, q_reg, qsc0, qsc1,
                                                   k_row0, k_len, lane, t2, m0, m1, l0, l1, o_reg, p_reg);
                } else {
                    sage_compute_qk_softmax<true, kFp8Pv>(s_k, s_ksc, q_reg, qsc0, qsc1,
                                                  k_row0, k_len, lane, t2, m0, m1, l0, l1, o_reg, p_reg);
                }
                /* Step 4: wait V(kt) landed AND all warps finished reading s_k/s_ksc of kt. */
                cp_async_wait<0>();
                __syncthreads();
                /* Step 5: prefetch next exact tile's K into dead s_k/s_ksc during PV + skipped tiles. */
                int32_t nxt = kt + 1;
                while (nxt < n_kt && !tile_is_exact_cached(nxt)) ++nxt;
                pref_kt = (nxt < n_kt) ? nxt : -1;
                if (pref_kt >= 0) issue_k(pref_kt);
                /* Step 6: PV (touches ONLY s_v/p_reg, never s_k/s_ksc). */
                sage_compute_pv<kFp8Pv>(s_v, p_reg, lane, o_reg);
            }
        } else {
            /* Fallback (N > 32,768): keep the original single-buffered loop unchanged. */
            for (int32_t kt = 0; kt < n_kt; ++kt) {
                const int32_t k_row0 = kt * kSG_Bc;
                bool force_exact = (kt == q_kt0) || (kt == q_kt1) || (kt < 2) || (kt >= n_kt - 2);
                if (!force_exact && k_sim != nullptr) {
                    /* SpargeAttn self-similarity guard: diverse edge/text tiles (low r_sim) cancel in mean-pool -> force exact! */
                    force_exact = (k_sim[static_cast<int64_t>(head) * n_kt + kt] < k_sim_thr);
                }
                if (!force_exact) {
                    /* K-13b: read cached score from SMEM (zero global read, zero barriers) for kt < cap. */
                    float pscore;
                    const int64_t soff = (static_cast<int64_t>(head) * n_kt + kt) * kSG_D;
                    if (kt < kSolScoreCap) {
                        pscore = s_pscore[kt];
                    } else {
                        /* Fallback for huge N > 32768: recompute with warp reduction. */
                        float d = (tid < kSG_D) ? (s_qmean[tid] * k_summary[soff + tid]) : 0.0f;
                        d = warp_sum_f(d);
                        if (lane == 0 && warp < 4) s_ps[warp] = d;
                        __syncthreads();
                        pscore = (s_ps[0] + s_ps[1] + s_ps[2] + s_ps[3]) * scale_log2;
                        __syncthreads();
                    }
                    if (pscore < sol_thr) {
                        int32_t live = k_len - k_row0;
                        if (live > kSG_Bc) live = kSG_Bc;
                        const float skip_guard = kFp8Pv ? 64.0f : 512.0f;
                        float m0_new = fmaxf(m0, pscore) + ((l0 > skip_guard) ? 4.0f : 0.0f);
                        float m1_new = fmaxf(m1, pscore) + ((l1 > skip_guard) ? 4.0f : 0.0f);
                        float a0 = (l0 > 0.0f) ? fast_exp2f(m0 - m0_new) : 0.0f;
                        float a1 = (l1 > 0.0f) ? fast_exp2f(m1 - m1_new) : 0.0f;
                        float w0 = static_cast<float>(live) * fast_exp2f(pscore - m0_new);
                        float w1 = static_cast<float>(live) * fast_exp2f(pscore - m1_new);
                        m0 = m0_new; m1 = m1_new;
                        l0 = l0 * a0 + w0;
                        l1 = l1 * a1 + w1;
                        const float w0s = kFp8Pv ? (w0 * kSageFP8PScale) : w0;
                        const float w1s = kFp8Pv ? (w1 * kSageFP8PScale) : w1;
                        #pragma unroll
                        for (int od = 0; od < 16; ++od) {
                            int c = od * 8 + t2;
                            float2 vv = *reinterpret_cast<const float2*>(&v_summary[soff + c]);
                            __half2 h0, h1;
                            memcpy(&h0, &o_reg[od][0], 4);
                            memcpy(&h1, &o_reg[od][1], 4);
                            float2 f0 = __half22float2(h0);
                            float2 f1 = __half22float2(h1);
                            o_reg[od][0] = pack_f16x2_u32(fmaf(w0s, vv.x, f0.x * a0), fmaf(w0s, vv.y, f0.y * a0));
                            o_reg[od][1] = pack_f16x2_u32(fmaf(w1s, vv.x, f1.x * a1), fmaf(w1s, vv.y, f1.y * a1));
                        }
                        continue;
                    }
                }

                issue_k(kt);
                issue_v(kt);
                cp_async_wait<0>();
                __syncthreads();
                if (k_row0 + kSG_Bc <= k_len) {
                    sage_compute_tile<false, kFp8Pv>(s_k, s_v, s_ksc, q_reg, qsc0, qsc1,
                                             k_row0, k_len, lane, t2, m0, m1, l0, l1, o_reg);
                } else {
                    sage_compute_tile<true, kFp8Pv>(s_k, s_v, s_ksc, q_reg, qsc0, qsc1,
                                            k_row0, k_len, lane, t2, m0, m1, l0, l1, o_reg);
                }
                __syncthreads();
            }
        }
    }

    float inv_l0, inv_l1;
    if constexpr (kFp8Pv) {
        /* W12a: P entered the FP8 accumulator scaled by S_P=64 -> divide that back out; the
         * per-channel V dequant (val = o*inv_l*v_scale + v_mean) happens element-wise below. */
        inv_l0 = (1.0f / kSageFP8PScale) / fmaxf(l0, 1e-30f);
        inv_l1 = (1.0f / kSageFP8PScale) / fmaxf(l1, 1e-30f);
    } else {
        const float v_sc = v_head_scale[head];
        inv_l0 = v_sc / fmaxf(l0, 1e-30f);
        inv_l1 = v_sc / fmaxf(l1, 1e-30f);
    }
    [[maybe_unused]] const int32_t gr0 = q_row0 + wr0;
    [[maybe_unused]] const int32_t gr1 = q_row0 + wr1;
    if constexpr (kEmitLse) {
        if ((lane & 3) == 0 && out_lse_log2 != nullptr) {
            if (gr0 < N) out_lse_log2[static_cast<int64_t>(gr0) * num_heads + head] = m0 + log2f(fmaxf(l0, 1e-30f));
            if (gr1 < N) out_lse_log2[static_cast<int64_t>(gr1) * num_heads + head] = m1 + log2f(fmaxf(l1, 1e-30f));
        }
    }
    if constexpr (kEmitNvfp4) {
        /* K-22b: reuse dead smem_raw (16,384 B <= 24,576 B) as 8 warp-private 8x128 BF16 slices
         * (2,048 B/warp) -> coalesced 32-lane NVFP4 stores at full 2 CTAs/SM occupancy! */
        static_assert(8192u + 16384u >= 8u * 8u * kSG_D * 2u, "smem_raw fits 8 warp-private 8x128 BF16 tiles");
        __syncthreads();
        float ts = *nv_out.d_tscale;
        if (!isfinite(ts) || !(ts > 0.0f)) ts = 1.0f;
        const int32_t m_pad16 = (N + 15) & ~15;
        const int32_t n_col_blocks = (nv_out.out_ng + 3) >> 2;
        uint8_t* sw_b = smem_raw + warp * 2048u;
        uint32_t* sw_u32 = reinterpret_cast<uint32_t*>(sw_b);
        const int sub = lane & 3;
        #pragma unroll
        for (int od = 0; od < 16; ++od) {
            __half2 hh; memcpy(&hh, &o_reg[od][0], 4);
            float2 ff = __half22float2(hh);
            float v0 = ff.x * inv_l0, v1 = ff.y * inv_l0;
            if constexpr (kFp8Pv) {
                const int ch = head * kSG_D + od * 8 + t2;
                v0 = fmaf(v0, v_scale_ch[ch], v_mean_ch[ch]);
                v1 = fmaf(v1, v_scale_ch[ch + 1], v_mean_ch[ch + 1]);
            }
            sw_u32[g * 64 + od * 4 + sub] = pack_bf16x2_u32(v0, v1);
        }
        __syncwarp();
        sage_quant_smem_8x128_nvfp4(sw_b, q_row0 + warp * 16, head, N, m_pad16, n_col_blocks, ts, lane, nv_out);
        __syncwarp();
        #pragma unroll
        for (int od = 0; od < 16; ++od) {
            __half2 hh; memcpy(&hh, &o_reg[od][1], 4);
            float2 ff = __half22float2(hh);
            float v0 = ff.x * inv_l1, v1 = ff.y * inv_l1;
            if constexpr (kFp8Pv) {
                const int ch = head * kSG_D + od * 8 + t2;
                v0 = fmaf(v0, v_scale_ch[ch], v_mean_ch[ch]);
                v1 = fmaf(v1, v_scale_ch[ch + 1], v_mean_ch[ch + 1]);
            }
            sw_u32[g * 64 + od * 4 + sub] = pack_bf16x2_u32(v0, v1);
        }
        __syncwarp();
        sage_quant_smem_8x128_nvfp4(sw_b, q_row0 + warp * 16 + 8, head, N, m_pad16, n_col_blocks, ts, lane, nv_out);
    } else {
        #pragma unroll
        for (int od = 0; od < 16; ++od) {
            int col = head * kSG_D + od * 8 + t2;
            if (gr0 < N) {
                __half2 h0;
                memcpy(&h0, &o_reg[od][0], 4);
                float2 f0 = __half22float2(h0);
                float v0 = f0.x * inv_l0, v1 = f0.y * inv_l0;
                if constexpr (kFp8Pv) {
                    /* W12a: per-channel V dequant — val = o*inv_l*v_scale[h,d] + v_mean[h,d]. */
                    v0 = fmaf(v0, v_scale_ch[col], v_mean_ch[col]);
                    v1 = fmaf(v1, v_scale_ch[col + 1], v_mean_ch[col + 1]);
                }
                uint32_t u0 = pack_bf16x2_u32(v0, v1);
                *reinterpret_cast<uint32_t*>(out + static_cast<int64_t>(gr0) * Hdim + col) = u0;
            }
            if (gr1 < N) {
                __half2 h1;
                memcpy(&h1, &o_reg[od][1], 4);
                float2 f1 = __half22float2(h1);
                float v0 = f1.x * inv_l1, v1 = f1.y * inv_l1;
                if constexpr (kFp8Pv) {
                    v0 = fmaf(v0, v_scale_ch[col], v_mean_ch[col]);
                    v1 = fmaf(v1, v_scale_ch[col + 1], v_mean_ch[col + 1]);
                }
                uint32_t u1 = pack_bf16x2_u32(v0, v1);
                *reinterpret_cast<uint32_t*>(out + static_cast<int64_t>(gr1) * Hdim + col) = u1;
            }
        }
    }
}

/* [FM-36] Restore unshifted base-2 LSE after SageAttention's K - k_mean smoothing:
 *   log2(sum exp2((q . k) * s)) = log2(sum exp2((q . (k - k_mean)) * s)) + (q . k_mean) * s. */
__global__ void sage_add_q_kmean_lse_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const float* __restrict__ k_mean,
    float* __restrict__ lse_log2,
    int32_t N,
    int32_t num_heads)
{
    const int64_t work = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int64_t total = static_cast<int64_t>(N) * num_heads;
    if (work >= total) return;
    const int32_t lane = threadIdx.x & 31;
    const int32_t head = static_cast<int32_t>(work % num_heads);
    const int32_t tok  = static_cast<int32_t>(work / num_heads);
    const int32_t Hdim = num_heads * kSG_D;
    const __nv_bfloat16* qp = qkv + static_cast<int64_t>(tok) * (3 * Hdim) + head * kSG_D + lane * 4;
    const float4 km = *reinterpret_cast<const float4*>(k_mean + static_cast<int64_t>(head) * kSG_D + lane * 4);
    float acc = __bfloat162float(qp[0]) * km.x
              + __bfloat162float(qp[1]) * km.y
              + __bfloat162float(qp[2]) * km.z
              + __bfloat162float(qp[3]) * km.w;
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, mask);
    }
    if (lane == 0) {
        constexpr float kScaleLog2 = 0.08838834764831844f * 1.4426950408889634f;
        const float cur = lse_log2[work];
        lse_log2[work] = (isfinite(cur) && isfinite(acc)) ? (cur + acc * kScaleLog2) : cur;
    }
}

/* ---- W4A8 (4-bit Lloyd-Max) & W6A8 (6-bit uniform) -> INT8 On-GPU Fast Unpack (bit-exact!) ---- */
static __device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
    __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3);
    __half h;
    memcpy(&h, &hr, sizeof(h));
    return __half2float(h);
}

__global__ void unpack_w4a8_g16_kernel(
    const uint8_t* __restrict__ qdata,
    const uint8_t* __restrict__ s_rel,
    const float* __restrict__ codebook,
    int8_t* __restrict__ out_i8,
    int32_t N,
    int32_t K)
{
    __shared__ float s_cb[16];
    if (threadIdx.x < 16) {
        s_cb[threadIdx.x] = codebook ? codebook[threadIdx.x] : (static_cast<float>(threadIdx.x) - 8.0f);
    }
    __syncthreads();

    int32_t groups = K >> 4;
    int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(N) * groups;
    if (gid >= total) return;

    int32_t row = static_cast<int32_t>(gid / groups);
    int32_t grp = static_cast<int32_t>(gid - static_cast<int64_t>(row) * groups);
    float sr = fp8_e4m3_to_f32(s_rel[gid]);

    const uint8_t* src = qdata + static_cast<int64_t>(row) * (K >> 1) + (static_cast<int64_t>(grp) << 3);
    uint2 raw;
    memcpy(&raw, src, sizeof(raw));
    uint32_t words[2] = {raw.x, raw.y};
    uint32_t dst_w[4];
    #pragma unroll
    for (int w = 0; w < 2; ++w) {
        uint32_t bytes = words[w];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t b0 = (bytes >> (h * 16)) & 0xFFu;
            uint32_t b1 = (bytes >> (h * 16 + 8)) & 0xFFu;
            int8_t v0 = q_i8(s_cb[b0 & 15u], sr);
            int8_t v1 = q_i8(s_cb[(b0 >> 4) & 15u], sr);
            int8_t v2 = q_i8(s_cb[b1 & 15u], sr);
            int8_t v3 = q_i8(s_cb[(b1 >> 4) & 15u], sr);
            dst_w[w * 2 + h] =
                static_cast<uint32_t>(static_cast<uint8_t>(v0)) |
                (static_cast<uint32_t>(static_cast<uint8_t>(v1)) << 8) |
                (static_cast<uint32_t>(static_cast<uint8_t>(v2)) << 16) |
                (static_cast<uint32_t>(static_cast<uint8_t>(v3)) << 24);
        }
    }
    *reinterpret_cast<uint4*>(out_i8 + (static_cast<int64_t>(row) * K + (static_cast<int64_t>(grp) << 4))) =
        make_uint4(dst_w[0], dst_w[1], dst_w[2], dst_w[3]);
}

__global__ void unpack_w6a8_g16_kernel(
    const uint8_t* __restrict__ qdata,
    const uint8_t* __restrict__ s_rel,
    int8_t* __restrict__ out_i8,
    int32_t N,
    int32_t K)
{
    int32_t groups = K >> 4;
    int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(N) * groups;
    if (gid >= total) return;

    int32_t row = static_cast<int32_t>(gid / groups);
    int32_t grp = static_cast<int32_t>(gid - static_cast<int64_t>(row) * groups);
    float sr = fp8_e4m3_to_f32(s_rel[gid]);

    const int64_t row_stride = (static_cast<int64_t>(K) * 3) >> 2;
    const uint8_t* lo_p = qdata + row * row_stride + (static_cast<int64_t>(grp) << 3);
    const uint8_t* hi_p = qdata + row * row_stride + (K >> 1) + (static_cast<int64_t>(grp) << 2);
    uint2 lo_raw;
    uint32_t hi_raw;
    memcpy(&lo_raw, lo_p, sizeof(lo_raw));
    memcpy(&hi_raw, hi_p, sizeof(hi_raw));

    uint32_t lo_w[2] = {lo_raw.x, lo_raw.y};
    uint32_t dst_w[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        uint32_t lb = (lo_w[q >> 1] >> ((q & 1) * 16)) & 0xFFFFu;
        uint32_t hb = (hi_raw >> (q * 8)) & 0xFFu;
        uint32_t c0 = (lb & 15u)         | ((hb & 3u) << 4);
        uint32_t c1 = ((lb >> 4) & 15u)  | (((hb >> 2) & 3u) << 4);
        uint32_t c2 = ((lb >> 8) & 15u)  | (((hb >> 4) & 3u) << 4);
        uint32_t c3 = ((lb >> 12) & 15u) | (((hb >> 6) & 3u) << 4);
        int8_t v0 = q_i8(static_cast<float>(static_cast<int32_t>(c0) - 32), sr);
        int8_t v1 = q_i8(static_cast<float>(static_cast<int32_t>(c1) - 32), sr);
        int8_t v2 = q_i8(static_cast<float>(static_cast<int32_t>(c2) - 32), sr);
        int8_t v3 = q_i8(static_cast<float>(static_cast<int32_t>(c3) - 32), sr);
        dst_w[q] =
            static_cast<uint32_t>(static_cast<uint8_t>(v0)) |
            (static_cast<uint32_t>(static_cast<uint8_t>(v1)) << 8) |
            (static_cast<uint32_t>(static_cast<uint8_t>(v2)) << 16) |
            (static_cast<uint32_t>(static_cast<uint8_t>(v3)) << 24);
    }
    *reinterpret_cast<uint4*>(out_i8 + (static_cast<int64_t>(row) * K + (static_cast<int64_t>(grp) << 4))) =
        make_uint4(dst_w[0], dst_w[1], dst_w[2], dst_w[3]);
}

/* align256 defined as __host__ __device__ above for single-pointer q_meta addressing. */

/* K-21c-3: strict env toggle (NOT cached as static so in-process A/B works). Exact "1" only. */
static inline bool sage_no_fuse_q() {
    const char* v = std::getenv("FDIT_NO_FUSE_SAGE_Q");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

/* Wave FD-W12a: SageAttention-2++ FP8-PV gate — FDIT_NO_SAGE2PP=1 forces the FP16-PV fallback
 * (exact "1" only, NOT cached so in-process A/B works); otherwise a lazily-probed per-device
 * compute-capability cache enables e4m3 PV on cc>=89 (sm_89 Ada / sm_120 Blackwell).
 * Capture-safe: pure cudaGetDevice/cudaDeviceGetAttribute queries, zero stream operations. */
static inline bool sage_use_fp8_pv() {
    const char* v = std::getenv("FDIT_NO_SAGE2PP");
    if (v != nullptr && v[0] == '1' && v[1] == '\0') return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 128) return false;
    static std::atomic<int> fp8_cc_ok[128];   /* zero-initialized static storage; 0 = unprobed */
    if (fp8_cc_ok[dev].load(std::memory_order_relaxed) == 0) {
        int major = 0, minor = 0;
        const bool ok = (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) &&
                        (cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess);
        fp8_cc_ok[dev].store((ok && (major > 8 || (major == 8 && minor >= 9))) ? 1 : -1,
                             std::memory_order_relaxed);
    }
    return fp8_cc_ok[dev].load(std::memory_order_relaxed) > 0;
}

/* K-16a: deterministic chunk count for the K-mean/v-max stats pass (shared by fused kernel,
 * parallel kernel and reduce kernel so all agree on n_chunks). */
static inline int32_t sage_km_chunks(int32_t N) {
    int32_t c = (N + 255) / 256;
    if (c > 32) c = 32;
    if (c < 1) c = 1;
    return c;
}

/* K-16a/W12a: walk the leading stats region of the SageAttention workspace and hand back the
 * stats pointers (W12a adds the per-channel V smoothing arrays). Both
 * qknorm_rope_4d_qkv_sage_stats_bf16 and launch_sage_attn_impl call this with the same
 * base/num_heads so they compute IDENTICAL offsets. Advances p past partial_v_max_ch. */
static inline void sage_ws_stats_ptrs(uint8_t*& p, int32_t num_heads,
                                      float*& k_mean, float*& partial_k_mean,
                                      uint32_t*& partial_v_max, uint32_t*& v_max_u32,
                                      float*& v_mean_ch, float*& v_scale_ch,
                                      float*& partial_v_mean, float*& partial_v_min,
                                      float*& partial_v_max_ch) {
    size_t H = static_cast<size_t>(num_heads);
    k_mean         = reinterpret_cast<float*>(p);    p += align256(H * kSG_D * sizeof(float));
    partial_k_mean = reinterpret_cast<float*>(p);    p += align256(32u * H * kSG_D * sizeof(float));
    partial_v_max  = reinterpret_cast<uint32_t*>(p); p += align256(32u * H * sizeof(uint32_t));
    v_max_u32      = reinterpret_cast<uint32_t*>(p); p += align256(H * sizeof(uint32_t));
    v_mean_ch         = reinterpret_cast<float*>(p);    p += align256(H * kSG_D * sizeof(float));
    v_scale_ch        = reinterpret_cast<float*>(p);    p += align256(H * kSG_D * sizeof(float));
    partial_v_mean    = reinterpret_cast<float*>(p);    p += align256(32u * H * kSG_D * sizeof(float));
    partial_v_min     = reinterpret_cast<float*>(p);    p += align256(32u * H * kSG_D * sizeof(float));
    partial_v_max_ch  = reinterpret_cast<float*>(p);    p += align256(32u * H * kSG_D * sizeof(float));
}

/* Wave FD-W12a: single attention-launch dispatcher — picks the FP8-PV vs FP16-PV kernel variant
 * and matching SMEM budget. Template args mirror sage_attn_int8_kernel's first five flags. */
template <bool kUseSol_, bool kPreQuantQ_ = false, bool kEmitNvfp4_ = false,
          bool kRect_ = false, bool kEmitLse_ = false>
static void sage_launch_attn_variant(
    const __nv_bfloat16* qkv, const int8_t* k_i8, const float* k_scale, const __half* v_f16,
    const float* v_head_scale, const float* v_mean_ch, const float* v_scale_ch,
    const float* k_summary, const float* v_summary, const float* k_sim,
    __nv_bfloat16* out_bf16, int32_t Nq, int32_t N_pad_arg, int32_t num_heads_,
    float sol_tau_, float k_sim_thr_, const uint8_t* q_meta_, SageNvfp4Out nv_out_,
    int32_t N_kv_arg_, float* out_lse_log2_, const float* d_sol_tau_, bool use_fp8_, cudaStream_t stream_)
{
    dim3 g_attn(static_cast<uint32_t>((static_cast<size_t>(Nq) + kSG_Br - 1u) / kSG_Br),
                static_cast<uint32_t>(num_heads_));
    if (use_fp8_) {
        const size_t smem = kUseSol_ ? kSmemSolFp8Bytes : kSmemDenseFp8Bytes;
        sage_attn_int8_kernel<kUseSol_, kPreQuantQ_, kEmitNvfp4_, kRect_, kEmitLse_, true>
            <<<g_attn, 256, smem, stream_>>>(
            qkv, k_i8, k_scale, v_f16, v_head_scale, k_summary, v_summary, k_sim,
            out_bf16, Nq, N_pad_arg, num_heads_, sol_tau_, k_sim_thr_,
            q_meta_, nv_out_, N_kv_arg_, out_lse_log2_, d_sol_tau_, v_mean_ch, v_scale_ch);
    } else {
        const size_t smem = kUseSol_ ? kSmemSolBytes : kSmemDenseBytes;
        sage_attn_int8_kernel<kUseSol_, kPreQuantQ_, kEmitNvfp4_, kRect_, kEmitLse_, false>
            <<<g_attn, 256, smem, stream_>>>(
            qkv, k_i8, k_scale, v_f16, v_head_scale, k_summary, v_summary, k_sim,
            out_bf16, Nq, N_pad_arg, num_heads_, sol_tau_, k_sim_thr_,
            q_meta_, nv_out_, N_kv_arg_, out_lse_log2_, d_sol_tau_, nullptr, nullptr);
    }
}

} /* namespace */

extern "C" {

FDIT_API size_t fdit_sage_attn_workspace_bytes(int32_t N, int32_t num_heads, int32_t enable_sol) {
    if (N <= 0 || N > 1048576 || num_heads <= 0 || num_heads > 65535) return 0;
    size_t n_pad = ((static_cast<size_t>(N) + kSG_Bc - 1u) / kSG_Bc) * kSG_Bc;
    size_t n_kt = n_pad / kSG_Bc;
    size_t H = static_cast<size_t>(num_heads);
    size_t tot = 0;
    tot += align256(H * kSG_D * sizeof(float));             /* k_mean */
    tot += align256(32u * H * kSG_D * sizeof(float));       /* partial_k_mean (up to 32 chunks) */
    tot += align256(32u * H * sizeof(uint32_t));            /* partial_v_max (up to 32 chunks) */
    tot += align256(H * sizeof(uint32_t));                  /* v_max_u32 */
    tot += align256(H * kSG_D * sizeof(float));             /* W12a: v_mean [H,128] */
    tot += align256(H * kSG_D * sizeof(float));             /* W12a: v_scale [H,128] */
    tot += align256(32u * H * kSG_D * sizeof(float));       /* W12a: partial_v_mean (up to 32 chunks) */
    tot += align256(32u * H * kSG_D * sizeof(float));       /* W12a: partial_v_min (up to 32 chunks) */
    tot += align256(32u * H * kSG_D * sizeof(float));       /* W12a: partial_v_max_ch (up to 32 chunks) */
    tot += align256(H * sizeof(float));                     /* v_head_scale */
    tot += align256(H * n_pad * kSG_D * sizeof(int8_t));    /* k_i8 */
    tot += align256(H * n_pad * sizeof(float));             /* k_scale */
    tot += align256(H * n_pad * kSG_D * sizeof(__half));   /* v_f16 */
    size_t n_qt = (static_cast<size_t>(N) + kSG_Br - 1u) / kSG_Br;
    tot += align256(H * n_pad * sizeof(float));            /* K-21c-3: q_scale (q_meta base) */
    if (enable_sol) {
        tot += align256(H * n_qt * kSG_D * sizeof(float));  /* K-21c-3: q_summary (left partial) */
        tot += align256(H * n_qt * kSG_D * sizeof(float));  /* K-21c-3: q_summary_r (right partial) */
        tot += align256(H * n_kt * kSG_D * sizeof(float));  /* k_summary */
        tot += align256(H * n_kt * kSG_D * sizeof(float));  /* v_summary */
        tot += align256(H * n_kt * sizeof(float));          /* k_sim (SpargeAttn self-similarity) */
    }
    return tot;
}

static cudaError_t launch_sage_attn_impl(
    const void* qkv_bf16,
    void* out_bf16,
    void* workspace,
    size_t workspace_bytes,
    int32_t N,
    int32_t num_heads,
    int32_t enable_sol,
    float sol_tau,
    float k_sim_thr,
    cudaStream_t stream,
    bool skip_k_mean = false,
    bool emit_nvfp4 = false,
    SageNvfp4Out nv_out = {},
    float* out_lse_log2 = nullptr,
    const float* d_sol_tau = nullptr)
{
    if (!qkv_bf16 || !out_bf16 || !workspace || qkv_bf16 == out_bf16 ||
        N <= 0 || N > 1048576 || num_heads <= 0 || num_heads > 65535)
        return cudaErrorInvalidValue;
    if ((reinterpret_cast<uintptr_t>(qkv_bf16) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(out_bf16) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(workspace) & 15u) != 0u ||
        (out_lse_log2 != nullptr && (reinterpret_cast<uintptr_t>(out_lse_log2) & 3u) != 0u) ||
        (d_sol_tau != nullptr && (reinterpret_cast<uintptr_t>(d_sol_tau) & 3u) != 0u))
        return cudaErrorMisalignedAddress;
    if (enable_sol && (!isfinite(sol_tau) || !isfinite(k_sim_thr) || k_sim_thr < 0.0f || k_sim_thr > 1.0f))
        return cudaErrorInvalidValue;

    size_t n_pad_sz = ((static_cast<size_t>(N) + kSG_Bc - 1u) / kSG_Bc) * kSG_Bc;
    int32_t N_pad = static_cast<int32_t>(n_pad_sz);
    int32_t n_kt = N_pad / kSG_Bc;
    const bool do_sol = (enable_sol != 0 && n_kt > 6 && k_sim_thr < 1.0f);
    const bool do_sparge = (do_sol && k_sim_thr > 0.0f);

    size_t need = fdit_sage_attn_workspace_bytes(N, num_heads, do_sol ? 1 : 0);
    if (need == 0 || workspace_bytes < need) return cudaErrorInvalidValue;

    size_t H = static_cast<size_t>(num_heads);
    uint8_t* p = static_cast<uint8_t*>(workspace);
    float*    k_mean; float* partial_k_mean; uint32_t* partial_v_max; uint32_t* v_max_u32;
    float* v_mean_ch; float* v_scale_ch; float* partial_v_mean; float* partial_v_min; float* partial_v_max_ch;
    sage_ws_stats_ptrs(p, num_heads, k_mean, partial_k_mean, partial_v_max, v_max_u32,
                       v_mean_ch, v_scale_ch, partial_v_mean, partial_v_min, partial_v_max_ch);
    /* W12a: FP8-PV gate (FDIT_NO_SAGE2PP=1 or cc<89 -> FP16-PV fallback). */
    const bool use_fp8 = sage_use_fp8_pv();
    float*    v_head_scale = reinterpret_cast<float*>(p);    p += align256(H * sizeof(float));
    int8_t*   k_i8         = reinterpret_cast<int8_t*>(p);   p += align256(H * n_pad_sz * kSG_D * sizeof(int8_t));
    float*    k_scale      = reinterpret_cast<float*>(p);    p += align256(H * n_pad_sz * sizeof(float));
    __half*   v_f16        = reinterpret_cast<__half*>(p);   p += align256(H * n_pad_sz * kSG_D * sizeof(__half));
    size_t n_qt_sz         = (static_cast<size_t>(N) + kSG_Br - 1u) / kSG_Br;
    const uint8_t* q_meta  = p;                               p += align256(H * n_pad_sz * sizeof(float)); /* K-21c-3: q_scale */
    float*    k_summary    = nullptr;
    float*    v_summary    = nullptr;
    float*    k_sim        = nullptr;
    if (do_sol) {
        p += align256(H * n_qt_sz * kSG_D * sizeof(float)); /* K-21c-3: q_summary (left) */
        p += align256(H * n_qt_sz * kSG_D * sizeof(float)); /* K-21c-3: q_summary_r (right) */
        k_summary = reinterpret_cast<float*>(p); p += align256(H * static_cast<size_t>(n_kt) * kSG_D * sizeof(float));
        v_summary = reinterpret_cast<float*>(p); p += align256(H * static_cast<size_t>(n_kt) * kSG_D * sizeof(float));
        if (do_sparge) k_sim = reinterpret_cast<float*>(p);
    }

    const __nv_bfloat16* qkv = static_cast<const __nv_bfloat16*>(qkv_bf16);
    const bool use_pq = skip_k_mean && !sage_no_fuse_q() && ((reinterpret_cast<uintptr_t>(qkv_bf16) & 15u) == 0u);
    int32_t km_chunks = sage_km_chunks(N);
    /* K-16a: no cudaMemsetAsync — partial_v_max/v_max_u32 are fully written by the kernels below. */
    if (!skip_k_mean) {
        dim3 g_km(static_cast<uint32_t>((km_chunks + 3) / 4), static_cast<uint32_t>(num_heads));
        sage_k_mean_parallel_kernel<<<g_km, 128, 0, stream>>>(
            qkv, partial_k_mean, partial_v_max,
            partial_v_mean, partial_v_min, partial_v_max_ch,
            N, num_heads, 1.0f / static_cast<float>(N), km_chunks);
    }

    /* Stage 1b: deterministic ascending-order reduce (no atomics, no host sync). Always runs:
     * produces k_mean + v_max_u32 (+ W12a v_mean/v_scale) from the partials. */
    int32_t hd4_total = num_heads * (kSG_D >> 2);
    dim3 g_red((static_cast<uint32_t>(hd4_total) + 255u) / 256u);
    sage_k_mean_reduce_kernel<<<g_red, 256, 0, stream>>>(
        partial_k_mean, k_mean, partial_v_max, v_max_u32, km_chunks, num_heads,
        partial_v_mean, partial_v_min, partial_v_max_ch, v_mean_ch, v_scale_ch);

    dim3 g_prep(static_cast<uint32_t>(n_kt), static_cast<uint32_t>(num_heads));
    if (use_fp8) {
        sage_prep_kv_kernel<true><<<g_prep, 128, 0, stream>>>(
            qkv, k_mean, v_max_u32, v_mean_ch, v_scale_ch,
            k_i8, k_scale, v_f16, v_head_scale, k_summary, v_summary, k_sim, N, N_pad, num_heads);
    } else {
        sage_prep_kv_kernel<false><<<g_prep, 128, 0, stream>>>(
            qkv, k_mean, v_max_u32, v_mean_ch, v_scale_ch,
            k_i8, k_scale, v_f16, v_head_scale, k_summary, v_summary, k_sim, N, N_pad, num_heads);
    }

    if (out_lse_log2 != nullptr && !use_pq && !emit_nvfp4) {
        if (do_sol) {
            sage_launch_attn_variant<true, false, false, false, true>(
                qkv, k_i8, k_scale, v_f16, v_head_scale, v_mean_ch, v_scale_ch,
                k_summary, v_summary, k_sim,
                static_cast<__nv_bfloat16*>(out_bf16), N, N_pad, num_heads, sol_tau, k_sim_thr,
                nullptr, SageNvfp4Out{}, 0, out_lse_log2, d_sol_tau, use_fp8, stream);
        } else {
            sage_launch_attn_variant<false, false, false, false, true>(
                qkv, k_i8, k_scale, v_f16, v_head_scale,
                use_fp8 ? v_mean_ch : nullptr,
                use_fp8 ? v_scale_ch : nullptr,
                nullptr, nullptr, nullptr,
                static_cast<__nv_bfloat16*>(out_bf16), N, N_pad, num_heads, 0.0f, 0.0f,
                nullptr, SageNvfp4Out{}, 0, out_lse_log2, d_sol_tau, use_fp8, stream);
        }
        cudaError_t ce_lse = cudaGetLastError();
        if (ce_lse != cudaSuccess) return ce_lse;
        const int64_t total_rows = static_cast<int64_t>(N) * num_heads;
        const int64_t w_grid = (total_rows + 7) / 8;
        sage_add_q_kmean_lse_kernel<<<static_cast<uint32_t>(w_grid), 256, 0, stream>>>(
            qkv, k_mean, out_lse_log2, N, num_heads);
        return cudaGetLastError();
    }
    if (do_sol) {
        if (use_pq) {
            if (emit_nvfp4) {
                sage_launch_attn_variant<true, true, true>(
                    qkv, k_i8, k_scale, v_f16, v_head_scale, v_mean_ch, v_scale_ch,
                    k_summary,
                    v_summary,
                    k_sim,
                    static_cast<__nv_bfloat16*>(out_bf16), N,
                    N_pad,
                    num_heads,
                    sol_tau,
                    k_sim_thr,
                    q_meta,
                    nv_out,
                    0,
                    nullptr,
                    d_sol_tau,
                    use_fp8,
                    stream);
            } else {
                sage_launch_attn_variant<true,true,false>(
                    qkv,k_i8,k_scale,v_f16,v_head_scale,v_mean_ch,v_scale_ch,k_summary,v_summary,k_sim,
                    static_cast<__nv_bfloat16*>(out_bf16),N,N_pad,num_heads,sol_tau,k_sim_thr,
                    q_meta,SageNvfp4Out{},0,nullptr,d_sol_tau, use_fp8, stream);
            }
        } else {
            if (emit_nvfp4) {
                sage_launch_attn_variant<true,false,true>(
                    qkv,k_i8,k_scale,v_f16,v_head_scale,v_mean_ch,v_scale_ch,k_summary,v_summary,k_sim,
                    static_cast<__nv_bfloat16*>(out_bf16),N,N_pad,num_heads,sol_tau,k_sim_thr,
                    nullptr,nv_out,0,nullptr,d_sol_tau,use_fp8,stream);
            } else {
                sage_launch_attn_variant<true,false,false>(
                    qkv,k_i8,k_scale,v_f16,v_head_scale,v_mean_ch,v_scale_ch,k_summary,v_summary,k_sim,
                    static_cast<__nv_bfloat16*>(out_bf16),N,N_pad,num_heads,sol_tau,k_sim_thr,
                    nullptr,SageNvfp4Out{},0,nullptr,d_sol_tau,use_fp8,stream);
            }
        }
    } else {
        if (use_pq) {
            if (emit_nvfp4) {
                sage_launch_attn_variant<false,true,true>(
                    qkv,k_i8,k_scale,v_f16,v_head_scale,v_mean_ch,v_scale_ch,nullptr,nullptr,nullptr,
                    static_cast<__nv_bfloat16*>(out_bf16),N,N_pad,num_heads,0.0f,0.0f,
                    q_meta,nv_out,0,nullptr,nullptr,use_fp8,stream);
            } else {
                sage_launch_attn_variant<false,true,false>(
                    qkv,k_i8,k_scale,v_f16,v_head_scale,v_mean_ch,v_scale_ch,nullptr,nullptr,nullptr,
                    static_cast<__nv_bfloat16*>(out_bf16),N,N_pad,num_heads,0.0f,0.0f,
                    q_meta,SageNvfp4Out{},0,nullptr,nullptr,use_fp8,stream);
            }
        } else {
            if (emit_nvfp4) {
                sage_launch_attn_variant<false,false,true>(
                    qkv,k_i8,k_scale,v_f16,v_head_scale,v_mean_ch,v_scale_ch,nullptr,nullptr,nullptr,
                    static_cast<__nv_bfloat16*>(out_bf16),N,N_pad,num_heads,0.0f,0.0f,
                    nullptr,nv_out,0,nullptr,nullptr,use_fp8,stream);
            } else {
                sage_launch_attn_variant<false,false,false>(
                    qkv,k_i8,k_scale,v_f16,v_head_scale,v_mean_ch,v_scale_ch,nullptr,nullptr,nullptr,
                    static_cast<__nv_bfloat16*>(out_bf16),N,N_pad,num_heads,0.0f,0.0f,
                    nullptr,SageNvfp4Out{},0,nullptr,nullptr,use_fp8,stream);
            }
        }
    }
    return cudaGetLastError();
}

FDIT_API cudaError_t fdit_sage_attn_qkv_bf16(
    const void* qkv_bf16,
    void* out_bf16,
    void* workspace,
    size_t workspace_bytes,
    int32_t N,
    int32_t num_heads,
    int32_t enable_sol,
    float sol_tau,
    cudaStream_t stream)
{
    float k_sim_thr = (enable_sol == 2) ? 0.55f : 0.0f;
    return launch_sage_attn_impl(qkv_bf16, out_bf16, workspace, workspace_bytes, N, num_heads,
                                 enable_sol, sol_tau, k_sim_thr, stream);
}

FDIT_API cudaError_t fdit_sage_attn_qkv_sparge_bf16(
    const void* qkv_bf16,
    void* out_bf16,
    void* workspace,
    size_t workspace_bytes,
    int32_t N,
    int32_t num_heads,
    float sol_tau,
    float k_sim_thr,
    cudaStream_t stream)
{
    return launch_sage_attn_impl(qkv_bf16, out_bf16, workspace, workspace_bytes, N, num_heads,
                                 1, sol_tau, k_sim_thr, stream);
}

FDIT_API cudaError_t fdit_unpack_w4a8_to_i8(
    const void* qdata, const void* s_rel_fp8, const float* codebook_f32,
    int8_t* out_i8, int32_t N, int32_t K, cudaStream_t stream)
{
    if (!qdata || !s_rel_fp8 || !out_i8 || N <= 0 || K <= 0 || (K & 15) != 0)
        return cudaErrorInvalidValue;
    if ((reinterpret_cast<uintptr_t>(out_i8) & 15u) != 0u) return cudaErrorMisalignedAddress;
    int64_t total = static_cast<int64_t>(N) * (K >> 4);
    int64_t grid = (total + 255) / 256;
    if (grid > 0x7fffffffLL) return cudaErrorInvalidValue;
    unpack_w4a8_g16_kernel<<<static_cast<uint32_t>(grid), 256, 0, stream>>>(
        static_cast<const uint8_t*>(qdata), static_cast<const uint8_t*>(s_rel_fp8),
        codebook_f32, out_i8, N, K);
    return cudaGetLastError();
}

FDIT_API cudaError_t fdit_unpack_w6a8_to_i8(
    const void* qdata, const void* s_rel_fp8,
    int8_t* out_i8, int32_t N, int32_t K, cudaStream_t stream)
{
    if (!qdata || !s_rel_fp8 || !out_i8 || N <= 0 || K <= 0 || (K & 15) != 0)
        return cudaErrorInvalidValue;
    if ((reinterpret_cast<uintptr_t>(out_i8) & 15u) != 0u) return cudaErrorMisalignedAddress;
    int64_t total = static_cast<int64_t>(N) * (K >> 4);
    int64_t grid = (total + 255) / 256;
    if (grid > 0x7fffffffLL) return cudaErrorInvalidValue;
    unpack_w6a8_g16_kernel<<<static_cast<uint32_t>(grid), 256, 0, stream>>>(
        static_cast<const uint8_t*>(qdata), static_cast<const uint8_t*>(s_rel_fp8),
        out_i8, N, K);
    return cudaGetLastError();
}

} /* extern "C" */

/* ---- K-16a: internal C++ helpers for fdit_flux3_engine.cpp (namespace fdit_detail).
 * NO FDIT_API, NO extern "C" fdit_* export — hidden visibility keeps the export table at 50. ---- */
namespace fdit_detail {

FDIT_DETAIL_HIDDEN cudaError_t qknorm_rope_4d_qkv_sage_stats_bf16(
    void* qkv_bf16,
    const void* txt_q_scale, const void* txt_k_scale,
    const void* img_q_scale, const void* img_k_scale,
    const float* pos4_f32,
    void* sage_ws, size_t sage_ws_bytes,
    int32_t n_txt, int32_t N, int32_t num_heads,
    float eps, float theta,
    cudaStream_t stream,
    const float* d_omega_lut48 = nullptr)
{
    if (!qkv_bf16 || !pos4_f32 || !sage_ws) return cudaErrorInvalidValue;
    if (n_txt < 0 || n_txt > N) return cudaErrorInvalidValue;
    if (N <= 0 || N > 1048576 || num_heads <= 0 || num_heads > 65535) return cudaErrorInvalidValue;
    if (!(eps > 0.0f) || !isfinite(eps) || !(theta > 0.0f) || !isfinite(theta)) return cudaErrorInvalidValue;
    if ((reinterpret_cast<uintptr_t>(qkv_bf16) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(sage_ws) & 15u) != 0u)
        return cudaErrorMisalignedAddress;
    if (n_txt > 0) {
        if (!txt_q_scale || !txt_k_scale) return cudaErrorInvalidValue;
        if ((reinterpret_cast<uintptr_t>(txt_q_scale) & 7u) != 0u ||
            (reinterpret_cast<uintptr_t>(txt_k_scale) & 7u) != 0u)
            return cudaErrorMisalignedAddress;
    }
    if (n_txt < N) {
        if (!img_q_scale || !img_k_scale) return cudaErrorInvalidValue;
        if ((reinterpret_cast<uintptr_t>(img_q_scale) & 7u) != 0u ||
            (reinterpret_cast<uintptr_t>(img_k_scale) & 7u) != 0u)
            return cudaErrorMisalignedAddress;
    }
    size_t need = fdit_sage_attn_workspace_bytes(N, num_heads, 0);
    if (need == 0 || sage_ws_bytes < need) return cudaErrorInvalidValue;

    /* Identical stats-region offsets as launch_sage_attn_impl (shared helper). */
    uint8_t* p = static_cast<uint8_t*>(sage_ws);
    float* k_mean_unused; float* partial_k_mean; uint32_t* partial_v_max; uint32_t* v_max_unused;
    float* v_mean_unused; float* v_scale_unused; float* partial_v_mean; float* partial_v_min; float* partial_v_max_ch;
    sage_ws_stats_ptrs(p, num_heads, k_mean_unused, partial_k_mean, partial_v_max, v_max_unused,
                       v_mean_unused, v_scale_unused, partial_v_mean, partial_v_min, partial_v_max_ch);
    size_t H = static_cast<size_t>(num_heads);
    size_t n_pad = ((static_cast<size_t>(N) + kSG_Bc - 1u) / kSG_Bc) * kSG_Bc;
    p += align256(H * sizeof(float));                       /* v_head_scale */
    p += align256(H * n_pad * kSG_D * sizeof(int8_t));      /* k_i8 */
    p += align256(H * n_pad * sizeof(float));               /* k_scale */
    p += align256(H * n_pad * kSG_D * sizeof(__half));      /* v_f16 */
    uint8_t* q_meta = p;                                    /* K-21c-3: q_scale [+ q_summary + q_summary_r] */
    int32_t write_qsum = (sage_ws_bytes >= fdit_sage_attn_workspace_bytes(N, num_heads, 1)) ? 1 : 0;

    SageRopeOmegaLut lut{};
    const double lt_d = log(static_cast<double>(theta));
    for (int j = 0; j < 16; ++j) {
        lut.om[j] = static_cast<float>(exp(-lt_d * (static_cast<double>(j) / 16.0)));
    }

    int32_t n_chunks = sage_km_chunks(N);
    float inv_N = 1.0f / static_cast<float>(N);
    dim3 grid(static_cast<uint32_t>((n_chunks + 1) / 2), static_cast<uint32_t>(num_heads));
    if (!sage_no_fuse_q() && ((reinterpret_cast<uintptr_t>(qkv_bf16) & 15u) == 0u)) {
        if (d_omega_lut48 != nullptr) {
            qknorm_rope_4d_qkv_sage_stats_q_kernel<true><<<grid, 64, 0, stream>>>(
                static_cast<__nv_bfloat16*>(qkv_bf16),
                static_cast<const __nv_bfloat16*>(txt_q_scale),
                static_cast<const __nv_bfloat16*>(txt_k_scale),
                static_cast<const __nv_bfloat16*>(img_q_scale),
                static_cast<const __nv_bfloat16*>(img_k_scale),
                pos4_f32, partial_k_mean, partial_v_max,
                partial_v_mean, partial_v_min, partial_v_max_ch,
                q_meta, write_qsum,
                n_txt, N, num_heads, eps, inv_N, n_chunks, lut, d_omega_lut48);
        } else {
            qknorm_rope_4d_qkv_sage_stats_q_kernel<false><<<grid, 64, 0, stream>>>(
                static_cast<__nv_bfloat16*>(qkv_bf16),
                static_cast<const __nv_bfloat16*>(txt_q_scale),
                static_cast<const __nv_bfloat16*>(txt_k_scale),
                static_cast<const __nv_bfloat16*>(img_q_scale),
                static_cast<const __nv_bfloat16*>(img_k_scale),
                pos4_f32, partial_k_mean, partial_v_max,
                partial_v_mean, partial_v_min, partial_v_max_ch,
                q_meta, write_qsum,
                n_txt, N, num_heads, eps, inv_N, n_chunks, lut, nullptr);
        }
    } else {
        qknorm_rope_4d_qkv_sage_stats_kernel<<<grid, 64, 0, stream>>>(
            static_cast<__nv_bfloat16*>(qkv_bf16),
            static_cast<const __nv_bfloat16*>(txt_q_scale),
            static_cast<const __nv_bfloat16*>(txt_k_scale),
            static_cast<const __nv_bfloat16*>(img_q_scale),
            static_cast<const __nv_bfloat16*>(img_k_scale),
            pos4_f32, partial_k_mean, partial_v_max,
            partial_v_mean, partial_v_min, partial_v_max_ch,
            n_txt, N, num_heads, eps, inv_N, n_chunks, lut, d_omega_lut48);
    }
    return cudaGetLastError();
}

FDIT_DETAIL_HIDDEN cudaError_t sage_attn_qkv_prestats_bf16(
    const void* qkv_bf16, void* out_bf16, void* workspace, size_t workspace_bytes,
    int32_t N, int32_t num_heads, int32_t enable_sol, float sol_tau, float k_sim_thr,
    cudaStream_t stream, const float* d_sol_tau = nullptr)
{
    return launch_sage_attn_impl(qkv_bf16, out_bf16, workspace, workspace_bytes, N, num_heads,
                                 enable_sol, sol_tau, k_sim_thr, stream, /*skip_k_mean=*/true,
                                 /*emit_nvfp4=*/false, SageNvfp4Out{}, nullptr, d_sol_tau);
}

FDIT_DETAIL_HIDDEN cudaError_t sage_attn_qkv_devtau_bf16(
    const void* qkv_bf16, void* out_bf16, void* workspace, size_t workspace_bytes,
    int32_t N, int32_t num_heads, int32_t enable_sol, float sol_tau, float k_sim_thr,
    const float* d_sol_tau, cudaStream_t stream)
{
    return launch_sage_attn_impl(qkv_bf16, out_bf16, workspace, workspace_bytes, N, num_heads,
                                 enable_sol, sol_tau, k_sim_thr, stream, /*skip_k_mean=*/false,
                                 /*emit_nvfp4=*/false, SageNvfp4Out{}, nullptr, d_sol_tau);
}

FDIT_DETAIL_HIDDEN cudaError_t sage_attn_qkv_nvfp4_bf16(
    const void* qkv_bf16,
    void* q_out_u8, void* bs_out_u8,
    const void* inv_smooth_bf16, const float* d_tscale_f32,
    int32_t out_ng,
    void* workspace, size_t workspace_bytes,
    int32_t N, int32_t num_heads,
    int32_t enable_sol, float sol_tau, float k_sim_thr,
    bool skip_k_mean,
    cudaStream_t stream,
    const float* d_sol_tau = nullptr)
{
    if (!q_out_u8 || !bs_out_u8 || !d_tscale_f32 || !qkv_bf16 || !workspace)
        return cudaErrorInvalidValue;
    if (q_out_u8 == qkv_bf16 || bs_out_u8 == qkv_bf16 || q_out_u8 == bs_out_u8 ||
        (inv_smooth_bf16 != nullptr && (inv_smooth_bf16 == q_out_u8 || inv_smooth_bf16 == bs_out_u8)))
        return cudaErrorInvalidValue;
    if ((reinterpret_cast<uintptr_t>(q_out_u8) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(bs_out_u8) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(d_tscale_f32) & 3u) != 0u ||
        (inv_smooth_bf16 != nullptr && (reinterpret_cast<uintptr_t>(inv_smooth_bf16) & 15u) != 0u))
        return cudaErrorMisalignedAddress;
    if (out_ng < num_heads * 8 || (out_ng & 3) != 0)
        return cudaErrorInvalidValue;

    SageNvfp4Out nv_out;
    nv_out.q_out   = static_cast<uint8_t*>(q_out_u8);
    nv_out.bs_out  = static_cast<uint8_t*>(bs_out_u8);
    nv_out.inv_s   = static_cast<const __nv_bfloat16*>(inv_smooth_bf16);
    nv_out.d_tscale = d_tscale_f32;
    nv_out.out_ng  = out_ng;
    return launch_sage_attn_impl(qkv_bf16, q_out_u8, workspace, workspace_bytes, N, num_heads,
                                 enable_sol, sol_tau, k_sim_thr, stream, skip_k_mean,
                                 /*emit_nvfp4=*/true, nv_out, nullptr, d_sol_tau);
}

/* Phase L-1a: Rectangular SageAttention-2 with cached post-RoPE reference [K, V] ([N_ref, 2*H] BF16). */
FDIT_DETAIL_HIDDEN cudaError_t sage_attn_qkv_kvcache_bf16(
    const void* qkv_bf16,
    const void* kv_ref_bf16,
    void* out_bf16,
    void* workspace,
    size_t workspace_bytes,
    int32_t N_q,
    int32_t N_ref,
    int32_t num_heads,
    int32_t enable_sol,
    float sol_tau,
    float k_sim_thr,
    cudaStream_t stream,
    float* out_lse_log2,
    const float* d_sol_tau = nullptr)
{
    if (N_ref == 0 || kv_ref_bf16 == nullptr) {
        return launch_sage_attn_impl(qkv_bf16, out_bf16, workspace, workspace_bytes, N_q, num_heads,
                                     enable_sol, sol_tau, k_sim_thr, stream, /*skip_k_mean=*/false,
                                     /*emit_nvfp4=*/false, SageNvfp4Out{}, out_lse_log2, d_sol_tau);
    }
    if (!qkv_bf16 || !kv_ref_bf16 || !out_bf16 || !workspace || qkv_bf16 == out_bf16 ||
        N_q <= 0 || N_ref < 0 || num_heads <= 0 || num_heads > 65535)
        return cudaErrorInvalidValue;
    int64_t n_kv_64 = static_cast<int64_t>(N_q) + static_cast<int64_t>(N_ref);
    if (n_kv_64 > 1048576) return cudaErrorInvalidValue;
    int32_t N_kv = static_cast<int32_t>(n_kv_64);
    if ((reinterpret_cast<uintptr_t>(qkv_bf16) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(kv_ref_bf16) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(out_bf16) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(workspace) & 15u) != 0u ||
        (out_lse_log2 != nullptr && (reinterpret_cast<uintptr_t>(out_lse_log2) & 3u) != 0u) ||
        (d_sol_tau != nullptr && (reinterpret_cast<uintptr_t>(d_sol_tau) & 3u) != 0u))
        return cudaErrorMisalignedAddress;
    if (enable_sol && (!isfinite(sol_tau) || !isfinite(k_sim_thr) || k_sim_thr < 0.0f || k_sim_thr > 1.0f))
        return cudaErrorInvalidValue;

    size_t n_kv_pad_sz = ((static_cast<size_t>(N_kv) + kSG_Bc - 1u) / kSG_Bc) * kSG_Bc;
    int32_t N_kv_pad = static_cast<int32_t>(n_kv_pad_sz);
    int32_t n_kt = N_kv_pad / kSG_Bc;
    const bool do_sol = (enable_sol != 0 && n_kt > 6 && k_sim_thr < 1.0f);
    const bool do_sparge = (do_sol && k_sim_thr > 0.0f);

    size_t need = fdit_sage_attn_workspace_bytes(N_kv, num_heads, do_sol ? 1 : 0);
    if (need == 0 || workspace_bytes < need) return cudaErrorInvalidValue;

    size_t H = static_cast<size_t>(num_heads);
    uint8_t* p = static_cast<uint8_t*>(workspace);
    float* k_mean; float* partial_k_mean; uint32_t* partial_v_max; uint32_t* v_max_u32;
    float* v_mean_ch; float* v_scale_ch; float* partial_v_mean; float* partial_v_min; float* partial_v_max_ch;
    sage_ws_stats_ptrs(p, num_heads, k_mean, partial_k_mean, partial_v_max, v_max_u32,
                       v_mean_ch, v_scale_ch, partial_v_mean, partial_v_min, partial_v_max_ch);
    /* W12a: FP8-PV gate (FDIT_NO_SAGE2PP=1 or cc<89 -> FP16-PV fallback). */
    const bool use_fp8 = sage_use_fp8_pv();
    float*  v_head_scale = reinterpret_cast<float*>(p);  p += align256(H * sizeof(float));
    int8_t* k_i8         = reinterpret_cast<int8_t*>(p); p += align256(H * n_kv_pad_sz * kSG_D * sizeof(int8_t));
    float*  k_scale      = reinterpret_cast<float*>(p);  p += align256(H * n_kv_pad_sz * sizeof(float));
    __half* v_f16        = reinterpret_cast<__half*>(p); p += align256(H * n_kv_pad_sz * kSG_D * sizeof(__half));
    size_t  n_qt_sz      = (static_cast<size_t>(N_kv) + kSG_Br - 1u) / kSG_Br;
    p += align256(H * n_kv_pad_sz * sizeof(float)); /* q_scale slot (unused when kPreQuantQ=false) */
    float*  k_summary    = nullptr;
    float*  v_summary    = nullptr;
    float*  k_sim        = nullptr;
    if (do_sol) {
        p += align256(H * n_qt_sz * kSG_D * sizeof(float));
        p += align256(H * n_qt_sz * kSG_D * sizeof(float));
        k_summary = reinterpret_cast<float*>(p); p += align256(H * static_cast<size_t>(n_kt) * kSG_D * sizeof(float));
        v_summary = reinterpret_cast<float*>(p); p += align256(H * static_cast<size_t>(n_kt) * kSG_D * sizeof(float));
        if (do_sparge) k_sim = reinterpret_cast<float*>(p);
    }

    const __nv_bfloat16* qkv = static_cast<const __nv_bfloat16*>(qkv_bf16);
    const __nv_bfloat16* kvr = static_cast<const __nv_bfloat16*>(kv_ref_bf16);
    int32_t km_chunks = sage_km_chunks(N_kv);
    dim3 g_km(static_cast<uint32_t>((km_chunks + 3) / 4), static_cast<uint32_t>(num_heads));
    sage_k_mean_kvcache_kernel<<<g_km, 128, 0, stream>>>(
        qkv, kvr, partial_k_mean, partial_v_max,
        partial_v_mean, partial_v_min, partial_v_max_ch,
        N_q, N_ref, num_heads, 1.0f / static_cast<float>(N_kv), km_chunks);

    int32_t hd4_total = num_heads * (kSG_D >> 2);
    dim3 g_red((static_cast<uint32_t>(hd4_total) + 255u) / 256u);
    sage_k_mean_reduce_kernel<<<g_red, 256, 0, stream>>>(
        partial_k_mean, k_mean, partial_v_max, v_max_u32, km_chunks, num_heads,
        partial_v_mean, partial_v_min, partial_v_max_ch, v_mean_ch, v_scale_ch);

    dim3 g_prep(static_cast<uint32_t>(n_kt), static_cast<uint32_t>(num_heads));
    if (use_fp8) {
        sage_prep_kv_kvcache_kernel<true><<<g_prep, 128, 0, stream>>>(
            qkv, kvr, k_mean, v_max_u32, v_mean_ch, v_scale_ch,
            k_i8, k_scale, v_f16, v_head_scale,
            k_summary, v_summary, k_sim, N_q, N_ref, N_kv_pad, num_heads);
    } else {
        sage_prep_kv_kvcache_kernel<false><<<g_prep, 128, 0, stream>>>(
            qkv, kvr, k_mean, v_max_u32, v_mean_ch, v_scale_ch,
            k_i8, k_scale, v_f16, v_head_scale,
            k_summary, v_summary, k_sim, N_q, N_ref, N_kv_pad, num_heads);
    }

    if (out_lse_log2 != nullptr) {
        if (do_sol) {
            sage_launch_attn_variant<true,false,false,true,true>(
                qkv,k_i8,k_scale,v_f16,v_head_scale,v_mean_ch,v_scale_ch,k_summary,v_summary,k_sim,
                static_cast<__nv_bfloat16*>(out_bf16),N_q,N_kv_pad,num_heads,sol_tau,k_sim_thr,
                nullptr,SageNvfp4Out{},N_kv,out_lse_log2,d_sol_tau, use_fp8, stream);
        } else {
            sage_launch_attn_variant<false,false,false,true,true>(
                qkv,k_i8,k_scale,v_f16,v_head_scale,v_mean_ch,v_scale_ch,nullptr,nullptr,nullptr,
                static_cast<__nv_bfloat16*>(out_bf16),N_q,N_kv_pad,num_heads,0.0f,0.0f,
                nullptr,SageNvfp4Out{},N_kv,out_lse_log2,d_sol_tau, use_fp8, stream);
        }
        cudaError_t ce_lse = cudaGetLastError();
        if (ce_lse != cudaSuccess) return ce_lse;
        const int64_t total_rows = static_cast<int64_t>(N_q) * num_heads;
        const int64_t w_grid = (total_rows + 7) / 8;
        sage_add_q_kmean_lse_kernel<<<static_cast<uint32_t>(w_grid), 256, 0, stream>>>(
            qkv, k_mean, out_lse_log2, N_q, num_heads);
        return cudaGetLastError();
    }
    if (do_sol) {
        sage_launch_attn_variant<true,false,false,true,false>(
            qkv,k_i8,k_scale,v_f16,v_head_scale,v_mean_ch,v_scale_ch,k_summary,v_summary,k_sim,
            static_cast<__nv_bfloat16*>(out_bf16),N_q,N_kv_pad,num_heads,sol_tau,k_sim_thr,
            nullptr,SageNvfp4Out{},N_kv,nullptr,d_sol_tau,use_fp8,stream);
    } else {
        sage_launch_attn_variant<false,false,false,true,false>(
            qkv,k_i8,k_scale,v_f16,v_head_scale,v_mean_ch,v_scale_ch,nullptr,nullptr,nullptr,
            static_cast<__nv_bfloat16*>(out_bf16),N_q,N_kv_pad,num_heads,0.0f,0.0f,
            nullptr,SageNvfp4Out{},N_kv,nullptr,nullptr,use_fp8,stream);
    }
    return cudaGetLastError();
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((visibility("hidden")))
#endif
cudaError_t sage_attn_qkv_lse_bf16(
    const void* qkv_bf16,
    void* out_bf16,
    void* workspace,
    size_t workspace_bytes,
    int32_t N,
    int32_t num_heads,
    int32_t enable_sol,
    float sol_tau,
    float k_sim_thr,
    float* out_lse_log2,
    cudaStream_t stream,
    const float* d_sol_tau = nullptr)
{
    return launch_sage_attn_impl(
        qkv_bf16, out_bf16, workspace, workspace_bytes,
        N, num_heads, enable_sol, sol_tau, k_sim_thr, stream,
        /*skip_k_mean=*/false, /*emit_nvfp4=*/false, SageNvfp4Out{}, out_lse_log2, d_sol_tau);
}

} /* namespace fdit_detail */
