/*
 * Ferrite-DiT FD-Q21-W2 — Pure-CUDA Qwen-Image-2.1 7B INT8-ConvRot 32-Layer DiT engine.
 * Base (649-key) & Turbo (680-key) unified. Reuses ferrite-dit primitives declared in
 * ferrite_dit_api.h (fdit_convrot_quant_i8_bf16 / fdit_int8_gemm_bf16 / fdit_bf16_gemm_bf16)
 * and the zero-dependency safetensors reader (fdit_safetensors.hpp).
 * All __global__ kernels are file-scope `static` (internal linkage) so nm -g shows only the
 * FDIT_API exports; no large stack/local arrays inside token kernels (STACK:0 LOCAL:0 target).
 */
#include "fdit_qwen21_dit.h"
#include "ferrite_dit_api.h"
#include "fdit_safetensors.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublasLt.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>


constexpr int kDim = 4096;          /* inner_dim                                   */
constexpr int kHeads = 32;          /* num_heads                                   */
constexpr int kHeadDim = 128;       /* head_dim                                    */
constexpr int kMlpH = 12288;        /* mlp_hidden                                  */
constexpr int kGU = 2 * kMlpH;      /* gate_up N = 24576                           */
constexpr int kLayers = 32;         /* transformer blocks                          */
constexpr float kEps = 1e-6f;       /* eps                                         */
constexpr int kRopePairs = kHeadDim / 2;             /* 64 rotation pairs per head */
constexpr int kAx0Pairs = 8;        /* axes_dims_rope=(16,56,56) -> pair counts    */
constexpr int kAx1Pairs = 28;       /*   axis0:8 pairs, axis1:28, axis2:28         */
constexpr int kModRowStride = 4 * kDim; /* modulation row stride (scale1,gate1,scale2,gate2) */
constexpr size_t kLtWsBytes = 32u << 20;            /* cuBLASLt workspace           */
constexpr int kGemmChunkRows = 512;                 /* Legacy / <256-row i32 scratch cap */
constexpr int kGemmChunkRowsSol = 8192;             /* Fused IMMA Tensor-Core chunk (0 B scratch for mc>=256) */

static inline int32_t q21_next_chunk_sol(long rem) {
    if (rem <= kGemmChunkRowsSol) return static_cast<int32_t>(rem);
    if ((rem - kGemmChunkRowsSol) < 256L && rem >= 512L) return static_cast<int32_t>(rem - 256L);
    return kGemmChunkRowsSol;
}

/* Fast device-side 64-bit content hash (eliminates multi-MB synchronous PCIe D2H per step while
 * remaining sensitive to ANY single bit change anywhere in ref_lat or txt_dev). */
static __global__ void q21_dev_hash64_kernel(const uint32_t* __restrict__ words, long n_words,
                                             unsigned long long* __restrict__ out_hash) {
    __shared__ unsigned long long s_xor[256];
    __shared__ unsigned long long s_sum[256];
    const int tid = threadIdx.x;
    unsigned long long hx = 0ull, hs = 0ull;
    for (long i = tid; i < n_words; i += 256) {
        unsigned long long v = static_cast<unsigned long long>(words[i]);
        unsigned long long z = (v + 0x9E3779B97F4A7C15ull + (static_cast<unsigned long long>(i) << 6)
                                + (static_cast<unsigned long long>(i) >> 2));
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z = z ^ (z >> 31);
        hx ^= z;
        hs += z;
    }
    s_xor[tid] = hx;
    s_sum[tid] = hs;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            s_xor[tid] ^= s_xor[tid + off];
            s_sum[tid] += s_sum[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_hash[0] = (s_xor[0] * 1099511628211ull) ^ s_sum[0] ^ 1469598103934665603ull;
    }
}

/* Round-to-nearest-even f32 -> bf16 -> f32 (host mirror of device conversion). */
static inline float bf16_round_f32(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    u &= 0xFFFF0000u;
    float r;
    memcpy(&r, &u, 4);
    return r;
}

static __device__ __forceinline__ float bf2f(__nv_bfloat16 v) { return __bfloat162float(v); }
static __device__ __forceinline__ __nv_bfloat16 f2bf(float v) { return __float2bfloat16(v); }

/* ----------------------------- kernels (all static) ----------------------------- */

/* context f32 [n] -> bf16 [n] (txt_is_bf16 == 0 upload path). */
static __global__ void q21_cast_f32_bf16(const float* __restrict__ x, __nv_bfloat16* __restrict__ y, long n) {
    long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = f2bf(x[i]);
}

/* ZeroCenteredRMSNorm: y = x * rsqrt(mean(x^2)+eps) * (w + 1.0f). One block per row of D=4096. */
static __global__ void q21_zcrmsnorm(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                                     __nv_bfloat16* __restrict__ y, int D) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;               /* blockDim.x == 256 */
    const __nv_bfloat16* xr = x + static_cast<long>(row) * D;
    float acc = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) { float v = bf2f(xr[i]); acc = fmaf(v, v, acc); }
    __shared__ float red[8];
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if ((tid & 31) == 0) red[tid >> 5] = acc;
    __syncthreads();
    if (tid < 8) {
        float s = (tid < (int)(blockDim.x >> 5)) ? red[tid] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) s += __shfl_xor_sync(0xffu, s, off);
        if (tid == 0) red[0] = s;
    }
    __syncthreads();
    const float inv = rsqrtf(red[0] / static_cast<float>(D) + kEps);
    for (int i = tid; i < D; i += blockDim.x) y[static_cast<long>(row) * D + i] = f2bf(bf2f(xr[i]) * inv * (bf2f(w[i]) + 1.0f));
}

/* Scale-only non-affine LayerNorm *(1+scale). mod layout: per-row-group base pointer with row stride.
 * use_mod: scale_ptr points at modulation buffer [rows][kModRowStride]; field_off selects the field.
 * Row group selection: token index < prefix_len -> row 1 (t=0), else row 0 (t_round). */
static __global__ void q21_ln_mod(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ y,
                                  const __nv_bfloat16* __restrict__ scale_base, int prefix_thresh,
                                  int row_base, int field_off,
                                  int shared_scale, const __nv_bfloat16* __restrict__ single_scale, int D) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const __nv_bfloat16* xr = x + static_cast<long>(row) * D;
    /* True LayerNorm statistics: sum and sum-of-squares reduced together. */
    float s1 = 0.0f, s2 = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) { float v = bf2f(xr[i]); s1 += v; s2 = fmaf(v, v, s2); }
    __shared__ float redS[8], redQ[8];
    for (int off = 16; off > 0; off >>= 1) {
        s1 += __shfl_xor_sync(0xffffffffu, s1, off);
        s2 += __shfl_xor_sync(0xffffffffu, s2, off);
    }
    if ((tid & 31) == 0) { redS[tid >> 5] = s1; redQ[tid >> 5] = s2; }
    __syncthreads();
    if (tid < 8) {
        const int nw = (int)(blockDim.x >> 5);
        float a = (tid < nw) ? redS[tid] : 0.0f;
        float bq = (tid < nw) ? redQ[tid] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            a += __shfl_xor_sync(0xffu, a, off);
            bq += __shfl_xor_sync(0xffu, bq, off);
        }
        if (tid == 0) { redS[0] = a; redQ[0] = bq; }
    }
    __syncthreads();
    const float mean = redS[0] / static_cast<float>(D);
    float var = redQ[0] / static_cast<float>(D) - mean * mean;
    var = fmaxf(var, 0.0f);
    const float inv = rsqrtf(var + kEps);   /* LayerNorm: (x - mean) / sqrt(var + eps), no affine shift */
    /* Global token index = row + row_base; group 1 (t=0) iff it lies in [0..prefix_thresh).
     * Cache-hit passes row local target indices with row_base = prefix_len so they always map to group 0. */
    const int grp = shared_scale ? 0 : (((row + row_base) < prefix_thresh) ? 1 : 0);
    for (int i = tid; i < D; i += blockDim.x) {
        const float sv = shared_scale ? bf2f(single_scale[i])
                                      : bf2f(scale_base[static_cast<long>(grp) * kModRowStride + field_off + i]);
        const float v = bf2f(xr[i]);
        y[static_cast<long>(row) * D + i] = f2bf((v - mean) * inv * (1.0f + sv));
    }
}

/* Per-head RMSNorm(128, eps, NO +1) over rows of length head_dim*heads laid out [M][H*128].
 * Single-warp reduction: blockDim.x == 32, each lane owns 4 consecutive head dims.
 * No shared memory and no cross-warp synchronization needed (all lanes active). */
static __global__ void q21_rmsnorm_heads(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w, int M) {
    const int tok_head = blockIdx.x;            /* one block per (token, head) */
    const int tok = tok_head / kHeads;
    const int head = tok_head - tok * kHeads;
    if (tok >= M) return;
    const int lane = threadIdx.x;               /* blockDim.x == 32 */
    __nv_bfloat16* p = x + static_cast<long>(tok) * (kHeads * kHeadDim) + head * kHeadDim;
    float v[4];
    float acc = 0.0f;
    #pragma unroll
    for (int u = 0; u < 4; ++u) { v[u] = bf2f(p[lane * 4 + u]); acc = fmaf(v[u], v[u], acc); }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    const float inv = rsqrtf(acc / static_cast<float>(kHeadDim) + kEps);
    #pragma unroll
    for (int u = 0; u < 4; ++u) p[lane * 4 + u] = f2bf(v[u] * inv * bf2f(w[lane * 4 + u]));
}

/* Apply precomputed rope cos/sin tables [N][64] to Q and K buffers [N][H*128] in place.
 * Flat work items over (token, head, pair). Pair p -> axis segment & local pair index. */
static __global__ void q21_rope_apply(__nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k,
                                      const float* __restrict__ cosp, const float* __restrict__ sinp, long total) {
    long idx = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int p = static_cast<int>(idx % kRopePairs);
    const long th = idx / kRopePairs;
    const int head = static_cast<int>(th % kHeads);
    const long tok = th / kHeads;
    /* The cos/sin tables are indexed per TOKEN and pair ([tok][64]); the host builder already
     * folded the (16,56,56) axis segmentation into each entry's frequency. Consecutive-pair
     * rotation therefore uses the flat pair index p directly: dims [head*128 + 2p, +2). */
    const int d0 = head * kHeadDim + p * 2;
    const long tbase = tok * kRopePairs + p;
    const float c = cosp[tbase], s = sinp[tbase];
    __nv_bfloat16* qb = q + tok * (kHeads * kHeadDim) + d0;
    float x0 = bf2f(qb[0]), x1 = bf2f(qb[1]);
    qb[0] = f2bf(x0 * c - x1 * s);
    qb[1] = f2bf(x0 * s + x1 * c);
    __nv_bfloat16* kb = k + tok * (kHeads * kHeadDim) + d0;
    x0 = bf2f(kb[0]); x1 = bf2f(kb[1]);
    kb[0] = f2bf(x0 * c - x1 * s);
    kb[1] = f2bf(x0 * s + x1 * c);
}

/* Segment-masked full-sequence attention. One warp per (row, head); lane l owns dims [4l,4l+4).
 * Mask rule (contract): text-segment rows attend causally over [0..row]; image/ref/target-chunk
 * rows attend FULLY over [0..seg_end) so image blocks are bidirectional internally — this makes
 * the miss pass agree with the prefix-cache-hit path on target rows. QK dots carry the standard
 * 1/sqrt(head_dim) softmax scale. */
static __global__ void q21_attn_causal(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ K,
                                       const __nv_bfloat16* __restrict__ V, __nv_bfloat16* __restrict__ O, int N,
                                       const int* __restrict__ seg_end, const int* __restrict__ seg_kind,
                                       const int* __restrict__ seg_of_tok) {
    const int wid = static_cast<int>(blockIdx.x);       /* one warp per block */
    const int row = wid / kHeads;
    const int head = wid - row * kHeads;
    if (row >= N) return;
    const int lane = threadIdx.x;                        /* blockDim.x == 32 */
    const long hbase = static_cast<long>(head) * kHeadDim;
    const int sgi = seg_of_tok[row];
    const int jmax = (seg_kind[sgi] == 0) ? row : (seg_end[sgi] - 1);
    const float qs = rsqrtf((float)kHeadDim);
    float qv[4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) qv[u] = bf2f(Q[static_cast<long>(row) * (kHeads * kHeadDim) + hbase + lane * 4 + u]);
    float m = -1e30f, lsum = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int j = 0; j <= jmax; ++j) {
        float kv[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) kv[u] = bf2f(K[static_cast<long>(j) * (kHeads * kHeadDim) + hbase + lane * 4 + u]);
        float dot = (qv[0]*kv[0] + qv[1]*kv[1] + qv[2]*kv[2] + qv[3]*kv[3]) * qs;
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        const float m_new = fmaxf(m, dot);
        const float scale_old = __expf(m - m_new);
        const float p = __expf(dot - m_new);
        lsum = lsum * scale_old + p;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            float vv = bf2f(V[static_cast<long>(j) * (kHeads * kHeadDim) + hbase + lane * 4 + u]);
            acc[u] = acc[u] * scale_old + p * vv;
        }
        m = m_new;
    }
    const float inv = 1.0f / lsum;
    #pragma unroll
    for (int u = 0; u < 4; ++u) O[static_cast<long>(row) * (kHeads * kHeadDim) + hbase + lane * 4 + u] = f2bf(acc[u] * inv);
}

/* f32 CHW [64][h*w] -> BF16 row-major [h*w][64] (ref/target latent -> img_in gemm input). */
static __global__ void q21_transpose_in(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int hw) {
    long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<long>(hw) * 64) return;
    const int r = static_cast<int>(i / 64);
    const int c = static_cast<int>(i - static_cast<long>(r) * 64);
    dst[i] = f2bf(src[static_cast<long>(c) * hw + r]);
}

/* Prefix-cache-hit attention: Nt compacted target query rows attend cached prefix K/V
 * [0..prefix_len) plus freshly computed target K/V [0..Nt) (full attention over target).
 * Q/O/Kt/Vt are compacted target-only buffers indexed locally; Kc/Vc hold the prefix cache. */
static __global__ void q21_attn_cachehit(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ Kc,
                                         const __nv_bfloat16* __restrict__ Vc, int prefix_len,
                                         const __nv_bfloat16* __restrict__ Kt, const __nv_bfloat16* __restrict__ Vt,
                                         __nv_bfloat16* __restrict__ O, int Nt) {
    const int wid = static_cast<int>(blockIdx.x);
    const int row = wid / kHeads;                        /* local target-row index [0..Nt) */
    const int head = wid - row * kHeads;
    if (row >= Nt) return;
    const int lane = threadIdx.x;
    const long hbase = static_cast<long>(head) * kHeadDim;
    float qv[4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) qv[u] = bf2f(Q[static_cast<long>(row) * (kHeads * kHeadDim) + hbase + lane * 4 + u]);
    float m = -1e30f, lsum = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int pass = 0; pass < 2; ++pass) {
        const int jend = (pass == 0) ? prefix_len : Nt;
        const __nv_bfloat16* Kp = (pass == 0) ? Kc : Kt;
        const __nv_bfloat16* Vp = (pass == 0) ? Vc : Vt;
        for (int jl = 0; jl < jend; ++jl) {
            float kv[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) kv[u] = bf2f(Kp[static_cast<long>(jl) * (kHeads * kHeadDim) + hbase + lane * 4 + u]);
            float dot = (qv[0]*kv[0] + qv[1]*kv[1] + qv[2]*kv[2] + qv[3]*kv[3]) * rsqrtf((float)kHeadDim);
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
            const float m_new = fmaxf(m, dot);
            const float scale_old = __expf(m - m_new);
            const float p = __expf(dot - m_new);
            lsum = lsum * scale_old + p;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                float vv = bf2f(Vp[static_cast<long>(jl) * (kHeads * kHeadDim) + hbase + lane * 4 + u]);
                acc[u] = acc[u] * scale_old + p * vv;
            }
            m = m_new;
        }
    }
    const float inv = 1.0f / lsum;
    #pragma unroll
    for (int u = 0; u < 4; ++u) O[static_cast<long>(row) * (kHeads * kHeadDim) + hbase + lane * 4 + u] = f2bf(acc[u] * inv);
}

/* ------------------------- FD-W31u Pure-PTX BF16 FlashAttention-2 -------------------------
 * Dynamic per-call opt-out (NEVER cached): FDIT_Q21_DIT_ATTN_LEGACY=1 restores the legacy
 * one-warp-per-token scalar kernels verbatim. The FA2 SoL kernels replace q21_attn_causal /
 * q21_attn_cachehit on sm >= 80 with mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
 * following the battle-proven fdit_ben3.cu k_attn_bf16_io pattern adapted to D = 128 and the
 * [N, H*D] stride-4096 layout: Br = 64 query rows per block (4 warps x 16 rows), Bc = 32
 * keys/values per tile, SMEM sQ[64][136] + sKV[32][136] (reused sequentially for K then V)
 * = 26 KB, __launch_bounds__(128, 2), zero workspace growth, CUDA-Graph capture safe.
 * Q fragments are rebuilt from sQ INSIDE the KV loop (never held simultaneously with the
 * o_acc[16][4] = 64 FP32 accumulators) so ptxas keeps 0 B stack / 0 B spill stores / 0 B
 * spill loads on BOTH sm_80 and sm_120. sm < 80 falls back to an identical-geometry scalar
 * FP32 pipeline mirroring the legacy math exactly. */

static inline bool q21_attn_use_legacy() {
    const char* e = std::getenv("FDIT_Q21_DIT_ATTN_LEGACY");
    return e != nullptr && std::strcmp(e, "1") == 0;
}

/* FD-W32e dynamic per-call opt-out (NEVER cached): FDIT_Q21_DIT_OPS_LEGACY=1 restores the legacy
 * scalar elementwise/norm/RoPE kernels and the 3x QKV quant path verbatim. Read on EVERY
 * forward_impl call; fully independent of FDIT_Q21_DIT_ATTN_LEGACY above. */
static inline bool q21_ops_use_legacy() {
    const char* e = std::getenv("FDIT_Q21_DIT_OPS_LEGACY");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
}

/* PTX cvt.rn.bf16x2.f32: low 16 bits <- lo, high 16 bits <- hi (ben3_pack_bf16x2 parity). */
static __device__ __forceinline__ uint32_t q21_pack_bf16x2(float lo, float hi) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

/* Pack two BF16 halves living at DIFFERENT SMEM rows (same dim) into one word: low <- lo,
 * high <- hi. Used for the V B-operand key pairs (V[k,d], V[k+1,d]). */
static __device__ __forceinline__ uint32_t q21_pack_bf16_pair(__nv_bfloat16 lo, __nv_bfloat16 hi) {
    const uint32_t a = static_cast<uint32_t>(__bfloat16_as_ushort(lo));
    const uint32_t b = static_cast<uint32_t>(__bfloat16_as_ushort(hi));
    return a | (b << 16);
}

/* One A-fragment element: RAW uint32_t load of two adjacent SMEM BF16s (base-2 scaling is
 * applied to the fp32 S accumulator AFTER the k-loop, never to the BF16 operands).
 * sQ is 16B-aligned and every fragment offset is even -> the uint32 load is always aligned. */
static __device__ __forceinline__ uint32_t q21_q_frag_el(const __nv_bfloat16* qp) {
    return *reinterpret_cast<const uint32_t*>(qp);
}

/* Segment-masked full-sequence attention — Pure-PTX BF16 Tensor-Core FlashAttention-2 SoL.
 * Same public contract as q21_attn_causal (identical mask rule and 1/sqrt(head_dim) scale),
 * grid dim3((N+63)/64, kHeads) x dim3(128). */
static __global__ void __launch_bounds__(128, 2)
q21_attn_causal_fa2_sol(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ K,
                        const __nv_bfloat16* __restrict__ V, __nv_bfloat16* __restrict__ O, int N,
                        const int* __restrict__ seg_end, const int* __restrict__ seg_kind,
                        const int* __restrict__ seg_of_tok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    /* sQ[64][136] BF16 = 17,408 B + sKV[32][136] BF16 = 8,704 B (K then V reused in place)
     * = 26,112 B; padded stride 136 BF16 (272 B) keeps every uint4 tile load 16B-aligned. */
    __shared__ __align__(16) __nv_bfloat16 sQ[64][136];
    __shared__ __align__(16) __nv_bfloat16 sKV[32][136];
    __shared__ int s_jmax[4];
    __shared__ int s_jmin[4];

    const int tid     = threadIdx.x;            /* dim3(128): 4 warps linear */
    const int warp_id = tid >> 5;                /* 0..3: one warp per 16 query rows */
    const int lane    = tid & 31;
    const int group   = lane >> 2;               /* 0..7 */
    const int t4      = lane & 3;                /* 0..3 */
    const int head    = blockIdx.y;
    const int q_block = blockIdx.x * 64;
    const int r0l     = warp_id * 16 + group;    /* sQ-local row of this lane's MMA row r0 */
    const int r0      = q_block + r0l;           /* global query row */
    const int r1      = r0 + 8;                  /* global query row + 8 */

    /* Phase 1: cooperative Q tile load — ONE uint4 (8 BF16) per idx over 64*16 chunks
     * (16 chunks x 8 dims == the full 128-dim head per row), OOB rows zero-padded. */
    for (int idx = tid; idx < 64 * 16; idx += 128) {
        const int row = idx >> 4;
        const int seg = idx & 15;                 /* 8-dim chunk within the 128-dim head */
        const long gr = static_cast<long>(q_block) + row;
        uint4 g0 = make_uint4(0u, 0u, 0u, 0u);
        if (gr < N) {
            const __nv_bfloat16* qp = Q + gr * (kHeads * kHeadDim) + head * kHeadDim + seg * 8;
            g0 = *reinterpret_cast<const uint4*>(qp);
        }
        *reinterpret_cast<uint4*>(&sQ[row][seg * 8]) = g0;
    }

    /* Per-row exclusive key end: text rows (kind 0) attend causally [0..row]; image/ref/target
     * rows attend FULLY over [0..seg_end). OOB rows get je = 0 (fully masked, never written). */
    auto row_jend = [&](int r) -> int {
        if (r >= N) return 0;
        const int sgi = seg_of_tok[r];
        return (seg_kind[sgi] == 0) ? r + 1 : seg_end[sgi];
    };
    if (tid == 0) {
        #pragma unroll
        for (int w = 0; w < 4; ++w) { s_jmax[w] = -1; s_jmin[w] = INT_MAX; }
    }
    __syncthreads();
    int wmx = -1, wmn = INT_MAX;
    {
        const int je0 = row_jend(r0), je1 = row_jend(r1);
        if (je0 > 0) { wmx = wmx > je0 ? wmx : je0; wmn = wmn < je0 ? wmn : je0; }
        if (je1 > 0) { wmx = wmx > je1 ? wmx : je1; wmn = wmn < je1 ? wmn : je1; }
        for (int off = 16; off > 0; off >>= 1) {
            /* Bind the shuffled operand BEFORE the ternary: two __shfl_xor_sync calls inside
             * one ?: expression would diverge-evaluate and deadlock the warp reduction. */
            const int omx = __shfl_xor_sync(0xffffffffu, wmx, off);
            const int omn = __shfl_xor_sync(0xffffffffu, wmn, off);
            wmx = (wmx > omx) ? wmx : omx;
            wmn = (wmn < omn) ? wmn : omn;
        }
        if (lane == 0) { atomicMax(&s_jmax[warp_id], wmx); atomicMin(&s_jmin[warp_id], wmn); }
    }
    __syncthreads();
    int tile_jmax = -1, tile_jmin = INT_MAX;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        tile_jmax = tile_jmax > s_jmax[w] ? tile_jmax : s_jmax[w];
        tile_jmin = tile_jmin < s_jmin[w] ? tile_jmin : s_jmin[w];
    }

    /* O accumulators: o_acc[dt][e], dt = output-dim tile (16 x 8 dims across D = 128),
     * e = C-fragment element of the m16n8k16 MMA. m/l per row pair. */
    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt)
        o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f;
    const float scale_log2 = rsqrtf((float)kHeadDim) * 1.4426950408889634f;

    /* ---- KV tile loop: Bc = 32 keys/values per tile; break as soon as kv_start > tile_jmax ---- */
    for (int kv_start = 0; kv_start < tile_jmax; kv_start += 32) {
        /* Cooperative K tile load into sKV: c = tid >> 2 (key row 0..31), dc = (tid&3)*32
         * (head-dim offset); four uint4 loads per thread, OOB rows zero-filled. */
        const int c  = tid >> 2;
        const int dc = (tid & 3) * 32;
        {
            const long jg = static_cast<long>(kv_start) + c;
            uint4 g[4];
            if (jg < N) {
                const __nv_bfloat16* kp = K + jg * (kHeads * kHeadDim) + head * kHeadDim + dc;
                g[0] = *reinterpret_cast<const uint4*>(kp);
                g[1] = *reinterpret_cast<const uint4*>(kp + 8);
                g[2] = *reinterpret_cast<const uint4*>(kp + 16);
                g[3] = *reinterpret_cast<const uint4*>(kp + 24);
            } else {
                g[0] = g[1] = g[2] = g[3] = make_uint4(0u, 0u, 0u, 0u);
            }
            uint4* dst = reinterpret_cast<uint4*>(&sKV[c][dc]);
            dst[0] = g[0]; dst[1] = g[1]; dst[2] = g[2]; dst[3] = g[3];
        }
        __syncthreads();

        /* S = Q@K^T via mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32:
         * A frags rebuilt from sQ ON THE FLY (scaled by scale_log2 so S is base-2),
         * B frags are adjacent SMEM BF16 pairs along the head dim. C layout:
         * s[nt][e] holds keys nt*8+t4*2(+1), rows r0 / r0+8. */
        float s[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int kk = ks * 16;
            const bool ok0 = (r0 < N), ok1 = (r1 < N);
            const uint32_t a0 = ok0 ? q21_q_frag_el(&sQ[r0l][kk + t4 * 2]) : 0u;
            const uint32_t a1 = ok1 ? q21_q_frag_el(&sQ[r0l + 8][kk + t4 * 2]) : 0u;
            const uint32_t a2 = ok0 ? q21_q_frag_el(&sQ[r0l][kk + t4 * 2 + 8]) : 0u;
            const uint32_t a3 = ok1 ? q21_q_frag_el(&sQ[r0l + 8][kk + t4 * 2 + 8]) : 0u;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sKV[nt * 8 + group][kk + t4 * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sKV[nt * 8 + group][kk + t4 * 2 + 8]);
                float d0 = s[nt][0], d1 = s[nt][1], d2 = s[nt][2], d3 = s[nt][3];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                      "r"(b0), "r"(b1));
                s[nt][0] = d0; s[nt][1] = d1; s[nt][2] = d2; s[nt][3] = d3;
            }
        }
        /* Base-2 domain: scale the fp32 S accumulator once after the k-loop (raw BF16
         * operands never carry the scale). */
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s[nt][0] *= scale_log2; s[nt][1] *= scale_log2;
            s[nt][2] *= scale_log2; s[nt][3] *= scale_log2;
        }

        /* Mask: full tile (kv_start+32 <= tile_jmin) skips per-element checks entirely;
         * otherwise mask j >= jmax_r (je_r already folds j >= N for valid rows). */
        const bool full_tile = (kv_start + 32 <= tile_jmin);
        if (!full_tile) {
            const int je0 = row_jend(r0), je1 = row_jend(r1);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int k_even = kv_start + nt * 8 + t4 * 2;
                const int k_odd  = k_even + 1;
                if (k_even >= je0) { s[nt][0] = -1e30f; }
                if (k_odd  >= je0) { s[nt][1] = -1e30f; }
                if (k_even >= je1) { s[nt][2] = -1e30f; }
                if (k_odd  >= je1) { s[nt][3] = -1e30f; }
            }
        }

        /* SINGLE-pass online softmax on exp2f — one 4-lane butterfly max -> one alpha pair ->
         * p written IN-PLACE over s -> one butterfly sum -> one o rescale. */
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
        const float m_blk0 = fmaxf(m0, me0);
        const float m_blk1 = fmaxf(m1, me1);
        /* Guard the very first tile: alpha starts at exactly 0 when m is still -1e30f. */
        const float alpha0 = (m0 <= -1e29f) ? 0.0f : exp2f(m0 - m_blk0);
        const float alpha1 = (m1 <= -1e29f) ? 0.0f : exp2f(m1 - m_blk1);
        const bool dead0 = (m_blk0 <= -1e29f), dead1 = (m_blk1 <= -1e29f);
        float le0 = 0.0f, le1 = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float p0 = dead0 ? 0.0f : exp2f(s[nt][0] - m_blk0);
            const float p1 = dead0 ? 0.0f : exp2f(s[nt][1] - m_blk0);
            const float p2 = dead1 ? 0.0f : exp2f(s[nt][2] - m_blk1);
            const float p3 = dead1 ? 0.0f : exp2f(s[nt][3] - m_blk1);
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
        for (int dt = 0; dt < 16; ++dt) {
            o_acc[dt][0] *= alpha0; o_acc[dt][1] *= alpha0;
            o_acc[dt][2] *= alpha1; o_acc[dt][3] *= alpha1;
        }
        m0 = m_blk0; m1 = m_blk1;

        /* Pack P into BF16 A fragments (adjacent key pairs per thread pack directly). */
        uint32_t pa[8];
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            pa[kt * 4 + 0] = q21_pack_bf16x2(s[kt * 2 + 0][0], s[kt * 2 + 0][1]);
            pa[kt * 4 + 1] = q21_pack_bf16x2(s[kt * 2 + 0][2], s[kt * 2 + 0][3]);
            pa[kt * 4 + 2] = q21_pack_bf16x2(s[kt * 2 + 1][0], s[kt * 2 + 1][1]);
            pa[kt * 4 + 3] = q21_pack_bf16x2(s[kt * 2 + 1][2], s[kt * 2 + 1][3]);
        }

        /* Cooperative V tile load into the SAME sKV buffer — barrier FIRST so every warp has
         * finished reading the K tile from sKV before any thread overwrites it. */
        __syncthreads();
        {
            const long jg = static_cast<long>(kv_start) + c;
            uint4 g[4];
            if (jg < N) {
                const __nv_bfloat16* vp = V + jg * (kHeads * kHeadDim) + head * kHeadDim + dc;
                g[0] = *reinterpret_cast<const uint4*>(vp);
                g[1] = *reinterpret_cast<const uint4*>(vp + 8);
                g[2] = *reinterpret_cast<const uint4*>(vp + 16);
                g[3] = *reinterpret_cast<const uint4*>(vp + 24);
            } else {
                g[0] = g[1] = g[2] = g[3] = make_uint4(0u, 0u, 0u, 0u);
            }
            uint4* dst = reinterpret_cast<uint4*>(&sKV[c][dc]);
            dst[0] = g[0]; dst[1] = g[1]; dst[2] = g[2]; dst[3] = g[3];
        }
        __syncthreads();

        /* O += P @ V via mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32: B operand is
         * V^T — key pairs (V[k,d], V[k+1,d]) packed via q21_pack_bf16_pair exactly as the
         * proven __byte_perm V-load of k_attn_bf16_io packs its transposed tile. */
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                const uint32_t b0 = q21_pack_bf16_pair(sKV[kt * 16 + t4 * 2][dt * 8 + group],
                                                       sKV[kt * 16 + t4 * 2 + 1][dt * 8 + group]);
                const uint32_t b1 = q21_pack_bf16_pair(sKV[kt * 16 + t4 * 2 + 8][dt * 8 + group],
                                                       sKV[kt * 16 + t4 * 2 + 9][dt * 8 + group]);
                float d0 = o_acc[dt][0], d1 = o_acc[dt][1], d2 = o_acc[dt][2], d3 = o_acc[dt][3];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(pa[kt * 4 + 0]), "r"(pa[kt * 4 + 1]), "r"(pa[kt * 4 + 2]), "r"(pa[kt * 4 + 3]),
                      "r"(b0), "r"(b1));
                o_acc[dt][0] = d0; o_acc[dt][1] = d1; o_acc[dt][2] = d2; o_acc[dt][3] = d3;
            }
        }
        __syncthreads();   /* before the next K tile overwrites sKV */
    }

    /* ---- epilogue: lane owns (row r0/r1, col dt*8 + t4*2..+1). Normalize by inv_l, pack
     * bf16x2 and store as ONE aligned 32-bit word into O[row*4096 + head*128 + d]. ---- */
    {
        const float inv_l0 = (l0 > 0.0f) ? 1.0f / l0 : 0.0f;
        const float inv_l1 = (l1 > 0.0f) ? 1.0f / l1 : 0.0f;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int col = dt * 8 + t4 * 2;
            if (r0 < N) {
                uint32_t* op = reinterpret_cast<uint32_t*>(O + static_cast<long>(r0) * (kHeads * kHeadDim)
                                                           + head * kHeadDim + col);
                op[0] = q21_pack_bf16x2(o_acc[dt][0] * inv_l0, o_acc[dt][1] * inv_l0);
            }
            if (r1 < N) {
                uint32_t* op = reinterpret_cast<uint32_t*>(O + static_cast<long>(r1) * (kHeads * kHeadDim)
                                                           + head * kHeadDim + col);
                op[0] = q21_pack_bf16x2(o_acc[dt][2] * inv_l1, o_acc[dt][3] * inv_l1);
            }
        }
    }
#else
    /* ---- scalar FP32 CUDA-core fallback for sm < 80: identical grid geometry, warp-per-row
     * streaming that mirrors q21_attn_causal verbatim so results match on every arch. ---- */
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int head = blockIdx.y;
    const long hbase = static_cast<long>(head) * kHeadDim;
    const float qs = rsqrtf((float)kHeadDim);
    for (int i = warp_id; i < 64; i += 4) {
        const int row = blockIdx.x * 64 + i;
        if (row >= N) continue;
        const int sgi = seg_of_tok[row];
        const int jmax = (seg_kind[sgi] == 0) ? row : (seg_end[sgi] - 1);
        float qv[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) qv[u] = bf2f(Q[static_cast<long>(row) * (kHeads * kHeadDim) + hbase + lane * 4 + u]);
        float m = -1e30f, lsum = 0.0f;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int j = 0; j <= jmax; ++j) {
            float kv[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) kv[u] = bf2f(K[static_cast<long>(j) * (kHeads * kHeadDim) + hbase + lane * 4 + u]);
            float dot = (qv[0]*kv[0] + qv[1]*kv[1] + qv[2]*kv[2] + qv[3]*kv[3]) * qs;
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
            const float m_new = fmaxf(m, dot);
            const float scale_old = __expf(m - m_new);
            const float p = __expf(dot - m_new);
            lsum = lsum * scale_old + p;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                float vv = bf2f(V[static_cast<long>(j) * (kHeads * kHeadDim) + hbase + lane * 4 + u]);
                acc[u] = acc[u] * scale_old + p * vv;
            }
            m = m_new;
        }
        const float inv = 1.0f / lsum;
        #pragma unroll
        for (int u = 0; u < 4; ++u)
            O[static_cast<long>(row) * (kHeads * kHeadDim) + hbase + lane * 4 + u] = f2bf(acc[u] * inv);
    }
#endif
}

/* Prefix-cache-hit attention — Pure-PTX BF16 Tensor-Core FlashAttention-2 SoL. Span 0 walks
 * the cached prefix K/V [Kc,Vc][0..prefix_len), Span 1 the fresh target K/V [Kt,Vt][0..Nt),
 * sharing ONE online-softmax state (m0,m1,l0,l1,o_acc) exactly like the legacy two-pass loop.
 * Same public contract as q21_attn_cachehit; grid dim3((Nt+63)/64, kHeads) x dim3(128). */
static __global__ void __launch_bounds__(128, 2)
q21_attn_cachehit_fa2_sol(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ Kc,
                          const __nv_bfloat16* __restrict__ Vc, int prefix_len,
                          const __nv_bfloat16* __restrict__ Kt, const __nv_bfloat16* __restrict__ Vt,
                          __nv_bfloat16* __restrict__ O, int Nt) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) __nv_bfloat16 sQ[64][136];
    __shared__ __align__(16) __nv_bfloat16 sKV[32][136];

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int group   = lane >> 2;
    const int t4      = lane & 3;
    const int head    = blockIdx.y;
    const int q_block = blockIdx.x * 64;
    const int r0l     = warp_id * 16 + group;
    const int r0      = q_block + r0l;
    const int r1      = r0 + 8;

    /* Phase 1: cooperative Q tile load (compact target-only rows), ONE uint4 (8 BF16) per idx
     * over 64*16 chunks, OOB rows zero-padded. */
    for (int idx = tid; idx < 64 * 16; idx += 128) {
        const int row = idx >> 4;
        const int seg = idx & 15;
        const long gr = static_cast<long>(q_block) + row;
        uint4 g0 = make_uint4(0u, 0u, 0u, 0u);
        if (gr < Nt) {
            const __nv_bfloat16* qp = Q + gr * (kHeads * kHeadDim) + head * kHeadDim + seg * 8;
            g0 = *reinterpret_cast<const uint4*>(qp);
        }
        *reinterpret_cast<uint4*>(&sQ[row][seg * 8]) = g0;
    }
    __syncthreads();

    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt)
        o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f;
    const float scale_log2 = rsqrtf((float)kHeadDim) * 1.4426950408889634f;

    /* ---- ONE unified KV loop over [prefix_len + Nt): global key jg < prefix_len reads the
     * cached prefix K/V (Kc/Vc), jg >= prefix_len reads the fresh target K/V (Kt/Vt). A single
     * monotonic tile sequence — identical to the miss pass's causal tile order — keeps the online
     * softmax state updates bit-identical between HIT and MISS (0-ULP HIT == MISS). ---- */
    const int total_len = prefix_len + Nt;
    for (int kv_start = 0; kv_start < total_len; kv_start += 32) {
        const int c  = tid >> 2;
        const int dc = (tid & 3) * 32;
        {
            const long jg = static_cast<long>(kv_start) + c;
            const bool in_prefix = (jg < prefix_len);
            const long jj = in_prefix ? jg : (jg - prefix_len);
            const __nv_bfloat16* kp = in_prefix ? (Kc + jj * (kHeads * kHeadDim) + head * kHeadDim + dc)
                                                : (Kt + jj * (kHeads * kHeadDim) + head * kHeadDim + dc);
            uint4 g[4];
            if (jg < total_len) {
                g[0] = *reinterpret_cast<const uint4*>(kp);
                g[1] = *reinterpret_cast<const uint4*>(kp + 8);
                g[2] = *reinterpret_cast<const uint4*>(kp + 16);
                g[3] = *reinterpret_cast<const uint4*>(kp + 24);
            } else {
                g[0] = g[1] = g[2] = g[3] = make_uint4(0u, 0u, 0u, 0u);
            }
            uint4* dst = reinterpret_cast<uint4*>(&sKV[c][dc]);
            dst[0] = g[0]; dst[1] = g[1]; dst[2] = g[2]; dst[3] = g[3];
        }
        __syncthreads();

        float s[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int kk = ks * 16;
            const bool ok0 = (r0 < Nt), ok1 = (r1 < Nt);
            const uint32_t a0 = ok0 ? q21_q_frag_el(&sQ[r0l][kk + t4 * 2]) : 0u;
            const uint32_t a1 = ok1 ? q21_q_frag_el(&sQ[r0l + 8][kk + t4 * 2]) : 0u;
            const uint32_t a2 = ok0 ? q21_q_frag_el(&sQ[r0l][kk + t4 * 2 + 8]) : 0u;
            const uint32_t a3 = ok1 ? q21_q_frag_el(&sQ[r0l + 8][kk + t4 * 2 + 8]) : 0u;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sKV[nt * 8 + group][kk + t4 * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sKV[nt * 8 + group][kk + t4 * 2 + 8]);
                float d0 = s[nt][0], d1 = s[nt][1], d2 = s[nt][2], d3 = s[nt][3];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                      "r"(b0), "r"(b1));
                s[nt][0] = d0; s[nt][1] = d1; s[nt][2] = d2; s[nt][3] = d3;
            }
        }
        /* Base-2 domain: scale the fp32 S accumulator once after the k-loop. */
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s[nt][0] *= scale_log2; s[nt][1] *= scale_log2;
            s[nt][2] *= scale_log2; s[nt][3] *= scale_log2;
        }

        /* Mask out-of-range keys (jg >= total_len); full tiles skip the check entirely. */
        if (kv_start + 32 > total_len) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int k_even = kv_start + nt * 8 + t4 * 2;
                const int k_odd  = k_even + 1;
                if (k_even >= total_len) { s[nt][0] = -1e30f; s[nt][2] = -1e30f; }
                if (k_odd  >= total_len) { s[nt][1] = -1e30f; s[nt][3] = -1e30f; }
            }
        }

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
        const float m_blk0 = fmaxf(m0, me0);
        const float m_blk1 = fmaxf(m1, me1);
        const float alpha0 = (m0 <= -1e29f) ? 0.0f : exp2f(m0 - m_blk0);
        const float alpha1 = (m1 <= -1e29f) ? 0.0f : exp2f(m1 - m_blk1);
        const bool dead0 = (m_blk0 <= -1e29f), dead1 = (m_blk1 <= -1e29f);
        float le0 = 0.0f, le1 = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float p0 = dead0 ? 0.0f : exp2f(s[nt][0] - m_blk0);
            const float p1 = dead0 ? 0.0f : exp2f(s[nt][1] - m_blk0);
            const float p2 = dead1 ? 0.0f : exp2f(s[nt][2] - m_blk1);
            const float p3 = dead1 ? 0.0f : exp2f(s[nt][3] - m_blk1);
            s[nt][0] = p0; s[nt][1] = p1; s[nt][2] = p2; s[nt][3] = p3;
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
        for (int dt = 0; dt < 16; ++dt) {
            o_acc[dt][0] *= alpha0; o_acc[dt][1] *= alpha0;
            o_acc[dt][2] *= alpha1; o_acc[dt][3] *= alpha1;
        }
        m0 = m_blk0; m1 = m_blk1;

        uint32_t pa[8];
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            pa[kt * 4 + 0] = q21_pack_bf16x2(s[kt * 2 + 0][0], s[kt * 2 + 0][1]);
            pa[kt * 4 + 1] = q21_pack_bf16x2(s[kt * 2 + 0][2], s[kt * 2 + 0][3]);
            pa[kt * 4 + 2] = q21_pack_bf16x2(s[kt * 2 + 1][0], s[kt * 2 + 1][1]);
            pa[kt * 4 + 3] = q21_pack_bf16x2(s[kt * 2 + 1][2], s[kt * 2 + 1][3]);
        }

        /* Cooperative V tile load into the SAME sKV buffer — barrier FIRST so every warp
         * has finished reading the K tile from sKV before any thread overwrites it. */
        __syncthreads();
        {
            const long jg = static_cast<long>(kv_start) + c;
            const bool in_prefix = (jg < prefix_len);
            const long jj = in_prefix ? jg : (jg - prefix_len);
            const __nv_bfloat16* vp = in_prefix ? (Vc + jj * (kHeads * kHeadDim) + head * kHeadDim + dc)
                                                : (Vt + jj * (kHeads * kHeadDim) + head * kHeadDim + dc);
            uint4 g[4];
            if (jg < total_len) {
                g[0] = *reinterpret_cast<const uint4*>(vp);
                g[1] = *reinterpret_cast<const uint4*>(vp + 8);
                g[2] = *reinterpret_cast<const uint4*>(vp + 16);
                g[3] = *reinterpret_cast<const uint4*>(vp + 24);
            } else {
                g[0] = g[1] = g[2] = g[3] = make_uint4(0u, 0u, 0u, 0u);
            }
            uint4* dst = reinterpret_cast<uint4*>(&sKV[c][dc]);
            dst[0] = g[0]; dst[1] = g[1]; dst[2] = g[2]; dst[3] = g[3];
        }
        __syncthreads();

        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                const uint32_t b0 = q21_pack_bf16_pair(sKV[kt * 16 + t4 * 2][dt * 8 + group],
                                                       sKV[kt * 16 + t4 * 2 + 1][dt * 8 + group]);
                const uint32_t b1 = q21_pack_bf16_pair(sKV[kt * 16 + t4 * 2 + 8][dt * 8 + group],
                                                       sKV[kt * 16 + t4 * 2 + 9][dt * 8 + group]);
                float d0 = o_acc[dt][0], d1 = o_acc[dt][1], d2 = o_acc[dt][2], d3 = o_acc[dt][3];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(pa[kt * 4 + 0]), "r"(pa[kt * 4 + 1]), "r"(pa[kt * 4 + 2]), "r"(pa[kt * 4 + 3]),
                      "r"(b0), "r"(b1));
                o_acc[dt][0] = d0; o_acc[dt][1] = d1; o_acc[dt][2] = d2; o_acc[dt][3] = d3;
            }
        }
        __syncthreads();   /* before the next K tile overwrites sKV */
    }

    /* ---- epilogue: normalize by inv_l and write BF16 to O[row*4096 + head*128 + d]. ---- */
    {
        const float inv_l0 = (l0 > 0.0f) ? 1.0f / l0 : 0.0f;
        const float inv_l1 = (l1 > 0.0f) ? 1.0f / l1 : 0.0f;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int col = dt * 8 + t4 * 2;
            if (r0 < Nt) {
                uint32_t* op = reinterpret_cast<uint32_t*>(O + static_cast<long>(r0) * (kHeads * kHeadDim)
                                                           + head * kHeadDim + col);
                op[0] = q21_pack_bf16x2(o_acc[dt][0] * inv_l0, o_acc[dt][1] * inv_l0);
            }
            if (r1 < Nt) {
                uint32_t* op = reinterpret_cast<uint32_t*>(O + static_cast<long>(r1) * (kHeads * kHeadDim)
                                                           + head * kHeadDim + col);
                op[0] = q21_pack_bf16x2(o_acc[dt][2] * inv_l1, o_acc[dt][3] * inv_l1);
            }
        }
    }
#else
    /* ---- scalar FP32 CUDA-core fallback for sm < 80: identical grid geometry, warp-per-row
     * two-span streaming that mirrors q21_attn_cachehit verbatim so results match on every arch. ---- */
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int head = blockIdx.y;
    const long hbase = static_cast<long>(head) * kHeadDim;
    for (int i = warp_id; i < 64; i += 4) {
        const int row = blockIdx.x * 64 + i;
        if (row >= Nt) continue;
        float qv[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) qv[u] = bf2f(Q[static_cast<long>(row) * (kHeads * kHeadDim) + hbase + lane * 4 + u]);
        float m = -1e30f, lsum = 0.0f;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int pass = 0; pass < 2; ++pass) {
            const int jend = (pass == 0) ? prefix_len : Nt;
            const __nv_bfloat16* Kp = (pass == 0) ? Kc : Kt;
            const __nv_bfloat16* Vp = (pass == 0) ? Vc : Vt;
            for (int jl = 0; jl < jend; ++jl) {
                float kv[4];
                #pragma unroll
                for (int u = 0; u < 4; ++u) kv[u] = bf2f(Kp[static_cast<long>(jl) * (kHeads * kHeadDim) + hbase + lane * 4 + u]);
                float dot = (qv[0]*kv[0] + qv[1]*kv[1] + qv[2]*kv[2] + qv[3]*kv[3]) * rsqrtf((float)kHeadDim);
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
                const float m_new = fmaxf(m, dot);
                const float scale_old = __expf(m - m_new);
                const float p = __expf(dot - m_new);
                lsum = lsum * scale_old + p;
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    float vv = bf2f(Vp[static_cast<long>(jl) * (kHeads * kHeadDim) + hbase + lane * 4 + u]);
                    acc[u] = acc[u] * scale_old + p * vv;
                }
                m = m_new;
            }
        }
        const float inv = 1.0f / lsum;
        #pragma unroll
        for (int u = 0; u < 4; ++u)
            O[static_cast<long>(row) * (kHeads * kHeadDim) + hbase + lane * 4 + u] = f2bf(acc[u] * inv);
    }
#endif
}

/* x += tanh(gate[rowgrp]) * out ; row group by prefix split, gate field offset in modulation row. */
static __global__ void q21_residual_gate(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ out,
                                         const __nv_bfloat16* __restrict__ mod, int prefix_thresh, int row_base,
                                         int field_off, int M, int D) {
    long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<long>(M) * D) return;
    const int row = static_cast<int>(i / D);
    const int col = static_cast<int>(i - static_cast<long>(row) * D);
    const int grp = ((row + row_base) < prefix_thresh) ? 1 : 0;
    const float g = tanhf(bf2f(mod[static_cast<long>(grp) * kModRowStride + field_off + col]));
    x[i] = f2bf(bf2f(x[i]) + g * bf2f(out[i]));
}

/* In-place SiLU over n elements. */
static __global__ void q21_silu(__nv_bfloat16* __restrict__ x, long n) {
    long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = bf2f(x[i]);
    x[i] = f2bf(v / (1.0f + __expf(-v)));
}

/* GELU-tanh in place over n elements. */
static __global__ void q21_gelu_tanh(__nv_bfloat16* __restrict__ x, long n) {
    long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = bf2f(x[i]);
    const float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
    x[i] = f2bf(0.5f * v * (1.0f + tanhf(inner)));
}

/* [M_t][64] BF16 velocity -> F32 CHW [64][h*w] output. */
static __global__ void q21_transpose_chw(const __nv_bfloat16* __restrict__ proj, float* __restrict__ out, int M_t, int hw) {
    long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<long>(M_t) * 64) return;
    const int r = static_cast<int>(i / 64);
    const int c = static_cast<int>(i - static_cast<long>(r) * 64);
    out[static_cast<long>(c) * hw + r] = bf2f(proj[i]);
}

/* Fused [q | k | v] -> interleaved-per-token [N][3*4096] buffer consumed by the exported
 * fdit_sage_attn_qkv_bf16 kernel (SageAttention-2 INT8-smoothed path, blocks 1..31 on Turbo). */
static __global__ void q21_concat_qkv(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
                                      const __nv_bfloat16* __restrict__ v, __nv_bfloat16* __restrict__ qkv, long total) {
    long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const long n = i / (3L * kDim);
    const int r = static_cast<int>(i - n * (3L * kDim));
    const int j = r / kDim;
    const int c = r - j * kDim;
    const __nv_bfloat16* src = (j == 0) ? q : ((j == 1) ? k : v);
    qkv[i] = src[n * static_cast<long>(kDim) + c];
}

/* ==================== FD-W32e Speed-of-Light fused uint4 elementwise/norm/RoPE kernels ====================
 * All __global__ kernels below are file-scope `static` OUTSIDE any anonymous namespace so nm -g
 * keeps the exact 6/6 fdit_qwen21_dit_* exports. Shared uint4 (8x BF16) bit-cast helpers unpack
 * lanes via bitshifts + register-local arrays (never pointer arithmetic on struct members), and
 * q21_block_sum2_256 reduces an (s1, s2) pair across a 256-thread block in ONE barrier. */

/* Bit-cast one BF16 halfword (low 16 bits of a uint32) to F32. */
static __device__ __forceinline__ float q21_u16_to_f(uint32_t h) {
    return __uint_as_float((h & 0xFFFFu) << 16);
}

/* Round-to-nearest-even f32 -> bf16 halfword bits (low 16 bits). */
static __device__ __forceinline__ uint32_t q21_f_to_u16(float f) {
    return static_cast<uint32_t>(__bfloat16_as_ushort(f2bf(f)));
}

/* Unpack a uint4 (8 packed BF16) into 8 F32 registers via bitshifts only. */
static __device__ __forceinline__ void q21_u4_to_f8(const uint4& v, float* __restrict__ out8) {
    const uint32_t w[4] = { v.x, v.y, v.z, v.w };
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        out8[2 * i]     = q21_u16_to_f(w[i]);
        out8[2 * i + 1] = q21_u16_to_f(w[i] >> 16);
    }
}

/* Pack 8 F32 registers into one uint4 of round-to-nearest-even BF16 halfwords. */
static __device__ __forceinline__ uint4 q21_f8_to_u4(const float* __restrict__ in8) {
    uint32_t w[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t lo = q21_f_to_u16(in8[2 * i]);
        const uint32_t hi = q21_f_to_u16(in8[2 * i + 1]);
        w[i] = lo | (hi << 16);
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}

/* Unpack a uint2 (4 packed BF16) into 4 F32 registers via bitshifts only. */
static __device__ __forceinline__ void q21_u2_to_f4(const uint2& v, float* __restrict__ out4) {
    const uint32_t w[2] = { v.x, v.y };
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        out4[2 * i]     = q21_u16_to_f(w[i]);
        out4[2 * i + 1] = q21_u16_to_f(w[i] >> 16);
    }
}

/* Pack 4 F32 registers into one uint2 of round-to-nearest-even BF16 halfwords. */
static __device__ __forceinline__ uint2 q21_f4_to_u2(float f0, float f1, float f2, float f3) {
    const uint32_t lo0 = q21_f_to_u16(f0), hi0 = q21_f_to_u16(f1);
    const uint32_t lo1 = q21_f_to_u16(f2), hi1 = q21_f_to_u16(f3);
    return make_uint2(lo0 | (hi0 << 16), lo1 | (hi1 << 16));
}

/* Reduce (s1, s2) across a blockDim.x == 256 block in ONE barrier: warp butterfly first, lane-0
 * writes the 8 partial pairs to SMEM, single __syncthreads, then every thread sums the 8 pairs
 * locally from registers. */
static __device__ __forceinline__ void q21_block_sum2_256(float& s1, float& s2) {
    __shared__ float redS[8], redQ[8];
    const int tid = threadIdx.x;
    for (int off = 16; off > 0; off >>= 1) {
        s1 += __shfl_xor_sync(0xffffffffu, s1, off);
        s2 += __shfl_xor_sync(0xffffffffu, s2, off);
    }
    if ((tid & 31) == 0) { redS[tid >> 5] = s1; redQ[tid >> 5] = s2; }
    __syncthreads();
    float a = 0.0f, b = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) { a += redS[w]; b += redQ[w]; }
    s1 = a; s2 = b;
}

/* FD-W32e (a): 1-pass register-cached uint4 ZeroCenteredRMSNorm. D=4096 -> D8=512 uint4 rows,
 * blockDim.x=256 with TWO uint4 per thread held in registers => exactly ONE DRAM read of x;
 * output multiplies by inv * (w + 1.0f) exactly like legacy q21_zcrmsnorm. */
static __global__ void q21_zcrmsnorm_u4_sol_kernel(const __nv_bfloat16* __restrict__ x,
                                                   const __nv_bfloat16* __restrict__ w,
                                                   __nv_bfloat16* __restrict__ y, int D) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;                       /* blockDim.x == 256 */
    const int D8 = D >> 3;                             /* 512 for D = 4096 */
    const uint4* xr = reinterpret_cast<const uint4*>(x + static_cast<long>(row) * D);
    const uint4* wr = reinterpret_cast<const uint4*>(w);
    uint4* yr = reinterpret_cast<uint4*>(y + static_cast<long>(row) * D);
    uint4 xv[2];
    float xf[2][8];
    float acc = 0.0f;
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int i = tid + u * 256;
        if (i < D8) {
            xv[u] = xr[i];
            q21_u4_to_f8(xv[u], xf[u]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc = fmaf(xf[u][j], xf[u][j], acc);
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) xf[u][j] = 0.0f;
        }
    }
    float s1 = 0.0f;
    q21_block_sum2_256(s1, acc);                       /* s1 unused: sum-of-squares only */
    const float inv = rsqrtf(acc / static_cast<float>(D) + kEps);
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int i = tid + u * 256;
        if (i < D8) {
            float wf[8], of[8];
            q21_u4_to_f8(wr[i], wf);
            #pragma unroll
            for (int j = 0; j < 8; ++j) of[j] = xf[u][j] * inv * (wf[j] + 1.0f);
            yr[i] = q21_f8_to_u4(of);
        }
    }
}

/* FD-W32e (b): 1-pass register-cached uint4 non-affine LayerNorm *(1+scale). Same geometry as
 * (a): D8=512, blockDim.x=256, two uint4 per thread in registers, ONE barrier (s1, s2) reduction.
 * var = fmaxf(totalQ/D - mean*mean, 0), inv = rsqrtf(var + kEps); handles both the shared-scale
 * output head and the grp = ((row + row_base) < prefix_thresh) ? 1 : 0 modulation-row split. */
static __global__ void q21_ln_mod_u4_sol_kernel(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ y,
                                                const __nv_bfloat16* __restrict__ scale_base, int prefix_thresh,
                                                int row_base, int field_off,
                                                int shared_scale, const __nv_bfloat16* __restrict__ single_scale, int D) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;                       /* blockDim.x == 256 */
    const int D8 = D >> 3;
    const uint4* xr = reinterpret_cast<const uint4*>(x + static_cast<long>(row) * D);
    uint4* yr = reinterpret_cast<uint4*>(y + static_cast<long>(row) * D);
    uint4 xv[2];
    float xf[2][8];
    float s1 = 0.0f, s2 = 0.0f;
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int i = tid + u * 256;
        if (i < D8) {
            xv[u] = xr[i];
            q21_u4_to_f8(xv[u], xf[u]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) { s1 += xf[u][j]; s2 = fmaf(xf[u][j], xf[u][j], s2); }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) xf[u][j] = 0.0f;
        }
    }
    q21_block_sum2_256(s1, s2);
    const float mean = s1 / static_cast<float>(D);
    float var = s2 / static_cast<float>(D) - mean * mean;
    var = fmaxf(var, 0.0f);
    const float inv = rsqrtf(var + kEps);
    const int grp = shared_scale ? 0 : (((row + row_base) < prefix_thresh) ? 1 : 0);
    const uint4* sr = shared_scale
        ? reinterpret_cast<const uint4*>(single_scale)
        : reinterpret_cast<const uint4*>(scale_base + static_cast<long>(grp) * kModRowStride + field_off);
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int i = tid + u * 256;
        if (i < D8) {
            float sv[8], of[8];
            q21_u4_to_f8(sr[i], sv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) of[j] = (xf[u][j] - mean) * inv * (1.0f + sv[j]);
            yr[i] = q21_f8_to_u4(of);
        }
    }
}

/* FD-W32e (c): FUSED residual gate + LayerNorm. xw[row] += tanh(gate) * out[row] AND the 1-pass
 * register-cached uint4 LayerNorm *(1+scale) writing BOTH the updated xw[row] AND d_ln[row] in a
 * single kernel (replaces legacy q21_residual_gate + q21_ln_mod pairs). CRITICAL: the new xw value
 * is rounded to BF16 (f2bf -> bf2f) BEFORE accumulating s1/s2 and normalizing so the intermediate
 * BF16 rounding matches the legacy two-kernel sequence bit-for-bit. */
static __global__ void q21_residual_gate_ln_mod_u4_sol_kernel(__nv_bfloat16* __restrict__ xw,
                                                              const __nv_bfloat16* __restrict__ out,
                                                              const __nv_bfloat16* __restrict__ mod,
                                                              __nv_bfloat16* __restrict__ ln_out,
                                                              int prefix_thresh, int row_base, int field_off, int D) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;                       /* blockDim.x == 256 */
    const int D8 = D >> 3;
    const int grp = ((row + row_base) < prefix_thresh) ? 1 : 0;
    uint4* xwr = reinterpret_cast<uint4*>(xw + static_cast<long>(row) * D);
    const uint4* outr = reinterpret_cast<const uint4*>(out + static_cast<long>(row) * D);
    const uint4* modr = reinterpret_cast<const uint4*>(mod + static_cast<long>(grp) * kModRowStride + field_off);
    uint4* lnr = reinterpret_cast<uint4*>(ln_out + static_cast<long>(row) * D);
    float rn[2][8];                                    /* BF16-rounded residual-stream values */
    float s1 = 0.0f, s2 = 0.0f;
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int i = tid + u * 256;
        if (i < D8) {
            float xv[8], ov[8], gv[8];
            q21_u4_to_f8(xwr[i], xv);
            q21_u4_to_f8(outr[i], ov);
            q21_u4_to_f8(modr[i], gv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float xn = xv[j] + tanhf(gv[j]) * ov[j];
                rn[u][j] = bf2f(f2bf(xn));               /* match legacy intermediate BF16 rounding */
                s1 += rn[u][j];
                s2 = fmaf(rn[u][j], rn[u][j], s2);
            }
            xwr[i] = q21_f8_to_u4(rn[u]);                /* stored bits == f2bf(xn) exactly */
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) rn[u][j] = 0.0f;
        }
    }
    q21_block_sum2_256(s1, s2);
    const float mean = s1 / static_cast<float>(D);
    float var = s2 / static_cast<float>(D) - mean * mean;
    var = fmaxf(var, 0.0f);
    const float inv = rsqrtf(var + kEps);
    const uint4* scaler = reinterpret_cast<const uint4*>(mod + static_cast<long>(grp) * kModRowStride + field_off + kDim);
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int i = tid + u * 256;
        if (i < D8) {
            float sv[8], of[8];
            q21_u4_to_f8(scaler[i], sv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) of[j] = (rn[u][j] - mean) * inv * (1.0f + sv[j]);
            lnr[i] = q21_f8_to_u4(of);
        }
    }
}

/* FD-W32e (d): FUSED warp-per-head in-register uint2 QK-RMSNorm(128, kEps) + 3D RoPE.
 * grid = dim3(M, (kHeads + 3) / 4), blockDim = 128 -> 4 warps = 4 heads per CTA, ZERO SMEM and
 * ZERO __syncthreads(). Lane l owns 4 contiguous dims col = l*4 (two adjacent RoPE pairs
 * pA = 2l, pB = 2l+1) and loads the cos/sin float2 ONCE, reusing it for both Q and K. Each lane
 * rounds its normalized values to BF16 before rotating so the intermediate rounding matches the
 * legacy q21_rmsnorm_heads + q21_rope_apply sequence bit-for-bit. */
static __global__ void q21_qknorm_rope_warp_sol_kernel(__nv_bfloat16* __restrict__ q,
                                                       __nv_bfloat16* __restrict__ k,
                                                       const __nv_bfloat16* __restrict__ wq,
                                                       const __nv_bfloat16* __restrict__ wk,
                                                       const float* __restrict__ cosp,
                                                       const float* __restrict__ sinp, int M) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int warp = threadIdx.x >> 5;                 /* 0..3: one warp per head */
    const int head = static_cast<int>(blockIdx.y) * 4 + warp;
    if (head >= kHeads) return;
    const int lane = threadIdx.x & 31;
    const int col = lane * 4;
    const long tbase_off = static_cast<long>(tok) * (kHeads * kHeadDim) + head * kHeadDim + col;
    const long rope_base = static_cast<long>(tok) * kRopePairs + lane * 2;   /* pairs pA = 2l, pB = 2l+1 */
    const float2 c2c = __ldg(reinterpret_cast<const float2*>(cosp + rope_base));
    const float2 c2s = __ldg(reinterpret_cast<const float2*>(sinp + rope_base));
    const uint2* qw = reinterpret_cast<const uint2*>(wq + col);
    const uint2* kw = reinterpret_cast<const uint2*>(wk + col);
    uint2* qp = reinterpret_cast<uint2*>(q + tbase_off);
    uint2* kp = reinterpret_cast<uint2*>(k + tbase_off);
    /* ---- Q: load uint2, warp-butterfly sum_sq, scale by inv * wq, round to BF16, rotate ---- */
    {
        const uint2 v = qp[0];
        float r[4];
        q21_u2_to_f4(v, r);
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc = fmaf(r[j], r[j], acc);
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        const float inv = rsqrtf(acc / static_cast<float>(kHeadDim) + kEps);
        float wf[4];
        q21_u2_to_f4(qw[0], wf);
        #pragma unroll
        for (int j = 0; j < 4; ++j) r[j] = bf2f(f2bf(r[j] * inv * wf[j]));
        const float a0 = r[0] * c2c.x - r[1] * c2s.x;
        const float a1 = r[0] * c2s.x + r[1] * c2c.x;
        const float b0 = r[2] * c2c.y - r[3] * c2s.y;
        const float b1 = r[2] * c2s.y + r[3] * c2c.y;
        qp[0] = q21_f4_to_u2(a0, a1, b0, b1);
    }
    /* ---- K: identical pipeline with the K weight row ---- */
    {
        const uint2 v = kp[0];
        float r[4];
        q21_u2_to_f4(v, r);
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc = fmaf(r[j], r[j], acc);
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        const float inv = rsqrtf(acc / static_cast<float>(kHeadDim) + kEps);
        float wf[4];
        q21_u2_to_f4(kw[0], wf);
        #pragma unroll
        for (int j = 0; j < 4; ++j) r[j] = bf2f(f2bf(r[j] * inv * wf[j]));
        const float a0 = r[0] * c2c.x - r[1] * c2s.x;
        const float a1 = r[0] * c2s.x + r[1] * c2c.x;
        const float b0 = r[2] * c2c.y - r[3] * c2s.y;
        const float b1 = r[2] * c2s.y + r[3] * c2c.y;
        kp[0] = q21_f4_to_u2(a0, a1, b0, b1);
    }
}

/* FD-W32e (e): 2D-grid uint4 residual gate x[row] += tanh(gate) * out[row].
 * dim3((D8+255)/256, M) x blockDim=256 => row comes from blockIdx.y: ZERO 64-bit / D division. */
static __global__ void q21_residual_gate_u4_sol_kernel(__nv_bfloat16* __restrict__ x,
                                                       const __nv_bfloat16* __restrict__ out,
                                                       const __nv_bfloat16* __restrict__ mod,
                                                       int prefix_thresh, int row_base, int field_off,
                                                       int M, int D) {
    const int row = static_cast<int>(blockIdx.y);
    if (row >= M) return;
    const int D8 = D >> 3;
    const int ci = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;   /* uint4 column */
    if (ci >= D8) return;
    const int grp = ((row + row_base) < prefix_thresh) ? 1 : 0;
    uint4* xr = reinterpret_cast<uint4*>(x + static_cast<long>(row) * D + ci * 8);
    const uint4* outr = reinterpret_cast<const uint4*>(out + static_cast<long>(row) * D + ci * 8);
    const uint4* modr = reinterpret_cast<const uint4*>(mod + static_cast<long>(grp) * kModRowStride + field_off + ci * 8);
    float xv[8], ov[8], gv[8];
    q21_u4_to_f8(xr[0], xv);
    q21_u4_to_f8(outr[0], ov);
    q21_u4_to_f8(modr[0], gv);
    float of[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) of[j] = xv[j] + tanhf(gv[j]) * ov[j];
    xr[0] = q21_f8_to_u4(of);
}

/* FD-W32e (f): 2D-grid uint4 [q | k | v] -> interleaved-per-token [N][3*4096] concat.
 * dim3((D8+255)/256, M) x blockDim=256 => ZERO 64-bit division; element offsets are added BEFORE
 * the uint4 cast (never ptr + elem_off on the cast pointer). */
static __global__ void q21_concat_qkv_u4_sol_kernel(const __nv_bfloat16* __restrict__ q,
                                                    const __nv_bfloat16* __restrict__ k,
                                                    const __nv_bfloat16* __restrict__ v,
                                                    __nv_bfloat16* __restrict__ qkv, int M, int D) {
    const int row = static_cast<int>(blockIdx.y);
    if (row >= M) return;
    const int D8 = D >> 3;
    const int ci = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;   /* uint4 column */
    if (ci >= D8) return;
    const __nv_bfloat16* srcs[3] = { q, k, v };
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const uint4 g = reinterpret_cast<const uint4*>(srcs[j] + static_cast<long>(row) * D)[ci];
        reinterpret_cast<uint4*>(qkv + static_cast<long>(row) * (3L * D) + j * D)[ci] = g;
    }
}

/* FD-W32e (g): uint4-vectorized in-place GELU-tanh over n elements (requires n % 8 == 0).
 * One uint4 (8 BF16) per thread; identical tanh polynomial to legacy q21_gelu_tanh. */
static __global__ void q21_gelu_tanh_u4_sol_kernel(__nv_bfloat16* __restrict__ x, long n) {
    const long n8 = n >> 3;
    const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;   /* uint4 index */
    if (i >= n8) return;
    uint4* xr = reinterpret_cast<uint4*>(x);
    float v[8];
    q21_u4_to_f8(xr[i], v);
    float o[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float inner = 0.7978845608028654f * (v[j] + 0.044715f * v[j] * v[j] * v[j]);
        o[j] = 0.5f * v[j] * (1.0f + tanhf(inner));
    }
    xr[i] = q21_f8_to_u4(o);
}

/* ------------------- FD-Q21-W5c hook scratch kernels (static linkage, OUTSIDE any anonymous namespace) ------------------- */

/* BF16 [n] -> F32 [n] (residual-stream snapshot for the hook contract). */
static __global__ void q21_w5c_cast_bf16_f32(const __nv_bfloat16* __restrict__ x, float* __restrict__ y, long n) {
    long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = bf2f(x[i]);
}

/* Expand the dual-row BF16 modulation z->d_mod ([2][4*4096]) into per-token F32 rows [total][6*4096]:
 * [shift_msa=0 | scale_msa=row[0..4095] | gate_msa=row[4096..8191] | shift_mlp=0 |
 *  scale_mlp=row[8192..12287] | gate_mlp=row[12288..16383]] where row = group 1 (tok < prefix_thresh)
 * else group 0. Field offsets verified against q21_ln_mod (field_off 0 / 2*kDim) and q21_residual_gate
 * (field_off kDim / 3*kDim). This engine's LayerNorm carries no affine shift => shift fields are exact 0. */
static __global__ void q21_w5c_expand_mod_rows(const __nv_bfloat16* __restrict__ mod, float* __restrict__ out_rows,
                                               int prefix_thresh, long total_len) {
    const long tok = blockIdx.x;                  /* one block per token row; blockDim.x == 256 */
    if (tok >= total_len) return;
    const int grp = (static_cast<int>(tok) < prefix_thresh) ? 1 : 0;
    const __nv_bfloat16* row = mod + static_cast<long>(grp) * kModRowStride;
    float* orow = out_rows + tok * (6L * kDim);
    for (int c = threadIdx.x; c < kDim; c += blockDim.x) {
        orow[c]            = 0.0f;                    /* shift_msa */
        orow[kDim + c]     = bf2f(row[c]);            /* scale_msa */
        orow[2 * kDim + c] = bf2f(row[kDim + c]);     /* gate_msa  */
        orow[3 * kDim + c] = 0.0f;                    /* shift_mlp */
        orow[4 * kDim + c] = bf2f(row[2 * kDim + c]); /* scale_mlp */
        orow[5 * kDim + c] = bf2f(row[3 * kDim + c]); /* gate_mlp  */
    }
}

/* Pack the per-token RoPE tables into the FunControlNet pe_rope contract [total][128]:
 * cos(theta_j) at [tok][0..63], sin(theta_j) at [tok][64..127] (fdit_qwen21_fun_ctrl.h). */
static __global__ void q21_w5c_pack_pe_rope(const float* __restrict__ cosp, const float* __restrict__ sinp,
                                            float* __restrict__ out, long total_len) {
    const long stride = static_cast<long>(gridDim.x) * blockDim.x;
    const long roww = 2L * kRopePairs;               /* 128 floats per token */
    const long n = total_len * roww;
    for (long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const long tok = i / roww;
        const int j = static_cast<int>(i - tok * roww);
        out[i] = (j < kRopePairs) ? cosp[tok * kRopePairs + j]
                                  : sinp[tok * kRopePairs + (j - kRopePairs)];
    }
}

namespace {

/* ----------------------------- engine internals ----------------------------- */

struct LinI8 {                 /* INT8-ConvRot linear: I8 [N,K] row-major + F32 scale [N]. */
    int8_t* dev_w = nullptr;
    float* dev_s = nullptr;
    int N = 0, K = 0;
};

struct LinBF {                 /* Resident BF16 linear: [N,K] row-major. */
    __nv_bfloat16* dev_w = nullptr;
    int N = 0, K = 0;
};

struct SegInfo {               /* one sequence segment for RoPE bookkeeping */
    int kind;                  /* 0=text, 1=image/ref latent chunk */
    long start;                /* first token index in the assembled sequence */
    long len;                  /* token count */
    int h, w;                  /* chunk latent dims (kind==1) */
    long src_off;              /* text segments: offset into the txt_len context stream */
    int ref_idx;               /* >=0: index into caller refs array; -1 otherwise */
};

} /* namespace */

/* Opaque handle body — MUST live at global scope to match the header's
 * `typedef struct FditQwen21Dit FditQwen21Dit;` forward declaration. */
struct FditQwen21Dit {
    FditQwen21DitConfig cfg;
    int is_turbo = 0;          /* comfy_attention.config keys present */
    int sage_active = 0;       /* turbo && cfg.use_sage_attn_blks_1_31 */

    cublasLtHandle_t lt = nullptr;
    void* lt_ws = nullptr;

    /* top-level BF16 weights */
    LinBF img_in, txt_in_layer, txt_out_layer, txt_norm_w_holder_unused;
    __nv_bfloat16* txt_norm_w = nullptr;              /* [4096] ZeroCenteredRMSNorm weight */
    LinBF temb_l1, temb_l2, mod_lin, norm_out_lin, proj_out;

    /* per-block INT8 linears (order: q,k,v,out,gate_up,mlp_out) */
    LinI8 blk[kLayers][6];
    __nv_bfloat16* norm_q[kLayers];                   /* [128] each, standard RMSNorm (NO +1) */
    __nv_bfloat16* norm_k[kLayers];

    /* persistent scratch (grown on demand; monotonic -> stable cudaMemGetInfo deltas) */
    long cap_tok = 0;
    __nv_bfloat16 *d_x = nullptr, *d_x_tmp = nullptr, *d_q = nullptr, *d_k = nullptr,
                 *d_v = nullptr, *d_attn = nullptr, *d_gu = nullptr, *d_act = nullptr,
                 *d_ctx = nullptr, *d_ln = nullptr, *d_mod = nullptr, *d_temb_silu = nullptr,
                 *d_proj_t = nullptr, *d_nrm_out_scale = nullptr,
                 *d_sinus = nullptr,   /* [2][256] dual-row sinusoidal embedding */
                 *d_temb_mid = nullptr;/* [4][4096] timestep-MLP scratch          */
    int8_t* d_qx = nullptr;
    float *d_sx = nullptr, *d_rope_cos = nullptr, *d_rope_sin = nullptr;
    int32_t* d_gemm_scratch = nullptr;

    /* 2-slot Hybrid VRAM + Pinned-Host LRU Prefix-KV Cache (supports True-CFG cond+ref & uncond+ref with 0 thrash!) */
    static constexpr int kCacheSlots = 2;
    int cache_valid[kCacheSlots] = {0, 0};
    long cache_prefix_len[kCacheSlots] = {0, 0};
    unsigned long long cache_sig[kCacheSlots] = {0, 0};
    unsigned long long cache_age[kCacheSlots] = {0, 0};
    unsigned long long cache_tick = 0;
    long cache_cap[kCacheSlots] = {0, 0};
    int cache_vram_layers[kCacheSlots] = {0, 0};
    __nv_bfloat16* d_kcache_blk[kCacheSlots][kLayers] = {};
    __nv_bfloat16* d_vcache_blk[kCacheSlots][kLayers] = {};
    __nv_bfloat16* h_kcache_blk[kCacheSlots][kLayers] = {};
    __nv_bfloat16* h_vcache_blk[kCacheSlots][kLayers] = {};
    __nv_bfloat16* d_kc_stage[2] = {nullptr, nullptr};
    __nv_bfloat16* d_vc_stage[2] = {nullptr, nullptr};
    long stage_cap = 0;
    cudaStream_t prefetch_stream = nullptr;
    cudaEvent_t pf_ready[2] = {nullptr, nullptr};
    cudaEvent_t main_done[2] = {nullptr, nullptr};

    /* sequence-segment descriptors for attention masking (fixed cap: 512 segments) */
    int *d_seg_start = nullptr, *d_seg_end = nullptr, *d_seg_kind = nullptr;   /* [512] each */
    int *d_seg_of_tok = nullptr;                 /* [cap_tok] token -> owning segment id */
    __nv_bfloat16* d_qkv = nullptr;              /* [cap][3*4096] fused QKV for SageAttention */
    void* d_sage_ws = nullptr;                   /* fdit_sage_attn workspace (lazy) */
    size_t sage_ws_bytes = 0;

    /* FD-Q21-W5c hook scratch (lazily allocated on the first hooked step; freed in free_engine) */
    float *d_hook_x_pristine = nullptr, *d_hook_x_inout = nullptr, *d_hook_mod_rows = nullptr,
          *d_hook_pe_rope = nullptr;
    long hook_cap_tok = 0;                        /* monotonic token capacity of the four buffers above */
    unsigned long long* d_hash_out = nullptr;     /* 8-byte device slot for q21_dev_hash64_kernel */
    unsigned long long cached_rope_geom_sig[kCacheSlots] = {0, 0};
    unsigned long long cached_rope_age[kCacheSlots] = {0, 0};
    std::vector<float> cached_rope_cos[kCacheSlots];
    std::vector<float> cached_rope_sin[kCacheSlots];
    unsigned long long uploaded_rope_geom_sig = 0;
};

namespace {

static void free_engine(FditQwen21Dit* z) {
    if (!z) return;
    if (z->lt) { cublasLtDestroy(z->lt); z->lt = nullptr; }
    cudaFree(z->lt_ws); z->lt_ws = nullptr;
    auto fb = [&z](__nv_bfloat16*& p) { cudaFree(p); p = nullptr; };
    fb(z->img_in.dev_w); fb(z->txt_in_layer.dev_w); fb(z->txt_out_layer.dev_w);
    fb(z->txt_norm_w); fb(z->temb_l1.dev_w); fb(z->temb_l2.dev_w); fb(z->mod_lin.dev_w);
    fb(z->norm_out_lin.dev_w); fb(z->proj_out.dev_w);
    for (int b = 0; b < kLayers; ++b) {
        for (int t = 0; t < 6; ++t) {
            cudaFree(z->blk[b][t].dev_w); z->blk[b][t].dev_w = nullptr;
            cudaFree(z->blk[b][t].dev_s); z->blk[b][t].dev_s = nullptr;
        }
        cudaFree(z->norm_q[b]); z->norm_q[b] = nullptr;
        cudaFree(z->norm_k[b]); z->norm_k[b] = nullptr;
    }
    fb(z->d_x); fb(z->d_x_tmp); fb(z->d_q); fb(z->d_k); fb(z->d_v); fb(z->d_attn);
    fb(z->d_gu); fb(z->d_act); fb(z->d_ctx); fb(z->d_ln); fb(z->d_mod); fb(z->d_temb_silu);
    /* NOTE: d_nrm_out_scale aliases d_temb_silu + kDim (one allocation) — free the base only. */
    fb(z->d_proj_t); fb(z->d_sinus); fb(z->d_temb_mid); fb(z->d_qkv);
    cudaFree(z->d_seg_start); z->d_seg_start = nullptr;
    cudaFree(z->d_seg_end);   z->d_seg_end = nullptr;
    cudaFree(z->d_seg_kind);  z->d_seg_kind = nullptr;
    cudaFree(z->d_seg_of_tok); z->d_seg_of_tok = nullptr;
    cudaFree(z->d_sage_ws); z->d_sage_ws = nullptr; z->sage_ws_bytes = 0;
    cudaFree(z->d_qx); z->d_qx = nullptr;
    cudaFree(z->d_sx); z->d_sx = nullptr;
    cudaFree(z->d_rope_cos); z->d_rope_cos = nullptr;
    cudaFree(z->d_rope_sin); z->d_rope_sin = nullptr;
    cudaFree(z->d_gemm_scratch); z->d_gemm_scratch = nullptr;
    if (z->prefetch_stream) {
        cudaStreamSynchronize(z->prefetch_stream);
        cudaStreamDestroy(z->prefetch_stream);
        z->prefetch_stream = nullptr;
    }
    for (int i = 0; i < 2; ++i) {
        if (z->pf_ready[i])  { cudaEventDestroy(z->pf_ready[i]);  z->pf_ready[i] = nullptr; }
        if (z->main_done[i]) { cudaEventDestroy(z->main_done[i]); z->main_done[i] = nullptr; }
        cudaFree(z->d_kc_stage[i]); z->d_kc_stage[i] = nullptr;
        cudaFree(z->d_vc_stage[i]); z->d_vc_stage[i] = nullptr;
    }
    for (int sl = 0; sl < FditQwen21Dit::kCacheSlots; ++sl) {
        for (int b = 0; b < kLayers; ++b) {
            if (z->d_kcache_blk[sl][b]) { cudaFree(z->d_kcache_blk[sl][b]); z->d_kcache_blk[sl][b] = nullptr; }
            if (z->d_vcache_blk[sl][b]) { cudaFree(z->d_vcache_blk[sl][b]); z->d_vcache_blk[sl][b] = nullptr; }
            if (z->h_kcache_blk[sl][b]) { cudaFreeHost(z->h_kcache_blk[sl][b]); z->h_kcache_blk[sl][b] = nullptr; }
            if (z->h_vcache_blk[sl][b]) { cudaFreeHost(z->h_vcache_blk[sl][b]); z->h_vcache_blk[sl][b] = nullptr; }
        }
    }
    cudaFree(z->d_hook_x_pristine); z->d_hook_x_pristine = nullptr;
    cudaFree(z->d_hook_x_inout);    z->d_hook_x_inout = nullptr;
    cudaFree(z->d_hook_mod_rows);   z->d_hook_mod_rows = nullptr;
    cudaFree(z->d_hook_pe_rope);    z->d_hook_pe_rope = nullptr;
    cudaFree(z->d_hash_out);        z->d_hash_out = nullptr;
    z->hook_cap_tok = 0;
    delete z;
}

/* Grow persistent token-dim buffers to at least `need` tokens (monotonic; stable mem deltas). */
static cudaError_t ensure_cap(FditQwen21Dit* z, long need) {
    if (need <= z->cap_tok) return cudaSuccess;
    const long c = (z->cap_tok == 0) ? ((need < 1024) ? 1024 : need) : std::max(z->cap_tok * 2, need);
    const size_t B = sizeof(__nv_bfloat16);
    cudaError_t e;
    void* np = nullptr;
#define GROW_BF(field, per_row) \
    do { np = nullptr; e = cudaMalloc(&np, static_cast<size_t>(c) * (per_row) * B); \
         if (e != cudaSuccess) return e; cudaFree(z->field); z->field = static_cast<__nv_bfloat16*>(np); } while (0)
    GROW_BF(d_x, kDim);
    GROW_BF(d_x_tmp, kDim);
    GROW_BF(d_q, kDim);
    GROW_BF(d_k, kDim);
    GROW_BF(d_v, kDim);
    GROW_BF(d_attn, kDim);
    GROW_BF(d_ctx, kDim);
    GROW_BF(d_ln, kDim);
    GROW_BF(d_gu, kGU);
    GROW_BF(d_act, kMlpH);
    GROW_BF(d_proj_t, 64);
    if (z->sage_active) {
        GROW_BF(d_qkv, 3 * kDim);
    }
#undef GROW_BF
    /* fixed-size side buffers: allocate once on first growth */
    if (!z->d_mod) {
        np = nullptr; e = cudaMalloc(&np, static_cast<size_t>(2) * kModRowStride * B);
        if (e != cudaSuccess) return e;
        z->d_mod = static_cast<__nv_bfloat16*>(np);
    }
    if (!z->d_sinus) {
        np = nullptr; e = cudaMalloc(&np, static_cast<size_t>(2) * 256 * B);
        if (e != cudaSuccess) return e;
        z->d_sinus = static_cast<__nv_bfloat16*>(np);
    }
    if (!z->d_temb_mid) {
        np = nullptr; e = cudaMalloc(&np, static_cast<size_t>(4) * kDim * B);
        if (e != cudaSuccess) return e;
        z->d_temb_mid = static_cast<__nv_bfloat16*>(np);
    }
    if (!z->d_temb_silu || !z->d_nrm_out_scale) {
        np = nullptr; e = cudaMalloc(&np, static_cast<size_t>(2) * kDim * B);
        if (e != cudaSuccess) return e;
        z->d_temb_silu = static_cast<__nv_bfloat16*>(np);
        z->d_nrm_out_scale = z->d_temb_silu + kDim;
    }
    np = nullptr; e = cudaMalloc(&np, static_cast<size_t>(c) * kGU * sizeof(int8_t));
    if (e != cudaSuccess) return e;
    cudaFree(z->d_qx); z->d_qx = static_cast<int8_t*>(np);
    np = nullptr; e = cudaMalloc(&np, static_cast<size_t>(c) * sizeof(float));
    if (e != cudaSuccess) return e;
    cudaFree(z->d_sx); z->d_sx = static_cast<float*>(np);
    np = nullptr; e = cudaMalloc(&np, static_cast<size_t>(c) * kRopePairs * sizeof(float));
    if (e != cudaSuccess) return e;
    cudaFree(z->d_rope_cos); z->d_rope_cos = static_cast<float*>(np);
    np = nullptr; e = cudaMalloc(&np, static_cast<size_t>(c) * kRopePairs * sizeof(float));
    if (e != cudaSuccess) return e;
    cudaFree(z->d_rope_sin); z->d_rope_sin = static_cast<float*>(np);
    z->uploaded_rope_geom_sig = 0;
    if (!z->d_hash_out) {
        e = cudaMalloc(&z->d_hash_out, sizeof(unsigned long long));
        if (e != cudaSuccess) return e;
    }
    {   /* per-token segment-id map for attention masking */
        int* ip = nullptr;
        e = cudaMalloc(&ip, static_cast<size_t>(c) * sizeof(int));
        if (e != cudaSuccess) return e;
        cudaFree(z->d_seg_of_tok); z->d_seg_of_tok = ip;
    }
    z->cap_tok = c;
    return cudaSuccess;
}

/* Lazily (re)grow the W5c hook scratch buffers to hold `need` tokens (monotonic capacity; old
 * buffers are released only after the replacement allocation succeeds => no leak on OOM paths). */
static cudaError_t ensure_hook_scratch(FditQwen21Dit* z, long need) {
    if (need <= z->hook_cap_tok) return cudaSuccess;
    const long c = (z->hook_cap_tok == 0) ? need : std::max(z->hook_cap_tok * 2, need);
    cudaError_t e;
    void* np = nullptr;
#define GROW_HOOK_F(field, per_row) \
    do { np = nullptr; e = cudaMalloc(&np, static_cast<size_t>(c) * (per_row) * sizeof(float)); \
         if (e != cudaSuccess) return e; cudaFree(z->field); z->field = static_cast<float*>(np); } while (0)
    GROW_HOOK_F(d_hook_x_pristine, kDim);
    GROW_HOOK_F(d_hook_x_inout, kDim);
    GROW_HOOK_F(d_hook_mod_rows, 6 * kDim);
    GROW_HOOK_F(d_hook_pe_rope, 2 * kRopePairs);   /* 128 floats per token */
#undef GROW_HOOK_F
    z->hook_cap_tok = c;
    return cudaSuccess;
}

/* Free one cache slot's per-layer allocations cleanly before growing. */
static void release_cache_slot_storage(FditQwen21Dit* z, int sl) {
    for (int b = 0; b < kLayers; ++b) {
        if (z->d_kcache_blk[sl][b]) { cudaFree(z->d_kcache_blk[sl][b]); z->d_kcache_blk[sl][b] = nullptr; }
        if (z->d_vcache_blk[sl][b]) { cudaFree(z->d_vcache_blk[sl][b]); z->d_vcache_blk[sl][b] = nullptr; }
        if (z->h_kcache_blk[sl][b]) { cudaFreeHost(z->h_kcache_blk[sl][b]); z->h_kcache_blk[sl][b] = nullptr; }
        if (z->h_vcache_blk[sl][b]) { cudaFreeHost(z->h_vcache_blk[sl][b]); z->h_vcache_blk[sl][b] = nullptr; }
    }
    z->cache_cap[sl] = 0;
    z->cache_vram_layers[sl] = 0;
    z->cache_valid[sl] = 0;
}

/* Ensure double-buffered GPU prefetch staging + async stream/events exist when a cache slot spills to pinned RAM. */
static cudaError_t ensure_prefetch_stage(FditQwen21Dit* z, long need_prefix) {
    if (!z->prefetch_stream) {
        cudaError_t e = cudaStreamCreateWithFlags(&z->prefetch_stream, cudaStreamNonBlocking);
        if (e != cudaSuccess) return e;
    }
    for (int i = 0; i < 2; ++i) {
        if (!z->pf_ready[i]) {
            cudaError_t e = cudaEventCreateWithFlags(&z->pf_ready[i], cudaEventDisableTiming);
            if (e != cudaSuccess) return e;
        }
        if (!z->main_done[i]) {
            cudaError_t e = cudaEventCreateWithFlags(&z->main_done[i], cudaEventDisableTiming);
            if (e != cudaSuccess) return e;
        }
    }
    if (need_prefix <= z->stage_cap) return cudaSuccess;
    const long c = std::max(need_prefix, 64L);
    const size_t blk_bytes = static_cast<size_t>(c) * kDim * sizeof(__nv_bfloat16);
    for (int i = 0; i < 2; ++i) {
        void *nk = nullptr, *nv = nullptr;
        cudaError_t e = cudaMalloc(&nk, blk_bytes);
        if (e != cudaSuccess) return e;
        e = cudaMalloc(&nv, blk_bytes);
        if (e != cudaSuccess) { cudaFree(nk); return e; }
        cudaFree(z->d_kc_stage[i]); z->d_kc_stage[i] = static_cast<__nv_bfloat16*>(nk);
        cudaFree(z->d_vc_stage[i]); z->d_vc_stage[i] = static_cast<__nv_bfloat16*>(nv);
    }
    z->stage_cap = c;
    return cudaSuccess;
}

/* Grow prefix KV cache slot `sl` to at least `need_prefix` rows per layer.
 * Keeps as many layers in fast VRAM as fit inside free VRAM (with a 1.25 GiB safety headroom),
 * and spills remaining layers losslessly into pinned DDR5 RAM (cudaMallocHost) for async H2D overlap! */
static cudaError_t ensure_cache_slot(FditQwen21Dit* z, int sl, long need_prefix) {
    if (need_prefix <= z->cache_cap[sl]) {
        if (z->cache_vram_layers[sl] < kLayers) return ensure_prefetch_stage(z, z->cache_cap[sl]);
        return cudaSuccess;
    }
    release_cache_slot_storage(z, sl);
    const long c = std::max(need_prefix, 64L);
    const size_t blk_bytes = static_cast<size_t>(c) * kDim * sizeof(__nv_bfloat16);
    const size_t pair_bytes = 2u * blk_bytes;

    size_t free_b = 0, tot_b = 0;
    int vram_layers = kLayers;
    if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess) {
        const size_t reserve_b = (1280ull << 20); /* 1.25 GiB safety reserve for stage/VAE/driver */
        const size_t usable_b = (free_b > reserve_b) ? (free_b - reserve_b) : 0u;
        const size_t max_l = (pair_bytes > 0) ? (usable_b / pair_bytes) : static_cast<size_t>(kLayers);
        vram_layers = static_cast<int>(std::min<size_t>(static_cast<size_t>(kLayers), max_l));
    }
    if (vram_layers < kLayers) {
        /* Allocate the tiny 2-tile GPU prefetch ring FIRST so its VRAM is reserved cleanly. */
        cudaError_t se = ensure_prefetch_stage(z, c);
        if (se != cudaSuccess) return se;
        if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess) {
            const size_t reserve_b = (1024ull << 20);
            const size_t usable_b = (free_b > reserve_b) ? (free_b - reserve_b) : 0u;
            const size_t max_l = (pair_bytes > 0) ? (usable_b / pair_bytes) : static_cast<size_t>(kLayers);
            vram_layers = static_cast<int>(std::min<size_t>(static_cast<size_t>(kLayers), max_l));
        }
    }

    for (int b = 0; b < kLayers; ++b) {
        void *pk = nullptr, *pv = nullptr;
        if (b < vram_layers) {
            if (cudaMalloc(&pk, blk_bytes) == cudaSuccess && cudaMalloc(&pv, blk_bytes) == cudaSuccess) {
                z->d_kcache_blk[sl][b] = static_cast<__nv_bfloat16*>(pk);
                z->d_vcache_blk[sl][b] = static_cast<__nv_bfloat16*>(pv);
                continue;
            }
            if (pk) { cudaFree(pk); pk = nullptr; }
            if (pv) { cudaFree(pv); pv = nullptr; }
            (void)cudaGetLastError();
            /* Graceful spill fallback from block `b` onward if VRAM fragments. */
            vram_layers = b;
            cudaError_t se = ensure_prefetch_stage(z, c);
            if (se != cudaSuccess) { release_cache_slot_storage(z, sl); return se; }
        }
        cudaError_t e = cudaMallocHost(&pk, blk_bytes);
        if (e != cudaSuccess) { release_cache_slot_storage(z, sl); return e; }
        e = cudaMallocHost(&pv, blk_bytes);
        if (e != cudaSuccess) { cudaFreeHost(pk); release_cache_slot_storage(z, sl); return e; }
        z->h_kcache_blk[sl][b] = static_cast<__nv_bfloat16*>(pk);
        z->h_vcache_blk[sl][b] = static_cast<__nv_bfloat16*>(pv);
    }
    z->cache_vram_layers[sl] = vram_layers;
    z->cache_cap[sl] = c;
    return cudaSuccess;
}

/* ---- linear helpers (reuse ferrite-dit exported primitives) ---- */

static cudaError_t lin_i8(FditQwen21Dit* z, const LinI8& w, const __nv_bfloat16* x, __nv_bfloat16* out, long M, cudaStream_t s) {
    if (M <= 0) return cudaSuccess;
    if ((w.K % 256) != 0) return cudaErrorInvalidValue;   /* ConvRot requires K % 256 == 0 */
    cudaError_t e = fdit_convrot_quant_i8_bf16(x, z->d_qx, z->d_sx, static_cast<int32_t>(M), w.K, s);
    if (e != cudaSuccess) return e;
    const bool use_sol_chunk = !q21_ops_use_legacy() && ((w.N & 127) == 0) && ((w.K & 63) == 0);
    for (long m0 = 0; m0 < M; ) {
        const long rem = M - m0;
        const int32_t mc = (use_sol_chunk && rem >= 256L)
            ? q21_next_chunk_sol(rem)
            : static_cast<int32_t>(std::min<long>(kGemmChunkRows, rem));
        int32_t* scratch = (use_sol_chunk && mc >= 256) ? nullptr : z->d_gemm_scratch;
        e = fdit_int8_gemm_bf16(z->lt,
                                z->d_qx + static_cast<size_t>(m0) * w.K,
                                w.dev_w,
                                z->d_sx + m0,
                                w.dev_s,
                                nullptr,
                                out + static_cast<size_t>(m0) * w.N,
                                scratch,
                                z->lt_ws, kLtWsBytes,
                                mc, w.N, w.K, s);
        if (e != cudaSuccess) return e;
        m0 += mc;
    }
    return cudaSuccess;
}

/* Chunked IMMA GEMM over activations ALREADY quantized into d_qx/d_sx by a fused kernel. */
static cudaError_t lin_i8_prequant(FditQwen21Dit* z, const LinI8& w, __nv_bfloat16* out, long M, cudaStream_t s) {
    if (M <= 0) return cudaSuccess;
    const bool use_sol_chunk = !q21_ops_use_legacy() && ((w.N & 127) == 0) && ((w.K & 63) == 0);
    for (long m0 = 0; m0 < M; ) {
        const long rem = M - m0;
        const int32_t mc = (use_sol_chunk && rem >= 256L)
            ? q21_next_chunk_sol(rem)
            : static_cast<int32_t>(std::min<long>(kGemmChunkRows, rem));
        int32_t* scratch = (use_sol_chunk && mc >= 256) ? nullptr : z->d_gemm_scratch;
        cudaError_t e = fdit_int8_gemm_bf16(z->lt,
                                            z->d_qx + static_cast<size_t>(m0) * w.K,
                                            w.dev_w,
                                            z->d_sx + m0,
                                            w.dev_s,
                                            nullptr,
                                            out + static_cast<size_t>(m0) * w.N,
                                            scratch,
                                            z->lt_ws, kLtWsBytes,
                                            mc, w.N, w.K, s);
        if (e != cudaSuccess) return e;
        m0 += mc;
    }
    return cudaSuccess;
}

static cudaError_t lin_bf(FditQwen21Dit* z, const LinBF& w, const void* x, void* out, long M, cudaStream_t s) {
    if (M <= 0) return cudaSuccess;
    return fdit_bf16_gemm_bf16(z->lt, x, w.dev_w, out, z->lt_ws, kLtWsBytes,
                               static_cast<int32_t>(M), w.N, w.K, s);
}

/* ---- sequence layout & FP64 rope table build ---- */

struct Layout {
    std::vector<SegInfo> segs;
    long total_len = 0;
    long prefix_len = 0;
    int H = 0, W = 0;
    std::vector<float> rope_cos;   /* [total_len][64] FP64-precomputed cos table */
    std::vector<float> rope_sin;   /* [total_len][64] FP64-precomputed sin table */
    unsigned long long sig = 0;    /* layout signature for prefix-cache validity */
};

static bool build_layout(Layout& L, int txt_len, const FditQwen21RefLatent* refs, int num_refs,
                  int H, int W, std::vector<float>& rope_cos, std::vector<float>& rope_sin) {
    L.H = H; L.W = W;
    L.segs.clear();
    std::vector<int> order(static_cast<size_t>(num_refs));
    for (int i = 0; i < num_refs; ++i) order[static_cast<size_t>(i)] = i;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return refs[a].slot_idx < refs[b].slot_idx;
    });
    long cursor = 0;                       /* next sequence position for text/ref assembly */
    long tcur = 0;                         /* next unconsumed text token index */
    for (int oi = 0; oi < num_refs; ++oi) {
        const int ri = order[static_cast<size_t>(oi)];
        const FditQwen21RefLatent& r = refs[ri];
        /* slot_idx indexes the ORIGINAL text stream: compare/consume against tcur (text tokens
         * consumed so far), never against `cursor` which already includes spliced ref tokens —
         * otherwise a second ref's slot is misinterpreted and multi-ref layouts break. */
        int slot = r.slot_idx < 0 ? tcur : (r.slot_idx > txt_len ? txt_len : r.slot_idx);
        if (slot < tcur) slot = tcur;              /* monotone consumption across sorted refs */
        if (slot > tcur) {               /* text segment [tcur..slot) spliced before this ref */
            const long tl = slot - tcur;
            L.segs.push_back(SegInfo{0, cursor, tl, 0, 0, tcur, -1});
            tcur += tl;
            cursor += tl;
        }
        if (r.h_lat > 0 && r.w_lat > 0) {
            L.segs.push_back(SegInfo{1, cursor, static_cast<long>(r.h_lat) * r.w_lat,
                                     r.h_lat, r.w_lat, 0, ri});
            cursor += static_cast<long>(r.h_lat) * r.w_lat;   /* ref tokens occupy sequence space */
            /* NOTE: ref chunks are spliced INTO the text stream; subsequent text resumes after them. */
        }
    }
    if (tcur < txt_len) L.segs.push_back(SegInfo{0, cursor, txt_len - tcur, 0, 0, tcur, -1});
    L.segs.push_back(SegInfo{1, cursor, static_cast<long>(H) * W, H, W, 0, -1});
    /* compute starts & totals */
    long pos_total = 0;
    for (auto& s : L.segs) { s.start = pos_total; pos_total += s.len; }
    L.total_len = pos_total;
    L.prefix_len = L.total_len - static_cast<long>(H) * W;
    /* rope tables: FP64 omega precompute once + geometry cache */
    double omegas[kRopePairs];
    int pair_axis[kRopePairs];
    for (int p = 0; p < kRopePairs; ++p) {
        int local_pair, axis_dim;
        if (p < kAx0Pairs) { pair_axis[p] = 0; local_pair = p; axis_dim = 16; }
        else if (p < kAx0Pairs + kAx1Pairs) { pair_axis[p] = 1; local_pair = p - kAx0Pairs; axis_dim = 56; }
        else { pair_axis[p] = 2; local_pair = p - kAx0Pairs - kAx1Pairs; axis_dim = 56; }
        omegas[p] = pow(10000.0, -2.0 * static_cast<double>(local_pair) / static_cast<double>(axis_dim));
    }
    rope_cos.assign(static_cast<size_t>(L.total_len) * kRopePairs, 0.0f);
    rope_sin.assign(static_cast<size_t>(L.total_len) * kRopePairs, 0.0f);
    long pos = 0;
    for (const auto& s : L.segs) {
        for (long j = 0; j < s.len; ++j) {
            const long tok = s.start + j;
            double ids[3];
            if (s.kind == 0) {
                ids[0] = ids[1] = ids[2] = static_cast<double>(pos + j);
            } else {
                const int r = static_cast<int>(j);
                const int row = r / s.w, col = r - row * s.w;
                const float hh = static_cast<float>(row) - static_cast<float>(s.h - s.h / 2)
                                 + 0.5f * ((s.h & 1) - (L.H & 1));
                const float ww = static_cast<float>(col) - static_cast<float>(s.w - s.w / 2)
                                 + 0.5f * ((s.w & 1) - (L.W & 1));
                ids[0] = static_cast<double>(pos);
                ids[1] = static_cast<double>(hh);
                ids[2] = static_cast<double>(ww);
            }
            for (int p = 0; p < kRopePairs; ++p) {
                const double angle = ids[pair_axis[p]] * omegas[p];
                rope_cos[static_cast<size_t>(tok) * kRopePairs + p] = static_cast<float>(cos(angle));
                rope_sin[static_cast<size_t>(tok) * kRopePairs + p] = static_cast<float>(sin(angle));
            }
        }
        pos += (s.kind == 0) ? s.len : std::max(s.h, s.w);
    }
    return true;
}

/* Dual-row sinusoidal embedding host build: cat([cos_128, sin_128]) per row (NOT interleaved),
 * max_period=10000, time_factor=1000 — matches diffusers' Timesteps/TimestepEmbedding concat order. */
static void build_sinusoidal(float t_round, std::vector<__nv_bfloat16>& out2x256) {
    out2x256.assign(2 * 256, __nv_bfloat16(0.0f));
    for (int row = 0; row < 2; ++row) {
        const double t = (row == 0) ? static_cast<double>(t_round) : 0.0;
        for (int i = 0; i < 128; ++i) {
            const double divisor = pow(10000.0, 2.0 * static_cast<double>(i) / 256.0);
            const double angle = t * 1000.0 / divisor;
            out2x256[static_cast<size_t>(row) * 256 + i] = __float2bfloat16(static_cast<float>(cos(angle)));
            out2x256[static_cast<size_t>(row) * 256 + 128 + i] = __float2bfloat16(static_cast<float>(sin(angle)));
        }
    }
}

/* Device-side content hash (8 B D2H instead of multi-MB D2H per step). */
static unsigned long long hash_ref_content(FditQwen21Dit* ctx, const FditQwen21RefLatent* refs,
                                           int num_refs, cudaStream_t stream) {
    unsigned long long h = 1469598103934665603ull;
    auto mix = [&h](unsigned long long v) { h ^= v; h *= 1099511628211ull; };
    for (int i = 0; i < num_refs; ++i) {
        const long n = static_cast<long>(refs[i].h_lat) * refs[i].w_lat * 64L;
        if (n <= 0 || !refs[i].latent_64chw_dev) continue;
        unsigned long long part = 0ull;
        q21_dev_hash64_kernel<<<1, 256, 0, stream>>>(
            reinterpret_cast<const uint32_t*>(refs[i].latent_64chw_dev), n, ctx->d_hash_out);
        if (cudaMemcpyAsync(&part, ctx->d_hash_out, sizeof(part), cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
            cudaStreamSynchronize(stream) == cudaSuccess) {
            mix(part);
        } else {
            mix(0xDEADBEEFull + static_cast<unsigned long long>(i));
        }
    }
    return h;
}

static unsigned long long hash_txt_content_dev(FditQwen21Dit* ctx, const void* txt_dev, int txt_len,
                                               int is_bf16, int dim, cudaStream_t stream) {
    unsigned long long h = 1469598103934665603ull;
    auto mix = [&h](unsigned long long v) { h ^= v; h *= 1099511628211ull; };
    const long total = static_cast<long>(txt_len) * dim;
    if (total <= 0 || !txt_dev) return h;
    const size_t bytes = static_cast<size_t>(total) * (is_bf16 ? 2u : 4u);
    const long n_words = static_cast<long>(bytes / 4u);
    if (n_words <= 0) return h;
    unsigned long long part = 0ull;
    q21_dev_hash64_kernel<<<1, 256, 0, stream>>>(reinterpret_cast<const uint32_t*>(txt_dev), n_words, ctx->d_hash_out);
    if (cudaMemcpyAsync(&part, ctx->d_hash_out, sizeof(part), cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
        cudaStreamSynchronize(stream) == cudaSuccess) {
        mix(part);
    } else {
        mix(0xC0FFEEull);
    }
    return h;
}

static unsigned long long layout_sig(int txt_len, const FditQwen21RefLatent* refs, int num_refs, int H, int W,
                                     unsigned long long content_hash, unsigned long long txt_hash) {
    unsigned long long h = 1469598103934665603ull;
    auto mix = [&h](unsigned long long v) { h ^= v; h *= 1099511628211ull; };
    mix(txt_hash);
    mix(content_hash);
    mix(static_cast<unsigned long long>(txt_len));
    mix(static_cast<unsigned long long>(H));
    mix(static_cast<unsigned long long>(W));
    mix(static_cast<unsigned long long>(num_refs));
    for (int i = 0; i < num_refs; ++i) {
        mix(static_cast<unsigned long long>(refs[i].slot_idx));
        mix(static_cast<unsigned long long>(refs[i].h_lat));
        mix(static_cast<unsigned long long>(refs[i].w_lat));
    }
    return h;
}

static int32_t map_cuda(cudaError_t e) { return (e == cudaErrorMemoryAllocation) ? FDIT_QWEN21_ERR_OOM : FDIT_QWEN21_ERR_CUDA; }

static int32_t upload_bf(FditQwen21Dit* /*z*/, LinBF& lin, const uint8_t* src, int N, int K) {
    void* p = nullptr;
    cudaError_t e = cudaMalloc(&p, static_cast<size_t>(N) * K * sizeof(__nv_bfloat16));
    if (e != cudaSuccess) return map_cuda(e);
    e = cudaMemcpy(p, src, static_cast<size_t>(N) * K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) { cudaFree(p); return map_cuda(e); }
    lin.dev_w = static_cast<__nv_bfloat16*>(p);
    lin.N = N; lin.K = K;
    return FDIT_QWEN21_OK;
}

static int32_t upload_bf1d(__nv_bfloat16*& dst, const uint8_t* src, int n) {
    void* p = nullptr;
    cudaError_t e = cudaMalloc(&p, static_cast<size_t>(n) * sizeof(__nv_bfloat16));
    if (e != cudaSuccess) return map_cuda(e);
    e = cudaMemcpy(p, src, static_cast<size_t>(n) * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) { cudaFree(p); return map_cuda(e); }
    dst = static_cast<__nv_bfloat16*>(p);
    return FDIT_QWEN21_OK;
}

static int32_t upload_i8(FditQwen21Dit* /*z*/, LinI8& lin, const uint8_t* wsrc, const uint8_t* ssrc, int N, int K) {
    void* pw = nullptr; void* ps = nullptr;
    cudaError_t e = cudaMalloc(&pw, static_cast<size_t>(N) * K * sizeof(int8_t));
    if (e != cudaSuccess) return map_cuda(e);
    e = cudaMemcpy(pw, wsrc, static_cast<size_t>(N) * K * sizeof(int8_t), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) { cudaFree(pw); return map_cuda(e); }
    e = cudaMalloc(&ps, static_cast<size_t>(N) * sizeof(float));
    if (e != cudaSuccess) { cudaFree(pw); return map_cuda(e); }
    e = cudaMemcpy(ps, ssrc, static_cast<size_t>(N) * sizeof(float), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) { cudaFree(pw); cudaFree(ps); return map_cuda(e); }
    lin.dev_w = static_cast<int8_t*>(pw);
    lin.dev_s = static_cast<float*>(ps);
    lin.N = N; lin.K = K;
    return FDIT_QWEN21_OK;
}

} /* namespace */

int32_t fdit_qwen21_dit_load(const char* safetensors_path, const FditQwen21DitConfig* cfg,
                             FditQwen21Dit** out_ctx) {
    if (!safetensors_path || !out_ctx) return FDIT_QWEN21_ERR_ARG;
    *out_ctx = nullptr;
    FditQwen21Dit* z = new (std::nothrow) FditQwen21Dit();
    if (!z) return FDIT_QWEN21_ERR_OOM;
    fdit_qwen21_dit_default_config(&z->cfg);
    if (cfg) z->cfg = *cfg;

    if (cublasLtCreate(&z->lt) != CUBLAS_STATUS_SUCCESS) { delete z; return FDIT_QWEN21_ERR_CUDA; }
    if (cudaMalloc(&z->lt_ws, kLtWsBytes) != cudaSuccess) { free_engine(z); return FDIT_QWEN21_ERR_CUDA; }
    if (cudaMalloc(&z->d_gemm_scratch, static_cast<size_t>(kGemmChunkRows) * kGU * sizeof(int32_t)) != cudaSuccess) {
        free_engine(z); return FDIT_QWEN21_ERR_CUDA;
    }
    /* Fixed-cap segment descriptor arrays (three independent allocations so free_engine can
     * release each base pointer without touching interior addresses). */
    if (cudaMalloc(&z->d_seg_start, 512 * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&z->d_seg_end,   512 * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&z->d_seg_kind,  512 * sizeof(int)) != cudaSuccess) {
        free_engine(z); return FDIT_QWEN21_ERR_CUDA;
    }

    fdit::MappedFile mf;
    if (!mf.open_ro(safetensors_path)) { free_engine(z); return FDIT_QWEN21_ERR_IO; }
    uint64_t data_base = 0;
    std::unordered_map<std::string, fdit::StTensorInfo> tmap;
    if (!fdit::parse_safetensors_header(mf.data, mf.size, data_base, tmap)) {
        mf.close_file(); free_engine(z); return FDIT_QWEN21_ERR_FORMAT;
    }

    auto get = [&](const std::string& name, const char* dtype, const std::vector<int64_t>& shape) -> const uint8_t* {
        auto it = tmap.find(name);
        if (it == tmap.end() || it->second.dtype != dtype || it->second.shape != shape) return nullptr;
        const uint64_t off = data_base + it->second.begin;
        if (it->second.end < it->second.begin || it->second.end > mf.size - data_base) return nullptr;
        return mf.data + off;
    };

    /* Turbo auto-detect: transformer_blocks.{i}.attn.comfy_attention.config keys. */
    for (const auto& kv : tmap) {
        if (kv.first.find("comfy_attention.config") != std::string::npos) { z->is_turbo = 1; break; }
    }
    z->sage_active = z->is_turbo && z->cfg.use_sage_attn_blks_1_31 ? 1 : 0;

    int rc = FDIT_QWEN21_OK;
    auto D = [&](int v) { if (rc == FDIT_QWEN21_OK && v != FDIT_QWEN21_OK) rc = v; };

    const std::vector<int64_t> sh4096x4096{4096, 4096};
    const std::vector<int64_t> sh4096x256{4096, 256};
    const std::vector<int64_t> sh4096x64{4096, 64};
    const std::vector<int64_t> sh64x4096{64, 4096};
    const std::vector<int64_t> sh16384x4096{16384, 4096};
    const std::vector<int64_t> sh24576x4096{24576, 4096};
    const std::vector<int64_t> sh4096x12288{4096, 12288};
    const std::vector<int64_t> sh1d4096{4096};
    const std::vector<int64_t> sh1d128{128};

    const uint8_t* p;
    if (!(p = get("img_in.weight", "BF16", sh4096x64))) { rc = FDIT_QWEN21_ERR_FORMAT; }
    else D(upload_bf(z, z->img_in, p, 4096, 64));
    if (rc == FDIT_QWEN21_OK && !(p = get("txt_in.text_norm.weight", "BF16", sh1d4096))) rc = FDIT_QWEN21_ERR_FORMAT;
    else if (rc == FDIT_QWEN21_OK) D(upload_bf1d(z->txt_norm_w, p, 4096));
    (void)sh1d128;

    if (rc == FDIT_QWEN21_OK && !(p = get("txt_in.in_layer.weight", "BF16", sh4096x4096))) rc = FDIT_QWEN21_ERR_FORMAT;
    else if (rc == FDIT_QWEN21_OK) D(upload_bf(z, z->txt_in_layer, p, 4096, 4096));
    if (rc == FDIT_QWEN21_OK && !(p = get("txt_in.out_layer.weight", "BF16", sh4096x4096))) rc = FDIT_QWEN21_ERR_FORMAT;
    else if (rc == FDIT_QWEN21_OK) D(upload_bf(z, z->txt_out_layer, p, 4096, 4096));
    if (rc == FDIT_QWEN21_OK && !(p = get("time_text_embed.timestep_embedder.linear_1.weight", "BF16", sh4096x256))) rc = FDIT_QWEN21_ERR_FORMAT;
    else if (rc == FDIT_QWEN21_OK) D(upload_bf(z, z->temb_l1, p, 4096, 256));
    if (rc == FDIT_QWEN21_OK && !(p = get("time_text_embed.timestep_embedder.linear_2.weight", "BF16", sh4096x4096))) rc = FDIT_QWEN21_ERR_FORMAT;
    else if (rc == FDIT_QWEN21_OK) D(upload_bf(z, z->temb_l2, p, 4096, 4096));
    if (rc == FDIT_QWEN21_OK && !(p = get("modulation.1.weight", "BF16", sh16384x4096))) rc = FDIT_QWEN21_ERR_FORMAT;
    else if (rc == FDIT_QWEN21_OK) D(upload_bf(z, z->mod_lin, p, 16384, 4096));
    if (rc == FDIT_QWEN21_OK && !(p = get("norm_out.linear.weight", "BF16", sh4096x4096))) rc = FDIT_QWEN21_ERR_FORMAT;
    else if (rc == FDIT_QWEN21_OK) D(upload_bf(z, z->norm_out_lin, p, 4096, 4096));
    if (rc == FDIT_QWEN21_OK && !(p = get("proj_out.weight", "BF16", sh64x4096))) rc = FDIT_QWEN21_ERR_FORMAT;
    else if (rc == FDIT_QWEN21_OK) D(upload_bf(z, z->proj_out, p, 64, 4096));

    fdit::prefetch_tensors_by_prefix(mf, data_base, tmap, "transformer_blocks.0.");
    for (int b = 0; b < kLayers && rc == FDIT_QWEN21_OK; ++b) {
        if (b + 1 < kLayers) {
            char next_pfx[64];
            std::snprintf(next_pfx, sizeof(next_pfx), "transformer_blocks.%d.", b + 1);
            fdit::prefetch_tensors_by_prefix(mf, data_base, tmap, next_pfx);
        }
        char nm[160];
        const char* suffixes[3] = {"attn.to_q", "attn.to_k", "attn.to_v"};
        for (int t = 0; t < 3; ++t) {
            std::snprintf(nm, sizeof(nm), "transformer_blocks.%d.%s.weight", b, suffixes[t]);
            const uint8_t* wv = get(nm, "I8", sh4096x4096);
            std::snprintf(nm, sizeof(nm), "transformer_blocks.%d.%s.weight_scale", b, suffixes[t]);
            const uint8_t* sv = get(nm, "F32", std::vector<int64_t>{4096, 1});
            if (!wv || !sv) { rc = FDIT_QWEN21_ERR_FORMAT; break; }
            D(upload_i8(z, z->blk[b][t], wv, sv, 4096, 4096));
        }
        if (rc != FDIT_QWEN21_OK) break;
        std::snprintf(nm, sizeof(nm), "transformer_blocks.%d.attn.to_out.0.weight", b);
        const uint8_t* wv = get(nm, "I8", sh4096x4096);
        std::snprintf(nm, sizeof(nm), "transformer_blocks.%d.attn.to_out.0.weight_scale", b);
        const uint8_t* sv = get(nm, "F32", std::vector<int64_t>{4096, 1});
        if (!wv || !sv) { rc = FDIT_QWEN21_ERR_FORMAT; }
        else D(upload_i8(z, z->blk[b][3], wv, sv, 4096, 4096));
        if (rc != FDIT_QWEN21_OK) break;
        std::snprintf(nm, sizeof(nm), "transformer_blocks.%d.img_mlp.gate_up.weight", b);
        wv = get(nm, "I8", sh24576x4096);
        std::snprintf(nm, sizeof(nm), "transformer_blocks.%d.img_mlp.gate_up.weight_scale", b);
        sv = get(nm, "F32", std::vector<int64_t>{24576, 1});
        if (!wv || !sv) { rc = FDIT_QWEN21_ERR_FORMAT; }
        else D(upload_i8(z, z->blk[b][4], wv, sv, 24576, 4096));
        if (rc != FDIT_QWEN21_OK) break;
        std::snprintf(nm, sizeof(nm), "transformer_blocks.%d.img_mlp.out.weight", b);
        wv = get(nm, "I8", sh4096x12288);
        std::snprintf(nm, sizeof(nm), "transformer_blocks.%d.img_mlp.out.weight_scale", b);
        sv = get(nm, "F32", std::vector<int64_t>{4096, 1});
        if (!wv || !sv) { rc = FDIT_QWEN21_ERR_FORMAT; }
        else D(upload_i8(z, z->blk[b][5], wv, sv, 4096, 12288));
        if (rc != FDIT_QWEN21_OK) break;
        std::snprintf(nm, sizeof(nm), "transformer_blocks.%d.attn.norm_q.weight", b);
        const uint8_t* nq = get(nm, "BF16", sh1d128);
        std::snprintf(nm, sizeof(nm), "transformer_blocks.%d.attn.norm_k.weight", b);
        const uint8_t* nk = get(nm, "BF16", sh1d128);
        if (!nq || !nk) { rc = FDIT_QWEN21_ERR_FORMAT; break; }
        D(upload_bf1d(z->norm_q[b], nq, 128));
        D(upload_bf1d(z->norm_k[b], nk, 128));
    }

    mf.close_file();
    if (rc != FDIT_QWEN21_OK) { free_engine(z); return rc; }
    *out_ctx = z;
    return FDIT_QWEN21_OK;
}
namespace {

/* One unified DiT step. `hit` selects the prefix-cache-hit path (target rows only).
 * FD-Q21-W5c: when hook_fn != nullptr the step FORCES a full-sequence pass (use_hit == false,
 * want_cache == false) so M == L.total_len and every hook invocation sees prefix + target rows. */
static int32_t forward_impl(FditQwen21Dit* z, const FditQwen21StepInput* in, float* out_vel, cudaStream_t s,
                     const Layout& L, bool hit, int cache_slot, FditQwen21BlockHookFn hook_fn, void* hook_ctx) {
    const long hw = static_cast<long>(in->h_lat) * in->w_lat;
    const bool use_hit = hit && (hook_fn == nullptr);
    const long M = use_hit ? hw : L.total_len;
    const int grp_thresh = static_cast<int>(L.prefix_len);
    /* Global-row -> modulation-group base: the miss pass indexes global sequence rows, while a
     * cache-hit pass runs LOCAL target rows that must always take group 0 (sigma row), so the
     * hit path offsets every local row by prefix_len before the group comparison. */
    const int grp_base = use_hit ? static_cast<int>(L.prefix_len) : 0;
    __nv_bfloat16* xw = use_hit ? z->d_x_tmp : z->d_x;
    /* FD-W32e: dynamic per-call opt-out for the SoL elementwise/norm/RoPE/QKV-dedup path.
     * Read on EVERY forward_impl call (zero caching): FDIT_Q21_DIT_OPS_LEGACY=1 restores the
     * legacy scalar kernels verbatim. Independent of FDIT_Q21_DIT_ATTN_LEGACY. */
    const bool ops_legacy = q21_ops_use_legacy();

    /* ---- sequence assembly (full/miss pass only; cache-hit reuses cached prefix KV) ---- */
    if (!use_hit) {
        if (in->txt_len > 0) {
            if (in->txt_is_bf16) {
                cudaError_t e = cudaMemcpyAsync(z->d_ctx, in->txt_bf16_or_f32_dev,
                                                static_cast<size_t>(in->txt_len) * kDim * sizeof(__nv_bfloat16),
                                                cudaMemcpyDeviceToDevice, s);
                if (e != cudaSuccess) return map_cuda(e);
            } else {
                const long n = static_cast<long>(in->txt_len) * kDim;
                q21_cast_f32_bf16<<<(n + 255) / 256, 256, 0, s>>>(in->txt_bf16_or_f32_dev, z->d_ctx, n);
            }
            if (!ops_legacy) {
                q21_zcrmsnorm_u4_sol_kernel<<<in->txt_len, 256, 0, s>>>(z->d_ctx, z->txt_norm_w, z->d_x_tmp, kDim);
            } else {
                q21_zcrmsnorm<<<in->txt_len, 256, 0, s>>>(z->d_ctx, z->txt_norm_w, z->d_x_tmp, kDim);
            }
            cudaError_t e = lin_bf(z, z->txt_in_layer, z->d_x_tmp, z->d_attn, in->txt_len, s);
            if (e != cudaSuccess) return map_cuda(e);
            const long tn = static_cast<long>(in->txt_len) * kDim;
            if (!ops_legacy) {
                q21_gelu_tanh_u4_sol_kernel<<<static_cast<unsigned>((tn / 8 + 255) / 256), 256, 0, s>>>(z->d_attn, tn);
            } else {
                q21_gelu_tanh<<<(tn + 255) / 256, 256, 0, s>>>(z->d_attn, tn);
            }
            e = lin_bf(z, z->txt_out_layer, z->d_attn, z->d_q, in->txt_len, s);
            if (e != cudaSuccess) return map_cuda(e);
            for (const auto& sg : L.segs) {
                if (sg.kind != 0) continue;
                e = cudaMemcpyAsync(xw + static_cast<size_t>(sg.start) * kDim,
                                    z->d_q + static_cast<size_t>(sg.src_off) * kDim,
                                    static_cast<size_t>(sg.len) * kDim * sizeof(__nv_bfloat16),
                                    cudaMemcpyDeviceToDevice, s);
                if (e != cudaSuccess) return map_cuda(e);
            }
        }
        /* ref + target latent projection through img_in (no bias). */
        for (const auto& sg : L.segs) {
            if (sg.kind != 1 || sg.ref_idx < 0) continue;
            const FditQwen21RefLatent& r = in->refs[sg.ref_idx];
            const long hn = static_cast<long>(sg.len) * 64;
            q21_transpose_in<<<(hn + 255) / 256, 256, 0, s>>>(r.latent_64chw_dev, z->d_act, sg.len);
            cudaError_t e = lin_bf(z, z->img_in, z->d_act, z->d_v, sg.len, s);
            if (e != cudaSuccess) return map_cuda(e);
            e = cudaMemcpyAsync(xw + static_cast<size_t>(sg.start) * kDim, z->d_v,
                                static_cast<size_t>(sg.len) * kDim * sizeof(__nv_bfloat16),
                                cudaMemcpyDeviceToDevice, s);
            if (e != cudaSuccess) return map_cuda(e);
        }
    }
    {
        const long hn = hw * 64;
        q21_transpose_in<<<(hn + 255) / 256, 256, 0, s>>>(in->x_64chw_dev, z->d_act, hw);
        /* Project into the dedicated d_v scratch first and only THEN copy into the residual
         * stream: never alias a GEMM's C operand with the buffer it feeds downstream. */
        cudaError_t e = lin_bf(z, z->img_in, z->d_act, z->d_v, hw, s);
        if (e != cudaSuccess) return map_cuda(e);
        __nv_bfloat16* dst = use_hit ? xw : xw + static_cast<size_t>(L.prefix_len) * kDim;
        e = cudaMemcpyAsync(dst, z->d_v, static_cast<size_t>(hw) * kDim * sizeof(__nv_bfloat16),
                            cudaMemcpyDeviceToDevice, s);
        if (e != cudaSuccess) return map_cuda(e);
    }

    /* ---- dual-row modulation: t_round -> sinusoidal(256) -> l1+SiLU -> l2+SiLU -> modulation.1 ---- */
    const float t_round = bf16_round_f32(bf16_round_f32(in->sigma * 1000.0f) / 1000.0f);
    std::vector<__nv_bfloat16> sinus(2 * 256);
    build_sinusoidal(t_round, sinus);
    cudaError_t e = cudaMemcpyAsync(z->d_sinus, sinus.data(),
                                    sinus.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, s);
    if (e != cudaSuccess) return map_cuda(e);
    e = lin_bf(z, z->temb_l1, z->d_sinus, z->d_temb_mid, 2, s);
    if (e != cudaSuccess) return map_cuda(e);
    q21_silu<<<(2 * kDim + 255) / 256, 256, 0, s>>>(z->d_temb_mid, 2 * kDim);
    e = lin_bf(z, z->temb_l2, z->d_temb_mid, z->d_temb_mid + 2 * kDim, 2, s);
    if (e != cudaSuccess) return map_cuda(e);
    q21_silu<<<(2 * kDim + 255) / 256, 256, 0, s>>>(z->d_temb_mid + 2 * kDim, 2 * kDim);
    e = lin_bf(z, z->mod_lin, z->d_temb_mid + 2 * kDim, z->d_mod, 2, s);
    if (e != cudaSuccess) return map_cuda(e);

    /* ---- rope table upload (cached across steps whenever sequence geometry is unchanged!) ---- */
    const unsigned long long geom_sig = layout_sig(in->txt_len, in->refs, in->num_refs, in->h_lat, in->w_lat, 0ull, 0ull);
    if (z->uploaded_rope_geom_sig != geom_sig) {
        e = cudaMemcpyAsync(z->d_rope_cos, L.rope_cos.data(),
                            L.rope_cos.size() * sizeof(float), cudaMemcpyHostToDevice, s);
        if (e != cudaSuccess) return map_cuda(e);
        e = cudaMemcpyAsync(z->d_rope_sin, L.rope_sin.data(),
                            L.rope_sin.size() * sizeof(float), cudaMemcpyHostToDevice, s);
        if (e != cudaSuccess) return map_cuda(e);
        z->uploaded_rope_geom_sig = geom_sig;
    }

    /* ---- FD-Q21-W5c: snapshot the hook input tensors once per hooked step ----
     * xw is fully assembled at this point (text + refs + target rows all live in d_x because a
     * hooked step never takes the cache-hit path), d_mod holds both modulation groups and the
     * device rope tables are uploaded above. All scratch buffers are engine-owned device memory
     * (lazily grown on ctx, released by fdit_qwen21_dit_free => 0 B VRAM leak). */
    if (hook_fn) {
        e = ensure_hook_scratch(z, L.total_len);
        if (e != cudaSuccess) return map_cuda(e);
        const long hn_all = L.total_len * kDim;
        q21_w5c_cast_bf16_f32<<<(hn_all + 255) / 256, 256, 0, s>>>(xw, z->d_hook_x_pristine, hn_all);
        q21_w5c_expand_mod_rows<<<static_cast<unsigned>(L.total_len), 256, 0, s>>>(
            z->d_mod, z->d_hook_mod_rows, grp_thresh, L.total_len);
        const long pn = L.total_len * (2L * kRopePairs);   /* [total][128] F32 */
        q21_w5c_pack_pe_rope<<<(pn + 255) / 256, 256, 0, s>>>(z->d_rope_cos, z->d_rope_sin,
                                                              z->d_hook_pe_rope, L.total_len);
    }

    /* ---- prefix KV cache store sizing (full pass only; respects per-call in->use_prefix_cache so
     *      a lightweight text-only CFG uncond call with use_prefix_cache=0 never evicts cond!) ---- */
    const bool want_cache = (z->cfg.use_prefix_kv_cache != 0) && (in->use_prefix_cache != 0) && (hook_fn == nullptr);
    if (!use_hit && want_cache && L.prefix_len > 0) {
        e = ensure_cache_slot(z, cache_slot, L.prefix_len);
        if (e != cudaSuccess) return map_cuda(e);
    }
    const int vram_L = (cache_slot >= 0) ? z->cache_vram_layers[cache_slot] : kLayers;
    const size_t pfx_bytes = static_cast<size_t>(L.prefix_len) * kDim * sizeof(__nv_bfloat16);
    auto enqueue_stage_prefetch = [&](int blk_idx, int stage_buf, bool wait_main_done) -> cudaError_t {
        if (wait_main_done) {
            cudaError_t pe = cudaStreamWaitEvent(z->prefetch_stream, z->main_done[stage_buf], 0);
            if (pe != cudaSuccess) return pe;
        }
        cudaError_t pe = cudaMemcpyAsync(z->d_kc_stage[stage_buf], z->h_kcache_blk[cache_slot][blk_idx],
                                         pfx_bytes, cudaMemcpyHostToDevice, z->prefetch_stream);
        if (pe != cudaSuccess) return pe;
        pe = cudaMemcpyAsync(z->d_vc_stage[stage_buf], z->h_vcache_blk[cache_slot][blk_idx],
                             pfx_bytes, cudaMemcpyHostToDevice, z->prefetch_stream);
        if (pe != cudaSuccess) return pe;
        return cudaEventRecord(z->pf_ready[stage_buf], z->prefetch_stream);
    };
    if (use_hit && vram_L < kLayers) {
        /* Prime the first spilled block into staging buffer 0 behind VRAM blocks 0..vram_L-1! */
        e = cudaEventRecord(z->main_done[0], s); if (e != cudaSuccess) return map_cuda(e);
        e = cudaEventRecord(z->main_done[1], s); if (e != cudaSuccess) return map_cuda(e);
        e = enqueue_stage_prefetch(vram_L, 0, true);
        if (e != cudaSuccess) return map_cuda(e);
    }

    /* ---- segment descriptor upload (miss/full pass only; drives the attention mask) ---- */
    if (!use_hit) {
        const int nsegs = static_cast<int>(L.segs.size());
        std::vector<int> h_ss(static_cast<size_t>(nsegs)), h_se(static_cast<size_t>(nsegs)),
                         h_sk(static_cast<size_t>(nsegs)), h_sot(static_cast<size_t>(M));
        for (int si = 0; si < nsegs; ++si) {
            const SegInfo& sg = L.segs[static_cast<size_t>(si)];
            h_ss[static_cast<size_t>(si)] = static_cast<int>(sg.start);
            h_se[static_cast<size_t>(si)] = static_cast<int>(sg.start + sg.len);
            h_sk[static_cast<size_t>(si)] = sg.kind;
        }
        for (long tok = 0; tok < M; ++tok) {
            int si = nsegs - 1;
            for (int q = 0; q < nsegs; ++q) {
                const SegInfo& sg = L.segs[static_cast<size_t>(q)];
                if (tok >= sg.start && tok < sg.start + sg.len) { si = q; break; }
            }
            h_sot[static_cast<size_t>(tok)] = si;
        }
        e = cudaMemcpyAsync(z->d_seg_start, h_ss.data(), h_ss.size() * sizeof(int), cudaMemcpyHostToDevice, s);
        if (e != cudaSuccess) return map_cuda(e);
        e = cudaMemcpyAsync(z->d_seg_end, h_se.data(), h_se.size() * sizeof(int), cudaMemcpyHostToDevice, s);
        if (e != cudaSuccess) return map_cuda(e);
        e = cudaMemcpyAsync(z->d_seg_kind, h_sk.data(), h_sk.size() * sizeof(int), cudaMemcpyHostToDevice, s);
        if (e != cudaSuccess) return map_cuda(e);
        e = cudaMemcpyAsync(z->d_seg_of_tok, h_sot.data(), h_sot.size() * sizeof(int), cudaMemcpyHostToDevice, s);
        if (e != cudaSuccess) return map_cuda(e);
    }

    /* ---- 32 transformer blocks ---- */
    for (int b = 0; b < kLayers; ++b) {
        if (!ops_legacy) {
            q21_ln_mod_u4_sol_kernel<<<M, 256, 0, s>>>(xw, z->d_ln, z->d_mod, grp_thresh, grp_base, 0, 0, nullptr, kDim);
        } else {
            q21_ln_mod<<<M, 256, 0, s>>>(xw, z->d_ln, z->d_mod, grp_thresh, grp_base, 0, 0, nullptr, kDim);
        }
        if (!ops_legacy) {
            /* QKV 3x -> 1x prequant deduplication: ONE full-sequence FWHT-256 + INT8 quant pass
             * (lin_i8 on to_q) feeds all three projections via lin_i8_prequant — bit-exact since
             * identical input produces identical d_qx/d_sx; eliminates 64 redundant quant passes. */
            e = lin_i8(z, z->blk[b][0], z->d_ln, z->d_q, M, s); if (e != cudaSuccess) return map_cuda(e);
            e = lin_i8_prequant(z, z->blk[b][1], z->d_k, M, s); if (e != cudaSuccess) return map_cuda(e);
            e = lin_i8_prequant(z, z->blk[b][2], z->d_v, M, s); if (e != cudaSuccess) return map_cuda(e);
        } else {
            e = lin_i8(z, z->blk[b][0], z->d_ln, z->d_q, M, s); if (e != cudaSuccess) return map_cuda(e);
            e = lin_i8(z, z->blk[b][1], z->d_ln, z->d_k, M, s); if (e != cudaSuccess) return map_cuda(e);
            e = lin_i8(z, z->blk[b][2], z->d_ln, z->d_v, M, s); if (e != cudaSuccess) return map_cuda(e);
        }
        if (!ops_legacy) {
            /* FUSED warp-per-head QK-RMSNorm + 3D RoPE in one launch (replaces the two
             * q21_rmsnorm_heads launches plus q21_rope_apply). */
            const long rope_off_f = use_hit ? static_cast<long>(L.prefix_len) : 0L;
            q21_qknorm_rope_warp_sol_kernel<<<dim3(static_cast<int>(M), (kHeads + 3) / 4), 128, 0, s>>>(
                z->d_q, z->d_k, z->norm_q[b], z->norm_k[b],
                z->d_rope_cos + rope_off_f * kRopePairs, z->d_rope_sin + rope_off_f * kRopePairs,
                static_cast<int>(M));
        } else {
            q21_rmsnorm_heads<<<static_cast<int>(M * kHeads), 32, 0, s>>>(z->d_q, z->norm_q[b], static_cast<int>(M));
            q21_rmsnorm_heads<<<static_cast<int>(M * kHeads), 32, 0, s>>>(z->d_k, z->norm_k[b], static_cast<int>(M));
            const long rope_off = use_hit ? static_cast<long>(L.prefix_len) : 0L;
            const long rope_total = M * kHeads * kRopePairs;
            q21_rope_apply<<<(rope_total + 255) / 256, 256, 0, s>>>(z->d_q, z->d_k,
                    z->d_rope_cos + rope_off * kRopePairs, z->d_rope_sin + rope_off * kRopePairs, rope_total);
        }
        if (use_hit) {
            const __nv_bfloat16* kc = nullptr;
            const __nv_bfloat16* vc = nullptr;
            int used_stage_buf = -1;
            if (b < vram_L) {
                kc = z->d_kcache_blk[cache_slot][b];
                vc = z->d_vcache_blk[cache_slot][b];
            } else {
                used_stage_buf = (b - vram_L) & 1;
                if (b + 1 < kLayers) {
                    e = enqueue_stage_prefetch(b + 1, used_stage_buf ^ 1, true);
                    if (e != cudaSuccess) return map_cuda(e);
                }
                e = cudaStreamWaitEvent(s, z->pf_ready[used_stage_buf], 0);
                if (e != cudaSuccess) return map_cuda(e);
                kc = z->d_kc_stage[used_stage_buf];
                vc = z->d_vc_stage[used_stage_buf];
            }
            if (!q21_attn_use_legacy()) {
                /* FD-W31u: Pure-PTX BF16 Tensor-Core FlashAttention-2 SoL (sm >= 80 path inside). */
                q21_attn_cachehit_fa2_sol<<<dim3(static_cast<int>((hw + 63) / 64), kHeads), 128, 0, s>>>(
                    z->d_q, kc, vc, static_cast<int>(L.prefix_len), z->d_k, z->d_v, z->d_attn, static_cast<int>(hw));
            } else {
                q21_attn_cachehit<<<static_cast<int>(hw * kHeads), 32, 0, s>>>(
                    z->d_q, kc, vc, static_cast<int>(L.prefix_len), z->d_k, z->d_v, z->d_attn, static_cast<int>(hw));
            }
            if (used_stage_buf >= 0) {
                e = cudaEventRecord(z->main_done[used_stage_buf], s);
                if (e != cudaSuccess) return map_cuda(e);
            }
        } else if (z->sage_active && b >= 1 && L.prefix_len == 0) {
            /* Turbo SageAttention-2 path on blocks 1..31 via the exported fdit_sage_attn kernel:
             * fuse [q|k|v] into [N][3*4096], lazily size the workspace, run INT8-smoothed FA-2.
             * Block 0 always stays on the BF16 FA-2-style path below (contract).
             * The exported sage kernel is UNMASKED: only safe when prefix_len == 0 (no cached
             * prefix rows to stay causal against). With any prefix present we fall through to
             * the segment-masked q21_attn_causal path so causality and HIT==MISS hold exactly. */
            const long tot = M * 3L * kDim;
            if (!ops_legacy) {
                q21_concat_qkv_u4_sol_kernel<<<dim3(static_cast<unsigned>((kDim / 8 + 255) / 256), static_cast<unsigned>(M)), 256, 0, s>>>(
                    z->d_q, z->d_k, z->d_v, z->d_qkv, static_cast<int>(M), kDim);
            } else {
                q21_concat_qkv<<<(tot + 255) / 256, 256, 0, s>>>(z->d_q, z->d_k, z->d_v, z->d_qkv, tot);
            }
            const size_t ws_need = fdit_sage_attn_workspace_bytes(static_cast<int32_t>(M), kHeads, 0);
            if (z->sage_ws_bytes < ws_need) {
                cudaFree(z->d_sage_ws); z->d_sage_ws = nullptr; z->sage_ws_bytes = 0;
                if (cudaMalloc(&z->d_sage_ws, ws_need) != cudaSuccess)
                    return map_cuda(cudaErrorMemoryAllocation);
                z->sage_ws_bytes = ws_need;
            }
            e = fdit_sage_attn_qkv_bf16(z->d_qkv, z->d_attn, z->d_sage_ws, z->sage_ws_bytes,
                                        static_cast<int32_t>(M), kHeads, 0 /*enable_sol*/, 0.0f, s);
            if (e != cudaSuccess) return map_cuda(e);
            if (want_cache && L.prefix_len > 0) {
                if (b < vram_L) {
                    e = cudaMemcpyAsync(z->d_kcache_blk[cache_slot][b], z->d_k, pfx_bytes, cudaMemcpyDeviceToDevice, s);
                    if (e != cudaSuccess) return map_cuda(e);
                    e = cudaMemcpyAsync(z->d_vcache_blk[cache_slot][b], z->d_v, pfx_bytes, cudaMemcpyDeviceToDevice, s);
                    if (e != cudaSuccess) return map_cuda(e);
                } else {
                    e = cudaMemcpyAsync(z->h_kcache_blk[cache_slot][b], z->d_k, pfx_bytes, cudaMemcpyDeviceToHost, s);
                    if (e != cudaSuccess) return map_cuda(e);
                    e = cudaMemcpyAsync(z->h_vcache_blk[cache_slot][b], z->d_v, pfx_bytes, cudaMemcpyDeviceToHost, s);
                    if (e != cudaSuccess) return map_cuda(e);
                }
            }
        } else {
            if (!q21_attn_use_legacy()) {
                /* FD-W31u: Pure-PTX BF16 Tensor-Core FlashAttention-2 SoL (sm >= 80 path inside). */
                q21_attn_causal_fa2_sol<<<dim3(static_cast<int>((M + 63) / 64), kHeads), 128, 0, s>>>(
                    z->d_q, z->d_k, z->d_v, z->d_attn, static_cast<int>(M),
                    z->d_seg_end, z->d_seg_kind, z->d_seg_of_tok);
            } else {
                q21_attn_causal<<<static_cast<int>(M * kHeads), 32, 0, s>>>(
                    z->d_q, z->d_k, z->d_v, z->d_attn, static_cast<int>(M),
                    z->d_seg_end, z->d_seg_kind, z->d_seg_of_tok);
            }
            if (want_cache && L.prefix_len > 0) {
                if (b < vram_L) {
                    e = cudaMemcpyAsync(z->d_kcache_blk[cache_slot][b], z->d_k, pfx_bytes, cudaMemcpyDeviceToDevice, s);
                    if (e != cudaSuccess) return map_cuda(e);
                    e = cudaMemcpyAsync(z->d_vcache_blk[cache_slot][b], z->d_v, pfx_bytes, cudaMemcpyDeviceToDevice, s);
                    if (e != cudaSuccess) return map_cuda(e);
                } else {
                    e = cudaMemcpyAsync(z->h_kcache_blk[cache_slot][b], z->d_k, pfx_bytes, cudaMemcpyDeviceToHost, s);
                    if (e != cudaSuccess) return map_cuda(e);
                    e = cudaMemcpyAsync(z->h_vcache_blk[cache_slot][b], z->d_v, pfx_bytes, cudaMemcpyDeviceToHost, s);
                    if (e != cudaSuccess) return map_cuda(e);
                }
            }
        }
        e = lin_i8(z, z->blk[b][3], z->d_attn, z->d_act, M, s); if (e != cudaSuccess) return map_cuda(e);
        if (!ops_legacy) {
            /* FUSED residual gate + LayerNorm in ONE kernel: updates xw AND d_ln together with
             * the legacy intermediate BF16 rounding preserved bit-for-bit. */
            q21_residual_gate_ln_mod_u4_sol_kernel<<<M, 256, 0, s>>>(xw, z->d_act, z->d_mod, z->d_ln,
                                                                     grp_thresh, grp_base, kDim, kDim);
        } else {
            q21_residual_gate<<<(M * kDim + 255) / 256, 256, 0, s>>>(xw, z->d_act, z->d_mod,
                                                                      grp_thresh, grp_base, kDim,
                                                                      static_cast<int>(M), kDim);
            q21_ln_mod<<<M, 256, 0, s>>>(xw, z->d_ln, z->d_mod, grp_thresh, grp_base,
                                         2 * kDim, 0, nullptr, kDim);
        }
        e = lin_i8(z, z->blk[b][4], z->d_ln, z->d_gu, M, s); if (e != cudaSuccess) return map_cuda(e);
        /* Fused SwiGLU -> Regular FWHT-256 ConvRot -> rowwise INT8 quant (exported primitive),
         * then a direct chunked IMMA GEMM on the pre-quantized activations for img_mlp.out. */
        e = fdit_swiglu_convrot_quant_i8_bf16(z->d_gu, z->d_qx, z->d_sx, static_cast<int32_t>(M), kMlpH, s);
        if (e != cudaSuccess) return map_cuda(e);
        e = lin_i8_prequant(z, z->blk[b][5], z->d_attn, M, s); if (e != cudaSuccess) return map_cuda(e);
        if (!ops_legacy) {
            q21_residual_gate_u4_sol_kernel<<<dim3(static_cast<unsigned>((kDim / 8 + 255) / 256), static_cast<unsigned>(M)), 256, 0, s>>>(
                xw, z->d_attn, z->d_mod, grp_thresh, grp_base, 3 * kDim,
                static_cast<int>(M), kDim);
        } else {
            q21_residual_gate<<<(M * kDim + 255) / 256, 256, 0, s>>>(xw, z->d_attn, z->d_mod,
                                                                      grp_thresh, grp_base,
                                                                      3 * kDim,
                                                                      static_cast<int>(M), kDim);
        }

        /* ---- FD-Q21-W5c: per-EVEN-block FunControlNet residual injection ----
         * Snapshot xw -> d_hook_x_inout (F32), let the hook add residuals in place, then convert
         * back to BF16. A non-zero hook return code aborts the step immediately (propagated verbatim). */
        if (hook_fn && ((b & 1) == 0)) {
            const long hn_blk = M * kDim;   /* hooked steps always run M == L.total_len */
            q21_w5c_cast_bf16_f32<<<(hn_blk + 255) / 256, 256, 0, s>>>(xw, z->d_hook_x_inout, hn_blk);
            const int32_t hrc = hook_fn(hook_ctx, b, in->sigma, z->d_hook_x_pristine,
                                        z->d_hook_mod_rows, z->d_hook_pe_rope,
                                        static_cast<int32_t>(L.total_len),
                                        static_cast<int32_t>(L.prefix_len),
                                        z->d_hook_x_inout, s);
            if (hrc != FDIT_QWEN21_OK) return hrc;
            q21_cast_f32_bf16<<<(hn_blk + 255) / 256, 256, 0, s>>>(z->d_hook_x_inout, xw, hn_blk);
        }
    }

    /* ---- output head: target rows only ---- */
    /* temb_target = row 0 of the post-linear_2+SiLU timestep embedding (NOT the modulation
     * output): scale = norm_out.linear(SiLU(temb_target)). */
    /* Row 0 of d_temb_mid[2..] is ALREADY post-linear_2+SiLU (applied above in the modulation
     * section): copying it straight through gives SiLU(temb_target) — no extra activation here. */
    e = cudaMemcpyAsync(z->d_temb_silu, z->d_temb_mid + 2 * kDim,
                        static_cast<size_t>(kDim) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, s);
    if (e != cudaSuccess) return map_cuda(e);
    e = lin_bf(z, z->norm_out_lin, z->d_temb_silu, z->d_nrm_out_scale, 1, s);
    if (e != cudaSuccess) return map_cuda(e);
    const __nv_bfloat16* tgt = use_hit ? z->d_x_tmp : xw + static_cast<long>(L.prefix_len) * kDim;
    if (!ops_legacy) {
        q21_ln_mod_u4_sol_kernel<<<static_cast<int>(hw), 256, 0, s>>>(tgt, z->d_ln, nullptr,
                                                                      0 /*thresh*/, 0 /*row_base*/, 0 /*field_off*/, 1 /*shared*/, 
                                                                      z->d_nrm_out_scale, kDim);
    } else {
        q21_ln_mod<<<static_cast<int>(hw), 256, 0, s>>>(tgt, z->d_ln, nullptr,
                                                         0 /*thresh*/, 0 /*row_base*/, 0 /*field_off*/, 1 /*shared*/,
                                                         z->d_nrm_out_scale, kDim);
    }
    e = lin_bf(z, z->proj_out, z->d_ln, z->d_proj_t, hw, s);
    if (e != cudaSuccess) return map_cuda(e);
    q21_transpose_chw<<<(hw * 64 + 255) / 256, 256, 0, s>>>(z->d_proj_t, out_vel,
                                                             static_cast<int>(hw), static_cast<int>(hw));

    /* ---- cache bookkeeping (hooked steps & use_prefix_cache==0 calls neither read nor overwrite cache) ---- */
    if (!use_hit && want_cache && L.prefix_len > 0 && cache_slot >= 0) {
        if (vram_L < kLayers) {
            /* Ensure async D2H pinned-RAM writes complete before a subsequent hit pass reads them on prefetch_stream. */
            e = cudaEventRecord(z->main_done[0], s);
            if (e != cudaSuccess) return map_cuda(e);
        }
        z->cache_valid[cache_slot] = 1;
        z->cache_prefix_len[cache_slot] = L.prefix_len;
        z->cache_sig[cache_slot] = L.sig;
        z->cache_age[cache_slot] = ++z->cache_tick;
    } else if (use_hit && cache_slot >= 0) {
        z->cache_age[cache_slot] = ++z->cache_tick;
    } else if (z->cfg.use_prefix_kv_cache == 0 && hook_fn == nullptr) {
        for (int sl = 0; sl < FditQwen21Dit::kCacheSlots; ++sl) z->cache_valid[sl] = 0;
    }
    return FDIT_QWEN21_OK;
}

} /* namespace */

void fdit_qwen21_dit_default_config(FditQwen21DitConfig* cfg) {
    if (!cfg) return;
    cfg->use_prefix_kv_cache = 1;
    cfg->prefix_cache_int8 = 0;          /* reserved: cache currently stored BF16 */
    cfg->use_sage_attn_blks_1_31 = 1;
    cfg->stream_blocks_low_vram = 0;
    for (int i = 0; i < 4; ++i) cfg->reserved[i] = 0;
}

void fdit_qwen21_dit_free(FditQwen21Dit* ctx) {
    free_engine(ctx);
}

void fdit_qwen21_dit_clear_prefix_cache(FditQwen21Dit* ctx) {
    if (!ctx) return;
    for (int sl = 0; sl < FditQwen21Dit::kCacheSlots; ++sl) {
        ctx->cache_valid[sl] = 0;
        ctx->cache_prefix_len[sl] = 0;
        ctx->cache_sig[sl] = 0;
        ctx->cache_age[sl] = 0;
    }
}

int32_t fdit_qwen21_dit_forward_step_with_hook_f32(FditQwen21Dit* ctx, const FditQwen21StepInput* in,
                                         FditQwen21BlockHookFn hook_fn_opt, void* hook_user_ctx,
                                         float* out_vel_64chw_dev, cudaStream_t stream) {
    if (!ctx || !in || !out_vel_64chw_dev) return FDIT_QWEN21_ERR_ARG;
    if (in->h_lat <= 0 || in->w_lat <= 0) return FDIT_QWEN21_ERR_ARG;
    if (!std::isfinite(in->sigma)) return FDIT_QWEN21_ERR_ARG;
    if (in->txt_len < 0 || in->num_refs < 0) return FDIT_QWEN21_ERR_ARG;
    if (in->num_refs > 508) return FDIT_QWEN21_ERR_ARG;   /* fixed 512-segment descriptor cap */
    if (in->txt_len > 0 && !in->txt_bf16_or_f32_dev) return FDIT_QWEN21_ERR_ARG;
    if (in->num_refs > 0 && !in->refs) return FDIT_QWEN21_ERR_ARG;
    for (int i = 0; i < in->num_refs; ++i) {
        if (!in->refs[i].latent_64chw_dev || in->refs[i].h_lat <= 0 || in->refs[i].w_lat <= 0)
            return FDIT_QWEN21_ERR_ARG;
    }

    long ref_tokens = 0;
    for (int i = 0; i < in->num_refs; ++i) {
        ref_tokens += static_cast<long>(in->refs[i].h_lat) * in->refs[i].w_lat;
    }
    const long est_total = static_cast<long>(in->txt_len) + ref_tokens
                         + static_cast<long>(in->h_lat) * in->w_lat;
    cudaError_t e = ensure_cap(ctx, est_total);
    if (e != cudaSuccess) return map_cuda(e);

    Layout L;
    const unsigned long long geom_sig = layout_sig(in->txt_len, in->refs, in->num_refs, in->h_lat, in->w_lat, 0ull, 0ull);
    int rope_hit_slot = -1;
    for (int sl = 0; sl < FditQwen21Dit::kCacheSlots; ++sl) {
        if (ctx->cached_rope_geom_sig[sl] == geom_sig && !ctx->cached_rope_cos[sl].empty()) {
            rope_hit_slot = sl;
            break;
        }
    }
    if (rope_hit_slot >= 0) {
        /* Fast 2-slot geometry-hit path: rebuild lightweight segment metadata without recomputing 768K cos/sin! */
        ctx->cached_rope_age[rope_hit_slot] = ++ctx->cache_tick;
        L.H = in->h_lat; L.W = in->w_lat;
        std::vector<int> order(static_cast<size_t>(in->num_refs));
        for (int i = 0; i < in->num_refs; ++i) order[static_cast<size_t>(i)] = i;
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return in->refs[a].slot_idx < in->refs[b].slot_idx; });
        long cursor = 0, tcur = 0;
        for (int oi = 0; oi < in->num_refs; ++oi) {
            const int ri = order[static_cast<size_t>(oi)];
            const FditQwen21RefLatent& r = in->refs[ri];
            int slot = r.slot_idx < 0 ? static_cast<int>(tcur) : (r.slot_idx > in->txt_len ? in->txt_len : r.slot_idx);
            if (slot < tcur) slot = static_cast<int>(tcur);
            if (slot > tcur) { const long tl = slot - tcur; L.segs.push_back(SegInfo{0, cursor, tl, 0, 0, tcur, -1}); tcur += tl; cursor += tl; }
            if (r.h_lat > 0 && r.w_lat > 0) { L.segs.push_back(SegInfo{1, cursor, static_cast<long>(r.h_lat) * r.w_lat, r.h_lat, r.w_lat, 0, ri}); cursor += static_cast<long>(r.h_lat) * r.w_lat; }
        }
        if (tcur < in->txt_len) L.segs.push_back(SegInfo{0, cursor, in->txt_len - tcur, 0, 0, tcur, -1});
        L.segs.push_back(SegInfo{1, cursor, static_cast<long>(in->h_lat) * in->w_lat, in->h_lat, in->w_lat, 0, -1});
        long pos_total = 0;
        for (auto& sg : L.segs) { sg.start = pos_total; pos_total += sg.len; }
        L.total_len = pos_total;
        L.prefix_len = L.total_len - static_cast<long>(in->h_lat) * in->w_lat;
        if (ctx->uploaded_rope_geom_sig != geom_sig || hook_fn_opt != nullptr) {
            L.rope_cos = ctx->cached_rope_cos[rope_hit_slot];
            L.rope_sin = ctx->cached_rope_sin[rope_hit_slot];
        }
    } else {
        std::vector<float> rcos, rsin;
        build_layout(L, in->txt_len, in->refs, in->num_refs, in->h_lat, in->w_lat, rcos, rsin);
        int ev = 0;
        for (int sl = 1; sl < FditQwen21Dit::kCacheSlots; ++sl) {
            if (ctx->cached_rope_age[sl] < ctx->cached_rope_age[ev]) ev = sl;
        }
        ctx->cached_rope_geom_sig[ev] = geom_sig;
        ctx->cached_rope_age[ev] = ++ctx->cache_tick;
        ctx->cached_rope_cos[ev] = rcos;
        ctx->cached_rope_sin[ev] = rsin;
        L.rope_cos = std::move(rcos);
        L.rope_sin = std::move(rsin);
    }
    const unsigned long long ref_content_hash = hash_ref_content(ctx, in->refs, in->num_refs, stream);
    const unsigned long long txt_content_hash = hash_txt_content_dev(ctx, in->txt_bf16_or_f32_dev, in->txt_len,
                                                                     in->txt_is_bf16, kDim, stream);
    L.sig = layout_sig(in->txt_len, in->refs, in->num_refs, in->h_lat, in->w_lat,
                       ref_content_hash, txt_content_hash);

    if (in->reset_prefix_cache) fdit_qwen21_dit_clear_prefix_cache(ctx);
    /* FD-Q21-W5c: a hooked step always forces the full-sequence pass (want_cache/hit == 0 inside
     * forward_impl), so the cache-hit decision below only ever applies to unhooked steps. */
    const bool want_cache = (ctx->cfg.use_prefix_kv_cache != 0) && (in->use_prefix_cache != 0) && (hook_fn_opt == nullptr);
    int cache_slot = -1;
    bool hit = false;
    if (want_cache && L.prefix_len > 0) {
        for (int sl = 0; sl < FditQwen21Dit::kCacheSlots; ++sl) {
            if (ctx->cache_valid[sl] && ctx->cache_sig[sl] == L.sig && ctx->cache_prefix_len[sl] == L.prefix_len) {
                cache_slot = sl;
                hit = true;
                break;
            }
        }
        if (!hit) {
            /* Pick an empty slot first, otherwise LRU-evict the oldest slot (never evicts the active CFG peer!). */
            cache_slot = 0;
            for (int sl = 0; sl < FditQwen21Dit::kCacheSlots; ++sl) {
                if (!ctx->cache_valid[sl]) { cache_slot = sl; break; }
                if (ctx->cache_age[sl] < ctx->cache_age[cache_slot]) cache_slot = sl;
            }
        }
    }

    return forward_impl(ctx, in, out_vel_64chw_dev, stream, L, hit, cache_slot, hook_fn_opt, hook_user_ctx);
}

int32_t fdit_qwen21_dit_forward_step_f32(FditQwen21Dit* ctx, const FditQwen21StepInput* in,
                                         float* out_vel_64chw_dev, cudaStream_t stream) {
    /* Zero duplicated block loop: the frozen W2 entry point is a thin forward onto the W5c hook
     * engine with a NULL hook => bit-identical behavior (and zero extra allocations/kernels). */
    return fdit_qwen21_dit_forward_step_with_hook_f32(ctx, in, nullptr, nullptr,
                                                      out_vel_64chw_dev, stream);
}
