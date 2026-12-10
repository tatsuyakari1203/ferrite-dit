/*
 * Ferrite-DiT FD-Q21-W3 — Pure-CUDA Qwen-Image-2.1 FunControlNet Union Masked Inpaint Patch.
 * Self-contained: zero undefined externs, every __global__/helper is static (internal linkage),
 * exactly six FDIT_API symbols exported (nm -g clean). sm_80 / sm_86 / sm_120 portable,
 * STACK:0 LOCAL:0 oriented (no per-thread arrays; shared-memory reductions only).
 *
 * Tensor-exact vs qwen_image_2.1_fun_controlnet_union_int8_convrot.safetensors (390 keys):
 *   control_img_in            BF16 Linear(129->4096)+bias          -> dequantized f32 resident
 *   control_blocks.N.attn.{to_q,to_k,to_v,to_out.0}  I8[N,K]+F32 scale[N,1]+U8[72] comfy_quant
 *   control_blocks.N.attn.norm_{q,k}.weight           BF16[128]     -> f32 resident (QK-RMSNorm)
 *   control_blocks.N.img_mlp.gate_up  I8[24576,4096]; img_mlp.out   I8[4096,12288]
 *   control_blocks.N.after_proj       I8[4096,4096]+scale+bias BF16[4096]   (all 16 blocks)
 *   control_blocks.0.before_proj      I8[4096,4096]+scale+bias BF16[4096]   (ONLY block 0!)
 * INT8-ConvRot semantics: rotate input by Regular Hadamard H_256/16 per 256-channel group
 * (K multiple of 256), then row-scaled INT8 GEMM y[m,n] = scale[n]*sum_k q[n,k]*xrot[m,k] + bias[n].
 * FD-Q21-W3b: that GEMM now runs on cuBLASLt IMMA INT8 Tensor Cores — rotated activations are
 * dynamically quantized per row to INT8 (repo FWHT-256 convention), accumulated EXACTLY in int32,
 * then dequantized as y[m,n] = acc*sx[m]*sw[n] + bias[n] (same Regular H_4^4/16 basis & per-row math).
 * The original scalar k_convrot_linear_i8_f32 kernel is retained as the exact fallback whenever
 * cuBLASLt is unavailable for a shape, so correctness never depends on the fast path.
 */

#include "fdit_qwen21_fun_ctrl.h"

#include "fdit_safetensors.hpp"

#include <cuda_runtime.h>
#include <cublasLt.h>

#include <cmath>
#include <cstdlib>
#include <stdint.h>
#include <string.h>

#include <new>
#include <string>
#include <unordered_map>
#include <vector>


constexpr int    kD     = 4096;                 /* inner_dim */
constexpr int    kHeads = 32;
constexpr int    kDH    = 128;                  /* head_dim */
constexpr int    kMLP   = 12288;                /* SwiGLU hidden */
constexpr int    kGUN   = 24576;                /* gate_up rows = 2*kMLP */
constexpr int    kInCh  = 129;                  /* conditioning channels */
constexpr float  kLnEps  = 1e-6f;
constexpr float  kRmsEps = 1e-6f;

/* INT8 weight arena slot offsets (bytes). Slots: q,k,v,o(attn out),gate_up,mlp.out,after_proj,before_proj(b0 only). */
constexpr size_t kQW   = (size_t)kD * kD;              /* 16,777,216 */
constexpr size_t kGUW  = (size_t)kGUN * kD;            /* 100,663,296 */
constexpr size_t kOUTW = (size_t)kD * kMLP;            /* 50,331,648 */
constexpr size_t kSlotOff[8] = {
    0ull, kQW, 2ull * kQW, 3ull * kQW,                       /* q,k,v,o        */
    4ull * kQW,                                              /* gate_up        */
    4ull * kQW + kGUW,                                       /* mlp.out        */
    4ull * kQW + kGUW + kOUTW,                               /* after_proj     */
    4ull * kQW + kGUW + kOUTW + kQW                          /* before_proj    */
};
constexpr size_t kArenaWBytes = 4ull * kQW + kGUW + kOUTW + 2ull * kQW; /* ~240 MiB incl. before slot */

/* F32 row-scale arena slot offsets (floats): q,k,v,o | gate_up | mlp.out | after | before */
constexpr size_t kScaleOff[8] = { 0, 4096, 8192, 12288, 16384, 40960, 45056, 49152 };
constexpr size_t kScaleFloats = 53248;

/* Resident f32 bias floats per block: [after_bias(4096) | before_bias(4096)] */
constexpr size_t kBiasPerBlock = 8192;

/* FD-Q21-W3b: persistent cuBLASLt IMMA INT8 Tensor-Core fast path (mirrors fdit_qwen21_dit.cu / fdit_flux3_ops.cu). */
constexpr size_t kLtWsBytes = 32ull << 20;      /* persistent cuBLASLt workspace inside the ctx (freed in free_internal!) */
constexpr int    kLtPlanCap = 96;               /* host-side (M,N,K)->algo plan cache capacity */

enum Slot { S_Q = 0, S_K, S_V, S_O, S_GU, S_OUT, S_AFTER, S_BEFORE, S_COUNT };

const char* const kSlotStem[S_COUNT] = {
    "attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0",
    "img_mlp.gate_up", "img_mlp.out", "after_proj", "before_proj"
};
const int kSlotN[S_COUNT] = { kD, kD, kD, kD, kGUN, kD, kD, kD };   /* output rows N */
const int kSlotK[S_COUNT] = { kD, kD, kD, kD, kD, kMLP, kD, kD };   /* input cols K   */

inline float bf16_to_f32(uint16_t u) {
    uint32_t v = ((uint32_t)u) << 16;
    float f;
    memcpy(&f, &v, 4);
    return f;
}

inline size_t dtype_bytes(const std::string& dt) {
    if (dt == "I8" || dt == "U8") return 1;
    if (dt == "F32") return 4;
    if (dt == "BF16") return 2;
    return 0;
}

struct ExpectedKey {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
};

static std::vector<ExpectedKey> build_expected_keys() {
    std::vector<ExpectedKey> keys;
    auto add = [&keys](const std::string& n, const char* dt, std::initializer_list<int64_t> sh) {
        keys.push_back(ExpectedKey{n, dt, std::vector<int64_t>(sh)});
    };
    add("control_img_in.weight", "BF16", {kD, kInCh});
    add("control_img_in.bias", "BF16", {kD});
    for (int b = 0; b < 16; ++b) {
        std::string p = "control_blocks." + std::to_string(b) + ".";
        for (const char* stem : {"attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0"}) {
            std::string s = p + stem;
            add(s + ".weight", "I8", {kD, kD});
            add(s + ".weight_scale", "F32", {kD, 1});
            add(s + ".comfy_quant", "U8", {72});
        }
        add(p + "attn.norm_q.weight", "BF16", {kDH});
        add(p + "attn.norm_k.weight", "BF16", {kDH});
        add(p + "img_mlp.gate_up.weight", "I8", {kGUN, kD});
        add(p + "img_mlp.gate_up.weight_scale", "F32", {kGUN, 1});
        add(p + "img_mlp.gate_up.comfy_quant", "U8", {72});
        add(p + "img_mlp.out.weight", "I8", {kD, kMLP});
        add(p + "img_mlp.out.weight_scale", "F32", {kD, 1});
        add(p + "img_mlp.out.comfy_quant", "U8", {72});
        add(p + "after_proj.weight", "I8", {kD, kD});
        add(p + "after_proj.weight_scale", "F32", {kD, 1});
        add(p + "after_proj.comfy_quant", "U8", {72});
        add(p + "after_proj.bias", "BF16", {kD});
        if (b == 0) { /* before_proj exists ONLY on control_blocks[0]! */
            add(p + "before_proj.weight", "I8", {kD, kD});
            add(p + "before_proj.weight_scale", "F32", {kD, 1});
            add(p + "before_proj.comfy_quant", "U8", {72});
            add(p + "before_proj.bias", "BF16", {kD});
        }
    }
    return keys; /* 390 keys total */
}

inline dim3 grid_for(long long n, int block = 256) {
    long long b = (n + block - 1) / block;
    if (b < 1) b = 1;
    if (b > 2097152) b = 2097152;
    return dim3((unsigned)b);
}

/* ============================== Kernels (all static __global__) ============================== */

/* regen = mask>=0.5 ; out_rgb = src*(1-regen)+0.5*regen ; keep_lat = 1 - nearest(regen). Exact polarity per contract. */
static __global__ void k_prepare_inpaint_f32(const float* __restrict__ src, const float* __restrict__ mask,
                                             float* __restrict__ out_rgb, float* __restrict__ keep,
                                             int W, int H, int h_lat, int w_lat) {
    const long long npix = (long long)W * H;
    const long long nlat = (long long)h_lat * w_lat;
    const long long total = npix + nlat;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long)gridDim.x * blockDim.x) {
        if (i < npix) {
            const float r = (mask[i] >= 0.5f) ? 1.0f : 0.0f;
            for (int c = 0; c < 3; ++c) out_rgb[i * 3 + c] = src[i * 3 + c] * (1.0f - r) + 0.5f * r;
        } else {
            const long long li = i - npix;
            const int ly = (int)(li / w_lat), lx = (int)(li % w_lat);
            int sy = (int)(((float)ly + 0.5f) * ((float)H / (float)h_lat));
            int sx = (int)(((float)lx + 0.5f) * ((float)W / (float)w_lat));
            if (sy >= H) sy = H - 1; if (sy < 0) sy = 0;
            if (sx >= W) sx = W - 1; if (sx < 0) sx = 0;
            const float rs = (mask[(long long)sy * W + sx] >= 0.5f) ? 1.0f : 0.0f;
            keep[li] = 1.0f - rs;
        }
    }
}

/* EXACT channel order [control_64 (0..63) | keep_1 (64) | inpaint_64 (65..128)], CHW planes. ctrl nullable -> zeros. */
static __global__ void k_pack_129_f32(const float* __restrict__ ctrl, const float* __restrict__ keep,
                                      const float* __restrict__ inpaint, float* __restrict__ out,
                                      int h, int w) {
    const long long plane = (long long)h * w;
    const long long total = 129ll * plane;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long)gridDim.x * blockDim.x) {
        const int c = (int)(i / plane);
        const long long j = i % plane;
        float v;
        if (c < 64)       v = ctrl ? ctrl[(long long)c * plane + j] : 0.0f;
        else if (c == 64) v = keep[j];
        else              v = inpaint[(long long)(c - 65) * plane + j];
        out[i] = v;
    }
}

/* Plain F32 GEMM y[M,N] = x[M,K] . W[N,K]^T + bias[N] (bias nullable). Used for BF16 control_img_in only (K=129). */
static __global__ void k_gemm_bias_f32(const float* __restrict__ x, const float* __restrict__ wgt,
                                       const float* __restrict__ bias, float* __restrict__ y,
                                       int M, int N, int K) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y * blockDim.y + threadIdx.y;
    if (n >= N || m >= M) return;
    float acc = 0.0f;
    const float* xr = x + (long long)m * K;
    const float* wr = wgt + (long long)n * K;
    for (int k = 0; k < K; ++k) acc += wr[k] * xr[k];
    if (bias) acc += bias[n];
    y[(long long)m * N + n] = acc;
}

/* Regular Hadamard H_4^kron4 / 16 warp-shuffle transform (radix-4 stages st=1,4,16,64; y_q = sum(x) - 2*x_{q^3}).
 * Verbatim copy of the repo FWHT-256 quant module device routine so the ConvRot basis matches EXACTLY. */
static __device__ __forceinline__ void fwht256_regular_warp(float v[8]) {
    /* Stage 0: stride 1 (bits b1, b0 in-register) — 0 shuffles */
    {
        float s0 = (v[0] + v[3]) + (v[1] + v[2]);
        float t0 = fmaf(-2.0f, v[3], s0);
        float t1 = fmaf(-2.0f, v[2], s0);
        float t2 = fmaf(-2.0f, v[1], s0);
        float t3 = fmaf(-2.0f, v[0], s0);
        v[0] = t0; v[1] = t1; v[2] = t2; v[3] = t3;

        float s1 = (v[4] + v[7]) + (v[5] + v[6]);
        float u0 = fmaf(-2.0f, v[7], s1);
        float u1 = fmaf(-2.0f, v[6], s1);
        float u2 = fmaf(-2.0f, v[5], s1);
        float u3 = fmaf(-2.0f, v[4], s1);
        v[4] = u0; v[5] = u1; v[6] = u2; v[7] = u3;
    }

    /* Stage 1: stride 4 (bit b2 in-reg k vs k+4, bit b3 across lane^1) — 1 shuffle/elem */
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float a = v[k];
        float b = v[k + 4];
        float b_opp = __shfl_xor_sync(0xffffffffu, b, 1);
        float a_opp = __shfl_xor_sync(0xffffffffu, a, 1);
        float s = (a + b) + (a_opp + b_opp);
        v[k]     = fmaf(-2.0f, b_opp, s);
        v[k + 4] = fmaf(-2.0f, a_opp, s);
    }

    /* Stage 2: stride 16 (lane bits 2,1 -> masks 4,2; q^3 -> mask 6) — 2 shuffles/elem */
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float x = v[r];
        float xf = __shfl_xor_sync(0xffffffffu, x, 6);
        float s = x + xf;
        s += __shfl_xor_sync(0xffffffffu, s, 2);
        v[r] = fmaf(-2.0f, xf, s);
    }

    /* Stage 3: stride 64 (lane bits 4,3 -> masks 16,8; q^3 -> mask 24) + norm 1/16 */
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float x = v[r];
        float xf = __shfl_xor_sync(0xffffffffu, x, 24);
        float s = x + xf;
        s += __shfl_xor_sync(0xffffffffu, s, 8);
        v[r] = fmaf(-2.0f, xf, s) * 0.0625f;
    }
}

/* Regular Hadamard H_256/16 rotation per 256-channel group of each row (K multiple of 256). In-place. */
static __global__ void k_fwht_groups_f32(float* __restrict__ x, int K) {
    const int row = blockIdx.x;                 /* gridDim.x = M rows */
    const int g   = blockIdx.y;                 /* gridDim.y = K/256 groups */
    float* xr = x + (long long)row * K + (long long)g * 256;
    const int lane = threadIdx.x;               /* blockDim.x == 32: exactly one warp per group */
    float v[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) v[r] = xr[lane * 8 + r];   /* lane*8+r layout matches the repo quant module */
    fwht256_regular_warp(v);                    /* REGULAR H4^kron4 basis / 16 — not the Sylvester radix-2 form */
    #pragma unroll
    for (int r = 0; r < 8; ++r) xr[lane * 8 + r] = v[r];
}

/* INT8-ConvRot linear on pre-rotated input: y[M,N] = scale[n]*sum_k q[n,k]*xrot[m,k] + bias[n]. Shared-tiled x reuse.
 * FD-Q21-W3b: scalar FALLBACK path — primary route is the cuBLASLt IMMA Tensor-Core GEMM in launch_convrot below. */
static __global__ void k_convrot_linear_i8_f32(const float* __restrict__ xrot, const int8_t* __restrict__ qw,
                                               const float* __restrict__ scale, const float* __restrict__ bias,
                                               float* __restrict__ y, int M, int N, int K) {
    __shared__ float xs[4][64];
    const int tx = threadIdx.x, ty = threadIdx.y;           /* block(128,4): 128 n-cols x 4 m-rows */
    const int n0 = blockIdx.x * 128, m0 = blockIdx.y * 4;
    const int n = n0 + tx, m = m0 + ty;
    float acc = 0.0f;
    for (int kc = 0; kc < K; kc += 64) {
        const int idx = ty * 128 + tx;                      /* cooperative load of xs[4][64] by first 256 threads */
        if (idx < 256) {
            const int ml = idx >> 6, kl = idx & 63;
            const int gm = m0 + ml, gk = kc + kl;
            xs[ml][kl] = (gm < M && gk < K) ? xrot[(long long)gm * K + gk] : 0.0f;
        }
        __syncthreads();
        if (n < N) {
            const int8_t* qr = qw + (long long)n * K + kc;
            #pragma unroll 8
            for (int tk = 0; tk < 64; ++tk) {
                if (kc + tk < K) acc += (float)qr[tk] * xs[ty][tk];
            }
        }
        __syncthreads();
    }
    if (n < N && m < M) y[(long long)m * N + n] = acc * scale[n] + (bias ? bias[n] : 0.0f);
}

/* Block reductions (shared-memory only; red must hold >= blockDim.x/32 floats). */
static __device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
static __device__ float block_sum_nw(float v, float* red, int nw) {
    v = warp_sum(v);
    const int w = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) red[w] = v;
    __syncthreads();
    float s = 0.0f;
    for (int i = 0; i < nw; ++i) s += red[i];
    __syncthreads();
    return s;
}
static __device__ float block_max_nw(float v, float* red, int nw) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    const int w = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) red[w] = v;
    __syncthreads();
    float s = -INFINITY;
    for (int i = 0; i < nw; ++i) s = fmaxf(s, red[i]);
    __syncthreads();
    return s;
}

/* Scale-only non-affine LayerNorm*(1+scale)+shift from mod_rows chunk offsets. Grid=T blocks, 256 threads. */
static __global__ void k_ln_modulate_f32(const float* __restrict__ c_in, const float* __restrict__ mod,
                                         float* __restrict__ out, int D, int row_stride_mod,
                                         int off_shift, int off_scale) {
    __shared__ float red[8];
    const int t = blockIdx.x;
    const float* ci = c_in + (long long)t * D;
    float s1 = 0.0f, s2 = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) { const float v = ci[d]; s1 += v; s2 += v * v; }
    const float mean = block_sum_nw(s1, red, blockDim.x >> 5) / (float)D;
    s2 = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) { const float v = ci[d] - mean; s2 += v * v; }
    const float var = block_sum_nw(s2, red, blockDim.x >> 5) / (float)D;
    const float rstd = rsqrtf(var + kLnEps);
    const float* sh_p = mod + (long long)t * row_stride_mod + off_shift;
    const float* sc_p = mod + (long long)t * row_stride_mod + off_scale;
    float* orow = out + (long long)t * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) orow[d] = (ci[d] - mean) * rstd * (1.0f + sc_p[d]) + sh_p[d];
}

/* Per-head QK-RMSNorm: y[d] = w[d]*x[d]*rsqrt(mean(x^2)+eps). Grid=T*Heads blocks of kDH=128 threads. */
static __global__ void k_rmsnorm_heads_f32(float* __restrict__ xqk, const float* __restrict__ w) {
    __shared__ float red[4];
    const int t_h = blockIdx.x;                 /* t*Heads + h */
    const int t = t_h / kHeads, h = t_h % kHeads;
    float* row = xqk + (long long)t * kD + h * kDH;
    const int d = threadIdx.x;                  /* blockDim.x == kDH == 128 */
    const float xv = row[d];
    float acc = warp_sum(xv * xv);
    const int wi = d >> 5;
    if ((d & 31) == 0) red[wi] = acc;
    __syncthreads();
    const float msum = red[0] + red[1] + red[2] + red[3];
    const float rstd = rsqrtf(msum / (float)kDH + kRmsEps);
    row[d] = w[d] * xv * rstd;
}

/* Consecutive-pair RoPE on q & k (ComfyUI apply_rope1): pair (2j,2j+1) of each head rotated by theta_j;
 * pe_rope[t][0..63]=cos(theta_j), [64..127]=sin(theta_j), shared across the 32 heads. */
static __global__ void k_rope_apply_f32(float* __restrict__ q, float* __restrict__ kbuf,
                                        const float* __restrict__ rope, int T) {
    const long long npairs = (long long)T * kHeads * (kDH / 2);
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < npairs;
         i += (long long)gridDim.x * blockDim.x) {
        const int t   = (int)(i / (kHeads * (kDH / 2)));
        const int rem = (int)(i % (kHeads * (kDH / 2)));
        const int h   = rem / (kDH / 2);
        const int j   = rem % (kDH / 2);
        const float cs = rope[(long long)t * kDH + j];
        const float sn = rope[(long long)t * kDH + (kDH / 2) + j];
        const long long base = (long long)t * kD + h * kDH + 2 * j;   /* consecutive pair (2j, 2j+1) */
        const float aq = q[base], bq = q[base + 1];
        q[base]     = aq * cs - bq * sn;
        q[base + 1] = bq * cs + aq * sn;
        const float ak = kbuf[base], bk = kbuf[base + 1];
        kbuf[base]     = ak * cs - bk * sn;
        kbuf[base + 1] = bk * cs + ak * sn;
    }
}

/* Full self-attention over all total_len control tokens per head. Grid=T blocks, blockDim=128. scores_row: [T*T] scratch.
 * FD-Q21-W3b warp-parallel score phase: warp w owns s == w (mod 4); each lane holds dims {l,l+32,l+64,l+96} of q & k so one
 * score costs ONE warp shuffle-tree instead of a full block reduction (no per-score __syncthreads storms; zero-sync hot loop).
 * Softmax & V-accumulation keep the ORIGINAL block-reduction formulae/order for numerical parity. */
static __global__ void k_attention_f32(const float* __restrict__ q, const float* __restrict__ kb,
                                       const float* __restrict__ vb, float* __restrict__ attn_out,
                                       float* __restrict__ scores_row, int T, int prefix_len) {
    __shared__ float red[4];
    const int t = blockIdx.x;
    const int d = threadIdx.x;                   /* head_dim lane for softmax/output phases (blockDim == kDH == 128) */
    const int lane = d & 31, warp = d >> 5;      /* score-phase mapping */
    const long long rowbase = (long long)t * kD;
    const long long srow = (long long)t * T;
    const int slim = (t < prefix_len) ? t + 1 : T;   /* prefix tokens attend causally over themselves only */
    const float qscale = rsqrtf((float)kDH);   /* 1/sqrt(head_dim) attention scaling */
    for (int h = 0; h < kHeads; ++h) {
        const int hb = h * kDH;
        /* Phase A — scores: 4 warps interleave s values; ZERO barriers inside the loop. */
        const float qd0 = q[rowbase + hb + lane] * qscale,       qd1 = q[rowbase + hb + lane + 32] * qscale,
                    qd2 = q[rowbase + hb + lane + 64] * qscale,       qd3 = q[rowbase + hb + lane + 96] * qscale;
        for (int s = warp; s < slim; s += 4) {
            const long long sb = (long long)s * kD + hb;
            float part = qd0 * kb[sb + lane] + qd1 * kb[sb + lane + 32]
                       + qd2 * kb[sb + lane + 64] + qd3 * kb[sb + lane + 96];
            part = warp_sum(part);          /* full-warp shuffle tree; trip count uniform per warp -> converged */
            if (lane == 0) scores_row[srow + s] = part;
        }
        __syncthreads();   /* every thread must see all written scores before reductions and next-head stores */
        /* Phase B — softmax: identical formulae & reduction order to the original scalar-score version. */
        float lm = -INFINITY;
        for (int s = d; s < slim; s += 128) lm = fmaxf(lm, scores_row[srow + s]);
        const float mx = block_max_nw(lm, red, 4);
        float ls = 0.0f;
        for (int s = d; s < slim; s += 128) ls += expf(scores_row[srow + s] - mx);
        const float inv = 1.0f / block_sum_nw(ls, red, 4);
        for (int s = d; s < slim; s += 128) scores_row[srow + s] = expf(scores_row[srow + s] - mx) * inv;
        __syncthreads();
        /* Phase C — weighted V accumulation (thread-per-dim, sequential s: identical order to original). */
        float od = 0.0f;
        for (int s = 0; s < slim; ++s) od += scores_row[srow + s] * vb[(long long)s * kD + hb + d];
        attn_out[rowbase + hb + d] = od;
        __syncthreads();   /* close head iteration: no phase-A store may overtake a phase-C straggler */
    }
}

/* SwiGLU: out[t,j] = silu(gu[t,j]) * gu[t,kMLP+j]. */
static __global__ void k_swiglu_f32(const float* __restrict__ gu, float* __restrict__ out, int T) {
    const long long total = (long long)T * kMLP;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long)gridDim.x * blockDim.x) {
        const int t = (int)(i / kMLP), j = (int)(i % kMLP);
        const float g = gu[(long long)t * kGUN + j];
        const float u = gu[(long long)t * kGUN + kMLP + j];
        out[i] = (g / (1.0f + expf(-g))) * u;
    }
}

/* dst[i] += tanh(gate_i)*branch[i]; gate read from mod rows with row stride/offset already applied in mod_base. */
static __global__ void k_gate_tanh_add_f32(float* __restrict__ dst, const float* __restrict__ branch,
                                           const float* __restrict__ mod_base, int row_stride_mod, int T) {
    const long long total = (long long)T * kD;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long)gridDim.x * blockDim.x) {
        const int t = (int)(i / kD), dd = (int)(i % kD);
        const float g = mod_base[(long long)t * row_stride_mod + dd];
        dst[i] += tanhf(g) * branch[i];
    }
}

/* dst[i] += strength*src[i] (x_inout injection; x_pristine add uses strength==1.0f). */
static __global__ void k_scaled_add_f32(float* __restrict__ dst, const float* __restrict__ src,
                                        float strength, long long total) {
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long)gridDim.x * blockDim.x) dst[i] += strength * src[i];
}


/* ============================== FD-W31w Speed-of-Light Pure-PTX TF32 Tensor-Core path ==============================
 * Dynamic per-call opt-out: FDIT_QWEN21_FUN_CTRL_LEGACY == "1" restores the legacy f32 kernels verbatim.
 * Every __global__ below is static OUTSIDE any anonymous namespace and launched ONLY via
 * cudaLaunchKernel((const void*)..., ...) (ZERO <<<>>> stubs) so nm -C exports stay at EXACT TOTAL_T=6.
 * Zero workspace growth: the FA2 attention path materializes ZERO scores_row global DRAM traffic. */

static bool fc_legacy_mode() {   /* dynamic per-call opt-out — NEVER cached in a static bool */
    const char* e = std::getenv("FDIT_QWEN21_FUN_CTRL_LEGACY");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
}

#if __CUDA_ARCH__ >= 800
/* Pure-PTX TF32 fragment helpers (sm_80+ tensor cores only). */
__device__ __forceinline__ uint32_t fc_cvt_tf32(float f) {
    uint32_t r; asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(f)); return r;
}
__device__ __forceinline__ void fc_mma_m16n8k8_tf32(float c[4], const uint32_t a[4], const uint32_t b[2]) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
#endif /* __CUDA_ARCH__ >= 800 */

/* Hotspot #1 — Pure-PTX TF32 Tensor-Core FlashAttention-2 replacing the sequential-32-head DRAM-materialized
 * k_attention_f32. Grid dim3((T+31)/32, kHeads): 32x head parallelism + Br=32 tile parallelism; block dim3(64)
 * (2 warps x 16 query rows); Bc=32 keys/tile; ZERO scores_row global DRAM traffic. SMEM: sQ/sKV stride 132
 * (= 4 mod 32 -> zero bank conflicts on m16n8k8 fragment loads AND 16B aligned for float4/uint4) plus a tiny
 * float sP[32][36] staging buffer for the P@V A-fragment relayout (total 38,400 B < 48 KB). */
static __global__ void k_attention_tf32_fa2_sol(const float* __restrict__ q, const float* __restrict__ kb,
                                                const float* __restrict__ vb, float* __restrict__ attn_out,
                                                float* __restrict__ scores_row, int T, int prefix_len) {
    (void)scores_row;   /* FA2 materializes ZERO scores in global DRAM (legacy scratch pointer kept for ABI parity) */
    const int q_block = blockIdx.x * 32;
    const int head    = blockIdx.y;
    const int tid   = threadIdx.x;                 /* blockDim.x == 64: 2 warps x 16 query rows */
    const int warp  = tid >> 5, lane = tid & 31;
    const int g     = lane >> 2, t4 = lane & 3;    /* m16n8k8 fragment coordinates */
    const int hb    = head * kDH;
    const float scale_log2 = rsqrtf((float)kDH) * 1.4426950408889634f;

    __shared__ __align__(16) uint32_t sQ[32][132];
    __shared__ __align__(16) uint32_t sKV[32][132];
    __shared__ float sP[32][36];

#if __CUDA_ARCH__ >= 800
    /* Phase 1 — cooperative Q load: 64 threads move the whole 32x128 tile as 1024 float4 loads (one float4 per
     * idx over 0..1024), converting each float ONCE via cvt.rna.tf32.f32 into sQ; OOB rows >= T zero-padded. */
    #pragma unroll
    for (int idx = tid; idx < 1024; idx += 64) {
        const int row = idx >> 5, col4 = idx & 31;          /* 32 float4 per row of 128 floats */
        const int gr = q_block + row;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (gr < T) v = *reinterpret_cast<const float4*>(q + (long long)gr * kD + hb + col4 * 4);
        sQ[row][col4 * 4 + 0] = fc_cvt_tf32(v.x);
        sQ[row][col4 * 4 + 1] = fc_cvt_tf32(v.y);
        sQ[row][col4 * 4 + 2] = fc_cvt_tf32(v.z);
        sQ[row][col4 * 4 + 3] = fc_cvt_tf32(v.w);
    }
    __syncthreads();

    const int r0l = warp * 16 + g;                          /* local row of fragment slots a0/a2 */
    const int rg0 = q_block + r0l, rg1 = rg0 + 8;           /* global query rows owned by this thread */
    /* Exact prefix-causal mask rule (verbatim from k_attention_f32): row r < prefix_len attends [0..r] (je=r+1),
     * row r >= prefix_len attends [0..T) (je=T), OOB row r >= T gets je = 0. */
    const int je0 = (rg0 < prefix_len) ? rg0 + 1 : ((rg0 < T) ? T : 0);
    const int je1 = (rg1 < prefix_len) ? rg1 + 1 : ((rg1 < T) ? T : 0);
    const int tile_jmin = (je0 < je1) ? je0 : je1;          /* per-thread superset of the warp tile_jmin */
    const int tile_jmax = (q_block + 31 < prefix_len) ? ((q_block + 32 < T) ? q_block + 32 : T) : T;

    float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f;   /* dead-guard init: rows with no live keys stay at -1e30f */
    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) { o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f; }

    for (int kv_start = 0; kv_start < tile_jmax; kv_start += 32) {
        /* Cooperative K load into sKV (1024 float4 loads -> cvt.rna.tf32.f32), zero-padding OOB keys. */
        #pragma unroll
        for (int idx = tid; idx < 1024; idx += 64) {
            const int row = idx >> 5, col4 = idx & 31;
            const int gr = kv_start + row;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (gr < T) v = *reinterpret_cast<const float4*>(kb + (long long)gr * kD + hb + col4 * 4);
            sKV[row][col4 * 4 + 0] = fc_cvt_tf32(v.x);
            sKV[row][col4 * 4 + 1] = fc_cvt_tf32(v.y);
            sKV[row][col4 * 4 + 2] = fc_cvt_tf32(v.z);
            sKV[row][col4 * 4 + 3] = fc_cvt_tf32(v.w);
        }
        __syncthreads();

        /* S = Q @ K^T via mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 across ks=0..15 (kk=ks*8), nt=0..3. */
        float s[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) { s[nt][0] = 0.0f; s[nt][1] = 0.0f; s[nt][2] = 0.0f; s[nt][3] = 0.0f; }
        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const int kk = ks * 8;
            uint32_t a[4], b[2];
            a[0] = sQ[r0l][kk + t4];       a[1] = sQ[r0l + 8][kk + t4];
            a[2] = sQ[r0l][kk + t4 + 4];   a[3] = sQ[r0l + 8][kk + t4 + 4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                b[0] = sKV[nt * 8 + g][kk + t4];
                b[1] = sKV[nt * 8 + g][kk + t4 + 4];
                fc_mma_m16n8k8_tf32(s[nt], a, b);
            }
        }
        /* Scale FP32 ONCE after the ks loop (base-2 log-domain scale). */
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            #pragma unroll
            for (int c = 0; c < 4; ++c) s[nt][c] *= scale_log2;

        /* Prefix-causal masking: only tiles that can overrun a row's causal extent are masked to -1e30f. */
        if (kv_start + 32 > tile_jmin) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int k0 = kv_start + nt * 8 + 2 * t4;      /* key column of s[nt][0] / s[nt][2] */
                const int k1 = k0 + 1;                          /* key column of s[nt][1] / s[nt][3] */
                if (k0 >= je0) s[nt][0] = -1e30f;
                if (k1 >= je0) s[nt][1] = -1e30f;
                if (k0 >= je1) s[nt][2] = -1e30f;
                if (k1 >= je1) s[nt][3] = -1e30f;
            }
        }

        /* Online softmax in base-2: 4-lane xor-1/xor-2 butterfly over the t4 lanes (full-warp mask).
         * Shuffled results are ALWAYS bound to a local first — never twice inside one ternary. */
        float pm0 = m0, pm1 = m1;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            pm0 = fmaxf(pm0, fmaxf(s[nt][0], s[nt][1]));
            pm1 = fmaxf(pm1, fmaxf(s[nt][2], s[nt][3]));
        }
        float sh = __shfl_xor_sync(0xffffffffu, pm0, 1); pm0 = fmaxf(pm0, sh);
        sh = __shfl_xor_sync(0xffffffffu, pm1, 1);      pm1 = fmaxf(pm1, sh);
        sh = __shfl_xor_sync(0xffffffffu, pm0, 2);      pm0 = fmaxf(pm0, sh);
        sh = __shfl_xor_sync(0xffffffffu, pm1, 2);      pm1 = fmaxf(pm1, sh);
        const float m_new0 = fmaxf(m0, pm0), m_new1 = fmaxf(m1, pm1);
        const float alpha0 = (m0 <= -1e29f) ? 0.0f : exp2f(m0 - m_new0);   /* dead-row guard */
        const float alpha1 = (m1 <= -1e29f) ? 0.0f : exp2f(m1 - m_new1);
        const bool dead0 = (m_new0 <= -1e29f), dead1 = (m_new1 <= -1e29f);

        float p[4][4], ps0 = 0.0f, ps1 = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            p[nt][0] = dead0 ? 0.0f : exp2f(s[nt][0] - m_new0);  p[nt][1] = dead0 ? 0.0f : exp2f(s[nt][1] - m_new0);
            p[nt][2] = dead1 ? 0.0f : exp2f(s[nt][2] - m_new1);  p[nt][3] = dead1 ? 0.0f : exp2f(s[nt][3] - m_new1);
            ps0 += p[nt][0] + p[nt][1];
            ps1 += p[nt][2] + p[nt][3];
        }
        sh = __shfl_xor_sync(0xffffffffu, ps0, 1); ps0 += sh;
        sh = __shfl_xor_sync(0xffffffffu, ps1, 1); ps1 += sh;
        sh = __shfl_xor_sync(0xffffffffu, ps0, 2); ps0 += sh;
        sh = __shfl_xor_sync(0xffffffffu, ps1, 2); ps1 += sh;
        l0 = l0 * alpha0 + ps0;
        l1 = l1 * alpha1 + ps1;
        m0 = m_new0; m1 = m_new1;   /* CARRY the running max across KV tiles (prior tiles must never be wiped) */

        /* Rescale the running O accumulator by alpha BEFORE the new P@V contribution lands. */
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            o_acc[dt][0] *= alpha0; o_acc[dt][1] *= alpha0;
            o_acc[dt][2] *= alpha1; o_acc[dt][3] *= alpha1;
        }

        /* Stage P into sP so the P@V A-fragment indices are EXACTLY a0=(g,t4), a1=(g+8,t4), a2=(g,t4+4), a3=(g+8,t4+4)
         * even though softmax thread (g,t4) owns keys (2*t4, 2*t4+1) of each n-tile. */
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int keybase = nt * 8 + 2 * t4;
            sP[r0l][keybase]         = p[nt][0];
            sP[r0l][keybase + 1]     = p[nt][1];
            sP[r0l + 8][keybase]     = p[nt][2];
            sP[r0l + 8][keybase + 1] = p[nt][3];
        }
        __syncthreads();   /* CRITICAL BARRIER: every warp must finish reading K from sKV before V overwrites it! */

        /* Cooperative V load into sKV (cvt.rna.tf32.f32), zero-padding OOB keys. */
        #pragma unroll
        for (int idx = tid; idx < 1024; idx += 64) {
            const int row = idx >> 5, col4 = idx & 31;
            const int gr = kv_start + row;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (gr < T) v = *reinterpret_cast<const float4*>(vb + (long long)gr * kD + hb + col4 * 4);
            sKV[row][col4 * 4 + 0] = fc_cvt_tf32(v.x);
            sKV[row][col4 * 4 + 1] = fc_cvt_tf32(v.y);
            sKV[row][col4 * 4 + 2] = fc_cvt_tf32(v.z);
            sKV[row][col4 * 4 + 3] = fc_cvt_tf32(v.w);
        }
        __syncthreads();

        /* O += P @ V via mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 (kt=0..3 over 32 keys, dt=0..15 over 128 dims). */
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint32_t a[4];
            a[0] = fc_cvt_tf32(sP[r0l][kt * 8 + t4]);
            a[1] = fc_cvt_tf32(sP[r0l + 8][kt * 8 + t4]);
            a[2] = fc_cvt_tf32(sP[r0l][kt * 8 + t4 + 4]);
            a[3] = fc_cvt_tf32(sP[r0l + 8][kt * 8 + t4 + 4]);
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                uint32_t b[2];
                b[0] = sKV[kt * 8 + t4][dt * 8 + g];
                b[1] = sKV[kt * 8 + t4 + 4][dt * 8 + g];
                fc_mma_m16n8k8_tf32(o_acc[dt], a, b);
            }
        }
        __syncthreads();   /* close the KV tile: no V read may overtake the next K overwrite of sKV */
    }

    /* Epilogue: normalize and write FP32 (OOB rows r >= T are discarded). */
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        const int col = dt * 8 + 2 * t4;
        if (rg0 < T) {
            attn_out[(long long)rg0 * kD + hb + col]     = o_acc[dt][0] * inv_l0;
            attn_out[(long long)rg0 * kD + hb + col + 1] = o_acc[dt][1] * inv_l0;
        }
        if (rg1 < T) {
            attn_out[(long long)rg1 * kD + hb + col]     = o_acc[dt][2] * inv_l1;
            attn_out[(long long)rg1 * kD + hb + col + 1] = o_acc[dt][3] * inv_l1;
        }
    }
#else /* sm < 80: scalar fallback with IDENTICAL prefix-causal semantics (no TF32 tensor cores available) */
    for (int pass = 0; pass < 2; ++pass) {
        const int rg = q_block + warp * 16 + g + (pass ? 8 : 0);
        if (rg >= T) continue;
        const int je = (rg < prefix_len) ? rg + 1 : T;
        const float* qr = q + (long long)rg * kD + hb;
        const float qscale = rsqrtf((float)kDH);
        float mx = -INFINITY;
        for (int s = 0; s < je; ++s) {
            const float* kr = kb + (long long)s * kD + hb;
            float acc = 0.0f;
            for (int d = 0; d < kDH; ++d) acc += qr[d] * kr[d];
            mx = fmaxf(mx, acc * qscale);
        }
        float ls = 0.0f;
        for (int s = 0; s < je; ++s) {
            const float* kr = kb + (long long)s * kD + hb;
            float acc = 0.0f;
            for (int d = 0; d < kDH; ++d) acc += qr[d] * kr[d];
            ls += expf(acc * qscale - mx);
        }
        const float inv = 1.0f / ls;
        for (int d = 0; d < kDH; ++d) {
            float od = 0.0f;
            for (int s = 0; s < je; ++s) {
                const float* kr = kb + (long long)s * kD + hb;
                const float* vr = vb + (long long)s * kD + hb;
                float acc = 0.0f;
                for (int dd = 0; dd < kDH; ++dd) acc += qr[dd] * kr[dd];
                od += expf(acc * qscale - mx) * inv * vr[d];
            }
            attn_out[(long long)rg * kD + hb + d] = od;
        }
    }
#endif /* __CUDA_ARCH__ >= 800 */
}

/* Hotspot #2 — Pure-PTX TF32 m16n8k8 GEMM y[M,N] = x[M,K] . W[N,K]^T + bias[N] for control_img_in
 * (M, N=4096, K=129) with arbitrary tail-K support (zero-padded tiles). Block tile BM x BN, MT x NT m16n8
 * sub-tiles per warp, MW x NW warp grid; SMEM stride 20 -> conflict-free fragment loads.
 * Config A (<64,128,2,8,2,2>): block dim3(128). Config B (<32,64,2,4,1,2>): block dim3(64), used when M<64. */
template <int BM, int BN, int MT, int NT, int MW, int NW>
static __device__ __forceinline__ void fc_gemm_bias_tf32_tile(const float* __restrict__ x, const float* __restrict__ wgt,
                                                              const float* __restrict__ bias, float* __restrict__ y,
                                                              int M, int N, int K) {
    constexpr int NWARPS = MW * NW;                 /* block dim3(32*NWARPS) */
    const int tid = threadIdx.x;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    __shared__ uint32_t sX[BM][20];
    __shared__ uint32_t sW[BN][20];
#if __CUDA_ARCH__ >= 800
    const int lane = tid & 31, w = tid >> 5;
    const int g = lane >> 2, t4 = lane & 3;
    const int wm = w / NW, wn = w % NW;             /* warp tile origin inside the block tile */
    float acc[MT][NT][4];
    #pragma unroll
    for (int mi = 0; mi < MT; ++mi)
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt)
            #pragma unroll
            for (int c = 0; c < 4; ++c) acc[mi][nt][c] = 0.0f;
    for (int kk = 0; kk < K; kk += 16) {
        /* Cooperative TF32-converted tile loads with zero-padding for the arbitrary K tail (K=129).
         * Row stride K is odd in practice -> scalar loads (no float4 alignment guarantee). */
        for (int idx = tid; idx < BM * 16; idx += 32 * NWARPS) {
            const int row = idx >> 4, kc = idx & 15;
            const int gm = m0 + row, gk = kk + kc;
            sX[row][kc] = (gm < M && gk < K) ? fc_cvt_tf32(x[(long long)gm * K + gk]) : 0u;
        }
        for (int idx = tid; idx < BN * 16; idx += 32 * NWARPS) {
            const int row = idx >> 4, kc = idx & 15;
            const int gn = n0 + row, gk = kk + kc;
            sW[row][kc] = (gn < N && gk < K) ? fc_cvt_tf32(wgt[(long long)gn * K + gk]) : 0u;
        }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {                  /* BK=16 == two k=8 mma steps */
            const int off = ks * 8;
            #pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                const int rbase = wm * (MT * 16) + mi * 16;
                uint32_t a[4];
                a[0] = sX[rbase + g][off + t4];
                a[1] = sX[rbase + g + 8][off + t4];
                a[2] = sX[rbase + g][off + t4 + 4];
                a[3] = sX[rbase + g + 8][off + t4 + 4];
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const int nb = wn * (NT * 8) + nt * 8;
                    uint32_t b[2];
                    b[0] = sW[nb + g][off + t4];
                    b[1] = sW[nb + g][off + t4 + 4];
                    fc_mma_m16n8k8_tf32(acc[mi][nt], a, b);
                }
            }
        }
        __syncthreads();
    }
    /* Epilogue: + bias, bounds-checked store. */
    #pragma unroll
    for (int mi = 0; mi < MT; ++mi)
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt)
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int row = m0 + wm * (MT * 16) + mi * 16 + ((c < 2) ? g : g + 8);
                const int col = n0 + wn * (NT * 8) + nt * 8 + 2 * t4 + (c & 1);
                if (row < M && col < N) y[(long long)row * N + col] = acc[mi][nt][c] + (bias ? bias[col] : 0.0f);
            }
#else /* sm < 80: scalar fallback with identical semantics */
    for (int idx = tid; idx < BM * BN; idx += 32 * NWARPS) {
        const int r = idx / BN, c = idx % BN;
        const int gm = m0 + r, gn = n0 + c;
        if (gm < M && gn < N) {
            float a = 0.0f;
            for (int k = 0; k < K; ++k) a += x[(long long)gm * K + k] * wgt[(long long)gn * K + k];
            if (bias) a += bias[gn];
            y[(long long)gm * N + gn] = a;
        }
    }
#endif
}

static __global__ void k_gemm_bias_tf32_sol(const float* __restrict__ x, const float* __restrict__ wgt,
                                            const float* __restrict__ bias, float* __restrict__ y,
                                            int M, int N, int K) {
    fc_gemm_bias_tf32_tile<64, 128, 2, 8, 2, 2>(x, wgt, bias, y, M, N, K);   /* block dim3(128) */
}
static __global__ void k_gemm_bias_tf32_sol_small(const float* __restrict__ x, const float* __restrict__ wgt,
                                                  const float* __restrict__ bias, float* __restrict__ y,
                                                  int M, int N, int K) {
    fc_gemm_bias_tf32_tile<32, 64, 2, 4, 1, 2>(x, wgt, bias, y, M, N, K);    /* block dim3(64), M<64 */
}

/* Hotspot #3 — SMEM-cached 1-pass LayerNorm+modulate: ONE float4 pass of ci[D] into __shared__ sX[4096]
 * (16 KB), mean & variance computed FROM sX (identical accumulation order to the legacy kernel -> bit-exact),
 * then (sX-mean)*rstd*(1+scale)+shift with float4 stores. Cuts global reads of c_in 3x -> 1x. */
static __global__ void k_ln_modulate_sol(const float* __restrict__ c_in, const float* __restrict__ mod,
                                         float* __restrict__ out, int D, int row_stride_mod,
                                         int off_shift, int off_scale) {
    __shared__ float red[8];
    __shared__ float sX[kD];                        /* 16 KB one-pass cache of the full row (D <= kD by contract) */
    const int t = blockIdx.x;
    const float* ci = c_in + (long long)t * D;
    const int n4 = D >> 2;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) reinterpret_cast<float4*>(sX)[i] = reinterpret_cast<const float4*>(ci)[i];
    for (int d = (n4 << 2) + threadIdx.x; d < D; d += blockDim.x) sX[d] = ci[d];   /* scalar tail fallback */
    __syncthreads();
    float s1 = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) s1 += sX[d];
    const float mean = block_sum_nw(s1, red, blockDim.x >> 5) / (float)D;
    float s2 = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) { const float v = sX[d] - mean; s2 += v * v; }
    const float var = block_sum_nw(s2, red, blockDim.x >> 5) / (float)D;
    const float rstd = rsqrtf(var + kLnEps);
    const float* sh_p = mod + (long long)t * row_stride_mod + off_shift;
    const float* sc_p = mod + (long long)t * row_stride_mod + off_scale;
    float* orow = out + (long long)t * D;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 v  = reinterpret_cast<const float4*>(sX)[i];
        const float4 sc = reinterpret_cast<const float4*>(sc_p)[i];
        const float4 sh = reinterpret_cast<const float4*>(sh_p)[i];
        float4 o;
        o.x = (v.x - mean) * rstd * (1.0f + sc.x) + sh.x;
        o.y = (v.y - mean) * rstd * (1.0f + sc.y) + sh.y;
        o.z = (v.z - mean) * rstd * (1.0f + sc.z) + sh.z;
        o.w = (v.w - mean) * rstd * (1.0f + sc.w) + sh.w;
        reinterpret_cast<float4*>(orow)[i] = o;
    }
    for (int d = (n4 << 2) + threadIdx.x; d < D; d += blockDim.x)
        orow[d] = (sX[d] - mean) * rstd * (1.0f + sc_p[d]) + sh_p[d];
}

/* float4-vectorized SwiGLU with scalar tail fallback: out[t,j] = silu(gu[t,j]) * gu[t,kMLP+j]. */
static __global__ void k_swiglu_sol(const float* __restrict__ gu, float* __restrict__ out, int T) {
    const long long total = (long long)T * kMLP;
    const long long n4 = total >> 2;                 /* kMLP % 4 == 0 -> whole float4 chunks per row */
    for (long long i4 = (long long)blockIdx.x * blockDim.x + threadIdx.x; i4 < n4;
         i4 += (long long)gridDim.x * blockDim.x) {
        const long long i = i4 << 2;
        const int t = (int)(i / kMLP), j = (int)(i % kMLP);
        const float4 g = *reinterpret_cast<const float4*>(gu + (long long)t * kGUN + j);
        const float4 u = *reinterpret_cast<const float4*>(gu + (long long)t * kGUN + kMLP + j);
        float4 o;
        o.x = (g.x / (1.0f + expf(-g.x))) * u.x;
        o.y = (g.y / (1.0f + expf(-g.y))) * u.y;
        o.z = (g.z / (1.0f + expf(-g.z))) * u.z;
        o.w = (g.w / (1.0f + expf(-g.w))) * u.w;
        *reinterpret_cast<float4*>(out + i) = o;
    }
    for (long long i = (n4 << 2) + (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long)gridDim.x * blockDim.x) {   /* scalar tail fallback */
        const int t = (int)(i / kMLP), j = (int)(i % kMLP);
        const float g = gu[(long long)t * kGUN + j];
        const float u = gu[(long long)t * kGUN + kMLP + j];
        out[i] = (g / (1.0f + expf(-g))) * u;
    }
}

/* float4-vectorized gated residual add with scalar tail fallback: dst[i] += tanh(gate_i)*branch[i]. */
static __global__ void k_gate_tanh_add_sol(float* __restrict__ dst, const float* __restrict__ branch,
                                           const float* __restrict__ mod_base, int row_stride_mod, int T) {
    const long long total = (long long)T * kD;
    const long long n4 = total >> 2;                 /* kD % 4 == 0 and row_stride_mod % 4 == 0 -> aligned float4 */
    for (long long i4 = (long long)blockIdx.x * blockDim.x + threadIdx.x; i4 < n4;
         i4 += (long long)gridDim.x * blockDim.x) {
        const long long i = i4 << 2;
        const int t = (int)(i / kD), dd = (int)(i % kD);
        const float4 d  = reinterpret_cast<const float4*>(dst)[i4];
        const float4 br = reinterpret_cast<const float4*>(branch)[i4];
        const float4 gt = reinterpret_cast<const float4*>(mod_base + (long long)t * row_stride_mod + dd)[0];
        float4 o;
        o.x = d.x + tanhf(gt.x) * br.x;
        o.y = d.y + tanhf(gt.y) * br.y;
        o.z = d.z + tanhf(gt.z) * br.z;
        o.w = d.w + tanhf(gt.w) * br.w;
        reinterpret_cast<float4*>(dst)[i4] = o;
    }
    for (long long i = (n4 << 2) + (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long)gridDim.x * blockDim.x) {   /* scalar tail fallback */
        const int t = (int)(i / kD), dd = (int)(i % kD);
        const float g = mod_base[(long long)t * row_stride_mod + dd];
        dst[i] += tanhf(g) * branch[i];
    }
}

/* float4-vectorized scaled add with scalar tail fallback: dst[i] += strength*src[i]. */
static __global__ void k_scaled_add_sol(float* __restrict__ dst, const float* __restrict__ src,
                                        float strength, long long total) {
    const long long n4 = total >> 2;
    for (long long i4 = (long long)blockIdx.x * blockDim.x + threadIdx.x; i4 < n4;
         i4 += (long long)gridDim.x * blockDim.x) {
        const float4 d  = reinterpret_cast<const float4*>(dst)[i4];
        const float4 sv = reinterpret_cast<const float4*>(src)[i4];
        float4 o;
        o.x = d.x + strength * sv.x;
        o.y = d.y + strength * sv.y;
        o.z = d.z + strength * sv.z;
        o.w = d.w + strength * sv.w;
        reinterpret_cast<float4*>(dst)[i4] = o;
    }
    for (long long i = (n4 << 2) + (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long)gridDim.x * blockDim.x) dst[i] += strength * src[i];   /* scalar tail fallback */
}


/* ============================== Opaque context ============================== */

/* Cached cuBLASLt IMMA plan for one (M,N,K) shape: descriptors + heuristic-selected algo (host-side only, no VRAM). */
struct FunCtrlLtPlan {
    int M = 0, N = 0, K = 0;
    bool ready  = false;   /* heuristic found an algo; descriptors valid */
    bool failed = false;   /* permanently unusable shape (cached so we never re-query / retry-storm) */
    cublasLtMatmulDesc_t   op = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    cublasLtMatmulAlgo_t   algo{};
};

struct FditQwen21FunCtrl {
    FditQwen21FunCtrlConfig cfg{};
    fdit::MappedFile st;                                        /* read-only mapping of the safetensors file */
    std::unordered_map<std::string, fdit::StTensorInfo> tensors;/* parsed bounded header map (390 keys validated) */
    uint64_t data_base_off = 0;                                 /* 8 + hdr_len */
    bool resident_all = false;                                  /* cfg.stream_blocks_low_vram == 0 */

    /* Resident small tensors (BF16 dequantized -> F32 at load). */
    float* d_in_w   = nullptr;                                  /* control_img_in weight [kD*kInCh] f32 */
    float* d_in_b   = nullptr;                                  /* control_img_in bias   [kD] f32       */
    float* d_norms  = nullptr;                                  /* [16][2][kDH] norm_q then norm_k f32  */
    float* d_biases = nullptr;                                  /* [16][kBiasPerBlock] after|before f32 */

    /* INT8-ConvRot weight staging arena(s). Mode 1: single shared set (~240 MiB, ~420 MiB budget w/ workspace).
     * Mode 0: per-block resident sets (~3.75 GiB). */
    int8_t* d_arena     = nullptr;                              /* mode-1 shared arena (kArenaWBytes)   */
    float*  d_arena_sc  = nullptr;                              /* mode-1 shared scales (kScaleFloats)  */
    std::vector<int8_t*> d_block_arenas;                        /* mode-0: 16 arenas                    */
    std::vector<float*>  d_block_scales;                        /* mode-0: 16 scale sets                */

    /* Lazy growth workspace. Floats layout: [scores T*T][cmod,q,k,v,attn,c_a,c_b: 7*T*kD][gu T*kGUN][swiglu T*kMLP]. */
    float* d_ws      = nullptr;
    size_t ws_floats_cap = 0;
    int    ws_T        = 0;
    float *ws_scores = nullptr, *ws_cmod = nullptr, *ws_q = nullptr, *ws_k = nullptr, *ws_v = nullptr,
          *ws_attn = nullptr, *ws_ca = nullptr, *ws_cb = nullptr, *ws_gu = nullptr, *ws_swiglu = nullptr,
          *ws_rot = nullptr, *ws_out = nullptr;
    int32_t* ws_gi32 = nullptr;                   /* W8A8 IMMA int32 accumulator scratch [T*kGUN] (256B-aligned base) */
    float*   ws_sx   = nullptr;                   /* dynamic per-row activation scales [T]                          */
    int8_t*  ws_qx   = nullptr;                   /* dynamically quantized rotated activations [T*kMLP] I8          */

    /* Persistent cuBLASLt IMMA state: lazily created on first step_block, destroyed in free_internal (0 B VRAM leak). */
    cublasLtHandle_t lt = nullptr;
    void* lt_ws = nullptr;                        /* kLtWsBytes persistent workspace */
    int   lt_state = 0;                           /* 0=untried 1=ready 2=unavailable -> scalar fallback forever */
    std::vector<FunCtrlLtPlan> lt_plans;          /* host-side (M,N,K) plan/algo cache */
};

/* ============================== Host helpers ============================== */

static void free_internal(FditQwen21FunCtrl* ctx) {
    if (!ctx) return;
    if (ctx->d_in_w)   cudaFree(ctx->d_in_w);
    if (ctx->d_in_b)   cudaFree(ctx->d_in_b);
    if (ctx->d_norms)  cudaFree(ctx->d_norms);
    if (ctx->d_biases) cudaFree(ctx->d_biases);
    if (ctx->d_arena)    cudaFree(ctx->d_arena);
    if (ctx->d_arena_sc) cudaFree(ctx->d_arena_sc);
    for (int8_t* p : ctx->d_block_arenas) if (p) cudaFree(p);
    for (float* p : ctx->d_block_scales) if (p) cudaFree(p);
    if (ctx->d_ws) cudaFree(ctx->d_ws);
    /* FD-Q21-W3b: release persistent cuBLASLt handle/workspace/plan cache on EVERY path (0 B VRAM leak). */
    for (FunCtrlLtPlan& pl : ctx->lt_plans) {
        if (pl.lc) cublasLtMatrixLayoutDestroy(pl.lc);
        if (pl.lb) cublasLtMatrixLayoutDestroy(pl.lb);
        if (pl.la) cublasLtMatrixLayoutDestroy(pl.la);
        if (pl.op) cublasLtMatmulDescDestroy(pl.op);
    }
    ctx->lt_plans.clear();
    if (ctx->lt)    { cublasLtDestroy(ctx->lt); ctx->lt = nullptr; }
    if (ctx->lt_ws) { cudaFree(ctx->lt_ws);     ctx->lt_ws = nullptr; }
    ctx->st.close_file();
    delete ctx;
}

static const void* map_tensor_ptr(const FditQwen21FunCtrl* ctx, const std::string& name) {
    auto it = ctx->tensors.find(name);
    if (it == ctx->tensors.end()) return nullptr;
    const fdit::StTensorInfo& ti = it->second;
    if (ti.begin > ti.end || ctx->data_base_off + ti.end > ctx->st.size) return nullptr;
    return ctx->st.data + ctx->data_base_off + ti.begin;
}

/* Copy one block's INT8-ConvRot weights+scales into an arena slot set. sync=true -> blocking cudaMemcpy. */
static int32_t stage_block_weights(FditQwen21FunCtrl* ctx, int b, int8_t* dst_w, float* dst_scale, cudaStream_t stream, bool sync) {
    for (int s = 0; s < S_COUNT; ++s) {
        if (s == S_BEFORE && b != 0) continue;               /* before_proj exists ONLY on control_blocks[0] */
        const std::string stem = "control_blocks." + std::to_string(b) + "." + kSlotStem[s];
        const void* pw = map_tensor_ptr(ctx, stem + ".weight");
        const void* ps = map_tensor_ptr(ctx, stem + ".weight_scale");
        if (!pw || !ps) return FDIT_QWEN21_FUN_CTRL_INTERNAL;
        const size_t wbytes = (size_t)kSlotN[s] * (size_t)kSlotK[s];      /* I8 == 1 byte/elem */
        const size_t sbytes = (size_t)kSlotN[s] * sizeof(float);          /* NEVER pass .size() alone! */
        int8_t* dw = dst_w + kSlotOff[s];
        float* ds = dst_scale + kScaleOff[s];
        if (sync) {
            if (cudaMemcpy(dw, pw, wbytes, cudaMemcpyHostToDevice) != cudaSuccess) return FDIT_QWEN21_FUN_CTRL_ERR_CUDA;
            if (cudaMemcpy(ds, ps, sbytes, cudaMemcpyHostToDevice) != cudaSuccess) return FDIT_QWEN21_FUN_CTRL_ERR_CUDA;
        } else {
            if (cudaMemcpyAsync(dw, pw, wbytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) return FDIT_QWEN21_FUN_CTRL_ERR_CUDA;
            if (cudaMemcpyAsync(ds, ps, sbytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) return FDIT_QWEN21_FUN_CTRL_ERR_CUDA;
        }
    }
    return FDIT_QWEN21_FUN_CTRL_OK;
}

static int32_t ensure_workspace(FditQwen21FunCtrl* ctx, int T) {
    const long long tf = (long long)T;
    const long long need_base = tf * tf + tf * (9ll * kD + kGUN + kMLP);   /* scores + 9x4096 + gate_up + swiglu + rot/out sections */
    /* FD-Q21-W3b W8A8 IMMA tail: int32 accumulator [T*kGUN] + row scales [T] + quantized activations [T*kMLP] I8 (+align slack). */
    const long long need_tail = tf * kGUN + tf + ((tf * (long long)kMLP + 3) / 4) + 256;
    const long long need = need_base + need_tail;
    if (need <= 0 || need > (1ll << 40)) return FDIT_QWEN21_FUN_CTRL_ERR_ARG;
    /* Grow-only workspace; layout is T-dependent so pointers are re-based on every call. */
    if ((size_t)ctx->ws_floats_cap < (size_t)need || !ctx->d_ws) {
        if (ctx->d_ws) { cudaFree(ctx->d_ws); ctx->d_ws = nullptr; }
        void* p = nullptr;
        if (cudaMalloc(&p, (size_t)need * sizeof(float)) != cudaSuccess) { ctx->d_ws = nullptr; return FDIT_QWEN21_FUN_CTRL_ERR_OOM; }
        ctx->d_ws = static_cast<float*>(p);
        ctx->ws_floats_cap = (size_t)need;
        ctx->ws_T = T;
    }
    long long off = 0;
    ctx->ws_scores = ctx->d_ws + off; off += tf * tf;
    ctx->ws_cmod   = ctx->d_ws + off; off += tf * kD;
    ctx->ws_q      = ctx->d_ws + off; off += tf * kD;
    ctx->ws_k      = ctx->d_ws + off; off += tf * kD;
    ctx->ws_v      = ctx->d_ws + off; off += tf * kD;
    ctx->ws_attn   = ctx->d_ws + off; off += tf * kD;
    ctx->ws_ca     = ctx->d_ws + off; off += tf * kD;
    ctx->ws_cb     = ctx->d_ws + off; off += tf * kD;
    ctx->ws_gu     = ctx->d_ws + off; off += tf * kGUN;
    ctx->ws_swiglu = ctx->d_ws + off; off += tf * kMLP;
    ctx->ws_rot    = ctx->d_ws + off; off += tf * kD;   /* rotated copy of final c: after_proj input scratch */
    ctx->ws_out    = ctx->d_ws + off; off += tf * kD;   /* after_proj output scratch */
    /* FD-Q21-W3b W8A8 IMMA tail sections; each start rounded to a 256-byte boundary so cuBLASLt sees fully aligned operands. */
    off = (off + 63) & ~63LL;                            /* 64 floats == 256 bytes */
    ctx->ws_gi32 = reinterpret_cast<int32_t*>(ctx->d_ws + off); off += tf * kGUN;                /* [T][kGUN] int32 accumulators (float slots == 4 B each!) */
    off = (off + 63) & ~63LL;
    ctx->ws_sx   = ctx->d_ws + off; off += tf;           /* [T] dynamic activation row scales */
    off = (off + 63) & ~63LL;
    ctx->ws_qx   = reinterpret_cast<int8_t*>(ctx->d_ws + off); off += (tf * (long long)kMLP + 3) / 4;   /* [T][<=kMLP] I8 activations */
    return FDIT_QWEN21_FUN_CTRL_OK;
}

/* ============================== FD-Q21-W3b: cuBLASLt IMMA INT8 Tensor-Core fast path ==============================
 * All kernels below are static __global__ OUTSIDE any namespace and launched via cudaLaunchKernel only
 * (no angle-bracket device stubs; nm -g export table stays at exactly the six FDIT_API symbols).
 * STACK:0 LOCAL:0 oriented: shared-memory reductions / scalar registers only, no per-thread arrays. */

/* Dynamic per-row symmetric INT8 quantization of the rotated FP32 activations.
 * Repo FWHT-256 convention (fdit_convrot_fwht256.cu quant_i8_round): scale = max(|row|)/127 floored at 1e-30;
 * q = clamp(rintf(v/scale), +-127); non-finite intermediates map to 0 so NaN/Inf rows can never poison sx. */
static __global__ void k_quant_rows_i8_f32(const float* __restrict__ x, int8_t* __restrict__ qx,
                                           float* __restrict__ sx, int K) {
    __shared__ float red[8];                        /* blockDim.x == 256 -> 8 warps */
    const int m = blockIdx.x;                       /* grid.x == M rows */
    const float* xr = x + (long long)m * K;
    float mx = 0.0f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) mx = fmaxf(mx, fabsf(xr[k]));
    mx = block_max_nw(mx, red, (int)(blockDim.x >> 5));
    float scale = fmaxf(mx * (1.0f / 127.0f), 1e-30f);
    if (!isfinite(scale)) scale = 1e-30f;           /* graceful degradation: never store Inf/NaN scales */
    if (threadIdx.x == 0) sx[m] = scale;
    const float inv = 1.0f / scale;
    int8_t* qr = qx + (long long)m * K;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        float s = xr[k] * inv;
        if (!isfinite(s)) s = 0.0f;                 /* mirrors quant_i8_round: never map NaN/Inf silently to -127 */
        s = rintf(s);
        s = fminf(fmaxf(s, -127.0f), 127.0f);
        qr[k] = static_cast<int8_t>(static_cast<int>(s));
    }
}

/* Fused dequant epilogue: y[m,n] = (float)acc_i32[m,n] * sx[m] * sw[n] (+ bias[n]). Exact ConvRot linear semantics in FP32. */
static __global__ void k_dequant_i32_sb_f32(const int32_t* __restrict__ acc, float* __restrict__ y,
                                            const float* __restrict__ sx, const float* __restrict__ sw,
                                            const float* __restrict__ bias, int M, int N) {
    const long long total = (long long)M * (long long)N;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long)gridDim.x * blockDim.x) {
        const int m = (int)(i / N), n = (int)(i % N);
        const float r = static_cast<float>(acc[i]) * (sx[m] * sw[n]);
        y[i] = bias ? r + bias[n] : r;
    }
}

/* Lazily create the persistent cublasLtHandle_t + workspace inside the ctx. Failure is permanent -> scalar fallback. */
static bool fc_ensure_lt(FditQwen21FunCtrl* ctx) {
    if (ctx->lt_state == 1) return true;
    if (ctx->lt_state == 2) return false;
    if (cublasLtCreate(&ctx->lt) != CUBLAS_STATUS_SUCCESS || !ctx->lt) { ctx->lt = nullptr; ctx->lt_state = 2; return false; }
    void* p = nullptr;
    if (cudaMalloc(&p, kLtWsBytes) != cudaSuccess) {
        cublasLtDestroy(ctx->lt); ctx->lt = nullptr; ctx->lt_state = 2; return false;
    }
    ctx->lt_ws = p;
    ctx->lt_state = 1;
    return true;
}

/* Find-or-create the cached IMMA plan for one (M,N,K). Row-major Y[M,N] = X[M,K] @ W[N,K]^T realized exactly as in
 * fdit_flux3_ops.cu: col-major Y[N,M] = W^T[N,K](OP_T over I8 K x N ld K) @ X[K,M](OP_N over I8 K x M ld K), C/D I32 N x M ld N,
 * CUBLAS_COMPUTE_32I with R_32I scalars (int32 alpha/beta). Host-side only; destroyed in free_internal. */
static FunCtrlLtPlan* fc_lt_find_or_create_plan(FditQwen21FunCtrl* ctx, int M, int N, int K) {
    for (FunCtrlLtPlan& pl : ctx->lt_plans) {
        if (pl.M == M && pl.N == N && pl.K == K) return pl.ready ? &pl : nullptr;
    }
    if ((int)ctx->lt_plans.size() >= kLtPlanCap) return nullptr;   /* cache full: unseen shapes take the scalar path */
    FunCtrlLtPlan pl; pl.M = M; pl.N = N; pl.K = K;
    cublasOperation_t op_t = CUBLAS_OP_T, op_n = CUBLAS_OP_N;
    cublasStatus_t st = cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32I, CUDA_R_32I);
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t));
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n));
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&pl.la, CUDA_R_8I, K, N, K);
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&pl.lb, CUDA_R_8I, K, M, K);
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&pl.lc, CUDA_R_32I, N, M, N);
    if (st == CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulPreference_t pref = nullptr;
        st = cublasLtMatmulPreferenceCreate(&pref);
        if (st == CUBLAS_STATUS_SUCCESS) {
            size_t wsb = kLtWsBytes;
            st = cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof(wsb));
        }
        cublasLtMatmulHeuristicResult_t res{};
        int n_ret = 0;
        if (st == CUBLAS_STATUS_SUCCESS)
            st = cublasLtMatmulAlgoGetHeuristic(ctx->lt, pl.op, pl.la, pl.lb, pl.lc, pl.lc, pref, 1, &res, &n_ret);
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (st == CUBLAS_STATUS_SUCCESS && n_ret > 0) { pl.algo = res.algo; pl.ready = true; }
    }
    if (!pl.ready) {   /* release partial descriptors; cache the failure so we never re-query a dead shape */
        if (pl.lc) cublasLtMatrixLayoutDestroy(pl.lc);
        if (pl.lb) cublasLtMatrixLayoutDestroy(pl.lb);
        if (pl.la) cublasLtMatrixLayoutDestroy(pl.la);
        if (pl.op) cublasLtMatmulDescDestroy(pl.op);
        pl.op = nullptr; pl.la = nullptr; pl.lb = nullptr; pl.lc = nullptr;
        pl.failed = true;
    }
    ctx->lt_plans.push_back(pl);   /* ownership of descriptors transfers to the cache on success */
    FunCtrlLtPlan* out = &ctx->lt_plans.back();
    return out->ready ? out : nullptr;
}

/* Launch helpers: stream-aware and cudaLaunchKernel-based (no angle-bracket device stubs; export table stays at six FDIT_API symbols). */
static void launch_convrot_scalar(const float* xrot, const int8_t* qw, const float* scale, const float* bias,
                                  float* y, int M, int N, int K, cudaStream_t stream) {
    dim3 grid((unsigned)((N + 127) / 128), (unsigned)((M + 3) / 4));
    void* ar[] = { (void*)&xrot, (void*)&qw, (void*)&scale, (void*)&bias, (void*)&y, (void*)&M, (void*)&N, (void*)&K };
    cudaLaunchKernel((const void*)k_convrot_linear_i8_f32, grid, dim3(128, 4), ar, 0u, stream);
}

/* INT8-ConvRot linear y[M,N] = sw[n]*sum_k qw[n,k]*xrot[m,k] + bias[n] on the Regular H_4^4/16-rotated activations.
 * Fast path: dynamic per-row INT8 activation quant -> cuBLASLt IMMA Tensor-Core GEMM (exact int32 accumulation)
 * -> fused FP32 dequant y = acc*sx[m]*sw[n] (+bias). Any cuBLASLt hiccup falls back to the exact scalar kernel. */
static void launch_convrot(FditQwen21FunCtrl* ctx, const float* xrot, const int8_t* qw, const float* scale,
                           const float* bias, float* y, int M, int N, int K, cudaStream_t stream) {
    if (ctx && fc_ensure_lt(ctx)) {
        if (FunCtrlLtPlan* pl = fc_lt_find_or_create_plan(ctx, M, N, K)) {
            {
                const float* q0 = xrot; int8_t* q1 = ctx->ws_qx; float* q2 = ctx->ws_sx; int q3 = K;
                void* ar[] = { &q0, &q1, &q2, &q3 };
                cudaLaunchKernel((const void*)k_quant_rows_i8_f32, dim3((unsigned)M), dim3(256), ar, 0u, stream);
            }
            int32_t alpha = 1, beta = 0;   /* R_32I scalars per CUBLAS_COMPUTE_32I desc (fdit_flux3_ops.cu pattern) */
            cublasStatus_t st = cublasLtMatmul(ctx->lt, pl->op, &alpha, qw, pl->la, ctx->ws_qx, pl->lb, &beta,
                                               ctx->ws_gi32, pl->lc, ctx->ws_gi32, pl->lc, &pl->algo,
                                               ctx->lt_ws, kLtWsBytes, stream);
            if (st == CUBLAS_STATUS_SUCCESS) {
                const int32_t* a0 = ctx->ws_gi32; float* a1 = y; const float* a2 = ctx->ws_sx;
                const float* a3 = scale; const float* a4 = bias; int a5 = M; int a6 = N;
                void* ar[] = { &a0, &a1, &a2, &a3, &a4, &a5, &a6 };
                cudaLaunchKernel((const void*)k_dequant_i32_sb_f32, grid_for((long long)M * (long long)N), dim3(256), ar, 0u, stream);
                return;
            }
            pl->ready = false; pl->failed = true;   /* stop retrying this shape; the scalar fallback below is the exact legacy path */
        }
    }
    launch_convrot_scalar(xrot, qw, scale, bias, y, M, N, K, stream);
}
static void launch_fwht(float* x, int M, int K, cudaStream_t stream) {  /* K multiple of 256 */
    void* ar[] = { (void*)&x, (void*)&K };      /* kernel signature is (x, K): M is carried by gridDim.x */
    cudaLaunchKernel((const void*)k_fwht_groups_f32, dim3((unsigned)M, (unsigned)(K / 256)), dim3(32), ar, 0u, stream);
}

static int32_t load_impl(const char* path, const FditQwen21FunCtrlConfig& cfg_in, FditQwen21FunCtrl** out_ctx) {
    try {
        FditQwen21FunCtrl* ctx = new (std::nothrow) FditQwen21FunCtrl();
        if (!ctx) return FDIT_QWEN21_FUN_CTRL_ERR_OOM;
        ctx->cfg = cfg_in;
        ctx->resident_all = (cfg_in.stream_blocks_low_vram == 0);

        if (!ctx->st.open_ro(path)) { free_internal(ctx); return FDIT_QWEN21_FUN_CTRL_ERR_IO; }
        uint64_t base_off = 0;
        if (!fdit::parse_safetensors_header_bounded(ctx->st.data, ctx->st.size, ctx->st.size, base_off, ctx->tensors)) {
            free_internal(ctx); return FDIT_QWEN21_FUN_CTRL_ERR_FORMAT;
        }
        ctx->data_base_off = base_off;

        /* Validate every required tensor key: presence, dtype, shape, exact byte extent. */
        const std::vector<ExpectedKey> keys = build_expected_keys();   /* 390 keys */
        for (const ExpectedKey& ek : keys) {
            auto it = ctx->tensors.find(ek.name);
            if (it == ctx->tensors.end()) { free_internal(ctx); return FDIT_QWEN21_FUN_CTRL_ERR_FORMAT; }
            const fdit::StTensorInfo& ti = it->second;
            if (ti.dtype != ek.dtype || ti.shape != ek.shape) { free_internal(ctx); return FDIT_QWEN21_FUN_CTRL_ERR_FORMAT; }
            const size_t esz = dtype_bytes(ti.dtype);
            if (esz == 0) { free_internal(ctx); return FDIT_QWEN21_FUN_CTRL_ERR_FORMAT; }
            long long prod = 1;
            for (int64_t d : ti.shape) prod *= d;
            if ((uint64_t)prod * esz != ti.end - ti.begin || ti.begin > ti.end ||
                base_off + ti.end > ctx->st.size) { free_internal(ctx); return FDIT_QWEN21_FUN_CTRL_ERR_FORMAT; }
        }

        /* Dequantize resident BF16 pieces -> F32 device buffers (host vector -> cudaMemcpy H2D only!). */
        std::vector<float> host_buf;
        auto dequant_to_dev = [&](const char* name, float** dst, size_t nfloat) -> int32_t {
            const void* p = map_tensor_ptr(ctx, name);
            if (!p) return FDIT_QWEN21_FUN_CTRL_INTERNAL;
            host_buf.resize(nfloat);
            const uint16_t* src16 = static_cast<const uint16_t*>(p);
            for (size_t i = 0; i < nfloat; ++i) host_buf[i] = bf16_to_f32(src16[i]);
            void* dp = nullptr;
            if (cudaMalloc(&dp, nfloat * sizeof(float)) != cudaSuccess) return FDIT_QWEN21_FUN_CTRL_ERR_OOM;
            if (cudaMemcpy(dp, host_buf.data(), nfloat * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
                cudaFree(dp); return FDIT_QWEN21_FUN_CTRL_ERR_CUDA;
            }
            *dst = static_cast<float*>(dp);
            return FDIT_QWEN21_FUN_CTRL_OK;
        };

        int32_t rc = dequant_to_dev("control_img_in.weight", &ctx->d_in_w, (size_t)kD * kInCh);
        if (rc == FDIT_QWEN21_FUN_CTRL_OK) rc = dequant_to_dev("control_img_in.bias", &ctx->d_in_b, (size_t)kD);

        if (rc == FDIT_QWEN21_FUN_CTRL_OK) {
            /* norms: single resident device buffer [16][2][kDH]; dequant via host scratch then ONE H2D copy. */
            void* dp = nullptr;
            if (cudaMalloc(&dp, 16u * 2u * kDH * sizeof(float)) != cudaSuccess) { free_internal(ctx); return FDIT_QWEN21_FUN_CTRL_ERR_OOM; }
            ctx->d_norms = static_cast<float*>(dp);
            std::vector<float> norms_host(16u * 2u * kDH);
            for (int b = 0; b < 16; ++b) {
                std::string p = "control_blocks." + std::to_string(b) + ".";
                for (int z = 0; z < 2; ++z) {
                    const char* nm = (z == 0) ? "attn.norm_q.weight" : "attn.norm_k.weight";
                    const void* sp = map_tensor_ptr(ctx, p + nm);
                    if (!sp) { free_internal(ctx); return FDIT_QWEN21_FUN_CTRL_INTERNAL; }
                    const uint16_t* s16 = static_cast<const uint16_t*>(sp);
                    for (int d = 0; d < kDH; ++d) norms_host[(size_t)(b * 2 + z) * kDH + d] = bf16_to_f32(s16[d]);
                }
            }
            if (cudaMemcpy(ctx->d_norms, norms_host.data(), norms_host.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
                free_internal(ctx); return FDIT_QWEN21_FUN_CTRL_ERR_CUDA;
            }
            /* biases: [16][after(4096)|before(4096)] f32 resident. */
            std::vector<float> bias_host(16u * kBiasPerBlock, 0.0f);
            for (int b = 0; b < 16; ++b) {
                std::string p = "control_blocks." + std::to_string(b) + ".";
                const void* ap = map_tensor_ptr(ctx, p + "after_proj.bias");
                if (!ap) { free_internal(ctx); return FDIT_QWEN21_FUN_CTRL_INTERNAL; }
                const uint16_t* a16 = static_cast<const uint16_t*>(ap);
                for (int d = 0; d < kD; ++d) bias_host[(size_t)b * kBiasPerBlock + d] = bf16_to_f32(a16[d]);
                if (b == 0) {   /* before_proj bias exists ONLY on block 0 */
                    const void* bp = map_tensor_ptr(ctx, p + "before_proj.bias");
                    if (!bp) { free_internal(ctx); return FDIT_QWEN21_FUN_CTRL_INTERNAL; }
                    const uint16_t* b16 = static_cast<const uint16_t*>(bp);
                    for (int d = 0; d < kD; ++d) bias_host[(size_t)b * kBiasPerBlock + kD + d] = bf16_to_f32(b16[d]);
                }
            }
            void* dbp = nullptr;
            if (cudaMalloc(&dbp, bias_host.size() * sizeof(float)) != cudaSuccess) { free_internal(ctx); return FDIT_QWEN21_FUN_CTRL_ERR_OOM; }
            ctx->d_biases = static_cast<float*>(dbp);
            if (cudaMemcpy(ctx->d_biases, bias_host.data(), bias_host.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
                free_internal(ctx); return FDIT_QWEN21_FUN_CTRL_ERR_CUDA;
            }
        }

        /* Arena allocation + (resident mode) load-time staging of all 16 blocks. */
        if (rc == FDIT_QWEN21_FUN_CTRL_OK) {
            if (ctx->resident_all) {
                ctx->d_block_arenas.resize(16, nullptr);
                ctx->d_block_scales.resize(16, nullptr);
                for (int b = 0; b < 16 && rc == FDIT_QWEN21_FUN_CTRL_OK; ++b) {
                    void* aw = nullptr; void* as = nullptr;
                    if (cudaMalloc(&aw, kArenaWBytes) != cudaSuccess) { rc = FDIT_QWEN21_FUN_CTRL_ERR_OOM; break; }
                    ctx->d_block_arenas[b] = static_cast<int8_t*>(aw);   /* recorded BEFORE second alloc: no leak on OOM */
                    if (cudaMalloc(&as, kScaleFloats * sizeof(float)) != cudaSuccess) { rc = FDIT_QWEN21_FUN_CTRL_ERR_OOM; break; }
                    ctx->d_block_scales[b] = static_cast<float*>(as);
                    rc = stage_block_weights(ctx, b, ctx->d_block_arenas[b], ctx->d_block_scales[b], nullptr, true);
                }
            } else {
                void* aw = nullptr; void* as = nullptr;
                if (cudaMalloc(&aw, kArenaWBytes) != cudaSuccess) {
                    rc = FDIT_QWEN21_FUN_CTRL_ERR_OOM;
                } else {
                    ctx->d_arena = static_cast<int8_t*>(aw);   /* recorded before second alloc: no leak on OOM */
                    if (cudaMalloc(&as, kScaleFloats * sizeof(float)) != cudaSuccess) rc = FDIT_QWEN21_FUN_CTRL_ERR_OOM;
                    else ctx->d_arena_sc = static_cast<float*>(as);
                }
            }
        }

        if (rc != FDIT_QWEN21_FUN_CTRL_OK) { free_internal(ctx); return rc; }
        *out_ctx = ctx;
        return FDIT_QWEN21_FUN_CTRL_OK;
    } catch (const std::bad_alloc&) {
        return FDIT_QWEN21_FUN_CTRL_ERR_OOM;
    } catch (...) {
        return FDIT_QWEN21_FUN_CTRL_INTERNAL;
    }
}

/* ============================== Exported C API (exactly six FDIT_API symbols) ============================== */

FDIT_API void fdit_qwen21_fun_ctrl_default_config(FditQwen21FunCtrlConfig* cfg) {
    if (!cfg) return;   /* NULL-safe no-op */
    cfg->stream_blocks_low_vram = 1;   /* default: ~420 MiB VRAM streaming budget */
    cfg->strength = 1.0f;
    cfg->start_percent = 0.0f;
    cfg->end_percent = 0.85f;
    for (int i = 0; i < 4; ++i) cfg->reserved[i] = 0.0f;
}

FDIT_API int32_t fdit_qwen21_fun_ctrl_load(const char* safetensors_path,
                                           const FditQwen21FunCtrlConfig* cfg,
                                           FditQwen21FunCtrl** out_ctx) {
    if (!safetensors_path || !safetensors_path[0] || !out_ctx) return FDIT_QWEN21_FUN_CTRL_ERR_ARG;
    FditQwen21FunCtrlConfig c;
    fdit_qwen21_fun_ctrl_default_config(&c);          /* cfg nullable -> defaults */
    if (cfg) c = *cfg;
    if (c.stream_blocks_low_vram != 0 && c.stream_blocks_low_vram != 1) return FDIT_QWEN21_FUN_CTRL_ERR_ARG;
    if (!std::isfinite(c.strength) || !std::isfinite(c.start_percent) || !std::isfinite(c.end_percent))
        return FDIT_QWEN21_FUN_CTRL_ERR_ARG;
    if (c.start_percent > c.end_percent) return FDIT_QWEN21_FUN_CTRL_ERR_ARG;
    return load_impl(safetensors_path, c, out_ctx);
}

FDIT_API void fdit_qwen21_fun_ctrl_free(FditQwen21FunCtrl* ctx) {
    free_internal(ctx);   /* NULL-safe; releases every device/host resource on all paths */
}

FDIT_API int32_t fdit_qwen21_fun_ctrl_prepare_inpaint_image_f32(
    const float* src_rgb_hwc_dev, const float* mask_hw_dev, int width, int height,
    float* out_inpaint_rgb_hwc_dev, float* out_keep_lat_dev, int h_lat, int w_lat, cudaStream_t stream) {
    if (!src_rgb_hwc_dev || !mask_hw_dev || !out_inpaint_rgb_hwc_dev || !out_keep_lat_dev) return FDIT_QWEN21_FUN_CTRL_ERR_ARG;
    if (width <= 0 || height <= 0 || h_lat <= 0 || w_lat <= 0) return FDIT_QWEN21_FUN_CTRL_ERR_ARG;
    const long long total = (long long)width * height + (long long)h_lat * w_lat;
    {   /* cudaLaunchKernel: no angle-bracket device stubs; export table stays at six FDIT_API symbols */
        const float* a0 = src_rgb_hwc_dev; const float* a1 = mask_hw_dev;
        float* a2 = out_inpaint_rgb_hwc_dev; float* a3 = out_keep_lat_dev;
        int a4 = width; int a5 = height; int a6 = h_lat; int a7 = w_lat;
        void* ar[] = { &a0, &a1, &a2, &a3, &a4, &a5, &a6, &a7 };
        cudaLaunchKernel((const void*)k_prepare_inpaint_f32, grid_for(total), dim3(256), ar, 0u, stream);
    }
    return cudaGetLastError() == cudaSuccess ? FDIT_QWEN21_FUN_CTRL_OK : FDIT_QWEN21_FUN_CTRL_ERR_CUDA;
}

FDIT_API int32_t fdit_qwen21_fun_ctrl_pack_129_f32(const float* control_64chw_dev, const float* keep_1hw_dev,
                                                   const float* inpaint_64chw_dev, int h_lat, int w_lat,
                                                   float* out_129chw_dev, cudaStream_t stream) {
    if (!keep_1hw_dev || !inpaint_64chw_dev || !out_129chw_dev) return FDIT_QWEN21_FUN_CTRL_ERR_ARG;
    if (h_lat <= 0 || w_lat <= 0) return FDIT_QWEN21_FUN_CTRL_ERR_ARG;
    const long long total = 129ll * (long long)h_lat * w_lat;
    {   /* cudaLaunchKernel: no angle-bracket device stubs; export table stays at six FDIT_API symbols */
        const float* c0 = control_64chw_dev /* nullable yields zeros */; const float* c1 = keep_1hw_dev;
        const float* c2 = inpaint_64chw_dev; float* c3 = out_129chw_dev; int c4 = h_lat; int c5 = w_lat;
        void* ar[] = { &c0, &c1, &c2, &c3, &c4, &c5 };
        cudaLaunchKernel((const void*)k_pack_129_f32, grid_for(total), dim3(256), ar, 0u, stream);
    }
    return cudaGetLastError() == cudaSuccess ? FDIT_QWEN21_FUN_CTRL_OK : FDIT_QWEN21_FUN_CTRL_ERR_CUDA;
}

FDIT_API int32_t fdit_qwen21_fun_ctrl_step_block_f32(
    FditQwen21FunCtrl* ctx, int base_block_idx, float sigma, float sigma_low, float sigma_high,
    const float* x_pristine_dev, const float* control_129_tok_dev, const float* mod_rows_dev, const float* pe_rope_dev,
    int total_len, int prefix_len, float* c_state_dev, float* x_inout_dev, cudaStream_t stream) {
    if (!ctx || !x_pristine_dev || !control_129_tok_dev || !mod_rows_dev || !pe_rope_dev || !c_state_dev || !x_inout_dev)
        return FDIT_QWEN21_FUN_CTRL_ERR_ARG;
    if (total_len <= 0 || total_len > (1 << 20) || prefix_len < 0 || prefix_len > total_len) return FDIT_QWEN21_FUN_CTRL_ERR_ARG;
    if (base_block_idx < 0 || base_block_idx > 31) return FDIT_QWEN21_FUN_CTRL_ERR_ARG;
    if (std::isnan(sigma) || std::isnan(sigma_low) || std::isnan(sigma_high)) return FDIT_QWEN21_FUN_CTRL_ERR_ARG;
    if (!(sigma_low <= sigma_high)) return FDIT_QWEN21_FUN_CTRL_ERR_ARG;

    /* Odd base blocks are EXACT bit-preserving no-ops (injection happens ONLY on even {0,2,...,30}). */
    if ((base_block_idx & 1) != 0) return FDIT_QWEN21_FUN_CTRL_OK;
    const int b = base_block_idx / 2;                       /* control block idx in {0..15} */
    /* sigma gating window [sigma_low, sigma_high] inclusive; outside -> exact bit-preserving no-op. */
    if (sigma < sigma_low || sigma > sigma_high) return FDIT_QWEN21_FUN_CTRL_OK;

    const int T = total_len;
    const long long TD = (long long)T * kD;
    const bool legacy = fc_legacy_mode();   /* dynamic per-call opt-out — read EVERY call, never cached in a static bool */

    int32_t rc = ensure_workspace(ctx, T);
    if (rc != FDIT_QWEN21_FUN_CTRL_OK) return rc;

    /* Stage this block's INT8-ConvRot weights into the arena set (~240 MiB shared in streaming mode). */
    int8_t* aw = nullptr; float* asc = nullptr;
    if (ctx->resident_all) { aw = ctx->d_block_arenas[b]; asc = ctx->d_block_scales[b]; }
    else {
        aw = ctx->d_arena; asc = ctx->d_arena_sc;
        rc = stage_block_weights(ctx, b, aw, asc, stream, false);   /* async H2D from persistent mmap on `stream` */
        if (rc != FDIT_QWEN21_FUN_CTRL_OK) return rc;
    }
    const float* nq   = ctx->d_norms + (size_t)(b * 2) * kDH;
    const float* nk   = ctx->d_norms + (size_t)(b * 2 + 1) * kDH;
    const float* aft_b = ctx->d_biases + (size_t)b * kBiasPerBlock;          /* after_proj bias slot */
    const float* bef_b = ctx->d_biases + (size_t)b * kBiasPerBlock + kD;     /* before_proj bias slot (b==0 only) */

    /* ---- Block 0 seeding: control_img_in(129 to 4096)+bias, before_proj INT8-ConvRot(+bias), then += x_pristine ---- */
    if (b == 0) {
        if (prefix_len > 0) {   /* conditioning-prefix rows carry no control_img_in signal: exact zeros */
            if (cudaMemsetAsync(c_state_dev, 0, (size_t)prefix_len * kD * sizeof(float), stream) != cudaSuccess)
                return FDIT_QWEN21_FUN_CTRL_ERR_CUDA;
        }
        if (T > prefix_len) {   /* gemm_bias covers ONLY [prefix_len, T): mutating prefix tokens cannot affect outputs */
            {   /* cudaLaunchKernel: keeps the export table at exactly six FDIT_API symbols */
                const float* xt = control_129_tok_dev + (long long)prefix_len * kInCh;
                const float* wg = ctx->d_in_w; const float* bs = ctx->d_in_b; float* yy = c_state_dev + (long long)prefix_len * kD;
                int M_ = T - prefix_len; int N_ = kD; int K_ = kInCh;
                void* ar[] = { &xt, &wg, &bs, &yy, &M_, &N_, &K_ };
                if (legacy) {
                    cudaLaunchKernel((const void*)k_gemm_bias_f32, dim3((unsigned)((kD + 127) / 128), (unsigned)((M_ + 3) / 4)), dim3(128, 4), ar, 0u, stream);
                } else if (M_ < 64) {   /* Pure-PTX TF32 32x64x16 tile when M<64 */
                    cudaLaunchKernel((const void*)k_gemm_bias_tf32_sol_small, dim3((unsigned)((kD + 63) / 64), (unsigned)((M_ + 31) / 32)), dim3(64), ar, 0u, stream);
                } else {                /* Pure-PTX TF32 64x128x16 tile */
                    cudaLaunchKernel((const void*)k_gemm_bias_tf32_sol, dim3((unsigned)((kD + 127) / 128), (unsigned)((M_ + 63) / 64)), dim3(128), ar, 0u, stream);
                }
            }
        }
        launch_fwht(c_state_dev, T, kD, stream);                            /* rotate for before_proj ConvRot */
        launch_convrot(ctx, c_state_dev, aw + kSlotOff[S_BEFORE], asc + kScaleOff[S_BEFORE], bef_b, ctx->ws_ca, T, kD, kD, stream);
        if (cudaMemcpyAsync(c_state_dev, ctx->ws_ca, TD * sizeof(float), cudaMemcpyDeviceToDevice, stream) != cudaSuccess)
            return FDIT_QWEN21_FUN_CTRL_ERR_CUDA;
        {
            float* dst = c_state_dev; const float* srcp = x_pristine_dev; float st1 = 1.0f; long long tot1 = TD;
            void* ar[] = { &dst, &srcp, &st1, &tot1 };
            if (legacy) cudaLaunchKernel((const void*)k_scaled_add_f32, grid_for(TD), dim3(256), ar, 0u, stream);
            else        cudaLaunchKernel((const void*)k_scaled_add_sol, grid_for(TD), dim3(256), ar, 0u, stream);
        }
    }

    /* AdaLN msa: LayerNorm*(1+scale)+shift from mod_rows chunks [shift_msa|scale_msa|gate_msa|shift_mlp|scale_mlp|gate_mlp]. */
    {   /* cudaLaunchKernel everywhere: no angle-bracket device stubs; export table stays at six FDIT_API symbols */
        const float* ci = c_state_dev; const float* md = mod_rows_dev; float* o = ctx->ws_cmod; int D_ = kD; int rs_ = 6 * kD; int os_ = 0; int oc_ = kD;
        void* ar[] = { &ci, &md, &o, &D_, &rs_, &os_, &oc_ };
        if (legacy) cudaLaunchKernel((const void*)k_ln_modulate_f32, dim3((unsigned)T), dim3(256), ar, 0u, stream);
        else        cudaLaunchKernel((const void*)k_ln_modulate_sol, dim3((unsigned)T), dim3(256), ar, 0u, stream);
    }
    launch_fwht(ctx->ws_cmod, T, kD, stream);
    launch_convrot(ctx, ctx->ws_cmod, aw + kSlotOff[S_Q], asc + kScaleOff[S_Q], nullptr, ctx->ws_q, T, kD, kD, stream);
    launch_convrot(ctx, ctx->ws_cmod, aw + kSlotOff[S_K], asc + kScaleOff[S_K], nullptr, ctx->ws_k, T, kD, kD, stream);
    launch_convrot(ctx, ctx->ws_cmod, aw + kSlotOff[S_V], asc + kScaleOff[S_V], nullptr, ctx->ws_v, T, kD, kD, stream);
    /* QK-RMSNorm (per-head norm_q/norm_k [128]) then consecutive-pair RoPE (shared across 32 heads). */
    {
        float* xq = ctx->ws_q; const float* wq = nq;
        void* ar[] = { &xq, &wq };
        cudaLaunchKernel((const void*)k_rmsnorm_heads_f32, dim3((unsigned)(T * kHeads)), dim3(kDH), ar, 0u, stream);
        float* xk = ctx->ws_k; const float* wk = nk;
        void* ar2[] = { &xk, &wk };
        cudaLaunchKernel((const void*)k_rmsnorm_heads_f32, dim3((unsigned)(T * kHeads)), dim3(kDH), ar2, 0u, stream);
        float* qr = ctx->ws_q; float* kr = ctx->ws_k; const float* rp = pe_rope_dev; int tt = T;
        void* ar3[] = { &qr, &kr, &rp, &tt };
        cudaLaunchKernel((const void*)k_rope_apply_f32, grid_for((long long)T * kHeads * (kDH / 2)), dim3(256), ar3, 0u, stream);
    }

    /* Full self-attention over all control tokens: o_proj INT8-ConvRot then c += tanh(gate_msa)*attn_proj. */
    {
        const float* q_ = ctx->ws_q; const float* kb_ = ctx->ws_k; const float* vb_ = ctx->ws_v; float* ao_ = ctx->ws_attn; float* sc_ = ctx->ws_scores; int T_ = T; int PL_ = prefix_len;
        void* ar[] = { &q_, &kb_, &vb_, &ao_, &sc_, &T_, &PL_ };
        if (legacy) {
            cudaLaunchKernel((const void*)k_attention_f32, dim3((unsigned)T), dim3(kDH), ar, 0u, stream);
        } else {   /* FA2: grid ((T+31)/32, kHeads) head+tile parallelism, block 64 (2 warps x 16 query rows), Bc=32 */
            cudaLaunchKernel((const void*)k_attention_tf32_fa2_sol, dim3((unsigned)((T + 31) / 32), (unsigned)kHeads), dim3(64), ar, 0u, stream);
        }
    }
    launch_fwht(ctx->ws_attn, T, kD, stream);
    launch_convrot(ctx, ctx->ws_attn, aw + kSlotOff[S_O], asc + kScaleOff[S_O], nullptr, ctx->ws_swiglu /* attn_proj scratch */, T, kD, kD, stream);
    if (cudaMemcpyAsync(ctx->ws_ca /* c base copy */, c_state_dev, TD * sizeof(float), cudaMemcpyDeviceToDevice, stream) != cudaSuccess)
        return FDIT_QWEN21_FUN_CTRL_ERR_CUDA;
    {   /* residual direction fixed: c_new = c + tanh(gate_msa)*attn_proj (gated addend is the BRANCH) */
        float* dst = ctx->ws_ca; const float* br = ctx->ws_swiglu; const float* mb = mod_rows_dev + 2 * kD; int rs = 6 * kD; int TT = T;
        void* ar[] = { &dst, &br, &mb, &rs, &TT };
        if (legacy) cudaLaunchKernel((const void*)k_gate_tanh_add_f32, grid_for(TD), dim3(256), ar, 0u, stream);
        else        cudaLaunchKernel((const void*)k_gate_tanh_add_sol, grid_for(TD), dim3(256), ar, 0u, stream);
    }
    /* MLP: LN+modulate then gate_up INT8-ConvRot then SwiGLU(12288) then out INT8-ConvRot then c += tanh(gate_mlp)*mlp_proj. */
    {
        const float* ci = ctx->ws_ca; const float* md = mod_rows_dev; float* o = ctx->ws_cmod; int D_ = kD; int rs_ = 6 * kD; int os_ = 3 * kD; int oc_ = 4 * kD;
        void* ar[] = { &ci, &md, &o, &D_, &rs_, &os_, &oc_ };
        if (legacy) cudaLaunchKernel((const void*)k_ln_modulate_f32, dim3((unsigned)T), dim3(256), ar, 0u, stream);
        else        cudaLaunchKernel((const void*)k_ln_modulate_sol, dim3((unsigned)T), dim3(256), ar, 0u, stream);
    }
    launch_fwht(ctx->ws_cmod, T, kD, stream);
    launch_convrot(ctx, ctx->ws_cmod, aw + kSlotOff[S_GU], asc + kScaleOff[S_GU], nullptr, ctx->ws_gu, T, kGUN, kD, stream);
    {
        const float* gu = ctx->ws_gu; float* sw = ctx->ws_swiglu /* reuse: attn proj consumed */; int TT = T;
        void* ar[] = { &gu, &sw, &TT };
        if (legacy) cudaLaunchKernel((const void*)k_swiglu_f32, grid_for((long long)T * kMLP), dim3(256), ar, 0u, stream);
        else        cudaLaunchKernel((const void*)k_swiglu_sol, grid_for((long long)T * kMLP), dim3(256), ar, 0u, stream);
    }
    launch_fwht(ctx->ws_swiglu, T, kMLP, stream);
    launch_convrot(ctx, ctx->ws_swiglu, aw + kSlotOff[S_OUT], asc + kScaleOff[S_OUT], nullptr, ctx->ws_cb /* mlp proj */, T, kD, kMLP, stream);
    {   /* final c_new accumulated in ws_ca; committed BEFORE any rotation (never mutate committed state) */
        float* dst = ctx->ws_ca; const float* br = ctx->ws_cb; const float* mb = mod_rows_dev + 5 * kD; int rs = 6 * kD; int TT = T;
        void* ar[] = { &dst, &br, &mb, &rs, &TT };
        if (legacy) cudaLaunchKernel((const void*)k_gate_tanh_add_f32, grid_for(TD), dim3(256), ar, 0u, stream);
        else        cudaLaunchKernel((const void*)k_gate_tanh_add_sol, grid_for(TD), dim3(256), ar, 0u, stream);
    }
    if (cudaMemcpyAsync(c_state_dev, ctx->ws_ca, TD * sizeof(float), cudaMemcpyDeviceToDevice, stream) != cudaSuccess)
        return FDIT_QWEN21_FUN_CTRL_ERR_CUDA;
    /* after_proj INT8-ConvRot(+bias) on rotated COPY of c_new; inject x_inout += strength * after_proj(c_new). */
    if (cudaMemcpyAsync(ctx->ws_rot, ctx->ws_ca, TD * sizeof(float), cudaMemcpyDeviceToDevice, stream) != cudaSuccess)
        return FDIT_QWEN21_FUN_CTRL_ERR_CUDA;
    launch_fwht(ctx->ws_rot, T, kD, stream);
    launch_convrot(ctx, ctx->ws_rot, aw + kSlotOff[S_AFTER], asc + kScaleOff[S_AFTER], aft_b, ctx->ws_out, T, kD, kD, stream);
    {
        float* dst = x_inout_dev; const float* srcp = ctx->ws_out; float st = ctx->cfg.strength; long long tot = TD;
        void* ar[] = { &dst, &srcp, &st, &tot };
        if (legacy) cudaLaunchKernel((const void*)k_scaled_add_f32, grid_for(TD), dim3(256), ar, 0u, stream);
        else        cudaLaunchKernel((const void*)k_scaled_add_sol, grid_for(TD), dim3(256), ar, 0u, stream);
    }

    return cudaGetLastError() == cudaSuccess ? FDIT_QWEN21_FUN_CTRL_OK : FDIT_QWEN21_FUN_CTRL_ERR_CUDA;
}
