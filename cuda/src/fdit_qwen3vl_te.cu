/*
 * Ferrite-DiT FD-Q21-W4 — Pure-CUDA Qwen3-VL-8B Vision-Language Multi-Ref Text Encoder.
 *
 * Zero Python / PyTorch / ComfyUI / llama.dll. The qwen3vl_8b_int8_convrot.safetensors checkpoint is
 * memory-mapped read-only (fdit_safetensors.hpp) and streamed layer-by-layer through a pinned ring
 * (< 450 MiB peak VRAM at stream_llm_layers=1). The 27-layer BF16 ViT (~1.1 GiB) is uploaded lazily
 * on the first vision encode and released again when offload_vit_after_encode=1 (default).
 *
 * Execution plan per encode:
 *   1. Host preprocess of every reference image: bilinear resize to a 32-multiple resolution,
 *      (x-0.5)/0.5 -> [-1,+1], T=2 frame duplication, 2x2 merge-block patch reorder
 *      [gh/2, gw/2, 2(ty), 2(tx), 3(c), 2(t), 16(ky), 16(kx)] == patch_embed.proj Linear(1536->1152).
 *      Device-resident ref images are staged D2H first - host vectors are NEVER handed to a kernel.
 *   2. Interleaved 3-axis M-RoPE positions via the shared core builder (text (p,p,p); image spans
 *      T=start+off, H=start+off+row, W=start+off+col, off += max(gh/2,gw/2)-(end-start)).
 *   3. ViT (once per encode with refs): patch_embed + bilinear-interpolated pos_embed [48x48 -> grid]
 *      added in merge-block order, 2D split-half ViT RoPE (dim=36, theta=10000, 18 freqs/axis),
 *      27 blocks of LN(1e-6) -> fused qkv[3456,1152] -> RoPE -> bidirectional SDPA (16x72) -> proj+res,
 *      LN -> fc1[4304,1152] -> GELU(tanh) -> fc2[1152,4304] -> res. At layers {8,16,24} the POST-shuffle
 *      deepstack mergers run LayerNorm(4608,1e-6) -> fc1[4608,4608] -> GELU(exact) -> fc2[4096,4608];
 *      after layer 26 the main merger runs PRE-shuffle LayerNorm(1152,1e-6) BEFORE reshape [-1,4608]
 *      -> fc1 -> GELU(exact) -> fc2 -> merged [N_img_tokens, 4096]. Merge-block storage order makes the
 *      post-shuffle grouping a contiguous row view (no extra shuffle pass).
 *   4. LLM trunk: CPU-mmap INT8 rowwise embed_tokens dequantized on host; DeepStack residual injection
 *      right after layers {0,1,2} at visual positions; per layer RMSNorm(1e-6) -> INT8-ConvRot linears
 *      (dequantized rowwise-symmetric to BF16 in-register scratch; FWHT rotation is norm-preserving so
 *      the dequant path is rotation-invariant) -> per-head QK RMSNorm + interleaved M-RoPE (theta=5e6,
 *      pair p axis = p<60 ? p%3 : T) -> causal GQA attention (32Q/8KV x 128). Layer-35 output is taken
 *      BEFORE model.norm (layer_norm_hidden_state=False; lm_head skipped entirely).
 *   5. Output slicing: strip everything before the second <|im_start|> (151644); when keep_vision_tokens==0
 *      drop image-token spans and record each dropped image's surviving index in out_meta->image_slots[].
 *      Gather survives to caller-owned DEVICE f32 buffer [out_seq_len, 4096].
 *
 * Hygiene: every __global__ is `static` and lives OUTSIDE the anonymous namespace; every helper is static;
 * nm -g exposes exactly the 5 FDIT_API exports. STACK:0 LOCAL:0 oriented kernels (smem tiling only, no
 * large local arrays). Every cudaMemcpy byte count is an explicit element-count * sizeof(T). All device
 * buffers are cudaMalloc'd and owned by the context; fdit_qwen3vl_te_free() releases to 0 B VRAM on every
 * path (success or error).
 */

#include "ferrite_dit_api.h" /* FDIT_API visibility convention only (no symbols consumed from it here!) */
#include "fdit_qwen3vl_te.h"
#include "fdit_safetensors.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <memory>
#include <new>
#include <string>
#include <unordered_map>
#include <vector>

/* ---- Architecture constants (tensor-exact against qwen3vl_8b_int8_convrot.safetensors) ---- */
namespace {

constexpr int    kVitDepth        = FDIT_QWEN3VL_TE_VIT_DEPTH;   /* 27 */
constexpr int    kVitHidden       = 1152;
constexpr int    kVitIntermediate = 4304;
constexpr int    kVitHeads        = 16;
constexpr int    kVitHeadDim      = 72;                          /* 1152 / 16 */
constexpr int    kVitQkvDim       = 3 * kVitHidden;              /* 3456 */
constexpr int    kMergerInner     = 4 * kVitHidden;              /* 4608 */
constexpr int    kLlmLayers       = FDIT_QWEN3VL_TE_LLM_NUM_LAYERS; /* 36 */
constexpr int    kHidden          = FDIT_QWEN3VL_TE_HIDDEN_DIM;  /* 4096 */
constexpr int    kMlp             = 12288;
constexpr int    kQHeads          = 32;
constexpr int    kKVHeads         = 8;
constexpr int    kHeadDim         = 128;                         /* 32*128 == 4096 */
constexpr int    kMaxSeq          = 8192;
constexpr float  kRmsEps          = 1e-6f;
constexpr float  kLnEps           = 1e-6f;                       /* ViT LayerNorm eps */
constexpr double kRopeThetaLlm    = 5000000.0;                   /* contract: rope_theta=5e6 */
constexpr double kVitRopeTheta    = 10000.0;                     /* ViT 2D split-half RoPE theta */
constexpr int    kDeepstackIdx[3] = {8, 16, 24};                 /* deepstack_visual_indexes */

/* Deepstack merger indices live at ViT block outputs {8,16,24}; main merger consumes block-26 output. */

static inline size_t align_up_256(size_t v) { return (v + 255u) & ~size_t(255u); }

/* ---- Portable CPU float conversion helpers (zero GNU builtins, MSVC + GCC safe) ---- */

static __host__ __device__ inline uint16_t qv_f32_to_bf16_rn_host(float x) {
    uint32_t u = 0;
    memcpy(&u, &x, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u); /* quiet NaN */
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t rounding_bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

static __host__ __device__ inline __nv_bfloat16 qv_f32_to_bf16_host(float x) {
    const uint16_t b = qv_f32_to_bf16_rn_host(x);
    return __ushort_as_bfloat16(b);
}

static __host__ __device__ inline float qv_bf16_to_f32(__nv_bfloat16 b) { return __bfloat162float(b); }

static inline size_t qv_dtype_elem_bytes(const std::string& dtype) {
    if (dtype == "F32" || dtype == "I32" || dtype == "U32") return 4u;
    if (dtype == "BF16" || dtype == "F16" || dtype == "I16" || dtype == "U16") return 2u;
    if (dtype == "I8" || dtype == "U8" || dtype == "F8_E4M3" || dtype == "F8_E5M2") return 1u;
    return 0u;
}

/* ---- M-RoPE core builder (shared by the public export and encode_tokens_f32) ----
 * out layout: axis-major [3*S]: pos[axis*S + s]. Text token: (p,p,p) with p a running counter that
 * advances once per token. An image run [s,e) of FDIT_QWEN3VL_TE_IMAGE_TOKEN_ID with merged grid
 * (gh,gw) requires e-s == gh*gw and receives T=start+off, H=start+off+row, W=start+off+col over
 * row-major (row,col); afterwards off += max(gh/2, gw/2) - (end-start). Returns 0 or negative status. */
static int32_t qv_build_mrope_core(
    const int32_t* ids, int S,
    const int* gh, const int* gw, int num_imgs,
    int32_t* out)
{
    if (!ids || !out || S < 0) return -1;
    if ((gh == nullptr) != (gw == nullptr)) return -1;
    if (num_imgs < 0) return -1;
    if (num_imgs > 0 && (gh == nullptr || gw == nullptr)) return -1;

    long long cur = 0;   /* running text position counter (advances once per token, incl. image tokens) */
    long long off = 0;   /* per-image accumulated M-RoPE offset */
    int img = 0;
    for (int s = 0; s < S; ++s) {
        if (ids[s] == FDIT_QWEN3VL_TE_IMAGE_TOKEN_ID) {
            int e = s;
            while (e < S && ids[e] == FDIT_QWEN3VL_TE_IMAGE_TOKEN_ID) ++e;
            if (img >= num_imgs) return -9;               /* more image runs than grids provided */
            const int G = gh[img], W = gw[img];
            if (G <= 0 || W <= 0) return -9;              /* bad grid entry */
            const long long L = static_cast<long long>(e - s);
            if (L != static_cast<long long>(G) * static_cast<long long>(W)) return -9; /* span/grid mismatch */
            const long long start = cur;                  /* invariant: cur == s at every token boundary */
            for (int j = s; j < e; ++j) {
                const long long local = j - s;
                const long long row = local / W;
                const long long col = local % W;
                out[0 * S + j] = static_cast<int32_t>(start + off);
                out[1 * S + j] = static_cast<int32_t>(start + off + row);
                out[2 * S + j] = static_cast<int32_t>(start + off + col);
            }
            cur = e;                                       /* image tokens consume positions too */
            /* Contract advance rule on MERGED grid dims (gh,gw are already post spatial_merge):
             * do NOT halve a second time -> off += max(gh,gw) - (end-start). */
            off += std::max(G, W) - static_cast<int32_t>(L);
            ++img;
            s = e - 1;                                     /* skip consumed run members */
        } else {
            /* Text tokens carry the accumulated image offset so trailing text stays aligned with the
             * shifted image coordinate space: p = running counter + off. */
            const int32_t p = static_cast<int32_t>(cur + off);
            out[0 * S + s] = p;
            out[1 * S + s] = p;
            out[2 * S + s] = p;
            ++cur;
        }
    }
    if (img != num_imgs) return -9;                        /* fewer image runs than grids provided */
    return 0;
}

/* Detect runs of consecutive FDIT_QWEN3VL_TE_IMAGE_TOKEN_ID in [0,S). */
static void qv_scan_image_spans(const int32_t* ids, int S, std::vector<std::pair<int,int>>& spans) {
    spans.clear();
    int s = 0;
    while (s < S) {
        if (ids[s] == FDIT_QWEN3VL_TE_IMAGE_TOKEN_ID) {
            int e = s;
            while (e < S && ids[e] == FDIT_QWEN3VL_TE_IMAGE_TOKEN_ID) ++e;
            spans.emplace_back(s, e);
            s = e;
        } else {
            ++s;
        }
    }
}

/* Index of the second occurrence of tok_id, or -1 when the sequence holds fewer than two. */
static int qv_find_second_im_start(const int32_t* ids, int S) {
    int seen = 0;
    for (int s = 0; s < S; ++s) {
        if (ids[s] == FDIT_QWEN3VL_TE_IM_START_TOKEN_ID) {
            if (++seen == 2) return s;
        }
    }
    return -1;
}

/* Bilinear resize of one RGB [0,1] HWC image to (dst_w,dst_h), align_corners=false semantics. */
static void qv_resize_bilinear_rgb(
    const float* src, int sw, int sh, float* dst, int dw, int dh)
{
    for (int y = 0; y < dh; ++y) {
        float fy = (static_cast<float>(y) + 0.5f) * static_cast<float>(sh) / static_cast<float>(dh) - 0.5f;
        fy = fminf(fmaxf(fy, 0.0f), static_cast<float>(sh - 1));
        int y0 = static_cast<int>(floorf(fy));
        int y1 = std::min(y0 + 1, sh - 1);
        const float wy = fy - static_cast<float>(y0);
        for (int x = 0; x < dw; ++x) {
            float fx = (static_cast<float>(x) + 0.5f) * static_cast<float>(sw) / static_cast<float>(dw) - 0.5f;
            fx = fminf(fmaxf(fx, 0.0f), static_cast<float>(sw - 1));
            int x0 = static_cast<int>(floorf(fx));
            int x1 = std::min(x0 + 1, sw - 1);
            const float wx = fx - static_cast<float>(x0);
            for (int c = 0; c < 3; ++c) {
                const float a = src[(static_cast<size_t>(y0) * sw + x0) * 3u + c];
                const float b = src[(static_cast<size_t>(y0) * sw + x1) * 3u + c];
                const float cc = src[(static_cast<size_t>(y1) * sw + x0) * 3u + c];
                const float d = src[(static_cast<size_t>(y1) * sw + x1) * 3u + c];
                const float top = a + (b - a) * wx;
                const float bot = cc + (d - cc) * wx;
                dst[(static_cast<size_t>(y) * dw + x) * 3u + c] = top + (bot - top) * wy; /* already [0,1]-ish */
            }
        }
    }
}

/* ---- Context: opaque FditQwen3VlTe handle ---- */
} /* anonymous namespace */

/* ---- Context: opaque FditQwen3VlTe handle ---- */
struct FditQwen3VlTe {
    fdit::MappedFile mmap_file;
    uint64_t data_base_off = 0;
    std::unordered_map<std::string, fdit::StTensorInfo> tmap;
    FditQwen3VlTeConfig cfg{};

    /* ViT weight keys resolved once at load (all BF16, mmap-resident). */
    bool vit_ready = false;

    /* Device arena (released to 0 B on free / offload paths). */
    void* d_vit_arena = nullptr;          /* BF16 ViT weights (~1.1 GiB) */
    size_t d_vit_arena_bytes = 0;
    void* d_stream_buf = nullptr;         /* one streamed INT8 LLM layer (BF16 dequant scratch) */
    size_t d_stream_buf_bytes = 0;
    void* d_scratch = nullptr;            /* activations + attention workspace */
    size_t d_scratch_bytes = 0;
    int   d_scratch_seq_cap = 0;
    int*  d_mrope_pos = nullptr;          /* [3*kMaxSeq] interleaved M-RoPE positions (int32) */

    /* INT8 linear streaming pair (stream_llm_layers slots of depth 1 by default): */
    int8_t*       d_w_i8   = nullptr;     /* max single linear INT8 weight staging (<= 50 MiB) */
    __nv_bfloat16* d_w_bf16 = nullptr;    /* dequantized BF16 weight scratch (<= 100 MiB) */
    size_t        d_w_i8_bytes = 0;
    size_t        d_w_bf16_bytes = 0;

    /* Per-encode index buffers (gather / deepstack visual positions). */
    int* d_idx_dev = nullptr;
    int d_idx_cap = 0;               /* element capacity of d_idx_dev (grown when S increases) */
    int* d_visual_pos_dev = nullptr;
    float* d_scale_dev = nullptr;         /* [16384] INT8 rowwise scale staging (max N = 12288) */

    /* ViT arena layout: tensor key -> byte offset inside d_vit_arena (rebuilt ptr map w/o realloc). */
    std::unordered_map<std::string, size_t> d_vit_offs;
};

namespace {

static void qv_free_all_device(FditQwen3VlTe* te) {
    if (te->d_vit_arena)       { cudaFree(te->d_vit_arena);        te->d_vit_arena = nullptr; }
    if (te->d_stream_buf)      { cudaFree(te->d_stream_buf);       te->d_stream_buf = nullptr; }
    if (te->d_scratch)         { cudaFree(te->d_scratch);          te->d_scratch = nullptr; }
    if (te->d_mrope_pos)       { cudaFree(te->d_mrope_pos);        te->d_mrope_pos = nullptr; }
    if (te->d_w_i8)            { cudaFree(te->d_w_i8);             te->d_w_i8 = nullptr; }
    if (te->d_w_bf16)          { cudaFree(te->d_w_bf16);           te->d_w_bf16 = nullptr; }
    if (te->d_idx_dev)         { cudaFree(te->d_idx_dev);          te->d_idx_dev = nullptr; }
    if (te->d_visual_pos_dev)  { cudaFree(te->d_visual_pos_dev);   te->d_visual_pos_dev = nullptr; }
    if (te->d_scale_dev)       { cudaFree(te->d_scale_dev);        te->d_scale_dev = nullptr; }
    te->d_idx_cap = 0;
    te->d_scratch_bytes = 0;
    te->d_vit_arena_bytes = 0;
    te->d_stream_buf_bytes = 0;
    te->d_w_i8_bytes = 0;
    te->d_w_bf16_bytes = 0;
    te->vit_ready = false;
}

} /* anonymous namespace */

namespace {

static const uint8_t* qv_tensor_ptr(const FditQwen3VlTe* te, const fdit::StTensorInfo& info) {
    return te->mmap_file.data + te->data_base_off + info.begin;
}

static size_t qv_tensor_bytes(const fdit::StTensorInfo& info) {
    return static_cast<size_t>(info.end - info.begin);
}

static inline bool qv_bytes_match(const fdit::StTensorInfo& info) {
    const size_t eb = qv_dtype_elem_bytes(info.dtype);
    if (eb == 0u) return false;
    uint64_t n = 1ULL;
    for (int64_t d : info.shape) {
        if (d < 0) return false;
        const uint64_t du = static_cast<uint64_t>(d);
        if (du > 0ULL && n > UINT64_MAX / du) return false;
        n *= du;
    }
    if (n > UINT64_MAX / static_cast<uint64_t>(eb)) return false;
    return (info.end - info.begin) == n * static_cast<uint64_t>(eb);
}

static const fdit::StTensorInfo* qv_find(const FditQwen3VlTe* te, const std::string& key) {
    auto it = te->tmap.find(key);
    if (it == te->tmap.end()) return nullptr;
    return qv_bytes_match(it->second) ? &it->second : nullptr;
}

/* Parse <stem>.comfy_quant JSON for "convrot": true (ComfyUI INT8 ConvRot-256 marker). */
static bool qv_convrot_flag(const FditQwen3VlTe* te, const std::string& stem) {
    const auto* ci = qv_find(te, stem + ".comfy_quant");
    if (!ci || ci->dtype != "U8") return false;
    const size_t len = qv_tensor_bytes(*ci);
    if (len == 0 || len > 4096u) return false;
    const char* js = reinterpret_cast<const char*>(qv_tensor_ptr(te, *ci));
    const std::string s(js, len);
    size_t pos = s.find("\"convrot\"");
    if (pos == std::string::npos) return false;
    pos = s.find(':', pos);
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n' || s[pos] == '\r')) ++pos;
    return s.compare(pos, 4, "true") == 0;
}

/* Host-side Regular FWHT-256 over contiguous 256-element groups of one row.
 * Basis: H_256 = H_4 ^(kron 4) / 16 with H_4 = J_4 - 2*anti_diag(I_4) -- the SAME convention as
 * fdit_fwht256_f32 / fdit_convrot_quant_i8_bf16. Radix-4 stages at strides st = 1,4,16,64 apply
 * H_4 along each of the four tensor axes (rows r0=[1,1,1,-1], r1=[1,1,-1,1], r2=[1,-1,1,1],
 * r3=[-1,1,1,1]); the final /16 makes the transform an orthogonal involution (self-inverse), so
 * applying it once un-rotates ConvRot-quantized weights exactly. */
static void qv_fwht256_host_row(float* row, int groups) {
    for (int g = 0; g < groups; ++g) {
        float* p = row + static_cast<size_t>(g) * 256u;
        for (int st = 1; st < 256; st <<= 2) {
            for (int blk = 0; blk < 256; blk += (st << 2)) {
                for (int o = 0; o < st; ++o) {
                    float* q4 = p + blk + o;
                    const float a = q4[0], b = q4[st], c = q4[2 * st], d = q4[3 * st];
                    q4[0]      = a + b + c - d;
                    q4[st]     = a + b - c + d;
                    q4[2 * st] = a - b + c + d;
                    q4[3 * st] = -a + b + c + d;
                }
            }
        }
        for (int i = 0; i < 256; ++i) p[i] *= (1.0f / 16.0f);
    }
}


} /* anonymous namespace */

/* ============================================================================
 * Device kernels. Every __global__ is `static` and lives OUTSIDE the anonymous
 * namespace so nm -g exposes only the 5 FDIT_API C exports. Kernels are
 * smem-tiled / register-only: STACK:0 LOCAL:0 oriented on sm_80 & sm_120.
 * ==========================================================================*/

/* LayerNorm over rows of length D (weight+bias), one warp-group per row via block reduction. */
static __global__ void qv_ln_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ y,
    int M, int D, float eps)
{
    const int row = blockIdx.x;
    if (row >= M) return;
    __shared__ float s_red[64];   /* sum partials [0,32), sq partials [32,64): <=16 warps at 512 thr */
    __shared__ float s_mean, s_var;
    const int tid = threadIdx.x;
    const int nthr = blockDim.x;
    float sum = 0.0f, sq = 0.0f;
    for (int i = tid; i < D; i += nthr) {
        const float v = qv_bf16_to_f32(x[static_cast<size_t>(row) * D + i]);
        sum += v; sq += v * v;
    }
    /* block reduce via warp shuffle + smem (no atomics) */
    unsigned mask = 0xffffffffu;
    for (int o = 16; o > 0; o >>= 1) { sum += __shfl_down_sync(mask, sum, o); sq += __shfl_down_sync(mask, sq, o); }
    const int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) { s_red[wid] = sum; s_red[32 + wid] = sq; }
    __syncthreads();
    if (wid == 0) {
        const int nw = (nthr + 31) >> 5;
        sum = (lane < nw) ? s_red[lane] : 0.0f;
        sq  = (lane < nw) ? s_red[32 + lane] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) { sum += __shfl_down_sync(mask, sum, o); sq += __shfl_down_sync(mask, sq, o); }
        if (lane == 0) {
            const float mean = sum / static_cast<float>(D);
            s_mean = mean;
            /* Clamp against negative variance from floating-point cancellation. */
            s_var = fmaxf(0.0f, sq / static_cast<float>(D) - mean * mean);
        }
    }
    __syncthreads();
    const float mean = s_mean;
    const float rstd = rsqrtf(s_var + eps);
    for (int i = tid; i < D; i += nthr) {
        const float v = qv_bf16_to_f32(x[static_cast<size_t>(row) * D + i]);
        y[static_cast<size_t>(row) * D + i] = qv_f32_to_bf16_host((v - mean) * rstd * qv_bf16_to_f32(w[i]) + qv_bf16_to_f32(b[i]));
    }
}

/* RMSNorm over rows of length D with gain w: y = x * rsqrt(mean(x^2)+eps) * w. */
static __global__ void qv_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int M, int D, float eps)
{
    const int row = blockIdx.x;
    if (row >= M) return;
    __shared__ float s_red[32];
    const int tid = threadIdx.x;
    const int nthr = blockDim.x;
    float sq = 0.0f;
    for (int i = tid; i < D; i += nthr) {
        const float v = qv_bf16_to_f32(x[static_cast<size_t>(row) * D + i]);
        sq += v * v;
    }
    unsigned mask = 0xffffffffu;
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_down_sync(mask, sq, o);
    const int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) s_red[wid] = sq;
    __syncthreads();
    __shared__ float s_rstd;
    if (tid == 0) {
        float tot = 0.0f;
        const int nw = (nthr + 31) >> 5;
        for (int i = 0; i < nw; ++i) tot += s_red[i];
        s_rstd = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float rstd = s_rstd;
    for (int i = tid; i < D; i += nthr) {
        const float v = qv_bf16_to_f32(x[static_cast<size_t>(row) * D + i]);
        y[static_cast<size_t>(row) * D + i] = qv_f32_to_bf16_host(v * rstd * qv_bf16_to_f32(w[i]));
    }
}

/* Per-head QK RMSNorm(128): applied in-place over [M, heads*128]. */
static __global__ void qv_qknorm_kernel(
    __nv_bfloat16* __restrict__ qk,
    const __nv_bfloat16* __restrict__ w,
    int M, int heads, float eps)
{
    const int row = blockIdx.x;
    const int head = blockIdx.y;
    if (row >= M || head >= heads) return;
    __shared__ float s_red[32];
    const int tid = threadIdx.x; /* 128 threads: one elem per thread */
    __nv_bfloat16* p = qk + static_cast<size_t>(row) * heads * kHeadDim + head * kHeadDim + tid;
    const float v = qv_bf16_to_f32(*p);
    float sq = v * v;
    unsigned mask = 0xffffffffu;
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_down_sync(mask, sq, o);
    const int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) s_red[wid] = sq;
    __syncthreads();
    if (tid == 0) {
        s_red[0] = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        s_red[0] = rsqrtf(s_red[0] / static_cast<float>(kHeadDim) + eps);
    }
    __syncthreads();
    *p = qv_f32_to_bf16_host(v * s_red[0] * qv_bf16_to_f32(w[tid]));
}

/* y += residual (elementwise). */
static __global__ void qv_add_residual_kernel(
    __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ res,
    size_t n)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = qv_f32_to_bf16_host(qv_bf16_to_f32(y[i]) + qv_bf16_to_f32(res[i]));
    }
}

/* Fused INT8 rowwise-dequant + Regular FWHT-256 un-rotation, ONE block per 256-element group.
 * Dequantizes straight from INT8*scale into FP32 shared memory, applies the radix-4 H_4^(kron 4)/16
 * involution entirely in FP32, and rounds to BF16 EXACTLY ONCE -- eliminating the double BF16
 * rounding (dequant->BF16 -> FWHT) of the split dequant+FWHT kernel pair.
 * smem-only (s[256]), no large locals: STACK:0 LOCAL:0 oriented. */
static __global__ void qv_dequant_fwht_i8_kernel(
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ scale,
    __nv_bfloat16* __restrict__ w_bf16,
    int K, int groups_per_row)
{
    __shared__ float s[256];
    const int g = blockIdx.x;
    const int row = g / groups_per_row;
    const int grp = g - row * groups_per_row;
    const float sc = scale[row];
    const int8_t* src = w_i8 + static_cast<size_t>(row) * static_cast<size_t>(K)
                             + static_cast<size_t>(grp) * 256u;
    __nv_bfloat16* base = w_bf16 + static_cast<size_t>(row) * static_cast<size_t>(K)
                                 + static_cast<size_t>(grp) * 256u;
    const int tid = threadIdx.x; /* blockDim.x == 128 */
    s[tid]      = static_cast<float>(src[tid]) * sc;
    s[tid + 128] = static_cast<float>(src[tid + 128]) * sc;
    __syncthreads();
    /* Radix-4 stages: 64 disjoint quads per stage, one thread per quad (no intra-stage races). */
    for (int st = 1; st < 256; st <<= 2) {
        for (int qd = tid; qd < 64; qd += blockDim.x) {
            const int blk = (qd / st) * (st << 2);
            const int o = qd - (qd / st) * st;
            float* q4 = s + blk + o;
            const float a = q4[0], b = q4[st], c = q4[2 * st], d = q4[3 * st];
            q4[0]      = a + b + c - d;
            q4[st]     = a + b - c + d;
            q4[2 * st] = a - b + c + d;
            q4[3 * st] = -a + b + c + d;
        }
        __syncthreads();
    }
    for (int i = tid; i < 256; i += blockDim.x) base[i] = qv_f32_to_bf16_host(s[i] * (1.0f / 16.0f));
}

/* Scatter merged visual embeddings into the LLM input sequence at recorded token positions:
 * x[pos[j]] = src[j] over H dims. */
static __global__ void qv_scatter_rows_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ src,
    const int* __restrict__ pos,
    int count, int H)
{
    const int j = blockIdx.x;
    if (j >= count) return;
    __nv_bfloat16* row = x + static_cast<size_t>(pos[j]) * H;
    const __nv_bfloat16* srow = src + static_cast<size_t>(j) * H;
    for (int i = threadIdx.x; i < H; i += blockDim.x) row[i] = srow[i];
}

static __global__ void qv_deepstack_inject_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ deep,
    const int* __restrict__ visual_pos,
    int count, int H)
{
    const int j = blockIdx.x;
    if (j >= count) return;
    __nv_bfloat16* row = x + static_cast<size_t>(visual_pos[j]) * H;
    const __nv_bfloat16* drow = deep + static_cast<size_t>(j) * H;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        row[i] = qv_f32_to_bf16_host(qv_bf16_to_f32(row[i]) + qv_bf16_to_f32(drow[i]));
    }
}

/* Activation epilogue over [M,N]: act in {0:none, 1:gelu_tanh, 2:gelu_erf} (+ optional bias add). */
static __global__ void qv_bias_act_kernel(
    __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ bias,
    int M, int N, int act)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(M) * N;
    if (i >= total) return;
    float v = qv_bf16_to_f32(y[i]);
    if (bias) v += qv_bf16_to_f32(bias[i % static_cast<size_t>(N)]);
    if (act == 1) {
        /* GELU tanh approximation (ViT MLP) */
        const float c = 0.7978845608028654f;
        v = 0.5f * v * (1.0f + tanhf(c * (v + 0.044715f * v * v * v)));
    } else if (act == 2) {
        /* GELU exact erf form (mergers) */
        v = 0.5f * v * (1.0f + erff(v * 0.7071067811865476f));
    }
    y[i] = qv_f32_to_bf16_host(v);
}

/* Tiled BF16 GEMM: out[M,N] = x[M,K] @ w[N,K]^T (+bias) (+residual), FP32 accumulate.
 * 32x32 output tile, K-tile 32 through smem. No large locals; STACK/LOCAL minimal. */
static __global__ void qv_gemm_bf16_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int K, int has_bias, int has_res)
{
    __shared__ float sA[32][33];
    __shared__ float sB[32][33];
    const int tx = threadIdx.x;          /* blockDim.x == 32 */
    const int ty = threadIdx.y;          /* blockDim.y in [1,8]; threads stride over tile rows */
    /* Persistent FP32 accumulators across ALL K tiles (one slot per owned output row). */
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    int rows[8];
    int nrow = 0;
    for (int r = ty; r < 32 && nrow < 8; r += blockDim.y) { rows[nrow] = r; ++nrow; }
    for (int k0 = 0; k0 < K; k0 += 32) {
        /* cooperative load of A-tile [32 m-rows, 32 k] and B-tile [32 n-rows, 32 k] */
        for (int r = ty; r < 32; r += blockDim.y) {
            const int gr = blockIdx.y * 32 + r;
            sA[r][tx] = (gr < M && k0 + tx < K) ? qv_bf16_to_f32(A[static_cast<size_t>(gr) * K + k0 + tx]) : 0.0f;
        }
        for (int r = ty; r < 32; r += blockDim.y) {
            const int gr = blockIdx.x * 32 + r;
            sB[r][tx] = (gr < N && k0 + tx < K) ? qv_bf16_to_f32(B[static_cast<size_t>(gr) * K + k0 + tx]) : 0.0f;
        }
        __syncthreads();
        for (int ri = 0; ri < nrow; ++ri) {
            const int r = rows[ri];
            float part = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < 32; ++kk) part += sA[r][kk] * sB[tx][kk];
            acc[ri] += part;   /* accumulate across the whole K dimension */
        }
        __syncthreads();
    }
    for (int ri = 0; ri < nrow; ++ri) {
        const int grow = blockIdx.y * 32 + rows[ri];
        const int gcol = blockIdx.x * 32 + tx;
        if (grow < M && gcol < N) {
            float v = acc[ri];
            if (has_bias && bias) v += qv_bf16_to_f32(bias[gcol]);
            if (has_res && residual) v += qv_bf16_to_f32(residual[static_cast<size_t>(grow) * N + gcol]);
            out[static_cast<size_t>(grow) * N + gcol] = qv_f32_to_bf16_host(v);
        }
    }
}

/* ============================================================================
 * FD-W31v Speed-of-Light pure-PTX BF16 tensor-core GEMM (sm >= 80).
 * out[M,N] = A[M,K] @ B[N,K]^T (+bias[N]) (+residual[M,N]), FP32 accumulate,
 * BF16 output. NO __restrict__ on out/residual. 64x128 output tile, BK=32,
 * 256 threads (8 warps in a 2x4 grid; each warp owns a 32x32 sub-tile =
 * 2x4 m16n8k16 MMA tiles = 32 FP32 accumulators). Double-buffered SMEM
 * sA[2][64][40] + sB[2][128][40] = 30,720 B (16 B aligned). Vectorized uint4
 * loads when A/B are 16 B aligned, K % 8 == 0 and the tile is interior;
 * scalar zero-filled fallback for arbitrary tail M/N/K.
 * ==========================================================================*/
static __global__ void qv_gemm_bf16_64x128_sol_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* out,
    int M, int N, int K, int has_bias, int has_res)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __shared__ __align__(16) __nv_bfloat16 sA[2][64][40];
    __shared__ __align__(16) __nv_bfloat16 sB[2][128][40];
    const int tid = threadIdx.x;                 /* 0..255 */
    const int m0 = blockIdx.y * 64;
    const int n0 = blockIdx.x * 128;
    const bool vec_ok = (((reinterpret_cast<uintptr_t>(A) & 15u) == 0) &&
                         ((reinterpret_cast<uintptr_t>(B) & 15u) == 0) &&
                         ((K & 7) == 0));

    /* Cooperative load of one K-tile [rows x 32 k] into SMEM buffer `buf`. */
    const auto load_tile = [&](int kt, int buf) {
        const int k0 = kt * 32;
        /* A tile [64 rows x 32 k] = 256 uint4 chunks (exactly one per thread). */
        {
            const int r = tid >> 2, c = (tid & 3) * 8;
            const int gr = m0 + r;
            __nv_bfloat16* dst = &sA[buf][r][c];
            if (vec_ok && gr < M && k0 + c + 8 <= K) {
                *reinterpret_cast<uint4*>(dst) =
                    *reinterpret_cast<const uint4*>(A + static_cast<size_t>(gr) * K + k0 + c);
            } else {
                #pragma unroll
                for (int e = 0; e < 8; ++e)
                    dst[e] = (gr < M && k0 + c + e < K)
                                 ? A[static_cast<size_t>(gr) * K + k0 + c + e]
                                 : __nv_bfloat16{0};
            }
        }
        /* B tile [128 rows x 32 k] = 512 uint4 chunks (two per thread). */
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int idx = tid + h * 256;
            const int r = idx >> 2, c = (idx & 3) * 8;
            const int gr = n0 + r;
            __nv_bfloat16* dst = &sB[buf][r][c];
            if (vec_ok && gr < N && k0 + c + 8 <= K) {
                *reinterpret_cast<uint4*>(dst) =
                    *reinterpret_cast<const uint4*>(B + static_cast<size_t>(gr) * K + k0 + c);
            } else {
                #pragma unroll
                for (int e = 0; e < 8; ++e)
                    dst[e] = (gr < N && k0 + c + e < K)
                                 ? B[static_cast<size_t>(gr) * K + k0 + c + e]
                                 : __nv_bfloat16{0};
            }
        }
    };

    const int ntiles = (K + 31) / 32;
    load_tile(0, 0);
    __syncthreads();

    const int warp = tid >> 5;                   /* 0..7 */
    const int lane = tid & 31;
    const int wm = warp >> 2;                    /* warp row band (32 rows)   */
    const int wn = warp & 3;                     /* warp col band (32 cols)   */
    const int gid = lane >> 2;                   /* fragment group id 0..7    */
    const int tig = lane & 3;                    /* thread-in-group id 0..3   */

    float acc[2][4][4];                          /* [m-tile][n-tile][c0..c3] = 32 FP32 acc */
    #pragma unroll
    for (int a = 0; a < 2; ++a)
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            acc[a][b][0] = 0.0f; acc[a][b][1] = 0.0f; acc[a][b][2] = 0.0f; acc[a][b][3] = 0.0f;
        }

    for (int kt = 0; kt < ntiles; ++kt) {
        const int buf = kt & 1;
        if (kt + 1 < ntiles) load_tile(kt + 1, buf ^ 1);   /* double-buffer prefetch */
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {                   /* two k16 steps in BK=32 */
            const int kb = kk * 16;
            uint32_t af[2][4], bf[4][2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int rbase = wm * 32 + mi * 16;
                af[mi][0] = *reinterpret_cast<const uint32_t*>(&sA[buf][rbase + gid][kb + tig * 2]);
                af[mi][1] = *reinterpret_cast<const uint32_t*>(&sA[buf][rbase + gid + 8][kb + tig * 2]);
                af[mi][2] = *reinterpret_cast<const uint32_t*>(&sA[buf][rbase + gid][kb + tig * 2 + 8]);
                af[mi][3] = *reinterpret_cast<const uint32_t*>(&sA[buf][rbase + gid + 8][kb + tig * 2 + 8]);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int rbase = wn * 32 + ni * 8;
                bf[ni][0] = *reinterpret_cast<const uint32_t*>(&sB[buf][rbase + gid][kb + tig * 2]);
                bf[ni][1] = *reinterpret_cast<const uint32_t*>(&sB[buf][rbase + gid][kb + tig * 2 + 8]);
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(acc[mi][ni][0]), "+f"(acc[mi][ni][1]),
                          "+f"(acc[mi][ni][2]), "+f"(acc[mi][ni][3])
                        : "r"(af[mi][0]), "r"(af[mi][1]), "r"(af[mi][2]), "r"(af[mi][3]),
                          "r"(bf[ni][0]), "r"(bf[ni][1]));
                }
            }
        }
        __syncthreads();   /* every warp done reading buf before it is overwritten */
    }

    /* Epilogue: bias + residual, PTX cvt.rn.bf16x2.f32 packing on interior pairs,
     * scalar rounding for the odd tail column. */
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            #pragma unroll
            for (int half = 0; half < 2; ++half) {   /* half=0: row gid, half=1: row gid+8 */
                const int grow = m0 + wm * 32 + mi * 16 + gid + half * 8;
                if (grow >= M) continue;
                const int col = n0 + wn * 32 + ni * 8 + tig * 2;
                float v0 = acc[mi][ni][half * 2];
                float v1 = acc[mi][ni][half * 2 + 1];
                if (col < N) {
                    if (has_bias && bias) v0 += qv_bf16_to_f32(bias[col]);
                    if (has_res && residual) v0 += qv_bf16_to_f32(residual[static_cast<size_t>(grow) * N + col]);
                }
                if (col + 1 < N) {
                    if (has_bias && bias) v1 += qv_bf16_to_f32(bias[col + 1]);
                    if (has_res && residual) v1 += qv_bf16_to_f32(residual[static_cast<size_t>(grow) * N + col + 1]);
                    uint32_t p;
                    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p) : "f"(v1), "f"(v0));
                    if ((N & 1) == 0) {
                        *reinterpret_cast<uint32_t*>(out + static_cast<size_t>(grow) * N + col) = p;
                    } else {
                        out[static_cast<size_t>(grow) * N + col] =
                            __ushort_as_bfloat16(static_cast<uint16_t>(p & 0xFFFFu));
                        out[static_cast<size_t>(grow) * N + col + 1] =
                            __ushort_as_bfloat16(static_cast<uint16_t>(p >> 16));
                    }
                } else if (col < N) {
                    out[static_cast<size_t>(grow) * N + col] = qv_f32_to_bf16_host(v0);
                }
            }
        }
    }
#else
    /* sm < 80 scalar fallback: identical math, plain FP32 FMA over the same tile. */
    const int tid = threadIdx.x;
    const int m0 = blockIdx.y * 64;
    const int n0 = blockIdx.x * 128;
    for (int idx = tid; idx < 64 * 128; idx += 256) {
        const int r = idx / 128, c = idx % 128;
        const int grow = m0 + r, gcol = n0 + c;
        if (grow < M && gcol < N) {
            float v = 0.0f;
            for (int k = 0; k < K; ++k)
                v += qv_bf16_to_f32(A[static_cast<size_t>(grow) * K + k]) *
                     qv_bf16_to_f32(B[static_cast<size_t>(gcol) * K + k]);
            if (has_bias && bias) v += qv_bf16_to_f32(bias[gcol]);
            if (has_res && residual) v += qv_bf16_to_f32(residual[static_cast<size_t>(grow) * N + gcol]);
            out[static_cast<size_t>(grow) * N + gcol] = qv_f32_to_bf16_host(v);
        }
    }
#endif
}

/* Small-M variant (dispatched when M <= 32 so short prompts S=6..32 get 4x grid parallelism
 * along N with zero idle warps): 16x128 output tile, BK=32, 128 threads (4 warps in a 1x4
 * grid; each warp owns a 16x32 sub-tile = 1x4 m16n8k16 MMA tiles = 16 FP32 accumulators).
 * Double-buffered SMEM sA[2][16][40] + sB[2][128][40] = 23,040 B. */
static __global__ void qv_gemm_bf16_16x128_sol_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* out,
    int M, int N, int K, int has_bias, int has_res)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __shared__ __align__(16) __nv_bfloat16 sA[2][16][40];
    __shared__ __align__(16) __nv_bfloat16 sB[2][128][40];
    const int tid = threadIdx.x;                 /* 0..127 */
    const int m0 = blockIdx.y * 16;
    const int n0 = blockIdx.x * 128;
    const bool vec_ok = (((reinterpret_cast<uintptr_t>(A) & 15u) == 0) &&
                         ((reinterpret_cast<uintptr_t>(B) & 15u) == 0) &&
                         ((K & 7) == 0));

    const auto load_tile = [&](int kt, int buf) {
        const int k0 = kt * 32;
        /* A tile [16 rows x 32 k] = 64 uint4 chunks (one per thread for tid < 64). */
        if (tid < 64) {
            const int r = tid >> 2, c = (tid & 3) * 8;
            const int gr = m0 + r;
            __nv_bfloat16* dst = &sA[buf][r][c];
            if (vec_ok && gr < M && k0 + c + 8 <= K) {
                *reinterpret_cast<uint4*>(dst) =
                    *reinterpret_cast<const uint4*>(A + static_cast<size_t>(gr) * K + k0 + c);
            } else {
                #pragma unroll
                for (int e = 0; e < 8; ++e)
                    dst[e] = (gr < M && k0 + c + e < K)
                                 ? A[static_cast<size_t>(gr) * K + k0 + c + e]
                                 : __nv_bfloat16{0};
            }
        }
        /* B tile [128 rows x 32 k] = 512 uint4 chunks (four per thread). */
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const int idx = tid + h * 128;
            const int r = idx >> 2, c = (idx & 3) * 8;
            const int gr = n0 + r;
            __nv_bfloat16* dst = &sB[buf][r][c];
            if (vec_ok && gr < N && k0 + c + 8 <= K) {
                *reinterpret_cast<uint4*>(dst) =
                    *reinterpret_cast<const uint4*>(B + static_cast<size_t>(gr) * K + k0 + c);
            } else {
                #pragma unroll
                for (int e = 0; e < 8; ++e)
                    dst[e] = (gr < N && k0 + c + e < K)
                                 ? B[static_cast<size_t>(gr) * K + k0 + c + e]
                                 : __nv_bfloat16{0};
            }
        }
    };

    const int ntiles = (K + 31) / 32;
    load_tile(0, 0);
    __syncthreads();

    const int warp = tid >> 5;                   /* 0..3 */
    const int lane = tid & 31;
    const int wn = warp;                         /* warp col band (32 cols) */
    const int gid = lane >> 2;
    const int tig = lane & 3;

    float acc[4][4];                             /* [n-tile][c0..c3] = 16 FP32 acc */
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        acc[b][0] = 0.0f; acc[b][1] = 0.0f; acc[b][2] = 0.0f; acc[b][3] = 0.0f;
    }

    for (int kt = 0; kt < ntiles; ++kt) {
        const int buf = kt & 1;
        if (kt + 1 < ntiles) load_tile(kt + 1, buf ^ 1);
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int kb = kk * 16;
            uint32_t af[4], bf[4][2];
            af[0] = *reinterpret_cast<const uint32_t*>(&sA[buf][gid][kb + tig * 2]);
            af[1] = *reinterpret_cast<const uint32_t*>(&sA[buf][gid + 8][kb + tig * 2]);
            af[2] = *reinterpret_cast<const uint32_t*>(&sA[buf][gid][kb + tig * 2 + 8]);
            af[3] = *reinterpret_cast<const uint32_t*>(&sA[buf][gid + 8][kb + tig * 2 + 8]);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int rbase = wn * 32 + ni * 8;
                bf[ni][0] = *reinterpret_cast<const uint32_t*>(&sB[buf][rbase + gid][kb + tig * 2]);
                bf[ni][1] = *reinterpret_cast<const uint32_t*>(&sB[buf][rbase + gid][kb + tig * 2 + 8]);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[ni][0]), "+f"(acc[ni][1]), "+f"(acc[ni][2]), "+f"(acc[ni][3])
                    : "r"(af[0]), "r"(af[1]), "r"(af[2]), "r"(af[3]),
                      "r"(bf[ni][0]), "r"(bf[ni][1]));
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int grow = m0 + gid + half * 8;
            if (grow >= M) continue;
            const int col = n0 + wn * 32 + ni * 8 + tig * 2;
            float v0 = acc[ni][half * 2];
            float v1 = acc[ni][half * 2 + 1];
            if (col < N) {
                if (has_bias && bias) v0 += qv_bf16_to_f32(bias[col]);
                if (has_res && residual) v0 += qv_bf16_to_f32(residual[static_cast<size_t>(grow) * N + col]);
            }
            if (col + 1 < N) {
                if (has_bias && bias) v1 += qv_bf16_to_f32(bias[col + 1]);
                if (has_res && residual) v1 += qv_bf16_to_f32(residual[static_cast<size_t>(grow) * N + col + 1]);
                uint32_t p;
                asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p) : "f"(v1), "f"(v0));
                if ((N & 1) == 0) {
                    *reinterpret_cast<uint32_t*>(out + static_cast<size_t>(grow) * N + col) = p;
                } else {
                    out[static_cast<size_t>(grow) * N + col] =
                        __ushort_as_bfloat16(static_cast<uint16_t>(p & 0xFFFFu));
                    out[static_cast<size_t>(grow) * N + col + 1] =
                        __ushort_as_bfloat16(static_cast<uint16_t>(p >> 16));
                }
            } else if (col < N) {
                out[static_cast<size_t>(grow) * N + col] = qv_f32_to_bf16_host(v0);
            }
        }
    }
#else
    const int tid = threadIdx.x;
    const int m0 = blockIdx.y * 16;
    const int n0 = blockIdx.x * 128;
    for (int idx = tid; idx < 16 * 128; idx += 128) {
        const int r = idx / 128, c = idx % 128;
        const int grow = m0 + r, gcol = n0 + c;
        if (grow < M && gcol < N) {
            float v = 0.0f;
            for (int k = 0; k < K; ++k)
                v += qv_bf16_to_f32(A[static_cast<size_t>(grow) * K + k]) *
                     qv_bf16_to_f32(B[static_cast<size_t>(gcol) * K + k]);
            if (has_bias && bias) v += qv_bf16_to_f32(bias[gcol]);
            if (has_res && residual) v += qv_bf16_to_f32(residual[static_cast<size_t>(grow) * N + gcol]);
            out[static_cast<size_t>(grow) * N + gcol] = qv_f32_to_bf16_host(v);
        }
    }
#endif
}

/* silu(gate) * up elementwise over [M, N]. */
static __global__ void qv_silu_mul_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    size_t n)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = qv_bf16_to_f32(gate[i]);
    const float u = qv_bf16_to_f32(up[i]);
    out[i] = qv_f32_to_bf16_host((g / (1.0f + expf(-g))) * u);
}

/* ============================================================================
 * Host launchers + streaming helpers.
 * ==========================================================================*/
/* Forward declarations of device kernels defined later in this TU (all static, outside anon ns). */
static __global__ void qv_gather_rows_f32_kernel(
    const __nv_bfloat16* __restrict__ src, const int* __restrict__ idx,
    float* __restrict__ dst, int out_len, int H);
static __global__ void qv_scatter_tap_f32_kernel(
    const __nv_bfloat16* __restrict__ d_h, float* __restrict__ d_out,
    int S, int H, int num_taps, int tap_idx, int layout_mode);
static __global__ void qv_dequant_i8_kernel(
    const int8_t* __restrict__ w_i8, const float* __restrict__ scale,
    __nv_bfloat16* __restrict__ w_bf16, int N, int K);
static __global__ void qv_attn_kernel(
    const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V, __nv_bfloat16* __restrict__ O,
    int S, int num_heads, int kv_heads, int D, int causal, int qs, int ks, int vs);
static __global__ void qv_vit_rope_kernel(
    __nv_bfloat16* __restrict__ qkv, const int* __restrict__ pos_row,
    const int* __restrict__ pos_col, int S);
static __global__ void qv_mrope_kernel(
    __nv_bfloat16* __restrict__ Q, __nv_bfloat16* __restrict__ K,
    const int* __restrict__ pos3, int S, int nq_heads, int nk_heads);
/* FD-W31v Speed-of-Light pure-PTX BF16 tensor-core kernels (definitions later in this TU; all
 * static OUTSIDE the anonymous namespace so nm -C reports them next to the legacy kernels). */
static __global__ void qv_gemm_bf16_64x128_sol_kernel(
    const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ B,
    const __nv_bfloat16* __restrict__ bias, const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* out, int M, int N, int K, int has_bias, int has_res);
static __global__ void qv_gemm_bf16_16x128_sol_kernel(
    const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ B,
    const __nv_bfloat16* __restrict__ bias, const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* out, int M, int N, int K, int has_bias, int has_res);
template <int D_HEAD, int D_PAD, int K_STEPS>
static __global__ void __launch_bounds__(128, 2) qv_attn_fa2_sol_kernel(
    const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ Kbuf,
    const __nv_bfloat16* __restrict__ Vbuf, __nv_bfloat16* O,
    int S, int num_heads, int kv_heads, int causal, int qs, int ks, int vs);
/* Forward declaration: identical linkage + signature to the definition below (both static,
 * same anonymous namespace) so no extern/static mismatch diagnostic can arise. */
namespace {
static int32_t qv_validate_arch(const FditQwen3VlTe* te);
} /* anonymous namespace */

namespace {

static dim3 grid_x(size_t n, int per_block = 256) {
    return dim3(static_cast<unsigned>((n + per_block - 1) / per_block));
}

/* FD-W31v dynamic per-call opt-out: FDIT_QWEN3VL_TE_LEGACY == "1" restores the legacy
 * qv_gemm_bf16_kernel / qv_attn_kernel verbatim. Re-read EVERY call - never cached in a
 * static bool. */
static bool qv_te_use_legacy() {
    const char* e = getenv("FDIT_QWEN3VL_TE_LEGACY");
    return (e != nullptr) && (strcmp(e, "1") == 0);
}

/* Device SM major version, queried per call (never cached). */
static int qv_sm_major() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return 0;
    return major;
}

static void qv_launch_ln(const __nv_bfloat16* x, const __nv_bfloat16* w, const __nv_bfloat16* b,
                         __nv_bfloat16* y, int M, int D, float eps, cudaStream_t st) {
    qv_ln_kernel<<<M, 512, 0, st>>>(x, w, b, y, M, D, eps);
}

static void qv_launch_rms(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y,
                          int M, int D, float eps, cudaStream_t st) {
    qv_rmsnorm_kernel<<<M, 512, 0, st>>>(x, w, y, M, D, eps);
}

static void qv_launch_qknorm(__nv_bfloat16* qk, const __nv_bfloat16* w, int M, int heads,
                             float eps, cudaStream_t st) {
    qv_qknorm_kernel<<<dim3(M, heads), 128, 0, st>>>(qk, w, M, heads, eps);
}

static void qv_launch_gemm(const __nv_bfloat16* A, const __nv_bfloat16* B,
                           const __nv_bfloat16* bias, const __nv_bfloat16* residual,
                           __nv_bfloat16* out, int M, int N, int K,
                           bool has_bias, bool has_res, cudaStream_t st) {
    if (!qv_te_use_legacy() && qv_sm_major() >= 8) {
        if (M <= 32) {
            /* Small-M kernel: 4x grid parallelism along N for short prompts (S=6..32). */
            qv_gemm_bf16_16x128_sol_kernel<<<dim3((N + 127) / 128, (M + 15) / 16), 128, 0, st>>>(
                A, B, bias, residual, out, M, N, K, has_bias ? 1 : 0, has_res ? 1 : 0);
        } else {
            qv_gemm_bf16_64x128_sol_kernel<<<dim3((N + 127) / 128, (M + 63) / 64), 256, 0, st>>>(
                A, B, bias, residual, out, M, N, K, has_bias ? 1 : 0, has_res ? 1 : 0);
        }
        return;
    }
    dim3 grid((N + 31) / 32, (M + 31) / 32);
    qv_gemm_bf16_kernel<<<grid, dim3(32, 8), 0, st>>>(A, B, bias, residual, out, M, N, K,
                                                      has_bias ? 1 : 0, has_res ? 1 : 0);
}

static void qv_launch_bias_act(__nv_bfloat16* y, const __nv_bfloat16* bias, int M, int N,
                               int act, cudaStream_t st) {
    qv_bias_act_kernel<<<grid_x(static_cast<size_t>(M) * N), 256, 0, st>>>(y, bias, M, N, act);
}

static void qv_launch_silu_mul(const __nv_bfloat16* g, const __nv_bfloat16* u,
                               __nv_bfloat16* out, size_t n, cudaStream_t st) {
    qv_silu_mul_kernel<<<grid_x(n), 256, 0, st>>>(g, u, out, n);
}

static void qv_launch_add(__nv_bfloat16* dst, const __nv_bfloat16* src, size_t n, cudaStream_t st) {
    qv_add_residual_kernel<<<grid_x(n), 256, 0, st>>>(dst, src, n);
}

static void qv_launch_attn(const __nv_bfloat16* q, const __nv_bfloat16* k,
                           const __nv_bfloat16* v, __nv_bfloat16* o,
                           int S_, int heads, int kv_heads, int D, bool causal,
                           int qs, int ks, int vs, cudaStream_t st) {
    if (!qv_te_use_legacy() && qv_sm_major() >= 8 && (D == kHeadDim || D == kVitHeadDim)) {
        const dim3 grid((S_ + 63) / 64, heads);
        if (D == kHeadDim) {
            qv_attn_fa2_sol_kernel<128, 128, 8><<<grid, 128, 0, st>>>(
                q, k, v, o, S_, heads, kv_heads, causal ? 1 : 0, qs, ks, vs);
        } else {
            qv_attn_fa2_sol_kernel<72, 80, 5><<<grid, 128, 0, st>>>(
                q, k, v, o, S_, heads, kv_heads, causal ? 1 : 0, qs, ks, vs);
        }
        return;
    }
    const size_t smem = (static_cast<size_t>(65) * D + 72u) * sizeof(float);
    qv_attn_kernel<<<dim3(S_, heads), 128, smem, st>>>(q, k, v, o, S_, heads, kv_heads, D,
                                                       causal ? 1 : 0, qs, ks, vs);
}

static void qv_launch_vit_rope(__nv_bfloat16* qkv, const int* pos_row, const int* pos_col,
                               int S_, cudaStream_t st) {
    qv_vit_rope_kernel<<<dim3(S_, kVitHeads), 36, 0, st>>>(qkv, pos_row, pos_col, S_);
}

static void qv_launch_mrope(__nv_bfloat16* Q, __nv_bfloat16* Kbuf,
                            const int* pos3, int S_, int nq_h, int nk_h, cudaStream_t st) {
    qv_mrope_kernel<<<dim3(S_, nq_h + nk_h), 64, 0, st>>>(Q, Kbuf, pos3, S_, nq_h, nk_h);
}

static void qv_launch_dequant(const int8_t* w_i8, const float* scale,
                              __nv_bfloat16* w_bf16_, int N, int K, cudaStream_t st) {
    qv_dequant_i8_kernel<<<grid_x(static_cast<size_t>(N) * K), 256, 0, st>>>(w_i8, scale, w_bf16_, N, K);
}

/* Stream one INT8-ConvRot linear: H2D the raw INT8 weight (explicit byte count N*K*sizeof(int8))
 * + F32 row scales (N*sizeof(float)), dequantize to BF16 on device (rotation-invariant path),
 * then tiled BF16 GEMM. Returns 0 or -6. */
static int32_t qv_linear_i8_stream(FditQwen3VlTe* te, const std::string& stem,
                                   int M_, int N_, int K_,
                                   const __nv_bfloat16* x_in,
                                   __nv_bfloat16* out_,
                                   cudaStream_t st) {
    const auto* wi = qv_find(te, stem + ".weight");
    const auto* si = qv_find(te, stem + ".weight_scale");
    if (!wi || !si || wi->dtype != "I8" || si->dtype != "F32") return -6;
    if (wi->shape.size() != 2 || wi->shape[0] != N_ || wi->shape[1] != K_) return -4;
    if (si->shape.size() != 2 || si->shape[0] != N_ || si->shape[1] != 1) return -4;

    /* Stage buffers (grow-only; freed to 0 B by qv_free_all_device). */
    const size_t need_i8 = static_cast<size_t>(N_) * K_;                 /* bytes == elems for int8 */
    const size_t need_bf = need_i8 * sizeof(__nv_bfloat16);
    if (te->d_w_i8_bytes < need_i8) {
        if (te->d_w_i8) cudaFree(te->d_w_i8);
        te->d_w_i8 = nullptr;
        if (cudaMalloc(&te->d_w_i8, need_i8) != cudaSuccess) return -6;
        te->d_w_i8_bytes = need_i8;
    }
    if (te->d_w_bf16_bytes < need_bf) {
        if (te->d_w_bf16) cudaFree(te->d_w_bf16);
        te->d_w_bf16 = nullptr;
        if (cudaMalloc(&te->d_w_bf16, need_bf) != cudaSuccess) return -6;
        te->d_w_bf16_bytes = need_bf;
    }
    if (!te->d_scale_dev) {
        if (cudaMalloc(&te->d_scale_dev, 16384u * sizeof(float)) != cudaSuccess) return -6;
    }

    cudaMemcpyAsync(te->d_w_i8, qv_tensor_ptr(te, *wi), need_i8 * sizeof(int8_t),
                    cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(te->d_scale_dev, qv_tensor_ptr(te, *si), static_cast<size_t>(N_) * sizeof(float),
                    cudaMemcpyHostToDevice, st);
    /* ConvRot checkpoints store FWHT-256-rotated INT8 rows: fused dequant+un-rotation runs in
     * pure FP32 with a SINGLE BF16 rounding (no intermediate dequant-to-BF16 pass). */
    if ((K_ % 256) == 0 && qv_convrot_flag(te, stem)) {
        const int gpr = K_ / 256;
        qv_dequant_fwht_i8_kernel<<<N_ * gpr, 128, 0, st>>>(te->d_w_i8, te->d_scale_dev,
                                                            te->d_w_bf16, K_, gpr);
    } else {
        qv_launch_dequant(te->d_w_i8, te->d_scale_dev, te->d_w_bf16, N_, K_, st);
    }
    qv_launch_gemm(x_in, te->d_w_bf16, nullptr, nullptr, out_, M_, N_, K_, false, false, st);
    return 0;
}

/* H2D one BF16 parameter tensor from the CPU mmap into a device slot (explicit element count). */
static bool qv_copy_param(FditQwen3VlTe* ctx, const std::string& key, size_t elems, void* dst,
                          cudaStream_t st) {
    const auto* ti = qv_find(ctx, key);
    if (!ti || ti->dtype != "BF16") return false;
    cudaMemcpyAsync(dst, qv_tensor_ptr(ctx, *ti), elems * sizeof(__nv_bfloat16),
                    cudaMemcpyHostToDevice, st);
    return true;
}

/* One streamed INT8-ConvRot LLM layer — shared VERBATIM by fdit_qwen3vl_te_encode_tokens_f32 and
 * fdit_qwen3vl_te_encode_multilayer_f32 (zero code duplication): input_layernorm RMSNorm ->
 * QKV INT8-ConvRot linears -> per-head QK RMSNorm -> interleaved M-RoPE -> causal GQA attention
 * -> o_proj + residual -> post_attention_layernorm RMSNorm -> SwiGLU MLP + residual. On return
 * d_x holds the POST-BLOCK hidden state of this layer BEFORE model.norm. Returns 0 or negative. */
static int32_t qv_llm_layer_stream(
    FditQwen3VlTe* ctx, const std::string& pre,
    __nv_bfloat16* d_x, __nv_bfloat16* d_norm, __nv_bfloat16* d_q, __nv_bfloat16* d_k,
    __nv_bfloat16* d_v, __nv_bfloat16* d_attn, __nv_bfloat16* d_gate, __nv_bfloat16* d_up,
    __nv_bfloat16* d_act, __nv_bfloat16* d_param, int S, cudaStream_t st)
{
    /* input_layernorm RMSNorm(4096, 1e-6) */
    if (!qv_copy_param(ctx, pre + "input_layernorm.weight", kHidden, d_param, st)) return -6;
    qv_launch_rms(d_x, d_param, d_norm, S, kHidden, kRmsEps, st);
    int32_t rc2 = qv_linear_i8_stream(ctx, pre + "self_attn.q_proj", S, kHidden, kHidden,
                                      d_norm, d_q, st);
    if (rc2) return rc2;
    rc2 = qv_linear_i8_stream(ctx, pre + "self_attn.k_proj", S, kKVHeads * kHeadDim, kHidden,
                              d_norm, d_k, st);
    if (rc2) return rc2;
    rc2 = qv_linear_i8_stream(ctx, pre + "self_attn.v_proj", S, kKVHeads * kHeadDim, kHidden,
                              d_norm, d_v, st);
    if (rc2) return rc2;
    if (!qv_copy_param(ctx, pre + "self_attn.q_norm.weight", kHeadDim, d_param, st)) return -6;
    qv_launch_qknorm(d_q, d_param, S, kQHeads, kRmsEps, st);
    if (!qv_copy_param(ctx, pre + "self_attn.k_norm.weight", kHeadDim, d_param, st)) return -6;
    qv_launch_qknorm(d_k, d_param, S, kKVHeads, kRmsEps, st);
    /* Interleaved 3-axis M-RoPE (theta=5e6): pair p axis = p<60 ? p%3 : T. */
    qv_launch_mrope(d_q, d_k, ctx->d_mrope_pos, S, kQHeads, kKVHeads, st);
    qv_launch_attn(d_q, d_k, d_v, d_attn, S, kQHeads, kKVHeads, kHeadDim, true /*causal*/,
                   kHidden, kKVHeads * kHeadDim, kKVHeads * kHeadDim, st);
    rc2 = qv_linear_i8_stream(ctx, pre + "self_attn.o_proj", S, kHidden, kHidden,
                              d_attn, d_norm, st);
    if (rc2) return rc2;
    qv_launch_add(d_x, d_norm, static_cast<size_t>(S) * kHidden, st);

    if (!qv_copy_param(ctx, pre + "post_attention_layernorm.weight", kHidden, d_param, st)) return -6;
    qv_launch_rms(d_x, d_param, d_norm, S, kHidden, kRmsEps, st);
    rc2 = qv_linear_i8_stream(ctx, pre + "mlp.gate_proj", S, kMlp, kHidden,
                              d_norm, d_gate, st);
    if (rc2) return rc2;
    rc2 = qv_linear_i8_stream(ctx, pre + "mlp.up_proj", S, kMlp, kHidden,
                              d_norm, d_up, st);
    if (rc2) return rc2;
    qv_launch_silu_mul(d_gate, d_up, d_act, static_cast<size_t>(S) * kMlp, st);
    rc2 = qv_linear_i8_stream(ctx, pre + "mlp.down_proj", S, kHidden, kMlp,
                              d_act, d_norm, st);
    if (rc2) return rc2;
    qv_launch_add(d_x, d_norm, static_cast<size_t>(S) * kHidden, st);
    return 0;
}

/* Upload every BF16 ViT tensor into one contiguous device arena; fills ptr map.
 * Returns total arena bytes or 0 on failure. */
static size_t qv_upload_vit_arena(
    FditQwen3VlTe* te,
    bool force_reupload,
    std::unordered_map<std::string, const __nv_bfloat16*>& ptrs) {
    ptrs.clear();
    struct Entry { std::string key; size_t off; size_t bytes; };
    std::vector<Entry> entries;
    size_t total = 0;
    const auto add = [&](const std::string& key) -> bool {
        const auto* ti = qv_find(te, key);
        if (!ti || ti->dtype != "BF16") return false;
        const size_t b = qv_tensor_bytes(*ti);
        entries.push_back(Entry{key, align_up_256(total), b});
        total += align_up_256(b);
        return true;
    };
    if (!add("model.visual.patch_embed.proj.weight") || !add("model.visual.patch_embed.proj.bias") ||
        !add("model.visual.pos_embed.weight")) return 0;
    for (int i = 0; i < kVitDepth; ++i) {
        const std::string pre = "model.visual.blocks." + std::to_string(i) + ".";
        const char* parts[12] = {"attn.qkv.weight", "attn.qkv.bias", "attn.proj.weight", "attn.proj.bias",
                                 "mlp.linear_fc1.weight", "mlp.linear_fc1.bias", "mlp.linear_fc2.weight",
                                 "mlp.linear_fc2.bias", "norm1.weight", "norm1.bias",
                                 "norm2.weight", "norm2.bias"};
        for (const char* p : parts) if (!add(pre + p)) return 0;
    }
    for (int i = 0; i < 3; ++i) {
        const std::string pre = "model.visual.deepstack_merger_list." + std::to_string(i) + ".";
        const char* parts[6] = {"norm.weight", "norm.bias", "linear_fc1.weight", "linear_fc1.bias",
                                "linear_fc2.weight", "linear_fc2.bias"};
        for (const char* p : parts) if (!add(pre + p)) return 0;
    }
    const char* mparts[6] = {"norm.weight", "norm.bias", "linear_fc1.weight", "linear_fc1.bias",
                             "linear_fc2.weight", "linear_fc2.bias"};
    for (const char* p : mparts) if (!add(std::string("model.visual.merger.") + p)) return 0;

    if (!force_reupload && te->d_vit_arena && te->d_vit_arena_bytes >= total &&
        te->d_vit_offs.size() == entries.size()) {
        uint8_t* base = static_cast<uint8_t*>(te->d_vit_arena);
        for (const Entry& e : entries) {
            const auto it = te->d_vit_offs.find(e.key);
            if (it == te->d_vit_offs.end() || it->second != e.off) return 0;
            ptrs[e.key] = reinterpret_cast<const __nv_bfloat16*>(base + e.off);
        }
        return total;
    }
    if (te->d_vit_arena) { cudaFree(te->d_vit_arena); te->d_vit_arena = nullptr; }
    void* arena = nullptr;
    if (cudaMalloc(&arena, total) != cudaSuccess) return 0;
    uint8_t* base = static_cast<uint8_t*>(arena);
    te->d_vit_offs.clear();
    for (const Entry& e : entries) {
        const auto* ti = qv_find(te, e.key);
        /* Explicit byte accounting: tensor bytes == elems * sizeof(BF16). */
        cudaMemcpy(base + e.off, qv_tensor_ptr(te, *ti), e.bytes, cudaMemcpyHostToDevice);
        ptrs[e.key] = reinterpret_cast<const __nv_bfloat16*>(base + e.off);
        te->d_vit_offs[e.key] = e.off;
    }
    te->d_vit_arena = arena;
    te->d_vit_arena_bytes = total;
    te->vit_ready = true;
    return total;
}

/* Bilinear-interpolate pos_embed [48x48,1152] to (Hp,Wp) and emit per-token rows in
 * merge-block order: token j <-> full-grid coord (mr*2+ty, mc*2+tx). */
static void qv_emit_pos_rows(
    const __nv_bfloat16* table, int Hp, int Wp,
    int gh_full, int gw_full,
    std::vector<__nv_bfloat16>& out_rows) {
    out_rows.clear();
    out_rows.resize(static_cast<size_t>(gh_full * gw_full) * kVitHidden);
    /* Source coordinates use linspace(0, 47, Hp) / linspace(0, 47, Wp) endpoint mapping. */
    const float sy = (Hp > 1) ? (47.0f / static_cast<float>(Hp - 1)) : 0.0f;
    const float sx = (Wp > 1) ? (47.0f / static_cast<float>(Wp - 1)) : 0.0f;
    for (int mr = 0; mr < gh_full / 2; ++mr) {
        for (int mc = 0; mc < gw_full / 2; ++mc) {
            for (int ty = 0; ty < 2; ++ty) {
                for (int tx = 0; tx < 2; ++tx) {
                    const int r = mr * 2 + ty;
                    const int c = mc * 2 + tx;
                    const int j = ((mr * (gw_full / 2) + mc) * 2 + ty) * 2 + tx;
                    /* bilinear sample on the 48x48 table via linspace(0,47,Hp)/(0,47,Wp) coords */
                    float fy = static_cast<float>(r) * sy;
                    float fx = static_cast<float>(c) * sx;
                    fy = fminf(fmaxf(fy, 0.0f), 47.0f);
                    fx = fminf(fmaxf(fx, 0.0f), 47.0f);
                    const int y0 = static_cast<int>(floorf(fy)), x0 = static_cast<int>(floorf(fx));
                    const int y1 = std::min(y0 + 1, 47), x1 = std::min(x0 + 1, 47);
                    const float wy = fy - static_cast<float>(y0), wx = fx - static_cast<float>(x0);
                    __nv_bfloat16* dst = out_rows.data() + static_cast<size_t>(j) * kVitHidden;
                    for (int d = 0; d < kVitHidden; ++d) {
                        const float a = qv_bf16_to_f32(table[(y0 * 48 + x0) * kVitHidden + d]);
                        const float b = qv_bf16_to_f32(table[(y0 * 48 + x1) * kVitHidden + d]);
                        const float cc = qv_bf16_to_f32(table[(y1 * 48 + x0) * kVitHidden + d]);
                        const float dd = qv_bf16_to_f32(table[(y1 * 48 + x1) * kVitHidden + d]);
                        dst[d] = qv_f32_to_bf16_host((a + (b - a) * wx) + ((cc + (dd - cc) * wx) - (a + (b - a) * wx)) * wy);
                    }
                }
            }
        }
    }
}

/* Build the merge-block-ordered patch buffer [Nm*4, 1536] (K-dim order c,t,ky,kx) from a
 * normalized [-1,+1] RGB image of size (hb, wb). T=2 frames are duplicated (identical content).
 * Explicit element accounting throughout. */
static void qv_build_patch_buffer(
    const float* rgbn, int hb, int wb,
    std::vector<__nv_bfloat16>& Pbuf) {
    const int gh_full = hb / 16, gw_full = wb / 16;
    const int Nm = (gh_full / 2) * (gw_full / 2);
    Pbuf.assign(static_cast<size_t>(Nm) * 4u * 1536u, __nv_bfloat16{0});
    for (int mr = 0; mr < gh_full / 2; ++mr) {
        for (int mc = 0; mc < gw_full / 2; ++mc) {
            for (int ty = 0; ty < 2; ++ty) {
                for (int tx = 0; tx < 2; ++tx) {
                    const int r = mr * 2 + ty, c = mc * 2 + tx;
                    const int j = ((mr * (gw_full / 2) + mc) * 2 + ty) * 2 + tx;
                    __nv_bfloat16* row = Pbuf.data() + static_cast<size_t>(j) * 1536;
                    for (int ch = 0; ch < 3; ++ch) {
                        for (int t = 0; t < 2; ++t) { /* T=2 duplication */
                            for (int ky = 0; ky < 16; ++ky) {
                                for (int kx = 0; kx < 16; ++kx) {
                                    const float v = rgbn[((static_cast<size_t>(r) * 16 + ky) * wb + (static_cast<size_t>(c) * 16 + kx)) * 3u + ch];
                                    row[(ch * 2 + t) * 256 + ky * 16 + kx] = qv_f32_to_bf16_host(v);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

} /* anonymous namespace */

/* ============================================================================
 * The 5 FDIT_API C exports.
 * ==========================================================================*/
extern "C" {

FDIT_API void fdit_qwen3vl_te_default_config(FditQwen3VlTeConfig* cfg) {
    if (!cfg) return;
    cfg->stream_llm_layers = 1;         /* < 450 MiB VRAM streaming default */
    cfg->offload_vit_after_encode = 1;  /* release ~1.1 GiB ViT after each vision encode */
    cfg->keep_vision_tokens = 0;        /* drop image spans, record image_slots[] */
    for (int i = 0; i < 5; ++i) cfg->reserved[i] = 0;
}

FDIT_API int32_t fdit_qwen3vl_te_load(
    const char* safetensors_path,
    const FditQwen3VlTeConfig* cfg,
    FditQwen3VlTe** out_ctx)
{
    if (!safetensors_path || !safetensors_path[0] || !out_ctx) return -1;
    *out_ctx = nullptr;
    try {
        std::unique_ptr<FditQwen3VlTe> te(new (std::nothrow) FditQwen3VlTe());
        if (!te) return -5;
        fdit_qwen3vl_te_default_config(&te->cfg);
        if (cfg) {
            if (cfg->stream_llm_layers > 0) te->cfg.stream_llm_layers = std::min(cfg->stream_llm_layers, 4);
            te->cfg.offload_vit_after_encode = cfg->offload_vit_after_encode ? 1 : 0;
            te->cfg.keep_vision_tokens = cfg->keep_vision_tokens ? 1 : 0;
            for (int i = 0; i < 5; ++i) if (cfg->reserved[i] != 0) return -1;
        }
        if (!te->mmap_file.open_ro(safetensors_path)) return -2;
        if (!fdit::parse_safetensors_header(te->mmap_file.data, te->mmap_file.size,
                                            te->data_base_off, te->tmap)) return -3;
        const int32_t rc = qv_validate_arch(te.get());
        if (rc != 0) return rc;
        *out_ctx = te.release();
        return 0;
    } catch (...) {
        return -5;
    }
}

FDIT_API void fdit_qwen3vl_te_free(FditQwen3VlTe* ctx) {
    if (!ctx) return;
    qv_free_all_device(ctx);   /* every device buffer -> 0 B VRAM on this path */
    ctx->mmap_file.close_file();
    delete ctx;
}

FDIT_API int32_t fdit_qwen3vl_te_build_mrope_positions(
    const int32_t* token_ids,
    int num_tokens,
    const int* grid_h_per_img,
    const int* grid_w_per_img,
    int num_imgs,
    int32_t* out_pos_3xS_host)
{
    if (!token_ids || !out_pos_3xS_host || num_tokens < 0) return -1;
    if (num_tokens == 0) return 0;
    std::vector<int32_t> tmp(static_cast<size_t>(3) * num_tokens);
    const int32_t rc = qv_build_mrope_core(token_ids, num_tokens,
                                           grid_h_per_img, grid_w_per_img, num_imgs,
                                           tmp.data());
    if (rc != 0) return rc;
    memcpy(out_pos_3xS_host, tmp.data(), static_cast<size_t>(3) * num_tokens * sizeof(int32_t));
    return 0;
}

FDIT_API int32_t fdit_qwen3vl_te_encode_tokens_f32(
    FditQwen3VlTe* ctx,
    const int32_t* token_ids,
    int num_tokens,
    const FditQwen3VlRefImage* ref_images,
    int num_refs,
    float* out_hidden_f32_dev,
    int max_out_tokens,
    FditQwen3VlEncodeOutput* out_meta,
    cudaStream_t stream)
{
    if (!ctx || !token_ids || num_tokens <= 0 || !out_hidden_f32_dev || !out_meta) return -1;
    memset(out_meta, 0, sizeof(*out_meta));
    out_meta->hidden_dim = kHidden;
    if (num_refs < 0 || num_refs > FDIT_QWEN3VL_TE_MAX_IMAGE_SLOTS) return -8;
    if ((ref_images == nullptr) != (num_refs == 0)) return -1;

    const int S = num_tokens;
    std::vector<std::pair<int,int>> spans;
    qv_scan_image_spans(token_ids, S, spans);
    if (static_cast<int>(spans.size()) != num_refs) return -9;

    /* Per-image merged grids from resize-to-32-multiple dims. */
    std::vector<int> gh(num_refs), gw(num_refs), hb(num_refs), wb(num_refs);
    for (int i = 0; i < num_refs; ++i) {
        const int w = ref_images[i].width, h = ref_images[i].height;
        if (w <= 0 || h <= 0 || w > 8192 || h > 8192 || !ref_images[i].rgb_hwc_host_or_dev) return -1;
        wb[i] = std::max(32, ((w + 16) / 32) * 32);
        hb[i] = std::max(32, ((h + 16) / 32) * 32);
        gh[i] = hb[i] / 32;
        gw[i] = wb[i] / 32;
    }

    /* Interleaved M-RoPE positions (shared core builder). */
    std::vector<int32_t> pos(static_cast<size_t>(3) * S);
    int32_t rc = qv_build_mrope_core(token_ids, S, gh.data(), gw.data(), num_refs, pos.data());
    if (rc != 0) return rc;

    try {
    /* ---- scratch arena layout ---- */
    size_t off = 0;
    const auto take = [&](size_t bytes) { const size_t o = off; off += align_up_256(bytes); return o; };
    const size_t o_x     = take(static_cast<size_t>(S) * kHidden * sizeof(__nv_bfloat16));
    const size_t o_norm  = take(static_cast<size_t>(S) * kHidden * sizeof(__nv_bfloat16));
    const size_t o_q     = take(static_cast<size_t>(S) * kHidden * sizeof(__nv_bfloat16));
    const size_t o_k     = take(static_cast<size_t>(S) * kKVHeads * kHeadDim * sizeof(__nv_bfloat16));
    const size_t o_v     = take(static_cast<size_t>(S) * kKVHeads * kHeadDim * sizeof(__nv_bfloat16));
    const size_t o_attn  = take(static_cast<size_t>(S) * kHidden * sizeof(__nv_bfloat16));
    const size_t o_gate  = take(static_cast<size_t>(S) * kMlp * sizeof(__nv_bfloat16));
    const size_t o_up    = take(static_cast<size_t>(S) * kMlp * sizeof(__nv_bfloat16));
    const size_t o_act   = take(static_cast<size_t>(S) * kMlp * sizeof(__nv_bfloat16));

    int Np_max = 0, Nm_max = 0, total_vis = 0;
    std::vector<int> np_img(num_refs), nm_img(num_refs);
    for (int i = 0; i < num_refs; ++i) {
        np_img[i] = (hb[i] / 16) * (wb[i] / 16);
        nm_img[i] = np_img[i] / 4;
        Np_max = std::max(Np_max, np_img[i]);
        Nm_max = std::max(Nm_max, nm_img[i]);
        total_vis += nm_img[i];
    }
    size_t o_vX=0,o_vNorm=0,o_vQKV=0,o_vAttn=0,o_vTmp=0,o_vFC=0,o_vDsN=0,o_vDsT=0,o_vDsO=0,o_vPosR=0,o_dP=0;
    size_t o_merged=0,o_ds0=0,o_ds1=0,o_ds2=0,o_ints=0,o_param=0;
    if (num_refs > 0) {
        o_vX    = take(static_cast<size_t>(Np_max) * kVitHidden * sizeof(__nv_bfloat16));
        o_vNorm = take(static_cast<size_t>(Np_max) * kVitHidden * sizeof(__nv_bfloat16));
        o_vQKV  = take(static_cast<size_t>(Np_max) * kVitQkvDim * sizeof(__nv_bfloat16));
        o_vAttn = take(static_cast<size_t>(Np_max) * kVitHidden * sizeof(__nv_bfloat16));
        o_vTmp  = take(static_cast<size_t>(Np_max) * kVitHidden * sizeof(__nv_bfloat16));
        o_vFC   = take(static_cast<size_t>(Np_max) * kVitIntermediate * sizeof(__nv_bfloat16));
        o_vDsN  = take(static_cast<size_t>(Nm_max) * kMergerInner * sizeof(__nv_bfloat16));
        o_vDsT  = take(static_cast<size_t>(Nm_max) * kMergerInner * sizeof(__nv_bfloat16));
        o_vDsO  = take(static_cast<size_t>(Nm_max) * kHidden * sizeof(__nv_bfloat16));
        o_vPosR = take(static_cast<size_t>(Np_max) * kVitHidden * sizeof(__nv_bfloat16));
        o_dP    = take(static_cast<size_t>(Np_max) * 1536u * sizeof(__nv_bfloat16));
        o_merged= take(static_cast<size_t>(total_vis) * kHidden * sizeof(__nv_bfloat16));
        o_ds0   = take(static_cast<size_t>(total_vis) * kHidden * sizeof(__nv_bfloat16));
        o_ds1   = take(static_cast<size_t>(total_vis) * kHidden * sizeof(__nv_bfloat16));
        o_ds2   = take(static_cast<size_t>(total_vis) * kHidden * sizeof(__nv_bfloat16));
        o_ints  = take((static_cast<size_t>(total_vis) + 2u*static_cast<size_t>(Np_max) + S + 8u) * sizeof(int));
    } else {
        o_ints  = take((static_cast<size_t>(S) + 8u) * sizeof(int));
    }
    o_param = take(16384u); /* BF16 param slot for per-layer norm weights */

    if (ctx->d_scratch_bytes < off || !ctx->d_scratch) {
        if (ctx->d_scratch) cudaFree(ctx->d_scratch);
        ctx->d_scratch = nullptr;
        void* p = nullptr;
        if (cudaMalloc(&p, off) != cudaSuccess) return -6;
        ctx->d_scratch = p;
        ctx->d_scratch_bytes = off;
    }
    if (S > kMaxSeq) return -9;
    if (!ctx->d_mrope_pos) {
        if (cudaMalloc(&ctx->d_mrope_pos, static_cast<size_t>(kMaxSeq) * 3u * sizeof(int32_t)) != cudaSuccess) return -6;
    }
    cudaMemcpyAsync(ctx->d_mrope_pos, pos.data(), static_cast<size_t>(3) * S * sizeof(int32_t),
                    cudaMemcpyHostToDevice, stream);

    uint8_t* arena = static_cast<uint8_t*>(ctx->d_scratch);
    auto bf = [&](size_t o) { return reinterpret_cast<__nv_bfloat16*>(arena + o); };
    auto ii = [&](size_t o) { return reinterpret_cast<int*>(arena + o); };

    __nv_bfloat16* d_x = bf(o_x), *d_norm = bf(o_norm), *d_q = bf(o_q), *d_k = bf(o_k),
                  *d_v = bf(o_v), *d_attn = bf(o_attn), *d_gate = bf(o_gate), *d_up = bf(o_up),
                  *d_act = bf(o_act), *d_param = bf(o_param);

    /* ---- ViT stage (runs once per vision encode; offloaded afterwards by default) ---- */
    std::unordered_map<std::string, const __nv_bfloat16*> vit_ptrs;
    if (num_refs > 0) {
        fdit::prefetch_tensors_by_prefix(ctx->mmap_file, ctx->data_base_off, ctx->tmap, "model.visual.");
        if (qv_upload_vit_arena(ctx, false, vit_ptrs) == 0) return -6;
    }

    std::vector<__nv_bfloat16> merged_host, ds_host[3];
    std::vector<int> vpos_host;
    if (num_refs > 0) {
        merged_host.resize(static_cast<size_t>(total_vis) * kHidden);
        for (int i = 0; i < 3; ++i) ds_host[i].resize(static_cast<size_t>(total_vis) * kHidden);
        vpos_host.resize(total_vis);

        __nv_bfloat16* vX = bf(o_vX), *vNorm = bf(o_vNorm), *vQKV = bf(o_vQKV),
                      *vAttn = bf(o_vAttn), *vTmp = bf(o_vTmp), *vFC = bf(o_vFC),
                      *vDsN = bf(o_vDsN), *vDsT = bf(o_vDsT), *vDsO = bf(o_vDsO),
                      *vPosR = bf(o_vPosR), *dP = bf(o_dP);
        int* vpos_dev = ii(o_ints);
        int* prow_dev = ii(o_ints + static_cast<size_t>(total_vis) * sizeof(int));
        int* pcol_dev = ii(o_ints + static_cast<size_t>(total_vis + Np_max) * sizeof(int));

        std::vector<float> rgb_src, rgb_norm;
        std::vector<__nv_bfloat16> Pbuf, posrows;
        std::vector<int> prow, pcol;
        int vis_off = 0;
        for (int ri = 0; ri < num_refs; ++ri) {
            const int H = ref_images[ri].height, W = ref_images[ri].width;
            rgb_src.assign(static_cast<size_t>(H) * W * 3u, 0.0f);
            if (ref_images[ri].is_device) {
                /* Device-resident ref: stage D2H first (explicit float byte count). Host vectors are
                 * never handed to a kernel directly. */
                cudaMemcpy(rgb_src.data(), ref_images[ri].rgb_hwc_host_or_dev,
                           static_cast<size_t>(H) * W * 3u * sizeof(float), cudaMemcpyDeviceToHost);
            } else {
                memcpy(rgb_src.data(), ref_images[ri].rgb_hwc_host_or_dev,
                       static_cast<size_t>(H) * W * 3u * sizeof(float));
            }
            rgb_norm.assign(static_cast<size_t>(hb[ri]) * wb[ri] * 3u, 0.0f);
            qv_resize_bilinear_rgb(rgb_src.data(), W, H, rgb_norm.data(), wb[ri], hb[ri]);
            for (float& v : rgb_norm) v = (v - 0.5f) / 0.5f; /* [-1,+1] */

            qv_build_patch_buffer(rgb_norm.data(), hb[ri], wb[ri], Pbuf);
            /* pos_embed is interpolated ON THE HOST: read it from the CPU mmap (never dereference
             * the device arena pointer on the host!). */
            const auto* pei = qv_find(ctx, "model.visual.pos_embed.weight");
            if (!pei || pei->dtype != "BF16") return -6;
            const __nv_bfloat16* pos_table = reinterpret_cast<const __nv_bfloat16*>(qv_tensor_ptr(ctx, *pei));
            qv_emit_pos_rows(pos_table, hb[ri] / 16, wb[ri] / 16, hb[ri] / 16, wb[ri] / 16, posrows);
            prow.resize(static_cast<size_t>(np_img[ri]));
            pcol.resize(static_cast<size_t>(np_img[ri]));
            {
                const int ghf = hb[ri] / 16, gwf = wb[ri] / 16;
                size_t j = 0;
                for (int mr = 0; mr < ghf / 2; ++mr)
                    for (int mc = 0; mc < gwf / 2; ++mc)
                        for (int ty = 0; ty < 2; ++ty)
                            for (int tx = 0; tx < 2; ++tx) {
                                prow[j] = mr * 2 + ty;
                                pcol[j] = mc * 2 + tx;
                                ++j;
                            }
            }
            const int Np = np_img[ri], Nm = nm_img[ri];

            cudaMemcpyAsync(dP, Pbuf.data(), static_cast<size_t>(Np) * 1536u * sizeof(__nv_bfloat16),
                            cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(vPosR, posrows.data(), static_cast<size_t>(Np) * kVitHidden * sizeof(__nv_bfloat16),
                            cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(prow_dev, prow.data(), static_cast<size_t>(Np) * sizeof(int),
                            cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(pcol_dev, pcol.data(), static_cast<size_t>(Np) * sizeof(int),
                            cudaMemcpyHostToDevice, stream);

            /* patch_embed: Linear(1536->1152)+bias then bilinear-interpolated pos_embed add. */
            qv_launch_gemm(dP, vit_ptrs["model.visual.patch_embed.proj.weight"],
                           vit_ptrs["model.visual.patch_embed.proj.bias"], nullptr,
                           vX, Np, kVitHidden, 1536, true, false, stream);
            qv_launch_add(vX, vPosR, static_cast<size_t>(Np) * kVitHidden, stream);

            const std::string bp = "model.visual.blocks.";
            for (int blk = 0; blk < kVitDepth; ++blk) {
                const std::string pre = bp + std::to_string(blk) + ".";
                qv_launch_ln(vX, vit_ptrs[pre + "norm1.weight"], vit_ptrs[pre + "norm1.bias"],
                             vNorm, Np, kVitHidden, kLnEps, stream);
                qv_launch_gemm(vNorm, vit_ptrs[pre + "attn.qkv.weight"], vit_ptrs[pre + "attn.qkv.bias"],
                               nullptr, vQKV, Np, kVitQkvDim, kVitHidden, true, false, stream);
                qv_launch_vit_rope(vQKV, prow_dev, pcol_dev, Np, stream);
                /* Fused qkv rows stride by kVitQkvDim (3456), NOT by heads*D: pass explicit strides. */
                qv_launch_attn(vQKV, vQKV + kVitHidden, vQKV + 2 * kVitHidden, vAttn,
                               Np, kVitHeads, kVitHeads, kVitHeadDim, false,
                               kVitQkvDim, kVitQkvDim, kVitQkvDim, stream);
                qv_launch_gemm(vAttn, vit_ptrs[pre + "attn.proj.weight"], vit_ptrs[pre + "attn.proj.bias"],
                               nullptr, vTmp, Np, kVitHidden, kVitHidden, true, false, stream);
                qv_launch_add(vX, vTmp, static_cast<size_t>(Np) * kVitHidden, stream);
                qv_launch_ln(vX, vit_ptrs[pre + "norm2.weight"], vit_ptrs[pre + "norm2.bias"],
                             vNorm, Np, kVitHidden, kLnEps, stream);
                qv_launch_gemm(vNorm, vit_ptrs[pre + "mlp.linear_fc1.weight"], vit_ptrs[pre + "mlp.linear_fc1.bias"],
                               nullptr, vFC, Np, kVitIntermediate, kVitHidden, true, false, stream);
                qv_launch_bias_act(vFC, nullptr, Np, kVitIntermediate, 1 /*gelu tanh*/, stream);
                qv_launch_gemm(vFC, vit_ptrs[pre + "mlp.linear_fc2.weight"], vit_ptrs[pre + "mlp.linear_fc2.bias"],
                               nullptr, vTmp, Np, kVitHidden, kVitIntermediate, true, false, stream);
                qv_launch_add(vX, vTmp, static_cast<size_t>(Np) * kVitHidden, stream);

                if (blk == kDeepstackIdx[0] || blk == kDeepstackIdx[1] || blk == kDeepstackIdx[2]) {
                    const int di = (blk == kDeepstackIdx[0]) ? 0 : (blk == kDeepstackIdx[1]) ? 1 : 2;
                    const std::string dp = "model.visual.deepstack_merger_list." + std::to_string(di) + ".";
                    /* POST-shuffle LayerNorm(4608): merge-block-contiguous rows of X viewed [Nm,4608]. */
                    qv_launch_ln(vX, vit_ptrs[dp + "norm.weight"], vit_ptrs[dp + "norm.bias"],
                                 vDsN, Nm, kMergerInner, kLnEps, stream);
                    qv_launch_gemm(vDsN, vit_ptrs[dp + "linear_fc1.weight"], vit_ptrs[dp + "linear_fc1.bias"],
                                   nullptr, vDsT, Nm, kMergerInner, kMergerInner, true, false, stream);
                    qv_launch_bias_act(vDsT, nullptr, Nm, kMergerInner, 2 /*gelu exact*/, stream);
                    qv_launch_gemm(vDsT, vit_ptrs[dp + "linear_fc2.weight"], vit_ptrs[dp + "linear_fc2.bias"],
                                   nullptr, vDsO, Nm, kHidden, kMergerInner, true, false, stream);
                    cudaMemcpyAsync(ds_host[di].data() + static_cast<size_t>(vis_off) * kHidden,
                                    vDsO,
                                    static_cast<size_t>(Nm) * kHidden * sizeof(__nv_bfloat16),
                                    cudaMemcpyDeviceToHost, stream);
                }
            }
            /* Main merger AFTER block 26: PRE-shuffle LayerNorm(1152) BEFORE reshape [-1,4608]. */
            {
                const std::string mp = "model.visual.merger.";
                qv_launch_ln(vX, vit_ptrs[mp + "norm.weight"], vit_ptrs[mp + "norm.bias"],
                             vNorm, Np, kVitHidden, kLnEps, stream);
                qv_launch_gemm(vNorm, vit_ptrs[mp + "linear_fc1.weight"], vit_ptrs[mp + "linear_fc1.bias"],
                               nullptr, vDsT, Nm, kMergerInner, kMergerInner, true, false, stream);
                qv_launch_bias_act(vDsT, nullptr, Nm, kMergerInner, 2 /*gelu exact*/, stream);
                qv_launch_gemm(vDsT, vit_ptrs[mp + "linear_fc2.weight"], vit_ptrs[mp + "linear_fc2.bias"],
                               nullptr, vDsO, Nm, kHidden, kMergerInner, true, false, stream);
                cudaMemcpyAsync(merged_host.data() + static_cast<size_t>(vis_off) * kHidden,
                                vDsO,
                                static_cast<size_t>(Nm) * kHidden * sizeof(__nv_bfloat16),
                                cudaMemcpyDeviceToHost, stream);
            }
            for (int j = 0; j < Nm; ++j) vpos_host[vis_off + j] = spans[ri].first + j;
            vis_off += Nm;
        }
        cudaStreamSynchronize(stream);
        cudaMemcpyAsync(bf(o_merged), merged_host.data(),
                        static_cast<size_t>(total_vis) * kHidden * sizeof(__nv_bfloat16),
                        cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(bf(o_ds0), ds_host[0].data(),
                        static_cast<size_t>(total_vis) * kHidden * sizeof(__nv_bfloat16),
                        cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(bf(o_ds1), ds_host[1].data(),
                        static_cast<size_t>(total_vis) * kHidden * sizeof(__nv_bfloat16),
                        cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(bf(o_ds2), ds_host[2].data(),
                        static_cast<size_t>(total_vis) * kHidden * sizeof(__nv_bfloat16),
                        cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(ii(o_ints), vpos_host.data(),
                        static_cast<size_t>(total_vis) * sizeof(int),
                        cudaMemcpyHostToDevice, stream);
        if (ctx->cfg.offload_vit_after_encode && ctx->d_vit_arena) {
            cudaFree(ctx->d_vit_arena);
            ctx->d_vit_arena = nullptr;
            ctx->d_vit_arena_bytes = 0;
            ctx->vit_ready = false;
        }
    }

    /* ---- LLM trunk: CPU-mmap INT8 embed -> 36 streamed layers -> layer-35 PRE-norm output ---- */
    const auto* emb_w = qv_find(ctx, "model.embed_tokens.weight");
    const auto* emb_s = qv_find(ctx, "model.embed_tokens.weight_scale");
    if (!emb_w || !emb_s) return -6;
    {
        const int8_t* ew = reinterpret_cast<const int8_t*>(qv_tensor_ptr(ctx, *emb_w));
        const float* es = reinterpret_cast<const float*>(qv_tensor_ptr(ctx, *emb_s));
        std::vector<__nv_bfloat16> xh(static_cast<size_t>(S) * kHidden);
        std::vector<float> emb_scratch(static_cast<size_t>(kHidden));
        const bool emb_convrot = qv_convrot_flag(ctx, "model.embed_tokens") && (kHidden % 256 == 0);
        const int emb_groups = kHidden / 256;
        for (int s = 0; s < S; ++s) {
            const int tok = token_ids[s];
            if (tok < 0 || tok >= 151936) return -9;
            const float sc = es[tok];
            __nv_bfloat16* row = xh.data() + static_cast<size_t>(s) * kHidden;
            const int8_t* wr = ew + static_cast<size_t>(tok) * kHidden;
            for (int d = 0; d < kHidden; ++d) emb_scratch[d] = static_cast<float>(wr[d]) * sc;
            /* embed_tokens is ConvRot-quantized: un-rotate each 256-group on host (self-inverse). */
            if (emb_convrot) qv_fwht256_host_row(emb_scratch.data(), emb_groups);
            for (int d = 0; d < kHidden; ++d) row[d] = qv_f32_to_bf16_host(emb_scratch[d]);
        }
        cudaMemcpyAsync(d_x, xh.data(), static_cast<size_t>(S) * kHidden * sizeof(__nv_bfloat16),
                        cudaMemcpyHostToDevice, stream);
        /* Scatter merged ViT embeddings into the sequence at their image-token positions. */
        if (total_vis > 0) {
            qv_scatter_rows_kernel<<<total_vis, 256, 0, stream>>>(d_x, bf(o_merged), ii(o_ints),
                                                                  total_vis, kHidden);
        }
    }

    fdit::prefetch_tensors_by_prefix(ctx->mmap_file, ctx->data_base_off, ctx->tmap, "model.layers.0.");
    for (int li = 0; li < kLlmLayers; ++li) {
        if (li + 1 < kLlmLayers) {
            fdit::prefetch_tensors_by_prefix(ctx->mmap_file, ctx->data_base_off, ctx->tmap,
                                             "model.layers." + std::to_string(li + 1) + ".");
        }
        const std::string pre = "model.layers." + std::to_string(li) + ".";
        const int32_t rc2 = qv_llm_layer_stream(ctx, pre, d_x, d_norm, d_q, d_k, d_v, d_attn,
                                                d_gate, d_up, d_act, d_param, S, stream);
        if (rc2) return rc2;

        /* DeepStack residual injection IMMEDIATELY AFTER full LLM layers {0,1,2} (post-MLP):
         * x[visual_pos[j]] += deepstack[i][j]. */
        if (li < 3 && total_vis > 0) {
            const __nv_bfloat16* dsb = bf(li == 0 ? o_ds0 : (li == 1 ? o_ds1 : o_ds2));
            qv_deepstack_inject_kernel<<<total_vis, 256, 0, stream>>>(d_x, dsb, ii(o_ints), total_vis,
                                                                      kHidden);
        }
    }
    /* Layer-35 output taken BEFORE model.norm (layer_norm_hidden_state=False; lm_head skipped). */

    /* ---- Output slicing: strip before second <|im_start|>, drop image spans when keep==0 ---- */
    const int b = qv_find_second_im_start(token_ids, S);
    if (b < 0) return -9;
    std::vector<char> dropped(static_cast<size_t>(S), 0);
    std::vector<int> rec_spans;
    for (size_t si = 0; si < spans.size(); ++si) {
        if (spans[si].first >= b && !ctx->cfg.keep_vision_tokens) {
            rec_spans.push_back(static_cast<int>(si));
            for (int s = spans[si].first; s < spans[si].second; ++s) dropped[static_cast<size_t>(s)] = 1;
        }
    }
    std::vector<int> idx;
    idx.reserve(static_cast<size_t>(S));
    int slots[FDIT_QWEN3VL_TE_MAX_IMAGE_SLOTS] = {0};
    int nslots = 0;
    int surv = 0;
    for (int s = b; s < S; ++s) {
        bool is_rec_start = false;
        for (int si : rec_spans) if (spans[static_cast<size_t>(si)].first == s) { is_rec_start = true; break; }
        if (is_rec_start && nslots < FDIT_QWEN3VL_TE_MAX_IMAGE_SLOTS) slots[nslots++] = surv;
        if (!dropped[static_cast<size_t>(s)]) { idx.push_back(s); ++surv; }
    }
    const int out_len = static_cast<int>(idx.size());
    if (out_len <= 0 || out_len > max_out_tokens) return -9;

    if (!ctx->d_idx_dev || ctx->d_idx_cap < S) {
        if (ctx->d_idx_dev) cudaFree(ctx->d_idx_dev);
        ctx->d_idx_dev = nullptr;
        if (cudaMalloc(&ctx->d_idx_dev, static_cast<size_t>(S) * sizeof(int)) != cudaSuccess) return -6;
        ctx->d_idx_cap = S;
    }
    cudaMemcpyAsync(ctx->d_idx_dev, idx.data(), static_cast<size_t>(out_len) * sizeof(int),
                    cudaMemcpyHostToDevice, stream);
    qv_gather_rows_f32_kernel<<<out_len, 256, 0, stream>>>(d_x, ctx->d_idx_dev,
                                                           out_hidden_f32_dev, out_len, kHidden);

    out_meta->out_seq_len = out_len;
    out_meta->hidden_dim = kHidden;
    out_meta->num_image_slots = nslots;
    for (int i = 0; i < nslots; ++i) out_meta->image_slots[i] = slots[i];
    return 0;
    } catch (...) { return -6; }
}

FDIT_API int32_t fdit_qwen3vl_te_encode_multilayer_f32(
    FditQwen3VlTe* ctx,
    const int32_t* token_ids,
    int num_tokens,
    const int32_t* tap_layers,
    int num_taps,
    int layout_mode,
    float* out_hidden_f32_dev,
    int max_out_tokens,
    cudaStream_t stream)
{
    /* Fail-closed argument validation (never dereferences ctx before this point). */
    if (!ctx || !token_ids || !tap_layers || !out_hidden_f32_dev) return -1;
    if (num_tokens <= 0 || num_tokens > max_out_tokens) return -1;
    if (num_taps < 1 || num_taps > kLlmLayers) return -1;
    if (layout_mode != 0 && layout_mode != 1) return -1;
    int max_layer = 0;
    for (int t = 0; t < num_taps; ++t) {
        const int L = tap_layers[t];
        if (L < 0 || L >= kLlmLayers) return -1;
        if (L > max_layer) max_layer = L;
    }
    const int S = num_tokens;
    if (S > kMaxSeq) return -9;

    /* Text-only 1D->3D M-RoPE positions: (p, p, p) for p = 0..S-1. NO image slots, NO DeepStack. */
    std::vector<int32_t> pos(static_cast<size_t>(3) * S);
    for (int s = 0; s < S; ++s) {
        pos[s] = s;
        pos[S + s] = s;
        pos[2 * S + s] = s;
    }

    try {
    /* ---- scratch arena layout (text-only subset of the encode_tokens_f32 arena) ---- */
    size_t off = 0;
    const auto take = [&](size_t bytes) { const size_t o = off; off += align_up_256(bytes); return o; };
    const size_t o_x     = take(static_cast<size_t>(S) * kHidden * sizeof(__nv_bfloat16));
    const size_t o_norm  = take(static_cast<size_t>(S) * kHidden * sizeof(__nv_bfloat16));
    const size_t o_q     = take(static_cast<size_t>(S) * kHidden * sizeof(__nv_bfloat16));
    const size_t o_k     = take(static_cast<size_t>(S) * kKVHeads * kHeadDim * sizeof(__nv_bfloat16));
    const size_t o_v     = take(static_cast<size_t>(S) * kKVHeads * kHeadDim * sizeof(__nv_bfloat16));
    const size_t o_attn  = take(static_cast<size_t>(S) * kHidden * sizeof(__nv_bfloat16));
    const size_t o_gate  = take(static_cast<size_t>(S) * kMlp * sizeof(__nv_bfloat16));
    const size_t o_up    = take(static_cast<size_t>(S) * kMlp * sizeof(__nv_bfloat16));
    const size_t o_act   = take(static_cast<size_t>(S) * kMlp * sizeof(__nv_bfloat16));
    const size_t o_param = take(16384u); /* BF16 param slot for per-layer norm weights */

    if (ctx->d_scratch_bytes < off || !ctx->d_scratch) {
        if (ctx->d_scratch) cudaFree(ctx->d_scratch);
        ctx->d_scratch = nullptr;
        void* p = nullptr;
        if (cudaMalloc(&p, off) != cudaSuccess) return -6;
        ctx->d_scratch = p;
        ctx->d_scratch_bytes = off;
    }
    if (!ctx->d_mrope_pos) {
        if (cudaMalloc(&ctx->d_mrope_pos, static_cast<size_t>(kMaxSeq) * 3u * sizeof(int32_t)) != cudaSuccess) return -6;
    }
    /* Blocking H2D copy: the stack vector pos stays alive for the whole copy (no UAF when
     * `stream` is a non-default stream that outlives this frame). Explicit element byte count. */
    if (cudaMemcpy(ctx->d_mrope_pos, pos.data(), static_cast<size_t>(3) * S * sizeof(int32_t),
                   cudaMemcpyHostToDevice) != cudaSuccess) return -6;

    uint8_t* arena = static_cast<uint8_t*>(ctx->d_scratch);
    auto bf = [&](size_t o) { return reinterpret_cast<__nv_bfloat16*>(arena + o); };

    __nv_bfloat16* d_x = bf(o_x), *d_norm = bf(o_norm), *d_q = bf(o_q), *d_k = bf(o_k),
                  *d_v = bf(o_v), *d_attn = bf(o_attn), *d_gate = bf(o_gate), *d_up = bf(o_up),
                  *d_act = bf(o_act), *d_param = bf(o_param);

    /* ---- LLM trunk input: CPU-mmap INT8 embed dequantized on host (same path as encode_tokens_f32,
     * minus the ViT scatter — text-only mode never loads the ViT). ---- */
    const auto* emb_w = qv_find(ctx, "model.embed_tokens.weight");
    const auto* emb_s = qv_find(ctx, "model.embed_tokens.weight_scale");
    if (!emb_w || !emb_s) return -6;
    {
        const int8_t* ew = reinterpret_cast<const int8_t*>(qv_tensor_ptr(ctx, *emb_w));
        const float* es = reinterpret_cast<const float*>(qv_tensor_ptr(ctx, *emb_s));
        std::vector<__nv_bfloat16> xh(static_cast<size_t>(S) * kHidden);
        std::vector<float> emb_scratch(static_cast<size_t>(kHidden));
        const bool emb_convrot = qv_convrot_flag(ctx, "model.embed_tokens") && (kHidden % 256 == 0);
        const int emb_groups = kHidden / 256;
        for (int s = 0; s < S; ++s) {
            const int tok = token_ids[s];
            if (tok < 0 || tok >= 151936) return -9;
            const float sc = es[tok];
            __nv_bfloat16* row = xh.data() + static_cast<size_t>(s) * kHidden;
            const int8_t* wr = ew + static_cast<size_t>(tok) * kHidden;
            for (int d = 0; d < kHidden; ++d) emb_scratch[d] = static_cast<float>(wr[d]) * sc;
            /* embed_tokens is ConvRot-quantized: un-rotate each 256-group on host (self-inverse). */
            if (emb_convrot) qv_fwht256_host_row(emb_scratch.data(), emb_groups);
            for (int d = 0; d < kHidden; ++d) row[d] = qv_f32_to_bf16_host(emb_scratch[d]);
        }
        /* Blocking H2D copy: xh stays alive for the whole copy (no UAF on non-default streams). */
        if (cudaMemcpy(d_x, xh.data(), static_cast<size_t>(S) * kHidden * sizeof(__nv_bfloat16),
                       cudaMemcpyHostToDevice) != cudaSuccess) return -6;
    }

    /* ---- Streamed trunk, early-stopped at max_layer; scatter every tap at its layer's
     * post-block hidden state (BEFORE model.norm). Duplicate tap_layers entries are handled by
     * writing every matching t slot independently. ---- */
    for (int li = 0; li <= max_layer; ++li) {
        const std::string pre = "model.layers." + std::to_string(li) + ".";
        const int32_t rc2 = qv_llm_layer_stream(ctx, pre, d_x, d_norm, d_q, d_k, d_v, d_attn,
                                                d_gate, d_up, d_act, d_param, S, stream);
        if (rc2) return rc2;
        for (int t = 0; t < num_taps; ++t) {
            if (tap_layers[t] == li) {
                qv_scatter_tap_f32_kernel<<<S, 256, 0, stream>>>(d_x, out_hidden_f32_dev,
                                                                 S, kHidden, num_taps, t,
                                                                 layout_mode);
            }
        }
    }
    return 0;
    } catch (...) { return -6; }
}

} /* extern "C" */

/* Gather surviving token rows into caller-owned device f32 buffer [out_len, H]. */
static __global__ void qv_gather_rows_f32_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int* __restrict__ idx,
    float* __restrict__ dst,
    int out_len, int H)
{
    const int j = blockIdx.x;
    if (j >= out_len) return;
    const int s = idx[j];
    const __nv_bfloat16* srow = src + static_cast<size_t>(s) * H;
    float* drow = dst + static_cast<size_t>(j) * H;
    for (int i = threadIdx.x; i < H; i += blockDim.x) drow[i] = qv_bf16_to_f32(srow[i]);
}

/* Scatter one tap's post-block hidden state [S, H] into the caller-owned device f32 multi-tap
 * buffer. layout_mode == 0: out[s, h, t] (feature-major, tap-fastest — Ideogram 4.6 permute(1,2,3,0));
 * layout_mode == 1: out[s, t, h] (tap-outer, feature-fastest). One block per token row. */
static __global__ void qv_scatter_tap_f32_kernel(
    const __nv_bfloat16* __restrict__ d_h,
    float* __restrict__ d_out,
    int S, int H, int num_taps, int tap_idx, int layout_mode)
{
    const int s = blockIdx.x;
    if (s >= S) return;
    const __nv_bfloat16* hrow = d_h + static_cast<size_t>(s) * H;
    if (layout_mode == 0) {
        float* orow = d_out + static_cast<size_t>(s) * (static_cast<size_t>(H) * num_taps);
        for (int h = threadIdx.x; h < H; h += blockDim.x)
            orow[static_cast<size_t>(h) * num_taps + tap_idx] = __bfloat162float(hrow[h]);
    } else {
        float* orow = d_out + static_cast<size_t>(s) * (static_cast<size_t>(num_taps) * H)
                             + static_cast<size_t>(tap_idx) * H;
        for (int h = threadIdx.x; h < H; h += blockDim.x)
            orow[h] = __bfloat162float(hrow[h]);
    }
}

/* INT8 rowwise-symmetric dequant: w_bf16[n,k] = i8[n,k] * scale[n]. Explicit element counts. */
static __global__ void qv_dequant_i8_kernel(
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ scale,
    __nv_bfloat16* __restrict__ w_bf16,
    int N, int K)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(N) * K;
    if (i >= total) return;
    const int row = static_cast<int>(i / static_cast<size_t>(K));
    w_bf16[i] = qv_f32_to_bf16_host(static_cast<float>(w_i8[i]) * scale[row]);
}

/* Tiled online-softmax attention over separate q/k/v buffers ([S, heads*D] each).
 * GQA-aware (kv_heads divides heads). causal != 0 -> prefix mask (LLM); 0 -> bidirectional (ViT).
 * One block per (query token, head); KV staged through 32-key smem tiles. Register/smem only. */
static __global__ void qv_attn_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    __nv_bfloat16* __restrict__ O,
    int S, int num_heads, int kv_heads, int D, int causal,
    int qs, int ks, int vs)
{
    extern __shared__ float smem[]; /* layout: sQ[D], sK[32*D], sV[32*D], sScore[32], sP[32], sRed[4] */
    float* sQ = smem;
    float* sK = smem + D;
    float* sV = sK + 32 * D;
    float* sScore = sV + 32 * D;
    float* sP = sScore + 32;
    float* sRed = sP + 32;

    const int q_idx = blockIdx.x;
    const int head = blockIdx.y;
    if (q_idx >= S || head >= num_heads) return;
    const int kv_head = head / (num_heads / kv_heads);
    const int tid = threadIdx.x;
    const int nthr = blockDim.x;

    /* stage query vector (qs = element stride between consecutive token rows of Q) */
    for (int d = tid; d < D; d += nthr) {
        sQ[d] = qv_bf16_to_f32(Q[static_cast<size_t>(q_idx) * qs + head * D + d]);
    }
    __syncthreads();

    float m_run = -1e30f, l_run = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f; /* two accumulators cover D <= 128 with 2 elems/thread max */
    const int limit = causal ? ((q_idx + 1 < S) ? (q_idx + 1) : S) : S;

    for (int t0 = 0; t0 < limit; t0 += 32) {
        const int rem = limit - t0;
        const int tn = (rem < 32) ? rem : 32;
        /* stage K/V tile [tn, D] */
        for (int idx2 = tid; idx2 < tn * D; idx2 += nthr) {
            const int r = idx2 / D, c = idx2 % D;
            const size_t gk = static_cast<size_t>(t0 + r) * ks + static_cast<size_t>(kv_head) * D + c;
            const size_t gv = static_cast<size_t>(t0 + r) * vs + static_cast<size_t>(kv_head) * D + c;
            sK[r * D + c] = qv_bf16_to_f32(K[gk]);
            sV[r * D + c] = qv_bf16_to_f32(V[gv]);
        }
        __syncthreads();
        /* scores: one warp per key, lane-parallel dot product */
        const int lane = tid & 31;
        const int wid = tid >> 5;
        const int nwarp = nthr >> 5;
        for (int j = wid; j < tn; j += nwarp) {
            float part = 0.0f;
            for (int d = lane; d < D; d += 32) part += sQ[d] * sK[j * D + d];
            unsigned mask = 0xffffffffu;
            for (int o = 16; o > 0; o >>= 1) part += __shfl_down_sync(mask, part, o);
            if (lane == 0) sScore[j] = part / sqrtf(static_cast<float>(D));
        }
        __syncthreads();
        /* online softmax update (thread 0 reduces tile) */
        if (tid == 0) {
            float tm = -1e30f;
            for (int j = 0; j < tn; ++j) tm = fmaxf(tm, sScore[j]);
            const float m_new = fmaxf(m_run, tm);
            float l_sum = 0.0f;
            for (int j = 0; j < tn; ++j) {
                const float p = expf(sScore[j] - m_new);
                sP[j] = p;
                l_sum += p;
            }
            const float scale_old = expf(m_run - m_new);
            l_run = l_run * scale_old + l_sum;
            m_run = m_new;
            sRed[0] = scale_old;
            sRed[1] = l_run;   /* broadcast running normalizer to ALL threads */
        }
        __syncthreads();
        const float scale_old = sRed[0];
        l_run = sRed[1];       /* every thread sees the updated normalizer (fixes zero-O writes) */
        acc0 *= scale_old;
        acc1 *= scale_old;
        /* PV accumulation: each thread owns output elems tid and tid+nthr (D <= 128, nthr=128 -> one each) */
        for (int j = 0; j < tn; ++j) {
            const float p = sP[j];
            if (tid < D) {
                acc0 += p * sV[j * D + tid];
                if (tid + nthr < D) acc1 += p * sV[j * D + tid + nthr];
            }
        }
        __syncthreads();
    }

    if (l_run > 0.0f) {
        const float inv = 1.0f / l_run;
        if (tid < D) O[(static_cast<size_t>(q_idx) * num_heads + head) * D + tid] = qv_f32_to_bf16_host(acc0 * inv);
        if (tid + nthr < D) O[(static_cast<size_t>(q_idx) * num_heads + head) * D + tid + nthr] = qv_f32_to_bf16_host(acc1 * inv);
    }
}

/* ============================================================================
 * FD-W31v Speed-of-Light pure-PTX BF16 tensor-core FlashAttention-2 (sm >= 80).
 * One block = 64 query rows x one head; block = 128 threads (4 warps x 16 query
 * rows); Bc = 32 keys/tile. SMEM: sQ[64][D_PAD+8] + reused sKV[32][D_PAD+8]
 * BF16 (<= 26.1 KB). Instantiated for <128,128,8> (LLM causal GQA 32Q/8KV)
 * and <72,80,5> (ViT bidirectional 16Q/16KV). Explicit row strides qs/ks/vs
 * (ViT passes qs=ks=vs=3456); GQA kv_head = head / (num_heads / kv_heads).
 * Padded dims D_HEAD..D_PAD-1 are explicitly zeroed so the K_STEPS MMA sees
 * exact zeros; FP32 scores are scaled by scale_log2 ONCE after the ks loop.
 * ==========================================================================*/
template <int D_HEAD, int D_PAD, int K_STEPS>
static __global__ void __launch_bounds__(128, 2) qv_attn_fa2_sol_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ Kbuf,
    const __nv_bfloat16* __restrict__ Vbuf,
    __nv_bfloat16* O,
    int S, int num_heads, int kv_heads, int causal,
    int qs, int ks, int vs)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __shared__ __align__(16) __nv_bfloat16 sQ[64][D_PAD + 8];
    __shared__ __align__(16) __nv_bfloat16 sKV[32][D_PAD + 8];

    const int q_block = blockIdx.x * 64;
    const int head = blockIdx.y;
    const int kv_head = head / (num_heads / kv_heads);
    const int tid = threadIdx.x;                 /* 0..127 */
    const int warp = tid >> 5;                   /* 0..3 -> query rows warp*16 .. warp*16+15 */
    const int lane = tid & 31;
    const int gid = lane >> 2;                   /* fragment row group 0..7 */
    const int tig = lane & 3;                    /* thread-in-group id 0..3 */

    /* ---- Phase 1: stage Q [64 rows x D_HEAD] as ONE uint4 (8 BF16) per idx over
     * 64*(D_HEAD/8) chunks; explicitly zero padded cols D_HEAD..D_PAD-1. ---- */
    {
        const int nchunks = 64 * (D_HEAD / 8);
        for (int idx = tid; idx < nchunks; idx += 128) {
            const int r = idx / (D_HEAD / 8);
            const int c = (idx % (D_HEAD / 8)) * 8;
            const int gr = q_block + r;
            __nv_bfloat16* dst = &sQ[r][c];
            if (gr < S) {
                *reinterpret_cast<uint4*>(dst) =
                    *reinterpret_cast<const uint4*>(Q + static_cast<size_t>(gr) * qs + head * D_HEAD + c);
            } else {
                #pragma unroll
                for (int e = 0; e < 8; ++e) dst[e] = __nv_bfloat16{0};
            }
        }
        if (D_HEAD != D_PAD) {                   /* ViT D=72: zero cols 72..79 exactly */
            for (int r = tid; r < 64; r += 128) {
                #pragma unroll
                for (int c = D_HEAD; c < D_PAD; ++c) sQ[r][c] = __nv_bfloat16{0};
            }
        }
    }
    __syncthreads();

    /* Cooperative K/V tile load [32 rows x D_HEAD] into sKV (+ exact zero pad dims). */
    const auto load_kv = [&](const __nv_bfloat16* src, int stride, int t0) {
        const int nchunks = 32 * (D_HEAD / 8);
        for (int idx = tid; idx < nchunks; idx += 128) {
            const int r = idx / (D_HEAD / 8);
            const int c = (idx % (D_HEAD / 8)) * 8;
            const int gr = t0 + r;
            __nv_bfloat16* dst = &sKV[r][c];
            if (gr < S) {
                *reinterpret_cast<uint4*>(dst) =
                    *reinterpret_cast<const uint4*>(src + static_cast<size_t>(gr) * stride + kv_head * D_HEAD + c);
            } else {
                #pragma unroll
                for (int e = 0; e < 8; ++e) dst[e] = __nv_bfloat16{0};
            }
        }
        if (D_HEAD != D_PAD) {
            for (int r = tid; r < 32; r += 128) {
                #pragma unroll
                for (int c = D_HEAD; c < D_PAD; ++c) sKV[r][c] = __nv_bfloat16{0};
            }
        }
    };

    float m_run[2] = {-1e30f, -1e30f};           /* running row max: rows gid / gid+8 of this warp band */
    float l_run[2] = {0.0f, 0.0f};               /* running row softmax normalizer */
    float oacc[D_PAD / 8][4];                    /* PV accumulator: one m16n8 tile per output dim octet */
    #pragma unroll
    for (int t = 0; t < D_PAD / 8; ++t) {
        oacc[t][0] = 0.0f; oacc[t][1] = 0.0f; oacc[t][2] = 0.0f; oacc[t][3] = 0.0f;
    }

    const int kv_end = causal ? ((q_block + 64 < S) ? (q_block + 64) : S) : S;
    const float scale_log2 = rsqrtf(static_cast<float>(D_HEAD)) * 1.4426950408889634f;
    const unsigned full_mask = 0xffffffffu;

    for (int t0 = 0; t0 < kv_end; t0 += 32) {
        load_kv(Kbuf, ks, t0);
        __syncthreads();

        /* ---- Q @ K^T: per-warp [16 rows x 32 keys] via K_STEPS m16n8k16 MMAs ---- */
        float s[4][4];                           /* [n-tile][c0..c3]: rows gid/gid+8, keys tig*2/+1 */
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s[nt][0] = 0.0f; s[nt][1] = 0.0f; s[nt][2] = 0.0f; s[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int kk = 0; kk < K_STEPS; ++kk) {
            const int kb = kk * 16;
            uint32_t af[4], bf[4][2];
            af[0] = *reinterpret_cast<const uint32_t*>(&sQ[warp * 16 + gid][kb + tig * 2]);
            af[1] = *reinterpret_cast<const uint32_t*>(&sQ[warp * 16 + gid + 8][kb + tig * 2]);
            af[2] = *reinterpret_cast<const uint32_t*>(&sQ[warp * 16 + gid][kb + tig * 2 + 8]);
            af[3] = *reinterpret_cast<const uint32_t*>(&sQ[warp * 16 + gid + 8][kb + tig * 2 + 8]);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                bf[nt][0] = *reinterpret_cast<const uint32_t*>(&sKV[nt * 8 + gid][kb + tig * 2]);
                bf[nt][1] = *reinterpret_cast<const uint32_t*>(&sKV[nt * 8 + gid][kb + tig * 2 + 8]);
            }
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(s[nt][0]), "+f"(s[nt][1]), "+f"(s[nt][2]), "+f"(s[nt][3])
                    : "r"(af[0]), "r"(af[1]), "r"(af[2]), "r"(af[3]),
                      "r"(bf[nt][0]), "r"(bf[nt][1]));
            }
        }
        /* Scale FP32 scores ONCE after the ks loop (log2-domain for exp2f). */
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s[nt][0] *= scale_log2; s[nt][1] *= scale_log2;
            s[nt][2] *= scale_log2; s[nt][3] *= scale_log2;
        }

        /* Causal masking (k > row) + tail masking (k >= S); skipped on interior full tiles. */
        const bool partial = (t0 + 32 > kv_end);
        const bool diag = causal && (t0 + 31 > q_block);
        if (partial || diag) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int ka = t0 + nt * 8 + tig * 2;
                const int kb2 = ka + 1;
                const int ra = q_block + warp * 16 + gid;
                const int rb = ra + 8;
                if (ka >= S || (causal && ka > ra)) s[nt][0] = -1e30f;
                if (kb2 >= S || (causal && kb2 > ra)) s[nt][1] = -1e30f;
                if (ka >= S || (causal && ka > rb)) s[nt][2] = -1e30f;
                if (kb2 >= S || (causal && kb2 > rb)) s[nt][3] = -1e30f;
            }
        }

        /* Online softmax update per row pair (butterfly reduce across the 4 lanes
         * of each row group; shuffled results bound to const locals first). */
        float tm_a = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(fmaxf(s[1][0], s[1][1]),
                       fmaxf(fmaxf(s[2][0], s[2][1]), fmaxf(s[3][0], s[3][1]))));
        float tm_b = fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(fmaxf(s[1][2], s[1][3]),
                       fmaxf(fmaxf(s[2][2], s[2][3]), fmaxf(s[3][2], s[3][3]))));
        const float x1a = __shfl_xor_sync(full_mask, tm_a, 1);
        tm_a = fmaxf(tm_a, x1a);
        const float x2a = __shfl_xor_sync(full_mask, tm_a, 2);
        tm_a = fmaxf(tm_a, x2a);
        const float x1b = __shfl_xor_sync(full_mask, tm_b, 1);
        tm_b = fmaxf(tm_b, x1b);
        const float x2b = __shfl_xor_sync(full_mask, tm_b, 2);
        tm_b = fmaxf(tm_b, x2b);

        const float m_new_a = fmaxf(m_run[0], tm_a);
        const float m_new_b = fmaxf(m_run[1], tm_b);
        /* First/empty-tile guard: a dead running max contributes nothing, and a fully masked
         * tile (m_new still -1e30) must yield p == 0 instead of exp2f(0) == 1. */
        const float scale_old_a = (m_run[0] <= -1e29f) ? 0.0f : exp2f(m_run[0] - m_new_a);
        const float scale_old_b = (m_run[1] <= -1e29f) ? 0.0f : exp2f(m_run[1] - m_new_b);
        const bool dead_a = (m_new_a <= -1e29f);
        const bool dead_b = (m_new_b <= -1e29f);
        float ls_a = 0.0f, ls_b = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float p0 = dead_a ? 0.0f : exp2f(s[nt][0] - m_new_a);
            const float p1 = dead_a ? 0.0f : exp2f(s[nt][1] - m_new_a);
            const float p2 = dead_b ? 0.0f : exp2f(s[nt][2] - m_new_b);
            const float p3 = dead_b ? 0.0f : exp2f(s[nt][3] - m_new_b);
            s[nt][0] = p0; s[nt][1] = p1; s[nt][2] = p2; s[nt][3] = p3;
            ls_a += p0 + p1; ls_b += p2 + p3;
        }
        const float r1a = __shfl_xor_sync(full_mask, ls_a, 1);
        ls_a += r1a;
        const float r2a = __shfl_xor_sync(full_mask, ls_a, 2);
        ls_a += r2a;
        const float r1b = __shfl_xor_sync(full_mask, ls_b, 1);
        ls_b += r1b;
        const float r2b = __shfl_xor_sync(full_mask, ls_b, 2);
        ls_b += r2b;

        l_run[0] = l_run[0] * scale_old_a + ls_a;
        l_run[1] = l_run[1] * scale_old_b + ls_b;
        m_run[0] = m_new_a;
        m_run[1] = m_new_b;
        #pragma unroll
        for (int t = 0; t < D_PAD / 8; ++t) {
            oacc[t][0] *= scale_old_a; oacc[t][1] *= scale_old_a;
            oacc[t][2] *= scale_old_b; oacc[t][3] *= scale_old_b;
        }

        /* CRITICAL BARRIER: all 4 warps finish reading K from sKV BEFORE V overwrites it. */
        __syncthreads();

        load_kv(Vbuf, vs, t0);
        __syncthreads();

        /* ---- P @ V: two k16 steps over the 32 keys; D_PAD/8 n8 output tiles ---- */
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            uint32_t af[4];
            #pragma unroll
            for (int half = 0; half < 4; ++half) {   /* [row gid / gid+8] x [key octet 2kk / 2kk+1] */
                const int nt = (half & 2) ? (2 * kk + 1) : (2 * kk);
                const int base = (half & 1) ? 2 : 0;   /* c0/c1 hold row gid, c2/c3 row gid+8 */
                uint32_t p;
                asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p)
                    : "f"(s[nt][base + 1]), "f"(s[nt][base]));
                af[half] = p;
            }
            #pragma unroll
            for (int t = 0; t < D_PAD / 8; ++t) {
                const int c = t * 8 + gid;
                const int r0 = kk * 16 + tig * 2;
                uint32_t b0 = static_cast<uint32_t>(__bfloat16_as_ushort(sKV[r0][c])) |
                              (static_cast<uint32_t>(__bfloat16_as_ushort(sKV[r0 + 1][c])) << 16);
                uint32_t b1 = static_cast<uint32_t>(__bfloat16_as_ushort(sKV[r0 + 8][c])) |
                              (static_cast<uint32_t>(__bfloat16_as_ushort(sKV[r0 + 9][c])) << 16);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(oacc[t][0]), "+f"(oacc[t][1]), "+f"(oacc[t][2]), "+f"(oacc[t][3])
                    : "r"(af[0]), "r"(af[1]), "r"(af[2]), "r"(af[3]),
                      "r"(b0), "r"(b1));
            }
        }
        __syncthreads();   /* all warps done reading sKV before the next tile's K load */
    }

    /* ---- Epilogue: inv_l = (l > 0) ? 1/l : 0; write ONLY columns < D_HEAD ---- */
    const float inv_a = (l_run[0] > 0.0f) ? (1.0f / l_run[0]) : 0.0f;
    const float inv_b = (l_run[1] > 0.0f) ? (1.0f / l_run[1]) : 0.0f;
    #pragma unroll
    for (int t = 0; t < D_PAD / 8; ++t) {
        const int col = t * 8 + tig * 2;
        if (col >= D_HEAD) continue;              /* skips dt=9 cols 72..79 for D_HEAD=72 */
        const int ra = q_block + warp * 16 + gid;
        const int rb = ra + 8;
        if (ra < S) {
            if (col + 1 < D_HEAD) {
                uint32_t p;
                asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p)
                    : "f"(oacc[t][1] * inv_a), "f"(oacc[t][0] * inv_a));
                *reinterpret_cast<uint32_t*>(O + (static_cast<size_t>(ra) * num_heads + head) * D_HEAD + col) = p;
            } else {
                O[(static_cast<size_t>(ra) * num_heads + head) * D_HEAD + col] =
                    qv_f32_to_bf16_host(oacc[t][0] * inv_a);
            }
        }
        if (rb < S) {
            if (col + 1 < D_HEAD) {
                uint32_t p;
                asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p)
                    : "f"(oacc[t][3] * inv_b), "f"(oacc[t][2] * inv_b));
                *reinterpret_cast<uint32_t*>(O + (static_cast<size_t>(rb) * num_heads + head) * D_HEAD + col) = p;
            } else {
                O[(static_cast<size_t>(rb) * num_heads + head) * D_HEAD + col] =
                    qv_f32_to_bf16_host(oacc[t][2] * inv_b);
            }
        }
    }
#else
    /* sm < 80 scalar fallback: naive online-softmax per query row (never runs on target). */
    const int q_block = blockIdx.x * 64;
    const int head = blockIdx.y;
    const int kv_head = head / (num_heads / kv_heads);
    const int tid = threadIdx.x;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(D_HEAD));
    for (int r = tid; r < 64; r += 128) {
        const int gr = q_block + r;
        if (gr >= S) continue;
        float acc[D_HEAD];
        #pragma unroll
        for (int d = 0; d < D_HEAD; ++d) acc[d] = 0.0f;
        float m = -1e30f, l = 0.0f;
        const int limit = causal ? ((gr + 1 < S) ? (gr + 1) : S) : S;
        for (int t = 0; t < limit; ++t) {
            float dot = 0.0f;
            for (int d = 0; d < D_HEAD; ++d)
                dot += qv_bf16_to_f32(Q[static_cast<size_t>(gr) * qs + head * D_HEAD + d]) *
                       qv_bf16_to_f32(Kbuf[static_cast<size_t>(t) * ks + kv_head * D_HEAD + d]);
            dot *= inv_sqrt_d;
            const float mn = fmaxf(m, dot);
            const float sc = expf(m - mn);
            const float p = expf(dot - mn);
            l = l * sc + p; m = mn;
            for (int d = 0; d < D_HEAD; ++d)
                acc[d] = acc[d] * sc + p * qv_bf16_to_f32(Vbuf[static_cast<size_t>(t) * vs + kv_head * D_HEAD + d]);
        }
        const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
        for (int d = 0; d < D_HEAD; ++d)
            O[(static_cast<size_t>(gr) * num_heads + head) * D_HEAD + d] = qv_f32_to_bf16_host(acc[d] * inv);
    }
#endif
}

/* Explicit instantiations: LLM D=128 causal GQA and ViT D=72 bidirectional. */
template __global__ void qv_attn_fa2_sol_kernel<128, 128, 8>(
    const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*,
    int, int, int, int, int, int, int);
template __global__ void qv_attn_fa2_sol_kernel<72, 80, 5>(
    const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*,
    int, int, int, int, int, int, int);

/* ViT 2D split-half RoPE on fused qkv [S, 3*1152] (q|k|v). Per head (72 dims) NeoX split-half:
 * pair (t, t+36), t in [0,36); inv_freq[k] = 10000^(-2k/36), k in [0,18) per axis -- pairs t<18
 * use ROW positions with freq[t], pairs t>=18 use COL positions with freq[t-18]
 * ("18 freqs/axis -> 36 (row,col) duplicated to 72 via split-half pairing").
 * Applies to q and k only; v untouched. Block = 36 threads (one per pair). */
static __global__ void qv_vit_rope_kernel(
    __nv_bfloat16* __restrict__ qkv,
    const int* __restrict__ pos_row,
    const int* __restrict__ pos_col,
    int S)
{
    const int s = blockIdx.x;
    const int head = blockIdx.y;
    if (s >= S || head >= kVitHeads) return;
    const int t = threadIdx.x;
    if (t >= 36) return;
    /* NeoX split-half over the full 72-dim head: pair (t, t+36), t in [0,36).
     * Pairs t<18 use ROW-axis inv_freq[t], pairs t>=18 use COL-axis inv_freq[t-18]
     * ("18 freqs/axis -> 36 (row,col) duplicated to 72 via split-half pairing"). */
    const int axis = (t < 18) ? 0 : 1;
    const int fi = t - axis * 18;
    /* expf/logf only (pow/powf emit STACK:32 on sm_80/sm_120): inv_freq = theta^(-2*fi/36). */
    const float lth = logf(static_cast<float>(kVitRopeTheta));
    /* Multiply by the reciprocal instead of dividing (div slowpath emits STACK:32). */
    const float invf = expf((-2.0f * static_cast<float>(fi) * (1.0f / 36.0f)) * lth);
    const float pos = static_cast<float>(axis == 0 ? pos_row[s] : pos_col[s]);
    const float ang = pos * invf;
    const float c = cosf(ang), sn = sinf(ang);
    for (int which = 0; which < 2; ++which) { /* q then k */
        __nv_bfloat16* base = qkv + static_cast<size_t>(s) * kVitQkvDim + which * kVitHidden
                             + head * kVitHeadDim;
        /* NeoX split-half over the FULL 72-dim head: pair (t, t+36). Thread t owns exactly these
         * two slots -> zero write-write races across the 36-thread block. */
        const int i1 = t, i2 = t + kVitHeadDim / 2;
        const float x = qv_bf16_to_f32(base[i1]);
        const float y = qv_bf16_to_f32(base[i2]);
        base[i1] = qv_f32_to_bf16_host(x * c - y * sn);
        base[i2] = qv_f32_to_bf16_host(x * sn + y * c);
    }
}

/* LLM interleaved 3-axis M-RoPE (theta=5e6). positions layout [3,S] axis-major.
 * Pair p of a 128-dim head takes axis (p < 60 ? p % 3 : T); angle = pos[axis] * theta^(-2p/128);
 * NeoX split-half rotation over pair (p, p+64). Applied to q [S, nq*128] and k [S, nk*128].
 * Block = 64 threads (one per pair). */
static __global__ void qv_mrope_kernel(
    __nv_bfloat16* __restrict__ Q,
    __nv_bfloat16* __restrict__ K,
    const int* __restrict__ pos3,
    int S, int nq_heads, int nk_heads)
{
    const int s = blockIdx.x;
    const int head = blockIdx.y;
    if (s >= S || head >= nq_heads + nk_heads) return;
    const int p = threadIdx.x;
    if (p >= FDIT_QWEN3VL_TE_MROPE_PAIRS_TOTAL) return;
    const int axis = (p < 60) ? (p % 3) : 0; /* T default for the tail pairs */
    const float posv = static_cast<float>(pos3[axis * S + s]);
    /* expf/logf only (pow emits STACK:32): inv_freq = theta^(-2p/128), theta = 5e6. */
    const float lth_llm = logf(static_cast<float>(kRopeThetaLlm));
    const float invd = expf((-2.0f * static_cast<float>(p) / 128.0f) * lth_llm);
    const float ang = posv * invd;
    const float c = cosf(ang), sn = sinf(ang);
    __nv_bfloat16* base;
    if (head < nq_heads) {
        base = Q + (static_cast<size_t>(s) * nq_heads + head) * kHeadDim;
    } else {
        base = K + (static_cast<size_t>(s) * nk_heads + (head - nq_heads)) * kHeadDim;
    }
    const float x = qv_bf16_to_f32(base[p]);
    const float y = qv_bf16_to_f32(base[p + FDIT_QWEN3VL_TE_MROPE_PAIRS_TOTAL]);
    base[p] = qv_f32_to_bf16_host(x * c - y * sn);
    base[p + FDIT_QWEN3VL_TE_MROPE_PAIRS_TOTAL] = qv_f32_to_bf16_host(x * sn + y * c);
}

/* ============================================================================
 * Host-side checkpoint validation.
 * ==========================================================================*/

namespace {

/* Validate that the checkpoint carries the full FD-Q21-W4 architecture. Returns 0 or negative.
 * Linkage matches the forward declaration above exactly (static, anonymous namespace). */
static int32_t qv_validate_arch(const FditQwen3VlTe* te) {
    const auto* emb = qv_find(te, "model.embed_tokens.weight");
    if (!emb || emb->dtype != "I8" || emb->shape.size() != 2 ||
        emb->shape[0] != 151936 || emb->shape[1] != kHidden) return -4;
    if (!qv_find(te, "model.embed_tokens.weight_scale")) return -4;
    for (int i = 0; i < kLlmLayers; ++i) {
        const std::string pre = "model.layers." + std::to_string(i) + ".";
        const char* stems[7] = {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                                "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"};
        for (const char* st : stems) {
            if (!qv_find(te, pre + st + ".weight") || !qv_find(te, pre + st + ".weight_scale")) return -4;
        }
        if (!qv_find(te, pre + "input_layernorm.weight")) return -4;
        if (!qv_find(te, pre + "post_attention_layernorm.weight")) return -4;
        if (!qv_find(te, pre + "self_attn.q_norm.weight")) return -4;
        if (!qv_find(te, pre + "self_attn.k_norm.weight")) return -4;
    }
    if (!qv_find(te, "model.norm.weight")) return -4; /* present but NEVER applied: layer-35 PRE-norm output! */

    if (!qv_find(te, "model.visual.patch_embed.proj.weight")) return -4;
    if (!qv_find(te, "model.visual.pos_embed.weight")) return -4;
    for (int i = 0; i < kVitDepth; ++i) {
        const std::string pre = "model.visual.blocks." + std::to_string(i) + ".";
        if (!qv_find(te, pre + "attn.qkv.weight") || !qv_find(te, pre + "attn.proj.weight") ||
            !qv_find(te, pre + "mlp.linear_fc1.weight") || !qv_find(te, pre + "mlp.linear_fc2.weight") ||
            !qv_find(te, pre + "norm1.weight") || !qv_find(te, pre + "norm2.weight")) return -4;
    }
    for (int i = 0; i < 3; ++i) {
        const std::string pre = "model.visual.deepstack_merger_list." + std::to_string(i) + ".";
        if (!qv_find(te, pre + "norm.weight") || !qv_find(te, pre + "linear_fc1.weight") ||
            !qv_find(te, pre + "linear_fc2.weight")) return -4;
    }
    if (!qv_find(te, "model.visual.merger.norm.weight") || !qv_find(te, "model.visual.merger.linear_fc1.weight") ||
        !qv_find(te, "model.visual.merger.linear_fc2.weight")) return -4;
    return 0;
}

} /* anonymous namespace */
