/*
 * Ferrite-DiT Phase B — Standalone Zero-Python / Zero-PyTorch 43-Block FLUX.3 Engine.
 *
 * Portable across Windows (MSVC / clang-cl, CreateFileMappingW) and Linux (GCC / Clang, mmap).
 * Loads an INT8 ConvRot FLUX.3 .safetensors file directly into CUDA VRAM, pre-allocates a
 * single reusable ScratchArena, and shares the AdaLN + Regular-FWHT-256 + Rowwise-INT8
 * quantization pass across BOTH qkv and mlp_in per block (halving quant traffic vs ComfyUI!).
 */
#include "ferrite_dit_api.h"
#include "fdit_optical_latents.h"
#include "fdit_pinned_ring.hpp"
#include "fdit_safetensors.hpp"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <ctype.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <vector>
#ifdef _WIN32
  #include <process.h>
#endif

/* K-16a: internal C++ helpers defined in fdit_sage_attn.cu (namespace fdit_detail, hidden
 * visibility — NOT part of the 50 FDIT_API fdit_* exports). */
#if defined(__GNUC__) || defined(__clang__)
#define FDIT_DETAIL_HIDDEN __attribute__((visibility("hidden")))
#else
#define FDIT_DETAIL_HIDDEN
#endif

/* Stage B Wave 2B-1: token-chunked SwiGLU MLP scratch rows. d_mlp holds only kMlpChunkRows rows;
 * every SwiGLU MLP stage with M > kMlpChunkRows runs in exact per-chunk loops. At 1024^2
 * (n_tot = 4096 + 512 = 4608) ONE single chunk covers everything -> 0% overhead, 0 B extra scratch,
 * 100% bit-exact; at 2048^2+ the chunked path cuts d_mlp VRAM by -73% (~390-600 MiB) / -93% (~3.0 GiB)
 * with 0 B extra VRAM and zero FP4 clipping (exact 2-pass per-chunk dynamic scales). */
static constexpr int32_t kMlpChunkRows = 4608;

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
    const float* d_omega_lut48 = nullptr);
FDIT_DETAIL_HIDDEN cudaError_t sage_attn_qkv_prestats_bf16(
    const void* qkv_bf16, void* out_bf16, void* workspace, size_t workspace_bytes,
    int32_t N, int32_t num_heads, int32_t enable_sol, float sol_tau, float k_sim_thr,
    cudaStream_t stream, const float* d_sol_tau = nullptr);
FDIT_DETAIL_HIDDEN cudaError_t sage_attn_qkv_devtau_bf16(
    const void* qkv_bf16, void* out_bf16, void* workspace, size_t workspace_bytes,
    int32_t N, int32_t num_heads, int32_t enable_sol, float sol_tau, float k_sim_thr,
    const float* d_sol_tau, cudaStream_t stream);
/* K-22b: fused SageAttention + NVFP4 1-pass quant epilogue (defined in fdit_sage_attn.cu). */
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
    const float* d_sol_tau = nullptr);
FDIT_DETAIL_HIDDEN void vae_mark_lt_warmed(int dev_id);
FDIT_DETAIL_HIDDEN cudaError_t gated_res_adaln_nvfp4_quant_1pass_bf16(
    __nv_bfloat16* x, const __nv_bfloat16* out,
    const __nv_bfloat16* gate0, const __nv_bfloat16* gate1,
    const __nv_bfloat16* scale0, const __nv_bfloat16* shift0,
    const __nv_bfloat16* scale1, const __nv_bfloat16* shift1,
    int32_t span0_len, const __nv_bfloat16* inv_s, const float* d_tscale,
    uint8_t* q_out, uint8_t* bs_out, int32_t M, int32_t K, float eps, cudaStream_t stream);
/* K-21c-4: fused gated_residual_add + AdaLN for the BF16 path (defined in fdit_flux3_ops.cu). */
FDIT_DETAIL_HIDDEN cudaError_t gated_res_adaln_bf16(
    void* x_bf16, void* out_bf16,
    const void* gate0_bf16, const void* gate1_bf16,
    const void* scale0_bf16, const void* shift0_bf16,
    const void* scale1_bf16, const void* shift1_bf16,
    int32_t span0_len, int32_t M, int32_t K, float eps, cudaStream_t stream);
/* K-22a: speculative ts0 1-pass Step-0 record quantizers (defined in fdit_nvfp4.cu). */
FDIT_DETAIL_HIDDEN cudaError_t swiglu_nvfp4_quant_spec_bf16(
    const void* gu, const void* inv_s, void* q_out, void* bs_out,
    float* tscale_dev_f32, float* layer_ts_out, float ts0, int32_t M, int32_t K, cudaStream_t stream);
FDIT_DETAIL_HIDDEN cudaError_t concat_swiglu_nvfp4_quant_spec_bf16(
    const void* attn, const void* mlp_gu, const void* inv_s, void* q_out, void* bs_out,
    float* tscale_dev_f32, float* layer_ts_out, float ts0, int32_t M, int32_t H, int32_t mlp_h,
    cudaStream_t stream);
/* K-22b2: 1-pass SwiGLU NVFP4 quant for [H..H+mlp_h) after fused sage_attn wrote [0..H). */
FDIT_DETAIL_HIDDEN cudaError_t swiglu_nvfp4_quant_1pass_coloff_bf16(
    const void* mlp_gu, const void* inv_s_full, const float* d_tscale,
    void* q_out, void* bs_out, int32_t M, int32_t H, int32_t mlp_h, cudaStream_t stream);
FDIT_DETAIL_HIDDEN cudaError_t nvfp4_swap_nibbles_inplace(void* data, size_t nbytes, cudaStream_t stream);
/* Phase L-1a: Rectangular FLUX.2 multi-reference KV-cache attention & [K,V] extractor. */
FDIT_DETAIL_HIDDEN cudaError_t flash_attn_qkv_kvcache_bf16(
    const void* qkv_bf16, const void* kv_ref_bf16, void* out_bf16,
    int32_t N_q, int32_t N_ref, int32_t num_heads, cudaStream_t stream,
    float* out_lse_log2 = nullptr);
/* FM-36 E1-v2c S2: Attentive Eraser (AAS+SS) FA2 launcher (kFgOnly fast path or full pass). */
FDIT_DETAIL_HIDDEN cudaError_t flash_attn_eraser_qkv_bf16(
    const void* qkv_bf16, const void* kv_ref_bf16, void* out_bf16,
    int32_t N_q, int32_t N_ref, int32_t num_heads,
    const float* d_mask, int32_t mask_len, int32_t n_img, int32_t q_img_off,
    int32_t t_lo, int32_t t_hi, int32_t r0_lo, int32_t r0_hi,
    float sup_bias, float act_bias, float ss_scale,
    float bg_to_fg_bias, float txt_suppress_bias, cudaStream_t stream,
    float* out_lse_log2 = nullptr);
FDIT_DETAIL_HIDDEN cudaError_t extract_kv_from_qkv_bf16(
    const void* qkv_bf16, void* kv_out_bf16, int32_t N, int32_t Hdim, cudaStream_t stream);
FDIT_DETAIL_HIDDEN cudaError_t extract_kv_from_qkv_untwist_bf16(
    const void* qkv_bf16, const float* pos4_f32, void* kv_out_bf16,
    int32_t N, int32_t num_heads, float theta, float beta, float high_freq_frac, cudaStream_t stream);
FDIT_DETAIL_HIDDEN cudaError_t qknorm_rope_4d_qkv_lut_bf16(
    void* qkv_bf16, const void* q_scale_bf16, const void* k_scale_bf16,
    const float* pos4_f32, const float* d_omega_lut48,
    int32_t N, int32_t num_heads, float eps, float theta, cudaStream_t stream);
FDIT_DETAIL_HIDDEN cudaError_t nag_apply_cross_attn_bf16(
    const void* qkv_img_bf16, const void* qkv_pos_bf16, const void* qkv_neg_bf16,
    void* tmp_pos_bf16, void* attn_img_bf16,
    int32_t N_img, int32_t N_pos, int32_t N_neg, int32_t num_heads,
    float nag_scale, float nag_tau, float nag_alpha, cudaStream_t stream,
    float* lse_pos_f32 = nullptr, const float* lse_joint_f32 = nullptr);
FDIT_DETAIL_HIDDEN cudaError_t sage_attn_qkv_kvcache_bf16(
    const void* qkv_bf16, const void* kv_ref_bf16, void* out_bf16,
    void* workspace, size_t workspace_bytes,
    int32_t N_q, int32_t N_ref, int32_t num_heads,
    int32_t enable_sol, float sol_tau, float k_sim_thr, cudaStream_t stream,
    float* out_lse_log2 = nullptr, const float* d_sol_tau = nullptr);
FDIT_DETAIL_HIDDEN cudaError_t sage_attn_qkv_lse_bf16(
    const void* qkv_bf16, void* out_bf16,
    void* workspace, size_t workspace_bytes,
    int32_t N, int32_t num_heads,
    int32_t enable_sol, float sol_tau, float k_sim_thr,
    float* out_lse_log2, cudaStream_t stream,
    const float* d_sol_tau = nullptr);
FDIT_DETAIL_HIDDEN cudaError_t concept_pool_spans_bf16(
    const void* tok_bf16, const int32_t* span_starts_host, const int32_t* span_ends_host,
    void* out_pooled_bf16, int32_t n_tok, int32_t num_concepts, int32_t dim, cudaStream_t stream);
FDIT_DETAIL_HIDDEN cudaError_t concept_cross_attn_bf16(
    const void* qkv_c_bf16, const void* qkv_img_bf16, const uint16_t* tok_spans_u16_dev,
    void* out_c_bf16, int32_t n_ctok, int32_t n_img, int32_t num_heads, cudaStream_t stream);
FDIT_DETAIL_HIDDEN cudaError_t concept_normalize_maps_f32(
    const float* accum_dev_f32, float* out_dev_f32,
    int32_t num_concepts, int32_t n_img, float total_weight, int32_t norm_mode, cudaStream_t stream);
} /* namespace fdit_detail */

namespace {

static inline bool concept_safe_mul(size_t a, size_t b, size_t& out) {
    if (a != 0u && b > SIZE_MAX / a) return false;
    out = a * b;
    return true;
}

/* Wrap-free byte-range overlap check on raw virtual addresses. */
static inline bool concept_ptr_overlap(const void* a, size_t an, const void* b, size_t bn) {
    if (!a || !b || an == 0u || bn == 0u) return false;
    const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
    const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
    return (pa <= pb) ? ((pb - pa) < an) : ((pa - pb) < bn);
}

using fdit::MappedFile;
using fdit::StTensorInfo;
using fdit::parse_safetensors_header;

/* Phase K-12d: process-wide per-device cuBLASLt BF16 warmup guard. Bit N set => GPU N already warmed. */
static std::atomic<uint64_t> g_lt_warmed_mask{0};

static bool env_flag_enabled(const char* name) {
#ifdef _WIN32
    char buf[8] = {};
    DWORD n = GetEnvironmentVariableA(name, buf, static_cast<DWORD>(sizeof(buf)));
    return (n == 1 && buf[0] == '1');
#else
    const char* v = getenv(name);
    return (v != nullptr && strcmp(v, "1") == 0);
#endif
}

/* ---- ComfyUI single-file checkpoint normalization (Flux2-Klein-9B-True-V3-INT8-ConvRot et al.) ---- */

/* Strip the optional leading "model.diffusion_model." prefix and map QK-norm gain aliases: any key ending in
 * ".norm.query_norm.weight" / ".norm.key_norm.weight" also gets a matching ".scale" twin. Aliases share the
 * exact StTensorInfo (same file offsets), so every existing loader finds ComfyUI-exported tensors unchanged.
 * New entries are collected into a temporary vector FIRST and inserted afterwards — never mutate the
 * unordered_map during range-for iteration. Unprefixed Flux2/Flux3 checkpoints match nothing and stay identical. */
static void comfyui_normalize_hdr(std::unordered_map<std::string, StTensorInfo>& hdr) {
    static const char kPrefix[] = "model.diffusion_model.";
    const size_t plen = sizeof(kPrefix) - 1u;
    auto ends_norm_weight = [](const std::string& s) -> bool {
        return (s.size() >= 23u && s.compare(s.size() - 23u, 23u, ".norm.query_norm.weight") == 0) ||
               (s.size() >= 21u && s.compare(s.size() - 21u, 21u, ".norm.key_norm.weight") == 0);
    };
    std::vector<std::pair<std::string, StTensorInfo>> extra;
    for (const auto& kv : hdr) {
        std::vector<std::string> cands;
        cands.push_back(kv.first);
        if (kv.first.size() > plen && kv.first.compare(0, plen, kPrefix) == 0) cands.push_back(kv.first.substr(plen));
        for (const std::string& c : cands) {
            if (c != kv.first && hdr.find(c) == hdr.end()) extra.emplace_back(c, kv.second);
            if (ends_norm_weight(c)) {
                const std::string sc = c.substr(0, c.size() - 7u) + ".scale"; /* strip full ".weight" (7 chars) */
                if (sc != kv.first && hdr.find(sc) == hdr.end()) extra.emplace_back(sc, kv.second);
            }
        }
    }
    for (const auto& e : extra) {
        if (hdr.find(e.first) == hdr.end()) hdr.emplace(e.first, e.second);
    }
}

/* Exact Regular Radix-4 Hadamard butterfly on CPU — byte-for-byte mirror of fwht_regular_radix4_cpu in
 * fdit_lora_fold.cpp (NOT Sylvester): s=(x0+x3)+(x1+x2); v0=s-2*x3; v1=s-2*x2; v2=s-2*x1; v3=s-2*x0;
 * row *= 1/sqrt(group_size). Symmetric & involutory for power-of-4 groups (group 256 -> *= 1/16). */
static void fwht_regular_radix4_rows_cpu(float* x, int64_t rows, int64_t K, int32_t group_size) {
    const int64_t groups = K / group_size;
    const float inv_sqrt_g = 1.0f / std::sqrt(static_cast<float>(group_size));
    for (int64_t r = 0; r < rows; ++r) {
        float* row = x + r * K;
        for (int64_t g = 0; g < groups; ++g) {
            float* v = row + g * group_size;
            for (int32_t stride = 1; stride < group_size; stride *= 4) {
                const int32_t step = stride * 4;
                for (int32_t base = 0; base < group_size; base += step) {
                    for (int32_t j = 0; j < stride; ++j) {
                        float x0 = v[base + j];
                        float x1 = v[base + j + stride];
                        float x2 = v[base + j + stride * 2];
                        float x3 = v[base + j + stride * 3];
                        float s = (x0 + x3) + (x1 + x2);
                        v[base + j]              = s - 2.0f * x3;
                        v[base + j + stride]     = s - 2.0f * x2;
                        v[base + j + stride * 2] = s - 2.0f * x1;
                        v[base + j + stride * 3] = s - 2.0f * x0;
                    }
                }
            }
            for (int32_t i = 0; i < group_size; ++i) {
                v[i] *= inv_sqrt_g;
            }
        }
    }
}

/* Portable IEEE-754 round-to-nearest-even F32 -> BF16 bit conversion. This TU is compiled by the g++/MSVC
 * host C++ compiler (NOT nvcc), so avoid device intrinsics; Inf/NaN classes are preserved by truncation. */
static inline uint16_t f32_to_bf16_rne_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if (((u >> 23) & 0xFFu) == 0xFFu) return static_cast<uint16_t>(u >> 16); /* Inf/NaN: truncate safely */
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

/* Parse ComfyUI "*.comfy_quant" U8 JSON metadata (mirror of parse_comfy_quant_json in fdit_lora_fold.cpp).
 * Returns false on invalid/truncated buffers so callers can reject them safely instead of guessing. */
static bool parse_comfy_quant_flags(const uint8_t* ptr, size_t len, bool& convrot, int32_t& group_size) {
    convrot = false;
    group_size = 256;
    if (!ptr || len == 0) return false;
    fdit::JsonCursor cur{reinterpret_cast<const char*>(ptr), len, 0};
    if (!cur.consume('{')) return false;
    if (cur.consume('}')) return true; /* empty object: defaults (convrot=false, group 256) */
    while (true) {
        std::string key;
        if (!cur.parse_string(key) || !cur.consume(':')) return false;
        cur.skip_ws();
        if (key == "convrot") {
            if (cur.pos + 4 <= cur.len && std::memcmp(cur.s + cur.pos, "true", 4) == 0) {
                convrot = true;
                cur.pos += 4;
            } else if (cur.pos + 5 <= cur.len && std::memcmp(cur.s + cur.pos, "false", 5) == 0) {
                convrot = false;
                cur.pos += 5;
            } else {
                uint64_t bv = 0;
                if (!cur.parse_u64(bv)) return false;
                convrot = (bv != 0);
            }
        } else if (key == "convrot_groupsize") {
            uint64_t gv = 0;
            if (!cur.parse_u64(gv) || gv == 0 || gv > static_cast<uint64_t>(INT32_MAX)) return false;
            group_size = static_cast<int32_t>(gv);
        } else {
            if (!cur.skip_value()) return false;
        }
        if (cur.consume('}')) return true;
        if (!cur.consume(',')) return false;
    }
}

/* Phase F2-bidir: FDIT_FLUX2_REF_MODE=bidir (case-insensitive) opts FLUX.2 reference conditioning into
 * the ComfyUI default_ref_method="index" mode: full bidirectional attention over [txt, img, ref] at
 * t=timestep. Read DYNAMICALLY (not static const) so callers can flip it per-process. Default (unset
 * or "kv") keeps the Phase L-1a causal KV prefill bit-for-bit unchanged. */
static bool env_flux2_ref_bidir() {
    char buf[16] = {};
#ifdef _WIN32
    DWORD n = GetEnvironmentVariableA("FDIT_FLUX2_REF_MODE", buf, static_cast<DWORD>(sizeof(buf)));
    if (n == 0 || n >= sizeof(buf)) return false;
#else
    const char* v = getenv("FDIT_FLUX2_REF_MODE");
    if (!v) return false;
    size_t i = 0;
    for (; v[i] != '\0' && i + 1 < sizeof(buf); ++i) buf[i] = v[i];
    if (v[i] != '\0') return false; /* truncated => cannot be "bidir" */
#endif
    const char lit[6] = {'b', 'i', 'd', 'i', 'r', '\0'};
    for (int k = 0;; ++k) {
        const int a = tolower(static_cast<unsigned char>(buf[k]));
        if (a != static_cast<int>(lit[k])) return false;
        if (a == 0) return true;
    }
}

static int32_t env_int_value(const char* name, int32_t default_val) {
    char buf[32] = {};
#ifdef _WIN32
    DWORD n = GetEnvironmentVariableA(name, buf, static_cast<DWORD>(sizeof(buf)));
    if (n == 0 || n >= sizeof(buf)) return default_val;
#else
    const char* v = getenv(name);
    if (!v || !v[0] || strlen(v) >= sizeof(buf)) return default_val;
    memcpy(buf, v, strlen(v) + 1u);
#endif
    char* endp = nullptr;
    long val = strtol(buf, &endp, 10);
    if (endp == buf || *endp != '\0' || val < 0 || val > 1000000L) return default_val;
    return static_cast<int32_t>(val);
}

/* Phase K-14b: warm a specific cuBLASLt BF16 variant (out dtype / epilogue / transpose mode) by running a
 * tiny heuristic-selected matmul on zeroed, non-overlapping slices of the shared lt_ws buffer. All descriptors
 * and layouts are destroyed on every exit path (no host leak). Best-effort: returns false on any failure. */
static bool warm_cublaslt_bf16_variant(cublasLtHandle_t lt, uint8_t* ws_base, size_t ws_cap,
                                       int M, int N, int K, bool out_f32, bool pv_mode, bool use_bias,
                                       cudaStream_t st, bool fp16_c16f = false) {
    if (fp16_c16f && (out_f32 || use_bias)) return false; /* fp16_c16f requires !out_f32 && !use_bias */
    /* Slice layout (256-byte aligned, zero aliasing):
     *   A    : [0, off_b)            N*K bf16
     *   B    : [off_b, off_c)        K*M bf16
     *   C/D  : [off_c, off_bias)     M*N (f32 or bf16)
     *   bias : [off_bias, off_ws)    N f32 (only when use_bias)
     *   ws   : [off_ws, ws_cap)      cuBLASLt workspace (up to 8 MiB)
     */
    auto align256 = [](size_t x) -> size_t { return (x + 255u) & ~static_cast<size_t>(255u); };
    const size_t a_bytes    = align256(static_cast<size_t>(N) * static_cast<size_t>(K) * 2u);
    const size_t b_bytes    = align256(static_cast<size_t>(K) * static_cast<size_t>(M) * 2u);
    const size_t c_bytes    = align256(static_cast<size_t>(M) * static_cast<size_t>(N) * (out_f32 ? 4u : 2u));
    const size_t off_a      = 0;
    const size_t off_b      = align256(off_a + a_bytes);
    const size_t off_c      = align256(off_b + b_bytes);
    const size_t bias_bytes = use_bias ? align256(static_cast<size_t>(N) * 4u) : 0u;
    const size_t off_bias   = align256(off_c + c_bytes);
    const size_t off_ws     = align256(off_bias + bias_bytes);
    if (off_ws >= ws_cap) return false; /* no room for workspace */

    const size_t max_ws = []() -> size_t { return 8u << 20; }();
    const size_t ws_avail = ws_cap - off_ws;
    const size_t ws_use = (max_ws > ws_avail) ? ws_avail : max_ws;

    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulHeuristicResult_t hr{};
    int n_ret = 0;
    bool ok = false;

    do {
        const cudaDataType_t ab_type = fp16_c16f ? CUDA_R_16F : CUDA_R_16BF; /* fp16_c16f: pure IEEE-754 binary16 */
        if (cublasLtMatmulDescCreate(&desc, fp16_c16f ? CUBLAS_COMPUTE_16F : CUBLAS_COMPUTE_32F,
                                     fp16_c16f ? CUDA_R_16F : CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) break;
        cublasOperation_t ta = pv_mode ? CUBLAS_OP_N : CUBLAS_OP_T;
        if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)) != CUBLAS_STATUS_SUCCESS) break;
        cublasOperation_t tb = CUBLAS_OP_N;
        if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)) != CUBLAS_STATUS_SUCCESS) break;
        if (use_bias) {
            cublasLtEpilogue_t ep = CUBLASLT_EPILOGUE_BIAS;
            if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep)) != CUBLAS_STATUS_SUCCESS) break;
            const void* bias_ptr = ws_base + off_bias;
            if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr)) != CUBLAS_STATUS_SUCCESS) break;
            cudaDataType_t bias_type = CUDA_R_16BF;
            if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bias_type, sizeof(bias_type)) != CUBLAS_STATUS_SUCCESS) break;
        }
        /* layA: pv ? (N,K,N) : (K,N,K); layB: (K,M,K); layC: (N,M,N) with out type. */
        uint64_t a_rows = pv_mode ? static_cast<uint64_t>(N) : static_cast<uint64_t>(K);
        uint64_t a_cols = pv_mode ? static_cast<uint64_t>(K) : static_cast<uint64_t>(N);
        uint64_t a_ld   = pv_mode ? static_cast<uint64_t>(N) : static_cast<uint64_t>(K);
        if (cublasLtMatrixLayoutCreate(&layA, ab_type, a_rows, a_cols, a_ld) != CUBLAS_STATUS_SUCCESS) break;
        if (cublasLtMatrixLayoutCreate(&layB, ab_type, static_cast<uint64_t>(K), static_cast<uint64_t>(M), static_cast<uint64_t>(K)) != CUBLAS_STATUS_SUCCESS) break;
        cudaDataType_t out_type = fp16_c16f ? CUDA_R_16F : (out_f32 ? CUDA_R_32F : CUDA_R_16BF);
        if (cublasLtMatrixLayoutCreate(&layC, out_type, static_cast<uint64_t>(N), static_cast<uint64_t>(M), static_cast<uint64_t>(N)) != CUBLAS_STATUS_SUCCESS) break;

        if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) break;
        if (cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_use, sizeof(ws_use)) != CUBLAS_STATUS_SUCCESS) break;

        cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(lt, desc, layA, layB, layC, layC, pref, 1, &hr, &n_ret);
        if (hs != CUBLAS_STATUS_SUCCESS || n_ret <= 0 || hr.state != CUBLAS_STATUS_SUCCESS || hr.workspaceSize > ws_use) break;

        /* fp16_c16f: raw IEEE-754 binary16 host bits (0x3c00 = 1.0, 0x0000 = 0.0); MSVC 2022 + GCC/Clang portable. */
        const float alpha_f = 1.0f, beta_f = 0.0f;
        const uint16_t ha_bits = 0x3c00u, hb_bits = 0x0000u;
        const void* alpha_p = fp16_c16f ? static_cast<const void*>(&ha_bits) : static_cast<const void*>(&alpha_f);
        const void* beta_p  = fp16_c16f ? static_cast<const void*>(&hb_bits) : static_cast<const void*>(&beta_f);
        cublasStatus_t ms = cublasLtMatmul(lt, desc, alpha_p,
                                           ws_base + off_a, layA,
                                           ws_base + off_b, layB,
                                           beta_p,
                                           ws_base + off_c, layC,
                                           ws_base + off_c, layC,
                                           &hr.algo,
                                           ws_base + off_ws, ws_use, st);
        if (ms == CUBLAS_STATUS_SUCCESS) ok = true;
    } while (false);

    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (layC) cublasLtMatrixLayoutDestroy(layC);
    if (layB) cublasLtMatrixLayoutDestroy(layB);
    if (layA) cublasLtMatrixLayoutDestroy(layA);
    if (desc) cublasLtMatmulDescDestroy(desc);
    return ok;
}

static uint32_t float_bits(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, sizeof(u));
    return u;
}

#ifdef _WIN32
struct WinHostRead {
    uint64_t file_off;
    void* dst;
    size_t len;
    bool nibble_swap = false;
};
struct WinDevUpload {
    uint64_t file_off;
    void* dst;
    size_t len;
};
#endif

struct PendingDevNibbleSwap {
    void* dst;
    size_t len;
};

static inline void copy_swap_nibbles_host(uint8_t* dst, const uint8_t* src, size_t n) {
    size_t i = 0;
    for (; i + 8u <= n; i += 8u) {
        uint64_t v = 0;
        memcpy(&v, src + i, 8u);
        v = ((v & 0x0F0F0F0F0F0F0F0FULL) << 4) | ((v >> 4) & 0x0F0F0F0F0F0F0F0FULL);
        memcpy(dst + i, &v, 8u);
    }
    for (; i < n; ++i) {
        uint8_t b = src[i];
        dst[i] = static_cast<uint8_t>((b >> 4) | ((b & 0x0Fu) << 4));
    }
}

static inline void swap_nibbles_inplace_host(uint8_t* p, size_t n) {
    copy_swap_nibbles_host(p, p, n);
}

struct BlockPacker {
    struct Slice { const void* src; uint64_t file_off; size_t off; size_t len; bool nibble_swap; };
    std::vector<Slice> slices;
    size_t total = 256u; /* Reserve [0..256) so every valid offset is non-zero (distinct from nullptr). */

    void reset() {
        slices.clear();
        total = 256u;
    }
    bool add(const void* src, size_t nbytes, size_t& out_off, bool nibble_swap = false) {
        if (nbytes > SIZE_MAX - 512u || total > SIZE_MAX - 512u - nbytes) return false;
        size_t off = (total + 255u) & ~size_t(255u);
        slices.push_back(Slice{src, 0ULL, off, nbytes, nibble_swap});
        total = off + nbytes;
        out_off = off;
        return true;
    }
#ifdef _WIN32
    bool add_file_off(uint64_t foff, size_t nbytes, size_t& out_off, bool nibble_swap = false) {
        if (nbytes > SIZE_MAX - 512u || total > SIZE_MAX - 512u - nbytes) return false;
        size_t off = (total + 255u) & ~size_t(255u);
        slices.push_back(Slice{nullptr, foff, off, nbytes, nibble_swap});
        total = off + nbytes;
        out_off = off;
        return true;
    }
#endif
    size_t aligned_bytes() const {
        if (total > SIZE_MAX - 255u) return 0u;
        return (total + 255u) & ~size_t(255u);
    }
};

/* W-5: Deferred streamed block recipe collected across all streamed blocks so a single
 * contiguous PinnedHostArena slab can be allocated and sliced once (Windows + Linux). */
struct PendingStreamBlock {
    fdit::PinnedHostBlock* dst_block = nullptr;
    std::vector<BlockPacker::Slice> slices;
    size_t alloc_bytes = 0u;
};

static size_t staged_ptr_to_off(const void* p) {
    return p ? static_cast<size_t>(reinterpret_cast<uintptr_t>(p)) : SIZE_MAX;
}

/* ---- Device Weight Structs (INT8, W4A8, W6A8, and native sm_120 NVFP4 W4A4!) ---- */
enum class QuantKind : uint8_t {
    kInt8  = 0,
    kW4A8  = 1,
    kW6A8  = 2,
    kNvfp4 = 3,
    kBf16  = 4,
};

struct I8Linear {
    QuantKind kind = QuantKind::kInt8;
    int8_t* w = nullptr;        /* INT8 [N,K], W4A8/NVFP4 [N,K/2], or W6A8 [N,3K/4] */
    float* scale = nullptr;     /* F32 [N] (weight_scale / weight_s_channel; NULL for NVFP4) */
    uint8_t* s_rel = nullptr;   /* FP8 E4M3FN [N, K/16] (W4/W6) or 32x4x4 swizzled UE4M3 (NVFP4) */
    float* codebook = nullptr;  /* F32 [16] for W4A8 (NULL otherwise) */
    void* smooth_inv = nullptr; /* optional BF16 [K] SmoothQuant inverse scale for NVFP4 */
    float tscale = 1.0f;        /* F32 global tensor scale for NVFP4 */
    int32_t out_f = 0;
    int32_t in_f = 0;
    int32_t nv_slot = -1;       /* Per-layer slot for FDIT_NVFP4_1PASS cached act_tscale */
};

struct Bf16Linear {
    void* w = nullptr;
    int32_t out_f = 0;
    int32_t in_f = 0;
};

struct Flux3BlockW {
    I8Linear qkv;
    I8Linear mlp_in;
    I8Linear attn_out;
    I8Linear mlp_out;
    void* q_norm_scale = nullptr; /* BF16 [128] */
    void* k_norm_scale = nullptr; /* BF16 [128] */
    bool shared_in_nvfp4_smooth = false; /* true when qkv & mlp_in are both kNvfp4 w/ identical smooth_inv */
};

struct Flux2DoubleBlockW {
    I8Linear img_qkv, img_proj, img_mlp0, img_mlp2;
    I8Linear txt_qkv, txt_proj, txt_mlp0, txt_mlp2;
    void* img_q_norm = nullptr; /* BF16 [128] */
    void* img_k_norm = nullptr; /* BF16 [128] */
    void* txt_q_norm = nullptr; /* BF16 [128] */
    void* txt_k_norm = nullptr; /* BF16 [128] */
};

struct Flux2SingleBlockW {
    I8Linear lin1_qkv; /* Zero-copy row slice [0..3*H) of linear1 */
    I8Linear lin1_mlp; /* Zero-copy row slice [3*H..3*H+2*mlp_h) of linear1 */
    I8Linear lin2;     /* [H, H + mlp_h] */
    void* q_norm = nullptr;
    void* k_norm = nullptr;
};

static I8Linear slice_i8_rows(const I8Linear& base, int32_t row_off, int32_t out_rows) {
    I8Linear s = base;
    s.out_f = out_rows;
    s.scale = base.scale ? (base.scale + row_off) : nullptr;
    size_t ro = static_cast<size_t>(row_off);
    size_t k  = static_cast<size_t>(base.in_f);
    switch (base.kind) {
        case QuantKind::kInt8:
            s.w = base.w + ro * k;
            break;
        case QuantKind::kW4A8:
            s.w = base.w + ro * (k / 2u);
            s.s_rel = base.s_rel + ro * (k / 16u);
            break;
        case QuantKind::kW6A8:
            s.w = base.w + ro * ((k * 3u) / 4u);
            s.s_rel = base.s_rel + ro * (k / 16u);
            break;
        case QuantKind::kNvfp4:
            /* Caller validates (row_off & 127) == 0 && (k & 63) == 0 -> exact 128x4 (512-B) tile slice! */
            s.w = base.w + ro * (k / 2u);
            s.s_rel = base.s_rel + (ro / 128u) * (k / 64u) * 512u;
            break;
        case QuantKind::kBf16:
            s.w = base.w + ro * k * 2u;
            break;
    }
    return s;
}

/* ---- Offset descriptors for async double-buffered PCIe block streaming (fdit_pinned_ring) ---- */
struct I8LinearOff {
    QuantKind kind = QuantKind::kInt8;
    size_t w = SIZE_MAX, scale = SIZE_MAX, s_rel = SIZE_MAX, codebook = SIZE_MAX, smooth_inv = SIZE_MAX;
    float tscale = 1.0f;
    int32_t out_f = 0, in_f = 0;
    int32_t nv_slot = -1;

    static I8LinearOff from_staged(const I8Linear& s) {
        I8LinearOff o;
        o.kind = s.kind;
        o.w = staged_ptr_to_off(s.w);
        o.scale = staged_ptr_to_off(s.scale);
        o.s_rel = staged_ptr_to_off(s.s_rel);
        o.codebook = staged_ptr_to_off(s.codebook);
        o.smooth_inv = staged_ptr_to_off(s.smooth_inv);
        o.tscale = s.tscale;
        o.out_f = s.out_f;
        o.in_f = s.in_f;
        o.nv_slot = s.nv_slot;
        return o;
    }
    I8Linear rebase(uint8_t* base) const {
        I8Linear o;
        o.kind = kind;
        o.w = (w != SIZE_MAX) ? reinterpret_cast<int8_t*>(base + w) : nullptr;
        o.scale = (scale != SIZE_MAX) ? reinterpret_cast<float*>(base + scale) : nullptr;
        o.s_rel = (s_rel != SIZE_MAX) ? (base + s_rel) : nullptr;
        o.codebook = (codebook != SIZE_MAX) ? reinterpret_cast<float*>(base + codebook) : nullptr;
        o.smooth_inv = (smooth_inv != SIZE_MAX) ? static_cast<void*>(base + smooth_inv) : nullptr;
        o.tscale = tscale;
        o.out_f = out_f;
        o.in_f = in_f;
        o.nv_slot = nv_slot;
        return o;
    }
};

struct Flux3BlockOff {
    I8LinearOff qkv, mlp_in, attn_out, mlp_out;
    size_t q_norm_scale = SIZE_MAX, k_norm_scale = SIZE_MAX;
    bool shared_in_nvfp4_smooth = false;
    std::unique_ptr<fdit::PinnedHostBlock> pinned;

    Flux3BlockW rebase(uint8_t* base) const {
        Flux3BlockW b;
        b.qkv = qkv.rebase(base);
        b.mlp_in = mlp_in.rebase(base);
        b.attn_out = attn_out.rebase(base);
        b.mlp_out = mlp_out.rebase(base);
        b.q_norm_scale = base + q_norm_scale;
        b.k_norm_scale = base + k_norm_scale;
        b.shared_in_nvfp4_smooth = shared_in_nvfp4_smooth;
        return b;
    }
};

struct Flux2DoubleOff {
    I8LinearOff img_qkv, img_proj, img_mlp0, img_mlp2;
    I8LinearOff txt_qkv, txt_proj, txt_mlp0, txt_mlp2;
    size_t img_q_norm = SIZE_MAX, img_k_norm = SIZE_MAX;
    size_t txt_q_norm = SIZE_MAX, txt_k_norm = SIZE_MAX;
    std::unique_ptr<fdit::PinnedHostBlock> pinned;

    Flux2DoubleBlockW rebase(uint8_t* base) const {
        Flux2DoubleBlockW b;
        b.img_qkv = img_qkv.rebase(base);
        b.img_proj = img_proj.rebase(base);
        b.img_mlp0 = img_mlp0.rebase(base);
        b.img_mlp2 = img_mlp2.rebase(base);
        b.txt_qkv = txt_qkv.rebase(base);
        b.txt_proj = txt_proj.rebase(base);
        b.txt_mlp0 = txt_mlp0.rebase(base);
        b.txt_mlp2 = txt_mlp2.rebase(base);
        b.img_q_norm = base + img_q_norm;
        b.img_k_norm = base + img_k_norm;
        b.txt_q_norm = base + txt_q_norm;
        b.txt_k_norm = base + txt_k_norm;
        return b;
    }
};

struct Flux2SingleOff {
    I8LinearOff lin1_full, lin2;
    size_t q_norm = SIZE_MAX, k_norm = SIZE_MAX;
    std::unique_ptr<fdit::PinnedHostBlock> pinned;

    Flux2SingleBlockW rebase(uint8_t* base, int32_t H, int32_t mlp_h) const {
        Flux2SingleBlockW b;
        I8Linear l1 = lin1_full.rebase(base);
        b.lin1_qkv = slice_i8_rows(l1, 0, 3 * H);
        b.lin1_mlp = slice_i8_rows(l1, 3 * H, 2 * mlp_h);
        b.lin2 = lin2.rebase(base);
        b.q_norm = base + q_norm;
        b.k_norm = base + k_norm;
        return b;
    }
};

struct StepGraphKey {
    int32_t lat_h = 0, lat_w = 0, txt_len = 0;
    int32_t attn_mode = -1;
    uint32_t sparge_sim_bits = 0;
    int32_t keep_boundary = 0;
    int32_t nv_1pass = 0;
    int32_t ref_n_tok = 0;
    uint64_t ref_kv_gen = 0;
    int32_t dype_active = 0;
    int32_t nag_active = 0;
    uint64_t nag_gen = 0;
    int32_t concept_active = 0;
    uint64_t concept_gen = 0;
    int32_t eraser_active = 0;   /* FM-36 E1-v2c S2: eraser step-active toggle */
    uint64_t eraser_gen = 0;     /* FM-36 E1-v2c S2: eraser config generation */
    uint32_t fuse_flags = 0;     /* W-1: no_fuse_res_adaln / no_fuse_attn_nvfp4 / no_fuse_sage_q */
    int32_t f2_ref_bidir = 0;    /* [P1-2] FLUX.2 bidir ref token count: causal KV vs bidir graphs never alias */
    bool operator==(const StepGraphKey& o) const {
        return lat_h == o.lat_h && lat_w == o.lat_w && txt_len == o.txt_len &&
               attn_mode == o.attn_mode &&
               sparge_sim_bits == o.sparge_sim_bits && keep_boundary == o.keep_boundary &&
               nv_1pass == o.nv_1pass && ref_n_tok == o.ref_n_tok && ref_kv_gen == o.ref_kv_gen &&
               dype_active == o.dype_active && nag_active == o.nag_active && nag_gen == o.nag_gen &&
               concept_active == o.concept_active && concept_gen == o.concept_gen &&
               eraser_active == o.eraser_active && eraser_gen == o.eraser_gen &&
               fuse_flags == o.fuse_flags && f2_ref_bidir == o.f2_ref_bidir;
    }
    bool same_shape_and_nv(const StepGraphKey& o) const {
        return lat_h == o.lat_h && lat_w == o.lat_w && txt_len == o.txt_len &&
               nv_1pass == o.nv_1pass && fuse_flags == o.fuse_flags &&
               ref_n_tok == o.ref_n_tok && f2_ref_bidir == o.f2_ref_bidir &&
               dype_active == o.dype_active && nag_active == o.nag_active &&
               concept_active == o.concept_active && eraser_active == o.eraser_active;
    }
};

/* Phase S1-b: Persistent cross-shot .fditkv KV-cache bank header (256-byte aligned payload). */
static constexpr uint32_t kFditKvVersion = 1u;
static constexpr uint32_t kFditKvHdrBytes = 256u;
struct FditKvFileHeader {
    char     magic[8];          /* "FDITKV01" */
    uint32_t version;           /* 1 */
    uint32_t header_bytes;      /* 256 */
    uint64_t arch_hash;
    int32_t  num_blocks;
    int32_t  num_heads;
    int32_t  head_dim;
    int32_t  ref_tokens;
    float    untwist_beta;
    float    untwist_hf_frac;
    uint64_t ref_blk_bytes;
    uint64_t payload_checksum;
};
static_assert(sizeof(FditKvFileHeader) == 64, "FditKvFileHeader must be 64 bytes with no padding");
static_assert(offsetof(FditKvFileHeader, payload_checksum) == 56,
              "FditKvFileHeader::payload_checksum must be the final 8-byte field");
static_assert(sizeof(FditKvFileHeader) <= kFditKvHdrBytes, "FditKvFileHeader exceeds 256 bytes");

/* Fast 4-lane unrolled 64-bit streaming hash (~20 GB/s) for .fditkv integrity checks. */
struct FastHash64 {
    uint64_t h0 = 0x9E3779B97F4A7C15ULL;
    uint64_t h1 = 0xBF58476D1CE4E5B9ULL;
    uint64_t h2 = 0x94D049BB133111EBULL;
    uint64_t h3 = 0x517CC1B727220A95ULL;
    static inline uint64_t mix(uint64_t h, uint64_t v) {
        h ^= v;
        h *= 0x100000001B3ULL;
        return (h << 31) | (h >> 33);
    }
    void update(const void* data, size_t n) {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        size_t i = 0;
        const size_t n32 = n & ~size_t(31u);
        for (; i < n32; i += 32u) {
            uint64_t w0, w1, w2, w3;
            memcpy(&w0, p + i + 0,  8);
            memcpy(&w1, p + i + 8,  8);
            memcpy(&w2, p + i + 16, 8);
            memcpy(&w3, p + i + 24, 8);
            h0 = mix(h0, w0);
            h1 = mix(h1, w1);
            h2 = mix(h2, w2);
            h3 = mix(h3, w3);
        }
        for (; i + 8u <= n; i += 8u) {
            uint64_t w;
            memcpy(&w, p + i, 8);
            h0 = mix(h0, w);
        }
        if (i < n) {
            uint64_t tail = 0;
            memcpy(&tail, p + i, n - i);
            h1 = mix(h1, tail ^ (static_cast<uint64_t>(n - i) << 56));
        }
    }
    uint64_t finalize() const {
        uint64_t r = mix(h0 ^ h1, h2 ^ h3);
        r ^= r >> 30; r *= 0xBF58476D1CE4E5B9ULL;
        r ^= r >> 27; r *= 0x94D049BB133111EBULL;
        return r ^ (r >> 31);
    }
};

static inline uint64_t compute_kv_arch_hash(
    int32_t arch, int32_t H, int32_t num_heads, int32_t depth_early, int32_t depth_single,
    int32_t mlp_h, int32_t txt_in_dim)
{
    uint64_t vals[8] = {
        static_cast<uint64_t>(arch), static_cast<uint64_t>(H),
        static_cast<uint64_t>(num_heads), 128ULL,
        static_cast<uint64_t>(depth_early), static_cast<uint64_t>(depth_single),
        static_cast<uint64_t>(mlp_h), static_cast<uint64_t>(txt_in_dim)
    };
    FastHash64 fh;
    fh.update(vals, sizeof(vals));
    return fh.finalize();
}

static std::atomic<uint64_t> g_fditkv_tmp_seq{1};

static inline FILE* fopen_wb_utf8(const std::string& path) {
#ifdef _WIN32
    int wl = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    if (wl <= 0) return nullptr;
    std::vector<wchar_t> w(static_cast<size_t>(wl));
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, w.data(), wl);
    return _wfopen(w.data(), L"wb");
#else
    return fopen(path.c_str(), "wb");
#endif
}

static inline bool fseek_i64_set(FILE* fp, int64_t offset) {
#ifdef _WIN32
    return _fseeki64(fp, offset, SEEK_SET) == 0;
#else
    return fseeko(fp, static_cast<off_t>(offset), SEEK_SET) == 0;
#endif
}

static inline bool atomic_rename_file(const std::string& tmp_path, const char* dst_path) {
#ifdef _WIN32
    int wl1 = MultiByteToWideChar(CP_UTF8, 0, tmp_path.c_str(), -1, nullptr, 0);
    int wl2 = MultiByteToWideChar(CP_UTF8, 0, dst_path, -1, nullptr, 0);
    if (wl1 <= 0 || wl2 <= 0) return false;
    std::vector<wchar_t> wt(static_cast<size_t>(wl1)), wd(static_cast<size_t>(wl2));
    MultiByteToWideChar(CP_UTF8, 0, tmp_path.c_str(), -1, wt.data(), wl1);
    MultiByteToWideChar(CP_UTF8, 0, dst_path, -1, wd.data(), wl2);
    return MoveFileExW(wt.data(), wd.data(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
#else
    return ::rename(tmp_path.c_str(), dst_path) == 0;
#endif
}

static inline void remove_file_quiet(const std::string& path) {
#ifdef _WIN32
    int wl = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    if (wl > 0) {
        std::vector<wchar_t> w(static_cast<size_t>(wl));
        MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, w.data(), wl);
        (void)DeleteFileW(w.data());
    }
#else
    (void)::unlink(path.c_str());
#endif
}

static inline unsigned long current_pid_ul() {
#ifdef _WIN32
    return static_cast<unsigned long>(_getpid());
#else
    return static_cast<unsigned long>(::getpid());
#endif
}

static void build_timestep_emb_bf16(float t, __nv_bfloat16 out[256]) {
    const float ts = t * 1000.0f;
    const double log_max = log(10000.0);
    for (int i = 0; i < 128; ++i) {
        float freq = static_cast<float>(exp(-log_max * static_cast<double>(i) / 128.0));
        float arg = ts * freq;
        out[i]       = __float2bfloat16(cosf(arg));
        out[i + 128] = __float2bfloat16(sinf(arg));
    }
}

/* Phase K-10b fix1: first-fit multi-slab WeightArena. 256 MiB slabs (~12 cudaMalloc/cudaFree for
 * FLUX.3's ~3 GiB vs ~600 per-tensor round-trips). Tiny bias/norm/scale tensors pack into leftover
 * slab tails via first-fit scan, killing the +540 MiB internal fragmentation of abandoned 64 MiB
 * tails. Slab bases are pushed into eng->weight_allocs so the destructor frees everything (0 B leak).
 * `total_hint` caps the final slab (remaining = hint - allocated); `stream_active` forces 64 MiB
 * slabs so streamed/partially-resident models never over-allocate a huge slab. */
struct WeightArena {
    static constexpr size_t kSlabBytes = 256ULL << 20; /* 256 MiB default slabs */
    static constexpr size_t kStreamSlabBytes = 64ULL << 20; /* 64 MiB when streaming */
    static constexpr size_t kAlignGran = 16ULL << 20; /* 16 MiB align-up granularity for hint cap */

    struct Slab { uint8_t* base; size_t used; size_t cap; };

    std::vector<void*>& slabs; /* ref to eng->weight_allocs (destructor frees every base) */
    std::vector<Slab> open_slabs; /* slabs still accepting first-fit allocations */
    size_t allocated_total = 0; /* sum of every cudaMalloc'd slab byte */
    size_t total_hint = 0; /* upper bound on weight bytes; 0 = unknown -> use full slab cap */
    bool stream_active = false; /* force small slabs when blocks stream over PCIe */

    explicit WeightArena(std::vector<void*>& s) : slabs(s) {}

#ifdef _WIN32
    /* W-1: Pre-allocate 1 exact-size resident VRAM slab on Windows WDDM so ~20 cudaMalloc/cudaFree
     * VidMm round-trips collapse to 1. Falls back cleanly to 256 MiB slabs on OOM. */
    bool reserve_single_slab(size_t exact_bytes) {
        if (exact_bytes == 0u || !open_slabs.empty() || !slabs.empty()) return false;
        if (exact_bytes > SIZE_MAX - 255u) return false;
        const size_t aligned_cap = (exact_bytes + 255u) & ~size_t(255u);
        void* d = nullptr;
        if (cudaMalloc(&d, aligned_cap) != cudaSuccess) {
            (void)cudaGetLastError(); /* clear sticky OOM before multi-slab fallback */
            return false;
        }
        slabs.push_back(d);
        allocated_total += aligned_cap;
        open_slabs.push_back(Slab{static_cast<uint8_t*>(d), 0u, aligned_cap});
        return true;
    }
#endif

    void* alloc(size_t nbytes) {
        /* 256-byte alignment for cuBLASLt NVFP4/INT8/BF16 TMA / 16B vector loads! */
        if (nbytes > SIZE_MAX - 255u) return nullptr; /* overflow guard on align-up */
        size_t aligned = (nbytes == 0) ? 256u : ((nbytes + 255u) & ~size_t(255u));

        /* First-fit scan: pack into any open slab's leftover tail. */
        for (size_t i = 0; i < open_slabs.size(); ++i) {
            Slab& s = open_slabs[i];
            if (s.used + aligned <= s.cap) {
                void* p = s.base + s.used;
                s.used += aligned;
                return p;
            }
        }

        /* No open slab fits -> allocate a new one, capped by remaining hint. */
        const size_t slab_cap = stream_active ? kStreamSlabBytes : kSlabBytes;
        size_t slab_sz = (aligned < slab_cap) ? slab_cap : aligned; /* >= aligned ALWAYS */
        if (total_hint > 0 && aligned < slab_cap) {
            const size_t remaining = (total_hint > allocated_total) ? (total_hint - allocated_total) : 0;
            const size_t align_rem = (remaining + kAlignGran - 1u) & ~(kAlignGran - 1u);
            const size_t capped = (align_rem > aligned) ? align_rem : aligned;
            if (capped < slab_sz) slab_sz = capped;
        }

        void* d = nullptr;
        if (cudaMalloc(&d, slab_sz) == cudaSuccess) {
            slabs.push_back(d);
            allocated_total += slab_sz;
            open_slabs.push_back(Slab{static_cast<uint8_t*>(d), aligned, slab_sz});
            return d;
        }
        /* Tight-VRAM OOM edge case: graceful exact-size fallback, no wasted tail space. */
        if (slab_sz > aligned) {
            void* e = nullptr;
            if (cudaMalloc(&e, aligned) == cudaSuccess) {
                slabs.push_back(e);
                allocated_total += aligned;
                return e;
            }
        }
        return nullptr;
    }
};

#ifdef _WIN32
/*
 * W-1: Thread-safe process-wide reusable pinned staging ring keyed by CUDA device id.
 * Eliminates repeated 4x16 MiB cudaHostAlloc/cudaFreeHost VidMm stalls across reloads
 * (ComfyUI / batch / server). Each slot includes +2*4096 B headroom for W-2 sector-aligned
 * direct I/O. Opt-out: FDIT_NO_PIN_CACHE=1.
 *
 * Teardown safety: heap-allocated immortal singleton (never destroyed by a C++ static
 * destructor during DllMain(DLL_PROCESS_DETACH)); cleanup is registered once via std::atexit
 * (runs while CUDA runtime is still alive and tolerates cudaErrorCudartUnloading).
 */
struct WinStagingRing {
    std::vector<uint8_t*> bufs;
    std::vector<cudaEvent_t> evs;
    size_t slot_payload_sz = 0u;
    size_t slot_alloc_sz = 0u;
    bool pinned = false;
    bool from_pool = false;
    int dev_id = -1;
};

struct WinStagingPool {
    static constexpr size_t kAlignHeadroom = 2u * 4096u;

    std::mutex mu;
    bool in_use = false;
    bool shutting_down = false;
    bool atexit_registered = false;
    int dev_id = -1;
    size_t slot_payload_sz = 0u;
    size_t slot_alloc_sz = 0u;
    std::vector<uint8_t*> bufs;
    std::vector<cudaEvent_t> evs;

    static WinStagingPool& instance() {
        static WinStagingPool* p = new WinStagingPool();
        return *p;
    }

    static void free_pinned_vectors(std::vector<uint8_t*>& vbufs, std::vector<cudaEvent_t>& vevs, int target_dev) {
        if (vbufs.empty() && vevs.empty()) return;
        int prev_dev = -1;
        const bool had_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
        bool switched = false;
        if (target_dev >= 0 && (!had_prev || prev_dev != target_dev)) {
            cudaError_t es = cudaSetDevice(target_dev);
            if (es == cudaErrorCudartUnloading || es == cudaErrorInitializationError) {
                vevs.clear();
                vbufs.clear();
                return;
            }
            switched = (es == cudaSuccess);
        }
        for (auto& e : vevs) {
            if (e) {
                cudaError_t ce = cudaEventDestroy(e);
                e = nullptr;
                if (ce == cudaErrorCudartUnloading) break;
            }
        }
        vevs.clear();
        for (auto& b : vbufs) {
            if (b) {
                cudaError_t ce = cudaFreeHost(b);
                b = nullptr;
                if (ce == cudaErrorCudartUnloading) break;
            }
        }
        vbufs.clear();
        if (switched && had_prev && prev_dev >= 0) {
            (void)cudaSetDevice(prev_dev);
        }
        (void)cudaGetLastError();
    }

    static bool alloc_pinned_vectors(size_t ns, size_t alloc_sz,
                                     std::vector<uint8_t*>& vbufs, std::vector<cudaEvent_t>& vevs) {
        vbufs.assign(ns, nullptr);
        vevs.assign(ns, nullptr);
        for (size_t s = 0; s < ns; ++s) {
            void* p = nullptr;
            if (cudaHostAlloc(&p, alloc_sz, cudaHostAllocDefault) != cudaSuccess ||
                cudaEventCreateWithFlags(&vevs[s], cudaEventDisableTiming) != cudaSuccess) {
                if (p) (void)cudaFreeHost(p);
                (void)cudaGetLastError();
                free_pinned_vectors(vbufs, vevs, -1);
                return false;
            }
            vbufs[s] = static_cast<uint8_t*>(p);
        }
        return true;
    }

    static void atexit_cleanup() {
        WinStagingPool& pool = instance();
        std::unique_lock<std::mutex> lk(pool.mu, std::try_to_lock);
        if (!lk.owns_lock()) return;
        pool.shutting_down = true;
        if (pool.in_use) return;
        free_pinned_vectors(pool.bufs, pool.evs, pool.dev_id);
        pool.dev_id = -1;
        pool.slot_payload_sz = 0u;
        pool.slot_alloc_sz = 0u;
    }

    bool checkout(int cur_dev, size_t want_slots, size_t want_payload_sz, WinStagingRing& out, bool& out_oom) {
        out_oom = false;
        std::lock_guard<std::mutex> lk(mu);
        if (in_use || shutting_down) return false;
        const size_t want_alloc_sz = want_payload_sz + kAlignHeadroom;
        if (!bufs.empty() && dev_id == cur_dev &&
            bufs.size() >= want_slots && evs.size() >= want_slots &&
            slot_alloc_sz >= want_alloc_sz && slot_payload_sz >= want_payload_sz) {
            in_use = true;
            out.bufs.assign(bufs.begin(), bufs.begin() + static_cast<ptrdiff_t>(want_slots));
            out.evs.assign(evs.begin(), evs.begin() + static_cast<ptrdiff_t>(want_slots));
            out.slot_payload_sz = want_payload_sz;
            out.slot_alloc_sz = slot_alloc_sz;
            out.pinned = true;
            out.from_pool = true;
            out.dev_id = cur_dev;
            return true;
        }
        if (!bufs.empty() || !evs.empty()) {
            free_pinned_vectors(bufs, evs, dev_id);
            dev_id = -1;
            slot_payload_sz = 0u;
            slot_alloc_sz = 0u;
        }
        if (!alloc_pinned_vectors(want_slots, want_alloc_sz, bufs, evs)) {
            out_oom = true;
            return false;
        }
        if (!atexit_registered) {
            atexit_registered = true;
            (void)std::atexit(&WinStagingPool::atexit_cleanup);
        }
        dev_id = cur_dev;
        slot_payload_sz = want_payload_sz;
        slot_alloc_sz = want_alloc_sz;
        in_use = true;
        out.bufs = bufs;
        out.evs = evs;
        out.slot_payload_sz = want_payload_sz;
        out.slot_alloc_sz = want_alloc_sz;
        out.pinned = true;
        out.from_pool = true;
        out.dev_id = cur_dev;
        return true;
    }

    void checkin(WinStagingRing& ring) {
        if (!ring.from_pool) return;
        std::lock_guard<std::mutex> lk(mu);
        ring.bufs.clear();
        ring.evs.clear();
        ring.from_pool = false;
        ring.pinned = false;
        in_use = false;
        if (shutting_down) {
            free_pinned_vectors(bufs, evs, dev_id);
            dev_id = -1;
            slot_payload_sz = 0u;
            slot_alloc_sz = 0u;
        }
    }
};

struct WinStagingRingGuard {
    WinStagingRing ring;
    cudaStream_t st = nullptr;

    void release() {
        if (ring.pinned) (void)cudaStreamSynchronize(st);
        if (ring.from_pool) {
            WinStagingPool::instance().checkin(ring);
        } else {
            if (ring.pinned) {
                WinStagingPool::free_pinned_vectors(ring.bufs, ring.evs, -1);
            } else {
                for (auto& b : ring.bufs) { delete[] b; b = nullptr; }
                ring.bufs.clear();
                ring.evs.clear();
            }
            ring.pinned = false;
        }
        ring.slot_payload_sz = 0u;
        ring.slot_alloc_sz = 0u;
    }

    ~WinStagingRingGuard() { release(); }
};
#endif

} /* namespace */

struct FditFlux3Engine {
    cublasLtHandle_t lt = nullptr;
    void* lt_ws = nullptr;
    size_t lt_ws_bytes = 32ULL << 20; /* 32 MiB cuBLASLt workspace */

    int32_t arch = FDIT_ARCH_FLUX3;
    int32_t H = 3072;
    int32_t num_heads = 24;
    int32_t mlp_h = 9216;
    int32_t depth_early = 5;
    int32_t depth_single = 28;
    int32_t in_ch = 128;
    int32_t txt_in_dim = 20480;
    bool flow_map = false;
    bool has_guidance = false; /* Optional guidance_in (FLUX.2 [dev] 32B) */

    std::vector<void*> weight_allocs;
    cudaStream_t upload_stream = nullptr; /* async H2D weight upload stream; drained in ~FditFlux3Engine */
    std::thread lt_warmup_thread; /* Phase K-12d: overlapped cuBLASLt BF16 warmup; joined FIRST in dtor. */
    std::unique_ptr<MappedFile> pending_unmap; /* K-19c: deferred MappedFile unmap (~100 ms TLB shootdown). */
    std::thread unmap_thread;     /* K-19c: async munmap started on Step 2 (avoids Step 0/1 mmap_lock stall). */
    uint64_t forward_calls = 0;
    size_t weights_bytes = 0;
    int32_t i8_count = 0;
    int32_t w4a8_count = 0;
    int32_t w6a8_count = 0;
    int32_t nvfp4_count = 0;
    int32_t bf16_count = 0;
    bool all_packed_fuseable = true;    /* #370 P2-2: tracked across every actual W4A8/W6A8 layer */
    size_t max_packed_unpack_bytes = 0; /* 0 for pure INT8/NVFP4; 54-96 MiB for W4A8/W6A8! */
    int8_t* d_w_unpack = nullptr;

    bool has_image_cond = false;
    Bf16Linear emb_in_img;
    Bf16Linear emb_in_img_cond;
    Bf16Linear txt_in;
    Bf16Linear time_in_0, time_in_1;
    Bf16Linear guidance_in_0, guidance_in_1;
    Bf16Linear ref_time_in_0, ref_time_in_1;
    Bf16Linear early_mod_img, early_mod_img_cond, early_mod_txt;
    Bf16Linear single_mod_img, single_mod_img_cond, single_mod_txt;
    Bf16Linear final_mod, final_lin;

    std::vector<Flux3BlockW> img_blocks;
    std::vector<Flux3BlockW> img_cond_blocks;
    std::vector<Flux3BlockW> txt_blocks;
    std::vector<Flux3BlockW> single_blocks;
    std::vector<Flux2DoubleBlockW> f2_double_blocks;
    std::vector<Flux2SingleBlockW> f2_single_blocks;

    /* Async double-buffered PCIe block streaming (FDIT_STREAM_BLOCKS=1|2 or FDIT_RESIDENT_BLOCKS=N).
     * Arena & pinned vectors declared BEFORE streamer so streamer always drains H2D before host free! */
    int32_t resident_early = 0;  /* early / double blocks kept in VRAM */
    int32_t resident_single = 0; /* single blocks kept in VRAM */
    bool stream_sync_mode = false;
    fdit::PinnedHostArena stream_host_arena;
    std::vector<Flux3BlockOff> img_streamed;
    std::vector<Flux3BlockOff> img_cond_streamed;
    std::vector<Flux3BlockOff> txt_streamed;
    std::vector<Flux3BlockOff> single_streamed;
    std::vector<Flux2DoubleOff> f2_double_streamed;
    std::vector<Flux2SingleOff> f2_single_streamed;
    fdit::DoubleBufBlockStreamer streamer;

    bool has_streamed_blocks() const {
        return !img_streamed.empty() || !img_cond_streamed.empty() || !txt_streamed.empty() ||
               !single_streamed.empty() || !f2_double_streamed.empty() || !f2_single_streamed.empty();
    }

    /* Optional 2-slot LRU CUDA Graph capture cache (FDIT_CUDA_GRAPH=1; sol_tau-invariant via d_sol_tau!).
     * Holding 2 entries keeps Step 0 (dense) and Steps 1..N-1 (sparse --prog-ramp/--prog-sparge)
     * resident simultaneously across multi-image batches without evicting each other. */
    static constexpr int kGraphCacheSize = 2;
    struct StepGraphEntry {
        bool occupied = false;
        StepGraphKey key{};
        cudaGraphExec_t exec = nullptr;
        bool warmed = false;
        bool capture_failed = false;
        uint64_t last_use = 0;
    };
    StepGraphEntry graph_cache[kGraphCacheSize]{};
    uint64_t graph_lru_clock = 0;
    cudaStream_t graph_internal_stream = nullptr;
    cudaEvent_t  graph_sync_ev = nullptr;

    StepGraphEntry* find_graph_slot(const StepGraphKey& k) {
        for (int i = 0; i < kGraphCacheSize; ++i) {
            if (graph_cache[i].occupied && graph_cache[i].key == k) return &graph_cache[i];
        }
        return nullptr;
    }

    bool is_shape_warmed(const StepGraphKey& k) const {
        for (int i = 0; i < kGraphCacheSize; ++i) {
            if (graph_cache[i].occupied && graph_cache[i].warmed &&
                graph_cache[i].key.same_shape_and_nv(k)) {
                return true;
            }
        }
        return false;
    }

    StepGraphEntry& acquire_graph_slot(const StepGraphKey& k) {
        if (StepGraphEntry* hit = find_graph_slot(k)) {
            hit->last_use = ++graph_lru_clock;
            return *hit;
        }
        const bool shape_warm = is_shape_warmed(k);
        int victim = -1;
        for (int i = 0; i < kGraphCacheSize; ++i) {
            if (!graph_cache[i].occupied) { victim = i; break; }
        }
        if (victim < 0) {
            victim = 0;
            for (int i = 1; i < kGraphCacheSize; ++i) {
                if (graph_cache[i].last_use < graph_cache[victim].last_use) victim = i;
            }
            if (graph_cache[victim].exec) {
                if (graph_internal_stream) (void)cudaStreamSynchronize(graph_internal_stream);
                (void)cudaGraphExecDestroy(graph_cache[victim].exec);
                graph_cache[victim].exec = nullptr;
            }
        }
        StepGraphEntry& slot = graph_cache[victim];
        slot.occupied = true;
        slot.key = k;
        slot.exec = nullptr;
        slot.warmed = shape_warm;
        slot.capture_failed = false;
        slot.last_use = ++graph_lru_clock;
        return slot;
    }

    void invalidate_graph() {
        bool any_exec = false;
        for (int i = 0; i < kGraphCacheSize; ++i) {
            if (graph_cache[i].exec) { any_exec = true; break; }
        }
        if (any_exec && graph_internal_stream) {
            /* #460 P2-1: forward() and SyncOnEarlyExit already synchronize caller streams before returning,
             * so never sync a stored caller stream handle that the caller may have destroyed! */
            (void)cudaStreamSynchronize(graph_internal_stream);
        }
        for (int i = 0; i < kGraphCacheSize; ++i) {
            if (graph_cache[i].exec) {
                (void)cudaGraphExecDestroy(graph_cache[i].exec);
                graph_cache[i].exec = nullptr;
            }
            graph_cache[i].occupied = false;
            graph_cache[i].warmed = false;
            graph_cache[i].capture_failed = false;
            graph_cache[i].last_use = 0;
            graph_cache[i].key = StepGraphKey{};
        }
        graph_lru_clock = 0;
    }

    /* Reusable ScratchArena (grown monotonically up to needed max tokens) */
    int32_t cap_tok = 0;
    int32_t cap_txt = 0;
    int32_t cap_img = 0;
    size_t scratch_bytes = 0;
    int8_t*  d_xq = nullptr;        /* [cap_tok, mlp_h] */
    float*   d_xsc = nullptr;       /* [cap_tok] */
    void*    d_qkv = nullptr;       /* BF16 [cap_tok, 3*H] */
    void*    d_mlp = nullptr;       /* BF16 [min(cap_tok, kMlpChunkRows), 2*mlp_h] — token-chunked SwiGLU scratch! */
    void*    d_ada_tmp = nullptr;   /* BF16 [kMlpChunkRows, H] — per-chunk AdaLN scratch (chunked MLP paths ONLY!) */
    size_t   d_mlp_bytes = 0;       /* Allocated d_mlp bytes (NAG base-2 LSE reuse guard in run_f2_double_block). */
    void*    d_attn = nullptr;      /* BF16 [cap_tok, H] */
    void*    d_out = nullptr;       /* BF16 [cap_tok, H] */
    void*    d_x_joint = nullptr;   /* BF16 [cap_tok, H] */
    void*    d_img_tok = nullptr;   /* BF16 [cap_img, H] */
    void*    d_txt_states = nullptr;/* BF16 [cap_txt, H] */
    void*    d_txt_in_cache = nullptr; /* BF16 [cap_txt, H] (FLUX.2 txt_in reuse cache) */
    void*    d_patch_tmp = nullptr; /* BF16 [cap_img, in_ch] */
    float*   d_pos_joint = nullptr; /* F32 [cap_tok, 4] */
    float*   d_pos_txt = nullptr;   /* F32 [cap_txt, 4] */
    int32_t* d_i32_acc = nullptr;   /* [chunk_rows, 2*mlp_h] — chunked so 3072^2 stays <= 512 MiB! */
    int32_t  acc_max_rows = 0;
    void*    d_sage_ws = nullptr;   /* Native INT8 SageAttention workspace */
    size_t   sage_ws_bytes = 0;
    uint8_t* d_nv_bs = nullptr;     /* NVFP4 swizzled activation UE4M3 block scales (~4 MiB) */
    float*   d_nv_ts = nullptr;     /* NVFP4 dynamic activation tensor scale [1] (on device!) */
    float*   d_nv_ab = nullptr;     /* NVFP4 cuBLASLt device alpha/beta [2] (zero host sync!) */
    float*   d_nv_layer_ts = nullptr; /* Per-layer Step-0 cached tscale * 1.25 for FDIT_NVFP4_1PASS=1 */
    bool     nv_ts_valid = false;
    bool     nv_1pass_active = false; /* step-scoped flag: true during Step 1..N when FDIT_NVFP4_1PASS=1 */
    bool     nv_1pass_record = false; /* step-scoped flag: true during Step 0 when FDIT_NVFP4_1PASS=1 */

    /* Opt-in First-Block Cache (FBC / Wavespeed): lazy-allocated ONLY when fbc_thr > 0 (0 B when off!). */
    float    fbc_thr = 0.0f;
    int32_t  fbc_max_consec = 1;
    int32_t  fbc_consec = 0;
    int32_t  fbc_total_skips = 0;
    float    fbc_last_l1 = -1.0f;
    bool     fbc_valid = false;
    int32_t  fbc_cap_img = 0;
    void*    d_fbc_prev_b0 = nullptr;  /* BF16 [fbc_cap_img, H] */
    void*    d_fbc_residual = nullptr; /* BF16 [fbc_cap_img, H] */
    float*   d_fbc_sums2 = nullptr;    /* F32 [2] */

    void free_fbc() {
        if (d_fbc_prev_b0) { cudaFree(d_fbc_prev_b0); d_fbc_prev_b0 = nullptr; }
        if (d_fbc_residual) { cudaFree(d_fbc_residual); d_fbc_residual = nullptr; }
        if (d_fbc_sums2) { cudaFree(d_fbc_sums2); d_fbc_sums2 = nullptr; }
        fbc_cap_img = 0;
        fbc_valid = false;
        fbc_consec = 0;
        fbc_last_l1 = -1.0f;
    }

    bool ensure_fbc(int32_t n_img) {
        if (n_img <= fbc_cap_img && d_fbc_prev_b0 && d_fbc_residual && d_fbc_sums2) return true;
        free_fbc();
        size_t nb = static_cast<size_t>(n_img) * static_cast<size_t>(H) * 2u;
        if (cudaMalloc(&d_fbc_prev_b0, nb) != cudaSuccess ||
            cudaMalloc(&d_fbc_residual, nb) != cudaSuccess ||
            cudaMalloc(&d_fbc_sums2, 2u * sizeof(float)) != cudaSuccess) {
            (void)cudaGetLastError();
            free_fbc();
            return false;
        }
        fbc_cap_img = n_img;
        return true;
    }

    /* Wave FD-W9: native TaylorSeer + MagCache zero-training step cache.
     * Cache ONLY the final DiT output velocity/residual in a fixed pre-allocated BF16 ring
     * (<= 3 latent-sized buffers, ZERO per-step cudaMalloc, 100% CUDA-Graph safe once the
     * ring is sized). NEVER allocates per-block FP32 derivative rings. mode == 0 (OFF) is a
     * 100% bit-exact zero-overhead no-op vs the existing engine. Auto-bypass (force full
     * forward + reset derivative history) on warmup steps, shape/batch change, LanPaint /
     * concept / eraser inner steps, new-texture boundaries, or while an outer CUDA Graph
     * capture is active (host-side gate fills must not run inside a capture). */
    int32_t sc_mode = 0;            /* 0=OFF, 1=TAYLOR_SEER, 2=MAG_CACHE */
    int32_t sc_interval = 1;        /* apply cache every N steps (MagCache cadence) */
    int32_t sc_warmup_steps = 0;    /* steps < warmup always bypass */
    float   sc_mag_thresh = 0.0f;   /* MagCache magnitude-ratio skip threshold */
    int64_t sc_step = 0;            /* cached-forward step counter */
    int32_t sc_lat_h = -1;          /* shape-change detector */
    int32_t sc_lat_w = -1;
    bool    sc_valid = false;       /* derivative / residual history present */
    int64_t sc_applied = 0;         /* stats: forwards where the cache path ran */
    int64_t sc_bypassed = 0;        /* stats: forwards forced through full forward */
    int32_t sc_cap_img = 0;
    void*   d_sc_ring[3] = {nullptr, nullptr, nullptr}; /* BF16 [cap_img*in_ch] x 3 */
    __nv_bfloat16* d_sc_gate = nullptr;                 /* BF16 [in_ch] scalar-gate buffer */
    float*  d_sc_sums2 = nullptr;                      /* F32 [2] MagCache magnitude sums */
    /* P0 fix: persistent host gate buffers (rotating pool) so the async H2D copy in fill_sc_gate
     * never references a destroyed stack vector (async DMA UAF). The forward ends with a full
     * stream sync, so a slot is never overwritten while its copy is still queued. */
    std::vector<std::vector<__nv_bfloat16>> sc_gate_pool;
    int32_t sc_gate_slot = 0;
    /* MagCache deferred magnitude sums: the D2H copy is queued async at the END of apply and
     * consumed by the NEXT step's decision (the forward's final stream sync guarantees
     * completion), so no mid-step host sync is ever needed. */
    float  h_sc_sums2[2] = {0.0f, 0.0f};
    bool   sc_sums_valid = false;
    /* P0 fix (hop-4): ring history depth (true DiT outputs recorded, 0..2) and consecutive-HIT
     * cap -- a refresh (MISS) is forced after (interval - 1) hits so a stale forecast can never
     * run forever; both reset on every bypass. */
    int32_t sc_hist_cnt = 0;
    int32_t sc_consec_hits = 0;

    void free_step_cache() {
        /* Drain any queued async ring/gate copies before releasing the buffers so the
         * free/realloc path is deterministic under stream_sync_mode == false. */
        (void)cudaDeviceSynchronize();
        for (int32_t i = 0; i < 3; ++i) {
            if (d_sc_ring[i]) { cudaFree(d_sc_ring[i]); d_sc_ring[i] = nullptr; }
        }
        if (d_sc_gate) { cudaFree(d_sc_gate); d_sc_gate = nullptr; }
        if (d_sc_sums2) { cudaFree(d_sc_sums2); d_sc_sums2 = nullptr; }
        sc_cap_img = 0;
        sc_valid = false;
    }

    bool ensure_step_cache(int32_t n_img) {
        if (n_img <= sc_cap_img && d_sc_ring[0] && d_sc_ring[1] && d_sc_ring[2] &&
            d_sc_gate && d_sc_sums2) return true;
        free_step_cache();
        const size_t nb = static_cast<size_t>(n_img) * static_cast<size_t>(in_ch) * 2u;
        bool ok = (cudaMalloc(&d_sc_ring[0], nb) == cudaSuccess) &&
                  (cudaMalloc(&d_sc_ring[1], nb) == cudaSuccess) &&
                  (cudaMalloc(&d_sc_ring[2], nb) == cudaSuccess) &&
                  (cudaMalloc(&d_sc_gate, static_cast<size_t>(in_ch) * 2u) == cudaSuccess) &&
                  (cudaMalloc(&d_sc_sums2, 2u * sizeof(float)) == cudaSuccess);
        if (!ok) { (void)cudaGetLastError(); free_step_cache(); return false; }
        /* P0 fix: zero the ring so a !sc_valid step never reads uninit d_sc_ring[0..2]. */
        for (int32_t i = 0; i < 3; ++i) {
            if (cudaMemset(d_sc_ring[i], 0, nb) != cudaSuccess) {
                (void)cudaGetLastError(); free_step_cache(); return false;
            }
        }
        sc_cap_img = n_img;
        return true;
    }

    /* Fill the BF16 per-channel gate buffer with a constant scalar (host-side fill + async H2D;
     * only called when no outer CUDA Graph capture is active). */
    bool fill_sc_gate(float alpha, cudaStream_t st) {
        /* P0 fix: use a persistent pooled host buffer (outlives the async H2D copy). */
        if (sc_gate_pool.size() < 4u) sc_gate_pool.assign(4u, std::vector<__nv_bfloat16>());
        std::vector<__nv_bfloat16>& host = sc_gate_pool[static_cast<size_t>(sc_gate_slot)];
        sc_gate_slot = (sc_gate_slot + 1) & 3;
        if (host.size() != static_cast<size_t>(in_ch)) host.resize(static_cast<size_t>(in_ch));
        const __nv_bfloat16 ab = __float2bfloat16(alpha);
        for (size_t i = 0; i < host.size(); ++i) host[i] = ab;
        return cudaMemcpyAsync(d_sc_gate, host.data(), host.size() * sizeof(__nv_bfloat16),
                               cudaMemcpyHostToDevice, st) == cudaSuccess;
    }

    /* Wave FD-W9 P0-1: pre-block step-cache probe, called BEFORE the DiT blocks so a HIT skips
     * the forward entirely. Gating runs ONCE per forward here (sc_step / bypass counters are not
     * touched again by apply_step_cache). Returns:
     *   0 = bypass (warmup / shape change / force / capture / interval) -> full DiT, no ring work
     *   1 = HIT: prediction written into d_patch_tmp from history alone -> caller SKIPS the DiT
     *   2 = MISS: caller runs the full DiT, then apply_step_cache seeds / refreshes the ring.
     * force_bypass marks non-smooth transitions (LanPaint / concept / eraser inner steps, new
     * texture); graph_safe == false disables the host-side gate fill during outer captures. */
    int32_t step_cache_probe(int32_t lat_h_, int32_t lat_w_, int32_t n_img, bool force_bypass,
                             bool graph_safe, cudaStream_t st) {
        if (sc_mode == 0) return 0; /* OFF: bit-exact zero-overhead */
        ++sc_step;
        /* P1 fix: int32 overflow guard on ne = n_img * in_ch (BF16 element count). */
        const int64_t ne64 = static_cast<int64_t>(n_img) * static_cast<int64_t>(in_ch);
        if (ne64 > static_cast<int64_t>(INT32_MAX)) {
            ++sc_bypassed;
            sc_valid = false;
            sc_hist_cnt = 0;
            sc_consec_hits = 0;
            return 0;
        }
        const int32_t ne = static_cast<int32_t>(ne64);
        const bool shape_change = (lat_h_ != sc_lat_h || lat_w_ != sc_lat_w);
        const bool warmup = (sc_step <= static_cast<int64_t>(sc_warmup_steps));
        if (shape_change || warmup || force_bypass || !graph_safe || !ensure_step_cache(n_img)) {
            ++sc_bypassed;
            sc_valid = false; /* reset derivative history */
            sc_hist_cnt = 0; /* P0 fix: bypass resets the ring history + hit streak */
            sc_consec_hits = 0;
            /* P1 fix: a forced bypass (LanPaint / inpaint / CFG-Zero* / need_ref / FBC /
             * final-step boundary) restarts the sticky step counter so warmup re-applies. */
            if (force_bypass) sc_step = 0;
            sc_lat_h = lat_h_;
            sc_lat_w = lat_w_;
            return 0;
        }
        sc_lat_h = lat_h_;
        sc_lat_w = lat_w_;
        const int32_t iv = (sc_interval > 0) ? sc_interval : 1;
        /* P0 fix: the cadence applies to BOTH modes -- off-cadence steps are bypasses (return 0)
         * so a HIT can never be reported on a non-cached step. */
        if ((sc_step % iv) != 0) {
            ++sc_bypassed;
            return 0;
        }
        if (!sc_valid || sc_hist_cnt == 0) return 2; /* no history yet: full DiT, then seed the ring */
        /* P0 fix (hop-4): cap consecutive hits -- after (iv - 1) hits force a refresh (MISS) so
         * a stale forecast can never run forever. */
        if (sc_consec_hits >= iv - 1) { ++sc_bypassed; return 2; }
        /* P0 fix (MagCache): the HIT/MISS decision happens HERE from the PREVIOUS miss's
         * deferred magnitude sums -- below threshold -> HIT (skip the DiT), otherwise MISS
         * (full DiT, then apply_step_cache refreshes the ring). */
        if (sc_mode == FDIT_STEP_CACHE_MAG_CACHE) {
            bool mag_hit = false;
            if (sc_mag_thresh > 0.0f && sc_sums_valid &&
                std::isfinite(h_sc_sums2[0]) && std::isfinite(h_sc_sums2[1]) && h_sc_sums2[1] > 1e-6f) {
                mag_hit = (h_sc_sums2[0] / h_sc_sums2[1]) < sc_mag_thresh;
            }
            if (!mag_hit) { ++sc_bypassed; return 2; }
        } else if (sc_hist_cnt < 2) {
            /* TaylorSeer order-1 FD needs TWO recorded outputs before it can forecast. */
            ++sc_bypassed;
            return 2;
        }
        void* prev_out = d_sc_ring[0];
        void* hist2 = d_sc_ring[1];
        void* scratch = d_sc_ring[2];
        /* HIT: forecast the output from the ring WITHOUT running the DiT blocks. The ring is NOT
         * rotated here -- it is only refreshed after a real DiT miss. P1 fix: compute the
         * forecast into SCRATCH first and copy/add into d_patch_tmp LAST, so an error return 0
         * never leaves d_patch_tmp (the DiT input) corrupted. */
        if (sc_mode == FDIT_STEP_CACHE_TAYLOR_SEER) {
            /* Order-1 FD forecast from history: out = prev_out + (prev_out - hist2). */
            if (fdit_sub_bf16(prev_out, hist2, scratch, ne, st) != cudaSuccess) { ++sc_bypassed; return 0; }
            if (!fill_sc_gate(1.0f, st)) { ++sc_bypassed; return 0; }
            if (cudaMemcpyAsync(d_patch_tmp, prev_out, static_cast<size_t>(ne) * 2u, cudaMemcpyDeviceToDevice, st) != cudaSuccess) { ++sc_bypassed; return 0; }
            if (fdit_gated_residual_add_bf16(d_patch_tmp, scratch, d_sc_gate, n_img, in_ch, st) != cudaSuccess) { ++sc_bypassed; return 0; }
        } else {
            /* MagCache: carry the cached residual forward: out = prev_out + hist2. */
            if (!fill_sc_gate(1.0f, st)) { ++sc_bypassed; return 0; }
            if (cudaMemcpyAsync(d_patch_tmp, prev_out, static_cast<size_t>(ne) * 2u, cudaMemcpyDeviceToDevice, st) != cudaSuccess) { ++sc_bypassed; return 0; }
            if (fdit_gated_residual_add_bf16(d_patch_tmp, hist2, d_sc_gate, n_img, in_ch, st) != cudaSuccess) { ++sc_bypassed; return 0; }
        }
        ++sc_consec_hits;
        ++sc_applied; /* P1 fix: applied counts HITs ONLY (misses are counted once via bypassed) */
        return 1;
    }

    /* Apply the step cache AFTER a real DiT miss (probe returned 2): correct the final DiT output
     * residual held in d_patch_tmp [n_img, in_ch] and refresh the ring. Gating already ran in
     * step_cache_probe (no counter re-increments here). */
    void apply_step_cache(int32_t lat_h_, int32_t lat_w_, int32_t n_img, cudaStream_t st) {
        (void)lat_h_; (void)lat_w_; /* shape tracking lives in the probe */
        if (sc_mode == 0) return;
        /* P1 fix: int32 overflow guard on ne = n_img * in_ch. */
        const int64_t ne64 = static_cast<int64_t>(n_img) * static_cast<int64_t>(in_ch);
        if (ne64 > static_cast<int64_t>(INT32_MAX)) { ++sc_bypassed; sc_valid = false; return; }
        const int32_t ne = static_cast<int32_t>(ne64);
        void* cur = d_patch_tmp;
        void* prev_out = d_sc_ring[0];
        void* hist2 = d_sc_ring[1];
        void* scratch = d_sc_ring[2];
        if (!sc_valid) {
            /* P0 fix (MagCache seed): prev_out <- cur and hist2 <- ZERO (the cached residual is
             * the DELTA, not the output), so a HIT forecasts prev_out + hist2 == cur -- never
             * 2*cur. */
            if (cudaMemcpyAsync(prev_out, cur, static_cast<size_t>(ne) * 2u, cudaMemcpyDeviceToDevice, st) != cudaSuccess) { ++sc_bypassed; return; }
            if (cudaMemsetAsync(hist2, 0, static_cast<size_t>(ne) * 2u, st) != cudaSuccess) { ++sc_bypassed; return; }
            sc_valid = true;
            sc_hist_cnt = 1;
            sc_consec_hits = 0;
            sc_sums_valid = false; /* no magnitude history yet */
            return;
        }
        if (sc_mode == FDIT_STEP_CACHE_TAYLOR_SEER) {
            /* P0 fix: on a real DiT MISS the exact output in d_patch_tmp is NEVER overwritten --
             * only record it: rotate the history (hist2 <- old prev_out, prev_out <- cur) so the
             * next HIT forecasts out = prev_out + (prev_out - hist2) from true outputs. */
            if (cudaMemcpyAsync(hist2, prev_out, static_cast<size_t>(ne) * 2u, cudaMemcpyDeviceToDevice, st) != cudaSuccess) { ++sc_bypassed; return; }
            if (cudaMemcpyAsync(prev_out, cur, static_cast<size_t>(ne) * 2u, cudaMemcpyDeviceToDevice, st) != cudaSuccess) { ++sc_bypassed; return; }
            sc_valid = true;
            sc_hist_cnt = (sc_hist_cnt < 2) ? (sc_hist_cnt + 1) : 2;
            sc_consec_hits = 0;
            return;
        }
        /* MagCache MISS: cache the DELTA (cur - prev_out) as the new residual and queue the
         * magnitude sums for the NEXT step's deferred hit decision (async D2H -- no mid-step
         * cudaStreamSynchronize; the forward's final stream sync guarantees completion). */
        if (fdit_sub_bf16(cur, prev_out, scratch, ne, st) != cudaSuccess) { ++sc_bypassed; sc_valid = false; return; }
        if (fdit_fbc_delta_l1_bf16(cur, prev_out, hist2, d_sc_sums2, ne, st) != cudaSuccess) { ++sc_bypassed; sc_valid = false; return; }
        sc_sums_valid = (cudaMemcpyAsync(h_sc_sums2, d_sc_sums2, sizeof(h_sc_sums2),
                                         cudaMemcpyDeviceToHost, st) == cudaSuccess);
        if (cudaMemcpyAsync(hist2, scratch, static_cast<size_t>(ne) * 2u, cudaMemcpyDeviceToDevice, st) != cudaSuccess) { ++sc_bypassed; return; }
        if (cudaMemcpyAsync(prev_out, cur, static_cast<size_t>(ne) * 2u, cudaMemcpyDeviceToDevice, st) != cudaSuccess) { ++sc_bypassed; return; }
        sc_valid = true;
        sc_hist_cnt = (sc_hist_cnt < 2) ? (sc_hist_cnt + 1) : 2;
        sc_consec_hits = 0;
    }

    /* Small fixed modulation scratch (~1 MiB); 3 separate d_temb slots avoid NonBlocking stream race (#282 P1-1)! */
    void* d_temb[3] = {nullptr, nullptr, nullptr}; /* BF16 [256] x 3 */
    __nv_bfloat16* h_temb_pinned[3] = {nullptr, nullptr, nullptr};
    float* d_sol_tau = nullptr;        /* W-3: 4-byte device scalar updated async per step for tau-invariant CUDA Graphs */
    float* h_sol_tau_pinned = nullptr; /* W-3: 4-byte pinned host staging (pageable malloc fallback) */
    bool   h_sol_tau_is_pinned = false;
    void* d_vec_tmp = nullptr;      /* BF16 [H] */
    void* d_vec_img = nullptr;      /* BF16 [H] */
    void* d_vec_zero = nullptr;     /* BF16 [H] */
    void* d_vec_tgt = nullptr;      /* BF16 [H] */
    void* d_mod_ei = nullptr;       /* BF16 [3*H] */
    void* d_mod_ec = nullptr;       /* BF16 [3*H] (FLUX.3 image_cond early mod) */
    void* d_mod_et = nullptr;       /* BF16 [3*H] */
    void* d_mod_si = nullptr;       /* BF16 [3*H] */
    void* d_mod_sc = nullptr;       /* BF16 [3*H] (FLUX.3 image_cond single mod) */
    void* d_mod_st = nullptr;       /* BF16 [3*H] */
    void* d_mod_fin = nullptr;      /* BF16 [2*H] */

    bool txt_cache_valid = false;
    int32_t cached_txt_len = 0;
    int32_t cached_pos_h = 0, cached_pos_w = 0, cached_pos_t = 0;
    int32_t cached_pos_r = 0;
    uint64_t cached_pos_rgen = 0;

    /* Phase E1-v2a: Native FLUX.3 multi-reference image_cond stream (joint [image, image_cond, txt]). */
    int32_t  f3_ref_n_tok = 0;
    uint64_t f3_ref_gen = 0;
    bool     f3_ref_states_valid = false;
    void*    d_f3_ref_raw = nullptr;    /* BF16 [f3_ref_n_tok, in_ch] (row-major tokens) */
    void*    d_f3_ref_states = nullptr; /* BF16 [f3_ref_n_tok, H] (post early_blocks cache) */
    float*   d_f3_ref_pos = nullptr;    /* F32  [f3_ref_n_tok, 4]: (0, r*0.5, c*0.5, -1 - i) */
    std::vector<float> h_f3_ref_pos;

    void clear_f3_refs() {
        invalidate_graph();
        if (d_f3_ref_raw)    { (void)cudaFree(d_f3_ref_raw);    d_f3_ref_raw = nullptr; }
        if (d_f3_ref_states) { (void)cudaFree(d_f3_ref_states); d_f3_ref_states = nullptr; }
        if (d_f3_ref_pos)    { (void)cudaFree(d_f3_ref_pos);    d_f3_ref_pos = nullptr; }
        h_f3_ref_pos.clear();
        f3_ref_n_tok = 0;
        f3_ref_states_valid = false;
        f3_ref0_h = 0; f3_ref0_w = 0; f3_ref0_tok = 0;   /* FM-36: ref[0] dims cleared */
        ++f3_ref_gen;
        cached_pos_r = -1;
        nv_ts_valid = false;
        fbc_valid = false;
        fbc_consec = 0;
    }
    int32_t attn_mode = FDIT_ATTN_SAGE_INT8;
    float   sol_tau = 0.50f;
    float   sparge_k_sim = 0.55f;
    bool    sol_keep_boundary = true;
    FditAttnCallback attn_cb = nullptr;
    void* attn_ctx = nullptr;

    /* Phase L-1a: FLUX.2 causal multi-reference KV cache (post-RoPE [N_ref, 2*H] BF16 per block). */
    int32_t  ref_n_tok = 0;
    int32_t  ref_num_blocks = 0;
    size_t   ref_blk_bytes = 0;
    bool     ref_kv_offloaded = false;
    uint64_t ref_kv_gen = 0;
    /* Phase F2-bidir: FLUX.2 bidirectional t=timestep reference conditioning (opt-in via
     * FDIT_FLUX2_REF_MODE=bidir). ref_n_tok stays 0 in this mode (no causal KV bank). */
    int32_t f2_bidir_ref_n_tok = 0;
    void*   d_f2_ref_raw = nullptr;   /* BF16 [f2_bidir_ref_n_tok, in_ch] row-major transposed patches */
    std::vector<float> h_f2_ref_pos;  /* [f2_bidir_ref_n_tok * 4]: (scale*(ri+1), r, c, 0.0f) */
    /* Phase S1-b: Untwist RoPE config (default beta=0.0 -> bit-exact L-1a!) */
    float    ref_untwist_beta = 0.0f;
    float    ref_untwist_hf_frac = 1.0f;
    float    ref_saved_beta = 0.0f;
    float    ref_saved_hf_frac = 1.0f;
    std::vector<void*> d_ref_kv;
    std::vector<void*> h_ref_kv_pinned;
    void*        d_ref_kv_stage[2] = {nullptr, nullptr};
    cudaStream_t kv_h2d_stream = nullptr;
    cudaEvent_t  kv_ready_ev[2] = {nullptr, nullptr};
    cudaEvent_t  kv_done_ev[2]  = {nullptr, nullptr};

    /* Phase S1-b: DyPE dynamic spectral 2D-RoPE (192 B device LUT, 0 CUDA-Graph recapture!). */
    bool     dype_enabled = false;
    int32_t  dype_base_h = 64;
    int32_t  dype_base_w = 64;
    float    dype_strength = 1.0f;
    float    dype_exponent = 2.0f;
    float    dype_reset_t = 0.35f;
    float*   d_rope_lut48 = nullptr;       /* lazy 192 B [base[16], y[16], x[16]] (0 B when off!) */
    float*   h_rope_lut48_pin = nullptr;   /* lazy 192 B pinned host staging for async H2D */

    void free_dype() {
        if (d_rope_lut48)     { cudaFree(d_rope_lut48);         d_rope_lut48 = nullptr; }
        if (h_rope_lut48_pin) { cudaFreeHost(h_rope_lut48_pin); h_rope_lut48_pin = nullptr; }
    }

    /* Wave 2-D: Opt-in zero-pollution ConceptAttention probe state (0 B VRAM & 0-ULP bypass when off!). */
    bool      concept_enabled = false;
    int32_t   concept_mode = FDIT_CONCEPT_MODE_PROMPT_SPANS;
    int32_t   concept_num = 0;
    int32_t   concept_span_starts[FDIT_CONCEPT_MAX_CONCEPTS] = {};
    int32_t   concept_span_ends[FDIT_CONCEPT_MAX_CONCEPTS] = {};
    uint64_t  concept_eff_mask = 0ULL;
    int32_t   concept_max_tap = -1;
    int32_t   concept_taps_per_step = 0;
    float     concept_t_min = 0.0f;
    float     concept_t_max = 0.95f;
    float     concept_temp = 0.07f;
    float     concept_step_weight = 1.0f;
    int32_t   concept_cosine_sim = 1;
    int32_t   concept_detached_len = 0;
    bool      concept_spans_disjoint = true;
    bool      concept_states_cache_valid = false;
    int32_t   concept_lat_h = 0;
    int32_t   concept_lat_w = 0;
    int32_t   concept_cap_img = 0;
    int32_t   concept_accum_steps = 0;
    int32_t   concept_accum_taps = 0;
    double    concept_total_weight = 0.0;
    uint64_t  concept_gen = 0ULL;
    size_t    concept_vram_probe_bytes = 0u;
    size_t    concept_vram_accum_bytes = 0u;
    void*     d_concept_pooled = nullptr;     /* BF16 [concept_num, H] */
    float*    d_concept_accum = nullptr;      /* F32  [concept_num, concept_cap_img] */
    void*     d_concept_raw = nullptr;        /* Mode B: BF16 [detached_len, txt_in_dim] */
    void*     d_concept_cache = nullptr;      /* Mode B: BF16 [detached_len, H] (post early blocks / txt_in) */
    void*     d_concept_states = nullptr;     /* Mode B: BF16 [detached_len, H] (per-step live) */
    void*     d_concept_qkv = nullptr;        /* Mode B: BF16 [detached_len, 3*H] */
    void*     d_concept_attn = nullptr;       /* Mode B: BF16 [detached_len, H] */
    float*    d_concept_pos = nullptr;        /* Mode B: F32  [detached_len, 4] */
    uint16_t* d_concept_tok_spans = nullptr;  /* Mode B: U16  [detached_len] (lo | (hi << 8)) */

    size_t concept_extra_vram_bytes() const {
        return concept_vram_probe_bytes + concept_vram_accum_bytes;
    }

    bool concept_should_record_step(float t) const {
        if (!concept_enabled || concept_eff_mask == 0ULL || concept_num <= 0) return false;
        if (concept_t_min == 0.0f && concept_t_max == 0.0f) return true;
        constexpr float kTol = 1.0e-5f;
        return (t >= concept_t_min - kTol) && (t <= concept_t_max + kTol);
    }

    void free_concept_buffers() {
        auto cf = [](auto*& p) { if (p) { (void)cudaFree(p); p = nullptr; } };
        cf(d_concept_pooled);
        cf(d_concept_accum);
        cf(d_concept_raw);
        cf(d_concept_cache);
        cf(d_concept_states);
        cf(d_concept_qkv);
        cf(d_concept_attn);
        cf(d_concept_pos);
        cf(d_concept_tok_spans);
        concept_vram_probe_bytes = 0u;
        concept_vram_accum_bytes = 0u;
        concept_cap_img = 0;
        concept_lat_h = 0;
        concept_lat_w = 0;
    }

    void clear_concept() {
        const bool was_enabled = concept_enabled || concept_extra_vram_bytes() > 0u;
        if (was_enabled) invalidate_graph();
        free_concept_buffers();
        concept_enabled = false;
        concept_mode = FDIT_CONCEPT_MODE_PROMPT_SPANS;
        concept_num = 0;
        memset(concept_span_starts, 0, sizeof(concept_span_starts));
        memset(concept_span_ends, 0, sizeof(concept_span_ends));
        concept_eff_mask = 0ULL;
        concept_max_tap = -1;
        concept_taps_per_step = 0;
        concept_t_min = 0.0f;
        concept_t_max = 0.95f;
        concept_temp = 0.07f;
        concept_step_weight = 1.0f;
        concept_cosine_sim = 1;
        concept_detached_len = 0;
        concept_spans_disjoint = true;
        concept_states_cache_valid = false;
        concept_accum_steps = 0;
        concept_accum_taps = 0;
        concept_total_weight = 0.0;
        if (was_enabled) ++concept_gen;
    }

    /* FM-36 E1-v2c Slice 2: Attentive Eraser (AAS+SS, arXiv:2412.12974) state.
     * Single immutable d_eraser_mask [lat_h*lat_w] f32 (0 B VRAM & exact 0-ULP bypass when off!). */
    bool      eraser_enabled = false;
    bool      eraser_active = false;          /* set_active(0|1) O(1) toggle */
    bool      eraser_bypass = false;          /* fg_tokens == 0 -> auto 0-ULP bypass */
    FditAttentiveEraserConfig eraser_cfg{};
    float*    d_eraser_mask = nullptr;        /* immutable sanitized latent mask (0 B when disabled) */
    int32_t   eraser_lat_h = 0, eraser_lat_w = 0;
    int32_t   eraser_fg_tokens = 0;
    uint64_t  eraser_eff_mask = 0ULL;
    uint64_t  eraser_early_mask = 0ULL;
    int32_t   eraser_applied_steps = 0;
    int32_t   eraser_applied_blocks = 0;
    int32_t   eraser_ref_aligned_last = 0;
    uint64_t  eraser_gen = 0;
    /* per-forward scratch (set by fdit_flux3_forward, consumed by run_attn) */
    bool      eraser_step_on = false;         /* this step inside [t_min, t_max] & active */
    bool      eraser_attn_fire = false;       /* current block is tapped -> bias attention */
    bool      eraser_ref_aligned_now = false;
    int32_t   eraser_fire_cnt = 0;
    int32_t   eraser_taps_per_step = 0;      /* tapped layers per step (CUDA Graph replay stats) */
    bool      eraser_graph_replay = false;   /* last body ran via cudaGraphLaunch -> use taps, not fire_cnt */
    int32_t   eraser_n_img = 0, eraser_q_img_off = 0;
    int32_t   eraser_t_lo = 0, eraser_t_hi = 0;
    int32_t   eraser_r0_lo = 0, eraser_r0_hi = 0;
    /* ref[0] latent dims for suppress_ref alignment checks */
    int32_t   f3_ref0_h = 0, f3_ref0_w = 0, f3_ref0_tok = 0;
    int32_t   ref0_h = 0, ref0_w = 0, ref0_tok = 0;

    bool eraser_should_record_step(float t) const {
        return eraser_enabled && eraser_active && !eraser_bypass && d_eraser_mask != nullptr &&
               std::isfinite(t) && t >= eraser_cfg.t_min && t <= eraser_cfg.t_max;
    }

    bool eraser_ref_aligned() const {
        if (eraser_cfg.suppress_ref == FDIT_ERASER_REF_FORCE_FIRST) return true;
        if (eraser_cfg.suppress_ref != FDIT_ERASER_REF_AUTO_ALIGNED) return false;
        const int32_t rh = (arch == FDIT_ARCH_FLUX3) ? f3_ref0_h : ref0_h;
        const int32_t rw = (arch == FDIT_ARCH_FLUX3) ? f3_ref0_w : ref0_w;
        return rh > 0 && rw > 0 && rh == eraser_lat_h && rw == eraser_lat_w;
    }

    void eraser_set_layout(int32_t n_img_q, int32_t q_off, int32_t tlo, int32_t thi,
                           int32_t r0lo, int32_t r0hi) {
        eraser_n_img = n_img_q; eraser_q_img_off = q_off;
        eraser_t_lo = tlo; eraser_t_hi = thi; eraser_r0_lo = r0lo; eraser_r0_hi = r0hi;
    }

    bool eraser_e_tap(uint64_t mask, int32_t idx) const {
        return eraser_step_on && idx >= 0 && idx < 64 && ((mask >> idx) & 1ULL) != 0ULL;
    }

    void clear_eraser() {
        const bool was = eraser_enabled || d_eraser_mask != nullptr;
        if (was) invalidate_graph();
        if (d_eraser_mask) { (void)cudaFree(d_eraser_mask); d_eraser_mask = nullptr; }
        eraser_enabled = false;
        eraser_active = false;
        eraser_bypass = false;
        eraser_cfg = FditAttentiveEraserConfig{};
        eraser_lat_h = 0; eraser_lat_w = 0; eraser_fg_tokens = 0;
        eraser_eff_mask = 0ULL; eraser_early_mask = 0ULL;
        eraser_applied_steps = 0; eraser_applied_blocks = 0; eraser_ref_aligned_last = 0;
        eraser_step_on = false; eraser_attn_fire = false; eraser_ref_aligned_now = false;
        eraser_fire_cnt = 0; eraser_taps_per_step = 0; eraser_graph_replay = false;
        eraser_set_layout(0, 0, 0, 0, 0, 0);
        if (was) ++eraser_gen;
    }

    bool ensure_concept_accum(int32_t lat_h, int32_t lat_w, cudaStream_t st) {
        size_t n_img_sz = 0u, elems = 0u, need_b = 0u;
        if (lat_h <= 0 || lat_w <= 0 || concept_num <= 0) return false;
        if (!concept_safe_mul(static_cast<size_t>(lat_h), static_cast<size_t>(lat_w), n_img_sz) ||
            !concept_safe_mul(static_cast<size_t>(concept_num), n_img_sz, elems) ||
            !concept_safe_mul(elems, sizeof(float), need_b)) return false;
        const int32_t n_img = static_cast<int32_t>(n_img_sz);
        bool need_zero = (concept_lat_h != lat_h || concept_lat_w != lat_w);
        if (!d_concept_accum || n_img > concept_cap_img) {
            float* fresh = nullptr;
            if (cudaMalloc(&fresh, need_b) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
            if (d_concept_accum) {
                invalidate_graph();
                (void)cudaFree(d_concept_accum);
            }
            d_concept_accum = fresh;
            concept_cap_img = n_img;
            concept_vram_accum_bytes = need_b;
            need_zero = true;
            ++concept_gen;
        }
        if (need_zero) {
            if (cudaMemsetAsync(d_concept_accum, 0, need_b, st) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
            concept_lat_h = lat_h;
            concept_lat_w = lat_w;
            concept_accum_steps = 0;
            concept_accum_taps = 0;
            concept_total_weight = 0.0;
        }
        return true;
    }

    struct Nv1PassSuppress {
        FditFlux3Engine* e;
        bool saved_act;
        bool saved_rec;
        explicit Nv1PassSuppress(FditFlux3Engine* eng)
            : e(eng), saved_act(eng->nv_1pass_active), saved_rec(eng->nv_1pass_record) {
            e->nv_1pass_active = false;
            e->nv_1pass_record = false;
        }
        ~Nv1PassSuppress() {
            e->nv_1pass_active = saved_act;
            e->nv_1pass_record = saved_rec;
        }
    };

    cudaError_t run_concept_pool_and_accum(
        const void* img_attn_bf16, const void* tok_attn_bf16,
        int32_t n_img, int32_t n_tok, cudaStream_t st)
    {
        cudaError_t e = fdit_detail::concept_pool_spans_bf16(
            tok_attn_bf16, concept_span_starts, concept_span_ends,
            d_concept_pooled, n_tok, concept_num, H, st);
        if (e != cudaSuccess) return e;
        const int32_t rc = fdit_concept_score_accum_bf16(
            img_attn_bf16, d_concept_pooled, d_concept_accum,
            n_img, concept_num, H, concept_temp, concept_step_weight,
            concept_cosine_sim, /*reset_accum=*/0, st);
        return (rc == 0) ? cudaSuccess : cudaErrorInvalidValue;
    }

    /* Invoked right after a FLUX.3 single_block finishes (d_qkv & d_attn live; d_out/d_mlp/d_xq dead when !defer_res). */
    cudaError_t run_f3_concept_hook(
        const Flux3BlockW& blk, int32_t n_img, int32_t txt_off_tok, int32_t n_txt,
        bool tap, bool det_run, bool det_adv, cudaStream_t st)
    {
        if (!tap && !det_run) return cudaSuccess;
        const size_t hb = static_cast<size_t>(H) * 2u;
        if (concept_mode == FDIT_CONCEPT_MODE_PROMPT_SPANS) {
            if (!tap) return cudaSuccess;
            const void* o_txt = static_cast<const uint8_t*>(d_attn) + static_cast<size_t>(txt_off_tok) * hb;
            return run_concept_pool_and_accum(d_attn, o_txt, n_img, n_txt, st);
        }
        Nv1PassSuppress sup{this};
        const int32_t nc = concept_detached_len;
        const uint8_t* ms = static_cast<const uint8_t*>(d_mod_st);
        const void* shift = ms;
        const void* scale = ms + hb;
        const void* gate  = ms + 2u * hb;
        cudaError_t e = fdit_adaln_bf16(d_concept_states, scale, shift, d_out, nc, H, 1e-6f, st);
        if (e != cudaSuccess) return e;
        e = run_quant_linear_bf16(d_out, blk.qkv, nullptr, d_concept_qkv, nc, st);
        if (e != cudaSuccess) return e;
        if (det_adv) {
            /* d_out still holds adaLN(d_concept_states) -> reuse without redundant AdaLN launch! */
            e = run_quant_linear_bf16(d_out, blk.mlp_in, nullptr, d_mlp, nc, st);
            if (e != cudaSuccess) return e;
        }
        const float* d_lut = dype_enabled ? d_rope_lut48 : nullptr;
        e = fdit_detail::qknorm_rope_4d_qkv_lut_bf16(
            d_concept_qkv, blk.q_norm_scale, blk.k_norm_scale, d_concept_pos, d_lut,
            nc, num_heads, 1e-6f, 10000.0f, st);
        if (e != cudaSuccess) return e;
        e = fdit_detail::concept_cross_attn_bf16(
            d_concept_qkv, d_qkv, d_concept_tok_spans, d_concept_attn, nc, n_img, num_heads, st);
        if (e != cudaSuccess) return e;
        if (tap) {
            e = run_concept_pool_and_accum(d_attn, d_concept_attn, n_img, nc, st);
            if (e != cudaSuccess) return e;
        }
        if (det_adv) {
            e = run_quant_linear_bf16(d_concept_attn, blk.attn_out, nullptr, d_out, nc, st);
            if (e != cudaSuccess) return e;
            e = run_swiglu_linear_bf16(d_mlp, blk.mlp_out, d_out, d_out, nc, st);
            if (e != cudaSuccess) return e;
            e = fdit_gated_residual_add_bf16(d_concept_states, d_out, gate, nc, H, st);
            if (e != cudaSuccess) return e;
        }
        return cudaSuccess;
    }

    /* Invoked right after a FLUX.2 double_block finishes ([txt, img] layout; d_out/d_mlp/d_xq dead). */
    cudaError_t run_f2_double_concept_hook(
        const Flux2DoubleBlockW& blk, int32_t n_txt, int32_t n_img,
        bool tap, bool det_run, bool det_adv, cudaStream_t st)
    {
        if (!tap && !det_run) return cudaSuccess;
        constexpr float kQkEps = 1.1920929e-7f;
        constexpr float kTheta = 2000.0f;
        const size_t hb = static_cast<size_t>(H) * 2u;
        const void* attn_img = static_cast<const uint8_t*>(d_attn) + static_cast<size_t>(n_txt) * hb;
        if (concept_mode == FDIT_CONCEPT_MODE_PROMPT_SPANS) {
            if (!tap) return cudaSuccess;
            return run_concept_pool_and_accum(attn_img, d_attn, n_img, n_txt, st);
        }
        Nv1PassSuppress sup{this};
        const int32_t nc = concept_detached_len;
        const uint8_t* tm = static_cast<const uint8_t*>(d_mod_et);
        const void* qkv_img = static_cast<const uint8_t*>(d_qkv) + static_cast<size_t>(n_txt) * (3u * hb);
        cudaError_t e = run_adaln_linear_bf16(d_concept_states, tm + hb, tm, d_out, blk.txt_qkv, nullptr, d_concept_qkv, nc, st);
        if (e != cudaSuccess) return e;
        const float* d_lut = dype_enabled ? d_rope_lut48 : nullptr;
        e = fdit_detail::qknorm_rope_4d_qkv_lut_bf16(
            d_concept_qkv, blk.txt_q_norm, blk.txt_k_norm, d_concept_pos, d_lut,
            nc, num_heads, kQkEps, kTheta, st);
        if (e != cudaSuccess) return e;
        e = fdit_detail::concept_cross_attn_bf16(
            d_concept_qkv, qkv_img, d_concept_tok_spans, d_concept_attn, nc, n_img, num_heads, st);
        if (e != cudaSuccess) return e;
        if (tap) {
            e = run_concept_pool_and_accum(attn_img, d_concept_attn, n_img, nc, st);
            if (e != cudaSuccess) return e;
        }
        if (det_adv) {
            e = run_quant_linear_bf16(d_concept_attn, blk.txt_proj, nullptr, d_out, nc, st);
            if (e != cudaSuccess) return e;
            e = fdit_gated_residual_add_bf16(d_concept_states, d_out, tm + 2u * hb, nc, H, st);
            if (e != cudaSuccess) return e;
            e = run_adaln_linear_bf16(d_concept_states, tm + 4u * hb, tm + 3u * hb, d_out, blk.txt_mlp0, nullptr, d_mlp, nc, st);
            if (e != cudaSuccess) return e;
            e = run_swiglu_linear_bf16(d_mlp, blk.txt_mlp2, nullptr, d_out, nc, st);
            if (e != cudaSuccess) return e;
            e = fdit_gated_residual_add_bf16(d_concept_states, d_out, tm + 5u * hb, nc, H, st);
            if (e != cudaSuccess) return e;
        }
        return cudaSuccess;
    }

    /* Invoked right after a FLUX.2 single_block finishes ([txt, img] layout; d_out/d_mlp/d_xq dead when !defer_res). */
    cudaError_t run_f2_single_concept_hook(
        const Flux2SingleBlockW& blk, int32_t n_txt, int32_t n_img,
        bool tap, bool det_run, bool det_adv, cudaStream_t st)
    {
        if (!tap && !det_run) return cudaSuccess;
        constexpr float kQkEps = 1.1920929e-7f;
        constexpr float kTheta = 2000.0f;
        const size_t hb = static_cast<size_t>(H) * 2u;
        const void* attn_img = static_cast<const uint8_t*>(d_attn) + static_cast<size_t>(n_txt) * hb;
        if (concept_mode == FDIT_CONCEPT_MODE_PROMPT_SPANS) {
            if (!tap) return cudaSuccess;
            return run_concept_pool_and_accum(attn_img, d_attn, n_img, n_txt, st);
        }
        Nv1PassSuppress sup{this};
        const int32_t nc = concept_detached_len;
        const uint8_t* sm = static_cast<const uint8_t*>(d_mod_si);
        const void* qkv_img = static_cast<const uint8_t*>(d_qkv) + static_cast<size_t>(n_txt) * (3u * hb);
        cudaError_t e = fdit_adaln_bf16(d_concept_states, sm + hb, sm, d_out, nc, H, 1e-6f, st);
        if (e != cudaSuccess) return e;
        e = run_quant_linear_bf16(d_out, blk.lin1_qkv, nullptr, d_concept_qkv, nc, st);
        if (e != cudaSuccess) return e;
        if (det_adv) {
            e = run_quant_linear_bf16(d_out, blk.lin1_mlp, nullptr, d_mlp, nc, st);
            if (e != cudaSuccess) return e;
        }
        const float* d_lut = dype_enabled ? d_rope_lut48 : nullptr;
        e = fdit_detail::qknorm_rope_4d_qkv_lut_bf16(
            d_concept_qkv, blk.q_norm, blk.k_norm, d_concept_pos, d_lut,
            nc, num_heads, kQkEps, kTheta, st);
        if (e != cudaSuccess) return e;
        e = fdit_detail::concept_cross_attn_bf16(
            d_concept_qkv, qkv_img, d_concept_tok_spans, d_concept_attn, nc, n_img, num_heads, st);
        if (e != cudaSuccess) return e;
        if (tap) {
            e = run_concept_pool_and_accum(attn_img, d_concept_attn, n_img, nc, st);
            if (e != cudaSuccess) return e;
        }
        if (det_adv) {
            if (blk.lin2.kind == QuantKind::kNvfp4) {
                e = fdit_concat_swiglu_nvfp4_quant_bf16(
                    d_concept_attn, d_mlp, blk.lin2.smooth_inv, d_xq, d_nv_bs, d_nv_ts, nc, H, mlp_h, st);
                if (e != cudaSuccess) return e;
                e = run_nvfp4_gemm(blk.lin2, nullptr, d_out, nc, st, d_nv_ts);
            } else {
                e = fdit_concat_swiglu_convrot_quant_i8_bf16(
                    d_concept_attn, d_mlp, d_xq, d_xsc, nc, H, mlp_h, st);
                if (e != cudaSuccess) return e;
                e = run_i8_linear(d_xq, d_xsc, blk.lin2, nullptr, d_out, nc, st);
            }
            if (e != cudaSuccess) return e;
            e = fdit_gated_residual_add_bf16(d_concept_states, d_out, sm + 2u * hb, nc, H, st);
            if (e != cudaSuccess) return e;
        }
        return cudaSuccess;
    }

    cudaError_t update_dype_lut_async(int32_t lat_h, int32_t lat_w, float t_cur, float theta, cudaStream_t st) {
        if (!dype_enabled) return cudaSuccess;
        if (!d_rope_lut48) {
            cudaError_t e = cudaMalloc(&d_rope_lut48, 48u * sizeof(float));
            if (e != cudaSuccess) return e;
        }
        if (!h_rope_lut48_pin) {
            cudaError_t e = cudaMallocHost(&h_rope_lut48_pin, 48u * sizeof(float));
            if (e != cudaSuccess) return e;
        }
        const double lt_d = log(static_cast<double>(theta));
        const double sy = (lat_h > dype_base_h) ? (static_cast<double>(lat_h) / static_cast<double>(dype_base_h)) : 1.0;
        const double sx = (lat_w > dype_base_w) ? (static_cast<double>(lat_w) / static_cast<double>(dype_base_w)) : 1.0;
        /* Seat 2 R2 rule + [FM-36] unshifted progress inversion:
         * On FLUX.2 shifted schedules (seq > 4096), high-res shift stretches final-step sigma well above
         * dype_reset_t=0.35 (e.g. 4-step 1920x1088 has s=3 sigma=0.6768 -> never reset!).
         * Invert flux2_shift mu = 0.00016927*seq + 0.45666666 to recover unshifted u = 1 - s/N in [0,1]. */
        double t_eff = static_cast<double>(t_cur);
        const double seq_d = static_cast<double>(lat_h) * static_cast<double>(lat_w);
        if (arch == FDIT_ARCH_FLUX2 && t_eff > 0.0 && t_eff < 1.0 && seq_d > 4096.0) {
            const double mu = 0.00016927 * seq_d + 0.45666666;
            const double emu = exp(mu);
            t_eff = t_eff / (t_eff + emu * (1.0 - t_eff));
        } else if (arch == FDIT_ARCH_FLUX3 && flow_map != 0 && t_eff > 0.0 && t_eff < 1.0) {
            /* Invert ComfyUI Flux3 constant shift (mu = ln(6.93) = 1.93586 -> emu = 6.93)
             * so late fine-detail steps drop below dype_reset_t and reset mt -> 0.0 cleanly. */
            constexpr double kFlux3Emu = 6.93;
            t_eff = t_eff / (t_eff + kFlux3Emu * (1.0 - t_eff));
        }
        double mt = 0.0;
        if (t_eff > static_cast<double>(dype_reset_t) && (sy > 1.0 || sx > 1.0)) {
            double denom = 1.0 - static_cast<double>(dype_reset_t);
            if (denom < 1.0e-4) denom = 1.0e-4;
            double u = (t_eff - static_cast<double>(dype_reset_t)) / denom;
            if (u < 0.0) u = 0.0;
            if (u > 1.0) u = 1.0;
            mt = static_cast<double>(dype_strength) * pow(u, static_cast<double>(dype_exponent));
            if (mt > 1.0) mt = 1.0;
            if (mt < 0.0) mt = 0.0;
        }
        /* YaRN smooth spectral ramp tuned for 2D latent grids (n_rot = base_res * omega / (2*pi)):
         * alpha_low=0.25 (wavelength 4*base -> full 1/s interpolation),
         * beta_high=8.0  (wavelength base/8 -> native crisp high-freq edges/pores). */
        constexpr double kTwoPi = 6.28318530717958647692;
        constexpr double kAlphaLow = 0.25;
        constexpr double kBetaHigh = 8.0;
        const double pos_scale = (arch == FDIT_ARCH_FLUX3) ? 0.5 : 1.0;
        auto yarn_axis = [&](double om, double s_ax, int32_t base_r) -> float {
            if (mt <= 0.0 || s_ax <= 1.0) return static_cast<float>(om);
            double n_rot = (static_cast<double>(base_r) * pos_scale) * om / kTwoPi;
            double ramp = (n_rot - kAlphaLow) / (kBetaHigh - kAlphaLow);
            if (ramp < 0.0) ramp = 0.0;
            if (ramp > 1.0) ramp = 1.0;
            double om_yarn = om * (ramp + (1.0 - ramp) / s_ax);
            const double ratio = om_yarn / om;
            return static_cast<float>((ratio > 0.0) ? (om * pow(ratio, mt)) : (om * (1.0 - mt) + om_yarn * mt));
        };
        for (int j = 0; j < 16; ++j) {
            double om = exp(-lt_d * (static_cast<double>(j) / 16.0));
            h_rope_lut48_pin[j]      = static_cast<float>(om);
            h_rope_lut48_pin[16 + j] = yarn_axis(om, sy, dype_base_h);
            h_rope_lut48_pin[32 + j] = yarn_axis(om, sx, dype_base_w);
        }
        return cudaMemcpyAsync(d_rope_lut48, h_rope_lut48_pin, 48u * sizeof(float),
                               cudaMemcpyHostToDevice, st);
    }

    /* Phase S1-b: NAG (Normalized Attention Guidance) — lazy-allocated ONLY when enabled (0 B off!). */
    static constexpr int32_t kNagMaxTok = 512;
    bool     nag_enabled = false;
    int32_t  nag_n_neg = 0;
    int32_t  nag_pos_active = 0; /* <=0 -> min(n_txt, 128) */
    float    nag_scale = 1.0f;
    float    nag_tau = 2.5f;
    float    nag_alpha = 0.20f;
    uint64_t nag_gen = 0;
    void*    d_nag_txt_cache = nullptr;  /* BF16 [kNagMaxTok, H] */
    void*    d_nag_txt_states = nullptr; /* BF16 [kNagMaxTok, H] */
    void*    d_nag_qkv = nullptr;        /* BF16 [kNagMaxTok, 3*H] */
    void*    d_nag_attn = nullptr;       /* BF16 [kNagMaxTok, H] */
    float*   d_nag_pos = nullptr;        /* F32  [kNagMaxTok, 4] */

    void clear_nag() {
        invalidate_graph();
        if (d_nag_txt_cache)  { cudaFree(d_nag_txt_cache);  d_nag_txt_cache = nullptr; }
        if (d_nag_txt_states) { cudaFree(d_nag_txt_states); d_nag_txt_states = nullptr; }
        if (d_nag_qkv)        { cudaFree(d_nag_qkv);        d_nag_qkv = nullptr; }
        if (d_nag_attn)       { cudaFree(d_nag_attn);       d_nag_attn = nullptr; }
        if (d_nag_pos)        { cudaFree(d_nag_pos);        d_nag_pos = nullptr; }
        nag_enabled = false;
        nag_n_neg = 0;
        nag_pos_active = 0;
        nag_scale = 1.0f;
        ++nag_gen;
        fbc_valid = false;
        fbc_consec = 0;
    }

    bool alloc_ref_kv_storage(int32_t tot_blks, size_t blk_bytes, bool& out_offload) {
        const size_t total_kv_bytes = blk_bytes * static_cast<size_t>(tot_blks);
        int offload_mode = -1;
        if (const char* ov = std::getenv("FDIT_KV_HOST_OFFLOAD")) {
            if (ov[0] == '1' && ov[1] == '\0') offload_mode = 1;
            else if (ov[0] == '0' && ov[1] == '\0') offload_mode = 0;
        }
        bool use_offload = false;
        if (offload_mode == 1) {
            use_offload = true;
        } else if (offload_mode == -1) {
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                const size_t headroom = 1536ULL << 20;
                use_offload = (free_b < headroom || free_b - headroom < total_kv_bytes);
            }
        }
        auto alloc_res = [&]() -> bool {
            d_ref_kv.assign(static_cast<size_t>(tot_blks), nullptr);
            for (int32_t b = 0; b < tot_blks; ++b) {
                if (cudaMalloc(&d_ref_kv[static_cast<size_t>(b)], blk_bytes) != cudaSuccess) {
                    (void)cudaGetLastError();
                    for (void* p : d_ref_kv) { if (p) cudaFree(p); }
                    d_ref_kv.clear();
                    return false;
                }
            }
            return true;
        };
        auto alloc_off = [&]() -> bool {
            if (cudaStreamCreateWithFlags(&kv_h2d_stream, cudaStreamNonBlocking) != cudaSuccess) return false;
            for (int s = 0; s < 2; ++s) {
                if (cudaEventCreateWithFlags(&kv_ready_ev[s], cudaEventDisableTiming) != cudaSuccess ||
                    cudaEventCreateWithFlags(&kv_done_ev[s], cudaEventDisableTiming) != cudaSuccess ||
                    cudaMalloc(&d_ref_kv_stage[s], blk_bytes) != cudaSuccess) {
                    (void)cudaGetLastError();
                    return false;
                }
            }
            h_ref_kv_pinned.assign(static_cast<size_t>(tot_blks), nullptr);
            for (int32_t b = 0; b < tot_blks; ++b) {
                if (cudaMallocHost(&h_ref_kv_pinned[static_cast<size_t>(b)], blk_bytes) != cudaSuccess) {
                    (void)cudaGetLastError();
                    return false;
                }
            }
            return true;
        };
        if (!use_offload) {
            if (!alloc_res()) {
                if (offload_mode == 0) return false;
                use_offload = true;
            }
        }
        if (use_offload && !alloc_off()) return false;
        out_offload = use_offload;
        return true;
    }

    void clear_ref_kv() {
        invalidate_graph();
        if (kv_h2d_stream) {
            (void)cudaStreamSynchronize(kv_h2d_stream);
        }
        for (void* p : d_ref_kv) { if (p) cudaFree(p); }
        d_ref_kv.clear();
        for (void* p : h_ref_kv_pinned) { if (p) cudaFreeHost(p); }
        h_ref_kv_pinned.clear();
        for (int s = 0; s < 2; ++s) {
            if (d_ref_kv_stage[s]) { cudaFree(d_ref_kv_stage[s]); d_ref_kv_stage[s] = nullptr; }
            if (kv_ready_ev[s]) { (void)cudaEventDestroy(kv_ready_ev[s]); kv_ready_ev[s] = nullptr; }
            if (kv_done_ev[s])  { (void)cudaEventDestroy(kv_done_ev[s]);  kv_done_ev[s] = nullptr; }
        }
        if (kv_h2d_stream) { (void)cudaStreamDestroy(kv_h2d_stream); kv_h2d_stream = nullptr; }
        ref_n_tok = 0;
        ref_num_blocks = 0;
        ref_blk_bytes = 0;
        ref_kv_offloaded = false;
        ref0_h = 0; ref0_w = 0; ref0_tok = 0;   /* FM-36: ref[0] dims cleared with the KV bank */
        /* Phase F2-bidir: bidirectional ref bank teardown (~FditFlux3Engine calls clear_ref_kv -> 0 B VRAM leak). */
        if (d_f2_ref_raw) { (void)cudaFree(d_f2_ref_raw); d_f2_ref_raw = nullptr; }
        h_f2_ref_pos.clear();
        f2_bidir_ref_n_tok = 0;
        cached_pos_r = -1;
        ++ref_kv_gen;
        fbc_valid = false;
        fbc_consec = 0;
    }

    cudaError_t kv_prefetch_h2d(int32_t blk_idx) {
        if (!ref_kv_offloaded || ref_n_tok <= 0 || blk_idx < 0 || blk_idx >= ref_num_blocks) return cudaSuccess;
        const int s = blk_idx & 1;
        cudaError_t e = cudaStreamWaitEvent(kv_h2d_stream, kv_done_ev[s], 0);
        if (e != cudaSuccess) return e;
        e = cudaMemcpyAsync(d_ref_kv_stage[s], h_ref_kv_pinned[static_cast<size_t>(blk_idx)],
                            ref_blk_bytes, cudaMemcpyHostToDevice, kv_h2d_stream);
        if (e != cudaSuccess) return e;
        return cudaEventRecord(kv_ready_ev[s], kv_h2d_stream);
    }

    cudaError_t kv_acquire_dev(int32_t blk_idx, cudaStream_t st, const void** out_ptr) {
        *out_ptr = nullptr;
        if (ref_n_tok <= 0 || blk_idx < 0 || blk_idx >= ref_num_blocks) return cudaSuccess;
        if (!ref_kv_offloaded) {
            *out_ptr = d_ref_kv[static_cast<size_t>(blk_idx)];
            return cudaSuccess;
        }
        const int s = blk_idx & 1;
        cudaError_t e = cudaStreamWaitEvent(st, kv_ready_ev[s], 0);
        if (e != cudaSuccess) return e;
        *out_ptr = d_ref_kv_stage[s];
        return cudaSuccess;
    }

    cudaError_t kv_release_dev(int32_t blk_idx, cudaStream_t st) {
        if (!ref_kv_offloaded || ref_n_tok <= 0 || blk_idx < 0 || blk_idx >= ref_num_blocks) return cudaSuccess;
        return cudaEventRecord(kv_done_ev[blk_idx & 1], st);
    }

    bool ensure_sage_ws(int32_t max_kv_tok) {
        size_t need = fdit_sage_attn_workspace_bytes(max_kv_tok, num_heads, 1);
        if (need == 0) return false;
        if (d_sage_ws && sage_ws_bytes >= need) return true;
        invalidate_graph();
        size_t old_bytes = sage_ws_bytes;
        if (d_sage_ws) { cudaFree(d_sage_ws); d_sage_ws = nullptr; sage_ws_bytes = 0; }
        void* raw = nullptr;
        if (cudaMalloc(&raw, need) != cudaSuccess) {
            (void)cudaGetLastError();
            if (scratch_bytes >= old_bytes) scratch_bytes -= old_bytes;
            return false;
        }
        d_sage_ws = raw;
        sage_ws_bytes = need;
        if (scratch_bytes >= old_bytes) scratch_bytes -= old_bytes;
        scratch_bytes += need;
        return true;
    }

    double load_ms = 0.0;
    double last_forward_ms = 0.0;
    double last_txt_ms = 0.0;

    void free_scratch() {
        invalidate_graph();
        free_fbc();
        free_step_cache();
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_xq); cf(d_xsc); cf(d_qkv); cf(d_mlp); cf(d_ada_tmp); cf(d_attn); cf(d_out);
        cf(d_x_joint); cf(d_img_tok); cf(d_txt_states); cf(d_txt_in_cache); cf(d_patch_tmp);
        cf(d_pos_joint); cf(d_pos_txt); cf(d_i32_acc); cf(d_sage_ws);
        cf(d_nv_bs); cf(d_nv_ts); cf(d_nv_ab); cf(d_nv_layer_ts);
        nv_ts_valid = false;
        d_mlp_bytes = 0;
        cap_tok = cap_txt = cap_img = acc_max_rows = 0;
        sage_ws_bytes = 0;
        scratch_bytes = 0;
        txt_cache_valid = false;
        cached_pos_h = cached_pos_w = cached_pos_t = 0;
        cached_pos_r = 0;
        cached_pos_rgen = 0;
    }

    bool ensure_scratch(int32_t n_img, int32_t n_txt, int32_t extra_tok = 0) {
        int64_t n_tot64 = static_cast<int64_t>(n_img) + static_cast<int64_t>(extra_tok) + static_cast<int64_t>(n_txt);
        if (n_tot64 <= 0 || n_tot64 > 1048576) return false;
        int32_t n_tot = static_cast<int32_t>(n_tot64);
        if (n_tot <= cap_tok && n_img <= cap_img && n_txt <= cap_txt) return true;
        free_scratch();
        /* Fused IMMA INT8 GEMM needs 0 INT32 scratch for M>=256 (saves 288-558 MiB VRAM!!);
         * keep tiny 256-row fallback buffer (~18 MiB) strictly for small txt blocks (M<256). */
        int32_t acc_rows = (n_tot < 256) ? n_tot : 256;
        size_t tot = 0;
        auto alloc = [&](auto** p, size_t bytes) -> bool {
            void* raw = nullptr;
            if (cudaMalloc(&raw, bytes) != cudaSuccess) return false;
            *p = reinterpret_cast<decltype(*p)>(raw);
            tot += bytes;
            return true;
        };
        const size_t s_tot = static_cast<size_t>(n_tot);
        const size_t s_img = static_cast<size_t>(n_img);
        const size_t s_txt = static_cast<size_t>(n_txt);
        /* Stage B Wave 2B-1: token-chunked SwiGLU MLP scratch — d_mlp holds only min(n_tot, kMlpChunkRows)
         * rows (-73% VRAM at 2048^2, -93% at 4096^2). At 1024^2 (n_tot = 4608) this is the FULL row count
         * -> single chunk, 0 B extra scratch, 100% bit-exact! */
        const int32_t mlp_cap_rows = (n_tot < kMlpChunkRows) ? n_tot : kMlpChunkRows;
        const size_t s_mlp = static_cast<size_t>(mlp_cap_rows);
        const size_t xq_cols = (arch == FDIT_ARCH_FLUX2)
            ? (static_cast<size_t>(H) + static_cast<size_t>(mlp_h))
            : static_cast<size_t>(mlp_h);
        const bool pure_nvfp4_or_bf16 = (nvfp4_count > 0 && i8_count == 0 && w4a8_count == 0 && w6a8_count == 0);
        const size_t xq_rows = (nvfp4_count > 0) ? (((s_tot + 15u) / 16u) * 16u) : s_tot;
        const size_t mlp_rows_pad16 = ((s_mlp + 15u) / 16u) * 16u;
        /* Pure NVFP4 (+ mixed BF16) stores 4-bit packed activations (K/2 B) and chunks MLP/lin2 at kMlpChunkRows,
         * saving ~540 MiB VRAM at 2K bidir on FLUX.2 [dev] 32B (zero runtime overhead, bit-exact!). */
        const size_t xq_bytes = pure_nvfp4_or_bf16
            ? std::max(xq_rows * (static_cast<size_t>(H) / 2u), mlp_rows_pad16 * (xq_cols / 2u))
            : (xq_rows * xq_cols);
        const bool need_i32_acc = !pure_nvfp4_or_bf16;
        bool ok =
            alloc(&d_xq,        xq_bytes) &&
            alloc(&d_xsc,       s_tot * sizeof(float)) &&
            alloc(&d_qkv,       s_tot * static_cast<size_t>(3 * H) * 2) &&
            alloc(&d_mlp,       s_mlp * static_cast<size_t>(2 * mlp_h) * 2) &&
            alloc(&d_attn,      s_tot * static_cast<size_t>(H) * 2) &&
            alloc(&d_out,       s_tot * static_cast<size_t>(H) * 2) &&
            alloc(&d_x_joint,   s_tot * static_cast<size_t>(H) * 2) &&
            alloc(&d_img_tok,   s_img * static_cast<size_t>(H) * 2) &&
            alloc(&d_txt_states,s_txt * static_cast<size_t>(H) * 2) &&
            ((arch != FDIT_ARCH_FLUX2 && !flow_map) || alloc(&d_txt_in_cache, s_txt * static_cast<size_t>(H) * 2)) &&
            alloc(&d_patch_tmp, s_img * static_cast<size_t>(in_ch) * 2) &&
            alloc(&d_pos_joint, s_tot * 4 * sizeof(float)) &&
            alloc(&d_pos_txt,   s_txt * 4 * sizeof(float)) &&
            (!need_i32_acc || alloc(&d_i32_acc, static_cast<size_t>(acc_rows) * static_cast<size_t>(2 * mlp_h) * sizeof(int32_t)));
        /* Chunked-MLP AdaLN helper buffer — allocated ONLY when n_tot > kMlpChunkRows (0 B extra VRAM
         * at 1024^2 where the single-chunk path never touches it!). */
        if (ok && n_tot > kMlpChunkRows) {
            ok = alloc(&d_ada_tmp, static_cast<size_t>(kMlpChunkRows) * static_cast<size_t>(H) * 2);
        }
        /* Skip allocating SageAttention workspace (~600 MiB at 2K bidir 48H) when running lossless BF16-FA2;
         * if caller later switches attn_mode to Sage, fdit_flux3_forward/prefill allocates it via ensure_sage_ws(). */
        if (ok && attn_mode != FDIT_ATTN_BF16_FA2) {
            size_t need_sage = fdit_sage_attn_workspace_bytes(n_tot, num_heads, 1);
            if (need_sage > 0) {
                ok = alloc(&d_sage_ws, need_sage);
                if (ok) sage_ws_bytes = need_sage;
            }
        }
        if (ok && nvfp4_count > 0) {
            size_t bs_bytes = pure_nvfp4_or_bf16
                ? std::max(fdit_nvfp4_bscale_bytes(n_tot, H),
                           fdit_nvfp4_bscale_bytes(mlp_cap_rows, static_cast<int32_t>(xq_cols)))
                : fdit_nvfp4_bscale_bytes(n_tot, static_cast<int32_t>(xq_cols));
            ok = (bs_bytes > 0) &&
                 alloc(&d_nv_bs, bs_bytes) &&
                 alloc(&d_nv_ts, sizeof(float)) &&
                 alloc(&d_nv_ab, 2u * sizeof(float)) &&
                 alloc(&d_nv_layer_ts, static_cast<size_t>(nvfp4_count) * sizeof(float));
        }
        if (!ok) { free_scratch(); return false; }
        cap_tok = n_tot; cap_img = n_img; cap_txt = n_txt; acc_max_rows = acc_rows;
        d_mlp_bytes = s_mlp * static_cast<size_t>(2 * mlp_h) * 2;
        scratch_bytes = tot + lt_ws_bytes + (d_w_unpack ? max_packed_unpack_bytes : 0u);
        return true;
    }

    /* Hybrid smart INT8 / W4A8 / W6A8 GEMM dispatch:
     *   - For small M <= 128 (grid_m == 1: txt_mode_blocks, FLUX.2 txt stream) OR when d_w_unpack
     *     is omitted (FDIT_LOW_VRAM=1 or tight-VRAM OOM fallback, saving 54-96 MiB!): run fused
     *     in-register fdit_w{4,6}a8_gemm_bf16 (1.5-1.7x faster at M<=128, zero DRAM unpack pass!).
     *   - For large M > 128 with d_w_unpack present: unpack ONCE per layer (~0.25 ms) then run
     *     3-stage fdit_int8_gemm_bf16 so grid_m CTAs share unpacked INT8 in L2 (~2x faster!). */
    cudaError_t run_nvfp4_gemm(
        const I8Linear& lin, const void* residual_bf16, void* out_bf16, int32_t M, cudaStream_t stream,
        const float* ts_ptr_override = nullptr)
    {
        const float* ts_p = ts_ptr_override ? ts_ptr_override : d_nv_ts;
        return fdit_nvfp4_gemm_bf16(
            lt, d_xq, lin.w, d_nv_bs, lin.s_rel, ts_p, lin.tscale, d_nv_ab,
            residual_bf16, out_bf16, lt_ws, lt_ws_bytes, M, lin.out_f, lin.in_f, stream);
    }

    cudaError_t quant_nvfp4_slot(
        const void* x_bf16, const void* smooth_inv, int32_t nv_slot, int32_t M, int32_t K,
        cudaStream_t stream, const float*& out_ts_ptr)
    {
        if (nv_1pass_active && d_nv_layer_ts && nv_slot >= 0 && nv_slot < nvfp4_count) {
            out_ts_ptr = d_nv_layer_ts + nv_slot;
            return fdit_nvfp4_quant_1pass_bf16(x_bf16, smooth_inv, d_xq, d_nv_bs, out_ts_ptr, M, K, stream);
        }
        out_ts_ptr = d_nv_ts;
        cudaError_t e = fdit_nvfp4_quant_bf16(x_bf16, smooth_inv, d_xq, d_nv_bs, d_nv_ts, M, K, stream);
        if (e == cudaSuccess && nv_1pass_record && d_nv_layer_ts && nv_slot >= 0 && nv_slot < nvfp4_count) {
            e = fdit_nvfp4_scale_copy_dev(d_nv_ts, d_nv_layer_ts + nv_slot, 1.25f, stream);
        }
        return e;
    }

    /* Quantize raw BF16 [M, K] (ConvRot INT8 or SmoothQuant NVFP4) + execute linear. */
    cudaError_t run_quant_linear_bf16(
        const void* x_bf16, const I8Linear& lin, const void* residual_bf16, void* out_bf16,
        int32_t M, cudaStream_t stream)
    {
        cudaError_t e;
        if (lin.kind == QuantKind::kBf16) {
            e = fdit_bf16_gemm_bf16(lt, x_bf16, lin.w, out_bf16, lt_ws, lt_ws_bytes, M, lin.out_f, lin.in_f, stream);
            if (e != cudaSuccess || !residual_bf16) return e;
            int64_t n64 = static_cast<int64_t>(M) * static_cast<int64_t>(lin.out_f);
            if (n64 > INT32_MAX) return cudaErrorInvalidValue;
            return fdit_add_bf16(out_bf16, residual_bf16, out_bf16, static_cast<int32_t>(n64), stream);
        }
        if (lin.kind == QuantKind::kNvfp4) {
            const float* ts_p = d_nv_ts;
            e = quant_nvfp4_slot(x_bf16, lin.smooth_inv, lin.nv_slot, M, lin.in_f, stream, ts_p);
            if (e != cudaSuccess) return e;
            return run_nvfp4_gemm(lin, residual_bf16, out_bf16, M, stream, ts_p);
        }
        e = fdit_convrot_quant_i8_bf16(x_bf16, d_xq, d_xsc, M, lin.in_f, stream);
        if (e != cudaSuccess) return e;
        return run_i8_linear(d_xq, d_xsc, lin, residual_bf16, out_bf16, M, stream);
    }

    /* AdaLN -> quantize (ConvRot INT8, SmoothQuant NVFP4, or lossless mixed-BF16) + execute linear. */
    cudaError_t run_adaln_linear_bf16(
        const void* x_bf16, const void* scale_bf16, const void* shift_bf16,
        void* tmp_bf16, const I8Linear& lin, const void* residual_bf16, void* out_bf16,
        int32_t M, cudaStream_t stream)
    {
        cudaError_t e;
        if (lin.kind == QuantKind::kBf16) {
            e = fdit_adaln_bf16(x_bf16, scale_bf16, shift_bf16, tmp_bf16, M, lin.in_f, 1e-6f, stream);
            if (e != cudaSuccess) return e;
            return run_quant_linear_bf16(tmp_bf16, lin, residual_bf16, out_bf16, M, stream);
        }
        if (lin.kind == QuantKind::kNvfp4) {
            if (nv_1pass_active && d_nv_layer_ts && lin.nv_slot >= 0 && lin.nv_slot < nvfp4_count) {
                const float* ts_p = d_nv_layer_ts + lin.nv_slot;
                e = fdit_adaln_nvfp4_quant_1pass_bf16(
                    x_bf16, scale_bf16, shift_bf16, nullptr, nullptr, M, lin.smooth_inv,
                    d_xq, d_nv_bs, ts_p, M, lin.in_f, 1e-6f, stream);
                if (e != cudaSuccess) return e;
                return run_nvfp4_gemm(lin, residual_bf16, out_bf16, M, stream, ts_p);
            }
            e = fdit_adaln_bf16(x_bf16, scale_bf16, shift_bf16, tmp_bf16, M, lin.in_f, 1e-6f, stream);
            if (e != cudaSuccess) return e;
            return run_quant_linear_bf16(tmp_bf16, lin, residual_bf16, out_bf16, M, stream);
        }
        e = fdit_adaln_convrot_quant_i8_bf16(x_bf16, scale_bf16, shift_bf16, d_xq, d_xsc, M, lin.in_f, 1e-6f, stream);
        if (e != cudaSuccess) return e;
        return run_i8_linear(d_xq, d_xsc, lin, residual_bf16, out_bf16, M, stream);
    }

    /* SwiGLU -> quantize (ConvRot INT8 or SmoothQuant NVFP4) + execute linear. */
    cudaError_t run_swiglu_linear_bf16(
        const void* gu_bf16, const I8Linear& lin, const void* residual_bf16, void* out_bf16,
        int32_t M, cudaStream_t stream)
    {
        cudaError_t e;
        if (lin.kind == QuantKind::kNvfp4) {
            const float* ts_p = d_nv_ts;
            if (nv_1pass_active && d_nv_layer_ts && lin.nv_slot >= 0 && lin.nv_slot < nvfp4_count) {
                ts_p = d_nv_layer_ts + lin.nv_slot;
                e = fdit_swiglu_nvfp4_quant_1pass_bf16(gu_bf16, lin.smooth_inv, d_xq, d_nv_bs, ts_p, M, lin.in_f, stream);
            } else if (nv_1pass_record && !no_spec_swiglu()) {
                /* K-22a: 1-pass speculative ts0 record (reads gu once; saves ~10.8 ms on FLUX.3 S0). */
                float* layer_ts_ptr = (d_nv_layer_ts && lin.nv_slot >= 0 && lin.nv_slot < nvfp4_count)
                    ? (d_nv_layer_ts + lin.nv_slot) : nullptr;
                e = fdit_detail::swiglu_nvfp4_quant_spec_bf16(
                    gu_bf16, lin.smooth_inv, d_xq, d_nv_bs, d_nv_ts, layer_ts_ptr,
                    spec_swiglu_ts0(), M, lin.in_f, stream);
            } else {
                e = fdit_swiglu_nvfp4_quant_bf16(gu_bf16, lin.smooth_inv, d_xq, d_nv_bs, d_nv_ts, M, lin.in_f, stream);
                if (e == cudaSuccess && nv_1pass_record && d_nv_layer_ts && lin.nv_slot >= 0 && lin.nv_slot < nvfp4_count) {
                    e = fdit_nvfp4_scale_copy_dev(d_nv_ts, d_nv_layer_ts + lin.nv_slot, 1.25f, stream);
                }
            }
            if (e != cudaSuccess) return e;
            return run_nvfp4_gemm(lin, residual_bf16, out_bf16, M, stream, ts_p);
        }
        e = fdit_swiglu_convrot_quant_i8_bf16(gu_bf16, d_xq, d_xsc, M, lin.in_f, stream);
        if (e != cudaSuccess) return e;
        return run_i8_linear(d_xq, d_xsc, lin, residual_bf16, out_bf16, M, stream);
    }

    cudaError_t run_i8_linear(
        const int8_t* qx, const float* sx, const I8Linear& lin,
        const void* residual_bf16, void* out_bf16, int32_t M, cudaStream_t stream)
    {
        const bool aligned_fused = ((lin.out_f & 127) == 0) && ((lin.in_f & 63) == 0) &&
            ((reinterpret_cast<uintptr_t>(qx) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(lin.w) & 7u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(lin.scale) & 7u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(out_bf16) & 15u) == 0u) &&
            (residual_bf16 == nullptr || ((reinterpret_cast<uintptr_t>(residual_bf16) & 15u) == 0u));
        const bool prefer_fused_w4 = (M <= 256) || (d_w_unpack == nullptr);
        const bool prefer_fused_w6 = (M <= 128) || (d_w_unpack == nullptr);
        if (aligned_fused) {
            if (lin.kind == QuantKind::kW4A8 && prefer_fused_w4) {
                return fdit_w4a8_gemm_bf16(
                    qx, lin.w, lin.s_rel, lin.codebook, sx, lin.scale, residual_bf16, out_bf16,
                    M, lin.out_f, lin.in_f, stream);
            }
            if (lin.kind == QuantKind::kW6A8 && prefer_fused_w6) {
                return fdit_w6a8_gemm_bf16(
                    qx, lin.w, lin.s_rel, sx, lin.scale, residual_bf16, out_bf16,
                    M, lin.out_f, lin.in_f, stream);
            }
        }
        const int8_t* w_eff = lin.w;
        if (lin.kind == QuantKind::kW4A8) {
            if (!d_w_unpack) return cudaErrorInvalidValue;
            cudaError_t eu = fdit_unpack_w4a8_to_i8(lin.w, lin.s_rel, lin.codebook, d_w_unpack, lin.out_f, lin.in_f, stream);
            if (eu != cudaSuccess) return eu;
            w_eff = d_w_unpack;
        } else if (lin.kind == QuantKind::kW6A8) {
            if (!d_w_unpack) return cudaErrorInvalidValue;
            cudaError_t eu = fdit_unpack_w6a8_to_i8(lin.w, lin.s_rel, d_w_unpack, lin.out_f, lin.in_f, stream);
            if (eu != cudaSuccess) return eu;
            w_eff = d_w_unpack;
        }
        /* Large aligned GEMMs run single-shot via fused-epilogue IMMA kernel (zero INT32 scratch!). */
        if (M >= 256 && (lin.out_f & 127) == 0 && (lin.in_f & 63) == 0) {
            return fdit_int8_gemm_bf16(
                lt, qx, w_eff, sx, lin.scale, residual_bf16, out_bf16,
                nullptr, lt_ws, lt_ws_bytes, M, lin.out_f, lin.in_f, stream);
        }
        int32_t row0 = 0;
        while (row0 < M) {
            int32_t chunk = M - row0;
            if (chunk > acc_max_rows) chunk = acc_max_rows;
            const int8_t* qx_p = qx + static_cast<int64_t>(row0) * lin.in_f;
            const float*  sx_p = sx + row0;
            const uint8_t* res_p = residual_bf16
                ? (static_cast<const uint8_t*>(residual_bf16) + static_cast<int64_t>(row0) * lin.out_f * 2)
                : nullptr;
            uint8_t* out_p = static_cast<uint8_t*>(out_bf16) + static_cast<int64_t>(row0) * lin.out_f * 2;
            cudaError_t e = fdit_int8_gemm_bf16(
                lt, qx_p, w_eff, sx_p, lin.scale, res_p, out_p,
                d_i32_acc, lt_ws, lt_ws_bytes, chunk, lin.out_f, lin.in_f, stream);
            if (e != cudaSuccess) return e;
            row0 += chunk;
        }
        return cudaSuccess;
    }

    /* K-16a: FDIT_NO_FUSE_ROPE_KMEAN=1 (exact "1") disables the fused rope+k_mean path.
     * getenv read once via function-local static (NOT per block). */
    static inline bool no_fuse_rope_kmean() {
        static const bool v = [] {
            const char* e = std::getenv("FDIT_NO_FUSE_ROPE_KMEAN");
            return e != nullptr && e[0] == '1' && e[1] == '\0';
        }();
        return v;
    }

    bool can_fuse_rope_kmean() const {
        /* FM-36 E1-v2c P0: qknorm_rope_4d_qkv_sage_stats_q_kernel quantizes post-RoPE BF16 Q to
         * INT8 IN-PLACE in d_qkv; an eraser-tapped block must keep Q in BF16 so that
         * flash_attn_eraser_qkv_bf16 can overlay it safely. Untapped blocks stay 100% fused. */
        return !attn_cb && !eraser_attn_fire && attn_mode != FDIT_ATTN_BF16_FA2 && d_sage_ws != nullptr && !no_fuse_rope_kmean();
    }

    /* K-21c-1: FDIT_NO_FUSE_RES_ADALN=1 (exact "1") disables the fused gated-residual+AdaLN path.
     * Read per-forward so runtime A/B toggling in the same process works. */
    static inline bool no_fuse_res_adaln() {
        const char* e = std::getenv("FDIT_NO_FUSE_RES_ADALN");
        return e != nullptr && e[0] == '1' && e[1] == '\0';
    }

    /* K-22b: FDIT_NO_FUSE_ATTN_NVFP4=1 (exact "1") disables the fused attn+NVFP4 epilogue. */
    static inline bool no_fuse_attn_nvfp4() {
        const char* e = std::getenv("FDIT_NO_FUSE_ATTN_NVFP4");
        return e != nullptr && e[0] == '1' && e[1] == '\0';
    }

    /* K-22a: strict opt-out (exact "1") restoring the exact 2-pass Step-0 path. */
    static inline bool no_spec_swiglu() {
        const char* e = std::getenv("FDIT_NO_SPEC_SWIGLU");
        return e != nullptr && e[0] == '1' && e[1] == '\0';
    }
    /* K-22a: speculative power-of-2 ts0; default 0.5f (1/2) covers amax <= 1344.0f (E4M3 normal >= 0.0469f).
     * Empirically maximizes vs_bf16 accuracy on BOTH FLUX.3 (0.9217 vs 0.9158) & FLUX.2 9B (0.9762 vs 0.9691)
     * while capturing -6.5 ms (F3) & -14.9 ms (F2) on Step 0; any outlier layer auto-falls back exact. */
    static inline float spec_swiglu_ts0() {
        const char* e = std::getenv("FDIT_SPEC_SWIGLU_TS");
        if (e && e[0] != '\0') {
            char* end = nullptr;
            float v = std::strtof(e, &end);
            if (end != e && isfinite(v) && v > 0.0f) return v;
        }
        return 0.5f;
    }

    /* K-21c-1: block-level eligibility for fused gated_residual_add + AdaLN NVFP4 1-pass quant.
     * Must match the exact entry predicate in run_block / run_f2_single_block so a deferred
     * residual is NEVER dropped on Step 0 (nv_1pass_active == false) or invalid slot/dim! */
    bool f3_can_fuse_1pass_in(const Flux3BlockW& blk) const {
        return nv_1pass_active && d_nv_layer_ts != nullptr &&
               blk.qkv.kind == QuantKind::kNvfp4 && blk.mlp_in.kind == QuantKind::kNvfp4 &&
               blk.shared_in_nvfp4_smooth &&
               blk.qkv.nv_slot >= 0 && blk.qkv.nv_slot < nvfp4_count &&
               (H >> 4) <= 256 && (H & 63) == 0 && !no_fuse_res_adaln();
    }

    /* K-21c-4: BF16 fused gated_residual_add + AdaLN eligibility — matches the EXACT `else`
     * branch in run_block that takes consume_prev_res (NEVER defer for pure INT8 blocks!). */
    bool f3_can_fuse_bf16_in(const Flux3BlockW& blk) const {
        const bool qkv_fp4 = (blk.qkv.kind == QuantKind::kNvfp4);
        const bool mlp_fp4 = (blk.mlp_in.kind == QuantKind::kNvfp4);
        const bool takes_1pass = qkv_fp4 && mlp_fp4 && blk.shared_in_nvfp4_smooth &&
            nv_1pass_active && d_nv_layer_ts != nullptr &&
            blk.qkv.nv_slot >= 0 && blk.qkv.nv_slot < nvfp4_count;
        return !no_fuse_res_adaln() && (qkv_fp4 || mlp_fp4) && !takes_1pass &&
               H > 0 && H <= 4096 && (H & 15) == 0;
    }

    bool f3_can_fuse_in(const Flux3BlockW& blk) const {
        return f3_can_fuse_1pass_in(blk) || f3_can_fuse_bf16_in(blk);
    }

    bool f2_can_fuse_1pass_in(const Flux2SingleBlockW& blk) const {
        return nv_1pass_active && d_nv_layer_ts != nullptr &&
               blk.lin1_qkv.kind == QuantKind::kNvfp4 &&
               blk.lin1_qkv.nv_slot >= 0 && blk.lin1_qkv.nv_slot < nvfp4_count &&
               (H >> 4) <= 256 && (H & 63) == 0 && !no_fuse_res_adaln();
    }

    /* K-21c-4: BF16 fused path for the 2-pass NVFP4 branch of run_f2_single_block. */
    bool f2_can_fuse_bf16_in(const Flux2SingleBlockW& blk) const {
        const bool takes_1pass = nv_1pass_active && d_nv_layer_ts != nullptr &&
            blk.lin1_qkv.nv_slot >= 0 && blk.lin1_qkv.nv_slot < nvfp4_count;
        return !no_fuse_res_adaln() && blk.lin1_qkv.kind == QuantKind::kNvfp4 && !takes_1pass &&
               H > 0 && H <= 4096 && (H & 15) == 0;
    }

    bool f2_can_fuse_in(const Flux2SingleBlockW& blk) const {
        return f2_can_fuse_1pass_in(blk) || f2_can_fuse_bf16_in(blk);
    }

    cudaError_t run_attn_base(const void* qkv_bf16, void* out_bf16, int32_t M, bool is_boundary_block,
                         cudaStream_t stream, bool prestats = false,
                         const void* kv_ref = nullptr, int32_t n_ref = 0,
                         float* out_lse_log2 = nullptr) {
        if (kv_ref != nullptr && n_ref > 0) {
            if (attn_cb) return cudaErrorNotSupported;
            if (attn_mode == FDIT_ATTN_BF16_FA2) {
                return fdit_detail::flash_attn_qkv_kvcache_bf16(
                    qkv_bf16, kv_ref, out_bf16, M, n_ref, num_heads, stream, out_lse_log2);
            }
            int32_t use_sol = 0;
            float k_sim_thr = 0.0f;
            if (attn_mode == FDIT_ATTN_SAGE_INT8_SPARGE && !(sol_keep_boundary && is_boundary_block)) {
                use_sol = 1; k_sim_thr = sparge_k_sim;
            } else if (attn_mode == FDIT_ATTN_SAGE_INT8_SOL && !(sol_keep_boundary && is_boundary_block)) {
                use_sol = 1;
            }
            return fdit_detail::sage_attn_qkv_kvcache_bf16(
                qkv_bf16, kv_ref, out_bf16, d_sage_ws, sage_ws_bytes, M, n_ref, num_heads,
                use_sol, sol_tau, k_sim_thr, stream, out_lse_log2, d_sol_tau);
        }
        if (attn_cb) {
            return attn_cb(qkv_bf16, out_bf16, M, num_heads, stream, attn_ctx);
        }
        if (attn_mode == FDIT_ATTN_BF16_FA2) {
            if (out_lse_log2 != nullptr) {
                return fdit_detail::flash_attn_qkv_kvcache_bf16(
                    qkv_bf16, nullptr, out_bf16, M, 0, num_heads, stream, out_lse_log2);
            }
            return fdit_flash_attn_qkv_bf16(qkv_bf16, out_bf16, M, num_heads, stream);
        }
        if (prestats && out_lse_log2 == nullptr) {
            /* K-16a: fused rope kernel already wrote partial_k_mean/partial_v_max into d_sage_ws. */
            if (attn_mode == FDIT_ATTN_SAGE_INT8_SPARGE && !(sol_keep_boundary && is_boundary_block)) {
                return fdit_detail::sage_attn_qkv_prestats_bf16(
                    qkv_bf16, out_bf16, d_sage_ws, sage_ws_bytes, M, num_heads, 1, sol_tau, sparge_k_sim, stream, d_sol_tau);
            }
            int32_t use_sol = (attn_mode == FDIT_ATTN_SAGE_INT8_SOL && !(sol_keep_boundary && is_boundary_block)) ? 1 : 0;
            return fdit_detail::sage_attn_qkv_prestats_bf16(
                qkv_bf16, out_bf16, d_sage_ws, sage_ws_bytes, M, num_heads, use_sol, sol_tau, 0.0f, stream, d_sol_tau);
        }
        if (attn_mode == FDIT_ATTN_SAGE_INT8_SPARGE && !(sol_keep_boundary && is_boundary_block)) {
            if (out_lse_log2 != nullptr) {
                return fdit_detail::sage_attn_qkv_lse_bf16(
                    qkv_bf16, out_bf16, d_sage_ws, sage_ws_bytes, M, num_heads, 1, sol_tau, sparge_k_sim,
                    out_lse_log2, stream, d_sol_tau);
            }
            return fdit_detail::sage_attn_qkv_devtau_bf16(
                qkv_bf16, out_bf16, d_sage_ws, sage_ws_bytes, M, num_heads, 1, sol_tau, sparge_k_sim, d_sol_tau, stream);
        }
        int32_t use_sol = (attn_mode == FDIT_ATTN_SAGE_INT8_SOL && !(sol_keep_boundary && is_boundary_block)) ? 1 : 0;
        if (out_lse_log2 != nullptr) {
            return fdit_detail::sage_attn_qkv_lse_bf16(
                qkv_bf16, out_bf16, d_sage_ws, sage_ws_bytes, M, num_heads, use_sol, sol_tau, 0.0f,
                out_lse_log2, stream, d_sol_tau);
        }
        return fdit_detail::sage_attn_qkv_devtau_bf16(
            qkv_bf16, out_bf16, d_sage_ws, sage_ws_bytes, M, num_heads, use_sol, sol_tau, 0.0f, d_sol_tau, stream);
    }

    /* FM-36 E1-v2c Slice 2: Attentive Eraser attention dispatcher.
     * bg_to_fg_bias > 0  -> 1 exact BF16 MMA pass replacing run_attn entirely (all rows change).
     * bg_to_fg_bias == 0 -> standard run_attn first (every row 0-ULP exact), then the kFgOnly
     *   eraser kernel overwrites ONLY qm > 0 rows (+ their lse when nag_on). */
    cudaError_t run_attn(const void* qkv_bf16, void* out_bf16, int32_t M, bool is_boundary_block,
                         cudaStream_t stream, bool prestats = false,
                         const void* kv_ref = nullptr, int32_t n_ref = 0,
                         float* out_lse_log2 = nullptr) {
        /* FM-36 E1-v2c P0: the eraser overlay works across ALL built-in FDIT_ATTN_* modes
         * (0=BF16_FA2, 1=SAGE_INT8, 2=SAGE_INT8_SOL, 3=SAGE_INT8_SPARGE), not just FA2. */
        const bool eraser_on = eraser_attn_fire && attn_cb == nullptr &&
                               d_eraser_mask != nullptr && !eraser_bypass;
        if (!eraser_on) return run_attn_base(qkv_bf16, out_bf16, M, is_boundary_block, stream, prestats, kv_ref, n_ref, out_lse_log2);
        if (eraser_cfg.bg_to_fg_bias != 0.0f) {
            const cudaError_t ee = fdit_detail::flash_attn_eraser_qkv_bf16(
                qkv_bf16, kv_ref, out_bf16, M, n_ref, num_heads,
                d_eraser_mask, eraser_lat_h * eraser_lat_w, eraser_n_img, eraser_q_img_off,
                eraser_t_lo, eraser_t_hi,
                eraser_r0_lo, eraser_r0_hi,
                eraser_cfg.suppress_bias, eraser_cfg.activate_bias, eraser_cfg.ss_scale,
                eraser_cfg.bg_to_fg_bias, eraser_cfg.txt_suppress_bias, stream, out_lse_log2);
            if (ee == cudaSuccess) ++eraser_fire_cnt;
            return ee;
        }
        cudaError_t se = run_attn_base(qkv_bf16, out_bf16, M, is_boundary_block, stream, prestats, kv_ref, n_ref, out_lse_log2);
        if (se != cudaSuccess) return se;
        const cudaError_t ee = fdit_detail::flash_attn_eraser_qkv_bf16(
            qkv_bf16, kv_ref, out_bf16, M, n_ref, num_heads,
            d_eraser_mask, eraser_lat_h * eraser_lat_w, eraser_n_img, eraser_q_img_off,
            eraser_t_lo, eraser_t_hi,
            eraser_r0_lo, eraser_r0_hi,
            eraser_cfg.suppress_bias, eraser_cfg.activate_bias, eraser_cfg.ss_scale,
            eraser_cfg.bg_to_fg_bias, eraser_cfg.txt_suppress_bias, stream, out_lse_log2);
        if (ee == cudaSuccess) ++eraser_fire_cnt;
        return ee;
    }

    /* FLUX.2 DoubleStreamBlock ([txt, img] joint attention, theta=2000, SwiGLU, global modulations). */
    cudaError_t run_f2_double_block(
        const Flux2DoubleBlockW& blk, int32_t n_txt, int32_t n_img, bool is_boundary_block, cudaStream_t stream,
        const void* kv_ref = nullptr, int32_t n_ref = 0, bool is_last_double = false)
    {
        constexpr float kQkEps = 1.1920929e-7f; /* torch.finfo(torch.float32).eps (layers.py:119) */
        constexpr float kTheta = 2000.0f;
        const int32_t n_tot = n_txt + n_img;
        const size_t hb = static_cast<size_t>(H) * 2u;
        const uint8_t* im = static_cast<const uint8_t*>(d_mod_ei); /* [6*H]: sft1,scl1,gt1,sft2,scl2,gt2 */
        const uint8_t* tm = static_cast<const uint8_t*>(d_mod_et);
        /* Stage B Wave 2B-1: token-chunked SwiGLU MLP. d_mlp holds min(n_tot, kMlpChunkRows) rows;
         * any MLP stage with M > kMlpChunkRows runs in exact per-chunk loops reusing d_mlp[0..chunk)
         * (At 1024^2 n_img=4096 & n_txt=512 <= kMlpChunkRows -> single chunk, 0% overhead!). */
        const bool img_mlp_chunked = (n_img > kMlpChunkRows);
        const bool txt_mlp_chunked = (n_txt > kMlpChunkRows);
        uint8_t* qkv_img = static_cast<uint8_t*>(d_qkv) + static_cast<size_t>(n_txt) * (3u * hb);
        const uint8_t* attn_img = static_cast<const uint8_t*>(d_attn) + static_cast<size_t>(n_txt) * hb;
        cudaError_t e;

        /* 1. txt_qkv -> d_qkv[0..n_txt), img_qkv -> d_qkv[n_txt..n_tot) (d_out is dead!) */
        e = run_adaln_linear_bf16(d_txt_states, tm + hb, tm, d_out, blk.txt_qkv, nullptr, d_qkv, n_txt, stream);
        if (e != cudaSuccess) return e;
        e = run_adaln_linear_bf16(d_img_tok, im + hb, im, d_out, blk.img_qkv, nullptr, qkv_img, n_img, stream);
        if (e != cudaSuccess) return e;

        /* 2. Per-stream QKNorm + 4-axis RoPE (theta=2000) [+ K-16a fused SageAttn k_mean/v_max stats] */
        const float* d_lut = dype_enabled ? d_rope_lut48 : nullptr;
        const bool nag_on = nag_enabled && nag_n_neg > 0 && nag_scale > 1.0f && d_nag_txt_states != nullptr;
        /* [FM-36] Reuse dead d_mlp buffer (0 B extra VRAM!) to hold joint/pos base-2 LSE for w_txt weighting. */
        float* nag_lse_joint = nullptr;
        float* nag_lse_pos = nullptr;
        if (nag_on && attn_cb == nullptr && d_mlp != nullptr) {
            const size_t joint_b = (static_cast<size_t>(n_tot) * static_cast<size_t>(num_heads) * sizeof(float) + 255u) & ~size_t(255u);
            /* Guard: d_mlp is now capped at kMlpChunkRows rows — only reuse it for LSE when it fits. */
            if (2u * joint_b <= d_mlp_bytes) {
                nag_lse_joint = static_cast<float*>(d_mlp);
                nag_lse_pos = reinterpret_cast<float*>(static_cast<uint8_t*>(d_mlp) + joint_b);
            }
        }
        if (kv_ref == nullptr && !nag_on && can_fuse_rope_kmean()) {
            e = fdit_detail::qknorm_rope_4d_qkv_sage_stats_bf16(
                d_qkv, blk.txt_q_norm, blk.txt_k_norm, blk.img_q_norm, blk.img_k_norm,
                d_pos_joint, d_sage_ws, sage_ws_bytes, n_txt, n_tot, num_heads, kQkEps, kTheta, stream, d_lut);
            if (e != cudaSuccess) return e;
            e = run_attn(d_qkv, d_attn, n_tot, is_boundary_block, stream, /*prestats=*/true);
        } else {
            e = fdit_detail::qknorm_rope_4d_qkv_lut_bf16(d_qkv, blk.txt_q_norm, blk.txt_k_norm, d_pos_joint, d_lut, n_txt, num_heads, kQkEps, kTheta, stream);
            if (e != cudaSuccess) return e;
            e = fdit_detail::qknorm_rope_4d_qkv_lut_bf16(qkv_img, blk.img_q_norm, blk.img_k_norm, d_pos_joint + static_cast<size_t>(n_txt) * 4u, d_lut, n_img, num_heads, kQkEps, kTheta, stream);
            if (e != cudaSuccess) return e;
            e = run_attn(d_qkv, d_attn, n_tot, is_boundary_block, stream, /*prestats=*/false, kv_ref, n_ref, nag_lse_joint);
        }
        if (e != cudaSuccess) return e;

        /* 3. Phase S1-b: Optional NAG micro-FA2 cross-attention guidance (d_out & d_mlp are dead here!). */
        if (nag_on) {
            const bool saved_1p_act = nv_1pass_active;
            const bool saved_1p_rec = nv_1pass_record;
            nv_1pass_active = false;
            nv_1pass_record = false;
            /* Clamp nn <= n_tot so tiny test grids never overflow d_out / d_mlp workspace rows. */
            const int32_t nn = (nag_n_neg < n_tot) ? nag_n_neg : n_tot;
            const int32_t np = (nag_pos_active > 0 && nag_pos_active <= n_txt)
                                   ? ((nag_pos_active < kNagMaxTok) ? nag_pos_active : kNagMaxTok)
                                   : ((n_txt < kNagMaxTok) ? n_txt : kNagMaxTok);
            e = run_adaln_linear_bf16(d_nag_txt_states, tm + hb, tm, d_out, blk.txt_qkv, nullptr, d_nag_qkv, nn, stream);
            if (e == cudaSuccess) {
                e = fdit_qknorm_rope_4d_qkv_bf16(d_nag_qkv, blk.txt_q_norm, blk.txt_k_norm, d_nag_pos, nn, num_heads, kQkEps, kTheta, stream);
            }
            if (e == cudaSuccess) {
                uint8_t* attn_img_mut = static_cast<uint8_t*>(d_attn) + static_cast<size_t>(n_txt) * hb;
                const float* lse_img_joint = nag_lse_joint
                    ? (nag_lse_joint + static_cast<size_t>(n_txt) * static_cast<size_t>(num_heads))
                    : nullptr;
                e = fdit_detail::nag_apply_cross_attn_bf16(
                    qkv_img, d_qkv, d_nag_qkv, d_out, attn_img_mut,
                    n_img, np, nn, num_heads, nag_scale, nag_tau, nag_alpha, stream,
                    nag_lse_pos, lse_img_joint);
            }
            /* Advance negative text stream through txt self-attn + txt_proj + txt_mlp (skip last double block!). */
            if (!is_last_double) {
                if (e == cudaSuccess) e = fdit_flash_attn_qkv_bf16(d_nag_qkv, d_nag_attn, nn, num_heads, stream);
                if (e == cudaSuccess) e = run_quant_linear_bf16(d_nag_attn, blk.txt_proj, nullptr, d_out, nn, stream);
                if (e == cudaSuccess) e = fdit_gated_residual_add_bf16(d_nag_txt_states, d_out, tm + 2u * hb, nn, H, stream);
                if (nn > kMlpChunkRows) {
                    /* Chunked NAG txt MLP (nv_1pass already suppressed above -> exact 2-pass per chunk). */
                    for (int32_t r0 = 0; r0 < nn; r0 += kMlpChunkRows) {
                        const int32_t chunk = ((nn - r0) < kMlpChunkRows) ? (nn - r0) : kMlpChunkRows;
                        if (e == cudaSuccess) e = run_adaln_linear_bf16(static_cast<const uint8_t*>(d_nag_txt_states) + static_cast<size_t>(r0) * hb, tm + 4u * hb, tm + 3u * hb, d_ada_tmp, blk.txt_mlp0, nullptr, d_mlp, chunk, stream);
                        if (e == cudaSuccess) e = run_swiglu_linear_bf16(d_mlp, blk.txt_mlp2, nullptr, static_cast<uint8_t*>(d_out) + static_cast<size_t>(r0) * hb, chunk, stream);
                    }
                } else {
                    if (e == cudaSuccess) e = run_adaln_linear_bf16(d_nag_txt_states, tm + 4u * hb, tm + 3u * hb, d_out, blk.txt_mlp0, nullptr, d_mlp, nn, stream);
                    if (e == cudaSuccess) e = run_swiglu_linear_bf16(d_mlp, blk.txt_mlp2, nullptr, d_out, nn, stream);
                }
                if (e == cudaSuccess) e = fdit_gated_residual_add_bf16(d_nag_txt_states, d_out, tm + 5u * hb, nn, H, stream);
            }
            nv_1pass_active = saved_1p_act;
            nv_1pass_record = saved_1p_rec;
            if (e != cudaSuccess) return e;
        }

        /* 4. Image proj + MLP (SwiGLU) */
        e = run_quant_linear_bf16(attn_img, blk.img_proj, nullptr, d_out, n_img, stream);
        if (e != cudaSuccess) return e;
        if (!img_mlp_chunked && !no_fuse_res_adaln() && nv_1pass_active && d_nv_layer_ts &&
            blk.img_mlp0.kind == QuantKind::kNvfp4 && blk.img_mlp0.nv_slot >= 0 && blk.img_mlp0.nv_slot < nvfp4_count &&
            (H >> 4) <= 256 && (H & 63) == 0) {
            const float* ts_p = d_nv_layer_ts + blk.img_mlp0.nv_slot;
            e = fdit_detail::gated_res_adaln_nvfp4_quant_1pass_bf16(
                static_cast<__nv_bfloat16*>(d_img_tok), static_cast<const __nv_bfloat16*>(d_out),
                reinterpret_cast<const __nv_bfloat16*>(im + 2u * hb), nullptr,
                reinterpret_cast<const __nv_bfloat16*>(im + 4u * hb), reinterpret_cast<const __nv_bfloat16*>(im + 3u * hb),
                nullptr, nullptr, n_img, static_cast<const __nv_bfloat16*>(blk.img_mlp0.smooth_inv), ts_p,
                reinterpret_cast<uint8_t*>(d_xq), reinterpret_cast<uint8_t*>(d_nv_bs), n_img, H, 1e-6f, stream);
            if (e != cudaSuccess) return e;
            e = run_nvfp4_gemm(blk.img_mlp0, nullptr, d_mlp, n_img, stream, ts_p);
        } else {
            e = fdit_gated_residual_add_bf16(d_img_tok, d_out, im + 2u * hb, n_img, H, stream);
            if (e != cudaSuccess) return e;
            if (img_mlp_chunked) {
                /* Invariant 3: exact 2-pass per-chunk dynamic scale (nv_1pass suppressed -> no layer_ts
                 * overwrite by the tail chunk; zero FP4 clipping on 2048^2+). */
                Nv1PassSuppress sup{this};
                for (int32_t r0 = 0; r0 < n_img; r0 += kMlpChunkRows) {
                    const int32_t chunk = ((n_img - r0) < kMlpChunkRows) ? (n_img - r0) : kMlpChunkRows;
                    e = run_adaln_linear_bf16(static_cast<const uint8_t*>(d_img_tok) + static_cast<size_t>(r0) * hb,
                                              im + 4u * hb, im + 3u * hb, d_ada_tmp, blk.img_mlp0, nullptr, d_mlp, chunk, stream);
                    if (e != cudaSuccess) return e;
                    e = run_swiglu_linear_bf16(d_mlp, blk.img_mlp2, nullptr,
                                               static_cast<uint8_t*>(d_out) + static_cast<size_t>(r0) * hb, chunk, stream);
                    if (e != cudaSuccess) return e;
                }
            } else {
                e = run_adaln_linear_bf16(d_img_tok, im + 4u * hb, im + 3u * hb, d_out, blk.img_mlp0, nullptr, d_mlp, n_img, stream);
            }
        }
        if (e != cudaSuccess) return e;
        if (!img_mlp_chunked) {
            e = run_swiglu_linear_bf16(d_mlp, blk.img_mlp2, nullptr, d_out, n_img, stream);
            if (e != cudaSuccess) return e;
        }
        e = fdit_gated_residual_add_bf16(d_img_tok, d_out, im + 5u * hb, n_img, H, stream);
        if (e != cudaSuccess) return e;

        /* 5. Text proj + MLP (SwiGLU) */
        e = run_quant_linear_bf16(d_attn, blk.txt_proj, nullptr, d_out, n_txt, stream);
        if (e != cudaSuccess) return e;
        if (!txt_mlp_chunked && !no_fuse_res_adaln() && nv_1pass_active && d_nv_layer_ts &&
            blk.txt_mlp0.kind == QuantKind::kNvfp4 && blk.txt_mlp0.nv_slot >= 0 && blk.txt_mlp0.nv_slot < nvfp4_count &&
            (H >> 4) <= 256 && (H & 63) == 0) {
            const float* ts_p = d_nv_layer_ts + blk.txt_mlp0.nv_slot;
            e = fdit_detail::gated_res_adaln_nvfp4_quant_1pass_bf16(
                static_cast<__nv_bfloat16*>(d_txt_states), static_cast<const __nv_bfloat16*>(d_out),
                reinterpret_cast<const __nv_bfloat16*>(tm + 2u * hb), nullptr,
                reinterpret_cast<const __nv_bfloat16*>(tm + 4u * hb), reinterpret_cast<const __nv_bfloat16*>(tm + 3u * hb),
                nullptr, nullptr, n_txt, static_cast<const __nv_bfloat16*>(blk.txt_mlp0.smooth_inv), ts_p,
                reinterpret_cast<uint8_t*>(d_xq), reinterpret_cast<uint8_t*>(d_nv_bs), n_txt, H, 1e-6f, stream);
            if (e != cudaSuccess) return e;
            e = run_nvfp4_gemm(blk.txt_mlp0, nullptr, d_mlp, n_txt, stream, ts_p);
        } else {
            e = fdit_gated_residual_add_bf16(d_txt_states, d_out, tm + 2u * hb, n_txt, H, stream);
            if (e != cudaSuccess) return e;
            if (txt_mlp_chunked) {
                Nv1PassSuppress sup{this};
                for (int32_t r0 = 0; r0 < n_txt; r0 += kMlpChunkRows) {
                    const int32_t chunk = ((n_txt - r0) < kMlpChunkRows) ? (n_txt - r0) : kMlpChunkRows;
                    e = run_adaln_linear_bf16(static_cast<const uint8_t*>(d_txt_states) + static_cast<size_t>(r0) * hb,
                                              tm + 4u * hb, tm + 3u * hb, d_ada_tmp, blk.txt_mlp0, nullptr, d_mlp, chunk, stream);
                    if (e != cudaSuccess) return e;
                    e = run_swiglu_linear_bf16(d_mlp, blk.txt_mlp2, nullptr,
                                               static_cast<uint8_t*>(d_out) + static_cast<size_t>(r0) * hb, chunk, stream);
                    if (e != cudaSuccess) return e;
                }
            } else {
                e = run_adaln_linear_bf16(d_txt_states, tm + 4u * hb, tm + 3u * hb, d_out, blk.txt_mlp0, nullptr, d_mlp, n_txt, stream);
            }
        }
        if (e != cudaSuccess) return e;
        if (!txt_mlp_chunked) {
            e = run_swiglu_linear_bf16(d_mlp, blk.txt_mlp2, nullptr, d_out, n_txt, stream);
            if (e != cudaSuccess) return e;
        }
        return fdit_gated_residual_add_bf16(d_txt_states, d_out, tm + 5u * hb, n_txt, H, stream);
    }

    /* FLUX.2 SingleStreamBlock (zero-copy linear1 slicing + fused concat+SwiGLU INT8/NVFP4!). */
    cudaError_t run_f2_single_block(
        const Flux2SingleBlockW& blk, int32_t n_tot, bool is_boundary_block, cudaStream_t stream,
        bool consume_prev_res = false, bool defer_res = false,
        const void* kv_ref = nullptr, int32_t n_ref = 0,
        bool force_keep_attn = false)
    {
        constexpr float kQkEps = 1.1920929e-7f;
        constexpr float kTheta = 2000.0f;
        const size_t hb = static_cast<size_t>(H) * 2u;
        const uint8_t* sm = static_cast<const uint8_t*>(d_mod_si); /* [3*H]: shift, scale, gate */
        cudaError_t e;
        /* Stage B Wave 2B-1: token-chunked SwiGLU MLP. d_mlp holds min(n_tot, kMlpChunkRows) rows;
         * when n_tot > kMlpChunkRows the lin1_mlp GEMM is deferred into a post-attention per-chunk loop
         * that re-produces d_mlp[0..chunk) and immediately consumes it via lin2 concat_swiglu. */
        const bool mlp_chunked = (n_tot > kMlpChunkRows);

        if (blk.lin1_qkv.kind == QuantKind::kNvfp4) {
            /* lin1_qkv & lin1_mlp are sliced from the same linear1 -> share 1x quant! (d_out is dead!) */
            if (nv_1pass_active && d_nv_layer_ts && blk.lin1_qkv.nv_slot >= 0 && blk.lin1_qkv.nv_slot < nvfp4_count) {
                const float* ts_p = d_nv_layer_ts + blk.lin1_qkv.nv_slot;
                if (consume_prev_res) {
                    e = fdit_detail::gated_res_adaln_nvfp4_quant_1pass_bf16(
                        static_cast<__nv_bfloat16*>(d_x_joint), static_cast<const __nv_bfloat16*>(d_out),
                        reinterpret_cast<const __nv_bfloat16*>(sm + 2u * hb), nullptr,
                        reinterpret_cast<const __nv_bfloat16*>(sm + hb), reinterpret_cast<const __nv_bfloat16*>(sm),
                        nullptr, nullptr, n_tot, static_cast<const __nv_bfloat16*>(blk.lin1_qkv.smooth_inv), ts_p,
                        reinterpret_cast<uint8_t*>(d_xq), reinterpret_cast<uint8_t*>(d_nv_bs), n_tot, H, 1e-6f, stream);
                } else {
                    e = fdit_adaln_nvfp4_quant_1pass_bf16(
                        d_x_joint, sm + hb, sm, nullptr, nullptr, n_tot, blk.lin1_qkv.smooth_inv,
                        d_xq, d_nv_bs, ts_p, n_tot, H, 1e-6f, stream);
                }
                if (e != cudaSuccess) return e;
                e = run_nvfp4_gemm(blk.lin1_qkv, nullptr, d_qkv, n_tot, stream, ts_p);
                if (e != cudaSuccess) return e;
                if (!mlp_chunked) {
                    e = run_nvfp4_gemm(blk.lin1_mlp, nullptr, d_mlp, n_tot, stream, ts_p);
                    if (e != cudaSuccess) return e;
                }
            } else {
                const float* ts_p = d_nv_ts;
                if (consume_prev_res) {
                    /* K-21c-4: fused gated_residual_add + AdaLN (replaces fdit_adaln_bf16). */
                    e = fdit_detail::gated_res_adaln_bf16(
                        d_x_joint, d_out, sm + 2u * hb, nullptr, sm + hb, sm, nullptr, nullptr,
                        n_tot, n_tot, H, 1e-6f, stream);
                } else {
                    e = fdit_adaln_bf16(d_x_joint, sm + hb, sm, d_out, n_tot, H, 1e-6f, stream);
                }
                if (e != cudaSuccess) return e;
                e = quant_nvfp4_slot(d_out, blk.lin1_qkv.smooth_inv, blk.lin1_qkv.nv_slot, n_tot, H, stream, ts_p);
                if (e != cudaSuccess) return e;
                e = run_nvfp4_gemm(blk.lin1_qkv, nullptr, d_qkv, n_tot, stream, ts_p);
                if (e != cudaSuccess) return e;
                if (!mlp_chunked) {
                    e = run_nvfp4_gemm(blk.lin1_mlp, nullptr, d_mlp, n_tot, stream, ts_p);
                    if (e != cudaSuccess) return e;
                }
            }
        } else if (blk.lin1_qkv.kind == QuantKind::kBf16) {
            e = fdit_adaln_bf16(d_x_joint, sm + hb, sm, d_out, n_tot, H, 1e-6f, stream);
            if (e != cudaSuccess) return e;
            e = fdit_bf16_gemm_bf16(lt, d_out, blk.lin1_qkv.w, d_qkv, lt_ws, lt_ws_bytes, n_tot, blk.lin1_qkv.out_f, H, stream);
            if (e != cudaSuccess) return e;
            if (!mlp_chunked) {
                e = fdit_bf16_gemm_bf16(lt, d_out, blk.lin1_mlp.w, d_mlp, lt_ws, lt_ws_bytes, n_tot, blk.lin1_mlp.out_f, H, stream);
                if (e != cudaSuccess) return e;
            }
        } else {
            e = fdit_adaln_convrot_quant_i8_bf16(d_x_joint, sm + hb, sm, d_xq, d_xsc, n_tot, H, 1e-6f, stream);
            if (e != cudaSuccess) return e;
            e = run_i8_linear(d_xq, d_xsc, blk.lin1_qkv, nullptr, d_qkv, n_tot, stream);
            if (e != cudaSuccess) return e;
            if (!mlp_chunked) {
                e = run_i8_linear(d_xq, d_xsc, blk.lin1_mlp, nullptr, d_mlp, n_tot, stream);
                if (e != cudaSuccess) return e;
            }
        }
        /* K-22b2: fuse [0..H) NVFP4 1-pass quant directly into sage_attn_int8_kernel for FLUX.2 single
         * blocks, then quantize only [H..H+mlp_h) SwiGLU (skips 4.15 GB of d_attn BF16 write+read!). */
        const bool fuse_f2_attn_fp4 =
            !force_keep_attn && kv_ref == nullptr && !mlp_chunked &&
            !no_fuse_attn_nvfp4() && !attn_cb && !eraser_attn_fire && attn_mode != FDIT_ATTN_BF16_FA2 &&
            d_sage_ws != nullptr && nv_1pass_active && d_nv_layer_ts != nullptr &&
            blk.lin2.kind == QuantKind::kNvfp4 &&
            blk.lin2.nv_slot >= 0 && blk.lin2.nv_slot < nvfp4_count &&
            (H & 63) == 0 && (mlp_h & 63) == 0 && ((H >> 4) == num_heads * 8);
        const float* d_lut = dype_enabled ? d_rope_lut48 : nullptr;
        if (fuse_f2_attn_fp4) {
            const bool prestats = can_fuse_rope_kmean();
            if (prestats) {
                e = fdit_detail::qknorm_rope_4d_qkv_sage_stats_bf16(
                    d_qkv, nullptr, nullptr, blk.q_norm, blk.k_norm,
                    d_pos_joint, d_sage_ws, sage_ws_bytes, 0, n_tot, num_heads, kQkEps, kTheta, stream, d_lut);
            } else {
                e = fdit_detail::qknorm_rope_4d_qkv_lut_bf16(d_qkv, blk.q_norm, blk.k_norm, d_pos_joint, d_lut, n_tot, num_heads, kQkEps, kTheta, stream);
            }
            if (e != cudaSuccess) return e;
            int32_t use_sol = 0; float k_sim_thr = 0.0f;
            if (attn_mode == FDIT_ATTN_SAGE_INT8_SPARGE && !(sol_keep_boundary && is_boundary_block)) {
                use_sol = 1; k_sim_thr = sparge_k_sim;
            } else {
                use_sol = (attn_mode == FDIT_ATTN_SAGE_INT8_SOL && !(sol_keep_boundary && is_boundary_block)) ? 1 : 0;
            }
            const float* ts_p = d_nv_layer_ts + blk.lin2.nv_slot;
            const int32_t out_ng = (H + mlp_h) >> 4;
            e = fdit_detail::sage_attn_qkv_nvfp4_bf16(
                d_qkv, d_xq, d_nv_bs, blk.lin2.smooth_inv, ts_p, out_ng,
                d_sage_ws, sage_ws_bytes, n_tot, num_heads, use_sol, sol_tau, k_sim_thr, prestats, stream, d_sol_tau);
            if (e != cudaSuccess) return e;
            e = fdit_detail::swiglu_nvfp4_quant_1pass_coloff_bf16(
                d_mlp, blk.lin2.smooth_inv, ts_p, d_xq, d_nv_bs, n_tot, H, mlp_h, stream);
            if (e != cudaSuccess) return e;
            e = run_nvfp4_gemm(blk.lin2, nullptr, d_out, n_tot, stream, ts_p);
            if (e != cudaSuccess) return e;
        } else {
            if (kv_ref == nullptr && can_fuse_rope_kmean()) {
                e = fdit_detail::qknorm_rope_4d_qkv_sage_stats_bf16(
                    d_qkv, nullptr, nullptr, blk.q_norm, blk.k_norm,
                    d_pos_joint, d_sage_ws, sage_ws_bytes, 0, n_tot, num_heads, kQkEps, kTheta, stream, d_lut);
                if (e != cudaSuccess) return e;
                e = run_attn(d_qkv, d_attn, n_tot, is_boundary_block, stream, /*prestats=*/true);
            } else {
                e = fdit_detail::qknorm_rope_4d_qkv_lut_bf16(d_qkv, blk.q_norm, blk.k_norm, d_pos_joint, d_lut, n_tot, num_heads, kQkEps, kTheta, stream);
                if (e != cudaSuccess) return e;
                e = run_attn(d_qkv, d_attn, n_tot, is_boundary_block, stream, /*prestats=*/false, kv_ref, n_ref);
            }
            if (e != cudaSuccess) return e;
            if (mlp_chunked) {
                /* Stage B Wave 2B-1 chunked MLP loop: per chunk re-produce d_mlp[0..chunk) via lin1_mlp
                 * (Invariant 2: NEVER read unwritten d_out — re-quantize from d_x_joint which already holds
                 * the consumed residual; never overwrite lin1_qkv.nv_slot) then consume it via lin2
                 * concat_swiglu (Invariant 3: exact 2-pass per-chunk dynamic scale -> zero FP4 clipping). */
                for (int32_t r0 = 0; r0 < n_tot; r0 += kMlpChunkRows) {
                    const int32_t chunk = ((n_tot - r0) < kMlpChunkRows) ? (n_tot - r0) : kMlpChunkRows;
                    const __nv_bfloat16* xj = static_cast<const __nv_bfloat16*>(d_x_joint) + static_cast<size_t>(r0) * H;
                    if (blk.lin1_qkv.kind == QuantKind::kNvfp4) {
                        if (nv_1pass_active && d_nv_layer_ts && blk.lin1_qkv.nv_slot >= 0 && blk.lin1_qkv.nv_slot < nvfp4_count) {
                            const float* ts_p = d_nv_layer_ts + blk.lin1_qkv.nv_slot;
                            e = fdit_adaln_nvfp4_quant_1pass_bf16(
                                xj, sm + hb, sm, nullptr, nullptr, chunk, blk.lin1_qkv.smooth_inv,
                                d_xq, d_nv_bs, ts_p, chunk, H, 1e-6f, stream);
                            if (e != cudaSuccess) return e;
                            e = run_nvfp4_gemm(blk.lin1_mlp, nullptr, d_mlp, chunk, stream, ts_p);
                        } else {
                            e = fdit_adaln_bf16(xj, sm + hb, sm, d_ada_tmp, chunk, H, 1e-6f, stream);
                            if (e != cudaSuccess) return e;
                            const float* ts_p = d_nv_ts;
                            e = quant_nvfp4_slot(d_ada_tmp, blk.lin1_qkv.smooth_inv, -1, chunk, H, stream, ts_p);
                            if (e != cudaSuccess) return e;
                            e = run_nvfp4_gemm(blk.lin1_mlp, nullptr, d_mlp, chunk, stream, ts_p);
                        }
                    } else {
                        e = fdit_adaln_convrot_quant_i8_bf16(
                            static_cast<const uint8_t*>(d_x_joint) + static_cast<size_t>(r0) * hb,
                            sm + hb, sm, d_xq, d_xsc, chunk, H, 1e-6f, stream);
                        if (e != cudaSuccess) return e;
                        e = run_i8_linear(d_xq, d_xsc, blk.lin1_mlp, nullptr, d_mlp, chunk, stream);
                    }
                    if (e != cudaSuccess) return e;
                    const uint8_t* attn_p = static_cast<const uint8_t*>(d_attn) + static_cast<size_t>(r0) * hb;
                    uint8_t* out_p = static_cast<uint8_t*>(d_out) + static_cast<size_t>(r0) * hb;
                    if (blk.lin2.kind == QuantKind::kNvfp4) {
                        e = fdit_concat_swiglu_nvfp4_quant_bf16(attn_p, d_mlp, blk.lin2.smooth_inv, d_xq, d_nv_bs, d_nv_ts, chunk, H, mlp_h, stream);
                        if (e != cudaSuccess) return e;
                        e = run_nvfp4_gemm(blk.lin2, nullptr, out_p, chunk, stream, d_nv_ts);
                    } else {
                        e = fdit_concat_swiglu_convrot_quant_i8_bf16(attn_p, d_mlp, d_xq, d_xsc, chunk, H, mlp_h, stream);
                        if (e != cudaSuccess) return e;
                        e = run_i8_linear(d_xq, d_xsc, blk.lin2, nullptr, out_p, chunk, stream);
                    }
                    if (e != cudaSuccess) return e;
                }
            } else if (blk.lin2.kind == QuantKind::kNvfp4) {
                const float* ts_p = d_nv_ts;
                if (nv_1pass_active && d_nv_layer_ts && blk.lin2.nv_slot >= 0 && blk.lin2.nv_slot < nvfp4_count) {
                    ts_p = d_nv_layer_ts + blk.lin2.nv_slot;
                    e = fdit_concat_swiglu_nvfp4_quant_1pass_bf16(d_attn, d_mlp, blk.lin2.smooth_inv, d_xq, d_nv_bs, ts_p, n_tot, H, mlp_h, stream);
                } else if (nv_1pass_record && !no_spec_swiglu()) {
                    /* K-22a: 1-pass speculative ts0 record for FLUX.2 Concat+SwiGLU (saves ~11.4 ms on S0). */
                    float* layer_ts_ptr = (d_nv_layer_ts && blk.lin2.nv_slot >= 0 && blk.lin2.nv_slot < nvfp4_count)
                        ? (d_nv_layer_ts + blk.lin2.nv_slot) : nullptr;
                    e = fdit_detail::concat_swiglu_nvfp4_quant_spec_bf16(
                        d_attn, d_mlp, blk.lin2.smooth_inv, d_xq, d_nv_bs, d_nv_ts, layer_ts_ptr,
                        spec_swiglu_ts0(), n_tot, H, mlp_h, stream);
                } else {
                    e = fdit_concat_swiglu_nvfp4_quant_bf16(d_attn, d_mlp, blk.lin2.smooth_inv, d_xq, d_nv_bs, d_nv_ts, n_tot, H, mlp_h, stream);
                    if (e == cudaSuccess && nv_1pass_record && d_nv_layer_ts && blk.lin2.nv_slot >= 0 && blk.lin2.nv_slot < nvfp4_count) {
                        e = fdit_nvfp4_scale_copy_dev(d_nv_ts, d_nv_layer_ts + blk.lin2.nv_slot, 1.25f, stream);
                    }
                }
                if (e != cudaSuccess) return e;
                e = run_nvfp4_gemm(blk.lin2, nullptr, d_out, n_tot, stream, ts_p);
                if (e != cudaSuccess) return e;
            } else {
                e = fdit_concat_swiglu_convrot_quant_i8_bf16(d_attn, d_mlp, d_xq, d_xsc, n_tot, H, mlp_h, stream);
                if (e != cudaSuccess) return e;
                e = run_i8_linear(d_xq, d_xsc, blk.lin2, nullptr, d_out, n_tot, stream);
                if (e != cudaSuccess) return e;
            }
        }
        if (defer_res) return cudaSuccess;
        return fdit_gated_residual_add_bf16(d_x_joint, d_out, sm + 2u * hb, n_tot, H, stream);
    }

    /* Phase L-1a: FLUX.2 causal reference prefill — DoubleStreamBlock (image branch only, exact/dense self-attn). */
    cudaError_t run_f2_ref_double_block(
        const Flux2DoubleBlockW& blk, int32_t n_ref, int32_t blk_idx, cudaStream_t stream)
    {
        constexpr float kQkEps = 1.1920929e-7f;
        constexpr float kTheta = 2000.0f;
        const size_t hb = static_cast<size_t>(H) * 2u;
        const uint8_t* im = static_cast<const uint8_t*>(d_mod_ei);
        cudaError_t e = run_adaln_linear_bf16(d_img_tok, im + hb, im, d_out, blk.img_qkv, nullptr, d_qkv, n_ref, stream);
        if (e != cudaSuccess) return e;
        e = fdit_qknorm_rope_4d_qkv_bf16(d_qkv, blk.img_q_norm, blk.img_k_norm, d_pos_joint, n_ref, num_heads, kQkEps, kTheta, stream);
        if (e != cudaSuccess) return e;

        void* dst_kv = nullptr;
        if (ref_kv_offloaded) {
            const int s = blk_idx & 1;
            e = cudaStreamWaitEvent(stream, kv_done_ev[s], 0);
            if (e != cudaSuccess) return e;
            dst_kv = d_ref_kv_stage[s];
        } else {
            dst_kv = d_ref_kv[static_cast<size_t>(blk_idx)];
        }
        e = fdit_detail::extract_kv_from_qkv_untwist_bf16(
            d_qkv, d_pos_joint, dst_kv, n_ref, num_heads, kTheta, ref_untwist_beta, ref_untwist_hf_frac, stream);
        if (e != cudaSuccess) return e;
        if (ref_kv_offloaded) {
            const int s = blk_idx & 1;
            e = cudaEventRecord(kv_ready_ev[s], stream);
            if (e != cudaSuccess) return e;
            e = cudaStreamWaitEvent(kv_h2d_stream, kv_ready_ev[s], 0);
            if (e != cudaSuccess) return e;
            e = cudaMemcpyAsync(h_ref_kv_pinned[static_cast<size_t>(blk_idx)], dst_kv, ref_blk_bytes,
                                cudaMemcpyDeviceToHost, kv_h2d_stream);
            if (e != cudaSuccess) return e;
            e = cudaEventRecord(kv_done_ev[s], kv_h2d_stream);
            if (e != cudaSuccess) return e;
        }

        /* Dense self-attention over ref tokens only (never Sol-skipped on prefill!). */
        if (attn_mode == FDIT_ATTN_BF16_FA2) {
            e = fdit_flash_attn_qkv_bf16(d_qkv, d_attn, n_ref, num_heads, stream);
        } else {
            e = fdit_sage_attn_qkv_bf16(d_qkv, d_attn, d_sage_ws, sage_ws_bytes, n_ref, num_heads, 0, 0.0f, stream);
        }
        if (e != cudaSuccess) return e;
        e = run_quant_linear_bf16(d_attn, blk.img_proj, nullptr, d_out, n_ref, stream);
        if (e != cudaSuccess) return e;
        e = fdit_gated_residual_add_bf16(d_img_tok, d_out, im + 2u * hb, n_ref, H, stream);
        if (e != cudaSuccess) return e;
        if (n_ref > kMlpChunkRows) {
            /* Stage B Wave 2B-1: token-chunked SwiGLU MLP (d_mlp holds only kMlpChunkRows rows).
             * Invariant 3: exact 2-pass per-chunk dynamic scales -> zero FP4 clipping. */
            Nv1PassSuppress sup{this};
            for (int32_t r0 = 0; r0 < n_ref; r0 += kMlpChunkRows) {
                const int32_t chunk = ((n_ref - r0) < kMlpChunkRows) ? (n_ref - r0) : kMlpChunkRows;
                e = run_adaln_linear_bf16(static_cast<const uint8_t*>(d_img_tok) + static_cast<size_t>(r0) * hb,
                                          im + 4u * hb, im + 3u * hb,
                                          static_cast<uint8_t*>(d_out) + static_cast<size_t>(r0) * hb,
                                          blk.img_mlp0, nullptr, d_mlp, chunk, stream);
                if (e != cudaSuccess) return e;
                e = run_swiglu_linear_bf16(d_mlp, blk.img_mlp2, nullptr,
                                           static_cast<uint8_t*>(d_out) + static_cast<size_t>(r0) * hb, chunk, stream);
                if (e != cudaSuccess) return e;
            }
        } else {
            e = run_adaln_linear_bf16(d_img_tok, im + 4u * hb, im + 3u * hb, d_out, blk.img_mlp0, nullptr, d_mlp, n_ref, stream);
            if (e != cudaSuccess) return e;
            e = run_swiglu_linear_bf16(d_mlp, blk.img_mlp2, nullptr, d_out, n_ref, stream);
            if (e != cudaSuccess) return e;
        }
        return fdit_gated_residual_add_bf16(d_img_tok, d_out, im + 5u * hb, n_ref, H, stream);
    }

    /* Phase L-1a: FLUX.2 causal reference prefill — SingleStreamBlock (skips MLP/attn/lin2 on last block!). */
    cudaError_t run_f2_ref_single_block(
        const Flux2SingleBlockW& blk, int32_t n_ref, int32_t blk_idx, bool is_last, cudaStream_t stream)
    {
        constexpr float kQkEps = 1.1920929e-7f;
        constexpr float kTheta = 2000.0f;
        const size_t hb = static_cast<size_t>(H) * 2u;
        const uint8_t* sm = static_cast<const uint8_t*>(d_mod_si);
        cudaError_t e;

        if (blk.lin1_qkv.kind == QuantKind::kNvfp4) {
            const float* ts_p = d_nv_ts;
            e = fdit_adaln_bf16(d_x_joint, sm + hb, sm, d_out, n_ref, H, 1e-6f, stream);
            if (e != cudaSuccess) return e;
            e = quant_nvfp4_slot(d_out, blk.lin1_qkv.smooth_inv, -1, n_ref, H, stream, ts_p);
            if (e != cudaSuccess) return e;
            e = run_nvfp4_gemm(blk.lin1_qkv, nullptr, d_qkv, n_ref, stream, ts_p);
            if (e != cudaSuccess) return e;
            if (!is_last && n_ref <= kMlpChunkRows) {
                e = run_nvfp4_gemm(blk.lin1_mlp, nullptr, d_mlp, n_ref, stream, ts_p);
                if (e != cudaSuccess) return e;
            }
            /* n_ref > kMlpChunkRows: lin1_mlp is deferred into the post-attn per-chunk loop below
             * (d_mlp holds only kMlpChunkRows rows -> a pre-attn loop would overwrite earlier chunks). */
        } else {
            e = fdit_adaln_convrot_quant_i8_bf16(d_x_joint, sm + hb, sm, d_xq, d_xsc, n_ref, H, 1e-6f, stream);
            if (e != cudaSuccess) return e;
            e = run_i8_linear(d_xq, d_xsc, blk.lin1_qkv, nullptr, d_qkv, n_ref, stream);
            if (e != cudaSuccess) return e;
            if (!is_last && n_ref <= kMlpChunkRows) {
                e = run_i8_linear(d_xq, d_xsc, blk.lin1_mlp, nullptr, d_mlp, n_ref, stream);
                if (e != cudaSuccess) return e;
            }
        }

        e = fdit_qknorm_rope_4d_qkv_bf16(d_qkv, blk.q_norm, blk.k_norm, d_pos_joint, n_ref, num_heads, kQkEps, kTheta, stream);
        if (e != cudaSuccess) return e;

        void* dst_kv = nullptr;
        if (ref_kv_offloaded) {
            const int s = blk_idx & 1;
            e = cudaStreamWaitEvent(stream, kv_done_ev[s], 0);
            if (e != cudaSuccess) return e;
            dst_kv = d_ref_kv_stage[s];
        } else {
            dst_kv = d_ref_kv[static_cast<size_t>(blk_idx)];
        }
        e = fdit_detail::extract_kv_from_qkv_untwist_bf16(
            d_qkv, d_pos_joint, dst_kv, n_ref, num_heads, kTheta, ref_untwist_beta, ref_untwist_hf_frac, stream);
        if (e != cudaSuccess) return e;
        if (ref_kv_offloaded) {
            const int s = blk_idx & 1;
            e = cudaEventRecord(kv_ready_ev[s], stream);
            if (e != cudaSuccess) return e;
            e = cudaStreamWaitEvent(kv_h2d_stream, kv_ready_ev[s], 0);
            if (e != cudaSuccess) return e;
            e = cudaMemcpyAsync(h_ref_kv_pinned[static_cast<size_t>(blk_idx)], dst_kv, ref_blk_bytes,
                                cudaMemcpyDeviceToHost, kv_h2d_stream);
            if (e != cudaSuccess) return e;
            e = cudaEventRecord(kv_done_ev[s], kv_h2d_stream);
            if (e != cudaSuccess) return e;
        }
        if (is_last) return cudaSuccess;

        if (attn_mode == FDIT_ATTN_BF16_FA2) {
            e = fdit_flash_attn_qkv_bf16(d_qkv, d_attn, n_ref, num_heads, stream);
        } else {
            e = fdit_sage_attn_qkv_bf16(d_qkv, d_attn, d_sage_ws, sage_ws_bytes, n_ref, num_heads, 0, 0.0f, stream);
        }
        if (e != cudaSuccess) return e;
        if (n_ref > kMlpChunkRows && !is_last) {
            /* Stage B Wave 2B-1: token-chunked lin1_mlp + lin2 concat_swiglu — per chunk re-produce
             * d_mlp[0..chunk) via a fresh AdaLN+quant of rows [r0..r0+chunk) (plain 2-pass per-chunk
             * dynamic scales -> zero FP4 clipping), then consume it via lin2. */
            for (int32_t r0 = 0; r0 < n_ref; r0 += kMlpChunkRows) {
                const int32_t chunk = ((n_ref - r0) < kMlpChunkRows) ? (n_ref - r0) : kMlpChunkRows;
                const uint8_t* attn_p = static_cast<const uint8_t*>(d_attn) + static_cast<size_t>(r0) * hb;
                uint8_t* out_p = static_cast<uint8_t*>(d_out) + static_cast<size_t>(r0) * hb;
                if (blk.lin1_qkv.kind == QuantKind::kNvfp4) {
                    const __nv_bfloat16* xj = static_cast<const __nv_bfloat16*>(d_x_joint) + static_cast<size_t>(r0) * H;
                    e = fdit_adaln_bf16(xj, sm + hb, sm, out_p, chunk, H, 1e-6f, stream);
                    if (e != cudaSuccess) return e;
                    const float* qts = d_nv_ts;
                    e = quant_nvfp4_slot(out_p, blk.lin1_qkv.smooth_inv, -1, chunk, H, stream, qts);
                    if (e != cudaSuccess) return e;
                    e = run_nvfp4_gemm(blk.lin1_mlp, nullptr, d_mlp, chunk, stream, d_nv_ts);
                } else {
                    e = fdit_adaln_convrot_quant_i8_bf16(
                        static_cast<const uint8_t*>(d_x_joint) + static_cast<size_t>(r0) * hb,
                        sm + hb, sm, d_xq, d_xsc, chunk, H, 1e-6f, stream);
                    if (e != cudaSuccess) return e;
                    e = run_i8_linear(d_xq, d_xsc, blk.lin1_mlp, nullptr, d_mlp, chunk, stream);
                }
                if (e != cudaSuccess) return e;
                if (blk.lin2.kind == QuantKind::kNvfp4) {
                    e = fdit_concat_swiglu_nvfp4_quant_bf16(attn_p, d_mlp, blk.lin2.smooth_inv, d_xq, d_nv_bs, d_nv_ts, chunk, H, mlp_h, stream);
                    if (e != cudaSuccess) return e;
                    e = run_nvfp4_gemm(blk.lin2, nullptr, out_p, chunk, stream, d_nv_ts);
                } else {
                    e = fdit_concat_swiglu_convrot_quant_i8_bf16(attn_p, d_mlp, d_xq, d_xsc, chunk, H, mlp_h, stream);
                    if (e != cudaSuccess) return e;
                    e = run_i8_linear(d_xq, d_xsc, blk.lin2, nullptr, out_p, chunk, stream);
                }
                if (e != cudaSuccess) return e;
            }
        } else if (blk.lin2.kind == QuantKind::kNvfp4) {
            e = fdit_concat_swiglu_nvfp4_quant_bf16(d_attn, d_mlp, blk.lin2.smooth_inv, d_xq, d_nv_bs, d_nv_ts, n_ref, H, mlp_h, stream);
            if (e != cudaSuccess) return e;
            e = run_nvfp4_gemm(blk.lin2, nullptr, d_out, n_ref, stream, d_nv_ts);
        } else {
            e = fdit_concat_swiglu_convrot_quant_i8_bf16(d_attn, d_mlp, d_xq, d_xsc, n_ref, H, mlp_h, stream);
            if (e != cudaSuccess) return e;
            e = run_i8_linear(d_xq, d_xsc, blk.lin2, nullptr, d_out, n_ref, stream);
        }
        if (e != cudaSuccess) return e;
        return fdit_gated_residual_add_bf16(d_x_joint, d_out, sm + 2u * hb, n_ref, H, stream);
    }

    /* Execute one Flux3 Block in-place on `x_bf16 [M, H]` with 1, 2, or 3 modulation spans. */
    cudaError_t run_block(
        const Flux3BlockW& blk,
        void* x_bf16,
        int32_t M,
        int32_t span0_len,
        const void* mod0_bf16,  /* [3*H]: shift, scale, gate for [0..span0_len) */
        const void* mod1_bf16,  /* optional [3*H] for [span0_len..span0_len+span1_len) or [span0_len..M) */
        const float* pos4_d,
        bool is_boundary_block,
        cudaStream_t stream,
        bool consume_prev_res = false,
        bool defer_res = false,
        int32_t span1_len = 0,
        const void* mod2_bf16 = nullptr, /* optional [3*H] for [span0_len+span1_len..M) */
        bool force_keep_attn = false)
    {
        const size_t h_bytes = static_cast<size_t>(H) * 2;
        const uint8_t* m0 = static_cast<const uint8_t*>(mod0_bf16);
        const void* shift0 = m0;
        const void* scale0 = m0 + h_bytes;
        const void* gate0  = m0 + 2 * h_bytes;
        const bool has_s2 = (mod2_bf16 != nullptr && mod1_bf16 != nullptr &&
                             span1_len > 0 && span0_len + span1_len < M);
        const int32_t s1_len = has_s2 ? span1_len : ((mod1_bf16 && span0_len < M) ? (M - span0_len) : 0);
        const int32_t s2_off = span0_len + s1_len;
        const int32_t s2_len = has_s2 ? (M - s2_off) : 0;

        /* 1-2. AdaLN + shared quant + parallel qkv & mlp_in (supports INT8/W4/W6 and native sm_120 NVFP4!). */
        cudaError_t e = cudaSuccess;
        const bool qkv_fp4 = (blk.qkv.kind == QuantKind::kNvfp4);
        const bool mlp_fp4 = (blk.mlp_in.kind == QuantKind::kNvfp4);
        /* Stage B Wave 2B-1: token-chunked SwiGLU MLP — d_mlp holds only min(n_tot, kMlpChunkRows) rows.
         * When M > kMlpChunkRows the mlp_in GEMM is deferred into the post-attention per-chunk loop at
         * step 6 (span-aware modulation + exact 2-pass per-chunk NVFP4 scales). */
        const bool mlp_chunked = (M > kMlpChunkRows);
        if (!qkv_fp4 && !mlp_fp4) {
            e = fdit_adaln_convrot_quant_i8_bf16(x_bf16, scale0, shift0, d_xq, d_xsc, span0_len, H, 1e-6f, stream);
            if (e != cudaSuccess) return e;
            if (s1_len > 0) {
                const uint8_t* m1 = static_cast<const uint8_t*>(mod1_bf16);
                e = fdit_adaln_convrot_quant_i8_bf16(
                    static_cast<const uint8_t*>(x_bf16) + static_cast<int64_t>(span0_len) * h_bytes,
                    m1 + h_bytes, m1, d_xq + static_cast<int64_t>(span0_len) * H,
                    d_xsc + span0_len, s1_len, H, 1e-6f, stream);
                if (e != cudaSuccess) return e;
            }
            if (s2_len > 0) {
                const uint8_t* m2 = static_cast<const uint8_t*>(mod2_bf16);
                e = fdit_adaln_convrot_quant_i8_bf16(
                    static_cast<const uint8_t*>(x_bf16) + static_cast<int64_t>(s2_off) * h_bytes,
                    m2 + h_bytes, m2, d_xq + static_cast<int64_t>(s2_off) * H,
                    d_xsc + s2_off, s2_len, H, 1e-6f, stream);
                if (e != cudaSuccess) return e;
            }
            e = run_i8_linear(d_xq, d_xsc, blk.qkv, nullptr, d_qkv, M, stream);
            if (e != cudaSuccess) return e;
            if (!mlp_chunked) {
                e = run_i8_linear(d_xq, d_xsc, blk.mlp_in, nullptr, d_mlp, M, stream);
                if (e != cudaSuccess) return e;
            }
        } else if (!has_s2 && qkv_fp4 && mlp_fp4 && blk.shared_in_nvfp4_smooth &&
                   nv_1pass_active && d_nv_layer_ts && blk.qkv.nv_slot >= 0 && blk.qkv.nv_slot < nvfp4_count) {
            /* Fused AdaLN + NVFP4 1-pass quant: 1 kernel launch replacing 3! */
            const float* ts_p = d_nv_layer_ts + blk.qkv.nv_slot;
            const void* scale1 = (mod1_bf16 && span0_len < M) ? (static_cast<const uint8_t*>(mod1_bf16) + h_bytes) : nullptr;
            const void* shift1 = (mod1_bf16 && span0_len < M) ? mod1_bf16 : nullptr;
            if (consume_prev_res && !no_fuse_res_adaln() && (H >> 4) <= 256 && (H & 63) == 0) {
                const void* gate1 = (mod1_bf16 && span0_len < M) ? (static_cast<const uint8_t*>(mod1_bf16) + 2 * h_bytes) : nullptr;
                e = fdit_detail::gated_res_adaln_nvfp4_quant_1pass_bf16(
                    static_cast<__nv_bfloat16*>(x_bf16), static_cast<const __nv_bfloat16*>(d_out),
                    static_cast<const __nv_bfloat16*>(gate0), static_cast<const __nv_bfloat16*>(gate1),
                    static_cast<const __nv_bfloat16*>(scale0), static_cast<const __nv_bfloat16*>(shift0),
                    static_cast<const __nv_bfloat16*>(scale1), static_cast<const __nv_bfloat16*>(shift1),
                    span0_len, static_cast<const __nv_bfloat16*>(blk.qkv.smooth_inv), ts_p,
                    reinterpret_cast<uint8_t*>(d_xq), reinterpret_cast<uint8_t*>(d_nv_bs), M, H, 1e-6f, stream);
            } else {
                e = fdit_adaln_nvfp4_quant_1pass_bf16(
                    x_bf16, scale0, shift0, scale1, shift1, span0_len, blk.qkv.smooth_inv,
                    d_xq, d_nv_bs, ts_p, M, H, 1e-6f, stream);
            }
            if (e != cudaSuccess) return e;
            e = run_nvfp4_gemm(blk.qkv, nullptr, d_qkv, M, stream, ts_p);
            if (e != cudaSuccess) return e;
            if (!mlp_chunked) {
                e = run_nvfp4_gemm(blk.mlp_in, nullptr, d_mlp, M, stream, ts_p);
                if (e != cudaSuccess) return e;
            }
        } else {
            /* d_out [M, H] is 100% dead at start of block -> zero extra VRAM for AdaLN output! */
            const bool fuse_prev = consume_prev_res && !has_s2;
            if (consume_prev_res && has_s2) {
                e = fdit_gated_residual_add_bf16(x_bf16, d_out, gate0, span0_len, H, stream);
                if (e != cudaSuccess) return e;
                const uint8_t* m1 = static_cast<const uint8_t*>(mod1_bf16);
                e = fdit_gated_residual_add_bf16(
                    static_cast<uint8_t*>(x_bf16) + static_cast<int64_t>(span0_len) * h_bytes,
                    static_cast<const uint8_t*>(d_out) + static_cast<int64_t>(span0_len) * h_bytes,
                    m1 + 2 * h_bytes, s1_len, H, stream);
                if (e != cudaSuccess) return e;
                const uint8_t* m2 = static_cast<const uint8_t*>(mod2_bf16);
                e = fdit_gated_residual_add_bf16(
                    static_cast<uint8_t*>(x_bf16) + static_cast<int64_t>(s2_off) * h_bytes,
                    static_cast<const uint8_t*>(d_out) + static_cast<int64_t>(s2_off) * h_bytes,
                    m2 + 2 * h_bytes, s2_len, H, stream);
                if (e != cudaSuccess) return e;
            }
            if (fuse_prev) {
                /* K-21c-4: fused dual-span gated_residual_add + AdaLN (replaces 4 launches!). */
                const bool has_s1 = (mod1_bf16 != nullptr && span0_len < M);
                const uint8_t* m1 = static_cast<const uint8_t*>(mod1_bf16);
                const void* gate1  = has_s1 ? (m1 + 2 * h_bytes) : nullptr;
                const void* scale1 = has_s1 ? (m1 + h_bytes) : nullptr;
                const void* shift1 = has_s1 ? m1 : nullptr;
                e = fdit_detail::gated_res_adaln_bf16(
                    x_bf16, d_out, gate0, gate1, scale0, shift0, scale1, shift1,
                    span0_len, M, H, 1e-6f, stream);
            } else {
                e = fdit_adaln_bf16(x_bf16, scale0, shift0, d_out, span0_len, H, 1e-6f, stream);
            }
            if (e != cudaSuccess) return e;
            if (!fuse_prev && s1_len > 0) {
                const uint8_t* m1 = static_cast<const uint8_t*>(mod1_bf16);
                e = fdit_adaln_bf16(
                    static_cast<const uint8_t*>(x_bf16) + static_cast<int64_t>(span0_len) * h_bytes,
                    m1 + h_bytes, m1,
                    static_cast<uint8_t*>(d_out) + static_cast<int64_t>(span0_len) * h_bytes,
                    s1_len, H, 1e-6f, stream);
                if (e != cudaSuccess) return e;
            }
            if (!fuse_prev && s2_len > 0) {
                const uint8_t* m2 = static_cast<const uint8_t*>(mod2_bf16);
                e = fdit_adaln_bf16(
                    static_cast<const uint8_t*>(x_bf16) + static_cast<int64_t>(s2_off) * h_bytes,
                    m2 + h_bytes, m2,
                    static_cast<uint8_t*>(d_out) + static_cast<int64_t>(s2_off) * h_bytes,
                    s2_len, H, 1e-6f, stream);
                if (e != cudaSuccess) return e;
            }
            if (qkv_fp4 && mlp_fp4 && blk.shared_in_nvfp4_smooth) {
                /* Joint SmoothQuant scale -> 1x NVFP4 quant shared by BOTH qkv AND mlp_in! */
                const float* ts_p = d_nv_ts;
                e = quant_nvfp4_slot(d_out, blk.qkv.smooth_inv, blk.qkv.nv_slot, M, H, stream, ts_p);
                if (e != cudaSuccess) return e;
                e = run_nvfp4_gemm(blk.qkv, nullptr, d_qkv, M, stream, ts_p);
                if (e != cudaSuccess) return e;
                if (!mlp_chunked) {
                    e = run_nvfp4_gemm(blk.mlp_in, nullptr, d_mlp, M, stream, ts_p);
                    if (e != cudaSuccess) return e;
                }
            } else {
                e = run_quant_linear_bf16(d_out, blk.qkv, nullptr, d_qkv, M, stream);
                if (e != cudaSuccess) return e;
                if (!mlp_chunked) {
                    e = run_quant_linear_bf16(d_out, blk.mlp_in, nullptr, d_mlp, M, stream);
                    if (e != cudaSuccess) return e;
                }
            }
        }

        /* 3. Fused QKNorm + 4-axis RoPE in-place on qkv [+ K-16a fused SageAttn k_mean/v_max stats] */
        /* K-22b: fuse the NVFP4 1-pass quant epilogue into sage_attn_int8_kernel when eligible —
         * eliminates the d_attn BF16 global write + the separate fdit_nvfp4_quant_1pass launch. */
        const bool fuse_attn_fp4 =
            !force_keep_attn && !no_fuse_attn_nvfp4() && !attn_cb && !eraser_attn_fire && attn_mode != FDIT_ATTN_BF16_FA2 &&
            d_sage_ws != nullptr && nv_1pass_active && d_nv_layer_ts != nullptr &&
            blk.attn_out.kind == QuantKind::kNvfp4 &&
            blk.attn_out.nv_slot >= 0 && blk.attn_out.nv_slot < nvfp4_count &&
            (H & 63) == 0 && ((H >> 4) == num_heads * 8);
        const float* d_lut = dype_enabled ? d_rope_lut48 : nullptr;
        if (fuse_attn_fp4) {
            const bool prestats = can_fuse_rope_kmean();
            if (prestats) {
                e = fdit_detail::qknorm_rope_4d_qkv_sage_stats_bf16(
                    d_qkv, nullptr, nullptr, blk.q_norm_scale, blk.k_norm_scale,
                    pos4_d, d_sage_ws, sage_ws_bytes, 0, M, num_heads, 1e-6f, 10000.0f, stream, d_lut);
            } else {
                e = fdit_detail::qknorm_rope_4d_qkv_lut_bf16(
                    d_qkv, blk.q_norm_scale, blk.k_norm_scale, pos4_d, d_lut, M, num_heads, 1e-6f, 10000.0f, stream);
            }
            if (e != cudaSuccess) return e;
            /* use_sol / k_sim_thr identical to run_attn (works for both prestats true & false). */
            int32_t use_sol = 0; float k_sim_thr = 0.0f;
            if (attn_mode == FDIT_ATTN_SAGE_INT8_SPARGE && !(sol_keep_boundary && is_boundary_block)) {
                use_sol = 1; k_sim_thr = sparge_k_sim;
            } else {
                use_sol = (attn_mode == FDIT_ATTN_SAGE_INT8_SOL && !(sol_keep_boundary && is_boundary_block)) ? 1 : 0;
            }
            const float* ts_p = d_nv_layer_ts + blk.attn_out.nv_slot;
            e = fdit_detail::sage_attn_qkv_nvfp4_bf16(
                d_qkv, d_xq, d_nv_bs, blk.attn_out.smooth_inv, ts_p, H >> 4,
                d_sage_ws, sage_ws_bytes, M, num_heads, use_sol, sol_tau, k_sim_thr, prestats, stream, d_sol_tau);
            if (e != cudaSuccess) return e;
            /* 5. attn_out -> d_out (d_xq/d_nv_bs already written by the fused epilogue). */
            e = run_nvfp4_gemm(blk.attn_out, nullptr, d_out, M, stream, ts_p);
            if (e != cudaSuccess) return e;
        } else {
            if (can_fuse_rope_kmean()) {
                e = fdit_detail::qknorm_rope_4d_qkv_sage_stats_bf16(
                    d_qkv, nullptr, nullptr, blk.q_norm_scale, blk.k_norm_scale,
                    pos4_d, d_sage_ws, sage_ws_bytes, 0, M, num_heads, 1e-6f, 10000.0f, stream, d_lut);
                if (e != cudaSuccess) return e;
                e = run_attn(d_qkv, d_attn, M, is_boundary_block, stream, /*prestats=*/true);
            } else {
                e = fdit_detail::qknorm_rope_4d_qkv_lut_bf16(
                    d_qkv, blk.q_norm_scale, blk.k_norm_scale, pos4_d, d_lut, M, num_heads, 1e-6f, 10000.0f, stream);
                if (e != cudaSuccess) return e;
                e = run_attn(d_qkv, d_attn, M, is_boundary_block, stream);
            }
            if (e != cudaSuccess) return e;

            /* 5. attn_out -> d_out */
            e = run_quant_linear_bf16(d_attn, blk.attn_out, nullptr, d_out, M, stream);
            if (e != cudaSuccess) return e;
        }

        /* 6. mlp_out: Fused SwiGLU+Quant -> GEMM + fused in-place residual (+ d_out) */
        if (mlp_chunked) {
            /* Stage B Wave 2B-1: token-chunked SwiGLU MLP — each chunk re-produces d_mlp[0..chunk)
             * (AdaLN + quant + mlp_in GEMM with span-aware modulation via d_ada_tmp) and immediately
             * consumes it via SwiGLU + mlp_out GEMM into d_out[r0..). Invariant 3: Nv1PassSuppress
             * forces exact 2-pass per-chunk dynamic scales (zero FP4 clipping on 2048^2+). */
            Nv1PassSuppress sup{this};
            int32_t r0 = 0;
            while (r0 < M) {
                int32_t span_end; const void* sc; const void* sh;
                if (r0 < span0_len) {
                    span_end = span0_len; sc = scale0; sh = shift0;
                } else if (s1_len > 0 && r0 < s2_off) {
                    const uint8_t* m1 = static_cast<const uint8_t*>(mod1_bf16);
                    span_end = s2_off; sc = m1 + h_bytes; sh = m1;
                } else {
                    const uint8_t* m2 = static_cast<const uint8_t*>(mod2_bf16);
                    span_end = M;
                    sc = (m2 != nullptr) ? (m2 + h_bytes) : scale0;
                    sh = (m2 != nullptr) ? static_cast<const void*>(m2) : shift0;
                }
                int32_t chunk = span_end - r0;
                if (chunk > kMlpChunkRows) chunk = kMlpChunkRows;
                e = run_adaln_linear_bf16(static_cast<const uint8_t*>(x_bf16) + static_cast<size_t>(r0) * h_bytes,
                                          sc, sh, d_ada_tmp, blk.mlp_in, nullptr, d_mlp, chunk, stream);
                if (e != cudaSuccess) return e;
                e = run_swiglu_linear_bf16(d_mlp, blk.mlp_out,
                                           static_cast<uint8_t*>(d_out) + static_cast<size_t>(r0) * h_bytes,
                                           static_cast<uint8_t*>(d_out) + static_cast<size_t>(r0) * h_bytes, chunk, stream);
                if (e != cudaSuccess) return e;
                r0 += chunk;
            }
        } else {
            e = run_swiglu_linear_bf16(d_mlp, blk.mlp_out, d_out, d_out, M, stream);
            if (e != cudaSuccess) return e;
        }

        if (defer_res) return cudaSuccess;

        /* 7. Gated residual update per span: x += out * gate */
        e = fdit_gated_residual_add_bf16(x_bf16, d_out, gate0, span0_len, H, stream);
        if (e != cudaSuccess) return e;
        if (s1_len > 0) {
            const uint8_t* m1 = static_cast<const uint8_t*>(mod1_bf16);
            e = fdit_gated_residual_add_bf16(
                static_cast<uint8_t*>(x_bf16) + static_cast<int64_t>(span0_len) * h_bytes,
                static_cast<const uint8_t*>(d_out) + static_cast<int64_t>(span0_len) * h_bytes,
                m1 + 2 * h_bytes, s1_len, H, stream);
            if (e != cudaSuccess) return e;
        }
        if (s2_len > 0) {
            const uint8_t* m2 = static_cast<const uint8_t*>(mod2_bf16);
            e = fdit_gated_residual_add_bf16(
                static_cast<uint8_t*>(x_bf16) + static_cast<int64_t>(s2_off) * h_bytes,
                static_cast<const uint8_t*>(d_out) + static_cast<int64_t>(s2_off) * h_bytes,
                m2 + 2 * h_bytes, s2_len, H, stream);
            if (e != cudaSuccess) return e;
        }
        return cudaSuccess;
    }

    cudaError_t embed_time(int slot, float t, const Bf16Linear& l0, const Bf16Linear& l1, void* vec_out, cudaStream_t stream) {
        build_timestep_emb_bf16(t, h_temb_pinned[slot]);
        cudaError_t e = cudaMemcpyAsync(d_temb[slot], h_temb_pinned[slot], 256 * sizeof(__nv_bfloat16),
                                        cudaMemcpyHostToDevice, stream);
        if (e != cudaSuccess) return e;
        e = fdit_bf16_gemm_bf16(lt, d_temb[slot], l0.w, d_vec_tmp, lt_ws, lt_ws_bytes, 1, l0.out_f, l0.in_f, stream);
        if (e != cudaSuccess) return e;
        e = fdit_silu_bf16(d_vec_tmp, d_vec_tmp, l0.out_f, stream);
        if (e != cudaSuccess) return e;
        return fdit_bf16_gemm_bf16(lt, d_vec_tmp, l1.w, vec_out, lt_ws, lt_ws_bytes, 1, l1.out_f, l1.in_f, stream);
    }

    cudaError_t compute_mod(const void* vec, const Bf16Linear& lin, void* mod_out, cudaStream_t stream) {
        cudaError_t e = fdit_silu_bf16(vec, d_vec_tmp, H, stream);
        if (e != cudaSuccess) return e;
        return fdit_bf16_gemm_bf16(lt, d_vec_tmp, lin.w, mod_out, lt_ws, lt_ws_bytes, 1, lin.out_f, lin.in_f, stream);
    }

    ~FditFlux3Engine() {
        /* Phase K-12d: join the cuBLASLt warmup thread FIRST so it can never outlive lt/lt_ws on any path. */
        if (lt_warmup_thread.joinable()) lt_warmup_thread.join();
        if (unmap_thread.joinable()) unmap_thread.join(); /* K-19c: async munmap finishes before destroy returns. */
        pending_unmap.reset(); /* Sync unmap if engine destroyed before Step 2. */
        /* P1 teardown order: drain & destroy the async upload stream BEFORE freeing weight_allocs,
         * so any in-flight H2D copy completes while mf.data is still mapped (delete eng runs inside
         * the try-block before MappedFile unmaps). */
        if (upload_stream) { (void)cudaStreamSynchronize(upload_stream); (void)cudaStreamDestroy(upload_stream); upload_stream = nullptr; }
        invalidate_graph();
        if (graph_internal_stream) {
            (void)cudaStreamSynchronize(graph_internal_stream);
            (void)cudaStreamDestroy(graph_internal_stream);
            graph_internal_stream = nullptr;
        }
        if (graph_sync_ev) {
            (void)cudaEventDestroy(graph_sync_ev);
            graph_sync_ev = nullptr;
        }
        streamer.destroy(); /* Drains h2d_stream_ before pinned host blocks are released! */
        clear_ref_kv();
        clear_f3_refs();
        clear_nag();
        clear_concept();
        clear_eraser();
        free_dype();
        img_streamed.clear();
        img_cond_streamed.clear();
        txt_streamed.clear();
        single_streamed.clear();
        f2_double_streamed.clear();
        f2_single_streamed.clear();
        free_scratch();
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        for (int i = 0; i < 3; ++i) {
            cf(d_temb[i]);
            if (h_temb_pinned[i]) { cudaFreeHost(h_temb_pinned[i]); h_temb_pinned[i] = nullptr; }
        }
        cf(d_sol_tau);
        if (h_sol_tau_pinned) {
            if (h_sol_tau_is_pinned) cudaFreeHost(h_sol_tau_pinned);
            else std::free(h_sol_tau_pinned);
            h_sol_tau_pinned = nullptr;
            h_sol_tau_is_pinned = false;
        }
        cf(d_w_unpack);
        cf(d_vec_tmp); cf(d_vec_img); cf(d_vec_zero); cf(d_vec_tgt);
        cf(d_mod_ei); cf(d_mod_ec); cf(d_mod_et); cf(d_mod_si); cf(d_mod_sc); cf(d_mod_st); cf(d_mod_fin);
        cf(lt_ws);
        for (void* p : weight_allocs) cudaFree(p);
        weight_allocs.clear();
        if (lt) { cublasLtDestroy(lt); lt = nullptr; }
    }
};

extern "C" {

FDIT_API int32_t fdit_flux3_create(const char* safetensors_path, FditFlux3Engine** out_engine) {
    if (!safetensors_path || !out_engine) return -1;
    *out_engine = nullptr;

    FditFlux3Engine* eng = nullptr;
    auto mf_ptr = std::unique_ptr<MappedFile>(new (std::nothrow) MappedFile()); /* K-10b fix2: outside try so mf outlives `delete eng` in catch(...); happy path hands ownership to unmap_thread. */
    if (!mf_ptr) return -4;
    MappedFile& mf = *mf_ptr;
#ifdef _WIN32
    const bool use_win_pread = !env_flag_enabled("FDIT_WIN_MMAP_LOAD");
    fdit::WinFileReader win_rf;
    std::vector<WinDevUpload> win_dev_uploads;
    std::vector<WinHostRead> win_host_reads;
#endif
    try {
        auto t0 = std::chrono::steady_clock::now();
        uint64_t data_base = 0;
        std::unordered_map<std::string, StTensorInfo> hdr;
        size_t file_size = 0;
#ifdef _WIN32
        if (use_win_pread) {
            if (!win_rf.open_ro(safetensors_path)) return -2;
            if (!win_rf.parse_header(data_base, hdr)) return -3;
            file_size = win_rf.size;
        } else {
            if (!mf.open_ro(safetensors_path)) return -2;
            if (!parse_safetensors_header(mf.data, mf.size, data_base, hdr)) return -3;
            file_size = mf.size;
        }
#else
        if (!mf.open_ro(safetensors_path)) return -2;
        if (!parse_safetensors_header(mf.data, mf.size, data_base, hdr)) return -3;
        file_size = mf.size;
#endif

        /* ComfyUI single-file exports (Flux2-Klein-9B-True-V3-INT8-ConvRot.safetensors et al.) prefix every
         * tensor with "model.diffusion_model." and name QK-norm gains *.norm.{query,key}_norm.weight instead
         * of *.scale. Insert non-destructive alias entries right after header parsing (covers BOTH the _WIN32
         * win_rf.parse_header and POSIX parse_safetensors_header paths) so every loader below finds them. */
        comfyui_normalize_hdr(hdr);

        eng = new (std::nothrow) FditFlux3Engine();
        if (!eng) return -4;
        if (cublasLtCreate(&eng->lt) != CUBLAS_STATUS_SUCCESS) { delete eng; return -4; }
        if (cudaMalloc(&eng->lt_ws, eng->lt_ws_bytes) != cudaSuccess) { delete eng; return -5; }

        /* Phase K-12d: one-time overlapped cuBLASLt BF16 warmup on a side thread so the ~66-75 ms lazy
         * cubin/heuristic init hides behind the PCIe weight upload. Best-effort: any failure resets the
         * per-device guard bit and is completely harmless. eng->lt / eng->lt_ws are read-only here (used
         * only in fdit_flux3_forward), so no data race with the upload loop. */
        if (!env_flag_enabled("FDIT_NO_LT_WARMUP") && eng->lt_ws_bytes >= (2ULL << 20)) {
            int dev_id = -1;
            const bool got_dev = (cudaGetDevice(&dev_id) == cudaSuccess && dev_id >= 0 && dev_id < 64);
            const uint64_t bit = got_dev ? (1ULL << dev_id) : 0ULL;
            if (bit) {
                if ((g_lt_warmed_mask.fetch_or(bit, std::memory_order_acq_rel) & bit) == 0ULL) {
                    cublasLtHandle_t lt_h = eng->lt;
                    uint8_t* ws_base = static_cast<uint8_t*>(eng->lt_ws);
                    const size_t ws_cap = static_cast<size_t>(eng->lt_ws_bytes);
                    try {
                        eng->lt_warmup_thread = std::thread([lt_h, ws_base, ws_cap, dev_id, bit]() {
                            bool ok = false;
                            try {
                                if (cudaSetDevice(dev_id) == cudaSuccess) {
                                    cudaStream_t wst = nullptr;
                                    if (cudaStreamCreateWithFlags(&wst, cudaStreamNonBlocking) == cudaSuccess) {
                                        /* Zero once: covers max(off_ws) = 256K+256K+512K+4K = 1028 KiB with margin. */
                                        cudaError_t em = cudaMemsetAsync(ws_base, 0, (ws_cap >= (10ULL << 20)) ? (1280u << 10) : 4096u, wst);
                                        cudaError_t eg = fdit_bf16_gemm_bf16(lt_h, ws_base, ws_base + 1024u, ws_base + 2048u,
                                                                             ws_base + 4096u, (1ULL << 20), 1, 16, 16, wst);
                                        bool warmed_vae = false;
                                        if (em == cudaSuccess && eg == cudaSuccess) {
                                            /* Phase K-14b: extra BF16->F32 / EPILOGUE_BIAS / PV variants when we have >=10 MiB. */
                                            if (ws_cap >= (10ULL << 20)) {
                                                /* Phase K-14b / K-18b: warm only the active arch's VAE variants so
                                                 * lt_warmup_thread finishes well inside the ~455 ms PCIe upload (+0 ms LOAD!). */
                                                bool w0 = warm_cublaslt_bf16_variant(lt_h, ws_base, ws_cap, 256, 128, 128, false, false, true, wst);
                                                int cc_maj = 0, cc_min = 0;
                                                const bool fp16_arch =
                                                    cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, dev_id) == cudaSuccess &&
                                                    cudaDeviceGetAttribute(&cc_min, cudaDevAttrComputeCapabilityMinor, dev_id) == cudaSuccess &&
                                                    ((cc_maj == 8 && cc_min >= 6) || cc_maj >= 12);
                                                if (fp16_arch) {
                                                    bool f0 = warm_cublaslt_bf16_variant(lt_h, ws_base, ws_cap, 256, 128, 128, false, false, false, wst, /*fp16_c16f=*/true);
                                                    warmed_vae = w0 && f0;
                                                } else {
                                                    bool w1 = warm_cublaslt_bf16_variant(lt_h, ws_base, ws_cap, 256, 256, 512, true, false, false, wst);
                                                    bool w2 = warm_cublaslt_bf16_variant(lt_h, ws_base, ws_cap, 256, 512, 256, true, true, false, wst);
                                                    warmed_vae = w0 && w1 && w2;
                                                }
                                                (void)cudaGetLastError(); /* clear non-fatal heuristic errors */
                                            }
                                        }
                                        cudaError_t es = cudaStreamSynchronize(wst); /* unconditional: drain before destroy */
                                        if (em == cudaSuccess && eg == cudaSuccess && es == cudaSuccess) {
                                            ok = true;
                                            if (warmed_vae) fdit_detail::vae_mark_lt_warmed(dev_id);
                                        }
                                        cudaStreamDestroy(wst);
                                    }
                                }
                            } catch (...) {}
                            if (!ok) g_lt_warmed_mask.fetch_and(~bit, std::memory_order_release);
                        });
                    } catch (...) {
                        g_lt_warmed_mask.fetch_and(~bit, std::memory_order_release); /* thread spawn failed */
                    }
                }
            }
        }

        /* Phase K-10b fix1: async H2D upload stream lives on the engine so ~FditFlux3Engine always
         * drains it BEFORE cudaFree(weight_allocs) on ANY error path (delete eng runs while mf is alive). */
        if (cudaStreamCreateWithFlags(&eng->upload_stream, cudaStreamNonBlocking) != cudaSuccess) {
            eng->upload_stream = nullptr; /* fall back to synchronous copies */
        }

        const bool no_weight_arena = env_flag_enabled("FDIT_NO_WEIGHT_ARENA");
        WeightArena arena(eng->weight_allocs);
        /* K-10b fix2: init stream_active/total_hint NOW so early tensors (emb_in_img/txt, time_in)
         * respect FDIT_STREAM_BLOCKS before the header-derived hint is known. */
        {
            const int32_t stream_mode_early = env_int_value("FDIT_STREAM_BLOCKS", 0);
            arena.stream_active = (stream_mode_early != 0);
            arena.total_hint = (stream_mode_early != 0) ? 0u : 0u; /* 0 = unknown -> full slab cap */
        }
        const uintptr_t mf_lo = reinterpret_cast<uintptr_t>(mf.data);
        const uintptr_t mf_hi = mf_lo + static_cast<uintptr_t>(mf.size);

        auto arena_upload = [&](const void* src, size_t nbytes, void** dst_out) -> bool {
            void* d = nullptr;
            if (no_weight_arena) {
                /* Escape hatch for clean A/B benchmarking: direct per-tensor malloc + sync copy. */
                if (cudaMalloc(&d, nbytes == 0 ? 256u : nbytes) != cudaSuccess) return false;
                if (nbytes > 0 && cudaMemcpy(d, src, nbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                    cudaFree(d);
                    return false;
                }
                eng->weight_allocs.push_back(d); /* P0 leak fix: track for destructor cudaFree! */
            } else {
                d = arena.alloc(nbytes);
                if (!d) return false;
                const uintptr_t lo = reinterpret_cast<uintptr_t>(src);
                const uintptr_t hi = lo + static_cast<uintptr_t>(nbytes); /* overflow-safe: hi>=lo */
                const bool in_mf = (lo >= mf_lo) && (hi >= lo) && (hi <= mf_hi); /* mmap alive until create returns! */
                if (nbytes == 0) {
                    /* Zero-byte tensor: skip both memcpy paths entirely. */
                } else if (in_mf && eng->upload_stream) {
                    if (cudaMemcpyAsync(d, src, nbytes, cudaMemcpyHostToDevice, eng->upload_stream) != cudaSuccess) return false;
                } else {
                    /* Temp host buffer (stack / std::vector): synchronous copy so it is never read
                     * after going out of scope. */
                    if (cudaMemcpy(d, src, nbytes, cudaMemcpyHostToDevice) != cudaSuccess) return false;
                }
            }
            eng->weights_bytes += nbytes; /* preserve exact tensor-byte reporting */
            *dst_out = d;
            return true;
        };

        auto arena_upload_span = [&](uint64_t rel_off, size_t nbytes, void** dst_out) -> bool {
#ifdef _WIN32
            if (use_win_pread) {
                void* d = nullptr;
                if (no_weight_arena) {
                    if (cudaMalloc(&d, nbytes == 0 ? 256u : nbytes) != cudaSuccess) return false;
                    eng->weight_allocs.push_back(d);
                } else {
                    d = arena.alloc(nbytes);
                    if (!d) return false;
                }
                if (nbytes > 0u) {
                    win_dev_uploads.push_back(WinDevUpload{data_base + rel_off, d, nbytes});
                }
                eng->weights_bytes += nbytes;
                *dst_out = d;
                return true;
            }
#endif
            return arena_upload(mf.data + data_base + rel_off, nbytes, dst_out);
        };

        /* Read an exact tensor span into a host buffer: _WIN32 win_rf.pread_exact when pread mode is active,
         * otherwise direct mmap access (mf is alive for the whole create call). Header parsing already bounded
         * begin/end within [data_base, file_size], so nb == end-begin is always in range. */
        auto read_span = [&](const StTensorInfo& ti, void* dst, uint64_t nb) -> bool {
#ifdef _WIN32
            if (use_win_pread) return win_rf.pread_exact(data_base + ti.begin, dst, static_cast<size_t>(nb));
#endif
            memcpy(dst, mf.data + data_base + ti.begin, static_cast<size_t>(nb));
            return true;
        };

        auto valid_dim = [](int64_t d, int64_t max_d = 1LL << 20) -> bool {
            return d > 0 && d <= max_d;
        };

        auto load_bf16 = [&](const std::string& key, Bf16Linear& dst,
                             int32_t exp_out = -1, int32_t exp_in = -1) -> bool {
            auto it = hdr.find(key);
            if (it == hdr.end() || it->second.shape.size() != 2) return false;
            int64_t s0 = it->second.shape[0], s1 = it->second.shape[1];
            if (!valid_dim(s0) || !valid_dim(s1)) return false;
            dst.out_f = static_cast<int32_t>(s0);
            dst.in_f  = static_cast<int32_t>(s1);
            if ((exp_out > 0 && dst.out_f != exp_out) || (exp_in > 0 && dst.in_f != exp_in)) return false;
            if (it->second.dtype == "I8") {
                /* ComfyUI INT8 export fallback (Flux2-Klein-9B-True-V3-INT8-ConvRot): dequantize I8 * per-row
                 * F32 weight_scale on host (+ optional Regular Radix-4 FWHT-256 un-rotation when stem+
                 * ".comfy_quant" says convrot=true with group_size=256 and in_f%256==0), convert to BF16 with
                 * IEEE-754 RNE and upload through arena_upload's synchronous host-buffer branch. Invalid or
                 * truncated metadata buffers are rejected safely (false) instead of guessing. */
                const std::string stem = (key.size() >= 7 && key.compare(key.size() - 7, 7, ".weight") == 0)
                                             ? key.substr(0, key.size() - 7) : key;
                auto isc = hdr.find(stem + ".weight_scale");
                if (isc == hdr.end() || isc->second.dtype != "F32") return false;
                const uint64_t n_out = static_cast<uint64_t>(s0);
                const uint64_t nb_sc = isc->second.end - isc->second.begin;
                const bool rowwise = (nb_sc == n_out * 4ULL); /* per-row [out_f,1]/[out_f] ... */
                if (!rowwise && nb_sc != 4ULL) return false;   /* ... or scalar broadcast */

                bool convrot = false;
                auto icq = hdr.find(stem + ".comfy_quant");
                if (icq != hdr.end()) {
                    if (icq->second.dtype != "U8") return false;
                    const uint64_t nbq = icq->second.end - icq->second.begin;
                    if (nbq == 0ULL || nbq > 4096ULL) return false; /* JSON metadata is tiny; reject absurd/truncated buffers */
                    std::vector<uint8_t> cq(static_cast<size_t>(nbq));
                    if (!read_span(icq->second, cq.data(), nbq)) return false;
                    bool cq_convrot = false;
                    int32_t cq_gsize = 256;
                    if (!parse_comfy_quant_flags(cq.data(), cq.size(), cq_convrot, cq_gsize)) return false;
                    convrot = cq_convrot;
                    if (convrot && (cq_gsize != 256 || (s1 % 256) != 0)) return false; /* cannot un-rotate exactly */
                }

                const uint64_t nb_w = it->second.end - it->second.begin;
                if (nb_w != n_out * static_cast<uint64_t>(s1)) return false; /* I8 = 1 byte/elem */
                std::vector<int8_t> w_i8(static_cast<size_t>(nb_w));
                if (!read_span(it->second, w_i8.data(), nb_w)) return false;
                std::vector<float> sc(rowwise ? static_cast<size_t>(n_out) : 1u);
                if (!read_span(isc->second, sc.data(), nb_sc)) return false;
                for (float v : sc) { if (!std::isfinite(v)) return false; }

                const size_t R = static_cast<size_t>(n_out);
                const size_t Kc = static_cast<size_t>(s1);
                std::vector<float> f32(R * Kc);
                for (size_t r = 0; r < R; ++r) {
                    const float sr = rowwise ? sc[r] : sc[0];
                    const int8_t* wr = w_i8.data() + r * Kc;
                    float* fr = f32.data() + r * Kc;
                    for (size_t c = 0; c < Kc; ++c) fr[c] = static_cast<float>(wr[c]) * sr;
                }
                if (convrot) fwht_regular_radix4_rows_cpu(f32.data(), static_cast<int64_t>(R), s1, 256);

                std::vector<uint16_t> bf16(f32.size());
                for (size_t i = 0; i < f32.size(); ++i) bf16[i] = f32_to_bf16_rne_bits(f32[i]);

                void* dw = nullptr;
                if (!arena_upload(bf16.data(), bf16.size() * sizeof(uint16_t), &dw)) return false; /* sync host-buffer branch! */
                dst.w = dw;
                eng->bf16_count++;
                return true;
            }
            if (it->second.dtype != "BF16") return false;
            uint64_t nb = it->second.end - it->second.begin;
            uint64_t exp_nb = static_cast<uint64_t>(s0) * static_cast<uint64_t>(s1) * 2ULL;
            if (nb != exp_nb) return false;
            if (!arena_upload_span(it->second.begin, static_cast<size_t>(nb), &dst.w))
                return false;
            eng->bf16_count++;
            return true;
        };

        BlockPacker* cur_packer = nullptr;
        std::vector<PendingDevNibbleSwap> pending_dev_swaps;
        auto upload_or_stage_span = [&](uint64_t rel_off, size_t nbytes, void** dst_out, bool nibble_swap = false) -> bool {
            if (cur_packer) {
                size_t off = 0;
#ifdef _WIN32
                if (use_win_pread) {
                    if (!cur_packer->add_file_off(data_base + rel_off, nbytes, off, nibble_swap)) return false;
                    *dst_out = reinterpret_cast<void*>(static_cast<uintptr_t>(off));
                    return true;
                }
#endif
                if (!cur_packer->add(mf.data + data_base + rel_off, nbytes, off, nibble_swap)) return false;
                *dst_out = reinterpret_cast<void*>(static_cast<uintptr_t>(off));
                return true;
            }
            if (!arena_upload_span(rel_off, nbytes, dst_out)) return false;
            if (nibble_swap && nbytes > 0u) {
                pending_dev_swaps.push_back(PendingDevNibbleSwap{*dst_out, nbytes});
            }
            return true;
        };

        auto load_vec_bf16 = [&](const std::string& key, int32_t expected_len, void** dst) -> bool {
            auto it = hdr.find(key);
            if (it == hdr.end() || it->second.dtype != "BF16") return false;
            uint64_t nb = it->second.end - it->second.begin;
            if (nb != static_cast<uint64_t>(expected_len) * 2ULL) return false;
            return upload_or_stage_span(it->second.begin, static_cast<size_t>(nb), dst);
        };

        bool nvfp4_unsupported = false;
        auto load_i8 = [&](const std::string& stem, I8Linear& dst,
                           int32_t exp_out = -1, int32_t exp_in = -1,
                           bool track_unpack = true) -> bool {
            /* Check native sm_120 NVFP4 (W4A4 E2M1 + swizzled UE4M3 g16 + optional SmoothQuant) first! */
            auto iq4 = hdr.find(stem + ".qdata_nvfp4");
            if (iq4 != hdr.end()) {
                if (fdit_nvfp4_is_supported() == 0) { nvfp4_unsupported = true; return false; }
                auto ibs = hdr.find(stem + ".bscale_nvfp4");
                auto its = hdr.find(stem + ".tscale_nvfp4");
                if (ibs == hdr.end() || its == hdr.end()) return false;
                if (iq4->second.dtype != "U8" || (ibs->second.dtype != "U8" && ibs->second.dtype != "F8_E4M3") ||
                    its->second.dtype != "F32") return false;
                if (iq4->second.shape.size() != 2) return false;
                int64_t s0 = iq4->second.shape[0], s1 = iq4->second.shape[1];
                if (!valid_dim(s0) || !valid_dim(s1) || (s0 & 15) != 0) return false;
                int64_t in_f64 = s1 * 2LL;
                if (!valid_dim(in_f64) || (in_f64 & 63) != 0) return false;
                const int32_t out_f = static_cast<int32_t>(s0);
                const int32_t in_f  = static_cast<int32_t>(in_f64);
                if (exp_out > 0 && out_f != exp_out) return false;
                if (exp_in > 0 && in_f != exp_in) return false;
                size_t exp_bs = fdit_nvfp4_bscale_bytes(out_f, in_f);
                if (exp_bs == 0u) return false;
                uint64_t nbq = iq4->second.end - iq4->second.begin;
                uint64_t nbb = ibs->second.end - ibs->second.begin;
                uint64_t nbt = its->second.end - its->second.begin;
                if (nbq != static_cast<uint64_t>(s0) * static_cast<uint64_t>(s1)) return false;
                if (nbb != static_cast<uint64_t>(exp_bs)) return false;
                if (nbt != sizeof(float)) return false;
                float ts_val = 0.0f;
#ifdef _WIN32
                if (use_win_pread) {
                    if (!win_rf.pread_exact(data_base + its->second.begin, &ts_val, sizeof(float))) return false;
                } else
#endif
                {
                    memcpy(&ts_val, mf.data + data_base + its->second.begin, sizeof(float));
                }
                if (!isfinite(ts_val) || ts_val < 0.0f) return false;

                void *dw = nullptr, *dbs = nullptr, *dsm = nullptr;
                if (!upload_or_stage_span(iq4->second.begin, static_cast<size_t>(nbq), &dw)) return false;
                if (!upload_or_stage_span(ibs->second.begin, static_cast<size_t>(nbb), &dbs)) return false;
                auto ism = hdr.find(stem + ".smooth_inv");
                if (ism != hdr.end()) {
                    if (ism->second.dtype != "BF16") return false;
                    uint64_t nbsm = ism->second.end - ism->second.begin;
                    if (nbsm != static_cast<uint64_t>(in_f) * 2ULL) return false;
                    if (!upload_or_stage_span(ism->second.begin, static_cast<size_t>(nbsm), &dsm)) return false;
                }
                dst.kind = QuantKind::kNvfp4;
                dst.w = static_cast<int8_t*>(dw);
                dst.s_rel = static_cast<uint8_t*>(dbs);
                dst.scale = nullptr;
                dst.codebook = nullptr;
                dst.smooth_inv = dsm;
                dst.tscale = ts_val;
                dst.out_f = out_f;
                dst.in_f = in_f;
                dst.nv_slot = eng->nvfp4_count;
                eng->nvfp4_count++;
                return true;
            }

            auto iw = hdr.find(stem + ".weight");
            if (iw == hdr.end() || iw->second.shape.size() != 2) return false;
            int64_t s0 = iw->second.shape[0], s1 = iw->second.shape[1];
            if (!valid_dim(s0) || !valid_dim(s1)) return false;
            const int32_t out_f = static_cast<int32_t>(s0);
            if (exp_out > 0 && out_f != exp_out) return false;

            /* Direct BFL / ComfyUI NVFP4 format (flux2-dev-nvfp4[-mixed].safetensors):
             *   - weight: U8 [N, K/2] packed E2M1 (hi_first -> nibble-swapped to cuBLASLt lo_first on load!)
             *   - weight_scale: F8_E4M3 [N, K/16] already in cuBLASLt 32x4x4 swizzled layout
             *   - weight_scale_2: F32 scalar global tensor scale (amax / 2688.0) */
            auto iws2 = hdr.find(stem + ".weight_scale_2");
            if (iw->second.dtype == "U8" && iws2 != hdr.end()) {
                if (fdit_nvfp4_is_supported() == 0) { nvfp4_unsupported = true; return false; }
                auto iws = hdr.find(stem + ".weight_scale");
                if (iws == hdr.end()) return false;
                if ((iws->second.dtype != "U8" && iws->second.dtype != "F8_E4M3") || iws2->second.dtype != "F32")
                    return false;
                if ((s0 & 15) != 0) return false;
                int64_t in_f64 = s1 * 2LL;
                if (!valid_dim(in_f64) || (in_f64 & 63) != 0) return false;
                const int32_t in_f = static_cast<int32_t>(in_f64);
                if (exp_in > 0 && in_f != exp_in) return false;
                size_t exp_bs = fdit_nvfp4_bscale_bytes(out_f, in_f);
                if (exp_bs == 0u) return false;
                uint64_t nbq = iw->second.end - iw->second.begin;
                uint64_t nbb = iws->second.end - iws->second.begin;
                uint64_t nbt = iws2->second.end - iws2->second.begin;
                if (nbq != static_cast<uint64_t>(s0) * static_cast<uint64_t>(s1)) return false;
                if (nbb != static_cast<uint64_t>(exp_bs)) return false;
                if (nbt != sizeof(float)) return false;
                float ts_val = 0.0f;
                if (!read_span(iws2->second, &ts_val, sizeof(float))) return false;
                if (!isfinite(ts_val) || ts_val < 0.0f) return false;
                void *dw = nullptr, *dbs = nullptr;
                if (!upload_or_stage_span(iw->second.begin, static_cast<size_t>(nbq), &dw, /*nibble_swap=*/true))
                    return false;
                if (!upload_or_stage_span(iws->second.begin, static_cast<size_t>(nbb), &dbs, /*nibble_swap=*/false))
                    return false;
                dst.kind = QuantKind::kNvfp4;
                dst.w = static_cast<int8_t*>(dw);
                dst.s_rel = static_cast<uint8_t*>(dbs);
                dst.scale = nullptr;
                dst.codebook = nullptr;
                dst.smooth_inv = nullptr;
                dst.tscale = ts_val;
                dst.out_f = out_f;
                dst.in_f = in_f;
                dst.nv_slot = eng->nvfp4_count;
                eng->nvfp4_count++;
                return true;
            }

            /* Lossless Mixed-BF16 projection inside transformer blocks (e.g. flux2-dev-nvfp4-mixed attention). */
            if (iw->second.dtype == "BF16") {
                const int32_t in_f = static_cast<int32_t>(s1);
                if (exp_in > 0 && in_f != exp_in) return false;
                uint64_t nbw = iw->second.end - iw->second.begin;
                if (nbw != static_cast<uint64_t>(s0) * static_cast<uint64_t>(s1) * 2ULL) return false;
                void* dw = nullptr;
                if (!upload_or_stage_span(iw->second.begin, static_cast<size_t>(nbw), &dw, /*nibble_swap=*/false))
                    return false;
                dst.kind = QuantKind::kBf16;
                dst.w = static_cast<int8_t*>(dw);
                dst.scale = nullptr;
                dst.s_rel = nullptr;
                dst.codebook = nullptr;
                dst.smooth_inv = nullptr;
                dst.tscale = 1.0f;
                dst.out_f = out_f;
                dst.in_f = in_f;
                dst.nv_slot = -1;
                eng->bf16_count++;
                return true;
            }

            auto is_rel = hdr.find(stem + ".weight_s_rel");
            auto is_ch  = hdr.find(stem + ".weight_s_channel");
            if (is_rel != hdr.end() && is_ch != hdr.end()) {
                /* Packed grouped W4A8 (4-bit Lloyd-Max) or W6A8 (6-bit uniform) with FP8 E4M3FN group-16 scales */
                if (iw->second.dtype != "I8" && iw->second.dtype != "U8") return false;
                if (is_rel->second.dtype != "U8" && is_rel->second.dtype != "F8_E4M3") return false;
                if (is_ch->second.dtype != "F32" || is_rel->second.shape.size() != 2) return false;
                int64_t sr0 = is_rel->second.shape[0], sr1 = is_rel->second.shape[1];
                if (sr0 != s0 || !valid_dim(sr1, (1LL << 20) / 16)) return false;
                int64_t in_f64 = sr1 * 16LL;
                if (!valid_dim(in_f64) || (in_f64 % 256) != 0) return false;
                const int32_t in_f = static_cast<int32_t>(in_f64);
                if (exp_in > 0 && in_f != exp_in) return false;

                QuantKind qk;
                if (s1 * 2LL == in_f64) {
                    qk = QuantKind::kW4A8;
                } else if (s1 * 4LL == in_f64 * 3LL) {
                    qk = QuantKind::kW6A8;
                } else {
                    return false;
                }
                uint64_t nbw = iw->second.end - iw->second.begin;
                uint64_t nbr = is_rel->second.end - is_rel->second.begin;
                uint64_t nbc = is_ch->second.end - is_ch->second.begin;
                if (nbw != static_cast<uint64_t>(s0) * static_cast<uint64_t>(s1)) return false;
                if (nbr != static_cast<uint64_t>(sr0) * static_cast<uint64_t>(sr1)) return false;
                if (nbc != static_cast<uint64_t>(out_f) * sizeof(float)) return false;

                void *dw = nullptr, *dr = nullptr, *dc = nullptr, *dcb = nullptr;
                if (!upload_or_stage_span(iw->second.begin, static_cast<size_t>(nbw), &dw)) return false;
                if (!upload_or_stage_span(is_rel->second.begin, static_cast<size_t>(nbr), &dr)) return false;
                if (!upload_or_stage_span(is_ch->second.begin, static_cast<size_t>(nbc), &dc)) return false;

                if (qk == QuantKind::kW4A8) {
                    auto icb = hdr.find(stem + ".weight_codebook");
                    if (icb != hdr.end()) {
                        if (icb->second.dtype != "F32") return false;
                        uint64_t nbcb = icb->second.end - icb->second.begin;
                        if (nbcb != 16ULL * sizeof(float)) return false;
                        if (!upload_or_stage_span(icb->second.begin, static_cast<size_t>(nbcb), &dcb)) return false;
                    }
                    eng->w4a8_count++;
                } else {
                    eng->w6a8_count++;
                }

                dst.kind = qk;
                dst.w = static_cast<int8_t*>(dw);
                dst.s_rel = static_cast<uint8_t*>(dr);
                dst.scale = static_cast<float*>(dc);
                dst.codebook = static_cast<float*>(dcb);
                dst.out_f = out_f;
                dst.in_f = in_f;
                if ((out_f & 127) != 0 || (in_f & 63) != 0) eng->all_packed_fuseable = false;
                if (track_unpack) {
                    size_t need_unpack = static_cast<size_t>(out_f) * static_cast<size_t>(in_f);
                    if (need_unpack > eng->max_packed_unpack_bytes) eng->max_packed_unpack_bytes = need_unpack;
                }
                return true;
            }

            /* Standard ConvRot INT8 per-row scaled linear */
            auto is = hdr.find(stem + ".weight_scale");
            if (is == hdr.end() || iw->second.dtype != "I8" || is->second.dtype != "F32") return false;
            if ((s1 % 256) != 0) return false;
            const int32_t in_f = static_cast<int32_t>(s1);
            if (exp_in > 0 && in_f != exp_in) return false;
            uint64_t nbw = iw->second.end - iw->second.begin;
            uint64_t nbs = is->second.end - is->second.begin;
            if (nbw != static_cast<uint64_t>(s0) * static_cast<uint64_t>(s1)) return false;
            if (nbs != static_cast<uint64_t>(out_f) * sizeof(float)) return false;
            void *dw = nullptr, *ds = nullptr;
            if (!upload_or_stage_span(iw->second.begin, static_cast<size_t>(nbw), &dw))
                return false;
            if (!upload_or_stage_span(is->second.begin, static_cast<size_t>(nbs), &ds))
                return false;
            dst.kind = QuantKind::kInt8;
            dst.w = static_cast<int8_t*>(dw);
            dst.scale = static_cast<float*>(ds);
            dst.s_rel = nullptr;
            dst.codebook = nullptr;
            dst.out_f = out_f;
            dst.in_f = in_f;
            eng->i8_count++;
            return true;
        };

        const int32_t stream_mode = env_int_value("FDIT_STREAM_BLOCKS", 0);
        const int32_t env_res_single = env_int_value("FDIT_RESIDENT_BLOCKS", -1);
        eng->stream_sync_mode = env_flag_enabled("FDIT_STREAM_SYNC");
        /* K-10b fix1: cap final slab by remaining hint; force 64 MiB slabs when streaming. */
        arena.stream_active = (stream_mode != 0);
        arena.total_hint = (stream_mode != 0) ? 0 : (file_size > data_base ? static_cast<size_t>(file_size - data_base) : 0);

        const bool is_flux2 = (hdr.find("double_stream_modulation_img.lin.weight") != hdr.end());

#ifdef _WIN32
        /* W-1: Pre-compute exact 256-byte-aligned resident VRAM bytes for loaded model tensors
         * (excluding 4-byte *.tscale_nvfp4 CPU scalars and unused checkpoint tensors such as
         * image_cond / comfy_quant) and reserve 1 contiguous VRAM slab on Windows WDDM. */
        if (!no_weight_arena && !arena.stream_active && env_res_single < 0 &&
            !env_flag_enabled("FDIT_NO_SINGLE_SLAB")) {
            const uint64_t payload_bytes = (file_size > data_base) ? static_cast<uint64_t>(file_size - data_base) : 0ULL;
            uint64_t raw_sum = 0ULL;
            size_t exact_bytes = 0u;
            auto add_exact_key_native = [&](const std::string& key) -> bool {
                auto it = hdr.find(key);
                if (it == hdr.end()) return false;
                const uint64_t nb = it->second.end - it->second.begin;
                if (nb > payload_bytes || raw_sum > payload_bytes - nb) return false;
                raw_sum += nb;
                if (nb > static_cast<uint64_t>(SIZE_MAX - 255u)) return false;
                const size_t aln = (nb == 0ULL) ? 256u : ((static_cast<size_t>(nb) + 255u) & ~size_t(255u));
                if (aln > SIZE_MAX - exact_bytes) return false;
                exact_bytes += aln;
                return true;
            };
            auto add_exact_opt_native = [&](const std::string& key) -> bool {
                return (hdr.find(key) == hdr.end()) ? true : add_exact_key_native(key);
            };
            /* ComfyUI INT8 exports store BF16-target tensors (final_layer.*, modulation / time / patch-input
             * linears loaded via load_bf16) as I8: they are dequantized to BF16 on host, so the GPU upload is
             * 2*s0*s1 bytes — NOT the raw I8 s0*s1 file bytes. Quantized block tensors keep their native layout
             * and are accounted via *_native inside add_exact_i8 below (zero change for existing checkpoints). */
            auto add_exact_key = [&](const std::string& key) -> bool {
                auto it = hdr.find(key);
                if (it == hdr.end()) return false;
                const uint64_t nb = it->second.end - it->second.begin;
                if (nb > payload_bytes || raw_sum > payload_bytes - nb) return false;
                raw_sum += nb; /* payload sanity guard stays file-bytes based */
                uint64_t up = nb;
                if (it->second.dtype == "I8" && it->second.shape.size() == 2 &&
                    valid_dim(it->second.shape[0]) && valid_dim(it->second.shape[1])) {
                    up = 2ULL * static_cast<uint64_t>(it->second.shape[0]) * static_cast<uint64_t>(it->second.shape[1]);
                }
                if (up > static_cast<uint64_t>(SIZE_MAX - 255u)) return false;
                const size_t aln = (up == 0ULL) ? 256u : ((static_cast<size_t>(up) + 255u) & ~size_t(255u));
                if (aln > SIZE_MAX - exact_bytes) return false;
                exact_bytes += aln;
                return true;
            };
            auto add_exact_i8 = [&](const std::string& stem) -> bool {
                if (hdr.find(stem + ".qdata_nvfp4") != hdr.end()) {
                    if (fdit_nvfp4_is_supported() == 0) return false;
                    return add_exact_key_native(stem + ".qdata_nvfp4") &&
                           add_exact_key_native(stem + ".bscale_nvfp4") &&
                           add_exact_opt_native(stem + ".smooth_inv");
                }
                if (hdr.find(stem + ".weight_s_rel") != hdr.end() &&
                    hdr.find(stem + ".weight_s_channel") != hdr.end()) {
                    return add_exact_key_native(stem + ".weight") &&
                           add_exact_key_native(stem + ".weight_s_rel") &&
                           add_exact_key_native(stem + ".weight_s_channel") &&
                           add_exact_opt_native(stem + ".weight_codebook");
                }
                auto iw_pre = hdr.find(stem + ".weight");
                if (iw_pre != hdr.end() && iw_pre->second.dtype == "BF16") {
                    return add_exact_key_native(stem + ".weight");
                }
                if (iw_pre != hdr.end() && iw_pre->second.dtype == "U8" &&
                    hdr.find(stem + ".weight_scale_2") != hdr.end()) {
                    if (fdit_nvfp4_is_supported() == 0) return false;
                    return add_exact_key_native(stem + ".weight") && add_exact_key_native(stem + ".weight_scale");
                }
                return add_exact_key_native(stem + ".weight") && add_exact_key_native(stem + ".weight_scale");
            };

            bool ok_exact = (payload_bytes > 0ULL);
            if (ok_exact && is_flux2) {
                ok_exact =
                    add_exact_key("img_in.weight") &&
                    add_exact_key("txt_in.weight") &&
                    add_exact_key("time_in.in_layer.weight") &&
                    add_exact_key("time_in.out_layer.weight") &&
                    add_exact_key("double_stream_modulation_img.lin.weight") &&
                    add_exact_key("double_stream_modulation_txt.lin.weight") &&
                    add_exact_key("single_stream_modulation.lin.weight") &&
                    add_exact_key("final_layer.adaLN_modulation.1.weight") &&
                    add_exact_key("final_layer.linear.weight") &&
                    (hdr.find("guidance_in.in_layer.weight") == hdr.end() ||
                     (add_exact_key("guidance_in.in_layer.weight") &&
                      add_exact_key("guidance_in.out_layer.weight")));
                auto has_lin_pre = [&](const std::string& stem) -> bool {
                    return hdr.find(stem + ".weight") != hdr.end() || hdr.find(stem + ".qdata_nvfp4") != hdr.end();
                };
                int32_t nd_pre = 0, ns_pre = 0;
                while (nd_pre < 128 && has_lin_pre("double_blocks." + std::to_string(nd_pre) + ".img_attn.proj")) ++nd_pre;
                while (ns_pre < 128 && has_lin_pre("single_blocks." + std::to_string(ns_pre) + ".linear1")) ++ns_pre;
                ok_exact = ok_exact && (nd_pre > 0) && (ns_pre > 0);
                for (int i = 0; ok_exact && i < nd_pre; ++i) {
                    const std::string p = "double_blocks." + std::to_string(i);
                    ok_exact =
                        add_exact_i8(p + ".img_attn.qkv") && add_exact_i8(p + ".img_attn.proj") &&
                        add_exact_i8(p + ".img_mlp.0") && add_exact_i8(p + ".img_mlp.2") &&
                        add_exact_i8(p + ".txt_attn.qkv") && add_exact_i8(p + ".txt_attn.proj") &&
                        add_exact_i8(p + ".txt_mlp.0") && add_exact_i8(p + ".txt_mlp.2") &&
                        add_exact_key(p + ".img_attn.norm.query_norm.scale") &&
                        add_exact_key(p + ".img_attn.norm.key_norm.scale") &&
                        add_exact_key(p + ".txt_attn.norm.query_norm.scale") &&
                        add_exact_key(p + ".txt_attn.norm.key_norm.scale");
                }
                for (int i = 0; ok_exact && i < ns_pre; ++i) {
                    const std::string p = "single_blocks." + std::to_string(i);
                    ok_exact =
                        add_exact_i8(p + ".linear1") && add_exact_i8(p + ".linear2") &&
                        add_exact_key(p + ".norm.query_norm.scale") &&
                        add_exact_key(p + ".norm.key_norm.scale");
                }
            } else if (ok_exact) {
                ok_exact =
                    add_exact_key("emb_in.image.weight") &&
                    add_exact_key("txt_in.weight") &&
                    add_exact_key("time_in.in_layer.weight") &&
                    add_exact_key("time_in.out_layer.weight") &&
                    add_exact_key("early_stream_modulations.image.lin.weight") &&
                    add_exact_key("early_stream_modulations.txt.lin.weight") &&
                    add_exact_key("single_stream_modulations.image.lin.weight") &&
                    add_exact_key("single_stream_modulations.txt.lin.weight") &&
                    add_exact_key("final_layer.image.adaLN_modulation.1.weight") &&
                    add_exact_key("final_layer.image.linear.weight") &&
                    (hdr.find("ref_time_in.in_layer.weight") == hdr.end() ||
                     (add_exact_key("ref_time_in.in_layer.weight") &&
                      add_exact_key("ref_time_in.out_layer.weight")));
                auto add_f3_blk = [&](const std::string& p) -> bool {
                    return add_exact_i8(p + ".qkv") && add_exact_i8(p + ".mlp_in") &&
                           add_exact_i8(p + ".attn_out") && add_exact_i8(p + ".mlp_out") &&
                           add_exact_key(p + ".norm.query_norm.scale") &&
                           add_exact_key(p + ".norm.key_norm.scale");
                };
                for (int i = 0; ok_exact && i < eng->depth_early; ++i) {
                    ok_exact = add_f3_blk("content_mode_blocks.image." + std::to_string(i)) &&
                               add_f3_blk("txt_mode_blocks." + std::to_string(i));
                }
                for (int i = 0; ok_exact && i < eng->depth_single; ++i) {
                    ok_exact = add_f3_blk("single_blocks." + std::to_string(i));
                }
            }
            if (ok_exact && exact_bytes > 0u) {
                arena.total_hint = exact_bytes;
                (void)arena.reserve_single_slab(exact_bytes);
            }
        }
#endif

        /* W-5: Collect streamed block recipes first, then allocate 1 contiguous PinnedHostArena slab. */
        std::vector<PendingStreamBlock> pending_stream_blocks;
        size_t total_stream_bytes = 0u;
        size_t max_stream_blk_bytes = 0u;
        auto queue_stream_block = [&](BlockPacker& pk, fdit::PinnedHostBlock& out) -> bool {
            const size_t alloc_sz = pk.aligned_bytes();
            if (alloc_sz <= 256u) return false;
            if (alloc_sz > SIZE_MAX - total_stream_bytes) return false;
            total_stream_bytes += alloc_sz;
            if (alloc_sz > max_stream_blk_bytes) max_stream_blk_bytes = alloc_sz;
            PendingStreamBlock pb;
            pb.dst_block = &out;
            pb.slices = std::move(pk.slices);
            pb.alloc_bytes = alloc_sz;
            pending_stream_blocks.push_back(std::move(pb));
            return true;
        };
        BlockPacker packer;

        if (is_flux2) {
            eng->arch = FDIT_ARCH_FLUX2;
            if (!load_bf16("img_in.weight", eng->emb_in_img)) { delete eng; return -6; }
            eng->H = eng->emb_in_img.out_f;
            eng->in_ch = eng->emb_in_img.in_f;
            if (eng->H <= 0 || (eng->H % 256) != 0 || eng->H > 65536 || eng->in_ch <= 0 || eng->in_ch > 4096) {
                delete eng; return -6;
            }
            eng->num_heads = eng->H / 128;

            bool ok2 =
                load_bf16("txt_in.weight", eng->txt_in, eng->H, -1) &&
                load_bf16("time_in.in_layer.weight", eng->time_in_0, eng->H, 256) &&
                load_bf16("time_in.out_layer.weight", eng->time_in_1, eng->H, eng->H) &&
                load_bf16("double_stream_modulation_img.lin.weight", eng->early_mod_img, 6 * eng->H, eng->H) &&
                load_bf16("double_stream_modulation_txt.lin.weight", eng->early_mod_txt, 6 * eng->H, eng->H) &&
                load_bf16("single_stream_modulation.lin.weight", eng->single_mod_img, 3 * eng->H, eng->H) &&
                load_bf16("final_layer.adaLN_modulation.1.weight", eng->final_mod, 2 * eng->H, eng->H) &&
                load_bf16("final_layer.linear.weight", eng->final_lin, eng->in_ch, eng->H);
            if (!ok2) { delete eng; return -6; }
            eng->txt_in_dim = eng->txt_in.in_f;
            eng->flow_map = false;
            eng->has_guidance = (hdr.find("guidance_in.in_layer.weight") != hdr.end());
            if (eng->has_guidance) {
                if (!load_bf16("guidance_in.in_layer.weight", eng->guidance_in_0, eng->H, 256) ||
                    !load_bf16("guidance_in.out_layer.weight", eng->guidance_in_1, eng->H, eng->H)) {
                    delete eng;
                    return -6;
                }
            }

            /* Auto-count double_blocks & single_blocks (supports INT8/W4/W6 & NVFP4!) */
            auto has_lin = [&](const std::string& stem) -> bool {
                return hdr.find(stem + ".weight") != hdr.end() || hdr.find(stem + ".qdata_nvfp4") != hdr.end();
            };
            int32_t nd = 0, ns = 0;
            while (nd < 128 && has_lin("double_blocks." + std::to_string(nd) + ".img_attn.proj")) ++nd;
            while (ns < 128 && has_lin("single_blocks." + std::to_string(ns) + ".linear1")) ++ns;
            if (nd <= 0 || ns <= 0) { delete eng; return -8; }
            eng->depth_early = nd;
            eng->depth_single = ns;
            eng->resident_early = (stream_mode >= 2) ? 0 : nd;
            if (env_res_single >= 0) eng->resident_single = (env_res_single < ns) ? env_res_single : ns;
            else eng->resident_single = (stream_mode >= 1) ? 0 : ns;

            eng->f2_double_blocks.resize(static_cast<size_t>(eng->resident_early));
            eng->f2_single_blocks.resize(static_cast<size_t>(eng->resident_single));

            int32_t expected_mlp_h = -1;
            if (nd > 0) fdit::prefetch_tensors_by_prefix(mf, data_base, hdr, "double_blocks.0.");
            for (int i = 0; i < nd; ++i) {
                if (i + 1 < nd) {
                    fdit::prefetch_tensors_by_prefix(mf, data_base, hdr, "double_blocks." + std::to_string(i + 1) + ".");
                } else if (ns > 0) {
                    fdit::prefetch_tensors_by_prefix(mf, data_base, hdr, "single_blocks.0.");
                }
                std::string p = "double_blocks." + std::to_string(i);
                const bool do_stream = (i >= eng->resident_early);
                Flux2DoubleBlockW tmp_db{};
                Flux2DoubleBlockW& db = do_stream ? tmp_db : eng->f2_double_blocks[static_cast<size_t>(i)];
                if (do_stream) { packer.reset(); cur_packer = &packer; } else { cur_packer = nullptr; }
                bool bok =
                    load_i8(p + ".img_attn.qkv", db.img_qkv, 3 * eng->H, eng->H) &&
                    load_i8(p + ".img_attn.proj", db.img_proj, eng->H, eng->H) &&
                    load_i8(p + ".img_mlp.0", db.img_mlp0, expected_mlp_h > 0 ? 2 * expected_mlp_h : -1, eng->H);
                if (!bok) { cur_packer = nullptr; delete eng; return nvfp4_unsupported ? -11 : -8; }
                if (expected_mlp_h < 0) {
                    if ((db.img_mlp0.out_f % 512) != 0 || db.img_mlp0.out_f > 524288) { cur_packer = nullptr; delete eng; return -8; }
                    expected_mlp_h = db.img_mlp0.out_f / 2;
                }
                bok =
                    load_i8(p + ".img_mlp.2", db.img_mlp2, eng->H, expected_mlp_h) &&
                    load_i8(p + ".txt_attn.qkv", db.txt_qkv, 3 * eng->H, eng->H) &&
                    load_i8(p + ".txt_attn.proj", db.txt_proj, eng->H, eng->H) &&
                    load_i8(p + ".txt_mlp.0", db.txt_mlp0, 2 * expected_mlp_h, eng->H) &&
                    load_i8(p + ".txt_mlp.2", db.txt_mlp2, eng->H, expected_mlp_h) &&
                    load_vec_bf16(p + ".img_attn.norm.query_norm.scale", 128, &db.img_q_norm) &&
                    load_vec_bf16(p + ".img_attn.norm.key_norm.scale", 128, &db.img_k_norm) &&
                    load_vec_bf16(p + ".txt_attn.norm.query_norm.scale", 128, &db.txt_q_norm) &&
                    load_vec_bf16(p + ".txt_attn.norm.key_norm.scale", 128, &db.txt_k_norm);
                cur_packer = nullptr;
                if (!bok) { delete eng; return nvfp4_unsupported ? -11 : -8; }
                if (do_stream) {
                    Flux2DoubleOff off;
                    off.img_qkv = I8LinearOff::from_staged(db.img_qkv);
                    off.img_proj = I8LinearOff::from_staged(db.img_proj);
                    off.img_mlp0 = I8LinearOff::from_staged(db.img_mlp0);
                    off.img_mlp2 = I8LinearOff::from_staged(db.img_mlp2);
                    off.txt_qkv = I8LinearOff::from_staged(db.txt_qkv);
                    off.txt_proj = I8LinearOff::from_staged(db.txt_proj);
                    off.txt_mlp0 = I8LinearOff::from_staged(db.txt_mlp0);
                    off.txt_mlp2 = I8LinearOff::from_staged(db.txt_mlp2);
                    off.img_q_norm = staged_ptr_to_off(db.img_q_norm);
                    off.img_k_norm = staged_ptr_to_off(db.img_k_norm);
                    off.txt_q_norm = staged_ptr_to_off(db.txt_q_norm);
                    off.txt_k_norm = staged_ptr_to_off(db.txt_k_norm);
                    off.pinned.reset(new (std::nothrow) fdit::PinnedHostBlock());
                    if (!off.pinned || !queue_stream_block(packer, *off.pinned)) { delete eng; return -5; }
                    eng->f2_double_streamed.push_back(std::move(off));
                }
            }
            for (int i = 0; i < ns; ++i) {
                if (i + 1 < ns) {
                    fdit::prefetch_tensors_by_prefix(mf, data_base, hdr, "single_blocks." + std::to_string(i + 1) + ".");
                }
                std::string p = "single_blocks." + std::to_string(i);
                const bool do_stream = (i >= eng->resident_single);
                if (do_stream) { packer.reset(); cur_packer = &packer; } else { cur_packer = nullptr; }
                I8Linear lin1_full{}, lin2_w{};
                void *qn = nullptr, *kn = nullptr;
                bool sok_b =
                    load_i8(p + ".linear1", lin1_full, 3 * eng->H + 2 * expected_mlp_h, eng->H, /*track_unpack=*/false) &&
                    load_i8(p + ".linear2", lin2_w, eng->H, eng->H + expected_mlp_h) &&
                    load_vec_bf16(p + ".norm.query_norm.scale", 128, &qn) &&
                    load_vec_bf16(p + ".norm.key_norm.scale", 128, &kn);
                cur_packer = nullptr;
                if (!sok_b) { delete eng; return nvfp4_unsupported ? -11 : -9; }
                if (lin1_full.kind == QuantKind::kNvfp4 && (((3 * eng->H) & 127) != 0 || ((2 * expected_mlp_h) & 127) != 0)) {
                    delete eng; return -9;
                }
                if (do_stream) {
                    Flux2SingleOff off;
                    off.lin1_full = I8LinearOff::from_staged(lin1_full);
                    off.lin2 = I8LinearOff::from_staged(lin2_w);
                    off.q_norm = staged_ptr_to_off(qn);
                    off.k_norm = staged_ptr_to_off(kn);
                    off.pinned.reset(new (std::nothrow) fdit::PinnedHostBlock());
                    if (!off.pinned || !queue_stream_block(packer, *off.pinned)) { delete eng; return -5; }
                    eng->f2_single_streamed.push_back(std::move(off));
                } else {
                    auto& sb = eng->f2_single_blocks[static_cast<size_t>(i)];
                    sb.lin1_qkv = slice_i8_rows(lin1_full, 0, 3 * eng->H);
                    sb.lin1_mlp = slice_i8_rows(lin1_full, 3 * eng->H, 2 * expected_mlp_h);
                    sb.lin2 = lin2_w;
                    sb.q_norm = qn;
                    sb.k_norm = kn;
                }
                if (lin1_full.kind == QuantKind::kW4A8 || lin1_full.kind == QuantKind::kW6A8) {
                    if (((3 * eng->H) & 127) != 0 || ((2 * expected_mlp_h) & 127) != 0) eng->all_packed_fuseable = false;
                    size_t u_qkv = static_cast<size_t>(3 * eng->H) * static_cast<size_t>(eng->H);
                    size_t u_mlp = static_cast<size_t>(2 * expected_mlp_h) * static_cast<size_t>(eng->H);
                    size_t u_max = (u_qkv > u_mlp) ? u_qkv : u_mlp;
                    if (u_max > eng->max_packed_unpack_bytes) eng->max_packed_unpack_bytes = u_max;
                }
            }
            eng->mlp_h = expected_mlp_h;
            if (eng->mlp_h <= 0 || (eng->mlp_h % 256) != 0) { delete eng; return -9; }
        } else {
            eng->arch = FDIT_ARCH_FLUX3;
            if (!load_bf16("emb_in.image.weight", eng->emb_in_img)) { delete eng; return -6; }
            eng->H = eng->emb_in_img.out_f;
            eng->in_ch = eng->emb_in_img.in_f;
            if (eng->H <= 0 || (eng->H % 256) != 0 || eng->H > 65536 || eng->in_ch <= 0 || eng->in_ch > 4096) {
                delete eng; return -6;
            }
            eng->num_heads = eng->H / 128;

            bool ok =
                load_bf16("txt_in.weight", eng->txt_in, eng->H, -1) &&
                load_bf16("time_in.in_layer.weight", eng->time_in_0, eng->H, 256) &&
                load_bf16("time_in.out_layer.weight", eng->time_in_1, eng->H, eng->H) &&
                load_bf16("early_stream_modulations.image.lin.weight", eng->early_mod_img, 3 * eng->H, eng->H) &&
                load_bf16("early_stream_modulations.txt.lin.weight", eng->early_mod_txt, 3 * eng->H, eng->H) &&
                load_bf16("single_stream_modulations.image.lin.weight", eng->single_mod_img, 3 * eng->H, eng->H) &&
                load_bf16("single_stream_modulations.txt.lin.weight", eng->single_mod_txt, 3 * eng->H, eng->H) &&
                load_bf16("final_layer.image.adaLN_modulation.1.weight", eng->final_mod, 2 * eng->H, eng->H) &&
                load_bf16("final_layer.image.linear.weight", eng->final_lin, eng->in_ch, eng->H);
            if (!ok) { delete eng; return -6; }

            eng->txt_in_dim = eng->txt_in.in_f;
            eng->flow_map = (hdr.find("ref_time_in.in_layer.weight") != hdr.end());
            if (eng->flow_map) {
                if (!load_bf16("ref_time_in.in_layer.weight", eng->ref_time_in_0, eng->H, 256) ||
                    !load_bf16("ref_time_in.out_layer.weight", eng->ref_time_in_1, eng->H, eng->H)) {
                    delete eng; return -7;
                }
            }

            int32_t expected_mlp_h = -1;
            auto load_block = [&](const std::string& prefix, Flux3BlockW& blk) -> bool {
                if (!load_i8(prefix + ".qkv", blk.qkv, 3 * eng->H, eng->H)) return false;
                if (!load_i8(prefix + ".mlp_in", blk.mlp_in, expected_mlp_h > 0 ? 2 * expected_mlp_h : -1, eng->H)) return false;
                if (expected_mlp_h < 0) {
                    if ((blk.mlp_in.out_f % 512) != 0 || blk.mlp_in.out_f > 524288) return false;
                    expected_mlp_h = blk.mlp_in.out_f / 2;
                }
                if (blk.qkv.kind == QuantKind::kNvfp4 && blk.mlp_in.kind == QuantKind::kNvfp4) {
                    auto iq_s = hdr.find(prefix + ".qkv.smooth_inv");
                    auto im_s = hdr.find(prefix + ".mlp_in.smooth_inv");
                    if (iq_s == hdr.end() && im_s == hdr.end()) {
                        blk.shared_in_nvfp4_smooth = true;
                    } else if (iq_s != hdr.end() && im_s != hdr.end()) {
                        uint64_t lq = iq_s->second.end - iq_s->second.begin;
                        uint64_t lm = im_s->second.end - im_s->second.begin;
                        if (lq == lm && lq <= (16ULL << 20)) {
#ifdef _WIN32
                            if (use_win_pread) {
                                std::vector<uint8_t> bq(static_cast<size_t>(lq)), bm(static_cast<size_t>(lm));
                                blk.shared_in_nvfp4_smooth =
                                    win_rf.pread_exact(data_base + iq_s->second.begin, bq.data(), bq.size()) &&
                                    win_rf.pread_exact(data_base + im_s->second.begin, bm.data(), bm.size()) &&
                                    (memcmp(bq.data(), bm.data(), bq.size()) == 0);
                            } else
#endif
                            {
                                blk.shared_in_nvfp4_smooth =
                                    (memcmp(mf.data + data_base + iq_s->second.begin,
                                            mf.data + data_base + im_s->second.begin,
                                            static_cast<size_t>(lq)) == 0);
                            }
                        }
                    }
                }
                return load_i8(prefix + ".attn_out", blk.attn_out, eng->H, eng->H) &&
                       load_i8(prefix + ".mlp_out", blk.mlp_out, eng->H, expected_mlp_h) &&
                       load_vec_bf16(prefix + ".norm.query_norm.scale", 128, &blk.q_norm_scale) &&
                       load_vec_bf16(prefix + ".norm.key_norm.scale", 128, &blk.k_norm_scale);
            };
            auto load_block_streamed = [&](const std::string& prefix, std::vector<Flux3BlockOff>& dst_vec) -> int32_t {
                packer.reset();
                cur_packer = &packer;
                Flux3BlockW tmp{};
                bool bok = load_block(prefix, tmp);
                cur_packer = nullptr;
                if (!bok) return nvfp4_unsupported ? -11 : -1;
                Flux3BlockOff off;
                off.qkv = I8LinearOff::from_staged(tmp.qkv);
                off.mlp_in = I8LinearOff::from_staged(tmp.mlp_in);
                off.attn_out = I8LinearOff::from_staged(tmp.attn_out);
                off.mlp_out = I8LinearOff::from_staged(tmp.mlp_out);
                off.q_norm_scale = staged_ptr_to_off(tmp.q_norm_scale);
                off.k_norm_scale = staged_ptr_to_off(tmp.k_norm_scale);
                off.shared_in_nvfp4_smooth = tmp.shared_in_nvfp4_smooth;
                off.pinned.reset(new (std::nothrow) fdit::PinnedHostBlock());
                if (!off.pinned || !queue_stream_block(packer, *off.pinned)) return -5;
                dst_vec.push_back(std::move(off));
                return 0;
            };

            eng->resident_early = (stream_mode >= 2) ? 0 : eng->depth_early;
            if (env_res_single >= 0) eng->resident_single = (env_res_single < eng->depth_single) ? env_res_single : eng->depth_single;
            else eng->resident_single = (stream_mode >= 1) ? 0 : eng->depth_single;

            eng->img_blocks.resize(static_cast<size_t>(eng->resident_early));
            eng->txt_blocks.resize(static_cast<size_t>(eng->resident_early));
            eng->single_blocks.resize(static_cast<size_t>(eng->resident_single));
            const bool ckpt_has_ic =
                !env_flag_enabled("FDIT_NO_IMAGE_COND") &&
                hdr.find("emb_in.image_cond.weight") != hdr.end() &&
                hdr.find("early_stream_modulations.image_cond.lin.weight") != hdr.end() &&
                hdr.find("single_stream_modulations.image_cond.lin.weight") != hdr.end() &&
                hdr.find("content_mode_blocks.image_cond.0.norm.query_norm.scale") != hdr.end();
            if (ckpt_has_ic) {
                bool ic_ok =
                    load_bf16("emb_in.image_cond.weight", eng->emb_in_img_cond, eng->H, eng->in_ch) &&
                    load_bf16("early_stream_modulations.image_cond.lin.weight", eng->early_mod_img_cond, 3 * eng->H, eng->H) &&
                    load_bf16("single_stream_modulations.image_cond.lin.weight", eng->single_mod_img_cond, 3 * eng->H, eng->H);
                if (!ic_ok) { delete eng; return -6; }
                eng->img_cond_blocks.resize(static_cast<size_t>(eng->resident_early));
            }
            for (int i = 0; i < eng->depth_early; ++i) {
                std::string pi = "content_mode_blocks.image." + std::to_string(i);
                std::string pt = "txt_mode_blocks." + std::to_string(i);
                std::string pc = "content_mode_blocks.image_cond." + std::to_string(i);
                if (i < eng->resident_early) {
                    if (!load_block(pi, eng->img_blocks[static_cast<size_t>(i)]) ||
                        !load_block(pt, eng->txt_blocks[static_cast<size_t>(i)])) {
                        delete eng; return nvfp4_unsupported ? -11 : -8;
                    }
                    if (ckpt_has_ic && !load_block(pc, eng->img_cond_blocks[static_cast<size_t>(i)])) {
                        delete eng; return nvfp4_unsupported ? -11 : -8;
                    }
                } else {
                    int32_t r1 = load_block_streamed(pi, eng->img_streamed);
                    if (r1 != 0) { delete eng; return (r1 == -1) ? -8 : r1; }
                    int32_t r2 = load_block_streamed(pt, eng->txt_streamed);
                    if (r2 != 0) { delete eng; return (r2 == -1) ? -8 : r2; }
                    if (ckpt_has_ic) {
                        int32_t r3 = load_block_streamed(pc, eng->img_cond_streamed);
                        if (r3 != 0) { delete eng; return (r3 == -1) ? -8 : r3; }
                    }
                }
            }
            eng->has_image_cond = ckpt_has_ic;
            for (int i = 0; i < eng->depth_single; ++i) {
                std::string ps = "single_blocks." + std::to_string(i);
                if (i < eng->resident_single) {
                    if (!load_block(ps, eng->single_blocks[static_cast<size_t>(i)])) {
                        delete eng; return nvfp4_unsupported ? -11 : -9;
                    }
                } else {
                    int32_t rs = load_block_streamed(ps, eng->single_streamed);
                    if (rs != 0) { delete eng; return (rs == -1) ? -9 : rs; }
                }
            }
            eng->mlp_h = expected_mlp_h;
            if (eng->mlp_h <= 0 || (eng->mlp_h % 256) != 0) { delete eng; return -9; }
        }

        /* W-5: Materialize all streamed blocks inside 1 contiguous PinnedHostArena slab
         * (with chunked/per-block OOM fallback). Works identically on Windows and Linux. */
        if (!pending_stream_blocks.empty()) {
            (void)eng->stream_host_arena.reserve_single(total_stream_bytes);
            size_t rem_bytes = total_stream_bytes;
            for (const auto& pb : pending_stream_blocks) {
                void* slice_p = eng->stream_host_arena.alloc_slice(pb.alloc_bytes, rem_bytes);
                if (!slice_p) { delete eng; return -5; }
                rem_bytes = (rem_bytes > pb.alloc_bytes) ? (rem_bytes - pb.alloc_bytes) : 0u;
                pb.dst_block->assign_slice(slice_p, pb.alloc_bytes);
                uint8_t* dst = static_cast<uint8_t*>(slice_p);
                memset(dst, 0, 256u);
#ifdef _WIN32
                if (use_win_pread) {
                    for (const auto& s : pb.slices) {
                        if (s.len > 0u) win_host_reads.push_back(WinHostRead{s.file_off, dst + s.off, s.len, s.nibble_swap});
                    }
                    continue;
                }
#endif
                for (const auto& s : pb.slices) {
                    if (s.len > 0u) {
                        if (s.nibble_swap) copy_swap_nibbles_host(dst + s.off, static_cast<const uint8_t*>(s.src), s.len);
                        else memcpy(dst + s.off, s.src, s.len);
                    }
                }
            }
            pending_stream_blocks.clear();
        }

        if (max_stream_blk_bytes > 0u) {
            if (eng->streamer.init(max_stream_blk_bytes) != cudaSuccess) { delete eng; return -5; }
            eng->weights_bytes += static_cast<size_t>(fdit::DoubleBufBlockStreamer::kSlots) * eng->streamer.slot_bytes();
        }

        /* Allocate reusable d_w_unpack (54 MiB FLUX.3 / 96 MiB FLUX.2) for fast large-M (M>128)
         * 1x unpack + 3-stage IMMA GEMM. Set FDIT_LOW_VRAM=1 (or graceful OOM fallback when dims
         * are 128/64-aligned) to run 100% zero-buffer via fused in-register wxa8_gemm_bf16! */
        if (eng->max_packed_unpack_bytes > 0) {
            const bool can_fuse_all = eng->all_packed_fuseable; /* #370 P2-2: exact per-layer check! */
            const bool want_low_vram = env_flag_enabled("FDIT_LOW_VRAM");
            if (!can_fuse_all || !want_low_vram) {
                void* raw_u = nullptr;
                cudaError_t eu = cudaMalloc(&raw_u, eng->max_packed_unpack_bytes);
                if (eu == cudaSuccess) {
                    eng->d_w_unpack = static_cast<int8_t*>(raw_u);
                } else if (!can_fuse_all) {
                    delete eng; return -10;
                } else {
                    (void)cudaGetLastError(); /* clear sticky OOM; run fused zero-buffer path */
                }
            }
        }

        const size_t hb = static_cast<size_t>(eng->H) * 2;
        const size_t early_mod_mult = (eng->arch == FDIT_ARCH_FLUX2) ? 6u : 3u;
        bool sok = true;
        for (int i = 0; i < 3 && sok; ++i) {
            void* hp = nullptr;
            sok = (cudaMalloc(&eng->d_temb[i], 256 * sizeof(__nv_bfloat16)) == cudaSuccess) &&
                  (cudaHostAlloc(&hp, 256 * sizeof(__nv_bfloat16), cudaHostAllocPortable) == cudaSuccess);
            if (sok) eng->h_temb_pinned[i] = static_cast<__nv_bfloat16*>(hp);
        }
        if (sok) {
            sok = (cudaMalloc(&eng->d_sol_tau, sizeof(float)) == cudaSuccess);
            if (sok) {
                void* hp_tau = nullptr;
                if (cudaHostAlloc(&hp_tau, sizeof(float), cudaHostAllocPortable) == cudaSuccess) {
                    eng->h_sol_tau_pinned = static_cast<float*>(hp_tau);
                    eng->h_sol_tau_is_pinned = true;
                } else {
                    (void)cudaGetLastError();
                    eng->h_sol_tau_pinned = static_cast<float*>(std::malloc(sizeof(float)));
                    eng->h_sol_tau_is_pinned = false;
                    if (!eng->h_sol_tau_pinned) sok = false;
                }
            }
        }
        sok = sok &&
            cudaMalloc(&eng->d_vec_tmp, hb) == cudaSuccess &&
            cudaMalloc(&eng->d_vec_img, hb) == cudaSuccess &&
            cudaMalloc(&eng->d_vec_zero, hb) == cudaSuccess &&
            cudaMalloc(&eng->d_vec_tgt, hb) == cudaSuccess &&
            cudaMalloc(&eng->d_mod_ei, early_mod_mult * hb) == cudaSuccess &&
            (!eng->has_image_cond || cudaMalloc(&eng->d_mod_ec, 3 * hb) == cudaSuccess) &&
            cudaMalloc(&eng->d_mod_et, early_mod_mult * hb) == cudaSuccess &&
            cudaMalloc(&eng->d_mod_si, 3 * hb) == cudaSuccess &&
            (!eng->has_image_cond || cudaMalloc(&eng->d_mod_sc, 3 * hb) == cudaSuccess) &&
            cudaMalloc(&eng->d_mod_st, 3 * hb) == cudaSuccess &&
            cudaMalloc(&eng->d_mod_fin, 2 * hb) == cudaSuccess;
        if (!sok) { delete eng; return -10; }

#ifdef _WIN32
        /* Windows fast path: multi-threaded per-handle ReadFile -> 4x16 MiB pinned staging ring
         * -> async H2D DMA + WDDM cudaStreamQuery flush. Eliminates ~2.0 s pageable H2D overhead
         * and ~0.7-1.0 s UnmapViewOfFile TLB shootdown (opt-out: FDIT_WIN_MMAP_LOAD=1). */
        if (use_win_pread) {
            int cur_dev = 0;
            (void)cudaGetDevice(&cur_dev);
            std::atomic<bool> io_ok{true};

            /* 1. Streamed block pinned host reads (if FDIT_STREAM_BLOCKS / FDIT_RESIDENT_BLOCKS active). */
            if (!win_host_reads.empty()) {
                std::sort(win_host_reads.begin(), win_host_reads.end(),
                          [](const WinHostRead& a, const WinHostRead& b) { return a.file_off < b.file_off; });
                const size_t n_hw = std::max<size_t>(1u, static_cast<size_t>(std::thread::hardware_concurrency()));
                const size_t n_thr = std::min<size_t>(4u, std::min<size_t>(n_hw, win_host_reads.size()));
                std::atomic<size_t> next_r{0};
                std::vector<std::thread> rthrs;
                rthrs.reserve(n_thr);
                auto hworker = [&]() {
                    HANDLE wh = win_rf.open_worker_handle();
                    if (wh == INVALID_HANDLE_VALUE) { io_ok.store(false); return; }
                    for (;;) {
                        const size_t ri = next_r.fetch_add(1u, std::memory_order_relaxed);
                        if (ri >= win_host_reads.size() || !io_ok.load(std::memory_order_relaxed)) break;
                        const WinHostRead& r = win_host_reads[ri];
                        if (!fdit::WinFileReader::pread_handle(wh, r.file_off, r.dst, r.len)) {
                            io_ok.store(false);
                            break;
                        }
                        if (r.nibble_swap) swap_nibbles_inplace_host(static_cast<uint8_t*>(r.dst), r.len);
                    }
                    CloseHandle(wh);
                };
                try {
                    for (size_t t = 0; t < n_thr; ++t) rthrs.emplace_back(hworker);
                } catch (...) {
                    io_ok.store(false);
                }
                for (auto& t : rthrs) t.join();
                if (!io_ok.load()) { delete eng; return -5; }
            }

            /* 2. Resident GPU weight uploads via multi-threaded ReadFile (or opt-in direct
             *    unbuffered overlapped NVMe IOCP) -> process-wide WinStagingPool pinned ring. */
            if (!win_dev_uploads.empty()) {
                win_rf.close_main_handle(); /* keep only wpath/size; zero cached handles open during direct I/O */
                std::sort(win_dev_uploads.begin(), win_dev_uploads.end(),
                          [](const WinDevUpload& a, const WinDevUpload& b) { return a.file_off < b.file_off; });
                const size_t n_hw = std::max<size_t>(1u, static_cast<size_t>(std::thread::hardware_concurrency()));
                size_t n_slots = std::min<size_t>(4u, n_hw);
                size_t slot_sz = 16u << 20;

                WinStagingRingGuard ring_guard;
                ring_guard.st = eng->upload_stream;

                const bool allow_pin_cache = !env_flag_enabled("FDIT_NO_PIN_CACHE");
                bool pool_oom = false;
                bool got_ring = false;
                if (allow_pin_cache) {
                    got_ring = WinStagingPool::instance().checkout(cur_dev, n_slots, slot_sz, ring_guard.ring, pool_oom);
                }
                if (!got_ring) {
                    auto try_temp_pinned = [&](size_t ns, size_t payload_sz) -> bool {
                        ring_guard.release();
                        const size_t alloc_sz = payload_sz + WinStagingPool::kAlignHeadroom;
                        if (!WinStagingPool::alloc_pinned_vectors(ns, alloc_sz, ring_guard.ring.bufs, ring_guard.ring.evs)) {
                            return false;
                        }
                        ring_guard.ring.slot_payload_sz = payload_sz;
                        ring_guard.ring.slot_alloc_sz = alloc_sz;
                        ring_guard.ring.pinned = true;
                        ring_guard.ring.from_pool = false;
                        ring_guard.ring.dev_id = cur_dev;
                        return true;
                    };
                    bool ok_temp = (!pool_oom) ? try_temp_pinned(n_slots, slot_sz) : false;
                    if (!ok_temp) {
                        slot_sz = 4u << 20;
                        n_slots = std::min<size_t>(2u, n_slots);
                        ok_temp = try_temp_pinned(n_slots, slot_sz);
                    }
                    if (!ok_temp) {
                        /* Ultra-low host RAM fallback: single pageable staging buffer. */
                        ring_guard.release();
                        n_slots = 1u;
                        slot_sz = 4u << 20;
                        uint8_t* p = new (std::nothrow) uint8_t[slot_sz];
                        if (!p) { delete eng; return -5; }
                        ring_guard.ring.bufs.push_back(p);
                        ring_guard.ring.slot_payload_sz = slot_sz;
                        ring_guard.ring.slot_alloc_sz = slot_sz;
                        ring_guard.ring.pinned = false;
                        ring_guard.ring.from_pool = false;
                    }
                }
                WinStagingRing& ring = ring_guard.ring;

                /* W-2: Opt-in unbuffered overlapped NVMe direct I/O (FDIT_WIN_DIRECT_IO=1).
                 * Requires power-of-two sector <= 4096, 4 KB-aligned pinned slots with +2*4096 headroom,
                 * and valid direct handles; cleanly falls back to buffered WinFileReader otherwise. */
                constexpr size_t kDirectAln = 4096u;
                bool use_direct_io = false;
                std::vector<fdit::WinDirectWorker> direct_workers;
                if (env_flag_enabled("FDIT_WIN_DIRECT_IO") && ring.pinned &&
                    ring.slot_alloc_sz >= slot_sz + 2u * kDirectAln &&
                    (slot_sz & (kDirectAln - 1u)) == 0u) {
                    const size_t vol_sec = win_rf.query_sector_size();
                    bool bufs_aligned = (vol_sec > 0u && vol_sec <= kDirectAln && (vol_sec & (vol_sec - 1u)) == 0u);
                    for (size_t s = 0; bufs_aligned && s < ring.bufs.size(); ++s) {
                        if ((reinterpret_cast<uintptr_t>(ring.bufs[s]) & (kDirectAln - 1u)) != 0u) {
                            bufs_aligned = false;
                        }
                    }
                    if (bufs_aligned) {
                        direct_workers.resize(n_slots);
                        bool all_open = true;
                        for (size_t s = 0; s < n_slots; ++s) {
                            if (!direct_workers[s].open(win_rf)) {
                                all_open = false;
                                break;
                            }
                        }
                        if (all_open) {
                            use_direct_io = true;
                        } else {
                            direct_workers.clear();
                        }
                    }
                }

                struct FileRead { uint64_t f_off; size_t pin_off; size_t len; size_t min_needed; };
                struct H2dOp { size_t pin_off; uint8_t* dst; size_t len; };
                struct Batch { std::vector<FileRead> reads; std::vector<H2dOp> h2ds; size_t bytes = 0; };
                struct Chunk { uint64_t f_off; uint8_t* dst; size_t len; };
                std::vector<Chunk> chunks;
                chunks.reserve(win_dev_uploads.size() + 64u);
                for (const auto& sp : win_dev_uploads) {
                    size_t done = 0;
                    uint8_t* dbase = static_cast<uint8_t*>(sp.dst);
                    while (done < sp.len) {
                        size_t take = std::min(slot_sz, sp.len - done);
                        chunks.push_back(Chunk{sp.file_off + done, dbase + done, take});
                        done += take;
                    }
                }
                std::vector<Batch> batches;
                if (use_direct_io) {
                    const size_t aln_mask = kDirectAln - 1u;
                    const size_t max_gap = 2u * kDirectAln;
                    const size_t cap = ring.slot_alloc_sz;
                    for (size_t i = 0; i < chunks.size();) {
                        Batch b;
                        while (i < chunks.size()) {
                            const uint64_t f0 = chunks[i].f_off;
                            const uint64_t f0_aln = f0 & ~static_cast<uint64_t>(aln_mask);
                            const size_t lead = static_cast<size_t>(f0 - f0_aln);
                            size_t span_len = chunks[i].len;
                            size_t rlen_aln = (lead + span_len + aln_mask) & ~aln_mask;
                            if (b.bytes + rlen_aln > cap) {
                                if (b.bytes == 0u) { io_ok.store(false); break; }
                                break;
                            }
                            size_t j = i + 1u;
                            while (j < chunks.size()) {
                                const uint64_t cur_end = f0 + static_cast<uint64_t>(span_len);
                                if (chunks[j].f_off < cur_end) break;
                                const uint64_t gap = chunks[j].f_off - cur_end;
                                if (gap > static_cast<uint64_t>(max_gap)) break;
                                const size_t cand_span = span_len + static_cast<size_t>(gap) + chunks[j].len;
                                const size_t cand_rlen = (lead + cand_span + aln_mask) & ~aln_mask;
                                if (b.bytes + cand_rlen > cap) break;
                                span_len = cand_span;
                                rlen_aln = cand_rlen;
                                ++j;
                            }
                            const size_t pin_aln = b.bytes;
                            b.reads.push_back(FileRead{f0_aln, pin_aln, rlen_aln, lead + span_len});
                            for (size_t k = i; k < j; ++k) {
                                const size_t poff = pin_aln + static_cast<size_t>(chunks[k].f_off - f0_aln);
                                b.h2ds.push_back(H2dOp{poff, chunks[k].dst, chunks[k].len});
                            }
                            b.bytes += rlen_aln;
                            i = j;
                        }
                        if (!io_ok.load()) break;
                        batches.push_back(std::move(b));
                    }
                } else {
                    for (size_t i = 0; i < chunks.size();) {
                        Batch b;
                        while (i < chunks.size() && b.bytes + chunks[i].len <= slot_sz) {
                            uint64_t f0 = chunks[i].f_off;
                            size_t flen = chunks[i].len;
                            size_t j = i + 1;
                            while (j < chunks.size() && b.bytes + flen + chunks[j].len <= slot_sz &&
                                   chunks[j].f_off == f0 + flen) {
                                flen += chunks[j].len;
                                ++j;
                            }
                            b.reads.push_back(FileRead{f0, b.bytes, flen, flen});
                            size_t poff = b.bytes;
                            for (size_t k = i; k < j; ++k) {
                                b.h2ds.push_back(H2dOp{poff, chunks[k].dst, chunks[k].len});
                                poff += chunks[k].len;
                            }
                            b.bytes += flen;
                            i = j;
                        }
                        batches.push_back(std::move(b));
                    }
                }

                if (io_ok.load() && !batches.empty()) {
                    const size_t n_thr = std::min<size_t>(n_slots, batches.size());
                    std::atomic<size_t> next_b{0};
                    std::mutex gpu_mu;
                    auto uworker = [&](size_t slot) {
                        if (cudaSetDevice(cur_dev) != cudaSuccess) { io_ok.store(false); return; }
                        HANDLE wh = INVALID_HANDLE_VALUE;
                        if (!use_direct_io) {
                            wh = win_rf.open_worker_handle();
                            if (wh == INVALID_HANDLE_VALUE) { io_ok.store(false); return; }
                        }
                        std::vector<fdit::WinDirectReadOp> dops;
                        bool in_flight = false;
                        for (;;) {
                            const size_t bi = next_b.fetch_add(1u, std::memory_order_relaxed);
                            if (bi >= batches.size() || !io_ok.load(std::memory_order_relaxed)) break;
                            if (in_flight && ring.pinned) {
                                if (cudaEventSynchronize(ring.evs[slot]) != cudaSuccess) { io_ok.store(false); break; }
                            }
                            const Batch& b = batches[bi];
                            bool r_ok = true;
                            if (use_direct_io) {
                                dops.clear();
                                dops.reserve(b.reads.size());
                                for (const auto& r : b.reads) {
                                    dops.push_back(fdit::WinDirectReadOp{
                                        r.f_off, ring.bufs[slot] + r.pin_off, r.len, r.min_needed
                                    });
                                }
                                r_ok = direct_workers[slot].read_ops(
                                    dops.data(), dops.size(), static_cast<uint64_t>(win_rf.size), kDirectAln);
                            } else {
                                for (const auto& r : b.reads) {
                                    if (!fdit::WinFileReader::pread_handle(wh, r.f_off, ring.bufs[slot] + r.pin_off, r.len)) {
                                        r_ok = false;
                                        break;
                                    }
                                }
                            }
                            if (!r_ok) { io_ok.store(false); break; }
                            {
                                std::lock_guard<std::mutex> lk(gpu_mu);
                                if (!io_ok.load(std::memory_order_relaxed)) break;
                                for (const auto& op : b.h2ds) {
                                    cudaError_t ce = ring.pinned
                                        ? cudaMemcpyAsync(op.dst, ring.bufs[slot] + op.pin_off, op.len, cudaMemcpyHostToDevice, eng->upload_stream)
                                        : cudaMemcpy(op.dst, ring.bufs[slot] + op.pin_off, op.len, cudaMemcpyHostToDevice);
                                    if (ce != cudaSuccess) { io_ok.store(false); break; }
                                }
                                if (io_ok.load(std::memory_order_relaxed) && ring.pinned) {
                                    if (cudaEventRecord(ring.evs[slot], eng->upload_stream) != cudaSuccess) {
                                        io_ok.store(false);
                                        break;
                                    }
                                    /* Kick WDDM command queue immediately so PCIe DMA overlaps ReadFile. */
                                    (void)cudaStreamQuery(eng->upload_stream);
                                }
                            }
                            in_flight = true;
                        }
                        if (wh != INVALID_HANDLE_VALUE) CloseHandle(wh);
                    };
                    std::vector<std::thread> uthrs;
                    uthrs.reserve(n_thr);
                    try {
                        for (size_t t = 0; t < n_thr; ++t) uthrs.emplace_back(uworker, t);
                    } catch (...) {
                        io_ok.store(false);
                    }
                    for (auto& t : uthrs) t.join();
                }
                direct_workers.clear();
                ring_guard.release();
                if (!io_ok.load()) { delete eng; return -5; }
            }
            win_rf.close_file();
        }
#endif

        /* #322 P1: ensure all <=64KB synchronous default-stream H2D weight copies complete before
         * caller launches on a cudaStreamNonBlocking stream! */
        if (cudaStreamSynchronize(nullptr) != cudaSuccess) { delete eng; return -11; }

        /* Convert any resident BFL/ComfyUI hi_first NVFP4 weights -> native cuBLASLt lo_first in-place
         * on upload_stream (stream-ordered after all async H2D copies, < 2 ms total for 32B!). */
        if (!pending_dev_swaps.empty()) {
            cudaStream_t sw_st = eng->upload_stream;
            for (const auto& sw : pending_dev_swaps) {
                if (fdit_detail::nvfp4_swap_nibbles_inplace(sw.dst, sw.len, sw_st) != cudaSuccess) {
                    delete eng;
                    return -11;
                }
            }
            if (!sw_st && cudaStreamSynchronize(nullptr) != cudaSuccess) { delete eng; return -11; }
        }

        /* Phase K-10b fix1: drain the async upload stream before reporting load_ms / returning.
         * Idle engines hold zero extra stream after this point. */
        if (eng->upload_stream) {
            cudaError_t se = cudaStreamSynchronize(eng->upload_stream);
            (void)cudaStreamDestroy(eng->upload_stream);
            eng->upload_stream = nullptr;
            if (se != cudaSuccess) { delete eng; return -11; }
        }

        /* K-19c: defer MappedFile munmap (~84-100 ms Linux TLB shootdown) to Step 2 of fdit_flux3_forward
         * so it neither blocks fdit_flux3_create return nor stalls Step 0/1 mmap_lock (cudaMalloc/VAE/SOL). */
        if (!env_flag_enabled("FDIT_NO_ASYNC_UNMAP") && mf_ptr && mf_ptr->data) {
            eng->pending_unmap = std::move(mf_ptr);
        }

        /* Phase K-12d: happy path — join warmup thread now so it never outlives this engine. */
        if (eng->lt_warmup_thread.joinable()) eng->lt_warmup_thread.join();

        auto t1 = std::chrono::steady_clock::now();
        eng->load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        *out_engine = eng;
        return 0;
    } catch (...) {
        delete eng;
        return -99;
    }
}

FDIT_API void fdit_flux3_set_attn_mode(FditFlux3Engine* engine, int32_t mode, float sol_tau, int32_t keep_boundary) {
    if (!engine) return;
    if (mode != FDIT_ATTN_BF16_FA2 && mode != FDIT_ATTN_SAGE_INT8 &&
        mode != FDIT_ATTN_SAGE_INT8_SOL && mode != FDIT_ATTN_SAGE_INT8_SPARGE) {
        mode = FDIT_ATTN_SAGE_INT8;
    }
    bool kb = (keep_boundary != 0);
    float new_tau = isfinite(sol_tau) ? sol_tau : engine->sol_tau;
    /* W-3: sol_tau is read from device scalar d_sol_tau, and attn_mode is keyed in the 2-entry
     * graph_cache[2] (so Step 0 dense and Steps 1..N-1 sparse coexist without eviction). Only
     * boundary-mode changes require flushing the cache. */
    if (engine->sol_keep_boundary != kb) {
        engine->invalidate_graph();
    }
    engine->attn_mode = mode;
    engine->sol_tau = new_tau;
    engine->sol_keep_boundary = kb;
}

FDIT_API void fdit_flux3_set_sparge_sim(FditFlux3Engine* engine, float k_sim_thr) {
    if (!engine || !isfinite(k_sim_thr)) return;
    if (k_sim_thr < 0.0f) k_sim_thr = 0.0f;
    if (k_sim_thr > 1.0f) k_sim_thr = 1.0f;
    if (float_bits(engine->sparge_k_sim) != float_bits(k_sim_thr)) engine->invalidate_graph();
    engine->sparge_k_sim = k_sim_thr;
}

FDIT_API void fdit_flux3_set_attn_callback(FditFlux3Engine* engine, FditAttnCallback cb, void* user_ctx) {
    if (!engine) return;
    if (engine->attn_cb != cb || engine->attn_ctx != user_ctx) engine->invalidate_graph();
    engine->attn_cb = cb;
    engine->attn_ctx = user_ctx;
}

FDIT_API void fdit_flux3_set_fbc(FditFlux3Engine* engine, float rel_l1_thr, int32_t max_consecutive_skips) {
    if (!engine) return;
    if (!isfinite(rel_l1_thr) || rel_l1_thr <= 0.0f) {
        engine->fbc_thr = 0.0f;
        engine->fbc_valid = false;
        engine->fbc_consec = 0;
        return;
    }
    engine->fbc_thr = rel_l1_thr;
    engine->fbc_max_consec = (max_consecutive_skips > 0) ? max_consecutive_skips : 1;
    engine->invalidate_graph();
}

FDIT_API void fdit_flux3_reset_fbc(FditFlux3Engine* engine) {
    if (!engine) return;
    engine->fbc_valid = false;
    engine->fbc_consec = 0;
    engine->fbc_total_skips = 0;
    engine->fbc_last_l1 = -1.0f;
}

FDIT_API int32_t fdit_flux3_get_fbc_skips(const FditFlux3Engine* engine) {
    return engine ? engine->fbc_total_skips : 0;
}

FDIT_API float fdit_flux3_get_fbc_last_l1(const FditFlux3Engine* engine) {
    return engine ? engine->fbc_last_l1 : -1.0f;
}

/* Wave FD-W9: TaylorSeer + MagCache step-cache controls (see ferrite_dit_api.h). */
FDIT_API void fdit_flux3_set_step_cache(FditFlux3Engine* engine, int32_t mode, int32_t interval, int32_t warmup_steps, float mag_thresh) {
    if (!engine) return;
    int32_t m = (mode < FDIT_STEP_CACHE_OFF) ? FDIT_STEP_CACHE_OFF
              : ((mode > FDIT_STEP_CACHE_MAG_CACHE) ? FDIT_STEP_CACHE_MAG_CACHE : mode);
    engine->sc_mode = m;
    engine->sc_interval = (interval > 0) ? interval : 1;
    engine->sc_warmup_steps = (warmup_steps > 0) ? warmup_steps : 0;
    engine->sc_mag_thresh = (std::isfinite(mag_thresh) && mag_thresh > 0.0f) ? mag_thresh : 0.0f;
    /* Mode changes / reconfig reset the cached history so a stale residual can never leak. */
    engine->sc_valid = false;
    engine->sc_step = 0;
    engine->sc_lat_h = -1;
    engine->sc_lat_w = -1;
    engine->sc_hist_cnt = 0;
    engine->sc_consec_hits = 0;
    if (m == FDIT_STEP_CACHE_OFF) engine->free_step_cache();
}

FDIT_API void fdit_flux3_step_cache_boundary(FditFlux3Engine* engine) {
    if (!engine) return;
    /* LanPaint / inpaint-renoise / CFG-Zero* boundaries applied OUTSIDE the engine: force a full
     * forward + history reset and restart the sticky step counter so warmup re-applies. */
    engine->sc_valid = false;
    engine->sc_step = 0;
    engine->sc_lat_h = -1;
    engine->sc_lat_w = -1;
    engine->sc_hist_cnt = 0;
    engine->sc_consec_hits = 0;
}

FDIT_API int32_t fdit_flux3_get_step_cache_stats(const FditFlux3Engine* engine, FditStepCacheStats* out_stats) {
    if (!engine || !out_stats) return -1;
    out_stats->mode = engine->sc_mode;
    out_stats->interval = engine->sc_interval;
    out_stats->warmup_steps = engine->sc_warmup_steps;
    out_stats->mag_thresh = engine->sc_mag_thresh;
    out_stats->applied = engine->sc_applied;
    out_stats->bypassed = engine->sc_bypassed;
    out_stats->ring_vram_bytes = (engine->d_sc_ring[0] && engine->sc_cap_img > 0)
        ? static_cast<size_t>(engine->sc_cap_img) * static_cast<size_t>(engine->in_ch) * 2u * 3u
        : 0u;
    return 0;
}

FDIT_API int32_t fdit_flux3_get_stats(const FditFlux3Engine* engine, FditFlux3Stats* out_stats) {
    if (!engine || !out_stats) return -1;
    out_stats->load_ms = engine->load_ms;
    out_stats->forward_ms = engine->last_forward_ms;
    out_stats->preprocess_txt_ms = engine->last_txt_ms;
    out_stats->weights_vram_bytes = engine->weights_bytes;
    out_stats->scratch_vram_bytes = engine->scratch_bytes;
    out_stats->i8_layers = engine->i8_count;
    out_stats->w4a8_layers = engine->w4a8_count;
    out_stats->w6a8_layers = engine->w6a8_count;
    out_stats->bf16_layers = engine->bf16_count;
    out_stats->hidden_size = engine->H;
    out_stats->num_heads = engine->num_heads;
    out_stats->depth_early = engine->depth_early;
    out_stats->depth_single = engine->depth_single;
    out_stats->flow_map = engine->flow_map ? 1 : 0;
    out_stats->txt_in_dim = engine->txt_in_dim;
    out_stats->arch = engine->arch;
    out_stats->nvfp4_layers = engine->nvfp4_count;
    return 0;
}

FDIT_API int32_t fdit_flux3_forward(
    FditFlux3Engine* eng,
    const void* x_in_bf16,
    int32_t lat_h,
    int32_t lat_w,
    float timestep_f32,
    float next_sigma_f32,
    const void* txt_bf16,
    int32_t txt_len,
    int32_t reuse_txt,
    void* out_bf16,
    cudaStream_t stream)
{
    if (!eng || !x_in_bf16 || !out_bf16 || lat_h <= 0 || lat_w <= 0 || txt_len <= 0) return -1;
    if (!isfinite(timestep_f32) || (eng->flow_map && !isfinite(next_sigma_f32))) return -1;
    const int32_t f3_n_ref = (eng->arch == FDIT_ARCH_FLUX3) ? eng->f3_ref_n_tok : 0;
    /* Phase F2-bidir: FLUX.2 bidirectional ref tokens join the joint sequence at t=timestep. */
    const int32_t f2_bidir_ref = (eng->arch == FDIT_ARCH_FLUX2) ? eng->f2_bidir_ref_n_tok : 0;
    int64_t n_img64 = static_cast<int64_t>(lat_h) * lat_w;
    if (n_img64 > 262144 || n_img64 + static_cast<int64_t>(f2_bidir_ref) + static_cast<int64_t>(f3_n_ref) + static_cast<int64_t>(txt_len) > 300000) return -2;
    int32_t n_img = static_cast<int32_t>(n_img64);
    const int32_t n_img_eff = n_img + f2_bidir_ref;
    int32_t n_tot = n_img_eff + f3_n_ref + txt_len;

    try {
        if (eng->concept_enabled && eng->concept_mode == FDIT_CONCEPT_MODE_PROMPT_SPANS) {
            for (int32_t c = 0; c < eng->concept_num; ++c) {
                if (eng->concept_span_ends[c] > txt_len) return -7;
            }
        }
        const bool concept_step_active = eng->concept_should_record_step(timestep_f32);
        /* FM-36 E1-v2c S2: Attentive Eraser step gate + per-forward scratch reset. Reset BEFORE
         * any early return so a stale eraser_attn_fire can never leak into the next forward. */
        const bool eraser_step_active = eng->eraser_should_record_step(timestep_f32);
        eng->eraser_step_on = eraser_step_active;
        eng->eraser_fire_cnt = 0;
        eng->eraser_attn_fire = false;
        eng->eraser_graph_replay = false;
        if (eraser_step_active) eng->eraser_ref_aligned_now = eng->eraser_ref_aligned();
        /* FM-36 P0-1: fail closed (-7) when the step's latent dims differ from the bound mask.
         * The eraser kernel indexes d_mask with [0, lat_h*lat_w) -> a mismatch would be OOB. */
        if (eraser_step_active && (lat_h != eng->eraser_lat_h || lat_w != eng->eraser_lat_w)) return -7;
        int32_t req_txt_scr = (eng->arch == FDIT_ARCH_FLUX2 && eng->nag_enabled && eng->nag_n_neg > txt_len)
                                  ? eng->nag_n_neg : txt_len;
        if (concept_step_active && eng->concept_mode == FDIT_CONCEPT_MODE_DETACHED &&
            eng->concept_detached_len > req_txt_scr) {
            req_txt_scr = eng->concept_detached_len;
        }
        if (!eng->ensure_scratch(n_img_eff, req_txt_scr, f3_n_ref)) return -3;
        if (eng->attn_mode != FDIT_ATTN_BF16_FA2) {
            const int32_t sage_tok = (eng->arch == FDIT_ARCH_FLUX2 && eng->ref_n_tok > 0)
                ? (n_tot + eng->ref_n_tok) : n_tot;
            if (sage_tok > 1048576) return -2;
            if (!eng->ensure_sage_ws(sage_tok)) return -3;
        }
        if (concept_step_active) {
            if (!eng->ensure_concept_accum(lat_h, lat_w, stream)) return -3;
        }

        /* K-19c: launch deferred async munmap on Step 2 (zero mmap/cudaMalloc contention behind Step 2..N!). */
        if (eng->pending_unmap && eng->forward_calls >= 2) {
            MappedFile* raw_mf = eng->pending_unmap.release();
            try {
                eng->unmap_thread = std::thread([raw_mf]() noexcept {
                    delete raw_mf; /* pure OS munmap + close(fd), zero CUDA calls */
                });
            } catch (...) {
                delete raw_mf; /* sync fallback if thread spawn fails */
            }
        }
        ++eng->forward_calls;

        /* #322 P2-4: drain stream (and streamer H2D DMA!) on any early error before caller calls destroy()! */
        struct SyncOnEarlyExit {
            FditFlux3Engine* e;
            cudaStream_t s;
            bool active = false;
            ~SyncOnEarlyExit() {
                if (active) {
                    (void)cudaStreamSynchronize(s);
                    if (e->kv_h2d_stream) (void)cudaStreamSynchronize(e->kv_h2d_stream);
                    if (e->has_streamed_blocks()) e->streamer.reset_idle();
                }
            }
        } sync_guard{eng, stream, false};

        /* Execute a heavy step body either eagerly or via 1-step opt-in CUDA Graph (FDIT_CUDA_GRAPH=1).
         * Note: d_patch_tmp holds pre-transposed x_in on entry and pre-transposed output on exit,
         * so the captured graph is pointer-invariant to caller x_in/out allocations (0 B extra VRAM!). */
        const bool want_fbc = (eng->fbc_thr > 0.0f) && (eng->depth_single > 1) && !concept_step_active && !eraser_step_active;
        const bool want_nv_1pass = (eng->nvfp4_count > 0) && env_flag_enabled("FDIT_NVFP4_1PASS");
        const bool want_graph = env_flag_enabled("FDIT_CUDA_GRAPH") &&
            eng->attn_cb == nullptr && !eng->has_streamed_blocks() && !want_fbc && !eng->ref_kv_offloaded;
        cudaStreamCaptureStatus outer_cap = cudaStreamCaptureStatusActive;
        const bool outer_capturing = (cudaStreamIsCapturing(stream, &outer_cap) == cudaSuccess &&
                                      outer_cap != cudaStreamCaptureStatusNone);
        const uint32_t cur_fuse_flags =
            (FditFlux3Engine::no_fuse_res_adaln() ? 1u : 0u) |
            (FditFlux3Engine::no_fuse_attn_nvfp4() ? 2u : 0u) |
            (env_flag_enabled("FDIT_NO_FUSE_SAGE_Q") ? 4u : 0u);
        const StepGraphKey cur_gkey{
            lat_h, lat_w, txt_len, eng->attn_mode,
            float_bits(eng->sparge_k_sim),
            eng->sol_keep_boundary ? 1 : 0, want_nv_1pass ? 1 : 0,
            (eng->arch == FDIT_ARCH_FLUX2) ? (eng->ref_n_tok > 0 ? eng->ref_n_tok : eng->f2_bidir_ref_n_tok) : eng->f3_ref_n_tok,
            (eng->arch == FDIT_ARCH_FLUX2) ? eng->ref_kv_gen : eng->f3_ref_gen,
            eng->dype_enabled ? 1 : 0,
            (eng->arch == FDIT_ARCH_FLUX2 && eng->nag_enabled) ? 1 : 0,
            (eng->arch == FDIT_ARCH_FLUX2) ? eng->nag_gen : 0ULL,
            concept_step_active ? 1 : 0,
            concept_step_active ? eng->concept_gen : 0ULL,
            eraser_step_active ? 1 : 0,
            eraser_step_active ? eng->eraser_gen : 0ULL,
            cur_fuse_flags,
            (eng->arch == FDIT_ARCH_FLUX2) ? eng->f2_bidir_ref_n_tok : 0   /* [P1-2] */
        };
        /* FM-36: joint attention layout for the eraser kernel (target img queries/keys, text keys,
         * aligned ref[0] keys). Early block groups override this right before their loops. */
        if (eraser_step_active) {
            if (eng->arch == FDIT_ARCH_FLUX3) {
                /* Clamp ref[0] tokens to the mask length so FORCE_FIRST can never read OOB. */
                const int32_t r0t = std::min(eng->f3_ref0_tok, n_img);
                const int32_t r0u = eng->eraser_ref_aligned() ? r0t : 0;
                eng->eraser_set_layout(n_img, 0, n_img + f3_n_ref, n_tot, n_img, n_img + r0u);
            } else {
                /* FLUX.2: joint [txt, img]; ref KV-cache keys live at columns [n_tot, n_tot+n_ref).
                 * Tag the first ref0_tok of them as aligned ref[0] only when ref[0] is actually
                 * aligned (FORCE_FIRST, or AUTO_ALIGNED with matching latent dims), clamped to the
                 * ref cache length so the tag range can never exceed [n_tot, n_tot+n_ref). */
                int32_t r0lo = 0, r0hi = 0;
                if (f2_bidir_ref > 0 && eng->eraser_ref_aligned()) {
                    /* Phase F2-bidir: ref tokens live INSIDE the joint sequence at
                     * [txt_len + n_img, txt_len + n_img_eff); tag width clamped by the mask length. */
                    r0lo = txt_len + n_img;
                    r0hi = r0lo + std::min(eng->ref0_tok, std::min(f2_bidir_ref, n_img));
                } else if (eng->ref_n_tok > 0 && eng->eraser_ref_aligned()) {
                    r0lo = n_tot;
                    /* FM-36 P0-1: the kernel indexes d_mask[j - r0_lo] over [r0_lo, r0_hi), so the
                     * tag width must never exceed the mask length (n_img == lat_h*lat_w on an
                     * eraser step; dims are fail-closed -7 otherwise). Clamp ref0_tok by BOTH the
                     * ref cache length and n_img so FORCE_FIRST on a larger ref[0] cannot OOB. */
                    r0hi = n_tot + std::min(eng->ref0_tok, std::min(eng->ref_n_tok, n_img));
                }
                eng->eraser_set_layout(n_img, txt_len, 0, txt_len, r0lo, r0hi);
            }
        }
        if (eng->cached_pos_h != lat_h || eng->cached_pos_w != lat_w || eng->cached_pos_t != txt_len ||
            (eng->arch == FDIT_ARCH_FLUX3 && (eng->cached_pos_r != f3_n_ref || eng->cached_pos_rgen != eng->f3_ref_gen)) ||
            (eng->arch == FDIT_ARCH_FLUX2 && (eng->cached_pos_r != f2_bidir_ref || eng->cached_pos_rgen != eng->ref_kv_gen))) {
            eng->nv_ts_valid = false;
            eng->fbc_valid = false;
            eng->fbc_consec = 0;
        }
        const bool fbc_active = want_fbc && !outer_capturing && eng->ensure_fbc(n_img);
        auto fbc_eval_after_b0 = [&](void* img_joint_ptr, size_t img_bytes_sz, bool is_new_txt,
                                     bool& out_skipped, bool& out_record, cudaStream_t st) -> cudaError_t {
            out_skipped = false;
            out_record = false;
            if (!fbc_active) return cudaSuccess;
            const int64_t ne64 = static_cast<int64_t>(n_img) * static_cast<int64_t>(eng->H);
            if (ne64 > static_cast<int64_t>(INT32_MAX)) return cudaSuccess;
            const int32_t ne = static_cast<int32_t>(ne64);
            if (eng->fbc_valid && !is_new_txt && !eng->nv_1pass_record && eng->fbc_consec < eng->fbc_max_consec) {
                cudaError_t fe = fdit_fbc_delta_l1_bf16(
                    img_joint_ptr, eng->d_img_tok, eng->d_fbc_prev_b0, eng->d_fbc_sums2, ne, st);
                if (fe != cudaSuccess) return fe;
                float hs[2] = {0.0f, 0.0f};
                fe = cudaMemcpyAsync(hs, eng->d_fbc_sums2, sizeof(hs), cudaMemcpyDeviceToHost, st);
                if (fe != cudaSuccess) return fe;
                fe = cudaStreamSynchronize(st);
                if (fe != cudaSuccess) return fe;
                float rel_l1 = (isfinite(hs[0]) && isfinite(hs[1]) && hs[1] > 1e-6f) ? (hs[0] / hs[1]) : 1e9f;
                eng->fbc_last_l1 = rel_l1;
                if (rel_l1 < eng->fbc_thr) {
                    fe = fdit_add_bf16(img_joint_ptr, eng->d_fbc_residual, img_joint_ptr, ne, st);
                    if (fe != cudaSuccess) return fe;
                    eng->fbc_consec++;
                    eng->fbc_total_skips++;
                    out_skipped = true;
                    return cudaSuccess;
                }
            } else {
                eng->fbc_last_l1 = eng->fbc_valid ? -2.0f : -1.0f;
            }
            cudaError_t fe = fdit_sub_bf16(img_joint_ptr, eng->d_img_tok, eng->d_fbc_prev_b0, ne, st);
            if (fe != cudaSuccess) return fe;
            fe = cudaMemcpyAsync(eng->d_img_tok, img_joint_ptr, img_bytes_sz, cudaMemcpyDeviceToDevice, st);
            if (fe != cudaSuccess) return fe;
            out_record = true;
            return cudaSuccess;
        };
        eng->nv_1pass_active = false;
        eng->nv_1pass_record = false;
        auto run_body_with_optional_graph = [&](bool can_use_graph, auto&& body_fn) -> int32_t {
            if (!want_graph || !can_use_graph || outer_capturing) {
                int32_t rc = body_fn(stream);
                if (rc == 0 && want_graph && !outer_capturing) {
                    FditFlux3Engine::StepGraphEntry& slot = eng->acquire_graph_slot(cur_gkey);
                    slot.warmed = true;
                }
                return rc;
            }
            /* CUDA forbids capturing the legacy default stream (0); route through a reusable internal stream. */
            cudaStream_t gstream = stream;
            if (gstream == nullptr) {
                if (!eng->graph_internal_stream) {
                    if (cudaStreamCreateWithFlags(&eng->graph_internal_stream, cudaStreamNonBlocking) != cudaSuccess) {
                        return body_fn(stream);
                    }
                }
                if (!eng->graph_sync_ev) {
                    if (cudaEventCreateWithFlags(&eng->graph_sync_ev, cudaEventDisableTiming) != cudaSuccess) {
                        return body_fn(stream);
                    }
                }
                if (cudaEventRecord(eng->graph_sync_ev, nullptr) != cudaSuccess ||
                    cudaStreamWaitEvent(eng->graph_internal_stream, eng->graph_sync_ev, 0) != cudaSuccess) {
                    return body_fn(stream);
                }
                gstream = eng->graph_internal_stream;
                sync_guard.s = gstream;
            }
            FditFlux3Engine::StepGraphEntry& slot = eng->acquire_graph_slot(cur_gkey);
            if (!slot.warmed || slot.capture_failed) {
                int32_t rc = body_fn(gstream);
                if (rc == 0) {
                    slot.warmed = true;
                }
                if (stream == nullptr && rc == 0) {
                    if (cudaEventRecord(eng->graph_sync_ev, gstream) != cudaSuccess ||
                        cudaStreamWaitEvent(nullptr, eng->graph_sync_ev, 0) != cudaSuccess) return -204;
                    sync_guard.s = stream;
                }
                return rc;
            }
            if (!slot.exec) {
                cudaError_t eb = cudaStreamBeginCapture(gstream, cudaStreamCaptureModeThreadLocal);
                if (eb == cudaSuccess) {
                    int32_t brc = body_fn(gstream);
                    cudaGraph_t raw_g = nullptr;
                    cudaError_t ee = cudaStreamEndCapture(gstream, &raw_g);
                    if (brc == 0 && ee == cudaSuccess && raw_g != nullptr) {
                        cudaError_t ei = cudaGraphInstantiate(&slot.exec, raw_g, 0);
                        (void)cudaGraphDestroy(raw_g);
                        if (ei != cudaSuccess) {
                            slot.exec = nullptr;
                            slot.capture_failed = true;
                            (void)cudaGetLastError();
                        }
                    } else {
                        if (raw_g) (void)cudaGraphDestroy(raw_g);
                        slot.capture_failed = true;
                        (void)cudaGetLastError();
                    }
                } else {
                    slot.capture_failed = true;
                    (void)cudaGetLastError();
                }
                if (!slot.exec) {
                    int32_t rc = body_fn(gstream);
                    if (stream == nullptr && rc == 0) {
                        if (cudaEventRecord(eng->graph_sync_ev, gstream) != cudaSuccess ||
                            cudaStreamWaitEvent(nullptr, eng->graph_sync_ev, 0) != cudaSuccess) return -204;
                        sync_guard.s = stream;
                    }
                    return rc;
                }
            }
            cudaError_t el = cudaGraphLaunch(slot.exec, gstream);
            if (el != cudaSuccess) return -205;
            /* FM-36 hop-6 P1-4: record that this step's kernels replayed from the graph -- the
             * host-side fire counter stays 0 on replay, so stats fall back to eraser_taps_per_step. */
            eng->eraser_graph_replay = true;
            if (stream == nullptr) {
                if (cudaEventRecord(eng->graph_sync_ev, gstream) != cudaSuccess ||
                    cudaStreamWaitEvent(nullptr, eng->graph_sync_ev, 0) != cudaSuccess) return -204;
                sync_guard.s = stream;
            }
            return 0;
        };

        auto run_f3_block_stream_seq = [&](
            const std::vector<Flux3BlockOff>& offs, int32_t base_idx, int32_t total_depth, bool boundary_ends,
            void* x_buf, int32_t M, int32_t span0, const void* m0, const void* m1, const float* pos_d,
            cudaStream_t st, int32_t err_base, uint64_t early_mask = 0ULL) -> int32_t
        {
            const int32_t n_st = static_cast<int32_t>(offs.size());
            if (n_st <= 0) return 0;
            cudaError_t se = eng->streamer.prefetch(0, offs[0].pinned->ptr, offs[0].pinned->bytes);
            if (se != cudaSuccess) return err_base;
            for (int32_t si = 0; si < n_st; ++si) {
                const int cur = si & 1;
                const int nxt = cur ^ 1;
                if (!eng->stream_sync_mode && si + 1 < n_st) {
                    se = eng->streamer.prefetch(nxt, offs[static_cast<size_t>(si + 1)].pinned->ptr,
                                                offs[static_cast<size_t>(si + 1)].pinned->bytes);
                    if (se != cudaSuccess) return err_base - (base_idx + si);
                }
                void* dev_p = nullptr;
                se = eng->streamer.acquire(cur, st, &dev_p);
                if (se != cudaSuccess) return err_base - (base_idx + si);
                Flux3BlockW tmp = offs[static_cast<size_t>(si)].rebase(static_cast<uint8_t*>(dev_p));
                const int32_t gi = base_idx + si;
                const bool is_bnd = boundary_ends ? (gi < 2 || gi >= total_depth - 2) : true;
                eng->eraser_attn_fire = eng->eraser_e_tap(early_mask, gi);
                se = eng->run_block(tmp, x_buf, M, span0, m0, m1, pos_d, is_bnd, st);
                if (se != cudaSuccess) return err_base - gi;
                se = eng->streamer.release(cur, st);
                if (se != cudaSuccess) return err_base - gi;
                if (eng->stream_sync_mode && si + 1 < n_st) {
                    se = cudaStreamSynchronize(st);
                    if (se != cudaSuccess) return err_base - gi;
                    se = eng->streamer.prefetch(nxt, offs[static_cast<size_t>(si + 1)].pinned->ptr,
                                                offs[static_cast<size_t>(si + 1)].pinned->bytes);
                    if (se != cudaSuccess) return err_base - gi;
                }
            }
            return 0;
        };

        auto t0 = std::chrono::steady_clock::now();
        cudaError_t e = cudaSuccess;

        /* W-3: Upload per-step sol_tau into 4-byte device scalar outside CUDA Graph capture so
         * progressive sparsity ramps (--prog-ramp / --prog-sparge) replay the same captured graph! */
        sync_guard.active = true;
        if (eng->d_sol_tau && eng->h_sol_tau_pinned) {
            *eng->h_sol_tau_pinned = eng->sol_tau;
            e = cudaMemcpyAsync(eng->d_sol_tau, eng->h_sol_tau_pinned, sizeof(float),
                                cudaMemcpyHostToDevice, stream);
            if (e != cudaSuccess) return -10;
        }

        if (eng->arch == FDIT_ARCH_FLUX2) {
            /* ---- FLUX.2 (Klein 4B / Klein 9B / Dev): [txt, img] order, theta=2000, scale=1.0 ---- */
            sync_guard.active = true;
            e = eng->embed_time(0, timestep_f32, eng->time_in_0, eng->time_in_1, eng->d_vec_img, stream);
            if (e != cudaSuccess) return -10;
            if (eng->has_guidance) {
                float guidance_val = 4.0f;
                if (const char* ge = std::getenv("FDIT_GUIDANCE")) {
                    char* endp = nullptr;
                    float gv = strtof(ge, &endp);
                    if (endp != ge && isfinite(gv) && gv >= 0.0f) guidance_val = gv;
                }
                e = eng->embed_time(1, guidance_val, eng->guidance_in_0, eng->guidance_in_1, eng->d_vec_zero, stream);
                if (e != cudaSuccess) return -11;
                e = fdit_add_bf16(eng->d_vec_img, eng->d_vec_zero, eng->d_vec_img, eng->H, stream);
                if (e != cudaSuccess) return -13;
            }

            if (eng->cached_pos_h != lat_h || eng->cached_pos_w != lat_w || eng->cached_pos_t != txt_len ||
                eng->cached_pos_r != f2_bidir_ref || eng->cached_pos_rgen != eng->ref_kv_gen) {
                std::vector<float> h_pos(static_cast<size_t>(n_tot) * 4u, 0.0f);
                for (int32_t t = 0; t < txt_len; ++t) {
                    h_pos[static_cast<size_t>(t) * 4u + 3u] = static_cast<float>(t);
                }
                for (int32_t r = 0; r < lat_h; ++r) {
                    for (int32_t c = 0; c < lat_w; ++c) {
                        size_t idx = (static_cast<size_t>(txt_len) + static_cast<size_t>(r) * static_cast<size_t>(lat_w) + static_cast<size_t>(c)) * 4u;
                        h_pos[idx + 1u] = static_cast<float>(r);
                        h_pos[idx + 2u] = static_cast<float>(c);
                    }
                }
                /* Phase F2-bidir: ref positions occupy [txt_len + n_img, txt_len + n_img_eff). */
                if (f2_bidir_ref > 0) {
                    memcpy(h_pos.data() + static_cast<size_t>(txt_len + n_img) * 4u,
                           eng->h_f2_ref_pos.data(),
                           static_cast<size_t>(f2_bidir_ref) * 4u * sizeof(float));
                }
                /* #322 P1: stream-ordered async copy + sync before vector destruction */
                e = cudaMemcpyAsync(eng->d_pos_joint, h_pos.data(), h_pos.size() * sizeof(float), cudaMemcpyHostToDevice, stream);
                if (e != cudaSuccess) return -15;
                e = cudaStreamSynchronize(stream);
                if (e != cudaSuccess) return -15;
                eng->cached_pos_h = lat_h;
                eng->cached_pos_w = lat_w;
                eng->cached_pos_t = txt_len;
                eng->cached_pos_r = f2_bidir_ref;
                eng->cached_pos_rgen = eng->ref_kv_gen;
            }

            /* Phase F2-bidir: img region spans target + bidir ref rows; FBC tracks target rows only. */
            const size_t img_bytes = static_cast<size_t>(n_img_eff) * static_cast<size_t>(eng->H) * 2u;
            const size_t target_img_bytes = static_cast<size_t>(n_img) * static_cast<size_t>(eng->H) * 2u;
            const size_t txt_bytes = static_cast<size_t>(txt_len) * static_cast<size_t>(eng->H) * 2u;
            const bool need_txt = !reuse_txt || !eng->txt_cache_valid || eng->cached_txt_len != txt_len;
            eng->last_txt_ms = 0.0;
            if (need_txt) {
                if (!txt_bf16) return -16;
                auto tt0 = std::chrono::steady_clock::now();
                e = fdit_bf16_gemm_bf16(eng->lt, txt_bf16, eng->txt_in.w, eng->d_txt_in_cache,
                                        eng->lt_ws, eng->lt_ws_bytes, txt_len, eng->H, eng->txt_in_dim, stream);
                if (e != cudaSuccess) return -18;
                eng->txt_cache_valid = true;
                eng->cached_txt_len = txt_len;
                e = cudaStreamSynchronize(stream);
                if (e != cudaSuccess) return -18;
                eng->last_txt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tt0).count();
            }

            if (eng->dype_enabled) {
                /* Update 192 B device LUT BEFORE optional CUDA Graph replay (zero recapture!). */
                e = eng->update_dype_lut_async(lat_h, lat_w, timestep_f32, 2000.0f, stream);
                if (e != cudaSuccess) return -14;
            }

            if (concept_step_active && eng->concept_mode == FDIT_CONCEPT_MODE_DETACHED &&
                !eng->concept_states_cache_valid) {
                e = fdit_bf16_gemm_bf16(eng->lt, eng->d_concept_raw, eng->txt_in.w, eng->d_concept_cache,
                                        eng->lt_ws, eng->lt_ws_bytes, eng->concept_detached_len,
                                        eng->H, eng->txt_in_dim, stream);
                if (e != cudaSuccess) return -18;
                eng->concept_states_cache_valid = true;
            }

            e = fdit_transpose_2d_bf16(x_in_bf16, eng->d_patch_tmp, eng->in_ch, n_img, stream);
            if (e != cudaSuccess) return -30;
            /* Phase F2-bidir: append pre-transposed ref patches after the target image rows. */
            if (f2_bidir_ref > 0) {
                e = cudaMemcpyAsync(static_cast<uint8_t*>(eng->d_patch_tmp) +
                                    static_cast<size_t>(n_img) * static_cast<size_t>(eng->in_ch) * 2u,
                                    eng->d_f2_ref_raw,
                                    static_cast<size_t>(f2_bidir_ref) * static_cast<size_t>(eng->in_ch) * 2u,
                                    cudaMemcpyDeviceToDevice, stream);
                if (e != cudaSuccess) return -30;
            }

            auto f2_body = [&](cudaStream_t st) -> int32_t {
                eng->eraser_attn_fire = false; /* top-of-body reset: graph replay never inherits a stale fire flag */
                cudaError_t be = cudaMemcpyAsync(eng->d_txt_states, eng->d_txt_in_cache, txt_bytes, cudaMemcpyDeviceToDevice, st);
                if (be != cudaSuccess) return -19;
                if (eng->nag_enabled && eng->nag_n_neg > 0 && eng->d_nag_txt_cache && eng->d_nag_txt_states) {
                    const size_t nb = static_cast<size_t>(eng->nag_n_neg) * static_cast<size_t>(eng->H) * 2u;
                    be = cudaMemcpyAsync(eng->d_nag_txt_states, eng->d_nag_txt_cache, nb, cudaMemcpyDeviceToDevice, st);
                    if (be != cudaSuccess) return -19;
                }
                if (concept_step_active && eng->concept_mode == FDIT_CONCEPT_MODE_DETACHED) {
                    const size_t cb = static_cast<size_t>(eng->concept_detached_len) * static_cast<size_t>(eng->H) * 2u;
                    be = cudaMemcpyAsync(eng->d_concept_states, eng->d_concept_cache, cb, cudaMemcpyDeviceToDevice, st);
                    if (be != cudaSuccess) return -19;
                }
                be = fdit_bf16_gemm_bf16(eng->lt, eng->d_patch_tmp, eng->emb_in_img.w, eng->d_img_tok,
                                         eng->lt_ws, eng->lt_ws_bytes, n_img_eff, eng->H, eng->in_ch, st);
                if (be != cudaSuccess) return -31;

                be = eng->compute_mod(eng->d_vec_img, eng->early_mod_img,  eng->d_mod_ei, st); if (be != cudaSuccess) return -32;
                be = eng->compute_mod(eng->d_vec_img, eng->early_mod_txt,  eng->d_mod_et, st); if (be != cudaSuccess) return -33;
                be = eng->compute_mod(eng->d_vec_img, eng->single_mod_img, eng->d_mod_si, st); if (be != cudaSuccess) return -34;

                const int32_t n_dres = static_cast<int32_t>(eng->f2_double_blocks.size());
                const int32_t n_dst  = static_cast<int32_t>(eng->f2_double_streamed.size());
                const int32_t n_sres = static_cast<int32_t>(eng->f2_single_blocks.size());
                const int32_t n_sst  = static_cast<int32_t>(eng->f2_single_streamed.size());
                const int32_t n_ref  = eng->ref_n_tok;
                const int32_t kv_tot_blks = n_dres + n_dst + n_sres + n_sst;
                if (n_ref > 0 && eng->ref_kv_offloaded && kv_tot_blks > 0) {
                    be = eng->kv_prefetch_h2d(0);
                    if (be != cudaSuccess) return -39;
                }
                bool s0_prefetched = false;

                for (int32_t i = 0; i < n_dres; ++i) {
                    if (!eng->stream_sync_mode && n_dst == 0 && n_sres == 0 && n_sst > 0 && i == n_dres - 1) {
                        be = eng->streamer.prefetch(0, eng->f2_single_streamed[0].pinned->ptr,
                                                    eng->f2_single_streamed[0].pinned->bytes);
                        if (be != cudaSuccess) return -100;
                        s0_prefetched = true;
                    }
                    if (n_ref > 0 && i + 1 < kv_tot_blks) {
                        be = eng->kv_prefetch_h2d(i + 1);
                        if (be != cudaSuccess) return -40 - i;
                    }
                    const void* kv_p = nullptr;
                    if (n_ref > 0) {
                        be = eng->kv_acquire_dev(i, st, &kv_p);
                        if (be != cudaSuccess) return -40 - i;
                    }
                    eng->eraser_attn_fire = eng->eraser_e_tap(eng->eraser_eff_mask, i);
                    be = eng->run_f2_double_block(eng->f2_double_blocks[static_cast<size_t>(i)], txt_len, n_img_eff, i < 2, st, kv_p, n_ref, (n_dst == 0 && i == n_dres - 1));
                    if (be != cudaSuccess) return -40 - i;
                    if (concept_step_active) {
                        const bool c_tap = (i < 64) && (((eng->concept_eff_mask >> i) & 1ULL) != 0ULL);
                        const bool c_det = (eng->concept_mode == FDIT_CONCEPT_MODE_DETACHED) && (i <= eng->concept_max_tap);
                        if (c_tap || c_det) {
                            be = eng->run_f2_double_concept_hook(
                                eng->f2_double_blocks[static_cast<size_t>(i)], txt_len, n_img,
                                c_tap, c_det, c_det && (i < eng->concept_max_tap), st);
                            if (be != cudaSuccess) return -40 - i;
                        }
                    }
                    if (n_ref > 0) {
                        be = eng->kv_release_dev(i, st);
                        if (be != cudaSuccess) return -40 - i;
                    }
                }
                if (n_dst > 0) {
                    be = eng->streamer.prefetch(0, eng->f2_double_streamed[0].pinned->ptr,
                                                eng->f2_double_streamed[0].pinned->bytes);
                    if (be != cudaSuccess) return -40;
                    for (int32_t si = 0; si < n_dst; ++si) {
                        const int cur = si & 1, nxt = cur ^ 1;
                        if (!eng->stream_sync_mode && si + 1 < n_dst) {
                            be = eng->streamer.prefetch(nxt, eng->f2_double_streamed[static_cast<size_t>(si + 1)].pinned->ptr,
                                                        eng->f2_double_streamed[static_cast<size_t>(si + 1)].pinned->bytes);
                            if (be != cudaSuccess) return -40 - (n_dres + si);
                        }
                        void* dev_p = nullptr;
                        be = eng->streamer.acquire(cur, st, &dev_p);
                        if (be != cudaSuccess) return -40 - (n_dres + si);
                        Flux2DoubleBlockW tmp = eng->f2_double_streamed[static_cast<size_t>(si)].rebase(static_cast<uint8_t*>(dev_p));
                        int32_t gi = n_dres + si;
                        if (n_ref > 0 && gi + 1 < kv_tot_blks) {
                            be = eng->kv_prefetch_h2d(gi + 1);
                            if (be != cudaSuccess) return -40 - gi;
                        }
                        const void* kv_p = nullptr;
                        if (n_ref > 0) {
                            be = eng->kv_acquire_dev(gi, st, &kv_p);
                            if (be != cudaSuccess) return -40 - gi;
                        }
                        eng->eraser_attn_fire = eng->eraser_e_tap(eng->eraser_eff_mask, gi);
                        be = eng->run_f2_double_block(tmp, txt_len, n_img_eff, gi < 2, st, kv_p, n_ref, (si == n_dst - 1));
                        if (be != cudaSuccess) return -40 - gi;
                        if (concept_step_active) {
                            const bool c_tap = (gi < 64) && (((eng->concept_eff_mask >> gi) & 1ULL) != 0ULL);
                            const bool c_det = (eng->concept_mode == FDIT_CONCEPT_MODE_DETACHED) && (gi <= eng->concept_max_tap);
                            if (c_tap || c_det) {
                                be = eng->run_f2_double_concept_hook(
                                    tmp, txt_len, n_img, c_tap, c_det, c_det && (gi < eng->concept_max_tap), st);
                                if (be != cudaSuccess) return -40 - gi;
                            }
                        }
                        if (n_ref > 0) {
                            be = eng->kv_release_dev(gi, st);
                            if (be != cudaSuccess) return -40 - gi;
                        }
                        be = eng->streamer.release(cur, st);
                        if (be != cudaSuccess) return -40 - gi;
                        if (eng->stream_sync_mode && si + 1 < n_dst) {
                            be = cudaStreamSynchronize(st);
                            if (be != cudaSuccess) return -40 - gi;
                            be = eng->streamer.prefetch(nxt, eng->f2_double_streamed[static_cast<size_t>(si + 1)].pinned->ptr,
                                                        eng->f2_double_streamed[static_cast<size_t>(si + 1)].pinned->bytes);
                            if (be != cudaSuccess) return -40 - gi;
                        }
                    }
                }

                be = cudaMemcpyAsync(eng->d_x_joint, eng->d_txt_states, txt_bytes, cudaMemcpyDeviceToDevice, st);
                if (be != cudaSuccess) return -50;
                be = cudaMemcpyAsync(static_cast<uint8_t*>(eng->d_x_joint) + txt_bytes,
                                     eng->d_img_tok, img_bytes, cudaMemcpyDeviceToDevice, st);
                if (be != cudaSuccess) return -51;

                if (need_txt) {
                    eng->fbc_valid = false; eng->fbc_consec = 0; eng->fbc_total_skips = 0; eng->fbc_last_l1 = -1.0f;
                }
                void* f2_img_joint = static_cast<uint8_t*>(eng->d_x_joint) + txt_bytes;
                bool fbc_skipped = false, fbc_record = false;
                bool prev_deferred_f2 = false;
                const int32_t kv_sbase = n_dres + n_dst;
                for (int32_t i = 0; i < n_sres; ++i) {
                    if (!eng->stream_sync_mode && n_sst > 0 && i == n_sres - 1 && !s0_prefetched && !(fbc_active && i == 0)) {
                        be = eng->streamer.prefetch(0, eng->f2_single_streamed[0].pinned->ptr,
                                                    eng->f2_single_streamed[0].pinned->bytes);
                        if (be != cudaSuccess) return -100 - n_sres;
                        s0_prefetched = true;
                    }
                    const int32_t kvi = kv_sbase + i;
                    const bool defer_kv_pf = (fbc_active && i == 0);
                    if (n_ref > 0 && !defer_kv_pf && kvi + 1 < kv_tot_blks) {
                        be = eng->kv_prefetch_h2d(kvi + 1);
                        if (be != cudaSuccess) return -100 - i;
                    }
                    const void* kv_p = nullptr;
                    if (n_ref > 0) {
                        be = eng->kv_acquire_dev(kvi, st, &kv_p);
                        if (be != cudaSuccess) return -100 - i;
                    }
                    bool is_bnd = (i < 2 || i >= eng->depth_single - 2);
                    const int32_t f2_li = kv_sbase + i;
                    const bool c_tap = concept_step_active && (f2_li < 64) && (((eng->concept_eff_mask >> f2_li) & 1ULL) != 0ULL);
                    const bool c_det = concept_step_active && (eng->concept_mode == FDIT_CONCEPT_MODE_DETACHED) && (f2_li <= eng->concept_max_tap);
                    const bool e_tap = eng->eraser_e_tap(eng->eraser_eff_mask, f2_li);
                    const bool fk_attn = c_tap || e_tap;
                    eng->eraser_attn_fire = e_tap;
                    bool defer_out = !c_det && !(fbc_active && i == 0) && (i + 1 < n_sres) && eng->f2_can_fuse_in(eng->f2_single_blocks[i + 1]);
                    be = eng->run_f2_single_block(eng->f2_single_blocks[static_cast<size_t>(i)], n_tot, is_bnd, st,
                                                  prev_deferred_f2, defer_out, kv_p, n_ref, fk_attn);
                    if (be != cudaSuccess) return -100 - i;
                    if (c_tap || c_det) {
                        be = eng->run_f2_single_concept_hook(
                            eng->f2_single_blocks[static_cast<size_t>(i)], txt_len, n_img,
                            c_tap, c_det, c_det && (f2_li < eng->concept_max_tap), st);
                        if (be != cudaSuccess) return -100 - i;
                    }
                    if (n_ref > 0) {
                        be = eng->kv_release_dev(kvi, st);
                        if (be != cudaSuccess) return -100 - i;
                    }
                    prev_deferred_f2 = defer_out;
                    if (fbc_active && i == 0) {
                        be = fbc_eval_after_b0(f2_img_joint, target_img_bytes, need_txt, fbc_skipped, fbc_record, st);
                        if (be != cudaSuccess) return -198;
                        if (fbc_skipped) break;
                        if (n_ref > 0 && kvi + 1 < kv_tot_blks) {
                            be = eng->kv_prefetch_h2d(kvi + 1);
                            if (be != cudaSuccess) return -100 - i;
                        }
                    }
                }
                if (!fbc_skipped && n_sst > 0) {
                    if (!s0_prefetched) {
                        be = eng->streamer.prefetch(0, eng->f2_single_streamed[0].pinned->ptr,
                                                    eng->f2_single_streamed[0].pinned->bytes);
                        if (be != cudaSuccess) return -100 - n_sres;
                    }
                    for (int32_t si = 0; si < n_sst; ++si) {
                        const int cur = si & 1, nxt = cur ^ 1;
                        const int32_t gi = n_sres + si;
                        const int32_t kvi = kv_sbase + gi;
                        const bool defer_pf = (fbc_active && gi == 0);
                        if (!eng->stream_sync_mode && !defer_pf && si + 1 < n_sst) {
                            be = eng->streamer.prefetch(nxt, eng->f2_single_streamed[static_cast<size_t>(si + 1)].pinned->ptr,
                                                        eng->f2_single_streamed[static_cast<size_t>(si + 1)].pinned->bytes);
                            if (be != cudaSuccess) return -100 - gi;
                        }
                        if (n_ref > 0 && !defer_pf && kvi + 1 < kv_tot_blks) {
                            be = eng->kv_prefetch_h2d(kvi + 1);
                            if (be != cudaSuccess) return -100 - gi;
                        }
                        void* dev_p = nullptr;
                        be = eng->streamer.acquire(cur, st, &dev_p);
                        if (be != cudaSuccess) return -100 - gi;
                        Flux2SingleBlockW tmp = eng->f2_single_streamed[static_cast<size_t>(si)].rebase(
                            static_cast<uint8_t*>(dev_p), eng->H, eng->mlp_h);
                        const void* kv_p = nullptr;
                        if (n_ref > 0) {
                            be = eng->kv_acquire_dev(kvi, st, &kv_p);
                            if (be != cudaSuccess) return -100 - gi;
                        }
                        bool is_bnd = (gi < 2 || gi >= eng->depth_single - 2);
                        const int32_t f2_li = kv_sbase + gi;
                        const bool c_tap = concept_step_active && (f2_li < 64) && (((eng->concept_eff_mask >> f2_li) & 1ULL) != 0ULL);
                        const bool c_det = concept_step_active && (eng->concept_mode == FDIT_CONCEPT_MODE_DETACHED) && (f2_li <= eng->concept_max_tap);
                        const bool e_tap = eng->eraser_e_tap(eng->eraser_eff_mask, f2_li);
                        const bool fk_attn = c_tap || e_tap;
                        eng->eraser_attn_fire = e_tap;
                        be = eng->run_f2_single_block(tmp, n_tot, is_bnd, st, false, false, kv_p, n_ref, fk_attn);
                        if (be != cudaSuccess) return -100 - gi;
                        if (c_tap || c_det) {
                            be = eng->run_f2_single_concept_hook(
                                tmp, txt_len, n_img, c_tap, c_det, c_det && (f2_li < eng->concept_max_tap), st);
                            if (be != cudaSuccess) return -100 - gi;
                        }
                        if (n_ref > 0) {
                            be = eng->kv_release_dev(kvi, st);
                            if (be != cudaSuccess) return -100 - gi;
                        }
                        be = eng->streamer.release(cur, st);
                        if (be != cudaSuccess) return -100 - gi;
                        if (defer_pf) {
                            be = fbc_eval_after_b0(f2_img_joint, target_img_bytes, need_txt, fbc_skipped, fbc_record, st);
                            if (be != cudaSuccess) return -198;
                            if (fbc_skipped) break;
                            if (!eng->stream_sync_mode && si + 1 < n_sst) {
                                be = eng->streamer.prefetch(nxt, eng->f2_single_streamed[static_cast<size_t>(si + 1)].pinned->ptr,
                                                            eng->f2_single_streamed[static_cast<size_t>(si + 1)].pinned->bytes);
                                if (be != cudaSuccess) return -100 - gi;
                            }
                            if (n_ref > 0 && kvi + 1 < kv_tot_blks) {
                                be = eng->kv_prefetch_h2d(kvi + 1);
                                if (be != cudaSuccess) return -100 - gi;
                            }
                        }
                        if (eng->stream_sync_mode && si + 1 < n_sst) {
                            be = cudaStreamSynchronize(st);
                            if (be != cudaSuccess) return -100 - gi;
                            be = eng->streamer.prefetch(nxt, eng->f2_single_streamed[static_cast<size_t>(si + 1)].pinned->ptr,
                                                        eng->f2_single_streamed[static_cast<size_t>(si + 1)].pinned->bytes);
                            if (be != cudaSuccess) return -100 - gi;
                        }
                    }
                }
                if (fbc_record) {
                    be = fdit_sub_bf16(f2_img_joint, eng->d_img_tok, eng->d_fbc_residual,
                                       static_cast<int32_t>(static_cast<int64_t>(n_img) * eng->H), st);
                    if (be != cudaSuccess) return -199;
                    eng->fbc_valid = true;
                    eng->fbc_consec = 0;
                }

                be = eng->compute_mod(eng->d_vec_img, eng->final_mod, eng->d_mod_fin, st);
                if (be != cudaSuccess) return -200;
                const uint8_t* mf_p = static_cast<const uint8_t*>(eng->d_mod_fin);
                const uint8_t* img_out_slice = static_cast<const uint8_t*>(eng->d_x_joint) + txt_bytes;
                be = fdit_adaln_bf16(img_out_slice, mf_p + static_cast<size_t>(eng->H) * 2u, mf_p,
                                     eng->d_out, n_img, eng->H, 1e-6f, st);
                if (be != cudaSuccess) return -201;
                be = fdit_bf16_gemm_bf16(eng->lt, eng->d_out, eng->final_lin.w, eng->d_patch_tmp,
                                         eng->lt_ws, eng->lt_ws_bytes, n_img, eng->in_ch, eng->H, st);
                if (be != cudaSuccess) return -202;
                return 0;
            };

            const bool can_graph = (reuse_txt != 0 && eng->txt_cache_valid && !need_txt);
            if (want_nv_1pass) {
                if (need_txt) eng->nv_ts_valid = false;
                eng->nv_1pass_active = eng->nv_ts_valid && !need_txt;
                eng->nv_1pass_record = !eng->nv_1pass_active;
            }
            /* Wave FD-W9 P0-1: probe the step cache BEFORE the DiT blocks -- a HIT forecasts the
             * output from the ring and skips the forward entirely; the ring is refreshed only
             * after a real miss. force_bypass covers LanPaint / concept / eraser inner steps +
             * new-texture boundaries + FBC conflicts + the final denoise step. */
            /* P1 fix: the terminal step is signalled by sig_next == 0 in BOTH modes (callers
             * pass sigmas[i+1], whose last entry is 0); timestep_f32 never reaches 0. */
            const bool sc_final_step = (next_sigma_f32 <= 0.0f);
            const int32_t sc_probe = eng->step_cache_probe(lat_h, lat_w, n_img,
                                                           concept_step_active || eraser_step_active || need_txt ||
                                                           fbc_active || sc_final_step,
                                                           !outer_capturing, stream);
            if (sc_probe != 1) {
                int32_t brc = run_body_with_optional_graph(can_graph && (!want_nv_1pass || eng->nv_1pass_active), f2_body);
                if (brc != 0) return brc;
                if (eng->nv_1pass_record) eng->nv_ts_valid = true;
                if (sc_probe == 2) eng->apply_step_cache(lat_h, lat_w, n_img, stream);
            }
            e = fdit_transpose_2d_bf16(eng->d_patch_tmp, out_bf16, n_img, eng->in_ch, stream);
            if (e != cudaSuccess) return -203;

            e = cudaStreamSynchronize(stream);
            sync_guard.active = false;
            if (e != cudaSuccess) return -204;
            /* FM-36: eraser stats AFTER the stream drains and OUTSIDE body_fn.
             * FM-36 hop-6 P1-4: on CUDA Graph replay the host fire counter never increments,
             * so fall back to the precomputed taps-per-step to keep stats from freezing. */
            if (eraser_step_active) {
                const int32_t fired = eng->eraser_graph_replay ? eng->eraser_taps_per_step
                                                               : eng->eraser_fire_cnt;
                /* FM-36 E1-v2c P0: a custom attn_cb never reaches run_attn()'s eraser overlay,
                 * so it must not inflate applied_steps/applied_blocks during graph replay. */
                if (eng->attn_cb == nullptr) {
                    if (fired > 0) ++eng->eraser_applied_steps;
                    eng->eraser_applied_blocks += fired;
                    eng->eraser_ref_aligned_last = eng->eraser_ref_aligned_now ? 1 : 0;
                }
            }
            if (concept_step_active) {
                eng->concept_accum_steps += 1;
                eng->concept_accum_taps += eng->concept_taps_per_step;
                eng->concept_total_weight += static_cast<double>(eng->concept_taps_per_step) *
                                             static_cast<double>(eng->concept_step_weight);
            }
            eng->last_forward_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return 0;
        }

        /* 1. Time embeddings (t, 0, and optional next_sigma for flow_map SD; distinct pinned slots #282 P1-1!) */
        sync_guard.active = true;
        e = eng->embed_time(0, timestep_f32, eng->time_in_0, eng->time_in_1, eng->d_vec_img, stream);
        if (e != cudaSuccess) return -10;
        e = eng->embed_time(1, 0.0f, eng->time_in_0, eng->time_in_1, eng->d_vec_zero, stream);
        if (e != cudaSuccess) return -11;
        if (eng->flow_map) {
            e = eng->embed_time(2, next_sigma_f32, eng->ref_time_in_0, eng->ref_time_in_1, eng->d_vec_tgt, stream);
            if (e != cudaSuccess) return -12;
            e = fdit_add_bf16(eng->d_vec_img, eng->d_vec_tgt, eng->d_vec_img, eng->H, stream);
            if (e != cudaSuccess) return -13;
            e = fdit_add_bf16(eng->d_vec_zero, eng->d_vec_tgt, eng->d_vec_zero, eng->H, stream);
            if (e != cudaSuccess) return -14;
        }

        if (eng->dype_enabled) {
            e = eng->update_dype_lut_async(lat_h, lat_w, timestep_f32, 10000.0f, stream);
            if (e != cudaSuccess) return -14;
        }

        /* 2. Build & cache 4-axis RoPE position IDs on GPU (0 upload cost on steady steps; #322 P1 stream-safe!)
         *    Joint order matches BFL/ComfyUI Flux3: [image (l=0), image_cond (l=-1-i), text (l=0..T-1)]. */
        if (eng->cached_pos_h != lat_h || eng->cached_pos_w != lat_w || eng->cached_pos_t != txt_len ||
            eng->cached_pos_r != f3_n_ref || eng->cached_pos_rgen != eng->f3_ref_gen) {
            std::vector<float> h_pos(static_cast<size_t>(n_tot) * 4u, 0.0f);
            for (int32_t r = 0; r < lat_h; ++r) {
                for (int32_t c = 0; c < lat_w; ++c) {
                    size_t idx = (static_cast<size_t>(r) * static_cast<size_t>(lat_w) + static_cast<size_t>(c)) * 4u;
                    h_pos[idx + 1] = static_cast<float>(r) * 0.5f; /* image_rope_scale = 0.5 */
                    h_pos[idx + 2] = static_cast<float>(c) * 0.5f;
                }
            }
            if (f3_n_ref > 0) {
                memcpy(h_pos.data() + static_cast<size_t>(n_img) * 4u,
                       eng->h_f3_ref_pos.data(),
                       static_cast<size_t>(f3_n_ref) * 4u * sizeof(float));
            }
            const size_t txt_off_tok = static_cast<size_t>(n_img) + static_cast<size_t>(f3_n_ref);
            for (int32_t t = 0; t < txt_len; ++t) {
                h_pos[(txt_off_tok + static_cast<size_t>(t)) * 4u + 3u] = static_cast<float>(t);
            }
            e = cudaMemcpyAsync(eng->d_pos_joint, h_pos.data(), h_pos.size() * sizeof(float), cudaMemcpyHostToDevice, stream);
            if (e != cudaSuccess) return -15;
            e = cudaMemcpyAsync(eng->d_pos_txt, h_pos.data() + txt_off_tok * 4u,
                                static_cast<size_t>(txt_len) * 4u * sizeof(float), cudaMemcpyHostToDevice, stream);
            if (e != cudaSuccess) return -15;
            e = cudaStreamSynchronize(stream);
            if (e != cudaSuccess) return -15;
            eng->cached_pos_h = lat_h;
            eng->cached_pos_w = lat_w;
            eng->cached_pos_t = txt_len;
            eng->cached_pos_r = f3_n_ref;
            eng->cached_pos_rgen = eng->f3_ref_gen;
        }

        /* 3. Text & image_cond early blocks (5x): cached once on Base (!flow_map), re-modulated per step on Distilled!
         *    flow_map FLUX.3 SD: cache txt_in projection in d_txt_in_cache (so reuse_txt=1 with
         *    txt_bf16=nullptr works on steps 1..N-1 and skips txt_in GEMM), then run 5x
         *    txt_mode_blocks inside f3_body with the step's updated d_vec_zero (next_sigma) so
         *    FDIT_CUDA_GRAPH=1 also captures flow_map steps cleanly! */
        const bool need_txt = !reuse_txt || !eng->txt_cache_valid || eng->cached_txt_len != txt_len;
        const bool need_ref = (f3_n_ref > 0) && (eng->flow_map || !eng->f3_ref_states_valid);
        eng->last_txt_ms = 0.0;
        if (need_txt || need_ref) {
            eng->nv_1pass_active = false;
            eng->nv_1pass_record = false;
        }
        if (need_txt) {
            if (!txt_bf16) return -16;
            auto tt0 = std::chrono::steady_clock::now();
            if (eng->flow_map) {
                e = fdit_bf16_gemm_bf16(eng->lt, txt_bf16, eng->txt_in.w, eng->d_txt_in_cache,
                                        eng->lt_ws, eng->lt_ws_bytes, txt_len, eng->H, eng->txt_in_dim, stream);
                if (e != cudaSuccess) return -18;
            } else {
                e = fdit_bf16_gemm_bf16(eng->lt, txt_bf16, eng->txt_in.w, eng->d_txt_states,
                                        eng->lt_ws, eng->lt_ws_bytes, txt_len, eng->H, eng->txt_in_dim, stream);
                if (e != cudaSuccess) return -18;
                e = eng->compute_mod(eng->d_vec_zero, eng->early_mod_txt, eng->d_mod_et, stream);
                if (e != cudaSuccess) return -19;
                if (eraser_step_active) eng->eraser_set_layout(0, 0, 0, txt_len, 0, 0);
                for (size_t i = 0; i < eng->txt_blocks.size(); ++i) {
                    eng->eraser_attn_fire = eng->eraser_e_tap(eng->eraser_early_mask, static_cast<int32_t>(i));
                    e = eng->run_block(eng->txt_blocks[i], eng->d_txt_states,
                                       txt_len, txt_len, eng->d_mod_et, nullptr, eng->d_pos_txt, true, stream);
                    if (e != cudaSuccess) return -20 - static_cast<int32_t>(i);
                }
                if (!eng->txt_streamed.empty()) {
                    int32_t trc = run_f3_block_stream_seq(
                        eng->txt_streamed, static_cast<int32_t>(eng->txt_blocks.size()), eng->depth_early, false,
                        eng->d_txt_states, txt_len, txt_len, eng->d_mod_et, nullptr, eng->d_pos_txt, stream, -20,
                        eng->eraser_early_mask);
                    if (trc != 0) return trc;
                }
            }
            eng->txt_cache_valid = true;
            eng->cached_txt_len = txt_len;
            cudaStreamSynchronize(stream);
            eng->last_txt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tt0).count();
        }
        if (need_ref) {
            e = fdit_bf16_gemm_bf16(eng->lt, eng->d_f3_ref_raw, eng->emb_in_img_cond.w, eng->d_f3_ref_states,
                                    eng->lt_ws, eng->lt_ws_bytes, f3_n_ref, eng->H, eng->in_ch, stream);
            if (e != cudaSuccess) return -60;
            e = eng->compute_mod(eng->d_vec_zero, eng->early_mod_img_cond, eng->d_mod_ec, stream);
            if (e != cudaSuccess) return -61;
            if (eraser_step_active) {
                const int32_t r0t = std::min(eng->f3_ref0_tok, n_img);
                const int32_t r0u = eng->eraser_ref_aligned() ? r0t : 0;
                eng->eraser_set_layout(0, f3_n_ref, 0, 0, 0, r0u);
            }
            for (size_t i = 0; i < eng->img_cond_blocks.size(); ++i) {
                eng->eraser_attn_fire = eng->eraser_e_tap(eng->eraser_early_mask, static_cast<int32_t>(i));
                e = eng->run_block(eng->img_cond_blocks[i], eng->d_f3_ref_states,
                                   f3_n_ref, f3_n_ref, eng->d_mod_ec, nullptr, eng->d_f3_ref_pos, true, stream);
                if (e != cudaSuccess) return -62 - static_cast<int32_t>(i);
            }
            if (!eng->img_cond_streamed.empty()) {
                int32_t rrc = run_f3_block_stream_seq(
                    eng->img_cond_streamed, static_cast<int32_t>(eng->img_cond_blocks.size()), eng->depth_early, false,
                    eng->d_f3_ref_states, f3_n_ref, f3_n_ref, eng->d_mod_ec, nullptr, eng->d_f3_ref_pos, stream, -62,
                    eng->eraser_early_mask);
                if (rrc != 0) return rrc;
            }
            eng->f3_ref_states_valid = !eng->flow_map;
        }
        /* FM-36 hop-6 P1-3: clear any stale per-block fire flag left by the preceding txt/ref
         * early-block loops so the detached ConceptAttention slice can never inherit an eraser
         * tap (which would bias its attention and break the -72 error contract). */
        eng->eraser_attn_fire = false;
        if (concept_step_active && eng->concept_mode == FDIT_CONCEPT_MODE_DETACHED &&
            (eng->flow_map || !eng->concept_states_cache_valid)) {
            FditFlux3Engine::Nv1PassSuppress sup{eng};
            const int32_t nc = eng->concept_detached_len;
            const size_t hb = static_cast<size_t>(eng->H) * 2u;
            e = fdit_bf16_gemm_bf16(eng->lt, eng->d_concept_raw, eng->txt_in.w, eng->d_concept_cache,
                                    eng->lt_ws, eng->lt_ws_bytes, nc, eng->H, eng->txt_in_dim, stream);
            if (e != cudaSuccess) return -70;
            e = eng->compute_mod(eng->d_vec_zero, eng->early_mod_txt, eng->d_mod_et, stream);
            if (e != cudaSuccess) return -71;
            auto run_early_slice = [&](int32_t s_tok, int32_t len_tok) -> int32_t {
                void* x_sl = static_cast<uint8_t*>(eng->d_concept_cache) + static_cast<size_t>(s_tok) * hb;
                const float* p_sl = eng->d_concept_pos + static_cast<size_t>(s_tok) * 4u;
                for (size_t bi = 0; bi < eng->txt_blocks.size(); ++bi) {
                    cudaError_t ce = eng->run_block(
                        eng->txt_blocks[bi], x_sl, len_tok, len_tok, eng->d_mod_et, nullptr, p_sl, true, stream);
                    if (ce != cudaSuccess) return -72 - static_cast<int32_t>(bi);
                }
                if (!eng->txt_streamed.empty()) {
                    int32_t trc = run_f3_block_stream_seq(
                        eng->txt_streamed, static_cast<int32_t>(eng->txt_blocks.size()), eng->depth_early, false,
                        x_sl, len_tok, len_tok, eng->d_mod_et, nullptr, p_sl, stream, -72);
                    if (trc != 0) return trc;
                }
                return 0;
            };
            if (eng->concept_spans_disjoint) {
                for (int32_t c = 0; c < eng->concept_num; ++c) {
                    const int32_t lo = eng->concept_span_starts[c];
                    const int32_t hi = eng->concept_span_ends[c];
                    int32_t crc = run_early_slice(lo, hi - lo);
                    if (crc != 0) return crc;
                }
            } else {
                int32_t crc = run_early_slice(0, nc);
                if (crc != 0) return crc;
            }
            eng->concept_states_cache_valid = !eng->flow_map;
        }

        /* 4. Image input patch transpose (kept outside CUDA Graph so caller pointers may vary freely!) */
        e = fdit_transpose_2d_bf16(x_in_bf16, eng->d_patch_tmp, eng->in_ch, n_img, stream);
        if (e != cudaSuccess) return -30;

        auto f3_body = [&](cudaStream_t st) -> int32_t {
            eng->eraser_attn_fire = false; /* top-of-body reset: graph replay never inherits a stale fire flag */
            cudaError_t be = cudaSuccess;
            if (eng->flow_map) {
                const size_t txt_in_bytes = static_cast<size_t>(txt_len) * static_cast<size_t>(eng->H) * 2u;
                be = cudaMemcpyAsync(eng->d_txt_states, eng->d_txt_in_cache, txt_in_bytes, cudaMemcpyDeviceToDevice, st);
                if (be != cudaSuccess) return -19;
                be = eng->compute_mod(eng->d_vec_zero, eng->early_mod_txt, eng->d_mod_et, st);
                if (be != cudaSuccess) return -19;
                if (eraser_step_active) eng->eraser_set_layout(0, 0, 0, txt_len, 0, 0);
                for (size_t i = 0; i < eng->txt_blocks.size(); ++i) {
                    eng->eraser_attn_fire = eng->eraser_e_tap(eng->eraser_early_mask, static_cast<int32_t>(i));
                    be = eng->run_block(eng->txt_blocks[i], eng->d_txt_states,
                                        txt_len, txt_len, eng->d_mod_et, nullptr, eng->d_pos_txt, true, st);
                    if (be != cudaSuccess) return -20 - static_cast<int32_t>(i);
                }
                if (!eng->txt_streamed.empty()) {
                    int32_t trc = run_f3_block_stream_seq(
                        eng->txt_streamed, static_cast<int32_t>(eng->txt_blocks.size()), eng->depth_early, false,
                        eng->d_txt_states, txt_len, txt_len, eng->d_mod_et, nullptr, eng->d_pos_txt, st, -20,
                        eng->eraser_early_mask);
                    if (trc != 0) return trc;
                }
            }
            /* [P1-2] reset after the flow_map txt loop so per-block eraser taps never leak into
             * the image/single blocks of the same step (belt-and-suspenders with top-of-body). */
            eng->eraser_attn_fire = false;
            be = fdit_bf16_gemm_bf16(eng->lt, eng->d_patch_tmp, eng->emb_in_img.w, eng->d_img_tok,
                                     eng->lt_ws, eng->lt_ws_bytes, n_img, eng->H, eng->in_ch, st);
            if (be != cudaSuccess) return -31;
            if (concept_step_active && eng->concept_mode == FDIT_CONCEPT_MODE_DETACHED) {
                const size_t cb = static_cast<size_t>(eng->concept_detached_len) * static_cast<size_t>(eng->H) * 2u;
                be = cudaMemcpyAsync(eng->d_concept_states, eng->d_concept_cache, cb, cudaMemcpyDeviceToDevice, st);
                if (be != cudaSuccess) return -79;
            }

            /* 5. Compute image early modulation + single-stream modulations */
            be = eng->compute_mod(eng->d_vec_img,  eng->early_mod_img,  eng->d_mod_ei, st); if (be != cudaSuccess) return -32;
            be = eng->compute_mod(eng->d_vec_img,  eng->single_mod_img, eng->d_mod_si, st); if (be != cudaSuccess) return -33;
            if (f3_n_ref > 0) {
                be = eng->compute_mod(eng->d_vec_zero, eng->single_mod_img_cond, eng->d_mod_sc, st);
                if (be != cudaSuccess) return -35;
            }
            be = eng->compute_mod(eng->d_vec_zero, eng->single_mod_txt, eng->d_mod_st, st); if (be != cudaSuccess) return -34;

            /* 6. 5x content_mode_blocks.image (image-only self-attention; always dense boundary blocks) */
            const int32_t n_ires = static_cast<int32_t>(eng->img_blocks.size());
            const int32_t n_ist  = static_cast<int32_t>(eng->img_streamed.size());
            const int32_t n_sres = static_cast<int32_t>(eng->single_blocks.size());
            const int32_t n_sst  = static_cast<int32_t>(eng->single_streamed.size());
            bool s0_prefetched = false;

            if (eraser_step_active) eng->eraser_set_layout(n_img, 0, 0, 0, 0, 0);
            bool prev_deferred = false;
            for (int32_t i = 0; i < n_ires; ++i) {
                if (!eng->stream_sync_mode && n_ist == 0 && n_sres == 0 && n_sst > 0 && i == n_ires - 1) {
                    be = eng->streamer.prefetch(0, eng->single_streamed[0].pinned->ptr,
                                                eng->single_streamed[0].pinned->bytes);
                    if (be != cudaSuccess) return -100;
                    s0_prefetched = true;
                }
                bool defer_out = (i + 1 < n_ires) && eng->f3_can_fuse_in(eng->img_blocks[i + 1]);
                eng->eraser_attn_fire = eng->eraser_e_tap(eng->eraser_early_mask, i);
                be = eng->run_block(eng->img_blocks[static_cast<size_t>(i)], eng->d_img_tok,
                                    n_img, n_img, eng->d_mod_ei, nullptr, eng->d_pos_joint, true, st,
                                    prev_deferred, defer_out);
                if (be != cudaSuccess) return -40 - i;
                prev_deferred = defer_out;
            }
            if (n_ist > 0) {
                int32_t irc = run_f3_block_stream_seq(
                    eng->img_streamed, n_ires, eng->depth_early, false,
                    eng->d_img_tok, n_img, n_img, eng->d_mod_ei, nullptr, eng->d_pos_joint, st, -40,
                    eng->eraser_early_mask);
                if (irc != 0) return irc;
            }
            /* FM-36 P0-2: re-establish the JOINT layout right before single_blocks so the early
             * txt/img_cond groups can never leave a stale layout behind (txt_suppress_bias &
             * suppress_ref would otherwise be dead on every F3 single block). */
            if (eraser_step_active) {
                const int32_t r0t = std::min(eng->f3_ref0_tok, n_img);
                const int32_t r0u = eng->eraser_ref_aligned_now ? r0t : 0;
                eng->eraser_set_layout(n_img, 0, n_img + f3_n_ref, n_tot, n_img, n_img + r0u);
            }

            /* 7. Concatenate [image, (image_cond), txt] -> d_x_joint */
            size_t img_bytes = static_cast<size_t>(n_img) * static_cast<size_t>(eng->H) * 2u;
            size_t ref_bytes = static_cast<size_t>(f3_n_ref) * static_cast<size_t>(eng->H) * 2u;
            size_t txt_bytes = static_cast<size_t>(txt_len) * static_cast<size_t>(eng->H) * 2u;
            be = cudaMemcpyAsync(eng->d_x_joint, eng->d_img_tok, img_bytes, cudaMemcpyDeviceToDevice, st);
            if (be != cudaSuccess) return -50;
            if (f3_n_ref > 0) {
                be = cudaMemcpyAsync(static_cast<uint8_t*>(eng->d_x_joint) + img_bytes,
                                     eng->d_f3_ref_states, ref_bytes, cudaMemcpyDeviceToDevice, st);
                if (be != cudaSuccess) return -52;
            }
            be = cudaMemcpyAsync(static_cast<uint8_t*>(eng->d_x_joint) + img_bytes + ref_bytes,
                                 eng->d_txt_states, txt_bytes, cudaMemcpyDeviceToDevice, st);
            if (be != cudaSuccess) return -51;

            /* 8. 28x single_blocks (joint [image, (image_cond), txt] self-attention + optional First-Block Cache!) */
            const bool reset_cond = need_txt || need_ref;
            if (reset_cond) {
                eng->fbc_valid = false; eng->fbc_consec = 0; eng->fbc_total_skips = 0; eng->fbc_last_l1 = -1.0f;
            }
            bool fbc_skipped = false, fbc_record = false;
            bool prev_deferred_s = false;
            for (int32_t i = 0; i < n_sres; ++i) {
                if (!eng->stream_sync_mode && n_sst > 0 && i == n_sres - 1 && !s0_prefetched && !(fbc_active && i == 0)) {
                    be = eng->streamer.prefetch(0, eng->single_streamed[0].pinned->ptr,
                                                eng->single_streamed[0].pinned->bytes);
                    if (be != cudaSuccess) return -100 - n_sres;
                    s0_prefetched = true;
                }
                bool is_bnd = (i < 2 || i >= eng->depth_single - 2);
                const bool c_tap = concept_step_active && (i < 64) && (((eng->concept_eff_mask >> i) & 1ULL) != 0ULL);
                const bool c_det = concept_step_active && (eng->concept_mode == FDIT_CONCEPT_MODE_DETACHED) && (i <= eng->concept_max_tap);
                /* FM-36: eraser taps force the attention path to stay unfused (force_keep_attn). */
                const bool e_tap = eng->eraser_e_tap(eng->eraser_eff_mask, i);
                const bool fk_attn = c_tap || e_tap;
                eng->eraser_attn_fire = e_tap;
                bool defer_out = !c_det && (f3_n_ref == 0) && !(fbc_active && i == 0) && (i + 1 < n_sres) &&
                                 eng->f3_can_fuse_in(eng->single_blocks[i + 1]);
                if (f3_n_ref > 0) {
                    be = eng->run_block(eng->single_blocks[static_cast<size_t>(i)], eng->d_x_joint,
                                        n_tot, n_img, eng->d_mod_si, eng->d_mod_sc, eng->d_pos_joint, is_bnd, st,
                                        false, false, f3_n_ref, eng->d_mod_st, fk_attn);
                } else {
                    be = eng->run_block(eng->single_blocks[static_cast<size_t>(i)], eng->d_x_joint,
                                        n_tot, n_img, eng->d_mod_si, eng->d_mod_st, eng->d_pos_joint, is_bnd, st,
                                        prev_deferred_s, defer_out, 0, nullptr, fk_attn);
                }
                if (be != cudaSuccess) return -100 - i;
                if (c_tap || c_det) {
                    be = eng->run_f3_concept_hook(
                        eng->single_blocks[static_cast<size_t>(i)], n_img, n_img + f3_n_ref, txt_len,
                        c_tap, c_det, c_det && (i < eng->concept_max_tap), st);
                    if (be != cudaSuccess) return -100 - i;
                }
                prev_deferred_s = defer_out;
                if (fbc_active && i == 0) {
                    be = fbc_eval_after_b0(eng->d_x_joint, img_bytes, reset_cond, fbc_skipped, fbc_record, st);
                    if (be != cudaSuccess) return -198;
                    if (fbc_skipped) break;
                }
            }
            if (!fbc_skipped && n_sst > 0) {
                if (!s0_prefetched) {
                    be = eng->streamer.prefetch(0, eng->single_streamed[0].pinned->ptr,
                                                eng->single_streamed[0].pinned->bytes);
                    if (be != cudaSuccess) return -100 - n_sres;
                }
                for (int32_t si = 0; si < n_sst; ++si) {
                    const int cur = si & 1, nxt = cur ^ 1;
                    const int32_t gi = n_sres + si;
                    const bool defer_pf = (fbc_active && gi == 0);
                    if (!eng->stream_sync_mode && !defer_pf && si + 1 < n_sst) {
                        be = eng->streamer.prefetch(nxt, eng->single_streamed[static_cast<size_t>(si + 1)].pinned->ptr,
                                                    eng->single_streamed[static_cast<size_t>(si + 1)].pinned->bytes);
                        if (be != cudaSuccess) return -100 - gi;
                    }
                    void* dev_p = nullptr;
                    be = eng->streamer.acquire(cur, st, &dev_p);
                    if (be != cudaSuccess) return -100 - gi;
                    Flux3BlockW tmp = eng->single_streamed[static_cast<size_t>(si)].rebase(static_cast<uint8_t*>(dev_p));
                    bool is_bnd = (gi < 2 || gi >= eng->depth_single - 2);
                    const bool c_tap = concept_step_active && (gi < 64) && (((eng->concept_eff_mask >> gi) & 1ULL) != 0ULL);
                    const bool c_det = concept_step_active && (eng->concept_mode == FDIT_CONCEPT_MODE_DETACHED) && (gi <= eng->concept_max_tap);
                    const bool e_tap = eng->eraser_e_tap(eng->eraser_eff_mask, gi);
                    const bool fk_attn = c_tap || e_tap;
                    eng->eraser_attn_fire = e_tap;
                    if (f3_n_ref > 0) {
                        be = eng->run_block(tmp, eng->d_x_joint, n_tot, n_img, eng->d_mod_si, eng->d_mod_sc,
                                            eng->d_pos_joint, is_bnd, st, false, false, f3_n_ref, eng->d_mod_st, fk_attn);
                    } else {
                        be = eng->run_block(tmp, eng->d_x_joint, n_tot, n_img, eng->d_mod_si, eng->d_mod_st,
                                            eng->d_pos_joint, is_bnd, st, false, false, 0, nullptr, fk_attn);
                    }
                    if (be != cudaSuccess) return -100 - gi;
                    if (c_tap || c_det) {
                        be = eng->run_f3_concept_hook(
                            tmp, n_img, n_img + f3_n_ref, txt_len,
                            c_tap, c_det, c_det && (gi < eng->concept_max_tap), st);
                        if (be != cudaSuccess) return -100 - gi;
                    }
                    be = eng->streamer.release(cur, st);
                    if (be != cudaSuccess) return -100 - gi;
                    if (defer_pf) {
                        be = fbc_eval_after_b0(eng->d_x_joint, img_bytes, reset_cond, fbc_skipped, fbc_record, st);
                        if (be != cudaSuccess) return -198;
                        if (fbc_skipped) break;
                        if (!eng->stream_sync_mode && si + 1 < n_sst) {
                            be = eng->streamer.prefetch(nxt, eng->single_streamed[static_cast<size_t>(si + 1)].pinned->ptr,
                                                        eng->single_streamed[static_cast<size_t>(si + 1)].pinned->bytes);
                            if (be != cudaSuccess) return -100 - gi;
                        }
                    }
                    if (eng->stream_sync_mode && si + 1 < n_sst) {
                        be = cudaStreamSynchronize(st);
                        if (be != cudaSuccess) return -100 - gi;
                        be = eng->streamer.prefetch(nxt, eng->single_streamed[static_cast<size_t>(si + 1)].pinned->ptr,
                                                    eng->single_streamed[static_cast<size_t>(si + 1)].pinned->bytes);
                        if (be != cudaSuccess) return -100 - gi;
                    }
                }
            }
            if (fbc_record) {
                be = fdit_sub_bf16(eng->d_x_joint, eng->d_img_tok, eng->d_fbc_residual,
                                   static_cast<int32_t>(static_cast<int64_t>(n_img) * eng->H), st);
                if (be != cudaSuccess) return -199;
                eng->fbc_valid = true;
                eng->fbc_consec = 0;
            }

            /* 9. FinalLayer (image tokens only): adaLN(shift, scale) -> linear -> [HW, 128] */
            be = eng->compute_mod(eng->d_vec_img, eng->final_mod, eng->d_mod_fin, st);
            if (be != cudaSuccess) return -200;
            const uint8_t* mf_p = static_cast<const uint8_t*>(eng->d_mod_fin);
            be = fdit_adaln_bf16(eng->d_x_joint, mf_p + static_cast<size_t>(eng->H) * 2, mf_p,
                                 eng->d_out, n_img, eng->H, 1e-6f, st);
            if (be != cudaSuccess) return -201;
            be = fdit_bf16_gemm_bf16(eng->lt, eng->d_out, eng->final_lin.w, eng->d_patch_tmp,
                                     eng->lt_ws, eng->lt_ws_bytes, n_img, eng->in_ch, eng->H, st);
            if (be != cudaSuccess) return -202;
            return 0;
        };

        const bool can_graph = (reuse_txt != 0 && eng->txt_cache_valid && !need_txt &&
                                (f3_n_ref == 0 || (eng->f3_ref_states_valid && !need_ref)));
        if (want_nv_1pass) {
            if (need_txt || need_ref) eng->nv_ts_valid = false;
            eng->nv_1pass_active = eng->nv_ts_valid && !need_txt && !need_ref;
            eng->nv_1pass_record = !eng->nv_1pass_active;
        }
        /* Wave FD-W9 P0-1: probe the step cache BEFORE the DiT blocks -- a HIT forecasts the
         * output from the ring and skips the forward entirely; the ring is refreshed only
         * after a real miss. force_bypass covers LanPaint / concept / eraser inner steps +
         * new-texture boundaries + need_ref + FBC conflicts + the final denoise step. */
        /* P1 fix: the terminal step is signalled by sig_next == 0 in BOTH modes (callers
         * pass sigmas[i+1], whose last entry is 0); timestep_f32 never reaches 0. */
        const bool sc_final_step = (next_sigma_f32 <= 0.0f);
        const int32_t sc_probe = eng->step_cache_probe(lat_h, lat_w, n_img,
                                                       concept_step_active || eraser_step_active || need_txt ||
                                                       need_ref || fbc_active || sc_final_step,
                                                       !outer_capturing, stream);
        if (sc_probe != 1) {
            int32_t brc = run_body_with_optional_graph(can_graph && (!want_nv_1pass || eng->nv_1pass_active), f3_body);
            if (brc != 0) return brc;
            if (eng->nv_1pass_record) eng->nv_ts_valid = true;
            if (sc_probe == 2) eng->apply_step_cache(lat_h, lat_w, n_img, stream);
        }
        e = fdit_transpose_2d_bf16(eng->d_patch_tmp, out_bf16, n_img, eng->in_ch, stream);
        if (e != cudaSuccess) return -203;

        e = cudaStreamSynchronize(stream);
        sync_guard.active = false;
        if (e != cudaSuccess) return -204;
        /* FM-36: eraser stats AFTER the stream drains and OUTSIDE body_fn.
         * FM-36 hop-6 P1-4: on CUDA Graph replay the host fire counter never increments,
         * so fall back to the precomputed taps-per-step to keep stats from freezing. */
        if (eraser_step_active) {
            const int32_t fired = eng->eraser_graph_replay ? eng->eraser_taps_per_step
                                                           : eng->eraser_fire_cnt;
            /* FM-36 E1-v2c P0: a custom attn_cb never reaches run_attn()'s eraser overlay,
             * so it must not inflate applied_steps/applied_blocks during graph replay. */
            if (eng->attn_cb == nullptr) {
                if (fired > 0) ++eng->eraser_applied_steps;
                eng->eraser_applied_blocks += fired;
                eng->eraser_ref_aligned_last = eng->eraser_ref_aligned_now ? 1 : 0;
            }
            /* FM-36 P1-3: reset the per-block fire flag AFTER the body drains so no stale
             * eraser_attn_fire can survive into a later forward (belt-and-suspenders with the
             * start-of-forward reset; covers early-return paths that skip it). */
            eng->eraser_attn_fire = false;
            eng->eraser_step_on = false;
        }
        if (concept_step_active) {
            eng->concept_accum_steps += 1;
            eng->concept_accum_taps += eng->concept_taps_per_step;
            eng->concept_total_weight += static_cast<double>(eng->concept_taps_per_step) *
                                         static_cast<double>(eng->concept_step_weight);
        }
        eng->last_forward_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    } catch (...) {
        return -99;
    }
}

FDIT_API int32_t fdit_flux3_has_image_cond(const FditFlux3Engine* engine) {
    if (!engine) return 0;
    return (engine->arch == FDIT_ARCH_FLUX3 && engine->has_image_cond) ? 1 : 0;
}

FDIT_API void fdit_flux3_clear_ref_latents(FditFlux3Engine* engine) {
    if (!engine) return;
    engine->clear_f3_refs();
}

FDIT_API int32_t fdit_flux3_set_ref_latents(
    FditFlux3Engine* engine,
    const void* const* ref_latents_bf16,
    const int32_t* ref_h,
    const int32_t* ref_w,
    int32_t num_refs,
    int32_t is_device_ptr,
    cudaStream_t stream)
{
    if (!engine) return -1;
    if (engine->arch != FDIT_ARCH_FLUX3 || !engine->has_image_cond) return -2;
    if (num_refs < 0 || num_refs > 64) return -1;
    if (num_refs == 0) {
        engine->clear_f3_refs();
        return 0;
    }
    if (!ref_latents_bf16 || !ref_h || !ref_w) return -1;

    int64_t n_ref64 = 0;
    int64_t max_hw = 0;
    for (int32_t i = 0; i < num_refs; ++i) {
        if (!ref_latents_bf16[i] || ref_h[i] <= 0 || ref_w[i] <= 0 ||
            ref_h[i] > 1024 || ref_w[i] > 1024) {
            return -1;
        }
        if (is_device_ptr != 0 && (reinterpret_cast<uintptr_t>(ref_latents_bf16[i]) & 1u) != 0u) {
            return -2;
        }
        const int64_t hw = static_cast<int64_t>(ref_h[i]) * static_cast<int64_t>(ref_w[i]);
        if (hw > max_hw) max_hw = hw;
        n_ref64 += hw;
        if (n_ref64 > 262144) return -2;
    }
    const int32_t n_ref = static_cast<int32_t>(n_ref64);

    try {
        if (engine->lt_warmup_thread.joinable()) engine->lt_warmup_thread.join();
        engine->clear_f3_refs();

        const size_t raw_bytes = static_cast<size_t>(n_ref) * static_cast<size_t>(engine->in_ch) * 2u;
        const size_t st_bytes  = static_cast<size_t>(n_ref) * static_cast<size_t>(engine->H) * 2u;
        const size_t pos_bytes = static_cast<size_t>(n_ref) * 4u * sizeof(float);

        void* d_stage = nullptr;
        struct RefCleanup {
            FditFlux3Engine* eng;
            void** stage;
            cudaStream_t st;
            bool sync_needed = false;
            bool keep = false;
            ~RefCleanup() {
                if (sync_needed) (void)cudaStreamSynchronize(st);
                if (*stage) { (void)cudaFree(*stage); *stage = nullptr; }
                if (!keep) eng->clear_f3_refs();
            }
        } guard{engine, &d_stage, stream, false, false};

        if (cudaMalloc(&engine->d_f3_ref_raw, raw_bytes) != cudaSuccess ||
            cudaMalloc(&engine->d_f3_ref_states, st_bytes) != cudaSuccess ||
            cudaMalloc(&engine->d_f3_ref_pos, pos_bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            return -3;
        }
        if (is_device_ptr == 0) {
            const size_t stage_bytes = static_cast<size_t>(max_hw) * static_cast<size_t>(engine->in_ch) * 2u;
            if (cudaMalloc(&d_stage, stage_bytes) != cudaSuccess) {
                (void)cudaGetLastError();
                return -3;
            }
        }

        engine->h_f3_ref_pos.assign(static_cast<size_t>(n_ref) * 4u, 0.0f);
        size_t tok_off = 0;
        guard.sync_needed = true;
        for (int32_t i = 0; i < num_refs; ++i) {
            const int32_t rh = ref_h[i];
            const int32_t rw = ref_w[i];
            const int32_t hw = rh * rw;
            /* FM-36: track ref[0] latent dims for eraser suppress_ref alignment checks. */
            if (i == 0) { engine->f3_ref0_h = rh; engine->f3_ref0_w = rw; engine->f3_ref0_tok = hw; }
            const void* src_dev = ref_latents_bf16[i];
            if (is_device_ptr == 0) {
                const size_t nb = static_cast<size_t>(hw) * static_cast<size_t>(engine->in_ch) * 2u;
                if (cudaMemcpyAsync(d_stage, ref_latents_bf16[i], nb, cudaMemcpyHostToDevice, stream) != cudaSuccess)
                    return -4;
                src_dev = d_stage;
            }
            uint8_t* dst_raw = static_cast<uint8_t*>(engine->d_f3_ref_raw) +
                               tok_off * static_cast<size_t>(engine->in_ch) * 2u;
            if (fdit_transpose_2d_bf16(src_dev, dst_raw, engine->in_ch, hw, stream) != cudaSuccess)
                return -5;

            const float l_idx = static_cast<float>(-1 - i);
            for (int32_t r = 0; r < rh; ++r) {
                for (int32_t c = 0; c < rw; ++c) {
                    const size_t pidx = (tok_off + static_cast<size_t>(r) * static_cast<size_t>(rw) +
                                         static_cast<size_t>(c)) * 4u;
                    engine->h_f3_ref_pos[pidx + 1u] = static_cast<float>(r) * 0.5f;
                    engine->h_f3_ref_pos[pidx + 2u] = static_cast<float>(c) * 0.5f;
                    engine->h_f3_ref_pos[pidx + 3u] = l_idx;
                }
            }
            tok_off += static_cast<size_t>(hw);
        }
        if (cudaMemcpyAsync(engine->d_f3_ref_pos, engine->h_f3_ref_pos.data(),
                            pos_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            return -4;
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) return -6;
        guard.sync_needed = false;

        engine->f3_ref_n_tok = n_ref;
        engine->f3_ref_states_valid = false;
        ++engine->f3_ref_gen;
        engine->cached_pos_r = -1;
        engine->nv_ts_valid = false;
        engine->fbc_valid = false;
        engine->fbc_consec = 0;
        engine->invalidate_graph();
        guard.keep = true;
        return 0;
    } catch (...) {
        engine->clear_f3_refs();
        return -99;
    }
}

FDIT_API void fdit_flux2_clear_ref_kv(FditFlux3Engine* engine) {
    if (!engine) return;
    engine->clear_ref_kv();
}

FDIT_API int32_t fdit_flux2_set_ref_latents(
    FditFlux3Engine* engine,
    const void* const* ref_latents_bf16,
    const int32_t* ref_h,
    const int32_t* ref_w,
    int32_t num_refs,
    int32_t is_device_ptr,
    float ref_index_scale,
    cudaStream_t stream)
{
    if (!engine) return -1;
    if (engine->arch != FDIT_ARCH_FLUX2) return -2;
    if (num_refs < 0 || num_refs > 64) return -1;
    if (num_refs == 0) {
        engine->clear_ref_kv();
        return 0;
    }
    if (!ref_latents_bf16 || !ref_h || !ref_w) return -1;
    if (!isfinite(ref_index_scale)) return -1;
    const float scale = (ref_index_scale > 0.0f) ? ref_index_scale : 10.0f;

    int64_t n_ref64 = 0;
    int64_t max_hw = 0;
    for (int32_t i = 0; i < num_refs; ++i) {
        if (!ref_latents_bf16[i] || ref_h[i] <= 0 || ref_w[i] <= 0 || ref_h[i] > 1024 || ref_w[i] > 1024)
            return -1;
        if (is_device_ptr != 0 && (reinterpret_cast<uintptr_t>(ref_latents_bf16[i]) & 1u) != 0u) return -2;
        const int64_t hw = static_cast<int64_t>(ref_h[i]) * static_cast<int64_t>(ref_w[i]);
        if (hw > max_hw) max_hw = hw;
        n_ref64 += hw;
        if (n_ref64 > 262144) return -2;
    }
    const int32_t n_ref = static_cast<int32_t>(n_ref64);

    /* Phase F2-bidir: opt-in bidirectional t=timestep ref mode (FDIT_FLUX2_REF_MODE=bidir).
     * Mirrors ComfyUI default_ref_method="index": refs join the joint sequence at t=timestep;
     * NO causal KV bank is built (ref_n_tok stays 0 so save/load_ref_kv see an empty bank). */
    if (env_flux2_ref_bidir()) {
        try {
            if (engine->lt_warmup_thread.joinable()) engine->lt_warmup_thread.join();
            engine->clear_ref_kv();

            const size_t raw_bytes = static_cast<size_t>(n_ref) * static_cast<size_t>(engine->in_ch) * 2u;
            void* d_stage = nullptr;
            struct BidirRefCleanup {
                FditFlux3Engine* eng;
                void** stage;
                cudaStream_t st;
                bool sync_needed = false;
                bool keep = false;
                ~BidirRefCleanup() {
                    if (sync_needed) (void)cudaStreamSynchronize(st);
                    if (*stage) { (void)cudaFree(*stage); *stage = nullptr; }
                    if (!keep) eng->clear_ref_kv(); /* frees d_f2_ref_raw, clears h_f2_ref_pos,
                                                     * resets ref0 dims + cached_pos_r (0 B VRAM leak). */
                }
            } guard{engine, &d_stage, stream, false, false};

            if (cudaMalloc(&engine->d_f2_ref_raw, raw_bytes) != cudaSuccess) {
                (void)cudaGetLastError();
                return -3;
            }
            if (is_device_ptr == 0) {
                const size_t stage_bytes = static_cast<size_t>(max_hw) * static_cast<size_t>(engine->in_ch) * 2u;
                if (cudaMalloc(&d_stage, stage_bytes) != cudaSuccess) {
                    (void)cudaGetLastError();
                    return -3;
                }
            }

            engine->h_f2_ref_pos.assign(static_cast<size_t>(n_ref) * 4u, 0.0f);
            guard.sync_needed = true;
            size_t tok_off = 0;
            for (int32_t ri = 0; ri < num_refs; ++ri) {
                const int32_t rh = ref_h[ri];
                const int32_t rw = ref_w[ri];
                const int32_t rhw = rh * rw;
                /* FM-36: track ref[0] latent dims for eraser suppress_ref alignment checks. */
                if (ri == 0) { engine->ref0_h = rh; engine->ref0_w = rw; engine->ref0_tok = rhw; }
                const float axis0 = scale * static_cast<float>(ri + 1);
                size_t pidx = tok_off * 4u;
                for (int32_t r = 0; r < rh; ++r) {
                    for (int32_t c = 0; c < rw; ++c) {
                        engine->h_f2_ref_pos[pidx + 0u] = axis0;
                        engine->h_f2_ref_pos[pidx + 1u] = static_cast<float>(r);
                        engine->h_f2_ref_pos[pidx + 2u] = static_cast<float>(c);
                        engine->h_f2_ref_pos[pidx + 3u] = 0.0f;
                        pidx += 4u;
                    }
                }
                const void* src_dev = ref_latents_bf16[ri];
                if (is_device_ptr == 0) {
                    const size_t nb = static_cast<size_t>(rhw) * static_cast<size_t>(engine->in_ch) * 2u;
                    if (cudaMemcpyAsync(d_stage, ref_latents_bf16[ri], nb, cudaMemcpyHostToDevice, stream) != cudaSuccess)
                        return -4;
                    src_dev = d_stage;
                }
                uint8_t* dst_raw = static_cast<uint8_t*>(engine->d_f2_ref_raw) +
                                   tok_off * static_cast<size_t>(engine->in_ch) * 2u;
                if (fdit_transpose_2d_bf16(src_dev, dst_raw, engine->in_ch, rhw, stream) != cudaSuccess)
                    return -7;
                tok_off += static_cast<size_t>(rhw);
            }
            if (cudaStreamSynchronize(stream) != cudaSuccess) return -6;
            guard.sync_needed = false;

            engine->f2_bidir_ref_n_tok = n_ref;   /* ref_n_tok stays 0: no causal KV bank in bidir mode */
            ++engine->ref_kv_gen;
            engine->cached_pos_r = -1;
            engine->invalidate_graph();
            engine->nv_ts_valid = false;
            engine->fbc_valid = false;
            engine->fbc_consec = 0;
            guard.keep = true;
            return 0;
        } catch (...) {
            engine->clear_ref_kv();
            return -99;
        }
    }
    const int32_t n_dres = static_cast<int32_t>(engine->f2_double_blocks.size());
    const int32_t n_dst  = static_cast<int32_t>(engine->f2_double_streamed.size());
    const int32_t n_sres = static_cast<int32_t>(engine->f2_single_blocks.size());
    const int32_t n_sst  = static_cast<int32_t>(engine->f2_single_streamed.size());
    const int32_t tot_blks = n_dres + n_dst + n_sres + n_sst;
    if (tot_blks <= 0) return -3;

    try {
        if (engine->lt_warmup_thread.joinable()) engine->lt_warmup_thread.join();
        engine->clear_ref_kv();

        /* Preserve existing cap_img / cap_txt so prefill never shrinks caller scratch. */
        const int32_t req_img = (n_ref > engine->cap_img) ? n_ref : engine->cap_img;
        const int32_t req_txt = (engine->cap_txt > 0) ? engine->cap_txt : 1;
        if (!engine->ensure_scratch(req_img, req_txt)) return -4;
        if (engine->attn_mode != FDIT_ATTN_BF16_FA2 && !engine->ensure_sage_ws(req_img)) return -4;

        const size_t blk_bytes = static_cast<size_t>(n_ref) * static_cast<size_t>(2 * engine->H) * 2u;
        bool use_offload = false;
        if (!engine->alloc_ref_kv_storage(tot_blks, blk_bytes, use_offload)) {
            engine->clear_ref_kv();
            return -5;
        }
        engine->ref_n_tok = n_ref;
        engine->ref_num_blocks = tot_blks;
        engine->ref_blk_bytes = blk_bytes;
        engine->ref_kv_offloaded = use_offload;
        engine->ref_saved_beta = engine->ref_untwist_beta;
        engine->ref_saved_hf_frac = engine->ref_untwist_hf_frac;

        /* Save & restore 1-pass NVFP4 flags so ref prefill never pollutes Step-0 calibration. */
        struct PrefillGuard {
            FditFlux3Engine* e;
            cudaStream_t s;
            bool saved_active;
            bool saved_record;
            bool ok = false;
            ~PrefillGuard() {
                e->nv_1pass_active = saved_active;
                e->nv_1pass_record = saved_record;
                e->cached_pos_h = 0;
                e->cached_pos_w = 0;
                e->cached_pos_t = 0;
                if (!ok) {
                    (void)cudaStreamSynchronize(s);
                    if (e->kv_h2d_stream) (void)cudaStreamSynchronize(e->kv_h2d_stream);
                    if (e->has_streamed_blocks()) e->streamer.reset_idle();
                    e->clear_ref_kv();
                }
            }
        } guard{engine, stream, engine->nv_1pass_active, engine->nv_1pass_record, false};
        engine->nv_1pass_active = false;
        engine->nv_1pass_record = false;

        /* Build official FLUX.2 reference 4D RoPE positions: (scale*(i+1), row, col, 0.0). */
        std::vector<float> h_pos(static_cast<size_t>(n_ref) * 4u, 0.0f);
        size_t pos_cursor = 0;
        int32_t tok_off = 0;
        cudaError_t e = cudaSuccess;
        for (int32_t ri = 0; ri < num_refs; ++ri) {
            const float axis0 = scale * static_cast<float>(ri + 1);
            const int32_t rh = ref_h[ri], rw = ref_w[ri];
            const int32_t rhw = rh * rw;
            /* FM-36: track ref[0] latent dims for eraser suppress_ref alignment checks. */
            if (ri == 0) { engine->ref0_h = rh; engine->ref0_w = rw; engine->ref0_tok = rhw; }
            for (int32_t r = 0; r < rh; ++r) {
                for (int32_t c = 0; c < rw; ++c) {
                    h_pos[pos_cursor + 0u] = axis0;
                    h_pos[pos_cursor + 1u] = static_cast<float>(r);
                    h_pos[pos_cursor + 2u] = static_cast<float>(c);
                    pos_cursor += 4u;
                }
            }
            const void* dev_ref = ref_latents_bf16[ri];
            if (!is_device_ptr) {
                /* Stage [128, rhw] BF16 into d_qkv (sized >= n_ref * 3 * H * 2 >> rhw * 128 * 2). */
                size_t rb = static_cast<size_t>(engine->in_ch) * static_cast<size_t>(rhw) * 2u;
                e = cudaMemcpyAsync(engine->d_qkv, ref_latents_bf16[ri], rb, cudaMemcpyHostToDevice, stream);
                if (e != cudaSuccess) return -6;
                dev_ref = engine->d_qkv;
            }
            uint8_t* dst_patch = static_cast<uint8_t*>(engine->d_patch_tmp) +
                                 static_cast<size_t>(tok_off) * static_cast<size_t>(engine->in_ch) * 2u;
            e = fdit_transpose_2d_bf16(dev_ref, dst_patch, engine->in_ch, rhw, stream);
            if (e != cudaSuccess) return -7;
            tok_off += rhw;
        }
        e = cudaMemcpyAsync(engine->d_pos_joint, h_pos.data(), h_pos.size() * sizeof(float), cudaMemcpyHostToDevice, stream);
        if (e != cudaSuccess) return -8;
        /* Sync before local h_pos / host ref staging pointers return. */
        e = cudaStreamSynchronize(stream);
        if (e != cudaSuccess) return -8;

        /* Embed patches & t=0 (+ guidance if dev model) modulation. */
        e = engine->embed_time(0, 0.0f, engine->time_in_0, engine->time_in_1, engine->d_vec_img, stream);
        if (e != cudaSuccess) return -10;
        if (engine->has_guidance) {
            float guidance_val = 4.0f;
            if (const char* ge = std::getenv("FDIT_GUIDANCE")) {
                char* endp = nullptr;
                float gv = strtof(ge, &endp);
                if (endp != ge && isfinite(gv) && gv >= 0.0f) guidance_val = gv;
            }
            e = engine->embed_time(1, guidance_val, engine->guidance_in_0, engine->guidance_in_1, engine->d_vec_zero, stream);
            if (e != cudaSuccess) return -11;
            e = fdit_add_bf16(engine->d_vec_img, engine->d_vec_zero, engine->d_vec_img, engine->H, stream);
            if (e != cudaSuccess) return -12;
        }
        e = engine->compute_mod(engine->d_vec_img, engine->early_mod_img,  engine->d_mod_ei, stream); if (e != cudaSuccess) return -13;
        e = engine->compute_mod(engine->d_vec_img, engine->single_mod_img, engine->d_mod_si, stream); if (e != cudaSuccess) return -14;
        e = fdit_bf16_gemm_bf16(engine->lt, engine->d_patch_tmp, engine->emb_in_img.w, engine->d_img_tok,
                                engine->lt_ws, engine->lt_ws_bytes, n_ref, engine->H, engine->in_ch, stream);
        if (e != cudaSuccess) return -15;

        /* DoubleStreamBlocks (image branch only) */
        for (int32_t i = 0; i < n_dres; ++i) {
            e = engine->run_f2_ref_double_block(engine->f2_double_blocks[static_cast<size_t>(i)], n_ref, i, stream);
            if (e != cudaSuccess) return -40 - i;
        }
        if (n_dst > 0) {
            e = engine->streamer.prefetch(0, engine->f2_double_streamed[0].pinned->ptr,
                                          engine->f2_double_streamed[0].pinned->bytes);
            if (e != cudaSuccess) return -40;
            for (int32_t si = 0; si < n_dst; ++si) {
                const int cur = si & 1, nxt = cur ^ 1;
                if (!engine->stream_sync_mode && si + 1 < n_dst) {
                    e = engine->streamer.prefetch(nxt, engine->f2_double_streamed[static_cast<size_t>(si + 1)].pinned->ptr,
                                                  engine->f2_double_streamed[static_cast<size_t>(si + 1)].pinned->bytes);
                    if (e != cudaSuccess) return -40 - (n_dres + si);
                }
                void* dev_p = nullptr;
                e = engine->streamer.acquire(cur, stream, &dev_p);
                if (e != cudaSuccess) return -40 - (n_dres + si);
                Flux2DoubleBlockW tmp = engine->f2_double_streamed[static_cast<size_t>(si)].rebase(static_cast<uint8_t*>(dev_p));
                e = engine->run_f2_ref_double_block(tmp, n_ref, n_dres + si, stream);
                if (e != cudaSuccess) return -40 - (n_dres + si);
                e = engine->streamer.release(cur, stream);
                if (e != cudaSuccess) return -40 - (n_dres + si);
                if (engine->stream_sync_mode && si + 1 < n_dst) {
                    e = cudaStreamSynchronize(stream);
                    if (e != cudaSuccess) return -40 - (n_dres + si);
                    e = engine->streamer.prefetch(nxt, engine->f2_double_streamed[static_cast<size_t>(si + 1)].pinned->ptr,
                                                  engine->f2_double_streamed[static_cast<size_t>(si + 1)].pinned->bytes);
                    if (e != cudaSuccess) return -40 - (n_dres + si);
                }
            }
        }

        const size_t ref_bytes = static_cast<size_t>(n_ref) * static_cast<size_t>(engine->H) * 2u;
        e = cudaMemcpyAsync(engine->d_x_joint, engine->d_img_tok, ref_bytes, cudaMemcpyDeviceToDevice, stream);
        if (e != cudaSuccess) return -50;

        /* SingleStreamBlocks (final block skips lin1_mlp / attn / lin2 / residual add!) */
        const int32_t sbase = n_dres + n_dst;
        const int32_t n_stot = n_sres + n_sst;
        for (int32_t i = 0; i < n_sres; ++i) {
            e = engine->run_f2_ref_single_block(engine->f2_single_blocks[static_cast<size_t>(i)],
                                                n_ref, sbase + i, (i == n_stot - 1), stream);
            if (e != cudaSuccess) return -100 - i;
        }
        if (n_sst > 0) {
            e = engine->streamer.prefetch(0, engine->f2_single_streamed[0].pinned->ptr,
                                          engine->f2_single_streamed[0].pinned->bytes);
            if (e != cudaSuccess) return -100 - n_sres;
            for (int32_t si = 0; si < n_sst; ++si) {
                const int cur = si & 1, nxt = cur ^ 1;
                const int32_t gi = n_sres + si;
                if (!engine->stream_sync_mode && si + 1 < n_sst) {
                    e = engine->streamer.prefetch(nxt, engine->f2_single_streamed[static_cast<size_t>(si + 1)].pinned->ptr,
                                                  engine->f2_single_streamed[static_cast<size_t>(si + 1)].pinned->bytes);
                    if (e != cudaSuccess) return -100 - gi;
                }
                void* dev_p = nullptr;
                e = engine->streamer.acquire(cur, stream, &dev_p);
                if (e != cudaSuccess) return -100 - gi;
                Flux2SingleBlockW tmp = engine->f2_single_streamed[static_cast<size_t>(si)].rebase(
                    static_cast<uint8_t*>(dev_p), engine->H, engine->mlp_h);
                e = engine->run_f2_ref_single_block(tmp, n_ref, sbase + gi, (gi == n_stot - 1), stream);
                if (e != cudaSuccess) return -100 - gi;
                e = engine->streamer.release(cur, stream);
                if (e != cudaSuccess) return -100 - gi;
                if (engine->stream_sync_mode && si + 1 < n_sst) {
                    e = cudaStreamSynchronize(stream);
                    if (e != cudaSuccess) return -100 - gi;
                    e = engine->streamer.prefetch(nxt, engine->f2_single_streamed[static_cast<size_t>(si + 1)].pinned->ptr,
                                                  engine->f2_single_streamed[static_cast<size_t>(si + 1)].pinned->bytes);
                    if (e != cudaSuccess) return -100 - gi;
                }
            }
        }

        e = cudaStreamSynchronize(stream);
        if (e != cudaSuccess) return -200;
        if (engine->kv_h2d_stream) {
            e = cudaStreamSynchronize(engine->kv_h2d_stream);
            if (e != cudaSuccess) return -201;
        }
        ++engine->ref_kv_gen;
        engine->invalidate_graph();
        engine->nv_ts_valid = false;
        engine->fbc_valid = false;
        engine->fbc_consec = 0;
        guard.ok = true;
        return 0;
    } catch (...) {
        engine->clear_ref_kv();
        return -99;
    }
}

FDIT_API void fdit_flux3_set_dype(
    FditFlux3Engine* engine,
    int32_t enable,
    int32_t base_lat_h,
    int32_t base_lat_w,
    float strength,
    float exponent,
    float reset_t)
{
    if (!engine) return;
    const bool en = (enable != 0);
    if (engine->dype_enabled != en) {
        engine->invalidate_graph();
    }
    engine->dype_enabled = en;
    if (!en) {
        engine->free_dype();
        return;
    }
    /* FLUX.3 was natively trained up to 2560px (160x160 latents with image_rope_scale=0.5);
     * auto-defaulting <=0 to 160 prevents destructive 2.5x RoPE compression blur at <=2560px. */
    const int32_t default_base = (engine->arch == FDIT_ARCH_FLUX3) ? 160 : 64;
    engine->dype_base_h   = (base_lat_h > 0 && base_lat_h <= 1024) ? base_lat_h : default_base;
    engine->dype_base_w   = (base_lat_w > 0 && base_lat_w <= 1024) ? base_lat_w : default_base;
    engine->dype_strength = (isfinite(strength) && strength > 0.0f) ? ((strength > 2.0f) ? 2.0f : strength) : 1.0f;
    engine->dype_exponent = (isfinite(exponent) && exponent > 0.0f) ? ((exponent > 8.0f) ? 8.0f : exponent) : 2.0f;
    engine->dype_reset_t  = (isfinite(reset_t) && reset_t > 0.0f && reset_t < 1.0f) ? reset_t : 0.35f;
}

/* [P2-2] NOTE: fdit_flux2_set_ref_untwist applies to causal KV mode only (Phase L-1a/S1-b ref KV
 * bank untwist RoPE); it has NO effect in FDIT_FLUX2_REF_MODE=bidir mode, where ref tokens join
 * the joint sequence with plain (scale*(ri+1), r, c, 0) positions and no KV bank exists. */
FDIT_API void fdit_flux2_set_ref_untwist(
    FditFlux3Engine* engine,
    float beta,
    float high_freq_frac)
{
    if (!engine) return;
    if (!isfinite(beta) || beta <= 0.0f) {
        engine->ref_untwist_beta = 0.0f;
    } else if (beta > 1.0f) {
        engine->ref_untwist_beta = 1.0f;
    } else {
        engine->ref_untwist_beta = beta;
    }
    if (!isfinite(high_freq_frac) || high_freq_frac <= 0.0f || high_freq_frac > 1.0f) {
        engine->ref_untwist_hf_frac = 1.0f;
    } else {
        engine->ref_untwist_hf_frac = high_freq_frac;
    }
}

FDIT_API int32_t fdit_flux2_save_ref_kv(const FditFlux3Engine* engine, const char* path) {
    if (!engine || !path || !path[0]) return -1;
    if (engine->arch != FDIT_ARCH_FLUX2 || engine->ref_n_tok <= 0 ||
        engine->ref_num_blocks <= 0 || engine->ref_blk_bytes == 0) {
        return -2;
    }
    try {
        const uint64_t seq = g_fditkv_tmp_seq.fetch_add(1, std::memory_order_relaxed);
        std::string tmp_path = std::string(path) + ".tmp." +
                               std::to_string(current_pid_ul()) + "." + std::to_string(seq);
        FILE* fp = fopen_wb_utf8(tmp_path);
        if (!fp) return -3;
        struct FileGuard {
            FILE* f = nullptr;
            std::string tp;
            bool keep = false;
            ~FileGuard() {
                if (f) { fclose(f); f = nullptr; }
                if (!keep && !tp.empty()) remove_file_quiet(tp);
            }
        } fg{fp, tmp_path, false};

        uint8_t pad_hdr[kFditKvHdrBytes];
        memset(pad_hdr, 0, sizeof(pad_hdr));
        if (fwrite(pad_hdr, 1, sizeof(pad_hdr), fp) != sizeof(pad_hdr)) return -4;

        FditKvFileHeader hdr{};
        memcpy(hdr.magic, "FDITKV01", 8);
        hdr.version          = kFditKvVersion;
        hdr.header_bytes     = kFditKvHdrBytes;
        hdr.arch_hash        = compute_kv_arch_hash(
            engine->arch, engine->H, engine->num_heads, engine->depth_early, engine->depth_single,
            engine->mlp_h, engine->txt_in_dim);
        hdr.num_blocks       = engine->ref_num_blocks;
        hdr.num_heads        = engine->num_heads;
        hdr.head_dim         = 128;
        hdr.ref_tokens       = engine->ref_n_tok;
        hdr.untwist_beta     = engine->ref_saved_beta;
        hdr.untwist_hf_frac  = engine->ref_saved_hf_frac;
        hdr.ref_blk_bytes    = static_cast<uint64_t>(engine->ref_blk_bytes);
        hdr.payload_checksum = 0;

        FastHash64 fh;
        fh.update(&hdr, offsetof(FditKvFileHeader, payload_checksum));
        std::vector<uint8_t> hstage;
        if (!engine->ref_kv_offloaded) {
            hstage.resize(engine->ref_blk_bytes);
        }
        constexpr size_t kChunk = 64u * 1024u * 1024u;
        for (int32_t b = 0; b < engine->ref_num_blocks; ++b) {
            const uint8_t* src = nullptr;
            if (engine->ref_kv_offloaded) {
                src = static_cast<const uint8_t*>(engine->h_ref_kv_pinned[static_cast<size_t>(b)]);
            } else {
                if (cudaMemcpy(hstage.data(), engine->d_ref_kv[static_cast<size_t>(b)],
                               engine->ref_blk_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
                    return -5;
                }
                src = hstage.data();
            }
            if (!src) return -5;
            fh.update(src, engine->ref_blk_bytes);
            size_t written = 0;
            while (written < engine->ref_blk_bytes) {
                size_t step = engine->ref_blk_bytes - written;
                if (step > kChunk) step = kChunk;
                if (fwrite(src + written, 1, step, fp) != step) return -4;
                written += step;
            }
        }

        hdr.payload_checksum = fh.finalize();
        memcpy(pad_hdr, &hdr, sizeof(hdr));
        if (!fseek_i64_set(fp, 0)) return -4;
        if (fwrite(pad_hdr, 1, sizeof(pad_hdr), fp) != sizeof(pad_hdr)) return -4;
        if (fflush(fp) != 0) return -4;
        if (fclose(fp) != 0) { fg.f = nullptr; return -4; }
        fg.f = nullptr;

        if (!atomic_rename_file(tmp_path, path)) return -6;
        fg.keep = true;
        return 0;
    } catch (...) {
        return -99;
    }
}

FDIT_API int32_t fdit_flux2_load_ref_kv(FditFlux3Engine* engine, const char* path, cudaStream_t stream) {
    if (!engine || !path || !path[0]) return -1;
    if (engine->arch != FDIT_ARCH_FLUX2) return -2;
    bool touched_bank = false;
    try {
        MappedFile mf;
        if (!mf.open_ro(path)) return -3;
        if (mf.size < kFditKvHdrBytes) return -4;

        FditKvFileHeader hdr{};
        memcpy(&hdr, mf.data, sizeof(hdr));
        if (memcmp(hdr.magic, "FDITKV01", 8) != 0 ||
            hdr.version != kFditKvVersion ||
            hdr.header_bytes != kFditKvHdrBytes) {
            return -4;
        }
        const uint64_t exp_hash = compute_kv_arch_hash(
            engine->arch, engine->H, engine->num_heads, engine->depth_early, engine->depth_single,
            engine->mlp_h, engine->txt_in_dim);
        const int32_t tot_blks = static_cast<int32_t>(
            engine->f2_double_blocks.size() + engine->f2_double_streamed.size() +
            engine->f2_single_blocks.size() + engine->f2_single_streamed.size());
        if (tot_blks <= 0 || hdr.arch_hash != exp_hash || hdr.num_blocks != tot_blks ||
            hdr.num_heads != engine->num_heads || hdr.head_dim != 128 ||
            hdr.ref_tokens <= 0 || hdr.ref_tokens > 262144 ||
            !std::isfinite(hdr.untwist_beta) || hdr.untwist_beta < 0.0f || hdr.untwist_beta > 1.0f ||
            !std::isfinite(hdr.untwist_hf_frac) || hdr.untwist_hf_frac <= 0.0f || hdr.untwist_hf_frac > 1.0f) {
            return -5;
        }
        const uint64_t exp_blk = static_cast<uint64_t>(hdr.ref_tokens) * static_cast<uint64_t>(2 * engine->H) * 2ULL;
        if (hdr.ref_blk_bytes != exp_blk) return -5;
        if (exp_blk > (UINT64_MAX - kFditKvHdrBytes) / static_cast<uint64_t>(tot_blks)) return -5;
        const uint64_t exp_size = static_cast<uint64_t>(kFditKvHdrBytes) + exp_blk * static_cast<uint64_t>(tot_blks);
        if (static_cast<uint64_t>(mf.size) != exp_size) return -6;

        /* Verify full header + payload integrity BEFORE touching existing KV bank or issuing DMA. */
        const size_t blk_bytes = static_cast<size_t>(exp_blk);
        const uint8_t* payload = mf.data + kFditKvHdrBytes;
        {
            FastHash64 fh;
            fh.update(mf.data, offsetof(FditKvFileHeader, payload_checksum));
            for (int32_t b = 0; b < tot_blks; ++b) {
                fh.update(payload + static_cast<size_t>(b) * blk_bytes, blk_bytes);
            }
            if (fh.finalize() != hdr.payload_checksum) {
                return -8;
            }
        }

        if (engine->lt_warmup_thread.joinable()) engine->lt_warmup_thread.join();
        touched_bank = true;
        engine->clear_ref_kv();

        bool use_offload = false;
        if (!engine->alloc_ref_kv_storage(tot_blks, blk_bytes, use_offload)) {
            engine->clear_ref_kv();
            return -7;
        }

        for (int32_t b = 0; b < tot_blks; ++b) {
            const uint8_t* src = payload + static_cast<size_t>(b) * blk_bytes;
            if (use_offload) {
                memcpy(engine->h_ref_kv_pinned[static_cast<size_t>(b)], src, blk_bytes);
            } else {
                if (cudaMemcpyAsync(engine->d_ref_kv[static_cast<size_t>(b)], src, blk_bytes,
                                    cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                    (void)cudaStreamSynchronize(stream);
                    engine->clear_ref_kv();
                    return -9;
                }
            }
        }
        if (!use_offload) {
            if (cudaStreamSynchronize(stream) != cudaSuccess) {
                engine->clear_ref_kv();
                return -9;
            }
        }

        engine->ref_n_tok = hdr.ref_tokens;
        engine->ref_num_blocks = tot_blks;
        engine->ref_blk_bytes = blk_bytes;
        engine->ref_kv_offloaded = use_offload;
        engine->ref_saved_beta = hdr.untwist_beta;
        engine->ref_saved_hf_frac = hdr.untwist_hf_frac;
        /* FM-36: .fditkv bank carries no per-ref latent dims -> zero ref[0] dims. */
        engine->ref0_h = 0; engine->ref0_w = 0; engine->ref0_tok = hdr.ref_tokens;
        ++engine->ref_kv_gen;
        engine->invalidate_graph();
        engine->nv_ts_valid = false;
        engine->fbc_valid = false;
        engine->fbc_consec = 0;
        return 0;
    } catch (...) {
        if (touched_bank) engine->clear_ref_kv();
        return -99;
    }
}

FDIT_API void fdit_flux2_clear_nag(FditFlux3Engine* engine) {
    if (!engine) return;
    engine->clear_nag();
}

FDIT_API int32_t fdit_flux2_set_nag(
    FditFlux3Engine* engine,
    const void* neg_txt_bf16,
    int32_t neg_len,
    int32_t is_device_ptr,
    float nag_scale,
    float nag_tau,
    float nag_alpha,
    int32_t pos_active_len,
    cudaStream_t stream)
{
    if (!engine) return -1;
    if (engine->arch != FDIT_ARCH_FLUX2) return -2;
    if (!neg_txt_bf16 || neg_len <= 0 || !isfinite(nag_scale) || nag_scale <= 1.0f) {
        engine->clear_nag();
        return 0;
    }
    try {
        if (engine->lt_warmup_thread.joinable()) engine->lt_warmup_thread.join();
        const int32_t nn = (neg_len < FditFlux3Engine::kNagMaxTok) ? neg_len : FditFlux3Engine::kNagMaxTok;
        const size_t hb = static_cast<size_t>(engine->H) * 2u;
        const size_t cap = static_cast<size_t>(FditFlux3Engine::kNagMaxTok);

        if (!engine->d_nag_txt_cache) {
            if (cudaMalloc(&engine->d_nag_txt_cache,  cap * hb) != cudaSuccess ||
                cudaMalloc(&engine->d_nag_txt_states, cap * hb) != cudaSuccess ||
                cudaMalloc(&engine->d_nag_qkv,        cap * 3u * hb) != cudaSuccess ||
                cudaMalloc(&engine->d_nag_attn,       cap * hb) != cudaSuccess ||
                cudaMalloc(&engine->d_nag_pos,        cap * 4u * sizeof(float)) != cudaSuccess) {
                (void)cudaGetLastError();
                engine->clear_nag();
                return -3;
            }
            std::vector<float> hpos(cap * 4u, 0.0f);
            for (int32_t t = 0; t < FditFlux3Engine::kNagMaxTok; ++t) {
                hpos[static_cast<size_t>(t) * 4u + 3u] = static_cast<float>(t);
            }
            if (cudaMemcpy(engine->d_nag_pos, hpos.data(), hpos.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
                engine->clear_nag();
                return -3;
            }
        }

        const void* dev_in = neg_txt_bf16;
        void* tmp_in = nullptr;
        const size_t in_bytes = static_cast<size_t>(nn) * static_cast<size_t>(engine->txt_in_dim) * 2u;
        if (is_device_ptr == 0) {
            if (cudaMalloc(&tmp_in, in_bytes) != cudaSuccess) {
                (void)cudaGetLastError();
                engine->clear_nag();
                return -4;
            }
            if (cudaMemcpyAsync(tmp_in, neg_txt_bf16, in_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                cudaFree(tmp_in);
                engine->clear_nag();
                return -4;
            }
            dev_in = tmp_in;
        }
        cudaError_t e = fdit_bf16_gemm_bf16(
            engine->lt, dev_in, engine->txt_in.w, engine->d_nag_txt_cache,
            engine->lt_ws, engine->lt_ws_bytes, nn, engine->H, engine->txt_in_dim, stream);
        cudaError_t es = cudaStreamSynchronize(stream);
        if (tmp_in) cudaFree(tmp_in);
        if (e != cudaSuccess || es != cudaSuccess) {
            engine->clear_nag();
            return -5;
        }

        engine->nag_enabled = true;
        engine->nag_n_neg = nn;
        engine->nag_pos_active = (pos_active_len > 0) ? pos_active_len : 0;
        engine->nag_scale = nag_scale;
        engine->nag_tau   = (isfinite(nag_tau) && nag_tau > 0.0f) ? nag_tau : 2.5f;
        engine->nag_alpha = (isfinite(nag_alpha) && nag_alpha > 0.0f) ? ((nag_alpha > 1.0f) ? 1.0f : nag_alpha) : 0.20f;
        ++engine->nag_gen;
        engine->invalidate_graph();
        engine->fbc_valid = false;
        engine->fbc_consec = 0;
        return 0;
    } catch (...) {
        engine->clear_nag();
        return -99;
    }
}

/* ---- Wave 2-D: Native FditFlux3Engine ConceptAttention Probe C ABI ---- */

FDIT_API void fdit_concept_default_config(FditConceptConfig* out_cfg) {
    if (!out_cfg) return;
    memset(out_cfg, 0, sizeof(*out_cfg));
    out_cfg->mode         = FDIT_CONCEPT_MODE_PROMPT_SPANS;
    out_cfg->num_concepts = 0;
    out_cfg->layer_mask   = 0ULL;
    out_cfg->t_min        = 0.0f;
    out_cfg->t_max        = 0.95f;
    out_cfg->temperature  = 0.07f;
    out_cfg->step_weight  = 1.0f;
    out_cfg->cosine_sim   = 1;
}

FDIT_API void fdit_flux3_concept_clear(FditFlux3Engine* engine) {
    if (!engine) return;
    try {
        engine->clear_concept();
    } catch (...) {
    }
}

FDIT_API int32_t fdit_flux3_concept_enable(
    FditFlux3Engine* engine,
    const FditConceptConfig* cfg,
    const void* detached_txt_bf16,
    int32_t detached_len,
    int32_t is_device_ptr,
    cudaStream_t stream)
{
    if (!engine) return -1;
    if (!cfg) {
        try {
            engine->clear_concept();
            return 0;
        } catch (...) {
            return -99;
        }
    }
    if (cfg->mode != FDIT_CONCEPT_MODE_PROMPT_SPANS &&
        cfg->mode != FDIT_CONCEPT_MODE_DETACHED) return -2;
    if (cfg->num_concepts <= 0 || cfg->num_concepts > FDIT_CONCEPT_MAX_CONCEPTS) return -2;
    if (!std::isfinite(cfg->t_min) || !std::isfinite(cfg->t_max) ||
        !std::isfinite(cfg->temperature) || !std::isfinite(cfg->step_weight)) return -2;
    if (cfg->t_min < 0.0f || cfg->t_max < 0.0f) return -2;
    if (cfg->t_max > 0.0f && cfg->t_min > cfg->t_max) return -2;
    if (cfg->temperature < 0.0f || (cfg->temperature > 0.0f && cfg->temperature < 1.0e-4f)) return -2;
    if (cfg->step_weight < 0.0f) return -2;

    const float eff_temp = (cfg->temperature == 0.0f) ? 0.07f : cfg->temperature;
    const float eff_weight = (cfg->step_weight == 0.0f) ? 1.0f : cfg->step_weight;

    const int32_t total_layers = (engine->arch == FDIT_ARCH_FLUX3)
                                     ? engine->depth_single
                                     : (engine->depth_early + engine->depth_single);
    if (total_layers <= 0) return -2;
    const uint64_t valid_bits = (total_layers >= 64)
                                    ? ~uint64_t(0)
                                    : ((uint64_t(1) << total_layers) - uint64_t(1));
    uint64_t eff_mask = cfg->layer_mask;
    if (eff_mask != 0ULL) {
        if ((eff_mask & ~valid_bits) != 0ULL) return -2;
    } else {
        if (engine->arch == FDIT_ARCH_FLUX3) {
            /* Spec §4 calibrated FLUX.3 single_blocks {10, 12, 14, 16, 18}. */
            eff_mask = ((1ULL << 10) | (1ULL << 12) | (1ULL << 14) | (1ULL << 16) | (1ULL << 18)) & valid_bits;
        } else if (engine->depth_early > 0) {
            /* Spec §4 calibrated FLUX.2 double_blocks: 2..4 (Klein 4B) / 3..7 (Klein 9B). */
            const int32_t lo = (engine->depth_early == 8) ? 3 : (engine->depth_early / 2);
            const int32_t hi = (engine->depth_early < 64) ? engine->depth_early : 64;
            for (int32_t b = lo; b < hi; ++b) eff_mask |= (uint64_t(1) << b);
            eff_mask &= valid_bits;
        }
        if (eff_mask == 0ULL) {
            const int32_t mid = (total_layers / 2 < 64) ? (total_layers / 2) : 63;
            eff_mask = (uint64_t(1) << mid);
        }
    }
    int32_t max_tap = -1;
    int32_t taps_cnt = 0;
    for (int32_t b = 0; b < 64; ++b) {
        if ((eff_mask >> b) & 1ULL) {
            max_tap = b;
            ++taps_cnt;
        }
    }
    if (taps_cnt <= 0 || max_tap < 0) return -2;

    if (cfg->mode == FDIT_CONCEPT_MODE_DETACHED) {
        if (!detached_txt_bf16) return -1;
        if (detached_len <= 0 || detached_len > FDIT_CONCEPT_MAX_DETACHED_TOK) return -2;
        if ((reinterpret_cast<uintptr_t>(detached_txt_bf16) & 1u) != 0u) return -2;
    } else {
        if (detached_len < 0) return -2;
    }

    const int32_t span_cap = (cfg->mode == FDIT_CONCEPT_MODE_DETACHED) ? detached_len : 300000;
    for (int32_t c = 0; c < cfg->num_concepts; ++c) {
        if (cfg->span_starts[c] < 0 || cfg->span_ends[c] <= cfg->span_starts[c] ||
            cfg->span_ends[c] > span_cap) return -2;
    }

    try {
        if (engine->lt_warmup_thread.joinable()) engine->lt_warmup_thread.join();

        size_t pooled_b = 0u, h_b = 0u;
        if (!concept_safe_mul(static_cast<size_t>(engine->H), 2u, h_b) ||
            !concept_safe_mul(static_cast<size_t>(cfg->num_concepts), h_b, pooled_b)) return -2;

        size_t raw_b = 0u, st_b = 0u, qkv_b = 0u, pos_b = 0u, sp_b = 0u;
        if (cfg->mode == FDIT_CONCEPT_MODE_DETACHED) {
            const size_t nc = static_cast<size_t>(detached_len);
            size_t tin_b = 0u, h3_b = 0u;
            if (!concept_safe_mul(static_cast<size_t>(engine->txt_in_dim), 2u, tin_b) ||
                !concept_safe_mul(nc, tin_b, raw_b) ||
                !concept_safe_mul(nc, h_b, st_b) ||
                !concept_safe_mul(h_b, 3u, h3_b) ||
                !concept_safe_mul(nc, h3_b, qkv_b) ||
                !concept_safe_mul(nc, 4u * sizeof(float), pos_b) ||
                !concept_safe_mul(nc, sizeof(uint16_t), sp_b)) return -2;

            if (is_device_ptr != 0) {
                const size_t old_nc = static_cast<size_t>(engine->concept_detached_len);
                const size_t cap_tok_sz = static_cast<size_t>(engine->cap_tok > 0 ? engine->cap_tok : 0);
                const size_t cap_txt_sz = static_cast<size_t>(engine->cap_txt > 0 ? engine->cap_txt : 0);
                if (concept_ptr_overlap(detached_txt_bf16, raw_b, engine->d_concept_raw, old_nc * tin_b) ||
                    concept_ptr_overlap(detached_txt_bf16, raw_b, engine->d_concept_cache, old_nc * h_b) ||
                    concept_ptr_overlap(detached_txt_bf16, raw_b, engine->d_concept_states, old_nc * h_b) ||
                    concept_ptr_overlap(detached_txt_bf16, raw_b, engine->d_concept_qkv, old_nc * h3_b) ||
                    concept_ptr_overlap(detached_txt_bf16, raw_b, engine->d_concept_attn, old_nc * h_b) ||
                    concept_ptr_overlap(detached_txt_bf16, raw_b, engine->d_concept_pooled, static_cast<size_t>(engine->concept_num) * h_b) ||
                    concept_ptr_overlap(detached_txt_bf16, raw_b, engine->d_concept_accum, engine->concept_vram_accum_bytes) ||
                    concept_ptr_overlap(detached_txt_bf16, raw_b, engine->d_qkv, cap_tok_sz * h3_b) ||
                    concept_ptr_overlap(detached_txt_bf16, raw_b, engine->d_attn, cap_tok_sz * h_b) ||
                    concept_ptr_overlap(detached_txt_bf16, raw_b, engine->d_out, cap_tok_sz * h_b) ||
                    concept_ptr_overlap(detached_txt_bf16, raw_b, engine->d_mlp,
                        std::min(cap_tok_sz, static_cast<size_t>(kMlpChunkRows)) * static_cast<size_t>(engine->mlp_h) * 4u) ||
                    (engine->d_ada_tmp != nullptr &&
                     concept_ptr_overlap(detached_txt_bf16, raw_b, engine->d_ada_tmp,
                                         static_cast<size_t>(kMlpChunkRows) * h_b)) ||
                    concept_ptr_overlap(detached_txt_bf16, raw_b, engine->d_x_joint, cap_tok_sz * h_b) ||
                    concept_ptr_overlap(detached_txt_bf16, raw_b, engine->d_img_tok, static_cast<size_t>(engine->cap_img > 0 ? engine->cap_img : 0) * h_b) ||
                    concept_ptr_overlap(detached_txt_bf16, raw_b, engine->d_txt_states, cap_txt_sz * h_b)) {
                    return -2;
                }
            }
        }

        /* Strong failure guarantee: declare device buffers AND host staging vectors BEFORE
         * StreamSyncGuard so reverse destruction drains `stream` FIRST before ANY host or
         * device buffer is freed on early return or exception! */
        struct TempConceptBufs {
            void*     pooled = nullptr;
            void*     raw = nullptr;
            void*     cache = nullptr;
            void*     states = nullptr;
            void*     qkv = nullptr;
            void*     attn = nullptr;
            float*    pos = nullptr;
            uint16_t* spans = nullptr;
            size_t    probe_bytes = 0u;
            bool      committed = false;
            ~TempConceptBufs() {
                if (committed) return;
                auto cf = [](auto*& p) { if (p) { (void)cudaFree(p); p = nullptr; } };
                cf(pooled); cf(raw); cf(cache); cf(states); cf(qkv); cf(attn); cf(pos); cf(spans);
            }
        } tmp;
        std::vector<float> h_pos;
        std::vector<uint16_t> h_spans;

        struct StreamSyncGuard {
            cudaStream_t s;
            bool armed = false;
            ~StreamSyncGuard() {
                if (armed) (void)cudaStreamSynchronize(s);
            }
        } sg{stream, false};

        auto m_alloc = [&](auto*& p, size_t nb) -> bool {
            void* raw_p = nullptr;
            if (cudaMalloc(&raw_p, nb) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
            p = reinterpret_cast<std::remove_reference_t<decltype(p)>>(raw_p);
            tmp.probe_bytes += nb;
            return true;
        };

        if (!m_alloc(tmp.pooled, pooled_b)) return -3;

        bool disjoint = true;
        if (cfg->mode == FDIT_CONCEPT_MODE_DETACHED) {
            if (!m_alloc(tmp.raw, raw_b) ||
                !m_alloc(tmp.cache, st_b) ||
                !m_alloc(tmp.states, st_b) ||
                !m_alloc(tmp.qkv, qkv_b) ||
                !m_alloc(tmp.attn, st_b) ||
                !m_alloc(tmp.pos, pos_b) ||
                !m_alloc(tmp.spans, sp_b)) {
                return -3;
            }

            std::vector<int32_t> owner(static_cast<size_t>(detached_len), -1);
            std::vector<int32_t> tok_lo(static_cast<size_t>(detached_len), 0);
            std::vector<int32_t> tok_hi(static_cast<size_t>(detached_len), 0);
            for (int32_t u = 0; u < detached_len; ++u) {
                tok_lo[static_cast<size_t>(u)] = u;
                tok_hi[static_cast<size_t>(u)] = u + 1;
            }
            for (int32_t c = 0; c < cfg->num_concepts; ++c) {
                const int32_t lo = cfg->span_starts[c];
                const int32_t hi = cfg->span_ends[c];
                for (int32_t u = lo; u < hi; ++u) {
                    const size_t ui = static_cast<size_t>(u);
                    if (owner[ui] >= 0 && owner[ui] != c) {
                        disjoint = false;
                        if (lo < tok_lo[ui]) tok_lo[ui] = lo;
                        if (hi > tok_hi[ui]) tok_hi[ui] = hi;
                    } else {
                        owner[ui] = c;
                        tok_lo[ui] = lo;
                        tok_hi[ui] = hi;
                    }
                }
            }
            h_pos.assign(static_cast<size_t>(detached_len) * 4u, 0.0f);
            h_spans.assign(static_cast<size_t>(detached_len), 0u);
            for (int32_t u = 0; u < detached_len; ++u) {
                const size_t ui = static_cast<size_t>(u);
                const int32_t local_idx = disjoint ? (u - tok_lo[ui]) : u;
                h_pos[ui * 4u + 3u] = static_cast<float>(local_idx);
                h_spans[ui] = static_cast<uint16_t>(
                    (static_cast<uint32_t>(tok_lo[ui]) & 0xFFu) |
                    ((static_cast<uint32_t>(tok_hi[ui]) & 0xFFu) << 8));
            }

            sg.armed = true;
            const cudaMemcpyKind kind = (is_device_ptr != 0) ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
            if (cudaMemcpyAsync(tmp.raw, detached_txt_bf16, raw_b, kind, stream) != cudaSuccess ||
                cudaMemcpyAsync(tmp.pos, h_pos.data(), pos_b, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                cudaMemcpyAsync(tmp.spans, h_spans.data(), sp_b, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                (void)cudaGetLastError();
                return -4;
            }
            /* Unconditional stream sync BEFORE returning or freeing h_pos / h_spans! */
            cudaError_t es = cudaStreamSynchronize(stream);
            sg.armed = false;
            if (es != cudaSuccess) {
                (void)cudaGetLastError();
                return -4;
            }
        }

        /* Commit swap atomically after all allocations & copies succeeded. */
        engine->invalidate_graph();
        engine->free_concept_buffers();
        engine->d_concept_pooled     = tmp.pooled;
        engine->d_concept_raw        = tmp.raw;
        engine->d_concept_cache      = tmp.cache;
        engine->d_concept_states     = tmp.states;
        engine->d_concept_qkv        = tmp.qkv;
        engine->d_concept_attn       = tmp.attn;
        engine->d_concept_pos        = tmp.pos;
        engine->d_concept_tok_spans  = tmp.spans;
        engine->concept_vram_probe_bytes = tmp.probe_bytes;
        engine->concept_vram_accum_bytes = 0u;
        tmp.committed = true;

        engine->concept_enabled = true;
        engine->concept_mode = cfg->mode;
        engine->concept_num = cfg->num_concepts;
        memset(engine->concept_span_starts, 0, sizeof(engine->concept_span_starts));
        memset(engine->concept_span_ends, 0, sizeof(engine->concept_span_ends));
        for (int32_t c = 0; c < cfg->num_concepts; ++c) {
            engine->concept_span_starts[c] = cfg->span_starts[c];
            engine->concept_span_ends[c]   = cfg->span_ends[c];
        }
        engine->concept_eff_mask = eff_mask;
        engine->concept_max_tap = max_tap;
        engine->concept_taps_per_step = taps_cnt;
        engine->concept_t_min = cfg->t_min;
        engine->concept_t_max = cfg->t_max;
        engine->concept_temp = eff_temp;
        engine->concept_step_weight = eff_weight;
        engine->concept_cosine_sim = (cfg->cosine_sim != 0) ? 1 : 0;
        engine->concept_detached_len = (cfg->mode == FDIT_CONCEPT_MODE_DETACHED) ? detached_len : 0;
        engine->concept_spans_disjoint = disjoint;
        engine->concept_states_cache_valid = false;
        engine->concept_accum_steps = 0;
        engine->concept_accum_taps = 0;
        engine->concept_total_weight = 0.0;
        ++engine->concept_gen;
        return 0;
    } catch (...) {
        return -99;
    }
}

FDIT_API int32_t fdit_flux3_concept_reset(FditFlux3Engine* engine, cudaStream_t stream) {
    if (!engine) return -1;
    if (!engine->concept_enabled) return -3;
    try {
        if (engine->d_concept_accum && engine->concept_vram_accum_bytes > 0u) {
            struct StreamSyncGuard {
                cudaStream_t s;
                bool armed = false;
                ~StreamSyncGuard() { if (armed) (void)cudaStreamSynchronize(s); }
            } sg{stream, false};
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            const bool capturing = (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
                                    cap != cudaStreamCaptureStatusNone);
            sg.armed = !capturing;
            cudaError_t e = cudaMemsetAsync(
                engine->d_concept_accum, 0, engine->concept_vram_accum_bytes, stream);
            if (e != cudaSuccess) {
                (void)cudaGetLastError();
                return -4;
            }
            if (!capturing) {
                cudaError_t es = cudaStreamSynchronize(stream);
                sg.armed = false;
                if (es != cudaSuccess) {
                    (void)cudaGetLastError();
                    return -4;
                }
            }
        }
        engine->concept_accum_steps = 0;
        engine->concept_accum_taps = 0;
        engine->concept_total_weight = 0.0;
        return 0;
    } catch (...) {
        return -99;
    }
}

FDIT_API int32_t fdit_flux3_concept_get_stats(
    const FditFlux3Engine* engine,
    FditConceptStats* out_stats)
{
    if (!engine || !out_stats) return -1;
    memset(out_stats, 0, sizeof(*out_stats));
    out_stats->enabled          = engine->concept_enabled ? 1 : 0;
    out_stats->mode             = engine->concept_mode;
    out_stats->num_concepts     = engine->concept_num;
    out_stats->lat_h            = engine->concept_lat_h;
    out_stats->lat_w            = engine->concept_lat_w;
    out_stats->accum_steps      = engine->concept_accum_steps;
    out_stats->accum_taps       = engine->concept_accum_taps;
    out_stats->total_weight     = static_cast<float>(engine->concept_total_weight);
    out_stats->effective_mask   = engine->concept_eff_mask;
    out_stats->extra_vram_bytes = engine->concept_extra_vram_bytes();
    return 0;
}

FDIT_API int32_t fdit_flux3_concept_get_maps_f32(
    const FditFlux3Engine* engine,
    float* out_maps_f32,
    size_t out_elems,
    int32_t out_is_device,
    int32_t norm_mode,
    cudaStream_t stream)
{
    if (!engine || !out_maps_f32) return -1;
    if (norm_mode != FDIT_CONCEPT_NORM_MEAN &&
        norm_mode != FDIT_CONCEPT_NORM_RAW_SUM &&
        norm_mode != FDIT_CONCEPT_NORM_MINMAX) return -2;
    if (!engine->concept_enabled) return -3;
    if (engine->concept_accum_taps <= 0 || engine->concept_lat_h <= 0 || engine->concept_lat_w <= 0 ||
        !engine->d_concept_accum || !std::isfinite(engine->concept_total_weight) ||
        !(engine->concept_total_weight > 0.0)) return -4;

    size_t n_img_sz = 0u, need_elems = 0u, map_bytes = 0u, out_bytes = 0u;
    if (!concept_safe_mul(static_cast<size_t>(engine->concept_lat_h), static_cast<size_t>(engine->concept_lat_w), n_img_sz) ||
        !concept_safe_mul(static_cast<size_t>(engine->concept_num), n_img_sz, need_elems) ||
        !concept_safe_mul(need_elems, sizeof(float), map_bytes)) return -2;
    if (out_elems < need_elems) return -2;
    if (!concept_safe_mul(out_elems, sizeof(float), out_bytes)) return -2;
    if ((reinterpret_cast<uintptr_t>(out_maps_f32) & 3u) != 0u) return -2;

    try {
        if (out_is_device != 0) {
            if (concept_ptr_overlap(out_maps_f32, out_bytes, engine->d_concept_accum, engine->concept_vram_accum_bytes)) {
                return -2;
            }
            cudaError_t e = fdit_detail::concept_normalize_maps_f32(
                engine->d_concept_accum, out_maps_f32,
                engine->concept_num, static_cast<int32_t>(n_img_sz),
                static_cast<float>(engine->concept_total_weight), norm_mode, stream);
            return (e == cudaSuccess) ? 0 : -10;
        }

        /* Host readout: direct async D2H into caller buffer + unconditional sync (0 B extra VRAM!). */
        struct StreamSyncGuard {
            cudaStream_t s;
            bool armed = false;
            ~StreamSyncGuard() { if (armed) (void)cudaStreamSynchronize(s); }
        } sg{stream, true};
        cudaError_t ec = cudaMemcpyAsync(out_maps_f32, engine->d_concept_accum, map_bytes, cudaMemcpyDeviceToHost, stream);
        cudaError_t es = cudaStreamSynchronize(stream);
        sg.armed = false;
        if (ec != cudaSuccess || es != cudaSuccess) {
            (void)cudaGetLastError();
            return -10;
        }

        const double inv_w = 1.0 / engine->concept_total_weight;
        const int32_t C = engine->concept_num;
        if (norm_mode == FDIT_CONCEPT_NORM_RAW_SUM) {
            for (size_t i = 0; i < need_elems; ++i) {
                if (!std::isfinite(out_maps_f32[i])) out_maps_f32[i] = 0.0f;
            }
        } else if (norm_mode == FDIT_CONCEPT_NORM_MEAN) {
            for (size_t i = 0; i < need_elems; ++i) {
                const float v = out_maps_f32[i];
                out_maps_f32[i] = std::isfinite(v) ? static_cast<float>(static_cast<double>(v) * inv_w) : 0.0f;
            }
        } else {
            for (int32_t c = 0; c < C; ++c) {
                float* row = out_maps_f32 + static_cast<size_t>(c) * n_img_sz;
                double lo = 1.0e300, hi = -1.0e300;
                for (size_t i = 0; i < n_img_sz; ++i) {
                    const double v = std::isfinite(row[i]) ? (static_cast<double>(row[i]) * inv_w) : 0.0;
                    row[i] = static_cast<float>(v);
                    if (v < lo) lo = v;
                    if (v > hi) hi = v;
                }
                const double span = hi - lo;
                if (std::isfinite(span) && span > 1.0e-12) {
                    const double inv_s = 1.0 / span;
                    for (size_t i = 0; i < n_img_sz; ++i) {
                        double s = (static_cast<double>(row[i]) - lo) * inv_s;
                        if (s < 0.0) s = 0.0;
                        if (s > 1.0) s = 1.0;
                        row[i] = static_cast<float>(s);
                    }
                } else {
                    for (size_t i = 0; i < n_img_sz; ++i) row[i] = 0.0f;
                }
            }
        }
        return 0;
    } catch (...) {
        return -99;
    }
}

/* ===== FM-36 E1-v2c Slice 2: Attentive Eraser (AAS+SS, arXiv:2412.12974) C ABI ===== */

FDIT_API void fdit_eraser_default_config(FditAttentiveEraserConfig* out_cfg) {
    if (!out_cfg) return;
    out_cfg->suppress_bias     = 10.0f;   /* ref[0] -10.0; x_t self-keys -1.5 via 0.15x attenuation */
    out_cfg->activate_bias     = 1.0f;
    out_cfg->ss_scale          = 0.15f;
    out_cfg->bg_to_fg_bias     = 0.0f;
    out_cfg->txt_suppress_bias = 0.0f;
    out_cfg->suppress_ref      = FDIT_ERASER_REF_AUTO_ALIGNED;
    out_cfg->mask_threshold    = 0.0f;
    out_cfg->t_min             = 0.60f;   /* unlocks final fine-detail steps across T=4/8/16 sigmas */
    out_cfg->t_max             = 1.0f;
    out_cfg->layer_mask        = 0ULL;
    out_cfg->early_layer_mask  = 0ULL;
}

FDIT_API int32_t fdit_flux3_eraser_enable(
    FditFlux3Engine* engine,
    const FditAttentiveEraserConfig* cfg,
    const float* mask_lat_f32,
    int32_t lat_h,
    int32_t lat_w,
    int32_t is_device_ptr,
    cudaStream_t stream)
{
    if (!engine || !cfg || !mask_lat_f32) return -1;
    if (lat_h <= 0 || lat_w <= 0 || lat_h > 1024 || lat_w > 1024) return -7;
    if (!std::isfinite(cfg->suppress_bias)     || cfg->suppress_bias     < 0.0f || cfg->suppress_bias     > 80.0f) return -2;
    if (!std::isfinite(cfg->activate_bias)     || cfg->activate_bias     < 0.0f || cfg->activate_bias     > 40.0f) return -2;
    if (!std::isfinite(cfg->ss_scale)          || cfg->ss_scale          < 0.0f || cfg->ss_scale          > 10.0f) return -2;
    if (!std::isfinite(cfg->bg_to_fg_bias)     || cfg->bg_to_fg_bias     < 0.0f || cfg->bg_to_fg_bias     > 80.0f) return -2;
    if (!std::isfinite(cfg->txt_suppress_bias) || cfg->txt_suppress_bias < 0.0f || cfg->txt_suppress_bias > 80.0f) return -2;
    if (!std::isfinite(cfg->mask_threshold)    || cfg->mask_threshold    < 0.0f || cfg->mask_threshold    > 1.0f) return -2;
    if (!std::isfinite(cfg->t_min) || !std::isfinite(cfg->t_max) ||
        cfg->t_min < 0.0f || cfg->t_max < 0.0f || cfg->t_min > cfg->t_max) return -2;
    if (cfg->suppress_ref != FDIT_ERASER_REF_OFF && cfg->suppress_ref != FDIT_ERASER_REF_AUTO_ALIGNED &&
        cfg->suppress_ref != FDIT_ERASER_REF_FORCE_FIRST) return -2;
    /* bg_to_fg_bias > 0 replaces run_attn entirely -> incompatible with a custom attn callback. */
    if (cfg->bg_to_fg_bias > 0.0f && engine->attn_cb != nullptr) return -8;

    const int32_t total_layers = (engine->arch == FDIT_ARCH_FLUX3)
                                     ? engine->depth_single
                                     : (engine->depth_early + engine->depth_single);
    if (total_layers <= 0) return -2;
    const uint64_t valid_bits = (total_layers >= 64)
                                    ? ~uint64_t(0)
                                    : ((uint64_t(1) << total_layers) - uint64_t(1));
    if ((cfg->layer_mask & ~valid_bits) != 0ULL) return -2;
    if (cfg->early_layer_mask != 0ULL) {
        if (engine->arch != FDIT_ARCH_FLUX3) return -2;   /* early mask is F3-only */
        const uint64_t early_valid = (engine->depth_early >= 64)
                                         ? ~uint64_t(0)
                                         : ((engine->depth_early > 0)
                                                ? ((uint64_t(1) << engine->depth_early) - uint64_t(1))
                                                : 0ULL);
        if ((cfg->early_layer_mask & ~early_valid) != 0ULL) return -2;
    }

    const size_t n_tok = static_cast<size_t>(lat_h) * static_cast<size_t>(lat_w);

    /* Resolve effective block masks (auto when layer_mask == 0). */
    uint64_t eff_mask = cfg->layer_mask;
    if (eff_mask == 0ULL) {
        if (engine->arch == FDIT_ARCH_FLUX3) {
            for (int32_t b = 4; b <= 23 && b < total_layers; ++b) eff_mask |= (uint64_t(1) << b);
        } else {
            for (int32_t b = 2; b < engine->depth_early && b < total_layers; ++b) eff_mask |= (uint64_t(1) << b);
            const int32_t s_hi = (3 * engine->depth_single) / 4;
            for (int32_t b = 0; b < s_hi; ++b) {
                const int32_t li = engine->depth_early + b;
                if (li < total_layers) eff_mask |= (uint64_t(1) << li);
            }
        }
        if (eff_mask == 0ULL) {
            const int32_t mid = (total_layers / 2 < 64) ? (total_layers / 2) : 63;
            eff_mask = (uint64_t(1) << mid);
        }
    }
    bool any_tap = false;
    for (int32_t b = 0; b < 64; ++b) if ((eff_mask >> b) & 1ULL) { any_tap = true; break; }
    if (!any_tap) return -2;

    try {
        if (engine->lt_warmup_thread.joinable()) engine->lt_warmup_thread.join();

        /* FM-36 P1-1/P1-4: HOST soft-mask sanitize (!isfinite||<=0 -> 0, >=1 -> 1) then
         * THRESHOLD-AWARE binarization: an explicit mask_threshold > 0 doubles as the fg boundary
         * (v >= thr -> fg, so soft masks like 0.25 are never dead). FM-36 hop-5 P1-1: when
         * mask_threshold == 0 the continuous soft [0,1] weight is PRESERVED (never hard-binarized
         * at 0.5) so the kernel can weight AAS/SS biases by the soft mask. The whole soft-mask
         * decision happens on the host BEFORE upload, so device and host pointers take the
         * identical path. h_mask is declared BEFORE TempEraserBuf &
         * StreamSyncGuard so reverse destruction drains `stream` first on any early return or
         * exception (strong failure guarantee: 0 B leaked, prior state kept). */
        std::vector<float> h_mask(n_tok);
        if (is_device_ptr != 0) {
            if (cudaMemcpyAsync(h_mask.data(), mask_lat_f32, n_tok * sizeof(float),
                                cudaMemcpyDeviceToHost, stream) != cudaSuccess) return -99;
            if (cudaStreamSynchronize(stream) != cudaSuccess) return -99;
        } else {
            memcpy(h_mask.data(), mask_lat_f32, n_tok * sizeof(float));
        }
        const bool soft_thr = (cfg->mask_threshold > 0.0f);
        int32_t fg_tokens = 0;
        for (size_t i = 0; i < n_tok; ++i) {
            float v = h_mask[i];
            if (!std::isfinite(v) || v <= 0.0f) v = 0.0f;
            else if (v >= 1.0f) v = 1.0f;
            v = soft_thr ? ((v >= cfg->mask_threshold) ? 1.0f : 0.0f)
                         : v;   /* thr == 0: preserve the continuous soft [0,1] weight (P1-1) */
            h_mask[i] = v;
            /* FM-36 hop-6 P1-1a: count ANY positive soft weight (v > 0), never v > 0.5 -- with
             * mask_threshold == 0 a mask of all values in (0, 0.5] must still be foreground,
             * otherwise eraser_bypass would silently swallow a live soft mask. */
            if (v > 0.0f) ++fg_tokens;
        }

        struct TempEraserBuf {
            float* mask = nullptr;
            bool   committed = false;
            ~TempEraserBuf() {
                if (committed) return;
                if (mask) { (void)cudaFree(mask); mask = nullptr; }
            }
        } tmp;
        struct StreamSyncGuard {
            cudaStream_t s;
            bool armed = false;
            ~StreamSyncGuard() { if (armed) (void)cudaStreamSynchronize(s); }
        } sg{stream, false};

        if (is_device_ptr != 0) {
            /* Overlap check against every scratch buffer the eraser kernel may touch. */
            const size_t mb = n_tok * sizeof(float);
            const size_t h_b = static_cast<size_t>(engine->H) * 2u;
            size_t h3_b = 0u;
            if (!concept_safe_mul(h_b, 3u, h3_b)) return -2;
            const size_t cap_tok_sz = static_cast<size_t>(engine->cap_tok > 0 ? engine->cap_tok : 0);
            const size_t cap_img_sz = static_cast<size_t>(engine->cap_img > 0 ? engine->cap_img : 0);
            if (concept_ptr_overlap(mask_lat_f32, mb, engine->d_qkv, cap_tok_sz * h3_b) ||
                concept_ptr_overlap(mask_lat_f32, mb, engine->d_attn, cap_tok_sz * h_b) ||
                concept_ptr_overlap(mask_lat_f32, mb, engine->d_out, cap_tok_sz * h_b) ||
                concept_ptr_overlap(mask_lat_f32, mb, engine->d_mlp,
                    std::min(cap_tok_sz, static_cast<size_t>(kMlpChunkRows)) * static_cast<size_t>(engine->mlp_h) * 4u) ||
                (engine->d_ada_tmp != nullptr &&
                 concept_ptr_overlap(mask_lat_f32, mb, engine->d_ada_tmp,
                                     static_cast<size_t>(kMlpChunkRows) * h_b)) ||
                concept_ptr_overlap(mask_lat_f32, mb, engine->d_x_joint, cap_tok_sz * h_b) ||
                concept_ptr_overlap(mask_lat_f32, mb, engine->d_img_tok, cap_img_sz * h_b)) {
                return -2;
            }
        }

        if (cudaMalloc(&tmp.mask, n_tok * sizeof(float)) != cudaSuccess) {
            (void)cudaGetLastError();
            return -99;
        }
        sg.armed = true;
        if (cudaMemcpyAsync(tmp.mask, h_mask.data(), n_tok * sizeof(float),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            (void)cudaGetLastError();
            return -99;
        }
        tmp.committed = true;

        /* Commit: free the prior immutable mask and bind the new one. */
        if (engine->d_eraser_mask) { (void)cudaFree(engine->d_eraser_mask); engine->d_eraser_mask = nullptr; }
        engine->d_eraser_mask = tmp.mask;
        engine->eraser_enabled = true;
        engine->eraser_active  = true;
        engine->eraser_bypass  = (fg_tokens == 0);
        engine->eraser_cfg     = *cfg;
        engine->eraser_lat_h   = lat_h;
        engine->eraser_lat_w   = lat_w;
        engine->eraser_fg_tokens = fg_tokens;
        /* FM-36 hop-6 P1-4: precompute tapped layers per step so CUDA Graph replay (where the
         * host fire counter stays 0) can still advance applied_steps/applied_blocks. */
        {
            int32_t taps_cnt = 0;
            for (int32_t b = 0; b < 64; ++b) if ((eff_mask >> b) & 1ULL) ++taps_cnt;
            if (engine->arch == FDIT_ARCH_FLUX3 && cfg->early_layer_mask != 0ULL) {
                for (int32_t b = 0; b < 64; ++b) if ((cfg->early_layer_mask >> b) & 1ULL) ++taps_cnt;
            }
            engine->eraser_taps_per_step = taps_cnt;
        }
        engine->eraser_eff_mask   = eff_mask;
        engine->eraser_early_mask = cfg->early_layer_mask;
        engine->eraser_applied_steps = 0;
        engine->eraser_applied_blocks = 0;
        engine->eraser_ref_aligned_last = 0;
        engine->invalidate_graph();
        ++engine->eraser_gen;
        return 0;
    } catch (...) {
        return -99;
    }
}

FDIT_API int32_t fdit_flux3_eraser_set_active(FditFlux3Engine* engine, int32_t active) {
    if (!engine) return -1;
    if (!engine->eraser_enabled || engine->d_eraser_mask == nullptr) return -3;
    engine->eraser_active = (active != 0);
    engine->invalidate_graph();
    ++engine->eraser_gen;
    return 0;
}

FDIT_API void fdit_flux3_eraser_clear(FditFlux3Engine* engine) {
    if (!engine) return;
    try {
        engine->clear_eraser();
    } catch (...) {
    }
}

FDIT_API int32_t fdit_flux3_eraser_get_stats(FditFlux3Engine* engine, FditAttentiveEraserStats* out_stats) {
    /* FM-36 P0-3: distinct NULL contracts -- -1 for a NULL engine, -2 for a NULL out_stats. */
    if (!engine) return -1;
    if (!out_stats) return -2;
    out_stats->enabled              = engine->eraser_enabled ? 1 : 0;
    out_stats->active               = (engine->eraser_enabled && engine->eraser_active) ? 1 : 0;
    out_stats->lat_h                = engine->eraser_lat_h;
    out_stats->lat_w                = engine->eraser_lat_w;
    out_stats->fg_tokens            = engine->eraser_fg_tokens;
    out_stats->applied_steps        = engine->eraser_applied_steps;
    out_stats->applied_blocks       = engine->eraser_applied_blocks;
    out_stats->ref_aligned_last     = engine->eraser_ref_aligned_last;
    out_stats->effective_mask       = engine->eraser_eff_mask;
    out_stats->effective_early_mask = engine->eraser_early_mask;
    out_stats->extra_vram_bytes     = engine->d_eraser_mask
                                         ? static_cast<size_t>(engine->eraser_lat_h) *
                                           static_cast<size_t>(engine->eraser_lat_w) * sizeof(float)
                                         : 0u;
    return 0;
}

FDIT_API void fdit_flux3_destroy(FditFlux3Engine* engine) {
    delete engine;
}

} /* extern "C" */
