#ifndef FERRITE_DIT_API_H
#define FERRITE_DIT_API_H

#include <stddef.h>
#include <stdint.h>
#include <cuda_runtime.h>

#ifndef FDIT_API
  #ifdef _WIN32
    #ifdef FERRITE_DIT_BUILD_DLL
      #define FDIT_API __declspec(dllexport)
    #else
      #define FDIT_API __declspec(dllimport)
    #endif
  #else
    #define FDIT_API __attribute__((visibility("default")))
  #endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Portable Windows (MSVC / clang-cl .dll) + Linux (GCC / Clang .so) C ABI for Ferrite-DiT.
 * Targets Ampere (sm_86: RTX 3060 8/12GB) through Blackwell (sm_120: RTX 5060 Ti 16GB).
 *
 * Alignment contracts:
 *   - BF16 / F32 matrix pointers: 16-byte aligned (for uint4 / float4 vectorized loads).
 *   - INT8 q_out / q_in matrix pointers: 8-byte aligned for FWHT quant kernels (uint2 stores),
 *     16-byte aligned for cuBLASLt IMMA INT8 GEMM (cudaMalloc guarantees 256-byte alignment).
 *   - K must be a positive multiple of 256 for Regular Hadamard ConvRot kernels.
 * Regular Hadamard basis: H_256 = H_4^{kron 4} / 16 where H_4 = J_4 - 2*anti_diag(I_4).
 */

/* F32 regular FWHT-256 (supports safe in-place x_in == y_out!). */
FDIT_API cudaError_t fdit_fwht256_f32(
    const float* x_in,
    float* y_out,
    int32_t M,
    int32_t K,
    cudaStream_t stream);

/* Fused BF16 [M, K] -> Regular FWHT-256 -> Rowwise symmetric INT8 [M, K] + F32 scale [M]. */
FDIT_API cudaError_t fdit_convrot_quant_i8_bf16(
    const void* x_bf16,
    int8_t* q_out,
    float* scale_out,
    int32_t M,
    int32_t K,
    cudaStream_t stream);

/* Triple-fused AdaLN (LayerNorm(x, eps)*(1+scale)+shift) -> Regular FWHT-256 -> Rowwise INT8.
 * Requires eps > 0.0f (finite). Eliminates 2 full [M, K] HBM passes per DiT block! */
FDIT_API cudaError_t fdit_adaln_convrot_quant_i8_bf16(
    const void* x_bf16,
    const void* mod_scale_bf16,  /* [K] */
    const void* mod_shift_bf16,  /* [K] */
    int8_t* q_out,               /* [M, K] */
    float* scale_out,            /* [M] */
    int32_t M,
    int32_t K,
    float eps,
    cudaStream_t stream);

/* Triple-fused SwiGLU ([gate|up] -> silu(gate)*up) -> Regular FWHT-256 -> Rowwise INT8. */
FDIT_API cudaError_t fdit_swiglu_convrot_quant_i8_bf16(
    const void* x_gate_up_bf16,  /* [M, 2*K] */
    int8_t* q_out,               /* [M, K] */
    float* scale_out,            /* [M] */
    int32_t M,
    int32_t K,
    cudaStream_t stream);

/* Triple-fused Concat+SwiGLU ([attn | silu(gate)*up]) -> Regular FWHT-256 -> Joint Rowwise INT8
 * (for FLUX.2 SingleStreamBlock linear2; eliminates [M, H + mlp_h] BF16 concat buffer!). */
FDIT_API cudaError_t fdit_concat_swiglu_convrot_quant_i8_bf16(
    const void* attn_bf16,       /* [M, H] */
    const void* mlp_gu_bf16,     /* [M, 2*mlp_h] */
    int8_t* q_out,               /* [M, H + mlp_h] */
    float* scale_out,            /* [M] */
    int32_t M,
    int32_t H,
    int32_t mlp_h,
    cudaStream_t stream);

/* ---- Phase B Standalone Flux3 Building Blocks ---- */

/* cuBLASLt IMMA INT8 GEMM: out_bf16[M, N] = (q_x[M, K] @ q_w[N, K]^T) * sx[M] * sw[N] [+ residual].
 * scratch_i32 must hold at least M * N int32 elements; lt_ws may be NULL or >= lt_ws_bytes. */
FDIT_API cudaError_t fdit_int8_gemm_bf16(
    void* cublaslt_handle,       /* cublasLtHandle_t */
    const int8_t* q_x,           /* [M, K] row-major */
    const int8_t* q_w,           /* [N, K] row-major */
    const float* scale_x,        /* [M] */
    const float* scale_w,        /* [N] */
    const void* residual_bf16,   /* optional [M, N] (may alias out_bf16!) or NULL */
    void* out_bf16,              /* [M, N] row-major */
    int32_t* scratch_i32,        /* [M, N] int32 accumulator buffer */
    void* lt_ws,                 /* optional cuBLASLt workspace */
    size_t lt_ws_bytes,
    int32_t M,
    int32_t N,
    int32_t K,
    cudaStream_t stream);

/* cuBLASLt BF16 GEMM (FP32 accumulate): out_bf16[M, N] = x[M, K] @ w[N, K]^T. */
FDIT_API cudaError_t fdit_bf16_gemm_bf16(
    void* cublaslt_handle,
    const void* x_bf16,          /* [M, K] row-major */
    const void* w_bf16,          /* [N, K] row-major */
    void* out_bf16,              /* [M, N] row-major */
    void* lt_ws,
    size_t lt_ws_bytes,
    int32_t M,
    int32_t N,
    int32_t K,
    cudaStream_t stream);

/* Fused in-place RMSNorm(128, eps) + 4-axis RoPE ([32,32,32,32], theta=10000) on fused qkv [N, 3*H*128].
 * pos4_f32 has shape [N, 4] containing (t, row*0.5, col*0.5, layer_or_txt_idx). */
FDIT_API cudaError_t fdit_qknorm_rope_4d_qkv_bf16(
    void* qkv_bf16,              /* [N, 3*H*128], q=[0..H*128), k=[H*128..2*H*128) */
    const void* q_scale_bf16,    /* [128] */
    const void* k_scale_bf16,    /* [128] */
    const float* pos4_f32,       /* [N, 4] */
    int32_t N,
    int32_t num_heads,
    float eps,
    float theta,
    cudaStream_t stream);

/* Online-softmax tiled FlashAttention-2 reading directly from fused qkv [N, 3*H*128]
 * (head_dim == 128, mma.sync.m16n8k16 BF16->FP32, zero O(N^2) global memory!). Writes out [N, H*128]. */
FDIT_API cudaError_t fdit_flash_attn_qkv_bf16(
    const void* qkv_bf16,        /* [N, 3*H*128] */
    void* out_bf16,              /* [N, H*128] */
    int32_t N,
    int32_t num_heads,
    cudaStream_t stream);

/* Workspace bytes required by fdit_sage_attn_qkv_bf16 (e.g. ~39 MiB @ 1024^2, ~154 MiB @ 2048^2). */
FDIT_API size_t fdit_sage_attn_workspace_bytes(int32_t N, int32_t num_heads, int32_t enable_sol);

/* Native C++/CUDA INT8 SageAttention FlashAttention-2 (sm_86 + sm_120, zero external deps!):
 *   - QK^T via mma.sync.aligned.m16n8k32.s8 (K-mean smoothed, per-token INT8 Q/K scales)
 *   - PV via 2x-rate FP16-inner mma.sync.m16n8k16 + FP32 outer accumulator (overflow-guarded)
 *   - Optional Sol-Attn coarse block skip when enable_sol != 0 (threshold = mean + sol_tau * std). */
FDIT_API cudaError_t fdit_sage_attn_qkv_bf16(
    const void* qkv_bf16,
    void* out_bf16,
    void* workspace,
    size_t workspace_bytes,
    int32_t N,
    int32_t num_heads,
    int32_t enable_sol,
    float sol_tau,
    cudaStream_t stream);

/* SpargeAttn variant: force-keeps K tiles whose self-similarity ||mean(K)||/mean(||K||) < k_sim_thr
 * (e.g. 0.55) so sharp ink edges / fine text strokes are never falsely pruned by mean pooling! */
FDIT_API cudaError_t fdit_sage_attn_qkv_sparge_bf16(
    const void* qkv_bf16,
    void* out_bf16,
    void* workspace,
    size_t workspace_bytes,
    int32_t N,
    int32_t num_heads,
    float sol_tau,
    float k_sim_thr,
    cudaStream_t stream);

/* On-GPU grouped W4A8 (4-bit Lloyd-Max + FP8 g16) & W6A8 (6-bit uniform + FP8 g16) -> INT8 unpack. */
FDIT_API cudaError_t fdit_unpack_w4a8_to_i8(
    const void* qdata, const void* s_rel_fp8, const float* codebook_f32,
    int8_t* out_i8, int32_t N, int32_t K, cudaStream_t stream);

FDIT_API cudaError_t fdit_unpack_w6a8_to_i8(
    const void* qdata, const void* s_rel_fp8,
    int8_t* out_i8, int32_t N, int32_t K, cudaStream_t stream);

/* Fused in-register W4A8 / W6A8 dequant + IMMA INT8 GEMM (zero d_w_unpack global buffer!). */
FDIT_API cudaError_t fdit_w4a8_gemm_bf16(
    const int8_t* q_x, const void* q_w4, const void* s_rel_fp8, const float* codebook_f32,
    const float* scale_x, const float* scale_w, const void* residual_bf16, void* out_bf16,
    int32_t M, int32_t N, int32_t K, cudaStream_t stream);

FDIT_API cudaError_t fdit_w6a8_gemm_bf16(
    const int8_t* q_x, const void* q_w6, const void* s_rel_fp8,
    const float* scale_x, const float* scale_w, const void* residual_bf16, void* out_bf16,
    int32_t M, int32_t N, int32_t K, cudaStream_t stream);

/* ---- Phase F Native sm_120 NVFP4 (W4A4 E2M1 + UE4M3 g16, SmoothQuant-ready) ---- */

/* Bytes required for cuBLASLt 32x4x4-swizzled UE4M3 block scales of shape [rows, K]. */
FDIT_API size_t fdit_nvfp4_bscale_bytes(int32_t rows, int32_t K);

/* Returns 1 if active CUDA device supports native NVFP4 cuBLASLt (cc >= 120), else 0. */
FDIT_API int32_t fdit_nvfp4_is_supported(void);

/* Zero-sync dynamic BF16 [M, K] (* optional inv_smooth_bf16[K]) -> packed E2M1 [pad16(M), K/2]
 * + swizzled UE4M3 block scales + device F32 tensor scale (no FWHT-256 rotation!). */
FDIT_API cudaError_t fdit_nvfp4_quant_bf16(
    const void* x_bf16, const void* inv_smooth_bf16,
    void* q_out_u8, void* bscale_out_u8, float* tscale_dev_f32,
    int32_t M, int32_t K, cudaStream_t stream);

/* Fused SwiGLU ([M, 2*K] -> silu(gate)*up [* inv_smooth[K]]) -> dynamic NVFP4. */
FDIT_API cudaError_t fdit_swiglu_nvfp4_quant_bf16(
    const void* x_gate_up_bf16, const void* inv_smooth_bf16,
    void* q_out_u8, void* bscale_out_u8, float* tscale_dev_f32,
    int32_t M, int32_t K, cudaStream_t stream);

/* Fused Concat+SwiGLU ([attn[M,H] | silu(gate)*up[M,mlp_h]] [* inv_smooth[H+mlp_h]]) -> NVFP4. */
FDIT_API cudaError_t fdit_concat_swiglu_nvfp4_quant_bf16(
    const void* attn_bf16, const void* mlp_gu_bf16, const void* inv_smooth_bf16,
    void* q_out_u8, void* bscale_out_u8, float* tscale_dev_f32,
    int32_t M, int32_t H, int32_t mlp_h, cudaStream_t stream);

/* 1-pass NVFP4 quantizers (#404 W-MINED-015): reuse pre-populated device tscale (1 launch, 1x DRAM read!). */
FDIT_API cudaError_t fdit_nvfp4_quant_1pass_bf16(
    const void* x_bf16, const void* inv_smooth_bf16,
    void* q_out_u8, void* bscale_out_u8, const float* cached_tscale_dev_f32,
    int32_t M, int32_t K, cudaStream_t stream);

FDIT_API cudaError_t fdit_swiglu_nvfp4_quant_1pass_bf16(
    const void* x_gate_up_bf16, const void* inv_smooth_bf16,
    void* q_out_u8, void* bscale_out_u8, const float* cached_tscale_dev_f32,
    int32_t M, int32_t K, cudaStream_t stream);

FDIT_API cudaError_t fdit_concat_swiglu_nvfp4_quant_1pass_bf16(
    const void* attn_bf16, const void* mlp_gu_bf16, const void* inv_smooth_bf16,
    void* q_out_u8, void* bscale_out_u8, const float* cached_tscale_dev_f32,
    int32_t M, int32_t H, int32_t mlp_h, cudaStream_t stream);

/* Fused AdaLN (mean/var LayerNorm + (1+scale)*nv + shift) + optional SmoothQuant inv_smooth
 * + 1-pass NVFP4 quantization (using pre-recorded device tensor_scale).
 * Supports optional 2nd modulation span for rows [span0_len .. M) when scale1_bf16 && shift1_bf16
 * (fuses FLUX.3 joint [img, txt] single_block into 1 kernel launch at ANY resolution, even when
 * span0_len is not a multiple of 128!). For single-span callers pass span0_len=M, scale1=shift1=NULL. */
FDIT_API cudaError_t fdit_adaln_nvfp4_quant_1pass_bf16(
    const void* x_bf16,
    const void* scale0_bf16,
    const void* shift0_bf16,
    const void* scale1_bf16,       /* nullable; must both be set or both NULL */
    const void* shift1_bf16,       /* nullable */
    int32_t span0_len,             /* in [0, M] when scale1!=NULL; ignored or M when NULL */
    const void* inv_smooth_bf16,   /* nullable */
    void* q_out_u8,
    void* bscale_out_u8,
    const float* cached_tscale_dev_f32,
    int32_t M,
    int32_t K,
    float eps,
    cudaStream_t stream);

FDIT_API cudaError_t fdit_nvfp4_scale_copy_dev(
    const float* src_tscale_dev_f32, float* dst_tscale_dev_f32, float mult, cudaStream_t stream);

/* Native sm_120 cuBLASLt NVFP4 GEMM: out_bf16[M,N] = (q_x @ q_w^T) * (*ts_x * ts_w) [+ residual].
 * Cleanly returns cudaErrorNotSupported on sm_86. Zero host synchronization! */
FDIT_API cudaError_t fdit_nvfp4_gemm_bf16(
    void* cublaslt_handle,
    const void* q_x_u8, const void* q_w_u8,
    const void* bs_x_u8, const void* bs_w_u8,
    const float* tscale_x_dev_f32, float tscale_w_host_f32,
    float* alpha_beta_dev_2f32,
    const void* residual_bf16, void* out_bf16,
    void* lt_ws, size_t lt_ws_bytes,
    int32_t M, int32_t N, int32_t K, cudaStream_t stream);

/* Gated residual add: x[0..rows, c] += out[0..rows, c] * gate[c] (in-place on span pointers). */
FDIT_API cudaError_t fdit_gated_residual_add_bf16(
    void* x_bf16,
    const void* out_bf16,
    const void* gate_bf16,       /* [K] */
    int32_t rows,
    int32_t K,
    cudaStream_t stream);

/* Unquantized AdaLN -> BF16 (used for final_layer before BF16 linear projection). */
FDIT_API cudaError_t fdit_adaln_bf16(
    const void* x_bf16,
    const void* mod_scale_bf16,
    const void* mod_shift_bf16,
    void* out_bf16,
    int32_t M,
    int32_t K,
    float eps,
    cudaStream_t stream);

/* Elementwise SiLU on BF16 tensor [n] (supports in-place). */
FDIT_API cudaError_t fdit_silu_bf16(const void* in_bf16, void* out_bf16, int32_t n, cudaStream_t stream);

/* Elementwise add on BF16 tensor [n]: out[i] = a[i] + b[i]. */
FDIT_API cudaError_t fdit_add_bf16(const void* a_bf16, const void* b_bf16, void* out_bf16, int32_t n, cudaStream_t stream);

/* Elementwise subtract on BF16 tensor [n]: out[i] = a[i] - b[i]. */
FDIT_API cudaError_t fdit_sub_bf16(const void* a_bf16, const void* b_bf16, void* out_bf16, int32_t n, cudaStream_t stream);

/* Compute L1 delta sums for First-Block Cache (FBC):
 *   sums2_dev_f32[0] = sum(|(after_b0[i] - before_b0[i]) - prev_delta[i]|)
 *   sums2_dev_f32[1] = sum(|prev_delta[i]|). */
FDIT_API cudaError_t fdit_fbc_delta_l1_bf16(
    const void* after_b0_bf16,
    const void* before_b0_bf16,
    const void* prev_delta_bf16,
    float* sums2_dev_f32,
    int32_t n,
    cudaStream_t stream);

/* Transpose [C, HW] <-> [HW, C] in BF16 (patch latent layout conversion). */
FDIT_API cudaError_t fdit_transpose_2d_bf16(const void* in_bf16, void* out_bf16, int32_t rows, int32_t cols, cudaStream_t stream);

/* ---- Opaque Standalone 43-Block Flux3 Engine C ABI (Zero Python / Zero PyTorch!) ---- */

typedef struct FditFlux3Engine FditFlux3Engine;

typedef struct FditFlux3Stats {
    double load_ms;
    double forward_ms;
    double preprocess_txt_ms;
    size_t weights_vram_bytes;
    size_t scratch_vram_bytes;
    int32_t i8_layers;
    int32_t w4a8_layers;
    int32_t w6a8_layers;
    int32_t bf16_layers;
    int32_t hidden_size;
    int32_t num_heads;
    int32_t depth_early;         /* FLUX.3: depth_early (5); FLUX.2: depth_double (8) */
    int32_t depth_single;        /* FLUX.3: 28; FLUX.2: 24 */
    int32_t flow_map;
    int32_t txt_in_dim;          /* FLUX.3: 20480; FLUX.2 Klein 9B: 12288 */
    int32_t arch;                /* FDIT_ARCH_FLUX3 (3) or FDIT_ARCH_FLUX2 (2) */
    int32_t nvfp4_layers;        /* Native sm_120 NVFP4 (W4A4 E2M1 + UE4M3 g16) layers */
} FditFlux3Stats;

#define FDIT_ARCH_FLUX2         2
#define FDIT_ARCH_FLUX3         3

/* Built-in attention modes for fdit_flux3_set_attn_mode: */
#define FDIT_ATTN_BF16_FA2      0  /* Pure BF16 mma.sync.m16n8k16 FlashAttention-2 */
#define FDIT_ATTN_SAGE_INT8     1  /* Native INT8 mma.sync.m16n8k32.s8 SageAttention (default!) */
#define FDIT_ATTN_SAGE_INT8_SOL    2  /* Native INT8 SageAttention + Sol-Attn pooled block-skip */
#define FDIT_ATTN_SAGE_INT8_SPARGE 3  /* Native INT8 SageAttention + Sol-Attn + SpargeAttn k_sim guard */

/* Optional external attention callback (e.g. plug in INT8 SageAttention / sol_attn!). */
typedef cudaError_t (*FditAttnCallback)(
    const void* qkv_bf16, void* out_bf16, int32_t N, int32_t num_heads, cudaStream_t stream, void* user_ctx);

FDIT_API int32_t fdit_flux3_create(const char* safetensors_path, FditFlux3Engine** out_engine);
FDIT_API void    fdit_flux3_set_attn_mode(FditFlux3Engine* engine, int32_t mode, float sol_tau, int32_t keep_boundary);
FDIT_API void    fdit_flux3_set_sparge_sim(FditFlux3Engine* engine, float k_sim_thr);
FDIT_API void    fdit_flux3_set_attn_callback(FditFlux3Engine* engine, FditAttnCallback cb, void* user_ctx);
/* Opt-in First-Block Cache (FBC / Wavespeed): skips single_blocks[1..N-1] and reuses cached residual
 * when relative L1 change of single_blocks[0] image-token delta < rel_l1_thr (<= 0 disables). */
FDIT_API void    fdit_flux3_set_fbc(FditFlux3Engine* engine, float rel_l1_thr, int32_t max_consecutive_skips);
FDIT_API void    fdit_flux3_reset_fbc(FditFlux3Engine* engine);
FDIT_API int32_t fdit_flux3_get_fbc_skips(const FditFlux3Engine* engine);
FDIT_API float   fdit_flux3_get_fbc_last_l1(const FditFlux3Engine* engine);
FDIT_API int32_t fdit_flux3_get_stats(const FditFlux3Engine* engine, FditFlux3Stats* out_stats);

/* Wave FD-W9: native TaylorSeer + MagCache zero-training multi-step caching.
 * mode: 0 = OFF (bit-exact zero-overhead), 1 = TAYLOR_SEER (order 1..2 finite-difference
 * Taylor extrapolation on the final DiT output residual), 2 = MAG_CACHE (magnitude-ratio
 * adaptive skip calibrated per step). The cache lives in a fixed pre-allocated BF16 ring of
 * <= 3 latent-sized buffers (zero per-step cudaMalloc, CUDA-Graph safe) and auto-bypasses on
 * warmup steps, shape/batch change, LanPaint / inpaint-renoise / CFG-Zero* boundaries and the
 * final step. Invalid args are rejected cleanly (mode clamped to {0,1,2}). */
#define FDIT_STEP_CACHE_OFF          0
#define FDIT_STEP_CACHE_TAYLOR_SEER  1
#define FDIT_STEP_CACHE_MAG_CACHE    2

typedef struct FditStepCacheStats {
    int32_t mode;            /* effective mode after clamping */
    int32_t interval;        /* cache cadence (>= 1) */
    int32_t warmup_steps;    /* steps < warmup always bypass */
    float   mag_thresh;      /* MagCache magnitude-ratio skip threshold */
    int64_t applied;         /* forwards where the cache path ran */
    int64_t bypassed;        /* forwards forced through full forward + history reset */
    size_t  ring_vram_bytes; /* fixed BF16 ring footprint (0 while OFF / unallocated) */
} FditStepCacheStats;

FDIT_API void    fdit_flux3_set_step_cache(FditFlux3Engine* engine, int32_t mode, int32_t interval, int32_t warmup_steps, float mag_thresh);
FDIT_API int32_t fdit_flux3_get_step_cache_stats(const FditFlux3Engine* engine, FditStepCacheStats* out_stats);
/* Force a step-cache boundary (LanPaint / inpaint-renoise / CFG-Zero* applied outside the
 * engine): resets the cached residual history + sticky step counter so warmup re-applies. */
FDIT_API void    fdit_flux3_step_cache_boundary(FditFlux3Engine* engine);

/* Run one full 43-block FLUX.3 denoising step (B=1, no-ref t2i; txt_states cached automatically when reuse_txt != 0!).
 * x_in_bf16 & out_bf16: [1, 128, lat_h, lat_w] on device.
 * txt_bf16: [1, txt_len, 20480] on device (ignored when reuse_txt != 0 and cache valid).
 * next_sigma_f32: only used when flow_map == 1 (FLUX.3 SD). */
FDIT_API int32_t fdit_flux3_forward(
    FditFlux3Engine* engine,
    const void* x_in_bf16,
    int32_t lat_h,
    int32_t lat_w,
    float timestep_f32,
    float next_sigma_f32,
    const void* txt_bf16,
    int32_t txt_len,
    int32_t reuse_txt,
    void* out_bf16,
    cudaStream_t stream);

/* Phase L-1a: Prefill & cache post-RoPE [K, V] states for one or more FLUX.2 reference latents
 * (exact BFL flux2 causal_attn_fn semantics: reference tokens attend ONLY to reference tokens at t=0;
 * subsequent fdit_flux3_forward calls attend [txt, img] -> [txt, img, ref_0, ..., ref_{K-1}]).
 *   - ref_latents_bf16[i]: [1, 128, ref_h[i], ref_w[i]] NCHW BF16 (host if is_device_ptr==0, else device).
 *   - ref_index_scale: RoPE axis-0 spacing between refs (pass <= 0.0f for official FLUX.2 default 10.0f).
 *   - Auto-selects GPU-resident KV cache or double-buffered pinned-host offload (override via
 *     FDIT_KV_HOST_OFFLOAD=1 or =0). Calling with num_refs==0 clears the KV cache.
 *   - Supported on FDIT_ARCH_FLUX2 only. Returns 0 on success, negative on error. */
FDIT_API int32_t fdit_flux2_set_ref_latents(
    FditFlux3Engine* engine,
    const void* const* ref_latents_bf16,
    const int32_t* ref_h,
    const int32_t* ref_w,
    int32_t num_refs,
    int32_t is_device_ptr,
    float ref_index_scale,
    cudaStream_t stream);

/* Release all cached reference KV buffers (device + pinned host) and return to normal T2I/I2I. */
FDIT_API void fdit_flux2_clear_ref_kv(FditFlux3Engine* engine);

/* Phase S1-b: Enable/disable DyPE dynamic spectral 2D-RoPE (arXiv:2510.20766) for native 1.5K-2K.
 * Updates a fixed 192 B device LUT before cudaGraphLaunch (0.00 ms overhead, 0 CUDA-Graph recapture!).
 *   - enable: 0 = OFF (bit-exact default), 1 = ON.
 *   - base_lat_h / base_lat_w: anchor latent grid (<= 0 -> 64x64 = 1024x1024 px).
 *   - strength: blend in [0, 2] (<= 0 -> 1.0); exponent: time decay (<= 0 -> 2.0).
 *   - reset_t: resets kappa=1.0 (native RoPE) for timestep <= reset_t (<= 0 -> 0.35). */
FDIT_API void fdit_flux3_set_dype(
    FditFlux3Engine* engine,
    int32_t enable,
    int32_t base_lat_h,
    int32_t base_lat_w,
    float strength,
    float exponent,
    float reset_t);

/* Phase S1-b: Configure Untwist RoPE (arXiv:2602.05013) applied to reference K spatial axes (y,x)
 * during subsequent fdit_flux2_set_ref_latents() calls (runs BEFORE storage / smoothing).
 *   - beta: 0.0 = exact layout lock (default, bit-exact Phase L-1a), 1.0 = full 2D spatial untwist.
 *   - high_freq_frac: fraction of highest spatial RoPE frequency bands in (0, 1] (<= 0 -> 1.0). */
FDIT_API void fdit_flux2_set_ref_untwist(
    FditFlux3Engine* engine,
    float beta,
    float high_freq_frac);

/* Phase S1-b: Persistent cross-shot .fditkv KV-cache bank (atomic .tmp -> rename, mmap reload).
 * Saves/loads flat per-block [N_ref, 2*H] BF16 slices with versioned header, arch_hash & checksum.
 * Returns 0 on success, negative on error. */
FDIT_API int32_t fdit_flux2_save_ref_kv(
    const FditFlux3Engine* engine,
    const char* path);

FDIT_API int32_t fdit_flux2_load_ref_kv(
    FditFlux3Engine* engine,
    const char* path,
    cudaStream_t stream);

/* Phase S1-b: Normalized Attention Guidance (NAG, arXiv:2505.21179) — native 4-step negative prompt
 * via a separate lightweight N_neg <= 128 micro-FA2 cross-attention pass (0 overhead when OFF;
 * zero bloat on SageAttention inner MMA registers!).
 *   - neg_txt_bf16: [1, neg_len, txt_in_dim] BF16 (host if is_device_ptr==0, else device).
 *     Pass NULL, neg_len==0, or nag_scale<=1.0f to disable & free NAG buffers.
 *   - nag_scale: guidance scale (> 1.0f, e.g. 5.0..11.0; 1.0 = identity).
 *   - nag_tau:   per-head L1 norm-ratio clamp (<= 0 -> 2.5f).
 *   - nag_alpha: convex blend weight in (0, 1] (<= 0 -> 0.20f).
 *   - pos_active_len: active non-pad token count in positive prompt (<= 0 -> min(txt_len, 128)). */
FDIT_API int32_t fdit_flux2_set_nag(
    FditFlux3Engine* engine,
    const void* neg_txt_bf16,
    int32_t neg_len,
    int32_t is_device_ptr,
    float nag_scale,
    float nag_tau,
    float nag_alpha,
    int32_t pos_active_len,
    cudaStream_t stream);

FDIT_API void fdit_flux2_clear_nag(FditFlux3Engine* engine);

FDIT_API void fdit_flux3_destroy(FditFlux3Engine* engine);

/* ---- Phase G Standalone Zero-Python Hann Tiled BF16 FLUX.2/FLUX.3 VAE Decoder ---- */

typedef struct FditFlux2Vae FditFlux2Vae;

typedef struct FditFlux2VaeStats {
    double load_ms;
    double decode_ms;
    size_t weights_vram_bytes;
    size_t scratch_vram_bytes;
    int32_t tiles_x;
    int32_t tiles_y;
    int32_t tile_latent;
    int32_t overlap_latent;
    int32_t sync_groupnorm;
} FditFlux2VaeStats;

/* Load decoder + bn weights ONLY (~95 MiB BF16) from flux2-vae.safetensors (zero cuDNN / Python!). */
FDIT_API int32_t fdit_flux2_vae_create(const char* safetensors_path, FditFlux2Vae** out_vae);

/* Decode [1, 128, lat_h, lat_w] NCHW BF16 latent -> [lat_h*16, lat_w*16, 3] HWC RGB uint8 on host.
 * Uses border-aware 2D raised-cosine Hann tiling + optional strided FP32 Global GroupNorm sync
 * (0 seam drift, < 1 GiB VRAM even at 4096x4096!).
 *   - is_device_ptr: 0 if latent_bf16 is host pointer, != 0 if CUDA device pointer.
 *   - tile_latent <= 0 defaults to 64 (48 uses ~580 MiB VRAM for 4-8 GB GPUs).
 *   - overlap_latent < 0 defaults to 12. */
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
    cudaStream_t stream);

/* Wave FD-W33c: decode already-denormalized 32-channel NCHW FP32 latents [32, lat_h, lat_w]
 * (from fdit_ideogram46_unpack_out_latent_f32 -> output RGB8 [lat_h*8, lat_w*8, 3]) directly
 * through the 32-channel decoder (post_quant_conv if present -> conv_in -> 8x Hann-tiled
 * upsample), SKIPPING bn_mean/bn_std and the 2x2 unpatchify! Ideogram 4.6's VAE stores bn.* in
 * (pi,pj,c) order while FLUX.2 stores (c,pi,pj), so unpacking to raw [32, lh, lw] first gives
 * exact 0-ULP parity on ideogram46_vae_bf16.safetensors!
 *   - lat_h/lat_w are ALREADY the 32-ch spatial dims (e.g. 128x128 for 1024x1024 RGB, NOT
 *     64x64!), so RGB output is (lat_h*8) x (lat_w*8) x 3 (scale=8 like is_flux1_16ch).
 *   - is_device_ptr: 0 if latent_f32_nchw is host pointer, != 0 if CUDA device pointer.
 *   - tile_latent must be >= 16 (clamped to <= 128); overlap_latent must be >= 0 (clamped to
 *     tile_latent - 1). sync_groupnorm uses the fixed 0.5f Hann GN blend alpha.
 * Returns 0 on success, negative error code on failure. */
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
    cudaStream_t stream);

FDIT_API int32_t fdit_flux2_vae_get_stats(const FditFlux2Vae* vae, FditFlux2VaeStats* out_stats);
FDIT_API void    fdit_flux2_vae_destroy(FditFlux2Vae* vae);

/* Fused GPU Euler step: x_f32[i] += dt * bf16_to_f32(vel_bf16[i]);
 * if (x_next_bf16 != NULL) x_next_bf16[i] = f32_to_bf16_rn(x_f32[i]);
 * Capture-safe (no alloc, no sync, launched strictly on stream).
 * Returns 0 on success, -1 on invalid args, or CUDA error code != 0. */
FDIT_API int fdit_euler_step_f32_bf16(float* x_f32, const void* vel_bf16,
                                      void* x_next_bf16, float dt,
                                      int64_t n, cudaStream_t stream);

/* Phase S1-b: Masked GPU Euler step supporting Differential Diffusion (per-pixel sigma_start[hw]
 * in [0,1]: keeps x_t = (1-next_sigma)*x_src + next_sigma*noise while next_sigma > mask[p] or
 * mask[p] <= 0) and optional spatially-masked Detail Daemon velocity blend (vel + dm*(vel_d-vel)).
 * All optional pointers may be NULL. Capture-safe, NCHW layout [channels, hw]. */
FDIT_API int fdit_euler_step_masked_f32_bf16(
    float* x_f32,
    const void* vel_bf16,
    const void* vel_detail_bf16,   /* nullable */
    const float* detail_mask_f32,  /* nullable [hw] device F32 */
    const void* x_src_bf16,        /* nullable [channels, hw] clean source latent */
    const void* noise_bf16,        /* nullable [channels, hw] initial unit noise eps */
    const float* diff_mask_f32,    /* nullable [hw] device F32 sigma_start in [0, 1] */
    void* x_next_bf16,             /* nullable [channels, hw] */
    float dt,
    float next_sigma,
    int32_t channels,
    int32_t hw,
    cudaStream_t stream);

/* ---- Phase S0-a Native Zero-Python Qwen3 / Llama Dense Transformer Text Encoder ---- */

typedef struct fdit_qwen3_te fdit_qwen3_te_t;

#define FDIT_TE_MODE_AUTO      0  /* resident if free VRAM >= weights + 1.5 GiB, else stream */
#define FDIT_TE_MODE_RESIDENT  1  /* keep active layers 0..num_layers_active-1 on GPU */
#define FDIT_TE_MODE_STREAM    2  /* 2-slot DoubleBufBlockStreamer (< 350 MiB peak VRAM!) */

#define FDIT_TE_DTYPE_BF16     0
#define FDIT_TE_DTYPE_FP16     1
#define FDIT_TE_DTYPE_FP8      2
#define FDIT_TE_DTYPE_NVFP4    3
#define FDIT_TE_DTYPE_INT8     4
#define FDIT_TE_DTYPE_W4A8     5

typedef struct FditQwen3TeInfo {
    int32_t vocab_size;
    int32_t hidden_size;
    int32_t num_layers_total;      /* total layers present in checkpoint (e.g. 36) */
    int32_t num_layers_active;     /* loaded & executed layers 0..max_extract-1 (e.g. 27, -25%!) */
    int32_t q_heads;
    int32_t kv_heads;
    int32_t head_dim;
    int32_t q_dim;                 /* q_heads * head_dim (4096 on Qwen3-4B where hidden_size=2560) */
    int32_t kv_dim;                /* kv_heads * head_dim (1024 on Qwen3-4B & 8B) */
    int32_t intermediate_size;
    int32_t has_qk_norm;           /* 1 for Qwen3, 0 for Llama / Mistral-3 */
    int32_t num_extract;           /* number of extracted hidden states K (e.g. 3 for {9,18,27}) */
    int32_t out_dim;               /* num_extract * hidden_size (7680 for 4B, 12288 for 8B) */
    int32_t active_mode;           /* resolved FDIT_TE_MODE_RESIDENT (1) or FDIT_TE_MODE_STREAM (2) */
    int32_t is_loaded;             /* 1 if GPU resources allocated, 0 after fdit_qwen3_te_unload() */
    int32_t embed_dtype;           /* FDIT_TE_DTYPE_* of CPU-mmapped embed_tokens table */
    int32_t embed_convrot;         /* 1 if embed_tokens uses Regular FWHT-256 ConvRot */
    int32_t nvfp4_linears;         /* active linear count by format across layers 0..active-1 */
    int32_t fp8_linears;
    int32_t bf16_linears;
    int32_t fp16_linears;
    int32_t int8_linears;
    int32_t w4a8_linears;
    int32_t native_nvfp4_hw;       /* 1 if cc >= 120 FP4 Tensor Cores active, 0 if BF16 dequant fallback */
    float   rope_theta;
    float   rms_norm_eps;
    size_t  weights_vram_bytes;    /* resident arena or 2 streaming slots (0 when unloaded) */
    size_t  scratch_vram_bytes;    /* activation + workspace VRAM (0 when unloaded) */
    size_t  pinned_host_bytes;     /* pinned host layer staging bytes (stream mode) */
    double  load_ms;
    double  encode_ms;
} FditQwen3TeInfo;

/* Create Qwen3 / Llama dense Transformer text encoder from a .safetensors checkpoint.
 *   - mode: FDIT_TE_MODE_AUTO (0), FDIT_TE_MODE_RESIDENT (1), or FDIT_TE_MODE_STREAM (2).
 *   - extract_layers: HF / ComfyUI hidden_states indices (0 = raw embed_tokens, k = output after
 *     0-based layer k-1). Pass NULL / num_extract == 0 for FLUX.2 Klein default {9, 18, 27}
 *     (loads & runs only layers 0..26, skipping blocks 27..35, model.norm, and lm_head!).
 *   - embed_tokens stays CPU-mmapped (0 B GPU VRAM).
 * Returns 0 on success, negative error code on failure. */
FDIT_API int32_t fdit_qwen3_te_create(
    const char* safetensors_path,
    int32_t mode,
    const int32_t* extract_layers,
    int32_t num_extract,
    fdit_qwen3_te_t** out_te);

FDIT_API int32_t fdit_qwen3_te_get_info(
    const fdit_qwen3_te_t* te,
    FditQwen3TeInfo* out_info);

/* Encode token_ids_host[seq_len] (int32) -> out_bf16[1, seq_len, num_extract * hidden_size] BF16.
 *   - attn_mask_host: optional uint8[seq_len] (1 = valid key, 0 = masked pad key), or NULL (all 1).
 *     Every query qi attends to keys ki <= qi with attn_mask[ki] != 0 (right-padded output rows
 *     stay nonzero matching ComfyUI/PyTorch; all-masked prefix rows emit safe 0.0f without NaN).
 *   - out_is_device: 0 if out_bf16 is a host pointer, != 0 if CUDA device pointer (zero-copy!).
 *   - Transparently reloads GPU resources from the kept mmap if called after fdit_qwen3_te_unload().
 * Returns 0 on success, negative error code on failure. */
FDIT_API int32_t fdit_qwen3_te_encode_ids(
    fdit_qwen3_te_t* te,
    const int32_t* token_ids_host,
    const uint8_t* attn_mask_host,
    int32_t seq_len,
    void* out_bf16,
    int32_t out_is_device,
    cudaStream_t stream);

/* Release ALL GPU memory (weights, streaming slots, scratch, cuBLASLt workspace/handle) and
 * pinned host staging to 0 B while keeping the read-only CPU safetensors mmap alive for fast reload. */
FDIT_API void fdit_qwen3_te_unload(fdit_qwen3_te_t* te);

/* Free all GPU, pinned host, and CPU mmap resources. Safe to call with NULL. */
FDIT_API void fdit_qwen3_te_destroy(fdit_qwen3_te_t* te);

#ifdef __cplusplus
}
#endif

/* Ferrite-DiT C++/CUDA Runtime Release Version (v0.2.0). */
#define FDIT_VERSION_MAJOR  0
#define FDIT_VERSION_MINOR  2
#define FDIT_VERSION_PATCH  0
#define FDIT_VERSION_STRING "0.2.0"

/* Extension public headers (also safe to include standalone in any order). */
#include "fdit_vae_ext.h"
#include "fdit_darkroom_fx.h"
#include "fdit_lora_fold.h"
#include "fdit_seedvr2.h"
#include "fdit_edit_ops.h"
#include "fdit_alpha_decoder.h"
#include "fdit_minimax_h3.h"
#include "fdit_samplers.h"
#include "fdit_optical_v4.h"
#include "fdit_optical_latents.h"
#include "fdit_zimage.h"
#include "fdit_depth.h"
#include "fdit_ben3.h"
#include "fdit_qwen3vl_te.h"
#include "fdit_qwen21_pipeline.h"
#include "fdit_ideogram46.h"
#include "fdit_ntss_relight.h"

#endif /* FERRITE_DIT_API_H */
