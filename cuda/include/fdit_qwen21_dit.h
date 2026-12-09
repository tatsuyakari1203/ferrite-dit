/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Ferrite-DiT FD-Q21-W2 — Pure-CUDA Qwen-Image-2.1 7B INT8-ConvRot 32-Layer DiT
 * Backbone C ABI (Base & Turbo unified engine). Zero Python / PyTorch / ComfyUI.
 *
 * Architecture (tensor-exact vs qwen_image_2.1_int8_convrot.safetensors [649 keys]
 * and qwen_image_2.1_turbo_int8_convrot.safetensors [680 keys]):
 *   - Single-stream 32-layer MMDiT: inner_dim=4096, num_heads=32, head_dim=128,
 *     mlp_hidden=12288, in=out_channels=64, eps=1e-6, axes_dims_rope=(16,56,56), theta=10000.
 *   - 192 quantized linears (32 x {to_q,to_k,to_v,to_out.0,img_mlp.gate_up,img_mlp.out})
 *     stored as I8 [N,K] + F32 per-output-channel scale [N,1] (int8_tensorwise + convrot g256).
 *   - Prefix KV cache + multi-ref 3D RoPE sequence splicing, dual-row (sigma / t=0) modulation.
 *   - Turbo auto-detect: extra transformer_blocks.{1..31}.attn.comfy_attention.config keys
 *     enable the SageAttention-style block set (block 0 always BF16 FA-2 style path).
 *
 * Strictly C11-clean (gcc -std=c11 -Wall -Wextra -Werror -Wpedantic), Windows (MSVC /
 * clang-cl) and Linux (GCC / Clang) portable. Targets sm_80 .. sm_120.
 */

#ifndef FDIT_QWEN21_DIT_H
#define FDIT_QWEN21_DIT_H

#include <cuda_runtime.h>

#include <stddef.h>
#include <stdint.h>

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

/* ---- Return codes (0 = success, negative = error) ---- */
#define FDIT_QWEN21_OK           0
#define FDIT_QWEN21_ERR_ARG     -1  /* NULL / invalid argument                          */
#define FDIT_QWEN21_ERR_IO      -2  /* safetensors path unreadable                      */
#define FDIT_QWEN21_ERR_FORMAT  -3  /* missing / malformed / wrong-shape tensor keys    */
#define FDIT_QWEN21_ERR_CUDA    -4  /* CUDA driver / kernel failure                     */
#define FDIT_QWEN21_ERR_OOM     -5  /* VRAM exhaustion                                  */
#define FDIT_QWEN21_ERR_INTERNAL -6 /* inconsistent internal state                      */

/* ---- Opaque engine handle ---- */
typedef struct FditQwen21Dit FditQwen21Dit;

/* ---- Engine configuration (all flags int; reserved must be zeroed by default_config) ---- */
typedef struct FditQwen21DitConfig {
    int use_prefix_kv_cache;        /* Enable prefix KV cache (step 0 computes+caches prefix K/V for all 32 layers) */
    int prefix_cache_int8;          /* Store cached prefix K/V rowwise-int8 (+f32 row scales) instead of BF16       */
    int use_sage_attn_blks_1_31;    /* Turbo only: SageAttention-style INT8-smoothed path on blocks 1..31            */
    int stream_blocks_low_vram;     /* Reserved low-VRAM streaming hint (no-op in resident build)                    */
    int reserved[4];                /* Must remain zero (ABI forward-compat)                                         */
} FditQwen21DitConfig;

/* ---- One reference latent to splice into the text stream ---- */
typedef struct FditQwen21RefLatent {
    const float* latent_64chw_dev;  /* Device F32 [64, h_lat, w_lat] reference latent (CHW, row-major) */
    int h_lat;                      /* Latent height (> 0)                                              */
    int w_lat;                      /* Latent width (> 0)                                               */
    int slot_idx;                   /* Insertion point inside the text token stream (clamped to [0, txt_len]) */
} FditQwen21RefLatent;

/* ---- One denoising step input (all pointers are DEVICE pointers owned by the caller) ---- */
typedef struct FditQwen21StepInput {
    const float* x_64chw_dev;       /* Device F32 target latent [64, h_lat, w_lat] (CHW)                 */
    int h_lat;                      /* Target latent height (> 0)                                        */
    int w_lat;                      /* Target latent width (> 0)                                         */
    float sigma;                    /* Current noise level (finite); dual-row modulation uses bf16(sigma*1000)/1000 */
    const float* txt_bf16_or_f32_dev; /* Device context hidden states [txt_len, 4096]; dtype per txt_is_bf16 */
    int txt_len;                    /* Number of text tokens (>= 0)                                      */
    int txt_is_bf16;                /* != 0 -> context buffer is BF16, else F32                          */
    const FditQwen21RefLatent* refs; /* Array of `num_refs` reference latents (may be NULL when num_refs == 0) */
    int num_refs;                   /* Number of reference latents (>= 0)                                */
    int reset_prefix_cache;         /* != 0 -> drop any cached prefix before this step                   */
    int use_prefix_cache;           /* != 0 -> run target-only rows against cached prefix K/V on a hit   */
} FditQwen21StepInput;

/* ---- Exported C ABI ---- */

/* Fill `cfg` with defaults (prefix cache ON, int8 cache OFF, sage ON, no streaming). */
FDIT_API void fdit_qwen21_dit_default_config(FditQwen21DitConfig* cfg);

/* Load + validate a Qwen-Image-2.1 INT8-ConvRot checkpoint (base 649-key or turbo 680-key).
 * Auto-detects turbo via transformer_blocks.{i}.attn.comfy_attention.config keys.
 * On any failure every partial CUDA allocation is released (0 B VRAM leak). Returns FDIT_QWEN21_OK. */
FDIT_API int32_t fdit_qwen21_dit_load(
    const char* safetensors_path,
    const FditQwen21DitConfig* cfg,
    FditQwen21Dit** out_ctx);

/* Destroy the engine and release every device / pinned host allocation. NULL-safe. */
FDIT_API void fdit_qwen21_dit_free(FditQwen21Dit* ctx);

/* Run one unified DiT step. Writes velocity [64, h_lat, w_lat] F32 CHW into `out_vel_64chw_dev`.
 * `stream` may be NULL (legacy default stream). Returns FDIT_QWEN21_OK on success. */
FDIT_API int32_t fdit_qwen21_dit_forward_step_f32(
    FditQwen21Dit* ctx,
    const FditQwen21StepInput* in,
    float* out_vel_64chw_dev,
    cudaStream_t stream);

/* Drop the cached prefix K/V of every layer (keeps the engine usable). NULL-safe. */
FDIT_API void fdit_qwen21_dit_clear_prefix_cache(FditQwen21Dit* ctx);

/* ---- FD-Q21-W5c — decoupled per-block FunControlNet residual-injection hook ----
 * All buffer pointers handed to the hook are DEVICE memory owned by the engine for the duration
 * of the call (lazily allocated reusable scratch on ctx, released by fdit_qwen21_dit_free):
 *   x_pristine_dev [total_len, 4096]    F32 residual-stream snapshot taken BEFORE block `base_block_idx`
 *   mod_rows_dev   [total_len, 6*4096]  F32 per-token modulation rows laid out as
 *                                       [shift_msa=0 | scale_msa | gate_msa | shift_mlp=0 | scale_mlp | gate_mlp]
 *                                       (row group 1 for tok < prefix_len, row group 0 otherwise)
 *   pe_rope_dev    [total_len, 128]     F32 per-token rotation: cos(theta_j) at j<64, sin(theta_j) at j>=64
 *                                       (fdit_qwen21_fun_ctrl.h contract)
 *   x_inout_dev    [total_len, 4096]    F32 in/out residual stream (hook may add residuals in place)
 * The hook is invoked at the END of every EVEN block (b & 1) == 0, after the MLP residual gate,
 * with base_block_idx == b and sigma == the step sigma. A non-zero return code aborts the step
 * immediately and is propagated verbatim. Hooked steps force a full-sequence pass (no prefix KV
 * cache use/store) so M == total_len for every hook invocation. */
typedef int32_t (*FditQwen21BlockHookFn)(
    void* user_ctx,
    int32_t base_block_idx,
    float sigma,
    const float* x_pristine_dev,   /* [total_len, 4096] F32 device */
    const float* mod_rows_dev,     /* [total_len, 6*4096] F32 device */
    const float* pe_rope_dev,      /* [total_len, 128] F32 device */
    int32_t total_len,
    int32_t prefix_len,
    float* x_inout_dev,            /* [total_len, 4096] F32 device (in/out) */
    cudaStream_t stream);

/* Unified step WITH optional per-block hook. `hook_fn_opt == nullptr` behaves bit-identically to
 * fdit_qwen21_dit_forward_step_f32 (zero extra allocations / kernels). Otherwise identical argument
 * validation applies; see FditQwen21BlockHookFn for the hook contract. */
FDIT_API int32_t fdit_qwen21_dit_forward_step_with_hook_f32(
    FditQwen21Dit* ctx,
    const FditQwen21StepInput* in,
    FditQwen21BlockHookFn hook_fn_opt,
    void* hook_user_ctx,
    float* out_vel_64chw_dev,
    cudaStream_t stream);

/* ---- Static ABI layout guards (#if !defined(_MSC_VER) _Static_assert guard in #else) ---- */
#if !defined(_MSC_VER)
  #if defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L) && !defined(__cplusplus)
    _Static_assert(sizeof(FditQwen21DitConfig) == 32, "FditQwen21DitConfig must be 32 bytes");
    _Static_assert(offsetof(FditQwen21DitConfig, reserved) == 16, "reserved must start at offset 16");
  #elif defined(__cplusplus) && (__cplusplus >= 201103L)
    static_assert(sizeof(FditQwen21DitConfig) == 32, "FditQwen21DitConfig must be 32 bytes");
    static_assert(offsetof(FditQwen21DitConfig, reserved) == 16, "reserved must start at offset 16");
  #endif
#else
  /* MSVC: <stddef.h> offsetof is a macro usable in constant expressions from VS2015 onward;
   * the sizeof checks below keep parity without _Static_assert pedantics. */
  #define FDIT_QWEN21_CFG_SIZE_CHECK ((sizeof(FditQwen21DitConfig) == 32) ? 1 : -1)
  typedef char fdit_qwen21_cfg_layout_probe[FDIT_QWEN21_CFG_SIZE_CHECK];
#endif

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* FDIT_QWEN21_DIT_H */
