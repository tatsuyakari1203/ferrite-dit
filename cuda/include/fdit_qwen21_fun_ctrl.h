/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Ferrite-DiT FD-Q21-W3 — Pure-CUDA Qwen-Image-2.1 FunControlNet Union Masked
 * Inpaint Patch (FDIT_API C ABI). ZERO Python / PyTorch / ComfyUI runtime deps.
 *
 * Architecture (tensor-exact vs qwen_image_2.1_fun_controlnet_union_int8_convrot.safetensors,
 * 390 tensor keys, 113x INT8-ConvRot linears):
 *   - control_img_in:            BF16 Linear(129 -> 4096, bias=True)
 *   - control_blocks[0..15]:     16 identical QwenImage21TransformerBlocks
 *       (inner_dim=4096, 32 heads x head_dim 128, mlp=12288 SwiGLU,
 *        scale-only non-affine LayerNorm*(1+scale)+shift with tanh(gate) branch
 *        gating, per-head QK-RMSNorm (norm_q/norm_k [128]), 192->96 INT8-ConvRot
 *        linears stored as I8 [N,K] + F32 row scales [N,1] + U8[72] comfy_quant)
 *     PLUS control_blocks[0].before_proj (INT8-ConvRot 4096->4096+bias, ONLY on block 0!)
 *     AND  control_blocks[0..15].after_proj (INT8-ConvRot 4096->4096+bias).
 *
 * Conditioning packing (EXACT 129-ch channel order — DO NOT invert or swap!):
 *   [control_64 (ch 0..63) | keep_1 (ch 64) | inpaint_64 (ch 65..128)]  (CHW planes)
 *   regen = (mask >= 0.5f); inpaint fills regen pixels with mid-gray 0.5f (= 0.0 in [-1,1]);
 *   keep_1 = 1.0f - nearest-downsampled(regen) to (h_lat, w_lat). NO polarity inversion!
 *
 * Injection gating: even base blocks {0,2,...,30} only; control block idx = base/2;
 * active iff sigma in [sigma_low, sigma_high] inclusive. Odd base_block_idx and
 * out-of-range sigma are exact bit-preserving no-ops (x_inout untouched).
 */

#ifndef FDIT_QWEN21_FUN_CTRL_H
#define FDIT_QWEN21_FUN_CTRL_H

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
#define FDIT_QWEN21_FUN_CTRL_OK           0
#define FDIT_QWEN21_FUN_CTRL_ERR_ARG     -1  /* NULL required ptr / bad dims / bad sigma args */
#define FDIT_QWEN21_FUN_CTRL_ERR_IO      -2  /* safetensors path missing / unreadable */
#define FDIT_QWEN21_FUN_CTRL_ERR_FORMAT  -3  /* header parse fail / missing or malformed tensor keys */
#define FDIT_QWEN21_FUN_CTRL_ERR_CUDA    -4  /* CUDA allocation / copy / launch error */
#define FDIT_QWEN21_FUN_CTRL_ERR_OOM     -5  /* VRAM exhausted (resident mode) */
#define FDIT_QWEN21_FUN_CTRL_INTERNAL    -6  /* inconsistent internal state */

/* Opaque context handle (defined only inside fdit_qwen21_fun_ctrl.cu). */
typedef struct FditQwen21FunCtrl FditQwen21FunCtrl;

/*
 * Runtime configuration. Layout is ABI-frozen at 32 bytes / 4-byte alignment.
 * stream_blocks_low_vram: 1 (default) = stream one control block's INT8-ConvRot weights
 *   through a single reusable device staging arena per step (~420 MiB VRAM budget incl.
 *   resident pieces & workspace); 0 = keep all 16 blocks resident in VRAM (~3.3 GiB).
 * strength: residual injection scale for after_proj(c) on every active even block.
 * start_percent / end_percent: sigma gating window [start_percent, end_percent].
 * reserved[4]: must be zero (future ABI slack; ignored numerically).
 */
typedef struct FditQwen21FunCtrlConfig {
    int32_t stream_blocks_low_vram; /* default 1 -> ~420 MiB VRAM */
    float   strength;               /* default 1.0f */
    float   start_percent;          /* default 0.0f */
    float   end_percent;            /* default 0.85f */
    float   reserved[4];            /* must be zero */
} FditQwen21FunCtrlConfig;

/* Fill cfg with defaults (stream_blocks_low_vram=1, strength=1.0, start=0.0, end=0.85, reserved=0). NULL-safe no-op. */
FDIT_API void fdit_qwen21_fun_ctrl_default_config(FditQwen21FunCtrlConfig* cfg);

/*
 * Load & validate the FunControlNet safetensors file (mmap read-only, bounded JSON header parse).
 * cfg may be NULL (defaults used). Verifies every required key/dtype/shape/byte-extent of the
 * 390-key union layout (control_img_in BF16 + 16 blocks of INT8-ConvRot attn/mlp/after_proj +
 * block-0 before_proj). On any failure *out_ctx is untouched and no context is allocated.
 */
FDIT_API int32_t fdit_qwen21_fun_ctrl_load(const char* safetensors_path,
                                           const FditQwen21FunCtrlConfig* cfg,
                                           FditQwen21FunCtrl** out_ctx);

/* Release every device/host resource owned by ctx (safe on all partial-load paths; NULL-safe). */
FDIT_API void fdit_qwen21_fun_ctrl_free(FditQwen21FunCtrl* ctx);

/*
 * Prepare the union masked-inpaint conditioning image (all pointers DEVICE memory, mid-gray fill):
 *   regen[i]      = (mask_hw[i] >= 0.5f)                      -> 1.0f else 0.0f
 *   out_inpaint   = src_rgb*(1.0f - regen) + 0.5f*regen       (per RGB channel; mid-gray 0.5f == 0.0 in [-1,1])
 *   out_keep_lat[ly,w_lat+lx] = 1.0f - nearest(regen -> h_lat x w_lat)
 * nearest-downsample maps latent cell (ly,lx) to source pixel
 *   sy = clamp((int)((ly + 0.5f) * ((float)H / (float)h_lat)), 0, H-1), analogously sx for width/w_lat.
 * DO NOT invert polarity: regen pixels are FILLED (mid-gray), keep_1 marks the KEPT region as 1-regen.
 */
FDIT_API int32_t fdit_qwen21_fun_ctrl_prepare_inpaint_image_f32(
    const float* src_rgb_hwc_dev,      /* [H, W, 3] */
    const float* mask_hw_dev,          /* [H, W], >=0.5f => regenerate */
    int width, int height,
    float* out_inpaint_rgb_hwc_dev,    /* [H, W, 3] out */
    float* out_keep_lat_dev,           /* [h_lat, w_lat] out */
    int h_lat, int w_lat,
    cudaStream_t stream);

/*
 * Pack the EXACT 129-channel conditioning tensor (CHW planes of h_lat*w_lat each):
 *   out[c*h*w + j] = c <  64 : control_64chw_dev ? control_64[c*h*w+j] : 0.0f   (nullable -> zeros!)
 *                    c == 64 : keep_1hw_dev[j]
 *                    c >  64 : inpaint_64chw_dev[(c-65)*h*w+j]
 * Channel order [control_64 (0..63) | keep_1 (64) | inpaint_64 (65..128)] is contractual — never swap!
 */
FDIT_API int32_t fdit_qwen21_fun_ctrl_pack_129_f32(
    const float* control_64chw_dev,    /* [64,h,w] or NULL -> zero plane */
    const float* keep_1hw_dev,         /* [h,w] */
    const float* inpaint_64chw_dev,    /* [64,h,w] */
    int h_lat, int w_lat,
    float* out_129chw_dev,             /* [129,h,w] out */
    cudaStream_t stream);

/*
 * One even-base-block FunControlNet injection step. All pointers DEVICE memory on `stream`.
 *   base_block_idx in {0..31}: odd values are EXACT bit-preserving no-ops (success).
 *   Even idx runs control block b = idx/2 in {0..15} iff sigma_low <= sigma <= sigma_high
 *   (inclusive); otherwise an exact bit-preserving no-op (success). NaN sigma -> ERR_ARG.
 * Buffer shapes: control_129_tok [total_len,129], x_pristine [total_len,4096],
 *   mod_rows [total_len, 6*4096] rows laid out per token as
 *   [shift_msa | scale_msa | gate_msa | shift_mlp | scale_mlp | gate_mlp],
 *   pe_rope [total_len,128] per-token rotation with cos(theta_j) at j<64 and sin(theta_j) at j>=64
 *   (shared across the 32 heads; consecutive-pair rotation applied within each head_dim=128,
 *   ComfyUI apply_rope1 style: pair (2j, 2j+1) rotated by theta_j),
 *   c_state / x_inout [total_len,4096]. prefix_len must satisfy 0 <= prefix_len <= total_len
 *   (validated; reserved for caller-side conditioning-prefix semantics).
 * Block 0 additionally seeds state: c_state = control_img_in(tok)+bias -> before_proj INT8-ConvRot(+bias)
 *   -> c_state += x_pristine. Every active block then runs the full QwenImage21TransformerBlock on c_state
 *   and injects x_inout += strength * after_proj_b(c_new). Call block 0 before blocks b>0 (ordering contract).
 */
FDIT_API int32_t fdit_qwen21_fun_ctrl_step_block_f32(
    FditQwen21FunCtrl* ctx,
    int base_block_idx, float sigma, float sigma_low, float sigma_high,
    const float* x_pristine_dev, const float* control_129_tok_dev,
    const float* mod_rows_dev, const float* pe_rope_dev,
    int total_len, int prefix_len,
    float* c_state_dev, float* x_inout_dev,
    cudaStream_t stream);

#ifdef __cplusplus
} /* extern "C" */

static_assert(sizeof(FditQwen21FunCtrlConfig) == 32, "FditQwen21FunCtrlConfig must be 32 bytes");
static_assert(alignof(FditQwen21FunCtrlConfig) == 4, "FditQwen21FunCtrlConfig must have 4-byte alignment");
#else /* !__cplusplus — strict C11 checks */
_Static_assert(sizeof(FditQwen21FunCtrlConfig) == 32, "FditQwen21FunCtrlConfig must be 32 bytes");
#if !defined(_MSC_VER)
_Static_assert(_Alignof(FditQwen21FunCtrlConfig) == 4, "FditQwen21FunCtrlConfig must have 4-byte alignment");
#endif
#endif /* __cplusplus */

#endif /* FDIT_QWEN21_FUN_CTRL_H */
