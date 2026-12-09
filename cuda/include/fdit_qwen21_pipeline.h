/*
 * Ferrite-DiT FD-Q21-W5b — End-to-End Zero-Python / Zero-PyTorch / Zero-ComfyUI Pure-CUDA
 * Qwen-Image-2.1 Pipeline Orchestrator.
 *
 * Wires the five already-landed pure-CUDA engines into ONE sequential 16 GB-VRAM choreography
 * (zero OOM on RTX 5060 Ti 16 GB, zero VRAM leak on every path incl. error paths):
 *   Stage 1  fdit_qwen3vl_te_*   (W4)  text (+vision) encode -> [out_len, 4096] F32 device ctx
 *   Stage 2  fdit_qwen21_vae_*   (W1)  optional ref-image -> [64, h/16, w/16] standardized latents
 *   Stage 3  fdit_qwen21_dit_*   (W2)  FlowMatch denoise loop (optional W5a LoRA fold via
 *                                      fdit_lora_fold_convrot into an atomic temp checkpoint)
 *   Stage 4  fdit_qwen21_vae_*   (W1)  texture-fix decode -> [H, W, out_channels] F32 in [0,1]
 *
 * FunControlNet (W3/W3b, fdit_qwen21_fun_ctrl_*): when fun_ctrl_path_opt != NULL the checkpoint is
 * loaded + fully validated and then released BEFORE the DiT loads (explicit, never a silent skip).
 * Residual injection itself requires per-block mod_rows / pe_rope hooks that are NOT part of the
 * frozen W2 C ABI (fdit_qwen21_dit.h exposes only load/free/forward_step/clear_prefix_cache), so
 * no injection is fabricated; ctrl_strength is handed to the validator config verbatim.
 *
 * CUDA TEST HYGIENE: every device buffer handed to a kernel is cudaMalloc'd (host vectors are
 * copied HtoD with sizeof-multiplied byte counts, never passed directly); device output buffers are
 * poisoned with canonical-NaN bit patterns (0x7FC00000) before use; all static __global__ kernels
 * live OUTSIDE any anonymous namespace with internal linkage so nm -g exports ONLY the exact two
 * FDIT_API T symbols below; deterministic Philox4x32-10 + Box-Muller initial noise from cfg->seed.
 */

#ifndef FDIT_QWEN21_PIPELINE_H
#define FDIT_QWEN21_PIPELINE_H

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

/* ---- Return codes (0 = success, negative = error; mirrors the W2 DiT code set) ---- */
#define FDIT_QWEN21_PIPE_OK           0
#define FDIT_QWEN21_PIPE_ERR_ARG     -1  /* NULL pointer / out-of-range config field        */
#define FDIT_QWEN21_PIPE_ERR_IO      -2  /* safetensors file missing / unreadable            */
#define FDIT_QWEN21_PIPE_ERR_FORMAT  -3  /* header parse failure / malformed tensor keys     */
#define FDIT_QWEN21_PIPE_ERR_CUDA    -4  /* CUDA driver / kernel / copy failure               */
#define FDIT_QWEN21_PIPE_ERR_OOM     -5  /* device allocation failure                         */
#define FDIT_QWEN21_PIPE_INTERNAL    -6  /* inconsistent internal state                       */

/* ---- Checkpoint paths (all UTF-8; *_opt may be NULL) ---- */
typedef struct FditQwen21PipelinePaths {
    const char* dit_path;          /* required: qwen_image_2.1[_turbo]_int8_convrot.safetensors   */
    const char* te_path;           /* required: qwen3vl_8b_int8_convrot.safetensors                */
    const char* vae_path;          /* required: texture_fix_vae_for_qwen_image_2.1_bf16.safetensors*/
    const char* lora_path_opt;     /* optional: qwen-image-2.1-consistency.safetensors (NULL=none) */
    const char* fun_ctrl_path_opt; /* optional: fun_controlnet_union int8 convrot (NULL=none)      */
} FditQwen21PipelinePaths;

/* ---- Pipeline configuration.
 * Natural layout: 8 x 4B scalars (32 B) + uint64_t seed at offset 32 (8-byte aligned by contract)
 * + 5 x int32 flags/reserved (20 B) + 4 B tail padding => sizeof == 64, alignof == 8 (uint64_t). */
typedef struct FditQwen21PipelineConfig {
    int32_t width;                 /* output width  (multiple of 16, default 1024)   */
    int32_t height;                /* output height (multiple of 16, default 1024)   */
    int32_t num_steps;             /* [1..100] default 8 (Turbo) / 25 (Base)         */
    int32_t out_channels;          /* {3=RGB, 4=RGBA} default 3                      */
    float   cfg_scale;             /* [1.0..10.0] default 1.0f (1.0 skips uncond fwd!)*/
    float   shift;                 /* FlowMatch shift (>0 finite, default 3.0f):      */
                                   /*   sigma_i = shift*t/(1+(shift-1)*t), t=1-i/N    */
    float   lora_strength;         /* [-2.0..2.0] default 0.80f (used iff lora_path_opt!=NULL) */
    float   ctrl_strength;         /* [0.0..2.0] default 1.0f (used iff fun_ctrl_path_opt!=NULL)*/
    uint64_t seed;                 /* RNG seed for the initial Gaussian latent noise (default 42) */
    int32_t use_prefix_cache;      /* {0,1} default 1 (prefix KV cache across steps)  */
    int32_t vae_tile_size_px;      /* default 0 (untiled); >0 tiled multiple of 16    */
    int32_t is_turbo;              /* {0=Base, 1=Turbo} default 1                     */
    int32_t reserved0;             /* must be 0                                        */
    int32_t reserved1;             /* must be 0                                        */
} FditQwen21PipelineConfig;

/* ---- One edit reference image ([H, W, 3] FP32 RGB in [0,1]).
 * is_device == 0 -> rgb_hwc_ptr is a HOST pointer (the pipeline stages it HtoD itself with
 * sizeof-multiplied byte counts); is_device != 0 -> it must already be a cudaMalloc'd device
 * buffer of at least width*height*3 floats. Host std::vector::data() is NEVER handed to a kernel. */
typedef struct FditQwen21PipelineRefImage {
    const float* rgb_hwc_ptr;      /* [H, W, 3] FP32 in [0,1] (host or device per is_device) */
    int32_t width;                 /* > 0 and % 16 == 0                                      */
    int32_t height;                /* > 0 and % 16 == 0                                      */
    int32_t is_device;             /* 0 = host ptr, 1 = CUDA device ptr                      */
} FditQwen21PipelineRefImage;

/* Fill cfg with defaults: width=height=1024, num_steps=8, out_channels=3, cfg_scale=1.0f,
 * shift=3.0f, lora_strength=0.80f, ctrl_strength=1.0f, seed=42, use_prefix_cache=1,
 * vae_tile_size_px=0, is_turbo=1, reserved0=reserved1=0. NULL-safe no-op. */
FDIT_API void fdit_qwen21_pipeline_default_config(FditQwen21PipelineConfig* out_cfg);

/* Shifted-FlowMatch sigma schedule shared by the implementation AND the test suite:
 *   t_i = 1 - i/num_steps ;  sigma_i = (shift * t_i) / (1 + (shift - 1) * t_i)
 * for i = 0..num_steps (sigma_0 == 1 for any finite shift > 0; sigma[num_steps] == 0 exactly).
 * `shift` must be > 0 and finite (validated by fdit_qwen21_pipeline_run_f32). */
static inline float fdit_qwen21_pipeline_sigma_at(int i, int num_steps, float shift) {
    const float t = 1.0f - (float)i / (float)num_steps;
    return (shift * t) / (1.0f + (shift - 1.0f) * t);
}

/* Run the full end-to-end pipeline. All engine loads/frees happen sequentially inside so peak VRAM
 * stays far below 16 GB (TE <450 MiB streamed -> VAE encode -> DiT 7.3 GiB -> VAE decode), and an
 * RAII guard releases EVERY device allocation on every path (success AND error) => strictly 0 B leak.
 *
 *   cond_token_ids / cond_len            host int32 Qwen3-VL token IDs (required, len > 0). When
 *                                        ref images are supplied they must appear in token order as
 *                                        runs of FDIT_QWEN3VL_TE_IMAGE_TOKEN_ID whose length equals
 *                                        merged_grid_h*merged_grid_w (same contract as W4).
 *   uncond_token_ids_opt / uncond_len    required when cfg->cfg_scale > 1.001f (CFG guidance).
 *   ref_images_opt / num_refs            0..4 edit reference images (each dims % 16 == 0).
 *   out_img_hwc_dev                      CUDA DEVICE buffer [height, width, out_channels] F32 [0,1].
 *   stream                               caller CUDA stream (may be NULL = default stream). The call
 *                                        synchronizes it before returning so the output is complete.
 *
 * Returns FDIT_QWEN21_PIPE_OK on success or a negative FDIT_QWEN21_PIPE_* code (engine-native codes
 * are propagated verbatim; they share the same numeric meaning). */
FDIT_API int32_t fdit_qwen21_pipeline_run_f32(
    const FditQwen21PipelinePaths* paths,
    const FditQwen21PipelineConfig* cfg,
    const int32_t* cond_token_ids, int32_t cond_len,
    const int32_t* uncond_token_ids_opt, int32_t uncond_len,
    const FditQwen21PipelineRefImage* ref_images_opt, int32_t num_refs,
    float* out_img_hwc_dev,
    cudaStream_t stream);

/* ---- FD-Q21-W5c — live 129-ch FunControlNet inpaint/control conditioning input ----
 * Image tensors are [H, W, ...] at OUTPUT pixel resolution (H == cfg->height, W == cfg->width):
 *   inpaint_src_rgb_opt [H, W, 3] F32 [0,1] source image the mask keeps (optional)
 *   inpaint_mask_hw_opt [H, W]    F32 >= 0.5 => regenerate (mid-gray fill) region (optional)
 *   control_rgb_opt     [H, W, 3] F32 [0,1] Canny/Depth/Pose control image (optional)
 * At least one of (inpaint_src + inpaint_mask) or control_rgb must be supplied; inpaint src and
 * mask must BOTH be present if either is. is_device == 0 -> host pointers (the pipeline stages them
 * HtoD itself with sizeof-multiplied byte counts; host std::vector::data() is never handed to a
 * kernel); is_device != 0 -> pre-existing cudaMalloc'd device buffers. start/end_percent gate the
 * injection sigma window [1-end_percent, 1-start_percent]; reserved[] must be zero. */
typedef struct FditQwen21PipelineControlInput {
    const float* inpaint_src_rgb_opt;  /* [H, W, 3] F32 [0,1] (host or device per is_device); optional */
    const float* inpaint_mask_hw_opt;  /* [H, W] F32 >= 0.5 => regenerate (host or device); optional   */
    const float* control_rgb_opt;      /* [H, W, 3] F32 [0,1] Canny/Depth/Pose img (host or device); optional */
    int32_t is_device;                 /* 0 = host ptrs, 1 = CUDA device ptrs                          */
    float start_percent;               /* [0.0, 1.0] default 0.0f                                      */
    float end_percent;                 /* [0.0, 1.0] default 0.85f                                     */
    int32_t reserved[2];               /* must be 0                                                    */
} FditQwen21PipelineControlInput;

/* Run the full end-to-end pipeline WITH optional live FunControlNet residual injection.
 * Identical argument validation / choreography to fdit_qwen21_pipeline_run_f32 (which forwards
 * here with ctrl_opt == NULL). When paths->fun_ctrl_path_opt != NULL && ctrl_opt != NULL:
 *   Stage 2 (VAE resident): prepare/pack the EXACT 129-ch conditioning tensor
 *     [control_64 | keep_1 | inpaint_64] via fdit_qwen21_fun_ctrl_prepare_inpaint_image_f32 +
 *     fdit_qwen21_vae_encode_f32 + fdit_qwen21_fun_ctrl_pack_129_f32, then release every temp.
 *   Stage 3 (DiT resident): load FditQwen21FunCtrl (stream_blocks_low_vram=1, strength=
 *     cfg->ctrl_strength, sigma window from start/end_percent), scatter the packed conditioning
 *     into token rows [total_len, 129] (zeros on the prefix rows) and inject per EVEN base block
 *     through fdit_qwen21_dit_forward_step_with_hook_f32's hook (CFG uncond branch stays hook-free).
 *     Stream-synced + released BEFORE stage 4 VAE decode => peak VRAM < 12 GiB, 0 B leak.
 * ctrl_opt validation errors return FDIT_QWEN21_PIPE_ERR_ARG before any file I/O / CUDA call. */
FDIT_API int32_t fdit_qwen21_pipeline_run_with_ctrl_f32(
    const FditQwen21PipelinePaths* paths,
    const FditQwen21PipelineConfig* cfg,
    const int32_t* cond_token_ids, int32_t cond_len,
    const int32_t* uncond_token_ids_opt, int32_t uncond_len,
    const FditQwen21PipelineRefImage* ref_images_opt, int32_t num_refs,
    const FditQwen21PipelineControlInput* ctrl_opt,
    float* out_img_hwc_dev,
    cudaStream_t stream);

/* ---- FD-Q21-W7 — Zero-Reload 4-Stage Batch Choreography ----
 * One job inside a zero-reload multi-image batch. Every field is validated upfront by
 * fdit_qwen21_pipeline_run_batch_f32 BEFORE any model load / CUDA work (pure host checks;
 * failures return FDIT_QWEN21_PIPE_ERR_ARG with 0 B VRAM allocated). Natural layout on 64-bit:
 * 8 pointer fields (8 B each) + 5 x int32 scalars packed into the pointer alignment padding =>
 * sizeof == 80, alignof == 8 (first member is a pointer). */
typedef struct FditQwen21BatchItem {
    const FditQwen21PipelineConfig* cfg;               /* required: per-item width/height/steps/seed/cfg/etc. */
    const int32_t* cond_token_ids;                     /* required: host int32 Qwen3-VL token IDs */
    int32_t cond_len;                                  /* > 0 */
    const int32_t* uncond_token_ids_opt;               /* required iff cfg->cfg_scale > 1.001f */
    int32_t uncond_len;                                /* >= 0 */
    const FditQwen21PipelineRefImage* ref_images_opt;  /* 0..4 edit reference images */
    int32_t num_refs;                                  /* [0..4] */
    const FditQwen21PipelineControlInput* ctrl_opt;    /* optional FunControlNet inpaint/control input */
    float* out_img_hwc_ptr;                            /* required: [height, width, out_channels] F32 [0,1] */
    int32_t out_is_device;                             /* 0 = host float* buffer, 1 = CUDA device float* buffer */
    int32_t reserved0;                                 /* must be 0 */
} FditQwen21BatchItem;

/* Run num_items (1..64) jobs sharing `paths` with ZERO redundant engine reloads:
 *   Stage 1: load W4 Qwen3-VL TE ONCE -> encode all items' cond (+uncond) to host staging -> free TE.
 *   Stage 2: if any item has refs or ctrl, load W1 VAE ONCE -> encode all items' refs + ctrl_129 to
 *            host -> free VAE (skipped completely for pure T2I batches).
 *   Stage 3: fold optional W5a LoRA ONCE per distinct lora_strength (all-equal strengths => ONE temp
 *            checkpoint), load W2 7B DiT ONCE per group (+ optional W3b FunCtrl ONCE per ctrl item),
 *            denoise all items (clearing prefix cache between items for 100% independence!) -> stage
 *            latents to host -> free DiT & FunCtrl.
 *   Stage 4: load W1 Texture-Fix VAE ONCE -> decode all items -> write to out_img_hwc_ptr (D2H if
 *            !out_is_device) -> free VAE.
 * Guarantees: each item's output is bit-identical to standalone run_with_ctrl_f32 (same
 * seed/cfg/refs), peak VRAM <= 8.5 GiB on a 16GB GPU, strictly 0 B VRAM leak on success & error
 * paths (RAII guard releases every engine handle / device buffer / temp checkpoint on EVERY path).
 * All argument validation happens before ANY load: NULL paths/items, num_items outside [1..64],
 * NULL cfg/cond_token_ids/out_img_hwc_ptr, reserved0 != 0, out_is_device not in {0,1}, invalid
 * cfg/refs/ctrl_opt all return FDIT_QWEN21_PIPE_ERR_ARG with 0 B VRAM allocated. */
FDIT_API int32_t fdit_qwen21_pipeline_run_batch_f32(
    const FditQwen21PipelinePaths* paths,
    const FditQwen21BatchItem* items,
    int32_t num_items,
    cudaStream_t stream);

#ifdef __cplusplus
} /* extern "C" */

/* ---- ABI layout guards (C++17) ---- */
static_assert(sizeof(FditQwen21PipelineConfig) == 64, "FditQwen21PipelineConfig must be 64 bytes");
static_assert(offsetof(FditQwen21PipelineConfig, seed) == 32, "seed must start at offset 32 (8-byte aligned)");
static_assert(alignof(FditQwen21PipelineConfig) == 8, "FditQwen21PipelineConfig must have uint64_t 8-byte alignment");
static_assert(sizeof(FditQwen21PipelineControlInput) == 48, "FditQwen21PipelineControlInput must be 48 bytes");
static_assert(offsetof(FditQwen21PipelineControlInput, reserved) == 36, "reserved must start at offset 36");
/* FD-Q21-W7 batch item: 8 pointers + 5 int32 scalars folded into pointer padding => 80 B / align 8. */
static_assert(sizeof(FditQwen21BatchItem) == 80, "FditQwen21BatchItem must be 80 bytes");
static_assert(alignof(FditQwen21BatchItem) == 8, "FditQwen21BatchItem must have 8-byte natural alignment");
static_assert(offsetof(FditQwen21BatchItem, cond_len) == 16, "cond_len must start at offset 16");
static_assert(offsetof(FditQwen21BatchItem, uncond_token_ids_opt) == 24, "uncond_token_ids_opt must start at offset 24");
static_assert(offsetof(FditQwen21BatchItem, ref_images_opt) == 40, "ref_images_opt must start at offset 40");
static_assert(offsetof(FditQwen21BatchItem, ctrl_opt) == 56, "ctrl_opt must start at offset 56");
static_assert(offsetof(FditQwen21BatchItem, out_img_hwc_ptr) == 64, "out_img_hwc_ptr must start at offset 64");
static_assert(offsetof(FditQwen21BatchItem, reserved0) == 76, "reserved0 must start at offset 76");
#else /* !__cplusplus — strict C11 checks */
_Static_assert(sizeof(FditQwen21PipelineConfig) == 64, "FditQwen21PipelineConfig must be 64 bytes");
_Static_assert(offsetof(FditQwen21PipelineConfig, seed) == 32, "seed must start at offset 32 (8-byte aligned)");
_Static_assert(sizeof(FditQwen21PipelineControlInput) == 48, "FditQwen21PipelineControlInput must be 48 bytes");
#if !defined(_MSC_VER)
_Static_assert(_Alignof(FditQwen21PipelineConfig) == 8, "FditQwen21PipelineConfig must have uint64_t 8-byte alignment");
#endif
/* FD-Q21-W7 batch item layout guards (C11). */
_Static_assert(sizeof(FditQwen21BatchItem) == 80, "FditQwen21BatchItem must be 80 bytes");
_Static_assert(offsetof(FditQwen21BatchItem, cond_len) == 16, "cond_len must start at offset 16");
_Static_assert(offsetof(FditQwen21BatchItem, uncond_token_ids_opt) == 24, "uncond_token_ids_opt must start at offset 24");
#if !defined(_MSC_VER)
_Static_assert(_Alignof(FditQwen21BatchItem) == 8, "FditQwen21BatchItem must have 8-byte natural alignment");
#endif
#endif /* __cplusplus */

#endif /* FDIT_QWEN21_PIPELINE_H */
