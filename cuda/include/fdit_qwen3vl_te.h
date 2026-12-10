#ifndef FDIT_QWEN3VL_TE_H
#define FDIT_QWEN3VL_TE_H

/*
 * Ferrite-DiT FD-Q21-W4 — Pure-CUDA Qwen3-VL-8B Vision-Language Multi-Ref Text Encoder.
 *
 * Zero Python / PyTorch / ComfyUI runtime. Weights are read straight from a
 * qwen3vl_8b_int8_convrot.safetensors checkpoint via zero-copy CPU mmap and
 * streamed to the GPU layer-by-layer (< 450 MiB peak VRAM at the default
 * stream_llm_layers=1). The 27-layer BF16 ViT (~1.1 GiB) runs once per encode
 * that carries reference images and is released again when
 * offload_vit_after_encode=1 (default).
 *
 * Architecture (tensor-exact against the checkpoint header):
 *   Part A - Qwen3VLVisionModel: patch_size=16, temporal_patch_size=2,
 *            spatial_merge_size=2, hidden=1152, intermediate=4304, heads=16
 *            (head_dim=72), depth=27, pos_embed [2304=48x48, 1152],
 *            deepstack_visual_indexes=[8, 16, 24]. Merger norm order is sacred:
 *            deepstack_merger_list uses POST-shuffle LayerNorm(4608) while the
 *            main merger uses PRE-shuffle LayerNorm(1152) BEFORE reshape [-1,4608].
 *   Part B - 36-layer INT8-ConvRot LLM trunk: vocab=151936 (CPU-mmap embedding),
 *            hidden=4096, mlp=12288, 32 Q / 8 KV heads x 128, rms_norm_eps=1e-6,
 *            rope_theta=5e6, interleaved 3-axis M-RoPE over 64 pairs
 *            (T default, H overwrites pair idx 1,4,...,58; W overwrites idx 2,5,...,59),
 *            DeepStack residual injection after LLM layers {0,1,2}. Output is taken
 *            from layer 35 BEFORE model.norm (layer_norm_hidden_state=False, lm_head skipped).
 *
 * Status codes returned by every entry point (int32_t):
 *    0                success
 *   -1 invalid argument (NULL pointer / bad dimension / bad config field)
 *   -2 safetensors file could not be opened / mapped
 *   -3 safetensors header parse failure
 *   -4 checkpoint architecture mismatch (missing or wrongly-shaped tensor)
 *   -5 host out-of-memory / pinned allocation failure
 *   -6 CUDA error (allocation / copy / kernel launch)
 *   -7 context creation failure
 *   -8 unsupported configuration (e.g. num_refs > FDIT_QWEN3VL_TE_MAX_IMAGE_SLOTS)
 *   -9 token-sequence structure error (image-span / grid mismatch, missing second im_start)
 */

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
#else
  /* FDIT_API supplied by the includer (matches ferrite_dit_api.h conventions). */
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Checkpoint / API constants (shared with the test suite) ---- */
#define FDIT_QWEN3VL_TE_HIDDEN_DIM          4096   /* LLM hidden size == merger output dim */
#define FDIT_QWEN3VL_TE_MAX_IMAGE_SLOTS     16     /* image_slots[] capacity */
#define FDIT_QWEN3VL_TE_IM_START_TOKEN_ID   151644 /* <|im_start|>: output strip anchor */
#define FDIT_QWEN3VL_TE_IMAGE_TOKEN_ID      151655 /* <|image_pad|>: Qwen3-VL vision span marker */
#define FDIT_QWEN3VL_TE_VIT_DEPTH           27     /* ViT blocks */
#define FDIT_QWEN3VL_TE_LLM_NUM_LAYERS      36     /* LLM trunk layers (output = layer 35 pre-norm) */

/* Interleaved M-RoPE pair budget: rope_dims=[24,20,20] over 64 head-dim pairs.
 * Pair p of a 128-dim head takes axis (p < 60 ? p % 3 : T); i.e. T keeps idx 0,3,...,57 plus the
 * tail 60..63 (24 pairs), H overwrites idx 1,4,...,58 (20 pairs), W overwrites idx 2,5,...,59. */
#define FDIT_QWEN3VL_TE_MROPE_PAIRS_TOTAL   64
#define FDIT_QWEN3VL_TE_MROPE_PAIRS_T       24
#define FDIT_QWEN3VL_TE_MROPE_PAIRS_H       20
#define FDIT_QWEN3VL_TE_MROPE_PAIRS_W       20

typedef struct FditQwen3VlTe FditQwen3VlTe; /* opaque handle */

/* Runtime configuration. Zero-initialize via fdit_qwen3vl_te_default_config(). */
typedef struct FditQwen3VlTeConfig {
    int stream_llm_layers;        /* double-buffer depth for the INT8 layer streamer (clamped [1,4]; default 1 -> < 450 MiB VRAM) */
    int offload_vit_after_encode; /* default 1: release the ~1.1 GiB BF16 ViT right after each encode */
    int keep_vision_tokens;       /* default 0: drop image-token spans from the output and record image_slots[] */
    int reserved[5];              /* must remain zero for ABI stability */
} FditQwen3VlTeConfig;

/* One reference image. rgb_hwc_host_or_dev is HxWx3 float RGB in [0,1]; when is_device != 0 the
 * pointer must be a device buffer of at least width*height*3 floats (the encoder stages it through
 * its own pinned ring - host vectors are NEVER handed to a kernel directly). */
typedef struct FditQwen3VlRefImage {
    const float* rgb_hwc_host_or_dev;
    int width;
    int height;
    int is_device;
} FditQwen3VlRefImage;

/* Encode result metadata. hidden_dim is always FDIT_QWEN3VL_TE_HIDDEN_DIM (4096). When images were
 * dropped (keep_vision_tokens == 0), image_slots[i] records the surviving-output index at which the
 * i-th dropped image span was removed (== out_seq_len when the span ends at the sequence tail). */
typedef struct FditQwen3VlEncodeOutput {
    int out_seq_len;
    int hidden_dim;
    int num_image_slots;
    int image_slots[FDIT_QWEN3VL_TE_MAX_IMAGE_SLOTS];
} FditQwen3VlEncodeOutput;

/* Fill cfg with defaults: stream_llm_layers=1, offload_vit_after_encode=1, keep_vision_tokens=0, reserved zeroed. */
FDIT_API void fdit_qwen3vl_te_default_config(FditQwen3VlTeConfig* cfg);

/* Memory-map + validate qwen3vl_8b_int8_convrot.safetensors and build the encoder context.
 * No GPU memory is committed until the first encode. Returns 0 on success; on failure *out_ctx is NULL. */
FDIT_API int32_t fdit_qwen3vl_te_load(
    const char* safetensors_path,
    const FditQwen3VlTeConfig* cfg,
    FditQwen3VlTe** out_ctx);

/* Release every host + device resource owned by ctx (safe with NULL; idempotent). Frees to 0 B VRAM. */
FDIT_API void fdit_qwen3vl_te_free(FditQwen3VlTe* ctx);

/* Encode token_ids (+ optional reference images, which must appear in token order as runs of
 * FDIT_QWEN3VL_TE_IMAGE_TOKEN_ID whose length equals merged_grid_h*merged_grid_w) into hidden states.
 * out_hidden_f32_dev MUST point to caller-owned DEVICE memory of at least max_out_tokens*4096 floats.
 * The run extracts layer-35 output BEFORE model.norm, strips everything before the second <|im_start|>,
 * and (keep_vision_tokens==0) drops image spans while recording image_slots[]. stream may be NULL (default stream). */
FDIT_API int32_t fdit_qwen3vl_te_encode_tokens_f32(
    FditQwen3VlTe* ctx,
    const int32_t* token_ids,
    int num_tokens,
    const FditQwen3VlRefImage* ref_images,
    int num_refs,
    float* out_hidden_f32_dev,
    int max_out_tokens,
    FditQwen3VlEncodeOutput* out_meta,
    cudaStream_t stream);

/* Multi-layer text-only hidden-state extraction (e.g. Ideogram 4.6 Dev 13-layer tap:
 * layers {0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35} -> [num_tokens, 53248]).
 * Runs the existing streaming 36-layer INT8-ConvRot LLM trunk in text-only mode (NO ViT load,
 * NO <|im_start|> stripping; M-RoPE positions are (p, p, p) for p = 0..num_tokens-1).
 * Captures each layer's post-block hidden state (BEFORE model.norm) whenever layer_idx == tap_layers[t].
 * layout_mode == 0: [num_tokens, 4096, num_taps] (feature-major, tap-fastest — exact Ideogram 4.6 permute(1,2,3,0)!)
 * layout_mode == 1: [num_tokens, num_taps, 4096] (tap-outer, feature-fastest).
 * out_hidden_f32_dev must hold at least num_tokens * 4096 * num_taps floats on device.
 * Fail-closed: returns -1 on NULL ctx/token_ids/tap_layers/out_hidden_f32_dev, num_tokens <= 0,
 * num_tokens > max_out_tokens, num_taps < 1 or num_taps > 36, layout_mode not in {0, 1},
 * or any tap_layers[i] outside [0, 35]. */
FDIT_API int32_t fdit_qwen3vl_te_encode_multilayer_f32(
    FditQwen3VlTe* ctx,
    const int32_t* token_ids,
    int num_tokens,
    const int32_t* tap_layers,
    int num_taps,
    int layout_mode,
    float* out_hidden_f32_dev,
    int max_out_tokens,
    cudaStream_t stream);

/* Build interleaved M-RoPE position ids for a token sequence. out_pos_3xS_host must hold 3*num_tokens
 * ints laid out axis-major: pos[axis*num_tokens + s]. Text tokens get (p,p,p) with p = running
 * counter + accumulated offset off; an image span [start,end) with merged grid (gh,gw)
 * (end-start == gh*gw required) gets T = start+off, H = start+off+row, W = start+off+col over
 * row-major (row,col), and afterwards off += max(gh,gw) - (end-start). The grids are ALREADY the
 * post-spatial_merge dims, so they are never halved a second time.
 * grid_h_per_img/grid_w_per_img hold one entry per image run.
 * Returns 0 on success, negative status otherwise. */
FDIT_API int32_t fdit_qwen3vl_te_build_mrope_positions(
    const int32_t* token_ids,
    int num_tokens,
    const int* grid_h_per_img,
    const int* grid_w_per_img,
    int num_imgs,
    int32_t* out_pos_3xS_host);

#if !defined(_MSC_VER)
/* ABI guards: exact POD layouts consumed by the C API.
 * nvcc may compile this header as C++ (static_assert) or pure C (_Static_assert); MSVC skips both
 * branches (its classic /W4 static_assert lives in <cassert>). */
#ifdef __cplusplus
static_assert(sizeof(FditQwen3VlTeConfig) == 8 * sizeof(int), "FditQwen3VlTeConfig layout drift");
static_assert(sizeof(FditQwen3VlEncodeOutput) == 19 * sizeof(int), "FditQwen3VlEncodeOutput layout drift");
static_assert(sizeof(FditQwen3VlRefImage) >= sizeof(const float*) + 3 * sizeof(int), "FditQwen3VlRefImage layout drift");
#else
_Static_assert(sizeof(FditQwen3VlTeConfig) == 8 * sizeof(int), "FditQwen3VlTeConfig layout drift");
_Static_assert(sizeof(FditQwen3VlEncodeOutput) == 19 * sizeof(int), "FditQwen3VlEncodeOutput layout drift");
_Static_assert(sizeof(FditQwen3VlRefImage) >= sizeof(const float*) + 3 * sizeof(int), "FditQwen3VlRefImage layout drift");
#endif
#endif

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* FDIT_QWEN3VL_TE_H */
