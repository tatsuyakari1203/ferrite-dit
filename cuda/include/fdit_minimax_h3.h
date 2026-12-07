/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Ferrite-DiT Phase L-4a — Native Zero-PyTorch MiniMax H3 Image T2I Engine C ABI.
 *
 * Components:
 *   - 24-layer 2D ViT VAE Decoder (FP16, 1024d, 16x64 heads, SwiGLU+bias,
 *     4 register tokens + 1 zero suffix token, head-interleaved QKV,
 *     non-affine QK-RMSNorm, 2D partial split-half RoPE rot_dim=32 theta=100
 *     scale=2*pi, 256px/64px semantic linear-blend tiling, resident & stream).
 *   - 2-layer BF16 Token Refiner (5120 -> 5376, unloadable after one-shot prompt
 *     encode to reclaim 1.44 GiB VRAM so all 50 DiT blocks fit in 16 GB VRAM).
 *   - 50-layer packed single-stream asym_w4a8_int8 DiT (5376d, 56x128 heads,
 *     14336 SwiGLU FFN, FWHT-256 ConvRot activations, group_size=16 4-bit
 *     Lloyd-Max codebook weights, curve-basis AdaLN without SiLU, 3D partial
 *     split-half RoPE rot_dim=96/128, 6-head distilled PDD delta blending,
 *     resident / hybrid / 2-slot double-buffered pinned streaming).
 *
 * Strictly C11-clean (gcc -std=c11 -Wall -Wextra -Werror -Wpedantic),
 * Windows (MSVC / clang-cl) and Linux (GCC / Clang) portable.
 * Targets sm_80, sm_86, sm_89, and sm_120.
 */

#ifndef FDIT_MINIMAX_H3_H
#define FDIT_MINIMAX_H3_H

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
#define FDIT_H3_OK                0
#define FDIT_H3_ERR_ARG          -1
#define FDIT_H3_ERR_IO           -2
#define FDIT_H3_ERR_FORMAT       -3
#define FDIT_H3_ERR_CUDA         -4
#define FDIT_H3_ERR_OOM          -5
#define FDIT_H3_ERR_INTERNAL     -6

/* ---- Weight residency modes ---- */
#define FDIT_H3_MODE_AUTO         0  /* Resident if free VRAM permits, else hybrid/stream */
#define FDIT_H3_MODE_RESIDENT     1  /* Keep all transformer blocks in GPU VRAM */
#define FDIT_H3_MODE_STREAM       2  /* Double-buffered PCIe pinned streaming (2 slots) */
#define FDIT_H3_MODE_HYBRID       3  /* First `hybrid_resident_blocks` in VRAM, rest streamed */

/* ---- DiT attention backend modes ---- */
#define FDIT_H3_ATTN_SAGE_INT8    0  /* Native INT8 SageAttention-2 (matches ck int8 default) */
#define FDIT_H3_ATTN_FA2          1  /* Pure BF16 FlashAttention-2 */

/* ---- Architecture constants ---- */
#define FDIT_H3_LATENT_CH         24
#define FDIT_H3_VAE_RATIO         16
#define FDIT_H3_HIDDEN_DIM        5376
#define FDIT_H3_TEXT_DIM          5120
#define FDIT_H3_DEFAULT_PDD_STEPS 6
#define FDIT_H3_MAX_PDD_STEPS     16
#define FDIT_H3_VIS_COND_T        0.999f

/* ---- Modality tags for text token_tags (matches MiniMax H3 SEG_TAG) ---- */
#define FDIT_H3_TAG_VISUAL        0  /* Vision pad / <|vision_start|> / <|vision_end|> */
#define FDIT_H3_TAG_TEXT          1  /* Standard text token */

/* ============================================================================
 * 1. 24-Layer 2D ViT VAE Decoder (fdit_minimax_vae.cu)
 * ============================================================================ */

typedef struct FditMinimaxH3Vae FditMinimaxH3Vae;

typedef struct FditMinimaxH3VaeConfig {
    int32_t residency_mode;          /* FDIT_H3_MODE_* (default AUTO=0) */
    int32_t hybrid_resident_blocks;  /* Used only for MODE_HYBRID (clamped [0, num_layers]) */
    int32_t tile_px;                 /* <=0 defaults to 256 (semantic RoPE tile size) */
    int32_t tile_overlap_min_px;     /* <0 defaults to 64 (min overlap, multiple of 16) */
    int32_t tile_batch;              /* <=0 defaults to 4 (fixed across modes -> bit-exact) */
} FditMinimaxH3VaeConfig;

typedef struct FditMinimaxH3VaeStats {
    double load_ms;
    double last_decode_ms;
    size_t weights_vram_bytes;
    size_t streamer_vram_bytes;
    size_t pinned_host_bytes;
    size_t peak_scratch_vram_bytes;
    int32_t num_layers;
    int32_t dim;
    int32_t num_heads;
    int32_t head_dim;
    int32_t resident_blocks;
    int32_t streamed_blocks;
    int32_t last_tiles_x;
    int32_t last_tiles_y;
} FditMinimaxH3VaeStats;

/* Optional row-strip callback for O(1) host-RAM streaming decode at 4K/8K+.
 * row_f32_hwc holds [num_rows, width, 3] finalized FP32 pixels in [0, 1]. */
typedef int32_t (*FditMinimaxH3RowCallback)(
    int32_t y_start,
    int32_t num_rows,
    int32_t width,
    const float* row_f32_hwc,
    void* user_ctx);

FDIT_API void fdit_minimax_h3_vae_default_config(FditMinimaxH3VaeConfig* cfg);

FDIT_API int32_t fdit_minimax_h3_vae_create(
    const char* safetensors_path,
    const FditMinimaxH3VaeConfig* cfg,
    FditMinimaxH3Vae** out_vae);

/* Decode host NCHW FP32 latent [24, lat_h, lat_w] into finalized pixels in [0, 1]
 * (raw * IMAGENET_STD + IMAGENET_MEAN, clamped to [0, 1]).
 * When skip_latent_denorm == 0, applies z = z * LATENTS_STD + LATENTS_MEAN first.
 * Either or both of out_nchw_f32_host [3, lat_h*16, lat_w*16] and
 * out_rgb8_hwc_host [lat_h*16, lat_w*16, 3] may be provided (at least one non-NULL). */
FDIT_API int32_t fdit_minimax_h3_vae_decode_f32(
    FditMinimaxH3Vae* vae,
    const float* lat_nchw_f32_host,
    int32_t lat_h,
    int32_t lat_w,
    int32_t skip_latent_denorm,
    float* out_nchw_f32_host,
    uint8_t* out_rgb8_hwc_host,
    cudaStream_t stream);

/* Row-strip callback variant (finalized [0, 1] HWC FP32 rows, O(1) VRAM & strip RAM). */
FDIT_API int32_t fdit_minimax_h3_vae_decode_stream(
    FditMinimaxH3Vae* vae,
    const float* lat_nchw_f32_host,
    int32_t lat_h,
    int32_t lat_w,
    int32_t skip_latent_denorm,
    FditMinimaxH3RowCallback row_cb,
    void* user_ctx,
    cudaStream_t stream);

FDIT_API int32_t fdit_minimax_h3_vae_get_stats(
    const FditMinimaxH3Vae* vae,
    FditMinimaxH3VaeStats* out_stats);

FDIT_API void fdit_minimax_h3_vae_destroy(FditMinimaxH3Vae* vae);

/* ============================================================================
 * 2. One-Shot 2-Layer BF16 Token Refiner & 50-Layer W4A8 DiT (fdit_minimax_h3.cu)
 * ============================================================================ */

typedef struct FditMinimaxH3Dit FditMinimaxH3Dit;

/* Optional reference image latent for packed [text | ref_0 | ... | target] layout. */
typedef struct FditMinimaxH3RefImage {
    const float* lat_nchw_f32_host;  /* [24, lat_h, lat_w] normalized latent */
    int32_t lat_h;                   /* Must be > 0 (padded even internally) */
    int32_t lat_w;                   /* Must be > 0 (padded even internally) */
    float cond_noise_aug;            /* <=0 defaults to 0.999f; >=1.0 disables noise aug */
    uint64_t seed;                   /* Noise augmentation seed (restarted per ref) */
} FditMinimaxH3RefImage;

typedef struct FditMinimaxH3RefinerStats {
    double load_ms;
    double forward_ms;
    size_t peak_vram_bytes;
    int32_t num_layers;
    int32_t streamed;
} FditMinimaxH3RefinerStats;

/* Standalone one-shot prompt refiner: loads condition_proj + 2L BF16 token_refiner,
 * runs [txt_len, 5120] -> [txt_len, 5376], and immediately frees all GPU memory
 * (reclaiming 1.44 GiB before loading the 50-layer DiT).
 * residency_mode: STREAM uses 1-block-at-a-time streaming (~0.80 GiB peak VRAM);
 * RESIDENT/AUTO loads both blocks if free VRAM permits (~1.55 GiB peak VRAM). */
FDIT_API int32_t fdit_minimax_h3_refine_text_f32(
    const char* dit_safetensors_path,
    int32_t residency_mode,
    const float* raw_txt_f32_host,
    int32_t txt_len,
    float* out_refined_f32_host,
    FditMinimaxH3RefinerStats* out_stats,
    cudaStream_t stream);

typedef struct FditMinimaxH3DitConfig {
    int32_t residency_mode;          /* FDIT_H3_MODE_* (default AUTO=0) */
    int32_t hybrid_resident_blocks;  /* Used only for MODE_HYBRID */
    int32_t attn_mode;               /* FDIT_H3_ATTN_SAGE_INT8 (0) or FA2 (1) */
    int32_t load_refiner;            /* 1 = also load 2L refiner (unloadable); 0 = DiT only */
    int32_t refiner_stream;          /* 1 = keep refiner weights on host (stream per block) */
    int32_t mlp_chunk_tokens;        /* <=0 defaults to 2048 (O(1) MLP scratch for >=2K) */
} FditMinimaxH3DitConfig;

typedef struct FditMinimaxH3DitStats {
    double load_ms;
    double last_forward_ms;
    size_t weights_vram_bytes;
    size_t refiner_vram_bytes;
    size_t streamer_vram_bytes;
    size_t pinned_host_bytes;
    size_t scratch_vram_bytes;
    int32_t hidden_size;
    int32_t num_layers;
    int32_t num_heads;
    int32_t head_dim;
    int32_t ffn_hidden;
    int32_t pdd_steps;
    int32_t resident_blocks;
    int32_t streamed_blocks;
    int32_t refiner_loaded;
    float pdd_sigmas[FDIT_H3_MAX_PDD_STEPS + 1];
} FditMinimaxH3DitStats;

typedef struct FditMinimaxH3SampleParams {
    int32_t num_steps;               /* <=0 defaults to checkpoint pdd_steps (6); 1..16 */
    float cfg_scale;                 /* <=0 defaults to 1.0f (>1.0 requires neg text embeds) */
    uint64_t seed;                   /* Used when init_noise_nchw_f32_host == NULL */
    const float* custom_sigmas;      /* Optional [num_steps + 1] decreasing schedule; NULL=auto */
} FditMinimaxH3SampleParams;

typedef struct FditMinimaxH3SampleStats {
    double total_ms;
    double step_ms[FDIT_H3_MAX_PDD_STEPS];
    size_t peak_vram_bytes;
    int32_t steps_run;
    float sigmas_used[FDIT_H3_MAX_PDD_STEPS + 1];
} FditMinimaxH3SampleStats;

typedef struct FditMinimaxH3E2EStats {
    double refiner_load_ms;
    double refiner_ms;
    double dit_load_ms;
    double dit_sample_ms;
    double vae_load_ms;
    double vae_decode_ms;
    double total_ms;
    size_t peak_vram_refiner_bytes;
    size_t peak_vram_dit_bytes;
    size_t peak_vram_vae_bytes;
    size_t peak_vram_overall_bytes;
    int32_t out_width;
    int32_t out_height;
    int32_t resident_blocks;
    int32_t streamed_blocks;
    int32_t steps_run;
} FditMinimaxH3E2EStats;

FDIT_API void fdit_minimax_h3_dit_default_config(FditMinimaxH3DitConfig* cfg);

FDIT_API void fdit_minimax_h3_sample_default_params(FditMinimaxH3SampleParams* params);

FDIT_API int32_t fdit_minimax_h3_dit_create(
    const char* safetensors_path,
    const FditMinimaxH3DitConfig* cfg,
    FditMinimaxH3Dit** out_dit);

/* Run the loaded 2L token_refiner ([txt_len, 5120] -> [txt_len, 5376]). */
FDIT_API int32_t fdit_minimax_h3_dit_refine_text_f32(
    FditMinimaxH3Dit* dit,
    const float* raw_txt_f32_host,
    int32_t txt_len,
    float* out_refined_f32_host,
    cudaStream_t stream);

/* Immediately release token_refiner + condition_proj GPU/host buffers (reclaims 1.44 GiB). */
FDIT_API void fdit_minimax_h3_dit_unload_refiner(FditMinimaxH3Dit* dit);

FDIT_API void fdit_minimax_h3_dit_set_attn_mode(FditMinimaxH3Dit* dit, int32_t attn_mode);

/* Fill out_sigmas[0..num_steps] (num_steps+1 floats, decreasing 1.0 -> 0.0) matching
 * MiniMaxH3ImageModelSampling linear grid interpolation. */
FDIT_API int32_t fdit_minimax_h3_dit_get_pdd_sigmas(
    const FditMinimaxH3Dit* dit,
    int32_t num_steps,
    float* out_sigmas);

/* Single DiT forward pass (B=1, T=1):
 *   x_nchw_f32_host     : [24, lat_h, lat_w] noisy latent (odd dims zero-padded internally)
 *   sigma, sigma_next   : current & next sigma in [0, 1] (selects PDD head interval)
 *   txt_f32_host        : [txt_len, txt_dim] where txt_dim is 5376 (pre-refined) or 5120
 *                         (runs loaded refiner on the fly; fails if refiner was unloaded)
 *   optional_txt_tags   : NULL (all text=1) or [txt_len] uint8 tags (0=visual, 1=text)
 *   optional_refs       : NULL or [num_refs] reference images packed before target image
 *   out_vel_nchw_f32_host: [24, lat_h, lat_w] NEGATED predicted velocity (-out) matching
 *                         CONST flow: x_next = x + (sigma_next - sigma) * vel. */
FDIT_API int32_t fdit_minimax_h3_dit_forward_f32(
    FditMinimaxH3Dit* dit,
    const float* x_nchw_f32_host,
    int32_t lat_h,
    int32_t lat_w,
    float sigma,
    float sigma_next,
    const float* txt_f32_host,
    int32_t txt_len,
    int32_t txt_dim,
    const uint8_t* optional_txt_tags,
    const FditMinimaxH3RefImage* optional_refs,
    int32_t num_refs,
    float* out_vel_nchw_f32_host,
    cudaStream_t stream);

/* Run full distilled PDD Euler sampling (1..6 steps, default 6, CFG=1.0 default).
 * If init_noise_nchw_f32_host == NULL, samples deterministic N(0,I) from params->seed. */
FDIT_API int32_t fdit_minimax_h3_dit_sample_pdd_f32(
    FditMinimaxH3Dit* dit,
    const float* init_noise_nchw_f32_host,
    int32_t lat_h,
    int32_t lat_w,
    const float* pos_txt_f32_host,
    int32_t pos_txt_len,
    int32_t txt_dim,
    const uint8_t* optional_pos_tags,
    const float* optional_neg_txt_f32_host,
    int32_t neg_txt_len,
    const uint8_t* optional_neg_tags,
    const FditMinimaxH3RefImage* optional_refs,
    int32_t num_refs,
    const FditMinimaxH3SampleParams* params,
    float* out_lat_nchw_f32_host,
    FditMinimaxH3SampleStats* out_stats,
    cudaStream_t stream);

FDIT_API int32_t fdit_minimax_h3_dit_get_stats(
    const FditMinimaxH3Dit* dit,
    FditMinimaxH3DitStats* out_stats);

FDIT_API void fdit_minimax_h3_dit_destroy(FditMinimaxH3Dit* dit);

/* Sequential zero-co-residency end-to-end generation from Qwen3-VL layer-50 (5120d) or
 * pre-refined (5376d) text embeddings:
 *   token_refiner -> free (reclaims 1.44 GiB!) -> 50L W4A8 DiT PDD sample -> free ->
 *   24L 2D ViT VAE tiled decode -> free -> 0 B persistent VRAM.
 * width and height must be positive multiples of 16.
 * out_rgb8_hwc_host must hold width * height * 3 bytes. */
FDIT_API int32_t fdit_minimax_h3_generate_rgb8(
    const char* dit_safetensors_path,
    const char* vae_safetensors_path,
    const float* txt_f32_host,
    int32_t txt_len,
    int32_t txt_dim,
    const uint8_t* optional_txt_tags,
    const float* optional_init_noise_f32_host,
    int32_t width,
    int32_t height,
    const FditMinimaxH3SampleParams* params,
    int32_t residency_mode,
    int32_t hybrid_resident_blocks,
    int32_t attn_mode,
    uint8_t* out_rgb8_hwc_host,
    FditMinimaxH3E2EStats* out_stats,
    cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif /* FDIT_MINIMAX_H3_H */
