#ifndef FDIT_SEEDVR2_H
#define FDIT_SEEDVR2_H

/*
 * Ferrite-DiT Phase S5 — Native Zero-PyTorch SeedVR2 (3B / 7B / 7B-sharp)
 * 1-Step Super-Resolution & Restoration C ABI (Apache-2.0).
 *
 * Portable across Windows (MSVC / clang-cl /W4) and Linux (GCC / Clang -Wall -Wextra).
 * Targets Ampere (sm_86), Ada (sm_89), and Blackwell (sm_120).
 *
 * Features:
 *   - 16-ch Causal VAE collapsed at T=1 to bit-exact 2D Conv (W_2d = sum_kt W[:,:,kt,:,:])
 *     and Upsample3D t=0-only slice pixel-shuffle, with Hann-windowed O(1) row-strip
 *     streaming for 4K / 8K / 16K+ without full-image GPU blend buffers.
 *   - 1-step NaDiT auto-detecting 3B (mmrope3d + SwiGLU), 7B / 7B-sharp (rope3d pixel +
 *     GELU tanh), and 7B-shared (rope3d + SwiGLU) from ConvRot INT8 g256 safetensors
 *     with embedded positive_conditioning (zero text encoder needed).
 *   - Execution modes: resident (all blocks in VRAM), hybrid split-resident (first K
 *     blocks resident, rest streamed), and full double-buffered pinned streaming
 *     (fdit::DoubleBufBlockStreamer, <1.5 GiB VRAM at 4K). Bit-exact across all modes.
 *   - Shifted 720p windowed attention via fdit_flash_attn_qkv_bf16 / fdit_sage_attn_qkv_bf16.
 *   - Token-chunked attention & MLP for O(1) scratch VRAM at 4K / 8K / 16K.
 *   - Fused Wavelet (5-level a-trous), AdaIN, and CIELAB quantile-matched color_fix.
 */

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
#define FDIT_SVR2_OK              0
#define FDIT_SVR2_ERR_ARG        -1
#define FDIT_SVR2_ERR_IO         -2
#define FDIT_SVR2_ERR_FORMAT     -3
#define FDIT_SVR2_ERR_CUDA       -4
#define FDIT_SVR2_ERR_OOM        -5

/* ---- Detected NaDiT variant ---- */
#define FDIT_SVR2_ARCH_3B         1  /* dim=2560, 32L (10 mm + 22 shared), SwiGLU, mmrope3d */
#define FDIT_SVR2_ARCH_7B         2  /* dim=3072, 36L (36 mm), GELU tanh, rope3d pixel (incl. 7B-sharp) */
#define FDIT_SVR2_ARCH_7B_SHARED  3  /* dim=3072, 36L (10 mm + 26 shared), SwiGLU, rope3d pixel */

/* ---- Weight residency modes ---- */
#define FDIT_SVR2_MODE_AUTO       0  /* Resident if free VRAM permits, else hybrid/stream */
#define FDIT_SVR2_MODE_RESIDENT   1  /* Keep all transformer blocks in GPU VRAM */
#define FDIT_SVR2_MODE_STREAM     2  /* Double-buffered PCIe pinned streaming (2 staging slots) */
#define FDIT_SVR2_MODE_HYBRID     3  /* First `hybrid_resident_blocks` in VRAM, rest streamed */

/* ---- Attention backend modes (aligned with FDIT_ATTN_*) ---- */
#define FDIT_SVR2_ATTN_FA2        0  /* Pure BF16 FlashAttention-2 (fdit_flash_attn_qkv_bf16) */
#define FDIT_SVR2_ATTN_SAGE_INT8  1  /* Native INT8 SageAttention-2 (fdit_sage_attn_qkv_bf16) */

/* ---- Color correction methods (matching comfy.ldm.seedvr.color_fix) ---- */
#define FDIT_SVR2_COLOR_NONE      0
#define FDIT_SVR2_COLOR_WAVELET   1  /* 5-level a-trous separable [1,2,1]/4 (default, fast GPU) */
#define FDIT_SVR2_COLOR_ADAIN     2  /* Per-channel biased-var mean/std transfer */
#define FDIT_SVR2_COLOR_LAB       3  /* Wavelet first + D65 CIELAB quantile match (optional CPU) */

/* ---- VAE load flags (allows sequential zero-co-residency!) ---- */
#define FDIT_SVR2_VAE_LOAD_ENC    1
#define FDIT_SVR2_VAE_LOAD_DEC    2
#define FDIT_SVR2_VAE_LOAD_BOTH   3

/* ---- Official SeedVR2 constants ---- */
#define FDIT_SVR2_VAE_SCALE       0.9152f
#define FDIT_SVR2_DEFAULT_T       1000.0f

/* ============================================================================
 * 1. Standalone T=1 Collapsed 16-ch Causal VAE (fdit_seedvr2_vae.cu)
 * ============================================================================ */

typedef struct FditSeedVr2Vae FditSeedVr2Vae;

typedef struct FditSeedVr2VaeStats {
    double load_ms;
    double last_encode_ms;
    double last_decode_ms;
    size_t enc_weights_vram_bytes;
    size_t dec_weights_vram_bytes;
    size_t peak_scratch_vram_bytes;
    int32_t last_tiles_x;
    int32_t last_tiles_y;
    int32_t loaded_flags;
} FditSeedVr2VaeStats;

/* Load encoder, decoder, or both from seedvr2_ema_vae_fp16.safetensors.
 * Folds every InflatedCausalConv3d kernel to exact 2D (sum over kt in FP32) and
 * keeps only Upsample3D t=0 slices at load time. Zero cuDNN, zero Python. */
FDIT_API int32_t fdit_seedvr2_vae_create(
    const char* safetensors_path,
    int32_t load_flags,
    FditSeedVr2Vae** out_vae);

/* Encode host NCHW FP32 image [3, H, W] (in [-1, 1], H & W multiples of 8)
 * to host NCHW FP32 latent [16, H/8, W/8] (mean only, unscaled — multiply by
 * FDIT_SVR2_VAE_SCALE=0.9152f for NaDiT conditioning).
 * If tile_px <= 0 defaults to 512; if overlap_px < 0 defaults to 64.
 * If tile_px >= max(H, W), runs single untiled pass (exact match to vae.encode).
 * If out_logvar_f32_host != NULL, also writes the 16 logvar channels [16, H/8, W/8]. */
FDIT_API int32_t fdit_seedvr2_vae_encode_f32(
    FditSeedVr2Vae* vae,
    const float* img_nchw_f32_host,
    int32_t height,
    int32_t width,
    int32_t tile_px,
    int32_t overlap_px,
    float* out_mean_nchw_f32_host,
    float* out_logvar_nchw_f32_host,
    cudaStream_t stream);

/* Decode host NCHW FP32 latent [16, lat_h, lat_w] (unscaled — pass x_0 / 0.9152f)
 * to host NCHW FP32 image [3, lat_h*8, lat_w*8] (raw un-clamped decoder output)
 * and/or HWC RGB uint8 [lat_h*8, lat_w*8, 3] (mapped clamp((x+1)*0.5, 0, 1)*255).
 * Uses border-aware FP32 Hann cosine ramps (matching vae.py:96-191) with O(1)
 * row-strip streaming so GPU VRAM stays constant at 4K / 8K / 16K+.
 * If tile_lat <= 0 defaults to 64 (512 px; 96 = 768 px); overlap_lat < 0 defaults to 8.
 * Pass tile_lat >= max(lat_h, lat_w) for exact untiled decode. */
FDIT_API int32_t fdit_seedvr2_vae_decode_f32(
    FditSeedVr2Vae* vae,
    const float* lat_nchw_f32_host,
    int32_t lat_h,
    int32_t lat_w,
    int32_t tile_lat,
    int32_t overlap_lat,
    float* out_nchw_f32_host,
    uint8_t* out_rgb8_hwc_host,
    cudaStream_t stream);

/* Row-callback O(1) streaming decode for 8K / 16K+ without allocating full FP32 frame on host.
 * Invoked sequentially for contiguous finalized row strips [y_start, y_start + num_rows)
 * with row_f32_hwc pointing to [num_rows, lat_w*8, 3] FP32 (raw decoder output). */
typedef int32_t (*FditSeedVr2RowCallback)(
    int32_t y_start,
    int32_t num_rows,
    int32_t width,
    const float* row_f32_hwc,
    void* user_ctx);

FDIT_API int32_t fdit_seedvr2_vae_decode_stream(
    FditSeedVr2Vae* vae,
    const float* lat_nchw_f32_host,
    int32_t lat_h,
    int32_t lat_w,
    int32_t tile_lat,
    int32_t overlap_lat,
    FditSeedVr2RowCallback row_cb,
    void* user_ctx,
    cudaStream_t stream);

FDIT_API int32_t fdit_seedvr2_vae_get_stats(
    const FditSeedVr2Vae* vae,
    FditSeedVr2VaeStats* out_stats);

FDIT_API void fdit_seedvr2_vae_destroy(FditSeedVr2Vae* vae);

/* ============================================================================
 * 2. Standalone 1-Step NaDiT Engine (fdit_seedvr2.cu)
 * ============================================================================ */

typedef struct FditSeedVr2Dit FditSeedVr2Dit;

typedef struct FditSeedVr2DitConfig {
    int32_t residency_mode;          /* FDIT_SVR2_MODE_* (0=auto, 1=resident, 2=stream, 3=hybrid) */
    int32_t hybrid_resident_blocks;  /* Used only when mode==HYBRID (clamped to [0, num_layers]) */
    int32_t attn_mode;               /* FDIT_SVR2_ATTN_FA2 (0) or FDIT_SVR2_ATTN_SAGE_INT8 (1) */
    int32_t mlp_chunk_tokens;        /* <=0 defaults to 4096 (8192 for higher speed on 16GB+) */
    int32_t attn_chunk_tokens;       /* <=0 defaults to 4096 (batches windows up to chunk) */
    int32_t use_negative_cond;       /* 0 = positive_conditioning [58,5120] (default CFG=1) */
} FditSeedVr2DitConfig;

typedef struct FditSeedVr2DitStats {
    double load_ms;
    double last_forward_ms;
    size_t weights_vram_bytes;
    size_t streamer_vram_bytes;
    size_t pinned_host_bytes;
    size_t scratch_vram_bytes;
    int32_t arch;                    /* FDIT_SVR2_ARCH_* */
    int32_t vid_dim;
    int32_t num_layers;
    int32_t mm_layers;
    int32_t num_heads;
    int32_t head_dim;
    int32_t mlp_hidden;
    int32_t resident_blocks;
    int32_t streamed_blocks;
    int32_t last_num_windows_even;
    int32_t last_num_windows_odd;
    int32_t txt_len;
} FditSeedVr2DitStats;

FDIT_API void fdit_seedvr2_dit_default_config(FditSeedVr2DitConfig* cfg);

FDIT_API int32_t fdit_seedvr2_dit_create(
    const char* safetensors_path,
    const FditSeedVr2DitConfig* cfg,
    FditSeedVr2Dit** out_dit);

FDIT_API void fdit_seedvr2_dit_set_attn_mode(FditSeedVr2Dit* dit, int32_t attn_mode);

/* Run single NaDiT forward pass (T=1, B=1):
 *   x_t_nchw_f32_host    : [16, lat_h, lat_w] noisy latent (lat_h, lat_w even!)
 *   z_cond_nchw_f32_host : [16, lat_h, lat_w] scaled conditioning latent (mean * 0.9152)
 *   timestep             : 1000.0f for 1-step CONST flow
 *   out_vel_nchw_f32_host: [16, lat_h, lat_w] predicted velocity v (x_0 = x_t - 1.0 * v)
 *   optional_txt_f32_host: NULL to use embedded positive_conditioning [58, 5120]
 *   optional_txt_len     : ignored when optional_txt_f32_host == NULL. */
FDIT_API int32_t fdit_seedvr2_dit_forward_f32(
    FditSeedVr2Dit* dit,
    const float* x_t_nchw_f32_host,
    const float* z_cond_nchw_f32_host,
    int32_t lat_h,
    int32_t lat_w,
    float timestep,
    const float* optional_txt_f32_host,
    int32_t optional_txt_len,
    float* out_vel_nchw_f32_host,
    cudaStream_t stream);

FDIT_API int32_t fdit_seedvr2_dit_get_stats(
    const FditSeedVr2Dit* dit,
    FditSeedVr2DitStats* out_stats);

FDIT_API void fdit_seedvr2_dit_destroy(FditSeedVr2Dit* dit);

/* ============================================================================
 * 3. Color Correction (fdit_seedvr2.cu, exact comfy.ldm.seedvr.color_fix math)
 * ============================================================================ */

/* Apply Wavelet, AdaIN, or LAB (wavelet + D65 CIELAB quantile match) color transfer
 * on host NCHW FP32 tensors [3, H, W] in [-1, 1]. Output written to out_nchw_f32_host
 * (may alias content_nchw_f32_host). Uses size_t 64-bit offsets (safe for 8K/16K).
 * For LAB, lab_lum_weight < 0 defaults to 0.8f. */
FDIT_API int32_t fdit_seedvr2_color_fix_f32(
    const float* content_nchw_f32_host,
    const float* style_nchw_f32_host,
    int32_t height,
    int32_t width,
    int32_t method,
    float lab_lum_weight,
    float* out_nchw_f32_host,
    cudaStream_t stream);

/* ============================================================================
 * 4. End-to-End Sequential Zero-Co-Residency 1-Step Upscaler (fdit_seedvr2.cu)
 * ============================================================================ */

typedef struct FditSeedVr2UpscaleParams {
    int32_t target_width;            /* Target width before floor-to-even (<=0 keeps in_w) */
    int32_t target_height;           /* Target height before floor-to-even (<=0 keeps in_h) */
    uint64_t seed;                   /* Deterministic Box-Muller N(0,I) noise seed */
    float noise_scale;               /* <0 defaults to 1.0f (exact 0.0f honored) */
    int32_t color_fix;               /* FDIT_SVR2_COLOR_* (default WAVELET=1) */
    float lab_lum_weight;            /* <0 defaults to 0.8f (exact 0.0f honored) */
    int32_t residency_mode;          /* FDIT_SVR2_MODE_* (default AUTO=0) */
    int32_t hybrid_resident_blocks;  /* Used only for MODE_HYBRID */
    int32_t attn_mode;               /* FDIT_SVR2_ATTN_FA2 (0) or SAGE_INT8 (1) */
    int32_t vae_enc_tile_px;         /* <=0 defaults to 512 */
    int32_t vae_enc_overlap_px;      /* <0 defaults to 64 */
    int32_t vae_dec_tile_lat;        /* <=0 defaults to 64 (512 px; 96=768 px) */
    int32_t vae_dec_overlap_lat;     /* <0 defaults to 8 (64 px) */
    int32_t mlp_chunk_tokens;        /* <=0 defaults to 4096 */
    int32_t attn_chunk_tokens;       /* <=0 defaults to 4096 */
} FditSeedVr2UpscaleParams;

typedef struct FditSeedVr2UpscaleStats {
    double resize_pad_ms;
    double vae_enc_load_ms;
    double vae_enc_ms;
    double dit_load_ms;
    double dit_forward_ms;
    double vae_dec_load_ms;
    double vae_dec_ms;
    double color_fix_ms;
    double total_ms;
    size_t peak_vram_enc_bytes;
    size_t peak_vram_dit_bytes;
    size_t peak_vram_dec_bytes;
    size_t peak_vram_overall_bytes;
    int32_t out_width;               /* Actual written even width (target_w & ~1) */
    int32_t out_height;              /* Actual written even height (target_h & ~1) */
    int32_t pad_width;               /* 16-px padded width sent through VAE/NaDiT */
    int32_t pad_height;
    int32_t dit_arch;
    int32_t resident_blocks;
    int32_t streamed_blocks;
} FditSeedVr2UpscaleStats;

FDIT_API void fdit_seedvr2_upscale_default_params(FditSeedVr2UpscaleParams* params);

/* Full sequential 1-step SeedVR2 upscale:
 *   resize(bicubic) -> clamp[0,1] -> div_pad(0.0, 16) -> 2x-1 ->
 *   VAE encode -> free encoder -> NaDiT 1-step (x_0 = x_1 - v) -> free NaDiT ->
 *   row-strip Hann VAE decode -> free decoder -> unpad -> color_fix -> floor-to-even RGB8.
 * Caller provides out_rgb8_hwc_host sized for (target_h & ~1) * (target_w & ~1) * 3 bytes.
 * out_stats may be NULL. Zero persistent VRAM remains allocated on return. */
FDIT_API int32_t fdit_seedvr2_upscale_rgb8(
    const char* dit_safetensors_path,
    const char* vae_safetensors_path,
    const uint8_t* in_rgb8_hwc_host,
    int32_t in_width,
    int32_t in_height,
    const FditSeedVr2UpscaleParams* params,
    uint8_t* out_rgb8_hwc_host,
    FditSeedVr2UpscaleStats* out_stats,
    cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif /* FDIT_SEEDVR2_H */
