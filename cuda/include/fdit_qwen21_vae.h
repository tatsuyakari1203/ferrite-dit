#ifndef FDIT_QWEN21_VAE_H
#define FDIT_QWEN21_VAE_H

/*
 * Ferrite-DiT FD-Q21-W1 — Pure-CUDA Qwen-Image-2.1 64-Channel 16x RGBA WanVAE Encoder + Decoder.
 * Zero Python / zero PyTorch / zero cuDNN / zero ComfyUI at runtime. 1:1 drop-in compatible with
 * texture_fix_vae_for_qwen_image_2.1_bf16.safetensors & qwen_image_2.1_vae_bf16.safetensors (238 BF16 keys).
 *
 * Architecture (T=1 single-image Wan2.2 causal VAE, temporal_kernel=1 -> every 3D conv collapses to 2D):
 *   encoder: dim=96, dim_mult=[1,2,4,8,8], num_res_blocks=2, temperal_downsample=[F,T,T,T], z_dim=64,
 *            image_channels=4; stages of (Res x N [+ Resample ZeroPad2d(0,1,0,1) stride-2]) + AvgDown3D
 *            shortcut parity traps, middle Res768 -> SingleHeadAttn768 (RMS_norm -> to_qkv -> SDPA -> proj + res)
 *            -> Res768, head RMS_norm -> SiLU -> Conv3x3 768->128 -> conv1 1x1 128->128 -> slice [:64].
 *   decoder: dims 1152..144, num_res_blocks+1=3 per stage, temperal_upsample=[T,T,T,F], conv2 1x1 64->64 ->
 *            decoder.conv1 64->1152 -> middle Res/Attn/Res 1152 -> up-stage 0..4 with nearest-exact 2x +
 *            Conv3x3 resample and DupUp3D shortcut parity traps -> head RMS_norm -> SiLU -> Conv3x3 144->4.
 *   All six time_conv tensors are skipped at load (never executed at T=1). RMS_norm is exact channel-wise
 *   per-(h,w)-pixel L2 normalize * sqrt(C) * gamma[c] (NO bias, NOT GroupNorm). Image domain [-1,+1];
 *   decode output (x+1)*0.5 clamped [0,1]. Optional 64-ch latent standardization via latents_mean/std tables.
 *
 * Untiled path requires width % 16 == 0 && height % 16 == 0 (tile_size_px == 0). Tiled path (tile_size_px > 0,
 * multiples of 16) blends overlapping tiles with cosine ramps in latent / pixel space. All device buffers
 * passed to encode/decode must be cudaMalloc'd device pointers (host std::vector::data() is NEVER accepted).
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
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Return codes (0 = success, negative = error) ---- */
#define FDIT_QV_OK          0
#define FDIT_QV_ERR_ARG    -1   /* NULL pointer / bad dimension / bad channel count */
#define FDIT_QV_ERR_IO     -2   /* safetensors file missing / unreadable */
#define FDIT_QV_ERR_FORMAT -3   /* header parse failure / missing or misshapen tensor keys */
#define FDIT_QV_ERR_CUDA   -4   /* CUDA / cuBLAS failure */
#define FDIT_QV_ERR_OOM    -5   /* device allocation failure */

/* Opaque handle to a loaded Qwen-Image-2.1 VAE (weights + config + cuBLAS handle + arena). */
typedef struct FditQwen21Vae FditQwen21Vae;

typedef struct FditQwen21VaeConfig {
    int32_t tile_size_px;       /* [0 = auto/untiled (requires dims % 16 == 0), else 512/1024 multiple of 16] */
    int32_t tile_overlap_px;    /* default 64; multiple of 16; overlap between adjacent tiles */
    int32_t normalize_latents;  /* [1 = apply QwenImage2.1 64-ch latents_mean/std standardization] */
    int32_t output_rgba;        /* [0 = RGB3 decode output, 1 = RGBA4] */
    int32_t reserved[4];        /* must be zero; forward compatibility */
} FditQwen21VaeConfig;

/* Fill cfg with defaults: tile_size_px=0 (untiled), tile_overlap_px=64, normalize_latents=1, output_rgba=0. */
FDIT_API void fdit_qwen21_vae_default_config(FditQwen21VaeConfig* cfg);

/* Load the 238-key BF16 safetensors checkpoint from disk into device memory. The six time_conv tensors are
 * validated-then-skipped (never executed at T=1). On any error no context is produced and no VRAM leaks. */
FDIT_API int32_t fdit_qwen21_vae_load(const char* safetensors_path, const FditQwen21VaeConfig* cfg,
                                      FditQwen21Vae** out_ctx);

/* Free every device allocation owned by ctx (weights blob, arena, cuBLAS handle). NULL-safe. */
FDIT_API void fdit_qwen21_vae_free(FditQwen21Vae* ctx);

/* Encode img_hwc_dev [H, W, channels(3|4)] (RGB in [0,1]; alpha appended as +1.0 for 3-ch input) to a 64-ch
 * latent buffer out_latent_64chw_dev [64, H/16, W/16] CHW FP32. When normalize_latents=1 the latent is
 * standardized ((z - mean[c]) / std[c]). All pointers are device memory; stream may be NULL (default). */
FDIT_API int32_t fdit_qwen21_vae_encode_f32(FditQwen21Vae* ctx, const float* img_hwc_dev, int width, int height,
                                            int channels, float* out_latent_64chw_dev, cudaStream_t stream);

/* Decode latent_64chw_dev [64, h_lat, w_lat] CHW FP32 (denormalized with z*std[c]+mean[c] when enabled) to an
 * image buffer out_img_hwc_dev [h_lat*16, w_lat*16, out_channels(3|4)] in [0,1]. Device pointers only. */
FDIT_API int32_t fdit_qwen21_vae_decode_f32(FditQwen21Vae* ctx, const float* latent_64chw_dev, int h_lat, int w_lat,
                                            float* out_img_hwc_dev, int out_channels, cudaStream_t stream);

#ifdef __cplusplus
} /* extern "C" */

static_assert(sizeof(FditQwen21VaeConfig) == 32, "FditQwen21VaeConfig must be 32 bytes");
static_assert(alignof(FditQwen21VaeConfig) == 4, "FditQwen21VaeConfig must be 4-byte aligned");
#else /* !__cplusplus — strict C11 checks */
_Static_assert(sizeof(FditQwen21VaeConfig) == 32, "FditQwen21VaeConfig must be 32 bytes");
#if !defined(_MSC_VER)
_Static_assert(_Alignof(FditQwen21VaeConfig) == 4, "FditQwen21VaeConfig must have 4-byte alignment");
#endif
#endif /* __cplusplus */

#endif /* FDIT_QWEN21_VAE_H */
