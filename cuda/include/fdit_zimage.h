#ifndef FDIT_ZIMAGE_H
#define FDIT_ZIMAGE_H

/*
 * Ferrite-DiT Wave FD-W7a2 — Native Zero-cuDNN Z-Image-Turbo / Base / Edit 6B S3-DiT Engine
 * (Tongyi-MAI Apache-2.0). Reuses fdit_sage_attn, fdit_nvfp4, fdit_int8_gemm,
 * fdit_convrot_fwht256, fdit_qwen3_te (extract_layers={35}, cap_feat_dim=2560) and the
 * 16-ch VAE — zero PyTorch / zero cuDNN / zero Python at runtime.
 *
 * Portable across Windows (MSVC / clang-cl /W4) and Linux (GCC / Clang -Wall -Wextra).
 * Targets Ampere (sm_86), Ada (sm_89), and Blackwell (sm_120).
 *
 * Architecture (exact verified Tongyi-MAI/Z-Image-Turbo / ComfyUI NextDiT math):
 *   dim=3840, n_layers=30, n_refiner_layers=2 (noise_refiner[0..1] modulated +
 *   context_refiner[0..1] unmodulated), n_heads=n_kv_heads=30, head_dim=128,
 *   in_channels=16, patch_size=2 (64), cap_feat_dim=2560, SwiGLU FFN hidden_dim=10240
 *   (w2(silu(w1(x)) * w3(x)), no bias), norm_eps=1e-5.
 *   Timestep: t_in=(1-sigma)*1000 -> sinusoidal(freq_dim=256, max_period=10000) ->
 *   t_embedder.mlp.0 (256->1024,bias) -> SiLU -> t_embedder.mlp.2 (1024->256,bias).
 *   Modulated blocks: adaLN_modulation.0 (NO SiLU!, 256->15360,bias) ->
 *   (scale_msa, gate_msa, scale_mlp, gate_mlp) -> sandwich norm + tanh gate.
 *   Per-head RMSNorm(128,1e-5) on Q/K; 3D RoPE axes_dims=[32,48,48], rope_theta=256.
 *   Concat order [cap_refined | x_refined] (cap FIRST!). Channel-innermost patchify
 *   ((py*2+px)*16+c). Final layer: adaLN_modulation (HAS SiLU!) -> LayerNorm(3840,
 *   affine=false, eps=1e-6) -> *(1+scale) -> Linear(3840->64,bias) -> NEGATED velocity
 *   v_rf = -unpatchify(out) for RF Euler x' = x + (sigma'-sigma)*v_rf with static shift
 *   sigma(t) = (shift*t)/(1+(shift-1)*t), shift=3.0, default 8 Turbo CFG-free steps
 *   (+ optional CFG for Base/Edit).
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
#define FDIT_ZI_OK          0
#define FDIT_ZI_ERR_ARG     -1
#define FDIT_ZI_ERR_IO      -2
#define FDIT_ZI_ERR_FORMAT  -3
#define FDIT_ZI_ERR_CUDA    -4
#define FDIT_ZI_ERR_OOM     -5

/* ---- Attention modes (fdit_zimage_set_attn_mode) ---- */
#define FDIT_ZI_ATTN_FLASH_BF16 0  /* Pure BF16 mma.sync FlashAttention-2 (fdit_flash_attn_qkv_bf16) */
#define FDIT_ZI_ATTN_SAGE_INT8  1  /* Native INT8 SageAttention-2 (fdit_sage_attn_qkv_bf16, default!) */
#define FDIT_ZI_ATTN_SPARGE     2  /* SageAttention + SpargeAttn k_sim guard (fdit_sage_attn_qkv_sparge_bf16) */

typedef struct fdit_zimage fdit_zimage_t;

typedef struct FditZImageConfig {
    float       shift;        /* RF sigma static shift (default 3.0) */
    int32_t     steps;        /* Euler steps (default 8 = Turbo CFG-free) */
    float       cfg_scale;    /* > 1.0f enables CFG (Base / Edit); 1.0 = CFG-free Turbo */
    int32_t     attn_mode;    /* FDIT_ZI_ATTN_* (default FDIT_ZI_ATTN_SAGE_INT8) */
    const char* vae_path;     /* optional 16-ch VAE .safetensors for fdit_zimage_generate_rgb8 */
} FditZImageConfig;

typedef struct FditZImageStats {
    double load_ms;           /* safetensors mmap + dequant + resident upload wall time */
    double fwd_ms;            /* last fdit_zimage_forward_f32 wall time */
    double sample_ms;         /* last fdit_zimage_sample_f32 wall time */
    double decode_ms;         /* last VAE decode wall time (generate_rgb8) */
    size_t weights_vram_bytes;/* resident device weight arena bytes */
    size_t scratch_vram_bytes;/* activation + attention workspace bytes */
    int32_t fmt;              /* 0 = ComfyUI single-file [model.diffusion_model.], 1 = Diffusers */
    int32_t variant;          /* 0 = Turbo (CFG-free), 1 = Base, 2 = Edit (CFG-capable) */
    int32_t n_layers;         /* 30 main modulated layers */
    int32_t n_refiner_layers; /* 2 noise_refiner + 2 context_refiner */
    int32_t n_heads;          /* 30 (= n_kv_heads) */
    int32_t head_dim;         /* 128 */
    int32_t dim;              /* 3840 */
    int32_t bf16_linears;     /* linear count by upload format across the whole model */
    int32_t nvfp4_linears;
    int32_t w4a8_linears;
    int32_t int8_linears;
    int32_t attn_mode;        /* resolved FDIT_ZI_ATTN_* */
    int32_t native_nvfp4_hw;  /* 1 if cc >= 120 FP4 Tensor Cores active */
    int32_t is_loaded;        /* 1 after successful create, 0 after destroy */
} FditZImageStats;

/* Fill `cfg` with verified defaults: shift=3.0, steps=8, cfg_scale=1.0 (Turbo CFG-free),
 * attn_mode=FDIT_ZI_ATTN_SAGE_INT8, vae_path=NULL. Safe to call with NULL cfg (no-op). */
FDIT_API void fdit_zimage_default_config(FditZImageConfig* cfg);

/* Create the Z-Image S3-DiT engine from a .safetensors checkpoint (READ-ONLY!).
 * Auto-detects BOTH the ComfyUI single-file `[model.diffusion_model.]` layout AND the
 * Diffusers `all_x_embedder.*` / `to_q,to_k,to_v` concat layout, plus BF16 and quantized
 * NVFP4 / W4A8 / INT8-ConvRot weights (dequantized to resident BF16 at load time with
 * Linux MADV_DONTNEED page-cache release after upload). `cfg` may be NULL (defaults).
 * Returns FDIT_ZI_OK (0) on success, negative FDIT_ZI_ERR_* on failure. */
FDIT_API int32_t fdit_zimage_create(
    const char* safetensors_path,
    const FditZImageConfig* cfg,
    fdit_zimage_t** out_z);

/* Switch attention backend (FDIT_ZI_ATTN_FLASH_BF16 / FDIT_ZI_ATTN_SAGE_INT8 /
 * FDIT_ZI_ATTN_SPARGE). Takes effect on the next forward; returns FDIT_ZI_OK or FDIT_ZI_ERR_ARG. */
FDIT_API int32_t fdit_zimage_set_attn_mode(fdit_zimage_t* z, int32_t mode);

/* One RF velocity forward pass.
 *   cap_emb_bf16: [cap_len, 2560] BF16 caption features (Qwen3 TE extract_layers={35});
 *                 host pointer when cap_is_device == 0, device pointer otherwise.
 *   x_latent_f32: [16, lat_h, lat_w] NCHW F32 noisy latent (sigma at t_in=(1-sigma)*1000).
 *   out_vel_f32:  [16, lat_h, lat_w] NCHW F32 NEGATED velocity v_rf = -unpatchify(out)
 *                 (caller integrates x' = x + (sigma' - sigma) * v_rf). */
FDIT_API int32_t fdit_zimage_forward_f32(
    fdit_zimage_t* z,
    const void* cap_emb_bf16,
    int32_t cap_is_device,
    int32_t cap_len,
    const float* x_latent_f32,
    int32_t lat_h,
    int32_t lat_w,
    float sigma,
    float* out_vel_f32,
    cudaStream_t stream);

/* Full RF Euler sampling loop (default 8 Turbo steps, static shift sigma(t) =
 * (shift*t)/(1+(shift-1)*t)). x_init_f32 [16, lat_h, lat_w] is either the initial noise
 * (seeded Gaussian generated internally when x_init_f32 == NULL) or a source latent for
 * I2I / Edit renoise. out_latent_f32 receives the final x_0 (may alias x_init_f32). */
FDIT_API int32_t fdit_zimage_sample_f32(
    fdit_zimage_t* z,
    const void* cap_emb_bf16,
    int32_t cap_is_device,
    int32_t cap_len,
    const float* x_init_f32,
    int32_t lat_h,
    int32_t lat_w,
    uint32_t seed,
    float* out_latent_f32,
    cudaStream_t stream);

/* Copy engine stats into `out_stats` (NULL-safe). Returns FDIT_ZI_OK or FDIT_ZI_ERR_ARG. */
FDIT_API int32_t fdit_zimage_get_stats(const fdit_zimage_t* z, FditZImageStats* out_stats);

/* Free ALL GPU memory (weights, scratch, attention workspace, cuBLASLt handle) and close
 * the CPU safetensors mmap. Safe to call with NULL. */
FDIT_API void fdit_zimage_destroy(fdit_zimage_t* z);

/* End-to-end generation: sample_f32 -> unpatchified 16-ch latent -> VAE decode to host RGB8.
 * Requires cfg->vae_path at create time (else FDIT_ZI_ERR_FORMAT). out_rgb8_host must hold
 * out_w * out_h * 3 bytes (out_w = lat_w * vae_spatial_scale, out_h = lat_h * vae_spatial_scale). */
FDIT_API int32_t fdit_zimage_generate_rgb8(
    fdit_zimage_t* z,
    const void* cap_emb_bf16,
    int32_t cap_is_device,
    int32_t cap_len,
    int32_t lat_h,
    int32_t lat_w,
    uint32_t seed,
    uint8_t* out_rgb8_host,
    int32_t out_w,
    int32_t out_h,
    cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif /* FDIT_ZIMAGE_H */
