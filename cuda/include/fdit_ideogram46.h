#ifndef FDIT_IDEOGRAM46_H
#define FDIT_IDEOGRAM46_H

/*
 * Ferrite-DiT Wave FD-W33b — Native Pure-CUDA Blackwell sm_120 Ideogram 4.6 Dev 9.3B
 * Single-Stream DiT Engine + D=256 Pure-PTX BF16 m16n8k16 Split-D FlashAttention-2 +
 * V4_6_TURBO_12 Scheduler + Snapback. Zero PyTorch / zero Python / zero cuDNN.
 *
 * Verified architecture (ideogram4 dev, Apache-2.0):
 *   emb_dim=4608, num_layers=34, num_heads=18, head_dim=256 (18*256=4608),
 *   intermediate_size=12288, adanln_dim=512, in_channels=128 (32*2^2),
 *   ref_in_channels=512 (32*4^2), llm_features_dim=53248 (4096*13), rope_theta=5e6,
 *   mrope_section=(24,20,20), norm_eps=1e-5, IMAGE_POSITION_OFFSET=65536.
 * Packed sequence [text | ref | image]; per-head RMSNorm(256,1e-5) on Q/K + split-half
 * interleaved 3D MRoPE in FP32 inv_freq; full bidirectional attention scale=1/sqrt(256).
 * Per block: RMSNorm1*(1+scale_msa) -> ConvRot INT8 qkv GEMM -> QK-norm+MRoPE -> FA2 ->
 * ConvRot INT8 o GEMM -> x += tanh(gate_msa)*RMSNorm2 -> RMSNorm_ffn1*(1+scale_mlp) ->
 * fused w13 [gate|up] INT8 GEMM -> SwiGLU ConvRot INT8 -> w2 INT8 GEMM ->
 * x += tanh(gate_mlp)*RMSNorm_ffn2. Final layer on image tokens only: LayerNorm(4608,
 * affine=false, eps=1e-6)*(1+final_scale) -> Linear(4608->128, bias) -> FP32 velocity.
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
#define FDIT_IDO46_OK          0
#define FDIT_IDO46_ERR_ARG     -1
#define FDIT_IDO46_ERR_IO      -2
#define FDIT_IDO46_ERR_FORMAT  -3
#define FDIT_IDO46_ERR_CUDA    -4
#define FDIT_IDO46_ERR_OOM     -5

/* ---- Sampler modes for fdit_ideogram46_sample_ex_f32 ---- */
#define FDIT_IDO46_SAMPLER_AUTO  -1 /* default: honors FDIT_IDEO46_SAMPLER_AB2=1 env, else EULER */
#define FDIT_IDO46_SAMPLER_EULER  0 /* 1st-order Euler (default V4_6_TURBO_12) */
#define FDIT_IDO46_SAMPLER_AB2    1 /* 1-NFE/step damped 2nd-order Adams-Bashforth multistep */

typedef struct fdit_ideogram46 fdit_ideogram46_t;

typedef struct FditIdeogram46Config {
    int32_t steps;        /* V4_6_TURBO_12 Euler steps (default 12) */
    double  mu;           /* schedule location mean (default 1.25) */
    double  std;          /* schedule logit-normal std (default 2.25) */
    double  alpha;        /* resolution-aware mean shift coefficient (default 0.25) */
} FditIdeogram46Config;

typedef struct FditIdeogram46Stats {
    double load_ms;            /* safetensors mmap + upload wall time */
    double fwd_ms;             /* last fdit_ideogram46_forward_f32 wall time */
    double sample_ms;          /* last fdit_ideogram46_sample_f32 wall time */
    double cond_ms;            /* last fdit_ideogram46_set_conditioning wall time */
    size_t weights_vram_bytes; /* resident device weight arena bytes */
    size_t scratch_vram_bytes; /* activation + conditioning + GEMM scratch bytes */
    int32_t num_layers;        /* 34 */
    int32_t num_heads;         /* 18 */
    int32_t head_dim;          /* 256 */
    int32_t emb_dim;           /* 4608 */
    int32_t int8_linears;      /* ConvRot INT8 linear count (170 expected) */
    int32_t bf16_linears;      /* resident BF16 linear count */
    int32_t quantized;         /* 1 when .weight_scale sidecars detected (INT8 ckpt) */
    int32_t is_loaded;         /* 1 after successful create, 0 after destroy */
} FditIdeogram46Stats;

/* Fill `cfg` with verified V4_6_TURBO_12 defaults: steps=12, mu=1.25, std=2.25, alpha=0.25.
 * Safe to call with NULL cfg (no-op). */
FDIT_API void fdit_ideogram46_default_config(FditIdeogram46Config* cfg);

/* Create the Ideogram 4.6 Dev engine from a .safetensors checkpoint (READ-ONLY!).
 * Accepts BOTH the INT8 ConvRot layout (`.weight` I8 + `.weight_scale` F32 [N,1] +
 * `.comfy_quant` U8 JSON sidecar) and graceful unquantized BF16 checkpoints (no
 * `.weight_scale`). `llm_cond_proj.weight` (490 MB BF16) stays on the host mmap and is
 * streamed transiently ONLY inside fdit_ideogram46_set_conditioning. `cfg` may be NULL. */
FDIT_API int32_t fdit_ideogram46_create(
    const char* safetensors_path,
    const FditIdeogram46Config* cfg,
    fdit_ideogram46_t** out_e);

/* Free ALL GPU memory (weights, conditioning cache, scratch, cuBLASLt handle) and close the
 * CPU safetensors mmap. Safe to call with NULL. */
FDIT_API void fdit_ideogram46_destroy(fdit_ideogram46_t* e);

/* V4_6_TURBO_12 resolution-aware logit-normal schedule. Writes num_steps + 1 FP32 t values.
 *   mean = mu + alpha * log((double)(width*height) / (512.0*512.0))
 *   u[k] = (double)k / num_steps for k = 0..num_steps (Acklam FP64 ndtri; u=0 -> -inf, u=1 -> +inf)
 *   t_raw[k] = clamp(1 - 1/(1 + exp(-(mean + std*ndtri(u[k])))), 1/(1+exp(9)), 1/(1+exp(-7.5)))
 * Euler integrates k = num_steps down to 1: t_val = t_raw[k], s_val = t_raw[k-1],
 * z += v * (s_val - t_val). out_t_steps_plus_1 must hold num_steps + 1 floats. */
FDIT_API int32_t fdit_ideogram46_build_schedule_f32(
    int32_t width, int32_t height, int32_t num_steps,
    double mu, double std, double alpha,
    float* out_t_steps_plus_1);

/* Pack one reference image latent [32, lh, lw] F32 (already normalized by the caller's VAE)
 * into reference tokens: per-channel normalize ((z - shift)/scale over the exact 128-element
 * LATENT_SHIFT / LATENT_SCALE tables tiled over the 2x2 patch slots), then pack each 4x4
 * patch as (patch_row, patch_col, channel) fastest-last into [gh*gw, 512].
 * gh = lh/4, gw = lw/4. out_tokens_f32 must hold gh*gw*512 floats. */
FDIT_API int32_t fdit_ideogram46_pack_ref_latent_f32(
    const float* z_f32, int32_t lh, int32_t lw, float* out_tokens_f32);

/* Inverse of the 2x2 OUTPUT packing: denormalize (z*scale + shift) and unpatchify the
 * [gh*gw, 128] output-token matrix (patch_size=2 -> token dim 128 = 32*2*2) back into NCHW
 * [32, gh*2, gw*2]. out_f32 must hold 32 * (gh*2) * (gw*2) floats. */
FDIT_API int32_t fdit_ideogram46_unpack_out_latent_f32(
    const float* tokens_f32, int32_t gh, int32_t gw, float* out_f32);

/* Direct launch of the engine's D=256 Pure-PTX BF16 m16n8k16 Split-D FlashAttention-2 kernel.
 * qkv_bf16: device [L, 3*H*256] row-major ([q|k|v] per row); out_bf16: device [L, H*256].
 * Exposed for unit parity verification against the FP32 reference (cos >= 0.9999). */
FDIT_API int32_t fdit_ideogram46_attn_d256_bf16(
    const void* qkv_bf16, void* out_bf16, int32_t L, int32_t H, cudaStream_t stream);

/* Pre-projected conditioning cache. Projects ONCE and caches [num_txt + num_ref, 4608] BF16
 * conditioning tokens on the GPU across all Euler steps:
 *   text token i:  llm_cond_norm(53248, eps=1e-6) -> llm_cond_proj(53248->4608, bias)
 *                  + embed_image_indicator[0] + reference_latent_indicator[0]
 *   ref token r:   ref_latent_proj(512->4608, bias) + embed_image_indicator[0]
 *                  + reference_latent_indicator[1]
 * llm_features_f32: host [num_txt, 53248] F32 Qwen3-VL features (may be NULL when num_txt==0).
 * ref_tokens_f32:   host [num_ref, 512] F32 packed reference tokens (may be NULL when num_ref==0).
 * ref_grid_h/w + num_ref_images: uniform gh x gw grids, one per reference image; num_ref must
 * equal num_ref_images * ref_grid_h * ref_grid_w (all zero when num_ref==0). */
FDIT_API int32_t fdit_ideogram46_set_conditioning(
    fdit_ideogram46_t* e,
    const float* llm_features_f32, int32_t num_txt,
    const float* ref_tokens_f32,   int32_t num_ref,
    int32_t ref_grid_h, int32_t ref_grid_w, int32_t num_ref_images,
    cudaStream_t stream);

/* Heterogeneous multi-reference conditioning (official Ideogram4_6Pipeline parity):
 * ref_grids_hw holds [gh_0, gw_0, gh_1, gw_1, ..., gh_{K-1}, gw_{K-1}] (2 * num_ref_images
 * int32 entries) so each reference image keeps its native aspect ratio and snapped 32px token
 * grid without stretching; sum_i (gh_i * gw_i) must equal num_ref. Per-reference Qwen-VL 3D
 * MRoPE offsets advance by 1 + max(gh_i, gw_i) and anchor min == num_txt. */
FDIT_API int32_t fdit_ideogram46_set_conditioning_v2(
    fdit_ideogram46_t* e,
    const float* llm_features_f32, int32_t num_txt,
    const float* ref_tokens_f32,   int32_t num_ref,
    const int32_t* ref_grids_hw,   int32_t num_ref_images,
    cudaStream_t stream);

/* One velocity forward pass over the packed sequence L = num_txt + num_ref + num_img.
 * z_img_f32: host [num_img, 128] F32 noisy image tokens (row-major patchified latents).
 * out_v_f32: host [num_img, 128] F32 velocity on the OUTPUT IMAGE tokens only.
 * grid_h/grid_w describe the output image token grid (num_img == grid_h*grid_w). */
FDIT_API int32_t fdit_ideogram46_forward_f32(
    fdit_ideogram46_t* e,
    const float* z_img_f32, int32_t grid_h, int32_t grid_w,
    float t,
    float* out_v_f32,
    cudaStream_t stream);

/* Full V4_6_TURBO_12 Euler sampling loop (default 12 CFG-free steps). Builds the schedule via
 * fdit_ideogram46_build_schedule_f32(width, height, steps, mu, std, alpha), seeds z from a
 * seeded Gaussian when z_init_f32 == NULL (host [num_img, 128]), integrates k = steps..1 with
 * z += v * (t_raw[k-1] - t_raw[k]), and writes the final x_0 to out_z_f32 (may alias z_init). */
FDIT_API int32_t fdit_ideogram46_sample_f32(
    fdit_ideogram46_t* e,
    const float* z_init_f32, int32_t grid_h, int32_t grid_w,
    uint32_t seed,
    float* out_z_f32,
    cudaStream_t stream);

/* Extended V4_6_TURBO_12 sampling loop with explicit 1-NFE/step sampler selection
 * (FDIT_IDO46_SAMPLER_AUTO / FDIT_IDO46_SAMPLER_EULER / FDIT_IDO46_SAMPLER_AB2).
 * When AB2 is active, step k == steps uses exact Euler z += dt_k * v_k, steps 1 < k < steps
 * apply damped 2nd-order multistep v_eff = (1 + 0.5*damp*r)*v_k - (0.5*damp*r)*v_prev
 * (damp = 0.65, r = clamp(dt_k / dt_prev, 0.0, 1.5)), and the final tiny step k == 1 resets
 * to pure Euler so zero ringing ever occurs. */
FDIT_API int32_t fdit_ideogram46_sample_ex_f32(
    fdit_ideogram46_t* e,
    const float* z_init_f32, int32_t grid_h, int32_t grid_w,
    uint32_t seed,
    int32_t sampler_mode,
    float* out_z_f32,
    cudaStream_t stream);

/* Exact diff_snapback semantics in clean C++17 (zero OpenCV): mean abs diff over RGB ->
 * separable Gaussian blur (sigma=blur_sigma) -> threshold (d >= change_thr) -> smoothstep
 * feather over an exact O(N) Felzenszwalb-Huttenlocher L2 Euclidean distance transform of
 * the complement -> optional ring CIE-Lab mean shade shift -> blend dst = ref*(1-a)+out*a.
 * All images are width*height*3 bytes RGB8; dst_rgb8 may alias out_rgb8 or ref_rgb8. */
FDIT_API int32_t fdit_ideogram46_snapback_rgb8(
    const uint8_t* out_rgb8, const uint8_t* ref_rgb8,
    int32_t width, int32_t height,
    float change_thr, float blur_sigma, float feather_px, int32_t shade_match,
    uint8_t* dst_rgb8);

/* Full official diff_snapback semantics including optional binary/greyscale mask_u8 (width*height,
 * unioned into core via mask_u8[i] > 127, NULL if unused) and optional change_ref_rgb8
 * (width*height*3 RGB8 reference used for |out - change_ref| diff detection while restoring and
 * CIE-Lab ring shade-matching against ref_rgb8; NULL defaults to ref_rgb8). */
FDIT_API int32_t fdit_ideogram46_snapback_ex_rgb8(
    const uint8_t* out_rgb8, const uint8_t* ref_rgb8,
    const uint8_t* mask_u8, const uint8_t* change_ref_rgb8,
    int32_t width, int32_t height,
    float change_thr, float blur_sigma, float feather_px, int32_t shade_match,
    uint8_t* dst_rgb8);

/* Copy engine stats into `out_stats` (NULL-safe). Returns FDIT_IDO46_OK or FDIT_IDO46_ERR_ARG. */
FDIT_API int32_t fdit_ideogram46_get_stats(const fdit_ideogram46_t* e, FditIdeogram46Stats* out_stats);

#ifdef __cplusplus
}
#endif

#endif /* FDIT_IDEOGRAM46_H */