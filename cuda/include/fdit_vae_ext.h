#ifndef FDIT_VAE_EXT_H
#define FDIT_VAE_EXT_H

/*
 * Ferrite-DiT Phase S0-b + 8K O(1) Streaming VAE Extension C ABI.
 *
 * Disjoint public header (keeps ferrite_dit_api.h & CMakeLists.txt untouched for
 * conflict-free merge with S0-a). Portable across Windows (MSVC / clang-cl .dll)
 * and Linux (GCC / Clang .so); zero <cuda_fp16.h> dependency in public prototypes.
 */
#include "ferrite_dit_api.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Bitmask flags describing output clamping / circular halo-wrap mode (informational / helpers). */
#define FDIT_VAE_FLAG_CLAMP_01     (1u << 0) /* clamp (v + 1) * 0.5 to [0, 1] */
#define FDIT_VAE_FLAG_UNCLAMPED    (1u << 1) /* preserve unclamped HDR linear (v + 1) * 0.5 for EXR */
#define FDIT_VAE_FLAG_CIRCULAR_X   (1u << 2) /* toroidal X wrap + uniform Hann ramps (seamless PBR) */
#define FDIT_VAE_FLAG_CIRCULAR_Y   (1u << 3) /* toroidal Y wrap + uniform Hann ramps (seamless PBR) */

/* Scanline emission callback for O(1) out-of-core row-strip streaming decode.
 * Invoked in strictly ascending contiguous row order covering [0, lat_h * 16) with no
 * gaps or overlaps. `rgb_f32` points to [num_rows, width, 3] HWC FP32 (borrowed buffer,
 * valid only for the duration of the callback). */
typedef void (*FditVaeEmitRowsFn)(
    int32_t y0,
    int32_t num_rows,
    int32_t width,
    const float* rgb_f32,
    void* user);

typedef struct FditFlux2VaeExtStats {
    double encode_load_ms;
    double encode_ms;
    double decode_ms;
    size_t enc_weights_vram_bytes;
    size_t peak_strip_host_bytes;
    int32_t tiles_x;
    int32_t tiles_y;
    int32_t circular_x;
    int32_t circular_y;
    int32_t encoder_loaded;
} FditFlux2VaeExtStats;

/* Optional explicit preload / unload of encoder weights (~69 MiB BF16).
 * fdit_flux2_vae_encode_* auto-loads lazily on first call from the safetensors path
 * passed to fdit_flux2_vae_create (leaving decode-only VRAM unchanged!).
 * Returns 0 on success, negative on error. */
FDIT_API int32_t fdit_flux2_vae_load_encoder(FditFlux2Vae* vae);
FDIT_API void    fdit_flux2_vae_unload_encoder(FditFlux2Vae* vae);

/* 1a. Native FLUX.2 VAE Encoder (FP32 HWC RGB -> NCHW [1, 128, img_h/16, img_w/16] BF16).
 *   - rgb_f32: [img_h, img_w, 3] HWC float32 (scaled via x*2-1; [0,1] or unclamped HDR).
 *   - img_h, img_w: positive multiples of 16 (up to 16384x16384; cosine-Hann tiled for 1K-8K+).
 *   - is_device_in / is_device_out: 0 = host pointer, != 0 = CUDA device pointer.
 *   - tile_latent <= 0 defaults to 64 (1024px tile); overlap_latent < 0 defaults to 12 (192px).
 *   - sync_groupnorm: 0 = per-tile GN (matches ComfyUI encode_tiled), != 0 = strided proxy GN sync.
 *   - circular_x / circular_y: != 0 enables toroidal halo-wrap padding for seamless PBR encoding.
 *   - Exact FLUX.2 math: encoder.* -> quant_conv -> posterior.mode() (ch 0..31) -> 2x2 patchify
 *     [128, H/16, W/16] -> BatchNorm (z - running_mean) / sqrt(running_var + 1e-4).
 *   - Returns 0 on success, negative on error. */
FDIT_API int32_t fdit_flux2_vae_encode_f32(
    FditFlux2Vae* vae,
    const float* rgb_f32,
    int32_t is_device_in,
    int32_t img_h,
    int32_t img_w,
    int32_t tile_latent,
    int32_t overlap_latent,
    int32_t sync_groupnorm,
    float gn_blend_alpha,
    int32_t circular_x,
    int32_t circular_y,
    void* out_latent_bf16,
    int32_t is_device_out,
    cudaStream_t stream);

/* 1b. Native FLUX.2 VAE Encoder (uint8 HWC RGB [0..255] -> NCHW [1, 128, img_h/16, img_w/16] BF16). */
FDIT_API int32_t fdit_flux2_vae_encode_u8(
    FditFlux2Vae* vae,
    const uint8_t* rgb_u8,
    int32_t is_device_in,
    int32_t img_h,
    int32_t img_w,
    int32_t tile_latent,
    int32_t overlap_latent,
    int32_t sync_groupnorm,
    float gn_blend_alpha,
    int32_t circular_x,
    int32_t circular_y,
    void* out_latent_bf16,
    int32_t is_device_out,
    cudaStream_t stream);

/* 2. Zero-overhead FP16 Linear Hann Decoder Export:
 *    [1, 128, lat_h, lat_w] BF16 -> [lat_h*16, lat_w*16, 3] HWC IEEE-754 FP16 (uint16_t bits) on host.
 *    clamp_01: != 0 clamps (v + 1) * 0.5 to [0, 1]; 0 preserves unclamped linear HDR range for EXR.
 *    circular_x / circular_y: != 0 enables toroidal halo-wrap + uniform 4-edge Hann ramps.
 *    Returns 0 on success, negative on error. */
FDIT_API int32_t fdit_flux2_vae_decode_hann_f16(
    FditFlux2Vae* vae,
    const void* latent_bf16,
    int32_t is_device_ptr,
    int32_t lat_h,
    int32_t lat_w,
    int32_t tile_latent,
    int32_t overlap_latent,
    int32_t sync_groupnorm,
    float gn_blend_alpha,
    int32_t clamp_01,
    int32_t circular_x,
    int32_t circular_y,
    uint16_t* out_rgb16_host,
    cudaStream_t stream);

/* 3. O(1) Constant-VRAM Out-of-Core Row-Strip Streaming Decode (up to 32768x32768; lat_h/lat_w <= 2048):
 *    Keeps only 1 active tile-row band in FP32 Hann host RAM (plus 1 seam band when circular_y != 0)
 *    and invokes emit_rows(y0, num_rows, out_w, rgb_f32, user) as each finalized band retires.
 *    Preserves --vae-sync-gn 1 global GroupNorm stats across all tiles and is 0-ULP bit-exact
 *    with full-canvas FP32 Hann decode. All canvas/pixel offsets use size_t / int64_t.
 *    Returns 0 on success, negative on error. */
FDIT_API int32_t fdit_flux2_vae_decode_strip_stream(
    FditFlux2Vae* vae,
    const void* latent_bf16,
    int32_t is_device_ptr,
    int32_t lat_h,
    int32_t lat_w,
    int32_t tile_latent,
    int32_t overlap_latent,
    int32_t sync_groupnorm,
    float gn_blend_alpha,
    int32_t clamp_01,
    int32_t circular_x,
    int32_t circular_y,
    FditVaeEmitRowsFn emit_rows,
    void* user,
    cudaStream_t stream);

/* 4. Circular-aware RGB8 Hann decode entry point (bit-exact with fdit_flux2_vae_decode_hann_rgb8
 *    when circular_x == 0 && circular_y == 0). Returns 0 on success, negative on error. */
FDIT_API int32_t fdit_flux2_vae_decode_hann_rgb8_ext(
    FditFlux2Vae* vae,
    const void* latent_bf16,
    int32_t is_device_ptr,
    int32_t lat_h,
    int32_t lat_w,
    int32_t tile_latent,
    int32_t overlap_latent,
    int32_t sync_groupnorm,
    float gn_blend_alpha,
    int32_t circular_x,
    int32_t circular_y,
    uint8_t* out_rgb8_host,
    cudaStream_t stream);

FDIT_API int32_t fdit_flux2_vae_get_ext_stats(const FditFlux2Vae* vae, FditFlux2VaeExtStats* out_stats);

#ifdef __cplusplus
}
#endif

#endif /* FDIT_VAE_EXT_H */
