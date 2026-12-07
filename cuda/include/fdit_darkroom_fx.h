/*
 * Copyright 2026 Ferrite-DiT Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Phase S1-a: Fused Linear Darkroom Post-FX + Zero-Dep 16-Bit OpenEXR +
 *             Adobe .cube 3D LUT (Tetrahedral) + Spectral Anti-Plastic Rubric.
 *
 * Portable Windows (MSVC /W4, clang-cl .dll) + Linux (GCC/Clang .so) C ABI.
 * Targets Ampere (sm_86), Ada (sm_89), and Blackwell (sm_120).
 * Zero Python, zero OpenCV, zero OpenEXR SDK / zlib dependencies.
 * All GPU entry points use caller-provided workspace or strip execution ->
 * zero hidden allocations per frame, deterministic across strip boundaries,
 * and CUDA Graph capture-safe.
 */
#ifndef FDIT_DARKROOM_FX_H
#define FDIT_DARKROOM_FX_H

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

/* ---- Built-in Spectrally Calibrated Film Stocks ---- */
typedef enum fdit_film_stock {
    FDIT_STOCK_AGX_NEUTRAL  = 0, /* Neutral AgX-style highlight desaturation & soft roll-off */
    FDIT_STOCK_PORTRA_400   = 1, /* Warm luminous portrait negative, pastel skin tones */
    FDIT_STOCK_VISION3_250D = 2, /* Daylight cinema negative, balanced foliage & skin */
    FDIT_STOCK_VISION3_500T = 3, /* Tungsten cinema negative, cool teal shadows / amber highs */
    FDIT_STOCK_PROVIA_100F  = 4, /* Daylight slide transparency, crisp S-curve & vivid colors */
    FDIT_STOCK_TRIX_400     = 5, /* Panchromatic B&W silver-gelatin negative */
    FDIT_STOCK_COUNT        = 6
} fdit_film_stock_t;

/* ---- Adobe .cube 3D LUT Handle ---- */
typedef struct fdit_lut3d {
    int32_t size;          /* N for N^3 table (e.g. 17, 33, 65; valid 2..129) */
    float   domain_min[3]; /* Input domain minimum (default 0, 0, 0) */
    float   domain_max[3]; /* Input domain maximum (default 1, 1, 1) */
    float*  host_rgba;     /* Host packed float4 [N^3 * 4] (r,g,b,0), R fastest */
    float*  dev_rgba;      /* Optional GPU copy (uploaded via fdit_lut3d_upload) */
} fdit_lut3d_t;

/* ---- Darkroom Post-FX Parameters ---- */
typedef struct fdit_darkroom_params {
    /* Primary Studio sliders (informational; mapped via fdit_darkroom_params_from_studio) */
    float texture;            /* [0, 1] master texture/grain slider */
    float atmosphere;         /* [0, 1] master Pro-Mist bloom + halation slider */
    float film_grade;         /* [0, 1] film stock matrix + curve blend strength */

    /* 3-Band Oklab Linear Frequency Separation */
    float high_boost;         /* [-0.5, 1.5] 1-3 px micro-pores/hair/fabric delta gain (0 = 1.0x) */
    float mid_atten;          /* [-0.5, 0.8] 4-16 px blotchiness attenuation (0 = untouched, >0 calmer) */
    float mid_chroma_atten;   /* [0, 0.8]    4-16 px Oklab (a,b) chroma blotch attenuation */

    /* Fitzpatrick I-VI Safe Weber-Bounded Oklab L-Only CMOS Grain */
    float    grain_strength;  /* sigma0 in Oklab L (0 = off; typical 0.004..0.016) */
    float    grain_softness;  /* [0, 1] mild 5-tap emulsion correlation (unit variance preserved) */
    uint32_t grain_seed;      /* Deterministic counter-based RNG seed */

    /* Linear-Light Optical Effects (applied strictly BEFORE tone-mapping!) */
    float bloom_strength;     /* [0, 1.5] Black Pro-Mist highlight bloom intensity */
    float bloom_threshold;    /* Linear luminance knee center (typical 0.72) */
    float bloom_knee;         /* Soft-knee half-width (typical 0.25) */
    float halation_strength;  /* [0, 1.5] Red-layer spectral emulsion halation intensity */
    float halation_threshold; /* Linear luminance threshold for halation (typical 0.80) */

    /* Film Stock & Optional 3D LUT (applied in sRGB when output_is_srgb=1, linear when 0) */
    int32_t             film_stock;   /* fdit_film_stock_t (0..5) */
    const fdit_lut3d_t* lut;          /* Optional GPU-uploaded 3D LUT (NULL = none) */
    float               lut_strength; /* [0, 1] blend weight for 3D LUT */

    /* Color Space & Striping */
    int32_t input_is_srgb;    /* 1 = decode sRGB->Linear on input; 0 = already Linear */
    int32_t output_is_srgb;   /* 1 = encode Linear->sRGB on output; 0 = output Linear (EXR) */
    int32_t clamp_output;     /* 1 = clamp output to [0, 1]; 0 = preserve HDR highlights */
    int32_t strip_halo_rows;  /* Overlap halo for strip mode (default 112, >= 96 for hl16 bloom) */
} fdit_darkroom_params_t;

/* Default calibrated params (AgX Neutral, texture=0.35, atmosphere=0.30, film_grade=0.35, linear I/O). */
FDIT_API fdit_darkroom_params_t fdit_darkroom_default_params(void);

/* Exact identity passthrough params (max_err < 1e-4; exact 0.0 when I/O transfer matches). */
FDIT_API fdit_darkroom_params_t fdit_darkroom_identity_params(void);

/* Map the 3 primary Studio sliders + stock enum to calibrated advanced parameters. */
FDIT_API fdit_darkroom_params_t fdit_darkroom_params_from_studio(
    float texture,
    float atmosphere,
    float film_grade,
    fdit_film_stock_t stock);

/* Minimum GPU workspace size in bytes required for a frame/strip of size [height, width].
 * Returns 0 on invalid dims (width <= 0 || height <= 0). */
FDIT_API size_t fdit_darkroom_ws_bytes(int32_t width, int32_t height);

/* Full-frame / sub-strip GPU Darkroom Post-FX on interleaved FP32 RGB [height, width, 3].
 *   mask_f32        : optional [height, width] FP32 weights in [0, 1] (NULL = uniform 1.0).
 *                     bokeh=0.0 pixels are left completely untouched by freq-sep & grain.
 *   workspace       : GPU buffer of >= fdit_darkroom_ws_bytes(width, height) bytes (16-B aligned).
 *   y_global_offset : global Y coordinate of row 0 (for bit-exact grain across row strips!).
 *   out_y_start     : first row inside [0, height) to write to out_rgb (0 for full frame).
 *   out_y_count     : number of rows to write to out_rgb (height for full frame; out_rgb has
 *                     shape [out_y_count, width, 3]).
 * Supports safe in-place in_rgb == out_rgb ONLY when out_y_start == 0 && out_y_count == height. */
FDIT_API cudaError_t fdit_darkroom_apply_f32(
    const float*                  in_rgb,
    float*                        out_rgb,
    const float*                  mask_f32,
    int32_t                       width,
    int32_t                       height,
    int32_t                       y_global_offset,
    int32_t                       out_y_start,
    int32_t                       out_y_count,
    const fdit_darkroom_params_t* params,
    void*                         workspace,
    size_t                        workspace_bytes,
    cudaStream_t                  stream);

/* Same as fdit_darkroom_apply_f32 for interleaved IEEE-754 FP16 (uint16_t / __half) RGB. */
FDIT_API cudaError_t fdit_darkroom_apply_f16(
    const uint16_t*               in_rgb_f16,
    uint16_t*                     out_rgb_f16,
    const float*                  mask_f32,
    int32_t                       width,
    int32_t                       height,
    int32_t                       y_global_offset,
    int32_t                       out_y_start,
    int32_t                       out_y_count,
    const fdit_darkroom_params_t* params,
    void*                         workspace,
    size_t                        workspace_bytes,
    cudaStream_t                  stream);

/* Host-to-host overlapped row-strip driver for 8K (7680x4320) / 8K^2 (8192x8192) images.
 * Keeps peak GPU VRAM strictly bounded (< 150 MiB for 8K FP32 with strip_rows=320,
 * < 90 MiB for 8K FP16). Returns peak GPU bytes allocated in *out_peak_vram_bytes if non-NULL.
 * All temporary device buffers are freed before return (0 B VRAM leak). */
FDIT_API cudaError_t fdit_darkroom_process_host_striped_f32(
    const float*                  host_in_rgb,
    float*                        host_out_rgb,
    const float*                  host_mask_f32,
    int32_t                       width,
    int32_t                       height,
    int32_t                       strip_rows,
    const fdit_darkroom_params_t* params,
    size_t*                       out_peak_vram_bytes,
    cudaStream_t                  stream);

FDIT_API cudaError_t fdit_darkroom_process_host_striped_f16(
    const uint16_t*               host_in_rgb_f16,
    uint16_t*                     host_out_rgb_f16,
    const float*                  host_mask_f32,
    int32_t                       width,
    int32_t                       height,
    int32_t                       strip_rows,
    const fdit_darkroom_params_t* params,
    size_t*                       out_peak_vram_bytes,
    cudaStream_t                  stream);

/* ---- Adobe .cube 3D LUT API ---- */
/* Parse a .cube 3D LUT file (LUT_3D_SIZE 2..129, e.g. 17/33/65, DOMAIN_MIN/MAX, # comments). */
FDIT_API int32_t fdit_lut3d_load_cube(const char* path, fdit_lut3d_t* out_lut);

/* Upload host_rgba table to GPU (dev_rgba). */
FDIT_API cudaError_t fdit_lut3d_upload(fdit_lut3d_t* lut, cudaStream_t stream);

/* Free both host and GPU allocations and zero the struct. Safe on zero-init struct. */
FDIT_API void fdit_lut3d_free(fdit_lut3d_t* lut);

/* Standalone GPU tetrahedral 3D LUT pass on interleaved FP32 RGB [height, width, 3]. */
FDIT_API cudaError_t fdit_lut3d_apply_f32(
    const float*        in_rgb,
    float*              out_rgb,
    int32_t             width,
    int32_t             height,
    const fdit_lut3d_t* lut,
    float               strength,
    cudaStream_t        stream);

/* ---- Zero-Dependency 16-Bit Half OpenEXR v2 Scanline Writer & Verifier ---- */
/* IEEE-754 binary32 <-> binary16 (round-to-nearest-even) portable CPU helpers. */
FDIT_API uint16_t fdit_f32_to_f16_bits(float v);
FDIT_API float    fdit_f16_bits_to_f32(uint16_t h);

/* Write complete single-part scanline OpenEXR v2 (NO_COMPRESSION, HALF B/G/R).
 * rgb_f16 is interleaved [height, width, 3] in R, G, B order (converted to planar B, G, R).
 * Returns 0 on success, negative error code on failure. */
FDIT_API int32_t fdit_exr_write_f16(
    const char*     path,
    const uint16_t* rgb_f16,
    int32_t         width,
    int32_t         height);

/* Convenience wrapper converting interleaved FP32 RGB [height, width, 3] -> HALF EXR row-by-row. */
FDIT_API int32_t fdit_exr_write_f32_as_f16(
    const char*  path,
    const float* rgb_f32,
    int32_t      width,
    int32_t      height);

/* Opaque streaming OpenEXR v2 scanline writer (handles 8K / 8K^2 row-by-row with size_t). */
typedef struct fdit_exr_stream fdit_exr_stream_t;

FDIT_API fdit_exr_stream_t* fdit_exr_stream_open(
    const char* path,
    int32_t     width,
    int32_t     height);

/* Write `num_rows` contiguous interleaved HALF RGB rows (shape [num_rows, width, 3]). */
FDIT_API int32_t fdit_exr_stream_write_rows(
    fdit_exr_stream_t* st,
    const uint16_t*    rgb_f16,
    int32_t            num_rows);

/* Write `num_rows` contiguous interleaved FP32 RGB rows converted on-the-fly to HALF. */
FDIT_API int32_t fdit_exr_stream_write_rows_f32(
    fdit_exr_stream_t* st,
    const float*       rgb_f32,
    int32_t            num_rows);

/* Finalize & close stream. Fails with non-zero if written_rows != height. Frees handle. */
FDIT_API int32_t fdit_exr_stream_close(fdit_exr_stream_t* st);

/* Self-check OpenEXR v2 parser: validates magic (0x762f3101), version=2, alphabetical
 * B/G/R HALF chlist, NO_COMPRESSION, dataWindow/displayWindow, 64-bit offset table,
 * and reads interleaved RGB HALF pixels into caller buffer (if out_rgb_f16 != NULL,
 * must hold (size_t)width * height * 3 uint16_t elements). Returns 0 on success. */
FDIT_API int32_t fdit_exr_read_f16(
    const char* path,
    int32_t*    out_width,
    int32_t*    out_height,
    uint16_t*   out_rgb_f16,
    size_t      out_elems);

/* Spot-check OpenEXR header, full 64-bit offset table, and read one scanline `y` (for 8K/8K^2). */
FDIT_API int32_t fdit_exr_read_row_f16(
    const char* path,
    int32_t     y,
    int32_t*    out_width,
    int32_t*    out_height,
    uint16_t*   out_row_rgb_f16,
    size_t      out_row_elems);

/* ---- Automated Anti-Plastic Spectral & Color Quality Rubric ---- */
typedef struct fdit_rubric_result {
    double  src_psd_beta;        /* Source radial 1/f^beta log-log PSD slope */
    double  dst_psd_beta;        /* Output radial 1/f^beta log-log PSD slope (target [2.05, 2.30]) */
    double  skin_delta_e_mean;   /* Mean CIEDE2000 delta-E on skin_mask (target <= 2.5) */
    double  skin_delta_e_p95;    /* 95th-percentile CIEDE2000 delta-E on skin_mask */
    double  skin_oklab_de_mean;  /* Mean Oklab Euclidean delta-E * 100 (auxiliary metric) */
    double  mid_var_delta_pct;   /* 4-16 px Oklab L mid-band variance delta % (target <= +10%) */
    double  bokeh_var_delta_pct; /* High-freq Oklab L bokeh variance delta % (target <= +5%) */
    int32_t bokeh_mask_auto;     /* 1 if bokeh region was auto-detected (bokeh_mask == NULL) */
    int32_t pass_beta;           /* 1 if dst_psd_beta in [2.05, 2.30] */
    int32_t pass_delta_e;        /* 1 if skin_delta_e_mean <= 2.5 */
    int32_t pass_mid;            /* 1 if mid_var_delta_pct <= 10.0 */
    int32_t pass_bokeh;          /* 1 if bokeh_var_delta_pct <= 5.0 */
    int32_t pass_all;            /* 1 if all 4 Council gates pass */
} fdit_rubric_result_t;

/* Evaluate anti-plastic rubric on host interleaved FP32 RGB [height, width, 3].
 *   skin_mask  : optional [height, width] FP32 (>0.5 = skin; NULL = full frame).
 *   bokeh_mask : optional [height, width] FP32 (>0.5 = bokeh; NULL = auto smoothest 20%).
 *   is_srgb    : 1 if src/dst are sRGB-encoded [0,1]; 0 if already linear RGB.
 * Returns 0 on success, negative on invalid args. */
FDIT_API int32_t fdit_rubric_eval_rgb_f32(
    const float*          src_rgb_f32,
    const float*          dst_rgb_f32,
    const float*          skin_mask,
    const float*          bokeh_mask,
    int32_t               width,
    int32_t               height,
    int32_t               is_srgb,
    fdit_rubric_result_t* out_res);

#ifdef __cplusplus
}
#endif

#endif /* FDIT_DARKROOM_FX_H */
