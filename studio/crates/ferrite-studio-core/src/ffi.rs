//! Exact 1:1 C ABI bindings and dynamic `libloading` loader for `ferrite_dit.dll` / `libferrite_dit.so`.
//!
//! Headers mirrored verbatim:
//! - `cuda/include/ferrite_dit_api.h` (core DiT, VAE & `fdit_qwen3_te_*`)
//! - `cuda/include/fdit_vae_ext.h` (8 exports: encoder, `hann_f16`, `strip_stream`, `hann_rgb8_ext`)
//! - `cuda/include/fdit_darkroom_fx.h` (23 exports: 3-slider Darkroom Post-FX, 6 stocks, `.cube`, OpenEXR v2, rubric)
//! - `cuda/include/fdit_lora_fold.h` (4 exports: `options_default`, `parse_spec`, `dry_run`, `fold_convrot`)
//! - `cuda/include/fdit_optical_v4.h` (19 exports: V4.1/V4.2 3D-Pop optical chain, VAE firefly despiker, TPDF dither, SeedVR2 optical knobs, optical rubric)
//! - `cuda/include/fdit_samplers.h` (19 exports: unified RF samplers, FP64 schedulers, CFG-Zero*/APG/FreSca guidance, Philox white/pink noise init)
//! - `cuda/include/fdit_edit_ops.h` (15 exports: FLUX.3 `image_cond`, ROI planner, outpaint pad modes, E1-v2b 5-stage seamless optical composer, seam rubric)
//! - `cuda/include/fdit_alpha_decoder.h` (16 exports: AlphaAnything RGBA decoder, E1-c Germer MLFE v2 foreground unmixing, He Guided Filter refine, RGBA packers)
//! - `cuda/include/fdit_optical_latents.h` (6 Wave 2-D exports: zero-pollution `FditFlux3Engine` ConceptAttention probe wiring)
//! - `cuda/include/fdit_depth.h` (6 exports: MoGe-2 metric depth/normal engine + physical linear-light optical bokeh)
//! - `cuda/include/fdit_ben3.h` (4 exports: PramaLLC/BEN3 DINOv3 ViT-B/16 + DPT multi-hypothesis matting)
//! - `cuda/include/fdit_helmlab.h` (7 exports: Helmlab 2026 Spec Rev 1 FP64 metric/gen transforms, ΔE map, GenSpace grading)
//! - `cuda/include/fdit_pore_graft.h` (4 exports: pore-graft default config/workspace bytes/RGB grafting + COFb OKLCH mix)
//! - `cuda/include/fdit_halo_3d.h` (2 exports: physical 3D-occluded smooth optical angel-halo renderer + default config; 279 through Wave FD-W16a)
//! - `cuda/include/fdit_vision3_grain.h` (Wave FD-W16c FM-39: zero-workspace fused Vision3 film grain, +2 exports)
//! - `cuda/include/fdit_crystal_grade.h` (Wave FD-W17a: crystal-clear full-range luxury grade, +2 exports)
//! - `cuda/include/fdit_vision_metrics.h` (Wave FD-W17c: vision-to-math telemetry inspector, +2 exports)
//! - `cuda/include/fdit_mask_bank.h` (Wave FD-W18a: luminosity masks / color qualifier / mask algebra / masked grade, +5 exports)
//! - `cuda/include/fdit_spatial_lut.h` (Wave FD-W18c: mask-blended spatial tetrahedral 3D LUT, +2 exports)
//! - `cuda/include/fdit_optical_fingerprint.h` (Wave FD-W16b: signed CoC / disparity optical fingerprint estimator, +2 exports)
//! - `cuda/include/fdit_mask_feather.h` (Wave FD-W18d: edge-aware guided mask feathering / refinement, +3 exports)
//! - `cuda/include/fdit_editorial_grade.h` (Wave FD-W18f: multi-mask editorial grade over HWC FP32 RGB, +2 exports; 299 total)
//!
//! Optional extension groups are resolved individually via capability flags (`EngineCapabilities`),
//! so partial DLL builds degrade gracefully without crashing.

#![allow(clippy::too_many_arguments)]

use std::env;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::{Path, PathBuf};

use libloading::Library;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// CUDA runtime status code (`cudaError_t`, 0 == `cudaSuccess`).
pub type CudaError = c_int;
/// Opaque CUDA stream handle (`cudaStream_t`, NULL == default stream).
pub type CudaStream = *mut c_void;

// ---- Constants from ferrite_dit_api.h ----
pub const FDIT_ARCH_FLUX2: i32 = 2;
pub const FDIT_ARCH_FLUX3: i32 = 3;

pub const FDIT_ATTN_BF16_FA2: i32 = 0;
pub const FDIT_ATTN_SAGE_INT8: i32 = 1;
pub const FDIT_ATTN_SAGE_INT8_SOL: i32 = 2;
pub const FDIT_ATTN_SAGE_INT8_SPARGE: i32 = 3;

pub const FDIT_TE_MODE_AUTO: i32 = 0;
pub const FDIT_TE_MODE_RESIDENT: i32 = 1;
pub const FDIT_TE_MODE_STREAM: i32 = 2;

pub const FDIT_TE_DTYPE_BF16: i32 = 0;
pub const FDIT_TE_DTYPE_FP16: i32 = 1;
pub const FDIT_TE_DTYPE_FP8: i32 = 2;
pub const FDIT_TE_DTYPE_NVFP4: i32 = 3;
pub const FDIT_TE_DTYPE_INT8: i32 = 4;
pub const FDIT_TE_DTYPE_W4A8: i32 = 5;

// ---- Constants from fdit_vae_ext.h ----
pub const FDIT_VAE_FLAG_CLAMP_01: u32 = 1 << 0;
pub const FDIT_VAE_FLAG_UNCLAMPED: u32 = 1 << 1;
pub const FDIT_VAE_FLAG_CIRCULAR_X: u32 = 1 << 2;
pub const FDIT_VAE_FLAG_CIRCULAR_Y: u32 = 1 << 3;

// ---- Constants from fdit_darkroom_fx.h ----
pub const FDIT_STOCK_AGX_NEUTRAL: i32 = 0;
pub const FDIT_STOCK_PORTRA_400: i32 = 1;
pub const FDIT_STOCK_VISION3_250D: i32 = 2;
pub const FDIT_STOCK_VISION3_500T: i32 = 3;
pub const FDIT_STOCK_PROVIA_100F: i32 = 4;
pub const FDIT_STOCK_TRIX_400: i32 = 5;
pub const FDIT_STOCK_COUNT: i32 = 6;

// ---- Constants from fdit_lora_fold.h ----
pub const FDIT_LORA_ROUND_RTN: i32 = 0;
pub const FDIT_LORA_ROUND_STOCHASTIC: i32 = 1;

pub const FDIT_LORA_OK: i32 = 0;
pub const FDIT_LORA_ERR_INVALID_ARG: i32 = -1;
pub const FDIT_LORA_ERR_IO: i32 = -2;
pub const FDIT_LORA_ERR_PARSE: i32 = -3;
pub const FDIT_LORA_ERR_UNMAPPED: i32 = -4;
pub const FDIT_LORA_ERR_SHAPE: i32 = -5;
pub const FDIT_LORA_ERR_CUDA: i32 = -6;
pub const FDIT_LORA_ERR_OOM: i32 = -7;

// ---- Constants from fdit_optical_v4.h ----
pub const FDIT_OPT_OK: i32 = 0;
pub const FDIT_OPT_ERR_ARG: i32 = -1;
pub const FDIT_OPT_ERR_CUDA: i32 = -2;
pub const FDIT_OPT_ERR_OOM: i32 = -3;
pub const FDIT_OPT_ERR_INTERNAL: i32 = -4;

pub const FDIT_DESPIKE_ISOLATED_8N: i32 = 0;
pub const FDIT_DESPIKE_STAGE0_V4: i32 = 1;

pub const FDIT_DITHER_TPDF_PHILOX: i32 = 0;
pub const FDIT_DITHER_TPDF_IGN: i32 = 1;
pub const FDIT_DITHER_NONE: i32 = 2;

pub const FDIT_OPT_PRESET_V3_FAST: i32 = 0;
pub const FDIT_OPT_PRESET_V41_SUPERSAMPLE: i32 = 1;
pub const FDIT_OPT_PRESET_V42_BALANCED: i32 = 1;
pub const FDIT_OPT_PRESET_V42_LEICA_POP: i32 = 2;
pub const FDIT_OPT_PRESET_V41_LEGACY: i32 = 3;

pub const FDIT_SKIN_OFF: i32 = 0;
pub const FDIT_SKIN_AUTO_WB: i32 = 1;
pub const FDIT_SKIN_FACE_ROI: i32 = 2;

// ---- Constants from fdit_samplers.h ----
pub const FDIT_GUIDANCE_SCRATCH_BYTES: usize = 8192;

pub const FDIT_SAMPLER_EULER: i32 = 0;
pub const FDIT_SAMPLER_RES_2M: i32 = 1;
pub const FDIT_SAMPLER_RES_2S: i32 = 2;
pub const FDIT_SAMPLER_ER_SDE: i32 = 3;
pub const FDIT_SAMPLER_GRAD_EST: i32 = 4;
pub const FDIT_SAMPLER_DPMPP_2M: i32 = 5;
pub const FDIT_SAMPLER_HEUN_PP: i32 = 6;
pub const FDIT_SAMPLER_RES_3S: i32 = 7;

pub const FDIT_SCHED_FLUX2: i32 = 0;
pub const FDIT_SCHED_BETA57: i32 = 1;
pub const FDIT_SCHED_BETA: i32 = 2;
pub const FDIT_SCHED_BONG_TANGENT: i32 = 3;
pub const FDIT_SCHED_LINEAR_QUADRATIC: i32 = 4;
pub const FDIT_SCHED_KL_OPTIMAL: i32 = 5;
pub const FDIT_SCHED_GITS: i32 = 6;

/// Wave FD-W9 step-cache modes (`fdit_flux3_set_step_cache` `mode` arg).
pub const FDIT_STEP_CACHE_OFF: i32 = 0;
pub const FDIT_STEP_CACHE_TAYLOR_SEER: i32 = 1;
pub const FDIT_STEP_CACHE_MAG_CACHE: i32 = 2;

pub const FDIT_NOISE_WHITE: i32 = 0;
pub const FDIT_NOISE_PINK: i32 = 1;
pub const FDIT_NOISE_PYRAMID: i32 = 2;

// ---- Constants from fdit_edit_ops.h ----
pub const FDIT_OUTPAINT_PAD_MIRROR_BLUR: i32 = 0;
pub const FDIT_OUTPAINT_PAD_SOLID: i32 = 1;
pub const FDIT_OUTPAINT_PAD_EDGE_HOLD: i32 = 2;
pub const FDIT_OUTPAINT_PAD_GRAY_808080: i32 = 3;
pub const FDIT_OUTPAINT_PAD_HARMONIC: i32 = 4;

pub const FDIT_EDIT_BLEND_MULTIBAND: i32 = 0;
pub const FDIT_EDIT_BLEND_POISSON: i32 = 1;

// ---- Constants from fdit_edit_ops.h (E1-v2c Attentive Eraser) ----
pub const FDIT_ERASER_REF_OFF: i32 = 0;
pub const FDIT_ERASER_REF_AUTO_ALIGNED: i32 = 1;
pub const FDIT_ERASER_REF_FORCE_FIRST: i32 = 2;

// ---- Constants from fdit_optical_latents.h (Wave 2-C FK / FluxSpace) ----
pub const FDIT_FK_POTENTIAL_INSTANT: i32 = 0;
pub const FDIT_FK_POTENTIAL_DIFF: i32 = 1;
pub const FDIT_FK_POTENTIAL_MAX: i32 = 2;

pub const FDIT_FK_RESAMPLE_SYSTEMATIC: i32 = 0;
pub const FDIT_FK_RESAMPLE_ARGMAX: i32 = 1;
pub const FDIT_FK_RESAMPLE_MULTINOMIAL: i32 = 2;

pub const FDIT_FK_MAX_PARTICLES: i32 = 256;
pub const FDIT_FK_DEV_SCORE_FLOATS: i32 = 8;
pub const FDIT_FLUXSPACE_MAX_AXES: i32 = 16;

// ---- Constants from fdit_seedvr2.h ----
pub const FDIT_SVR2_OK: i32 = 0;
pub const FDIT_SVR2_ERR_ARG: i32 = -1;
pub const FDIT_SVR2_ERR_IO: i32 = -2;
pub const FDIT_SVR2_ERR_FORMAT: i32 = -3;
pub const FDIT_SVR2_ERR_CUDA: i32 = -4;
pub const FDIT_SVR2_ERR_OOM: i32 = -5;

pub const FDIT_SVR2_ARCH_3B: i32 = 1;
pub const FDIT_SVR2_ARCH_7B: i32 = 2;
pub const FDIT_SVR2_ARCH_7B_SHARED: i32 = 3;

pub const FDIT_SVR2_MODE_AUTO: i32 = 0;
pub const FDIT_SVR2_MODE_RESIDENT: i32 = 1;
pub const FDIT_SVR2_MODE_STREAM: i32 = 2;
pub const FDIT_SVR2_MODE_HYBRID: i32 = 3;

pub const FDIT_SVR2_ATTN_FA2: i32 = 0;
pub const FDIT_SVR2_ATTN_SAGE_INT8: i32 = 1;

pub const FDIT_SVR2_COLOR_NONE: i32 = 0;
pub const FDIT_SVR2_COLOR_WAVELET: i32 = 1;
pub const FDIT_SVR2_COLOR_ADAIN: i32 = 2;
pub const FDIT_SVR2_COLOR_LAB: i32 = 3;

pub const FDIT_SVR2_VAE_LOAD_ENC: i32 = 1;
pub const FDIT_SVR2_VAE_LOAD_DEC: i32 = 2;
pub const FDIT_SVR2_VAE_LOAD_BOTH: i32 = 3;

pub const FDIT_SVR2_VAE_SCALE: f32 = 0.9152;
pub const FDIT_SVR2_DEFAULT_T: f32 = 1000.0;

// ---- Constants from fdit_minimax_h3.h ----
pub const FDIT_H3_OK: i32 = 0;
pub const FDIT_H3_ERR_ARG: i32 = -1;
pub const FDIT_H3_ERR_IO: i32 = -2;
pub const FDIT_H3_ERR_FORMAT: i32 = -3;
pub const FDIT_H3_ERR_CUDA: i32 = -4;
pub const FDIT_H3_ERR_OOM: i32 = -5;
pub const FDIT_H3_ERR_INTERNAL: i32 = -6;

pub const FDIT_H3_MODE_AUTO: i32 = 0;
pub const FDIT_H3_MODE_RESIDENT: i32 = 1;
pub const FDIT_H3_MODE_STREAM: i32 = 2;
pub const FDIT_H3_MODE_HYBRID: i32 = 3;

pub const FDIT_H3_ATTN_SAGE_INT8: i32 = 0;
pub const FDIT_H3_ATTN_FA2: i32 = 1;

pub const FDIT_H3_LATENT_CH: i32 = 24;
pub const FDIT_H3_VAE_RATIO: i32 = 16;
pub const FDIT_H3_HIDDEN_DIM: i32 = 5376;
pub const FDIT_H3_TEXT_DIM: i32 = 5120;
pub const FDIT_H3_DEFAULT_PDD_STEPS: i32 = 6;
pub const FDIT_H3_MAX_PDD_STEPS: i32 = 16;
pub const FDIT_H3_VIS_COND_T: f32 = 0.999;

pub const FDIT_H3_TAG_VISUAL: i32 = 0;
pub const FDIT_H3_TAG_TEXT: i32 = 1;

// ---- Constants from fdit_zimage.h (Wave FD-W7a2) ----
pub const FDIT_ZI_OK: i32 = 0;
pub const FDIT_ZI_ERR_ARG: i32 = -1;
pub const FDIT_ZI_ERR_IO: i32 = -2;
pub const FDIT_ZI_ERR_FORMAT: i32 = -3;
pub const FDIT_ZI_ERR_CUDA: i32 = -4;
pub const FDIT_ZI_ERR_OOM: i32 = -5;

pub const FDIT_ZI_ATTN_FLASH_BF16: i32 = 0;
pub const FDIT_ZI_ATTN_SAGE_INT8: i32 = 1;
pub const FDIT_ZI_ATTN_SPARGE: i32 = 2;

/// RF sigma static shift default (Turbo `shift=3.0`).
pub const FDIT_ZI_DEFAULT_SHIFT: f32 = 3.0;
/// Default Turbo Euler steps (CFG-free).
pub const FDIT_ZI_DEFAULT_STEPS: i32 = 8;
/// Qwen3 TE caption feature width for Z-Image (`extract_layers=[35]`, `num_extract=1`).
pub const FDIT_ZI_CAP_FEAT_DIM: usize = 2560;

// ---- Constants from fdit_optical_latents.h (Wave 2-D ConceptAttention) ----
pub const FDIT_CONCEPT_MAX_CONCEPTS: i32 = 16;
pub const FDIT_CONCEPT_MODE_PROMPT_SPANS: i32 = 0;
pub const FDIT_CONCEPT_MODE_DETACHED: i32 = 1;
pub const FDIT_CONCEPT_MAX_DETACHED_TOK: i32 = 64;
pub const FDIT_CONCEPT_NORM_MEAN: i32 = 0;
pub const FDIT_CONCEPT_NORM_RAW_SUM: i32 = 1;
pub const FDIT_CONCEPT_NORM_MINMAX: i32 = 2;

// ---- Constants from fdit_depth.h (Wave FD-W10b) ----
pub const FDIT_DEPTH_OK: i32 = 0;
pub const FDIT_DEPTH_ERR_ARG: i32 = -1;
pub const FDIT_DEPTH_ERR_CUDA: i32 = -2;
pub const FDIT_DEPTH_ERR_LOAD: i32 = -3;
pub const FDIT_DEPTH_ERR_OOM: i32 = -4;
pub const FDIT_DEPTH_ERR_WS: i32 = -5;

// ---- Constants from fdit_ben3.h (Wave FD-W11b) ----
pub const FDIT_BEN3_OK: i32 = 0;
pub const FDIT_BEN3_ERR_ARG: i32 = -1;
pub const FDIT_BEN3_ERR_CUDA: i32 = -2;
pub const FDIT_BEN3_ERR_LOAD: i32 = -3;
pub const FDIT_BEN3_ERR_OOM: i32 = -4;

// ---- Opaque C handles ----
#[repr(C)]
pub struct FditFlux3Engine {
    _private: [u8; 0],
}

#[repr(C)]
pub struct FditFlux2Vae {
    _private: [u8; 0],
}

#[repr(C)]
pub struct FditQwen3Te {
    _private: [u8; 0],
}

#[repr(C)]
pub struct FditExrStream {
    _private: [u8; 0],
}

#[repr(C)]
pub struct FditSamplerState {
    _private: [u8; 0],
}

#[repr(C)]
pub struct FditAlphaDecoder {
    _private: [u8; 0],
}

#[repr(C)]
pub struct FditSeedVr2Vae {
    _private: [u8; 0],
}

#[repr(C)]
pub struct FditSeedVr2Dit {
    _private: [u8; 0],
}

#[repr(C)]
pub struct FditMinimaxH3Vae {
    _private: [u8; 0],
}

#[repr(C)]
pub struct FditMinimaxH3Dit {
    _private: [u8; 0],
}

#[repr(C)]
pub struct FditZImage {
    _private: [u8; 0],
}

#[repr(C)]
pub struct FditDepthMoge2 {
    _private: [u8; 0],
}

#[repr(C)]
pub struct FditBen3 {
    _private: [u8; 0],
}

/// Exact `FditSeedVr2UpscaleParams` (fdit_seedvr2.h): sequential zero-co-residency 1-step upscaler knobs.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FditSeedVr2UpscaleParams {
    pub target_width: i32,
    pub target_height: i32,
    pub seed: u64,
    pub noise_scale: f32,
    pub color_fix: i32,
    pub lab_lum_weight: f32,
    pub residency_mode: i32,
    pub hybrid_resident_blocks: i32,
    pub attn_mode: i32,
    pub vae_enc_tile_px: i32,
    pub vae_enc_overlap_px: i32,
    pub vae_dec_tile_lat: i32,
    pub vae_dec_overlap_lat: i32,
    pub mlp_chunk_tokens: i32,
    pub attn_chunk_tokens: i32,
}

impl Default for FditSeedVr2UpscaleParams {
    /// CPU mirror of `fdit_seedvr2_upscale_default_params` (seed=42, noise=1.0, WAVELET color fix,
    /// lab_lum_weight=0.8, AUTO residency, FA2 attention, 512/64 enc tiles, 64/8 dec tiles, 4096 chunks).
    fn default() -> Self {
        Self {
            target_width: 0,
            target_height: 0,
            seed: 42,
            noise_scale: 1.0,
            color_fix: FDIT_SVR2_COLOR_WAVELET,
            lab_lum_weight: 0.8,
            residency_mode: FDIT_SVR2_MODE_AUTO,
            hybrid_resident_blocks: 0,
            attn_mode: FDIT_SVR2_ATTN_FA2,
            vae_enc_tile_px: 512,
            vae_enc_overlap_px: 64,
            vae_dec_tile_lat: 64,
            vae_dec_overlap_lat: 8,
            mlp_chunk_tokens: 4096,
            attn_chunk_tokens: 4096,
        }
    }
}

/// Exact `FditSeedVr2UpscaleStats` (fdit_seedvr2.h): per-stage timing + peak VRAM + output geometry.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct FditSeedVr2UpscaleStats {
    pub resize_pad_ms: f64,
    pub vae_enc_load_ms: f64,
    pub vae_enc_ms: f64,
    pub dit_load_ms: f64,
    pub dit_forward_ms: f64,
    pub vae_dec_load_ms: f64,
    pub vae_dec_ms: f64,
    pub color_fix_ms: f64,
    pub total_ms: f64,
    pub peak_vram_enc_bytes: usize,
    pub peak_vram_dit_bytes: usize,
    pub peak_vram_dec_bytes: usize,
    pub peak_vram_overall_bytes: usize,
    pub out_width: i32,
    pub out_height: i32,
    pub pad_width: i32,
    pub pad_height: i32,
    pub dit_arch: i32,
    pub resident_blocks: i32,
    pub streamed_blocks: i32,
}

/// Exact `FditSeedVr2VaeStats` (fdit_seedvr2.h): collapsed 16-ch Causal VAE load/encode/decode stats.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct FditSeedVr2VaeStats {
    pub load_ms: f64,
    pub last_encode_ms: f64,
    pub last_decode_ms: f64,
    pub enc_weights_vram_bytes: usize,
    pub dec_weights_vram_bytes: usize,
    pub peak_scratch_vram_bytes: usize,
    pub last_tiles_x: i32,
    pub last_tiles_y: i32,
    pub loaded_flags: i32,
}

/// Exact `FditSeedVr2DitConfig` (fdit_seedvr2.h): 1-step NaDiT residency / attention / chunking knobs.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FditSeedVr2DitConfig {
    pub residency_mode: i32,
    pub hybrid_resident_blocks: i32,
    pub attn_mode: i32,
    pub mlp_chunk_tokens: i32,
    pub attn_chunk_tokens: i32,
    pub use_negative_cond: i32,
}

impl Default for FditSeedVr2DitConfig {
    /// CPU mirror of `fdit_seedvr2_dit_default_config` (AUTO residency, FA2 attention, 4096 chunks).
    fn default() -> Self {
        Self {
            residency_mode: FDIT_SVR2_MODE_AUTO,
            hybrid_resident_blocks: 0,
            attn_mode: FDIT_SVR2_ATTN_FA2,
            mlp_chunk_tokens: 4096,
            attn_chunk_tokens: 4096,
            use_negative_cond: 0,
        }
    }
}

/// Exact `FditSeedVr2DitStats` (fdit_seedvr2.h): NaDiT variant + layer/window accounting.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct FditSeedVr2DitStats {
    pub load_ms: f64,
    pub last_forward_ms: f64,
    pub weights_vram_bytes: usize,
    pub streamer_vram_bytes: usize,
    pub pinned_host_bytes: usize,
    pub scratch_vram_bytes: usize,
    pub arch: i32,
    pub vid_dim: i32,
    pub num_layers: i32,
    pub mm_layers: i32,
    pub num_heads: i32,
    pub head_dim: i32,
    pub mlp_hidden: i32,
    pub resident_blocks: i32,
    pub streamed_blocks: i32,
    pub last_num_windows_even: i32,
    pub last_num_windows_odd: i32,
    pub txt_len: i32,
}

/// Exact `FditMinimaxH3VaeConfig` (fdit_minimax_h3.h): 24-layer 2D ViT VAE decoder knobs.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FditMinimaxH3VaeConfig {
    pub residency_mode: i32,
    pub hybrid_resident_blocks: i32,
    pub tile_px: i32,
    pub tile_overlap_min_px: i32,
    pub tile_batch: i32,
}

impl Default for FditMinimaxH3VaeConfig {
    /// CPU mirror of `fdit_minimax_h3_vae_default_config` (AUTO residency, 256 px tiles, 64 px overlap, batch 4).
    fn default() -> Self {
        Self {
            residency_mode: FDIT_H3_MODE_AUTO,
            hybrid_resident_blocks: 0,
            tile_px: 256,
            tile_overlap_min_px: 64,
            tile_batch: 4,
        }
    }
}

/// Exact `FditMinimaxH3VaeStats` (fdit_minimax_h3.h): VAE load/decode timing + VRAM + tiling.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct FditMinimaxH3VaeStats {
    pub load_ms: f64,
    pub last_decode_ms: f64,
    pub weights_vram_bytes: usize,
    pub streamer_vram_bytes: usize,
    pub pinned_host_bytes: usize,
    pub peak_scratch_vram_bytes: usize,
    pub num_layers: i32,
    pub dim: i32,
    pub num_heads: i32,
    pub head_dim: i32,
    pub resident_blocks: i32,
    pub streamed_blocks: i32,
    pub last_tiles_x: i32,
    pub last_tiles_y: i32,
}

/// Exact `FditMinimaxH3RefImage` (fdit_minimax_h3.h): optional reference image latent for packed layout.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FditMinimaxH3RefImage {
    pub lat_nchw_f32_host: *const f32,
    pub lat_h: i32,
    pub lat_w: i32,
    pub cond_noise_aug: f32,
    pub seed: u64,
}

impl Default for FditMinimaxH3RefImage {
    fn default() -> Self {
        Self {
            lat_nchw_f32_host: std::ptr::null(),
            lat_h: 0,
            lat_w: 0,
            cond_noise_aug: 0.0,
            seed: 0,
        }
    }
}

/// Exact `FditMinimaxH3RefinerStats` (fdit_minimax_h3.h): 2-layer BF16 token refiner stats.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct FditMinimaxH3RefinerStats {
    pub load_ms: f64,
    pub forward_ms: f64,
    pub peak_vram_bytes: usize,
    pub num_layers: i32,
    pub streamed: i32,
}

/// Exact `FditMinimaxH3DitConfig` (fdit_minimax_h3.h): 50-layer W4A8 DiT residency / refiner knobs.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FditMinimaxH3DitConfig {
    pub residency_mode: i32,
    pub hybrid_resident_blocks: i32,
    pub attn_mode: i32,
    pub load_refiner: i32,
    pub refiner_stream: i32,
    pub mlp_chunk_tokens: i32,
}

impl Default for FditMinimaxH3DitConfig {
    /// CPU mirror of `fdit_minimax_h3_dit_default_config` (AUTO residency, SAGE_INT8 attention,
    /// DiT-only so all 50 layers fit resident in 16 GB, 2048-token MLP chunks).
    fn default() -> Self {
        Self {
            residency_mode: FDIT_H3_MODE_AUTO,
            hybrid_resident_blocks: 0,
            attn_mode: FDIT_H3_ATTN_SAGE_INT8,
            load_refiner: 0,
            refiner_stream: 0,
            mlp_chunk_tokens: 2048,
        }
    }
}

/// Exact `FditMinimaxH3DitStats` (fdit_minimax_h3.h): DiT geometry + PDD sigma schedule.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct FditMinimaxH3DitStats {
    pub load_ms: f64,
    pub last_forward_ms: f64,
    pub weights_vram_bytes: usize,
    pub refiner_vram_bytes: usize,
    pub streamer_vram_bytes: usize,
    pub pinned_host_bytes: usize,
    pub scratch_vram_bytes: usize,
    pub hidden_size: i32,
    pub num_layers: i32,
    pub num_heads: i32,
    pub head_dim: i32,
    pub ffn_hidden: i32,
    pub pdd_steps: i32,
    pub resident_blocks: i32,
    pub streamed_blocks: i32,
    pub refiner_loaded: i32,
    pub pdd_sigmas: [f32; FDIT_H3_MAX_PDD_STEPS as usize + 1],
}

/// Exact `FditMinimaxH3SampleParams` (fdit_minimax_h3.h): distilled PDD sampling knobs.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FditMinimaxH3SampleParams {
    pub num_steps: i32,
    pub cfg_scale: f32,
    pub seed: u64,
    pub custom_sigmas: *const f32,
}

impl Default for FditMinimaxH3SampleParams {
    /// CPU mirror of `fdit_minimax_h3_sample_default_params` (6 PDD steps, CFG=1.0, seed=42, auto sigmas).
    fn default() -> Self {
        Self {
            num_steps: FDIT_H3_DEFAULT_PDD_STEPS,
            cfg_scale: 1.0,
            seed: 42,
            custom_sigmas: std::ptr::null(),
        }
    }
}

/// Exact `FditMinimaxH3SampleStats` (fdit_minimax_h3.h): per-step PDD timing + VRAM + sigmas used.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct FditMinimaxH3SampleStats {
    pub total_ms: f64,
    pub step_ms: [f64; FDIT_H3_MAX_PDD_STEPS as usize],
    pub peak_vram_bytes: usize,
    pub steps_run: i32,
    pub sigmas_used: [f32; FDIT_H3_MAX_PDD_STEPS as usize + 1],
}

/// Exact `FditMinimaxH3E2EStats` (fdit_minimax_h3.h): sequential zero-co-residency end-to-end stats.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct FditMinimaxH3E2EStats {
    pub refiner_load_ms: f64,
    pub refiner_ms: f64,
    pub dit_load_ms: f64,
    pub dit_sample_ms: f64,
    pub vae_load_ms: f64,
    pub vae_decode_ms: f64,
    pub total_ms: f64,
    pub peak_vram_refiner_bytes: usize,
    pub peak_vram_dit_bytes: usize,
    pub peak_vram_vae_bytes: usize,
    pub peak_vram_overall_bytes: usize,
    pub out_width: i32,
    pub out_height: i32,
    pub resident_blocks: i32,
    pub streamed_blocks: i32,
    pub steps_run: i32,
}

/// Exact `FditZImageConfig` (fdit_zimage.h): Z-Image S3-DiT sampling knobs.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FditZImageConfig {
    pub shift: f32,
    pub steps: i32,
    pub cfg_scale: f32,
    pub attn_mode: i32,
    pub vae_path: *const std::ffi::c_char,
}

impl Default for FditZImageConfig {
    /// CPU mirror of `fdit_zimage_default_config` (shift=3.0, steps=8 Turbo CFG-free,
    /// cfg_scale=1.0, SAGE_INT8 attention, vae_path=NULL).
    fn default() -> Self {
        Self {
            shift: FDIT_ZI_DEFAULT_SHIFT,
            steps: FDIT_ZI_DEFAULT_STEPS,
            cfg_scale: 1.0,
            attn_mode: FDIT_ZI_ATTN_SAGE_INT8,
            vae_path: std::ptr::null(),
        }
    }
}

/// Exact `FditZImageStats` (fdit_zimage.h): engine timing + VRAM + geometry + variant stats.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct FditZImageStats {
    pub load_ms: f64,
    pub fwd_ms: f64,
    pub sample_ms: f64,
    pub decode_ms: f64,
    pub weights_vram_bytes: usize,
    pub scratch_vram_bytes: usize,
    pub fmt: i32,
    pub variant: i32,
    pub n_layers: i32,
    pub n_refiner_layers: i32,
    pub n_heads: i32,
    pub head_dim: i32,
    pub dim: i32,
    pub bf16_linears: i32,
    pub nvfp4_linears: i32,
    pub w4a8_linears: i32,
    pub int8_linears: i32,
    pub attn_mode: i32,
    pub native_nvfp4_hw: i32,
    pub is_loaded: i32,
}

/// Exact `FditAttentiveEraserConfig` (fdit_edit_ops.h): AAS+SS zero-pollution attention-logit biasing.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FditAttentiveEraserConfig {
    pub suppress_bias: f32,
    pub activate_bias: f32,
    pub ss_scale: f32,
    pub bg_to_fg_bias: f32,
    pub txt_suppress_bias: f32,
    pub suppress_ref: i32,
    pub mask_threshold: f32,
    pub t_min: f32,
    pub t_max: f32,
    pub layer_mask: u64,
    pub early_layer_mask: u64,
}

impl Default for FditAttentiveEraserConfig {
    /// CPU mirror of `fdit_eraser_default_config` (suppress=10.0, activate=1.0, ss=0.15,
    /// bg_to_fg=0.0, txt_suppress=0.0, AUTO_ALIGNED ref, threshold=0.0, t in [0.60, 1.0], auto masks).
    fn default() -> Self {
        Self {
            suppress_bias: 10.0,
            activate_bias: 1.0,
            ss_scale: 0.15,
            bg_to_fg_bias: 0.0,
            txt_suppress_bias: 0.0,
            suppress_ref: FDIT_ERASER_REF_AUTO_ALIGNED,
            mask_threshold: 0.0,
            t_min: 0.60,
            t_max: 1.0,
            layer_mask: 0,
            early_layer_mask: 0,
        }
    }
}

/// Exact `FditAttentiveEraserStats` (fdit_edit_ops.h): eraser binding / application accounting.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct FditAttentiveEraserStats {
    pub enabled: i32,
    pub active: i32,
    pub lat_h: i32,
    pub lat_w: i32,
    pub fg_tokens: i32,
    pub applied_steps: i32,
    pub applied_blocks: i32,
    pub ref_aligned_last: i32,
    pub effective_mask: u64,
    pub effective_early_mask: u64,
    pub extra_vram_bytes: usize,
}

/// Exact `FditFkConfig` (fdit_optical_latents.h): training-free early-step FK steering weights.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FditFkConfig {
    pub w_spec: f32,
    pub w_firefly: f32,
    pub w_struct: f32,
    pub w_dyn: f32,
    pub w_ext_reward: f32,
    pub spike_z_thr: f32,
    pub flat_var_weight: f32,
    pub target_log_r01: f32,
    pub target_log_r12: f32,
    pub dyn_span_scale: f32,
    pub lambda: f32,
    pub ess_threshold_frac: f32,
    pub potential_mode: i32,
    pub resample_mode: i32,
}

impl Default for FditFkConfig {
    /// CPU mirror of `fdit_fk_default_config` (0.30/0.25/0.25/0.20 weights, thr=4.5, lambda=2.0,
    /// ESS frac=0.70, INSTANT potential, SYSTEMATIC resampling).
    fn default() -> Self {
        Self {
            w_spec: 0.30,
            w_firefly: 0.25,
            w_struct: 0.25,
            w_dyn: 0.20,
            w_ext_reward: 0.0,
            spike_z_thr: 4.5,
            flat_var_weight: 1.0,
            target_log_r01: -0.35,
            target_log_r12: -0.35,
            dyn_span_scale: 2.5,
            lambda: 2.0,
            ess_threshold_frac: 0.70,
            potential_mode: FDIT_FK_POTENTIAL_INSTANT,
            resample_mode: FDIT_FK_RESAMPLE_SYSTEMATIC,
        }
    }
}

/// Exact `FditFkPotentials` (fdit_optical_latents.h): 4-potential + diagnostic score vector.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct FditFkPotentials {
    pub p_spec: f32,
    pub p_firefly: f32,
    pub p_struct: f32,
    pub p_dyn: f32,
    pub raw_weighted: f32,
    pub spike_mean: f32,
    pub dyn_span: f32,
    pub edge_entropy: f32,
}

/// Exact `FditLanPaintConfig` (fdit_samplers.h): LanPaint-RF inner OU / BiG / RePaint knobs.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FditLanPaintConfig {
    pub num_inner_steps: i32,
    pub step_size: f64,
    pub friction: f64,
    pub lambda: f64,
    pub beta: f64,
    pub sigma_min: f64,
    pub sigma_max: f64,
    pub noise_scale: f64,
    pub big_score_clip: f64,
}

impl Default for FditLanPaintConfig {
    /// CPU mirror of `fdit_lanpaint_default_config` (3 inner steps, h=0.20, G=15.0, lambda=5.0,
    /// beta=1.0, sigma in [0.20, 0.92], noise=1.0, clip=3.0).
    fn default() -> Self {
        Self {
            num_inner_steps: 3,
            step_size: 0.20,
            friction: 15.0,
            lambda: 5.0,
            beta: 1.0,
            sigma_min: 0.20,
            sigma_max: 0.92,
            noise_scale: 1.0,
            big_score_clip: 3.0,
        }
    }
}

/// Exact `FditLanPaintStepPlan` (fdit_samplers.h): FP64 planner output for one LanPaint-RF inner step.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct FditLanPaintStepPlan {
    pub sigma: f64,
    pub one_minus_sigma: f64,
    pub lambda_eff: f64,
    pub noise_scale: f64,
    pub big_dev_max: f64,
    pub phi00_x: f64,
    pub phi01_x: f64,
    pub phi10_x: f64,
    pub phi11_x: f64,
    pub l00_x: f64,
    pub l10_x: f64,
    pub l11_x: f64,
    pub phi00_y: f64,
    pub phi01_y: f64,
    pub phi10_y: f64,
    pub phi11_y: f64,
    pub l00_y: f64,
    pub l10_y: f64,
    pub l11_y: f64,
    pub active: i32,
    pub num_inner_steps: i32,
    pub lock_known_zero_ulp: i32,
}

// ---- Callback typedefs (Wave 2A) ----

/// Exact `FditSeedVr2RowCallback` (fdit_seedvr2.h): O(1) row-strip streaming decode callback.
pub type FditSeedVr2RowCallback = Option<
    unsafe extern "C" fn(
        y_start: i32,
        num_rows: i32,
        width: i32,
        row_f32_hwc: *const f32,
        user_ctx: *mut c_void,
    ) -> i32,
>;

/// Exact `FditMinimaxH3RowCallback` (fdit_minimax_h3.h): O(1) row-strip streaming decode callback.
pub type FditMinimaxH3RowCallback = Option<
    unsafe extern "C" fn(
        y_start: i32,
        num_rows: i32,
        width: i32,
        row_f32_hwc: *const f32,
        user_ctx: *mut c_void,
    ) -> i32,
>;

// ---- Callback typedefs ----
pub type FditAttnCallback = Option<
    unsafe extern "C" fn(
        qkv_bf16: *const c_void,
        out_bf16: *mut c_void,
        n: i32,
        num_heads: i32,
        stream: CudaStream,
        user_ctx: *mut c_void,
    ) -> CudaError,
>;

pub type FditVaeEmitRowsFn = Option<
    unsafe extern "C" fn(
        y0: i32,
        num_rows: i32,
        width: i32,
        rgb_f32: *const f32,
        user: *mut c_void,
    ),
>;

pub type FditLoraProgressCb =
    Option<unsafe extern "C" fn(done: c_int, total: c_int, key: *const c_char, user: *mut c_void)>;

// ---- Exact #[repr(C)] structs mirroring all 11 public headers ----

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct FditFlux3Stats {
    pub load_ms: f64,
    pub forward_ms: f64,
    pub preprocess_txt_ms: f64,
    pub weights_vram_bytes: usize,
    pub scratch_vram_bytes: usize,
    pub i8_layers: i32,
    pub w4a8_layers: i32,
    pub w6a8_layers: i32,
    pub bf16_layers: i32,
    pub hidden_size: i32,
    pub num_heads: i32,
    pub depth_early: i32,
    pub depth_single: i32,
    pub flow_map: i32,
    pub txt_in_dim: i32,
    pub arch: i32,
    pub nvfp4_layers: i32,
}

/// Wave FD-W9 step-cache stats (`FditStepCacheStats` in `ferrite_dit_api.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct FditStepCacheStats {
    pub mode: i32,
    pub interval: i32,
    pub warmup_steps: i32,
    pub mag_thresh: f32,
    pub applied: i64,
    pub bypassed: i64,
    pub ring_vram_bytes: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct FditFlux2VaeStats {
    pub load_ms: f64,
    pub decode_ms: f64,
    pub weights_vram_bytes: usize,
    pub scratch_vram_bytes: usize,
    pub tiles_x: i32,
    pub tiles_y: i32,
    pub tile_latent: i32,
    pub overlap_latent: i32,
    pub sync_groupnorm: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct FditQwen3TeInfo {
    pub vocab_size: i32,
    pub hidden_size: i32,
    pub num_layers_total: i32,
    pub num_layers_active: i32,
    pub q_heads: i32,
    pub kv_heads: i32,
    pub head_dim: i32,
    pub q_dim: i32,
    pub kv_dim: i32,
    pub intermediate_size: i32,
    pub has_qk_norm: i32,
    pub num_extract: i32,
    pub out_dim: i32,
    pub active_mode: i32,
    pub is_loaded: i32,
    pub embed_dtype: i32,
    pub embed_convrot: i32,
    pub nvfp4_linears: i32,
    pub fp8_linears: i32,
    pub bf16_linears: i32,
    pub fp16_linears: i32,
    pub int8_linears: i32,
    pub w4a8_linears: i32,
    pub native_nvfp4_hw: i32,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub weights_vram_bytes: usize,
    pub scratch_vram_bytes: usize,
    pub pinned_host_bytes: usize,
    pub load_ms: f64,
    pub encode_ms: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct FditFlux2VaeExtStats {
    pub encode_load_ms: f64,
    pub encode_ms: f64,
    pub decode_ms: f64,
    pub enc_weights_vram_bytes: usize,
    pub peak_strip_host_bytes: usize,
    pub tiles_x: i32,
    pub tiles_y: i32,
    pub circular_x: i32,
    pub circular_y: i32,
    pub encoder_loaded: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FditLut3d {
    pub size: i32,
    pub domain_min: [f32; 3],
    pub domain_max: [f32; 3],
    pub host_rgba: *mut f32,
    pub dev_rgba: *mut f32,
}

impl Default for FditLut3d {
    fn default() -> Self {
        Self {
            size: 0,
            domain_min: [0.0; 3],
            domain_max: [1.0; 3],
            host_rgba: std::ptr::null_mut(),
            dev_rgba: std::ptr::null_mut(),
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FditDarkroomParams {
    pub texture: f32,
    pub atmosphere: f32,
    pub film_grade: f32,
    pub high_boost: f32,
    pub mid_atten: f32,
    pub mid_chroma_atten: f32,
    pub grain_strength: f32,
    pub grain_softness: f32,
    pub grain_seed: u32,
    pub bloom_strength: f32,
    pub bloom_threshold: f32,
    pub bloom_knee: f32,
    pub halation_strength: f32,
    pub halation_threshold: f32,
    pub film_stock: i32,
    pub lut: *const FditLut3d,
    pub lut_strength: f32,
    pub input_is_srgb: i32,
    pub output_is_srgb: i32,
    pub clamp_output: i32,
    pub strip_halo_rows: i32,
}

impl Default for FditDarkroomParams {
    fn default() -> Self {
        Self::from_studio_cpu(0.35, 0.30, 0.35, FDIT_STOCK_AGX_NEUTRAL)
    }
}

impl FditDarkroomParams {
    /// Deterministic CPU fallback mirror of `fdit_darkroom_params_from_studio` when offline.
    pub fn from_studio_cpu(texture: f32, atmosphere: f32, film_grade: f32, stock: i32) -> Self {
        let t = if texture.is_finite() {
            texture.clamp(0.0, 1.0)
        } else {
            0.35
        };
        let a = if atmosphere.is_finite() {
            atmosphere.clamp(0.0, 1.0)
        } else {
            0.30
        };
        let g = if film_grade.is_finite() {
            film_grade.clamp(0.0, 1.0)
        } else {
            0.35
        };
        let s = stock.clamp(0, FDIT_STOCK_COUNT - 1);
        Self {
            texture: t,
            atmosphere: a,
            film_grade: g,
            high_boost: t * 0.55,
            mid_atten: t * 0.14,
            mid_chroma_atten: t * 0.18,
            grain_strength: t * 0.012,
            grain_softness: 0.25 + 0.25 * a,
            grain_seed: 0,
            bloom_strength: a * 0.42,
            bloom_threshold: 0.72,
            bloom_knee: 0.25,
            halation_strength: a * 0.28,
            halation_threshold: 0.80,
            film_stock: s,
            lut: std::ptr::null(),
            lut_strength: 0.0,
            input_is_srgb: 0,
            output_is_srgb: 1,
            clamp_output: 1,
            strip_halo_rows: 112,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct FditRubricResult {
    pub src_psd_beta: f64,
    pub dst_psd_beta: f64,
    pub skin_delta_e_mean: f64,
    pub skin_delta_e_p95: f64,
    pub skin_oklab_de_mean: f64,
    pub mid_var_delta_pct: f64,
    pub bokeh_var_delta_pct: f64,
    pub bokeh_mask_auto: i32,
    pub pass_beta: i32,
    pub pass_delta_e: i32,
    pub pass_mid: i32,
    pub pass_bokeh: i32,
    pub pass_all: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FditLoraFoldOptions {
    pub rounding_mode: i32,
    pub seed: u32,
    pub allow_unmapped: i32,
    pub verify_all_i8: i32,
    pub force_cpu: i32,
    pub num_threads: i32,
    pub max_tile_bytes: usize,
}

impl Default for FditLoraFoldOptions {
    fn default() -> Self {
        Self {
            rounding_mode: FDIT_LORA_ROUND_STOCHASTIC,
            seed: 0,
            allow_unmapped: 0,
            verify_all_i8: 0,
            force_cpu: 0,
            num_threads: 0,
            max_tile_bytes: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FditLoraFoldStats {
    pub mapped_count: i32,
    pub unmapped_count: i32,
    pub i8_layers_folded: i32,
    pub bf16_layers_folded: i32,
    pub total_base_tensors: i32,
    pub verified_i8_layers: i32,
    pub min_cos: f64,
    pub mean_delta_rel_norm: f64,
    pub max_rel_frob_err: f64,
    pub elapsed_ms: f64,
    pub out_size_bytes: u64,
    pub peak_vram_bytes: usize,
    pub error_msg: [c_char; 256],
}

impl Default for FditLoraFoldStats {
    fn default() -> Self {
        Self {
            mapped_count: 0,
            unmapped_count: 0,
            i8_layers_folded: 0,
            bf16_layers_folded: 0,
            total_base_tensors: 0,
            verified_i8_layers: 0,
            min_cos: 1.0,
            mean_delta_rel_norm: 0.0,
            max_rel_frob_err: 0.0,
            elapsed_ms: 0.0,
            out_size_bytes: 0,
            peak_vram_bytes: 0,
            error_msg: [0; 256],
        }
    }
}

impl FditLoraFoldStats {
    pub fn error_message(&self) -> String {
        c_buf_to_string(&self.error_msg)
    }
}

// ---- Exact #[repr(C)] structs mirroring fdit_optical_v4.h ----

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FditVaeDespikeConfig {
    pub mode: i32,
    pub input_is_linear: i32,
    pub dgr_thresh: f32,
    pub dgb_thresh: f32,
    pub emerald_cos_min: f32,
    pub emerald_vec_min: f32,
    pub enable_oklab_impulse: i32,
    pub oklab_ab_thresh: f32,
    pub oklab_l_thresh: f32,
    pub lip_guard_a: f32,
    pub neighbor_spread_max: f32,
    pub accent_chroma_tol: f32,
    pub lin_emerald_thresh: f32,
}

impl Default for FditVaeDespikeConfig {
    fn default() -> Self {
        Self {
            mode: FDIT_DESPIKE_ISOLATED_8N,
            input_is_linear: 0,
            dgr_thresh: 14.0 / 255.0,
            dgb_thresh: 6.0 / 255.0,
            emerald_cos_min: 0.72,
            emerald_vec_min: 0.055,
            enable_oklab_impulse: 0,
            oklab_ab_thresh: 0.018,
            oklab_l_thresh: 0.055,
            lip_guard_a: 0.058,
            neighbor_spread_max: 0.0,
            accent_chroma_tol: 0.025,
            lin_emerald_thresh: 0.04,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FditSeedvr2OptConfig {
    pub input_noise_scale: f32,
    pub latent_noise_scale: f32,
    pub latent_soft_knee_sigma: f32,
    pub latent_soft_knee_width: f32,
    pub resize_ar_strength: f32,
    pub resize_linear_light: i32,
}

impl Default for FditSeedvr2OptConfig {
    fn default() -> Self {
        Self {
            input_noise_scale: 0.0,
            latent_noise_scale: 0.0,
            latent_soft_knee_sigma: 0.0,
            latent_soft_knee_width: 1.0,
            resize_ar_strength: 0.85,
            resize_linear_light: 1,
        }
    }
}

/// Exact `FditFaceDetection` (fdit_face_roi.h): one detected face in full-image pixel
/// coordinates with 6 (x,y) keypoint pairs.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct FditFaceDetection {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
    pub score: f32,
    pub kp: [f32; 12],
}

/// Opaque `FditFaceRoiDetector` handle (fdit_face_roi.h).
#[repr(C)]
pub struct FditFaceRoiDetector {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct FditFaceRoi {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
    pub weight: f32,
    pub is_box: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FditOpticalV4Config {
    pub input_is_srgb: i32,
    pub output_as_srgb: i32,
    pub x_offset: i32,
    pub y_offset: i32,

    pub enable_despike: i32,
    pub despike_dgr_thresh: f32,
    pub despike_dgb_thresh: f32,

    pub st_sigma_d: f32,
    pub st_sigma_i: f32,
    pub coh_e_lo: f32,
    pub coh_e_hi: f32,
    pub edge_e_lo: f32,
    pub edge_e_hi: f32,
    pub corner_lam2_lo: f32,
    pub corner_lam2_hi: f32,
    pub corner_ratio_lo: f32,
    pub corner_ratio_hi: f32,
    pub weave_ortho_lo: f32,
    pub weave_ortho_hi: f32,

    pub enable_chroma_filter: i32,
    pub guided_radius: i32,
    pub guided_eps: f32,
    pub chroma_lock_sigma: f32,
    pub chroma_moire_strength: f32,
    pub chroma_moire_floor: f32,
    pub chroma_accent_protect: f32,

    pub enable_wavelet_denoise: i32,
    pub d2_sigma_mult: f32,
    pub d2_thresh_cap: f32,
    pub subject_d2_gain: f32,
    pub subject_d2_cap: f32,
    pub skin_d2_gain: f32,
    pub skin_d3_gain: f32,
    pub skin_d1_gain: f32,
    pub bokeh_d2_max: f32,
    pub d1_bokeh_gain: f32,
    pub subject_d3_gain: f32,
    pub bokeh_d3_max: f32,

    pub skin_mode: i32,
    pub skin_wb_strength: f32,
    pub skin_area_cap: f32,
    pub face_rois: *const FditFaceRoi,
    pub num_face_rois: i32,

    pub mks_ar_strength: f32,
    pub mks_ar_overshoot: f32,

    pub enable_rl: i32,
    pub rl_iters: i32,
    pub rl_sigma: f32,
    pub rl_noise_lo_mult: f32,
    pub rl_noise_hi_mult: f32,
    pub rl_halo_cap: f32,
    pub rl_halo_span_frac: f32,
    pub rl_strength: f32,

    pub enable_bayer_noise: i32,
    pub noise_sigma_0: f32,
    pub noise_gamma: f32,
    pub noise_read_floor: f32,
    pub noise_gain_r: f32,
    pub noise_gain_g: f32,
    pub noise_gain_b: f32,
    pub noise_luma_frac: f32,
    pub noise_bokeh_mult: f32,
    pub noise_skin_mult: f32,
    pub noise_seed: u32,

    pub highlight_shoulder_enable: i32,
    pub highlight_shoulder_knee: f32,

    pub enable_3dpop: i32,
    pub pop_strength: f32,
    pub pop_k_b3: f32,
    pub pop_k_b4: f32,
    pub pop_toe_s: f32,
    pub pop_halo_cap: f32,
    pub pop_skin_mult: f32,
}

impl Default for FditOpticalV4Config {
    fn default() -> Self {
        Self::from_preset_cpu(FDIT_OPT_PRESET_V42_BALANCED)
    }
}

impl FditOpticalV4Config {
    /// Deterministic CPU fallback mirror of `fdit_optical_v4_default_config(cfg, preset)`.
    pub fn from_preset_cpu(preset: i32) -> Self {
        let is_v3 = preset == FDIT_OPT_PRESET_V3_FAST;
        let is_leica = preset == FDIT_OPT_PRESET_V42_LEICA_POP;
        let is_legacy = preset == FDIT_OPT_PRESET_V41_LEGACY;
        Self {
            input_is_srgb: 0,
            output_as_srgb: 0,
            x_offset: 0,
            y_offset: 0,
            enable_despike: 1,
            despike_dgr_thresh: 14.0 / 255.0,
            despike_dgb_thresh: 6.0 / 255.0,
            st_sigma_d: 0.7,
            st_sigma_i: 1.6,
            coh_e_lo: 0.008,
            coh_e_hi: 0.026,
            edge_e_lo: 0.022,
            edge_e_hi: 0.052,
            corner_lam2_lo: 0.0022,
            corner_lam2_hi: 0.0075,
            corner_ratio_lo: 0.28,
            corner_ratio_hi: 0.55,
            weave_ortho_lo: 1.35,
            weave_ortho_hi: 2.40,
            enable_chroma_filter: 1,
            guided_radius: 3,
            guided_eps: 0.0018,
            chroma_lock_sigma: 9.0,
            chroma_moire_strength: 0.85,
            chroma_moire_floor: 0.60,
            chroma_accent_protect: 1.0,
            enable_wavelet_denoise: 1,
            d2_sigma_mult: 1.15,
            d2_thresh_cap: 0.045,
            subject_d2_gain: 0.55,
            subject_d2_cap: 0.55,
            skin_d2_gain: 0.24,
            skin_d3_gain: 0.18,
            skin_d1_gain: 0.0,
            bokeh_d2_max: 0.95,
            d1_bokeh_gain: 0.08,
            subject_d3_gain: 0.35,
            bokeh_d3_max: 0.95,
            skin_mode: FDIT_SKIN_AUTO_WB,
            skin_wb_strength: 0.85,
            skin_area_cap: 0.32,
            face_rois: std::ptr::null(),
            num_face_rois: 0,
            mks_ar_strength: 1.0,
            mks_ar_overshoot: 0.014,
            enable_rl: 1,
            rl_iters: 2,
            rl_sigma: if is_v3 { 0.58 } else { 0.45 },
            rl_noise_lo_mult: 2.0,
            rl_noise_hi_mult: 5.0,
            rl_halo_cap: 0.028,
            rl_halo_span_frac: 0.14,
            rl_strength: 1.0,
            enable_bayer_noise: 1,
            noise_sigma_0: 0.0068,
            noise_gamma: 0.62,
            noise_read_floor: 0.004,
            noise_gain_r: 1.05,
            noise_gain_g: 0.70,
            noise_gain_b: 1.25,
            noise_luma_frac: 0.92,
            noise_bokeh_mult: 0.75,
            noise_skin_mult: 1.10,
            noise_seed: 101,
            highlight_shoulder_enable: 1,
            highlight_shoulder_knee: 0.90,
            enable_3dpop: i32::from(!is_legacy),
            pop_strength: if is_legacy { 0.0 } else { 1.0 },
            pop_k_b3: if is_leica { 0.4719 } else { 0.2866 },
            pop_k_b4: if is_leica { 0.1239 } else { 0.0681 },
            pop_toe_s: if is_leica { 0.0891 } else { 0.0781 },
            pop_halo_cap: if is_leica { 0.048 } else { 0.040 },
            pop_skin_mult: 0.25,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct FditOpticalRubric {
    pub firefly_cnt: i64,
    pub moire_ab_std: f64,
    pub flat_rms: f64,
    pub clump_fine_ratio: f64,
    pub ac1_h: f64,
    pub ac1_v: f64,
    pub esf_10_90_p20_px: f64,
    pub esf_10_90_med_px: f64,
    pub nyquist_pct: f64,
    pub weave_hf_energy: f64,
    pub skin_mask_frac: f64,
    pub halo_overshoot_p90: f64,
    pub clip_hi_frac: f64,
    pub esf_edge_count: i32,
}

// ---- Exact #[repr(C)] structs mirroring fdit_samplers.h ----

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FditSchedParams {
    pub steps: i32,
    pub lat_h: i32,
    pub lat_w: i32,
    pub apply_flux_shift: i32,
    pub denoise: f64,
    pub mu_delta: f64,
    pub beta_alpha: f64,
    pub beta_beta: f64,
    pub tan_slope: f64,
    pub tan_pivot: f64,
    pub tan_two_stage: i32,
    pub tan_middle: f64,
    pub tan_middle_sigma: f64,
    pub tan_slope2: f64,
    pub tan_pivot2: f64,
    pub lq_threshold: f64,
    pub lq_linear_steps: i32,
    pub sigma_min: f64,
    pub sigma_max: f64,
}

impl Default for FditSchedParams {
    fn default() -> Self {
        Self {
            steps: 20,
            lat_h: 64,
            lat_w: 64,
            apply_flux_shift: -1,
            denoise: 1.0,
            mu_delta: 0.0,
            beta_alpha: 0.6,
            beta_beta: 0.6,
            tan_slope: 0.35,
            tan_pivot: 0.55,
            tan_two_stage: 0,
            tan_middle: 0.5,
            tan_middle_sigma: 0.0,
            tan_slope2: 0.35,
            tan_pivot2: 0.55,
            lq_threshold: 0.025,
            lq_linear_steps: 0,
            sigma_min: 0.01,
            sigma_max: 1.0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FditSamplerConfig {
    pub sampler_type: i32,
    pub res2m_bootstrap_2s: i32,
    pub res2s_c2: f64,
    pub er_sde_max_stage: i32,
    pub er_sde_s_noise: f64,
    pub er_sde_stop_sigma: f64,
    pub ge_gamma: f64,
}

impl Default for FditSamplerConfig {
    fn default() -> Self {
        Self {
            sampler_type: FDIT_SAMPLER_EULER,
            res2m_bootstrap_2s: 0,
            res2s_c2: 0.5,
            er_sde_max_stage: 3,
            er_sde_s_noise: 1.0,
            er_sde_stop_sigma: 0.15,
            ge_gamma: 1.75,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct FditSamplerStepPlan {
    pub c_x: f64,
    pub c_d0: f64,
    pub c_d1: f64,
    pub c_d2: f64,
    pub c_n: f64,
    pub sigma_eval: f64,
    pub sigma_mid: f64,
    pub sigma_next: f64,
    pub is_velocity_space: i32,
    pub needs_second_stage: i32,
    pub is_midpoint_stage: i32,
    pub uses_noise: i32,
    pub er_sde_stage: i32,
}

// ---- Exact #[repr(C)] structs mirroring fdit_samplers.h (Wave FD-W13 FCEdit) ----

/// Pure-C11 FCEdit config mirroring `FditFcEditConfig` in `cuda/include/fdit_samplers.h`
/// byte-for-byte (8 fields, sizeof = 32, alignof = 4). Paper defaults via
/// `fdit_fcedit_default_config`: alpha=0.25f, beta=2.0f, n0=0.05f, tau=2.0f,
/// nu=1.0f, eps=1e-6f, enable_sgd=1, reserved=0.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FditFcEditConfig {
    pub alpha: f32,
    pub beta: f32,
    pub n0: f32,
    pub tau: f32,
    pub nu: f32,
    pub eps: f32,
    pub enable_sgd: i32,
    pub reserved: i32,
}

impl Default for FditFcEditConfig {
    fn default() -> Self {
        Self {
            alpha: 0.25,
            beta: 2.0,
            n0: 0.05,
            tau: 2.0,
            nu: 1.0,
            eps: 1e-6,
            enable_sgd: 1,
            reserved: 0,
        }
    }
}

// ---- Exact #[repr(C)] structs mirroring fdit_samplers.h (Wave FD-W14a DecFlowEdit) ----

/// Pure-C11 DecFlowEdit config mirroring `FditDecFlowConfig` in `cuda/include/fdit_samplers.h`
/// byte-for-byte (8 fields, sizeof = 32, alignof = 4). Paper defaults via
/// `fdit_decflow_default_config`: q_lo=0.10f, q_hi=0.90f, tau=0.50f, sharpness=0.10f,
/// lambda_bg=0.0f, blur_radius=1, eps=1e-6f, reserved=0.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FditDecFlowConfig {
    pub q_lo: f32,
    pub q_hi: f32,
    pub tau: f32,
    pub sharpness: f32,
    pub lambda_bg: f32,
    pub blur_radius: i32,
    pub eps: f32,
    pub reserved: i32,
}

impl Default for FditDecFlowConfig {
    fn default() -> Self {
        Self {
            q_lo: 0.10,
            q_hi: 0.90,
            tau: 0.50,
            sharpness: 0.10,
            lambda_bg: 0.0,
            blur_radius: 1,
            eps: 1e-6,
            reserved: 0,
        }
    }
}

// ---- Exact #[repr(C)] structs mirroring fdit_optical_v4.h (Wave FD-W13b AutoLumNet) ----

/// Pure-C11 AutoLumNet tone-curve config mirroring `FditOtToneCurveConfig` in
/// `cuda/include/fdit_optical_v4.h` byte-for-byte (8 fields, sizeof = 32, alignof = 4).
/// Defaults via `fdit_ot_tone_curve_default_config`: num_knots=16, eps_density=1e-3f,
/// eps_ratio=1e-4f, residual_bound=0.15f, interp_mode=1 (PCHIP), color_mode=0 (Rec.709),
/// input_is_linear=0 (sRGB), strength=1.0f.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FditOtToneCurveConfig {
    pub num_knots: i32,
    pub eps_density: f32,
    pub eps_ratio: f32,
    pub residual_bound: f32,
    pub interp_mode: i32,
    pub color_mode: i32,
    pub input_is_linear: i32,
    pub strength: f32,
}

impl Default for FditOtToneCurveConfig {
    fn default() -> Self {
        Self {
            num_knots: 16,
            eps_density: 1e-3,
            eps_ratio: 1e-4,
            residual_bound: 0.15,
            interp_mode: 1,
            color_mode: 0,
            input_is_linear: 0,
            strength: 1.0,
        }
    }
}

// ---- Exact #[repr(C)] struct mirroring fdit_helmlab.h (Wave FD-W14c Helmlab) ----

/// Pure-C11 perceptual grading config mirroring `FditHelmlabGradeConfig` in
/// `cuda/include/fdit_helmlab.h` byte-for-byte (8 fields, sizeof = 32, alignof = 4).
/// Defaults via `fdit_helmlab_grade_default_config`: lightness_shift=0.0f, contrast=1.0f,
/// chroma_scale=1.0f, hue_rotate_deg=0.0f, shadow_lift=0.0f, highlight_roll=0.0f,
/// input_is_linear=0 (sRGB), strength=1.0f.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditHelmlabGradeConfig {
    pub lightness_shift: f32,
    pub contrast: f32,
    pub chroma_scale: f32,
    pub hue_rotate_deg: f32,
    pub shadow_lift: f32,
    pub highlight_roll: f32,
    pub input_is_linear: i32,
    pub strength: f32,
}

impl Default for FditHelmlabGradeConfig {
    fn default() -> Self {
        Self {
            lightness_shift: 0.0,
            contrast: 1.0,
            chroma_scale: 1.0,
            hue_rotate_deg: 0.0,
            shadow_lift: 0.0,
            highlight_roll: 0.0,
            input_is_linear: 0,
            strength: 1.0,
        }
    }
}

// ---- Exact #[repr(C)] struct mirroring fdit_pore_graft.h (Wave FD-W15b Pore Grafting) ----

/// Pure-C11 pore-graft / COFb configuration mirroring `FditPoreGraftConfig` in
/// `cuda/include/fdit_pore_graft.h` byte-for-byte (8 fields, sizeof = 32, alignof = 4).
/// Defaults via `fdit_pore_graft_default_config`: sigma_pore=1.8f, pore_strength=0.85f,
/// defect_thresh=0.045f, meso_boost=1.35f, bandpass_gate=1, input_is_linear=0 (sRGB),
/// b1_lo_mult=0.56f, b1_hi_mult=7.8f.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditPoreGraftConfig {
    pub sigma_pore: f32,
    pub pore_strength: f32,
    pub defect_thresh: f32,
    pub meso_boost: f32,
    pub bandpass_gate: i32,
    pub input_is_linear: i32,
    pub b1_lo_mult: f32,
    pub b1_hi_mult: f32,
}

impl Default for FditPoreGraftConfig {
    fn default() -> Self {
        Self {
            sigma_pore: 1.8,
            pore_strength: 0.85,
            defect_thresh: 0.045,
            meso_boost: 1.35,
            bandpass_gate: 1,
            input_is_linear: 0,
            b1_lo_mult: 0.56,
            b1_hi_mult: 7.8,
        }
    }
}

// ---- Exact #[repr(C)] struct mirroring fdit_halo_3d.h (Wave FD-W16a Halo 3D) ----

/// Pure-C11 halo renderer configuration mirroring `FditHalo3DConfig` in
/// `cuda/include/fdit_halo_3d.h` byte-for-byte (25 fields, sizeof = 132, alignof = 4).
/// Defaults via `fdit_halo_3d_default_config`: cx=0, cy=0, rx=120, ry=35, tilt_deg=0,
/// core_sigma=6, core_rgb={1,0.96,0.86}, inner_rgb={1,0.84,0.56}, outer_rgb={1,0.78,0.45},
/// inner_sigma_mult=3.2, outer_sigma_mult=10, inner_weight=0.55, outer_weight=0.14,
/// thickness_front_ratio=1.08, thickness_back_ratio=0.92, bounce_strength=0.08,
/// bounce_rgb={1,0.92,0.74}, intensity=0.55, hdr_knee=1.6, light_wrap=0.08,
/// depth_margin=0.2, halo_depth_tilt=0.8, head_depth=0, has_head_depth=0, input_is_linear=0.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditHalo3DConfig {
    pub cx: f32,
    pub cy: f32,
    pub rx: f32,
    pub ry: f32,
    pub tilt_deg: f32,
    pub core_sigma: f32,
    pub core_rgb: [f32; 3],
    pub inner_rgb: [f32; 3],
    pub outer_rgb: [f32; 3],
    pub inner_sigma_mult: f32,
    pub outer_sigma_mult: f32,
    pub inner_weight: f32,
    pub outer_weight: f32,
    pub thickness_front_ratio: f32,
    pub thickness_back_ratio: f32,
    pub bounce_strength: f32,
    pub bounce_rgb: [f32; 3],
    pub intensity: f32,
    pub hdr_knee: f32,
    pub light_wrap: f32,
    pub depth_margin: f32,
    pub halo_depth_tilt: f32,
    pub head_depth: f32,
    pub has_head_depth: i32,
    pub input_is_linear: i32,
}

impl Default for FditHalo3DConfig {
    fn default() -> Self {
        Self {
            cx: 0.0,
            cy: 0.0,
            rx: 120.0,
            ry: 35.0,
            tilt_deg: 0.0,
            core_sigma: 6.0,
            core_rgb: [1.0, 0.96, 0.86],
            inner_rgb: [1.0, 0.84, 0.56],
            outer_rgb: [1.0, 0.78, 0.45],
            inner_sigma_mult: 3.2,
            outer_sigma_mult: 10.0,
            inner_weight: 0.55,
            outer_weight: 0.14,
            thickness_front_ratio: 1.08,
            thickness_back_ratio: 0.92,
            bounce_strength: 0.08,
            bounce_rgb: [1.0, 0.92, 0.74],
            intensity: 0.55,
            hdr_knee: 1.6,
            light_wrap: 0.08,
            depth_margin: 0.2,
            halo_depth_tilt: 0.8,
            head_depth: 0.0,
            has_head_depth: 0,
            input_is_linear: 0,
        }
    }
}

// ---- Exact #[repr(C)] structs mirroring fdit_vision3_grain.h (Wave FD-W16c Film Grain) ----

/// Pure-C11 Vision3 grain configuration mirroring `FditVision3GrainConfig` in
/// `cuda/include/fdit_vision3_grain.h` byte-for-byte (20 scalars, sizeof = 80, alignof = 4).
/// Defaults via `fdit_vision3_grain_default_config`: amount=0.40, strength=1.0, size_px=1.65,
/// roughness=0.45, chroma_ratio=0.35, size_scale_rgb={0.84,1.00,1.32}, mtf_sigma_px=0.42,
/// env_l0=0.48, env_alpha=1.60, env_beta=1.73, opacity=26.0, monochrome=0, seed=5219,
/// tile_y0=0, tile_x0=0, full_h=0, full_w=0, input_is_linear=0.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditVision3GrainConfig {
    pub amount: f32,
    pub strength: f32,
    pub size_px: f32,
    pub roughness: f32,
    pub chroma_ratio: f32,
    pub size_scale_rgb: [f32; 3],
    pub mtf_sigma_px: f32,
    pub env_l0: f32,
    pub env_alpha: f32,
    pub env_beta: f32,
    pub opacity: f32,
    pub monochrome: i32,
    pub seed: i32,
    pub tile_y0: i32,
    pub tile_x0: i32,
    pub full_h: i32,
    pub full_w: i32,
    pub input_is_linear: i32,
}

impl Default for FditVision3GrainConfig {
    fn default() -> Self {
        Self {
            amount: 0.40,
            strength: 1.0,
            size_px: 1.65,
            roughness: 0.45,
            chroma_ratio: 0.35,
            size_scale_rgb: [0.84, 1.00, 1.32],
            mtf_sigma_px: 0.42,
            env_l0: 0.48,
            env_alpha: 1.60,
            env_beta: 1.73,
            opacity: 26.0,
            monochrome: 0,
            seed: 5219,
            tile_y0: 0,
            tile_x0: 0,
            full_h: 0,
            full_w: 0,
            input_is_linear: 0,
        }
    }
}

// ---- Exact #[repr(C)] structs mirroring fdit_crystal_grade.h (Wave FD-W17a Crystal Grade) ----

/// Pure-C11 crystal-grade configuration mirroring `FditCrystalGradeConfig` in
/// `cuda/include/fdit_crystal_grade.h` byte-for-byte (sizeof = 64, alignof = 4).
/// Defaults via `fdit_crystal_grade_default_config`: black_veil_rgb={0.025,0.015,0.015},
/// black_anchor=0.003, white_ceiling=0.955, contrast_s=1.18, highlight_pop=0.14,
/// shadow_depth=0.12, relief_3d_strength=0.28, chroma_punch=1.16, skin_chroma_gain=1.02,
/// skin_luma_ceiling=0.91, skin_protect=0.85, opacity=1.0, relief_radius_px=4, input_is_linear=0.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditCrystalGradeConfig {
    pub black_veil_rgb: [f32; 3],
    pub black_anchor: f32,
    pub white_ceiling: f32,
    pub contrast_s: f32,
    pub highlight_pop: f32,
    pub shadow_depth: f32,
    pub relief_3d_strength: f32,
    pub chroma_punch: f32,
    pub skin_chroma_gain: f32,
    pub skin_luma_ceiling: f32,
    pub skin_protect: f32,
    pub opacity: f32,
    pub relief_radius_px: i32,
    pub input_is_linear: i32,
}

impl Default for FditCrystalGradeConfig {
    fn default() -> Self {
        Self {
            black_veil_rgb: [0.025, 0.015, 0.015],
            black_anchor: 0.003,
            white_ceiling: 0.955,
            contrast_s: 1.18,
            highlight_pop: 0.14,
            shadow_depth: 0.12,
            relief_3d_strength: 0.28,
            chroma_punch: 1.16,
            skin_chroma_gain: 1.02,
            skin_luma_ceiling: 0.91,
            skin_protect: 0.85,
            opacity: 1.0,
            relief_radius_px: 4,
            input_is_linear: 0,
        }
    }
}

// ---- Exact #[repr(C)] structs mirroring fdit_vision_metrics.h (Wave FD-W17c Vision Metrics) ----

/// Pure-C11 vision-metrics configuration mirroring `FditVisionMetricsConfig` in
/// `cuda/include/fdit_vision_metrics.h` byte-for-byte (sizeof = 16, alignof = 4).
/// Defaults via `fdit_vision_metrics_default_config`: clip_thresh=0.996, crush_thresh=0.004,
/// mask_thresh=0.5, input_is_linear=0.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditVisionMetricsConfig {
    pub clip_thresh: f32,
    pub crush_thresh: f32,
    pub mask_thresh: f32,
    pub input_is_linear: i32,
}

impl Default for FditVisionMetricsConfig {
    fn default() -> Self {
        Self {
            clip_thresh: 0.996,
            crush_thresh: 0.004,
            mask_thresh: 0.5,
            input_is_linear: 0,
        }
    }
}

/// Pure-C11 vision-metrics result mirroring `FditVisionMetricsResult` in
/// `cuda/include/fdit_vision_metrics.h` byte-for-byte (24 scalars, sizeof = 96, alignof = 4).
pub type FditVisionMetrics = FditVisionMetricsResult;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditVisionMetricsResult {
    pub luma_p005: f32,
    pub luma_p01: f32,
    pub luma_p05: f32,
    pub luma_p50: f32,
    pub luma_p95: f32,
    pub luma_p99: f32,
    pub luma_p995: f32,
    pub luma_mean: f32,
    pub luma_std: f32,
    pub clip_pct: f32,
    pub crush_pct: f32,
    pub black_veil_rgb: [f32; 3],
    pub oklab_chroma_mean: f32,
    pub oklab_chroma_p95: f32,
    pub mtf_uhf_energy: f32,
    pub mtf_mid_energy: f32,
    pub skin_iline_angle_deg: f32,
    pub skin_iline_spread_deg: f32,
    pub skin_face_body_delta_e: f32,
    pub dynamic_range_usage: f32,
    pub skin_pixel_count: i32,
    pub non_finite_count: i32,
}

// ---- Exact #[repr(C)] structs mirroring fdit_mask_bank.h (Wave FD-W18a Mask Bank) ----

/// Pure-C11 luminosity-mask configuration mirroring `FditLumaMaskConfig` in
/// `cuda/include/fdit_mask_bank.h` byte-for-byte (6 scalars, sizeof = 24, alignof = 4).
pub const FDIT_LUMO_LIGHTS: i32 = 0;
pub const FDIT_LUMO_DARKS: i32 = 1;
pub const FDIT_LUMO_MIDTONES: i32 = 2;
pub const FDIT_LUMO_ZONE: i32 = 3;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditLumaMaskConfig {
    pub mode: i32,
    pub degree: i32,
    pub zone_center: f32,
    pub zone_width: f32,
    pub gamma: f32,
    pub input_is_linear: i32,
}

impl Default for FditLumaMaskConfig {
    fn default() -> Self {
        Self {
            mode: FDIT_LUMO_LIGHTS,
            degree: 3,
            zone_center: 0.5,
            zone_width: 0.12,
            gamma: 1.0,
            input_is_linear: 0,
        }
    }
}

/// Pure-C11 OKLCh color-qualifier configuration mirroring `FditColorQualConfig` in
/// `cuda/include/fdit_mask_bank.h` byte-for-byte (10 scalars, sizeof = 40, alignof = 4).
pub type FditColorQualifierConfig = FditColorQualConfig;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditColorQualConfig {
    pub hue_center_deg: f32,
    pub hue_width_deg: f32,
    pub chroma_min: f32,
    pub chroma_max: f32,
    pub chroma_softness: f32,
    pub luma_min: f32,
    pub luma_max: f32,
    pub luma_softness: f32,
    pub strength: f32,
    pub input_is_linear: i32,
}

impl Default for FditColorQualConfig {
    fn default() -> Self {
        Self {
            hue_center_deg: 30.0,
            hue_width_deg: 45.0,
            chroma_min: 0.01,
            chroma_max: 0.25,
            chroma_softness: 0.03,
            luma_min: 0.15,
            luma_max: 0.95,
            luma_softness: 0.08,
            strength: 1.0,
            input_is_linear: 0,
        }
    }
}

/// Pure-C11 masked-grade configuration mirroring `FditMaskedGradeConfig` in
/// `cuda/include/fdit_mask_bank.h` byte-for-byte (12 scalars, sizeof = 48, alignof = 4).
pub const FDIT_MASK_OP_INTERSECT: i32 = 0;
pub const FDIT_MASK_OP_SUBTRACT: i32 = 1;
pub const FDIT_MASK_OP_UNION: i32 = 2;
pub const FDIT_MASK_OP_INVERT: i32 = 3;
pub const FDIT_MASK_OP_MIN: i32 = 4;
pub const FDIT_MASK_OP_MAX: i32 = 5;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditMaskedGradeConfig {
    pub exposure_ev: f32,
    pub contrast: f32,
    pub pivot: f32,
    pub shadow_toe_clear: f32,
    pub highlight_ceiling: f32,
    pub highlight_knee: f32,
    pub chroma_gain: f32,
    pub subtractive_density: f32,
    pub hi_chroma_taper: f32,
    pub hue_shift_deg: f32,
    pub opacity: f32,
    pub input_is_linear: i32,
}

impl Default for FditMaskedGradeConfig {
    fn default() -> Self {
        Self {
            exposure_ev: 0.0,
            contrast: 1.0,
            pivot: 0.48,
            shadow_toe_clear: 0.0,
            highlight_ceiling: 0.95,
            highlight_knee: 0.72,
            chroma_gain: 1.0,
            subtractive_density: 0.0,
            hi_chroma_taper: 0.0,
            hue_shift_deg: 0.0,
            opacity: 1.0,
            input_is_linear: 0,
        }
    }
}

// ---- Exact #[repr(C)] structs mirroring fdit_spatial_lut.h (Wave FD-W18c Spatial LUT) ----

/// Pure-C11 spatial-LUT configuration mirroring `FditSpatialLutConfig` in
/// `cuda/include/fdit_spatial_lut.h` byte-for-byte (sizeof = 40, alignof = 4).
/// Defaults via `fdit_spatial_lut_default_config`: lut_size=33, num_luts=1,
/// lut_strength={1,0,0,0}, global_opacity=1.0, protect_thresh=0.999,
/// normalize_weights=0, input_is_linear=0.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditSpatialLutConfig {
    pub lut_size: i32,
    pub num_luts: i32,
    pub lut_strength: [f32; 4],
    pub global_opacity: f32,
    pub protect_thresh: f32,
    pub normalize_weights: i32,
    pub input_is_linear: i32,
}

impl Default for FditSpatialLutConfig {
    fn default() -> Self {
        Self {
            lut_size: 33,
            num_luts: 1,
            lut_strength: [1.0, 0.0, 0.0, 0.0],
            global_opacity: 1.0,
            protect_thresh: 0.999,
            normalize_weights: 0,
            input_is_linear: 0,
        }
    }
}

// ---- Exact #[repr(C)] structs mirroring fdit_optical_fingerprint.h (Wave FD-W16b Optical Fingerprint) ----

/// Pure-C11 optical-fingerprint configuration mirroring `FditOpticalFingerprintConfig`
/// in `cuda/include/fdit_optical_fingerprint.h` byte-for-byte (sizeof = 40, alignof = 4).
/// Defaults via `fdit_optical_fingerprint_default_config`: sigma_small=1.25,
/// sigma_large=3.0, grad_thresh=0.02, min_depth_m=0.05, max_depth_m=200.0,
/// max_coc_px=24.0, sigma_to_coc_scale=1.0, huber_delta=0.75, min_inliers=16,
/// input_is_linear=0.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditOpticalFingerprintConfig {
    pub sigma_small: f32,
    pub sigma_large: f32,
    pub grad_thresh: f32,
    pub min_depth_m: f32,
    pub max_depth_m: f32,
    pub max_coc_px: f32,
    pub sigma_to_coc_scale: f32,
    pub huber_delta: f32,
    pub min_inliers: i32,
    pub input_is_linear: i32,
}

impl Default for FditOpticalFingerprintConfig {
    fn default() -> Self {
        Self {
            sigma_small: 1.25,
            sigma_large: 3.0,
            grad_thresh: 0.02,
            min_depth_m: 0.05,
            max_depth_m: 200.0,
            max_coc_px: 24.0,
            sigma_to_coc_scale: 1.0,
            huber_delta: 0.75,
            min_inliers: 16,
            input_is_linear: 0,
        }
    }
}

/// Pure-C11 optical-fingerprint result mirroring `FditOpticalFingerprintResult`
/// in `cuda/include/fdit_optical_fingerprint.h` byte-for-byte (sizeof = 40, alignof = 4).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditOpticalFingerprintResult {
    pub focus_disparity: f32,
    pub focus_depth_m: f32,
    pub blur_slope_k: f32,
    pub field_curvature_c: f32,
    pub cat_eye_vignette: f32,
    pub aperture_aspect: f32,
    pub chromatic_aberration_px: f32,
    pub residual_rmse_px: f32,
    pub inlier_count: i32,
    pub confidence: f32,
}

// ---- Exact #[repr(C)] structs mirroring fdit_mask_feather.h (Wave FD-W18d Mask Feather) ----

/// Pure-C11 mask-feather configuration mirroring `FditMaskFeatherConfig` in
/// `cuda/include/fdit_mask_feather.h` byte-for-byte (sizeof = 32, alignof = 4).
/// Defaults via `fdit_mask_feather_default_config`: choke_px=0, guided_radius=12,
/// guided_eps=1e-3, feather_gamma=1.0, noise_floor=0.002, ceil_snap=0.002,
/// protect_thresh=0.999, input_is_linear=0.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditMaskFeatherConfig {
    pub choke_px: i32,
    pub guided_radius: i32,
    pub guided_eps: f32,
    pub feather_gamma: f32,
    pub noise_floor: f32,
    pub ceil_snap: f32,
    pub protect_thresh: f32,
    pub input_is_linear: i32,
}

impl Default for FditMaskFeatherConfig {
    fn default() -> Self {
        Self {
            choke_px: 0,
            guided_radius: 12,
            guided_eps: 1e-3,
            feather_gamma: 1.0,
            noise_floor: 0.002,
            ceil_snap: 0.002,
            protect_thresh: 0.999,
            input_is_linear: 0,
        }
    }
}

// ---- Exact #[repr(C)] structs mirroring fdit_editorial_grade.h (Wave FD-W18f Editorial Grade) ----

/// Pure-C11 editorial-grade configuration mirroring `FditEditorialGradeConfig` in
/// `cuda/include/fdit_editorial_grade.h` byte-for-byte (sizeof = 64, alignof = 4).
/// Defaults via `fdit_editorial_grade_default_config`: toe_black_lift=-0.024, toe_knee_l=0.35,
/// skin_l_ceil=0.84, skin_l_knee=0.68, bg_l_gain=1.0, bg_l_gamma=1.08, chroma_scale=1.12,
/// hk_density_k=0.28, hl_chroma_taper=0.50, contour_burn=0.08, crest_dodge=0.04,
/// skin_hue_shift_deg=0.0, bg_hue_shift_deg=0.0, protect_thresh=0.999, input_is_linear=0,
/// reserved=0.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditEditorialGradeConfig {
    pub toe_black_lift: f32,
    pub toe_knee_l: f32,
    pub skin_l_ceil: f32,
    pub skin_l_knee: f32,
    pub bg_l_gain: f32,
    pub bg_l_gamma: f32,
    pub chroma_scale: f32,
    pub hk_density_k: f32,
    pub hl_chroma_taper: f32,
    pub contour_burn: f32,
    pub crest_dodge: f32,
    pub skin_hue_shift_deg: f32,
    pub bg_hue_shift_deg: f32,
    pub protect_thresh: f32,
    pub input_is_linear: i32,
    pub reserved: i32,
}

impl Default for FditEditorialGradeConfig {
    fn default() -> Self {
        Self {
            toe_black_lift: -0.024,
            toe_knee_l: 0.35,
            skin_l_ceil: 0.84,
            skin_l_knee: 0.68,
            bg_l_gain: 1.0,
            bg_l_gamma: 1.08,
            chroma_scale: 1.12,
            hk_density_k: 0.28,
            hl_chroma_taper: 0.50,
            contour_burn: 0.08,
            crest_dodge: 0.04,
            skin_hue_shift_deg: 0.0,
            bg_hue_shift_deg: 0.0,
            protect_thresh: 0.999,
            input_is_linear: 0,
            reserved: 0,
        }
    }
}

// ---- Exact #[repr(C)] structs mirroring fdit_edit_ops.h ----

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct FditEditRoi {
    pub has_mask: i32,
    pub crop_x: i32,
    pub crop_y: i32,
    pub crop_w: i32,
    pub crop_h: i32,
    pub work_w: i32,
    pub work_h: i32,
    pub mask_x0: i32,
    pub mask_y0: i32,
    pub mask_x1: i32,
    pub mask_y1: i32,
    pub scale_x: f32,
    pub scale_y: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FditEditComposeConfig {
    pub blend_mode: i32,
    pub input_is_srgb: i32,
    pub enable_color_match: i32,
    pub color_ring_px: i32,
    pub color_decay_px: f32,
    pub color_gain_min: f32,
    pub color_gain_max: f32,
    pub enable_dp_seam: i32,
    pub seam_band_px: i32,
    pub seam_grad_weight: f32,
    pub hf_feather_px: f32,
    pub mf_feather_px: f32,
    pub lf_feather_px: f32,
    pub num_levels: i32,
    pub poisson_gamma_max: f32,
    pub poisson_vcycles: i32,
    pub poisson_mixed_grad: i32,
    pub enable_grain_match: i32,
    pub grain_flat_grad_thr: f32,
    pub grain_seed: u32,
    pub pad_l: i32,
    pub pad_r: i32,
    pub pad_t: i32,
    pub pad_b: i32,
}

impl Default for FditEditComposeConfig {
    fn default() -> Self {
        Self {
            blend_mode: FDIT_EDIT_BLEND_MULTIBAND,
            input_is_srgb: 1,
            enable_color_match: 1,
            color_ring_px: 32,
            color_decay_px: 256.0,
            color_gain_min: 0.70,
            color_gain_max: 1.45,
            enable_dp_seam: 1,
            seam_band_px: 24,
            seam_grad_weight: 2.0,
            hf_feather_px: 6.0,
            mf_feather_px: 18.0,
            lf_feather_px: 64.0,
            num_levels: 0,
            poisson_gamma_max: 0.015,
            poisson_vcycles: 2,
            poisson_mixed_grad: 0,
            enable_grain_match: 1,
            grain_flat_grad_thr: 0.025,
            grain_seed: 101,
            pad_l: -1,
            pad_r: -1,
            pad_t: -1,
            pad_b: -1,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct FditEditSeamMetrics {
    pub sgr: f32,
    pub delta_e_mean: f32,
    pub delta_e_p90: f32,
    pub hf_ratio: f32,
    pub eac_cos: f32,
    pub ncc_mirror: f32,
    pub color_gain_l: f32,
    pub color_shift_l: f32,
    pub color_shift_a: f32,
    pub color_shift_b: f32,
    pub grain_added_sigma: f32,
    pub zero_ulp_diffs: u64,
}

/// Wave FD-W8 Face-ROI symbol group (fdit_face_roi.h): BlazeFaceFullRange detector helpers.
#[derive(Clone, Copy)]
pub struct FaceRoiSymbols {
    pub create: unsafe extern "C" fn(*const c_char, *mut *mut FditFaceRoiDetector) -> i32,
    pub destroy: unsafe extern "C" fn(*mut FditFaceRoiDetector),
    pub detect_rgb_f32: unsafe extern "C" fn(
        *mut FditFaceRoiDetector,
        *const f32,
        i32,
        i32,
        i32,
        f32,
        *mut FditFaceDetection,
        i32,
        *mut i32,
        CudaStream,
    ) -> i32,
    pub to_optical_rois:
        unsafe extern "C" fn(*const FditFaceDetection, i32, *mut FditFaceRoi, i32) -> i32,
    pub dcr_d2s_index: unsafe extern "C" fn(i32, i32, i32, i32) -> i32,
    pub nms_f32: unsafe extern "C" fn(
        *const FditFaceDetection,
        i32,
        f32,
        *mut FditFaceDetection,
        i32,
    ) -> i32,
    pub render_mask_f32: unsafe extern "C" fn(
        *const FditFaceDetection,
        i32,
        i32,
        i32,
        i32,
        *mut f32,
        CudaStream,
    ) -> i32,
}

// ---- Exact #[repr(C)] structs mirroring fdit_alpha_decoder.h ----

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct FditAlphaDecoderInfo {
    pub stage_channels: [i32; 5],
    pub rgb_conv_in_ch: i32,
    pub injection_rank: i32,
    pub res_blocks_per_stage: i32,
    pub head_channels: i32,
    pub attention_heads: i32,
    pub num_tensors_loaded: i32,
    pub injection_alpha: f32,
    pub stage_gates: [f32; 5],
    pub weights_vram_bytes: usize,
    pub load_ms: f64,
    pub decode_ms: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FditAlphaVaeTaps {
    pub rgb_conv_in: *const f32,
    pub rgb_mid: [*const f32; 2],
    pub rgb_up0: [*const f32; 3],
    pub rgb_up1: [*const f32; 3],
    pub rgb_up2: [*const f32; 3],
    pub rgb_up3: [*const f32; 3],
    pub taps_are_device: i32,
}

impl Default for FditAlphaVaeTaps {
    fn default() -> Self {
        Self {
            rgb_conv_in: std::ptr::null(),
            rgb_mid: [std::ptr::null(); 2],
            rgb_up0: [std::ptr::null(); 3],
            rgb_up1: [std::ptr::null(); 3],
            rgb_up2: [std::ptr::null(); 3],
            rgb_up3: [std::ptr::null(); 3],
            taps_are_device: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FditForegroundMlConfig {
    pub input_is_srgb: i32,
    pub reg_eps: f32,
    pub grad_weight: f32,
    pub solid_thresh: f32,
    pub n_small_iters: i32,
    pub n_big_iters: i32,
    pub small_size: i32,
    pub sor_omega: f32,
}

impl Default for FditForegroundMlConfig {
    fn default() -> Self {
        Self {
            input_is_srgb: 1,
            reg_eps: 1e-5,
            grad_weight: 1.0,
            solid_thresh: 0.999,
            n_small_iters: 16,
            n_big_iters: 2,
            small_size: 32,
            sor_omega: 1.0,
        }
    }
}

/// Convert a NUL-terminated `c_char` fixed buffer to UTF-8 safely (even if unterminated).
pub fn c_buf_to_string(buf: &[c_char]) -> String {
    let bytes: Vec<u8> = buf
        .iter()
        .take_while(|&&b| b != 0)
        .map(|&b| b as u8)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

// ---- Exact extern "C" symbol tables ----

/// The 33 low-level `ferrite_dit_api.h` kernel exports (excluding `fdit_nvfp4_is_supported`,
/// which lives in `CoreDitSymbols`). Resolved as one optional group so partial DLL builds
/// degrade gracefully.
#[derive(Clone, Copy)]
pub struct CoreKernelSymbols {
    pub fwht256_f32: unsafe extern "C" fn(*const f32, *mut f32, i32, i32, CudaStream) -> CudaError,
    pub convrot_quant_i8_bf16:
        unsafe extern "C" fn(*const c_void, *mut i8, *mut f32, i32, i32, CudaStream) -> CudaError,
    pub adaln_convrot_quant_i8_bf16: unsafe extern "C" fn(
        *const c_void,
        *const c_void,
        *const c_void,
        *mut i8,
        *mut f32,
        i32,
        i32,
        f32,
        CudaStream,
    ) -> CudaError,
    pub swiglu_convrot_quant_i8_bf16:
        unsafe extern "C" fn(*const c_void, *mut i8, *mut f32, i32, i32, CudaStream) -> CudaError,
    pub concat_swiglu_convrot_quant_i8_bf16: unsafe extern "C" fn(
        *const c_void,
        *const c_void,
        *mut i8,
        *mut f32,
        i32,
        i32,
        i32,
        CudaStream,
    ) -> CudaError,
    pub int8_gemm_bf16: unsafe extern "C" fn(
        *mut c_void,
        *const i8,
        *const i8,
        *const f32,
        *const f32,
        *const c_void,
        *mut c_void,
        *mut i32,
        *mut c_void,
        usize,
        i32,
        i32,
        i32,
        CudaStream,
    ) -> CudaError,
    pub bf16_gemm_bf16: unsafe extern "C" fn(
        *mut c_void,
        *const c_void,
        *const c_void,
        *mut c_void,
        *mut c_void,
        usize,
        i32,
        i32,
        i32,
        CudaStream,
    ) -> CudaError,
    pub qknorm_rope_4d_qkv_bf16: unsafe extern "C" fn(
        *mut c_void,
        *const c_void,
        *const c_void,
        *const f32,
        i32,
        i32,
        f32,
        f32,
        CudaStream,
    ) -> CudaError,
    pub flash_attn_qkv_bf16:
        unsafe extern "C" fn(*const c_void, *mut c_void, i32, i32, CudaStream) -> CudaError,
    pub sage_attn_workspace_bytes: unsafe extern "C" fn(i32, i32, i32) -> usize,
    pub sage_attn_qkv_bf16: unsafe extern "C" fn(
        *const c_void,
        *mut c_void,
        *mut c_void,
        usize,
        i32,
        i32,
        i32,
        f32,
        CudaStream,
    ) -> CudaError,
    pub sage_attn_qkv_sparge_bf16: unsafe extern "C" fn(
        *const c_void,
        *mut c_void,
        *mut c_void,
        usize,
        i32,
        i32,
        f32,
        f32,
        CudaStream,
    ) -> CudaError,
    pub unpack_w4a8_to_i8: unsafe extern "C" fn(
        *const c_void,
        *const c_void,
        *const f32,
        *mut i8,
        i32,
        i32,
        CudaStream,
    ) -> CudaError,
    pub unpack_w6a8_to_i8: unsafe extern "C" fn(
        *const c_void,
        *const c_void,
        *mut i8,
        i32,
        i32,
        CudaStream,
    ) -> CudaError,
    pub w4a8_gemm_bf16: unsafe extern "C" fn(
        *const i8,
        *const c_void,
        *const c_void,
        *const f32,
        *const f32,
        *const f32,
        *const c_void,
        *mut c_void,
        i32,
        i32,
        i32,
        CudaStream,
    ) -> CudaError,
    pub w6a8_gemm_bf16: unsafe extern "C" fn(
        *const i8,
        *const c_void,
        *const c_void,
        *const f32,
        *const f32,
        *const c_void,
        *mut c_void,
        i32,
        i32,
        i32,
        CudaStream,
    ) -> CudaError,
    pub nvfp4_bscale_bytes: unsafe extern "C" fn(i32, i32) -> usize,
    pub nvfp4_quant_bf16: unsafe extern "C" fn(
        *const c_void,
        *const c_void,
        *mut c_void,
        *mut c_void,
        *mut f32,
        i32,
        i32,
        CudaStream,
    ) -> CudaError,
    pub swiglu_nvfp4_quant_bf16: unsafe extern "C" fn(
        *const c_void,
        *const c_void,
        *mut c_void,
        *mut c_void,
        *mut f32,
        i32,
        i32,
        CudaStream,
    ) -> CudaError,
    pub concat_swiglu_nvfp4_quant_bf16: unsafe extern "C" fn(
        *const c_void,
        *const c_void,
        *const c_void,
        *mut c_void,
        *mut c_void,
        *mut f32,
        i32,
        i32,
        i32,
        CudaStream,
    ) -> CudaError,
    pub nvfp4_quant_1pass_bf16: unsafe extern "C" fn(
        *const c_void,
        *const c_void,
        *mut c_void,
        *mut c_void,
        *const f32,
        i32,
        i32,
        CudaStream,
    ) -> CudaError,
    pub swiglu_nvfp4_quant_1pass_bf16: unsafe extern "C" fn(
        *const c_void,
        *const c_void,
        *mut c_void,
        *mut c_void,
        *const f32,
        i32,
        i32,
        CudaStream,
    ) -> CudaError,
    pub concat_swiglu_nvfp4_quant_1pass_bf16: unsafe extern "C" fn(
        *const c_void,
        *const c_void,
        *const c_void,
        *mut c_void,
        *mut c_void,
        *const f32,
        i32,
        i32,
        i32,
        CudaStream,
    ) -> CudaError,
    pub adaln_nvfp4_quant_1pass_bf16: unsafe extern "C" fn(
        *const c_void,
        *const c_void,
        *const c_void,
        *const c_void,
        *const c_void,
        i32,
        *const c_void,
        *mut c_void,
        *mut c_void,
        *const f32,
        i32,
        i32,
        f32,
        CudaStream,
    ) -> CudaError,
    pub nvfp4_scale_copy_dev:
        unsafe extern "C" fn(*const f32, *mut f32, f32, CudaStream) -> CudaError,
    pub nvfp4_gemm_bf16: unsafe extern "C" fn(
        *mut c_void,
        *const c_void,
        *const c_void,
        *const c_void,
        *const c_void,
        *const f32,
        f32,
        *mut f32,
        *const c_void,
        *mut c_void,
        *mut c_void,
        usize,
        i32,
        i32,
        i32,
        CudaStream,
    ) -> CudaError,
    pub gated_residual_add_bf16: unsafe extern "C" fn(
        *mut c_void,
        *const c_void,
        *const c_void,
        i32,
        i32,
        CudaStream,
    ) -> CudaError,
    pub adaln_bf16: unsafe extern "C" fn(
        *const c_void,
        *const c_void,
        *const c_void,
        *mut c_void,
        i32,
        i32,
        f32,
        CudaStream,
    ) -> CudaError,
    pub silu_bf16: unsafe extern "C" fn(*const c_void, *mut c_void, i32, CudaStream) -> CudaError,
    pub add_bf16: unsafe extern "C" fn(
        *const c_void,
        *const c_void,
        *mut c_void,
        i32,
        CudaStream,
    ) -> CudaError,
    pub sub_bf16: unsafe extern "C" fn(
        *const c_void,
        *const c_void,
        *mut c_void,
        i32,
        CudaStream,
    ) -> CudaError,
    pub fbc_delta_l1_bf16: unsafe extern "C" fn(
        *const c_void,
        *const c_void,
        *const c_void,
        *mut f32,
        i32,
        CudaStream,
    ) -> CudaError,
    pub transpose_2d_bf16:
        unsafe extern "C" fn(*const c_void, *mut c_void, i32, i32, CudaStream) -> CudaError,
}

#[derive(Clone, Copy)]
pub struct CoreDitSymbols {
    pub nvfp4_is_supported: unsafe extern "C" fn() -> i32,
    pub flux3_create: unsafe extern "C" fn(*const c_char, *mut *mut FditFlux3Engine) -> i32,
    pub flux3_set_attn_mode: unsafe extern "C" fn(*mut FditFlux3Engine, i32, f32, i32),
    pub flux3_set_sparge_sim: unsafe extern "C" fn(*mut FditFlux3Engine, f32),
    pub flux3_set_attn_callback:
        unsafe extern "C" fn(*mut FditFlux3Engine, FditAttnCallback, *mut c_void),
    pub flux3_set_fbc: unsafe extern "C" fn(*mut FditFlux3Engine, f32, i32),
    pub flux3_reset_fbc: unsafe extern "C" fn(*mut FditFlux3Engine),
    pub flux3_get_fbc_skips: unsafe extern "C" fn(*const FditFlux3Engine) -> i32,
    pub flux3_get_fbc_last_l1: unsafe extern "C" fn(*const FditFlux3Engine) -> f32,
    pub flux3_get_stats: unsafe extern "C" fn(*const FditFlux3Engine, *mut FditFlux3Stats) -> i32,
    pub flux3_set_step_cache: unsafe extern "C" fn(*mut FditFlux3Engine, i32, i32, i32, f32),
    pub flux3_get_step_cache_stats:
        unsafe extern "C" fn(*const FditFlux3Engine, *mut FditStepCacheStats) -> i32,
    pub flux3_step_cache_boundary: unsafe extern "C" fn(*mut FditFlux3Engine),
    pub flux3_forward: unsafe extern "C" fn(
        *mut FditFlux3Engine,
        *const c_void,
        i32,
        i32,
        f32,
        f32,
        *const c_void,
        i32,
        i32,
        *mut c_void,
        CudaStream,
    ) -> i32,
    pub flux2_set_ref_latents: unsafe extern "C" fn(
        *mut FditFlux3Engine,
        *const *const c_void,
        *const i32,
        *const i32,
        i32,
        i32,
        f32,
        CudaStream,
    ) -> i32,
    pub flux2_clear_ref_kv: unsafe extern "C" fn(*mut FditFlux3Engine),
    pub flux3_destroy: unsafe extern "C" fn(*mut FditFlux3Engine),
    pub flux2_vae_create: unsafe extern "C" fn(*const c_char, *mut *mut FditFlux2Vae) -> i32,
    pub flux2_vae_decode_hann_rgb8: unsafe extern "C" fn(
        *mut FditFlux2Vae,
        *const c_void,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        f32,
        *mut u8,
        CudaStream,
    ) -> i32,
    pub flux2_vae_get_stats:
        unsafe extern "C" fn(*const FditFlux2Vae, *mut FditFlux2VaeStats) -> i32,
    pub flux2_vae_destroy: unsafe extern "C" fn(*mut FditFlux2Vae),
    pub euler_step_f32_bf16:
        unsafe extern "C" fn(*mut f32, *const c_void, *mut c_void, f32, i64, CudaStream) -> c_int,
}

#[derive(Clone, Copy)]
pub struct Qwen3TeSymbols {
    pub create:
        unsafe extern "C" fn(*const c_char, i32, *const i32, i32, *mut *mut FditQwen3Te) -> i32,
    pub get_info: unsafe extern "C" fn(*const FditQwen3Te, *mut FditQwen3TeInfo) -> i32,
    pub encode_ids: unsafe extern "C" fn(
        *mut FditQwen3Te,
        *const i32,
        *const u8,
        i32,
        *mut c_void,
        i32,
        CudaStream,
    ) -> i32,
    pub unload: unsafe extern "C" fn(*mut FditQwen3Te),
    pub destroy: unsafe extern "C" fn(*mut FditQwen3Te),
}

#[derive(Clone, Copy)]
pub struct VaeExtSymbols {
    pub load_encoder: unsafe extern "C" fn(*mut FditFlux2Vae) -> i32,
    pub unload_encoder: unsafe extern "C" fn(*mut FditFlux2Vae),
    pub encode_f32: unsafe extern "C" fn(
        *mut FditFlux2Vae,
        *const f32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        f32,
        i32,
        i32,
        *mut c_void,
        i32,
        CudaStream,
    ) -> i32,
    pub encode_u8: unsafe extern "C" fn(
        *mut FditFlux2Vae,
        *const u8,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        f32,
        i32,
        i32,
        *mut c_void,
        i32,
        CudaStream,
    ) -> i32,
    pub decode_hann_f16: unsafe extern "C" fn(
        *mut FditFlux2Vae,
        *const c_void,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        f32,
        i32,
        i32,
        i32,
        *mut u16,
        CudaStream,
    ) -> i32,
    pub decode_strip_stream: unsafe extern "C" fn(
        *mut FditFlux2Vae,
        *const c_void,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        f32,
        i32,
        i32,
        i32,
        FditVaeEmitRowsFn,
        *mut c_void,
        CudaStream,
    ) -> i32,
    pub decode_hann_rgb8_ext: unsafe extern "C" fn(
        *mut FditFlux2Vae,
        *const c_void,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        f32,
        i32,
        i32,
        *mut u8,
        CudaStream,
    ) -> i32,
    pub get_ext_stats: unsafe extern "C" fn(*const FditFlux2Vae, *mut FditFlux2VaeExtStats) -> i32,
}

#[derive(Clone, Copy)]
pub struct DarkroomFxSymbols {
    pub default_params: unsafe extern "C" fn() -> FditDarkroomParams,
    pub identity_params: unsafe extern "C" fn() -> FditDarkroomParams,
    pub params_from_studio: unsafe extern "C" fn(f32, f32, f32, i32) -> FditDarkroomParams,
    pub ws_bytes: unsafe extern "C" fn(i32, i32) -> usize,
    pub apply_f32: unsafe extern "C" fn(
        *const f32,
        *mut f32,
        *const f32,
        i32,
        i32,
        i32,
        i32,
        i32,
        *const FditDarkroomParams,
        *mut c_void,
        usize,
        CudaStream,
    ) -> CudaError,
    pub apply_f16: unsafe extern "C" fn(
        *const u16,
        *mut u16,
        *const f32,
        i32,
        i32,
        i32,
        i32,
        i32,
        *const FditDarkroomParams,
        *mut c_void,
        usize,
        CudaStream,
    ) -> CudaError,
    pub process_host_striped_f32: unsafe extern "C" fn(
        *const f32,
        *mut f32,
        *const f32,
        i32,
        i32,
        i32,
        *const FditDarkroomParams,
        *mut usize,
        CudaStream,
    ) -> CudaError,
    pub process_host_striped_f16: unsafe extern "C" fn(
        *const u16,
        *mut u16,
        *const f32,
        i32,
        i32,
        i32,
        *const FditDarkroomParams,
        *mut usize,
        CudaStream,
    ) -> CudaError,
    pub lut3d_load_cube: unsafe extern "C" fn(*const c_char, *mut FditLut3d) -> i32,
    pub lut3d_upload: unsafe extern "C" fn(*mut FditLut3d, CudaStream) -> CudaError,
    pub lut3d_free: unsafe extern "C" fn(*mut FditLut3d),
    pub lut3d_apply_f32: unsafe extern "C" fn(
        *const f32,
        *mut f32,
        i32,
        i32,
        *const FditLut3d,
        f32,
        CudaStream,
    ) -> CudaError,
    pub f32_to_f16_bits: unsafe extern "C" fn(f32) -> u16,
    pub f16_bits_to_f32: unsafe extern "C" fn(u16) -> f32,
    pub exr_write_f16: unsafe extern "C" fn(*const c_char, *const u16, i32, i32) -> i32,
    pub exr_write_f32_as_f16: unsafe extern "C" fn(*const c_char, *const f32, i32, i32) -> i32,
    pub exr_stream_open: unsafe extern "C" fn(*const c_char, i32, i32) -> *mut FditExrStream,
    pub exr_stream_write_rows: unsafe extern "C" fn(*mut FditExrStream, *const u16, i32) -> i32,
    pub exr_stream_write_rows_f32: unsafe extern "C" fn(*mut FditExrStream, *const f32, i32) -> i32,
    pub exr_stream_close: unsafe extern "C" fn(*mut FditExrStream) -> i32,
    pub exr_read_f16:
        unsafe extern "C" fn(*const c_char, *mut i32, *mut i32, *mut u16, usize) -> i32,
    pub exr_read_row_f16:
        unsafe extern "C" fn(*const c_char, i32, *mut i32, *mut i32, *mut u16, usize) -> i32,
    pub rubric_eval_rgb_f32: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        i32,
        i32,
        i32,
        *mut FditRubricResult,
    ) -> i32,
}

#[derive(Clone, Copy)]
pub struct LoraFoldSymbols {
    pub options_default: unsafe extern "C" fn(*mut FditLoraFoldOptions),
    pub parse_spec: unsafe extern "C" fn(*const c_char, *mut c_char, usize, *mut f32) -> i32,
    pub dry_run: unsafe extern "C" fn(
        *const c_char,
        *const *const c_char,
        *const f32,
        i32,
        *mut i32,
        *mut i32,
        *mut c_char,
        usize,
    ) -> i32,
    pub fold_convrot: unsafe extern "C" fn(
        *const c_char,
        *const *const c_char,
        *const f32,
        i32,
        *const c_char,
        *const FditLoraFoldOptions,
        FditLoraProgressCb,
        *mut c_void,
        *mut FditLoraFoldStats,
    ) -> i32,
}

#[derive(Clone, Copy)]
pub struct OpticalV4Symbols {
    pub vae_despike_default_config: unsafe extern "C" fn(*mut FditVaeDespikeConfig),
    pub vae_despike_ws_bytes: unsafe extern "C" fn(i32, i32, i32) -> usize,
    pub vae_despike_rgb_f32: unsafe extern "C" fn(
        *const f32,
        *mut f32,
        i32,
        i32,
        *const FditVaeDespikeConfig,
        *mut c_void,
        usize,
        *mut u64,
        CudaStream,
    ) -> i32,
    pub flux2_vae_set_despike:
        unsafe extern "C" fn(*mut FditFlux2Vae, i32, *const FditVaeDespikeConfig) -> i32,
    pub flux2_vae_get_despike: unsafe extern "C" fn(*const FditFlux2Vae) -> i32,
    pub quantize_rgb_f32_to_u8_tpdf: unsafe extern "C" fn(
        *const f32,
        *mut u8,
        i32,
        i32,
        i32,
        i32,
        i32,
        u32,
        i32,
        CudaStream,
    ) -> i32,
    pub seedvr2_opt_default_config: unsafe extern "C" fn(*mut FditSeedvr2OptConfig),
    pub seedvr2_set_default_opt_config: unsafe extern "C" fn(*const FditSeedvr2OptConfig) -> i32,
    pub seedvr2_get_default_opt_config: unsafe extern "C" fn(*mut FditSeedvr2OptConfig) -> i32,
    pub seedvr2_resolve_upscale_knobs:
        unsafe extern "C" fn(*const FditSeedVr2UpscaleParams, *mut f32, *mut f32) -> i32,
    pub seedvr2_upscale_rgb8_opt: unsafe extern "C" fn(
        *const c_char,
        *const c_char,
        *const u8,
        i32,
        i32,
        *const FditSeedVr2UpscaleParams,
        *const FditSeedvr2OptConfig,
        *mut u8,
        *mut FditSeedVr2UpscaleStats,
        CudaStream,
    ) -> i32,
    pub seedvr2_resize_mitchell_rgb8_to_f32:
        unsafe extern "C" fn(*const u8, i32, i32, *mut f32, i32, i32, f32, i32) -> i32,
    pub seedvr2_latent_soft_knee_f32:
        unsafe extern "C" fn(*mut f32, i32, i32, i32, f32, f32, i32, CudaStream) -> i32,
    pub default_config: unsafe extern "C" fn(*mut FditOpticalV4Config, i32),
    pub resize_mks2021_ws_bytes: unsafe extern "C" fn(i32, i32, i32, i32) -> usize,
    pub resize_mks2021_linear_f32: unsafe extern "C" fn(
        *const f32,
        i32,
        i32,
        *mut f32,
        i32,
        i32,
        f32,
        f32,
        *mut c_void,
        usize,
        CudaStream,
    ) -> i32,
    pub ws_bytes: unsafe extern "C" fn(i32, i32, i32, i32) -> usize,
    pub apply_f32: unsafe extern "C" fn(
        *const f32,
        i32,
        i32,
        *const f32,
        i32,
        i32,
        *mut f32,
        i32,
        i32,
        *const FditOpticalV4Config,
        *mut c_void,
        usize,
        CudaStream,
    ) -> i32,
    pub rubric_eval_rgb_f32: unsafe extern "C" fn(
        *const f32,
        i32,
        i32,
        i32,
        *const i32,
        i32,
        *const FditFaceRoi,
        i32,
        *mut FditOpticalRubric,
    ) -> i32,
    pub ot_tone_curve_default_config: unsafe extern "C" fn(*mut FditOtToneCurveConfig),
    pub ot_tone_curve_build_knots_f32: unsafe extern "C" fn(*const f32, i32, f32, *mut f32) -> i32,
    pub ot_tone_curve_rgb_f32: unsafe extern "C" fn(
        *const f32,
        *mut f32,
        i32,
        i32,
        *const f32,
        *const f32,
        i32,
        i32,
        *const f32,
        *const FditOtToneCurveConfig,
        CudaStream,
    ) -> i32,
    pub helmlab_metric_xyz_to_lab_f64: unsafe extern "C" fn(*const f64, *mut f64, i64) -> i32,
    pub helmlab_metric_lab_to_xyz_f64: unsafe extern "C" fn(*const f64, *mut f64, i64) -> i32,
    pub helmlab_gen_xyz_to_lab_f64: unsafe extern "C" fn(*const f64, *mut f64, i64) -> i32,
    pub helmlab_gen_lab_to_xyz_f64: unsafe extern "C" fn(*const f64, *mut f64, i64) -> i32,
    pub helmlab_delta_e_rgb_f32:
        unsafe extern "C" fn(*const f32, *const f32, *mut f32, i32, i32, i32, CudaStream) -> i32,
    pub helmlab_grade_default_config: unsafe extern "C" fn(*mut FditHelmlabGradeConfig),
    pub helmlab_gen_grade_rgb_f32: unsafe extern "C" fn(
        *const f32,
        *mut f32,
        i32,
        i32,
        *const f32,
        *const FditHelmlabGradeConfig,
        CudaStream,
    ) -> i32,
    pub pore_graft_default_config: unsafe extern "C" fn(*mut FditPoreGraftConfig),
    pub pore_graft_workspace_bytes: unsafe extern "C" fn(i32, i32, i32) -> i64,
    pub pore_graft_rgb_f32: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        *mut c_void,
        i64,
        i32,
        i32,
        *const FditPoreGraftConfig,
        CudaStream,
    ) -> i32,
    pub cofb_oklch_mix_rgb_f32: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        i32,
        i32,
        f32,
        f32,
        f32,
        i32,
        CudaStream,
    ) -> i32,
    pub halo_3d_default_config: unsafe extern "C" fn(*mut FditHalo3DConfig),
    pub halo_3d_render_rgb_f32: unsafe extern "C" fn(
        *const f32,
        *mut f32,
        *const f32,
        *const f32,
        i32,
        i32,
        *const FditHalo3DConfig,
        CudaStream,
    ) -> i32,
    // Wave FD-W16c/W17/W18 exports (vision3 grain / crystal grade / vision metrics /
    // mask bank / spatial LUT), resolved with the same required-sym convention as halo_3d.
    pub vision3_grain_default_config: unsafe extern "C" fn(*mut FditVision3GrainConfig),
    pub vision3_grain_rgb_f32: unsafe extern "C" fn(
        *const f32,
        *mut f32,
        *mut f32,
        *const f32,
        i32,
        i32,
        *const FditVision3GrainConfig,
        CudaStream,
    ) -> i32,
    pub crystal_grade_default_config: unsafe extern "C" fn(*mut FditCrystalGradeConfig),
    pub crystal_grade_rgb_f32: unsafe extern "C" fn(
        *const f32,
        *mut f32,
        *const f32,
        *const f32,
        i32,
        i32,
        *const FditCrystalGradeConfig,
        CudaStream,
    ) -> i32,
    pub vision_metrics_default_config: unsafe extern "C" fn(*mut FditVisionMetricsConfig),
    pub vision_metrics_analyze_rgb_f32: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        i32,
        i32,
        *const FditVisionMetricsConfig,
        *mut FditVisionMetricsResult,
        CudaStream,
    ) -> i32,
    pub mask_bank_default_configs: unsafe extern "C" fn(
        *mut FditLumaMaskConfig,
        *mut FditColorQualConfig,
        *mut FditMaskedGradeConfig,
    ),
    pub luma_mask_f32: unsafe extern "C" fn(
        *const f32,
        *mut f32,
        i32,
        i32,
        *const FditLumaMaskConfig,
        CudaStream,
    ) -> i32,
    pub color_qualifier_mask_f32: unsafe extern "C" fn(
        *const f32,
        *mut f32,
        i32,
        i32,
        *const FditColorQualConfig,
        CudaStream,
    ) -> i32,
    pub mask_algebra_f32: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *mut f32,
        i32,
        i32,
        i32,
        f32,
        CudaStream,
    ) -> i32,
    pub masked_grade_rgb_f32: unsafe extern "C" fn(
        *const f32,
        *mut f32,
        *const f32,
        *const f32,
        i32,
        i32,
        *const FditMaskedGradeConfig,
        CudaStream,
    ) -> i32,
    pub spatial_lut_default_config: unsafe extern "C" fn(*mut FditSpatialLutConfig),
    pub spatial_lut_apply_rgb_f32: unsafe extern "C" fn(
        *const f32,
        *mut f32,
        *const f32,
        *const f32,
        *const f32,
        i32,
        i32,
        *const FditSpatialLutConfig,
        CudaStream,
    ) -> i32,
    // ---- Wave FD-W16b Optical Fingerprint (fdit_optical_fingerprint.h) ----
    pub optical_fingerprint_default_config: unsafe extern "C" fn(*mut FditOpticalFingerprintConfig),
    pub optical_fingerprint_estimate_f32: unsafe extern "C" fn(
        *const f32,
        *const f32,
        i32,
        i32,
        *const FditOpticalFingerprintConfig,
        *mut FditOpticalFingerprintResult,
        *mut f32,
        CudaStream,
    ) -> i32,
    // ---- Wave FD-W18d Mask Feather (fdit_mask_feather.h) ----
    pub mask_feather_default_config: unsafe extern "C" fn(*mut FditMaskFeatherConfig),
    pub mask_feather_workspace_bytes: unsafe extern "C" fn(i32, i32) -> usize,
    pub mask_feather_f32: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        *mut f32,
        usize,
        i32,
        i32,
        *const FditMaskFeatherConfig,
        CudaStream,
    ) -> i32,
    // ---- Wave FD-W18f Editorial Grade (fdit_editorial_grade.h) ----
    pub editorial_grade_default_config: unsafe extern "C" fn(*mut FditEditorialGradeConfig),
    pub editorial_grade_rgb_f32: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        i32,
        i32,
        *const FditEditorialGradeConfig,
        CudaStream,
    ) -> i32,
}

#[derive(Clone, Copy)]
pub struct SamplersSymbols {
    pub beta_ppf_f64: unsafe extern "C" fn(f64, f64, f64) -> f64,
    pub sched_default_params: unsafe extern "C" fn(*mut FditSchedParams),
    pub build_sigmas_f64: unsafe extern "C" fn(i32, *const FditSchedParams, *mut f64) -> i32,
    pub build_sigmas_f32: unsafe extern "C" fn(i32, *const FditSchedParams, *mut f32) -> i32,
    pub slice_sigmas_denoise_f64:
        unsafe extern "C" fn(*const f64, i32, f64, f64, *mut f64, i32, *mut i32) -> i32,
    pub slice_sigmas_denoise_f32:
        unsafe extern "C" fn(*const f32, i32, f32, f32, *mut f32, i32, *mut i32) -> i32,
    pub sampler_default_config: unsafe extern "C" fn(*mut FditSamplerConfig),
    pub sampler_plan_step: unsafe extern "C" fn(
        *const FditSamplerConfig,
        *const f64,
        i32,
        i32,
        i32,
        *mut FditSamplerStepPlan,
    ) -> i32,
    pub vel_to_x0_f32:
        unsafe extern "C" fn(*const f32, *const c_void, i32, f32, *mut f32, i64, CudaStream) -> i32,
    pub sampler_affine_step_f32: unsafe extern "C" fn(
        *const f32,
        *mut f32,
        f32,
        *const c_void,
        i32,
        f32,
        *const f32,
        f32,
        *const f32,
        f32,
        *const f32,
        f32,
        *const f32,
        i32,
        i32,
        *mut c_void,
        i64,
        CudaStream,
    ) -> i32,
    pub sampler_state_create:
        unsafe extern "C" fn(*const FditSamplerConfig, i64, *mut *mut FditSamplerState) -> i32,
    pub sampler_state_reset: unsafe extern "C" fn(*mut FditSamplerState) -> i32,
    pub sampler_state_destroy: unsafe extern "C" fn(*mut FditSamplerState),
    pub sampler_step: unsafe extern "C" fn(
        *mut FditSamplerState,
        *const f64,
        i32,
        i32,
        i32,
        *mut f32,
        *const c_void,
        i32,
        *const f32,
        *const f32,
        i32,
        i32,
        *mut f32,
        *mut c_void,
        CudaStream,
    ) -> i32,
    pub guidance_cfg_zero_star_f32: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *mut f32,
        i64,
        f32,
        i32,
        f32,
        *mut c_void,
        usize,
        *mut f32,
        CudaStream,
    ) -> i32,
    pub guidance_apg_f32: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *mut f32,
        *mut f32,
        i64,
        f32,
        f32,
        f32,
        f32,
        *mut c_void,
        usize,
        CudaStream,
    ) -> i32,
    pub guidance_fresca_dog_f32: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *mut f32,
        i32,
        i32,
        i32,
        f32,
        f32,
        f32,
        *mut c_void,
        usize,
        CudaStream,
    ) -> i32,
    pub noise_init_rf_f32:
        unsafe extern "C" fn(*mut f32, i32, i32, i32, u64, u64, i32, f32, CudaStream) -> i32,
    pub rf_renoise_f32: unsafe extern "C" fn(
        *const f32,
        *const f32,
        f32,
        *const f32,
        i32,
        i32,
        *mut f32,
        *mut c_void,
        i64,
        CudaStream,
    ) -> i32,
    pub fcedit_default_config: unsafe extern "C" fn(*mut FditFcEditConfig),
    pub fcedit_step_f32: unsafe extern "C" fn(
        *const FditFcEditConfig,
        *mut f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        i32,
        i32,
        i32,
        f32,
        f32,
        f32,
        *mut c_void,
        usize,
        CudaStream,
    ) -> i32,
    pub decflow_default_config: unsafe extern "C" fn(*mut FditDecFlowConfig),
    pub decflow_accum_prior_f32: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *mut f32,
        i32,
        i32,
        i32,
        i32,
        f32,
        CudaStream,
    ) -> i32,
    pub decflow_build_mask_f32: unsafe extern "C" fn(
        *const FditDecFlowConfig,
        *const f32,
        *mut f32,
        *mut f32,
        i32,
        i32,
        i32,
        CudaStream,
    ) -> i32,
    pub decflow_apply_update_f32: unsafe extern "C" fn(
        *const FditDecFlowConfig,
        *mut f32,
        *const f32,
        *const f32,
        *const f32,
        i32,
        i32,
        i32,
        f32,
        CudaStream,
    ) -> i32,
}

#[derive(Clone, Copy)]
pub struct EditOpsSymbols {
    pub flux3_has_image_cond: unsafe extern "C" fn(*const FditFlux3Engine) -> i32,
    pub flux3_set_ref_latents: unsafe extern "C" fn(
        *mut FditFlux3Engine,
        *const *const c_void,
        *const i32,
        *const i32,
        i32,
        i32,
        CudaStream,
    ) -> i32,
    pub flux3_clear_ref_latents: unsafe extern "C" fn(*mut FditFlux3Engine),
    pub plan_inpaint_roi:
        unsafe extern "C" fn(i32, i32, *const f32, f32, i32, f32, i32, *mut FditEditRoi) -> i32,
    pub crop_resize_f16: unsafe extern "C" fn(
        *const c_void,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        *mut c_void,
        i32,
        i32,
        CudaStream,
    ) -> i32,
    pub feather_mask_f32:
        unsafe extern "C" fn(*const f32, *mut f32, i32, i32, i32, f32, CudaStream) -> i32,
    pub prepare_outpaint_f16: unsafe extern "C" fn(
        *const c_void,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        f32,
        f32,
        f32,
        f32,
        f32,
        *mut c_void,
        *mut f32,
        CudaStream,
    ) -> i32,
    pub laplacian_scratch_bytes: unsafe extern "C" fn(i32, i32, i32) -> usize,
    pub laplacian_blend_f16: unsafe extern "C" fn(
        *const c_void,
        *const c_void,
        *const f32,
        *mut c_void,
        i32,
        i32,
        i32,
        *mut c_void,
        usize,
        CudaStream,
    ) -> i32,
    pub paste_roi_blend_f16: unsafe extern "C" fn(
        *const c_void,
        *const c_void,
        *const f32,
        *mut c_void,
        i32,
        i32,
        *const FditEditRoi,
        i32,
        CudaStream,
    ) -> i32,
    pub compose_default_config: unsafe extern "C" fn(*mut FditEditComposeConfig),
    pub compose_scratch_bytes:
        unsafe extern "C" fn(i32, i32, *const FditEditComposeConfig) -> usize,
    pub compose_seamless_f16: unsafe extern "C" fn(
        *const c_void,
        *const c_void,
        *const f32,
        *mut c_void,
        i32,
        i32,
        *const FditEditComposeConfig,
        *mut c_void,
        usize,
        *mut FditEditSeamMetrics,
        CudaStream,
    ) -> i32,
    pub soft_inpaint_step_f32_bf16: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        f32,
        f32,
        f32,
        *mut f32,
        *mut c_void,
        i32,
        i32,
        i32,
        CudaStream,
    ) -> i32,
    pub eval_seam_metrics_f16: unsafe extern "C" fn(
        *const c_void,
        *const c_void,
        *const f32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        *mut FditEditSeamMetrics,
        CudaStream,
    ) -> i32,
}

#[derive(Clone, Copy)]
pub struct AlphaMattingSymbols {
    pub decoder_create:
        unsafe extern "C" fn(*const c_char, f32, i32, *mut *mut FditAlphaDecoder) -> i32,
    pub decoder_get_info:
        unsafe extern "C" fn(*const FditAlphaDecoder, *mut FditAlphaDecoderInfo) -> i32,
    pub decoder_run_from_taps_f32: unsafe extern "C" fn(
        *mut FditAlphaDecoder,
        *const FditAlphaVaeTaps,
        i32,
        i32,
        *mut f32,
        *mut f32,
        i32,
        CudaStream,
    ) -> i32,
    pub decoder_ea_score_to_alpha_f32:
        unsafe extern "C" fn(*const f32, *mut f32, i64, CudaStream) -> i32,
    pub decoder_destroy: unsafe extern "C" fn(*mut FditAlphaDecoder),
    pub foreground_ml_default_config: unsafe extern "C" fn(*mut FditForegroundMlConfig),
    pub estimate_foreground_ml_ws_bytes: unsafe extern "C" fn(i32, i32) -> usize,
    pub estimate_foreground_ml_f16: unsafe extern "C" fn(
        *const c_void,
        *mut c_void,
        *mut c_void,
        i32,
        i32,
        *const FditForegroundMlConfig,
        *mut c_void,
        usize,
        CudaStream,
    ) -> i32,
    pub guided_refine_ws_bytes: unsafe extern "C" fn(i32, i32) -> usize,
    pub guided_refine_f32: unsafe extern "C" fn(
        *const c_void,
        *const f32,
        *mut f32,
        i32,
        i32,
        i32,
        i32,
        f32,
        i32,
        *mut c_void,
        usize,
        CudaStream,
    ) -> i32,
    pub premultiply_f16:
        unsafe extern "C" fn(*const c_void, *const f32, *mut c_void, i32, i32, CudaStream) -> i32,
    pub unpremultiply_f16:
        unsafe extern "C" fn(*const c_void, *mut c_void, i32, i32, f32, CudaStream) -> i32,
    pub defringe_f16:
        unsafe extern "C" fn(*const c_void, *mut c_void, i32, i32, f32, i32, CudaStream) -> i32,
    pub checkerboard_f16: unsafe extern "C" fn(
        *const c_void,
        *mut c_void,
        i32,
        i32,
        i32,
        f32,
        f32,
        i32,
        CudaStream,
    ) -> i32,
    pub pack_rgba8_from_f16:
        unsafe extern "C" fn(*const c_void, *mut u8, i32, i32, i32, i32, CudaStream) -> i32,
    pub pack_rgba16_from_f16:
        unsafe extern "C" fn(*const c_void, *mut u16, i32, i32, i32, CudaStream) -> i32,
}

// ---- Exact #[repr(C)] structs mirroring fdit_optical_latents.h (Wave 2-D) ----

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct FditConceptConfig {
    pub mode: i32,
    pub num_concepts: i32,
    pub span_starts: [i32; FDIT_CONCEPT_MAX_CONCEPTS as usize],
    pub span_ends: [i32; FDIT_CONCEPT_MAX_CONCEPTS as usize],
    pub layer_mask: u64,
    pub t_min: f32,
    pub t_max: f32,
    pub temperature: f32,
    pub step_weight: f32,
    pub cosine_sim: i32,
}

impl FditConceptConfig {
    /// Deterministic CPU mirror of `fdit_concept_default_config` (Mode A, auto layer_mask=0,
    /// t in [0.0, 0.95], temperature=0.07f, step_weight=1.0f, cosine_sim=1).
    pub fn default_cpu() -> Self {
        Self {
            mode: FDIT_CONCEPT_MODE_PROMPT_SPANS,
            num_concepts: 0,
            span_starts: [0; FDIT_CONCEPT_MAX_CONCEPTS as usize],
            span_ends: [0; FDIT_CONCEPT_MAX_CONCEPTS as usize],
            layer_mask: 0,
            t_min: 0.0,
            t_max: 0.95,
            temperature: 0.07,
            step_weight: 1.0,
            cosine_sim: 1,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct FditConceptStats {
    pub enabled: i32,
    pub mode: i32,
    pub num_concepts: i32,
    pub lat_h: i32,
    pub lat_w: i32,
    pub accum_steps: i32,
    pub accum_taps: i32,
    pub total_weight: f32,
    pub effective_mask: u64,
    pub extra_vram_bytes: usize,
}

#[derive(Clone, Copy)]
pub struct ConceptAttentionSymbols {
    pub concept_default_config: unsafe extern "C" fn(*mut FditConceptConfig),
    pub flux3_concept_enable: unsafe extern "C" fn(
        *mut FditFlux3Engine,
        *const FditConceptConfig,
        *const c_void,
        i32,
        i32,
        CudaStream,
    ) -> i32,
    pub flux3_concept_reset: unsafe extern "C" fn(*mut FditFlux3Engine, CudaStream) -> i32,
    pub flux3_concept_clear: unsafe extern "C" fn(*mut FditFlux3Engine),
    pub flux3_concept_get_stats:
        unsafe extern "C" fn(*const FditFlux3Engine, *mut FditConceptStats) -> i32,
    pub flux3_concept_get_maps_f32:
        unsafe extern "C" fn(*const FditFlux3Engine, *mut f32, usize, i32, i32, CudaStream) -> i32,
}

// ---- Wave 2A: E1-v2c edit ops (18 symbols), FLUX.2/3 Ref-KV/NAG/DyPE/Eraser (10), SeedVR2 (15), MiniMax H3 (19) ----

#[derive(Clone, Copy)]
pub struct E1v2cEditSymbols {
    pub eraser_default_config: unsafe extern "C" fn(*mut FditAttentiveEraserConfig),
    pub euler_step_masked_f32_bf16: unsafe extern "C" fn(
        *mut f32,
        *const c_void,
        *const c_void,
        *const f32,
        *const c_void,
        *const c_void,
        *const f32,
        *mut c_void,
        f32,
        f32,
        i32,
        i32,
        CudaStream,
    ) -> i32,
    pub lanpaint_default_config: unsafe extern "C" fn(*mut FditLanPaintConfig),
    pub lanpaint_plan_step:
        unsafe extern "C" fn(*const FditLanPaintConfig, f64, *mut FditLanPaintStepPlan) -> i32,
    pub lanpaint_inner_step_f32: unsafe extern "C" fn(
        *const FditLanPaintStepPlan,
        *const f32,
        *const f32,
        *const c_void,
        i32,
        *const f32,
        *const f32,
        i32,
        i32,
        i32,
        u64,
        u64,
        *mut f32,
        *mut f32,
        *mut c_void,
        i64,
        CudaStream,
    ) -> i32,
    pub guidance_sarg_f32: unsafe extern "C" fn(
        *const c_void,
        *const c_void,
        i32,
        f32,
        f32,
        *const f32,
        i32,
        i32,
        *mut f32,
        *mut c_void,
        i64,
        CudaStream,
    ) -> i32,
    pub concept_score_accum_bf16: unsafe extern "C" fn(
        *const c_void,
        *const c_void,
        *mut f32,
        i32,
        i32,
        i32,
        f32,
        f32,
        i32,
        i32,
        CudaStream,
    ) -> i32,
    pub concept_guided_scratch_bytes: unsafe extern "C" fn(i32, i32) -> usize,
    pub concept_guided_upsample_f32: unsafe extern "C" fn(
        *const f32,
        i32,
        i32,
        *const f32,
        i32,
        i32,
        i32,
        f32,
        *mut f32,
        *mut c_void,
        usize,
        CudaStream,
    ) -> i32,
    pub concept_fuse_face_masks_f32: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        *mut f32,
        i64,
        f32,
        CudaStream,
    ) -> i32,
    pub fluxspace_orthogonalize_f32:
        unsafe extern "C" fn(*mut f32, i32, i32, i32, f32, *mut i32, CudaStream) -> i32,
    pub fluxspace_steer_bf16: unsafe extern "C" fn(
        *const c_void,
        *mut c_void,
        *const f32,
        *const f32,
        *const u8,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        f32,
        CudaStream,
    ) -> i32,
    pub fk_default_config: unsafe extern "C" fn(*mut FditFkConfig),
    pub fk_scratch_bytes: unsafe extern "C" fn(i32, i32, i32) -> usize,
    pub fk_x0_hat_f32:
        unsafe extern "C" fn(*const f32, *const c_void, i32, f32, *mut f32, i64, CudaStream) -> i32,
    pub fk_score_latent_f32: unsafe extern "C" fn(
        *const f32,
        *const f32,
        i32,
        i32,
        i32,
        *const FditFkConfig,
        *mut c_void,
        usize,
        *mut f32,
        *mut FditFkPotentials,
        CudaStream,
    ) -> i32,
    pub fk_select_and_resample: unsafe extern "C" fn(
        *const FditFkPotentials,
        *const f32,
        *const f32,
        i32,
        *const FditFkConfig,
        u64,
        *mut f32,
        *mut f32,
        *mut i32,
        *mut i32,
        *mut f32,
        *mut i32,
    ) -> i32,
    pub fk_gather_particles_f32: unsafe extern "C" fn(
        *const *const f32,
        *const *mut f32,
        *const i32,
        i32,
        i64,
        CudaStream,
    ) -> i32,
}

#[derive(Clone, Copy)]
pub struct FluxRefNagDypeSymbols {
    pub flux2_set_nag: unsafe extern "C" fn(
        *mut FditFlux3Engine,
        *const c_void,
        i32,
        i32,
        f32,
        f32,
        f32,
        i32,
        CudaStream,
    ) -> i32,
    pub flux2_clear_nag: unsafe extern "C" fn(*mut FditFlux3Engine),
    pub flux2_load_ref_kv:
        unsafe extern "C" fn(*mut FditFlux3Engine, *const c_char, CudaStream) -> i32,
    pub flux2_save_ref_kv: unsafe extern "C" fn(*const FditFlux3Engine, *const c_char) -> i32,
    pub flux2_set_ref_untwist: unsafe extern "C" fn(*mut FditFlux3Engine, f32, f32),
    pub flux3_set_dype: unsafe extern "C" fn(*mut FditFlux3Engine, i32, i32, i32, f32, f32, f32),
    pub flux3_eraser_enable: unsafe extern "C" fn(
        *mut FditFlux3Engine,
        *const FditAttentiveEraserConfig,
        *const f32,
        i32,
        i32,
        i32,
        CudaStream,
    ) -> i32,
    pub flux3_eraser_set_active: unsafe extern "C" fn(*mut FditFlux3Engine, i32) -> i32,
    pub flux3_eraser_clear: unsafe extern "C" fn(*mut FditFlux3Engine),
    pub flux3_eraser_get_stats:
        unsafe extern "C" fn(*mut FditFlux3Engine, *mut FditAttentiveEraserStats) -> i32,
}

#[derive(Clone, Copy)]
pub struct SeedVr2Symbols {
    pub vae_create: unsafe extern "C" fn(*const c_char, i32, *mut *mut FditSeedVr2Vae) -> i32,
    pub vae_encode_f32: unsafe extern "C" fn(
        *mut FditSeedVr2Vae,
        *const f32,
        i32,
        i32,
        i32,
        i32,
        *mut f32,
        *mut f32,
        CudaStream,
    ) -> i32,
    pub vae_decode_f32: unsafe extern "C" fn(
        *mut FditSeedVr2Vae,
        *const f32,
        i32,
        i32,
        i32,
        i32,
        *mut f32,
        *mut u8,
        CudaStream,
    ) -> i32,
    pub vae_decode_stream: unsafe extern "C" fn(
        *mut FditSeedVr2Vae,
        *const f32,
        i32,
        i32,
        i32,
        i32,
        FditSeedVr2RowCallback,
        *mut c_void,
        CudaStream,
    ) -> i32,
    pub vae_get_stats: unsafe extern "C" fn(*const FditSeedVr2Vae, *mut FditSeedVr2VaeStats) -> i32,
    pub vae_destroy: unsafe extern "C" fn(*mut FditSeedVr2Vae),
    pub dit_default_config: unsafe extern "C" fn(*mut FditSeedVr2DitConfig),
    pub dit_create: unsafe extern "C" fn(
        *const c_char,
        *const FditSeedVr2DitConfig,
        *mut *mut FditSeedVr2Dit,
    ) -> i32,
    pub dit_set_attn_mode: unsafe extern "C" fn(*mut FditSeedVr2Dit, i32),
    pub dit_forward_f32: unsafe extern "C" fn(
        *mut FditSeedVr2Dit,
        *const f32,
        *const f32,
        i32,
        i32,
        f32,
        *const f32,
        i32,
        *mut f32,
        CudaStream,
    ) -> i32,
    pub dit_get_stats: unsafe extern "C" fn(*const FditSeedVr2Dit, *mut FditSeedVr2DitStats) -> i32,
    pub dit_destroy: unsafe extern "C" fn(*mut FditSeedVr2Dit),
    pub color_fix_f32: unsafe extern "C" fn(
        *const f32,
        *const f32,
        i32,
        i32,
        i32,
        f32,
        *mut f32,
        CudaStream,
    ) -> i32,
    pub upscale_default_params: unsafe extern "C" fn(*mut FditSeedVr2UpscaleParams),
    pub upscale_rgb8: unsafe extern "C" fn(
        *const c_char,
        *const c_char,
        *const u8,
        i32,
        i32,
        *const FditSeedVr2UpscaleParams,
        *mut u8,
        *mut FditSeedVr2UpscaleStats,
        CudaStream,
    ) -> i32,
}

#[derive(Clone, Copy)]
pub struct MinimaxH3Symbols {
    pub vae_default_config: unsafe extern "C" fn(*mut FditMinimaxH3VaeConfig),
    pub vae_create: unsafe extern "C" fn(
        *const c_char,
        *const FditMinimaxH3VaeConfig,
        *mut *mut FditMinimaxH3Vae,
    ) -> i32,
    pub vae_decode_f32: unsafe extern "C" fn(
        *mut FditMinimaxH3Vae,
        *const f32,
        i32,
        i32,
        i32,
        *mut f32,
        *mut u8,
        CudaStream,
    ) -> i32,
    pub vae_decode_stream: unsafe extern "C" fn(
        *mut FditMinimaxH3Vae,
        *const f32,
        i32,
        i32,
        i32,
        FditMinimaxH3RowCallback,
        *mut c_void,
        CudaStream,
    ) -> i32,
    pub vae_get_stats:
        unsafe extern "C" fn(*const FditMinimaxH3Vae, *mut FditMinimaxH3VaeStats) -> i32,
    pub vae_destroy: unsafe extern "C" fn(*mut FditMinimaxH3Vae),
    pub refine_text_f32: unsafe extern "C" fn(
        *const c_char,
        i32,
        *const f32,
        i32,
        *mut f32,
        *mut FditMinimaxH3RefinerStats,
        CudaStream,
    ) -> i32,
    pub dit_default_config: unsafe extern "C" fn(*mut FditMinimaxH3DitConfig),
    pub sample_default_params: unsafe extern "C" fn(*mut FditMinimaxH3SampleParams),
    pub dit_create: unsafe extern "C" fn(
        *const c_char,
        *const FditMinimaxH3DitConfig,
        *mut *mut FditMinimaxH3Dit,
    ) -> i32,
    pub dit_refine_text_f32:
        unsafe extern "C" fn(*mut FditMinimaxH3Dit, *const f32, i32, *mut f32, CudaStream) -> i32,
    pub dit_unload_refiner: unsafe extern "C" fn(*mut FditMinimaxH3Dit),
    pub dit_set_attn_mode: unsafe extern "C" fn(*mut FditMinimaxH3Dit, i32),
    pub dit_get_pdd_sigmas: unsafe extern "C" fn(*const FditMinimaxH3Dit, i32, *mut f32) -> i32,
    pub dit_forward_f32: unsafe extern "C" fn(
        *mut FditMinimaxH3Dit,
        *const f32,
        i32,
        i32,
        f32,
        f32,
        *const f32,
        i32,
        i32,
        *const u8,
        *const FditMinimaxH3RefImage,
        i32,
        *mut f32,
        CudaStream,
    ) -> i32,
    pub dit_sample_pdd_f32: unsafe extern "C" fn(
        *mut FditMinimaxH3Dit,
        *const f32,
        i32,
        i32,
        *const f32,
        i32,
        i32,
        *const u8,
        *const f32,
        i32,
        *const u8,
        *const FditMinimaxH3RefImage,
        i32,
        *const FditMinimaxH3SampleParams,
        *mut f32,
        *mut FditMinimaxH3SampleStats,
        CudaStream,
    ) -> i32,
    pub dit_get_stats:
        unsafe extern "C" fn(*const FditMinimaxH3Dit, *mut FditMinimaxH3DitStats) -> i32,
    pub dit_destroy: unsafe extern "C" fn(*mut FditMinimaxH3Dit),
    pub generate_rgb8: unsafe extern "C" fn(
        *const c_char,
        *const c_char,
        *const f32,
        i32,
        i32,
        *const u8,
        *const f32,
        i32,
        i32,
        *const FditMinimaxH3SampleParams,
        i32,
        i32,
        i32,
        *mut u8,
        *mut FditMinimaxH3E2EStats,
        CudaStream,
    ) -> i32,
}

/// Complete runtime export names across the 11 headers for diagnostics and probe reporting.
pub const CORE_KERNEL_EXPORTS: &[&str] = &[
    "fdit_fwht256_f32",
    "fdit_convrot_quant_i8_bf16",
    "fdit_adaln_convrot_quant_i8_bf16",
    "fdit_swiglu_convrot_quant_i8_bf16",
    "fdit_concat_swiglu_convrot_quant_i8_bf16",
    "fdit_int8_gemm_bf16",
    "fdit_bf16_gemm_bf16",
    "fdit_qknorm_rope_4d_qkv_bf16",
    "fdit_flash_attn_qkv_bf16",
    "fdit_sage_attn_workspace_bytes",
    "fdit_sage_attn_qkv_bf16",
    "fdit_sage_attn_qkv_sparge_bf16",
    "fdit_unpack_w4a8_to_i8",
    "fdit_unpack_w6a8_to_i8",
    "fdit_w4a8_gemm_bf16",
    "fdit_w6a8_gemm_bf16",
    "fdit_nvfp4_bscale_bytes",
    "fdit_nvfp4_is_supported",
    "fdit_nvfp4_quant_bf16",
    "fdit_swiglu_nvfp4_quant_bf16",
    "fdit_concat_swiglu_nvfp4_quant_bf16",
    "fdit_nvfp4_quant_1pass_bf16",
    "fdit_swiglu_nvfp4_quant_1pass_bf16",
    "fdit_concat_swiglu_nvfp4_quant_1pass_bf16",
    "fdit_adaln_nvfp4_quant_1pass_bf16",
    "fdit_nvfp4_scale_copy_dev",
    "fdit_nvfp4_gemm_bf16",
    "fdit_gated_residual_add_bf16",
    "fdit_adaln_bf16",
    "fdit_silu_bf16",
    "fdit_add_bf16",
    "fdit_sub_bf16",
    "fdit_fbc_delta_l1_bf16",
    "fdit_transpose_2d_bf16",
];

/// Honest runtime engine mode reported to the UI and HTTP API.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EngineMode {
    Cuda,
    Offline,
}

/// Capability probe summary for a loaded `ferrite_dit` library (or offline mode).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineCapabilities {
    pub engine_mode: EngineMode,
    pub library_path: Option<String>,
    pub load_error: Option<String>,
    pub searched_paths: Vec<String>,
    pub core_dit: bool,
    pub qwen3_te: bool,
    pub vae_ext: bool,
    pub darkroom_fx: bool,
    pub lora_fold: bool,
    #[serde(default)]
    pub optical_v4: bool,
    #[serde(default)]
    pub samplers: bool,
    #[serde(default)]
    pub edit_ops: bool,
    #[serde(default)]
    pub alpha_matting: bool,
    #[serde(default)]
    pub has_e1v2c_edit: bool,
    #[serde(default)]
    pub has_flux_ref_nag_dype: bool,
    #[serde(default)]
    pub has_seedvr2: bool,
    #[serde(default)]
    pub has_minimax_h3: bool,
    #[serde(default)]
    pub has_z_image: bool,
    /// Wave FD-W33d: the attached library exports the `fdit_ideogram46_*` engine group.
    #[serde(default)]
    pub has_ideogram46: bool,
    /// Wave FD-W35: the attached library exports the `fdit_ntss_relight_*` 26MP 3D-NTSS group.
    #[serde(default)]
    pub has_ntss_relight: bool,
    #[serde(default)]
    pub has_depth: bool,
    #[serde(default)]
    pub has_ben3: bool,
    pub nvfp4_hw_supported: Option<bool>,
    pub resolved_core_kernels: usize,
    pub total_core_kernels: usize,
    pub platform_library_name: String,
}

impl EngineCapabilities {
    pub fn offline(searched_paths: Vec<String>, load_error: Option<String>) -> Self {
        Self {
            engine_mode: EngineMode::Offline,
            library_path: None,
            load_error,
            searched_paths,
            core_dit: false,
            qwen3_te: false,
            vae_ext: false,
            darkroom_fx: false,
            lora_fold: false,
            optical_v4: false,
            samplers: false,
            edit_ops: false,
            alpha_matting: false,
            has_e1v2c_edit: false,
            has_flux_ref_nag_dype: false,
            has_seedvr2: false,
            has_minimax_h3: false,
            has_z_image: false,
            has_ideogram46: false,
            has_ntss_relight: false,
            has_depth: false,
            has_ben3: false,
            nvfp4_hw_supported: None,
            resolved_core_kernels: 0,
            total_core_kernels: CORE_KERNEL_EXPORTS.len(),
            platform_library_name: platform_lib_filename().to_string(),
        }
    }
}

#[derive(Debug, Error)]
pub enum FfiError {
    #[error("engine library unavailable (running in offline mode): {0}")]
    Offline(String),
    #[error("optional capability '{0}' is not exported by the attached ferrite_dit library")]
    MissingCapability(&'static str),
    #[error("invalid interior NUL byte in path/string argument")]
    InteriorNul(#[from] std::ffi::NulError),
    #[error("invalid FFI argument: {0}")]
    InvalidArgument(&'static str),
    #[error("C ABI call '{func}' returned error code {code}{detail}")]
    CallFailed {
        func: &'static str,
        code: i32,
        detail: String,
    },
}

/// Platform-native shared library filename (`ferrite_dit.dll` on Windows, `libferrite_dit.so` on Linux).
pub const fn platform_lib_filename() -> &'static str {
    #[cfg(target_os = "windows")]
    {
        "ferrite_dit.dll"
    }
    #[cfg(target_os = "macos")]
    {
        "libferrite_dit.dylib"
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        "libferrite_dit.so"
    }
}

/// Build the ordered candidate list searched when loading `ferrite_dit`.
pub fn candidate_library_paths(explicit: Option<&Path>) -> Vec<PathBuf> {
    let fname = platform_lib_filename();
    let mut out = Vec::new();
    if let Some(p) = explicit {
        out.push(p.to_path_buf());
    }
    if let Ok(env_path) = env::var("FERRITE_DIT_LIB") {
        let trimmed = env_path.trim();
        if !trimmed.is_empty() {
            out.push(PathBuf::from(trimmed));
        }
    }
    if let Ok(exe) = env::current_exe()
        && let Some(dir) = exe.parent()
    {
        out.push(dir.join(fname));
        out.push(dir.join("resources").join(fname));
    }
    out.push(PathBuf::from("../build/bin").join(fname));
    out.push(PathBuf::from("../build").join(fname));
    out.push(PathBuf::from("build/bin").join(fname));
    out.push(PathBuf::from("build").join(fname));
    out.push(PathBuf::from("../build-win/bin/Release").join(fname));
    out.push(PathBuf::from("../build-win/bin").join(fname));
    out.push(PathBuf::from("build-win/bin/Release").join(fname));
    out.push(PathBuf::from("build-win/bin").join(fname));
    out.push(PathBuf::from("../cuda/build/bin").join(fname));
    out.push(PathBuf::from("../cuda/build").join(fname));
    out.push(PathBuf::from("cuda/build/bin").join(fname));
    out.push(PathBuf::from("cuda/build").join(fname));
    out.push(PathBuf::from(fname));
    out
}

unsafe fn load_sym<T: Copy>(lib: &Library, name: &[u8]) -> Option<T> {
    // SAFETY: Caller supplies the exact `extern "C"` function pointer type matching the header
    // and keeps `lib` alive longer than any copy of the returned pointer.
    unsafe { lib.get::<T>(name).ok().map(|s| *s) }
}

unsafe fn probe_core_kernels(lib: &Library) -> Option<CoreKernelSymbols> {
    unsafe {
        Some(CoreKernelSymbols {
            fwht256_f32: load_sym(lib, b"fdit_fwht256_f32\0")?,
            convrot_quant_i8_bf16: load_sym(lib, b"fdit_convrot_quant_i8_bf16\0")?,
            adaln_convrot_quant_i8_bf16: load_sym(lib, b"fdit_adaln_convrot_quant_i8_bf16\0")?,
            swiglu_convrot_quant_i8_bf16: load_sym(lib, b"fdit_swiglu_convrot_quant_i8_bf16\0")?,
            concat_swiglu_convrot_quant_i8_bf16: load_sym(
                lib,
                b"fdit_concat_swiglu_convrot_quant_i8_bf16\0",
            )?,
            int8_gemm_bf16: load_sym(lib, b"fdit_int8_gemm_bf16\0")?,
            bf16_gemm_bf16: load_sym(lib, b"fdit_bf16_gemm_bf16\0")?,
            qknorm_rope_4d_qkv_bf16: load_sym(lib, b"fdit_qknorm_rope_4d_qkv_bf16\0")?,
            flash_attn_qkv_bf16: load_sym(lib, b"fdit_flash_attn_qkv_bf16\0")?,
            sage_attn_workspace_bytes: load_sym(lib, b"fdit_sage_attn_workspace_bytes\0")?,
            sage_attn_qkv_bf16: load_sym(lib, b"fdit_sage_attn_qkv_bf16\0")?,
            sage_attn_qkv_sparge_bf16: load_sym(lib, b"fdit_sage_attn_qkv_sparge_bf16\0")?,
            unpack_w4a8_to_i8: load_sym(lib, b"fdit_unpack_w4a8_to_i8\0")?,
            unpack_w6a8_to_i8: load_sym(lib, b"fdit_unpack_w6a8_to_i8\0")?,
            w4a8_gemm_bf16: load_sym(lib, b"fdit_w4a8_gemm_bf16\0")?,
            w6a8_gemm_bf16: load_sym(lib, b"fdit_w6a8_gemm_bf16\0")?,
            nvfp4_bscale_bytes: load_sym(lib, b"fdit_nvfp4_bscale_bytes\0")?,
            nvfp4_quant_bf16: load_sym(lib, b"fdit_nvfp4_quant_bf16\0")?,
            swiglu_nvfp4_quant_bf16: load_sym(lib, b"fdit_swiglu_nvfp4_quant_bf16\0")?,
            concat_swiglu_nvfp4_quant_bf16: load_sym(
                lib,
                b"fdit_concat_swiglu_nvfp4_quant_bf16\0",
            )?,
            nvfp4_quant_1pass_bf16: load_sym(lib, b"fdit_nvfp4_quant_1pass_bf16\0")?,
            swiglu_nvfp4_quant_1pass_bf16: load_sym(lib, b"fdit_swiglu_nvfp4_quant_1pass_bf16\0")?,
            concat_swiglu_nvfp4_quant_1pass_bf16: load_sym(
                lib,
                b"fdit_concat_swiglu_nvfp4_quant_1pass_bf16\0",
            )?,
            adaln_nvfp4_quant_1pass_bf16: load_sym(lib, b"fdit_adaln_nvfp4_quant_1pass_bf16\0")?,
            nvfp4_scale_copy_dev: load_sym(lib, b"fdit_nvfp4_scale_copy_dev\0")?,
            nvfp4_gemm_bf16: load_sym(lib, b"fdit_nvfp4_gemm_bf16\0")?,
            gated_residual_add_bf16: load_sym(lib, b"fdit_gated_residual_add_bf16\0")?,
            adaln_bf16: load_sym(lib, b"fdit_adaln_bf16\0")?,
            silu_bf16: load_sym(lib, b"fdit_silu_bf16\0")?,
            add_bf16: load_sym(lib, b"fdit_add_bf16\0")?,
            sub_bf16: load_sym(lib, b"fdit_sub_bf16\0")?,
            fbc_delta_l1_bf16: load_sym(lib, b"fdit_fbc_delta_l1_bf16\0")?,
            transpose_2d_bf16: load_sym(lib, b"fdit_transpose_2d_bf16\0")?,
        })
    }
}

unsafe fn probe_core_dit(lib: &Library) -> Option<CoreDitSymbols> {
    unsafe {
        Some(CoreDitSymbols {
            nvfp4_is_supported: load_sym(lib, b"fdit_nvfp4_is_supported\0")?,
            flux3_create: load_sym(lib, b"fdit_flux3_create\0")?,
            flux3_set_attn_mode: load_sym(lib, b"fdit_flux3_set_attn_mode\0")?,
            flux3_set_sparge_sim: load_sym(lib, b"fdit_flux3_set_sparge_sim\0")?,
            flux3_set_attn_callback: load_sym(lib, b"fdit_flux3_set_attn_callback\0")?,
            flux3_set_fbc: load_sym(lib, b"fdit_flux3_set_fbc\0")?,
            flux3_reset_fbc: load_sym(lib, b"fdit_flux3_reset_fbc\0")?,
            flux3_get_fbc_skips: load_sym(lib, b"fdit_flux3_get_fbc_skips\0")?,
            flux3_get_fbc_last_l1: load_sym(lib, b"fdit_flux3_get_fbc_last_l1\0")?,
            flux3_get_stats: load_sym(lib, b"fdit_flux3_get_stats\0")?,
            flux3_set_step_cache: load_sym(lib, b"fdit_flux3_set_step_cache\0")?,
            flux3_get_step_cache_stats: load_sym(lib, b"fdit_flux3_get_step_cache_stats\0")?,
            flux3_step_cache_boundary: load_sym(lib, b"fdit_flux3_step_cache_boundary\0")?,
            flux3_forward: load_sym(lib, b"fdit_flux3_forward\0")?,
            flux2_set_ref_latents: load_sym(lib, b"fdit_flux2_set_ref_latents\0")?,
            flux2_clear_ref_kv: load_sym(lib, b"fdit_flux2_clear_ref_kv\0")?,
            flux3_destroy: load_sym(lib, b"fdit_flux3_destroy\0")?,
            flux2_vae_create: load_sym(lib, b"fdit_flux2_vae_create\0")?,
            flux2_vae_decode_hann_rgb8: load_sym(lib, b"fdit_flux2_vae_decode_hann_rgb8\0")?,
            flux2_vae_get_stats: load_sym(lib, b"fdit_flux2_vae_get_stats\0")?,
            flux2_vae_destroy: load_sym(lib, b"fdit_flux2_vae_destroy\0")?,
            euler_step_f32_bf16: load_sym(lib, b"fdit_euler_step_f32_bf16\0")?,
        })
    }
}

unsafe fn probe_qwen3_te(lib: &Library) -> Option<Qwen3TeSymbols> {
    unsafe {
        Some(Qwen3TeSymbols {
            create: load_sym(lib, b"fdit_qwen3_te_create\0")?,
            get_info: load_sym(lib, b"fdit_qwen3_te_get_info\0")?,
            encode_ids: load_sym(lib, b"fdit_qwen3_te_encode_ids\0")?,
            unload: load_sym(lib, b"fdit_qwen3_te_unload\0")?,
            destroy: load_sym(lib, b"fdit_qwen3_te_destroy\0")?,
        })
    }
}

unsafe fn probe_vae_ext(lib: &Library) -> Option<VaeExtSymbols> {
    unsafe {
        Some(VaeExtSymbols {
            load_encoder: load_sym(lib, b"fdit_flux2_vae_load_encoder\0")?,
            unload_encoder: load_sym(lib, b"fdit_flux2_vae_unload_encoder\0")?,
            encode_f32: load_sym(lib, b"fdit_flux2_vae_encode_f32\0")?,
            encode_u8: load_sym(lib, b"fdit_flux2_vae_encode_u8\0")?,
            decode_hann_f16: load_sym(lib, b"fdit_flux2_vae_decode_hann_f16\0")?,
            decode_strip_stream: load_sym(lib, b"fdit_flux2_vae_decode_strip_stream\0")?,
            decode_hann_rgb8_ext: load_sym(lib, b"fdit_flux2_vae_decode_hann_rgb8_ext\0")?,
            get_ext_stats: load_sym(lib, b"fdit_flux2_vae_get_ext_stats\0")?,
        })
    }
}

unsafe fn probe_darkroom_fx(lib: &Library) -> Option<DarkroomFxSymbols> {
    unsafe {
        Some(DarkroomFxSymbols {
            default_params: load_sym(lib, b"fdit_darkroom_default_params\0")?,
            identity_params: load_sym(lib, b"fdit_darkroom_identity_params\0")?,
            params_from_studio: load_sym(lib, b"fdit_darkroom_params_from_studio\0")?,
            ws_bytes: load_sym(lib, b"fdit_darkroom_ws_bytes\0")?,
            apply_f32: load_sym(lib, b"fdit_darkroom_apply_f32\0")?,
            apply_f16: load_sym(lib, b"fdit_darkroom_apply_f16\0")?,
            process_host_striped_f32: load_sym(lib, b"fdit_darkroom_process_host_striped_f32\0")?,
            process_host_striped_f16: load_sym(lib, b"fdit_darkroom_process_host_striped_f16\0")?,
            lut3d_load_cube: load_sym(lib, b"fdit_lut3d_load_cube\0")?,
            lut3d_upload: load_sym(lib, b"fdit_lut3d_upload\0")?,
            lut3d_free: load_sym(lib, b"fdit_lut3d_free\0")?,
            lut3d_apply_f32: load_sym(lib, b"fdit_lut3d_apply_f32\0")?,
            f32_to_f16_bits: load_sym(lib, b"fdit_f32_to_f16_bits\0")?,
            f16_bits_to_f32: load_sym(lib, b"fdit_f16_bits_to_f32\0")?,
            exr_write_f16: load_sym(lib, b"fdit_exr_write_f16\0")?,
            exr_write_f32_as_f16: load_sym(lib, b"fdit_exr_write_f32_as_f16\0")?,
            exr_stream_open: load_sym(lib, b"fdit_exr_stream_open\0")?,
            exr_stream_write_rows: load_sym(lib, b"fdit_exr_stream_write_rows\0")?,
            exr_stream_write_rows_f32: load_sym(lib, b"fdit_exr_stream_write_rows_f32\0")?,
            exr_stream_close: load_sym(lib, b"fdit_exr_stream_close\0")?,
            exr_read_f16: load_sym(lib, b"fdit_exr_read_f16\0")?,
            exr_read_row_f16: load_sym(lib, b"fdit_exr_read_row_f16\0")?,
            rubric_eval_rgb_f32: load_sym(lib, b"fdit_rubric_eval_rgb_f32\0")?,
        })
    }
}

unsafe fn probe_lora_fold(lib: &Library) -> Option<LoraFoldSymbols> {
    unsafe {
        Some(LoraFoldSymbols {
            options_default: load_sym(lib, b"fdit_lora_fold_options_default\0")?,
            parse_spec: load_sym(lib, b"fdit_lora_parse_spec\0")?,
            dry_run: load_sym(lib, b"fdit_lora_fold_dry_run\0")?,
            fold_convrot: load_sym(lib, b"fdit_lora_fold_convrot\0")?,
        })
    }
}

unsafe fn probe_optical_v4(lib: &Library) -> Option<OpticalV4Symbols> {
    unsafe {
        Some(OpticalV4Symbols {
            vae_despike_default_config: load_sym(lib, b"fdit_vae_despike_default_config\0")?,
            vae_despike_ws_bytes: load_sym(lib, b"fdit_vae_despike_ws_bytes\0")?,
            vae_despike_rgb_f32: load_sym(lib, b"fdit_vae_despike_rgb_f32\0")?,
            flux2_vae_set_despike: load_sym(lib, b"fdit_flux2_vae_set_despike\0")?,
            flux2_vae_get_despike: load_sym(lib, b"fdit_flux2_vae_get_despike\0")?,
            quantize_rgb_f32_to_u8_tpdf: load_sym(lib, b"fdit_quantize_rgb_f32_to_u8_tpdf\0")?,
            seedvr2_opt_default_config: load_sym(lib, b"fdit_seedvr2_opt_default_config\0")?,
            seedvr2_set_default_opt_config: load_sym(
                lib,
                b"fdit_seedvr2_set_default_opt_config\0",
            )?,
            seedvr2_get_default_opt_config: load_sym(
                lib,
                b"fdit_seedvr2_get_default_opt_config\0",
            )?,
            seedvr2_resolve_upscale_knobs: load_sym(lib, b"fdit_seedvr2_resolve_upscale_knobs\0")?,
            seedvr2_upscale_rgb8_opt: load_sym(lib, b"fdit_seedvr2_upscale_rgb8_opt\0")?,
            seedvr2_resize_mitchell_rgb8_to_f32: load_sym(
                lib,
                b"fdit_seedvr2_resize_mitchell_rgb8_to_f32\0",
            )?,
            seedvr2_latent_soft_knee_f32: load_sym(lib, b"fdit_seedvr2_latent_soft_knee_f32\0")?,
            default_config: load_sym(lib, b"fdit_optical_v4_default_config\0")?,
            resize_mks2021_ws_bytes: load_sym(lib, b"fdit_resize_mks2021_ws_bytes\0")?,
            resize_mks2021_linear_f32: load_sym(lib, b"fdit_resize_mks2021_linear_f32\0")?,
            ws_bytes: load_sym(lib, b"fdit_darkroom_optical_v4_ws_bytes\0")?,
            apply_f32: load_sym(lib, b"fdit_darkroom_optical_v4_f32\0")?,
            rubric_eval_rgb_f32: load_sym(lib, b"fdit_optical_rubric_eval_rgb_f32\0")?,
            ot_tone_curve_default_config: load_sym(lib, b"fdit_ot_tone_curve_default_config\0")?,
            ot_tone_curve_build_knots_f32: load_sym(lib, b"fdit_ot_tone_curve_build_knots_f32\0")?,
            ot_tone_curve_rgb_f32: load_sym(lib, b"fdit_ot_tone_curve_rgb_f32\0")?,
            helmlab_metric_xyz_to_lab_f64: load_sym(lib, b"fdit_helmlab_metric_xyz_to_lab_f64\0")?,
            helmlab_metric_lab_to_xyz_f64: load_sym(lib, b"fdit_helmlab_metric_lab_to_xyz_f64\0")?,
            helmlab_gen_xyz_to_lab_f64: load_sym(lib, b"fdit_helmlab_gen_xyz_to_lab_f64\0")?,
            helmlab_gen_lab_to_xyz_f64: load_sym(lib, b"fdit_helmlab_gen_lab_to_xyz_f64\0")?,
            helmlab_delta_e_rgb_f32: load_sym(lib, b"fdit_helmlab_delta_e_rgb_f32\0")?,
            helmlab_grade_default_config: load_sym(lib, b"fdit_helmlab_grade_default_config\0")?,
            helmlab_gen_grade_rgb_f32: load_sym(lib, b"fdit_helmlab_gen_grade_rgb_f32\0")?,
            pore_graft_default_config: load_sym(lib, b"fdit_pore_graft_default_config\0")?,
            pore_graft_workspace_bytes: load_sym(lib, b"fdit_pore_graft_workspace_bytes\0")?,
            pore_graft_rgb_f32: load_sym(lib, b"fdit_pore_graft_rgb_f32\0")?,
            cofb_oklch_mix_rgb_f32: load_sym(lib, b"fdit_cofb_oklch_mix_rgb_f32\0")?,
            halo_3d_default_config: load_sym(lib, b"fdit_halo_3d_default_config\0")?,
            halo_3d_render_rgb_f32: load_sym(lib, b"fdit_halo_3d_render_rgb_f32\0")?,
            vision3_grain_default_config: load_sym(lib, b"fdit_vision3_grain_default_config\0")?,
            vision3_grain_rgb_f32: load_sym(lib, b"fdit_vision3_grain_rgb_f32\0")?,
            crystal_grade_default_config: load_sym(lib, b"fdit_crystal_grade_default_config\0")?,
            crystal_grade_rgb_f32: load_sym(lib, b"fdit_crystal_grade_rgb_f32\0")?,
            vision_metrics_default_config: load_sym(lib, b"fdit_vision_metrics_default_config\0")?,
            vision_metrics_analyze_rgb_f32: load_sym(
                lib,
                b"fdit_vision_metrics_analyze_rgb_f32\0",
            )?,
            mask_bank_default_configs: load_sym(lib, b"fdit_mask_bank_default_configs\0")?,
            luma_mask_f32: load_sym(lib, b"fdit_luma_mask_f32\0")?,
            color_qualifier_mask_f32: load_sym(lib, b"fdit_color_qualifier_mask_f32\0")?,
            mask_algebra_f32: load_sym(lib, b"fdit_mask_algebra_f32\0")?,
            masked_grade_rgb_f32: load_sym(lib, b"fdit_masked_grade_rgb_f32\0")?,
            spatial_lut_default_config: load_sym(lib, b"fdit_spatial_lut_default_config\0")?,
            spatial_lut_apply_rgb_f32: load_sym(lib, b"fdit_spatial_lut_apply_rgb_f32\0")?,
            optical_fingerprint_default_config: load_sym(
                lib,
                b"fdit_optical_fingerprint_default_config\0",
            )?,
            optical_fingerprint_estimate_f32: load_sym(
                lib,
                b"fdit_optical_fingerprint_estimate_f32\0",
            )?,
            mask_feather_default_config: load_sym(lib, b"fdit_mask_feather_default_config\0")?,
            mask_feather_workspace_bytes: load_sym(lib, b"fdit_mask_feather_workspace_bytes\0")?,
            mask_feather_f32: load_sym(lib, b"fdit_mask_feather_f32\0")?,
            editorial_grade_default_config: load_sym(
                lib,
                b"fdit_editorial_grade_default_config\0",
            )?,
            editorial_grade_rgb_f32: load_sym(lib, b"fdit_editorial_grade_rgb_f32\0")?,
        })
    }
}

unsafe fn probe_samplers(lib: &Library) -> Option<SamplersSymbols> {
    unsafe {
        Some(SamplersSymbols {
            beta_ppf_f64: load_sym(lib, b"fdit_beta_ppf_f64\0")?,
            sched_default_params: load_sym(lib, b"fdit_sched_default_params\0")?,
            build_sigmas_f64: load_sym(lib, b"fdit_build_sigmas_f64\0")?,
            build_sigmas_f32: load_sym(lib, b"fdit_build_sigmas_f32\0")?,
            slice_sigmas_denoise_f64: load_sym(lib, b"fdit_slice_sigmas_denoise_f64\0")?,
            slice_sigmas_denoise_f32: load_sym(lib, b"fdit_slice_sigmas_denoise_f32\0")?,
            sampler_default_config: load_sym(lib, b"fdit_sampler_default_config\0")?,
            sampler_plan_step: load_sym(lib, b"fdit_sampler_plan_step\0")?,
            vel_to_x0_f32: load_sym(lib, b"fdit_vel_to_x0_f32\0")?,
            sampler_affine_step_f32: load_sym(lib, b"fdit_sampler_affine_step_f32\0")?,
            sampler_state_create: load_sym(lib, b"fdit_sampler_state_create\0")?,
            sampler_state_reset: load_sym(lib, b"fdit_sampler_state_reset\0")?,
            sampler_state_destroy: load_sym(lib, b"fdit_sampler_state_destroy\0")?,
            sampler_step: load_sym(lib, b"fdit_sampler_step\0")?,
            guidance_cfg_zero_star_f32: load_sym(lib, b"fdit_guidance_cfg_zero_star_f32\0")?,
            guidance_apg_f32: load_sym(lib, b"fdit_guidance_apg_f32\0")?,
            guidance_fresca_dog_f32: load_sym(lib, b"fdit_guidance_fresca_dog_f32\0")?,
            noise_init_rf_f32: load_sym(lib, b"fdit_noise_init_rf_f32\0")?,
            rf_renoise_f32: load_sym(lib, b"fdit_rf_renoise_f32\0")?,
            fcedit_default_config: load_sym(lib, b"fdit_fcedit_default_config\0")?,
            fcedit_step_f32: load_sym(lib, b"fdit_fcedit_step_f32\0")?,
            decflow_default_config: load_sym(lib, b"fdit_decflow_default_config\0")?,
            decflow_accum_prior_f32: load_sym(lib, b"fdit_decflow_accum_prior_f32\0")?,
            decflow_build_mask_f32: load_sym(lib, b"fdit_decflow_build_mask_f32\0")?,
            decflow_apply_update_f32: load_sym(lib, b"fdit_decflow_apply_update_f32\0")?,
        })
    }
}

unsafe fn probe_edit_ops(lib: &Library) -> Option<EditOpsSymbols> {
    unsafe {
        Some(EditOpsSymbols {
            flux3_has_image_cond: load_sym(lib, b"fdit_flux3_has_image_cond\0")?,
            flux3_set_ref_latents: load_sym(lib, b"fdit_flux3_set_ref_latents\0")?,
            flux3_clear_ref_latents: load_sym(lib, b"fdit_flux3_clear_ref_latents\0")?,
            plan_inpaint_roi: load_sym(lib, b"fdit_edit_plan_inpaint_roi\0")?,
            crop_resize_f16: load_sym(lib, b"fdit_edit_crop_resize_f16\0")?,
            feather_mask_f32: load_sym(lib, b"fdit_edit_feather_mask_f32\0")?,
            prepare_outpaint_f16: load_sym(lib, b"fdit_edit_prepare_outpaint_f16\0")?,
            laplacian_scratch_bytes: load_sym(lib, b"fdit_edit_laplacian_scratch_bytes\0")?,
            laplacian_blend_f16: load_sym(lib, b"fdit_edit_laplacian_blend_f16\0")?,
            paste_roi_blend_f16: load_sym(lib, b"fdit_edit_paste_roi_blend_f16\0")?,
            compose_default_config: load_sym(lib, b"fdit_edit_compose_default_config\0")?,
            compose_scratch_bytes: load_sym(lib, b"fdit_edit_compose_scratch_bytes\0")?,
            compose_seamless_f16: load_sym(lib, b"fdit_edit_compose_seamless_f16\0")?,
            soft_inpaint_step_f32_bf16: load_sym(lib, b"fdit_edit_soft_inpaint_step_f32_bf16\0")?,
            eval_seam_metrics_f16: load_sym(lib, b"fdit_edit_eval_seam_metrics_f16\0")?,
        })
    }
}

unsafe fn probe_alpha_matting(lib: &Library) -> Option<AlphaMattingSymbols> {
    unsafe {
        Some(AlphaMattingSymbols {
            decoder_create: load_sym(lib, b"fdit_alpha_decoder_create\0")?,
            decoder_get_info: load_sym(lib, b"fdit_alpha_decoder_get_info\0")?,
            decoder_run_from_taps_f32: load_sym(lib, b"fdit_alpha_decoder_run_from_taps_f32\0")?,
            decoder_ea_score_to_alpha_f32: load_sym(
                lib,
                b"fdit_alpha_decoder_ea_score_to_alpha_f32\0",
            )?,
            decoder_destroy: load_sym(lib, b"fdit_alpha_decoder_destroy\0")?,
            foreground_ml_default_config: load_sym(
                lib,
                b"fdit_alpha_foreground_ml_default_config\0",
            )?,
            estimate_foreground_ml_ws_bytes: load_sym(
                lib,
                b"fdit_alpha_estimate_foreground_ml_ws_bytes\0",
            )?,
            estimate_foreground_ml_f16: load_sym(lib, b"fdit_alpha_estimate_foreground_ml_f16\0")?,
            guided_refine_ws_bytes: load_sym(lib, b"fdit_alpha_guided_refine_ws_bytes\0")?,
            guided_refine_f32: load_sym(lib, b"fdit_alpha_guided_refine_f32\0")?,
            premultiply_f16: load_sym(lib, b"fdit_alpha_premultiply_f16\0")?,
            unpremultiply_f16: load_sym(lib, b"fdit_alpha_unpremultiply_f16\0")?,
            defringe_f16: load_sym(lib, b"fdit_alpha_defringe_f16\0")?,
            checkerboard_f16: load_sym(lib, b"fdit_alpha_checkerboard_f16\0")?,
            pack_rgba8_from_f16: load_sym(lib, b"fdit_alpha_pack_rgba8_from_f16\0")?,
            pack_rgba16_from_f16: load_sym(lib, b"fdit_alpha_pack_rgba16_from_f16\0")?,
        })
    }
}

unsafe fn probe_face_roi(lib: &Library) -> Option<FaceRoiSymbols> {
    unsafe {
        Some(FaceRoiSymbols {
            create: load_sym(lib, b"fdit_face_roi_create\0")?,
            destroy: load_sym(lib, b"fdit_face_roi_destroy\0")?,
            detect_rgb_f32: load_sym(lib, b"fdit_face_roi_detect_rgb_f32\0")?,
            to_optical_rois: load_sym(lib, b"fdit_face_roi_to_optical_rois\0")?,
            dcr_d2s_index: load_sym(lib, b"fdit_face_roi_dcr_d2s_index\0")?,
            nms_f32: load_sym(lib, b"fdit_face_roi_nms_f32\0")?,
            render_mask_f32: load_sym(lib, b"fdit_face_roi_render_mask_f32\0")?,
        })
    }
}

unsafe fn probe_concept_attn(lib: &Library) -> Option<ConceptAttentionSymbols> {
    unsafe {
        Some(ConceptAttentionSymbols {
            concept_default_config: load_sym(lib, b"fdit_concept_default_config\0")?,
            flux3_concept_enable: load_sym(lib, b"fdit_flux3_concept_enable\0")?,
            flux3_concept_reset: load_sym(lib, b"fdit_flux3_concept_reset\0")?,
            flux3_concept_clear: load_sym(lib, b"fdit_flux3_concept_clear\0")?,
            flux3_concept_get_stats: load_sym(lib, b"fdit_flux3_concept_get_stats\0")?,
            flux3_concept_get_maps_f32: load_sym(lib, b"fdit_flux3_concept_get_maps_f32\0")?,
        })
    }
}

unsafe fn probe_e1v2c_edit(lib: &Library) -> Option<E1v2cEditSymbols> {
    unsafe {
        Some(E1v2cEditSymbols {
            eraser_default_config: load_sym(lib, b"fdit_eraser_default_config\0")?,
            euler_step_masked_f32_bf16: load_sym(lib, b"fdit_euler_step_masked_f32_bf16\0")?,
            lanpaint_default_config: load_sym(lib, b"fdit_lanpaint_default_config\0")?,
            lanpaint_plan_step: load_sym(lib, b"fdit_lanpaint_plan_step\0")?,
            lanpaint_inner_step_f32: load_sym(lib, b"fdit_lanpaint_inner_step_f32\0")?,
            guidance_sarg_f32: load_sym(lib, b"fdit_guidance_sarg_f32\0")?,
            concept_score_accum_bf16: load_sym(lib, b"fdit_concept_score_accum_bf16\0")?,
            concept_guided_scratch_bytes: load_sym(lib, b"fdit_concept_guided_scratch_bytes\0")?,
            concept_guided_upsample_f32: load_sym(lib, b"fdit_concept_guided_upsample_f32\0")?,
            concept_fuse_face_masks_f32: load_sym(lib, b"fdit_concept_fuse_face_masks_f32\0")?,
            fluxspace_orthogonalize_f32: load_sym(lib, b"fdit_fluxspace_orthogonalize_f32\0")?,
            fluxspace_steer_bf16: load_sym(lib, b"fdit_fluxspace_steer_bf16\0")?,
            fk_default_config: load_sym(lib, b"fdit_fk_default_config\0")?,
            fk_scratch_bytes: load_sym(lib, b"fdit_fk_scratch_bytes\0")?,
            fk_x0_hat_f32: load_sym(lib, b"fdit_fk_x0_hat_f32\0")?,
            fk_score_latent_f32: load_sym(lib, b"fdit_fk_score_latent_f32\0")?,
            fk_select_and_resample: load_sym(lib, b"fdit_fk_select_and_resample\0")?,
            fk_gather_particles_f32: load_sym(lib, b"fdit_fk_gather_particles_f32\0")?,
        })
    }
}

unsafe fn probe_flux_ref_nag_dype(lib: &Library) -> Option<FluxRefNagDypeSymbols> {
    unsafe {
        Some(FluxRefNagDypeSymbols {
            flux2_set_nag: load_sym(lib, b"fdit_flux2_set_nag\0")?,
            flux2_clear_nag: load_sym(lib, b"fdit_flux2_clear_nag\0")?,
            flux2_load_ref_kv: load_sym(lib, b"fdit_flux2_load_ref_kv\0")?,
            flux2_save_ref_kv: load_sym(lib, b"fdit_flux2_save_ref_kv\0")?,
            flux2_set_ref_untwist: load_sym(lib, b"fdit_flux2_set_ref_untwist\0")?,
            flux3_set_dype: load_sym(lib, b"fdit_flux3_set_dype\0")?,
            flux3_eraser_enable: load_sym(lib, b"fdit_flux3_eraser_enable\0")?,
            flux3_eraser_set_active: load_sym(lib, b"fdit_flux3_eraser_set_active\0")?,
            flux3_eraser_clear: load_sym(lib, b"fdit_flux3_eraser_clear\0")?,
            flux3_eraser_get_stats: load_sym(lib, b"fdit_flux3_eraser_get_stats\0")?,
        })
    }
}

unsafe fn probe_seedvr2(lib: &Library) -> Option<SeedVr2Symbols> {
    unsafe {
        Some(SeedVr2Symbols {
            vae_create: load_sym(lib, b"fdit_seedvr2_vae_create\0")?,
            vae_encode_f32: load_sym(lib, b"fdit_seedvr2_vae_encode_f32\0")?,
            vae_decode_f32: load_sym(lib, b"fdit_seedvr2_vae_decode_f32\0")?,
            vae_decode_stream: load_sym(lib, b"fdit_seedvr2_vae_decode_stream\0")?,
            vae_get_stats: load_sym(lib, b"fdit_seedvr2_vae_get_stats\0")?,
            vae_destroy: load_sym(lib, b"fdit_seedvr2_vae_destroy\0")?,
            dit_default_config: load_sym(lib, b"fdit_seedvr2_dit_default_config\0")?,
            dit_create: load_sym(lib, b"fdit_seedvr2_dit_create\0")?,
            dit_set_attn_mode: load_sym(lib, b"fdit_seedvr2_dit_set_attn_mode\0")?,
            dit_forward_f32: load_sym(lib, b"fdit_seedvr2_dit_forward_f32\0")?,
            dit_get_stats: load_sym(lib, b"fdit_seedvr2_dit_get_stats\0")?,
            dit_destroy: load_sym(lib, b"fdit_seedvr2_dit_destroy\0")?,
            color_fix_f32: load_sym(lib, b"fdit_seedvr2_color_fix_f32\0")?,
            upscale_default_params: load_sym(lib, b"fdit_seedvr2_upscale_default_params\0")?,
            upscale_rgb8: load_sym(lib, b"fdit_seedvr2_upscale_rgb8\0")?,
        })
    }
}

unsafe fn probe_minimax_h3(lib: &Library) -> Option<MinimaxH3Symbols> {
    unsafe {
        Some(MinimaxH3Symbols {
            vae_default_config: load_sym(lib, b"fdit_minimax_h3_vae_default_config\0")?,
            vae_create: load_sym(lib, b"fdit_minimax_h3_vae_create\0")?,
            vae_decode_f32: load_sym(lib, b"fdit_minimax_h3_vae_decode_f32\0")?,
            vae_decode_stream: load_sym(lib, b"fdit_minimax_h3_vae_decode_stream\0")?,
            vae_get_stats: load_sym(lib, b"fdit_minimax_h3_vae_get_stats\0")?,
            vae_destroy: load_sym(lib, b"fdit_minimax_h3_vae_destroy\0")?,
            refine_text_f32: load_sym(lib, b"fdit_minimax_h3_refine_text_f32\0")?,
            dit_default_config: load_sym(lib, b"fdit_minimax_h3_dit_default_config\0")?,
            sample_default_params: load_sym(lib, b"fdit_minimax_h3_sample_default_params\0")?,
            dit_create: load_sym(lib, b"fdit_minimax_h3_dit_create\0")?,
            dit_refine_text_f32: load_sym(lib, b"fdit_minimax_h3_dit_refine_text_f32\0")?,
            dit_unload_refiner: load_sym(lib, b"fdit_minimax_h3_dit_unload_refiner\0")?,
            dit_set_attn_mode: load_sym(lib, b"fdit_minimax_h3_dit_set_attn_mode\0")?,
            dit_get_pdd_sigmas: load_sym(lib, b"fdit_minimax_h3_dit_get_pdd_sigmas\0")?,
            dit_forward_f32: load_sym(lib, b"fdit_minimax_h3_dit_forward_f32\0")?,
            dit_sample_pdd_f32: load_sym(lib, b"fdit_minimax_h3_dit_sample_pdd_f32\0")?,
            dit_get_stats: load_sym(lib, b"fdit_minimax_h3_dit_get_stats\0")?,
            dit_destroy: load_sym(lib, b"fdit_minimax_h3_dit_destroy\0")?,
            generate_rgb8: load_sym(lib, b"fdit_minimax_h3_generate_rgb8\0")?,
        })
    }
}

/// Resolved function pointers for the 8 `fdit_zimage_*` C ABI exports (fdit_zimage.h).
#[derive(Clone, Copy)]
pub struct ZImageSymbols {
    pub default_config: unsafe extern "C" fn(*mut FditZImageConfig),
    pub create:
        unsafe extern "C" fn(*const c_char, *const FditZImageConfig, *mut *mut FditZImage) -> i32,
    pub set_attn_mode: unsafe extern "C" fn(*mut FditZImage, i32) -> i32,
    pub forward_f32: unsafe extern "C" fn(
        *mut FditZImage,
        *const c_void,
        i32,
        i32,
        *const f32,
        i32,
        i32,
        f32,
        *mut f32,
        CudaStream,
    ) -> i32,
    pub sample_f32: unsafe extern "C" fn(
        *mut FditZImage,
        *const c_void,
        i32,
        i32,
        *const f32,
        i32,
        i32,
        u32,
        *mut f32,
        CudaStream,
    ) -> i32,
    pub get_stats: unsafe extern "C" fn(*const FditZImage, *mut FditZImageStats) -> i32,
    pub destroy: unsafe extern "C" fn(*mut FditZImage),
    pub generate_rgb8: unsafe extern "C" fn(
        *mut FditZImage,
        *const c_void,
        i32,
        i32,
        i32,
        i32,
        u32,
        *mut u8,
        i32,
        i32,
        CudaStream,
    ) -> i32,
}

unsafe fn probe_zimage(lib: &Library) -> Option<ZImageSymbols> {
    unsafe {
        Some(ZImageSymbols {
            default_config: load_sym(lib, b"fdit_zimage_default_config\0")?,
            create: load_sym(lib, b"fdit_zimage_create\0")?,
            set_attn_mode: load_sym(lib, b"fdit_zimage_set_attn_mode\0")?,
            forward_f32: load_sym(lib, b"fdit_zimage_forward_f32\0")?,
            sample_f32: load_sym(lib, b"fdit_zimage_sample_f32\0")?,
            get_stats: load_sym(lib, b"fdit_zimage_get_stats\0")?,
            destroy: load_sym(lib, b"fdit_zimage_destroy\0")?,
            generate_rgb8: load_sym(lib, b"fdit_zimage_generate_rgb8\0")?,
        })
    }
}

/// Exact `FditDepthMoge2Info` (fdit_depth.h): static info about a loaded MoGe-2 checkpoint.
/// 4-byte interior padding before `vram_bytes` (offset 16) and 4-byte tail padding after
/// `params` (total 32 B).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct FditDepthMoge2Info {
    pub width: i32,
    pub height: i32,
    pub num_tokens: i32,
    pub vram_bytes: usize,
    pub params: i32,
}

/// Exact `FditDepthBokehConfig` (fdit_depth.h): physical linear-light optical depth bokeh knobs.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FditDepthBokehConfig {
    pub focus_depth: f32,
    pub aperture_radius_px: f32,
    pub near_scale: f32,
    pub far_scale: f32,
    pub blades: i32,
    pub highlight_gain: f32,
    pub highlight_thresh: f32,
    pub cats_eye: i32,
    pub input_is_srgb: i32,
    pub output_as_srgb: i32,
}

impl Default for FditDepthBokehConfig {
    /// CPU mirror of `fdit_depth_bokeh_default_config` (focus 2 m, 18 px aperture,
    /// near/far slope 18/24, 6 blades, gain 1.5 @ thresh 0.8, cats-eye on, sRGB in/out).
    fn default() -> Self {
        Self {
            focus_depth: 2.0,
            aperture_radius_px: 18.0,
            near_scale: 18.0,
            far_scale: 24.0,
            blades: 6,
            highlight_gain: 1.5,
            highlight_thresh: 0.8,
            cats_eye: 1,
            input_is_srgb: 1,
            output_as_srgb: 1,
        }
    }
}

/// Resolved function pointers for the 6 `fdit_depth_*` C ABI exports (fdit_depth.h).
#[derive(Clone, Copy)]
pub struct DepthSymbols {
    pub moge2_create: unsafe extern "C" fn(*const c_char, *mut *mut FditDepthMoge2) -> i32,
    pub moge2_destroy: unsafe extern "C" fn(*mut FditDepthMoge2),
    pub infer_rgb_f32: unsafe extern "C" fn(
        *mut FditDepthMoge2,
        *const f32,
        i32,
        i32,
        i32,
        *mut f32,
        *mut f32,
        *mut f32,
        CudaStream,
    ) -> i32,
    pub bokeh_default_config: unsafe extern "C" fn(*mut FditDepthBokehConfig),
    pub bokeh_ws_bytes: unsafe extern "C" fn(i32, i32) -> usize,
    pub bokeh_apply_f32: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *mut f32,
        *mut f32,
        i32,
        i32,
        *const FditDepthBokehConfig,
        *mut c_void,
        usize,
        CudaStream,
    ) -> i32,
}

unsafe fn probe_depth(lib: &Library) -> Option<DepthSymbols> {
    unsafe {
        Some(DepthSymbols {
            moge2_create: load_sym(lib, b"fdit_depth_moge2_create\0")?,
            moge2_destroy: load_sym(lib, b"fdit_depth_moge2_destroy\0")?,
            infer_rgb_f32: load_sym(lib, b"fdit_depth_moge2_infer_rgb_f32\0")?,
            bokeh_default_config: load_sym(lib, b"fdit_depth_bokeh_default_config\0")?,
            bokeh_ws_bytes: load_sym(lib, b"fdit_depth_bokeh_ws_bytes\0")?,
            bokeh_apply_f32: load_sym(lib, b"fdit_depth_bokeh_apply_f32\0")?,
        })
    }
}

/// Resolved function pointers for the 4 `fdit_ben3_*` C ABI exports (fdit_ben3.h).
#[derive(Clone, Copy)]
pub struct Ben3Symbols {
    pub create: unsafe extern "C" fn(*const c_char, *mut *mut FditBen3) -> i32,
    pub destroy: unsafe extern "C" fn(*mut FditBen3),
    pub infer_alpha_f32: unsafe extern "C" fn(
        *mut FditBen3,
        *const f32,
        i32,
        i32,
        i32,
        *mut f32,
        *mut i32,
        CudaStream,
    ) -> i32,
    pub cutout_rgba8_f32: unsafe extern "C" fn(
        *mut FditBen3,
        *const f32,
        i32,
        i32,
        i32,
        i32,
        i32,
        *mut u8,
        CudaStream,
    ) -> i32,
}

unsafe fn probe_ben3(lib: &Library) -> Option<Ben3Symbols> {
    unsafe {
        Some(Ben3Symbols {
            create: load_sym(lib, b"fdit_ben3_create\0")?,
            destroy: load_sym(lib, b"fdit_ben3_destroy\0")?,
            infer_alpha_f32: load_sym(lib, b"fdit_ben3_infer_alpha_f32\0")?,
            cutout_rgba8_f32: load_sym(lib, b"fdit_ben3_cutout_rgba8_f32\0")?,
        })
    }
}

// ============================================================================
// Wave FD-W19..W24 Photo/Color/Optical-Sculpt + FD-Q21 Pure-CUDA Qwen-Image-2.1
// Stack bindings (full 385/385 `FDIT_API` Rust FFI parity).
// ============================================================================

// ---- Constants from fdit_hsl_selective.h ----
/// Number of HSL selective bands (`FDIT_HSL_BANDS`).
pub const FDIT_HSL_BANDS: usize = 8;

// ---- Constants from fdit_tone_curve.h ----
/// Maximum knots per tone-curve channel (`FDIT_TONE_CURVE_MAX_KNOTS`).
pub const FDIT_TONE_CURVE_MAX_KNOTS: usize = 16;

// ---- Constants from fdit_layer_stack.h (blend modes) ----
pub const FDIT_BLEND_NORMAL: i32 = 0;
pub const FDIT_BLEND_MULTIPLY: i32 = 1;
pub const FDIT_BLEND_SCREEN: i32 = 2;
pub const FDIT_BLEND_OVERLAY: i32 = 3;
pub const FDIT_BLEND_SOFT_LIGHT: i32 = 4;
pub const FDIT_BLEND_HARD_LIGHT: i32 = 5;
pub const FDIT_BLEND_LINEAR_LIGHT: i32 = 6;
pub const FDIT_BLEND_COLOR_DODGE: i32 = 7;
pub const FDIT_BLEND_LUMINOSITY: i32 = 8;
pub const FDIT_BLEND_COLOR: i32 = 9;

// ---- Constants from fdit_qwen21_vae.h ----
pub const FDIT_QV_OK: i32 = 0;
pub const FDIT_QV_ERR_ARG: i32 = -1;
pub const FDIT_QV_ERR_IO: i32 = -2;
pub const FDIT_QV_ERR_FORMAT: i32 = -3;
pub const FDIT_QV_ERR_CUDA: i32 = -4;
pub const FDIT_QV_ERR_OOM: i32 = -5;

// ---- Constants from fdit_qwen21_dit.h ----
pub const FDIT_QWEN21_OK: i32 = 0;
pub const FDIT_QWEN21_ERR_ARG: i32 = -1;
pub const FDIT_QWEN21_ERR_IO: i32 = -2;
pub const FDIT_QWEN21_ERR_FORMAT: i32 = -3;
pub const FDIT_QWEN21_ERR_CUDA: i32 = -4;
pub const FDIT_QWEN21_ERR_OOM: i32 = -5;
pub const FDIT_QWEN21_ERR_INTERNAL: i32 = -6;

// ---- Constants from fdit_qwen21_fun_ctrl.h ----
pub const FDIT_QWEN21_FUN_CTRL_OK: i32 = 0;
pub const FDIT_QWEN21_FUN_CTRL_ERR_ARG: i32 = -1;
pub const FDIT_QWEN21_FUN_CTRL_ERR_IO: i32 = -2;
pub const FDIT_QWEN21_FUN_CTRL_ERR_FORMAT: i32 = -3;
pub const FDIT_QWEN21_FUN_CTRL_ERR_CUDA: i32 = -4;
pub const FDIT_QWEN21_FUN_CTRL_ERR_OOM: i32 = -5;
pub const FDIT_QWEN21_FUN_CTRL_INTERNAL: i32 = -6;

// ---- Constants from fdit_qwen3vl_te.h ----
pub const FDIT_QWEN3VL_TE_HIDDEN_DIM: i32 = 4096;
/// Maximum image slots per TE encode output (`FDIT_QWEN3VL_TE_MAX_IMAGE_SLOTS`).
pub const FDIT_QWEN3VL_TE_MAX_IMAGE_SLOTS: usize = 16;
pub const FDIT_QWEN3VL_TE_IM_START_TOKEN_ID: i32 = 151644;
pub const FDIT_QWEN3VL_TE_IMAGE_TOKEN_ID: i32 = 151655;
pub const FDIT_QWEN3VL_TE_VIT_DEPTH: i32 = 27;
pub const FDIT_QWEN3VL_TE_LLM_NUM_LAYERS: i32 = 36;
pub const FDIT_QWEN3VL_TE_MROPE_PAIRS_TOTAL: i32 = 64;

// ---- Constants from fdit_qwen21_pipeline.h ----
pub const FDIT_QWEN21_PIPE_OK: i32 = 0;
pub const FDIT_QWEN21_PIPE_ERR_ARG: i32 = -1;
pub const FDIT_QWEN21_PIPE_ERR_IO: i32 = -2;
pub const FDIT_QWEN21_PIPE_ERR_FORMAT: i32 = -3;
pub const FDIT_QWEN21_PIPE_ERR_CUDA: i32 = -4;
pub const FDIT_QWEN21_PIPE_ERR_OOM: i32 = -5;
pub const FDIT_QWEN21_PIPE_INTERNAL: i32 = -6;

// ---- Constants from fdit_qwen21_tokenizer.h (FD-Q21-W5d) ----
pub const FDIT_Q21_TOK_OK: i32 = 0;
pub const FDIT_Q21_TOK_ERR_ARG: i32 = -1;
pub const FDIT_Q21_TOK_ERR_IO: i32 = -2;
pub const FDIT_Q21_TOK_ERR_FORMAT: i32 = -3;
pub const FDIT_Q21_TOK_ERR_OVERFLOW: i32 = -4;
pub const FDIT_Q21_TOK_ERR_OOM: i32 = -5;
pub const FDIT_Q21_TOK_ENDOFTEXT: i32 = 151643;
pub const FDIT_Q21_TOK_IM_START: i32 = 151644;
pub const FDIT_Q21_TOK_IM_END: i32 = 151645;
pub const FDIT_Q21_TOK_VISION_START: i32 = 151652;
pub const FDIT_Q21_TOK_VISION_END: i32 = 151653;
pub const FDIT_Q21_TOK_IMAGE_PAD: i32 = 151655;

// ---- Wave FD-W19..W24 POD structs (exact C11 layouts, pointer-free) ----

/// Exact `FditAutoBalanceTargets` (fdit_auto_balance.h): sizeof == 48, alignof == 4.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditAutoBalanceTargets {
    pub target_p05_luma: f32,
    pub target_p50_luma: f32,
    pub target_p95_skin: f32,
    pub wb_strength: f32,
    pub wb_p_norm: f32,
    pub max_ev_shift: f32,
    pub max_wb_gain: f32,
    pub protect_thresh: f32,
    pub opacity: f32,
    pub input_is_linear: i32,
    pub reserved0: i32,
    pub reserved1: i32,
}

/// Exact `FditAutoBalanceSolution` (fdit_auto_balance.h): sizeof == 48, alignof == 4.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditAutoBalanceSolution {
    pub wb_gain: [f32; 3],
    pub exposure_scale: f32,
    pub toe_offset: f32,
    pub skin_knee: f32,
    pub skin_ceil: f32,
    pub measured_p05: f32,
    pub measured_p50: f32,
    pub measured_p95_skin: f32,
    pub valid_pixels: i32,
    pub skin_pixels: i32,
}

/// Exact `FditColorMatchStats` (fdit_color_match.h): sizeof == 48, alignof == 4.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditColorMatchStats {
    pub mean_l: f32,
    pub std_l: f32,
    pub mean_a: f32,
    pub std_a: f32,
    pub mean_b: f32,
    pub std_b: f32,
    pub p05_l: f32,
    pub p50_l: f32,
    pub p95_l: f32,
    pub valid_pixels: i32,
    pub reserved: [i32; 2],
}

/// Exact `FditColorMatchConfig` (fdit_color_match.h): sizeof == 40, alignof == 4.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditColorMatchConfig {
    pub luma_strength: f32,
    pub chroma_strength: f32,
    pub contrast_strength: f32,
    pub max_std_ratio: f32,
    pub preserve_blacks: f32,
    pub opacity: f32,
    pub is_linear: i32,
    pub invert_mask: i32,
    pub reserved: [i32; 2],
}

/// Exact `FditColorWheelsConfig` (fdit_color_wheels.h): sizeof == 96, alignof == 4.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditColorWheelsConfig {
    pub slope: [f32; 3],
    pub offset: [f32; 3],
    pub power: [f32; 3],
    pub saturation: f32,
    pub contrast: f32,
    pub pivot: f32,
    pub shadow_tint_a: f32,
    pub shadow_tint_b: f32,
    pub mid_tint_a: f32,
    pub mid_tint_b: f32,
    pub high_tint_a: f32,
    pub high_tint_b: f32,
    pub split_balance: f32,
    pub opacity: f32,
    pub protect_thresh: f32,
    pub invert_mask: i32,
    pub input_is_linear: i32,
    pub reserved: i32,
}

/// Exact `FditDehazeClarityConfig` (fdit_dehaze_clarity.h): sizeof == 48, alignof == 4.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditDehazeClarityConfig {
    pub dehaze_strength: f32,
    pub local_contrast: f32,
    pub radius_px: i32,
    pub guided_eps: f32,
    pub airlight_override: f32,
    pub min_transmission: f32,
    pub highlight_protect: f32,
    pub shadow_protect: f32,
    pub opacity: f32,
    pub is_linear: i32,
    pub invert_mask: i32,
    pub reserved: [i32; 1],
}

/// Exact `FditDodgeBurnConfig` (fdit_dodge_burn.h): sizeof == 48, alignof == 4.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditDodgeBurnConfig {
    pub dodge_strength: f32,
    pub burn_strength: f32,
    pub dodge_l_ceil: f32,
    pub burn_l_floor: f32,
    pub burn_chroma_boost: f32,
    pub dodge_chroma_taper: f32,
    pub opacity: f32,
    pub protect_thresh: f32,
    pub input_is_linear: i32,
    pub reserved0: i32,
    pub reserved1: i32,
    pub reserved2: i32,
}

/// Exact `FditZeroHaloDbConfig` (fdit_dodge_burn_v2.h): sizeof == 64, alignof == 4.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditZeroHaloDbConfig {
    pub dodge_ev_scale: f32,
    pub burn_ev_scale: f32,
    pub skin_burn_cap_ev: f32,
    pub skin_shadow_lo: f32,
    pub skin_shadow_hi: f32,
    pub k_toe: f32,
    pub l_knee: f32,
    pub l_max_skin: f32,
    pub l_max_bg: f32,
    pub skin_subsurf_a: f32,
    pub skin_chroma_guard: f32,
    pub trans_solid_lo: f32,
    pub trans_solid_hi: f32,
    pub opacity: f32,
    pub input_is_linear: i32,
    pub reserved0: i32,
}

/// Exact `FditFreqSepConfig` (fdit_freq_sep.h): sizeof == 48, alignof == 4.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditFreqSepConfig {
    pub pore_radius: i32,
    pub volume_radius: i32,
    pub low_smooth: f32,
    pub mid_clarity: f32,
    pub high_gain: f32,
    pub halo_clamp: f32,
    pub skin_mid_scale: f32,
    pub opacity: f32,
    pub protect_thresh: f32,
    pub input_is_linear: i32,
    pub reserved0: i32,
    pub reserved1: i32,
}

/// Exact `FditGuidedDiffMaskConfig` (fdit_guided_diff_mask.h): sizeof == 32, alignof == 4.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditGuidedDiffMaskConfig {
    pub de_low: f32,
    pub de_high: f32,
    pub guided_eps: f32,
    pub noise_floor: f32,
    pub protect_thresh: f32,
    pub guided_radius: i32,
    pub dilate_radius: i32,
    pub input_is_linear: i32,
}

/// Exact `FditHighlightRecoveryConfig` (fdit_highlight_recovery.h): sizeof == 64, alignof == 4.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditHighlightRecoveryConfig {
    pub highlight_compress: f32,
    pub highlight_pivot: f32,
    pub rolloff_knee: f32,
    pub shadow_lift: f32,
    pub shadow_pivot: f32,
    pub shadow_hue_deg: f32,
    pub shadow_sat: f32,
    pub highlight_hue_deg: f32,
    pub highlight_sat: f32,
    pub split_balance: f32,
    pub opacity: f32,
    pub is_linear: i32,
    pub invert_mask: i32,
    pub reserved: [i32; 3],
}

/// Exact `FditHslSelectiveConfig` (fdit_hsl_selective.h): sizeof == 128, alignof == 4.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditHslSelectiveConfig {
    pub hue_shift_deg: [f32; FDIT_HSL_BANDS],
    pub chroma_scale: [f32; FDIT_HSL_BANDS],
    pub luma_shift: [f32; FDIT_HSL_BANDS],
    pub chroma_gate_lo: f32,
    pub chroma_gate_hi: f32,
    pub hk_density_k: f32,
    pub opacity: f32,
    pub protect_thresh: f32,
    pub invert_mask: i32,
    pub input_is_linear: i32,
    pub reserved: i32,
}

/// Exact `FditLayerCompositeConfig` (fdit_layer_stack.h): sizeof == 64, alignof == 4.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditLayerCompositeConfig {
    pub blend_mode: i32,
    pub opacity: f32,
    pub invert_mask: i32,
    pub mask_feather_gamma: f32,
    pub under_blk_lo: f32,
    pub under_blk_hi: f32,
    pub under_wht_lo: f32,
    pub under_wht_hi: f32,
    pub this_blk_lo: f32,
    pub this_blk_hi: f32,
    pub this_wht_lo: f32,
    pub this_wht_hi: f32,
    pub protect_thresh: f32,
    pub input_is_linear: i32,
    pub reserved0: i32,
    pub reserved1: i32,
}

/// Exact `FditLensOpticsConfig` (fdit_lens_optics.h): sizeof == 64, alignof == 4.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditLensOpticsConfig {
    pub vignette_amount: f32,
    pub vignette_midpoint: f32,
    pub vignette_roundness: f32,
    pub vignette_feather: f32,
    pub vignette_highlight_protect: f32,
    pub center_x: f32,
    pub center_y: f32,
    pub ca_red_cyan: f32,
    pub ca_blue_yellow: f32,
    pub halation_strength: f32,
    pub halation_threshold: f32,
    pub halation_radius_px: i32,
    pub opacity: f32,
    pub is_linear: i32,
    pub invert_mask: i32,
    pub reserved: [f32; 1],
}

/// Exact `FditLocalTonemapConfig` (fdit_local_tonemap.h): sizeof == 48, alignof == 4.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditLocalTonemapConfig {
    pub shadow_recover: f32,
    pub highlight_recover: f32,
    pub detail_boost: f32,
    pub radius_px: i32,
    pub guided_eps: f32,
    pub black_anchor: f32,
    pub chroma_preserve: f32,
    pub opacity: f32,
    pub is_linear: i32,
    pub invert_mask: i32,
    pub reserved: [i32; 2],
}

/// Exact `FditNormalMasksConfig` (fdit_normal_masks.h): sizeof == 48, alignof == 4.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditNormalMasksConfig {
    pub light_dir: [f32; 3],
    pub key_power: f32,
    pub core_lo: f32,
    pub core_hi: f32,
    pub rim_power: f32,
    pub depth_center_m: f32,
    pub depth_half_width_m: f32,
    pub depth_softness_m: f32,
    pub mask_gamma: f32,
    pub input_is_linear: i32,
}

/// Exact `FditKeyLightResult` (fdit_normal_masks.h): sizeof == 24, alignof == 4.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditKeyLightResult {
    pub light_dir: [f32; 3],
    pub confidence: f32,
    pub valid_pixels: i32,
    pub mean_luma: f32,
}

/// Exact `FditOpticalSculptConfig` (fdit_optical_sculpt.h): sizeof == 64, alignof == 4.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditOpticalSculptConfig {
    pub vignette_ev: f32,
    pub vignette_cx: f32,
    pub vignette_cy: f32,
    pub vignette_sigma: f32,
    pub global_mid_ev: f32,
    pub k_toe: f32,
    pub relief_strength: f32,
    pub guided_eps: f32,
    pub var_edge_lo: f32,
    pub var_edge_hi: f32,
    pub l_knee: f32,
    pub l_max: f32,
    pub opacity: f32,
    pub guided_radius: i32,
    pub input_is_linear: i32,
    pub reserved0: i32,
}

/// Exact `FditSkinBlotchV8Config` (fdit_skin_blotch_v8.h): sizeof == 64, alignof == 4.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditSkinBlotchV8Config {
    pub luma_lift_strength: f32,
    pub chroma_even_strength: f32,
    pub max_dl_lift: f32,
    pub sigma_uhf_4k: f32,
    pub r_mid_4k: f32,
    pub r_broad_4k: f32,
    pub eps_mid: f32,
    pub eps_broad: f32,
    pub eps_chroma: f32,
    pub edge_var_lo: f32,
    pub edge_var_hi: f32,
    pub max_lin: f32,
    pub opacity: f32,
    pub is_angel_tan: i32,
    pub input_is_linear: i32,
    pub reserved: u32,
}

/// Exact `FditProtectedShape` (fdit_roi_chain_lock.h): sizeof == 32, alignof == 4.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditProtectedShape {
    pub kind: i32,
    pub p0: f32,
    pub p1: f32,
    pub p2: f32,
    pub p3: f32,
    pub p4: f32,
    pub p5: f32,
    pub flags: u32,
}

/// Exact `FditLensMatchConfig` (fdit_lens_match.h): sizeof == 96, alignof == 4.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditLensMatchConfig {
    // --- Stage 1: De-veiling + Radial Shading + T-stop ---
    pub deveil_strength: f32,
    pub deveil_max_frac: f32,
    pub veiling_base_r: f32,
    pub veiling_base_g: f32,
    pub veiling_base_b: f32,
    pub vignette_lift: f32,
    pub vignette_warm: f32,
    pub tstop_ev: f32,
    // --- Stage 2: Spectral Coating + C2 Pearl Shoulder + OKLCh Alignment ---
    pub coating_warmth: f32,
    pub coating_tint: f32,
    pub spectral_sep: f32,
    pub skin_hue_restore_deg: f32,
    pub cobalt_hue_shift_deg: f32,
    pub pearl_knee: f32,
    pub pearl_ceil: f32,
    // --- Stage 3: Skin-Protected Subtractive Dye Density ---
    pub subtractive_chroma: f32,
    pub subtractive_density: f32,
    pub skin_protect: f32,
    // --- Stage 4: Edge-Aware Band-Limited Mid-MTF Micro-Contrast ---
    pub mtf_micro_contrast: f32,
    pub mtf_fine_px: f32,
    pub mtf_coarse_px: f32,
    pub mtf_halo_tau: f32,
    // --- Control ---
    pub opacity: f32,
    pub input_is_linear: i32,
}

/// Exact `FditOutputSharpenConfig` (fdit_output_sharpen.h): sizeof == 56, alignof == 4.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditOutputSharpenConfig {
    pub micro_amount: f32,
    pub micro_radius_px: i32,
    pub macro_amount: f32,
    pub macro_radius_px: i32,
    pub noise_threshold: f32,
    pub halo_clamp_pos: f32,
    pub halo_clamp_neg: f32,
    pub highlight_rolloff: f32,
    pub shadow_rolloff: f32,
    pub opacity: f32,
    pub is_linear: i32,
    pub invert_mask: i32,
    pub reserved: [i32; 2],
}

/// Exact `FditSkinToneStats` (fdit_skin_harmonize.h): sizeof == 32, alignof == 4.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditSkinToneStats {
    pub face_l: f32,
    pub face_a: f32,
    pub face_b: f32,
    pub body_l: f32,
    pub body_a: f32,
    pub body_b: f32,
    pub face_pixels: i32,
    pub body_pixels: i32,
}

/// Exact `FditSkinHarmonizeConfig` (fdit_skin_harmonize.h): sizeof == 48, alignof == 4.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditSkinHarmonizeConfig {
    pub chroma_match: f32,
    pub luma_match: f32,
    pub max_delta_ab: f32,
    pub max_delta_l: f32,
    pub redness_tame: f32,
    pub shadow_guard_l: f32,
    pub highlight_guard_l: f32,
    pub mask_threshold: f32,
    pub protect_thresh: f32,
    pub input_is_linear: i32,
    pub reserved0: i32,
    pub reserved1: i32,
}

/// Exact `FditSkinRetouchConfig` (fdit_skin_retouch.h): sizeof == 48, alignof == 4.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditSkinRetouchConfig {
    pub smooth_strength: f32,
    pub spatial_radius_px: i32,
    pub range_sigma: f32,
    pub pore_preserve: f32,
    pub pore_radius_px: i32,
    pub shine_suppress: f32,
    pub shine_threshold: f32,
    pub opacity: f32,
    pub is_linear: i32,
    pub invert_mask: i32,
    pub reserved: [i32; 2],
}

/// Exact `FditCurveChannel` (fdit_tone_curve.h): sizeof == 136, alignof == 4.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditCurveChannel {
    pub num_knots: i32,
    pub x: [f32; FDIT_TONE_CURVE_MAX_KNOTS],
    pub y: [f32; FDIT_TONE_CURVE_MAX_KNOTS],
    pub enabled: i32,
}

/// Exact `FditToneCurveConfig` (fdit_tone_curve.h): sizeof == 568, alignof == 4.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditToneCurveConfig {
    pub master: FditCurveChannel,
    pub red: FditCurveChannel,
    pub green: FditCurveChannel,
    pub blue: FditCurveChannel,
    pub opacity: f32,
    pub protect_thresh: f32,
    pub preserve_chroma: i32,
    pub invert_mask: i32,
    pub input_is_linear: i32,
    pub reserved: i32,
}

/// Exact `FditWhiteBalanceConfig` (fdit_white_balance.h): sizeof == 40, alignof == 4.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditWhiteBalanceConfig {
    pub src_kelvin: f32,
    pub dst_kelvin: f32,
    pub tint_duv: f32,
    pub preserve_luma: f32,
    pub highlight_desat: f32,
    pub opacity: f32,
    pub is_linear: i32,
    pub invert_mask: i32,
    pub reserved: [i32; 2],
}

/// Exact `FditHaloCranialPose` (fdit_halo_3d.h): sizeof == 80, alignof == 4.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditHaloCranialPose {
    pub forehead_x: f32,
    pub forehead_y: f32,
    pub chin_x: f32,
    pub chin_y: f32,
    pub rot_col1: [f32; 3],
    pub rot_col2: [f32; 3],
    pub gap_ratio: f32,
    pub size_ratio: f32,
    pub alpha_thresh: f32,
    pub ray_span_ratio: f32,
    pub max_ray_ratio: f32,
    pub pitch_openness_gain: f32,
    pub has_rot_matrix: i32,
    pub reserved0: i32,
    pub reserved1: i32,
    pub reserved2: i32,
}

// ---- FD-Q21 POD structs + opaque handles ----

/// Exact `FditQwen21VaeConfig` (fdit_qwen21_vae.h): sizeof == 32, alignof == 4.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditQwen21VaeConfig {
    pub tile_size_px: i32,
    pub tile_overlap_px: i32,
    pub normalize_latents: i32,
    pub output_rgba: i32,
    pub reserved: [i32; 4],
}

/// Exact `FditQwen21DitConfig` (fdit_qwen21_dit.h): sizeof == 32, alignof == 4;
/// `reserved` starts at offset 16.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditQwen21DitConfig {
    pub use_prefix_kv_cache: i32,
    pub prefix_cache_int8: i32,
    pub use_sage_attn_blks_1_31: i32,
    pub stream_blocks_low_vram: i32,
    pub reserved: [i32; 4],
}

/// Exact `FditQwen21RefLatent` (fdit_qwen21_dit.h): device latent pointer + slot accounting.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FditQwen21RefLatent {
    pub latent_64chw_dev: *const f32,
    pub h_lat: i32,
    pub w_lat: i32,
    pub slot_idx: i32,
}

/// Exact `FditQwen21StepInput` (fdit_qwen21_dit.h): one velocity-step input bundle.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FditQwen21StepInput {
    pub x_64chw_dev: *const f32,
    pub h_lat: i32,
    pub w_lat: i32,
    pub sigma: f32,
    pub txt_bf16_or_f32_dev: *const f32,
    pub txt_len: i32,
    pub txt_is_bf16: i32,
    pub refs: *const FditQwen21RefLatent,
    pub num_refs: i32,
    pub reset_prefix_cache: i32,
    pub use_prefix_cache: i32,
}

/// Exact `FditQwen21BlockHookFn` (fdit_qwen21_dit.h): per-block hook, NULL == absent.
pub type FditQwen21BlockHookFn = Option<
    unsafe extern "C" fn(
        user_ctx: *mut c_void,
        base_block_idx: i32,
        sigma: f32,
        x_pristine_dev: *const f32,
        mod_rows_dev: *const f32,
        pe_rope_dev: *const f32,
        total_len: i32,
        prefix_len: i32,
        x_inout_dev: *mut f32,
        stream: CudaStream,
    ) -> i32,
>;

/// Exact `FditQwen21FunCtrlConfig` (fdit_qwen21_fun_ctrl.h): sizeof == 32, alignof == 4.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditQwen21FunCtrlConfig {
    pub stream_blocks_low_vram: i32,
    pub strength: f32,
    pub start_percent: f32,
    pub end_percent: f32,
    pub reserved: [f32; 4],
}

/// Exact `FditQwen3VlTeConfig` (fdit_qwen3vl_te.h): 8 ints == 32 bytes on LP64/ILP32.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditQwen3VlTeConfig {
    pub stream_llm_layers: i32,
    pub offload_vit_after_encode: i32,
    pub keep_vision_tokens: i32,
    pub reserved: [i32; 5],
}

/// Exact `FditQwen3VlRefImage` (fdit_qwen3vl_te.h): host-or-device RGB reference image.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FditQwen3VlRefImage {
    pub rgb_hwc_host_or_dev: *const f32,
    pub width: i32,
    pub height: i32,
    pub is_device: i32,
}

/// Exact `FditQwen3VlEncodeOutput` (fdit_qwen3vl_te.h): 19 ints == 76 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditQwen3VlEncodeOutput {
    pub out_seq_len: i32,
    pub hidden_dim: i32,
    pub num_image_slots: i32,
    pub image_slots: [i32; FDIT_QWEN3VL_TE_MAX_IMAGE_SLOTS],
}

/// Exact `FditQwen21PipelinePaths` (fdit_qwen21_pipeline.h): NUL-terminated weight paths.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FditQwen21PipelinePaths {
    pub dit_path: *const c_char,
    pub te_path: *const c_char,
    pub vae_path: *const c_char,
    pub lora_path_opt: *const c_char,
    pub fun_ctrl_path_opt: *const c_char,
}

/// Exact `FditQwen21PipelineConfig` (fdit_qwen21_pipeline.h): sizeof == 64, alignof == 8;
/// `seed` starts at offset 32 (8-byte aligned).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditQwen21PipelineConfig {
    pub width: i32,
    pub height: i32,
    pub num_steps: i32,
    pub out_channels: i32,
    pub cfg_scale: f32,
    pub shift: f32,
    pub lora_strength: f32,
    pub ctrl_strength: f32,
    pub seed: u64,
    pub use_prefix_cache: i32,
    pub vae_tile_size_px: i32,
    pub is_turbo: i32,
    pub reserved0: i32,
    pub reserved1: i32,
}

/// Exact `FditQwen21PipelineRefImage` (fdit_qwen21_pipeline.h): pipeline reference image.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FditQwen21PipelineRefImage {
    pub rgb_hwc_ptr: *const f32,
    pub width: i32,
    pub height: i32,
    pub is_device: i32,
}

/// Exact `FditQwen21PipelineControlInput` (fdit_qwen21_pipeline.h): sizeof == 48, alignof == 8;
/// `reserved` starts at offset 36.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FditQwen21PipelineControlInput {
    pub inpaint_src_rgb_opt: *const f32,
    pub inpaint_mask_hw_opt: *const f32,
    pub control_rgb_opt: *const f32,
    pub is_device: i32,
    pub start_percent: f32,
    pub end_percent: f32,
    pub reserved: [i32; 2],
}

/// Exact `FditQwen21BatchItem` (fdit_qwen21_pipeline.h, FD-Q21-W7): one job inside a zero-reload
/// multi-image batch. sizeof == 80, alignof == 8; the five int32 scalars fold into pointer
/// alignment padding (`cond_len` @ 16, `uncond_token_ids_opt` @ 24, `ref_images_opt` @ 40,
/// `ctrl_opt` @ 56, `out_img_hwc_ptr` @ 64, `reserved0` @ 76).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FditQwen21BatchItem {
    pub cfg: *const FditQwen21PipelineConfig,
    pub cond_token_ids: *const i32,
    pub cond_len: i32,
    pub uncond_token_ids_opt: *const i32,
    pub uncond_len: i32,
    pub ref_images_opt: *const FditQwen21PipelineRefImage,
    pub num_refs: i32,
    pub ctrl_opt: *const FditQwen21PipelineControlInput,
    pub out_img_hwc_ptr: *mut f32,
    pub out_is_device: i32,
    pub reserved0: i32,
}

// ---- FD-Q21 opaque C handles ----
#[repr(C)]
pub struct FditQwen21Vae {
    _private: [u8; 0],
}

#[repr(C)]
pub struct FditQwen21Dit {
    _private: [u8; 0],
}

#[repr(C)]
pub struct FditQwen21FunCtrl {
    _private: [u8; 0],
}

#[repr(C)]
pub struct FditQwen3VlTe {
    _private: [u8; 0],
}

#[repr(C)]
pub struct FditQwen21Tokenizer {
    _private: [u8; 0],
}

/// Sampler modes for `fdit_ideogram46_sample_ex_f32` (`fdit_ideogram46.h`).
pub const FDIT_IDO46_SAMPLER_AUTO: i32 = -1;
pub const FDIT_IDO46_SAMPLER_EULER: i32 = 0;
pub const FDIT_IDO46_SAMPLER_AB2: i32 = 1;

/// Wave FD-W33b opaque Ideogram 4.6 Dev engine handle (fdit_ideogram46.h).
#[repr(C)]
pub struct FditIdeogram46 {
    _private: [u8; 0],
}

/// Exact `FditIdeogram46Config` (fdit_ideogram46.h): steps i32 + padding + mu/std/alpha f64 ==
/// 32 bytes / align 8 on LP64.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FditIdeogram46Config {
    pub steps: i32,
    pub mu: f64,
    pub std_: f64,
    pub alpha: f64,
}

/// Exact `FditIdeogram46Stats` (fdit_ideogram46.h): 4 f64 + 2 usize + 8 i32 == 80 bytes / align 8.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FditIdeogram46Stats {
    pub load_ms: f64,
    pub fwd_ms: f64,
    pub sample_ms: f64,
    pub cond_ms: f64,
    pub weights_vram_bytes: usize,
    pub scratch_vram_bytes: usize,
    pub num_layers: i32,
    pub num_heads: i32,
    pub head_dim: i32,
    pub emb_dim: i32,
    pub int8_linears: i32,
    pub bf16_linears: i32,
    pub quantized: i32,
    pub is_loaded: i32,
}

/// Exact `FditNtssRelightConfig` (`fdit_ntss_relight.h`, Wave FD-W35): 12 x 4-byte fields == 48 B / align 4.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FditNtssRelightConfig {
    pub pore_radius_px: i32,
    pub irrad_radius_px: i32,
    pub irrad_eps: f32,
    pub ratio_min: f32,
    pub ratio_max: f32,
    pub dark_veil_veto: f32,
    pub rim_boost: f32,
    pub sss_strength: f32,
    pub hf_min_gain: f32,
    pub hf_max_gain: f32,
    pub input_is_linear: i32,
    pub output_is_linear: i32,
}

/// Wave FD-W19..W24 Photo/Color/Optical-Sculpt symbol group (47 `FDIT_API` exports)
/// plus the Wave FD-W25e fdit_skin_blotch_v8 (2) and fdit_roi_chain_lock (3) exports (52 total).
pub struct PhotoColorOpticsSymbols {
    // fdit_auto_balance.h
    pub auto_balance_default_targets: unsafe extern "C" fn(*mut FditAutoBalanceTargets),
    pub auto_balance_solve_f32: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        i32,
        i32,
        *const FditAutoBalanceTargets,
        *mut FditAutoBalanceSolution,
        CudaStream,
    ) -> i32,
    pub auto_balance_apply_rgb_f32: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        i32,
        i32,
        *const FditAutoBalanceSolution,
        *const FditAutoBalanceTargets,
        CudaStream,
    ) -> i32,
    // fdit_color_match.h
    pub color_match_default_config: unsafe extern "C" fn(*mut FditColorMatchConfig),
    pub color_match_measure_f32: unsafe extern "C" fn(
        *const f32,
        *const f32,
        i32,
        i32,
        i32,
        i32,
        *mut FditColorMatchStats,
        CudaStream,
    ) -> i32,
    pub color_match_apply_f32: unsafe extern "C" fn(
        *const f32,
        *mut f32,
        *const f32,
        i32,
        i32,
        *const FditColorMatchStats,
        *const FditColorMatchStats,
        *const FditColorMatchConfig,
        CudaStream,
    ) -> i32,
    // fdit_color_wheels.h
    pub color_wheels_default_config: unsafe extern "C" fn(*mut FditColorWheelsConfig),
    pub color_wheels_apply_rgb_f32: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        i32,
        i32,
        *const FditColorWheelsConfig,
        CudaStream,
    ) -> i32,
    // fdit_dehaze_clarity.h
    pub dehaze_clarity_default_config: unsafe extern "C" fn(*mut FditDehazeClarityConfig),
    pub dehaze_clarity_apply_f32: unsafe extern "C" fn(
        *const f32,
        *mut f32,
        *const f32,
        i32,
        i32,
        *const FditDehazeClarityConfig,
        CudaStream,
    ) -> i32,
    // fdit_dodge_burn.h
    pub dodge_burn_default_config: unsafe extern "C" fn(*mut FditDodgeBurnConfig),
    pub dodge_burn_apply_rgb_f32: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        i32,
        i32,
        *const FditDodgeBurnConfig,
        CudaStream,
    ) -> i32,
    // fdit_dodge_burn_v2.h
    pub zero_halo_db_default_config: unsafe extern "C" fn(*mut FditZeroHaloDbConfig),
    pub zero_halo_db_apply_rgb_f32: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        i32,
        i32,
        *const FditZeroHaloDbConfig,
        CudaStream,
    ) -> i32,
    // fdit_freq_sep.h
    pub freq_sep_default_config: unsafe extern "C" fn(*mut FditFreqSepConfig),
    pub freq_sep_workspace_bytes: unsafe extern "C" fn(i32, i32) -> usize,
    pub freq_sep_apply_rgb_f32: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        *mut f32,
        usize,
        i32,
        i32,
        *const FditFreqSepConfig,
        CudaStream,
    ) -> i32,
    // fdit_guided_diff_mask.h
    pub guided_diff_mask_default_config: unsafe extern "C" fn(*mut FditGuidedDiffMaskConfig),
    pub guided_diff_mask_workspace_bytes: unsafe extern "C" fn(i32, i32) -> usize,
    pub guided_diff_mask_f32: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        *mut f32,
        usize,
        i32,
        i32,
        *const FditGuidedDiffMaskConfig,
        CudaStream,
    ) -> i32,
    // fdit_highlight_recovery.h
    pub highlight_recovery_default_config: unsafe extern "C" fn(*mut FditHighlightRecoveryConfig),
    pub highlight_recovery_apply_f32: unsafe extern "C" fn(
        *const f32,
        *mut f32,
        *const f32,
        i32,
        i32,
        *const FditHighlightRecoveryConfig,
        CudaStream,
    ) -> i32,
    // fdit_hsl_selective.h
    pub hsl_selective_default_config: unsafe extern "C" fn(*mut FditHslSelectiveConfig),
    pub hsl_selective_apply_rgb_f32: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        i32,
        i32,
        *const FditHslSelectiveConfig,
        CudaStream,
    ) -> i32,
    // fdit_layer_stack.h
    pub layer_composite_default_config: unsafe extern "C" fn(*mut FditLayerCompositeConfig),
    pub layer_composite_rgb_f32: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        i32,
        i32,
        *const FditLayerCompositeConfig,
        CudaStream,
    ) -> i32,
    // fdit_lens_optics.h
    pub lens_optics_default_config: unsafe extern "C" fn(*mut FditLensOpticsConfig),
    pub lens_optics_apply_f32: unsafe extern "C" fn(
        *const f32,
        *mut f32,
        *const f32,
        i32,
        i32,
        *const FditLensOpticsConfig,
        CudaStream,
    ) -> i32,
    // fdit_local_tonemap.h
    pub local_tonemap_default_config: unsafe extern "C" fn(*mut FditLocalTonemapConfig),
    pub local_tonemap_apply_f32: unsafe extern "C" fn(
        *const f32,
        *mut f32,
        *const f32,
        *const f32,
        i32,
        i32,
        *const FditLocalTonemapConfig,
        CudaStream,
    ) -> i32,
    // fdit_normal_masks.h
    pub normal_masks_default_config: unsafe extern "C" fn(*mut FditNormalMasksConfig),
    pub normal_fit_key_light_f32: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        i32,
        i32,
        i32,
        *mut FditKeyLightResult,
        CudaStream,
    ) -> i32,
    pub normal_light_masks_f32: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *mut f32,
        *mut f32,
        *mut f32,
        *mut f32,
        i32,
        i32,
        *const FditNormalMasksConfig,
        CudaStream,
    ) -> i32,
    // fdit_optical_sculpt.h
    pub optical_sculpt_default_config: unsafe extern "C" fn(*mut FditOpticalSculptConfig),
    pub optical_sculpt_apply_rgb_f32: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *mut f32,
        i32,
        i32,
        *const FditOpticalSculptConfig,
        CudaStream,
    ) -> i32,
    // fdit_output_sharpen.h
    pub output_sharpen_default_config: unsafe extern "C" fn(*mut FditOutputSharpenConfig),
    pub output_sharpen_apply_f32: unsafe extern "C" fn(
        *const f32,
        *mut f32,
        *const f32,
        *const f32,
        i32,
        i32,
        *const FditOutputSharpenConfig,
        CudaStream,
    ) -> i32,
    // fdit_skin_harmonize.h
    pub skin_harmonize_default_config: unsafe extern "C" fn(*mut FditSkinHarmonizeConfig),
    pub skin_measure_stats_f32: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        i32,
        i32,
        *const FditSkinHarmonizeConfig,
        *mut FditSkinToneStats,
        CudaStream,
    ) -> i32,
    pub skin_harmonize_apply_f32: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        i32,
        i32,
        *const FditSkinToneStats,
        *const FditSkinHarmonizeConfig,
        CudaStream,
    ) -> i32,
    // fdit_skin_retouch.h (apply returns void)
    pub skin_retouch_default_config: unsafe extern "C" fn(*mut FditSkinRetouchConfig),
    pub skin_retouch_apply_f32: unsafe extern "C" fn(
        *const f32,
        *mut f32,
        *const f32,
        *const f32,
        i32,
        i32,
        *const FditSkinRetouchConfig,
        CudaStream,
    ),
    // fdit_tone_curve.h
    pub tone_curve_default_config: unsafe extern "C" fn(*mut FditToneCurveConfig),
    pub tone_curve_apply_rgb_f32: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        i32,
        i32,
        *const FditToneCurveConfig,
        CudaStream,
    ) -> i32,
    // fdit_white_balance.h
    pub white_balance_default_config: unsafe extern "C" fn(*mut FditWhiteBalanceConfig),
    pub white_balance_compute_matrix:
        unsafe extern "C" fn(*const FditWhiteBalanceConfig, *mut f32) -> i32,
    pub white_balance_apply_f32: unsafe extern "C" fn(
        *const f32,
        *mut f32,
        *const f32,
        *const f32,
        i32,
        i32,
        *const FditWhiteBalanceConfig,
        CudaStream,
    ) -> i32,
    // fdit_skin_blotch_v8.h (Wave FD-W25e)
    pub skin_blotch_v8_default_config: unsafe extern "C" fn(*mut FditSkinBlotchV8Config),
    pub skin_blotch_v8_apply_rgb_f32: unsafe extern "C" fn(
        *const f32,
        *mut f32,
        *const f32,
        *const f32,
        i32,
        i32,
        *const FditSkinBlotchV8Config,
        CudaStream,
    ) -> i32,
    // fdit_roi_chain_lock.h (Wave FD-W25e)
    pub roi_chain_lock_restore_u8: unsafe extern "C" fn(
        *const u8,
        *const u8,
        *mut u8,
        *const f32,
        f32,
        *const FditProtectedShape,
        i32,
        i32,
        i32,
        CudaStream,
    ) -> i32,
    pub roi_chain_lock_restore_f32: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *mut f32,
        *const f32,
        f32,
        *const FditProtectedShape,
        i32,
        i32,
        i32,
        CudaStream,
    ) -> i32,
    pub roi_protect_mask_f32:
        unsafe extern "C" fn(*mut f32, *const FditProtectedShape, i32, i32, i32, CudaStream) -> i32,
    // fdit_lens_match.h (Wave FD-W25g)
    pub lens_match_default_config: unsafe extern "C" fn(*mut FditLensMatchConfig),
    pub lens_match_apply_rgb_f32: unsafe extern "C" fn(
        *const f32,
        *mut f32,
        i32,
        i32,
        *const FditLensMatchConfig,
        CudaStream,
    ) -> i32,
    // fdit_u8_f32_bridge.h (Wave FD-W31f)
    pub u8_to_f32_div255: unsafe extern "C" fn(*const u8, *mut f32, u64, CudaStream) -> i32,
    pub f32_to_u8_rint_clip: unsafe extern "C" fn(*const f32, *mut u8, u64, CudaStream) -> i32,
    pub u8_mask_gt0_to_f32: unsafe extern "C" fn(*const u8, *mut f32, u64, CudaStream) -> i32,
}

unsafe fn probe_photo_color_optics(lib: &Library) -> Option<PhotoColorOpticsSymbols> {
    unsafe {
        Some(PhotoColorOpticsSymbols {
            auto_balance_default_targets: load_sym(lib, b"fdit_auto_balance_default_targets\0")?,
            auto_balance_solve_f32: load_sym(lib, b"fdit_auto_balance_solve_f32\0")?,
            auto_balance_apply_rgb_f32: load_sym(lib, b"fdit_auto_balance_apply_rgb_f32\0")?,
            color_match_default_config: load_sym(lib, b"fdit_color_match_default_config\0")?,
            color_match_measure_f32: load_sym(lib, b"fdit_color_match_measure_f32\0")?,
            color_match_apply_f32: load_sym(lib, b"fdit_color_match_apply_f32\0")?,
            color_wheels_default_config: load_sym(lib, b"fdit_color_wheels_default_config\0")?,
            color_wheels_apply_rgb_f32: load_sym(lib, b"fdit_color_wheels_apply_rgb_f32\0")?,
            dehaze_clarity_default_config: load_sym(lib, b"fdit_dehaze_clarity_default_config\0")?,
            dehaze_clarity_apply_f32: load_sym(lib, b"fdit_dehaze_clarity_apply_f32\0")?,
            dodge_burn_default_config: load_sym(lib, b"fdit_dodge_burn_default_config\0")?,
            dodge_burn_apply_rgb_f32: load_sym(lib, b"fdit_dodge_burn_apply_rgb_f32\0")?,
            zero_halo_db_default_config: load_sym(lib, b"fdit_zero_halo_db_default_config\0")?,
            zero_halo_db_apply_rgb_f32: load_sym(lib, b"fdit_zero_halo_db_apply_rgb_f32\0")?,
            freq_sep_default_config: load_sym(lib, b"fdit_freq_sep_default_config\0")?,
            freq_sep_workspace_bytes: load_sym(lib, b"fdit_freq_sep_workspace_bytes\0")?,
            freq_sep_apply_rgb_f32: load_sym(lib, b"fdit_freq_sep_apply_rgb_f32\0")?,
            guided_diff_mask_default_config: load_sym(
                lib,
                b"fdit_guided_diff_mask_default_config\0",
            )?,
            guided_diff_mask_workspace_bytes: load_sym(
                lib,
                b"fdit_guided_diff_mask_workspace_bytes\0",
            )?,
            guided_diff_mask_f32: load_sym(lib, b"fdit_guided_diff_mask_f32\0")?,
            highlight_recovery_default_config: load_sym(
                lib,
                b"fdit_highlight_recovery_default_config\0",
            )?,
            highlight_recovery_apply_f32: load_sym(lib, b"fdit_highlight_recovery_apply_f32\0")?,
            hsl_selective_default_config: load_sym(lib, b"fdit_hsl_selective_default_config\0")?,
            hsl_selective_apply_rgb_f32: load_sym(lib, b"fdit_hsl_selective_apply_rgb_f32\0")?,
            layer_composite_default_config: load_sym(
                lib,
                b"fdit_layer_composite_default_config\0",
            )?,
            layer_composite_rgb_f32: load_sym(lib, b"fdit_layer_composite_rgb_f32\0")?,
            lens_optics_default_config: load_sym(lib, b"fdit_lens_optics_default_config\0")?,
            lens_optics_apply_f32: load_sym(lib, b"fdit_lens_optics_apply_f32\0")?,
            local_tonemap_default_config: load_sym(lib, b"fdit_local_tonemap_default_config\0")?,
            local_tonemap_apply_f32: load_sym(lib, b"fdit_local_tonemap_apply_f32\0")?,
            normal_masks_default_config: load_sym(lib, b"fdit_normal_masks_default_config\0")?,
            normal_fit_key_light_f32: load_sym(lib, b"fdit_normal_fit_key_light_f32\0")?,
            normal_light_masks_f32: load_sym(lib, b"fdit_normal_light_masks_f32\0")?,
            optical_sculpt_default_config: load_sym(lib, b"fdit_optical_sculpt_default_config\0")?,
            optical_sculpt_apply_rgb_f32: load_sym(lib, b"fdit_optical_sculpt_apply_rgb_f32\0")?,
            output_sharpen_default_config: load_sym(lib, b"fdit_output_sharpen_default_config\0")?,
            output_sharpen_apply_f32: load_sym(lib, b"fdit_output_sharpen_apply_f32\0")?,
            skin_harmonize_default_config: load_sym(lib, b"fdit_skin_harmonize_default_config\0")?,
            skin_measure_stats_f32: load_sym(lib, b"fdit_skin_measure_stats_f32\0")?,
            skin_harmonize_apply_f32: load_sym(lib, b"fdit_skin_harmonize_apply_f32\0")?,
            skin_retouch_default_config: load_sym(lib, b"fdit_skin_retouch_default_config\0")?,
            skin_retouch_apply_f32: load_sym(lib, b"fdit_skin_retouch_apply_f32\0")?,
            tone_curve_default_config: load_sym(lib, b"fdit_tone_curve_default_config\0")?,
            tone_curve_apply_rgb_f32: load_sym(lib, b"fdit_tone_curve_apply_rgb_f32\0")?,
            white_balance_default_config: load_sym(lib, b"fdit_white_balance_default_config\0")?,
            white_balance_compute_matrix: load_sym(lib, b"fdit_white_balance_compute_matrix\0")?,
            white_balance_apply_f32: load_sym(lib, b"fdit_white_balance_apply_f32\0")?,
            skin_blotch_v8_default_config: load_sym(lib, b"fdit_skin_blotch_v8_default_config\0")?,
            skin_blotch_v8_apply_rgb_f32: load_sym(lib, b"fdit_skin_blotch_v8_apply_rgb_f32\0")?,
            roi_chain_lock_restore_u8: load_sym(lib, b"fdit_roi_chain_lock_restore_u8\0")?,
            roi_chain_lock_restore_f32: load_sym(lib, b"fdit_roi_chain_lock_restore_f32\0")?,
            roi_protect_mask_f32: load_sym(lib, b"fdit_roi_protect_mask_f32\0")?,
            lens_match_default_config: load_sym(lib, b"fdit_lens_match_default_config\0")?,
            lens_match_apply_rgb_f32: load_sym(lib, b"fdit_lens_match_apply_rgb_f32\0")?,
            u8_to_f32_div255: load_sym(lib, b"fdit_u8_to_f32_div255\0")?,
            f32_to_u8_rint_clip: load_sym(lib, b"fdit_f32_to_u8_rint_clip\0")?,
            u8_mask_gt0_to_f32: load_sym(lib, b"fdit_u8_mask_gt0_to_f32\0")?,
        })
    }
}

/// Wave FD-W19h cranial-axis halo solver symbol group (fdit_halo_3d.h extension).
pub struct HaloCranialAxisSymbols {
    pub solve_cranial_axis_f32: unsafe extern "C" fn(
        *const f32,
        i32,
        i32,
        *const FditHaloCranialPose,
        *mut FditHalo3DConfig,
        CudaStream,
    ) -> i32,
}

unsafe fn probe_halo_cranial_axis(lib: &Library) -> Option<HaloCranialAxisSymbols> {
    unsafe {
        Some(HaloCranialAxisSymbols {
            solve_cranial_axis_f32: load_sym(lib, b"fdit_halo_3d_solve_cranial_axis_f32\0")?,
        })
    }
}

/// FD-Q21 Pure-CUDA Qwen-Image-2.1 stack symbol group (25 `FDIT_API` exports across
/// fdit_qwen21_vae.h / fdit_qwen21_dit.h / fdit_qwen21_fun_ctrl.h / fdit_qwen3vl_te.h /
/// fdit_qwen21_pipeline.h).
pub struct Qwen21StackSymbols {
    // fdit_qwen21_vae.h
    pub vae_default_config: unsafe extern "C" fn(*mut FditQwen21VaeConfig),
    pub vae_load: unsafe extern "C" fn(
        *const c_char,
        *const FditQwen21VaeConfig,
        *mut *mut FditQwen21Vae,
    ) -> i32,
    pub vae_free: unsafe extern "C" fn(*mut FditQwen21Vae),
    pub vae_encode_f32: unsafe extern "C" fn(
        *mut FditQwen21Vae,
        *const f32,
        i32,
        i32,
        i32,
        *mut f32,
        CudaStream,
    ) -> i32,
    pub vae_decode_f32: unsafe extern "C" fn(
        *mut FditQwen21Vae,
        *const f32,
        i32,
        i32,
        *mut f32,
        i32,
        CudaStream,
    ) -> i32,
    // fdit_qwen21_dit.h
    pub dit_default_config: unsafe extern "C" fn(*mut FditQwen21DitConfig),
    pub dit_load: unsafe extern "C" fn(
        *const c_char,
        *const FditQwen21DitConfig,
        *mut *mut FditQwen21Dit,
    ) -> i32,
    pub dit_free: unsafe extern "C" fn(*mut FditQwen21Dit),
    pub dit_forward_step_f32: unsafe extern "C" fn(
        *mut FditQwen21Dit,
        *const FditQwen21StepInput,
        *mut f32,
        CudaStream,
    ) -> i32,
    pub dit_clear_prefix_cache: unsafe extern "C" fn(*mut FditQwen21Dit),
    pub dit_forward_step_with_hook_f32: unsafe extern "C" fn(
        *mut FditQwen21Dit,
        *const FditQwen21StepInput,
        FditQwen21BlockHookFn,
        *mut c_void,
        *mut f32,
        CudaStream,
    ) -> i32,
    // fdit_qwen21_fun_ctrl.h
    pub fun_ctrl_default_config: unsafe extern "C" fn(*mut FditQwen21FunCtrlConfig),
    pub fun_ctrl_load: unsafe extern "C" fn(
        *const c_char,
        *const FditQwen21FunCtrlConfig,
        *mut *mut FditQwen21FunCtrl,
    ) -> i32,
    pub fun_ctrl_free: unsafe extern "C" fn(*mut FditQwen21FunCtrl),
    pub fun_ctrl_prepare_inpaint_image_f32: unsafe extern "C" fn(
        *const f32,
        *const f32,
        i32,
        i32,
        *mut f32,
        *mut f32,
        i32,
        i32,
        CudaStream,
    ) -> i32,
    pub fun_ctrl_pack_129_f32: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        i32,
        i32,
        *mut f32,
        CudaStream,
    ) -> i32,
    pub fun_ctrl_step_block_f32: unsafe extern "C" fn(
        *mut FditQwen21FunCtrl,
        i32,
        f32,
        f32,
        f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        i32,
        i32,
        *mut f32,
        *mut f32,
        CudaStream,
    ) -> i32,
    // fdit_qwen3vl_te.h
    pub te_default_config: unsafe extern "C" fn(*mut FditQwen3VlTeConfig),
    pub te_load: unsafe extern "C" fn(
        *const c_char,
        *const FditQwen3VlTeConfig,
        *mut *mut FditQwen3VlTe,
    ) -> i32,
    pub te_free: unsafe extern "C" fn(*mut FditQwen3VlTe),
    pub te_encode_tokens_f32: unsafe extern "C" fn(
        *mut FditQwen3VlTe,
        *const i32,
        i32,
        *const FditQwen3VlRefImage,
        i32,
        *mut f32,
        i32,
        *mut FditQwen3VlEncodeOutput,
        CudaStream,
    ) -> i32,
    /// Wave FD-W33a: multi-layer text-only hidden-state extraction (Ideogram 4.6 13-tap).
    pub te_encode_multilayer_f32: unsafe extern "C" fn(
        *mut FditQwen3VlTe,
        *const i32,
        i32,
        *const i32,
        i32,
        i32,
        *mut f32,
        i32,
        CudaStream,
    ) -> i32,
    pub te_build_mrope_positions:
        unsafe extern "C" fn(*const i32, i32, *const i32, *const i32, i32, *mut i32) -> i32,
    // fdit_qwen21_pipeline.h
    pub pipeline_default_config: unsafe extern "C" fn(*mut FditQwen21PipelineConfig),
    pub pipeline_run_f32: unsafe extern "C" fn(
        *const FditQwen21PipelinePaths,
        *const FditQwen21PipelineConfig,
        *const i32,
        i32,
        *const i32,
        i32,
        *const FditQwen21PipelineRefImage,
        i32,
        *mut f32,
        CudaStream,
    ) -> i32,
    pub pipeline_run_with_ctrl_f32: unsafe extern "C" fn(
        *const FditQwen21PipelinePaths,
        *const FditQwen21PipelineConfig,
        *const i32,
        i32,
        *const i32,
        i32,
        *const FditQwen21PipelineRefImage,
        i32,
        *const FditQwen21PipelineControlInput,
        *mut f32,
        CudaStream,
    ) -> i32,
    // FD-Q21-W7: zero-reload batch orchestrator (all N jobs in ONE call).
    pub pipeline_run_batch_f32: unsafe extern "C" fn(
        *const FditQwen21PipelinePaths,
        *const FditQwen21BatchItem,
        i32,
        CudaStream,
    ) -> i32,
}

unsafe fn probe_qwen21_stack(lib: &Library) -> Option<Qwen21StackSymbols> {
    unsafe {
        Some(Qwen21StackSymbols {
            vae_default_config: load_sym(lib, b"fdit_qwen21_vae_default_config\0")?,
            vae_load: load_sym(lib, b"fdit_qwen21_vae_load\0")?,
            vae_free: load_sym(lib, b"fdit_qwen21_vae_free\0")?,
            vae_encode_f32: load_sym(lib, b"fdit_qwen21_vae_encode_f32\0")?,
            vae_decode_f32: load_sym(lib, b"fdit_qwen21_vae_decode_f32\0")?,
            dit_default_config: load_sym(lib, b"fdit_qwen21_dit_default_config\0")?,
            dit_load: load_sym(lib, b"fdit_qwen21_dit_load\0")?,
            dit_free: load_sym(lib, b"fdit_qwen21_dit_free\0")?,
            dit_forward_step_f32: load_sym(lib, b"fdit_qwen21_dit_forward_step_f32\0")?,
            dit_clear_prefix_cache: load_sym(lib, b"fdit_qwen21_dit_clear_prefix_cache\0")?,
            dit_forward_step_with_hook_f32: load_sym(
                lib,
                b"fdit_qwen21_dit_forward_step_with_hook_f32\0",
            )?,
            fun_ctrl_default_config: load_sym(lib, b"fdit_qwen21_fun_ctrl_default_config\0")?,
            fun_ctrl_load: load_sym(lib, b"fdit_qwen21_fun_ctrl_load\0")?,
            fun_ctrl_free: load_sym(lib, b"fdit_qwen21_fun_ctrl_free\0")?,
            fun_ctrl_prepare_inpaint_image_f32: load_sym(
                lib,
                b"fdit_qwen21_fun_ctrl_prepare_inpaint_image_f32\0",
            )?,
            fun_ctrl_pack_129_f32: load_sym(lib, b"fdit_qwen21_fun_ctrl_pack_129_f32\0")?,
            fun_ctrl_step_block_f32: load_sym(lib, b"fdit_qwen21_fun_ctrl_step_block_f32\0")?,
            te_default_config: load_sym(lib, b"fdit_qwen3vl_te_default_config\0")?,
            te_load: load_sym(lib, b"fdit_qwen3vl_te_load\0")?,
            te_free: load_sym(lib, b"fdit_qwen3vl_te_free\0")?,
            te_encode_tokens_f32: load_sym(lib, b"fdit_qwen3vl_te_encode_tokens_f32\0")?,
            te_encode_multilayer_f32: load_sym(lib, b"fdit_qwen3vl_te_encode_multilayer_f32\0")?,
            te_build_mrope_positions: load_sym(lib, b"fdit_qwen3vl_te_build_mrope_positions\0")?,
            pipeline_default_config: load_sym(lib, b"fdit_qwen21_pipeline_default_config\0")?,
            pipeline_run_f32: load_sym(lib, b"fdit_qwen21_pipeline_run_f32\0")?,
            pipeline_run_with_ctrl_f32: load_sym(lib, b"fdit_qwen21_pipeline_run_with_ctrl_f32\0")?,
            pipeline_run_batch_f32: load_sym(lib, b"fdit_qwen21_pipeline_run_batch_f32\0")?,
        })
    }
}

/// fdit_qwen21_tokenizer.h (FD-Q21-W5d): zero-dependency byte-level BPE tokenizer +
/// Qwen-Image-2.1 chat-template/vision-span packer symbol group (5 `FDIT_API` exports).
pub struct Qwen21TokenizerSymbols {
    pub tokenizer_load: unsafe extern "C" fn(*const c_char, *mut *mut FditQwen21Tokenizer) -> i32,
    pub tokenizer_free: unsafe extern "C" fn(*mut FditQwen21Tokenizer),
    pub tokenizer_encode_raw: unsafe extern "C" fn(
        *const FditQwen21Tokenizer,
        *const c_char,
        *mut i32,
        i32,
        *mut i32,
    ) -> i32,
    pub tokenizer_encode_qwen21_prompt: unsafe extern "C" fn(
        *const FditQwen21Tokenizer,
        *const c_char,
        *const i32,
        *const i32,
        i32,
        *mut i32,
        i32,
        *mut i32,
    ) -> i32,
    pub tokenizer_compute_vision_grid: unsafe extern "C" fn(i32, i32, *mut i32, *mut i32) -> i32,
}

/// Wave FD-W33b..W34 Ideogram 4.6 Dev engine symbol group (15 `FDIT_API` exports from
/// fdit_ideogram46.h) plus the Wave FD-W33c raw-32ch Hann VAE decode export.
/// Function-pointer type aliases for Wave FD-W34 Ideogram 4.6 extended exports.
pub type Ideogram46SetCondV2Fn = unsafe extern "C" fn(
    *mut FditIdeogram46,
    *const f32,
    i32,
    *const f32,
    i32,
    *const i32,
    i32,
    CudaStream,
) -> i32;

pub type Ideogram46SampleExFn = unsafe extern "C" fn(
    *mut FditIdeogram46,
    *const f32,
    i32,
    i32,
    u32,
    i32,
    *mut f32,
    CudaStream,
) -> i32;

pub type Ideogram46SnapbackExFn = unsafe extern "C" fn(
    *const u8,
    *const u8,
    *const u8,
    *const u8,
    i32,
    i32,
    f32,
    f32,
    f32,
    i32,
    *mut u8,
) -> i32;

pub struct Ideogram46Symbols {
    pub default_config: unsafe extern "C" fn(*mut FditIdeogram46Config),
    pub create: unsafe extern "C" fn(
        *const c_char,
        *const FditIdeogram46Config,
        *mut *mut FditIdeogram46,
    ) -> i32,
    pub destroy: unsafe extern "C" fn(*mut FditIdeogram46),
    pub build_schedule_f32: unsafe extern "C" fn(i32, i32, i32, f64, f64, f64, *mut f32) -> i32,
    pub pack_ref_latent_f32: unsafe extern "C" fn(*const f32, i32, i32, *mut f32) -> i32,
    pub unpack_out_latent_f32: unsafe extern "C" fn(*const f32, i32, i32, *mut f32) -> i32,
    pub attn_d256_bf16:
        unsafe extern "C" fn(*const c_void, *mut c_void, i32, i32, CudaStream) -> i32,
    pub set_conditioning: unsafe extern "C" fn(
        *mut FditIdeogram46,
        *const f32,
        i32,
        *const f32,
        i32,
        i32,
        i32,
        i32,
        CudaStream,
    ) -> i32,
    pub set_conditioning_v2: Option<Ideogram46SetCondV2Fn>,
    pub forward_f32: unsafe extern "C" fn(
        *mut FditIdeogram46,
        *const f32,
        i32,
        i32,
        f32,
        *mut f32,
        CudaStream,
    ) -> i32,
    pub sample_f32: unsafe extern "C" fn(
        *mut FditIdeogram46,
        *const f32,
        i32,
        i32,
        u32,
        *mut f32,
        CudaStream,
    ) -> i32,
    pub sample_ex_f32: Option<Ideogram46SampleExFn>,
    pub snapback_rgb8:
        unsafe extern "C" fn(*const u8, *const u8, i32, i32, f32, f32, f32, i32, *mut u8) -> i32,
    pub snapback_ex_rgb8: Option<Ideogram46SnapbackExFn>,
    pub get_stats: unsafe extern "C" fn(*const FditIdeogram46, *mut FditIdeogram46Stats) -> i32,
}

unsafe fn probe_ideogram46(lib: &Library) -> Option<Ideogram46Symbols> {
    unsafe {
        Some(Ideogram46Symbols {
            default_config: load_sym(lib, b"fdit_ideogram46_default_config\0")?,
            create: load_sym(lib, b"fdit_ideogram46_create\0")?,
            destroy: load_sym(lib, b"fdit_ideogram46_destroy\0")?,
            build_schedule_f32: load_sym(lib, b"fdit_ideogram46_build_schedule_f32\0")?,
            pack_ref_latent_f32: load_sym(lib, b"fdit_ideogram46_pack_ref_latent_f32\0")?,
            unpack_out_latent_f32: load_sym(lib, b"fdit_ideogram46_unpack_out_latent_f32\0")?,
            attn_d256_bf16: load_sym(lib, b"fdit_ideogram46_attn_d256_bf16\0")?,
            set_conditioning: load_sym(lib, b"fdit_ideogram46_set_conditioning\0")?,
            set_conditioning_v2: load_sym(lib, b"fdit_ideogram46_set_conditioning_v2\0"),
            forward_f32: load_sym(lib, b"fdit_ideogram46_forward_f32\0")?,
            sample_f32: load_sym(lib, b"fdit_ideogram46_sample_f32\0")?,
            sample_ex_f32: load_sym(lib, b"fdit_ideogram46_sample_ex_f32\0"),
            snapback_rgb8: load_sym(lib, b"fdit_ideogram46_snapback_rgb8\0")?,
            snapback_ex_rgb8: load_sym(lib, b"fdit_ideogram46_snapback_ex_rgb8\0"),
            get_stats: load_sym(lib, b"fdit_ideogram46_get_stats\0")?,
        })
    }
}

/// Wave FD-W35 Pure-CUDA 26MP 3D-NTSS Relight Compositor symbol group (`fdit_ntss_relight.h`).
pub struct NtssRelightSymbols {
    pub default_config: unsafe extern "C" fn(*mut FditNtssRelightConfig),
    pub workspace_bytes: unsafe extern "C" fn(i32, i32) -> usize,
    pub relight_26mp_f32: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        *mut c_void,
        usize,
        i32,
        i32,
        *const FditNtssRelightConfig,
        CudaStream,
    ) -> i32,
}

unsafe fn probe_ntss_relight(lib: &Library) -> Option<NtssRelightSymbols> {
    unsafe {
        Some(NtssRelightSymbols {
            default_config: load_sym(lib, b"fdit_ntss_relight_default_config\0")?,
            workspace_bytes: load_sym(lib, b"fdit_ntss_relight_workspace_bytes\0")?,
            relight_26mp_f32: load_sym(lib, b"fdit_ntss_relight_26mp_f32\0")?,
        })
    }
}

/// Wave FD-W33c raw-32ch Hann VAE decode export (fdit_flux2_vae_decode_raw32_hann_rgb8).
pub struct Raw32VaeDecodeSymbols {
    pub decode_raw32_hann_rgb8: unsafe extern "C" fn(
        *mut FditFlux2Vae,
        *const f32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        *mut u8,
        CudaStream,
    ) -> i32,
}

unsafe fn probe_raw32_vae_decode(lib: &Library) -> Option<Raw32VaeDecodeSymbols> {
    unsafe {
        Some(Raw32VaeDecodeSymbols {
            decode_raw32_hann_rgb8: load_sym(lib, b"fdit_flux2_vae_decode_raw32_hann_rgb8\0")?,
        })
    }
}

unsafe fn probe_qwen21_tokenizer(lib: &Library) -> Option<Qwen21TokenizerSymbols> {
    unsafe {
        Some(Qwen21TokenizerSymbols {
            tokenizer_load: load_sym(lib, b"fdit_qwen21_tokenizer_load\0")?,
            tokenizer_free: load_sym(lib, b"fdit_qwen21_tokenizer_free\0")?,
            tokenizer_encode_raw: load_sym(lib, b"fdit_qwen21_tokenizer_encode_raw\0")?,
            tokenizer_encode_qwen21_prompt: load_sym(
                lib,
                b"fdit_qwen21_tokenizer_encode_qwen21_prompt\0",
            )?,
            tokenizer_compute_vision_grid: load_sym(
                lib,
                b"fdit_qwen21_tokenizer_compute_vision_grid\0",
            )?,
        })
    }
}

/// Dynamically loaded `ferrite_dit` shared library with graceful optional extension probing.
///
/// Field drop order note: all resolved function pointers are raw `Copy` pointers invalidated when
/// `_library` drops; this struct never hands out references outliving `&self`.
pub struct DynamicEngine {
    core_kernels: Option<CoreKernelSymbols>,
    core_dit: Option<CoreDitSymbols>,
    qwen3_te: Option<Qwen3TeSymbols>,
    vae_ext: Option<VaeExtSymbols>,
    darkroom_fx: Option<DarkroomFxSymbols>,
    lora_fold: Option<LoraFoldSymbols>,
    optical_v4: Option<OpticalV4Symbols>,
    samplers: Option<SamplersSymbols>,
    edit_ops: Option<EditOpsSymbols>,
    alpha_matting: Option<AlphaMattingSymbols>,
    face_roi: Option<FaceRoiSymbols>,
    concept_attn: Option<ConceptAttentionSymbols>,
    e1v2c_edit: Option<E1v2cEditSymbols>,
    flux_ref_nag_dype: Option<FluxRefNagDypeSymbols>,
    seedvr2: Option<SeedVr2Symbols>,
    minimax_h3: Option<MinimaxH3Symbols>,
    z_image: Option<ZImageSymbols>,
    depth: Option<DepthSymbols>,
    ben3: Option<Ben3Symbols>,
    photo_color_optics: Option<PhotoColorOpticsSymbols>,
    halo_cranial_axis: Option<HaloCranialAxisSymbols>,
    qwen21_stack: Option<Qwen21StackSymbols>,
    qwen21_tokenizer: Option<Qwen21TokenizerSymbols>,
    ideogram46: Option<Ideogram46Symbols>,
    raw32_vae_decode: Option<Raw32VaeDecodeSymbols>,
    ntss_relight: Option<NtssRelightSymbols>,
    caps: EngineCapabilities,
    _library: Option<Library>,
}

// SAFETY: `Library` and resolved function pointers are immutable after construction; all stateful
// CUDA operations serialize through the mutex inside `StudioService`.
unsafe impl Send for DynamicEngine {}
unsafe impl Sync for DynamicEngine {}

impl DynamicEngine {
    /// Attempt to load `ferrite_dit` from standard locations; never panics and falls back cleanly
    /// to `EngineMode::Offline` when the shared library is absent.
    pub fn probe_auto() -> Self {
        Self::probe_from_paths(&candidate_library_paths(None))
    }

    /// Construct a purely offline handle without probing disk/GPU (ideal for deterministic tests).
    pub fn offline(reason: impl Into<String>) -> Self {
        Self {
            _library: None,
            core_kernels: None,
            core_dit: None,
            qwen3_te: None,
            vae_ext: None,
            darkroom_fx: None,
            lora_fold: None,
            optical_v4: None,
            samplers: None,
            edit_ops: None,
            alpha_matting: None,
            face_roi: None,
            concept_attn: None,
            e1v2c_edit: None,
            flux_ref_nag_dype: None,
            seedvr2: None,
            minimax_h3: None,
            z_image: None,
            depth: None,
            ben3: None,
            photo_color_optics: None,
            halo_cranial_axis: None,
            qwen21_stack: None,
            qwen21_tokenizer: None,
            ideogram46: None,
            raw32_vae_decode: None,
            ntss_relight: None,
            caps: EngineCapabilities::offline(Vec::new(), Some(reason.into())),
        }
    }

    /// Probe an explicit path first, falling back to offline mode if missing or unloadable.
    pub fn probe_explicit(path: &Path) -> Self {
        Self::probe_from_paths(&[path.to_path_buf()])
    }

    /// Probe an ordered list of candidate library paths.
    pub fn probe_from_paths(candidates: &[PathBuf]) -> Self {
        let searched: Vec<String> = candidates
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect();
        let mut last_err: Option<String> = None;

        for path in candidates {
            // Skip explicit filesystem paths that obviously don't exist to avoid slow dlopen error spam,
            // while still allowing bare filenames (`ferrite_dit.dll` / `libferrite_dit.so`) to search PATH.
            if path.components().count() > 1 && !path.exists() {
                continue;
            }
            // SAFETY: Loading a platform shared library matching the Ferrite-DiT C ABI.
            match unsafe { Library::new(path) } {
                Ok(lib) => {
                    // SAFETY: Signatures match the public headers verified by ABI layout tests.
                    let (
                        core_kernels,
                        core_dit,
                        qwen3_te,
                        vae_ext,
                        darkroom_fx,
                        lora_fold,
                        optical_v4,
                        samplers,
                        edit_ops,
                        alpha_matting,
                        face_roi,
                        concept_attn,
                        e1v2c_edit,
                        flux_ref_nag_dype,
                        seedvr2,
                        minimax_h3,
                        zimage,
                        depth,
                        ben3,
                        photo_color_optics,
                        halo_cranial_axis,
                        qwen21_stack,
                        q21tok,
                        ido46,
                        r32vae,
                        ntss,
                        resolved_kernels,
                    ) = unsafe {
                        let ck = probe_core_kernels(&lib);
                        let c = probe_core_dit(&lib);
                        let te = probe_qwen3_te(&lib);
                        let ve = probe_vae_ext(&lib);
                        let fx = probe_darkroom_fx(&lib);
                        let lf = probe_lora_fold(&lib);
                        let ov4 = probe_optical_v4(&lib);
                        let smp = probe_samplers(&lib);
                        let eo = probe_edit_ops(&lib);
                        let am = probe_alpha_matting(&lib);
                        let froi = probe_face_roi(&lib);
                        let ca = probe_concept_attn(&lib);
                        let e1 = probe_e1v2c_edit(&lib);
                        let frnd = probe_flux_ref_nag_dype(&lib);
                        let sv2 = probe_seedvr2(&lib);
                        let mmh3 = probe_minimax_h3(&lib);
                        let zi = probe_zimage(&lib);
                        let dp = probe_depth(&lib);
                        let bn3 = probe_ben3(&lib);
                        let pco = probe_photo_color_optics(&lib);
                        let hca = probe_halo_cranial_axis(&lib);
                        let q21 = probe_qwen21_stack(&lib);
                        let q21tok = probe_qwen21_tokenizer(&lib);
                        let ido46 = probe_ideogram46(&lib);
                        let r32vae = probe_raw32_vae_decode(&lib);
                        let ntss = probe_ntss_relight(&lib);
                        let rk = CORE_KERNEL_EXPORTS
                            .iter()
                            .filter(|sym| {
                                let mut buf = sym.as_bytes().to_vec();
                                buf.push(0);
                                lib.get::<*const c_void>(&buf).is_ok()
                            })
                            .count();
                        (
                            ck, c, te, ve, fx, lf, ov4, smp, eo, am, froi, ca, e1, frnd, sv2, mmh3,
                            zi, dp, bn3, pco, hca, q21, q21tok, ido46, r32vae, ntss, rk,
                        )
                    };
                    // Avoid invoking CUDA device queries if core_dit failed to resolve.
                    let nvfp4_hw = core_dit.map(|c| {
                        // SAFETY: Pure query returning 0 or 1.
                        unsafe { (c.nvfp4_is_supported)() != 0 }
                    });
                    let any_group = core_dit.is_some()
                        || core_kernels.is_some()
                        || concept_attn.is_some()
                        || qwen3_te.is_some()
                        || vae_ext.is_some()
                        || darkroom_fx.is_some()
                        || lora_fold.is_some()
                        || optical_v4.is_some()
                        || samplers.is_some()
                        || edit_ops.is_some()
                        || alpha_matting.is_some()
                        || e1v2c_edit.is_some()
                        || flux_ref_nag_dype.is_some()
                        || seedvr2.is_some()
                        || minimax_h3.is_some()
                        || zimage.is_some()
                        || depth.is_some()
                        || ben3.is_some()
                        || photo_color_optics.is_some()
                        || halo_cranial_axis.is_some()
                        || qwen21_stack.is_some()
                        || ido46.is_some()
                        || ntss.is_some();
                    let caps = EngineCapabilities {
                        engine_mode: if any_group {
                            EngineMode::Cuda
                        } else {
                            EngineMode::Offline
                        },
                        library_path: Some(path.to_string_lossy().into_owned()),
                        load_error: if any_group {
                            None
                        } else {
                            Some("Library loaded but exported zero recognized fdit_* capability groups".into())
                        },
                        searched_paths: searched,
                        core_dit: core_dit.is_some(),
                        qwen3_te: qwen3_te.is_some(),
                        vae_ext: vae_ext.is_some(),
                        darkroom_fx: darkroom_fx.is_some(),
                        lora_fold: lora_fold.is_some(),
                        optical_v4: optical_v4.is_some(),
                        samplers: samplers.is_some(),
                        edit_ops: edit_ops.is_some(),
                        alpha_matting: alpha_matting.is_some(),
                        has_e1v2c_edit: e1v2c_edit.is_some(),
                        has_flux_ref_nag_dype: flux_ref_nag_dype.is_some(),
                        has_seedvr2: seedvr2.is_some(),
                        has_minimax_h3: minimax_h3.is_some(),
                        has_z_image: zimage.is_some(),
                        has_ideogram46: ido46.is_some(),
                        has_ntss_relight: ntss.is_some(),
                        has_depth: depth.is_some(),
                        has_ben3: ben3.is_some(),
                        nvfp4_hw_supported: nvfp4_hw,
                        resolved_core_kernels: resolved_kernels,
                        total_core_kernels: CORE_KERNEL_EXPORTS.len(),
                        platform_library_name: platform_lib_filename().to_string(),
                    };
                    return Self {
                        _library: Some(lib),
                        core_kernels,
                        core_dit,
                        qwen3_te,
                        vae_ext,
                        darkroom_fx,
                        lora_fold,
                        optical_v4,
                        samplers,
                        edit_ops,
                        alpha_matting,
                        face_roi,
                        concept_attn,
                        e1v2c_edit,
                        flux_ref_nag_dype,
                        seedvr2,
                        minimax_h3,
                        z_image: zimage,
                        depth,
                        ben3,
                        photo_color_optics,
                        halo_cranial_axis,
                        qwen21_stack,
                        qwen21_tokenizer: q21tok,
                        ideogram46: ido46,
                        raw32_vae_decode: r32vae,
                        ntss_relight: ntss,
                        caps,
                    };
                }
                Err(e) => {
                    last_err = Some(format!("{}: {e}", path.display()));
                }
            }
        }

        let msg = last_err.unwrap_or_else(|| {
            format!(
                "{} not found in search paths; set FERRITE_DIT_LIB or place next to executable",
                platform_lib_filename()
            )
        });
        Self {
            _library: None,
            core_kernels: None,
            core_dit: None,
            qwen3_te: None,
            vae_ext: None,
            darkroom_fx: None,
            lora_fold: None,
            optical_v4: None,
            samplers: None,
            edit_ops: None,
            alpha_matting: None,
            face_roi: None,
            concept_attn: None,
            e1v2c_edit: None,
            flux_ref_nag_dype: None,
            seedvr2: None,
            minimax_h3: None,
            z_image: None,
            depth: None,
            ben3: None,
            photo_color_optics: None,
            halo_cranial_axis: None,
            qwen21_stack: None,
            qwen21_tokenizer: None,
            ideogram46: None,
            raw32_vae_decode: None,
            ntss_relight: None,
            caps: EngineCapabilities::offline(searched, Some(msg)),
        }
    }

    pub fn capabilities(&self) -> &EngineCapabilities {
        &self.caps
    }

    pub fn is_online(&self) -> bool {
        self.caps.engine_mode == EngineMode::Cuda
    }

    pub fn core_kernels(&self) -> Result<&CoreKernelSymbols, FfiError> {
        self.require_lib()?;
        self.core_kernels
            .as_ref()
            .ok_or(FfiError::MissingCapability("core_kernels"))
    }

    pub fn core_dit(&self) -> Result<&CoreDitSymbols, FfiError> {
        if self._library.is_none() {
            return Err(FfiError::Offline(
                self.caps
                    .load_error
                    .clone()
                    .unwrap_or_else(|| "no library loaded".into()),
            ));
        }
        self.core_dit
            .as_ref()
            .ok_or(FfiError::MissingCapability("core_dit"))
    }

    /// Wave FD-W33b Ideogram 4.6 Dev engine symbol group (12 exports).
    pub fn ideogram46(&self) -> Result<&Ideogram46Symbols, FfiError> {
        self.require_lib()?;
        self.ideogram46
            .as_ref()
            .ok_or(FfiError::MissingCapability("ideogram46"))
    }

    /// Wave FD-W33c raw-32ch Hann VAE decode export.
    pub fn raw32_vae_decode(&self) -> Result<&Raw32VaeDecodeSymbols, FfiError> {
        self.require_lib()?;
        self.raw32_vae_decode
            .as_ref()
            .ok_or(FfiError::MissingCapability("raw32_vae_decode"))
    }

    /// Wave FD-W33d clean alias for [`DynamicEngine::ideogram46`] — the Ideogram 4.6 Dev engine
    /// symbol group (12 `FDIT_API` exports from fdit_ideogram46.h).
    pub fn ideogram46_symbols(&self) -> Result<&Ideogram46Symbols, FfiError> {
        self.ideogram46()
    }

    /// Wave FD-W33d clean alias for [`DynamicEngine::raw32_vae_decode`] — the
    /// `fdit_flux2_vae_decode_raw32_hann_rgb8` export used by the Ideogram 4.6 VAE phase.
    pub fn flux2_vae_decode_raw32(&self) -> Result<&Raw32VaeDecodeSymbols, FfiError> {
        self.raw32_vae_decode()
    }

    /// Wave FD-W35 Pure-CUDA 26MP 3D-NTSS Relight Compositor symbol group (3 exports).
    pub fn ntss_relight(&self) -> Result<&NtssRelightSymbols, FfiError> {
        self.require_lib()?;
        self.ntss_relight
            .as_ref()
            .ok_or(FfiError::MissingCapability("ntss_relight"))
    }

    pub fn qwen3_te(&self) -> Result<&Qwen3TeSymbols, FfiError> {
        self.require_lib()?;
        self.qwen3_te
            .as_ref()
            .ok_or(FfiError::MissingCapability("qwen3_te"))
    }

    pub fn vae_ext(&self) -> Result<&VaeExtSymbols, FfiError> {
        self.require_lib()?;
        self.vae_ext
            .as_ref()
            .ok_or(FfiError::MissingCapability("vae_ext"))
    }

    pub fn darkroom_fx(&self) -> Result<&DarkroomFxSymbols, FfiError> {
        self.require_lib()?;
        self.darkroom_fx
            .as_ref()
            .ok_or(FfiError::MissingCapability("darkroom_fx"))
    }

    pub fn lora_fold(&self) -> Result<&LoraFoldSymbols, FfiError> {
        self.require_lib()?;
        self.lora_fold
            .as_ref()
            .ok_or(FfiError::MissingCapability("lora_fold"))
    }

    pub fn optical_v4(&self) -> Result<&OpticalV4Symbols, FfiError> {
        self.require_lib()?;
        self.optical_v4
            .as_ref()
            .ok_or(FfiError::MissingCapability("optical_v4"))
    }

    pub fn samplers(&self) -> Result<&SamplersSymbols, FfiError> {
        self.require_lib()?;
        self.samplers
            .as_ref()
            .ok_or(FfiError::MissingCapability("samplers"))
    }

    pub fn edit_ops(&self) -> Result<&EditOpsSymbols, FfiError> {
        self.require_lib()?;
        self.edit_ops
            .as_ref()
            .ok_or(FfiError::MissingCapability("edit_ops"))
    }

    pub fn alpha_matting(&self) -> Result<&AlphaMattingSymbols, FfiError> {
        self.require_lib()?;
        self.alpha_matting
            .as_ref()
            .ok_or(FfiError::MissingCapability("alpha_matting"))
    }

    pub fn face_roi(&self) -> Result<&FaceRoiSymbols, FfiError> {
        self.require_lib()?;
        self.face_roi
            .as_ref()
            .ok_or(FfiError::MissingCapability("face_roi"))
    }

    pub fn concept_attn(&self) -> Option<&ConceptAttentionSymbols> {
        self.concept_attn.as_ref()
    }

    pub fn e1v2c_edit(&self) -> Result<&E1v2cEditSymbols, FfiError> {
        self.require_lib()?;
        self.e1v2c_edit
            .as_ref()
            .ok_or(FfiError::MissingCapability("e1v2c_edit"))
    }

    pub fn flux_ref_nag_dype(&self) -> Result<&FluxRefNagDypeSymbols, FfiError> {
        self.require_lib()?;
        self.flux_ref_nag_dype
            .as_ref()
            .ok_or(FfiError::MissingCapability("flux_ref_nag_dype"))
    }

    pub fn seedvr2(&self) -> Result<&SeedVr2Symbols, FfiError> {
        self.require_lib()?;
        self.seedvr2
            .as_ref()
            .ok_or(FfiError::MissingCapability("seedvr2"))
    }

    pub fn minimax_h3(&self) -> Result<&MinimaxH3Symbols, FfiError> {
        self.require_lib()?;
        self.minimax_h3
            .as_ref()
            .ok_or(FfiError::MissingCapability("minimax_h3"))
    }

    pub fn z_image(&self) -> Result<&ZImageSymbols, FfiError> {
        self.require_lib()?;
        self.z_image
            .as_ref()
            .ok_or(FfiError::MissingCapability("z_image"))
    }

    /// Resolve `FditZImageConfig` via live C ABI when loaded, else exact CPU mirror.
    pub fn zimage_default_config(&self) -> FditZImageConfig {
        if let Ok(zi) = self.z_image() {
            let mut cfg = FditZImageConfig::default();
            // SAFETY: `default_config` fills every field; `cfg` is a valid out-param.
            unsafe { (zi.default_config)(&mut cfg) };
            return cfg;
        }
        FditZImageConfig::default()
    }

    pub fn depth(&self) -> Result<&DepthSymbols, FfiError> {
        self.require_lib()?;
        self.depth
            .as_ref()
            .ok_or(FfiError::MissingCapability("depth"))
    }

    /// Resolved `fdit_ben3_*` symbol group (Wave FD-W11b BEN3 matting engine).
    pub fn ben3(&self) -> Result<&Ben3Symbols, FfiError> {
        self.require_lib()?;
        self.ben3
            .as_ref()
            .ok_or(FfiError::MissingCapability("ben3"))
    }

    /// Resolved Wave FD-W19..W24 Photo/Color/Optical-Sculpt symbol group (47 exports).
    pub fn photo_color_optics(&self) -> Result<&PhotoColorOpticsSymbols, FfiError> {
        self.require_lib()?;
        self.photo_color_optics
            .as_ref()
            .ok_or(FfiError::MissingCapability("photo_color_optics"))
    }

    /// Resolved Wave FD-W19h cranial-axis halo solver symbol group (fdit_halo_3d.h extension).
    pub fn halo_cranial_axis(&self) -> Result<&HaloCranialAxisSymbols, FfiError> {
        self.require_lib()?;
        self.halo_cranial_axis
            .as_ref()
            .ok_or(FfiError::MissingCapability("halo_cranial_axis"))
    }

    /// Resolved FD-Q21 Pure-CUDA Qwen-Image-2.1 stack symbol group (25 exports).
    pub fn qwen21_stack(&self) -> Result<&Qwen21StackSymbols, FfiError> {
        self.require_lib()?;
        self.qwen21_stack
            .as_ref()
            .ok_or(FfiError::MissingCapability("qwen21_stack"))
    }

    /// Resolved FD-Q21-W5d byte-level BPE tokenizer symbol group (5 exports).
    pub fn qwen21_tokenizer(&self) -> Result<&Qwen21TokenizerSymbols, FfiError> {
        self.require_lib()?;
        self.qwen21_tokenizer
            .as_ref()
            .ok_or(FfiError::MissingCapability("qwen21_tokenizer"))
    }

    /// Resolve `FditDepthBokehConfig` via live C ABI when loaded, else exact CPU mirror.
    pub fn depth_bokeh_default_config(&self) -> FditDepthBokehConfig {
        if let Ok(d) = self.depth() {
            let mut cfg = FditDepthBokehConfig::default();
            // SAFETY: `fdit_depth_bokeh_default_config` fills every field; `cfg` is a valid out-param.
            unsafe { (d.bokeh_default_config)(&mut cfg) };
            return cfg;
        }
        FditDepthBokehConfig::default()
    }

    /// Device workspace bytes for `fdit_depth_bokeh_apply_f32`: live C ABI when loaded,
    /// else CPU mirror (`w*h*16` B/px for w > 0 && h > 0, else 0). Overflow-safe:
    /// dims whose product exceeds `usize` clamp to `usize::MAX` (never allocatable).
    pub fn depth_bokeh_ws_bytes(&self, w: i32, h: i32) -> usize {
        if let Ok(d) = self.depth() {
            // SAFETY: Pure query returning the required byte count.
            return unsafe { (d.bokeh_ws_bytes)(w, h) };
        }
        if w > 0 && h > 0 {
            (w as usize)
                .checked_mul(h as usize)
                .and_then(|bytes| bytes.checked_mul(16))
                .unwrap_or(usize::MAX)
        } else {
            0
        }
    }

    /// Resolve `FditAttentiveEraserConfig` via live C ABI when loaded, else exact CPU mirror.
    pub fn eraser_default_config(&self) -> FditAttentiveEraserConfig {
        if let Some(e1) = &self.e1v2c_edit {
            let mut cfg = FditAttentiveEraserConfig::default();
            // SAFETY: Pure CPU struct initializer accepting valid non-null stack pointer.
            unsafe { (e1.eraser_default_config)(&mut cfg) };
            cfg
        } else {
            FditAttentiveEraserConfig::default()
        }
    }

    /// Resolve `FditFkConfig` via live C ABI when loaded, else exact CPU mirror.
    pub fn fk_default_config(&self) -> FditFkConfig {
        if let Some(e1) = &self.e1v2c_edit {
            let mut cfg = FditFkConfig::default();
            // SAFETY: Pure CPU struct initializer accepting valid non-null stack pointer.
            unsafe { (e1.fk_default_config)(&mut cfg) };
            cfg
        } else {
            FditFkConfig::default()
        }
    }

    /// Resolve `FditLanPaintConfig` via live C ABI when loaded, else exact CPU mirror.
    pub fn lanpaint_default_config(&self) -> FditLanPaintConfig {
        if let Some(e1) = &self.e1v2c_edit {
            let mut cfg = FditLanPaintConfig::default();
            // SAFETY: Pure CPU struct initializer accepting valid non-null stack pointer.
            unsafe { (e1.lanpaint_default_config)(&mut cfg) };
            cfg
        } else {
            FditLanPaintConfig::default()
        }
    }

    /// Resolve `FditSeedVr2DitConfig` via live C ABI when loaded, else exact CPU mirror.
    pub fn seedvr2_dit_default_config(&self) -> FditSeedVr2DitConfig {
        if let Some(sv) = &self.seedvr2 {
            let mut cfg = FditSeedVr2DitConfig::default();
            // SAFETY: Pure CPU struct initializer accepting valid non-null stack pointer.
            unsafe { (sv.dit_default_config)(&mut cfg) };
            cfg
        } else {
            FditSeedVr2DitConfig::default()
        }
    }

    /// Resolve `FditSeedVr2UpscaleParams` via live C ABI when loaded, else exact CPU mirror.
    pub fn seedvr2_upscale_default_params(&self) -> FditSeedVr2UpscaleParams {
        if let Some(sv) = &self.seedvr2 {
            let mut params = FditSeedVr2UpscaleParams::default();
            // SAFETY: Pure CPU struct initializer accepting valid non-null stack pointer.
            unsafe { (sv.upscale_default_params)(&mut params) };
            params
        } else {
            FditSeedVr2UpscaleParams::default()
        }
    }

    /// Resolve `FditMinimaxH3VaeConfig` via live C ABI when loaded, else exact CPU mirror.
    pub fn minimax_h3_vae_default_config(&self) -> FditMinimaxH3VaeConfig {
        if let Some(mm) = &self.minimax_h3 {
            let mut cfg = FditMinimaxH3VaeConfig::default();
            // SAFETY: Pure CPU struct initializer accepting valid non-null stack pointer.
            unsafe { (mm.vae_default_config)(&mut cfg) };
            cfg
        } else {
            FditMinimaxH3VaeConfig::default()
        }
    }

    /// Resolve `FditMinimaxH3DitConfig` via live C ABI when loaded, else exact CPU mirror.
    pub fn minimax_h3_dit_default_config(&self) -> FditMinimaxH3DitConfig {
        if let Some(mm) = &self.minimax_h3 {
            let mut cfg = FditMinimaxH3DitConfig::default();
            // SAFETY: Pure CPU struct initializer accepting valid non-null stack pointer.
            unsafe { (mm.dit_default_config)(&mut cfg) };
            cfg
        } else {
            FditMinimaxH3DitConfig::default()
        }
    }

    /// Resolve `FditMinimaxH3SampleParams` via live C ABI when loaded, else exact CPU mirror.
    pub fn minimax_h3_sample_default_params(&self) -> FditMinimaxH3SampleParams {
        if let Some(mm) = &self.minimax_h3 {
            let mut params = FditMinimaxH3SampleParams::default();
            // SAFETY: Pure CPU struct initializer accepting valid non-null stack pointer.
            unsafe { (mm.sample_default_params)(&mut params) };
            params
        } else {
            FditMinimaxH3SampleParams::default()
        }
    }

    /// Resolve default `FditOpticalV4Config` for `preset` using live C ABI when attached,
    /// falling back to the exact deterministic CPU mirror offline.
    pub fn optical_v4_default_config(&self, preset: i32) -> FditOpticalV4Config {
        if let Some(ov4) = &self.optical_v4 {
            let mut cfg = FditOpticalV4Config::default();
            // SAFETY: Pure CPU struct initializer accepting valid non-null stack pointer.
            unsafe { (ov4.default_config)(&mut cfg, preset) };
            cfg
        } else {
            FditOpticalV4Config::from_preset_cpu(preset)
        }
    }

    /// Build calibrated `FditOpticalV4Config` honoring `V41_LEGACY` (exact 0-ULP V4.1 bypass)
    /// and clamping finite `pop_strength` into `[0.0, 2.0]`.
    pub fn optical_v4_config(&self, preset: i32, pop_strength: f32) -> FditOpticalV4Config {
        let mut cfg = self.optical_v4_default_config(preset);
        if preset == FDIT_OPT_PRESET_V41_LEGACY {
            cfg.enable_3dpop = 0;
            cfg.pop_strength = 0.0;
        } else {
            let s = if pop_strength.is_finite() {
                pop_strength.clamp(0.0, 2.0)
            } else {
                1.0
            };
            cfg.pop_strength = s;
            cfg.enable_3dpop = i32::from(s > 0.0);
        }
        cfg
    }

    /// Resolve default `FditSchedParams` via live C ABI when loaded, else exact CPU mirror.
    pub fn sched_default_params(&self) -> FditSchedParams {
        if let Some(smp) = &self.samplers {
            let mut p = FditSchedParams::default();
            // SAFETY: Pure CPU struct initializer accepting valid non-null stack pointer.
            unsafe { (smp.sched_default_params)(&mut p) };
            p
        } else {
            FditSchedParams::default()
        }
    }

    /// Resolve default `FditSamplerConfig` via live C ABI when loaded, else exact CPU mirror.
    pub fn sampler_default_config(&self) -> FditSamplerConfig {
        if let Some(smp) = &self.samplers {
            let mut c = FditSamplerConfig::default();
            // SAFETY: Pure CPU struct initializer accepting valid non-null stack pointer.
            unsafe { (smp.sampler_default_config)(&mut c) };
            c
        } else {
            FditSamplerConfig::default()
        }
    }

    /// Build decreasing FP64 sigma schedule (`steps + 1` values ending in `0.0`) via C ABI.
    pub fn build_sigmas_f64(
        &self,
        scheduler_type: i32,
        params: &FditSchedParams,
    ) -> Result<Vec<f64>, FfiError> {
        let smp = self.samplers()?;
        if !(1..=4096).contains(&params.steps) {
            return Err(FfiError::InvalidArgument(
                "scheduler steps must be in [1, 4096]",
            ));
        }
        let mut sigmas = vec![0.0_f64; (params.steps as usize) + 1];
        // SAFETY: `sigmas` has length `params.steps + 1` matching `fdit_build_sigmas_f64` contract.
        let rc = unsafe { (smp.build_sigmas_f64)(scheduler_type, params, sigmas.as_mut_ptr()) };
        if rc != 0 {
            return Err(FfiError::CallFailed {
                func: "fdit_build_sigmas_f64",
                code: rc,
                detail: String::new(),
            });
        }
        Ok(sigmas)
    }

    /// Resolve default `FditEditComposeConfig` via live C ABI when loaded, else exact CPU mirror.
    pub fn edit_compose_default_config(&self) -> FditEditComposeConfig {
        if let Some(eo) = &self.edit_ops {
            let mut cfg = FditEditComposeConfig::default();
            // SAFETY: Pure CPU struct initializer accepting valid non-null stack pointer.
            unsafe { (eo.compose_default_config)(&mut cfg) };
            cfg
        } else {
            FditEditComposeConfig::default()
        }
    }

    /// Resolve default `FditForegroundMlConfig` (Germer 2020 MLFE v2) via live C ABI when loaded,
    /// else exact CPU mirror.
    pub fn alpha_foreground_ml_default_config(&self) -> FditForegroundMlConfig {
        if let Some(am) = &self.alpha_matting {
            let mut cfg = FditForegroundMlConfig::default();
            // SAFETY: Pure CPU struct initializer accepting valid non-null stack pointer.
            unsafe { (am.foreground_ml_default_config)(&mut cfg) };
            cfg
        } else {
            FditForegroundMlConfig::default()
        }
    }

    fn require_lib(&self) -> Result<(), FfiError> {
        if self._library.is_none() {
            return Err(FfiError::Offline(
                self.caps
                    .load_error
                    .clone()
                    .unwrap_or_else(|| "no library loaded".into()),
            ));
        }
        Ok(())
    }

    /// Map the 3 primary Darkroom sliders + film stock to calibrated `FditDarkroomParams`.
    /// Uses the live C ABI `fdit_darkroom_params_from_studio` when available, otherwise the
    /// deterministic CPU fallback mirror.
    pub fn darkroom_params_from_studio(
        &self,
        texture: f32,
        atmosphere: f32,
        film_grade: f32,
        stock: i32,
    ) -> FditDarkroomParams {
        if let Some(fx) = &self.darkroom_fx {
            // SAFETY: Pure value-returning C helper, no pointers dereferenced.
            unsafe { (fx.params_from_studio)(texture, atmosphere, film_grade, stock) }
        } else {
            FditDarkroomParams::from_studio_cpu(texture, atmosphere, film_grade, stock)
        }
    }

    /// Safe wrapper around `fdit_lora_fold_dry_run` (header-only compatibility check, 0 B VRAM).
    pub fn lora_fold_dry_run(
        &self,
        base_path: &str,
        loras: &[(String, f32)],
    ) -> Result<(i32, i32), FfiError> {
        let lf = self.lora_fold()?;
        let num_loras = i32::try_from(loras.len())
            .map_err(|_| FfiError::InvalidArgument("LoRA list length exceeds i32::MAX"))?;
        let c_base = CString::new(base_path)?;
        let c_paths: Vec<CString> = loras
            .iter()
            .map(|(p, _)| CString::new(p.as_str()))
            .collect::<Result<_, _>>()?;
        let ptrs: Vec<*const c_char> = c_paths.iter().map(|s| s.as_ptr()).collect();
        let strengths: Vec<f32> = loras.iter().map(|(_, s)| *s).collect();
        let mut mapped: i32 = 0;
        let mut unmapped: i32 = 0;
        let mut err_buf = [0 as c_char; 512];
        // SAFETY: All CStrings and slices remain live across the synchronous FFI call.
        let rc = unsafe {
            (lf.dry_run)(
                c_base.as_ptr(),
                ptrs.as_ptr(),
                strengths.as_ptr(),
                num_loras,
                &mut mapped,
                &mut unmapped,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if rc != FDIT_LORA_OK {
            let msg = c_buf_to_string(&err_buf);
            let detail = if msg.is_empty() {
                String::new()
            } else {
                format!(": {msg}")
            };
            return Err(FfiError::CallFailed {
                func: "fdit_lora_fold_dry_run",
                code: rc,
                detail,
            });
        }
        Ok((mapped, unmapped))
    }

    /// Safe wrapper around `fdit_lora_fold_convrot` (atomic algebraic FWHT-256 ConvRot folding).
    pub fn lora_fold_convrot(
        &self,
        base_path: &str,
        loras: &[(String, f32)],
        out_path: &str,
        opts: Option<FditLoraFoldOptions>,
    ) -> Result<FditLoraFoldStats, FfiError> {
        let lf = self.lora_fold()?;
        let num_loras = i32::try_from(loras.len())
            .map_err(|_| FfiError::InvalidArgument("LoRA list length exceeds i32::MAX"))?;
        let c_base = CString::new(base_path)?;
        let c_out = CString::new(out_path)?;
        let c_paths: Vec<CString> = loras
            .iter()
            .map(|(p, _)| CString::new(p.as_str()))
            .collect::<Result<_, _>>()?;
        let ptrs: Vec<*const c_char> = c_paths.iter().map(|s| s.as_ptr()).collect();
        let strengths: Vec<f32> = loras.iter().map(|(_, s)| *s).collect();
        let mut effective_opts = FditLoraFoldOptions::default();
        if let Some(o) = opts {
            effective_opts = o;
        } else {
            // SAFETY: Valid mutable pointer to stack-allocated struct.
            unsafe { (lf.options_default)(&mut effective_opts) };
        }
        let mut stats = FditLoraFoldStats::default();
        // SAFETY: All CStrings, arrays, and structs stay valid for the full synchronous call.
        let rc = unsafe {
            (lf.fold_convrot)(
                c_base.as_ptr(),
                ptrs.as_ptr(),
                strengths.as_ptr(),
                num_loras,
                c_out.as_ptr(),
                &effective_opts,
                None,
                std::ptr::null_mut(),
                &mut stats,
            )
        };
        if rc != FDIT_LORA_OK {
            let msg = stats.error_message();
            let detail = if msg.is_empty() {
                String::new()
            } else {
                format!(": {msg}")
            };
            return Err(FfiError::CallFailed {
                func: "fdit_lora_fold_convrot",
                code: rc,
                detail,
            });
        }
        Ok(stats)
    }

    /// Safe helper for `fdit_exr_write_f32_as_f16` (zero-dep 16-bit OpenEXR v2 scanline export).
    pub fn exr_write_f32_as_f16(
        &self,
        path: &str,
        rgb_f32: &[f32],
        width: i32,
        height: i32,
    ) -> Result<(), FfiError> {
        let fx = self.darkroom_fx()?;
        if width <= 0 || height <= 0 {
            return Err(FfiError::CallFailed {
                func: "fdit_exr_write_f32_as_f16",
                code: -1,
                detail: ": width and height must be positive".into(),
            });
        }
        let need = (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(3);
        if rgb_f32.len() < need {
            return Err(FfiError::CallFailed {
                func: "fdit_exr_write_f32_as_f16",
                code: -1,
                detail: format!(": buffer len {} < required {need}", rgb_f32.len()),
            });
        }
        let c_path = CString::new(path)?;
        // SAFETY: Buffer length validated >= width * height * 3.
        let rc =
            unsafe { (fx.exr_write_f32_as_f16)(c_path.as_ptr(), rgb_f32.as_ptr(), width, height) };
        if rc != 0 {
            return Err(FfiError::CallFailed {
                func: "fdit_exr_write_f32_as_f16",
                code: rc,
                detail: String::new(),
            });
        }
        Ok(())
    }

    /// Read an optional NUL-terminated C string pointer returned by a `ferrite_dit` export.
    ///
    /// # Safety
    /// If `ptr` is non-null, it must point to a valid, readable, NUL-terminated C string for the
    /// duration of this call.
    pub unsafe fn cstr_to_string(ptr: *const c_char) -> String {
        if ptr.is_null() {
            return String::new();
        }
        // SAFETY: Upheld by caller contract documented above.
        unsafe { CStr::from_ptr(ptr).to_string_lossy().into_owned() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of};

    /// Exact 64-bit LP64 / LLP64 C ABI layout verification matching `cc -std=c11` output
    /// against `ferrite_dit_api.h`, `fdit_vae_ext.h`, `fdit_darkroom_fx.h`, and `fdit_lora_fold.h`.
    #[test]
    #[cfg(target_pointer_width = "64")]
    fn c_abi_struct_layouts_match_headers_64bit() {
        assert_eq!(size_of::<FditFlux3Stats>(), 88);
        assert_eq!(align_of::<FditFlux3Stats>(), 8);
        assert_eq!(offset_of!(FditFlux3Stats, weights_vram_bytes), 24);
        assert_eq!(offset_of!(FditFlux3Stats, i8_layers), 40);
        assert_eq!(offset_of!(FditFlux3Stats, nvfp4_layers), 84);

        assert_eq!(size_of::<FditFlux2VaeStats>(), 56);
        assert_eq!(align_of::<FditFlux2VaeStats>(), 8);
        assert_eq!(offset_of!(FditFlux2VaeStats, tiles_x), 32);
        assert_eq!(offset_of!(FditFlux2VaeStats, sync_groupnorm), 48);

        assert_eq!(size_of::<FditQwen3TeInfo>(), 144);
        assert_eq!(align_of::<FditQwen3TeInfo>(), 8);
        assert_eq!(offset_of!(FditQwen3TeInfo, rope_theta), 96);
        assert_eq!(offset_of!(FditQwen3TeInfo, weights_vram_bytes), 104);
        assert_eq!(offset_of!(FditQwen3TeInfo, load_ms), 128);
        assert_eq!(offset_of!(FditQwen3TeInfo, encode_ms), 136);

        assert_eq!(size_of::<FditFlux2VaeExtStats>(), 64);
        assert_eq!(align_of::<FditFlux2VaeExtStats>(), 8);
        assert_eq!(offset_of!(FditFlux2VaeExtStats, enc_weights_vram_bytes), 24);
        assert_eq!(offset_of!(FditFlux2VaeExtStats, encoder_loaded), 56);

        assert_eq!(size_of::<FditLut3d>(), 48);
        assert_eq!(align_of::<FditLut3d>(), 8);
        assert_eq!(offset_of!(FditLut3d, domain_max), 16);
        assert_eq!(offset_of!(FditLut3d, host_rgba), 32);
        assert_eq!(offset_of!(FditLut3d, dev_rgba), 40);

        assert_eq!(size_of::<FditDarkroomParams>(), 96);
        assert_eq!(align_of::<FditDarkroomParams>(), 8);
        assert_eq!(offset_of!(FditDarkroomParams, film_stock), 56);
        assert_eq!(offset_of!(FditDarkroomParams, lut), 64);
        assert_eq!(offset_of!(FditDarkroomParams, lut_strength), 72);
        assert_eq!(offset_of!(FditDarkroomParams, strip_halo_rows), 88);

        assert_eq!(size_of::<FditRubricResult>(), 80);
        assert_eq!(align_of::<FditRubricResult>(), 8);
        assert_eq!(offset_of!(FditRubricResult, bokeh_mask_auto), 56);
        assert_eq!(offset_of!(FditRubricResult, pass_all), 76);

        assert_eq!(size_of::<FditLoraFoldOptions>(), 32);
        assert_eq!(align_of::<FditLoraFoldOptions>(), 8);
        assert_eq!(offset_of!(FditLoraFoldOptions, num_threads), 20);
        assert_eq!(offset_of!(FditLoraFoldOptions, max_tile_bytes), 24);

        assert_eq!(size_of::<FditLoraFoldStats>(), 328);
        assert_eq!(align_of::<FditLoraFoldStats>(), 8);
        assert_eq!(offset_of!(FditLoraFoldStats, min_cos), 24);
        assert_eq!(offset_of!(FditLoraFoldStats, out_size_bytes), 56);
        assert_eq!(offset_of!(FditLoraFoldStats, peak_vram_bytes), 64);
        assert_eq!(offset_of!(FditLoraFoldStats, error_msg), 72);

        // ---- fdit_optical_v4.h ----
        assert_eq!(size_of::<FditVaeDespikeConfig>(), 52);
        assert_eq!(align_of::<FditVaeDespikeConfig>(), 4);
        assert_eq!(offset_of!(FditVaeDespikeConfig, mode), 0);
        assert_eq!(offset_of!(FditVaeDespikeConfig, dgr_thresh), 8);
        assert_eq!(offset_of!(FditVaeDespikeConfig, enable_oklab_impulse), 24);
        assert_eq!(offset_of!(FditVaeDespikeConfig, lin_emerald_thresh), 48);

        assert_eq!(size_of::<FditSeedvr2OptConfig>(), 24);
        assert_eq!(align_of::<FditSeedvr2OptConfig>(), 4);
        assert_eq!(offset_of!(FditSeedvr2OptConfig, input_noise_scale), 0);
        assert_eq!(offset_of!(FditSeedvr2OptConfig, resize_linear_light), 20);

        assert_eq!(size_of::<FditFaceRoi>(), 24);
        assert_eq!(align_of::<FditFaceRoi>(), 4);
        assert_eq!(offset_of!(FditFaceRoi, x0), 0);
        assert_eq!(offset_of!(FditFaceRoi, weight), 16);
        assert_eq!(offset_of!(FditFaceRoi, is_box), 20);

        assert_eq!(size_of::<FditOpticalV4Config>(), 304);
        assert_eq!(align_of::<FditOpticalV4Config>(), 8);
        assert_eq!(offset_of!(FditOpticalV4Config, input_is_srgb), 0);
        assert_eq!(offset_of!(FditOpticalV4Config, enable_despike), 16);
        assert_eq!(offset_of!(FditOpticalV4Config, st_sigma_d), 28);
        assert_eq!(offset_of!(FditOpticalV4Config, enable_chroma_filter), 76);
        assert_eq!(offset_of!(FditOpticalV4Config, enable_wavelet_denoise), 104);
        assert_eq!(offset_of!(FditOpticalV4Config, skin_mode), 152);
        assert_eq!(offset_of!(FditOpticalV4Config, skin_area_cap), 160);
        assert_eq!(offset_of!(FditOpticalV4Config, face_rois), 168);
        assert_eq!(offset_of!(FditOpticalV4Config, num_face_rois), 176);
        assert_eq!(offset_of!(FditOpticalV4Config, mks_ar_strength), 180);
        assert_eq!(offset_of!(FditOpticalV4Config, enable_rl), 188);
        assert_eq!(offset_of!(FditOpticalV4Config, enable_bayer_noise), 220);
        assert_eq!(offset_of!(FditOpticalV4Config, noise_seed), 260);
        assert_eq!(
            offset_of!(FditOpticalV4Config, highlight_shoulder_enable),
            264
        );
        assert_eq!(
            offset_of!(FditOpticalV4Config, highlight_shoulder_knee),
            268
        );
        assert_eq!(offset_of!(FditOpticalV4Config, enable_3dpop), 272);
        assert_eq!(offset_of!(FditOpticalV4Config, pop_strength), 276);
        assert_eq!(offset_of!(FditOpticalV4Config, pop_k_b3), 280);
        assert_eq!(offset_of!(FditOpticalV4Config, pop_k_b4), 284);
        assert_eq!(offset_of!(FditOpticalV4Config, pop_toe_s), 288);
        assert_eq!(offset_of!(FditOpticalV4Config, pop_halo_cap), 292);
        assert_eq!(offset_of!(FditOpticalV4Config, pop_skin_mult), 296);

        assert_eq!(size_of::<FditOpticalRubric>(), 112);
        assert_eq!(align_of::<FditOpticalRubric>(), 8);
        assert_eq!(offset_of!(FditOpticalRubric, firefly_cnt), 0);
        assert_eq!(offset_of!(FditOpticalRubric, moire_ab_std), 8);
        assert_eq!(offset_of!(FditOpticalRubric, clip_hi_frac), 96);
        assert_eq!(offset_of!(FditOpticalRubric, esf_edge_count), 104);

        // ---- fdit_edit_ops.h ----
        assert_eq!(size_of::<FditEditRoi>(), 52);
        assert_eq!(align_of::<FditEditRoi>(), 4);
        assert_eq!(offset_of!(FditEditRoi, has_mask), 0);
        assert_eq!(offset_of!(FditEditRoi, mask_x0), 28);
        assert_eq!(offset_of!(FditEditRoi, scale_x), 44);
        assert_eq!(offset_of!(FditEditRoi, scale_y), 48);

        assert_eq!(size_of::<FditEditComposeConfig>(), 96);
        assert_eq!(align_of::<FditEditComposeConfig>(), 4);
        assert_eq!(offset_of!(FditEditComposeConfig, blend_mode), 0);
        assert_eq!(offset_of!(FditEditComposeConfig, color_decay_px), 16);
        assert_eq!(offset_of!(FditEditComposeConfig, enable_dp_seam), 28);
        assert_eq!(offset_of!(FditEditComposeConfig, hf_feather_px), 40);
        assert_eq!(offset_of!(FditEditComposeConfig, num_levels), 52);
        assert_eq!(offset_of!(FditEditComposeConfig, poisson_gamma_max), 56);
        assert_eq!(offset_of!(FditEditComposeConfig, enable_grain_match), 68);
        assert_eq!(offset_of!(FditEditComposeConfig, grain_seed), 76);
        assert_eq!(offset_of!(FditEditComposeConfig, pad_l), 80);
        assert_eq!(offset_of!(FditEditComposeConfig, pad_b), 92);

        assert_eq!(size_of::<FditEditSeamMetrics>(), 56);
        assert_eq!(align_of::<FditEditSeamMetrics>(), 8);
        assert_eq!(offset_of!(FditEditSeamMetrics, sgr), 0);
        assert_eq!(offset_of!(FditEditSeamMetrics, grain_added_sigma), 40);
        assert_eq!(offset_of!(FditEditSeamMetrics, zero_ulp_diffs), 48);

        // ---- fdit_alpha_decoder.h ----
        assert_eq!(size_of::<FditAlphaDecoderInfo>(), 96);
        assert_eq!(align_of::<FditAlphaDecoderInfo>(), 8);
        assert_eq!(offset_of!(FditAlphaDecoderInfo, stage_channels), 0);
        assert_eq!(offset_of!(FditAlphaDecoderInfo, injection_alpha), 44);
        assert_eq!(offset_of!(FditAlphaDecoderInfo, stage_gates), 48);
        assert_eq!(offset_of!(FditAlphaDecoderInfo, weights_vram_bytes), 72);
        assert_eq!(offset_of!(FditAlphaDecoderInfo, load_ms), 80);
        assert_eq!(offset_of!(FditAlphaDecoderInfo, decode_ms), 88);

        assert_eq!(size_of::<FditAlphaVaeTaps>(), 128);
        assert_eq!(align_of::<FditAlphaVaeTaps>(), 8);
        assert_eq!(offset_of!(FditAlphaVaeTaps, rgb_conv_in), 0);
        assert_eq!(offset_of!(FditAlphaVaeTaps, rgb_mid), 8);
        assert_eq!(offset_of!(FditAlphaVaeTaps, rgb_up0), 24);
        assert_eq!(offset_of!(FditAlphaVaeTaps, rgb_up1), 48);
        assert_eq!(offset_of!(FditAlphaVaeTaps, rgb_up2), 72);
        assert_eq!(offset_of!(FditAlphaVaeTaps, rgb_up3), 96);
        assert_eq!(offset_of!(FditAlphaVaeTaps, taps_are_device), 120);

        assert_eq!(size_of::<FditForegroundMlConfig>(), 32);
        assert_eq!(align_of::<FditForegroundMlConfig>(), 4);
        assert_eq!(offset_of!(FditForegroundMlConfig, input_is_srgb), 0);
        assert_eq!(offset_of!(FditForegroundMlConfig, reg_eps), 4);
        assert_eq!(offset_of!(FditForegroundMlConfig, solid_thresh), 12);
        assert_eq!(offset_of!(FditForegroundMlConfig, n_small_iters), 16);
        assert_eq!(offset_of!(FditForegroundMlConfig, sor_omega), 28);

        // ---- fdit_samplers.h ----
        assert_eq!(size_of::<FditSchedParams>(), 136);
        assert_eq!(align_of::<FditSchedParams>(), 8);
        assert_eq!(offset_of!(FditSchedParams, steps), 0);
        assert_eq!(offset_of!(FditSchedParams, apply_flux_shift), 12);
        assert_eq!(offset_of!(FditSchedParams, denoise), 16);
        assert_eq!(offset_of!(FditSchedParams, tan_pivot), 56);
        assert_eq!(offset_of!(FditSchedParams, tan_two_stage), 64);
        assert_eq!(offset_of!(FditSchedParams, tan_middle), 72);
        assert_eq!(offset_of!(FditSchedParams, lq_threshold), 104);
        assert_eq!(offset_of!(FditSchedParams, lq_linear_steps), 112);
        assert_eq!(offset_of!(FditSchedParams, sigma_min), 120);
        assert_eq!(offset_of!(FditSchedParams, sigma_max), 128);

        assert_eq!(size_of::<FditSamplerConfig>(), 48);
        assert_eq!(align_of::<FditSamplerConfig>(), 8);
        assert_eq!(offset_of!(FditSamplerConfig, sampler_type), 0);
        assert_eq!(offset_of!(FditSamplerConfig, res2m_bootstrap_2s), 4);
        assert_eq!(offset_of!(FditSamplerConfig, res2s_c2), 8);
        assert_eq!(offset_of!(FditSamplerConfig, er_sde_max_stage), 16);
        assert_eq!(offset_of!(FditSamplerConfig, er_sde_s_noise), 24);
        assert_eq!(offset_of!(FditSamplerConfig, er_sde_stop_sigma), 32);
        assert_eq!(offset_of!(FditSamplerConfig, ge_gamma), 40);

        assert_eq!(size_of::<FditSamplerStepPlan>(), 88);
        assert_eq!(align_of::<FditSamplerStepPlan>(), 8);
        assert_eq!(offset_of!(FditSamplerStepPlan, c_x), 0);
        assert_eq!(offset_of!(FditSamplerStepPlan, sigma_next), 56);
        assert_eq!(offset_of!(FditSamplerStepPlan, is_velocity_space), 64);
        assert_eq!(offset_of!(FditSamplerStepPlan, er_sde_stage), 80);

        // Wave FD-W13 — FCEdit config (pure-C11, pointer-free)
        assert_eq!(size_of::<FditFcEditConfig>(), 32);
        assert_eq!(align_of::<FditFcEditConfig>(), 4);
        assert_eq!(offset_of!(FditFcEditConfig, alpha), 0);
        assert_eq!(offset_of!(FditFcEditConfig, beta), 4);
        assert_eq!(offset_of!(FditFcEditConfig, n0), 8);
        assert_eq!(offset_of!(FditFcEditConfig, tau), 12);
        assert_eq!(offset_of!(FditFcEditConfig, nu), 16);
        assert_eq!(offset_of!(FditFcEditConfig, eps), 20);
        assert_eq!(offset_of!(FditFcEditConfig, enable_sgd), 24);
        assert_eq!(offset_of!(FditFcEditConfig, reserved), 28);
    }

    #[test]
    fn probe_missing_dll_falls_back_cleanly_to_offline() {
        let missing = Path::new("/nonexistent/ferrite/path/does_not_exist_ferrite_dit.so");
        let eng = DynamicEngine::probe_explicit(missing);
        let caps = eng.capabilities();
        assert_eq!(caps.engine_mode, EngineMode::Offline);
        assert!(!eng.is_online());
        assert!(caps.library_path.is_none());
        assert!(caps.load_error.is_some());
        assert!(!caps.core_dit);
        assert!(!caps.qwen3_te);
        assert!(!caps.vae_ext);
        assert!(!caps.darkroom_fx);
        assert!(!caps.lora_fold);
        assert!(!caps.optical_v4);
        assert!(!caps.samplers);
        assert!(!caps.edit_ops);
        assert!(!caps.alpha_matting);
        assert!(caps.nvfp4_hw_supported.is_none());
        assert_eq!(caps.resolved_core_kernels, 0);
        assert_eq!(caps.total_core_kernels, 34);
        assert!(matches!(eng.lora_fold(), Err(FfiError::Offline(_))));
        assert!(matches!(eng.optical_v4(), Err(FfiError::Offline(_))));
        assert!(matches!(eng.samplers(), Err(FfiError::Offline(_))));
        assert!(matches!(eng.edit_ops(), Err(FfiError::Offline(_))));
        assert!(matches!(eng.alpha_matting(), Err(FfiError::Offline(_))));
    }

    #[test]
    fn optical_v4_cpu_defaults_match_calibrated_presets() {
        let eng = DynamicEngine::offline("unit test");

        let bal = eng.optical_v4_config(FDIT_OPT_PRESET_V42_BALANCED, 1.0);
        assert_eq!(bal.enable_3dpop, 1);
        assert_eq!(bal.pop_strength, 1.0);
        assert!((bal.pop_k_b3 - 0.2866).abs() < 1e-6);
        assert!((bal.pop_k_b4 - 0.0681).abs() < 1e-6);
        assert!((bal.pop_toe_s - 0.0781).abs() < 1e-6);
        assert!((bal.pop_halo_cap - 0.040).abs() < 1e-6);
        assert!((bal.pop_skin_mult - 0.25).abs() < 1e-6);
        assert!(bal.face_rois.is_null());

        let leica = eng.optical_v4_config(FDIT_OPT_PRESET_V42_LEICA_POP, 1.25);
        assert_eq!(leica.enable_3dpop, 1);
        assert_eq!(leica.pop_strength, 1.25);
        assert!((leica.pop_k_b3 - 0.4719).abs() < 1e-6);
        assert!((leica.pop_k_b4 - 0.1239).abs() < 1e-6);
        assert!((leica.pop_toe_s - 0.0891).abs() < 1e-6);
        assert!((leica.pop_halo_cap - 0.048).abs() < 1e-6);

        // V4.1 Legacy must force exact 0-ULP bypass regardless of slider input.
        let legacy = eng.optical_v4_config(FDIT_OPT_PRESET_V41_LEGACY, 1.5);
        assert_eq!(legacy.enable_3dpop, 0);
        assert_eq!(legacy.pop_strength, 0.0);

        // Zero pop_strength disables 3D-Pop cleanly; non-finite falls back to 1.0.
        let zero = eng.optical_v4_config(FDIT_OPT_PRESET_V42_BALANCED, 0.0);
        assert_eq!(zero.enable_3dpop, 0);
        assert_eq!(zero.pop_strength, 0.0);
        let nan_cfg = eng.optical_v4_config(FDIT_OPT_PRESET_V42_BALANCED, f32::NAN);
        assert_eq!(nan_cfg.enable_3dpop, 1);
        assert_eq!(nan_cfg.pop_strength, 1.0);
        let hi_cfg = eng.optical_v4_config(FDIT_OPT_PRESET_V42_BALANCED, 9.0);
        assert_eq!(hi_cfg.pop_strength, 2.0);

        // Edit compose + MLFE v2 + sampler/sched CPU defaults match C headers.
        let ec = eng.edit_compose_default_config();
        assert_eq!(ec.blend_mode, FDIT_EDIT_BLEND_MULTIBAND);
        assert_eq!(ec.poisson_vcycles, 2);
        assert_eq!(ec.pad_l, -1);

        let mlfe = eng.alpha_foreground_ml_default_config();
        assert_eq!(mlfe.input_is_srgb, 1);
        assert!((mlfe.reg_eps - 1e-5).abs() < 1e-9);
        assert!((mlfe.solid_thresh - 0.999).abs() < 1e-6);
        assert_eq!(mlfe.n_small_iters, 16);

        let sp = eng.sched_default_params();
        assert_eq!(sp.steps, 20);
        assert_eq!(sp.apply_flux_shift, -1);
        let sc = eng.sampler_default_config();
        assert_eq!(sc.sampler_type, FDIT_SAMPLER_EULER);
        assert_eq!(sc.er_sde_max_stage, 3);
    }

    #[test]
    fn darkroom_cpu_fallback_clamps_sliders() {
        let p = FditDarkroomParams::from_studio_cpu(1.8, -0.5, 0.75, 99);
        assert_eq!(p.texture, 1.0);
        assert_eq!(p.atmosphere, 0.0);
        assert_eq!(p.film_grade, 0.75);
        assert_eq!(p.film_stock, FDIT_STOCK_COUNT - 1);
        assert!(p.lut.is_null());

        let nan_p =
            FditDarkroomParams::from_studio_cpu(f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -3);
        assert_eq!(nan_p.texture, 0.35);
        assert_eq!(nan_p.atmosphere, 0.30);
        assert_eq!(nan_p.film_grade, 0.35);
        assert_eq!(nan_p.film_stock, 0);
    }

    /// Wave FD-W17/W18 FFI struct layouts must match the C header static_asserts byte-for-byte.
    #[test]
    #[cfg(target_pointer_width = "64")]
    fn w17_w18_ffi_struct_layouts_match_c_headers() {
        // fdit_vision3_grain.h
        assert_eq!(size_of::<FditVision3GrainConfig>(), 80);
        assert_eq!(align_of::<FditVision3GrainConfig>(), 4);
        // fdit_crystal_grade.h
        assert_eq!(size_of::<FditCrystalGradeConfig>(), 64);
        assert_eq!(align_of::<FditCrystalGradeConfig>(), 4);
        // fdit_vision_metrics.h
        assert_eq!(size_of::<FditVisionMetricsConfig>(), 16);
        assert_eq!(align_of::<FditVisionMetricsConfig>(), 4);
        assert_eq!(size_of::<FditVisionMetricsResult>(), 96);
        assert_eq!(align_of::<FditVisionMetricsResult>(), 4);
        // fdit_mask_bank.h
        assert_eq!(size_of::<FditLumaMaskConfig>(), 24);
        assert_eq!(align_of::<FditLumaMaskConfig>(), 4);
        assert_eq!(size_of::<FditColorQualConfig>(), 40);
        assert_eq!(align_of::<FditColorQualConfig>(), 4);
        assert_eq!(size_of::<FditMaskedGradeConfig>(), 48);
        assert_eq!(align_of::<FditMaskedGradeConfig>(), 4);
        // fdit_spatial_lut.h
        assert_eq!(size_of::<FditSpatialLutConfig>(), 40);
        assert_eq!(align_of::<FditSpatialLutConfig>(), 4);
    }

    /// Wave FD-W16b/W18d/W18f FFI struct layouts must match the C header static_asserts byte-for-byte.
    #[test]
    #[cfg(target_pointer_width = "64")]
    fn w16b_w18d_w18f_ffi_struct_layouts_match_c_headers() {
        // fdit_optical_fingerprint.h
        assert_eq!(size_of::<FditOpticalFingerprintConfig>(), 40);
        assert_eq!(align_of::<FditOpticalFingerprintConfig>(), 4);
        assert_eq!(size_of::<FditOpticalFingerprintResult>(), 40);
        assert_eq!(align_of::<FditOpticalFingerprintResult>(), 4);
        // fdit_mask_feather.h
        assert_eq!(size_of::<FditMaskFeatherConfig>(), 32);
        assert_eq!(align_of::<FditMaskFeatherConfig>(), 4);
        // fdit_editorial_grade.h
        assert_eq!(size_of::<FditEditorialGradeConfig>(), 64);
        assert_eq!(align_of::<FditEditorialGradeConfig>(), 4);
    }

    /// Wave FD-W19..W24 + FD-Q21 FFI struct layouts must match the C header
    /// `_Static_assert` / `sizeof` / `alignof` / `offsetof` contracts byte-for-byte.
    #[test]
    #[cfg(target_pointer_width = "64")]
    fn w19_w24_q21_ffi_struct_layouts_match_c_headers() {
        // fdit_auto_balance.h
        assert_eq!(size_of::<FditAutoBalanceTargets>(), 48);
        assert_eq!(align_of::<FditAutoBalanceTargets>(), 4);
        assert_eq!(size_of::<FditAutoBalanceSolution>(), 48);
        assert_eq!(align_of::<FditAutoBalanceSolution>(), 4);
        assert_eq!(offset_of!(FditAutoBalanceSolution, wb_gain), 0);
        assert_eq!(offset_of!(FditAutoBalanceSolution, valid_pixels), 40);
        // fdit_color_match.h
        assert_eq!(size_of::<FditColorMatchStats>(), 48);
        assert_eq!(align_of::<FditColorMatchStats>(), 4);
        assert_eq!(size_of::<FditColorMatchConfig>(), 40);
        assert_eq!(align_of::<FditColorMatchConfig>(), 4);
        // fdit_color_wheels.h
        assert_eq!(size_of::<FditColorWheelsConfig>(), 96);
        assert_eq!(align_of::<FditColorWheelsConfig>(), 4);
        assert_eq!(offset_of!(FditColorWheelsConfig, slope), 0);
        assert_eq!(offset_of!(FditColorWheelsConfig, reserved), 92);
        // fdit_dehaze_clarity.h
        assert_eq!(size_of::<FditDehazeClarityConfig>(), 48);
        assert_eq!(align_of::<FditDehazeClarityConfig>(), 4);
        // fdit_dodge_burn.h
        assert_eq!(size_of::<FditDodgeBurnConfig>(), 48);
        assert_eq!(align_of::<FditDodgeBurnConfig>(), 4);
        // fdit_dodge_burn_v2.h
        assert_eq!(size_of::<FditZeroHaloDbConfig>(), 64);
        assert_eq!(align_of::<FditZeroHaloDbConfig>(), 4);
        // fdit_freq_sep.h
        assert_eq!(size_of::<FditFreqSepConfig>(), 48);
        assert_eq!(align_of::<FditFreqSepConfig>(), 4);
        // fdit_guided_diff_mask.h
        assert_eq!(size_of::<FditGuidedDiffMaskConfig>(), 32);
        assert_eq!(align_of::<FditGuidedDiffMaskConfig>(), 4);
        // fdit_highlight_recovery.h
        assert_eq!(size_of::<FditHighlightRecoveryConfig>(), 64);
        assert_eq!(align_of::<FditHighlightRecoveryConfig>(), 4);
        // fdit_hsl_selective.h
        assert_eq!(size_of::<FditHslSelectiveConfig>(), 128);
        assert_eq!(align_of::<FditHslSelectiveConfig>(), 4);
        // fdit_layer_stack.h
        assert_eq!(size_of::<FditLayerCompositeConfig>(), 64);
        assert_eq!(align_of::<FditLayerCompositeConfig>(), 4);
        // fdit_lens_optics.h
        assert_eq!(size_of::<FditLensOpticsConfig>(), 64);
        assert_eq!(align_of::<FditLensOpticsConfig>(), 4);
        // fdit_local_tonemap.h
        assert_eq!(size_of::<FditLocalTonemapConfig>(), 48);
        assert_eq!(align_of::<FditLocalTonemapConfig>(), 4);
        // fdit_normal_masks.h
        assert_eq!(size_of::<FditNormalMasksConfig>(), 48);
        assert_eq!(align_of::<FditNormalMasksConfig>(), 4);
        assert_eq!(size_of::<FditKeyLightResult>(), 24);
        assert_eq!(align_of::<FditKeyLightResult>(), 4);
        // fdit_optical_sculpt.h
        assert_eq!(size_of::<FditOpticalSculptConfig>(), 64);
        assert_eq!(align_of::<FditOpticalSculptConfig>(), 4);
        assert_eq!(offset_of!(FditOpticalSculptConfig, vignette_ev), 0);
        assert_eq!(offset_of!(FditOpticalSculptConfig, opacity), 48);
        assert_eq!(offset_of!(FditOpticalSculptConfig, guided_radius), 52);
        assert_eq!(offset_of!(FditOpticalSculptConfig, input_is_linear), 56);
        assert_eq!(offset_of!(FditOpticalSculptConfig, reserved0), 60);
        // fdit_skin_blotch_v8.h (Wave FD-W25e)
        assert_eq!(size_of::<FditSkinBlotchV8Config>(), 64);
        assert_eq!(align_of::<FditSkinBlotchV8Config>(), 4);
        assert_eq!(offset_of!(FditSkinBlotchV8Config, luma_lift_strength), 0);
        assert_eq!(offset_of!(FditSkinBlotchV8Config, opacity), 48);
        assert_eq!(offset_of!(FditSkinBlotchV8Config, is_angel_tan), 52);
        assert_eq!(offset_of!(FditSkinBlotchV8Config, input_is_linear), 56);
        assert_eq!(offset_of!(FditSkinBlotchV8Config, reserved), 60);
        // fdit_roi_chain_lock.h (Wave FD-W25e)
        assert_eq!(size_of::<FditProtectedShape>(), 32);
        assert_eq!(align_of::<FditProtectedShape>(), 4);
        assert_eq!(offset_of!(FditProtectedShape, kind), 0);
        assert_eq!(offset_of!(FditProtectedShape, p0), 4);
        assert_eq!(offset_of!(FditProtectedShape, flags), 28);
        // fdit_lens_match.h (Wave FD-W25g)
        assert_eq!(size_of::<FditLensMatchConfig>(), 96);
        assert_eq!(align_of::<FditLensMatchConfig>(), 4);
        assert_eq!(offset_of!(FditLensMatchConfig, deveil_strength), 0);
        assert_eq!(offset_of!(FditLensMatchConfig, coating_warmth), 32);
        assert_eq!(offset_of!(FditLensMatchConfig, subtractive_chroma), 60);
        assert_eq!(offset_of!(FditLensMatchConfig, mtf_micro_contrast), 72);
        assert_eq!(offset_of!(FditLensMatchConfig, opacity), 88);
        assert_eq!(offset_of!(FditLensMatchConfig, input_is_linear), 92);
        // fdit_output_sharpen.h
        assert_eq!(size_of::<FditOutputSharpenConfig>(), 56);
        assert_eq!(align_of::<FditOutputSharpenConfig>(), 4);
        // fdit_skin_harmonize.h
        assert_eq!(size_of::<FditSkinToneStats>(), 32);
        assert_eq!(align_of::<FditSkinToneStats>(), 4);
        assert_eq!(size_of::<FditSkinHarmonizeConfig>(), 48);
        assert_eq!(align_of::<FditSkinHarmonizeConfig>(), 4);
        // fdit_skin_retouch.h
        assert_eq!(size_of::<FditSkinRetouchConfig>(), 48);
        assert_eq!(align_of::<FditSkinRetouchConfig>(), 4);
        // fdit_tone_curve.h
        assert_eq!(size_of::<FditCurveChannel>(), 136);
        assert_eq!(align_of::<FditCurveChannel>(), 4);
        assert_eq!(size_of::<FditToneCurveConfig>(), 568);
        assert_eq!(align_of::<FditToneCurveConfig>(), 4);
        // fdit_white_balance.h
        assert_eq!(size_of::<FditWhiteBalanceConfig>(), 40);
        assert_eq!(align_of::<FditWhiteBalanceConfig>(), 4);
        // fdit_halo_3d.h (cranial-axis extension)
        assert_eq!(size_of::<FditHaloCranialPose>(), 80);
        assert_eq!(align_of::<FditHaloCranialPose>(), 4);
        // fdit_qwen21_vae.h
        assert_eq!(size_of::<FditQwen21VaeConfig>(), 32);
        assert_eq!(align_of::<FditQwen21VaeConfig>(), 4);
        // fdit_qwen21_dit.h
        assert_eq!(size_of::<FditQwen21DitConfig>(), 32);
        assert_eq!(align_of::<FditQwen21DitConfig>(), 4);
        assert_eq!(offset_of!(FditQwen21DitConfig, reserved), 16);
        assert_eq!(size_of::<FditQwen21RefLatent>(), 24);
        assert_eq!(align_of::<FditQwen21RefLatent>(), 8);
        assert_eq!(offset_of!(FditQwen21StepInput, x_64chw_dev), 0);
        assert_eq!(offset_of!(FditQwen21StepInput, sigma), 16);
        assert_eq!(offset_of!(FditQwen21StepInput, txt_bf16_or_f32_dev), 24);
        assert_eq!(offset_of!(FditQwen21StepInput, refs), 40);
        assert_eq!(size_of::<FditQwen21StepInput>(), 64);
        // fdit_qwen21_fun_ctrl.h
        assert_eq!(size_of::<FditQwen21FunCtrlConfig>(), 32);
        assert_eq!(align_of::<FditQwen21FunCtrlConfig>(), 4);
        // fdit_qwen3vl_te.h
        assert_eq!(
            size_of::<FditQwen3VlTeConfig>(),
            8 * std::mem::size_of::<i32>()
        );
        assert_eq!(align_of::<FditQwen3VlTeConfig>(), 4);
        assert_eq!(
            size_of::<FditQwen3VlEncodeOutput>(),
            19 * std::mem::size_of::<i32>()
        );
        assert_eq!(align_of::<FditQwen3VlEncodeOutput>(), 4);
        assert_eq!(size_of::<FditQwen3VlRefImage>(), 24);
        assert_eq!(align_of::<FditQwen3VlRefImage>(), 8);
        // fdit_qwen21_pipeline.h
        assert_eq!(
            size_of::<FditQwen21PipelinePaths>(),
            5 * std::mem::size_of::<*const c_char>()
        );
        assert_eq!(size_of::<FditQwen21PipelineConfig>(), 64);
        assert_eq!(align_of::<FditQwen21PipelineConfig>(), 8);
        assert_eq!(offset_of!(FditQwen21PipelineConfig, seed), 32);
        assert_eq!(size_of::<FditQwen21PipelineRefImage>(), 24);
        assert_eq!(align_of::<FditQwen21PipelineRefImage>(), 8);
        assert_eq!(size_of::<FditQwen21PipelineControlInput>(), 48);
        assert_eq!(align_of::<FditQwen21PipelineControlInput>(), 8);
        assert_eq!(offset_of!(FditQwen21PipelineControlInput, reserved), 36);
        // FD-Q21-W7 batch item: 8 pointers + 5 int32 scalars folded into pointer padding.
        assert_eq!(size_of::<FditQwen21BatchItem>(), 80);
        assert_eq!(align_of::<FditQwen21BatchItem>(), 8);
        assert_eq!(offset_of!(FditQwen21BatchItem, cfg), 0);
        assert_eq!(offset_of!(FditQwen21BatchItem, cond_token_ids), 8);
        assert_eq!(offset_of!(FditQwen21BatchItem, cond_len), 16);
        assert_eq!(offset_of!(FditQwen21BatchItem, uncond_token_ids_opt), 24);
        assert_eq!(offset_of!(FditQwen21BatchItem, uncond_len), 32);
        assert_eq!(offset_of!(FditQwen21BatchItem, ref_images_opt), 40);
        assert_eq!(offset_of!(FditQwen21BatchItem, num_refs), 48);
        assert_eq!(offset_of!(FditQwen21BatchItem, ctrl_opt), 56);
        assert_eq!(offset_of!(FditQwen21BatchItem, out_img_hwc_ptr), 64);
        assert_eq!(offset_of!(FditQwen21BatchItem, out_is_device), 72);
        assert_eq!(offset_of!(FditQwen21BatchItem, reserved0), 76);
        // fdit_ntss_relight.h (Wave FD-W35)
        assert_eq!(size_of::<FditNtssRelightConfig>(), 48);
        assert_eq!(align_of::<FditNtssRelightConfig>(), 4);
        assert_eq!(offset_of!(FditNtssRelightConfig, pore_radius_px), 0);
        assert_eq!(offset_of!(FditNtssRelightConfig, sss_strength), 28);
        assert_eq!(offset_of!(FditNtssRelightConfig, output_is_linear), 44);
    }
}
