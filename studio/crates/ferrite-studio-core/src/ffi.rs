//! Exact 1:1 C ABI bindings and dynamic `libloading` loader for `ferrite_dit.dll` / `libferrite_dit.so`.
//!
//! Headers mirrored verbatim:
//! - `cuda/include/ferrite_dit_api.h` (57 exports incl. `fdit_qwen3_te_*`)
//! - `cuda/include/fdit_vae_ext.h` (8 exports: encoder, `hann_f16`, `strip_stream`, `hann_rgb8_ext`)
//! - `cuda/include/fdit_darkroom_fx.h` (23 exports: 3-slider Darkroom Post-FX, 6 stocks, `.cube`, OpenEXR v2, rubric)
//! - `cuda/include/fdit_lora_fold.h` (4 exports: `options_default`, `parse_spec`, `dry_run`, `fold_convrot`)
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

// ---- Exact #[repr(C)] structs mirroring all 4 public headers ----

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

/// Complete runtime export names across the 4 headers for diagnostics and probe reporting.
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

/// Dynamically loaded `ferrite_dit` shared library with graceful optional extension probing.
///
/// Field drop order note: all resolved function pointers are raw `Copy` pointers invalidated when
/// `_library` drops; this struct never hands out references outliving `&self`.
pub struct DynamicEngine {
    _library: Option<Library>,
    core_dit: Option<CoreDitSymbols>,
    qwen3_te: Option<Qwen3TeSymbols>,
    vae_ext: Option<VaeExtSymbols>,
    darkroom_fx: Option<DarkroomFxSymbols>,
    lora_fold: Option<LoraFoldSymbols>,
    caps: EngineCapabilities,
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
            core_dit: None,
            qwen3_te: None,
            vae_ext: None,
            darkroom_fx: None,
            lora_fold: None,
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
                    // SAFETY: Signatures match the 4 public headers verified by ABI layout tests.
                    let (core_dit, qwen3_te, vae_ext, darkroom_fx, lora_fold, resolved_kernels) = unsafe {
                        let c = probe_core_dit(&lib);
                        let te = probe_qwen3_te(&lib);
                        let ve = probe_vae_ext(&lib);
                        let fx = probe_darkroom_fx(&lib);
                        let lf = probe_lora_fold(&lib);
                        let rk = CORE_KERNEL_EXPORTS
                            .iter()
                            .filter(|sym| {
                                let mut buf = sym.as_bytes().to_vec();
                                buf.push(0);
                                lib.get::<*const c_void>(&buf).is_ok()
                            })
                            .count();
                        (c, te, ve, fx, lf, rk)
                    };
                    // Avoid invoking CUDA device queries if core_dit failed to resolve.
                    let nvfp4_hw = core_dit.map(|c| {
                        // SAFETY: Pure query returning 0 or 1.
                        unsafe { (c.nvfp4_is_supported)() != 0 }
                    });
                    let any_group = core_dit.is_some()
                        || qwen3_te.is_some()
                        || vae_ext.is_some()
                        || darkroom_fx.is_some()
                        || lora_fold.is_some();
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
                        nvfp4_hw_supported: nvfp4_hw,
                        resolved_core_kernels: resolved_kernels,
                        total_core_kernels: CORE_KERNEL_EXPORTS.len(),
                        platform_library_name: platform_lib_filename().to_string(),
                    };
                    return Self {
                        _library: Some(lib),
                        core_dit,
                        qwen3_te,
                        vae_ext,
                        darkroom_fx,
                        lora_fold,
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
            core_dit: None,
            qwen3_te: None,
            vae_ext: None,
            darkroom_fx: None,
            lora_fold: None,
            caps: EngineCapabilities::offline(searched, Some(msg)),
        }
    }

    pub fn capabilities(&self) -> &EngineCapabilities {
        &self.caps
    }

    pub fn is_online(&self) -> bool {
        self.caps.engine_mode == EngineMode::Cuda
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
        assert!(caps.nvfp4_hw_supported.is_none());
        assert_eq!(caps.resolved_core_kernels, 0);
        assert_eq!(caps.total_core_kernels, 34);
        assert!(matches!(eng.lora_fold(), Err(FfiError::Offline(_))));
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
}
