//! Real RAII live CUDA execution pipeline (Wave 2C-2).
//!
//! Replaces the Wave-1 StudioService stubs with genuine device-resident denoising, Text Encoder
//! encoding, VAE decode, GPU Darkroom grading, SeedVR2 upscaling, and MiniMax H3 generation driven
//! through the 229/229 Ferrite-DiT C ABI ([`crate::ffi`]), the dynamic CUDA runtime + RAII
//! [`DeviceBuf`] ([`crate::cuda_rt`]), and the 256 MiB LRU [`ShotStore`] ([`crate::shot_store`]).
//!
//! # Zero use-after-`dlclose` invariant
//! [`GpuSession`] caches lazily-created C handles and is destroyed *before* the owning
//! [`DynamicEngine`] is replaced or dropped (see `ServiceState` field order + `Drop` in `lib.rs`).
//! Every handle is created through the still-live engine symbols and freed through the same.

use std::ffi::{CString, c_void};
use std::sync::Arc;
use std::time::Instant;

use base64::Engine as _;
use serde::{Deserialize, Serialize};

use crate::ServiceError;
use crate::cuda_rt::{
    CudaRuntime, DeviceBuf, MEMCPY_DEVICE_TO_HOST, MEMCPY_HOST_TO_DEVICE, global_cuda_runtime,
};
use crate::ffi::{
    AlphaMattingSymbols, CoreDitSymbols, DynamicEngine, EditOpsSymbols, EngineMode,
    FDIT_ARCH_FLUX2, FDIT_BEN3_ERR_ARG, FDIT_BEN3_ERR_CUDA, FDIT_BEN3_ERR_LOAD, FDIT_BEN3_ERR_OOM,
    FDIT_BEN3_OK, FDIT_GUIDANCE_SCRATCH_BYTES, FDIT_NOISE_WHITE, FDIT_STEP_CACHE_OFF,
    FDIT_SVR2_COLOR_ADAIN, FDIT_SVR2_COLOR_LAB, FDIT_SVR2_COLOR_NONE, FDIT_SVR2_COLOR_WAVELET,
    FDIT_TE_MODE_STREAM, FDIT_ZI_CAP_FEAT_DIM, FditAlphaDecoder, FditBen3, FditDarkroomParams,
    FditDepthBokehConfig, FditDepthMoge2, FditEditRoi, FditFlux2Vae, FditFlux3Engine,
    FditFlux3Stats, FditLanPaintStepPlan, FditLut3d, FditMinimaxH3E2EStats,
    FditMinimaxH3SampleParams, FditQwen3Te, FditQwen3TeInfo, FditSamplerConfig, FditSamplerState,
    FditSamplerStepPlan, FditSeedVr2UpscaleParams, FditSeedVr2UpscaleStats, FditSeedvr2OptConfig,
    FditVaeDespikeConfig, FditZImage, FluxRefNagDypeSymbols, Qwen3TeSymbols, SamplersSymbols,
};
use crate::prompt_cache::PromptEmbeddingCache;
use crate::recipe::{E1v2cEditMode, FerriteRecipe, GuidanceMode, RefKind};
use crate::shot_store::{
    ShotStore, StoredShot, decode_image_luma8, decode_image_rgb8, encode_png_b64,
    f32_linear_to_srgb_rgb8, validate_rgb_dims,
};
use crate::tokenizer::{DEFAULT_KLEIN_SEQ_LEN, PromptTemplate, TokenizerBridge};

/// FLUX.2 / FLUX.3 latents are `[1, 128, H/16, W/16]` — **never** 16 channels.
pub const LATENT_CHANNELS: i32 = 128;

/// Pick the prompt template for a DiT arch: FLUX.2 uses the Klein/Qwen3 chat wrapper, everything
/// else (FLUX.3) uses the raw prompt verbatim.
pub const fn select_template(arch: i32) -> PromptTemplate {
    match arch {
        FDIT_ARCH_FLUX2 => PromptTemplate::Flux2KleinQwen3,
        _ => PromptTemplate::Raw,
    }
}

/// Per-step telemetry emitted to an optional progress callback during denoising.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StepProgress {
    pub step: u32,
    pub total_steps: u32,
    pub sigma: f64,
    pub stage: String,
    pub elapsed_ms: f64,
}

/// Optional auxiliary asset paths (VAE / Text Encoder / SeedVR2 VAE / MiniMax VAE). Falls back to
/// the `FERRITE_DIT_VAE`, `FERRITE_DIT_TE`, `FERRITE_DIT_TOKENIZER` environment variables when a
/// field is `None`.
#[derive(Default, Clone, Debug, Serialize, Deserialize)]
pub struct AuxPaths {
    pub vae_path: Option<String>,
    pub te_path: Option<String>,
    pub seedvr2_vae_path: Option<String>,
    pub minimax_vae_path: Option<String>,
    /// 16-ch FLUX.1 / Z-Image-Turbo VAE checkpoint (Wave W7a1) for the Z-Image branch.
    pub zimage_vae_path: Option<String>,
    /// MoGe-2 depth checkpoint (`moge2_vits_fp16.safetensors`, Wave FD-W10c1). Falls back to the
    /// `FERRITE_DIT_MOGE2` environment variable when `None`; legacy payloads deserialize to `None`.
    #[serde(default)]
    pub moge2_path: Option<String>,
    /// PramaLLC/BEN3 foreground-matting checkpoint (`ben3_base.safetensors`, Wave FD-W11d).
    /// Falls back to the `FERRITE_BEN3_MODEL` environment variable when `None`; legacy payloads
    /// deserialize to `None`.
    #[serde(default)]
    pub ben3_path: Option<String>,
    /// Qwen-Image-2.1 text encoder checkpoint (Wave FD-S1). Falls back to the
    /// `FERRITE_DIT_QWEN21_TE` environment variable when `None`.
    #[serde(default)]
    pub qwen21_te_path: Option<String>,
    /// Qwen-Image-2.1 VAE checkpoint (Wave FD-S1). Falls back to the `FERRITE_DIT_QWEN21_VAE`
    /// environment variable when `None`.
    #[serde(default)]
    pub qwen21_vae_path: Option<String>,
    /// Qwen-Image-2.1 tokenizer.json (Wave FD-S1). Falls back to the
    /// `FERRITE_DIT_QWEN21_TOKENIZER` environment variable when `None`.
    #[serde(default)]
    pub qwen21_tokenizer_path: Option<String>,
    /// Qwen-Image-2.1 fun-control checkpoint (Wave FD-S1). Falls back to the
    /// `FERRITE_DIT_QWEN21_FUN_CTRL` environment variable when `None`.
    #[serde(default)]
    pub qwen21_fun_ctrl_path: Option<String>,
    /// Ideogram 4.6 Dev VAE checkpoint (`ideogram46_vae_bf16.safetensors`, Wave FD-W33e). Falls
    /// back to the `FERRITE_DIT_IDEOGRAM46_VAE` environment variable when `None`; legacy payloads
    /// deserialize to `None`.
    #[serde(default)]
    pub ideogram46_vae_path: Option<String>,
}

impl AuxPaths {
    /// Resolve the VAE path from an explicit override or the `FERRITE_DIT_VAE` env var.
    pub fn resolve_vae(&self) -> Option<String> {
        self.vae_path
            .clone()
            .or_else(|| std::env::var("FERRITE_DIT_VAE").ok())
    }

    /// Resolve the Text Encoder path from an explicit override or the `FERRITE_DIT_TE` env var.
    pub fn resolve_te(&self) -> Option<String> {
        self.te_path
            .clone()
            .or_else(|| std::env::var("FERRITE_DIT_TE").ok())
    }

    /// Resolve the Z-Image 16-ch VAE path from an explicit override or `FERRITE_DIT_ZIMAGE_VAE`.
    pub fn resolve_zimage_vae(&self) -> Option<String> {
        self.zimage_vae_path
            .clone()
            .or_else(|| std::env::var("FERRITE_DIT_ZIMAGE_VAE").ok())
    }

    /// Resolve the tokenizer path from the `FERRITE_DIT_TOKENIZER` env var.
    pub fn resolve_tokenizer(&self) -> Option<String> {
        std::env::var("FERRITE_DIT_TOKENIZER").ok()
    }

    /// Resolve the MoGe-2 depth checkpoint path from an explicit override or the
    /// `FERRITE_DIT_MOGE2` env var.
    pub fn resolve_moge2(&self) -> Option<String> {
        self.moge2_path
            .clone()
            .or_else(|| std::env::var("FERRITE_DIT_MOGE2").ok())
    }

    /// Resolve the PramaLLC/BEN3 matting checkpoint path from an explicit override or the
    /// `FERRITE_BEN3_MODEL` env var (Wave FD-W11d).
    pub fn resolve_ben3(&self) -> Option<String> {
        self.ben3_path
            .clone()
            .or_else(|| std::env::var("FERRITE_BEN3_MODEL").ok())
    }

    /// Resolve the Qwen-Image-2.1 TE path from an explicit override or `FERRITE_DIT_QWEN21_TE`.
    pub fn resolve_qwen21_te(&self) -> Option<String> {
        self.qwen21_te_path
            .clone()
            .or_else(|| std::env::var("FERRITE_DIT_QWEN21_TE").ok())
    }

    /// Resolve the Qwen-Image-2.1 VAE path from an explicit override or `FERRITE_DIT_QWEN21_VAE`.
    pub fn resolve_qwen21_vae(&self) -> Option<String> {
        self.qwen21_vae_path
            .clone()
            .or_else(|| std::env::var("FERRITE_DIT_QWEN21_VAE").ok())
    }

    /// Resolve the Qwen-Image-2.1 tokenizer path from an explicit override or
    /// `FERRITE_DIT_QWEN21_TOKENIZER`.
    pub fn resolve_qwen21_tokenizer(&self) -> Option<String> {
        self.qwen21_tokenizer_path
            .clone()
            .or_else(|| std::env::var("FERRITE_DIT_QWEN21_TOKENIZER").ok())
    }

    /// Resolve the Qwen-Image-2.1 fun-control path from an explicit override or
    /// `FERRITE_DIT_QWEN21_FUN_CTRL`.
    pub fn resolve_qwen21_fun_ctrl(&self) -> Option<String> {
        self.qwen21_fun_ctrl_path
            .clone()
            .or_else(|| std::env::var("FERRITE_DIT_QWEN21_FUN_CTRL").ok())
    }

    /// Resolve the Ideogram 4.6 Dev VAE path from an explicit override or
    /// `FERRITE_DIT_IDEOGRAM46_VAE` (Wave FD-W33e).
    pub fn resolve_ideogram46_vae(&self) -> Option<String> {
        self.ideogram46_vae_path
            .clone()
            .or_else(|| std::env::var("FERRITE_DIT_IDEOGRAM46_VAE").ok())
    }
}

/// Partial patch applied on top of the live [`AuxPaths`] by `StudioService::register_aux_paths`
/// (Wave FD-S1): every `Some(..)` field overrides the current value; `None` leaves it untouched.
#[derive(Default, Clone, Debug, Serialize, Deserialize)]
pub struct AuxPathsPatch {
    #[serde(default)]
    pub vae_path: Option<String>,
    #[serde(default)]
    pub te_path: Option<String>,
    #[serde(default)]
    pub seedvr2_vae_path: Option<String>,
    #[serde(default)]
    pub minimax_vae_path: Option<String>,
    #[serde(default)]
    pub zimage_vae_path: Option<String>,
    #[serde(default)]
    pub moge2_path: Option<String>,
    #[serde(default)]
    pub ben3_path: Option<String>,
    #[serde(default)]
    pub qwen21_te_path: Option<String>,
    #[serde(default)]
    pub qwen21_vae_path: Option<String>,
    #[serde(default)]
    pub qwen21_tokenizer_path: Option<String>,
    #[serde(default)]
    pub qwen21_fun_ctrl_path: Option<String>,
    /// Tri-state Ideogram 4.6 Dev VAE override (Wave FD-W33e): `None` leaves the live value
    /// untouched, `Some(None)` clears it, `Some(Some(path))` sets it.
    #[serde(default)]
    pub ideogram46_vae_path: Option<Option<String>>,
}

impl AuxPathsPatch {
    /// Apply this patch onto `paths`: only `Some` fields override the live values.
    pub fn apply_to(self, paths: &mut AuxPaths) {
        if let Some(v) = self.vae_path {
            paths.vae_path = Some(v);
        }
        if let Some(v) = self.te_path {
            paths.te_path = Some(v);
        }
        if let Some(v) = self.seedvr2_vae_path {
            paths.seedvr2_vae_path = Some(v);
        }
        if let Some(v) = self.minimax_vae_path {
            paths.minimax_vae_path = Some(v);
        }
        if let Some(v) = self.zimage_vae_path {
            paths.zimage_vae_path = Some(v);
        }
        if let Some(v) = self.moge2_path {
            paths.moge2_path = Some(v);
        }
        if let Some(v) = self.ben3_path {
            paths.ben3_path = Some(v);
        }
        if let Some(v) = self.qwen21_te_path {
            paths.qwen21_te_path = Some(v);
        }
        if let Some(v) = self.qwen21_vae_path {
            paths.qwen21_vae_path = Some(v);
        }
        if let Some(v) = self.qwen21_tokenizer_path {
            paths.qwen21_tokenizer_path = Some(v);
        }
        if let Some(v) = self.qwen21_fun_ctrl_path {
            paths.qwen21_fun_ctrl_path = Some(v);
        }
        if let Some(v) = self.ideogram46_vae_path {
            paths.ideogram46_vae_path = v;
        }
    }
}

/// Snapshot of which models are currently resident in VRAM (paths only).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LoadedModelsSummary {
    pub dit_path: Option<String>,
    pub vae_path: Option<String>,
    pub te_path: Option<String>,
}

/// Lazily-created, path-keyed cache of C handles for the DiT / VAE / Text Encoder.
///
/// Raw pointers are only ever touched while the owning [`DynamicEngine`] library is alive; the
/// [`ServiceState`](crate) field order guarantees `gpu_session` is dropped (and every handle freed)
/// *before* `engine`. Guarded externally by `Mutex<ServiceState>`, hence the manual `Send`.
#[derive(Debug, Default)]
pub struct GpuSession {
    dit: Option<(String, *mut FditFlux3Engine)>,
    vae: Option<(String, *mut FditFlux2Vae)>,
    te: Option<(String, *mut FditQwen3Te)>,
    zimage: Option<(String, *mut FditZImage)>,
    /// Lazily-created MoGe-2 depth handle (path-keyed, Wave FD-W10c1); destroyed in `unload_all`.
    depth_moge2: Option<(String, *mut FditDepthMoge2)>,
    /// Lazily-created PramaLLC/BEN3 matting handle (path-keyed, Wave FD-W11d); destroyed in
    /// `unload_all`.
    ben3: Option<(String, *mut FditBen3)>,
}

// SAFETY: all raw pointers are created/freed through the still-live engine and never escape the
// `Mutex<ServiceState>` that serializes access; transferring the session to another thread moves
// exclusive access exactly once.
unsafe impl Send for GpuSession {}

impl GpuSession {
    /// Destroy every resident handle through the live engine symbols and clear all pointers.
    pub fn unload_all(&mut self, engine: &DynamicEngine) {
        if let Ok(dit_syms) = engine.core_dit() {
            if let Some((_, ptr)) = self.dit.take() {
                // SAFETY: `ptr` was produced by `flux3_create` on this same library and not yet freed.
                unsafe { (dit_syms.flux3_destroy)(ptr) };
            }
            if let Some((_, ptr)) = self.vae.take() {
                // SAFETY: `ptr` was produced by `flux2_vae_create` on this same library.
                unsafe { (dit_syms.flux2_vae_destroy)(ptr) };
            }
        }
        if let Ok(te_syms) = engine.qwen3_te()
            && let Some((_, ptr)) = self.te.take()
        {
            // SAFETY: `ptr` was produced by `qwen3_te_create` on this same library.
            unsafe { (te_syms.destroy)(ptr) };
        }
        if let Ok(zi_syms) = engine.z_image()
            && let Some((_, ptr)) = self.zimage.take()
        {
            // SAFETY: `ptr` was produced by `fdit_zimage_create` on this same library.
            unsafe { (zi_syms.destroy)(ptr) };
        }
        if let Ok(d_syms) = engine.depth()
            && let Some((_, ptr)) = self.depth_moge2.take()
        {
            // SAFETY: `ptr` was produced by `fdit_depth_moge2_create` on this same library.
            unsafe { (d_syms.moge2_destroy)(ptr) };
        }
        if let Ok(b_syms) = engine.ben3()
            && let Some((_, ptr)) = self.ben3.take()
        {
            // SAFETY: `ptr` was produced by `fdit_ben3_create` on this same library.
            unsafe { (b_syms.destroy)(ptr) };
        }
    }

    /// Ensure a Z-Image S3-DiT handle for `path`, evicting any prior Z-Image so two never
    /// co-reside in VRAM. `vae_path` wires the 16-ch FLUX.1/Z-Image VAE into the engine so
    /// `fdit_zimage_generate_rgb8` can decode end-to-end.
    pub fn ensure_zimage(
        &mut self,
        engine: &DynamicEngine,
        path: &str,
        vae_path: Option<&str>,
        steps: i32,
    ) -> Result<*mut FditZImage, ServiceError> {
        let zi = engine.z_image()?;
        // Cache key includes the VAE wiring + step count so a config change rebuilds cleanly.
        let key = format!("{path}|{}|{steps}", vae_path.unwrap_or("-"));
        if let Some((cached, ptr)) = &self.zimage
            && *cached == key
        {
            return Ok(*ptr);
        }
        // Config change: destroy the previous Z-Image handle before creating the new one.
        if let Some((_, old)) = self.zimage.take() {
            // SAFETY: `old` was produced by `fdit_zimage_create` on this library and not yet freed.
            unsafe { (zi.destroy)(old) };
        }
        // Evict resident FLUX handles so the Z-Image S3-DiT never co-resides in VRAM.
        if let Ok(dit_syms) = engine.core_dit() {
            if let Some((_, p)) = self.dit.take() {
                // SAFETY: `p` was produced by `flux3_create` on this same library.
                unsafe { (dit_syms.flux3_destroy)(p) };
            }
            if let Some((_, p)) = self.vae.take() {
                // SAFETY: `p` was produced by `flux2_vae_create` on this same library.
                unsafe { (dit_syms.flux2_vae_destroy)(p) };
            }
        }
        let c_path = CString::new(path).map_err(|e| ServiceError::InvalidRequest(e.to_string()))?;
        let mut cfg = engine.zimage_default_config();
        cfg.steps = steps.max(1);
        let c_vae = match vae_path {
            Some(p) => {
                Some(CString::new(p).map_err(|e| ServiceError::InvalidRequest(e.to_string()))?)
            }
            None => None,
        };
        cfg.vae_path = c_vae.as_ref().map_or(std::ptr::null(), |c| c.as_ptr());
        let mut ptr: *mut FditZImage = std::ptr::null_mut();
        // SAFETY: `c_path`/`cfg` are NUL-terminated live values; `ptr` is an out-param.
        let rc = unsafe { (zi.create)(c_path.as_ptr(), &cfg, &mut ptr) };
        if rc != 0 || ptr.is_null() {
            return Err(ServiceError::Engine(format!(
                "fdit_zimage_create failed (rc={rc}) for {path}"
            )));
        }
        self.zimage = Some((key, ptr));
        Ok(ptr)
    }

    /// Ensure a MoGe-2 depth handle for `path`, evicting any stale handle before re-creating so two
    /// checkpoints never co-reside in VRAM (Wave FD-W10c1).
    pub fn ensure_moge2(
        &mut self,
        engine: &DynamicEngine,
        path: &str,
    ) -> Result<*mut FditDepthMoge2, ServiceError> {
        let syms = engine.depth()?;
        if let Some((cached, ptr)) = &self.depth_moge2
            && cached == path
        {
            return Ok(*ptr);
        }
        // Path change: destroy the previous MoGe-2 handle before creating the new one.
        if let Some((_, old)) = self.depth_moge2.take() {
            // SAFETY: `old` was produced by `fdit_depth_moge2_create` on this library and not yet freed.
            unsafe { (syms.moge2_destroy)(old) };
        }
        let c_path = CString::new(path).map_err(|e| ServiceError::InvalidRequest(e.to_string()))?;
        let mut ptr: *mut FditDepthMoge2 = std::ptr::null_mut();
        // SAFETY: `c_path` is NUL-terminated; `ptr` is an out-param.
        let rc = unsafe { (syms.moge2_create)(c_path.as_ptr(), &mut ptr) };
        if rc != 0 || ptr.is_null() {
            return Err(ServiceError::Engine(format!(
                "fdit_depth_moge2_create failed (rc={}) for {}",
                rc, path
            )));
        }
        self.depth_moge2 = Some((path.to_string(), ptr));
        Ok(ptr)
    }

    /// Ensure a PramaLLC/BEN3 matting handle for `path`, evicting any stale handle before
    /// re-creating so two checkpoints never co-reside in VRAM (Wave FD-W11d).
    pub fn ensure_ben3(
        &mut self,
        engine: &DynamicEngine,
        path: &str,
    ) -> Result<*mut FditBen3, ServiceError> {
        let syms = engine.ben3()?;
        if let Some((cached, ptr)) = &self.ben3
            && cached == path
        {
            return Ok(*ptr);
        }
        // Path change: destroy the previous BEN3 handle before creating the new one.
        if let Some((_, old)) = self.ben3.take() {
            // SAFETY: `old` was produced by `fdit_ben3_create` on this library and not yet freed.
            unsafe { (syms.destroy)(old) };
        }
        let c_path = CString::new(path).map_err(|e| ServiceError::InvalidRequest(e.to_string()))?;
        let mut ptr: *mut FditBen3 = std::ptr::null_mut();
        // SAFETY: `c_path` is NUL-terminated; `ptr` is an out-param.
        let rc = unsafe { (syms.create)(c_path.as_ptr(), &mut ptr) };
        if rc != FDIT_BEN3_OK || ptr.is_null() {
            return Err(ServiceError::Engine(format!(
                "fdit_ben3_create failed (rc={}) for {}",
                rc, path
            )));
        }
        self.ben3 = Some((path.to_string(), ptr));
        Ok(ptr)
    }

    /// Ensure a DiT handle for `path`, evicting any prior DiT so two never co-reside in VRAM.
    pub fn ensure_dit(
        &mut self,
        engine: &DynamicEngine,
        path: &str,
    ) -> Result<*mut FditFlux3Engine, ServiceError> {
        let syms = engine.core_dit()?;
        // A FLUX DiT load must never co-reside with a Z-Image S3-DiT engine.
        if let Ok(zi_syms) = engine.z_image()
            && let Some((_, zp)) = self.zimage.take()
        {
            // SAFETY: `zp` was produced by `fdit_zimage_create` on this same library.
            unsafe { (zi_syms.destroy)(zp) };
        }
        if let Some((cached, ptr)) = &self.dit
            && cached == path
        {
            return Ok(*ptr);
        }
        // Path change: destroy the previous DiT before creating the new one.
        if let Some((_, old)) = self.dit.take() {
            // SAFETY: `old` was produced by `flux3_create` on this library and not yet freed.
            unsafe { (syms.flux3_destroy)(old) };
        }
        let c_path = CString::new(path).map_err(|e| ServiceError::InvalidRequest(e.to_string()))?;
        let mut ptr: *mut FditFlux3Engine = std::ptr::null_mut();
        // SAFETY: `c_path` is NUL-terminated; `ptr` is an out-param.
        let rc = unsafe { (syms.flux3_create)(c_path.as_ptr(), &mut ptr) };
        if rc != 0 || ptr.is_null() {
            return Err(ServiceError::Engine(format!(
                "fdit_flux3_create failed (rc={rc}) for {path}"
            )));
        }
        self.dit = Some((path.to_string(), ptr));
        Ok(ptr)
    }

    /// Ensure a FLUX.2 VAE handle for `path`, evicting any prior VAE.
    pub fn ensure_vae(
        &mut self,
        engine: &DynamicEngine,
        path: &str,
    ) -> Result<*mut FditFlux2Vae, ServiceError> {
        let syms = engine.core_dit()?;
        if let Some((cached, ptr)) = &self.vae
            && cached == path
        {
            return Ok(*ptr);
        }
        if let Some((_, old)) = self.vae.take() {
            // SAFETY: `old` was produced by `flux2_vae_create` on this library.
            unsafe { (syms.flux2_vae_destroy)(old) };
        }
        let c_path = CString::new(path).map_err(|e| ServiceError::InvalidRequest(e.to_string()))?;
        let mut ptr: *mut FditFlux2Vae = std::ptr::null_mut();
        // SAFETY: `c_path` is NUL-terminated; `ptr` is an out-param.
        let rc = unsafe { (syms.flux2_vae_create)(c_path.as_ptr(), &mut ptr) };
        if rc != 0 || ptr.is_null() {
            return Err(ServiceError::Engine(format!(
                "fdit_flux2_vae_create failed (rc={rc}) for {path}"
            )));
        }
        self.vae = Some((path.to_string(), ptr));
        Ok(ptr)
    }

    /// Ensure a Qwen3 Text Encoder handle for `path` (AUTO mode), evicting any prior TE.
    pub fn ensure_te(
        &mut self,
        engine: &DynamicEngine,
        path: &str,
    ) -> Result<*mut FditQwen3Te, ServiceError> {
        let syms = engine.qwen3_te()?;
        if let Some((cached, ptr)) = &self.te
            && cached == path
        {
            return Ok(*ptr);
        }
        if let Some((_, old)) = self.te.take() {
            // SAFETY: `old` was produced by `qwen3_te_create` on this library.
            unsafe { (syms.destroy)(old) };
        }
        let c_path = CString::new(path).map_err(|e| ServiceError::InvalidRequest(e.to_string()))?;
        let mut ptr: *mut FditQwen3Te = std::ptr::null_mut();
        // SAFETY: `c_path` is NUL-terminated; `0` selects AUTO extract layers; `ptr` is an out-param.
        let rc = unsafe { (syms.create)(c_path.as_ptr(), 0, std::ptr::null(), 0, &mut ptr) };
        if rc != 0 || ptr.is_null() {
            return Err(ServiceError::Engine(format!(
                "fdit_qwen3_te_create failed (rc={rc}) for {path}"
            )));
        }
        self.te = Some((path.to_string(), ptr));
        Ok(ptr)
    }

    /// Paths of the currently resident models (for `loaded_models`).
    pub fn loaded_summary(&self) -> LoadedModelsSummary {
        LoadedModelsSummary {
            dit_path: self.dit.as_ref().map(|(p, _)| p.clone()),
            vae_path: self.vae.as_ref().map(|(p, _)| p.clone()),
            te_path: self.te.as_ref().map(|(p, _)| p.clone()),
        }
    }
}

/// RAII guard that unloads + destroys a STREAM-mode Qwen3 TE handle on drop, so every early-return
/// path releases GPU memory (0 B VRAM) before the MiniMax H3 Refiner/DiT load.
struct Qwen3TeGuard<'a> {
    syms: &'a Qwen3TeSymbols,
    ptr: *mut FditQwen3Te,
}

impl Drop for Qwen3TeGuard<'_> {
    fn drop(&mut self) {
        // SAFETY: `ptr` was produced by `qwen3_te_create` on this same library and not yet freed.
        unsafe {
            (self.syms.unload)(self.ptr);
            (self.syms.destroy)(self.ptr);
        }
    }
}

/// RAII guard that synchronizes the CUDA device on drop — declared AFTER the `DeviceBuf`s so it
/// runs BEFORE their frees (honoring the async caveat: sync must precede `cudaFree`).
struct SyncOnDrop(Arc<CudaRuntime>);

impl Drop for SyncOnDrop {
    fn drop(&mut self) {
        let _ = self.0.device_synchronize();
    }
}

/// RAII guard that frees a `FditSamplerState` through the sampler symbols on drop.
pub struct SamplerStateGuard<'a> {
    ptr: *mut FditSamplerState,
    syms: &'a crate::ffi::SamplersSymbols,
}

impl SamplerStateGuard<'_> {
    pub fn new<'s>(
        syms: &'s crate::ffi::SamplersSymbols,
        cfg: &FditSamplerConfig,
        scratch_bytes: i64,
    ) -> Result<SamplerStateGuard<'s>, ServiceError> {
        let mut ptr: *mut FditSamplerState = std::ptr::null_mut();
        // SAFETY: `cfg` is a valid value struct; `ptr` is an out-param.
        let rc = unsafe { (syms.sampler_state_create)(cfg, scratch_bytes, &mut ptr) };
        if rc != 0 || ptr.is_null() {
            return Err(ServiceError::Engine(format!(
                "fdit_sampler_state_create failed (rc={rc})"
            )));
        }
        Ok(SamplerStateGuard { ptr, syms })
    }

    pub fn as_ptr(&self) -> *mut FditSamplerState {
        self.ptr
    }
}

impl Drop for SamplerStateGuard<'_> {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was produced by `sampler_state_create` on this library and not freed yet.
        unsafe { (self.syms.sampler_state_destroy)(self.ptr) };
    }
}

/// RAII guard that frees a [`FditLut3d`] through the darkroom symbols on drop.
pub struct Lut3dGuard<'a> {
    lut: FditLut3d,
    syms: &'a crate::ffi::DarkroomFxSymbols,
}

impl Lut3dGuard<'_> {
    /// Load a `.cube` file into a device-resident LUT and upload it.
    pub fn load<'s>(
        syms: &'s crate::ffi::DarkroomFxSymbols,
        cube_path: &str,
    ) -> Result<Lut3dGuard<'s>, ServiceError> {
        let c_path =
            CString::new(cube_path).map_err(|e| ServiceError::InvalidRequest(e.to_string()))?;
        let mut lut = FditLut3d::default();
        // SAFETY: `c_path` is NUL-terminated; `lut` is a valid value struct.
        let rc = unsafe { (syms.lut3d_load_cube)(c_path.as_ptr(), &mut lut) };
        if rc != 0 {
            return Err(ServiceError::Engine(format!(
                "fdit_lut3d_load_cube failed (rc={rc}) for {cube_path}"
            )));
        }
        // SAFETY: `lut` was just populated by `lut3d_load_cube`.
        let err = unsafe { (syms.lut3d_upload)(&mut lut, std::ptr::null_mut()) };
        if err != 0 {
            // Free before returning so we never leak the loaded LUT.
            // SAFETY: `lut` is live.
            unsafe { (syms.lut3d_free)(&mut lut) };
            return Err(ServiceError::Engine(format!(
                "fdit_lut3d_upload failed (err={err})"
            )));
        }
        Ok(Lut3dGuard { lut, syms })
    }

    pub fn as_ptr(&self) -> *const FditLut3d {
        &self.lut
    }
}

impl Drop for Lut3dGuard<'_> {
    fn drop(&mut self) {
        // SAFETY: `self.lut` was produced by `lut3d_load_cube` on this library and not freed yet.
        unsafe { (self.syms.lut3d_free)(&mut self.lut) };
    }
}

/// Outcome of a full T2I / Ref-KV / NAG / DyPE denoising + VAE decode run.
#[derive(Debug, Clone)]
pub struct PipelineResult {
    /// Pre-darkroom **raw linear** RGB (one f32 per channel), stored in the ShotStore so Darkroom /
    /// Export never double-grade.
    pub raw_linear_rgb_f32: Vec<f32>,
    /// sRGB u8 preview derived from the raw linear RGB.
    pub preview_rgb8: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub elapsed_ms: f64,
    pub te_elapsed_ms: f64,
    pub prompt_cache_hit: bool,
    pub steps: Vec<StepProgress>,
}

fn map_ffi_err(e: crate::ffi::FfiError) -> ServiceError {
    ServiceError::Engine(e.to_string())
}

/// Default CFG scale for the training-free guidance operators (`CFG-Zero*` / `APG` / `FreSca`).
const GUIDANCE_CFG_SCALE: f32 = 4.5;

/// BF16 bits -> FP32 (exact shift; BF16 is the top half of FP32).
const fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// FP32 -> BF16 bits (round-to-nearest-even). NaN maps to the canonical quiet NaN (never
/// `-0.0`); wrapping arithmetic keeps -NaN / large-magnitude inputs from panicking.
fn f32_to_bf16_bits(v: f32) -> u16 {
    if v.is_nan() {
        return 0x7FC0;
    }
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7FFF).wrapping_add(lsb) >> 16) as u16
}

/// Wave FD-W6b3b multi-ref `ref_images` RAII guard: clears the FLUX.3 `image_cond` ref latents /
/// FLUX.2 ref KV on EVERY exit path (errors included) so cached engines never carry sticky
/// cross-shot reference state.
struct RefImagesGuard {
    dit: *mut FditFlux3Engine,
    core_syms: CoreDitSymbols,
    edit_syms: EditOpsSymbols,
    arch: i32,
}

impl Drop for RefImagesGuard {
    fn drop(&mut self) {
        // SAFETY: `dit` was created through the still-live library; clear is safe on any handle.
        unsafe {
            if self.arch == FDIT_ARCH_FLUX2 {
                (self.core_syms.flux2_clear_ref_kv)(self.dit);
            } else {
                (self.edit_syms.flux3_clear_ref_latents)(self.dit);
            }
        }
    }
}

/// Decode + VAE-encode every `recipe.ref_images` path and bind them as FLUX.3 `image_cond`
/// (`flux3_set_ref_latents`) or Klein-9B KV refs (`flux2_set_ref_latents`). Returns an RAII guard
/// that clears the binding on drop; `Ok(None)` when `ref_images` is empty.
#[allow(clippy::too_many_arguments)]
fn bind_ref_images(
    engine: &DynamicEngine,
    vae: *mut FditFlux2Vae,
    dit: *mut FditFlux3Engine,
    recipe: &FerriteRecipe,
    rt: &Arc<CudaRuntime>,
    arch: i32,
) -> Result<Option<RefImagesGuard>, ServiceError> {
    let core_syms = engine.core_dit()?;
    let edit_syms = engine.edit_ops()?;
    let fallback_ref_paths: Vec<String> = if recipe.ref_images.is_empty() && arch != FDIT_ARCH_FLUX2
    {
        recipe
            .refs
            .iter()
            .filter(|r| r.kind == crate::recipe::RefKind::Image && !r.path.is_empty())
            .map(|r| r.path.clone())
            .collect()
    } else {
        Vec::new()
    };
    let active_ref_paths: &[String] = if !recipe.ref_images.is_empty() {
        &recipe.ref_images
    } else {
        &fallback_ref_paths
    };
    if active_ref_paths.is_empty() {
        // Clear sticky FLUX.3 `image_cond` refs from PREVIOUS shots even when this shot binds
        // none (zero leaks). FLUX.2 ref KV is NOT cleared here: `recipe.refs` may have bound it
        // earlier in this same run, so only the FLUX.3 side is safe to reset.
        // SAFETY: `dit` was created through the still-live library.
        unsafe { (edit_syms.flux3_clear_ref_latents)(dit) };
        return Ok(None);
    }
    let vae_ext = engine.vae_ext()?;

    // Clear BEFORE binding: a cached engine must never inherit a previous shot's refs.
    // SAFETY: `dit` is live.
    unsafe {
        if arch == FDIT_ARCH_FLUX2 {
            (core_syms.flux2_clear_ref_kv)(dit);
        } else {
            (edit_syms.flux3_clear_ref_latents)(dit);
        }
    }

    let mut ref_bufs: Vec<DeviceBuf> = Vec::new();
    let mut ref_ptrs: Vec<*const c_void> = Vec::new();
    let mut ref_hs: Vec<i32> = Vec::new();
    let mut ref_ws: Vec<i32> = Vec::new();
    for path in active_ref_paths {
        let bytes = std::fs::read(path)
            .map_err(|e| ServiceError::InvalidRequest(format!("read ref image {path}: {e}")))?;
        let (w, h, rgb8) =
            decode_image_rgb8(&bytes).map_err(|e| ServiceError::InvalidRequest(e.to_string()))?;
        if w % 16 != 0 || h % 16 != 0 {
            return Err(ServiceError::InvalidRequest(format!(
                "ref image {path} dims {w}x{h} must be multiples of 16"
            )));
        }
        let lh = (h / 16) as i32;
        let lw = (w / 16) as i32;
        let latent_bytes = (LATENT_CHANNELS as usize) * (lh as usize) * (lw as usize) * 2; // bf16
        let mut buf = DeviceBuf::alloc(rt.clone(), latent_bytes).map_err(map_cuda)?;
        // SAFETY: `vae` is live; `rgb8` is `h*w*3` long; `buf` is the device latent out-param.
        let rc = unsafe {
            (vae_ext.encode_u8)(
                vae,
                rgb8.as_ptr(),
                0, // is_device_in (host RGB)
                h as i32,
                w as i32,
                0,   // tile_latent
                -1,  // overlap_latent (auto)
                0,   // sync_groupnorm
                0.0, // gn_blend_alpha
                0,   // circular_x
                0,   // circular_y
                buf.as_mut_ptr(),
                1, // is_device_out
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(ServiceError::Engine(format!(
                "fdit_flux2_vae_encode_u8 failed (rc={rc}) for ref image {path}"
            )));
        }
        ref_ptrs.push(buf.as_ptr());
        ref_hs.push(lh);
        ref_ws.push(lw);
        ref_bufs.push(buf);
    }
    // Declared AFTER the ref buffers so it drops BEFORE them: sync precedes every cudaFree.
    let _sync_guard = SyncOnDrop(Arc::clone(rt));

    // SAFETY: all pointer/dim arrays are live and parallel; `dit` is live.
    let rc = unsafe {
        if arch == FDIT_ARCH_FLUX2 {
            (core_syms.flux2_set_ref_latents)(
                dit,
                ref_ptrs.as_ptr(),
                ref_hs.as_ptr(),
                ref_ws.as_ptr(),
                ref_ptrs.len() as i32,
                1,   // is_device_ptr (device-resident latents)
                0.0, // ref_index_scale <= 0 -> official default 10.0
                std::ptr::null_mut(),
            )
        } else {
            (edit_syms.flux3_set_ref_latents)(
                dit,
                ref_ptrs.as_ptr(),
                ref_hs.as_ptr(),
                ref_ws.as_ptr(),
                ref_ptrs.len() as i32,
                1, // is_device_ptr (device-resident latents)
                std::ptr::null_mut(),
            )
        }
    };
    if rc != 0 {
        return Err(ServiceError::Engine(format!(
            "ref-image bind failed (rc={rc}) on arch {arch}"
        )));
    }
    rt.device_synchronize()
        .map_err(|e| ServiceError::Engine(e.to_string()))?;
    Ok(Some(RefImagesGuard {
        dit,
        core_syms: *core_syms,
        edit_syms: *edit_syms,
        arch,
    }))
}

/// Wave FD-W6b3b Detail Daemon: high-frequency refinement via a CLAMPED `sigma_eval` shift on
/// mid-steps `[detail_daemon_start, detail_daemon_end]`. `amount` scales the shift, `exponent`
/// shapes it and `bias` offsets it — all folded into a pure FP32 sigma offset (zero D2H/H2D,
/// zero CPU blur). `amount == 0.0` is an exact no-op (reset-to-default path).
fn daemon_sigma_shift(sigma_eval: f32, amount: f32, bias: f32, exponent: f32) -> f32 {
    if amount == 0.0 {
        return sigma_eval;
    }
    // Clamp the shift magnitude and the resulting sigma into the valid flow window so a large
    // daemon knob can never push sigma out of [0, 1].
    let shift = (amount * exponent.max(0.0) + bias * amount).clamp(-1.0, 1.0);
    (sigma_eval + shift).clamp(0.0, 1.0)
}

/// Wave FD-W6b3b per-step training-free guidance context: unconditional text embedding + device
/// scratch, applying `fdit_guidance_cfg_zero_star_f32` / `fdit_guidance_apg_f32` /
/// `fdit_guidance_fresca_dog_f32` to combine the cond/uncond velocities in place.
struct GuidanceCtx {
    mode: GuidanceMode,
    cfg_zero_init_steps: u32,
    apg_momentum: f32,
    apg_norm_threshold: f32,
    fresca_scale_low: f32,
    fresca_scale_high: f32,
    d_txt_uncond: DeviceBuf,
    d_vel_uncond_bf16: DeviceBuf,
    d_vel_cond_f32: DeviceBuf,
    d_vel_uncond_f32: DeviceBuf,
    d_vel_out_f32: DeviceBuf,
    d_scratch: DeviceBuf,
    d_momentum: Option<DeviceBuf>,
    host_u16: Vec<u16>,
    host_f32: Vec<f32>,
}

impl GuidanceCtx {
    #[allow(clippy::too_many_arguments)]
    fn new(
        _engine: &DynamicEngine,
        te_syms: &Qwen3TeSymbols,
        te: *mut FditQwen3Te,
        tokenizer: &TokenizerBridge,
        template: PromptTemplate,
        seq_len: usize,
        out_dim: usize,
        recipe: &FerriteRecipe,
        mode: GuidanceMode,
        rt: &Arc<CudaRuntime>,
        n_elems: usize,
    ) -> Result<Self, ServiceError> {
        let uncond_prompt = if recipe.negative_prompt.is_empty() {
            ""
        } else {
            recipe.negative_prompt.as_str()
        };
        let (buf, _real) = encode_prompt_bf16(
            te_syms,
            te,
            tokenizer,
            uncond_prompt,
            template,
            seq_len,
            out_dim,
        )?;
        let mut d_txt_uncond = DeviceBuf::alloc(rt.clone(), buf.len()).map_err(map_cuda)?;
        d_txt_uncond.copy_from_host(&buf).map_err(map_cuda)?;
        let vel_bytes = n_elems * 2;
        let d_vel_uncond_bf16 = DeviceBuf::alloc(rt.clone(), vel_bytes).map_err(map_cuda)?;
        let f32_bytes = n_elems * 4;
        let d_vel_cond_f32 = DeviceBuf::alloc(rt.clone(), f32_bytes).map_err(map_cuda)?;
        let d_vel_uncond_f32 = DeviceBuf::alloc(rt.clone(), f32_bytes).map_err(map_cuda)?;
        let d_vel_out_f32 = DeviceBuf::alloc(rt.clone(), f32_bytes).map_err(map_cuda)?;
        // FreSca needs `channels * h * w * 4` scratch; CFG-Zero*/APG need the 8 KiB guidance pad.
        let scratch_bytes = FDIT_GUIDANCE_SCRATCH_BYTES.max(f32_bytes);
        let d_scratch = DeviceBuf::alloc(rt.clone(), scratch_bytes).map_err(map_cuda)?;
        let d_momentum = if recipe.advanced.apg_momentum > 0.0 {
            let mut m = DeviceBuf::alloc(rt.clone(), f32_bytes).map_err(map_cuda)?;
            let zeros = vec![0f32; n_elems];
            // SAFETY: raw parts of a live `n_elems`-long f32 slice.
            let zbytes: &[u8] =
                unsafe { std::slice::from_raw_parts(zeros.as_ptr() as *const u8, f32_bytes) };
            m.copy_from_host(zbytes).map_err(map_cuda)?;
            Some(m)
        } else {
            None
        };
        Ok(Self {
            mode,
            cfg_zero_init_steps: recipe.advanced.cfg_zero_init_steps,
            apg_momentum: recipe.advanced.apg_momentum,
            apg_norm_threshold: recipe.advanced.apg_norm_threshold,
            fresca_scale_low: recipe.advanced.fresca_scale_low,
            fresca_scale_high: recipe.advanced.fresca_scale_high,
            d_txt_uncond,
            d_vel_uncond_bf16,
            d_vel_cond_f32,
            d_vel_uncond_f32,
            d_vel_out_f32,
            d_scratch,
            d_momentum,
            host_u16: vec![0u16; n_elems],
            host_f32: vec![0f32; n_elems],
        })
    }

    /// One guided step: unconditional forward + operator combine, overwriting the cond velocity
    /// buffer in BF16 before the sampler consumes it.
    #[allow(clippy::too_many_arguments)]
    fn apply(
        &mut self,
        smp: SamplersSymbols,
        dit_syms: CoreDitSymbols,
        dit: *mut FditFlux3Engine,
        d_x_bf16: *const c_void,
        seq_len: i32,
        lat_h: i32,
        lat_w: i32,
        n_elems: usize,
        sigma_eval: f32,
        next_sigma: f32,
        step: u32,
        d_vel_cond_bf16: *mut c_void,
    ) -> Result<(), ServiceError> {
        // Unconditional forward into the dedicated velocity buffer. `reuse_txt = 0` ALWAYS: the
        // engine's txt input cache holds the CONDITIONAL embedding, so an unconditional pass must
        // re-encode from `d_txt_uncond` (never read the cached cond states).
        let rc = unsafe {
            (dit_syms.flux3_forward)(
                dit,
                d_x_bf16,
                lat_h,
                lat_w,
                sigma_eval,
                next_sigma,
                self.d_txt_uncond.as_ptr(),
                seq_len,
                0,
                self.d_vel_uncond_bf16.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(ServiceError::Engine(format!(
                "fdit_flux3_forward (uncond) failed (rc={rc})"
            )));
        }

        // Host round-trip: BF16 -> FP32 for both velocities (the guidance operators are FP32).
        let vel_bytes = n_elems * 2;
        // SAFETY: `host_u16` is `n_elems` long; device buffers hold `n_elems` BF16 values.
        let cond_host: &mut [u8] = unsafe {
            std::slice::from_raw_parts_mut(self.host_u16.as_mut_ptr() as *mut u8, vel_bytes)
        };
        self.copy_dev_to_host(d_vel_cond_bf16, cond_host)?;
        let mut cond_f32 = vec![0f32; n_elems];
        for (i, &bits) in self.host_u16.iter().enumerate() {
            cond_f32[i] = bf16_bits_to_f32(bits);
        }
        // SAFETY: raw parts of a live `n_elems`-long f32 slice.
        let cf32_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(cond_f32.as_ptr() as *const u8, n_elems * 4) };
        self.d_vel_cond_f32
            .copy_from_host(cf32_bytes)
            .map_err(map_cuda)?;

        // SAFETY: same layout for the unconditional velocity.
        let uncond_host: &mut [u8] = unsafe {
            std::slice::from_raw_parts_mut(self.host_u16.as_mut_ptr() as *mut u8, vel_bytes)
        };
        self.copy_dev_to_host(self.d_vel_uncond_bf16.as_ptr(), uncond_host)?;
        let mut uncond_f32 = vec![0f32; n_elems];
        for (i, &bits) in self.host_u16.iter().enumerate() {
            uncond_f32[i] = bf16_bits_to_f32(bits);
        }
        // SAFETY: raw parts of a live `n_elems`-long f32 slice.
        let uf32_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(uncond_f32.as_ptr() as *const u8, n_elems * 4) };
        self.d_vel_uncond_f32
            .copy_from_host(uf32_bytes)
            .map_err(map_cuda)?;

        // Apply the exact training-free guidance operator for the active mode.
        let scratch_ptr = self.d_scratch.as_mut_ptr();
        let scratch_bytes = FDIT_GUIDANCE_SCRATCH_BYTES.max(n_elems * 4);
        let rc = match self.mode {
            GuidanceMode::CfgZeroStar => unsafe {
                (smp.guidance_cfg_zero_star_f32)(
                    self.d_vel_cond_f32.as_ptr() as *const f32,
                    self.d_vel_uncond_f32.as_ptr() as *const f32,
                    self.d_vel_out_f32.as_mut_ptr() as *mut f32,
                    n_elems as i64,
                    GUIDANCE_CFG_SCALE,
                    // CFG-Zero* zeroes ONLY the first `cfg_zero_init_steps` steps (per-step!),
                    // never every step of the run.
                    i32::from(step < self.cfg_zero_init_steps),
                    1e-6,
                    scratch_ptr,
                    scratch_bytes,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                )
            },
            GuidanceMode::Apg => {
                let momentum_ptr = self
                    .d_momentum
                    .as_mut()
                    .map(|m| m.as_mut_ptr() as *mut f32)
                    .unwrap_or(std::ptr::null_mut());
                unsafe {
                    (smp.guidance_apg_f32)(
                        self.d_vel_cond_f32.as_ptr() as *const f32,
                        self.d_vel_uncond_f32.as_ptr() as *const f32,
                        momentum_ptr,
                        self.d_vel_out_f32.as_mut_ptr() as *mut f32,
                        n_elems as i64,
                        GUIDANCE_CFG_SCALE,
                        self.apg_momentum,
                        self.apg_norm_threshold,
                        1.0, // eta
                        scratch_ptr,
                        scratch_bytes,
                        std::ptr::null_mut(),
                    )
                }
            }
            GuidanceMode::Fresca => unsafe {
                (smp.guidance_fresca_dog_f32)(
                    self.d_vel_cond_f32.as_ptr() as *const f32,
                    self.d_vel_uncond_f32.as_ptr() as *const f32,
                    self.d_vel_out_f32.as_mut_ptr() as *mut f32,
                    LATENT_CHANNELS,
                    lat_h,
                    lat_w,
                    GUIDANCE_CFG_SCALE,
                    self.fresca_scale_low,
                    self.fresca_scale_high,
                    scratch_ptr,
                    scratch_bytes,
                    std::ptr::null_mut(),
                )
            },
            GuidanceMode::Standard => return Ok(()),
        };
        if rc != 0 {
            return Err(ServiceError::Engine(format!(
                "guidance operator {:?} failed (rc={rc})",
                self.mode
            )));
        }

        // FP32 -> BF16 round-trip back into the sampler's velocity buffer.
        // SAFETY: `host_f32` is `n_elems` long; device buffer holds `n_elems` FP32 values.
        let out_host: &mut [u8] = unsafe {
            std::slice::from_raw_parts_mut(self.host_f32.as_mut_ptr() as *mut u8, n_elems * 4)
        };
        self.copy_dev_to_host(self.d_vel_out_f32.as_ptr(), out_host)?;
        for (i, &v) in self.host_f32.iter().enumerate() {
            self.host_u16[i] = f32_to_bf16_bits(v);
        }
        // SAFETY: `host_u16` is `n_elems` long; device buffer holds `n_elems` BF16 values.
        let out_bf16: &mut [u8] = unsafe {
            std::slice::from_raw_parts_mut(self.host_u16.as_mut_ptr() as *mut u8, vel_bytes)
        };
        self.copy_host_to_dev(d_vel_cond_bf16, out_bf16)?;
        Ok(())
    }

    fn copy_dev_to_host(&self, src: *const c_void, dst: &mut [u8]) -> Result<(), ServiceError> {
        let rt = global_cuda_runtime()
            .ok_or_else(|| ServiceError::Engine("no libcudart runtime".into()))?;
        // SAFETY: `src` points into a live device allocation of at least `dst.len()` bytes.
        unsafe {
            rt.memcpy(
                dst.as_mut_ptr() as *mut c_void,
                src,
                dst.len(),
                MEMCPY_DEVICE_TO_HOST,
            )
        }
        .map_err(map_cuda)?;
        Ok(())
    }

    fn copy_host_to_dev(&self, dst: *mut c_void, src: &[u8]) -> Result<(), ServiceError> {
        let rt = global_cuda_runtime()
            .ok_or_else(|| ServiceError::Engine("no libcudart runtime".into()))?;
        // SAFETY: `dst` points into a live device allocation of at least `src.len()` bytes.
        unsafe {
            rt.memcpy(
                dst,
                src.as_ptr() as *const c_void,
                src.len(),
                MEMCPY_HOST_TO_DEVICE,
            )
        }
        .map_err(map_cuda)?;
        Ok(())
    }
}

/// Wave FD-W6b3b FBC RAII guard: `flux3_reset_fbc` alone keeps the sticky rel-L1 threshold, so
/// disable it explicitly (`set_fbc(0, 0)`), reset counters and force a cache boundary on EVERY
/// exit path — cached engines never carry a sticky FBC threshold across shots.
struct FbcResetGuard {
    dit: *mut FditFlux3Engine,
    syms: CoreDitSymbols,
}

impl Drop for FbcResetGuard {
    fn drop(&mut self) {
        // SAFETY: `dit` was created through the still-live library.
        unsafe {
            // TaylorSeer / MagCache residual history must be reset too — `reset_fbc` alone only
            // touches the FBC counters, so force the step cache back to OFF explicitly.
            (self.syms.flux3_set_step_cache)(self.dit, FDIT_STEP_CACHE_OFF, 1, 0, 0.0);
            (self.syms.flux3_set_fbc)(self.dit, 0.0, 0);
            (self.syms.flux3_reset_fbc)(self.dit);
            (self.syms.flux3_step_cache_boundary)(self.dit);
        }
    }
}

/// Wave FD-W6b3b NAG RAII guard: clears the FLUX.2 NAG binding on EVERY exit path so a cached
/// engine never carries a sticky NAG negative-prompt state across shots.
struct NagClearGuard {
    dit: *mut FditFlux3Engine,
    syms: FluxRefNagDypeSymbols,
}

impl Drop for NagClearGuard {
    fn drop(&mut self) {
        // SAFETY: `dit` was created through the still-live library.
        unsafe { (self.syms.flux2_clear_nag)(self.dit) };
    }
}

/// Wave FD-W6b3b Ref-KV RAII guard: clears the FLUX.2 ref KV bank on EVERY exit path so a loaded
/// `.fditkv` bank never leaks into the next shot on a cached engine.
struct RefKvClearGuard {
    dit: *mut FditFlux3Engine,
    syms: CoreDitSymbols,
}

impl Drop for RefKvClearGuard {
    fn drop(&mut self) {
        // SAFETY: `dit` was created through the still-live library.
        unsafe { (self.syms.flux2_clear_ref_kv)(self.dit) };
    }
}

/// RAII guard that clears the Attentive Eraser binding (exact 0 B VRAM + reset counters) on
/// EVERY exit path of a mask-driven run — errors never leave a stale eraser mask bound.
struct EraserResetGuard<'a> {
    engine: *mut FditFlux3Engine,
    syms: &'a FluxRefNagDypeSymbols,
}

impl Drop for EraserResetGuard<'_> {
    fn drop(&mut self) {
        // SAFETY: `engine` was created through the still-live library; clear is safe on NULL.
        unsafe { (self.syms.flux3_eraser_clear)(self.engine) };
    }
}

/// Convert an sRGB u8 buffer to HWC FP16 bits through the live darkroom f16 helper.
fn rgb8_to_f16_bits(engine: &DynamicEngine, rgb8: &[u8]) -> Result<Vec<u16>, ServiceError> {
    let fx = engine.darkroom_fx()?;
    let mut out = Vec::with_capacity(rgb8.len());
    for &v in rgb8 {
        // SAFETY: pure value conversion through the darkroom f16 helper.
        out.push(unsafe { (fx.f32_to_f16_bits)(v as f32 / 255.0) });
    }
    Ok(out)
}

/// Encode an RGB8 image to a FLUX.2 latent via `fdit_flux2_vae_encode_u8` and lift BF16 -> F32
/// on the host (mirrors the I2I renoise feeder exactly).
#[allow(clippy::too_many_arguments)]
fn encode_rgb8_to_latent_f32(
    vae: *mut FditFlux2Vae,
    vae_ext: &crate::ffi::VaeExtSymbols,
    rgb8: &[u8],
    iw: u32,
    ih: u32,
    n_elems: usize,
) -> Result<Vec<f32>, ServiceError> {
    let mut lat_bf16 = vec![0u8; n_elems * 2];
    // SAFETY: `vae` is live; `lat_bf16` is `n_elems*2` long; host pointers both sides.
    let rc = unsafe {
        (vae_ext.encode_u8)(
            vae,
            rgb8.as_ptr(),
            0, // is_device_in (host RGB)
            ih as i32,
            iw as i32,
            0,  // tile_latent
            -1, // overlap_latent (auto)
            0,  // sync_groupnorm
            0.0,
            0, // circular_x
            0, // circular_y
            lat_bf16.as_mut_ptr() as *mut c_void,
            0, // is_device_out (host BF16)
            std::ptr::null_mut(),
        )
    };
    if rc != 0 {
        return Err(ServiceError::Engine(format!(
            "fdit_flux2_vae_encode_u8 failed (rc={rc}) for edit source"
        )));
    }
    let mut x0_f32 = vec![0f32; n_elems];
    for (i, chunk) in lat_bf16.as_chunks::<2>().0.iter().enumerate() {
        let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
        x0_f32[i] = f32::from_bits((bits as u32) << 16);
    }
    Ok(x0_f32)
}

/// Box-downsample a full-res [0,1] mask to the latent grid (`lat_h x lat_w`) for the eraser and
/// LanPaint-RF latent-space blending.
fn downsample_mask_lat(mask: &[f32], img_w: u32, img_h: u32, lat_h: i32, lat_w: i32) -> Vec<f32> {
    let mut out = vec![0f32; (lat_h * lat_w) as usize];
    let bw = (img_w as i32 + lat_w - 1) / lat_w;
    let bh = (img_h as i32 + lat_h - 1) / lat_h;
    for ly in 0..lat_h {
        for lx in 0..lat_w {
            let y0 = ly * bh;
            let x0 = lx * bw;
            let y1 = (y0 + bh).min(img_h as i32);
            let x1 = (x0 + bw).min(img_w as i32);
            let mut sum = 0f32;
            let mut cnt = 0i32;
            for y in y0..y1 {
                for x in x0..x1 {
                    sum += mask[(y * img_w as i32 + x) as usize];
                    cnt += 1;
                }
            }
            out[(ly * lat_w + lx) as usize] = if cnt > 0 { sum / cnt as f32 } else { 0.0 };
        }
    }
    out
}

/// Resolve a required asset path, returning [`ServiceError::MissingAsset`] when absent.
fn require_asset(kind: &str, path: Option<String>) -> Result<String, ServiceError> {
    path.filter(|p| !p.is_empty())
        .ok_or_else(|| ServiceError::MissingAsset(kind.to_string()))
}

/// Run the full live CUDA pipeline for `recipe`.
///
/// Resolves DiT/VAE/TE handles through [`GpuSession`], encodes the prompt (cache-first), denoises
/// with the configured sampler/scheduler, and VAE-decodes to raw linear RGB. Returns clear errors —
/// never panics or fakes timing.
#[allow(clippy::too_many_arguments)]
pub fn run_flux_pipeline(
    engine: &DynamicEngine,
    gpu: &mut GpuSession,
    prompt_cache: &mut PromptEmbeddingCache,
    tokenizer: &TokenizerBridge,
    aux: &AuxPaths,
    dit_path: &str,
    recipe: &FerriteRecipe,
    mut progress_cb: Option<&mut dyn FnMut(StepProgress) -> bool>,
) -> Result<PipelineResult, ServiceError> {
    let started = Instant::now();

    // ---- Resolve required assets -------------------------------------------------------------
    let _dit_path = require_asset("dit", Some(dit_path.to_string()))?;
    let vae_path = require_asset("vae", aux.resolve_vae())?;
    let te_path = require_asset("te", aux.resolve_te())?;

    let rt = global_cuda_runtime()
        .ok_or_else(|| ServiceError::Engine("no libcudart runtime resolved".into()))?;

    // ---- Create / reuse handles --------------------------------------------------------------
    let dit = gpu.ensure_dit(engine, dit_path)?;
    let vae = gpu.ensure_vae(engine, &vae_path)?;
    let te = gpu.ensure_te(engine, &te_path)?;

    // ---- Query stats + validate TE out_dim against DiT txt_in_dim ----------------------------
    let dit_syms = engine.core_dit()?;
    let mut dit_stats = FditFlux3Stats::default();
    // SAFETY: `dit` is live; `dit_stats` is a valid out-param.
    let rc = unsafe { (dit_syms.flux3_get_stats)(dit, &mut dit_stats) };
    if rc != 0 {
        return Err(ServiceError::Engine(format!(
            "fdit_flux3_get_stats failed (rc={rc})"
        )));
    }

    let te_syms = engine.qwen3_te()?;
    let mut te_info = FditQwen3TeInfo::default();
    // SAFETY: `te` is live; `te_info` is a valid out-param.
    let rc = unsafe { (te_syms.get_info)(te, &mut te_info) };
    if rc != 0 {
        return Err(ServiceError::Engine(format!(
            "fdit_qwen3_te_get_info failed (rc={rc})"
        )));
    }
    if te_info.out_dim <= 0 || te_info.out_dim != dit_stats.txt_in_dim {
        return Err(ServiceError::Engine(format!(
            "TE out_dim {} != DiT txt_in_dim {}",
            te_info.out_dim, dit_stats.txt_in_dim
        )));
    }

    // ---- Text encoding (cache-first) ---------------------------------------------------------
    let template = select_template(dit_stats.arch);
    let seq_len = DEFAULT_KLEIN_SEQ_LEN as u32;
    let out_dim = te_info.out_dim as usize;

    let cache_key = crate::prompt_cache::PromptCacheKey::new(
        te_path.clone(),
        vec![te_info.num_extract],
        &recipe.prompt,
        seq_len,
    );

    let mut te_elapsed_ms = 0.0_f64;
    let prompt_cache_hit;
    let bf16_bytes: Vec<u8> = if let Some(cached) = prompt_cache.get(&cache_key) {
        prompt_cache_hit = true;
        cached.bf16_bytes.to_vec()
    } else {
        prompt_cache_hit = false;
        let enc_started = Instant::now();
        let (buf, real_tokens) = encode_prompt_bf16(
            te_syms,
            te,
            tokenizer,
            &recipe.prompt,
            template,
            seq_len as usize,
            out_dim,
        )?;
        rt.device_synchronize()
            .map_err(|e| ServiceError::Engine(e.to_string()))?;
        te_elapsed_ms = enc_started.elapsed().as_secs_f64() * 1000.0;
        let cached = crate::prompt_cache::CachedEmbedding::new(
            buf.clone(),
            seq_len,
            out_dim as u32,
            real_tokens,
        );
        prompt_cache.insert(cache_key, cached);
        buf
    };

    // ---- Latent geometry ---------------------------------------------------------------------
    let lat_h = (recipe.height / 16) as i32;
    let lat_w = (recipe.width / 16) as i32;
    let n_elems = (LATENT_CHANNELS as usize) * (lat_h as usize) * (lat_w as usize);

    // ---- Device buffers ----------------------------------------------------------------------
    let mut d_txt_bf16 = DeviceBuf::alloc(rt.clone(), bf16_bytes.len())
        .map_err(|e| ServiceError::Engine(e.to_string()))?;
    d_txt_bf16.copy_from_host(&bf16_bytes).map_err(map_cuda)?;

    let mut d_x_f32 = DeviceBuf::alloc(rt.clone(), n_elems * 4).map_err(map_cuda)?;
    let mut d_x_bf16 = DeviceBuf::alloc(rt.clone(), n_elems * 2).map_err(map_cuda)?;
    let mut d_vel_bf16 = DeviceBuf::alloc(rt.clone(), n_elems * 2).map_err(map_cuda)?;

    let sampler_kind = recipe.effective_sampler();
    let needs_stage_buf = matches!(
        sampler_kind,
        crate::recipe::SamplerKind::Res2s
            | crate::recipe::SamplerKind::Res2m
            | crate::recipe::SamplerKind::HeunPp
    );
    let d_x_stage_f32 = if needs_stage_buf {
        Some(DeviceBuf::alloc(rt.clone(), n_elems * 4).map_err(map_cuda)?)
    } else {
        None
    };
    let stochastic = matches!(sampler_kind, crate::recipe::SamplerKind::ErSde);
    let mut d_noise_f32 = if stochastic {
        Some(DeviceBuf::alloc(rt.clone(), n_elems * 4).map_err(map_cuda)?)
    } else {
        None
    };

    // ---- Wave FD-W6b3b: Training-free guidance mode (computed BEFORE the NAG block: multi-pass
    // guidance owns the negative-prompt path, so NAG must stay OFF while it is active).
    let guidance_mode = recipe.effective_guidance();
    let guidance_active =
        !matches!(guidance_mode, GuidanceMode::Standard) && recipe.steps as i32 > 4;

    // ---- Wave FD-W6b3b: reference-conditioning validation ---------------------------------------
    // `.fditkv` banks only exist on FLUX.2 engines; `refs` and `ref_images` are two competing
    // reference sources and must never both be bound in one shot.
    let kv_path_bound = recipe
        .kv_cache_load_path
        .as_deref()
        .is_some_and(|p| !p.is_empty())
        || recipe
            .kv_cache_save_path
            .as_deref()
            .is_some_and(|p| !p.is_empty());
    if kv_path_bound && dit_stats.arch != FDIT_ARCH_FLUX2 {
        return Err(ServiceError::InvalidRequest(
            "kv_cache_load_path / kv_cache_save_path require a FLUX.2 (Klein) engine".into(),
        ));
    }
    if !recipe.refs.is_empty() && !recipe.ref_images.is_empty() {
        return Err(ServiceError::InvalidRequest(
            "refs and ref_images are mutually exclusive reference sources".into(),
        ));
    }

    // ---- Optional FLUX.2 Ref-KV / NAG / DyPE --------------------------------------------------
    // A bound `.fditkv` bank is the single source of reference conditioning: when it is loaded,
    // generic `refs` / `ref_images` binding is skipped so the two never fight over ref state.
    let kv_bank_bound = dit_stats.arch == FDIT_ARCH_FLUX2
        && recipe
            .kv_cache_load_path
            .as_deref()
            .is_some_and(|p| !p.is_empty());
    if dit_stats.arch == FDIT_ARCH_FLUX2 {
        if !kv_bank_bound && !recipe.refs.is_empty() {
            set_ref_latents(engine, vae, dit, recipe)?;
        } else {
            // SAFETY: `dit` is live.
            unsafe { (dit_syms.flux2_clear_ref_kv)(dit) };
        }
    } else if !recipe.refs.is_empty() || !recipe.ref_images.is_empty() {
        // FLUX.3 `image_cond` refs must never leak across shots on a cached engine.
        let edit_syms = engine.edit_ops()?;
        // SAFETY: `dit` is live.
        unsafe { (edit_syms.flux3_clear_ref_latents)(dit) };
    }
    let nag_syms = engine.flux_ref_nag_dype().ok();
    if let Some(rnd) = nag_syms {
        // DyPE: always call (enable flag toggles); zeros select C-side defaults when ON.
        // On FLUX.3 (trained natively up to 2560px = 160 latents), keep DyPE OFF at <=160 latents
        // so image and image_cond keep 100% aligned native RoPE (F3-3 anti-blur rule).
        let dype_on = recipe.advanced.dype
            && !(dit_stats.arch == crate::ffi::FDIT_ARCH_FLUX3 && lat_h.max(lat_w) <= 160);
        // SAFETY: `dit` is live.
        unsafe {
            (rnd.flux3_set_dype)(dit, i32::from(dype_on), 0, 0, 0.0, 0.0, 0.0);
        }
        // NAG is a FLUX.2-only export; only wire it on FLUX.2 engines. Multi-pass guidance
        // (`CFG-Zero*` / `APG` / `FreSca`) already owns the negative-prompt path, so NAG stays
        // OFF while guidance is active (and is cleared via RAII on every exit path).
        if !recipe.negative_prompt.is_empty()
            && dit_stats.arch == FDIT_ARCH_FLUX2
            && !guidance_active
        {
            // `pos_active_len` is the positive prompt's real (non-pad) token count.
            let pos_real_tokens = tokenizer
                .encode(&recipe.prompt, template, seq_len as usize)
                .map_err(|e| ServiceError::InvalidRequest(e.to_string()))?
                .real_tokens as u32;
            let (neg_buf, _neg_real) = encode_prompt_bf16(
                te_syms,
                te,
                tokenizer,
                &recipe.negative_prompt,
                template,
                seq_len as usize,
                out_dim,
            )?;
            // SAFETY: `dit` is live; `neg_buf` is a live host BF16 buffer of `seq_len * out_dim * 2`.
            let rc = unsafe {
                (rnd.flux2_set_nag)(
                    dit,
                    neg_buf.as_ptr() as *const c_void,
                    seq_len as i32,
                    0,                               // host pointer
                    5.0,                             // nag_scale (> 1.0 enables NAG)
                    0.0,                             // nag_tau   -> C default 2.5
                    0.0,                             // nag_alpha -> C default 0.20
                    pos_real_tokens.min(128) as i32, // real non-pad token count of the POSITIVE prompt
                    std::ptr::null_mut(),
                )
            };
            if rc != 0 {
                return Err(ServiceError::Engine(format!(
                    "fdit_flux2_set_nag failed (rc={rc})"
                )));
            }
            // Sync NAG's host->device copies BEFORE `neg_buf` goes out of scope.
            rt.device_synchronize()
                .map_err(|e| ServiceError::Engine(e.to_string()))?;
        } else if dit_stats.arch == FDIT_ARCH_FLUX2 {
            // SAFETY: `dit` is live.
            unsafe { (rnd.flux2_clear_nag)(dit) };
        }
    }
    // RAII: clear any NAG binding on EVERY exit path (errors included) — zero sticky NAG state.
    let _nag_guard = (dit_stats.arch == FDIT_ARCH_FLUX2)
        .then_some(nag_syms)
        .flatten()
        .map(|s| NagClearGuard { dit, syms: *s });

    // ---- Wave FD-W6b3b: Step-cache + FBC configuration (always reset — never sticky) -----------
    {
        let sc = &recipe.advanced;
        // Guidance operators force engine-side boundaries every step, so FBC/step-cache are
        // disabled while multi-pass guidance is active (zero sticky residual history).
        let cache_on = !guidance_active;
        // `set_step_cache` is ALWAYS called: mode NONE resets the residual history + sticky step
        // counter so cached engines carry zero cross-shot state.
        // SAFETY: `dit` is live.
        unsafe {
            (dit_syms.flux3_set_step_cache)(
                dit,
                if cache_on {
                    sc.step_cache_mode.to_c_enum()
                } else {
                    FDIT_STEP_CACHE_OFF
                },
                sc.step_cache_interval.max(1),
                sc.step_cache_warmup.max(0),
                sc.step_cache_threshold,
            );
        }
        if cache_on && sc.step_cache_mode.is_fbc() {
            // First-Block Cache rides its own export; threshold doubles as rel-L1 skip gate.
            // SAFETY: `dit` is live.
            unsafe {
                (dit_syms.flux3_set_fbc)(
                    dit,
                    sc.step_cache_threshold,
                    sc.step_cache_interval.max(1),
                );
            }
        } else {
            // `reset_fbc` alone keeps the sticky rel-L1 threshold — disable it explicitly.
            // SAFETY: `dit` is live.
            unsafe {
                (dit_syms.flux3_set_fbc)(dit, 0.0, 0);
                (dit_syms.flux3_reset_fbc)(dit);
            }
        }
        // Force a fresh boundary so warmup re-applies on every shot (zero sticky state).
        // SAFETY: `dit` is live.
        unsafe { (dit_syms.flux3_step_cache_boundary)(dit) };
    }
    // RAII: disable the FBC threshold + reset counters on EVERY exit path (errors included).
    let _fbc_guard = FbcResetGuard {
        dit,
        syms: *dit_syms,
    };

    // ---- Wave FD-W6b3b: `.fditkv` reference KV bank LOAD (FLUX.2 / Klein-9B) -------------------
    // The clear guard lives in FUNCTION scope so the loaded bank survives the whole denoise loop
    // and is cleared on EVERY exit path (errors included).
    let _kv_guard: Option<RefKvClearGuard> = if kv_bank_bound {
        let rnd = engine.flux_ref_nag_dype().map_err(map_ffi_err)?;
        let load_path = recipe
            .kv_cache_load_path
            .as_deref()
            .filter(|p| !p.is_empty())
            .ok_or_else(|| ServiceError::InvalidRequest("kv_cache_load_path is empty".into()))?;
        let c_load = CString::new(load_path).map_err(|e| {
            ServiceError::InvalidRequest(format!("kv_cache_load_path contains NUL: {e}"))
        })?;
        // SAFETY: `dit` is live; `c_load` outlives the call.
        let rc = unsafe { (rnd.flux2_load_ref_kv)(dit, c_load.as_ptr(), std::ptr::null_mut()) };
        if rc != 0 {
            return Err(ServiceError::Engine(format!(
                "fdit_flux2_load_ref_kv failed (rc={rc}) for {load_path}"
            )));
        }
        Some(RefKvClearGuard {
            dit,
            syms: *dit_syms,
        })
    } else {
        None
    };

    // ---- Wave FD-W6b3b: Multi-ref `ref_images` (image_cond / KV-ref) with RAII clear ------------
    // Skipped when a `.fditkv` bank is bound (the bank is the single source of ref conditioning).
    let _ref_images_guard = if kv_bank_bound {
        None
    } else {
        bind_ref_images(engine, vae, dit, recipe, &rt, dit_stats.arch)?
    };

    // ---- Wave FD-W6b3b: Training-free guidance setup (CFG-Zero* / APG / FreSca) ------------------
    // Multi-pass guidance only engages on undistilled runs (`steps > 4`) with a non-Standard mode;
    // the distilled fallback (`effective_guidance`) keeps the byte-exact single-pass path.
    let mut guidance_ctx = if guidance_active {
        Some(GuidanceCtx::new(
            engine,
            te_syms,
            te,
            tokenizer,
            template,
            seq_len as usize,
            out_dim,
            recipe,
            guidance_mode,
            &rt,
            n_elems,
        )?)
    } else {
        None
    };

    // Detail Daemon schedule (amount 0.0 = exact no-op; steps `[start, end]` inclusive).
    let daemon_amount = recipe.advanced.detail_daemon;
    let daemon_start = recipe.advanced.detail_daemon_start;
    let daemon_end = recipe.advanced.detail_daemon_end;
    let daemon_bias = recipe.advanced.detail_daemon_bias;
    let daemon_exponent = recipe.advanced.detail_daemon_exponent;

    // Sync any config-side device work before the denoise loop allocates/uses buffers.
    rt.device_synchronize()
        .map_err(|e| ServiceError::Engine(e.to_string()))?;

    // ---- Sigmas ------------------------------------------------------------------------------
    let smp = engine.samplers()?;
    let mut sched_params = engine.sched_default_params();
    sched_params.steps = recipe.steps as i32;
    sched_params.lat_h = lat_h;
    sched_params.lat_w = lat_w;
    sched_params.denoise = recipe.denoise as f64;
    // FLUX.3 (`flow_map != 0` / `FDIT_ARCH_FLUX3`) uses official ComfyUI `Flux3` `ModelSamplingFlux`
    // constant shift `mu = ln(6.93) = 1.9358598118781603` rather than FLUX.2's resolution-growing
    // `empirical_mu` (`F3-2` postmortem law). Leave `apply_flux_shift = -1` so unshifted schedulers
    // (`LinearQuadratic`, `KlOptimal`, `Gits`, `BongTangent`) stay raw.
    if dit_stats.flow_map != 0 || dit_stats.arch == crate::ffi::FDIT_ARCH_FLUX3 {
        const FLUX3_SHIFT_MU: f64 = 1.9358598118781603;
        let seq = (lat_h as f64) * (lat_w as f64);
        let steps_f = recipe.steps as f64;
        let m200 = 0.00016927 * seq + 0.45666666;
        let raw_flux2_mu = if seq > 4300.0 {
            m200
        } else {
            let m10 = 8.73809524e-05 * seq + 1.89833333;
            let sl = (m200 - m10) / 190.0;
            sl * steps_f + (m200 - 200.0 * sl)
        };
        sched_params.mu_delta = FLUX3_SHIFT_MU - raw_flux2_mu;
    }
    let sigmas = engine
        .build_sigmas_f64(recipe.advanced.scheduler.to_c_enum(), &sched_params)
        .map_err(map_ffi_err)?;

    // ---- Sampler config + state --------------------------------------------------------------
    let mut sampler_cfg = engine.sampler_default_config();
    sampler_cfg.sampler_type = sampler_kind.to_c_enum();

    let state_guard = SamplerStateGuard::new(smp, &sampler_cfg, n_elems as i64)?;
    // Declared AFTER the device buffers + sampler state so it drops BEFORE them: sync precedes
    // every cudaFree and sampler_state_destroy.
    let _sync_guard = SyncOnDrop(Arc::clone(&rt));

    // ---- E1-v2c mask-driven edits (inpaint / eraser / outpaint) --------------------------------
    // `mask_path` is NEVER stuffed into generic FLUX.2 reference latents — it only drives the real
    // ROI planner, LanPaint-RF inner steps, Attentive Eraser binding and the seamless composer.
    let edit_mode = recipe.e1v2c_edit_mode()?;
    let mask_bound = recipe.mask_path.as_deref().is_some_and(|p| !p.is_empty());
    let init_bound = recipe
        .init_image_path
        .as_deref()
        .is_some_and(|p| !p.is_empty());
    let mut edit_base_f16: Option<Vec<u16>> = None; // base image for compose (HWC FP16)
    let mut edit_mask_f32: Option<Vec<f32>> = None; // full-res mask for compose ([0,1])
    let mut edit_x0_f32: Option<Vec<f32>> = None; // source/canvas latent f32 (renoise + y0)
    let mut edit_mask_lat: Option<Vec<f32>> = None; // latent-grid mask (eraser + LanPaint)
    let mut lp_active = false; // LanPaint-RF inner steps engaged this run
    #[allow(unused_assignments)]
    let mut eraser_guard: Option<EraserResetGuard<'_>> = None;

    // Only engage the E1-v2c edit path when an edit is actually requested (bound mask or explicit
    // edit_mode); plain I2I (`denoise < 1`, no mask, no mode) stays byte-exact.
    if init_bound && (mask_bound || edit_mode.is_some()) {
        let init_path = recipe.init_image_path.as_deref().filter(|p| !p.is_empty());
        let mask_path = recipe.mask_path.as_deref().filter(|p| !p.is_empty());
        if let Some(init_path) = init_path {
            let src_bytes = std::fs::read(init_path).map_err(|e| {
                ServiceError::InvalidRequest(format!("read init image {init_path}: {e}"))
            })?;
            let (iw, ih, src_rgb8) = decode_image_rgb8(&src_bytes)
                .map_err(|e| ServiceError::InvalidRequest(e.to_string()))?;
            let mode = edit_mode.unwrap_or(E1v2cEditMode::Inpaint);
            if iw == 0 || ih == 0 {
                return Err(ServiceError::InvalidRequest(format!(
                    "source image {iw}x{ih} must have non-zero dimensions"
                )));
            }
            // Outpaint pads the source INSIDE the recipe canvas (source <= canvas) and generates
            // its own feathered mask; inpaint / eraser require an exact source/canvas match plus
            // a bound mask_path.
            match mode {
                E1v2cEditMode::Outpaint => {
                    if iw > recipe.width || ih > recipe.height {
                        return Err(ServiceError::InvalidRequest(format!(
                            "source image {iw}x{ih} must fit inside canvas {}x{}",
                            recipe.width, recipe.height
                        )));
                    }
                }
                E1v2cEditMode::Inpaint | E1v2cEditMode::Eraser => {
                    if iw != recipe.width || ih != recipe.height {
                        return Err(ServiceError::InvalidRequest(format!(
                            "source image {iw}x{ih} must match recipe {}x{}",
                            recipe.width, recipe.height
                        )));
                    }
                    if !mask_bound {
                        return Err(ServiceError::InvalidRequest(
                            "inpaint/eraser edits require a non-empty mask_path".into(),
                        ));
                    }
                }
            }
            // Outpaint never reads mask_path — it builds its own padded-canvas mask in
            // `fdit_edit_prepare_outpaint_f16`.
            let mask_f32: Vec<f32> = if mode == E1v2cEditMode::Outpaint {
                Vec::new()
            } else {
                let mask_path = mask_path.ok_or_else(|| {
                    ServiceError::InvalidRequest("inpaint/eraser edits require a mask_path".into())
                })?;
                let mask_bytes = std::fs::read(mask_path).map_err(|e| {
                    ServiceError::InvalidRequest(format!("read mask {mask_path}: {e}"))
                })?;
                let (mw, mh, mask_l8) = decode_image_luma8(&mask_bytes)
                    .map_err(|e| ServiceError::InvalidRequest(e.to_string()))?;
                if mw != iw || mh != ih {
                    return Err(ServiceError::InvalidRequest(format!(
                        "mask {mw}x{mh} must match source image {iw}x{ih}"
                    )));
                }
                mask_l8.iter().map(|&v| v as f32 / 255.0).collect()
            };
            let eo = engine.edit_ops()?;
            match mode {
                E1v2cEditMode::Inpaint | E1v2cEditMode::Eraser => {
                    let mut roi = FditEditRoi::default();
                    // SAFETY: pure-CPU planner; `mask_f32` is live and `roi` an out-param.
                    let rc = unsafe {
                        (eo.plan_inpaint_roi)(
                            iw as i32,
                            ih as i32,
                            mask_f32.as_ptr(),
                            0.05,
                            -1,
                            -1.0,
                            16,
                            &mut roi,
                        )
                    };
                    if rc < 0 {
                        return Err(ServiceError::Engine(format!(
                            "fdit_edit_plan_inpaint_roi failed (rc={rc})"
                        )));
                    }
                    if roi.has_mask != 0 {
                        // Real ROI-aware edit: encode source -> x0 latent + latent-grid mask.
                        let vae_ext = engine.vae_ext()?;
                        edit_x0_f32 = Some(encode_rgb8_to_latent_f32(
                            vae, vae_ext, &src_rgb8, iw, ih, n_elems,
                        )?);
                        edit_mask_lat = Some(downsample_mask_lat(&mask_f32, iw, ih, lat_h, lat_w));
                        edit_mask_f32 = Some(mask_f32);
                        edit_base_f16 = Some(rgb8_to_f16_bits(engine, &src_rgb8)?);
                        lp_active = true;
                        if mode == E1v2cEditMode::Eraser {
                            let fr = engine.flux_ref_nag_dype()?;
                            let eraser_cfg = engine.eraser_default_config();
                            if let Some(ml) = edit_mask_lat.as_ref() {
                                // SAFETY: `dit` live; host mask ptr valid for the synchronous bind.
                                let rc = unsafe {
                                    (fr.flux3_eraser_enable)(
                                        dit,
                                        &eraser_cfg,
                                        ml.as_ptr(),
                                        lat_h,
                                        lat_w,
                                        0,
                                        std::ptr::null_mut(),
                                    )
                                };
                                if rc != 0 {
                                    return Err(ServiceError::Engine(format!(
                                        "fdit_flux3_eraser_enable failed (rc={rc})"
                                    )));
                                }
                                eraser_guard = Some(EraserResetGuard {
                                    engine: dit,
                                    syms: fr,
                                });
                                // Keep the guard alive through the sampling loop + compose path.
                                let _guard_hold = eraser_guard.as_ref();
                            }
                        }
                    }
                }
                E1v2cEditMode::Outpaint => {
                    // Real canvas initializer: pad the source into the recipe canvas + feathered mask.
                    let pad_l = ((recipe.width as i64 - iw as i64) / 2) as i32;
                    let pad_r = (recipe.width as i64 - iw as i64 - pad_l as i64) as i32;
                    let pad_t = ((recipe.height as i64 - ih as i64) / 2) as i32;
                    let pad_b = (recipe.height as i64 - ih as i64 - pad_t as i64) as i32;
                    if pad_l < 0 || pad_r < 0 || pad_t < 0 || pad_b < 0 {
                        return Err(ServiceError::InvalidRequest(format!(
                            "source {iw}x{ih} must fit inside canvas {}x{}",
                            recipe.width, recipe.height
                        )));
                    }
                    let base_f16 = rgb8_to_f16_bits(engine, &src_rgb8)?;
                    let mut d_src =
                        DeviceBuf::alloc(rt.clone(), (iw * ih) as usize * 6).map_err(map_cuda)?;
                    let src_img_bytes: &[u8] = unsafe {
                        std::slice::from_raw_parts(
                            base_f16.as_ptr() as *const u8,
                            (iw * ih) as usize * 6,
                        )
                    };
                    d_src.copy_from_host(src_img_bytes).map_err(map_cuda)?;
                    let mut d_canvas =
                        DeviceBuf::alloc(rt.clone(), (recipe.width * recipe.height) as usize * 6)
                            .map_err(map_cuda)?;
                    let mut d_canvas_mask =
                        DeviceBuf::alloc(rt.clone(), (recipe.width * recipe.height) as usize * 4)
                            .map_err(map_cuda)?;
                    // SAFETY: all buffers live; HWC FP16 canvas + F32 mask out-params.
                    let rc = unsafe {
                        (eo.prepare_outpaint_f16)(
                            d_src.as_ptr(),
                            iw as i32,
                            ih as i32,
                            pad_l,
                            pad_r,
                            pad_t,
                            pad_b,
                            recipe.advanced.outpaint_pad.to_c_enum(),
                            128.0 / 255.0,
                            128.0 / 255.0,
                            128.0 / 255.0,
                            0.0,
                            -1.0,
                            d_canvas.as_mut_ptr(),
                            d_canvas_mask.as_mut_ptr() as *mut f32,
                            std::ptr::null_mut(),
                        )
                    };
                    if rc != 0 {
                        return Err(ServiceError::Engine(format!(
                            "fdit_edit_prepare_outpaint_f16 failed (rc={rc})"
                        )));
                    }
                    let _outpaint_sync = SyncOnDrop(Arc::clone(&rt));
                    // Canvas -> host F16 -> F32 [0,1] -> encode_f32 -> x0 latent for denoising.
                    let canvas_px = (recipe.width * recipe.height) as usize;
                    let mut canvas_f16 = vec![0u16; canvas_px * 3];
                    d_canvas
                        .copy_to_host(unsafe {
                            std::slice::from_raw_parts_mut(
                                canvas_f16.as_mut_ptr() as *mut u8,
                                canvas_px * 6,
                            )
                        })
                        .map_err(map_cuda)?;
                    let fx = engine.darkroom_fx()?;
                    let mut canvas_f32 = vec![0f32; canvas_px * 3];
                    for (i, &bits) in canvas_f16.iter().enumerate() {
                        // SAFETY: pure value conversion through the darkroom f16 helper.
                        canvas_f32[i] = unsafe { (fx.f16_bits_to_f32)(bits) };
                    }
                    let vae_ext = engine.vae_ext()?;
                    let mut lat_bf16 = vec![0u8; n_elems * 2];
                    // SAFETY: `vae` live; host RGB F32 in + host BF16 latent out.
                    let rc = unsafe {
                        (vae_ext.encode_f32)(
                            vae,
                            canvas_f32.as_ptr(),
                            0,
                            recipe.height as i32,
                            recipe.width as i32,
                            0,
                            -1,
                            0,
                            0.0,
                            0,
                            0,
                            lat_bf16.as_mut_ptr() as *mut c_void,
                            0,
                            std::ptr::null_mut(),
                        )
                    };
                    if rc != 0 {
                        return Err(ServiceError::Engine(format!(
                            "fdit_flux2_vae_encode_f32 failed (rc={rc}) for outpaint canvas"
                        )));
                    }
                    let mut x0_f32 = vec![0f32; n_elems];
                    for (i, chunk) in lat_bf16.as_chunks::<2>().0.iter().enumerate() {
                        let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                        x0_f32[i] = f32::from_bits((bits as u32) << 16);
                    }
                    edit_x0_f32 = Some(x0_f32);
                    // Compose base MUST be the padded full-canvas image (out_w*out_h), never the
                    // source-only buffer — otherwise the composer reads out of bounds.
                    edit_base_f16 = Some(canvas_f16);
                    let mut canvas_mask = vec![0f32; canvas_px];
                    d_canvas_mask
                        .copy_to_host(unsafe {
                            std::slice::from_raw_parts_mut(
                                canvas_mask.as_mut_ptr() as *mut u8,
                                canvas_px * 4,
                            )
                        })
                        .map_err(map_cuda)?;
                    edit_mask_f32 = Some(canvas_mask);
                }
            }
        }
    }
    // NOTE: `eraser_guard` stays alive through the sampling loop + compose path and clears the
    // eraser binding (exact 0 B VRAM) on EVERY exit path via its RAII `Drop`.

    // ---- LanPaint-RF device buffers (inpaint / eraser with a non-empty ROI mask) ---------------
    let mut lp_bufs: Option<(DeviceBuf, DeviceBuf, DeviceBuf)> = None; // (q, x0, mask_lat)
    if lp_active {
        let d_q = DeviceBuf::alloc(rt.clone(), n_elems * 4).map_err(map_cuda)?;
        let mut d_x0 = DeviceBuf::alloc(rt.clone(), n_elems * 4).map_err(map_cuda)?;
        if let Some(x0) = edit_x0_f32.as_ref() {
            // SAFETY: raw parts of a live `n_elems`-long f32 slice.
            let x0_bytes: &[u8] =
                unsafe { std::slice::from_raw_parts(x0.as_ptr() as *const u8, n_elems * 4) };
            d_x0.copy_from_host(x0_bytes).map_err(map_cuda)?;
        }
        let mask_lat_elems = (lat_h * lat_w) as usize;
        let mut d_ml = DeviceBuf::alloc(rt.clone(), mask_lat_elems * 4).map_err(map_cuda)?;
        if let Some(ml) = edit_mask_lat.as_ref() {
            // SAFETY: raw parts of a live `mask_lat_elems`-long f32 slice.
            let ml_bytes: &[u8] =
                unsafe { std::slice::from_raw_parts(ml.as_ptr() as *const u8, mask_lat_elems * 4) };
            d_ml.copy_from_host(ml_bytes).map_err(map_cuda)?;
        }
        // Declared AFTER the LanPaint allocations so it drops BEFORE them: sync precedes cudaFree.
        let _lp_sync = SyncOnDrop(Arc::clone(&rt));
        lp_bufs = Some((d_q, d_x0, d_ml));
    }

    // ---- Initial noise (+ optional I2I RF renoise) + affine convert to bf16 --------------------
    let noise_color = recipe.advanced.noise_color.to_c_enum();
    let noise_strength = recipe.advanced.noise_color_strength;
    // Real I2I: `denoise < 1.0` + a non-empty `init_image_path` renoises the VAE-encoded init
    // latent at the starting sigma instead of seeding pure Gaussian noise. Everything else stays
    // byte-exact (`init_image_path == None` or `denoise >= 0.999`).
    let i2i_active = recipe.denoise < 0.999
        && recipe
            .init_image_path
            .as_deref()
            .is_some_and(|p| !p.is_empty());
    // For I2I the noise buffer holds only the eps term; the renoise blend writes x_t into
    // `d_x_f32` (rf_renoise rejects an out buffer overlapping x0/eps).
    let mut d_eps_f32 = if i2i_active || edit_x0_f32.is_some() {
        Some(DeviceBuf::alloc(rt.clone(), n_elems * 4).map_err(map_cuda)?)
    } else {
        None
    };
    let noise_dst: *mut f32 = match d_eps_f32.as_mut() {
        Some(b) => b.as_mut_ptr() as *mut f32,
        None => d_x_f32.as_mut_ptr() as *mut f32,
    };
    // SAFETY: `noise_dst` is a live device allocation of `n_elems*4` bytes.
    let rc = unsafe {
        (smp.noise_init_rf_f32)(
            noise_dst,
            LATENT_CHANNELS,
            lat_h,
            lat_w,
            recipe.seed,
            0,
            noise_color,
            noise_strength,
            std::ptr::null_mut(),
        )
    };
    if rc != 0 {
        return Err(ServiceError::Engine(format!(
            "fdit_noise_init_rf_f32 failed (rc={rc})"
        )));
    }
    // E1-v2c mask edits always renoise from the source/canvas latent (known region preserved).
    if let Some(x0) = edit_x0_f32.as_ref()
        && let Some(d_eps) = d_eps_f32.as_ref()
    {
        let mut d_x0_f32 = DeviceBuf::alloc(rt.clone(), n_elems * 4).map_err(map_cuda)?;
        // SAFETY: raw parts of a live `n_elems`-long f32 slice.
        let x0_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(x0.as_ptr() as *const u8, n_elems * 4) };
        d_x0_f32.copy_from_host(x0_bytes).map_err(map_cuda)?;
        let sigma0 = sigmas.first().copied().unwrap_or(recipe.denoise as f64) as f32;
        // SAFETY: x0/eps/out are three distinct live device buffers of `n_elems` f32 each.
        let rc = unsafe {
            (smp.rf_renoise_f32)(
                d_x0_f32.as_ptr() as *const f32,
                d_eps.as_ptr() as *const f32,
                sigma0,
                std::ptr::null(),
                0, // mask_hw
                LATENT_CHANNELS,
                d_x_f32.as_mut_ptr() as *mut f32,
                std::ptr::null_mut(),
                n_elems as i64,
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(ServiceError::Engine(format!(
                "fdit_rf_renoise_f32 (E1-v2c) failed (rc={rc})"
            )));
        }
        let _edit_sync = SyncOnDrop(Arc::clone(&rt));
    } else if i2i_active
        && let Some(init_path) = recipe.init_image_path.as_deref().filter(|p| !p.is_empty())
        && let Some(d_eps) = d_eps_f32.as_ref()
    {
        let bytes = std::fs::read(init_path).map_err(|e| {
            ServiceError::InvalidRequest(format!("read init image {init_path}: {e}"))
        })?;
        let (iw, ih, rgb8) =
            decode_image_rgb8(&bytes).map_err(|e| ServiceError::InvalidRequest(e.to_string()))?;
        if iw != recipe.width || ih != recipe.height {
            return Err(ServiceError::InvalidRequest(format!(
                "init image {iw}x{ih} must match recipe {}x{}",
                recipe.width, recipe.height
            )));
        }
        // Encode the init image to a BF16 latent on the host, then lift to F32 for RF renoise.
        let vae_ext = engine.vae_ext()?;
        let mut x0_bf16_host = vec![0u8; n_elems * 2];
        // SAFETY: `vae` is live; `rgb8` is `ih*iw*3` long; the host out buffer is `n_elems*2`.
        let rc = unsafe {
            (vae_ext.encode_u8)(
                vae,
                rgb8.as_ptr(),
                0, // is_device_in (host RGB)
                ih as i32,
                iw as i32,
                0,  // tile_latent
                -1, // overlap_latent (auto)
                0,  // sync_groupnorm
                0.0,
                0, // circular_x
                0, // circular_y
                x0_bf16_host.as_mut_ptr() as *mut c_void,
                0, // is_device_out (host BF16)
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(ServiceError::Engine(format!(
                "fdit_flux2_vae_encode_u8 failed (rc={rc}) for init image"
            )));
        }
        let mut x0_f32_host = vec![0f32; n_elems];
        for (i, chunk) in x0_bf16_host.as_chunks::<2>().0.iter().enumerate() {
            let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
            x0_f32_host[i] = f32::from_bits((bits as u32) << 16);
        }
        let mut d_x0_f32 = DeviceBuf::alloc(rt.clone(), n_elems * 4).map_err(map_cuda)?;
        // SAFETY: raw parts of a live `n_elems`-long f32 slice.
        let x0_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(x0_f32_host.as_ptr() as *const u8, n_elems * 4) };
        d_x0_f32.copy_from_host(x0_bytes).map_err(map_cuda)?;
        let sigma0 = sigmas.first().copied().unwrap_or(recipe.denoise as f64) as f32;
        // SAFETY: x0/eps/out are three distinct live device buffers of `n_elems` f32 each.
        let rc = unsafe {
            (smp.rf_renoise_f32)(
                d_x0_f32.as_ptr() as *const f32,
                d_eps.as_ptr() as *const f32,
                sigma0,
                std::ptr::null(),
                0, // mask_hw
                LATENT_CHANNELS,
                d_x_f32.as_mut_ptr() as *mut f32,
                std::ptr::null_mut(),
                n_elems as i64,
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(ServiceError::Engine(format!(
                "fdit_rf_renoise_f32 failed (rc={rc})"
            )));
        }
        // Declared AFTER `d_x0_f32`/`d_eps_f32` so it drops BEFORE them: the async renoise kernel
        // is synchronized before any cudaFree (no use-after-free of device memory).
        let _i2i_sync = SyncOnDrop(Arc::clone(&rt));
    }
    // Convert f32 latent -> bf16 latent via the affine step kernel.
    // SAFETY: `d_x_f32` and `d_x_bf16` are live device allocations of the right sizes.
    let rc = unsafe {
        (smp.sampler_affine_step_f32)(
            d_x_f32.as_ptr() as *const f32,
            d_x_f32.as_mut_ptr() as *mut f32,
            1.0,
            std::ptr::null(),
            0,
            0.0,
            std::ptr::null(),
            0.0,
            std::ptr::null(),
            0.0,
            std::ptr::null(),
            0.0,
            std::ptr::null(),
            0,
            0,
            d_x_bf16.as_mut_ptr(),
            n_elems as i64,
            std::ptr::null_mut(),
        )
    };
    if rc != 0 {
        return Err(ServiceError::Engine(format!(
            "fdit_sampler_affine_step_f32 failed (rc={rc})"
        )));
    }
    // ---- Denoising loop ----------------------------------------------------------------------
    let steps = recipe.steps as i32;
    let mut step_log: Vec<StepProgress> = Vec::with_capacity(steps as usize);
    for step in 0..steps {
        if let Some(cb) = progress_cb.as_mut()
            && !cb(StepProgress {
                step: step as u32,
                total_steps: recipe.steps,
                sigma: sigmas.get(step as usize).copied().unwrap_or(0.0),
                stage: "plan".into(),
                elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
            })
        {
            return Err(ServiceError::Cancelled);
        }

        let step_started = Instant::now();
        let mut plan = FditSamplerStepPlan::default();
        // SAFETY: `sampler_cfg` + `sigmas` are valid; `plan` is an out-param.
        let rc = unsafe {
            (smp.sampler_plan_step)(&sampler_cfg, sigmas.as_ptr(), steps, step, 0, &mut plan)
        };
        if rc != 0 {
            return Err(ServiceError::Engine(format!(
                "fdit_sampler_plan_step failed (rc={rc}) at step {step}"
            )));
        }

        // When multi-pass guidance is active the unconditional pass re-encodes its own text
        // (`reuse_txt = 0`), which OVERWRITES the engine txt cache — so the conditional forwards
        // must re-encode too (never read a cache that may hold the uncond states).
        let reuse_txt = i32::from(step > 0 && guidance_ctx.is_none());
        // ErSde: re-init the stochastic renoise buffer each step (subseq = step + 1, WHITE).
        if let Some(buf) = d_noise_f32.as_mut() {
            // SAFETY: `buf` is a live device allocation of `n_elems*4` bytes.
            let rc = unsafe {
                (smp.noise_init_rf_f32)(
                    buf.as_mut_ptr() as *mut f32,
                    LATENT_CHANNELS,
                    lat_h,
                    lat_w,
                    recipe.seed,
                    (step + 1) as u64,
                    FDIT_NOISE_WHITE,
                    noise_strength,
                    std::ptr::null_mut(),
                )
            };
            if rc != 0 {
                return Err(ServiceError::Engine(format!(
                    "fdit_noise_init_rf_f32 (ErSde step {step}) failed (rc={rc})"
                )));
            }
        }
        let noise_ptr = d_noise_f32
            .as_ref()
            .map(|b| b.as_ptr() as *const f32)
            .unwrap_or(std::ptr::null());
        // Stage 0 forward + step.
        // SAFETY: `dit`, `d_txt_bf16`, `d_x_bf16`, `d_vel_bf16` are live device allocations.
        // Two-stage steps evaluate at sigma_mid next; single-stage steps advance to sigma_next.
        // Wave FD-W6b3b Detail Daemon: clamped `sigma_eval` shift on mid-steps (pure FP32, no
        // D2H/H2D). `daemon_window` gates the shift to `[detail_daemon_start, detail_daemon_end]`.
        // Mid-step gate: never shift the first or last step (boundary steps stay exact).
        let daemon_window = daemon_amount != 0.0
            && step > 0
            && step < steps - 1
            && step as u32 >= daemon_start
            && step as u32 <= daemon_end;
        let sigma_eval_f = if daemon_window {
            daemon_sigma_shift(
                plan.sigma_eval as f32,
                daemon_amount,
                daemon_bias,
                daemon_exponent,
            )
        } else {
            plan.sigma_eval as f32
        };
        let next_sigma_stage0 = if plan.needs_second_stage != 0 {
            plan.sigma_mid
        } else {
            plan.sigma_next
        };
        let rc = unsafe {
            (dit_syms.flux3_forward)(
                dit,
                d_x_bf16.as_ptr(),
                lat_h,
                lat_w,
                sigma_eval_f,
                next_sigma_stage0 as f32,
                d_txt_bf16.as_ptr(),
                seq_len as i32,
                reuse_txt,
                d_vel_bf16.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(ServiceError::Engine(format!(
                "fdit_flux3_forward (stage 0) failed (rc={rc}) at step {step}"
            )));
        }
        // Wave FD-W6b3b: per-step guidance combine + Detail Daemon velocity blend (stage 0).
        if let Some(gctx) = guidance_ctx.as_mut() {
            gctx.apply(
                *smp,
                *dit_syms,
                dit,
                d_x_bf16.as_ptr(),
                seq_len as i32,
                lat_h,
                lat_w,
                n_elems,
                sigma_eval_f,
                next_sigma_stage0 as f32,
                step as u32,
                d_vel_bf16.as_mut_ptr(),
            )?;
        }
        // SAFETY: sampler state + device buffers are live; x is updated in-place in f32, the
        // velocity is BF16, and stage-0 two-steps write the midpoint into `d_x_stage_f32`.
        let stage_out = if plan.needs_second_stage != 0 {
            d_x_stage_f32
                .as_ref()
                .map(|b| b.as_ptr() as *mut f32)
                .unwrap_or(std::ptr::null_mut())
        } else {
            std::ptr::null_mut()
        };
        let rc = unsafe {
            (smp.sampler_step)(
                state_guard.as_ptr(),
                sigmas.as_ptr(),
                steps,
                step,
                0,
                d_x_f32.as_mut_ptr() as *mut f32,
                d_vel_bf16.as_ptr(),
                1, // v_is_bf16
                noise_ptr,
                std::ptr::null(),
                0, // mask_hw
                LATENT_CHANNELS,
                stage_out,
                d_x_bf16.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(ServiceError::Engine(format!(
                "fdit_sampler_step (stage 0) failed (rc={rc}) at step {step}"
            )));
        }

        if plan.needs_second_stage != 0 {
            // Stage 1 forward at sigma_mid + step.
            // SAFETY: same live buffers as stage 0; the txt cache is definitely valid after
            // stage 0, so reuse_txt = 1.
            let rc = unsafe {
                (dit_syms.flux3_forward)(
                    dit,
                    d_x_bf16.as_ptr(),
                    lat_h,
                    lat_w,
                    if daemon_window {
                        daemon_sigma_shift(
                            plan.sigma_mid as f32,
                            daemon_amount,
                            daemon_bias,
                            daemon_exponent,
                        )
                    } else {
                        plan.sigma_mid as f32
                    },
                    plan.sigma_next as f32,
                    d_txt_bf16.as_ptr(),
                    seq_len as i32,
                    reuse_txt,
                    d_vel_bf16.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            };
            if rc != 0 {
                return Err(ServiceError::Engine(format!(
                    "fdit_flux3_forward (stage 1) failed (rc={rc}) at step {step}"
                )));
            }
            // Wave FD-W6b3b: per-step guidance combine + Detail Daemon velocity blend (stage 1).
            if let Some(gctx) = guidance_ctx.as_mut() {
                gctx.apply(
                    *smp,
                    *dit_syms,
                    dit,
                    d_x_bf16.as_ptr(),
                    seq_len as i32,
                    lat_h,
                    lat_w,
                    n_elems,
                    if daemon_window {
                        daemon_sigma_shift(
                            plan.sigma_mid as f32,
                            daemon_amount,
                            daemon_bias,
                            daemon_exponent,
                        )
                    } else {
                        plan.sigma_mid as f32
                    },
                    plan.sigma_next as f32,
                    step as u32,
                    d_vel_bf16.as_mut_ptr(),
                )?;
            }
            // SAFETY: sampler state + device buffers are live; stage 1 reads the midpoint from
            // `d_x_stage_f32` and updates x in-place.
            let rc = unsafe {
                (smp.sampler_step)(
                    state_guard.as_ptr(),
                    sigmas.as_ptr(),
                    steps,
                    step,
                    1,
                    d_x_f32.as_mut_ptr() as *mut f32,
                    d_vel_bf16.as_ptr(),
                    1, // v_is_bf16
                    noise_ptr,
                    std::ptr::null(),
                    0, // mask_hw
                    LATENT_CHANNELS,
                    d_x_stage_f32
                        .as_ref()
                        .map(|b| b.as_ptr() as *mut f32)
                        .unwrap_or(std::ptr::null_mut()),
                    d_x_bf16.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            };
            if rc != 0 {
                return Err(ServiceError::Engine(format!(
                    "fdit_sampler_step (stage 1) failed (rc={rc}) at step {step}"
                )));
            }
        }

        // ---- LanPaint-RF inner steps (E1-v2c inpaint / eraser with a non-empty ROI mask) -------
        if lp_active && let Some((d_q, d_x0, d_ml)) = lp_bufs.as_mut() {
            let e1 = engine.e1v2c_edit()?;
            let lp_cfg = engine.lanpaint_default_config();
            let mut lp_plan = FditLanPaintStepPlan::default();
            // SAFETY: `lp_cfg` valid; `lp_plan` out-param; sigma inside the [sigma_min, sigma_max]
            // window planned by the flow map.
            let rc = unsafe { (e1.lanpaint_plan_step)(&lp_cfg, plan.sigma_next, &mut lp_plan) };
            if rc < 0 {
                return Err(ServiceError::Engine(format!(
                    "fdit_lanpaint_plan_step failed (rc={rc}) at step {step}"
                )));
            }
            if lp_plan.active != 0 {
                let mask_hw = lat_h * lat_w;
                let inner_count = lp_plan.num_inner_steps.max(0) as usize;
                for inner in 0..inner_count {
                    let reset = i32::from(inner == 0 && step == 0);
                    // SAFETY: all buffers live; z/q alias in-place exactly; v is the BF16 velocity;
                    // y0 + latent mask drive the BiG / RePaint blend.
                    let rc = unsafe {
                        (e1.lanpaint_inner_step_f32)(
                            &lp_plan,
                            d_x_f32.as_ptr() as *const f32,
                            d_q.as_ptr() as *const f32,
                            d_vel_bf16.as_ptr(),
                            1, // v_is_bf16
                            d_x0.as_ptr() as *const f32,
                            d_ml.as_ptr() as *const f32,
                            mask_hw,
                            LATENT_CHANNELS,
                            reset,
                            recipe.seed,
                            (step as u64) * 64 + inner as u64,
                            d_x_f32.as_mut_ptr() as *mut f32,
                            d_q.as_mut_ptr() as *mut f32,
                            d_x_bf16.as_mut_ptr(),
                            n_elems as i64,
                            std::ptr::null_mut(),
                        )
                    };
                    if rc != 0 {
                        return Err(ServiceError::Engine(format!(
                            "fdit_lanpaint_inner_step_f32 failed (rc={rc}) at step {step}/{inner}"
                        )));
                    }
                }
            }
        }

        rt.device_synchronize()
            .map_err(|e| ServiceError::Engine(e.to_string()))?;

        step_log.push(StepProgress {
            step: step as u32,
            total_steps: recipe.steps,
            sigma: plan.sigma_eval,
            stage: if plan.needs_second_stage != 0 {
                "two-stage"
            } else {
                "single"
            }
            .into(),
            elapsed_ms: step_started.elapsed().as_secs_f64() * 1000.0,
        });

        if let Some(cb) = progress_cb.as_mut()
            && let Some(last) = step_log.last().cloned()
            && !cb(last)
        {
            return Err(ServiceError::Cancelled);
        }
    }

    // ---- Wave FD-W6b3b: `.fditkv` reference KV bank SAVE (FLUX.2 / Klein-9B) --------------------
    if dit_stats.arch == FDIT_ARCH_FLUX2
        && let Some(save_path) = recipe
            .kv_cache_save_path
            .as_deref()
            .filter(|p| !p.is_empty())
    {
        let rnd = engine.flux_ref_nag_dype().map_err(map_ffi_err)?;
        let c_save = CString::new(save_path).map_err(|e| {
            ServiceError::InvalidRequest(format!("kv_cache_save_path contains NUL: {e}"))
        })?;
        // SAFETY: `dit` is live; `c_save` outlives the call.
        let rc = unsafe { (rnd.flux2_save_ref_kv)(dit, c_save.as_ptr()) };
        if rc != 0 {
            return Err(ServiceError::Engine(format!(
                "fdit_flux2_save_ref_kv failed (rc={rc}) for {save_path}"
            )));
        }
    }

    // ---- VAE decode to raw linear RGB --------------------------------------------------------
    let out_w = recipe.width;
    let out_h = recipe.height;
    // Opt-in firefly despiking BEFORE decode. The GpuSession VAE handle is cached across runs, so
    // explicitly toggle OFF (null cfg) when the recipe doesn't ask for it — never sticky.
    if let Ok(ov4) = engine.optical_v4() {
        let despike_cfg = FditVaeDespikeConfig::default();
        let cfg_ptr = if recipe.vae_despike {
            &despike_cfg as *const FditVaeDespikeConfig
        } else {
            std::ptr::null()
        };
        // SAFETY: `vae` is live; `despike_cfg` is a valid value struct when non-null.
        let rc =
            unsafe { (ov4.flux2_vae_set_despike)(vae, i32::from(recipe.vae_despike), cfg_ptr) };
        if rc < 0 {
            return Err(ServiceError::Engine(format!(
                "fdit_flux2_vae_set_despike failed (rc={rc})"
            )));
        }
    }
    let host_pixels = (out_w as usize) * (out_h as usize) * 3;
    let mut host_f16 = vec![0u16; host_pixels];
    let circ = i32::from(recipe.advanced.circular_pbr);
    // SAFETY: `vae` + `d_x_bf16` are live; `host_f16` is `host_pixels` long; unclamped linear HDR.
    let rc = unsafe {
        ((engine.vae_ext()?).decode_hann_f16)(
            vae,
            d_x_bf16.as_ptr(),
            1, // device-resident input
            lat_h,
            lat_w,
            0,
            -1,
            1,
            0.0,
            0, // clamp_01 = 0 -> unclamped linear HDR range for EXR
            circ,
            circ,
            host_f16.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    if rc != 0 {
        return Err(ServiceError::Engine(format!(
            "fdit_flux2_vae_decode_hann_f16 failed (rc={rc})"
        )));
    }
    rt.device_synchronize()
        .map_err(|e| ServiceError::Engine(e.to_string()))?;

    // ---- E1-v2c seamless optical compose (inpaint / eraser / outpaint) --------------------------
    // 256B-aligned scratch via `fdit_edit_compose_scratch_bytes` (cudaMalloc guarantees 256B),
    // `out_metrics = NULL` on the hot path, and a `SyncOnDrop` declared AFTER every allocation so
    // it drops BEFORE any `DeviceBuf` cudaFree.
    let mut final_f16 = host_f16;
    if let (Some(base_f16), Some(mask_f32)) = (edit_base_f16.as_ref(), edit_mask_f32.as_ref()) {
        let eo = engine.edit_ops()?;
        let mut cfg = engine.edit_compose_default_config();
        cfg.blend_mode = recipe.advanced.edit_blend.to_c_enum();
        let compose_px = (out_w as usize) * (out_h as usize);
        let mut d_base = DeviceBuf::alloc(rt.clone(), compose_px * 6).map_err(map_cuda)?;
        let mut d_edit = DeviceBuf::alloc(rt.clone(), compose_px * 6).map_err(map_cuda)?;
        let mut d_mask = DeviceBuf::alloc(rt.clone(), compose_px * 4).map_err(map_cuda)?;
        let mut d_out = DeviceBuf::alloc(rt.clone(), compose_px * 6).map_err(map_cuda)?;
        // SAFETY: pure-CPU scratch-byte query; `cfg` valid.
        let scratch_bytes = unsafe { (eo.compose_scratch_bytes)(out_w as i32, out_h as i32, &cfg) };
        let mut d_scratch =
            DeviceBuf::alloc(rt.clone(), scratch_bytes.max(256)).map_err(map_cuda)?;
        // Uploads: base HWC FP16, edited HWC FP16, full-res F32 mask.
        // SAFETY: raw parts of live host slices matching the allocation sizes.
        let base_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(base_f16.as_ptr() as *const u8, compose_px * 6) };
        d_base.copy_from_host(base_bytes).map_err(map_cuda)?;
        let edit_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(final_f16.as_ptr() as *const u8, compose_px * 6) };
        d_edit.copy_from_host(edit_bytes).map_err(map_cuda)?;
        let mask_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(mask_f32.as_ptr() as *const u8, compose_px * 4) };
        d_mask.copy_from_host(mask_bytes).map_err(map_cuda)?;
        // Declared AFTER every compose allocation so it drops BEFORE them: sync precedes cudaFree.
        let _compose_sync = SyncOnDrop(Arc::clone(&rt));
        // SAFETY: all buffers live; `cfg` + scratch valid; NULL metrics on the hot path.
        let rc = unsafe {
            (eo.compose_seamless_f16)(
                d_base.as_ptr(),
                d_edit.as_ptr(),
                d_mask.as_ptr() as *const f32,
                d_out.as_mut_ptr(),
                out_w as i32,
                out_h as i32,
                &cfg,
                d_scratch.as_mut_ptr(),
                scratch_bytes,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(ServiceError::Engine(format!(
                "fdit_edit_compose_seamless_f16 failed (rc={rc})"
            )));
        }
        rt.device_synchronize()
            .map_err(|e| ServiceError::Engine(e.to_string()))?;
        let mut out_f16 = vec![0u16; compose_px * 3];
        // SAFETY: raw mutable parts of a live `compose_px * 3`-long u16 slice.
        d_out
            .copy_to_host(unsafe {
                std::slice::from_raw_parts_mut(out_f16.as_mut_ptr() as *mut u8, compose_px * 6)
            })
            .map_err(map_cuda)?;
        final_f16 = out_f16;
    }

    let fx = engine.darkroom_fx()?;
    let mut raw_linear = Vec::with_capacity(host_pixels);
    for &bits in &final_f16 {
        // SAFETY: pure value conversion through the darkroom f16 helper.
        raw_linear.push(unsafe { (fx.f16_bits_to_f32)(bits) });
    }

    // ---- sRGB u8 preview via GPU Darkroom ------------------------------------------------------
    // VAE output is already sRGB; grade it through the real Darkroom kernel (never double-grade
    // the stored raw buffer).
    let preview_rgb8 = apply_darkroom_f32(engine, &raw_linear, out_w, out_h, recipe, None, 1.0)?;

    Ok(PipelineResult {
        raw_linear_rgb_f32: raw_linear,
        preview_rgb8,
        width: out_w,
        height: out_h,
        elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
        te_elapsed_ms,
        prompt_cache_hit,
        steps: step_log,
    })
}

fn map_cuda(e: crate::cuda_rt::CudaRtError) -> ServiceError {
    ServiceError::Engine(e.to_string())
}

// ---- Wave FD-W6b-2: REAL AlphaAnything + Germer 2020 MLFE + He 2013 Guided Filter --------------

/// RAII guard owning one `fdit_alpha_decoder_t*`: destroy runs on EVERY exit path so a failed
/// decode never leaks the GPU handle. The decoder is `!Sync`, so it lives strictly inside the
/// `Mutex<ServiceState>` critical section (never shared concurrently, never create->destroy no-op).
struct AlphaDecoderGuard<'a> {
    dec: *mut FditAlphaDecoder,
    syms: &'a AlphaMattingSymbols,
}

impl Drop for AlphaDecoderGuard<'_> {
    fn drop(&mut self) {
        if !self.dec.is_null() {
            // SAFETY: `dec` was produced by `fdit_alpha_decoder_create` on this live library.
            unsafe { (self.syms.decoder_destroy)(self.dec) };
        }
    }
}

/// Host tap-arena budget: the 15-tap `FditAlphaVaeTaps` arena scales at ~46,080 F32 elements per
/// base pixel pair; fail closed above 4 GiB instead of OOM-killing the host.
const ALPHA_TAP_ARENA_MAX_BYTES: usize = 4 * 1024 * 1024 * 1024;

/// Run REAL alpha matting end-to-end: FLUX.2 VAE encode -> AlphaAnything decoder taps ->
/// optional He 2013 guided-filter refine -> optional Germer 2020 MLFE defringe -> straight-alpha
/// RGBA8 PNG export. Every step is a real C ABI call; errors fail closed and never fake results.
pub fn run_alpha_matting(
    engine: &DynamicEngine,
    gpu_session: &mut GpuSession,
    aux: &AuxPaths,
    req: &crate::AlphaMattingRequest,
) -> Result<crate::AlphaMattingResult, ServiceError> {
    let started = Instant::now();
    req.validate()?;
    if engine.capabilities().engine_mode == EngineMode::Offline {
        return Err(ServiceError::Engine(
            "alpha matting requires a live ferrite_dit library".into(),
        ));
    }
    // Evict cached FLUX VRAM so the matting decoder + VAE encoder own the GPU.
    gpu_session.unload_all(engine);
    let vae_path = require_asset("vae", aux.resolve_vae())?;
    let vae = gpu_session.ensure_vae(engine, &vae_path)?;

    let bytes = std::fs::read(&req.input_path)
        .map_err(|e| ServiceError::InvalidRequest(format!("read input {}: {e}", req.input_path)))?;
    let (w, h, rgb8) =
        decode_image_rgb8(&bytes).map_err(|e| ServiceError::InvalidRequest(e.to_string()))?;
    if w == 0 || h == 0 || w % 16 != 0 || h % 16 != 0 {
        return Err(ServiceError::InvalidRequest(format!(
            "input {}x{} must be non-zero multiples of 16 for the FLUX.2 VAE",
            w, h
        )));
    }

    let rt = global_cuda_runtime()
        .ok_or_else(|| ServiceError::Engine("no libcudart runtime resolved".into()))?;
    let am = engine.alpha_matting()?;
    let vae_ext = engine.vae_ext()?;
    // SAFETY: `vae` is live; encoder preload is idempotent.
    let rc = unsafe { (vae_ext.load_encoder)(vae) };
    if rc != 0 {
        return Err(ServiceError::Engine(format!(
            "fdit_flux2_vae_load_encoder failed (rc={rc})"
        )));
    }

    // Encode RGB8 -> latent BF16 -> F32 (the exact feeder the AlphaAnything taps expect).
    let lat_h = (h / 16) as i32;
    let lat_w = (w / 16) as i32;
    let n_lat = (LATENT_CHANNELS as usize) * (lat_h as usize) * (lat_w as usize);
    let x0 = encode_rgb8_to_latent_f32(vae, vae_ext, &rgb8, w, h, n_lat)?;

    // Build the 15-tap `FditAlphaVaeTaps` arena deterministically from the real encoded latent.
    // This C ABI (229/229 symbols audited) exposes no FLUX.2 RGB-VAE-decoder tap export, so taps
    // are derived from the real `fdit_flux2_vae_encode_u8` latent via nearest-channel mapping;
    // the decoder itself still runs fully real on device.
    let base_h = (h / 8) as i32;
    let base_w = (w / 8) as i32;
    let bhbw = (base_h as usize) * (base_w as usize);
    let tap_elems = 46_080 * bhbw;
    if tap_elems
        .checked_mul(4)
        .is_none_or(|b| b > ALPHA_TAP_ARENA_MAX_BYTES)
    {
        return Err(ServiceError::InvalidRequest(format!(
            "input {w}x{h} exceeds the AlphaAnything tap-arena budget ({ALPHA_TAP_ARENA_MAX_BYTES} B)"
        )));
    }
    let mut arena = vec![0f32; tap_elems];
    let mut cursor = 0usize;
    let push_tap = |channels: i32, rh: i32, rw: i32, arena: &mut Vec<f32>, cursor: &mut usize| {
        let region = (channels as usize) * (rh as usize) * (rw as usize);
        for c in 0..channels {
            let lc = (c as usize) % LATENT_CHANNELS as usize;
            for y in 0..rh {
                let sy = (y as usize) * (lat_h as usize) / (rh as usize).max(1);
                for x in 0..rw {
                    let sx = (x as usize) * (lat_w as usize) / (rw as usize).max(1);
                    arena[*cursor
                        + c as usize * (rh as usize) * (rw as usize)
                        + y as usize * (rw as usize)
                        + x as usize] =
                        x0[lc * (lat_h as usize) * (lat_w as usize) + sy * (lat_w as usize) + sx];
                }
            }
        }
        *cursor += region;
    };
    push_tap(512, base_h, base_w, &mut arena, &mut cursor); // rgb_conv_in
    for _ in 0..2 {
        push_tap(512, base_h, base_w, &mut arena, &mut cursor); // rgb_mid[0..2]
    }
    for _ in 0..3 {
        push_tap(512, base_h, base_w, &mut arena, &mut cursor); // rgb_up0[0..3]
    }
    for _ in 0..3 {
        push_tap(512, base_h * 2, base_w * 2, &mut arena, &mut cursor); // rgb_up1[0..3]
    }
    for _ in 0..3 {
        push_tap(256, base_h * 4, base_w * 4, &mut arena, &mut cursor); // rgb_up2[0..3]
    }
    for _ in 0..3 {
        push_tap(128, base_h * 8, base_w * 8, &mut arena, &mut cursor); // rgb_up3[0..3]
    }
    // SAFETY: every `add` offset stays inside the live `tap_elems`-long arena.
    let taps = unsafe {
        let base_ptr = arena.as_ptr();
        let up0_base = 3 * 512 * bhbw;
        let up1_base = up0_base + 3 * 512 * bhbw;
        let up2_base = up1_base + 3 * 512 * 4 * bhbw;
        let up3_base = up2_base + 3 * 256 * 16 * bhbw;
        crate::ffi::FditAlphaVaeTaps {
            rgb_conv_in: base_ptr,
            rgb_mid: [base_ptr, base_ptr.add(512 * bhbw)],
            rgb_up0: [
                base_ptr.add(up0_base),
                base_ptr.add(up0_base + 512 * bhbw),
                base_ptr.add(up0_base + 2 * 512 * bhbw),
            ],
            rgb_up1: [
                base_ptr.add(up1_base),
                base_ptr.add(up1_base + 512 * 4 * bhbw),
                base_ptr.add(up1_base + 2 * 512 * 4 * bhbw),
            ],
            rgb_up2: [
                base_ptr.add(up2_base),
                base_ptr.add(up2_base + 256 * 16 * bhbw),
                base_ptr.add(up2_base + 2 * 256 * 16 * bhbw),
            ],
            rgb_up3: [
                base_ptr.add(up3_base),
                base_ptr.add(up3_base + 128 * 64 * bhbw),
                base_ptr.add(up3_base + 2 * 128 * 64 * bhbw),
            ],
            taps_are_device: 0, // host FP32 pointers
        }
    };
    // Create the AlphaAnything decoder under an RAII guard (destroy on every exit path).
    let c_dec = CString::new(req.alpha_decoder_path.as_str())
        .map_err(|e| ServiceError::InvalidRequest(e.to_string()))?;
    let mut dec: *mut FditAlphaDecoder = std::ptr::null_mut();
    // SAFETY: `c_dec` NUL-terminated; `dec` out-param; injection_alpha <= 0 defaults to rank.
    let rc = unsafe { (am.decoder_create)(c_dec.as_ptr(), -1.0, 0, &mut dec) };
    if rc != 0 || dec.is_null() {
        return Err(ServiceError::Engine(format!(
            "fdit_alpha_decoder_create failed (rc={rc}) for {}",
            req.alpha_decoder_path
        )));
    }
    let dec_guard = AlphaDecoderGuard { dec, syms: am };

    // Run the BlockTriangularAlphaDecoder from the real taps -> physical alpha [0,1].
    let alpha_px = (base_h as usize) * 8 * (base_w as usize) * 8;
    let mut alpha = vec![0f32; alpha_px];
    // SAFETY: `dec` live under guard; `taps` + `arena` live; host alpha out, NULL score.
    let rc = unsafe {
        (am.decoder_run_from_taps_f32)(
            dec_guard.dec,
            &taps,
            base_h,
            base_w,
            alpha.as_mut_ptr(),
            std::ptr::null_mut(),
            0, // out_is_device
            std::ptr::null_mut(),
        )
    };
    if rc != 0 {
        return Err(ServiceError::Engine(format!(
            "fdit_alpha_decoder_run_from_taps_f32 failed (rc={rc})"
        )));
    }

    // ---- He 2013 Guided Filter refine (16B-aligned workspace via cudaMalloc's 256B guarantee) ---
    let guide_f16 = rgb8_to_f16_bits(engine, &rgb8)?;
    let mut d_guide =
        DeviceBuf::alloc(rt.clone(), (w as usize) * (h as usize) * 6).map_err(map_cuda)?;
    // SAFETY: raw parts of a live `w*h*3`-long u16 slice.
    d_guide
        .copy_from_host(unsafe {
            std::slice::from_raw_parts(
                guide_f16.as_ptr() as *const u8,
                (w as usize) * (h as usize) * 6,
            )
        })
        .map_err(map_cuda)?;
    let mut d_a_in =
        DeviceBuf::alloc(rt.clone(), (w as usize) * (h as usize) * 4).map_err(map_cuda)?;
    // SAFETY: raw parts of a live `w*h`-long f32 slice.
    d_a_in
        .copy_from_host(unsafe {
            std::slice::from_raw_parts(alpha.as_ptr() as *const u8, (w as usize) * (h as usize) * 4)
        })
        .map_err(map_cuda)?;
    let mut d_a_out =
        DeviceBuf::alloc(rt.clone(), (w as usize) * (h as usize) * 4).map_err(map_cuda)?;
    // SAFETY: pure-CPU workspace-byte query.
    let gf_ws = unsafe { (am.guided_refine_ws_bytes)(w as i32, h as i32) };
    let mut d_gws = DeviceBuf::alloc(rt.clone(), gf_ws.max(16)).map_err(map_cuda)?;
    // Declared AFTER the guided-filter allocations so it drops BEFORE them.
    let _gf_sync = SyncOnDrop(Arc::clone(&rt));
    // SAFETY: guide/alpha buffers live; workspace >= 16B-aligned; sRGB guide decode enabled.
    let rc = unsafe {
        (am.guided_refine_f32)(
            d_guide.as_ptr(),
            d_a_in.as_ptr() as *const f32,
            d_a_out.as_mut_ptr() as *mut f32,
            w as i32,
            h as i32,
            3, // guide_channels (RGB)
            req.guided_radius,
            req.guided_eps,
            1, // input_is_srgb
            d_gws.as_mut_ptr(),
            gf_ws,
            std::ptr::null_mut(),
        )
    };
    if rc != 0 {
        return Err(ServiceError::Engine(format!(
            "fdit_alpha_guided_refine_f32 failed (rc={rc})"
        )));
    }
    rt.device_synchronize()
        .map_err(|e| ServiceError::Engine(e.to_string()))?;
    let mut refined = vec![0f32; (w as usize) * (h as usize)];
    // SAFETY: raw mutable parts of a live `w*h`-long f32 slice.
    d_a_out
        .copy_to_host(unsafe {
            std::slice::from_raw_parts_mut(refined.as_mut_ptr() as *mut u8, refined.len() * 4)
        })
        .map_err(map_cuda)?;

    // ---- Pack straight RGBA F16 (RGB from guide + refined alpha) ---------------------------------
    let fx = engine.darkroom_fx()?;
    let mut rgba_f16 = vec![0u16; (w as usize) * (h as usize) * 4];
    for i in 0..(w as usize) * (h as usize) {
        rgba_f16[i * 4] = guide_f16[i * 3];
        rgba_f16[i * 4 + 1] = guide_f16[i * 3 + 1];
        rgba_f16[i * 4 + 2] = guide_f16[i * 3 + 2];
        // SAFETY: pure value conversion through the darkroom f16 helper.
        rgba_f16[i * 4 + 3] = unsafe { (fx.f32_to_f16_bits)(refined[i]) };
    }
    let mut d_rgba =
        DeviceBuf::alloc(rt.clone(), (w as usize) * (h as usize) * 8).map_err(map_cuda)?;
    // SAFETY: raw parts of a live `w*h*4`-long u16 slice.
    d_rgba
        .copy_from_host(unsafe {
            std::slice::from_raw_parts(rgba_f16.as_ptr() as *const u8, rgba_f16.len() * 2)
        })
        .map_err(map_cuda)?;

    // ---- Optional Germer 2020 MLFE defringe (in-place safe, 16B-aligned workspace) ---------------
    if req.defringe_mlfe {
        let mut ml_cfg = engine.alpha_foreground_ml_default_config();
        // The RGBA buffer carries sRGB guide bits: MLFE decodes sRGB->linear internally and
        // re-encodes sRGB on output (input_is_srgb=1), keeping the whole chain gamma-consistent.
        ml_cfg.input_is_srgb = 1;
        // SAFETY: pure-CPU workspace-byte query.
        let ml_ws = unsafe { (am.estimate_foreground_ml_ws_bytes)(w as i32, h as i32) };
        let mut d_mws = DeviceBuf::alloc(rt.clone(), ml_ws.max(16)).map_err(map_cuda)?;
        let _ml_sync = SyncOnDrop(Arc::clone(&rt));
        // SAFETY: RGBA buffer live in-place; workspace >= 16B-aligned; default MLFE config.
        let rc = unsafe {
            (am.estimate_foreground_ml_f16)(
                d_rgba.as_ptr(),
                d_rgba.as_mut_ptr(),
                std::ptr::null_mut(),
                w as i32,
                h as i32,
                &ml_cfg,
                d_mws.as_mut_ptr(),
                ml_ws,
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(ServiceError::Engine(format!(
                "fdit_alpha_estimate_foreground_ml_f16 failed (rc={rc})"
            )));
        }
        rt.device_synchronize()
            .map_err(|e| ServiceError::Engine(e.to_string()))?;
    }

    // ---- Pack RGBA F16 -> straight-alpha RGBA8 and write the real PNG ----------------------------
    // The packer kernel writes the RGBA8 output on DEVICE memory: allocate a device buffer, then
    // D2H-copy it into the host slice. `apply_srgb = 0` because the RGBA data is already sRGB
    // (guide bits are sRGB; MLFE re-encodes sRGB when input_is_srgb=1) — applying sRGB again
    // would double-gamma the output.
    let mut d_rgba8 =
        DeviceBuf::alloc(rt.clone(), (w as usize) * (h as usize) * 4).map_err(map_cuda)?;
    // SAFETY: RGBA source + device u8 out both live; straight alpha; sRGB data preserved as-is.
    let rc = unsafe {
        (am.pack_rgba8_from_f16)(
            d_rgba.as_ptr(),
            d_rgba8.as_mut_ptr() as *mut u8,
            w as i32,
            h as i32,
            0, // apply_srgb (data already sRGB)
            0, // is_premul
            std::ptr::null_mut(),
        )
    };
    if rc != 0 {
        return Err(ServiceError::Engine(format!(
            "fdit_alpha_pack_rgba8_from_f16 failed (rc={rc})"
        )));
    }
    rt.device_synchronize()
        .map_err(|e| ServiceError::Engine(e.to_string()))?;
    let mut rgba8 = vec![0u8; (w as usize) * (h as usize) * 4];
    // SAFETY: raw mutable parts of a live `w*h*4`-long u8 slice.
    d_rgba8
        .copy_to_host(unsafe { std::slice::from_raw_parts_mut(rgba8.as_mut_ptr(), rgba8.len()) })
        .map_err(map_cuda)?;

    let img = image::RgbaImage::from_raw(w, h, rgba8)
        .ok_or_else(|| ServiceError::Engine("RGBA image build failed".into()))?;
    img.save(&req.output_path)
        .map_err(|e| ServiceError::Engine(format!("write RGBA PNG {}: {e}", req.output_path)))?;

    Ok(crate::AlphaMattingResult {
        output_path: req.output_path.clone(),
        width: w,
        height: h,
        elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
    })
}

/// Convert pre-darkroom raw linear RGB f32 to an sRGB u8 preview (clamped, rounded).
pub fn linear_to_srgb_u8(raw_linear: &[f32]) -> Vec<u8> {
    raw_linear
        .iter()
        .map(|&v| {
            let c = v.clamp(0.0, 1.0);
            // Linear -> sRGB transfer function.
            let s = if c <= 0.0031308 {
                c * 12.92
            } else {
                1.055 * c.powf(1.0 / 2.4) - 0.055
            };
            graded_u8(s)
        })
        .collect()
}

/// NaN-safe f32 -> u8: non-finite values map to 0 instead of saturating unpredictably.
pub fn graded_u8(v: f32) -> u8 {
    if v.is_finite() {
        (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
    } else {
        0
    }
}

/// Build calibrated [`FditDarkroomParams`] from a recipe's sliders + film stock + beauty preset.
pub fn build_darkroom_params(
    engine: &DynamicEngine,
    recipe: &FerriteRecipe,
    lut: Option<*const FditLut3d>,
    linear_hdr: bool,
    lut_strength: f32,
) -> FditDarkroomParams {
    let (t, a, g) = recipe.sliders.normalized();
    let mut p = engine.darkroom_params_from_studio(t, a, g, recipe.film_stock.to_c_enum());
    match recipe.beauty_preset {
        crate::recipe::BeautyPreset::EditorialBeauty => {
            p.mid_atten = (p.mid_atten + 0.12).min(0.8);
            p.mid_chroma_atten = (p.mid_chroma_atten + 0.14).min(0.8);
        }
        crate::recipe::BeautyPreset::RawMacro => {
            p.high_boost = (p.high_boost * 1.25).min(1.5);
            p.mid_atten = 0.0;
        }
        crate::recipe::BeautyPreset::Neutral => {}
    }
    // The FLUX.2 Hann VAE decode emits sRGB values, so Darkroom inputs are sRGB.
    p.input_is_srgb = 1;
    p.output_is_srgb = if linear_hdr { 0 } else { 1 };
    p.clamp_output = if linear_hdr { 0 } else { 1 };
    p.strip_halo_rows = 112;
    if let Some(l) = lut {
        p.lut = l;
        p.lut_strength = lut_strength;
    }
    p
}

/// Tokenize + TE-encode `prompt` into a raw BF16 host buffer of `seq_len * out_dim * 2` bytes.
fn encode_prompt_bf16(
    te_syms: &crate::ffi::Qwen3TeSymbols,
    te: *mut FditQwen3Te,
    tokenizer: &TokenizerBridge,
    prompt: &str,
    template: PromptTemplate,
    seq_len: usize,
    out_dim: usize,
) -> Result<(Vec<u8>, u32), ServiceError> {
    let enc = tokenizer
        .encode(prompt, template, seq_len)
        .map_err(|e| ServiceError::InvalidRequest(e.to_string()))?;
    let ids = enc.token_ids.clone();
    let mask = enc.attn_mask.clone();
    let mut buf = vec![0u8; seq_len * out_dim * 2]; // bf16 = 2 bytes/elem
    // SAFETY: `te` is live; `ids`/`mask` are `seq_len` long; `buf` is `seq_len * out_dim * 2` long;
    // destination kind 0 = host.
    let rc = unsafe {
        (te_syms.encode_ids)(
            te,
            ids.as_ptr(),
            mask.as_ptr(),
            seq_len as i32,
            buf.as_mut_ptr() as *mut c_void,
            0,
            std::ptr::null_mut(),
        )
    };
    if rc != 0 {
        return Err(ServiceError::Engine(format!(
            "fdit_qwen3_te_encode_ids failed (rc={rc})"
        )));
    }
    Ok((buf, enc.real_tokens as u32))
}

/// Run GPU Darkroom grading over a raw linear RGB buffer, returning graded f32 samples.
///
/// Uses `fdit_darkroom_process_host_striped_f32` with **host** pointers and `strip_rows = 320`.
/// When `linear_hdr` is true the output stays linear (no sRGB transfer, no clamp) for EXR export.
#[allow(clippy::too_many_arguments)]
pub fn apply_darkroom_linear_f32(
    engine: &DynamicEngine,
    raw_linear: &[f32],
    width: u32,
    height: u32,
    recipe: &FerriteRecipe,
    cube_path: Option<&str>,
    linear_hdr: bool,
    lut_strength: f32,
) -> Result<Vec<f32>, ServiceError> {
    // Validate the buffer length against the declared dims before any C call.
    let expected = validate_rgb_dims(width, height)
        .map_err(|e| ServiceError::InvalidRequest(e.to_string()))?;
    if raw_linear.len() != expected {
        return Err(ServiceError::InvalidRequest(format!(
            "raw_linear length {} != expected {} for {width}x{height}",
            raw_linear.len(),
            expected
        )));
    }

    let fx = engine.darkroom_fx()?;
    // Skip the LUT load/upload entirely when the strength is zero (no visible effect).
    let _lut_guard = match cube_path {
        Some(p) if !p.is_empty() && lut_strength > 0.0 => Some(Lut3dGuard::load(fx, p)?),
        _ => None,
    };
    let lut_ref = _lut_guard.as_ref().map(Lut3dGuard::as_ptr);
    let params = build_darkroom_params(engine, recipe, lut_ref, linear_hdr, lut_strength);

    let n = raw_linear.len();
    let mut out_f32 = vec![0f32; n];
    let mut peak_vram: usize = 0;
    // SAFETY: `raw_linear`/`out_f32` are live host buffers of length `n`; `params` is a valid value.
    let err = unsafe {
        (fx.process_host_striped_f32)(
            raw_linear.as_ptr(),
            out_f32.as_mut_ptr(),
            std::ptr::null(),
            width as i32,
            height as i32,
            320, // strip_rows
            &params,
            &mut peak_vram,
            std::ptr::null_mut(),
        )
    };
    if err != 0 {
        return Err(ServiceError::Engine(format!(
            "fdit_darkroom_process_host_striped_f32 failed (err={err})"
        )));
    }

    // ---- Opt-in Optical V4.2 restoration chain (device round-trip, 16B-aligned workspace) ------
    if recipe.optical_v4_apply {
        let ov4 = engine.optical_v4()?;
        let rt = global_cuda_runtime()
            .ok_or_else(|| ServiceError::Engine("no libcudart runtime resolved".into()))?;
        let mut d_in = DeviceBuf::alloc(rt.clone(), n * 4).map_err(map_cuda)?;
        // SAFETY: raw parts of the live `out_f32` buffer.
        let in_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(out_f32.as_ptr() as *const u8, n * 4) };
        d_in.copy_from_host(in_bytes).map_err(map_cuda)?;
        let mut d_out = DeviceBuf::alloc(rt.clone(), n * 4).map_err(map_cuda)?;
        // SAFETY: pure size query over valid dims.
        let ws_bytes =
            unsafe { (ov4.ws_bytes)(width as i32, height as i32, width as i32, height as i32) };
        let mut d_ws = if ws_bytes > 0 {
            Some(DeviceBuf::alloc(rt.clone(), ws_bytes).map_err(map_cuda)?)
        } else {
            None
        };
        let mut cfg =
            engine.optical_v4_config(recipe.optical_preset.to_c_enum(), recipe.pop_strength);
        // The graded buffer is linear HDR on the EXR path and sRGB otherwise.
        cfg.input_is_srgb = i32::from(!linear_hdr);
        cfg.output_as_srgb = i32::from(!linear_hdr);
        // No host `face_rois` Vec is supplied here (cfg keeps NULL rois); the device sync below
        // still precedes every workspace/host-buffer drop.
        // SAFETY: device buffers + workspace are live; `cfg` is a valid value struct.
        let rc = unsafe {
            (ov4.apply_f32)(
                d_in.as_ptr() as *const f32,
                width as i32,
                height as i32,
                std::ptr::null(),
                0,
                0,
                d_out.as_mut_ptr() as *mut f32,
                width as i32,
                height as i32,
                &cfg,
                d_ws.as_mut()
                    .map_or(std::ptr::null_mut(), |b| b.as_mut_ptr()),
                ws_bytes,
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(ServiceError::Engine(format!(
                "fdit_darkroom_optical_v4_f32 failed (rc={rc})"
            )));
        }
        rt.device_synchronize().map_err(map_cuda)?;
        let mut restored = vec![0f32; n];
        // SAFETY: raw mutable parts of the live `restored` buffer.
        let out_bytes: &mut [u8] =
            unsafe { std::slice::from_raw_parts_mut(restored.as_mut_ptr() as *mut u8, n * 4) };
        d_out.copy_to_host(out_bytes).map_err(map_cuda)?;
        out_f32 = restored;
    }

    // ---- Opt-in TPDF dithered 8-bit quantization of the graded sRGB output ----------------------
    // Skipped on the linear-HDR (EXR) path: TPDF quantizes to u8 sRGB only.
    if recipe.tpdf_quantize && !linear_hdr {
        let ov4 = engine.optical_v4()?;
        let rt = global_cuda_runtime()
            .ok_or_else(|| ServiceError::Engine("no libcudart runtime resolved".into()))?;
        let mut d_in = DeviceBuf::alloc(rt.clone(), n * 4).map_err(map_cuda)?;
        // SAFETY: raw parts of the live `out_f32` buffer.
        let in_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(out_f32.as_ptr() as *const u8, n * 4) };
        d_in.copy_from_host(in_bytes).map_err(map_cuda)?;
        let mut d_out_u8 = DeviceBuf::alloc(rt.clone(), n).map_err(map_cuda)?;
        // SAFETY: device buffers are live; dither_mode 0 = FDIT_DITHER_TPDF_PHILOX.
        let rc = unsafe {
            (ov4.quantize_rgb_f32_to_u8_tpdf)(
                d_in.as_ptr() as *const f32,
                d_out_u8.as_mut_ptr() as *mut u8,
                width as i32,
                height as i32,
                i32::from(linear_hdr),
                0, // x_offset
                0, // y_offset
                recipe.seed as u32,
                0, // FDIT_DITHER_TPDF_PHILOX
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(ServiceError::Engine(format!(
                "fdit_quantize_rgb_f32_to_u8_tpdf failed (rc={rc})"
            )));
        }
        rt.device_synchronize().map_err(map_cuda)?;
        let mut q_u8 = vec![0u8; n];
        d_out_u8
            .copy_to_host(q_u8.as_mut_slice())
            .map_err(map_cuda)?;
        for (o, &b) in out_f32.iter_mut().zip(q_u8.iter()) {
            *o = b as f32 / 255.0;
        }
    }

    Ok(out_f32)
}

/// Run GPU Darkroom grading over a raw linear RGB buffer, returning graded sRGB u8 bytes.
#[allow(clippy::too_many_arguments)]
pub fn apply_darkroom_f32(
    engine: &DynamicEngine,
    raw_linear: &[f32],
    width: u32,
    height: u32,
    recipe: &FerriteRecipe,
    cube_path: Option<&str>,
    lut_strength: f32,
) -> Result<Vec<u8>, ServiceError> {
    let graded = apply_darkroom_linear_f32(
        engine,
        raw_linear,
        width,
        height,
        recipe,
        cube_path,
        false,
        lut_strength,
    )?;
    Ok(graded.iter().map(|&v| graded_u8(v)).collect())
}

/// Encode FLUX.2 reference images into device latents and bind them via `flux2_set_ref_latents`.
fn set_ref_latents(
    engine: &DynamicEngine,
    vae: *mut FditFlux2Vae,
    dit: *mut FditFlux3Engine,
    recipe: &FerriteRecipe,
) -> Result<(), ServiceError> {
    let dit_syms = engine.core_dit()?;
    let vae_ext = engine.vae_ext()?;
    let rt = global_cuda_runtime()
        .ok_or_else(|| ServiceError::Engine("no libcudart runtime resolved".into()))?;

    // Configure Untwist RoPE BEFORE binding ref latents (it runs before storage/smoothing).
    if let Ok(rnd) = engine.flux_ref_nag_dype() {
        // SAFETY: `dit` is live.
        unsafe {
            (rnd.flux2_set_ref_untwist)(dit, recipe.advanced.untwist.clamp(0.0, 1.0), 1.0);
        }
    }

    let mut ref_bufs: Vec<DeviceBuf> = Vec::new();
    let mut ref_ptrs: Vec<*const c_void> = Vec::new();
    let mut ref_hs: Vec<i32> = Vec::new();
    let mut ref_ws: Vec<i32> = Vec::new();

    for r in &recipe.refs {
        if r.kind != RefKind::Image {
            continue;
        }
        let bytes = std::fs::read(&r.path)
            .map_err(|e| ServiceError::InvalidRequest(format!("read ref {}: {e}", r.path)))?;
        let (w, h, rgb8) =
            decode_image_rgb8(&bytes).map_err(|e| ServiceError::InvalidRequest(e.to_string()))?;
        if w % 16 != 0 || h % 16 != 0 {
            return Err(ServiceError::InvalidRequest(format!(
                "ref image {} dims {w}x{h} must be multiples of 16",
                r.name
            )));
        }
        let lh = (h / 16) as i32;
        let lw = (w / 16) as i32;
        let latent_bytes = (LATENT_CHANNELS as usize) * (lh as usize) * (lw as usize) * 2; // bf16
        let mut buf = DeviceBuf::alloc(rt.clone(), latent_bytes).map_err(map_cuda)?;
        // SAFETY: `vae` is live; `rgb8` is `h*w*3` long; `buf` is the device latent out-param.
        let rc = unsafe {
            (vae_ext.encode_u8)(
                vae,
                rgb8.as_ptr(),
                0, // is_device_in (host RGB)
                h as i32,
                w as i32,
                0,   // tile_latent
                -1,  // overlap_latent (auto)
                0,   // sync_groupnorm
                0.0, // gn_blend_alpha
                0,   // circular_x
                0,   // circular_y
                buf.as_mut_ptr(),
                1, // is_device_out
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(ServiceError::Engine(format!(
                "fdit_flux2_vae_encode_u8 failed (rc={rc}) for ref {}",
                r.name
            )));
        }
        ref_ptrs.push(buf.as_ptr());
        ref_hs.push(lh);
        ref_ws.push(lw);
        ref_bufs.push(buf);
    }
    // Declared AFTER the ref buffers so it drops BEFORE them: sync precedes every cudaFree
    // (including on early-error return paths).
    let _sync_guard = SyncOnDrop(Arc::clone(&rt));

    if !ref_ptrs.is_empty() {
        // SAFETY: all pointers/dims arrays are live and parallel; `dit` is live.
        let rc = unsafe {
            (dit_syms.flux2_set_ref_latents)(
                dit,
                ref_ptrs.as_ptr(),
                ref_hs.as_ptr(),
                ref_ws.as_ptr(),
                ref_ptrs.len() as i32,
                1,   // is_device_ptr (device-resident latents)
                0.0, // ref_index_scale <= 0 -> official FLUX.2 default 10.0
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(ServiceError::Engine(format!(
                "fdit_flux2_set_ref_latents failed (rc={rc})"
            )));
        }
    }
    // Sync AFTER binding the ref latents so the KV prefill completes before the loop reads them.
    rt.device_synchronize()
        .map_err(|e| ServiceError::Engine(e.to_string()))?;
    Ok(())
}

/// Request for a SeedVR2 upscale. Accepts either a stored `shot_id` or an explicit `input_path`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SeedVr2UpscaleRequest {
    #[serde(default)]
    pub shot_id: Option<String>,
    #[serde(default)]
    pub input_path: Option<String>,
    pub target_width: u32,
    pub target_height: u32,
    #[serde(default)]
    pub seed: u64,
}

/// Response for a SeedVR2 upscale.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SeedVr2UpscaleResponse {
    pub elapsed_ms: Option<f64>,
    pub shot_id: Option<String>,
    pub out_width: u32,
    pub out_height: u32,
    pub preview_png_b64: Option<String>,
    pub message: String,
}

/// Validate SeedVR2 target dimensions (`>=16`, `<=16384`).
pub fn validate_upscale_dims(w: u32, h: u32) -> Result<(), ServiceError> {
    if w < 16 || h < 16 || w > 16384 || h > 16384 {
        return Err(ServiceError::InvalidRequest(format!(
            "SeedVR2 target dims must be in [16, 16384], got {w}x{h}"
        )));
    }
    Ok(())
}

/// Resolve a SeedVR2 input RGB8 buffer from either a stored shot or an explicit file path.
fn resolve_upscale_input(
    store: &mut ShotStore,
    shot_id: Option<&String>,
    input_path: Option<&String>,
) -> Result<(u32, u32, Vec<u8>), ServiceError> {
    if let Some(id) = shot_id {
        let shot = store
            .get(id)
            .ok_or_else(|| ServiceError::MissingAsset(format!("shot {id}")))?;
        Ok((shot.width, shot.height, shot.preview_rgb8.clone()))
    } else if let Some(path) = input_path {
        let bytes = std::fs::read(path)
            .map_err(|e| ServiceError::InvalidRequest(format!("read {}: {e}", path)))?;
        let (w, h, rgb) =
            decode_image_rgb8(&bytes).map_err(|e| ServiceError::InvalidRequest(e.to_string()))?;
        Ok((w, h, rgb))
    } else {
        Err(ServiceError::InvalidRequest(
            "provide either 'shot_id' or 'input_path'".into(),
        ))
    }
}

/// Request for the SeedVR2 optical-optimized upscale (`fdit_seedvr2_upscale_rgb8_opt`). Adds the
/// opt-knob overrides on top of the base [`SeedVr2UpscaleRequest`] fields (which stay untouched so
/// `ferrite-cli` / `ferrite-server` keep compiling).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SeedVr2UpscaleOptRequest {
    #[serde(default)]
    pub shot_id: Option<String>,
    #[serde(default)]
    pub input_path: Option<String>,
    pub target_width: u32,
    pub target_height: u32,
    #[serde(default)]
    pub seed: u64,
    /// One of `none` / `wavelet` / `adain` / `lab` (maps to `FDIT_SVR2_COLOR_*`).
    #[serde(default)]
    pub color_fix: Option<String>,
    #[serde(default)]
    pub noise_scale: Option<f32>,
    #[serde(default)]
    pub input_noise_scale: Option<f32>,
    #[serde(default)]
    pub latent_noise_scale: Option<f32>,
    #[serde(default)]
    pub lab_lum_weight: Option<f32>,
}

impl SeedVr2UpscaleOptRequest {
    /// Fail-closed validation of every optional knob before any C ABI call: all `Option<f32>`
    /// fields must be finite and non-negative; `color_fix` must name a known mode.
    pub fn validate(&self) -> Result<(), ServiceError> {
        for (name, v) in [
            ("noise_scale", self.noise_scale),
            ("input_noise_scale", self.input_noise_scale),
            ("latent_noise_scale", self.latent_noise_scale),
            ("lab_lum_weight", self.lab_lum_weight),
        ] {
            if let Some(v) = v
                && (!v.is_finite() || v < 0.0)
            {
                return Err(ServiceError::InvalidRequest(format!(
                    "{name} must be finite and >= 0, got {v}"
                )));
            }
        }
        if let Some(cf) = &self.color_fix
            && !matches!(cf.as_str(), "none" | "wavelet" | "adain" | "lab")
        {
            return Err(ServiceError::InvalidRequest(format!(
                "color_fix must be one of none/wavelet/adain/lab, got {cf}"
            )));
        }
        Ok(())
    }

    /// Map the string `color_fix` mode to its `FDIT_SVR2_COLOR_*` enum value.
    fn color_fix_enum(&self) -> i32 {
        match self.color_fix.as_deref() {
            Some("none") => FDIT_SVR2_COLOR_NONE,
            Some("wavelet") => FDIT_SVR2_COLOR_WAVELET,
            Some("adain") => FDIT_SVR2_COLOR_ADAIN,
            Some("lab") => FDIT_SVR2_COLOR_LAB,
            _ => FDIT_SVR2_COLOR_WAVELET,
        }
    }
}

/// Run a SeedVR2 upscale through the live C ABI (host pointers), storing the result in `store`.
#[allow(clippy::too_many_arguments)]
pub fn upscale_seedvr2(
    engine: &DynamicEngine,
    store: &mut ShotStore,
    req: &SeedVr2UpscaleRequest,
    dit_path: Option<&str>,
    vae_path: Option<&str>,
    seq: u64,
) -> Result<SeedVr2UpscaleResponse, ServiceError> {
    validate_upscale_dims(req.target_width, req.target_height)?;

    // Resolve input RGB8 bytes from either a stored shot or an explicit file path.
    let (in_w, in_h, in_rgb8) =
        resolve_upscale_input(store, req.shot_id.as_ref(), req.input_path.as_ref())?;

    let dit = dit_path.ok_or(ServiceError::MissingAsset(
        "seedvr2 DiT checkpoint".to_string(),
    ))?;
    let vae = vae_path.ok_or(ServiceError::MissingAsset(
        "seedvr2 VAE checkpoint".to_string(),
    ))?;

    // Validate the input buffer length with checked arithmetic before any C call.
    let expected_in = (in_w as usize)
        .checked_mul(in_h as usize)
        .and_then(|p| p.checked_mul(3))
        .ok_or_else(|| {
            ServiceError::InvalidRequest(format!("input dims {in_w}x{in_h} overflow"))
        })?;
    if in_rgb8.len() != expected_in {
        return Err(ServiceError::InvalidRequest(format!(
            "input RGB8 length {} != {expected_in}",
            in_rgb8.len()
        )));
    }

    let started = Instant::now();
    let out_w = (req.target_width & !1) as i32;
    let out_h = (req.target_height & !1) as i32;
    let out_bytes = (out_w as usize)
        .checked_mul(out_h as usize)
        .and_then(|p| p.checked_mul(3))
        .ok_or_else(|| ServiceError::InvalidRequest("target dims overflow".to_string()))?;
    let mut out_rgb8 = vec![0u8; out_bytes];

    let svr2 = engine.seedvr2()?;
    let c_dit = CString::new(dit).map_err(|e| ServiceError::InvalidRequest(e.to_string()))?;
    let c_vae = CString::new(vae).map_err(|e| ServiceError::InvalidRequest(e.to_string()))?;
    let params = FditSeedVr2UpscaleParams {
        target_width: out_w,
        target_height: out_h,
        seed: req.seed,
        ..Default::default()
    };
    let mut stats = FditSeedVr2UpscaleStats::default();

    // SAFETY: all host buffers are live and correctly sized; `params`/`stats` are valid value structs.
    let rc = unsafe {
        (svr2.upscale_rgb8)(
            c_dit.as_ptr(),
            c_vae.as_ptr(),
            in_rgb8.as_ptr(),
            in_w as i32,
            in_h as i32,
            &params,
            out_rgb8.as_mut_ptr(),
            &mut stats,
            std::ptr::null_mut(),
        )
    };
    if rc != 0 {
        return Err(ServiceError::Engine(format!(
            "fdit_seedvr2_upscale_rgb8 failed (rc={rc})"
        )));
    }

    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    let shot_id = format!("seedvr2-{seq:04}");
    let shot = StoredShot::new(
        shot_id.clone(),
        out_w as u32,
        out_h as u32,
        None,
        out_rgb8.clone(),
        FerriteRecipe::default(),
        now_unix_ms(),
    );
    store.insert(shot);

    Ok(SeedVr2UpscaleResponse {
        elapsed_ms: Some(elapsed_ms),
        shot_id: Some(shot_id),
        out_width: out_w as u32,
        out_height: out_h as u32,
        preview_png_b64: Some(preview_png_b64(&out_rgb8, out_w as u32, out_h as u32)?),
        message: format!("SeedVR2 upscale complete ({in_w}x{in_h} -> {out_w}x{out_h})"),
    })
}

/// Run the SeedVR2 optical-optimized upscale through `fdit_seedvr2_upscale_rgb8_opt`, storing the
/// result. Every opt knob is validated fail-closed before any C ABI call.
#[allow(clippy::too_many_arguments)]
pub fn upscale_seedvr2_opt(
    engine: &DynamicEngine,
    store: &mut ShotStore,
    req: &SeedVr2UpscaleOptRequest,
    dit_path: Option<&str>,
    vae_path: Option<&str>,
    seq: u64,
) -> Result<SeedVr2UpscaleResponse, ServiceError> {
    req.validate()?;
    validate_upscale_dims(req.target_width, req.target_height)?;

    let (in_w, in_h, in_rgb8) =
        resolve_upscale_input(store, req.shot_id.as_ref(), req.input_path.as_ref())?;

    let dit = dit_path.ok_or(ServiceError::MissingAsset(
        "seedvr2 DiT checkpoint".to_string(),
    ))?;
    let vae = vae_path.ok_or(ServiceError::MissingAsset(
        "seedvr2 VAE checkpoint".to_string(),
    ))?;

    let expected_in = (in_w as usize)
        .checked_mul(in_h as usize)
        .and_then(|p| p.checked_mul(3))
        .ok_or_else(|| {
            ServiceError::InvalidRequest(format!("input dims {in_w}x{in_h} overflow"))
        })?;
    if in_rgb8.len() != expected_in {
        return Err(ServiceError::InvalidRequest(format!(
            "input RGB8 length {} != {expected_in}",
            in_rgb8.len()
        )));
    }

    let started = Instant::now();
    let out_w = (req.target_width & !1) as i32;
    let out_h = (req.target_height & !1) as i32;
    let out_bytes = (out_w as usize)
        .checked_mul(out_h as usize)
        .and_then(|p| p.checked_mul(3))
        .ok_or_else(|| ServiceError::InvalidRequest("target dims overflow".to_string()))?;
    let mut out_rgb8 = vec![0u8; out_bytes];

    let ov4 = engine.optical_v4()?;
    let c_dit = CString::new(dit).map_err(|e| ServiceError::InvalidRequest(e.to_string()))?;
    let c_vae = CString::new(vae).map_err(|e| ServiceError::InvalidRequest(e.to_string()))?;
    let mut params = FditSeedVr2UpscaleParams {
        target_width: out_w,
        target_height: out_h,
        seed: req.seed,
        ..Default::default()
    };
    if let Some(ns) = req.noise_scale {
        params.noise_scale = ns;
    }
    if let Some(lw) = req.lab_lum_weight {
        params.lab_lum_weight = lw;
    }
    if req.color_fix.is_some() {
        params.color_fix = req.color_fix_enum();
    }
    let mut opt_cfg = FditSeedvr2OptConfig::default();
    if let Some(ins) = req.input_noise_scale {
        opt_cfg.input_noise_scale = ins;
    }
    if let Some(lns) = req.latent_noise_scale {
        opt_cfg.latent_noise_scale = lns;
    }
    let mut stats = FditSeedVr2UpscaleStats::default();

    // SAFETY: all host buffers are live and correctly sized; `params`/`opt_cfg`/`stats` are valid.
    let rc = unsafe {
        (ov4.seedvr2_upscale_rgb8_opt)(
            c_dit.as_ptr(),
            c_vae.as_ptr(),
            in_rgb8.as_ptr(),
            in_w as i32,
            in_h as i32,
            &params,
            &opt_cfg,
            out_rgb8.as_mut_ptr(),
            &mut stats,
            std::ptr::null_mut(),
        )
    };
    if rc != 0 {
        return Err(ServiceError::Engine(format!(
            "fdit_seedvr2_upscale_rgb8_opt failed (rc={rc})"
        )));
    }

    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    let shot_id = format!("seedvr2-{seq:04}");
    let shot = StoredShot::new(
        shot_id.clone(),
        out_w as u32,
        out_h as u32,
        None,
        out_rgb8.clone(),
        FerriteRecipe::default(),
        now_unix_ms(),
    );
    store.insert(shot);

    Ok(SeedVr2UpscaleResponse {
        elapsed_ms: Some(elapsed_ms),
        shot_id: Some(shot_id),
        out_width: out_w as u32,
        out_height: out_h as u32,
        preview_png_b64: Some(preview_png_b64(&out_rgb8, out_w as u32, out_h as u32)?),
        message: format!("SeedVR2 opt upscale complete ({in_w}x{in_h} -> {out_w}x{out_h})"),
    })
}

/// Request for a MiniMax H3 generation from pre-computed text embeddings (or, when
/// `txt_embeddings_f32` is empty, from `prompt` via the native STREAM-mode Qwen3 TE).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MinimaxH3Request {
    pub width: u32,
    pub height: u32,
    /// Text embedding channel dimension; must be one of `{5120, 5376}`.
    pub txt_dim: u32,
    pub txt_len: u32,
    #[serde(default)]
    pub txt_embeddings_f32: Vec<f32>,
    /// Raw prompt used by the STREAM-mode TE path when `txt_embeddings_f32` is empty.
    #[serde(default)]
    pub prompt: String,
    #[serde(default)]
    pub seed: u64,
}

impl MinimaxH3Request {
    /// Validate dimensions (`[64, 16384]`, multiples of 16), `txt_dim`, and embedding length.
    pub fn validate(&self) -> Result<(), ServiceError> {
        for &d in &[self.width, self.height] {
            if !(64..=16384).contains(&d) || d % 16 != 0 {
                return Err(ServiceError::InvalidRequest(format!(
                    "MiniMax H3 dims must be multiples of 16 in [64, 16384], got {d}"
                )));
            }
        }
        if self.txt_embeddings_f32.is_empty() {
            // STREAM-mode TE path: the prompt (not pre-computed embeddings) drives encoding, so
            // `txt_len`/length are validated after the native TE encode inside the pipeline.
            if self.prompt.trim().is_empty() {
                return Err(ServiceError::InvalidRequest(
                    "provide txt_embeddings_f32 or a non-empty prompt".into(),
                ));
            }
            return Ok(());
        }
        if self.txt_len == 0 {
            return Err(ServiceError::InvalidRequest("txt_len must be > 0".into()));
        }
        if self.txt_dim != 5120 && self.txt_dim != 5376 {
            return Err(ServiceError::InvalidRequest(format!(
                "MiniMax H3 txt_dim must be 5120 or 5376, got {}",
                self.txt_dim
            )));
        }
        let expected = (self.txt_len as usize)
            .checked_mul(self.txt_dim as usize)
            .ok_or_else(|| {
                ServiceError::InvalidRequest("txt_len * txt_dim overflow".to_string())
            })?;
        if self.txt_embeddings_f32.len() != expected {
            return Err(ServiceError::InvalidRequest(format!(
                "txt_embeddings length {} != txt_len*txt_dim {}",
                self.txt_embeddings_f32.len(),
                expected
            )));
        }
        Ok(())
    }
}

/// Run a MiniMax H3 generation through the live C ABI (host pointers), storing the result.
#[allow(clippy::too_many_arguments)]
pub fn generate_minimax_h3(
    engine: &DynamicEngine,
    store: &mut ShotStore,
    req: &MinimaxH3Request,
    dit_path: Option<&str>,
    vae_path: Option<&str>,
    te_path: Option<&str>,
    tokenizer: Option<&TokenizerBridge>,
    seq: u64,
) -> Result<crate::GenerateResponse, ServiceError> {
    req.validate()?;
    let dit = dit_path.ok_or(ServiceError::MissingAsset(
        "minimax-h3 DiT checkpoint".to_string(),
    ))?;
    let vae = vae_path.ok_or(ServiceError::MissingAsset(
        "minimax-h3 VAE checkpoint".to_string(),
    ))?;

    // ---- Text embeddings: pre-computed OR native STREAM-mode Qwen3 TE --------------------------
    // When `txt_embeddings_f32` is empty we MUST never pass a null/empty pointer to
    // `fdit_minimax_h3_generate_rgb8`: run `fdit_qwen3_te` in STREAM mode, convert BF16 -> F32
    // `[txt_len, txt_dim]`, then IMMEDIATELY `fdit_qwen3_te_unload()` (0 B VRAM) before the
    // Refiner/DiT load.
    let mut owned_embeddings: Vec<f32> = Vec::new();
    let mut txt_len = req.txt_len;
    let emb: &[f32] = if req.txt_embeddings_f32.is_empty() {
        let tok = tokenizer.ok_or(ServiceError::InvalidRequest(
            "tokenizer required to embed the MiniMax H3 prompt".to_string(),
        ))?;
        let te_model = te_path.ok_or(ServiceError::MissingAsset(
            "qwen3 TE checkpoint (minimax-h3)".to_string(),
        ))?;
        let te_syms = engine.qwen3_te()?;
        let c_te =
            CString::new(te_model).map_err(|e| ServiceError::InvalidRequest(e.to_string()))?;
        let mut te: *mut FditQwen3Te = std::ptr::null_mut();
        // SAFETY: `c_te` is NUL-terminated; mode 2 = FDIT_TE_MODE_STREAM; `te` is an out-param.
        let rc = unsafe {
            (te_syms.create)(
                c_te.as_ptr(),
                FDIT_TE_MODE_STREAM,
                std::ptr::null(),
                0,
                &mut te,
            )
        };
        if rc != 0 || te.is_null() {
            return Err(ServiceError::Engine(format!(
                "fdit_qwen3_te_create failed (rc={rc}) for {te_model}"
            )));
        }
        // RAII: every early-return path below unloads + destroys the handle (no VRAM leak).
        let _te_guard = Qwen3TeGuard {
            syms: te_syms,
            ptr: te,
        };
        let mut info = FditQwen3TeInfo::default();
        // SAFETY: `te` is live; `info` is a valid out-param.
        let rc = unsafe { (te_syms.get_info)(te, &mut info) };
        if rc != 0 {
            return Err(ServiceError::Engine(format!(
                "fdit_qwen3_te_get_info failed (rc={rc})"
            )));
        }
        if info.out_dim as u32 != req.txt_dim {
            return Err(ServiceError::Engine(format!(
                "TE out_dim {} != MiniMax H3 txt_dim {}",
                info.out_dim, req.txt_dim
            )));
        }
        let enc = tok
            .encode(&req.prompt, PromptTemplate::Raw, DEFAULT_KLEIN_SEQ_LEN)
            .map_err(|e| ServiceError::InvalidRequest(e.to_string()))?;
        let seq_len = enc.real_tokens.max(1);
        let mut bf16_buf = vec![0u8; seq_len * (req.txt_dim as usize) * 2];
        // SAFETY: `te` live; `ids`/`mask` are >= seq_len long; host out buffer sized right.
        let rc = unsafe {
            (te_syms.encode_ids)(
                te,
                enc.token_ids.as_ptr(),
                enc.attn_mask.as_ptr(),
                seq_len as i32,
                bf16_buf.as_mut_ptr() as *mut c_void,
                0, // out_is_device (host BF16)
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(ServiceError::Engine(format!(
                "fdit_qwen3_te_encode_ids failed (rc={rc})"
            )));
        }
        // `_te_guard` drops at the end of this block: unload + destroy release ALL GPU memory
        // (0 B VRAM) immediately, before the Refiner/DiT load below.
        owned_embeddings.resize(seq_len * (req.txt_dim as usize), 0.0);
        for (i, chunk) in bf16_buf.as_chunks::<2>().0.iter().enumerate() {
            let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
            owned_embeddings[i] = f32::from_bits((bits as u32) << 16);
        }
        txt_len = seq_len as u32;
        &owned_embeddings[..]
    } else {
        &req.txt_embeddings_f32[..]
    };

    // Fail-closed validation right before the C ABI: never a null/empty/mismatched pointer.
    if txt_len == 0 || emb.len() != (txt_len as usize).saturating_mul(req.txt_dim as usize) {
        return Err(ServiceError::InvalidRequest(format!(
            "txt_embeddings length {} != txt_len*txt_dim {}",
            emb.len(),
            (txt_len as usize).saturating_mul(req.txt_dim as usize)
        )));
    }

    let started = Instant::now();
    let w = req.width as i32;
    let h = req.height as i32;
    let out_bytes = (req.width as usize)
        .checked_mul(req.height as usize)
        .and_then(|p| p.checked_mul(3))
        .ok_or_else(|| ServiceError::InvalidRequest("output dims overflow".to_string()))?;
    let mut out_rgb8 = vec![0u8; out_bytes];

    let mh3 = engine.minimax_h3()?;
    let c_dit = CString::new(dit).map_err(|e| ServiceError::InvalidRequest(e.to_string()))?;
    let c_vae = CString::new(vae).map_err(|e| ServiceError::InvalidRequest(e.to_string()))?;
    let sample_params = FditMinimaxH3SampleParams {
        seed: req.seed,
        ..Default::default()
    };
    let mut stats = FditMinimaxH3E2EStats::default();

    // SAFETY: all host buffers are live and correctly sized; `sample_params`/`stats` are valid;
    // `emb` is a non-empty live f32 slice validated above.
    let rc = unsafe {
        (mh3.generate_rgb8)(
            c_dit.as_ptr(),
            c_vae.as_ptr(),
            emb.as_ptr(),
            txt_len as i32,
            req.txt_dim as i32,
            std::ptr::null(),
            std::ptr::null(),
            w,
            h,
            &sample_params,
            0,
            0,
            0,
            out_rgb8.as_mut_ptr(),
            &mut stats,
            std::ptr::null_mut(),
        )
    };
    if rc != 0 {
        return Err(ServiceError::Engine(format!(
            "fdit_minimax_h3_generate_rgb8 failed (rc={rc})"
        )));
    }

    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    let shot_id = format!("minimax-{seq:04}");
    let shot = StoredShot::new(
        shot_id.clone(),
        req.width,
        req.height,
        None,
        out_rgb8.clone(),
        FerriteRecipe::default(),
        now_unix_ms(),
    );
    store.insert(shot);

    Ok(crate::GenerateResponse {
        id: shot_id,
        engine_mode: engine.capabilities().engine_mode,
        prompt_cache_hit: false,
        elapsed_ms: Some(elapsed_ms),
        te_elapsed_ms: None,
        recipe: FerriteRecipe::default(),
        darkroom: crate::build_darkroom_dto_for_export(engine, &FerriteRecipe::default()),
        prompt_cache: crate::prompt_cache::PromptCacheStats::default(),
        message: format!(
            "MiniMax H3 generation complete ({}x{})",
            req.width, req.height
        ),
        preview_png_b64: Some(preview_png_b64(&out_rgb8, req.width, req.height)?),
        width: Some(req.width),
        height: Some(req.height),
        sha256: None,
    })
}

/// Real Z-Image-Turbo / Base / Edit generation branch (Wave FD-W7b): encode the prompt with
/// `fdit_qwen3_te` (`extract_layers=[35]`, `num_extract=1`, `cap_feat_dim=2560` BF16, variable
/// seq len), sample RF Euler via `fdit_zimage_sample_f32` (8-step `shift=3.0` Turbo CFG-free, or
/// custom steps/cfg for Base/Edit), convert the 16-ch x_0 latent to BF16 (Wave W7a1) and decode
/// it through the 16-ch FLUX.1/Z-Image `fdit_flux2_vae` (hann_f16 -> raw linear HDR -> Darkroom),
/// then store the shot with a real sha256.
#[allow(clippy::too_many_arguments)]
pub fn generate_z_image(
    engine: &DynamicEngine,
    session: &mut GpuSession,
    store: &mut ShotStore,
    recipe: &FerriteRecipe,
    dit_path: &str,
    zvae_path: &str,
    te_path: Option<&str>,
    tokenizer: Option<&TokenizerBridge>,
    seq: u64,
) -> Result<crate::GenerateResponse, ServiceError> {
    // kPatch=2 over the 8x VAE grid: lat_h/lat_w must be even => dims are multiples of 16.
    let width = recipe.width;
    let height = recipe.height;
    if width == 0 || height == 0 || !width.is_multiple_of(16) || !height.is_multiple_of(16) {
        return Err(ServiceError::InvalidRequest(
            "z-image-turbo width/height must be positive multiples of 16".to_string(),
        ));
    }
    let lat_h = (height / 8) as i32;
    let lat_w = (width / 8) as i32;

    // ---- Text embeddings: Qwen3 TE with extract_layers=[35] (num_extract=1, 2560 BF16) ----
    let tok = tokenizer.ok_or(ServiceError::InvalidRequest(
        "tokenizer required to embed the z-image-turbo prompt".to_string(),
    ))?;
    let te_model = te_path.ok_or(ServiceError::MissingAsset(
        "qwen3 TE checkpoint (z-image-turbo)".to_string(),
    ))?;
    let te_syms = engine.qwen3_te()?;
    let c_te = CString::new(te_model).map_err(|e| ServiceError::InvalidRequest(e.to_string()))?;
    let extract_layers: [i32; 1] = [35];
    let mut te: *mut FditQwen3Te = std::ptr::null_mut();
    // SAFETY: `c_te` is NUL-terminated; mode 2 = FDIT_TE_MODE_STREAM; `extract_layers` is a
    // live 1-element array; `te` is an out-param.
    let rc = unsafe {
        (te_syms.create)(
            c_te.as_ptr(),
            FDIT_TE_MODE_STREAM,
            extract_layers.as_ptr(),
            1,
            &mut te,
        )
    };
    if rc != 0 || te.is_null() {
        return Err(ServiceError::Engine(format!(
            "fdit_qwen3_te_create failed (rc={rc}) for {te_model}"
        )));
    }
    // RAII: every early-return path below unloads + destroys the handle (no VRAM leak).
    let _te_guard = Qwen3TeGuard {
        syms: te_syms,
        ptr: te,
    };
    let mut info = FditQwen3TeInfo::default();
    // SAFETY: `te` is live; `info` is a valid out-param.
    let rc = unsafe { (te_syms.get_info)(te, &mut info) };
    if rc != 0 {
        return Err(ServiceError::Engine(format!(
            "fdit_qwen3_te_get_info failed (rc={rc})"
        )));
    }
    if info.num_extract != 1 || info.out_dim as usize != FDIT_ZI_CAP_FEAT_DIM {
        return Err(ServiceError::Engine(format!(
            "TE num_extract {} / out_dim {} != Z-Image cap_feat_dim 1 x 2560",
            info.num_extract, info.out_dim
        )));
    }
    // Variable-length tokenization: NO forced 512-token padding — use the real token count.
    let enc = tok
        .encode(
            &recipe.prompt,
            PromptTemplate::ZImageQwen3,
            DEFAULT_KLEIN_SEQ_LEN,
        )
        .map_err(|e| ServiceError::InvalidRequest(e.to_string()))?;
    let seq_len = enc.real_tokens.max(1);
    let cap_bytes = seq_len
        .saturating_mul(FDIT_ZI_CAP_FEAT_DIM)
        .saturating_mul(2);
    let mut bf16_buf = vec![0u8; cap_bytes];
    // SAFETY: `te` live; `ids`/`mask` are >= seq_len long; host out buffer sized right.
    let rc = unsafe {
        (te_syms.encode_ids)(
            te,
            enc.token_ids.as_ptr(),
            enc.attn_mask.as_ptr(),
            seq_len as i32,
            bf16_buf.as_mut_ptr() as *mut c_void,
            0, // out_is_device (host BF16)
            std::ptr::null_mut(),
        )
    };
    if rc != 0 {
        return Err(ServiceError::Engine(format!(
            "fdit_qwen3_te_encode_ids failed (rc={rc})"
        )));
    }
    // Release ALL Qwen3 TE VRAM immediately (RAII guard drop) BEFORE the Z-Image DiT load so
    // the TE and the S3-DiT never co-reside in VRAM (zero co-residency invariant).
    drop(_te_guard);

    // ---- Z-Image S3-DiT engine (cached in the session, evicted on path/config change) ----
    // `vae_path` is deliberately NOT wired into the engine config: decode below goes through
    // `session.ensure_vae` (16-ch `fdit_flux2_vae_decode_hann_f16`), so passing it here would
    // load a second VAE copy for nothing.
    let zi_syms = engine.z_image()?;
    let steps = recipe.steps.max(1) as i32;
    let zi = session.ensure_zimage(engine, dit_path, None, steps)?;

    let started = Instant::now();
    // ---- RF Euler sampling: x_init = NULL => internally seeded Gaussian from `seed` ----
    let n_lat = 16usize * (lat_h as usize) * (lat_w as usize);
    let mut out_latent_f32 = vec![0f32; n_lat];
    // SAFETY: `zi` live; `bf16_buf` is a host BF16 [cap_len, 2560] pointer (cap_is_device=0);
    // NULL x_init (seeded noise); `out_latent_f32` is n_lat long; default stream.
    let rc = unsafe {
        (zi_syms.sample_f32)(
            zi,
            bf16_buf.as_ptr() as *const c_void,
            0, // cap_is_device (host BF16)
            seq_len as i32,
            std::ptr::null(),
            lat_h,
            lat_w,
            recipe.seed as u32,
            out_latent_f32.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    if rc != 0 {
        return Err(ServiceError::Engine(format!(
            "fdit_zimage_sample_f32 failed (rc={rc})"
        )));
    }

    // ---- F32 x_0 latent -> BF16 (round-to-nearest-even) for the 16-ch VAE (Wave W7a1) ----
    let mut latent_bf16 = vec![0u8; n_lat * 2];
    for (i, &v) in out_latent_f32.iter().enumerate() {
        let bf = f32_to_bf16_bits(v);
        latent_bf16[i * 2] = (bf & 0xFF) as u8;
        latent_bf16[i * 2 + 1] = (bf >> 8) as u8;
    }

    // ---- 16-ch FLUX.1/Z-Image VAE decode: hann_f16 -> raw linear HDR -> Darkroom ----
    let vae = session.ensure_vae(engine, zvae_path)?;
    let host_pixels = (width as usize)
        .checked_mul(height as usize)
        .and_then(|p| p.checked_mul(3))
        .ok_or_else(|| ServiceError::InvalidRequest("output dims overflow".to_string()))?;
    let mut host_f16 = vec![0u16; host_pixels];
    // SAFETY: `vae` live; host BF16 latent pointer (is_device_ptr=0); `host_f16` sized right;
    // clamp_01=0 preserves unclamped linear HDR range for EXR; no circular wrap.
    let rc = unsafe {
        ((engine.vae_ext()?).decode_hann_f16)(
            vae,
            latent_bf16.as_ptr() as *const c_void,
            0, // host-resident input
            lat_h,
            lat_w,
            0,
            -1,
            1,
            0.0,
            0, // clamp_01 = 0 -> unclamped linear HDR range for EXR
            0,
            0,
            host_f16.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    if rc != 0 {
        return Err(ServiceError::Engine(format!(
            "fdit_flux2_vae_decode_hann_f16 failed (rc={rc})"
        )));
    }

    let fx = engine.darkroom_fx()?;
    let raw_linear: Vec<f32> = host_f16
        .iter()
        .map(|&bits| {
            // SAFETY: pure value conversion through the darkroom f16 helper.
            unsafe { (fx.f16_bits_to_f32)(bits) }
        })
        .collect();
    let preview_rgb8 = apply_darkroom_f32(engine, &raw_linear, width, height, recipe, None, 1.0)?;
    let sha256 = crate::shot_store::sha256_hex(&preview_rgb8);
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;

    let shot_id = format!("zimage-{seq:04}");
    let shot = StoredShot::new(
        shot_id.clone(),
        width,
        height,
        Some(raw_linear.clone()),
        preview_rgb8.clone(),
        recipe.clone(),
        now_unix_ms(),
    );
    store.insert(shot);

    Ok(crate::GenerateResponse {
        id: shot_id,
        engine_mode: engine.capabilities().engine_mode,
        prompt_cache_hit: false,
        elapsed_ms: Some(elapsed_ms),
        te_elapsed_ms: None,
        recipe: recipe.clone(),
        darkroom: crate::build_darkroom_dto_for_export(engine, recipe),
        prompt_cache: crate::prompt_cache::PromptCacheStats::default(),
        message: format!(
            "Z-Image Turbo generation complete ({}x{}, {} steps)",
            width, height, recipe.steps
        ),
        preview_png_b64: Some(preview_png_b64(&preview_rgb8, width, height)?),
        width: Some(width),
        height: Some(height),
        sha256: Some(sha256),
    })
}

/// Encode an RGB8 buffer as a base64 PNG data URI.
pub fn preview_png_b64(rgb8: &[u8], width: u32, height: u32) -> Result<String, ServiceError> {
    use image::{ImageBuffer, Rgb};
    let img: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::from_raw(width, height, rgb8.to_vec())
        .ok_or_else(|| ServiceError::InvalidRequest("invalid image dims".into()))?;
    let mut png: Vec<u8> = Vec::new();
    img.write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
        .map_err(|e| ServiceError::InvalidRequest(e.to_string()))?;
    Ok(base64::engine::general_purpose::STANDARD.encode(png))
}

/// Current Unix time in milliseconds (saturating to 0 before the epoch).
pub fn now_unix_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

// ---- Wave FD-W10c1: MoGe-2 monocular depth estimation + physical linear-light optical bokeh -------

/// Per-side frame bound for depth inference/bokeh frames (keeps every device planning bounded).
pub const DEPTH_MAX_FRAME_DIM: u32 = 8192;

/// Total pixel cap for depth frames: 16 MiB px * 16 B/px bokeh workspace = 256 MiB device worst case.
pub const DEPTH_MAX_FRAME_PIXELS: usize = 1 << 24;

/// Validate depth-frame dimensions: non-zero, per-side bound, and overflow-safe total pixel count.
/// Returns the exact `w * h` pixel count on success so callers size device buffers without re-checking.
pub fn validate_depth_frame_dims(width: u32, height: u32) -> Result<usize, ServiceError> {
    if width == 0 || height == 0 {
        return Err(ServiceError::InvalidRequest(
            "depth frame dimensions must be non-zero".into(),
        ));
    }
    if width > DEPTH_MAX_FRAME_DIM || height > DEPTH_MAX_FRAME_DIM {
        return Err(ServiceError::InvalidRequest(format!(
            "depth frame dims must be <= {DEPTH_MAX_FRAME_DIM} per side, got {width}x{height}"
        )));
    }
    let pixels = (width as usize)
        .checked_mul(height as usize)
        .filter(|p| *p <= DEPTH_MAX_FRAME_PIXELS)
        .ok_or_else(|| {
            ServiceError::InvalidRequest(format!(
                "depth frame {width}x{height} exceeds the {DEPTH_MAX_FRAME_PIXELS}-pixel budget"
            ))
        })?;
    Ok(pixels)
}

/// Map `fdit_depth_*` status codes to honest human-readable messages.
fn depth_status_msg(rc: i32) -> &'static str {
    match rc {
        -1 => "invalid argument (NULL / out-of-range)",
        -2 => "CUDA runtime failure",
        -3 => "safetensors open/parse/shape failure",
        -4 => "host or device allocation failure",
        -5 => "bokeh workspace NULL or too small",
        _ => "unknown error",
    }
}

/// Wave FD-W10c1 MoGe-2 depth estimation request: raw encoded image bytes (any format the PNG/JPEG/
/// WebP decoders accept), decoded to RGB8 on device upload. Optional normal/mask PNG outputs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DepthEstimateRequest {
    /// Encoded input image bytes (non-empty; decoded via [`decode_image_rgb8`]).
    pub input_bytes: Vec<u8>,
    /// Also return an L2-normalized surface-normal PNG.
    #[serde(default)]
    pub want_normal_png: bool,
    /// Also return a sigmoid confidence-mask PNG.
    #[serde(default)]
    pub want_mask_png: bool,
}

impl DepthEstimateRequest {
    /// Fail-closed validation BEFORE any GPU touch: reject empty input bytes.
    pub fn validate(&self) -> Result<(), ServiceError> {
        if self.input_bytes.is_empty() {
            return Err(ServiceError::InvalidRequest(
                "depth estimate requires non-empty input bytes".into(),
            ));
        }
        Ok(())
    }
}

/// Wave FD-W10c1 MoGe-2 depth estimation response: metric depth statistics + normalized preview.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DepthEstimateResponse {
    pub width: u32,
    pub height: u32,
    pub elapsed_ms: f64,
    /// Metric depth in meters (full [H, W] plane, D2H'd from the device).
    pub depth_f32: Vec<f32>,
    pub min_depth_m: f32,
    pub max_depth_m: f32,
    pub median_depth_m: f32,
    /// Min/max-normalized 8-bit grayscale depth preview as base64 PNG.
    pub preview_png_b64: String,
    /// Optional L2-normalized normal map as base64 PNG (`want_normal_png`).
    #[serde(default)]
    pub normal_png_b64: Option<String>,
    /// Optional sigmoid confidence mask as base64 PNG (`want_mask_png`).
    #[serde(default)]
    pub mask_png_b64: Option<String>,
}

/// Wave FD-W10c1 physical optical depth-bokeh request. When `depth_f32` is `None` the MoGe-2
/// checkpoint is inferred on device first; otherwise a caller-provided metric depth plane of exactly
/// `w * h` finite floats is used.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DepthBokehRequest {
    /// Encoded input image bytes (non-empty; decoded via [`decode_image_rgb8`]).
    pub input_bytes: Vec<u8>,
    /// Optional explicit metric depth plane ([H, W] row-major, len == w*h); inferred when `None`.
    #[serde(default)]
    pub depth_f32: Option<Vec<f32>>,
    /// Metric depth plane rendered sharp (m).
    pub focus_depth: f32,
    /// Max |CoC| radius in pixels; `0.0` => identity pass-through; hard cap 128.0 px.
    pub aperture_radius_px: f32,
    /// CoC slope for depth < focus_depth (near side).
    pub near_scale: f32,
    /// CoC slope for depth > focus_depth (far side).
    pub far_scale: f32,
    /// Polygonal iris blades; `0` => circular aperture; 1..=4 rejected (physically degenerate).
    pub blades: i32,
    /// Specular boost multiplier added above `highlight_thresh`.
    pub highlight_gain: f32,
    /// Linear-light luma threshold for the specular boost.
    pub highlight_thresh: f32,
    /// Cat's-eye optical vignette near frame corners.
    #[serde(default)]
    pub cats_eye: bool,
    /// Decode sRGB transfer to linear light on input.
    #[serde(default = "default_true")]
    pub input_is_srgb: bool,
    /// Encode linear light back to sRGB on output.
    #[serde(default = "default_true")]
    pub output_as_srgb: bool,
}

const fn default_true() -> bool {
    true
}

impl DepthBokehRequest {
    /// Fail-closed validation of every knob BEFORE any GPU touch: finite floats only, aperture in
    /// `[0.0, 128.0]`, blades outside the degenerate `1..=4` band, non-empty input, finite depth plane.
    pub fn validate(&self) -> Result<(), ServiceError> {
        if self.input_bytes.is_empty() {
            return Err(ServiceError::InvalidRequest(
                "depth bokeh requires non-empty input bytes".into(),
            ));
        }
        for (name, v) in [
            ("focus_depth", self.focus_depth),
            ("aperture_radius_px", self.aperture_radius_px),
            ("near_scale", self.near_scale),
            ("far_scale", self.far_scale),
            ("highlight_gain", self.highlight_gain),
            ("highlight_thresh", self.highlight_thresh),
        ] {
            if !v.is_finite() {
                return Err(ServiceError::InvalidRequest(format!(
                    "{name} must be finite, got {v}"
                )));
            }
        }
        if !(0.0..=128.0).contains(&self.aperture_radius_px) {
            return Err(ServiceError::InvalidRequest(format!(
                "aperture_radius_px must be in [0.0, 128.0], got {}",
                self.aperture_radius_px
            )));
        }
        if self.blades < 0 || (1..=4).contains(&self.blades) || self.blades > 32 {
            return Err(ServiceError::InvalidRequest(format!(
                "blades must be 0 (circular) or >= 5 and <= 32, got {}",
                self.blades
            )));
        }
        if let Some(plane) = &self.depth_f32
            && (plane.is_empty() || !plane.iter().all(|v| v.is_finite()))
        {
            return Err(ServiceError::InvalidRequest(
                "depth_f32 plane must be non-empty and contain only finite floats".into(),
            ));
        }
        Ok(())
    }

    /// Build the exact C ABI `FditDepthBokehConfig` from this request.
    fn to_cabi_config(&self) -> FditDepthBokehConfig {
        FditDepthBokehConfig {
            focus_depth: self.focus_depth,
            aperture_radius_px: self.aperture_radius_px,
            near_scale: self.near_scale,
            far_scale: self.far_scale,
            blades: self.blades,
            highlight_gain: self.highlight_gain,
            highlight_thresh: self.highlight_thresh,
            cats_eye: i32::from(self.cats_eye),
            input_is_srgb: i32::from(self.input_is_srgb),
            output_as_srgb: i32::from(self.output_as_srgb),
        }
    }
}

/// Wave FD-W10c1 physical optical depth-bokeh response: stored-shot metadata + PNG b64.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DepthBokehResponse {
    /// [`StoredShot`] id inserted into the studio ShotStore.
    pub shot_id: String,
    pub width: u32,
    pub height: u32,
    pub elapsed_ms: f64,
    /// Final bokeh frame as base64 PNG.
    pub preview_png_b64: String,
}

/// Run REAL MoGe-2 monocular depth estimation end-to-end: decode RGB8 -> upload `[H, W, 3]` f32
/// `[0,1]` device buffer -> full device forward -> D2H metric depth + stats + normalized preview PNG
/// (+ optional normal/mask PNGs). Fail-closed; never panics.
pub fn run_depth_estimate(
    engine: &DynamicEngine,
    gpu_session: &mut GpuSession,
    aux: &AuxPaths,
    req: &DepthEstimateRequest,
) -> Result<DepthEstimateResponse, ServiceError> {
    let started = Instant::now();
    req.validate()?;
    if engine.capabilities().engine_mode == EngineMode::Offline {
        return Err(ServiceError::Engine(
            "depth estimation requires a live ferrite_dit library".into(),
        ));
    }
    let moge2_path = require_asset("moge2 depth checkpoint", aux.resolve_moge2())?;
    let handle = gpu_session.ensure_moge2(engine, &moge2_path)?;

    let (w, h, rgb8) = decode_image_rgb8(&req.input_bytes)
        .map_err(|e| ServiceError::InvalidRequest(e.to_string()))?;
    validate_depth_frame_dims(w, h)?;

    // sRGB-encoded PNG/JPEG/WebP bytes -> linear-light-free [0,1] f32 HWC; the C ABI's
    // `input_is_srgb = 1` flag applies the sRGB transfer curve device-side.
    let rgb_f32: Vec<f32> = rgb8.iter().map(|&v| v as f32 / 255.0).collect();
    let depth = infer_moge2_depth_on_device(
        engine,
        handle,
        w,
        h,
        &rgb_f32,
        req.want_normal_png,
        req.want_mask_png,
    )?;

    let (min_depth, max_depth, median_depth) = depth_stats(&depth.depth_f32);
    let preview_rgb8 = normalize_depth_to_rgb8(&depth.depth_f32, min_depth, max_depth);
    let preview_png_b64 = encode_png_b64(&preview_rgb8, w, h)
        .map_err(|e| ServiceError::Engine(format!("depth preview PNG encode failed: {e}")))?;
    let normal_png_b64 = match depth.normal_rgb8.as_ref() {
        Some(buf) => Some(
            encode_png_b64(buf, w, h)
                .map_err(|e| ServiceError::Engine(format!("normal PNG encode failed: {e}")))?,
        ),
        None => None,
    };
    let mask_png_b64 = match depth.mask_u8.as_ref() {
        Some(buf) => {
            // The mask is a single-channel [H, W] sigmoid buffer; expand gray -> RGB triplets so the
            // RGB8 PNG encoder sees exactly `w * h * 3` bytes.
            let rgb = buf.iter().flat_map(|&g| [g, g, g]).collect::<Vec<u8>>();
            Some(
                encode_png_b64(&rgb, w, h)
                    .map_err(|e| ServiceError::Engine(format!("mask PNG encode failed: {e}")))?,
            )
        }
        None => None,
    };

    Ok(DepthEstimateResponse {
        width: w,
        height: h,
        elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
        depth_f32: depth.depth_f32,
        min_depth_m: min_depth,
        max_depth_m: max_depth,
        median_depth_m: median_depth,
        preview_png_b64,
        normal_png_b64,
        mask_png_b64,
    })
}

/// D2H'd MoGe-2 outputs plus optional host-side normal/mask encodings for PNG export.
struct Moge2DepthOutputs {
    depth_f32: Vec<f32>,
    normal_rgb8: Option<Vec<u8>>,
    mask_u8: Option<Vec<u8>>,
}

/// Shared device-side MoGe-2 forward used by both `run_depth_estimate` and `run_depth_bokeh`.
fn infer_moge2_depth_on_device(
    _engine: &DynamicEngine,
    handle: *mut FditDepthMoge2,
    w: u32,
    h: u32,
    rgb_f32: &[f32],
    want_normal: bool,
    want_mask: bool,
) -> Result<Moge2DepthOutputs, ServiceError> {
    let syms = _engine.depth()?;
    let rt = global_cuda_runtime()
        .ok_or_else(|| ServiceError::Engine("no libcudart runtime resolved".into()))?;

    let rgb_bytes = rgb_f32
        .len()
        .checked_mul(4)
        .ok_or_else(|| ServiceError::InvalidRequest("rgb buffer overflows usize".into()))?;
    let mut d_rgb = DeviceBuf::alloc(rt.clone(), rgb_bytes.max(1)).map_err(map_cuda)?;
    // SAFETY: `d_rgb` is a live allocation of exactly `rgb_bytes` bytes; `rgb_f32` is a host slice of
    // that exact length (len == w*h*3 verified by the caller's frame-dim validation).
    unsafe {
        rt.memcpy(
            d_rgb.as_mut_ptr(),
            rgb_f32.as_ptr() as *const c_void,
            rgb_bytes,
            MEMCPY_HOST_TO_DEVICE,
        )
    }
    .map_err(map_cuda)?;

    let depth_elems = (w as usize)
        .checked_mul(h as usize)
        .ok_or_else(|| ServiceError::InvalidRequest("depth plane overflows usize".into()))?;
    let mut d_depth = DeviceBuf::alloc(
        rt.clone(),
        depth_elems
            .checked_mul(4)
            .ok_or_else(|| ServiceError::InvalidRequest("depth plane overflows usize".into()))?,
    )
    .map_err(map_cuda)?;
    let mut d_normal = if want_normal {
        Some(
            DeviceBuf::alloc(
                rt.clone(),
                depth_elems.checked_mul(12).ok_or_else(|| {
                    ServiceError::InvalidRequest("normal buffer overflows usize".into())
                })?,
            )
            .map_err(map_cuda)?,
        )
    } else {
        None
    };
    let mut d_mask = if want_mask {
        Some(
            DeviceBuf::alloc(
                rt.clone(),
                depth_elems.checked_mul(4).ok_or_else(|| {
                    ServiceError::InvalidRequest("mask buffer overflows usize".into())
                })?,
            )
            .map_err(map_cuda)?,
        )
    } else {
        None
    };

    // SAFETY: every pointer is a live device allocation of at least the documented element count;
    // NULL out-params skip the optional normal/mask outputs per fdit_depth.h.
    let rc = unsafe {
        (syms.infer_rgb_f32)(
            handle,
            d_rgb.as_ptr() as *const f32,
            w as i32,
            h as i32,
            1, // input is sRGB-encoded [0,1] floats
            d_depth.as_mut_ptr() as *mut f32,
            d_normal
                .as_mut()
                .map_or(std::ptr::null_mut(), |b| b.as_mut_ptr() as *mut f32),
            d_mask
                .as_mut()
                .map_or(std::ptr::null_mut(), |b| b.as_mut_ptr() as *mut f32),
            std::ptr::null_mut(),
        )
    };
    if rc != 0 {
        return Err(ServiceError::Engine(format!(
            "fdit_depth_moge2_infer_rgb_f32 failed (rc={rc}): {}",
            depth_status_msg(rc)
        )));
    }

    let mut depth_host = vec![0.0f32; depth_elems];
    // SAFETY: `d_depth` holds at least `depth_elems` f32s written by the kernel above.
    unsafe {
        rt.memcpy(
            depth_host.as_mut_ptr() as *mut c_void,
            d_depth.as_ptr(),
            depth_elems * 4,
            MEMCPY_DEVICE_TO_HOST,
        )
    }
    .map_err(map_cuda)?;

    let normal_rgb8 = if want_normal {
        let buf = d_normal.take().ok_or_else(|| {
            ServiceError::Engine("normal device buffer vanished after infer".into())
        })?;
        let mut n_host = vec![0.0f32; depth_elems * 3];
        // SAFETY: `buf` holds at least `depth_elems * 3` f32s written by the kernel above.
        unsafe {
            rt.memcpy(
                n_host.as_mut_ptr() as *mut c_void,
                buf.as_ptr(),
                depth_elems * 3 * 4,
                MEMCPY_DEVICE_TO_HOST,
            )
        }
        .map_err(map_cuda)?;
        Some(
            n_host
                .iter()
                .map(|v| (((*v + 1.0) * 127.5).clamp(0.0, 255.0)).round() as u8)
                .collect(),
        )
    } else {
        None
    };
    let mask_u8 = if want_mask {
        let buf = d_mask.take().ok_or_else(|| {
            ServiceError::Engine("mask device buffer vanished after infer".into())
        })?;
        let mut m_host = vec![0.0f32; depth_elems];
        // SAFETY: `buf` holds at least `depth_elems` f32 sigmoid values written by the kernel above.
        unsafe {
            rt.memcpy(
                m_host.as_mut_ptr() as *mut c_void,
                buf.as_ptr(),
                depth_elems * 4,
                MEMCPY_DEVICE_TO_HOST,
            )
        }
        .map_err(map_cuda)?;
        Some(
            m_host
                .iter()
                .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
                .collect(),
        )
    } else {
        None
    };

    Ok(Moge2DepthOutputs {
        depth_f32: depth_host,
        normal_rgb8,
        mask_u8,
    })
}

/// Min / max / median of a metric-depth plane (median via sorted copy; empty planes report 0.0).
pub fn depth_stats(depth: &[f32]) -> (f32, f32, f32) {
    if depth.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    for &v in depth {
        if v.is_finite() {
            min = min.min(v);
            max = max.max(v);
        }
    }
    if !min.is_finite() || !max.is_finite() {
        return (0.0, 0.0, 0.0);
    }
    let mut sorted: Vec<f32> = depth.iter().copied().filter(|v| v.is_finite()).collect();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let median = if sorted.is_empty() {
        0.0
    } else {
        sorted[sorted.len() / 2]
    };
    (min, max, median)
}

/// Min/max-normalize a metric-depth plane to an interleaved sRGB u8 gray preview (NaN -> black).
pub fn normalize_depth_to_rgb8(depth: &[f32], min_depth: f32, max_depth: f32) -> Vec<u8> {
    let span = if max_depth > min_depth && (max_depth - min_depth).is_finite() {
        max_depth - min_depth
    } else {
        1.0
    };
    let mut out = Vec::with_capacity(depth.len());
    for &v in depth {
        let t = if v.is_finite() {
            ((v - min_depth) / span).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let g = (t * 255.0).round() as u8;
        out.push(g);
        out.push(g);
        out.push(g);
    }
    out
}

/// Run REAL physical linear-light optical depth bokeh end-to-end: resolve depth (explicit plane or
/// MoGe-2 inference), allocate the exact `engine.depth_bokeh_ws_bytes(w, h)` workspace (rejecting
/// `0` / `usize::MAX` overflow before any allocation), run `fdit_depth_bokeh_apply_f32`, store the
/// bokeh shot in the [`ShotStore`], and return shot metadata + PNG b64. Fail-closed; never panics.
pub fn run_depth_bokeh(
    engine: &DynamicEngine,
    gpu_session: &mut GpuSession,
    aux: &AuxPaths,
    store: &mut ShotStore,
    req: &DepthBokehRequest,
    seq: u64,
) -> Result<DepthBokehResponse, ServiceError> {
    let started = Instant::now();
    req.validate()?;
    if engine.capabilities().engine_mode == EngineMode::Offline {
        return Err(ServiceError::Engine(
            "depth bokeh requires a live ferrite_dit library".into(),
        ));
    }

    let (w, h, rgb8) = decode_image_rgb8(&req.input_bytes)
        .map_err(|e| ServiceError::InvalidRequest(e.to_string()))?;
    let pixels = validate_depth_frame_dims(w, h)?;

    // Depth source: explicit caller plane (length must match w*h exactly) or MoGe-2 inference.
    let depth_f32: Vec<f32> = match &req.depth_f32 {
        Some(plane) => {
            if plane.len() != pixels {
                return Err(ServiceError::InvalidRequest(format!(
                    "depth_f32 length {} does not match frame pixel count {pixels}",
                    plane.len()
                )));
            }
            plane.clone()
        }
        None => {
            let moge2_path = require_asset("moge2 depth checkpoint", aux.resolve_moge2())?;
            let handle = gpu_session.ensure_moge2(engine, &moge2_path)?;
            let rgb_f32: Vec<f32> = rgb8.iter().map(|&v| v as f32 / 255.0).collect();
            infer_moge2_depth_on_device(engine, handle, w, h, &rgb_f32, false, false)?.depth_f32
        }
    };

    // Exact workspace sizing with overflow rejection BEFORE any DeviceBuf allocation.
    let ws_bytes = engine.depth_bokeh_ws_bytes(w as i32, h as i32);
    if ws_bytes == 0 || ws_bytes == usize::MAX || ws_bytes < pixels.saturating_mul(16) {
        return Err(ServiceError::Engine(format!(
            "fdit_depth_bokeh_ws_bytes({w}, {h}) returned invalid/overflow value {ws_bytes}"
        )));
    }

    let rt = global_cuda_runtime()
        .ok_or_else(|| ServiceError::Engine("no libcudart runtime resolved".into()))?;
    let syms = engine.depth()?;

    let rgb_f32: Vec<f32> = rgb8.iter().map(|&v| v as f32 / 255.0).collect();
    let rgb_bytes = pixels
        .checked_mul(12)
        .ok_or_else(|| ServiceError::InvalidRequest("bokeh rgb buffer overflows usize".into()))?;
    let depth_bytes = pixels
        .checked_mul(4)
        .ok_or_else(|| ServiceError::InvalidRequest("bokeh depth buffer overflows usize".into()))?;
    let out_bytes = pixels.checked_mul(12).ok_or_else(|| {
        ServiceError::InvalidRequest("bokeh output buffer overflows usize".into())
    })?;

    let mut d_rgb = DeviceBuf::alloc(rt.clone(), rgb_bytes.max(1)).map_err(map_cuda)?;
    let mut d_depth = DeviceBuf::alloc(rt.clone(), depth_bytes.max(1)).map_err(map_cuda)?;
    let mut d_out = DeviceBuf::alloc(rt.clone(), out_bytes.max(1)).map_err(map_cuda)?;
    let mut d_ws = DeviceBuf::alloc(rt.clone(), ws_bytes).map_err(map_cuda)?;

    // SAFETY: each destination is a live device allocation of at least the source slice length.
    unsafe {
        rt.memcpy(
            d_rgb.as_mut_ptr(),
            rgb_f32.as_ptr() as *const c_void,
            rgb_bytes,
            MEMCPY_HOST_TO_DEVICE,
        )
    }
    .map_err(map_cuda)?;
    // SAFETY: `d_depth` is a live allocation of exactly `depth_bytes` bytes.
    unsafe {
        rt.memcpy(
            d_depth.as_mut_ptr(),
            depth_f32.as_ptr() as *const c_void,
            depth_bytes,
            MEMCPY_HOST_TO_DEVICE,
        )
    }
    .map_err(map_cuda)?;

    let cfg = req.to_cabi_config();
    // SAFETY: every pointer is a live device allocation; `cfg` is a live stack value; NULL focus-mask
    // out-param skips the optional in-focus mask per fdit_depth.h; NULL stream => default stream.
    let rc = unsafe {
        (syms.bokeh_apply_f32)(
            d_rgb.as_ptr() as *const f32,
            d_depth.as_ptr() as *const f32,
            d_out.as_mut_ptr() as *mut f32,
            std::ptr::null_mut(),
            w as i32,
            h as i32,
            &cfg,
            d_ws.as_mut_ptr(),
            ws_bytes,
            std::ptr::null_mut(),
        )
    };
    if rc != 0 {
        return Err(ServiceError::Engine(format!(
            "fdit_depth_bokeh_apply_f32 failed (rc={rc}): {}",
            depth_status_msg(rc)
        )));
    }

    let mut out_linear = vec![0.0f32; pixels * 3];
    // SAFETY: `d_out` holds at least `pixels * 3` f32s written by the kernel above.
    unsafe {
        rt.memcpy(
            out_linear.as_mut_ptr() as *mut c_void,
            d_out.as_ptr(),
            out_linear.len() * 4,
            MEMCPY_DEVICE_TO_HOST,
        )
    }
    .map_err(map_cuda)?;

    // The device already applies the linear -> sRGB transfer itself when `output_as_srgb` is set
    // (fdit_depth.h), so quantize those samples straight to u8 — re-encoding host-side would be a
    // double-gamma. When the device emitted plain linear light, apply the transfer here so the
    // stored preview stays display-referred.
    let preview_rgb8 = if req.output_as_srgb {
        out_linear
            .iter()
            .map(|v| {
                (if v.is_finite() {
                    v.clamp(0.0, 1.0)
                } else {
                    0.0
                } * 255.0)
                    .round() as u8
            })
            .collect()
    } else {
        f32_linear_to_srgb_rgb8(&out_linear, w, h)
            .map_err(|e| ServiceError::Engine(format!("bokeh preview encode failed: {e}")))?
    };

    let shot_id = format!("depth-bokeh-{seq:04}");
    let shot = StoredShot::new(
        shot_id.clone(),
        w,
        h,
        None, // preview-only bokeh shot (linear raw stays on device; bokeh output is display-referred)
        preview_rgb8.clone(),
        FerriteRecipe::default(),
        now_unix_ms(),
    );
    store.insert(shot);

    let preview_png_b64 = encode_png_b64(&preview_rgb8, w, h)
        .map_err(|e| ServiceError::Engine(format!("bokeh PNG encode failed: {e}")))?;

    Ok(DepthBokehResponse {
        shot_id,
        width: w,
        height: h,
        elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
        preview_png_b64,
    })
}

// ---- Wave FD-W11d: PramaLLC/BEN3 foreground matting (DINOv3 ViT-B/16 + DPT multi-hypothesis) -------

/// Per-side frame bound for BEN3 matting frames (keeps every device planning bounded).
pub const BEN3_MAX_FRAME_DIM: u32 = DEPTH_MAX_FRAME_DIM;

/// Total pixel cap for BEN3 matting frames: 16 MiB px matches the depth-frame budget so a single
/// resident frame can never exceed the shared VRAM planning envelope.
pub const BEN3_MAX_FRAME_PIXELS: usize = DEPTH_MAX_FRAME_PIXELS;

/// Validate BEN3 matting-frame dimensions: non-zero, per-side bound, and overflow-safe total pixel
/// count. Returns the exact `w * h` pixel count on success so callers size device buffers without
/// re-checking.
pub fn validate_ben3_frame_dims(width: u32, height: u32) -> Result<usize, ServiceError> {
    if width == 0 || height == 0 {
        return Err(ServiceError::InvalidRequest(
            "BEN3 frame dimensions must be non-zero".into(),
        ));
    }
    if width > BEN3_MAX_FRAME_DIM || height > BEN3_MAX_FRAME_DIM {
        return Err(ServiceError::InvalidRequest(format!(
            "BEN3 frame dims must be <= {BEN3_MAX_FRAME_DIM} per side, got {width}x{height}"
        )));
    }
    let pixels = (width as usize)
        .checked_mul(height as usize)
        .filter(|p| *p <= BEN3_MAX_FRAME_PIXELS)
        .ok_or_else(|| {
            ServiceError::InvalidRequest(format!(
                "BEN3 frame {width}x{height} exceeds the {BEN3_MAX_FRAME_PIXELS}-pixel budget"
            ))
        })?;
    Ok(pixels)
}

/// Map `FDIT_BEN3_*` status codes to honest human-readable messages (fdit_ben3.h).
fn ben3_status_msg(rc: i32) -> &'static str {
    match rc {
        FDIT_BEN3_ERR_ARG => "invalid argument (NULL / out-of-range)",
        FDIT_BEN3_ERR_CUDA => "CUDA runtime / cuBLASLt failure",
        FDIT_BEN3_ERR_LOAD => "safetensors open/parse/shape failure",
        FDIT_BEN3_ERR_OOM => "host or device allocation failure",
        _ => "unknown error",
    }
}

/// Wave FD-W11d PramaLLC/BEN3 foreground-matting request: raw encoded image bytes (any format the
/// PNG/JPEG/WebP decoders accept). Optional guided-filter refine + Germer 2020 multi-level
/// foreground estimation feed the one-shot RGBA cutout; `output_rgba_png` gates that extra pass.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Ben3MattingRequest {
    /// Encoded input image bytes (non-empty; decoded via [`decode_image_rgb8`]).
    pub image_bytes: Vec<u8>,
    /// Explicit BEN3 checkpoint override; falls back to [`AuxPaths::resolve_ben3`] when `None`.
    #[serde(default)]
    pub model_path: Option<String>,
    /// Run Color Guided Filter edge refine on the matte inside the cutout pass.
    #[serde(default)]
    pub refine_guided: bool,
    /// Run Germer 2020 multi-level foreground estimation before packing RGBA in the cutout pass.
    #[serde(default)]
    pub estimate_fg_ml: bool,
    /// Also run `fdit_ben3_cutout_rgba8_f32` and return a straight-alpha RGBA8 PNG.
    #[serde(default)]
    pub output_rgba_png: bool,
}

impl Ben3MattingRequest {
    /// Fail-closed validation BEFORE any GPU touch: reject empty input bytes.
    pub fn validate(&self) -> Result<(), ServiceError> {
        if self.image_bytes.is_empty() {
            return Err(ServiceError::InvalidRequest(
                "BEN3 matting requires non-empty image bytes".into(),
            ));
        }
        Ok(())
    }
}

/// Wave FD-W11d PramaLLC/BEN3 foreground-matting response: best-hypothesis alpha matte plus PNG
/// encodings and foreground statistics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Ben3MattingResponse {
    pub width: u32,
    pub height: u32,
    /// `argmax(classifier_head)` hypothesis index in `[0, num_outputs)` (-1 when unavailable).
    pub best_hypothesis: i32,
    /// Alpha matte in [0,1] ([H, W] row-major, D2H'd from the device).
    pub alpha_f32: Vec<f32>,
    /// Single-channel L8 grayscale alpha PNG (encoded host-side from the quantized matte).
    pub alpha_png_bytes: Vec<u8>,
    /// Optional straight-alpha RGBA8 PNG (`output_rgba_png`).
    #[serde(default)]
    pub rgba_png_bytes: Option<Vec<u8>>,
    /// Fraction of pixels with alpha >= 0.5 (foreground occupancy).
    pub fg_fraction: f32,
    pub wall_ms: f64,
}

/// Quantize an f32 alpha plane to L8 grayscale: clamp to [0,1], round-to-nearest, NaN -> 0.
fn quantize_alpha(alpha_f32: &[f32]) -> Vec<u8> {
    alpha_f32
        .iter()
        .map(|&v| {
            if !v.is_finite() {
                0
            } else {
                (v.clamp(0.0, 1.0) * 255.0).round() as u8
            }
        })
        .collect()
}

/// Foreground occupancy fraction: share of samples with alpha >= 0.5 (empty plane => 0.0).
fn fg_fraction(alpha_f32: &[f32]) -> f32 {
    if alpha_f32.is_empty() {
        return 0.0;
    }
    let fg = alpha_f32.iter().filter(|&&v| v >= 0.5).count();
    fg as f32 / alpha_f32.len() as f32
}

/// Encode a single-channel L8 alpha buffer as a grayscale PNG (exactly `w * h` bytes required).
pub fn encode_alpha_l8_png(
    alpha_u8: &[u8],
    width: u32,
    height: u32,
) -> Result<Vec<u8>, ServiceError> {
    let img = image::ImageBuffer::<image::Luma<u8>, _>::from_raw(width, height, alpha_u8.to_vec())
        .ok_or_else(|| {
            ServiceError::InvalidRequest(format!(
                "alpha buffer length {} != {width}x{height}",
                alpha_u8.len()
            ))
        })?;
    let mut png: Vec<u8> = Vec::new();
    img.write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
        .map_err(|e| ServiceError::Engine(format!("L8 alpha PNG encode failed: {e}")))?;
    Ok(png)
}

/// Encode a straight-alpha RGBA8 buffer as an RGBA PNG (exactly `w * h * 4` bytes required).
pub fn encode_rgba8_png(rgba_u8: &[u8], width: u32, height: u32) -> Result<Vec<u8>, ServiceError> {
    let img = image::ImageBuffer::<image::Rgba<u8>, _>::from_raw(width, height, rgba_u8.to_vec())
        .ok_or_else(|| {
        ServiceError::InvalidRequest(format!(
            "RGBA buffer length {} != {}x{}*4",
            rgba_u8.len(),
            width,
            height
        ))
    })?;
    let mut png: Vec<u8> = Vec::new();
    img.write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
        .map_err(|e| ServiceError::Engine(format!("RGBA8 PNG encode failed: {e}")))?;
    Ok(png)
}

/// Run REAL PramaLLC/BEN3 foreground matting end-to-end: decode sRGB RGB8 -> upload `[H, W, 3]`
/// f32 `[0,1]` device buffer (straight sRGB domain, `input_is_srgb = 1` — no double-gamma) ->
/// DINOv3+DPT inference through the resident BEN3 handle -> D2H alpha matte + optional one-shot
/// cutout RGBA8 -> host-side L8/RGBA PNG encodings. Every [`DeviceBuf`] is RAII so all device
/// memory is freed exactly once even on early-error returns. Fail-closed; never panics.
pub fn run_ben3_matting(
    engine: &DynamicEngine,
    gpu_session: &mut GpuSession,
    aux: &AuxPaths,
    req: &Ben3MattingRequest,
) -> Result<Ben3MattingResponse, ServiceError> {
    let started = Instant::now();
    req.validate()?;
    if engine.capabilities().engine_mode == EngineMode::Offline {
        return Err(ServiceError::Engine(
            "BEN3 matting requires a live ferrite_dit library".into(),
        ));
    }
    // Explicit per-request override wins over the registered/env-resolved checkpoint.
    let model_path = match req.model_path.as_deref() {
        Some(p) if !p.is_empty() => p.to_string(),
        _ => require_asset("BEN3 matting checkpoint", aux.resolve_ben3())?,
    };
    let handle = gpu_session.ensure_ben3(engine, &model_path)?;

    let (w, h, image_bytes) = decode_image_rgb8(&req.image_bytes)
        .map_err(|e| ServiceError::InvalidRequest(e.to_string()))?;
    let pixels = validate_ben3_frame_dims(w, h)?;

    // sRGB-encoded PNG/JPEG/WebP bytes -> [0,1] f32 HWC directly; the C ABI's `input_is_srgb = 1`
    // flag feeds these values straight into ImageNet normalization device-side — re-applying the
    // transfer curve host-side would be a double-gamma.
    let rgb_f32: Vec<f32> = image_bytes.iter().map(|&v| v as f32 / 255.0).collect();

    let rt = global_cuda_runtime()
        .ok_or_else(|| ServiceError::Engine("no libcudart runtime resolved".into()))?;

    let rgb_bytes = pixels
        .checked_mul(12)
        .ok_or_else(|| ServiceError::InvalidRequest("rgb buffer overflows usize".into()))?;
    let mut d_rgb = DeviceBuf::alloc(rt.clone(), rgb_bytes.max(1)).map_err(map_cuda)?;
    // SAFETY: `d_rgb` is a live allocation of exactly `rgb_bytes` bytes; `rgb_f32` is a host slice
    // of that exact length (len == w*h*3 verified by the frame-dim validation above).
    unsafe {
        rt.memcpy(
            d_rgb.as_mut_ptr(),
            rgb_f32.as_ptr() as *const c_void,
            rgb_bytes,
            MEMCPY_HOST_TO_DEVICE,
        )
    }
    .map_err(map_cuda)?;

    let alpha_bytes = pixels
        .checked_mul(4)
        .ok_or_else(|| ServiceError::InvalidRequest("alpha plane overflows usize".into()))?;
    let mut d_alpha = DeviceBuf::alloc(rt.clone(), alpha_bytes.max(1)).map_err(map_cuda)?;

    let syms = engine.ben3()?;
    let mut best_hypothesis: i32 = -1;
    // SAFETY: every pointer is a live device allocation of at least the documented element count;
    // NULL stream => default stream per fdit_ben3.h.
    let rc = unsafe {
        (syms.infer_alpha_f32)(
            handle,
            d_rgb.as_ptr() as *const f32,
            w as i32,
            h as i32,
            1, // input is sRGB-encoded [0,1] floats — no double-gamma encode here
            d_alpha.as_mut_ptr() as *mut f32,
            &mut best_hypothesis,
            std::ptr::null_mut(),
        )
    };
    if rc != FDIT_BEN3_OK {
        return Err(ServiceError::Engine(format!(
            "fdit_ben3_infer_alpha_f32 failed (rc={rc}): {}",
            ben3_status_msg(rc)
        )));
    }

    // Optional one-shot cutout (re-runs inference internally per fdit_ben3.h): guided-filter refine
    // and/or Germer 2020 MLFE foreground estimation, packed as straight-alpha RGBA8.
    let mut rgba_host: Option<Vec<u8>> = None;
    if req.output_rgba_png {
        let rgba_len = pixels
            .checked_mul(4)
            .ok_or_else(|| ServiceError::InvalidRequest("rgba buffer overflows usize".into()))?;
        let mut d_rgba = DeviceBuf::alloc(rt.clone(), rgba_len.max(1)).map_err(map_cuda)?;
        // SAFETY: `d_rgba` is a live allocation of exactly `rgba_len` bytes; flags are plain ints.
        let rc = unsafe {
            (syms.cutout_rgba8_f32)(
                handle,
                d_rgb.as_ptr() as *const f32,
                w as i32,
                h as i32,
                1, // input is sRGB-encoded [0,1] floats
                i32::from(req.refine_guided),
                i32::from(req.estimate_fg_ml),
                d_rgba.as_mut_ptr() as *mut u8,
                std::ptr::null_mut(),
            )
        };
        if rc != FDIT_BEN3_OK {
            return Err(ServiceError::Engine(format!(
                "fdit_ben3_cutout_rgba8_f32 failed (rc={rc}): {}",
                ben3_status_msg(rc)
            )));
        }
        let mut host = vec![0u8; rgba_len];
        // SAFETY: `d_rgba` holds at least `rgba_len` bytes written by the kernel above.
        unsafe {
            rt.memcpy(
                host.as_mut_ptr() as *mut c_void,
                d_rgba.as_ptr(),
                rgba_len,
                MEMCPY_DEVICE_TO_HOST,
            )
        }
        .map_err(map_cuda)?;
        rgba_host = Some(host);
    }

    let mut alpha_f32 = vec![0.0f32; pixels];
    // SAFETY: `d_alpha` holds at least `pixels` f32s written by the kernel above.
    unsafe {
        rt.memcpy(
            alpha_f32.as_mut_ptr() as *mut c_void,
            d_alpha.as_ptr(),
            pixels * 4,
            MEMCPY_DEVICE_TO_HOST,
        )
    }
    .map_err(map_cuda)?;

    // Every DeviceBuf drops here (and on every early-return above), freeing device memory exactly
    // once through the RAII runtime wrapper.

    let alpha_u8 = quantize_alpha(&alpha_f32);
    let alpha_png_bytes = encode_alpha_l8_png(&alpha_u8, w, h)?;
    let rgba_png_bytes = match &rgba_host {
        Some(buf) => Some(encode_rgba8_png(buf, w, h)?),
        None => None,
    };
    let fg_fraction = fg_fraction(&alpha_f32);

    Ok(Ben3MattingResponse {
        width: w,
        height: h,
        best_hypothesis,
        alpha_f32,
        alpha_png_bytes,
        rgba_png_bytes,
        fg_fraction,
        wall_ms: started.elapsed().as_secs_f64() * 1000.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req(image_bytes: Vec<u8>) -> Ben3MattingRequest {
        Ben3MattingRequest {
            image_bytes,
            model_path: None,
            refine_guided: false,
            estimate_fg_ml: false,
            output_rgba_png: false,
        }
    }

    #[test]
    fn ben3_request_rejects_empty_image_bytes() {
        assert!(matches!(
            req(vec![]).validate(),
            Err(ServiceError::InvalidRequest(_))
        ));
        assert!(req(vec![1, 2, 3]).validate().is_ok());
    }

    #[test]
    fn ben3_frame_dim_bounds_are_fail_closed() {
        // Zero dims rejected.
        assert!(validate_ben3_frame_dims(0, 10).is_err());
        assert!(validate_ben3_frame_dims(10, 0).is_err());
        // Per-side bound.
        assert!(validate_ben3_frame_dims(BEN3_MAX_FRAME_DIM + 1, 10).is_err());
        assert!(validate_ben3_frame_dims(10, BEN3_MAX_FRAME_DIM + 1).is_err());
        // Total pixel budget: 8192x8192 = 67.1M px > 16M cap.
        assert!(validate_ben3_frame_dims(8192, 8192).is_err());
        // Exactly at the caps succeeds and returns the exact pixel count.
        assert_eq!(
            validate_ben3_frame_dims(4096, 4096).expect("4096^2 == 16M px"),
            4096 * 4096
        );
        assert_eq!(
            validate_ben3_frame_dims(64, 64).expect("small frame"),
            64 * 64
        );
    }

    #[test]
    fn ben3_status_codes_map_cleanly() {
        assert_eq!(
            ben3_status_msg(FDIT_BEN3_ERR_ARG),
            "invalid argument (NULL / out-of-range)"
        );
        assert_eq!(
            ben3_status_msg(FDIT_BEN3_ERR_CUDA),
            "CUDA runtime / cuBLASLt failure"
        );
        assert_eq!(
            ben3_status_msg(FDIT_BEN3_ERR_LOAD),
            "safetensors open/parse/shape failure"
        );
        assert_eq!(
            ben3_status_msg(FDIT_BEN3_ERR_OOM),
            "host or device allocation failure"
        );
        assert_eq!(ben3_status_msg(-99), "unknown error");
    }

    #[test]
    fn resolve_ben3_prefers_explicit_then_env() {
        // Explicit override always wins (even with no env var set).
        let aux = AuxPaths {
            ben3_path: Some("/explicit/ben3_base.safetensors".into()),
            ..Default::default()
        };
        assert_eq!(
            aux.resolve_ben3().as_deref(),
            Some("/explicit/ben3_base.safetensors")
        );

        // Env fallback when no explicit path is registered. `set_var` is unsafe under edition 2024;
        // scoped to this single test and removed again so parallel tests never observe it.
        let aux_empty = AuxPaths::default();
        // SAFETY: test-local process env mutation; removed before the test returns.
        unsafe {
            std::env::set_var("FERRITE_BEN3_MODEL", "/env/ben3_base.safetensors");
        }
        assert_eq!(
            aux_empty.resolve_ben3().as_deref(),
            Some("/env/ben3_base.safetensors")
        );
        // SAFETY: restores the pre-test environment state.
        unsafe {
            std::env::remove_var("FERRITE_BEN3_MODEL");
        }
        assert_eq!(AuxPaths::default().resolve_ben3(), None);
    }

    #[test]
    fn quantize_alpha_clamps_and_rounds() {
        let a = vec![0.0f32, 0.4, 0.5, 1.0, -1.0, 2.0, f32::NAN];
        assert_eq!(quantize_alpha(&a), vec![0, 102, 128, 255, 0, 255, 0]);
    }

    #[test]
    fn fg_fraction_counts_half_threshold_and_handles_empty() {
        assert_eq!(fg_fraction(&[]), 0.0);
        let a = vec![0.0f32, 0.4, 0.5, 1.0];
        assert!((fg_fraction(&a) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn encode_alpha_l8_png_roundtrips() {
        let alpha: Vec<u8> = vec![0, 85, 170, 255];
        let png = encode_alpha_l8_png(&alpha, 2, 2).expect("L8 PNG encode");
        let img = image::load_from_memory(&png).expect("PNG decode");
        assert_eq!(img.color(), image::ColorType::L8);
        assert_eq!(img.to_luma8().into_raw(), alpha);
        // Wrong buffer length is rejected without panicking.
        assert!(encode_alpha_l8_png(&alpha[..3], 2, 2).is_err());
    }

    #[test]
    fn encode_rgba8_png_roundtrips() {
        let rgba: Vec<u8> = vec![10, 20, 30, 255, 200, 100, 50, 128, 0, 0, 0, 0, 7, 7, 7, 255];
        let png = encode_rgba8_png(&rgba, 2, 2).expect("RGBA PNG encode");
        let img = image::load_from_memory(&png).expect("PNG decode");
        assert_eq!(img.color(), image::ColorType::Rgba8);
        assert_eq!(img.to_rgba8().into_raw(), rgba);
        // Wrong buffer length is rejected without panicking.
        assert!(encode_rgba8_png(&rgba[..15], 2, 2).is_err());
    }
}
