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
use crate::cuda_rt::{CudaRuntime, DeviceBuf, global_cuda_runtime};
use crate::ffi::{
    DynamicEngine, FDIT_ARCH_FLUX2, FDIT_NOISE_WHITE, FDIT_SVR2_COLOR_ADAIN, FDIT_SVR2_COLOR_LAB,
    FDIT_SVR2_COLOR_NONE, FDIT_SVR2_COLOR_WAVELET, FDIT_TE_MODE_STREAM, FditDarkroomParams,
    FditFlux2Vae, FditFlux3Engine, FditFlux3Stats, FditLut3d, FditMinimaxH3E2EStats,
    FditMinimaxH3SampleParams, FditQwen3Te, FditQwen3TeInfo, FditSamplerConfig, FditSamplerState,
    FditSamplerStepPlan, FditSeedVr2UpscaleParams, FditSeedVr2UpscaleStats,
    FditSeedvr2OptConfig, FditVaeDespikeConfig, Qwen3TeSymbols,
};
use crate::prompt_cache::PromptEmbeddingCache;
use crate::recipe::{FerriteRecipe, RefKind};
use crate::shot_store::{ShotStore, StoredShot, decode_image_rgb8, validate_rgb_dims};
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

    /// Resolve the tokenizer path from the `FERRITE_DIT_TOKENIZER` env var.
    pub fn resolve_tokenizer(&self) -> Option<String> {
        std::env::var("FERRITE_DIT_TOKENIZER").ok()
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
    }

    /// Ensure a DiT handle for `path`, evicting any prior DiT so two never co-reside in VRAM.
    pub fn ensure_dit(
        &mut self,
        engine: &DynamicEngine,
        path: &str,
    ) -> Result<*mut FditFlux3Engine, ServiceError> {
        let syms = engine.core_dit()?;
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
        unsafe { (self.syms.unload)(self.ptr); (self.syms.destroy)(self.ptr); }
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
        crate::recipe::SamplerKind::Res2s | crate::recipe::SamplerKind::Res2m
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

    // ---- Optional FLUX.2 Ref-KV / NAG / DyPE --------------------------------------------------
    if dit_stats.arch == FDIT_ARCH_FLUX2 {
        if !recipe.refs.is_empty() {
            set_ref_latents(engine, vae, dit, recipe)?;
        } else {
            // SAFETY: `dit` is live.
            unsafe { (dit_syms.flux2_clear_ref_kv)(dit) };
        }
    }
    if let Ok(rnd) = engine.flux_ref_nag_dype() {
        // DyPE: always call (enable flag toggles); zeros select C-side defaults when ON.
        // Enabled on every arch (FLUX.2 included) when the recipe asks for it.
        let dype_on = recipe.advanced.dype;
        // SAFETY: `dit` is live.
        unsafe {
            (rnd.flux3_set_dype)(dit, i32::from(dype_on), 0, 0, 0.0, 0.0, 0.0);
        }
        // NAG is a FLUX.2-only export; only wire it on FLUX.2 engines.
        if !recipe.negative_prompt.is_empty() && dit_stats.arch == FDIT_ARCH_FLUX2 {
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
    // Leave `apply_flux_shift = -1` (C-side auto-detect from the loaded flow map).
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
    let mut d_eps_f32 = if i2i_active {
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
    if i2i_active
        && let Some(init_path) = recipe.init_image_path.as_deref().filter(|p| !p.is_empty())
        && let Some(d_eps) = d_eps_f32.as_ref()
    {
        let bytes = std::fs::read(init_path)
            .map_err(|e| ServiceError::InvalidRequest(format!("read init image {init_path}: {e}")))?;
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
        let x0_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(x0_f32_host.as_ptr() as *const u8, n_elems * 4)
        };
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

        let reuse_txt = i32::from(step > 0);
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
                plan.sigma_eval as f32,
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
                    plan.sigma_mid as f32,
                    plan.sigma_next as f32,
                    d_txt_bf16.as_ptr(),
                    seq_len as i32,
                    1, // reuse_txt
                    d_vel_bf16.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            };
            if rc != 0 {
                return Err(ServiceError::Engine(format!(
                    "fdit_flux3_forward (stage 1) failed (rc={rc}) at step {step}"
                )));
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

    let fx = engine.darkroom_fx()?;
    let mut raw_linear = Vec::with_capacity(host_pixels);
    for &bits in &host_f16 {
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
        let in_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(out_f32.as_ptr() as *const u8, n * 4)
        };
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
                d_ws.as_mut().map_or(std::ptr::null_mut(), |b| b.as_mut_ptr()),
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
        let out_bytes: &mut [u8] = unsafe {
            std::slice::from_raw_parts_mut(restored.as_mut_ptr() as *mut u8, n * 4)
        };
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
        let in_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(out_f32.as_ptr() as *const u8, n * 4)
        };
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
        d_out_u8.copy_to_host(q_u8.as_mut_slice()).map_err(map_cuda)?;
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
        let c_te = CString::new(te_model).map_err(|e| ServiceError::InvalidRequest(e.to_string()))?;
        let mut te: *mut FditQwen3Te = std::ptr::null_mut();
        // SAFETY: `c_te` is NUL-terminated; mode 2 = FDIT_TE_MODE_STREAM; `te` is an out-param.
        let rc = unsafe { (te_syms.create)(c_te.as_ptr(), FDIT_TE_MODE_STREAM, std::ptr::null(), 0, &mut te) };
        if rc != 0 || te.is_null() {
            return Err(ServiceError::Engine(format!(
                "fdit_qwen3_te_create failed (rc={rc}) for {te_model}"
            )));
        }
        // RAII: every early-return path below unloads + destroys the handle (no VRAM leak).
        let _te_guard = Qwen3TeGuard { syms: te_syms, ptr: te };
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
    if txt_len == 0
        || emb.len() != (txt_len as usize).saturating_mul(req.txt_dim as usize)
    {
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
