//! `ferrite-studio-core` — pure-Rust, GUI-free headless backend for **Ferrite Studio**.
//!
//! Zero GTK / WebKit dependencies so it compiles and tests 100% cleanly on headless Linux,
//! Windows MSVC, and CI runners. Shared verbatim between the Tauri v2 IPC shell (`src-tauri`)
//! and the embedded `127.0.0.1` local JSON/HTTP API ([`server::LocalHttpServer`]).

#![deny(clippy::all)]

pub mod color_grade;
pub mod cuda_rt;
pub mod ffi;
pub mod ideogram46;
pub mod lens_match;
pub mod pipeline;
pub mod prompt_cache;
pub mod qwen21_sculpt;
pub mod raw_import;
pub mod recipe;
pub mod server;
pub mod shot_store;
pub mod tokenizer;
pub mod v8_skin_roi;

use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::color_grade::{AutoBalanceResult, ProColorGrade, ProGradeRenderResponse};
use crate::cuda_rt::{VramInfo, global_cuda_runtime};
use crate::ffi::{DynamicEngine, EngineCapabilities, EngineMode, FditLoraFoldOptions, FfiError};
use crate::pipeline::{AuxPaths, AuxPathsPatch, GpuSession, LoadedModelsSummary};
use crate::prompt_cache::{DEFAULT_PROMPT_CACHE_BYTES, PromptCacheStats, PromptEmbeddingCache};
use crate::raw_import::ImportPhotoResponse;
use crate::recipe::{
    BeautyPreset, ClassifiedFile, DarkroomSliders, FerriteRecipe, FilmStock, MINIMAX_H3_MIN_PIXELS,
    OpticalPreset, RecipeError, classify_dropped_file, default_pop_strength,
};
use crate::shot_store::{ShotStore, StoredShot};
use crate::tokenizer::{PromptTemplate, TokenizerBridge, TokenizerMode};

/// Wave FD-W11d PramaLLC/BEN3 foreground-matting DTOs (defined in [`crate::pipeline`]).
pub use crate::pipeline::{Ben3MattingRequest, Ben3MattingResponse};

/// Wave FD-W24b safe RAII wrappers over the FD-Q21 tokenizer / Qwen-Image-2.1 E2E pipeline /
/// V7 optical sculpt engines (defined in [`crate::qwen21_sculpt`]).
pub use crate::qwen21_sculpt::{
    OpticalSculptPreset, QWEN21_MAX_REFS, Qwen21ControlInput, Qwen21ModelPaths, Qwen21RefImage,
    Qwen21RunParams, Qwen21Tokenizer, apply_optical_sculpt_rgb_f32,
    optical_sculpt_config_for_preset, run_qwen21_pipeline_rgb_f32,
};

/// Wave FD-W33d safe RAII wrappers over the native Zero-Python Ideogram 4.6 Dev stack
/// (defined in [`crate::ideogram46`]).
pub use crate::ideogram46::{
    IDEGRAM46_MIN_DIM, IDEGRAM46_TAP_LAYERS, Ideogram46ModelPaths, ideogram46_snapback_ex_rgb8,
    ideogram46_snapback_rgb8, resolve_ideogram46_te, resolve_ideogram46_tokenizer,
    resolve_ideogram46_vae, run_ideogram46_pipeline_ex_rgb_f32, run_ideogram46_pipeline_rgb_f32,
};

/// Wave FD-W25f safe RAII wrappers over the V8 skin-blotch evening & ROI chain-lock / protect-mask
/// engines (defined in [`crate::v8_skin_roi`]).
pub use crate::v8_skin_roi::{
    FDIT_ROI_MAX_SHAPES, ProtectedShape, SkinBlotchV8Preset, apply_skin_blotch_v8_rgb_f32,
    generate_roi_protect_mask_f32, restore_roi_chain_lock_f32, restore_roi_chain_lock_u8,
    skin_blotch_v8_config_for_preset,
};

/// Wave FD-W25i safe RAII wrappers over the FD-W25g pure-CUDA optical lens-match engines
/// (defined in [`crate::lens_match`]).
pub use crate::lens_match::{
    LensMatchPreset, apply_lens_match_rgb_f32, lens_match_config_for_preset,
};

pub const STUDIO_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Built-in model preset metadata displayed in the TopBar model picker.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelDescriptor {
    pub id: String,
    pub label: String,
    pub license: String,
    pub default_quant: String,
    pub default_steps: u32,
    #[serde(default = "default_model_dim")]
    pub default_width: u32,
    #[serde(default = "default_model_dim")]
    pub default_height: u32,
    /// Optional official minimum pixel count (e.g. `2048 * 2048` = 4 MP for MiniMax H3).
    #[serde(default)]
    pub min_recommended_px: Option<u64>,
    pub arch: String,
    pub supports_kv_ref: bool,
    pub local_path: Option<String>,
    pub registered: bool,
}

const fn default_model_dim() -> u32 {
    1024
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthResponse {
    pub status: String,
    pub version: String,
    pub engine_mode: EngineMode,
    pub tokenizer_mode: TokenizerMode,
    pub prompt_cache: PromptCacheStats,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassifyRequest {
    pub paths: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DarkroomPreviewRequest {
    pub sliders: DarkroomSliders,
    pub film_stock: FilmStock,
    #[serde(default)]
    pub beauty_preset: BeautyPreset,
    #[serde(default)]
    pub optical_preset: OpticalPreset,
    #[serde(default = "default_pop_strength")]
    pub pop_strength: f32,
    #[serde(default)]
    pub lut_cube: Option<String>,
    #[serde(default = "default_lut_strength")]
    pub lut_strength: f32,
    /// Optional stored-shot id whose raw linear RGB should be GPU-graded for a live preview.
    #[serde(default)]
    pub shot_id: Option<String>,
}

const fn default_lut_strength() -> f32 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DarkroomParamsDto {
    pub texture: f32,
    pub atmosphere: f32,
    pub film_grade: f32,
    pub high_boost: f32,
    pub mid_atten: f32,
    pub mid_chroma_atten: f32,
    pub grain_strength: f32,
    pub grain_softness: f32,
    pub bloom_strength: f32,
    pub bloom_threshold: f32,
    pub halation_strength: f32,
    pub halation_threshold: f32,
    pub film_stock_id: i32,
    pub film_stock_label: String,
    pub beauty_preset: BeautyPreset,
    pub optical_preset: OpticalPreset,
    pub enable_3dpop: bool,
    pub pop_strength: f32,
    pub pop_k_b3: f32,
    pub pop_k_b4: f32,
    pub pop_toe_s: f32,
    pub lut_active: bool,
    pub engine_mode: EngineMode,
    /// `None` in offline mode (never fakes GPU kernel timing).
    pub elapsed_ms: Option<f64>,
    /// Base64 PNG of the graded preview (populated when a live GPU Darkroom run occurred).
    #[serde(default)]
    pub preview_png_b64: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerateResponse {
    pub id: String,
    pub engine_mode: EngineMode,
    pub prompt_cache_hit: bool,
    /// `None` in offline mode — real wall latency is reported only when `ferrite_dit` executes.
    pub elapsed_ms: Option<f64>,
    pub te_elapsed_ms: Option<f64>,
    pub recipe: FerriteRecipe,
    pub darkroom: DarkroomParamsDto,
    pub prompt_cache: PromptCacheStats,
    pub message: String,
    /// Base64 PNG preview of the generated shot (live CUDA mode only).
    #[serde(default)]
    pub preview_png_b64: Option<String>,
    /// Output width in pixels (live CUDA mode only).
    #[serde(default)]
    pub width: Option<u32>,
    /// Output height in pixels (live CUDA mode only).
    #[serde(default)]
    pub height: Option<u32>,
    /// SHA-256 of the preview bytes (live CUDA mode only).
    #[serde(default)]
    pub sha256: Option<String>,
}

/// Wave FD-W6b-2 REAL AlphaAnything matting request: decode `input_path` RGB8, run the
/// AlphaAnything alpha decoder + optional He 2013 guided filter / Germer 2020 MLFE defringe, and
/// write a straight-alpha RGBA PNG to `output_path`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlphaMattingRequest {
    pub input_path: String,
    pub output_path: String,
    pub alpha_decoder_path: String,
    #[serde(default = "default_guided_radius")]
    pub guided_radius: i32,
    #[serde(default = "default_guided_eps")]
    pub guided_eps: f32,
    #[serde(default)]
    pub defringe_mlfe: bool,
}

const fn default_guided_radius() -> i32 {
    8
}

const fn default_guided_eps() -> f32 {
    1e-3
}

impl AlphaMattingRequest {
    /// Fail-closed validation: finite positive params + existing input/decoder files.
    pub fn validate(&self) -> Result<(), ServiceError> {
        if !(1..=64).contains(&self.guided_radius) {
            return Err(ServiceError::InvalidRequest(
                "guided_radius must be in [1, 64]".into(),
            ));
        }
        if !self.guided_eps.is_finite() || self.guided_eps <= 0.0 || self.guided_eps > 1.0 {
            return Err(ServiceError::InvalidRequest(
                "guided_eps must be finite and in (0.0, 1.0]".into(),
            ));
        }
        if self.input_path.is_empty() || !Path::new(&self.input_path).is_file() {
            return Err(ServiceError::MissingAsset(format!(
                "alpha matting input: {}",
                self.input_path
            )));
        }
        if self.alpha_decoder_path.is_empty() || !Path::new(&self.alpha_decoder_path).is_file() {
            return Err(ServiceError::MissingAsset(format!(
                "alpha decoder checkpoint: {}",
                self.alpha_decoder_path
            )));
        }
        if self.output_path.is_empty() {
            return Err(ServiceError::InvalidRequest(
                "output_path must be non-empty".into(),
            ));
        }
        Ok(())
    }
}

/// Wave FD-W6b-2 REAL AlphaAnything matting result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlphaMattingResult {
    pub output_path: String,
    pub width: u32,
    pub height: u32,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoraSpecInput {
    pub path: String,
    pub strength: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoraDryRunRequest {
    pub base_path: String,
    pub loras: Vec<LoraSpecInput>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoraDryRunResponse {
    pub ok: bool,
    pub engine_mode: EngineMode,
    pub mapped_count: Option<i32>,
    pub unmapped_count: Option<i32>,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoraFoldRequest {
    pub base_path: String,
    pub loras: Vec<LoraSpecInput>,
    pub out_path: String,
    #[serde(default)]
    pub allow_unmapped: bool,
    #[serde(default)]
    pub force_cpu: bool,
    #[serde(default)]
    pub seed: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoraFoldResponse {
    pub ok: bool,
    pub engine_mode: EngineMode,
    pub out_path: String,
    pub mapped_count: Option<i32>,
    pub unmapped_count: Option<i32>,
    pub i8_layers_folded: Option<i32>,
    pub min_cos: Option<f64>,
    pub elapsed_ms: Option<f64>,
    pub out_size_bytes: Option<u64>,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecipeExportRequest {
    pub recipe: FerriteRecipe,
    #[serde(default)]
    pub save_path: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecipeExportResponse {
    pub json: String,
    pub saved_path: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecipeImportRequest {
    #[serde(default)]
    pub json: Option<String>,
    #[serde(default)]
    pub path: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExportFormat {
    Png8,
    Jpg95,
    /// Maximum-quality HQ JPEG at quality 100 (Wave FD-S2).
    #[serde(rename = "jpg100")]
    Jpg100,
    Exr16,
    RecipeJson,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportImageRequest {
    pub format: ExportFormat,
    pub out_path: String,
    pub recipe: FerriteRecipe,
    /// Optional stored-shot id to export; falls back to the most-recent shot when `None`.
    #[serde(default)]
    pub shot_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportImageResponse {
    pub ok: bool,
    pub engine_mode: EngineMode,
    pub format: ExportFormat,
    pub out_path: String,
    pub message: String,
}

#[derive(Debug, Error)]
pub enum ServiceError {
    #[error(transparent)]
    Recipe(#[from] RecipeError),
    #[error("{0}")]
    InvalidRequest(String),
    /// A live CUDA / C ABI execution failure.
    #[error("{0}")]
    Engine(String),
    /// A required model asset (DiT / VAE / TE / tokenizer) is not registered or resolvable.
    #[error("missing asset: {0}")]
    MissingAsset(String),
    /// The denoising progress callback returned `false`, cancelling the run.
    #[error("cancelled")]
    Cancelled,
}

impl From<FfiError> for ServiceError {
    fn from(e: FfiError) -> Self {
        ServiceError::Engine(e.to_string())
    }
}

/// Binary preview encoding for [`StudioService::render_darkroom_bytes`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PreviewFormat {
    Png,
    Jpeg,
    Webp,
}

/// Snapshot telemetry for the [`ShotStore`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShotStoreStats {
    pub entries: usize,
    pub used_bytes: usize,
    pub max_bytes: usize,
}

/// One classified asset discovered by [`StudioService::scan_models_dir`] (Wave FD-S1).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScannedModelAsset {
    pub path: String,
    /// Asset kind: `dit` / `vae` / `text_encoder` / `tokenizer` / `moge2` / `ben3` /
    /// `seedvr2` / `seedvr2_vae` / `qwen21_dit` / `qwen21_vae` / `qwen21_te` / `qwen21_fun_ctrl`.
    pub kind: String,
}

/// Result of a bounded model-directory auto-scan (depth <= 3, max 4096 files).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScanModelsResponse {
    pub scanned_files: usize,
    /// `true` when the 4096-file cap truncated the walk.
    pub truncated: bool,
    pub assets: Vec<ScannedModelAsset>,
    /// Full model catalog AFTER auto-registration of every discovered asset.
    pub models: Vec<ModelDescriptor>,
}

/// Classify one candidate model file by filename heuristics (`None` => not a model asset).
fn classify_model_asset(path: &Path) -> Option<(&'static str, Option<&'static str>)> {
    let name = crate::recipe::portable_file_name(&path.to_string_lossy()).to_lowercase();
    let is_json = name.ends_with(".json");
    if !(name.ends_with(".safetensors")
        || name.ends_with(".gguf")
        || name.ends_with(".bin")
        || is_json)
    {
        return None;
    }
    // Only tokenizer JSON files are assets — `config.json` / `model_index.json` etc. are not.
    if is_json && !name.contains("tokenizer") {
        return None;
    }
    if name.contains("tokenizer") {
        Some(("tokenizer", None))
    } else if name.contains("ben3") {
        Some(("ben3", None))
    } else if name.contains("moge") {
        Some(("moge2", None))
    } else if name.contains("seedvr2") {
        Some((
            if name.contains("vae") {
                "seedvr2_vae"
            } else {
                "seedvr2"
            },
            Some("seedvr2-7b-sharp"),
        ))
    } else if name.contains("ideogram46")
        || name.contains("ideogram-4.6")
        || name.contains("ideogram_46")
    {
        // Ideogram 4.6 Dev assets split into the dedicated VAE slot vs the DiT checkpoint.
        Some((
            if name.contains("vae") {
                "ideogram46_vae"
            } else {
                "ideogram46_dit"
            },
            Some("ideogram-4.6-dev"),
        ))
    } else if name.contains("fun_ctrl")
        || name.contains("fun_controlnet")
        || name.contains("qwen21")
        || name.contains("qwen_image_2_1")
        || name.contains("qwen_image_2.1")
        || name.contains("qwen-image-2.1")
    {
        Some((
            if name.contains("vae") {
                "qwen21_vae"
            } else if name.contains("text_encoder") || name.contains("_te") {
                "qwen21_te"
            } else if name.contains("fun_ctrl") || name.contains("fun_controlnet") {
                "qwen21_fun_ctrl"
            } else {
                "qwen21_dit"
            },
            Some("qwen-image-2.1"),
        ))
    } else if name.contains("text_encoder")
        || name.contains("_te.")
        || name.starts_with("te_")
        || name.contains("qwen3")
    {
        Some(("text_encoder", None))
    } else if name.contains("vae") {
        // Branch-specific VAE checkpoints register onto their dedicated AuxPaths slots.
        Some((
            if name.contains("zimage") || name.contains("z_image") {
                "zimage_vae"
            } else if name.contains("minimax") {
                "minimax_vae"
            } else {
                "vae"
            },
            None,
        ))
    } else {
        // Built-in DiT filenames map onto their catalog presets; anything else is a custom DiT.
        Some((
            "dit",
            if name.contains("flux3") {
                Some("flux3-klein-sd")
            } else if name.contains("flux2") || name.contains("klein") {
                Some("flux2-klein-9b")
            } else if name.contains("z_image") || name.contains("zimage") {
                Some("z-image-turbo")
            } else if name.contains("minimax") {
                Some("minimax-h3")
            } else {
                None
            },
        ))
    }
}

/// Register (or update) a scanned model checkpoint against the live catalog — mirrors
/// [`StudioService::register_model_path`] but operates on an already-locked [`ServiceState`].
fn register_scanned_model(models: &mut Vec<ModelDescriptor>, id: &str, path: String) {
    if let Some(m) = models.iter_mut().find(|m| m.id == id) {
        m.local_path = Some(path);
        m.registered = true;
    } else {
        let name = crate::recipe::portable_file_name(&path).to_string();
        let is_flux3 = id.contains("flux3") || name.to_ascii_lowercase().contains("flux3");
        models.push(ModelDescriptor {
            id: id.to_string(),
            label: name,
            license: "Local".into(),
            default_quant: "auto".into(),
            default_steps: 4,
            default_width: 1024,
            default_height: 1024,
            min_recommended_px: None,
            arch: if is_flux3 {
                "flux3".into()
            } else {
                "flux2".into()
            },
            supports_kv_ref: !is_flux3,
            local_path: Some(path),
            registered: true,
        });
    }
}

struct ServiceState {
    /// Lazily-loaded C handles; MUST be declared BEFORE `engine` so `Drop` frees every handle
    /// through still-live library symbols (zero use-after-`dlclose`).
    gpu_session: GpuSession,
    engine: DynamicEngine,
    prompt_cache: PromptEmbeddingCache,
    tokenizer: TokenizerBridge,
    models: Vec<ModelDescriptor>,
    seq_counter: u64,
    shot_store: ShotStore,
    aux_paths: AuxPaths,
}

impl Drop for ServiceState {
    fn drop(&mut self) {
        // Destroy every resident C handle BEFORE the engine library is dropped/dlclose'd.
        let ServiceState {
            gpu_session,
            engine,
            ..
        } = self;
        gpu_session.unload_all(engine);
    }
}

/// Thread-safe application service powering both Tauri IPC commands and the `127.0.0.1` HTTP API.
pub struct StudioService {
    state: Mutex<ServiceState>,
}

impl Default for StudioService {
    fn default() -> Self {
        Self::new_auto()
    }
}

fn builtin_models() -> Vec<ModelDescriptor> {
    vec![
        ModelDescriptor {
            id: "klein-4b".into(),
            label: "Klein 4B · Apache-2.0".into(),
            license: "Apache-2.0".into(),
            default_quant: "nvfp4".into(),
            default_steps: 4,
            default_width: 1024,
            default_height: 1024,
            min_recommended_px: None,
            arch: "flux2".into(),
            supports_kv_ref: true,
            local_path: None,
            registered: false,
        },
        ModelDescriptor {
            id: "klein-9b-kv".into(),
            label: "Klein 9B KV".into(),
            license: "FLUX.2 Non-Commercial".into(),
            default_quant: "nvfp4".into(),
            default_steps: 4,
            default_width: 1024,
            default_height: 1024,
            min_recommended_px: None,
            arch: "flux2".into(),
            supports_kv_ref: true,
            local_path: None,
            registered: false,
        },
        ModelDescriptor {
            id: "flux3".into(),
            label: "FLUX.3".into(),
            license: "FLUX.3".into(),
            default_quant: "nvfp4".into(),
            default_steps: 4,
            default_width: 1024,
            default_height: 1024,
            min_recommended_px: None,
            arch: "flux3".into(),
            supports_kv_ref: false,
            local_path: None,
            registered: false,
        },
        ModelDescriptor {
            id: "dev-32b".into(),
            label: "Dev 32B".into(),
            license: "FLUX.2 Non-Commercial".into(),
            default_quant: "w4a8".into(),
            default_steps: 20,
            default_width: 1024,
            default_height: 1024,
            min_recommended_px: None,
            arch: "flux2".into(),
            supports_kv_ref: true,
            local_path: None,
            registered: false,
        },
        ModelDescriptor {
            id: "seedvr2-7b-sharp".into(),
            label: "SeedVR2 7B-sharp".into(),
            license: "Apache-2.0".into(),
            default_quant: "convrot_int8".into(),
            default_steps: 1,
            default_width: 1024,
            default_height: 1024,
            min_recommended_px: None,
            arch: "seedvr2".into(),
            supports_kv_ref: false,
            local_path: None,
            registered: false,
        },
        ModelDescriptor {
            id: "minimax-h3".into(),
            label: "MiniMax H3 · 4 MP".into(),
            license: "Community".into(),
            default_quant: "w4a8".into(),
            default_steps: 6,
            default_width: 2048,
            default_height: 2048,
            min_recommended_px: Some(MINIMAX_H3_MIN_PIXELS),
            arch: "h3".into(),
            supports_kv_ref: false,
            local_path: None,
            registered: false,
        },
        ModelDescriptor {
            id: "qwen-image-2.1".into(),
            label: "Qwen-Image 2.1 · Apache-2.0".into(),
            license: "Apache-2.0".into(),
            default_quant: "bf16".into(),
            default_steps: 20,
            default_width: 1024,
            default_height: 1024,
            min_recommended_px: None,
            arch: "qwen21".into(),
            supports_kv_ref: true,
            local_path: None,
            registered: false,
        },
    ]
}

// NOTE (Wave FD-W33d): `ideogram-4.6-dev` is NOT a static built-in preset — like `z-image-turbo`,
// it is appended to the live catalog by [`StudioService::with_engine_and_cache_bytes`] /
// [`StudioService::attach_library`] whenever the attached library exports the `fdit_ideogram46_*`
// capability group (see [`ideogram46_model_descriptor`]), keeping the offline catalog stable.

/// Z-Image Turbo catalog entry (Wave FD-W7b): appended to the model catalog whenever the
/// attached `ferrite_dit` library exports the `fdit_zimage_*` capability group, keeping the
/// offline built-in catalog at the six historical presets while still registering Z-Image
/// Turbo (Apache-2.0, 8 CFG-free Turbo steps, Qwen3-4B TE, 16-ch FLUX.1/Z-Image VAE) cleanly.
fn zimage_model_descriptor() -> ModelDescriptor {
    ModelDescriptor {
        id: "z-image-turbo".into(),
        label: "Z-Image Turbo · 6B S3-DiT".into(),
        license: "Apache-2.0".into(),
        default_quant: "sage_int8".into(),
        default_steps: 8,
        default_width: 1024,
        default_height: 1024,
        min_recommended_px: None,
        arch: "z-image".into(),
        supports_kv_ref: false,
        local_path: None,
        registered: false,
    }
}

/// Ideogram 4.6 Dev catalog entry (Wave FD-W33d): appended to the model catalog whenever the
/// attached `ferrite_dit` library exports the `fdit_ideogram46_*` capability group — mirrors the
/// `qwen-image-2.1` preset cleanly (Apache-2.0, 12 V4_6_TURBO_12 Euler steps, INT8 ConvRot
/// quantization, Qwen3-VL-8B TE, dedicated raw-32ch Ideogram 4.6 VAE).
pub fn ideogram46_model_descriptor() -> ModelDescriptor {
    ModelDescriptor {
        id: "ideogram-4.6-dev".into(),
        label: "Ideogram 4.6 Dev · Apache-2.0".into(),
        license: "Apache-2.0".into(),
        default_quant: "int8".into(),
        default_steps: 12,
        default_width: 1024,
        default_height: 1024,
        min_recommended_px: None,
        arch: "ideogram46".into(),
        supports_kv_ref: true,
        local_path: None,
        registered: false,
    }
}

impl StudioService {
    /// Create a service that auto-probes `ferrite_dit.dll` / `libferrite_dit.so` and degrades
    /// transparently to `engine_mode: "offline"` if unavailable.
    pub fn new_auto() -> Self {
        Self::with_engine(DynamicEngine::probe_auto())
    }

    /// Create a service pinned to a deterministic offline [`DynamicEngine`] (never probes disk for
    /// `ferrite_dit.dll` / `libferrite_dit.so`); used by embedded-loopback tests and headless hosts.
    pub fn new_offline() -> Self {
        Self::with_engine(DynamicEngine::offline(
            "new_offline host has no ferrite_dit library",
        ))
    }

    pub fn with_engine(engine: DynamicEngine) -> Self {
        Self::with_engine_and_cache_bytes(engine, DEFAULT_PROMPT_CACHE_BYTES)
    }

    pub fn with_engine_and_cache_bytes(engine: DynamicEngine, cache_bytes: usize) -> Self {
        // Register Z-Image Turbo in the model catalog only when the live library exports it.
        let mut models = builtin_models();
        if engine.capabilities().has_z_image {
            models.push(zimage_model_descriptor());
        }
        // Register Ideogram 4.6 Dev in the model catalog only when the live library exports it.
        if engine.capabilities().has_ideogram46 {
            models.push(ideogram46_model_descriptor());
        }
        Self {
            state: Mutex::new(ServiceState {
                gpu_session: GpuSession::default(),
                engine,
                prompt_cache: PromptEmbeddingCache::new(cache_bytes),
                tokenizer: TokenizerBridge::unloaded(),
                models,
                seq_counter: 0,
                shot_store: ShotStore::default_sized(),
                aux_paths: AuxPaths::default(),
            }),
        }
    }

    /// Attach or reload `ferrite_dit` from an explicit path (e.g. user dropped `ferrite_dit.dll`).
    pub fn attach_library(&self, path: &Path) -> EngineCapabilities {
        let mut st = self.state.lock().expect("studio state poisoned");
        // Free every resident handle through the OLD library's symbols before swapping engines.
        let ServiceState {
            gpu_session,
            engine,
            ..
        } = &mut *st;
        gpu_session.unload_all(engine);
        st.engine = DynamicEngine::probe_explicit(path);
        // Register Z-Image Turbo in the catalog when the newly attached library exports the
        // `fdit_zimage_*` capability group (idempotent: never duplicates an existing entry).
        if st.engine.capabilities().has_z_image
            && !st.models.iter().any(|m| m.id == "z-image-turbo")
        {
            st.models.push(zimage_model_descriptor());
        }
        // Register Ideogram 4.6 Dev when the newly attached library exports the `fdit_ideogram46_*`
        // capability group (idempotent: never duplicates an existing entry).
        if st.engine.capabilities().has_ideogram46
            && !st.models.iter().any(|m| m.id == "ideogram-4.6-dev")
        {
            st.models.push(ideogram46_model_descriptor());
        }
        st.engine.capabilities().clone()
    }

    /// Load a HuggingFace `tokenizer.json` for native zero-Python prompt tokenization.
    pub fn load_tokenizer(&self, path: &Path) -> Result<TokenizerMode, ServiceError> {
        let bridge = TokenizerBridge::from_file(path)
            .map_err(|e| ServiceError::InvalidRequest(e.to_string()))?;
        let mode = bridge.mode();
        let mut st = self.state.lock().expect("studio state poisoned");
        st.tokenizer = bridge;
        Ok(mode)
    }

    /// Register a local `.safetensors` model checkpoint against a built-in preset or as custom.
    pub fn register_model_path(&self, id: &str, path: String) -> Vec<ModelDescriptor> {
        let mut st = self.state.lock().expect("studio state poisoned");
        if let Some(m) = st.models.iter_mut().find(|m| m.id == id) {
            m.local_path = Some(path);
            m.registered = true;
        } else {
            let name = crate::recipe::portable_file_name(&path).to_string();
            st.models.push(ModelDescriptor {
                id: id.to_string(),
                label: name,
                license: "Local".into(),
                default_quant: "auto".into(),
                default_steps: 4,
                default_width: 1024,
                default_height: 1024,
                min_recommended_px: None,
                arch: "flux2".into(),
                supports_kv_ref: true,
                local_path: Some(path),
                registered: true,
            });
        }
        st.models.clone()
    }

    pub fn health(&self) -> HealthResponse {
        let st = self.state.lock().expect("studio state poisoned");
        HealthResponse {
            status: "ok".into(),
            version: STUDIO_VERSION.into(),
            engine_mode: st.engine.capabilities().engine_mode,
            tokenizer_mode: st.tokenizer.mode(),
            prompt_cache: st.prompt_cache.stats(),
        }
    }

    pub fn capabilities(&self) -> EngineCapabilities {
        let st = self.state.lock().expect("studio state poisoned");
        st.engine.capabilities().clone()
    }

    pub fn list_models(&self) -> Vec<ModelDescriptor> {
        let st = self.state.lock().expect("studio state poisoned");
        st.models.clone()
    }

    pub fn classify_files(&self, paths: &[String]) -> Vec<ClassifiedFile> {
        paths.iter().map(|p| classify_dropped_file(p)).collect()
    }

    pub fn darkroom_preview(&self, req: &DarkroomPreviewRequest) -> DarkroomParamsDto {
        let mut st = self.state.lock().expect("studio state poisoned");
        let mut dto = build_darkroom_dto(
            &st.engine,
            req.sliders,
            req.film_stock,
            req.beauty_preset,
            req.optical_preset,
            req.pop_strength,
            req.lut_cube.is_some() && req.lut_strength > 0.0,
        );

        // Live GPU Darkroom when online AND the referenced shot carries raw linear RGB.
        // Clone the shot out first so the store borrow ends before touching `st.engine`.
        let stored_shot = req
            .shot_id
            .as_deref()
            .and_then(|id| st.shot_store.get(id).cloned());
        if st.engine.capabilities().engine_mode == EngineMode::Cuda
            && let Some(shot) = stored_shot
            && let Some(raw) = shot.raw_linear_rgb_f32.clone()
        {
            // Grade with the REQUEST's sliders / film stock / presets (not the stored recipe).
            let mut grading_recipe = shot.recipe.clone();
            grading_recipe.sliders = req.sliders;
            grading_recipe.film_stock = req.film_stock;
            grading_recipe.beauty_preset = req.beauty_preset;
            grading_recipe.optical_preset = req.optical_preset;
            grading_recipe.pop_strength = req.pop_strength;
            let started = Instant::now();
            if let Ok(rgb8) = pipeline::apply_darkroom_f32(
                &st.engine,
                &raw,
                shot.width,
                shot.height,
                &grading_recipe,
                req.lut_cube.as_deref(),
                req.lut_strength,
            ) {
                dto.elapsed_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
                dto.preview_png_b64 =
                    pipeline::preview_png_b64(&rgb8, shot.width, shot.height).ok();
            }
            // Err path: honest fallback — DTO-only telemetry keeps elapsed_ms None.
        }
        dto
    }

    /// Render a stored shot through GPU Darkroom into binary bytes (Wave 3 `/v1/darkroom/render`).
    ///
    /// Returns `(encoded_bytes, elapsed_ms)`. The request's grading sliders / film stock override
    /// the shot's stored recipe for this render pass.
    pub fn render_darkroom_bytes(
        &self,
        shot_id: &str,
        req: &DarkroomPreviewRequest,
        format: PreviewFormat,
    ) -> Result<(Vec<u8>, f64), ServiceError> {
        let mut st = self.state.lock().expect("studio state poisoned");
        let shot = st
            .shot_store
            .get(shot_id)
            .cloned()
            .ok_or_else(|| ServiceError::MissingAsset(format!("shot {shot_id}")))?;
        let raw = shot
            .raw_linear_rgb_f32
            .clone()
            .ok_or_else(|| ServiceError::MissingAsset("raw linear RGB".into()))?;
        let mut graded_recipe = shot.recipe.clone();
        graded_recipe.sliders = req.sliders;
        graded_recipe.film_stock = req.film_stock;
        graded_recipe.beauty_preset = req.beauty_preset;
        graded_recipe.optical_preset = req.optical_preset;
        graded_recipe.pop_strength = req.pop_strength;

        let started = Instant::now();
        let rgb8 = pipeline::apply_darkroom_f32(
            &st.engine,
            &raw,
            shot.width,
            shot.height,
            &graded_recipe,
            req.lut_cube.as_deref(),
            req.lut_strength,
        )?;
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        let bytes = encode_preview(&rgb8, shot.width, shot.height, format)?;
        Ok((bytes, elapsed_ms))
    }

    /// Validate recipe, probe the Prompt Embedding LRU cache, and invoke `ferrite_dit` when loaded.
    /// In offline mode returns honest `engine_mode: "offline"` and `elapsed_ms: None` (never fakes
    /// CUDA latency numbers).
    pub fn generate(&self, recipe: FerriteRecipe) -> Result<GenerateResponse, ServiceError> {
        self.generate_with_progress(recipe, None)
    }

    /// [`generate`] plus an optional per-step progress callback (returning `false` cancels the run
    /// with [`ServiceError::Cancelled`], dropping every device buffer / sampler guard cleanly).
    pub fn generate_with_progress(
        &self,
        recipe: FerriteRecipe,
        progress_cb: Option<&mut dyn FnMut(pipeline::StepProgress) -> bool>,
    ) -> Result<GenerateResponse, ServiceError> {
        recipe.validate()?;
        let mut st = self.state.lock().expect("studio state poisoned");
        // Auto-load the HuggingFace tokenizer from FERRITE_DIT_TOKENIZER when none was attached.
        if st.tokenizer.mode() == TokenizerMode::Unloaded
            && let Ok(tok_path) = std::env::var("FERRITE_DIT_TOKENIZER")
            && let Ok(bridge) = TokenizerBridge::from_file(Path::new(&tok_path))
        {
            st.tokenizer = bridge;
        }
        st.seq_counter += 1;
        let seq = st.seq_counter;
        let shot_id = format!("shot-{:04}-{}", st.seq_counter, recipe.seed % 100_000);

        let darkroom = build_darkroom_dto(
            &st.engine,
            recipe.sliders,
            recipe.film_stock,
            recipe.beauty_preset,
            recipe.optical_preset,
            recipe.pop_strength,
            recipe.lut_cube.is_some(),
        );

        let caps = st.engine.capabilities().clone();
        if caps.engine_mode == EngineMode::Offline {
            // Optional pure-Rust tokenizer dry validation if a tokenizer.json was attached.
            let tok_note = if st.tokenizer.mode() == TokenizerMode::HuggingFace {
                match st
                    .tokenizer
                    .encode(&recipe.prompt, PromptTemplate::Flux2KleinQwen3, 64)
                {
                    Ok(enc) => format!(" (tokenized {} tokens)", enc.real_tokens),
                    Err(_) => String::new(),
                }
            } else {
                String::new()
            };
            // Populate a tiny 0-byte sentinel only when live TE embeddings aren't present?
            // No — keep prompt cache honest: record only real encoded payload sizes in CUDA mode,
            // leaving `used_bytes == 0` when offline so telemetry never exaggerates memory usage.
            let cache_stats = st.prompt_cache.stats();
            return Ok(GenerateResponse {
                id: shot_id,
                engine_mode: EngineMode::Offline,
                prompt_cache_hit: false,
                elapsed_ms: None,
                te_elapsed_ms: None,
                recipe,
                darkroom,
                prompt_cache: cache_stats,
                message: format!(
                    "Engine offline — attach {} to execute CUDA inference{tok_note}.",
                    caps.platform_library_name
                ),
                preview_png_b64: None,
                width: None,
                height: None,
                sha256: None,
            });
        }

        // Library is attached: resolve the registered checkpoint for the selected model.
        let dit_path = st
            .models
            .iter()
            .find(|m| m.id == recipe.model)
            .and_then(|m| m.local_path.clone());
        let Some(dit_path) = dit_path else {
            let message = format!(
                "CUDA library attached ({}), drop a .safetensors checkpoint for '{}' to run live denoising.",
                caps.library_path.as_deref().unwrap_or("ferrite_dit"),
                recipe.model
            );
            let cache_stats = st.prompt_cache.stats();
            return Ok(GenerateResponse {
                id: shot_id,
                engine_mode: caps.engine_mode,
                prompt_cache_hit: false,
                elapsed_ms: None,
                te_elapsed_ms: None,
                recipe,
                darkroom,
                prompt_cache: cache_stats,
                message,
                preview_png_b64: None,
                width: None,
                height: None,
                sha256: None,
            });
        };

        // Resolve the selected model's architecture for native branch routing (Wave FD-S2).
        let model_arch = st
            .models
            .iter()
            .find(|m| m.id == recipe.model)
            .map_or_else(String::new, |m| m.arch.clone());

        let ServiceState {
            engine,
            gpu_session,
            prompt_cache,
            tokenizer,
            aux_paths,
            shot_store,
            ..
        } = &mut *st;

        // ---- MiniMax H3 routing: NEVER enter the FLUX pipeline ---------------------------------
        if recipe.model == "minimax-h3" {
            // Evict any resident FLUX handles so the H3 Refiner/DiT never co-reside in VRAM.
            gpu_session.unload_all(engine);
            let mm_req = pipeline::MinimaxH3Request {
                width: recipe.width,
                height: recipe.height,
                txt_dim: 5120,
                txt_len: 0,
                txt_embeddings_f32: Vec::new(),
                prompt: recipe.prompt.clone(),
                seed: recipe.seed,
            };
            let te_path = aux_paths.resolve_te();
            // MiniMax H3 uses its OWN VAE checkpoint only (never the FLUX.2 VAE fallback).
            let vae_path = aux_paths.minimax_vae_path.clone();
            return pipeline::generate_minimax_h3(
                engine,
                shot_store,
                &mm_req,
                Some(&dit_path),
                vae_path.as_deref(),
                te_path.as_deref(),
                Some(tokenizer),
                seq,
            );
        }

        // ---- Qwen-Image-2.1 routing: native FD-Q21 zero-Python E2E pipeline (Wave FD-S2) --------
        if recipe.model == "qwen-image-2.1" || model_arch == "qwen21" {
            // Smart VRAM auto-eviction: free every resident FLUX / Z-Image / MoGe2 / BEN3 handle so
            // the Qwen-Image-2.1 stack never co-resides on 12-16 GB GPUs.
            gpu_session.unload_all(engine);
            // Fail closed when any required Qwen-Image-2.1 asset is unregistered / unresolvable.
            let vae_path = aux_paths.resolve_qwen21_vae().ok_or_else(|| {
                ServiceError::MissingAsset("qwen-image-2.1 VAE checkpoint".to_string())
            })?;
            let te_path = aux_paths.resolve_qwen21_te().ok_or_else(|| {
                ServiceError::MissingAsset("qwen-image-2.1 text encoder checkpoint".to_string())
            })?;
            let tokenizer_dir = aux_paths.resolve_qwen21_tokenizer().ok_or_else(|| {
                ServiceError::MissingAsset("qwen-image-2.1 tokenizer directory".to_string())
            })?;
            let fun_ctrl_path = aux_paths.resolve_qwen21_fun_ctrl();
            let ctrl_strength = f32::from(fun_ctrl_path.is_some());
            let paths = Qwen21ModelPaths {
                dit: std::path::PathBuf::from(&dit_path),
                te: std::path::PathBuf::from(&te_path),
                vae: std::path::PathBuf::from(&vae_path),
                lora: None,
                fun_ctrl: fun_ctrl_path.map(std::path::PathBuf::from),
                tokenizer_dir: std::path::PathBuf::from(&tokenizer_dir),
            };
            // Pipeline dims must be non-zero multiples of 16; round down defensively.
            let width = (recipe.width / 16) * 16;
            let height = (recipe.height / 16) * 16;
            if width == 0 || height == 0 {
                return Err(ServiceError::InvalidRequest(
                    "qwen-image-2.1 output dims must be at least 16x16".into(),
                ));
            }
            let params = Qwen21RunParams {
                width,
                height,
                num_steps: i32::try_from(recipe.steps.clamp(1, 100))
                    .map_err(|_| ServiceError::InvalidRequest("steps overflow".to_string()))?,
                out_channels: 3,
                cfg_scale: 1.0,
                shift: 3.0,
                lora_strength: 0.0,
                ctrl_strength,
                seed: recipe.seed,
                use_prefix_cache: false,
                vae_tile_size_px: 0,
                is_turbo: true,
            };
            let uncond_opt =
                (!recipe.negative_prompt.is_empty()).then_some(recipe.negative_prompt.as_str());
            let started = Instant::now();
            let linear = run_qwen21_pipeline_rgb_f32(
                engine,
                &paths,
                &params,
                &recipe.prompt,
                uncond_opt,
                &[],
                None,
            )
            .map_err(ServiceError::Engine)?;
            let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
            let rgb8 = shot_store::f32_linear_to_srgb_rgb8(&linear, width, height)
                .map_err(|e| ServiceError::InvalidRequest(e.to_string()))?;
            let sha256 = crate::shot_store::sha256_hex(&rgb8);
            let preview_png_b64 = pipeline::preview_png_b64(&rgb8, width, height)?;
            let shot = StoredShot::new(
                shot_id.clone(),
                width,
                height,
                Some(linear.clone()),
                rgb8.clone(),
                recipe.clone(),
                pipeline::now_unix_ms(),
            );
            shot_store.insert(shot);
            return Ok(GenerateResponse {
                id: shot_id,
                engine_mode: caps.engine_mode,
                prompt_cache_hit: false,
                elapsed_ms: Some(elapsed_ms),
                te_elapsed_ms: None,
                recipe,
                darkroom,
                prompt_cache: prompt_cache.stats(),
                message: format!(
                    "Live CUDA Qwen-Image-2.1 pipeline complete in {:.1} ms.",
                    elapsed_ms
                ),
                preview_png_b64: Some(preview_png_b64),
                width: Some(width),
                height: Some(height),
                sha256: Some(sha256),
            });
        }

        // ---- Ideogram 4.6 Dev routing: native Zero-Python E2E pipeline (Wave FD-W33d) ----------
        if recipe.model == "ideogram-4.6-dev" || model_arch == "ideogram46" {
            // Smart VRAM auto-eviction: free every resident handle so the sequential TE -> DiT -> VAE
            // phase lifecycle never co-resides with other engines on 12-16 GB GPUs.
            gpu_session.unload_all(engine);
            // Fail closed when any required Ideogram 4.6 asset is unregistered / unresolvable.
            let vae_path = resolve_ideogram46_vae(aux_paths.ideogram46_vae_path.as_deref())
                .ok_or_else(|| {
                    ServiceError::MissingAsset("ideogram-4.6-dev VAE checkpoint".to_string())
                })?;
            let te_path = resolve_ideogram46_te(aux_paths.resolve_qwen21_te().as_deref())
                .ok_or_else(|| {
                    ServiceError::MissingAsset(
                        "ideogram-4.6-dev text encoder checkpoint".to_string(),
                    )
                })?;
            let tokenizer_dir =
                resolve_ideogram46_tokenizer(aux_paths.resolve_qwen21_tokenizer().as_deref())
                    .ok_or_else(|| {
                        ServiceError::MissingAsset(
                            "ideogram-4.6-dev tokenizer directory".to_string(),
                        )
                    })?;
            // Pipeline dims must be >= 256 and multiples of 16; round down defensively.
            let width = (recipe.width / 16) * 16;
            let height = (recipe.height / 16) * 16;
            if width < crate::ideogram46::IDEGRAM46_MIN_DIM
                || height < crate::ideogram46::IDEGRAM46_MIN_DIM
            {
                return Err(ServiceError::InvalidRequest(
                    "ideogram-4.6-dev output dims must be at least 256x256".into(),
                ));
            }
            let steps = i32::try_from(recipe.steps.clamp(1, 100))
                .map_err(|_| ServiceError::InvalidRequest("steps overflow".to_string()))?;
            let paths = Ideogram46ModelPaths {
                dit: std::path::PathBuf::from(&dit_path),
                te: std::path::PathBuf::from(&te_path),
                vae: std::path::PathBuf::from(&vae_path),
                tokenizer_dir: std::path::PathBuf::from(&tokenizer_dir),
            };
            let started = Instant::now();
            let ido_sampler_mode = match recipe.advanced.sampler {
                crate::recipe::SamplerKind::Ab2
                | crate::recipe::SamplerKind::Res2m
                | crate::recipe::SamplerKind::Dpmpp2m => crate::ffi::FDIT_IDO46_SAMPLER_AB2,
                crate::recipe::SamplerKind::Euler => crate::ffi::FDIT_IDO46_SAMPLER_AUTO,
                _ => crate::ffi::FDIT_IDO46_SAMPLER_EULER,
            };
            let linear = run_ideogram46_pipeline_ex_rgb_f32(
                engine,
                &paths,
                width,
                height,
                steps,
                recipe.seed,
                ido_sampler_mode,
                &recipe.prompt,
            )
            .map_err(ServiceError::Engine)?;
            let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
            let rgb8 = shot_store::f32_linear_to_srgb_rgb8(&linear, width, height)
                .map_err(|e| ServiceError::InvalidRequest(e.to_string()))?;
            let sha256 = crate::shot_store::sha256_hex(&rgb8);
            let preview_png_b64 = pipeline::preview_png_b64(&rgb8, width, height)?;
            let shot = StoredShot::new(
                shot_id.clone(),
                width,
                height,
                Some(linear.clone()),
                rgb8.clone(),
                recipe.clone(),
                pipeline::now_unix_ms(),
            );
            shot_store.insert(shot);
            return Ok(GenerateResponse {
                id: shot_id,
                engine_mode: caps.engine_mode,
                prompt_cache_hit: false,
                elapsed_ms: Some(elapsed_ms),
                te_elapsed_ms: None,
                recipe,
                darkroom,
                prompt_cache: prompt_cache.stats(),
                message: format!(
                    "Live CUDA Ideogram 4.6 Dev pipeline complete in {:.1} ms.",
                    elapsed_ms
                ),
                preview_png_b64: Some(preview_png_b64),
                width: Some(width),
                height: Some(height),
                sha256: Some(sha256),
            });
        }

        // ---- Z-Image Turbo routing: native fdit_zimage S3-DiT branch (Wave FD-W7b) -------------
        if recipe.model == "z-image-turbo" || recipe.model.starts_with("z-image") {
            // No `unload_all` here: `ensure_zimage` already evicts resident FLUX handles on a
            // cache miss, and a cache HIT must keep the Z-Image handle alive so consecutive
            // identical Z-Image shots skip the (expensive) reload entirely.
            let te_path = aux_paths.resolve_te();
            // Z-Image decodes via the 16-ch FLUX.1/Z-Image VAE (Wave W7a1): fail closed if absent.
            let zvae = aux_paths
                .resolve_zimage_vae()
                .or_else(|| aux_paths.resolve_vae())
                .ok_or(ServiceError::MissingAsset(
                    "z-image-turbo 16-ch FLUX.1/Z-Image VAE checkpoint".to_string(),
                ))?;
            return pipeline::generate_z_image(
                engine,
                gpu_session,
                shot_store,
                &recipe,
                &dit_path,
                &zvae,
                te_path.as_deref(),
                Some(tokenizer),
                seq,
            );
        }

        match pipeline::run_flux_pipeline(
            engine,
            gpu_session,
            prompt_cache,
            tokenizer,
            aux_paths,
            &dit_path,
            &recipe,
            progress_cb,
        ) {
            Ok(result) => {
                let sha256 = crate::shot_store::sha256_hex(&result.preview_rgb8);
                let preview_png_b64 =
                    pipeline::preview_png_b64(&result.preview_rgb8, result.width, result.height)?;
                let shot = StoredShot::new(
                    shot_id.clone(),
                    result.width,
                    result.height,
                    Some(result.raw_linear_rgb_f32.clone()),
                    result.preview_rgb8.clone(),
                    recipe.clone(),
                    pipeline::now_unix_ms(),
                );
                shot_store.insert(shot);
                let cache_stats = prompt_cache.stats();
                Ok(GenerateResponse {
                    id: shot_id,
                    engine_mode: caps.engine_mode,
                    prompt_cache_hit: result.prompt_cache_hit,
                    elapsed_ms: Some(result.elapsed_ms),
                    te_elapsed_ms: Some(result.te_elapsed_ms),
                    recipe,
                    darkroom,
                    prompt_cache: cache_stats,
                    message: format!(
                        "Live CUDA pipeline complete in {:.1} ms ({} steps).",
                        result.elapsed_ms,
                        result.steps.len()
                    ),
                    preview_png_b64: Some(preview_png_b64),
                    width: Some(result.width),
                    height: Some(result.height),
                    sha256: Some(sha256),
                })
            }
            Err(ServiceError::MissingAsset(kind)) => {
                let cache_stats = prompt_cache.stats();
                Ok(GenerateResponse {
                    id: shot_id,
                    engine_mode: caps.engine_mode,
                    prompt_cache_hit: false,
                    elapsed_ms: None,
                    te_elapsed_ms: None,
                    recipe,
                    darkroom,
                    prompt_cache: cache_stats,
                    message: format!(
                        "Missing required asset '{kind}' — register it or set the FERRITE_DIT_* env vars."
                    ),
                    preview_png_b64: None,
                    width: None,
                    height: None,
                    sha256: None,
                })
            }
            Err(e) => Err(e),
        }
    }

    pub fn lora_dry_run(&self, req: &LoraDryRunRequest) -> LoraDryRunResponse {
        let st = self.state.lock().expect("studio state poisoned");
        let mode = st.engine.capabilities().engine_mode;
        let pairs: Vec<(String, f32)> = req
            .loras
            .iter()
            .map(|l| (l.path.clone(), l.strength))
            .collect();
        match st.engine.lora_fold_dry_run(&req.base_path, &pairs) {
            Ok((mapped, unmapped)) => LoraDryRunResponse {
                ok: true,
                engine_mode: mode,
                mapped_count: Some(mapped),
                unmapped_count: Some(unmapped),
                message: format!("Compatible: {mapped} mapped, {unmapped} unmapped"),
            },
            Err(e) => LoraDryRunResponse {
                ok: false,
                engine_mode: mode,
                mapped_count: None,
                unmapped_count: None,
                message: e.to_string(),
            },
        }
    }

    pub fn lora_fold(&self, req: &LoraFoldRequest) -> LoraFoldResponse {
        let st = self.state.lock().expect("studio state poisoned");
        let mode = st.engine.capabilities().engine_mode;
        let pairs: Vec<(String, f32)> = req
            .loras
            .iter()
            .map(|l| (l.path.clone(), l.strength))
            .collect();
        let opts = FditLoraFoldOptions {
            allow_unmapped: i32::from(req.allow_unmapped),
            force_cpu: i32::from(req.force_cpu),
            seed: req.seed,
            ..FditLoraFoldOptions::default()
        };
        match st
            .engine
            .lora_fold_convrot(&req.base_path, &pairs, &req.out_path, Some(opts))
        {
            Ok(stats) => LoraFoldResponse {
                ok: true,
                engine_mode: mode,
                out_path: req.out_path.clone(),
                mapped_count: Some(stats.mapped_count),
                unmapped_count: Some(stats.unmapped_count),
                i8_layers_folded: Some(stats.i8_layers_folded),
                min_cos: Some(stats.min_cos),
                elapsed_ms: Some(stats.elapsed_ms),
                out_size_bytes: Some(stats.out_size_bytes),
                message: format!(
                    "Folded {}/{} LoRA keys into {} (min_cos={:.6})",
                    stats.mapped_count,
                    stats.mapped_count + stats.unmapped_count,
                    req.out_path,
                    stats.min_cos
                ),
            },
            Err(e) => LoraFoldResponse {
                ok: false,
                engine_mode: mode,
                out_path: req.out_path.clone(),
                mapped_count: None,
                unmapped_count: None,
                i8_layers_folded: None,
                min_cos: None,
                elapsed_ms: None,
                out_size_bytes: None,
                message: e.to_string(),
            },
        }
    }

    pub fn export_recipe(
        &self,
        req: &RecipeExportRequest,
    ) -> Result<RecipeExportResponse, ServiceError> {
        let json = req.recipe.to_json_pretty()?;
        let saved_path = if let Some(p) = &req.save_path {
            std::fs::write(p, &json).map_err(RecipeError::Io)?;
            Some(p.clone())
        } else {
            None
        };
        Ok(RecipeExportResponse { json, saved_path })
    }

    pub fn import_recipe(&self, req: &RecipeImportRequest) -> Result<FerriteRecipe, ServiceError> {
        if let Some(raw) = &req.json {
            Ok(FerriteRecipe::from_json_str(raw)?)
        } else if let Some(path) = &req.path {
            Ok(FerriteRecipe::load_from_file(Path::new(path))?)
        } else {
            Err(ServiceError::InvalidRequest(
                "provide either 'json' or 'path'".into(),
            ))
        }
    }

    pub fn export_image(
        &self,
        req: &ExportImageRequest,
    ) -> Result<ExportImageResponse, ServiceError> {
        req.recipe.validate()?;
        if req.out_path.trim().is_empty() {
            return Err(ServiceError::InvalidRequest(
                "export out_path must not be empty".into(),
            ));
        }
        let mut st = self.state.lock().expect("studio state poisoned");
        let caps = st.engine.capabilities().clone();

        if req.format == ExportFormat::RecipeJson {
            req.recipe.save_to_file(Path::new(&req.out_path))?;
            return Ok(ExportImageResponse {
                ok: true,
                engine_mode: caps.engine_mode,
                format: req.format,
                out_path: req.out_path.clone(),
                message: format!("Saved recipe to {}", req.out_path),
            });
        }

        // Resolve the target shot: explicit shot_id, else the most-recent shot in the store.
        let shot = match &req.shot_id {
            Some(id) => st.shot_store.get(id).cloned(),
            None => st
                .shot_store
                .ids_lru_order()
                .last()
                .and_then(|id| st.shot_store.get(id).cloned()),
        };

        let finish = |ok: bool, message: String| ExportImageResponse {
            ok,
            engine_mode: caps.engine_mode,
            format: req.format,
            out_path: req.out_path.clone(),
            message,
        };

        match req.format {
            ExportFormat::Png8 | ExportFormat::Jpg95 | ExportFormat::Jpg100 => {
                let Some(shot) = shot else {
                    return Ok(finish(
                        false,
                        "No shot available — generate or insert a shot first.".into(),
                    ));
                };
                let rgb8 = if caps.engine_mode == EngineMode::Cuda
                    && let Some(raw) = &shot.raw_linear_rgb_f32
                {
                    // sRGB-graded output with the REQUEST's recipe + LUT (raw is pre-darkroom,
                    // so never double-grade).
                    pipeline::apply_darkroom_f32(
                        &st.engine,
                        raw,
                        shot.width,
                        shot.height,
                        &req.recipe,
                        req.recipe.lut_cube.as_deref(),
                        default_lut_strength(),
                    )?
                } else {
                    shot.preview_rgb8.clone()
                };
                if req.format == ExportFormat::Jpg95 || req.format == ExportFormat::Jpg100 {
                    // Real JPEG at quality 95 (not the image crate's default 75); `Jpg100` is the
                    // maximum-quality HQ Q=100 path (Wave FD-S2).
                    use image::codecs::jpeg::JpegEncoder;
                    let quality = if req.format == ExportFormat::Jpg100 {
                        100
                    } else {
                        95
                    };
                    let file = std::fs::File::create(Path::new(&req.out_path))
                        .map_err(|e| ServiceError::InvalidRequest(e.to_string()))?;
                    let mut enc = JpegEncoder::new_with_quality(file, quality);
                    enc.encode(
                        &rgb8,
                        shot.width,
                        shot.height,
                        image::ExtendedColorType::Rgb8,
                    )
                    .map_err(|e| ServiceError::InvalidRequest(e.to_string()))?;
                } else {
                    write_image_file(
                        &rgb8,
                        shot.width,
                        shot.height,
                        image::ImageFormat::Png,
                        Path::new(&req.out_path),
                    )?;
                }
                Ok(finish(
                    true,
                    format!(
                        "Exported {:?} {}x{} to {}",
                        req.format, shot.width, shot.height, req.out_path
                    ),
                ))
            }
            ExportFormat::Exr16 => {
                if caps.engine_mode != EngineMode::Cuda {
                    return Ok(finish(
                        false,
                        format!(
                            "Engine offline — attach {} to export EXR frames.",
                            caps.platform_library_name
                        ),
                    ));
                }
                if !caps.darkroom_fx {
                    return Ok(finish(
                        false,
                        "Attached library missing optional fdit_exr_write_f16 export (Phase S1-a)."
                            .into(),
                    ));
                }
                let Some(shot) = shot else {
                    return Ok(finish(
                        false,
                        "No shot available — generate or insert a shot first.".into(),
                    ));
                };
                let raw = shot.raw_linear_rgb_f32.clone().ok_or_else(|| {
                    ServiceError::MissingAsset("raw linear RGB for EXR export".into())
                })?;
                // Linear-HDR darkroom (no sRGB transfer, no clamp) with the REQUEST's recipe +
                // LUT, then f32 -> f16 EXR write.
                let graded = pipeline::apply_darkroom_linear_f32(
                    &st.engine,
                    &raw,
                    shot.width,
                    shot.height,
                    &req.recipe,
                    req.recipe.lut_cube.as_deref(),
                    true,
                    default_lut_strength(),
                )?;
                // Bounds-check the graded buffer against the declared dims before the C write.
                let expected = (shot.width as usize)
                    .checked_mul(shot.height as usize)
                    .and_then(|p| p.checked_mul(3))
                    .ok_or_else(|| ServiceError::InvalidRequest("EXR dims overflow".to_string()))?;
                if graded.len() != expected {
                    return Err(ServiceError::InvalidRequest(format!(
                        "graded length {} != expected {}",
                        graded.len(),
                        expected
                    )));
                }
                let fx = st.engine.darkroom_fx()?;
                // SAFETY: `graded` is a live host buffer of `w*h*3` f32 samples.
                let exr_w = i32::try_from(shot.width)
                    .map_err(|_| ServiceError::InvalidRequest("EXR width overflow".to_string()))?;
                let exr_h = i32::try_from(shot.height)
                    .map_err(|_| ServiceError::InvalidRequest("EXR height overflow".to_string()))?;
                let rc = unsafe {
                    (fx.exr_write_f32_as_f16)(
                        std::ffi::CString::new(req.out_path.as_str())
                            .map_err(|e| ServiceError::InvalidRequest(e.to_string()))?
                            .as_ptr(),
                        graded.as_ptr(),
                        exr_w,
                        exr_h,
                    )
                };
                if rc != 0 {
                    return Err(ServiceError::Engine(format!(
                        "fdit_exr_write_f32_as_f16 failed (rc={rc})"
                    )));
                }
                Ok(finish(
                    true,
                    format!(
                        "Exported EXR16 {}x{} to {}",
                        shot.width, shot.height, req.out_path
                    ),
                ))
            }
            ExportFormat::RecipeJson => unreachable!("handled above"),
        }
    }

    // ---- Wave 2C-2 helper surface -------------------------------------------------------------

    /// Register the FLUX VAE checkpoint path (overrides `FERRITE_DIT_VAE`).
    pub fn register_vae_path(&self, path: String) {
        let mut st = self.state.lock().expect("studio state poisoned");
        st.aux_paths.vae_path = Some(path);
    }

    /// Register the Qwen3 Text Encoder checkpoint path (overrides `FERRITE_DIT_TE`).
    pub fn register_te_path(&self, path: String) {
        let mut st = self.state.lock().expect("studio state poisoned");
        st.aux_paths.te_path = Some(path);
    }

    /// Register the SeedVR2 VAE checkpoint path.
    pub fn register_seedvr2_vae_path(&self, path: String) {
        let mut st = self.state.lock().expect("studio state poisoned");
        st.aux_paths.seedvr2_vae_path = Some(path);
    }

    /// Register the MiniMax H3 VAE checkpoint path.
    pub fn register_minimax_vae_path(&self, path: String) {
        let mut st = self.state.lock().expect("studio state poisoned");
        st.aux_paths.minimax_vae_path = Some(path);
    }

    /// Register the 16-ch FLUX.1 / Z-Image-Turbo VAE checkpoint path (Wave FD-W7c; overrides
    /// `FERRITE_DIT_ZIMAGE_VAE`). Recovers from mutex poisoning instead of panicking.
    pub fn register_zimage_vae_path(&self, path: String) {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        st.aux_paths.zimage_vae_path = Some(path);
    }

    /// Currently registered Z-Image 16-ch VAE override (if any).
    pub fn zimage_vae_path(&self) -> Option<String> {
        let st = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        st.aux_paths.zimage_vae_path.clone()
    }

    /// Register the MoGe-2 depth checkpoint path (Wave FD-W10c1; overrides `FERRITE_DIT_MOGE2`).
    /// Recovers from mutex poisoning instead of panicking.
    pub fn register_moge2_path(&self, path: String) {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        st.aux_paths.moge2_path = Some(path);
    }

    /// Currently registered MoGe-2 depth checkpoint override (if any).
    pub fn moge2_path(&self) -> Option<String> {
        let st = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        st.aux_paths.moge2_path.clone()
    }

    /// Free every resident DiT / VAE / TE handle through the live engine symbols.
    pub fn unload_models(&self) {
        let mut st = self.state.lock().expect("studio state poisoned");
        let ServiceState {
            gpu_session,
            engine,
            ..
        } = &mut *st;
        gpu_session.unload_all(engine);
    }

    /// Paths of the currently resident models.
    pub fn loaded_models(&self) -> LoadedModelsSummary {
        let st = self.state.lock().expect("studio state poisoned");
        st.gpu_session.loaded_summary()
    }

    /// Device free/total VRAM via the cached CUDA runtime probe (`None` when offline).
    pub fn vram_info(&self) -> Option<VramInfo> {
        global_cuda_runtime().and_then(|rt| rt.vram_info().ok())
    }

    /// Look up a stored shot by id (LRU touch).
    pub fn get_shot(&self, id: &str) -> Option<StoredShot> {
        let mut st = self.state.lock().expect("studio state poisoned");
        st.shot_store.get(id).cloned()
    }

    /// All stored shot ids in LRU order (oldest first).
    pub fn list_shot_ids(&self) -> Vec<String> {
        let st = self.state.lock().expect("studio state poisoned");
        st.shot_store.ids_lru_order()
    }

    /// ShotStore telemetry snapshot.
    pub fn shot_store_stats(&self) -> ShotStoreStats {
        let st = self.state.lock().expect("studio state poisoned");
        ShotStoreStats {
            entries: st.shot_store.len(),
            used_bytes: st.shot_store.used_bytes(),
            max_bytes: st.shot_store.max_bytes(),
        }
    }

    /// Insert a shot into the store; returns its id.
    pub fn store_shot(&self, shot: StoredShot) -> Result<String, ServiceError> {
        let mut st = self.state.lock().expect("studio state poisoned");
        let id = shot.id.clone();
        st.shot_store.insert(shot);
        Ok(id)
    }

    /// Test helper alias for [`store_shot`].
    pub fn insert_shot_for_test(&self, shot: StoredShot) -> Result<String, ServiceError> {
        self.store_shot(shot)
    }

    /// Run REAL AlphaAnything alpha matting (alpha decoder + guided filter + MLFE defringe) and
    /// write a straight-alpha RGBA PNG. Fail-closed on invalid params / missing files.
    pub fn alpha_matting(
        &self,
        req: &AlphaMattingRequest,
    ) -> Result<AlphaMattingResult, ServiceError> {
        // Validate BEFORE touching the GPU so bad requests never allocate device memory.
        req.validate()?;
        let mut st = self.state.lock().expect("studio state poisoned");
        let ServiceState {
            engine,
            gpu_session,
            aux_paths,
            ..
        } = &mut *st;
        pipeline::run_alpha_matting(engine, gpu_session, aux_paths, req)
    }

    /// Run a SeedVR2 upscale through the live C ABI, storing the result.
    pub fn upscale_seedvr2(
        &self,
        req: &pipeline::SeedVr2UpscaleRequest,
    ) -> Result<pipeline::SeedVr2UpscaleResponse, ServiceError> {
        let mut st = self.state.lock().expect("studio state poisoned");
        st.seq_counter += 1;
        let seq = st.seq_counter;
        let ServiceState {
            engine,
            shot_store,
            models,
            aux_paths,
            gpu_session,
            ..
        } = &mut *st;
        // Only the dedicated SeedVR2 preset checkpoint is accepted (no any-model fallback).
        let dit_path = models
            .iter()
            .find(|m| m.id == "seedvr2-7b-sharp")
            .and_then(|m| m.local_path.as_deref());
        let vae_path = aux_paths.seedvr2_vae_path.as_deref();
        // Smart VRAM auto-eviction: free every resident FLUX / Z-Image / MoGe2 / BEN3 handle so the
        // standalone SeedVR2 C ABI pipeline never co-resides on 12-16 GB GPUs.
        gpu_session.unload_all(engine);
        pipeline::upscale_seedvr2(engine, shot_store, req, dit_path, vae_path, seq)
    }

    /// Run a SeedVR2 optical-optimized upscale through the live C ABI, storing the result.
    pub fn upscale_seedvr2_opt(
        &self,
        req: &pipeline::SeedVr2UpscaleOptRequest,
    ) -> Result<pipeline::SeedVr2UpscaleResponse, ServiceError> {
        let mut st = self.state.lock().expect("studio state poisoned");
        st.seq_counter += 1;
        let seq = st.seq_counter;
        let ServiceState {
            engine,
            shot_store,
            models,
            aux_paths,
            gpu_session,
            ..
        } = &mut *st;
        // Only the dedicated SeedVR2 preset checkpoint is accepted (no any-model fallback).
        let dit_path = models
            .iter()
            .find(|m| m.id == "seedvr2-7b-sharp")
            .and_then(|m| m.local_path.as_deref());
        let vae_path = aux_paths.seedvr2_vae_path.as_deref();
        // Smart VRAM auto-eviction: free every resident FLUX / Z-Image / MoGe2 / BEN3 handle so the
        // standalone SeedVR2 C ABI pipeline never co-resides on 12-16 GB GPUs.
        gpu_session.unload_all(engine);
        pipeline::upscale_seedvr2_opt(engine, shot_store, req, dit_path, vae_path, seq)
    }

    /// Run a MiniMax H3 generation from pre-computed text embeddings (or a prompt via the native
    /// STREAM-mode TE), storing the result.
    pub fn generate_minimax_h3(
        &self,
        req: &pipeline::MinimaxH3Request,
    ) -> Result<GenerateResponse, ServiceError> {
        let mut st = self.state.lock().expect("studio state poisoned");
        st.seq_counter += 1;
        let seq = st.seq_counter;
        let ServiceState {
            engine,
            shot_store,
            models,
            aux_paths,
            tokenizer,
            gpu_session,
            ..
        } = &mut *st;
        let dit_path = models
            .iter()
            .find(|m| m.id == "minimax-h3")
            .and_then(|m| m.local_path.as_deref());
        let vae_path = aux_paths.minimax_vae_path.as_deref();
        let te_path = aux_paths.resolve_te();
        // Smart VRAM auto-eviction: free every resident handle before the standalone H3 C ABI run.
        gpu_session.unload_all(engine);
        pipeline::generate_minimax_h3(
            engine,
            shot_store,
            req,
            dit_path,
            vae_path,
            te_path.as_deref(),
            Some(tokenizer),
            seq,
        )
    }

    /// Run REAL MoGe-2 monocular depth estimation (Wave FD-W10c1): decode `req.input_bytes` to RGB8,
    /// run the full device forward through the resident MoGe-2 handle, and return metric depth
    /// statistics plus a normalized 8-bit preview PNG (optionally normal/mask PNGs). Fail-closed on
    /// invalid params / missing checkpoints — never panics.
    pub fn depth_estimate(
        &self,
        req: &pipeline::DepthEstimateRequest,
    ) -> Result<pipeline::DepthEstimateResponse, ServiceError> {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let ServiceState {
            engine,
            gpu_session,
            aux_paths,
            ..
        } = &mut *st;
        pipeline::run_depth_estimate(engine, gpu_session, aux_paths, req)
    }

    /// Run REAL physical linear-light optical depth bokeh (Wave FD-W10c1): MoGe-2 depth (explicit
    /// plane or inferred via the resident handle), signed-CoC polygonal-iris blur with specular
    /// boost + cat's-eye vignette, storing the result as a [`StoredShot`] and returning its metadata
    /// + PNG b64. Fail-closed on invalid params / missing checkpoints — never panics.
    pub fn depth_bokeh(
        &self,
        req: &pipeline::DepthBokehRequest,
    ) -> Result<pipeline::DepthBokehResponse, ServiceError> {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        st.seq_counter += 1;
        let seq = st.seq_counter;
        let ServiceState {
            engine,
            gpu_session,
            aux_paths,
            shot_store,
            ..
        } = &mut *st;
        pipeline::run_depth_bokeh(engine, gpu_session, aux_paths, shot_store, req, seq)
    }

    /// Register the PramaLLC/BEN3 matting checkpoint path (Wave FD-W11d; overrides
    /// `FERRITE_BEN3_MODEL`). Recovers from mutex poisoning instead of panicking.
    pub fn register_ben3_path(&self, path: String) {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        st.aux_paths.ben3_path = Some(path);
    }

    /// Currently registered PramaLLC/BEN3 matting checkpoint override (if any).
    pub fn ben3_path(&self) -> Option<String> {
        let st = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        st.aux_paths.ben3_path.clone()
    }

    /// Run REAL PramaLLC/BEN3 foreground matting (Wave FD-W11d): decode `req.image_bytes` to sRGB
    /// [0,1] f32 (no double-gamma), run DINOv3+DPT inference through the resident BEN3 handle and
    /// return the best-hypothesis alpha matte (+ optional guided-refine / MLFE cutout RGBA PNG).
    /// Fail-closed on invalid params / missing checkpoints — never panics.
    pub fn matting_ben3(
        &self,
        req: Ben3MattingRequest,
    ) -> Result<Ben3MattingResponse, ServiceError> {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let ServiceState {
            engine,
            gpu_session,
            aux_paths,
            ..
        } = &mut *st;
        pipeline::run_ben3_matting(engine, gpu_session, aux_paths, &req)
    }

    /// Snapshot of the currently registered auxiliary asset paths (Wave FD-S1).
    pub fn aux_paths(&self) -> AuxPaths {
        let st = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        st.aux_paths.clone()
    }

    /// Registered Ideogram 4.6 Dev VAE checkpoint path (Wave FD-W33d/W33e), or `None` when unset.
    /// Delegates to the shared [`AuxPaths`] slot so HTTP / Tauri patches round-trip identically.
    pub fn ideogram46_vae_path(&self) -> Option<String> {
        let st = self.state.lock().expect("studio state poisoned");
        st.aux_paths.ideogram46_vae_path.clone()
    }

    /// Register / override the Ideogram 4.6 Dev VAE checkpoint path (Wave FD-W33d/W33e).
    pub fn register_ideogram46_vae_path(&self, path: String) {
        let mut st = self.state.lock().expect("studio state poisoned");
        st.aux_paths.ideogram46_vae_path = Some(path);
    }

    /// Register/override auxiliary asset paths from a partial patch; returns the merged [`AuxPaths`].
    pub fn register_aux_paths(&self, patch: AuxPathsPatch) -> AuxPaths {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        patch.apply_to(&mut st.aux_paths);
        st.aux_paths.clone()
    }

    /// Import photo bytes (PNG / JPEG / WebP / camera RAW) as a pre-darkroom [`StoredShot`] carrying
    /// raw linear RGB so live GPU Darkroom + Pro Color Grade work immediately on ANY imported photo.
    pub fn import_photo_bytes(
        &self,
        bytes: &[u8],
        filename: &str,
    ) -> Result<ImportPhotoResponse, ServiceError> {
        let (width, height, rgb8, linear, import_mode) =
            crate::raw_import::decode_photo_or_raw_bytes(bytes, filename)?;
        let mut st = self.state.lock().expect("studio state poisoned");
        st.seq_counter += 1;
        let sha256 = shot_store::sha256_hex(&rgb8);
        let shot_id = format!("import-{:04}-{}", st.seq_counter, &sha256[..8]);
        let shot = StoredShot::new(
            shot_id.clone(),
            width,
            height,
            Some(linear),
            rgb8.clone(),
            FerriteRecipe::default(),
            pipeline::now_unix_ms(),
        );
        st.shot_store.insert(shot);
        Ok(ImportPhotoResponse {
            shot_id,
            filename: filename.to_string(),
            width,
            height,
            import_mode,
            sha256,
            histogram: crate::color_grade::compute_rgb_histogram(&rgb8),
        })
    }

    /// Import a photo / camera RAW file from disk (reads bytes, then [`import_photo_bytes`]).
    pub fn import_photo_path(&self, path: &Path) -> Result<ImportPhotoResponse, ServiceError> {
        let bytes = std::fs::read(path).map_err(|e| {
            ServiceError::MissingAsset(format!("photo import {}: {e}", path.display()))
        })?;
        let filename = path.file_name().map_or_else(
            || path.to_string_lossy().into_owned(),
            |n| n.to_string_lossy().into_owned(),
        );
        self.import_photo_bytes(&bytes, &filename)
    }

    /// Core Pro Color Grade render pass shared by [`StudioService::render_pro_grade_bytes`] and
    /// [`StudioService::render_pro_grade_to_file`]: grades the stored shot's raw linear RGB (optional
    /// Darkroom pre-pass) and returns graded sRGB u8 pixels plus full telemetry. Offline engine falls
    /// back to the honest pure-CPU approximation marked [`EngineMode::Offline`].
    fn render_pro_grade_core(
        &self,
        shot_id: &str,
        grade: &ProColorGrade,
        darkroom: Option<&DarkroomPreviewRequest>,
    ) -> Result<ProGradeCoreOutput, ServiceError> {
        grade.validate()?;
        let mut st = self.state.lock().expect("studio state poisoned");
        let shot = st
            .shot_store
            .get(shot_id)
            .cloned()
            .ok_or_else(|| ServiceError::MissingAsset(format!("shot {shot_id}")))?;
        let raw = shot
            .raw_linear_rgb_f32
            .clone()
            .ok_or_else(|| ServiceError::MissingAsset("raw linear RGB".into()))?;
        let engine_mode = st.engine.capabilities().engine_mode;
        let started = Instant::now();
        let (graded_linear, stages_run) = if engine_mode == EngineMode::Cuda {
            let base = match darkroom {
                Some(req) => {
                    let mut grading_recipe = shot.recipe.clone();
                    grading_recipe.sliders = req.sliders;
                    grading_recipe.film_stock = req.film_stock;
                    grading_recipe.beauty_preset = req.beauty_preset;
                    grading_recipe.optical_preset = req.optical_preset;
                    grading_recipe.pop_strength = req.pop_strength;
                    pipeline::apply_darkroom_linear_f32(
                        &st.engine,
                        &raw,
                        shot.width,
                        shot.height,
                        &grading_recipe,
                        req.lut_cube.as_deref(),
                        true,
                        req.lut_strength,
                    )?
                }
                None => raw.clone(),
            };
            // Fail closed when the grade requests color match but the reference shot is absent or
            // carries no raw linear RGB; dims travel with the buffer so the ref is measured at its
            // OWN width/height by `color_match_measure_f32`.
            let ref_linear = match (
                &grade.color_match_ref_shot_id,
                grade.color_match_opacity > 0.0,
            ) {
                (Some(id), true) => {
                    let ref_shot = st.shot_store.get(id).cloned().ok_or_else(|| {
                        ServiceError::MissingAsset(format!("color match reference shot {id}"))
                    })?;
                    let rgb = ref_shot.raw_linear_rgb_f32.clone().ok_or_else(|| {
                        ServiceError::MissingAsset("color match reference raw linear RGB".into())
                    })?;
                    Some((rgb, ref_shot.width, ref_shot.height))
                }
                _ => None,
            };
            let ref_arg = ref_linear
                .as_ref()
                .map(|(rgb, w, h)| (rgb.as_slice(), *w, *h));
            let out = crate::color_grade::apply_pro_color_grade_gpu(
                &st.engine,
                &base,
                shot.width,
                shot.height,
                grade,
                ref_arg,
            )?;
            (out.rgb_f32, out.stages_run)
        } else {
            let lin = crate::color_grade::apply_pro_color_grade_cpu_fallback(
                &raw,
                shot.width,
                shot.height,
                grade,
            )?;
            (lin, vec!["cpu_fallback".to_string()])
        };
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        let rgb8 = shot_store::f32_linear_to_srgb_rgb8(&graded_linear, shot.width, shot.height)
            .map_err(|e| ServiceError::InvalidRequest(e.to_string()))?;
        let histogram = crate::color_grade::compute_rgb_histogram(&rgb8);
        Ok(ProGradeCoreOutput {
            rgb8,
            width: shot.width,
            height: shot.height,
            elapsed_ms,
            engine_mode,
            histogram,
            stages_run,
        })
    }

    /// Render a stored shot through the full Pro Color Grade chain (optional Darkroom pre-pass in
    /// linear space) into encoded preview bytes + live 256-bin histogram + stage trace. Offline engine
    /// falls back to the honest pure-CPU approximation marked [`EngineMode::Offline`].
    pub fn render_pro_grade_bytes(
        &self,
        shot_id: &str,
        grade: &ProColorGrade,
        darkroom: Option<&DarkroomPreviewRequest>,
        format: PreviewFormat,
    ) -> Result<ProGradeRenderResponse, ServiceError> {
        let core = self.render_pro_grade_core(shot_id, grade, darkroom)?;
        let bytes = encode_preview(&core.rgb8, core.width, core.height, format)?;
        let content_type = match format {
            PreviewFormat::Png => "image/png",
            PreviewFormat::Jpeg => "image/jpeg",
            PreviewFormat::Webp => "image/webp",
        };
        Ok(ProGradeRenderResponse {
            bytes,
            content_type,
            width: core.width,
            height: core.height,
            elapsed_ms: core.elapsed_ms,
            engine_mode: core.engine_mode,
            histogram: core.histogram,
            stages_run: core.stages_run,
        })
    }

    /// Wave FD-S2 batch-export helper: render a stored shot through the full Pro Color Grade chain and
    /// write the encoded image to `out_path` in the requested [`ExportFormat`] (PNG / JPEG Q95 / JPEG
    /// Q100). Returns the same telemetry payload as [`render_pro_grade_bytes`]. Fail-closed on invalid
    /// grades / missing shots — never panics.
    pub fn render_pro_grade_to_file(
        &self,
        shot_id: &str,
        grade: &ProColorGrade,
        darkroom: Option<&DarkroomPreviewRequest>,
        format: ExportFormat,
        out_path: &Path,
    ) -> Result<ProGradeRenderResponse, ServiceError> {
        let core = self.render_pro_grade_core(shot_id, grade, darkroom)?;
        let (bytes, content_type) = match format {
            ExportFormat::Png8 => (
                encode_preview(&core.rgb8, core.width, core.height, PreviewFormat::Png)?,
                "image/png",
            ),
            ExportFormat::Jpg95 => (
                shot_store::encode_jpeg_rgb8(&core.rgb8, core.width, core.height, 95)
                    .map_err(|e| ServiceError::InvalidRequest(e.to_string()))?,
                "image/jpeg",
            ),
            ExportFormat::Jpg100 => (
                shot_store::encode_jpeg_rgb8_quality(&core.rgb8, core.width, core.height, 100)
                    .map_err(|e| ServiceError::InvalidRequest(e.to_string()))?,
                "image/jpeg",
            ),
            ExportFormat::Exr16 | ExportFormat::RecipeJson => {
                return Err(ServiceError::InvalidRequest(format!(
                    "batch export format {format:?} is not an image format"
                )));
            }
        };
        std::fs::write(out_path, &bytes).map_err(|e| {
            ServiceError::InvalidRequest(format!("write {}: {e}", out_path.display()))
        })?;
        Ok(ProGradeRenderResponse {
            bytes,
            content_type,
            width: core.width,
            height: core.height,
            elapsed_ms: core.elapsed_ms,
            engine_mode: core.engine_mode,
            histogram: core.histogram,
            stages_run: core.stages_run,
        })
    }

    /// 1-click GPU Auto Balance for a stored shot's raw linear RGB. Honest typed error when the
    /// engine is offline (never fakes a solve).
    pub fn auto_balance_shot(&self, shot_id: &str) -> Result<AutoBalanceResult, ServiceError> {
        let mut st = self.state.lock().expect("studio state poisoned");
        if st.engine.capabilities().engine_mode != EngineMode::Cuda {
            return Err(ServiceError::Engine(
                "auto balance requires the live CUDA engine (offline mode never fakes a solve)"
                    .into(),
            ));
        }
        let shot = st
            .shot_store
            .get(shot_id)
            .cloned()
            .ok_or_else(|| ServiceError::MissingAsset(format!("shot {shot_id}")))?;
        let raw = shot
            .raw_linear_rgb_f32
            .ok_or_else(|| ServiceError::MissingAsset("raw linear RGB".into()))?;
        crate::color_grade::solve_auto_balance_gpu(&st.engine, &raw, shot.width, shot.height)
    }

    /// Scan a model directory (bounded recursion depth <= 3, max 4096 files), classify discovered
    /// DiT / VAE / TE / Tokenizer / MoGe2 / BEN3 / SeedVR2 / Qwen2.1 assets and auto-register them
    /// onto the live catalog + [`AuxPaths`] (Wave FD-S1 Model Folder Auto-Scanner).
    pub fn scan_models_dir(&self, dir: &Path) -> Result<ScanModelsResponse, ServiceError> {
        if !dir.is_dir() {
            return Err(ServiceError::MissingAsset(format!(
                "model directory: {}",
                dir.display()
            )));
        }
        const MAX_DEPTH: usize = 3;
        const MAX_FILES: usize = 4096;
        let mut stack = vec![(dir.to_path_buf(), 0usize)];
        let mut files: Vec<std::path::PathBuf> = Vec::new();
        let mut truncated = false;
        while let Some((path, depth)) = stack.pop() {
            let entries = match std::fs::read_dir(&path) {
                Ok(e) => e,
                Err(_) => continue,
            };
            for entry in entries.flatten() {
                let child = entry.path();
                // Recursion is bounded at depth <= 3: only DIRECTORIES below MAX_DEPTH are skipped,
                // so files sitting exactly at depth == MAX_DEPTH are still scanned.
                if child.is_dir() {
                    if depth < MAX_DEPTH {
                        stack.push((child, depth + 1));
                    }
                } else if files.len() >= MAX_FILES {
                    truncated = true;
                    break;
                } else {
                    files.push(child);
                }
            }
            if truncated {
                break;
            }
        }

        let mut assets: Vec<ScannedModelAsset> = Vec::new();
        let scanned_files = files.len();
        let mut st = self.state.lock().expect("studio state poisoned");
        for path in files {
            let Some((kind, builtin_id)) = classify_model_asset(&path) else {
                continue;
            };
            let path_str = path.to_string_lossy().into_owned();
            match kind {
                "vae" => st.aux_paths.vae_path = Some(path_str.clone()),
                "zimage_vae" => st.aux_paths.zimage_vae_path = Some(path_str.clone()),
                "minimax_vae" => st.aux_paths.minimax_vae_path = Some(path_str.clone()),
                "text_encoder" => st.aux_paths.te_path = Some(path_str.clone()),
                "tokenizer" => st.aux_paths.qwen21_tokenizer_path = Some(path_str.clone()),
                "ben3" => st.aux_paths.ben3_path = Some(path_str.clone()),
                "moge2" => st.aux_paths.moge2_path = Some(path_str.clone()),
                "seedvr2_vae" => st.aux_paths.seedvr2_vae_path = Some(path_str.clone()),
                "qwen21_vae" => st.aux_paths.qwen21_vae_path = Some(path_str.clone()),
                "qwen21_te" => st.aux_paths.qwen21_te_path = Some(path_str.clone()),
                "qwen21_fun_ctrl" => st.aux_paths.qwen21_fun_ctrl_path = Some(path_str.clone()),
                "ideogram46_vae" => st.aux_paths.ideogram46_vae_path = Some(path_str.clone()),
                "seedvr2" => register_scanned_model(
                    &mut st.models,
                    builtin_id.unwrap_or("seedvr2-7b-sharp"),
                    path_str.clone(),
                ),
                "qwen21_dit" => register_scanned_model(
                    &mut st.models,
                    builtin_id.unwrap_or("qwen-image-2.1"),
                    path_str.clone(),
                ),
                "ideogram46_dit" => register_scanned_model(
                    &mut st.models,
                    builtin_id.unwrap_or("ideogram-4.6-dev"),
                    path_str.clone(),
                ),
                _ => {
                    // Custom / built-in-mapped DiT checkpoint: prefer the mapped catalog id.
                    let id = builtin_id.map_or_else(
                        || {
                            path.file_stem().map_or_else(
                                || path_str.clone(),
                                |s| s.to_string_lossy().into_owned(),
                            )
                        },
                        String::from,
                    );
                    register_scanned_model(&mut st.models, &id, path_str.clone());
                }
            }
            assets.push(ScannedModelAsset {
                path: path_str,
                kind: kind.to_string(),
            });
        }
        Ok(ScanModelsResponse {
            scanned_files,
            truncated,
            assets,
            models: st.models.clone(),
        })
    }
}

/// Graded sRGB pixels + telemetry produced by [`StudioService::render_pro_grade_core`].
struct ProGradeCoreOutput {
    rgb8: Vec<u8>,
    width: u32,
    height: u32,
    elapsed_ms: f64,
    engine_mode: EngineMode,
    histogram: crate::color_grade::RgbHistogram256,
    stages_run: Vec<String>,
}

/// Build a [`DarkroomParamsDto`] for a recipe (used by the MiniMax H3 response path).
pub(crate) fn build_darkroom_dto_for_export(
    engine: &DynamicEngine,
    recipe: &FerriteRecipe,
) -> DarkroomParamsDto {
    build_darkroom_dto(
        engine,
        recipe.sliders,
        recipe.film_stock,
        recipe.beauty_preset,
        recipe.optical_preset,
        recipe.pop_strength,
        recipe.lut_cube.is_some(),
    )
}

/// Encode RGB8 bytes into the given preview format.
fn encode_preview(
    rgb8: &[u8],
    width: u32,
    height: u32,
    format: PreviewFormat,
) -> Result<Vec<u8>, ServiceError> {
    use image::{ImageBuffer, ImageFormat, Rgb};
    let img: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::from_raw(width, height, rgb8.to_vec())
        .ok_or_else(|| ServiceError::InvalidRequest("invalid image dims".into()))?;
    let fmt = match format {
        PreviewFormat::Png => ImageFormat::Png,
        PreviewFormat::Jpeg => ImageFormat::Jpeg,
        PreviewFormat::Webp => ImageFormat::WebP,
    };
    let mut out = Vec::new();
    img.write_to(&mut std::io::Cursor::new(&mut out), fmt)
        .map_err(|e| ServiceError::InvalidRequest(e.to_string()))?;
    Ok(out)
}

/// Write RGB8 bytes to `path` using the given image format.
fn write_image_file(
    rgb8: &[u8],
    width: u32,
    height: u32,
    format: image::ImageFormat,
    path: &Path,
) -> Result<(), ServiceError> {
    use image::{ImageBuffer, Rgb};
    let img: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::from_raw(width, height, rgb8.to_vec())
        .ok_or_else(|| ServiceError::InvalidRequest("invalid image dims".into()))?;
    img.save_with_format(path, format)
        .map_err(|e| ServiceError::InvalidRequest(e.to_string()))
}

fn build_darkroom_dto(
    engine: &DynamicEngine,
    sliders: DarkroomSliders,
    film_stock: FilmStock,
    beauty_preset: BeautyPreset,
    optical_preset: OpticalPreset,
    pop_strength: f32,
    lut_active: bool,
) -> DarkroomParamsDto {
    let (t, a, g) = sliders.normalized();
    let mut p = engine.darkroom_params_from_studio(t, a, g, film_stock.to_c_enum());
    let clamped_pop = if pop_strength.is_finite() {
        pop_strength.clamp(0.0, 1.5)
    } else {
        default_pop_strength()
    };
    let opt = engine.optical_v4_config(optical_preset.to_c_enum(), clamped_pop);
    // Apply editorial skin preset calibration transparently on top of the 3 primary sliders.
    match beauty_preset {
        BeautyPreset::EditorialBeauty => {
            p.mid_atten = (p.mid_atten + 0.12).min(0.8);
            p.mid_chroma_atten = (p.mid_chroma_atten + 0.14).min(0.8);
        }
        BeautyPreset::RawMacro => {
            p.high_boost = (p.high_boost * 1.25).min(1.5);
            p.mid_atten = 0.0;
        }
        BeautyPreset::Neutral => {}
    }
    DarkroomParamsDto {
        texture: p.texture,
        atmosphere: p.atmosphere,
        film_grade: p.film_grade,
        high_boost: p.high_boost,
        mid_atten: p.mid_atten,
        mid_chroma_atten: p.mid_chroma_atten,
        grain_strength: p.grain_strength,
        grain_softness: p.grain_softness,
        bloom_strength: p.bloom_strength,
        bloom_threshold: p.bloom_threshold,
        halation_strength: p.halation_strength,
        halation_threshold: p.halation_threshold,
        film_stock_id: film_stock.to_c_enum(),
        film_stock_label: film_stock.label().into(),
        beauty_preset,
        optical_preset,
        enable_3dpop: opt.enable_3dpop != 0,
        pop_strength: opt.pop_strength,
        pop_k_b3: opt.pop_k_b3,
        pop_k_b4: opt.pop_k_b4,
        pop_toe_s: opt.pop_toe_s,
        lut_active,
        engine_mode: engine.capabilities().engine_mode,
        elapsed_ms: None,
        preview_png_b64: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offline_service_exports_recipe_file_and_reports_honest_mode() {
        let svc = StudioService::with_engine(DynamicEngine::offline("no dll"));
        assert_eq!(svc.health().engine_mode, EngineMode::Offline);
        let dir = std::env::temp_dir().join(format!("ferrite-studio-svc-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let out = dir.join("shot.ferrite.json");
        let resp = svc
            .export_image(&ExportImageRequest {
                format: ExportFormat::RecipeJson,
                out_path: out.to_string_lossy().into_owned(),
                recipe: FerriteRecipe::default(),
                shot_id: None,
            })
            .expect("export recipe");
        assert!(resp.ok);
        let loaded = svc
            .import_recipe(&RecipeImportRequest {
                json: None,
                path: Some(out.to_string_lossy().into_owned()),
            })
            .expect("re-import");
        assert_eq!(loaded.schema_version, recipe::RECIPE_SCHEMA_VERSION);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn darkroom_beauty_presets_adjust_frequency_bands() {
        let svc = StudioService::with_engine(DynamicEngine::offline("no dll"));
        let sliders = DarkroomSliders {
            texture: 40.0,
            atmosphere: 30.0,
            film_grade: 50.0,
        };
        let ed = svc.darkroom_preview(&DarkroomPreviewRequest {
            sliders,
            film_stock: FilmStock::Portra400,
            beauty_preset: BeautyPreset::EditorialBeauty,
            optical_preset: OpticalPreset::V42Balanced,
            pop_strength: 1.0,
            lut_cube: None,
            lut_strength: 0.0,
            shot_id: None,
        });
        let raw = svc.darkroom_preview(&DarkroomPreviewRequest {
            sliders,
            film_stock: FilmStock::Portra400,
            beauty_preset: BeautyPreset::RawMacro,
            optical_preset: OpticalPreset::V42LeicaPop,
            pop_strength: 1.25,
            lut_cube: None,
            lut_strength: 0.0,
            shot_id: None,
        });
        let legacy = svc.darkroom_preview(&DarkroomPreviewRequest {
            sliders,
            film_stock: FilmStock::Portra400,
            beauty_preset: BeautyPreset::Neutral,
            optical_preset: OpticalPreset::V41Legacy,
            pop_strength: 1.5,
            lut_cube: None,
            lut_strength: 0.0,
            shot_id: None,
        });
        assert!(ed.mid_atten > raw.mid_atten);
        assert!(raw.high_boost > ed.high_boost);
        assert!(ed.elapsed_ms.is_none());
        assert!(ed.enable_3dpop);
        assert!(raw.pop_k_b3 > ed.pop_k_b3);
        assert!(!legacy.enable_3dpop);
        assert_eq!(legacy.pop_strength, 0.0);

        let models = svc.list_models();
        let h3 = models.iter().find(|m| m.id == "minimax-h3").expect("h3");
        assert_eq!((h3.default_width, h3.default_height), (2048, 2048));
        assert_eq!(h3.min_recommended_px, Some(2048 * 2048));
    }

    #[test]
    fn w6b3b_recipe_round_trip_through_service_export_import() {
        let svc = StudioService::with_engine(DynamicEngine::offline("no dll"));
        let dir = std::env::temp_dir().join(format!("ferrite-w6b3b-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let out = dir.join("w6b3b.ferrite.json");
        let recipe = FerriteRecipe {
            steps: 8,
            advanced: crate::recipe::AdvancedSettings {
                sampler: crate::recipe::SamplerKind::HeunPp,
                scheduler: crate::recipe::SchedulerKind::Gits,
                step_cache_mode: crate::recipe::StepCacheMode::Magcache,
                ..Default::default()
            },
            kv_cache_save_path: Some("/tmp/out.fditkv".into()),
            ref_images: vec!["/tmp/ref.png".into()],
            ..Default::default()
        };
        let resp = svc
            .export_image(&ExportImageRequest {
                format: ExportFormat::RecipeJson,
                out_path: out.to_string_lossy().into_owned(),
                recipe: recipe.clone(),
                shot_id: None,
            })
            .expect("export recipe");
        assert!(resp.ok);
        let loaded = svc
            .import_recipe(&RecipeImportRequest {
                json: None,
                path: Some(out.to_string_lossy().into_owned()),
            })
            .expect("re-import");
        assert_eq!(loaded, recipe);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn scan_classify_rejects_config_json_and_maps_qwen_assets() {
        // Non-tokenizer JSON files are NOT model assets.
        assert!(classify_model_asset(Path::new("/m/config.json")).is_none());
        assert!(classify_model_asset(Path::new("/m/model_index.json")).is_none());
        assert_eq!(
            classify_model_asset(Path::new("/m/tokenizer.json")),
            Some(("tokenizer", None))
        );
        // Qwen-Image-2.1 (dot form) + fun_controlnet classify into the qwen21 group.
        assert_eq!(
            classify_model_asset(Path::new("/m/qwen_image_2.1_dit.safetensors")),
            Some(("qwen21_dit", Some("qwen-image-2.1")))
        );
        assert_eq!(
            classify_model_asset(Path::new("/m/fun_controlnet.safetensors")),
            Some(("qwen21_fun_ctrl", Some("qwen-image-2.1")))
        );
        assert_eq!(
            classify_model_asset(Path::new("/m/qwen_image_2.1_vae.safetensors")),
            Some(("qwen21_vae", Some("qwen-image-2.1")))
        );
        // Built-in DiT filenames map onto their catalog presets; branch VAEs get dedicated slots.
        assert_eq!(
            classify_model_asset(Path::new("/m/flux3_dit.safetensors")),
            Some(("dit", Some("flux3-klein-sd")))
        );
        assert_eq!(
            classify_model_asset(Path::new("/m/flux2_klein.safetensors")),
            Some(("dit", Some("flux2-klein-9b")))
        );
        assert_eq!(
            classify_model_asset(Path::new("/m/minimax_h3_dit.safetensors")),
            Some(("dit", Some("minimax-h3")))
        );
        assert_eq!(
            classify_model_asset(Path::new("/m/zimage_vae.safetensors")),
            Some(("zimage_vae", None))
        );
        assert_eq!(
            classify_model_asset(Path::new("/m/minimax_vae.safetensors")),
            Some(("minimax_vae", None))
        );
        // Unknown safetensors stays a custom DiT with no builtin mapping.
        assert_eq!(
            classify_model_asset(Path::new("/m/my_custom_dit.safetensors")),
            Some(("dit", None))
        );
    }
}
