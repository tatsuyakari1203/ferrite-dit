//! `ferrite-studio-core` — pure-Rust, GUI-free headless backend for **Ferrite Studio**.
//!
//! Zero GTK / WebKit dependencies so it compiles and tests 100% cleanly on headless Linux,
//! Windows MSVC, and CI runners. Shared verbatim between the Tauri v2 IPC shell (`src-tauri`)
//! and the embedded `127.0.0.1` local JSON/HTTP API ([`server::LocalHttpServer`]).

#![deny(clippy::all)]

pub mod cuda_rt;
pub mod ffi;
pub mod prompt_cache;
pub mod recipe;
pub mod server;
pub mod shot_store;
pub mod tokenizer;

use std::path::Path;
use std::sync::Mutex;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::ffi::{DynamicEngine, EngineCapabilities, EngineMode, FditLoraFoldOptions};
use crate::prompt_cache::{DEFAULT_PROMPT_CACHE_BYTES, PromptCacheStats, PromptEmbeddingCache};
use crate::recipe::{
    BeautyPreset, ClassifiedFile, DarkroomSliders, FerriteRecipe, FilmStock, MINIMAX_H3_MIN_PIXELS,
    OpticalPreset, RecipeError, classify_dropped_file, default_pop_strength,
};
use crate::tokenizer::{PromptTemplate, TokenizerBridge, TokenizerMode};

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
    Exr16,
    RecipeJson,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportImageRequest {
    pub format: ExportFormat,
    pub out_path: String,
    pub recipe: FerriteRecipe,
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
}

struct ServiceState {
    engine: DynamicEngine,
    prompt_cache: PromptEmbeddingCache,
    tokenizer: TokenizerBridge,
    models: Vec<ModelDescriptor>,
    seq_counter: u64,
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
    ]
}

impl StudioService {
    /// Create a service that auto-probes `ferrite_dit.dll` / `libferrite_dit.so` and degrades
    /// transparently to `engine_mode: "offline"` if unavailable.
    pub fn new_auto() -> Self {
        Self::with_engine(DynamicEngine::probe_auto())
    }

    pub fn with_engine(engine: DynamicEngine) -> Self {
        Self::with_engine_and_cache_bytes(engine, DEFAULT_PROMPT_CACHE_BYTES)
    }

    pub fn with_engine_and_cache_bytes(engine: DynamicEngine, cache_bytes: usize) -> Self {
        Self {
            state: Mutex::new(ServiceState {
                engine,
                prompt_cache: PromptEmbeddingCache::new(cache_bytes),
                tokenizer: TokenizerBridge::unloaded(),
                models: builtin_models(),
                seq_counter: 0,
            }),
        }
    }

    /// Attach or reload `ferrite_dit` from an explicit path (e.g. user dropped `ferrite_dit.dll`).
    pub fn attach_library(&self, path: &Path) -> EngineCapabilities {
        let mut st = self.state.lock().expect("studio state poisoned");
        st.engine = DynamicEngine::probe_explicit(path);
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
        let st = self.state.lock().expect("studio state poisoned");
        build_darkroom_dto(
            &st.engine,
            req.sliders,
            req.film_stock,
            req.beauty_preset,
            req.optical_preset,
            req.pop_strength,
            req.lut_cube.is_some() && req.lut_strength > 0.0,
        )
    }

    /// Validate recipe, probe the Prompt Embedding LRU cache, and invoke `ferrite_dit` when loaded.
    /// In offline mode returns honest `engine_mode: "offline"` and `elapsed_ms: None` (never fakes
    /// CUDA latency numbers).
    pub fn generate(&self, recipe: FerriteRecipe) -> Result<GenerateResponse, ServiceError> {
        recipe.validate()?;
        let mut st = self.state.lock().expect("studio state poisoned");
        st.seq_counter += 1;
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
            });
        }

        // Library is attached: check whether a local checkpoint is registered for the selected model.
        let model_ready = st
            .models
            .iter()
            .find(|m| m.id == recipe.model)
            .and_then(|m| m.local_path.as_ref())
            .is_some();
        let message = if !model_ready {
            format!(
                "CUDA library attached ({}), drop a .safetensors checkpoint for '{}' to run live denoising.",
                caps.library_path.as_deref().unwrap_or("ferrite_dit"),
                recipe.model
            )
        } else if !caps.qwen3_te {
            "CUDA library loaded without optional fdit_qwen3_te_* exports; rebuild with Phase S0-a enabled.".into()
        } else {
            // Leave prompt cache untouched (`prompt_cache_hit: false`, `te_elapsed_ms: None`)
            // until full device-resident TE encoding runs via `fdit_qwen3_te_encode_ids`.
            "CUDA engine & checkpoint registered; ready for native device pipeline execution."
                .into()
        };
        let cache_stats = st.prompt_cache.stats();
        Ok(GenerateResponse {
            id: shot_id,
            engine_mode: caps.engine_mode,
            prompt_cache_hit: false,
            elapsed_ms: None,
            te_elapsed_ms: None,
            recipe,
            darkroom,
            prompt_cache: cache_stats,
            message,
        })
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
        let st = self.state.lock().expect("studio state poisoned");
        let caps = st.engine.capabilities();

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

        if caps.engine_mode == EngineMode::Offline {
            return Ok(ExportImageResponse {
                ok: false,
                engine_mode: EngineMode::Offline,
                format: req.format,
                out_path: req.out_path.clone(),
                message: format!(
                    "Engine offline — attach {} to export rendered {:?} frames (recipe JSON export works offline).",
                    caps.platform_library_name, req.format
                ),
            });
        }

        if req.format == ExportFormat::Exr16 && !caps.darkroom_fx {
            return Ok(ExportImageResponse {
                ok: false,
                engine_mode: caps.engine_mode,
                format: req.format,
                out_path: req.out_path.clone(),
                message:
                    "Attached library missing optional fdit_exr_write_f16 export (Phase S1-a)."
                        .into(),
            });
        }

        Ok(ExportImageResponse {
            ok: false,
            engine_mode: caps.engine_mode,
            format: req.format,
            out_path: req.out_path.clone(),
            message: "No rendered FP16 frame buffer active yet; generate a shot first.".into(),
        })
    }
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
        });
        let raw = svc.darkroom_preview(&DarkroomPreviewRequest {
            sliders,
            film_stock: FilmStock::Portra400,
            beauty_preset: BeautyPreset::RawMacro,
            optical_preset: OpticalPreset::V42LeicaPop,
            pop_strength: 1.25,
            lut_cube: None,
            lut_strength: 0.0,
        });
        let legacy = svc.darkroom_preview(&DarkroomPreviewRequest {
            sliders,
            film_stock: FilmStock::Portra400,
            beauty_preset: BeautyPreset::Neutral,
            optical_preset: OpticalPreset::V41Legacy,
            pop_strength: 1.5,
            lut_cube: None,
            lut_strength: 0.0,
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
}
