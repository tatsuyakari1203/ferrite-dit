//! Thin Tauri v2 IPC wrapper delegating 100% of business logic to `ferrite-studio-core`.
//!
//! Wave FD-S3: an embedded `127.0.0.1` loopback HTTP server (`ferrite_server::embedded`) starts
//! automatically on launch — honoring `FERRITE_STUDIO_API_PORT` when set, otherwise binding an
//! OS-assigned ephemeral port — so external CLI tools or a thin ComfyUI bridge share the exact same
//! engine state behind a per-launch Bearer token.

use std::path::Path;
use std::sync::{Arc, Mutex};

use ferrite_server::embedded::{EmbeddedServerHandle, LocalServerInfo};
use ferrite_studio_core::color_grade::{AutoBalanceResult, RgbHistogram256, compute_rgb_histogram};
use ferrite_studio_core::ffi::EngineCapabilities;
use ferrite_studio_core::pipeline::{AuxPaths, AuxPathsPatch};
use ferrite_studio_core::raw_import::ImportPhotoResponse;
use ferrite_studio_core::recipe::{ClassifiedFile, FerriteRecipe};
use ferrite_studio_core::tokenizer::TokenizerMode;
use ferrite_studio_core::{
    DarkroomParamsDto, DarkroomPreviewRequest, ExportImageRequest, ExportImageResponse,
    GenerateResponse, HealthResponse, LoraDryRunRequest, LoraDryRunResponse, LoraFoldRequest,
    LoraFoldResponse, ModelDescriptor, RecipeExportRequest, RecipeExportResponse,
    RecipeImportRequest, ScanModelsResponse, StudioService,
};
use tauri::State;

struct AppState {
    service: Arc<StudioService>,
    embedded_server: Mutex<Option<EmbeddedServerHandle>>,
}

#[tauri::command]
fn get_health(state: State<'_, AppState>) -> HealthResponse {
    state.service.health()
}

#[tauri::command]
fn get_capabilities(state: State<'_, AppState>) -> EngineCapabilities {
    state.service.capabilities()
}

#[tauri::command]
fn list_models(state: State<'_, AppState>) -> Vec<ModelDescriptor> {
    state.service.list_models()
}

#[tauri::command]
fn classify_files(state: State<'_, AppState>, paths: Vec<String>) -> Vec<ClassifiedFile> {
    state.service.classify_files(&paths)
}

#[tauri::command]
fn attach_library(state: State<'_, AppState>, path: String) -> EngineCapabilities {
    state.service.attach_library(Path::new(&path))
}

#[tauri::command]
fn load_tokenizer(state: State<'_, AppState>, path: String) -> Result<TokenizerMode, String> {
    state
        .service
        .load_tokenizer(Path::new(&path))
        .map_err(|e| e.to_string())
}

#[tauri::command]
fn register_model_path(
    state: State<'_, AppState>,
    id: String,
    path: String,
) -> Vec<ModelDescriptor> {
    state.service.register_model_path(&id, path)
}

#[tauri::command]
fn generate_shot(
    state: State<'_, AppState>,
    recipe: FerriteRecipe,
) -> Result<GenerateResponse, String> {
    state.service.generate(recipe).map_err(|e| e.to_string())
}

#[tauri::command]
fn darkroom_preview(state: State<'_, AppState>, req: DarkroomPreviewRequest) -> DarkroomParamsDto {
    state.service.darkroom_preview(&req)
}

#[tauri::command]
fn lora_dry_run(state: State<'_, AppState>, req: LoraDryRunRequest) -> LoraDryRunResponse {
    state.service.lora_dry_run(&req)
}

#[tauri::command]
fn lora_fold(state: State<'_, AppState>, req: LoraFoldRequest) -> LoraFoldResponse {
    state.service.lora_fold(&req)
}

#[tauri::command]
fn export_recipe(
    state: State<'_, AppState>,
    req: RecipeExportRequest,
) -> Result<RecipeExportResponse, String> {
    state.service.export_recipe(&req).map_err(|e| e.to_string())
}

#[tauri::command]
fn import_recipe(
    state: State<'_, AppState>,
    req: RecipeImportRequest,
) -> Result<FerriteRecipe, String> {
    state.service.import_recipe(&req).map_err(|e| e.to_string())
}

#[tauri::command]
fn export_image(
    state: State<'_, AppState>,
    req: ExportImageRequest,
) -> Result<ExportImageResponse, String> {
    state.service.export_image(&req).map_err(|e| e.to_string())
}

// ---------------------------------------------------------------------------
// Wave FD-S3: embedded loopback server + Studio Server v2 IPC surface
// ---------------------------------------------------------------------------

#[tauri::command]
fn get_local_server_info(state: State<'_, AppState>) -> Result<LocalServerInfo, String> {
    let guard = state.embedded_server.lock().map_err(|e| e.to_string())?;
    guard
        .as_ref()
        .map(EmbeddedServerHandle::info)
        .ok_or_else(|| "embedded loopback server is not running".to_string())
}

#[tauri::command]
fn import_photo_path(state: State<'_, AppState>, path: String) -> Result<ImportPhotoResponse, String> {
    state
        .service
        .import_photo_path(Path::new(&path))
        .map_err(|e| e.to_string())
}

#[tauri::command]
fn scan_models_dir(state: State<'_, AppState>, dir: String) -> Result<ScanModelsResponse, String> {
    state.service.scan_models_dir(Path::new(&dir)).map_err(|e| e.to_string())
}

#[tauri::command]
fn get_aux_paths(state: State<'_, AppState>) -> AuxPaths {
    state.service.aux_paths()
}

#[tauri::command]
fn register_aux_paths(state: State<'_, AppState>, patch: AuxPathsPatch) -> AuxPaths {
    state.service.register_aux_paths(patch)
}

#[tauri::command]
fn auto_balance_shot(state: State<'_, AppState>, shot_id: String) -> Result<AutoBalanceResult, String> {
    state.service.auto_balance_shot(&shot_id).map_err(|e| e.to_string())
}

#[tauri::command]
fn get_shot_histogram(state: State<'_, AppState>, shot_id: String) -> Result<RgbHistogram256, String> {
    let shot = state
        .service
        .get_shot(&shot_id)
        .ok_or_else(|| format!("shot {shot_id} not found"))?;
    Ok(compute_rgb_histogram(&shot.preview_rgb8))
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let service = Arc::new(StudioService::new_auto());
    // Always start the embedded loopback server on launch: honor FERRITE_STUDIO_API_PORT when set,
    // otherwise bind 127.0.0.1:0 for an OS-assigned ephemeral free port.
    let env_port = std::env::var("FERRITE_STUDIO_API_PORT")
        .ok()
        .and_then(|s| s.parse::<u16>().ok());
    let embedded_server = match EmbeddedServerHandle::spawn(Arc::clone(&service), env_port) {
        Ok(handle) => Some(handle),
        Err(e) => {
            eprintln!("ferrite studio embedded loopback server failed to start: {e}");
            None
        }
    };

    tauri::Builder::default()
        .manage(AppState {
            service,
            embedded_server: Mutex::new(embedded_server),
        })
        .invoke_handler(tauri::generate_handler![
            get_health,
            get_capabilities,
            list_models,
            classify_files,
            attach_library,
            load_tokenizer,
            register_model_path,
            generate_shot,
            darkroom_preview,
            lora_dry_run,
            lora_fold,
            export_recipe,
            import_recipe,
            export_image,
            get_local_server_info,
            import_photo_path,
            scan_models_dir,
            get_aux_paths,
            register_aux_paths,
            auto_balance_shot,
            get_shot_histogram,
        ])
        .run(tauri::generate_context!())
        .expect("error while running Ferrite Studio");
}
