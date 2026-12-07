//! Thin Tauri v2 IPC wrapper delegating 100% of business logic to `ferrite-studio-core`.
//!
//! Optionally starts the embedded `127.0.0.1` JSON/HTTP API when `FERRITE_STUDIO_API_PORT` is set
//! (e.g. `7865`) so external CLI tools or a thin ComfyUI bridge share the exact same engine state.

use std::path::Path;
use std::sync::{Arc, Mutex};

use ferrite_studio_core::ffi::EngineCapabilities;
use ferrite_studio_core::recipe::{ClassifiedFile, FerriteRecipe};
use ferrite_studio_core::server::LocalHttpServer;
use ferrite_studio_core::tokenizer::TokenizerMode;
use ferrite_studio_core::{
    DarkroomParamsDto, DarkroomPreviewRequest, ExportImageRequest, ExportImageResponse,
    GenerateResponse, HealthResponse, LoraDryRunRequest, LoraDryRunResponse, LoraFoldRequest,
    LoraFoldResponse, ModelDescriptor, RecipeExportRequest, RecipeExportResponse,
    RecipeImportRequest, StudioService,
};
use tauri::State;

struct AppState {
    service: Arc<StudioService>,
    _http_server: Mutex<Option<LocalHttpServer>>,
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

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let service = Arc::new(StudioService::new_auto());
    let http_server = std::env::var("FERRITE_STUDIO_API_PORT")
        .ok()
        .and_then(|s| s.parse::<u16>().ok())
        .and_then(|port| LocalHttpServer::spawn(Arc::clone(&service), port).ok());

    tauri::Builder::default()
        .manage(AppState {
            service,
            _http_server: Mutex::new(http_server),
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
        ])
        .run(tauri::generate_context!())
        .expect("error while running Ferrite Studio");
}
