//! `ferrite-server` — unified networked Ferrite-DiT server powering LAN/WAN remote deployment of
//! Ferrite-DiT for Studio Web/Tauri, ComfyUI remote nodes, CLI, and MCP clients.

#![deny(clippy::all)]
#![recursion_limit = "256"]

pub mod assets;
// Wave FD-S3: embedded loopback studio server for the Tauri v2 desktop shell.
pub mod embedded;
pub mod jobs;
pub mod mcp;

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{FromRequest, Multipart, Path as AxumPath, Query, Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::{SinkExt, StreamExt};
use serde::Deserialize;
use sha2::Digest;
use subtle::ConstantTimeEq;
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;

use ferrite_studio_core::color_grade::{ProColorGrade, compute_rgb_histogram};
use ferrite_studio_core::ffi::{DynamicEngine, FditLensMatchConfig, FditSkinBlotchV8Config};
use ferrite_studio_core::pipeline::{
    AuxPathsPatch, Ben3MattingRequest, DepthBokehRequest, DepthEstimateRequest,
    SeedVr2UpscaleOptRequest, depth_stats, normalize_depth_to_rgb8,
};
use ferrite_studio_core::shot_store::{
    decode_image_rgb8, encode_jpeg_rgb8, encode_png_rgb8, encode_webp_rgb8,
};
use ferrite_studio_core::{
    ClassifyRequest, DarkroomPreviewRequest, ExportFormat, ExportImageRequest, LoraDryRunRequest,
    LoraFoldRequest, PreviewFormat, RecipeExportRequest, RecipeImportRequest, ServiceError,
    StudioService,
    recipe::{
        EditBlendMode, EditTaskMode, FerriteRecipe, GuidanceMode, OutpaintPadMode, SamplerKind,
        SchedulerKind, StepCacheMode,
    },
};
// Wave FD-W25l-v2: zero-Python V8 safe RAII engines exposed over HTTP + MCP.
use ferrite_studio_core::{
    FDIT_ROI_MAX_SHAPES, LensMatchPreset, ProtectedShape, SkinBlotchV8Preset,
    apply_lens_match_rgb_f32, apply_skin_blotch_v8_rgb_f32, lens_match_config_for_preset,
    restore_roi_chain_lock_u8, skin_blotch_v8_config_for_preset,
};

use crate::assets::{AssetMeta, AssetStore};
use crate::jobs::{JobManager, JobRecord, JobRequest};

/// Default asset byte cap (512 MiB).
pub const DEFAULT_MAX_ASSET_BYTES: usize = 512 * 1024 * 1024;
/// Default upload body cap (64 MiB).
pub const DEFAULT_MAX_UPLOAD_BYTES: usize = 64 * 1024 * 1024;

/// Runtime configuration for the server.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub bind: SocketAddr,
    pub api_key: Option<String>,
    pub cors_origins: Vec<String>,
    pub serve_ui_dir: Option<PathBuf>,
    pub asset_dir: PathBuf,
    pub max_asset_bytes: usize,
    pub max_upload_bytes: usize,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            bind: "127.0.0.1:7865"
                .parse()
                .unwrap_or_else(|_| SocketAddr::from(([127, 0, 0, 1], 7865))),
            api_key: None,
            cors_origins: Vec::new(),
            serve_ui_dir: None,
            asset_dir: PathBuf::from("ferrite-server-assets"),
            max_asset_bytes: DEFAULT_MAX_ASSET_BYTES,
            max_upload_bytes: DEFAULT_MAX_UPLOAD_BYTES,
        }
    }
}

/// Shared state handed to every handler.
#[derive(Clone)]
pub struct ServerState {
    pub service: Arc<StudioService>,
    pub jobs: Arc<JobManager>,
    pub assets: Arc<AssetStore>,
    pub config: Arc<ServerConfig>,
    /// Process start instant, reported as `uptime_s` by `/v1/health`.
    pub started: std::time::Instant,
    /// Wave FD-W25l-v2: dedicated probed handle for the zero-Python V8 photo/color-optics engines
    /// (skin blotch V8 / optical lens match / ROI chain lock). Probed once at construction; an
    /// offline host keeps every live path answering a clean 503 while `dry_run` stays fully offline.
    pub engine: Arc<DynamicEngine>,
}

impl ServerState {
    pub fn new(
        service: Arc<StudioService>,
        assets: Arc<AssetStore>,
        config: Arc<ServerConfig>,
    ) -> Self {
        let jobs = Arc::new(JobManager::new(Arc::clone(&service), Arc::clone(&assets)));
        Self {
            service,
            jobs,
            assets,
            config,
            started: std::time::Instant::now(),
            engine: Arc::new(DynamicEngine::probe_auto()),
        }
    }
}

/// Handler errors mapped to HTTP status codes + JSON bodies.
#[derive(Debug, thiserror::Error)]
pub enum ApiError {
    #[error("{0}")]
    BadRequest(String),
    #[error("{0}")]
    NotFound(String),
    #[error("unauthorized")]
    Unauthorized,
    #[error("payload too large")]
    PayloadTooLarge,
    /// The depth engine / MoGe-2 checkpoint is not available (offline server): honest 503.
    #[error("service unavailable: {0}")]
    ServiceUnavailable(String),
    #[error("{0}")]
    Internal(String),
}

impl From<ServiceError> for ApiError {
    fn from(e: ServiceError) -> Self {
        match e {
            ServiceError::InvalidRequest(m) => ApiError::BadRequest(m),
            // Recipe validation failures are client errors, not engine faults.
            ServiceError::Recipe(e) => ApiError::BadRequest(e.to_string()),
            other => ApiError::Internal(other.to_string()),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let (status, msg) = match self {
            ApiError::BadRequest(m) => (StatusCode::BAD_REQUEST, m),
            ApiError::NotFound(m) => (StatusCode::NOT_FOUND, m),
            ApiError::Unauthorized => (StatusCode::UNAUTHORIZED, "unauthorized".to_string()),
            ApiError::PayloadTooLarge => (
                StatusCode::PAYLOAD_TOO_LARGE,
                "payload too large".to_string(),
            ),
            ApiError::ServiceUnavailable(m) => (StatusCode::SERVICE_UNAVAILABLE, m),
            ApiError::Internal(m) => (StatusCode::INTERNAL_SERVER_ERROR, m),
        };
        (status, Json(serde_json::json!({ "error": msg }))).into_response()
    }
}

type ApiResult<T> = Result<T, ApiError>;

/// Build the full router (protected `/v1/*` + public health + `/api/*` aliases + static UI).
pub fn build_router(state: ServerState) -> Router {
    let state = Arc::new(state);
    let protected = Router::new()
        // capabilities + models
        .route("/v1/capabilities", get(get_capabilities))
        .route("/v1/models", get(list_models))
        .route("/v1/models/load", post(load_model))
        .route("/v1/models/unload", post(unload_models))
        // assets
        .route("/v1/assets", post(post_asset))
        .route("/v1/assets/{sha}", get(get_asset).delete(delete_asset))
        // jobs
        .route("/v1/jobs", post(post_job).get(list_jobs))
        .route("/v1/jobs/{id}", axum::routing::get(get_job))
        .route("/v1/jobs/{id}/cancel", post(cancel_job))
        .route("/v1/jobs/{id}/events", get(job_events))
        .route("/v1/ws", get(ws_upgrade))
        // Wave FD-W6c-v2: OpenAI-style image endpoints forwarding every W6b1/W6b2/W6b3b knob
        .route("/v1/images/generations", post(images_generations))
        .route("/v1/images/edits", post(images_edits))
        .route("/v1/upscale", post(upscale_image))
        // darkroom + shots
        .route("/v1/darkroom/render", post(darkroom_render))
        .route("/v1/shots", get(list_shots))
        .route("/v1/shots/{id}/image", get(shot_image))
        // Wave FD-S2: photo import + live histogram + Pro Color Grade + auto balance + model scan
        // + aux paths + batch export
        .route("/v1/shots/import", post(shots_import))
        .route("/v1/shots/{id}/histogram", get(shot_histogram))
        .route("/v1/darkroom/grade", post(darkroom_grade))
        .route("/v1/darkroom/grade-json", post(darkroom_grade_json))
        .route("/v1/darkroom/auto-balance", post(darkroom_auto_balance))
        .route("/v1/models/scan", post(models_scan))
        .route("/v1/models/aux", get(models_aux_get).post(models_aux_post))
        .route("/v1/batch/export", post(batch_export))
        // Wave FD-W10c2: MoGe-2 metric depth estimate + physical optical bokeh
        .route("/v1/depth/estimate", post(depth_estimate))
        .route("/v1/depth/bokeh", post(depth_bokeh))
        // Wave FD-W11d: PramaLLC/BEN3 foreground matting
        .route("/v1/matting/ben3", post(matting_ben3))
        // Wave FD-W25l-v2: zero-Python V8 skin-blotch / optical lens-match / ROI chain-lock engines
        .route("/v1/v8/skin-blotch", post(v8_skin_blotch))
        .route("/v1/v8/lens-match", post(v8_lens_match))
        .route("/v1/v8/roi-chain-lock", post(v8_roi_chain_lock))
        // lora + export
        .route("/v1/lora/dry-run", post(lora_dry_run))
        .route("/v1/lora/fold", post(lora_fold))
        .route("/v1/export", post(export_image))
        // MCP
        .route("/v1/mcp", post(mcp_endpoint))
        // backward-compatible /api/* aliases
        .route("/api/capabilities", get(get_capabilities))
        .route("/api/models", get(list_models))
        .route("/api/classify", post(classify_files))
        .route("/api/generate", post(generate_sync))
        .route("/api/darkroom/preview", post(darkroom_preview))
        .route("/api/depth/estimate", post(depth_estimate))
        .route("/api/depth/bokeh", post(depth_bokeh))
        .route("/api/matting/ben3", post(matting_ben3))
        .route("/api/lora/dry-run", post(lora_dry_run))
        .route("/api/lora/fold", post(lora_fold))
        .route("/api/recipe/export", post(recipe_export))
        .route("/api/recipe/import", post(recipe_import))
        .route("/api/export", post(export_image_api))
        // Wave FD-S2 /api/* aliases for the new Studio Server v2 surface.
        .route("/api/shots/import", post(shots_import))
        .route("/api/shots/{id}/histogram", get(shot_histogram))
        .route("/api/darkroom/grade", post(darkroom_grade))
        .route("/api/darkroom/grade-json", post(darkroom_grade_json))
        .route("/api/darkroom/auto-balance", post(darkroom_auto_balance))
        .route("/api/models/scan", post(models_scan))
        .route("/api/models/aux", get(models_aux_get).post(models_aux_post))
        .route("/api/batch/export", post(batch_export))
        .layer(axum::middleware::from_fn_with_state(
            Arc::clone(&state),
            require_auth,
        ));

    let public = Router::new()
        .route("/v1/health", get(health))
        .route("/api/health", get(health));

    let mut app = public
        .merge(protected)
        .layer(cors_layer_config(&state))
        .layer(tower_http::limit::RequestBodyLimitLayer::new(
            state.config.max_upload_bytes,
        ));

    if state.config.serve_ui_dir.is_some() {
        app = app.fallback(get(static_fallback));
    }
    app.with_state(state)
}

fn cors_layer_config(state: &Arc<ServerState>) -> tower_http::cors::CorsLayer {
    let config = &state.config;
    use tower_http::cors::{AllowOrigin, CorsLayer};
    let mut layer = CorsLayer::new()
        .allow_methods(tower_http::cors::Any)
        .allow_headers(tower_http::cors::Any)
        // Browsers must be able to read these on cross-origin GETs (darkroom timing + downloads).
        .expose_headers([
            axum::http::HeaderName::from_static("x-darkroom-ms"),
            axum::http::HeaderName::from_static("x-engine-mode"),
            axum::http::HeaderName::from_static("x-stages-run"),
            axum::http::HeaderName::from_static("content-disposition"),
        ]);
    if config.cors_origins.is_empty() {
        layer = layer.allow_origin(AllowOrigin::any());
    } else {
        let origins: Vec<axum::http::HeaderValue> = config
            .cors_origins
            .iter()
            .filter_map(|o| axum::http::HeaderValue::from_str(o).ok())
            .collect();
        if !origins.is_empty() {
            layer = layer.allow_origin(AllowOrigin::list(origins));
        }
    }
    layer
}

// ---------------------------------------------------------------------------
// Auth middleware (constant-time Bearer + query token on GET SSE/WS only)
// ---------------------------------------------------------------------------

fn constant_time_key_eq(expected: &str, provided: &str) -> bool {
    // SHA-256 both sides first so the constant-time compare never leaks token length.
    let exp = sha2::Sha256::digest(expected.as_bytes());
    let prov = sha2::Sha256::digest(provided.as_bytes());
    exp.ct_eq(&prov).into()
}

fn query_token_allowed(method: &axum::http::Method, path: &str) -> bool {
    if *method != axum::http::Method::GET {
        return false;
    }
    path == "/v1/ws" || (path.starts_with("/v1/jobs/") && path.ends_with("/events"))
}

fn query_has_token(query: Option<&str>, key: &str) -> bool {
    let Some(query) = query else { return false };
    query.split('&').any(|pair| {
        pair.split_once('=').is_some_and(|(k, v)| {
            k == "token"
                && percent_decode(v)
                    .as_deref()
                    .is_some_and(|decoded| constant_time_key_eq(key, decoded))
        })
    })
}

async fn require_auth(
    State(state): State<Arc<ServerState>>,
    req: Request<axum::body::Body>,
    next: axum::middleware::Next,
) -> Response {
    let Some(key) = state.config.api_key.clone() else {
        return next.run(req).await;
    };
    let (parts, body) = req.into_parts();
    let bearer_ok = parts
        .headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .is_some_and(|provided| constant_time_key_eq(&key, provided));
    let query_ok = query_token_allowed(&parts.method, parts.uri.path())
        && query_has_token(parts.uri.query(), &key);
    if bearer_ok || query_ok {
        next.run(Request::from_parts(parts, body)).await
    } else {
        ApiError::Unauthorized.into_response()
    }
}

// ---------------------------------------------------------------------------
// Health / capabilities / models
// ---------------------------------------------------------------------------

async fn health(
    headers: HeaderMap,
    State(state): State<Arc<ServerState>>,
) -> ApiResult<Json<serde_json::Value>> {
    let auth_required = state.config.api_key.is_some();
    let authenticated = state.config.api_key.as_deref().is_some_and(|key| {
        headers
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.strip_prefix("Bearer "))
            .is_some_and(|p| constant_time_key_eq(key, p))
    });
    let st = Arc::clone(&state);
    let h = tokio::task::spawn_blocking(move || st.service.health())
        .await
        .map_err(|e| ApiError::Internal(format!("worker join: {e}")))?;
    let mut body = serde_json::json!({
        "status": h.status,
        "version": h.version,
        "engine_mode": h.engine_mode,
        "tokenizer_mode": h.tokenizer_mode,
        "prompt_cache": h.prompt_cache,
        "auth_required": auth_required,
        "uptime_s": state.started.elapsed().as_secs_f64(),
        "queue_depth": state.jobs.queue_depth(),
    });
    // Sensitive fields only for authenticated (or auth-free) callers.
    if !auth_required || authenticated {
        body["paths"] = serde_json::json!([
            "/v1/health",
            "/v1/capabilities",
            "/v1/models",
            "/v1/assets",
            "/v1/jobs",
            "/v1/ws",
            "/v1/mcp",
            "/v1/darkroom/render",
            "/v1/shots",
            "/v1/export",
            "/v1/v8/skin-blotch",
            "/v1/v8/lens-match",
            "/v1/v8/roi-chain-lock"
        ]);
        let svc = Arc::clone(&state.service);
        let vram = tokio::task::spawn_blocking(move || svc.vram_info())
            .await
            .map_err(|e| ApiError::Internal(format!("worker join: {e}")))?;
        body["vram"] = serde_json::json!(vram);
    }
    Ok(Json(body))
}

async fn get_capabilities(
    State(state): State<Arc<ServerState>>,
) -> ApiResult<Json<serde_json::Value>> {
    let st = Arc::clone(&state);
    let v = tokio::task::spawn_blocking(move || {
        serde_json::json!({
            "capabilities": st.service.capabilities(),
            "loaded_models": st.service.loaded_models(),
            "vram_info": st.service.vram_info(),
            "shot_store_stats": st.service.shot_store_stats(),
            "asset_store_stats": st.assets.stats(),
        })
    })
    .await
    .map_err(|e| ApiError::Internal(format!("worker join: {e}")))?;
    Ok(Json(v))
}

async fn list_models(
    State(state): State<Arc<ServerState>>,
) -> ApiResult<Json<Vec<ferrite_studio_core::ModelDescriptor>>> {
    let st = Arc::clone(&state);
    let models = tokio::task::spawn_blocking(move || st.service.list_models())
        .await
        .map_err(|e| ApiError::Internal(format!("worker join: {e}")))?;
    Ok(Json(models))
}

#[derive(Deserialize)]
struct LoadModelBody {
    id: String,
    path: String,
    /// Model slot to attach: `dit` (default), `vae`, `te`, `tokenizer`, `library`,
    /// `seedvr2_vae`, `minimax_vae`, or `moge2` (MoGe-2 depth checkpoint).
    #[serde(default)]
    kind: Option<String>,
}

async fn load_model(
    State(state): State<Arc<ServerState>>,
    Json(body): Json<LoadModelBody>,
) -> ApiResult<Json<serde_json::Value>> {
    let kind = body.kind.as_deref().unwrap_or("dit").to_string();
    let id = body.id.clone();
    let path = body.path.clone();
    let st = Arc::clone(&state);
    let value = tokio::task::spawn_blocking(move || -> ApiResult<serde_json::Value> {
        match kind.as_str() {
            "dit" => Ok(serde_json::json!({
                "ok": true,
                "kind": kind,
                "models": st.service.register_model_path(&id, path),
            })),
            "vae" => {
                st.service.register_vae_path(path);
                Ok(serde_json::json!({ "ok": true, "kind": kind }))
            }
            "te" => {
                st.service.register_te_path(path);
                Ok(serde_json::json!({ "ok": true, "kind": kind }))
            }
            "tokenizer" => {
                let mode = st
                    .service
                    .load_tokenizer(Path::new(&path))
                    .map_err(|e| ApiError::BadRequest(e.to_string()))?;
                Ok(serde_json::json!({ "ok": true, "kind": kind, "tokenizer_mode": mode }))
            }
            "library" => {
                let caps = st.service.attach_library(Path::new(&path));
                Ok(serde_json::json!({ "ok": true, "kind": kind, "capabilities": caps }))
            }
            "seedvr2_vae" => {
                st.service.register_seedvr2_vae_path(path);
                Ok(serde_json::json!({ "ok": true, "kind": kind }))
            }
            "minimax_vae" => {
                st.service.register_minimax_vae_path(path);
                Ok(serde_json::json!({ "ok": true, "kind": kind }))
            }
            "moge2" => {
                reject_parent_dir("path", &path)?;
                st.service.register_moge2_path(path);
                Ok(serde_json::json!({ "ok": true, "kind": kind }))
            }
            other => Err(ApiError::BadRequest(format!(
                "unknown model kind '{other}' (expected dit|vae|te|tokenizer|library|seedvr2_vae|minimax_vae|moge2)"
            ))),
        }
    })
    .await
    .map_err(|e| ApiError::Internal(format!("worker join: {e}")))??;
    Ok(Json(value))
}

async fn unload_models(
    State(state): State<Arc<ServerState>>,
) -> ApiResult<Json<serde_json::Value>> {
    let st = Arc::clone(&state);
    let v = tokio::task::spawn_blocking(move || {
        st.service.unload_models();
        serde_json::json!({ "ok": true, "vram": st.service.vram_info() })
    })
    .await
    .map_err(|e| ApiError::Internal(format!("worker join: {e}")))?;
    Ok(Json(v))
}

// ---------------------------------------------------------------------------
// Wave FD-W10c2: MoGe-2 depth estimate + physical optical bokeh
// ---------------------------------------------------------------------------

/// Map a depth-pipeline [`ServiceError`] onto HTTP semantics: client mistakes are 400s; an
/// offline engine / missing MoGe-2 checkpoint is an honest 503 (`ServiceUnavailable`).
fn map_depth_error(e: ServiceError) -> ApiError {
    match e {
        ServiceError::InvalidRequest(m) => ApiError::BadRequest(m),
        ServiceError::Engine(m) | ServiceError::MissingAsset(m) => ApiError::ServiceUnavailable(m),
        other => ApiError::Internal(other.to_string()),
    }
}

/// Decode an inline base64 image payload (standard alphabet, whitespace tolerated).
fn decode_b64_image(b64: &str) -> Result<Vec<u8>, ApiError> {
    use base64::Engine as _;
    base64::engine::general_purpose::STANDARD
        .decode(b64.trim())
        .map_err(|e| ApiError::BadRequest(format!("base64 image decode failed: {e}")))
}

/// Resolve input image bytes from either an AssetStore SHA key or an inline base64 payload.
fn resolve_depth_image_bytes(
    assets: &AssetStore,
    image_sha256: Option<String>,
    image_png_b64: Option<String>,
    image_bytes_b64: Option<String>,
) -> Result<Vec<u8>, ApiError> {
    if let Some(sha) = image_sha256.as_deref() {
        if !crate::assets::is_valid_sha256(sha) {
            return Err(ApiError::BadRequest(format!(
                "invalid image_sha256 '{sha}'"
            )));
        }
        let (bytes, _) = assets
            .get(sha)
            .ok_or_else(|| ApiError::NotFound(format!("asset {sha} not found")))?;
        return Ok(bytes);
    }
    let b64 = image_png_b64
        .as_deref()
        .or(image_bytes_b64.as_deref())
        .ok_or_else(|| {
            ApiError::BadRequest(
                "depth request requires image_sha256 or inline image_png_b64/image_bytes_b64"
                    .to_string(),
            )
        })?;
    decode_b64_image(b64)
}

/// `POST /v1/depth/estimate` body: asset-SHA or inline-base64 image plus optional output flags.
#[derive(Deserialize)]
pub(crate) struct DepthEstimateBody {
    #[serde(default)]
    pub image_sha256: Option<String>,
    #[serde(default)]
    pub image_png_b64: Option<String>,
    #[serde(default)]
    pub image_bytes_b64: Option<String>,
    #[serde(default = "default_true")]
    pub want_normal_png: bool,
    #[serde(default = "default_true")]
    pub want_mask_png: bool,
}

fn default_true() -> bool {
    true
}

/// Run the real MoGe-2 depth estimate and store depth/normal/mask PNGs in the [`AssetStore`].
pub(crate) fn depth_estimate_core(
    state: &ServerState,
    body: &DepthEstimateBody,
) -> Result<serde_json::Value, ApiError> {
    let input_bytes = resolve_depth_image_bytes(
        &state.assets,
        body.image_sha256.clone(),
        body.image_png_b64.clone(),
        body.image_bytes_b64.clone(),
    )?;
    let req = DepthEstimateRequest {
        input_bytes,
        want_normal_png: body.want_normal_png,
        want_mask_png: body.want_mask_png,
    };
    let resp = state
        .service
        .depth_estimate(&req)
        .map_err(map_depth_error)?;
    let mut out = serde_json::json!({
        "ok": true,
        "kind": "depth_estimate",
        "tag": "moge2",
        "width": resp.width,
        "height": resp.height,
        "elapsed_ms": resp.elapsed_ms,
        "min_depth_m": resp.min_depth_m,
        "max_depth_m": resp.max_depth_m,
        "median_depth_m": resp.median_depth_m,
        "preview_png_b64": resp.preview_png_b64,
    });
    // Metric depth plane -> normalized gray PNG asset (ComfyUI nodes download it by SHA).
    let gray = normalize_depth_to_rgb8(&resp.depth_f32, resp.min_depth_m, resp.max_depth_m);
    let png = encode_png_rgb8(&gray, resp.width, resp.height)
        .map_err(|e| ApiError::Internal(format!("depth PNG encode failed: {e}")))?;
    let meta = state
        .assets
        .put(&png, "image/png")
        .map_err(|e| ApiError::Internal(format!("asset store put failed: {e}")))?;
    out["depth_asset_sha256"] = serde_json::json!(meta.sha256);
    if let Some(b64) = resp.normal_png_b64.as_deref() {
        let bytes = decode_b64_image(b64)?;
        let meta = state
            .assets
            .put(&bytes, "image/png")
            .map_err(|e| ApiError::Internal(format!("asset store put failed: {e}")))?;
        out["normal_asset_sha256"] = serde_json::json!(meta.sha256);
    }
    if let Some(b64) = resp.mask_png_b64.as_deref() {
        let bytes = decode_b64_image(b64)?;
        let meta = state
            .assets
            .put(&bytes, "image/png")
            .map_err(|e| ApiError::Internal(format!("asset store put failed: {e}")))?;
        out["mask_asset_sha256"] = serde_json::json!(meta.sha256);
    }
    Ok(out)
}

async fn depth_estimate(
    State(state): State<Arc<ServerState>>,
    Json(body): Json<DepthEstimateBody>,
) -> ApiResult<Json<serde_json::Value>> {
    let st = Arc::clone(&state);
    let v = tokio::task::spawn_blocking(move || depth_estimate_core(&st, &body))
        .await
        .map_err(|e| ApiError::Internal(format!("worker join: {e}")))??;
    Ok(Json(v))
}

/// Accept JSON booleans *or* integers `0`/`1` (some ComfyUI-style payloads send int flags);
/// reject anything else so malformed knobs fail closed instead of silently coercing.
fn lenient_opt_bool<'de, D>(deserializer: D) -> Result<Option<bool>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct LenientBool;
    impl serde::de::Visitor<'_> for LenientBool {
        type Value = Option<bool>;
        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("a boolean or integer 0/1")
        }
        fn visit_bool<E>(self, v: bool) -> Result<Self::Value, E> {
            Ok(Some(v))
        }
        fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            match v {
                0 => Ok(Some(false)),
                1 => Ok(Some(true)),
                _ => Err(E::custom(format!("expected boolean or 0/1, got {v}"))),
            }
        }
        fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            match v {
                0 => Ok(Some(false)),
                1 => Ok(Some(true)),
                _ => Err(E::custom(format!("expected boolean or 0/1, got {v}"))),
            }
        }
        fn visit_unit<E>(self) -> Result<Self::Value, E> {
            Ok(None)
        }
    }
    deserializer.deserialize_any(LenientBool)
}

/// Optional bokeh knob overrides; nested `config` object wins over flat top-level fields.
#[derive(Deserialize, Default)]
#[serde(default)]
pub(crate) struct DepthBokehKnobs {
    pub focus_depth: Option<f32>,
    pub aperture_radius_px: Option<f32>,
    pub near_scale: Option<f32>,
    pub far_scale: Option<f32>,
    pub blades: Option<i32>,
    pub highlight_gain: Option<f32>,
    pub highlight_thresh: Option<f32>,
    #[serde(default, deserialize_with = "lenient_opt_bool")]
    pub cats_eye: Option<bool>,
    #[serde(default, deserialize_with = "lenient_opt_bool")]
    pub input_is_srgb: Option<bool>,
    #[serde(default, deserialize_with = "lenient_opt_bool")]
    pub output_as_srgb: Option<bool>,
}

/// Resolved bokeh knobs with the physical defaults from `FerriteDepthBokeh` INPUT_TYPES.
pub(crate) struct ResolvedBokehKnobs {
    pub focus_depth: f32,
    pub aperture_radius_px: f32,
    pub near_scale: f32,
    pub far_scale: f32,
    pub blades: i32,
    pub highlight_gain: f32,
    pub highlight_thresh: f32,
    pub cats_eye: bool,
    pub input_is_srgb: bool,
    pub output_as_srgb: bool,
}

impl ResolvedBokehKnobs {
    fn resolve(config: Option<&DepthBokehKnobs>, flat: &DepthBokehKnobs) -> Self {
        let pickf = |a: Option<f32>, b: Option<f32>, d: f32| a.or(b).unwrap_or(d);
        let cfg = config;
        Self {
            focus_depth: pickf(cfg.and_then(|c| c.focus_depth), flat.focus_depth, 2.0),
            aperture_radius_px: pickf(
                cfg.and_then(|c| c.aperture_radius_px),
                flat.aperture_radius_px,
                18.0,
            ),
            near_scale: pickf(cfg.and_then(|c| c.near_scale), flat.near_scale, 18.0),
            far_scale: pickf(cfg.and_then(|c| c.far_scale), flat.far_scale, 24.0),
            blades: cfg.and_then(|c| c.blades).or(flat.blades).unwrap_or(6),
            highlight_gain: pickf(cfg.and_then(|c| c.highlight_gain), flat.highlight_gain, 1.5),
            highlight_thresh: pickf(
                cfg.and_then(|c| c.highlight_thresh),
                flat.highlight_thresh,
                0.8,
            ),
            cats_eye: cfg
                .and_then(|c| c.cats_eye)
                .or(flat.cats_eye)
                .unwrap_or(true),
            input_is_srgb: cfg
                .and_then(|c| c.input_is_srgb)
                .or(flat.input_is_srgb)
                .unwrap_or(true),
            output_as_srgb: cfg
                .and_then(|c| c.output_as_srgb)
                .or(flat.output_as_srgb)
                .unwrap_or(true),
        }
    }
}

/// `POST /v1/depth/bokeh` body (ComfyUI sends a nested `config`; CLI/MCP may send flat knobs).
#[derive(Deserialize)]
pub(crate) struct DepthBokehBody {
    #[serde(default)]
    pub image_sha256: Option<String>,
    #[serde(default)]
    pub image_png_b64: Option<String>,
    #[serde(default)]
    pub image_bytes_b64: Option<String>,
    /// Raw little-endian f32 metric depth plane asset ([H, W] row-major); MoGe-2 infers when absent.
    #[serde(default)]
    pub depth_sha256: Option<String>,
    #[serde(default)]
    pub config: Option<DepthBokehKnobs>,
    #[serde(flatten)]
    pub knobs: DepthBokehKnobs,
}

/// Exact signed-CoC formula from `cuda/include/fdit_depth.h` / `fdit_depth_bokeh.cu`:
/// `coc = clamp((depth - focus_depth) / max(depth, 1e-4) * scale, -max_r, +max_r)` with
/// `scale = near_scale` when `depth < focus_depth`, else `far_scale`; non-finite depth
/// contributes zero CoC (kernel contract).
fn coc_of(depth: f32, k: &ResolvedBokehKnobs) -> f32 {
    if !depth.is_finite() {
        return 0.0;
    }
    let dd = depth.max(1e-4);
    let scale = if depth < k.focus_depth {
        k.near_scale
    } else {
        k.far_scale
    };
    let coc = (depth - k.focus_depth) / dd * scale;
    coc.clamp(-k.aperture_radius_px, k.aperture_radius_px)
}

/// Focus-mask soft ramp mirroring `k_bokeh_pre` exactly:
/// `mask = max_r > 0 ? clamp(1 - |coc| / max_r, 0, 1) : 1`, quantized to u8 gray.
fn focus_mask_u8(plane: &[f32], k: &ResolvedBokehKnobs) -> Vec<u8> {
    plane
        .iter()
        .map(|&d| {
            let coc = coc_of(d, k);
            let m = if k.aperture_radius_px > 0.0 {
                (1.0 - coc.abs() / k.aperture_radius_px).clamp(0.0, 1.0)
            } else {
                1.0
            };
            (m * 255.0).round() as u8
        })
        .collect()
}

/// Run physical optical depth bokeh (chaining a MoGe-2 estimate first when no explicit depth
/// plane is supplied), store the result PNG + focus mask as assets, and return shot metadata.
pub(crate) fn depth_bokeh_core(
    state: &ServerState,
    body: &DepthBokehBody,
) -> Result<serde_json::Value, ApiError> {
    let input_bytes = resolve_depth_image_bytes(
        &state.assets,
        body.image_sha256.clone(),
        body.image_png_b64.clone(),
        body.image_bytes_b64.clone(),
    )?;
    let knobs = ResolvedBokehKnobs::resolve(body.config.as_ref(), &body.knobs);

    // Explicit caller depth plane (raw LE f32 asset) wins over MoGe-2 inference.
    let depth_plane: Option<Vec<f32>> = match body.depth_sha256.as_deref() {
        Some(sha) => {
            if !crate::assets::is_valid_sha256(sha) {
                return Err(ApiError::BadRequest(format!(
                    "invalid depth_sha256 '{sha}'"
                )));
            }
            let (bytes, _) = state
                .assets
                .get(sha)
                .ok_or_else(|| ApiError::NotFound(format!("asset {sha} not found")))?;
            if bytes.is_empty() || bytes.len() % 4 != 0 {
                return Err(ApiError::BadRequest(
                    "depth asset must be a non-empty little-endian f32 plane".to_string(),
                ));
            }
            Some(
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect(),
            )
        }
        None => None,
    };

    let mut req = DepthBokehRequest {
        input_bytes: input_bytes.clone(),
        depth_f32: depth_plane.clone(),
        focus_depth: knobs.focus_depth,
        aperture_radius_px: knobs.aperture_radius_px,
        near_scale: knobs.near_scale,
        far_scale: knobs.far_scale,
        blades: knobs.blades,
        highlight_gain: knobs.highlight_gain,
        highlight_thresh: knobs.highlight_thresh,
        cats_eye: knobs.cats_eye,
        input_is_srgb: knobs.input_is_srgb,
        output_as_srgb: knobs.output_as_srgb,
    };
    // Fail-closed knob validation BEFORE any engine touch so an offline server still answers 400s.
    req.validate().map_err(map_depth_error)?;

    // Depth stats + plane for the focus mask: explicit asset wins; otherwise chain a MoGe-2
    // estimate (same semantics as the ComfyUI node's remote chaining path).
    let (plane_for_mask, stats) = match depth_plane {
        Some(plane) => {
            let (mn, mx, md) = depth_stats(&plane);
            (Some(plane), (mn, mx, md))
        }
        None => {
            let est = state
                .service
                .depth_estimate(&DepthEstimateRequest {
                    input_bytes: input_bytes.clone(),
                    want_normal_png: false,
                    want_mask_png: false,
                })
                .map_err(map_depth_error)?;
            (
                Some(est.depth_f32.clone()),
                (est.min_depth_m, est.max_depth_m, est.median_depth_m),
            )
        }
    };

    req.depth_f32 = plane_for_mask.clone();
    let resp = state.service.depth_bokeh(&req).map_err(map_depth_error)?;

    let mut out = serde_json::json!({
        "ok": true,
        "kind": "depth_bokeh",
        "tag": "bokeh",
        "shot_id": resp.shot_id,
        "width": resp.width,
        "height": resp.height,
        "elapsed_ms": resp.elapsed_ms,
        "min_depth_m": stats.0,
        "max_depth_m": stats.1,
        "median_depth_m": stats.2,
        "preview_png_b64": resp.preview_png_b64,
    });
    // Store the final bokeh frame as an asset so ComfyUI can download it losslessly by SHA.
    let png_bytes = decode_b64_image(&resp.preview_png_b64)?;
    let meta = state
        .assets
        .put(&png_bytes, "image/png")
        .map_err(|e| ApiError::Internal(format!("asset store put failed: {e}")))?;
    out["image_asset_sha256"] = serde_json::json!(meta.sha256);
    if let Some(plane) = plane_for_mask.as_ref()
        && plane.len() == (resp.width as usize) * (resp.height as usize)
    {
        let mask = focus_mask_u8(plane, &knobs);
        let rgb = mask.iter().flat_map(|&g| [g, g, g]).collect::<Vec<u8>>();
        let mask_png = encode_png_rgb8(&rgb, resp.width, resp.height)
            .map_err(|e| ApiError::Internal(format!("focus mask PNG encode failed: {e}")))?;
        let meta = state
            .assets
            .put(&mask_png, "image/png")
            .map_err(|e| ApiError::Internal(format!("asset store put failed: {e}")))?;
        out["focus_mask_asset_sha256"] = serde_json::json!(meta.sha256);
    }
    Ok(out)
}

async fn depth_bokeh(
    State(state): State<Arc<ServerState>>,
    Json(body): Json<DepthBokehBody>,
) -> ApiResult<Json<serde_json::Value>> {
    let st = Arc::clone(&state);
    let v = tokio::task::spawn_blocking(move || depth_bokeh_core(&st, &body))
        .await
        .map_err(|e| ApiError::Internal(format!("worker join: {e}")))??;
    Ok(Json(v))
}

// Wave FD-W11d: PramaLLC/BEN3 foreground matting.

/// `POST /v1/matting/ben3` body: asset-SHA or inline-base64 image plus BEN3 knobs.
#[derive(Deserialize)]
pub(crate) struct MattingBen3Body {
    #[serde(default, alias = "asset_id")]
    pub image_sha256: Option<String>,
    #[serde(default, alias = "image_b64")]
    pub image_png_b64: Option<String>,
    #[serde(default)]
    pub image_bytes_b64: Option<String>,
    /// Explicit BEN3 checkpoint override; service-resolved checkpoint when absent.
    #[serde(default)]
    pub model_path: Option<String>,
    #[serde(default)]
    pub refine_guided: bool,
    #[serde(default)]
    pub estimate_fg_ml: bool,
    #[serde(default)]
    pub output_rgba_png: bool,
}

/// Run REAL PramaLLC/BEN3 foreground matting, store the alpha (+ optional RGBA) PNGs as assets,
/// and return matte metadata mirroring the depth endpoint conventions.
pub(crate) fn matting_ben3_core(
    state: &ServerState,
    body: &MattingBen3Body,
) -> Result<serde_json::Value, ApiError> {
    let input_bytes = resolve_depth_image_bytes(
        &state.assets,
        body.image_sha256.clone(),
        body.image_png_b64.clone(),
        body.image_bytes_b64.clone(),
    )?;
    let req = Ben3MattingRequest {
        image_bytes: input_bytes,
        model_path: body.model_path.clone(),
        refine_guided: body.refine_guided,
        estimate_fg_ml: body.estimate_fg_ml,
        output_rgba_png: body.output_rgba_png,
    };
    // Fail-closed validation BEFORE any GPU touch (empty image bytes -> honest 400).
    req.validate().map_err(map_depth_error)?;
    // Reject '..' traversal in the explicit checkpoint override (same convention as model paths).
    if let Some(p) = body.model_path.as_deref() {
        reject_parent_dir("model_path", p)?;
    }
    // Shared ServiceError -> HTTP mapping (same conventions as the depth endpoints): client
    // mistakes are 400s; an offline engine / missing BEN3 checkpoint is an honest 503.
    let resp = state.service.matting_ben3(req).map_err(map_depth_error)?;

    use base64::Engine as _;
    let mut out = serde_json::json!({
        "ok": true,
        "kind": "matting_ben3",
        "tag": "ben3",
        "width": resp.width,
        "height": resp.height,
        "best_hypothesis": resp.best_hypothesis,
        "fg_fraction": resp.fg_fraction,
        "wall_ms": resp.wall_ms,
        "alpha_png_b64": base64::engine::general_purpose::STANDARD.encode(&resp.alpha_png_bytes),
    });
    // Alpha matte PNG -> asset (ComfyUI nodes download it by SHA), mirroring depth conventions.
    let meta = state
        .assets
        .put(&resp.alpha_png_bytes, "image/png")
        .map_err(|e| ApiError::Internal(format!("asset store put failed: {e}")))?;
    out["alpha_asset_sha256"] = serde_json::json!(meta.sha256);
    if let Some(rgba) = resp.rgba_png_bytes.as_deref() {
        out["rgba_png_b64"] =
            serde_json::json!(base64::engine::general_purpose::STANDARD.encode(rgba));
        let meta = state
            .assets
            .put(rgba, "image/png")
            .map_err(|e| ApiError::Internal(format!("asset store put failed: {e}")))?;
        out["rgba_asset_sha256"] = serde_json::json!(meta.sha256);
    }
    Ok(out)
}

async fn matting_ben3(
    State(state): State<Arc<ServerState>>,
    Json(body): Json<MattingBen3Body>,
) -> ApiResult<Json<serde_json::Value>> {
    let st = Arc::clone(&state);
    let v = tokio::task::spawn_blocking(move || matting_ben3_core(&st, &body))
        .await
        .map_err(|e| ApiError::Internal(format!("worker join: {e}")))??;
    Ok(Json(v))
}

// ---------------------------------------------------------------------------
// Wave FD-W25l-v2: V8 skin-blotch / optical lens-match / ROI chain-lock endpoints
// ---------------------------------------------------------------------------

/// Default blend opacity for the V8 preset endpoints (full strength).
fn default_full_opacity() -> f32 {
    1.0
}

/// Map a request preset name onto the core [`SkinBlotchV8Preset`]; unknown names fail closed with a
/// clean 400 BEFORE any asset / CUDA touch. `natural` (alias `standard`) and `editorial` (alias
/// `angel-tan`) are the public HTTP spellings of the two gated looks.
fn skin_blotch_preset_of(name: &str) -> Result<SkinBlotchV8Preset, ApiError> {
    match name.trim().to_ascii_lowercase().as_str() {
        "off" => Ok(SkinBlotchV8Preset::Off),
        "natural" | "standard" => Ok(SkinBlotchV8Preset::Standard),
        "editorial" | "angel-tan" => Ok(SkinBlotchV8Preset::AngelTan),
        other => Err(ApiError::BadRequest(format!(
            "unknown skin-blotch preset '{other}' (expected one of: natural [alias standard], \
             editorial [alias angel-tan], off)"
        ))),
    }
}

/// Canonical receipt name for a resolved skin-blotch preset.
fn skin_blotch_preset_name(preset: SkinBlotchV8Preset) -> &'static str {
    match preset {
        SkinBlotchV8Preset::Off => "off",
        SkinBlotchV8Preset::Standard => "natural",
        SkinBlotchV8Preset::AngelTan => "editorial",
    }
}

/// Map a request preset name onto the core [`LensMatchPreset`] (CLI aliases included); unknown names
/// fail closed with a clean 400 BEFORE any asset / CUDA touch.
fn lens_match_preset_of(name: &str) -> Result<LensMatchPreset, ApiError> {
    match name.trim().to_ascii_lowercase().as_str() {
        "off" => Ok(LensMatchPreset::Off),
        "wide-13to27" | "pro" => Ok(LensMatchPreset::Wide13To27Pro),
        "subtle" | "natural" => Ok(LensMatchPreset::SubtleNatural),
        other => Err(ApiError::BadRequest(format!(
            "unknown lens-match preset '{other}' (expected one of: off, \
             wide-13to27 [alias pro], subtle [alias natural])"
        ))),
    }
}

/// Canonical receipt name for a resolved lens-match preset.
fn lens_match_preset_name(preset: LensMatchPreset) -> &'static str {
    match preset {
        LensMatchPreset::Off => "off",
        LensMatchPreset::Wide13To27Pro => "wide-13to27",
        LensMatchPreset::SubtleNatural => "subtle",
    }
}

/// Validate the shared `[0.0, 1.0]` finite opacity gate before any asset / CUDA touch.
fn validate_v8_opacity(opacity: f32) -> Result<(), ApiError> {
    if !opacity.is_finite() || !(0.0..=1.0).contains(&opacity) {
        return Err(ApiError::BadRequest(format!(
            "opacity {opacity} must be finite and within [0.0, 1.0]"
        )));
    }
    Ok(())
}

/// Map a core engine error string onto HTTP semantics: missing symbols / absent CUDA runtime are an
/// honest 503; everything else (allocation, copy, kernel rc) is an internal fault.
fn map_v8_engine_error(e: String) -> ApiError {
    if e.contains("symbols unavailable") || e.contains("no CUDA runtime") {
        ApiError::ServiceUnavailable(e)
    } else {
        ApiError::Internal(e)
    }
}

/// Look up + decode one stored asset into RGB8 bytes (400 on malformed SHA / undecodable image,
/// 404 on unknown asset).
fn fetch_asset_rgb8(state: &ServerState, sha: &str) -> Result<(u32, u32, Vec<u8>), ApiError> {
    if !crate::assets::is_valid_sha256(sha) {
        return Err(ApiError::BadRequest(format!(
            "invalid image_sha256 '{sha}'"
        )));
    }
    let (bytes, _) = state
        .assets
        .get(sha)
        .ok_or_else(|| ApiError::NotFound(format!("asset {sha} not found")))?;
    decode_image_rgb8(&bytes)
        .map_err(|e| ApiError::BadRequest(format!("asset {sha} image decode failed: {e}")))
}

/// Existence-only asset check used by every V8 path (including offline `dry_run`): no decode, no
/// CUDA — just the store lookup that turns an unknown SHA into a clean 404.
fn require_asset_exists(state: &ServerState, sha: &str) -> Result<(), ApiError> {
    if !crate::assets::is_valid_sha256(sha) {
        return Err(ApiError::BadRequest(format!(
            "invalid image_sha256 '{sha}'"
        )));
    }
    if state.assets.get(sha).is_none() {
        return Err(ApiError::NotFound(format!("asset {sha} not found")));
    }
    Ok(())
}

/// Serialize the resolved V8 skin-blotch config for the offline dry-run summary.
fn skin_blotch_config_summary(cfg: &FditSkinBlotchV8Config) -> serde_json::Value {
    serde_json::json!({
        "luma_lift_strength": cfg.luma_lift_strength,
        "chroma_even_strength": cfg.chroma_even_strength,
        "max_dl_lift": cfg.max_dl_lift,
        "sigma_uhf_4k": cfg.sigma_uhf_4k,
        "r_mid_4k": cfg.r_mid_4k,
        "r_broad_4k": cfg.r_broad_4k,
        "eps_mid": cfg.eps_mid,
        "eps_broad": cfg.eps_broad,
        "eps_chroma": cfg.eps_chroma,
        "edge_var_lo": cfg.edge_var_lo,
        "edge_var_hi": cfg.edge_var_hi,
        "max_lin": cfg.max_lin,
        "opacity": cfg.opacity,
        "is_angel_tan": cfg.is_angel_tan,
        "input_is_linear": cfg.input_is_linear,
    })
}

/// Serialize the resolved optical lens-match config for the offline dry-run summary.
fn lens_match_config_summary(cfg: &FditLensMatchConfig) -> serde_json::Value {
    serde_json::json!({
        "deveil_strength": cfg.deveil_strength,
        "deveil_max_frac": cfg.deveil_max_frac,
        "veiling_base_r": cfg.veiling_base_r,
        "veiling_base_g": cfg.veiling_base_g,
        "veiling_base_b": cfg.veiling_base_b,
        "vignette_lift": cfg.vignette_lift,
        "vignette_warm": cfg.vignette_warm,
        "tstop_ev": cfg.tstop_ev,
        "coating_warmth": cfg.coating_warmth,
        "coating_tint": cfg.coating_tint,
        "spectral_sep": cfg.spectral_sep,
        "skin_hue_restore_deg": cfg.skin_hue_restore_deg,
        "cobalt_hue_shift_deg": cfg.cobalt_hue_shift_deg,
        "pearl_knee": cfg.pearl_knee,
        "pearl_ceil": cfg.pearl_ceil,
        "subtractive_chroma": cfg.subtractive_chroma,
        "subtractive_density": cfg.subtractive_density,
        "skin_protect": cfg.skin_protect,
        "mtf_micro_contrast": cfg.mtf_micro_contrast,
        "mtf_fine_px": cfg.mtf_fine_px,
        "mtf_coarse_px": cfg.mtf_coarse_px,
        "mtf_halo_tau": cfg.mtf_halo_tau,
        "opacity": cfg.opacity,
        "input_is_linear": cfg.input_is_linear,
    })
}

/// Round-trip an f32 HWC RGB plane back to uint8 for PNG encoding.
fn f32_rgb_to_u8(rgb: &[f32]) -> Vec<u8> {
    rgb.iter()
        .map(|&v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
        .collect()
}

/// `POST /v1/v8/skin-blotch` body: stored-asset SHA plus the V8 preset knobs.
#[derive(Deserialize)]
pub(crate) struct V8SkinBlotchBody {
    pub image_sha256: String,
    #[serde(default)]
    pub preset: Option<String>,
    #[serde(default = "default_full_opacity")]
    pub opacity: f32,
    #[serde(default)]
    pub linear: bool,
    #[serde(default)]
    pub dry_run: bool,
}

/// `POST /v1/v8/lens-match` body: stored-asset SHA plus the optical lens-match knobs.
#[derive(Deserialize)]
pub(crate) struct V8LensMatchBody {
    pub image_sha256: String,
    #[serde(default)]
    pub preset: Option<String>,
    #[serde(default = "default_full_opacity")]
    pub opacity: f32,
    #[serde(default)]
    pub linear: bool,
    #[serde(default)]
    pub dry_run: bool,
}

/// One protected-shape spec mirroring [`ProtectedShape`] (tagged by `kind`).
#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(crate) enum RoiShapeBody {
    Rect {
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        #[serde(default)]
        feather_px: f32,
        #[serde(default)]
        normalized: bool,
    },
    RotatedEllipse {
        cx: f32,
        cy: f32,
        rx: f32,
        ry: f32,
        angle_rad: f32,
        #[serde(default)]
        feather_px: f32,
        #[serde(default)]
        normalized: bool,
    },
}

impl RoiShapeBody {
    /// Convert to the core [`ProtectedShape`] after validating every coordinate finite plus the
    /// geometric guards via the core's exact C-POD conversion (JSON cannot carry NaN/Inf literals,
    /// but overflowed floats such as `1e39` arrive as infinities and fail here).
    fn to_protected(&self) -> Result<ProtectedShape, ApiError> {
        let shape = match self {
            RoiShapeBody::Rect {
                x0,
                y0,
                x1,
                y1,
                feather_px,
                normalized,
            } => ProtectedShape::Rect {
                x0: *x0,
                y0: *y0,
                x1: *x1,
                y1: *y1,
                feather_px: *feather_px,
                normalized: *normalized,
            },
            RoiShapeBody::RotatedEllipse {
                cx,
                cy,
                rx,
                ry,
                angle_rad,
                feather_px,
                normalized,
            } => ProtectedShape::RotatedEllipse {
                cx: *cx,
                cy: *cy,
                rx: *rx,
                ry: *ry,
                angle_rad: *angle_rad,
                feather_px: *feather_px,
                normalized: *normalized,
            },
        };
        // Upfront finite + geometry validation through the core's exact conversion guard.
        shape.to_ffi().map_err(ApiError::BadRequest)?;
        Ok(shape)
    }

    /// Offline dry-run summary of one shape spec.
    fn summary(&self) -> serde_json::Value {
        match self {
            RoiShapeBody::Rect {
                x0,
                y0,
                x1,
                y1,
                feather_px,
                normalized,
            } => serde_json::json!({
                "kind": "rect",
                "x0": x0, "y0": y0, "x1": x1, "y1": y1,
                "feather_px": feather_px, "normalized": normalized,
            }),
            RoiShapeBody::RotatedEllipse {
                cx,
                cy,
                rx,
                ry,
                angle_rad,
                feather_px,
                normalized,
            } => serde_json::json!({
                "kind": "rotated_ellipse",
                "cx": cx, "cy": cy, "rx": rx, "ry": ry, "angle_rad": angle_rad,
                "feather_px": feather_px, "normalized": normalized,
            }),
        }
    }
}

/// `POST /v1/v8/roi-chain-lock` body: source + edited asset SHAs and the protected-shape list.
#[derive(Deserialize)]
pub(crate) struct V8RoiChainLockBody {
    pub source_sha256: String,
    pub edited_sha256: String,
    pub shapes: Vec<RoiShapeBody>,
    #[serde(default)]
    pub dry_run: bool,
}

/// Run the V8 skin-blotch evening over a stored asset and store the output PNG. Shared by
/// `POST /v1/v8/skin-blotch` and the `ferrite_skin_blotch_v8` MCP tool.
pub(crate) fn v8_skin_blotch_core(
    state: &ServerState,
    body: &V8SkinBlotchBody,
) -> Result<serde_json::Value, ApiError> {
    // ---- Upfront validation (BEFORE any decode / CUDA touch) ----
    let preset = match body.preset.as_deref() {
        Some(name) => skin_blotch_preset_of(name)?,
        None => SkinBlotchV8Preset::Standard, // default look == "natural"
    };
    validate_v8_opacity(body.opacity)?;
    require_asset_exists(state, &body.image_sha256)?;

    // Resolve the full config offline (the CPU mirror seeds defaults when the library is absent).
    let cfg = skin_blotch_v8_config_for_preset(&state.engine, preset, body.opacity, body.linear)
        .map_err(ApiError::BadRequest)?;
    if body.dry_run {
        return Ok(serde_json::json!({
            "ok": true,
            "kind": "v8_skin_blotch",
            "dry_run": true,
            "preset": skin_blotch_preset_name(preset),
            "opacity": body.opacity,
            "linear": body.linear,
            "config_summary": skin_blotch_config_summary(&cfg),
        }));
    }

    let started = std::time::Instant::now();
    let (width, height, rgb8) = fetch_asset_rgb8(state, &body.image_sha256)?;
    let rgb: Vec<f32> = rgb8.iter().map(|&b| b as f32 / 255.0).collect();
    let out = apply_skin_blotch_v8_rgb_f32(
        &state.engine,
        &rgb,
        width as usize,
        height as usize,
        None,
        None,
        &cfg,
    )
    .map_err(map_v8_engine_error)?;
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    let png = encode_png_rgb8(&f32_rgb_to_u8(&out), width, height)
        .map_err(|e| ApiError::Internal(format!("skin blotch PNG encode failed: {e}")))?;
    let meta = state
        .assets
        .put(&png, "image/png")
        .map_err(|e| ApiError::Internal(format!("asset store put failed: {e}")))?;
    Ok(serde_json::json!({
        "ok": true,
        "kind": "v8_skin_blotch",
        "dry_run": false,
        "asset_sha256": meta.sha256,
        "width": width,
        "height": height,
        "preset": skin_blotch_preset_name(preset),
        "elapsed_ms": elapsed_ms,
    }))
}

/// Run the 4-stage optical lens match over a stored asset and store the output PNG. Shared by
/// `POST /v1/v8/lens-match` and the `ferrite_lens_match` MCP tool.
pub(crate) fn v8_lens_match_core(
    state: &ServerState,
    body: &V8LensMatchBody,
) -> Result<serde_json::Value, ApiError> {
    // ---- Upfront validation (BEFORE any decode / CUDA touch) ----
    let preset = match body.preset.as_deref() {
        Some(name) => lens_match_preset_of(name)?,
        None => LensMatchPreset::Wide13To27Pro, // calibrated default look
    };
    validate_v8_opacity(body.opacity)?;
    require_asset_exists(state, &body.image_sha256)?;

    let cfg = lens_match_config_for_preset(&state.engine, preset, body.opacity, body.linear)
        .map_err(ApiError::BadRequest)?;
    if body.dry_run {
        return Ok(serde_json::json!({
            "ok": true,
            "kind": "v8_lens_match",
            "dry_run": true,
            "preset": lens_match_preset_name(preset),
            "opacity": body.opacity,
            "linear": body.linear,
            "config_summary": lens_match_config_summary(&cfg),
        }));
    }

    let started = std::time::Instant::now();
    let (width, height, rgb8) = fetch_asset_rgb8(state, &body.image_sha256)?;
    let rgb: Vec<f32> = rgb8.iter().map(|&b| b as f32 / 255.0).collect();
    let out = apply_lens_match_rgb_f32(&state.engine, &rgb, width as usize, height as usize, &cfg)
        .map_err(map_v8_engine_error)?;
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    let png = encode_png_rgb8(&f32_rgb_to_u8(&out), width, height)
        .map_err(|e| ApiError::Internal(format!("lens match PNG encode failed: {e}")))?;
    let meta = state
        .assets
        .put(&png, "image/png")
        .map_err(|e| ApiError::Internal(format!("asset store put failed: {e}")))?;
    Ok(serde_json::json!({
        "ok": true,
        "kind": "v8_lens_match",
        "dry_run": false,
        "asset_sha256": meta.sha256,
        "width": width,
        "height": height,
        "preset": lens_match_preset_name(preset),
        "elapsed_ms": elapsed_ms,
    }))
}

/// Run the 0-ULP ROI chain-lock restore (source bytes win inside every protected shape) over a
/// stored source/edited asset pair. Shared by `POST /v1/v8/roi-chain-lock` and the
/// `ferrite_roi_chain_lock` MCP tool.
pub(crate) fn v8_roi_chain_lock_core(
    state: &ServerState,
    body: &V8RoiChainLockBody,
) -> Result<serde_json::Value, ApiError> {
    // ---- Upfront validation (BEFORE any decode / CUDA touch) ----
    if body.shapes.len() > FDIT_ROI_MAX_SHAPES {
        return Err(ApiError::BadRequest(format!(
            "{} shapes exceeds FDIT_ROI_MAX_SHAPES={FDIT_ROI_MAX_SHAPES}",
            body.shapes.len()
        )));
    }
    let mut shapes = Vec::with_capacity(body.shapes.len());
    for spec in &body.shapes {
        shapes.push(spec.to_protected()?);
    }
    require_asset_exists(state, &body.source_sha256)?;
    require_asset_exists(state, &body.edited_sha256)?;

    if body.dry_run {
        return Ok(serde_json::json!({
            "ok": true,
            "kind": "roi_chain_lock",
            "dry_run": true,
            "source_sha256": body.source_sha256,
            "edited_sha256": body.edited_sha256,
            "num_shapes": shapes.len(),
            "shapes": body.shapes.iter().map(RoiShapeBody::summary).collect::<Vec<_>>(),
        }));
    }

    let started = std::time::Instant::now();
    let (sw, sh, src) = fetch_asset_rgb8(state, &body.source_sha256)?;
    let (ew, eh, edited) = fetch_asset_rgb8(state, &body.edited_sha256)?;
    if (sw, sh) != (ew, eh) {
        return Err(ApiError::BadRequest(format!(
            "source {sw}x{sh} and edited {ew}x{eh} dimensions must match"
        )));
    }
    // No chain mask on this endpoint: the threshold only matters when a mask plane is supplied.
    let out = restore_roi_chain_lock_u8(
        &state.engine,
        &edited,
        &src,
        ew as usize,
        eh as usize,
        None,
        0.15,
        &shapes,
    )
    .map_err(map_v8_engine_error)?;
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    let png = encode_png_rgb8(&out, ew, eh)
        .map_err(|e| ApiError::Internal(format!("roi chain lock PNG encode failed: {e}")))?;
    let meta = state
        .assets
        .put(&png, "image/png")
        .map_err(|e| ApiError::Internal(format!("asset store put failed: {e}")))?;
    Ok(serde_json::json!({
        "ok": true,
        "kind": "roi_chain_lock",
        "dry_run": false,
        "asset_sha256": meta.sha256,
        "width": ew,
        "height": eh,
        "num_shapes": shapes.len(),
        "elapsed_ms": elapsed_ms,
    }))
}

async fn v8_skin_blotch(
    State(state): State<Arc<ServerState>>,
    Json(body): Json<V8SkinBlotchBody>,
) -> ApiResult<Json<serde_json::Value>> {
    let st = Arc::clone(&state);
    let v = tokio::task::spawn_blocking(move || v8_skin_blotch_core(&st, &body))
        .await
        .map_err(|e| ApiError::Internal(format!("worker join: {e}")))??;
    Ok(Json(v))
}

async fn v8_lens_match(
    State(state): State<Arc<ServerState>>,
    Json(body): Json<V8LensMatchBody>,
) -> ApiResult<Json<serde_json::Value>> {
    let st = Arc::clone(&state);
    let v = tokio::task::spawn_blocking(move || v8_lens_match_core(&st, &body))
        .await
        .map_err(|e| ApiError::Internal(format!("worker join: {e}")))??;
    Ok(Json(v))
}

async fn v8_roi_chain_lock(
    State(state): State<Arc<ServerState>>,
    Json(body): Json<V8RoiChainLockBody>,
) -> ApiResult<Json<serde_json::Value>> {
    let st = Arc::clone(&state);
    let v = tokio::task::spawn_blocking(move || v8_roi_chain_lock_core(&st, &body))
        .await
        .map_err(|e| ApiError::Internal(format!("worker join: {e}")))??;
    Ok(Json(v))
}

// ---------------------------------------------------------------------------
// Assets
// ---------------------------------------------------------------------------

async fn post_asset(
    State(state): State<Arc<ServerState>>,
    req: Request<axum::body::Body>,
) -> ApiResult<Json<AssetMeta>> {
    let (parts, body) = req.into_parts();
    let content_type = parts
        .headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let mut field_mime: Option<String> = None;
    let bytes = if content_type.starts_with("multipart/form-data") {
        let mut mp =
            <Multipart as FromRequest<()>>::from_request(Request::from_parts(parts, body), &())
                .await
                .map_err(|e| ApiError::BadRequest(e.body_text()))?;
        let mut found: Option<Vec<u8>> = None;
        while let Some(field) = mp
            .next_field()
            .await
            .map_err(|e| ApiError::BadRequest(e.to_string()))?
        {
            if field.name() == Some("file") {
                field_mime = field.content_type().map(str::to_string);
                found = Some(
                    field
                        .bytes()
                        .await
                        .map_err(|e| ApiError::BadRequest(e.to_string()))?
                        .to_vec(),
                );
            }
        }
        found.ok_or_else(|| ApiError::BadRequest("missing multipart field 'file'".into()))?
    } else {
        axum::body::to_bytes(body, state.config.max_upload_bytes)
            .await
            .map_err(|_| ApiError::PayloadTooLarge)?
            .to_vec()
    };
    if bytes.len() > state.config.max_upload_bytes {
        return Err(ApiError::PayloadTooLarge);
    }
    // Preserve the uploaded MIME (multipart field type wins; else the raw body's Content-Type,
    // parameter-stripped) so `GET /v1/assets/{sha}` serves the correct media type.
    let mime = if content_type.starts_with("multipart/form-data") {
        field_mime.unwrap_or_else(|| "application/octet-stream".to_string())
    } else if content_type.is_empty() {
        "application/octet-stream".to_string()
    } else {
        content_type
            .split(';')
            .next()
            .unwrap_or("")
            .trim()
            .to_string()
    };
    let st = Arc::clone(&state);
    let meta = tokio::task::spawn_blocking(move || st.assets.put(&bytes, &mime))
        .await
        .map_err(|e| ApiError::Internal(format!("worker join: {e}")))?
        .map_err(|e| ApiError::Internal(e.to_string()))?;
    Ok(Json(meta))
}

async fn get_asset(
    State(state): State<Arc<ServerState>>,
    AxumPath(sha): AxumPath<String>,
) -> ApiResult<Response> {
    if !assets::is_valid_sha256(&sha) {
        return Err(ApiError::BadRequest(format!("invalid sha256: {sha}")));
    }
    let st = Arc::clone(&state);
    let sha2 = sha.clone();
    let (bytes, content_type) = tokio::task::spawn_blocking(move || st.assets.get(&sha2))
        .await
        .map_err(|e| ApiError::Internal(format!("worker join: {e}")))?
        .ok_or(ApiError::NotFound(sha))?;
    Ok((
        [(header::CACHE_CONTROL, "public, max-age=31536000, immutable")],
        [(header::CONTENT_TYPE, content_type)],
        bytes,
    )
        .into_response())
}

async fn delete_asset(
    State(state): State<Arc<ServerState>>,
    AxumPath(sha): AxumPath<String>,
) -> ApiResult<Json<serde_json::Value>> {
    if !assets::is_valid_sha256(&sha) {
        return Err(ApiError::BadRequest(format!("invalid sha256: {sha}")));
    }
    let st = Arc::clone(&state);
    let sha2 = sha.clone();
    let deleted = tokio::task::spawn_blocking(move || st.assets.delete(&sha2))
        .await
        .map_err(|e| ApiError::Internal(format!("worker join: {e}")))?;
    if !deleted {
        return Err(ApiError::NotFound(sha));
    }
    Ok(Json(serde_json::json!({ "deleted": true })))
}

// ---------------------------------------------------------------------------
// Jobs + SSE + WS
// ---------------------------------------------------------------------------

async fn post_job(
    State(state): State<Arc<ServerState>>,
    Json(request): Json<JobRequest>,
) -> ApiResult<(StatusCode, Json<JobRecord>)> {
    let record = state.jobs.submit(request).map_err(ApiError::from)?;
    Ok((StatusCode::ACCEPTED, Json(record)))
}

async fn list_jobs(State(state): State<Arc<ServerState>>) -> Json<Vec<JobRecord>> {
    Json(state.jobs.list())
}

async fn get_job(
    State(state): State<Arc<ServerState>>,
    AxumPath(id): AxumPath<String>,
) -> ApiResult<Json<JobRecord>> {
    state.jobs.get(&id).map(Json).ok_or(ApiError::NotFound(id))
}

async fn cancel_job(
    State(state): State<Arc<ServerState>>,
    AxumPath(id): AxumPath<String>,
) -> ApiResult<Json<serde_json::Value>> {
    let cancelled = state.jobs.cancel(&id);
    let record = state.jobs.get(&id);
    if !cancelled && record.is_none() {
        return Err(ApiError::NotFound(id));
    }
    Ok(Json(
        serde_json::json!({ "cancelled": cancelled, "job": record }),
    ))
}

async fn job_events(
    State(state): State<Arc<ServerState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    // Subscribe BEFORE reading current status to eliminate the race window where the job
    // completes between the status check and the subscribe.
    let mut rx = state.jobs.subscribe();
    let record = state.jobs.get(&id);
    if record.is_none() {
        return ApiError::NotFound(id).into_response();
    }
    let (tx, out_rx) = mpsc::unbounded_channel::<axum::response::sse::Event>();
    tokio::spawn(async move {
        if let Some(r) = record
            && r.status.is_terminal()
        {
            let _ = tx.send(
                axum::response::sse::Event::default()
                    .json_data(serde_json::json!({
                        "job_id": id, "event_type": r.status.as_str(), "status": r.status,
                        "shot_id": r.shot_id, "asset_sha256": r.asset_sha256, "error": r.error,
                        "elapsed_ms": r.elapsed_ms, "progress": r.progress,
                    }))
                    .unwrap_or_default(),
            );
            return;
        }
        loop {
            match rx.recv().await {
                Ok(ev) if ev.job_id == id => {
                    let terminal = ev.status.is_terminal();
                    if tx
                        .send(
                            axum::response::sse::Event::default()
                                .json_data(&ev)
                                .unwrap_or_default(),
                        )
                        .is_err()
                    {
                        break;
                    }
                    if terminal {
                        break;
                    }
                }
                Ok(_) => {}
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                Err(_) => break,
            }
        }
    });
    let stream = UnboundedReceiverStream::new(out_rx).map(Ok::<_, std::convert::Infallible>);
    axum::response::sse::Sse::new(stream)
        .keep_alive(axum::response::sse::KeepAlive::default())
        .into_response()
}

async fn ws_upgrade(State(state): State<Arc<ServerState>>, ws: WebSocketUpgrade) -> Response {
    ws.on_upgrade(move |socket| ws_session(socket, state))
}

async fn ws_session(socket: WebSocket, state: Arc<ServerState>) {
    let (mut sink, mut stream) = socket.split();
    let mut rx = state.jobs.subscribe();
    loop {
        tokio::select! {
            incoming = stream.next() => {
                match incoming {
                    Some(Ok(Message::Text(text))) => {
                        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) {
                            match v.get("type").and_then(|t| t.as_str()) {
                                Some("ping") => {
                                    let _ = sink.send(Message::Text("{\"type\":\"pong\"}".into())).await;
                                }
                                Some("cancel") => {
                                    let job_id = v.get("job_id").and_then(|j| j.as_str()).unwrap_or("");
                                    let ok = state.jobs.cancel(job_id);
                                    let _ = sink.send(Message::Text(
                                        serde_json::json!({ "type": "cancel_ack", "job_id": job_id, "ok": ok }).to_string().into()
                                    )).await;
                                }
                                _ => {}
                            }
                        }
                    }
                    Some(Ok(Message::Close(_))) | None | Some(Err(_)) => break,
                    _ => {}
                }
            }
            event = rx.recv() => {
                match event {
                    Ok(ev) => {
                        if let Ok(text) = serde_json::to_string(&ev)
                            && sink.send(Message::Text(text.into())).await.is_err()
                        {
                            break;
                        }
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(_) => break,
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Darkroom + shots
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct DarkroomRenderBody {
    shot_id: String,
    request: DarkroomPreviewRequest,
    #[serde(default)]
    format: Option<String>,
}

fn preview_format(name: Option<&str>) -> PreviewFormat {
    match name.unwrap_or("png") {
        "jpeg" => PreviewFormat::Jpeg,
        "webp" => PreviewFormat::Webp,
        _ => PreviewFormat::Png,
    }
}

fn format_mime(format: PreviewFormat) -> &'static str {
    match format {
        PreviewFormat::Png => "image/png",
        PreviewFormat::Jpeg => "image/jpeg",
        PreviewFormat::Webp => "image/webp",
    }
}

async fn darkroom_render(
    State(state): State<Arc<ServerState>>,
    Json(body): Json<DarkroomRenderBody>,
) -> ApiResult<Response> {
    let format = preview_format(body.format.as_deref());
    let st = Arc::clone(&state);
    let shot_id = body.shot_id.clone();
    let request = body.request.clone();
    let (bytes, elapsed_ms) = tokio::task::spawn_blocking(move || {
        st.service.render_darkroom_bytes(&shot_id, &request, format)
    })
    .await
    .map_err(|e| ApiError::Internal(format!("worker join: {e}")))??;
    Ok((
        [(header::CONTENT_TYPE, format_mime(format))],
        [("X-Darkroom-Ms", format!("{elapsed_ms:.3}"))],
        bytes,
    )
        .into_response())
}

async fn list_shots(State(state): State<Arc<ServerState>>) -> ApiResult<Json<serde_json::Value>> {
    let st = Arc::clone(&state);
    let v = tokio::task::spawn_blocking(move || {
        serde_json::json!({
            "ids": st.service.list_shot_ids(),
            "stats": st.service.shot_store_stats(),
        })
    })
    .await
    .map_err(|e| ApiError::Internal(format!("worker join: {e}")))?;
    Ok(Json(v))
}

#[derive(Deserialize)]
struct ShotImageQuery {
    #[serde(default)]
    format: Option<String>,
}

async fn shot_image(
    State(state): State<Arc<ServerState>>,
    AxumPath(id): AxumPath<String>,
    Query(q): Query<ShotImageQuery>,
) -> ApiResult<Response> {
    let st = Arc::clone(&state);
    let fmt = q.format.clone();
    let (mime, bytes) = tokio::task::spawn_blocking(move || -> ApiResult<(String, Vec<u8>)> {
        let shot = st
            .service
            .get_shot(&id)
            .ok_or_else(|| ApiError::NotFound(id.clone()))?;
        let mime = match fmt.as_deref() {
            Some("jpeg") => "image/jpeg",
            Some("webp") => "image/webp",
            _ => "image/png",
        };
        let bytes = match fmt.as_deref() {
            Some("jpeg") => encode_jpeg_rgb8(&shot.preview_rgb8, shot.width, shot.height, 95),
            Some("webp") => encode_webp_rgb8(&shot.preview_rgb8, shot.width, shot.height),
            _ => encode_png_rgb8(&shot.preview_rgb8, shot.width, shot.height),
        }
        .map_err(|e| ApiError::Internal(e.to_string()))?;
        Ok((mime.to_string(), bytes))
    })
    .await
    .map_err(|e| ApiError::Internal(format!("worker join: {e}")))??;
    Ok(([(header::CONTENT_TYPE, mime)], bytes).into_response())
}

// ---------------------------------------------------------------------------
// Wave FD-S2: photo import / Pro Color Grade / auto balance / histogram / scan / aux / batch export
// ---------------------------------------------------------------------------

/// Map a Pro Color Grade [`ServiceError`] onto HTTP semantics: client mistakes are 400s, a missing
/// shot / asset is 404, an offline engine is an honest 503.
fn map_grade_error(e: ServiceError) -> ApiError {
    match e {
        ServiceError::InvalidRequest(m) => ApiError::BadRequest(m),
        ServiceError::Recipe(e) => ApiError::BadRequest(e.to_string()),
        ServiceError::MissingAsset(m) => ApiError::NotFound(m),
        ServiceError::Engine(m) => ApiError::ServiceUnavailable(m),
        other => ApiError::Internal(other.to_string()),
    }
}

/// Lowercase wire form of an [`EngineMode`](ferrite_studio_core::ffi::EngineMode) for the
/// `X-Engine-Mode` response header.
fn engine_mode_header(mode: ferrite_studio_core::ffi::EngineMode) -> &'static str {
    match mode {
        ferrite_studio_core::ffi::EngineMode::Cuda => "cuda",
        ferrite_studio_core::ffi::EngineMode::Offline => "offline",
    }
}

/// `POST /v1/shots/import`: multipart `file` upload OR JSON `{ "path": ... }` (traversal-guarded).
async fn shots_import(
    State(state): State<Arc<ServerState>>,
    req: Request<axum::body::Body>,
) -> ApiResult<Json<ferrite_studio_core::raw_import::ImportPhotoResponse>> {
    let st = Arc::clone(&state);
    let (parts, body) = req.into_parts();
    let content_type = parts
        .headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    if content_type.starts_with("multipart/form-data") {
        let mut mp =
            <Multipart as FromRequest<()>>::from_request(Request::from_parts(parts, body), &())
                .await
                .map_err(|e| ApiError::BadRequest(e.body_text()))?;
        let mut found: Option<(String, Vec<u8>)> = None;
        while let Some(field) = mp
            .next_field()
            .await
            .map_err(|e| ApiError::BadRequest(e.to_string()))?
        {
            if field.name() == Some("file") {
                let filename = field.file_name().unwrap_or("upload.bin").to_string();
                let bytes = field
                    .bytes()
                    .await
                    .map_err(|e| ApiError::BadRequest(e.to_string()))?
                    .to_vec();
                found = Some((filename, bytes));
            }
        }
        let (filename, bytes) =
            found.ok_or_else(|| ApiError::BadRequest("missing multipart field 'file'".into()))?;
        let resp =
            tokio::task::spawn_blocking(move || st.service.import_photo_bytes(&bytes, &filename))
                .await
                .map_err(|e| ApiError::Internal(format!("worker join: {e}")))?
                .map_err(map_grade_error)?;
        Ok(Json(resp))
    } else {
        let raw = axum::body::to_bytes(body, st.config.max_upload_bytes)
            .await
            .map_err(|_| ApiError::PayloadTooLarge)?;
        let value: serde_json::Value = serde_json::from_slice(&raw)
            .map_err(|e| ApiError::BadRequest(format!("invalid JSON body: {e}")))?;
        let path = value.get("path").and_then(|v| v.as_str()).ok_or_else(|| {
            ApiError::BadRequest("JSON import requires a 'path' string".to_string())
        })?;
        reject_parent_dir("path", path)?;
        let file_path = PathBuf::from(path);
        let resp = tokio::task::spawn_blocking(move || st.service.import_photo_path(&file_path))
            .await
            .map_err(|e| ApiError::Internal(format!("worker join: {e}")))?
            .map_err(map_grade_error)?;
        Ok(Json(resp))
    }
}

/// `POST /v1/darkroom/grade` / `POST /v1/darkroom/grade-json` body.
#[derive(Deserialize)]
struct DarkroomGradeBody {
    shot_id: String,
    grade: ProColorGrade,
    #[serde(default)]
    darkroom: Option<DarkroomPreviewRequest>,
    #[serde(default)]
    format: Option<PreviewFormat>,
}

/// Run the full Pro Color Grade render pass for a grade body on a blocking worker. The body is
/// parsed from raw JSON so ANY malformed payload (including non-finite grade values) fails closed
/// with a 400 instead of an extractor rejection.
async fn run_grade_render(
    state: &Arc<ServerState>,
    raw: serde_json::Value,
) -> Result<ferrite_studio_core::color_grade::ProGradeRenderResponse, ApiError> {
    let body: DarkroomGradeBody = serde_json::from_value(raw)
        .map_err(|e| ApiError::BadRequest(format!("invalid grade body: {e}")))?;
    let format = body.format.unwrap_or(PreviewFormat::Png);
    let st = Arc::clone(state);
    let shot_id = body.shot_id.clone();
    let grade = body.grade;
    let darkroom = body.darkroom;
    tokio::task::spawn_blocking(move || {
        st.service
            .render_pro_grade_bytes(&shot_id, &grade, darkroom.as_ref(), format)
    })
    .await
    .map_err(|e| ApiError::Internal(format!("worker join: {e}")))?
    .map_err(map_grade_error)
}

/// `POST /v1/darkroom/grade`: full Pro Color Grade render to binary image + telemetry headers.
async fn darkroom_grade(
    State(state): State<Arc<ServerState>>,
    Json(body): Json<serde_json::Value>,
) -> ApiResult<Response> {
    let resp = run_grade_render(&state, body).await?;
    let stages_run = resp.stages_run.join(",");
    Ok((
        [(header::CONTENT_TYPE, resp.content_type)],
        [
            ("X-Darkroom-Ms", format!("{:.3}", resp.elapsed_ms)),
            (
                "X-Engine-Mode",
                engine_mode_header(resp.engine_mode).to_string(),
            ),
            ("X-Stages-Run", stages_run),
        ],
        resp.bytes,
    )
        .into_response())
}

/// `POST /v1/darkroom/grade-json`: same Pro Color Grade render as JSON with base64 image payload.
async fn darkroom_grade_json(
    State(state): State<Arc<ServerState>>,
    Json(body): Json<serde_json::Value>,
) -> ApiResult<Json<serde_json::Value>> {
    let resp = run_grade_render(&state, body).await?;
    use base64::Engine as _;
    let image_b64 = base64::engine::general_purpose::STANDARD.encode(&resp.bytes);
    Ok(Json(serde_json::json!({
        "content_type": resp.content_type,
        "width": resp.width,
        "height": resp.height,
        "elapsed_ms": resp.elapsed_ms,
        "engine_mode": resp.engine_mode,
        "histogram": resp.histogram,
        "stages_run": resp.stages_run,
        "image_b64": image_b64,
    })))
}

/// `POST /v1/darkroom/auto-balance`: 1-click GPU Auto Balance solve (honest 503 when offline).
#[derive(Deserialize)]
struct AutoBalanceBody {
    shot_id: String,
}

async fn darkroom_auto_balance(
    State(state): State<Arc<ServerState>>,
    Json(body): Json<AutoBalanceBody>,
) -> ApiResult<Json<ferrite_studio_core::color_grade::AutoBalanceResult>> {
    let st = Arc::clone(&state);
    let shot_id = body.shot_id.clone();
    let resp = tokio::task::spawn_blocking(move || st.service.auto_balance_shot(&shot_id))
        .await
        .map_err(|e| ApiError::Internal(format!("worker join: {e}")))?
        .map_err(map_depth_error)?;
    Ok(Json(resp))
}

/// `GET /v1/shots/{id}/histogram`: live 256-bin RGB histogram of a stored shot (404 when missing).
async fn shot_histogram(
    State(state): State<Arc<ServerState>>,
    AxumPath(id): AxumPath<String>,
) -> ApiResult<Json<ferrite_studio_core::color_grade::RgbHistogram256>> {
    let st = Arc::clone(&state);
    let hist = tokio::task::spawn_blocking(move || {
        let shot = st
            .service
            .get_shot(&id)
            .ok_or_else(|| ApiError::NotFound(id.clone()))?;
        Ok::<_, ApiError>(compute_rgb_histogram(&shot.preview_rgb8))
    })
    .await
    .map_err(|e| ApiError::Internal(format!("worker join: {e}")))??;
    Ok(Json(hist))
}

/// `POST /v1/models/scan`: bounded model-directory auto-scan with traversal guard.
#[derive(Deserialize)]
struct ModelsScanBody {
    dir: String,
}

async fn models_scan(
    State(state): State<Arc<ServerState>>,
    Json(body): Json<ModelsScanBody>,
) -> ApiResult<Json<ferrite_studio_core::ScanModelsResponse>> {
    reject_parent_dir("dir", &body.dir)?;
    let dir = PathBuf::from(&body.dir);
    let st = Arc::clone(&state);
    let resp = tokio::task::spawn_blocking(move || st.service.scan_models_dir(&dir))
        .await
        .map_err(|e| ApiError::Internal(format!("worker join: {e}")))?
        .map_err(map_grade_error)?;
    Ok(Json(resp))
}

/// `GET /v1/models/aux`: snapshot of the registered auxiliary asset paths.
async fn models_aux_get(
    State(state): State<Arc<ServerState>>,
) -> ApiResult<Json<ferrite_studio_core::pipeline::AuxPaths>> {
    let st = Arc::clone(&state);
    let paths = tokio::task::spawn_blocking(move || st.service.aux_paths())
        .await
        .map_err(|e| ApiError::Internal(format!("worker join: {e}")))?;
    Ok(Json(paths))
}

/// `POST /v1/models/aux`: patch the auxiliary asset paths; returns the merged [`AuxPaths`].
async fn models_aux_post(
    State(state): State<Arc<ServerState>>,
    Json(patch): Json<AuxPathsPatch>,
) -> ApiResult<Json<ferrite_studio_core::pipeline::AuxPaths>> {
    let st = Arc::clone(&state);
    let paths = tokio::task::spawn_blocking(move || st.service.register_aux_paths(patch))
        .await
        .map_err(|e| ApiError::Internal(format!("worker join: {e}")))?;
    Ok(Json(paths))
}

/// Maximum number of items accepted by one `POST /v1/batch/export` call.
pub const BATCH_EXPORT_MAX_ITEMS: usize = 256;

/// One batch-export job: grade + encode a stored shot into `out_path`.
#[derive(Deserialize)]
struct BatchExportItem {
    shot_id: String,
    out_path: String,
    format: ExportFormat,
    #[serde(default)]
    grade: ProColorGrade,
    #[serde(default)]
    darkroom: Option<DarkroomPreviewRequest>,
}

#[derive(Deserialize)]
struct BatchExportBody {
    items: Vec<BatchExportItem>,
}

/// `POST /v1/batch/export`: export up to 256 graded shots cleanly; per-item failures are reported,
/// never fatal for the batch.
async fn batch_export(
    State(state): State<Arc<ServerState>>,
    Json(body): Json<BatchExportBody>,
) -> ApiResult<Json<serde_json::Value>> {
    if body.items.is_empty() {
        return Err(ApiError::BadRequest("items must not be empty".into()));
    }
    if body.items.len() > BATCH_EXPORT_MAX_ITEMS {
        return Err(ApiError::BadRequest(format!(
            "items capped at {BATCH_EXPORT_MAX_ITEMS}, got {}",
            body.items.len()
        )));
    }
    for item in &body.items {
        reject_write_traversal(&item.out_path)?;
    }
    let st = Arc::clone(&state);
    let items = body.items;
    let value = tokio::task::spawn_blocking(move || -> ApiResult<serde_json::Value> {
        let mut results = Vec::with_capacity(items.len());
        let mut succeeded = 0usize;
        for item in &items {
            match st.service.render_pro_grade_to_file(
                &item.shot_id,
                &item.grade,
                item.darkroom.as_ref(),
                item.format,
                Path::new(&item.out_path),
            ) {
                Ok(r) => {
                    succeeded += 1;
                    results.push(serde_json::json!({
                        "shot_id": item.shot_id,
                        "out_path": item.out_path,
                        "format": serde_json::to_value(item.format).ok(),
                        "ok": true,
                        "width": r.width,
                        "height": r.height,
                        "elapsed_ms": r.elapsed_ms,
                    }));
                }
                Err(e) => results.push(serde_json::json!({
                    "shot_id": item.shot_id,
                    "out_path": item.out_path,
                    "ok": false,
                    "error": e.to_string(),
                })),
            }
        }
        Ok(serde_json::json!({
            "total": items.len(),
            "succeeded": succeeded,
            "failed": items.len() - succeeded,
            "results": results,
        }))
    })
    .await
    .map_err(|e| ApiError::Internal(format!("worker join: {e}")))??;
    Ok(Json(value))
}

// ---------------------------------------------------------------------------
// LoRA + export + classify + generate (sync aliases)
// ---------------------------------------------------------------------------

async fn lora_dry_run(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<LoraDryRunRequest>,
) -> ApiResult<Json<ferrite_studio_core::LoraDryRunResponse>> {
    let st = Arc::clone(&state);
    let resp = tokio::task::spawn_blocking(move || st.service.lora_dry_run(&req))
        .await
        .map_err(|e| ApiError::Internal(format!("worker join: {e}")))?;
    Ok(Json(resp))
}

async fn lora_fold(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<LoraFoldRequest>,
) -> ApiResult<Json<ferrite_studio_core::LoraFoldResponse>> {
    let st = Arc::clone(&state);
    let resp = tokio::task::spawn_blocking(move || st.service.lora_fold(&req))
        .await
        .map_err(|e| ApiError::Internal(format!("worker join: {e}")))?;
    Ok(Json(resp))
}

#[derive(Deserialize)]
struct ExportBody {
    #[serde(flatten)]
    req: ExportImageRequest,
    #[serde(default)]
    download: bool,
}

fn export_mime(format: &ferrite_studio_core::ExportFormat) -> &'static str {
    match format {
        ferrite_studio_core::ExportFormat::Png8 => "image/png",
        ferrite_studio_core::ExportFormat::Jpg95 => "image/jpeg",
        ferrite_studio_core::ExportFormat::Jpg100 => "image/jpeg",
        ferrite_studio_core::ExportFormat::Exr16 => "application/octet-stream",
        ferrite_studio_core::ExportFormat::RecipeJson => "application/json",
    }
}

/// RAII guard: removes its unique temp file on drop (export download snapshot).
struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Reject `..` traversal components in a client-supplied write path.
fn reject_write_traversal(out_path: &str) -> ApiResult<()> {
    if Path::new(out_path)
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return Err(ApiError::BadRequest(
            "out_path must not contain '..'".into(),
        ));
    }
    Ok(())
}

async fn export_image(
    State(state): State<Arc<ServerState>>,
    Json(body): Json<ExportBody>,
) -> ApiResult<Response> {
    reject_write_traversal(&body.req.out_path)?;
    let filename = Path::new(&body.req.out_path)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("ferrite-export")
        .replace(['"', '\\'], "");
    let mut req = body.req;
    if body.download {
        // Write into a unique temp path up-front so a hostile `out_path` can never be read back.
        let tmp = std::env::temp_dir().join(format!("ferrite-export-{}.bin", uuid::Uuid::new_v4()));
        let _guard = TempFileGuard(tmp.clone());
        req.out_path = tmp.to_string_lossy().into_owned();
        let st = Arc::clone(&state);
        let resp = tokio::task::spawn_blocking(move || st.service.export_image(&req))
            .await
            .map_err(|e| ApiError::Internal(format!("worker join: {e}")))??;
        if !resp.ok {
            return Err(ApiError::BadRequest(resp.message.clone()));
        }
        let bytes = tokio::task::spawn_blocking(move || std::fs::read(&tmp))
            .await
            .map_err(|e| ApiError::Internal(format!("worker join: {e}")))?
            .map_err(|e| ApiError::Internal(format!("read exported file: {e}")))?;
        return Ok((
            [(header::CONTENT_TYPE, export_mime(&resp.format))],
            [(
                header::CONTENT_DISPOSITION,
                format!("attachment; filename=\"{filename}\""),
            )],
            bytes,
        )
            .into_response());
    }
    let st = Arc::clone(&state);
    let resp = tokio::task::spawn_blocking(move || st.service.export_image(&req))
        .await
        .map_err(|e| ApiError::Internal(format!("worker join: {e}")))??;
    Ok(Json(resp).into_response())
}

async fn export_image_api(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<ExportImageRequest>,
) -> ApiResult<Json<ferrite_studio_core::ExportImageResponse>> {
    reject_write_traversal(&req.out_path)?;
    let st = Arc::clone(&state);
    let resp = tokio::task::spawn_blocking(move || st.service.export_image(&req))
        .await
        .map_err(|e| ApiError::Internal(format!("worker join: {e}")))??;
    Ok(Json(resp))
}

async fn classify_files(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<ClassifyRequest>,
) -> ApiResult<Json<Vec<ferrite_studio_core::recipe::ClassifiedFile>>> {
    let st = Arc::clone(&state);
    let out = tokio::task::spawn_blocking(move || st.service.classify_files(&req.paths))
        .await
        .map_err(|e| ApiError::Internal(format!("worker join: {e}")))?;
    Ok(Json(out))
}

async fn generate_sync(
    State(state): State<Arc<ServerState>>,
    Json(recipe): Json<FerriteRecipe>,
) -> ApiResult<Json<ferrite_studio_core::GenerateResponse>> {
    let st = Arc::clone(&state);
    let resp = tokio::task::spawn_blocking(move || st.service.generate(recipe))
        .await
        .map_err(|e| ApiError::Internal(format!("worker join: {e}")))??;
    Ok(Json(resp))
}

// ---------------------------------------------------------------------------
// Wave FD-W6c-v2: OpenAI-style image endpoints (all W6b1/W6b2/W6b3b knobs)
// ---------------------------------------------------------------------------

/// `POST /v1/images/generations` payload. Every Wave FD-W6b1/W6b2/W6b3b knob is optional and
/// falls back to the `FerriteRecipe` default when absent (100% backward compatible).
#[derive(Debug, Clone, Deserialize)]
pub struct ImageGenRequest {
    pub prompt: String,
    #[serde(default)]
    pub negative_prompt: String,
    #[serde(default = "default_gen_model")]
    pub model: String,
    #[serde(default = "default_gen_dims")]
    pub width: u32,
    #[serde(default = "default_gen_dims")]
    pub height: u32,
    #[serde(default = "default_gen_steps")]
    pub steps: u32,
    #[serde(default)]
    pub seed: Option<u64>,
    // ---- Guidance (CFG-Zero* / APG / FreSca) --------------------------------
    #[serde(default)]
    pub guidance_mode: Option<GuidanceMode>,
    #[serde(default)]
    pub cfg_zero_init_steps: Option<u32>,
    #[serde(default)]
    pub apg_momentum: Option<f32>,
    #[serde(default)]
    pub apg_norm_threshold: Option<f32>,
    #[serde(default)]
    pub fresca_scale_low: Option<f32>,
    #[serde(default)]
    pub fresca_scale_high: Option<f32>,
    // ---- Samplers & schedules -------------------------------------------------
    #[serde(default)]
    pub sampler: Option<SamplerKind>,
    #[serde(default)]
    pub scheduler: Option<SchedulerKind>,
    // ---- Step cache (FBC / TaylorSeer / MagCache) -----------------------------
    #[serde(default)]
    pub step_cache_mode: Option<StepCacheMode>,
    #[serde(default)]
    pub step_cache_threshold: Option<f32>,
    #[serde(default)]
    pub step_cache_interval: Option<i32>,
    #[serde(default)]
    pub step_cache_warmup: Option<i32>,
    // ---- Detail Daemon schedule ------------------------------------------------
    #[serde(default)]
    pub detail_daemon_amount: Option<f32>,
    #[serde(default)]
    pub detail_daemon_start: Option<u32>,
    #[serde(default)]
    pub detail_daemon_end: Option<u32>,
    #[serde(default)]
    pub detail_daemon_bias: Option<f32>,
    #[serde(default)]
    pub detail_daemon_exponent: Option<f32>,
    // ---- `.fditkv` reference KV banks + multi-ref ------------------------------
    #[serde(default)]
    pub kv_cache_load_path: Option<String>,
    #[serde(default)]
    pub kv_cache_save_path: Option<String>,
    #[serde(default)]
    pub ref_images: Vec<String>,
    // ---- AlphaAnything RGBA + Optical Darkroom V4.2 ----------------------------
    #[serde(default)]
    pub alpha_mode: Option<bool>,
    #[serde(default)]
    pub optical_v4: Option<bool>,
    #[serde(default)]
    pub vae_despike: Option<bool>,
    #[serde(default)]
    pub tpdf_quantize: Option<bool>,
    /// Linear (no sRGB transfer, no clamp) output for EXR-class HDR export.
    #[serde(default)]
    pub linear_hdr: bool,
    /// Z-Image 16-ch VAE override (Wave FD-W7c): registered into `AuxPaths` when set.
    #[serde(default)]
    pub zimage_vae_path: Option<String>,
}

fn default_gen_model() -> String {
    "klein-4b".to_string()
}

fn default_gen_dims() -> u32 {
    1024
}

fn default_gen_steps() -> u32 {
    4
}

/// Reject `..` (ParentDir) components in user-supplied paths (traversal defense).
fn reject_parent_dir(field: &str, path: &str) -> Result<(), ApiError> {
    if Path::new(path)
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return Err(ApiError::BadRequest(format!(
            "{field} must not contain '..': {path}"
        )));
    }
    Ok(())
}

impl ImageGenRequest {
    /// Fail-closed path validation: no `..` traversal in KV-cache / ref-image paths and at most
    /// 16 multi-reference images.
    pub fn validate_paths(&self) -> Result<(), ApiError> {
        if self.ref_images.len() > 16 {
            return Err(ApiError::BadRequest(format!(
                "ref_images capped at 16, got {}",
                self.ref_images.len()
            )));
        }
        for p in &self.ref_images {
            reject_parent_dir("ref_images", p)?;
        }
        if let Some(p) = &self.kv_cache_load_path {
            reject_parent_dir("kv_cache_load_path", p)?;
        }
        if let Some(p) = &self.kv_cache_save_path {
            reject_parent_dir("kv_cache_save_path", p)?;
        }
        if let Some(p) = &self.zimage_vae_path {
            reject_parent_dir("zimage_vae_path", p)?;
        }
        Ok(())
    }

    /// Map every optional knob onto a fresh [`FerriteRecipe`] (absent knobs keep recipe defaults).
    // Conditional Option->field mapping can't use struct-update syntax; reassignment is intentional.
    #[allow(clippy::field_reassign_with_default)]
    pub fn to_recipe(&self) -> FerriteRecipe {
        let mut r = FerriteRecipe::default();
        r.model = self.model.clone();
        r.prompt = self.prompt.clone();
        r.negative_prompt = self.negative_prompt.clone();
        r.width = self.width;
        r.height = self.height;
        r.steps = self.steps;
        if let Some(seed) = self.seed {
            r.seed = seed;
        }
        let a = &mut r.advanced;
        if let Some(g) = self.guidance_mode {
            a.guidance = g;
        }
        if let Some(v) = self.cfg_zero_init_steps {
            a.cfg_zero_init_steps = v;
        }
        if let Some(v) = self.apg_momentum {
            a.apg_momentum = v;
        }
        if let Some(v) = self.apg_norm_threshold {
            a.apg_norm_threshold = v;
        }
        if let Some(v) = self.fresca_scale_low {
            a.fresca_scale_low = v;
        }
        if let Some(v) = self.fresca_scale_high {
            a.fresca_scale_high = v;
        }
        if let Some(s) = self.sampler {
            a.sampler = s;
        }
        if let Some(s) = self.scheduler {
            a.scheduler = s;
        }
        if let Some(m) = self.step_cache_mode {
            a.step_cache_mode = m;
        }
        if let Some(v) = self.step_cache_threshold {
            a.step_cache_threshold = v;
        }
        if let Some(v) = self.step_cache_interval {
            a.step_cache_interval = v;
        }
        if let Some(v) = self.step_cache_warmup {
            a.step_cache_warmup = v;
        }
        if let Some(v) = self.detail_daemon_amount {
            a.detail_daemon = v;
        }
        if let Some(v) = self.detail_daemon_start {
            a.detail_daemon_start = v;
        }
        if let Some(v) = self.detail_daemon_end {
            a.detail_daemon_end = v;
        }
        if let Some(v) = self.detail_daemon_bias {
            a.detail_daemon_bias = v;
        }
        if let Some(v) = self.detail_daemon_exponent {
            a.detail_daemon_exponent = v;
        }
        if let Some(v) = self.alpha_mode {
            a.alpha_rgba = v;
        }
        r.kv_cache_load_path = self.kv_cache_load_path.clone();
        r.kv_cache_save_path = self.kv_cache_save_path.clone();
        r.ref_images = self.ref_images.clone();
        if let Some(v) = self.optical_v4 {
            r.optical_v4_apply = v;
        }
        if let Some(v) = self.vae_despike {
            r.vae_despike = v;
        }
        if let Some(v) = self.tpdf_quantize {
            r.tpdf_quantize = v;
        }
        r
    }
}

/// `POST /v1/images/edits` payload: generation knobs + the E1-v2c edit selector, mask, outpaint
/// padding and seamless-composer blend. Feather/lanpaint refinement engages automatically once
/// `edit_mode` + `mask_path` are bound (real E1-v2c ROI path inside the pipeline).
#[derive(Debug, Clone, Deserialize)]
pub struct ImageEditRequest {
    #[serde(flatten)]
    pub base: ImageGenRequest,
    /// `"inpaint" | "outpaint" | "eraser"` (strict; unknown values fail closed).
    #[serde(default)]
    pub edit_mode: Option<String>,
    #[serde(default)]
    pub mask_path: Option<String>,
    #[serde(default)]
    pub outpaint_pad: Option<OutpaintPadMode>,
    #[serde(default)]
    pub edit_blend: Option<EditBlendMode>,
    #[serde(default)]
    pub edit_task: Option<EditTaskMode>,
}

impl ImageEditRequest {
    /// Base path validation plus the E1-v2c mask path.
    pub fn validate_paths(&self) -> Result<(), ApiError> {
        self.base.validate_paths()?;
        if let Some(p) = &self.mask_path {
            reject_parent_dir("mask_path", p)?;
        }
        Ok(())
    }

    pub fn to_recipe(&self) -> FerriteRecipe {
        let mut r = self.base.to_recipe();
        r.edit_mode = self.edit_mode.clone();
        r.mask_path = self.mask_path.clone();
        let a = &mut r.advanced;
        if let Some(p) = self.outpaint_pad {
            a.outpaint_pad = p;
        }
        if let Some(b) = self.edit_blend {
            a.edit_blend = b;
        }
        if let Some(t) = self.edit_task {
            a.edit_task = t;
        }
        if self.edit_mode.is_some() {
            r.mode = ferrite_studio_core::recipe::StudioMode::EditRef;
        }
        r
    }
}

/// `POST /v1/upscale` payload: SeedVR2 optical-optimized upscale with the V4.2 `color_fix` knob.
#[derive(Debug, Clone, Deserialize)]
pub struct UpscaleImageRequest {
    #[serde(default)]
    pub shot_id: Option<String>,
    #[serde(default)]
    pub input_path: Option<String>,
    /// Uploaded-asset SHA key resolved to a concrete `input_path` before dispatch.
    #[serde(default)]
    pub input_asset_sha256: Option<String>,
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

impl UpscaleImageRequest {
    /// Fail-closed path validation for the explicit input path.
    pub fn validate_paths(&self) -> Result<(), ApiError> {
        if let Some(p) = &self.input_path {
            reject_parent_dir("input_path", p)?;
        }
        Ok(())
    }

    /// Resolve an optional uploaded-asset SHA into a real on-disk input path.
    pub fn resolve_input(&self, assets: &AssetStore) -> Result<Option<String>, ApiError> {
        match &self.input_asset_sha256 {
            None => Ok(self.input_path.clone()),
            Some(sha) => {
                let path = assets.path_of(sha).ok_or_else(|| {
                    ApiError::BadRequest(format!("unknown input asset sha256: {sha}"))
                })?;
                Ok(Some(path.to_string_lossy().into_owned()))
            }
        }
    }

    pub fn to_opt_request(&self, input_path: Option<String>) -> SeedVr2UpscaleOptRequest {
        SeedVr2UpscaleOptRequest {
            shot_id: self.shot_id.clone(),
            input_path,
            target_width: self.target_width,
            target_height: self.target_height,
            seed: self.seed,
            color_fix: self.color_fix.clone(),
            noise_scale: self.noise_scale,
            input_noise_scale: self.input_noise_scale,
            latent_noise_scale: self.latent_noise_scale,
            lab_lum_weight: self.lab_lum_weight,
        }
    }
}

async fn images_generations(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<ImageGenRequest>,
) -> ApiResult<Json<serde_json::Value>> {
    req.validate_paths()?;
    // Forward a per-request Z-Image VAE override into the service's AuxPaths (Wave FD-W7c).
    if let Some(p) = req.zimage_vae_path.as_deref() {
        state.service.register_zimage_vae_path(p.to_string());
    }
    let st = Arc::clone(&state);
    let linear_hdr = req.linear_hdr;
    let resp = tokio::task::spawn_blocking(move || st.service.generate(req.to_recipe()))
        .await
        .map_err(|e| ApiError::Internal(format!("worker join: {e}")))??;
    let mut out = serde_json::to_value(&resp).map_err(|e| ApiError::Internal(e.to_string()))?;
    if linear_hdr {
        // Real linear-HDR side export: EXR16 of the generated shot (honest offline message).
        let out_path = state.assets.dir().join(format!("shot-{}.exr", resp.id));
        let exp_req = ferrite_studio_core::ExportImageRequest {
            format: ExportFormat::Exr16,
            out_path: out_path.to_string_lossy().into_owned(),
            recipe: resp.recipe.clone(),
            shot_id: Some(resp.id.clone()),
        };
        let st_export = Arc::clone(&state);
        let exp = tokio::task::spawn_blocking(move || st_export.service.export_image(&exp_req))
            .await
            .map_err(|e| ApiError::Internal(format!("worker join: {e}")))?;
        match exp {
            Ok(e) => {
                out["linear_hdr_export"] = serde_json::json!({
                    "ok": e.ok,
                    "format": "exr16",
                    "out_path": out_path.to_string_lossy(),
                    "engine_mode": serde_json::to_value(e.engine_mode).ok(),
                    "message": e.message,
                });
            }
            Err(e) => {
                out["linear_hdr_export"] = serde_json::json!({
                    "ok": false,
                    "format": "exr16",
                    "out_path": out_path.to_string_lossy(),
                    "message": e.to_string(),
                });
            }
        }
    }
    Ok(Json(out))
}

async fn images_edits(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<ImageEditRequest>,
) -> ApiResult<Json<serde_json::Value>> {
    req.validate_paths()?;
    let st = Arc::clone(&state);
    let resp = tokio::task::spawn_blocking(move || st.service.generate(req.to_recipe()))
        .await
        .map_err(|e| ApiError::Internal(format!("worker join: {e}")))??;
    let out = serde_json::to_value(&resp).map_err(|e| ApiError::Internal(e.to_string()))?;
    Ok(Json(out))
}

async fn upscale_image(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<UpscaleImageRequest>,
) -> ApiResult<Json<serde_json::Value>> {
    req.validate_paths()?;
    let input_path = req.resolve_input(&state.assets)?;
    let opt = req.to_opt_request(input_path);
    // Fail-closed knob validation BEFORE any GPU/FFI work.
    opt.validate().map_err(ApiError::from)?;
    let st = Arc::clone(&state);
    let resp = tokio::task::spawn_blocking(move || st.service.upscale_seedvr2_opt(&opt))
        .await
        .map_err(|e| ApiError::Internal(format!("worker join: {e}")))??;
    Ok(Json(
        serde_json::to_value(&resp).map_err(|e| ApiError::Internal(e.to_string()))?,
    ))
}

async fn darkroom_preview(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<DarkroomPreviewRequest>,
) -> ApiResult<Json<ferrite_studio_core::DarkroomParamsDto>> {
    let st = Arc::clone(&state);
    let dto = tokio::task::spawn_blocking(move || st.service.darkroom_preview(&req))
        .await
        .map_err(|e| ApiError::Internal(format!("worker join: {e}")))?;
    Ok(Json(dto))
}

async fn recipe_export(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<RecipeExportRequest>,
) -> ApiResult<Json<ferrite_studio_core::RecipeExportResponse>> {
    let st = Arc::clone(&state);
    let resp = tokio::task::spawn_blocking(move || st.service.export_recipe(&req))
        .await
        .map_err(|e| ApiError::Internal(format!("worker join: {e}")))??;
    Ok(Json(resp))
}

async fn recipe_import(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<RecipeImportRequest>,
) -> ApiResult<Json<FerriteRecipe>> {
    let st = Arc::clone(&state);
    let recipe = tokio::task::spawn_blocking(move || st.service.import_recipe(&req))
        .await
        .map_err(|e| ApiError::Internal(format!("worker join: {e}")))??;
    Ok(Json(recipe))
}

// ---------------------------------------------------------------------------
// MCP
// ---------------------------------------------------------------------------

async fn mcp_endpoint(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<serde_json::Value>,
) -> Response {
    let st = Arc::clone(&state);
    let (status, body) = tokio::task::spawn_blocking(move || mcp::handle_rpc(&st, &req))
        .await
        .unwrap_or((axum::http::StatusCode::INTERNAL_SERVER_ERROR, None));
    match body {
        Some(v) => (status, Json(v)).into_response(),
        None => status.into_response(),
    }
}

// ---------------------------------------------------------------------------
// Static UI (safe canonicalized serving + SPA fallback)
// ---------------------------------------------------------------------------

async fn static_fallback(State(state): State<Arc<ServerState>>, uri: axum::http::Uri) -> Response {
    let Some(ui_dir) = state.config.serve_ui_dir.clone() else {
        return (StatusCode::NOT_FOUND, "not found").into_response();
    };
    let request_path = uri.path();
    // Never shadow API routes that fell through (e.g. unknown /v1/* paths).
    if request_path.starts_with("/v1/") || request_path.starts_with("/api/") {
        return (StatusCode::NOT_FOUND, "not found").into_response();
    }
    let Some(file) = resolve_ui_file(&ui_dir, request_path) else {
        return (StatusCode::FORBIDDEN, "forbidden").into_response();
    };
    let mime = mime_guess::from_path(&file)
        .first_or_octet_stream()
        .to_string();
    let file2 = file.clone();
    match tokio::task::spawn_blocking(move || std::fs::read(&file2))
        .await
        .unwrap_or_else(|_| Err(std::io::Error::other("worker join")))
    {
        Ok(bytes) => (
            [
                (header::CONTENT_TYPE, mime),
                (header::CACHE_CONTROL, "no-cache".to_string()),
            ],
            bytes,
        )
            .into_response(),
        Err(_) => (StatusCode::NOT_FOUND, "not found").into_response(),
    }
}

/// Minimal percent-decoder (`%XX` hex pairs); `None` on malformed input.
fn percent_decode(s: &str) -> Option<String> {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return None;
            }
            let hi = (bytes[i + 1] as char).to_digit(16)?;
            let lo = (bytes[i + 2] as char).to_digit(16)?;
            out.push((hi * 16 + lo) as u8);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

/// Resolve a request path against `ui_dir` with strict traversal defense. Returns the file to
/// serve (or `index.html` for SPA fallback) or `None` when rejected.
fn resolve_ui_file(ui_dir: &Path, request_path: &str) -> Option<PathBuf> {
    // Decode percent-escapes first so `%2e%2e%2f` style traversals are caught too.
    let decoded = if request_path.contains('%') {
        percent_decode(request_path)?
    } else {
        request_path.to_string()
    };
    if decoded.contains('\0') {
        return None;
    }
    let root = ui_dir.canonicalize().ok()?;
    let mut candidate = root.clone();
    for seg in decoded.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            return None; // explicit traversal rejection
        }
        candidate.push(seg);
    }
    if let Ok(canonical) = candidate.canonicalize() {
        if !canonical.starts_with(&root) {
            return None; // escaped the UI root (symlink trickery)
        }
        if canonical.is_file() {
            return Some(canonical);
        }
    } // Err(_) → nonexistent path, falls through to SPA fallback below
    // SPA fallback: non-file GETs serve index.html.
    let index = root.join("index.html");
    index.is_file().then_some(index)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_parent_dir_blocks_traversal_in_model_paths() {
        assert!(reject_parent_dir("path", "../etc/passwd").is_err());
        assert!(reject_parent_dir("path", "/tmp/../moge2.safetensors").is_err());
        assert!(reject_parent_dir("path", "/tmp/moge2_vits_fp16.safetensors").is_ok());
    }

    #[test]
    fn lenient_bool_knobs_accept_bool_or_int_flags_only() {
        for v in [
            serde_json::json!(true),
            serde_json::json!(false),
            serde_json::json!(0),
            serde_json::json!(1),
        ] {
            let nested = serde_json::from_value::<DepthBokehBody>(serde_json::json!({
                "image_png_b64": "x",
                "config": { "cats_eye": v }
            }))
            .ok();
            assert!(nested.is_some(), "nested config must accept cats_eye={v}");
            let flat = serde_json::from_value::<DepthBokehBody>(serde_json::json!({
                "image_png_b64": "x",
                "input_is_srgb": v
            }))
            .ok();
            assert!(flat.is_some(), "flat knob must accept input_is_srgb={v}");
        }
        for bad in [
            serde_json::json!(2),
            serde_json::json!(-1),
            serde_json::json!(1.5),
            serde_json::json!("yes"),
        ] {
            let body = serde_json::from_value::<DepthBokehBody>(serde_json::json!({
                "image_png_b64": "x",
                "config": { "cats_eye": bad }
            }));
            assert!(body.is_err(), "cats_eye={bad} must be rejected");
        }
    }

    #[test]
    fn focus_mask_matches_kernel_coc_formula() {
        let k = ResolvedBokehKnobs {
            focus_depth: 2.0,
            aperture_radius_px: 18.0,
            near_scale: 18.0,
            far_scale: 24.0,
            blades: 6,
            highlight_gain: 1.5,
            highlight_thresh: 0.8,
            cats_eye: true,
            input_is_srgb: true,
            output_as_srgb: true,
        };
        // Near side: depth 1 m -> coc = (1-2)/1*18 = -18 -> saturated bokeh mask 0.
        // In focus (2 m) and non-finite depth (zero CoC per kernel contract) stay sharp.
        // Far side: depth 4 m -> coc = (4-2)/4*24 = 12 -> mask = 1 - 12/18 = 1/3 -> ~85.
        let plane = [1.0f32, 2.0, f32::NAN, 4.0];
        let mask = focus_mask_u8(&plane, &k);
        assert_eq!(
            mask[0], 0,
            "saturated near-side CoC must be fully out of focus"
        );
        assert_eq!(mask[1], 255, "in-focus pixel must stay sharp");
        assert_eq!(mask[2], 255, "non-finite depth contributes zero CoC");
        assert!(
            (mask[3] as i32 - 85).abs() <= 1,
            "far-side soft ramp mismatch: {}",
            mask[3]
        );
        // Aperture 0 => identity pass-through: every pixel stays sharp.
        let mut k0 = k;
        k0.aperture_radius_px = 0.0;
        assert!(focus_mask_u8(&plane, &k0).iter().all(|&m| m == 255));
    }

    #[test]
    fn matting_ben3_body_defaults_aliases_and_fail_closed_validation() {
        // Empty body parses with every field defaulted (missing image source fails closed later).
        let body: MattingBen3Body =
            serde_json::from_value(serde_json::json!({})).expect("empty body parses");
        assert!(body.image_sha256.is_none());
        assert!(body.image_png_b64.is_none());
        assert!(body.image_bytes_b64.is_none());
        assert!(body.model_path.is_none());
        assert!(!body.refine_guided && !body.estimate_fg_ml && !body.output_rgba_png);

        // Contract aliases (`asset_id` / `image_b64`) feed the canonical fields.
        let sha = "a".repeat(64);
        let aliased: MattingBen3Body = serde_json::from_value(serde_json::json!({
            "asset_id": sha,
            "image_b64": "AAAA",
            "model_path": "/tmp/ben3.safetensors",
            "refine_guided": true,
            "estimate_fg_ml": true,
            "output_rgba_png": true,
        }))
        .expect("aliased body parses");
        assert_eq!(aliased.image_sha256.as_deref(), Some(sha.as_str()));
        assert_eq!(aliased.image_png_b64.as_deref(), Some("AAAA"));
        assert_eq!(aliased.model_path.as_deref(), Some("/tmp/ben3.safetensors"));
        assert!(aliased.refine_guided && aliased.estimate_fg_ml && aliased.output_rgba_png);

        // Fail-closed BEFORE any GPU touch: empty image bytes are rejected by core validation.
        let req = Ben3MattingRequest {
            image_bytes: vec![],
            model_path: None,
            refine_guided: false,
            estimate_fg_ml: false,
            output_rgba_png: false,
        };
        assert!(
            req.validate().is_err(),
            "empty image bytes must fail validation"
        );

        // Shared ServiceError -> HTTP mapping conventions (same as the depth endpoints).
        assert!(matches!(
            map_depth_error(ServiceError::InvalidRequest("x".into())),
            ApiError::BadRequest(_)
        ));
        assert!(matches!(
            map_depth_error(ServiceError::Engine("x".into())),
            ApiError::ServiceUnavailable(_)
        ));
        assert!(matches!(
            map_depth_error(ServiceError::MissingAsset("x".into())),
            ApiError::ServiceUnavailable(_)
        ));
    }
}
