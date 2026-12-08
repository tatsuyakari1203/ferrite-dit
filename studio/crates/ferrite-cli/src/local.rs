//! Local-mode execution backed by an in-process [`ferrite_studio_core::StudioService`],
//! plus the in-process `serve` command that delegates to `ferrite_server`.

use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;

use serde_json::{Value, json};

use ferrite_server::assets::AssetStore;
use ferrite_server::{ServerConfig, ServerState, build_router};
use ferrite_studio_core::pipeline::SeedVr2UpscaleOptRequest;
use ferrite_studio_core::recipe::FerriteRecipe;
use ferrite_studio_core::{
    DarkroomPreviewRequest, ExportFormat, ExportImageRequest, StudioService,
};

use crate::cli::{DarkroomFormat, ServeArgs};
use crate::{CliError, atomic_write};

/// Build a [`StudioService`] wired from the global hardware flags (same wiring as
/// `ferrite-server`'s own binary). One argument per global hardware flag; the flat
/// signature mirrors the CLI surface 1:1.
#[allow(clippy::too_many_arguments)]
pub fn build_service(
    lib: Option<&Path>,
    models: &[String],
    vae: Option<&Path>,
    te: Option<&Path>,
    tokenizer: Option<&Path>,
    seedvr2_vae: Option<&Path>,
    minimax_vae: Option<&Path>,
    moge2: Option<&Path>,
) -> Result<Arc<StudioService>, CliError> {
    let service = Arc::new(StudioService::new_auto());
    if let Some(lib) = lib {
        service.attach_library(lib);
    }
    for spec in models {
        match spec.split_once('=') {
            Some((id, path)) => {
                service.register_model_path(id, path.to_string());
            }
            None => {
                return Err(CliError::Config(format!(
                    "invalid --model '{spec}' (expected id=path)"
                )));
            }
        }
    }
    if let Some(p) = vae {
        service.register_vae_path(p.display().to_string());
    }
    if let Some(p) = te {
        service.register_te_path(p.display().to_string());
    }
    if let Some(p) = tokenizer {
        service.load_tokenizer(p).map_err(|e| {
            CliError::Config(format!("tokenizer load failed for {}: {e}", p.display()))
        })?;
    }
    if let Some(p) = seedvr2_vae {
        service.register_seedvr2_vae_path(p.display().to_string());
    }
    if let Some(p) = minimax_vae {
        service.register_minimax_vae_path(p.display().to_string());
    }
    if let Some(p) = moge2 {
        service.register_moge2_path(p.display().to_string());
    }
    Ok(service)
}

pub fn health(service: &StudioService) -> Value {
    serde_json::to_value(service.health()).unwrap_or_else(|_| json!({ "status": "unknown" }))
}

pub fn list_models(service: &StudioService) -> Value {
    serde_json::to_value(service.list_models()).unwrap_or_else(|_| json!([]))
}

pub fn load_model(
    service: &StudioService,
    kind: &str,
    path: &Path,
    id: Option<&str>,
) -> Result<Value, CliError> {
    let path_str = path.display().to_string();
    let value = match kind {
        "dit" => {
            let default_id = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("model")
                .to_string();
            let models = service.register_model_path(id.unwrap_or(&default_id), path_str);
            json!({ "ok": true, "kind": kind, "models": models })
        }
        "vae" => {
            service.register_vae_path(path_str);
            json!({ "ok": true, "kind": kind })
        }
        "te" => {
            service.register_te_path(path_str);
            json!({ "ok": true, "kind": kind })
        }
        "tokenizer" => {
            let mode = service.load_tokenizer(path).map_err(|e| {
                CliError::Config(format!("tokenizer load failed for {}: {e}", path.display()))
            })?;
            json!({ "ok": true, "kind": kind, "tokenizer_mode": mode })
        }
        "library" => {
            let caps = service.attach_library(path);
            json!({ "ok": true, "kind": kind, "capabilities": caps })
        }
        "seedvr2_vae" => {
            service.register_seedvr2_vae_path(path_str);
            json!({ "ok": true, "kind": kind })
        }
        "minimax_vae" => {
            service.register_minimax_vae_path(path_str);
            json!({ "ok": true, "kind": kind })
        }
        "moge2" => {
            service.register_moge2_path(path_str);
            json!({ "ok": true, "kind": kind })
        }
        other => {
            return Err(CliError::Config(format!(
                "unknown model kind '{other}' (expected dit|vae|te|tokenizer|library|seedvr2_vae|minimax_vae|moge2)"
            )));
        }
    };
    Ok(value)
}

pub fn unload_models(service: &StudioService) -> Value {
    service.unload_models();
    json!({ "ok": true })
}

/// Register the `--zimage-vae-path` override into the service's `AuxPaths` (Wave FD-W7c).
pub fn apply_zimage_vae(service: &StudioService, zimage_vae: Option<&Path>) {
    if let Some(p) = zimage_vae {
        service.register_zimage_vae_path(p.display().to_string());
    }
}

pub fn generate(
    service: &StudioService,
    recipe: &Value,
    format: crate::cli::Format,
    output: Option<&Path>,
    _json_mode: bool,
) -> Result<Value, CliError> {
    let recipe: ferrite_studio_core::recipe::FerriteRecipe = serde_json::from_value(recipe.clone())
        .map_err(|e| CliError::Config(format!("invalid recipe: {e}")))?;
    let resp = service
        .generate(recipe.clone())
        .map_err(|e| CliError::Http {
            status: 500,
            message: e.to_string(),
        })?;
    let value = serde_json::to_value(&resp).unwrap_or_else(|_| json!({}));
    if let Some(p) = output {
        match format {
            crate::cli::Format::Exr => {
                // EXR needs the 16-bit writer: route through export_image instead of
                // re-emitting the PNG preview bytes.
                export_exr(service, &recipe, p, None)?;
            }
            _ => {
                let b64 = resp
                    .preview_png_b64
                    .as_deref()
                    .ok_or_else(|| CliError::Http {
                        status: 500,
                        message: "generate produced no preview bytes".into(),
                    })?;
                use base64::Engine;
                let bytes = base64::engine::general_purpose::STANDARD
                    .decode(b64)
                    .map_err(|e| CliError::Io(format!("base64 preview decode: {e}")))?;
                atomic_write(p, &encode_preview(&bytes, format)?)?;
            }
        }
    }
    Ok(value)
}

/// Write a 16-bit linear EXR of the most-recent (or explicitly named) stored shot via
/// [`StudioService::export_image`]. Fails loudly when the engine cannot produce EXR.
fn export_exr(
    service: &StudioService,
    recipe: &FerriteRecipe,
    out_path: &Path,
    shot_id: Option<&str>,
) -> Result<(), CliError> {
    let resp = service
        .export_image(&ExportImageRequest {
            format: ExportFormat::Exr16,
            out_path: out_path.display().to_string(),
            recipe: recipe.clone(),
            shot_id: shot_id.map(str::to_string),
        })
        .map_err(|e| CliError::Http {
            status: 500,
            message: e.to_string(),
        })?;
    if !resp.ok {
        return Err(CliError::Http {
            status: 500,
            message: resp.message,
        });
    }
    Ok(())
}

/// Re-encode the local PNG preview to the requested output format. The local engine only
/// produces PNG previews; JPG is re-encoded here. EXR never reaches this path — it goes
/// through [`StudioService::export_image`] for a true 16-bit write.
fn encode_preview(png_bytes: &[u8], format: crate::cli::Format) -> Result<Vec<u8>, CliError> {
    match format {
        crate::cli::Format::Png => Ok(png_bytes.to_vec()),
        crate::cli::Format::Jpg => {
            let img = image::load_from_memory(png_bytes)
                .map_err(|e| CliError::Io(format!("decode preview for jpg: {e}")))?;
            let mut out = Vec::new();
            let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 95);
            enc.encode_image(&img)
                .map_err(|e| CliError::Io(format!("encode jpg preview: {e}")))?;
            Ok(out)
        }
        crate::cli::Format::Exr => Err(CliError::Config(
            "EXR output must go through export_image, not encode_preview".into(),
        )),
    }
}

pub fn upscale(
    service: &StudioService,
    input: &Path,
    scale: crate::cli::ScaleArg,
    seed: u64,
    color_fix: &str,
    output: Option<&Path>,
    _json_mode: bool,
) -> Result<Value, CliError> {
    let (w, h) = crate::image_dims(input)?;
    // Route through the optical-optimized path so `--color-fix` is actually honoured locally.
    let req = SeedVr2UpscaleOptRequest {
        shot_id: None,
        input_path: Some(input.display().to_string()),
        target_width: w.saturating_mul(scale.multiplier()).max(16),
        target_height: h.saturating_mul(scale.multiplier()).max(16),
        seed,
        color_fix: Some(color_fix.to_string()),
        noise_scale: None,
        input_noise_scale: None,
        latent_noise_scale: None,
        lab_lum_weight: None,
    };
    let resp = service
        .upscale_seedvr2_opt(&req)
        .map_err(|e| CliError::Http {
            status: 500,
            message: e.to_string(),
        })?;
    let value = serde_json::to_value(&resp).unwrap_or_else(|_| json!({}));
    if let Some(b64) = resp.preview_png_b64.as_deref()
        && let Some(p) = output
    {
        use base64::Engine;
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(b64)
            .map_err(|e| CliError::Io(format!("base64 preview decode: {e}")))?;
        atomic_write(p, &bytes)?;
    }
    Ok(value)
}

pub fn darkroom(
    service: &StudioService,
    shot_id: &str,
    body: &Value,
    format: DarkroomFormat,
    output: Option<&Path>,
    _json_mode: bool,
) -> Result<Value, CliError> {
    let request: DarkroomPreviewRequest = serde_json::from_value(body.clone())
        .map_err(|e| CliError::Config(format!("invalid darkroom request: {e}")))?;
    if format == DarkroomFormat::Exr {
        // EXR needs the 16-bit writer and an explicit destination; don't silently emit PNG.
        let out = output
            .ok_or_else(|| CliError::Config("--format exr requires --output <path>".to_string()))?;
        let recipe = FerriteRecipe {
            sliders: request.sliders,
            film_stock: request.film_stock,
            beauty_preset: request.beauty_preset,
            optical_preset: request.optical_preset,
            pop_strength: request.pop_strength,
            lut_cube: request.lut_cube.clone(),
            ..Default::default()
        };
        export_exr(service, &recipe, out, Some(shot_id))?;
        return Ok(json!({
            "ok": true,
            "format": format.as_str(),
            "output": out.display().to_string()
        }));
    }
    let preview_format = match format {
        DarkroomFormat::Png => ferrite_studio_core::PreviewFormat::Png,
        DarkroomFormat::Jpg => ferrite_studio_core::PreviewFormat::Jpeg,
        DarkroomFormat::Webp => ferrite_studio_core::PreviewFormat::Webp,
        DarkroomFormat::Exr => unreachable!("EXR is handled above"),
    };
    let (bytes, elapsed_ms) = service
        .render_darkroom_bytes(shot_id, &request, preview_format)
        .map_err(|e| CliError::Http {
            status: 500,
            message: e.to_string(),
        })?;
    if let Some(p) = output {
        atomic_write(p, &bytes)?;
    } else {
        eprintln!("{} bytes produced (no --output given)", bytes.len());
    }
    Ok(
        json!({ "ok": true, "format": format.as_str(), "bytes": bytes.len(), "elapsed_ms": elapsed_ms }),
    )
}

pub fn lora_dry_run(
    service: &StudioService,
    path: &Path,
    scale: f32,
    model: Option<&str>,
) -> Value {
    use ferrite_studio_core::{LoraDryRunRequest, LoraSpecInput};
    let req = LoraDryRunRequest {
        base_path: model.unwrap_or("klein-4b").to_string(),
        loras: vec![LoraSpecInput {
            path: path.display().to_string(),
            strength: scale,
        }],
    };
    serde_json::to_value(service.lora_dry_run(&req)).unwrap_or_else(|_| json!({}))
}

pub fn lora_fold(
    service: &StudioService,
    path: &Path,
    scale: f32,
    model: Option<&str>,
    out: Option<&Path>,
) -> Value {
    use ferrite_studio_core::{LoraFoldRequest, LoraSpecInput};
    let out_path = out.map_or_else(
        || format!("{}.folded.safetensors", path.display()),
        |p| p.display().to_string(),
    );
    let req = LoraFoldRequest {
        base_path: model.unwrap_or("klein-4b").to_string(),
        loras: vec![LoraSpecInput {
            path: path.display().to_string(),
            strength: scale,
        }],
        out_path,
        allow_unmapped: true,
        force_cpu: false,
        seed: 0,
    };
    serde_json::to_value(service.lora_fold(&req)).unwrap_or_else(|_| json!({}))
}

/// Run the ferrite-server HTTP API in-process.
pub async fn serve(cli: &crate::cli::Cli, args: &ServeArgs) -> Result<Value, CliError> {
    let service = build_service(
        cli.lib.as_deref(),
        &cli.models,
        cli.vae.as_deref(),
        cli.te.as_deref(),
        cli.tokenizer.as_deref(),
        cli.seedvr2_vae.as_deref(),
        cli.minimax_vae.as_deref(),
        cli.moge2.as_deref(),
    )?;
    let asset_dir = args
        .asset_dir
        .clone()
        .unwrap_or_else(|| std::path::PathBuf::from("ferrite-server-assets"));
    let assets = Arc::new(
        AssetStore::new(
            asset_dir.clone(),
            args.max_asset_mb.saturating_mul(1024 * 1024),
        )
        .map_err(|e| CliError::Config(format!("asset store: {e}")))?,
    );
    let bind: SocketAddr = args
        .bind
        .parse()
        .map_err(|e| CliError::Config(format!("invalid --bind '{}': {e}", args.bind)))?;
    let config = Arc::new(ServerConfig {
        bind,
        api_key: cli.api_key.clone(),
        cors_origins: args.cors_origins.clone(),
        serve_ui_dir: args.serve_ui.clone(),
        asset_dir,
        max_asset_bytes: args.max_asset_mb.saturating_mul(1024 * 1024),
        max_upload_bytes: ferrite_server::DEFAULT_MAX_UPLOAD_BYTES,
    });
    let state = ServerState::new(service, assets, config);
    let app = build_router(state);
    let listener = tokio::net::TcpListener::bind(bind)
        .await
        .map_err(|e| CliError::Config(format!("bind {bind}: {e}")))?;
    let local_addr = listener
        .local_addr()
        .map_err(|e| CliError::Io(format!("local addr: {e}")))?;
    eprintln!("ferrite serving on {local_addr}");
    let server = axum::serve(listener, app).with_graceful_shutdown(async {
        let _ = tokio::signal::ctrl_c().await;
    });
    server
        .await
        .map_err(|e| CliError::Io(format!("server error: {e}")))?;
    Ok(json!({ "ok": true, "bind": local_addr.to_string() }))
}
