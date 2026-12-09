//! Local-mode execution backed by an in-process [`ferrite_studio_core::StudioService`],
//! plus the in-process `serve` command that delegates to `ferrite_server`.

use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use serde::Deserialize;
use serde_json::{Value, json};

use ferrite_server::assets::AssetStore;
use ferrite_server::{ServerConfig, ServerState, build_router};
use ferrite_studio_core::pipeline::SeedVr2UpscaleOptRequest;
use ferrite_studio_core::recipe::FerriteRecipe;
use ferrite_studio_core::{
    DarkroomPreviewRequest, ExportFormat, ExportImageRequest, FDIT_ROI_MAX_SHAPES,
    LensMatchPreset, OpticalSculptPreset, ProtectedShape, Qwen21ModelPaths, Qwen21RefImage,
    Qwen21RunParams, SkinBlotchV8Preset, StudioService, apply_lens_match_rgb_f32,
    apply_optical_sculpt_rgb_f32, apply_skin_blotch_v8_rgb_f32, lens_match_config_for_preset,
    optical_sculpt_config_for_preset, restore_roi_chain_lock_u8, run_qwen21_pipeline_rgb_f32,
    skin_blotch_v8_config_for_preset,
};

use ferrite_studio_core::qwen21_sculpt::{Qwen21BatchJob, run_qwen21_batch_rgb_f32};

use crate::cli::{
    DarkroomFormat, LensMatchArgs, OpticalSculptArgs, Qwen21BatchArgs, Qwen21RunArgs,
    RoiChainLockArgs, ServeArgs, SkinBlotchV8Args,
};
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

// ---------------------------------------------------------------------------
// Wave FD-W24c: native zero-Python optical sculpt + Qwen-Image-2.1 pipeline runs.
// Both commands execute directly against the probed C ABI engine (no HTTP server).
// ---------------------------------------------------------------------------

/// Probe the `ferrite_dit` engine from the ordered candidate list (the explicit
/// `--lib-path` override first), mirroring every other hardware-flag wiring path.
fn probe_engine(lib_path: Option<&Path>) -> ferrite_studio_core::ffi::DynamicEngine {
    ferrite_studio_core::ffi::DynamicEngine::probe_from_paths(
        &ferrite_studio_core::ffi::candidate_library_paths(lib_path),
    )
}

/// Decode a PNG/JPEG/WebP file into `[0, 1]` f32 HWC RGB. 8-bit sources are normalized
/// exactly; higher-bit-depth sources are converted through the 8-bit path first.
fn load_rgb_f32(path: &Path) -> Result<(u32, u32, Vec<f32>), CliError> {
    let img =
        image::open(path).map_err(|e| CliError::Io(format!("open {}: {e}", path.display())))?;
    let rgb = img.to_rgb8();
    let mut out = Vec::with_capacity(rgb.pixels().count() * 3);
    for p in rgb.pixels() {
        out.extend([p[0], p[1], p[2]].map(|c| c as f32 / 255.0));
    }
    Ok((rgb.width(), rgb.height(), out))
}

/// Clamp/quantize `[0, 1]` f32 HWC RGB back to 8-bit and atomically write it to `path`
/// (JPEG when the extension is `.jpg`/`.jpeg`, PNG otherwise).
fn save_rgb_f32(path: &Path, width: u32, height: u32, rgb: &[f32]) -> Result<(), CliError> {
    if rgb.len() != width as usize * height as usize * 3 {
        return Err(CliError::Config(format!(
            "output slice len {} but expected width*height*3 = {}",
            rgb.len(),
            width as usize * height as usize * 3
        )));
    }
    let mut bytes = vec![0u8; rgb.len()];
    for (o, v) in bytes.iter_mut().zip(rgb.iter()) {
        *o = (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    }
    use image::{ColorType, ImageEncoder};
    let color = ColorType::Rgb8.into();
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let mut out = Vec::new();
    match ext.as_str() {
        "jpg" | "jpeg" => {
            let enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 95);
            enc.write_image(&bytes, width, height, color)
                .map_err(|e| CliError::Io(format!("encode jpg {}: {e}", path.display())))?;
        }
        _ => {
            let enc = image::codecs::png::PngEncoder::new(&mut out);
            enc.write_image(&bytes, width, height, color)
                .map_err(|e| CliError::Io(format!("encode png {}: {e}", path.display())))?;
        }
    }
    atomic_write(path, &out)
}

/// Map the CLI preset selector onto the core [`OpticalSculptPreset`].
fn sculpt_preset_of(arg: crate::cli::OpticalSculptPresetArg) -> OpticalSculptPreset {
    match arg {
        crate::cli::OpticalSculptPresetArg::Off => OpticalSculptPreset::Off,
        crate::cli::OpticalSculptPresetArg::D2 => OpticalSculptPreset::D2Editorial,
        crate::cli::OpticalSculptPresetArg::D3 => OpticalSculptPreset::D3Dramatic,
    }
}

fn sculpt_preset_name(arg: crate::cli::OpticalSculptPresetArg) -> &'static str {
    match arg {
        crate::cli::OpticalSculptPresetArg::Off => "off",
        crate::cli::OpticalSculptPresetArg::D2 => "d2",
        crate::cli::OpticalSculptPresetArg::D3 => "d3",
    }
}

/// Pure argument validation for `qwen21-run` (no engine / CUDA acquisition): the pipeline
/// ref cap is 4 and output dims must be non-zero multiples of 16.
pub fn validate_qwen21_run_args(args: &Qwen21RunArgs) -> Result<(), CliError> {
    if args.refs.len() > 4 {
        return Err(CliError::Config(format!(
            "--ref accepts at most 4 edit reference images (got {})",
            args.refs.len()
        )));
    }
    for (name, v) in [("width", args.width), ("height", args.height)] {
        if v == 0 || !v.is_multiple_of(16) {
            return Err(CliError::Config(format!(
                "{name}={v} must be a non-zero multiple of 16"
            )));
        }
    }
    if !(1..=100).contains(&args.steps) {
        return Err(CliError::Config(format!(
            "--steps={} must be within [1, 100]",
            args.steps
        )));
    }
    Ok(())
}

/// Wave FD-W24c: native zero-Python V7 optical sculpt over an input image.
pub fn optical_sculpt(args: &OpticalSculptArgs) -> Result<Value, CliError> {
    let engine = probe_engine(args.lib_path.as_deref());
    engine.photo_color_optics().map_err(|e| {
        CliError::Config(format!(
            "optical sculpt requires the ferrite_dit photo/color/optics engine \
             (libferrite_dit.so / ferrite_dit.dll; pass --lib-path to override): {e}"
        ))
    })?;
    let (width, height, src) = load_rgb_f32(&args.input)?;
    let cfg = optical_sculpt_config_for_preset(
        &engine,
        sculpt_preset_of(args.preset),
        args.opacity,
        false,
    )
    .map_err(|e| CliError::Config(format!("optical sculpt: {e}")))?;
    let start = Instant::now();
    let dst =
        apply_optical_sculpt_rgb_f32(&engine, &src, width, height, &cfg, None).map_err(|e| {
            CliError::Http {
                status: 503,
                message: format!("optical sculpt: {e}"),
            }
        })?;
    save_rgb_f32(&args.output, width, height, &dst)?;
    Ok(json!({
        "width": width,
        "height": height,
        "preset": sculpt_preset_name(args.preset),
        "opacity": args.opacity,
        "elapsed_ms": start.elapsed().as_millis(),
        "output": args.output.display().to_string(),
    }))
}

// ---------------------------------------------------------------------------
// Wave FD-W25h: native zero-Python V8 skin-blotch evening + ROI chain-lock restore.
// Both commands execute directly against the probed C ABI engine (no HTTP server).
// ---------------------------------------------------------------------------

/// Decode a PNG/JPEG/WebP file into raw 8-bit HWC RGB bytes (lossless for ROI restore).
fn load_rgb_u8(path: &Path) -> Result<(u32, u32, Vec<u8>), CliError> {
    let img =
        image::open(path).map_err(|e| CliError::Io(format!("open {}: {e}", path.display())))?;
    let rgb = img.to_rgb8();
    Ok((rgb.width(), rgb.height(), rgb.into_raw()))
}

/// Decode a PNG/JPEG/WebP file into a `[0, 1]` f32 grayscale luma plane `[H, W]`.
fn load_luma_f32(path: &Path) -> Result<(u32, u32, Vec<f32>), CliError> {
    let img =
        image::open(path).map_err(|e| CliError::Io(format!("open {}: {e}", path.display())))?;
    let gray = img.to_luma8();
    let out = gray.pixels().map(|p| p.0[0] as f32 / 255.0).collect();
    Ok((gray.width(), gray.height(), out))
}

/// Load a grayscale mask plane and verify it matches the image dimensions exactly.
fn load_luma_plane_checked(
    path: &Path,
    width: u32,
    height: u32,
    flag: &str,
) -> Result<Vec<f32>, CliError> {
    let (w, h, plane) = load_luma_f32(path)?;
    if w != width || h != height {
        return Err(CliError::Config(format!(
            "--{flag} mask {} is {w}x{h} but the image is {width}x{height}",
            path.display()
        )));
    }
    Ok(plane)
}

/// Write raw 8-bit HWC RGB bytes to `path` (lossless PNG unless `.jpg`/`.jpeg`).
fn save_rgb_u8(path: &Path, width: u32, height: u32, rgb: &[u8]) -> Result<(), CliError> {
    if rgb.len() != width as usize * height as usize * 3 {
        return Err(CliError::Config(format!(
            "output slice len {} but expected width*height*3 = {}",
            rgb.len(),
            width as usize * height as usize * 3
        )));
    }
    use image::{ColorType, ImageEncoder};
    let color = ColorType::Rgb8.into();
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let mut out = Vec::new();
    match ext.as_str() {
        "jpg" | "jpeg" => {
            let enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 95);
            enc.write_image(rgb, width, height, color)
                .map_err(|e| CliError::Io(format!("encode jpg {}: {e}", path.display())))?;
        }
        _ => {
            let enc = image::codecs::png::PngEncoder::new(&mut out);
            enc.write_image(rgb, width, height, color)
                .map_err(|e| CliError::Io(format!("encode png {}: {e}", path.display())))?;
        }
    }
    atomic_write(path, &out)
}

/// Map the CLI preset selector onto the core [`SkinBlotchV8Preset`].
fn skin_preset_of(arg: crate::cli::SkinBlotchV8PresetArg) -> SkinBlotchV8Preset {
    match arg {
        crate::cli::SkinBlotchV8PresetArg::Off => SkinBlotchV8Preset::Off,
        crate::cli::SkinBlotchV8PresetArg::Standard => SkinBlotchV8Preset::Standard,
        crate::cli::SkinBlotchV8PresetArg::AngelTan => SkinBlotchV8Preset::AngelTan,
    }
}

fn skin_preset_name(arg: crate::cli::SkinBlotchV8PresetArg) -> &'static str {
    match arg {
        crate::cli::SkinBlotchV8PresetArg::Off => "off",
        crate::cli::SkinBlotchV8PresetArg::Standard => "standard",
        crate::cli::SkinBlotchV8PresetArg::AngelTan => "angel-tan",
    }
}

/// Parse one comma-separated float field of a shape spec with a clean indexed error.
fn parse_shape_field(
    spec: &str,
    kind: &str,
    idx: usize,
    name: &str,
    raw: &str,
) -> Result<f32, CliError> {
    let value = raw.trim().parse::<f32>().map_err(|e| {
        CliError::Config(format!(
            "--{kind} '{spec}': field {idx} ({name}) = '{raw}' is not a float: {e}"
        ))
    })?;
    if !value.is_finite() {
        return Err(CliError::Config(format!(
            "--{kind} '{spec}': field {idx} ({name}) = '{raw}' must be finite"
        )));
    }
    Ok(value)
}

/// Parse one `--rect` spec: `x0,y0,x1,y1[,feather]` (exactly 4 or 5 fields).
fn parse_rect_spec(spec: &str, normalized: bool) -> Result<ProtectedShape, CliError> {
    let fields: Vec<&str> = spec.split(',').map(str::trim).collect();
    if fields.len() != 4 && fields.len() != 5 {
        return Err(CliError::Config(format!(
            "--rect '{spec}' must have exactly 4 fields (x0,y0,x1,y1) or 5 (x0,y0,x1,y1,feather)"
        )));
    }
    let names = ["x0", "y0", "x1", "y1", "feather"];
    let mut vals = [0.0f32; 4];
    for (i, raw) in fields.iter().enumerate().take(4) {
        vals[i] = parse_shape_field(spec, "rect", i + 1, names[i], raw)?;
    }
    let feather = if fields.len() == 5 {
        parse_shape_field(spec, "rect", 5, names[4], fields[4])?
    } else {
        0.0
    };
    if !(vals[2] > vals[0] && vals[3] > vals[1]) {
        return Err(CliError::Config(format!(
            "--rect '{spec}' must not be inverted (need x1 > x0 && y1 > y0)"
        )));
    }
    if feather < 0.0 {
        return Err(CliError::Config(format!(
            "--rect '{spec}': feather={feather} must be >= 0.0"
        )));
    }
    Ok(ProtectedShape::Rect {
        x0: vals[0],
        y0: vals[1],
        x1: vals[2],
        y1: vals[3],
        feather_px: feather,
        normalized,
    })
}

/// Parse one `--ellipse` spec: `cx,cy,rx,ry,angle_rad[,feather]` (exactly 5 or 6 fields).
fn parse_ellipse_spec(spec: &str, normalized: bool) -> Result<ProtectedShape, CliError> {
    let fields: Vec<&str> = spec.split(',').map(str::trim).collect();
    if fields.len() != 5 && fields.len() != 6 {
        return Err(CliError::Config(format!(
            "--ellipse '{spec}' must have exactly 5 fields (cx,cy,rx,ry,angle_rad) or 6 \
             (cx,cy,rx,ry,angle_rad,feather)"
        )));
    }
    let names = ["cx", "cy", "rx", "ry", "angle_rad", "feather"];
    let mut vals = [0.0f32; 5];
    for (i, raw) in fields.iter().enumerate().take(5) {
        vals[i] = parse_shape_field(spec, "ellipse", i + 1, names[i], raw)?;
    }
    let feather = if fields.len() == 6 {
        parse_shape_field(spec, "ellipse", 6, names[5], fields[5])?
    } else {
        0.0
    };
    if !(vals[2] > 0.0 && vals[3] > 0.0) {
        return Err(CliError::Config(format!(
            "--ellipse '{spec}' must have positive radii (rx > 0.0 && ry > 0.0)"
        )));
    }
    if feather < 0.0 {
        return Err(CliError::Config(format!(
            "--ellipse '{spec}': feather={feather} must be >= 0.0"
        )));
    }
    Ok(ProtectedShape::RotatedEllipse {
        cx: vals[0],
        cy: vals[1],
        rx: vals[2],
        ry: vals[3],
        angle_rad: vals[4],
        feather_px: feather,
        normalized,
    })
}

/// Parse + validate every `--rect`/`--ellipse` spec into protected shapes (at most
/// [`FDIT_ROI_MAX_SHAPES`] total across both kinds).
pub fn parse_protected_shapes(
    rects: &[String],
    ellipses: &[String],
    normalized: bool,
) -> Result<Vec<ProtectedShape>, CliError> {
    let mut shapes = Vec::with_capacity(rects.len() + ellipses.len());
    for spec in rects {
        shapes.push(parse_rect_spec(spec, normalized)?);
    }
    for spec in ellipses {
        shapes.push(parse_ellipse_spec(spec, normalized)?);
    }
    if shapes.len() > FDIT_ROI_MAX_SHAPES {
        return Err(CliError::Config(format!(
            "{} protected shapes exceeds FDIT_ROI_MAX_SHAPES={FDIT_ROI_MAX_SHAPES}",
            shapes.len()
        )));
    }
    Ok(shapes)
}

/// Wave FD-W25h: native zero-Python V8 skin-blotch evening over an input image.
pub fn skin_blotch_v8(args: &SkinBlotchV8Args) -> Result<Value, CliError> {
    if !args.opacity.is_finite() || !(0.0..=1.0).contains(&args.opacity) {
        return Err(CliError::Config(format!(
            "--opacity={} must be finite and within [0.0, 1.0]",
            args.opacity
        )));
    }
    let (width, height, src) = load_rgb_f32(&args.input)?;
    let protect = match &args.protect_mask {
        Some(p) => Some(load_luma_plane_checked(p, width, height, "protect-mask")?),
        None => None,
    };
    let chain = match &args.chain_mask {
        Some(p) => Some(load_luma_plane_checked(p, width, height, "chain-mask")?),
        None => None,
    };
    let engine = probe_engine(args.lib_path.as_deref());
    engine.photo_color_optics().map_err(|e| {
        CliError::Config(format!(
            "skin-blotch-v8 requires the ferrite_dit photo/color/optics engine \
             (libferrite_dit.so / ferrite_dit.dll; pass --lib-path to override): {e}"
        ))
    })?;
    let cfg = skin_blotch_v8_config_for_preset(
        &engine,
        skin_preset_of(args.preset),
        args.opacity,
        args.linear,
    )
    .map_err(|e| CliError::Config(format!("skin-blotch-v8: {e}")))?;
    let start = Instant::now();
    let dst = apply_skin_blotch_v8_rgb_f32(
        &engine,
        &src,
        width as usize,
        height as usize,
        protect.as_deref(),
        chain.as_deref(),
        &cfg,
    )
    .map_err(|e| CliError::Http {
        status: 503,
        message: format!("skin-blotch-v8: {e}"),
    })?;
    save_rgb_f32(&args.out, width, height, &dst)?;
    Ok(json!({
        "message": format!(
            "skin blotch v8 applied ({}x{}, preset {}, opacity {})",
            width, height, skin_preset_name(args.preset), args.opacity
        ),
        "width": width,
        "height": height,
        "preset": skin_preset_name(args.preset),
        "opacity": args.opacity,
        "linear": args.linear,
        "protect_mask": args.protect_mask.as_ref().map(|p| p.display().to_string()),
        "chain_mask": args.chain_mask.as_ref().map(|p| p.display().to_string()),
        "elapsed_ms": start.elapsed().as_millis(),
        "output": args.out.display().to_string(),
    }))
}

/// Wave FD-W25h: native zero-Python 0-ULP post-composite chain & multi-ROI restore.
pub fn roi_chain_lock(args: &RoiChainLockArgs) -> Result<Value, CliError> {
    let shapes = parse_protected_shapes(&args.rect, &args.ellipse, args.normalized)?;
    if !args.chain_threshold.is_finite() {
        return Err(CliError::Config(format!(
            "--chain-threshold={} must be finite",
            args.chain_threshold
        )));
    }
    let (width, height, composited) = load_rgb_u8(&args.composited)?;
    let (ow, oh, orig) = load_rgb_u8(&args.orig)?;
    if ow != width || oh != height {
        return Err(CliError::Config(format!(
            "--orig {} is {ow}x{oh} but --composited {} is {width}x{height}",
            args.orig.display(),
            args.composited.display()
        )));
    }
    let chain = match &args.chain_mask {
        Some(p) => Some(load_luma_plane_checked(p, width, height, "chain-mask")?),
        None => None,
    };
    let engine = probe_engine(args.lib_path.as_deref());
    engine.photo_color_optics().map_err(|e| {
        CliError::Config(format!(
            "roi-chain-lock requires the ferrite_dit photo/color/optics engine \
             (libferrite_dit.so / ferrite_dit.dll; pass --lib-path to override): {e}"
        ))
    })?;
    let start = Instant::now();
    let dst = restore_roi_chain_lock_u8(
        &engine,
        &composited,
        &orig,
        width as usize,
        height as usize,
        chain.as_deref(),
        args.chain_threshold,
        &shapes,
    )
    .map_err(|e| CliError::Http {
        status: 503,
        message: format!("roi-chain-lock: {e}"),
    })?;
    save_rgb_u8(&args.out, width, height, &dst)?;
    Ok(json!({
        "message": format!(
            "roi chain lock restored ({}x{}, {} shapes, threshold {})",
            width, height, shapes.len(), args.chain_threshold
        ),
        "width": width,
        "height": height,
        "num_shapes": shapes.len(),
        "normalized": args.normalized,
        "chain_threshold": args.chain_threshold,
        "chain_mask": args.chain_mask.as_ref().map(|p| p.display().to_string()),
        "elapsed_ms": start.elapsed().as_millis(),
        "output": args.out.display().to_string(),
    }))
}

/// Map the CLI `--preset` string onto the core [`LensMatchPreset`] (aliases included).
pub fn lens_preset_of(name: &str) -> Result<LensMatchPreset, CliError> {
    match name.trim().to_ascii_lowercase().as_str() {
        "off" => Ok(LensMatchPreset::Off),
        "wide-13to27" | "pro" => Ok(LensMatchPreset::Wide13To27Pro),
        "subtle" | "natural" => Ok(LensMatchPreset::SubtleNatural),
        other => Err(CliError::Config(format!(
            "unknown lens-match preset '{other}' (expected one of: off, \
             wide-13to27 [alias pro], subtle [alias natural])"
        ))),
    }
}

/// Canonical receipt name for a resolved lens-match preset.
pub fn lens_preset_name(preset: LensMatchPreset) -> &'static str {
    match preset {
        LensMatchPreset::Off => "off",
        LensMatchPreset::Wide13To27Pro => "wide-13to27",
        LensMatchPreset::SubtleNatural => "subtle",
    }
}

/// Wave FD-W25n: native zero-Python 4-stage optical lens match over an input image.
pub fn lens_match(args: &LensMatchArgs) -> Result<Value, CliError> {
    if !args.opacity.is_finite() || !(0.0..=1.0).contains(&args.opacity) {
        return Err(CliError::Config(format!(
            "--opacity={} must be finite and within [0.0, 1.0]",
            args.opacity
        )));
    }
    let preset = lens_preset_of(&args.preset)?;
    if args.dry_run {
        // Validate args + build the config offline (CPU mirror fallback when the shared library
        // is absent); never load the image, never acquire CUDA, never write output.
        let engine = probe_engine(args.lib_path.as_deref());
        let cfg = lens_match_config_for_preset(&engine, preset, args.opacity, args.linear)
            .map_err(|e| CliError::Config(format!("lens-match: {e}")))?;
        return Ok(json!({
            "message": format!(
                "lens-match dry run OK (preset {}, opacity {})",
                lens_preset_name(preset), args.opacity
            ),
            "dry_run": true,
            "preset": lens_preset_name(preset),
            "opacity": args.opacity,
            "linear": args.linear,
            "input": args.input.display().to_string(),
            "output": args.out.display().to_string(),
            "config": {
                "deveil_strength": cfg.deveil_strength,
                "subtractive_chroma": cfg.subtractive_chroma,
                "subtractive_density": cfg.subtractive_density,
                "mtf_micro_contrast": cfg.mtf_micro_contrast,
                "opacity": cfg.opacity,
                "input_is_linear": cfg.input_is_linear,
            },
        }));
    }
    let (width, height, src) = load_rgb_f32(&args.input)?;
    let engine = probe_engine(args.lib_path.as_deref());
    engine.photo_color_optics().map_err(|e| {
        CliError::Config(format!(
            "lens-match requires the ferrite_dit photo/color/optics engine \
             (libferrite_dit.so / ferrite_dit.dll; pass --lib-path to override): {e}"
        ))
    })?;
    let cfg = lens_match_config_for_preset(&engine, preset, args.opacity, args.linear)
        .map_err(|e| CliError::Config(format!("lens-match: {e}")))?;
    let start = Instant::now();
    let dst = apply_lens_match_rgb_f32(&engine, &src, width as usize, height as usize, &cfg)
        .map_err(|e| CliError::Http {
            status: 503,
            message: format!("lens-match: {e}"),
        })?;
    save_rgb_f32(&args.out, width, height, &dst)?;
    Ok(json!({
        "message": format!(
            "lens match applied ({}x{}, preset {}, opacity {})",
            width, height, lens_preset_name(preset), args.opacity
        ),
        "width": width,
        "height": height,
        "preset": lens_preset_name(preset),
        "opacity": args.opacity,
        "linear": args.linear,
        "elapsed_ms": start.elapsed().as_millis(),
        "output": args.out.display().to_string(),
    }))
}

/// Wave FD-W24c: native zero-Python Qwen-Image-2.1 E2E pipeline run.
pub fn qwen21_run(args: &Qwen21RunArgs) -> Result<Value, CliError> {
    validate_qwen21_run_args(args)?;
    let engine = probe_engine(args.lib_path.as_deref());
    engine.qwen21_stack().map_err(|e| {
        CliError::Config(format!(
            "qwen21-run requires the FD-Q21 stack (libferrite_dit.so / ferrite_dit.dll; \
             pass --lib-path to override): {e}"
        ))
    })?;
    engine.qwen21_tokenizer().map_err(|e| {
        CliError::Config(format!(
            "qwen21-run requires the FD-Q21 tokenizer symbols (libferrite_dit.so / \
             ferrite_dit.dll; pass --lib-path to override): {e}"
        ))
    })?;
    // Load every --ref image up front so the borrow lists below stay valid.
    let loaded: Vec<(u32, u32, Vec<f32>)> = args
        .refs
        .iter()
        .map(|p| load_rgb_f32(p))
        .collect::<Result<Vec<_>, _>>()?;
    let refs: Vec<Qwen21RefImage<'_>> = loaded
        .iter()
        .map(|(w, h, d)| Qwen21RefImage {
            rgb_hwc_f32: d,
            width: *w,
            height: *h,
        })
        .collect();
    let paths = Qwen21ModelPaths {
        dit: args.dit.clone(),
        te: args.te.clone(),
        vae: args.vae.clone(),
        lora: args.lora.clone(),
        fun_ctrl: args.fun_ctrl.clone(),
        tokenizer_dir: args.tokenizer_dir.clone(),
    };
    let params = Qwen21RunParams {
        width: args.width,
        height: args.height,
        num_steps: args.steps,
        out_channels: 3,
        cfg_scale: args.cfg_scale,
        shift: args.shift,
        lora_strength: args.lora_strength,
        ctrl_strength: args.ctrl_strength,
        seed: args.seed,
        use_prefix_cache: false,
        vae_tile_size_px: 0,
        is_turbo: !args.base,
    };
    let start = Instant::now();
    let dst = run_qwen21_pipeline_rgb_f32(
        &engine,
        &paths,
        &params,
        &args.prompt,
        args.uncond.as_deref(),
        &refs,
        None,
    )
    .map_err(|e| CliError::Http {
        status: 503,
        message: format!("qwen21 pipeline: {e}"),
    })?;
    save_rgb_f32(&args.output, args.width, args.height, &dst)?;
    Ok(json!({
        "width": args.width,
        "height": args.height,
        "steps": args.steps,
        "seed": args.seed,
        "is_turbo": !args.base,
        "num_refs": refs.len(),
        "elapsed_ms": start.elapsed().as_millis(),
        "output": args.output.display().to_string(),
    }))
}

// ---------------------------------------------------------------------------
// Wave FD-W24d: zero-Python `ferrite qwen21-batch` manifest-driven batch runner.
// ---------------------------------------------------------------------------

fn default_qb_width() -> u32 {
    1024
}
fn default_qb_height() -> u32 {
    1024
}
fn default_qb_steps() -> i32 {
    8
}
fn default_qb_cfg_scale() -> f32 {
    1.0
}
fn default_qb_shift() -> f32 {
    3.0
}
fn default_qb_lora_strength() -> f32 {
    0.80
}
fn default_qb_ctrl_strength() -> f32 {
    1.0
}
fn default_qb_seed() -> u64 {
    42
}

/// One job inside a `ferrite qwen21-batch` manifest. Defaults mirror [`Qwen21RunArgs`].
#[derive(Debug, Deserialize)]
pub struct Qwen21BatchManifestItem {
    /// UTF-8 prompt text (required).
    pub prompt: String,
    /// Output image path (required; PNG by extension unless `.jpg`/`.jpeg`).
    pub output: std::path::PathBuf,
    /// Negative/unconditional prompt (required when `cfg_scale > 1.001`).
    #[serde(default)]
    pub uncond: Option<String>,
    /// Edit reference image paths (maximum 4).
    #[serde(default)]
    pub refs: Vec<std::path::PathBuf>,
    /// Output width in pixels (multiple of 16).
    #[serde(default = "default_qb_width")]
    pub width: u32,
    /// Output height in pixels (multiple of 16).
    #[serde(default = "default_qb_height")]
    pub height: u32,
    /// Denoising steps in `[1, 100]`.
    #[serde(default = "default_qb_steps")]
    pub steps: i32,
    /// Classifier-free guidance scale in `[1.0, 10.0]`.
    #[serde(default = "default_qb_cfg_scale")]
    pub cfg_scale: f32,
    /// FlowMatch shift (> 0).
    #[serde(default = "default_qb_shift")]
    pub shift: f32,
    /// LoRA strength scale in `[-2.0, 2.0]`.
    #[serde(default = "default_qb_lora_strength")]
    pub lora_strength: f32,
    /// FunControlNet residual strength in `[0.0, 2.0]`.
    #[serde(default = "default_qb_ctrl_strength")]
    pub ctrl_strength: f32,
    /// Deterministic seed.
    #[serde(default = "default_qb_seed")]
    pub seed: u64,
    /// Disable Turbo mode (`is_turbo = false`; default is Turbo).
    #[serde(default)]
    pub base: bool,
}

/// Parse + validate the JSON manifest text into clean job items with clear errors.
pub fn parse_qwen21_batch_manifest(text: &str) -> Result<Vec<Qwen21BatchManifestItem>, CliError> {
    let items: Vec<Qwen21BatchManifestItem> = serde_json::from_str(text)
        .map_err(|e| CliError::Config(format!("manifest JSON invalid: {e}")))?;
    validate_qwen21_batch_manifest(&items)?;
    Ok(items)
}

/// Pure validation for a parsed manifest: `1..=64` items, at most 4 refs per job and
/// non-zero `% 16 == 0` output dims (mirrors `validate_qwen21_run_args`).
pub fn validate_qwen21_batch_manifest(items: &[Qwen21BatchManifestItem]) -> Result<(), CliError> {
    if items.is_empty() || items.len() > 64 {
        return Err(CliError::Config(format!(
            "manifest must contain between 1 and 64 job objects (got {})",
            items.len()
        )));
    }
    for (i, item) in items.iter().enumerate() {
        if item.refs.len() > 4 {
            return Err(CliError::Config(format!(
                "job[{i}] supplies {} refs; maximum is 4",
                item.refs.len()
            )));
        }
        for (name, v) in [("width", item.width), ("height", item.height)] {
            if v == 0 || !v.is_multiple_of(16) {
                return Err(CliError::Config(format!(
                    "job[{i}]: {name}={v} must be a non-zero multiple of 16"
                )));
            }
        }
        if !(1..=100).contains(&item.steps) {
            return Err(CliError::Config(format!(
                "job[{i}]: steps={} must be within [1, 100]",
                item.steps
            )));
        }
    }
    Ok(())
}

/// Wave FD-W24d: native zero-Python Qwen-Image-2.1 zero-reload batch run over a JSON
/// manifest (ONE `run_qwen21_batch_rgb_f32` call — zero redundant model reloads).
pub fn qwen21_batch(args: &Qwen21BatchArgs) -> Result<Value, CliError> {
    let text = std::fs::read_to_string(&args.manifest)
        .map_err(|e| CliError::Io(format!("read manifest {}: {e}", args.manifest.display())))?;
    let items = parse_qwen21_batch_manifest(&text)?;

    let engine = probe_engine(args.lib_path.as_deref());
    engine.qwen21_stack().map_err(|e| {
        CliError::Config(format!(
            "qwen21-batch requires the FD-Q21 stack (libferrite_dit.so / ferrite_dit.dll; \
             pass --lib-path to override): {e}"
        ))
    })?;
    engine.qwen21_tokenizer().map_err(|e| {
        CliError::Config(format!(
            "qwen21-batch requires the FD-Q21 tokenizer symbols (libferrite_dit.so / \
             ferrite_dit.dll; pass --lib-path to override): {e}"
        ))
    })?;

    // Load every manifest reference image up front so all borrow lists stay valid.
    let mut loaded_all: Vec<Vec<(u32, u32, Vec<f32>)>> = Vec::with_capacity(items.len());
    for item in &items {
        let mut per_item = Vec::with_capacity(item.refs.len());
        for p in &item.refs {
            per_item.push(load_rgb_f32(p)?);
        }
        loaded_all.push(per_item);
    }
    let ref_views: Vec<Vec<Qwen21RefImage<'_>>> = loaded_all
        .iter()
        .map(|per| {
            per.iter()
                .map(|(w, h, d)| Qwen21RefImage {
                    rgb_hwc_f32: d,
                    width: *w,
                    height: *h,
                })
                .collect()
        })
        .collect();
    let jobs: Vec<Qwen21BatchJob<'_>> = items
        .iter()
        .zip(ref_views.iter())
        .map(|(item, refs)| Qwen21BatchJob {
            params: Qwen21RunParams {
                width: item.width,
                height: item.height,
                num_steps: item.steps,
                out_channels: 3,
                cfg_scale: item.cfg_scale,
                shift: item.shift,
                lora_strength: item.lora_strength,
                ctrl_strength: item.ctrl_strength,
                seed: item.seed,
                use_prefix_cache: false,
                vae_tile_size_px: 0,
                is_turbo: !item.base,
            },
            prompt_utf8: &item.prompt,
            uncond_opt: item.uncond.as_deref(),
            refs,
            ctrl_opt: None,
        })
        .collect();
    let paths = Qwen21ModelPaths {
        dit: args.dit.clone(),
        te: args.te.clone(),
        vae: args.vae.clone(),
        lora: args.lora.clone(),
        fun_ctrl: args.fun_ctrl.clone(),
        tokenizer_dir: args.tokenizer_dir.clone(),
    };
    let start = Instant::now();
    // ONE zero-reload batch call across ALL jobs (no per-item model reloads).
    let outs = run_qwen21_batch_rgb_f32(&engine, &paths, &jobs).map_err(|e| CliError::Http {
        status: 503,
        message: format!("qwen21 batch: {e}"),
    })?;
    if outs.len() != items.len() {
        return Err(CliError::Http {
            status: 503,
            message: format!(
                "qwen21 batch returned {} outputs for {} jobs",
                outs.len(),
                items.len()
            ),
        });
    }
    let mut outputs = Vec::with_capacity(items.len());
    for (item, out) in items.iter().zip(outs.iter()) {
        save_rgb_f32(&item.output, item.width, item.height, out)?;
        outputs.push(item.output.display().to_string());
    }
    Ok(json!({
        "num_items": items.len(),
        "elapsed_ms": start.elapsed().as_millis(),
        "outputs": outputs,
    }))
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
