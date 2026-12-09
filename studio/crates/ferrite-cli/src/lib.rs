//! `ferrite-cli` — unified dual-mode CLI for Ferrite-DiT.
//!
//! Two execution modes share one command surface:
//! * **Remote**: `--server <URL>` (+ optional `--api-key`) talks to a networked
//!   `ferrite-server` over HTTP/SSE.
//! * **Local**: no `--server` → in-process [`ferrite_studio_core::StudioService`].

#![deny(clippy::all)]

pub mod cli;
pub mod local;
pub mod remote;
pub mod url;

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::{Value, json};

use ferrite_studio_core::ServiceError;
use ferrite_studio_core::StudioService;
use ferrite_studio_core::pipeline::{Ben3MattingRequest, DepthBokehRequest, DepthEstimateRequest};
use ferrite_studio_core::recipe::{FerriteRecipe, StudioMode};

use crate::cli::{
    AlphaModeArg, Cli, ColorFixArg, Command, DepthCmd, EditArgs, EditModeArg, GenArgs,
    GuidanceModeArg, MattingCmd, SamplerArg, ScheduleArg, StepCacheArg,
};

/// CLI failure. Error strings never contain API keys or credentials.
#[derive(Debug)]
pub enum CliError {
    /// Bad configuration (invalid server URL, bad flag combination, ...).
    Config(String),
    /// Transport/HTTP failure carrying the parsed server `{error}` message.
    Http { status: u16, message: String },
    /// Filesystem / encoding failure.
    Io(String),
}

impl std::fmt::Display for CliError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Config(m) => write!(f, "config error: {m}"),
            Self::Http { status, message } if *status == 0 => write!(f, "{message}"),
            Self::Http { status, message } => write!(f, "HTTP {status}: {message}"),
            Self::Io(m) => write!(f, "io error: {m}"),
        }
    }
}

impl std::error::Error for CliError {}

impl From<std::io::Error> for CliError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e.to_string())
    }
}

/// Dispatch one parsed CLI invocation. Returns the command's metadata payload.
pub async fn run(cli: Cli) -> Result<Value, CliError> {
    let remote = match &cli.server {
        Some(url) => Some(remote::RemoteClient::new(url, cli.api_key.clone())?),
        None => None,
    };
    let value = match &cli.command {
        Command::Health => match &remote {
            Some(c) => c.health().await?,
            None => local::health(&*local_service(&cli)?),
        },
        Command::Models { cmd } => match (&remote, cmd) {
            (Some(c), cli::ModelsCmd::List) => c.list_models().await?,
            (Some(c), cli::ModelsCmd::Load { kind, path, id }) => {
                c.load_model(kind, path, id.as_deref()).await?
            }
            (Some(c), cli::ModelsCmd::Unload) => c.unload_models().await?,
            (None, cli::ModelsCmd::List) => local::list_models(&*local_service(&cli)?),
            (None, cli::ModelsCmd::Load { kind, path, id }) => {
                local::load_model(&*local_service(&cli)?, kind, path, id.as_deref())?
            }
            (None, cli::ModelsCmd::Unload) => local::unload_models(&*local_service(&cli)?),
        },
        Command::Generate(args) => dispatch_generate(&cli, &remote, args).await?,
        Command::Edit(args) => dispatch_edit(&cli, &remote, args).await?,
        Command::Upscale(args) => dispatch_upscale(&cli, &remote, args).await?,
        Command::Darkroom(args) => dispatch_darkroom(&cli, &remote, args).await?,
        Command::Depth { cmd } => dispatch_depth(&cli, &remote, cmd).await?,
        Command::Matting { cmd } => dispatch_matting(&cli, &remote, cmd).await?,
        Command::Lora { cmd } => match (&remote, cmd) {
            (Some(c), cli::LoraCmd::DryRun { path, scale, model }) => {
                c.lora_dry_run(path, *scale, model.as_deref()).await?
            }
            (
                Some(c),
                cli::LoraCmd::Fold {
                    path,
                    scale,
                    model,
                    out,
                },
            ) => {
                c.lora_fold(path, *scale, model.as_deref(), out.as_deref())
                    .await?
            }
            (None, cli::LoraCmd::DryRun { path, scale, model }) => {
                local::lora_dry_run(&*local_service(&cli)?, path, *scale, model.as_deref())
            }
            (
                None,
                cli::LoraCmd::Fold {
                    path,
                    scale,
                    model,
                    out,
                },
            ) => local::lora_fold(
                &*local_service(&cli)?,
                path,
                *scale,
                model.as_deref(),
                out.as_deref(),
            ),
        },
        // Wave FD-W24c: both commands are pure-local GPU runs against the probed C ABI
        // engine (no HTTP server involvement, even when `--server` is set).
        Command::OpticalSculpt(args) => local::optical_sculpt(args)?,
        Command::Qwen21Run(args) => local::qwen21_run(args)?,
        // Wave FD-W24d: zero-reload batch runner (pure-local GPU work).
        Command::Qwen21Batch(args) => local::qwen21_batch(args)?,
        // Wave FD-W25h: pure-local V8 skin blotch + ROI chain lock GPU runs; both reject --server.
        Command::SkinBlotchV8(args) => {
            if cli.server.is_some() {
                return Err(CliError::Config(
                    "skin-blotch-v8 is a pure-local GPU command; --server is not accepted".into(),
                ));
            }
            local::skin_blotch_v8(args)?
        }
        Command::RoiChainLock(args) => {
            if cli.server.is_some() {
                return Err(CliError::Config(
                    "roi-chain-lock is a pure-local GPU command; --server is not accepted".into(),
                ));
            }
            local::roi_chain_lock(args)?
        }
        // Wave FD-W25n: pure-local 4-stage optical lens-match GPU run; rejects --server.
        Command::LensMatch(args) => {
            if cli.server.is_some() {
                return Err(CliError::Config(
                    "lens-match is a pure-local GPU command; --server is not accepted".into(),
                ));
            }
            local::lens_match(args)?
        }
        Command::Serve(args) => return local::serve(&cli, args).await,
    };
    emit(&value, cli.json);
    Ok(value)
}

/// Build the local [`StudioService`] wired from the global hardware flags.
fn local_service(cli: &Cli) -> Result<Arc<StudioService>, CliError> {
    local::build_service(
        cli.lib.as_deref(),
        &cli.models,
        cli.vae.as_deref(),
        cli.te.as_deref(),
        cli.tokenizer.as_deref(),
        cli.seedvr2_vae.as_deref(),
        cli.minimax_vae.as_deref(),
        cli.moge2.as_deref(),
    )
}

pub async fn dispatch_generate(
    cli: &Cli,
    remote: &Option<remote::RemoteClient>,
    args: &GenArgs,
) -> Result<Value, CliError> {
    let recipe = build_recipe(RecipeArgs {
        model: &args.model,
        prompt: &args.prompt,
        negative: &args.negative,
        seed: args.seed,
        width: args.width,
        height: args.height,
        steps: args.steps,
        cfg: args.cfg,
        sampler: args.sampler,
        schedule: args.schedule,
        guidance_mode: args.guidance_mode,
        cfg_zero_init_steps: args.cfg_zero_init_steps,
        apg_momentum: args.apg_momentum,
        fresca_scale_low: args.fresca_scale_low,
        fresca_scale_high: args.fresca_scale_high,
        step_cache: args.step_cache,
        step_cache_threshold: args.step_cache_threshold,
        step_cache_interval: args.step_cache_interval,
        step_cache_warmup: args.step_cache_warmup,
        detail_daemon: args.detail_daemon,
        edit_mode: None,
        alpha_mode: None,
        kv_load: args.kv_load.as_deref(),
        kv_save: args.kv_save.as_deref(),
        ref_images: &args.ref_images,
        optical_v4: args.optical_v4,
        vae_despike: args.vae_despike,
        color_fix: args.color_fix,
        mode: StudioMode::Create,
    });
    match remote {
        Some(c) => {
            let mut ref_shas = Vec::new();
            for p in &args.refs {
                let meta = c.upload_asset(p).await?;
                ref_shas.push(asset_sha(&meta)?);
            }
            let mask_sha = match &args.mask {
                Some(p) => Some(asset_sha(&c.upload_asset(p).await?)?),
                None => None,
            };
            let body =
                generate_job_body(recipe, ref_shas, mask_sha, args.zimage_vae_path.as_deref());
            run_remote_job(c, body, args.format, args.output.as_deref(), cli.json).await
        }
        None => {
            // Local mode reads ref/mask files straight off disk, so they belong in the
            // recipe as real paths (the remote server resolves them from asset SHAs).
            let svc = local_service(cli)?;
            // Wire `--zimage-vae-path` into the service's AuxPaths before generation.
            local::apply_zimage_vae(&svc, args.zimage_vae_path.as_deref());
            let mut local_recipe = recipe;
            push_local_refs(&mut local_recipe, &args.refs, args.mask.as_deref());
            local::generate(
                &svc,
                &local_recipe,
                args.format,
                args.output.as_deref(),
                cli.json,
            )
        }
    }
}

/// Build the `POST /v1/jobs` body for `generate`. Path overrides that are not recipe
/// fields ride alongside the recipe (Wave FD-W7c: `--zimage-vae-path`).
pub fn generate_job_body(
    recipe: Value,
    ref_shas: Vec<String>,
    mask_sha: Option<String>,
    zimage_vae_path: Option<&Path>,
) -> Value {
    let mut body = json!({
        "kind": "generate",
        "recipe": recipe,
        "ref_asset_sha256s": ref_shas,
        "mask_asset_sha256": mask_sha,
    });
    if let Some(p) = zimage_vae_path
        && let Some(obj) = body.as_object_mut()
    {
        obj.insert(
            "zimage_vae_path".to_string(),
            json!(p.display().to_string()),
        );
    }
    body
}

async fn dispatch_edit(
    cli: &Cli,
    remote: &Option<remote::RemoteClient>,
    args: &EditArgs,
) -> Result<Value, CliError> {
    let recipe = build_recipe(RecipeArgs {
        model: &args.model,
        prompt: &args.prompt,
        negative: "",
        seed: args.seed,
        width: args.width,
        height: args.height,
        steps: args.steps,
        cfg: args.cfg,
        sampler: args.sampler,
        schedule: args.schedule,
        guidance_mode: args.guidance_mode,
        cfg_zero_init_steps: args.cfg_zero_init_steps,
        apg_momentum: args.apg_momentum,
        fresca_scale_low: args.fresca_scale_low,
        fresca_scale_high: args.fresca_scale_high,
        step_cache: args.step_cache,
        step_cache_threshold: args.step_cache_threshold,
        step_cache_interval: args.step_cache_interval,
        step_cache_warmup: args.step_cache_warmup,
        detail_daemon: args.detail_daemon,
        edit_mode: args.edit_mode,
        alpha_mode: args.alpha_mode,
        kv_load: args.kv_load.as_deref(),
        kv_save: args.kv_save.as_deref(),
        ref_images: &args.ref_images,
        optical_v4: args.optical_v4,
        vae_despike: args.vae_despike,
        color_fix: args.color_fix,
        mode: StudioMode::EditRef,
    });
    match remote {
        Some(c) => {
            let input_sha = asset_sha(&c.upload_asset(&args.input).await?)?;
            let mask_sha = match &args.mask {
                Some(p) => Some(asset_sha(&c.upload_asset(p).await?)?),
                None => None,
            };
            let body = json!({
                "kind": "generate",
                "recipe": recipe,
                "ref_asset_sha256s": [input_sha],
                "mask_asset_sha256": mask_sha,
            });
            run_remote_job(c, body, args.format, args.output.as_deref(), cli.json).await
        }
        None => {
            // Client-local paths only ever go into the local recipe; the remote server
            // rebuilds `refs` from `ref_asset_sha256s` and would ENOENT on these paths.
            let mut local_recipe = recipe;
            push_local_refs(
                &mut local_recipe,
                std::slice::from_ref(&args.input),
                args.mask.as_deref(),
            );
            local::generate(
                &*local_service(cli)?,
                &local_recipe,
                args.format,
                args.output.as_deref(),
                cli.json,
            )
        }
    }
}

async fn dispatch_upscale(
    cli: &Cli,
    remote: &Option<remote::RemoteClient>,
    args: &cli::UpscaleArgs,
) -> Result<Value, CliError> {
    let (w, h) = image_dims(&args.input)?;
    let target_w = w.saturating_mul(args.scale.multiplier()).max(16);
    let target_h = h.saturating_mul(args.scale.multiplier()).max(16);
    match remote {
        Some(c) => {
            let input_sha = asset_sha(&c.upload_asset(&args.input).await?)?;
            let body = json!({
                "kind": "upscale",
                "request": {
                    "target_width": target_w,
                    "target_height": target_h,
                    "seed": args.seed,
                    "color_fix": args.color_fix.as_str(),
                },
                "input_asset_sha256": input_sha,
            });
            run_remote_job(c, body, cli::Format::Png, args.output.as_deref(), cli.json).await
        }
        None => local::upscale(
            &*local_service(cli)?,
            &args.input,
            args.scale,
            args.seed,
            args.color_fix.as_str(),
            args.output.as_deref(),
            cli.json,
        ),
    }
}

async fn dispatch_darkroom(
    cli: &Cli,
    remote: &Option<remote::RemoteClient>,
    args: &cli::DarkroomArgs,
) -> Result<Value, CliError> {
    let body = args.to_request_json();
    match remote {
        Some(c) => {
            if args.format == cli::DarkroomFormat::Exr {
                // Carry the requested grade into the export recipe: the server re-grades
                // the shot's raw linear RGB with `recipe.film_stock` + sliders.
                let mut recipe = default_recipe_value();
                if let (Some(obj), Some(src)) = (recipe.as_object_mut(), body.as_object()) {
                    for key in ["sliders", "film_stock", "pop_strength"] {
                        if let Some(v) = src.get(key) {
                            obj.insert(key.to_string(), v.clone());
                        }
                    }
                }
                let export = json!({
                    "format": "exr16",
                    "out_path": "ferrite-cli-darkroom.exr",
                    "recipe": recipe,
                    "shot_id": args.shot_id,
                    "download": true,
                });
                let bytes = c.export_download(export).await?;
                write_or_report(&bytes, args.output.as_deref())?;
                Ok(json!({ "ok": true, "format": "exr", "bytes": bytes.len() }))
            } else {
                let mut request = body;
                if let Some(obj) = request.as_object_mut()
                    && !obj.contains_key("film_stock")
                {
                    obj.insert("film_stock".to_string(), json!("agx_neutral"));
                }
                let render = json!({
                    "shot_id": args.shot_id,
                    "request": request,
                    "format": args.format.as_str(),
                });
                let bytes = c.darkroom_render(render).await?;
                write_or_report(&bytes, args.output.as_deref())?;
                Ok(json!({ "ok": true, "format": args.format.as_str(), "bytes": bytes.len() }))
            }
        }
        None => local::darkroom(
            &*local_service(cli)?,
            &args.shot_id,
            &body,
            args.format,
            args.output.as_deref(),
            cli.json,
        ),
    }
}

/// Submit a job, stream SSE progress (polling fallback), then resolve output bytes.
async fn run_remote_job(
    client: &remote::RemoteClient,
    body: Value,
    format: cli::Format,
    output: Option<&Path>,
    _json_mode: bool,
) -> Result<Value, CliError> {
    let rec = client.post_job(body).await?;
    let id = rec
        .get("id")
        .and_then(Value::as_str)
        .ok_or_else(|| CliError::Http {
            status: 0,
            message: "job response missing id".into(),
        })?
        .to_string();
    let final_rec = client.wait_job(&id).await?;
    let status = final_rec
        .get("status")
        .and_then(Value::as_str)
        .unwrap_or("unknown");
    if status != "completed" {
        let message = final_rec
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or("job did not complete")
            .to_string();
        return Err(CliError::Http {
            status: 500,
            message,
        });
    }
    let sha = final_rec.get("asset_sha256").and_then(Value::as_str);
    let shot_id = final_rec.get("shot_id").and_then(Value::as_str);
    let engine_mode = final_rec
        .get("result")
        .and_then(|r| r.get("engine_mode"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let bytes = match (sha, shot_id, format) {
        (Some(s), _, cli::Format::Png) => client.get_asset_bytes(s).await?,
        (None, None, _) => {
            // Job with no asset and no shot: nothing to export; skip writing a 0-byte file.
            return Ok(strip_null_asset_sha(final_rec));
        }
        (None, Some(_), _) if engine_mode == "offline" => {
            // Offline job with a shot but no asset: nothing to export; skip writing a 0-byte file.
            return Ok(strip_null_asset_sha(final_rec));
        }
        (_, _, fmt) => {
            let export_fmt = match fmt {
                cli::Format::Jpg => "jpg95",
                cli::Format::Exr => "exr16",
                cli::Format::Png => "png8",
            };
            let recipe_value = final_rec
                .get("result")
                .and_then(|r| r.get("recipe"))
                .cloned()
                .unwrap_or_else(default_recipe_value);
            let export = json!({
                "format": export_fmt,
                "out_path": "ferrite-cli-export.bin",
                "recipe": recipe_value,
                "shot_id": shot_id,
                "download": true,
            });
            client.export_download(export).await?
        }
    };
    write_or_report(&bytes, output)?;
    Ok(final_rec)
}

/// Append local filesystem ref/mask entries to a recipe (local mode only — remote
/// recipes must not carry client paths; the server resolves asset SHAs itself).
fn push_local_refs(recipe: &mut Value, refs: &[PathBuf], mask: Option<&Path>) {
    if refs.is_empty() && mask.is_none() {
        return;
    }
    let mut entries = Vec::new();
    for p in refs {
        entries.push(local_ref_entry(p, "input"));
    }
    if let Some(m) = mask {
        entries.push(local_ref_entry(m, "mask"));
    }
    if let Some(obj) = recipe.as_object_mut() {
        obj.insert("refs".to_string(), json!(entries));
    }
}

fn local_ref_entry(path: &Path, fallback_name: &str) -> Value {
    json!({
        "path": path.display().to_string(),
        "name": path.file_name().and_then(|n| n.to_str()).unwrap_or(fallback_name),
        "kind": "image",
        "weight": 1.0,
    })
}

fn asset_sha(meta: &Value) -> Result<String, CliError> {
    meta.get("sha256")
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| CliError::Http {
            status: 0,
            message: "asset response missing sha256".into(),
        })
}

/// Wave FD-W6b/W8/W9 flag bundle forwarded verbatim into the recipe JSON.
pub struct RecipeArgs<'a> {
    pub model: &'a str,
    pub prompt: &'a str,
    pub negative: &'a str,
    pub seed: u64,
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub cfg: f32,
    pub sampler: SamplerArg,
    pub schedule: ScheduleArg,
    pub guidance_mode: GuidanceModeArg,
    pub cfg_zero_init_steps: u32,
    pub apg_momentum: f32,
    pub fresca_scale_low: f32,
    pub fresca_scale_high: f32,
    pub step_cache: StepCacheArg,
    pub step_cache_threshold: f32,
    pub step_cache_interval: i32,
    pub step_cache_warmup: i32,
    pub detail_daemon: Option<f32>,
    pub edit_mode: Option<EditModeArg>,
    pub alpha_mode: Option<AlphaModeArg>,
    pub kv_load: Option<&'a Path>,
    pub kv_save: Option<&'a Path>,
    pub ref_images: &'a [PathBuf],
    pub optical_v4: bool,
    pub vae_despike: bool,
    pub color_fix: ColorFixArg,
    pub mode: StudioMode,
}

pub fn build_recipe(args: RecipeArgs) -> Value {
    let RecipeArgs {
        model,
        prompt,
        negative,
        seed,
        width,
        height,
        steps,
        cfg,
        sampler,
        schedule,
        guidance_mode,
        cfg_zero_init_steps,
        apg_momentum,
        fresca_scale_low,
        fresca_scale_high,
        step_cache,
        step_cache_threshold,
        step_cache_interval,
        step_cache_warmup,
        detail_daemon,
        edit_mode,
        alpha_mode,
        kv_load,
        kv_save,
        ref_images,
        optical_v4,
        vae_despike,
        color_fix,
        mode,
    } = args;
    let mut recipe = serde_json::to_value(FerriteRecipe {
        model: model.to_string(),
        prompt: prompt.to_string(),
        negative_prompt: negative.to_string(),
        seed,
        width,
        height,
        steps,
        mode,
        ..FerriteRecipe::default()
    })
    .unwrap_or_else(|_| json!({}));
    if let Some(obj) = recipe.as_object_mut() {
        let mut advanced = obj
            .get("advanced")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        advanced.insert("sampler".to_string(), json!(sampler.as_str()));
        advanced.insert("scheduler".to_string(), json!(schedule.as_str()));
        advanced.insert("guidance".to_string(), json!(guidance_mode.as_str()));
        advanced.insert(
            "cfg_zero_init_steps".to_string(),
            json!(cfg_zero_init_steps),
        );
        advanced.insert("apg_momentum".to_string(), json!(apg_momentum));
        advanced.insert("fresca_scale_low".to_string(), json!(fresca_scale_low));
        advanced.insert("fresca_scale_high".to_string(), json!(fresca_scale_high));
        advanced.insert("step_cache_mode".to_string(), json!(step_cache.as_str()));
        advanced.insert(
            "step_cache_threshold".to_string(),
            json!(step_cache_threshold),
        );
        advanced.insert(
            "step_cache_interval".to_string(),
            json!(step_cache_interval),
        );
        advanced.insert("step_cache_warmup".to_string(), json!(step_cache_warmup));
        if let Some(dd) = detail_daemon {
            advanced.insert("detail_daemon".to_string(), json!(dd));
        }
        advanced.insert("color_fix".to_string(), json!(color_fix.as_str()));
        // `--alpha-mode` maps onto the recipe's only alpha knob: `advanced.alpha_rgba`
        // (any explicit mode requests RGBA alpha handling; recipe.rs has no `alpha_mode` field).
        if alpha_mode.is_some() {
            advanced.insert("alpha_rgba".to_string(), json!(true));
        }
        obj.insert("advanced".to_string(), json!(advanced));
        obj.insert("cfg".to_string(), json!(cfg));
        obj.insert("optical_v4_apply".to_string(), json!(optical_v4));
        obj.insert("vae_despike".to_string(), json!(vae_despike));
        obj.insert(
            "ref_images".to_string(),
            json!(
                ref_images
                    .iter()
                    .map(|p| p.display().to_string())
                    .collect::<Vec<_>>()
            ),
        );
        if let Some(p) = kv_load {
            obj.insert(
                "kv_cache_load_path".to_string(),
                json!(p.display().to_string()),
            );
        }
        if let Some(p) = kv_save {
            obj.insert(
                "kv_cache_save_path".to_string(),
                json!(p.display().to_string()),
            );
        }
        if let Some(em) = edit_mode {
            obj.insert("edit_mode".to_string(), json!(em.as_str()));
        }
    }
    recipe
}

fn default_recipe_value() -> Value {
    serde_json::to_value(FerriteRecipe::default()).unwrap_or_else(|_| json!({}))
}

fn image_dims(path: &Path) -> Result<(u32, u32), CliError> {
    let reader = image::ImageReader::open(path)
        .map_err(|e| CliError::Io(format!("open {}: {e}", path.display())))?;
    let (w, h) = reader
        .into_dimensions()
        .map_err(|e| CliError::Io(format!("read dims {}: {e}", path.display())))?;
    Ok((w, h))
}

/// Write bytes to `-o` atomically (temp + rename); without `-o` just report the size.
/// Drop an explicit `asset_sha256: null` so "no asset" reads as absent, not null.
fn strip_null_asset_sha(mut rec: Value) -> Value {
    if rec.get("asset_sha256") == Some(&Value::Null)
        && let Some(obj) = rec.as_object_mut()
    {
        obj.remove("asset_sha256");
    }
    rec
}

fn write_or_report(bytes: &[u8], output: Option<&Path>) -> Result<(), CliError> {
    match output {
        Some(p) => atomic_write(p, bytes),
        None => {
            eprintln!("{} bytes produced (no --output given)", bytes.len());
            Ok(())
        }
    }
}

/// Atomic write: create a unique temp file next to the target, flush, then rename.
pub fn atomic_write(path: &Path, bytes: &[u8]) -> Result<(), CliError> {
    let tmp = unique_tmp_path(path);
    let result = (|| -> Result<(), CliError> {
        // `create_new` refuses to clobber an existing file at the temp path (e.g. a
        // pre-planted symlink), so the write can never be redirected outside the target.
        let mut f = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)?;
        f.write_all(bytes)?;
        f.flush()?;
        drop(f);
        fs::rename(&tmp, path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

fn unique_tmp_path(path: &Path) -> PathBuf {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let pid = std::process::id();
    // PID alone collides within one process (repeated writes); add a monotonic counter.
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("ferrite-out");
    path.with_file_name(format!(".{name}.tmp-{pid}-{seq}"))
}

/// Wave FD-W10c2: MoGe-2 depth estimate / physical optical bokeh over either execution mode.
pub async fn dispatch_depth(
    cli: &Cli,
    remote: &Option<remote::RemoteClient>,
    cmd: &DepthCmd,
) -> Result<Value, CliError> {
    match cmd {
        DepthCmd::Estimate(args) => match remote {
            Some(c) => {
                let meta = c.upload_asset(&args.input).await?;
                let sha = asset_sha(&meta)?;
                let body = json!({
                    "image_sha256": sha,
                    "want_normal_png": args.normal,
                    "want_mask_png": args.mask,
                });
                let mut value =
                    post_server_json(c.base(), cli.api_key.as_deref(), "/v1/depth/estimate", body)
                        .await?;
                write_preview_output(&value, args.output.as_deref())?;
                if let Some(p) = &args.output {
                    value["output"] = json!(p.display().to_string());
                }
                Ok(value)
            }
            None => {
                let service = local_service(cli)?;
                let bytes = fs::read(&args.input)
                    .map_err(|e| CliError::Io(format!("read {}: {e}", args.input.display())))?;
                let req = DepthEstimateRequest {
                    input_bytes: bytes,
                    want_normal_png: args.normal,
                    want_mask_png: args.mask,
                };
                let resp = service
                    .depth_estimate(&req)
                    .map_err(map_depth_service_error)?;
                let mut out = json!({
                    "ok": true,
                    "kind": "depth_estimate",
                    "tag": "moge2",
                    "width": resp.width,
                    "height": resp.height,
                    "elapsed_ms": resp.elapsed_ms,
                    "min_depth_m": resp.min_depth_m,
                    "max_depth_m": resp.max_depth_m,
                    "median_depth_m": resp.median_depth_m,
                });
                if let Some(p) = &args.output {
                    use base64::Engine;
                    let png = base64::engine::general_purpose::STANDARD
                        .decode(resp.preview_png_b64.trim())
                        .map_err(|e| CliError::Io(format!("base64 preview decode: {e}")))?;
                    atomic_write(p, &png)?;
                    out["output"] = json!(p.display().to_string());
                }
                Ok(out)
            }
        },
        DepthCmd::Bokeh(args) => match remote {
            Some(c) => {
                let meta = c.upload_asset(&args.input).await?;
                let sha = asset_sha(&meta)?;
                let body = json!({
                    "image_sha256": sha,
                    "focus_depth": args.focus_depth,
                    "aperture_radius_px": args.aperture_radius_px,
                    "near_scale": args.near_scale,
                    "far_scale": args.far_scale,
                    "blades": args.blades,
                    "highlight_gain": args.highlight_gain,
                    "highlight_thresh": args.highlight_thresh,
                });
                let mut value =
                    post_server_json(c.base(), cli.api_key.as_deref(), "/v1/depth/bokeh", body)
                        .await?;
                write_preview_output(&value, args.output.as_deref())?;
                if let Some(p) = &args.output {
                    value["output"] = json!(p.display().to_string());
                }
                Ok(value)
            }
            None => {
                let service = local_service(cli)?;
                let bytes = fs::read(&args.input)
                    .map_err(|e| CliError::Io(format!("read {}: {e}", args.input.display())))?;
                // Unset knobs fall back to the same physical defaults the server applies.
                let req = DepthBokehRequest {
                    input_bytes: bytes,
                    depth_f32: None,
                    focus_depth: args.focus_depth.unwrap_or(2.0),
                    aperture_radius_px: args.aperture_radius_px.unwrap_or(18.0),
                    near_scale: args.near_scale.unwrap_or(18.0),
                    far_scale: args.far_scale.unwrap_or(24.0),
                    blades: args.blades.unwrap_or(6),
                    highlight_gain: args.highlight_gain.unwrap_or(1.5),
                    highlight_thresh: args.highlight_thresh.unwrap_or(0.8),
                    cats_eye: true,
                    input_is_srgb: true,
                    output_as_srgb: true,
                };
                let resp = service.depth_bokeh(&req).map_err(map_depth_service_error)?;
                let mut out = json!({
                    "ok": true,
                    "kind": "depth_bokeh",
                    "tag": "bokeh",
                    "shot_id": resp.shot_id,
                    "width": resp.width,
                    "height": resp.height,
                    "elapsed_ms": resp.elapsed_ms,
                });
                if let Some(p) = &args.output {
                    use base64::Engine;
                    let png = base64::engine::general_purpose::STANDARD
                        .decode(resp.preview_png_b64.trim())
                        .map_err(|e| CliError::Io(format!("base64 preview decode: {e}")))?;
                    atomic_write(p, &png)?;
                    out["output"] = json!(p.display().to_string());
                }
                Ok(out)
            }
        },
    }
}

/// Wave FD-W11d: PramaLLC/BEN3 foreground matting over either execution mode.
pub async fn dispatch_matting(
    cli: &Cli,
    remote: &Option<remote::RemoteClient>,
    cmd: &MattingCmd,
) -> Result<Value, CliError> {
    match cmd {
        MattingCmd::Ben3(args) => match remote {
            Some(c) => {
                let meta = c.upload_asset(&args.input).await?;
                let sha = asset_sha(&meta)?;
                let body = json!({
                    "image_sha256": sha,
                    "model_path": args.model_path.as_ref().map(|p| p.display().to_string()),
                    "refine_guided": args.refine_guided,
                    "estimate_fg_ml": args.estimate_fg_ml,
                    "output_rgba_png": args.output_rgba.is_some(),
                });
                let mut value =
                    post_server_json(c.base(), cli.api_key.as_deref(), "/v1/matting/ben3", body)
                        .await?;
                write_b64_field_output(&value, "alpha_png_b64", args.output_alpha.as_deref())?;
                write_b64_field_output(&value, "rgba_png_b64", args.output_rgba.as_deref())?;
                if let Some(p) = &args.output_alpha {
                    value["output_alpha"] = json!(p.display().to_string());
                }
                if let Some(p) = &args.output_rgba {
                    value["output_rgba"] = json!(p.display().to_string());
                }
                Ok(value)
            }
            None => {
                let service = local_service(cli)?;
                let bytes = fs::read(&args.input)
                    .map_err(|e| CliError::Io(format!("read {}: {e}", args.input.display())))?;
                let req = Ben3MattingRequest {
                    image_bytes: bytes,
                    model_path: args.model_path.as_ref().map(|p| p.display().to_string()),
                    refine_guided: args.refine_guided,
                    estimate_fg_ml: args.estimate_fg_ml,
                    output_rgba_png: args.output_rgba.is_some(),
                };
                // Shared ServiceError -> CLI mapping (same conventions as the depth modes).
                let resp = service.matting_ben3(req).map_err(map_depth_service_error)?;
                let mut out = json!({
                    "ok": true,
                    "kind": "matting_ben3",
                    "tag": "ben3",
                    "width": resp.width,
                    "height": resp.height,
                    "best_hypothesis": resp.best_hypothesis,
                    "fg_fraction": resp.fg_fraction,
                    "wall_ms": resp.wall_ms,
                });
                write_or_report(&resp.alpha_png_bytes, args.output_alpha.as_deref())?;
                if let Some(p) = &args.output_alpha {
                    out["output_alpha"] = json!(p.display().to_string());
                }
                match (args.output_rgba.as_deref(), resp.rgba_png_bytes.as_deref()) {
                    (Some(p), Some(rgba)) => {
                        atomic_write(p, rgba)?;
                        out["output_rgba"] = json!(p.display().to_string());
                    }
                    (Some(_), None) => {
                        return Err(CliError::Io(
                            "BEN3 response lacks RGBA cutout despite --output-rgba".into(),
                        ));
                    }
                    (None, _) => {}
                }
                Ok(out)
            }
        },
    }
}

/// Decode a server base64 PNG field (`key`) and atomically write it when `path` is set.
fn write_b64_field_output(value: &Value, key: &str, path: Option<&Path>) -> Result<(), CliError> {
    let Some(p) = path else {
        return Ok(());
    };
    let b64 = value
        .get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| CliError::Http {
            status: 500,
            message: format!("server response lacks {key}"),
        })?;
    use base64::Engine;
    let png = base64::engine::general_purpose::STANDARD
        .decode(b64.trim())
        .map_err(|e| CliError::Io(format!("base64 {key} decode: {e}")))?;
    atomic_write(p, &png)
}

/// Decode a server `preview_png_b64` payload and atomically write it when `--output` is set.
fn write_preview_output(value: &Value, output: Option<&Path>) -> Result<(), CliError> {
    let Some(p) = output else {
        return Ok(());
    };
    let b64 = value
        .get("preview_png_b64")
        .and_then(Value::as_str)
        .ok_or_else(|| CliError::Http {
            status: 500,
            message: "server response lacks preview_png_b64".into(),
        })?;
    use base64::Engine;
    let png = base64::engine::general_purpose::STANDARD
        .decode(b64.trim())
        .map_err(|e| CliError::Io(format!("base64 preview decode: {e}")))?;
    atomic_write(p, &png)
}

/// Map a depth-pipeline [`ServiceError`] onto CLI errors: client mistakes are config errors;
/// an offline engine / missing MoGe-2 checkpoint is an honest 503.
fn map_depth_service_error(e: ServiceError) -> CliError {
    match e {
        ServiceError::InvalidRequest(m) => CliError::Config(m),
        ServiceError::Engine(m) | ServiceError::MissingAsset(m) => CliError::Http {
            status: 503,
            message: m,
        },
        other => CliError::Http {
            status: 500,
            message: other.to_string(),
        },
    }
}

/// POST JSON to a ferrite-server path (bearer key attached only; never logged).
async fn post_server_json(
    base: &str,
    api_key: Option<&str>,
    path: &str,
    body: Value,
) -> Result<Value, CliError> {
    let http = reqwest::Client::builder()
        // Never follow redirects: a 3xx could bounce the validated origin (and the Bearer key).
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .map_err(|e| CliError::Config(format!("http client: {e}")))?;
    let mut builder = http.post(format!("{base}{path}")).json(&body);
    if let Some(key) = api_key {
        builder = builder.bearer_auth(key);
    }
    let resp = builder.send().await.map_err(|e| CliError::Http {
        status: 0,
        message: format!("POST {path} failed: {e}"),
    })?;
    let status = resp.status().as_u16();
    let bytes = resp.bytes().await.unwrap_or_default();
    if !(200..300).contains(&status) {
        let message = serde_json::from_slice::<Value>(&bytes)
            .ok()
            .and_then(|v| v.get("error").and_then(Value::as_str).map(str::to_string))
            .unwrap_or_else(|| format!("HTTP {status}"));
        return Err(CliError::Http { status, message });
    }
    serde_json::from_slice::<Value>(&bytes).map_err(|e| CliError::Http {
        status: 0,
        message: format!("decode JSON from {path}: {e}"),
    })
}

/// stdout emission: pretty JSON with `--json`, a one-line summary otherwise.
fn emit(value: &Value, json_mode: bool) {
    if json_mode {
        println!(
            "{}",
            serde_json::to_string_pretty(value).unwrap_or_else(|_| value.to_string())
        );
        return;
    }
    let summary = value
        .get("message")
        .or_else(|| value.get("status"))
        .or_else(|| value.get("ok"))
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| value.to_string());
    println!("{summary}");
}

#[cfg(test)]
mod tests {
    use super::*;

    use clap::Parser;

    fn parse(argv: &[&str]) -> Result<Cli, clap::Error> {
        Cli::try_parse_from(argv)
    }

    #[test]
    fn optical_sculpt_defaults_to_preset_d2() {
        let cli = parse(&[
            "ferrite",
            "optical-sculpt",
            "--input",
            "in.png",
            "--output",
            "out.png",
        ])
        .expect("optical-sculpt parses with defaults");
        match cli.command {
            Command::OpticalSculpt(args) => {
                assert_eq!(args.input, PathBuf::from("in.png"));
                assert_eq!(args.output, PathBuf::from("out.png"));
                assert_eq!(args.preset, cli::OpticalSculptPresetArg::D2);
                assert_eq!(args.opacity, 1.0);
                assert_eq!(args.lib_path, None);
            }
            other => panic!("expected OpticalSculpt, got {other:?}"),
        }
    }

    #[test]
    fn optical_sculpt_parses_preset_and_opacity() {
        let cli = parse(&[
            "ferrite",
            "optical-sculpt",
            "--input",
            "in.jpg",
            "--output",
            "out.jpg",
            "--preset",
            "d3",
            "--opacity",
            "0.85",
            "--lib-path",
            "/tmp/libferrite_dit.so",
        ])
        .expect("optical-sculpt parses with explicit preset/opacity");
        match cli.command {
            Command::OpticalSculpt(args) => {
                assert_eq!(args.preset, cli::OpticalSculptPresetArg::D3);
                assert!((args.opacity - 0.85).abs() < f32::EPSILON);
                assert_eq!(args.lib_path, Some(PathBuf::from("/tmp/libferrite_dit.so")));
            }
            other => panic!("expected OpticalSculpt, got {other:?}"),
        }
    }

    fn qwen21_run_args(extra: &[&str]) -> Qwen21RunArgsBase {
        let mut argv = vec![
            "ferrite",
            "qwen21-run",
            "--prompt",
            "a red fox",
            "--output",
            "out.png",
            "--dit",
            "dit.safetensors",
            "--te",
            "te.safetensors",
            "--vae",
            "vae.safetensors",
            "--tokenizer-dir",
            "tokdir",
        ];
        argv.extend_from_slice(extra);
        let cli = parse(&argv).expect("qwen21-run parses");
        match cli.command {
            Command::Qwen21Run(args) => args,
            other => panic!("expected Qwen21Run, got {other:?}"),
        }
    }

    /// Alias so the test above can name the parsed payload without importing twice.
    type Qwen21RunArgsBase = cli::Qwen21RunArgs;

    #[test]
    fn qwen21_run_parses_full_flag_set() {
        let args = qwen21_run_args(&[
            "--ref",
            "r1.png",
            "--ref",
            "r2.png",
            "--base",
            "--seed",
            "777",
            "--cfg-scale",
            "2.0",
            "--uncond",
            "blurry background",
        ]);
        assert_eq!(args.prompt, "a red fox");
        assert_eq!(args.uncond.as_deref(), Some("blurry background"));
        assert_eq!(args.refs.len(), 2);
        assert_eq!(args.refs[0], PathBuf::from("r1.png"));
        assert_eq!(args.refs[1], PathBuf::from("r2.png"));
        assert!(args.base);
        assert_eq!(args.seed, 777);
        assert!((args.cfg_scale - 2.0).abs() < f32::EPSILON);
        // Defaults untouched by the explicit flags.
        assert_eq!(args.width, 1024);
        assert_eq!(args.height, 1024);
        assert_eq!(args.steps, 8);
        assert!((args.shift - 3.0).abs() < f32::EPSILON);
        assert!((args.lora_strength - 0.80).abs() < f32::EPSILON);
        assert!((args.ctrl_strength - 1.0).abs() < f32::EPSILON);
        assert_eq!(args.lora, None);
        assert_eq!(args.fun_ctrl, None);
        assert_eq!(args.lib_path, None);
    }

    #[test]
    fn qwen21_run_defaults_to_turbo_without_base_flag() {
        let args = qwen21_run_args(&[]);
        assert!(!args.base);
    }

    #[test]
    fn qwen21_run_rejects_more_than_four_refs() {
        let err = local::validate_qwen21_run_args(&qwen21_run_args(&[
            "--ref", "a.png", "--ref", "b.png", "--ref", "c.png", "--ref", "d.png", "--ref",
            "e.png",
        ]))
        .expect_err("5 refs must be rejected");
        assert!(!err.to_string().is_empty());
    }

    #[test]
    fn qwen21_run_rejects_non_multiple_of_16_dims() {
        let err = local::validate_qwen21_run_args(&cli::Qwen21RunArgs {
            prompt: String::new(),
            uncond: None,
            output: PathBuf::from("out.png"),
            dit: PathBuf::from("dit.safetensors"),
            te: PathBuf::from("te.safetensors"),
            vae: PathBuf::from("vae.safetensors"),
            tokenizer_dir: PathBuf::from("tokdir"),
            lora: None,
            fun_ctrl: None,
            refs: Vec::new(),
            width: 1000,
            height: 1024,
            steps: 8,
            cfg_scale: 1.0,
            shift: 3.0,
            lora_strength: 0.8,
            ctrl_strength: 1.0,
            seed: 42,
            base: false,
            lib_path: None,
        })
        .expect_err("width 1000 is not a multiple of 16");
        assert!(!err.to_string().is_empty());
    }

    fn qwen21_batch_args(extra: &[&str]) -> cli::Qwen21BatchArgs {
        let mut argv = vec![
            "ferrite",
            "qwen21-batch",
            "--manifest",
            "manifest.json",
            "--dit",
            "dit.safetensors",
            "--te",
            "te.safetensors",
            "--vae",
            "vae.safetensors",
            "--tokenizer-dir",
            "tokdir",
        ];
        argv.extend_from_slice(extra);
        let cli = parse(&argv).expect("qwen21-batch parses");
        match cli.command {
            Command::Qwen21Batch(args) => args,
            other => panic!("expected Qwen21Batch, got {other:?}"),
        }
    }

    #[test]
    fn qwen21_batch_parses_required_flags() {
        let args = qwen21_batch_args(&[
            "--lora",
            "lora.safetensors",
            "--fun-ctrl",
            "ctrl.safetensors",
            "--lib-path",
            "/tmp/libferrite_dit.so",
        ]);
        assert_eq!(args.manifest, PathBuf::from("manifest.json"));
        assert_eq!(args.dit, PathBuf::from("dit.safetensors"));
        assert_eq!(args.te, PathBuf::from("te.safetensors"));
        assert_eq!(args.vae, PathBuf::from("vae.safetensors"));
        assert_eq!(args.tokenizer_dir, PathBuf::from("tokdir"));
        assert_eq!(args.lora, Some(PathBuf::from("lora.safetensors")));
        assert_eq!(args.fun_ctrl, Some(PathBuf::from("ctrl.safetensors")));
        assert_eq!(args.lib_path, Some(PathBuf::from("/tmp/libferrite_dit.so")));
    }

    #[test]
    fn qwen21_batch_manifest_defaults_and_overrides() {
        let text = r#"[
            {"prompt": "a red fox", "output": "out/a.png"},
            {"prompt": "b night city", "output": "out/b.png",
             "width": 512, "height": 768, "steps": 4, "cfg_scale": 2.0,
             "uncond": "blurry background", "seed": 7, "base": true,
             "refs": ["r1.png", "r2.png"]}
        ]"#;
        let items = local::parse_qwen21_batch_manifest(text).expect("valid manifest parses");
        assert_eq!(items.len(), 2);
        assert_eq!(items[0].prompt, "a red fox");
        assert_eq!(items[0].output, PathBuf::from("out/a.png"));
        assert_eq!(items[0].uncond, None);
        assert!(items[0].refs.is_empty());
        // Defaults mirror Qwen21RunArgs.
        assert_eq!(items[0].width, 1024);
        assert_eq!(items[0].height, 1024);
        assert_eq!(items[0].steps, 8);
        assert!((items[0].cfg_scale - 1.0).abs() < f32::EPSILON);
        assert!((items[0].shift - 3.0).abs() < f32::EPSILON);
        assert!((items[0].lora_strength - 0.80).abs() < f32::EPSILON);
        assert!((items[0].ctrl_strength - 1.0).abs() < f32::EPSILON);
        assert_eq!(items[0].seed, 42);
        assert!(!items[0].base);
        // Explicit overrides on item 2.
        assert_eq!(items[1].width, 512);
        assert_eq!(items[1].height, 768);
        assert_eq!(items[1].steps, 4);
        assert!((items[1].cfg_scale - 2.0).abs() < f32::EPSILON);
        assert_eq!(items[1].uncond.as_deref(), Some("blurry background"));
        assert_eq!(items[1].seed, 7);
        assert!(items[1].base);
        assert_eq!(items[1].refs.len(), 2);
    }

    #[test]
    fn qwen21_batch_manifest_rejects_empty_and_oversized() {
        let err =
            local::parse_qwen21_batch_manifest("[]").expect_err("empty manifest must be rejected");
        let msg = err.to_string();
        assert!(msg.contains("between 1 and 64"), "{msg}");

        let mut many = String::from("[");
        for i in 0..65 {
            if i > 0 {
                many.push(',');
            }
            many.push_str(r#"{"prompt": "p", "output": "o.png"}"#);
        }
        many.push(']');
        let err = local::parse_qwen21_batch_manifest(&many)
            .expect_err("65-item manifest must be rejected");
        let msg = err.to_string();
        assert!(msg.contains("between 1 and 64"), "{msg}");
    }

    #[test]
    fn qwen21_batch_manifest_rejects_five_refs() {
        let text = r#"[{"prompt": "p", "output": "o.png",
                        "refs": ["a.png", "b.png", "c.png", "d.png", "e.png"]}]"#;
        let err = local::parse_qwen21_batch_manifest(text).expect_err("5 refs must be rejected");
        let msg = err.to_string();
        assert!(msg.contains("maximum is 4"), "{msg}");
    }

    #[test]
    fn qwen21_batch_manifest_rejects_bad_dims() {
        let text = r#"[{"prompt": "p", "output": "o.png", "width": 1000}]"#;
        let err =
            local::parse_qwen21_batch_manifest(text).expect_err("width 1000 must be rejected");
        let msg = err.to_string();
        assert!(msg.contains("multiple of 16"), "{msg}");

        let text = r#"[{"prompt": "p", "output": "o.png", "height": 0}]"#;
        let err = local::parse_qwen21_batch_manifest(text).expect_err("height 0 must be rejected");
        assert!(!err.to_string().is_empty());
    }
}
