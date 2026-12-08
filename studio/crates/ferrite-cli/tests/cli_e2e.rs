//! End-to-end CLI tests: URL validation + ephemeral `ferrite-server` (open and API-key
//! protected) exercised through `ferrite_cli::run`, plus local-mode commands.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use base64::Engine;
use clap::Parser;
use serde_json::Value;

use ferrite_cli::cli::{
    AlphaModeArg, Cli, ColorFixArg, Command, DepthBokehArgs, DepthCmd, DepthEstimateArgs,
    EditModeArg, GenArgs, GuidanceModeArg, LoraCmd, MattingBen3Args, MattingCmd, ModelsCmd,
    SamplerArg, ScheduleArg, StepCacheArg, UpscaleArgs,
};
use ferrite_cli::{
    CliError, RecipeArgs, build_recipe, dispatch_generate, generate_job_body, run,
    url::validate_server_url,
};
use ferrite_server::assets::AssetStore;
use ferrite_server::{ServerConfig, ServerState, build_router};
use ferrite_studio_core::StudioService;
use ferrite_studio_core::recipe::{
    ColorFixMode, FerriteRecipe, GuidanceMode, SamplerKind, SchedulerKind, StepCacheMode,
    StudioMode,
};
use ferrite_studio_core::shot_store::StoredShot;

/// 1x1 transparent PNG (valid image bytes for uploads / output verification).
const TINY_PNG_B64: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==";

fn tiny_png() -> Vec<u8> {
    base64::engine::general_purpose::STANDARD
        .decode(TINY_PNG_B64)
        .expect("valid base64")
}

struct TempGuard(PathBuf);

static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl TempGuard {
    fn new(prefix: &str) -> Self {
        let seq = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "{prefix}-{}-{}-{seq}",
            std::process::id(),
            uuid_suffix()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }
}

impl Drop for TempGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn uuid_suffix() -> u128 {
    // Deterministic-ish unique suffix without pulling the uuid crate into dev-deps.
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0)
}

struct TestEnv {
    addr: SocketAddr,
    service: Arc<StudioService>,
    _assets: TempGuard,
}

impl TestEnv {
    async fn new(api_key: Option<&str>) -> Self {
        let assets_guard = TempGuard::new("ferrite-cli-test-assets");
        let service = Arc::new(StudioService::new_auto());
        let assets = Arc::new(
            AssetStore::new(assets_guard.0.clone(), 64 * 1024 * 1024).expect("asset store"),
        );
        let config = Arc::new(ServerConfig {
            bind: "127.0.0.1:0".parse().unwrap(),
            api_key: api_key.map(str::to_string),
            cors_origins: Vec::new(),
            serve_ui_dir: None,
            asset_dir: assets_guard.0.clone(),
            max_asset_bytes: 64 * 1024 * 1024,
            max_upload_bytes: 16 * 1024 * 1024,
        });
        let state = ServerState::new(service.clone(), assets, config);
        let app = build_router(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind ephemeral");
        let addr = listener.local_addr().expect("local addr");
        tokio::spawn(async move {
            axum::serve(listener, app).await.expect("serve");
        });
        Self {
            addr,
            service,
            _assets: assets_guard,
        }
    }

    fn url(&self) -> String {
        format!("http://{}", self.addr)
    }
}

fn cli(server: Option<String>, api_key: Option<String>, command: Command) -> Cli {
    Cli {
        server,
        api_key,
        json: false,
        lib: None,
        models: Vec::new(),
        vae: None,
        te: None,
        tokenizer: None,
        seedvr2_vae: None,
        minimax_vae: None,
        moge2: None,
        command,
    }
}

fn write_temp_file(name: &str, bytes: &[u8]) -> (TempGuard, PathBuf) {
    let dir = TempGuard::new("ferrite-cli-io");
    let path = dir.0.join(name);
    std::fs::write(&path, bytes).expect("write temp file");
    (dir, path)
}

// ---------------------------------------------------------------------------
// URL validation
// ---------------------------------------------------------------------------

#[test]
fn url_validation_accepts_http_and_strips_trailing_slash() {
    assert_eq!(
        validate_server_url("http://127.0.0.1:7865").expect("accept"),
        "http://127.0.0.1:7865"
    );
    assert_eq!(
        validate_server_url("https://example.com/").expect("accept"),
        "https://example.com"
    );
}

#[test]
fn url_validation_rejects_bad_urls() {
    for bad in [
        "ftp://127.0.0.1:7865",
        "http://user:pass@127.0.0.1:7865",
        "http://127.0.0.1:7865?q=1",
        "http://127.0.0.1:7865#frag",
        "not a url",
    ] {
        assert!(
            validate_server_url(bad).is_err(),
            "must reject {bad:?}: {:?}",
            validate_server_url(bad)
        );
    }
}

// ---------------------------------------------------------------------------
// Remote mode against an ephemeral server
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn remote_health_open_server() {
    let env = TestEnv::new(None).await;
    let value = run(cli(Some(env.url()), None, Command::Health))
        .await
        .expect("health ok");
    assert_eq!(value.get("status").and_then(Value::as_str), Some("ok"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn remote_api_key_required_and_never_leaked() {
    let env = TestEnv::new(Some("secret-key")).await;
    // Missing key -> 401 with parsed error message (protected endpoint).
    let err = run(cli(
        Some(env.url()),
        None,
        Command::Models {
            cmd: ModelsCmd::List,
        },
    ))
    .await
    .expect_err("missing key must fail");
    match &err {
        CliError::Http { status, message } => {
            assert_eq!(*status, 401);
            assert!(!message.is_empty());
        }
        other => panic!("unexpected error: {other}"),
    }
    assert!(
        !err.to_string().contains("secret-key"),
        "error must not leak the API key: {err}"
    );
    // Wrong key -> 401.
    let err = run(cli(
        Some(env.url()),
        Some("wrong".to_string()),
        Command::Models {
            cmd: ModelsCmd::List,
        },
    ))
    .await
    .expect_err("wrong key must fail");
    assert!(matches!(err, CliError::Http { status: 401, .. }), "{err}");
    // Correct key -> 200.
    let value = run(cli(
        Some(env.url()),
        Some("secret-key".to_string()),
        Command::Models {
            cmd: ModelsCmd::List,
        },
    ))
    .await
    .expect("correct key ok");
    assert!(value.is_array(), "models list returns an array: {value}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn remote_models_list_load_unload() {
    let env = TestEnv::new(None).await;
    let url = env.url();
    let listed = run(cli(
        Some(url.clone()),
        None,
        Command::Models {
            cmd: ModelsCmd::List,
        },
    ))
    .await
    .expect("models list");
    assert!(listed.is_array(), "models list is an array: {listed}");

    let (_dir, model_path) = write_temp_file("fake-model.safetensors", b"\x00");
    let loaded = run(cli(
        Some(url.clone()),
        None,
        Command::Models {
            cmd: ModelsCmd::Load {
                kind: "dit".to_string(),
                path: model_path.clone(),
                id: Some("test-model".to_string()),
            },
        },
    ))
    .await
    .expect("models load");
    assert_eq!(loaded.get("ok").and_then(Value::as_bool), Some(true));

    let unloaded = run(cli(
        Some(url),
        None,
        Command::Models {
            cmd: ModelsCmd::Unload,
        },
    ))
    .await
    .expect("models unload");
    assert_eq!(unloaded.get("ok").and_then(Value::as_bool), Some(true));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn remote_generate_with_ref_upload_and_output() {
    let env = TestEnv::new(None).await;
    let (_ref_dir, ref_path) = write_temp_file("ref.png", &tiny_png());
    let out_dir = TempGuard::new("ferrite-cli-out");
    let out_path = out_dir.0.join("gen.png");

    let value = run(cli(
        Some(env.url()),
        None,
        Command::Generate(GenArgs {
            prompt: "a ferrite test cat".to_string(),
            refs: vec![ref_path],
            output: Some(out_path.clone()),
            ..Default::default()
        }),
    ))
    .await
    .expect("generate job completes");

    assert_eq!(
        value.get("status").and_then(Value::as_str),
        Some("completed"),
        "job record: {value}"
    );
    // Offline engines produce no preview asset; GPU runs do. Verify whichever path ran.
    if out_path.exists() {
        let bytes = std::fs::read(&out_path).expect("read output");
        assert!(
            bytes.starts_with(&[0x89, b'P', b'N', b'G']),
            "output must be a PNG when written"
        );
    } else {
        assert!(
            value.get("asset_sha256").is_none(),
            "no output file implies no asset sha: {value}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn remote_upscale_with_input_upload() {
    let env = TestEnv::new(None).await;
    let (_in_dir, input_path) = write_temp_file("input.png", &tiny_png());
    let out_dir = TempGuard::new("ferrite-cli-upscale");
    let out_path = out_dir.0.join("up.png");

    let result = run(cli(
        Some(env.url()),
        None,
        Command::Upscale(UpscaleArgs {
            input: input_path,
            output: Some(out_path.clone()),
            ..Default::default()
        }),
    ))
    .await;

    match result {
        Ok(value) => {
            assert_eq!(
                value.get("status").and_then(Value::as_str),
                Some("completed")
            );
            if out_path.exists() {
                let bytes = std::fs::read(&out_path).expect("read upscale output");
                assert!(bytes.starts_with(&[0x89, b'P', b'N', b'G']));
            }
        }
        // Offline engines cannot run SeedVR2; the CLI must surface a clean server error.
        Err(err) => assert!(!err.to_string().is_empty(), "error message must be present"),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn remote_darkroom_binary_render() {
    let env = TestEnv::new(None).await;
    // Store a shot so darkroom has something to grade.
    let shot = StoredShot::new(
        "cli-shot",
        64,
        64,
        Some(vec![0.5f32; 64 * 64 * 3]),
        vec![128u8; 64 * 64 * 3],
        FerriteRecipe::default(),
        ferrite_studio_core::pipeline::now_unix_ms(),
    );
    env.service.store_shot(shot).expect("store shot");

    let out_dir = TempGuard::new("ferrite-cli-darkroom");
    let out_path = out_dir.0.join("graded.png");

    let result = run(cli(
        Some(env.url()),
        None,
        Command::Darkroom(ferrite_cli::cli::DarkroomArgs {
            shot_id: "cli-shot".to_string(),
            output: Some(out_path.clone()),
            ..Default::default()
        }),
    ))
    .await;

    match result {
        Ok(value) => {
            assert_eq!(value.get("ok").and_then(Value::as_bool), Some(true));
            let bytes = std::fs::read(&out_path).expect("read darkroom output");
            assert!(bytes.starts_with(&[0x89, b'P', b'N', b'G']));
        }
        // Offline engines report an honest 5xx for GPU darkroom grading.
        Err(err @ CliError::Http { status, .. }) => {
            assert!(status >= 500, "unexpected status: {err}");
            assert!(!err.to_string().is_empty());
        }
        Err(other) => panic!("unexpected error: {other}"),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn remote_lora_dry_run() {
    let env = TestEnv::new(None).await;
    let (_dir, lora_path) = write_temp_file("fake-lora.safetensors", b"\x01");
    let value = run(cli(
        Some(env.url()),
        None,
        Command::Lora {
            cmd: LoraCmd::DryRun {
                path: lora_path,
                scale: 1.0,
                model: None,
            },
        },
    ))
    .await
    .expect("lora dry-run responds");
    assert!(
        value.get("message").and_then(Value::as_str).is_some(),
        "dry-run response carries a message: {value}"
    );
}

// ---------------------------------------------------------------------------
// Local mode (no --server)
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn local_mode_health_models_generate() {
    let health = run(cli(None, None, Command::Health))
        .await
        .expect("local health");
    assert_eq!(health.get("status").and_then(Value::as_str), Some("ok"));

    let models = run(cli(
        None,
        None,
        Command::Models {
            cmd: ModelsCmd::List,
        },
    ))
    .await
    .expect("local models list");
    assert!(models.is_array());

    let generated = run(cli(
        None,
        None,
        Command::Generate(GenArgs {
            prompt: "local smoke".to_string(),
            ..Default::default()
        }),
    ))
    .await
    .expect("local generate");
    assert!(
        generated.get("id").and_then(Value::as_str).is_some(),
        "generate returns a shot id: {generated}"
    );
}

// ---------------------------------------------------------------------------
// Wave FD-W6d: new flag parsing + recipe wiring (CPU-only)
// ---------------------------------------------------------------------------

#[test]
fn gen_wave_flags_parse_and_defaults_preserved() {
    // Backward compat: the legacy invocation still parses with untouched defaults.
    let cli =
        Cli::try_parse_from(["ferrite", "generate", "--prompt", "legacy"]).expect("legacy parse");
    match cli.command {
        Command::Generate(g) => {
            assert_eq!(g.prompt, "legacy");
            assert_eq!(g.sampler.as_str(), "euler");
            assert_eq!(g.schedule.as_str(), "flux2");
            assert_eq!(g.guidance_mode.as_str(), "standard");
            assert_eq!(g.step_cache.as_str(), "none");
            assert_eq!(g.color_fix.as_str(), "lab");
            assert!(!g.optical_v4 && !g.vae_despike);
            assert!(g.kv_load.is_none() && g.kv_save.is_none());
            assert!(g.ref_images.is_empty() && g.detail_daemon.is_none());
        }
        other => panic!("expected Generate, got {other:?}"),
    }

    // Full Wave FD-W6b/W8/W9 flag surface parses cleanly.
    let cli = Cli::try_parse_from([
        "ferrite",
        "generate",
        "--prompt",
        "p",
        "--sampler",
        "heun_pp",
        "--schedule",
        "gits",
        "--guidance-mode",
        "apg",
        "--cfg-zero-init-steps",
        "3",
        "--apg-momentum",
        "0.5",
        "--fresca-scale-low",
        "0.8",
        "--fresca-scale-high",
        "1.2",
        "--step-cache",
        "taylorseer",
        "--step-cache-threshold",
        "0.1",
        "--step-cache-interval",
        "2",
        "--step-cache-warmup",
        "1",
        "--detail-daemon=-0.02",
        "--kv-load",
        "/tmp/a.fditkv",
        "--kv-save",
        "/tmp/b.fditkv",
        "--ref-image",
        "/tmp/r1.png",
        "--ref-image",
        "/tmp/r2.png",
        "--optical-v4",
        "--vae-despike",
        "--color-fix",
        "adain",
    ])
    .expect("wave flags parse");
    match cli.command {
        Command::Generate(g) => {
            assert_eq!(g.sampler.as_str(), "heun_pp");
            assert_eq!(g.schedule.as_str(), "gits");
            assert_eq!(g.guidance_mode.as_str(), "apg");
            assert_eq!(g.cfg_zero_init_steps, 3);
            assert_eq!(g.apg_momentum, 0.5);
            assert_eq!(g.fresca_scale_low, 0.8);
            assert_eq!(g.fresca_scale_high, 1.2);
            assert_eq!(g.step_cache.as_str(), "taylorseer");
            assert_eq!(g.step_cache_threshold, 0.1);
            assert_eq!(g.step_cache_interval, 2);
            assert_eq!(g.step_cache_warmup, 1);
            assert_eq!(g.detail_daemon, Some(-0.02));
            assert_eq!(g.kv_load.as_deref(), Some(Path::new("/tmp/a.fditkv")));
            assert_eq!(g.kv_save.as_deref(), Some(Path::new("/tmp/b.fditkv")));
            assert_eq!(g.ref_images.len(), 2);
            assert!(g.optical_v4 && g.vae_despike);
            assert_eq!(g.color_fix.as_str(), "adain");
        }
        other => panic!("expected Generate, got {other:?}"),
    }
}

#[test]
fn edit_and_upscale_wave_flags_parse() {
    let cli = Cli::try_parse_from([
        "ferrite",
        "edit",
        "--input",
        "/tmp/in.png",
        "--prompt",
        "p",
        "--mask",
        "/tmp/m.png",
        "--edit-mode",
        "eraser",
        "--alpha-mode",
        "premultiplied",
        "--guidance-mode",
        "fresca",
        "--step-cache",
        "magcache",
        "--schedule",
        "gits",
        "--sampler",
        "res_3s",
        "--optical-v4",
        "--vae-despike",
        "--color-fix",
        "wavelet",
    ])
    .expect("edit wave flags parse");
    match cli.command {
        Command::Edit(e) => {
            assert_eq!(e.edit_mode.unwrap().as_str(), "eraser");
            assert_eq!(e.alpha_mode.unwrap().as_str(), "premultiplied");
            assert_eq!(e.guidance_mode.as_str(), "fresca");
            assert_eq!(e.step_cache.as_str(), "magcache");
            assert_eq!(e.schedule.as_str(), "gits");
            assert_eq!(e.sampler.as_str(), "res_3s");
            assert!(e.optical_v4 && e.vae_despike);
            assert_eq!(e.color_fix.as_str(), "wavelet");
        }
        other => panic!("expected Edit, got {other:?}"),
    }

    // Upscale carries `--color-fix` only (routed through `upscale_seedvr2_opt` locally;
    // optical/despike knobs live on the generate/edit recipe surface).
    let cli = Cli::try_parse_from([
        "ferrite",
        "upscale",
        "--input",
        "/tmp/in.png",
        "--color-fix",
        "adain",
    ])
    .expect("upscale wave flags parse");
    match cli.command {
        Command::Upscale(u) => {
            assert_eq!(u.color_fix.as_str(), "adain");
        }
        other => panic!("expected Upscale, got {other:?}"),
    }
}

#[test]
fn build_recipe_wires_wave_flags_and_round_trips() {
    let refs = vec![PathBuf::from("/tmp/r1.png"), PathBuf::from("/tmp/r2.png")];
    let recipe = build_recipe(RecipeArgs {
        model: "klein-4b",
        prompt: "p",
        negative: "",
        seed: 7,
        width: 64,
        height: 64,
        steps: 8,
        cfg: 4.0,
        sampler: SamplerArg::HeunPp,
        schedule: ScheduleArg::Gits,
        guidance_mode: GuidanceModeArg::CfgZeroStar,
        cfg_zero_init_steps: 2,
        apg_momentum: 0.4,
        fresca_scale_low: 0.9,
        fresca_scale_high: 1.1,
        step_cache: StepCacheArg::Magcache,
        step_cache_threshold: 0.05,
        step_cache_interval: 3,
        step_cache_warmup: 1,
        detail_daemon: Some(-0.02),
        edit_mode: Some(EditModeArg::Inpaint),
        alpha_mode: Some(AlphaModeArg::Straight),
        kv_load: Some(Path::new("/tmp/a.fditkv")),
        kv_save: None,
        ref_images: &refs,
        optical_v4: true,
        vae_despike: true,
        color_fix: ColorFixArg::Adain,
        mode: StudioMode::Create,
    });
    let adv = recipe.get("advanced").expect("advanced block");
    assert_eq!(adv["sampler"], "heun_pp");
    assert_eq!(adv["scheduler"], "gits");
    assert_eq!(adv["guidance"], "cfg_zero_star");
    assert_eq!(adv["cfg_zero_init_steps"], 2);
    assert!((adv["apg_momentum"].as_f64().unwrap() - 0.4).abs() < 1e-6);
    assert!((adv["fresca_scale_low"].as_f64().unwrap() - 0.9).abs() < 1e-6);
    assert!((adv["fresca_scale_high"].as_f64().unwrap() - 1.1).abs() < 1e-6);
    assert_eq!(adv["step_cache_mode"], "magcache");
    assert!((adv["step_cache_threshold"].as_f64().unwrap() - 0.05).abs() < 1e-6);
    assert_eq!(adv["step_cache_interval"], 3);
    assert_eq!(adv["step_cache_warmup"], 1);
    assert!((adv["detail_daemon"].as_f64().unwrap() + 0.02).abs() < 1e-6);
    assert_eq!(adv["color_fix"], "adain");
    assert_eq!(recipe["optical_v4_apply"], true);
    assert_eq!(recipe["vae_despike"], true);
    assert_eq!(recipe["edit_mode"], "inpaint");
    // `alpha_mode` intentionally not emitted: `FerriteRecipe` has no such field (recipe.rs).
    assert_eq!(recipe["kv_cache_load_path"], "/tmp/a.fditkv");
    assert_eq!(recipe["ref_images"].as_array().map(Vec::len), Some(2));

    // Round-trip through the real recipe type (unknown keys are ignored by serde).
    let rt: FerriteRecipe = serde_json::from_value(recipe).expect("recipe round-trip");
    assert_eq!(rt.advanced.sampler, SamplerKind::HeunPp);
    assert_eq!(rt.advanced.scheduler, SchedulerKind::Gits);
    assert_eq!(rt.advanced.guidance, GuidanceMode::CfgZeroStar);
    assert_eq!(rt.advanced.step_cache_mode, StepCacheMode::Magcache);
    assert_eq!(rt.advanced.color_fix, ColorFixMode::Adain);
    assert_eq!(rt.advanced.detail_daemon, -0.02);
    assert_eq!(rt.edit_mode.as_deref(), Some("inpaint"));
    assert_eq!(rt.kv_cache_load_path.as_deref(), Some("/tmp/a.fditkv"));
    assert_eq!(rt.ref_images.len(), 2);
}

#[test]
fn zimage_vae_flag_parses_and_registers_into_aux_paths() {
    // Flag present: parsed into GenArgs.zimage_vae_path with the z-image model id.
    let cli = Cli::try_parse_from([
        "ferrite",
        "generate",
        "--prompt",
        "a fox",
        "--model",
        "z-image-turbo",
        "--zimage-vae-path",
        "/tmp/zvae.safetensors",
    ])
    .expect("parse with --zimage-vae-path");
    match &cli.command {
        Command::Generate(args) => {
            assert_eq!(args.model, "z-image-turbo");
            assert_eq!(
                args.zimage_vae_path.as_deref(),
                Some(Path::new("/tmp/zvae.safetensors"))
            );
        }
        _ => panic!("expected generate command"),
    }

    // Flag absent: defaults to None (backward compatible).
    let cli2 =
        Cli::try_parse_from(["ferrite", "generate", "--prompt", "x"]).expect("parse default");
    match &cli2.command {
        Command::Generate(args) => assert!(args.zimage_vae_path.is_none()),
        _ => panic!("expected generate command"),
    }

    // The local-mode helper registers the path into AuxPaths (z-image VAE override).
    let service = StudioService::new_auto();
    ferrite_cli::local::apply_zimage_vae(&service, Some(Path::new("/tmp/zvae.safetensors")));
    assert_eq!(
        service.zimage_vae_path().as_deref(),
        Some("/tmp/zvae.safetensors")
    );
}

#[tokio::test]
async fn zimage_vae_path_forwarded_in_dispatch_generate() {
    let cli = Cli::try_parse_from([
        "ferrite",
        "generate",
        "--prompt",
        "a fox",
        "--zimage-vae-path",
        "/tmp/zvae.safetensors",
    ])
    .expect("parse with --zimage-vae-path");
    let args = match &cli.command {
        Command::Generate(a) => a,
        _ => panic!("expected generate command"),
    };

    // Remote JSON body serialization: the override rides alongside the recipe.
    let body = generate_job_body(
        serde_json::json!({ "model": "klein-4b" }),
        Vec::new(),
        None,
        args.zimage_vae_path.as_deref(),
    );
    assert_eq!(
        body.get("zimage_vae_path").and_then(Value::as_str),
        Some("/tmp/zvae.safetensors")
    );
    // Absent when the flag is not set (backward compatible).
    let body_default = generate_job_body(serde_json::json!({}), Vec::new(), None, None);
    assert!(body_default.get("zimage_vae_path").is_none());

    // Local dispatch path: apply_zimage_vae wires AuxPaths and generation completes.
    let local_value = dispatch_generate(&cli, &None, args)
        .await
        .expect("local generate with --zimage-vae-path");
    assert!(
        local_value.get("id").and_then(Value::as_str).is_some(),
        "local generate returns a shot id: {local_value}"
    );

    // Remote dispatch path: the ephemeral server accepts the forwarded body cleanly.
    let env = TestEnv::new(None).await;
    let client = ferrite_cli::remote::RemoteClient::new(&env.url(), None).expect("client");
    let remote_value = dispatch_generate(&cli, &Some(client), args)
        .await
        .expect("remote generate with --zimage-vae-path");
    assert_eq!(
        remote_value.get("status").and_then(Value::as_str),
        Some("completed")
    );
}

// ---------------------------------------------------------------------------
// Wave FD-W10c2: ferrite depth (estimate/bokeh) arg parsing + offline handling
// ---------------------------------------------------------------------------

#[test]
fn wave_w10c2_depth_subcommand_args_parse() {
    let cli = Cli::try_parse_from([
        "ferrite",
        "--moge2",
        "/tmp/moge2_vits_fp16.safetensors",
        "depth",
        "estimate",
        "--input",
        "/tmp/a.png",
        "--output",
        "/tmp/d.png",
        "--normal",
    ])
    .expect("parse depth estimate");
    assert_eq!(
        cli.moge2.as_deref(),
        Some(Path::new("/tmp/moge2_vits_fp16.safetensors"))
    );
    match &cli.command {
        Command::Depth {
            cmd: DepthCmd::Estimate(a),
        } => {
            assert_eq!(a.input, PathBuf::from("/tmp/a.png"));
            assert_eq!(a.output.as_deref(), Some(Path::new("/tmp/d.png")));
            assert!(a.normal && !a.mask);
        }
        other => panic!("expected depth estimate command: {other:?}"),
    }

    let cli = Cli::try_parse_from([
        "ferrite",
        "depth",
        "bokeh",
        "--input",
        "/tmp/a.png",
        "--focus-depth",
        "3.5",
        "--aperture-radius-px",
        "24",
        "--blades",
        "8",
    ])
    .expect("parse depth bokeh");
    match &cli.command {
        Command::Depth {
            cmd: DepthCmd::Bokeh(a),
        } => {
            assert_eq!(a.focus_depth, Some(3.5));
            assert_eq!(a.aperture_radius_px, Some(24.0));
            assert_eq!(a.blades, Some(8));
            assert!(a.near_scale.is_none() && a.far_scale.is_none());
        }
        other => panic!("expected depth bokeh command: {other:?}"),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn wave_w10c2_depth_local_offline_and_models_load_moge2() {
    // models load --kind moge2 registers the checkpoint into the local service.
    let value = run(cli(
        None,
        None,
        Command::Models {
            cmd: ModelsCmd::Load {
                kind: "moge2".to_string(),
                path: PathBuf::from("/tmp/moge2_vits_fp16.safetensors"),
                id: None,
            },
        },
    ))
    .await
    .expect("models load moge2 locally");
    assert_eq!(value.get("ok").and_then(Value::as_bool), Some(true));
    assert_eq!(value.get("kind").and_then(Value::as_str), Some("moge2"));

    // Local depth estimate without a live engine fails honestly (offline -> 503-class error).
    let (_guard, png_path) = write_temp_file("depth-local-input.png", &tiny_png());
    let err = run(cli(
        None,
        None,
        Command::Depth {
            cmd: DepthCmd::Estimate(DepthEstimateArgs {
                input: png_path.clone(),
                output: None,
                normal: false,
                mask: false,
            }),
        },
    ))
    .await
    .expect_err("offline depth estimate must fail");
    assert!(err.to_string().contains("depth"), "{err}");

    // Degenerate blades are rejected as a config error before any engine touch.
    let err = run(cli(
        None,
        None,
        Command::Depth {
            cmd: DepthCmd::Bokeh(DepthBokehArgs {
                input: png_path,
                output: None,
                focus_depth: None,
                aperture_radius_px: None,
                near_scale: None,
                far_scale: None,
                blades: Some(3),
                highlight_gain: None,
                highlight_thresh: None,
            }),
        },
    ))
    .await
    .expect_err("bad blades must fail locally");
    assert!(err.to_string().contains("blades"), "{err}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn wave_w10c2_depth_remote_offline_503_and_moge2_load() {
    let env = TestEnv::new(None).await;
    let (_guard, png_path) = write_temp_file("depth-remote-input.png", &tiny_png());

    // Remote estimate against an offline server -> honest HTTP 503 with the server message.
    let err = run(cli(
        Some(env.url()),
        None,
        Command::Depth {
            cmd: DepthCmd::Estimate(DepthEstimateArgs {
                input: png_path.clone(),
                output: None,
                normal: false,
                mask: false,
            }),
        },
    ))
    .await
    .expect_err("offline remote depth must fail");
    match err {
        CliError::Http { status, message } => {
            assert_eq!(status, 503, "{message}");
            assert!(
                message.contains("depth") || message.contains("library"),
                "{message}"
            );
        }
        other => panic!("expected Http 503, got {other:?}"),
    }

    // Remote bokeh knob validation rides through the server too (400 on degenerate blades).
    let err = run(cli(
        Some(env.url()),
        None,
        Command::Depth {
            cmd: DepthCmd::Bokeh(DepthBokehArgs {
                input: png_path,
                output: None,
                focus_depth: None,
                aperture_radius_px: None,
                near_scale: None,
                far_scale: None,
                blades: Some(2),
                highlight_gain: None,
                highlight_thresh: None,
            }),
        },
    ))
    .await
    .expect_err("bad blades remotely must fail");
    match err {
        CliError::Http { status, .. } => assert_eq!(status, 400),
        other => panic!("expected Http 400, got {other:?}"),
    }

    // Server-side models/load kind=moge2 registers cleanly over HTTP.
    let client = ferrite_cli::remote::RemoteClient::new(&env.url(), None).expect("client");
    let v = client
        .load_model("moge2", Path::new("/tmp/moge2_vits_fp16.safetensors"), None)
        .await
        .expect("remote models load moge2");
    assert_eq!(v.get("ok").and_then(Value::as_bool), Some(true));
}

// ---------------------------------------------------------------------------
// Wave FD-W11d: ferrite matting ben3 arg parsing + offline handling
// ---------------------------------------------------------------------------

#[test]
fn wave_w11d_matting_ben3_subcommand_args_parse() {
    let cli = Cli::try_parse_from([
        "ferrite",
        "matting",
        "ben3",
        "--input",
        "/tmp/a.png",
        "--output-alpha",
        "/tmp/alpha.png",
        "--output-rgba",
        "/tmp/rgba.png",
        "--model-path",
        "/tmp/ben3.safetensors",
        "--refine-guided",
        "--estimate-fg-ml",
    ])
    .expect("parse matting ben3");
    match &cli.command {
        Command::Matting {
            cmd: MattingCmd::Ben3(a),
        } => {
            assert_eq!(a.input, PathBuf::from("/tmp/a.png"));
            assert_eq!(a.output_alpha.as_deref(), Some(Path::new("/tmp/alpha.png")));
            assert_eq!(a.output_rgba.as_deref(), Some(Path::new("/tmp/rgba.png")));
            assert_eq!(
                a.model_path.as_deref(),
                Some(Path::new("/tmp/ben3.safetensors"))
            );
            assert!(a.refine_guided && a.estimate_fg_ml);
        }
        other => panic!("expected matting ben3 command: {other:?}"),
    }

    // Minimal form: flags default off, outputs/checkpoint unset.
    let cli = Cli::try_parse_from(["ferrite", "matting", "ben3", "--input", "/tmp/a.png"])
        .expect("parse minimal matting ben3");
    match &cli.command {
        Command::Matting {
            cmd: MattingCmd::Ben3(a),
        } => {
            assert!(a.output_alpha.is_none() && a.output_rgba.is_none());
            assert!(a.model_path.is_none());
            assert!(!a.refine_guided && !a.estimate_fg_ml);
        }
        other => panic!("expected matting ben3 command: {other:?}"),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn wave_w11d_matting_local_offline_and_empty_input_fail_closed() {
    // Empty input file fails closed as a config error BEFORE any engine touch.
    let (_guard, empty_path) = write_temp_file("matting-empty-input.png", &[]);
    let err = run(cli(
        None,
        None,
        Command::Matting {
            cmd: MattingCmd::Ben3(MattingBen3Args {
                input: empty_path,
                output_alpha: None,
                output_rgba: None,
                model_path: None,
                refine_guided: false,
                estimate_fg_ml: false,
            }),
        },
    ))
    .await
    .expect_err("empty local matting input must fail");
    assert!(err.to_string().contains("non-empty"), "{err}");

    // Local matting without a live engine fails honestly (offline -> 503-class error).
    let (_guard2, png_path) = write_temp_file("matting-local-input.png", &tiny_png());
    let err = run(cli(
        None,
        None,
        Command::Matting {
            cmd: MattingCmd::Ben3(MattingBen3Args {
                input: png_path,
                output_alpha: None,
                output_rgba: None,
                model_path: None,
                refine_guided: false,
                estimate_fg_ml: false,
            }),
        },
    ))
    .await
    .expect_err("offline local matting must fail");
    let msg = err.to_string();
    assert!(
        msg.contains("BEN3") || msg.contains("matting") || msg.contains("library"),
        "{msg}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn wave_w11d_matting_remote_offline_503() {
    let env = TestEnv::new(None).await;
    let (_guard, png_path) = write_temp_file("matting-remote-input.png", &tiny_png());

    // Remote matting against an offline server -> honest HTTP 503 with the server message.
    let err = run(cli(
        Some(env.url()),
        None,
        Command::Matting {
            cmd: MattingCmd::Ben3(MattingBen3Args {
                input: png_path,
                output_alpha: None,
                output_rgba: None,
                model_path: None,
                refine_guided: true,
                estimate_fg_ml: false,
            }),
        },
    ))
    .await
    .expect_err("offline remote matting must fail");
    match err {
        CliError::Http { status, message } => {
            assert_eq!(status, 503, "{message}");
            assert!(
                message.contains("BEN3")
                    || message.contains("matting")
                    || message.contains("library"),
                "{message}"
            );
        }
        other => panic!("expected Http 503, got {other:?}"),
    }
}
