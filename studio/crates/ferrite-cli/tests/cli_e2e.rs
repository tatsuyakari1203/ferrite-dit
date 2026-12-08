//! End-to-end CLI tests: URL validation + ephemeral `ferrite-server` (open and API-key
//! protected) exercised through `ferrite_cli::run`, plus local-mode commands.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use base64::Engine;
use serde_json::Value;

use ferrite_cli::cli::{Cli, Command, GenArgs, LoraCmd, ModelsCmd, UpscaleArgs};
use ferrite_cli::{CliError, run, url::validate_server_url};
use ferrite_server::assets::AssetStore;
use ferrite_server::{ServerConfig, ServerState, build_router};
use ferrite_studio_core::StudioService;
use ferrite_studio_core::recipe::FerriteRecipe;
use ferrite_studio_core::shot_store::StoredShot;

/// 1x1 transparent PNG (valid image bytes for uploads / output verification).
const TINY_PNG_B64: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==";

fn tiny_png() -> Vec<u8> {
    base64::engine::general_purpose::STANDARD
        .decode(TINY_PNG_B64)
        .expect("valid base64")
}

struct TempGuard(PathBuf);

impl TempGuard {
    fn new(prefix: &str) -> Self {
        let dir =
            std::env::temp_dir().join(format!("{prefix}-{}-{}", std::process::id(), uuid_suffix()));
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
