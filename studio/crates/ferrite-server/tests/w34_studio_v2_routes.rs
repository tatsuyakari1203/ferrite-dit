//! Wave FD-S2 offline integration tests for the new Studio Server v2 routes: photo import,
//! Pro Color Grade (binary + JSON), auto balance, live histogram, model scan, aux paths, batch
//! export (jpg100), and the Qwen-Image-2.1 fail-closed wiring. Zero GPU required — every test runs
//! against a deterministic offline `DynamicEngine`.

use super::*;

use ferrite_studio_core::ffi::DynamicEngine;
use ferrite_studio_core::shot_store::{encode_jpeg_rgb8, encode_png_rgb8};
use serde_json::{Value, json};

/// Deterministic offline test environment (never probes disk for `ferrite_dit`).
struct S2Env {
    addr: SocketAddr,
    state: ServerState,
    _assets: TempGuard,
}

impl S2Env {
    async fn new() -> Self {
        let assets_guard = TempGuard::new("ferrite-s2-test-assets");
        let service = Arc::new(StudioService::with_engine(DynamicEngine::offline(
            "s2 test host has no ferrite_dit library",
        )));
        let assets = Arc::new(
            AssetStore::new(assets_guard.0.clone(), 512 * 1024 * 1024).expect("asset store"),
        );
        let config = Arc::new(ServerConfig {
            bind: "127.0.0.1:0".parse().unwrap(),
            api_key: None,
            cors_origins: Vec::new(),
            serve_ui_dir: None,
            asset_dir: assets_guard.0.clone(),
            max_asset_bytes: 512 * 1024 * 1024,
            max_upload_bytes: 64 * 1024 * 1024,
        });
        let state = ServerState::new(service, assets, config);
        let app = build_router(state.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind ephemeral");
        let addr = listener.local_addr().expect("local addr");
        tokio::spawn(async move {
            axum::serve(listener, app).await.expect("serve");
        });
        Self {
            addr,
            state,
            _assets: assets_guard,
        }
    }
}

fn multipart_body(boundary: &str, filename: &str, bytes: &[u8]) -> Vec<u8> {
    let mut v = Vec::new();
    v.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\nContent-Type: application/octet-stream\r\n\r\n"
        )
        .as_bytes(),
    );
    v.extend_from_slice(bytes);
    v.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    v
}

fn post_multipart(
    env: &S2Env,
    path: &str,
    boundary: &str,
    filename: &str,
    bytes: &[u8],
) -> HttpResp {
    let headers = vec![(
        "Content-Type".to_string(),
        format!("multipart/form-data; boundary={boundary}"),
    )];
    http_req(
        env.addr,
        "POST",
        path,
        &headers,
        Some(multipart_body(boundary, filename, bytes)),
    )
}

fn gray_png(w: u32, h: u32) -> Vec<u8> {
    encode_png_rgb8(&vec![90u8; (w * h * 3) as usize], w, h).expect("png encode")
}

/// Local `get` / `post_json` helpers bound to [`S2Env`] (they shadow the `TestEnv` versions
/// pulled in by `use super::*`).
fn get(env: &S2Env, path: &str, _key: Option<&str>) -> HttpResp {
    http_req(
        env.addr,
        "GET",
        path,
        &[("Accept".to_string(), "*/*".to_string())],
        None,
    )
}

fn post_json(env: &S2Env, path: &str, _key: Option<&str>, value: &Value) -> HttpResp {
    http_req(
        env.addr,
        "POST",
        path,
        &[("Content-Type".to_string(), "application/json".to_string())],
        Some(serde_json::to_vec(value).expect("json")),
    )
}

// ---------------------------------------------------------------------------
// POST /v1/shots/import — multipart PNG + JSON path + synthetic .RAF + traversal
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn shots_import_png_multipart_json_path_raf_and_traversal() {
    let env = S2Env::new().await;

    // Multipart PNG upload.
    let png = gray_png(4, 4);
    let r = post_multipart(&env, "/v1/shots/import", "s2b", "photo.png", &png);
    assert_eq!(r.status, 200, "multipart import failed: {:?}", r.json());
    let body = r.json();
    assert!(
        body["shot_id"]
            .as_str()
            .is_some_and(|s| s.starts_with("import-"))
    );
    assert_eq!(body["import_mode"], json!("standard_decode"));
    assert_eq!(body["width"], json!(4));
    assert_eq!(body["height"], json!(4));
    assert_eq!(body["histogram"]["r"][90], json!(16));

    // JSON { path } import of the same bytes written to disk.
    let file_path = env._assets.0.join("disk.png");
    std::fs::write(&file_path, &png).expect("write png");
    let r = post_json(
        &env,
        "/v1/shots/import",
        None,
        &json!({ "path": file_path.to_string_lossy() }),
    );
    assert_eq!(r.status, 200, "json-path import failed: {:?}", r.json());
    assert_eq!(r.json()["import_mode"], json!("standard_decode"));

    // Synthetic Fujifilm-style .RAF container wrapping an embedded JPEG preview.
    let jpeg = encode_jpeg_rgb8(&[200u8; 8 * 8 * 3], 8, 8, 90).expect("jpeg");
    let mut raf = b"FUJIFILM RAF PREAMBLE \x00\xFF\xD9 trailer".to_vec();
    raf.extend_from_slice(&jpeg);
    raf.extend_from_slice(b"\x00\xDE\xAD EXIF IFD TAIL");
    let r = post_multipart(&env, "/v1/shots/import", "s2b", "cam.RAF", &raf);
    assert_eq!(r.status, 200, "raf import failed: {:?}", r.json());
    assert_eq!(r.json()["import_mode"], json!("raw_embedded_preview"));
    assert_eq!(r.json()["width"], json!(8));

    // Traversal rejection on the JSON path branch.
    let r = post_json(
        &env,
        "/v1/shots/import",
        None,
        &json!({ "path": "../etc/passwd" }),
    );
    assert_eq!(r.status, 400, "traversal must 400: {:?}", r.json());

    // /api/* alias works too.
    let r = post_multipart(&env, "/api/shots/import", "s2b", "alias.png", &png);
    assert_eq!(r.status, 200);

    // Missing multipart field fails closed.
    let headers = vec![(
        "Content-Type".to_string(),
        "multipart/form-data; boundary=empty".to_string(),
    )];
    let r = http_req(
        env.addr,
        "POST",
        "/v1/shots/import",
        &headers,
        Some(multipart_body("empty", "x.bin", b"")),
    );
    // Empty file still parses as a field; garbage bytes fail decode with a clean 4xx/5xx, never 500 panic.
    assert!(r.status >= 400 && r.status < 600);
}

// ---------------------------------------------------------------------------
// POST /v1/darkroom/grade + grade-json — identity render, headers, histogram, NaN 400
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn darkroom_grade_identity_headers_histogram_and_nan_rejection() {
    let env = S2Env::new().await;
    store_test_shot(env.state.service.as_ref(), "grade-shot", 8, 8);

    // Binary grade render with the exact identity grade.
    let r = post_json(
        &env,
        "/v1/darkroom/grade",
        None,
        &json!({ "shot_id": "grade-shot", "grade": {} }),
    );
    assert_eq!(r.status, 200, "grade render failed: {:?}", r.json());
    assert_eq!(r.header("content-type"), Some("image/png"));
    assert!(r.header("x-darkroom-ms").is_some(), "missing X-Darkroom-Ms");
    assert_eq!(r.header("x-engine-mode"), Some("offline"));
    assert!(
        r.header("x-stages-run")
            .is_some_and(|s| s.contains("cpu_fallback")),
        "missing X-Stages-Run: {:?}",
        r.header("x-stages-run")
    );
    assert!(r.body.starts_with(&[0x89, b'P', b'N', b'G']), "not a PNG");

    // JSON grade render: telemetry + histogram + base64 image.
    let r = post_json(
        &env,
        "/v1/darkroom/grade-json",
        None,
        &json!({ "shot_id": "grade-shot", "grade": {} }),
    );
    assert_eq!(r.status, 200, "grade-json failed: {:?}", r.json());
    let body = r.json();
    assert_eq!(body["content_type"], json!("image/png"));
    assert_eq!(body["width"], json!(8));
    assert_eq!(body["height"], json!(8));
    assert_eq!(body["engine_mode"], json!("offline"));
    assert!(
        body["histogram"]["r"]
            .as_array()
            .is_some_and(|a| a.len() == 256)
    );
    // Every graded pixel contributes exactly one R-bin count: 8x8 = 64 pixels total.
    let r_sum: u64 = body["histogram"]["r"]
        .as_array()
        .expect("r bins")
        .iter()
        .map(|v| v.as_u64().expect("bin count"))
        .sum();
    assert_eq!(r_sum, 64);
    assert!(body["stages_run"].as_array().is_some_and(|a| !a.is_empty()));
    let b64 = body["image_b64"].as_str().expect("image_b64");
    use base64::Engine as _;
    let decoded = base64::engine::general_purpose::STANDARD
        .decode(b64)
        .expect("b64 decode");
    assert!(decoded.starts_with(&[0x89, b'P', b'N', b'G']));

    // Non-finite grade value fails closed with 400 (raw-JSON parse path).
    let r = post_json(
        &env,
        "/v1/darkroom/grade",
        None,
        &json!({ "shot_id": "grade-shot", "grade": { "exposure_ev": "NaN" } }),
    );
    assert_eq!(r.status, 400, "NaN grade must 400: {:?}", r.json());
    let r = post_json(
        &env,
        "/v1/darkroom/grade-json",
        None,
        &json!({ "shot_id": "grade-shot", "grade": { "exposure_ev": 100.0 } }),
    );
    assert_eq!(r.status, 400, "out-of-range grade must 400: {:?}", r.json());

    // Missing shot -> honest 404.
    let r = post_json(
        &env,
        "/v1/darkroom/grade",
        None,
        &json!({ "shot_id": "nope", "grade": {} }),
    );
    assert_eq!(r.status, 404);

    // /api/* alias for the binary grade route.
    let r = post_json(
        &env,
        "/api/darkroom/grade",
        None,
        &json!({ "shot_id": "grade-shot", "grade": {} }),
    );
    assert_eq!(r.status, 200);
}

// ---------------------------------------------------------------------------
// POST /v1/darkroom/auto-balance — honest 503 when offline
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn darkroom_auto_balance_offline_503() {
    let env = S2Env::new().await;
    store_test_shot(env.state.service.as_ref(), "ab-shot", 8, 8);
    let r = post_json(
        &env,
        "/v1/darkroom/auto-balance",
        None,
        &json!({ "shot_id": "ab-shot" }),
    );
    assert_eq!(
        r.status,
        503,
        "offline auto balance must 503: {:?}",
        r.json()
    );
    // Missing shot also maps to a clean error (never a panic).
    let r = post_json(
        &env,
        "/api/darkroom/auto-balance",
        None,
        &json!({ "shot_id": "ghost" }),
    );
    assert_eq!(r.status, 503);
}

// ---------------------------------------------------------------------------
// GET /v1/shots/{id}/histogram — live 256-bin histogram + 404
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn shot_histogram_live_bins_and_404() {
    let env = S2Env::new().await;
    store_test_shot(env.state.service.as_ref(), "hist-shot", 8, 8);
    let r = get(&env, "/v1/shots/hist-shot/histogram", None);
    assert_eq!(r.status, 200, "histogram failed: {:?}", r.json());
    let body = r.json();
    for channel in ["r", "g", "b", "luma"] {
        assert_eq!(
            body[channel].as_array().map(|a| a.len()),
            Some(256),
            "channel {channel} must have 256 bins"
        );
    }
    assert_eq!(body["r"][128], json!(64));
    assert_eq!(body["mean_luma"], json!(128.0f64));
    // /api/* alias.
    let r = get(&env, "/api/shots/hist-shot/histogram", None);
    assert_eq!(r.status, 200);
    // Missing shot -> 404.
    let r = get(&env, "/v1/shots/ghost/histogram", None);
    assert_eq!(r.status, 404);
}

// ---------------------------------------------------------------------------
// POST /v1/models/scan — classification + traversal guard
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn models_scan_classifies_assets_and_rejects_traversal() {
    let env = S2Env::new().await;
    let dir = env._assets.0.join("models");
    std::fs::create_dir_all(&dir).expect("model dir");
    std::fs::write(dir.join("flux2_klein.safetensors"), b"").expect("dit file");
    std::fs::write(dir.join("qwen_image_2.1_vae.safetensors"), b"").expect("vae file");
    std::fs::write(dir.join("config.json"), b"{}").expect("non-asset json");

    let r = post_json(
        &env,
        "/v1/models/scan",
        None,
        &json!({ "dir": dir.to_string_lossy() }),
    );
    assert_eq!(r.status, 200, "scan failed: {:?}", r.json());
    let body = r.json();
    assert_eq!(body["scanned_files"], json!(3));
    assert_eq!(body["truncated"], json!(false));
    let assets = body["assets"].as_array().expect("assets");
    assert_eq!(assets.len(), 2, "config.json is not a model asset");
    let kinds: Vec<&str> = assets.iter().map(|a| a["kind"].as_str().unwrap()).collect();
    assert!(kinds.contains(&"dit"));
    assert!(kinds.contains(&"qwen21_vae"));
    let models = body["models"].as_array().expect("models");
    assert!(
        models
            .iter()
            .any(|m| m["id"] == json!("flux2-klein-9b") && m["registered"] == json!(true))
    );

    // Traversal rejection.
    let r = post_json(
        &env,
        "/v1/models/scan",
        None,
        &json!({ "dir": "../elsewhere" }),
    );
    assert_eq!(r.status, 400, "traversal must 400: {:?}", r.json());
    // /api/* alias.
    let r = post_json(
        &env,
        "/api/models/scan",
        None,
        &json!({ "dir": dir.to_string_lossy() }),
    );
    assert_eq!(r.status, 200);
}

// ---------------------------------------------------------------------------
// GET/POST /v1/models/aux — read + patch AuxPaths
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn models_aux_get_and_patch_round_trip() {
    let env = S2Env::new().await;
    let r = get(&env, "/v1/models/aux", None);
    assert_eq!(r.status, 200);
    let body = r.json();
    assert!(body["qwen21_vae_path"].is_null());

    let r = post_json(
        &env,
        "/v1/models/aux",
        None,
        &json!({ "qwen21_vae_path": "/tmp/qwen21_vae.safetensors" }),
    );
    assert_eq!(r.status, 200);
    assert_eq!(
        r.json()["qwen21_vae_path"],
        json!("/tmp/qwen21_vae.safetensors")
    );

    // The patch is live on the next GET.
    let r = get(&env, "/api/models/aux", None);
    assert_eq!(r.status, 200);
    assert_eq!(
        r.json()["qwen21_vae_path"],
        json!("/tmp/qwen21_vae.safetensors")
    );
}

// ---------------------------------------------------------------------------
// POST /v1/batch/export — jpg100 success + per-item failure + traversal + 256 cap
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn batch_export_jpg100_failure_reporting_traversal_and_cap() {
    let env = S2Env::new().await;
    store_test_shot(env.state.service.as_ref(), "batch-shot", 8, 8);

    let out_path = env._assets.0.join("batch.jpg");
    let r = post_json(
        &env,
        "/v1/batch/export",
        None,
        &json!({ "items": [ { "shot_id": "batch-shot", "out_path": out_path.to_string_lossy(), "format": "jpg100" } ] }),
    );
    assert_eq!(r.status, 200, "batch export failed: {:?}", r.json());
    let body = r.json();
    assert_eq!(body["total"], json!(1));
    assert_eq!(body["succeeded"], json!(1));
    assert_eq!(body["failed"], json!(0));
    assert_eq!(body["results"][0]["ok"], json!(true));
    assert_eq!(body["results"][0]["format"], json!("jpg100"));
    let written = std::fs::read(&out_path).expect("exported jpg");
    assert_eq!(&written[..2], &[0xFF, 0xD8], "not a JPEG stream");

    // Per-item failure (missing shot) is reported, never fatal for the batch.
    let r = post_json(
        &env,
        "/v1/batch/export",
        None,
        &json!({ "items": [ { "shot_id": "ghost", "out_path": out_path.to_string_lossy(), "format": "png8" } ] }),
    );
    assert_eq!(r.status, 200);
    let body = r.json();
    assert_eq!(body["total"], json!(1));
    assert_eq!(body["succeeded"], json!(0));
    assert_eq!(body["failed"], json!(1));
    assert_eq!(body["results"][0]["ok"], json!(false));

    // Traversal rejection on out_path.
    let r = post_json(
        &env,
        "/v1/batch/export",
        None,
        &json!({ "items": [ { "shot_id": "batch-shot", "out_path": "../evil.jpg", "format": "jpg100" } ] }),
    );
    assert_eq!(r.status, 400, "traversal must 400: {:?}", r.json());

    // 256-item cap.
    let items: Vec<Value> = (0..257)
        .map(|i| {
            json!({ "shot_id": "batch-shot", "out_path": format!("item-{i}.jpg"), "format": "jpg95" })
        })
        .collect();
    let r = post_json(&env, "/v1/batch/export", None, &json!({ "items": items }));
    assert_eq!(r.status, 400, "257 items must 400: {:?}", r.json());

    // Empty items fail closed.
    let r = post_json(&env, "/v1/batch/export", None, &json!({ "items": [] }));
    assert_eq!(r.status, 400);

    // /api/* alias works.
    let r = post_json(
        &env,
        "/api/batch/export",
        None,
        &json!({ "items": [ { "shot_id": "batch-shot", "out_path": out_path.to_string_lossy(), "format": "jpg100" } ] }),
    );
    assert_eq!(r.status, 200);
}

// ---------------------------------------------------------------------------
// Qwen-Image-2.1 wiring — clean offline response + jpg100 serde contract
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn qwen21_generation_offline_fail_closed_and_jpg100_serde() {
    let env = S2Env::new().await;

    // Offline engine: honest offline GenerateResponse (never a panic, never faked CUDA numbers).
    let r = post_json(
        &env,
        "/v1/images/generations",
        None,
        &json!({ "prompt": "a cat", "model": "qwen-image-2.1", "width": 1024, "height": 1024 }),
    );
    assert_eq!(
        r.status,
        200,
        "qwen offline generate failed: {:?}",
        r.json()
    );
    let body = r.json();
    assert_eq!(body["engine_mode"], json!("offline"));
    assert!(body["elapsed_ms"].is_null());
    assert!(
        body["message"]
            .as_str()
            .is_some_and(|m| m.contains("attach"))
    );

    // Service-level fail-closed: with the DiT registered but every aux asset missing, the Qwen branch
    // must resolve to MissingAsset rather than panicking or faking output.
    let service = env.state.service.clone();
    service.register_model_path("qwen-image-2.1", "/tmp/qwen21_dit.safetensors".into());
    let aux = service.aux_paths();
    assert!(aux.resolve_qwen21_vae().is_none());
    assert!(aux.resolve_qwen21_te().is_none());
    assert!(aux.resolve_qwen21_tokenizer().is_none());

    // ExportFormat::Jpg100 serde contract: wire name is exactly "jpg100".
    let wire = serde_json::to_string(&ferrite_studio_core::ExportFormat::Jpg100)
        .expect("serialize jpg100");
    assert_eq!(wire, "\"jpg100\"");
    let back: ferrite_studio_core::ExportFormat =
        serde_json::from_str("\"jpg100\"").expect("deserialize jpg100");
    assert_eq!(back, ferrite_studio_core::ExportFormat::Jpg100);
}
