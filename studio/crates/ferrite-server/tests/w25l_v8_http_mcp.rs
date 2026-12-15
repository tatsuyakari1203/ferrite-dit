//! Wave FD-W25l-v2 integration tests: the three zero-Python V8 endpoints (`POST /v1/v8/skin-blotch`,
//! `POST /v1/v8/lens-match`, `POST /v1/v8/roi-chain-lock`) plus their MCP tools. CPU-only / offline:
//! every test forces an offline [`DynamicEngine`] so live paths answer a deterministic clean 503 and
//! `dry_run` paths stay fully offline (no CUDA, no image decode beyond the stored PNG fixtures).

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use serde_json::{Value, json};

use ferrite_server::assets::AssetStore;
use ferrite_server::{ServerConfig, ServerState, build_router};
use ferrite_studio_core::StudioService;
use ferrite_studio_core::ffi::DynamicEngine;
use ferrite_studio_core::shot_store::encode_png_rgb8;

// ---------------------------------------------------------------------------
// Helpers (real ephemeral server, zero mocks — same conventions as server_v1)
// ---------------------------------------------------------------------------

struct TempGuard(PathBuf);

static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl TempGuard {
    fn new(prefix: &str) -> Self {
        let seq = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "{prefix}-{}-{}-{seq}",
            std::process::id(),
            uuid_like_suffix()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }
}

fn uuid_like_suffix() -> u128 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0)
        ^ (std::process::id() as u128) << 64
}

impl Drop for TempGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct TestEnv {
    addr: SocketAddr,
    state: ServerState,
    _assets_dir: TempGuard,
}

impl TestEnv {
    async fn new() -> Self {
        let assets_guard = TempGuard::new("w25l-v8-test-assets");
        let service = Arc::new(StudioService::new_auto());
        let assets = Arc::new(
            AssetStore::new(assets_guard.0.clone(), 64 * 1024 * 1024).expect("asset store"),
        );
        let config = Arc::new(ServerConfig {
            bind: "127.0.0.1:0".parse().unwrap(),
            api_key: None,
            cors_origins: Vec::new(),
            serve_ui_dir: None,
            asset_dir: assets_guard.0.clone(),
            max_asset_bytes: 64 * 1024 * 1024,
            max_upload_bytes: 64 * 1024 * 1024,
        });
        let mut state = ServerState::new(service, assets, config);
        // Force the offline engine so every live path answers a deterministic clean 503 on this
        // CPU-only host (never panics), while dry_run paths stay fully offline regardless.
        state.engine = Arc::new(DynamicEngine::offline(
            "w25l test host has no ferrite_dit library",
        ));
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
            _assets_dir: assets_guard,
        }
    }

    /// Store a small solid-color PNG fixture and return its asset SHA key.
    fn store_fixture(&self, r: u8, g: u8, b: u8) -> String {
        self.store_fixture_wh(r, g, b, 8, 6)
    }

    /// Store a solid-color PNG fixture at explicit dimensions.
    fn store_fixture_wh(&self, r: u8, g: u8, b: u8, w: u32, h: u32) -> String {
        let rgb8 = [r, g, b];
        let buf: Vec<u8> = rgb8
            .iter()
            .copied()
            .cycle()
            .take((w * h * 3) as usize)
            .collect();
        let png = encode_png_rgb8(&buf, w, h).expect("encode fixture png");
        self.state
            .assets
            .put(&png, "image/png")
            .expect("put fixture")
            .sha256
    }

    /// A valid-format but unknown 64-hex SHA key (guaranteed absent from the fresh store).
    fn missing_sha() -> String {
        format!("{}deadbeef", "ab".repeat(28))
    }
}

struct HttpResp {
    status: u16,
    body: Vec<u8>,
}

impl HttpResp {
    fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or(Value::Null)
    }
}

fn http_req(addr: SocketAddr, method: &str, path: &str, body: Option<Vec<u8>>) -> HttpResp {
    let mut stream = TcpStream::connect(addr).expect("connect");
    stream.set_read_timeout(Some(Duration::from_secs(10))).ok();
    stream.set_write_timeout(Some(Duration::from_secs(10))).ok();
    let mut req = format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n");
    if body.is_some() {
        // Axum's `Json` extractor rejects bodies without a JSON content type with 415.
        req.push_str("Content-Type: application/json\r\n");
    }
    if let Some(b) = &body {
        req.push_str(&format!("Content-Length: {}\r\n", b.len()));
    }
    req.push_str("\r\n");
    stream.write_all(req.as_bytes()).expect("write head");
    if let Some(b) = &body {
        stream.write_all(b).expect("write body");
    }
    stream.flush().ok();

    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).expect("read response");
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("header terminator");
    let head = String::from_utf8_lossy(&raw[..split]).to_string();
    let body = raw[split + 4..].to_vec();
    let status: u16 = head
        .lines()
        .next()
        .expect("status line")
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .expect("status code");
    HttpResp { status, body }
}

fn post_json(env: &TestEnv, path: &str, value: &Value) -> HttpResp {
    http_req(
        env.addr,
        "POST",
        path,
        Some(serde_json::to_vec(value).expect("json")),
    )
}

fn get(env: &TestEnv, path: &str) -> HttpResp {
    http_req(env.addr, "GET", path, None)
}

fn mcp_call(env: &TestEnv, name: &str, arguments: Value) -> Value {
    let r = post_json(
        env,
        "/v1/mcp",
        &json!({ "jsonrpc": "2.0", "id": 7, "method": "tools/call",
                  "params": { "name": name, "arguments": arguments } }),
    );
    assert_eq!(r.status, 200, "mcp call must answer 200: {:?}", r.json());
    r.json()["result"].clone()
}

fn mcp_text(result: &Value) -> Value {
    let text = result["content"][0]["text"]
        .as_str()
        .unwrap_or_else(|| panic!("mcp result lacks text content: {result}"));
    serde_json::from_str(text).unwrap_or_else(|e| panic!("mcp text is not JSON ({e}): {text}"))
}

/// Assert a numeric JSON field within `tol` of `expected` (f32 preset scalings like the bit-exact
/// halving of 0.64 serialize as 0.31999999…, so exact equality is not representable).
fn assert_close(field: &Value, expected: f64, tol: f64) {
    let got = field
        .as_f64()
        .unwrap_or_else(|| panic!("{field} is not a number"));
    assert!(
        (got - expected).abs() <= tol,
        "{field} must be within {tol} of {expected}"
    );
}

// ---------------------------------------------------------------------------
// Route registration + dry_run happy paths (all 3 HTTP routes)
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn v8_routes_registered_and_dry_run_happy_paths() {
    let env = TestEnv::new().await;
    let sha = env.store_fixture(200, 140, 120);

    // Health advertises the three new protected paths.
    let health = get(&env, "/v1/health");
    assert_eq!(health.status, 200);
    let paths = health.json()["paths"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    for p in [
        "/v1/v8/skin-blotch",
        "/v1/v8/lens-match",
        "/v1/v8/roi-chain-lock",
    ] {
        assert!(paths.iter().any(|v| v == p), "health paths missing {p}");
    }

    // Skin blotch dry run: resolved preset + config summary, fully offline.
    let r = post_json(
        &env,
        "/v1/v8/skin-blotch",
        &json!({ "image_sha256": sha, "preset": "natural", "opacity": 0.75, "linear": true, "dry_run": true }),
    );
    assert_eq!(r.status, 200, "{:?}", r.json());
    let body = r.json();
    assert_eq!(body["kind"], "v8_skin_blotch");
    assert_eq!(body["dry_run"], true);
    assert_eq!(body["preset"], "natural");
    assert_eq!(body["config_summary"]["opacity"], json!(0.75));
    assert_eq!(body["config_summary"]["is_angel_tan"], json!(0));
    assert_eq!(body["config_summary"]["input_is_linear"], json!(1));

    // Editorial / angel-tan gates + off passthrough.
    for preset in ["editorial", "angel-tan"] {
        let r = post_json(
            &env,
            "/v1/v8/skin-blotch",
            &json!({ "image_sha256": sha, "preset": preset, "dry_run": true }),
        );
        assert_eq!(r.status, 200, "{preset}: {:?}", r.json());
        assert_eq!(r.json()["config_summary"]["is_angel_tan"], json!(1));
    }
    let r = post_json(
        &env,
        "/v1/v8/skin-blotch",
        &json!({ "image_sha256": sha, "preset": "off", "opacity": 0.9, "dry_run": true }),
    );
    assert_eq!(r.status, 200);
    assert_eq!(r.json()["preset"], "off");
    assert_eq!(r.json()["config_summary"]["opacity"], json!(0.0));

    // Lens match dry run: subtle halves the documented defaults bit-exactly.
    let r = post_json(
        &env,
        "/v1/v8/lens-match",
        &json!({ "image_sha256": sha, "preset": "subtle", "opacity": 0.5, "dry_run": true }),
    );
    assert_eq!(r.status, 200, "{:?}", r.json());
    let body = r.json();
    assert_eq!(body["kind"], "v8_lens_match");
    assert_eq!(body["preset"], "subtle");
    assert_close(&body["config_summary"]["deveil_strength"], 0.32, 1e-6);
    assert_close(&body["config_summary"]["subtractive_chroma"], 0.07, 1e-6);
    assert_close(&body["config_summary"]["mtf_micro_contrast"], 0.11, 1e-6);
    assert_eq!(body["config_summary"]["opacity"], json!(0.5));

    // Pro alias keeps every calibrated default.
    let r = post_json(
        &env,
        "/v1/v8/lens-match",
        &json!({ "image_sha256": sha, "preset": "pro", "dry_run": true }),
    );
    assert_eq!(r.status, 200);
    assert_eq!(r.json()["preset"], "wide-13to27");
    assert_close(&r.json()["config_summary"]["deveil_strength"], 0.64, 1e-6);

    // ROI chain lock dry run: shape summary without decode / CUDA.
    let edited = env.store_fixture(90, 80, 70);
    let r = post_json(
        &env,
        "/v1/v8/roi-chain-lock",
        &json!({
            "source_sha256": sha,
            "edited_sha256": edited,
            "shapes": [
                { "kind": "rect", "x0": 1.0, "y0": 2.0, "x1": 4.0, "y1": 5.0, "feather_px": 0.5 },
                { "kind": "rotated_ellipse", "cx": 3.0, "cy": 3.0, "rx": 2.0, "ry": 1.5, "angle_rad": 0.4 }
            ],
            "dry_run": true
        }),
    );
    assert_eq!(r.status, 200, "{:?}", r.json());
    let body = r.json();
    assert_eq!(body["kind"], "roi_chain_lock");
    assert_eq!(body["dry_run"], true);
    assert_eq!(body["num_shapes"], json!(2));
    assert_eq!(body["shapes"][0]["kind"], "rect");
    assert_eq!(body["shapes"][1]["kind"], "rotated_ellipse");
}

// ---------------------------------------------------------------------------
// Validation errors (400s) + missing assets (404) — all fail closed BEFORE CUDA
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn v8_validation_errors_and_missing_assets() {
    let env = TestEnv::new().await;
    let sha = env.store_fixture(120, 110, 100);

    // Unknown presets -> 400 on both preset endpoints.
    let r = post_json(
        &env,
        "/v1/v8/skin-blotch",
        &json!({ "image_sha256": sha, "preset": "sparkle", "dry_run": true }),
    );
    assert_eq!(r.status, 400, "{:?}", r.json());
    let r = post_json(
        &env,
        "/v1/v8/lens-match",
        &json!({ "image_sha256": sha, "preset": "telephoto", "dry_run": true }),
    );
    assert_eq!(r.status, 400, "{:?}", r.json());

    // Out-of-range + non-finite opacity -> 400 (1e39 overflows f32 to infinity).
    for opacity in [json!(1.5), json!(-0.25), json!(1e39)] {
        let r = post_json(
            &env,
            "/v1/v8/skin-blotch",
            &json!({ "image_sha256": sha, "opacity": opacity, "dry_run": true }),
        );
        assert_eq!(r.status, 400, "opacity {opacity}: {:?}", r.json());
        let r = post_json(
            &env,
            "/v1/v8/lens-match",
            &json!({ "image_sha256": sha, "opacity": opacity, "dry_run": true }),
        );
        assert_eq!(r.status, 400, "lens opacity {opacity}: {:?}", r.json());
    }

    // More than FDIT_ROI_MAX_SHAPES (16) shapes -> 400 before any asset touch.
    let many: Vec<Value> = (0..17)
        .map(|i| {
            json!({ "kind": "rect", "x0": i as f32, "y0": 0.0, "x1": i as f32 + 1.0, "y1": 1.0 })
        })
        .collect();
    let r = post_json(
        &env,
        "/v1/v8/roi-chain-lock",
        &json!({ "source_sha256": sha, "edited_sha256": sha, "shapes": many, "dry_run": true }),
    );
    assert_eq!(r.status, 400, "{:?}", r.json());

    // Degenerate geometry (x1 <= x0) and non-finite coords -> 400.
    let r = post_json(
        &env,
        "/v1/v8/roi-chain-lock",
        &json!({
            "source_sha256": sha, "edited_sha256": sha,
            "shapes": [{ "kind": "rect", "x0": 4.0, "y0": 0.0, "x1": 4.0, "y1": 1.0 }],
            "dry_run": true
        }),
    );
    assert_eq!(r.status, 400, "{:?}", r.json());
    let r = post_json(
        &env,
        "/v1/v8/roi-chain-lock",
        &json!({
            "source_sha256": sha, "edited_sha256": sha,
            "shapes": [{ "kind": "rotated_ellipse", "cx": 1e39, "cy": 0.0, "rx": 2.0, "ry": 1.0, "angle_rad": 0.0 }],
            "dry_run": true
        }),
    );
    assert_eq!(r.status, 400, "{:?}", r.json());

    // Missing assets -> 404 (live mode checks existence before the engine touch).
    let missing = TestEnv::missing_sha();
    let r = post_json(
        &env,
        "/v1/v8/skin-blotch",
        &json!({ "image_sha256": missing }),
    );
    assert_eq!(r.status, 404, "{:?}", r.json());
    let r = post_json(
        &env,
        "/v1/v8/lens-match",
        &json!({ "image_sha256": missing }),
    );
    assert_eq!(r.status, 404, "{:?}", r.json());
    let r = post_json(
        &env,
        "/v1/v8/roi-chain-lock",
        &json!({ "source_sha256": missing, "edited_sha256": sha, "shapes": [] }),
    );
    assert_eq!(r.status, 404, "{:?}", r.json());

    // Malformed SHA key -> 400 (not a silent 404).
    let r = post_json(
        &env,
        "/v1/v8/skin-blotch",
        &json!({ "image_sha256": "not-a-sha" }),
    );
    assert_eq!(r.status, 400, "{:?}", r.json());

    // Source/edited dimension mismatch fails closed with 400 before the engine touch.
    let wide = env.store_fixture_wh(11, 22, 33, 12, 6);
    let r = post_json(
        &env,
        "/v1/v8/roi-chain-lock",
        &json!({ "source_sha256": sha, "edited_sha256": wide, "shapes": [] }),
    );
    assert_eq!(r.status, 400, "{:?}", r.json());
}

// ---------------------------------------------------------------------------
// Clean 503 (never panic) when the live CUDA engine is absent
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn v8_live_runs_answer_clean_503_offline() {
    let env = TestEnv::new().await;
    let sha = env.store_fixture(160, 130, 110);

    let r = post_json(&env, "/v1/v8/skin-blotch", &json!({ "image_sha256": sha }));
    assert_eq!(r.status, 503, "{:?}", r.json());
    assert!(r.json()["error"].is_string(), "{:?}", r.json());

    let r = post_json(&env, "/v1/v8/lens-match", &json!({ "image_sha256": sha }));
    assert_eq!(r.status, 503, "{:?}", r.json());

    let edited = env.store_fixture(70, 60, 50);
    let r = post_json(
        &env,
        "/v1/v8/roi-chain-lock",
        &json!({
            "source_sha256": sha,
            "edited_sha256": edited,
            "shapes": [{ "kind": "rect", "x0": 0.0, "y0": 0.0, "x1": 4.0, "y1": 3.0 }]
        }),
    );
    assert_eq!(r.status, 503, "{:?}", r.json());
}

// ---------------------------------------------------------------------------
// MCP tools/list + tools/call for all three new tools
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn v8_mcp_tools_list_and_dry_run_calls() {
    let env = TestEnv::new().await;
    let sha = env.store_fixture(190, 150, 130);

    // tools/list advertises all three new tools with strict schemas.
    let r = post_json(
        &env,
        "/v1/mcp",
        &json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/list" }),
    );
    assert_eq!(r.status, 200);
    let tools = r.json()["result"]["tools"]
        .as_array()
        .cloned()
        .expect("tools array");
    for name in [
        "ferrite_skin_blotch_v8",
        "ferrite_lens_match",
        "ferrite_roi_chain_lock",
    ] {
        let t = tools
            .iter()
            .find(|t| t["name"] == name)
            .unwrap_or_else(|| panic!("tool {name} missing from tools/list"));
        assert!(
            t["inputSchema"].is_object(),
            "tool {name} lacks inputSchema"
        );
    }

    // Skin blotch dry run through MCP: offline config summary, isError false.
    let result = mcp_call(
        &env,
        "ferrite_skin_blotch_v8",
        json!({ "image_sha256": sha, "preset": "editorial", "opacity": 0.6, "dry_run": true }),
    );
    assert_eq!(result["isError"], Value::Bool(false), "{result}");
    let body = mcp_text(&result);
    assert_eq!(body["dry_run"], true);
    assert_eq!(body["preset"], "editorial");
    assert_eq!(body["config_summary"]["is_angel_tan"], json!(1));

    // Lens match dry run through MCP.
    let result = mcp_call(
        &env,
        "ferrite_lens_match",
        json!({ "image_sha256": sha, "preset": "natural", "dry_run": true }),
    );
    assert_eq!(result["isError"], Value::Bool(false), "{result}");
    let body = mcp_text(&result);
    assert_eq!(body["preset"], "subtle");
    assert_close(&body["config_summary"]["deveil_strength"], 0.32, 1e-6);

    // ROI chain lock dry run through MCP.
    let edited = env.store_fixture(60, 50, 40);
    let result = mcp_call(
        &env,
        "ferrite_roi_chain_lock",
        json!({
            "source_sha256": sha,
            "edited_sha256": edited,
            "shapes": [{ "kind": "rect", "x0": 0.0, "y0": 0.0, "x1": 5.0, "y1": 4.0 }],
            "dry_run": true
        }),
    );
    assert_eq!(result["isError"], Value::Bool(false), "{result}");
    let body = mcp_text(&result);
    assert_eq!(body["num_shapes"], json!(1));

    // Validation failures surface as isError content blocks (never a panic).
    let result = mcp_call(
        &env,
        "ferrite_skin_blotch_v8",
        json!({ "image_sha256": sha, "preset": "sparkle", "dry_run": true }),
    );
    assert_eq!(result["isError"], Value::Bool(true));

    // Live mode on the offline engine answers isError with the honest unavailability message.
    let result = mcp_call(&env, "ferrite_lens_match", json!({ "image_sha256": sha }));
    assert_eq!(result["isError"], Value::Bool(true));
    let text = result["content"][0]["text"].as_str().unwrap_or("");
    assert!(
        text.contains("CUDA") || text.contains("symbols"),
        "unexpected live error text: {text}"
    );

    // Unknown tool still rejects cleanly.
    let r = post_json(
        &env,
        "/v1/mcp",
        &json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/call",
                  "params": { "name": "ferrite_no_such_tool", "arguments": {} } }),
    );
    assert_eq!(r.status, 200);
    assert!(r.json()["error"].is_object());
}
