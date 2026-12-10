//! Comprehensive integration tests: real ephemeral `127.0.0.1:0` server, zero mocks for
//! HTTP/SSE/WS. Temp dirs are cleaned via RAII guards even on panic.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tokio_tungstenite::tungstenite::Message as WsMessage;

use ferrite_server::assets::AssetStore;
use ferrite_server::jobs::JobRequest;
use ferrite_server::{ServerConfig, ServerState, build_router};
use ferrite_studio_core::StudioService;
use ferrite_studio_core::recipe::FerriteRecipe;
use ferrite_studio_core::shot_store::StoredShot;

// Wave FD-W25l-v2: the V8 skin-blotch / lens-match / ROI chain-lock integration tests live in their
// own file; the workspace-root package wires it in here because `studio/Cargo.toml` owns the single
// explicit `[[test]]` target list (the file stays standalone-runnable if it is ever registered).
#[path = "w25l_v8_http_mcp.rs"]
mod w25l_v8_http_mcp;

// Wave FD-S2: the new Studio Server v2 route integration tests live in their own file; the
// workspace-root package wires it in here because `studio/Cargo.toml` owns the single explicit
// `[[test]]` target list.
#[path = "w34_studio_v2_routes.rs"]
mod w34_studio_v2_routes;

// ---------------------------------------------------------------------------
// Helpers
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
    // Deterministic-ish unique suffix without pulling extra deps.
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
    _ui_dir: Option<TempGuard>,
}

impl TestEnv {
    async fn new(api_key: Option<&str>, serve_ui: bool) -> Self {
        let assets_guard = TempGuard::new("ferrite-server-test-assets");
        let ui_guard = serve_ui.then(|| TempGuard::new("ferrite-server-test-ui"));
        let service = Arc::new(StudioService::new_auto());
        let assets = Arc::new(
            AssetStore::new(assets_guard.0.clone(), 512 * 1024 * 1024).expect("asset store"),
        );
        let config = Arc::new(ServerConfig {
            bind: "127.0.0.1:0".parse().unwrap(),
            api_key: api_key.map(str::to_string),
            cors_origins: Vec::new(),
            serve_ui_dir: ui_guard.as_ref().map(|g| g.0.clone()),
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
            _assets_dir: assets_guard,
            _ui_dir: ui_guard,
        }
    }
}

struct HttpResp {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl HttpResp {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or(Value::Null)
    }
}

fn http_req(
    addr: SocketAddr,
    method: &str,
    path: &str,
    headers: &[(String, String)],
    body: Option<Vec<u8>>,
) -> HttpResp {
    let mut stream = TcpStream::connect(addr).expect("connect");
    stream.set_read_timeout(Some(Duration::from_secs(10))).ok();
    stream.set_write_timeout(Some(Duration::from_secs(10))).ok();
    let mut req = format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n");
    for (k, v) in headers {
        req.push_str(&format!("{k}: {v}\r\n"));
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
    let mut lines = head.lines();
    let status_line = lines.next().expect("status line");
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .expect("status code");
    let headers = lines
        .filter_map(|l| l.split_once(':'))
        .map(|(k, v)| (k.trim().to_string(), v.trim().to_string()))
        .collect();
    HttpResp {
        status,
        headers,
        body,
    }
}

fn get(env: &TestEnv, path: &str, key: Option<&str>) -> HttpResp {
    let mut headers = vec![("Accept".to_string(), "*/*".to_string())];
    if let Some(k) = key {
        headers.push(("Authorization".to_string(), format!("Bearer {k}")));
    }
    http_req(env.addr, "GET", path, &headers, None)
}

fn post_json(env: &TestEnv, path: &str, key: Option<&str>, value: &Value) -> HttpResp {
    let mut headers = vec![("Content-Type".to_string(), "application/json".to_string())];
    if let Some(k) = key {
        headers.push(("Authorization".to_string(), format!("Bearer {k}")));
    }
    http_req(
        env.addr,
        "POST",
        path,
        &headers,
        Some(serde_json::to_vec(value).expect("json")),
    )
}

fn default_recipe() -> FerriteRecipe {
    FerriteRecipe::default()
}

fn minimal_darkroom_request() -> Value {
    json!({
        "sliders": { "texture": 35.0, "atmosphere": 30.0, "film_grade": 35.0 },
        "film_stock": "agx_neutral"
    })
}

fn store_test_shot(service: &StudioService, id: &str, w: u32, h: u32) {
    let preview = vec![128u8; (w * h * 3) as usize];
    let raw = Some(vec![0.5f32; (w * h * 3) as usize]);
    let shot = StoredShot::new(
        id,
        w,
        h,
        raw,
        preview,
        default_recipe(),
        ferrite_studio_core::pipeline::now_unix_ms(),
    );
    service.store_shot(shot).expect("store shot");
}

// ---------------------------------------------------------------------------
// Auth enforcement
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn bearer_auth_enforcement() {
    let env = TestEnv::new(Some("secret-key"), false).await;
    // Missing token -> 401.
    let r = get(&env, "/v1/models", None);
    assert_eq!(r.status, 401, "missing token must 401: {:?}", r.json());
    // Wrong token -> 401.
    let r = get(&env, "/v1/models", Some("wrong"));
    assert_eq!(r.status, 401);
    // Valid Bearer -> 200.
    let r = get(&env, "/v1/models", Some("secret-key"));
    assert_eq!(r.status, 200);
    // Health is public and reports auth_required.
    let r = get(&env, "/v1/health", None);
    assert_eq!(r.status, 200);
    assert_eq!(r.json()["auth_required"], Value::Bool(true));
    // Sensitive paths omitted when unauthenticated.
    assert!(r.json().get("paths").is_none());
    // ?token= rejected on mutating POST.
    let r = http_req(
        env.addr,
        "POST",
        "/v1/jobs?token=secret-key",
        &[("Content-Type".to_string(), "application/json".to_string())],
        Some(serde_json::to_vec(&json!({ "kind": "generate", "recipe": serde_json::to_value(default_recipe()).unwrap() })).unwrap()),
    );
    assert_eq!(r.status, 401, "?token= must not authenticate POSTs");
    // /api/health public too.
    let r = get(&env, "/api/health", None);
    assert_eq!(r.status, 200);
}

// ---------------------------------------------------------------------------
// Assets
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn assets_upload_dedup_traversal_delete() {
    let env = TestEnv::new(None, false).await;
    let payload: Vec<u8> = (0u8..=255).cycle().take(1024).collect();

    // Raw binary upload.
    let r = http_req(
        env.addr,
        "POST",
        "/v1/assets",
        &[(
            "Content-Type".to_string(),
            "application/octet-stream".to_string(),
        )],
        Some(payload.clone()),
    );
    assert_eq!(r.status, 200, "{:?}", r.json());
    let sha_raw = r.json()["sha256"].as_str().expect("sha256").to_string();

    // Multipart upload of the same bytes -> dedup (same sha).
    let boundary = "----ferriteTestBoundary42";
    let mut mp: Vec<u8> = Vec::new();
    mp.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
    mp.extend_from_slice(b"Content-Disposition: form-data; name=\"file\"; filename=\"x.bin\"\r\n");
    mp.extend_from_slice(b"Content-Type: application/octet-stream\r\n\r\n");
    mp.extend_from_slice(&payload);
    mp.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    let r = http_req(
        env.addr,
        "POST",
        "/v1/assets",
        &[(
            "Content-Type".to_string(),
            format!("multipart/form-data; boundary={boundary}"),
        )],
        Some(mp),
    );
    assert_eq!(r.status, 200, "{:?}", r.json());
    assert_eq!(
        r.json()["sha256"].as_str(),
        Some(sha_raw.as_str()),
        "dedup by content hash"
    );

    // Immutable GET with Cache-Control.
    let r = get(&env, &format!("/v1/assets/{sha_raw}"), None);
    assert_eq!(r.status, 200);
    assert_eq!(
        r.header("cache-control"),
        Some("public, max-age=31536000, immutable")
    );
    assert_eq!(r.body, payload);

    // Path traversal + non-hex rejection -> 400 (or 404 when router drops it), never 200.
    for bad in ["nothex", "..%2F..%2Fetc%2Fpasswd", "ABCDEF"] {
        let r = get(&env, &format!("/v1/assets/{bad}"), None);
        assert!(
            matches!(r.status, 400 | 404),
            "bad sha {bad} must not serve: {}",
            r.status
        );
    }

    // DELETE then GET -> 404.
    let r = http_req(
        env.addr,
        "DELETE",
        &format!("/v1/assets/{sha_raw}"),
        &[],
        None,
    );
    assert_eq!(r.status, 200);
    assert_eq!(r.json()["deleted"], Value::Bool(true));
    let r = get(&env, &format!("/v1/assets/{sha_raw}"), None);
    assert_eq!(r.status, 404);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn assets_lru_eviction() {
    let guard = TempGuard::new("ferrite-server-test-lru");
    let store = AssetStore::new(guard.0.clone(), 3 * 1024).expect("store");
    let a = store.put(b"aaaa", "text/plain").expect("put a");
    let b = store.put(b"bbbb", "text/plain").expect("put b");
    let _c = store.put(b"cccc", "text/plain").expect("put c");
    assert!(store.get(&a.sha256).is_some());
    assert!(store.get(&b.sha256).is_some());
    // Oversized single entry is never evicted (same safety as ShotStore).
    let big = store
        .put(&vec![7u8; 5 * 1024], "text/plain")
        .expect("put big");
    assert!(
        store.get(&big.sha256).is_some(),
        "freshly inserted entry survives eviction"
    );
    assert!(store.stats().entries >= 1);
}

// ---------------------------------------------------------------------------
// Jobs + SSE + cancel
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn jobs_submit_sse_terminal_and_cancel() {
    let env = TestEnv::new(None, false).await;

    // POST /v1/jobs -> 202 Accepted.
    let body =
        json!({ "kind": "generate", "recipe": serde_json::to_value(default_recipe()).unwrap() });
    let r = post_json(&env, "/v1/jobs", None, &body);
    assert_eq!(r.status, 202, "{:?}", r.json());
    let job_id = r.json()["id"].as_str().expect("job id").to_string();

    // GET record reaches a terminal state.
    let mut final_status = String::new();
    for _ in 0..100 {
        let r = get(&env, &format!("/v1/jobs/{job_id}"), None);
        assert_eq!(r.status, 200);
        final_status = r.json()["status"].as_str().unwrap_or("").to_string();
        if matches!(final_status.as_str(), "completed" | "failed" | "cancelled") {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(
        matches!(final_status.as_str(), "completed" | "failed" | "cancelled"),
        "job must reach terminal state, got {final_status}"
    );

    // SSE stream replays/reaches the terminal state.
    let r = get(&env, &format!("/v1/jobs/{job_id}/events"), None);
    assert_eq!(r.status, 200);
    let text = String::from_utf8_lossy(&r.body).to_string();
    assert!(text.contains("data:"), "SSE payload: {text}");
    assert!(
        text.contains("completed") || text.contains("failed") || text.contains("cancelled"),
        "SSE must carry terminal state: {text}"
    );

    // Cancel a QUEUED job deterministically: hold the StudioService lock with a large offline
    // darkroom render so the single GPU worker blocks on its next generate, guaranteeing a
    // Queued backlog. Total submissions stay within the bounded 128-job history, so no record
    // is ever trimmed away before we assert its final state.
    store_test_shot(&env.state.service, "cancel-shot", 3072, 3072);
    let service = Arc::clone(&env.state.service);
    let render_handle = tokio::task::spawn_blocking(move || {
        service.render_darkroom_bytes(
            "cancel-shot",
            &serde_json::from_value(minimal_darkroom_request()).expect("darkroom req"),
            ferrite_studio_core::PreviewFormat::Png,
        )
    });
    // Give the render task a moment to grab the service lock before flooding the FIFO.
    tokio::time::sleep(Duration::from_millis(10)).await;

    let request: JobRequest = serde_json::from_value(body.clone()).expect("job request");
    let mut queued_id: Option<String> = None;
    for _chunk in 0..4 {
        for _ in 0..16 {
            env.state
                .jobs
                .submit(request.clone())
                .expect("submit backlog job");
        }
        queued_id = env
            .state
            .jobs
            .list()
            .into_iter()
            .rev()
            .find(|r| r.status == ferrite_server::jobs::JobStatus::Queued)
            .map(|r| r.id);
        if queued_id.is_some() {
            break;
        }
    }
    let queued_id = queued_id.expect("blocked worker must leave a queued job");

    let rc = post_json(
        &env,
        &format!("/v1/jobs/{queued_id}/cancel"),
        None,
        &json!({}),
    );
    assert_eq!(rc.status, 200);
    assert_eq!(rc.json()["cancelled"], Value::Bool(true));
    // `JobManager::cancel` marks queued jobs `Cancelled` synchronously; the record survives
    // because total history stays under the 128-job bound (zero trimming).
    let rec = env.state.jobs.get(&queued_id).expect("job record");
    assert_eq!(rec.status, ferrite_server::jobs::JobStatus::Cancelled);
    let rg = get(&env, &format!("/v1/jobs/{queued_id}"), None);
    assert_eq!(rg.status, 200);
    assert_eq!(rg.json()["status"], Value::String("cancelled".into()));

    let _ = render_handle.await;
}

// ---------------------------------------------------------------------------
// WebSocket
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn websocket_ping_pong_and_broadcast() {
    let env = TestEnv::new(Some("ws-key"), false).await;
    let url = format!("ws://{}/v1/ws?token=ws-key", env.addr);
    let (mut ws, _resp) = tokio_tungstenite::connect_async(url)
        .await
        .expect("ws handshake");

    // ping -> pong
    ws.send(WsMessage::Text("{\"type\":\"ping\"}".into()))
        .await
        .expect("send ping");
    let mut got_pong = false;
    for _ in 0..10 {
        match tokio::time::timeout(Duration::from_secs(2), ws.next()).await {
            Ok(Some(Ok(WsMessage::Text(t)))) => {
                if t.contains("pong") {
                    got_pong = true;
                    break;
                }
            }
            Ok(Some(Ok(_))) => {}
            _ => break,
        }
    }
    assert!(got_pong, "expected pong reply");

    // Broadcast: submit a job and observe its events on the socket.
    let body =
        json!({ "kind": "generate", "recipe": serde_json::to_value(default_recipe()).unwrap() });
    let r = post_json(&env, "/v1/jobs", Some("ws-key"), &body);
    assert_eq!(r.status, 202);
    let job_id = r.json()["id"].as_str().unwrap().to_string();
    let mut saw_event = false;
    for _ in 0..40 {
        match tokio::time::timeout(Duration::from_millis(200), ws.next()).await {
            Ok(Some(Ok(WsMessage::Text(t)))) => {
                if t.contains(&job_id) {
                    saw_event = true;
                    break;
                }
            }
            _ => break,
        }
    }
    assert!(saw_event, "expected broadcast JobEvent for {job_id}");
    let _ = ws.close(None).await;
}

// ---------------------------------------------------------------------------
// Darkroom render + shot image binaries
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn darkroom_render_and_shot_image_binaries() {
    let env = TestEnv::new(None, false).await;
    store_test_shot(&env.state.service, "img-shot", 64, 64);

    // Live GPU darkroom grading needs the C ABI; offline mode reports an honest 5xx instead of
    // faking pixels. The pure-encode shot-image endpoint works in BOTH modes.
    let engine_offline = env.state.service.capabilities().engine_mode
        == ferrite_studio_core::ffi::EngineMode::Offline;
    for (format, magic) in [
        ("png", vec![0x89, b'P', b'N', b'G']),
        ("jpeg", vec![0xFF, 0xD8, 0xFF]),
        ("webp", vec![b'R', b'I', b'F', b'F']),
    ] {
        let body = json!({
            "shot_id": "img-shot",
            "request": minimal_darkroom_request(),
            "format": format,
        });
        let r = post_json(&env, "/v1/darkroom/render", None, &body);
        if engine_offline {
            assert_eq!(r.status, 500, "{format} offline darkroom: {:?}", r.json());
            assert!(
                r.json().get("error").is_some(),
                "offline darkroom must report error"
            );
        } else {
            assert_eq!(r.status, 200, "{format}: {:?}", r.json());
            assert!(
                r.header("x-darkroom-ms").is_some(),
                "X-Darkroom-Ms header missing"
            );
            assert!(
                r.body.starts_with(&magic),
                "{format} magic mismatch: {:?}",
                &r.body[..magic.len().min(r.body.len())]
            );
        }

        // Shot image endpoint (pure encode — always available).
        let r = get(
            &env,
            &format!("/v1/shots/img-shot/image?format={format}"),
            None,
        );
        assert_eq!(r.status, 200, "{format} shot image");
        assert!(r.body.starts_with(&magic), "{format} shot magic mismatch");
    }

    // Unknown shot -> 404.
    let r = get(&env, "/v1/shots/nope/image", None);
    assert_eq!(r.status, 404);
}

// ---------------------------------------------------------------------------
// MCP
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn mcp_jsonrpc() {
    let env = TestEnv::new(None, false).await;

    // initialize
    let r = post_json(
        &env,
        "/v1/mcp",
        None,
        &json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} }),
    );
    assert_eq!(r.status, 200);
    let result = r.json()["result"].clone();
    assert_eq!(
        result["protocolVersion"],
        Value::String("2024-11-05".into())
    );
    assert!(result["capabilities"]["tools"].is_object());
    assert_eq!(
        result["serverInfo"]["name"],
        Value::String("ferrite-server".into())
    );

    // notifications/initialized -> 202 Accepted.
    let r = post_json(
        &env,
        "/v1/mcp",
        None,
        &json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
    );
    assert_eq!(r.status, 202);

    // ping -> {}
    let r = post_json(
        &env,
        "/v1/mcp",
        None,
        &json!({ "jsonrpc": "2.0", "id": 2, "method": "ping" }),
    );
    assert_eq!(r.json()["result"], json!({}));

    // tools/list -> every advertised tool.
    let r = post_json(
        &env,
        "/v1/mcp",
        None,
        &json!({ "jsonrpc": "2.0", "id": 3, "method": "tools/list" }),
    );
    let rpc = r.json();
    let tools = rpc["result"]["tools"].as_array().expect("tools array");
    assert_eq!(tools.len(), 17, "expected exactly 17 tools");
    for t in tools {
        assert!(
            t["inputSchema"].is_object(),
            "tool {} lacks inputSchema",
            t["name"]
        );
    }

    // tools/call ferrite_health.
    let r = post_json(
        &env,
        "/v1/mcp",
        None,
        &json!({ "jsonrpc": "2.0", "id": 4, "method": "tools/call",
                  "params": { "name": "ferrite_health", "arguments": {} } }),
    );
    assert_eq!(r.json()["result"]["isError"], Value::Bool(false));

    // tools/call ferrite_list_models.
    let r = post_json(
        &env,
        "/v1/mcp",
        None,
        &json!({ "jsonrpc": "2.0", "id": 5, "method": "tools/call",
                  "params": { "name": "ferrite_list_models", "arguments": {} } }),
    );
    assert_eq!(r.json()["result"]["isError"], Value::Bool(false));

    // Unknown tool -> JSON-RPC error.
    let r = post_json(
        &env,
        "/v1/mcp",
        None,
        &json!({ "jsonrpc": "2.0", "id": 6, "method": "tools/call",
                  "params": { "name": "nope", "arguments": {} } }),
    );
    assert!(
        r.json().get("error").is_some(),
        "unknown tool must error: {:?}",
        r.json()
    );
}

// ---------------------------------------------------------------------------
// Static UI
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn serve_ui_spa_and_traversal() {
    let env = TestEnv::new(None, true).await;
    let ui_dir = env.state.config.serve_ui_dir.clone().expect("ui dir");
    std::fs::write(ui_dir.join("index.html"), b"<html>SPA</html>").expect("index");
    std::fs::write(ui_dir.join("app.css"), b"body{}").expect("css");

    // index.html at root.
    let r = get(&env, "/", None);
    assert_eq!(r.status, 200);
    assert_eq!(r.body, b"<html>SPA</html>");

    // Static asset.
    let r = get(&env, "/app.css", None);
    assert_eq!(r.status, 200);
    assert_eq!(r.body, b"body{}");

    // SPA fallback for unknown non-API GET.
    let r = get(&env, "/deep/spa/route", None);
    assert_eq!(r.status, 200);
    assert_eq!(r.body, b"<html>SPA</html>");

    // Traversal blocked (never leaks /etc/passwd).
    let r = get(&env, "/..%2f..%2fetc%2fpasswd", None);
    assert_ne!(r.status, 200);
    assert!(!r.body.windows(11).any(|w| w == b"/etc/passwd"));
}

// ---------------------------------------------------------------------------
// /api/* backward compatibility
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn api_backcompat_aliases() {
    let env = TestEnv::new(None, false).await;

    let r = get(&env, "/api/health", None);
    assert_eq!(r.status, 200);
    assert_eq!(r.json()["status"], Value::String("ok".into()));

    let r = get(&env, "/api/models", None);
    assert_eq!(r.status, 200);
    assert!(r.json().as_array().is_some());

    let r = post_json(
        &env,
        "/api/classify",
        None,
        &json!({ "paths": ["photo.png"] }),
    );
    assert_eq!(r.status, 200);
    assert!(r.json().as_array().map(|a| a.len() == 1).unwrap_or(false));

    let r = post_json(
        &env,
        "/api/darkroom/preview",
        None,
        &minimal_darkroom_request(),
    );
    assert_eq!(r.status, 200);
    assert!(r.json().get("film_stock_label").is_some());

    let recipe_value = serde_json::to_value(default_recipe()).expect("recipe json");
    let r = post_json(
        &env,
        "/api/recipe/export",
        None,
        &json!({ "recipe": recipe_value }),
    );
    assert_eq!(r.status, 200);
    assert!(r.json()["json"].as_str().is_some());

    let r = post_json(&env, "/api/generate", None, &recipe_value);
    assert_eq!(r.status, 200);
    assert!(r.json().get("id").is_some());
}

// ---------------------------------------------------------------------------
// Models load kinds
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn models_load_kinds() {
    let env = TestEnv::new(None, false).await;

    // dit (default kind) registers a model descriptor.
    let r = post_json(
        &env,
        "/v1/models/load",
        None,
        &json!({ "id": "m1", "path": "/tmp/ferrite_dit.safetensors" }),
    );
    assert_eq!(r.status, 200, "{:?}", r.json());
    assert_eq!(r.json()["ok"], Value::Bool(true));
    assert_eq!(r.json()["kind"], Value::String("dit".into()));
    assert!(
        r.json()["models"]
            .as_array()
            .is_some_and(|a| a.iter().any(|m| m["id"] == "m1")),
        "dit kind must list models: {:?}",
        r.json()
    );

    // Explicit dit + aux VAE/TE/seedvr2/minimax/moge2 kinds all report ok.
    for kind in ["dit", "vae", "te", "seedvr2_vae", "minimax_vae", "moge2"] {
        let r = post_json(
            &env,
            "/v1/models/load",
            None,
            &json!({ "id": format!("k-{kind}"), "path": "/tmp/x.bin", "kind": kind }),
        );
        assert_eq!(r.status, 200, "kind {kind}: {:?}", r.json());
        assert_eq!(r.json()["ok"], Value::Bool(true), "kind {kind}");
        assert_eq!(r.json()["kind"], Value::String(kind.into()));
    }

    // tokenizer with a bogus path fails cleanly (400), not a panic.
    let r = post_json(
        &env,
        "/v1/models/load",
        None,
        &json!({ "id": "tok", "path": "/tmp/missing-tokenizer.json", "kind": "tokenizer" }),
    );
    assert_eq!(r.status, 400, "{:?}", r.json());

    // library probe with a missing path falls back offline without erroring.
    let r = post_json(
        &env,
        "/v1/models/load",
        None,
        &json!({ "id": "lib", "path": "/tmp/missing-ferrite_dit.so", "kind": "library" }),
    );
    assert_eq!(r.status, 200, "{:?}", r.json());
    assert_eq!(r.json()["ok"], Value::Bool(true));

    // Unknown kind -> 400.
    let r = post_json(
        &env,
        "/v1/models/load",
        None,
        &json!({ "id": "x", "path": "/tmp/x", "kind": "nope" }),
    );
    assert_eq!(r.status, 400);

    // unload reports vram info.
    let r = post_json(&env, "/v1/models/unload", None, &json!({}));
    assert_eq!(r.status, 200);
    assert_eq!(r.json()["ok"], Value::Bool(true));
    assert!(
        r.json().get("vram").is_some(),
        "unload must return vram: {:?}",
        r.json()
    );
}

// ---------------------------------------------------------------------------
// Queued cancel survives worker drain (Cancelled->Running never resurrects)
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn queued_cancel_post_drain() {
    let env = TestEnv::new(None, false).await;

    // Block the single GPU worker on a large offline darkroom render so the FIFO backs up.
    store_test_shot(&env.state.service, "drain-shot", 3072, 3072);
    let service = Arc::clone(&env.state.service);
    let render_handle = tokio::task::spawn_blocking(move || {
        service.render_darkroom_bytes(
            "drain-shot",
            &serde_json::from_value(minimal_darkroom_request()).expect("darkroom req"),
            ferrite_studio_core::PreviewFormat::Png,
        )
    });
    tokio::time::sleep(Duration::from_millis(10)).await;

    // Flood the queue and pick a job that is still Queued when the worker drains.
    let body = json!({ "kind": "generate", "recipe": serde_json::to_value(default_recipe())
            .expect("recipe json") });
    let request: JobRequest = serde_json::from_value(body.clone()).expect("job request");
    let mut queued_id: Option<String> = None;
    for _chunk in 0..4 {
        for _ in 0..8 {
            env.state
                .jobs
                .submit(request.clone())
                .expect("submit backlog job");
        }
        queued_id = env
            .state
            .jobs
            .list()
            .into_iter()
            .rev()
            .find(|r| r.status == ferrite_server::jobs::JobStatus::Queued)
            .map(|r| r.id);
        if queued_id.is_some() {
            break;
        }
    }
    let queued_id = queued_id.expect("blocked worker must leave a queued job");

    // Cancel it over HTTP while it sits in the backlog.
    let rc = post_json(
        &env,
        &format!("/v1/jobs/{queued_id}/cancel"),
        None,
        &json!({}),
    );
    assert_eq!(rc.status, 200);
    assert_eq!(rc.json()["cancelled"], Value::Bool(true));

    // Let the render finish and the worker drain the WHOLE backlog past the cancelled job,
    // then verify its terminal state survived the drain.
    let _ = render_handle.await;
    for _ in 0..800 {
        let pending = env
            .state
            .jobs
            .list()
            .into_iter()
            .filter(|r| {
                matches!(
                    r.status,
                    ferrite_server::jobs::JobStatus::Queued
                        | ferrite_server::jobs::JobStatus::Running
                )
            })
            .count();
        if pending == 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    let rec = env.state.jobs.get(&queued_id).expect("job record");
    assert_eq!(
        rec.status,
        ferrite_server::jobs::JobStatus::Cancelled,
        "worker drain must never resurrect Cancelled -> Running/Completed"
    );
}

// ---------------------------------------------------------------------------
// Export LFI guard + percent-decoded query token + CORS/MIME
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn export_lfi_guard_percent_token_and_cors_mime() {
    let env = TestEnv::new(Some("sec-ret"), false).await;

    // --- Export LFI guard: failed export (no shot) must not read out_path. ---
    let r = post_json(
        &env,
        "/v1/export",
        Some("sec-ret"),
        &json!({
            "format": "png8",
            "out_path": "/etc/passwd",
            "recipe": serde_json::to_value(default_recipe()).expect("recipe json"),
            "download": true
        }),
    );
    assert_eq!(
        r.status,
        400,
        "failed export must 400, not read out_path: {:?}",
        r.json()
    );
    assert!(
        !r.body.windows(5).any(|w| w == b"root:"),
        "export download must never leak /etc/passwd"
    );
    // Non-download path still returns the JSON envelope with ok:false.
    let r = post_json(
        &env,
        "/v1/export",
        Some("sec-ret"),
        &json!({
            "format": "png8",
            "out_path": "/tmp/ferrite-export-lfi.bin",
            "recipe": serde_json::to_value(default_recipe()).expect("recipe json")
        }),
    );
    assert_eq!(r.status, 200);
    assert_eq!(r.json()["ok"], Value::Bool(false));

    // --- Percent-decoded ?token= on GET SSE endpoints. ---
    let body = json!({ "kind": "generate", "recipe": serde_json::to_value(default_recipe())
            .expect("recipe json") });
    let r = post_json(&env, "/v1/jobs", Some("sec-ret"), &body);
    assert_eq!(r.status, 202);
    let job_id = r.json()["id"].as_str().expect("job id").to_string();
    let mut terminal = false;
    for _ in 0..200 {
        let rg = get(&env, &format!("/v1/jobs/{job_id}"), Some("sec-ret"));
        let st = rg.json()["status"].as_str().unwrap_or("").to_string();
        if matches!(st.as_str(), "completed" | "failed" | "cancelled") {
            terminal = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(terminal, "job must reach terminal state for SSE replay");
    // %2D decodes to '-' so 'sec%2Dret' matches the key 'sec-ret'.
    let r = http_req(
        env.addr,
        "GET",
        &format!("/v1/jobs/{job_id}/events?token=sec%2Dret"),
        &[],
        None,
    );
    assert_eq!(
        r.status,
        200,
        "percent-decoded token must authenticate: {:?}",
        r.json()
    );
    // Wrong decoded token -> 401.
    let r = http_req(
        env.addr,
        "GET",
        &format!("/v1/jobs/{job_id}/events?token=sec%2DretX"),
        &[],
        None,
    );
    assert_eq!(r.status, 401);

    // --- MIME preservation + CORS expose headers. ---
    let payload: Vec<u8> = (0u8..=255).cycle().take(512).collect();
    let r = http_req(
        env.addr,
        "POST",
        "/v1/assets",
        &[
            ("Authorization".to_string(), "Bearer sec-ret".to_string()),
            ("Content-Type".to_string(), "image/png".to_string()),
            ("Origin".to_string(), "http://example.com".to_string()),
        ],
        Some(payload.clone()),
    );
    assert_eq!(r.status, 200, "{:?}", r.json());
    assert_eq!(
        r.json()["content_type"],
        Value::String("image/png".into()),
        "raw upload must keep its MIME"
    );
    assert_eq!(
        r.header("access-control-allow-origin"),
        Some("*"),
        "CORS any-origin must be advertised"
    );
    let sha = r.json()["sha256"].as_str().expect("sha").to_string();
    let r = http_req(
        env.addr,
        "GET",
        &format!("/v1/assets/{sha}"),
        &[
            ("Authorization".to_string(), "Bearer sec-ret".to_string()),
            ("Origin".to_string(), "http://example.com".to_string()),
        ],
        None,
    );
    assert_eq!(r.status, 200);
    assert_eq!(r.header("content-type"), Some("image/png"));
    assert_eq!(r.body, payload);

    // Darkroom render exposes x-darkroom-ms cross-origin.
    store_test_shot(&env.state.service, "cors-shot", 64, 64);
    let r = http_req(
        env.addr,
        "POST",
        "/v1/darkroom/render",
        &[
            ("Authorization".to_string(), "Bearer sec-ret".to_string()),
            ("Content-Type".to_string(), "application/json".to_string()),
            ("Origin".to_string(), "http://example.com".to_string()),
        ],
        Some(
            serde_json::to_vec(&json!({
                "shot_id": "cors-shot",
                "request": minimal_darkroom_request()
            }))
            .expect("json"),
        ),
    );
    // Offline engines report an honest 5xx for live grading (same contract as
    // `darkroom_render_and_shot_image_binaries`); CORS headers apply either way.
    let engine_offline = env.state.service.capabilities().engine_mode
        == ferrite_studio_core::ffi::EngineMode::Offline;
    if engine_offline {
        assert_eq!(r.status, 500, "offline darkroom: {:?}", r.json());
    } else {
        assert_eq!(r.status, 200, "{:?}", String::from_utf8_lossy(&r.body));
    }
    let expose = r.header("access-control-expose-headers").unwrap_or("");
    assert!(
        expose.to_ascii_lowercase().contains("x-darkroom-ms"),
        "CORS must expose x-darkroom-ms: {expose}"
    );
}

// ---------------------------------------------------------------------------
// Wave FD-W6c-v2: OpenAI-style endpoints forward every W6b knob into Recipe
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn wave_w6c_generation_fields_forward_into_recipe() {
    let env = TestEnv::new(None, false).await;

    // Full payload: every new optional field deserializes and maps into the Recipe.
    let body = json!({
        "prompt": "a red fox",
        "negative_prompt": "blurry",
        "width": 1024,
        "height": 1024,
        "steps": 8,
        "seed": 7,
        "guidance_mode": "apg",
        "cfg_zero_init_steps": 7,
        "apg_momentum": 0.5,
        "apg_norm_threshold": 2.0,
        "fresca_scale_low": 1.25,
        "fresca_scale_high": 0.75,
        "sampler": "heun_pp",
        "scheduler": "gits",
        "step_cache_mode": "taylorseer",
        "step_cache_threshold": 0.3,
        "step_cache_interval": 2,
        "step_cache_warmup": 1,
        "detail_daemon_amount": -0.03,
        "detail_daemon_start": 3,
        "detail_daemon_end": 6,
        "detail_daemon_bias": -0.1,
        "detail_daemon_exponent": 1.5,
        "kv_cache_load_path": "/tmp/a.fditkv",
        "kv_cache_save_path": "/tmp/b.fditkv",
        "ref_images": ["/tmp/r1.png", "/tmp/r2.png"],
        "alpha_mode": true,
        "optical_v4": true,
        "vae_despike": true,
        "tpdf_quantize": true
    });
    let r = post_json(&env, "/v1/images/generations", None, &body);
    assert_eq!(r.status, 200, "{:?}", String::from_utf8_lossy(&r.body));
    let rec = &r.json()["recipe"];
    assert_eq!(rec["prompt"], json!("a red fox"));
    assert_eq!(rec["negative_prompt"], json!("blurry"));
    assert_eq!(rec["seed"], json!(7));
    let adv = &rec["advanced"];
    assert_eq!(adv["guidance"], json!("apg"));
    assert_eq!(adv["cfg_zero_init_steps"], json!(7));
    assert!(
        (adv["apg_momentum"].as_f64().expect("apg_momentum") - 0.5f32 as f64).abs() < 1e-5,
        "apg_momentum mismatch"
    );
    assert!(
        (adv["apg_norm_threshold"]
            .as_f64()
            .expect("apg_norm_threshold")
            - 2.0f32 as f64)
            .abs()
            < 1e-5,
        "apg_norm_threshold mismatch"
    );
    assert!(
        (adv["fresca_scale_low"].as_f64().expect("fresca_scale_low") - 1.25f32 as f64).abs() < 1e-5,
        "fresca_scale_low mismatch"
    );
    assert!(
        (adv["fresca_scale_high"]
            .as_f64()
            .expect("fresca_scale_high")
            - 0.75f32 as f64)
            .abs()
            < 1e-5,
        "fresca_scale_high mismatch"
    );
    assert_eq!(adv["sampler"], json!("heun_pp"));
    assert_eq!(adv["scheduler"], json!("gits"));
    assert_eq!(adv["step_cache_mode"], json!("taylorseer"));
    assert!(
        (adv["step_cache_threshold"]
            .as_f64()
            .expect("step_cache_threshold")
            - 0.3f32 as f64)
            .abs()
            < 1e-5,
        "step_cache_threshold mismatch"
    );
    assert_eq!(adv["step_cache_interval"], json!(2));
    assert_eq!(adv["step_cache_warmup"], json!(1));
    assert!(
        (adv["detail_daemon"].as_f64().expect("detail_daemon") - -0.03f32 as f64).abs() < 1e-5,
        "detail_daemon mismatch"
    );
    assert_eq!(adv["detail_daemon_start"], json!(3));
    assert_eq!(adv["detail_daemon_end"], json!(6));
    assert!(
        (adv["detail_daemon_bias"]
            .as_f64()
            .expect("detail_daemon_bias")
            - -0.1f32 as f64)
            .abs()
            < 1e-5,
        "detail_daemon_bias mismatch"
    );
    assert!(
        (adv["detail_daemon_exponent"]
            .as_f64()
            .expect("detail_daemon_exponent")
            - 1.5f32 as f64)
            .abs()
            < 1e-5,
        "detail_daemon_exponent mismatch"
    );
    assert_eq!(adv["alpha_rgba"], json!(true));
    assert_eq!(rec["kv_cache_load_path"], json!("/tmp/a.fditkv"));
    assert_eq!(rec["kv_cache_save_path"], json!("/tmp/b.fditkv"));
    assert_eq!(rec["ref_images"], json!(["/tmp/r1.png", "/tmp/r2.png"]));
    assert_eq!(rec["optical_v4_apply"], json!(true));
    assert_eq!(rec["vae_despike"], json!(true));
    assert_eq!(rec["tpdf_quantize"], json!(true));

    // Minimal payload: absent knobs keep the FerriteRecipe defaults (backward compatible).
    let r = post_json(
        &env,
        "/v1/images/generations",
        None,
        &json!({ "prompt": "minimal" }),
    );
    assert_eq!(r.status, 200, "{:?}", String::from_utf8_lossy(&r.body));
    let rec = &r.json()["recipe"];
    let adv = &rec["advanced"];
    assert_eq!(adv["guidance"], json!("standard"));
    assert_eq!(adv["sampler"], json!("euler"));
    assert_eq!(adv["scheduler"], json!("flux2"));
    assert_eq!(adv["step_cache_mode"], json!("none"));
    assert_eq!(adv["step_cache_interval"], json!(1));
    assert_eq!(adv["detail_daemon_start"], json!(2));
    assert_eq!(adv["detail_daemon_end"], json!(3));
    assert_eq!(adv["detail_daemon_exponent"], json!(1.0));
    assert_eq!(adv["fresca_scale_low"], json!(1.0));
    assert!(rec["kv_cache_load_path"].is_null());
    assert!(rec["kv_cache_save_path"].is_null());
    assert_eq!(rec["ref_images"], json!([]));
    assert_eq!(rec["optical_v4_apply"], json!(false));

    // Unknown enum values fail closed with a 4xx (serde rejects during deserialization).
    let r = post_json(
        &env,
        "/v1/images/generations",
        None,
        &json!({ "prompt": "x", "guidance_mode": "bogus" }),
    );
    assert!(
        (400..500).contains(&r.status),
        "unknown guidance_mode must be a 4xx: {} {:?}",
        r.status,
        String::from_utf8_lossy(&r.body)
    );

    // Missing required prompt fails closed with a 4xx too.
    let r = post_json(&env, "/v1/images/generations", None, &json!({}));
    assert!(
        (400..500).contains(&r.status),
        "missing prompt must be a 4xx: {}",
        r.status
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn wave_w6c_edit_fields_forward_into_recipe() {
    let env = TestEnv::new(None, false).await;

    let body = json!({
        "prompt": "remove the dog",
        "edit_mode": "eraser",
        "mask_path": "/tmp/mask.png",
        "outpaint_pad": "harmonic",
        "edit_blend": "multiband",
        "edit_task": "object_removal",
        "ref_images": ["/tmp/ref.png"],
        "guidance_mode": "fresca",
        "fresca_scale_low": 1.1,
        "fresca_scale_high": 0.9,
        "step_cache_mode": "magcache",
        "step_cache_threshold": 0.25
    });
    let r = post_json(&env, "/v1/images/edits", None, &body);
    assert_eq!(r.status, 200, "{:?}", String::from_utf8_lossy(&r.body));
    let rec = &r.json()["recipe"];
    assert_eq!(rec["mode"], json!("edit_ref"));
    assert_eq!(rec["edit_mode"], json!("eraser"));
    assert_eq!(rec["mask_path"], json!("/tmp/mask.png"));
    assert_eq!(rec["ref_images"], json!(["/tmp/ref.png"]));
    let adv = &rec["advanced"];
    assert_eq!(adv["outpaint_pad"], json!("harmonic"));
    assert_eq!(adv["edit_blend"], json!("multiband"));
    assert_eq!(adv["edit_task"], json!("object_removal"));
    assert_eq!(adv["guidance"], json!("fresca"));
    assert!(
        (adv["fresca_scale_low"].as_f64().expect("fresca_scale_low") - 1.1f32 as f64).abs() < 1e-5,
        "fresca_scale_low mismatch"
    );
    assert!(
        (adv["fresca_scale_high"]
            .as_f64()
            .expect("fresca_scale_high")
            - 0.9f32 as f64)
            .abs()
            < 1e-5,
        "fresca_scale_high mismatch"
    );
    assert_eq!(adv["step_cache_mode"], json!("magcache"));
    assert!(
        (adv["step_cache_threshold"]
            .as_f64()
            .expect("step_cache_threshold")
            - 0.25f32 as f64)
            .abs()
            < 1e-5,
        "step_cache_threshold mismatch"
    );

    // Unknown edit_mode fails closed (strict E1-v2c parse inside recipe validation).
    let r = post_json(
        &env,
        "/v1/images/edits",
        None,
        &json!({ "prompt": "x", "edit_mode": "shrink" }),
    );
    assert_eq!(r.status, 400, "{:?}", String::from_utf8_lossy(&r.body));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn wave_w6c_upscale_color_fix_and_validation() {
    let env = TestEnv::new(None, false).await;

    // Real tiny RGB8 input file so the valid payload reaches the service layer.
    let upscale_input = std::env::temp_dir().join(format!(
        "ferrite-server-w6c-upscale-input-{}.png",
        std::process::id()
    ));
    let pixels = [128u8; 8 * 8 * 3];
    let png = ferrite_studio_core::shot_store::encode_png_rgb8(&pixels, 8, 8).expect("encode png");
    std::fs::write(&upscale_input, &png).expect("write upscale input");

    // Unknown color_fix fails closed before any GPU work.
    let r = post_json(
        &env,
        "/v1/upscale",
        None,
        &json!({ "target_width": 2048, "target_height": 2048, "color_fix": "bogus" }),
    );
    assert_eq!(r.status, 400, "{:?}", String::from_utf8_lossy(&r.body));
    let body_json = r.json();
    let msg = body_json["error"].as_str().unwrap_or("");
    assert!(msg.contains("color_fix"), "color_fix error missing: {msg}");

    // Negative noise_scale fails closed too.
    let r = post_json(
        &env,
        "/v1/upscale",
        None,
        &json!({ "target_width": 2048, "target_height": 2048, "noise_scale": -1.0 }),
    );
    assert_eq!(r.status, 400);

    // Valid payload reaches the service (offline engines report an honest 5xx for the
    // missing SeedVR2 checkpoint; live engines return 200). Never a 400 parse failure.
    let r = post_json(
        &env,
        "/v1/upscale",
        None,
        &json!({
            "target_width": 2048,
            "target_height": 2048,
            "color_fix": "adain",
            "noise_scale": 0.1,
            "seed": 3,
            "input_path": upscale_input.to_str().expect("utf8")
        }),
    );
    assert_ne!(
        r.status,
        400,
        "valid upscale payload must parse: {:?}",
        r.json()
    );
    if r.status != 200 {
        let body_json = r.json();
        let msg = body_json["error"].as_str().unwrap_or("");
        assert!(
            msg.contains("seedvr2") || msg.contains("checkpoint"),
            "unexpected upscale error: {msg}"
        );
    }
    let _ = std::fs::remove_file(&upscale_input);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn api_generate_forwards_new_recipe_fields() {
    let env = TestEnv::new(None, false).await;

    // /api/generate takes the full FerriteRecipe: new W6b fields ride along unchanged.
    let mut recipe_value = serde_json::to_value(default_recipe()).expect("recipe json");
    recipe_value["advanced"]["guidance"] = json!("cfg_zero_star");
    recipe_value["advanced"]["cfg_zero_init_steps"] = json!(4);
    recipe_value["advanced"]["step_cache_mode"] = json!("fbc");
    recipe_value["advanced"]["detail_daemon_end"] = json!(5);
    recipe_value["ref_images"] = json!(["/tmp/multi.png"]);
    recipe_value["kv_cache_save_path"] = json!("/tmp/out.fditkv");
    let r = post_json(&env, "/api/generate", None, &recipe_value);
    assert_eq!(r.status, 200, "{:?}", String::from_utf8_lossy(&r.body));
    let rec = &r.json()["recipe"];
    assert_eq!(rec["advanced"]["guidance"], json!("cfg_zero_star"));
    assert_eq!(rec["advanced"]["cfg_zero_init_steps"], json!(4));
    assert_eq!(rec["advanced"]["step_cache_mode"], json!("fbc"));
    assert_eq!(rec["advanced"]["detail_daemon_end"], json!(5));
    assert_eq!(rec["ref_images"], json!(["/tmp/multi.png"]));
    assert_eq!(rec["kv_cache_save_path"], json!("/tmp/out.fditkv"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn wave_w6c_traversal_and_ref_cap_rejected() {
    let env = TestEnv::new(None, false).await;

    // '..' traversal in kv_cache paths rejected with 400.
    let r = post_json(
        &env,
        "/v1/images/generations",
        None,
        &json!({ "prompt": "x", "kv_cache_load_path": "../a.fditkv" }),
    );
    assert_eq!(r.status, 400, "{:?}", String::from_utf8_lossy(&r.body));
    assert!(
        r.json()["error"].as_str().unwrap_or("").contains(".."),
        "traversal error missing: {:?}",
        r.json()
    );

    // '..' traversal in ref_images rejected.
    let r = post_json(
        &env,
        "/v1/images/generations",
        None,
        &json!({ "prompt": "x", "ref_images": ["../evil.png"] }),
    );
    assert_eq!(r.status, 400);

    // ref_images capped at 16.
    let many_refs: Vec<Value> = (0..17).map(|i| json!(format!("/tmp/ref{i}.png"))).collect();
    let r = post_json(
        &env,
        "/v1/images/generations",
        None,
        &json!({ "prompt": "x", "ref_images": many_refs }),
    );
    assert_eq!(r.status, 400);
    assert!(
        r.json()["error"]
            .as_str()
            .unwrap_or("")
            .contains("capped at 16"),
        "cap error missing: {:?}",
        r.json()
    );

    // '..' traversal in the edit mask path rejected.
    let r = post_json(
        &env,
        "/v1/images/edits",
        None,
        &json!({ "prompt": "x", "edit_mode": "inpaint", "mask_path": "../m.png" }),
    );
    assert_eq!(r.status, 400);

    // '..' traversal in the upscale input path rejected.
    let r = post_json(
        &env,
        "/v1/upscale",
        None,
        &json!({ "target_width": 2048, "target_height": 2048, "input_path": "../in.png" }),
    );
    assert_eq!(r.status, 400);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn wave_w7c_zimage_model_and_vae_path_forwarding() {
    let env = TestEnv::new(None, false).await;

    // model="z-image-turbo" forwards cleanly into the recipe (offline engine echoes it).
    let r = post_json(
        &env,
        "/v1/images/generations",
        None,
        &json!({ "prompt": "a red fox", "model": "z-image-turbo", "steps": 8 }),
    );
    assert_eq!(r.status, 200, "{:?}", String::from_utf8_lossy(&r.body));
    let rec = &r.json()["recipe"];
    assert_eq!(rec["model"], json!("z-image-turbo"));
    assert_eq!(rec["steps"], json!(8));

    // zimage_vae_path with '..' traversal rejected with 400.
    let r = post_json(
        &env,
        "/v1/images/generations",
        None,
        &json!({ "prompt": "x", "model": "z-image-turbo", "zimage_vae_path": "../vae.safetensors" }),
    );
    assert_eq!(r.status, 400, "{:?}", String::from_utf8_lossy(&r.body));
    assert!(
        r.json()["error"].as_str().unwrap_or("").contains(".."),
        "traversal error missing: {:?}",
        r.json()
    );

    // A clean zimage_vae_path is accepted (registered into AuxPaths, recipe still echoes).
    let r = post_json(
        &env,
        "/v1/images/generations",
        None,
        &json!({ "prompt": "x", "model": "z-image-turbo", "zimage_vae_path": "/tmp/zvae.safetensors" }),
    );
    assert_eq!(r.status, 200, "{:?}", String::from_utf8_lossy(&r.body));
    assert_eq!(r.json()["recipe"]["model"], json!("z-image-turbo"));
}

// Keep `Path` import used for signature clarity in helpers.
const _: fn(&Path) -> () = |_| ();

// ---------------------------------------------------------------------------
// Wave FD-W10c2: MoGe-2 depth endpoints (validation, honest offline 503, MCP tools)
// ---------------------------------------------------------------------------

/// 1x1 transparent PNG (valid image bytes for inline base64 payloads).
const TINY_PNG_B64: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==";

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn wave_w10c2_depth_endpoints_validation_and_offline_503() {
    let env = TestEnv::new(None, false).await;

    // Missing image source -> 400 on both /v1 and /api aliases (estimate + bokeh).
    for path in [
        "/v1/depth/estimate",
        "/api/depth/estimate",
        "/v1/depth/bokeh",
        "/api/depth/bokeh",
    ] {
        let r = post_json(&env, path, None, &json!({}));
        assert_eq!(r.status, 400, "{path}: {:?}", r.json());
    }

    // Invalid base64 payload -> 400.
    let r = post_json(
        &env,
        "/v1/depth/estimate",
        None,
        &json!({ "image_png_b64": "not-base64!!" }),
    );
    assert_eq!(r.status, 400, "{:?}", r.json());

    // Malformed sha -> 400; well-formed but unknown sha -> 404.
    let r = post_json(
        &env,
        "/v1/depth/estimate",
        None,
        &json!({ "image_sha256": "nope" }),
    );
    assert_eq!(r.status, 400, "{:?}", r.json());
    let r = post_json(
        &env,
        "/v1/depth/estimate",
        None,
        &json!({ "image_sha256": "a".repeat(64) }),
    );
    assert_eq!(r.status, 404, "{:?}", r.json());

    // Offline engine: validation passes first, then an honest 503 (never a panic / 500).
    let r = post_json(
        &env,
        "/v1/depth/estimate",
        None,
        &json!({ "image_png_b64": TINY_PNG_B64 }),
    );
    assert_eq!(r.status, 503, "{:?}", r.json());
    assert!(
        r.json()["error"].as_str().unwrap_or(".").contains("depth")
            || r.json()["error"]
                .as_str()
                .unwrap_or(".")
                .contains("library"),
        "offline estimate error must be honest: {:?}",
        r.json()
    );

    // Bokeh knob validation happens BEFORE any engine touch: bad aperture/blades -> 400 even offline.
    let r = post_json(
        &env,
        "/v1/depth/bokeh",
        None,
        &json!({ "image_png_b64": TINY_PNG_B64, "aperture_radius_px": 200.0 }),
    );
    assert_eq!(r.status, 400, "{:?}", r.json());
    assert!(
        r.json()["error"]
            .as_str()
            .unwrap_or(".")
            .contains("aperture"),
        "{:?}",
        r.json()
    );
    let r = post_json(
        &env,
        "/v1/depth/bokeh",
        None,
        &json!({ "image_png_b64": TINY_PNG_B64, "blades": 3 }),
    );
    assert_eq!(
        r.status,
        400,
        "degenerate blades must be rejected: {:?}",
        r.json()
    );
    // Nested `config` object (ComfyUI shape) is honoured for validation too.
    let r = post_json(
        &env,
        "/v1/depth/bokeh",
        None,
        &json!({ "image_png_b64": TINY_PNG_B64, "config": { "aperture_radius_px": 500.0 } }),
    );
    assert_eq!(r.status, 400, "nested config must validate: {:?}", r.json());

    // Valid knobs but offline engine -> honest 503 on bokeh as well.
    let r = post_json(
        &env,
        "/v1/depth/bokeh",
        None,
        &json!({ "image_png_b64": TINY_PNG_B64 }),
    );
    assert_eq!(r.status, 503, "{:?}", r.json());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn wave_w10c2_mcp_depth_tools_listed_and_validated() {
    let env = TestEnv::new(None, false).await;

    // tools/list advertises both depth tools with strict schemas.
    let r = post_json(
        &env,
        "/v1/mcp",
        None,
        &json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/list" }),
    );
    let resp = r.json();
    let tools = resp["result"]["tools"].as_array().expect("tools array");
    for name in ["ferrite_depth_estimate", "ferrite_depth_bokeh"] {
        let tool = tools
            .iter()
            .find(|t| t["name"] == Value::String(name.into()))
            .unwrap_or_else(|| panic!("tool {name} missing from tools/list"));
        let schema = &tool["inputSchema"];
        assert_eq!(
            schema["additionalProperties"],
            Value::Bool(false),
            "{name} schema loose"
        );
        assert!(
            schema["anyOf"].is_array(),
            "{name} schema lacks image-source anyOf"
        );
    }

    // Invocation without an image source -> isError content block (strict validation).
    let r = post_json(
        &env,
        "/v1/mcp",
        None,
        &json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/call",
                  "params": { "name": "ferrite_depth_estimate", "arguments": {} } }),
    );
    assert_eq!(r.json()["result"]["isError"], Value::Bool(true));
    let resp = r.json();
    let text = resp["result"]["content"][0]["text"]
        .as_str()
        .expect("error text");
    assert!(
        text.contains("image"),
        "missing-image error must mention image: {text}"
    );

    // Degenerate blades rejected through the MCP surface too.
    let r = post_json(
        &env,
        "/v1/mcp",
        None,
        &json!({ "jsonrpc": "2.0", "id": 3, "method": "tools/call",
                  "params": { "name": "ferrite_depth_bokeh",
                              "arguments": { "image_png_b64": TINY_PNG_B64, "blades": 3 } } }),
    );
    assert_eq!(r.json()["result"]["isError"], Value::Bool(true));
    let resp = r.json();
    let text = resp["result"]["content"][0]["text"]
        .as_str()
        .expect("error text");
    assert!(
        text.contains("blades"),
        "blades error must mention blades: {text}"
    );
}

#[test]
fn tokenizer_load_failure_exits_nonzero_with_message() {
    // Fail-fast parity with ferrite-mcp / ferrite-cli: a bad --tokenizer path must
    // abort startup instead of being silently discarded.
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_ferrite-server"))
        .arg("--tokenizer")
        .arg("/nonexistent/path/tokenizer.json")
        .output()
        .expect("spawn ferrite-server");
    assert!(
        !output.status.success(),
        "server must exit non-zero when tokenizer fails to load"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("tokenizer load failed"),
        "stderr must report the tokenizer load failure: {stderr}"
    );
}

// ---------------------------------------------------------------------------
// Wave FD-W11d: PramaLLC/BEN3 foreground matting endpoint + MCP tool
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn wave_w11d_matting_ben3_endpoint_validation_and_offline_503() {
    let env = TestEnv::new(None, false).await;

    // Missing image source -> 400 on both /v1 and /api aliases.
    for path in ["/v1/matting/ben3", "/api/matting/ben3"] {
        let r = post_json(&env, path, None, &json!({}));
        assert_eq!(r.status, 400, "{path}: {:?}", r.json());
    }

    // Invalid base64 payload -> 400; empty inline image fails closed BEFORE any engine touch.
    let r = post_json(
        &env,
        "/v1/matting/ben3",
        None,
        &json!({ "image_png_b64": "not-base64!!" }),
    );
    assert_eq!(r.status, 400, "{:?}", r.json());
    let r = post_json(
        &env,
        "/v1/matting/ben3",
        None,
        &json!({ "image_png_b64": "" }),
    );
    assert_eq!(
        r.status,
        400,
        "empty image must fail closed: {:?}",
        r.json()
    );

    // Malformed sha -> 400; well-formed but unknown sha -> 404.
    let r = post_json(
        &env,
        "/v1/matting/ben3",
        None,
        &json!({ "image_sha256": "nope" }),
    );
    assert_eq!(r.status, 400, "{:?}", r.json());
    let r = post_json(
        &env,
        "/v1/matting/ben3",
        None,
        &json!({ "image_sha256": "a".repeat(64) }),
    );
    assert_eq!(r.status, 404, "{:?}", r.json());

    // Contract aliases (`asset_id` / `image_b64`) are honoured by the same validation.
    let r = post_json(
        &env,
        "/v1/matting/ben3",
        None,
        &json!({ "asset_id": "nope" }),
    );
    assert_eq!(r.status, 400, "{:?}", r.json());

    // '..' traversal in model_path is rejected fail-closed BEFORE any engine touch.
    let r = post_json(
        &env,
        "/v1/matting/ben3",
        None,
        &json!({ "image_png_b64": TINY_PNG_B64, "model_path": "../evil.safetensors" }),
    );
    assert_eq!(
        r.status,
        400,
        "traversal model_path must 400: {:?}",
        r.json()
    );

    // Offline engine: validation passes first, then an honest 503 (never a panic / 500).
    let r = post_json(
        &env,
        "/v1/matting/ben3",
        None,
        &json!({ "image_png_b64": TINY_PNG_B64 }),
    );
    assert_eq!(r.status, 503, "{:?}", r.json());
    let msg = r.json()["error"].as_str().unwrap_or(".").to_string();
    assert!(
        msg.contains("BEN3") || msg.contains("matting") || msg.contains("library"),
        "offline matting error must be honest: {msg}"
    );

    // Auth enforcement covers the new route too.
    let auth_env = TestEnv::new(Some("secret-key"), false).await;
    let r = post_json(&auth_env, "/v1/matting/ben3", None, &json!({}));
    assert_eq!(r.status, 401, "missing token must 401: {:?}", r.json());
    let r = post_json(&auth_env, "/v1/matting/ben3", Some("wrong"), &json!({}));
    assert_eq!(r.status, 401, "wrong token must 401: {:?}", r.json());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn wave_w11d_mcp_matting_ben3_tool_listed_and_validated() {
    let env = TestEnv::new(None, false).await;

    // tools/list advertises the matting tool with a strict schema.
    let r = post_json(
        &env,
        "/v1/mcp",
        None,
        &json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/list" }),
    );
    let resp = r.json();
    let tools = resp["result"]["tools"].as_array().expect("tools array");
    assert_eq!(tools.len(), 17, "expected exactly 17 tools");
    let tool = tools
        .iter()
        .find(|t| t["name"] == Value::String("ferrite_matting_ben3".into()))
        .unwrap_or_else(|| panic!("tool ferrite_matting_ben3 missing from tools/list"));
    let schema = &tool["inputSchema"];
    assert_eq!(
        schema["additionalProperties"],
        Value::Bool(false),
        "ferrite_matting_ben3 schema loose"
    );
    assert!(
        schema["anyOf"].is_array(),
        "ferrite_matting_ben3 schema lacks image-source anyOf"
    );

    // Invocation without an image source -> isError content block (strict validation).
    let r = post_json(
        &env,
        "/v1/mcp",
        None,
        &json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/call",
                  "params": { "name": "ferrite_matting_ben3", "arguments": {} } }),
    );
    let body = r.json();
    assert_eq!(body["result"]["isError"], Value::Bool(true));
    let text = body["result"]["content"][0]["text"]
        .as_str()
        .expect("error text");
    assert!(
        text.contains("image"),
        "missing-image error must mention image: {text}"
    );

    // Valid inline image on an offline service -> honest isError (never a panic).
    let r = post_json(
        &env,
        "/v1/mcp",
        None,
        &json!({ "jsonrpc": "2.0", "id": 3, "method": "tools/call",
                  "params": { "name": "ferrite_matting_ben3",
                              "arguments": { "image_png_b64": TINY_PNG_B64 } } }),
    );
    let body = r.json();
    assert_eq!(body["result"]["isError"], Value::Bool(true));
    let text = body["result"]["content"][0]["text"]
        .as_str()
        .expect("error text");
    assert!(
        text.contains("BEN3") || text.contains("matting") || text.contains("library"),
        "offline matting tool error must be honest: {text}"
    );

    // '..' traversal in model_path is rejected through the MCP surface too (isError, no panic).
    let r = post_json(
        &env,
        "/v1/mcp",
        None,
        &json!({ "jsonrpc": "2.0", "id": 4, "method": "tools/call",
                  "params": { "name": "ferrite_matting_ben3",
                              "arguments": { "image_png_b64": TINY_PNG_B64,
                                             "model_path": "../evil.safetensors" } } }),
    );
    let body = r.json();
    assert_eq!(body["result"]["isError"], Value::Bool(true));
}

// ---------------------------------------------------------------------------
// Wave FD-W14d: cross-platform graceful shutdown (SIGINT/SIGTERM) + bounded drain guard
// ---------------------------------------------------------------------------

/// Unix-only: spawn the real `ferrite-server` binary on an ephemeral port, deliver SIGTERM,
/// and verify it logs the signal, drains gracefully, and exits with code 0 in well under 5s.
#[cfg(unix)]
#[test]
fn unix_sigterm_triggers_graceful_shutdown_and_zero_exit() {
    use std::io::BufRead;
    use std::process::{Command, Stdio};

    let assets = TempGuard::new("ferrite-server-sigterm-assets");
    let mut child = Command::new(env!("CARGO_BIN_EXE_ferrite-server"))
        .arg("--bind")
        .arg("127.0.0.1:0")
        .arg("--asset-dir")
        .arg(assets.0.display().to_string())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn ferrite-server");

    // Stream stderr line-by-line through a helper thread so we can observe the "listening"
    // announcement without deadlocking on pipe buffers, and keep the full log for assertions.
    let stderr_pipe = child.stderr.take().expect("piped stderr");
    let log = Arc::new(std::sync::Mutex::new(String::new()));
    let log_for_thread = Arc::clone(&log);
    let reader = std::thread::spawn(move || {
        let buf_reader = std::io::BufReader::new(stderr_pipe);
        for line in buf_reader.lines() {
            let Ok(line) = line else { break };
            let mut guard = log_for_thread.lock().unwrap();
            guard.push_str(&line);
            guard.push('\n');
        }
    });

    // Wait until the child announces its bound address (proves startup completed).
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    loop {
        if log.lock().unwrap().contains("listening on http://") {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "server never announced its listening address"
        );
        if let Some(status) = child.try_wait().expect("try_wait") {
            panic!("server exited before announcing listen address: {status}");
        }
        std::thread::sleep(Duration::from_millis(25));
    }

    // Give the runtime a brief moment to install the signal handlers (registration happens on
    // the first poll of the serve loop, microseconds after the listen line observed above).
    std::thread::sleep(Duration::from_millis(300));

    // Deliver SIGTERM via the standard `kill(1)` utility — no libc dependency needed.
    let pid = child.id().to_string();
    match Command::new("kill").arg("-TERM").arg(&pid).status() {
        Ok(s) if s.success() => {}
        other => panic!("failed to deliver SIGTERM to pid {pid}: {other:?}"),
    }

    // The graceful drain must complete with exit code 0 well within 5s of the signal.
    let drain_deadline = std::time::Instant::now() + Duration::from_secs(5);
    let status = loop {
        if let Some(status) = child.try_wait().expect("try_wait") {
            break status;
        }
        assert!(
            std::time::Instant::now() < drain_deadline,
            "graceful shutdown did not finish within 5s of SIGTERM"
        );
        std::thread::sleep(Duration::from_millis(25));
    };

    reader.join().expect("stderr reader thread");
    let stderr_text = log.lock().unwrap().clone();

    assert!(
        status.success(),
        "SIGTERM must yield exit code 0, got {status} (stderr: {stderr_text})"
    );
    assert!(
        stderr_text.contains("received SIGTERM"),
        "shutdown log must name the signal: {stderr_text}"
    );
    assert!(
        stderr_text.contains("starting graceful shutdown"),
        "shutdown log must announce graceful shutdown: {stderr_text}"
    );
}
