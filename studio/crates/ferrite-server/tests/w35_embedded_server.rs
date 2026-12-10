//! Wave FD-S3 embedded loopback server integration tests: ephemeral `127.0.0.1:0` bind, per-launch
//! 64-hex Bearer auth gating, real TCP/HTTP roundtrips (health / shots import / histogram / Pro Color
//! Grade JSON), and clean explicit `shutdown()` + `Drop` teardown. Zero GPU required — every test runs
//! against a deterministic offline `StudioService`. Raw HTTP/1.1 over `std::net::TcpStream` (no reqwest).

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use serde_json::{Value, json};

use ferrite_server::embedded::EmbeddedServerHandle;
use ferrite_studio_core::StudioService;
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

impl Drop for TempGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn uuid_like_suffix() -> u128 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0)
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

fn addr_of(handle: &EmbeddedServerHandle) -> SocketAddr {
    let info = handle.info();
    format!("127.0.0.1:{}", info.port)
        .parse()
        .expect("loopback addr parse")
}

fn bearer(token: &str) -> (String, String) {
    ("Authorization".to_string(), format!("Bearer {token}"))
}

fn gray_png(w: u32, h: u32) -> Vec<u8> {
    encode_png_rgb8(&vec![90u8; (w * h * 3) as usize], w, h).expect("png encode")
}

fn offline_service() -> Arc<StudioService> {
    Arc::new(StudioService::new_offline())
}

// ---------------------------------------------------------------------------
// (a) Ephemeral loopback bind + per-launch token shape
// ---------------------------------------------------------------------------

#[test]
fn spawn_none_binds_ephemeral_loopback_with_64hex_token() {
    let mut handle = EmbeddedServerHandle::spawn(offline_service(), None).expect("spawn ephemeral");
    let info = handle.info();
    assert!(info.port > 0, "OS must assign a real ephemeral port");
    assert_eq!(info.url, format!("http://127.0.0.1:{}", info.port));
    assert_eq!(info.token.len(), 64);
    assert!(info.token.chars().all(|c| c.is_ascii_hexdigit()));
    assert!(info.ready);
    handle.shutdown();
}

#[test]
fn spawn_some_zero_also_binds_ephemeral_and_tokens_are_unique_per_launch() {
    let mut a = EmbeddedServerHandle::spawn(offline_service(), Some(0)).expect("spawn A");
    let mut b = EmbeddedServerHandle::spawn(offline_service(), Some(0)).expect("spawn B");
    assert!(a.info().port > 0);
    assert!(b.info().port > 0);
    assert_ne!(
        a.info().token,
        b.info().token,
        "token must be fresh per launch"
    );
    a.shutdown();
    b.shutdown();
}

// ---------------------------------------------------------------------------
// (b) Real TCP/HTTP: public health + Bearer-gated /v1/shots
// ---------------------------------------------------------------------------

#[test]
fn health_is_public_and_shots_requires_bearer_token() {
    let mut handle = EmbeddedServerHandle::spawn(offline_service(), None).expect("spawn");
    let addr = addr_of(&handle);
    let token = handle.info().token;

    let r = http_req(addr, "GET", "/v1/health", &[], None);
    assert_eq!(r.status, 200, "health failed: {:?}", r.json());
    assert!(r.json().is_object(), "health must return a JSON object");

    let r = http_req(addr, "GET", "/v1/shots", &[], None);
    assert_eq!(r.status, 401, "shots without Bearer must be 401");

    let r = http_req(addr, "GET", "/v1/shots", &[bearer(&token)], None);
    assert_eq!(r.status, 200, "shots with Bearer failed: {:?}", r.json());
    assert!(
        r.json()["ids"].is_array(),
        "shots list must expose an 'ids' JSON array"
    );

    let r = http_req(addr, "GET", "/v1/shots", &[bearer("deadbeef")], None);
    assert_eq!(r.status, 401, "wrong Bearer token must be 401");

    handle.shutdown();
}

#[test]
fn cors_preflight_allows_vite_dev_origin() {
    let mut handle = EmbeddedServerHandle::spawn(offline_service(), None).expect("spawn");
    let addr = addr_of(&handle);

    // tauri dev serves the frontend from the Vite dev server on :1420 — the embedded server must
    // answer the CORS preflight with Access-Control-Allow-Origin for that origin.
    let r = http_req(
        addr,
        "OPTIONS",
        "/v1/shots",
        &[
            ("Origin".to_string(), "http://127.0.0.1:1420".to_string()),
            (
                "Access-Control-Request-Method".to_string(),
                "GET".to_string(),
            ),
        ],
        None,
    );
    assert_eq!(
        r.header("access-control-allow-origin"),
        Some("http://127.0.0.1:1420")
    );

    handle.shutdown();
}

// ---------------------------------------------------------------------------
// (c) End-to-end roundtrip: import -> histogram -> Pro Color Grade JSON
// ---------------------------------------------------------------------------

#[test]
fn import_histogram_grade_json_roundtrip_over_embedded_loopback() {
    let guard = TempGuard::new("ferrite-w35-roundtrip");
    let png_path = guard.0.join("photo.png");
    std::fs::write(&png_path, gray_png(8, 8)).expect("write png fixture");

    let mut handle = EmbeddedServerHandle::spawn(offline_service(), None).expect("spawn");
    let addr = addr_of(&handle);
    let token = handle.info().token;

    // POST /v1/shots/import (JSON path form) with Bearer auth.
    let body = serde_json::to_vec(&json!({ "path": png_path.to_string_lossy() })).expect("json");
    let r = http_req(
        addr,
        "POST",
        "/v1/shots/import",
        &[
            ("Content-Type".to_string(), "application/json".to_string()),
            bearer(&token),
        ],
        Some(body),
    );
    assert_eq!(r.status, 200, "import failed: {:?}", r.json());
    let shot_id = r.json()["shot_id"].as_str().expect("shot_id").to_string();
    assert!(!shot_id.is_empty());

    // GET /v1/shots/{id}/histogram with Bearer auth.
    let r = http_req(
        addr,
        "GET",
        &format!("/v1/shots/{shot_id}/histogram"),
        &[bearer(&token)],
        None,
    );
    assert_eq!(r.status, 200, "histogram failed: {:?}", r.json());
    assert!(r.json().is_object(), "histogram must be a JSON object");

    // POST /v1/darkroom/grade-json with Bearer auth (identity grade).
    let body = serde_json::to_vec(&json!({ "shot_id": shot_id, "grade": {} })).expect("json");
    let r = http_req(
        addr,
        "POST",
        "/v1/darkroom/grade-json",
        &[
            ("Content-Type".to_string(), "application/json".to_string()),
            bearer(&token),
        ],
        Some(body),
    );
    assert_eq!(r.status, 200, "grade-json failed: {:?}", r.json());

    handle.shutdown();
}

// ---------------------------------------------------------------------------
// (d) Clean explicit shutdown + Drop teardown (no hangs)
// ---------------------------------------------------------------------------

#[test]
fn explicit_shutdown_and_drop_complete_cleanly() {
    let mut handle = EmbeddedServerHandle::spawn(offline_service(), None).expect("spawn");
    let addr = addr_of(&handle);

    // Sanity: server answers while alive.
    let r = http_req(addr, "GET", "/v1/health", &[], None);
    assert_eq!(r.status, 200);

    handle.shutdown();
    // Idempotent: second shutdown is a no-op and must not hang or panic.
    handle.shutdown();

    // Drop without an explicit shutdown must also tear the listener down cleanly.
    let handle2 = EmbeddedServerHandle::spawn(offline_service(), None).expect("spawn 2");
    let addr2 = addr_of(&handle2);
    drop(handle2);

    // Both ports must now refuse connections (listeners closed by shutdown/Drop).
    assert!(
        TcpStream::connect(addr).is_err(),
        "port {} still open after shutdown",
        addr.port()
    );
    assert!(
        TcpStream::connect(addr2).is_err(),
        "port {} still open after drop",
        addr2.port()
    );

    // A fresh spawn still works after prior teardowns.
    let mut handle3 = EmbeddedServerHandle::spawn(offline_service(), None).expect("spawn 3");
    assert!(handle3.info().ready);
    handle3.shutdown();
}
