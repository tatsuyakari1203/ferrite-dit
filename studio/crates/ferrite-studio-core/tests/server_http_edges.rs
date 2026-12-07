//! Pure-CPU integration tests for the real `ferrite_studio_core::server` HTTP API.
//!
//! Every test binds `LocalHttpServer` to `127.0.0.1:0` (ephemeral port) and uses
//! explicit 2s read/write socket timeouts so no test can ever hang. No GPU/DLL
//! calls: the service is built from `DynamicEngine::offline`, which never loads
//! any dynamic library.

#![deny(clippy::all)]

use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Arc;
use std::time::Duration;

use ferrite_studio_core::StudioService;
use ferrite_studio_core::ffi::DynamicEngine;
use ferrite_studio_core::recipe::FerriteRecipe;
use ferrite_studio_core::server::LocalHttpServer;
use serde_json::Value;

const TIMEOUT: Duration = Duration::from_secs(2);

fn offline_service() -> Arc<StudioService> {
    Arc::new(StudioService::with_engine(DynamicEngine::offline(
        "http edges test",
    )))
}

/// Send a raw HTTP/1.1 request over a fresh loopback socket with hard 2s
/// timeouts; returns `(status_code, response_headers, response_body)`.
fn raw_http(addr: std::net::SocketAddr, request: &str) -> (u16, String, String) {
    let mut stream = TcpStream::connect(addr).expect("connect to local server");
    stream
        .set_read_timeout(Some(TIMEOUT))
        .expect("read timeout");
    stream
        .set_write_timeout(Some(TIMEOUT))
        .expect("write timeout");
    stream.write_all(request.as_bytes()).expect("write request");
    let mut resp = String::new();
    stream.read_to_string(&mut resp).expect("read response");
    let (head, body) = resp.split_once("\r\n\r\n").expect("head/body split");
    let code: u16 = head
        .lines()
        .next()
        .expect("status line")
        .split_whitespace()
        .nth(1)
        .expect("status code")
        .parse()
        .expect("numeric status code");
    (code, head.to_string(), body.to_string())
}

fn get_request(path: &str) -> String {
    format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
}

fn post_json(path: &str, body: &str) -> String {
    format!(
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
}

fn json_body(body: &str) -> Value {
    serde_json::from_str(body).expect("response is valid JSON")
}

fn spawn_server() -> LocalHttpServer {
    LocalHttpServer::spawn(offline_service(), 0).expect("spawn server on ephemeral port")
}

#[test]
fn health_endpoint_returns_200_json() {
    let mut srv = spawn_server();
    let (code, _head, body) = raw_http(srv.addr(), &get_request("/api/health"));
    assert_eq!(code, 200);
    let val = json_body(&body);
    assert_eq!(val["status"], "ok");
    assert_eq!(val["engine_mode"], "offline");
    srv.stop();
}

#[test]
fn models_listing_returns_200_json_array() {
    let mut srv = spawn_server();
    let (code, _head, body) = raw_http(srv.addr(), &get_request("/api/models"));
    assert_eq!(code, 200);
    let val = json_body(&body);
    let arr = val.as_array().expect("models is a JSON array");
    assert!(arr.len() >= 6, "expected at least 6 model descriptors");
    for m in arr {
        assert!(m["id"].is_string());
        assert!(m["label"].is_string());
    }
    srv.stop();
}

#[test]
fn capabilities_endpoint_returns_200_json() {
    let mut srv = spawn_server();
    let (code, _head, body) = raw_http(srv.addr(), &get_request("/api/capabilities"));
    assert_eq!(code, 200);
    let val = json_body(&body);
    assert_eq!(val["engine_mode"], "offline");
    assert_eq!(val["core_dit"], false);
    srv.stop();
}

#[test]
fn unknown_route_returns_404_json_error() {
    let mut srv = spawn_server();
    let (code, _head, body) = raw_http(srv.addr(), &get_request("/api/definitely-not-a-route"));
    assert_eq!(code, 404);
    let val = json_body(&body);
    assert!(
        val["error"]
            .as_str()
            .unwrap_or("")
            .contains("unknown route")
    );
    srv.stop();
}

#[test]
fn wrong_method_on_post_route_is_rejected_with_json_error() {
    // The router has no dedicated 405 path: an unsupported (method, route) pair
    // falls through to the 404 branch with a descriptive JSON error.
    let mut srv = spawn_server();
    let req = format!("GET /api/classify HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    let (code, _head, body) = raw_http(srv.addr(), &req);
    assert_eq!(code, 404);
    let val = json_body(&body);
    assert!(
        val["error"]
            .as_str()
            .unwrap_or("")
            .contains("unknown route GET /api/classify")
    );
    srv.stop();
}

#[test]
fn malformed_json_body_yields_400_without_panic() {
    let mut srv = spawn_server();
    let (code, _head, body) = raw_http(srv.addr(), &post_json("/api/classify", "{not json"));
    assert_eq!(code, 400);
    let val = json_body(&body);
    assert!(
        val["error"]
            .as_str()
            .unwrap_or("")
            .starts_with("invalid JSON")
    );

    // Truncated object body must also be handled gracefully.
    let (code2, _head2, body2) = raw_http(srv.addr(), &post_json("/api/classify", "{\"paths\": ["));
    assert_eq!(code2, 400);
    assert!(json_body(&body2)["error"].is_string());
    srv.stop();
}

#[test]
fn post_without_json_content_type_returns_415() {
    let mut srv = spawn_server();
    let req = "POST /api/classify HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 15\r\nConnection: close\r\n\r\n{\"paths\": []}x";
    let (code, _head, body) = raw_http(srv.addr(), req);
    assert_eq!(code, 415);
    assert!(json_body(&body)["error"].is_string());
    srv.stop();
}

#[test]
fn cors_preflight_for_tauri_origin_returns_204_with_headers() {
    let mut srv = spawn_server();
    let req = "OPTIONS /api/generate HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: tauri://localhost\r\nConnection: close\r\n\r\n";
    let (code, head, _body) = raw_http(srv.addr(), req);
    assert_eq!(code, 204);
    assert!(head.contains("Access-Control-Allow-Origin: tauri://localhost"));
    assert!(head.contains("Vary: Origin"));
    assert!(head.contains("Access-Control-Allow-Methods"));
    srv.stop();
}

#[test]
fn loopback_origin_gets_cors_headers_on_normal_response() {
    let mut srv = spawn_server();
    let body = "{\"paths\": []}";
    let req = format!(
        "POST /api/classify HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://127.0.0.1:1420\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let (code, head, resp_body) = raw_http(srv.addr(), &req);
    assert_eq!(code, 200);
    assert!(head.contains("Access-Control-Allow-Origin: http://127.0.0.1:1420"));
    assert!(head.contains("Vary: Origin"));
    assert_eq!(resp_body.trim(), "[]");
    srv.stop();
}

#[test]
fn disallowed_origin_is_forbidden_with_403_json() {
    let mut srv = spawn_server();
    let body = "{\"paths\": []}";
    let req = format!(
        "POST /api/classify HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: https://evil.example.com\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let (code, _head, resp_body) = raw_http(srv.addr(), &req);
    assert_eq!(code, 403);
    assert!(json_body(&resp_body)["error"].is_string());
    srv.stop();
}

#[test]
fn transfer_encoding_chunked_returns_501() {
    let mut srv = spawn_server();
    let req = "POST /api/classify HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n0\r\n\r\n";
    let (code, _head, body) = raw_http(srv.addr(), req);
    assert_eq!(code, 501);
    assert!(json_body(&body)["error"].is_string());
    srv.stop();
}

#[test]
fn recipe_export_import_roundtrip_over_http() {
    let mut srv = spawn_server();
    let recipe = FerriteRecipe {
        prompt: "http edges portrait".into(),
        seed: 4242,
        ..FerriteRecipe::default()
    };
    let export_body = serde_json::to_string(&serde_json::json!({ "recipe": recipe })).unwrap();
    let (code, _head, body) = raw_http(srv.addr(), &post_json("/api/recipe/export", &export_body));
    assert_eq!(code, 200);
    let recipe_json = json_body(&body)["json"]
        .as_str()
        .expect("exported json string")
        .to_string();

    let import_body = serde_json::to_string(&serde_json::json!({ "json": recipe_json })).unwrap();
    let (code2, _head2, body2) =
        raw_http(srv.addr(), &post_json("/api/recipe/import", &import_body));
    assert_eq!(code2, 200);
    let imported = json_body(&body2);
    assert_eq!(imported["seed"], 4242);
    assert_eq!(imported["prompt"], "http edges portrait");
    srv.stop();
}

#[test]
fn classify_endpoint_accepts_valid_request() {
    let mut srv = spawn_server();
    let (code, _head, body) = raw_http(srv.addr(), &post_json("/api/classify", "{\"paths\": []}"));
    assert_eq!(code, 200);
    assert!(json_body(&body).is_array());
    srv.stop();
}

#[test]
fn server_binds_loopback_ephemeral_port_and_base_url_matches() {
    let srv = spawn_server();
    let addr = srv.addr();
    assert!(addr.ip().is_loopback());
    assert_eq!(addr.ip().to_string(), "127.0.0.1");
    assert_ne!(addr.port(), 0, "ephemeral port must be assigned by the OS");
    assert_eq!(srv.base_url(), format!("http://{addr}"));
}

#[test]
fn clean_drop_without_explicit_stop_leaves_no_hanging_server() {
    // Drop without calling stop(): Drop must join the accept thread cleanly.
    let addr = {
        let srv = spawn_server();
        let addr = srv.addr();
        let (code, _head, _body) = raw_http(addr, &get_request("/api/health"));
        assert_eq!(code, 200);
        addr
    }; // `srv` dropped here -> stop() + join.

    // A subsequent server on a fresh ephemeral port must still work, proving the
    // previous one released its thread and socket without deadlock.
    let mut srv2 = spawn_server();
    let (code, _head, body) = raw_http(srv2.addr(), &get_request("/api/health"));
    assert_eq!(code, 200);
    assert_eq!(json_body(&body)["status"], "ok");
    assert_ne!(srv2.addr().port(), addr.port());
    srv2.stop();
}
