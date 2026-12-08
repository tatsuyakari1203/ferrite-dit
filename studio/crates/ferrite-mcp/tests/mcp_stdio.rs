//! Integration tests for `ferrite-mcp`: URL validation, Debug redaction, local stdio E2E, and
//! remote stdio E2E against an ephemeral `ferrite-server` (open and API-key protected).

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use clap::Parser;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

use ferrite_mcp::{
    Cli, McpBackend, RemoteClient, build_local_state, serve_stdio, validate_server_url,
};
use ferrite_server::assets::AssetStore;
use ferrite_server::{ServerConfig, ServerState, build_router};
use ferrite_studio_core::StudioService;

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_dir(prefix: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "{prefix}-{}-{}-{}",
        std::process::id(),
        nanos,
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn default_recipe() -> Value {
    serde_json::to_value(ferrite_studio_core::recipe::FerriteRecipe::default())
        .expect("serialize recipe")
}

/// Run `serve_stdio` over in-memory duplex pipes: write `inputs` (+ optional raw tail), close the
/// write side (EOF), then collect every stdout line as parsed JSON.
async fn run_stdio(backend: McpBackend, inputs: &[Value], raw_tail: &str) -> Vec<Value> {
    let cap = 4 * 1024 * 1024;
    let (srx, mut cwx) = tokio::io::duplex(cap);
    let (swx, crx) = tokio::io::duplex(cap);
    let task = tokio::spawn(async move { serve_stdio(backend, BufReader::new(srx), swx).await });

    for v in inputs {
        let line = serde_json::to_string(v).expect("serialize input");
        cwx.write_all(line.as_bytes()).await.expect("write input");
        cwx.write_all(b"\n").await.expect("write newline");
    }
    if !raw_tail.is_empty() {
        cwx.write_all(raw_tail.as_bytes())
            .await
            .expect("write raw tail");
    }
    cwx.flush().await.expect("flush");
    drop(cwx); // EOF -> server drains and exits.

    let mut reader = BufReader::new(crx);
    let mut out = Vec::new();
    let mut line = String::new();
    loop {
        line.clear();
        let n = reader.read_line(&mut line).await.expect("read line");
        if n == 0 {
            break;
        }
        out.push(serde_json::from_str::<Value>(line.trim()).expect("valid JSON line"));
    }
    task.await.expect("serve task").expect("serve ok");
    out
}

// ---------------------------------------------------------------------------
// URL validation + Debug redaction
// ---------------------------------------------------------------------------

#[test]
fn url_validation_accepts_http_https() {
    assert_eq!(
        validate_server_url("http://127.0.0.1:7865").expect("http"),
        "http://127.0.0.1:7865"
    );
    assert_eq!(
        validate_server_url("https://example.com/").expect("https"),
        "https://example.com"
    );
    assert_eq!(
        validate_server_url("http://localhost:8080///").expect("slashes"),
        "http://localhost:8080"
    );
}

#[test]
fn url_validation_rejects_bad_urls() {
    assert!(validate_server_url("ftp://host").is_err(), "ftp scheme");
    assert!(validate_server_url("file:///tmp").is_err(), "file scheme");
    assert!(
        validate_server_url("http://user:pass@host").is_err(),
        "credentials"
    );
    assert!(validate_server_url("http://host?q=1").is_err(), "query");
    assert!(validate_server_url("http://host#frag").is_err(), "fragment");
    assert!(validate_server_url("").is_err(), "empty");
    assert!(validate_server_url("not a url").is_err(), "unparseable");
}

#[test]
fn debug_redacts_api_key() {
    let cli = Cli::try_parse_from([
        "ferrite-mcp",
        "--server",
        "http://127.0.0.1:9",
        "--api-key",
        "super-secret",
    ])
    .expect("parse cli");
    let dbg = format!("{cli:?}");
    assert!(!dbg.contains("super-secret"), "api key leaked: {dbg}");
    assert!(
        dbg.contains("<redacted>"),
        "missing redaction marker: {dbg}"
    );
}

#[test]
fn malformed_model_spec_errors() {
    let cli = Cli::try_parse_from(["ferrite-mcp", "--model", "bad-spec"]).expect("parse cli");
    assert!(
        build_local_state(&cli).is_err(),
        "malformed ID=PATH must error"
    );
}

// ---------------------------------------------------------------------------
// Local mode E2E
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn local_stdio_e2e() {
    let dir = temp_dir("ferrite-mcp-test-local");
    let cli = Cli::try_parse_from([
        "ferrite-mcp",
        "--asset-dir",
        dir.to_str().expect("utf8 dir"),
        "--max-asset-mb",
        "64",
    ])
    .expect("parse cli");
    let backend = McpBackend::Local(build_local_state(&cli).expect("local state"));

    let recipe = default_recipe();
    let inputs = vec![
        json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} }),
        json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
        json!({ "jsonrpc": "2.0", "id": 2, "method": "ping" }),
        json!({ "jsonrpc": "2.0", "id": 3, "method": "tools/list" }),
        json!({ "jsonrpc": "2.0", "id": 4, "method": "tools/call",
                "params": { "name": "ferrite_health", "arguments": {} } }),
        json!({ "jsonrpc": "2.0", "id": 5, "method": "tools/call",
                "params": { "name": "ferrite_list_models", "arguments": {} } }),
        json!({ "jsonrpc": "2.0", "id": 6, "method": "tools/call",
                "params": { "name": "ferrite_generate", "arguments": { "recipe": recipe } } }),
        json!({ "jsonrpc": "2.0", "id": 7, "method": "tools/call",
                "params": { "name": "nope", "arguments": {} } }),
    ];
    // A whitespace-only line (skipped) and an invalid JSON line (-32700).
    let out = run_stdio(backend, &inputs, "\n   \nnot-json\n").await;

    // initialize + ping + tools/list + 3 tool calls + unknown-tool error + parse error = 8 lines;
    // `notifications/initialized` and blank lines produce NOTHING on stdout.
    assert_eq!(out.len(), 8, "unexpected stdout lines: {out:#?}");

    assert_eq!(out[0]["id"], json!(1));
    assert_eq!(out[0]["result"]["protocolVersion"], json!("2024-11-05"));
    assert_eq!(
        out[0]["result"]["serverInfo"]["name"],
        json!("ferrite-server")
    );

    assert_eq!(out[1]["id"], json!(2));
    assert_eq!(out[1]["result"], json!({}));

    let tools = out[2]["result"]["tools"].as_array().expect("tools array");
    assert_eq!(tools.len(), 8, "expected exactly 8 tools");
    for t in tools {
        let name = t["name"].as_str().expect("tool name");
        assert!(name.starts_with("ferrite_"), "tool {name} not ferrite_*");
    }

    assert_eq!(out[3]["id"], json!(4));
    assert_eq!(out[3]["result"]["isError"], json!(false));
    assert_eq!(out[4]["id"], json!(5));
    assert_eq!(out[4]["result"]["isError"], json!(false));
    assert_eq!(out[5]["id"], json!(6));
    assert_eq!(out[5]["result"]["isError"], json!(false));
    let text = out[5]["result"]["content"][0]["text"]
        .as_str()
        .expect("text");
    assert!(text.contains("queued"), "generate must queue a job: {text}");

    assert_eq!(out[6]["id"], json!(7));
    assert_eq!(
        out[6]["error"]["code"],
        json!(-32602),
        "unknown tool must be -32602"
    );

    assert_eq!(out[7]["id"], json!(null));
    assert_eq!(
        out[7]["error"]["code"],
        json!(-32700),
        "invalid JSON must be -32700"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// Remote mode E2E against ephemeral ferrite-server
// ---------------------------------------------------------------------------

async fn spawn_server(api_key: Option<&str>) -> SocketAddr {
    let dir = temp_dir("ferrite-mcp-test-remote");
    let service = Arc::new(StudioService::new_auto());
    let assets = Arc::new(AssetStore::new(dir.clone(), 64 * 1024 * 1024).expect("asset store"));
    let config = ServerConfig {
        api_key: api_key.map(str::to_string),
        asset_dir: dir,
        max_asset_bytes: 64 * 1024 * 1024,
        ..Default::default()
    };
    let state = ServerState::new(service, assets, Arc::new(config));
    let app = build_router(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral");
    let addr = listener.local_addr().expect("local addr");
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve");
    });
    addr
}

fn remote_inputs(recipe: &Value) -> Vec<Value> {
    vec![
        json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} }),
        json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
        json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" }),
        json!({ "jsonrpc": "2.0", "id": 3, "method": "tools/call",
                "params": { "name": "ferrite_health", "arguments": {} } }),
        json!({ "jsonrpc": "2.0", "id": 4, "method": "tools/call",
                "params": { "name": "ferrite_generate", "arguments": { "recipe": recipe } } }),
    ]
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn remote_stdio_open_server() {
    let addr = spawn_server(None).await;
    let backend =
        McpBackend::Remote(RemoteClient::new(&format!("http://{addr}"), None).expect("client"));
    let out = run_stdio(backend, &remote_inputs(&default_recipe()), "").await;

    // initialize + tools/list + health + generate = 4 lines (notification silent).
    assert_eq!(out.len(), 4, "unexpected stdout lines: {out:#?}");
    assert_eq!(out[0]["result"]["protocolVersion"], json!("2024-11-05"));
    assert_eq!(
        out[0]["result"]["serverInfo"]["name"],
        json!("ferrite-server")
    );
    let tools = out[1]["result"]["tools"].as_array().expect("tools array");
    assert_eq!(tools.len(), 8);
    assert_eq!(out[2]["result"]["isError"], json!(false));
    assert_eq!(out[3]["result"]["isError"], json!(false));
    let text = out[3]["result"]["content"][0]["text"]
        .as_str()
        .expect("text");
    assert!(text.contains("queued"), "generate must queue a job: {text}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn remote_stdio_protected_server() {
    let key = "topsecret-key";
    let addr = spawn_server(Some(key)).await;
    let base = format!("http://{addr}");

    // Valid key: initialize + tools/call succeed.
    let backend =
        McpBackend::Remote(RemoteClient::new(&base, Some(key.to_string())).expect("client"));
    let out = run_stdio(backend, &remote_inputs(&default_recipe()), "").await;
    assert_eq!(out.len(), 4, "valid key must succeed: {out:#?}");
    for line in &out {
        assert!(line.get("error").is_none(), "unexpected error: {line}");
    }

    // Wrong key: requests with an id get -32000; notifications stay silent; key never leaks.
    let backend = McpBackend::Remote(
        RemoteClient::new(&base, Some("wrong-key".to_string())).expect("client"),
    );
    let inputs = vec![
        json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} }),
        json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
    ];
    let out = run_stdio(backend, &inputs, "").await;
    assert_eq!(out.len(), 1, "only the id'd request may error: {out:#?}");
    assert_eq!(out[0]["id"], json!(1), "id must be preserved");
    assert_eq!(out[0]["error"]["code"], json!(-32000));
    let msg = out[0]["error"]["message"].as_str().expect("message");
    assert!(!msg.contains(key), "api key leaked in error: {msg}");

    // Missing key: same sanitized -32000 behavior.
    let backend = McpBackend::Remote(RemoteClient::new(&base, None).expect("client"));
    let out = run_stdio(backend, &inputs, "").await;
    assert_eq!(out.len(), 1);
    assert_eq!(out[0]["error"]["code"], json!(-32000));
    let msg = out[0]["error"]["message"].as_str().expect("message");
    assert!(!msg.contains(key), "api key leaked in error: {msg}");
}
