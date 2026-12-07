//! Minimal, zero-extra-dependency `127.0.0.1` local JSON/HTTP API sharing `Arc<StudioService>`.
//!
//! Endpoints:
//! - `GET  /api/health`
//! - `GET  /api/capabilities`
//! - `GET  /api/models`
//! - `POST /api/classify`
//! - `POST /api/generate`
//! - `POST /api/darkroom/preview`
//! - `POST /api/lora/dry-run`
//! - `POST /api/lora/fold`
//! - `POST /api/recipe/export`
//! - `POST /api/recipe/import`
//! - `POST /api/export`

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use serde::de::DeserializeOwned;
use serde_json::{Value, json};

use crate::{
    ClassifyRequest, DarkroomPreviewRequest, ExportImageRequest, LoraDryRunRequest,
    LoraFoldRequest, RecipeExportRequest, RecipeImportRequest, StudioService,
    recipe::FerriteRecipe,
};

/// Upper bound on inbound JSON request bodies (`16 MiB`) to prevent local OOM abuse.
const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;
const MAX_HEADER_LINES: usize = 64;

/// Handle to a running background `127.0.0.1` HTTP API server. Shuts down cleanly on `stop()`/`Drop`.
pub struct LocalHttpServer {
    addr: SocketAddr,
    stop_flag: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl LocalHttpServer {
    /// Bind and spawn the local HTTP API on `127.0.0.1:<port>` (`port = 0` picks an ephemeral port).
    pub fn spawn(service: Arc<StudioService>, port: u16) -> std::io::Result<Self> {
        let listener = TcpListener::bind(("127.0.0.1", port))?;
        let addr = listener.local_addr()?;
        listener.set_nonblocking(true)?;
        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_clone = Arc::clone(&stop_flag);

        let join = thread::Builder::new()
            .name("ferrite-studio-http".into())
            .spawn(move || {
                while !stop_clone.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((stream, _peer)) => {
                            let svc = Arc::clone(&service);
                            let _ = thread::Builder::new()
                                .name("ferrite-studio-req".into())
                                .spawn(move || {
                                    let _ = handle_connection(stream, &svc);
                                });
                        }
                        Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(15));
                        }
                        Err(_) => break,
                    }
                }
            })?;

        Ok(Self {
            addr,
            stop_flag,
            join: Some(join),
        })
    }

    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    pub fn base_url(&self) -> String {
        format!("http://{}", self.addr)
    }

    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::Relaxed);
        if let Some(h) = self.join.take() {
            let _ = h.join();
        }
    }
}

impl Drop for LocalHttpServer {
    fn drop(&mut self) {
        self.stop();
    }
}

fn is_allowed_origin(origin: &str) -> bool {
    origin.starts_with("http://127.0.0.1")
        || origin.starts_with("http://localhost")
        || origin == "tauri://localhost"
        || origin == "http://tauri.localhost"
        || origin == "https://tauri.localhost"
}

fn handle_connection(mut stream: TcpStream, svc: &StudioService) -> std::io::Result<()> {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));

    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    if reader.read_line(&mut request_line)? == 0 {
        return Ok(());
    }
    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        return write_json(
            &mut stream,
            400,
            "Bad Request",
            None,
            &json!({"error": "malformed request line"}),
        );
    }
    let method = parts[0];
    let target = parts[1].split('?').next().unwrap_or(parts[1]);

    let mut content_len: usize = 0;
    let mut origin: Option<String> = None;
    for _ in 0..MAX_HEADER_LINES {
        let mut line = String::new();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let vt = v.trim();
            if kl == "content-length" {
                content_len = vt.parse::<usize>().unwrap_or(usize::MAX);
            } else if kl == "origin" && is_allowed_origin(vt) {
                origin = Some(vt.to_string());
            }
        }
    }

    if method == "OPTIONS" {
        return write_cors_preflight(&mut stream, origin.as_deref());
    }

    if content_len > MAX_BODY_BYTES {
        return write_json(
            &mut stream,
            413,
            "Payload Too Large",
            origin.as_deref(),
            &json!({"error": "request body exceeds 16 MiB limit"}),
        );
    }

    let mut body = vec![0u8; content_len];
    if content_len > 0 {
        reader.read_exact(&mut body)?;
    }

    let (status, reason, payload) = dispatch(method, target, &body, svc);
    write_json(&mut stream, status, reason, origin.as_deref(), &payload)
}

fn parse_body<T: DeserializeOwned>(body: &[u8]) -> Result<T, (u16, &'static str, Value)> {
    serde_json::from_slice(body).map_err(|e| {
        (
            400,
            "Bad Request",
            json!({"error": format!("invalid JSON: {e}")}),
        )
    })
}

fn dispatch(
    method: &str,
    path: &str,
    body: &[u8],
    svc: &StudioService,
) -> (u16, &'static str, Value) {
    match (method, path) {
        ("GET", "/api/health") => (200, "OK", json!(svc.health())),
        ("GET", "/api/capabilities") => (200, "OK", json!(svc.capabilities())),
        ("GET", "/api/models") => (200, "OK", json!(svc.list_models())),
        ("POST", "/api/classify") => match parse_body::<ClassifyRequest>(body) {
            Ok(req) => (200, "OK", json!(svc.classify_files(&req.paths))),
            Err(e) => e,
        },
        ("POST", "/api/generate") => match parse_body::<FerriteRecipe>(body) {
            Ok(recipe) => match svc.generate(recipe) {
                Ok(resp) => (200, "OK", json!(resp)),
                Err(e) => (400, "Bad Request", json!({"error": e.to_string()})),
            },
            Err(e) => e,
        },
        ("POST", "/api/darkroom/preview") => match parse_body::<DarkroomPreviewRequest>(body) {
            Ok(req) => (200, "OK", json!(svc.darkroom_preview(&req))),
            Err(e) => e,
        },
        ("POST", "/api/lora/dry-run") => match parse_body::<LoraDryRunRequest>(body) {
            Ok(req) => (200, "OK", json!(svc.lora_dry_run(&req))),
            Err(e) => e,
        },
        ("POST", "/api/lora/fold") => match parse_body::<LoraFoldRequest>(body) {
            Ok(req) => (200, "OK", json!(svc.lora_fold(&req))),
            Err(e) => e,
        },
        ("POST", "/api/recipe/export") => match parse_body::<RecipeExportRequest>(body) {
            Ok(req) => match svc.export_recipe(&req) {
                Ok(resp) => (200, "OK", json!(resp)),
                Err(e) => (400, "Bad Request", json!({"error": e.to_string()})),
            },
            Err(e) => e,
        },
        ("POST", "/api/recipe/import") => match parse_body::<RecipeImportRequest>(body) {
            Ok(req) => match svc.import_recipe(&req) {
                Ok(recipe) => (200, "OK", json!(recipe)),
                Err(e) => (400, "Bad Request", json!({"error": e.to_string()})),
            },
            Err(e) => e,
        },
        ("POST", "/api/export") => match parse_body::<ExportImageRequest>(body) {
            Ok(req) => match svc.export_image(&req) {
                Ok(resp) => (200, "OK", json!(resp)),
                Err(e) => (400, "Bad Request", json!({"error": e.to_string()})),
            },
            Err(e) => e,
        },
        _ => (
            404,
            "Not Found",
            json!({"error": format!("unknown route {method} {path}")}),
        ),
    }
}

fn write_cors_preflight(stream: &mut TcpStream, origin: Option<&str>) -> std::io::Result<()> {
    let mut hdr = String::from(
        "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type\r\nContent-Length: 0\r\nConnection: close\r\n",
    );
    if let Some(orig) = origin {
        hdr.push_str(&format!("Access-Control-Allow-Origin: {orig}\r\n"));
    }
    hdr.push_str("\r\n");
    stream.write_all(hdr.as_bytes())
}

fn write_json(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    origin: Option<&str>,
    value: &Value,
) -> std::io::Result<()> {
    let bytes = serde_json::to_vec(value).unwrap_or_else(|_| b"{}".to_vec());
    let mut hdr = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n",
        bytes.len()
    );
    if let Some(orig) = origin {
        hdr.push_str(&format!("Access-Control-Allow-Origin: {orig}\r\n"));
    }
    hdr.push_str("\r\n");
    stream.write_all(hdr.as_bytes())?;
    stream.write_all(&bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffi::DynamicEngine;

    fn http_req(addr: SocketAddr, method: &str, path: &str, body: Option<&str>) -> (u16, Value) {
        let mut s = TcpStream::connect(addr).expect("connect");
        let b = body.unwrap_or("");
        let req = format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
            b.len()
        );
        s.write_all(req.as_bytes()).expect("write");
        let mut resp = String::new();
        s.read_to_string(&mut resp).expect("read");
        let (head, body_str) = resp.split_once("\r\n\r\n").expect("split");
        let code: u16 = head
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        let val: Value = serde_json::from_str(body_str).expect("json body");
        (code, val)
    }

    #[test]
    fn http_api_health_capabilities_and_recipe_roundtrip() {
        let svc = Arc::new(StudioService::with_engine(DynamicEngine::offline(
            "unit test offline",
        )));
        let mut srv = LocalHttpServer::spawn(svc, 0).expect("spawn server");
        let addr = srv.addr();

        let (c, h) = http_req(addr, "GET", "/api/health", None);
        assert_eq!(c, 200);
        assert_eq!(h["status"], "ok");
        assert_eq!(h["engine_mode"], "offline");

        let (c, caps) = http_req(addr, "GET", "/api/capabilities", None);
        assert_eq!(c, 200);
        assert_eq!(caps["engine_mode"], "offline");
        assert_eq!(caps["core_dit"], false);

        let (c, models) = http_req(addr, "GET", "/api/models", None);
        assert_eq!(c, 200);
        assert!(models.as_array().unwrap().len() >= 6);

        let recipe = FerriteRecipe {
            prompt: "studio portrait, 85mm".into(),
            seed: 1337,
            ..FerriteRecipe::default()
        };
        let export_body = json!({ "recipe": recipe }).to_string();
        let (c, exported) = http_req(addr, "POST", "/api/recipe/export", Some(&export_body));
        assert_eq!(c, 200);
        let recipe_json = exported["json"].as_str().expect("json string");

        let import_body = json!({ "json": recipe_json }).to_string();
        let (c, imported) = http_req(addr, "POST", "/api/recipe/import", Some(&import_body));
        assert_eq!(c, 200);
        assert_eq!(imported["seed"], 1337);
        assert_eq!(imported["prompt"], "studio portrait, 85mm");

        // Offline generate must honestly report engine_mode="offline" and null elapsed_ms.
        let gen_body = serde_json::to_string(&recipe).unwrap();
        let (c, gen_resp) = http_req(addr, "POST", "/api/generate", Some(&gen_body));
        assert_eq!(c, 200);
        assert_eq!(gen_resp["engine_mode"], "offline");
        assert!(gen_resp["elapsed_ms"].is_null());

        // Darkroom preview returns calibrated params with honest offline mode.
        let fx_body = json!({
            "sliders": {"texture": 50.0, "atmosphere": 25.0, "film_grade": 60.0},
            "film_stock": "portra400",
            "beauty_preset": "editorial_beauty"
        })
        .to_string();
        let (c, fx) = http_req(addr, "POST", "/api/darkroom/preview", Some(&fx_body));
        assert_eq!(c, 200);
        assert_eq!(fx["engine_mode"], "offline");
        assert_eq!(fx["film_stock_id"], 1);

        // 404 check
        let (c, _) = http_req(addr, "GET", "/api/nope", None);
        assert_eq!(c, 404);

        srv.stop();
    }
}
