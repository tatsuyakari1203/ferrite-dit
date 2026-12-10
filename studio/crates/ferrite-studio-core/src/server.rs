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
//! - `POST /api/matting/ben3`

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use serde::de::DeserializeOwned;
use serde_json::{Value, json};

use crate::{
    Ben3MattingRequest, ClassifyRequest, DarkroomPreviewRequest, ExportImageRequest,
    LoraDryRunRequest, LoraFoldRequest, RecipeExportRequest, RecipeImportRequest, StudioService,
    recipe::FerriteRecipe,
};

/// Upper bound on inbound JSON request bodies (`16 MiB`) to prevent local OOM abuse.
const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;
/// Upper bound on total HTTP request-line + header bytes (`64 KiB`) to prevent unbounded OOM reads.
const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_HEADER_LINES: usize = 64;
/// Upper bound on concurrently executing request handler threads.
const MAX_CONCURRENT_CONNECTIONS: usize = 32;

struct ConnGuard(Arc<AtomicUsize>);

impl Drop for ConnGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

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
        let active_conns = Arc::new(AtomicUsize::new(0));

        let join = thread::Builder::new()
            .name("ferrite-studio-http".into())
            .spawn(move || {
                while !stop_clone.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((mut stream, _peer)) => {
                            // `AtomicUsize::try_update` is the post-1.95 name; keep the MSRV-1.88
                            // `fetch_update` spelling here (identical semantics).
                            #[allow(deprecated)]
                            let acquired = active_conns
                                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                                    (cur < MAX_CONCURRENT_CONNECTIONS).then_some(cur + 1)
                                })
                                .is_ok();
                            if !acquired {
                                let _ = stream.set_nonblocking(false);
                                let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
                                let _ = write_json(
                                    &mut stream,
                                    503,
                                    "Service Unavailable",
                                    None,
                                    &json!({"error": "too many concurrent connections"}),
                                );
                                continue;
                            }
                            let svc = Arc::clone(&service);
                            let conns = Arc::clone(&active_conns);
                            let spawned = thread::Builder::new()
                                .name("ferrite-studio-req".into())
                                .spawn(move || {
                                    let _guard = ConnGuard(conns);
                                    let _ = handle_connection(stream, &svc);
                                });
                            if spawned.is_err() {
                                active_conns.fetch_sub(1, Ordering::AcqRel);
                            }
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

fn is_valid_loopback_origin(origin: &str, base: &str) -> bool {
    let Some(rest) = origin.strip_prefix(base) else {
        return false;
    };
    if rest.is_empty() {
        return true;
    }
    let Some(port) = rest.strip_prefix(':') else {
        return false;
    };
    !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()) && port.parse::<u16>().is_ok()
}

fn is_allowed_origin(origin: &str) -> bool {
    if origin
        .bytes()
        .any(|b| b == b'\r' || b == b'\n' || b.is_ascii_whitespace())
    {
        return false;
    }
    is_valid_loopback_origin(origin, "http://127.0.0.1")
        || is_valid_loopback_origin(origin, "http://localhost")
        || matches!(
            origin,
            "tauri://localhost" | "http://tauri.localhost" | "https://tauri.localhost"
        )
}

fn is_json_content_type(raw: &str) -> bool {
    let media_type = raw.split(';').next().unwrap_or("").trim();
    media_type.eq_ignore_ascii_case("application/json")
}

enum HeaderLine {
    Eof,
    Line(String),
    TooLarge,
    InvalidUtf8,
}

fn read_header_line_bounded<R: BufRead>(
    reader: &mut R,
    remaining: &mut usize,
) -> std::io::Result<HeaderLine> {
    if *remaining == 0 {
        return Ok(HeaderLine::TooLarge);
    }
    let mut buf = Vec::new();
    let limit = (*remaining as u64).saturating_add(1);
    let n = reader.take(limit).read_until(b'\n', &mut buf)?;
    if n == 0 {
        return Ok(HeaderLine::Eof);
    }
    if n > *remaining {
        return Ok(HeaderLine::TooLarge);
    }
    *remaining -= n;
    match String::from_utf8(buf) {
        Ok(s) => Ok(HeaderLine::Line(s)),
        Err(_) => Ok(HeaderLine::InvalidUtf8),
    }
}

fn handle_connection(mut stream: TcpStream, svc: &StudioService) -> std::io::Result<()> {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));

    let mut reader = BufReader::new(stream.try_clone()?);
    let mut remaining_header_bytes = MAX_HEADER_BYTES;
    let request_line = match read_header_line_bounded(&mut reader, &mut remaining_header_bytes)? {
        HeaderLine::Eof => return Ok(()),
        HeaderLine::TooLarge => {
            return write_json(
                &mut stream,
                431,
                "Request Header Fields Too Large",
                None,
                &json!({"error": "request header exceeds 64 KiB limit"}),
            );
        }
        HeaderLine::InvalidUtf8 => {
            return write_json(
                &mut stream,
                400,
                "Bad Request",
                None,
                &json!({"error": "invalid UTF-8 in request line"}),
            );
        }
        HeaderLine::Line(s) => s,
    };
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

    let mut content_len: Option<usize> = None;
    let mut origin: Option<String> = None;
    let mut origin_forbidden = false;
    let mut content_type: Option<String> = None;
    let mut content_type_invalid = false;
    let mut has_transfer_encoding = false;
    let mut found_blank = false;
    let mut header_count: usize = 0;

    loop {
        let line = match read_header_line_bounded(&mut reader, &mut remaining_header_bytes)? {
            HeaderLine::Eof => break,
            HeaderLine::TooLarge => {
                return write_json(
                    &mut stream,
                    431,
                    "Request Header Fields Too Large",
                    None,
                    &json!({"error": "request headers exceed 64 KiB limit"}),
                );
            }
            HeaderLine::InvalidUtf8 => {
                return write_json(
                    &mut stream,
                    400,
                    "Bad Request",
                    None,
                    &json!({"error": "invalid UTF-8 in request header"}),
                );
            }
            HeaderLine::Line(s) => s,
        };
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            found_blank = true;
            break;
        }
        header_count += 1;
        if header_count > MAX_HEADER_LINES {
            return write_json(
                &mut stream,
                431,
                "Request Header Fields Too Large",
                None,
                &json!({"error": "request exceeds 64 header line limit"}),
            );
        }
        let Some((k, v)) = trimmed.split_once(':') else {
            return write_json(
                &mut stream,
                400,
                "Bad Request",
                None,
                &json!({"error": "malformed header line"}),
            );
        };
        let kl = k.trim().to_ascii_lowercase();
        let vt = v.trim();
        match kl.as_str() {
            "transfer-encoding" => {
                has_transfer_encoding = true;
            }
            "content-length" => {
                if vt.is_empty() || !vt.bytes().all(|b| b.is_ascii_digit()) {
                    return write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        None,
                        &json!({"error": "invalid Content-Length header"}),
                    );
                }
                let parsed = match vt.parse::<usize>() {
                    Ok(n) => n,
                    Err(_) => {
                        return write_json(
                            &mut stream,
                            413,
                            "Payload Too Large",
                            None,
                            &json!({"error": "request body exceeds 16 MiB limit"}),
                        );
                    }
                };
                if let Some(prev) = content_len
                    && prev != parsed
                {
                    return write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        None,
                        &json!({"error": "conflicting Content-Length headers"}),
                    );
                }
                content_len = Some(parsed);
            }
            "origin" => {
                if !is_allowed_origin(vt) {
                    origin_forbidden = true;
                } else if let Some(prev) = origin.as_deref()
                    && prev != vt
                {
                    origin_forbidden = true;
                } else {
                    origin = Some(vt.to_string());
                }
            }
            "content-type" => {
                if content_type.is_some() {
                    content_type_invalid = true;
                } else {
                    content_type = Some(vt.to_string());
                }
            }
            _ => {}
        }
    }

    if !found_blank {
        return write_json(
            &mut stream,
            400,
            "Bad Request",
            None,
            &json!({"error": "incomplete HTTP headers"}),
        );
    }

    if origin_forbidden {
        return write_json(
            &mut stream,
            403,
            "Forbidden",
            None,
            &json!({"error": "origin not allowed"}),
        );
    }

    if has_transfer_encoding {
        return write_json(
            &mut stream,
            501,
            "Not Implemented",
            origin.as_deref(),
            &json!({"error": "Transfer-Encoding is not supported"}),
        );
    }

    if method == "OPTIONS" {
        return write_cors_preflight(&mut stream, origin.as_deref());
    }

    if method == "POST" {
        let valid_ct =
            !content_type_invalid && content_type.as_deref().is_some_and(is_json_content_type);
        if !valid_ct {
            return write_json(
                &mut stream,
                415,
                "Unsupported Media Type",
                origin.as_deref(),
                &json!({"error": "POST requests require Content-Type: application/json"}),
            );
        }
    }

    let content_len = content_len.unwrap_or(0);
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
        ("POST", "/api/matting/ben3") => match parse_body::<Ben3MattingRequest>(body) {
            Ok(req) => match svc.matting_ben3(req) {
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
        "HTTP/1.1 204 No Content\r\nVary: Origin\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type\r\nContent-Length: 0\r\nConnection: close\r\n",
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
        "HTTP/1.1 {status} {reason}\r\nVary: Origin\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n",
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
        assert_eq!(fx["optical_preset"], "v42_balanced");
        assert_eq!(fx["enable_3dpop"], true);
        assert_eq!(fx["pop_strength"], 1.0);

        let fx_legacy_body = json!({
            "sliders": {"texture": 50.0, "atmosphere": 25.0, "film_grade": 60.0},
            "film_stock": "agx_neutral",
            "optical_preset": "v41_legacy",
            "pop_strength": 1.4
        })
        .to_string();
        let (c, fx_leg) = http_req(addr, "POST", "/api/darkroom/preview", Some(&fx_legacy_body));
        assert_eq!(c, 200);
        assert_eq!(fx_leg["enable_3dpop"], false);
        assert_eq!(fx_leg["pop_strength"], 0.0);

        // 404 check
        let (c, _) = http_req(addr, "GET", "/api/nope", None);
        assert_eq!(c, 404);

        srv.stop();
    }

    fn raw_http(addr: SocketAddr, raw: &str) -> (u16, String, String) {
        let mut s = TcpStream::connect(addr).expect("connect");
        let _ = s.set_read_timeout(Some(Duration::from_secs(5)));
        s.write_all(raw.as_bytes()).expect("write");
        let mut resp = String::new();
        s.read_to_string(&mut resp).expect("read");
        let (head, body) = resp.split_once("\r\n\r\n").expect("split response");
        let code: u16 = head
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        (code, head.to_string(), body.to_string())
    }

    #[test]
    fn http_api_enforces_exact_cors_csrf_and_header_bounds() {
        let svc = Arc::new(StudioService::with_engine(DynamicEngine::offline(
            "security test",
        )));
        let mut srv = LocalHttpServer::spawn(svc, 0).expect("spawn server");
        let addr = srv.addr();

        // 1. Prefix-bypass evil origins -> 403 Forbidden (no ACAO header, Vary: Origin present).
        for bad_origin in [
            "http://localhost.evil.com",
            "http://127.0.0.1.nip.io",
            "http://localhost:99999",
            "http://127.0.0.1:1420/path",
            "http://localhost:+80",
            "https://evil.example",
        ] {
            let req = format!(
                "GET /api/health HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: {bad_origin}\r\nConnection: close\r\n\r\n"
            );
            let (code, head, _) = raw_http(addr, &req);
            assert_eq!(code, 403, "origin {bad_origin} must be rejected");
            assert!(
                !head
                    .to_ascii_lowercase()
                    .contains("access-control-allow-origin"),
                "403 for {bad_origin} must not echo ACAO"
            );
            assert!(
                head.contains("Vary: Origin"),
                "403 must include Vary: Origin"
            );
        }

        // Preflight with evil origin -> 403.
        let (code, _, _) = raw_http(
            addr,
            "OPTIONS /api/generate HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://localhost.evil.com\r\nConnection: close\r\n\r\n",
        );
        assert_eq!(code, 403);

        // 2. Simple-POST CSRF with text/plain or missing Content-Type -> 415 Unsupported Media Type.
        let body = r#"{"paths":[]}"#;
        let req_text = format!(
            "POST /api/classify HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://127.0.0.1:1420\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let (code, head, _) = raw_http(addr, &req_text);
        assert_eq!(code, 415);
        assert!(head.contains("Vary: Origin"));

        let req_missing_ct = format!(
            "POST /api/classify HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let (code, _, _) = raw_http(addr, &req_missing_ct);
        assert_eq!(code, 415);

        // 3. Oversized header line (> 64 KiB) -> 431 Request Header Fields Too Large.
        let huge_val = "A".repeat(MAX_HEADER_BYTES + 256);
        let req_huge = format!(
            "GET /api/health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Pad: {huge_val}\r\nConnection: close\r\n\r\n"
        );
        let (code, _, _) = raw_http(addr, &req_huge);
        assert_eq!(code, 431);

        // > 64 header lines -> 431.
        let mut many_hdrs = String::from("GET /api/health HTTP/1.1\r\n");
        for i in 0..=MAX_HEADER_LINES {
            many_hdrs.push_str(&format!("X-H-{i}: v\r\n"));
        }
        many_hdrs.push_str("\r\n");
        let (code, _, _) = raw_http(addr, &many_hdrs);
        assert_eq!(code, 431);

        // 4. Transfer-Encoding -> 501; conflicting Content-Length -> 400.
        let (code, _, _) = raw_http(
            addr,
            "POST /api/classify HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n0\r\n\r\n",
        );
        assert_eq!(code, 501);

        let (code, _, _) = raw_http(
            addr,
            "POST /api/classify HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: 2\r\nContent-Length: 4\r\nConnection: close\r\n\r\n{}",
        );
        assert_eq!(code, 400);

        // 5. Valid loopback Origin + application/json -> 200 + ACAO + Vary: Origin.
        let req_ok = format!(
            "POST /api/classify HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://127.0.0.1:1420\r\nContent-Type: APPLICATION/JSON; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let (code, head, resp_body) = raw_http(addr, &req_ok);
        assert_eq!(code, 200);
        assert!(head.contains("Access-Control-Allow-Origin: http://127.0.0.1:1420"));
        assert!(head.contains("Vary: Origin"));
        assert_eq!(resp_body, "[]");

        // Valid Tauri preflight -> 204 + ACAO + Vary: Origin.
        let (code, head, _) = raw_http(
            addr,
            "OPTIONS /api/generate HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: tauri://localhost\r\nConnection: close\r\n\r\n",
        );
        assert_eq!(code, 204);
        assert!(head.contains("Access-Control-Allow-Origin: tauri://localhost"));
        assert!(head.contains("Vary: Origin"));

        srv.stop();
    }
}
