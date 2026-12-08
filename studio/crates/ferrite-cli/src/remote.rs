//! Remote `ferrite-server` HTTP/SSE client.

use std::path::Path;
use std::time::Duration;

use futures_util::StreamExt;
use serde_json::{Value, json};

use crate::CliError;
use crate::url::validate_server_url;

/// Thin HTTP client bound to one validated server origin. The API key is attached as a
/// Bearer token only; it never appears in error strings or logs.
pub struct RemoteClient {
    base: String,
    api_key: Option<String>,
    http: reqwest::Client,
}

impl RemoteClient {
    /// Build a client from a raw `--server` value (validated + trailing `/` stripped).
    pub fn new(server: &str, api_key: Option<String>) -> Result<Self, CliError> {
        let base = validate_server_url(server)?;
        let http = reqwest::Client::builder()
            // Never follow redirects: a 3xx could bounce the validated origin (and the
            // Bearer key) to an unvalidated host.
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|e| CliError::Config(format!("http client: {e}")))?;
        Ok(Self {
            base,
            api_key,
            http,
        })
    }

    pub fn base(&self) -> &str {
        &self.base
    }

    async fn request(
        &self,
        method: reqwest::Method,
        path: &str,
        body: Option<Value>,
    ) -> Result<reqwest::Response, CliError> {
        let url = format!("{}{}", self.base, path);
        let label = format!("{method} {path}");
        let mut builder = self.http.request(method, &url);
        if let Some(key) = &self.api_key {
            builder = builder.bearer_auth(key);
        }
        if let Some(body) = body {
            builder = builder.json(&body);
        }
        builder.send().await.map_err(|e| CliError::Http {
            status: 0,
            message: format!("{label} failed: {e}"),
        })
    }

    /// Map non-2xx responses to [`CliError::Http`] with the parsed `{error}` message.
    async fn check(resp: reqwest::Response) -> Result<reqwest::Response, CliError> {
        if resp.status().is_success() {
            return Ok(resp);
        }
        let status = resp.status().as_u16();
        let bytes = resp.bytes().await.unwrap_or_default();
        let message = serde_json::from_slice::<Value>(&bytes)
            .ok()
            .and_then(|v| v.get("error").and_then(Value::as_str).map(str::to_string))
            .or_else(|| {
                let text = String::from_utf8_lossy(&bytes).trim().to_string();
                if text.is_empty() { None } else { Some(text) }
            })
            .unwrap_or_else(|| format!("HTTP {status}"));
        Err(CliError::Http { status, message })
    }

    async fn get_json(&self, path: &str) -> Result<Value, CliError> {
        let resp = Self::check(self.request(reqwest::Method::GET, path, None).await?).await?;
        resp.json().await.map_err(|e| CliError::Http {
            status: 0,
            message: format!("decode JSON from {path}: {e}"),
        })
    }

    async fn post_json(&self, path: &str, body: Value) -> Result<Value, CliError> {
        let resp = Self::check(
            self.request(reqwest::Method::POST, path, Some(body))
                .await?,
        )
        .await?;
        resp.json().await.map_err(|e| CliError::Http {
            status: 0,
            message: format!("decode JSON from {path}: {e}"),
        })
    }

    /// `GET /v1/health`.
    pub async fn health(&self) -> Result<Value, CliError> {
        self.get_json("/v1/health").await
    }

    /// `GET /v1/models`.
    pub async fn list_models(&self) -> Result<Value, CliError> {
        self.get_json("/v1/models").await
    }

    /// `POST /v1/models/load`.
    pub async fn load_model(
        &self,
        kind: &str,
        path: &Path,
        id: Option<&str>,
    ) -> Result<Value, CliError> {
        let default_id = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("model")
            .to_string();
        let body = json!({
            "kind": kind,
            "path": path.display().to_string(),
            "id": id.unwrap_or(&default_id),
        });
        self.post_json("/v1/models/load", body).await
    }

    /// `POST /v1/models/unload`.
    pub async fn unload_models(&self) -> Result<Value, CliError> {
        self.post_json("/v1/models/unload", json!({})).await
    }

    /// `POST /v1/assets` with raw bytes + content type inferred from the extension.
    pub async fn upload_asset(&self, path: &Path) -> Result<Value, CliError> {
        let bytes = std::fs::read(path)
            .map_err(|e| CliError::Io(format!("read {}: {e}", path.display())))?;
        let content_type = mime_for(path);
        let resp = Self::check(
            self.http
                .post(format!("{}/v1/assets", self.base))
                .bearer_auth_opt(self.api_key.as_deref())
                .header(reqwest::header::CONTENT_TYPE, content_type)
                .body(bytes)
                .send()
                .await
                .map_err(|e| CliError::Http {
                    status: 0,
                    message: format!("POST /v1/assets failed: {e}"),
                })?,
        )
        .await?;
        resp.json().await.map_err(|e| CliError::Http {
            status: 0,
            message: format!("decode asset meta: {e}"),
        })
    }

    /// `POST /v1/jobs` with a [`JobRequest`] body; returns the job record.
    pub async fn post_job(&self, request: Value) -> Result<Value, CliError> {
        self.post_json("/v1/jobs", request).await
    }

    /// `GET /v1/jobs/{id}`.
    pub async fn get_job(&self, id: &str) -> Result<Value, CliError> {
        self.get_json(&format!("/v1/jobs/{id}")).await
    }

    /// Stream `GET /v1/jobs/{id}/events` (SSE) until a terminal event, falling back to
    /// polling `GET /v1/jobs/{id}` on EOF/disconnect. Returns the final job record.
    pub async fn wait_job(&self, id: &str) -> Result<Value, CliError> {
        match self.stream_until_terminal(id).await {
            Ok(rec) => Ok(rec),
            Err(_) => self.poll_until_terminal(id).await,
        }
    }

    async fn stream_until_terminal(&self, id: &str) -> Result<Value, CliError> {
        let resp = Self::check(
            self.request(reqwest::Method::GET, &format!("/v1/jobs/{id}/events"), None)
                .await?,
        )
        .await?;
        let mut stream = resp.bytes_stream();
        // Buffer raw bytes so multibyte UTF-8 characters split across chunk boundaries
        // survive intact (per-chunk lossy decode would corrupt them).
        let mut buf: Vec<u8> = Vec::new();
        let mut saw_terminal = false;
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(|e| CliError::Http {
                status: 0,
                message: format!("SSE stream error: {e}"),
            })?;
            buf.extend_from_slice(&chunk);
            while let Some(nl) = buf.iter().position(|b| *b == b'\n') {
                let line_bytes: Vec<u8> = buf.drain(..=nl).collect();
                let line = String::from_utf8_lossy(&line_bytes);
                let line = line.trim_end_matches(['\r', '\n']);
                if let Some(data) = line.strip_prefix("data:") {
                    let data = data.trim();
                    if data.is_empty() {
                        continue;
                    }
                    if let Ok(ev) = serde_json::from_str::<Value>(data) {
                        log_progress(id, &ev);
                        if is_terminal(ev.get("status").and_then(Value::as_str)) {
                            saw_terminal = true;
                            break;
                        }
                    }
                }
            }
            if saw_terminal {
                break;
            }
        }
        if !saw_terminal {
            return Err(CliError::Http {
                status: 0,
                message: "SSE stream ended before a terminal event".into(),
            });
        }
        self.get_job(id).await
    }

    /// Overall deadline for the polling fallback; a wedged job must not hang the CLI
    /// forever.
    const POLL_TIMEOUT: Duration = Duration::from_secs(900);

    async fn poll_until_terminal(&self, id: &str) -> Result<Value, CliError> {
        match tokio::time::timeout(Self::POLL_TIMEOUT, async {
            loop {
                let rec = self.get_job(id).await?;
                if is_terminal(rec.get("status").and_then(Value::as_str)) {
                    return Ok(rec);
                }
                tokio::time::sleep(Duration::from_millis(150)).await;
            }
        })
        .await
        {
            Ok(inner) => inner,
            Err(_) => Err(CliError::Http {
                status: 0,
                message: format!(
                    "job {id} did not reach a terminal state within {:?}",
                    Self::POLL_TIMEOUT
                ),
            }),
        }
    }

    /// `GET /v1/assets/{sha}` raw bytes.
    pub async fn get_asset_bytes(&self, sha: &str) -> Result<Vec<u8>, CliError> {
        let resp = Self::check(
            self.request(reqwest::Method::GET, &format!("/v1/assets/{sha}"), None)
                .await?,
        )
        .await?;
        resp.bytes()
            .await
            .map(|b| b.to_vec())
            .map_err(|e| CliError::Http {
                status: 0,
                message: format!("read asset bytes: {e}"),
            })
    }

    /// `POST /v1/export` with `download:true` → raw bytes.
    pub async fn export_download(&self, body: Value) -> Result<Vec<u8>, CliError> {
        let mut body = body;
        if let Some(obj) = body.as_object_mut() {
            obj.insert("download".to_string(), json!(true));
        }
        let resp = Self::check(
            self.request(reqwest::Method::POST, "/v1/export", Some(body))
                .await?,
        )
        .await?;
        resp.bytes()
            .await
            .map(|b| b.to_vec())
            .map_err(|e| CliError::Http {
                status: 0,
                message: format!("read export bytes: {e}"),
            })
    }

    /// `POST /v1/darkroom/render` → raw image bytes.
    pub async fn darkroom_render(&self, body: Value) -> Result<Vec<u8>, CliError> {
        let resp = Self::check(
            self.request(reqwest::Method::POST, "/v1/darkroom/render", Some(body))
                .await?,
        )
        .await?;
        resp.bytes()
            .await
            .map(|b| b.to_vec())
            .map_err(|e| CliError::Http {
                status: 0,
                message: format!("read darkroom bytes: {e}"),
            })
    }

    /// `POST /v1/lora/dry-run`.
    pub async fn lora_dry_run(
        &self,
        path: &Path,
        scale: f32,
        model: Option<&str>,
    ) -> Result<Value, CliError> {
        let body = lora_body(path, scale, model);
        self.post_json("/v1/lora/dry-run", body).await
    }

    /// `POST /v1/lora/fold`.
    pub async fn lora_fold(
        &self,
        path: &Path,
        scale: f32,
        model: Option<&str>,
        out: Option<&Path>,
    ) -> Result<Value, CliError> {
        let mut body = lora_body(path, scale, model);
        if let Some(obj) = body.as_object_mut() {
            let out_path = out.map_or_else(
                || format!("{}.folded.safetensors", path.display()),
                |p| p.display().to_string(),
            );
            obj.insert("out_path".to_string(), json!(out_path));
            obj.insert("allow_unmapped".to_string(), json!(true));
            obj.insert("force_cpu".to_string(), json!(false));
            obj.insert("seed".to_string(), json!(0u32));
        }
        self.post_json("/v1/lora/fold", body).await
    }
}

fn lora_body(path: &Path, scale: f32, model: Option<&str>) -> Value {
    json!({
        "base_path": model.unwrap_or("klein-4b"),
        "loras": [{ "path": path.display().to_string(), "strength": scale }],
    })
}

fn is_terminal(status: Option<&str>) -> bool {
    matches!(
        status,
        Some("completed") | Some("failed") | Some("cancelled")
    )
}

fn log_progress(id: &str, ev: &Value) {
    if let Some(p) = ev.get("progress") {
        eprintln!(
            "[job {id}] step {}/{} {} ({:.0} ms)",
            p.get("step").and_then(Value::as_u64).unwrap_or(0),
            p.get("total_steps").and_then(Value::as_u64).unwrap_or(0),
            p.get("stage").and_then(Value::as_str).unwrap_or(""),
            p.get("elapsed_ms").and_then(Value::as_f64).unwrap_or(0.0),
        );
    } else if let Some(err) = ev.get("error").and_then(Value::as_str) {
        eprintln!("[job {id}] {err}");
    }
}

fn mime_for(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("png") => "image/png",
        Some("jpg") | Some("jpeg") => "image/jpeg",
        Some("webp") => "image/webp",
        _ => "application/octet-stream",
    }
}

/// Small helper so `upload_asset` can reuse the bearer header without cloning the key twice.
trait BearerAuthOpt {
    fn bearer_auth_opt(self, key: Option<&str>) -> Self;
}

impl BearerAuthOpt for reqwest::RequestBuilder {
    fn bearer_auth_opt(self, key: Option<&str>) -> Self {
        match key {
            Some(k) => self.bearer_auth(k),
            None => self,
        }
    }
}
