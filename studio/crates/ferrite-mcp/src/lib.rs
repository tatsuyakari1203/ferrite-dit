//! `ferrite-mcp` — dual-mode stdio JSON-RPC 2.0 MCP server for Ferrite-DiT.
//!
//! Local mode (no `--server`) embeds `ferrite-server`'s in-process [`ServerState`] and dispatches
//! every request through `ferrite_server::mcp::handle_rpc` (zero duplicated tool schemas). Remote
//! mode (`--server`) forwards each request to a validated `ferrite-server` origin over HTTP/S.
//! All logs and errors go strictly to stderr; stdout carries only compact JSON-RPC lines.

#![deny(clippy::all)]

use std::io;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use clap::Parser;
use serde_json::Value;
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncWrite, AsyncWriteExt};

use ferrite_server::assets::AssetStore;
use ferrite_server::{ServerConfig, ServerState};
use ferrite_studio_core::StudioService;

/// Single stdin line cap (16 MiB) — guards against OOM DoS on unbounded input without newline.
pub const MAX_LINE_BYTES: usize = 16 * 1024 * 1024;

/// Request timeout for remote calls (600 s covers generation enqueues).
const REMOTE_TIMEOUT: Duration = Duration::from_secs(600);

/// MCP failure. Error strings never contain API keys or credentials.
#[derive(Debug, thiserror::Error)]
pub enum McpError {
    /// Bad configuration (invalid server URL, bad flag combination, ...).
    #[error("config error: {0}")]
    Config(String),
    /// Transport/HTTP failure (sanitized; never carries the bearer key).
    #[error("http error: {0}")]
    Http(String),
    /// I/O failure on the stdio pipes.
    #[error("io error: {0}")]
    Io(#[from] io::Error),
}

/// Clap command-line surface for `ferrite-mcp`.
#[derive(Parser)]
#[command(
    name = "ferrite-mcp",
    about = "Dual-mode stdio JSON-RPC 2.0 MCP server for Ferrite-DiT"
)]
pub struct Cli {
    /// Standard MCP stdio transport (newline-delimited JSON-RPC 2.0 on stdin -> stdout).
    #[arg(long, default_value_t = true)]
    pub stdio: bool,
    /// Remote `ferrite-server` base URL (`http://` or `https://` only).
    #[arg(long, env = "FERRITE_SERVER", value_name = "URL")]
    pub server: Option<String>,
    /// Bearer API key for remote mode (never logged).
    #[arg(long, env = "FERRITE_API_KEY")]
    pub api_key: Option<String>,
    /// Path to the `ferrite_dit` C ABI library (local mode).
    #[arg(long, env = "FERRITE_DIT_LIB")]
    pub lib: Option<PathBuf>,
    /// Register a model checkpoint (`ID=PATH`, repeatable; local mode).
    #[arg(long = "model", value_name = "ID=PATH")]
    pub models: Vec<String>,
    /// VAE checkpoint path.
    #[arg(long)]
    pub vae: Option<PathBuf>,
    /// Text-encoder checkpoint path.
    #[arg(long)]
    pub te: Option<PathBuf>,
    /// HuggingFace tokenizer directory/file path.
    #[arg(long)]
    pub tokenizer: Option<PathBuf>,
    /// SeedVR2 VAE checkpoint path.
    #[arg(long = "seedvr2-vae")]
    pub seedvr2_vae: Option<PathBuf>,
    /// MiniMax VAE checkpoint path.
    #[arg(long = "minimax-vae")]
    pub minimax_vae: Option<PathBuf>,
    /// Asset directory (defaults to `<temp>/ferrite-mcp-assets`).
    #[arg(long)]
    pub asset_dir: Option<PathBuf>,
    /// Asset byte cap in MiB (default 256).
    #[arg(long = "max-asset-mb", default_value_t = 256)]
    pub max_asset_mb: usize,
}

/// Custom `Debug` so the plaintext bearer key is never printed.
impl std::fmt::Debug for Cli {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Cli")
            .field("stdio", &self.stdio)
            .field("server", &self.server)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field("lib", &self.lib)
            .field("models", &self.models)
            .field("vae", &self.vae)
            .field("te", &self.te)
            .field("tokenizer", &self.tokenizer)
            .field("seedvr2_vae", &self.seedvr2_vae)
            .field("minimax_vae", &self.minimax_vae)
            .field("asset_dir", &self.asset_dir)
            .field("max_asset_mb", &self.max_asset_mb)
            .finish()
    }
}

/// Validate a remote server base URL.
///
/// Accepts only `http://` / `https://` origins without credentials, query, or fragment;
/// trailing `/` is stripped. Returns the normalized base URL.
pub fn validate_server_url(raw: &str) -> Result<String, McpError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(McpError::Config("server URL is empty".into()));
    }
    let url = reqwest::Url::parse(trimmed)
        .map_err(|e| McpError::Config(format!("invalid server URL '{trimmed}': {e}")))?;
    match url.scheme() {
        "http" | "https" => {}
        other => {
            return Err(McpError::Config(format!(
                "unsupported scheme '{other}' (expected http or https)"
            )));
        }
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err(McpError::Config(
            "server URL must not embed credentials (user:pass@)".into(),
        ));
    }
    if url.query().is_some() {
        return Err(McpError::Config(
            "server URL must not contain a query string".into(),
        ));
    }
    if url.fragment().is_some() {
        return Err(McpError::Config(
            "server URL must not contain a fragment".into(),
        ));
    }
    let base = url.as_str().trim_end_matches('/').to_string();
    if base.is_empty() {
        return Err(McpError::Config("server URL must include a host".into()));
    }
    Ok(base)
}

/// Remote HTTP client for `--server` mode. Bearer token only; it never appears in error strings.
pub struct RemoteClient {
    base: String,
    api_key: Option<String>,
    http: reqwest::Client,
}

impl RemoteClient {
    /// Build a client from a raw `--server` value (validated + trailing `/` stripped).
    pub fn new(server: &str, api_key: Option<String>) -> Result<Self, McpError> {
        let base = validate_server_url(server)?;
        let http = reqwest::Client::builder()
            // Never follow redirects: a 3xx could bounce the validated origin (and the
            // Bearer key) to an unvalidated host.
            .redirect(reqwest::redirect::Policy::none())
            .timeout(REMOTE_TIMEOUT)
            .build()
            .map_err(|e| McpError::Config(format!("http client: {e}")))?;
        Ok(Self {
            base,
            api_key,
            http,
        })
    }

    pub fn base(&self) -> &str {
        &self.base
    }

    /// Forward one JSON-RPC 2.0 request to `POST {base}/v1/mcp`.
    ///
    /// Returns `Ok(None)` for notifications (HTTP 202 / empty body); `Ok(Some(resp))` for parsed
    /// 200 bodies; `Err` for non-2xx or transport failures (message never contains the key).
    pub async fn forward(&self, req: &Value) -> Result<Option<Value>, McpError> {
        let url = format!("{}/v1/mcp", self.base);
        let mut builder = self.http.post(&url);
        if let Some(key) = &self.api_key {
            builder = builder.bearer_auth(key);
        }
        let resp = builder
            .json(req)
            .send()
            .await
            .map_err(|e| McpError::Http(format!("POST /v1/mcp failed: {e}")))?;
        let status = resp.status();
        if status == reqwest::StatusCode::ACCEPTED {
            return Ok(None);
        }
        if !status.is_success() {
            return Err(McpError::Http(format!(
                "HTTP {} from remote server",
                status.as_u16()
            )));
        }
        let body = resp
            .text()
            .await
            .map_err(|e| McpError::Http(format!("response body read failed: {e}")))?;
        if body.trim().is_empty() {
            return Ok(None);
        }
        let parsed: Value = serde_json::from_str(&body)
            .map_err(|e| McpError::Http(format!("invalid JSON response: {e}")))?;
        Ok(Some(parsed))
    }
}

/// Backend that answers each incoming JSON-RPC request.
pub enum McpBackend {
    /// Local mode: in-process `ferrite-server` state, dispatched via `mcp::handle_rpc`.
    Local(Arc<ServerState>),
    /// Remote mode: forwarded to a validated `ferrite-server` origin.
    Remote(RemoteClient),
}

/// Build the local [`ServerState`] from the hardware flags (same wiring as `ferrite-cli`).
pub fn build_local_state(cli: &Cli) -> Result<Arc<ServerState>, McpError> {
    let service = Arc::new(StudioService::new_auto());
    if let Some(lib) = &cli.lib {
        service.attach_library(lib);
    }
    for spec in &cli.models {
        match spec.split_once('=') {
            Some((id, path)) => {
                service.register_model_path(id, path.to_string());
            }
            None => {
                return Err(McpError::Config(format!(
                    "invalid --model '{spec}' (expected id=path)"
                )));
            }
        }
    }
    if let Some(p) = &cli.vae {
        service.register_vae_path(p.display().to_string());
    }
    if let Some(p) = &cli.te {
        service.register_te_path(p.display().to_string());
    }
    if let Some(p) = &cli.tokenizer {
        service.load_tokenizer(p).map_err(|e| {
            McpError::Config(format!("tokenizer load failed for {}: {e}", p.display()))
        })?;
    }
    if let Some(p) = &cli.seedvr2_vae {
        service.register_seedvr2_vae_path(p.display().to_string());
    }
    if let Some(p) = &cli.minimax_vae {
        service.register_minimax_vae_path(p.display().to_string());
    }
    let asset_dir = cli.asset_dir.clone().unwrap_or_else(|| {
        std::env::temp_dir().join(format!("ferrite-mcp-assets-{}", std::process::id()))
    });
    let max_bytes = cli.max_asset_mb.saturating_mul(1024 * 1024);
    let assets = Arc::new(
        AssetStore::new(asset_dir.clone(), max_bytes)
            .map_err(|e| McpError::Config(format!("asset store: {e}")))?,
    );
    let config = ServerConfig {
        asset_dir,
        max_asset_bytes: max_bytes,
        ..ServerConfig::default()
    };
    Ok(Arc::new(ServerState::new(
        service,
        assets,
        Arc::new(config),
    )))
}

/// Build the backend from the parsed CLI (remote when `--server` is set, else local).
pub fn build_backend(cli: &Cli) -> Result<McpBackend, McpError> {
    if let Some(server) = &cli.server {
        Ok(McpBackend::Remote(RemoteClient::new(
            server,
            cli.api_key.clone(),
        )?))
    } else {
        Ok(McpBackend::Local(build_local_state(cli)?))
    }
}

/// One stdin line as framed by [`read_line_capped`].
enum LineOutcome {
    /// EOF reached (with or without a trailing newline).
    Eof,
    /// A complete line (newline stripped).
    Line(Vec<u8>),
    /// The line exceeded [`MAX_LINE_BYTES`]; the remainder was drained and discarded.
    TooLong,
}

/// Read one newline-delimited line, capped at [`MAX_LINE_BYTES`] to prevent OOM DoS.
async fn read_line_capped<R: AsyncBufRead + Unpin>(reader: &mut R) -> io::Result<LineOutcome> {
    let mut buf = Vec::new();
    loop {
        let available = reader.fill_buf().await?;
        if available.is_empty() {
            if buf.is_empty() {
                return Ok(LineOutcome::Eof);
            }
            return Ok(LineOutcome::Line(buf));
        }
        if let Some(pos) = available.iter().position(|&b| b == b'\n') {
            buf.extend_from_slice(&available[..pos]);
            reader.consume(pos + 1);
            return Ok(LineOutcome::Line(buf));
        }
        let consumed = available.len();
        buf.extend_from_slice(available);
        reader.consume(consumed);
        if buf.len() > MAX_LINE_BYTES {
            // Drain the rest of the over-long line so framing stays intact.
            loop {
                let avail = reader.fill_buf().await?;
                if avail.is_empty() {
                    break;
                }
                if let Some(pos) = avail.iter().position(|&b| b == b'\n') {
                    reader.consume(pos + 1);
                    break;
                }
                let consumed = avail.len();
                reader.consume(consumed);
            }
            return Ok(LineOutcome::TooLong);
        }
    }
}

/// Write one compact JSON value + `\n` to the writer and flush.
async fn write_json_line<W: AsyncWrite + Unpin>(
    writer: &mut W,
    value: &Value,
) -> Result<(), McpError> {
    let text = serde_json::to_string(value)
        .map_err(|e| McpError::Config(format!("serialize response: {e}")))?;
    writer.write_all(text.as_bytes()).await?;
    writer.write_all(b"\n").await?;
    writer.flush().await?;
    Ok(())
}

/// Emit a clean JSON-RPC 2.0 error line (used for parse errors and remote failures).
async fn write_error<W: AsyncWrite + Unpin>(
    writer: &mut W,
    id: Value,
    code: i32,
    message: String,
) -> Result<(), McpError> {
    write_json_line(
        writer,
        &serde_json::json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": message } }),
    )
    .await
}

/// Serve the stdio MCP loop: read newline-delimited JSON-RPC 2.0 from `reader`, dispatch each
/// request to `backend`, and write compact JSON responses to `writer` (flushed per line).
/// Notifications produce no output. Invalid lines emit `-32700` and reading continues until EOF.
pub async fn serve_stdio<R, W>(backend: McpBackend, reader: R, writer: W) -> Result<(), McpError>
where
    R: AsyncBufRead + Unpin,
    W: AsyncWrite + Unpin,
{
    let mut reader = reader;
    let mut writer = writer;
    loop {
        match read_line_capped(&mut reader).await? {
            LineOutcome::Eof => break,
            LineOutcome::TooLong => {
                write_error(
                    &mut writer,
                    Value::Null,
                    -32700,
                    format!("parse error: line exceeds {MAX_LINE_BYTES} byte cap"),
                )
                .await?;
                continue;
            }
            LineOutcome::Line(line) => {
                let text = String::from_utf8_lossy(&line);
                if text.trim().is_empty() {
                    continue;
                }
                let req: Value = match serde_json::from_str(text.trim()) {
                    Ok(v) => v,
                    Err(e) => {
                        write_error(
                            &mut writer,
                            Value::Null,
                            -32700,
                            format!("parse error: {e}"),
                        )
                        .await?;
                        continue;
                    }
                };
                let id = req.get("id").cloned().unwrap_or(Value::Null);
                match &backend {
                    McpBackend::Local(state) => {
                        let st = Arc::clone(state);
                        let req = req.clone();
                        // Blocking GPU/FFI work must never stall async I/O.
                        let (_, resp) = tokio::task::spawn_blocking(move || {
                            ferrite_server::mcp::handle_rpc(&st, &req)
                        })
                        .await
                        .map_err(|e| McpError::Io(io::Error::other(e.to_string())))?;
                        if let Some(resp) = resp {
                            write_json_line(&mut writer, &resp).await?;
                        }
                    }
                    McpBackend::Remote(client) => match client.forward(&req).await {
                        Ok(Some(resp)) => write_json_line(&mut writer, &resp).await?,
                        Ok(None) => {}
                        Err(e) => {
                            // Only requests with an `id` get an error response; sanitized message.
                            if req.get("id").is_some() {
                                write_error(&mut writer, id, -32000, e.to_string()).await?;
                            }
                        }
                    },
                }
            }
        }
    }
    Ok(())
}
