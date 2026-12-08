//! `ferrite-server` binary: LAN/WAN remote deployment of Ferrite-DiT for Studio Web/Tauri,
//! ComfyUI remote nodes, CLI, and MCP clients.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use clap::Parser;

use ferrite_server::{ServerConfig, ServerState, build_router};
use ferrite_studio_core::StudioService;

#[derive(Parser, Debug)]
#[command(
    name = "ferrite-server",
    about = "Unified networked Ferrite-DiT server"
)]
struct Cli {
    /// Bind address (`host:port`).
    #[arg(long, default_value = "127.0.0.1:7865")]
    bind: SocketAddr,
    /// Bearer API key (also via `FERRITE_API_KEY`).
    #[arg(long, env = "FERRITE_API_KEY")]
    api_key: Option<String>,
    /// Serve a static UI directory (SPA fallback to `index.html`).
    #[arg(long)]
    serve_ui: Option<PathBuf>,
    /// Path to the `ferrite_dit` C ABI library (also via `FERRITE_DIT_LIB`).
    #[arg(long, env = "FERRITE_DIT_LIB")]
    lib: Option<PathBuf>,
    /// Register a model checkpoint (`ID=PATH`, repeatable).
    #[arg(long = "model", value_name = "ID=PATH")]
    models: Vec<String>,
    /// VAE checkpoint path.
    #[arg(long)]
    vae: Option<PathBuf>,
    /// Text-encoder checkpoint path.
    #[arg(long)]
    te: Option<PathBuf>,
    /// HuggingFace tokenizer directory/file path.
    #[arg(long)]
    tokenizer: Option<PathBuf>,
    /// SeedVR2 VAE checkpoint path.
    #[arg(long = "seedvr2-vae")]
    seedvr2_vae: Option<PathBuf>,
    /// MiniMax VAE checkpoint path.
    #[arg(long = "minimax-vae")]
    minimax_vae: Option<PathBuf>,
    /// Content-addressed asset store directory.
    #[arg(long)]
    asset_dir: Option<PathBuf>,
    /// Asset store byte cap in MiB (default 512).
    #[arg(long, default_value_t = 512)]
    max_asset_mb: usize,
    /// CORS origin (repeatable; empty = allow any).
    #[arg(long = "cors-origin")]
    cors_origins: Vec<String>,
}

fn main() -> std::process::ExitCode {
    let cli = Cli::parse();
    let rt = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("ferrite-server: failed to build tokio runtime: {e}");
            return std::process::ExitCode::FAILURE;
        }
    };
    match rt.block_on(run(cli)) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("ferrite-server: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}

async fn run(cli: Cli) -> Result<(), String> {
    let service = Arc::new(StudioService::new_auto());
    if let Some(lib) = &cli.lib {
        service.attach_library(lib);
    }
    for spec in &cli.models {
        let (id, path) = spec
            .split_once('=')
            .ok_or_else(|| format!("invalid --model '{spec}' (expected ID=PATH)"))?;
        service.register_model_path(id, path.to_string());
    }
    if let Some(p) = &cli.vae {
        service.register_vae_path(p.display().to_string());
    }
    if let Some(p) = &cli.te {
        service.register_te_path(p.display().to_string());
    }
    if let Some(p) = &cli.tokenizer {
        service
            .load_tokenizer(p)
            .map_err(|e| format!("tokenizer load failed ({}): {e}", p.display()))?;
    }
    if let Some(p) = &cli.seedvr2_vae {
        service.register_seedvr2_vae_path(p.display().to_string());
    }
    if let Some(p) = &cli.minimax_vae {
        service.register_minimax_vae_path(p.display().to_string());
    }

    let asset_dir = cli
        .asset_dir
        .clone()
        .unwrap_or_else(|| PathBuf::from("ferrite-server-assets"));
    let assets = Arc::new(
        ferrite_server::assets::AssetStore::new(
            asset_dir.clone(),
            cli.max_asset_mb.saturating_mul(1024 * 1024),
        )
        .map_err(|e| format!("asset store: {e}"))?,
    );

    let config = Arc::new(ServerConfig {
        bind: cli.bind,
        api_key: cli.api_key.clone(),
        cors_origins: cli.cors_origins.clone(),
        serve_ui_dir: cli.serve_ui.clone(),
        asset_dir,
        max_asset_bytes: cli.max_asset_mb.saturating_mul(1024 * 1024),
        max_upload_bytes: 64 * 1024 * 1024,
    });

    let state = ServerState::new(
        Arc::clone(&service),
        Arc::clone(&assets),
        Arc::clone(&config),
    );
    let app = build_router(state);

    let listener = tokio::net::TcpListener::bind(config.bind)
        .await
        .map_err(|e| format!("bind {}: {e}", config.bind))?;
    let actual = listener.local_addr().map_err(|e| e.to_string())?;
    eprintln!("ferrite-server listening on http://{actual}");

    // Bounded graceful-drain guard: `drain_started_rx` resolves once a shutdown signal fires
    // and axum begins draining in-flight connections. Long-lived SSE/WS streams could otherwise
    // pin the drain forever, so it is capped at `SHUTDOWN_DRAIN_TIMEOUT`. No tasks are spawned:
    // whichever branch wins below, everything else is dropped cleanly when `run` returns.
    let (drain_started_tx, drain_started_rx) = tokio::sync::oneshot::channel::<()>();
    let server = axum::serve(listener, app).with_graceful_shutdown(async move {
        let sig = shutdown_signal().await;
        eprintln!("ferrite-server received {sig}, starting graceful shutdown...");
        // A send error here only means the drain guard already stopped listening (the server
        // finished or errored first), which is harmless.
        let _ = drain_started_tx.send(());
    });

    let drain_guard = async {
        match drain_started_rx.await {
            Ok(()) => tokio::time::sleep(SHUTDOWN_DRAIN_TIMEOUT).await,
            // Sender dropped without a signal ever firing: keep this branch dormant so that
            // only a real drain timeout can win the race below.
            Err(_) => std::future::pending::<()>().await,
        }
    };

    tokio::select! {
        res = server => res.map_err(|e| format!("server: {e}"))?,
        _ = drain_guard => {
            return Err(format!(
                "graceful drain exceeded {}s after shutdown signal",
                SHUTDOWN_DRAIN_TIMEOUT.as_secs()
            ));
        }
    }

    Ok(())
}

/// Upper bound on how long in-flight connections may take to drain after a shutdown signal
/// before the process is forced down (long-lived SSE/WS streams could otherwise pin it forever).
const SHUTDOWN_DRAIN_TIMEOUT: Duration = Duration::from_secs(30);

/// Cross-platform graceful-shutdown trigger: resolves on SIGINT/SIGTERM (Unix) or Ctrl-C
/// elsewhere and returns the triggering signal's name for logging. Signal registration or
/// delivery failures are reported loudly via `eprintln!` — never silently swallowed with
/// `let _ =` and never panicked on with `unwrap()`. As a last resort after a loud diagnostic
/// we still proceed with the graceful shutdown so the process cannot wedge unresponsive.
#[cfg(unix)]
async fn shutdown_signal() -> &'static str {
    use tokio::signal::unix::{self, SignalKind};

    let mut sigterm = match unix::signal(SignalKind::terminate()) {
        Ok(stream) => stream,
        Err(e) => {
            eprintln!(
                "ferrite-server: failed to register SIGTERM handler ({e}); falling back to SIGINT-only shutdown"
            );
            return match tokio::signal::ctrl_c().await {
                Ok(()) => "SIGINT",
                Err(e) => {
                    eprintln!(
                        "ferrite-server: SIGINT handler failed ({e}); proceeding with graceful shutdown"
                    );
                    "SIGINT"
                }
            };
        }
    };

    tokio::select! {
        res = tokio::signal::ctrl_c() => match res {
            Ok(()) => "SIGINT",
            Err(e) => {
                eprintln!("ferrite-server: SIGINT handler failed ({e}); continuing to wait for SIGTERM");
                match sigterm.recv().await {
                    Some(()) => "SIGTERM",
                    None => {
                        eprintln!("ferrite-server: SIGTERM stream closed unexpectedly; proceeding with graceful shutdown");
                        "SIGTERM"
                    }
                }
            }
        },
        res = sigterm.recv() => match res {
            Some(()) => "SIGTERM",
            None => {
                eprintln!("ferrite-server: SIGTERM stream closed unexpectedly; proceeding with graceful shutdown");
                "SIGTERM"
            }
        },
    }
}

/// Non-Unix parity build: wait cleanly on Ctrl-C and report it as `SIGINT`.
#[cfg(not(unix))]
async fn shutdown_signal() -> &'static str {
    match tokio::signal::ctrl_c().await {
        Ok(()) => "SIGINT",
        Err(e) => {
            eprintln!(
                "ferrite-server: ctrl-c handler failed ({e}); proceeding with graceful shutdown"
            );
            "SIGINT"
        }
    }
}
