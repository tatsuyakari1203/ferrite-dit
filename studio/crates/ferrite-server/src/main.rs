//! `ferrite-server` binary: LAN/WAN remote deployment of Ferrite-DiT for Studio Web/Tauri,
//! ComfyUI remote nodes, CLI, and MCP clients.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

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

    let server = axum::serve(listener, app).with_graceful_shutdown(async {
        let _ = tokio::signal::ctrl_c().await;
    });
    server.await.map_err(|e| format!("server: {e}"))
}
