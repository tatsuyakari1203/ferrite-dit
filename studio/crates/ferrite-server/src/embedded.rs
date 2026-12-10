//! Wave FD-S3: Embedded Loopback Studio Server.
//!
//! Hosts the exact same [`crate::build_router`] surface as the standalone `ferrite-server` binary on a
//! dedicated background OS thread with its own tokio runtime, bound to `127.0.0.1` so the Tauri v2
//! desktop shell (and any local CLI/bridge tool) can share the caller's [`StudioService`] engine state
//! over real HTTP with per-launch Bearer auth. When `preferred_port` is `None` or `Some(0)` the listener
//! binds `127.0.0.1:0` and the OS assigns an ephemeral free port.
//!
//! Zero `.unwrap()` / `.expect()` in this module by contract (Cold-Eyes rule for `src/`).

use std::net::{SocketAddr, TcpListener};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tokio::sync::oneshot;
use uuid::Uuid;

use ferrite_studio_core::StudioService;

use crate::assets::AssetStore;
use crate::{ServerConfig, ServerState, build_router};

/// Loopback + Tauri webview CORS origins allowed against the embedded server (including the Vite
/// dev-server ports used by `tauri dev` so dev-mode CORS preflight passes).
const EMBEDDED_CORS_ORIGINS: [&str; 9] = [
    "http://127.0.0.1",
    "http://localhost",
    "tauri://localhost",
    "http://tauri.localhost",
    "https://tauri.localhost",
    "http://127.0.0.1:1420",
    "http://localhost:1420",
    "http://127.0.0.1:5173",
    "http://localhost:5173",
];

/// Public description of a running embedded loopback server (safe to hand across Tauri IPC).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalServerInfo {
    /// Full base URL, e.g. `http://127.0.0.1:54321`.
    pub url: String,
    /// Bound TCP port (OS-assigned ephemeral port when spawned with `None` / `Some(0)`).
    pub port: u16,
    /// Fresh per-launch 64-hex-char Bearer token guarding every `/v1/*` protected route.
    pub token: String,
    /// True once the listening socket is bound and the serving thread is live.
    pub ready: bool,
}

/// Owns the dedicated background OS thread + tokio runtime hosting `axum::serve` for the embedded
/// loopback server. Shutdown is idempotent and also performed by [`Drop`].
pub struct EmbeddedServerHandle {
    info: LocalServerInfo,
    asset_dir: std::path::PathBuf,
    shutdown_tx: Option<oneshot::Sender<()>>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl EmbeddedServerHandle {
    /// Spawn the embedded loopback server sharing `service`. `preferred_port` of `None` or `Some(0)`
    /// binds `127.0.0.1:0` so the OS picks a free ephemeral port; any other value binds that exact
    /// port (a bind failure is reported as a typed `Err(String)`, never a panic).
    pub fn spawn(service: Arc<StudioService>, preferred_port: Option<u16>) -> Result<Self, String> {
        // Fresh per-launch credential: two UUIDv4 values concatenated => exactly 64 hex chars.
        let token = format!("{}{}", Uuid::new_v4().simple(), Uuid::new_v4().simple());

        let requested = preferred_port.unwrap_or(0);
        let listener = TcpListener::bind(("127.0.0.1", requested))
            .map_err(|e| format!("embedded loopback bind 127.0.0.1:{requested}: {e}"))?;
        let addr: SocketAddr = listener
            .local_addr()
            .map_err(|e| format!("embedded loopback local addr: {e}"))?;

        let asset_dir =
            std::env::temp_dir().join(format!("ferrite-embedded-assets-{}", &token[..16]));
        let config = ServerConfig {
            bind: addr,
            api_key: Some(token.clone()),
            cors_origins: EMBEDDED_CORS_ORIGINS
                .into_iter()
                .map(String::from)
                .collect(),
            asset_dir: asset_dir.clone(),
            ..ServerConfig::default()
        };
        let assets = Arc::new(
            AssetStore::new(config.asset_dir.clone(), crate::DEFAULT_MAX_ASSET_BYTES)
                .map_err(|e| format!("embedded asset store {}: {e}", config.asset_dir.display()))?,
        );
        let state = ServerState::new(Arc::clone(&service), assets, Arc::new(config));
        let app = build_router(state);

        let (shutdown_tx, shutdown_rx) = oneshot::channel();
        let worker = std::thread::Builder::new()
            .name("ferrite-embedded-server".to_string())
            .spawn(move || {
                let runtime = match tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(2)
                    .enable_all()
                    .build()
                {
                    Ok(rt) => rt,
                    Err(e) => {
                        eprintln!("ferrite embedded server runtime build failed: {e}");
                        return;
                    }
                };
                runtime.block_on(async move {
                    if let Err(e) = listener.set_nonblocking(true) {
                        eprintln!("ferrite embedded server set_nonblocking failed: {e}");
                        return;
                    }
                    let tokio_listener = match tokio::net::TcpListener::from_std(listener) {
                        Ok(l) => l,
                        Err(e) => {
                            eprintln!("ferrite embedded server listener conversion failed: {e}");
                            return;
                        }
                    };
                    if let Err(e) = axum::serve(tokio_listener, app)
                        .with_graceful_shutdown(async move {
                            let _ = shutdown_rx.await;
                        })
                        .await
                    {
                        eprintln!("ferrite embedded server exited: {e}");
                    }
                });
            })
            .map_err(|e| format!("embedded server thread spawn: {e}"))?;

        Ok(Self {
            info: LocalServerInfo {
                url: format!("http://{addr}"),
                port: addr.port(),
                token,
                ready: true,
            },
            asset_dir,
            shutdown_tx: Some(shutdown_tx),
            worker: Some(worker),
        })
    }

    /// Snapshot of the live server's URL / port / Bearer token / readiness flag.
    pub fn info(&self) -> LocalServerInfo {
        self.info.clone()
    }

    /// Send the graceful shutdown signal and join the serving thread cleanly. Idempotent: repeated
    /// calls (and the implicit [`Drop`] call) are no-ops once the handle has been taken.
    pub fn shutdown(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
        // Remove the per-launch temp asset dir now that the serving thread has fully exited.
        let _ = std::fs::remove_dir_all(&self.asset_dir);
    }
}

impl Drop for EmbeddedServerHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}
