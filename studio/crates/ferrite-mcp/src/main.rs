//! `ferrite-mcp` binary: dual-mode stdio JSON-RPC 2.0 MCP server for Ferrite-DiT.
//! All logs/errors go strictly to stderr; stdout carries only compact JSON-RPC lines.

#![deny(clippy::all)]

use clap::Parser;
use ferrite_mcp::{Cli, McpBackend, build_backend, serve_stdio};

#[tokio::main]
async fn main() {
    let cli = Cli::parse();
    if !cli.stdio {
        eprintln!(
            "ferrite-mcp: warning: only the stdio transport is supported; continuing with --stdio"
        );
    }
    let backend = match build_backend(&cli) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("ferrite-mcp: {e}");
            std::process::exit(1);
        }
    };
    match &backend {
        McpBackend::Local(_) => eprintln!("ferrite-mcp: local mode (in-process ferrite-server)"),
        McpBackend::Remote(client) => eprintln!("ferrite-mcp: remote mode -> {}", client.base()),
    }
    if let Err(e) = serve_stdio(
        backend,
        tokio::io::BufReader::new(tokio::io::stdin()),
        tokio::io::stdout(),
    )
    .await
    {
        eprintln!("ferrite-mcp: {e}");
        std::process::exit(1);
    }
}
