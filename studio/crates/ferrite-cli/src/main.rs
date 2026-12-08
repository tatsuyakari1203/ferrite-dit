//! `ferrite` binary entry point.

#![deny(clippy::all)]

use clap::Parser;

fn main() -> std::process::ExitCode {
    let cli = ferrite_cli::cli::Cli::parse();
    let rt = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("ferrite: failed to build tokio runtime: {e}");
            return std::process::ExitCode::FAILURE;
        }
    };
    match rt.block_on(ferrite_cli::run(cli)) {
        Ok(_) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("ferrite: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}
