//! Wave FD-W25n CLI tests: clap parsing for `lens-match` (defaults, `-i`/`-o` shorts, aliases),
//! preset resolution (`off` / `wide-13to27` / `pro` / `subtle` / `natural` + unknown rejection),
//! opacity validation, `--dry-run` offline behavior (no output write), and clean missing-input /
//! missing-DLL errors — all fully offline (temp dirs via [`std::env::temp_dir`]; no hardcoded
//! `/home/` or `/tmp/` paths; zero GPU required).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use clap::Parser;

use ferrite_cli::cli::{Cli, Command, LensMatchArgs};
use ferrite_cli::local;

struct TempGuard(PathBuf);

static COUNTER: AtomicU64 = AtomicU64::new(0);

impl TempGuard {
    fn new(prefix: &str) -> Self {
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("{prefix}-{}-{seq}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }
}

impl Drop for TempGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Write a zero-filled RGB PNG of the given dimensions into `dir`.
fn write_rgb_png(dir: &Path, name: &str, w: u32, h: u32) -> PathBuf {
    use image::{ColorType, ImageEncoder};
    let img = image::RgbImage::new(w, h);
    let path = dir.join(name);
    let file = std::fs::File::create(&path).expect("create png");
    image::codecs::png::PngEncoder::new(std::io::BufWriter::new(file))
        .write_image(img.as_raw(), w, h, ColorType::Rgb8.into())
        .expect("encode png");
    path
}

fn parse(argv: &[&str]) -> Result<Cli, clap::Error> {
    Cli::try_parse_from(argv)
}

fn lens_args(input: impl Into<PathBuf>, out: impl Into<PathBuf>) -> LensMatchArgs {
    LensMatchArgs {
        input: input.into(),
        out: out.into(),
        preset: String::from("wide-13to27"),
        opacity: 1.0,
        linear: false,
        dry_run: false,
        lib_path: None,
    }
}

// ---------------------------------------------------------------------------
// Clap parsing: lens-match
// ---------------------------------------------------------------------------

#[test]
fn lens_match_defaults_parse() {
    let cli = parse(&[
        "ferrite",
        "lens-match",
        "--input",
        "in.png",
        "--out",
        "out.png",
    ])
    .expect("lens-match parses with defaults");
    match cli.command {
        Command::LensMatch(args) => {
            assert_eq!(args.input, PathBuf::from("in.png"));
            assert_eq!(args.out, PathBuf::from("out.png"));
            assert_eq!(args.preset, "wide-13to27");
            assert_eq!(args.opacity, 1.0);
            assert!(!args.linear);
            assert!(!args.dry_run);
            assert!(args.lib_path.is_none());
        }
        other => panic!("expected LensMatch, got {other:?}"),
    }
}

#[test]
fn lens_match_parses_all_flags_and_shorts() {
    let cli = parse(&[
        "ferrite",
        "--json",
        "lens-match",
        "-i",
        "in.jpg",
        "-o",
        "out.jpg",
        "--preset",
        "subtle",
        "--opacity",
        "0.25",
        "--linear",
        "--dry-run",
    ])
    .expect("lens-match parses with explicit flags");
    assert!(cli.json);
    match cli.command {
        Command::LensMatch(args) => {
            assert_eq!(args.input, PathBuf::from("in.jpg"));
            assert_eq!(args.out, PathBuf::from("out.jpg"));
            assert_eq!(args.preset, "subtle");
            assert!((args.opacity - 0.25).abs() < f32::EPSILON);
            assert!(args.linear);
            assert!(args.dry_run);
        }
        other => panic!("expected LensMatch, got {other:?}"),
    }
}

#[test]
fn lens_match_accepts_alias_presets_at_parse_time() {
    // The preset is a free string at the clap layer; aliases must parse cleanly and be resolved
    // by `local::lens_preset_of` (tested below).
    for alias in ["pro", "natural", "off", "wide-13to27"] {
        let cli = parse(&[
            "ferrite",
            "lens-match",
            "--input",
            "in.png",
            "--out",
            "out.png",
            "--preset",
            alias,
        ])
        .expect("alias preset parses");
        match cli.command {
            Command::LensMatch(args) => assert_eq!(args.preset, alias),
            other => panic!("expected LensMatch, got {other:?}"),
        }
    }
}

#[test]
fn lens_match_rejects_missing_required_flags() {
    // Required flags are enforced by clap.
    assert!(parse(&["ferrite", "lens-match", "--out", "out.png"]).is_err());
    assert!(parse(&["ferrite", "lens-match", "--input", "in.png"]).is_err());
    assert!(parse(&["ferrite", "lens-match"]).is_err());
}

// ---------------------------------------------------------------------------
// Preset resolution (pure, offline)
// ---------------------------------------------------------------------------

#[test]
fn lens_preset_of_maps_names_and_aliases() {
    use ferrite_studio_core::LensMatchPreset;
    assert_eq!(local::lens_preset_of("off").unwrap(), LensMatchPreset::Off);
    assert_eq!(
        local::lens_preset_of("wide-13to27").unwrap(),
        LensMatchPreset::Wide13To27Pro
    );
    assert_eq!(
        local::lens_preset_of("pro").unwrap(),
        LensMatchPreset::Wide13To27Pro
    );
    assert_eq!(
        local::lens_preset_of("subtle").unwrap(),
        LensMatchPreset::SubtleNatural
    );
    assert_eq!(
        local::lens_preset_of("natural").unwrap(),
        LensMatchPreset::SubtleNatural
    );
    // Whitespace + case tolerance.
    assert_eq!(
        local::lens_preset_of("  PRO ").unwrap(),
        LensMatchPreset::Wide13To27Pro
    );
    assert_eq!(
        local::lens_preset_of("Natural").unwrap(),
        LensMatchPreset::SubtleNatural
    );
}

#[test]
fn lens_preset_of_rejects_unknown_cleanly() {
    let err = local::lens_preset_of("bogus").unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("unknown lens-match preset"), "{msg}");
    assert!(
        msg.contains("wide-13to27") && msg.contains("subtle"),
        "{msg}"
    );
}

#[test]
fn lens_preset_name_is_canonical() {
    use ferrite_studio_core::LensMatchPreset;
    assert_eq!(local::lens_preset_name(LensMatchPreset::Off), "off");
    assert_eq!(
        local::lens_preset_name(LensMatchPreset::Wide13To27Pro),
        "wide-13to27"
    );
    assert_eq!(
        local::lens_preset_name(LensMatchPreset::SubtleNatural),
        "subtle"
    );
}

// ---------------------------------------------------------------------------
// Validation error paths (offline; no engine / file access needed)
// ---------------------------------------------------------------------------

#[test]
fn invalid_opacity_rejected_offline() {
    // Validation runs before any image load: a missing input file must not matter.
    let mut args = lens_args("does-not-exist.png", "out.png");
    args.opacity = 1.5;
    let err = local::lens_match(&args).unwrap_err();
    assert!(err.to_string().contains("--opacity"), "{err}");

    let mut args = lens_args("does-not-exist.png", "out.png");
    args.opacity = f32::NAN;
    let err = local::lens_match(&args).unwrap_err();
    assert!(err.to_string().contains("--opacity"), "{err}");

    let mut args = lens_args("does-not-exist.png", "out.png");
    args.opacity = -0.5;
    let err = local::lens_match(&args).unwrap_err();
    assert!(err.to_string().contains("--opacity"), "{err}");

    // Even in dry-run mode the opacity gate fires first.
    let mut args = lens_args("does-not-exist.png", "out.png");
    args.opacity = f32::INFINITY;
    args.dry_run = true;
    let err = local::lens_match(&args).unwrap_err();
    assert!(err.to_string().contains("--opacity"), "{err}");
}

#[test]
fn unknown_preset_rejected_before_engine_or_file_access() {
    // A missing input file must not matter: preset resolution precedes image load and engine use.
    let mut args = lens_args("does-not-exist.png", "out.png");
    args.preset = String::from("tele-85to135");
    let err = local::lens_match(&args).unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("unknown lens-match preset"), "{msg}");
    assert!(!msg.contains("open"), "{msg}");

    // Same in dry-run mode.
    let mut args = lens_args("does-not-exist.png", "out.png");
    args.preset = String::from("");
    args.dry_run = true;
    let err = local::lens_match(&args).unwrap_err();
    assert!(
        err.to_string().contains("unknown lens-match preset"),
        "{err}"
    );
}

// ---------------------------------------------------------------------------
// Dry-run behavior (offline; CPU mirror config fallback, no output write)
// ---------------------------------------------------------------------------

#[test]
fn dry_run_builds_config_without_writing_output() {
    let g = TempGuard::new("w25n-dryrun");
    let input = write_rgb_png(&g.0, "in.png", 2, 2);
    let out = g.0.join("out.png");
    let mut args = lens_args(&input, out.clone());
    args.dry_run = true;
    args.lib_path = Some(g.0.join("definitely-missing-ferrite_dit.so"));
    let value = local::lens_match(&args).expect("dry run succeeds offline");
    assert_eq!(value["dry_run"], serde_json::json!(true));
    assert_eq!(value["preset"], serde_json::json!("wide-13to27"));
    assert_eq!(value["opacity"], serde_json::json!(1.0));
    assert_eq!(value["linear"], serde_json::json!(false));
    assert_eq!(value["config"]["input_is_linear"], serde_json::json!(0));
    assert!(value["message"].as_str().unwrap().contains("dry run"));
    // The output file must NOT have been created.
    assert!(!out.exists(), "dry run wrote the output file");

    // Aliases resolve to canonical receipt names in the dry-run summary.
    let mut pro = lens_args(&input, g.0.join("out-pro.png"));
    pro.preset = String::from("pro");
    pro.dry_run = true;
    pro.lib_path = Some(g.0.join("definitely-missing-ferrite_dit.so"));
    let value = local::lens_match(&pro).expect("pro alias dry run succeeds");
    assert_eq!(value["preset"], serde_json::json!("wide-13to27"));

    let mut natural = lens_args(&input, g.0.join("out-natural.png"));
    natural.preset = String::from("natural");
    natural.dry_run = true;
    natural.linear = true;
    natural.lib_path = Some(g.0.join("definitely-missing-ferrite_dit.so"));
    let value = local::lens_match(&natural).expect("natural alias dry run succeeds");
    assert_eq!(value["preset"], serde_json::json!("subtle"));
    assert_eq!(value["linear"], serde_json::json!(true));
    assert_eq!(value["config"]["input_is_linear"], serde_json::json!(1));

    // `off` forces zero opacity in the built config regardless of the requested opacity.
    let mut off = lens_args(&input, g.0.join("out-off.png"));
    off.preset = String::from("off");
    off.opacity = 0.8;
    off.dry_run = true;
    off.lib_path = Some(g.0.join("definitely-missing-ferrite_dit.so"));
    let value = local::lens_match(&off).expect("off preset dry run succeeds");
    assert_eq!(value["preset"], serde_json::json!("off"));
    assert_eq!(value["config"]["opacity"], serde_json::json!(0.0));
}

// ---------------------------------------------------------------------------
// IO / engine error paths (clean, non-panic)
// ---------------------------------------------------------------------------

#[test]
fn missing_input_file_clean_io_error() {
    let g = TempGuard::new("w25n-io");
    let mut args = lens_args(g.0.join("missing.png"), g.0.join("out.png"));
    args.lib_path = Some(g.0.join("missing-lib.so"));
    let err = local::lens_match(&args).unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("open"), "{msg}");
}

#[test]
fn missing_dll_clean_error() {
    // Deterministic layer check: probing an explicitly-absent library yields a clean error from
    // the exact symbol resolution the CLI relies on (never a panic).
    let g = TempGuard::new("w25n-dll");
    let bogus = g.0.join("definitely-missing-ferrite_dit.so");
    let engine =
        ferrite_studio_core::ffi::DynamicEngine::probe_from_paths(std::slice::from_ref(&bogus));
    let err_msg = engine
        .photo_color_optics()
        .err()
        .map(|e| e.to_string())
        .expect("probing an absent library must fail cleanly");
    assert!(!err_msg.is_empty());

    // Command level: with valid inputs and an absent --lib-path the command must either run
    // cleanly (host has the DLL + CUDA) or surface a descriptive non-panic error.
    let input = write_rgb_png(&g.0, "in.png", 2, 2);
    let mut args = lens_args(input, g.0.join("out.png"));
    args.lib_path = Some(bogus);
    match local::lens_match(&args) {
        Ok(v) => assert!(v.get("output").is_some()),
        Err(e) => {
            let msg = e.to_string();
            assert!(
                msg.contains("libferrite_dit.so")
                    || msg.contains("ferrite_dit.dll")
                    || msg.contains("CUDA")
                    || msg.contains("lens-match"),
                "unexpected error: {msg}"
            );
        }
    }
}
