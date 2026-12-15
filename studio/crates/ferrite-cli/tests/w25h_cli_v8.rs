//! Wave FD-W25h CLI tests: clap parsing for `skin-blotch-v8` / `roi-chain-lock`, shape-spec
//! parsing & validation errors, >16-shape rejection, `--server` remote routing, invalid opacity /
//! chain-threshold / mask dims, and clean missing-DLL errors — all fully offline (temp dirs via
//! [`std::env::temp_dir`]; no hardcoded `/home/` or `/tmp/` paths).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use clap::Parser;

use ferrite_cli::cli::{Cli, Command, RoiChainLockArgs, SkinBlotchV8Args, SkinBlotchV8PresetArg};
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

fn skin_args(input: impl Into<PathBuf>, out: impl Into<PathBuf>) -> SkinBlotchV8Args {
    SkinBlotchV8Args {
        input: input.into(),
        out: out.into(),
        preset: SkinBlotchV8PresetArg::Standard,
        opacity: 1.0,
        protect_mask: None,
        chain_mask: None,
        linear: false,
        lib_path: None,
    }
}

fn roi_args(
    composited: impl Into<PathBuf>,
    orig: impl Into<PathBuf>,
    out: impl Into<PathBuf>,
) -> RoiChainLockArgs {
    RoiChainLockArgs {
        composited: composited.into(),
        orig: orig.into(),
        out: out.into(),
        chain_mask: None,
        chain_threshold: 0.15,
        rect: vec![],
        ellipse: vec![],
        normalized: false,
        lib_path: None,
    }
}

fn cli_with(server: Option<String>, command: Command) -> Cli {
    Cli {
        server,
        api_key: None,
        json: false,
        lib: None,
        models: vec![],
        vae: None,
        te: None,
        tokenizer: None,
        seedvr2_vae: None,
        minimax_vae: None,
        moge2: None,
        command,
    }
}

// ---------------------------------------------------------------------------
// Clap parsing: skin-blotch-v8
// ---------------------------------------------------------------------------

#[test]
fn skin_blotch_v8_defaults_parse() {
    let cli = parse(&[
        "ferrite",
        "skin-blotch-v8",
        "--input",
        "in.png",
        "--out",
        "out.png",
    ])
    .expect("skin-blotch-v8 parses with defaults");
    assert!(!cli.json);
    match cli.command {
        Command::SkinBlotchV8(args) => {
            assert_eq!(args.input, PathBuf::from("in.png"));
            assert_eq!(args.out, PathBuf::from("out.png"));
            assert_eq!(args.preset, SkinBlotchV8PresetArg::Standard);
            assert_eq!(args.opacity, 1.0);
            assert!(args.protect_mask.is_none());
            assert!(args.chain_mask.is_none());
            assert!(!args.linear);
            assert!(args.lib_path.is_none());
        }
        other => panic!("expected SkinBlotchV8, got {other:?}"),
    }
}

#[test]
fn skin_blotch_v8_parses_all_flags() {
    let cli = parse(&[
        "ferrite",
        "--json",
        "skin-blotch-v8",
        "--input",
        "in.jpg",
        "--out",
        "out.jpg",
        "--preset",
        "angel-tan",
        "--opacity",
        "0.75",
        "--protect-mask",
        "prot.png",
        "--chain-mask",
        "chain.png",
        "--linear",
    ])
    .expect("skin-blotch-v8 parses with explicit flags");
    assert!(cli.json);
    match cli.command {
        Command::SkinBlotchV8(args) => {
            assert_eq!(args.preset, SkinBlotchV8PresetArg::AngelTan);
            assert!((args.opacity - 0.75).abs() < f32::EPSILON);
            assert_eq!(args.protect_mask, Some(PathBuf::from("prot.png")));
            assert_eq!(args.chain_mask, Some(PathBuf::from("chain.png")));
            assert!(args.linear);
        }
        other => panic!("expected SkinBlotchV8, got {other:?}"),
    }
}

#[test]
fn skin_blotch_v8_rejects_bad_preset_and_opacity() {
    assert!(
        parse(&[
            "ferrite",
            "skin-blotch-v8",
            "--input",
            "in.png",
            "--out",
            "out.png",
            "--preset",
            "bogus",
        ])
        .is_err()
    );
    assert!(
        parse(&[
            "ferrite",
            "skin-blotch-v8",
            "--input",
            "in.png",
            "--out",
            "out.png",
            "--opacity",
            "abc",
        ])
        .is_err()
    );
    // Required flags are enforced by clap.
    assert!(parse(&["ferrite", "skin-blotch-v8", "--out", "out.png"]).is_err());
    assert!(parse(&["ferrite", "skin-blotch-v8", "--input", "in.png"]).is_err());
}

// ---------------------------------------------------------------------------
// Clap parsing: roi-chain-lock
// ---------------------------------------------------------------------------

#[test]
fn roi_chain_lock_defaults_parse() {
    let cli = parse(&[
        "ferrite",
        "roi-chain-lock",
        "--composited",
        "comp.png",
        "--orig",
        "orig.png",
        "--out",
        "out.png",
    ])
    .expect("roi-chain-lock parses with defaults");
    match cli.command {
        Command::RoiChainLock(args) => {
            assert_eq!(args.composited, PathBuf::from("comp.png"));
            assert_eq!(args.orig, PathBuf::from("orig.png"));
            assert_eq!(args.out, PathBuf::from("out.png"));
            assert!(args.chain_mask.is_none());
            assert!((args.chain_threshold - 0.15).abs() < f32::EPSILON);
            assert!(args.rect.is_empty());
            assert!(args.ellipse.is_empty());
            assert!(!args.normalized);
            assert!(args.lib_path.is_none());
        }
        other => panic!("expected RoiChainLock, got {other:?}"),
    }
}

#[test]
fn roi_chain_lock_parses_shapes_and_flags() {
    let cli = parse(&[
        "ferrite",
        "roi-chain-lock",
        "--composited",
        "comp.png",
        "--orig",
        "orig.png",
        "--out",
        "out.jpg",
        "--chain-mask",
        "chain.png",
        "--chain-threshold",
        "0.42",
        "--rect",
        "10,20,100,200,8",
        "--rect",
        "0,0,64,64",
        "--ellipse",
        "120,90,30,20,0.5,4",
        "--normalized",
    ])
    .expect("roi-chain-lock parses shapes and flags");
    match cli.command {
        Command::RoiChainLock(args) => {
            assert_eq!(args.chain_mask, Some(PathBuf::from("chain.png")));
            assert!((args.chain_threshold - 0.42).abs() < f32::EPSILON);
            assert_eq!(args.rect.len(), 2);
            assert_eq!(args.ellipse.len(), 1);
            assert!(args.normalized);
            assert_eq!(args.out, PathBuf::from("out.jpg"));
        }
        other => panic!("expected RoiChainLock, got {other:?}"),
    }
}

#[test]
fn roi_chain_lock_rejects_bad_threshold() {
    assert!(
        parse(&[
            "ferrite",
            "roi-chain-lock",
            "--composited",
            "comp.png",
            "--orig",
            "orig.png",
            "--out",
            "out.png",
            "--chain-threshold",
            "nope",
        ])
        .is_err()
    );
    // Required flags are enforced by clap.
    assert!(parse(&["ferrite", "roi-chain-lock", "--orig", "o.png"]).is_err());
}

// ---------------------------------------------------------------------------
// Shape-spec parsing & validation (pure, offline)
// ---------------------------------------------------------------------------

#[test]
fn parse_shapes_valid_specs() {
    let rects = vec![String::from("10,20,100,200"), String::from("1,2,3,4,8")];
    let ellipses = vec![
        String::from("50,60,30,20,0.5"),
        String::from("7,8,9,10,1.5,4"),
    ];
    let shapes = local::parse_protected_shapes(&rects, &ellipses, false).expect("valid shapes");
    assert_eq!(shapes.len(), 4);
    match shapes[0] {
        ferrite_studio_core::ProtectedShape::Rect {
            x0,
            y0,
            x1,
            y1,
            feather_px,
            normalized,
        } => {
            assert_eq!((x0, y0, x1, y1), (10.0, 20.0, 100.0, 200.0));
            assert_eq!(feather_px, 0.0); // default when the 5th field is absent
            assert!(!normalized);
        }
        other => panic!("expected Rect, got {other:?}"),
    }
    match shapes[1] {
        ferrite_studio_core::ProtectedShape::Rect { feather_px, .. } => {
            assert_eq!(feather_px, 8.0);
        }
        other => panic!("expected Rect, got {other:?}"),
    }
    match shapes[2] {
        ferrite_studio_core::ProtectedShape::RotatedEllipse {
            cx,
            cy,
            rx,
            ry,
            angle_rad,
            feather_px,
            normalized,
        } => {
            assert_eq!((cx, cy), (50.0, 60.0));
            assert_eq!((rx, ry), (30.0, 20.0));
            assert_eq!(angle_rad, 0.5);
            assert_eq!(feather_px, 0.0); // default when the 6th field is absent
            assert!(!normalized);
        }
        other => panic!("expected RotatedEllipse, got {other:?}"),
    }
    match shapes[3] {
        ferrite_studio_core::ProtectedShape::RotatedEllipse { feather_px, .. } => {
            assert_eq!(feather_px, 4.0);
        }
        other => panic!("expected RotatedEllipse, got {other:?}"),
    }
    // The normalized flag propagates to every parsed shape.
    let shapes = local::parse_protected_shapes(&rects[..1], &[], true).expect("normalized ok");
    match shapes[0] {
        ferrite_studio_core::ProtectedShape::Rect { normalized, .. } => assert!(normalized),
        other => panic!("expected Rect, got {other:?}"),
    }
}

#[test]
fn parse_shapes_rejects_bad_field_counts() {
    // Too few / too many fields for both kinds.
    let err = local::parse_protected_shapes(&["1,2,3".to_string()], &[], false).unwrap_err();
    assert!(err.to_string().contains("--rect"), "{err}");
    local::parse_protected_shapes(&["1,2,3,4,5,6".to_string()], &[], false)
        .expect_err("6-field rect rejected");
    local::parse_protected_shapes(&[], &["1,2,3".to_string()], false)
        .expect_err("3-field ellipse rejected");
    local::parse_protected_shapes(&[], &["1,2,3,4,5,6,7".to_string()], false)
        .expect_err("7-field ellipse rejected");
}

#[test]
fn parse_shapes_rejects_non_finite_and_garbage() {
    // Non-numeric field text.
    let err = local::parse_protected_shapes(&["a,b,c,d".to_string()], &[], false).unwrap_err();
    assert!(err.to_string().contains("not a float"), "{err}");
    // Literally-finite-check floats ("nan" / "inf" parse as f32 but fail is_finite).
    local::parse_protected_shapes(&["nan,0,1,1".to_string()], &[], false)
        .expect_err("nan rect rejected");
    local::parse_protected_shapes(&["inf,0,1,1".to_string()], &[], false)
        .expect_err("inf rect rejected");
    local::parse_protected_shapes(&[], &["1,2,nan,1,0".to_string()], false)
        .expect_err("nan ellipse rejected");
}

#[test]
fn parse_shapes_rejects_inverted_rects_and_bad_radii() {
    // Inverted / degenerate rects (x1 <= x0 or y1 <= y0).
    let err = local::parse_protected_shapes(&["10,20,10,200".to_string()], &[], false).unwrap_err();
    assert!(err.to_string().contains("inverted"), "{err}");
    local::parse_protected_shapes(&["10,200,100,20".to_string()], &[], false)
        .expect_err("vertically inverted rect rejected");
    // Non-positive ellipse radii and negative feather.
    let err = local::parse_protected_shapes(&[], &["1,2,0,20,0".to_string()], false).unwrap_err();
    assert!(err.to_string().contains("positive radii"), "{err}");
    local::parse_protected_shapes(&[], &["1,2,30,-20,0".to_string()], false)
        .expect_err("negative ry ellipse rejected");
    local::parse_protected_shapes(&["1,2,3,4,-1".to_string()], &[], false)
        .expect_err("negative rect feather rejected");
    local::parse_protected_shapes(&[], &["1,2,30,20,0,-1".to_string()], false)
        .expect_err("negative ellipse feather rejected");
}

#[test]
fn parse_shapes_rejects_more_than_16() {
    let rects: Vec<String> = (0..17).map(|i| format!("{i},0,{},1", i + 1)).collect();
    let err = local::parse_protected_shapes(&rects, &[], false).unwrap_err();
    assert!(err.to_string().contains("16"), "{err}");
    // Mixed kinds count together toward the same cap.
    let ellipses: Vec<String> = (0..8).map(|i| format!("{i},{i},5,5,0")).collect();
    local::parse_protected_shapes(&rects[..9], &ellipses, false).expect_err("17 mixed rejected");
    // Exactly 16 is fine.
    let shapes = local::parse_protected_shapes(&rects[..16], &[], false).expect("16 shapes ok");
    assert_eq!(shapes.len(), 16);
}

// ---------------------------------------------------------------------------
// --server remote routing (Wave FD-W25p: no longer rejected)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn server_routes_skin_blotch_v8_to_remote_upload() {
    let cli = cli_with(
        Some("http://127.0.0.1:9".to_string()),
        Command::SkinBlotchV8(skin_args("in.png", "out.png")),
    );
    let err = ferrite_cli::run(cli).await.unwrap_err();
    // No longer rejected outright: remote mode is wired and fails reading the missing input.
    assert!(!err.to_string().contains("--server"), "{err}");
    assert!(matches!(err, ferrite_cli::CliError::Io(_)), "{err:?}");
}

#[tokio::test]
async fn server_routes_roi_chain_lock_to_remote_upload() {
    let cli = cli_with(
        Some("http://127.0.0.1:9".to_string()),
        Command::RoiChainLock(roi_args("comp.png", "orig.png", "out.png")),
    );
    let err = ferrite_cli::run(cli).await.unwrap_err();
    assert!(!err.to_string().contains("--server"), "{err}");
    assert!(matches!(err, ferrite_cli::CliError::Io(_)), "{err:?}");
}

// ---------------------------------------------------------------------------
// Offline validation errors (no engine / CUDA / DLL required)
// ---------------------------------------------------------------------------

#[test]
fn invalid_opacity_rejected_offline() {
    // Out-of-range opacity fails before any file / engine access.
    let mut args = skin_args("does-not-exist.png", "out.png");
    args.opacity = 1.5;
    let err = local::skin_blotch_v8(&args).unwrap_err();
    assert!(err.to_string().contains("--opacity"), "{err}");
    // NaN opacity likewise.
    let mut args = skin_args("does-not-exist.png", "out.png");
    args.opacity = f32::NAN;
    let err = local::skin_blotch_v8(&args).unwrap_err();
    assert!(err.to_string().contains("--opacity"), "{err}");
    // Negative opacity likewise.
    let mut args = skin_args("does-not-exist.png", "out.png");
    args.opacity = -0.5;
    let err = local::skin_blotch_v8(&args).unwrap_err();
    assert!(err.to_string().contains("--opacity"), "{err}");
}

#[test]
fn invalid_chain_threshold_rejected_offline() {
    let mut args = roi_args("does-not-exist.png", "also-missing.png", "out.png");
    args.chain_threshold = f32::NAN;
    let err = local::roi_chain_lock(&args).unwrap_err();
    assert!(err.to_string().contains("--chain-threshold"), "{err}");
}

#[test]
fn missing_input_file_clean_io_error() {
    let g = TempGuard::new("w25h-io");
    let mut args = skin_args(g.0.join("missing.png"), g.0.join("out.png"));
    args.lib_path = Some(g.0.join("missing-lib.so"));
    let err = local::skin_blotch_v8(&args).unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("open"), "{msg}");
}

#[test]
fn mask_dim_mismatch_clean_error() {
    let g = TempGuard::new("w25h-dims");
    let input = write_rgb_png(&g.0, "in.png", 2, 2);
    let mask = write_rgb_png(&g.0, "mask.png", 3, 3);
    let mut args = skin_args(input, g.0.join("out.png"));
    args.chain_mask = Some(mask);
    args.lib_path = Some(g.0.join("missing-lib.so"));
    let err = local::skin_blotch_v8(&args).unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("--chain-mask"), "{err}");
    assert!(msg.contains("3x3") && msg.contains("2x2"), "{msg}");

    // Same for roi-chain-lock: composited vs orig dimension mismatch.
    let comp = write_rgb_png(&g.0, "comp.png", 4, 4);
    let orig = write_rgb_png(&g.0, "orig.png", 5, 5);
    let mut args = roi_args(comp, orig, g.0.join("out2.png"));
    args.lib_path = Some(g.0.join("missing-lib.so"));
    let err = local::roi_chain_lock(&args).unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("--orig"), "{msg}");
    assert!(msg.contains("5x5") && msg.contains("4x4"), "{msg}");
}

#[test]
fn missing_dll_clean_error() {
    // Deterministic layer check: probing an explicitly-absent library yields a clean error from
    // the exact symbol resolution the CLI relies on (never a panic).
    let g = TempGuard::new("w25h-dll");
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
    let mut args = skin_args(input, g.0.join("out.png"));
    args.lib_path = Some(bogus.clone());
    match local::skin_blotch_v8(&args) {
        Ok(v) => assert!(v.get("output").is_some()),
        Err(e) => {
            let msg = e.to_string();
            assert!(
                msg.contains("libferrite_dit.so")
                    || msg.contains("ferrite_dit.dll")
                    || msg.contains("CUDA")
                    || msg.contains("skin-blotch-v8"),
                "unexpected error: {msg}"
            );
        }
    }

    // Same for roi-chain-lock.
    let comp = write_rgb_png(&g.0, "comp.png", 2, 2);
    let orig = write_rgb_png(&g.0, "orig.png", 2, 2);
    let mut args = roi_args(comp, orig, g.0.join("out2.png"));
    args.lib_path = Some(bogus);
    match local::roi_chain_lock(&args) {
        Ok(v) => assert!(v.get("output").is_some()),
        Err(e) => {
            let msg = e.to_string();
            assert!(
                msg.contains("libferrite_dit.so")
                    || msg.contains("ferrite_dit.dll")
                    || msg.contains("CUDA")
                    || msg.contains("roi-chain-lock"),
                "unexpected error: {msg}"
            );
        }
    }
}
