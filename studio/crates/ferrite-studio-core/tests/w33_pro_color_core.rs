//! Wave FD-S1 — Pro Color Grading / Portrait Optics / RAW import / histogram / model auto-scan /
//! HQ JPEG100 export contract tests for `ferrite-studio-core`. Pure-offline: no GPU required (live
//! GPU parity is exercised by the harness runtime gate).

use std::path::PathBuf;

use ferrite_studio_core::color_grade::{
    ProColorGrade, RgbHistogram256, apply_pro_color_grade_cpu_fallback, compute_rgb_histogram,
};
use ferrite_studio_core::ffi::{DynamicEngine, EngineMode};
use ferrite_studio_core::raw_import::{
    RAW_EXTENSIONS, decode_photo_or_raw_bytes, extract_largest_embedded_jpeg, is_raw_extension,
    srgb_u8_to_linear_f32,
};
use ferrite_studio_core::recipe::{DroppedFileKind, classify_dropped_file};
use ferrite_studio_core::shot_store;
use ferrite_studio_core::{PreviewFormat, StudioService};

fn offline_service() -> StudioService {
    StudioService::with_engine(DynamicEngine::offline("w33 pro color core tests"))
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ferrite-w33-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    dir
}

/// Deterministic gradient test image (w x h RGB8).
fn gradient_image(w: u32, h: u32) -> Vec<u8> {
    let mut img = vec![0u8; w as usize * h as usize * 3];
    for (i, p) in img.chunks_mut(3).enumerate() {
        p[0] = (i as u32 * 7 % 256) as u8;
        p[1] = (i as u32 * 13 % 256) as u8;
        p[2] = (i as u32 * 29 % 256) as u8;
    }
    img
}

// ---------------------------------------------------------------------------
// 1. ProColorGrade DTO: identity default, partial JSON, fail-closed validation
// ---------------------------------------------------------------------------

#[test]
fn pro_color_grade_default_is_exact_identity() {
    let g = ProColorGrade::default();
    assert!(g.is_identity());
    assert!(g.validate().is_ok());
    // Documented identity defaults.
    assert_eq!(g.src_kelvin, 6500.0);
    assert_eq!(g.dst_kelvin, 6500.0);
    assert_eq!(g.tint_duv, 0.0);
    assert_eq!(g.wb_preserve_luma, 1.0);
    assert_eq!(g.wb_opacity, 1.0);
    assert_eq!(g.exposure_ev, 0.0);
    assert_eq!(g.contrast, 1.0);
    assert_eq!(g.saturation, 1.0);
    assert_eq!(g.curve_opacity, 1.0);
    assert_eq!(g.hsl_chroma_scale, [1.0; 8]);
    assert_eq!(g.hsl_opacity, 1.0);
    assert_eq!(g.slope, [1.0; 3]);
    assert_eq!(g.power, [1.0; 3]);
    assert_eq!(g.offset, [0.0; 3]);
    assert_eq!(g.wheels_opacity, 1.0);
    assert_eq!(g.color_match_luma, 0.8);
    assert_eq!(g.color_match_chroma, 0.85);
    assert_eq!(g.color_match_contrast, 0.7);
    assert_eq!(g.color_match_opacity, 0.0);
    assert_eq!(g.grain_size_px, 1.4);
    assert!(g.color_match_ref_shot_id.is_none());
    assert!(g.optical_sculpt_preset.is_none());
    assert!(g.skin_blotch_preset.is_none());
    assert!(g.lens_match_preset.is_none());

    // Any single deviation breaks identity.
    let g2 = ProColorGrade {
        exposure_ev: 0.5,
        ..Default::default()
    };
    assert!(!g2.is_identity());
}

#[test]
fn pro_color_grade_partial_json_deserializes_cleanly() {
    let g: ProColorGrade = serde_json::from_str(
        r#"{"exposure_ev": -1.25, "wb_enabled": true, "curve_master": [[0.0, 0.0], [1.0, 0.8]]}"#,
    )
    .expect("partial grade json");
    assert_eq!(g.exposure_ev, -1.25);
    assert!(g.wb_enabled);
    // Every untouched field falls back to its exact identity default.
    assert_eq!(g.src_kelvin, 6500.0);
    assert_eq!(g.hsl_chroma_scale, [1.0; 8]);
    assert_eq!(g.slope, [1.0; 3]);
    assert_eq!(g.power, [1.0; 3]);
    assert_eq!(g.grain_size_px, 1.4);
    assert_eq!(g.color_match_luma, 0.8);
    assert!(g.validate().is_ok());

    // Empty object == full identity default.
    let empty: ProColorGrade = serde_json::from_str("{}").expect("empty json");
    assert_eq!(empty, ProColorGrade::default());

    // Round-trips through serde without loss.
    let json = serde_json::to_string(&g).expect("serialize");
    let back: ProColorGrade = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(back, g);
}

#[test]
fn pro_color_grade_validation_fails_closed_on_nan_inf_and_ranges() {
    let cases: Vec<ProColorGrade> = vec![
        ProColorGrade {
            exposure_ev: f32::NAN,
            ..Default::default()
        },
        ProColorGrade {
            exposure_ev: f32::INFINITY,
            ..Default::default()
        },
        ProColorGrade {
            exposure_ev: f32::NEG_INFINITY,
            ..Default::default()
        },
        ProColorGrade {
            exposure_ev: 8.5,
            ..Default::default()
        }, // outside [-8, 8]
        ProColorGrade {
            src_kelvin: f32::NAN,
            ..Default::default()
        },
        ProColorGrade {
            dst_kelvin: 1999.0,
            ..Default::default()
        }, // below [2000, 25000]
        ProColorGrade {
            tint_duv: 0.06,
            ..Default::default()
        }, // outside [-0.05, 0.05]
        ProColorGrade {
            contrast: f32::NAN,
            ..Default::default()
        },
        ProColorGrade {
            saturation: -1.0,
            ..Default::default()
        }, // outside [0, 4]
        ProColorGrade {
            wb_opacity: 1.5,
            ..Default::default()
        }, // outside [0, 1]
        ProColorGrade {
            grain_size_px: f32::NAN,
            ..Default::default()
        },
        ProColorGrade {
            grain_size_px: 0.0,
            ..Default::default()
        }, // outside [0.1, 16]
        ProColorGrade {
            hsl_hue_shift_deg: [f32::NAN; 8],
            ..Default::default()
        },
        ProColorGrade {
            hsl_luma_shift: [2.0; 8],
            ..Default::default()
        }, // outside [-1, 1]
        ProColorGrade {
            slope: [0.1, 1.0, 1.0],
            ..Default::default()
        }, // outside [0.2, 4]
        ProColorGrade {
            offset: [0.6; 3],
            ..Default::default()
        }, // outside [-0.5, 0.5]
        ProColorGrade {
            power: [f32::INFINITY; 3],
            ..Default::default()
        },
        ProColorGrade {
            split_balance: 1.5,
            ..Default::default()
        }, // outside [-1, 1]
        ProColorGrade {
            color_match_opacity: f32::NAN,
            ..Default::default()
        },
        ProColorGrade {
            crystal_strength: -0.1,
            ..Default::default()
        }, // outside [0, 2]
        ProColorGrade {
            sharpen_micro: 3.5,
            ..Default::default()
        }, // outside [0, 3]
        // Curve contract violations.
        ProColorGrade {
            curve_master: vec![[0.5, 0.5], [0.2, 0.3]],
            ..Default::default()
        },
        ProColorGrade {
            curve_master: vec![[0.0, 0.0], [1.0, 1.2]],
            ..Default::default()
        },
        ProColorGrade {
            curve_master: vec![[0.1, 0.1], [1.0, 1.0]],
            ..Default::default()
        }, // x[0] != 0
        ProColorGrade {
            curve_red: vec![[f32::NAN, 0.5], [1.0, 1.0]],
            ..Default::default()
        },
    ];
    for (i, g) in cases.iter().enumerate() {
        assert!(g.validate().is_err(), "case {i} must fail closed");
    }

    // A valid multi-knot curve passes.
    let ok = ProColorGrade {
        curve_enabled: true,
        curve_master: vec![[0.0, 0.0], [0.25, 0.3], [0.75, 0.7], [1.0, 1.0]],
        curve_red: vec![[0.0, 0.0], [1.0, 0.9]],
        ..Default::default()
    };
    assert!(ok.validate().is_ok());
    assert!(!ok.is_identity());
}

// ---------------------------------------------------------------------------
// 2. RGB histogram accuracy & clipping statistics
// ---------------------------------------------------------------------------

#[test]
fn rgb_histogram_exact_counts_and_clipping_stats() {
    // 4 pixels: black-clip, white-clip, mid gray, pure red.
    let rgb8 = vec![0, 0, 0, 255, 255, 255, 128, 128, 128, 255, 0, 0];
    let h = compute_rgb_histogram(&rgb8);
    assert_eq!(h.r[255], 2);
    assert_eq!(h.g[255], 1);
    assert_eq!(h.b[255], 1);
    assert_eq!(h.r[0], 1);
    assert_eq!(h.g[128], 1);
    assert_eq!(h.b[128], 1);
    let r_total: u32 = h.r.iter().sum();
    let g_total: u32 = h.g.iter().sum();
    let b_total: u32 = h.b.iter().sum();
    let l_total: u32 = h.luma.iter().sum();
    assert_eq!((r_total, g_total, b_total, l_total), (4, 4, 4, 4));
    assert_eq!(h.clipped_black_pct, 25.0);
    assert_eq!(h.clipped_white_pct, 25.0);
    // Mean luma of {~0, ~255, ~128, ~76} is finite and inside [0, 255].
    assert!(h.mean_luma.is_finite());
    assert!((0.0..=255.0).contains(&h.mean_luma));

    // Empty input yields the zero histogram honestly.
    let empty = compute_rgb_histogram(&[]);
    assert_eq!(empty.mean_luma, 0.0);
    assert_eq!(empty.clipped_black_pct, 0.0);
    assert_eq!(empty.clipped_white_pct, 0.0);

    // Histogram round-trips through serde (the [u32; 256] shim).
    let json = serde_json::to_string(&h).expect("histogram serializes");
    let back: RgbHistogram256 = serde_json::from_str(&json).expect("histogram deserializes");
    assert_eq!(back, h);
}

// ---------------------------------------------------------------------------
// 3. sRGB EOTF roundtrip vs shot_store linear helpers (max error <= 1 u8 step)
// ---------------------------------------------------------------------------

#[test]
fn srgb_eotf_roundtrip_max_error_one_u8_step() {
    let mut rgb8 = Vec::with_capacity(256 * 3);
    for v in 0..=255u8 {
        rgb8.extend_from_slice(&[v, v, v]);
    }
    let linear = srgb_u8_to_linear_f32(&rgb8);
    assert_eq!(linear.len(), rgb8.len());
    let back = shot_store::f32_linear_to_srgb_rgb8(&linear, 256, 1).expect("encode back to u8");
    assert_eq!(back.len(), rgb8.len());
    for (i, (&a, &b)) in rgb8.iter().zip(back.iter()).enumerate() {
        let err = i32::from(a).abs_diff(i32::from(b));
        assert!(err <= 1, "channel {i}: {a} -> {b} exceeds one u8 step");
    }
    // Exact anchor values of the IEC 61966-2-1 EOTF.
    assert_eq!(linear[0], 0.0); // black
    assert!((linear[765] - 1.0).abs() < 1e-6); // white (index 255*3)
}

// ---------------------------------------------------------------------------
// 4. RAW extension surface + embedded JPEG extraction + photo import
// ---------------------------------------------------------------------------

#[test]
fn raw_extensions_and_classifier_contract() {
    for ext in [
        "raf", "dng", "arw", "cr2", "cr3", "nef", "rw2", "orf", "pef", "srw", "iiq",
    ] {
        assert!(RAW_EXTENSIONS.contains(&ext), "missing RAW extension {ext}");
        assert!(is_raw_extension(&format!("IMG_0042.{ext}")));
        assert!(is_raw_extension(&format!("/deep/path/shot.{ext}")));
        assert!(is_raw_extension(&format!(r"C:\pics\img.{ext}")));
        let classified = classify_dropped_file(&format!("IMG_0042.{ext}"));
        assert_eq!(classified.kind, DroppedFileKind::ImageReference);
        assert_eq!(classified.detail, "Camera RAW photograph");
    }
    assert!(!is_raw_extension("photo.png"));
    assert!(!is_raw_extension("plainfile"));
    // Backwards compatibility: existing image kinds unchanged.
    let png = classify_dropped_file("ref.png");
    assert_eq!(png.kind, DroppedFileKind::ImageReference);
    assert_eq!(png.detail, "Reference / source image");
}

#[test]
fn extract_largest_embedded_jpeg_picks_largest_decodable() {
    let big = shot_store::encode_jpeg_rgb8(&gradient_image(16, 16), 16, 16, 92).expect("big jpeg");
    let small = shot_store::encode_jpeg_rgb8(&gradient_image(4, 4), 4, 4, 92).expect("small jpeg");
    // Container: noise + small JPEG + big JPEG + trailer garbage containing a false SOI.
    let mut container = b"FUJIFILM RAF HEADER \x00\xFF\xD9".to_vec();
    container.extend_from_slice(&small);
    container.extend_from_slice(&big);
    container.extend_from_slice(b"\xFF\xD8\xFF trailing false start without EOI");
    let found = extract_largest_embedded_jpeg(&container).expect("embedded jpeg");
    assert_eq!(found.len(), big.len());
    assert_eq!(found, &big[..]);

    // No JPEG at all => None (fail-closed).
    assert!(extract_largest_embedded_jpeg(b"pure binary garbage \x00\x01\x02").is_none());
}

#[test]
fn import_photo_bytes_png_jpeg_and_synthetic_raf() {
    let svc = offline_service();

    // Real PNG.
    let img = gradient_image(8, 8);
    let png = shot_store::encode_png_rgb8(&img, 8, 8).expect("png");
    let resp = svc
        .import_photo_bytes(&png, "gradient.png")
        .expect("png import");
    assert_eq!((resp.width, resp.height), (8, 8));
    assert_eq!(resp.import_mode, "standard_decode");
    assert_eq!(resp.sha256.len(), 64);
    assert!(!resp.shot_id.is_empty());
    // Stored shot carries raw linear RGB so live GPU stages work immediately.
    let shot = svc.get_shot(&resp.shot_id).expect("stored shot");
    assert!(shot.raw_linear_rgb_f32.is_some());
    assert_eq!(
        shot.raw_linear_rgb_f32.as_ref().map_or(0, |v| v.len()),
        8 * 8 * 3
    );

    // Real JPEG via path import.
    let dir = temp_dir("import");
    let jpg_path = dir.join("photo.jpg");
    let jpg = shot_store::encode_jpeg_rgb8(&img, 8, 8, 95).expect("jpeg");
    std::fs::write(&jpg_path, &jpg).expect("write jpg");
    let resp2 = svc.import_photo_path(&jpg_path).expect("jpg path import");
    assert_eq!(resp2.filename, "photo.jpg");
    assert_eq!(resp2.import_mode, "standard_decode");

    // Synthetic .RAF wrapper embedding a real JPEG stream.
    let mut raf = b"FUJIFILMCCD-RAW X-T5 BINARY BLOCK".to_vec();
    raf.extend_from_slice(&[0u8; 64]);
    raf.extend_from_slice(&jpg);
    raf.extend_from_slice(b"EXIF IFD TAIL \xDE\xAD\xBE\xEF");
    let resp3 = svc
        .import_photo_bytes(&raf, "X_T5.RAF")
        .expect("raf import");
    assert_eq!((resp3.width, resp3.height), (8, 8));
    assert_eq!(resp3.import_mode, "raw_embedded_preview");

    // Fail-closed: RAW without embedded JPEG, and garbage bytes.
    assert!(
        svc.import_photo_bytes(b"no jpeg inside", "bad.dng")
            .is_err()
    );
    assert!(svc.import_photo_bytes(&[1, 2, 3], "junk.png").is_err());

    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// 5. Maximum-quality HQ JPEG (Q=100 via shot_store::encode_jpeg_rgb8_quality) beats Jpg95
// ---------------------------------------------------------------------------

#[test]
fn jpg100_quality_encode_is_larger_and_valid_vs_jpg95() {
    // FD-S1 defers the `ExportFormat::Jpg100` enum variant to FD-S2 (the ferrite-server exhaustive
    // match arm lands together with it), so the HQ path is exercised directly on the codec entry
    // point that the future export arm will call.
    let img = gradient_image(32, 32);
    let b95 = shot_store::encode_jpeg_rgb8_quality(&img, 32, 32, 95).expect("q95 encode");
    let b100 = shot_store::encode_jpeg_rgb8_quality(&img, 32, 32, 100).expect("q100 encode");
    // Both are valid JPEGs (SOI marker) and Q=100 carries strictly more data than Q=95 here.
    assert_eq!(&b95[..2], &[0xFF, 0xD8]);
    assert_eq!(&b100[..2], &[0xFF, 0xD8]);
    assert!(
        b100.len() > b95.len(),
        "Q100 ({} bytes) must exceed Q95 ({} bytes)",
        b100.len(),
        b95.len()
    );
    // Both decode back to the same dimensions through the pure-Rust codec.
    let (w95, h95, _) = shot_store::decode_image_rgb8(&b95).expect("decode q95");
    let (w100, h100, _) = shot_store::decode_image_rgb8(&b100).expect("decode q100");
    assert_eq!((w95, h95), (32, 32));
    assert_eq!((w100, h100), (32, 32));
}

// ---------------------------------------------------------------------------
// 6. Model directory auto-scan (bounded recursion, classification, registration)
// ---------------------------------------------------------------------------

#[test]
fn scan_models_dir_classifies_and_registers_assets() {
    let svc = offline_service();
    let dir = temp_dir("models");
    std::fs::create_dir_all(dir.join("dit")).expect("dit dir");
    // NOTE: Never name a directory "aux" — `AUX` is a reserved DOS device name on Windows NTFS!
    std::fs::create_dir_all(dir.join("auxiliary").join("vae")).expect("vae dir");
    std::fs::create_dir_all(dir.join("a").join("b").join("c"))
        .expect("depth-4 dir (must be skipped)");

    std::fs::write(dir.join("dit").join("flux2_dit_bf16.safetensors"), b"dit").expect("dit file");
    std::fs::write(
        dir.join("auxiliary")
            .join("vae")
            .join("flux2_vae_fp16.safetensors"),
        b"vae",
    )
    .expect("vae file");
    std::fs::write(
        dir.join("auxiliary").join("qwen3_text_encoder.safetensors"),
        b"te",
    )
    .expect("te file");
    std::fs::write(dir.join("auxiliary").join("tokenizer.json"), b"{}").expect("tokenizer file");
    std::fs::write(dir.join("auxiliary").join("ben3_base.safetensors"), b"ben3")
        .expect("ben3 file");
    std::fs::write(
        dir.join("auxiliary").join("moge2_vits_fp16.safetensors"),
        b"moge",
    )
    .expect("moge file");
    std::fs::write(
        dir.join("auxiliary").join("seedvr2_7b_sharp.safetensors"),
        b"seedvr2",
    )
    .expect("seedvr2 file");
    std::fs::write(
        dir.join("auxiliary").join("qwen_image_2_1_dit.safetensors"),
        b"q21",
    )
    .expect("qwen21 dit");
    std::fs::write(dir.join("auxiliary").join("notes.txt"), b"ignore me").expect("non-model file");
    std::fs::write(dir.join("auxiliary").join("config.json"), b"{}").expect("non-asset json");
    // Depth-3 file IS discovered (recursion bounds directory descent, not file collection).
    std::fs::write(
        dir.join("a")
            .join("b")
            .join("c")
            .join("deep_extra.safetensors"),
        b"deep",
    )
    .expect("depth-3 file");

    let resp = svc.scan_models_dir(&dir).expect("scan");
    assert!(!resp.truncated);
    assert_eq!(resp.scanned_files, 11); // every regular file under depth <= 3

    let kinds: Vec<(&str, &str)> = resp
        .assets
        .iter()
        .map(|a| (a.kind.as_str(), a.path.as_str()))
        .collect();
    assert!(
        kinds
            .iter()
            .any(|(k, p)| *k == "dit" && p.contains("flux2_dit"))
    );
    assert!(
        kinds
            .iter()
            .any(|(k, p)| *k == "vae" && p.contains("flux2_vae"))
    );
    assert!(
        kinds
            .iter()
            .any(|(k, p)| *k == "text_encoder" && p.contains("qwen3"))
    );
    assert!(
        kinds
            .iter()
            .any(|(k, p)| *k == "tokenizer" && p.contains("tokenizer.json"))
    );
    assert!(
        kinds
            .iter()
            .any(|(k, p)| *k == "ben3" && p.contains("ben3_base"))
    );
    assert!(
        kinds
            .iter()
            .any(|(k, p)| *k == "moge2" && p.contains("moge2"))
    );
    assert!(
        kinds
            .iter()
            .any(|(k, p)| *k == "seedvr2" && p.contains("seedvr2_7b"))
    );
    assert!(
        kinds
            .iter()
            .any(|(k, p)| *k == "qwen21_dit" && p.contains("qwen_image_2_1"))
    );
    // notes.txt / config.json are not model assets; the depth-3 file IS collected as a custom DiT.
    assert!(!kinds.iter().any(|(_, p)| p.contains("notes.txt")));
    assert!(!kinds.iter().any(|(_, p)| p.contains("config.json")));
    assert!(
        kinds
            .iter()
            .any(|(k, p)| *k == "dit" && p.contains("deep_extra"))
    );

    // Aux paths were auto-registered on the service.
    let aux = svc.aux_paths();
    assert!(
        aux.vae_path
            .as_deref()
            .is_some_and(|p| p.contains("flux2_vae"))
    );
    assert!(
        aux.te_path
            .as_deref()
            .is_some_and(|p| p.contains("qwen3_text_encoder"))
    );
    assert!(
        aux.ben3_path
            .as_deref()
            .is_some_and(|p| p.contains("ben3_base"))
    );
    assert!(
        aux.moge2_path
            .as_deref()
            .is_some_and(|p| p.contains("moge2"))
    );
    assert!(aux.qwen21_tokenizer_path.is_some());

    // Catalog: seedvr2 + qwen-image-2.1 got registered; qwen-image-2.1 is a built-in preset.
    let models = svc.list_models();
    let seedvr2 = models
        .iter()
        .find(|m| m.id == "seedvr2-7b-sharp")
        .expect("seedvr2 entry");
    assert!(seedvr2.registered);
    let q21 = models
        .iter()
        .find(|m| m.id == "qwen-image-2.1")
        .expect("qwen21 entry");
    assert_eq!(q21.arch, "qwen21");
    assert_eq!(q21.default_steps, 20);
    assert_eq!((q21.default_width, q21.default_height), (1024, 1024));
    assert!(q21.supports_kv_ref);

    // Missing directory fails closed.
    assert!(svc.scan_models_dir(&dir.join("does_not_exist")).is_err());

    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// 7. AuxPaths registration patch + Qwen2.1 fields serde-default cleanly
// ---------------------------------------------------------------------------

#[test]
fn aux_paths_patch_registers_qwen21_fields() {
    let svc = offline_service();
    // Legacy payloads without the new fields still deserialize.
    let legacy: ferrite_studio_core::pipeline::AuxPaths =
        serde_json::from_str(r#"{"vae_path": "/v.safetensors"}"#).expect("legacy aux json");
    assert!(legacy.qwen21_te_path.is_none());

    let merged = svc.register_aux_paths(ferrite_studio_core::pipeline::AuxPathsPatch {
        qwen21_te_path: Some("/models/qwen21_te.safetensors".into()),
        qwen21_vae_path: Some("/models/qwen21_vae.safetensors".into()),
        qwen21_tokenizer_path: Some("/models/tokenizer.json".into()),
        qwen21_fun_ctrl_path: Some("/models/fun_ctrl.safetensors".into()),
        ..Default::default()
    });
    assert_eq!(
        merged.qwen21_te_path.as_deref(),
        Some("/models/qwen21_te.safetensors")
    );
    assert_eq!(
        merged.qwen21_vae_path.as_deref(),
        Some("/models/qwen21_vae.safetensors")
    );
    assert_eq!(
        merged.qwen21_tokenizer_path.as_deref(),
        Some("/models/tokenizer.json")
    );
    assert_eq!(
        merged.qwen21_fun_ctrl_path.as_deref(),
        Some("/models/fun_ctrl.safetensors")
    );

    let snapshot = svc.aux_paths();
    assert_eq!(snapshot.qwen21_te_path, merged.qwen21_te_path);

    // Resolvers honor explicit overrides.
    assert_eq!(
        merged.resolve_qwen21_te().as_deref(),
        Some("/models/qwen21_te.safetensors")
    );
    assert_eq!(
        merged.resolve_qwen21_vae().as_deref(),
        Some("/models/qwen21_vae.safetensors")
    );
}

// ---------------------------------------------------------------------------
// 8. Offline render fallback + honest offline auto-balance error
// ---------------------------------------------------------------------------

#[test]
fn render_pro_grade_offline_fallback_produces_valid_pixels_and_histogram() {
    let svc = offline_service();
    let img = gradient_image(16, 16);
    let png = shot_store::encode_png_rgb8(&img, 16, 16).expect("png");
    let imported = svc.import_photo_bytes(&png, "src.png").expect("import");

    // Identity grade through the offline CPU fallback: valid PNG + honest histogram + Offline mode.
    let resp = svc
        .render_pro_grade_bytes(
            &imported.shot_id,
            &ProColorGrade::default(),
            None,
            PreviewFormat::Png,
        )
        .expect("offline render");
    assert_eq!(resp.engine_mode, EngineMode::Offline);
    assert_eq!(resp.content_type, "image/png");
    assert_eq!((resp.width, resp.height), (16, 16));
    assert_eq!(&resp.bytes[..4], b"\x89PNG");
    assert_eq!(resp.stages_run, vec!["cpu_fallback".to_string()]);
    let hist_total: u32 = resp.histogram.r.iter().sum();
    assert_eq!(hist_total, 16 * 16);

    // WebP output works too.
    let webp = svc
        .render_pro_grade_bytes(
            &imported.shot_id,
            &ProColorGrade {
                exposure_ev: 0.5,
                saturation: 1.2,
                ..Default::default()
            },
            None,
            PreviewFormat::Webp,
        )
        .expect("webp render");
    assert_eq!(webp.content_type, "image/webp");
    assert_eq!(&webp.bytes[..4], b"RIFF");

    // JPEG output works too.
    let jpeg = svc
        .render_pro_grade_bytes(
            &imported.shot_id,
            &ProColorGrade::default(),
            None,
            PreviewFormat::Jpeg,
        )
        .expect("jpeg render");
    assert_eq!(jpeg.content_type, "image/jpeg");
    assert_eq!(&jpeg.bytes[..2], &[0xFF, 0xD8]);

    // Fail-closed: unknown shot id and invalid grade.
    assert!(
        svc.render_pro_grade_bytes(
            "no-such-shot",
            &ProColorGrade::default(),
            None,
            PreviewFormat::Png
        )
        .is_err()
    );
    let bad = ProColorGrade {
        exposure_ev: f32::NAN,
        ..Default::default()
    };
    assert!(
        svc.render_pro_grade_bytes(&imported.shot_id, &bad, None, PreviewFormat::Png)
            .is_err()
    );

    // CPU fallback contract: identity is a no-op; exposure doubles linear light.
    let input = vec![0.25f32; 3 * 4];
    let ident = apply_pro_color_grade_cpu_fallback(&input, 2, 2, &ProColorGrade::default())
        .expect("identity fallback");
    for (a, b) in ident.iter().zip(input.iter()) {
        assert!((a - b).abs() < 1e-6);
    }
    let bright = apply_pro_color_grade_cpu_fallback(
        &input,
        2,
        2,
        &ProColorGrade {
            exposure_ev: 1.0,
            ..Default::default()
        },
    )
    .expect("exposure fallback");
    assert!((bright[0] - 0.5).abs() < 1e-6);

    // Auto balance is honest offline: typed error, never a faked solve.
    let err = svc
        .auto_balance_shot(&imported.shot_id)
        .expect_err("offline auto balance must fail");
    assert!(err.to_string().contains("CUDA"));
}

// ---------------------------------------------------------------------------
// 9. decode_photo_or_raw_bytes direct contract
// ---------------------------------------------------------------------------

#[test]
fn decode_photo_or_raw_bytes_modes() {
    let img = gradient_image(4, 4);
    let png = shot_store::encode_png_rgb8(&img, 4, 4).expect("png");
    let (w, h, rgb8, lin, mode) = decode_photo_or_raw_bytes(&png, "a.png").expect("png decode");
    assert_eq!((w, h), (4, 4));
    assert_eq!(mode, "standard_decode");
    assert_eq!(rgb8.len(), 48);
    assert_eq!(lin.len(), 48);

    let jpeg = shot_store::encode_jpeg_rgb8(&img, 4, 4, 95).expect("jpeg");
    let mut arw = b"SONY DSC-RX10M4 ARW BLOCK".to_vec();
    arw.extend_from_slice(&jpeg);
    let (w2, _, _, _, mode2) = decode_photo_or_raw_bytes(&arw, "DSC0001.ARW").expect("arw decode");
    assert_eq!(w2, 4);
    assert_eq!(mode2, "raw_embedded_preview");

    // Every declared RAW extension is accepted by the decoder path.
    for ext in RAW_EXTENSIONS {
        let mut container = format!("HEADER-{ext}").into_bytes();
        container.extend_from_slice(&jpeg);
        let (_, _, _, _, m) = decode_photo_or_raw_bytes(&container, &format!("f.{ext}"))
            .unwrap_or_else(|e| panic!("{ext} must decode: {e}"));
        assert_eq!(m, "raw_embedded_preview");
    }

    // Fail-closed on undecodable content.
    assert!(decode_photo_or_raw_bytes(b"\x00\x01\x02\x03", "x.png").is_err());
    assert!(decode_photo_or_raw_bytes(b"raw with no jpeg", "y.cr2").is_err());
}
