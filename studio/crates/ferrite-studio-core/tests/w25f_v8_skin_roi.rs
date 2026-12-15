//! Wave FD-W25f — comprehensive validation + live GPU parity tests for the V8 skin-blotch &
//! ROI chain-lock Rust wrappers (`ferrite_studio_core::v8_skin_roi`).
//!
//! Part 1 is pure-offline argument validation (no GPU, no `libferrite_dit.so`). Part 2 runs live GPU
//! parity checks against the built shared library, discovered portably via `FERRITE_DIT_LIB`,
//! `FDIT_DIT_SO`, or `CARGO_MANIFEST_DIR/../../../build/libferrite_dit.so` — and skips cleanly when
//! none of those candidates resolves or no CUDA runtime is reachable. Zero hardcoded absolute paths.

use std::path::PathBuf;

use ferrite_studio_core::cuda_rt::global_cuda_runtime;
use ferrite_studio_core::ffi::{DynamicEngine, FditSkinBlotchV8Config};
use ferrite_studio_core::v8_skin_roi::{
    FDIT_ROI_MAX_SHAPES, ProtectedShape, SkinBlotchV8Preset, apply_skin_blotch_v8_rgb_f32,
    generate_roi_protect_mask_f32, restore_roi_chain_lock_f32, restore_roi_chain_lock_u8,
    skin_blotch_v8_config_for_preset,
};

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

fn offline_engine() -> DynamicEngine {
    DynamicEngine::offline("w25f offline validation tests")
}

/// Portable discovery of the built `libferrite_dit.so`: `FERRITE_DIT_LIB` -> `FDIT_DIT_SO` ->
/// `<crate>/../../../build/libferrite_dit.so`. Never hardcodes an absolute path.
fn discover_dit_so() -> Option<PathBuf> {
    [
        std::env::var_os("FERRITE_DIT_LIB").map(PathBuf::from),
        std::env::var_os("FDIT_DIT_SO").map(PathBuf::from),
        Some(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../build/libferrite_dit.so")),
    ]
    .into_iter()
    .flatten()
    .find(|p| p.exists())
}

/// Live engine when the shared library AND the photo_color_optics group AND a CUDA runtime are all
/// reachable; `None` otherwise (callers skip cleanly).
fn live_engine() -> Option<DynamicEngine> {
    let so = discover_dit_so()?;
    let eng = DynamicEngine::probe_explicit(&so);
    eng.photo_color_optics().ok()?;
    global_cuda_runtime()?;
    Some(eng)
}

fn skip(msg: &str) {
    eprintln!("skip: {msg}");
}

/// Base cfg for offline apply tests (valid dims/slices so ONLY the mutated cfg field can fail).
fn base_cfg() -> FditSkinBlotchV8Config {
    skin_blotch_v8_config_for_preset(&offline_engine(), SkinBlotchV8Preset::Standard, 1.0, false)
        .expect("standard preset builds offline")
}

/// Raw-bit f32 pattern exercising NaN payloads / Inf / subnormal / signed zero.
fn raw_f32_pattern(i: usize) -> f32 {
    match i % 8 {
        0 => f32::from_bits(0x7fc0_1234), // quiet NaN with payload bits
        1 => f32::INFINITY,
        2 => f32::NEG_INFINITY,
        3 => f32::from_bits(0x0000_0001), // positive subnormal
        4 => f32::from_bits(0x8000_0000), // negative zero
        5 => f32::from_bits(0xff80_0001), // -Inf payload variant
        6 => 0.25 + (i as f32) * 1e-4,
        _ => f32::from_bits(0x7f80_0002), // second NaN payload variant
    }
}

// ---------------------------------------------------------------------------
// Part 1 — offline argument validation (no GPU, no shared library)
// ---------------------------------------------------------------------------

#[test]
fn preset_defaults_match_header_mirror_offline() {
    let eng = offline_engine();
    let std_cfg = skin_blotch_v8_config_for_preset(&eng, SkinBlotchV8Preset::Standard, 1.0, false)
        .expect("standard preset builds offline");
    assert_eq!(std_cfg.luma_lift_strength, 0.50);
    assert_eq!(std_cfg.chroma_even_strength, 0.34);
    assert_eq!(std_cfg.max_dl_lift, 0.055);
    assert_eq!(std_cfg.sigma_uhf_4k, 1.6);
    assert_eq!(std_cfg.r_mid_4k, 52.0);
    assert_eq!(std_cfg.r_broad_4k, 136.0);
    assert_eq!(std_cfg.eps_mid, 0.0075);
    assert_eq!(std_cfg.eps_broad, 0.0120);
    assert_eq!(std_cfg.eps_chroma, 0.0060);
    assert_eq!(std_cfg.edge_var_lo, 0.0035);
    assert_eq!(std_cfg.edge_var_hi, 0.0140);
    assert_eq!(std_cfg.max_lin, 0.985);
    assert_eq!(std_cfg.opacity, 1.0);
    assert_eq!(std_cfg.is_angel_tan, 0);
    assert_eq!(std_cfg.input_is_linear, 0);
    assert_eq!(std_cfg.reserved, 0);

    let off = skin_blotch_v8_config_for_preset(&eng, SkinBlotchV8Preset::Off, 0.8, true)
        .expect("off preset builds offline");
    assert_eq!(off.opacity, 0.0, "Off must force opacity = 0.0");
    let tan = skin_blotch_v8_config_for_preset(&eng, SkinBlotchV8Preset::AngelTan, 0.5, true)
        .expect("angel tan preset builds offline");
    assert_eq!(tan.is_angel_tan, 1);
    assert_eq!(tan.input_is_linear, 1);
    assert_eq!(tan.opacity, 0.5);
}

#[test]
fn preset_rejects_bad_opacity_offline() {
    let eng = offline_engine();
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.1, 1.5] {
        assert!(
            skin_blotch_v8_config_for_preset(&eng, SkinBlotchV8Preset::Standard, bad, false)
                .is_err(),
            "opacity {bad} must be rejected"
        );
    }
}

#[test]
fn apply_rejects_every_bad_cfg_field_before_touching_cuda() {
    let eng = offline_engine();
    let rgb = vec![0.5f32; 2 * 2 * 3];
    type CfgMutator = fn(&mut FditSkinBlotchV8Config);
    let mut cases: Vec<(&str, CfgMutator)> = Vec::new();
    cases.push(("luma_lift_strength low", |c| c.luma_lift_strength = -0.1));
    cases.push(("luma_lift_strength high", |c| c.luma_lift_strength = 1.6));
    cases.push(("chroma_even_strength high", |c| {
        c.chroma_even_strength = 2.0
    }));
    cases.push(("max_dl_lift high", |c| c.max_dl_lift = 0.3));
    cases.push(("sigma_uhf_4k low", |c| c.sigma_uhf_4k = 0.4));
    cases.push(("r_mid_4k low", |c| c.r_mid_4k = 3.0));
    cases.push(("r_broad_4k low", |c| c.r_broad_4k = 7.0));
    cases.push(("eps_mid zero", |c| c.eps_mid = 0.0));
    cases.push(("eps_broad high", |c| c.eps_broad = 0.6));
    cases.push(("eps_chroma NaN", |c| c.eps_chroma = f32::NAN));
    cases.push(("edge_var_lo Inf", |c| c.edge_var_lo = f32::INFINITY));
    cases.push(("edge_var_hi high", |c| c.edge_var_hi = 0.6));
    cases.push(("max_lin low", |c| c.max_lin = 0.4));
    cases.push(("opacity high", |c| c.opacity = 1.5));
    cases.push(("is_angel_tan two", |c| c.is_angel_tan = 2));
    cases.push(("input_is_linear neg", |c| c.input_is_linear = -1));
    cases.push(("reserved nonzero", |c| c.reserved = 7));
    cases.push(("edge_var_lo >= hi", |c| c.edge_var_lo = 0.02)); // default hi is 0.014

    for (name, mutate) in cases {
        let mut cfg = base_cfg();
        mutate(&mut cfg);
        let err = apply_skin_blotch_v8_rgb_f32(&eng, &rgb, 2, 2, None, None, &cfg)
            .expect_err("bad cfg must be rejected upfront");
        assert!(
            !err.is_empty(),
            "case '{name}' must produce a descriptive error"
        );
    }
}

#[test]
fn apply_rejects_bad_dims_and_slice_lengths_offline() {
    let eng = offline_engine();
    let cfg = base_cfg();
    let rgb = vec![0.5f32; 2 * 2 * 3];
    // Zero dims.
    assert!(apply_skin_blotch_v8_rgb_f32(&eng, &[], 0, 2, None, None, &cfg).is_err());
    assert!(apply_skin_blotch_v8_rgb_f32(&eng, &[], 2, 0, None, None, &cfg).is_err());
    // RGB length mismatch.
    assert!(apply_skin_blotch_v8_rgb_f32(&eng, &rgb[..11], 2, 2, None, None, &cfg).is_err());
    // Protect / chain plane length mismatches.
    assert!(apply_skin_blotch_v8_rgb_f32(&eng, &rgb, 2, 2, Some(&[0.5; 3]), None, &cfg).is_err());
    assert!(apply_skin_blotch_v8_rgb_f32(&eng, &rgb, 2, 2, None, Some(&[0.5; 5]), &cfg).is_err());
}

#[test]
fn shape_to_ffi_validation_offline() {
    // Valid rect layout: kind 0, p0..p4 mapped, p5 == 0, flags from normalized.
    let ffi = ProtectedShape::Rect {
        x0: 1.0,
        y0: 2.0,
        x1: 4.0,
        y1: 6.0,
        feather_px: 3.0,
        normalized: true,
    }
    .to_ffi()
    .expect("valid rect");
    assert_eq!(ffi.kind, 0);
    assert_eq!(ffi.p5, 0.0);
    assert_eq!(ffi.flags, 1);

    // Valid ellipse layout: kind 1, all six params carried, flags from normalized.
    let ffi = ProtectedShape::RotatedEllipse {
        cx: 8.0,
        cy: 9.0,
        rx: 2.5,
        ry: 1.5,
        angle_rad: 0.7,
        feather_px: 1.5,
        normalized: false,
    }
    .to_ffi()
    .expect("valid ellipse");
    assert_eq!(ffi.kind, 1);
    assert_eq!(ffi.flags, 0);

    // Inverted / degenerate rects.
    for rect in [
        ProtectedShape::Rect {
            x0: 4.0,
            y0: 0.0,
            x1: 4.0,
            y1: 2.0,
            feather_px: 0.0,
            normalized: false,
        },
        ProtectedShape::Rect {
            x0: 5.0,
            y0: 0.0,
            x1: 4.0,
            y1: 2.0,
            feather_px: 0.0,
            normalized: false,
        },
        ProtectedShape::Rect {
            x0: 0.0,
            y0: 5.0,
            x1: 4.0,
            y1: 4.0,
            feather_px: 0.0,
            normalized: false,
        },
    ] {
        assert!(rect.to_ffi().is_err(), "inverted rect must be rejected");
    }
    // Non-positive radii.
    for ell in [
        ProtectedShape::RotatedEllipse {
            cx: 0.0,
            cy: 0.0,
            rx: 0.0,
            ry: 1.0,
            angle_rad: 0.0,
            feather_px: 0.0,
            normalized: false,
        },
        ProtectedShape::RotatedEllipse {
            cx: 0.0,
            cy: 0.0,
            rx: 1.0,
            ry: -1.0,
            angle_rad: 0.0,
            feather_px: 0.0,
            normalized: false,
        },
    ] {
        assert!(ell.to_ffi().is_err(), "non-positive radii must be rejected");
    }
    // Negative feather.
    assert!(
        ProtectedShape::Rect {
            x0: 0.0,
            y0: 0.0,
            x1: 1.0,
            y1: 1.0,
            feather_px: -1.0,
            normalized: false
        }
        .to_ffi()
        .is_err()
    );
    assert!(
        ProtectedShape::RotatedEllipse {
            cx: 0.0,
            cy: 0.0,
            rx: 1.0,
            ry: 1.0,
            angle_rad: 0.0,
            feather_px: -0.5,
            normalized: false
        }
        .to_ffi()
        .is_err()
    );
    // NaN / Inf fields on both kinds.
    assert!(
        ProtectedShape::Rect {
            x0: f32::NAN,
            y0: 0.0,
            x1: 1.0,
            y1: 1.0,
            feather_px: 0.0,
            normalized: false
        }
        .to_ffi()
        .is_err()
    );
    assert!(
        ProtectedShape::RotatedEllipse {
            cx: 0.0,
            cy: f32::INFINITY,
            rx: 1.0,
            ry: 1.0,
            angle_rad: 0.0,
            feather_px: 0.0,
            normalized: false
        }
        .to_ffi()
        .is_err()
    );
}

#[test]
fn roi_wrappers_reject_bad_args_offline() {
    let eng = offline_engine();
    let good_rect = ProtectedShape::Rect {
        x0: 1.0,
        y0: 1.0,
        x1: 4.0,
        y1: 4.0,
        feather_px: 0.5,
        normalized: false,
    };

    // > FDIT_ROI_MAX_SHAPES shapes rejected on every ROI entry point.
    let many: Vec<ProtectedShape> = (0..=FDIT_ROI_MAX_SHAPES)
        .map(|i| ProtectedShape::Rect {
            x0: i as f32,
            y0: 0.0,
            x1: i as f32 + 1.0,
            y1: 1.0,
            feather_px: 0.0,
            normalized: false,
        })
        .collect();
    assert_eq!(many.len(), FDIT_ROI_MAX_SHAPES + 1);
    assert!(restore_roi_chain_lock_u8(&eng, &[0u8; 3], &[1u8; 3], 1, 1, None, 0.5, &many).is_err());
    assert!(
        restore_roi_chain_lock_f32(&eng, &[0.0; 3], &[1.0; 3], 1, 1, None, 0.5, &many).is_err()
    );
    assert!(generate_roi_protect_mask_f32(&eng, 1, 1, &many).is_err());

    // Non-finite chain threshold rejected on both restores.
    for thr in [f32::NAN, f32::INFINITY] {
        assert!(
            restore_roi_chain_lock_u8(&eng, &[0u8; 3], &[1u8; 3], 1, 1, None, thr, &[good_rect])
                .is_err()
        );
        assert!(
            restore_roi_chain_lock_f32(&eng, &[0.0; 3], &[1.0; 3], 1, 1, None, thr, &[good_rect])
                .is_err()
        );
    }

    // Slice length mismatches rejected upfront (before engine acquisition).
    assert!(restore_roi_chain_lock_u8(&eng, &[0u8; 2], &[1u8; 3], 1, 1, None, 0.5, &[]).is_err());
    assert!(restore_roi_chain_lock_f32(&eng, &[0.0; 2], &[1.0; 3], 1, 1, None, 0.5, &[]).is_err());
    assert!(
        restore_roi_chain_lock_u8(&eng, &[0u8; 3], &[1u8; 3], 1, 1, Some(&[0.5; 2]), 0.5, &[])
            .is_err()
    );

    // Zero dims rejected.
    assert!(restore_roi_chain_lock_u8(&eng, &[], &[], 0, 1, None, 0.5, &[]).is_err());
    assert!(generate_roi_protect_mask_f32(&eng, 2, 0, &[]).is_err());

    // Bad shape inside an otherwise valid call is rejected upfront.
    let bad = ProtectedShape::Rect {
        x0: 4.0,
        y0: 0.0,
        x1: 4.0,
        y1: 1.0,
        feather_px: 0.0,
        normalized: false,
    };
    assert!(
        restore_roi_chain_lock_f32(&eng, &[0.0; 3], &[1.0; 3], 1, 1, None, 0.5, &[bad]).is_err()
    );

    // Valid args but offline engine -> clean Err (symbols unavailable), never a panic.
    assert!(generate_roi_protect_mask_f32(&eng, 4, 4, &[good_rect]).is_err());
}

// ---------------------------------------------------------------------------
// Part 2 — live GPU parity tests (skip cleanly when the library / CUDA runtime is absent)
// ---------------------------------------------------------------------------

#[test]
fn apply_v8_opacity_zero_is_bit_exact_passthrough() {
    let Some(engine) = live_engine() else {
        skip(
            "live library / CUDA runtime absent (checked FERRITE_DIT_LIB, FDIT_DIT_SO, repo build dir)",
        );
        return;
    };
    let (w, h) = (16usize, 8usize);
    let rgb: Vec<f32> = (0..w * h * 3).map(raw_f32_pattern).collect();
    let cfg = skin_blotch_v8_config_for_preset(&engine, SkinBlotchV8Preset::Off, 0.7, false)
        .expect("off preset builds live");
    assert_eq!(cfg.opacity, 0.0);
    let out = apply_skin_blotch_v8_rgb_f32(&engine, &rgb, w, h, None, None, &cfg)
        .expect("opacity-0 apply succeeds");
    assert_eq!(out.len(), rgb.len());
    for (o, s) in out.iter().zip(rgb.iter()) {
        // Exact raw uint32 bit copy: NaN payloads / Inf / subnormals / signed zero survive untouched.
        assert_eq!(
            o.to_bits(),
            s.to_bits(),
            "opacity=0 must be a 0-ULP bit copy"
        );
    }
}

/// Skin-tone image with a dark sunken elliptical blotch at the center.
fn blotch_image(w: usize, h: usize) -> Vec<f32> {
    let mut img = vec![0.0f32; w * h * 3];
    let cx = w as f32 * 0.5;
    let cy = h as f32 * 0.5;
    let blotch_r = w as f32 * 0.18;
    for (i, px) in img.chunks_mut(3).enumerate() {
        let x = (i % w) as f32;
        let y = (i / w) as f32;
        let dx = x - cx;
        let dy = y - cy;
        let factor = if (dx * dx + dy * dy).sqrt() < blotch_r {
            0.55
        } else {
            1.0
        };
        px[0] = 0.82 * factor;
        px[1] = 0.62 * factor;
        px[2] = 0.52 * factor;
    }
    img
}

fn mean_luma_in_box(img: &[f32], w: usize, h: usize, radius: f32) -> f32 {
    let cx = w as f32 * 0.5;
    let cy = h as f32 * 0.5;
    let mut sum = 0.0f64;
    let mut n = 0u64;
    for (i, px) in img.chunks(3).enumerate() {
        let x = (i % w) as f32;
        let y = (i / w) as f32;
        let dx = x - cx;
        let dy = y - cy;
        if (dx * dx + dy * dy).sqrt() < radius {
            sum += 0.2126 * px[0] as f64 + 0.7152 * px[1] as f64 + 0.0722 * px[2] as f64;
            n += 1;
        }
    }
    (sum / n as f64) as f32
}

#[test]
fn apply_v8_standard_and_angel_tan_lift_sunken_blotch() {
    let Some(engine) = live_engine() else {
        skip("live library / CUDA runtime absent");
        return;
    };
    let (w, h) = (64usize, 48usize);
    let img = blotch_image(w, h);
    let core_r = w as f32 * 0.10;
    let luma_in = mean_luma_in_box(&img, w, h, core_r);

    for preset in [SkinBlotchV8Preset::Standard, SkinBlotchV8Preset::AngelTan] {
        let cfg = skin_blotch_v8_config_for_preset(&engine, preset, 1.0, false)
            .expect("preset builds live");
        let out = apply_skin_blotch_v8_rgb_f32(&engine, &img, w, h, None, None, &cfg)
            .expect("blotch apply succeeds");
        assert!(
            out.iter().all(|v| v.is_finite()),
            "{preset:?} output must stay finite"
        );
        let luma_out = mean_luma_in_box(&out, w, h, core_r);
        assert!(
            luma_out > luma_in + 1e-3,
            "{preset:?}: sunken-blotch core luma must lift (in={luma_in}, out={luma_out})"
        );
    }
}

#[test]
fn apply_v8_chain_mask_shield_is_exact_zero_ulp() {
    let Some(engine) = live_engine() else {
        skip("live library / CUDA runtime absent");
        return;
    };
    let (w, h) = (32usize, 24usize);
    // Smooth valid sRGB gradient so the pipeline demonstrably changes unshielded pixels.
    let mut img = vec![0.0f32; w * h * 3];
    for (i, px) in img.chunks_mut(3).enumerate() {
        let base = 0.35 + 0.30 * ((i % w) as f32 / w as f32);
        px[0] = base;
        px[1] = base * 0.9;
        px[2] = base * 0.8;
    }
    // Chain plane: left half shielded (> 0.15), right half unshielded.
    let chain: Vec<f32> = (0..w * h)
        .map(|i| if (i % w) < w / 2 { 1.0 } else { 0.0 })
        .collect();
    let cfg = skin_blotch_v8_config_for_preset(&engine, SkinBlotchV8Preset::Standard, 1.0, false)
        .expect("standard preset builds live");
    let out = apply_skin_blotch_v8_rgb_f32(&engine, &img, w, h, None, Some(&chain), &cfg)
        .expect("chain-shielded apply succeeds");

    let mut shielded_exact = true;
    let mut unshielded_changed = false;
    for y in 0..h {
        for x in 0..w {
            let p = y * w + x;
            for c in 0..3 {
                let i = p * 3 + c;
                if chain[p] > 0.15 {
                    if out[i].to_bits() != img[i].to_bits() {
                        shielded_exact = false;
                    }
                } else if out[i].to_bits() != img[i].to_bits() {
                    unshielded_changed = true;
                }
            }
        }
    }
    assert!(
        shielded_exact,
        "chain > 0.15 pixels must be exact 0-ULP bit copies"
    );
    assert!(
        unshielded_changed,
        "unshielded pixels must actually change (pipeline ran)"
    );
}

#[test]
fn restore_u8_rect_and_chain_are_byte_exact() {
    let Some(engine) = live_engine() else {
        skip("live library / CUDA runtime absent");
        return;
    };
    let (w, h) = (32usize, 24usize);
    let bytes = w * h * 3;
    let composited: Vec<u8> = (0..bytes).map(|i| ((i * 7 + 3) % 251) as u8).collect();
    let orig: Vec<u8> = (0..bytes).map(|i| ((i * 13 + 11) % 253) as u8).collect();
    assert_ne!(composited, orig, "test sources must differ");

    // Chain region: rows 2..6, cols 2..10 above threshold 0.5.
    let mut chain = vec![0.0f32; w * h];
    for y in 2..6 {
        for x in 2..10 {
            chain[y * w + x] = 1.0;
        }
    }
    // Protected rect covering pixel centers x in [12, 20), y in [8, 14).
    let shapes = [ProtectedShape::Rect {
        x0: 12.0,
        y0: 8.0,
        x1: 20.0,
        y1: 14.0,
        feather_px: 0.0,
        normalized: false,
    }];

    let out = restore_roi_chain_lock_u8(
        &engine,
        &composited,
        &orig,
        w,
        h,
        Some(&chain),
        0.5,
        &shapes,
    )
    .expect("u8 restore succeeds");
    assert_eq!(out.len(), bytes);
    for y in 0..h {
        for x in 0..w {
            let p = y * w + x;
            let inside = chain[p] > 0.5 || ((12..20).contains(&x) && (8..14).contains(&y));
            for c in 0..3 {
                let i = p * 3 + c;
                let expected = if inside { orig[i] } else { composited[i] };
                assert_eq!(out[i], expected, "pixel ({x},{y}) ch{c} mismatch");
            }
        }
    }

    // No shapes + no chain mask -> exact composited passthrough everywhere.
    let passthrough = restore_roi_chain_lock_u8(&engine, &composited, &orig, w, h, None, 0.5, &[])
        .expect("empty-shapes u8 restore succeeds");
    assert_eq!(passthrough, composited);
}

#[test]
fn restore_f32_raw_bits_and_rotated_ellipse_are_zero_ulp() {
    let Some(engine) = live_engine() else {
        skip("live library / CUDA runtime absent");
        return;
    };
    let (w, h) = (32usize, 24usize);
    let elems = w * h * 3;
    let orig: Vec<f32> = (0..elems).map(raw_f32_pattern).collect(); // NaN/Inf/subnormal/-0 payloads
    let composited: Vec<f32> = (0..elems).map(|i| 0.1 + (i as f32) * 3e-4).collect();

    // Rotated ellipse protecting the image center; no chain mask.
    let cx = 16.0f32;
    let cy = 12.0f32;
    let rx = 6.0f32;
    let ry = 4.0f32;
    let angle = 0.7f32;
    let shapes = [ProtectedShape::RotatedEllipse {
        cx,
        cy,
        rx,
        ry,
        angle_rad: angle,
        feather_px: 0.0,
        normalized: false,
    }];

    let out = restore_roi_chain_lock_f32(&engine, &composited, &orig, w, h, None, 0.5, &shapes)
        .expect("f32 restore succeeds");
    assert_eq!(out.len(), elems);

    let ca = angle.cos();
    let sa = angle.sin();
    let mut inside_hits = 0u64;
    let mut outside_hits = 0u64;
    for y in 0..h {
        for x in 0..w {
            let dx = x as f32 + 0.5 - cx;
            let dy = y as f32 + 0.5 - cy;
            let u = dx * ca + dy * sa;
            let v = -dx * sa + dy * ca;
            // Conservative membership bands avoid SDF boundary ambiguity at the ellipse edge.
            let rn_inner = (u / (rx * 0.6)).powi(2) + (v / (ry * 0.6)).powi(2);
            let rn_outer = (u / rx).powi(2) + (v / ry).powi(2);
            for c in 0..3 {
                let i = (y * w + x) * 3 + c;
                if rn_inner <= 1.0 {
                    inside_hits += 1;
                    assert_eq!(
                        out[i].to_bits(),
                        orig[i].to_bits(),
                        "ellipse-interior pixel must be exact orig bits"
                    );
                } else if rn_outer >= 4.0 {
                    outside_hits += 1;
                    assert_eq!(
                        out[i].to_bits(),
                        composited[i].to_bits(),
                        "ellipse-exterior pixel must be exact composited bits"
                    );
                }
            }
        }
    }
    assert!(inside_hits > 0, "ellipse must protect interior pixels");
    assert!(
        outside_hits > 0,
        "ellipse must leave exterior pixels composited"
    );

    // Chain-mask-driven restore on the same buffers: threshold region restores orig exactly.
    let mut chain = vec![0.0f32; w * h];
    for y in 4..9 {
        for x in 4..12 {
            chain[y * w + x] = 2.0; // strictly above threshold 0.5
        }
    }
    let out2 =
        restore_roi_chain_lock_f32(&engine, &composited, &orig, w, h, Some(&chain), 0.5, &[])
            .expect("chain-only f32 restore succeeds");
    for y in 0..h {
        for x in 0..w {
            let p = y * w + x;
            let restored = chain[p] > 0.5;
            for c in 0..3 {
                let i = p * 3 + c;
                let expected_bits = if restored {
                    orig[i].to_bits()
                } else {
                    composited[i].to_bits()
                };
                assert_eq!(
                    out2[i].to_bits(),
                    expected_bits,
                    "chain pixel ({x},{y}) ch{c} mismatch"
                );
            }
        }
    }
}

#[test]
fn generate_mask_zero_shapes_is_exact_zeros() {
    let Some(engine) = live_engine() else {
        skip("live library / CUDA runtime absent");
        return;
    };
    let out =
        generate_roi_protect_mask_f32(&engine, 32, 24, &[]).expect("zero-shape mask succeeds");
    assert_eq!(out.len(), 32 * 24);
    assert!(
        out.iter().all(|v| v.to_bits() == 0.0f32.to_bits()),
        "zero shapes must yield exact zeros"
    );
}

#[test]
fn generate_mask_feather_zero_is_binary() {
    let Some(engine) = live_engine() else {
        skip("live library / CUDA runtime absent");
        return;
    };
    let (w, h) = (32usize, 24usize);
    let shapes = [ProtectedShape::Rect {
        x0: 8.0,
        y0: 6.0,
        x1: 24.0,
        y1: 18.0,
        feather_px: 0.0,
        normalized: false,
    }];
    let out = generate_roi_protect_mask_f32(&engine, w, h, &shapes).expect("binary mask succeeds");
    for y in 0..h {
        for x in 0..w {
            let inside = (8..24).contains(&x) && (6..18).contains(&y); // pixel center (x+0.5, y+0.5) test
            let expected = if inside { 1.0f32 } else { 0.0f32 };
            assert_eq!(
                out[y * w + x],
                expected,
                "feather=0 mask must be crisp binary at ({x},{y})"
            );
        }
    }
}

#[test]
fn generate_mask_feathered_is_monotonic_and_union_exact() {
    let Some(engine) = live_engine() else {
        skip("live library / CUDA runtime absent");
        return;
    };
    let (w, h) = (48usize, 32usize);
    let rect_a = ProtectedShape::Rect {
        x0: 8.0,
        y0: 6.0,
        x1: 24.0,
        y1: 18.0,
        feather_px: 4.0,
        normalized: false,
    };
    let rect_b = ProtectedShape::Rect {
        x0: 28.0,
        y0: 2.0,
        x1: 36.0,
        y1: 10.0,
        feather_px: 3.0,
        normalized: false,
    };

    let mask_a = generate_roi_protect_mask_f32(&engine, w, h, &[rect_a]).expect("mask A succeeds");
    let mask_b = generate_roi_protect_mask_f32(&engine, w, h, &[rect_b]).expect("mask B succeeds");
    let mask_ab = generate_roi_protect_mask_f32(&engine, w, h, &[rect_a, rect_b])
        .expect("union mask succeeds");

    // Every value inside [0, 1].
    for v in mask_ab.iter().chain(mask_a.iter()).chain(mask_b.iter()) {
        assert!(
            *v >= 0.0 && *v <= 1.0,
            "feathered mask value {v} must lie in [0, 1]"
        );
    }

    // Monotonic non-increasing along a ray outward from rect A's center row.
    let mut prev = mask_a[12 * w + 16];
    for x in 17..w {
        let cur = mask_a[12 * w + x];
        assert!(
            cur <= prev,
            "mask A must be monotonic along the ray at x={x} ({prev} -> {cur})"
        );
        prev = cur;
    }

    // Center pixel of rect A is fully protected.
    assert_eq!(
        mask_a[12 * w + 16],
        1.0,
        "rect center must be fully protected"
    );

    // Union is the exact fmax of the individual masks (bit-exact).
    for i in 0..w * h {
        let expect = mask_a[i].max(mask_b[i]);
        assert_eq!(
            mask_ab[i].to_bits(),
            expect.to_bits(),
            "union must equal fmax(A, B) at index {i}"
        );
    }
}
