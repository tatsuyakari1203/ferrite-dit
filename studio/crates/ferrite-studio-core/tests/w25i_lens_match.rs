//! Wave FD-W25i — comprehensive validation + live GPU parity tests for the optical lens-match Rust
//! wrappers (`ferrite_studio_core::lens_match`).
//!
//! Part 1 is pure-offline argument validation (no GPU, no `libferrite_dit.so`). Part 2 runs live GPU
//! parity checks against the built shared library, discovered portably via `FERRITE_DIT_LIB`,
//! `FDIT_DIT_SO`, or `CARGO_MANIFEST_DIR/../../../build/libferrite_dit.so` — and skips cleanly when
//! none of those candidates resolves or no CUDA runtime is reachable. Zero hardcoded absolute paths.

use std::path::PathBuf;

use ferrite_studio_core::cuda_rt::global_cuda_runtime;
use ferrite_studio_core::ffi::{DynamicEngine, FditLensMatchConfig};
use ferrite_studio_core::lens_match::{
    LensMatchPreset, apply_lens_match_rgb_f32, lens_match_config_for_preset,
};

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

fn offline_engine() -> DynamicEngine {
    DynamicEngine::offline("w25i offline validation tests")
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
fn base_cfg() -> FditLensMatchConfig {
    lens_match_config_for_preset(
        &offline_engine(),
        LensMatchPreset::Wide13To27Pro,
        1.0,
        false,
    )
    .expect("wide preset builds offline")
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
    let wide = lens_match_config_for_preset(&eng, LensMatchPreset::Wide13To27Pro, 1.0, false)
        .expect("wide preset builds offline");
    // Every documented default from cuda/include/fdit_lens_match.h, verbatim.
    assert_eq!(wide.deveil_strength, 0.64);
    assert_eq!(wide.deveil_max_frac, 0.58);
    assert_eq!(wide.veiling_base_r, 0.008);
    assert_eq!(wide.veiling_base_g, 0.009);
    assert_eq!(wide.veiling_base_b, 0.0115);
    assert_eq!(wide.vignette_lift, 0.12);
    assert_eq!(wide.vignette_warm, 0.030);
    assert_eq!(wide.tstop_ev, 0.12);
    assert_eq!(wide.coating_warmth, 0.050);
    assert_eq!(wide.coating_tint, 0.002);
    assert_eq!(wide.spectral_sep, 0.022);
    assert_eq!(wide.skin_hue_restore_deg, 2.4);
    assert_eq!(wide.cobalt_hue_shift_deg, -4.5);
    assert_eq!(wide.pearl_knee, 0.84);
    assert_eq!(wide.pearl_ceil, 0.985);
    assert_eq!(wide.subtractive_chroma, 0.14);
    assert_eq!(wide.subtractive_density, 0.14);
    assert_eq!(wide.skin_protect, 0.90);
    assert_eq!(wide.mtf_micro_contrast, 0.22);
    assert_eq!(wide.mtf_fine_px, 3.5);
    assert_eq!(wide.mtf_coarse_px, 24.0);
    assert_eq!(wide.mtf_halo_tau, 0.065);
    assert_eq!(wide.opacity, 1.0);
    assert_eq!(wide.input_is_linear, 0);

    // Off forces exact passthrough regardless of the requested opacity.
    let off = lens_match_config_for_preset(&eng, LensMatchPreset::Off, 0.8, true)
        .expect("off preset builds offline");
    assert_eq!(off.opacity, 0.0, "Off must force opacity = 0.0");

    // SubtleNatural halves exactly the four documented fields; everything else keeps defaults.
    let subtle = lens_match_config_for_preset(&eng, LensMatchPreset::SubtleNatural, 0.5, true)
        .expect("subtle preset builds offline");
    assert_eq!(subtle.deveil_strength, 0.32);
    assert_eq!(subtle.subtractive_chroma, 0.07);
    assert_eq!(subtle.subtractive_density, 0.07);
    assert_eq!(subtle.mtf_micro_contrast, 0.11);
    assert_eq!(subtle.deveil_max_frac, wide.deveil_max_frac);
    assert_eq!(subtle.veiling_base_r, wide.veiling_base_r);
    assert_eq!(subtle.veiling_base_g, wide.veiling_base_g);
    assert_eq!(subtle.veiling_base_b, wide.veiling_base_b);
    assert_eq!(subtle.vignette_lift, wide.vignette_lift);
    assert_eq!(subtle.vignette_warm, wide.vignette_warm);
    assert_eq!(subtle.tstop_ev, wide.tstop_ev);
    assert_eq!(subtle.coating_warmth, wide.coating_warmth);
    assert_eq!(subtle.coating_tint, wide.coating_tint);
    assert_eq!(subtle.spectral_sep, wide.spectral_sep);
    assert_eq!(subtle.skin_hue_restore_deg, wide.skin_hue_restore_deg);
    assert_eq!(subtle.cobalt_hue_shift_deg, wide.cobalt_hue_shift_deg);
    assert_eq!(subtle.pearl_knee, wide.pearl_knee);
    assert_eq!(subtle.pearl_ceil, wide.pearl_ceil);
    assert_eq!(subtle.skin_protect, wide.skin_protect);
    assert_eq!(subtle.mtf_fine_px, wide.mtf_fine_px);
    assert_eq!(subtle.mtf_coarse_px, wide.mtf_coarse_px);
    assert_eq!(subtle.mtf_halo_tau, wide.mtf_halo_tau);

    // Control fields honor the call arguments on non-Off presets.
    assert_eq!(subtle.opacity, 0.5);
    assert_eq!(subtle.input_is_linear, 1);
    let lin = lens_match_config_for_preset(&eng, LensMatchPreset::Wide13To27Pro, 0.25, true)
        .expect("linear wide preset builds offline");
    assert_eq!(lin.opacity, 0.25);
    assert_eq!(lin.input_is_linear, 1);
}

#[test]
fn preset_rejects_bad_opacity_offline() {
    let eng = offline_engine();
    for preset in [
        LensMatchPreset::Off,
        LensMatchPreset::Wide13To27Pro,
        LensMatchPreset::SubtleNatural,
    ] {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.1, 1.5] {
            assert!(
                lens_match_config_for_preset(&eng, preset, bad, false).is_err(),
                "preset {preset:?} must reject opacity {bad}"
            );
        }
    }
}

#[test]
fn apply_rejects_every_bad_cfg_field_before_touching_cuda() {
    let eng = offline_engine();
    let rgb = vec![0.5f32; 2 * 2 * 3];
    type CfgMutator = fn(&mut FditLensMatchConfig);
    let mut cases: Vec<(&str, CfgMutator)> = Vec::new();
    cases.push(("deveil_strength low", |c| c.deveil_strength = -0.1));
    cases.push(("deveil_strength high", |c| c.deveil_strength = 1.6));
    cases.push(("deveil_max_frac high", |c| c.deveil_max_frac = 1.0));
    cases.push(("veiling_base_r low", |c| c.veiling_base_r = -0.001));
    cases.push(("veiling_base_g high", |c| c.veiling_base_g = 0.3));
    cases.push(("veiling_base_b NaN", |c| c.veiling_base_b = f32::NAN));
    cases.push(("vignette_lift low", |c| c.vignette_lift = -0.6));
    cases.push(("vignette_lift high", |c| c.vignette_lift = 1.1));
    cases.push(("vignette_warm low", |c| c.vignette_warm = -0.3));
    cases.push(("vignette_warm high", |c| c.vignette_warm = 0.3));
    cases.push(("tstop_ev low", |c| c.tstop_ev = -2.5));
    cases.push(("tstop_ev high", |c| c.tstop_ev = 2.5));
    cases.push(("coating_warmth low", |c| c.coating_warmth = -0.4));
    cases.push(("coating_warmth high", |c| c.coating_warmth = 0.4));
    cases.push(("coating_tint Inf", |c| c.coating_tint = f32::INFINITY));
    cases.push(("spectral_sep low", |c| c.spectral_sep = -0.3));
    cases.push(("spectral_sep high", |c| c.spectral_sep = 0.3));
    cases.push(("skin_hue_restore_deg low", |c| {
        c.skin_hue_restore_deg = -21.0
    }));
    cases.push(("skin_hue_restore_deg high", |c| {
        c.skin_hue_restore_deg = 21.0
    }));
    cases.push(("cobalt_hue_shift_deg low", |c| {
        c.cobalt_hue_shift_deg = -31.0
    }));
    cases.push(("cobalt_hue_shift_deg high", |c| {
        c.cobalt_hue_shift_deg = 31.0
    }));
    cases.push(("pearl_knee low", |c| c.pearl_knee = 0.4));
    cases.push(("pearl_knee high", |c| c.pearl_knee = 1.0));
    cases.push(("pearl_ceil low", |c| c.pearl_ceil = 0.4));
    cases.push(("pearl_ceil high", |c| c.pearl_ceil = 1.2));
    cases.push(("subtractive_chroma low", |c| c.subtractive_chroma = -0.1));
    cases.push(("subtractive_chroma high", |c| c.subtractive_chroma = 0.9));
    cases.push(("subtractive_density low", |c| c.subtractive_density = -0.1));
    cases.push(("subtractive_density high", |c| c.subtractive_density = 0.9));
    cases.push(("skin_protect low", |c| c.skin_protect = -0.1));
    cases.push(("skin_protect high", |c| c.skin_protect = 1.1));
    cases.push(("mtf_micro_contrast low", |c| c.mtf_micro_contrast = -0.1));
    cases.push(("mtf_micro_contrast high", |c| c.mtf_micro_contrast = 1.6));
    cases.push(("mtf_fine_px low", |c| c.mtf_fine_px = 0.5));
    cases.push(("mtf_fine_px high", |c| c.mtf_fine_px = 13.0));
    cases.push(("mtf_coarse_px low", |c| c.mtf_coarse_px = 0.5));
    cases.push(("mtf_coarse_px high", |c| c.mtf_coarse_px = 97.0));
    cases.push(("mtf_halo_tau low", |c| c.mtf_halo_tau = 0.004));
    cases.push(("mtf_halo_tau high", |c| c.mtf_halo_tau = 0.6));
    cases.push(("opacity high", |c| c.opacity = 1.5));
    cases.push(("opacity NaN", |c| c.opacity = f32::NAN));
    cases.push(("input_is_linear two", |c| c.input_is_linear = 2));
    cases.push(("input_is_linear neg", |c| c.input_is_linear = -1));
    // Cross-field pins: pearl_ceil <= pearl_knee and mtf_coarse_px <= mtf_fine_px.
    cases.push(("pearl_ceil <= pearl_knee", |c| c.pearl_ceil = c.pearl_knee));
    cases.push(("mtf_coarse_px <= mtf_fine_px", |c| {
        c.mtf_coarse_px = c.mtf_fine_px
    }));

    for (name, mutate) in cases {
        let mut cfg = base_cfg();
        mutate(&mut cfg);
        let err = apply_lens_match_rgb_f32(&eng, &rgb, 2, 2, &cfg)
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
    // Zero dims on either axis.
    assert!(apply_lens_match_rgb_f32(&eng, &[], 0, 2, &cfg).is_err());
    assert!(apply_lens_match_rgb_f32(&eng, &[], 2, 0, &cfg).is_err());
    // Dims beyond the i32 C ABI limit.
    assert!(apply_lens_match_rgb_f32(&eng, &rgb, i32::MAX as usize + 1, 1, &cfg).is_err());
    assert!(apply_lens_match_rgb_f32(&eng, &rgb, 1, i32::MAX as usize + 1, &cfg).is_err());
    // RGB length mismatch (short and long).
    assert!(apply_lens_match_rgb_f32(&eng, &rgb[..11], 2, 2, &cfg).is_err());
    assert!(apply_lens_match_rgb_f32(&eng, &[0.5f32; 13], 2, 2, &cfg).is_err());
}

#[test]
fn apply_with_valid_args_offline_engine_is_clean_err() {
    let eng = offline_engine();
    let cfg = base_cfg();
    let rgb = vec![0.5f32; 4 * 4 * 3];
    // Offline engine: symbols unavailable -> clean Err, never a panic.
    let err = apply_lens_match_rgb_f32(&eng, &rgb, 4, 4, &cfg).expect_err("offline must Err");
    assert!(!err.is_empty());
}

// ---------------------------------------------------------------------------
// Part 2 — live GPU parity tests (skip cleanly when the library / CUDA runtime is absent)
// ---------------------------------------------------------------------------

#[test]
fn apply_opacity_zero_is_bit_exact_passthrough() {
    let Some(engine) = live_engine() else {
        skip(
            "live library / CUDA runtime absent (checked FERRITE_DIT_LIB, FDIT_DIT_SO, repo build dir)",
        );
        return;
    };
    let (w, h) = (16usize, 8usize);
    let rgb: Vec<f32> = (0..w * h * 3).map(raw_f32_pattern).collect();
    let cfg = lens_match_config_for_preset(&engine, LensMatchPreset::Off, 0.7, false)
        .expect("off preset builds live");
    assert_eq!(cfg.opacity, 0.0);
    let out =
        apply_lens_match_rgb_f32(&engine, &rgb, w, h, &cfg).expect("opacity-0 apply succeeds");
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

/// Synthetic lens-match test image: dark gray de-veil patch (top-left), saturated non-skin blue/cyan
/// chroma patch (bottom-right), warm skin-tone patch (top-right), flat mid-gray background.
fn lens_match_image(w: usize, h: usize) -> Vec<f32> {
    let mut img = vec![0.35f32; w * h * 3]; // flat mid-gray background (sRGB)
    for (i, px) in img.chunks_mut(3).enumerate() {
        let x = i % w;
        let y = i / w;
        if x < w / 2 && y < h / 2 {
            // Dark gray de-veil patch: sRGB ~0.12 gray.
            px[0] = 0.12;
            px[1] = 0.12;
            px[2] = 0.12;
        } else if x >= w / 2 && y < h / 2 {
            // Warm skin-tone patch (protected region sanity sample).
            px[0] = 0.85;
            px[1] = 0.62;
            px[2] = 0.50;
        } else if x >= w / 2 && y >= h / 2 {
            // Mid-tone saturated non-skin blue/cyan patch (chroma richening target). Mid luminance
            // keeps the linear channels well below pearl_knee so the C2 pearl shoulder never
            // compresses them — stage 3's subtractive chroma richening dominates instead.
            px[0] = 0.22;
            px[1] = 0.42;
            px[2] = 0.72;
        }
    }
    img
}

/// Mean absolute difference between two RGB buffers restricted to a rectangular region
/// `(x0, y0, x1, y1)` (inclusive-exclusive).
fn mean_abs_diff_region(
    a: &[f32],
    b: &[f32],
    w: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
) -> f32 {
    let mut sum = 0.0f32;
    let mut n = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            let i = (y * w + x) * 3;
            sum += (a[i] - b[i]).abs() + (a[i + 1] - b[i + 1]).abs() + (a[i + 2] - b[i + 2]).abs();
            n += 3;
        }
    }
    sum / n as f32
}

/// sRGB transfer decode, mirroring `fd_lm_srgb_to_linear` (fdit_lens_match.cu) exactly.
fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Björn Ottosson OKLab forward transform over linear RGB, mirroring `fd_lm_oklab_fwd`
/// (fdit_lens_match.cu): returns `(L, a, b)` with the same constants as the kernel.
#[allow(clippy::excessive_precision)] // constants mirror fdit_lens_match.cu verbatim (full float precision).
fn oklab_fwd(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b;
    let m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b;
    let s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b;
    let l_ = l.cbrt();
    let m_ = m.cbrt();
    let s_ = s.cbrt();
    (
        0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
        1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
        0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
    )
}

/// Mean OKLab chroma `sqrt(a^2 + b^2)` over a rectangular region `(x0, y0, x1, y1)`
/// (inclusive-exclusive), decoding each display-domain sRGB pixel to linear first — the exact
/// quantity stage 3 enriches via `C * (1 + k * subtractive_chroma)` on non-skin pixels.
fn mean_oklab_chroma(img: &[f32], w: usize, x0: usize, y0: usize, x1: usize, y1: usize) -> f32 {
    let mut sum = 0.0f32;
    let mut n = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            let i = (y * w + x) * 3;
            let lr = srgb_to_linear(img[i]);
            let lg = srgb_to_linear(img[i + 1]);
            let lb = srgb_to_linear(img[i + 2]);
            let (_, a, b) = oklab_fwd(lr, lg, lb);
            sum += (a * a + b * b).sqrt();
            n += 1;
        }
    }
    sum / n as f32
}

/// Mean luminance proxy over a rectangular region.
fn mean_luma(img: &[f32], w: usize, x0: usize, y0: usize, x1: usize, y1: usize) -> f32 {
    let mut sum = 0.0f32;
    let mut n = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            let i = (y * w + x) * 3;
            sum += 0.2126 * img[i] + 0.7152 * img[i + 1] + 0.0722 * img[i + 2];
            n += 1;
        }
    }
    sum / n as f32
}

#[test]
fn presets_produce_finite_bounded_deterministic_output() {
    let Some(engine) = live_engine() else {
        skip("live library / CUDA runtime absent");
        return;
    };
    let (w, h) = (64usize, 48usize);
    let img = lens_match_image(w, h);

    for preset in [
        LensMatchPreset::Wide13To27Pro,
        LensMatchPreset::SubtleNatural,
    ] {
        let cfg =
            lens_match_config_for_preset(&engine, preset, 1.0, false).expect("preset builds live");
        assert!(
            cfg.opacity > 0.0,
            "{preset:?} must run the pipeline at opacity > 0"
        );

        let out_a =
            apply_lens_match_rgb_f32(&engine, &img, w, h, &cfg).expect("live apply succeeds");
        let out_b = apply_lens_match_rgb_f32(&engine, &img, w, h, &cfg)
            .expect("live repeat apply succeeds");

        assert_eq!(out_a.len(), img.len());
        // Deterministic repeat: bit-identical across runs.
        for (i, (a, b)) in out_a.iter().zip(out_b.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "repeat run mismatch at index {i}");
        }
        // Finite and bounded: sRGB-out pipeline clamps into [0, 1].
        for (i, v) in out_a.iter().enumerate() {
            assert!(v.is_finite(), "output[{i}] = {v} must be finite");
            assert!(
                *v >= 0.0 && *v <= 1.0,
                "output[{i}] = {v} must lie in [0, 1]"
            );
        }
        // The pipeline actually ran (output differs from the raw input somewhere).
        assert!(
            out_a
                .iter()
                .zip(img.iter())
                .any(|(o, s)| o.to_bits() != s.to_bits()),
            "{preset:?} must measurably alter the image"
        );
    }
}

#[test]
fn wide_preset_deveils_and_richens_non_skin_chroma_vs_off() {
    let Some(engine) = live_engine() else {
        skip("live library / CUDA runtime absent");
        return;
    };
    let (w, h) = (64usize, 48usize);
    let img = lens_match_image(w, h);

    let off_cfg = lens_match_config_for_preset(&engine, LensMatchPreset::Off, 1.0, false)
        .expect("off preset builds live");
    let wide_cfg =
        lens_match_config_for_preset(&engine, LensMatchPreset::Wide13To27Pro, 1.0, false)
            .expect("wide preset builds live");

    let off_out =
        apply_lens_match_rgb_f32(&engine, &img, w, h, &off_cfg).expect("off apply succeeds");
    let wide_out =
        apply_lens_match_rgb_f32(&engine, &img, w, h, &wide_cfg).expect("wide apply succeeds");

    // Off is an exact passthrough: its output IS the input bits.
    for (o, s) in off_out.iter().zip(img.iter()) {
        assert_eq!(o.to_bits(), s.to_bits(), "Off must be a 0-ULP bit copy");
    }

    // De-veiling is measurable on the dark gray patch: the wide preset shifts its luminance away
    // from the Off (== input) reference by a clearly non-zero amount.
    let dark_diff = mean_abs_diff_region(&wide_out, &off_out, w, 4, 4, 28, 20);
    assert!(
        dark_diff > 1e-3,
        "de-veiling must measurably shift the dark patch (mean abs diff {dark_diff})"
    );

    // Non-skin chroma richening: the mid-tone blue/cyan patch gains true OKLab chroma vs Off
    // (stage 3 scales C by 1 + k*subtractive_chroma on non-skin pixels; Off is the raw input).
    let chroma_off = mean_oklab_chroma(&off_out, w, w / 2 + 4, h / 2 + 4, w - 4, h - 4);
    let chroma_wide = mean_oklab_chroma(&wide_out, w, w / 2 + 4, h / 2 + 4, w - 4, h - 4);
    assert!(
        chroma_wide > chroma_off + 5e-3,
        "non-skin chroma must richen vs Off (off {chroma_off} -> wide {chroma_wide})"
    );

    // SubtleNatural keeps the same qualitative behavior with its halved strengths.
    let subtle_cfg =
        lens_match_config_for_preset(&engine, LensMatchPreset::SubtleNatural, 1.0, false)
            .expect("subtle preset builds live");
    let subtle_out =
        apply_lens_match_rgb_f32(&engine, &img, w, h, &subtle_cfg).expect("subtle apply succeeds");
    let subtle_dark_diff = mean_abs_diff_region(&subtle_out, &off_out, w, 4, 4, 28, 20);
    assert!(
        subtle_dark_diff > 1e-3,
        "SubtleNatural de-veiling must remain measurable (mean abs diff {subtle_dark_diff})"
    );
    let chroma_subtle = mean_oklab_chroma(&subtle_out, w, w / 2 + 4, h / 2 + 4, w - 4, h - 4);
    assert!(
        chroma_subtle > chroma_off + 2e-3,
        "SubtleNatural non-skin chroma must still richen vs Off (off {chroma_off} -> subtle {chroma_subtle})"
    );

    // Sanity: the wide preset's stronger de-veil shifts the dark patch further than SubtleNatural's.
    let luma_off = mean_luma(&off_out, w, 4, 4, 24, 20);
    let luma_wide = mean_luma(&wide_out, w, 4, 4, 24, 20);
    let luma_subtle = mean_luma(&subtle_out, w, 4, 4, 24, 20);
    assert!(
        (luma_wide - luma_off).abs() > (luma_subtle - luma_off).abs(),
        "stronger de-veil must shift the dark patch further than the halved-strength preset"
    );
}

#[test]
fn linear_input_flag_runs_and_stays_bounded() {
    let Some(engine) = live_engine() else {
        skip("live library / CUDA runtime absent");
        return;
    };
    let (w, h) = (32usize, 24usize);
    let img = lens_match_image(w, h);
    let cfg = lens_match_config_for_preset(&engine, LensMatchPreset::Wide13To27Pro, 1.0, true)
        .expect("linear wide preset builds live");
    assert_eq!(cfg.input_is_linear, 1);
    let out = apply_lens_match_rgb_f32(&engine, &img, w, h, &cfg).expect("linear apply succeeds");
    for (i, v) in out.iter().enumerate() {
        assert!(v.is_finite(), "linear output[{i}] = {v} must be finite");
        assert!(
            *v >= 0.0 && *v <= 1.0,
            "linear output[{i}] = {v} must lie in [0, 1]"
        );
    }
}
