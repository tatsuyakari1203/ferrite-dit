//! Wave FD-W25i — safe, RAII-guarded, zero-Python Rust wrappers over the two
//! Wave FD-W25g pure-CUDA C ABI exports bound in [`crate::ffi::PhotoColorOpticsSymbols`]:
//!
//! * [`LensMatchPreset`] + [`lens_match_config_for_preset`] — editorial presets layered on top of
//!   `fdit_lens_match_default_config` for the 4-stage physically-grounded optical lens-match engine
//!   (wide-angle 13mm f/1.4 character matched toward a 27mm f/1.2 Pro rendering).
//! * [`apply_lens_match_rgb_f32`] — the device-resident RGB pipeline itself
//!   (`fdit_lens_match_apply_rgb_f32`).
//!
//! Every wrapper reuses the EXACT existing [`crate::ffi::DynamicEngine`] symbol resolution and the
//! [`crate::cuda_rt`] RAII [`DeviceBuf`] allocations: zero host/device leaks on every path (normal,
//! error, and cancel alike), zero Python, zero `unsafe` leakage past this module's private FFI
//! boundary. All public entry points validate arguments UP FRONT (before any engine / CUDA
//! acquisition) and return clean `Result<_, String>` errors — they never panic on bad input.

use crate::cuda_rt::{DeviceBuf, global_cuda_runtime};
use crate::ffi::{DynamicEngine, FditLensMatchConfig};

// ---------------------------------------------------------------------------
// 1. LensMatchPreset & lens_match_config_for_preset (FD-W25g optical lens match)
// ---------------------------------------------------------------------------

/// Editorial lens-match presets layered on top of `fdit_lens_match_default_config`. Every parameter
/// set stays strictly inside `fd_lm_validate_cfg`'s closed ranges (fdit_lens_match.cu).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LensMatchPreset {
    /// Exact 0-ULP passthrough (`opacity = 0.0`): defaults preserved, kernel bit-copies source raw
    /// uint32 patterns (NaN / Inf / subnormals / signed zero survive untouched).
    Off,
    /// Calibrated wide-angle 13mm f/1.4 -> 27mm f/1.2 Pro match: keeps every documented default.
    Wide13To27Pro,
    /// Softer natural take: halves `deveil_strength` (0.64 -> 0.32), `subtractive_chroma`
    /// (0.14 -> 0.07), `subtractive_density` (0.14 -> 0.07), and `mtf_micro_contrast`
    /// (0.22 -> 0.11); every other field keeps its calibrated default.
    SubtleNatural,
}

/// Exact CPU mirror of `fdit_lens_match_default_config` (fdit_lens_match.cu), used when the shared
/// library is absent so preset construction stays deterministic and testable offline. Field order and
/// values match `cuda/include/fdit_lens_match.h` verbatim (sizeof == 96, alignof == 4).
const LENS_MATCH_DEFAULT_MIRROR: FditLensMatchConfig = FditLensMatchConfig {
    // --- Stage 1: De-veiling + Radial Shading + T-stop ---
    deveil_strength: 0.64,
    deveil_max_frac: 0.58,
    veiling_base_r: 0.008,
    veiling_base_g: 0.009,
    veiling_base_b: 0.0115,
    vignette_lift: 0.12,
    vignette_warm: 0.030,
    tstop_ev: 0.12,
    // --- Stage 2: Spectral Coating + C2 Pearl Shoulder + OKLCh Alignment ---
    coating_warmth: 0.050,
    coating_tint: 0.002,
    spectral_sep: 0.022,
    skin_hue_restore_deg: 2.4,
    cobalt_hue_shift_deg: -4.5,
    pearl_knee: 0.84,
    pearl_ceil: 0.985,
    // --- Stage 3: Skin-Protected Subtractive Dye Density ---
    subtractive_chroma: 0.14,
    subtractive_density: 0.14,
    skin_protect: 0.90,
    // --- Stage 4: Edge-Aware Band-Limited Mid-MTF Micro-Contrast ---
    mtf_micro_contrast: 0.22,
    mtf_fine_px: 3.5,
    mtf_coarse_px: 24.0,
    mtf_halo_tau: 0.065,
    // --- Control ---
    opacity: 1.0,
    input_is_linear: 0,
};

/// Rust mirror of `fd_lm_validate_cfg` (fdit_lens_match.cu): every documented closed range plus the
/// finite gates, the `{0,1}` flag gate, and the two cross-field pins (`pearl_ceil > pearl_knee`,
/// `mtf_coarse_px > mtf_fine_px`). NaN / Inf are rejected by the explicit finite gates before any
/// range comparison (NaN comparisons are always false).
fn validate_lens_match_cfg(cfg: &FditLensMatchConfig) -> Result<(), String> {
    let ranges: [(&str, f32, f32, f32); 23] = [
        ("deveil_strength", cfg.deveil_strength, 0.0, 1.5),
        ("deveil_max_frac", cfg.deveil_max_frac, 0.0, 0.95),
        ("veiling_base_r", cfg.veiling_base_r, 0.0, 0.25),
        ("veiling_base_g", cfg.veiling_base_g, 0.0, 0.25),
        ("veiling_base_b", cfg.veiling_base_b, 0.0, 0.25),
        ("vignette_lift", cfg.vignette_lift, -0.5, 1.0),
        ("vignette_warm", cfg.vignette_warm, -0.2, 0.2),
        ("tstop_ev", cfg.tstop_ev, -2.0, 2.0),
        ("coating_warmth", cfg.coating_warmth, -0.3, 0.3),
        ("coating_tint", cfg.coating_tint, -0.3, 0.3),
        ("spectral_sep", cfg.spectral_sep, -0.2, 0.2),
        (
            "skin_hue_restore_deg",
            cfg.skin_hue_restore_deg,
            -20.0,
            20.0,
        ),
        (
            "cobalt_hue_shift_deg",
            cfg.cobalt_hue_shift_deg,
            -30.0,
            30.0,
        ),
        ("pearl_knee", cfg.pearl_knee, 0.5, 0.99),
        ("pearl_ceil", cfg.pearl_ceil, 0.5, 1.0),
        ("subtractive_chroma", cfg.subtractive_chroma, 0.0, 0.8),
        ("subtractive_density", cfg.subtractive_density, 0.0, 0.8),
        ("skin_protect", cfg.skin_protect, 0.0, 1.0),
        ("mtf_micro_contrast", cfg.mtf_micro_contrast, 0.0, 1.5),
        ("mtf_fine_px", cfg.mtf_fine_px, 1.0, 12.0),
        ("mtf_coarse_px", cfg.mtf_coarse_px, 1.0, 96.0),
        ("mtf_halo_tau", cfg.mtf_halo_tau, 0.005, 0.5),
        ("opacity", cfg.opacity, 0.0, 1.0),
    ];
    for (name, value, lo, hi) in ranges {
        if !value.is_finite() || value < lo || value > hi {
            return Err(format!(
                "lens match config: {name}={value} must be finite and within [{lo}, {hi}]"
            ));
        }
    }
    if cfg.input_is_linear != 0 && cfg.input_is_linear != 1 {
        return Err(format!(
            "lens match config: input_is_linear={} must be {{0, 1}}",
            cfg.input_is_linear
        ));
    }
    // Both fields are finite here (range gates above), so <= is the exact negation of the strict pin.
    if cfg.pearl_ceil <= cfg.pearl_knee {
        return Err(format!(
            "lens match config: pearl_ceil={} must be strictly above pearl_knee={}",
            cfg.pearl_ceil, cfg.pearl_knee
        ));
    }
    if cfg.mtf_coarse_px <= cfg.mtf_fine_px {
        return Err(format!(
            "lens match config: mtf_coarse_px={} must be strictly above mtf_fine_px={}",
            cfg.mtf_coarse_px, cfg.mtf_fine_px
        ));
    }
    Ok(())
}

/// Seed defaults from the live `fdit_lens_match_default_config` ABI when the engine exposes it,
/// otherwise fall back to the exact CPU mirror above (same pattern as the other `*_default_config`
/// resolvers in [`crate::ffi`]). NULL is never passed; the out-param is a valid stack struct.
fn seed_lens_match_defaults(engine: &DynamicEngine) -> FditLensMatchConfig {
    let mut cfg = LENS_MATCH_DEFAULT_MIRROR;
    if let Ok(syms) = engine.photo_color_optics() {
        // SAFETY: `default_config` fills every field of a valid out-param; NULL is never passed.
        unsafe { (syms.lens_match_default_config)(&mut cfg) };
    }
    cfg
}

/// Build a calibrated [`FditLensMatchConfig`] for `preset`: defaults seeded from the C ABI (or the
/// exact CPU mirror offline), then preset overrides applied strictly inside `fd_lm_validate_cfg`'s
/// bounds. `Off` forces `opacity = 0.0` (exact passthrough); `Wide13To27Pro` keeps the calibrated
/// defaults; `SubtleNatural` halves `deveil_strength`, `subtractive_chroma`, `subtractive_density`,
/// and `mtf_micro_contrast` (bit-exact halving of the documented defaults yields exactly 0.32 /
/// 0.07 / 0.07 / 0.11). `opacity` must be finite and within `[0.0, 1.0]`; `input_is_linear` maps to
/// the C flag. The full config is validated upfront before returning.
pub fn lens_match_config_for_preset(
    engine: &DynamicEngine,
    preset: LensMatchPreset,
    opacity: f32,
    input_is_linear: bool,
) -> Result<FditLensMatchConfig, String> {
    if !opacity.is_finite() || !(0.0..=1.0).contains(&opacity) {
        return Err(format!(
            "lens match opacity {opacity} must be finite and within [0.0, 1.0]"
        ));
    }

    let mut cfg = seed_lens_match_defaults(engine);
    match preset {
        LensMatchPreset::Off => {
            // Exact passthrough: keep documented defaults but force zero opacity so the kernel's
            // raw uint32 bit-copy fast path engages (never touches the pipeline).
            cfg.opacity = 0.0;
        }
        LensMatchPreset::Wide13To27Pro => {
            // Calibrated wide-angle match: every documented default stands as seeded.
        }
        LensMatchPreset::SubtleNatural => {
            // Bit-exact halving (power-of-two scale): 0.64 -> 0.32, 0.14 -> 0.07, 0.22 -> 0.11.
            cfg.deveil_strength *= 0.5;
            cfg.subtractive_chroma *= 0.5;
            cfg.subtractive_density *= 0.5;
            cfg.mtf_micro_contrast *= 0.5;
        }
    }
    // Off is an exact passthrough regardless of the requested opacity; other presets honor it.
    cfg.opacity = if preset == LensMatchPreset::Off {
        0.0
    } else {
        opacity
    };
    cfg.input_is_linear = i32::from(input_is_linear);

    validate_lens_match_cfg(&cfg)?;
    Ok(cfg)
}

// ---------------------------------------------------------------------------
// 2. apply_lens_match_rgb_f32 (FD-W25g device-resident RGB pipeline)
// ---------------------------------------------------------------------------

/// Run the 4-stage optical lens match over a host `[H, W, 3]` f32 HWC-interleaved RGB image and
/// download the result back to host. Validates dims / slice length / `cfg` upfront, stages HtoD
/// through RAII [`DeviceBuf`] allocations (zero VRAM leak on error!), invokes
/// `fdit_lens_match_apply_rgb_f32`, synchronizes BEFORE any device free, and returns `[H, W, 3]` f32.
/// `opacity <= 0` performs an exact 0-ULP raw uint32 bit passthrough (NaN / Inf patterns survive
/// untouched). Requires a live CUDA runtime.
pub fn apply_lens_match_rgb_f32(
    engine: &DynamicEngine,
    rgb: &[f32],
    width: usize,
    height: usize,
    cfg: &FditLensMatchConfig,
) -> Result<Vec<f32>, String> {
    // ---- Upfront validation (before ANY engine / CUDA acquisition) ----
    let (px, w, h) = validate_dims("lens match", width, height)?;
    let rgb_elems = px
        .checked_mul(3)
        .ok_or_else(|| "lens match: pixel count overflows the element budget".to_string())?;
    let rgb_bytes = plane_bytes(rgb_elems)?;
    if rgb.len() != rgb_elems {
        return Err(format!(
            "lens match: rgb.len()={} but width*height*3={rgb_elems}",
            rgb.len()
        ));
    }

    validate_lens_match_cfg(cfg)?;

    let syms = engine
        .photo_color_optics()
        .map_err(|e| format!("lens match symbols unavailable: {e}"))?;
    let rt = global_cuda_runtime().ok_or("no CUDA runtime available for lens match")?;

    // ---- HtoD staging via RAII device buffers (dropped exactly once on every path) ----
    let mut d_src = DeviceBuf::alloc(rt.clone(), rgb_bytes)
        .map_err(|e| format!("lens match: src allocation failed: {e}"))?;
    d_src
        .copy_from_host(f32_slice_as_u8(rgb))
        .map_err(|e| format!("lens match: src HtoD copy failed: {e}"))?;

    let mut d_dst = DeviceBuf::alloc(rt.clone(), rgb_bytes)
        .map_err(|e| format!("lens match: dst allocation failed: {e}"))?;

    // SAFETY: both pointers are live device allocations of the validated size; cfg is a live
    // validated stack struct; NULL stream == default stream (documented as permitted). The kernel is
    // launched asynchronously, so we synchronize BELOW before inspecting rc or letting any buffer drop.
    let rc = unsafe {
        (syms.lens_match_apply_rgb_f32)(
            d_src.as_ptr() as *const f32,
            d_dst.as_mut_ptr() as *mut f32,
            w,
            h,
            cfg,
            std::ptr::null_mut(),
        )
    };
    // Synchronize BEFORE any error branch / buffer drop so the free can never race in-flight work.
    rt.device_synchronize()
        .map_err(|e| format!("lens match: device synchronize failed: {e}"))?;
    if rc != 0 {
        return Err(map_rc("fdit_lens_match_apply_rgb_f32", rc));
    }

    // ---- D2H download straight into the returned Vec<f32> ----
    let mut out = vec![0.0f32; rgb_elems];
    d_dst
        .copy_to_host(f32_slice_as_u8_mut(&mut out))
        .map_err(|e| format!("lens match: dst D2H copy failed: {e}"))?;
    Ok(out)
}

// ---------------------------------------------------------------------------
// Private helpers (dims / byte budgets / rc mapping / f32<->u8 reinterpretation)
// ---------------------------------------------------------------------------

/// Validate `width`/`height` (> 0, fits i32) and return `(pixel_count, width_i32, height_i32)`.
fn validate_dims(tag: &str, width: usize, height: usize) -> Result<(usize, i32, i32), String> {
    if width == 0 || height == 0 {
        return Err(format!("{tag}: dims {width}x{height} must both be > 0"));
    }
    if width > i32::MAX as usize || height > i32::MAX as usize {
        return Err(format!("{tag}: dims exceed the i32 C ABI limit"));
    }
    let px = width
        .checked_mul(height)
        .ok_or_else(|| format!("{tag}: width * height overflows"))?;
    Ok((px, width as i32, height as i32))
}

/// Byte budget for `elems` f32 elements (4 bytes each), rejected when it exceeds this address space.
fn plane_bytes(elems: usize) -> Result<usize, String> {
    elems
        .checked_mul(4)
        .ok_or_else(|| "buffer too large for this address space".to_string())
}

/// Map a C ABI return code to a descriptive error string.
fn map_rc(name: &str, rc: i32) -> String {
    format!(
        "{name} failed (rc={rc}): {}",
        match rc {
            -1 => "NULL required argument",
            -2 => "invalid dims / config / buffer overlap / alignment",
            -3 => "CUDA runtime failure",
            _ => "unknown error",
        }
    )
}

/// Reinterpret an f32 slice as bytes for [`DeviceBuf`] transfers. f32 and u8 have identical layout,
/// size, and alignment requirements here — the same pattern used across `pipeline.rs`.
fn f32_slice_as_u8(elems: &[f32]) -> &[u8] {
    // SAFETY: byte length is exactly `elems.len() * 4`; f32/u8 share layout, size, and alignment.
    unsafe { std::slice::from_raw_parts(elems.as_ptr() as *const u8, elems.len() * 4) }
}

/// Mutable counterpart of [`f32_slice_as_u8`]. Same safety contract.
fn f32_slice_as_u8_mut(elems: &mut [f32]) -> &mut [u8] {
    // SAFETY: byte length is exactly `elems.len() * 4`; f32/u8 share layout, size, and alignment.
    unsafe { std::slice::from_raw_parts_mut(elems.as_mut_ptr() as *mut u8, elems.len() * 4) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offline_mirror_matches_header_defaults() {
        let eng = DynamicEngine::offline("unit test");
        let wide = lens_match_config_for_preset(&eng, LensMatchPreset::Wide13To27Pro, 1.0, false)
            .expect("wide preset builds offline");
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

        let off = lens_match_config_for_preset(&eng, LensMatchPreset::Off, 0.8, true)
            .expect("off preset builds offline");
        assert_eq!(off.opacity, 0.0);
        let subtle = lens_match_config_for_preset(&eng, LensMatchPreset::SubtleNatural, 0.5, true)
            .expect("subtle preset builds offline");
        assert_eq!(subtle.deveil_strength, 0.32);
        assert_eq!(subtle.subtractive_chroma, 0.07);
        assert_eq!(subtle.subtractive_density, 0.07);
        assert_eq!(subtle.mtf_micro_contrast, 0.11);
        assert_eq!(subtle.opacity, 0.5);
        assert_eq!(subtle.input_is_linear, 1);
    }

    #[test]
    fn validate_rejects_cross_field_pins_and_flags() {
        let eng = DynamicEngine::offline("unit test");
        let mut cfg =
            lens_match_config_for_preset(&eng, LensMatchPreset::Wide13To27Pro, 1.0, false)
                .expect("wide preset builds offline");

        // pearl_ceil == pearl_knee violates the strict ordering pin.
        cfg.pearl_ceil = cfg.pearl_knee;
        assert!(validate_lens_match_cfg(&cfg).is_err());

        // mtf_coarse_px == mtf_fine_px violates the non-empty mid-band pin.
        let mut cfg2 =
            lens_match_config_for_preset(&eng, LensMatchPreset::Wide13To27Pro, 1.0, false)
                .expect("wide preset builds offline");
        cfg2.mtf_coarse_px = cfg2.mtf_fine_px;
        assert!(validate_lens_match_cfg(&cfg2).is_err());

        // input_is_linear outside {0, 1}.
        let mut cfg3 =
            lens_match_config_for_preset(&eng, LensMatchPreset::Wide13To27Pro, 1.0, false)
                .expect("wide preset builds offline");
        cfg3.input_is_linear = 2;
        assert!(validate_lens_match_cfg(&cfg3).is_err());

        // NaN on any float field is rejected by the finite gate.
        let mut cfg4 =
            lens_match_config_for_preset(&eng, LensMatchPreset::Wide13To27Pro, 1.0, false)
                .expect("wide preset builds offline");
        cfg4.deveil_strength = f32::NAN;
        assert!(validate_lens_match_cfg(&cfg4).is_err());
    }

    #[test]
    fn apply_with_valid_args_offline_engine_is_clean_err() {
        let eng = DynamicEngine::offline("unit test");
        let cfg = lens_match_config_for_preset(&eng, LensMatchPreset::Wide13To27Pro, 1.0, false)
            .expect("wide preset builds offline");
        let rgb = vec![0.5f32; 2 * 2 * 3];
        // Offline engine: symbols unavailable -> clean Err, never a panic.
        let err = apply_lens_match_rgb_f32(&eng, &rgb, 2, 2, &cfg).expect_err("offline must Err");
        assert!(!err.is_empty());
    }

    #[test]
    fn map_rc_covers_documented_codes() {
        assert!(map_rc("fdit_lens_match_apply_rgb_f32", -1).contains("NULL"));
        assert!(map_rc("fdit_lens_match_apply_rgb_f32", -2).contains("invalid"));
        assert!(map_rc("fdit_lens_match_apply_rgb_f32", -3).contains("CUDA"));
        assert!(map_rc("fdit_lens_match_apply_rgb_f32", 42).contains("unknown"));
    }
}
