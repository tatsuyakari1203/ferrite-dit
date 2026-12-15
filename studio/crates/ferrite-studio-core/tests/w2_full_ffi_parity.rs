//! Stage B Wave 2A full C ABI parity gate for `ferrite-studio-core::ffi`.
//!
//! (a) Scans every `cuda/include/*.h` for `FDIT_API ... (fdit_...)(` declarations and asserts
//!     100% (408/408, 0 missing) appear verbatim in `src/ffi.rs`.
//! (b) Verifies `#[repr(C)]` size/align/offset layout rules for every newly added C ABI struct.
//! (c) Verifies offline default configs, graceful `FfiError` behavior, and `EngineCapabilities`
//!     serialization (including `#[serde(default)]` back-compat for the four new flags).

use std::fs;
use std::mem::{align_of, offset_of, size_of};
use std::path::PathBuf;

use ferrite_studio_core::ffi::*;

/// Resolve the `cuda/include` directory relative to `CARGO_MANIFEST_DIR`
/// (`studio/crates/ferrite-studio-core`), tolerating both `../../cuda/include` and
/// `../../../cuda/include` worktree layouts.
fn include_dir() -> PathBuf {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    for rel in ["../../cuda/include", "../../../cuda/include"] {
        let cand = manifest.join(rel);
        if cand.join("ferrite_dit_api.h").exists() {
            return cand;
        }
    }
    panic!(
        "cuda/include not found relative to CARGO_MANIFEST_DIR ({})",
        manifest.display()
    );
}

/// Extract every `fdit_*` function name declared behind an `FDIT_API` marker in one header.
fn fdit_api_names(header_text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in header_text.lines() {
        if !line.contains("FDIT_API") {
            continue;
        }
        let bytes = line.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if line[i..].starts_with("fdit_") {
                let mut j = i + 5;
                while j < bytes.len() && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_') {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b'(' {
                    out.push(line[i..j].to_string());
                    i = j;
                    continue;
                }
            }
            i += 1;
        }
    }
    out
}

fn ffi_source() -> String {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    fs::read_to_string(manifest.join("src/ffi.rs")).expect("read src/ffi.rs")
}

#[test]
fn all_388_fdit_api_exports_are_bound_in_ffi_rs() {
    // Wave FD-W33c: total rose from 388 to 402 (+1 fdit_qwen3vl_te_encode_multilayer_f32,
    // +12 fdit_ideogram46_*, +1 fdit_flux2_vae_decode_raw32_hann_rgb8).
    let dir = include_dir();
    let src = ffi_source();
    let mut total = 0usize;
    let mut missing: Vec<String> = Vec::new();
    for entry in fs::read_dir(&dir).expect("read cuda/include") {
        let entry = entry.expect("dir entry");
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("h") {
            continue;
        }
        let text = fs::read_to_string(&path).expect("read header");
        for name in fdit_api_names(&text) {
            total += 1;
            let needle = format!("b\"{name}\\0\"");
            if !src.contains(&needle) {
                missing.push(format!(
                    "{}:{}",
                    path.file_name().unwrap().to_string_lossy(),
                    name
                ));
            }
        }
    }
    assert_eq!(
        total, 408,
        "expected exactly 408 FDIT_API fdit_* declarations across headers"
    );
    assert!(missing.is_empty(), "unbound symbols: {missing:?}");
}

/// FD-Q21-W7 / FD-W35: every one of the 408 header-declared `FDIT_API` symbols must ALSO resolve live
/// against the built `libferrite_dit.so` (skips cleanly when the shared library is absent at
/// every candidate path, e.g. on CI without a CUDA build).
#[test]
fn all_388_fdit_api_exports_resolve_live_against_shared_library() {
    let dir = include_dir();
    let mut names: Vec<String> = Vec::new();
    for entry in fs::read_dir(&dir).expect("read cuda/include") {
        let entry = entry.expect("dir entry");
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("h") {
            continue;
        }
        let text = fs::read_to_string(&path).expect("read header");
        names.extend(fdit_api_names(&text));
    }
    assert_eq!(
        names.len(),
        408,
        "header scan must find exactly 408 exports"
    );

    let candidates = [
        std::env::var_os("FERRITE_DIT_LIB").map(PathBuf::from),
        std::env::var_os("FDIT_DIT_SO").map(PathBuf::from),
        Some(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../build/libferrite_dit.so")),
    ];
    let so = candidates.into_iter().flatten().find(|p| p.exists());
    let Some(so) = so else {
        eprintln!(
            "skip: live library absent (checked FERRITE_DIT_LIB, FDIT_DIT_SO, repo build dir)"
        );
        return;
    };
    let so_path = so.as_path();
    let lib = unsafe { libloading::Library::new(so_path) }
        .unwrap_or_else(|e| panic!("failed to open {}: {e}", so_path.display()));
    let mut unresolved: Vec<String> = Vec::new();
    for name in &names {
        // Any function-pointer type resolves identically via dlsym; the type is irrelevant here.
        let resolved = unsafe { lib.get::<unsafe extern "C" fn()>(name.as_bytes()) }.is_ok();
        if !resolved {
            unresolved.push(name.clone());
        }
    }
    assert!(
        unresolved.is_empty(),
        "live symbols not resolvable in {}: {unresolved:?}",
        so.display()
    );
}

#[test]
fn wave_w7_batch_item_symbols_bound_and_layout_exact() {
    // FD-Q21-W7: the zero-reload batch orchestrator export must be bound exactly once.
    let src = ffi_source();
    let expected = ["fdit_qwen21_pipeline_run_batch_f32"];
    for name in expected {
        let needle = format!("b\"{name}\\0\"");
        let hits = src.matches(&needle).count();
        assert_eq!(hits, 1, "'{name}' bound {hits} times (expected exactly 1)");
    }

    // Header-parsed parity checklist: declared in fdit_qwen21_pipeline.h.
    let header = fs::read_to_string(include_dir().join("fdit_qwen21_pipeline.h"))
        .expect("read fdit_qwen21_pipeline.h");
    let declared: Vec<String> = fdit_api_names(&header);
    for name in expected {
        assert!(
            declared.iter().any(|d| d == name),
            "'{name}' missing from fdit_qwen21_pipeline.h FDIT_API checklist"
        );
    }

    // #[repr(C)] layout contract for FditQwen21BatchItem: 8 pointers + 5 int32 scalars folded
    // into pointer alignment padding => 80 B / align 8 (mirrors the header static_asserts).
    assert_eq!(size_of::<FditQwen21BatchItem>(), 80);
    assert_eq!(align_of::<FditQwen21BatchItem>(), 8);
    assert_eq!(offset_of!(FditQwen21BatchItem, cfg), 0);
    assert_eq!(offset_of!(FditQwen21BatchItem, cond_token_ids), 8);
    assert_eq!(offset_of!(FditQwen21BatchItem, cond_len), 16);
    assert_eq!(offset_of!(FditQwen21BatchItem, uncond_token_ids_opt), 24);
    assert_eq!(offset_of!(FditQwen21BatchItem, uncond_len), 32);
    assert_eq!(offset_of!(FditQwen21BatchItem, ref_images_opt), 40);
    assert_eq!(offset_of!(FditQwen21BatchItem, num_refs), 48);
    assert_eq!(offset_of!(FditQwen21BatchItem, ctrl_opt), 56);
    assert_eq!(offset_of!(FditQwen21BatchItem, out_img_hwc_ptr), 64);
    assert_eq!(offset_of!(FditQwen21BatchItem, out_is_device), 72);
    assert_eq!(offset_of!(FditQwen21BatchItem, reserved0), 76);
}

#[test]
fn wave_w13_fcedit_symbols_bound_and_config_layout_exact() {
    // Wave FD-W13: both `fdit_fcedit_*` exports from fdit_samplers.h must be bound.
    let src = ffi_source();
    let expected = ["fdit_fcedit_default_config", "fdit_fcedit_step_f32"];
    let mut missing: Vec<String> = Vec::new();
    for name in expected {
        if !src.contains(&format!("b\"{name}\\0\"")) {
            missing.push(name.to_string());
        }
    }
    assert!(missing.is_empty(), "unbound FCEdit symbols: {missing:?}");

    // Header-parsed parity checklist: both symbols are declared in fdit_samplers.h.
    let header =
        fs::read_to_string(include_dir().join("fdit_samplers.h")).expect("read fdit_samplers.h");
    let declared: Vec<String> = fdit_api_names(&header);
    for name in expected {
        assert!(
            declared.iter().any(|d| d == name),
            "'{}' missing from fdit_samplers.h FDIT_API checklist",
            name
        );
    }

    // #[repr(C)] layout contract for FcitFcEditConfig (pure-C11, pointer-free).
    assert_eq!(size_of::<FditFcEditConfig>(), 32);
    assert_eq!(align_of::<FditFcEditConfig>(), 4);
    assert_eq!(offset_of!(FditFcEditConfig, alpha), 0);
    assert_eq!(offset_of!(FditFcEditConfig, beta), 4);
    assert_eq!(offset_of!(FditFcEditConfig, n0), 8);
    assert_eq!(offset_of!(FditFcEditConfig, tau), 12);
    assert_eq!(offset_of!(FditFcEditConfig, nu), 16);
    assert_eq!(offset_of!(FditFcEditConfig, eps), 20);
    assert_eq!(offset_of!(FditFcEditConfig, enable_sgd), 24);
    assert_eq!(offset_of!(FditFcEditConfig, reserved), 28);
}

#[test]
fn wave_w14a_decflow_symbols_bound_and_config_layout_exact() {
    // Wave FD-W14a: all four `fdit_decflow_*` exports from fdit_samplers.h must be bound.
    let src = ffi_source();
    let expected = [
        "fdit_decflow_default_config",
        "fdit_decflow_accum_prior_f32",
        "fdit_decflow_build_mask_f32",
        "fdit_decflow_apply_update_f32",
    ];
    let mut missing: Vec<String> = Vec::new();
    let mut duplicated: Vec<String> = Vec::new();
    for name in expected {
        let needle = format!("b\"{name}\\0\"");
        let hits = src.matches(&needle).count();
        if hits == 0 {
            missing.push(name.to_string());
        } else if hits > 1 {
            duplicated.push(format!("{name} x{hits}"));
        }
    }
    assert!(missing.is_empty(), "unbound DecFlow symbols: {missing:?}");
    assert!(
        duplicated.is_empty(),
        "duplicate/stale DecFlow bindings: {duplicated:?}"
    );

    // Header-parsed parity checklist: all symbols are declared in fdit_samplers.h.
    let header =
        fs::read_to_string(include_dir().join("fdit_samplers.h")).expect("read fdit_samplers.h");
    let declared: Vec<String> = fdit_api_names(&header);
    for name in expected {
        assert!(
            declared.iter().any(|d| d == name),
            "'{}' missing from fdit_samplers.h FDIT_API checklist",
            name
        );
    }

    // #[repr(C)] layout contract for FditDecFlowConfig (pure-C11, pointer-free).
    assert_eq!(size_of::<FditDecFlowConfig>(), 32);
    assert_eq!(align_of::<FditDecFlowConfig>(), 4);
    assert_eq!(offset_of!(FditDecFlowConfig, q_lo), 0);
    assert_eq!(offset_of!(FditDecFlowConfig, q_hi), 4);
    assert_eq!(offset_of!(FditDecFlowConfig, tau), 8);
    assert_eq!(offset_of!(FditDecFlowConfig, sharpness), 12);
    assert_eq!(offset_of!(FditDecFlowConfig, lambda_bg), 16);
    assert_eq!(offset_of!(FditDecFlowConfig, blur_radius), 20);
    assert_eq!(offset_of!(FditDecFlowConfig, eps), 24);
    assert_eq!(offset_of!(FditDecFlowConfig, reserved), 28);
}

#[test]
fn wave_w13b_ot_tone_curve_symbols_bound_and_config_layout_exact() {
    // Wave FD-W13b: all three `fdit_ot_tone_curve_*` exports from fdit_optical_v4.h must be bound.
    let src = ffi_source();
    let expected = [
        "fdit_ot_tone_curve_default_config",
        "fdit_ot_tone_curve_build_knots_f32",
        "fdit_ot_tone_curve_rgb_f32",
    ];
    let mut missing: Vec<String> = Vec::new();
    let mut duplicated: Vec<String> = Vec::new();
    for name in expected {
        let needle = format!("b\"{name}\\0\"");
        let hits = src.matches(&needle).count();
        if hits == 0 {
            missing.push(name.to_string());
        } else if hits > 1 {
            duplicated.push(format!("{name} x{hits}"));
        }
    }
    assert!(
        missing.is_empty(),
        "unbound OT tone-curve symbols: {missing:?}"
    );
    assert!(
        duplicated.is_empty(),
        "duplicate/stale OT tone-curve bindings: {duplicated:?}"
    );

    // Header-parsed parity checklist: all symbols are declared in fdit_optical_v4.h.
    let header = fs::read_to_string(include_dir().join("fdit_optical_v4.h"))
        .expect("read fdit_optical_v4.h");
    let declared: Vec<String> = fdit_api_names(&header);
    for name in expected {
        assert!(
            declared.iter().any(|d| d == name),
            "'{}' missing from fdit_optical_v4.h FDIT_API checklist",
            name
        );
    }

    // #[repr(C)] layout contract for FditOtToneCurveConfig (pure-C11, pointer-free).
    assert_eq!(size_of::<FditOtToneCurveConfig>(), 32);
    assert_eq!(align_of::<FditOtToneCurveConfig>(), 4);
    assert_eq!(offset_of!(FditOtToneCurveConfig, num_knots), 0);
    assert_eq!(offset_of!(FditOtToneCurveConfig, eps_density), 4);
    assert_eq!(offset_of!(FditOtToneCurveConfig, eps_ratio), 8);
    assert_eq!(offset_of!(FditOtToneCurveConfig, residual_bound), 12);
    assert_eq!(offset_of!(FditOtToneCurveConfig, interp_mode), 16);
    assert_eq!(offset_of!(FditOtToneCurveConfig, color_mode), 20);
    assert_eq!(offset_of!(FditOtToneCurveConfig, input_is_linear), 24);
    assert_eq!(offset_of!(FditOtToneCurveConfig, strength), 28);
}

#[test]
fn wave_w14c_helmlab_symbols_bound_and_config_layout_exact() {
    // Wave FD-W14c: all seven `fdit_helmlab_*` exports from fdit_helmlab.h must be bound.
    let src = ffi_source();
    let expected = [
        "fdit_helmlab_metric_xyz_to_lab_f64",
        "fdit_helmlab_metric_lab_to_xyz_f64",
        "fdit_helmlab_gen_xyz_to_lab_f64",
        "fdit_helmlab_gen_lab_to_xyz_f64",
        "fdit_helmlab_delta_e_rgb_f32",
        "fdit_helmlab_grade_default_config",
        "fdit_helmlab_gen_grade_rgb_f32",
    ];
    let mut missing: Vec<String> = Vec::new();
    let mut duplicated: Vec<String> = Vec::new();
    for name in expected {
        let needle = format!("b\"{name}\\0\"");
        let hits = src.matches(&needle).count();
        if hits == 0 {
            missing.push(name.to_string());
        } else if hits > 1 {
            duplicated.push(format!("{name} x{hits}"));
        }
    }
    assert!(missing.is_empty(), "unbound Helmlab symbols: {missing:?}");
    assert!(
        duplicated.is_empty(),
        "duplicate/stale Helmlab bindings: {duplicated:?}"
    );

    // Header-parsed parity checklist: all symbols are declared in fdit_helmlab.h.
    let header =
        fs::read_to_string(include_dir().join("fdit_helmlab.h")).expect("read fdit_helmlab.h");
    let declared: Vec<String> = fdit_api_names(&header);
    assert_eq!(
        declared.len(),
        7,
        "fdit_helmlab.h must declare exactly 7 FDIT_API exports"
    );
    for name in expected {
        assert!(
            declared.iter().any(|d| d == name),
            "'{}' missing from fdit_helmlab.h FDIT_API checklist",
            name
        );
    }

    // #[repr(C)] layout contract for FditHelmlabGradeConfig (pure-C11, pointer-free).
    assert_eq!(size_of::<FditHelmlabGradeConfig>(), 32);
    assert_eq!(align_of::<FditHelmlabGradeConfig>(), 4);
    assert_eq!(offset_of!(FditHelmlabGradeConfig, lightness_shift), 0);
    assert_eq!(offset_of!(FditHelmlabGradeConfig, contrast), 4);
    assert_eq!(offset_of!(FditHelmlabGradeConfig, chroma_scale), 8);
    assert_eq!(offset_of!(FditHelmlabGradeConfig, hue_rotate_deg), 12);
    assert_eq!(offset_of!(FditHelmlabGradeConfig, shadow_lift), 16);
    assert_eq!(offset_of!(FditHelmlabGradeConfig, highlight_roll), 20);
    assert_eq!(offset_of!(FditHelmlabGradeConfig, input_is_linear), 24);
    assert_eq!(offset_of!(FditHelmlabGradeConfig, strength), 28);
}

#[test]
fn wave_w15b_pore_graft_symbols_bound_with_zero_missing_and_zero_stale() {
    // Wave FD-W15b: all four `fdit_pore_graft_*` / `fdit_cofb_oklch_mix_*` exports from
    // fdit_pore_graft.h must be bound exactly once.
    let src = ffi_source();
    let expected = [
        "fdit_pore_graft_default_config",
        "fdit_pore_graft_workspace_bytes",
        "fdit_pore_graft_rgb_f32",
        "fdit_cofb_oklch_mix_rgb_f32",
    ];
    let mut missing: Vec<String> = Vec::new();
    let mut duplicated: Vec<String> = Vec::new();
    for name in expected {
        let needle = format!("b\"{name}\\0\"");
        let hits = src.matches(&needle).count();
        if hits == 0 {
            missing.push(name.to_string());
        } else if hits > 1 {
            duplicated.push(format!("{name} x{hits}"));
        }
    }
    assert!(
        missing.is_empty(),
        "unbound Pore Graft symbols: {missing:?}"
    );
    assert!(
        duplicated.is_empty(),
        "duplicate/stale Pore Graft bindings: {duplicated:?}"
    );

    // Header-parsed parity checklist: all symbols are declared in fdit_pore_graft.h.
    let header = fs::read_to_string(include_dir().join("fdit_pore_graft.h"))
        .expect("read fdit_pore_graft.h");
    let declared: Vec<String> = fdit_api_names(&header);
    assert_eq!(
        declared.len(),
        4,
        "fdit_pore_graft.h must declare exactly 4 FDIT_API exports"
    );
    for name in expected {
        assert!(
            declared.iter().any(|d| d == name),
            "'{}' missing from fdit_pore_graft.h FDIT_API checklist",
            name
        );
    }

    // #[repr(C)] layout contract for FditPoreGraftConfig (pure-C11, pointer-free).
    assert_eq!(size_of::<FditPoreGraftConfig>(), 32);
    assert_eq!(align_of::<FditPoreGraftConfig>(), 4);
    assert_eq!(offset_of!(FditPoreGraftConfig, sigma_pore), 0);
    assert_eq!(offset_of!(FditPoreGraftConfig, pore_strength), 4);
    assert_eq!(offset_of!(FditPoreGraftConfig, defect_thresh), 8);
    assert_eq!(offset_of!(FditPoreGraftConfig, meso_boost), 12);
    assert_eq!(offset_of!(FditPoreGraftConfig, bandpass_gate), 16);
    assert_eq!(offset_of!(FditPoreGraftConfig, input_is_linear), 20);
    assert_eq!(offset_of!(FditPoreGraftConfig, b1_lo_mult), 24);
    assert_eq!(offset_of!(FditPoreGraftConfig, b1_hi_mult), 28);
}

#[test]
fn wave_w11b_ben3_symbols_bound_with_zero_missing_and_zero_stale() {
    // Wave FD-W11b: all four `fdit_ben3_*` exports from fdit_ben3.h must be bound.
    let src = ffi_source();
    let expected = [
        "fdit_ben3_create",
        "fdit_ben3_destroy",
        "fdit_ben3_infer_alpha_f32",
        "fdit_ben3_cutout_rgba8_f32",
    ];
    let mut missing: Vec<String> = Vec::new();
    for name in expected {
        if !src.contains(&format!("b\"{name}\\0\"")) {
            missing.push(name.to_string());
        }
    }
    assert!(missing.is_empty(), "unbound BEN3 symbols: {missing:?}");

    // Zero stale entries: every `fdit_ben3_*` needle in ffi.rs must be declared
    // in fdit_ben3.h, and no BEN3 symbol may be bound more than once.
    let header = fs::read_to_string(include_dir().join("fdit_ben3.h")).expect("read fdit_ben3.h");
    let declared: Vec<String> = fdit_api_names(&header);
    assert_eq!(
        declared.len(),
        4,
        "fdit_ben3.h must declare exactly 4 FDIT_API exports"
    );
    let mut bound: Vec<String> = Vec::new();
    let mut rest = src.as_str();
    while let Some(idx) = rest.find("b\"fdit_ben3_") {
        let tail = &rest[idx + 2..];
        let end = tail
            .find("\\0\"")
            .unwrap_or_else(|| panic!("unterminated fdit_ben3 needle in src/ffi.rs"));
        bound.push(tail[..end].to_string());
        rest = &tail[end + 3..];
    }
    assert_eq!(
        bound.len(),
        4,
        "expected exactly 4 fdit_ben3_* needles in src/ffi.rs"
    );
    for name in &bound {
        assert!(
            declared.contains(name),
            "stale BEN3 binding '{name}' has no fdit_ben3.h declaration"
        );
    }
    for name in &declared {
        assert!(
            bound.iter().any(|b| b == name),
            "missing BEN3 needle '{name}'"
        );
    }
}

#[test]
fn wave_w16a_halo_3d_symbols_bound_with_zero_missing_and_zero_stale() {
    // Wave FD-W16a (+ W19h extension): all three `fdit_halo_3d_*` exports from fdit_halo_3d.h
    // must be bound exactly once.
    let src = ffi_source();
    let expected = [
        "fdit_halo_3d_default_config",
        "fdit_halo_3d_render_rgb_f32",
        "fdit_halo_3d_solve_cranial_axis_f32",
    ];
    let mut missing: Vec<String> = Vec::new();
    let mut duplicated: Vec<String> = Vec::new();
    for name in expected {
        let needle = format!("b\"{name}\\0\"");
        let hits = src.matches(&needle).count();
        if hits == 0 {
            missing.push(name.to_string());
        } else if hits > 1 {
            duplicated.push(format!("{name} x{hits}"));
        }
    }
    assert!(missing.is_empty(), "unbound Halo 3D symbols: {missing:?}");
    assert!(
        duplicated.is_empty(),
        "duplicate/stale Halo 3D bindings: {duplicated:?}"
    );

    // Header-parsed parity checklist: all symbols are declared in fdit_halo_3d.h.
    let header =
        fs::read_to_string(include_dir().join("fdit_halo_3d.h")).expect("read fdit_halo_3d.h");
    let declared: Vec<String> = fdit_api_names(&header);
    assert_eq!(
        declared.len(),
        3,
        "fdit_halo_3d.h must declare exactly 3 FDIT_API exports"
    );
    for name in expected {
        assert!(
            declared.iter().any(|d| d == name),
            "'{}' missing from fdit_halo_3d.h FDIT_API checklist",
            name
        );
    }

    // #[repr(C)] layout contract for FditHalo3DConfig (pure-C11, pointer-free).
    assert_eq!(size_of::<FditHalo3DConfig>(), 132);
    assert_eq!(align_of::<FditHalo3DConfig>(), 4);
    assert_eq!(offset_of!(FditHalo3DConfig, cx), 0);
    assert_eq!(offset_of!(FditHalo3DConfig, cy), 4);
    assert_eq!(offset_of!(FditHalo3DConfig, rx), 8);
    assert_eq!(offset_of!(FditHalo3DConfig, ry), 12);
    assert_eq!(offset_of!(FditHalo3DConfig, tilt_deg), 16);
    assert_eq!(offset_of!(FditHalo3DConfig, core_sigma), 20);
    assert_eq!(offset_of!(FditHalo3DConfig, core_rgb), 24);
    assert_eq!(offset_of!(FditHalo3DConfig, inner_rgb), 36);
    assert_eq!(offset_of!(FditHalo3DConfig, outer_rgb), 48);
    assert_eq!(offset_of!(FditHalo3DConfig, inner_sigma_mult), 60);
    assert_eq!(offset_of!(FditHalo3DConfig, outer_sigma_mult), 64);
    assert_eq!(offset_of!(FditHalo3DConfig, inner_weight), 68);
    assert_eq!(offset_of!(FditHalo3DConfig, outer_weight), 72);
    assert_eq!(offset_of!(FditHalo3DConfig, thickness_front_ratio), 76);
    assert_eq!(offset_of!(FditHalo3DConfig, thickness_back_ratio), 80);
    assert_eq!(offset_of!(FditHalo3DConfig, bounce_strength), 84);
    assert_eq!(offset_of!(FditHalo3DConfig, bounce_rgb), 88);
    assert_eq!(offset_of!(FditHalo3DConfig, intensity), 100);
    assert_eq!(offset_of!(FditHalo3DConfig, hdr_knee), 104);
    assert_eq!(offset_of!(FditHalo3DConfig, light_wrap), 108);
    assert_eq!(offset_of!(FditHalo3DConfig, depth_margin), 112);
    assert_eq!(offset_of!(FditHalo3DConfig, halo_depth_tilt), 116);
    assert_eq!(offset_of!(FditHalo3DConfig, head_depth), 120);
    assert_eq!(offset_of!(FditHalo3DConfig, has_head_depth), 124);
    assert_eq!(offset_of!(FditHalo3DConfig, input_is_linear), 128);

    // CPU defaults mirror fdit_halo_3d_default_config exactly.
    let cfg = FditHalo3DConfig::default();
    assert_eq!(cfg.cx, 0.0);
    assert_eq!(cfg.cy, 0.0);
    assert_eq!(cfg.rx, 120.0);
    assert_eq!(cfg.ry, 35.0);
    assert_eq!(cfg.tilt_deg, 0.0);
    assert_eq!(cfg.core_sigma, 6.0);
    assert_eq!(cfg.core_rgb, [1.0, 0.96, 0.86]);
    assert_eq!(cfg.inner_rgb, [1.0, 0.84, 0.56]);
    assert_eq!(cfg.outer_rgb, [1.0, 0.78, 0.45]);
    assert_eq!(cfg.inner_sigma_mult, 3.2);
    assert_eq!(cfg.outer_sigma_mult, 10.0);
    assert_eq!(cfg.inner_weight, 0.55);
    assert_eq!(cfg.outer_weight, 0.14);
    assert_eq!(cfg.thickness_front_ratio, 1.08);
    assert_eq!(cfg.thickness_back_ratio, 0.92);
    assert_eq!(cfg.bounce_strength, 0.08);
    assert_eq!(cfg.bounce_rgb, [1.0, 0.92, 0.74]);
    assert_eq!(cfg.intensity, 0.55);
    assert_eq!(cfg.hdr_knee, 1.6);
    assert_eq!(cfg.light_wrap, 0.08);
    assert_eq!(cfg.depth_margin, 0.2);
    assert_eq!(cfg.halo_depth_tilt, 0.8);
    assert_eq!(cfg.head_depth, 0.0);
    assert_eq!(cfg.has_head_depth, 0);
    assert_eq!(cfg.input_is_linear, 0);
}

#[test]
fn wave_w19_w24_q21_all_new_symbols_bound_exactly_once() {
    // Waves FD-W19..W24 + FD-Q21 + FD-W25e + FD-W25g + FD-W31f: every `FDIT_API fdit_*` declaration in the 30
    // newly-wired headers (incl. the FD-Q21-W5d fdit_qwen21_tokenizer.h group, the
    // FD-W25e fdit_skin_blotch_v8.h / fdit_roi_chain_lock.h pair, the FD-W25g
    // fdit_lens_match.h pair, and the FD-W31f fdit_u8_f32_bridge.h trio)
    // plus the fdit_halo_3d.h
    // cranial-axis extension must appear as a `b"name\0"` needle in src/ffi.rs exactly once
    // (no missing, no stale/duplicate bindings).
    let src = ffi_source();
    let headers = [
        "fdit_auto_balance.h",
        "fdit_color_match.h",
        "fdit_color_wheels.h",
        "fdit_dehaze_clarity.h",
        "fdit_dodge_burn.h",
        "fdit_dodge_burn_v2.h",
        "fdit_freq_sep.h",
        "fdit_guided_diff_mask.h",
        "fdit_highlight_recovery.h",
        "fdit_hsl_selective.h",
        "fdit_layer_stack.h",
        "fdit_lens_match.h",
        "fdit_lens_optics.h",
        "fdit_local_tonemap.h",
        "fdit_normal_masks.h",
        "fdit_optical_sculpt.h",
        "fdit_output_sharpen.h",
        "fdit_roi_chain_lock.h",
        "fdit_skin_blotch_v8.h",
        "fdit_skin_harmonize.h",
        "fdit_skin_retouch.h",
        "fdit_tone_curve.h",
        "fdit_u8_f32_bridge.h",
        "fdit_white_balance.h",
        "fdit_qwen21_vae.h",
        "fdit_qwen21_dit.h",
        "fdit_qwen21_fun_ctrl.h",
        "fdit_qwen3vl_te.h",
        "fdit_qwen21_pipeline.h",
        "fdit_qwen21_tokenizer.h",
        "fdit_halo_3d.h",
    ];
    let dir = include_dir();
    let mut checked = 0usize;
    for h in headers {
        let text = fs::read_to_string(dir.join(h)).expect("read wave header");
        for name in fdit_api_names(&text) {
            let needle = format!("b\"{name}\\0\"");
            let hits = src.matches(&needle).count();
            assert_eq!(
                hits, 1,
                "{h}: '{name}' must be bound exactly once in src/ffi.rs (found {hits})"
            );
            checked += 1;
        }
    }
    assert_eq!(
        checked, 92,
        "expected exactly 92 FDIT_API declarations across the Wave-19..24 + FD-Q21 + FD-W25e + \
         FD-W25g + FD-W31f headers (incl. the FD-Q21-W7 fdit_qwen21_pipeline_run_batch_f32 export, \
         the five Wave FD-W25e fdit_skin_blotch_v8_* / fdit_roi_chain_lock_* exports, the two \
         Wave FD-W25g fdit_lens_match_* exports, the three Wave FD-W31f \
         fdit_u8_to_f32_div255 / fdit_f32_to_u8_rint_clip / fdit_u8_mask_gt0_to_f32 exports, and \
         the Wave FD-W33a fdit_qwen3vl_te_encode_multilayer_f32 export in fdit_qwen3vl_te.h)"
    );
}

// ---- (b) repr(C) layout verification for every newly added C ABI struct ----

#[test]
fn wave_2a_struct_layouts_match_c_headers() {
    assert_eq!(
        size_of::<usize>(),
        8,
        "layout asserts assume a 64-bit target"
    );
    // fdit_edit_ops.h — Attentive Eraser (E1-v2c)
    assert_eq!(size_of::<FditAttentiveEraserConfig>(), 56);
    assert_eq!(align_of::<FditAttentiveEraserConfig>(), 8);
    assert_eq!(offset_of!(FditAttentiveEraserConfig, suppress_bias), 0);
    assert_eq!(offset_of!(FditAttentiveEraserConfig, suppress_ref), 20);
    assert_eq!(offset_of!(FditAttentiveEraserConfig, t_max), 32);
    assert_eq!(offset_of!(FditAttentiveEraserConfig, layer_mask), 40);
    assert_eq!(offset_of!(FditAttentiveEraserConfig, early_layer_mask), 48);

    assert_eq!(size_of::<FditAttentiveEraserStats>(), 56);
    assert_eq!(align_of::<FditAttentiveEraserStats>(), 8);
    assert_eq!(offset_of!(FditAttentiveEraserStats, ref_aligned_last), 28);
    assert_eq!(offset_of!(FditAttentiveEraserStats, effective_mask), 32);
    assert_eq!(
        offset_of!(FditAttentiveEraserStats, effective_early_mask),
        40
    );
    assert_eq!(offset_of!(FditAttentiveEraserStats, extra_vram_bytes), 48);

    // fdit_optical_latents.h — FK steering + FluxSpace
    assert_eq!(size_of::<FditFkConfig>(), 56);
    assert_eq!(align_of::<FditFkConfig>(), 4);
    assert_eq!(offset_of!(FditFkConfig, w_spec), 0);
    assert_eq!(offset_of!(FditFkConfig, ess_threshold_frac), 44);
    assert_eq!(offset_of!(FditFkConfig, potential_mode), 48);
    assert_eq!(offset_of!(FditFkConfig, resample_mode), 52);

    assert_eq!(size_of::<FditFkPotentials>(), 32);
    assert_eq!(align_of::<FditFkPotentials>(), 4);
    assert_eq!(offset_of!(FditFkPotentials, edge_entropy), 28);

    // ferrite_dit_api.h — Wave FD-W9 step-cache stats
    assert_eq!(size_of::<FditStepCacheStats>(), 40);
    assert_eq!(align_of::<FditStepCacheStats>(), 8);
    assert_eq!(offset_of!(FditStepCacheStats, mode), 0);
    assert_eq!(offset_of!(FditStepCacheStats, interval), 4);
    assert_eq!(offset_of!(FditStepCacheStats, warmup_steps), 8);
    assert_eq!(offset_of!(FditStepCacheStats, mag_thresh), 12);
    assert_eq!(offset_of!(FditStepCacheStats, applied), 16);
    assert_eq!(offset_of!(FditStepCacheStats, bypassed), 24);
    assert_eq!(offset_of!(FditStepCacheStats, ring_vram_bytes), 32);

    // fdit_samplers.h — LanPaint-RF
    assert_eq!(size_of::<FditLanPaintConfig>(), 72);
    assert_eq!(align_of::<FditLanPaintConfig>(), 8);
    assert_eq!(offset_of!(FditLanPaintConfig, num_inner_steps), 0);
    assert_eq!(offset_of!(FditLanPaintConfig, step_size), 8);
    assert_eq!(offset_of!(FditLanPaintConfig, big_score_clip), 64);

    assert_eq!(size_of::<FditLanPaintStepPlan>(), 168);
    assert_eq!(align_of::<FditLanPaintStepPlan>(), 8);
    assert_eq!(offset_of!(FditLanPaintStepPlan, sigma), 0);
    assert_eq!(offset_of!(FditLanPaintStepPlan, l11_y), 144);
    assert_eq!(offset_of!(FditLanPaintStepPlan, active), 152);
    assert_eq!(offset_of!(FditLanPaintStepPlan, num_inner_steps), 156);
    assert_eq!(offset_of!(FditLanPaintStepPlan, lock_known_zero_ulp), 160);

    // fdit_seedvr2.h — SeedVR2 VAE / NaDiT / upscale
    assert_eq!(size_of::<FditSeedVr2VaeStats>(), 64);
    assert_eq!(align_of::<FditSeedVr2VaeStats>(), 8);
    assert_eq!(offset_of!(FditSeedVr2VaeStats, enc_weights_vram_bytes), 24);
    assert_eq!(offset_of!(FditSeedVr2VaeStats, last_tiles_x), 48);
    assert_eq!(offset_of!(FditSeedVr2VaeStats, loaded_flags), 56);

    assert_eq!(size_of::<FditSeedVr2DitConfig>(), 24);
    assert_eq!(align_of::<FditSeedVr2DitConfig>(), 4);
    assert_eq!(offset_of!(FditSeedVr2DitConfig, residency_mode), 0);
    assert_eq!(offset_of!(FditSeedVr2DitConfig, attn_mode), 8);
    assert_eq!(offset_of!(FditSeedVr2DitConfig, use_negative_cond), 20);

    assert_eq!(size_of::<FditSeedVr2DitStats>(), 96);
    assert_eq!(align_of::<FditSeedVr2DitStats>(), 8);
    assert_eq!(offset_of!(FditSeedVr2DitStats, weights_vram_bytes), 16);
    assert_eq!(offset_of!(FditSeedVr2DitStats, arch), 48);
    assert_eq!(offset_of!(FditSeedVr2DitStats, txt_len), 92);

    assert_eq!(size_of::<FditSeedVr2UpscaleParams>(), 64);
    assert_eq!(align_of::<FditSeedVr2UpscaleParams>(), 8);
    assert_eq!(offset_of!(FditSeedVr2UpscaleParams, target_width), 0);
    assert_eq!(offset_of!(FditSeedVr2UpscaleParams, seed), 8);
    assert_eq!(offset_of!(FditSeedVr2UpscaleParams, noise_scale), 16);
    assert_eq!(offset_of!(FditSeedVr2UpscaleParams, attn_chunk_tokens), 60);

    assert_eq!(size_of::<FditSeedVr2UpscaleStats>(), 136);
    assert_eq!(align_of::<FditSeedVr2UpscaleStats>(), 8);
    assert_eq!(offset_of!(FditSeedVr2UpscaleStats, total_ms), 64);
    assert_eq!(offset_of!(FditSeedVr2UpscaleStats, peak_vram_enc_bytes), 72);
    assert_eq!(offset_of!(FditSeedVr2UpscaleStats, out_width), 104);
    assert_eq!(offset_of!(FditSeedVr2UpscaleStats, streamed_blocks), 128);

    // fdit_minimax_h3.h — MiniMax H3 VAE / refiner / DiT / E2E
    assert_eq!(size_of::<FditMinimaxH3VaeConfig>(), 20);
    assert_eq!(align_of::<FditMinimaxH3VaeConfig>(), 4);
    assert_eq!(offset_of!(FditMinimaxH3VaeConfig, tile_px), 8);
    assert_eq!(offset_of!(FditMinimaxH3VaeConfig, tile_batch), 16);

    assert_eq!(size_of::<FditMinimaxH3VaeStats>(), 80);
    assert_eq!(align_of::<FditMinimaxH3VaeStats>(), 8);
    assert_eq!(offset_of!(FditMinimaxH3VaeStats, weights_vram_bytes), 16);
    assert_eq!(offset_of!(FditMinimaxH3VaeStats, num_layers), 48);
    assert_eq!(offset_of!(FditMinimaxH3VaeStats, last_tiles_y), 76);

    assert_eq!(size_of::<FditMinimaxH3RefImage>(), 32);
    assert_eq!(align_of::<FditMinimaxH3RefImage>(), 8);
    assert_eq!(offset_of!(FditMinimaxH3RefImage, lat_nchw_f32_host), 0);
    assert_eq!(offset_of!(FditMinimaxH3RefImage, lat_h), 8);
    assert_eq!(offset_of!(FditMinimaxH3RefImage, cond_noise_aug), 16);
    assert_eq!(offset_of!(FditMinimaxH3RefImage, seed), 24);

    assert_eq!(size_of::<FditMinimaxH3RefinerStats>(), 32);
    assert_eq!(align_of::<FditMinimaxH3RefinerStats>(), 8);
    assert_eq!(offset_of!(FditMinimaxH3RefinerStats, peak_vram_bytes), 16);
    assert_eq!(offset_of!(FditMinimaxH3RefinerStats, num_layers), 24);

    assert_eq!(size_of::<FditMinimaxH3DitConfig>(), 24);
    assert_eq!(align_of::<FditMinimaxH3DitConfig>(), 4);
    assert_eq!(offset_of!(FditMinimaxH3DitConfig, attn_mode), 8);
    assert_eq!(offset_of!(FditMinimaxH3DitConfig, mlp_chunk_tokens), 20);

    assert_eq!(size_of::<FditMinimaxH3DitStats>(), 160);
    assert_eq!(align_of::<FditMinimaxH3DitStats>(), 8);
    assert_eq!(offset_of!(FditMinimaxH3DitStats, scratch_vram_bytes), 48);
    assert_eq!(offset_of!(FditMinimaxH3DitStats, hidden_size), 56);
    assert_eq!(offset_of!(FditMinimaxH3DitStats, pdd_sigmas), 92);

    assert_eq!(size_of::<FditMinimaxH3SampleParams>(), 24);
    assert_eq!(align_of::<FditMinimaxH3SampleParams>(), 8);
    assert_eq!(offset_of!(FditMinimaxH3SampleParams, num_steps), 0);
    assert_eq!(offset_of!(FditMinimaxH3SampleParams, seed), 8);
    assert_eq!(offset_of!(FditMinimaxH3SampleParams, custom_sigmas), 16);

    assert_eq!(size_of::<FditMinimaxH3SampleStats>(), 216);
    assert_eq!(align_of::<FditMinimaxH3SampleStats>(), 8);
    assert_eq!(offset_of!(FditMinimaxH3SampleStats, step_ms), 8);
    assert_eq!(offset_of!(FditMinimaxH3SampleStats, peak_vram_bytes), 136);
    assert_eq!(offset_of!(FditMinimaxH3SampleStats, steps_run), 144);
    assert_eq!(offset_of!(FditMinimaxH3SampleStats, sigmas_used), 148);

    assert_eq!(size_of::<FditMinimaxH3E2EStats>(), 112);
    assert_eq!(align_of::<FditMinimaxH3E2EStats>(), 8);
    assert_eq!(offset_of!(FditMinimaxH3E2EStats, total_ms), 48);
    assert_eq!(
        offset_of!(FditMinimaxH3E2EStats, peak_vram_refiner_bytes),
        56
    );
    assert_eq!(offset_of!(FditMinimaxH3E2EStats, steps_run), 104);

    // fdit_zimage.h — Wave FD-W7a2 Z-Image S3-DiT engine
    assert_eq!(size_of::<FditZImageConfig>(), 24);
    assert_eq!(align_of::<FditZImageConfig>(), 8);
    assert_eq!(offset_of!(FditZImageConfig, shift), 0);
    assert_eq!(offset_of!(FditZImageConfig, steps), 4);
    assert_eq!(offset_of!(FditZImageConfig, cfg_scale), 8);
    assert_eq!(offset_of!(FditZImageConfig, attn_mode), 12);
    assert_eq!(offset_of!(FditZImageConfig, vae_path), 16);

    assert_eq!(size_of::<FditZImageStats>(), 104);
    assert_eq!(align_of::<FditZImageStats>(), 8);
    assert_eq!(offset_of!(FditZImageStats, load_ms), 0);
    assert_eq!(offset_of!(FditZImageStats, fwd_ms), 8);
    assert_eq!(offset_of!(FditZImageStats, sample_ms), 16);
    assert_eq!(offset_of!(FditZImageStats, decode_ms), 24);
    assert_eq!(offset_of!(FditZImageStats, weights_vram_bytes), 32);
    assert_eq!(offset_of!(FditZImageStats, scratch_vram_bytes), 40);
    assert_eq!(offset_of!(FditZImageStats, fmt), 48);
    assert_eq!(offset_of!(FditZImageStats, variant), 52);
    assert_eq!(offset_of!(FditZImageStats, n_layers), 56);
    assert_eq!(offset_of!(FditZImageStats, n_refiner_layers), 60);
    assert_eq!(offset_of!(FditZImageStats, n_heads), 64);
    assert_eq!(offset_of!(FditZImageStats, head_dim), 68);
    assert_eq!(offset_of!(FditZImageStats, dim), 72);
    assert_eq!(offset_of!(FditZImageStats, bf16_linears), 76);
    assert_eq!(offset_of!(FditZImageStats, nvfp4_linears), 80);
    assert_eq!(offset_of!(FditZImageStats, w4a8_linears), 84);
    assert_eq!(offset_of!(FditZImageStats, int8_linears), 88);
    assert_eq!(offset_of!(FditZImageStats, attn_mode), 92);
    assert_eq!(offset_of!(FditZImageStats, native_nvfp4_hw), 96);
    assert_eq!(offset_of!(FditZImageStats, is_loaded), 100);

    // fdit_depth.h — Wave FD-W10b MoGe-2 metric depth engine + optical bokeh
    assert_eq!(size_of::<FditDepthMoge2Info>(), 32);
    assert_eq!(align_of::<FditDepthMoge2Info>(), 8);
    assert_eq!(offset_of!(FditDepthMoge2Info, width), 0);
    assert_eq!(offset_of!(FditDepthMoge2Info, height), 4);
    assert_eq!(offset_of!(FditDepthMoge2Info, num_tokens), 8);
    assert_eq!(offset_of!(FditDepthMoge2Info, vram_bytes), 16);
    assert_eq!(offset_of!(FditDepthMoge2Info, params), 24);

    assert_eq!(size_of::<FditDepthBokehConfig>(), 40);
    assert_eq!(align_of::<FditDepthBokehConfig>(), 4);
    assert_eq!(offset_of!(FditDepthBokehConfig, focus_depth), 0);
    assert_eq!(offset_of!(FditDepthBokehConfig, aperture_radius_px), 4);
    assert_eq!(offset_of!(FditDepthBokehConfig, near_scale), 8);
    assert_eq!(offset_of!(FditDepthBokehConfig, far_scale), 12);
    assert_eq!(offset_of!(FditDepthBokehConfig, blades), 16);
    assert_eq!(offset_of!(FditDepthBokehConfig, highlight_gain), 20);
    assert_eq!(offset_of!(FditDepthBokehConfig, highlight_thresh), 24);
    assert_eq!(offset_of!(FditDepthBokehConfig, cats_eye), 28);
    assert_eq!(offset_of!(FditDepthBokehConfig, input_is_srgb), 32);
    assert_eq!(offset_of!(FditDepthBokehConfig, output_as_srgb), 36);
}

// ---- (c) offline defaults, graceful errors, capability serialization ----

#[test]
fn offline_engine_degrades_gracefully_with_cpu_default_configs() {
    let eng = DynamicEngine::offline("parity test");
    let caps = eng.capabilities();
    assert_eq!(caps.engine_mode, EngineMode::Offline);
    assert!(!caps.has_e1v2c_edit);
    assert!(!caps.has_flux_ref_nag_dype);
    assert!(!caps.has_seedvr2);
    assert!(!caps.has_minimax_h3);
    assert!(!caps.has_z_image);
    assert!(!caps.has_depth);

    // Graceful SymbolMissing-style errors: offline engine rejects group accessors.
    assert!(matches!(eng.e1v2c_edit(), Err(FfiError::Offline(_))));
    assert!(matches!(eng.flux_ref_nag_dype(), Err(FfiError::Offline(_))));
    assert!(matches!(eng.seedvr2(), Err(FfiError::Offline(_))));
    assert!(matches!(eng.z_image(), Err(FfiError::Offline(_))));
    assert!(matches!(eng.minimax_h3(), Err(FfiError::Offline(_))));
    assert!(matches!(eng.depth(), Err(FfiError::Offline(_))));

    // CPU-default fallbacks mirror the C headers exactly.
    let er = eng.eraser_default_config();
    assert_eq!(er.suppress_bias, 10.0);
    assert_eq!(er.activate_bias, 1.0);
    assert_eq!(er.ss_scale, 0.15);
    assert_eq!(er.suppress_ref, FDIT_ERASER_REF_AUTO_ALIGNED);
    assert_eq!(er.t_min, 0.60);
    assert_eq!(er.t_max, 1.0);

    let fk = eng.fk_default_config();
    assert_eq!(fk.w_spec, 0.30);
    assert_eq!(fk.spike_z_thr, 4.5);
    assert_eq!(fk.lambda, 2.0);
    assert_eq!(fk.potential_mode, FDIT_FK_POTENTIAL_INSTANT);

    let lp = eng.lanpaint_default_config();
    assert_eq!(lp.num_inner_steps, 3);
    assert_eq!(lp.friction, 15.0);
    assert_eq!(lp.sigma_max, 0.92);

    let sv = eng.seedvr2_dit_default_config();
    assert_eq!(sv.residency_mode, FDIT_SVR2_MODE_AUTO);
    assert_eq!(sv.attn_mode, FDIT_SVR2_ATTN_FA2);
    assert_eq!(sv.mlp_chunk_tokens, 4096);

    let up = eng.seedvr2_upscale_default_params();
    assert_eq!(up.seed, 42);
    assert_eq!(up.color_fix, FDIT_SVR2_COLOR_WAVELET);
    assert_eq!(up.vae_enc_tile_px, 512);
    assert_eq!(up.vae_dec_overlap_lat, 8);

    let mv = eng.minimax_h3_vae_default_config();
    assert_eq!(mv.tile_px, 256);
    assert_eq!(mv.tile_batch, 4);

    let md = eng.minimax_h3_dit_default_config();
    assert_eq!(md.attn_mode, FDIT_H3_ATTN_SAGE_INT8);
    assert_eq!(md.mlp_chunk_tokens, 2048);

    let mp = eng.minimax_h3_sample_default_params();
    assert_eq!(mp.num_steps, FDIT_H3_DEFAULT_PDD_STEPS);
    assert_eq!(mp.cfg_scale, 1.0);
    assert_eq!(mp.seed, 42);

    // Wave FD-W7a2: Z-Image Turbo defaults mirror fdit_zimage.h (shift=3.0, 8 CFG-free steps).
    let zi = eng.zimage_default_config();
    assert_eq!(zi.steps, 8);
    assert_eq!(zi.shift, 3.0);
    assert_eq!(zi.cfg_scale, 1.0);

    // Wave FD-W10b: depth bokeh defaults mirror fdit_depth_bokeh_default_config.
    let dc = eng.depth_bokeh_default_config();
    assert_eq!(dc.focus_depth, 2.0);
    assert_eq!(dc.aperture_radius_px, 18.0);
    assert_eq!(dc.near_scale, 18.0);
    assert_eq!(dc.far_scale, 24.0);
    assert_eq!(dc.blades, 6);
    assert_eq!(dc.highlight_gain, 1.5);
    assert_eq!(dc.highlight_thresh, 0.8);
    assert_eq!(dc.cats_eye, 1);
    assert_eq!(dc.input_is_srgb, 1);
    assert_eq!(dc.output_as_srgb, 1);

    // Offline CPU mirror of fdit_depth_bokeh_ws_bytes (16 B/px; 0 for degenerate dims).
    assert_eq!(eng.depth_bokeh_ws_bytes(64, 32), 32768);
    assert_eq!(eng.depth_bokeh_ws_bytes(0, 32), 0);
    // Negative dims are rejected (mirror of the C `w <= 0 || h <= 0` guard).
    assert_eq!(eng.depth_bokeh_ws_bytes(-1, 32), 0);
    // Overflow dims clamp instead of panicking/wrapping in debug builds.
    assert_eq!(eng.depth_bokeh_ws_bytes(i32::MAX, i32::MAX), usize::MAX);
}

#[test]
fn engine_capabilities_serialize_with_new_flags_and_back_compat() {
    let caps = EngineCapabilities::offline(vec![], Some("parity".into()));
    let json = serde_json::to_string(&caps).expect("serialize caps");
    let back: EngineCapabilities = serde_json::from_str(&json).expect("deserialize caps");
    assert!(!back.has_e1v2c_edit);
    assert!(!back.has_seedvr2);

    // Legacy JSON without the new capability flags still deserializes via #[serde(default)].
    let legacy: serde_json::Value = serde_json::from_str(&json).unwrap();
    let mut obj = legacy.as_object().unwrap().clone();
    for k in [
        "has_e1v2c_edit",
        "has_flux_ref_nag_dype",
        "has_seedvr2",
        "has_minimax_h3",
        "has_depth",
    ] {
        obj.remove(k);
    }
    let parsed: EngineCapabilities = serde_json::from_value(serde_json::Value::Object(obj))
        .expect("legacy caps without new flags");
    assert!(!parsed.has_e1v2c_edit);
    assert!(!parsed.has_minimax_h3);
    assert!(!parsed.has_depth);
}

#[test]
fn wave_w33c_ideogram46_symbols_bound_exactly_once() {
    // Wave FD-W33a/b/c: the 14 new exports must each be bound exactly once in src/ffi.rs.
    let src = ffi_source();
    let expected = [
        "fdit_qwen3vl_te_encode_multilayer_f32",
        "fdit_ideogram46_default_config",
        "fdit_ideogram46_create",
        "fdit_ideogram46_destroy",
        "fdit_ideogram46_build_schedule_f32",
        "fdit_ideogram46_pack_ref_latent_f32",
        "fdit_ideogram46_unpack_out_latent_f32",
        "fdit_ideogram46_attn_d256_bf16",
        "fdit_ideogram46_set_conditioning",
        "fdit_ideogram46_forward_f32",
        "fdit_ideogram46_sample_f32",
        "fdit_ideogram46_snapback_rgb8",
        "fdit_ideogram46_get_stats",
        "fdit_flux2_vae_decode_raw32_hann_rgb8",
    ];
    let mut missing: Vec<String> = Vec::new();
    let mut duplicated: Vec<String> = Vec::new();
    for name in expected {
        let needle = format!("b\"{name}\\0\"");
        let hits = src.matches(&needle).count();
        if hits == 0 {
            missing.push(name.to_string());
        } else if hits > 1 {
            duplicated.push(format!("{name} x{hits}"));
        }
    }
    assert!(
        missing.is_empty(),
        "unbound Wave FD-W33c symbols: {missing:?}"
    );
    assert!(
        duplicated.is_empty(),
        "duplicate Wave FD-W33c bindings: {duplicated:?}"
    );

    // Header-parsed parity checklist: all symbols are declared behind FDIT_API markers.
    let ido_header = fs::read_to_string(include_dir().join("fdit_ideogram46.h"))
        .expect("read fdit_ideogram46.h");
    let q3vl_header = fs::read_to_string(include_dir().join("fdit_qwen3vl_te.h"))
        .expect("read fdit_qwen3vl_te.h");
    let api_header = fs::read_to_string(include_dir().join("ferrite_dit_api.h"))
        .expect("read ferrite_dit_api.h");
    let declared_ido: Vec<String> = fdit_api_names(&ido_header);
    let declared_q3vl: Vec<String> = fdit_api_names(&q3vl_header);
    let declared_api: Vec<String> = fdit_api_names(&api_header);
    for name in expected {
        let found = declared_ido.iter().any(|d| d == name)
            || declared_q3vl.iter().any(|d| d == name)
            || declared_api.iter().any(|d| d == name);
        assert!(found, "'{name}' missing from FDIT_API header checklist");
    }

    // #[repr(C)] layout contract for FditIdeogram46Config: i32 + pad + 3 f64 == 32 B / align 8.
    assert_eq!(size_of::<FditIdeogram46Config>(), 32);
    assert_eq!(align_of::<FditIdeogram46Config>(), 8);
    assert_eq!(offset_of!(FditIdeogram46Config, steps), 0);
    assert_eq!(offset_of!(FditIdeogram46Config, mu), 8);
    assert_eq!(offset_of!(FditIdeogram46Config, std_), 16);
    assert_eq!(offset_of!(FditIdeogram46Config, alpha), 24);

    // #[repr(C)] layout contract for FditIdeogram46Stats: 4 f64 + 2 usize + 8 i32 == 80 B / align 8.
    assert_eq!(size_of::<FditIdeogram46Stats>(), 80);
    assert_eq!(align_of::<FditIdeogram46Stats>(), 8);
    assert_eq!(offset_of!(FditIdeogram46Stats, load_ms), 0);
    assert_eq!(offset_of!(FditIdeogram46Stats, cond_ms), 24);
    assert_eq!(offset_of!(FditIdeogram46Stats, weights_vram_bytes), 32);
    assert_eq!(offset_of!(FditIdeogram46Stats, scratch_vram_bytes), 40);
    assert_eq!(offset_of!(FditIdeogram46Stats, num_layers), 48);
    assert_eq!(offset_of!(FditIdeogram46Stats, is_loaded), 76);
}

#[test]
fn wave_w35_ideogram46_ex_and_ntss_relight_symbols_bound_exactly_once() {
    // Wave FD-W34/W35: the 6 newly landed exports (+3 Ideogram 4.6 v2/ex, +3 3D-NTSS Relight)
    // must each appear verbatim once in src/ffi.rs and match their C ABI headers.
    let src = ffi_source();
    let expected = [
        "fdit_ideogram46_set_conditioning_v2",
        "fdit_ideogram46_sample_ex_f32",
        "fdit_ideogram46_snapback_ex_rgb8",
        "fdit_ntss_relight_default_config",
        "fdit_ntss_relight_workspace_bytes",
        "fdit_ntss_relight_26mp_f32",
    ];
    for name in expected {
        let needle = format!("b\"{name}\\0\"");
        let hits = src.matches(&needle).count();
        assert_eq!(hits, 1, "'{name}' bound {hits} times (expected exactly 1)");
    }

    let ido_header = fs::read_to_string(include_dir().join("fdit_ideogram46.h"))
        .expect("read fdit_ideogram46.h");
    let ntss_header = fs::read_to_string(include_dir().join("fdit_ntss_relight.h"))
        .expect("read fdit_ntss_relight.h");
    let declared_ido = fdit_api_names(&ido_header);
    let declared_ntss = fdit_api_names(&ntss_header);
    for name in expected {
        assert!(
            declared_ido.iter().any(|d| d == name) || declared_ntss.iter().any(|d| d == name),
            "'{name}' missing from FDIT_API header checklist"
        );
    }

    assert_eq!(FDIT_IDO46_SAMPLER_AUTO, -1);
    assert_eq!(FDIT_IDO46_SAMPLER_EULER, 0);
    assert_eq!(FDIT_IDO46_SAMPLER_AB2, 1);

    assert_eq!(size_of::<FditNtssRelightConfig>(), 48);
    assert_eq!(align_of::<FditNtssRelightConfig>(), 4);
    assert_eq!(offset_of!(FditNtssRelightConfig, pore_radius_px), 0);
    assert_eq!(offset_of!(FditNtssRelightConfig, irrad_radius_px), 4);
    assert_eq!(offset_of!(FditNtssRelightConfig, irrad_eps), 8);
    assert_eq!(offset_of!(FditNtssRelightConfig, ratio_min), 12);
    assert_eq!(offset_of!(FditNtssRelightConfig, ratio_max), 16);
    assert_eq!(offset_of!(FditNtssRelightConfig, dark_veil_veto), 20);
    assert_eq!(offset_of!(FditNtssRelightConfig, rim_boost), 24);
    assert_eq!(offset_of!(FditNtssRelightConfig, sss_strength), 28);
    assert_eq!(offset_of!(FditNtssRelightConfig, hf_min_gain), 32);
    assert_eq!(offset_of!(FditNtssRelightConfig, hf_max_gain), 36);
    assert_eq!(offset_of!(FditNtssRelightConfig, input_is_linear), 40);
    assert_eq!(offset_of!(FditNtssRelightConfig, output_is_linear), 44);
}
