//! W2-D (`FDIT_CONCEPT_*` / `FditConceptConfig` / `FditConceptStats`) Rust/FFI layout lock-down.
//!
//! Zero GPU, zero `libferrite_dit.so` runtime load: everything here is pure-Rust
//! layout math (`std::mem`) and deterministic CPU defaults. No `MaybeUninit`,
//! no `transmute`, no C ABI calls — exact `size_of` / `align_of` / `offset_of!`
//! assertions mirroring `cuda/include/fdit_optical_latents.h`.

use ferrite_studio_core::ffi::{
    DynamicEngine, FDIT_CONCEPT_MAX_CONCEPTS, FDIT_CONCEPT_MAX_DETACHED_TOK,
    FDIT_CONCEPT_MODE_DETACHED, FDIT_CONCEPT_MODE_PROMPT_SPANS, FDIT_CONCEPT_NORM_MEAN,
    FDIT_CONCEPT_NORM_MINMAX, FDIT_CONCEPT_NORM_RAW_SUM, FditConceptConfig, FditConceptStats,
    FditDecFlowConfig, FditFcEditConfig, FditHalo3DConfig, FditHelmlabGradeConfig,
    FditOtToneCurveConfig, FditPoreGraftConfig,
};

// ---------------------------------------------------------------------------
// 1. Constants mirror the header `#define`s exactly.
// ---------------------------------------------------------------------------

#[test]
fn w2d_concept_constants() {
    assert_eq!(FDIT_CONCEPT_MAX_CONCEPTS, 16);
    assert_eq!(FDIT_CONCEPT_MODE_PROMPT_SPANS, 0);
    assert_eq!(FDIT_CONCEPT_MODE_DETACHED, 1);
    assert_eq!(FDIT_CONCEPT_MAX_DETACHED_TOK, 64);
    assert_eq!(FDIT_CONCEPT_NORM_MEAN, 0);
    assert_eq!(FDIT_CONCEPT_NORM_RAW_SUM, 1);
    assert_eq!(FDIT_CONCEPT_NORM_MINMAX, 2);
}

// ---------------------------------------------------------------------------
// 2. #[repr(C)] layout contract for FditConceptConfig (pointer-free: LP64 == LLP64).
// ---------------------------------------------------------------------------

#[test]
fn w2d_concept_config_layout() {
    assert_eq!(std::mem::size_of::<FditConceptConfig>(), 168);
    assert_eq!(std::mem::align_of::<FditConceptConfig>(), 8);

    assert_eq!(std::mem::offset_of!(FditConceptConfig, mode), 0);
    assert_eq!(std::mem::offset_of!(FditConceptConfig, num_concepts), 4);
    assert_eq!(std::mem::offset_of!(FditConceptConfig, span_starts), 8);
    assert_eq!(std::mem::offset_of!(FditConceptConfig, span_ends), 72);
    assert_eq!(std::mem::offset_of!(FditConceptConfig, layer_mask), 136);
    assert_eq!(std::mem::offset_of!(FditConceptConfig, t_min), 144);
    assert_eq!(std::mem::offset_of!(FditConceptConfig, t_max), 148);
    assert_eq!(std::mem::offset_of!(FditConceptConfig, temperature), 152);
    assert_eq!(std::mem::offset_of!(FditConceptConfig, step_weight), 156);
    assert_eq!(std::mem::offset_of!(FditConceptConfig, cosine_sim), 160);
}

// ---------------------------------------------------------------------------
// 3. #[repr(C)] layout contract for FditConceptStats (`usize`-bearing: LP64-guarded).
// ---------------------------------------------------------------------------

#[cfg(target_pointer_width = "64")]
#[test]
fn w2d_concept_stats_layout() {
    assert_eq!(std::mem::size_of::<FditConceptStats>(), 48);
    assert_eq!(std::mem::align_of::<FditConceptStats>(), 8);

    assert_eq!(std::mem::offset_of!(FditConceptStats, enabled), 0);
    assert_eq!(std::mem::offset_of!(FditConceptStats, mode), 4);
    assert_eq!(std::mem::offset_of!(FditConceptStats, num_concepts), 8);
    assert_eq!(std::mem::offset_of!(FditConceptStats, lat_h), 12);
    assert_eq!(std::mem::offset_of!(FditConceptStats, lat_w), 16);
    assert_eq!(std::mem::offset_of!(FditConceptStats, accum_steps), 20);
    assert_eq!(std::mem::offset_of!(FditConceptStats, accum_taps), 24);
    assert_eq!(std::mem::offset_of!(FditConceptStats, total_weight), 28);
    assert_eq!(std::mem::offset_of!(FditConceptStats, effective_mask), 32);
    assert_eq!(std::mem::offset_of!(FditConceptStats, extra_vram_bytes), 40);
}

// ---------------------------------------------------------------------------
// 4. `default_cpu()` mirrors `fdit_concept_default_config` exactly.
// ---------------------------------------------------------------------------

#[test]
fn w2d_concept_default_cpu() {
    let cfg = FditConceptConfig::default_cpu();
    assert_eq!(cfg.mode, FDIT_CONCEPT_MODE_PROMPT_SPANS);
    assert_eq!(cfg.num_concepts, 0);
    assert_eq!(cfg.span_starts, [0; FDIT_CONCEPT_MAX_CONCEPTS as usize]);
    assert_eq!(cfg.span_ends, [0; FDIT_CONCEPT_MAX_CONCEPTS as usize]);
    assert_eq!(cfg.layer_mask, 0);
    assert_eq!(cfg.t_min, 0.0);
    assert_eq!(cfg.t_max, 0.95);
    assert_eq!(cfg.temperature, 0.07);
    assert_eq!(cfg.step_weight, 1.0);
    assert_eq!(cfg.cosine_sim, 1);

    // Derived `Default` stays zeroed (distinct from the calibrated CPU mirror).
    let zeroed = FditConceptConfig::default();
    assert_eq!(zeroed.mode, 0);
    assert_eq!(zeroed.t_max, 0.0);
    assert_eq!(zeroed.temperature, 0.0);
    assert_eq!(zeroed.cosine_sim, 0);

    let stats = FditConceptStats::default();
    assert_eq!(stats.enabled, 0);
    assert_eq!(stats.extra_vram_bytes, 0);
}

// ---------------------------------------------------------------------------
// 5. Optional capability wiring: offline engine exposes no ConceptAttention symbols.
// ---------------------------------------------------------------------------

#[test]
fn w2d_concept_attn_offline_probe() {
    let eng = DynamicEngine::offline("w2d layout test");
    assert!(eng.concept_attn().is_none());
}

// ---------------------------------------------------------------------------
// 6. Wave FD-W13: `FditFcEditConfig` (fdit_samplers.h) layout lock-down.
//    Pure-C11 config: 8 fields, sizeof = 32 B, alignof = 4 B.
// ---------------------------------------------------------------------------

#[test]
fn w2d_fcedit_config_layout() {
    assert_eq!(std::mem::size_of::<FditFcEditConfig>(), 32);
    assert_eq!(std::mem::align_of::<FditFcEditConfig>(), 4);

    assert_eq!(std::mem::offset_of!(FditFcEditConfig, alpha), 0);
    assert_eq!(std::mem::offset_of!(FditFcEditConfig, beta), 4);
    assert_eq!(std::mem::offset_of!(FditFcEditConfig, n0), 8);
    assert_eq!(std::mem::offset_of!(FditFcEditConfig, tau), 12);
    assert_eq!(std::mem::offset_of!(FditFcEditConfig, nu), 16);
    assert_eq!(std::mem::offset_of!(FditFcEditConfig, eps), 20);
    assert_eq!(std::mem::offset_of!(FditFcEditConfig, enable_sgd), 24);
    assert_eq!(std::mem::offset_of!(FditFcEditConfig, reserved), 28);

    // CPU defaults mirror fdit_fcedit_default_config paper values exactly.
    let cfg = FditFcEditConfig::default();
    assert_eq!(cfg.alpha, 0.25);
    assert_eq!(cfg.beta, 2.0);
    assert_eq!(cfg.n0, 0.05);
    assert_eq!(cfg.tau, 2.0);
    assert_eq!(cfg.nu, 1.0);
    assert_eq!(cfg.eps, 1e-6);
    assert_eq!(cfg.enable_sgd, 1);
    assert_eq!(cfg.reserved, 0);
}

// ---------------------------------------------------------------------------
// 7. Wave FD-W14a: `FditDecFlowConfig` (fdit_samplers.h) layout lock-down.
//    Pure-C11 config: 8 fields, sizeof = 32 B, alignof = 4 B.
// ---------------------------------------------------------------------------

#[test]
fn w2d_decflow_config_layout() {
    assert_eq!(std::mem::size_of::<FditDecFlowConfig>(), 32);
    assert_eq!(std::mem::align_of::<FditDecFlowConfig>(), 4);

    assert_eq!(std::mem::offset_of!(FditDecFlowConfig, q_lo), 0);
    assert_eq!(std::mem::offset_of!(FditDecFlowConfig, q_hi), 4);
    assert_eq!(std::mem::offset_of!(FditDecFlowConfig, tau), 8);
    assert_eq!(std::mem::offset_of!(FditDecFlowConfig, sharpness), 12);
    assert_eq!(std::mem::offset_of!(FditDecFlowConfig, lambda_bg), 16);
    assert_eq!(std::mem::offset_of!(FditDecFlowConfig, blur_radius), 20);
    assert_eq!(std::mem::offset_of!(FditDecFlowConfig, eps), 24);
    assert_eq!(std::mem::offset_of!(FditDecFlowConfig, reserved), 28);

    // CPU defaults mirror fdit_decflow_default_config paper values exactly.
    let cfg = FditDecFlowConfig::default();
    assert_eq!(cfg.q_lo, 0.10);
    assert_eq!(cfg.q_hi, 0.90);
    assert_eq!(cfg.tau, 0.50);
    assert_eq!(cfg.sharpness, 0.10);
    assert_eq!(cfg.lambda_bg, 0.0);
    assert_eq!(cfg.blur_radius, 1);
    assert_eq!(cfg.eps, 1e-6);
    assert_eq!(cfg.reserved, 0);
}

// ---------------------------------------------------------------------------
// 8. Wave FD-W13b: `FditOtToneCurveConfig` (fdit_optical_v4.h) layout lock-down.
//    Pure-C11 config: 8 fields, sizeof = 32 B, alignof = 4 B.
// ---------------------------------------------------------------------------

#[test]
fn w2d_ot_tone_curve_config_layout() {
    assert_eq!(std::mem::size_of::<FditOtToneCurveConfig>(), 32);
    assert_eq!(std::mem::align_of::<FditOtToneCurveConfig>(), 4);

    assert_eq!(std::mem::offset_of!(FditOtToneCurveConfig, num_knots), 0);
    assert_eq!(std::mem::offset_of!(FditOtToneCurveConfig, eps_density), 4);
    assert_eq!(std::mem::offset_of!(FditOtToneCurveConfig, eps_ratio), 8);
    assert_eq!(
        std::mem::offset_of!(FditOtToneCurveConfig, residual_bound),
        12
    );
    assert_eq!(std::mem::offset_of!(FditOtToneCurveConfig, interp_mode), 16);
    assert_eq!(std::mem::offset_of!(FditOtToneCurveConfig, color_mode), 20);
    assert_eq!(
        std::mem::offset_of!(FditOtToneCurveConfig, input_is_linear),
        24
    );
    assert_eq!(std::mem::offset_of!(FditOtToneCurveConfig, strength), 28);

    // CPU defaults mirror fdit_ot_tone_curve_default_config exactly.
    let cfg = FditOtToneCurveConfig::default();
    assert_eq!(cfg.num_knots, 16);
    assert_eq!(cfg.eps_density, 1e-3);
    assert_eq!(cfg.eps_ratio, 1e-4);
    assert_eq!(cfg.residual_bound, 0.15);
    assert_eq!(cfg.interp_mode, 1);
    assert_eq!(cfg.color_mode, 0);
    assert_eq!(cfg.input_is_linear, 0);
    assert_eq!(cfg.strength, 1.0);
}

// ---------------------------------------------------------------------------
// 9. Wave FD-W14c: `FditHelmlabGradeConfig` (fdit_helmlab.h) layout lock-down.
//    Pure-C11 config: 8 fields, sizeof = 32 B, alignof = 4 B.
// ---------------------------------------------------------------------------

#[test]
fn w2d_helmlab_grade_config_layout() {
    assert_eq!(std::mem::size_of::<FditHelmlabGradeConfig>(), 32);
    assert_eq!(std::mem::align_of::<FditHelmlabGradeConfig>(), 4);

    assert_eq!(
        std::mem::offset_of!(FditHelmlabGradeConfig, lightness_shift),
        0
    );
    assert_eq!(std::mem::offset_of!(FditHelmlabGradeConfig, contrast), 4);
    assert_eq!(
        std::mem::offset_of!(FditHelmlabGradeConfig, chroma_scale),
        8
    );
    assert_eq!(
        std::mem::offset_of!(FditHelmlabGradeConfig, hue_rotate_deg),
        12
    );
    assert_eq!(
        std::mem::offset_of!(FditHelmlabGradeConfig, shadow_lift),
        16
    );
    assert_eq!(
        std::mem::offset_of!(FditHelmlabGradeConfig, highlight_roll),
        20
    );
    assert_eq!(
        std::mem::offset_of!(FditHelmlabGradeConfig, input_is_linear),
        24
    );
    assert_eq!(std::mem::offset_of!(FditHelmlabGradeConfig, strength), 28);

    // CPU defaults mirror fdit_helmlab_grade_default_config exactly.
    let cfg = FditHelmlabGradeConfig::default();
    assert_eq!(cfg.lightness_shift, 0.0);
    assert_eq!(cfg.contrast, 1.0);
    assert_eq!(cfg.chroma_scale, 1.0);
    assert_eq!(cfg.hue_rotate_deg, 0.0);
    assert_eq!(cfg.shadow_lift, 0.0);
    assert_eq!(cfg.highlight_roll, 0.0);
    assert_eq!(cfg.input_is_linear, 0);
    assert_eq!(cfg.strength, 1.0);
}

// ---------------------------------------------------------------------------
// 10. Wave FD-W15b: `FditPoreGraftConfig` (fdit_pore_graft.h) layout lock-down.
//     Pure-C11 config: 8 fields, sizeof = 32 B, alignof = 4 B.
// ---------------------------------------------------------------------------

#[test]
fn w2d_pore_graft_config_layout() {
    assert_eq!(std::mem::size_of::<FditPoreGraftConfig>(), 32);
    assert_eq!(std::mem::align_of::<FditPoreGraftConfig>(), 4);

    assert_eq!(std::mem::offset_of!(FditPoreGraftConfig, sigma_pore), 0);
    assert_eq!(std::mem::offset_of!(FditPoreGraftConfig, pore_strength), 4);
    assert_eq!(std::mem::offset_of!(FditPoreGraftConfig, defect_thresh), 8);
    assert_eq!(std::mem::offset_of!(FditPoreGraftConfig, meso_boost), 12);
    assert_eq!(std::mem::offset_of!(FditPoreGraftConfig, bandpass_gate), 16);
    assert_eq!(
        std::mem::offset_of!(FditPoreGraftConfig, input_is_linear),
        20
    );
    assert_eq!(std::mem::offset_of!(FditPoreGraftConfig, b1_lo_mult), 24);
    assert_eq!(std::mem::offset_of!(FditPoreGraftConfig, b1_hi_mult), 28);

    // CPU defaults mirror fdit_pore_graft_default_config exactly.
    let cfg = FditPoreGraftConfig::default();
    assert_eq!(cfg.sigma_pore, 1.8);
    assert_eq!(cfg.pore_strength, 0.85);
    assert_eq!(cfg.defect_thresh, 0.045);
    assert_eq!(cfg.meso_boost, 1.35);
    assert_eq!(cfg.bandpass_gate, 1);
    assert_eq!(cfg.input_is_linear, 0);
    assert_eq!(cfg.b1_lo_mult, 0.56);
    assert_eq!(cfg.b1_hi_mult, 7.8);
}

// ---------------------------------------------------------------------------
// Wave FD-W16a: `FditHalo3DConfig` (fdit_halo_3d.h) layout lock-down.
// Pure-C11 config: 25 fields, sizeof = 132 B, alignof = 4 B.
// ---------------------------------------------------------------------------

#[test]
fn w2d_halo_3d_config_layout() {
    assert_eq!(std::mem::size_of::<FditHalo3DConfig>(), 132);
    assert_eq!(std::mem::align_of::<FditHalo3DConfig>(), 4);

    assert_eq!(std::mem::offset_of!(FditHalo3DConfig, cx), 0);
    assert_eq!(std::mem::offset_of!(FditHalo3DConfig, cy), 4);
    assert_eq!(std::mem::offset_of!(FditHalo3DConfig, rx), 8);
    assert_eq!(std::mem::offset_of!(FditHalo3DConfig, ry), 12);
    assert_eq!(std::mem::offset_of!(FditHalo3DConfig, tilt_deg), 16);
    assert_eq!(std::mem::offset_of!(FditHalo3DConfig, core_sigma), 20);
    assert_eq!(std::mem::offset_of!(FditHalo3DConfig, core_rgb), 24);
    assert_eq!(std::mem::offset_of!(FditHalo3DConfig, inner_rgb), 36);
    assert_eq!(std::mem::offset_of!(FditHalo3DConfig, outer_rgb), 48);
    assert_eq!(std::mem::offset_of!(FditHalo3DConfig, inner_sigma_mult), 60);
    assert_eq!(std::mem::offset_of!(FditHalo3DConfig, outer_sigma_mult), 64);
    assert_eq!(std::mem::offset_of!(FditHalo3DConfig, inner_weight), 68);
    assert_eq!(std::mem::offset_of!(FditHalo3DConfig, outer_weight), 72);
    assert_eq!(
        std::mem::offset_of!(FditHalo3DConfig, thickness_front_ratio),
        76
    );
    assert_eq!(
        std::mem::offset_of!(FditHalo3DConfig, thickness_back_ratio),
        80
    );
    assert_eq!(std::mem::offset_of!(FditHalo3DConfig, bounce_strength), 84);
    assert_eq!(std::mem::offset_of!(FditHalo3DConfig, bounce_rgb), 88);
    assert_eq!(std::mem::offset_of!(FditHalo3DConfig, intensity), 100);
    assert_eq!(std::mem::offset_of!(FditHalo3DConfig, hdr_knee), 104);
    assert_eq!(std::mem::offset_of!(FditHalo3DConfig, light_wrap), 108);
    assert_eq!(std::mem::offset_of!(FditHalo3DConfig, depth_margin), 112);
    assert_eq!(std::mem::offset_of!(FditHalo3DConfig, halo_depth_tilt), 116);
    assert_eq!(std::mem::offset_of!(FditHalo3DConfig, head_depth), 120);
    assert_eq!(std::mem::offset_of!(FditHalo3DConfig, has_head_depth), 124);
    assert_eq!(std::mem::offset_of!(FditHalo3DConfig, input_is_linear), 128);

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
