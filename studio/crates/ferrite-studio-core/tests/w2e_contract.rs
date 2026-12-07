//! W2-E (`FM-32`) Rust/FFI/Recipe contract lock-down.
//!
//! Zero GPU, zero `libferrite_dit.so` runtime load: everything here is pure-Rust
//! layout math (`std::mem`), deterministic CPU preset mirrors, serde round-trips,
//! and fail-closed recipe validation.

use ferrite_studio_core::StudioService;
use ferrite_studio_core::ffi::{
    DynamicEngine, FDIT_OPT_PRESET_V3_FAST, FDIT_OPT_PRESET_V41_LEGACY,
    FDIT_OPT_PRESET_V42_BALANCED, FDIT_OPT_PRESET_V42_LEICA_POP, FditAlphaDecoderInfo,
    FditAlphaVaeTaps, FditEditComposeConfig, FditEditRoi, FditEditSeamMetrics, FditFaceRoi,
    FditForegroundMlConfig, FditOpticalRubric, FditOpticalV4Config, FditSamplerConfig,
    FditSamplerStepPlan, FditSchedParams, FditSeedvr2OptConfig, FditVaeDespikeConfig,
};
use ferrite_studio_core::recipe::{
    FerriteRecipe, GuidanceMode, MINIMAX_H3_MIN_PIXELS, OpticalPreset, OutpaintPadMode,
    SamplerKind, SchedulerKind,
};

// ---------------------------------------------------------------------------
// 1. #[repr(C)] layout contract for all 14 W2-E structs.
// ---------------------------------------------------------------------------

#[test]
fn w2e_repr_c_sizes_and_aligns() {
    // Pointer-free structs: identical layout on any target width.
    assert_eq!(std::mem::size_of::<FditVaeDespikeConfig>(), 52);
    assert_eq!(std::mem::align_of::<FditVaeDespikeConfig>(), 4);
    assert_eq!(std::mem::size_of::<FditSeedvr2OptConfig>(), 24);
    assert_eq!(std::mem::align_of::<FditSeedvr2OptConfig>(), 4);
    assert_eq!(std::mem::size_of::<FditFaceRoi>(), 24);
    assert_eq!(std::mem::align_of::<FditFaceRoi>(), 4);
    assert_eq!(std::mem::size_of::<FditOpticalRubric>(), 112);
    assert_eq!(std::mem::align_of::<FditOpticalRubric>(), 8);
    assert_eq!(std::mem::size_of::<FditSchedParams>(), 136);
    assert_eq!(std::mem::align_of::<FditSchedParams>(), 8);
    assert_eq!(std::mem::size_of::<FditSamplerConfig>(), 48);
    assert_eq!(std::mem::align_of::<FditSamplerConfig>(), 8);
    assert_eq!(std::mem::size_of::<FditSamplerStepPlan>(), 88);
    assert_eq!(std::mem::align_of::<FditSamplerStepPlan>(), 8);
    assert_eq!(std::mem::size_of::<FditEditRoi>(), 52);
    assert_eq!(std::mem::align_of::<FditEditRoi>(), 4);
    assert_eq!(std::mem::size_of::<FditEditComposeConfig>(), 96);
    assert_eq!(std::mem::align_of::<FditEditComposeConfig>(), 4);
    assert_eq!(std::mem::size_of::<FditEditSeamMetrics>(), 56);
    assert_eq!(std::mem::align_of::<FditEditSeamMetrics>(), 8);
    assert_eq!(std::mem::size_of::<FditForegroundMlConfig>(), 32);
    assert_eq!(std::mem::align_of::<FditForegroundMlConfig>(), 4);

    // Pointer/`usize`-bearing structs: LP64-only sizes (guarded per contract).
    #[cfg(target_pointer_width = "64")]
    {
        assert_eq!(std::mem::size_of::<FditOpticalV4Config>(), 304);
        assert_eq!(std::mem::align_of::<FditOpticalV4Config>(), 8);
        assert_eq!(std::mem::size_of::<FditAlphaDecoderInfo>(), 96);
        assert_eq!(std::mem::align_of::<FditAlphaDecoderInfo>(), 8);
        assert_eq!(std::mem::size_of::<FditAlphaVaeTaps>(), 128);
        assert_eq!(std::mem::align_of::<FditAlphaVaeTaps>(), 8);

        // Key field offsets (LP64).
        assert_eq!(std::mem::offset_of!(FditOpticalV4Config, face_rois), 168);
        assert_eq!(std::mem::offset_of!(FditOpticalV4Config, enable_3dpop), 272);
        assert_eq!(
            std::mem::offset_of!(FditOpticalV4Config, pop_skin_mult),
            296
        );
        assert_eq!(std::mem::offset_of!(FditAlphaVaeTaps, taps_are_device), 120);
    }
}

// ---------------------------------------------------------------------------
// 2. `from_preset_cpu` deterministic preset invariants.
// ---------------------------------------------------------------------------

#[test]
fn w2e_optical_v4_preset_invariants() {
    let legacy = FditOpticalV4Config::from_preset_cpu(FDIT_OPT_PRESET_V41_LEGACY);
    assert_eq!(legacy.enable_3dpop, 0);
    assert_eq!(legacy.pop_strength, 0.0);

    for preset in [
        FDIT_OPT_PRESET_V3_FAST,
        FDIT_OPT_PRESET_V42_BALANCED,
        FDIT_OPT_PRESET_V42_LEICA_POP,
    ] {
        let cfg = FditOpticalV4Config::from_preset_cpu(preset);
        assert_eq!(cfg.enable_3dpop, 1, "preset {preset} enables 3D-Pop");
        assert_eq!(
            cfg.pop_strength, 1.0,
            "preset {preset} default pop strength"
        );
        // Shared non-default mirrors across all three presets.
        assert_eq!(cfg.guided_radius, 3);
        assert_eq!(cfg.guided_eps, 0.0018);
        assert_eq!(cfg.pop_skin_mult, 0.25);
    }

    // Leica Pop tuning differs from Balanced.
    let leica = FditOpticalV4Config::from_preset_cpu(FDIT_OPT_PRESET_V42_LEICA_POP);
    let balanced = FditOpticalV4Config::from_preset_cpu(FDIT_OPT_PRESET_V42_BALANCED);
    assert_eq!(leica.pop_k_b3, 0.4719);
    assert_eq!(leica.pop_k_b4, 0.1239);
    assert_ne!(leica.pop_k_b3, balanced.pop_k_b3);

    // V3 Fast uses the boosted RL sigma; others keep 0.45.
    let v3 = FditOpticalV4Config::from_preset_cpu(FDIT_OPT_PRESET_V3_FAST);
    assert_eq!(v3.rl_sigma, 0.58);
    assert_eq!(balanced.rl_sigma, 0.45);

    // Default() mirrors the Balanced preset.
    let default = FditOpticalV4Config::default();
    assert_eq!(default.enable_3dpop, balanced.enable_3dpop);
    assert_eq!(default.pop_strength, balanced.pop_strength);
    assert_eq!(default.pop_k_b3, balanced.pop_k_b3);
}

// ---------------------------------------------------------------------------
// 3. Backwards-compatible `.ferrite.json` deserialization + round-trip.
// ---------------------------------------------------------------------------

#[test]
fn w2e_legacy_recipe_deserializes_to_defaults_and_round_trips() {
    // Legacy minimal JSON: every W2-E field omitted entirely.
    let legacy_json = r#"{
        "schema_version": 1,
        "model": "flux2-dev",
        "quant": "w4a8",
        "prompt": "a cinematic portrait",
        "seed": 42,
        "width": 1024,
        "height": 1024,
        "steps": 20,
        "denoise": 1.0
    }"#;

    let recipe = FerriteRecipe::from_json_str(legacy_json).expect("legacy JSON must validate");
    // W2-E defaults materialize cleanly.
    assert_eq!(recipe.pop_strength, 1.0);
    assert_eq!(recipe.advanced.sampler, SamplerKind::Euler);
    assert_eq!(recipe.advanced.scheduler, SchedulerKind::Flux2);
    assert_eq!(recipe.advanced.guidance, GuidanceMode::Standard);
    assert_eq!(recipe.advanced.noise_color_strength, 0.0);
    assert_eq!(recipe.advanced.matting.guided_radius, 10);
    assert_eq!(recipe.advanced.matting.guided_eps, 0.0004);
    assert_eq!(recipe.optical_preset, OpticalPreset::V42Balanced);
    assert_eq!(recipe.advanced.outpaint_pad, OutpaintPadMode::Gray808080);

    // Round-trip: serialize -> deserialize is identity, and enum strings are snake_case.
    let mut full = FerriteRecipe::default();
    full.advanced.sampler = SamplerKind::Dpmpp2m;
    full.advanced.scheduler = SchedulerKind::Beta57;
    full.optical_preset = OpticalPreset::V42LeicaPop;
    full.advanced.outpaint_pad = OutpaintPadMode::Gray808080;
    let json = full
        .to_json_pretty()
        .expect("default recipe must serialize");
    assert!(json.contains("\"dpmpp_2m\""), "sampler snake_case in JSON");
    assert!(json.contains("\"beta57\""), "scheduler snake_case in JSON");
    assert!(
        json.contains("\"v42_leica_pop\""),
        "optical preset snake_case in JSON"
    );
    assert!(
        json.contains("\"gray_808080\""),
        "outpaint pad snake_case in JSON"
    );
    let reparsed: FerriteRecipe = serde_json::from_str(&json).expect("round-trip parse");
    assert_eq!(reparsed, full);
}

// ---------------------------------------------------------------------------
// 4. Fail-closed validation for W2-E numeric ranges.
// ---------------------------------------------------------------------------

#[test]
fn w2e_validation_rejects_nan_inf_and_out_of_range() {
    // pop_strength: [0.0, 1.5]
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.1, 1.6] {
        let r = FerriteRecipe {
            pop_strength: bad,
            ..Default::default()
        };
        assert!(r.validate().is_err(), "pop_strength {bad} must be rejected");
    }
    let ok = FerriteRecipe {
        pop_strength: 1.5,
        ..Default::default()
    };
    assert!(ok.validate().is_ok(), "pop_strength boundary 1.5 accepted");

    // noise_color_strength: [0.0, 0.20]
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.01, 0.25] {
        let mut r = FerriteRecipe::default();
        r.advanced.noise_color_strength = bad;
        assert!(
            r.validate().is_err(),
            "noise_color_strength {bad} must be rejected"
        );
    }
    let mut ok = FerriteRecipe::default();
    ok.advanced.noise_color_strength = 0.20;
    assert!(
        ok.validate().is_ok(),
        "noise_color_strength boundary 0.20 accepted"
    );

    // guided_radius: [1, 64]
    for bad in [0u32, 65] {
        let mut r = FerriteRecipe::default();
        r.advanced.matting.guided_radius = bad;
        assert!(
            r.validate().is_err(),
            "guided_radius {bad} must be rejected"
        );
    }
    let mut ok = FerriteRecipe::default();
    ok.advanced.matting.guided_radius = 64;
    assert!(ok.validate().is_ok(), "guided_radius boundary 64 accepted");

    // guided_eps: (0.0, 1.0], exact 0.0 rejected.
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.5, 1.5] {
        let mut r = FerriteRecipe::default();
        r.advanced.matting.guided_eps = bad;
        assert!(r.validate().is_err(), "guided_eps {bad} must be rejected");
    }
    let mut ok = FerriteRecipe::default();
    ok.advanced.matting.guided_eps = 1.0;
    assert!(ok.validate().is_ok(), "guided_eps boundary 1.0 accepted");
}

// ---------------------------------------------------------------------------
// 5. Distilled `steps <= 4` normalization + MiniMax H3 catalog entry.
// ---------------------------------------------------------------------------

#[test]
fn w2e_distilled_normalization_and_minimax_h3_catalog() {
    // T <= 4 distilled runs: RES-2S -> Euler, non-standard guidance -> Standard.
    for steps in [1u32, 2, 3, 4] {
        let mut r = FerriteRecipe {
            steps,
            ..FerriteRecipe::default()
        };
        r.advanced.sampler = SamplerKind::Res2s;
        for guidance in [
            GuidanceMode::CfgZeroStar,
            GuidanceMode::Apg,
            GuidanceMode::Fresca,
        ] {
            r.advanced.guidance = guidance;
            assert_eq!(r.effective_sampler(), SamplerKind::Euler);
            assert_eq!(r.effective_guidance(), GuidanceMode::Standard);
        }
    }
    // T = 5 keeps the requested sampler/guidance untouched.
    let mut r = FerriteRecipe {
        steps: 5,
        ..FerriteRecipe::default()
    };
    r.advanced.sampler = SamplerKind::Res2s;
    r.advanced.guidance = GuidanceMode::Apg;
    assert_eq!(r.effective_sampler(), SamplerKind::Res2s);
    assert_eq!(r.effective_guidance(), GuidanceMode::Apg);

    // MiniMax H3 catalog entry (offline engine: no .so probe, no GPU).
    let service = StudioService::with_engine(DynamicEngine::offline("w2e-contract-test"));
    let h3 = service
        .list_models()
        .into_iter()
        .find(|m| m.id == "minimax-h3")
        .expect("minimax-h3 catalog entry");
    assert_eq!(h3.default_width, 2048);
    assert_eq!(h3.default_height, 2048);
    assert_eq!(h3.min_recommended_px, Some(4_194_304));
    assert_eq!(h3.min_recommended_px, Some(MINIMAX_H3_MIN_PIXELS));
}
