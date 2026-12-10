//! Pure-CPU integration tests for `ferrite_studio_core::recipe` + headless `StudioService`.
//!
//! Zero GPU / DLL calls: every engine handle is constructed with `DynamicEngine::offline`,
//! and every assertion targets REAL public APIs (no local re-implementations).

#![deny(clippy::all)]

use std::path::PathBuf;

use ferrite_studio_core::ffi::{DynamicEngine, EngineMode};
use ferrite_studio_core::recipe::{
    BeautyPreset, DroppedFileKind, EditBlendMode, EditTaskMode, FerriteRecipe, FilmStock,
    GuidanceMode, LoraEntry, MINIMAX_H3_MIN_PIXELS, NoiseColorMode, OpticalPreset, OutpaintPadMode,
    RECIPE_SCHEMA_VERSION, RecipeError, RefEntry, RefKind, SamplerKind, SchedulerKind, StudioMode,
    VramMode, classify_dropped_file, default_pop_strength, portable_file_name,
};
use ferrite_studio_core::{STUDIO_VERSION, StudioService};

fn offline_service() -> StudioService {
    StudioService::with_engine(DynamicEngine::offline("recipe_server_edges test"))
}

fn temp_path(tag: &str) -> PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!(
        "fdit_recipe_edges_{tag}_{}.json",
        std::process::id()
    ));
    p
}

// ---- 1. FerriteRecipe defaults & serde ----

#[test]
fn recipe_defaults_match_documented_values() {
    let r = FerriteRecipe::default();
    assert_eq!(r.schema_version, RECIPE_SCHEMA_VERSION);
    assert_eq!(r.schema_version, 1);
    assert_eq!(r.model, "klein-4b");
    assert_eq!(r.quant, "nvfp4");
    assert!(r.loras.is_empty());
    assert!(r.prompt.is_empty());
    assert!(r.negative_prompt.is_empty());
    assert_eq!(r.seed, 42_071);
    assert_eq!((r.width, r.height), (1024, 1024));
    assert_eq!(r.steps, 4);
    assert_eq!(r.denoise, 1.0);
    assert_eq!(r.mode, StudioMode::Create);
    assert!(r.refs.is_empty());
    assert_eq!(
        (
            r.sliders.texture,
            r.sliders.atmosphere,
            r.sliders.film_grade
        ),
        (35.0, 30.0, 35.0)
    );
    assert_eq!(r.film_stock, FilmStock::AgxNeutral);
    assert_eq!(r.beauty_preset, BeautyPreset::EditorialBeauty);
    assert_eq!(r.optical_preset, OpticalPreset::V42Balanced);
    assert_eq!(r.pop_strength, default_pop_strength());
    assert_eq!(r.pop_strength, 1.0);
    assert_eq!(r.lut_cube, None);
    assert_eq!(r.advanced.detail_daemon, -0.025);
    assert_eq!(r.advanced.untwist, 0.0);
    assert_eq!(r.advanced.matting.guided_radius, 10);
    assert_eq!(r.advanced.matting.guided_eps, 0.0004);
    assert!(r.validate().is_ok(), "default recipe must validate");
}

#[test]
fn recipe_json_round_trip_preserves_everything() {
    let mut r = FerriteRecipe {
        model: "minimax-h3".into(),
        width: 2048,
        height: 2048,
        steps: 6,
        prompt: "a cat with 'quotes' and \u{1b}[esc".into(),
        optical_preset: OpticalPreset::V42LeicaPop,
        pop_strength: 1.4,
        lut_cube: Some("/lut/kodak_23.cube".into()),
        ..Default::default()
    };
    r.loras.push(LoraEntry {
        path: "/m/lora_a.safetensors".into(),
        name: "lora_a".into(),
        strength: 0.85,
        folded: true,
    });
    r.refs.push(RefEntry {
        path: r"C:\Thư mục\ảnh.png".into(),
        name: "ảnh".into(),
        kind: RefKind::Image,
        weight: 1.25,
    });

    let pretty = r.to_json_pretty().expect("pretty JSON of valid recipe");
    let back = FerriteRecipe::from_json_str(&pretty).expect("parse validated recipe");
    assert_eq!(back, r);

    // Compact serde round-trip through serde_json directly.
    let compact = serde_json::to_string(&r).expect("serialize");
    let parsed: FerriteRecipe = serde_json::from_str(&compact).expect("deserialize");
    assert_eq!(parsed, r);
}

#[test]
fn recipe_file_save_load_round_trip() {
    let path = temp_path("round_trip");
    let r = FerriteRecipe::default();
    r.save_to_file(&path).expect("save recipe");
    let loaded = FerriteRecipe::load_from_file(&path).expect("load recipe");
    assert_eq!(loaded, r);
    std::fs::remove_file(&path).ok();
}

// ---- 2. Validation errors ----

#[test]
fn validation_rejects_bad_schema_versions() {
    let zero = FerriteRecipe {
        schema_version: 0,
        ..Default::default()
    };
    assert!(matches!(
        zero.validate(),
        Err(RecipeError::UnsupportedVersion(0))
    ));
    let future = FerriteRecipe {
        schema_version: RECIPE_SCHEMA_VERSION + 1,
        ..Default::default()
    };
    assert!(matches!(
        future.validate(),
        Err(RecipeError::UnsupportedVersion(v)) if v == RECIPE_SCHEMA_VERSION + 1
    ));
}

#[test]
fn validation_rejects_empty_model() {
    let r = FerriteRecipe {
        model: "   ".into(),
        ..Default::default()
    };
    match r.validate() {
        Err(RecipeError::InvalidField(msg)) => assert!(msg.contains("model"), "{msg}"),
        other => panic!("expected InvalidField for empty model, got {other:?}"),
    }
}

#[test]
fn validation_dimension_bounds_and_multiples_of_16() {
    for width in [32, 16_400] {
        let r = FerriteRecipe {
            width,
            ..Default::default()
        };
        assert!(r.validate().is_err());
    }
    let r = FerriteRecipe {
        width: 1000, // not a multiple of 16
        ..Default::default()
    };
    match r.validate() {
        Err(RecipeError::InvalidField(msg)) => assert!(msg.contains("multiples of 16"), "{msg}"),
        other => panic!("expected multiple-of-16 error, got {other:?}"),
    }
    let ok = FerriteRecipe {
        width: 64,
        height: 16_384,
        ..Default::default()
    };
    assert!(
        ok.validate().is_ok(),
        "inclusive bounds [64, 16384] must pass"
    );
}

#[test]
fn validation_steps_bounds() {
    for steps in [0, 101] {
        let r = FerriteRecipe {
            steps,
            ..Default::default()
        };
        assert!(r.validate().is_err());
    }
    for steps in [1, 100] {
        let r = FerriteRecipe {
            steps,
            ..Default::default()
        };
        assert!(r.validate().is_ok());
    }
}

#[test]
fn validation_denoise_range_and_finiteness() {
    let mut r = FerriteRecipe::default();
    for bad in [-0.1_f32, 1.1, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        r.denoise = bad;
        assert!(r.validate().is_err(), "denoise {bad} must be rejected");
    }
    r.denoise = 0.0;
    assert!(r.validate().is_ok());
    r.denoise = 1.0;
    assert!(r.validate().is_ok());
}

#[test]
fn validation_slider_and_advanced_ranges() {
    let mut r = FerriteRecipe::default();

    r.sliders.texture = f32::NAN;
    assert!(r.validate().is_err(), "NaN texture rejected");
    r.sliders.texture = 35.0;

    r.advanced.untwist = f32::INFINITY;
    assert!(r.validate().is_err(), "infinite untwist rejected");
    r.advanced.untwist = 0.0;

    r.advanced.detail_daemon = f32::NAN;
    assert!(r.validate().is_err(), "NaN detail_daemon rejected");
    r.advanced.detail_daemon = -0.025;

    r.pop_strength = 1.6;
    assert!(r.validate().is_err(), "pop_strength > 1.5 rejected");
    r.pop_strength = f32::NAN;
    assert!(r.validate().is_err(), "NaN pop_strength rejected");
    r.pop_strength = default_pop_strength();

    r.advanced.noise_color_strength = 0.21;
    assert!(
        r.validate().is_err(),
        "noise_color_strength > 0.20 rejected"
    );
    r.advanced.noise_color_strength = 0.20;
    assert!(r.validate().is_ok());

    r.advanced.matting.guided_radius = 0;
    assert!(r.validate().is_err(), "guided_radius 0 rejected");
    r.advanced.matting.guided_radius = 65;
    assert!(r.validate().is_err(), "guided_radius 65 rejected");
    r.advanced.matting.guided_radius = 1;
    r.advanced.matting.guided_eps = 0.0;
    assert!(r.validate().is_err(), "guided_eps 0 rejected (exclusive)");
    r.advanced.matting.guided_eps = 1.5;
    assert!(r.validate().is_err(), "guided_eps > 1 rejected");
    r.advanced.matting.guided_eps = 1.0;
    assert!(r.validate().is_ok(), "inclusive upper bounds must pass");
}

#[test]
fn validation_lora_and_ref_weights_must_be_finite() {
    let mut r = FerriteRecipe::default();
    r.loras.push(LoraEntry {
        path: "a.safetensors".into(),
        name: "a".into(),
        strength: f32::NAN,
        folded: false,
    });
    match r.validate() {
        Err(RecipeError::InvalidField(msg)) => assert!(msg.contains("loras[0]"), "{msg}"),
        other => panic!("expected lora strength error, got {other:?}"),
    }

    let mut r2 = FerriteRecipe::default();
    r2.refs.push(RefEntry {
        path: "b.png".into(),
        name: "b".into(),
        kind: RefKind::FditKv,
        weight: f32::INFINITY,
    });
    match r2.validate() {
        Err(RecipeError::InvalidField(msg)) => assert!(msg.contains("refs[0]"), "{msg}"),
        other => panic!("expected ref weight error, got {other:?}"),
    }
}

// ---- 3. DarkroomSliders / presets / enums ----

#[test]
fn darkroom_sliders_defaults_and_normalized_clamping() {
    let d = ferrite_studio_core::recipe::DarkroomSliders::default();
    assert_eq!((d.texture, d.atmosphere, d.film_grade), (35.0, 30.0, 35.0));
    assert_eq!(d.normalized(), (0.35, 0.30, 0.35));

    let over = ferrite_studio_core::recipe::DarkroomSliders {
        texture: 150.0,
        atmosphere: -20.0,
        film_grade: 100.0,
    };
    assert_eq!(
        over.normalized(),
        (1.0, 0.0, 1.0),
        "normalized clamps to [0,1]"
    );
}

#[test]
fn enum_serde_uses_snake_case_wire_names() {
    let cases: Vec<(serde_json::Value, &str)> = vec![
        (
            serde_json::to_value(FilmStock::Vision3_500t).unwrap(),
            "vision3_500t",
        ),
        (
            serde_json::to_value(FilmStock::Provia100f).unwrap(),
            "provia100f",
        ),
        (
            serde_json::to_value(BeautyPreset::RawMacro).unwrap(),
            "raw_macro",
        ),
        (
            serde_json::to_value(OpticalPreset::V41Legacy).unwrap(),
            "v41_legacy",
        ),
        (
            serde_json::to_value(SamplerKind::Dpmpp2m).unwrap(),
            "dpmpp_2m",
        ),
        (
            serde_json::to_value(SchedulerKind::KlOptimal).unwrap(),
            "kl_optimal",
        ),
        (
            serde_json::to_value(GuidanceMode::CfgZeroStar).unwrap(),
            "cfg_zero_star",
        ),
        (serde_json::to_value(NoiseColorMode::Pink).unwrap(), "pink"),
        (
            serde_json::to_value(EditTaskMode::ObjectRemoval).unwrap(),
            "object_removal",
        ),
        (
            serde_json::to_value(EditBlendMode::Multiband).unwrap(),
            "multiband",
        ),
        (
            serde_json::to_value(OutpaintPadMode::MirrorBlur).unwrap(),
            "mirror_blur",
        ),
        (
            serde_json::to_value(StudioMode::ExpandInpaint).unwrap(),
            "expand_inpaint",
        ),
        (serde_json::to_value(VramMode::Stream).unwrap(), "stream"),
        (serde_json::to_value(RefKind::FditKv).unwrap(), "fdit_kv"),
    ];
    for (value, expected) in cases {
        assert_eq!(value.as_str().unwrap_or_default(), expected);
    }

    // Defaults of every `Default`-derived enum.
    assert_eq!(FilmStock::default(), FilmStock::AgxNeutral);
    assert_eq!(BeautyPreset::default(), BeautyPreset::EditorialBeauty);
    assert_eq!(OpticalPreset::default(), OpticalPreset::V42Balanced);
    assert_eq!(SamplerKind::default(), SamplerKind::Euler);
    assert_eq!(SchedulerKind::default(), SchedulerKind::Flux2);
    assert_eq!(GuidanceMode::default(), GuidanceMode::Standard);
    assert_eq!(NoiseColorMode::default(), NoiseColorMode::White);
    assert_eq!(EditTaskMode::default(), EditTaskMode::Outpaint);
    assert_eq!(EditBlendMode::default(), EditBlendMode::Poisson);
    assert_eq!(OutpaintPadMode::default(), OutpaintPadMode::Gray808080);
    assert_eq!(StudioMode::default(), StudioMode::Create);
    assert_eq!(VramMode::default(), VramMode::Auto);

    // Wire names round-trip back to the same variants.
    let stock: FilmStock = serde_json::from_str("\"trix400\"").unwrap();
    assert_eq!(stock, FilmStock::Trix400);
    let opt: OpticalPreset = serde_json::from_str("\"v42_leica_pop\"").unwrap();
    assert_eq!(opt, OpticalPreset::V42LeicaPop);
}

#[test]
fn film_stock_c_enum_and_label_coverage() {
    use ferrite_studio_core::ffi::{
        FDIT_STOCK_AGX_NEUTRAL, FDIT_STOCK_COUNT, FDIT_STOCK_PORTRA_400, FDIT_STOCK_PROVIA_100F,
        FDIT_STOCK_TRIX_400, FDIT_STOCK_VISION3_250D, FDIT_STOCK_VISION3_500T,
    };

    let all = [
        (FilmStock::AgxNeutral, FDIT_STOCK_AGX_NEUTRAL, "AgX Neutral"),
        (FilmStock::Portra400, FDIT_STOCK_PORTRA_400, "Portra 400"),
        (
            FilmStock::Vision3_250d,
            FDIT_STOCK_VISION3_250D,
            "Vision3 250D",
        ),
        (
            FilmStock::Vision3_500t,
            FDIT_STOCK_VISION3_500T,
            "Vision3 500T",
        ),
        (FilmStock::Provia100f, FDIT_STOCK_PROVIA_100F, "Provia 100F"),
        (FilmStock::Trix400, FDIT_STOCK_TRIX_400, "Tri-X 400"),
    ];
    assert_eq!(all.len() as i32, FDIT_STOCK_COUNT);
    for (variant, c_enum, label) in all {
        assert_eq!(variant.to_c_enum(), c_enum);
        assert_eq!(variant.label(), label);
    }
}

#[test]
fn optical_preset_labels_and_distinct_c_enums() {
    use ferrite_studio_core::ffi::{
        FDIT_OPT_PRESET_V41_LEGACY, FDIT_OPT_PRESET_V42_BALANCED, FDIT_OPT_PRESET_V42_LEICA_POP,
    };
    assert_eq!(
        OpticalPreset::V42Balanced.to_c_enum(),
        FDIT_OPT_PRESET_V42_BALANCED
    );
    assert_eq!(
        OpticalPreset::V42LeicaPop.to_c_enum(),
        FDIT_OPT_PRESET_V42_LEICA_POP
    );
    assert_eq!(
        OpticalPreset::V41Legacy.to_c_enum(),
        FDIT_OPT_PRESET_V41_LEGACY
    );
    assert_eq!(OpticalPreset::V42Balanced.label(), "V4.2 Balanced");
    assert_eq!(OpticalPreset::V42LeicaPop.label(), "V4.2 Leica Pop");
    assert_eq!(OpticalPreset::V41Legacy.label(), "V4.1 Legacy");

    let mut enums = vec![
        OpticalPreset::V42Balanced.to_c_enum(),
        OpticalPreset::V42LeicaPop.to_c_enum(),
        OpticalPreset::V41Legacy.to_c_enum(),
    ];
    enums.sort_unstable();
    enums.dedup();
    assert_eq!(enums.len(), 3, "optical preset C enums must be distinct");
}

#[test]
fn default_pop_strength_is_one_and_applies_to_recipe() {
    assert_eq!(default_pop_strength(), 1.0_f32);
    let r = FerriteRecipe::default();
    assert_eq!(r.pop_strength, default_pop_strength());
    // `pop_strength` is ignored on `v41_legacy` per docs but still validated in [0, 1.5].
    let mut legacy = r;
    legacy.optical_preset = OpticalPreset::V41Legacy;
    legacy.pop_strength = 1.5;
    assert!(legacy.validate().is_ok());
}

#[test]
fn edit_task_default_blend_modes() {
    assert_eq!(
        EditTaskMode::Outpaint.default_blend_mode(),
        EditBlendMode::Poisson
    );
    assert_eq!(
        EditTaskMode::ObjectRemoval.default_blend_mode(),
        EditBlendMode::Multiband
    );
}

// ---- 4. classify_dropped_file ----

#[test]
fn classify_images_including_uppercase_and_unicode_paths() {
    let cases = [
        ("photo.png", DroppedFileKind::ImageReference),
        ("photo.jpg", DroppedFileKind::ImageReference),
        ("photo.jpeg", DroppedFileKind::ImageReference),
        ("photo.webp", DroppedFileKind::ImageReference),
        ("photo.exr", DroppedFileKind::ImageReference),
        ("PHOTO.PNG", DroppedFileKind::ImageReference),
        ("PHOTO.JPEG", DroppedFileKind::ImageReference),
        (
            r"C:\Users\Kari\Pictures\my photo.PNG",
            DroppedFileKind::ImageReference,
        ),
        (
            r"/home/kari/Thư mục/ảnh chân dung.webp",
            DroppedFileKind::ImageReference,
        ),
    ];
    for (path, kind) in cases {
        let c = classify_dropped_file(path);
        assert_eq!(c.kind, kind, "path {path}");
        assert_eq!(c.confidence, "exact", "path {path}");
        assert_eq!(c.path, path, "original string preserved");
    }
    assert_eq!(
        classify_dropped_file(r"C:\Users\Kari\my photo.PNG").file_name,
        "my photo.PNG"
    );
    assert_eq!(classify_dropped_file("/tmp/ảnh.png").file_name, "ảnh.png");
}

#[test]
fn classify_model_and_lora_safetensors() {
    // Non-existent paths fall back to filename/path heuristics (confidence "heuristic").
    let base = classify_dropped_file("flux2_klein_4b_nvfp4.safetensors");
    assert_eq!(base.kind, DroppedFileKind::ModelCheckpoint);
    assert_eq!(base.confidence, "heuristic");

    let lora = classify_dropped_file("chân_dung_tự_nhiên_lora.safetensors");
    assert_eq!(lora.kind, DroppedFileKind::LoraAdapter);

    let in_dir = classify_dropped_file(r"D:\Models\LoRAs\phong_cách.safetensors");
    assert_eq!(in_dir.kind, DroppedFileKind::LoraAdapter);

    let vae = classify_dropped_file("flux2_vae.safetensors");
    assert_eq!(vae.kind, DroppedFileKind::VaeCheckpoint);

    let te = classify_dropped_file("qwen3_text_encoder.safetensors");
    assert_eq!(te.kind, DroppedFileKind::TextEncoder);

    // `.gguf` / `.fdit` are not special-cased by the classifier: they land on Unknown.
    for path in ["model.gguf", "camera.fdit"] {
        let c = classify_dropped_file(path);
        assert_eq!(c.kind, DroppedFileKind::Unknown, "path {path}");
        assert_eq!(c.confidence, "none");
    }
}

#[test]
fn classify_recipes_tokenizers_kv_and_lut() {
    let recipe = classify_dropped_file("C:\\Recipes\\wedding.ferrite.json");
    assert_eq!(recipe.kind, DroppedFileKind::Recipe);
    assert_eq!(recipe.confidence, "exact");
    assert_eq!(recipe.file_name, "wedding.ferrite.json");

    assert_eq!(
        classify_dropped_file("tokenizer.json").kind,
        DroppedFileKind::Tokenizer
    );
    assert_eq!(
        classify_dropped_file("gpt2_tokenizer.json").kind,
        DroppedFileKind::Tokenizer
    );
    assert_eq!(
        classify_dropped_file("refs/session.fditkv").kind,
        DroppedFileKind::RefKvBank
    );
    let lut = classify_dropped_file("/lut/kodak_23.cube");
    assert_eq!(lut.kind, DroppedFileKind::LutCube);
    assert_eq!(lut.confidence, "exact");
}

#[test]
fn classify_engine_libraries_unknown_and_extensionless() {
    for lib in [
        "ferrite_dit.dll",
        "libferrite_dit.so",
        "libferrite_dit.dylib",
    ] {
        let c = classify_dropped_file(lib);
        assert_eq!(c.kind, DroppedFileKind::EngineLibrary, "lib {lib}");
        assert_eq!(c.confidence, "exact");
    }
    for path in ["README", "archive.tar.gz", "notes.txt", "data.bin"] {
        let c = classify_dropped_file(path);
        assert_eq!(c.kind, DroppedFileKind::Unknown, "path {path}");
        assert_eq!(c.confidence, "none");
        assert_eq!(c.detail, "Unsupported file extension");
    }
}

#[test]
fn portable_file_name_handles_both_separators() {
    assert_eq!(portable_file_name("plain.png"), "plain.png");
    assert_eq!(portable_file_name("/home/kari/a/b.png"), "b.png");
    assert_eq!(portable_file_name(r"C:\Users\Kari\a\b.png"), "b.png");
    assert_eq!(portable_file_name("mixed/sep\\dir\\c.webp"), "c.webp");
    assert_eq!(
        portable_file_name("/tmp/dir/"),
        "dir",
        "trailing slash trimmed"
    );
    assert_eq!(portable_file_name(r"C:\dir\\"), "dir");
    assert_eq!(portable_file_name(""), "");
}

// ---- 5. MINIMAX_H3 boundary + distilled fallbacks ----

#[test]
fn minimax_h3_min_pixels_boundary() {
    assert_eq!(MINIMAX_H3_MIN_PIXELS, 2048 * 2048);
    assert_eq!(MINIMAX_H3_MIN_PIXELS, 4_194_304);

    let exact = FerriteRecipe {
        model: "minimax-h3".into(),
        width: 2048,
        height: 2048,
        ..Default::default()
    };
    assert!(
        !exact.minimax_h3_below_min_resolution(),
        "exact 4 MP is at minimum"
    );

    let below = FerriteRecipe {
        model: "minimax-h3".into(),
        width: 2032, // still a multiple of 16; 2032*2048 < 4 MP
        height: 2048,
        ..Default::default()
    };
    assert!(below.minimax_h3_below_min_resolution());

    let other = FerriteRecipe {
        model: "klein-4b".into(),
        width: 512,
        height: 512,
        ..Default::default()
    };
    assert!(
        !other.minimax_h3_below_min_resolution(),
        "other models unaffected"
    );
}

#[test]
fn distilled_four_step_fallbacks_for_sampler_and_guidance() {
    let mut r = FerriteRecipe::default();
    assert!(r.is_distilled_four_step(), "default steps=4 is distilled");

    r.advanced.sampler = SamplerKind::Res2s;
    r.advanced.guidance = GuidanceMode::Apg;
    assert_eq!(
        r.effective_sampler(),
        SamplerKind::Euler,
        "RES-2S falls back on T<=4"
    );
    assert_eq!(
        r.effective_guidance(),
        GuidanceMode::Standard,
        "APG falls back on T<=4"
    );

    r.steps = 5;
    assert!(!r.is_distilled_four_step());
    assert_eq!(r.effective_sampler(), SamplerKind::Res2s);
    assert_eq!(r.effective_guidance(), GuidanceMode::Apg);

    // Distilled-compatible variants are never rewritten.
    let mut r2 = FerriteRecipe::default();
    r2.advanced.sampler = SamplerKind::Dpmpp2m;
    r2.advanced.guidance = GuidanceMode::Fresca;
    assert_eq!(r2.effective_sampler(), SamplerKind::Dpmpp2m);
    assert_eq!(r2.effective_guidance(), GuidanceMode::Standard);
}

// ---- 6. Headless StudioService / EngineMode health & model catalog ----

#[test]
fn offline_service_health_invariants() {
    let svc = offline_service();
    let health = svc.health();
    assert_eq!(health.status, "ok");
    assert_eq!(health.version, STUDIO_VERSION);
    assert_eq!(health.engine_mode, EngineMode::Offline);
    // HealthResponse is serde-serializable without any GPU state.
    let json = serde_json::to_value(&health).expect("health serializes");
    assert_eq!(json["engine_mode"].as_str().unwrap_or_default(), "offline");
}

#[test]
fn builtin_model_catalog_invariants() {
    let svc = offline_service();
    let models = svc.list_models();
    assert_eq!(models.len(), 7, "seven built-in model presets");

    let ids: Vec<&str> = models.iter().map(|m| m.id.as_str()).collect();
    for expected in [
        "klein-4b",
        "klein-9b-kv",
        "flux3",
        "dev-32b",
        "seedvr2-7b-sharp",
        "minimax-h3",
        "qwen-image-2.1",
    ] {
        assert!(ids.contains(&expected), "missing built-in model {expected}");
    }

    let h3 = models
        .iter()
        .find(|m| m.id == "minimax-h3")
        .expect("minimax-h3");
    assert_eq!(h3.min_recommended_px, Some(MINIMAX_H3_MIN_PIXELS));
    assert_eq!((h3.default_width, h3.default_height), (2048, 2048));
    assert_eq!(h3.default_steps, 6);

    for m in &models {
        assert!(!m.registered, "built-ins start unregistered");
        assert_eq!(m.local_path, None);
        assert!(!m.label.is_empty());
        assert!(!m.default_quant.is_empty());
        assert!(m.default_width.is_multiple_of(16) && m.default_height.is_multiple_of(16));
    }

    // Catalog round-trips through serde (ModelDescriptor is a public DTO).
    let json = serde_json::to_string(&models).expect("catalog serializes");
    let back: Vec<ferrite_studio_core::ModelDescriptor> =
        serde_json::from_str(&json).expect("catalog deserializes");
    assert_eq!(back.len(), models.len());
    assert_eq!(back[0].id, models[0].id);
}

#[test]
fn register_model_path_updates_and_appends() {
    let svc = offline_service();
    let before = svc.list_models();

    let updated = svc.register_model_path("klein-4b", "/models/klein-4b.safetensors".into());
    let klein = updated
        .iter()
        .find(|m| m.id == "klein-4b")
        .expect("klein-4b");
    assert!(klein.registered);
    assert_eq!(
        klein.local_path.as_deref(),
        Some("/models/klein-4b.safetensors")
    );
    assert_eq!(
        updated.len(),
        before.len(),
        "existing id is updated in place"
    );

    let appended = svc.register_model_path("custom-dit", "/models/custom.safetensors".into());
    assert_eq!(appended.len(), before.len() + 1);
    let custom = appended
        .iter()
        .find(|m| m.id == "custom-dit")
        .expect("custom-dit");
    assert!(custom.registered);
    assert_eq!(
        custom.label, "custom.safetensors",
        "label derived from portable file name"
    );
}

#[test]
fn service_classify_files_matches_standalone_classifier() {
    let svc = offline_service();
    let paths = vec![
        "photo.PNG".to_string(),
        "wedding.ferrite.json".to_string(),
        "lora_style.safetensors".to_string(),
        "README".to_string(),
    ];
    let classified = svc.classify_files(&paths);
    assert_eq!(classified.len(), paths.len());
    for (c, p) in classified.iter().zip(&paths) {
        let direct = classify_dropped_file(p);
        assert_eq!(c.kind, direct.kind, "path {p}");
        assert_eq!(c.confidence, direct.confidence, "path {p}");
        assert_eq!(c.path, *p);
    }
    assert_eq!(classified[0].kind, DroppedFileKind::ImageReference);
    assert_eq!(classified[1].kind, DroppedFileKind::Recipe);
    assert_eq!(classified[2].kind, DroppedFileKind::LoraAdapter);
    assert_eq!(classified[3].kind, DroppedFileKind::Unknown);
}
