//! Wave 2C-2 live-pipeline contract tests (offline-first, GPU-gated E2E).
//!
//! All tests here run WITHOUT a GPU: they exercise honest offline telemetry, asset validation,
//! ShotStore round-trips through real PNG/JPEG/RecipeJson exports, unload/drop safety, and request
//! bounds. The optional live CUDA E2E test is gated on `FERRITE_LIVE_GPU_E2E=1`.

use std::path::{Path, PathBuf};

use image::GenericImageView;

use ferrite_studio_core::ffi::{DynamicEngine, EngineMode};
use ferrite_studio_core::pipeline::{
    DepthBokehRequest, DepthEstimateRequest, GpuSession, LATENT_CHANNELS, MinimaxH3Request,
    SeedVr2UpscaleOptRequest, SeedVr2UpscaleRequest, select_template, validate_depth_frame_dims,
    validate_upscale_dims,
};
use ferrite_studio_core::recipe::{FerriteRecipe, FilmStock, SamplerKind};
use ferrite_studio_core::shot_store::StoredShot;
use ferrite_studio_core::{
    DarkroomPreviewRequest, ExportFormat, ExportImageRequest, PreviewFormat, ServiceError,
    StudioService,
};

/// Temp-dir guard: removes the directory on drop so tests never leave `/tmp` litter.
struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "ferrite-w2-live-pipeline-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn offline_service() -> StudioService {
    StudioService::with_engine(DynamicEngine::offline("no dll for tests"))
}

fn sample_shot(id: &str, w: u32, h: u32) -> StoredShot {
    let preview = (0..(w * h * 3))
        .map(|i| ((i % 251) as u8).wrapping_mul(7))
        .collect();
    StoredShot::new(
        id.to_string(),
        w,
        h,
        None, // preview-only shot (no raw linear) — exercises the honest fallback paths
        preview,
        FerriteRecipe::default(),
        1_700_000_000_000,
    )
}

// ---- Latent channels + template selection -----------------------------------------------------

#[test]
fn latent_channels_is_128_and_templates_track_arch() {
    assert_eq!(LATENT_CHANNELS, 128);
    assert!(matches!(
        select_template(ferrite_studio_core::ffi::FDIT_ARCH_FLUX2),
        ferrite_studio_core::tokenizer::PromptTemplate::Flux2KleinQwen3
    ));
    assert!(matches!(
        select_template(ferrite_studio_core::ffi::FDIT_ARCH_FLUX3),
        ferrite_studio_core::tokenizer::PromptTemplate::Raw
    ));
}

// ---- Honest offline telemetry ------------------------------------------------------------------

#[test]
fn offline_generate_is_honest_and_never_fakes_timing() {
    let svc = offline_service();
    let resp = svc
        .generate(FerriteRecipe::default())
        .expect("offline generate");
    assert_eq!(resp.engine_mode, EngineMode::Offline);
    assert!(resp.elapsed_ms.is_none());
    assert!(resp.te_elapsed_ms.is_none());
    assert!(resp.preview_png_b64.is_none());
    assert!(resp.width.is_none() && resp.height.is_none() && resp.sha256.is_none());
    assert!(resp.message.contains("offline") || resp.message.to_lowercase().contains("engine"));
}

#[test]
fn offline_darkroom_preview_reports_no_gpu_timing() {
    let svc = offline_service();
    let dto = svc.darkroom_preview(&DarkroomPreviewRequest {
        sliders: Default::default(),
        film_stock: Default::default(),
        beauty_preset: Default::default(),
        optical_preset: Default::default(),
        pop_strength: 1.0,
        lut_cube: None,
        lut_strength: 0.0,
        shot_id: None,
    });
    assert_eq!(dto.engine_mode, EngineMode::Offline);
    assert!(dto.elapsed_ms.is_none());
    assert!(dto.preview_png_b64.is_none());
}

#[test]
fn offline_upscale_and_minimax_are_honest_errors() {
    let svc = offline_service();
    // No shot_id / input_path -> invalid request (validated before any GPU touch).
    let err = svc
        .upscale_seedvr2(&SeedVr2UpscaleRequest {
            shot_id: None,
            input_path: None,
            target_width: 2048,
            target_height: 2048,
            seed: 1,
        })
        .expect_err("missing input must error");
    assert!(matches!(err, ServiceError::InvalidRequest(_)));

    let err = svc
        .generate_minimax_h3(&MinimaxH3Request {
            width: 63, // not a multiple of 16
            height: 1024,
            txt_dim: 5120,
            txt_len: 1,
            txt_embeddings_f32: vec![0.0; 5120],
            seed: 0,
            ..Default::default()
        })
        .expect_err("bad dims must error");
    assert!(matches!(err, ServiceError::InvalidRequest(_)));
}

#[test]
fn offline_render_darkroom_bytes_errors_without_panic() {
    let svc = offline_service();
    svc.store_shot(sample_shot("shot-render", 8, 8))
        .expect("store");
    let err = svc
        .render_darkroom_bytes(
            "shot-render",
            &DarkroomPreviewRequest {
                sliders: Default::default(),
                film_stock: Default::default(),
                beauty_preset: Default::default(),
                optical_preset: Default::default(),
                pop_strength: 1.0,
                lut_cube: None,
                lut_strength: 0.0,
                shot_id: Some("shot-render".into()),
            },
            PreviewFormat::Png,
        )
        .expect_err("offline darkroom render must error honestly");
    assert!(matches!(
        err,
        ServiceError::Engine(_) | ServiceError::MissingAsset(_)
    ));
}

// ---- Cancel callback contract ------------------------------------------------------------------

#[test]
fn cancel_callback_is_not_invoked_offline_and_run_stays_honest() {
    let svc = offline_service();
    let mut calls = 0u32;
    let resp = svc
        .generate_with_progress(
            FerriteRecipe::default(),
            Some(&mut |_| {
                calls += 1;
                false // would cancel a live run
            }),
        )
        .expect("offline generate with callback");
    assert_eq!(calls, 0, "offline runs never enter the denoise loop");
    assert!(resp.elapsed_ms.is_none());
}

// ---- ShotStore round-trips + real file exports ---------------------------------------------------

#[test]
fn store_get_list_and_stats_round_trip() {
    let svc = offline_service();
    let id = svc
        .store_shot(sample_shot("shot-a", 4, 3))
        .expect("store a");
    assert_eq!(id, "shot-a");
    let shot = svc.get_shot("shot-a").expect("get");
    assert_eq!((shot.width, shot.height), (4, 3));
    assert!(!shot.sha256.is_empty());
    assert_eq!(svc.list_shot_ids(), vec!["shot-a".to_string()]);
    let stats = svc.shot_store_stats();
    assert_eq!(stats.entries, 1);
    assert!(stats.used_bytes > 0 && stats.max_bytes >= stats.used_bytes);

    // Inserting a second shot evicts nothing at this size; ids stay LRU-ordered.
    svc.store_shot(sample_shot("shot-b", 2, 2))
        .expect("store b");
    assert_eq!(
        svc.list_shot_ids(),
        vec!["shot-a".to_string(), "shot-b".to_string()]
    );
}

#[test]
fn export_png8_jpg95_and_recipe_json_write_real_files() {
    let dir = TempDirGuard::new("export");
    let svc = offline_service();
    svc.store_shot(sample_shot("shot-export", 4, 3))
        .expect("store");

    // PNG8: real PNG magic + IHDR dimensions on disk.
    let png_path = dir.path.join("shot.png");
    let resp = svc
        .export_image(&ExportImageRequest {
            format: ExportFormat::Png8,
            out_path: png_path.to_string_lossy().into_owned(),
            recipe: FerriteRecipe::default(),
            shot_id: Some("shot-export".into()),
        })
        .expect("png export");
    assert!(resp.ok, "{}", resp.message);
    let bytes = std::fs::read(&png_path).expect("read png");
    assert_eq!(&bytes[0..4], &[0x89, b'P', b'N', b'G'], "PNG magic missing");
    let img = image::load_from_memory(&bytes).expect("decode png");
    assert_eq!((img.width(), img.height()), (4, 3));

    // JPG95: real JPEG magic on disk.
    let jpg_path = dir.path.join("shot.jpg");
    let resp = svc
        .export_image(&ExportImageRequest {
            format: ExportFormat::Jpg95,
            out_path: jpg_path.to_string_lossy().into_owned(),
            recipe: FerriteRecipe::default(),
            shot_id: Some("shot-export".into()),
        })
        .expect("jpg export");
    assert!(resp.ok, "{}", resp.message);
    let bytes = std::fs::read(&jpg_path).expect("read jpg");
    assert_eq!(&bytes[0..3], &[0xFF, 0xD8, 0xFF], "JPEG magic missing");

    // RecipeJson: round-trips through import_recipe.
    let json_path = dir.path.join("shot.ferrite.json");
    let resp = svc
        .export_image(&ExportImageRequest {
            format: ExportFormat::RecipeJson,
            out_path: json_path.to_string_lossy().into_owned(),
            recipe: FerriteRecipe::default(),
            shot_id: None,
        })
        .expect("recipe export");
    assert!(resp.ok);
    let loaded = svc
        .import_recipe(&ferrite_studio_core::RecipeImportRequest {
            json: None,
            path: Some(json_path.to_string_lossy().into_owned()),
        })
        .expect("re-import");
    assert_eq!(
        loaded.schema_version,
        ferrite_studio_core::recipe::RECIPE_SCHEMA_VERSION
    );

    // EXR16 offline is an honest failure (never fakes a file).
    let exr_path = dir.path.join("shot.exr");
    let resp = svc
        .export_image(&ExportImageRequest {
            format: ExportFormat::Exr16,
            out_path: exr_path.to_string_lossy().into_owned(),
            recipe: FerriteRecipe::default(),
            shot_id: Some("shot-export".into()),
        })
        .expect("exr export attempt");
    assert!(!resp.ok);
    assert!(!exr_path.exists(), "offline EXR must not write a file");
}

#[test]
fn export_without_any_shot_is_honest_failure() {
    let dir = TempDirGuard::new("no-shot");
    let svc = offline_service();
    let resp = svc
        .export_image(&ExportImageRequest {
            format: ExportFormat::Png8,
            out_path: dir.path.join("none.png").to_string_lossy().into_owned(),
            recipe: FerriteRecipe::default(),
            shot_id: None,
        })
        .expect("export attempt");
    assert!(!resp.ok);
}

// ---- Request bounds validation ------------------------------------------------------------------

#[test]
fn minimax_h3_request_bounds() {
    let ok = MinimaxH3Request {
        width: 1024,
        height: 1024,
        txt_dim: 5376,
        txt_len: 4,
        txt_embeddings_f32: vec![0.0; 4 * 5376],
        seed: 7,
        ..Default::default()
    };
    ok.validate().expect("valid request");

    let bad_dim = MinimaxH3Request {
        txt_dim: 4096,
        ..ok.clone()
    };
    assert!(bad_dim.validate().is_err());

    let bad_len = MinimaxH3Request {
        txt_len: 5,
        ..ok.clone()
    };
    assert!(bad_len.validate().is_err());

    let bad_w = MinimaxH3Request {
        width: 65,
        ..ok.clone()
    };
    assert!(bad_w.validate().is_err());

    let big = MinimaxH3Request {
        width: 16384 + 16,
        ..ok.clone()
    };
    assert!(big.validate().is_err());
}

#[test]
fn seedvr2_upscale_dims_bounds() {
    validate_upscale_dims(16, 16).expect("min dims ok");
    validate_upscale_dims(16384, 16384).expect("max dims ok");
    assert!(validate_upscale_dims(15, 16).is_err());
    assert!(validate_upscale_dims(16, 16385).is_err());
}

// ---- Missing-asset validation ---------------------------------------------------------------------

#[test]
fn missing_asset_errors_are_clear() {
    let err = ServiceError::MissingAsset("vae".into());
    assert!(err.to_string().contains("vae"));
    // Offline generate never reaches the asset resolver (honest offline response instead).
    let svc = offline_service();
    svc.register_model_path("klein-4b", "/models/klein.safetensors".into());
    let resp = svc
        .generate(FerriteRecipe::default())
        .expect("offline generate");
    assert_eq!(resp.engine_mode, EngineMode::Offline);
}

// ---- Unload / drop safety --------------------------------------------------------------------------

#[test]
fn attach_library_and_drop_are_safe_offline() {
    let svc = offline_service();
    svc.store_shot(sample_shot("shot-unload", 4, 4))
        .expect("store");
    let caps = svc.attach_library(Path::new("/nonexistent/libferrite_dit.so"));
    assert_eq!(caps.engine_mode, EngineMode::Offline);
    // Re-attaching a missing library after handles existed must not panic on drop.
    svc.unload_models();
    assert!(svc.loaded_models().dit_path.is_none());
    if let Some(vram) = svc.vram_info() {
        assert!(vram.total_bytes > 0);
    }
}

#[test]
fn service_state_drop_frees_handles_without_panic() {
    let svc = offline_service();
    svc.register_vae_path("/models/vae.safetensors".into());
    svc.register_te_path("/models/te.safetensors".into());
    svc.register_seedvr2_vae_path("/models/svr2.safetensors".into());
    svc.register_minimax_vae_path("/models/mm.safetensors".into());
    drop(svc); // Drop for ServiceState runs unload_all against the (offline) engine — no panic.
}

// ---- Optional live CUDA E2E (gated on FERRITE_LIVE_GPU_E2E=1) ----------------------------------------

#[test]
fn live_gpu_e2e_gated() {
    if std::env::var("FERRITE_LIVE_GPU_E2E").ok().as_deref() != Some("1") {
        return; // skipped by default — harness runs it explicitly with a GPU present
    }
    let engine = DynamicEngine::probe_auto();
    if engine.capabilities().engine_mode != EngineMode::Cuda {
        eprintln!("FERRITE_LIVE_GPU_E2E=1 but no CUDA library resolved — skipping");
        return;
    }
    let dir = TempDirGuard::new("live-e2e");
    let svc = StudioService::with_engine(engine);
    // Require the operator to provide real checkpoints via env vars; skip otherwise.
    let Some(dit) = std::env::var("FERRITE_DIT_MODEL").ok() else {
        eprintln!("FERRITE_DIT_MODEL unset — skipping live E2E body");
        return;
    };
    svc.register_model_path("klein-4b", dit);
    if let Ok(vae) = std::env::var("FERRITE_DIT_VAE") {
        svc.register_vae_path(vae);
    }
    if let Ok(te) = std::env::var("FERRITE_DIT_TE") {
        svc.register_te_path(te);
    }
    // Load the HuggingFace tokenizer when provided (generate auto-loads it otherwise).
    if let Ok(tok) = std::env::var("FERRITE_DIT_TOKENIZER") {
        svc.load_tokenizer(Path::new(&tok)).expect("load tokenizer");
    }
    let recipe = FerriteRecipe {
        prompt: "a ferrite test frame".into(),
        width: 512,
        height: 512,
        steps: 2,
        ..Default::default()
    };
    let resp = svc.generate(recipe.clone()).expect("live generate");
    assert!(
        resp.elapsed_ms.is_some(),
        "live run must report real timing"
    );
    assert!(resp.preview_png_b64.is_some());

    // Real pixel content: decode the exported PNG and require stddev > 5 (not a flat frame).
    let png_path = dir.path.join("live.png");
    let export = svc
        .export_image(&ExportImageRequest {
            format: ExportFormat::Png8,
            out_path: png_path.to_string_lossy().into_owned(),
            recipe: recipe.clone(),
            shot_id: Some(resp.id.clone()),
        })
        .expect("live png export");
    assert!(export.ok, "{}", export.message);
    let bytes = std::fs::read(&png_path).expect("read live png");
    assert_eq!(&bytes[0..4], &[0x89, b'P', b'N', b'G']);
    let img = image::load_from_memory(&bytes).expect("decode live png");
    let lum: Vec<f64> = img
        .pixels()
        .map(|(_x, _y, px)| {
            let [r, g, b, _] = px.0;
            (0.299 * r as f64 + 0.587 * g as f64 + 0.114 * b as f64) / 255.0
        })
        .collect();
    let mean = lum.iter().sum::<f64>() / lum.len() as f64;
    let var = lum.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / lum.len() as f64;
    assert!(var.sqrt() > 5.0 / 255.0, "preview stddev too low: {var:?}");

    // Prompt cache hit on the identical rerun.
    let resp2 = svc.generate(recipe.clone()).expect("rerun generate");
    assert!(
        resp2.prompt_cache_hit,
        "second run must hit the prompt cache"
    );

    // Darkroom render differs from the raw preview (real GPU grading happened).
    let dr_req = DarkroomPreviewRequest {
        sliders: Default::default(),
        film_stock: Default::default(),
        beauty_preset: Default::default(),
        optical_preset: Default::default(),
        pop_strength: 1.0,
        lut_cube: None,
        lut_strength: 0.0,
        shot_id: Some(resp.id.clone()),
    };
    let (graded, dr_ms) = svc
        .render_darkroom_bytes(&resp.id, &dr_req, PreviewFormat::Png)
        .expect("live darkroom render");
    assert!(dr_ms >= 0.0);
    let raw_shot = svc.get_shot(&resp.id).expect("shot present");
    assert_ne!(
        graded, raw_shot.preview_rgb8,
        "graded darkroom output must differ from the raw preview"
    );

    // JPG95 export with real JPEG magic.
    let jpg_path = dir.path.join("live.jpg");
    let export = svc
        .export_image(&ExportImageRequest {
            format: ExportFormat::Jpg95,
            out_path: jpg_path.to_string_lossy().into_owned(),
            recipe: recipe.clone(),
            shot_id: Some(resp.id.clone()),
        })
        .expect("live jpg export");
    assert!(export.ok, "{}", export.message);
    let bytes = std::fs::read(&jpg_path).expect("read live jpg");
    assert_eq!(&bytes[0..3], &[0xFF, 0xD8, 0xFF]);

    // EXR16 export when the attached library exposes fdit_exr_write_f16.
    if svc.capabilities().darkroom_fx {
        let exr_path = dir.path.join("live.exr");
        let export = svc
            .export_image(&ExportImageRequest {
                format: ExportFormat::Exr16,
                out_path: exr_path.to_string_lossy().into_owned(),
                recipe: recipe.clone(),
                shot_id: Some(resp.id.clone()),
            })
            .expect("live exr export");
        assert!(export.ok, "{}", export.message);
        assert!(exr_path.exists(), "EXR file must exist on disk");
        // Real OpenEXR magic: 76 2f 31 01 (little-endian 0x01312F76).
        let bytes = std::fs::read(&exr_path).expect("read live exr");
        assert_eq!(&bytes[0..4], &[0x76, 0x2f, 0x31, 0x01], "EXR magic missing");
    }

    // Film-stock grading changes pixels: AgxNeutral vs Trix400 exports must differ.
    let agx_recipe = FerriteRecipe {
        film_stock: FilmStock::AgxNeutral,
        ..recipe.clone()
    };
    let trix_recipe = FerriteRecipe {
        film_stock: FilmStock::Trix400,
        ..recipe.clone()
    };
    let agx_resp = svc.generate(agx_recipe.clone()).expect("agx generate");
    let trix_resp = svc.generate(trix_recipe.clone()).expect("trix generate");
    let agx_png = dir.path.join("agx.png");
    let trix_png = dir.path.join("trix.png");
    for (path, shot_id, grading) in [
        (&agx_png, &agx_resp.id, &agx_recipe),
        (&trix_png, &trix_resp.id, &trix_recipe),
    ] {
        let export = svc
            .export_image(&ExportImageRequest {
                format: ExportFormat::Png8,
                out_path: path.to_string_lossy().into_owned(),
                recipe: grading.clone(),
                shot_id: Some(shot_id.clone()),
            })
            .expect("stock png export");
        assert!(export.ok, "{}", export.message);
    }
    let agx_img = image::load_from_memory(&std::fs::read(&agx_png).expect("read agx png"))
        .expect("decode agx png")
        .to_rgb8();
    let trix_img = image::load_from_memory(&std::fs::read(&trix_png).expect("read trix png"))
        .expect("decode trix png")
        .to_rgb8();
    assert_eq!(agx_img.dimensions(), trix_img.dimensions());
    let diff: u64 = agx_img
        .pixels()
        .zip(trix_img.pixels())
        .map(|(a, b)| {
            a.0.iter()
                .zip(b.0.iter())
                .map(|(x, y)| x.abs_diff(*y) as u64)
                .sum::<u64>()
        })
        .sum();
    assert!(diff > 0, "AgxNeutral vs Trix400 PNGs must differ in RGB");

    // 5-step Res2s sampler run (two-stage midpoint path).
    let res2s_recipe = FerriteRecipe {
        steps: 5,
        advanced: ferrite_studio_core::recipe::AdvancedSettings {
            sampler: SamplerKind::Res2s,
            ..Default::default()
        },
        ..recipe.clone()
    };
    let res2s_resp = svc.generate(res2s_recipe).expect("res2s generate");
    assert!(
        res2s_resp.elapsed_ms.is_some(),
        "Res2s run must report real timing"
    );

    // 5-step ErSde sampler run (stochastic renoise path).
    let ersde_recipe = FerriteRecipe {
        steps: 5,
        advanced: ferrite_studio_core::recipe::AdvancedSettings {
            sampler: SamplerKind::ErSde,
            ..Default::default()
        },
        ..recipe.clone()
    };
    let ersde_resp = svc.generate(ersde_recipe).expect("ersde generate");
    assert!(
        ersde_resp.elapsed_ms.is_some(),
        "ErSde run must report real timing"
    );

    svc.unload_models();
    assert!(
        svc.loaded_models().dit_path.is_none(),
        "unload must clear VRAM handles"
    );
}

// ---- Wave FD-W6b-1: serde backward compat + opt-in config validation ---------------------------

#[test]
fn recipe_serde_defaults_backward_compat() {
    // Legacy JSON without any Wave-6b fields must deserialize with defaults false/None.
    let legacy = r#"{"schema_version":1,"model":"klein-4b","quant":"nvfp4","prompt":"p","seed":1,"width":1024,"height":1024,"steps":4,"denoise":1.0}"#;
    let r: FerriteRecipe = serde_json::from_str(legacy).expect("legacy recipe deserializes");
    assert!(r.init_image_path.is_none());
    assert!(!r.optical_v4_apply);
    assert!(!r.vae_despike);
    assert!(!r.tpdf_quantize);
    r.validate().expect("legacy recipe validates");
}

#[test]
fn i2i_and_optical_optin_recipe_validation() {
    let r = FerriteRecipe {
        denoise: 0.6,
        init_image_path: Some("/tmp/init.png".into()),
        optical_v4_apply: true,
        vae_despike: true,
        tpdf_quantize: true,
        ..Default::default()
    };
    r.validate().expect("i2i + optical opt-in recipe validates");
    // serde round-trip preserves every opt-in flag.
    let j = serde_json::to_string(&r).expect("serialize");
    let back: FerriteRecipe = serde_json::from_str(&j).expect("deserialize");
    assert_eq!(back, r);
}

#[test]
fn seedvr2_opt_request_rejects_nan_inf_negative() {
    let base = SeedVr2UpscaleOptRequest {
        shot_id: None,
        input_path: Some("/tmp/in.png".into()),
        target_width: 2048,
        target_height: 2048,
        seed: 0,
        color_fix: Some("lab".into()),
        noise_scale: Some(1.0),
        input_noise_scale: Some(0.0),
        latent_noise_scale: Some(0.1),
        lab_lum_weight: Some(0.8),
    };
    base.validate().expect("valid opt request");
    for bad in [f32::NAN, f32::INFINITY, -0.5] {
        let r = SeedVr2UpscaleOptRequest {
            noise_scale: Some(bad),
            ..base.clone()
        };
        assert!(r.validate().is_err(), "noise_scale {bad} rejected");
        let r = SeedVr2UpscaleOptRequest {
            input_noise_scale: Some(bad),
            ..base.clone()
        };
        assert!(r.validate().is_err(), "input_noise_scale {bad} rejected");
        let r = SeedVr2UpscaleOptRequest {
            latent_noise_scale: Some(bad),
            ..base.clone()
        };
        assert!(r.validate().is_err(), "latent_noise_scale {bad} rejected");
        let r = SeedVr2UpscaleOptRequest {
            lab_lum_weight: Some(bad),
            ..base.clone()
        };
        assert!(r.validate().is_err(), "lab_lum_weight {bad} rejected");
    }
    let r = SeedVr2UpscaleOptRequest {
        color_fix: Some("rgb".into()),
        ..base
    };
    assert!(r.validate().is_err(), "unknown color_fix rejected");
}

#[test]
fn minimax_empty_embeddings_missing_te_fail_closed() {
    let svc = offline_service();
    // Empty embeddings + empty prompt -> InvalidRequest (never a null-pointer C ABI call).
    let err = svc
        .generate_minimax_h3(&MinimaxH3Request {
            width: 1024,
            height: 1024,
            txt_dim: 5120,
            txt_len: 0,
            txt_embeddings_f32: Vec::new(),
            prompt: String::new(),
            seed: 0,
        })
        .expect_err("empty embeddings + empty prompt must error");
    assert!(matches!(err, ServiceError::InvalidRequest(_)));
    // Prompt but no TE checkpoint registered -> MissingAsset before any GPU touch.
    let err = svc
        .generate_minimax_h3(&MinimaxH3Request {
            width: 1024,
            height: 1024,
            txt_dim: 5120,
            txt_len: 0,
            txt_embeddings_f32: Vec::new(),
            prompt: "a cat".into(),
            seed: 0,
        })
        .expect_err("missing TE checkpoint must error");
    assert!(matches!(err, ServiceError::MissingAsset(_)));
}

// ---- Wave FD-W10c1: MoGe-2 depth + physical optical bokeh request bounds -------------------------

#[test]
fn depth_request_validation_bounds() {
    let base_est = DepthEstimateRequest {
        input_bytes: vec![7u8; 4],
        want_normal_png: false,
        want_mask_png: false,
    };
    base_est.validate().expect("valid estimate request");
    assert!(
        DepthEstimateRequest {
            input_bytes: Vec::new(),
            ..base_est.clone()
        }
        .validate()
        .is_err(),
        "empty input bytes rejected"
    );

    let base = DepthBokehRequest {
        input_bytes: vec![7u8; 4],
        depth_f32: None,
        focus_depth: 2.0,
        aperture_radius_px: 18.0,
        near_scale: 18.0,
        far_scale: 24.0,
        blades: 6,
        highlight_gain: 1.5,
        highlight_thresh: 0.8,
        cats_eye: true,
        input_is_srgb: true,
        output_as_srgb: true,
    };
    base.validate().expect("valid bokeh request");
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(
            DepthBokehRequest {
                focus_depth: bad,
                ..base.clone()
            }
            .validate()
            .is_err(),
            "focus_depth {bad} rejected"
        );
        assert!(
            DepthBokehRequest {
                aperture_radius_px: bad,
                ..base.clone()
            }
            .validate()
            .is_err(),
            "aperture_radius_px {bad} rejected"
        );
        assert!(
            DepthBokehRequest {
                near_scale: bad,
                ..base.clone()
            }
            .validate()
            .is_err(),
            "near_scale {bad} rejected"
        );
        assert!(
            DepthBokehRequest {
                far_scale: bad,
                ..base.clone()
            }
            .validate()
            .is_err(),
            "far_scale {bad} rejected"
        );
        assert!(
            DepthBokehRequest {
                highlight_gain: bad,
                ..base.clone()
            }
            .validate()
            .is_err(),
            "highlight_gain {bad} rejected"
        );
        assert!(
            DepthBokehRequest {
                highlight_thresh: bad,
                ..base.clone()
            }
            .validate()
            .is_err(),
            "highlight_thresh {bad} rejected"
        );
    }
    assert!(
        DepthBokehRequest {
            aperture_radius_px: -0.5,
            ..base.clone()
        }
        .validate()
        .is_err(),
        "negative aperture rejected"
    );
    assert!(
        DepthBokehRequest {
            aperture_radius_px: 128.5,
            ..base.clone()
        }
        .validate()
        .is_err(),
        "aperture > 128 rejected"
    );
    assert!(
        DepthBokehRequest {
            aperture_radius_px: 128.0,
            ..base.clone()
        }
        .validate()
        .is_ok(),
        "aperture == 128 accepted"
    );
    assert!(
        DepthBokehRequest {
            aperture_radius_px: 0.0,
            ..base.clone()
        }
        .validate()
        .is_ok(),
        "identity aperture accepted"
    );
    for blades in [1, 2, 3, 4] {
        assert!(
            DepthBokehRequest {
                blades,
                ..base.clone()
            }
            .validate()
            .is_err(),
            "blades {blades} rejected"
        );
    }
    for blades in [0, 5, 6, 12] {
        assert!(
            DepthBokehRequest {
                blades,
                ..base.clone()
            }
            .validate()
            .is_ok(),
            "blades {blades} accepted"
        );
    }
    assert!(
        DepthBokehRequest {
            input_bytes: Vec::new(),
            ..base.clone()
        }
        .validate()
        .is_err(),
        "empty input bytes rejected"
    );
    let nan_depth = vec![1.0f32, f32::NAN];
    assert!(
        DepthBokehRequest {
            depth_f32: Some(nan_depth),
            ..base.clone()
        }
        .validate()
        .is_err(),
        "non-finite depth plane rejected"
    );
    // Frame-dim bounds helper (zero + overflow rejection before any device planning).
    assert!(validate_depth_frame_dims(0, 64).is_err());
    assert!(validate_depth_frame_dims(64, 0).is_err());
    assert!(validate_depth_frame_dims(u32::MAX, u32::MAX).is_err());
    assert_eq!(validate_depth_frame_dims(64, 64).ok(), Some(64 * 64));
}

#[test]
fn depth_offline_service_errors_without_panic() {
    let svc = offline_service();
    let err = svc
        .depth_estimate(&DepthEstimateRequest {
            input_bytes: vec![0u8; 16],
            want_normal_png: false,
            want_mask_png: false,
        })
        .expect_err("offline depth estimate must error honestly");
    assert!(matches!(err, ServiceError::Engine(_)), "got {err}");
    let err = svc
        .depth_bokeh(&DepthBokehRequest {
            input_bytes: vec![0u8; 16],
            depth_f32: None,
            focus_depth: 2.0,
            aperture_radius_px: 18.0,
            near_scale: 18.0,
            far_scale: 24.0,
            blades: 6,
            highlight_gain: 1.5,
            highlight_thresh: 0.8,
            cats_eye: true,
            input_is_srgb: true,
            output_as_srgb: true,
        })
        .expect_err("offline depth bokeh must error honestly");
    assert!(matches!(err, ServiceError::Engine(_)), "got {err}");
}

#[test]
fn register_moge2_path_round_trip() {
    let svc = offline_service();
    assert_eq!(svc.moge2_path(), None);
    svc.register_moge2_path("/models/moge2_vits_fp16.safetensors".into());
    assert_eq!(
        svc.moge2_path().as_deref(),
        Some("/models/moge2_vits_fp16.safetensors")
    );
}

#[test]
fn depth_unload_and_drop_are_safe_offline() {
    let svc = offline_service();
    svc.register_moge2_path("/models/moge2_vits_fp16.safetensors".into());
    // Offline engine exports no fdit_depth_* symbols — unload must skip the destroy cleanly.
    svc.unload_models();
    // Path registration survives unload (paths are config, not VRAM state).
    assert_eq!(
        svc.moge2_path().as_deref(),
        Some("/models/moge2_vits_fp16.safetensors")
    );
    drop(svc); // ServiceState Drop runs unload_all against the offline engine — no panic.

    // Direct GpuSession contract: empty session + offline engine is a no-op, never a panic.
    let mut session = GpuSession::default();
    session.unload_all(&DynamicEngine::offline("no dll for tests"));
}
