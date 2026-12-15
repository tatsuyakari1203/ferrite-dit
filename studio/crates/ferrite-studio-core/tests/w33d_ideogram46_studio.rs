//! Wave FD-W33d contract tests — native Zero-Python Ideogram 4.6 Dev ("ideogram-4.6-dev")
//! wiring into Ferrite Studio Core.
//!
//! Offline-first: scanner classification / registration, catalog descriptor invariants, serde
//! backward-compat, upfront argument validation and graceful offline errors all run WITHOUT a GPU
//! or `libferrite_dit.so`. The live sections (catalog presence + `ideogram46_snapback_rgb8`) are
//! gated on the shared library actually exporting the `fdit_ideogram46_*` group.

use std::path::PathBuf;

use ferrite_studio_core::ffi::DynamicEngine;
use ferrite_studio_core::ideogram46::{
    IDEGRAM46_MIN_DIM, IDEGRAM46_TAP_LAYERS, Ideogram46ModelPaths, ideogram46_snapback_rgb8,
    resolve_ideogram46_te, resolve_ideogram46_tokenizer, resolve_ideogram46_vae,
    run_ideogram46_pipeline_rgb_f32,
};
use ferrite_studio_core::pipeline::AuxPaths;
use ferrite_studio_core::{StudioService, ideogram46_model_descriptor};

/// Temp-dir guard: removes the directory on drop so tests never leave `/tmp` litter.
struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "ferrite-w33d-ideogram46-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn touch(&self, name: &str) -> PathBuf {
        let p = self.path.join(name);
        std::fs::write(&p, b"fake-safetensors-placeholder").expect("write fake asset");
        p
    }

    fn mkdir(&self, name: &str) -> PathBuf {
        let p = self.path.join(name);
        std::fs::create_dir_all(&p).expect("create temp subdir");
        p
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn offline_service() -> StudioService {
    StudioService::with_engine(DynamicEngine::offline("w33d-ideogram46-test"))
}

// ---------------------------------------------------------------------------
// 1. Model-folder auto-scanner recognizes Ideogram 4.6 assets
// ---------------------------------------------------------------------------

#[test]
fn scan_models_dir_recognizes_ideogram46_dit_and_vae() {
    let dir = TempDirGuard::new("scan");
    let dit = dir.touch("ideogram46_dev_int8_convrot.safetensors");
    let vae = dir.touch("ideogram46_vae_bf16.safetensors");

    let svc = offline_service();
    let resp = svc.scan_models_dir(&dir.path).expect("scan");

    let kinds: Vec<(&str, &str)> = resp
        .assets
        .iter()
        .map(|a| (a.kind.as_str(), a.path.as_str()))
        .collect();
    assert!(
        kinds
            .iter()
            .any(|(k, p)| *k == "ideogram46_dit" && p.contains("ideogram46_dev")),
        "DiT checkpoint must classify as ideogram46_dit: {kinds:?}"
    );
    assert!(
        kinds
            .iter()
            .any(|(k, p)| *k == "ideogram46_vae" && p.contains("ideogram46_vae")),
        "VAE checkpoint must classify as ideogram46_vae: {kinds:?}"
    );

    // The VAE auto-registers onto the dedicated Ideogram 4.6 slot ...
    assert_eq!(
        svc.ideogram46_vae_path().as_deref(),
        Some(vae.to_string_lossy().as_ref()),
        "ideogram46_vae_bf16.safetensors must auto-register onto the Ideogram 4.6 VAE slot"
    );

    // ... and the DiT checkpoint registers onto the built-in `ideogram-4.6-dev` catalog entry.
    let models = svc.list_models();
    let ido = models
        .iter()
        .find(|m| m.id == "ideogram-4.6-dev")
        .expect("ideogram-4.6-dev catalog entry after scan");
    assert!(ido.registered);
    assert_eq!(
        ido.local_path.as_deref(),
        Some(dit.to_string_lossy().as_ref())
    );

    // A second scan of the same folder is idempotent (no duplicate catalog entries).
    let resp2 = svc.scan_models_dir(&dir.path).expect("rescan");
    let count = resp2
        .models
        .iter()
        .filter(|m| m.id == "ideogram-4.6-dev")
        .count();
    assert_eq!(
        count, 1,
        "rescan must not duplicate the ideogram-4.6-dev entry"
    );
}

#[test]
fn scan_models_dir_recognizes_dash_and_underscore_ideogram_names() {
    let dir = TempDirGuard::new("scan-names");
    dir.touch("ideogram-4.6-dev_dit.safetensors");
    dir.touch("ideogram_46_vae.safetensors");

    let svc = offline_service();
    let resp = svc.scan_models_dir(&dir.path).expect("scan");
    let kinds: Vec<&str> = resp.assets.iter().map(|a| a.kind.as_str()).collect();
    assert!(kinds.contains(&"ideogram46_dit"), "got: {kinds:?}");
    assert!(kinds.contains(&"ideogram46_vae"), "got: {kinds:?}");
}

// ---------------------------------------------------------------------------
// 2. Catalog descriptor invariants (mirrors the qwen-image-2.1 preset cleanly)
// ---------------------------------------------------------------------------

#[test]
fn ideogram46_catalog_descriptor_matches_contract() {
    let m = ideogram46_model_descriptor();
    assert_eq!(m.id, "ideogram-4.6-dev");
    assert_eq!(m.label, "Ideogram 4.6 Dev · Apache-2.0");
    assert_eq!(m.license, "Apache-2.0");
    assert_eq!(m.default_quant, "int8");
    assert_eq!(m.default_steps, 12);
    assert_eq!((m.default_width, m.default_height), (1024, 1024));
    assert_eq!(m.arch, "ideogram46");
    assert!(m.supports_kv_ref);
    assert!(!m.registered);
    assert_eq!(m.local_path, None);

    // The descriptor round-trips through serde like every other catalog DTO.
    let json = serde_json::to_string(&m).expect("descriptor serializes");
    let back: ferrite_studio_core::ModelDescriptor =
        serde_json::from_str(&json).expect("descriptor deserializes");
    assert_eq!(back.id, m.id);
}

#[test]
fn offline_catalog_stays_stable_and_live_catalog_gains_ideogram46() {
    // Offline engine: no `fdit_ideogram46_*` group -> the historical catalog is untouched.
    let svc = offline_service();
    let models = svc.list_models();
    assert!(
        !models.iter().any(|m| m.id == "ideogram-4.6-dev"),
        "offline catalog must not carry the capability-gated ideogram entry"
    );

    // Live library exporting the Ideogram 4.6 group: the entry appears automatically.
    let engine = DynamicEngine::probe_auto();
    if engine.capabilities().has_ideogram46 {
        let svc = StudioService::with_engine(engine);
        let models = svc.list_models();
        let ido = models
            .iter()
            .find(|m| m.id == "ideogram-4.6-dev")
            .expect("live catalog must register ideogram-4.6-dev");
        assert_eq!(ido.arch, "ideogram46");
        assert_eq!(ido.default_steps, 12);
        assert!(!ido.registered);
    } else {
        eprintln!("libferrite_dit without fdit_ideogram46_* group — live catalog check skipped");
    }
}

// ---------------------------------------------------------------------------
// 3. AuxPaths serde backward-compat + Ideogram 4.6 resolvers / fallbacks
// ---------------------------------------------------------------------------

#[test]
fn aux_paths_legacy_payloads_deserialize_cleanly() {
    // Legacy payloads without ANY of the newer optional fields still deserialize (`serde(default)`).
    let legacy: AuxPaths =
        serde_json::from_str(r#"{"vae_path": "/v.safetensors", "te_path": "/te.safetensors"}"#)
            .expect("legacy aux json");
    assert_eq!(legacy.vae_path.as_deref(), Some("/v.safetensors"));
    assert!(legacy.qwen21_te_path.is_none());

    // Full modern payload also round-trips.
    let modern: AuxPaths = serde_json::from_str(
        r#"{"vae_path":"/v.safetensors","qwen21_te_path":"/q.te","qwen21_vae_path":"/q.vae","qwen21_tokenizer_path":"/tok","qwen21_fun_ctrl_path":"/fc"}"#,
    )
    .expect("modern aux json");
    assert_eq!(modern.qwen21_tokenizer_path.as_deref(), Some("/tok"));
}

#[test]
fn ideogram46_vae_registration_and_resolver_fallbacks() {
    let svc = offline_service();

    // Explicit registration wins.
    svc.register_ideogram46_vae_path("/models/ideogram46_vae_bf16.safetensors".into());
    assert_eq!(
        svc.ideogram46_vae_path().as_deref(),
        Some("/models/ideogram46_vae_bf16.safetensors")
    );

    // Resolver honors the explicit override and the dedicated env var fallback.
    assert_eq!(
        resolve_ideogram46_vae(svc.ideogram46_vae_path().as_deref()).as_deref(),
        Some("/models/ideogram46_vae_bf16.safetensors")
    );
    assert_eq!(
        resolve_ideogram46_vae(None),
        std::env::var("FERRITE_DIT_IDEOGRAM46_VAE").ok()
    );

    // TE + tokenizer fall back to the shared Qwen-Image-2.1 slots (same Qwen3-VL family).
    assert_eq!(
        resolve_ideogram46_te(Some("/models/qwen3vl_8b_int8_convrot.safetensors")),
        Some("/models/qwen3vl_8b_int8_convrot.safetensors".to_string())
    );
    assert_eq!(resolve_ideogram46_te(None), None);
    assert_eq!(
        resolve_ideogram46_tokenizer(Some("/models/qwen_tokenizer")),
        Some("/models/qwen_tokenizer".to_string())
    );
    assert_eq!(resolve_ideogram46_tokenizer(None), None);

    // The service-level AuxPaths snapshot is unaffected by the dedicated Ideogram slot.
    assert!(svc.aux_paths().vae_path.is_none());
}

#[test]
fn aux_paths_patch_roundtrips_ideogram46_vae_path() {
    let svc = offline_service();

    // Legacy payloads without the new field still deserialize cleanly (`serde(default)`).
    let legacy: AuxPaths =
        serde_json::from_str(r#"{"vae_path": "/v.safetensors"}"#).expect("legacy aux json");
    assert!(legacy.ideogram46_vae_path.is_none());

    // The tri-state patch round-trips through BOTH the merged AuxPaths snapshot and the
    // dedicated service accessor (Wave FD-W33e HTTP/UI wiring).
    let merged = svc.register_aux_paths(ferrite_studio_core::pipeline::AuxPathsPatch {
        ideogram46_vae_path: Some(Some("/models/ideogram46_vae_bf16.safetensors".into())),
        ..Default::default()
    });
    assert_eq!(
        merged.ideogram46_vae_path.as_deref(),
        Some("/models/ideogram46_vae_bf16.safetensors")
    );
    assert_eq!(
        svc.aux_paths().ideogram46_vae_path.as_deref(),
        Some("/models/ideogram46_vae_bf16.safetensors")
    );
    assert_eq!(
        svc.ideogram46_vae_path().as_deref(),
        Some("/models/ideogram46_vae_bf16.safetensors")
    );

    // The AuxPaths resolver honors the registered override (env fallback only when unset).
    assert_eq!(
        svc.aux_paths().resolve_ideogram46_vae().as_deref(),
        Some("/models/ideogram46_vae_bf16.safetensors")
    );

    // `Some(None)` clears the slot; a bare `None` leaves it untouched.
    let cleared = svc.register_aux_paths(ferrite_studio_core::pipeline::AuxPathsPatch {
        ideogram46_vae_path: Some(None),
        ..Default::default()
    });
    assert_eq!(cleared.ideogram46_vae_path, None);
    assert_eq!(svc.ideogram46_vae_path(), None);

    let untouched = svc.register_aux_paths(ferrite_studio_core::pipeline::AuxPathsPatch::default());
    assert_eq!(untouched.ideogram46_vae_path, None);
}

// ---------------------------------------------------------------------------
// 4. Upfront argument validation + graceful offline errors (no GPU required)
// ---------------------------------------------------------------------------

fn fake_paths(dir: &TempDirGuard) -> Ideogram46ModelPaths {
    Ideogram46ModelPaths {
        dit: dir.touch("ideogram46_dev_int8_convrot.safetensors"),
        te: dir.touch("qwen3vl_8b_int8_convrot.safetensors"),
        vae: dir.touch("ideogram46_vae_bf16.safetensors"),
        tokenizer_dir: dir.mkdir("tokenizer"),
    }
}

#[test]
fn pipeline_validates_args_upfront_before_any_engine_acquisition() {
    let dir = TempDirGuard::new("validate");
    let paths = fake_paths(&dir);
    let engine = DynamicEngine::offline("w33d-validation");

    // Below the 256 px minimum on either axis.
    let err =
        run_ideogram46_pipeline_rgb_f32(&engine, &paths, IDEGRAM46_MIN_DIM - 1, 1024, 12, 7, "hi")
            .unwrap_err();
    assert!(err.contains("at least"), "got: {err}");
    let err =
        run_ideogram46_pipeline_rgb_f32(&engine, &paths, 1024, IDEGRAM46_MIN_DIM - 1, 12, 7, "hi")
            .unwrap_err();
    assert!(err.contains("at least"), "got: {err}");

    // Non-multiple-of-16 dims.
    let err =
        run_ideogram46_pipeline_rgb_f32(&engine, &paths, 1032, 1024, 12, 7, "hi").unwrap_err();
    assert!(err.contains("multiples of 16"), "got: {err}");

    // Steps must be >= 1 (and bounded).
    let err = run_ideogram46_pipeline_rgb_f32(&engine, &paths, 1024, 1024, 0, 7, "hi").unwrap_err();
    assert!(err.contains("steps"), "got: {err}");
    let err =
        run_ideogram46_pipeline_rgb_f32(&engine, &paths, 1024, 1024, 101, 7, "hi").unwrap_err();
    assert!(err.contains("steps"), "got: {err}");

    // Missing checkpoint paths fail closed with a clean message.
    let missing = Ideogram46ModelPaths {
        dit: dir.path.join("nope_dit.safetensors"),
        te: paths.te.clone(),
        vae: paths.vae.clone(),
        tokenizer_dir: paths.tokenizer_dir.clone(),
    };
    let err =
        run_ideogram46_pipeline_rgb_f32(&engine, &missing, 1024, 1024, 12, 7, "hi").unwrap_err();
    assert!(err.contains("does not exist"), "got: {err}");

    // Valid args but an offline engine: graceful symbol-unavailable error, never a panic.
    let err =
        run_ideogram46_pipeline_rgb_f32(&engine, &paths, 1024, 1024, 12, 7, "hi").unwrap_err();
    assert!(
        err.contains("symbols unavailable") || err.contains("offline"),
        "graceful offline error expected, got: {err}"
    );
}

#[test]
fn tap_layers_match_the_ideogram46_contract() {
    assert_eq!(IDEGRAM46_TAP_LAYERS.len(), 13);
    assert_eq!(
        IDEGRAM46_TAP_LAYERS,
        [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35]
    );
    for &l in IDEGRAM46_TAP_LAYERS.iter() {
        assert!(
            (0..=35).contains(&l),
            "tap layer {l} outside the 36-layer trunk"
        );
    }
}

// ---------------------------------------------------------------------------
// 5. Snapback helper — validation offline, live kernel when the library is present
// ---------------------------------------------------------------------------

#[test]
fn snapback_validates_inputs_upfront() {
    let engine = DynamicEngine::offline("w33d-snapback");
    let px = vec![9u8; 32 * 32 * 3];

    let err = ideogram46_snapback_rgb8(&engine, &px, &px, 0, 32, 0.1, 1.0, 2.0, false).unwrap_err();
    assert!(err.contains("non-zero"), "got: {err}");
    let err = ideogram46_snapback_rgb8(&engine, &px[..10], &px, 32, 32, 0.1, 1.0, 2.0, false)
        .unwrap_err();
    assert!(err.contains("expected width*height*3"), "got: {err}");
    let err = ideogram46_snapback_rgb8(&engine, &px, &px[..10], 32, 32, 0.1, 1.0, 2.0, false)
        .unwrap_err();
    assert!(err.contains("expected width*height*3"), "got: {err}");
    let err =
        ideogram46_snapback_rgb8(&engine, &px, &px, 32, 32, 256.0, 1.0, 2.0, false).unwrap_err();
    assert!(err.contains("change_thr"), "got: {err}");
    let err =
        ideogram46_snapback_rgb8(&engine, &px, &px, 32, 32, -1.0, 1.0, 2.0, false).unwrap_err();
    assert!(err.contains("change_thr"), "got: {err}");
    let err =
        ideogram46_snapback_rgb8(&engine, &px, &px, 32, 32, 0.1, f32::NAN, 2.0, false).unwrap_err();
    assert!(err.contains("blur_sigma"), "got: {err}");
    let err =
        ideogram46_snapback_rgb8(&engine, &px, &px, 32, 32, 0.1, 1.0, -1.0, false).unwrap_err();
    assert!(err.contains("feather_px"), "got: {err}");

    // Valid inputs but offline engine: graceful error, never a panic.
    let err = ideogram46_snapback_rgb8(&engine, &px, &px, 32, 32, 0.1, 1.0, 2.0, true).unwrap_err();
    assert!(
        err.contains("symbols unavailable") || err.contains("offline"),
        "graceful offline error expected, got: {err}"
    );
}

#[test]
fn snapback_live_against_libferrite_dit_when_present() {
    let engine = DynamicEngine::probe_auto();
    if engine.capabilities().engine_mode != ferrite_studio_core::ffi::EngineMode::Cuda
        || engine.ideogram46_symbols().is_err()
    {
        eprintln!("libferrite_dit.so without the ideogram46 group — live snapback skipped");
        return;
    }

    // Two distinct gradient frames at a small size; snapback must blend them without panicking.
    let w = 64u32;
    let h = 64u32;
    let out: Vec<u8> = (0..(w * h * 3))
        .map(|i| ((i % 251) as u8).wrapping_mul(3))
        .collect();
    let reference: Vec<u8> = (0..(w * h * 3))
        .map(|i| ((i % 199) as u8).wrapping_mul(5))
        .collect();

    let dst = ideogram46_snapback_rgb8(&engine, &out, &reference, w, h, 12.0, 1.5, 3.0, true)
        .expect("live snapback");
    assert_eq!(dst.len(), (w * h * 3) as usize);

    // Identical inputs with any positive threshold must snap back to (near-)identical pixels
    // (mean abs diff == 0 never crosses the threshold -> alpha == 0 -> dst == ref == out).
    let same = ideogram46_snapback_rgb8(&engine, &out, &out, w, h, 128.0, 1.0, 2.0, false)
        .expect("live self-snapback");
    assert_eq!(
        &same[..],
        &out[..],
        "self-snapback of identical frames must be identity"
    );
}

// ---------------------------------------------------------------------------
// 6. Generation routing wiring (offline: honest asset-missing errors)
// ---------------------------------------------------------------------------

#[test]
fn generate_routes_ideogram46_arch_and_fails_closed_offline() {
    let svc = offline_service();
    let recipe = ferrite_studio_core::recipe::FerriteRecipe {
        model: "ideogram-4.6-dev".into(),
        width: 1024,
        height: 1024,
        steps: 12,
        prompt: "a ferrite ideogram test frame".into(),
        ..Default::default()
    };

    // Offline engine: honest offline telemetry (never fakes CUDA latency), no panic.
    let resp = svc.generate(recipe.clone()).expect("offline generate");
    assert_eq!(
        resp.engine_mode,
        ferrite_studio_core::ffi::EngineMode::Offline
    );
    assert!(resp.elapsed_ms.is_none());

    // With a live library exporting the Ideogram group but no registered checkpoints, the
    // Ideogram branch fails closed with a clean MissingAsset error (VAE slot unregistered) —
    // never a FLUX-pipeline fallback.
    let engine = DynamicEngine::probe_auto();
    if engine.capabilities().has_ideogram46 {
        let svc = StudioService::with_engine(engine);
        // Register a fake DiT checkpoint so routing reaches the asset-resolution stage.
        svc.register_model_path(
            "ideogram-4.6-dev",
            "/tmp/fake-ideogram46-dit.safetensors".into(),
        );
        let err = svc.generate(recipe).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("ideogram-4.6-dev") || msg.contains("missing asset"),
            "fail-closed asset error expected, got: {msg}"
        );
    } else {
        eprintln!("no CUDA library with the ideogram46 group — live routing check skipped");
    }
}
