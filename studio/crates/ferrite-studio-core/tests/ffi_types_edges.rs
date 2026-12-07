//! FFI type-edge suite: exact `#[repr(C)]` layout locks, CPU-mirrored defaults,
//! `EngineMode` / `EngineCapabilities` serde invariants, and `DynamicEngine`
//! safe-failure behavior for unloadable library paths.
//!
//! Pure CPU: zero GPU/CUDA execution, zero fake local stubs, no `libferrite_dit`
//! load success expected anywhere. Complements `w2d_ffi_layout.rs` (which locks
//! the Wave 2-D ConceptAttention structs) without duplicating its assertions.

#![deny(clippy::all)]

use std::ffi::c_char;
use std::path::{Path, PathBuf};

use ferrite_studio_core::ffi::{
    CORE_KERNEL_EXPORTS, DynamicEngine, EngineCapabilities, EngineMode, FDIT_DESPIKE_ISOLATED_8N,
    FDIT_EDIT_BLEND_MULTIBAND, FDIT_LORA_ROUND_STOCHASTIC, FDIT_OPT_PRESET_V3_FAST,
    FDIT_OPT_PRESET_V41_LEGACY, FDIT_OPT_PRESET_V42_BALANCED, FDIT_OPT_PRESET_V42_LEICA_POP,
    FDIT_STOCK_AGX_NEUTRAL, FDIT_STOCK_COUNT, FditAlphaDecoderInfo, FditAlphaVaeTaps,
    FditDarkroomParams, FditEditComposeConfig, FditEditRoi, FditEditSeamMetrics, FditFaceRoi,
    FditForegroundMlConfig, FditLoraFoldOptions, FditLoraFoldStats, FditOpticalV4Config,
    FditRubricResult, FditSamplerConfig, FditSchedParams, FditSeedvr2OptConfig,
    FditVaeDespikeConfig, FfiError, platform_lib_filename,
};

// ---------------------------------------------------------------------------
// Temp-file hygiene: every scratch path is removed on drop, even on panic.
// ---------------------------------------------------------------------------

struct TempPaths(Vec<PathBuf>);

impl TempPaths {
    fn new() -> Self {
        Self(Vec::new())
    }

    fn track(&mut self, path: PathBuf) -> PathBuf {
        self.0.push(path.clone());
        path
    }
}

impl Drop for TempPaths {
    fn drop(&mut self) {
        // Reverse order: tracked children must be removed before their parent dirs.
        for path in self.0.iter().rev() {
            let _ = std::fs::remove_dir(path);
            let _ = std::fs::remove_file(path);
        }
    }
}

fn temp_root(tag: &str) -> PathBuf {
    let mut root = std::env::temp_dir();
    root.push(format!(
        "fdit-studio-ffi-edges-{}-{}-{}",
        tag,
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    root
}

// ---------------------------------------------------------------------------
// 1. `FditLoraFoldOptions` / `FditLoraFoldStats` layout + defaults.
// ---------------------------------------------------------------------------

#[test]
fn lora_fold_options_layout_and_defaults() {
    assert_eq!(std::mem::size_of::<FditLoraFoldOptions>(), 32);
    assert_eq!(std::mem::align_of::<FditLoraFoldOptions>(), 8);
    assert_eq!(std::mem::offset_of!(FditLoraFoldOptions, rounding_mode), 0);
    assert_eq!(std::mem::offset_of!(FditLoraFoldOptions, seed), 4);
    assert_eq!(
        std::mem::offset_of!(FditLoraFoldOptions, max_tile_bytes),
        24
    );

    let d = FditLoraFoldOptions::default();
    assert_eq!(d.rounding_mode, FDIT_LORA_ROUND_STOCHASTIC);
    assert_eq!(d.seed, 0);
    assert_eq!(d.allow_unmapped, 0);
    assert_eq!(d.verify_all_i8, 0);
    assert_eq!(d.force_cpu, 0);
    assert_eq!(d.num_threads, 0);
    assert_eq!(d.max_tile_bytes, 0);
}

#[test]
fn lora_fold_stats_layout_and_defaults() {
    assert_eq!(std::mem::size_of::<FditLoraFoldStats>(), 328);
    assert_eq!(std::mem::align_of::<FditLoraFoldStats>(), 8);
    assert_eq!(std::mem::offset_of!(FditLoraFoldStats, min_cos), 24);
    assert_eq!(std::mem::offset_of!(FditLoraFoldStats, out_size_bytes), 56);
    assert_eq!(std::mem::offset_of!(FditLoraFoldStats, peak_vram_bytes), 64);
    assert_eq!(std::mem::offset_of!(FditLoraFoldStats, error_msg), 72);

    let d = FditLoraFoldStats::default();
    // Perfect-match sentinel: unset stats report cosine similarity 1.0.
    assert_eq!(d.min_cos, 1.0);
    assert_eq!(d.mapped_count, 0);
    assert_eq!(d.unmapped_count, 0);
    assert_eq!(d.elapsed_ms, 0.0);
    assert_eq!(d.out_size_bytes, 0);
    assert_eq!(d.peak_vram_bytes, 0);
    assert_eq!(d.error_msg, [0 as c_char; 256]);
    assert_eq!(d.error_message(), "");
}

// ---------------------------------------------------------------------------
// 2. Optical-chain config structs (despike / SeedVR2 / V4 presets).
// ---------------------------------------------------------------------------

#[test]
fn vae_despike_config_defaults() {
    assert_eq!(std::mem::size_of::<FditVaeDespikeConfig>(), 52);
    assert_eq!(std::mem::align_of::<FditVaeDespikeConfig>(), 4);

    let d = FditVaeDespikeConfig::default();
    assert_eq!(d.mode, FDIT_DESPIKE_ISOLATED_8N);
    assert_eq!(d.input_is_linear, 0);
    assert_eq!(d.dgr_thresh, 14.0 / 255.0);
    assert_eq!(d.dgb_thresh, 6.0 / 255.0);
    assert_eq!(d.emerald_cos_min, 0.72);
    assert_eq!(d.emerald_vec_min, 0.055);
    assert_eq!(d.enable_oklab_impulse, 0);
    assert_eq!(d.oklab_ab_thresh, 0.018);
    assert_eq!(d.oklab_l_thresh, 0.055);
    assert_eq!(d.lip_guard_a, 0.058);
    assert_eq!(d.neighbor_spread_max, 0.0);
    assert_eq!(d.accent_chroma_tol, 0.025);
    assert_eq!(d.lin_emerald_thresh, 0.04);
}

#[test]
fn seedvr2_opt_config_defaults() {
    assert_eq!(std::mem::size_of::<FditSeedvr2OptConfig>(), 24);
    assert_eq!(std::mem::align_of::<FditSeedvr2OptConfig>(), 4);

    let d = FditSeedvr2OptConfig::default();
    assert_eq!(d.input_noise_scale, 0.0);
    assert_eq!(d.latent_noise_scale, 0.0);
    assert_eq!(d.latent_soft_knee_sigma, 0.0);
    assert_eq!(d.latent_soft_knee_width, 1.0);
    assert_eq!(d.resize_ar_strength, 0.85);
    assert_eq!(d.resize_linear_light, 1);
}

#[test]
fn optical_v4_config_preset_variants() {
    // Pointer-bearing struct: align 8 on every target we ship for.
    assert_eq!(std::mem::align_of::<FditOpticalV4Config>(), 8);
    assert_eq!(std::mem::offset_of!(FditOpticalV4Config, face_rois), 168);

    // `Default` mirrors the V4.2 balanced preset exactly.
    let balanced = FditOpticalV4Config::default();
    let explicit = FditOpticalV4Config::from_preset_cpu(FDIT_OPT_PRESET_V42_BALANCED);
    assert_eq!(balanced.enable_3dpop, explicit.enable_3dpop);
    assert_eq!(balanced.pop_strength, explicit.pop_strength);
    assert_eq!(balanced.rl_sigma, explicit.rl_sigma);

    // V3 fast trades Pop depth for a wider RL sigma.
    let v3 = FditOpticalV4Config::from_preset_cpu(FDIT_OPT_PRESET_V3_FAST);
    assert_eq!(v3.rl_sigma, 0.58);
    assert_eq!(v3.enable_3dpop, 1);
    assert_eq!(v3.pop_strength, 1.0);

    // Leica Pop preset swaps the B3/B4 kernels and toe/halo caps.
    let leica = FditOpticalV4Config::from_preset_cpu(FDIT_OPT_PRESET_V42_LEICA_POP);
    assert_eq!(leica.pop_k_b3, 0.4719);
    assert_eq!(leica.pop_k_b4, 0.1239);
    assert_eq!(leica.pop_toe_s, 0.0891);
    assert_eq!(leica.pop_halo_cap, 0.048);

    // Legacy V4.1 disables 3D-Pop entirely.
    let legacy = FditOpticalV4Config::from_preset_cpu(FDIT_OPT_PRESET_V41_LEGACY);
    assert_eq!(legacy.enable_3dpop, 0);
    assert_eq!(legacy.pop_strength, 0.0);
    assert_eq!(legacy.rl_sigma, 0.45);

    // Shared invariants across all presets.
    for cfg in [&balanced, &v3, &leica, &legacy] {
        assert_eq!(cfg.input_is_srgb, 0);
        assert_eq!(cfg.output_as_srgb, 0);
        assert_eq!(cfg.enable_despike, 1);
        assert_eq!(cfg.despike_dgr_thresh, 14.0 / 255.0);
        assert_eq!(cfg.face_rois, std::ptr::null());
        assert_eq!(cfg.num_face_rois, 0);
        assert_eq!(cfg.noise_seed, 101);
    }
}

// ---------------------------------------------------------------------------
// 3. Darkroom params: CPU mirror clamps + derives deterministically.
// ---------------------------------------------------------------------------

#[test]
fn darkroom_params_from_studio_cpu_clamps_and_derives() {
    assert_eq!(std::mem::size_of::<FditDarkroomParams>(), 96);
    assert_eq!(std::mem::align_of::<FditDarkroomParams>(), 8);
    assert_eq!(std::mem::offset_of!(FditDarkroomParams, lut), 64);

    // NaN inputs fall back to the calibrated constants.
    let nan =
        FditDarkroomParams::from_studio_cpu(f32::NAN, f32::NAN, f32::NAN, FDIT_STOCK_AGX_NEUTRAL);
    assert_eq!(nan.texture, 0.35);
    assert_eq!(nan.atmosphere, 0.30);
    assert_eq!(nan.film_grade, 0.35);

    // Out-of-range inputs clamp into [0, 1]; stock clamps into [0, COUNT-1].
    let hi = FditDarkroomParams::from_studio_cpu(2.0, -1.0, 0.5, FDIT_STOCK_COUNT + 7);
    assert_eq!(hi.texture, 1.0);
    assert_eq!(hi.atmosphere, 0.0);
    assert_eq!(hi.film_stock, FDIT_STOCK_COUNT - 1);

    // Derived channels are pure functions of the clamped sliders.
    let t = 0.4;
    let a = 0.25;
    let d = FditDarkroomParams::from_studio_cpu(t, a, 0.35, FDIT_STOCK_AGX_NEUTRAL);
    assert_eq!(d.high_boost, t * 0.55);
    assert_eq!(d.mid_atten, t * 0.14);
    assert_eq!(d.mid_chroma_atten, t * 0.18);
    assert_eq!(d.grain_strength, t * 0.012);
    assert_eq!(d.grain_softness, 0.25 + 0.25 * a);
    assert_eq!(d.bloom_strength, a * 0.42);
    assert_eq!(d.halation_strength, a * 0.28);
    assert_eq!(d.bloom_threshold, 0.72);
    assert_eq!(d.halation_threshold, 0.80);
    assert_eq!(d.strip_halo_rows, 112);
    assert_eq!(d.lut, std::ptr::null());
    assert_eq!(d.lut_strength, 0.0);
    assert_eq!(d.input_is_srgb, 0);
    assert_eq!(d.output_is_srgb, 1);
    assert_eq!(d.clamp_output, 1);

    // Derived `Default` equals the canonical studio mirror.
    let def = FditDarkroomParams::default();
    let canon = FditDarkroomParams::from_studio_cpu(0.35, 0.30, 0.35, FDIT_STOCK_AGX_NEUTRAL);
    assert_eq!(def.texture, canon.texture);
    assert_eq!(def.atmosphere, canon.atmosphere);
    assert_eq!(def.film_grade, canon.film_grade);
    assert_eq!(def.film_stock, canon.film_stock);
}

// ---------------------------------------------------------------------------
// 4. Edit-ops structs: ROI, compose config, seam metrics (+ serde).
// ---------------------------------------------------------------------------

#[test]
fn edit_roi_and_seam_metrics_layout() {
    assert_eq!(std::mem::size_of::<FditEditRoi>(), 52);
    assert_eq!(std::mem::align_of::<FditEditRoi>(), 4);

    assert_eq!(std::mem::size_of::<FditEditSeamMetrics>(), 56);
    assert_eq!(std::mem::align_of::<FditEditSeamMetrics>(), 8);
    assert_eq!(std::mem::offset_of!(FditEditSeamMetrics, sgr), 0);
    assert_eq!(
        std::mem::offset_of!(FditEditSeamMetrics, zero_ulp_diffs),
        48
    );

    let zeroed = FditEditSeamMetrics::default();
    assert_eq!(zeroed.sgr, 0.0);
    assert_eq!(zeroed.zero_ulp_diffs, 0);

    // Serde round-trip preserves every field exactly (bit-identical f32/u64).
    let sample = FditEditSeamMetrics {
        sgr: 0.125,
        delta_e_mean: 1.5,
        delta_e_p90: 3.25,
        hf_ratio: 0.875,
        eac_cos: -0.5,
        ncc_mirror: 0.99,
        color_gain_l: 1.1,
        color_shift_l: 0.02,
        color_shift_a: -0.01,
        color_shift_b: 0.03,
        grain_added_sigma: 0.012,
        zero_ulp_diffs: u64::MAX >> 1,
    };
    let json = serde_json::to_string(&sample).expect("serialize seam metrics");
    let back: FditEditSeamMetrics = serde_json::from_str(&json).expect("deserialize seam metrics");
    assert_eq!(back.sgr, sample.sgr);
    assert_eq!(back.eac_cos, sample.eac_cos);
    assert_eq!(back.zero_ulp_diffs, sample.zero_ulp_diffs);
}

#[test]
fn edit_compose_config_defaults() {
    assert_eq!(std::mem::size_of::<FditEditComposeConfig>(), 96);
    assert_eq!(std::mem::align_of::<FditEditComposeConfig>(), 4);

    let d = FditEditComposeConfig::default();
    assert_eq!(d.blend_mode, FDIT_EDIT_BLEND_MULTIBAND);
    assert_eq!(d.input_is_srgb, 1);
    assert_eq!(d.enable_color_match, 1);
    assert_eq!(d.color_ring_px, 32);
    assert_eq!(d.color_decay_px, 256.0);
    assert_eq!(d.color_gain_min, 0.70);
    assert_eq!(d.color_gain_max, 1.45);
    assert_eq!(d.enable_dp_seam, 1);
    assert_eq!(d.seam_band_px, 24);
    assert_eq!(d.seam_grad_weight, 2.0);
    assert_eq!(d.hf_feather_px, 6.0);
    assert_eq!(d.mf_feather_px, 18.0);
    assert_eq!(d.lf_feather_px, 64.0);
    assert_eq!(d.num_levels, 0);
    assert_eq!(d.poisson_gamma_max, 0.015);
    assert_eq!(d.poisson_vcycles, 2);
    assert_eq!(d.poisson_mixed_grad, 0);
    assert_eq!(d.enable_grain_match, 1);
    assert_eq!(d.grain_flat_grad_thr, 0.025);
    assert_eq!(d.grain_seed, 101);
    // Sentinel -1 pads mean "derive from ROI geometry".
    assert_eq!((d.pad_l, d.pad_r, d.pad_t, d.pad_b), (-1, -1, -1, -1));
}

// ---------------------------------------------------------------------------
// 5. Alpha-matting structs + face ROI + sampler/sched + rubric layouts.
// ---------------------------------------------------------------------------

#[test]
fn alpha_structs_layout_and_defaults() {
    assert_eq!(std::mem::size_of::<FditFaceRoi>(), 24);
    assert_eq!(std::mem::align_of::<FditFaceRoi>(), 4);

    assert_eq!(std::mem::size_of::<FditAlphaDecoderInfo>(), 96);
    assert_eq!(std::mem::align_of::<FditAlphaDecoderInfo>(), 8);
    assert_eq!(
        std::mem::offset_of!(FditAlphaDecoderInfo, weights_vram_bytes),
        72
    );

    // Pointer-array taps struct is pointer-width dependent; lock on LP64.
    #[cfg(target_pointer_width = "64")]
    {
        assert_eq!(std::mem::size_of::<FditAlphaVaeTaps>(), 128);
        assert_eq!(std::mem::align_of::<FditAlphaVaeTaps>(), 8);
    }

    let taps = FditAlphaVaeTaps::default();
    assert!(taps.rgb_conv_in.is_null());
    assert_eq!(taps.taps_are_device, 0);

    let info = FditAlphaDecoderInfo::default();
    assert_eq!(info.stage_channels, [0; 5]);
    assert_eq!(info.stage_gates, [0.0; 5]);
    assert_eq!(info.weights_vram_bytes, 0);

    assert_eq!(std::mem::size_of::<FditForegroundMlConfig>(), 32);
    let ml = FditForegroundMlConfig::default();
    assert_eq!(ml.input_is_srgb, 1);
    assert_eq!(ml.reg_eps, 1e-5);
    assert_eq!(ml.grad_weight, 1.0);
    assert_eq!(ml.solid_thresh, 0.999);
    assert_eq!(ml.n_small_iters, 16);
    assert_eq!(ml.n_big_iters, 2);
    assert_eq!(ml.small_size, 32);
    assert_eq!(ml.sor_omega, 1.0);
}

#[test]
fn sched_sampler_and_rubric_layouts() {
    assert_eq!(std::mem::size_of::<FditSchedParams>(), 136);
    assert_eq!(std::mem::align_of::<FditSchedParams>(), 8);
    assert_eq!(std::mem::offset_of!(FditSchedParams, denoise), 16);
    assert_eq!(std::mem::offset_of!(FditSchedParams, tan_two_stage), 64);
    assert_eq!(std::mem::offset_of!(FditSchedParams, sigma_max), 128);

    let sched = FditSchedParams::default();
    assert_eq!(sched.steps, 20);
    assert_eq!((sched.lat_h, sched.lat_w), (64, 64));
    assert_eq!(sched.apply_flux_shift, -1);
    assert_eq!(sched.denoise, 1.0);
    assert_eq!(sched.beta_alpha, 0.6);
    assert_eq!(sched.tan_slope, 0.35);
    assert_eq!(sched.tan_pivot, 0.55);
    assert_eq!(sched.lq_threshold, 0.025);
    assert_eq!(sched.sigma_min, 0.01);
    assert_eq!(sched.sigma_max, 1.0);

    assert_eq!(std::mem::size_of::<FditSamplerConfig>(), 48);
    assert_eq!(std::mem::align_of::<FditSamplerConfig>(), 8);
    let cfg = FditSamplerConfig::default();
    assert_eq!(cfg.res2m_bootstrap_2s, 0);
    assert_eq!(cfg.res2s_c2, 0.5);
    assert_eq!(cfg.er_sde_max_stage, 3);
    assert_eq!(cfg.er_sde_s_noise, 1.0);
    assert_eq!(cfg.er_sde_stop_sigma, 0.15);
    assert_eq!(cfg.ge_gamma, 1.75);

    // Darkroom rubric: all-default zeroes except nothing special; layout locked.
    assert_eq!(std::mem::size_of::<FditRubricResult>(), 80);
    assert_eq!(std::mem::align_of::<FditRubricResult>(), 8);
    let rub = FditRubricResult::default();
    assert_eq!(rub.src_psd_beta, 0.0);
    assert_eq!(rub.pass_all, 0);
}

// ---------------------------------------------------------------------------
// 6. `EngineMode` / `EngineCapabilities` serde + equality invariants.
// ---------------------------------------------------------------------------

#[test]
fn engine_mode_serde_and_equality() {
    // Lowercase rename_all contract shared with the HTTP API.
    assert_eq!(
        serde_json::to_string(&EngineMode::Cuda).expect("serialize Cuda"),
        "\"cuda\""
    );
    assert_eq!(
        serde_json::to_string(&EngineMode::Offline).expect("serialize Offline"),
        "\"offline\""
    );
    assert_eq!(
        serde_json::from_str::<EngineMode>("\"cuda\"").expect("parse cuda"),
        EngineMode::Cuda
    );
    assert_eq!(
        serde_json::from_str::<EngineMode>("\"offline\"").expect("parse offline"),
        EngineMode::Offline
    );

    // Round-trip + Copy/Clone/equality semantics.
    for mode in [EngineMode::Cuda, EngineMode::Offline] {
        let json = serde_json::to_string(&mode).expect("serialize mode");
        let back: EngineMode = serde_json::from_str(&json).expect("deserialize mode");
        assert_eq!(back, mode);
        let cloned = mode; // Copy
        assert_eq!(cloned, mode);
    }
    assert_ne!(EngineMode::Cuda, EngineMode::Offline);
}

#[test]
fn engine_capabilities_offline_and_serde() {
    let caps =
        EngineCapabilities::offline(vec!["/tmp/a".to_string()], Some("probe failed".to_string()));
    assert_eq!(caps.engine_mode, EngineMode::Offline);
    assert_eq!(caps.library_path, None);
    assert_eq!(caps.load_error.as_deref(), Some("probe failed"));
    assert_eq!(caps.searched_paths, vec!["/tmp/a".to_string()]);
    assert!(!caps.core_dit);
    assert!(!caps.qwen3_te);
    assert!(!caps.vae_ext);
    assert!(!caps.darkroom_fx);
    assert!(!caps.lora_fold);
    assert!(!caps.optical_v4);
    assert!(!caps.samplers);
    assert!(!caps.edit_ops);
    assert!(!caps.alpha_matting);
    assert_eq!(caps.nvfp4_hw_supported, None);
    assert_eq!(caps.resolved_core_kernels, 0);
    assert_eq!(caps.total_core_kernels, CORE_KERNEL_EXPORTS.len());
    assert!(!CORE_KERNEL_EXPORTS.is_empty());
    assert_eq!(caps.platform_library_name, platform_lib_filename());

    // Serde round-trip is lossless.
    let json = serde_json::to_string(&caps).expect("serialize caps");
    let back: EngineCapabilities = serde_json::from_str(&json).expect("deserialize caps");
    assert_eq!(back.engine_mode, caps.engine_mode);
    assert_eq!(back.load_error, caps.load_error);
    assert_eq!(back.total_core_kernels, caps.total_core_kernels);
    assert_eq!(back.platform_library_name, caps.platform_library_name);

    // `#[serde(default)]` optional capability flags deserialize when absent.
    let minimal = serde_json::json!({
        "engine_mode": "offline",
        "library_path": null,
        "load_error": null,
        "searched_paths": [],
        "core_dit": false,
        "qwen3_te": false,
        "vae_ext": false,
        "darkroom_fx": false,
        "lora_fold": false,
        "nvfp4_hw_supported": null,
        "resolved_core_kernels": 0,
        "total_core_kernels": 0,
        "platform_library_name": "libferrite_dit.so",
    });
    let parsed: EngineCapabilities = serde_json::from_value(minimal).expect("parse minimal caps");
    assert!(!parsed.optical_v4);
    assert!(!parsed.samplers);
    assert!(!parsed.edit_ops);
    assert!(!parsed.alpha_matting);
}

// ---------------------------------------------------------------------------
// 7. `DynamicEngine` safe failure paths (never panics, always degrades offline).
// ---------------------------------------------------------------------------

fn assert_offline_with_error(eng: &DynamicEngine, expected_searched: &str) {
    assert!(!eng.is_online());
    assert_eq!(eng.capabilities().engine_mode, EngineMode::Offline);
    assert_eq!(eng.capabilities().library_path, None);
    assert!(
        eng.capabilities().load_error.is_some(),
        "offline engine must carry a load/search error message"
    );
    assert!(
        eng.capabilities()
            .searched_paths
            .iter()
            .any(|p| p == expected_searched),
        "searched paths must include the probed path: {:?}",
        eng.capabilities().searched_paths
    );
    // Every capability accessor fails cleanly with `FfiError::Offline`.
    assert!(matches!(eng.core_dit(), Err(FfiError::Offline(_))));
    assert!(matches!(eng.qwen3_te(), Err(FfiError::Offline(_))));
    assert!(matches!(eng.vae_ext(), Err(FfiError::Offline(_))));
    assert!(matches!(eng.darkroom_fx(), Err(FfiError::Offline(_))));
    assert!(matches!(eng.lora_fold(), Err(FfiError::Offline(_))));
    assert!(matches!(eng.optical_v4(), Err(FfiError::Offline(_))));
    assert!(matches!(eng.samplers(), Err(FfiError::Offline(_))));
    assert!(matches!(eng.edit_ops(), Err(FfiError::Offline(_))));
    assert!(matches!(eng.alpha_matting(), Err(FfiError::Offline(_))));
}

#[test]
fn dynamic_engine_nonexistent_path_fails_offline() {
    let missing = temp_root("missing").join("does_not_exist.so");
    let eng = DynamicEngine::probe_explicit(&missing);
    assert_offline_with_error(&eng, &missing.to_string_lossy());
}

#[test]
fn dynamic_engine_empty_path_fails_offline() {
    let eng = DynamicEngine::probe_explicit(Path::new(""));
    // `dlopen("")` may succeed on some platforms (returning a handle with zero
    // recognized `fdit_*` exports), so the failure surfaces either as an offline
    // load error or as a missing-capability error — never as a panic or online mode.
    assert!(!eng.is_online());
    assert_eq!(eng.capabilities().engine_mode, EngineMode::Offline);
    assert!(eng.capabilities().load_error.is_some());
    assert!(eng.core_dit().is_err());
}

#[test]
fn dynamic_engine_directory_path_fails_offline() {
    let mut guard = TempPaths::new();
    let dir = temp_root("dirpath");
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let tracked = guard.track(dir.clone());

    let eng = DynamicEngine::probe_explicit(&tracked);
    assert_offline_with_error(&eng, &tracked.to_string_lossy());

    drop(guard);
    assert!(
        !tracked.exists(),
        "temp dir must be cleaned up by the Drop guard"
    );
    drop(dir);
}

#[test]
fn dynamic_engine_nonelf_dummy_fails_offline() {
    let mut guard = TempPaths::new();
    let root = temp_root("dummy");
    std::fs::create_dir_all(&root).expect("create temp root");
    guard.track(root.clone());

    let dummy = root.join("not_an_elf.so");
    std::fs::write(
        &dummy,
        b"\x00\x01\x02\x03 definitely not an ELF shared object",
    )
    .expect("write dummy file");
    let tracked = guard.track(dummy.clone());

    let eng = DynamicEngine::probe_explicit(&tracked);
    assert_offline_with_error(&eng, &tracked.to_string_lossy());

    drop(guard);
    assert!(
        !tracked.exists(),
        "dummy file must be cleaned up by the Drop guard"
    );
}
