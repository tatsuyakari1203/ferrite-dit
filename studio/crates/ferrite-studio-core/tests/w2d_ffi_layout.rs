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
