#ifndef FERRITE_DIT_OPTICAL_LATENTS_H
#define FERRITE_DIT_OPTICAL_LATENTS_H

/*
 * Ferrite-DiT Wave 2-C — Native C++/CUDA Training-Free Optical Latent Controls:
 *   1. P2 FK Steering: early-step x0_hat Tweedie/RF projection, 4-potential latent scorer
 *      (< 0.12 ms / particle, 0 extra NFE, 0 external reward weights), multi-particle
 *      Z-score + Feynman-Kac potential & systematic resampling + async D2D particle gather.
 *   2. P1 FluxSpace: 2-pass Modified Gram-Schmidt orthogonalized concept subspace builder
 *      + norm-preserving, content-token-only BF16 steering (< 0.03 ms, 0-ULP special tokens).
 *   3. P4 ConceptAttention (standalone kernels): zero-pollution per-pixel softmax concept
 *      map accumulator, edge-preserving O(N) He-Sun-Tang Guided Filter upsample, and
 *      BlazeFace + Concept zone mask fusion.
 *
 * Portable C11 / C++17 header compatible with MSVC (/W4, DLL import/export), GCC, and Clang.
 * Guarantees: zero atomicAdd, STACK:0 LOCAL:0, NaN/+/-Inf safe, CUDA-Graph safe with caller
 * scratch, [0,0,0] B VRAM leak.
 */
#include <stddef.h>
#include <stdint.h>
#include <cuda_runtime.h>

#ifndef FDIT_API
  #ifdef _WIN32
    #ifdef FERRITE_DIT_BUILD_DLL
      #define FDIT_API __declspec(dllexport)
    #else
      #define FDIT_API __declspec(dllimport)
    #endif
  #else
    #define FDIT_API __attribute__((visibility("default")))
  #endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ---- FK Steering potential & resampling modes ---- */
#define FDIT_FK_POTENTIAL_INSTANT    0  /* G_t = exp(lambda * R_t) */
#define FDIT_FK_POTENTIAL_DIFF       1  /* G_t = exp(lambda * (R_t - R_{t-1})) */
#define FDIT_FK_POTENTIAL_MAX        2  /* G_t = exp(lambda * max(R_t, R_{t-1})) */

#define FDIT_FK_RESAMPLE_SYSTEMATIC  0  /* Low-variance systematic resampling (default) */
#define FDIT_FK_RESAMPLE_ARGMAX      1  /* Greedy Best-of-N (all ancestors = argmax) */
#define FDIT_FK_RESAMPLE_MULTINOMIAL 2  /* Independent inverse-CDF resampling */

#define FDIT_FK_MAX_PARTICLES        256
#define FDIT_FK_DEV_SCORE_FLOATS     8

#define FDIT_FLUXSPACE_MAX_AXES      16
#define FDIT_CONCEPT_MAX_CONCEPTS    16

typedef struct FditFkConfig {
    float   w_spec;             /* Default 0.30f: 3-level Haar 1/f^beta spectral balance */
    float   w_firefly;          /* Default 0.25f: channel-outlier spike + dark flat var */
    float   w_struct;           /* Default 0.25f: top-30% Sobel structure-tensor coherence */
    float   w_dyn;              /* Default 0.20f: p05-p95 dynamic span + 4x4 edge entropy */
    float   w_ext_reward;       /* Default 0.00f: optional external optical/text reward weight */
    float   spike_z_thr;        /* Default 4.50f: outlier |z-mu|/sigma threshold */
    float   flat_var_weight;    /* Default 1.00f: weight on bottom-20% 3x3 dark variance */
    float   target_log_r01;     /* Default -0.35f: target log(E_fine / E_mid) (1/f^beta) */
    float   target_log_r12;     /* Default -0.35f: target log(E_mid / E_coarse) */
    float   dyn_span_scale;     /* Default 2.50f: soft saturation scale for (p95 - p05) */
    float   lambda;             /* Default 2.00f: FK inverse temperature in exp(lambda * R) */
    float   ess_threshold_frac; /* Default 0.70f: resample only if ESS / K < frac (<=0 always) */
    int32_t potential_mode;     /* FDIT_FK_POTENTIAL_{INSTANT, DIFF, MAX} */
    int32_t resample_mode;      /* FDIT_FK_RESAMPLE_{SYSTEMATIC, ARGMAX, MULTINOMIAL} */
} FditFkConfig;

typedef struct FditFkPotentials {
    float p_spec;               /* 3-level Haar pyramid 1/f^beta balance (higher = better) */
    float p_firefly;            /* Negated channel outlier + dark-flat variance (higher = cleaner) */
    float p_struct;             /* Top-30% Sobel structure-tensor coherence [0, 1] */
    float p_dyn;                /* Dynamic range span + 4x4 spatial edge entropy */
    float raw_weighted;         /* Un-normalized weighted sum of the 4 potentials */
    float spike_mean;           /* Diagnostic: mean max(0, |z-mu|/sigma - thr)^2 */
    float dyn_span;             /* Diagnostic: p95(Y) - p05(Y) proxy luminance span */
    float edge_entropy;         /* Diagnostic: normalized 4x4 edge spatial entropy [0, 1] */
} FditFkPotentials;

/* ---- 1. P2 Training-Free Early-Step FK Steering ---- */

/* Populate default production configuration per FM-32 spec (0.30/0.25/0.25/0.20, thr=4.5). */
FDIT_API void fdit_fk_default_config(FditFkConfig* out_cfg);

/* Exact 256-byte-aligned device scratch bytes needed by fdit_fk_score_latent_f32.
 * Returns 0 on invalid dimensions. */
FDIT_API size_t fdit_fk_scratch_bytes(int32_t channels, int32_t lat_h, int32_t lat_w);

/* Tweedie / Rectified-Flow clean latent estimate: x0_hat = z_t - sigma_t * vel (0 extra NFE).
 *   - vel_ptr: BF16 when vel_is_f32 == 0, FP32 when vel_is_f32 != 0.
 *   - Safe for exact in-place out_x0_f32 == z_t_f32. NaN/+/-Inf sanitized to finite. */
FDIT_API int32_t fdit_fk_x0_hat_f32(
    const float* z_t_f32,
    const void* vel_ptr,
    int32_t vel_is_f32,
    float sigma_t,
    float* out_x0_f32,
    int64_t n,
    cudaStream_t stream);

/* Score a single NCHW [channels, lat_h, lat_w] FP32 x0_hat latent (< 0.12 ms @ 128x64x64).
 *   - lum_weights_dev_f32: optional [channels] FP32 device vector (NULL -> uniform 1/sqrt(C)).
 *   - cfg: optional (NULL -> defaults).
 *   - scratch_dev: optional (>= fdit_fk_scratch_bytes); NULL auto-allocates with 0 B leak.
 *   - out_scores_dev_f32: optional [8] FP32 device buffer (same field order as FditFkPotentials).
 *   - out_host: optional host struct (syncs stream only when non-NULL or scratch_dev == NULL).
 *   - At least one of out_scores_dev_f32 or out_host must be non-NULL.
 *   - Zero host sync & CUDA-Graph capturable when scratch_dev != NULL && out_host == NULL! */
FDIT_API int32_t fdit_fk_score_latent_f32(
    const float* x0_hat_f32,
    const float* lum_weights_dev_f32,
    int32_t channels,
    int32_t lat_h,
    int32_t lat_w,
    const FditFkConfig* cfg,
    void* scratch_dev,
    size_t scratch_bytes,
    float* out_scores_dev_f32,
    FditFkPotentials* out_host,
    cudaStream_t stream);

/* Pure-CPU deterministic multi-particle Z-score & Feynman-Kac potential resampling (1..256).
 *   - potentials_k: [K] evaluated potentials at current step.
 *   - ext_rewards_opt_k: optional [K] external optical/CLIP/text rewards (NULL to omit).
 *   - prev_rewards_opt_k: optional [K] previous-step combined Z-score rewards for DIFF/MAX modes.
 *   - out_rewards_k: optional [K] combined Z-score rewards R_i.
 *   - out_weights_k: optional [K] normalized softmax FK weights w_i (sum == 1).
 *   - out_ancestor_idx_k: optional [K] resampled parent indices in [0, K). If ESS/K >= threshold
 *     (and mode != ARGMAX), writes identity [0, 1, ..., K-1] and sets *out_did_resample_opt = 0.
 *   - out_best_idx: optional argmax_i R_i (for sequential K-particle Best-of-N selection).
 *   - out_ess_opt: optional effective sample size 1 / sum(w_i^2) in [1, K].
 *   - out_did_resample_opt: optional flag (1 if resampled, 0 if skipped due to high ESS). */
FDIT_API int32_t fdit_fk_select_and_resample(
    const FditFkPotentials* potentials_k,
    const float* ext_rewards_opt_k,
    const float* prev_rewards_opt_k,
    int32_t num_particles,
    const FditFkConfig* cfg,
    uint64_t rng_seed,
    float* out_rewards_k,
    float* out_weights_k,
    int32_t* out_ancestor_idx_k,
    int32_t* out_best_idx,
    float* out_ess_opt,
    int32_t* out_did_resample_opt);

/* Async D2D particle latent gather: dst[i] = src[ancestor_idx_host[i]] for i in [0, K).
 * Fails closed (-2) if any dst buffer aliases a different src buffer still needed as a source,
 * or partially overlaps another buffer. Skips no-op self-copies when dst[i] == src[anc[i]]. */
FDIT_API int32_t fdit_fk_gather_particles_f32(
    const float* const* src_particles_dev,
    float* const* dst_particles_dev,
    const int32_t* ancestor_idx_host,
    int32_t num_particles,
    int64_t elems_per_particle,
    cudaStream_t stream);

/* ---- 2. P1 FluxSpace Orthogonalized Concept Subspace Steering ---- */

/* In-place 2-pass Modified Gram-Schmidt (FP64 accumulation) producing mutually orthogonal
 * unit-norm steering axes [num_axes, dim] FP32 (num_axes in [1, 16]).
 * Degenerate / collinear axes with residual norm <= eps are zeroed cleanly.
 * If is_device_ptr != 0, copies/orthogonalizes with synchronized stream (or CPU when 0). */
FDIT_API int32_t fdit_fluxspace_orthogonalize_f32(
    float* axes_f32,
    int32_t num_axes,
    int32_t dim,
    int32_t is_device_ptr,
    float eps,
    int32_t* out_rank,
    cudaStream_t stream);

/* Norm-preserving, content-token-only BF16 concept vector steering (< 0.03 ms, CUDA-Graph safe!).
 *   - x_in_bf16 / x_out_bf16: [seq_len, dim] packed BF16 (device). Safe for exact in-place.
 *   - axes_dev_f32: [num_axes, dim] orthogonalized FP32 unit axes (device, num_axes in [1, 16]).
 *   - alphas_host_f32: [num_axes] steering strengths on HOST (passed by value into kernel ->
 *     zero host sync, CUDA-Graph capturable!). Clamped to [-max_alpha_abs, +max_alpha_abs].
 *   - content_mask_opt_dev: optional [seq_len] uint8 mask (device; 0 = special token, 0-ULP copy!).
 *   - [start_tok, end_tok): inclusive-start / exclusive-end content range (end_tok <= 0 -> seq_len).
 *     Tokens outside [start_tok, end_tok) or with content_mask[t]==0 are copied 0-ULP bit-exact!
 *   - preserve_norm: != 0 rescales steered token back to exact input L2 norm ||x||_2.
 *   - ortho_project: != 0 projects each axis orthogonal to x_hat (geodesic tangent steering!).
 *   - max_alpha_abs: <= 0 defaults to 0.15f (per FM-32 spec). */
FDIT_API int32_t fdit_fluxspace_steer_bf16(
    const void* x_in_bf16,
    void* x_out_bf16,
    const float* axes_dev_f32,
    const float* alphas_host_f32,
    const uint8_t* content_mask_opt_dev,
    int32_t seq_len,
    int32_t dim,
    int32_t num_axes,
    int32_t start_tok,
    int32_t end_tok,
    int32_t preserve_norm,
    int32_t ortho_project,
    float max_alpha_abs,
    cudaStream_t stream);

/* ---- 3. P4 ConceptAttention Standalone Zero-Mask Kernels ---- */

/* Accumulate per-pixel softmax concept attention maps across denoising steps & tapped blocks.
 *   - img_out_bf16: [n_img, dim] BF16 attention output for image tokens (device).
 *   - concept_out_bf16: [num_concepts, dim] BF16 pooled concept vectors (device, C in [1, 16]).
 *   - accum_f32: [num_concepts, n_img] FP32 running accumulator (device).
 *   - temperature: softmax tau (<= 0 defaults to 0.07f; similarity is cosine when cosine_sim != 0
 *     else dot / sqrt(dim)).
 *   - step_weight: positive accumulation weight (accum = reset ? w*p : accum + w*p).
 *   - 100% async & CUDA-Graph safe! */
FDIT_API int32_t fdit_concept_score_accum_bf16(
    const void* img_out_bf16,
    const void* concept_out_bf16,
    float* accum_f32,
    int32_t n_img,
    int32_t num_concepts,
    int32_t dim,
    float temperature,
    float step_weight,
    int32_t cosine_sim,
    int32_t reset_accum,
    cudaStream_t stream);

/* Exact 256-byte-aligned device scratch bytes for fdit_concept_guided_upsample_f32. */
FDIT_API size_t fdit_concept_guided_scratch_bytes(int32_t out_w, int32_t out_h);

/* Edge-preserving He-Sun-Tang Guided Filter upsample of latent concept map [low_h, low_w] F32
 * to full image resolution [out_h, out_w] F32 guided by packed HWC [out_h, out_w, 3] RGB F32.
 *   - radius: box radius in [1, 64] (<= 0 defaults to 16).
 *   - eps: regularization (<= 0 defaults to 1e-3f).
 *   - scratch_dev: optional (>= fdit_concept_guided_scratch_bytes); CUDA-Graph safe when provided! */
FDIT_API int32_t fdit_concept_guided_upsample_f32(
    const float* low_mask_f32,
    int32_t low_w,
    int32_t low_h,
    const float* guide_rgb_f32,
    int32_t out_w,
    int32_t out_h,
    int32_t radius,
    float eps,
    float* out_mask_f32,
    void* scratch_dev,
    size_t scratch_bytes,
    cudaStream_t stream);

/* Fuse BlazeFace face_roi masks with ConceptAttention zone maps (nullable inputs treated as 0):
 *   out_skin      = clamp01(max(face_skin, concept_weight * concept_face * (1 - face_eyes)))
 *   out_eyes_hair = clamp01(max(face_eyes, concept_hair_eyes))
 * Default concept_weight <= 0 -> 0.70f. Either output pointer may be NULL. CUDA-Graph safe! */
FDIT_API int32_t fdit_concept_fuse_face_masks_f32(
    const float* face_skin_opt_f32,
    const float* face_eyes_opt_f32,
    const float* concept_face_opt_f32,
    const float* concept_hair_eyes_opt_f32,
    float* out_skin_opt_f32,
    float* out_eyes_hair_opt_f32,
    int64_t n_px,
    float concept_weight,
    cudaStream_t stream);

/* ---- 4. Wave 2-D: Native FditFlux3Engine ConceptAttention Probe Wiring ---- */

struct FditFlux3Engine;

#define FDIT_CONCEPT_MODE_PROMPT_SPANS 0  /* Mode A: in-prompt token spans [start, end), 0 extra QKV FLOPs */
#define FDIT_CONCEPT_MODE_DETACHED     1  /* Mode B: detached concept embeddings, zero prompt pollution */
#define FDIT_CONCEPT_MAX_DETACHED_TOK  64 /* Max total detached concept tokens across all concepts */

#define FDIT_CONCEPT_NORM_MEAN         0  /* Divide accumulated map by total tap weight (per-px sum == 1) */
#define FDIT_CONCEPT_NORM_RAW_SUM      1  /* Return raw weighted sum without division */
#define FDIT_CONCEPT_NORM_MINMAX       2  /* Per-concept [0, 1] min-max stretch after mean normalization */

typedef struct FditConceptConfig {
    int32_t  mode;                                   /* FDIT_CONCEPT_MODE_{PROMPT_SPANS, DETACHED} */
    int32_t  num_concepts;                           /* Active concepts in [1, FDIT_CONCEPT_MAX_CONCEPTS] */
    int32_t  span_starts[FDIT_CONCEPT_MAX_CONCEPTS]; /* Inclusive token start per concept (>= 0) */
    int32_t  span_ends[FDIT_CONCEPT_MAX_CONCEPTS];   /* Exclusive token end per concept (> start) */
    uint64_t layer_mask;                             /* Bitmask of tapped blocks (0 = arch default:
                                                      *   FLUX.3: single_blocks {10, 12, 14, 16, 18}
                                                      *   FLUX.2: double_blocks 2..4 (4B) / 3..7 (9B)) */
    float    t_min;                                  /* Inclusive min timestep to record (default 0.0f) */
    float    t_max;                                  /* Inclusive max timestep (default 0.95f; 0 w/ t_min=0 -> all) */
    float    temperature;                            /* Softmax temperature tau (0 -> 0.07f; else >= 1e-4f) */
    float    step_weight;                            /* Per-tapped-block accumulation weight (0 -> 1.0f; else > 0) */
    int32_t  cosine_sim;                             /* 1 = L2 cosine sim (default), 0 = scaled dot / sqrt(H) */
} FditConceptConfig;

typedef struct FditConceptStats {
    int32_t  enabled;           /* 1 if ConceptAttention probing is enabled, else 0 */
    int32_t  mode;              /* Active FDIT_CONCEPT_MODE_* */
    int32_t  num_concepts;      /* Active concept count (0 when disabled) */
    int32_t  lat_h;             /* Last accumulated latent height (0 if none yet) */
    int32_t  lat_w;             /* Last accumulated latent width (0 if none yet) */
    int32_t  accum_steps;       /* Forward calls that accumulated >= 1 tapped block */
    int32_t  accum_taps;        /* Total (step * tapped_block) accumulations since reset */
    float    total_weight;      /* Sum of step_weight across all accum_taps */
    uint64_t effective_mask;    /* Resolved tapped block bitmask */
    size_t   extra_vram_bytes;  /* Exact VRAM allocated for ConceptAttention (0 when disabled!) */
} FditConceptStats;

/* Populate calibrated production defaults (Mode A, auto layer_mask=0, t in [0.0, 0.95],
 * temperature=0.07f, step_weight=1.0f, cosine_sim=1). Safe on NULL. */
FDIT_API void fdit_concept_default_config(FditConceptConfig* out_cfg);

/* Enable or reconfigure zero-pollution ConceptAttention probing on a FLUX.2 or FLUX.3 engine.
 *   - Pass cfg == NULL to disable and free all ConceptAttention VRAM (identical to clear).
 *   - Mode A (PROMPT_SPANS): spans index active prompt [0, txt_len) in fdit_flux3_forward().
 *     If any span_end > txt_len during forward, fdit_flux3_forward() fails closed (-7).
 *   - Mode B (DETACHED): detached_txt_bf16 holds [detached_len, txt_in_dim] packed BF16 embeddings
 *     (host when is_device_ptr == 0, device when != 0; detached_len in [1, 64]).
 *     Every span must satisfy 0 <= span_starts[c] < span_ends[c] <= detached_len.
 *   - Strong failure guarantee: invalid arguments (0/>16 concepts, OOB layer_mask bit, NaN/Inf,
 *     t_min > t_max, bad spans, overlapping device buffer) or allocation errors return negative
 *     error code with 0 leaked VRAM and prior active state preserved. */
FDIT_API int32_t fdit_flux3_concept_enable(
    struct FditFlux3Engine* engine,
    const FditConceptConfig* cfg,
    const void* detached_txt_bf16,
    int32_t detached_len,
    int32_t is_device_ptr,
    cudaStream_t stream);

/* Zero accumulated concept maps and reset step/tap counters while keeping probe buffers allocated.
 * Returns -1 on NULL engine, -3 if disabled. */
FDIT_API int32_t fdit_flux3_concept_reset(
    struct FditFlux3Engine* engine,
    cudaStream_t stream);

/* Disable ConceptAttention probing and release ALL extra VRAM back to 0 B (safe on NULL).
 * Restores exact 0-ULP bit-exact forward bypass! */
FDIT_API void fdit_flux3_concept_clear(struct FditFlux3Engine* engine);

/* Query active ConceptAttention configuration, tap counters, and exact extra VRAM footprint. */
FDIT_API int32_t fdit_flux3_concept_get_stats(
    const struct FditFlux3Engine* engine,
    FditConceptStats* out_stats);

/* Read normalized latent concept saliency maps [num_concepts, lat_h, lat_w] FP32 (contiguous).
 *   - out_is_device == 0: copies to host out_maps_f32 (synchronizes stream, 0 extra GPU alloc).
 *   - out_is_device != 0: normalizes asynchronously into 4-B aligned device out_maps_f32
 *     (CUDA-Graph safe; rejects overlap with internal accumulator buffer with -2).
 *   - out_elems must be >= (size_t)num_concepts * lat_h * lat_w.
 *   - norm_mode: FDIT_CONCEPT_NORM_{MEAN (0), RAW_SUM (1), MINMAX (2)}.
 *   - Returns 0 on success, -1 NULL, -2 bad arg/size/overlap, -3 disabled, -4 zero taps yet. */
FDIT_API int32_t fdit_flux3_concept_get_maps_f32(
    const struct FditFlux3Engine* engine,
    float* out_maps_f32,
    size_t out_elems,
    int32_t out_is_device,
    int32_t norm_mode,
    cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif /* FERRITE_DIT_OPTICAL_LATENTS_H */
