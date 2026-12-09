/*
 * Ferrite-DiT FD-Q21-W5b — End-to-End Pure-CUDA Qwen-Image-2.1 Pipeline Orchestrator.
 * Zero Python / PyTorch / ComfyUI / cuDNN runtime deps (cudart + the five landed engines only).
 *
 * Sequential 16 GB VRAM choreography (zero OOM on RTX 5060 Ti 16 GB, zero VRAM leak on EVERY path):
 *   Stage 1 TE encode (fdit_qwen3vl_te_*, streamed <450 MiB) -> free TE
 *   Stage 2 optional ref-image VAE encode (fdit_qwen21_vae_*) -> free VAE (latents stay resident)
 *   Stage 3 DiT FlowMatch denoise (fdit_qwen21_dit_*; optional W5a LoRA folded into an atomic temp
 *          checkpoint via fdit_lora_fold_convrot; optional W3/W3b FunControlNet validated+released)
 *          -> free DiT BEFORE stage 4 reloads the VAE
 *   Stage 4 texture-fix VAE decode -> [H, W, out_channels] F32 in [0,1] -> free VAE
 * A single RAII guard owns every device allocation / engine handle / temp file and releases all of
 * them on every return path (strictly 0 B leak even on error).
 *
 * CUDA TEST HYGIENE:
 *  (1) host std::vector::data() / stack pointers are NEVER passed to a kernel — every kernel-facing
 *      buffer is cudaMalloc'd; host reference images are staged HtoD by this TU with sizeof-multiplied
 *      byte counts.
 *  (2) every cudaMemcpy byte count is multiplied by sizeof(T) explicitly.
 *  (3) device output buffers (x latent, velocity buffers, ref latents) are poisoned with canonical-NaN
 *      bit patterns (0x7FC00000) right after allocation, before any capture/replay-style reuse.
 *  (4) the deterministic Philox4x32-10 + Box-Muller noise depends ONLY on (seed, element index),
 *      never on launch geometry, so repeated runs are bit-identical.
 *  (5) NaN handling downstream uses std::isnan / uint32_t bit comparisons (test-suite side).
 * All static __global__ kernels live OUTSIDE anonymous namespaces with internal linkage, so the
 * dynamic symbol table exports ONLY the three FDIT_API T symbols declared in the public header
 * (default_config, run_f32, run_with_ctrl_f32).
 *
 * FD-Q21-W5c: run_with_ctrl_f32 adds LIVE per-even-block FunControlNet residual injection through
 * fdit_qwen21_dit_forward_step_with_hook_f32's decoupled block hook (run_f32 forwards with NULL).
 */

#include "fdit_qwen21_pipeline.h"

#include "fdit_qwen21_dit.h"
#include "fdit_qwen21_fun_ctrl.h"
#include "fdit_qwen21_vae.h"
#include "fdit_qwen3vl_te.h"
#include "fdit_lora_fold.h"

#include <math.h>

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>

/* ===================================================================== kernels == */
/* Static __global__ kernels: file scope, OUTSIDE any anonymous namespace, internal linkage. */

/* Poison a float buffer with canonical-NaN bit pattern 0x7FC00000 (hygiene rule #3). */
static __global__ void fdit_q21_w5b_poison_nan_kernel(float* buf, unsigned long long n) {
    const unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        buf[i] = __uint_as_float(0x7FC00000u);
    }
}

/* Philox4x32-10 single round (constants identical to curand's philox4x32_x: M = {0xD2511F53,
 * 0xCD9E8D57}, Weyl bump = {0x9E3779B9, 0xBB67AE85}). Scalar reference args keep every value in
 * registers on sm_80/sm_120 — no local-memory (STACK) spill like array-indexed state would cause. */
static __device__ __forceinline__ void fdit_q21_w5b_philox_round(unsigned int& c0, unsigned int& c1,
                                                                 unsigned int& c2, unsigned int& c3,
                                                                 unsigned int& kx, unsigned int& ky) {
    unsigned int hi0, hi1;
    const unsigned int lo0 = 0xD2511F53u * c0;
    hi0 = __umulhi(0xD2511F53u, c0);
    const unsigned int lo1 = 0xCD9E8D57u * c2;
    hi1 = __umulhi(0xCD9E8D57u, c2);
    const unsigned int n0 = hi1 ^ c1 ^ kx;
    const unsigned int n2 = hi0 ^ c3 ^ ky;
    c0 = n0; c1 = lo1; c2 = n2; c3 = lo0;
    kx += 0x9E3779B9u;
    ky += 0xBB67AE85u;
}

/* splitmix64 finalizer: full avalanche over BOTH halves of the u64 seed into one key word. */
static __device__ __forceinline__ unsigned int fdit_q21_w5b_seed_mix(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return (unsigned int)(x ^ (x >> 31));
}

/* Deterministic N(0,1) Gaussian noise via Philox4x32-10 + Box-Muller. Element pair p is generated
 * from counter = p alone => bit-identical across launches / geometries for a given seed. The FULL
 * u64 seed is avalanched through splitmix64 into both Philox key words (no truncation hash). */
static __global__ void fdit_q21_w5b_philox_gauss_kernel(unsigned long long n_elem, unsigned long long seed, float* out) {
    const unsigned long long pairs = (n_elem + 1ull) / 2ull;
    const unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long p = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; p < pairs; p += stride) {
        unsigned int c0 = (unsigned int)(p & 0xFFFFFFFFull);
        unsigned int c1 = (unsigned int)(p >> 32);
        unsigned int c2 = 0u, c3 = 0u;
        unsigned int kx = fdit_q21_w5b_seed_mix(seed);
        unsigned int ky = fdit_q21_w5b_seed_mix(seed ^ 0xD6E8FEB86659FD93ull);
        fdit_q21_w5b_philox_round(c0, c1, c2, c3, kx, ky); /* round  1 */
        fdit_q21_w5b_philox_round(c0, c1, c2, c3, kx, ky); /* round  2 */
        fdit_q21_w5b_philox_round(c0, c1, c2, c3, kx, ky); /* round  3 */
        fdit_q21_w5b_philox_round(c0, c1, c2, c3, kx, ky); /* round  4 */
        fdit_q21_w5b_philox_round(c0, c1, c2, c3, kx, ky); /* round  5 */
        fdit_q21_w5b_philox_round(c0, c1, c2, c3, kx, ky); /* round  6 */
        fdit_q21_w5b_philox_round(c0, c1, c2, c3, kx, ky); /* round  7 */
        fdit_q21_w5b_philox_round(c0, c1, c2, c3, kx, ky); /* round  8 */
        fdit_q21_w5b_philox_round(c0, c1, c2, c3, kx, ky); /* round  9 */
        fdit_q21_w5b_philox_round(c0, c1, c2, c3, kx, ky); /* round 10 */

        /* 24-bit -> float in (0,1), never exactly 0 so __logf(u1) stays finite.
         * MUFU intrinsics only (__fsqrt_rn/__logf/__cosf/__sinf): libdevice sqrtf/logf/cosf/sinf
         * slowpaths would spill registers to local memory (STACK != 0 on sm_80/sm_120). Box-Muller
         * noise tolerates ~2^-21 relative error; determinism per device is bit-exact across cycles. */
        const float u1 = ((float)(c0 >> 8) + 0.5f) * (1.0f / 16777216.0f);
        const float u2 = ((float)(c1 >> 8) + 0.5f) * (1.0f / 16777216.0f);
        const float r = __fsqrt_rn(-2.0f * __logf(u1));
        const float theta = 6.283185307179586f * u2;
        const unsigned long long i0 = 2ull * p;
        out[i0] = r * __cosf(theta);
        if (i0 + 1ull < n_elem) {
            out[i0 + 1ull] = r * __sinf(theta);
        }
    }
}

/* CFG combination: v <- v_uncond + cfg_scale * (v_cond - v_uncond), written in place over v_cond. */
static __global__ void fdit_q21_w5b_cfg_combine_kernel(unsigned long long n, float* v_cond,
                                                       const float* v_uncond, float cfg_scale) {
    const unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float vc = v_cond[i];
        const float vu = v_uncond[i];
        v_cond[i] = vu + cfg_scale * (vc - vu);
    }
}

/* Euler FlowMatch update: x <- x + coef * v  (coef = sigma_{i+1} - sigma_i < 0 since sigma: 1 -> 0). */
static __global__ void fdit_q21_w5b_euler_update_kernel(unsigned long long n, float* x, const float* v, float coef) {
    const unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        x[i] += coef * v[i];
    }
}

/* FD-Q21-W5c: scatter packed [129,h_lat,w_lat] CHW conditioning into token-major [total_len,129]:
 * zeros on conditioning-prefix rows [0,prefix_len), per-pixel 129-ch vectors on target rows
 * [prefix_len, prefix_len+hw). One block per token row; scalar args only => STACK:0 LOCAL:0. */
static __global__ void fdit_q21_w5c_scatter_ctrl_kernel(const float* __restrict__ chw129,
                                                        float* __restrict__ tok,
                                                        int prefix_len, int hw) {
    const int row = blockIdx.x;                    /* gridDim.x == total_len */
    const bool is_target = (row >= prefix_len) && (row < prefix_len + hw);
    float* orow = tok + static_cast<long long>(row) * 129LL;
    for (int c = threadIdx.x; c < 129; c += blockDim.x) {   /* blockDim.x == 128 */
        orow[c] = is_target ? chw129[static_cast<long long>(c) * hw + (row - prefix_len)] : 0.0f;
    }
}

/* FD-Q21-W5c per-block hook payload + callback: forwards straight into the FunControlNet
 * residual-injection step (static/internal linkage => invisible to nm -g). */
struct W5cHookArgs {
    FditQwen21FunCtrl* fun_ctrl;
    const float* ctrl_129_tok_dev;
    float* c_state_dev;
    float sigma_low;
    float sigma_high;
};

static int32_t fdit_q21_w5c_fun_ctrl_hook(void* user_ctx, int32_t base_block_idx, float sigma,
                                          const float* x_pristine_dev, const float* mod_rows_dev,
                                          const float* pe_rope_dev, int32_t total_len, int32_t prefix_len,
                                          float* x_inout_dev, cudaStream_t stream) {
    W5cHookArgs* a = static_cast<W5cHookArgs*>(user_ctx);
    return fdit_qwen21_fun_ctrl_step_block_f32(a->fun_ctrl, base_block_idx, sigma, a->sigma_low,
                                               a->sigma_high, x_pristine_dev, a->ctrl_129_tok_dev,
                                               mod_rows_dev, pe_rope_dev, total_len, prefix_len,
                                               a->c_state_dev, x_inout_dev, stream);
}

/* ===================================================================== helpers == */

namespace {

using Clock = std::chrono::steady_clock;

static double ms_since(const Clock::time_point& t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

static void launch_poison(float* buf, unsigned long long n, cudaStream_t stream) {
    if (n == 0ull) return;
    const unsigned int blocks = (unsigned int)std::min<unsigned long long>((n + 255ull) / 256ull, 4096ull);
    fdit_q21_w5b_poison_nan_kernel<<<blocks, 256, 0, stream>>>(buf, n);
}

static void launch_gauss(unsigned long long seed, float* buf, unsigned long long n, cudaStream_t stream) {
    if (n == 0ull) return;
    const unsigned long long pairs = (n + 1ull) / 2ull;
    const unsigned int blocks = (unsigned int)std::min<unsigned long long>((pairs + 255ull) / 256ull, 65535ull);
    fdit_q21_w5b_philox_gauss_kernel<<<blocks, 256, 0, stream>>>(n, seed, buf);
}

/* Map an engine return code onto the pipeline code space. All five engines use negative codes with
 * identical numeric meaning (-1 ARG .. -6/-9 family); propagate verbatim, clamp positives to INTERNAL. */
static inline int32_t eng_rc(int32_t rc) { return rc < 0 ? rc : FDIT_QWEN21_PIPE_INTERNAL; }

static bool valid_cfg(const FditQwen21PipelineConfig* cfg) {
    if (!cfg) return false;
    if (cfg->width <= 0 || (cfg->width % 16) != 0) return false;
    if (cfg->height <= 0 || (cfg->height % 16) != 0) return false;
    if (cfg->num_steps < 1 || cfg->num_steps > 100) return false;
    if (cfg->out_channels != 3 && cfg->out_channels != 4) return false;
    if (!(cfg->cfg_scale >= 1.0f && cfg->cfg_scale <= 10.0f)) return false;   /* also rejects NaN */
    if (!(cfg->shift > 0.0f) || !(cfg->shift < 1e30f)) return false;          /* finite positive   */
    if (!(cfg->lora_strength >= -2.0f && cfg->lora_strength <= 2.0f)) return false;
    if (!(cfg->ctrl_strength >= 0.0f && cfg->ctrl_strength <= 2.0f)) return false;
    if (cfg->use_prefix_cache != 0 && cfg->use_prefix_cache != 1) return false;
    if (cfg->is_turbo != 0 && cfg->is_turbo != 1) return false;
    if (cfg->vae_tile_size_px != 0 &&
        (cfg->vae_tile_size_px <= 0 || (cfg->vae_tile_size_px % 16) != 0)) return false;
    if (cfg->reserved0 != 0 || cfg->reserved1 != 0) return false;
    return true;
}

/* FD-Q21-W5c control-input validation (pure host). NULL ctrl_opt == "no control conditioning"
 * (valid); a non-NULL struct must carry zeroed reserved fields, an ordered percent window inside
 * [0,1], and at least one conditioning source (the inpaint src/mask pair counts as ONE source and
 * must be complete if either half is present). Range checks also reject NaN endpoints. */
static bool ctrl_input_valid(const FditQwen21PipelineControlInput* c) {
    if (!c) return true;
    if (c->reserved[0] != 0 || c->reserved[1] != 0) return false;
    if (!(c->start_percent >= 0.0f && c->start_percent <= c->end_percent && c->end_percent <= 1.0f))
        return false;
    const bool has_src = (c->inpaint_src_rgb_opt != nullptr);
    const bool has_mask = (c->inpaint_mask_hw_opt != nullptr);
    if (has_src != has_mask) return false;                       /* pair must be complete */
    if (!has_src && (c->control_rgb_opt == nullptr)) return false; /* >= one source required */
    return true;
}

/* RAII guard: owns every resource acquired by run_f32 and releases ALL of them on destruction —
 * success or error — so VRAM/host leaks are strictly 0 B on every path. Engine frees are NULL-safe. */
struct PipeGuard {
    cudaStream_t stream = nullptr;          /* caller stream: settled BEFORE any destructor free   */
    FditQwen3VlTe* te = nullptr;           /* stage 1 (freed explicitly after encode too)          */
    FditQwen21Vae* vae = nullptr;          /* stage 2 and/or stage 4 (sequential reuse of the slot) */
    FditQwen21Dit* dit = nullptr;          /* stage 3 (freed explicitly before stage 4 reloads VAE) */
    FditQwen21FunCtrl* fun_ctrl = nullptr; /* validation-only; released before the DiT load         */

    float* cond_dev = nullptr;             /* [cap, 4096] encoded conditional context               */
    float* uncond_dev = nullptr;           /* [cap, 4096] encoded unconditional context (CFG only)  */
    float* ref_lat_dev[4] = {nullptr};     /* up to 4 x [64, h/16, w/16] reference latents          */
    float* ref_img_dev[4] = {nullptr};     /* HtoD staging copies of host reference images          */

    float* x_dev = nullptr;                /* [64, h_lat, w_lat] running latent                    */
    float* v_cond_dev = nullptr;           /* [64, h_lat, w_lat] conditional velocity              */
    float* v_uncond_dev = nullptr;         /* [64, h_lat, w_lat] unconditional velocity (CFG only) */

    /* FD-Q21-W5c FunControlNet conditioning resources (all NULL unless ctrl_active). */
    float* ctrl_staging[3] = {nullptr};    /* HtoD staging for host inpaint src / mask / control rgb */
    float* ctrl_tmp[5] = {nullptr};        /* W5c stage-2 temps: inpaint_rgb|keep_lat|inpaint_64|ctrl_64|ctrl_129 */
    float* ctrl_129chw_dev = nullptr;      /* [129, h_lat, w_lat] packed conditioning (stage 2 -> 3) */
    float* ctrl_129_tok_dev = nullptr;     /* [total_len, 129] token-major scatter (stage 3)         */
    float* c_state_dev = nullptr;          /* [total_len, 4096] fun-ctrl residual state (stage 3)    */

    std::string folded_temp_path;          /* LoRA-folded temp checkpoint (removed on destruction)  */

    ~PipeGuard() {
        /* Settle the caller stream first so no in-flight kernel can touch memory we are about to
         * release — this covers EVERY early-return/error path, not just the happy path. */
        if (stream) { cudaStreamSynchronize(stream); (void)cudaGetLastError(); }
        if (dit)      { fdit_qwen21_dit_free(dit);            dit = nullptr; }
        if (fun_ctrl) { fdit_qwen21_fun_ctrl_free(fun_ctrl);  fun_ctrl = nullptr; }
        if (vae)      { fdit_qwen21_vae_free(vae);            vae = nullptr; }
        if (te)       { fdit_qwen3vl_te_free(te);             te = nullptr; }
        for (int i = 0; i < 4; ++i) {
            if (ref_lat_dev[i]) { cudaFree(ref_lat_dev[i]); ref_lat_dev[i] = nullptr; }
            if (ref_img_dev[i]) { cudaFree(ref_img_dev[i]); ref_img_dev[i] = nullptr; }
        }
        if (cond_dev)     { cudaFree(cond_dev);     cond_dev = nullptr; }
        if (uncond_dev)   { cudaFree(uncond_dev);   uncond_dev = nullptr; }
        if (x_dev)        { cudaFree(x_dev);        x_dev = nullptr; }
        if (v_cond_dev)   { cudaFree(v_cond_dev);   v_cond_dev = nullptr; }
        if (v_uncond_dev) { cudaFree(v_uncond_dev); v_uncond_dev = nullptr; }
        for (int i = 0; i < 3; ++i) {
            if (ctrl_staging[i]) { cudaFree(ctrl_staging[i]); ctrl_staging[i] = nullptr; }
        }
        /* P0: stage-2 temps are guard-owned too — EVERY error return inside the ctrl_active block
         * is covered here (the stream was settled at destructor entry above), so no VRAM leak. */
        for (int i = 0; i < 5; ++i) {
            if (ctrl_tmp[i]) { cudaFree(ctrl_tmp[i]); ctrl_tmp[i] = nullptr; }
        }
        if (ctrl_129chw_dev)  { cudaFree(ctrl_129chw_dev);  ctrl_129chw_dev = nullptr; }
        if (ctrl_129_tok_dev) { cudaFree(ctrl_129_tok_dev); ctrl_129_tok_dev = nullptr; }
        if (c_state_dev)      { cudaFree(c_state_dev);      c_state_dev = nullptr; }
        if (!folded_temp_path.empty()) { std::remove(folded_temp_path.c_str()); folded_temp_path.clear(); }
    }
};

static void fill_vae_cfg(FditQwen21VaeConfig* vcfg, const FditQwen21PipelineConfig* cfg) {
    fdit_qwen21_vae_default_config(vcfg);
    vcfg->tile_size_px = cfg->vae_tile_size_px;      /* 0 = untiled; >0 multiple of 16 (validated) */
    vcfg->normalize_latents = 1;                     /* QwenImage2.1 64-ch latents_mean/std tables */
    vcfg->output_rgba = (cfg->out_channels == 4) ? 1 : 0;
}

} /* namespace */

/* ===================================================================== exports == */
/* Linkage comes from the extern "C" declarations in the public header; FDIT_API visibility is
 * repeated on the definitions so nm -g shows exactly these two T symbols. */

extern "C" FDIT_API void fdit_qwen21_pipeline_default_config(FditQwen21PipelineConfig* out_cfg) {
    if (!out_cfg) return;
    out_cfg->width = 1024;
    out_cfg->height = 1024;
    out_cfg->num_steps = 8;
    out_cfg->out_channels = 3;
    out_cfg->cfg_scale = 1.0f;
    out_cfg->shift = 3.0f;
    out_cfg->lora_strength = 0.80f;
    out_cfg->ctrl_strength = 1.0f;
    out_cfg->seed = 42ull;
    out_cfg->use_prefix_cache = 1;
    out_cfg->vae_tile_size_px = 0;
    out_cfg->is_turbo = 1;
    out_cfg->reserved0 = 0;
    out_cfg->reserved1 = 0;
}

extern "C" FDIT_API int32_t fdit_qwen21_pipeline_run_f32(
    const FditQwen21PipelinePaths* paths,
    const FditQwen21PipelineConfig* cfg,
    const int32_t* cond_token_ids, int32_t cond_len,
    const int32_t* uncond_token_ids_opt, int32_t uncond_len,
    const FditQwen21PipelineRefImage* ref_images_opt, int32_t num_refs,
    float* out_img_hwc_dev,
    cudaStream_t stream) {
    /* Zero duplicated choreography: the frozen W5b entry point forwards to the W5c engine with
     * no control conditioning => bit-identical behavior. */
    return fdit_qwen21_pipeline_run_with_ctrl_f32(paths, cfg, cond_token_ids, cond_len,
                                                  uncond_token_ids_opt, uncond_len,
                                                  ref_images_opt, num_refs, nullptr,
                                                  out_img_hwc_dev, stream);
}

extern "C" FDIT_API int32_t fdit_qwen21_pipeline_run_with_ctrl_f32(
    const FditQwen21PipelinePaths* paths,
    const FditQwen21PipelineConfig* cfg,
    const int32_t* cond_token_ids, int32_t cond_len,
    const int32_t* uncond_token_ids_opt, int32_t uncond_len,
    const FditQwen21PipelineRefImage* ref_images_opt, int32_t num_refs,
    const FditQwen21PipelineControlInput* ctrl_opt,
    float* out_img_hwc_dev,
    cudaStream_t stream) {

    const auto t_start = Clock::now();

    /* ---- Stage 0: strict argument validation BEFORE any CUDA / file I/O (pure host). ---- */
    if (!paths || !cfg || !out_img_hwc_dev) return FDIT_QWEN21_PIPE_ERR_ARG;
    if (!paths->dit_path || !paths->te_path || !paths->vae_path) return FDIT_QWEN21_PIPE_ERR_ARG;
    if (!valid_cfg(cfg)) return FDIT_QWEN21_PIPE_ERR_ARG;
    if (!cond_token_ids || cond_len <= 0) return FDIT_QWEN21_PIPE_ERR_ARG;
    const bool do_cfg = (cfg->cfg_scale > 1.001f);
    if (do_cfg && (!uncond_token_ids_opt || uncond_len <= 0)) return FDIT_QWEN21_PIPE_ERR_ARG;
    if (num_refs < 0 || num_refs > 4) return FDIT_QWEN21_PIPE_ERR_ARG;
    if (num_refs > 0 && !ref_images_opt) return FDIT_QWEN21_PIPE_ERR_ARG; /* NULL array guard: no segfault */
    for (int32_t r = 0; r < num_refs; ++r) {
        const FditQwen21PipelineRefImage& ref = ref_images_opt[r]; /* valid whenever num_refs > 0 */
        if (!ref.rgb_hwc_ptr) return FDIT_QWEN21_PIPE_ERR_ARG;
        if (ref.width <= 0 || (ref.width % 16) != 0) return FDIT_QWEN21_PIPE_ERR_ARG;
        if (ref.height <= 0 || (ref.height % 16) != 0) return FDIT_QWEN21_PIPE_ERR_ARG;
    }

    /* FD-Q21-W5c control-input validation (pure host; precedes ALL file I/O / CUDA work). */
    if (!ctrl_input_valid(ctrl_opt)) return FDIT_QWEN21_PIPE_ERR_ARG;
    const bool ctrl_active = (ctrl_opt != nullptr);
    if (ctrl_active && !paths->fun_ctrl_path_opt) return FDIT_QWEN21_PIPE_ERR_ARG;

    PipeGuard g;
    g.stream = stream;
    const int h_lat = cfg->height / 16;
    const int w_lat = cfg->width / 16;
    const unsigned long long n_lat =
        (unsigned long long)64ull * (unsigned long long)h_lat * (unsigned long long)w_lat;

    int cond_out_len = 0;
    int uncond_out_len = 0;
    int ref_slot_idx[4] = {0}; /* TE image_slots[] -> DiT ref splice points (filled in stage 1) */

    /* --------------------------------------------------------- Stage 1: TE encode -- */
    {
        const auto t_stage = Clock::now();
        FditQwen3VlTeConfig tecfg;
        fdit_qwen3vl_te_default_config(&tecfg);
        int32_t rc = fdit_qwen3vl_te_load(paths->te_path, &tecfg, &g.te);
        if (rc != 0) return eng_rc(rc);
        if (!g.te) return FDIT_QWEN21_PIPE_INTERNAL;

        /* Forward reference images verbatim (host-or-device per is_device; TE stages internally). */
        FditQwen3VlRefImage te_refs[4];
        for (int32_t r = 0; r < num_refs; ++r) {
            te_refs[r].rgb_hwc_host_or_dev = ref_images_opt[r].rgb_hwc_ptr;
            te_refs[r].width = ref_images_opt[r].width;
            te_refs[r].height = ref_images_opt[r].height;
            te_refs[r].is_device = ref_images_opt[r].is_device;
        }

        /* Encode only strips/drops tokens => out_seq_len <= input len; +64 margin on capacity. */
        const int cap = cond_len + 64;
        const size_t cap_bytes = (size_t)cap * (size_t)FDIT_QWEN3VL_TE_HIDDEN_DIM * sizeof(float);
        if (cudaMalloc(&g.cond_dev, cap_bytes) != cudaSuccess) return FDIT_QWEN21_PIPE_ERR_OOM;

        FditQwen3VlEncodeOutput meta;
        memset(&meta, 0, sizeof(meta));
        rc = fdit_qwen3vl_te_encode_tokens_f32(g.te, cond_token_ids, cond_len,
                                               num_refs > 0 ? te_refs : nullptr, num_refs,
                                               g.cond_dev, cap, &meta, stream);
        if (rc != 0) return eng_rc(rc);
        cond_out_len = meta.out_seq_len;
        if (cond_out_len <= 0 || cond_out_len > cap) return FDIT_QWEN21_PIPE_INTERNAL;

        /* keep_vision_tokens==0 drops every image span and records its surviving-output index in
         * image_slots[] — exactly the DiT ref splice points. Demand one slot per supplied ref. */
        if (num_refs > 0 && meta.num_image_slots != num_refs) return FDIT_QWEN21_PIPE_ERR_FORMAT;
        for (int32_t r = 0; r < num_refs; ++r) ref_slot_idx[r] = meta.image_slots[r];

        if (do_cfg) {
            /* The unconditional branch is a TEXT-ONLY encode: never force reference images into it
             * (the caller's uncond token list carries no image spans), and size the buffer from
             * uncond_len — NOT from cond_len. */
            const int cap_u = uncond_len + 64;
            const size_t cap_u_bytes = (size_t)cap_u * (size_t)FDIT_QWEN3VL_TE_HIDDEN_DIM * sizeof(float);
            if (cudaMalloc(&g.uncond_dev, cap_u_bytes) != cudaSuccess) return FDIT_QWEN21_PIPE_ERR_OOM;
            memset(&meta, 0, sizeof(meta));
            rc = fdit_qwen3vl_te_encode_tokens_f32(g.te, uncond_token_ids_opt, uncond_len,
                                                   nullptr, 0,
                                                   g.uncond_dev, cap_u, &meta, stream);
            if (rc != 0) return eng_rc(rc);
            uncond_out_len = meta.out_seq_len;
            if (uncond_out_len <= 0 || uncond_out_len > cap_u) return FDIT_QWEN21_PIPE_INTERNAL;
        }

        /* Settle the stream before releasing TE-owned buffers that the encode kernels may still read. */
        if (cudaStreamSynchronize(stream) != cudaSuccess) return FDIT_QWEN21_PIPE_ERR_CUDA;
        fdit_qwen3vl_te_free(g.te); /* release the streamed TE before any big allocation */
        g.te = nullptr;
        std::printf("[fdit-q21-w5b] stage1 TE encode: %.2f ms (cond_out_len=%d%s)\n", ms_since(t_stage),
                    cond_out_len, do_cfg ? ", uncond encoded" : "");
    }

    /* ------------------------------------------------- Stage 2: ref latent encode -- */
    FditQwen21RefLatent ref_arr[4];
    if (num_refs > 0 || ctrl_active) {
        const auto t_stage = Clock::now();
        FditQwen21VaeConfig vcfg;
        fill_vae_cfg(&vcfg, cfg);
        int32_t rc = fdit_qwen21_vae_load(paths->vae_path, &vcfg, &g.vae);
        if (rc != 0) return eng_rc(rc);

        for (int32_t r = 0; r < num_refs; ++r) {
            const FditQwen21PipelineRefImage& ref = ref_images_opt[r];
            const int rh = ref.height / 16;
            const int rw = ref.width / 16;

            /* Hygiene rule #1/#2: host pointers are staged HtoD with sizeof-multiplied counts —
             * never handed to a kernel directly. Device pointers are used as-is. */
            const float* img_dev = ref.rgb_hwc_ptr;
            if (!ref.is_device) {
                float* staging = nullptr;
                const size_t img_bytes = (size_t)ref.width * (size_t)ref.height * 3u * sizeof(float);
                if (cudaMalloc(&staging, img_bytes) != cudaSuccess) return FDIT_QWEN21_PIPE_ERR_OOM;
                if (cudaMemcpy(staging, ref.rgb_hwc_ptr, img_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                    cudaFree(staging);
                    return FDIT_QWEN21_PIPE_ERR_CUDA;
                }
                g.ref_img_dev[r] = staging;
                img_dev = staging;
            }

            float* lat = nullptr;
            const size_t lat_bytes = 64ull * (unsigned long long)rh * (unsigned long long)rw * sizeof(float);
            if (cudaMalloc(&lat, lat_bytes) != cudaSuccess) return FDIT_QWEN21_PIPE_ERR_OOM;
            g.ref_lat_dev[r] = lat;
            launch_poison(lat, 64ull * (unsigned long long)rh * (unsigned long long)rw, stream); /* hygiene #3 */

            rc = fdit_qwen21_vae_encode_f32(g.vae, img_dev, ref.width, ref.height, 3, lat, stream);
            if (rc != 0) return eng_rc(rc);

            /* Settle the stream so the just-enqueued encode can no longer read the staging copy,
             * THEN release it — it must not sit in VRAM while the ~7.3 GiB DiT loads. */
            if (cudaStreamSynchronize(stream) != cudaSuccess) return FDIT_QWEN21_PIPE_ERR_CUDA;
            if (g.ref_img_dev[r]) { cudaFree(g.ref_img_dev[r]); g.ref_img_dev[r] = nullptr; }

            ref_arr[r].latent_64chw_dev = lat;
            ref_arr[r].h_lat = rh;
            ref_arr[r].w_lat = rw;
            ref_arr[r].slot_idx = ref_slot_idx[r]; /* TE-recorded splice point inside the text stream */
        }

        /* ---- FD-Q21-W5c: build the live 129-ch FunControlNet conditioning while VAE resident ---- */
        if (ctrl_active) {
            const int CW = cfg->width, CHGT = cfg->height;   /* source pixel dims == output dims */
            /* Hygiene #1/#2: host pointers are staged HtoD into guard-owned buffers with
             * sizeof-multiplied byte counts; device pointers are used as-is (never freed here). */
            auto stage_rgb = [&](const float* p, int is_device, size_t n_floats, int slot) -> const float* {
                if (is_device) return p;
                float* d = nullptr;
                if (cudaMalloc(&d, n_floats * sizeof(float)) != cudaSuccess) return nullptr;
                if (cudaMemcpy(d, p, n_floats * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
                    cudaFree(d);
                    return nullptr;
                }
                g.ctrl_staging[slot] = d;
                return d;
            };
            auto allocf = [](float** p, size_t bytes) {
                return cudaMalloc(reinterpret_cast<void**>(p), bytes) == cudaSuccess;
            };

            const bool has_inpaint = (ctrl_opt->inpaint_src_rgb_opt != nullptr);
            const float* src_dev = nullptr; const float* mask_dev = nullptr; const float* ctrlrgb_dev = nullptr;
            if (has_inpaint) {
                src_dev = stage_rgb(ctrl_opt->inpaint_src_rgb_opt, ctrl_opt->is_device,
                                    (size_t)CW * (size_t)CHGT * 3u, 0);
                mask_dev = stage_rgb(ctrl_opt->inpaint_mask_hw_opt, ctrl_opt->is_device,
                                     (size_t)CW * (size_t)CHGT, 1);
                if (!src_dev || !mask_dev) return FDIT_QWEN21_PIPE_ERR_OOM;
            }
            if (ctrl_opt->control_rgb_opt) {
                ctrlrgb_dev = stage_rgb(ctrl_opt->control_rgb_opt, ctrl_opt->is_device,
                                        (size_t)CW * (size_t)CHGT * 3u, 2);
                if (!ctrlrgb_dev) return FDIT_QWEN21_PIPE_ERR_OOM;
            }

            const size_t keep_bytes = (size_t)h_lat * (size_t)w_lat * sizeof(float);
            const size_t rgb_bytes = (size_t)CW * (size_t)CHGT * 3u * sizeof(float);
            const size_t lat64_bytes = 64ull * (size_t)h_lat * (size_t)w_lat * sizeof(float);
            /* P0: every stage-2 temp is GUARD-OWNED (references into g.ctrl_tmp) — any error return
             * below is covered by the RAII destructor, so no path can leak these buffers. Fields
             * default to nullptr and allocf only overwrites on success => no spurious frees. */
            float*& inpaint_rgb = g.ctrl_tmp[0]; float*& keep_lat = g.ctrl_tmp[1];
            float*& inpaint_64 = g.ctrl_tmp[2]; float*& ctrl_64 = g.ctrl_tmp[3];
            float*& ctrl_129   = g.ctrl_tmp[4];
            const bool temps_ok = allocf(&inpaint_rgb, rgb_bytes) && allocf(&keep_lat, keep_bytes) &&
                                  allocf(&inpaint_64, lat64_bytes) &&
                                  allocf(&ctrl_129, 129ull * (size_t)h_lat * (size_t)w_lat * sizeof(float)) &&
                                  (!ctrlrgb_dev || allocf(&ctrl_64, lat64_bytes));
            if (!temps_ok) return FDIT_QWEN21_PIPE_ERR_OOM; /* guard frees whatever got allocated */
            /* Hygiene #3: poison every device output buffer before use. */
            launch_poison(keep_lat, (unsigned long long)((size_t)h_lat * w_lat), stream);
            launch_poison(inpaint_64, 64ull * (unsigned long long)((size_t)h_lat * w_lat), stream);
            if (ctrl_64) launch_poison(ctrl_64, 64ull * (unsigned long long)((size_t)h_lat * w_lat), stream);
            launch_poison(ctrl_129, 129ull * (unsigned long long)((size_t)h_lat * w_lat), stream);

            int32_t crc;
            if (has_inpaint) {
                crc = fdit_qwen21_fun_ctrl_prepare_inpaint_image_f32(src_dev, mask_dev, CW, CHGT,
                                                                     inpaint_rgb, keep_lat, h_lat, w_lat, stream);
                if (crc != 0) return eng_rc(crc);
                crc = fdit_qwen21_vae_encode_f32(g.vae, inpaint_rgb, CW, CHGT, 3, inpaint_64, stream);
                if (crc != 0) return eng_rc(crc);
            } else {
                if (cudaMemsetAsync(keep_lat, 0, keep_bytes, stream) != cudaSuccess) return FDIT_QWEN21_PIPE_ERR_CUDA;
                if (cudaMemsetAsync(inpaint_64, 0, lat64_bytes, stream) != cudaSuccess) return FDIT_QWEN21_PIPE_ERR_CUDA;
            }
            if (ctrlrgb_dev) {
                crc = fdit_qwen21_vae_encode_f32(g.vae, ctrlrgb_dev, CW, CHGT, 3, ctrl_64, stream);
                if (crc != 0) return eng_rc(crc);
            } else {
                ctrl_64 = nullptr;   /* pack_129 treats a NULL control plane as an exact zero plane */
            }
            crc = fdit_qwen21_fun_ctrl_pack_129_f32(ctrl_64, keep_lat, inpaint_64, h_lat, w_lat,
                                                    ctrl_129, stream);
            if (crc != 0) return eng_rc(crc);

            /* Settle the stream BEFORE releasing temps so no in-flight kernel can touch them; every
             * temporary RGB/64chw buffer is freed BEFORE the VAE unloads / DiT loads. */
            if (cudaStreamSynchronize(stream) != cudaSuccess) return FDIT_QWEN21_PIPE_ERR_CUDA;
            /* Sync'd above => safe to release the four working temps BEFORE the VAE unloads. */
            for (int i = 0; i < 4; ++i) { cudaFree(g.ctrl_tmp[i]); g.ctrl_tmp[i] = nullptr; }
            for (int i = 0; i < 3; ++i) {
                if (g.ctrl_staging[i]) { cudaFree(g.ctrl_staging[i]); g.ctrl_staging[i] = nullptr; }
            }
            g.ctrl_129chw_dev = ctrl_129;   /* guard-owned until released at the end of stage 3 */
            g.ctrl_tmp[4] = nullptr;        /* ownership transferred to the ctrl_129chw_dev slot */
        }

        if (cudaStreamSynchronize(stream) != cudaSuccess) return FDIT_QWEN21_PIPE_ERR_CUDA;
        fdit_qwen21_vae_free(g.vae); /* release the 1.5 GiB VAE before the DiT loads */
        g.vae = nullptr;
        std::printf("[fdit-q21-w5c] stage2 ref+ctrl encode: %.2f ms (%d refs%s)\n", ms_since(t_stage), num_refs,
                    ctrl_active ? ", ctrl packed" : "");
    }

    /* ------------------------------------- FunControlNet validation (W3/W3b hook) -- */
    /* Residual injection requires per-block mod_rows / pe_rope hooks that are NOT part of the frozen
     * W2 C ABI, so a non-NULL fun_ctrl_path_opt is loaded + fully validated and then released here —
     * explicit and loud, never a silent skip. ctrl_strength is handed to the validator verbatim.
     * With ctrl_active the REAL injection path takes over in stage 3 instead (never validate-only). */
    if (paths->fun_ctrl_path_opt && !ctrl_active) {
        const auto t_stage = Clock::now();
        FditQwen21FunCtrlConfig fcfg;
        fdit_qwen21_fun_ctrl_default_config(&fcfg);
        fcfg.strength = cfg->ctrl_strength;
        int32_t rc = fdit_qwen21_fun_ctrl_load(paths->fun_ctrl_path_opt, &fcfg, &g.fun_ctrl);
        if (rc != 0) return eng_rc(rc);
        fdit_qwen21_fun_ctrl_free(g.fun_ctrl); /* injection hooks absent from frozen ABI -> validate only */
        g.fun_ctrl = nullptr;
        std::printf("[fdit-q21-w5b] fun-ctrl checkpoint validated+released: %.2f ms\n", ms_since(t_stage));
    }

    /* ------------------------------------------------------- Stage 3: DiT denoise -- */
    {
        const auto t_stage = Clock::now();

        /* Optional W5a LoRA: fold into an atomic temp checkpoint, load THAT, remove the temp file on
         * every exit path via the guard. Never fails silently — fold errors propagate with stats. */
        const char* dit_load_path = paths->dit_path;
        if (paths->lora_path_opt && fabsf(cfg->lora_strength) > 1e-6f) {
            g.folded_temp_path = std::string(paths->dit_path) + ".q21w5b.lora-folded.tmp";
            FditLoraFoldOptions opts;
            fdit_lora_fold_options_default(&opts); /* deterministic per-key CRC32 seeding (seed=0) */
            const char* lora_paths[1] = {paths->lora_path_opt};
            const float lora_strengths[1] = {cfg->lora_strength};
            FditLoraFoldStats stats;
            memset(&stats, 0, sizeof(stats));
            const int32_t frc = fdit_lora_fold_convrot(paths->dit_path, lora_paths, lora_strengths, 1,
                                                       g.folded_temp_path.c_str(), &opts, nullptr, nullptr,
                                                       &stats);
            if (frc != FDIT_LORA_OK) {
                std::fprintf(stderr, "[fdit-q21-w5b] LoRA fold failed (%d): %s\n", frc, stats.error_msg);
                return eng_rc(frc);
            }
            dit_load_path = g.folded_temp_path.c_str();
            std::printf("[fdit-q21-w5b] LoRA folded: %.2f ms (%d mapped, %d i8 layers)\n", stats.elapsed_ms,
                        stats.mapped_count, stats.i8_layers_folded);
        }

        FditQwen21DitConfig dcfg;
        fdit_qwen21_dit_default_config(&dcfg);
        dcfg.use_prefix_kv_cache = cfg->use_prefix_cache; /* turbo auto-detected from checkpoint keys */
        int32_t rc = fdit_qwen21_dit_load(dit_load_path, &dcfg, &g.dit);
        if (rc != 0) return eng_rc(rc);

        /* Allocate + poison (hygiene #3) the running latent and velocity buffers. */
        const size_t lat_bytes = n_lat * sizeof(float);
        if (cudaMalloc(&g.x_dev, lat_bytes) != cudaSuccess) return FDIT_QWEN21_PIPE_ERR_OOM;
        if (cudaMalloc(&g.v_cond_dev, lat_bytes) != cudaSuccess) return FDIT_QWEN21_PIPE_ERR_OOM;
        if (do_cfg && cudaMalloc(&g.v_uncond_dev, lat_bytes) != cudaSuccess) return FDIT_QWEN21_PIPE_ERR_OOM;
        launch_poison(g.x_dev, n_lat, stream);
        launch_poison(g.v_cond_dev, n_lat, stream);
        if (do_cfg) launch_poison(g.v_uncond_dev, n_lat, stream);

        /* ---- FD-Q21-W5c: live FunControlNet injection setup (stage 3) ---- */
        FditQwen21BlockHookFn hook_fn_arg = nullptr;
        void* hook_ctx_arg = nullptr;
        W5cHookArgs w5c_args;
        memset(&w5c_args, 0, sizeof(w5c_args));
        if (ctrl_active) {
            FditQwen21FunCtrlConfig fcfg;
            fdit_qwen21_fun_ctrl_default_config(&fcfg);
            fcfg.stream_blocks_low_vram = 1;              /* ~254-420 MiB streamed VRAM budget */
            fcfg.strength = cfg->ctrl_strength;
            fcfg.start_percent = ctrl_opt->start_percent;
            fcfg.end_percent = ctrl_opt->end_percent;
            int32_t crc = fdit_qwen21_fun_ctrl_load(paths->fun_ctrl_path_opt, &fcfg, &g.fun_ctrl);
            if (crc != 0) return eng_rc(crc);

            long ref_tokens = 0;
            for (int r = 0; r < num_refs; ++r) {
                ref_tokens += static_cast<long>(ref_arr[r].h_lat) * static_cast<long>(ref_arr[r].w_lat);
            }
            const long hw_l = static_cast<long>(h_lat) * static_cast<long>(w_lat);
            const long total_len = static_cast<long>(cond_out_len) + ref_tokens + hw_l;
            const long prefix_len = total_len - hw_l;   /* == cond_out_len + ref_tokens */

            const size_t tok_bytes = static_cast<size_t>(total_len) * 129u * sizeof(float);
            if (cudaMalloc(&g.ctrl_129_tok_dev, tok_bytes) != cudaSuccess) return FDIT_QWEN21_PIPE_ERR_OOM;
            launch_poison(g.ctrl_129_tok_dev,
                          static_cast<unsigned long long>(total_len) * 129ull, stream);
            fdit_q21_w5c_scatter_ctrl_kernel<<<static_cast<unsigned>(total_len), 128, 0, stream>>>(
                g.ctrl_129chw_dev, g.ctrl_129_tok_dev, static_cast<int>(prefix_len), static_cast<int>(hw_l));
            if (cudaGetLastError() != cudaSuccess) return FDIT_QWEN21_PIPE_ERR_CUDA;

            const size_t cs_bytes = static_cast<size_t>(total_len) * 4096u * sizeof(float);
            if (cudaMalloc(&g.c_state_dev, cs_bytes) != cudaSuccess) return FDIT_QWEN21_PIPE_ERR_OOM;
            launch_poison(g.c_state_dev,
                          static_cast<unsigned long long>(total_len) * 4096ull, stream);

            w5c_args.fun_ctrl = g.fun_ctrl;
            w5c_args.ctrl_129_tok_dev = g.ctrl_129_tok_dev;
            w5c_args.c_state_dev = g.c_state_dev;
            w5c_args.sigma_low = 1.0f - ctrl_opt->end_percent;
            w5c_args.sigma_high = 1.0f - ctrl_opt->start_percent;
            hook_fn_arg = fdit_q21_w5c_fun_ctrl_hook;
            hook_ctx_arg = &w5c_args;
        }

        /* Deterministic Philox/Box-Muller N(0,1) initial noise x ~ N(0,1), shape [64, h/16, w/16].
         * The full u64 seed reaches the kernel untouched; splitmix64 avalanches it into the key. */
        launch_gauss(cfg->seed, g.x_dev, n_lat, stream);
        if (cudaGetLastError() != cudaSuccess) return FDIT_QWEN21_PIPE_ERR_CUDA;

        /* Shifted FlowMatch sigma schedule: t_i = 1 - i/N, sigma_i = shift*t/(1+(shift-1)*t). */
        float sigmas[101]; /* num_steps <= 100 validated above => at most 101 entries */
        for (int i = 0; i <= cfg->num_steps; ++i) {
            sigmas[i] = fdit_qwen21_pipeline_sigma_at(i, cfg->num_steps, cfg->shift);
        }

        const FditQwen21RefLatent* refs_arg = (num_refs > 0) ? ref_arr : nullptr;
        const float* last_txt = nullptr; /* prefix-cache reset tracker (context-switch aware) */

        for (int i = 0; i < cfg->num_steps; ++i) {
            FditQwen21StepInput in;
            memset(&in, 0, sizeof(in));
            in.x_64chw_dev = g.x_dev;
            in.h_lat = h_lat;
            in.w_lat = w_lat;
            in.sigma = sigmas[i];
            in.txt_bf16_or_f32_dev = g.cond_dev; /* TE emits F32 hidden states */
            in.txt_len = cond_out_len;
            in.txt_is_bf16 = 0;
            in.refs = refs_arg;
            in.num_refs = num_refs;
            in.reset_prefix_cache = (last_txt == g.cond_dev) ? 0 : 1; /* rebuild cache on context switch */
            last_txt = g.cond_dev;
            in.use_prefix_cache = cfg->use_prefix_cache;

            /* Conditional branch carries the W5c hook (NULL when ctrl inactive => bit-identical
             * to the frozen W5b call). The CFG uncond branch below stays text-only / hook-free. */
            rc = fdit_qwen21_dit_forward_step_with_hook_f32(g.dit, &in, hook_fn_arg, hook_ctx_arg,
                                                            g.v_cond_dev, stream);
            if (rc != 0) return eng_rc(rc);

            if (do_cfg) {
                /* The unconditional branch is a TEXT-ONLY encode: never splice reference latents or
                 * cond-derived slot indices into it (the next loop iteration rebuilds `in` fresh). */
                in.refs = nullptr;
                in.num_refs = 0;
                in.txt_bf16_or_f32_dev = g.uncond_dev;
                in.txt_len = uncond_out_len;
                in.reset_prefix_cache = (last_txt == g.uncond_dev) ? 0 : 1;
                last_txt = g.uncond_dev;
                rc = fdit_qwen21_dit_forward_step_f32(g.dit, &in, g.v_uncond_dev, stream);
                if (rc != 0) return eng_rc(rc);

                const unsigned int blocks =
                    (unsigned int)std::min<unsigned long long>((n_lat + 255ull) / 256ull, 65535ull);
                fdit_q21_w5b_cfg_combine_kernel<<<blocks, 256, 0, stream>>>(n_lat, g.v_cond_dev, g.v_uncond_dev,
                                                                            cfg->cfg_scale);
                if (cudaGetLastError() != cudaSuccess) return FDIT_QWEN21_PIPE_ERR_CUDA;
            }

            /* Euler FlowMatch update: dx = (sigma_{i+1} - sigma_i) * v with sigma decreasing 1 -> 0. */
            const float coef = sigmas[i + 1] - sigmas[i];
            const unsigned int blocks =
                (unsigned int)std::min<unsigned long long>((n_lat + 255ull) / 256ull, 65535ull);
            fdit_q21_w5b_euler_update_kernel<<<blocks, 256, 0, stream>>>(n_lat, g.x_dev, g.v_cond_dev, coef);
            if (cudaGetLastError() != cudaSuccess) return FDIT_QWEN21_PIPE_ERR_CUDA;
        }

        /* Settle the stream BEFORE any free: every velocity/x write must be complete so no in-flight
         * kernel can touch memory that fdit_qwen21_dit_free / cudaFree are about to release. */
        if (cudaStreamSynchronize(stream) != cudaSuccess) return FDIT_QWEN21_PIPE_ERR_CUDA;
        if (cudaGetLastError() != cudaSuccess) return FDIT_QWEN21_PIPE_ERR_CUDA;

        /* FD-Q21-W5c: release FunControlNet + ALL conditioning VRAM BEFORE stage 4 reloads the VAE
         * (stream is settled above, so no in-flight kernel can touch these buffers). */
        if (ctrl_active) {
            fdit_qwen21_fun_ctrl_free(g.fun_ctrl); g.fun_ctrl = nullptr;
            if (g.ctrl_129chw_dev)  { cudaFree(g.ctrl_129chw_dev);  g.ctrl_129chw_dev = nullptr; }
            if (g.ctrl_129_tok_dev) { cudaFree(g.ctrl_129_tok_dev); g.ctrl_129_tok_dev = nullptr; }
            if (g.c_state_dev)      { cudaFree(g.c_state_dev);      g.c_state_dev = nullptr; }
        }

        /* Free the DiT NOW — its ~7.3 GiB must be released before stage 4 reloads the VAE. */
        fdit_qwen21_dit_free(g.dit);
        g.dit = nullptr;
        std::printf("[fdit-q21-w5b] stage3 denoise: %.2f ms (%d steps%s)\n", ms_since(t_stage), cfg->num_steps,
                    do_cfg ? ", CFG" : "");
    }

    /* ---------------------------------------------------- Stage 4: VAE texture-fix -- */
    {
        const auto t_stage = Clock::now();
        FditQwen21VaeConfig vcfg;
        fill_vae_cfg(&vcfg, cfg);
        int32_t rc = fdit_qwen21_vae_load(paths->vae_path, &vcfg, &g.vae);
        if (rc != 0) return eng_rc(rc);

        rc = fdit_qwen21_vae_decode_f32(g.vae, g.x_dev, h_lat, w_lat, out_img_hwc_dev, cfg->out_channels, stream);
        if (rc != 0) return eng_rc(rc);

        fdit_qwen21_vae_free(g.vae); /* release the VAE before returning */
        g.vae = nullptr;

        /* Make the output complete + error-free for the caller before we hand back control. */
        if (cudaStreamSynchronize(stream) != cudaSuccess) return FDIT_QWEN21_PIPE_ERR_CUDA;
        if (cudaGetLastError() != cudaSuccess) return FDIT_QWEN21_PIPE_ERR_CUDA;

        std::printf("[fdit-q21-w5b] stage4 decode: %.2f ms | E2E wall: %.2f ms (%dx%d, %d ch)\n", ms_since(t_stage),
                    ms_since(t_start), cfg->width, cfg->height, cfg->out_channels);
    }

    return FDIT_QWEN21_PIPE_OK; /* guard releases every remaining buffer => strictly 0 B leak */
}
