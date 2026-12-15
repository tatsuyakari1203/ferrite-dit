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
 * dynamic symbol table exports ONLY the four FDIT_API T symbols declared in the public header
 * (default_config, run_f32, run_with_ctrl_f32, run_batch_f32).
 *
 * FD-Q21-W5c: run_with_ctrl_f32 adds LIVE per-even-block FunControlNet residual injection through
 * fdit_qwen21_dit_forward_step_with_hook_f32's decoupled block hook (run_f32 forwards with NULL).
 *
 * FD-Q21-W7: run_batch_f32 executes the SAME four stages ONCE across up to 64 items (zero redundant
 * engine reloads / LoRA folds): TE encodes every item to host staging -> optional VAE ref/ctrl encode
 * to host -> ONE resident DiT per distinct LoRA-strength group denoises every item through the shared
 * denoise_flowmatch_item helper (bit-identical to standalone by construction; prefix cache cleared
 * between items) -> ONE resident VAE decodes every item (D2H for host output buffers).
 */

#include "fdit_qwen21_pipeline.h"

#include "fdit_qwen21_dit.h"
#include "fdit_qwen21_fun_ctrl.h"
#include "fdit_qwen21_vae.h"
#include "fdit_qwen3vl_te.h"
#include "fdit_lora_fold.h"
#include "fdit_samplers.h"

#include <math.h>

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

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

/* Optional Adaptive Projected Guidance (APG, ICLR 2025) dot-product reduction & orthogonal micro-contrast boost:
 * stats[0] = <Delta, v_cond>, stats[1] = <v_cond, v_cond> where Delta = v_cond - v_uncond. */
static __global__ void fdit_q21_apg_dots_kernel(unsigned long long n, const float* __restrict__ v_cond,
                                                const float* __restrict__ v_uncond, float* __restrict__ stats) {
    __shared__ float s_dv[32];
    __shared__ float s_vv[32];
    const unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    float dv = 0.0f, vv = 0.0f;
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float vc = v_cond[i];
        const float d = vc - v_uncond[i];
        dv = fmaf(d, vc, dv);
        vv = fmaf(vc, vc, vv);
    }
    for (int off = 16; off > 0; off >>= 1) {
        dv += __shfl_xor_sync(0xffffffffu, dv, off);
        vv += __shfl_xor_sync(0xffffffffu, vv, off);
    }
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    if (lane == 0) { s_dv[wid] = dv; s_vv[wid] = vv; }
    __syncthreads();
    if (wid == 0) {
        dv = (lane < (blockDim.x >> 5)) ? s_dv[lane] : 0.0f;
        vv = (lane < (blockDim.x >> 5)) ? s_vv[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            dv += __shfl_xor_sync(0xffffffffu, dv, off);
            vv += __shfl_xor_sync(0xffffffffu, vv, off);
        }
        if (lane == 0) {
            atomicAdd(&stats[0], dv);
            atomicAdd(&stats[1], vv);
        }
    }
}

static __global__ void fdit_q21_apg_apply_kernel(unsigned long long n, float* __restrict__ v_cond,
                                                 const float* __restrict__ v_uncond,
                                                 const float* __restrict__ stats,
                                                 float cfg_scale, float eta) {
    const float proj = stats[0] / fmaxf(stats[1], 1e-12f);
    const float w_m1 = cfg_scale - 1.0f;
    const float par_c = (eta - 1.0f) * proj;
    const unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float vc = v_cond[i];
        const float d = vc - v_uncond[i];
        /* d_apg = eta * d_par + d_perp = d + (eta - 1) * proj * vc */
        v_cond[i] = vc + w_m1 * (d + par_c * vc);
    }
}

/* Euler FlowMatch update: x <- x + coef * v  (coef = sigma_{i+1} - sigma_i < 0 since sigma: 1 -> 0). */
static __global__ void fdit_q21_w5b_euler_update_kernel(unsigned long long n, float* x, const float* v, float coef) {
    const unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        x[i] += coef * v[i];
    }
}

/* Rectified-Flow forward re-noising for Distilled->Base late-step Euler detail cascade:
 * x_t <- (1 - sigma0) * z_init + sigma0 * eps_gauss (in-place over x holding eps_gauss). */
static __global__ void fdit_q21_rf_renoise_init_kernel(unsigned long long n, float* x_eps,
                                                       const float* __restrict__ z_init, float sigma0) {
    const float w0 = 1.0f - sigma0;
    const unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        x_eps[i] = fmaf(w0, z_init[i], sigma0 * x_eps[i]);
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

static bool tokens_have_image_pad(const int32_t* ids, int32_t len) {
    if (!ids || len <= 0) return false;
    for (int32_t i = 0; i < len; ++i) {
        if (ids[i] == FDIT_QWEN3VL_TE_IMAGE_TOKEN_ID) return true;
    }
    return false;
}

static float query_apg_eta() {
    const char* s = std::getenv("FDIT_Q21_APG_ETA");
    if (!s || !s[0]) return -1.0f;
    char* endp = nullptr;
    const float v = std::strtof(s, &endp);
    if (endp == s || !(v >= 0.0f && v <= 1.5f)) return -1.0f;
    return v;
}

static float query_env_float(const char* name, float lo, float hi, float def_val) {
    const char* s = std::getenv(name);
    if (!s || !s[0]) return def_val;
    char* endp = nullptr;
    const float v = std::strtof(s, &endp);
    if (endp == s || !(v >= lo && v <= hi)) return def_val;
    return v;
}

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
    float* apg_stats_dev = nullptr;        /* [2] optional APG dot-product scratch                 */
    float* z_init_dev = nullptr;           /* [64, h_lat, w_lat] optional RF cascade init latent   */
    float* fresca_ws_dev = nullptr;        /* [64, h_lat, w_lat] optional FreSca DoG scratch       */
    float* fresca_out_dev = nullptr;       /* [64, h_lat, w_lat] distinct out-of-place FreSca out  */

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
        if (apg_stats_dev){ cudaFree(apg_stats_dev);apg_stats_dev = nullptr; }
        if (z_init_dev)    { cudaFree(z_init_dev);    z_init_dev = nullptr; }
        if (fresca_ws_dev) { cudaFree(fresca_ws_dev); fresca_ws_dev = nullptr; }
        if (fresca_out_dev){ cudaFree(fresca_out_dev);fresca_out_dev = nullptr; }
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
    if (vcfg->tile_size_px >= 256) {
        /* Use 25% tile overlap (e.g. 192px for 768px tiles -> exact 576px stride, 3 tiles cover 1920px with 0 sliver!) */
        vcfg->tile_overlap_px = ((vcfg->tile_size_px / 4) / 16) * 16;
    }
    vcfg->normalize_latents = 1;                     /* QwenImage2.1 64-ch latents_mean/std tables */
    vcfg->output_rgba = (cfg->out_channels == 4) ? 1 : 0;
}

/* ---- FD-Q21-W7 shared FlowMatch Euler denoise loop ----------------------------------------
 * ZERO code divergence between single-image run_with_ctrl_f32 stage 3 and batch stage 3: BOTH call
 * this one helper, so a batch item is bit-identical to its standalone run by construction.
 * Caller owns + poisons x/v buffers and uploads cond/uncond context BEFORE calling; this function
 * only generates the deterministic noise, builds the sigma schedule and steps the DiT. */
struct DenoiseJob {
    FditQwen21Dit* dit = nullptr;
    const FditQwen21PipelineConfig* cfg = nullptr; /* num_steps/shift/cfg_scale/use_prefix_cache/seed */
    int h_lat = 0;
    int w_lat = 0;
    unsigned long long n_lat = 0;
    float* cond_dev = nullptr;
    int cond_out_len = 0;
    float* uncond_dev = nullptr;   /* NULL when cfg_scale <= 1.001f (no CFG branch) */
    int uncond_out_len = 0;
    const FditQwen21RefLatent* refs = nullptr;        /* NULL when num_refs == 0 */
    int num_refs = 0;
    const FditQwen21RefLatent* uncond_refs = nullptr; /* non-NULL when uncond carries vision+ref latents (I2I True-CFG) */
    int num_uncond_refs = 0;
    float* x_dev = nullptr;
    float* v_cond_dev = nullptr;
    float* v_uncond_dev = nullptr; /* NULL when no CFG branch */
    float* apg_stats_dev = nullptr;/* [2] optional APG scratch when FDIT_Q21_APG_ETA is set */
    float apg_eta = -1.0f;
    const float* z_init_dev = nullptr; /* optional encoded init latent for RF late-step cascade */
    float denoise = 1.0f;
    int use_beta_sched = 0;
    float fresca_s_high = -1.0f;
    float* fresca_ws_dev = nullptr;
    float* fresca_out_dev = nullptr;
    FditQwen21BlockHookFn hook_fn = nullptr; /* W5c per-block hook (NULL => text-only step) */
    void* hook_ctx = nullptr;
    cudaStream_t stream = nullptr;
};

static int32_t denoise_flowmatch_item(const DenoiseJob& j) {
    const FditQwen21PipelineConfig* cfg = j.cfg;

    /* Deterministic Philox/Box-Muller N(0,1) initial noise x ~ N(0,1), shape [64, h/16, w/16].
     * The full u64 seed reaches the kernel untouched; splitmix64 avalanches it into the key. */
    launch_gauss(cfg->seed, j.x_dev, j.n_lat, j.stream);
    if (cudaGetLastError() != cudaSuccess) return FDIT_QWEN21_PIPE_ERR_CUDA;

    /* Shifted FlowMatch sigma schedule (supports Beta(0.5,0.7) PPF + denoise slicing for RF cascade!). */
    float sigmas[101]; /* num_steps <= 100 validated by callers => at most 101 entries */
    const double den = (j.z_init_dev != nullptr && j.denoise > 0.01f && j.denoise < 0.999f)
                           ? static_cast<double>(j.denoise)
                           : 1.0;
    for (int i = 0; i <= cfg->num_steps; ++i) {
        if (i == cfg->num_steps) {
            sigmas[i] = 0.0f;
        } else {
            double u = 1.0 - static_cast<double>(i) / static_cast<double>(cfg->num_steps);
            if (j.use_beta_sched && u < 1.0 && u > 0.0) {
                const double bp = fdit_beta_ppf_f64(u, 0.5, 0.7);
                if (std::isfinite(bp)) u = bp;
            }
            const double t = den * u;
            const double sh = static_cast<double>(cfg->shift);
            sigmas[i] = static_cast<float>((sh * t) / (1.0 + (sh - 1.0) * t));
        }
    }
    if (j.z_init_dev != nullptr && den < 0.999) {
        const unsigned int rblocks =
            (unsigned int)std::min<unsigned long long>((j.n_lat + 255ull) / 256ull, 65535ull);
        fdit_q21_rf_renoise_init_kernel<<<rblocks, 256, 0, j.stream>>>(j.n_lat, j.x_dev, j.z_init_dev, sigmas[0]);
        if (cudaGetLastError() != cudaSuccess) return FDIT_QWEN21_PIPE_ERR_CUDA;
    }

    for (int i = 0; i < cfg->num_steps; ++i) {
        FditQwen21StepInput in;
        memset(&in, 0, sizeof(in));
        in.x_64chw_dev = j.x_dev;
        in.h_lat = j.h_lat;
        in.w_lat = j.w_lat;
        in.sigma = sigmas[i];
        in.txt_bf16_or_f32_dev = j.cond_dev; /* TE emits F32 hidden states */
        in.txt_len = j.cond_out_len;
        in.txt_is_bf16 = 0;
        in.refs = j.refs;
        in.num_refs = j.num_refs;
        /* Keep cond's heavy ref+prompt prefix KV cache resident across ALL steps 0..N-1! */
        in.reset_prefix_cache = (i == 0) ? 1 : 0;
        in.use_prefix_cache = cfg->use_prefix_cache;

        /* Conditional branch carries the W5c hook (NULL when ctrl inactive => bit-identical
         * to the frozen W5b call). The CFG uncond branch below stays text-only / hook-free. */
        int32_t rc = fdit_qwen21_dit_forward_step_with_hook_f32(j.dit, &in, j.hook_fn, j.hook_ctx,
                                                                j.v_cond_dev, j.stream);
        if (rc != 0) return eng_rc(rc);

        if (cfg->cfg_scale > 1.001f) {
            /* Official Qwen-Image-2.1 I2I CFG (nodes_qwen.py:176-180): when uncond carries vision spans
             * + reference_latents, cache BOTH cond+ref (Slot 0) and uncond+ref (Slot 1) in FditQwen21Dit's
             * 2-slot Prefix-KV Cache! When uncond is text-only (0 refs), run with use_prefix_cache=0. */
            const bool unc_has_refs = (j.num_uncond_refs > 0 && j.uncond_refs != nullptr);
            in.refs = unc_has_refs ? j.uncond_refs : nullptr;
            in.num_refs = unc_has_refs ? j.num_uncond_refs : 0;
            in.txt_bf16_or_f32_dev = j.uncond_dev;
            in.txt_len = j.uncond_out_len;
            in.reset_prefix_cache = 0;
            in.use_prefix_cache = unc_has_refs ? cfg->use_prefix_cache : 0;
            rc = fdit_qwen21_dit_forward_step_f32(j.dit, &in, j.v_uncond_dev, j.stream);
            if (rc != 0) return eng_rc(rc);

            const unsigned int blocks =
                (unsigned int)std::min<unsigned long long>((j.n_lat + 255ull) / 256ull, 65535ull);
            if (j.fresca_s_high > 0.0f && j.fresca_ws_dev != nullptr && j.fresca_out_dev != nullptr) {
                /* Out-of-place v_out -> d2d copy back to v_cond_dev: zero cross-CTA separable-blur race! */
                int32_t grc = fdit_guidance_fresca_dog_f32(
                    j.v_cond_dev, j.v_uncond_dev, j.fresca_out_dev,
                    64, j.h_lat, j.w_lat, cfg->cfg_scale, 1.0f, j.fresca_s_high,
                    j.fresca_ws_dev, static_cast<size_t>(j.n_lat) * sizeof(float), j.stream);
                if (grc != 0) return FDIT_QWEN21_PIPE_INTERNAL;
                if (cudaMemcpyAsync(j.v_cond_dev, j.fresca_out_dev,
                                    static_cast<size_t>(j.n_lat) * sizeof(float),
                                    cudaMemcpyDeviceToDevice, j.stream) != cudaSuccess)
                    return FDIT_QWEN21_PIPE_ERR_CUDA;
            } else if (j.apg_eta >= 0.0f && j.apg_stats_dev != nullptr) {
                if (cudaMemsetAsync(j.apg_stats_dev, 0, 2 * sizeof(float), j.stream) != cudaSuccess)
                    return FDIT_QWEN21_PIPE_ERR_CUDA;
                const unsigned int rblocks =
                    (unsigned int)std::min<unsigned long long>((j.n_lat + 255ull) / 256ull, 1024ull);
                fdit_q21_apg_dots_kernel<<<rblocks, 256, 0, j.stream>>>(j.n_lat, j.v_cond_dev,
                                                                        j.v_uncond_dev, j.apg_stats_dev);
                fdit_q21_apg_apply_kernel<<<blocks, 256, 0, j.stream>>>(j.n_lat, j.v_cond_dev,
                                                                        j.v_uncond_dev, j.apg_stats_dev,
                                                                        cfg->cfg_scale, j.apg_eta);
            } else {
                fdit_q21_w5b_cfg_combine_kernel<<<blocks, 256, 0, j.stream>>>(j.n_lat, j.v_cond_dev,
                                                                              j.v_uncond_dev, cfg->cfg_scale);
            }
            if (cudaGetLastError() != cudaSuccess) return FDIT_QWEN21_PIPE_ERR_CUDA;
        }

        /* Euler FlowMatch update: dx = (sigma_{i+1} - sigma_i) * v with sigma decreasing 1 -> 0. */
        const float coef = sigmas[i + 1] - sigmas[i];
        const unsigned int blocks =
            (unsigned int)std::min<unsigned long long>((j.n_lat + 255ull) / 256ull, 65535ull);
        fdit_q21_w5b_euler_update_kernel<<<blocks, 256, 0, j.stream>>>(j.n_lat, j.x_dev, j.v_cond_dev, coef);
        if (cudaGetLastError() != cudaSuccess) return FDIT_QWEN21_PIPE_ERR_CUDA;
    }
    return FDIT_QWEN21_PIPE_OK;
}

} /* namespace */

/* ===================================================================== exports == */
/* Linkage comes from the extern "C" declarations in the public header; FDIT_API visibility is
 * repeated on the definitions so nm -g shows exactly these four T symbols. */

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
    int ref_slot_idx[4] = {0};        /* TE image_slots[] -> DiT ref splice points (filled in stage 1) */
    int uncond_ref_slot_idx[4] = {0}; /* TE image_slots[] for reference-conditioned uncond branch      */
    const bool uncond_has_vision = do_cfg && (num_refs > 0) && tokens_have_image_pad(uncond_token_ids_opt, uncond_len);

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
            /* Support BOTH official Qwen-Image-2.1 reference-conditioned uncond (when uncond_token_ids_opt
             * contains <|image_pad|> spans matching num_refs, per nodes_qwen.py:176-180) AND legacy text-only
             * uncond (0 vision spans). */
            const int cap_u = uncond_len + 64;
            const size_t cap_u_bytes = (size_t)cap_u * (size_t)FDIT_QWEN3VL_TE_HIDDEN_DIM * sizeof(float);
            if (cudaMalloc(&g.uncond_dev, cap_u_bytes) != cudaSuccess) return FDIT_QWEN21_PIPE_ERR_OOM;
            memset(&meta, 0, sizeof(meta));
            rc = fdit_qwen3vl_te_encode_tokens_f32(g.te, uncond_token_ids_opt, uncond_len,
                                                   uncond_has_vision ? te_refs : nullptr,
                                                   uncond_has_vision ? num_refs : 0,
                                                   g.uncond_dev, cap_u, &meta, stream);
            if (rc != 0) return eng_rc(rc);
            uncond_out_len = meta.out_seq_len;
            if (uncond_out_len <= 0 || uncond_out_len > cap_u) return FDIT_QWEN21_PIPE_INTERNAL;
            if (uncond_has_vision) {
                if (meta.num_image_slots != num_refs) return FDIT_QWEN21_PIPE_ERR_FORMAT;
                for (int32_t r = 0; r < num_refs; ++r) uncond_ref_slot_idx[r] = meta.image_slots[r];
            }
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
    FditQwen21RefLatent uncond_ref_arr[4];
    const char* init_raw_path = std::getenv("FDIT_Q21_INIT_RAW_F32");
    const float q21_denoise = query_env_float("FDIT_Q21_DENOISE", 0.02f, 1.0f, 1.0f);
    const bool want_init_lat = (init_raw_path && init_raw_path[0] && q21_denoise < 0.999f);
    if (num_refs > 0 || ctrl_active || want_init_lat) {
        const auto t_stage = Clock::now();
        FditQwen21VaeConfig vcfg;
        fill_vae_cfg(&vcfg, cfg);
        vcfg.tile_size_px = 0; /* Stage 2 ENCODE is <2.2 GB untiled -> zero encoder tile borders in ref/init latents! */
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

            uncond_ref_arr[r].latent_64chw_dev = lat;
            uncond_ref_arr[r].h_lat = rh;
            uncond_ref_arr[r].w_lat = rw;
            uncond_ref_arr[r].slot_idx = uncond_ref_slot_idx[r];
        }

        if (want_init_lat) {
            const size_t init_floats = (size_t)cfg->width * (size_t)cfg->height * 3u;
            std::vector<float> h_init(init_floats);
            FILE* fp = std::fopen(init_raw_path, "rb");
            if (!fp || std::fread(h_init.data(), sizeof(float), init_floats, fp) != init_floats) {
                if (fp) std::fclose(fp);
                return FDIT_QWEN21_PIPE_ERR_IO;
            }
            std::fclose(fp);
            float* d_init_rgb = nullptr;
            if (cudaMalloc(&d_init_rgb, init_floats * sizeof(float)) != cudaSuccess)
                return FDIT_QWEN21_PIPE_ERR_OOM;
            if (cudaMemcpy(d_init_rgb, h_init.data(), init_floats * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
                cudaFree(d_init_rgb);
                return FDIT_QWEN21_PIPE_ERR_CUDA;
            }
            if (cudaMalloc(&g.z_init_dev, n_lat * sizeof(float)) != cudaSuccess) {
                cudaFree(d_init_rgb);
                return FDIT_QWEN21_PIPE_ERR_OOM;
            }
            launch_poison(g.z_init_dev, n_lat, stream);
            int32_t irc = fdit_qwen21_vae_encode_f32(g.vae, d_init_rgb, cfg->width, cfg->height, 3, g.z_init_dev, stream);
            cudaStreamSynchronize(stream);
            cudaFree(d_init_rgb);
            if (irc != 0) return eng_rc(irc);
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

        const float apg_eta = do_cfg ? query_apg_eta() : -1.0f;
        const float fresca_shigh = do_cfg ? query_env_float("FDIT_Q21_FRESCA_SHIGH", 0.5f, 3.0f, -1.0f) : -1.0f;
        const int use_beta_sched = (std::getenv("FDIT_Q21_SCHED_BETA") && std::getenv("FDIT_Q21_SCHED_BETA")[0] == '1') ? 1 : 0;
        if (fresca_shigh > 0.0f) {
            if (cudaMalloc(&g.fresca_ws_dev, lat_bytes) != cudaSuccess) return FDIT_QWEN21_PIPE_ERR_OOM;
            if (cudaMalloc(&g.fresca_out_dev, lat_bytes) != cudaSuccess) return FDIT_QWEN21_PIPE_ERR_OOM;
        } else if (apg_eta >= 0.0f && cudaMalloc(&g.apg_stats_dev, 2 * sizeof(float)) != cudaSuccess) {
            return FDIT_QWEN21_PIPE_ERR_OOM;
        }

        /* FD-Q21-W7: ONE shared denoise loop for single AND batch runs (zero code divergence =>
         * a batch item is bit-identical to its standalone run by construction). */
        DenoiseJob job{};
        job.dit = g.dit;
        job.cfg = cfg;
        job.h_lat = h_lat;
        job.w_lat = w_lat;
        job.n_lat = n_lat;
        job.cond_dev = g.cond_dev;
        job.cond_out_len = cond_out_len;
        job.uncond_dev = g.uncond_dev;
        job.uncond_out_len = uncond_out_len;
        job.refs = (num_refs > 0) ? ref_arr : nullptr;
        job.num_refs = num_refs;
        job.uncond_refs = uncond_has_vision ? uncond_ref_arr : nullptr;
        job.num_uncond_refs = uncond_has_vision ? num_refs : 0;
        job.x_dev = g.x_dev;
        job.v_cond_dev = g.v_cond_dev;
        job.v_uncond_dev = g.v_uncond_dev;
        job.apg_stats_dev = g.apg_stats_dev;
        job.apg_eta = apg_eta;
        job.z_init_dev = g.z_init_dev;
        job.denoise = q21_denoise;
        job.use_beta_sched = use_beta_sched;
        job.fresca_s_high = fresca_shigh;
        job.fresca_ws_dev = g.fresca_ws_dev;
        job.fresca_out_dev = g.fresca_out_dev;
        job.hook_fn = hook_fn_arg;
        job.hook_ctx = hook_ctx_arg;
        job.stream = stream;
        const int32_t drc = denoise_flowmatch_item(job);
        if (drc != FDIT_QWEN21_PIPE_OK) return drc;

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

        /* Free the DiT + temporary RF cascade scratch NOW before stage 4 reloads the VAE. */
        if (g.z_init_dev)     { cudaFree(g.z_init_dev);     g.z_init_dev = nullptr; }
        if (g.fresca_ws_dev)  { cudaFree(g.fresca_ws_dev);  g.fresca_ws_dev = nullptr; }
        if (g.fresca_out_dev) { cudaFree(g.fresca_out_dev); g.fresca_out_dev = nullptr; }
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

/* ===================================================================== FD-Q21-W7 batch == */
namespace {

/* Zero-reload multi-image batch guard: owns engine handles + every cudaMalloc'd device buffer +
 * LoRA-folded temp checkpoint paths; releases ALL of them on destruction (success OR error) after
 * settling the caller stream => strictly 0 B VRAM/host leak on every path. Engine frees are NULL-safe. */
struct BatchGuard {
    cudaStream_t stream = nullptr;
    FditQwen3VlTe* te = nullptr;            /* stage 1 (freed explicitly after all encodes)    */
    FditQwen21Vae* vae = nullptr;           /* stage 2 and/or stage 4 slot                     */
    FditQwen21Dit* dit = nullptr;           /* stage 3 (one resident load per LoRA group)      */
    FditQwen21FunCtrl* fun_ctrl = nullptr;  /* stage 3 per-item control conditioning           */
    std::vector<float*> owned;              /* every cudaMalloc'd device buffer                */
    std::vector<std::string> temp_paths;    /* LoRA-folded temp checkpoints (removed on exit)  */

    ~BatchGuard() {
        /* Settle the caller stream first so no in-flight kernel can touch memory we release — this
         * covers EVERY early-return/error path, not just the happy path. stream == nullptr means the
         * DEFAULT stream: cudaStreamSynchronize(nullptr) settles the whole device, so ALWAYS sync
         * (skipping it would free buffers while default-stream work may still be in flight). */
        cudaStreamSynchronize(stream);
        (void)cudaGetLastError();
        if (fun_ctrl) { fdit_qwen21_fun_ctrl_free(fun_ctrl); fun_ctrl = nullptr; }
        if (dit)      { fdit_qwen21_dit_free(dit);           dit = nullptr; }
        if (vae)      { fdit_qwen21_vae_free(vae);           vae = nullptr; }
        if (te)       { fdit_qwen3vl_te_free(te);            te = nullptr; }
        for (float* p : owned) if (p) cudaFree(p);
        owned.clear();
        for (const std::string& s : temp_paths) if (!s.empty()) std::remove(s.c_str());
        temp_paths.clear();
    }

    /* Guard-tracked allocation: EVERY cudaMalloc in the batch path goes through here so the
     * destructor can release whatever survived an early error return (0 B leak on error paths). */
    float* alloc(size_t bytes) {
        float* p = nullptr;
        if (bytes == 0 || cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
        owned.push_back(p);
        return p;
    }

    /* Explicit early free (idempotent / NULL-safe): keeps transient staging out of VRAM while big
     * engines load. Nulls the tracked slot so the destructor never double-frees. Caller-owned
     * pointers are NEVER passed here (only g.alloc results). */
    void release(float* p) {
        if (!p) return;
        for (float*& q : owned) {
            if (q == p) { cudaFree(q); q = nullptr; return; }
        }
    }
};

/* Per-item host staging produced by stages 1-3 and consumed by stages 3-4. All vectors are plain
 * host memory (std::vector auto-cleans); device copies are transient and guard-tracked. */
struct BatchItemState {
    int h_lat = 0;
    int w_lat = 0;
    bool do_cfg = false;                  /* cfg_scale > 1.001f => uncond branch required */
    /* Stage 1 outputs (host compact [out_len, 4096] TE hidden states): */
    std::vector<float> cond_host;
    int cond_out_len = 0;
    std::vector<float> uncond_host;       /* empty when !do_cfg */
    int uncond_out_len = 0;
    int ref_slot_idx[4] = {0, 0, 0, 0};        /* TE image_slots[] -> DiT ref splice points */
    int uncond_ref_slot_idx[4] = {0, 0, 0, 0}; /* TE image_slots[] for uncond+vision branch */
    bool uncond_has_vision = false;
    /* Stage 2 outputs (host compact latents): */
    int ref_rh[4] = {0, 0, 0, 0};
    int ref_rw[4] = {0, 0, 0, 0};
    std::vector<std::vector<float>> ref_lat_host; /* [r] => [64, rh, rw] CHW floats */
    std::vector<float> ctrl_129_host;             /* [129, h_lat, w_lat]; empty iff no ctrl */
    /* Stage 3 output: */
    std::vector<float> latent_host;               /* [64, h_lat, w_lat] denoised latent */
};

/* One DiT residency group: items sharing the same effective load path (folded-LoRA temp per distinct
 * lora_strength, raw checkpoint when no fold is needed) AND the same use_prefix_cache flag. The common
 * batch case (all strengths equal) yields EXACTLY ONE group => fold ONCE + load DiT ONCE. */
struct DiTGroup {
    bool fold = false;             /* true => a folded temp checkpoint exists for lora_strength */
    float lora_strength = 0.0f;    /* meaningful when fold == true */
    int use_prefix_cache = 1;      /* frozen into the resident DiT config at load time */
    std::vector<int> members;      /* item indices served by this single DiT load */
};

/* Hygiene #1/#2 helpers: host<->device moves ALWAYS go through cudaMalloc'd buffers with explicit
 * sizeof(float)-multiplied byte counts — host std::vector::data() is never handed to a kernel. */
static bool upload_floats(BatchGuard& g, const std::vector<float>& src, float** out_dev) {
    const size_t n = src.size();
    if (n == 0) { *out_dev = nullptr; return true; }
    float* d = g.alloc(n * sizeof(float));   /* sizeof-multiplied byte count */
    if (!d) return false;
    if (cudaMemcpy(d, src.data(), n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        g.release(d);
        return false;
    }
    *out_dev = d;
    return true;
}

static bool download_floats(std::vector<float>& dst, const float* src, size_t n_floats) {
    dst.resize(n_floats);
    if (n_floats && cudaMemcpy(dst.data(), src, n_floats * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        dst.clear();
        return false;
    }
    return true;
}

} /* namespace (batch helpers) */

extern "C" FDIT_API int32_t fdit_qwen21_pipeline_run_batch_f32(
    const FditQwen21PipelinePaths* paths,
    const FditQwen21BatchItem* items,
    int32_t num_items,
    cudaStream_t stream) {

    const auto t_start = Clock::now();

    /* ---- Stage 0: strict upfront validation BEFORE any model load / CUDA work (pure host).
     * Every failure returns FDIT_QWEN21_PIPE_ERR_ARG with 0 B VRAM allocated (no guard yet). ---- */
    if (!paths || !items) return FDIT_QWEN21_PIPE_ERR_ARG;
    if (num_items < 1 || num_items > 64) return FDIT_QWEN21_PIPE_ERR_ARG;
    if (!paths->dit_path || !paths->te_path || !paths->vae_path) return FDIT_QWEN21_PIPE_ERR_ARG;

    for (int32_t k = 0; k < num_items; ++k) {
        const FditQwen21BatchItem& it = items[k];
        if (!valid_cfg(it.cfg)) return FDIT_QWEN21_PIPE_ERR_ARG;            /* also rejects NULL cfg */
        if (!it.cond_token_ids || it.cond_len <= 0) return FDIT_QWEN21_PIPE_ERR_ARG;
        if (!it.out_img_hwc_ptr) return FDIT_QWEN21_PIPE_ERR_ARG;
        if (it.reserved0 != 0) return FDIT_QWEN21_PIPE_ERR_ARG;
        if (it.out_is_device != 0 && it.out_is_device != 1) return FDIT_QWEN21_PIPE_ERR_ARG;
        if (it.cfg->cfg_scale > 1.001f && (!it.uncond_token_ids_opt || it.uncond_len <= 0))
            return FDIT_QWEN21_PIPE_ERR_ARG;
        if (it.num_refs < 0 || it.num_refs > 4) return FDIT_QWEN21_PIPE_ERR_ARG;
        if (it.num_refs > 0 && !it.ref_images_opt) return FDIT_QWEN21_PIPE_ERR_ARG; /* NULL array guard */
        for (int32_t r = 0; r < it.num_refs; ++r) {
            const FditQwen21PipelineRefImage& ref = it.ref_images_opt[r];
            if (!ref.rgb_hwc_ptr) return FDIT_QWEN21_PIPE_ERR_ARG;
            if (ref.width <= 0 || (ref.width % 16) != 0) return FDIT_QWEN21_PIPE_ERR_ARG;
            if (ref.height <= 0 || (ref.height % 16) != 0) return FDIT_QWEN21_PIPE_ERR_ARG;
            if (ref.is_device != 0 && ref.is_device != 1) return FDIT_QWEN21_PIPE_ERR_ARG;
        }
        if (!ctrl_input_valid(it.ctrl_opt)) return FDIT_QWEN21_PIPE_ERR_ARG;
        if (it.ctrl_opt && !paths->fun_ctrl_path_opt) return FDIT_QWEN21_PIPE_ERR_ARG;
    }

    BatchGuard g;
    g.stream = stream;

    std::vector<BatchItemState> st((size_t)num_items);
    for (int32_t k = 0; k < num_items; ++k) {
        st[(size_t)k].h_lat = items[k].cfg->height / 16;
        st[(size_t)k].w_lat = items[k].cfg->width / 16;
        st[(size_t)k].do_cfg = (items[k].cfg->cfg_scale > 1.001f);
    }

    /* ------------------------------------------------- Stage 1: TE encode ONCE for all -- */
    {
        const auto t_stage = Clock::now();
        FditQwen3VlTeConfig tecfg;
        fdit_qwen3vl_te_default_config(&tecfg);
        int32_t rc = fdit_qwen3vl_te_load(paths->te_path, &tecfg, &g.te);
        if (rc != 0) return eng_rc(rc);
        if (!g.te) return FDIT_QWEN21_PIPE_INTERNAL;

        for (int32_t k = 0; k < num_items; ++k) {
            const FditQwen21BatchItem& it = items[k];
            BatchItemState& s = st[(size_t)k];

            /* Forward reference images verbatim (host-or-device per is_device; TE stages internally —
             * the frozen W4 contract, identical to the standalone path). */
            FditQwen3VlRefImage te_refs[4];
            for (int32_t r = 0; r < it.num_refs; ++r) {
                te_refs[r].rgb_hwc_host_or_dev = it.ref_images_opt[r].rgb_hwc_ptr;
                te_refs[r].width = it.ref_images_opt[r].width;
                te_refs[r].height = it.ref_images_opt[r].height;
                te_refs[r].is_device = it.ref_images_opt[r].is_device;
            }

            /* Encode only strips/drops tokens => out_seq_len <= input len; +64 margin on capacity. */
            const int cap = it.cond_len + 64;
            float* cond_dev = g.alloc((size_t)cap * (size_t)FDIT_QWEN3VL_TE_HIDDEN_DIM * sizeof(float));
            if (!cond_dev) return FDIT_QWEN21_PIPE_ERR_OOM;

            FditQwen3VlEncodeOutput meta;
            memset(&meta, 0, sizeof(meta));
            rc = fdit_qwen3vl_te_encode_tokens_f32(g.te, it.cond_token_ids, it.cond_len,
                                                   it.num_refs > 0 ? te_refs : nullptr, it.num_refs,
                                                   cond_dev, cap, &meta, stream);
            if (rc != 0) return eng_rc(rc);   /* guard releases cond_dev */
            s.cond_out_len = meta.out_seq_len;
            if (s.cond_out_len <= 0 || s.cond_out_len > cap) return FDIT_QWEN21_PIPE_INTERNAL;

            /* keep_vision_tokens==0 drops every image span and records its surviving-output index in
             * image_slots[] — exactly the DiT ref splice points. Demand one slot per supplied ref. */
            if (it.num_refs > 0 && meta.num_image_slots != it.num_refs) return FDIT_QWEN21_PIPE_ERR_FORMAT;
            for (int32_t r = 0; r < it.num_refs; ++r) s.ref_slot_idx[r] = meta.image_slots[r];

            /* Settle FIRST so the encode kernels can no longer read the device buffer, THEN compact
             * [out_len, 4096] F32 -> host staging (hygiene #2: sizeof-multiplied DtoH). */
            if (cudaStreamSynchronize(stream) != cudaSuccess) return FDIT_QWEN21_PIPE_ERR_CUDA;
            if (!download_floats(s.cond_host, cond_dev,
                                 (size_t)s.cond_out_len * (size_t)FDIT_QWEN3VL_TE_HIDDEN_DIM))
                return FDIT_QWEN21_PIPE_ERR_CUDA;
            g.release(cond_dev);   /* device copy is transient: stage 3 re-uploads from host */

            if (s.do_cfg) {
                s.uncond_has_vision = (it.num_refs > 0) && tokens_have_image_pad(it.uncond_token_ids_opt, it.uncond_len);
                const int cap_u = it.uncond_len + 64;
                float* uncond_dev = g.alloc((size_t)cap_u * (size_t)FDIT_QWEN3VL_TE_HIDDEN_DIM * sizeof(float));
                if (!uncond_dev) return FDIT_QWEN21_PIPE_ERR_OOM;
                memset(&meta, 0, sizeof(meta));
                rc = fdit_qwen3vl_te_encode_tokens_f32(g.te, it.uncond_token_ids_opt, it.uncond_len,
                                                       s.uncond_has_vision ? te_refs : nullptr,
                                                       s.uncond_has_vision ? it.num_refs : 0,
                                                       uncond_dev, cap_u, &meta, stream);
                if (rc != 0) return eng_rc(rc);
                s.uncond_out_len = meta.out_seq_len;
                if (s.uncond_out_len <= 0 || s.uncond_out_len > cap_u) return FDIT_QWEN21_PIPE_INTERNAL;
                if (s.uncond_has_vision) {
                    if (meta.num_image_slots != it.num_refs) return FDIT_QWEN21_PIPE_ERR_FORMAT;
                    for (int32_t r = 0; r < it.num_refs; ++r) s.uncond_ref_slot_idx[r] = meta.image_slots[r];
                }
                if (cudaStreamSynchronize(stream) != cudaSuccess) return FDIT_QWEN21_PIPE_ERR_CUDA;
                if (!download_floats(s.uncond_host, uncond_dev,
                                     (size_t)s.uncond_out_len * (size_t)FDIT_QWEN3VL_TE_HIDDEN_DIM))
                    return FDIT_QWEN21_PIPE_ERR_CUDA;
                g.release(uncond_dev);
            }
        }

        /* Settle the stream before releasing TE-owned buffers that encode kernels may still read. */
        if (cudaStreamSynchronize(stream) != cudaSuccess) return FDIT_QWEN21_PIPE_ERR_CUDA;
        fdit_qwen3vl_te_free(g.te); /* release the streamed TE COMPLETELY before Stage 2 */
        g.te = nullptr;
        std::printf("[fdit-q21-w7] stage1 TE encode x%d: %.2f ms\n", num_items, ms_since(t_stage));
    }

    /* ------------------------- Stage 2: VAE ref/ctrl encode ONCE (skipped for pure T2I) -- */
    {
        int first_need = -1;
        for (int32_t k = 0; k < num_items; ++k) {
            if (items[k].num_refs > 0 || items[k].ctrl_opt) { first_need = k; break; }
        }
        if (first_need < 0) {
            std::printf("[fdit-q21-w7] stage2 skipped: pure T2I batch (no refs/ctrl)\n");
        } else {
            const auto t_stage = Clock::now();
            FditQwen21VaeConfig vcfg;
            fill_vae_cfg(&vcfg, items[(size_t)first_need].cfg); /* encode ignores tile/rgba knobs */
            int32_t rc = fdit_qwen21_vae_load(paths->vae_path, &vcfg, &g.vae);
            if (rc != 0) return eng_rc(rc);

            for (int32_t k = 0; k < num_items; ++k) {
                const FditQwen21BatchItem& it = items[k];
                BatchItemState& s = st[(size_t)k];

                /* ---- reference-image latents -> compact host [64, rh, rw] (~1 MiB each) ---- */
                s.ref_lat_host.resize((size_t)it.num_refs);
                for (int32_t r = 0; r < it.num_refs; ++r) {
                    const FditQwen21PipelineRefImage& ref = it.ref_images_opt[r];
                    const int rh = ref.height / 16;
                    const int rw = ref.width / 16;
                    s.ref_rh[r] = rh;
                    s.ref_rw[r] = rw;

                    /* Hygiene rule #1/#2: host pointers are staged HtoD with sizeof-multiplied counts —
                     * never handed to a kernel directly. Device pointers are used as-is. */
                    const float* img_dev = ref.rgb_hwc_ptr;
                    float* staging = nullptr;
                    if (!ref.is_device) {
                        const size_t img_bytes = (size_t)ref.width * (size_t)ref.height * 3u * sizeof(float);
                        staging = g.alloc(img_bytes);
                        if (!staging) return FDIT_QWEN21_PIPE_ERR_OOM;
                        if (cudaMemcpy(staging, ref.rgb_hwc_ptr, img_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
                            return FDIT_QWEN21_PIPE_ERR_CUDA;
                        img_dev = staging;
                    }

                    const unsigned long long n_ref_lat =
                        64ull * (unsigned long long)rh * (unsigned long long)rw;
                    float* lat = g.alloc((size_t)n_ref_lat * sizeof(float));
                    if (!lat) return FDIT_QWEN21_PIPE_ERR_OOM;
                    launch_poison(lat, n_ref_lat, stream); /* hygiene #3 */

                    rc = fdit_qwen21_vae_encode_f32(g.vae, img_dev, ref.width, ref.height, 3, lat, stream);
                    if (rc != 0) return eng_rc(rc);

                    /* Settle so no in-flight kernel can read these buffers, download the compact latent
                     * to host, THEN release both device copies (zero resident surplus into stage 3). */
                    if (cudaStreamSynchronize(stream) != cudaSuccess) return FDIT_QWEN21_PIPE_ERR_CUDA;
                    if (!download_floats(s.ref_lat_host[(size_t)r], lat, (size_t)n_ref_lat))
                        return FDIT_QWEN21_PIPE_ERR_CUDA;
                    g.release(staging);
                    g.release(lat);
                }

                /* ---- FD-Q21-W5c-equivalent: pack the live 129-ch ctrl conditioning to host ---- */
                if (it.ctrl_opt) {
                    const FditQwen21PipelineControlInput* c = it.ctrl_opt;
                    const int CW = it.cfg->width, CHGT = it.cfg->height; /* source pixel dims == output dims */
                    const size_t h_l = (size_t)s.h_lat, w_l = (size_t)s.w_lat;

                    /* Hygiene #1/#2: host pointers staged HtoD into guard-owned buffers with
                     * sizeof-multiplied byte counts; device pointers used as-is (never freed here).
                     * Slots mirror the standalone ctrl_staging[3]: 0=src, 1=mask, 2=control rgb. */
                    const float* cdev[3] = {nullptr, nullptr, nullptr};
                    float* cowned[3] = {nullptr, nullptr, nullptr};
                    auto stage_rgb = [&](const float* p, int is_device, size_t n_floats, int slot) -> bool {
                        if (is_device) { cdev[slot] = p; return true; }
                        float* d = g.alloc(n_floats * sizeof(float));
                        if (!d) return false;
                        if (cudaMemcpy(d, p, n_floats * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
                            g.release(d);
                            return false;
                        }
                        cdev[slot] = d;
                        cowned[slot] = d;
                        return true;
                    };

                    const bool has_inpaint = (c->inpaint_src_rgb_opt != nullptr);
                    if (has_inpaint) {
                        if (!stage_rgb(c->inpaint_src_rgb_opt, c->is_device,
                                       (size_t)CW * (size_t)CHGT * 3u, 0)) return FDIT_QWEN21_PIPE_ERR_OOM;
                        if (!stage_rgb(c->inpaint_mask_hw_opt, c->is_device,
                                       (size_t)CW * (size_t)CHGT, 1)) return FDIT_QWEN21_PIPE_ERR_OOM;
                    }
                    if (c->control_rgb_opt) {
                        if (!stage_rgb(c->control_rgb_opt, c->is_device,
                                       (size_t)CW * (size_t)CHGT * 3u, 2)) return FDIT_QWEN21_PIPE_ERR_OOM;
                    }

                    const size_t keep_bytes = h_l * w_l * sizeof(float);
                    const size_t rgb_bytes = (size_t)CW * (size_t)CHGT * 3u * sizeof(float);
                    const size_t lat64_bytes = 64ull * h_l * w_l * sizeof(float);
                    float* inpaint_rgb = g.alloc(rgb_bytes);
                    float* keep_lat    = g.alloc(keep_bytes);
                    float* inpaint_64  = g.alloc(lat64_bytes);
                    float* ctrl_64     = cdev[2] ? g.alloc(lat64_bytes) : nullptr;
                    float* ctrl_129    = g.alloc(129ull * h_l * w_l * sizeof(float));
                    if (!inpaint_rgb || !keep_lat || !inpaint_64 || !ctrl_129 || (cdev[2] && !ctrl_64))
                        return FDIT_QWEN21_PIPE_ERR_OOM; /* guard frees whatever got allocated */

                    /* Hygiene #3: poison every device output buffer before use. */
                    launch_poison(keep_lat, h_l * w_l, stream);
                    launch_poison(inpaint_64, 64ull * h_l * w_l, stream);
                    if (ctrl_64) launch_poison(ctrl_64, 64ull * h_l * w_l, stream);
                    launch_poison(ctrl_129, 129ull * h_l * w_l, stream);

                    int32_t crc;
                    if (has_inpaint) {
                        crc = fdit_qwen21_fun_ctrl_prepare_inpaint_image_f32(cdev[0], cdev[1], CW, CHGT,
                                                                             inpaint_rgb, keep_lat,
                                                                             (int)h_l, (int)w_l, stream);
                        if (crc != 0) return eng_rc(crc);
                        crc = fdit_qwen21_vae_encode_f32(g.vae, inpaint_rgb, CW, CHGT, 3, inpaint_64, stream);
                        if (crc != 0) return eng_rc(crc);
                    } else {
                        if (cudaMemsetAsync(keep_lat, 0, keep_bytes, stream) != cudaSuccess)
                            return FDIT_QWEN21_PIPE_ERR_CUDA;
                        if (cudaMemsetAsync(inpaint_64, 0, lat64_bytes, stream) != cudaSuccess)
                            return FDIT_QWEN21_PIPE_ERR_CUDA;
                    }
                    if (cdev[2]) {
                        crc = fdit_qwen21_vae_encode_f32(g.vae, cdev[2], CW, CHGT, 3, ctrl_64, stream);
                        if (crc != 0) return eng_rc(crc);
                    } else {
                        ctrl_64 = nullptr;   /* pack_129 treats a NULL control plane as an exact zero plane */
                    }
                    crc = fdit_qwen21_fun_ctrl_pack_129_f32(ctrl_64, keep_lat, inpaint_64,
                                                            (int)h_l, (int)w_l, ctrl_129, stream);
                    if (crc != 0) return eng_rc(crc);

                    /* Settle BEFORE releasing temps / downloading: no in-flight kernel can touch them. */
                    if (cudaStreamSynchronize(stream) != cudaSuccess) return FDIT_QWEN21_PIPE_ERR_CUDA;
                    if (!download_floats(s.ctrl_129_host, ctrl_129, 129ull * h_l * w_l))
                        return FDIT_QWEN21_PIPE_ERR_CUDA;

                    /* Every temporary + host staging copy is freed BEFORE the VAE unloads. */
                    g.release(inpaint_rgb); g.release(keep_lat); g.release(inpaint_64);
                    g.release(ctrl_64);     g.release(ctrl_129);
                    for (int i = 0; i < 3; ++i) g.release(cowned[i]);
                }
            }

            if (cudaStreamSynchronize(stream) != cudaSuccess) return FDIT_QWEN21_PIPE_ERR_CUDA;
            fdit_qwen21_vae_free(g.vae); /* release the VAE COMPLETELY before Stage 3 */
            g.vae = nullptr;
            std::printf("[fdit-q21-w7] stage2 ref+ctrl encode: %.2f ms\n", ms_since(t_stage));
        }
    }

    /* ------------------------------------- Stage 3: DiT denoise ONCE per LoRA group -- */
    {
        const auto t_stage = Clock::now();

        /* FunCtrl residency cache: items sharing identical (strength, start_percent, end_percent)
         * reuse ONE resident load instead of reloading per item; freed COMPLETELY after the last
         * group below, before Stage 4 reloads the VAE (sentinels force the first load). */
        float fc_key_strength = -1e30f, fc_key_start = -1e30f, fc_key_end = -1e30f;

        /* Group items by effective DiT load config: folded-LoRA temp per distinct lora_strength
         * (+ use_prefix_cache frozen into the resident config). Common case => ONE group => fold
         * ONCE + load DiT ONCE for the whole batch. */
        std::vector<DiTGroup> groups;
        for (int32_t k = 0; k < num_items; ++k) {
            const FditQwen21PipelineConfig* c = items[k].cfg;
            const bool fold_k = (paths->lora_path_opt != nullptr && fabsf(c->lora_strength) > 1e-6f);
            DiTGroup* grp = nullptr;
            for (DiTGroup& cand : groups) {
                if (cand.fold == fold_k && cand.use_prefix_cache == c->use_prefix_cache &&
                    (!fold_k || cand.lora_strength == c->lora_strength)) { grp = &cand; break; }
            }
            if (!grp) {
                groups.push_back(DiTGroup());
                grp = &groups.back();
                grp->fold = fold_k;
                grp->lora_strength = c->lora_strength;
                grp->use_prefix_cache = c->use_prefix_cache;
            }
            grp->members.push_back(k);
        }

        for (size_t gi = 0; gi < groups.size(); ++gi) {
            const DiTGroup& grp = groups[gi];

            /* Optional W5a LoRA: fold ONCE per distinct strength into an atomic temp checkpoint and
             * load THAT. Never fails silently — fold errors propagate with stats. */
            const char* dit_load_path = paths->dit_path;
            std::string folded_tmp;   /* stable storage outliving the load call below */
            if (grp.fold) {
                folded_tmp = std::string(paths->dit_path) + ".q21w7.lora-folded." +
                             std::to_string((long)gi) + ".tmp";
                FditLoraFoldOptions opts;
                fdit_lora_fold_options_default(&opts); /* deterministic per-key CRC32 seeding (seed=0) */
                const char* lora_paths[1] = {paths->lora_path_opt};
                const float lora_strengths[1] = {grp.lora_strength};
                FditLoraFoldStats stats;
                memset(&stats, 0, sizeof(stats));
                /* Track the temp path BEFORE folding so a partially written checkpoint is removed on
                 * EVERY exit path (fold failure included — the guard deletes it in its destructor). */
                g.temp_paths.push_back(folded_tmp);
                const int32_t frc = fdit_lora_fold_convrot(paths->dit_path, lora_paths, lora_strengths, 1,
                                                           folded_tmp.c_str(), &opts, nullptr, nullptr,
                                                           &stats);
                if (frc != FDIT_LORA_OK) {
                    std::fprintf(stderr, "[fdit-q21-w7] LoRA fold failed (%d): %s\n", frc, stats.error_msg);
                    return eng_rc(frc);   /* guard removes any partially written temp file */
                }
                dit_load_path = folded_tmp.c_str();
                std::printf("[fdit-q21-w7] LoRA folded (strength=%.3f): %.2f ms (%d mapped, %d i8 layers)\n",
                            grp.lora_strength, stats.elapsed_ms, stats.mapped_count, stats.i8_layers_folded);
            }

            FditQwen21DitConfig dcfg;
            fdit_qwen21_dit_default_config(&dcfg);
            dcfg.use_prefix_kv_cache = grp.use_prefix_cache; /* turbo auto-detected from checkpoint keys */
            int32_t rc = fdit_qwen21_dit_load(dit_load_path, &dcfg, &g.dit);
            if (rc != 0) return eng_rc(rc);

            for (size_t mi = 0; mi < grp.members.size(); ++mi) {
                const int32_t k = grp.members[mi];
                const FditQwen21BatchItem& it = items[k];
                BatchItemState& s = st[(size_t)k];
                const int h_lat = s.h_lat, w_lat = s.w_lat;
                const unsigned long long n_lat =
                    64ull * (unsigned long long)h_lat * (unsigned long long)w_lat;

                /* 100% item independence: drop ANY prefix-cache state left by the previous item. */
                fdit_qwen21_dit_clear_prefix_cache(g.dit);

                /* Upload this item's host-staged context/refs to fresh device buffers. */
                float* cond_dev = nullptr;
                float* uncond_dev = nullptr;
                if (!upload_floats(g, s.cond_host, &cond_dev)) return FDIT_QWEN21_PIPE_ERR_OOM;
                if (s.do_cfg && !upload_floats(g, s.uncond_host, &uncond_dev)) return FDIT_QWEN21_PIPE_ERR_OOM;

                FditQwen21RefLatent ref_arr[4];
                FditQwen21RefLatent uncond_ref_arr[4];
                float* ref_lat_dev[4] = {nullptr, nullptr, nullptr, nullptr};
                for (int32_t r = 0; r < it.num_refs; ++r) {
                    float* rl = nullptr;
                    if (!upload_floats(g, s.ref_lat_host[(size_t)r], &rl)) return FDIT_QWEN21_PIPE_ERR_OOM;
                    ref_lat_dev[r] = rl;
                    ref_arr[r].latent_64chw_dev = rl;
                    ref_arr[r].h_lat = s.ref_rh[r];
                    ref_arr[r].w_lat = s.ref_rw[r];
                    ref_arr[r].slot_idx = s.ref_slot_idx[r]; /* TE-recorded splice point */

                    uncond_ref_arr[r].latent_64chw_dev = rl;
                    uncond_ref_arr[r].h_lat = s.ref_rh[r];
                    uncond_ref_arr[r].w_lat = s.ref_rw[r];
                    uncond_ref_arr[r].slot_idx = s.uncond_ref_slot_idx[r];
                }

                /* Allocate + poison (hygiene #3) the running latent and velocity buffers. */
                const size_t lat_bytes = (size_t)n_lat * sizeof(float);
                float* x_dev = g.alloc(lat_bytes);
                float* v_cond_dev = g.alloc(lat_bytes);
                float* v_uncond_dev = s.do_cfg ? g.alloc(lat_bytes) : nullptr;
                if (!x_dev || !v_cond_dev || (s.do_cfg && !v_uncond_dev)) return FDIT_QWEN21_PIPE_ERR_OOM;
                launch_poison(x_dev, n_lat, stream);
                launch_poison(v_cond_dev, n_lat, stream);
                if (s.do_cfg) launch_poison(v_uncond_dev, n_lat, stream);

                /* FD-Q21-W5c-equivalent live FunControlNet injection setup for THIS item. */
                FditQwen21BlockHookFn hook_fn_arg = nullptr;
                void* hook_ctx_arg = nullptr;
                W5cHookArgs w5c_args;
                memset(&w5c_args, 0, sizeof(w5c_args));
                float *ctrl_chw_dev = nullptr, *ctrl_tok_dev = nullptr, *ctrl_cstate_dev = nullptr;
                if (it.ctrl_opt) {   /* fun_ctrl_path_opt presence validated upfront in stage 0 */
                    FditQwen21FunCtrlConfig fcfg;
                    fdit_qwen21_fun_ctrl_default_config(&fcfg);
                    fcfg.stream_blocks_low_vram = 1;              /* ~254-420 MiB streamed VRAM budget */
                    fcfg.strength = it.cfg->ctrl_strength;
                    fcfg.start_percent = it.ctrl_opt->start_percent;
                    fcfg.end_percent = it.ctrl_opt->end_percent;
                    const bool fc_reuse = (g.fun_ctrl != nullptr &&
                                           fc_key_strength == fcfg.strength &&
                                           fc_key_start == fcfg.start_percent &&
                                           fc_key_end == fcfg.end_percent);
                    if (!fc_reuse) {
                        if (g.fun_ctrl) { fdit_qwen21_fun_ctrl_free(g.fun_ctrl); g.fun_ctrl = nullptr; }
                        int32_t crc = fdit_qwen21_fun_ctrl_load(paths->fun_ctrl_path_opt, &fcfg, &g.fun_ctrl);
                        if (crc != 0) return eng_rc(crc);
                        fc_key_strength = fcfg.strength;
                        fc_key_start = fcfg.start_percent;
                        fc_key_end = fcfg.end_percent;
                    }

                    long ref_tokens = 0;
                    for (int32_t r = 0; r < it.num_refs; ++r) {
                        ref_tokens += static_cast<long>(s.ref_rh[r]) * static_cast<long>(s.ref_rw[r]);
                    }
                    const long hw_l = static_cast<long>(h_lat) * static_cast<long>(w_lat);
                    const long total_len = static_cast<long>(s.cond_out_len) + ref_tokens + hw_l;
                    const long prefix_len = total_len - hw_l;   /* == cond_out_len + ref_tokens */

                    if (!upload_floats(g, s.ctrl_129_host, &ctrl_chw_dev)) return FDIT_QWEN21_PIPE_ERR_OOM;
                    ctrl_tok_dev = g.alloc((size_t)total_len * 129u * sizeof(float));
                    ctrl_cstate_dev = g.alloc((size_t)total_len * 4096u * sizeof(float));
                    if (!ctrl_tok_dev || !ctrl_cstate_dev) return FDIT_QWEN21_PIPE_ERR_OOM;
                    launch_poison(ctrl_tok_dev,
                                  (unsigned long long)((size_t)total_len * 129u), stream);
                    launch_poison(ctrl_cstate_dev,
                                  (unsigned long long)((size_t)total_len * 4096u), stream);
                    fdit_q21_w5c_scatter_ctrl_kernel<<<static_cast<unsigned>(total_len), 128, 0, stream>>>(
                        ctrl_chw_dev, ctrl_tok_dev, static_cast<int>(prefix_len), static_cast<int>(hw_l));
                    if (cudaGetLastError() != cudaSuccess) return FDIT_QWEN21_PIPE_ERR_CUDA;

                    w5c_args.fun_ctrl = g.fun_ctrl;
                    w5c_args.ctrl_129_tok_dev = ctrl_tok_dev;
                    w5c_args.c_state_dev = ctrl_cstate_dev;
                    w5c_args.sigma_low = 1.0f - it.ctrl_opt->end_percent;
                    w5c_args.sigma_high = 1.0f - it.ctrl_opt->start_percent;
                    hook_fn_arg = fdit_q21_w5c_fun_ctrl_hook;
                    hook_ctx_arg = &w5c_args;   /* lives until end of this item iteration */
                }

                const float apg_eta = s.do_cfg ? query_apg_eta() : -1.0f;
                float* apg_stats_dev = (apg_eta >= 0.0f) ? g.alloc(2 * sizeof(float)) : nullptr;
                if (apg_eta >= 0.0f && !apg_stats_dev) return FDIT_QWEN21_PIPE_ERR_OOM;

                /* THE shared denoise loop — bit-identical to standalone by construction. */
                DenoiseJob job{};
                job.dit = g.dit;
                job.cfg = it.cfg;
                job.h_lat = h_lat;
                job.w_lat = w_lat;
                job.n_lat = n_lat;
                job.cond_dev = cond_dev;
                job.cond_out_len = s.cond_out_len;
                job.uncond_dev = uncond_dev;
                job.uncond_out_len = s.uncond_out_len;
                job.refs = (it.num_refs > 0) ? ref_arr : nullptr;
                job.num_refs = it.num_refs;
                job.uncond_refs = s.uncond_has_vision ? uncond_ref_arr : nullptr;
                job.num_uncond_refs = s.uncond_has_vision ? it.num_refs : 0;
                job.x_dev = x_dev;
                job.v_cond_dev = v_cond_dev;
                job.v_uncond_dev = v_uncond_dev;
                job.apg_stats_dev = apg_stats_dev;
                job.apg_eta = apg_eta;
                job.hook_fn = hook_fn_arg;
                job.hook_ctx = hook_ctx_arg;
                job.stream = stream;
                const int32_t drc = denoise_flowmatch_item(job);
                if (drc != FDIT_QWEN21_PIPE_OK) return drc;

                /* Settle BEFORE download/release so no in-flight kernel can touch freed memory. */
                if (cudaStreamSynchronize(stream) != cudaSuccess) return FDIT_QWEN21_PIPE_ERR_CUDA;
                if (cudaGetLastError() != cudaSuccess) return FDIT_QWEN21_PIPE_ERR_CUDA;

                /* Stage the final denoised latent [64, h_lat, w_lat] to host (~1 MiB per image). */
                if (!download_floats(s.latent_host, x_dev, (size_t)n_lat)) return FDIT_QWEN21_PIPE_ERR_CUDA;

                /* Free item k's device scratch completely before the next item (FunCtrl stays
                 * cached across equal-parameter items; released after the last group below). */
                g.release(cond_dev); g.release(uncond_dev);
                for (int32_t r = 0; r < it.num_refs; ++r) g.release(ref_lat_dev[r]);
                g.release(x_dev); g.release(v_cond_dev); g.release(v_uncond_dev); g.release(apg_stats_dev);
                g.release(ctrl_chw_dev); g.release(ctrl_tok_dev); g.release(ctrl_cstate_dev);

                std::printf("[fdit-q21-w7] stage3 item %d/%d denoised: %d steps%s\n", k + 1, num_items,
                            it.cfg->num_steps, s.do_cfg ? ", CFG" : "");
            }

            /* Settle + release the resident DiT COMPLETELY before Stage 4 reloads the VAE. */
            if (cudaStreamSynchronize(stream) != cudaSuccess) return FDIT_QWEN21_PIPE_ERR_CUDA;
            fdit_qwen21_dit_free(g.dit);
            g.dit = nullptr;
        }

        /* Release the cached FunCtrl COMPLETELY before Stage 4 reloads the VAE. */
        if (g.fun_ctrl) { fdit_qwen21_fun_ctrl_free(g.fun_ctrl); g.fun_ctrl = nullptr; }

        std::printf("[fdit-q21-w7] stage3 denoise (%zu LoRA group%s): %.2f ms\n", groups.size(),
                    groups.size() == 1 ? "" : "s", ms_since(t_stage));
    }

    /* ------------------------------------- Stage 4: VAE texture-fix decode ONCE -- */
    {
        const auto t_stage = Clock::now();
        int32_t cur_tile = -1;   /* decode-relevant knobs of the currently resident VAE config */
        int32_t cur_rgba = -1;   /* (-1 sentinels force the first load) */

        for (int32_t k = 0; k < num_items; ++k) {
            const FditQwen21BatchItem& it = items[k];
            BatchItemState& s = st[(size_t)k];

            FditQwen21VaeConfig vcfg;
            fill_vae_cfg(&vcfg, it.cfg);
            /* Common case: ONE resident VAE serves every item. If a later item requests different
             * decode-relevant knobs (tile size / RGBA output), free + reload once for that config —
             * strict per-item parity with standalone runs is preserved either way. */
            if (!g.vae || vcfg.tile_size_px != cur_tile || vcfg.output_rgba != cur_rgba) {
                if (g.vae) {
                    if (cudaStreamSynchronize(stream) != cudaSuccess) return FDIT_QWEN21_PIPE_ERR_CUDA;
                    fdit_qwen21_vae_free(g.vae);
                    g.vae = nullptr;
                }
                int32_t rc = fdit_qwen21_vae_load(paths->vae_path, &vcfg, &g.vae);
                if (rc != 0) return eng_rc(rc);
                cur_tile = vcfg.tile_size_px;
                cur_rgba = vcfg.output_rgba;
            }

            const int h_lat = s.h_lat, w_lat = s.w_lat;
            const unsigned long long n_lat =
                64ull * (unsigned long long)h_lat * (unsigned long long)w_lat;

            /* Upload the host-staged denoised latent into a fresh poisoned device buffer. */
            float* lat_dev = g.alloc((size_t)n_lat * sizeof(float));
            if (!lat_dev) return FDIT_QWEN21_PIPE_ERR_OOM;
            launch_poison(lat_dev, n_lat, stream); /* hygiene #3 */
            /* Same-stream ordering: the H2D upload rides `stream` right behind the poison kernel —
             * a synchronous stream-0 cudaMemcpy here would race the queued poison writes. */
            if (cudaMemcpyAsync(lat_dev, s.latent_host.data(), (size_t)n_lat * sizeof(float),
                                cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                g.release(lat_dev);
                return FDIT_QWEN21_PIPE_ERR_CUDA;
            }

            const int OW = it.cfg->width, OH = it.cfg->height;   /* == w_lat*16, h_lat*16 */
            const size_t n_out = (size_t)OW * (size_t)OH * (size_t)it.cfg->out_channels;

            int32_t rc;
            if (it.out_is_device == 1) {
                /* Caller-owned DEVICE buffer: decode straight into it (identical to standalone). */
                rc = fdit_qwen21_vae_decode_f32(g.vae, lat_dev, h_lat, w_lat, it.out_img_hwc_ptr,
                                                it.cfg->out_channels, stream);
                if (rc != 0) { g.release(lat_dev); return eng_rc(rc); }
            } else {
                /* HOST buffer: decode into an internal poisoned device buffer, then D2H with
                 * sizeof-multiplied byte counts + settle (hygiene #1/#2). */
                float* out_dev = g.alloc(n_out * sizeof(float));
                if (!out_dev) { g.release(lat_dev); return FDIT_QWEN21_PIPE_ERR_OOM; }
                launch_poison(out_dev, n_out, stream); /* hygiene #3 */
                rc = fdit_qwen21_vae_decode_f32(g.vae, lat_dev, h_lat, w_lat, out_dev,
                                                it.cfg->out_channels, stream);
                if (rc != 0) { g.release(lat_dev); g.release(out_dev); return eng_rc(rc); }
                if (cudaMemcpyAsync(it.out_img_hwc_ptr, out_dev, n_out * sizeof(float),
                                    cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                    g.release(lat_dev); g.release(out_dev);
                    return FDIT_QWEN21_PIPE_ERR_CUDA;
                }
                if (cudaStreamSynchronize(stream) != cudaSuccess) {
                    g.release(lat_dev); g.release(out_dev);
                    return FDIT_QWEN21_PIPE_ERR_CUDA;
                }
                g.release(out_dev);
            }

            if (cudaStreamSynchronize(stream) != cudaSuccess) { g.release(lat_dev); return FDIT_QWEN21_PIPE_ERR_CUDA; }
            g.release(lat_dev);   /* free item k's decode scratch before the next item */

            std::printf("[fdit-q21-w7] stage4 item %d/%d decoded (%dx%d ch=%d%s)\n", k + 1, num_items, OW, OH,
                        it.cfg->out_channels, it.out_is_device ? ", dev-out" : ", host-out");
        }

        fdit_qwen21_vae_free(g.vae); /* release the VAE completely after the last decode */
        g.vae = nullptr;

        /* Make every output complete + error-free for the caller before handing back control. */
        if (cudaStreamSynchronize(stream) != cudaSuccess) return FDIT_QWEN21_PIPE_ERR_CUDA;
        if (cudaGetLastError() != cudaSuccess) return FDIT_QWEN21_PIPE_ERR_CUDA;

        std::printf("[fdit-q21-w7] stage4 decode x%d: %.2f ms | BATCH wall: %.2f s\n", num_items,
                    ms_since(t_stage), ms_since(t_start) / 1000.0);
    }

    return FDIT_QWEN21_PIPE_OK; /* guard releases every remaining buffer => strictly 0 B leak */
}
