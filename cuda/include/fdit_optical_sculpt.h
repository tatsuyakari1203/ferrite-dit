#ifndef FDIT_OPTICAL_SCULPT_H
#define FDIT_OPTICAL_SCULPT_H

/*
 * Ferrite-DiT Wave FD-W24a — Pure-CUDA V7 Zero-Silhouette-Mask Optical 3D Sculpt
 * & Pro Fashion D&B engine (fdit_optical_sculpt). Eliminates ALL subject-silhouette
 * mask halos mathematically (ZERO BEN3/M_bg cutout darkening) while accelerating
 * the V7 Pure-Optical 3D relief + geometric Cos^4-style r^4 vignette + uniform
 * deep-black anti-veil + interior-only face highlight dodge toward < 8.5 ms @ 26MP
 * (6240x4160) on sm_80 / sm_120 class hardware (~220x faster than the PyTorch 1.9s
 * reference).
 *
 * Two C ABI exports added to libferrite_dit.so (the ONLY two nm -g T symbols):
 *   - `fdit_optical_sculpt_default_config`: fills the pointer-free POD config with
 *     the documented defaults (NULL-safe no-op). sizeof == 64, alignof == 4.
 *   - `fdit_optical_sculpt_apply_rgb_f32`: full V7 optical sculpt pipeline over
 *     CUDA DEVICE-resident RGB buffers. Every buffer pointer is a device pointer —
 *     ZERO H2D/D2H staging ever happens on the compute path (the only cudaMemcpy is
 *     the bit-exact DeviceToDevice passthrough copy when opacity <= 0). cfg is a
 *     host pointer; stream may be NULL (default stream semantics). dst == src
 *     (exact in-place aliasing) is fully supported and bitwise identical to the
 *     out-of-place run; partial overlap of any two buffers is rejected (-2).
 *     Return codes: 0 success, -1 NULL required argument, -2 invalid dims / cfg /
 *     alignment / buffer overlap, -3 CUDA runtime failure. Exact 0-ULP passthrough:
 *     when opacity <= 0 the destination receives a raw 3x-uint32_t bit copy of the
 *     source (NaN/Inf/3e38f bit patterns survive untouched), or a zero-cost no-op
 *     when dst == src already.
 *
 * Pipeline contract (all stages run as static kernels on the caller stream over a
 * process-global mutex-guarded alloc-once device scratch pool — zero per-call
 * malloc/free churn, zero VRAM leak, freed via std::atexit at process exit; the
 * scratch mutex is held across scratch acquisition AND every kernel launch, and an
 * implicit device sync happens only when the pool must grow/realloc):
 *   a) Fused extract + horizontal box (Pass 1/2a): one kernel decodes sRGB->linear
 *      when input_is_linear==0 (fast exp2/log2-domain pow path), extracts OKLab L0
 *      plus L0*L0 per pixel and box-filters both along x with exact replicate-padded
 *      window semantics mean_j = (1/(2R+1)) * sum_{i=j-R}^{j+R} x[clamp(i,0,dim-1)]
 *      into scratch planes U_L / U_L2.
 *   b) Fused vertical box + coefficients (Pass 2b): FP32 SMEM 32x32-tile, 512-thread,
 *      2-rows-per-thread vertical pass composes with the horizontal means to exact
 *      2D box means; var_L = max(0, mean_L2 - mean_L*mean_L); a = var_L/(var_L+eps);
 *      b = mean_L - a*mean_L; written to scratch planes VAR/A/B. A second fused h/v
 *      box pair re-boxes (a,b) -> (mean_a, mean_b). ZERO FP64 anywhere.
 *   c) L_base = mean_a*L0 + mean_b (recomputed inline in the final kernel from raw
 *      L0 re-derived from src — no extra plane traffic).
 *   d) Fused V7 optical reconstruct (Pass 3): geometric r^4 Cos^4-style vignette
 *      ev_vig = vignette_ev*min(1, r2*r2) with r2=(dx*dx+dy*dy)/(sigma*sigma),
 *      dx=x/W-cx, dy=y/H-cy — purely geometric, ZERO silhouette trace; tight
 *      edge-stopping fabric-fold relief gated by local variance (edge_smooth kills
 *      the relief term exactly at high-variance silhouette edges -> no mask halo);
 *      interior-only face dodge ev_face = max(0,dodge)*(1-smoothstep(0.83,0.93,L0));
 *      total ev clamped [-1.5,1.5]; L_db = clamp(L0*exp2(ev/3), 0, 1.15); uniform
 *      deep-black anti-veil toe strictly below L<0.10 via a Gaussian factor; bright-
 *      white non-compression knee roll-off with floor L_out = max(L_roll, min(L0,L_toe))
 *      (highlights are NEVER burned darker than the input when ev >= 0); exact OKLab
 *      hue lock (chroma scaled by a single bisected factor s in [-1e-6, 1+1e-6],
 *      22 fixed-L iterations -> 0.00 deg hue drift) + hoisted gamut bisection keeping
 *      every reconstructed linear channel inside [0,1] -> ~0% clipping. Opacity is
 *      applied as a display-domain blend against the sanitized source channels.
 */

#include <stddef.h>
#include <stdint.h>

/* The public API takes a cudaStream_t; include the CUDA runtime when it is
 * reachable (nvcc / CUDA-toolkit consumers). For strict-C11 consumers without
 * the toolkit headers on the include path, fall back to the canonical opaque
 * stream typedef so this header stays self-contained and compiles cleanly
 * under gcc -std=c11 -Wall -Wextra -Werror -pedantic. */
#if defined(__has_include)
#  if __has_include(<cuda_runtime.h>)
#    include <cuda_runtime.h>
#    define FDIT_OPTICAL_SCULPT_CUDA_RUNTIME_INCLUDED 1
#  endif
#endif
#ifndef FDIT_OPTICAL_SCULPT_CUDA_RUNTIME_INCLUDED
typedef struct CUstream_st* cudaStream_t;
#endif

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

/* V7 optical sculpt configuration (pure-C11 POD: sizeof == 64, alignof == 4).
 * Every float range test rejects NaN/Inf at validation time. */
typedef struct FditOpticalSculptConfig {
    float   vignette_ev;       /* geometric r^4 falloff EV [-1.5..0]. Default -0.22f. */
    float   vignette_cx;       /* normalized center X [0..1]. Default 0.5f. */
    float   vignette_cy;       /* normalized center Y [0..1]. Default 0.45f. */
    float   vignette_sigma;    /* normalized radius vs frame diagonal [0.30..1.50]. Default 0.70f. */
    float   global_mid_ev;     /* broad midtone EV [-0.30..0.30]. Default 0.032f. */
    float   k_toe;             /* deep-black anti-veil strength [0..0.30]. Default 0.11f. */
    float   relief_strength;   /* guided-filter fabric-fold crest boost [0..2]. Default 1.15f. */
    float   guided_eps;        /* edge-stopping regularization [1e-4..0.05]. Default 0.0028f. */
    float   var_edge_lo;       /* local-variance edge guard lo [1e-4..0.02]. Default 0.0014f. */
    float   var_edge_hi;       /* local-variance edge guard hi [5e-4..0.05]. Default 0.0060f. */
    float   L_knee;            /* bright-white non-compression knee [0.55..0.90]. Default 0.775f. */
    float   L_max;             /* hyperbolic highlight ceiling [0.85..0.995]. Default 0.966f. */
    float   opacity;           /* effect blend opacity [0..1]; <=0 -> bit-exact passthrough. Default 1.f. */
    int32_t guided_radius;     /* separable SMEM box radius [4..32]. Default 16. */
    int32_t input_is_linear;   /* {0 = sRGB in/out decoded inside, 1 = linear in/out}. Default 0. */
    int32_t reserved0;         /* must be 0 (future ABI). Default 0. */
} FditOpticalSculptConfig;

/* Layout pins: C++ consumers (nvcc .cu / g++ tests) get static_assert/alignof;
 * strict-C consumers get _Static_assert/_Alignof guarded by !defined(_MSC_VER);
 * MSVC skips both (layout is pinned by the standalone test suite). */
#if defined(__cplusplus)
static_assert(sizeof(FditOpticalSculptConfig) == 64, "FditOpticalSculptConfig must be exactly 64 bytes");
static_assert(alignof(FditOpticalSculptConfig) == 4, "FditOpticalSculptConfig must be 4-byte aligned");
#elif !defined(_MSC_VER)
_Static_assert(sizeof(FditOpticalSculptConfig) == 64, "FditOpticalSculptConfig must be exactly 64 bytes");
_Static_assert(_Alignof(FditOpticalSculptConfig) == 4, "FditOpticalSculptConfig must be 4-byte aligned");
#endif

/* Fill out_cfg with documented defaults; NULL-safe no-op. */
FDIT_API void fdit_optical_sculpt_default_config(FditOpticalSculptConfig* out_cfg);

/* V7 zero-silhouette-mask optical sculpt over CUDA DEVICE-resident RGB buffers.
 * d_src_rgb_hwc / d_dst_rgb_hwc are device [H*W*3] FP32 (HWC interleaved);
 * d_interior_dodge_opt is an optional device [H*W] FP32 interior-only face-highlight
 * EV plane (>=0 inside the face, 0 outside; NULL == absent). All pointers must be
 * 4-byte aligned; partial overlap between any two buffers is rejected (-2) while
 * exact dst == src in-place aliasing is allowed and bitwise identical to the
 * out-of-place run. cfg is validated field-by-field (NaN/Inf rejected). stream may
 * be NULL. Returns 0 / -1 / -2 / -3 as documented above. */
FDIT_API int32_t fdit_optical_sculpt_apply_rgb_f32(
    const float* d_src_rgb_hwc,
    const float* d_interior_dodge_opt,
    float* d_dst_rgb_hwc,
    int32_t width, int32_t height,
    const FditOpticalSculptConfig* cfg,
    cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif /* FDIT_OPTICAL_SCULPT_H */
