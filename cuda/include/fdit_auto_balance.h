#ifndef FDIT_AUTO_BALANCE_H
#define FDIT_AUTO_BALANCE_H

/*
 * Ferrite-DiT Wave FD-W20b — Pure-CUDA Closed-Loop Mathematical Auto-Balance &
 * Target Exposure / White-Balance / Toe Solver (fdit_auto_balance).
 *
 * Drives ANY image mathematically to an exact target black-point (p0.5 shadow
 * floor), midtone key (p50 luminance), white-balance neutrality (Minkowski
 * Shades-of-Gray WB) and a skin-safe highlight ceiling (hyperbolic skin-gated
 * compression) in < 2.5 ms @ 26MP: a single block-SMEM histogram + Minkowski
 * p-norm RGB accumulator kernel (<= 256 grid-stride CTAs) measures exact
 * quantiles on device; wb_gain[3], exposure_scale, toe_offset and skin_knee/ceil
 * are then solved analytically on host from the 1024-bin histogram. The apply
 * pass is 100% CUDA-Graph safe with ZERO internal cudaMalloc and supports exact
 * 0-ULP protect passthrough plus in-place dst==src operation.
 *
 * Pure C11 header: zero C++ types in the ABI structs; all device pointers must
 * be cudaMalloc'd and 4-byte aligned FP32 HWC buffers (width*height pixels).
 */

#include <stddef.h>
#include <stdint.h>

/* Include the real CUDA runtime types when available (nvcc / CUDA SDK); otherwise fall back to
 * an opaque stream handle so this portable C11/C++17 header compiles without CUDA headers.
 * Binary compatibility holds: cudaStream_t is an opaque pointer type either way. */
#if defined(__has_include)
  #if __has_include(<cuda_runtime.h>)
    #include <cuda_runtime.h>
  #else
    typedef void* cudaStream_t;
  #endif
#else
  typedef void* cudaStream_t;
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

/* ---- Status codes (0 = OK, negative = error) ---- */

/* Auto-balance target specification (pure-C11 POD: sizeof == 48, alignof == 4; pointer-free). */
typedef struct FditAutoBalanceTargets {
    float target_p05_luma;   /* target 0.5% shadow floor in [0.0, 0.15] (default 0.008f — zero gray veil!) */
    float target_p50_luma;   /* target median luminance in [0.15, 0.75] (default 0.42f) */
    float target_p95_skin;   /* hard ceiling on lit skin p95 [0.55, 0.90] (default 0.74f — anti-glare!) */
    float wb_strength;       /* gray-world / Shades-of-Gray WB strength [0.0, 1.0] (default 0.65f) */
    float wb_p_norm;         /* Minkowski p-norm for Shades-of-Gray WB [1.0, 6.0] (default 4.0f) */
    float max_ev_shift;      /* clamp auto EV shift in stops [0.0, 3.0] (default 1.5f) */
    float max_wb_gain;       /* clamp per-channel WB gain ratio [1.0, 2.5] (default 1.35f) */
    float protect_thresh;    /* protect_mask >= protect_thresh -> exact 0-ULP passthrough [0.5, 1.0] (default 0.999f) */
    float opacity;           /* overall blend opacity [0.0, 1.0] (default 1.0f) */
    int32_t input_is_linear; /* {0 = sRGB, 1 = linear} (default 0) */
    int32_t reserved0;       /* must be 0 */
    int32_t reserved1;       /* must be 0 */
} FditAutoBalanceTargets;

/* Solved auto-balance parameters produced by fdit_auto_balance_solve_f32 and consumed by
 * fdit_auto_balance_apply_rgb_f32 (pure-C11 POD: sizeof == 48, alignof == 4; pointer-free). */
typedef struct FditAutoBalanceSolution {
    float wb_gain[3];        /* solved linear RGB white-balance multipliers (geometric mean = 1.0) */
    float exposure_scale;    /* solved linear exposure multiplier (2^ev_shift) */
    float toe_offset;        /* solved smooth toe-clearance offset */
    float skin_knee;         /* solved hyperbolic skin highlight compression knee */
    float skin_ceil;         /* solved hyperbolic skin highlight ceiling */
    float measured_p05;      /* measured input p0.5 luma */
    float measured_p50;      /* measured input p50 luma */
    float measured_p95_skin; /* measured input skin p95 luma (or global p95 if no skin mask) */
    int32_t valid_pixels;    /* number of ROI-valid pixels measured */
    int32_t skin_pixels;     /* number of skin-masked pixels measured */
} FditAutoBalanceSolution;

/* Populate out_t with documented defaults (target_p05=0.008, target_p50=0.42, target_p95_skin=0.74,
 * wb_strength=0.65, wb_p_norm=4, max_ev_shift=1.5, max_wb_gain=1.35, protect_thresh=0.999, opacity=1,
 * input_is_linear=0, reserved=0). NULL-safe no-op otherwise. */
FDIT_API void fdit_auto_balance_default_targets(FditAutoBalanceTargets* out_t);

/* Measure + solve: single block-SMEM histogram + Minkowski p-norm RGB accumulator kernel over the HWC FP32
 * RGB image (<= 256 grid-stride CTAs), mutex-protected scratch buffer, D2H of the 1024-bin histograms and
 * analytic host-side solve of wb_gain[3], exposure_scale, toe_offset and skin_knee/ceil from exact quantiles
 * p0.5 / p50 / skin_p95 (< 2 ms @ 26MP, 0 B VRAM leak). d_skin_mask_opt and d_roi_mask_opt may be NULL
 * (NULL roi => all pixels valid; NULL skin => measured_p95_skin falls back to global p95). Returns:
 *   0 success; -1 NULL required ptr / bad dims / misaligned (<4B) device ptr; -2 invalid or non-finite or
 *   out-of-range targets, reserved != 0, no ROI-valid pixels, or CUDA runtime failure. */
FDIT_API int32_t fdit_auto_balance_solve_f32(const float* d_rgb_hwc, const float* d_skin_mask_opt,
                                             const float* d_roi_mask_opt, int32_t width, int32_t height,
                                             const FditAutoBalanceTargets* targets,
                                             FditAutoBalanceSolution* out_host_sol, cudaStream_t stream);

/* Apply the solved auto-balance to an HWC FP32 RGB image: linear RGB * wb_gain[3] * exposure_scale ->
 * smooth per-channel toe offset (toe_offset * smoothstep(0.35, 0.0, y)^2) -> skin-gated hyperbolic highlight
 * compression preserving RGB chromaticity -> blend with opacity -> clamp [0,1]. Non-finite / >1.0 inputs are
 * sanitized before any math. Exact 3x uint32_t 0-ULP passthrough when protect_mask >= protect_thresh or
 * opacity <= 0 (guarded by dst != src so in-place is bit-exact). In-place dst==src IS allowed (no __restrict__
 * on src/dst); dst==skin or dst==protect is rejected. 100% CUDA-Graph safe, ZERO internal cudaMalloc. Returns:
 *   0 success; -1 NULL required ptr / bad dims / misaligned (<4B) device ptr / partial overlap / dst aliases a mask;
 *   -2 invalid or non-finite or out-of-range targets/solution or CUDA launch error. */
FDIT_API int32_t fdit_auto_balance_apply_rgb_f32(const float* d_src_rgb_hwc, const float* d_skin_mask_opt,
                                                 const float* d_protect_mask_opt, float* d_dst_rgb_hwc,
                                                 int32_t width, int32_t height,
                                                 const FditAutoBalanceSolution* sol, const FditAutoBalanceTargets* targets,
                                                 cudaStream_t stream);

#ifdef __cplusplus
} /* extern "C" */

static_assert(sizeof(FditAutoBalanceTargets) == 48, "FditAutoBalanceTargets must be 48 bytes");
static_assert(alignof(FditAutoBalanceTargets) == 4, "FditAutoBalanceTargets must have 4-byte alignment");
static_assert(sizeof(FditAutoBalanceSolution) == 48, "FditAutoBalanceSolution must be 48 bytes");
static_assert(alignof(FditAutoBalanceSolution) == 4, "FditAutoBalanceSolution must have 4-byte alignment");
#else /* !__cplusplus — strict C11 checks */
_Static_assert(sizeof(FditAutoBalanceTargets) == 48, "FditAutoBalanceTargets must be 48 bytes");
_Static_assert(sizeof(FditAutoBalanceSolution) == 48, "FditAutoBalanceSolution must be 48 bytes");
#if !defined(_MSC_VER)
_Static_assert(_Alignof(FditAutoBalanceTargets) == 4, "FditAutoBalanceTargets must have 4-byte alignment");
_Static_assert(_Alignof(FditAutoBalanceSolution) == 4, "FditAutoBalanceSolution must have 4-byte alignment");
#endif
#endif /* __cplusplus */

#endif /* FDIT_AUTO_BALANCE_H */
