/* Ferrite-DiT Wave FD-W25d — Pure-CUDA 4-Stage Physically-Grounded Optical Lens Matching engine
 * (fdit_lens_match): matches wide-angle 13mm f/1.4 character toward a 27mm f/1.2 Pro rendering.
 * See cuda/src/fdit_lens_match.cu for the full pipeline contract and hygiene notes. */

#ifndef FDIT_LENS_MATCH_H
#define FDIT_LENS_MATCH_H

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
#    define FDIT_LENS_MATCH_CUDA_RUNTIME_INCLUDED 1
#  endif
#endif
#ifndef FDIT_LENS_MATCH_CUDA_RUNTIME_INCLUDED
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

/* FD-W25d lens-match configuration (pure-C11 POD: sizeof == 96, alignof == 4).
 * Every float range test rejects NaN/Inf at validation time. */
typedef struct FditLensMatchConfig {
    /* --- Stage 1: De-veiling + Radial Shading + T-stop --- */
    float   deveil_strength;       /* veiling glare subtraction strength [0..1.5]. Default 0.64f. */
    float   deveil_max_frac;       /* per-channel veil cap as fraction of signal [0..0.95]. Default 0.58f. */
    float   veiling_base_r;        /* per-channel veiling glare base R [0..0.25]. Default 0.008f. */
    float   veiling_base_g;        /* per-channel veiling glare base G [0..0.25]. Default 0.009f. */
    float   veiling_base_b;        /* per-channel veiling glare base B [0..0.25]. Default 0.0115f. */
    float   vignette_lift;         /* radial cos^4 vignette lift gain [-0.5..1.0]. Default 0.12f. */
    float   vignette_warm;         /* warm edge recovery amount [-0.2..0.2]. Default 0.030f. */
    float   tstop_ev;              /* T-stop linear exposure EV [-2..2]. Default 0.12f. */
    /* --- Stage 2: Spectral Coating + C2 Pearl Shoulder + OKLCh Alignment --- */
    float   coating_warmth;        /* coating warmth matrix weight w [-0.3..0.3]. Default 0.050f. */
    float   coating_tint;          /* coating tint matrix weight t [-0.3..0.3]. Default 0.002f. */
    float   spectral_sep;          /* channel separation weight s [-0.2..0.2]. Default 0.022f. */
    float   skin_hue_restore_deg;  /* optical skin-wedge hue restore [deg] [-20..20]. Default 2.4f. */
    float   cobalt_hue_shift_deg;  /* cobalt-wedge hue shift [deg] [-30..30]. Default -4.5f. */
    float   pearl_knee;            /* C2 pearl highlight roll-off knee [0.5..0.99]. Default 0.84f. */
    float   pearl_ceil;            /* pearl asymptotic ceiling (> pearl_knee, <= 1.0). Default 0.985f. */
    /* --- Stage 3: Skin-Protected Subtractive Dye Density --- */
    float   subtractive_chroma;    /* non-skin chroma richening [0..0.8]. Default 0.14f. */
    float   subtractive_density;   /* proportional optical luminance deepening [0..0.8]. Default 0.14f. */
    float   skin_protect;          /* skin protection weight [0..1.0]. Default 0.90f. */
    /* --- Stage 4: Edge-Aware Band-Limited Mid-MTF Micro-Contrast --- */
    float   mtf_micro_contrast;    /* mid-band detail gain [0..1.5]. Default 0.22f. */
    float   mtf_fine_px;           /* fine-scale blur radius in px at s_res=1 [1..12]. Default 3.5f. */
    float   mtf_coarse_px;         /* coarse-scale blur radius in px at s_res=1 (> mtf_fine_px, <= 96). Default 24.0f. */
    float   mtf_halo_tau;          /* halo-stopping roll-off tau [0.005..0.5]. Default 0.065f. */
    /* --- Control --- */
    float   opacity;               /* effect blend opacity [0..1]; <= 0 -> exact 0-ULP bit passthrough. Default 1.f. */
    int32_t input_is_linear;       /* {0 = sRGB in/out decoded inside, 1 = linear in/out}. Default 0. */
} FditLensMatchConfig;

/* Layout pins: C++ consumers (nvcc .cu / g++ tests) get static_assert/alignof;
 * strict-C consumers get _Static_assert/_Alignof guarded by !defined(_MSC_VER);
 * MSVC skips both (layout is pinned by the standalone test suite). */
#if defined(__cplusplus)
static_assert(sizeof(FditLensMatchConfig) == 96, "FditLensMatchConfig must be exactly 96 bytes");
static_assert(alignof(FditLensMatchConfig) == 4, "FditLensMatchConfig must be 4-byte aligned");
#elif !defined(_MSC_VER)
_Static_assert(sizeof(FditLensMatchConfig) == 96, "FditLensMatchConfig must be exactly 96 bytes");
_Static_assert(_Alignof(FditLensMatchConfig) == 4, "FditLensMatchConfig must be 4-byte aligned");
#endif

/* Fill cfg with documented defaults; NULL-safe no-op. One of exactly two FDIT_API exports. */
FDIT_API void fdit_lens_match_default_config(FditLensMatchConfig* cfg);

/* FD-W25d zero-mask optical lens match over CUDA DEVICE-resident RGB buffers.
 * d_src / d_dst are device [H*W*3] FP32 HWC-interleaved buffers; both must be 4-byte aligned.
 * Partial overlap between the two buffers is rejected (-2) while exact dst == src in-place
 * aliasing is allowed and bitwise identical to the out-of-place run. cfg is validated
 * field-by-field (NaN/Inf rejected; pearl_ceil > pearl_knee; mtf_coarse_px > mtf_fine_px).
 * stream may be NULL. Returns: 0 ok, -1 NULL required arg, -2 invalid dims/cfg/alignment/
 * partial-overlap, -3 CUDA failure. opacity <= 0 performs an exact 0-ULP raw uint32_t bit
 * passthrough (NaN/Inf patterns survive untouched). */
FDIT_API int fdit_lens_match_apply_rgb_f32(const float* d_src, float* d_dst,
                                           int width, int height,
                                           const FditLensMatchConfig* cfg,
                                           cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif /* FDIT_LENS_MATCH_H */
