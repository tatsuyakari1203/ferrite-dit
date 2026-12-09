// fdit_dodge_burn_v2.h -- Wave FD-W21d-v2: Pure-CUDA Zero-Halo Edge-Aware Transition-Safe Pro Fashion Dodge & Burn engine.
// Public C ABI (pure C11 PODs): captures the exact V6c mathematical invariants verified at 8x macro on complex faces
// with silver chains & hair transitions -- skin-capped burns, transition shields, uninterrupted metal dodge,
// hyperbolic highlight rolloff with black-toe anti-veil and subsurface hemoglobin compensation.
// Zero internal cudaMalloc / cudaFree / cudaDeviceSynchronize => 100% CUDA-Graph safe.

#ifndef FDIT_DODGE_BURN_V2_H_
#define FDIT_DODGE_BURN_V2_H_

#include <stdint.h>

#include <cuda_runtime_api.h>

#ifndef FDIT_API
#if defined(_WIN32) || defined(__CYGWIN__) || defined(_MSC_VER) || defined(__MINGW32__) || defined(__MINGW64__) || defined(__WIN32__) || defined(_WIN64) || defined(WIN32) || defined(__TOS_WIN__) || defined(__WINDOWS__) || defined(__CYGWIN32__)
#if defined(FERRITE_DIT_BUILD_DLL)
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

// ---------------------------------------------------------------------------
// FditZeroHaloDbConfig: 16 x 4B = 64 bytes, alignof == 4. All fields must be finite and within range for
// fdit_zero_halo_db_apply_rgb_f32. skin_shadow_lo must be < skin_shadow_hi and trans_solid_lo < trans_solid_hi.
// ---------------------------------------------------------------------------
typedef struct FditZeroHaloDbConfig { // 16 x 4B = 64 bytes, alignof==4, _Static_assert in C11 & C++17
    float dodge_ev_scale;       // [0.0, 2.0] default 1.0f (positive dodge EV multiplier)
    float burn_ev_scale;        // [0.0, 2.0] default 1.0f (non-skin burn EV multiplier)
    float skin_burn_cap_ev;     // [0.0, 0.30] default 0.12f (hard ceiling on any skin darkening EV)
    float skin_shadow_lo;       // [0.15, 0.50] default 0.35f (smoothstep lo for skin burn shadow floor)
    float skin_shadow_hi;       // [0.40, 0.80] default 0.58f (smoothstep hi for skin burn shadow floor)
    float k_toe;                // [0.0, 0.50] default 0.34f (black-toe anti-veil strictly on non-skin outside trans_guard)
    float L_knee;               // [0.50, 0.90] default 0.775f (hyperbolic highlight rolloff knee)
    float L_max_skin;           // [0.75, 0.98] default 0.872f (skin highlight ceiling)
    float L_max_bg;             // [0.85, 0.995] default 0.966f (non-skin highlight ceiling)
    float skin_subsurf_a;       // [0.0, 0.04] default 0.012f (warm-peach subsurface +a* compensation on subtle skin burn)
    float skin_chroma_guard;    // [0.0, 0.80] default 0.42f (chroma retention on lifted/shaded skin, gated by 1-metal)
    float trans_solid_lo;       // [0.0, 0.20] default 0.02f (smoothstep lo for M_trans_solid)
    float trans_solid_hi;       // [0.05, 0.50] default 0.16f (smoothstep hi for M_trans_solid)
    float opacity;              // [0.0, 1.0] default 1.0f
    int32_t input_is_linear;    // {0=sRGB, 1=linear} default 0
    int32_t reserved0;          // must be 0
} FditZeroHaloDbConfig;

// Fill *out_cfg with the documented defaults. NULL-safe no-op.
FDIT_API void fdit_zero_halo_db_default_config(FditZeroHaloDbConfig* out_cfg);

// Single fused grid-stride kernel applying the V6c zero-halo edge-aware dodge & burn pipeline in OKLab space:
// skin-capped burns gated by the dilated transition shield, positive dodge flowing UNINTERRUPTED over metal,
// hyperbolic highlight rolloff with black-toe anti-veil strictly outside the shield & skin, chroma retention +
// warm-peach subsurface compensation gated by 1-metal (silver chains keep exact neutral sheen), then an exact
// 22-iteration fixed-L chroma gamut bisection ([-1e-6, 1+1e-6] sRGB-linear tolerance => 0% clipping), blended with
// opacity and written linear or sRGB. Exact 0-ULP passthrough (3x uint32_t copy) when opacity <= 0 OR all optional
// masks are NULL && k_toe <= 0. ALL pointers are CUDA DEVICE pointers -- ZERO H2D/D2H inside the API. In-place
// dst == src is allowed; any overlap between dst and a mask/EV buffer (or partial src/dst overlap) is rejected.
// ZERO cudaMalloc / cudaFree / synchronization => fully CUDA-Graph capture/replay safe and bit-exact across replays.
// Returns: 0 success; -1 NULL required ptr (src/dst/cfg); -2 invalid dims/overflow/misaligned(<4B)/invalid or
// non-finite cfg/reserved != 0/overlap between dst and any mask or partial src/dst overlap; -3 CUDA launch error.
// d_dodge_ev_opt / d_burn_ev_opt / d_skin_mask_opt / d_trans_guard_opt / d_metal_mask_opt may be NULL
// (a missing optional buffer behaves as all-zero for that channel). EV buffers hold per-pixel floats >= 0;
// mask/guard buffers hold per-pixel floats in [0,1]. Non-finite samples sanitize to 0 device-side.
FDIT_API int32_t fdit_zero_halo_db_apply_rgb_f32(
    const float* d_src_rgb_hwc,
    const float* d_dodge_ev_opt,      // [H*W] >=0 smooth positive dodge EV (flows uninterrupted over metal!)
    const float* d_burn_ev_opt,       // [H*W] >=0 non-skin burn magnitude EV (zeroed by 1 - M_trans_solid!)
    const float* d_skin_mask_opt,     // [H*W] in [0,1]
    const float* d_trans_guard_opt,   // [H*W] in [0,1] dilated skin/face/chain/neck/collar transition shield
    const float* d_metal_mask_opt,    // [H*W] in [0,1] chroma-only neutral shield (NEVER punches hole in positive dodge!)
    float* d_dst_rgb_hwc,
    int32_t width, int32_t height,
    const FditZeroHaloDbConfig* cfg,
    cudaStream_t stream);

#ifdef __cplusplus
} /* extern "C" */

static_assert(sizeof(FditZeroHaloDbConfig) == 64, "FditZeroHaloDbConfig must be exactly 64 bytes");
static_assert(alignof(FditZeroHaloDbConfig) == 4, "FditZeroHaloDbConfig alignment must be 4");
#endif /* __cplusplus */

#if !defined(__cplusplus) && defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(sizeof(FditZeroHaloDbConfig) == 64, "FditZeroHaloDbConfig must be exactly 64 bytes");
#if !defined(_MSC_VER)
_Static_assert(_Alignof(FditZeroHaloDbConfig) == 4, "FditZeroHaloDbConfig alignment must be 4");
#endif
#endif

#endif /* FDIT_DODGE_BURN_V2_H_ */
