// fdit_crystal_grade.h -- Wave FD-W17a: Pure-CUDA Zero-Workspace Crystal-Clear
// Full-Range [0..255] 3D Luxury Fashion Color Grade Kernel.
//
// ZERO filmic gray veil / ZERO toe lift / ZERO AgX desat. Designed for 3P &
// Ferrite Studio. C11-compatible POD config + C ABI exports; the CUDA entry
// point takes a cudaStream_t so it is CUDA-Graph capture/replay safe.

#ifndef FDIT_CRYSTAL_GRADE_H_INCLUDED
#define FDIT_CRYSTAL_GRADE_H_INCLUDED

#include <stdint.h>

#if defined(__has_include)
#if __has_include(<cuda_runtime_api.h>)
#include <cuda_runtime_api.h>
#endif
#else
#include <cuda_runtime_api.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------ */
/* FDIT_API visibility macro (standard FDIT convention).              */
/* ------------------------------------------------------------------ */
#ifndef FDIT_API
#  if defined(_WIN32) || defined(__CYGWIN__)
#    if defined(FERRITE_DIT_BUILD_DLL) && FERRITE_DIT_BUILD_DLL
#      define FDIT_API __declspec(dllexport)
#    else
#      define FDIT_API __declspec(dllimport)
#    endif
#  else
#    define FDIT_API __attribute__((visibility("default")))
#  endif
#endif /* FDIT_API */

/* ------------------------------------------------------------------ */
/* FditCrystalGradeConfig -- 16 scalars, sizeof == 64, alignof == 4, */
/* pointer-free POD. All ranges are validated by the kernel entry.   */
/* ------------------------------------------------------------------ */
typedef struct FditCrystalGradeConfig {
    /* Per-channel optical veiling black floor to subtract (C^inf zero-crush). */
    float black_veil_rgb[3];      /* default {0.025f, 0.015f, 0.015f}       */

    /* Target deep shadow floor [0.0, 0.03] (ZERO milky lift!).            */
    float black_anchor;           /* default 0.003f                         */

    /* Target luminous highlight reach [0.85, 0.995].                      */
    float white_ceiling;          /* default 0.955f                         */

    /* Clean midtone S-curve contrast [0.7, 1.8].                          */
    float contrast_s;             /* default 1.18f                          */

    /* Crisp specular/highlight lift [0.0, 0.4].                           */
    float highlight_pop;          /* default 0.14f                          */

    /* Deep clean core-shadow sculpture [0.0, 0.4].                        */
    float shadow_depth;           /* default 0.12f                          */

    /* Edge-aware local 3D Dodge & Burn luminance relief [0.0, 1.0].       */
    float relief_3d_strength;     /* default 0.28f                          */

    /* OKLCh jewel chroma boost outside skin [0.7, 1.6].                   */
    float chroma_punch;           /* default 1.16f                          */

    /* Gentle clean chroma on skin [0.8, 1.25].                            */
    float skin_chroma_gain;       /* default 1.02f                          */

    /* Protect luminous porcelain skin from blowing out [0.75, 0.98].      */
    float skin_luma_ceiling;      /* default 0.91f                          */

    /* [0.0, 1.0] protection for skin mask against heavy chroma/hue shifts.*/
    float skin_protect;           /* default 0.85f                          */

    /* [0.0, 1.0] blend with source (0.0 -> bitwise identity!).            */
    float opacity;                /* default 1.0f                           */

    /* [1, 8] edge-preserving bilateral/guided local contrast radius (px). */
    int32_t relief_radius_px;     /* default 4                              */

    /* {0 = sRGB, 1 = linear}.                                             */
    int32_t input_is_linear;      /* default 0                              */
} FditCrystalGradeConfig;

/* Fill *out_cfg with the crystal-clear defaults (NULL-safe no-op). */
FDIT_API void fdit_crystal_grade_default_config(FditCrystalGradeConfig* out_cfg);

/* Pure-CUDA full-range grade of an HWC interleaved RGB f32 image.
 * Returns 0 on success, -1 on NULL arguments, -2 on invalid geometry /
 * config / alignment / buffer overlap. d_skin_mask_hw_opt and
 * d_protect_mask_hw_opt may be NULL (single-channel HWC f32 masks). */
FDIT_API int32_t fdit_crystal_grade_rgb_f32(
    const float* d_src_rgb_hwc,
    float* d_dst_rgb_hwc,
    const float* d_skin_mask_hw_opt,
    const float* d_protect_mask_hw_opt,
    int32_t width,
    int32_t height,
    const FditCrystalGradeConfig* cfg,
    cudaStream_t stream);

#ifdef __cplusplus
} /* extern "C" */

#include <cstddef>

static_assert(sizeof(FditCrystalGradeConfig) == 64,
              "FditCrystalGradeConfig must be exactly 64 bytes");
static_assert(alignof(FditCrystalGradeConfig) == 4,
              "FditCrystalGradeConfig must have 4-byte alignment");

#else /* !__cplusplus: C11 layout guards */

_Static_assert(sizeof(FditCrystalGradeConfig) == 64,
               "FditCrystalGradeConfig must be exactly 64 bytes");
#ifndef _MSC_VER   /* MSVC C mode lacks C11 _Alignof */
_Static_assert(_Alignof(FditCrystalGradeConfig) == 4,
               "FditCrystalGradeConfig must have 4-byte alignment");
#endif

#endif /* __cplusplus */

#endif /* FDIT_CRYSTAL_GRADE_H_INCLUDED */
