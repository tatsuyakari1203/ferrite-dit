/*
 * Copyright 2026 Ferrite-DiT Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Wave FD-W25c: Pure-CUDA Ultra-Fast 0-ULP Post-Composite Chain & Multi-ROI
 * Restorer + Feathered Elliptical/Rect Protect Mask Generator.
 *
 * Three exported entry points over CUDA DEVICE-resident buffers:
 *   - fdit_roi_chain_lock_restore_u8 : 0-ULP uint8 RGB restore driven by a
 *     chain mask threshold and/or up to 16 protected rects / rotated ellipses.
 *   - fdit_roi_chain_lock_restore_f32: same contract for float32 RGB using an
 *     exact raw uint32_t bit copy (0-ULP even for NaN/Inf/subnormals).
 *   - fdit_roi_protect_mask_f32      : smooth [0,1] union protect mask built
 *     from signed distances + cubic smoothstep over feather_px.
 *
 * All shape arrays are passed BY VALUE inside a small POD kernel argument
 * (struct ShapePack, ~520 bytes) so every call is 100% CUDA Graph capture-safe
 * with ZERO device scratch allocation (0 B VRAM leak) and ZERO cudaMemcpyToSymbol.
 * Zero FP64 in device code. Clean C ABI (FDIT_API), portable across MSVC (/W4)
 * and GCC/Clang (-Wall -Wextra -Werror -pedantic under strict C11).
 */
#ifndef FDIT_ROI_CHAIN_LOCK_H
#define FDIT_ROI_CHAIN_LOCK_H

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
#    define FDIT_ROI_CHAIN_LOCK_CUDA_RUNTIME_INCLUDED 1
#  endif
#endif
#ifndef FDIT_ROI_CHAIN_LOCK_CUDA_RUNTIME_INCLUDED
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

/* Maximum number of protected shapes per call. */
#define FDIT_ROI_MAX_SHAPES 16

/* Pointer-free POD protected shape (sizeof == 32, alignof == 4).
 * kind == 0 : axis-aligned rect. p0=x0, p1=y0, p2=x1, p3=y1, p4=feather_px, p5=0.
 * kind == 1 : rotated ellipse.   p0=cx, p1=cy, p2=rx, p3=ry, p4=angle_rad, p5=feather_px.
 * flags bit 0 : coordinates are normalized [0..1] and scaled by W/H at use time;
 *               all other flag bits must be 0 (unknown bits are rejected with -2). */
typedef struct FditProtectedShape {
    int32_t  kind;   /* 0 = axis-aligned rect, 1 = rotated ellipse */
    float    p0, p1, p2, p3, p4, p5;
    uint32_t flags;  /* bit 0 = normalized coords; rest must be 0 */
} FditProtectedShape;

/* Layout pins: C++ consumers (nvcc .cu / g++ tests) get static_assert/alignof;
 * strict-C consumers get _Static_assert/_Alignof guarded by !defined(_MSC_VER);
 * MSVC skips both (layout is pinned by the standalone test suite). */
#if defined(__cplusplus)
static_assert(sizeof(FditProtectedShape) == 32, "FditProtectedShape must be exactly 32 bytes");
static_assert(alignof(FditProtectedShape) == 4, "FditProtectedShape must be 4-byte aligned");
#elif !defined(_MSC_VER)
_Static_assert(sizeof(FditProtectedShape) == 32, "FditProtectedShape must be exactly 32 bytes");
_Static_assert(_Alignof(FditProtectedShape) == 4, "FditProtectedShape must be 4-byte aligned");
#endif

/* 0-ULP uint8 post-composite chain & multi-ROI restore over CUDA DEVICE-resident
 * HWC uint8 [H*W*3] buffers. Wherever (d_chain_mask != NULL && d_chain_mask[p] >
 * chain_threshold) OR pixel center (x+0.5f, y+0.5f) lies inside ANY of the
 * num_shapes (0..16) rects / rotated ellipses, d_dst receives the EXACT d_orig
 * byte; otherwise it receives the exact d_composited byte. d_dst == d_composited
 * in-place aliasing is supported and bitwise identical to the out-of-place run.
 * Returns 0 on success, -1 for NULL required args, -2 for partial buffer overlap /
 * invalid dims / invalid shape count / NaN-Inf fields / unknown flag bits /
 * inverted rect / non-positive radii, -3 for CUDA runtime failure. stream may be NULL. */
FDIT_API int fdit_roi_chain_lock_restore_u8(
    const uint8_t* d_composited, const uint8_t* d_orig, uint8_t* d_dst,
    const float* d_chain_mask, float chain_threshold,
    const FditProtectedShape* h_shapes, int num_shapes,
    int width, int height, cudaStream_t stream);

/* Same contract as fdit_roi_chain_lock_restore_u8 for HWC float32 [H*W*3] RGB,
 * using an exact raw uint32_t bit copy so the result is 0-ULP even for NaN / Inf /
 * subnormal / signed-zero payloads. Returns 0 / -1 / -2 / -3 as documented above. */
FDIT_API int fdit_roi_chain_lock_restore_f32(
    const float* d_composited, const float* d_orig, float* d_dst,
    const float* d_chain_mask, float chain_threshold,
    const FditProtectedShape* h_shapes, int num_shapes,
    int width, int height, cudaStream_t stream);

/* Generates a smooth [0,1] union protect mask (H*W float32) over up to 16 rects /
 * rotated ellipses using signed distance + cubic smoothstep over feather_px
 * (feather_px == 0 yields a crisp binary 1/0 mask; the union is fmaxf across all
 * shapes; num_shapes == 0 yields exact zeros). Zero host-device malloc/free per
 * call: the shape array is passed by value inside a small POD kernel argument, so
 * this entry point is 100% CUDA Graph capture-safe with 0 B VRAM allocation.
 * Returns 0 on success, -1 for NULL required args, -2 for invalid dims / shape
 * count / NaN-Inf fields / unknown flag bits / inverted rect / non-positive radii,
 * -3 for CUDA runtime failure. stream may be NULL. */
FDIT_API int fdit_roi_protect_mask_f32(
    float* d_out_mask, const FditProtectedShape* h_shapes, int num_shapes,
    int width, int height, cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif /* FDIT_ROI_CHAIN_LOCK_H */
