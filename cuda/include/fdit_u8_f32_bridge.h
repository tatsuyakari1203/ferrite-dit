/*
 * Copyright 2026 Ferrite-DiT Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Wave FD-W31f: Pure-CUDA Zero-Workspace CUDA-Graph-Safe Exact IEEE-754
 * uint8 <-> float32 Bridge for device-resident multi-stage pipelines.
 *
 * Three exported entry points over CUDA DEVICE-resident buffers only (zero host
 * dtype staging, zero PCIe round-trips, zero device scratch allocation):
 *   - fdit_u8_to_f32_div255      : exact (float)u / 255.0f IEEE-754 division LUT
 *                                  bridge (0-bit-diff vs NumPy for ALL 256 bytes).
 *   - fdit_f32_to_u8_rint_clip   : exact NumPy round-half-to-even quantization
 *                                  np.clip(np.rint(a*255), 0, 255).astype(uint8)
 *                                  (NaN->0, -Inf->0, +Inf->255, ties-to-even).
 *   - fdit_u8_mask_gt0_to_f32    : exact (u > 0) ? 1.0f : 0.0f mask expansion.
 *
 * Every call launches kernels only on the caller stream: 100% CUDA Graph capture
 * safe with ZERO device allocation (0 B VRAM leak) and ZERO cudaMemcpyToSymbol.
 * Zero FP64 in device code. Clean C ABI (FDIT_API), portable across MSVC (/W4)
 * and GCC/Clang (-Wall -Wextra -Werror -pedantic under strict C11).
 */
#ifndef FDIT_U8_F32_BRIDGE_H
#define FDIT_U8_F32_BRIDGE_H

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
#    define FDIT_U8_F32_BRIDGE_CUDA_RUNTIME_INCLUDED 1
#  endif
#endif
#ifndef FDIT_U8_F32_BRIDGE_CUDA_RUNTIME_INCLUDED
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

/* Exact IEEE-754 uint8 -> float32 bridge over CUDA DEVICE-resident buffers:
 * d_dst_f32[i] == (float)d_src_u8[i] / 255.0f with a single round-to-nearest
 * IEEE division per byte (0-bit-diff vs NumPy (u.astype(np.float32)/255.0) for
 * ALL 256 byte values; NEVER a multiply by the reciprocal). Vectorized
 * uchar4 -> float4 path when both pointers allow it, scalar tail otherwise.
 * Returns 0 on success, -1 for NULL required args, -2 for count == 0 overflow /
 * misaligned float pointer / byte-range overlap between src and dst, -3 for CUDA
 * runtime failure. count == 0 is a clean no-op returning 0. stream may be NULL. */
FDIT_API int32_t fdit_u8_to_f32_div255(
    const uint8_t* d_src_u8, float* d_dst_f32, uint64_t count, cudaStream_t stream);

/* Exact NumPy round-half-to-even float32 -> uint8 quantization over CUDA
 * DEVICE-resident buffers: v = rintf(d_src_f32[i] * 255.0f), clamped to
 * [0.0f, 255.0f], then cast — 0-bit-diff vs np.clip(np.rint(a*255.0f), 0, 255)
 * .astype(np.uint8) for every input including NaN -> 0, -Inf -> 0, +Inf -> 255,
 * -0.0f -> 0 and exact halfway ties rounding to even (0.5 -> 0, 1.5 -> 2,
 * 2.5 -> 2). Vectorized float4 -> uchar4 path when both pointers allow it,
 * scalar tail otherwise. Returns 0 on success, -1 for NULL required args, -2 for
 * count overflow / misaligned float pointer / byte-range overlap between src and
 * dst, -3 for CUDA runtime failure. count == 0 is a clean no-op returning 0.
 * stream may be NULL. */
FDIT_API int32_t fdit_f32_to_u8_rint_clip(
    const float* d_src_f32, uint8_t* d_dst_u8, uint64_t count, cudaStream_t stream);

/* Exact uint8 mask expansion over CUDA DEVICE-resident buffers: d_dst_f32[i] ==
 * ((d_mask_u8[i] > 0u) ? 1.0f : 0.0f) with zero arithmetic beyond the compare —
 * bit-exact for every byte value including 0x00 and 0xFF. Vectorized uchar4 ->
 * float4 path when both pointers allow it, scalar tail otherwise. Returns 0 on
 * success, -1 for NULL required args, -2 for count overflow / misaligned float
 * pointer / byte-range overlap between src and dst, -3 for CUDA runtime failure.
 * count == 0 is a clean no-op returning 0. stream may be NULL. */
FDIT_API int32_t fdit_u8_mask_gt0_to_f32(
    const uint8_t* d_mask_u8, float* d_dst_f32, uint64_t count, cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif /* FDIT_U8_F32_BRIDGE_H */
