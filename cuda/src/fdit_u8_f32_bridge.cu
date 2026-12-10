/* Ferrite-DiT Wave FD-W31f — Pure-CUDA Zero-Workspace CUDA-Graph-Safe Exact
 * IEEE-754 uint8 <-> float32 Bridge (fdit_u8_f32_bridge). See the public header
 * for the contract. Hygiene notes honored throughout this TU:
 *   - ALL pointers on the public API are CUDA DEVICE pointers: zero H2D/D2H
 *     staging on the compute path, zero device scratch allocation (0 B workspace,
 *     0 B VRAM leak), zero cudaMemcpyToSymbol. Kernel launches only on the caller
 *     stream -> 100% CUDA Graph capture safe.
 *   - ALL kernels are static __global__ at file scope outside any anonymous
 *     namespace; all host helpers are static so nm -g --defined-only exports only
 *     the three FDIT_API C symbols. No local stack arrays inside kernels (scalar
 *     registers only -> ptxas reports 0 bytes stack frame / 0 spills on sm_80 &
 *     sm_120). Zero FP64 in device code.
 *   - u8 -> f32 uses a 256-entry __shared__ LUT filled with __fdiv_rn((float)i,
 *     255.0f): EXACT 0-bit-diff vs IEEE (float)u/255.0f for ALL 256 byte values
 *     (NEVER a multiply by the reciprocal 1.0f/255.0f).
 *   - f32 -> u8 replicates np.clip(np.rint(a*255.0f), 0, 255).astype(uint8)
 *     bit-for-bit: rintf() round-half-to-even, NaN -> 0, -Inf -> 0, +Inf -> 255,
 *     -0.0f -> 0, exact halfway ties rounding to even. */

#include "fdit_u8_f32_bridge.h"

#include <stdint.h>
#include <stddef.h>

#define FD_UB_BLOCK       256u   /* threads per block (== LUT entries)          */
#define FD_UB_MAX_BLOCKS  1024u  /* grid-stride cap: never launch more blocks   */

/* ------------------------------------------------------------------ */
/* Host helpers (static: invisible to nm -g --defined-only).           */
/* ------------------------------------------------------------------ */

/* Grid size for a grid-stride kernel over `work` elements, capped at 1024
 * blocks (>= 1 always so a zero-work launch is still well-formed). */
static unsigned fd_ub_grid(uint64_t work) {
    uint64_t g = (work + (uint64_t)(FD_UB_BLOCK - 1u)) / (uint64_t)FD_UB_BLOCK;
    if (g > (uint64_t)FD_UB_MAX_BLOCKS) g = (uint64_t)FD_UB_MAX_BLOCKS;
    if (g == 0u) g = 1u;
    return (unsigned)g;
}

/* Wrap-safe byte-range overlap test: [a, a+asz) vs [b, b+bsz). Subtraction form
 * never overflows uintptr_t even for near-UINT64_MAX ranges. */
static int fd_ub_ranges_overlap(const void* a, size_t asz, const void* b, size_t bsz) {
    uintptr_t ap = (uintptr_t)a;
    uintptr_t bp = (uintptr_t)b;
    if (asz == 0u || bsz == 0u) return 0;
    if (ap <= bp) return (bp - ap) < asz;
    return (ap - bp) < bsz;
}

/* ------------------------------------------------------------------ */
/* Device helpers                                                      */
/* ------------------------------------------------------------------ */

/* Exact NumPy round-half-to-even quantization of one float32 sample:
 * v = rintf(f * 255.0f); NaN -> 0, -Inf -> 0, +Inf -> 255; finite v clamped to
 * [0, 255] then truncated (v is already integral, so the cast is exact). */
static __device__ __forceinline__ uint8_t fd_ub_f32_to_u8_one(float f) {
    float v = rintf(f * 255.0f);
    if (isnan(v)) return (uint8_t)0;                 /* NaN -> exact 0          */
    if (isinf(v)) return v > 0.0f ? (uint8_t)255 : (uint8_t)0;  /* +-Inf clamp   */
    v = v < 0.0f ? 0.0f : (v > 255.0f ? 255.0f : v); /* clamp [0, 255]          */
    return (uint8_t)(int)v;                          /* -0.0f -> (int)0 == 0     */
}

/* ------------------------------------------------------------------ */
/* Kernels (static __global__ at file scope; grid-stride, capped grid). */
/* ------------------------------------------------------------------ */

/* (a) Vectorized uint8 -> float32 /255 via the shared IEEE-division LUT.
 * One uchar4 (4 bytes) per thread iteration; src must be 4B aligned, dst 16B. */
static __global__ void fd_ub_u8_to_f32_vec_kernel(const uchar4* __restrict__ src,
                                                  float4* __restrict__ dst,
                                                  uint64_t nvec) {
    __shared__ float lut[256];
    lut[threadIdx.x] = __fdiv_rn((float)threadIdx.x, 255.0f);   /* block == 256 */
    __syncthreads();
    const uint64_t stride = (uint64_t)gridDim.x * (uint64_t)blockDim.x;
    for (uint64_t i = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
         i < nvec; i += stride) {
        const uchar4 v = src[i];
        float4 o;
        o.x = lut[v.x]; o.y = lut[v.y]; o.z = lut[v.z]; o.w = lut[v.w];
        dst[i] = o;
    }
}

/* (a') Scalar uint8 -> float32 /255 tail / unaligned fallback. */
static __global__ void fd_ub_u8_to_f32_scalar_kernel(const uint8_t* __restrict__ src,
                                                     float* __restrict__ dst,
                                                     uint64_t count) {
    __shared__ float lut[256];
    lut[threadIdx.x] = __fdiv_rn((float)threadIdx.x, 255.0f);
    __syncthreads();
    const uint64_t stride = (uint64_t)gridDim.x * (uint64_t)blockDim.x;
    for (uint64_t i = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
         i < count; i += stride) {
        dst[i] = lut[(uint32_t)src[i]];
    }
}

/* (b) Vectorized float32 -> uint8 round-half-to-even clip: one float4 per
 * thread iteration; src must be 16B aligned, dst 4B aligned. */
static __global__ void fd_ub_f32_to_u8_vec_kernel(const float4* __restrict__ src,
                                                  uchar4* __restrict__ dst,
                                                  uint64_t nvec) {
    const uint64_t stride = (uint64_t)gridDim.x * (uint64_t)blockDim.x;
    for (uint64_t i = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
         i < nvec; i += stride) {
        const float4 v = src[i];
        uchar4 o;
        o.x = fd_ub_f32_to_u8_one(v.x);
        o.y = fd_ub_f32_to_u8_one(v.y);
        o.z = fd_ub_f32_to_u8_one(v.z);
        o.w = fd_ub_f32_to_u8_one(v.w);
        dst[i] = o;
    }
}

/* (b') Scalar float32 -> uint8 tail / unaligned fallback. */
static __global__ void fd_ub_f32_to_u8_scalar_kernel(const float* __restrict__ src,
                                                     uint8_t* __restrict__ dst,
                                                     uint64_t count) {
    const uint64_t stride = (uint64_t)gridDim.x * (uint64_t)blockDim.x;
    for (uint64_t i = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
         i < count; i += stride) {
        dst[i] = fd_ub_f32_to_u8_one(src[i]);
    }
}

/* (c) Vectorized uint8 mask > 0 -> float32 {1,0}: one uchar4 per iteration;
 * src 4B aligned, dst 16B aligned. */
static __global__ void fd_ub_mask_gt0_vec_kernel(const uchar4* __restrict__ src,
                                                 float4* __restrict__ dst,
                                                 uint64_t nvec) {
    const uint64_t stride = (uint64_t)gridDim.x * (uint64_t)blockDim.x;
    for (uint64_t i = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
         i < nvec; i += stride) {
        const uchar4 v = src[i];
        float4 o;
        o.x = (v.x > 0u) ? 1.0f : 0.0f;
        o.y = (v.y > 0u) ? 1.0f : 0.0f;
        o.z = (v.z > 0u) ? 1.0f : 0.0f;
        o.w = (v.w > 0u) ? 1.0f : 0.0f;
        dst[i] = o;
    }
}

/* (c') Scalar uint8 mask > 0 -> float32 {1,0} tail / unaligned fallback. */
static __global__ void fd_ub_mask_gt0_scalar_kernel(const uint8_t* __restrict__ src,
                                                    float* __restrict__ dst,
                                                    uint64_t count) {
    const uint64_t stride = (uint64_t)gridDim.x * (uint64_t)blockDim.x;
    for (uint64_t i = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
         i < count; i += stride) {
        dst[i] = ((uint32_t)src[i] > 0u) ? 1.0f : 0.0f;
    }
}

/* ------------------------------------------------------------------ */
/* Public C API                                                        */
/* ------------------------------------------------------------------ */

FDIT_API int32_t fdit_u8_to_f32_div255(const uint8_t* d_src_u8, float* d_dst_f32,
                                       uint64_t count, cudaStream_t stream) {
    /* -1: NULL required pointers. */
    if (d_src_u8 == NULL || d_dst_f32 == NULL) return -1;
    /* Clean no-op. */
    if (count == 0u) return 0;
    /* -2: float destination must be at least 4B aligned for scalar stores. */
    if (((uintptr_t)d_dst_f32 & (uintptr_t)3u) != 0u) return -2;
    /* -2: dst byte range count*4 must not overflow uint64_t. */
    if (count > UINT64_MAX / 4u) return -2;
    /* -2: wrap-safe byte-range overlap between src [count*1] and dst [count*4]. */
    if (fd_ub_ranges_overlap(d_src_u8, (size_t)count, d_dst_f32,
                             (size_t)count * sizeof(float))) return -2;

    const int vec_ok = (((uintptr_t)d_src_u8 & (uintptr_t)3u) == 0u) &&
                       (((uintptr_t)d_dst_f32 & (uintptr_t)15u) == 0u);
    if (vec_ok) {
        const uint64_t nvec = count / 4u;
        const uint64_t tail = count - nvec * 4u;
        if (nvec != 0u) {
            fd_ub_u8_to_f32_vec_kernel<<<fd_ub_grid(nvec), FD_UB_BLOCK, 0, stream>>>(
                (const uchar4*)d_src_u8, (float4*)d_dst_f32, nvec);
        }
        if (tail != 0u) {
            fd_ub_u8_to_f32_scalar_kernel<<<fd_ub_grid(tail), FD_UB_BLOCK, 0, stream>>>(
                d_src_u8 + nvec * 4u, d_dst_f32 + nvec * 4u, tail);
        }
    } else {
        fd_ub_u8_to_f32_scalar_kernel<<<fd_ub_grid(count), FD_UB_BLOCK, 0, stream>>>(
            d_src_u8, d_dst_f32, count);
    }

    cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : -3;
}

FDIT_API int32_t fdit_f32_to_u8_rint_clip(const float* d_src_f32, uint8_t* d_dst_u8,
                                          uint64_t count, cudaStream_t stream) {
    /* -1: NULL required pointers. */
    if (d_src_f32 == NULL || d_dst_u8 == NULL) return -1;
    /* Clean no-op. */
    if (count == 0u) return 0;
    /* -2: float source must be at least 4B aligned for scalar loads. */
    if (((uintptr_t)d_src_f32 & (uintptr_t)3u) != 0u) return -2;
    /* -2: src byte range count*4 must not overflow uint64_t. */
    if (count > UINT64_MAX / 4u) return -2;
    /* -2: wrap-safe byte-range overlap between src [count*4] and dst [count*1]. */
    if (fd_ub_ranges_overlap(d_src_f32, (size_t)count * sizeof(float), d_dst_u8,
                             (size_t)count)) return -2;

    const int vec_ok = (((uintptr_t)d_src_f32 & (uintptr_t)15u) == 0u) &&
                       (((uintptr_t)d_dst_u8 & (uintptr_t)3u) == 0u);
    if (vec_ok) {
        const uint64_t nvec = count / 4u;
        const uint64_t tail = count - nvec * 4u;
        if (nvec != 0u) {
            fd_ub_f32_to_u8_vec_kernel<<<fd_ub_grid(nvec), FD_UB_BLOCK, 0, stream>>>(
                (const float4*)d_src_f32, (uchar4*)d_dst_u8, nvec);
        }
        if (tail != 0u) {
            fd_ub_f32_to_u8_scalar_kernel<<<fd_ub_grid(tail), FD_UB_BLOCK, 0, stream>>>(
                d_src_f32 + nvec * 4u, d_dst_u8 + nvec * 4u, tail);
        }
    } else {
        fd_ub_f32_to_u8_scalar_kernel<<<fd_ub_grid(count), FD_UB_BLOCK, 0, stream>>>(
            d_src_f32, d_dst_u8, count);
    }

    cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : -3;
}

FDIT_API int32_t fdit_u8_mask_gt0_to_f32(const uint8_t* d_mask_u8, float* d_dst_f32,
                                         uint64_t count, cudaStream_t stream) {
    /* -1: NULL required pointers. */
    if (d_mask_u8 == NULL || d_dst_f32 == NULL) return -1;
    /* Clean no-op. */
    if (count == 0u) return 0;
    /* -2: float destination must be at least 4B aligned for scalar stores. */
    if (((uintptr_t)d_dst_f32 & (uintptr_t)3u) != 0u) return -2;
    /* -2: dst byte range count*4 must not overflow uint64_t. */
    if (count > UINT64_MAX / 4u) return -2;
    /* -2: wrap-safe byte-range overlap between src [count*1] and dst [count*4]. */
    if (fd_ub_ranges_overlap(d_mask_u8, (size_t)count, d_dst_f32,
                             (size_t)count * sizeof(float))) return -2;

    const int vec_ok = (((uintptr_t)d_mask_u8 & (uintptr_t)3u) == 0u) &&
                       (((uintptr_t)d_dst_f32 & (uintptr_t)15u) == 0u);
    if (vec_ok) {
        const uint64_t nvec = count / 4u;
        const uint64_t tail = count - nvec * 4u;
        if (nvec != 0u) {
            fd_ub_mask_gt0_vec_kernel<<<fd_ub_grid(nvec), FD_UB_BLOCK, 0, stream>>>(
                (const uchar4*)d_mask_u8, (float4*)d_dst_f32, nvec);
        }
        if (tail != 0u) {
            fd_ub_mask_gt0_scalar_kernel<<<fd_ub_grid(tail), FD_UB_BLOCK, 0, stream>>>(
                d_mask_u8 + nvec * 4u, d_dst_f32 + nvec * 4u, tail);
        }
    } else {
        fd_ub_mask_gt0_scalar_kernel<<<fd_ub_grid(count), FD_UB_BLOCK, 0, stream>>>(
            d_mask_u8, d_dst_f32, count);
    }

    cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : -3;
}
