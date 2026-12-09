/*
 * Copyright 2026 Ferrite-DiT Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Wave FD-W25c: Pure-CUDA Ultra-Fast 0-ULP Post-Composite Chain & Multi-ROI
 * Restorer + Feathered Elliptical/Rect Protect Mask Generator.
 *
 * Implementation notes:
 *   - ALL internal CUDA kernels are file-scope `static __global__` so that
 *     `nm -g --defined-only` on the object file reports EXACTLY THREE exported T
 *     symbols (the three FDIT_API entry points). An anonymous namespace would NOT
 *     work under nvcc (it still emits global T symbols).
 *   - Up-to-16 shapes travel BY VALUE in the POD struct ShapePack (~520 bytes,
 *     trivially inside the 4 KB CUDA kernel parameter space): ZERO device scratch
 *     malloc, ZERO cudaMemcpyToSymbol race, 100% CUDA Graph safe, 0 B VRAM leak.
 *   - Zero FP64 in device code: every device-side literal carries the f suffix and
 *     only single-precision math intrinsics (fabsf/sqrtf/cosf/sinf/fmaxf/...) are used.
 */

#include "fdit_roi_chain_lock.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>

/* ------------------------------------------------------------------ */
/* Kernel argument pack: shapes passed by value (Graph-capture safe). */
/* ------------------------------------------------------------------ */
struct ShapePack {
    FditProtectedShape s[FDIT_ROI_MAX_SHAPES];
    int count;
};

/* ------------------------------------------------------------------ */
/* Device helpers (file-scope static => no extra global symbols).      */
/* ------------------------------------------------------------------ */

/* Axis-aligned rect signed distance in pixel space (negative inside). */
static __device__ __forceinline__ float roi_rect_sdf(float px, float py,
                                                     float x0, float y0,
                                                     float x1, float y1) {
    const float cx = 0.5f * (x0 + x1);
    const float cy = 0.5f * (y0 + y1);
    const float hx = 0.5f * (x1 - x0);
    const float hy = 0.5f * (y1 - y0);
    const float qx = fabsf(px - cx) - hx;
    const float qy = fabsf(py - cy) - hy;
    const float ox = fmaxf(qx, 0.0f);
    const float oy = fmaxf(qy, 0.0f);
    const float outside = sqrtf(ox * ox + oy * oy);
    const float inside = fminf(fmaxf(qx, qy), 0.0f);
    return outside + inside;
}

/* Rotated ellipse signed distance approximation in pixel space (negative inside):
 * map the point into the ellipse frame with (cos_t, sin_t), evaluate the normalized
 * radius e, then scale (e - 1) by min(rx, ry). Deep-inside guard avoids e == 0. */
static __device__ __forceinline__ float roi_ellipse_sdf(float px, float py,
                                                        float cx, float cy,
                                                        float rx, float ry,
                                                        float cos_t, float sin_t) {
    const float dx = px - cx;
    const float dy = py - cy;
    const float u = dx * cos_t + dy * sin_t;
    const float v = -dx * sin_t + dy * cos_t;
    const float un = u / rx;
    const float vn = v / ry;
    const float e = sqrtf(un * un + vn * vn);
    if (e < 1e-6f) {
        return -fminf(rx, ry);
    }
    return (e - 1.0f) * fminf(rx, ry);
}

/* Cubic smoothstep feather over feather_px f: coverage is 1 for d <= -f/2, 0 for
 * d >= +f/2, cubic smoothstep across the band. f <= 0 yields crisp binary 1/0. */
static __device__ __forceinline__ float roi_feather_coverage(float d, float f) {
    if (f <= 0.0f) {
        return (d < 0.0f) ? 1.0f : 0.0f;
    }
    float t = 0.5f - d / f;
    t = fminf(fmaxf(t, 0.0f), 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

/* Binary inside test at pixel center for restore decisions. */
static __device__ __forceinline__ bool roi_shape_contains(const FditProtectedShape& s,
                                                          float px, float py,
                                                          float W, float H) {
    const bool norm = (s.flags & 1u) != 0u;
    const float sx = norm ? W : 1.0f;
    const float sy = norm ? H : 1.0f;
    if (s.kind == 0) { /* axis-aligned rect */
        const float x0 = s.p0 * sx;
        const float y0 = s.p1 * sy;
        const float x1 = s.p2 * sx;
        const float y1 = s.p3 * sy;
        return (px >= x0) && (px <= x1) && (py >= y0) && (py <= y1);
    } else { /* rotated ellipse */
        const float cx = s.p0 * sx;
        const float cy = s.p1 * sy;
        const float rx = s.p2 * sx;
        const float ry = s.p3 * sy;
        const float cos_t = cosf(s.p4);
        const float sin_t = sinf(s.p4);
        const float dx = px - cx;
        const float dy = py - cy;
        const float u = dx * cos_t + dy * sin_t;
        const float v = -dx * sin_t + dy * cos_t;
        const float un = u / rx;
        const float vn = v / ry;
        return (un * un + vn * vn) <= 1.0f;
    }
}

/* Smooth union coverage contribution of one shape at pixel center. */
static __device__ __forceinline__ float roi_shape_coverage(const FditProtectedShape& s,
                                                           float px, float py,
                                                           float W, float H) {
    const bool norm = (s.flags & 1u) != 0u;
    const float sx = norm ? W : 1.0f;
    const float sy = norm ? H : 1.0f;
    if (s.kind == 0) { /* axis-aligned rect */
        const float d = roi_rect_sdf(px, py, s.p0 * sx, s.p1 * sy, s.p2 * sx, s.p3 * sy);
        return roi_feather_coverage(d, s.p4);
    } else { /* rotated ellipse */
        const float cx = s.p0 * sx;
        const float cy = s.p1 * sy;
        const float rx = s.p2 * sx;
        const float ry = s.p3 * sy;
        const float d = roi_ellipse_sdf(px, py, cx, cy, rx, ry, cosf(s.p4), sinf(s.p4));
        return roi_feather_coverage(d, s.p5);
    }
}

/* ------------------------------------------------------------------ */
/* Kernels: file-scope static __global__ (exactly 3 global T symbols). */
/* ------------------------------------------------------------------ */

static __global__ void roi_chain_lock_restore_u8_kernel(
    const uint8_t* __restrict__ comp,
    const uint8_t* __restrict__ orig,
    uint8_t* __restrict__ dst,
    const float* __restrict__ mask,
    float threshold,
    ShapePack pack, int W, int H) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = W * H;
    if (i >= total) {
        return;
    }
    bool keep = false;
    if (mask != nullptr && mask[i] > threshold) {
        keep = true;
    } else {
        const float px = (float)(i % W) + 0.5f;
        const float py = (float)(i / W) + 0.5f;
        for (int k = 0; k < pack.count; ++k) {
            if (roi_shape_contains(pack.s[k], px, py, (float)W, (float)H)) {
                keep = true;
                break;
            }
        }
    }
    const int base = i * 3;
    if (keep) {
        dst[base]     = orig[base];
        dst[base + 1] = orig[base + 1];
        dst[base + 2] = orig[base + 2];
    } else {
        dst[base]     = comp[base];
        dst[base + 1] = comp[base + 1];
        dst[base + 2] = comp[base + 2];
    }
}

static __global__ void roi_chain_lock_restore_f32_kernel(
    const unsigned* __restrict__ comp,
    const unsigned* __restrict__ orig,
    unsigned* __restrict__ dst,
    const float* __restrict__ mask,
    float threshold,
    ShapePack pack, int W, int H) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = W * H;
    if (i >= total) {
        return;
    }
    bool keep = false;
    if (mask != nullptr && mask[i] > threshold) {
        keep = true;
    } else {
        const float px = (float)(i % W) + 0.5f;
        const float py = (float)(i / W) + 0.5f;
        for (int k = 0; k < pack.count; ++k) {
            if (roi_shape_contains(pack.s[k], px, py, (float)W, (float)H)) {
                keep = true;
                break;
            }
        }
    }
    const int base = i * 3;
    if (keep) {
        dst[base]     = orig[base];
        dst[base + 1] = orig[base + 1];
        dst[base + 2] = orig[base + 2];
    } else {
        dst[base]     = comp[base];
        dst[base + 1] = comp[base + 1];
        dst[base + 2] = comp[base + 2];
    }
}

static __global__ void roi_protect_mask_f32_kernel(
    float* __restrict__ out, ShapePack pack, int W, int H) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = W * H;
    if (i >= total) {
        return;
    }
    if (pack.count == 0) {
        out[i] = 0.0f; /* num_shapes == 0 -> exact zeros */
        return;
    }
    const float px = (float)(i % W) + 0.5f;
    const float py = (float)(i / W) + 0.5f;
    float cov = 0.0f;
    for (int k = 0; k < pack.count; ++k) {
        cov = fmaxf(cov, roi_shape_coverage(pack.s[k], px, py, (float)W, (float)H));
    }
    out[i] = cov;
}

/* ------------------------------------------------------------------ */
/* Host-side validation helpers (all static => no extra global symbols). */
/* ------------------------------------------------------------------ */

static bool roi_finite(float x) {
    return std::isfinite(x);
}

/* Returns 0 when all shapes are valid, -2 otherwise. */
static int roi_validate_shapes(const FditProtectedShape* h, int n) {
    for (int k = 0; k < n; ++k) {
        const FditProtectedShape& s = h[k];
        if (s.kind != 0 && s.kind != 1) {
            return -2; /* unknown kind */
        }
        if ((s.flags & ~0x1u) != 0u) {
            return -2; /* unknown flag bits */
        }
        const float vals[6] = { s.p0, s.p1, s.p2, s.p3, s.p4, s.p5 };
        for (int j = 0; j < 6; ++j) {
            if (!roi_finite(vals[j])) {
                return -2; /* NaN / Inf field */
            }
        }
        if (s.kind == 0) { /* rect: p4 = feather_px, p5 unused */
            if (!(s.p0 < s.p2) || !(s.p1 < s.p3)) {
                return -2; /* inverted / degenerate rect */
            }
            if (s.p4 < 0.0f) {
                return -2; /* negative feather */
            }
        } else { /* ellipse: p5 = feather_px */
            if (!(s.p2 > 0.0f) || !(s.p3 > 0.0f)) {
                return -2; /* non-positive radii */
            }
            if (s.p5 < 0.0f) {
                return -2; /* negative feather */
            }
        }
    }
    return 0;
}

/* True when [a, a+ab) and [b, b+bb) intersect but do not share the same start
 * pointer (exact in-place aliasing is allowed; partial overlap is rejected). */
static bool roi_partial_overlap(const void* a, size_t ab, const void* b, size_t bb) {
    if (a == b) {
        return false;
    }
    const uintptr_t a0 = (uintptr_t)a;
    const uintptr_t a1 = a0 + ab;
    const uintptr_t b0 = (uintptr_t)b;
    const uintptr_t b1 = b0 + bb;
    return (a0 < b1) && (b0 < a1);
}

static int roi_launch_blocks(int total_pixels) {
    const int block = 256;
    return (total_pixels + block - 1) / block;
}

/* ------------------------------------------------------------------ */
/* Public API                                                          */
/* ------------------------------------------------------------------ */

FDIT_API int fdit_roi_chain_lock_restore_u8(
    const uint8_t* d_composited, const uint8_t* d_orig, uint8_t* d_dst,
    const float* d_chain_mask, float chain_threshold,
    const FditProtectedShape* h_shapes, int num_shapes,
    int width, int height, cudaStream_t stream) {
    if (d_composited == nullptr || d_orig == nullptr || d_dst == nullptr) {
        return -1; /* NULL required arg */
    }
    if (num_shapes > 0 && h_shapes == nullptr) {
        return -1; /* shape array required when num_shapes > 0 */
    }
    if (width <= 0 || height <= 0) {
        return -2; /* invalid dims */
    }
    if (num_shapes < 0 || num_shapes > FDIT_ROI_MAX_SHAPES) {
        return -2; /* invalid shape count */
    }
    const size_t total_pixels = (size_t)width * (size_t)height;
    if (total_pixels > (size_t)INT32_MAX) {
        return -2; /* dims overflow kernel index space */
    }
    const int vs = roi_validate_shapes(h_shapes, num_shapes);
    if (vs != 0) {
        return vs; /* -2 */
    }

    const size_t img_bytes = total_pixels * 3u;          /* uint8 RGB   */
    const size_t mask_bytes = total_pixels * sizeof(float); /* float mask */

    if (roi_partial_overlap(d_composited, img_bytes, d_orig, img_bytes)) return -2;
    if (roi_partial_overlap(d_composited, img_bytes, d_dst, img_bytes)) return -2;
    if (roi_partial_overlap(d_orig, img_bytes, d_dst, img_bytes)) return -2;
    if (d_chain_mask != nullptr) {
        if (roi_partial_overlap(d_chain_mask, mask_bytes, d_composited, img_bytes)) return -2;
        if (roi_partial_overlap(d_chain_mask, mask_bytes, d_orig, img_bytes)) return -2;
        if (roi_partial_overlap(d_chain_mask, mask_bytes, d_dst, img_bytes)) return -2;
    }

    ShapePack pack;
    pack.count = num_shapes;
    if (num_shapes > 0) {
        std::memcpy(pack.s, h_shapes, (size_t)num_shapes * sizeof(FditProtectedShape));
    }

    roi_chain_lock_restore_u8_kernel<<<roi_launch_blocks((int)total_pixels), 256, 0, stream>>>(
        d_composited, d_orig, d_dst, d_chain_mask, chain_threshold, pack, width, height);

    if (cudaGetLastError() != cudaSuccess) {
        return -3; /* CUDA failure */
    }
    return 0;
}

FDIT_API int fdit_roi_chain_lock_restore_f32(
    const float* d_composited, const float* d_orig, float* d_dst,
    const float* d_chain_mask, float chain_threshold,
    const FditProtectedShape* h_shapes, int num_shapes,
    int width, int height, cudaStream_t stream) {
    if (d_composited == nullptr || d_orig == nullptr || d_dst == nullptr) {
        return -1; /* NULL required arg */
    }
    if (num_shapes > 0 && h_shapes == nullptr) {
        return -1; /* shape array required when num_shapes > 0 */
    }
    if (width <= 0 || height <= 0) {
        return -2; /* invalid dims */
    }
    if (num_shapes < 0 || num_shapes > FDIT_ROI_MAX_SHAPES) {
        return -2; /* invalid shape count */
    }
    const size_t total_pixels = (size_t)width * (size_t)height;
    if (total_pixels > (size_t)INT32_MAX) {
        return -2; /* dims overflow kernel index space */
    }
    const int vs = roi_validate_shapes(h_shapes, num_shapes);
    if (vs != 0) {
        return vs; /* -2 */
    }

    const size_t img_bytes = total_pixels * sizeof(float); /* float32 RGB */
    const size_t mask_bytes = total_pixels * sizeof(float);

    if (roi_partial_overlap(d_composited, img_bytes, d_orig, img_bytes)) return -2;
    if (roi_partial_overlap(d_composited, img_bytes, d_dst, img_bytes)) return -2;
    if (roi_partial_overlap(d_orig, img_bytes, d_dst, img_bytes)) return -2;
    if (d_chain_mask != nullptr) {
        if (roi_partial_overlap(d_chain_mask, mask_bytes, d_composited, img_bytes)) return -2;
        if (roi_partial_overlap(d_chain_mask, mask_bytes, d_orig, img_bytes)) return -2;
        if (roi_partial_overlap(d_chain_mask, mask_bytes, d_dst, img_bytes)) return -2;
    }

    ShapePack pack;
    pack.count = num_shapes;
    if (num_shapes > 0) {
        std::memcpy(pack.s, h_shapes, (size_t)num_shapes * sizeof(FditProtectedShape));
    }

    roi_chain_lock_restore_f32_kernel<<<roi_launch_blocks((int)total_pixels), 256, 0, stream>>>(
        reinterpret_cast<const unsigned*>(d_composited),
        reinterpret_cast<const unsigned*>(d_orig),
        reinterpret_cast<unsigned*>(d_dst),
        d_chain_mask, chain_threshold, pack, width, height);

    if (cudaGetLastError() != cudaSuccess) {
        return -3; /* CUDA failure */
    }
    return 0;
}

FDIT_API int fdit_roi_protect_mask_f32(
    float* d_out_mask, const FditProtectedShape* h_shapes, int num_shapes,
    int width, int height, cudaStream_t stream) {
    if (d_out_mask == nullptr) {
        return -1; /* NULL required arg */
    }
    if (num_shapes > 0 && h_shapes == nullptr) {
        return -1; /* shape array required when num_shapes > 0 */
    }
    if (width <= 0 || height <= 0) {
        return -2; /* invalid dims */
    }
    if (num_shapes < 0 || num_shapes > FDIT_ROI_MAX_SHAPES) {
        return -2; /* invalid shape count */
    }
    const size_t total_pixels = (size_t)width * (size_t)height;
    if (total_pixels > (size_t)INT32_MAX) {
        return -2; /* dims overflow kernel index space */
    }
    const int vs = roi_validate_shapes(h_shapes, num_shapes);
    if (vs != 0) {
        return vs; /* -2 */
    }

    ShapePack pack;
    pack.count = num_shapes;
    if (num_shapes > 0) {
        std::memcpy(pack.s, h_shapes, (size_t)num_shapes * sizeof(FditProtectedShape));
    }

    roi_protect_mask_f32_kernel<<<roi_launch_blocks((int)total_pixels), 256, 0, stream>>>(
        d_out_mask, pack, width, height);

    if (cudaGetLastError() != cudaSuccess) {
        return -3; /* CUDA failure */
    }
    return 0;
}
