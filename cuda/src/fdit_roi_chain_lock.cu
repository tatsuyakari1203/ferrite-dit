/*
 * Copyright 2026 Ferrite-DiT Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Wave FD-W31m: Speed-of-Light Tile-Culled Host-Precomputed ROI Chain Lock &
 * Protect Mask, plus the verbatim legacy 1D kernels selected per call by
 * FDIT_ROI_CHAIN_LOCK_LEGACY=1 for honest interleaved ABBA benchmarking.
 *
 * Implementation notes:
 *   - ALL internal CUDA kernels are file-scope `static __global__` so that
 *     `nm -g --defined-only` on the object file reports EXACTLY THREE exported T
 *     symbols (the three FDIT_API entry points). An anonymous namespace would NOT
 *     work under nvcc (it still emits global T symbols).
 *   - Up-to-16 shapes travel BY VALUE in POD kernel argument packs (legacy
 *     ShapePack ~520 bytes; SoL ShapePackSoL ~1428 bytes): ZERO device scratch
 *     malloc, ZERO cudaMemcpyToSymbol race, 100% CUDA Graph safe, 0 B VRAM leak.
 *   - Zero FP64 in device code: every device-side literal carries the f suffix and
 *     only single-precision math intrinsics (fabsf/sqrtf/cosf/sinf/fmaxf/...) are used.
 *   - SoL path (default): host precomputes scaled pixel coordinates, rotation
 *     cos/sin, inverse radii, inverse feather and conservative pixel-space AABBs
 *     ONCE per call; 2D 32x8 tile kernels cull inactive shapes via a uniform
 *     uint16_t tile mask and iterate only set bits (__ffs / m &= m - 1), with
 *     ZERO % W / / W integer division per pixel and grid-stride on y for H > 65535.
 *   - Latent-bug fixes vs the original W25c kernels: restore_f32 partial-overlap
 *     validation now uses img_bytes = total_pixels * 3u * sizeof(float) (the
 *     missing * 3u let overlaps in the upper 2/3 of the float32 RGB buffer slip
 *     through), and the restore kernels drop the UB __restrict__ on comp/orig/dst
 *     (exact in-place aliasing d_dst == d_composited / d_dst == d_orig is part of
 *     the API contract) while computing pixel RGB offsets with size_t ((size_t)idx
 *     * 3u) to avoid signed int32 overflow on large images.
 */

#include "fdit_roi_chain_lock.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

/* ------------------------------------------------------------------ */
/* Kernel argument packs: shapes passed by value (Graph-capture safe). */
/* ------------------------------------------------------------------ */
struct ShapePack {
    FditProtectedShape s[FDIT_ROI_MAX_SHAPES];
    int count;
};

/* Host-precomputed SoL shape: all per-pixel invariant math (scaled pixel
 * coordinates, rotation cos/sin, inverse radii, min radius, feather inverse and
 * a conservative pixel-space AABB) is computed ONCE on the host so the device
 * kernels execute ZERO cosf/sinf and ZERO divisions per pixel. */
struct ShapeSoL {
    int kind;                 /* 0 = axis-aligned rect, 1 = rotated ellipse */
    float x0, y0, x1, y1;     /* rect bounds in pixel space                */
    float cx, cy, rx, ry;     /* ellipse center + radii in pixel space     */
    float hx, hy;             /* rect half extents                         */
    float cos_t, sin_t;       /* ellipse rotation (host cosf/sinf)         */
    float inv_rx, inv_ry;     /* 1/rx, 1/ry                                */
    float min_r;              /* fminf(rx, ry)                             */
    float feather;            /* feather_px                                */
    float inv_feather;        /* feather > 0 ? 1/feather : 0               */
    float bb_x0, bb_x1, bb_y0, bb_y1; /* conservative pixel-space AABB     */
};

struct ShapePackSoL {
    ShapeSoL s[FDIT_ROI_MAX_SHAPES];
    int count;
    float all_x0, all_x1, all_y0, all_y1; /* global union bbox over shapes */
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

/* Range-reduced fast cos/sin pair: fold the angle into [-pi, pi] so the fast
 * hardware intrinsics stay accurate while keeping the device stack frame at
 * ZERO bytes on sm_80/sm_120 (the generic cosf/sinf software path spills). */
static __device__ __forceinline__ void roi_fast_cos_sin(float a, float& cos_t, float& sin_t) {
    /* Cody-Waite quadrant-folded Horner reduction into [-pi/4, pi/4]: the split
     * constants keep the folded argument exact to ~2^-24 so the polynomial error
     * stays < 1e-7 while the whole sequence is pure FMAs (ZERO stack bytes on
     * sm_80/sm_120 -- no software trig path spill). */
    const float k_inv_pi_half = 0.63661977236758f; /* 2/pi   */
    const float k_cw_hi = 1.57079625f;             /* pi/2 hi part (Cody-Waite split) */
    const float k_cw_mid = 7.5497894e-08f;         /* pi/2 mid part */
    const float k_cw_lo = 5.3903025e-15f;          /* pi/2 lo part */
    const float q = rintf(a * k_inv_pi_half);
    const float r = a - q * k_cw_hi;
    const float rr = r - q * k_cw_mid;
    const float x = rr - q * k_cw_lo;
    const float x2 = x * x;
    /* sin(x) = x + x^3 * S(x^2), |err| < 1e-7 on [-pi/4, pi/4] */
    const float sp = -1.666666716e-01f;
    const float sn = 8.33333376e-03f;
    const float ss = -1.98412701e-04f;
    const float sd = 2.75573142e-06f;
    const float sin_poly = fmaf(x2, fmaf(x2, fmaf(x2, sd, ss), sn), sp);
    const float sin_x = fmaf(x, x2 * sin_poly, x);
    /* cos(x) = 1 + x^2 * (-0.5 + x^2 * C(x^2)), |err| < 1e-7 on [-pi/4, pi/4] */
    const float cp = 4.16666679e-02f;
    const float cn = -1.38888892e-03f;
    const float cs = 2.48015876e-05f;
    const float cc = -2.75573142e-07f;
    const float cos_poly = fmaf(x2, fmaf(x2, fmaf(x2, cc, cs), cn), cp);
    const float cos_x = fmaf(x2, fmaf(x2, cos_poly, -0.5f), 1.0f);
    /* Quadrant swap/sign from q mod 4. */
    int qi = ((int)q) & 3;
    if (qi == 0)      { cos_t =  cos_x; sin_t =  sin_x; }
    else if (qi == 1) { cos_t = -sin_x; sin_t =  cos_x; }
    else if (qi == 2) { cos_t = -cos_x; sin_t = -sin_x; }
    else              { cos_t =  sin_x; sin_t = -cos_x; }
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
        float cos_t, sin_t;
        roi_fast_cos_sin(s.p4, cos_t, sin_t);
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
        float cos_t, sin_t;
        roi_fast_cos_sin(s.p4, cos_t, sin_t);
        const float d = roi_ellipse_sdf(px, py, cx, cy, rx, ry, cos_t, sin_t);
        return roi_feather_coverage(d, s.p5);
    }
}

/* ------------------------------------------------------------------ */
/* SoL device helpers: host-precomputed shapes, tile culling.          */
/* ------------------------------------------------------------------ */

/* Conservative tile-vs-AABB overlap test. The tile covers pixel indices
 * [bx0..bx1] x [by0..by1]; a shape whose AABB cannot reach the tile (expanded
 * by one pixel on the high side) contributes nothing inside it, so the test is
 * allowed to be slightly loose but never misses an active pixel. */
static __device__ __forceinline__ bool roi_sol_tile_overlap(const ShapeSoL& sh,
                                                            int bx0, int bx1,
                                                            int by0, int by1) {
    return (sh.bb_x0 <= (float)(bx1 + 1)) && ((float)bx0 <= sh.bb_x1) &&
           (sh.bb_y0 <= (float)(by1 + 1)) && ((float)by0 <= sh.bb_y1);
}

/* Binary inside test at pixel center using host-precomputed fields. The ellipse
 * branch uses u * inv_rx / v * inv_ry (1 FMA each): within 1 ULP of the legacy
 * u / rx division, and the test suite enforces min_abs_sdf > 1e-3 so no binary
 * decision can flip between the two forms. */
static __device__ __forceinline__ bool roi_sol_contains(const ShapeSoL& sh,
                                                        float px, float py) {
    if (sh.kind == 0) { /* axis-aligned rect */
        return (px >= sh.x0) && (px <= sh.x1) && (py >= sh.y0) && (py <= sh.y1);
    } else { /* rotated ellipse */
        const float dx = px - sh.cx;
        const float dy = py - sh.cy;
        const float u = dx * sh.cos_t + dy * sh.sin_t;
        const float v = -dx * sh.sin_t + dy * sh.cos_t;
        const float un = u * sh.inv_rx;
        const float vn = v * sh.inv_ry;
        return (un * un + vn * vn) <= 1.0f;
    }
}

/* ------------------------------------------------------------------ */
/* Legacy kernels: file-scope static __global__ (exactly 3 global T   */
/* symbols). UB __restrict__ removed from comp/orig/dst/mask because   */
/* exact in-place aliasing is part of the API contract; pixel RGB      */
/* offsets computed with size_t to avoid signed int32 overflow.        */
/* ------------------------------------------------------------------ */

static __global__ void roi_chain_lock_restore_u8_kernel(
    const uint8_t* comp,
    const uint8_t* orig,
    uint8_t* dst,
    const float* mask,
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
    const size_t base = (size_t)i * 3u;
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
    const unsigned* comp,
    const unsigned* orig,
    unsigned* dst,
    const float* mask,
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
    const size_t base = (size_t)i * 3u;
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
/* SoL kernels: 2D tile-culled, zero % W / / W per pixel, grid-stride  */
/* on y for H > 65535, dim3(32, 8).                                    */
/* ------------------------------------------------------------------ */

/* Restore kernel specialized on the destination aliasing mode:
 *   kDstMode == 0 : out-of-place (dst disjoint from comp/orig).
 *   kDstMode == 1 : d_dst == d_composited in-place; when !keep perform ZERO
 *                   reads from comp/orig and ZERO writes to dst.
 *   kDstMode == 2 : d_dst == d_orig in-place; when keep perform ZERO reads and
 *                   ZERO writes.
 * T is uint8_t for restore_u8 and unsigned for restore_f32 (raw uint32_t word
 * copies => 0-ULP even for NaN/Inf/subnormal/signed-zero payloads). */
template<typename T, int kDstMode, bool kHasMask, bool kHasShapes>
static __global__ void roi_sol_restore_kernel(
    const T* comp, const T* orig, T* dst,
    const float* mask, float threshold,
    ShapePackSoL pack, int W, int H, int ox, int oy, int gridY) {
    const int tx = threadIdx.x; /* 0..31 */
    const int ty = threadIdx.y; /* 0..7  */
    for (int ty_blk = blockIdx.y; ty_blk < gridY; ty_blk += gridDim.y) {
        const int by = oy + ty_blk * 8;
        const int bx0 = ox + blockIdx.x * 32;
        int bx1 = bx0 + 31; if (bx1 > W - 1) bx1 = W - 1;
        int by1 = by + 7;   if (by1 > H - 1) by1 = H - 1;
        uint16_t tile_mask = 0u;
        if (kHasShapes) {
            for (int k = 0; k < pack.count; ++k) {
                if (roi_sol_tile_overlap(pack.s[k], bx0, bx1, by, by1)) {
                    tile_mask |= (uint16_t)(1u << k);
                }
            }
        }
        const int x = bx0 + tx;
        const int y = by + ty;
        if (x >= W || y >= H) continue;
        bool keep = false;
        if (kHasMask) {
            keep = mask[(size_t)y * W + x] > threshold;
        }
        if (!keep && kHasShapes) {
            uint16_t m = tile_mask;
            while (m != 0u) {
                const int k = __ffs((int)m) - 1;
                m = (uint16_t)(m & (uint16_t)(m - 1));
                if (roi_sol_contains(pack.s[k], (float)x + 0.5f, (float)y + 0.5f)) {
                    keep = true;
                    break;
                }
            }
        }
        const size_t base = ((size_t)y * W + (size_t)x) * 3u;
        if (kDstMode == 1) { /* dst == comp: skip everything when !keep */
            if (keep) {
                dst[base]     = orig[base];
                dst[base + 1] = orig[base + 1];
                dst[base + 2] = orig[base + 2];
            }
        } else if (kDstMode == 2) { /* dst == orig: skip everything when keep */
            if (!keep) {
                dst[base]     = comp[base];
                dst[base + 1] = comp[base + 1];
                dst[base + 2] = comp[base + 2];
            }
        } else { /* out-of-place */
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
    }
}

/* Protect-mask kernel: dim3(32, 8) with 4 consecutive horizontal pixels per
 * thread (x0 = (blockIdx.x * 32 + threadIdx.x) * 4 => a 128x8 tile per block).
 * One uniform uint16_t tile_mask per block; tiles without active shapes emit a
 * vectorized float4{0,0,0,0} store (or scalar zeros on the unaligned tail) and
 * skip all shape math. Row-invariant SDF terms are hoisted across the 4 pixels. */
static __global__ void roi_sol_protect_mask_kernel(
    float* out, ShapePackSoL pack, int W, int H, int gridY) {
    const int tx = threadIdx.x; /* 0..31 */
    const int ty = threadIdx.y; /* 0..7  */
    for (int ty_blk = blockIdx.y; ty_blk < gridY; ty_blk += gridDim.y) {
        const int by = ty_blk * 8;
        const int bx0 = blockIdx.x * 128;
        int bx1 = bx0 + 127; if (bx1 > W - 1) bx1 = W - 1;
        const int by1_tile = by + 7; /* block covers rows by..by+7 */
        uint16_t tile_mask = 0u;
        for (int k = 0; k < pack.count; ++k) {
            if (roi_sol_tile_overlap(pack.s[k], bx0, bx1, by, by1_tile)) {
                tile_mask |= (uint16_t)(1u << k);
            }
        }
        const int py = by + ty;
        if (py >= H) continue;
        const int px0 = bx0 + tx * 4;
        if (px0 >= W) continue;
        const size_t row_off = (size_t)py * W;
        float cov0 = 0.f, cov1 = 0.f, cov2 = 0.f, cov3 = 0.f;
        if (tile_mask != 0u) {
            const float pyf = (float)py + 0.5f; /* pixel center y */
            uint16_t m = tile_mask;
            while (m != 0u) {
                const int k = __ffs((int)m) - 1;
                m = (uint16_t)(m & (uint16_t)(m - 1));
                const ShapeSoL& sh = pack.s[k];
                if (sh.kind == 0) { /* rect: hoist row-invariant qy/oy/oy2 */
                    const float qy = fabsf(pyf - sh.cy) - sh.hy;
                    const float oyv = fmaxf(qy, 0.0f);
                    const float oy2 = oyv * oyv;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float qx = fabsf((float)(px0 + j) + 0.5f - sh.cx) - sh.hx;
                        const float oxv = fmaxf(qx, 0.0f);
                        const float d = sqrtf(oxv * oxv + oy2) + fminf(fmaxf(qx, qy), 0.0f);
                        float c;
                        if (sh.feather <= 0.0f) {
                            c = (d < 0.0f) ? 1.0f : 0.0f;
                        } else {
                            float t = 0.5f - d * sh.inv_feather;
                            t = fminf(fmaxf(t, 0.0f), 1.0f);
                            c = t * t * (3.0f - 2.0f * t);
                        }
                        if (j == 0)      cov0 = fmaxf(cov0, c);
                        else if (j == 1) cov1 = fmaxf(cov1, c);
                        else if (j == 2) cov2 = fmaxf(cov2, c);
                        else             cov3 = fmaxf(cov3, c);
                    }
                } else { /* ellipse: hoist dy/dy_sin/dy_cos across the 4 pixels */
                    const float dy = pyf - sh.cy;
                    const float dy_sin = dy * sh.sin_t;
                    const float dy_cos = dy * sh.cos_t;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float dx = (float)(px0 + j) + 0.5f - sh.cx;
                        const float u = dx * sh.cos_t + dy_sin;
                        const float v = -dx * sh.sin_t + dy_cos;
                        const float un = u * sh.inv_rx;
                        const float vn = v * sh.inv_ry;
                        const float e = sqrtf(un * un + vn * vn);
                        const float d = (e < 1e-6f) ? -sh.min_r : (e - 1.0f) * sh.min_r;
                        float c;
                        if (sh.feather <= 0.0f) {
                            c = (d < 0.0f) ? 1.0f : 0.0f;
                        } else {
                            float t = 0.5f - d * sh.inv_feather;
                            t = fminf(fmaxf(t, 0.0f), 1.0f);
                            c = t * t * (3.0f - 2.0f * t);
                        }
                        if (j == 0)      cov0 = fmaxf(cov0, c);
                        else if (j == 1) cov1 = fmaxf(cov1, c);
                        else if (j == 2) cov2 = fmaxf(cov2, c);
                        else             cov3 = fmaxf(cov3, c);
                    }
                }
            }
        }
        /* Store the 4 results: vectorized float4 when in-bounds AND 16-byte
         * aligned (odd widths W make odd rows only 4-byte aligned!), else a
         * scalar tail. tile_mask == 0 falls through here with exact zeros. */
        if (px0 + 3 < W && ((((uintptr_t)(out + row_off + px0)) & 15u) == 0u)) {
            float4 v; v.x = cov0; v.y = cov1; v.z = cov2; v.w = cov3;
            *reinterpret_cast<float4*>(out + row_off + px0) = v;
        } else {
            if (px0 + 0 < W) out[row_off + px0]         = cov0;
            if (px0 + 1 < W) out[row_off + px0 + 1]     = cov1;
            if (px0 + 2 < W) out[row_off + px0 + 2]     = cov2;
            if (px0 + 3 < W) out[row_off + px0 + 3]     = cov3;
        }
    }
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

/* Dynamic per-call rollback switch: FDIT_ROI_CHAIN_LOCK_LEGACY=1 selects the
 * legacy 1D kernels on EVERY API call (read fresh each time so tests and ABBA
 * benchmarks can toggle it dynamically within one process). */
static bool roi_use_legacy() {
    const char* v = std::getenv("FDIT_ROI_CHAIN_LOCK_LEGACY");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

/* ------------------------------------------------------------------ */
/* SoL host precompute: scaled pixel coords, rotation, inverses, AABBs. */
/* ------------------------------------------------------------------ */

/* kProtect selects the protect-mask AABB (active while d < +feather/2, expanded
 * by 0.5*feather + 1 pixel); otherwise the restore/contains AABB is used. */
static void roi_build_shape_sol(const FditProtectedShape& h, int W, int H,
                                bool kProtect, ShapeSoL& o) {
    const bool norm = (h.flags & 1u) != 0u;
    const float sx = norm ? (float)W : 1.0f;
    const float sy = norm ? (float)H : 1.0f;
    o.kind = h.kind;
    if (h.kind == 0) { /* axis-aligned rect */
        o.x0 = h.p0 * sx; o.y0 = h.p1 * sy; o.x1 = h.p2 * sx; o.y1 = h.p3 * sy;
        o.cx = 0.5f * (o.x0 + o.x1); o.cy = 0.5f * (o.y0 + o.y1);
        o.hx = 0.5f * (o.x1 - o.x0); o.hy = 0.5f * (o.y1 - o.y0);
        o.rx = o.hx; o.ry = o.hy; /* defined but unused for rects */
        o.cos_t = 1.0f; o.sin_t = 0.0f;
        o.inv_rx = 1.0f / o.hx; o.inv_ry = 1.0f / o.hy; /* hx/hy > 0 validated */
        o.min_r = fminf(o.hx, o.hy);
        o.feather = h.p4;
        if (kProtect) {
            const float m = 0.5f * o.feather + 1.0f;
            o.bb_x0 = o.x0 - m; o.bb_x1 = o.x1 + m;
            o.bb_y0 = o.y0 - m; o.bb_y1 = o.y1 + m;
        } else {
            o.bb_x0 = o.x0; o.bb_x1 = o.x1; o.bb_y0 = o.y0; o.bb_y1 = o.y1;
        }
    } else { /* rotated ellipse */
        o.cx = h.p0 * sx; o.cy = h.p1 * sy; o.rx = h.p2 * sx; o.ry = h.p3 * sy;
        o.cos_t = cosf(h.p4); o.sin_t = sinf(h.p4); /* ZERO per-pixel cosf/sinf */
        o.inv_rx = 1.0f / o.rx; o.inv_ry = 1.0f / o.ry;
        o.min_r = fminf(o.rx, o.ry);
        o.feather = h.p5;
        const float rcx = o.rx * o.cos_t, rcy = o.ry * o.sin_t;
        const float rsx = o.rx * o.sin_t, rsy = o.ry * o.cos_t;
        const float ex = sqrtf(rcx * rcx + rcy * rcy);
        const float ey = sqrtf(rsx * rsx + rsy * rsy);
        if (kProtect) {
            const float scale_e = 1.0f + 0.5f * o.feather / o.min_r;
            const float mx = scale_e * ex + 1.0f;
            const float my = scale_e * ey + 1.0f;
            o.bb_x0 = o.cx - mx; o.bb_x1 = o.cx + mx;
            o.bb_y0 = o.cy - my; o.bb_y1 = o.cy + my;
        } else {
            const float mx = ex + 0.5f, my = ey + 0.5f;
            o.bb_x0 = o.cx - mx; o.bb_x1 = o.cx + mx;
            o.bb_y0 = o.cy - my; o.bb_y1 = o.cy + my;
        }
        o.x0 = 0.0f; o.y0 = 0.0f; o.x1 = 0.0f; o.y1 = 0.0f; /* unused for ellipses */
        o.hx = 0.0f; o.hy = 0.0f;
    }
    o.inv_feather = (o.feather > 0.0f) ? (1.0f / o.feather) : 0.0f;
}

static void roi_build_sol_pack(const FditProtectedShape* h, int n, int W, int H,
                               bool kProtect, ShapePackSoL& pack) {
    pack.count = n;
    if (n <= 0) {
        pack.all_x0 = 0.0f; pack.all_x1 = -1.0f; /* empty union bbox */
        pack.all_y0 = 0.0f; pack.all_y1 = -1.0f;
        return;
    }
    float ux0 =  1e30f, ux1 = -1e30f, uy0 =  1e30f, uy1 = -1e30f;
    for (int k = 0; k < n; ++k) {
        roi_build_shape_sol(h[k], W, H, kProtect, pack.s[k]);
        if (pack.s[k].bb_x0 < ux0) ux0 = pack.s[k].bb_x0;
        if (pack.s[k].bb_x1 > ux1) ux1 = pack.s[k].bb_x1;
        if (pack.s[k].bb_y0 < uy0) uy0 = pack.s[k].bb_y0;
        if (pack.s[k].bb_y1 > uy1) uy1 = pack.s[k].bb_y1;
    }
    pack.all_x0 = ux0; pack.all_x1 = ux1; pack.all_y0 = uy0; pack.all_y1 = uy1;
}

/* ------------------------------------------------------------------ */
/* SoL restore launcher: dispatches the 3 x 2 x 2 template specializations. */
/* Launch region is the inclusive pixel rect [rx0..rx1] x [ry0..ry1].   */
/* ------------------------------------------------------------------ */

template<typename T>
static int roi_sol_restore_launch(const T* comp, const T* orig, T* dst,
                                  const float* mask, float threshold,
                                  const ShapePackSoL& pack, int W, int H,
                                  int rx0, int ry0, int rx1, int ry1,
                                  int dst_mode, cudaStream_t stream) {
    const int rw = rx1 - rx0 + 1;
    const int rh = ry1 - ry0 + 1;
    const int gx = (rw + 31) / 32;
    const int gy_tiles = (rh + 7) / 8;
    const int gyc = (gy_tiles < 65535) ? gy_tiles : 65535; /* grid-stride on y */
    const dim3 blk(32, 8);
    const dim3 grd(gx, gyc);
    const bool hm = (mask != nullptr);
    const bool hs = (pack.count > 0);
    if (dst_mode == 1) { /* d_dst == d_composited */
        if (hm) {
            if (hs) roi_sol_restore_kernel<T, 1, true, true><<<grd, blk, 0, stream>>>(comp, orig, dst, mask, threshold, pack, W, H, rx0, ry0, gy_tiles);
            else   roi_sol_restore_kernel<T, 1, true, false><<<grd, blk, 0, stream>>>(comp, orig, dst, mask, threshold, pack, W, H, rx0, ry0, gy_tiles);
        } else {
            if (hs) roi_sol_restore_kernel<T, 1, false, true><<<grd, blk, 0, stream>>>(comp, orig, dst, nullptr, threshold, pack, W, H, rx0, ry0, gy_tiles);
            else   roi_sol_restore_kernel<T, 1, false, false><<<grd, blk, 0, stream>>>(comp, orig, dst, nullptr, threshold, pack, W, H, rx0, ry0, gy_tiles);
        }
    } else if (dst_mode == 2) { /* d_dst == d_orig */
        if (hm) {
            if (hs) roi_sol_restore_kernel<T, 2, true, true><<<grd, blk, 0, stream>>>(comp, orig, dst, mask, threshold, pack, W, H, rx0, ry0, gy_tiles);
            else   roi_sol_restore_kernel<T, 2, true, false><<<grd, blk, 0, stream>>>(comp, orig, dst, mask, threshold, pack, W, H, rx0, ry0, gy_tiles);
        } else {
            if (hs) roi_sol_restore_kernel<T, 2, false, true><<<grd, blk, 0, stream>>>(comp, orig, dst, nullptr, threshold, pack, W, H, rx0, ry0, gy_tiles);
            else   roi_sol_restore_kernel<T, 2, false, false><<<grd, blk, 0, stream>>>(comp, orig, dst, nullptr, threshold, pack, W, H, rx0, ry0, gy_tiles);
        }
    } else { /* out-of-place */
        if (hm) {
            if (hs) roi_sol_restore_kernel<T, 0, true, true><<<grd, blk, 0, stream>>>(comp, orig, dst, mask, threshold, pack, W, H, rx0, ry0, gy_tiles);
            else   roi_sol_restore_kernel<T, 0, true, false><<<grd, blk, 0, stream>>>(comp, orig, dst, mask, threshold, pack, W, H, rx0, ry0, gy_tiles);
        } else {
            if (hs) roi_sol_restore_kernel<T, 0, false,true><<<grd, blk, 0, stream>>>(comp, orig, dst, nullptr, threshold, pack, W, H, rx0, ry0, gy_tiles);
            else   roi_sol_restore_kernel<T, 0,false,false><<<grd , blk , 0 , stream>>>(comp , orig , dst , nullptr , threshold , pack , W , H , rx0 , ry0 , gy_tiles);
        }
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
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

    const size_t img_bytes = total_pixels * 3u;             /* uint8 RGB   */
    const size_t mask_bytes = total_pixels * sizeof(float); /* float mask */

    if (roi_partial_overlap(d_composited, img_bytes, d_orig, img_bytes)) return -2;
    if (roi_partial_overlap(d_composited, img_bytes, d_dst, img_bytes)) return -2;
    if (roi_partial_overlap(d_orig, img_bytes, d_dst, img_bytes)) return -2;
    if (d_chain_mask != nullptr) {
        if (roi_partial_overlap(d_chain_mask, mask_bytes, d_composited, img_bytes)) return -2;
        if (roi_partial_overlap(d_chain_mask, mask_bytes, d_orig, img_bytes)) return -2;
        if (roi_partial_overlap(d_chain_mask, mask_bytes, d_dst, img_bytes)) return -2;
    }

    if (roi_use_legacy()) {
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

    /* SoL fast path: the result is a pure passthrough of the composited bytes. */
    if (d_composited == d_orig || (num_shapes == 0 && d_chain_mask == nullptr)) {
        if (d_dst == d_composited) return 0; /* 0 launches */
        if (cudaMemcpyAsync(d_dst, d_composited, img_bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
            return -3;
        }
        return 0;
    }

    ShapePackSoL pack;
    roi_build_sol_pack(h_shapes, num_shapes, width, height, false, pack);

    const int dst_mode = (d_dst == d_composited) ? 1 : ((d_dst == d_orig) ? 2 : 0);
    int rx0 = 0, ry0 = 0, rx1 = width - 1, ry1 = height - 1;
    if (dst_mode == 1 && d_chain_mask == nullptr && num_shapes > 0) {
        /* Tile-culled sub-rectangle: clamp the global union bbox to the image;
         * an empty union touches ZERO bytes and returns without any launch. */
        float ux0 = pack.all_x0, ux1 = pack.all_x1, uy0 = pack.all_y0, uy1 = pack.all_y1;
        if (ux0 < 0.0f) ux0 = 0.0f;
        if (uy0 < 0.0f) uy0 = 0.0f;
        if (ux1 > (float)(width - 1)) ux1 = (float)(width - 1);
        if (uy1 > (float)(height - 1)) uy1 = (float)(height - 1);
        if (!(ux1 >= ux0) || !(uy1 >= uy0)) return 0; /* empty union bbox */
        rx0 = (int)std::floor(ux0) - 1; if (rx0 < 0) rx0 = 0;
        ry0 = (int)std::floor(uy0) - 1; if (ry0 < 0) ry0 = 0;
        rx1 = (int)std::ceil(ux1) + 1;  if (rx1 > width - 1) rx1 = width - 1;
        ry1 = (int)std::ceil(uy1) + 1;  if (ry1 > height - 1) ry1 = height - 1;
    }

    return roi_sol_restore_launch(d_composited, d_orig, d_dst, d_chain_mask,
                                  chain_threshold, pack, width, height,
                                  rx0, ry0, rx1, ry1, dst_mode, stream);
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

    /* LATENT-BUG FIX: the float32 RGB image is total_pixels * 3 floats; the
     * original code missed the * 3u factor so partial overlaps in the upper
     * 2/3 of the buffer slipped through validation. mask_bytes stays at
     * total_pixels * sizeof(float). */
    const size_t img_bytes = total_pixels * 3u * sizeof(float); /* float32 RGB */
    const size_t mask_bytes = total_pixels * sizeof(float);

    if (roi_partial_overlap(d_composited, img_bytes, d_orig, img_bytes)) return -2;
    if (roi_partial_overlap(d_composited, img_bytes, d_dst, img_bytes)) return -2;
    if (roi_partial_overlap(d_orig, img_bytes, d_dst, img_bytes)) return -2;
    if (d_chain_mask != nullptr) {
        if (roi_partial_overlap(d_chain_mask, mask_bytes, d_composited, img_bytes)) return -2;
        if (roi_partial_overlap(d_chain_mask, mask_bytes, d_orig, img_bytes)) return -2;
        if (roi_partial_overlap(d_chain_mask, mask_bytes, d_dst, img_bytes)) return -2;
    }

    if (roi_use_legacy()) {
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

    /* SoL fast path: the result is a pure passthrough of the composited words. */
    if (d_composited == d_orig || (num_shapes == 0 && d_chain_mask == nullptr)) {
        if (d_dst == d_composited) return 0; /* 0 launches */
        if (cudaMemcpyAsync(d_dst, d_composited, img_bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
            return -3;
        }
        return 0;
    }

    ShapePackSoL pack;
    roi_build_sol_pack(h_shapes, num_shapes, width, height, false, pack);

    const int dst_mode = (d_dst == d_composited) ? 1 : ((d_dst == d_orig) ? 2 : 0);
    int rx0 = 0, ry0 = 0, rx1 = width - 1, ry1 = height - 1;
    if (dst_mode == 1 && d_chain_mask == nullptr && num_shapes > 0) {
        /* Tile-culled sub-rectangle: clamp the global union bbox to the image;
         * an empty union touches ZERO bytes and returns without any launch. */
        float ux0 = pack.all_x0, ux1 = pack.all_x1, uy0 = pack.all_y0, uy1 = pack.all_y1;
        if (ux0 < 0.0f) ux0 = 0.0f;
        if (uy0 < 0.0f) uy0 = 0.0f;
        if (ux1 > (float)(width - 1)) ux1 = (float)(width - 1);
        if (uy1 > (float)(height - 1)) uy1 = (float)(height - 1);
        if (!(ux1 >= ux0) || !(uy1 >= uy0)) return 0; /* empty union bbox */
        rx0 = (int)std::floor(ux0) - 1; if (rx0 < 0) rx0 = 0;
        ry0 = (int)std::floor(uy0) - 1; if (ry0 < 0) ry0 = 0;
        rx1 = (int)std::ceil(ux1) + 1;  if (rx1 > width - 1) rx1 = width - 1;
        ry1 = (int)std::ceil(uy1) + 1;  if (ry1 > height - 1) ry1 = height - 1;
    }

    return roi_sol_restore_launch(reinterpret_cast<const unsigned*>(d_composited),
                                  reinterpret_cast<const unsigned*>(d_orig),
                                  reinterpret_cast<unsigned*>(d_dst),
                                  d_chain_mask, chain_threshold, pack, width, height,
                                  rx0, ry0, rx1, ry1, dst_mode, stream);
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

    if (roi_use_legacy()) {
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

    /* SoL fast path: num_shapes == 0 yields exact zeros with a single memset. */
    if (num_shapes == 0) {
        if (cudaMemsetAsync(d_out_mask, 0, total_pixels * sizeof(float), stream) != cudaSuccess) {
            return -3;
        }
        return 0;
    }

    ShapePackSoL pack;
    roi_build_sol_pack(h_shapes, num_shapes, width, height, true, pack);

    const int gx = (width + 127) / 128;      /* 4 px per thread x 32 threads */
    const int gy_tiles = (height + 7) / 8;   /* dim3(32, 8) tiles            */
    const int gyc = (gy_tiles < 65535) ? gy_tiles : 65535; /* grid-stride on y */
    roi_sol_protect_mask_kernel<<<dim3(gx, gyc), dim3(32, 8), 0, stream>>>(
        d_out_mask, pack, width, height, gy_tiles);

    if (cudaGetLastError() != cudaSuccess) {
        return -3; /* CUDA failure */
    }
    return 0;
}