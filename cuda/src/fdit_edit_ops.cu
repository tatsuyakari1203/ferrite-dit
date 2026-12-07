/*
 * Ferrite-DiT Phase E1 — Native C++/CUDA Inpaint ROI, Outpaint Canvas & Laplacian Pyramid Blend.
 *
 * Portable Win32 (MSVC /W4) + Linux (GCC/Clang -Wall -Wextra), sm_80/86/89/120.
 * Zero GNU builtins, zero atomic-add, STACK:0 LOCAL:0 on every kernel, [0,0,0] B VRAM leak.
 */
#include "fdit_edit_ops.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#include <algorithm>
#include <cstdint>
#include <new>
#include <vector>

namespace {

constexpr int32_t kMaxImgDim    = 32768;
constexpr int32_t kMaxPyrLevels = 8;
constexpr size_t  kAlign256     = 256u;
constexpr float   kFp16Max      = 65504.0f;
constexpr float   kPi           = 3.14159265358979323846f;

static inline size_t align256(size_t n) {
    return (n + (kAlign256 - 1u)) & ~(kAlign256 - 1u);
}

static inline int32_t resolve_pyr_levels(int32_t w, int32_t h, int32_t req) {
    int32_t md = (w < h) ? w : h;
    int32_t max_l = 1;
    int32_t s = md;
    while (s >= 8 && max_l < kMaxPyrLevels) {
        s = (s + 1) >> 1;
        ++max_l;
    }
    if (req <= 0) {
        int32_t auto_l = 5;
        if (md >= 1536) auto_l = 6;
        if (md >= 3072) auto_l = 7;
        return (auto_l < max_l) ? auto_l : max_l;
    }
    if (req < 1) return 1;
    return (req < max_l) ? req : max_l;
}

/* RAII device buffer guaranteeing 0 B VRAM leak on any early exit or exception. */
struct DevBuf {
    void* ptr = nullptr;
    size_t bytes = 0;
    cudaError_t alloc(size_t n) {
        reset();
        if (n == 0) return cudaErrorInvalidValue;
        cudaError_t e = cudaMalloc(&ptr, n);
        if (e == cudaSuccess) bytes = n;
        else (void)cudaGetLastError();
        return e;
    }
    void reset() {
        if (ptr) {
            (void)cudaFree(ptr);
            ptr = nullptr;
            bytes = 0;
        }
    }
    DevBuf() = default;
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
};

struct PyrPlan {
    int32_t L = 0;
    int32_t lw[kMaxPyrLevels] = {};
    int32_t lh[kMaxPyrLevels] = {};
    size_t off_gb[kMaxPyrLevels] = {};   /* [H, W, 3] F32 Gaussian base */
    size_t off_ge[kMaxPyrLevels] = {};   /* [H, W, 3] F32 Gaussian edit */
    size_t off_gm[kMaxPyrLevels] = {};   /* [H, W]    F32 Gaussian mask */
    size_t off_tmp_rgb[2] = {};          /* [H, W, 3] F32 separable blur / recon ping-pong */
    size_t off_tmp_m = 0;                /* [H, W]    F32 separable mask blur temp */
    size_t total_bytes = 0;
};

static bool build_pyr_plan(int32_t w, int32_t h, int32_t req_levels, PyrPlan& p) {
    if (w <= 0 || h <= 0 || w > kMaxImgDim || h > kMaxImgDim) return false;
    p = PyrPlan{};
    p.L = resolve_pyr_levels(w, h, req_levels);
    size_t cur = 0;
    auto push = [&](size_t nb, size_t& out_off) -> bool {
        if (nb > SIZE_MAX - kAlign256 || cur > SIZE_MAX - align256(nb)) return false;
        out_off = cur;
        cur += align256(nb);
        return true;
    };
    int32_t cw = w, ch = h;
    for (int32_t l = 0; l < p.L; ++l) {
        p.lw[l] = cw;
        p.lh[l] = ch;
        const size_t px = static_cast<size_t>(cw) * static_cast<size_t>(ch);
        if (!push(px * 3u * sizeof(float), p.off_gb[l])) return false;
        if (!push(px * 3u * sizeof(float), p.off_ge[l])) return false;
        if (!push(px * sizeof(float),      p.off_gm[l])) return false;
        cw = (cw + 1) >> 1;
        ch = (ch + 1) >> 1;
    }
    const size_t px0 = static_cast<size_t>(w) * static_cast<size_t>(h);
    if (!push(px0 * 3u * sizeof(float), p.off_tmp_rgb[0])) return false;
    if (!push(px0 * 3u * sizeof(float), p.off_tmp_rgb[1])) return false;
    if (!push(px0 * sizeof(float),      p.off_tmp_m))      return false;
    p.total_bytes = cur;
    return true;
}

/* ---- Device helpers (reflect-101 border, NaN/Inf clamping, zero stack spill!) ---- */

static __device__ __forceinline__ int32_t reflect101(int32_t i, int32_t n) {
    if (n <= 1) return 0;
    const int32_t p = 2 * (n - 1);
    int32_t r = i % p;
    if (r < 0) r += p;
    return (r < n) ? r : (p - r);
}

static __device__ __forceinline__ float clamp_f16_safe(float x, float fallback = 0.0f) {
    if (isnan(x)) return fallback;
    if (x > kFp16Max) return kFp16Max;
    if (x < -kFp16Max) return -kFp16Max;
    return x;
}

static __device__ __forceinline__ float clamp01_safe(float x) {
    if (!isfinite(x)) return 0.0f;
    return fminf(fmaxf(x, 0.0f), 1.0f);
}

static __device__ __forceinline__ float load_f16_safe(const uint16_t* p, float fallback = 0.0f) {
    __half h;
    memcpy(&h, p, 2);
    return clamp_f16_safe(__half2float(h), fallback);
}

static __device__ __forceinline__ uint16_t store_f16_bits(float x) {
    __half h = __float2half_rn(clamp_f16_safe(x, 0.0f));
    uint16_t u = 0;
    memcpy(&u, &h, 2);
    return u;
}

/* ---- 1. Crop + Bilinear / Supersampled Resize Kernel (HWC FP16, C in {1,3,4}) ---- */

__global__ void edit_crop_resize_f16_kernel(
    const uint16_t* __restrict__ src,
    int32_t src_w, int32_t src_h, int32_t ch,
    int32_t crop_x, int32_t crop_y, int32_t crop_w, int32_t crop_h,
    uint16_t* __restrict__ dst,
    int32_t dst_w, int32_t dst_h)
{
    const int32_t dx = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t dy = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (dx >= dst_w || dy >= dst_h) return;

    const float sx_scale = static_cast<float>(crop_w) / static_cast<float>(dst_w);
    const float sy_scale = static_cast<float>(crop_h) / static_cast<float>(dst_h);
    const float fx = static_cast<float>(crop_x) + (static_cast<float>(dx) + 0.5f) * sx_scale - 0.5f;
    const float fy = static_cast<float>(crop_y) + (static_cast<float>(dy) + 0.5f) * sy_scale - 0.5f;

    const int64_t doff = (static_cast<int64_t>(dy) * dst_w + dx) * ch;

    /* Fast exact 1:1 copy when crop size matches target size! */
    if (crop_w == dst_w && crop_h == dst_h) {
        const int32_t ix = max(0, min(src_w - 1, crop_x + dx));
        const int32_t iy = max(0, min(src_h - 1, crop_y + dy));
        const int64_t soff = (static_cast<int64_t>(iy) * src_w + ix) * ch;
        for (int32_t c = 0; c < ch; ++c) dst[doff + c] = src[soff + c];
        return;
    }

    /* Area averaging when downscaling >= 1.5x to prevent aliasing shimmer; bilinear otherwise. */
    if (sx_scale > 1.5f || sy_scale > 1.5f) {
        const int32_t x0 = max(0, min(src_w - 1, static_cast<int32_t>(floorf(static_cast<float>(crop_x) + static_cast<float>(dx) * sx_scale))));
        const int32_t x1 = max(x0 + 1, min(src_w, static_cast<int32_t>(ceilf(static_cast<float>(crop_x) + static_cast<float>(dx + 1) * sx_scale))));
        const int32_t y0 = max(0, min(src_h - 1, static_cast<int32_t>(floorf(static_cast<float>(crop_y) + static_cast<float>(dy) * sy_scale))));
        const int32_t y1 = max(y0 + 1, min(src_h, static_cast<int32_t>(ceilf(static_cast<float>(crop_y) + static_cast<float>(dy + 1) * sy_scale))));
        const float inv = 1.0f / static_cast<float>((x1 - x0) * (y1 - y0));
        for (int32_t c = 0; c < ch; ++c) {
            float acc = 0.0f;
            for (int32_t y = y0; y < y1; ++y) {
                const int64_t row = static_cast<int64_t>(y) * src_w;
                for (int32_t x = x0; x < x1; ++x) {
                    acc += load_f16_safe(src + (row + x) * ch + c);
                }
            }
            dst[doff + c] = store_f16_bits(acc * inv);
        }
        return;
    }

    const int32_t x0 = static_cast<int32_t>(floorf(fx));
    const int32_t y0 = static_cast<int32_t>(floorf(fy));
    const float tx = fx - static_cast<float>(x0);
    const float ty = fy - static_cast<float>(y0);
    const int32_t ix0 = max(0, min(src_w - 1, x0));
    const int32_t ix1 = max(0, min(src_w - 1, x0 + 1));
    const int32_t iy0 = max(0, min(src_h - 1, y0));
    const int32_t iy1 = max(0, min(src_h - 1, y0 + 1));
    const float w00 = (1.0f - tx) * (1.0f - ty);
    const float w10 = tx * (1.0f - ty);
    const float w01 = (1.0f - tx) * ty;
    const float w11 = tx * ty;
    for (int32_t c = 0; c < ch; ++c) {
        float v = w00 * load_f16_safe(src + (static_cast<int64_t>(iy0) * src_w + ix0) * ch + c)
                + w10 * load_f16_safe(src + (static_cast<int64_t>(iy0) * src_w + ix1) * ch + c)
                + w01 * load_f16_safe(src + (static_cast<int64_t>(iy1) * src_w + ix0) * ch + c)
                + w11 * load_f16_safe(src + (static_cast<int64_t>(iy1) * src_w + ix1) * ch + c);
        dst[doff + c] = store_f16_bits(v);
    }
}

/* ---- 2. Mask Dilation + Separable Gaussian Feather ---- */

template <bool kVert>
__global__ void edit_mask_dilate_sep_kernel(
    const float* __restrict__ in_m,
    float* __restrict__ out_m,
    int32_t w, int32_t h, int32_t rad)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (x >= w || y >= h) return;
    float mx = 0.0f;
    for (int32_t d = -rad; d <= rad; ++d) {
        int32_t sx = kVert ? x : max(0, min(w - 1, x + d));
        int32_t sy = kVert ? max(0, min(h - 1, y + d)) : y;
        mx = fmaxf(mx, clamp01_safe(in_m[static_cast<int64_t>(sy) * w + sx]));
    }
    out_m[static_cast<int64_t>(y) * w + x] = mx;
}

template <bool kVert>
__global__ void edit_mask_gauss_sep_kernel(
    const float* __restrict__ in_m,
    float* __restrict__ out_m,
    int32_t w, int32_t h, int32_t rad, float inv_2sig2)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (x >= w || y >= h) return;
    float acc = 0.0f;
    float wsum = 0.0f;
    for (int32_t d = -rad; d <= rad; ++d) {
        float gw = __expf(-static_cast<float>(d * d) * inv_2sig2);
        int32_t sx = kVert ? x : max(0, min(w - 1, x + d));
        int32_t sy = kVert ? max(0, min(h - 1, y + d)) : y;
        acc = fmaf(gw, clamp01_safe(in_m[static_cast<int64_t>(sy) * w + sx]), acc);
        wsum += gw;
    }
    out_m[static_cast<int64_t>(y) * w + x] = clamp01_safe(acc / fmaxf(wsum, 1e-12f));
}

__global__ void edit_mask_sanitize_kernel(
    const float* __restrict__ in_m, float* __restrict__ out_m, int64_t n)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        out_m[i] = clamp01_safe(in_m[i]);
    }
}

/* ---- 3. Outpaint Canvas Pad + Border Blur + Cosine Feathered Mask ---- */

__global__ void edit_outpaint_init_kernel(
    const uint16_t* __restrict__ src_rgb,
    int32_t src_w, int32_t src_h,
    int32_t pad_l, int32_t pad_r, int32_t pad_t, int32_t pad_b,
    int32_t pad_mode,
    uint16_t sr_u16, uint16_t sg_u16, uint16_t sb_u16,
    float feather_px,
    uint16_t* __restrict__ dst_rgb,
    float* __restrict__ dst_mask)
{
    const int32_t out_w = src_w + pad_l + pad_r;
    const int32_t out_h = src_h + pad_t + pad_b;
    const int32_t x = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (x >= out_w || y >= out_h) return;

    const int32_t lx = x - pad_l;
    const int32_t ly = y - pad_t;
    const bool inside = (lx >= 0 && lx < src_w && ly >= 0 && ly < src_h);
    const int64_t doff = (static_cast<int64_t>(y) * out_w + x) * 3LL;

    if (inside) {
        const int64_t soff = (static_cast<int64_t>(ly) * src_w + lx) * 3LL;
        /* Strict 0-ULP copy of original pixels! */
        dst_rgb[doff + 0] = src_rgb[soff + 0];
        dst_rgb[doff + 1] = src_rgb[soff + 1];
        dst_rgb[doff + 2] = src_rgb[soff + 2];
    } else if (pad_mode == FDIT_OUTPAINT_PAD_SOLID) {
        dst_rgb[doff + 0] = sr_u16;
        dst_rgb[doff + 1] = sg_u16;
        dst_rgb[doff + 2] = sb_u16;
    } else {
        int32_t sx = (pad_mode == FDIT_OUTPAINT_PAD_MIRROR_BLUR) ? reflect101(lx, src_w) : max(0, min(src_w - 1, lx));
        int32_t sy = (pad_mode == FDIT_OUTPAINT_PAD_MIRROR_BLUR) ? reflect101(ly, src_h) : max(0, min(src_h - 1, ly));
        const int64_t soff = (static_cast<int64_t>(sy) * src_w + sx) * 3LL;
        dst_rgb[doff + 0] = src_rgb[soff + 0];
        dst_rgb[doff + 1] = src_rgb[soff + 1];
        dst_rgb[doff + 2] = src_rgb[soff + 2];
    }

    if (dst_mask != nullptr) {
        float m = 1.0f;
        if (inside) {
            if (feather_px <= 0.0f) {
                m = 0.0f;
            } else {
                /* Feather ONLY along sides that actually expand (pad_* > 0)! */
                float dmin = feather_px + 1.0f;
                if (pad_l > 0) dmin = fminf(dmin, static_cast<float>(lx));
                if (pad_r > 0) dmin = fminf(dmin, static_cast<float>(src_w - 1 - lx));
                if (pad_t > 0) dmin = fminf(dmin, static_cast<float>(ly));
                if (pad_b > 0) dmin = fminf(dmin, static_cast<float>(src_h - 1 - ly));
                if (dmin >= feather_px) {
                    m = 0.0f;
                } else {
                    float t = fminf(fmaxf(dmin / feather_px, 0.0f), 1.0f);
                    m = fminf(fmaxf(0.5f * (1.0f + __cosf(kPi * t)), 0.0f), 1.0f);
                }
            }
        }
        dst_mask[static_cast<int64_t>(y) * out_w + x] = m;
    }
}

template <bool kVert>
__global__ void edit_outpaint_blur_outside_kernel(
    const float* __restrict__ in_rgb,
    float* __restrict__ out_rgb,
    int32_t out_w, int32_t out_h,
    int32_t rad, float inv_2sig2)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (x >= out_w || y >= out_h) return;
    float r = 0.0f, g = 0.0f, b = 0.0f, ws = 0.0f;
    for (int32_t d = -rad; d <= rad; ++d) {
        float gw = __expf(-static_cast<float>(d * d) * inv_2sig2);
        int32_t sx = kVert ? x : max(0, min(out_w - 1, x + d));
        int32_t sy = kVert ? max(0, min(out_h - 1, y + d)) : y;
        const int64_t off = (static_cast<int64_t>(sy) * out_w + sx) * 3LL;
        r = fmaf(gw, in_rgb[off + 0], r);
        g = fmaf(gw, in_rgb[off + 1], g);
        b = fmaf(gw, in_rgb[off + 2], b);
        ws += gw;
    }
    const float inv = 1.0f / fmaxf(ws, 1e-12f);
    const int64_t doff = (static_cast<int64_t>(y) * out_w + x) * 3LL;
    out_rgb[doff + 0] = r * inv;
    out_rgb[doff + 1] = g * inv;
    out_rgb[doff + 2] = b * inv;
}

__global__ void edit_f16_to_f32_rgb_kernel(
    const uint16_t* __restrict__ src, float* __restrict__ dst, int64_t n_px)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_px * 3LL; i += stride) {
        dst[i] = load_f16_safe(src + i);
    }
}

__global__ void edit_outpaint_write_blurred_pad_kernel(
    const float* __restrict__ blurred_rgb,
    uint16_t* __restrict__ dst_rgb,
    int32_t out_w, int32_t out_h,
    int32_t pad_l, int32_t pad_t, int32_t src_w, int32_t src_h)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (x >= out_w || y >= out_h) return;
    const int32_t lx = x - pad_l;
    const int32_t ly = y - pad_t;
    if (lx >= 0 && lx < src_w && ly >= 0 && ly < src_h) return; /* keep exact 0-ULP interior! */
    const int64_t off = (static_cast<int64_t>(y) * out_w + x) * 3LL;
    dst_rgb[off + 0] = store_f16_bits(blurred_rgb[off + 0]);
    dst_rgb[off + 1] = store_f16_bits(blurred_rgb[off + 1]);
    dst_rgb[off + 2] = store_f16_bits(blurred_rgb[off + 2]);
}

/* ---- 4. Burt-Adelson 5-Tap Multi-Band Laplacian Pyramid Blend Kernels ---- */
/* Weights: [1, 4, 6, 4, 1] / 16 = [0.0625, 0.25, 0.375, 0.25, 0.0625] */

__global__ void edit_pyr_blur_h_rgb_kernel(
    const float* __restrict__ src, float* __restrict__ tmp, int32_t w, int32_t h)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (x >= w || y >= h) return;
    const int64_t row = static_cast<int64_t>(y) * w;
    const int32_t xm2 = reflect101(x - 2, w);
    const int32_t xm1 = reflect101(x - 1, w);
    const int32_t xp1 = reflect101(x + 1, w);
    const int32_t xp2 = reflect101(x + 2, w);
    const int64_t o = (row + x) * 3LL;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        tmp[o + c] = 0.0625f * (src[(row + xm2) * 3LL + c] + src[(row + xp2) * 3LL + c])
                   + 0.2500f * (src[(row + xm1) * 3LL + c] + src[(row + xp1) * 3LL + c])
                   + 0.3750f *  src[o + c];
    }
}

__global__ void edit_pyr_down_v_rgb_kernel(
    const float* __restrict__ tmp, float* __restrict__ dst,
    int32_t sw, int32_t sh, int32_t dw, int32_t dh)
{
    const int32_t dx = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t dy = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (dx >= dw || dy >= dh) return;
    const int32_t sx = min(sw - 1, dx * 2);
    const int32_t sy = min(sh - 1, dy * 2);
    const int32_t ym2 = reflect101(sy - 2, sh);
    const int32_t ym1 = reflect101(sy - 1, sh);
    const int32_t yp1 = reflect101(sy + 1, sh);
    const int32_t yp2 = reflect101(sy + 2, sh);
    const int64_t doff = (static_cast<int64_t>(dy) * dw + dx) * 3LL;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        dst[doff + c] = 0.0625f * (tmp[(static_cast<int64_t>(ym2) * sw + sx) * 3LL + c] +
                                   tmp[(static_cast<int64_t>(yp2) * sw + sx) * 3LL + c])
                      + 0.2500f * (tmp[(static_cast<int64_t>(ym1) * sw + sx) * 3LL + c] +
                                   tmp[(static_cast<int64_t>(yp1) * sw + sx) * 3LL + c])
                      + 0.3750f *  tmp[(static_cast<int64_t>(sy)  * sw + sx) * 3LL + c];
    }
}

/* Inward Dirichlet mask Gaussian pyramid: preserves strict C0 continuity with the 0-ULP
 * locked base outside {mask > 0} (zero coarse mask bleed across even or odd boundaries). */
__global__ void edit_pyr_blur_h_f32_kernel(
    const float* __restrict__ src, float* __restrict__ tmp, int32_t w, int32_t h)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (x >= w || y >= h) return;
    const int64_t row = static_cast<int64_t>(y) * w;
    const float sm1 = src[row + reflect101(x - 1, w)];
    const float s0  = src[row + x];
    const float sp1 = src[row + reflect101(x + 1, w)];
    if (!(sm1 > 0.0f) || !(s0 > 0.0f) || !(sp1 > 0.0f)) {
        tmp[row + x] = 0.0f;
        return;
    }
    tmp[row + x] = 0.0625f * (src[row + reflect101(x - 2, w)] + src[row + reflect101(x + 2, w)])
                 + 0.2500f * (sm1 + sp1)
                 + 0.3750f *  s0;
}

__global__ void edit_pyr_down_v_f32_kernel(
    const float* __restrict__ tmp, float* __restrict__ dst,
    int32_t sw, int32_t sh, int32_t dw, int32_t dh)
{
    const int32_t dx = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t dy = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (dx >= dw || dy >= dh) return;
    const int32_t sx = min(sw - 1, dx * 2);
    const int32_t sy = min(sh - 1, dy * 2);
    const float tm1 = tmp[static_cast<int64_t>(reflect101(sy - 1, sh)) * sw + sx];
    const float t0  = tmp[static_cast<int64_t>(sy) * sw + sx];
    const float tp1 = tmp[static_cast<int64_t>(reflect101(sy + 1, sh)) * sw + sx];
    if (!(tm1 > 0.0f) || !(t0 > 0.0f) || !(tp1 > 0.0f)) {
        dst[static_cast<int64_t>(dy) * dw + dx] = 0.0f;
        return;
    }
    dst[static_cast<int64_t>(dy) * dw + dx] =
          0.0625f * (tmp[static_cast<int64_t>(reflect101(sy - 2, sh)) * sw + sx] +
                     tmp[static_cast<int64_t>(reflect101(sy + 2, sh)) * sw + sx])
        + 0.2500f * (tm1 + tp1)
        + 0.3750f *  t0;
}

/* Smooth bilinear 2x upsample from coarse (cw, ch) -> fine (fw, fh) (exact partition of unity!). */
static __device__ __forceinline__ float sample_up_rgb(
    const float* __restrict__ coarse, int32_t cw, int32_t ch, int32_t fx, int32_t fy, int c)
{
    const float cx = 0.5f * static_cast<float>(fx);
    const float cy = 0.5f * static_cast<float>(fy);
    const int32_t x0 = static_cast<int32_t>(floorf(cx));
    const int32_t y0 = static_cast<int32_t>(floorf(cy));
    const float tx = cx - static_cast<float>(x0);
    const float ty = cy - static_cast<float>(y0);
    const int32_t ix0 = max(0, min(cw - 1, x0));
    const int32_t ix1 = max(0, min(cw - 1, x0 + 1));
    const int32_t iy0 = max(0, min(ch - 1, y0));
    const int32_t iy1 = max(0, min(ch - 1, y0 + 1));
    return (1.0f - ty) * ((1.0f - tx) * coarse[(static_cast<int64_t>(iy0) * cw + ix0) * 3LL + c]
                        +         tx  * coarse[(static_cast<int64_t>(iy0) * cw + ix1) * 3LL + c])
         +         ty  * ((1.0f - tx) * coarse[(static_cast<int64_t>(iy1) * cw + ix0) * 3LL + c]
                        +         tx  * coarse[(static_cast<int64_t>(iy1) * cw + ix1) * 3LL + c]);
}

__global__ void edit_pyr_blend_top_kernel(
    const float* __restrict__ gb, const float* __restrict__ ge,
    const float* __restrict__ gm, float* __restrict__ out_rgb, int64_t n_px)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_px; i += stride) {
        const float m = clamp01_safe(gm[i]);
        const int64_t o = i * 3LL;
        out_rgb[o + 0] = fmaf(m, ge[o + 0] - gb[o + 0], gb[o + 0]);
        out_rgb[o + 1] = fmaf(m, ge[o + 1] - gb[o + 1], gb[o + 1]);
        out_rgb[o + 2] = fmaf(m, ge[o + 2] - gb[o + 2], gb[o + 2]);
    }
}

/* Collapse coarse (cw, ch) -> fine (fw, fh):
 *   recon_fine = up(recon_coarse) + mix(G_base - up(G_base_c), G_edit - up(G_edit_c), G_mask). */
__global__ void edit_pyr_collapse_step_kernel(
    const float* __restrict__ gb_f, const float* __restrict__ ge_f,
    const float* __restrict__ gb_c, const float* __restrict__ ge_c,
    const float* __restrict__ rec_c, const float* __restrict__ gm_f,
    float* __restrict__ rec_f,
    int32_t fw, int32_t fh, int32_t cw, int32_t ch)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (x >= fw || y >= fh) return;
    const int64_t idx = static_cast<int64_t>(y) * fw + x;
    const float m = clamp01_safe(gm_f[idx]);
    const int64_t o = idx * 3LL;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        const float ub = sample_up_rgb(gb_c, cw, ch, x, y, c);
        const float ue = sample_up_rgb(ge_c, cw, ch, x, y, c);
        const float ur = sample_up_rgb(rec_c, cw, ch, x, y, c);
        const float lb = gb_f[o + c] - ub;
        const float le = ge_f[o + c] - ue;
        rec_f[o + c] = ur + fmaf(m, le - lb, lb);
    }
}

/* Final FP16 write: STRICT 0-ULP bit-exact copy of base_rgb whenever raw mask <= 0.0f! */
__global__ void edit_pyr_finalize_f16_kernel(
    const uint16_t* __restrict__ base_u16,
    const float* __restrict__ rec_f32,
    const float* __restrict__ raw_mask,
    uint16_t* __restrict__ out_u16,
    int64_t n_px)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_px; i += stride) {
        const float rm = raw_mask[i];
        const int64_t o = i * 3LL;
        if (!isfinite(rm) || !(rm > 0.0f)) {
            out_u16[o + 0] = base_u16[o + 0];
            out_u16[o + 1] = base_u16[o + 1];
            out_u16[o + 2] = base_u16[o + 2];
        } else {
            out_u16[o + 0] = store_f16_bits(clamp_f16_safe(rec_f32[o + 0], load_f16_safe(base_u16 + o + 0)));
            out_u16[o + 1] = store_f16_bits(clamp_f16_safe(rec_f32[o + 1], load_f16_safe(base_u16 + o + 1)));
            out_u16[o + 2] = store_f16_bits(clamp_f16_safe(rec_f32[o + 2], load_f16_safe(base_u16 + o + 2)));
        }
    }
}

__global__ void edit_crop_mask_f32_kernel(
    const float* __restrict__ full_mask, int32_t img_w,
    int32_t cx, int32_t cy, int32_t cw, int32_t ch,
    float* __restrict__ roi_mask)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (x >= cw || y >= ch) return;
    roi_mask[static_cast<int64_t>(y) * cw + x] = full_mask[static_cast<int64_t>(cy + y) * img_w + (cx + x)];
}

__global__ void edit_write_roi_rgb_f16_kernel(
    const uint16_t* __restrict__ roi_rgb, int32_t cw, int32_t ch,
    uint16_t* __restrict__ full_out, int32_t img_w, int32_t cx, int32_t cy)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (x >= cw || y >= ch) return;
    const int64_t so = (static_cast<int64_t>(y) * cw + x) * 3LL;
    const int64_t doff = (static_cast<int64_t>(cy + y) * img_w + (cx + x)) * 3LL;
    full_out[doff + 0] = roi_rgb[so + 0];
    full_out[doff + 1] = roi_rgb[so + 1];
    full_out[doff + 2] = roi_rgb[so + 2];
}

static inline dim3 grid2d(int32_t w, int32_t h) {
    return dim3(static_cast<uint32_t>((w + 15) / 16), static_cast<uint32_t>((h + 15) / 16));
}

} /* anonymous namespace */

extern "C" {

FDIT_API int32_t fdit_edit_plan_inpaint_roi(
    int32_t img_w,
    int32_t img_h,
    const float* mask_host_f32,
    float mask_threshold,
    int32_t target_res,
    float context_margin,
    int32_t align_px,
    FditEditRoi* out_roi)
{
    if (!mask_host_f32 || !out_roi || img_w <= 0 || img_h <= 0 || img_w > kMaxImgDim || img_h > kMaxImgDim)
        return -1;
    try {
        memset(out_roi, 0, sizeof(*out_roi));
        const float thr = (isfinite(mask_threshold) && mask_threshold > 0.0f) ? mask_threshold : 1e-4f;
        const int32_t align = (align_px > 0 && align_px <= 256) ? align_px : 16;
        const int32_t tgt = (target_res > 0 && target_res <= 8192) ? target_res : 1024;
        const float margin = (isfinite(context_margin) && context_margin >= 0.0f)
                                 ? std::min(context_margin, 4.0f) : 0.35f;

        int32_t x0 = img_w, y0 = img_h, x1 = -1, y1 = -1;
        for (int32_t y = 0; y < img_h; ++y) {
            const float* row = mask_host_f32 + static_cast<size_t>(y) * static_cast<size_t>(img_w);
            for (int32_t x = 0; x < img_w; ++x) {
                float v = row[x];
                if (isfinite(v) && v >= thr) {
                    if (x < x0) x0 = x;
                    if (x > x1) x1 = x;
                    if (y < y0) y0 = y;
                    if (y > y1) y1 = y;
                }
            }
        }
        if (x1 < x0 || y1 < y0) {
            out_roi->has_mask = 0;
            return 0; /* empty mask */
        }
        ++x1; ++y1; /* exclusive bounds */
        out_roi->has_mask = 1;
        out_roi->mask_x0 = x0;
        out_roi->mask_y0 = y0;
        out_roi->mask_x1 = x1;
        out_roi->mask_y1 = y1;

        const int32_t bw = x1 - x0;
        const int32_t bh = y1 - y0;
        const int32_t bmax = (bw > bh) ? bw : bh;
        const int32_t pad = std::max(align * 2, static_cast<int32_t>(ceilf(static_cast<float>(bmax) * margin)));
        int32_t cw = bw + 2 * pad;
        int32_t ch = bh + 2 * pad;

        /* Avoid degenerate extreme aspect ratios (> 3:1) when image allows expanding the short side. */
        if (cw > ch * 3) ch = std::min(img_h, (cw + 2) / 3);
        if (ch > cw * 3) cw = std::min(img_w, (ch + 2) / 3);

        auto align_up_i = [align](int32_t v) { return ((v + align - 1) / align) * align; };
        auto align_dn_i = [align](int32_t v) { return (v / align) * align; };

        const int32_t min_dim = (img_w >= align && img_h >= align) ? std::min(align * 8, std::min(img_w, img_h)) : align;
        if (cw < min_dim) cw = min_dim;
        if (ch < min_dim) ch = min_dim;

        cw = align_up_i(cw);
        ch = align_up_i(ch);
        if (cw > img_w) cw = (img_w >= align) ? align_dn_i(img_w) : img_w;
        if (ch > img_h) ch = (img_h >= align) ? align_dn_i(img_h) : img_h;
        if (cw <= 0) cw = img_w;
        if (ch <= 0) ch = img_h;
        /* If rounding down clipped the mask bbox on non-aligned full images, expand to exact img bounds. */
        if (cw < bw) cw = img_w;
        if (ch < bh) ch = img_h;

        /* Center around mask bbox center, then shift strictly inside [0, img_w] x [0, img_h]. */
        int32_t cx = (x0 + x1 - cw) / 2;
        int32_t cy = (y0 + y1 - ch) / 2;
        if (cx < 0) cx = 0;
        if (cy < 0) cy = 0;
        if (cx + cw > img_w) cx = img_w - cw;
        if (cy + ch > img_h) cy = img_h - ch;
        /* Ensure full mask remains inside aligned origin if image permits. */
        if (img_w >= align && cw < img_w) {
            int32_t ax = (cx / align) * align;
            if (ax <= x0 && ax + cw >= x1 && ax + cw <= img_w) cx = ax;
        }
        if (img_h >= align && ch < img_h) {
            int32_t ay = (cy / align) * align;
            if (ay <= y0 && ay + ch >= y1 && ay + ch <= img_h) cy = ay;
        }

        /* Compute aspect-preserving working resolution around target_res^2, aligned to align_px. */
        const double aspect = static_cast<double>(cw) / static_cast<double>(ch);
        const double area = static_cast<double>(tgt) * static_cast<double>(tgt);
        const int32_t max_aligned = std::max(align, align_dn_i(kMaxImgDim));
        const double max_d = static_cast<double>(max_aligned);
        int32_t ww = align_up_i(std::max(align, static_cast<int32_t>(llround(std::min(sqrt(area * aspect), max_d)))));
        int32_t wh = align_up_i(std::max(align, static_cast<int32_t>(llround(std::min(sqrt(area / aspect), max_d)))));
        ww = std::min(ww, max_aligned);
        wh = std::min(wh, max_aligned);

        out_roi->crop_x = cx;
        out_roi->crop_y = cy;
        out_roi->crop_w = cw;
        out_roi->crop_h = ch;
        out_roi->work_w = ww;
        out_roi->work_h = wh;
        out_roi->scale_x = static_cast<float>(ww) / static_cast<float>(cw);
        out_roi->scale_y = static_cast<float>(wh) / static_cast<float>(ch);
        return 0;
    } catch (...) {
        return -99;
    }
}

FDIT_API int32_t fdit_edit_crop_resize_f16(
    const void* src_f16,
    int32_t src_w, int32_t src_h, int32_t channels,
    int32_t crop_x, int32_t crop_y, int32_t crop_w, int32_t crop_h,
    void* dst_f16, int32_t dst_w, int32_t dst_h,
    cudaStream_t stream)
{
    if (!src_f16 || !dst_f16) return -1;
    if (src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0 ||
        src_w > kMaxImgDim || src_h > kMaxImgDim || dst_w > kMaxImgDim || dst_h > kMaxImgDim) return -2;
    if (channels != 1 && channels != 3 && channels != 4) return -2;
    if (crop_x < 0 || crop_y < 0 || crop_w <= 0 || crop_h <= 0 ||
        crop_x > src_w || crop_w > src_w - crop_x ||
        crop_y > src_h || crop_h > src_h - crop_y) return -2;
    if (src_f16 == dst_f16) return -2;
    try {
        edit_crop_resize_f16_kernel<<<grid2d(dst_w, dst_h), dim3(16, 16), 0, stream>>>(
            static_cast<const uint16_t*>(src_f16), src_w, src_h, channels,
            crop_x, crop_y, crop_w, crop_h,
            static_cast<uint16_t*>(dst_f16), dst_w, dst_h);
        return (cudaGetLastError() == cudaSuccess) ? 0 : -10;
    } catch (...) {
        return -99;
    }
}

FDIT_API int32_t fdit_edit_feather_mask_f32(
    const float* mask_in_f32,
    float* mask_out_f32,
    int32_t width, int32_t height,
    int32_t dilate_px, float feather_px,
    cudaStream_t stream)
{
    if (!mask_in_f32 || !mask_out_f32 || width <= 0 || height <= 0 ||
        width > kMaxImgDim || height > kMaxImgDim) return -1;
    if (dilate_px < 0 || dilate_px > 256 || !isfinite(feather_px) || feather_px < 0.0f) return -2;
    try {
        const int64_t n_px = static_cast<int64_t>(width) * height;
        const int32_t g_rad = (feather_px > 0.25f)
            ? std::min(128, static_cast<int32_t>(ceilf(fminf(fminf(feather_px, 128.0f) * 1.2f, 128.0f))))
            : 0;
        if (dilate_px == 0 && g_rad == 0) {
            uint32_t g = static_cast<uint32_t>(std::min<int64_t>((n_px + 255) / 256, 65535));
            edit_mask_sanitize_kernel<<<g, 256, 0, stream>>>(mask_in_f32, mask_out_f32, n_px);
            return (cudaGetLastError() == cudaSuccess) ? 0 : -10;
        }
        DevBuf tmp;
        if (tmp.alloc(static_cast<size_t>(n_px) * sizeof(float)) != cudaSuccess) return -3;
        float* tp = static_cast<float*>(tmp.ptr);
        const dim3 g2 = grid2d(width, height);
        const dim3 b2(16, 16);
        const float* cur_src = mask_in_f32;

        if (dilate_px > 0) {
            edit_mask_dilate_sep_kernel<false><<<g2, b2, 0, stream>>>(cur_src, tp, width, height, dilate_px);
            edit_mask_dilate_sep_kernel<true><<<g2, b2, 0, stream>>>(tp, mask_out_f32, width, height, dilate_px);
            cur_src = mask_out_f32;
        }
        if (g_rad > 0) {
            const float sig = fmaxf(feather_px / 2.5f, 0.35f);
            const float inv_2s2 = 1.0f / (2.0f * sig * sig);
            edit_mask_gauss_sep_kernel<false><<<g2, b2, 0, stream>>>(cur_src, tp, width, height, g_rad, inv_2s2);
            edit_mask_gauss_sep_kernel<true><<<g2, b2, 0, stream>>>(tp, mask_out_f32, width, height, g_rad, inv_2s2);
        }
        cudaError_t e = cudaStreamSynchronize(stream);
        return (e == cudaSuccess) ? 0 : -10;
    } catch (...) {
        return -99;
    }
}

FDIT_API int32_t fdit_edit_prepare_outpaint_f16(
    const void* src_rgb_f16,
    int32_t src_w, int32_t src_h,
    int32_t pad_l, int32_t pad_r, int32_t pad_t, int32_t pad_b,
    int32_t pad_mode,
    float solid_r, float solid_g, float solid_b,
    float feather_px, float blur_radius_px,
    void* dst_rgb_f16, float* dst_mask_f32,
    cudaStream_t stream)
{
    if (!src_rgb_f16 || !dst_rgb_f16 || src_rgb_f16 == dst_rgb_f16) return -1;
    if (src_w <= 0 || src_h <= 0 || pad_l < 0 || pad_r < 0 || pad_t < 0 || pad_b < 0) return -2;
    if (static_cast<int64_t>(src_w) + pad_l + pad_r > kMaxImgDim ||
        static_cast<int64_t>(src_h) + pad_t + pad_b > kMaxImgDim) return -2;
    if (pad_mode != FDIT_OUTPAINT_PAD_MIRROR_BLUR &&
        pad_mode != FDIT_OUTPAINT_PAD_SOLID &&
        pad_mode != FDIT_OUTPAINT_PAD_EDGE_HOLD) return -2;
    if (!isfinite(feather_px) || feather_px < 0.0f) return -2;
    try {
        const int32_t out_w = src_w + pad_l + pad_r;
        const int32_t out_h = src_h + pad_t + pad_b;
        auto h_to_u16 = [](float v) -> uint16_t {
            if (!isfinite(v)) v = 0.0f;
            if (v > kFp16Max) v = kFp16Max;
            if (v < -kFp16Max) v = -kFp16Max;
            __half h = __float2half_rn(v);
            uint16_t u = 0;
            memcpy(&u, &h, 2);
            return u;
        };
        const dim3 g2 = grid2d(out_w, out_h);
        const dim3 b2(16, 16);
        edit_outpaint_init_kernel<<<g2, b2, 0, stream>>>(
            static_cast<const uint16_t*>(src_rgb_f16), src_w, src_h,
            pad_l, pad_r, pad_t, pad_b, pad_mode,
            h_to_u16(solid_r), h_to_u16(solid_g), h_to_u16(solid_b),
            feather_px,
            static_cast<uint16_t*>(dst_rgb_f16), dst_mask_f32);
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) return -10;

        const bool has_pad = (pad_l > 0 || pad_r > 0 || pad_t > 0 || pad_b > 0);
        if (has_pad && pad_mode != FDIT_OUTPAINT_PAD_SOLID) {
            const float br = (isfinite(blur_radius_px) && blur_radius_px > 0.0f) ? blur_radius_px : 16.0f;
            const int32_t rad = std::min(64, std::max(1, static_cast<int32_t>(ceilf(fminf(br, 64.0f)))));
            const float sig = fmaxf(br / 2.2f, 0.5f);
            const float inv_2s2 = 1.0f / (2.0f * sig * sig);
            const int64_t n_px = static_cast<int64_t>(out_w) * out_h;
            const size_t rgb_b = static_cast<size_t>(n_px) * 3u * sizeof(float);
            DevBuf buf_a, buf_b;
            if (buf_a.alloc(rgb_b) != cudaSuccess || buf_b.alloc(rgb_b) != cudaSuccess) return -3;
            float* fa = static_cast<float*>(buf_a.ptr);
            float* fb = static_cast<float*>(buf_b.ptr);
            uint32_t g1 = static_cast<uint32_t>(std::min<int64_t>((n_px * 3LL + 255) / 256, 65535));
            edit_f16_to_f32_rgb_kernel<<<g1, 256, 0, stream>>>(static_cast<const uint16_t*>(dst_rgb_f16), fa, n_px);
            edit_outpaint_blur_outside_kernel<false><<<g2, b2, 0, stream>>>(fa, fb, out_w, out_h, rad, inv_2s2);
            edit_outpaint_blur_outside_kernel<true><<<g2, b2, 0, stream>>>(fb, fa, out_w, out_h, rad, inv_2s2);
            edit_outpaint_write_blurred_pad_kernel<<<g2, b2, 0, stream>>>(
                fa, static_cast<uint16_t*>(dst_rgb_f16), out_w, out_h, pad_l, pad_t, src_w, src_h);
            e = cudaStreamSynchronize(stream);
            if (e != cudaSuccess) return -10;
        }
        return 0;
    } catch (...) {
        return -99;
    }
}

FDIT_API size_t fdit_edit_laplacian_scratch_bytes(int32_t width, int32_t height, int32_t num_levels) {
    PyrPlan plan;
    if (!build_pyr_plan(width, height, num_levels, plan)) return 0u;
    return plan.total_bytes;
}

FDIT_API int32_t fdit_edit_laplacian_blend_f16(
    const void* base_rgb_f16,
    const void* edit_rgb_f16,
    const float* mask_f32,
    void* out_rgb_f16,
    int32_t width, int32_t height, int32_t num_levels,
    void* scratch_dev, size_t scratch_bytes,
    cudaStream_t stream)
{
    if (!base_rgb_f16 || !edit_rgb_f16 || !mask_f32 || !out_rgb_f16) return -1;
    PyrPlan p;
    if (!build_pyr_plan(width, height, num_levels, p)) return -2;
    try {
        DevBuf owned;
        uint8_t* ws = nullptr;
        bool own_ws = false;
        if (scratch_dev != nullptr) {
            if (scratch_bytes < p.total_bytes) return -2;
            if ((reinterpret_cast<std::uintptr_t>(scratch_dev) & 3u) != 0u) return -2;
            ws = static_cast<uint8_t*>(scratch_dev);
        } else {
            if (owned.alloc(p.total_bytes) != cudaSuccess) return -3;
            ws = static_cast<uint8_t*>(owned.ptr);
            own_ws = true;
        }

        auto pf = [ws](size_t off) -> float* { return reinterpret_cast<float*>(ws + off); };
        const int64_t px0 = static_cast<int64_t>(width) * height;
        const uint32_t g1_rgb = static_cast<uint32_t>(std::min<int64_t>((px0 * 3LL + 255) / 256, 65535));
        const uint32_t g1_px  = static_cast<uint32_t>(std::min<int64_t>((px0 + 255) / 256, 65535));

        /* Level 0: FP16 -> sanitized FP32. */
        edit_f16_to_f32_rgb_kernel<<<g1_rgb, 256, 0, stream>>>(static_cast<const uint16_t*>(base_rgb_f16), pf(p.off_gb[0]), px0);
        edit_f16_to_f32_rgb_kernel<<<g1_rgb, 256, 0, stream>>>(static_cast<const uint16_t*>(edit_rgb_f16), pf(p.off_ge[0]), px0);
        edit_mask_sanitize_kernel<<<g1_px, 256, 0, stream>>>(mask_f32, pf(p.off_gm[0]), px0);

        float* tmp_r0 = pf(p.off_tmp_rgb[0]);
        float* tmp_r1 = pf(p.off_tmp_rgb[1]);
        float* tmp_m  = pf(p.off_tmp_m);
        const dim3 b2(16, 16);

        /* Build Gaussian pyramids (base, edit, mask). */
        for (int32_t l = 0; l + 1 < p.L; ++l) {
            const int32_t sw = p.lw[l], sh = p.lh[l];
            const int32_t dw = p.lw[l + 1], dh = p.lh[l + 1];
            const dim3 gs = grid2d(sw, sh);
            const dim3 gd = grid2d(dw, dh);
            edit_pyr_blur_h_rgb_kernel<<<gs, b2, 0, stream>>>(pf(p.off_gb[l]), tmp_r0, sw, sh);
            edit_pyr_down_v_rgb_kernel<<<gd, b2, 0, stream>>>(tmp_r0, pf(p.off_gb[l + 1]), sw, sh, dw, dh);
            edit_pyr_blur_h_rgb_kernel<<<gs, b2, 0, stream>>>(pf(p.off_ge[l]), tmp_r0, sw, sh);
            edit_pyr_down_v_rgb_kernel<<<gd, b2, 0, stream>>>(tmp_r0, pf(p.off_ge[l + 1]), sw, sh, dw, dh);
            edit_pyr_blur_h_f32_kernel<<<gs, b2, 0, stream>>>(pf(p.off_gm[l]), tmp_m, sw, sh);
            edit_pyr_down_v_f32_kernel<<<gd, b2, 0, stream>>>(tmp_m, pf(p.off_gm[l + 1]), sw, sh, dw, dh);
        }

        /* Coarsest level blend into ping-pong slot 0. */
        const int32_t top = p.L - 1;
        const int64_t px_top = static_cast<int64_t>(p.lw[top]) * p.lh[top];
        const uint32_t g_top = static_cast<uint32_t>(std::min<int64_t>((px_top + 255) / 256, 65535));
        int cur_slot = 0;
        edit_pyr_blend_top_kernel<<<g_top, 256, 0, stream>>>(
            pf(p.off_gb[top]), pf(p.off_ge[top]), pf(p.off_gm[top]), tmp_r0, px_top);

        /* Bottom-up Laplacian pyramid collapse. */
        for (int32_t l = top - 1; l >= 0; --l) {
            float* rc = (cur_slot == 0) ? tmp_r0 : tmp_r1;
            float* rf = (cur_slot == 0) ? tmp_r1 : tmp_r0;
            edit_pyr_collapse_step_kernel<<<grid2d(p.lw[l], p.lh[l]), b2, 0, stream>>>(
                pf(p.off_gb[l]), pf(p.off_ge[l]),
                pf(p.off_gb[l + 1]), pf(p.off_ge[l + 1]),
                rc, pf(p.off_gm[l]), rf,
                p.lw[l], p.lh[l], p.lw[l + 1], p.lh[l + 1]);
            cur_slot ^= 1;
        }

        /* Final FP16 write with strict 0-ULP pixel lock where raw mask_f32 <= 0.0f! */
        const float* final_rec = (cur_slot == 0) ? tmp_r0 : tmp_r1;
        edit_pyr_finalize_f16_kernel<<<g1_px, 256, 0, stream>>>(
            static_cast<const uint16_t*>(base_rgb_f16),
            final_rec,
            mask_f32,
            static_cast<uint16_t*>(out_rgb_f16),
            px0);

        cudaError_t e = own_ws ? cudaStreamSynchronize(stream) : cudaGetLastError();
        return (e == cudaSuccess) ? 0 : -10;
    } catch (...) {
        return -99;
    }
}

FDIT_API int32_t fdit_edit_paste_roi_blend_f16(
    const void* base_rgb_f16,
    const void* edited_work_f16,
    const float* full_mask_f32,
    void* out_rgb_f16,
    int32_t img_w, int32_t img_h,
    const FditEditRoi* roi,
    int32_t num_levels,
    cudaStream_t stream)
{
    if (!base_rgb_f16 || !edited_work_f16 || !full_mask_f32 || !out_rgb_f16 || !roi) return -1;
    if (img_w <= 0 || img_h <= 0 || img_w > kMaxImgDim || img_h > kMaxImgDim) return -2;
    try {
        const size_t full_bytes = static_cast<size_t>(img_w) * static_cast<size_t>(img_h) * 3u * 2u;
        if (roi->has_mask == 0) {
            if (out_rgb_f16 != base_rgb_f16) {
                if (cudaMemcpyAsync(out_rgb_f16, base_rgb_f16, full_bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess)
                    return -10;
            }
            return 0;
        }
        /* Validate ROI and pyramid scratch size BEFORE mutating out_rgb_f16! */
        if (roi->crop_x < 0 || roi->crop_y < 0 || roi->crop_w <= 0 || roi->crop_h <= 0 ||
            roi->crop_x > img_w || roi->crop_w > img_w - roi->crop_x ||
            roi->crop_y > img_h || roi->crop_h > img_h - roi->crop_y ||
            roi->work_w <= 0 || roi->work_h <= 0 ||
            roi->work_w > kMaxImgDim || roi->work_h > kMaxImgDim) {
            return -2;
        }
        const size_t roi_px = static_cast<size_t>(roi->crop_w) * static_cast<size_t>(roi->crop_h);
        const size_t roi_rgb_b = roi_px * 3u * 2u;
        const size_t pyr_b = fdit_edit_laplacian_scratch_bytes(roi->crop_w, roi->crop_h, num_levels);
        if (pyr_b == 0) return -2;

        DevBuf d_base_roi, d_edit_roi, d_out_roi, d_mask_roi, d_pyr;
        if (d_base_roi.alloc(roi_rgb_b) != cudaSuccess ||
            d_edit_roi.alloc(roi_rgb_b) != cudaSuccess ||
            d_out_roi.alloc(roi_rgb_b)  != cudaSuccess ||
            d_mask_roi.alloc(roi_px * sizeof(float)) != cudaSuccess ||
            d_pyr.alloc(pyr_b) != cudaSuccess) {
            return -3;
        }
        if (out_rgb_f16 != base_rgb_f16) {
            if (cudaMemcpyAsync(out_rgb_f16, base_rgb_f16, full_bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess)
                return -10;
        }

        int32_t rc = fdit_edit_crop_resize_f16(
            base_rgb_f16, img_w, img_h, 3,
            roi->crop_x, roi->crop_y, roi->crop_w, roi->crop_h,
            d_base_roi.ptr, roi->crop_w, roi->crop_h, stream);
        if (rc != 0) { (void)cudaStreamSynchronize(stream); return rc; }

        rc = fdit_edit_crop_resize_f16(
            edited_work_f16, roi->work_w, roi->work_h, 3,
            0, 0, roi->work_w, roi->work_h,
            d_edit_roi.ptr, roi->crop_w, roi->crop_h, stream);
        if (rc != 0) { (void)cudaStreamSynchronize(stream); return rc; }

        const dim3 g2 = grid2d(roi->crop_w, roi->crop_h);
        edit_crop_mask_f32_kernel<<<g2, dim3(16, 16), 0, stream>>>(
            full_mask_f32, img_w, roi->crop_x, roi->crop_y, roi->crop_w, roi->crop_h,
            static_cast<float*>(d_mask_roi.ptr));

        rc = fdit_edit_laplacian_blend_f16(
            d_base_roi.ptr, d_edit_roi.ptr, static_cast<const float*>(d_mask_roi.ptr),
            d_out_roi.ptr, roi->crop_w, roi->crop_h, num_levels, d_pyr.ptr, pyr_b, stream);
        if (rc != 0) { (void)cudaStreamSynchronize(stream); return rc; }

        edit_write_roi_rgb_f16_kernel<<<g2, dim3(16, 16), 0, stream>>>(
            static_cast<const uint16_t*>(d_out_roi.ptr), roi->crop_w, roi->crop_h,
            static_cast<uint16_t*>(out_rgb_f16), img_w, roi->crop_x, roi->crop_y);

        return (cudaStreamSynchronize(stream) == cudaSuccess) ? 0 : -10;
    } catch (...) {
        return -99;
    }
}

} /* extern "C" */
