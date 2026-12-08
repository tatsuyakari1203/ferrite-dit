/*
 * Copyright 2026 Ferrite-DiT Contributors
 * SPDX-License-Identifier: MIT
 *
 * Wave FD-W10a: Native physical linear-light optical depth bokeh.
 * Wave FD-W12b: polygonal iris as an exact convex regular n-gon half-plane
 * intersection (precomputed edge normals; ZERO trig in the kernel inner loop).
 * Signed Circle-of-Confusion (CoC) from metric depth:
 *   coc = clamp((depth - focus_depth) / max(depth, 1e-4) * scale, -max_r, +max_r)
 * with scale = near_scale (depth < focus) or far_scale (depth > focus).
 * Strictly linear-light processing (optional sRGB decode/encode), specular
 * highlight boost above a luma threshold, polygonal aperture iris shaping
 * (blades >= 5; circular when 0), foreground-bleed occlusion guard (a sample
 * BEHIND the target pixel only contributes when its own CoC disk covers the
 * target -- background never bleeds over sharp nearer foreground), cat's-eye
 * optical vignette near frame corners, and an optional focus mask
 * (1.0 sharp in-focus, 0.0 deep bokeh).
 *
 * CUDA-Graph capture-safe: ZERO allocations inside fdit_depth_bokeh_apply_f32
 * when d_ws != NULL && ws_bytes >= fdit_depth_bokeh_ws_bytes(w, h) -- every
 * intermediate lives in the caller-provided device workspace.
 */

#include "fdit_depth.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>

namespace {

/* Max polygonal blade count supported by precomputed half-plane normals.
 * Larger counts fall back cleanly to the circular aperture. */
constexpr int MAX_SIDES = 32;

struct BokehParams {
    float focus_depth;
    float max_r;            /* aperture_radius_px */
    float near_scale;
    float far_scale;
    float highlight_gain;
    float highlight_thresh;
    int   blades;
    int   cats_eye;
    int   input_is_srgb;
    int   output_as_srgb;
    /* Polygonal aperture as an exact convex half-plane intersection (FD-W12b):
     * unit edge normals (nx[k], ny[k]) point from the disk center toward each
     * edge midpoint of the regular n-gon (circumradius 1), phase-matched to the
     * host reference iris in test_depth_bokeh.cpp (vertex on +x). Even blade
     * counts store only n/2 antipodal pairs -- evaluated with fabsf() -- odd
     * counts store all n. Both arrays are zero-padded to MAX_SIDES so the
     * kernel loop fully unrolls with constant parameter offsets (no dynamic
     * indexing -> STACK:0 LOCAL:0). inv_cos_half = 1 / cos(pi/n); poly == 0
     * selects the circular aperture (blades < 5 or > MAX_SIDES). Trivially
     * copyable POD passed by value. */
    int   poly;
    int   antipodal;
    float inv_cos_half;
    float nx[MAX_SIDES];
    float ny[MAX_SIDES];
};

__device__ __forceinline__ float srgb_to_lin(float c) {
    c = fminf(fmaxf(c, 0.0f), 1.0f);
    return (c <= 0.04045f) ? (c / 12.92f) : powf((c + 0.055f) / 1.055f, 2.4f);
}

__device__ __forceinline__ float lin_to_srgb(float c) {
    c = fminf(fmaxf(c, 0.0f), 1.0f);
    return (c <= 0.0031308f) ? (12.92f * c) : (1.055f * powf(c, 1.0f / 2.4f) - 0.055f);
}

__device__ __forceinline__ float smoothstep01(float v) {
    float t = fminf(fmaxf(v, 0.0f), 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

/* Fully unrolled projection max over N constant-offset normals. Anti selects
 * the antipodal-symmetric variant (fabsf over n/2 stored pairs). Zero-padded
 * entries contribute nothing to the max, so any N >= stored count is exact;
 * constant trip counts keep every nx/ny access at a compile-time offset. */
template <int N, bool Anti>
__device__ __forceinline__ float proj_max_n(float dx, float dy, const BokehParams& p) {
    float m = 0.0f;
#pragma unroll
    for (int k = 0; k < N; ++k) {
        float v = fmaf(dx, p.nx[k], dy * p.ny[k]);
        m = Anti ? fmaxf(m, fabsf(v)) : fmaxf(m, v);
    }
    return m;
}

/* Aperture iris weight for a sample at offset (dx,dy) inside a CoC disk of
 * radius r (caller guarantees r > 0). Regular n-gon (circumradius 1) with a
 * soft outer edge via an EXACT convex half-plane projection: the radial
 * distance to the n-gon boundary along (dx,dy) is apothem / max_k(proj_k), so
 * t/R == rs * max_k(dx*nx[k] + dy*ny[k]) with rs = inv_cos_half / r -- no
 * atan2f, no floorf, no trig, no sqrt for the polygon path. Even blade counts
 * exploit antipodal symmetry with fabsf() over n/2 normals; odd counts use all
 * n projections clamped at 0. Mirrors the host reference iris_weight in
 * test_depth_bokeh.cpp within its 2e-4 tolerance (~1e-7 actual). The projection
 * loop is tiered to the smallest power-of-two tier (4/8/16/32) covering the
 * STORED normals -- e.g. blades=6 antipodal stores only 3 normals and runs a
 * 4-iteration tier instead of wasting 29/32 iterations on zero padding.
 * blades < 5 (or > MAX_SIDES, poly == 0) -> circular aperture (R == 1). */
__device__ __forceinline__ float iris_weight(float dx, float dy, float rs, const BokehParams& p) {
    if (!p.poly)
        return smoothstep01((1.0f - sqrtf(dx * dx + dy * dy) * rs) / 0.4f);
    /* Stored-normal count: even blade counts store n/2 antipodal pairs,
     * odd counts store all n (poly == 1 => blades in [5, MAX_SIDES]). */
    const int kmax = p.antipodal ? (p.blades >> 1) : p.blades;
    float m;
    if (p.antipodal) {
        if      (kmax <= 4)       m = proj_max_n<4 , true >(dx, dy, p);
        else if (kmax <= 8)       m = proj_max_n<8 , true >(dx, dy, p);
        else if (kmax <= 16)      m = proj_max_n<16, true >(dx, dy, p);
        else                      m = proj_max_n<32, true >(dx, dy, p);
    } else {
        if      (kmax <= 4)       m = proj_max_n<4 , false>(dx, dy, p);
        else if (kmax <= 8)       m = proj_max_n<8 , false>(dx, dy, p);
        else if (kmax <= 16)      m = proj_max_n<16, false>(dx, dy, p);
        else                      m = proj_max_n<32, false>(dx, dy, p);
    }
    return smoothstep01((1.0f - m * rs) / 0.4f);   /* soft edge over outer 40% */
}

/* Signed CoC from metric depth (contract formula). Non-finite depth
 * (NaN/Inf from the depth head) contributes zero CoC. */
__device__ __forceinline__ float coc_of(float depth, const BokehParams& p) {
    if (!isfinite(depth)) return 0.0f;
    float dd = fmaxf(depth, 1e-4f);
    float scale = (depth < p.focus_depth) ? p.near_scale : p.far_scale;
    float coc = (depth - p.focus_depth) / dd * scale;
    return fminf(fmaxf(coc, -p.max_r), p.max_r);
}

/* Specular highlight boost factor (linear light, Rec.709 luma). */
__device__ __forceinline__ float highlight_factor(float lum, const BokehParams& p) {
    if (p.highlight_gain == 0.0f || p.highlight_thresh >= 1.0f) return 1.0f;
    return 1.0f + p.highlight_gain * smoothstep01((lum - p.highlight_thresh) / 0.2f);
}

/* Cat's-eye corner vignette factor (1.0 at center, <1 near frame corners). */
__device__ __forceinline__ float cats_eye_factor(int x, int y, int w, int h) {
    float hx = ((float)x + 0.5f) / (float)w - 0.5f;
    float hy = ((float)y + 0.5f) / (float)h - 0.5f;
    float dn = sqrtf(hx * hx + hy * hy) / 0.7071067811865476f;  /* ~1 at corners */
    return 1.0f - 0.45f * smoothstep01((dn - 0.62f) / 0.38f);
}

__global__ void k_bokeh_pre(const float* __restrict__ depth, const float* __restrict__ rgb,
                            float* __restrict__ ws_coc, float* __restrict__ ws_rgb,
                            float* __restrict__ mask_out, int n, BokehParams p) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float coc = coc_of(depth[idx], p);
    ws_coc[idx] = coc;
    if (mask_out) {
        mask_out[idx] = (p.max_r > 0.0f) ? fminf(fmaxf(1.0f - fabsf(coc) / p.max_r, 0.0f), 1.0f) : 1.0f;
    }
    float r = rgb[idx * 3], g = rgb[idx * 3 + 1], b = rgb[idx * 3 + 2];
    if (p.input_is_srgb) { r = srgb_to_lin(r); g = srgb_to_lin(g); b = srgb_to_lin(b); }
    ws_rgb[idx * 3] = r; ws_rgb[idx * 3 + 1] = g; ws_rgb[idx * 3 + 2] = b;
}

__global__ void k_bokeh_gather(const float* __restrict__ depth, const float* __restrict__ ws_coc,
                               const float* __restrict__ ws_rgb, float* __restrict__ out_rgb,
                               int w, int h, BokehParams p) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= w * h) return;
    int y = idx / w, x = idx % w;
    float r = fabsf(ws_coc[idx]);
    float cr, cg, cb;
    if (r < 0.5f) {
        /* In-focus (or sub-pixel CoC): preserve the source pixel exactly. */
        cr = ws_rgb[idx * 3]; cg = ws_rgb[idx * 3 + 1]; cb = ws_rgb[idx * 3 + 2];
    } else {
        int rad = (int)ceilf(r);
        float rr = r * r;                  /* squared radius: reject before sqrtf */
        float rs = p.inv_cos_half / r;     /* per-pixel half-plane projection scale */
        float sw = 0.0f, sr = 0.0f, sg = 0.0f, sb = 0.0f;
        for (int dy = -rad; dy <= rad; ++dy) {
            int yy = y + dy;
            if (yy < 0) yy = 0; else if (yy >= h) yy = h - 1;
            for (int dx = -rad; dx <= rad; ++dx) {
                int xx = x + dx;
                if (xx < 0) xx = 0; else if (xx >= w) xx = w - 1;
                float t2 = static_cast<float>(dx * dx + dy * dy);
                if (t2 > rr) continue;     /* squared check BEFORE any sqrtf */
                float wgt = iris_weight(static_cast<float>(dx), static_cast<float>(dy), rs, p);
                if (wgt <= 0.0f) continue;
                int q = yy * w + xx;
                /* Foreground-bleed occlusion guard: a sample BEHIND the target
                 * contributes only when its own CoC disk reaches the target.
                 * Squared comparison avoids sqrtf entirely (both sides >= 0). */
                float cocc = fabsf(ws_coc[q]) + 1e-6f;
                float occ = (depth[q] <= depth[idx] + 1e-6f)
                          ? 1.0f
                          : ((cocc * cocc >= t2) ? 1.0f : 0.0f);
                if (occ <= 0.0f) continue;
                sw += wgt;
                sr += wgt * ws_rgb[q * 3];
                sg += wgt * ws_rgb[q * 3 + 1];
                sb += wgt * ws_rgb[q * 3 + 2];
            }
        }
        if (sw <= 0.0f) {
            cr = ws_rgb[idx * 3]; cg = ws_rgb[idx * 3 + 1]; cb = ws_rgb[idx * 3 + 2];
        } else {
            cr = sr / sw; cg = sg / sw; cb = sb / sw;
        }
    }
    /* Specular highlight boost + cat's-eye vignette + optional sRGB encode
     * (all scalar locals -- keeps the kernel STACK:0 LOCAL:0). */
    float hf = highlight_factor(0.2126f * cr + 0.7152f * cg + 0.0722f * cb, p);
    cr *= hf; cg *= hf; cb *= hf;
    if (p.cats_eye) {
        float vf = cats_eye_factor(x, y, w, h);
        cr *= vf; cg *= vf; cb *= vf;
    }
    if (p.output_as_srgb) {
        cr = lin_to_srgb(cr); cg = lin_to_srgb(cg); cb = lin_to_srgb(cb);
    }
    out_rgb[idx * 3] = cr; out_rgb[idx * 3 + 1] = cg; out_rgb[idx * 3 + 2] = cb;
}

inline int ceildiv(int a, int b) { return (a + b - 1) / b; }

} /* namespace */

/* ---------------------------------------------------------------------- */
/* Public API                                                              */
/* ---------------------------------------------------------------------- */

FDIT_API void fdit_depth_bokeh_default_config(FditDepthBokehConfig* cfg) {
    if (!cfg) return;
    cfg->focus_depth = 2.0f;
    cfg->aperture_radius_px = 18.0f;
    cfg->near_scale = 18.0f;
    cfg->far_scale = 24.0f;
    cfg->blades = 6;
    cfg->highlight_gain = 1.5f;
    cfg->highlight_thresh = 0.8f;
    cfg->cats_eye = 1;
    cfg->input_is_srgb = 1;
    cfg->output_as_srgb = 1;
}

FDIT_API size_t fdit_depth_bokeh_ws_bytes(int w, int h) {
    if (w <= 0 || h <= 0) return 0;
    return static_cast<size_t>(w) * static_cast<size_t>(h) * 4u * sizeof(float);
}

FDIT_API int fdit_depth_bokeh_apply_f32(
    const float* d_in_rgb, const float* d_depth_f32, float* d_out_rgb,
    float* d_out_focus_mask_opt, int w, int h, const FditDepthBokehConfig* cfg,
    void* d_ws, size_t ws_bytes, void* cuda_stream) {
    if (!d_in_rgb || !d_depth_f32 || !d_out_rgb || !cfg || w <= 0 || h <= 0)
        return FDIT_DEPTH_ERR_ARG;
    if (!std::isfinite(cfg->aperture_radius_px) || cfg->aperture_radius_px > 128.0f ||
        !std::isfinite(cfg->focus_depth) || !std::isfinite(cfg->near_scale) ||
        !std::isfinite(cfg->far_scale))
        return FDIT_DEPTH_ERR_ARG;
    size_t need = fdit_depth_bokeh_ws_bytes(w, h);
    if (!d_ws || ws_bytes < need) return FDIT_DEPTH_ERR_WS;   /* zero-alloc contract */

    cudaStream_t st = reinterpret_cast<cudaStream_t>(cuda_stream);
    BokehParams p;
    p.focus_depth = cfg->focus_depth;
    p.max_r = (cfg->aperture_radius_px > 0.0f) ? cfg->aperture_radius_px : 0.0f;
    p.near_scale = cfg->near_scale;
    p.far_scale = cfg->far_scale;
    p.highlight_gain = cfg->highlight_gain;
    p.highlight_thresh = cfg->highlight_thresh;
    p.blades = cfg->blades;
    p.cats_eye = cfg->cats_eye ? 1 : 0;
    p.input_is_srgb = cfg->input_is_srgb ? 1 : 0;
    p.output_as_srgb = cfg->output_as_srgb ? 1 : 0;
    /* Precompute polygonal half-plane data on host (FD-W12b): unit edge
     * normals toward each edge midpoint of the regular n-gon, phase-matched to
     * the host reference (vertex on +x). Even blade counts store n/2 antipodal
     * pairs (kernel evaluates fabsf); odd counts store all n. Zero-pad to
     * MAX_SIDES; blades outside [5, MAX_SIDES] fall back cleanly to circular. */
    const bool poly = (cfg->blades >= 5 && cfg->blades <= MAX_SIDES);
    p.poly = poly ? 1 : 0;
    p.antipodal = 0;
    p.inv_cos_half = 1.0f;
    for (int k = 0; k < MAX_SIDES; ++k) { p.nx[k] = 0.0f; p.ny[k] = 0.0f; }
    if (poly) {
        const int n = cfg->blades;
        const float seg = 6.283185307179586f / static_cast<float>(n);
        const int half = ((n % 2) == 0) ? n / 2 : n;   /* antipodal symmetry for even n */
        p.antipodal = ((n % 2) == 0) ? 1 : 0;
        p.inv_cos_half = 1.0f / cosf(3.141592653589793f / static_cast<float>(n));
        for (int k = 0; k < half; ++k) {
            const float ang = (static_cast<float>(k) + 0.5f) * seg;   /* edge-midpoint dir */
            p.nx[k] = cosf(ang);
            p.ny[k] = sinf(ang);
        }
    }

    const int n = w * h;
    float* ws_coc = reinterpret_cast<float*>(d_ws);
    float* ws_rgb = ws_coc + static_cast<size_t>(n);

    k_bokeh_pre<<<ceildiv(n, 256), 256, 0, st>>>(
        d_depth_f32, d_in_rgb, ws_coc, ws_rgb, d_out_focus_mask_opt, n, p);
    k_bokeh_gather<<<ceildiv(n, 256), 256, 0, st>>>(
        d_depth_f32, ws_coc, ws_rgb, d_out_rgb, w, h, p);

    return (cudaGetLastError() == cudaSuccess) ? FDIT_DEPTH_OK : FDIT_DEPTH_ERR_CUDA;
}
