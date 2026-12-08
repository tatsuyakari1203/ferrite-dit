/*
 * Copyright 2026 Ferrite-DiT Contributors
 * SPDX-License-Identifier: MIT
 *
 * Wave FD-W10a: Native physical linear-light optical depth bokeh.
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
    /* Precomputed on host (blades >= 5): angular segment and cos(pi/n).
     * Keeps cosf() out of the kernel -> STACK:0. */
    float seg;
    float cos_half_seg;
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

/* Degree-6 Taylor cos around 0 (|x| <= seg/2 <= pi/5 -> abs err < 1.5e-4,
 * ~1e-7 for the default blades=6). Replaces libdevice cosf -> STACK:0. */
__device__ __forceinline__ float cos_taylor6(float x) {
    float x2 = x * x;
    return 1.0f + x2 * (-0.5f + x2 * (0.041666667f - x2 * 0.0013888889f));
}

/* Aperture iris weight for a sample at offset (dx,dy) inside a CoC disk of
 * radius r. blades >= 5 -> regular n-gon (circumradius 1) with a soft outer
 * edge; blades < 5 (incl. 0) -> circular. Mirrored by the host-side reference
 * in test_depth_bokeh.cpp within its 2e-4 tolerance. seg / cos_half_seg are
 * precomputed on host; angle wrap uses floorf (no fmodf/cosf libm calls). */
__device__ __forceinline__ float iris_weight(float dx, float dy, float r, int blades,
                                             float seg, float cos_half_seg) {
    float t2 = dx * dx + dy * dy;
    if (r <= 0.0f) return (t2 <= 1e-8f) ? 1.0f : 0.0f;
    float t = sqrtf(t2) / r;
    if (t > 1.0f) return 0.0f;
    float R = 1.0f;
    if (blades >= 5) {
        float ang = atan2f(dy, dx);
        float a = ang - seg * floorf(ang / seg);   /* wrap into [0, seg) */
        if (a < 0.0f) a += seg;
        else if (a >= seg) a -= seg;
        R = cos_half_seg / cos_taylor6(a - 0.5f * seg);
    }
    float u = smoothstep01((1.0f - t / R) / 0.4f);   /* soft edge over outer 40% */
    return u;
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
        float sw = 0.0f, sr = 0.0f, sg = 0.0f, sb = 0.0f;
        for (int dy = -rad; dy <= rad; ++dy) {
            int yy = y + dy;
            if (yy < 0) yy = 0; else if (yy >= h) yy = h - 1;
            for (int dx = -rad; dx <= rad; ++dx) {
                int xx = x + dx;
                if (xx < 0) xx = 0; else if (xx >= w) xx = w - 1;
                float dist = sqrtf((float)(dx * dx + dy * dy));
                if (dist > r + 1e-6f) continue;
                float wgt = iris_weight((float)dx, (float)dy, r, p.blades, p.seg, p.cos_half_seg);
                if (wgt <= 0.0f) continue;
                int q = yy * w + xx;
                /* Foreground-bleed occlusion guard: a sample BEHIND the target
                 * contributes only when its own CoC disk reaches the target. */
                float occ = (depth[q] <= depth[idx] + 1e-6f)
                          ? 1.0f
                          : ((fabsf(ws_coc[q]) + 1e-6f >= dist) ? 1.0f : 0.0f);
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
    if (p.blades >= 5) {
        float n = (float)p.blades;
        p.seg = 6.283185307179586f / n;
        p.cos_half_seg = cosf(3.141592653589793f / n);
    } else {
        p.seg = 0.0f;
        p.cos_half_seg = 1.0f;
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
