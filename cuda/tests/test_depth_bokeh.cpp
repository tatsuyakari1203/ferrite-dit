/*
 * Copyright 2026 Ferrite-DiT Contributors
 * SPDX-License-Identifier: MIT
 *
 * Wave FD-W10a test suite: physical linear-light optical depth bokeh
 * invariants + live MoGe-2-ViT-S metric depth/normal/mask accuracy against
 * the verified PyTorch reference outputs in /tmp/moge2_gt_ref/.
 *
 * CUDA test hygiene: host vectors are NEVER passed to kernels directly (always
 * cudaMalloc + cudaMemcpyHostToDevice), every cudaMemcpy byte count is
 * multiplied by sizeof(T), device output buffers are poisoned/zeroed before
 * CUDA-Graph capture & replay, cudaMemGetInfo deltas are asserted only after a
 * warm-up cycle, and NaN checks use std::isnan with uint32_t bit comparison.
 */

#include "fdit_depth.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void chk(bool cond, const char* msg) {
    if (cond) { ++g_pass; std::printf("  [PASS] %s\n", msg); }
    else      { ++g_fail; std::printf("  [FAIL] %s\n", msg); }
}

bool file_exists(const char* p) {
    std::ifstream f(p);
    return f.good();
}

bool has_gpu() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

size_t gpu_used_bytes() {
    (void)cudaDeviceSynchronize();
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    return total_b - free_b;
}

bool read_bin(const char* path, std::vector<float>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.good()) return false;
    size_t sz = static_cast<size_t>(f.tellg());
    f.seekg(0);
    out.resize(sz / sizeof(float));
    if (sz == 0 || f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(sz)).gcount() != static_cast<int>(sz))
        return false;
    return true;
}

/* Deterministic pseudo-random in [0,1). */
float det_rand(int x, int y, int seed) {
    uint32_t h = static_cast<uint32_t>(x) * 73856093u ^
                 static_cast<uint32_t>(y) * 19349663u ^
                 static_cast<uint32_t>(seed) * 83492791u;
    h ^= h >> 16u; h *= 0x7FEB352Du; h ^= h >> 15u; h *= 0x846CA68Bu; h ^= h >> 16u;
    return static_cast<float>(h & 0xFFFFFFu) / 16777216.0f;
}

/* NaN census: count NaN pixels via std::isnan and verify none carry the poison
 * bit pattern (compared as uint32_t). */
struct NanCensus { size_t nan_count = 0; size_t poison_bits = 0; };
NanCensus census(const float* data, size_t n) {
    NanCensus c;
    for (size_t i = 0; i < n; ++i) {
        if (std::isnan(data[i])) ++c.nan_count;      /* never `x != NAN` */
        uint32_t bits = 0;
        std::memcpy(&bits, &data[i], sizeof(float));
        if (bits == 0xFFFFFFFFu) ++c.poison_bits;   /* cudaMemset(0xFF) poison pattern */
    }
    return c;
}

/* ------------------------------------------------------------------ */
/* Host reference bokeh (mirrors k_bokeh_* exactly; gain=0/cats_eye=0/ */
/* sRGB off so finish_pixel is the identity).                          */
/* ------------------------------------------------------------------ */

float host_iris(float dx, float dy, float r, int blades) {
    float t2 = dx * dx + dy * dy;
    if (r <= 0.0f) return (t2 <= 1e-8f) ? 1.0f : 0.0f;
    float t = sqrtf(t2) / r;
    if (t > 1.0f) return 0.0f;
    float R = 1.0f;
    if (blades >= 5) {
        float n = (float)blades;
        float seg = 6.283185307179586f / n;
        float ang = atan2f(dy, dx);
        float a = fmodf(ang, seg);
        if (a < 0.0f) a += seg;
        R = cosf(3.141592653589793f / n) / cosf(a - 0.5f * seg);
    }
    float u = (1.0f - t / R) / 0.4f;
    u = fminf(fmaxf(u, 0.0f), 1.0f);
    return u * u * (3.0f - 2.0f * u);
}

float host_coc(float depth, const FditDepthBokehConfig& cfg) {
    float dd = fmaxf(depth, 1e-4f);
    float scale = (depth < cfg.focus_depth) ? cfg.near_scale : cfg.far_scale;
    float coc = (depth - cfg.focus_depth) / dd * scale;
    return fminf(fmaxf(coc, -cfg.aperture_radius_px), cfg.aperture_radius_px);
}

void host_bokeh(const std::vector<float>& rgb, const std::vector<float>& depth,
                std::vector<float>& out, int w, int h, const FditDepthBokehConfig& cfg) {
    out.assign(static_cast<size_t>(w) * h * 3, 0.0f);
    std::vector<float> coc(static_cast<size_t>(w) * h);
    for (int i = 0; i < w * h; ++i) coc[i] = host_coc(depth[i], cfg);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            int idx = y * w + x;
            float r = fabsf(coc[idx]);
            float cr, cg, cb;
            if (r < 0.5f) {
                cr = rgb[idx * 3]; cg = rgb[idx * 3 + 1]; cb = rgb[idx * 3 + 2];
            } else {
                int rad = static_cast<int>(ceilf(r));
                float sw = 0.0f, sr = 0.0f, sg = 0.0f, sb = 0.0f;
                for (int dy = -rad; dy <= rad; ++dy) {
                    int yy = y + dy;
                    if (yy < 0) yy = 0; else if (yy >= h) yy = h - 1;
                    for (int dx = -rad; dx <= rad; ++dx) {
                        int xx = x + dx;
                        if (xx < 0) xx = 0; else if (xx >= w) xx = w - 1;
                        float dist = sqrtf(static_cast<float>(dx * dx + dy * dy));
                        if (dist > r + 1e-6f) continue;
                        float wgt = host_iris(static_cast<float>(dx), static_cast<float>(dy), r, cfg.blades);
                        if (wgt <= 0.0f) continue;
                        int q = yy * w + xx;
                        float occ = (depth[q] <= depth[idx] + 1e-6f)
                                  ? 1.0f
                                  : ((fabsf(coc[q]) + 1e-6f >= dist) ? 1.0f : 0.0f);
                        if (occ <= 0.0f) continue;
                        sw += wgt;
                        sr += wgt * rgb[q * 3];
                        sg += wgt * rgb[q * 3 + 1];
                        sb += wgt * rgb[q * 3 + 2];
                    }
                }
                if (sw <= 0.0f) {
                    cr = rgb[idx * 3]; cg = rgb[idx * 3 + 1]; cb = rgb[idx * 3 + 2];
                } else {
                    cr = sr / sw; cg = sg / sw; cb = sb / sw;
                }
            }
            out[idx * 3] = cr; out[idx * 3 + 1] = cg; out[idx * 3 + 2] = cb;
        }
    }
}

/* ------------------------------------------------------------------ */
/* Part A: bokeh physical invariants                                    */
/* ------------------------------------------------------------------ */

struct DevBufs {
    float* rgb = nullptr;    /* [n*3] device */
    float* depth = nullptr;  /* [n] device   */
    float* out = nullptr;    /* [n*3] device */
    float* mask = nullptr;   /* [n] device   */
    float* ws = nullptr;     /* workspace    */
    int w = 0, h = 0;
};

bool alloc_dev(DevBufs& b, int w, int h) {
    b.w = w; b.h = h;
    size_t n = static_cast<size_t>(w) * h;
    if (cudaMalloc(reinterpret_cast<void**>(&b.rgb), n * 3 * sizeof(float)) != cudaSuccess) return false;
    if (cudaMalloc(reinterpret_cast<void**>(&b.depth), n * sizeof(float)) != cudaSuccess) return false;
    if (cudaMalloc(reinterpret_cast<void**>(&b.out), n * 3 * sizeof(float)) != cudaSuccess) return false;
    if (cudaMalloc(reinterpret_cast<void**>(&b.mask), n * sizeof(float)) != cudaSuccess) return false;
    if (cudaMalloc(reinterpret_cast<void**>(&b.ws), fdit_depth_bokeh_ws_bytes(w, h)) != cudaSuccess) return false;
    return true;
}

void free_dev(DevBufs& b) {
    if (b.rgb) (void)cudaFree(b.rgb);
    if (b.depth) (void)cudaFree(b.depth);
    if (b.out) (void)cudaFree(b.out);
    if (b.mask) (void)cudaFree(b.mask);
    if (b.ws) (void)cudaFree(b.ws);
    b.rgb = b.depth = b.out = b.mask = b.ws = nullptr;
}

void test_identity_zero_aperture() {
    std::printf("== bokeh: identity at aperture_radius_px=0 ==\n");
    const int W = 64, H = 48;
    std::vector<float> h_rgb(static_cast<size_t>(W) * H * 3), h_depth(static_cast<size_t>(W) * H);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            size_t i = static_cast<size_t>(y) * W + x;
            h_rgb[i * 3] = det_rand(x, y, 1);
            h_rgb[i * 3 + 1] = det_rand(x, y, 2);
            h_rgb[i * 3 + 2] = det_rand(x, y, 3);
            h_depth[i] = 0.3f + 9.0f * det_rand(x, y, 4);
        }
    DevBufs b;
    chk(alloc_dev(b, W, H), "cudaMalloc device buffers (bytes = n * sizeof(float))");
    chk(cudaMemcpy(b.rgb, h_rgb.data(), h_rgb.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
        "H2D rgb (byte count * sizeof(float))");
    chk(cudaMemcpy(b.depth, h_depth.data(), h_depth.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
        "H2D depth (byte count * sizeof(float))");
    FditDepthBokehConfig cfg;
    fdit_depth_bokeh_default_config(&cfg);
    cfg.aperture_radius_px = 0.0f;
    cfg.highlight_gain = 0.0f;
    cfg.cats_eye = 0;
    cfg.input_is_srgb = 0;
    cfg.output_as_srgb = 0;
    int rc = fdit_depth_bokeh_apply_f32(b.rgb, b.depth, b.out, b.mask, W, H, &cfg,
                                        b.ws, fdit_depth_bokeh_ws_bytes(W, H), nullptr);
    chk(rc == FDIT_DEPTH_OK, "apply_f32 returns OK");
    std::vector<float> h_out(static_cast<size_t>(W) * H * 3), h_mask(static_cast<size_t>(W) * H);
    chk(cudaMemcpy(h_out.data(), b.out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
        "D2H out (byte count * sizeof(float))");
    chk(cudaMemcpy(h_mask.data(), b.mask, h_mask.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
        "D2H mask (byte count * sizeof(float))");
    bool exact = true;
    for (size_t i = 0; i < h_rgb.size(); ++i) if (h_out[i] != h_rgb[i]) { exact = false; break; }
    chk(exact, "aperture=0 => bit-exact identity pass-through (linear in/out)");
    bool mask_one = true;
    for (float m : h_mask) if (m != 1.0f) { mask_one = false; break; }
    chk(mask_one, "aperture=0 => focus_mask all 1.0");
    free_dev(b);
}

void test_in_focus_sharp() {
    std::printf("== bokeh: in-focus sharp preservation ==\n");
    const int W = 48, H = 48;
    std::vector<float> h_rgb(static_cast<size_t>(W) * H * 3), h_depth(static_cast<size_t>(W) * H);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            size_t i = static_cast<size_t>(y) * W + x;
            h_rgb[i * 3] = det_rand(x, y, 5);
            h_rgb[i * 3 + 1] = det_rand(x, y, 6);
            h_rgb[i * 3 + 2] = det_rand(x, y, 7);
            /* left half in focus (depth == focus_depth), right half far */
            h_depth[i] = (x < W / 2) ? 2.0f : 9.0f;
        }
    DevBufs b;
    chk(alloc_dev(b, W, H), "cudaMalloc device buffers");
    chk(cudaMemcpy(b.rgb, h_rgb.data(), h_rgb.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "H2D rgb");
    chk(cudaMemcpy(b.depth, h_depth.data(), h_depth.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "H2D depth");
    FditDepthBokehConfig cfg;
    fdit_depth_bokeh_default_config(&cfg);
    cfg.aperture_radius_px = 10.0f;
    cfg.highlight_gain = 0.0f;
    cfg.cats_eye = 0;
    cfg.input_is_srgb = 0;
    cfg.output_as_srgb = 0;
    int rc = fdit_depth_bokeh_apply_f32(b.rgb, b.depth, b.out, b.mask, W, H, &cfg,
                                        b.ws, fdit_depth_bokeh_ws_bytes(W, H), nullptr);
    chk(rc == FDIT_DEPTH_OK, "apply_f32 returns OK");
    std::vector<float> h_out(static_cast<size_t>(W) * H * 3), h_mask(static_cast<size_t>(W) * H);
    chk(cudaMemcpy(h_out.data(), b.out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H out");
    chk(cudaMemcpy(h_mask.data(), b.mask, h_mask.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H mask");
    bool sharp_exact = true;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W / 2; ++x) {
            size_t i = static_cast<size_t>(y) * W + x;
            if (h_out[i * 3] != h_rgb[i * 3] || h_out[i * 3 + 1] != h_rgb[i * 3 + 1] ||
                h_out[i * 3 + 2] != h_rgb[i * 3 + 2]) { sharp_exact = false; break; }
        }
    chk(sharp_exact, "depth == focus_depth => bit-exact sharp preservation");
    bool mask_sharp = true;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W / 2; ++x)
            if (h_mask[static_cast<size_t>(y) * W + x] != 1.0f) { mask_sharp = false; break; }
    chk(mask_sharp, "in-focus pixels have focus_mask == 1.0");
    /* far half must actually blur: some pixel differs from its source */
    bool blurred = false;
    for (int y = 1; y < H - 1 && !blurred; ++y)
        for (int x = W / 2 + 1; x < W - 1; ++x) {
            size_t i = static_cast<size_t>(y) * W + x;
            if (fabsf(h_out[i * 3] - h_rgb[i * 3]) > 1e-4f) { blurred = true; break; }
        }
    chk(blurred, "far-side pixels are blurred (CoC > 0)");
    free_dev(b);
}

void test_energy_conservation_and_highlight() {
    std::printf("== bokeh: out-of-focus blur + highlight energy conservation ==\n");
    const int W = 64, H = 64;
    std::vector<float> h_rgb(static_cast<size_t>(W) * H * 3), h_depth(static_cast<size_t>(W) * H);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            size_t i = static_cast<size_t>(y) * W + x;
            /* uniform color + varying depth: normalized gather must preserve it */
            h_rgb[i * 3] = 0.4f; h_rgb[i * 3 + 1] = 0.4f; h_rgb[i * 3 + 2] = 0.4f;
            h_depth[i] = 0.5f + 11.0f * det_rand(x, y, 8);
        }
    DevBufs b;
    chk(alloc_dev(b, W, H), "cudaMalloc device buffers");
    chk(cudaMemcpy(b.rgb, h_rgb.data(), h_rgb.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "H2D rgb");
    chk(cudaMemcpy(b.depth, h_depth.data(), h_depth.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "H2D depth");
    FditDepthBokehConfig cfg;
    fdit_depth_bokeh_default_config(&cfg);
    cfg.aperture_radius_px = 12.0f;
    cfg.highlight_gain = 0.0f;
    cfg.cats_eye = 0;
    cfg.input_is_srgb = 0;
    cfg.output_as_srgb = 0;
    int rc = fdit_depth_bokeh_apply_f32(b.rgb, b.depth, b.out, b.mask, W, H, &cfg,
                                        b.ws, fdit_depth_bokeh_ws_bytes(W, H), nullptr);
    chk(rc == FDIT_DEPTH_OK, "apply_f32 returns OK");
    std::vector<float> h_out(static_cast<size_t>(W) * H * 3);
    chk(cudaMemcpy(h_out.data(), b.out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H out");
    double e_in = 0.0, e_out = 0.0;
    bool uniform = true;
    for (size_t i = 0; i < h_rgb.size(); ++i) {
        e_in += h_rgb[i]; e_out += h_out[i];
        if (fabsf(h_out[i] - 0.4f) > 1e-5f) uniform = false;
    }
    chk(uniform, "uniform-color scene stays uniform under blur (convex gather)");
    chk(fabs(e_out - e_in) <= 1e-3 * e_in, "total RGB energy conserved within 0.1%");

    /* Highlight boost: gain=0 vs gain=g on the same scene; per-pixel relation
     * out_g = out_0 * (1 + g * smoothstep((lum_0 - thresh)/0.2)). */
    const float g_gain = 2.0f, g_thresh = 0.8f;
    std::vector<float> h_out0(static_cast<size_t>(W) * H * 3);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            size_t i = static_cast<size_t>(y) * W + x;
            h_rgb[i * 3] = 0.9f; h_rgb[i * 3 + 1] = 0.9f; h_rgb[i * 3 + 2] = 0.75f;   /* luma ~0.87 */
        }
    chk(cudaMemcpy(b.rgb, h_rgb.data(), h_rgb.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "H2D rgb (bright)");
    cfg.highlight_gain = 0.0f;
    rc = fdit_depth_bokeh_apply_f32(b.rgb, b.depth, b.out, b.mask, W, H, &cfg, b.ws, fdit_depth_bokeh_ws_bytes(W, H), nullptr);
    chk(rc == FDIT_DEPTH_OK, "apply_f32 (gain=0) OK");
    chk(cudaMemcpy(h_out0.data(), b.out, h_out0.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H out (gain=0)");
    cfg.highlight_gain = g_gain;
    rc = fdit_depth_bokeh_apply_f32(b.rgb, b.depth, b.out, b.mask, W, H, &cfg, b.ws, fdit_depth_bokeh_ws_bytes(W, H), nullptr);
    chk(rc == FDIT_DEPTH_OK, "apply_f32 (gain=2) OK");
    std::vector<float> h_outg(static_cast<size_t>(W) * H * 3);
    chk(cudaMemcpy(h_outg.data(), b.out, h_outg.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H out (gain=2)");
    bool boost_ok = true;
    for (size_t i = 0; i < h_out0.size(); i += 3) {
        float r0 = h_out0[i], g0 = h_out0[i + 1], b0 = h_out0[i + 2];
        float lum = 0.2126f * r0 + 0.7152f * g0 + 0.0722f * b0;
        float u = (lum - g_thresh) / 0.2f;
        u = fminf(fmaxf(u, 0.0f), 1.0f);
        float f = 1.0f + g_gain * (u * u * (3.0f - 2.0f * u));
        if (fabsf(h_outg[i] - r0 * f) > 2e-4f || fabsf(h_outg[i + 1] - g0 * f) > 2e-4f ||
            fabsf(h_outg[i + 2] - b0 * f) > 2e-4f) { boost_ok = false; break; }
    }
    chk(boost_ok, "highlight boost factor = 1 + gain*smoothstep(luma) applied exactly");
    free_dev(b);
}

void test_occlusion_guard() {
    std::printf("== bokeh: foreground-bleed occlusion guard ==\n");
    const int W = 96, H = 64;
    std::vector<float> h_rgb(static_cast<size_t>(W) * H * 3), h_depth(static_cast<size_t>(W) * H);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            size_t i = static_cast<size_t>(y) * W + x;
            bool fg = (x >= 32 && x < 64 && y >= 16 && y < 48);   /* sharp foreground patch */
            h_rgb[i * 3] = fg ? 0.95f : 0.15f;
            h_rgb[i * 3 + 1] = fg ? 0.95f : 0.15f;
            h_rgb[i * 3 + 2] = fg ? 0.95f : 0.15f;
            h_depth[i] = fg ? 2.0f : 8.0f;   /* fg at focus (coc=0), bg far (coc>0) */
        }
    DevBufs b;
    chk(alloc_dev(b, W, H), "cudaMalloc device buffers");
    chk(cudaMemcpy(b.rgb, h_rgb.data(), h_rgb.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "H2D rgb");
    chk(cudaMemcpy(b.depth, h_depth.data(), h_depth.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "H2D depth");
    FditDepthBokehConfig cfg;
    fdit_depth_bokeh_default_config(&cfg);
    cfg.aperture_radius_px = 8.0f;
    cfg.highlight_gain = 0.0f;
    cfg.cats_eye = 0;
    cfg.input_is_srgb = 0;
    cfg.output_as_srgb = 0;
    int rc = fdit_depth_bokeh_apply_f32(b.rgb, b.depth, b.out, b.mask, W, H, &cfg,
                                        b.ws, fdit_depth_bokeh_ws_bytes(W, H), nullptr);
    chk(rc == FDIT_DEPTH_OK, "apply_f32 returns OK");
    std::vector<float> h_out(static_cast<size_t>(W) * H * 3);
    chk(cudaMemcpy(h_out.data(), b.out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H out");
    /* Guard: sharp nearer foreground NEVER receives background bleed. */
    bool fg_exact = true;
    for (int y = 16; y < 48; ++y)
        for (int x = 32; x < 64; ++x) {
            size_t i = static_cast<size_t>(y) * W + x;
            if (h_out[i * 3] != 0.95f || h_out[i * 3 + 1] != 0.95f || h_out[i * 3 + 2] != 0.95f) {
                fg_exact = false; break;
            }
        }
    chk(fg_exact, "sharp foreground patch stays bit-exact (no background bleed)");
    /* Foreground legitimately bleeds OVER background near the boundary. */
    bool bleed = false;
    for (int y = 16; y < 48 && !bleed; ++y) {
        size_t i = static_cast<size_t>(y) * W + 30;   /* just outside the patch */
        if (h_out[i * 3] > 0.15f + 1e-3f) bleed = true;
    }
    chk(bleed, "foreground bleeds over adjacent background (allowed direction)");
    free_dev(b);
}

void test_focus_mask_range() {
    std::printf("== bokeh: focus_mask range [0,1] ==\n");
    const int W = 64, H = 64;
    std::vector<float> h_rgb(static_cast<size_t>(W) * H * 3, 0.5f), h_depth(static_cast<size_t>(W) * H);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            size_t i = static_cast<size_t>(y) * W + x;
            float d = det_rand(x, y, 9);
            h_depth[i] = (d < 0.33f) ? 2.0f : (d < 0.66f ? 1.2f : 12.0f);
        }
    DevBufs b;
    chk(alloc_dev(b, W, H), "cudaMalloc device buffers");
    chk(cudaMemcpy(b.rgb, h_rgb.data(), h_rgb.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "H2D rgb");
    chk(cudaMemcpy(b.depth, h_depth.data(), h_depth.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "H2D depth");
    FditDepthBokehConfig cfg;
    fdit_depth_bokeh_default_config(&cfg);
    cfg.aperture_radius_px = 8.0f;
    cfg.highlight_gain = 0.0f;
    cfg.cats_eye = 0;
    cfg.input_is_srgb = 0;
    cfg.output_as_srgb = 0;
    int rc = fdit_depth_bokeh_apply_f32(b.rgb, b.depth, b.out, b.mask, W, H, &cfg,
                                        b.ws, fdit_depth_bokeh_ws_bytes(W, H), nullptr);
    chk(rc == FDIT_DEPTH_OK, "apply_f32 returns OK");
    std::vector<float> h_mask(static_cast<size_t>(W) * H);
    chk(cudaMemcpy(h_mask.data(), b.mask, h_mask.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H mask");
    bool in_range = true, sharp_one = true, deep_zero = true;
    for (size_t i = 0; i < h_mask.size(); ++i) {
        if (!(h_mask[i] >= 0.0f && h_mask[i] <= 1.0f)) in_range = false;
        if (h_depth[i] == 2.0f && h_mask[i] != 1.0f) sharp_one = false;
        if (h_depth[i] == 12.0f && h_mask[i] > 0.15f) deep_zero = false;
    }
    chk(in_range, "focus_mask within [0,1] everywhere");
    chk(sharp_one, "in-focus pixels => mask 1.0");
    chk(deep_zero, "deep-bokeh pixels => mask ~0 (< 0.15)");
    free_dev(b);
}

void test_host_reference() {
    std::printf("== bokeh: device output vs host reference (iris + occlusion) ==\n");
    const int W = 43, H = 37;
    std::vector<float> h_rgb(static_cast<size_t>(W) * H * 3), h_depth(static_cast<size_t>(W) * H);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            size_t i = static_cast<size_t>(y) * W + x;
            float d = det_rand(x, y, 11);
            h_depth[i] = (d < 0.25f) ? 2.0f : (d < 0.5f ? 0.8f + 1.2f * det_rand(x, y, 12)
                                                          : 2.5f + 9.0f * det_rand(x, y, 13));
            h_rgb[i * 3] = det_rand(x, y, 14);
            h_rgb[i * 3 + 1] = det_rand(x, y, 15);
            h_rgb[i * 3 + 2] = det_rand(x, y, 16);
        }
    DevBufs b;
    chk(alloc_dev(b, W, H), "cudaMalloc device buffers");
    chk(cudaMemcpy(b.rgb, h_rgb.data(), h_rgb.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "H2D rgb");
    chk(cudaMemcpy(b.depth, h_depth.data(), h_depth.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "H2D depth");
    FditDepthBokehConfig cfg;
    fdit_depth_bokeh_default_config(&cfg);
    cfg.focus_depth = 2.0f;
    cfg.aperture_radius_px = 6.0f;
    cfg.near_scale = 4.0f;
    cfg.far_scale = 7.0f;
    cfg.blades = 6;
    cfg.highlight_gain = 0.0f;
    cfg.cats_eye = 0;
    cfg.input_is_srgb = 0;
    cfg.output_as_srgb = 0;
    int rc = fdit_depth_bokeh_apply_f32(b.rgb, b.depth, b.out, b.mask, W, H, &cfg,
                                        b.ws, fdit_depth_bokeh_ws_bytes(W, H), nullptr);
    chk(rc == FDIT_DEPTH_OK, "apply_f32 returns OK");
    std::vector<float> h_out(static_cast<size_t>(W) * H * 3), h_ref;
    chk(cudaMemcpy(h_out.data(), b.out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H out");
    host_bokeh(h_rgb, h_depth, h_ref, W, H, cfg);
    double max_err = 0.0;
    for (size_t i = 0; i < h_ref.size(); ++i) max_err = fmax(max_err, fabs((double)h_out[i] - h_ref[i]));
    chk(max_err < 2e-4, "device bokeh matches host reference within 2e-4");
    /* NaN hygiene on the raw device buffer (uint32_t bit census). */
    NanCensus c = census(h_out.data(), h_out.size());
    chk(c.nan_count == 0 && c.poison_bits == 0, "no NaN pixels in bokeh output (std::isnan + uint32 bits)");
    free_dev(b);
}

void test_cuda_graph_zero_alloc() {
    std::printf("== bokeh: CUDA-Graph capture/replay zero-alloc workspace ==\n");
    const int W = 128, H = 96;
    std::vector<float> h_rgb(static_cast<size_t>(W) * H * 3), h_depth(static_cast<size_t>(W) * H);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            size_t i = static_cast<size_t>(y) * W + x;
            h_rgb[i * 3] = det_rand(x, y, 17);
            h_rgb[i * 3 + 1] = det_rand(x, y, 18);
            h_rgb[i * 3 + 2] = det_rand(x, y, 19);
            h_depth[i] = 0.5f + 10.0f * det_rand(x, y, 20);
        }
    DevBufs b;
    chk(alloc_dev(b, W, H), "cudaMalloc device buffers");
    chk(cudaMemcpy(b.rgb, h_rgb.data(), h_rgb.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "H2D rgb");
    chk(cudaMemcpy(b.depth, h_depth.data(), h_depth.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "H2D depth");
    FditDepthBokehConfig cfg;
    fdit_depth_bokeh_default_config(&cfg);
    cfg.aperture_radius_px = 14.0f;
    cfg.highlight_gain = 0.0f;
    cfg.cats_eye = 1;
    cfg.input_is_srgb = 0;
    cfg.output_as_srgb = 0;

    cudaStream_t s = nullptr;
    chk(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess, "create non-blocking stream");

    /* Warm up once before asserting cudaMemGetInfo deltas (hygiene rule #4). */
    int rc = fdit_depth_bokeh_apply_f32(b.rgb, b.depth, b.out, b.mask, W, H, &cfg,
                                        b.ws, fdit_depth_bokeh_ws_bytes(W, H), s);
    chk(rc == FDIT_DEPTH_OK, "warm-up apply OK");
    chk(cudaStreamSynchronize(s) == cudaSuccess, "warm-up stream sync before u0");
    std::vector<float> h_direct(static_cast<size_t>(W) * H * 3);
    chk(cudaMemcpy(h_direct.data(), b.out, h_direct.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H direct out");

    /* Poison the output buffer with an all-ones NaN bit pattern, then capture. */
    chk(cudaMemset(b.out, 0xFF, static_cast<size_t>(W) * H * 3 * sizeof(float)) == cudaSuccess,
        "poison device output with NaN bit pattern before capture");
    cudaGraph_t graph = nullptr;
    chk(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed) == cudaSuccess, "begin stream capture");
    rc = fdit_depth_bokeh_apply_f32(b.rgb, b.depth, b.out, b.mask, W, H, &cfg,
                                    b.ws, fdit_depth_bokeh_ws_bytes(W, H), s);
    chk(rc == FDIT_DEPTH_OK, "apply inside capture returns OK");
    chk(cudaStreamEndCapture(s, &graph) == cudaSuccess && graph != nullptr, "end capture -> graph");
    cudaGraphExec_t exec = nullptr;
    chk(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess, "instantiate graph exec");

    /* One warmup launch+sync before measuring VRAM (hygiene rule #4). */
    chk(cudaGraphLaunch(exec, s) == cudaSuccess && cudaStreamSynchronize(s) == cudaSuccess,
        "graph warm-up launch succeeds");
    size_t used0 = gpu_used_bytes();

    bool replay_ok = true;
    for (int i = 0; i < 3; ++i)
        if (cudaGraphLaunch(exec, s) != cudaSuccess) replay_ok = false;
    chk(replay_ok && cudaStreamSynchronize(s) == cudaSuccess, "3 graph replays succeed");

    size_t used1 = gpu_used_bytes();
    chk(used1 == used0, "zero VRAM delta across warm-up + 3 graph replays");

    std::vector<float> h_replay(static_cast<size_t>(W) * H * 3);
    chk(cudaMemcpy(h_replay.data(), b.out, h_replay.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H replay out");
    NanCensus c = census(h_replay.data(), h_replay.size());
    chk(c.nan_count == 0, "replayed output has zero NaN pixels (poison fully overwritten)");
    double max_diff = 0.0;
    for (size_t i = 0; i < h_direct.size(); ++i) max_diff = fmax(max_diff, fabs((double)h_replay[i] - h_direct[i]));
    chk(max_diff < 1e-6, "graph-replayed output identical to direct run");

    /* Insufficient workspace must be rejected without allocating. */
    rc = fdit_depth_bokeh_apply_f32(b.rgb, b.depth, b.out, b.mask, W, H, &cfg,
                                    b.ws, fdit_depth_bokeh_ws_bytes(W, H) - 1, s);
    chk(rc == FDIT_DEPTH_ERR_WS, "ws_bytes < required => FDIT_DEPTH_ERR_WS");
    rc = fdit_depth_bokeh_apply_f32(b.rgb, b.depth, b.out, b.mask, W, H, &cfg,
                                    nullptr, fdit_depth_bokeh_ws_bytes(W, H), s);
    chk(rc == FDIT_DEPTH_ERR_WS, "d_ws == NULL => FDIT_DEPTH_ERR_WS");

    if (graph) (void)cudaGraphDestroy(graph);
    if (exec) (void)cudaGraphExecDestroy(exec);
    if (s) (void)cudaStreamDestroy(s);
    free_dev(b);
}

void test_srgb_roundtrip() {
    std::printf("== bokeh: sRGB decode/encode round-trip ==\n");
    const int W = 32, H = 32;
    std::vector<float> h_rgb(static_cast<size_t>(W) * H * 3), h_depth(static_cast<size_t>(W) * H, 2.0f);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            size_t i = static_cast<size_t>(y) * W + x;
            h_rgb[i * 3] = det_rand(x, y, 21);
            h_rgb[i * 3 + 1] = det_rand(x, y, 22);
            h_rgb[i * 3 + 2] = det_rand(x, y, 23);
        }
    DevBufs b;
    chk(alloc_dev(b, W, H), "cudaMalloc device buffers");
    chk(cudaMemcpy(b.rgb, h_rgb.data(), h_rgb.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "H2D rgb");
    chk(cudaMemcpy(b.depth, h_depth.data(), h_depth.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "H2D depth");
    FditDepthBokehConfig cfg;
    fdit_depth_bokeh_default_config(&cfg);
    cfg.aperture_radius_px = 0.0f;      /* identity geometry */
    cfg.highlight_gain = 0.0f;
    cfg.cats_eye = 0;
    cfg.input_is_srgb = 1;
    cfg.output_as_srgb = 1;
    int rc = fdit_depth_bokeh_apply_f32(b.rgb, b.depth, b.out, b.mask, W, H, &cfg,
                                        b.ws, fdit_depth_bokeh_ws_bytes(W, H), nullptr);
    chk(rc == FDIT_DEPTH_OK, "apply_f32 returns OK");
    std::vector<float> h_out(static_cast<size_t>(W) * H * 3);
    chk(cudaMemcpy(h_out.data(), b.out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H out");
    double max_err = 0.0;
    for (size_t i = 0; i < h_rgb.size(); ++i) max_err = fmax(max_err, fabs((double)h_out[i] - h_rgb[i]));
    chk(max_err < 2e-3, "sRGB decode+encode round-trip within 2e-3");
    free_dev(b);
}

/* ------------------------------------------------------------------ */
/* Part B: live MoGe-2 accuracy + VRAM leak                            */
/* ------------------------------------------------------------------ */

bool run_infer_with(FditDepthMoge2* h, const float* d_rgb, float* d_depth, float* d_norm, float* d_mask);

void test_moge2_live(const char* st_path, const char* gt_dir) {
    std::printf("== MoGe-2 live inference vs PyTorch reference ==\n");
    if (!has_gpu()) { std::printf("  [SKIP] no CUDA device\n"); return; }
    if (!file_exists(st_path)) { std::printf("  [SKIP] %s not found\n", st_path); return; }
    if (!file_exists((std::string(gt_dir) + "/gt_depth_metric_512x512.bin").c_str())) {
        std::printf("  [SKIP] %s missing\n", gt_dir); return;
    }

    const int W = 512, H = 512;
    std::vector<float> h_in, h_gt_d, h_gt_n, h_gt_m;
    if (!read_bin((std::string(gt_dir) + "/input_rgb_512x512_hwc.bin").c_str(), h_in) ||
        !read_bin((std::string(gt_dir) + "/gt_depth_metric_512x512.bin").c_str(), h_gt_d) ||
        !read_bin((std::string(gt_dir) + "/gt_normal_512x512_hwc.bin").c_str(), h_gt_n) ||
        !read_bin((std::string(gt_dir) + "/gt_mask_512x512.bin").c_str(), h_gt_m)) {
        std::printf("  [SKIP] GT binaries unreadable\n"); return;
    }
    chk(h_in.size() == static_cast<size_t>(W) * H * 3 && h_gt_d.size() == static_cast<size_t>(W) * H &&
        h_gt_n.size() == static_cast<size_t>(W) * H * 3 && h_gt_m.size() == static_cast<size_t>(W) * H,
        "GT/input binaries have expected element counts");

    FditDepthMoge2* handle = nullptr;
    int rc = fdit_depth_moge2_create(st_path, &handle);
    chk(rc == FDIT_DEPTH_OK && handle != nullptr, "fdit_depth_moge2_create loads safetensors");
    if (rc != FDIT_DEPTH_OK || !handle) return;

    float* d_rgb = nullptr; float* d_depth = nullptr; float* d_norm = nullptr; float* d_mask = nullptr;
    chk(cudaMalloc(reinterpret_cast<void**>(&d_rgb), h_in.size() * sizeof(float)) == cudaSuccess, "cudaMalloc d_rgb");
    chk(cudaMalloc(reinterpret_cast<void**>(&d_depth), h_gt_d.size() * sizeof(float)) == cudaSuccess, "cudaMalloc d_depth");
    chk(cudaMalloc(reinterpret_cast<void**>(&d_norm), h_gt_n.size() * sizeof(float)) == cudaSuccess, "cudaMalloc d_norm");
    chk(cudaMalloc(reinterpret_cast<void**>(&d_mask), h_gt_m.size() * sizeof(float)) == cudaSuccess, "cudaMalloc d_mask");
    /* Poison outputs with the NaN bit pattern before inference. */
    (void)cudaMemset(d_depth, 0xFF, h_gt_d.size() * sizeof(float));
    (void)cudaMemset(d_norm, 0xFF, h_gt_n.size() * sizeof(float));
    (void)cudaMemset(d_mask, 0xFF, h_gt_m.size() * sizeof(float));
    chk(cudaMemcpy(d_rgb, h_in.data(), h_in.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
        "H2D input rgb (byte count * sizeof(float))");

    auto run_infer = [&]() -> bool {
        rc = fdit_depth_moge2_infer_rgb_f32(handle, d_rgb, W, H, /*input_is_srgb=*/1,
                                            d_depth, d_norm, d_mask, nullptr);
        return rc == FDIT_DEPTH_OK;
    };
    chk(run_infer(), "fdit_depth_moge2_infer_rgb_f32 returns OK");

    std::vector<float> h_d(h_gt_d.size()), h_n(h_gt_n.size()), h_m(h_gt_m.size());
    chk(cudaMemcpy(h_d.data(), d_depth, h_d.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H depth");
    chk(cudaMemcpy(h_n.data(), d_norm, h_n.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H normal");
    chk(cudaMemcpy(h_m.data(), d_mask, h_m.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H mask");

    NanCensus cd = census(h_d.data(), h_d.size());
    NanCensus cn = census(h_n.data(), h_n.size());
    NanCensus cm = census(h_m.data(), h_m.size());
    chk(cd.nan_count == 0 && cn.nan_count == 0 && cm.nan_count == 0,
        "all outputs finite (std::isnan census, zero NaN pixels)");

    /* Cosine / mean-cos / MAE over finite GT pixels. */
    double dot_d = 0.0, nd = 0.0, ng = 0.0, dot_n = 0.0, abs_m = 0.0;
    size_t cnt_n = 0, cnt_m = 0;
    for (size_t i = 0; i < h_gt_d.size(); ++i) {
        if (!std::isfinite(h_gt_d[i])) continue;
        dot_d += static_cast<double>(h_d[i]) * h_gt_d[i];
        nd += static_cast<double>(h_d[i]) * h_d[i];
        ng += static_cast<double>(h_gt_d[i]) * h_gt_d[i];
    }
    double depth_cos = (nd > 0.0 && ng > 0.0) ? dot_d / (sqrt(nd) * sqrt(ng)) : 0.0;
    for (size_t i = 0; i < h_gt_n.size(); i += 3) {
        if (!std::isfinite(h_gt_n[i])) continue;
        dot_n += static_cast<double>(h_n[i]) * h_gt_n[i] +
                 static_cast<double>(h_n[i + 1]) * h_gt_n[i + 1] +
                 static_cast<double>(h_n[i + 2]) * h_gt_n[i + 2];
        ++cnt_n;
    }
    double normal_mean_cos = (cnt_n > 0) ? dot_n / static_cast<double>(cnt_n) : 0.0;
    for (size_t i = 0; i < h_gt_m.size(); ++i) {
        if (!std::isfinite(h_gt_m[i])) continue;
        abs_m += fabs(static_cast<double>(h_m[i]) - h_gt_m[i]);
        ++cnt_m;
    }
    double mask_mae = (cnt_m > 0) ? abs_m / static_cast<double>(cnt_m) : 1.0;
    std::printf("  depth_cosine=%.6f normal_mean_cos=%.6f mask_mae=%.3e\n", depth_cos, normal_mean_cos, mask_mae);
    chk(depth_cos > 0.999, "depth cosine > 0.999 vs gt_depth_metric");
    chk(normal_mean_cos > 0.999, "normal mean cos > 0.999 vs gt_normal");
    chk(mask_mae < 1e-3, "mask MAE < 1e-3 vs gt_mask");

    /* 3-cycle create/infer/destroy VRAM leak test (warm up once first). */
    fdit_depth_moge2_destroy(handle);
    handle = nullptr;
    rc = fdit_depth_moge2_create(st_path, &handle);          /* warm-up cycle */
    chk(rc == FDIT_DEPTH_OK && handle != nullptr, "warm-up create OK");
    if (handle) {
        run_infer();
        fdit_depth_moge2_destroy(handle);
        handle = nullptr;
    }
    size_t used0 = gpu_used_bytes();
    bool cycles_ok = true;
    for (int c = 0; c < 3; ++c) {
        FditDepthMoge2* hh = nullptr;
        if (fdit_depth_moge2_create(st_path, &hh) != FDIT_DEPTH_OK || !hh) { cycles_ok = false; break; }
        if (!run_infer_with(hh, d_rgb, d_depth, d_norm, d_mask)) { cycles_ok = false; }
        fdit_depth_moge2_destroy(hh);
    }
    chk(cycles_ok, "3 create/infer/destroy cycles succeed");
    size_t used1 = gpu_used_bytes();
    std::printf("  VRAM before=%zu after=%zu delta=%lld\n", used0, used1,
                static_cast<long long>(static_cast<ptrdiff_t>(used1) - static_cast<ptrdiff_t>(used0)));
    chk(used1 == used0, "0 B VRAM leak across 3 repeated cycles (cudaMemGetInfo delta == 0)");

    if (d_rgb) (void)cudaFree(d_rgb);
    if (d_depth) (void)cudaFree(d_depth);
    if (d_norm) (void)cudaFree(d_norm);
    if (d_mask) (void)cudaFree(d_mask);
}

bool run_infer_with(FditDepthMoge2* h, const float* d_rgb, float* d_depth, float* d_norm, float* d_mask) {
    return fdit_depth_moge2_infer_rgb_f32(h, d_rgb, 512, 512, 1, d_depth, d_norm, d_mask, nullptr) == FDIT_DEPTH_OK;
}

} /* namespace */


int main() {
    std::printf("== fdit-w10 depth/bokeh test suite ==\n");
    if (!has_gpu()) {
        std::printf("[SKIP] no CUDA device; GPU-dependent suites skipped.\n");
        std::printf("RESULT: %d pass / %d fail\n", g_pass, g_fail);
        return g_fail ? 1 : 0;
    }
    test_identity_zero_aperture();
    test_in_focus_sharp();
    test_energy_conservation_and_highlight();
    test_occlusion_guard();
    test_focus_mask_range();
    test_host_reference();
    test_cuda_graph_zero_alloc();
    test_srgb_roundtrip();
    test_moge2_live("/home/kari/ComfyUI/models/geometry_estimation/moge2_vits_fp16.safetensors",
                    "/tmp/moge2_gt_ref");
    std::printf("RESULT: %d pass / %d fail\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
