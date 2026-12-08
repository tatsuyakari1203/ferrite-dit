/*
 * Copyright 2026 Ferrite-DiT Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Wave FD-W8 — Native Zero-cuDNN CUDA BlazeFaceFullRange Face+Landmark Detector
 * & Optical V4.2 Face-ROI Emitter.
 *
 * Pure CUDA (NO cuDNN): a self-contained safetensors reader loads all 182
 * detector_full.* F32 OIHW tensors (~1.94 MiB) into a single VRAM arena at create
 * time, then a fixed activation pipeline runs the exact BlazeFaceFullRange graph:
 *   bf_warp_norm_kernel  -> centered-square sub-pixel bilinear warp to 192x192,
 *                           normalized [-1,1] (optional linear->sRGB transfer).
 *   stem conv 3->32 s=2  -> 96^2 x 32 (+ReLU).
 *   15 FRBlocks          -> dw1/pw1/dw2/pw2 with residual when in==out && stride==1.
 *   top-down FPN         -> top_conv + lateral_convs.{2,1,0} + decoder_levels +
 *                           decoder_reduce_convs.{0,1}.
 *   cls/reg heads        -> conv + depthwise s=2 + DCR DepthToSpace (r=2,
 *                           in_ch = (dy*2+dx)*c_out + c).
 *   anchor decode + NMS  -> sigmoid(clamp(cls,-100,100)), r = reg/192, mapped back
 *                           to full-image pixels; score-sorted greedy NMS (IoU>0.5)
 *                           on CPU after a single 156 KiB D2H of the raw heads.
 *
 * All scratch buffers are pre-allocated inside FditFaceRoiDetector (ZERO per-call
 * cudaMalloc/cudaFree). Single-handle thread model (one thread per handle). The
 * oriented super-ellipse skin mask is rendered with a __constant__ detection array
 * (no extra device allocation) so eyes/lashes/lips can be cut out when requested.
 */

#include "fdit_face_roi.h"

#include "fdit_safetensors.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <new>
#include <string>
#include <unordered_map>
#include <vector>

/* One NMS candidate in full-image pixel coordinates. */
struct Cand { float score; float b[4]; float kp[12]; };

/* ---- Detector handle: weights arena + pre-allocated scratch.
 * Defined at global scope so it completes the opaque `struct FditFaceRoiDetector`
 * tag declared by fdit_face_roi.h (no anonymous-namespace ambiguity). ---- */
struct FditFaceRoiDetector {
    float* arena = nullptr;                 /* all detector_full.* floats concatenated */
    size_t arena_n = 0;
    std::unordered_map<std::string, size_t> offs;

    /* Fixed activation buffers (NCHW), sized for the 192x192 detector graph. */
    float *norm = nullptr, *pingA = nullptr, *pingB = nullptr;
    float *t1 = nullptr, *t2 = nullptr, *t3 = nullptr;
    float *tap0 = nullptr, *tap1 = nullptr, *tap2 = nullptr;
    float *top6 = nullptr, *l0a = nullptr, *l0b = nullptr;
    float *l1a = nullptr, *l1b = nullptr, *l2a = nullptr, *l2f = nullptr, *lat = nullptr;
    float *cls_raw = nullptr, *cls_dw = nullptr, *cls_d2s = nullptr;
    float *reg_raw = nullptr, *reg_dw = nullptr, *reg_d2s = nullptr;

    /* Host decode scratch (pre-allocated; zero per-call host allocation). */
    std::vector<float> h_cls, h_reg;
    std::vector<Cand> cands;

    /* Pre-resolved FRBlock weight pointers: 20 blocks (15 backbone + 5 decoder)
     * x {dw1w,dw1b,pw1w,pw1b,dw2w,dw2b,pw2w,pw2b}; filled once in create() so
     * detect() builds zero std::string per call. */
    const float* frb_w[20][8];
    /* Pre-resolved non-FRBlock weights (stem/top/lateral/reduce/heads): 22 ptrs,
     * order matches kMiscNames in create(); detect() calls wp() zero times. */
    const float* wmisc[22];

    std::vector<void*> allocs;              /* every cudaMalloc'd pointer for destroy() */

    const float* wp(const char* n) const {
        auto it = offs.find(n);
        return (it == offs.end()) ? nullptr : (arena + it->second);
    }

    ~FditFaceRoiDetector() {
        for (void* p : allocs) if (p) (void)cudaFree(p);
        allocs.clear();
    }
};

namespace {

/* ---- Architecture constants (BlazeFaceFullRange, 192x192 input) ---- */
constexpr int32_t kInSize   = 192;                 /* detector input side */
constexpr int32_t kGrid     = 48;                  /* head feature grid (48x48) */
constexpr int32_t kNumCells = kGrid * kGrid;       /* 2304 anchors */
constexpr int32_t kRegDim   = 16;                  /* 4 box + 12 landmark coords */
constexpr float   kRegScale = 192.0f;              /* r = reg / 192 */
constexpr float   kClsClamp = 100.0f;              /* sigmoid(clamp(cls,-100,100)) */
constexpr float   kNmsIou   = 0.5f;                /* suppress when IoU > 0.5 */
constexpr int32_t kMaxMaskDets = 512;              /* constant-memory cap for mask */

/* FRBlock channel/stride table: {in, mid(pw1/dw2), out, stride}. */
struct BkCfg { int32_t in, mid, out, stride; };
const BkCfg kBk[15] = {
    {32, 8, 32, 1}, {32, 8, 32, 1},                                   /* 96^2  */
    {32, 16, 64, 2}, {64, 16, 64, 1}, {64, 16, 64, 1},                /* 48^2  */
    {64, 32, 128, 2}, {128, 32, 128, 1}, {128, 32, 128, 1},           /* 24^2  */
    {128, 48, 192, 2}, {192, 48, 192, 1}, {192, 48, 192, 1},          /* 12^2  */
    {192, 96, 384, 2}, {384, 96, 384, 1}, {384, 96, 384, 1}, {384, 96, 384, 1} /* 6^2 */
};
/* Backbone output spatial size after each block (blocks 0..14). */
const int32_t kBkRes[15] = {96, 96, 48, 48, 48, 24, 24, 24, 12, 12, 12, 6, 6, 6, 6};

/* ---- Device-side linear algebra helpers (scalar-only: STACK:0 LOCAL:0) ---- */

__device__ __forceinline__ float bf_smoothstep(float e0, float e1, float x) {
    float t = (x - e0) / (e1 - e0);
    t = fminf(fmaxf(t, 0.0f), 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

__device__ __forceinline__ float bf_lin_to_srgb(float c) {
    c = fminf(fmaxf(c, 0.0f), 1.0f);
    return (c <= 0.0031308f) ? (12.92f * c) : (1.055f * powf(c, 1.0f / 2.4f) - 0.055f);
}

/* Generic NCHW convolution: one thread per (co, oy, ox) output element. */
struct ConvSpec {
    const float* in; const float* w; const float* b;
    int32_t cin, cout, kh, kw, stride, pad, hin, win, hout, wout;
    int32_t relu;
    int32_t depthwise; /* groups==cin: weights are [cin,kh,kw], not [cout,cin,kh,kw] */
};

__global__ void bf_conv_kernel(ConvSpec s, float* __restrict__ out) {
    const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= s.cout * s.hout * s.wout) return;
    const int32_t ox = idx % s.wout;
    const int32_t oy = (idx / s.wout) % s.hout;
    const int32_t co = idx / (s.wout * s.hout);
    const int32_t iy0 = oy * s.stride - s.pad;
    const int32_t ix0 = ox * s.stride - s.pad;
    float acc = s.b ? s.b[co] : 0.0f;
    /* Depthwise: groups==cin, so output channel co consumes input channel co only. */
    const int32_t ci0 = s.depthwise ? co : 0;
    const int32_t ci1 = s.depthwise ? co + 1 : s.cin;
    for (int32_t ci = ci0; ci < ci1; ++ci) {
        const float* ip = s.in + (int64_t)ci * s.hin * s.win;
        const float* wp = s.depthwise
            ? (s.w + (int64_t)ci * s.kh * s.kw)
            : (s.w + (int64_t)(co * s.cin + ci) * s.kh * s.kw);
        for (int32_t ky = 0; ky < s.kh; ++ky) {
            const int32_t iy = iy0 + ky;
            if (iy < 0 || iy >= s.hin) continue;
            for (int32_t kx = 0; kx < s.kw; ++kx) {
                const int32_t ix = ix0 + kx;
                if (ix < 0 || ix >= s.win) continue;
                acc += wp[ky * s.kw + kx] * ip[iy * s.win + ix];
            }
        }
    }
    out[idx] = s.relu ? fmaxf(acc, 0.0f) : acc;
}

/* Bilinear x2 upsample (align_corners=False): [C,n,n] -> [C,2n,2n]. */
__global__ void bf_up2_kernel(const float* __restrict__ in, float* __restrict__ out,
                              int32_t c, int32_t n) {
    const int32_t total = c * (2 * n) * (2 * n);
    const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int32_t no = 2 * n;
    const int32_t X = idx % no;
    const int32_t Y = (idx / no) % no;
    const int32_t co = idx / (no * no);
    const float sy = (float)Y * 0.5f - 0.25f;
    const float sx = (float)X * 0.5f - 0.25f;
    int32_t y0 = (int32_t)floorf(sy), x0 = (int32_t)floorf(sx);
    const float fy = sy - (float)y0, fx = sx - (float)x0;
    y0 = max(0, min(y0, n - 1)); int32_t y1 = max(0, min(y0 + 1, n - 1));
    x0 = max(0, min(x0, n - 1)); int32_t x1 = max(0, min(x0 + 1, n - 1));
    const float* p = in + (int64_t)co * n * n;
    const float v = p[y0 * n + x0] * (1 - fx) * (1 - fy) + p[y0 * n + x1] * fx * (1 - fy)
                  + p[y1 * n + x0] * (1 - fx) * fy + p[y1 * n + x1] * fx * fy;
    out[idx] = v;
}

/* DCR DepthToSpace r=2: in[(dy*2+dx)*c_out + c] -> out[c, Y=2y+dy, X=2x+dx]. */
__global__ void bf_d2s_kernel(const float* __restrict__ in, float* __restrict__ out,
                              int32_t c_out, int32_t h_in, int32_t w_in) {
    const int32_t h_out = h_in * 2, w_out = w_in * 2;
    const int32_t total = c_out * h_out * w_out;
    const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int32_t X = idx % w_out;
    const int32_t Y = (idx / w_out) % h_out;
    const int32_t co = idx / (w_out * h_out);
    const int32_t y = Y >> 1, dy = Y & 1;
    const int32_t x = X >> 1, dx = X & 1;
    out[idx] = in[((dy * 2 + dx) * c_out + co) * h_in * w_in + y * w_in + x];
}

/* out[i] = relu(a[i] + (has_b ? b[i] : 0)). */
__global__ void bf_add_relu_kernel(const float* __restrict__ a, const float* __restrict__ b,
                                   float* __restrict__ out, int32_t n, int32_t has_b,
                                   int32_t relu) {
    const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float v = a[idx] + (has_b ? b[idx] : 0.0f);
    out[idx] = relu ? fmaxf(v, 0.0f) : v;
}

/* Centered-square sub-pixel bilinear warp to 192x192 normalized [-1,1]. */
__global__ void bf_warp_norm_kernel(const float* __restrict__ rgb, int32_t W, int32_t H,
                                    int32_t srgb, float* __restrict__ out) {
    const int32_t total = kInSize * kInSize * 3;
    const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int32_t c = idx % 3;
    const int32_t rem = idx / 3;
    const int32_t u = rem % kInSize;
    const int32_t v = rem / kInSize;
    const float S = fmaxf((float)W, (float)H);
    const float step = S / (float)kInSize;
    const float cx = (float)W * 0.5f, cy = (float)H * 0.5f;
    const float sx = cx + ((float)u - 96.0f) * step;
    const float sy = cy + ((float)v - 96.0f) * step;
    const int32_t xi = (int32_t)floorf(sx), yi = (int32_t)floorf(sy);
    const float ax = sx - (float)xi, ay = sy - (float)yi;
    auto tap = [&](int32_t ix, int32_t iy) -> float {
        if (ix < 0 || ix >= W || iy < 0 || iy >= H) return 0.0f; /* BORDER_ZERO */
        return rgb[(int64_t)(iy * W + ix) * 3 + c];
    };
    float val = tap(xi, yi) * (1 - ax) * (1 - ay) + tap(xi + 1, yi) * ax * (1 - ay)
              + tap(xi, yi + 1) * (1 - ax) * ay + tap(xi + 1, yi + 1) * ax * ay;
    if (!srgb) val = bf_lin_to_srgb(val);
    /* NCHW output layout [3,kInSize,kInSize] so bf_conv_kernel reads it correctly. */
    out[(int64_t)c * kInSize * kInSize + v * kInSize + u] = val * 2.0f - 1.0f;
}

/* ---- Oriented super-ellipse skin mask (constant-memory detections) ---- */
__constant__ FditFaceDetection c_mask_dets[kMaxMaskDets];

constexpr float kFeather  = 0.25f;  /* smoothstep feather around the boundary */

__device__ __forceinline__ float bf_ellipse_cut(float px, float py, float cx, float cy,
                                                float cr, float sr, float rx, float ry) {
    const float dx = px - cx, dy = py - cy;
    const float ue = dx * cr + dy * sr;      /* rotate into face frame */
    const float ve = -dx * sr + dy * cr;
    const float me = (ue / rx) * (ue / rx) + (ve / ry) * (ve / ry);
    return bf_smoothstep(1.30f, 0.70f, me);  /* 1 inside cutout, fades to 0 outside */
}

__global__ void bf_mask_kernel(int32_t width, int32_t height, int32_t protect,
                               int32_t count, float* __restrict__ mask) {
    const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;
    const int32_t x = idx % width, y = idx / width;
    const float fx = (float)x + 0.5f, fy = (float)y + 0.5f;
    float best = 0.0f;
    for (int32_t i = 0; i < count; ++i) {
        const FditFaceDetection& d = c_mask_dets[i]; /* reference: no struct copy */
        const float w = d.x1 - d.x0, h = d.y1 - d.y0;
        if (!(w > 0.0f) || !(h > 0.0f)) continue;
        if (!isfinite(d.x0) || !isfinite(d.y0) || !isfinite(d.x1) || !isfinite(d.y1)) continue;
        const float cx = 0.5f * (d.x0 + d.x1), cy = 0.5f * (d.y0 + d.y1);
        /* Roll from the eye line via normalized direction (STACK:0, no trig). */
        float cr = 1.0f, sr = 0.0f;
        if (isfinite(d.kp[0]) && isfinite(d.kp[1]) && isfinite(d.kp[2]) && isfinite(d.kp[3])) {
            const float ex = d.kp[2] - d.kp[0], ey = d.kp[3] - d.kp[1];
            if (ex != 0.0f || ey != 0.0f) {
                const float inv = rsqrtf(ex * ex + ey * ey);
                cr = ex * inv; sr = ey * inv;
            }
        }
        const float dx = fx - cx, dy = fy - cy;
        const float u = dx * cr + dy * sr;
        const float v = -dx * sr + dy * cr;
        const float rx = 0.62f * w, ry = 0.78f * h;
        const float un = fabsf(u / rx), vn = fabsf(v / ry);
        const float m = un * un * sqrtf(un) + vn * vn * sqrtf(vn); /* x^2.5 without powf */
        float alpha = bf_smoothstep(1.0f + kFeather, 1.0f - kFeather, m);
        if (protect) {
            /* Cutouts centered on the eye/mouth landmarks: pixel=(fx,fy), center=kp. */
            float cut = 0.0f;
            if (isfinite(d.kp[0]) && isfinite(d.kp[1]))
                cut = fmaxf(cut, bf_ellipse_cut(fx, fy, d.kp[0], d.kp[1], cr, sr,
                                                0.20f * w, 0.14f * h));
            if (isfinite(d.kp[2]) && isfinite(d.kp[3]))
                cut = fmaxf(cut, bf_ellipse_cut(fx, fy, d.kp[2], d.kp[3], cr, sr,
                                                0.20f * w, 0.14f * h));
            if (isfinite(d.kp[6]) && isfinite(d.kp[7]))
                cut = fmaxf(cut, bf_ellipse_cut(fx, fy, d.kp[6], d.kp[7], cr, sr,
                                                0.24f * w, 0.16f * h));
            alpha *= (1.0f - cut);
        }
        best = fmaxf(best, alpha);
    }
    mask[idx] = best;
}

/* ---- Host launch helpers ---- */

static inline int32_t conv_out(int32_t n, int32_t k, int32_t stride, int32_t pad) {
    return (n + 2 * pad - k) / stride + 1;
}

static cudaError_t launch_conv(const ConvSpec& base, float* out, cudaStream_t st) {
    ConvSpec s = base;
    s.hout = conv_out(s.hin, s.kh, s.stride, s.pad);
    s.wout = conv_out(s.win, s.kw, s.stride, s.pad);
    const int32_t total = s.cout * s.hout * s.wout;
    const int32_t block = 256;
    bf_conv_kernel<<<(total + block - 1) / block, block, 0, st>>>(s, out);
    return cudaGetLastError();
}

static cudaError_t launch_up2(const float* in, float* out, int32_t c, int32_t n, cudaStream_t st) {
    const int32_t total = c * (2 * n) * (2 * n);
    bf_up2_kernel<<<(total + 255) / 256, 256, 0, st>>>(in, out, c, n);
    return cudaGetLastError();
}

static cudaError_t launch_d2s(const float* in, float* out, int32_t c_out, int32_t h, int32_t w,
                              cudaStream_t st) {
    const int32_t total = c_out * h * 2 * w * 2;
    bf_d2s_kernel<<<(total + 255) / 256, 256, 0, st>>>(in, out, c_out, h, w);
    return cudaGetLastError();
}

static cudaError_t launch_add_relu(const float* a, const float* b, float* out, int32_t n,
                                   bool has_b, bool relu, cudaStream_t st) {
    bf_add_relu_kernel<<<(n + 255) / 256, 256, 0, st>>>(a, b, out, n, has_b ? 1 : 0,
                                                        relu ? 1 : 0);
    return cudaGetLastError();
}

/* Build the ordered list of expected tensors {name, numel} (182 entries). */
static void build_weight_table(std::vector<std::pair<std::string, size_t>>& tab) {
    auto add = [&](const std::string& n, size_t numel) { tab.emplace_back(n, numel); };
    add("detector_full.stem.weight", 32u * 3u * 3u * 3u);
    add("detector_full.stem.bias", 32u);
    for (int32_t i = 0; i < 15; ++i) {
        const BkCfg& b = kBk[i];
        const std::string p = "detector_full.backbone." + std::to_string(i) + ".";
        add(p + "dw1.weight", (size_t)b.in * 9u);
        add(p + "dw1.bias", (size_t)b.in);
        add(p + "pw1.weight", (size_t)b.mid * b.in);
        add(p + "pw1.bias", (size_t)b.mid);
        add(p + "dw2.weight", (size_t)b.mid * 9u);
        add(p + "dw2.bias", (size_t)b.mid);
        add(p + "pw2.weight", (size_t)b.out * b.mid);
        add(p + "pw2.bias", (size_t)b.out);
    }
    add("detector_full.top_conv.weight", 96u * 384u);
    add("detector_full.top_conv.bias", 96u);
    const int32_t lat_in[3] = {64, 128, 192}, lat_out[3] = {48, 64, 96};
    for (int32_t i = 0; i < 3; ++i) {
        const std::string p = "detector_full.lateral_convs." + std::to_string(i) + ".";
        add(p + "weight", (size_t)lat_out[i] * lat_in[i]);
        add(p + "bias", (size_t)lat_out[i]);
    }
    const int32_t dl_in[3] = {96, 64, 48}, dl_mid[3] = {48, 32, 24}, dl_out[3] = {96, 64, 48};
    const int32_t dl_cnt[3] = {2, 2, 1};
    for (int32_t lv = 0; lv < 3; ++lv) {
        for (int32_t j = 0; j < dl_cnt[lv]; ++j) {
            const std::string p = "detector_full.decoder_levels." + std::to_string(lv) + "."
                                + std::to_string(j) + ".";
            add(p + "dw1.weight", (size_t)dl_in[lv] * 9u);
            add(p + "dw1.bias", (size_t)dl_in[lv]);
            add(p + "pw1.weight", (size_t)dl_mid[lv] * dl_in[lv]);
            add(p + "pw1.bias", (size_t)dl_mid[lv]);
            add(p + "dw2.weight", (size_t)dl_mid[lv] * 9u);
            add(p + "dw2.bias", (size_t)dl_mid[lv]);
            add(p + "pw2.weight", (size_t)dl_out[lv] * dl_mid[lv]);
            add(p + "pw2.bias", (size_t)dl_out[lv]);
        }
    }
    add("detector_full.decoder_reduce_convs.0.weight", 64u * 96u);
    add("detector_full.decoder_reduce_convs.0.bias", 64u);
    add("detector_full.decoder_reduce_convs.1.weight", 48u * 64u);
    add("detector_full.decoder_reduce_convs.1.bias", 48u);
    add("detector_full.cls_conv.weight", 4u * 48u);
    add("detector_full.cls_conv.bias", 4u);
    add("detector_full.cls_dw.weight", 4u * 9u);
    add("detector_full.cls_dw.bias", 4u);
    add("detector_full.reg_conv.weight", 64u * 48u);
    add("detector_full.reg_conv.bias", 64u);
    add("detector_full.reg_dw.weight", 64u * 9u);
    add("detector_full.reg_dw.bias", 64u);
}

/* Copy an F32 tensor's bytes into the host arena (endianness-safe). */
static void append_f32(std::vector<float>& dst, const uint8_t* src, size_t n) {
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
    for (size_t i = 0; i < n; ++i) {
        uint32_t b = 0;
        std::memcpy(&b, src + i * 4u, 4u);
        b = __builtin_bswap32(b);
        float f = 0.0f;
        std::memcpy(&f, &b, 4u);
        dst.push_back(f);
    }
#else
    dst.insert(dst.end(), reinterpret_cast<const float*>(src),
               reinterpret_cast<const float*>(src) + n);
#endif
}

/* Run one FRBlock: dw1(s=stride) -> pw1(+ReLU) -> dw2(s=1) -> pw2 -> [+res] -> ReLU. */
static cudaError_t run_frblock(const FditFaceRoiDetector& det, const float* const* w8,
                               int32_t in_ch, int32_t mid_ch, int32_t out_ch, int32_t stride,
                               const float* in, float* out, int32_t hin, int32_t win,
                               cudaStream_t st) {
    const float* dw1w = w8[0];
    const float* dw1b = w8[1];
    const float* pw1w = w8[2];
    const float* pw1b = w8[3];
    const float* dw2w = w8[4];
    const float* dw2b = w8[5];
    const float* pw2w = w8[6];
    const float* pw2b = w8[7];
    if (!dw1w || !pw1w || !dw2w || !pw2w) return cudaErrorInvalidValue;

    const int32_t h1 = conv_out(hin, 3, stride, 1), w1 = conv_out(win, 3, stride, 1);
    ConvSpec s{in, dw1w, dw1b, in_ch, in_ch, 3, 3, stride, 1, hin, win, 0, 0, 0, 1};
    cudaError_t e = launch_conv(s, det.t1, st);
    if (e != cudaSuccess) return e;
    s = ConvSpec{det.t1, pw1w, pw1b, in_ch, mid_ch, 1, 1, 1, 0, h1, w1, 0, 0, 0, 0};
    s.relu = 1;
    e = launch_conv(s, det.t2, st);
    if (e != cudaSuccess) return e;
    s = ConvSpec{det.t2, dw2w, dw2b, mid_ch, mid_ch, 3, 3, 1, 1, h1, w1, 0, 0, 0, 1};
    e = launch_conv(s, det.t3, st);
    if (e != cudaSuccess) return e;
    s = ConvSpec{det.t3, pw2w, pw2b, mid_ch, out_ch, 1, 1, 1, 0, h1, w1, 0, 0, 0, 0};
    e = launch_conv(s, det.t1, st); /* t1 free again */
    if (e != cudaSuccess) return e;
    const bool resid = (in_ch == out_ch) && (stride == 1);
    const int32_t n = out_ch * h1 * w1;
    return launch_add_relu(det.t1, resid ? in : nullptr, out, n, resid, true, st);
}

/* IoU between two axis-aligned boxes [x0,y0,x1,y1]. */
static float box_iou(const float* a, const float* b) {
    const float x0 = fmaxf(a[0], b[0]), y0 = fmaxf(a[1], b[1]);
    const float x1 = fminf(a[2], b[2]), y1 = fminf(a[3], b[3]);
    const float iw = fmaxf(0.0f, x1 - x0), ih = fmaxf(0.0f, y1 - y0);
    const float inter = iw * ih;
    const float ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    return (ua > 0.0f) ? (inter / ua) : 0.0f;
}

} /* anonymous namespace */

extern "C" {

FDIT_API int32_t fdit_face_roi_create(const char* safetensors_path,
                                      FditFaceRoiDetector** out_det) {
    if (!safetensors_path || !safetensors_path[0] || !out_det) return FDIT_FACE_ROI_ERR_ARG;
    *out_det = nullptr;
    try {
        fdit::MappedFile mf;
        if (!mf.open_ro(safetensors_path)) return FDIT_FACE_ROI_ERR_LOAD;
        uint64_t db = 0;
        std::unordered_map<std::string, fdit::StTensorInfo> tm;
        if (!fdit::parse_safetensors_header(mf.data, mf.size, db, tm)) return FDIT_FACE_ROI_ERR_LOAD;

        std::vector<std::pair<std::string, size_t>> tab;
        build_weight_table(tab);

        std::unique_ptr<FditFaceRoiDetector> det(new (std::nothrow) FditFaceRoiDetector());
        if (!det) return FDIT_FACE_ROI_ERR_OOM;

        /* Validate every tensor exists with dtype F32 and matching numel, then copy. */
        std::vector<float> host;
        host.reserve(600u * 1024u); /* ~1.94 MiB of F32 weights */
        size_t running = 0;
        for (const auto& kv : tab) {
            auto it = tm.find(kv.first);
            if (it == tm.end()) return FDIT_FACE_ROI_ERR_LOAD;
            if (it->second.dtype != "F32") return FDIT_FACE_ROI_ERR_LOAD;
            uint64_t numel = 1;
            for (int64_t d : it->second.shape) {
                if (d < 0) return FDIT_FACE_ROI_ERR_LOAD;
                numel *= (uint64_t)d;
            }
            if (numel != kv.second) return FDIT_FACE_ROI_ERR_LOAD;
            const uint64_t nbytes = kv.second * sizeof(float);
            if (it->second.end < it->second.begin ||
                it->second.end - it->second.begin != nbytes)
                return FDIT_FACE_ROI_ERR_LOAD;
            if (db + it->second.end > mf.size) return FDIT_FACE_ROI_ERR_LOAD;
            const uint8_t* src = mf.data + db + it->second.begin;
            det->offs[kv.first] = running;
            append_f32(host, src, kv.second);
            running += kv.second;
        }
        det->arena_n = running;

        if (cudaMalloc(reinterpret_cast<void**>(&det->arena), running * sizeof(float))
            != cudaSuccess)
            return FDIT_FACE_ROI_ERR_CUDA;
        det->allocs.push_back(det->arena);
        if (cudaMemcpy(det->arena, host.data(), running * sizeof(float), cudaMemcpyHostToDevice)
            != cudaSuccess)
            return FDIT_FACE_ROI_ERR_CUDA;

        /* Pre-resolve FRBlock weight pointers once (zero std::string allocs per detect).
         * Order matches the 20 run_frblock call sites: backbone 0..14, then
         * decoder_levels.{0.0,0.1,1.0,1.1,2.0}. */
        static const char* kFrbPrefix[20] = {
            "detector_full.backbone.0.",  "detector_full.backbone.1.",
            "detector_full.backbone.2.",  "detector_full.backbone.3.",
            "detector_full.backbone.4.",  "detector_full.backbone.5.",
            "detector_full.backbone.6.",  "detector_full.backbone.7.",
            "detector_full.backbone.8.",  "detector_full.backbone.9.",
            "detector_full.backbone.10.", "detector_full.backbone.11.",
            "detector_full.backbone.12.", "detector_full.backbone.13.",
            "detector_full.backbone.14.",
            "detector_full.decoder_levels.0.0.", "detector_full.decoder_levels.0.1.",
            "detector_full.decoder_levels.1.0.", "detector_full.decoder_levels.1.1.",
            "detector_full.decoder_levels.2.0."};
        static const char* kFrbSuffix[8] = {"dw1.weight", "dw1.bias", "pw1.weight",
                                            "pw1.bias",   "dw2.weight", "dw2.bias",
                                            "pw2.weight", "pw2.bias"};
        for (int32_t blk = 0; blk < 20; ++blk) {
            for (int32_t t = 0; t < 8; ++t) {
                const std::string name = std::string(kFrbPrefix[blk]) + kFrbSuffix[t];
                det->frb_w[blk][t] = det->wp(name.c_str());
                if (!det->frb_w[blk][t]) return FDIT_FACE_ROI_ERR_LOAD;
            }
        }

        /* Pre-resolve the remaining 22 non-FRBlock weight pointers (stem, top,
         * lateral x3, reduce x2, cls/reg conv+dw) so detect() never calls wp(). */
        static const char* kMiscNames[22] = {
            "detector_full.stem.weight", "detector_full.stem.bias",
            "detector_full.top_conv.weight", "detector_full.top_conv.bias",
            "detector_full.lateral_convs.2.weight", "detector_full.lateral_convs.2.bias",
            "detector_full.lateral_convs.1.weight", "detector_full.lateral_convs.1.bias",
            "detector_full.lateral_convs.0.weight", "detector_full.lateral_convs.0.bias",
            "detector_full.decoder_reduce_convs.0.weight",
            "detector_full.decoder_reduce_convs.0.bias",
            "detector_full.decoder_reduce_convs.1.weight",
            "detector_full.decoder_reduce_convs.1.bias",
            "detector_full.cls_conv.weight", "detector_full.cls_conv.bias",
            "detector_full.cls_dw.weight", "detector_full.cls_dw.bias",
            "detector_full.reg_conv.weight", "detector_full.reg_conv.bias",
            "detector_full.reg_dw.weight", "detector_full.reg_dw.bias"};
        for (int32_t t = 0; t < 22; ++t) {
            det->wmisc[t] = det->wp(kMiscNames[t]);
            if (!det->wmisc[t]) return FDIT_FACE_ROI_ERR_LOAD;
        }

        /* Pre-allocate fixed activation buffers (zero per-call cudaMalloc afterward). */
        struct BufSpec { float** p; size_t n; };
        const size_t N96 = 96 * 96, N48 = 48 * 48, N24 = 24 * 24, N12 = 12 * 12, N6 = 6 * 6;
        const BufSpec bufs[] = {
            {&det->norm, 3u * (size_t)kInSize * kInSize},
            {&det->pingA, 32u * N96}, {&det->pingB, 32u * N96},
            {&det->t1, 32u * N96}, {&det->t2, 8u * N96}, {&det->t3, 8u * N96},
            {&det->tap0, 64u * N48}, {&det->tap1, 128u * N24}, {&det->tap2, 192u * N12},
            {&det->top6, 96u * N6},
            {&det->l0a, 96u * N12}, {&det->l0b, 96u * N12},
            {&det->l1a, 64u * N24}, {&det->l1b, 64u * N24},
            {&det->l2a, 48u * N48}, {&det->l2f, 48u * N48}, {&det->lat, 48u * N48},
            {&det->cls_raw, 4u * N48}, {&det->cls_dw, 4u * (24 * 24)}, {&det->cls_d2s, (size_t)kNumCells},
            {&det->reg_raw, 64u * N48}, {&det->reg_dw, 64u * (24 * 24)}, {&det->reg_d2s, 16u * (size_t)kNumCells},
        };
        for (const auto& b : bufs) {
            float* p = nullptr;
            if (cudaMalloc(reinterpret_cast<void**>(&p), b.n * sizeof(float)) != cudaSuccess)
                return FDIT_FACE_ROI_ERR_CUDA;
            det->allocs.push_back(p);
            *b.p = p;
        }

        det->h_cls.resize(kNumCells);
        det->h_reg.resize((size_t)kNumCells * kRegDim);
        det->cands.resize(kNumCells);

        *out_det = det.release();
        return FDIT_FACE_ROI_OK;
    } catch (...) {
        return FDIT_FACE_ROI_ERR_INTERNAL;
    }
}

FDIT_API void fdit_face_roi_destroy(FditFaceRoiDetector* det) {
    delete det; /* ~FditFaceRoiDetector frees all cudaMalloc'd buffers */
}

FDIT_API int32_t fdit_face_roi_detect_rgb_f32(
    FditFaceRoiDetector* det, const float* d_rgb_hwc, int32_t width, int32_t height,
    int32_t input_is_srgb, float score_thresh, FditFaceDetection* out_dets,
    int32_t max_dets, int32_t* out_count, cudaStream_t stream) {
    if (!det || !d_rgb_hwc || width <= 0 || height <= 0 || !out_dets || !out_count)
        return FDIT_FACE_ROI_ERR_ARG;
    if (max_dets < 0 || !std::isfinite(score_thresh)) return FDIT_FACE_ROI_ERR_ARG;
    *out_count = 0;
    try {
        const float S = fmaxf((float)width, (float)height);

        /* 1. Warp + normalize to 192x192 [-1,1]. */
        {
            const int32_t total = kInSize * kInSize * 3;
            bf_warp_norm_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
                d_rgb_hwc, width, height, input_is_srgb ? 1 : 0, det->norm);
            cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) return FDIT_FACE_ROI_ERR_CUDA;
        }

        /* 2. Stem conv 3->32 s=2 pad=1 + ReLU -> pingA (32@96^2). */
        {
            ConvSpec s{det->norm, det->wmisc[0], det->wmisc[1], 3, 32, 3, 3, 2, 1,
                       kInSize, kInSize, 0, 0, 1, 0};
            cudaError_t e = launch_conv(s, det->pingA, stream);
            if (e != cudaSuccess) return FDIT_FACE_ROI_ERR_CUDA;
        }

        /* 3. Backbone FRBlocks with ping-pong; capture taps at blocks 4/7/10. */
        float* cur = det->pingA;
        float* nxt = det->pingB;
        for (int32_t i = 0; i < 15; ++i) {
            const BkCfg& b = kBk[i];
            const int32_t hin = (i == 0) ? 96 : kBkRes[i - 1]; /* post-stem side for block 0 */
            cudaError_t e = run_frblock(*det, det->frb_w[i], b.in, b.mid, b.out, b.stride,
                                        cur, nxt, hin, hin, stream);
            if (e != cudaSuccess) return FDIT_FACE_ROI_ERR_CUDA;
            if (i == 4) {
                e = cudaMemcpyAsync(det->tap0, nxt, 64u * 48u * 48u * sizeof(float),
                                    cudaMemcpyDeviceToDevice, stream);
                if (e != cudaSuccess) return FDIT_FACE_ROI_ERR_CUDA;
            } else if (i == 7) {
                e = cudaMemcpyAsync(det->tap1, nxt, 128u * 24u * 24u * sizeof(float),
                                    cudaMemcpyDeviceToDevice, stream);
                if (e != cudaSuccess) return FDIT_FACE_ROI_ERR_CUDA;
            } else if (i == 10) {
                e = cudaMemcpyAsync(det->tap2, nxt, 192u * 12u * 12u * sizeof(float),
                                    cudaMemcpyDeviceToDevice, stream);
                if (e != cudaSuccess) return FDIT_FACE_ROI_ERR_CUDA;
            }
            std::swap(cur, nxt);
            nxt = (cur == det->pingA) ? det->pingB : det->pingA;
        }
        /* After 15 blocks cur holds the 384@6^2 backbone output. */

        /* 4. FPN: top_conv -> L0 -> L1 -> L2. */
        {
            ConvSpec s{cur, det->wmisc[2], det->wmisc[3], 384, 96, 1, 1, 1, 0,
                       6, 6, 0, 0, 1, 0};
            cudaError_t e = launch_conv(s, det->top6, stream);
            if (e != cudaSuccess) return FDIT_FACE_ROI_ERR_CUDA;

            /* L0: upsample(top6) + ReLU(lateral_convs.2(tap2)) -> frblock x2 -> reduce. */
            e = launch_up2(det->top6, det->l0a, 96, 6, stream);
            if (e != cudaSuccess) return FDIT_FACE_ROI_ERR_CUDA;
            ConvSpec lc{det->tap2, det->wmisc[4], det->wmisc[5], 192, 96, 1, 1, 1, 0,
                        12, 12, 0, 0, 1, 0};
            e = launch_conv(lc, det->lat, stream);
            if (e != cudaSuccess) return FDIT_FACE_ROI_ERR_CUDA;
            e = launch_add_relu(det->l0a, det->lat, det->l0a, 96u * 12u * 12u, true, false, stream);
            if (e != cudaSuccess) return FDIT_FACE_ROI_ERR_CUDA;
            e = run_frblock(*det, det->frb_w[15], 96, 48, 96, 1,
                            det->l0a, det->l0b, 12, 12, stream);
            if (e != cudaSuccess) return FDIT_FACE_ROI_ERR_CUDA;
            e = run_frblock(*det, det->frb_w[16], 96, 48, 96, 1,
                            det->l0b, det->l0a, 12, 12, stream);
            if (e != cudaSuccess) return FDIT_FACE_ROI_ERR_CUDA;
            ConvSpec rc{det->l0a, det->wmisc[10], det->wmisc[11], 96, 64, 1, 1, 1, 0,
                        12, 12, 0, 0, 1, 0};
            e = launch_conv(rc, det->l0b, stream);
            if (e != cudaSuccess) return FDIT_FACE_ROI_ERR_CUDA;

            /* L1: upsample(l0b) + ReLU(lateral_convs.1(tap1)) -> frblock x2 -> reduce. */
            e = launch_up2(det->l0b, det->l1a, 64, 12, stream);
            if (e != cudaSuccess) return FDIT_FACE_ROI_ERR_CUDA;
            ConvSpec lc1{det->tap1, det->wmisc[6], det->wmisc[7], 128, 64, 1, 1, 1, 0,
                         24, 24, 0, 0, 1, 0};
            e = launch_conv(lc1, det->lat, stream);
            if (e != cudaSuccess) return FDIT_FACE_ROI_ERR_CUDA;
            e = launch_add_relu(det->l1a, det->lat, det->l1a, 64u * 24u * 24u, true, false, stream);
            if (e != cudaSuccess) return FDIT_FACE_ROI_ERR_CUDA;
            e = run_frblock(*det, det->frb_w[17], 64, 32, 64, 1,
                            det->l1a, det->l1b, 24, 24, stream);
            if (e != cudaSuccess) return FDIT_FACE_ROI_ERR_CUDA;
            e = run_frblock(*det, det->frb_w[18], 64, 32, 64, 1,
                            det->l1b, det->l1a, 24, 24, stream);
            if (e != cudaSuccess) return FDIT_FACE_ROI_ERR_CUDA;
            ConvSpec rc1{det->l1a, det->wmisc[12], det->wmisc[13], 64, 48, 1, 1, 1, 0,
                         24, 24, 0, 0, 1, 0};
            e = launch_conv(rc1, det->l1b, stream);
            if (e != cudaSuccess) return FDIT_FACE_ROI_ERR_CUDA;

            /* L2: upsample(l1b) + ReLU(lateral_convs.0(tap0)) -> frblock -> l2f. */
            e = launch_up2(det->l1b, det->l2a, 48, 24, stream);
            if (e != cudaSuccess) return FDIT_FACE_ROI_ERR_CUDA;
            ConvSpec lc0{det->tap0, det->wmisc[8], det->wmisc[9], 64, 48, 1, 1, 1, 0,
                         48, 48, 0, 0, 1, 0};
            e = launch_conv(lc0, det->lat, stream);
            if (e != cudaSuccess) return FDIT_FACE_ROI_ERR_CUDA;
            e = launch_add_relu(det->l2a, det->lat, det->l2a, 48u * 48u * 48u, true, false, stream);
            if (e != cudaSuccess) return FDIT_FACE_ROI_ERR_CUDA;
            e = run_frblock(*det, det->frb_w[19], 48, 24, 48, 1,
                            det->l2a, det->l2f, 48, 48, stream);
            if (e != cudaSuccess) return FDIT_FACE_ROI_ERR_CUDA;
        }

        /* 5. Heads: cls/reg conv -> depthwise s=2 -> DCR DepthToSpace r=2. */
        {
            ConvSpec cc{det->l2f, det->wmisc[14], det->wmisc[15], 48, 4, 1, 1, 1, 0,
                        48, 48, 0, 0, 0, 0};
            cudaError_t e = launch_conv(cc, det->cls_raw, stream);
            if (e != cudaSuccess) return FDIT_FACE_ROI_ERR_CUDA;
            ConvSpec cd{det->cls_raw, det->wmisc[16], det->wmisc[17], 4, 4, 3, 3, 2, 1,
                        48, 48, 0, 0, 0, 1};
            e = launch_conv(cd, det->cls_dw, stream);
            if (e != cudaSuccess) return FDIT_FACE_ROI_ERR_CUDA;
            e = launch_d2s(det->cls_dw, det->cls_d2s, 1, 24, 24, stream);
            if (e != cudaSuccess) return FDIT_FACE_ROI_ERR_CUDA;

            ConvSpec rc{det->l2f, det->wmisc[18], det->wmisc[19], 48, 64, 1, 1, 1, 0,
                        48, 48, 0, 0, 0, 0};
            e = launch_conv(rc, det->reg_raw, stream);
            if (e != cudaSuccess) return FDIT_FACE_ROI_ERR_CUDA;
            ConvSpec rd{det->reg_raw, det->wmisc[20], det->wmisc[21], 64, 64, 3, 3, 2, 1,
                        48, 48, 0, 0, 0, 1};
            e = launch_conv(rd, det->reg_dw, stream);
            if (e != cudaSuccess) return FDIT_FACE_ROI_ERR_CUDA;
            e = launch_d2s(det->reg_dw, det->reg_d2s, kRegDim, 24, 24, stream);
            if (e != cudaSuccess) return FDIT_FACE_ROI_ERR_CUDA;
        }

        /* 6. Single D2H of the raw heads (156 KiB), then CPU decode + NMS. */
        {
            cudaError_t e = cudaMemcpyAsync(det->h_cls.data(), det->cls_d2s,
                                            kNumCells * sizeof(float), cudaMemcpyDeviceToHost,
                                            stream);
            if (e != cudaSuccess) return FDIT_FACE_ROI_ERR_CUDA;
            e = cudaMemcpyAsync(det->h_reg.data(), det->reg_d2s,
                                (size_t)kNumCells * kRegDim * sizeof(float),
                                cudaMemcpyDeviceToHost, stream);
            if (e != cudaSuccess) return FDIT_FACE_ROI_ERR_CUDA;
            e = cudaStreamSynchronize(stream);
            if (e != cudaSuccess) return FDIT_FACE_ROI_ERR_CUDA;
        }

        const float ox = (float)width * 0.5f - 0.5f * S;
        const float oy = (float)height * 0.5f - 0.5f * S;
        int32_t ncand = 0;
        for (int32_t cell = 0; cell < kNumCells; ++cell) {
            float c = det->h_cls[cell];
            c = fminf(fmaxf(c, -kClsClamp), kClsClamp);
            const float sc = 1.0f / (1.0f + expf(-c));
            if (!(sc >= score_thresh)) continue;
            /* h_reg is NCHW from bf_d2s_kernel: element (k, cell) at k*kNumCells+cell. */
            const float* rbase = det->h_reg.data();
            float rr[kRegDim];
            for (int32_t k = 0; k < kRegDim; ++k) rr[k] = rbase[(size_t)k * kNumCells + cell];
            const int32_t gx = cell % kGrid, gy = cell / kGrid;
            const float cx = ((float)gx + 0.5f) / (float)kGrid;
            const float cy = ((float)gy + 0.5f) / (float)kGrid;
            /* BlazeFace box decode: xc=cx+r0/192, yc=cy+r1/192, w=r2/192, h=r3/192. */
            const float xc = cx + rr[0] / kRegScale, yc = cy + rr[1] / kRegScale;
            const float bw = rr[2] / kRegScale, bh = rr[3] / kRegScale;
            float bx0 = ox + (xc - 0.5f * bw) * S;
            float by0 = oy + (yc - 0.5f * bh) * S;
            float bx1 = ox + (xc + 0.5f * bw) * S;
            float by1 = oy + (yc + 0.5f * bh) * S;
            bx0 = fminf(fmaxf(bx0, 0.0f), (float)width);
            bx1 = fminf(fmaxf(bx1, 0.0f), (float)width);
            by0 = fminf(fmaxf(by0, 0.0f), (float)height);
            by1 = fminf(fmaxf(by1, 0.0f), (float)height);
            if (!(bx1 > bx0) || !(by1 > by0)) continue;
            Cand& cd = det->cands[ncand++];
            cd.score = sc;
            cd.b[0] = bx0; cd.b[1] = by0; cd.b[2] = bx1; cd.b[3] = by1;
            for (int32_t k = 0; k < 6; ++k) {
                cd.kp[2 * k]     = ox + (cx + rr[4 + 2 * k] / kRegScale) * S;
                cd.kp[2 * k + 1] = oy + (cy + rr[5 + 2 * k] / kRegScale) * S;
            }
        }

        /* MediaPipe weighted NMS: candidates overlapping a KEPT box (IoU > 0.5)
         * join its cluster; the cluster keeps the MAX score and its box/kp are the
         * score-weighted average of all members. */
        std::sort(det->cands.begin(), det->cands.begin() + ncand,
                  [](const Cand& a, const Cand& b) { return a.score > b.score; });
        std::vector<float> wsum(max_dets > 0 ? (size_t)max_dets : 1, 0.0f);
        int32_t kept = 0;
        for (int32_t i = 0; i < ncand && kept < max_dets; ++i) {
            const Cand& c = det->cands[i];
            int32_t match = -1;
            for (int32_t j = 0; j < kept; ++j) {
                if (box_iou(c.b, &out_dets[j].x0) > kNmsIou) { match = j; break; }
            }
            if (match >= 0) {
                FditFaceDetection& o = out_dets[match];
                const float wk = wsum[match], wc = c.score;
                const float tot = wk + wc;
                const float fk = wk / tot, fc = wc / tot;
                o.x0 = fk * o.x0 + fc * c.b[0];
                o.y0 = fk * o.y0 + fc * c.b[1];
                o.x1 = fk * o.x1 + fc * c.b[2];
                o.y1 = fk * o.y1 + fc * c.b[3];
                for (int32_t t = 0; t < 12; ++t)
                    o.kp[t] = fk * o.kp[t] + fc * c.kp[t];
                o.score = fmaxf(o.score, c.score); /* keep max score */
                wsum[match] = tot;
                continue;
            }
            FditFaceDetection& o = out_dets[kept];
            o.x0 = c.b[0]; o.y0 = c.b[1]; o.x1 = c.b[2]; o.y1 = c.b[3]; o.score = c.score;
            std::memcpy(o.kp, c.kp, sizeof(c.kp));
            wsum[kept] = c.score;
            ++kept;
        }
        *out_count = kept;
        return FDIT_FACE_ROI_OK;
    } catch (...) {
        return FDIT_FACE_ROI_ERR_INTERNAL;
    }
}

FDIT_API int32_t fdit_face_roi_to_optical_rois(const FditFaceDetection* dets, int32_t count,
                                               FditFaceRoi* out_rois, int32_t max_rois) {
    if (!dets || !out_rois || count < 0 || max_rois < 0) return FDIT_FACE_ROI_ERR_ARG;
    int32_t emitted = 0;
    for (int32_t i = 0; i < count && emitted < max_rois; ++i) {
        const FditFaceDetection& d = dets[i];
        if (!std::isfinite(d.x0) || !std::isfinite(d.y0) || !std::isfinite(d.x1) ||
            !std::isfinite(d.y1) || !(d.x1 > d.x0) || !(d.y1 > d.y0))
            continue;
        FditFaceRoi& r = out_rois[emitted++];
        r.x0 = d.x0; r.y0 = d.y0; r.x1 = d.x1; r.y1 = d.y1;
        r.weight = fminf(fmaxf(std::isfinite(d.score) ? d.score : 0.0f, 0.0f), 1.0f);
        r.is_box = 0;
    }
    return emitted;
}

FDIT_API int32_t fdit_face_roi_dcr_d2s_index(int32_t dy, int32_t dx, int32_t c_out, int32_t c) {
    return (dy * 2 + dx) * c_out + c;
}

FDIT_API int32_t fdit_face_roi_nms_f32(const FditFaceDetection* dets, int32_t count,
                                       float iou_thresh, FditFaceDetection* out_dets,
                                       int32_t max_out) {
    if (!dets || !out_dets || count < 0 || max_out < 0 || !std::isfinite(iou_thresh))
        return FDIT_FACE_ROI_ERR_ARG;
    try {
        std::vector<FditFaceDetection> sorted;
        sorted.reserve((size_t)count);
        for (int32_t i = 0; i < count; ++i) {
            const FditFaceDetection& d = dets[i];
            if (!std::isfinite(d.score) || !std::isfinite(d.x0) || !std::isfinite(d.y0) ||
                !std::isfinite(d.x1) || !std::isfinite(d.y1) || !(d.x1 > d.x0) || !(d.y1 > d.y0))
                continue;
            sorted.push_back(d);
        }
        std::sort(sorted.begin(), sorted.end(),
                  [](const FditFaceDetection& a, const FditFaceDetection& b) {
                      return a.score > b.score;
                  });
        /* MediaPipe weighted NMS: overlapping candidates join the kept cluster;
         * cluster keeps the MAX score and box/kp become the score-weighted average. */
        std::vector<float> wsum((size_t)(max_out > 0 ? max_out : 1), 0.0f);
        int32_t kept = 0;
        for (int32_t i = 0; i < (int32_t)sorted.size() && kept < max_out; ++i) {
            int32_t match = -1;
            for (int32_t j = 0; j < kept; ++j) {
                const float a[4] = {sorted[i].x0, sorted[i].y0, sorted[i].x1, sorted[i].y1};
                const float b[4] = {out_dets[j].x0, out_dets[j].y0,
                                    out_dets[j].x1, out_dets[j].y1};
                if (box_iou(a, b) > iou_thresh) { match = j; break; }
            }
            if (match >= 0) {
                FditFaceDetection& o = out_dets[match];
                const float wk = wsum[match], wc = sorted[i].score;
                const float tot = wk + wc;
                const float fk = wk / tot, fc = wc / tot;
                o.x0 = fk * o.x0 + fc * sorted[i].x0;
                o.y0 = fk * o.y0 + fc * sorted[i].y0;
                o.x1 = fk * o.x1 + fc * sorted[i].x1;
                o.y1 = fk * o.y1 + fc * sorted[i].y1;
                for (int32_t t = 0; t < 12; ++t)
                    o.kp[t] = fk * o.kp[t] + fc * sorted[i].kp[t];
                o.score = fmaxf(o.score, sorted[i].score);
                wsum[match] = tot;
                continue;
            }
            out_dets[kept] = sorted[i];
            wsum[kept] = sorted[i].score;
            ++kept;
        }
        return kept;
    } catch (...) {
        return FDIT_FACE_ROI_ERR_INTERNAL;
    }
}

FDIT_API int32_t fdit_face_roi_render_mask_f32(
    const FditFaceDetection* dets, int32_t count, int32_t width, int32_t height,
    int32_t protect_eyes_lips, float* d_mask_hw, cudaStream_t stream) {
    if (!d_mask_hw || width <= 0 || height <= 0 || count < 0) return FDIT_FACE_ROI_ERR_ARG;
    if (count > kMaxMaskDets) return FDIT_FACE_ROI_ERR_ARG;
    try {
        const int32_t total = width * height;
        if (count == 0) {
            cudaError_t e = cudaMemsetAsync(d_mask_hw, 0, (size_t)total * sizeof(float), stream);
            return (e == cudaSuccess) ? FDIT_FACE_ROI_OK : FDIT_FACE_ROI_ERR_CUDA;
        }
        if (!dets) return FDIT_FACE_ROI_ERR_ARG;
        cudaError_t e = cudaMemcpyToSymbolAsync(c_mask_dets, dets,
                                                (size_t)count * sizeof(FditFaceDetection), 0,
                                                cudaMemcpyHostToDevice, stream);
        if (e != cudaSuccess) return FDIT_FACE_ROI_ERR_CUDA;
        bf_mask_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
            width, height, protect_eyes_lips ? 1 : 0, count, d_mask_hw);
        e = cudaGetLastError();
        return (e == cudaSuccess) ? FDIT_FACE_ROI_OK : FDIT_FACE_ROI_ERR_CUDA;
    } catch (...) {
        return FDIT_FACE_ROI_ERR_INTERNAL;
    }
}

} /* extern "C" */
