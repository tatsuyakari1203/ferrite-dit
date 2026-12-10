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
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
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

    /* FD-W30g: pinned host readback buffers (156 KiB total) for the trunk D2H.
     * nullptr when host pinning is unavailable -> clean pageable fallback. */
    float* h_cls_pinned = nullptr;
    float* h_reg_pinned = nullptr;

    /* FD-W30g: resolution- & pointer-independent full-trunk CUDA Graph.
     * trunk_graph_exec depends ONLY on fixed handle-owned buffers, so ONE exec
     * serves every resolution / input pointer / stream. graph_capture_failed
     * latches a one-time capture failure -> permanent clean eager fallback. */
    cudaGraphExec_t trunk_graph_exec = nullptr;
    cudaStream_t graph_stream = nullptr;   /* lazily created non-blocking capture stream */
    bool graph_capture_failed = false;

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

    /* Pinned host readback ptr when available, else the pageable vector data. */
    float* cls_host_ptr() { return h_cls_pinned ? h_cls_pinned : h_cls.data(); }
    const float* cls_host_ptr() const { return h_cls_pinned ? h_cls_pinned : h_cls.data(); }
    float* reg_host_ptr() { return h_reg_pinned ? h_reg_pinned : h_reg.data(); }
    const float* reg_host_ptr() const { return h_reg_pinned ? h_reg_pinned : h_reg.data(); }

    ~FditFaceRoiDetector() {
        /* Strict teardown order: graph exec + capture stream, then pinned host
         * buffers, then device allocs (zero VRAM & host leak; nullptr-checked). */
        if (trunk_graph_exec) (void)cudaGraphExecDestroy(trunk_graph_exec);
        trunk_graph_exec = nullptr;
        if (graph_stream) (void)cudaStreamDestroy(graph_stream);
        graph_stream = nullptr;
        if (h_cls_pinned) (void)cudaFreeHost(h_cls_pinned);
        h_cls_pinned = nullptr;
        if (h_reg_pinned) (void)cudaFreeHost(h_reg_pinned);
        h_reg_pinned = nullptr;
        for (void* p : allocs) if (p) (void)cudaFree(p);
        allocs.clear();
    }
};

/* ---- FD-W30g hop-2: fused trunk kernels (static linkage -> ZERO new global
 * kernel symbols leaked). Each replicates the EXACT FMA order of
 * bf_conv_kernel / bf_add_relu_kernel so the fused GRAPH path stays
 * 0-bit-diff against the LEGACY bf_conv eager reference path. ---- */

/* Stem conv 3->32, 3x3 s=2 pad=1 + ReLU: 192^2 x 3 -> 96^2 x 32.
 * 2D grid (16,16,C): zero div/mod; interior branchless fast path with the
 * EXACT bf_conv_kernel FMA order (continue-skipped border taps contribute
 * nothing to the same accumulator sequence). */
static __global__ void bf_stem3x3_s2(const float* __restrict__ in, const float* __restrict__ w,
                                     const float* __restrict__ b, float* __restrict__ out) {
    const int32_t ox = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t oy = blockIdx.y * blockDim.y + threadIdx.y;
    const int32_t co = blockIdx.z;
    if (ox >= 96 || oy >= 96) return;
    const int32_t iy0 = oy * 2 - 1;
    const int32_t ix0 = ox * 2 - 1;
    float acc = b ? b[co] : 0.0f;
    if (iy0 >= 0 && iy0 + 2 < 192 && ix0 >= 0 && ix0 + 2 < 192) {
        for (int32_t ci = 0; ci < 3; ++ci) {
            const float* ip = in + (int64_t)ci * 192 * 192;
            const float* wp = w + (int64_t)(co * 3 + ci) * 9;
            for (int32_t ky = 0; ky < 3; ++ky)
                for (int32_t kx = 0; kx < 3; ++kx)
                    acc += wp[ky * 3 + kx] * ip[(iy0 + ky) * 192 + ix0 + kx];
        }
    } else {
        for (int32_t ci = 0; ci < 3; ++ci) {
            const float* ip = in + (int64_t)ci * 192 * 192;
            const float* wp = w + (int64_t)(co * 3 + ci) * 9;
            for (int32_t ky = 0; ky < 3; ++ky) {
                const int32_t iy = iy0 + ky;
                if (iy < 0 || iy >= 192) continue;
                for (int32_t kx = 0; kx < 3; ++kx) {
                    const int32_t ix = ix0 + kx;
                    if (ix < 0 || ix >= 192) continue;
                    acc += wp[ky * 3 + kx] * ip[iy * 192 + ix];
                }
            }
        }
    }
    out[(co * 96 + oy) * 96 + ox] = fmaxf(acc, 0.0f);
}

/* Depthwise 3x3 pad=1 with compile-time stride S (groups==cin): FRBlock dw1
 * (S=1|2), dw2 (S=1) and head depthwise convs (S=2). No ReLU (matches graph). */
template<int32_t S>
static __global__ void bf_dw3x3(const float* __restrict__ in, const float* __restrict__ w,
                                const float* __restrict__ b, float* __restrict__ out,
                                int32_t cin, int32_t hin, int32_t win) {
    const int32_t h1 = (hin - 1) / S + 1, w1 = (win - 1) / S + 1; /* conv_out(n,3,S,1) */
    const int32_t ox = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t oy = blockIdx.y * blockDim.y + threadIdx.y;
    const int32_t co = blockIdx.z;
    if (ox >= w1 || oy >= h1 || co >= cin) return;
    const int32_t iy0 = oy * S - 1;
    const int32_t ix0 = ox * S - 1;
    float acc = b ? b[co] : 0.0f;
    const float* ip = in + (int64_t)co * hin * win;   /* depthwise: ci == co */
    const float* wp = w + (int64_t)co * 9;
    if (iy0 >= 0 && iy0 + 2 < hin && ix0 >= 0 && ix0 + 2 < win) {
        for (int32_t ky = 0; ky < 3; ++ky)
            for (int32_t kx = 0; kx < 3; ++kx)
                acc += wp[ky * 3 + kx] * ip[(iy0 + ky) * win + ix0 + kx];
    } else {
        for (int32_t ky = 0; ky < 3; ++ky) {
            const int32_t iy = iy0 + ky;
            if (iy < 0 || iy >= hin) continue;
            for (int32_t kx = 0; kx < 3; ++kx) {
                const int32_t ix = ix0 + kx;
                if (ix < 0 || ix >= win) continue;
                acc += wp[ky * 3 + kx] * ip[iy * win + ix];
            }
        }
    }
    out[(co * h1 + oy) * w1 + ox] = acc;
}

/* Pointwise 1x1 s=1 p=0, optional final ReLU: FRBlock pw1(+ReLU), FPN top/reduce
 * convs, reg head conv. 2D grid (ceil(hw/TPB), ceil(cout/4)): zero div/mod;
 * hw>=576 uses a 4-channels-per-thread block of TPB threads, hw<576 uses a block
 * of 32. The ci loop is OUTER so each input load feeds all up-to-4 accumulators
 * once into registers a0..a3; per-output-element FMA order stays exactly the
 * bf_conv_kernel order (acc starts at bias, += w*x over ci ascending). */
template<int32_t TPB>
static __global__ void bf_pw1x1_c1(const float* __restrict__ in, const float* __restrict__ w,
                                   const float* __restrict__ b, float* __restrict__ out,
                                   int32_t cin, int32_t cout, int32_t hw, int32_t relu) {
    const int32_t sp = blockIdx.x * TPB + threadIdx.x;
    /* TPB==32 launches grid.y == cout (1 ch/thr block); TPB>=128 uses 4 ch/thr. */
    const int32_t c0 = (TPB == 32) ? blockIdx.y : blockIdx.y * 4;
    if (sp >= hw || c0 >= cout) return;
    if (TPB >= 128 && c0 + 4 <= cout) {
        float a0 = b ? b[c0 + 0] : 0.0f;
        float a1 = b ? b[c0 + 1] : 0.0f;
        float a2 = b ? b[c0 + 2] : 0.0f;
        float a3 = b ? b[c0 + 3] : 0.0f;
        for (int32_t ci = 0; ci < cin; ++ci) {
            const float x = in[(int64_t)ci * hw + sp];   /* loaded ONCE into regs */
            a0 += w[(int64_t)((c0 + 0) * cin + ci)] * x;
            a1 += w[(int64_t)((c0 + 1) * cin + ci)] * x;
            a2 += w[(int64_t)((c0 + 2) * cin + ci)] * x;
            a3 += w[(int64_t)((c0 + 3) * cin + ci)] * x;
        }
        out[(int64_t)(c0 + 0) * hw + sp] = relu ? fmaxf(a0, 0.0f) : a0;
        out[(int64_t)(c0 + 1) * hw + sp] = relu ? fmaxf(a1, 0.0f) : a1;
        out[(int64_t)(c0 + 2) * hw + sp] = relu ? fmaxf(a2, 0.0f) : a2;
        out[(int64_t)(c0 + 3) * hw + sp] = relu ? fmaxf(a3, 0.0f) : a3;
    } else {
        for (int32_t c4 = c0; c4 < c0 + (TPB == 32 ? 1 : 4) && c4 < cout; ++c4) {
            float acc = b ? b[c4] : 0.0f;
            for (int32_t ci = 0; ci < cin; ++ci)
                acc += w[(int64_t)(c4 * cin + ci)] * in[(int64_t)ci * hw + sp];
            out[(int64_t)c4 * hw + sp] = relu ? fmaxf(acc, 0.0f) : acc;
        }
    }
}

/* Pointwise 1x1 specialized for cout==4 (cls head conv): one thread per spatial
 * position computes all 4 output channels; the ci loop is OUTER so each input
 * load feeds all 4 accumulators once into registers a0..a3 with the exact
 * bf_conv_kernel per-element order. */
static __global__ void bf_pw1x1_c4(const float* __restrict__ in, const float* __restrict__ w,
                                   const float* __restrict__ b, float* __restrict__ out,
                                   int32_t cin, int32_t hw) {
    const int32_t sp = blockIdx.x * blockDim.x + threadIdx.x;
    if (sp >= hw) return;
    float a0 = b ? b[0] : 0.0f;
    float a1 = b ? b[1] : 0.0f;
    float a2 = b ? b[2] : 0.0f;
    float a3 = b ? b[3] : 0.0f;
    for (int32_t ci = 0; ci < cin; ++ci) {
        const float x = in[(int64_t)ci * hw + sp];   /* loaded ONCE into regs */
        a0 += w[(int64_t)(0 * cin + ci)] * x;
        a1 += w[(int64_t)(1 * cin + ci)] * x;
        a2 += w[(int64_t)(2 * cin + ci)] * x;
        a3 += w[(int64_t)(3 * cin + ci)] * x;
    }
    out[(int64_t)0 * hw + sp] = a0;   /* cls_conv carries no ReLU */
    out[(int64_t)1 * hw + sp] = a1;
    out[(int64_t)2 * hw + sp] = a2;
    out[(int64_t)3 * hw + sp] = a3;
}

/* FRBlock pw2 fused with [+residual] + ReLU: mirrors conv(relu=0) -> t1 then
 * add_relu(t1, resid?in:0, out, n, resid, relu=true) in ONE kernel (drops the
 * standalone add_relu trip and the t1 round-trip). Same 2D-grid scheme as
 * bf_pw1x1_c1 (outer-ci reg accumulators a0..a3 for hw>=576, block=32 below). */
template<int32_t TPB>
static __global__ void bf_pw2_res(const float* __restrict__ in, const float* __restrict__ w,
                                  const float* __restrict__ b, const float* __restrict__ res,
                                  float* __restrict__ out, int32_t cin, int32_t cout,
                                  int32_t hw, int32_t has_res) {
    const int32_t sp = blockIdx.x * TPB + threadIdx.x;
    /* TPB==32 launches grid.y == cout (1 ch/thr block); TPB>=128 uses 4 ch/thr. */
    const int32_t c0 = (TPB == 32) ? blockIdx.y : blockIdx.y * 4;
    if (sp >= hw || c0 >= cout) return;
    if (TPB >= 128 && c0 + 4 <= cout) {
        float a0 = b ? b[c0 + 0] : 0.0f;
        float a1 = b ? b[c0 + 1] : 0.0f;
        float a2 = b ? b[c0 + 2] : 0.0f;
        float a3 = b ? b[c0 + 3] : 0.0f;
        for (int32_t ci = 0; ci < cin; ++ci) {
            const float x = in[(int64_t)ci * hw + sp];   /* loaded ONCE into regs */
            a0 += w[(int64_t)((c0 + 0) * cin + ci)] * x;
            a1 += w[(int64_t)((c0 + 1) * cin + ci)] * x;
            a2 += w[(int64_t)((c0 + 2) * cin + ci)] * x;
            a3 += w[(int64_t)((c0 + 3) * cin + ci)] * x;
        }
        /* mirrors bf_add_relu_kernel exactly: acc += res, then ReLU. */
        out[(int64_t)(c0 + 0) * hw + sp] = fmaxf(a0 + (has_res ? res[(int64_t)(c0 + 0) * hw + sp] : 0.0f), 0.0f);
        out[(int64_t)(c0 + 1) * hw + sp] = fmaxf(a1 + (has_res ? res[(int64_t)(c0 + 1) * hw + sp] : 0.0f), 0.0f);
        out[(int64_t)(c0 + 2) * hw + sp] = fmaxf(a2 + (has_res ? res[(int64_t)(c0 + 2) * hw + sp] : 0.0f), 0.0f);
        out[(int64_t)(c0 + 3) * hw + sp] = fmaxf(a3 + (has_res ? res[(int64_t)(c0 + 3) * hw + sp] : 0.0f), 0.0f);
    } else {
        for (int32_t c4 = c0; c4 < c0 + (TPB == 32 ? 1 : 4) && c4 < cout; ++c4) {
            float acc = b ? b[c4] : 0.0f;
            for (int32_t ci = 0; ci < cin; ++ci)
                acc += w[(int64_t)(c4 * cin + ci)] * in[(int64_t)ci * hw + sp];
            acc += has_res ? res[(int64_t)c4 * hw + sp] : 0.0f; /* mirrors bf_add_relu_kernel */
            out[(int64_t)c4 * hw + sp] = fmaxf(acc, 0.0f);
        }
    }
}

/* FPN lateral fused: conv(+ReLU) added onto the upsampled feature in ONE kernel:
 * mirrors lateral_conv(relu=1) -> lat then add_relu(up, lat, up, n, true, false).
 * Same 2D-grid scheme as bf_pw1x1_c1 (outer-ci reg accumulators a0..a3). */
template<int32_t TPB>
static __global__ void bf_lat_fuse(const float* __restrict__ in, const float* __restrict__ w,
                                   const float* __restrict__ b, const float* __restrict__ res,
                                   float* __restrict__ out, int32_t cin, int32_t cout,
                                   int32_t hw) {
    const int32_t sp = blockIdx.x * TPB + threadIdx.x;
    /* TPB==32 launches grid.y == cout (1 ch/thr block); TPB>=128 uses 4 ch/thr. */
    const int32_t c0 = (TPB == 32) ? blockIdx.y : blockIdx.y * 4;
    if (sp >= hw || c0 >= cout) return;
    if (TPB >= 128 && c0 + 4 <= cout) {
        float a0 = b ? b[c0 + 0] : 0.0f;
        float a1 = b ? b[c0 + 1] : 0.0f;
        float a2 = b ? b[c0 + 2] : 0.0f;
        float a3 = b ? b[c0 + 3] : 0.0f;
        for (int32_t ci = 0; ci < cin; ++ci) {
            const float x = in[(int64_t)ci * hw + sp];   /* loaded ONCE into regs */
            a0 += w[(int64_t)((c0 + 0) * cin + ci)] * x;
            a1 += w[(int64_t)((c0 + 1) * cin + ci)] * x;
            a2 += w[(int64_t)((c0 + 2) * cin + ci)] * x;
            a3 += w[(int64_t)((c0 + 3) * cin + ci)] * x;
        }
        out[(int64_t)(c0 + 0) * hw + sp] = fmaxf(a0, 0.0f) + res[(int64_t)(c0 + 0) * hw + sp];
        out[(int64_t)(c0 + 1) * hw + sp] = fmaxf(a1, 0.0f) + res[(int64_t)(c0 + 1) * hw + sp];
        out[(int64_t)(c0 + 2) * hw + sp] = fmaxf(a2, 0.0f) + res[(int64_t)(c0 + 2) * hw + sp];
        out[(int64_t)(c0 + 3) * hw + sp] = fmaxf(a3, 0.0f) + res[(int64_t)(c0 + 3) * hw + sp];
    } else {
        for (int32_t c4 = c0; c4 < c0 + (TPB == 32 ? 1 : 4) && c4 < cout; ++c4) {
            float acc = b ? b[c4] : 0.0f;
            for (int32_t ci = 0; ci < cin; ++ci)
                acc += w[(int64_t)(c4 * cin + ci)] * in[(int64_t)ci * hw + sp];
            out[(int64_t)c4 * hw + sp] = fmaxf(acc, 0.0f) + res[(int64_t)c4 * hw + sp];
        }
    }
}

/* ---- Host launch helpers for the fused kernels (static linkage). ---- */
static cudaError_t launch_stem3x3_s2(const float* in, const float* w, const float* b,
                                     float* out, cudaStream_t st) {
    bf_stem3x3_s2<<<dim3((96 + 15) / 16, (96 + 15) / 16, 32), dim3(16, 16, 1), 0, st>>>(in, w, b, out);
    return cudaGetLastError();
}

template<int32_t S>
static cudaError_t launch_dw3x3(const float* in, const float* w, const float* b,
                                float* out, int32_t cin, int32_t hin, int32_t win,
                                cudaStream_t st) {
    const int32_t h1 = (hin - 1) / S + 1, w1 = (win - 1) / S + 1;
    if (w1 <= 8)
        bf_dw3x3<S><<<dim3((w1 + 7) / 8, (h1 + 7) / 8, cin), dim3(8, 8, 1), 0, st>>>(
            in, w, b, out, cin, hin, win);
    else
        bf_dw3x3<S><<<dim3((w1 + 15) / 16, (h1 + 15) / 16, cin), dim3(16, 16, 1), 0, st>>>(
            in, w, b, out, cin, hin, win);
    return cudaGetLastError();
}

static cudaError_t launch_pw1x1_c1(const float* in, const float* w, const float* b,
                                   float* out, int32_t cin, int32_t cout, int32_t hw,
                                   int32_t relu, cudaStream_t st) {
    if (hw >= 576)
        bf_pw1x1_c1<128><<<dim3((hw + 127) / 128, (cout + 3) / 4), dim3(128), 0, st>>>(
            in, w, b, out, cin, cout, hw, relu);
    else
        bf_pw1x1_c1<32><<<dim3((hw + 31) / 32, cout), dim3(32), 0, st>>>(
            in, w, b, out, cin, cout, hw, relu);
    return cudaGetLastError();
}

static cudaError_t launch_pw1x1_c4(const float* in, const float* w, const float* b,
                                   float* out, int32_t cin, int32_t hw, cudaStream_t st) {
    bf_pw1x1_c4<<<(hw + 255) / 256, 256, 0, st>>>(in, w, b, out, cin, hw);
    return cudaGetLastError();
}

static cudaError_t launch_pw2_res(const float* in, const float* w, const float* b,
                                  const float* res, float* out, int32_t cin, int32_t cout,
                                  int32_t hw, int32_t has_res, cudaStream_t st) {
    if (hw >= 576)
        bf_pw2_res<128><<<dim3((hw + 127) / 128, (cout + 3) / 4), dim3(128), 0, st>>>(
            in, w, b, res, out, cin, cout, hw, has_res);
    else
        bf_pw2_res<32><<<dim3((hw + 31) / 32, cout), dim3(32), 0, st>>>(
            in, w, b, res, out, cin, cout, hw, has_res);
    return cudaGetLastError();
}

static cudaError_t launch_lat_fuse(const float* in, const float* w, const float* b,
                                   const float* res, float* out, int32_t cin, int32_t cout,
                                   int32_t hw, cudaStream_t st) {
    if (hw >= 576)
        bf_lat_fuse<128><<<dim3((hw + 127) / 128, (cout + 3) / 4), dim3(128), 0, st>>>(
            in, w, b, res, out, cin, cout, hw);
    else
        bf_lat_fuse<32><<<dim3((hw + 31) / 32, cout), dim3(32), 0, st>>>(
            in, w, b, res, out, cin, cout, hw);
    return cudaGetLastError();
}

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
/* Host-precomputed compact per-face record for the tile-culled speed-of-light
 * kernel (Wave FD-W32f). Legacy dets and SoL prep NEVER execute concurrently in
 * one call, so ONE constant-memory union holds both layouts: max(68 B, 96 B) *
 * 512 = 49,152 B <= 64 KiB, zero extra cmem, zero device alloc, CUDA-Graph
 * capture safe (cudaMemcpyToSymbolAsync takes c_mask_mem at offset 0). */
struct alignas(16) MaskFacePrep {
    float cx, cy;                 /* face box center */
    float cr, sr;                 /* roll cos/sin from the eye line */
    float rx, ry;                 /* super-ellipse semi-axes (0.62*w, 0.78*h) */
    float bx0, by0, bx1, by1;     /* conservative rotated AABB (1.10x semi-axes) */
    float e0x, e0y, e1x, e1y;     /* eye landmark centers (kp0/kp1, kp2/kp3) */
    float mx, my;                 /* mouth landmark center (kp6/kp7) */
    float e_rx, e_ry;             /* eye cutout radii (0.20*w, 0.14*h) */
    float m_rx, m_ry;             /* mouth cutout radii (0.24*w, 0.16*h) */
    uint32_t cut_flags;           /* bit0 kp0/1 finite, bit1 kp2/3, bit2 kp6/7 */
};

static __constant__ union CMaskMem {
    FditFaceDetection dets[kMaxMaskDets]; /* legacy layout */
    MaskFacePrep prep[kMaxMaskDets];      /* speed-of-light layout */
} c_mask_mem;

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
        const FditFaceDetection& d = c_mask_mem.dets[i]; /* reference: no struct copy */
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

/* FD-W30g hop-2: FRBlock with fused specialized kernels: dw1(s=stride) ->
 * pw1(+ReLU) -> dw2(s=1) -> pw2+[res]+ReLU fused in ONE kernel (drops the
 * standalone add_relu trip and the t1 round-trip). Exact FMA order of
 * run_frblock -> 0-bit-diff vs the LEGACY generic path. */
static cudaError_t run_frblock_fused(const FditFaceRoiDetector& det, const float* const* w8,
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
    /* dw1(s=stride) -> t1 */
    cudaError_t e = (stride == 2)
        ? launch_dw3x3<2>(in, dw1w, dw1b, det.t1, in_ch, hin, win, st)
        : launch_dw3x3<1>(in, dw1w, dw1b, det.t1, in_ch, hin, win, st);
    if (e != cudaSuccess) return e;
    /* pw1(+ReLU) t1 -> t2 */
    e = launch_pw1x1_c1(det.t1, pw1w, pw1b, det.t2, in_ch, mid_ch, h1 * w1, 1, st);
    if (e != cudaSuccess) return e;
    /* dw2(s=1) t2 -> t3 */
    e = launch_dw3x3<1>(det.t2, dw2w, dw2b, det.t3, mid_ch, h1, w1, st);
    if (e != cudaSuccess) return e;
    /* pw2 + [residual] + ReLU fused: writes `out` directly (no t1 round-trip). */
    const bool resid = (in_ch == out_ch) && (stride == 1);
    return launch_pw2_res(det.t3, pw2w, pw2b, resid ? in : nullptr, out, mid_ch, out_ch,
                          h1 * w1, resid ? 1 : 0, st);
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

/* ---- FD-W30g: full-trunk launch (Steps 2..6), resolution- & pointer-independent.
 * Depends ONLY on fixed handle-owned buffers (norm -> ... -> cls_d2s/reg_d2s ->
 * pinned host readback) plus the caller-provided host destinations and stream:
 * ZERO dependence on d_rgb_hwc / width / height / input_is_srgb / score_thresh,
 * so the whole trunk is CUDA-Graph capturable once and replayable at any
 * resolution with any input pointer. Zero-copy FPN taps: blocks 4/7/10 write
 * det.tap0/tap1/tap2 DIRECTLY (no D2D cudaMemcpyAsync). ---- */
static cudaError_t launch_trunk(const FditFaceRoiDetector& det, float* cls_dst,
                                float* reg_dst, cudaStream_t st) {
    /* 2. Stem conv fused: bf_stem3x3_s2 (3->32 s=2 pad=1 + ReLU) -> pingA. */
    cudaError_t e = launch_stem3x3_s2(det.norm, det.wmisc[0], det.wmisc[1], det.pingA, st);
    if (e != cudaSuccess) return e;

    /* 3. Backbone FRBlocks with ping-pong; blocks 4/7/10 write their FPN tap
     * DIRECTLY into det.tap0/tap1/tap2. Pointer invariant: after block 4
     * cur=tap0/nxt=pingA; after block 7 cur=tap1/nxt=pingA; after block 10
     * cur=tap2/nxt=pingA. Every block has disjoint in/out (block 5: tap0->pingA
     * s=2; block 6: pingA->pingB; block 7: pingB->tap1 residual; block 8:
     * tap1->pingA s=2; block 9: pingA->pingB; block 10: pingB->tap2 residual;
     * block 11: tap2->pingA s=2; blocks 12..14 ping-pong pingA<->pingB) and the
     * taps are NEVER overwritten afterwards -- they stay pristine for the FPN. */
    float* cur = det.pingA;
    float* nxt = det.pingB;
    for (int32_t i = 0; i < 15; ++i) {
        const BkCfg& b = kBk[i];
        const int32_t hin = (i == 0) ? 96 : kBkRes[i - 1]; /* post-stem side for block 0 */
        float* out = nxt;
        if (i == 4) out = det.tap0;
        else if (i == 7) out = det.tap1;
        else if (i == 10) out = det.tap2;
        e = run_frblock_fused(det, det.frb_w[i], b.in, b.mid, b.out, b.stride,
                              cur, out, hin, hin, st);
        if (e != cudaSuccess) return e;
        if (i == 4 || i == 7 || i == 10) {
            cur = out;        /* tap stays pristine for the FPN */
            nxt = det.pingA;  /* block 5/8/11 reads the tap and writes pingA */
        } else {
            std::swap(cur, nxt);
            nxt = (cur == det.pingA) ? det.pingB : det.pingA;
        }
    }
    /* After 15 blocks cur holds the 384@6^2 backbone output (pingB). */

    /* 4. FPN: top_conv -> L0 -> L1 -> L2 (lateral convs fused with the add:
     * bf_lat_fuse drops the lat buffer trip + standalone add_relu trips). */
    {
        e = launch_pw1x1_c1(cur, det.wmisc[2], det.wmisc[3], det.top6, 384, 96, 6 * 6, 1, st);
        if (e != cudaSuccess) return e;

        /* L0: upsample(top6) + fused ReLU(lateral_convs.2(tap2)) + add -> l0a. */
        e = launch_up2(det.top6, det.l0a, 96, 6, st);
        if (e != cudaSuccess) return e;
        e = launch_lat_fuse(det.tap2, det.wmisc[4], det.wmisc[5], det.l0a, det.l0a,
                            192, 96, 12 * 12, st);
        if (e != cudaSuccess) return e;
        e = run_frblock_fused(det, det.frb_w[15], 96, 48, 96, 1,
                              det.l0a, det.l0b, 12, 12, st);
        if (e != cudaSuccess) return e;
        e = run_frblock_fused(det, det.frb_w[16], 96, 48, 96, 1,
                              det.l0b, det.l0a, 12, 12, st);
        if (e != cudaSuccess) return e;
        e = launch_pw1x1_c1(det.l0a, det.wmisc[10], det.wmisc[11], det.l0b,
                            96, 64, 12 * 12, 1, st);
        if (e != cudaSuccess) return e;

        /* L1: upsample(l0b) + fused ReLU(lateral_convs.1(tap1)) + add -> l1a. */
        e = launch_up2(det.l0b, det.l1a, 64, 12, st);
        if (e != cudaSuccess) return e;
        e = launch_lat_fuse(det.tap1, det.wmisc[6], det.wmisc[7], det.l1a, det.l1a,
                            128, 64, 24 * 24, st);
        if (e != cudaSuccess) return e;
        e = run_frblock_fused(det, det.frb_w[17], 64, 32, 64, 1,
                              det.l1a, det.l1b, 24, 24, st);
        if (e != cudaSuccess) return e;
        e = run_frblock_fused(det, det.frb_w[18], 64, 32, 64, 1,
                              det.l1b, det.l1a, 24, 24, st);
        if (e != cudaSuccess) return e;
        e = launch_pw1x1_c1(det.l1a, det.wmisc[12], det.wmisc[13], det.l1b,
                            64, 48, 24 * 24, 1, st);
        if (e != cudaSuccess) return e;

        /* L2: upsample(l1b) + fused ReLU(lateral_convs.0(tap0)) + add -> l2a. */
        e = launch_up2(det.l1b, det.l2a, 48, 24, st);
        if (e != cudaSuccess) return e;
        e = launch_lat_fuse(det.tap0, det.wmisc[8], det.wmisc[9], det.l2a, det.l2a,
                            64, 48, 48 * 48, st);
        if (e != cudaSuccess) return e;
        e = run_frblock_fused(det, det.frb_w[19], 48, 24, 48, 1,
                              det.l2a, det.l2f, 48, 48, st);
        if (e != cudaSuccess) return e;
    }

    /* 5. Heads fused: cls conv via bf_pw1x1_c4 (cout==4), reg conv via
     * bf_pw1x1_c1; depthwise s=2 via bf_dw3x3<2>; DCR DepthToSpace r=2. */
    {
        e = launch_pw1x1_c4(det.l2f, det.wmisc[14], det.wmisc[15], det.cls_raw,
                            48, kGrid * kGrid, st);
        if (e != cudaSuccess) return e;
        e = launch_dw3x3<2>(det.cls_raw, det.wmisc[16], det.wmisc[17], det.cls_dw,
                            4, kGrid, kGrid, st);
        if (e != cudaSuccess) return e;
        e = launch_d2s(det.cls_dw, det.cls_d2s, 1, kGrid / 2, kGrid / 2, st);
        if (e != cudaSuccess) return e;

        e = launch_pw1x1_c1(det.l2f, det.wmisc[18], det.wmisc[19], det.reg_raw,
                            48, 64, kGrid * kGrid, 0, st);
        if (e != cudaSuccess) return e;
        e = launch_dw3x3<2>(det.reg_raw, det.wmisc[20], det.wmisc[21], det.reg_dw,
                            64, kGrid, kGrid, st);
        if (e != cudaSuccess) return e;
        e = launch_d2s(det.reg_dw, det.reg_d2s, kRegDim, kGrid / 2, kGrid / 2, st);
        if (e != cudaSuccess) return e;
    }

    /* 6. Async D2H of the raw heads (156 KiB) into the pinned host buffers --
     * WITHOUT cudaStreamSynchronize so the trunk stays CUDA-Graph capturable.
     * Byte counts are multiplied by sizeof(float) (never .size() alone). */
    e = cudaMemcpyAsync(cls_dst, det.cls_d2s,
                                    (size_t)kNumCells * sizeof(float),
                                    cudaMemcpyDeviceToHost, st);
    if (e != cudaSuccess) return e;
    e = cudaMemcpyAsync(reg_dst, det.reg_d2s,
                        (size_t)kNumCells * kRegDim * sizeof(float),
                        cudaMemcpyDeviceToHost, st);
    if (e != cudaSuccess) return e;
    return cudaSuccess;
}

/* ---- FD-W30g hop-2 LEGACY reference trunk: the verbatim pre-fusion W8 path
 * (generic bf_conv_kernel convs + run_frblock add_relu trips + D2D tap copies at
 * blocks 4/7/10). FDIT_FACE_ROI_LEGACY=1 runs this eagerly as the bitwise
 * reference for the fused GRAPH path. ---- */
static cudaError_t launch_trunk_legacy(const FditFaceRoiDetector& det, float* cls_dst,
                                       float* reg_dst, cudaStream_t st) {
    /* 2. Stem conv 3->32 s=2 pad=1 + ReLU -> pingA (32@96^2). */
    {
        ConvSpec s{det.norm, det.wmisc[0], det.wmisc[1], 3, 32, 3, 3, 2, 1,
                   kInSize, kInSize, 0, 0, 1, 0};
        cudaError_t e = launch_conv(s, det.pingA, st);
        if (e != cudaSuccess) return e;
    }

    /* 3. Backbone FRBlocks with ping-pong; capture taps at blocks 4/7/10. */
    float* cur = det.pingA;
    float* nxt = det.pingB;
    for (int32_t i = 0; i < 15; ++i) {
        const BkCfg& b = kBk[i];
        const int32_t hin = (i == 0) ? 96 : kBkRes[i - 1]; /* post-stem side for block 0 */
        cudaError_t e = run_frblock(det, det.frb_w[i], b.in, b.mid, b.out, b.stride,
                                    cur, nxt, hin, hin, st);
        if (e != cudaSuccess) return e;
        if (i == 4) {
            e = cudaMemcpyAsync(det.tap0, nxt, 64u * 48u * 48u * sizeof(float),
                                cudaMemcpyDeviceToDevice, st);
            if (e != cudaSuccess) return e;
        } else if (i == 7) {
            e = cudaMemcpyAsync(det.tap1, nxt, 128u * 24u * 24u * sizeof(float),
                                cudaMemcpyDeviceToDevice, st);
            if (e != cudaSuccess) return e;
        } else if (i == 10) {
            e = cudaMemcpyAsync(det.tap2, nxt, 192u * 12u * 12u * sizeof(float),
                                cudaMemcpyDeviceToDevice, st);
            if (e != cudaSuccess) return e;
        }
        std::swap(cur, nxt);
        nxt = (cur == det.pingA) ? det.pingB : det.pingA;
    }
    /* After 15 blocks cur holds the 384@6^2 backbone output. */

    /* 4. FPN: top_conv -> L0 -> L1 -> L2. */
    {
        ConvSpec s{cur, det.wmisc[2], det.wmisc[3], 384, 96, 1, 1, 1, 0,
                   6, 6, 0, 0, 1, 0};
        cudaError_t e = launch_conv(s, det.top6, st);
        if (e != cudaSuccess) return e;

        /* L0: upsample(top6) + ReLU(lateral_convs.2(tap2)) -> frblock x2 -> reduce. */
        e = launch_up2(det.top6, det.l0a, 96, 6, st);
        if (e != cudaSuccess) return e;
        ConvSpec lc{det.tap2, det.wmisc[4], det.wmisc[5], 192, 96, 1, 1, 1, 0,
                    12, 12, 0, 0, 1, 0};
        e = launch_conv(lc, det.lat, st);
        if (e != cudaSuccess) return e;
        e = launch_add_relu(det.l0a, det.lat, det.l0a, 96u * 12u * 12u, true, false, st);
        if (e != cudaSuccess) return e;
        e = run_frblock(det, det.frb_w[15], 96, 48, 96, 1,
                        det.l0a, det.l0b, 12, 12, st);
        if (e != cudaSuccess) return e;
        e = run_frblock(det, det.frb_w[16], 96, 48, 96, 1,
                        det.l0b, det.l0a, 12, 12, st);
        if (e != cudaSuccess) return e;
        ConvSpec rc{det.l0a, det.wmisc[10], det.wmisc[11], 96, 64, 1, 1, 1, 0,
                    12, 12, 0, 0, 1, 0};
        e = launch_conv(rc, det.l0b, st);
        if (e != cudaSuccess) return e;

        /* L1: upsample(l0b) + ReLU(lateral_convs.1(tap1)) -> frblock x2 -> reduce. */
        e = launch_up2(det.l0b, det.l1a, 64, 12, st);
        if (e != cudaSuccess) return e;
        ConvSpec lc1{det.tap1, det.wmisc[6], det.wmisc[7], 128, 64, 1, 1, 1, 0,
                     24, 24, 0, 0, 1, 0};
        e = launch_conv(lc1, det.lat, st);
        if (e != cudaSuccess) return e;
        e = launch_add_relu(det.l1a, det.lat, det.l1a, 64u * 24u * 24u, true, false, st);
        if (e != cudaSuccess) return e;
        e = run_frblock(det, det.frb_w[17], 64, 32, 64, 1,
                        det.l1a, det.l1b, 24, 24, st);
        if (e != cudaSuccess) return e;
        e = run_frblock(det, det.frb_w[18], 64, 32, 64, 1,
                        det.l1b, det.l1a, 24, 24, st);
        if (e != cudaSuccess) return e;
        ConvSpec rc1{det.l1a, det.wmisc[12], det.wmisc[13], 64, 48, 1, 1, 1, 0,
                     24, 24, 0, 0, 1, 0};
        e = launch_conv(rc1, det.l1b, st);
        if (e != cudaSuccess) return e;

        /* L2: upsample(l1b) + ReLU(lateral_convs.0(tap0)) -> frblock -> l2f. */
        e = launch_up2(det.l1b, det.l2a, 48, 24, st);
        if (e != cudaSuccess) return e;
        ConvSpec lc0{det.tap0, det.wmisc[8], det.wmisc[9], 64, 48, 1, 1, 1, 0,
                     48, 48, 0, 0, 1, 0};
        e = launch_conv(lc0, det.lat, st);
        if (e != cudaSuccess) return e;
        e = launch_add_relu(det.l2a, det.lat, det.l2a, 48u * 48u * 48u, true, false, st);
        if (e != cudaSuccess) return e;
        e = run_frblock(det, det.frb_w[19], 48, 24, 48, 1,
                        det.l2a, det.l2f, 48, 48, st);
        if (e != cudaSuccess) return e;
    }

    /* 5. Heads: cls/reg conv -> depthwise s=2 -> DCR DepthToSpace r=2. */
    {
        ConvSpec cc{det.l2f, det.wmisc[14], det.wmisc[15], 48, 4, 1, 1, 1, 0,
                    kGrid, kGrid, 0, 0, 0, 0};
        cudaError_t e = launch_conv(cc, det.cls_raw, st);
        if (e != cudaSuccess) return e;
        ConvSpec cd{det.cls_raw, det.wmisc[16], det.wmisc[17], 4, 4, 3, 3, 2, 1,
                    kGrid, kGrid, 0, 0, 0, 1};
        e = launch_conv(cd, det.cls_dw, st);
        if (e != cudaSuccess) return e;
        e = launch_d2s(det.cls_dw, det.cls_d2s, 1, kGrid / 2, kGrid / 2, st);
        if (e != cudaSuccess) return e;

        ConvSpec rc{det.l2f, det.wmisc[18], det.wmisc[19], 48, 64, 1, 1, 1, 0,
                    kGrid, kGrid, 0, 0, 0, 0};
        e = launch_conv(rc, det.reg_raw, st);
        if (e != cudaSuccess) return e;
        ConvSpec rd{det.reg_raw, det.wmisc[20], det.wmisc[21], 64, 64, 3, 3, 2, 1,
                    kGrid, kGrid, 0, 0, 0, 1};
        e = launch_conv(rd, det.reg_dw, st);
        if (e != cudaSuccess) return e;
        e = launch_d2s(det.reg_dw, det.reg_d2s, kRegDim, kGrid / 2, kGrid / 2, st);
        if (e != cudaSuccess) return e;
    }

    /* 6. Async D2H of the raw heads (156 KiB) -- no synchronize here. */
    cudaError_t e = cudaMemcpyAsync(cls_dst, det.cls_d2s,
                                    (size_t)kNumCells * sizeof(float),
                                    cudaMemcpyDeviceToHost, st);
    if (e != cudaSuccess) return e;
    e = cudaMemcpyAsync(reg_dst, det.reg_d2s,
                        (size_t)kNumCells * kRegDim * sizeof(float),
                        cudaMemcpyDeviceToHost, st);
    if (e != cudaSuccess) return e;
    return cudaSuccess;
}

} /* anonymous namespace */

/* ---- Wave FD-W32f: dynamic per-call legacy opt-out (ZERO static caching:
 * getenv is re-read on EVERY fdit_face_roi_render_mask_f32 call). ---- */
static inline bool bf_mask_use_legacy() {
    const char* e = std::getenv("FDIT_FACE_ROI_MASK_LEGACY");
    return (e != nullptr && e[0] == '1' && e[1] == '\0');
}

/* Tile-culled speed-of-light super-ellipse mask kernel: 32x8 pixel tiles,
 * Stage 0 global union-AABB early-out, Stage 1 cooperative shared-memory face
 * culling, Stage 2 exact super-ellipse eval over the culled face list only.
 * File-scope static __global__ OUTSIDE any anonymous namespace so nm -g keeps
 * the exact same fdit_face_roi_* exported symbols. */
static __global__ void bf_mask_sol_kernel(int32_t width, int32_t height, int32_t protect,
                                          int32_t count, float u_x0, float u_y0,
                                          float u_x1, float u_y1, float* __restrict__ mask) {
    const int32_t x = blockIdx.x * 32 + threadIdx.x;
    const int32_t y = blockIdx.y * 8 + threadIdx.y;
    const bool inb = (x < width) && (y < height);
    const size_t idx = (size_t)y * (size_t)width + (size_t)x; /* zero % / divisions */
    const float tx0 = (float)(blockIdx.x * 32) + 0.5f;
    const float tx1 = tx0 + 31.0f;
    const float ty0 = (float)(blockIdx.y * 8) + 0.5f;
    const float ty1 = ty0 + 7.0f;
    /* Stage 0: global union AABB early-out (uniform per block: 0 barriers). */
    if (tx1 < u_x0 || tx0 > u_x1 || ty1 < u_y0 || ty0 > u_y1) {
        if (inb) mask[idx] = 0.0f;
        return;
    }
    /* Stage 1: cooperative tile face culling into shared memory. */
    __shared__ int16_t s_idx[kMaxMaskDets];
    __shared__ int32_t s_cnt;
    const int32_t tid = threadIdx.y * 32 + threadIdx.x; /* 0..255 */
    if (tid == 0) s_cnt = 0;
    __syncthreads();
    for (int32_t i = tid; i < count; i += 256) {
        const MaskFacePrep& d = c_mask_mem.prep[i];
        if (!(d.bx1 < tx0 || d.bx0 > tx1 || d.by1 < ty0 || d.by0 > ty1)) {
            s_idx[atomicAdd(&s_cnt, 1)] = static_cast<int16_t>(i);
        }
    }
    __syncthreads();
    const int32_t cnt = s_cnt;
    if (cnt == 0) {
        if (inb) mask[idx] = 0.0f;
        return;
    }
    if (!inb) return;
    /* Stage 2: exact super-ellipse eval over culled faces only. */
    const float fx = (float)x + 0.5f, fy = (float)y + 0.5f;
    float best = 0.0f;
    for (int32_t k = 0; k < cnt; ++k) {
        const MaskFacePrep& d = c_mask_mem.prep[s_idx[k]];
        if (fx < d.bx0 || fx > d.bx1 || fy < d.by0 || fy > d.by1) continue;
        const float dx = fx - d.cx, dy = fy - d.cy;
        const float u = dx * d.cr + dy * d.sr;
        const float v = -dx * d.sr + dy * d.cr;
        const float un = fabsf(u / d.rx), vn = fabsf(v / d.ry);
        const float m = un * un * sqrtf(un) + vn * vn * sqrtf(vn); /* x^2.5 without powf */
        float alpha = bf_smoothstep(1.0f + kFeather, 1.0f - kFeather, m);
        if (protect) {
            /* Cutouts centered on the eye/mouth landmarks: pixel=(fx,fy), center=prep. */
            float cut = 0.0f;
            if (d.cut_flags & 1u)
                cut = fmaxf(cut, bf_ellipse_cut(fx, fy, d.e0x, d.e0y, d.cr, d.sr,
                                                d.e_rx, d.e_ry));
            if (d.cut_flags & 2u)
                cut = fmaxf(cut, bf_ellipse_cut(fx, fy, d.e1x, d.e1y, d.cr, d.sr,
                                                d.e_rx, d.e_ry));
            if (d.cut_flags & 4u)
                cut = fmaxf(cut, bf_ellipse_cut(fx, fy, d.mx, d.my, d.cr, d.sr,
                                                d.m_rx, d.m_ry));
            alpha *= (1.0f - cut);
        }
        best = fmaxf(best, alpha);
    }
    mask[idx] = best;
}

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

        /* FD-W30g: pinned host readback buffers (156 KiB total). If host pinning
         * is unavailable (or either alloc fails), free any succeeded one, clear
         * the CUDA error via cudaGetLastError() and fall back cleanly to the
         * pageable h_cls / h_reg vectors (cls_host_ptr()/reg_host_ptr()). */
        bool pin_ok = true;
        if (cudaHostAlloc(reinterpret_cast<void**>(&det->h_cls_pinned),
                          (size_t)kNumCells * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
            det->h_cls_pinned = nullptr;
            pin_ok = false;
        }
        if (pin_ok && cudaHostAlloc(reinterpret_cast<void**>(&det->h_reg_pinned),
                                    (size_t)kNumCells * kRegDim * sizeof(float),
                                    cudaHostAllocDefault) != cudaSuccess) {
            det->h_reg_pinned = nullptr;
            pin_ok = false;
        }
        if (!pin_ok) {
            if (det->h_cls_pinned) { (void)cudaFreeHost(det->h_cls_pinned); det->h_cls_pinned = nullptr; }
            if (det->h_reg_pinned) { (void)cudaFreeHost(det->h_reg_pinned); det->h_reg_pinned = nullptr; }
            (void)cudaGetLastError();   /* clear error -> eager path stays valid */
        }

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

        /* FD-W30g outer-capture safety check BEFORE any launch: detect syncs the
         * caller's stream for CPU NMS which is invalid inside an outer capture,
         * so fail fast and keep the caller's outer graph valid & unpolluted. */
        if (stream != nullptr) {
            cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(stream, &cap_st) != cudaSuccess) {
                cap_st = cudaStreamCaptureStatusNone; /* tolerate: assume not capturing */
                (void)cudaGetLastError();
            }
            if (cap_st != cudaStreamCaptureStatusNone) return FDIT_FACE_ROI_ERR_CUDA;
        }

        /* 1. Warp + normalize to 192x192 [-1,1] on the CALLER's stream
         * (resolution-dependent -> never part of the captured trunk graph). */
        {
            const int32_t total = kInSize * kInSize * 3;
            bf_warp_norm_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
                d_rgb_hwc, width, height, input_is_srgb ? 1 : 0, det->norm);
            cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) return FDIT_FACE_ROI_ERR_CUDA;
        }

        /* FD-W30g: per-call env reads via getenv (NEVER cached in a static bool):
         * FDIT_FACE_ROI_LEGACY=1 forces the verbatim pre-fusion bf_conv eager
         * reference trunk; FDIT_FACE_ROI_GRAPH_OFF=1 forces the fused eager
         * trunk path. */
        const char* gleg = std::getenv("FDIT_FACE_ROI_LEGACY");
        const bool legacy = (gleg && gleg[0] == '1');
        const char* goff = std::getenv("FDIT_FACE_ROI_GRAPH_OFF");
        const bool use_graph = !legacy && !(goff && goff[0] == '1') &&
                               det->h_cls_pinned != nullptr && det->h_reg_pinned != nullptr &&
                               !det->graph_capture_failed;
        bool eager = !use_graph;
        if (use_graph) {
            if (det->trunk_graph_exec == nullptr) {
                /* Lazily create the private non-blocking capture stream. */
                if (det->graph_stream == nullptr &&
                    cudaStreamCreateWithFlags(&det->graph_stream, cudaStreamNonBlocking) != cudaSuccess) {
                    det->graph_stream = nullptr;
                    (void)cudaGetLastError();
                    det->graph_capture_failed = true;
                }
                if (!det->graph_capture_failed && det->graph_stream != nullptr) {
                    cudaGraph_t raw_g = nullptr;
                    bool ok = false;
                    if (cudaStreamBeginCapture(det->graph_stream, cudaStreamCaptureModeThreadLocal) ==
                        cudaSuccess) {
                        const cudaError_t el = launch_trunk(*det, det->h_cls_pinned, det->h_reg_pinned,
                                                            det->graph_stream); /* recorded, NOT executed */
                        const cudaError_t ee = cudaStreamEndCapture(det->graph_stream, &raw_g);
                        if (el == cudaSuccess && ee == cudaSuccess && raw_g != nullptr) {
                            /* CUDA 12/13 3-arg instantiate (NOT the deprecated 5-arg). */
                            if (cudaGraphInstantiate(&det->trunk_graph_exec, raw_g, 0) == cudaSuccess &&
                                det->trunk_graph_exec != nullptr)
                                ok = true;
                        }
                        if (raw_g != nullptr) (void)cudaGraphDestroy(raw_g);
                    }
                    if (!ok) {
                        (void)cudaGetLastError();   /* clear partial capture/error state */
                        det->trunk_graph_exec = nullptr;
                        det->graph_capture_failed = true; /* clean eager fallback, no retry forever */
                    }
                } else {
                    det->graph_capture_failed = true;
                }
            }
            if (det->trunk_graph_exec != nullptr) {
                /* Replay on the CALLER's stream (valid for non-null AND legacy
                 * nullptr): resolution- & pointer-independent single exec. */
                cudaError_t e = cudaGraphLaunch(det->trunk_graph_exec, stream);
                if (e != cudaSuccess) { (void)cudaGetLastError(); return FDIT_FACE_ROI_ERR_CUDA; }
            } else {
                eager = true; /* capture failed once: clean eager fall-through */
            }
        }
        if (eager) {
            cudaError_t e = legacy
                ? launch_trunk_legacy(*det, det->cls_host_ptr(), det->reg_host_ptr(), stream)
                : launch_trunk(*det, det->cls_host_ptr(), det->reg_host_ptr(), stream);
            if (e != cudaSuccess) return FDIT_FACE_ROI_ERR_CUDA;
        }

        /* Sync the caller's stream, then CPU decode + NMS from the host heads. */
        {
            cudaError_t e = cudaStreamSynchronize(stream);
            if (e != cudaSuccess) return FDIT_FACE_ROI_ERR_CUDA;
        }

        const float* hcls = det->cls_host_ptr();
        const float* hreg = det->reg_host_ptr();

        const float ox = (float)width * 0.5f - 0.5f * S;
        const float oy = (float)height * 0.5f - 0.5f * S;
        int32_t ncand = 0;
        for (int32_t cell = 0; cell < kNumCells; ++cell) {
            float c = hcls[cell];
            c = fminf(fmaxf(c, -kClsClamp), kClsClamp);
            const float sc = 1.0f / (1.0f + expf(-c));
            if (!(sc >= score_thresh)) continue;
            /* h_reg is NCHW from bf_d2s_kernel: element (k, cell) at k*kNumCells+cell. */
            const float* rbase = hreg;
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
        const size_t total = (size_t)width * (size_t)height; /* never overflows int32 */
        const int32_t prot = protect_eyes_lips ? 1 : 0;
        /* Empty detection list: zero the mask identically for BOTH paths before
         * any dets check, so (nullptr, 0, ...) never fails with ERR_ARG. */
        if (count == 0) {
            cudaError_t e = cudaMemsetAsync(d_mask_hw, 0, total * sizeof(float), stream);
            return (e == cudaSuccess) ? FDIT_FACE_ROI_OK : FDIT_FACE_ROI_ERR_CUDA;
        }
        if (bf_mask_use_legacy()) {
            /* ---- Verbatim legacy path (kept reachable via env opt-out) ---- */
            if (!dets) return FDIT_FACE_ROI_ERR_ARG;
            cudaError_t e = cudaMemcpyToSymbolAsync(c_mask_mem, dets,
                                                    (size_t)count * sizeof(FditFaceDetection), 0,
                                                    cudaMemcpyHostToDevice, stream);
            if (e != cudaSuccess) return FDIT_FACE_ROI_ERR_CUDA;
            bf_mask_kernel<<<(int32_t)((total + 255) / 256), 256, 0, stream>>>(
                width, height, prot, count, d_mask_hw);
            e = cudaGetLastError();
            return (e == cudaSuccess) ? FDIT_FACE_ROI_OK : FDIT_FACE_ROI_ERR_CUDA;
        }
        /* ---- Wave FD-W32f: host-precomputed compact prep + tile-culled SoL ---- */
        if (!dets) return FDIT_FACE_ROI_ERR_ARG;
        MaskFacePrep prep[kMaxMaskDets]; /* stack scratch: 512 * 96 B = 48 KiB */
        int32_t valid_count = 0;
        float u_x0 = std::numeric_limits<float>::infinity();
        float u_y0 = std::numeric_limits<float>::infinity();
        float u_x1 = -std::numeric_limits<float>::infinity();
        float u_y1 = -std::numeric_limits<float>::infinity();
        for (int32_t i = 0; i < count; ++i) {
            const FditFaceDetection& src = dets[i];
            /* EXACT legacy validity guard. */
            if (!std::isfinite(src.x0) || !std::isfinite(src.y0) ||
                !std::isfinite(src.x1) || !std::isfinite(src.y1)) continue;
            const float w = src.x1 - src.x0, h = src.y1 - src.y0;
            if (!(w > 0.0f) || !(h > 0.0f)) continue;
            MaskFacePrep& p = prep[valid_count++];
            const float cx = 0.5f * (src.x0 + src.x1), cy = 0.5f * (src.y0 + src.y1);
            p.cx = cx; p.cy = cy;
            /* Roll from the eye line via normalized direction (no trig). */
            float cr = 1.0f, sr = 0.0f;
            if (std::isfinite(src.kp[0]) && std::isfinite(src.kp[1]) &&
                std::isfinite(src.kp[2]) && std::isfinite(src.kp[3])) {
                const float ex = src.kp[2] - src.kp[0], ey = src.kp[3] - src.kp[1];
                if (ex != 0.0f || ey != 0.0f) {
                    const float inv = 1.0f / std::sqrt(ex * ex + ey * ey);
                    cr = ex * inv; sr = ey * inv;
                }
            }
            p.cr = cr; p.sr = sr;
            const float rx = 0.62f * w, ry = 0.78f * h;
            p.rx = rx; p.ry = ry;
            /* Conservative rotated AABB: 1.25^0.4 = 1.09336 < 1.10 -> zero false rejects. */
            const float ex_u = 1.10f * rx, ex_v = 1.10f * ry;
            const float hx = fabsf(cr) * ex_u + fabsf(sr) * ex_v;
            const float hy = fabsf(sr) * ex_u + fabsf(cr) * ex_v;
            p.bx0 = cx - hx; p.bx1 = cx + hx;
            p.by0 = cy - hy; p.by1 = cy + hy;
            u_x0 = fminf(u_x0, p.bx0); u_x1 = fmaxf(u_x1, p.bx1);
            u_y0 = fminf(u_y0, p.by0); u_y1 = fmaxf(u_y1, p.by1);
            /* Cutout centers/radii mirroring the legacy protect branch exactly. */
            p.e_rx = 0.20f * w; p.e_ry = 0.14f * h;
            p.m_rx = 0.24f * w; p.m_ry = 0.16f * h;
            p.e0x = src.kp[0]; p.e0y = src.kp[1];
            p.e1x = src.kp[2]; p.e1y = src.kp[3];
            p.mx = src.kp[6];  p.my = src.kp[7];
            uint32_t flags = 0;
            if (std::isfinite(src.kp[0]) && std::isfinite(src.kp[1])) flags |= 1u;
            if (std::isfinite(src.kp[2]) && std::isfinite(src.kp[3])) flags |= 2u;
            if (std::isfinite(src.kp[6]) && std::isfinite(src.kp[7])) flags |= 4u;
            p.cut_flags = flags;
        }
        if (valid_count == 0) {
            cudaError_t e = cudaMemsetAsync(d_mask_hw, 0, total * sizeof(float), stream);
            return (e == cudaSuccess) ? FDIT_FACE_ROI_OK : FDIT_FACE_ROI_ERR_CUDA;
        }
        cudaError_t e = cudaMemcpyToSymbolAsync(c_mask_mem, prep,
                                                (size_t)valid_count * sizeof(MaskFacePrep), 0,
                                                cudaMemcpyHostToDevice, stream);
        if (e != cudaSuccess) return FDIT_FACE_ROI_ERR_CUDA;
        bf_mask_sol_kernel<<<dim3((width + 31) / 32, (height + 7) / 8), dim3(32, 8), 0, stream>>>(
            width, height, prot, valid_count, u_x0, u_y0, u_x1, u_y1, d_mask_hw);
        e = cudaGetLastError();
        return (e == cudaSuccess) ? FDIT_FACE_ROI_OK : FDIT_FACE_ROI_ERR_CUDA;
    } catch (...) {
        return FDIT_FACE_ROI_ERR_INTERNAL;
    }
}

} /* extern "C" */
