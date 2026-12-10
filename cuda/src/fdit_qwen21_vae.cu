/*
 * Ferrite-DiT FD-Q21-W1 — Pure-CUDA Qwen-Image-2.1 64-Ch 16x RGBA WanVAE Encoder + Decoder.
 * Zero Python / PyTorch / cuDNN / ComfyUI / zero external GEMM libraries: im2col conv2d runs on a
 * self-contained tiled FP32 SGEMM kernel, so this TU compiles standalone with NO undefined external
 * symbols (cudart only). Weights upload as one cudaMalloc + one cudaMemcpyHtoD with sizeof-multiplied
 * byte counts; every error path frees everything it allocated (0B VRAM leak). All six time_conv tensors
 * are validated-then-SKIPPED at load (never executed at T=1; checkpoint temporal_kernel=1).
 */
#include "fdit_qwen21_vae.h"
#include "fdit_safetensors.hpp"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cstring>

#include <algorithm>
#include <string>
#include <unordered_map>
#include <vector>

/* ------------------------------------------------------------------ tables -- */

static const float kQvLatentsMean[64] = {
    0.5126f, 0.7721f, -0.0631f, 1.3506f, -0.7855f, -2.1025f, -0.3458f, 1.3722f,
    1.8873f, -1.7177f, -0.6510f, 0.2732f, 0.7562f, -0.6163f, -1.0277f, 3.8363f,
    2.0210f, 0.0472f, 0.9320f, 2.0087f, 2.4954f, -0.1391f, -1.4249f, 1.8464f,
    -0.5236f, 1.2826f, 3.7046f, -1.3035f, 2.7286f, -1.4518f, -1.9036f, -1.9955f,
   -0.0342f, -1.0265f, -0.7636f, 3.0555f, 0.0746f, -3.0751f, -0.1076f, 1.7376f,
   -1.0914f, -1.9435f, -0.2784f, -1.3680f, 0.4809f, -0.4433f, 0.3764f, 0.5729f,
   -2.0595f, 1.0960f, -1.3260f, -2.0211f, -5.0179f, 0.5275f, 4.0162f, 1.8505f,
    0.3026f, 1.9373f, 1.4937f, 0.2632f, 0.5547f, -1.7121f, -0.1562f, 0.0304f};
static const float kQvLatentsStd[64] = {
    3.2001f, 3.2936f, 3.4321f, 3.0091f, 3.1061f, 4.0379f, 4.0705f, 3.7910f,
    3.0785f, 3.6500f, 3.9308f, 3.0904f, 2.8778f, 3.7675f, 3.7320f, 5.0756f,
    3.2864f, 4.0397f, 3.1317f, 4.0443f, 2.9249f, 3.9454f, 3.0988f, 4.2489f,
    3.4896f, 3.8513f, 3.9323f, 3.4719f, 3.7498f, 4.2830f, 3.5694f, 4.2467f,
    3.9037f, 3.2947f, 5.0770f, 3.5075f, 3.2700f, 3.4767f, 2.8063f, 5.1125f,
    3.5327f, 4.7833f, 3.1286f, 4.1819f, 3.8527f, 3.8312f, 3.5605f, 4.3875f,
    3.9624f, 4.0168f, 3.5643f, 4.0550f, 5.5614f, 4.2963f, 4.4080f, 3.4959f,
    3.8747f, 3.7608f, 3.5735f, 3.1490f, 3.7662f, 3.6746f, 3.4563f, 3.8161f};

/* Encoder Down_ResidualBlock stage table (comfy/ldm/wan/vae2_2.py):
 *   cin/cout = stage input/output channels; nres = ResidualBlock count (always 2 here);
 *   resample = ZeroPad2d(0,1,0,1)+Conv2d k3 stride-2 present (stages 0..3 only);
 *   ft = AvgDown3D factor_t of the shortcut taken from the STAGE INPUT (stage0: f_t=1 -> plain
 *   2x2 avg pool; stages 1..3: f_t=2 -> zero padded-frame groups give out[2c]=0/out[2c+1]=avg(x[c]);
 *   stage 4: down_flag=False -> AvgDown3D(768->768,f_t=1,f_s=1) is the IDENTITY skip (no-op). */
struct QvEncStage { int cin; int cout; int nres; bool resample; int ft; };
static const QvEncStage kQvEncStages[5] = {
    {96,   96,  2, true,  1},
    {96,  192,  2, true,  2},
    {192, 384,  2, true,  2},
    {384, 768,  2, true,  2},
    {768, 768,  2, false, 1}, /* identity shortcut — no AvgDown kernel launched */
};
/* Decoder Up_ResidualBlock stage table: nres = num_res_blocks+1 = 3 per stage; upsample stages
 * carry a DupUp3D shortcut read from the STAGE INPUT at pre-upscale resolution with
 * repeats R = cout*ft*4/cin (stage0: R=8 -> out[o]=x[o]; stage1/2: R=4 -> out[c]=x[2c+1];
 * stage3: ft=1,R=2 -> dy picks x[2c]/x[2c+1]; stage4: no shortcut). */
struct QvDecStage { int cin; int cout; int nres; bool upsample; int ft; };
static const QvDecStage kQvDecStages[5] = {
    {1152, 1152, 3, true,  2}, /* stage0: DupUp R=8 -> out[o]=x[o] */
    {1152, 1152, 3, true,  2}, /* stage1: DupUp R=8 -> out[o]=x[o] */
    {1152,  576, 3, true,  2}, /* stage2: block0 shortcut [576,1152]; DupUp R=4 -> out[c]=x[2c+1] */
    { 576,  288, 3, true,  1}, /* stage3: block0 shortcut [288,576]; ft=1 R=2 -> dy picks x[2c]/x[2c+1] */
    { 288,  144, 3, false, 0}, /* stage4: block0 shortcut [144,288]; no resample / no DupUp */
};

static const size_t kQvColCapF32 = (size_t)(24u << 20u) / 4u;

/* ------------------------------------------------------------------- ctx -- */

struct FditQwen21Vae {
    FditQwen21VaeConfig cfg;
    float* wblob = nullptr;
    size_t wblob_n = 0;
    std::unordered_map<std::string, size_t> woff;
    /* Persistent scratch arena (grows on demand; freed in fdit_qwen21_vae_free). After one warm-up
     * call at a given resolution no further cudaMalloc/cudaFree happens, so encode/decode are
     * CUDA-graph capturable & replay-deterministic at steady state. */
    float* arena = nullptr;
    size_t arena_cap = 0;
    size_t arena_used = 0;
    /* Device copies of the 64-ch latents mean/std standardization tables (kernel-side reads). */
    float* d_lmean = nullptr;
    float* d_lstd = nullptr;
};

static inline const float* qv_w(const FditQwen21Vae* c, const char* name) {
    auto it = c->woff.find(name);
    return (it == c->woff.end()) ? nullptr : (c->wblob + it->second);
}

struct QvBufs {
    std::vector<void*> v;
    ~QvBufs() { for (void* p : v) if (p) cudaFree(p); }
    float* alloc(size_t n) {
        void* p = nullptr;
        if (n == 0u) n = 1u;
        if (cudaMalloc(&p, n * sizeof(float)) != cudaSuccess) return nullptr;
        v.push_back(p);
        return static_cast<float*>(p);
    }
};

/* --------------------------------------------------------------- kernels -- */

static __global__ void qv_k_hwc_to_chw(const float* __restrict__ hwc, int cin, int H, int W,
                                       float* __restrict__ chw) {
    const size_t n = (size_t)4 * (size_t)H * (size_t)W;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        const int x = (int)(i % (size_t)W), y = (int)((i / (size_t)W) % (size_t)H);
        const int oc = (int)(i / ((size_t)H * (size_t)W));
        float v;
        if (oc < 3) v = 2.0f * hwc[((size_t)y * W + x) * cin + oc] - 1.0f;
        else v = (cin == 3) ? 1.0f : (2.0f * hwc[((size_t)y * W + x) * cin + 3] - 1.0f);
        chw[i] = v;
    }
}

static __global__ void qv_k_tile_extract(const float* __restrict__ hwc, int cin, int Wsrc, int x0, int y0,
                                         int tw, int th, float* __restrict__ chw) {
    const size_t n = (size_t)4 * (size_t)tw * (size_t)th;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        const int lx = (int)(i % (size_t)tw), ly = (int)((i / (size_t)tw) % (size_t)th);
        const int oc = (int)(i / ((size_t)tw * (size_t)th));
        const size_t gx = (size_t)(x0 + lx), gy = (size_t)(y0 + ly);
        float v;
        if (oc < 3) v = 2.0f * hwc[(gy * Wsrc + gx) * cin + oc] - 1.0f;
        else v = (cin == 3) ? 1.0f : (2.0f * hwc[(gy * Wsrc + gx) * cin + 3] - 1.0f);
        chw[i] = v;
    }
}

/* Exact channel RMS_norm: y[c,p]=x[c,p]*gamma[c]*sqrt(C)/max(||x[:,p]||_2,1e-12). No bias. */
static __global__ void qv_k_rms(const float* __restrict__ x, const float* __restrict__ gamma,
                                int C, int HW, float* __restrict__ y) {
    extern __shared__ float red[];
    for (int p = blockIdx.x; p < HW; p += gridDim.x) {
        const int t = threadIdx.x;
        float acc = 0.0f;
        for (int c = t; c < C; c += blockDim.x) { const float v = x[(size_t)c * HW + p]; acc += v * v; }
        red[t] = acc;
        __syncthreads();
        for (int s = blockDim.x >> 1; s > 0; s >>= 1) { if (t < s) red[t] += red[t + s]; __syncthreads(); }
        const float factor = sqrtf((float)C) / fmaxf(sqrtf(red[0]), 1e-12f);
        __syncthreads();
        for (int c = t; c < C; c += blockDim.x)
            y[(size_t)c * HW + p] = x[(size_t)c * HW + p] * factor * gamma[c];
    }
}

static __global__ void qv_k_silu(float* __restrict__ pv, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        const float v = pv[i];
        pv[i] = v / (1.0f + expf(-v));
    }
}

static __global__ void qv_k_bias(float* __restrict__ y, const float* __restrict__ b, int C, int N) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < (size_t)C * N;
         i += (size_t)gridDim.x * blockDim.x) y[i] += b[i / N];
}

static __global__ void qv_k_add(float* __restrict__ a, const float* __restrict__ b, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x) a[i] += b[i];
}

/* im2col into col[feat*cnt + p], asymmetric zero padding & stride. feat=(cin*kH+kh)*kW+kw. */
static __global__ void qv_k_im2col(const float* __restrict__ x, int Cin, int H, int W, int kH, int kW,
                                   int padT, int padL, int stride, int OW, int p0, int cnt,
                                   float* __restrict__ col) {
    const int K = Cin * kH * kW;
    const size_t total = (size_t)K * (size_t)cnt;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (size_t)gridDim.x * blockDim.x) {
        const int p = (int)(i % (size_t)cnt), feat = (int)(i / (size_t)cnt);
        const int kw = feat % kW, kh = (feat / kW) % kH, cin = feat / (kH * kW);
        const int g = p0 + p, oy = g / OW, ox = g % OW;
        const int iy = oy * stride + kh - padT, ix = ox * stride + kw - padL;
        float v = 0.0f;
        if ((unsigned)iy < (unsigned)H && (unsigned)ix < (unsigned)W) v = x[((size_t)cin * H + iy) * W + ix];
        col[i] = v;
    }
}

/* im2col reading a nearest-exact 2x upsampled source U[Y,X]=x[Y>>1,X>>1], taps pad=1 on the 2x grid. */
static __global__ void qv_k_im2col_upnearest(const float* __restrict__ x, int Cin, int h, int w,
                                             int OW, int p0, int cnt, float* __restrict__ col) {
    const int K = Cin * 9;
    const size_t total = (size_t)K * (size_t)cnt;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (size_t)gridDim.x * blockDim.x) {
        const int p = (int)(i % (size_t)cnt), feat = (int)(i / (size_t)cnt);
        const int kw = feat % 3, kh = (feat / 3) % 3, cin = feat / 9;
        const int g = p0 + p, oy = g / OW, ox = g % OW;
        const int iy = oy + kh - 1, ix = ox + kw - 1;
        float v = 0.0f;
        if ((unsigned)iy < (unsigned)(2 * h) && (unsigned)ix < (unsigned)(2 * w))
            v = x[((size_t)cin * h + (iy >> 1)) * w + (ix >> 1)];
        col[i] = v;
    }
}

/* AvgDown3D parity trap @ T=1, f_t=1,f_s=2: out[c,y,x] = 0.25 * sum_{2x2} x[c]. */
static __global__ void qv_k_avgdown_t1s2(const float* __restrict__ x, int C, int H, int W,
                                         float* __restrict__ y) {
    const int OH = H / 2, OW = W / 2;
    const size_t n = (size_t)C * (size_t)OH * (size_t)OW;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        const int ox = (int)(i % (size_t)OW), oy = (int)((i / (size_t)OW) % (size_t)OH);
        const int c = (int)(i / ((size_t)OH * (size_t)OW));
        const float* xp = x + (size_t)c * H * W;
        const float s = xp[(2 * oy) * W + 2 * ox] + xp[(2 * oy) * W + 2 * ox + 1]
                      + xp[(2 * oy + 1) * W + 2 * ox] + xp[(2 * oy + 1) * W + 2 * ox + 1];
        y[i] = 0.25f * s;
    }
}

/* AvgDown3D parity trap @ T=1, f_t=2,f_s=2: out[2c]=0.0f exactly; out[2c+1]=0.25*sum_{2x2} x[c]. */
static __global__ void qv_k_avgdown_t2s2(const float* __restrict__ x, int C, int H, int W,
                                         float* __restrict__ y) {
    const int OH = H / 2, OW = W / 2;
    const size_t n = (size_t)(2 * C) * (size_t)OH * (size_t)OW;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        const int ox = (int)(i % (size_t)OW), oy = (int)((i / (size_t)OW) % (size_t)OH);
        const int o = (int)(i / ((size_t)OH * (size_t)OW));
        if (o & 1) {
            const float* xp = x + (size_t)(o >> 1) * H * W;
            const float s = xp[(2 * oy) * W + 2 * ox] + xp[(2 * oy) * W + 2 * ox + 1]
                          + xp[(2 * oy + 1) * W + 2 * ox] + xp[(2 * oy + 1) * W + 2 * ox + 1];
            y[i] = 0.25f * s;
        } else {
            y[i] = 0.0f; /* zero padded-frame group mean — exact parity trap */
        }
    }
}

/* DupUp3D @ T=1 first_chunk=True: out[o,y*fs+fsy,x*fs+fsx]=x[j/R], j=((o*ft+(ft-1))*fs+fsy)*fs+fsx. */
static __global__ void qv_k_dupup(const float* __restrict__ x, int h, int w, int Cout, int ft, int fs,
                                  int R, float* __restrict__ y) {
    const int OH = h * fs, OW = w * fs;
    const size_t n = (size_t)Cout * (size_t)h * (size_t)w;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        const int px = (int)(i % (size_t)w), py = (int)((i / (size_t)w) % (size_t)h);
        const int o = (int)(i / ((size_t)h * (size_t)w));
        const int jbase = ((o * ft + (ft - 1)) * fs) * fs;
        for (int fsy = 0; fsy < fs; ++fsy)
            for (int fsx = 0; fsx < fs; ++fsx) {
                const int c = (jbase + fsy * fs + fsx) / R;
                y[(size_t)o * OH * OW + (size_t)(py * fs + fsy) * OW + (px * fs + fsx)] =
                    x[((size_t)c * h + py) * w + px];
            }
    }
}

/* Row-wise softmax over keys: S has Mrows rows of Ncols floats. */
static __global__ void qv_k_softmax_rows(float* __restrict__ S, int Mrows, int Ncols) {
    extern __shared__ float red[];
    for (int q = blockIdx.x; q < Mrows; q += gridDim.x) {
        const int t = threadIdx.x;
        float* row = S + (size_t)q * Ncols;
        float m = -3.402823466e+38f;
        for (int k = t; k < Ncols; k += blockDim.x) m = fmaxf(m, row[k]);
        red[t] = m; __syncthreads();
        for (int s = blockDim.x >> 1; s > 0; s >>= 1) { if (t < s) red[t] = fmaxf(red[t], red[t + s]); __syncthreads(); }
        m = red[0]; __syncthreads();
        float sum = 0.0f;
        for (int k = t; k < Ncols; k += blockDim.x) { const float e = expf(row[k] - m); row[k] = e; sum += e; }
        red[t] = sum; __syncthreads();
        for (int s = blockDim.x >> 1; s > 0; s >>= 1) { if (t < s) red[t] += red[t + s]; __syncthreads(); }
        const float inv = 1.0f / red[0];
        __syncthreads();
        for (int k = t; k < Ncols; k += blockDim.x) row[k] *= inv;
    }
}

/* Head tail: slice first 64 channels of [128,N] and optionally standardize. */
static __global__ void qv_k_head_out(const float* __restrict__ src, float* __restrict__ dst,
                                     const float* __restrict__ mean, const float* __restrict__ std_,
                                     int N, int normalize) {
    const size_t n = (size_t)64 * (size_t)N;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        const float v = src[i];
        dst[i] = normalize ? ((v - mean[i / N]) / std_[i / N]) : v;
    }
}

/* Carve a [64,CW,CH] latent sub-tile at (x0,y0,lw,lh); optionally denormalize while copying. */
static __global__ void qv_k_latent_sub(const float* __restrict__ src, int CW, int CH, int x0, int y0,
                                       int lw, int lh, const float* __restrict__ mean,
                                       const float* __restrict__ std_, int denorm, float* __restrict__ dst) {
    const size_t n = (size_t)64 * (size_t)lh * (size_t)lw;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        const int lx = (int)(i % (size_t)lw), ly = (int)((i / (size_t)lw) % (size_t)lh);
        const int c = (int)(i / ((size_t)lh * (size_t)lw));
        const float v = src[((size_t)c * CH + (y0 + ly)) * CW + (x0 + lx)];
        dst[i] = denorm ? (v * std_[c] + mean[c]) : v;
    }
}

/* Raw decoder CHW [C,H,W] -> HWC [H,W,C] with (x+1)*0.5 clamped to [0,1] (API output layout). */
static __global__ void qv_k_finalize_chw_hwc(const float* __restrict__ chw, float* __restrict__ dst,
                                             int C, int H, int W) {
    const size_t n = (size_t)C * (size_t)H * (size_t)W;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        const int p = (int)(i % (size_t)(H * W));
        const int c = (int)(i / ((size_t)H * (size_t)W));
        dst[(size_t)p * C + c] = fminf(fmaxf(0.5f * (chw[i] + 1.0f), 0.0f), 1.0f);
    }
}

/* Linear-ramp tile blending accumulate over the GLOBAL grid [GW,GH]. src CHW [C,ah,aw]. */
static __global__ void qv_k_blend_accum(const float* __restrict__ src, float* __restrict__ accV,
                                        float* __restrict__ accW, int C, int GW, int GH,
                                        int ax0, int ay0, int aw, int ah, int O) {
    const size_t n = (size_t)C * (size_t)GW * (size_t)GH;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        const int x = (int)(i % (size_t)GW), y = (int)((i / (size_t)GW) % (size_t)GH);
        const int c = (int)(i / ((size_t)GW * (size_t)GH));
        if (x < ax0 || x >= ax0 + aw || y < ay0 || y >= ay0 + ah) continue;
        float wx = 1.0f, wy = 1.0f;
        if (O > 0) {
            if (ax0 > 0 && x < ax0 + O) wx = (float)(x - ax0) / (float)O;
            else if (ax0 + aw < GW && x >= ax0 + aw - O) wx = (float)(ax0 + aw - x) / (float)O;
            if (ay0 > 0 && y < ay0 + O) wy = (float)(y - ay0) / (float)O;
            else if (ay0 + ah < GH && y >= ay0 + ah - O) wy = (float)(ay0 + ah - y) / (float)O;
            if (wx < 0.0f) wx = 0.0f; if (wx > 1.0f) wx = 1.0f;
            if (wy < 0.0f) wy = 0.0f; if (wy > 1.0f) wy = 1.0f;
        }
        const float wgt = wx * wy;
        accV[i] += wgt * src[((size_t)c * ah + (y - ay0)) * aw + (x - ax0)];
        if (c == 0) accW[(size_t)y * GW + x] += wgt; /* single writer per pixel — no race */
    }
}

static __global__ void qv_k_blend_div_latent(const float* __restrict__ accV,
                                             const float* __restrict__ accW,
                                             float* __restrict__ out, int C, int TW, int TH) {
    const size_t n = (size_t)C * (size_t)TW * (size_t)TH;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        const int x = (int)(i % (size_t)TW), y = (int)((i / (size_t)TW) % (size_t)TH);
        out[i] = accV[i] / fmaxf(accW[(size_t)y * TW + x], 1e-8f);
    }
}

/* Tiled FP32 SGEMM: C[m,n] = alpha * sum_k opA(A)[m,k]*opB(B)[k,n], row-major storage. */
static __global__ void qv_k_sgemm(const float* __restrict__ A, int lda, bool opA,
                                  const float* __restrict__ B, int ldb, bool opB,
                                  int M, int N, int K, float alpha, float* __restrict__ Cc, int ldc) {
    __shared__ float As[16][68], Bs[16][68];
    const int bm = blockIdx.y * 64, bn = blockIdx.x * 64;
    const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
    float acc[4][4];
    for (int r = 0; r < 4; ++r) for (int q = 0; q < 4; ++q) acc[r][q] = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 16) {
        for (int i = threadIdx.x; i < 64 * 16; i += 256) {
            const int mm = i >> 4, kk = i & 15;
            const int m = bm + mm, k = k0 + kk;
            float v = 0.0f;
            if (m < M && k < K) v = opA ? A[(size_t)k * lda + m] : A[(size_t)m * lda + k];
            As[kk][mm] = v;
        }
        for (int i = threadIdx.x; i < 64 * 16; i += 256) {
            const int nn = i >> 4, kk = i & 15;
            const int n2 = bn + nn, k2 = k0 + kk;
            float v = 0.0f;
            if (n2 < N && k2 < K) v = opB ? B[(size_t)n2 * ldb + k2] : B[(size_t)k2 * ldb + n2];
            Bs[kk][nn] = v;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            float ra[4], rb[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) ra[r] = As[kk][ty * 4 + r];
            #pragma unroll
            for (int r = 0; r < 4; ++r) rb[r] = Bs[kk][tx * 4 + r];
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                #pragma unroll
                for (int q = 0; q < 4; ++q) acc[r][q] += ra[r] * rb[q];
        }
        __syncthreads();
    }
    for (int r = 0; r < 4; ++r) {
        const int m = bm + ty * 4 + r;
        if (m >= M) continue;
        for (int q = 0; q < 4; ++q) {
            const int n2 = bn + tx * 4 + q;
            if (n2 < N) Cc[(size_t)m * ldc + n2] = alpha * acc[r][q];
        }
    }
}

/* ========================= FD-W31s Speed-of-Light kernels ========================= */

/* Double-buffered tile-fill helpers for the 64x128 SGEMM (SMEM row strides 68 / 132 = bank-safe
 * AND 16B-aligned for LDS.128 reads). dst points at As[buf][0][0] / Bs[buf][0][0]; element
 * (kk, col) lives at dst[kk*STRIDE + col]. Scalar fallbacks are coalesced along the contiguous
 * global-memory axis (!opA/opB: consecutive threads -> consecutive k; opA/opB: consecutive m/n). */
template <bool opA, int StrA>
static __device__ __forceinline__ void qv_fill_as(float* __restrict__ dst, const float* __restrict__ A,
                                                  int lda, int bm, int k0, int M, int K, bool vecA, int t) {
    if (vecA) {
        if (!opA) { /* row-major [M,K]: one float4 along k per thread; 64 rows x 4 f4/row = 256 f4 */
            const int mm = t >> 2, kf = (t & 3) << 2;
            const float4 v = *reinterpret_cast<const float4*>(A + (size_t)(bm + mm) * lda + k0 + kf);
            dst[(kf + 0) * StrA + mm] = v.x;
            dst[(kf + 1) * StrA + mm] = v.y;
            dst[(kf + 2) * StrA + mm] = v.z;
            dst[(kf + 3) * StrA + mm] = v.w;
        } else { /* [K,M]: one float4 along m per thread; 16 rows x 16 f4/row = 256 f4 */
            const int kk = t >> 4, mf = (t & 15) << 2;
            const float4 v = *reinterpret_cast<const float4*>(A + (size_t)(k0 + kk) * lda + bm + mf);
            dst[kk * StrA + mf + 0] = v.x;
            dst[kk * StrA + mf + 1] = v.y;
            dst[kk * StrA + mf + 2] = v.z;
            dst[kk * StrA + mf + 3] = v.w;
        }
    } else {
        for (int i = t; i < 1024; i += 256) {
            const int mm = opA ? (i & 63) : (i >> 4);
            const int kk = opA ? (i >> 6) : (i & 15);
            const int m = bm + mm, k = k0 + kk;
            float v = 0.0f;
            if (m < M && k < K) v = opA ? A[(size_t)k * lda + m] : A[(size_t)m * lda + k];
            dst[kk * StrA + mm] = v;
        }
    }
}

template <bool opB, int StrB>
static __device__ __forceinline__ void qv_fill_bs(float* __restrict__ dst, const float* __restrict__ B,
                                                  int ldb, int bn, int k0, int N, int K, bool vecB, int t) {
    if (vecB) {
        if (!opB) { /* row-major [K,N]: two float4 along n per thread; 16 rows x 32 f4/row = 512 f4 */
            #pragma unroll
            for (int rep = 0; rep < 2; ++rep) {
                const int kk = rep * 8 + (t >> 5), nf = (t & 31) << 2;
                const float4 v = *reinterpret_cast<const float4*>(B + (size_t)(k0 + kk) * ldb + bn + nf);
                dst[kk * StrB + nf + 0] = v.x;
                dst[kk * StrB + nf + 1] = v.y;
                dst[kk * StrB + nf + 2] = v.z;
                dst[kk * StrB + nf + 3] = v.w;
            }
        } else { /* [N,K]: two float4 along k per thread; 128 cols x 4 f4/col = 512 f4 */
            #pragma unroll
            for (int rep = 0; rep < 2; ++rep) {
                const int nn = rep * 64 + (t >> 2), kf = (t & 3) << 2;
                const float4 v = *reinterpret_cast<const float4*>(B + (size_t)(bn + nn) * ldb + k0 + kf);
                dst[(kf + 0) * StrB + nn] = v.x;
                dst[(kf + 1) * StrB + nn] = v.y;
                dst[(kf + 2) * StrB + nn] = v.z;
                dst[(kf + 3) * StrB + nn] = v.w;
            }
        }
    } else {
        for (int i = t; i < 2048; i += 256) {
            const int nn = opB ? (i >> 4) : (i & 127);
            const int kk = opB ? (i & 15) : (i >> 7);
            const int n2 = bn + nn, k2 = k0 + kk;
            float v = 0.0f;
            if (n2 < N && k2 < K) v = opB ? B[(size_t)n2 * ldb + k2] : B[(size_t)k2 * ldb + n2];
            dst[kk * StrB + nn] = v;
        }
    }
}

/* Primary SoL SGEMM: C[m,n] = alpha*sum_k opA(A)[m,k]*opB(B)[k,n] (+ bias[m]) (+ resid[m*ldc+n]).
 * 256 threads (16x16), 4x8 register-blocked outer products (32 accumulators, ~68 regs), BK=16
 * double-buffered SMEM As[2][16][68] + Bs[2][16][132] with LDS.128 tile reads. resid may equal
 * Cc (read-before-write per element) as long as Cc is disjoint from A/B — hence NO __restrict__
 * on Cc/resid. */
template <bool opA, bool opB>
static __global__ void __launch_bounds__(256, 2)
qv_sgemm_64x128_sol_kernel(const float* __restrict__ A, int lda,
                           const float* __restrict__ B, int ldb,
                           int M, int N, int K, float alpha,
                           float* Cc, int ldc,
                           const float* __restrict__ bias, const float* resid,
                           bool vecA, bool vecB) {
    __shared__ __align__(16) float As[2][16][68];
    __shared__ __align__(16) float Bs[2][16][132];
    const int bm = blockIdx.y * 64, bn = blockIdx.x * 128;
    const int t = threadIdx.x;
    const int tx = t & 15, ty = t >> 4;
    const bool inA_m = (bm + 64 <= M);
    const bool inB_n = (bn + 128 <= N);
    float acc[4][8];
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        #pragma unroll
        for (int q = 0; q < 8; ++q) acc[r][q] = 0.0f;

    int buf = 0;
    qv_fill_as<opA, 68>(&As[0][0][0], A, lda, bm, 0, M, K, vecA && inA_m && (K >= 16), t);
    qv_fill_bs<opB, 132>(&Bs[0][0][0], B, ldb, bn, 0, N, K, vecB && inB_n && (K >= 16), t);
    __syncthreads();
    for (int k0 = 0; k0 < K; k0 += 16) {
        const int nxt = buf ^ 1;
        const int kn = k0 + 16;
        if (kn < K) {
            qv_fill_as<opA, 68>(&As[nxt][0][0], A, lda, bm, kn, M, K, vecA && inA_m && (kn + 16 <= K), t);
            qv_fill_bs<opB, 132>(&Bs[nxt][0][0], B, ldb, bn, kn, N, K, vecB && inB_n && (kn + 16 <= K), t);
        }
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            float ra[4], rb[8];
            const float4 a4 = *reinterpret_cast<const float4*>(&As[buf][kk][ty * 4]);
            ra[0] = a4.x; ra[1] = a4.y; ra[2] = a4.z; ra[3] = a4.w;
            const float4 b0 = *reinterpret_cast<const float4*>(&Bs[buf][kk][tx * 8]);
            const float4 b1 = *reinterpret_cast<const float4*>(&Bs[buf][kk][tx * 8 + 4]);
            rb[0] = b0.x; rb[1] = b0.y; rb[2] = b0.z; rb[3] = b0.w;
            rb[4] = b1.x; rb[5] = b1.y; rb[6] = b1.z; rb[7] = b1.w;
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                #pragma unroll
                for (int q = 0; q < 8; ++q) acc[r][q] += ra[r] * rb[q];
        }
        __syncthreads();
        buf = nxt;
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int m = bm + ty * 4 + r;
        if (m >= M) continue;
        const float bv = bias ? bias[m] : 0.0f;
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int n2 = bn + tx * 8 + q;
            if (n2 < N) {
                float v = alpha * acc[r][q] + bv;
                if (resid) v += resid[(size_t)m * ldc + n2];
                Cc[(size_t)m * ldc + n2] = v;
            }
        }
    }
}

/* Small-tile SoL SGEMM fallback (M < 64 || N < 64): 128 threads (8x16), 4x4 thread tile, BK=16,
 * bank-padded single-buffered SMEM As[16][36] + Bs[16][68]; identical fused bias/resid epilogue. */
template <bool opA, bool opB>
static __global__ void __launch_bounds__(128, 4)
qv_sgemm_32x64_sol_kernel(const float* __restrict__ A, int lda,
                          const float* __restrict__ B, int ldb,
                          int M, int N, int K, float alpha,
                          float* Cc, int ldc,
                          const float* __restrict__ bias, const float* resid) {
    __shared__ float As[16][36], Bs[16][68];
    const int bm = blockIdx.y * 32, bn = blockIdx.x * 64;
    const int t = threadIdx.x;
    const int tx = t & 15, ty = t >> 4;
    float acc[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        #pragma unroll
        for (int q = 0; q < 4; ++q) acc[r][q] = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 16) {
        for (int i = t; i < 512; i += 128) {
            const int mm = i >> 4, kk = i & 15;
            const int m = bm + mm, k = k0 + kk;
            float v = 0.0f;
            if (m < M && k < K) v = opA ? A[(size_t)k * lda + m] : A[(size_t)m * lda + k];
            As[kk][mm] = v;
        }
        for (int i = t; i < 1024; i += 128) {
            const int nn = i >> 4, kk = i & 15;
            const int n2 = bn + nn, k2 = k0 + kk;
            float v = 0.0f;
            if (n2 < N && k2 < K) v = opB ? B[(size_t)n2 * ldb + k2] : B[(size_t)k2 * ldb + n2];
            Bs[kk][nn] = v;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            float ra[4], rb[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) ra[r] = As[kk][ty * 4 + r];
            #pragma unroll
            for (int q = 0; q < 4; ++q) rb[q] = Bs[kk][tx * 4 + q];
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                #pragma unroll
                for (int q = 0; q < 4; ++q) acc[r][q] += ra[r] * rb[q];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int m = bm + ty * 4 + r;
        if (m >= M) continue;
        const float bv = bias ? bias[m] : 0.0f;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int n2 = bn + tx * 4 + q;
            if (n2 < N) {
                float v = alpha * acc[r][q] + bv;
                if (resid) v += resid[(size_t)m * ldc + n2];
                Cc[(size_t)m * ldc + n2] = v;
            }
        }
    }
}

/* ========================= FD-W31t Pure-PTX TF32 Tensor-Core SGEMM ========================= */

/* float -> TF32 bits via PTX cvt.rna.tf32.f32 (round-to-nearest-away, 10-bit mantissa). The result
 * is a .b32 register holding the exact operand encoding mma.sync.aligned.m16n8k8.row.col.
 * f32.tf32.tf32.f32 consumes (PTX ISA sec. 9.7.14.5). sm_80+ only. */
__device__ __forceinline__ uint32_t qv_tf32_bits(float f) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(f));
    return r;
}

/* Primary SoL TF32 Tensor-Core SGEMM: C[m,n] = alpha*sum_k opA(A)[m,k]*opB(B)[k,n] (+ bias[m])
 * (+ resid[m*ldc+n]). 64x128 output tile, 256 threads = 8 warps in a 2x4 arrangement; each warp
 * owns a 32x32 output tile = 2x4 m16n8 MMA tiles = 2*4*4 = 32 FP32 accumulators (~64-80 regs,
 * 0 B spills on sm_80 AND sm_120 via __launch_bounds__(256, 2)). Double-buffered SMEM
 * As[2][16][68] + Bs[2][16][132] (12.8 KB/buffer, bank-conflict-free strides 68/132) filled by the
 * proven qv_fill_as/qv_fill_bs float4/scalar helpers; operands are converted to TF32 bits with
 * cvt.rna.tf32.f32 at fragment-load time. Fragment mapping (m16n8k8.row.col, PTX ISA 9.7.14.5):
 * groupID = lane>>2, tid_in_grp = lane&3; A: a0=(g,t4) a1=(g+8,t4) a2=(g,t4+4) a3=(g+8,t4+4);
 * B (col-major 8x8 == row-major B[k,n]): b0=(k=t4,n=g) b1=(k=t4+4,n=g); D: c0=(g,2*t4)
 * c1=(g,2*t4+1) c2=(g+8,2*t4) c3=(g+8,2*t4+1). resid may equal Cc (qv_attn/qv_rb in-place
 * residual, read-before-write per element) — hence NO __restrict__ on Cc/resid. */
template <bool opA, bool opB>
static __global__ void __launch_bounds__(256, 2)
qv_sgemm_tf32_sol_kernel(const float* __restrict__ A, int lda,
                         const float* __restrict__ B, int ldb,
                         int M, int N, int K, float alpha,
                         float* Cc, int ldc,
                         const float* __restrict__ bias, const float* resid,
                         bool vecA, bool vecB) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    /* Strides 72 / 136 (= stride mod 32 == {8, 8}): every warp's fragment load reads the same
     * column group across 8 distinct banks -> zero bank conflicts on both sm_80 and sm_120. */
    __shared__ __align__(16) float As[2][16][72];
    __shared__ __align__(16) float Bs[2][16][136];
    const int bm = blockIdx.y * 64, bn = blockIdx.x * 128;
    const int t = threadIdx.x;
    const int warp_id = t >> 5;                 /* 0..7  */
    const int lane = t & 31;                    /* 0..31 */
    const int group = lane >> 2;                /* groupID   0..7 */
    const int t4 = lane & 3;                    /* tid_in_grp 0..3 */
    const int warp_m = (warp_id >> 2) * 32;     /* 0 or 32 */
    const int warp_n = (warp_id & 3) * 32;      /* 0, 32, 64 or 96 */
    const bool inA_m = (bm + 64 <= M);
    const bool inB_n = (bn + 128 <= N);

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;
        }

    int buf = 0;
    qv_fill_as<opA, 72>(&As[0][0][0], A, lda, bm, 0, M, K, vecA && inA_m && (K >= 16), t);
    qv_fill_bs<opB, 136>(&Bs[0][0][0], B, ldb, bn, 0, N, K, vecB && inB_n && (K >= 16), t);
    __syncthreads();
    for (int k0 = 0; k0 < K; k0 += 16) {
        const int nxt = buf ^ 1;
        const int kn = k0 + 16;
        if (kn < K) {
            qv_fill_as<opA, 72>(&As[nxt][0][0], A, lda, bm, kn, M, K, vecA && inA_m && (kn + 16 <= K), t);
            qv_fill_bs<opB, 136>(&Bs[nxt][0][0], B, ldb, bn, kn, N, K, vecB && inB_n && (kn + 16 <= K), t);
        }
        #pragma unroll
        for (int kk = 0; kk < 16; kk += 8) {
            /* Hoist this warp's TF32 fragments out of the mi/ni loop so each of the 8 mma ops
             * reuses them: af[2][4] for the two m16 A-tiles, bf[4][2] for the four n8 B-tiles. */
            uint32_t af[2][4], bf[4][2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int row0 = warp_m + mi * 16;
                af[mi][0] = qv_tf32_bits(As[buf][kk + t4    ][row0 + group    ]);
                af[mi][1] = qv_tf32_bits(As[buf][kk + t4    ][row0 + group + 8]);
                af[mi][2] = qv_tf32_bits(As[buf][kk + t4 + 4][row0 + group    ]);
                af[mi][3] = qv_tf32_bits(As[buf][kk + t4 + 4][row0 + group + 8]);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int col0 = warp_n + ni * 8;
                bf[ni][0] = qv_tf32_bits(Bs[buf][kk + t4    ][col0 + group]);
                bf[ni][1] = qv_tf32_bits(Bs[buf][kk + t4 + 4][col0 + group]);
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    float d0 = acc[mi][ni][0], d1 = acc[mi][ni][1];
                    float d2 = acc[mi][ni][2], d3 = acc[mi][ni][3];
                    asm volatile(
                        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                        : "r"(af[mi][0]), "r"(af[mi][1]), "r"(af[mi][2]), "r"(af[mi][3]),
                          "r"(bf[ni][0]), "r"(bf[ni][1]));
                    acc[mi][ni][0] = d0; acc[mi][ni][1] = d1;
                    acc[mi][ni][2] = d2; acc[mi][ni][3] = d3;
                }
            }
        }
        __syncthreads();
        buf = nxt;
    }

    /* Fused epilogue: lane owns (row0+group, col0+t4*2..+1) and the +8-row twin. Bounds-checked so
     * guard rows/cols beyond M/N are never written. NO __restrict__ on Cc/resid (resid == Cc). */
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int row0 = bm + warp_m + mi * 16;          /* GLOBAL row base */
            const int col0 = bn + warp_n + ni * 8 + t4 * 2;  /* GLOBAL col base */
            const int rA = row0 + group, rB = row0 + group + 8;
            if (rA < M && col0 < N) {
                const size_t baseA = static_cast<size_t>(rA) * ldc;
                const float bv = bias ? bias[rA] : 0.0f;
                float v = alpha * acc[mi][ni][0] + bv;
                if (resid) v += resid[baseA + col0];
                Cc[baseA + col0] = v;
                if (col0 + 1 < N) {
                    v = alpha * acc[mi][ni][1] + bv;
                    if (resid) v += resid[baseA + col0 + 1];
                    Cc[baseA + col0 + 1] = v;
                }
            }
            if (rB < M && col0 < N) {
                const size_t baseB = static_cast<size_t>(rB) * ldc;
                const float bv = bias ? bias[rB] : 0.0f;
                float v = alpha * acc[mi][ni][2] + bv;
                if (resid) v += resid[baseB + col0];
                Cc[baseB + col0] = v;
                if (col0 + 1 < N) {
                    v = alpha * acc[mi][ni][3] + bv;
                    if (resid) v += resid[baseB + col0 + 1];
                    Cc[baseB + col0 + 1] = v;
                }
            }
        }
    }
#else
    /* FP32 CUDA-core fallback for sm < 80: same 64x128 output tile and the same 256-thread block;
     * each thread reduces one SMEM row strip of 32 columns over the BK=16 tiles (single-buffered). */
    __shared__ float As[16][72], Bs[16][136];
    const int bm = blockIdx.y * 64, bn = blockIdx.x * 128;
    const int t = threadIdx.x;
    const bool inA_m = (bm + 64 <= M);
    const bool inB_n = (bn + 128 <= N);
    float acc[32];
    #pragma unroll
    for (int j = 0; j < 32; ++j) acc[j] = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 16) {
        qv_fill_as<opA, 72>(&As[0][0], A, lda, bm, k0, M, K, vecA && inA_m && (k0 + 16 <= K), t);
        qv_fill_bs<opB, 136>(&Bs[0][0], B, ldb, bn, k0, N, K, vecB && inB_n && (k0 + 16 <= K), t);
        __syncthreads();
        const int r = t >> 2;             /* 0..63: SMEM row this thread reduces */
        const int c0 = (t & 3) * 32;      /* 0, 32, 64 or 96: column strip start */
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const float a = As[kk][r];
            #pragma unroll
            for (int j = 0; j < 32; ++j) acc[j] += a * Bs[kk][c0 + j];
        }
        __syncthreads();
    }
    const int m = bm + (t >> 2);
    if (m < M) {
        const float bv = bias ? bias[m] : 0.0f;
        const size_t base = static_cast<size_t>(m) * ldc;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int n2 = bn + ((t & 3) * 32) + j;
            if (n2 < N) {
                float v = alpha * acc[j] + bv;
                if (resid) v += resid[base + n2];
                Cc[base + n2] = v;
            }
        }
    }
#endif
}

/* Pixel-coalesced RMS norm (+ optional fused SiLU). HW>=512: one thread per pixel, zero SMEM,
 * zero __syncthreads. HW<512: (32 pixels x 8 channel-warps) block with smem[8][33] cross-warp
 * reduction — still 100% coalesced across p with 8x channel parallelism. */
template <bool FUSE_SILU>
static __global__ void qv_rms_sol_kernel(const float* __restrict__ x, const float* __restrict__ gamma,
                                         int C, int HW, float* __restrict__ y) {
    if (HW >= 512) {
        const int p = blockIdx.x * blockDim.x + threadIdx.x;
        if (p >= HW) return;
        float acc = 0.0f;
        for (int c = 0; c < C; ++c) { const float v = x[(size_t)c * HW + p]; acc += v * v; }
        const float factor = sqrtf((float)C) / fmaxf(sqrtf(acc), 1e-12f);
        for (int c = 0; c < C; ++c) {
            float val = x[(size_t)c * HW + p] * factor * gamma[c];
            if (FUSE_SILU) val = val / (1.0f + expf(-val));
            y[(size_t)c * HW + p] = val;
        }
    } else {
        __shared__ float smem[8][33];
        const int p = blockIdx.x * 32 + threadIdx.x;
        const int wid = threadIdx.y;
        float acc = 0.0f;
        if (p < HW)
            for (int c = wid; c < C; c += 8) { const float v = x[(size_t)c * HW + p]; acc += v * v; }
        smem[wid][threadIdx.x] = acc;
        __syncthreads();
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) total += smem[w][threadIdx.x];
        const float factor = sqrtf((float)C) / fmaxf(sqrtf(total), 1e-12f);
        if (p < HW)
            for (int c = wid; c < C; c += 8) {
                float val = x[(size_t)c * HW + p] * factor * gamma[c];
                if (FUSE_SILU) val = val / (1.0f + expf(-val));
                y[(size_t)c * HW + p] = val;
            }
    }
}

/* Coalesced 2D stencil im2col: grid (ceil(cnt/256), Cin); each thread computes (oy,ox) ONCE and
 * writes all 9 taps contiguously across the warp. */
static __global__ void qv_im2col_3x3_sol_kernel(const float* __restrict__ x, int Cin, int H, int W,
                                                int padT, int padL, int stride, int OW,
                                                int p0, int cnt, float* __restrict__ col) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    const int cin = blockIdx.y;
    if (p >= cnt || cin >= Cin) return;
    const int g = p0 + p, oy = g / OW, ox = g % OW;
    const size_t base = ((size_t)cin * 9u) * (size_t)cnt + (size_t)p;
    #pragma unroll
    for (int kh = 0; kh < 3; ++kh)
        #pragma unroll
        for (int kw = 0; kw < 3; ++kw) {
            const int iy = oy * stride + kh - padT, ix = ox * stride + kw - padL;
            float v = 0.0f;
            if ((unsigned)iy < (unsigned)H && (unsigned)ix < (unsigned)W)
                v = x[((size_t)cin * H + iy) * W + ix];
            col[base + (size_t)(kh * 3 + kw) * (size_t)cnt] = v;
        }
}

/* Nearest-exact 2x upsampled source im2col (U[Y,X]=x[Y>>1,X>>1], taps pad=1 on the 2x grid). */
static __global__ void qv_im2col_upnearest_sol_kernel(const float* __restrict__ x, int Cin, int h, int w,
                                                      int OW, int p0, int cnt, float* __restrict__ col) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    const int cin = blockIdx.y;
    if (p >= cnt || cin >= Cin) return;
    const int g = p0 + p, oy = g / OW, ox = g % OW;
    const size_t base = ((size_t)cin * 9u) * (size_t)cnt + (size_t)p;
    #pragma unroll
    for (int kh = 0; kh < 3; ++kh)
        #pragma unroll
        for (int kw = 0; kw < 3; ++kw) {
            const int iy = oy + kh - 1, ix = ox + kw - 1;
            float v = 0.0f;
            if ((unsigned)iy < (unsigned)(2 * h) && (unsigned)ix < (unsigned)(2 * w))
                v = x[((size_t)cin * h + (iy >> 1)) * w + (ix >> 1)];
            col[base + (size_t)(kh * 3 + kw) * (size_t)cnt] = v;
        }
}

/* Warp-shuffle row softmax: one block per row (grid capped at 65535), 256 threads,
 * __shfl_xor_sync warp reduction + 8-float SMEM cross-warp reduction. */
static __global__ void qv_softmax_rows_sol_kernel(float* __restrict__ S, int Mrows, int Ncols) {
    __shared__ float red[8];
    const int t = threadIdx.x, lane = t & 31, wid = t >> 5;
    for (int q = blockIdx.x; q < Mrows; q += gridDim.x) {
        float* row = S + (size_t)q * Ncols;
        float m = -3.402823466e+38f;
        for (int k = t; k < Ncols; k += blockDim.x) m = fmaxf(m, row[k]);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (lane == 0) red[wid] = m;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? red[lane] : -3.402823466e+38f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
            if (lane == 0) red[0] = v;
        }
        __syncthreads();
        m = red[0];
        __syncthreads();
        float sum = 0.0f;
        for (int k = t; k < Ncols; k += blockDim.x) { const float e = expf(row[k] - m); row[k] = e; sum += e; }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        if (lane == 0) red[wid] = sum;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? red[lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) red[0] = v;
        }
        __syncthreads();
        const float inv = 1.0f / red[0];
        __syncthreads();
        for (int k = t; k < Ncols; k += blockDim.x) row[k] *= inv;
    }
}

/* Tile-bounded blend accumulate: launches ONLY over the active tile (C*ah*aw) instead of the
 * entire global (C*GW*GH) grid. src CHW [C,ah,aw]; identical linear-ramp weights to legacy. */
static __global__ void qv_blend_accum_sol_kernel(const float* __restrict__ src, float* __restrict__ accV,
                                                 float* __restrict__ accW, int C, int GW, int GH,
                                                 int ax0, int ay0, int aw, int ah, int O) {
    const size_t n = (size_t)C * (size_t)ah * (size_t)aw;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        const int lx = (int)(i % (size_t)aw), ly = (int)((i / (size_t)aw) % (size_t)ah);
        const int c = (int)(i / ((size_t)ah * (size_t)aw));
        const int x = ax0 + lx, y = ay0 + ly;
        float wx = 1.0f, wy = 1.0f;
        if (O > 0) {
            if (ax0 > 0 && x < ax0 + O) wx = (float)(x - ax0) / (float)O;
            else if (ax0 + aw < GW && x >= ax0 + aw - O) wx = (float)(ax0 + aw - x) / (float)O;
            if (ay0 > 0 && y < ay0 + O) wy = (float)(y - ay0) / (float)O;
            else if (ay0 + ah < GH && y >= ay0 + ah - O) wy = (float)(ay0 + ah - y) / (float)O;
            if (wx < 0.0f) wx = 0.0f; if (wx > 1.0f) wx = 1.0f;
            if (wy < 0.0f) wy = 0.0f; if (wy > 1.0f) wy = 1.0f;
        }
        const float wgt = wx * wy;
        const size_t gi = (size_t)y * GW + x;
        accV[(size_t)c * GW * GH + gi] += wgt * src[i];
        if (c == 0) accW[gi] += wgt; /* single writer per pixel per tile — no race */
    }
}

/* float4-coalesced a += b over n/4 chunks (caller guarantees n%4==0 and 16B alignment). */
static __global__ void qv_k_add_sol(float* __restrict__ a, const float* __restrict__ b, size_t n4) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4;
         i += (size_t)gridDim.x * blockDim.x) {
        float4 va = reinterpret_cast<float4*>(a)[i];
        const float4 vb = reinterpret_cast<const float4*>(b)[i];
        va.x += vb.x; va.y += vb.y; va.z += vb.z; va.w += vb.w;
        reinterpret_cast<float4*>(a)[i] = va;
    }
}

/* AvgDown3D parity trap @ T=1, f_t=1,f_s=2 — 2D coalesced over output pixels. */
static __global__ void qv_k_avgdown_t1s2_sol(const float* __restrict__ x, int C, int H, int W,
                                             float* __restrict__ y) {
    const int OH = H / 2, OW = W / 2;
    const int ox = blockIdx.x * blockDim.x + threadIdx.x, oy = blockIdx.y * blockDim.y + threadIdx.y;
    const int c = blockIdx.z;
    if (ox >= OW || oy >= OH || c >= C) return;
    const float* xp = x + (size_t)c * H * W;
    const float s = xp[(2 * oy) * W + 2 * ox] + xp[(2 * oy) * W + 2 * ox + 1]
                  + xp[(2 * oy + 1) * W + 2 * ox] + xp[(2 * oy + 1) * W + 2 * ox + 1];
    y[(size_t)c * OH * OW + (size_t)oy * OW + ox] = 0.25f * s;
}

/* AvgDown3D parity trap @ T=1, f_t=2,f_s=2 — grid.z spans the 2*C output channel groups. */
static __global__ void qv_k_avgdown_t2s2_sol(const float* __restrict__ x, int C, int H, int W,
                                             float* __restrict__ y) {
    const int OH = H / 2, OW = W / 2;
    const int ox = blockIdx.x * blockDim.x + threadIdx.x, oy = blockIdx.y * blockDim.y + threadIdx.y;
    const int o = blockIdx.z;
    if (ox >= OW || oy >= OH || o >= 2 * C) return;
    const size_t oi = (size_t)o * OH * OW + (size_t)oy * OW + ox;
    if (o & 1) {
        const float* xp = x + (size_t)(o >> 1) * H * W;
        const float s = xp[(2 * oy) * W + 2 * ox] + xp[(2 * oy) * W + 2 * ox + 1]
                      + xp[(2 * oy + 1) * W + 2 * ox] + xp[(2 * oy + 1) * W + 2 * ox + 1];
        y[oi] = 0.25f * s;
    } else {
        y[oi] = 0.0f; /* zero padded-frame group mean — exact parity trap */
    }
}

/* DupUp3D @ T=1 first_chunk=True — one thread per input pixel writes its fs x fs outputs. */
static __global__ void qv_k_dupup_sol(const float* __restrict__ x, int h, int w, int Cout, int ft, int fs,
                                      int R, float* __restrict__ y) {
    const int px = blockIdx.x * blockDim.x + threadIdx.x, py = blockIdx.y * blockDim.y + threadIdx.y;
    const int o = blockIdx.z;
    if (px >= w || py >= h || o >= Cout) return;
    const int OH = h * fs, OW = w * fs;
    const int jbase = ((o * ft + (ft - 1)) * fs) * fs;
    #pragma unroll
    for (int fsy = 0; fsy < 2; ++fsy)
        #pragma unroll
        for (int fsx = 0; fsx < 2; ++fsx) {
            const int c = (jbase + fsy * fs + fsx) / R;
            y[(size_t)o * OH * OW + (size_t)(py * fs + fsy) * OW + (px * fs + fsx)] =
                x[((size_t)c * h + py) * w + px];
        }
}

/* HWC [H,W,cin] -> CHW [4,H,W] with 2x-1 denorm; one thread per pixel writes all 4 planes. */
static __global__ void qv_k_hwc_to_chw_sol(const float* __restrict__ hwc, int cin, int H, int W,
                                           float* __restrict__ chw) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const float* hp = hwc + ((size_t)y * W + x) * cin;
    const size_t HW = (size_t)H * W, base = (size_t)y * W + x;
    #pragma unroll
    for (int oc = 0; oc < 4; ++oc) {
        float v;
        if (oc < 3) v = 2.0f * hp[oc] - 1.0f;
        else v = (cin == 3) ? 1.0f : (2.0f * hp[3] - 1.0f);
        chw[(size_t)oc * HW + base] = v;
    }
}

/* Raw decoder CHW [C,H,W] -> HWC [H,W,C] with (x+1)*0.5 clamp; coalesced reads per channel plane. */
static __global__ void qv_k_finalize_chw_hwc_sol(const float* __restrict__ chw, float* __restrict__ dst,
                                                 int C, int H, int W) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const size_t p = (size_t)y * W + x, HW = (size_t)H * W;
    for (int c = 0; c < C; ++c) {
        const float v = chw[(size_t)c * HW + p];
        dst[p * C + c] = fminf(fmaxf(0.5f * (v + 1.0f), 0.0f), 1.0f);
    }
}

/* ------------------------------------------------------------- launchers -- */

static inline int qv_grid_for(size_t n) {
    size_t g = (n + 255u) / 256u;
    if (g < 1u) g = 1u;
    return (g > 65535u) ? 65535 : (int)g;
}

#define QV_OK_(expr) do { const cudaError_t e_ = (expr); if (e_ != cudaSuccess) return FDIT_QV_ERR_CUDA; } while (0)
#define QV_RC_(expr) do { const int r_ = (expr); if (r_ != FDIT_QV_OK) return r_; } while (0)

/* Dynamic per-call legacy opt-out: FDIT_QWEN21_VAE_LEGACY == "1" selects the legacy kernel path.
 * NEVER cached in a static bool — re-read every call so graph capture/replay and mixed runs agree. */
static inline bool qv_use_legacy() {
    const char* e = std::getenv("FDIT_QWEN21_VAE_LEGACY");
    return (e != nullptr) && (std::strcmp(e, "1") == 0);
}

/* Dynamic per-call FP32 opt-out: FDIT_QWEN21_VAE_FP32 == "1" selects the exact 23-bit FP32 SoL
 * SGEMM kernels instead of the default TF32 Tensor-Core path. NEVER cached in a static bool —
 * re-read every call so graph capture/replay and mixed runs agree. */
static inline bool qv_use_fp32() {
    const char* e = std::getenv("FDIT_QWEN21_VAE_FP32");
    return (e != nullptr) && (std::strcmp(e, "1") == 0);
}

/* SoL RMS launcher: fused SiLU when requested; HW>=512 one-thread-per-pixel, else 2D block form. */
static int qv_rms_sol(const float* x, const float* gamma, int C, int HW, float* y, bool fuse_silu,
                      cudaStream_t st) {
    if (HW >= 512) {
        const unsigned g = (unsigned)((HW + 255u) / 256u);
        if (fuse_silu) qv_rms_sol_kernel<true><<<g, 256, 0, st>>>(x, gamma, C, HW, y);
        else           qv_rms_sol_kernel<false><<<g, 256, 0, st>>>(x, gamma, C, HW, y);
    } else {
        const dim3 blk(32, 8);
        const unsigned g = (unsigned)((HW + 31u) / 32u);
        if (fuse_silu) qv_rms_sol_kernel<true><<<g, blk, 0, st>>>(x, gamma, C, HW, y);
        else           qv_rms_sol_kernel<false><<<g, blk, 0, st>>>(x, gamma, C, HW, y);
    }
    QV_OK_(cudaGetLastError());
    return FDIT_QV_OK;
}

/* SoL SGEMM dispatcher with fused bias/resid epilogue and three-way dynamic per-call dispatch
 * (NEVER cached in a static bool): legacy callers never reach here (they gate on qv_use_legacy);
 * FDIT_QWEN21_VAE_FP32 == "1" keeps the exact 23-bit FP32 FD-W31s kernels (primary 64x128 tile
 * when M>=64 && N>=64, small-tile 32x64 fallback otherwise); otherwise the default Pure-PTX TF32
 * Tensor-Core kernel takes over for M>=16 && N>=16 && K>=8 (tiny M<16 like decoder.head.2 M=4
 * falls back to the 32x64 FP32 tile). vecA/vecB enable float4 SMEM-fill global loads on interior
 * aligned tiles; scalar tails handle arbitrary M/N/K. */
static int qv_gemm_sol(const float* A, int lda, bool opA, const float* B, int ldb, bool opB,
                       int M, int N, int K, float alpha, float* Cc, int ldc,
                       const float* bias, const float* resid, cudaStream_t st) {
    const bool va_al = ((reinterpret_cast<uintptr_t>(A) & 15u) == 0u) && ((lda % 4) == 0);
    const bool vb_al = ((reinterpret_cast<uintptr_t>(B) & 15u) == 0u) && ((ldb % 4) == 0);
    const bool vecA = opA ? va_al : (va_al && ((K % 4) == 0));
    const bool vecB = opB ? (vb_al && ((K % 4) == 0)) : (vb_al && ((N % 4) == 0));
    if (!qv_use_fp32() && M >= 16 && N >= 16 && K >= 8) {
        const dim3 grid((unsigned)((N + 127) / 128), (unsigned)((M + 63) / 64));
        if (!opA) {
            if (!opB) qv_sgemm_tf32_sol_kernel<false, false><<<grid, 256, 0, st>>>(A, lda, B, ldb, M, N, K, alpha, Cc, ldc, bias, resid, vecA, vecB);
            else      qv_sgemm_tf32_sol_kernel<false, true ><<<grid, 256, 0, st>>>(A, lda, B, ldb, M, N, K, alpha, Cc, ldc, bias, resid, vecA, vecB);
        } else {
            if (!opB) qv_sgemm_tf32_sol_kernel<true , false><<<grid, 256, 0, st>>>(A, lda, B, ldb, M, N, K, alpha, Cc, ldc, bias, resid, vecA, vecB);
            else      qv_sgemm_tf32_sol_kernel<true , true ><<<grid, 256, 0, st>>>(A, lda, B, ldb, M, N, K, alpha, Cc, ldc, bias, resid, vecA, vecB);
        }
        QV_OK_(cudaGetLastError());
        return FDIT_QV_OK;
    }
    if (M >= 64 && N >= 64) {
        const dim3 grid((unsigned)((N + 127) / 128), (unsigned)((M + 63) / 64));
        if (!opA) {
            if (!opB) qv_sgemm_64x128_sol_kernel<false, false><<<grid, 256, 0, st>>>(A, lda, B, ldb, M, N, K, alpha, Cc, ldc, bias, resid, vecA, vecB);
            else      qv_sgemm_64x128_sol_kernel<false, true ><<<grid, 256, 0, st>>>(A, lda, B, ldb, M, N, K, alpha, Cc, ldc, bias, resid, vecA, vecB);
        } else {
            if (!opB) qv_sgemm_64x128_sol_kernel<true , false><<<grid, 256, 0, st>>>(A, lda, B, ldb, M, N, K, alpha, Cc, ldc, bias, resid, vecA, vecB);
            else      qv_sgemm_64x128_sol_kernel<true , true ><<<grid, 256, 0, st>>>(A, lda, B, ldb, M, N, K, alpha, Cc, ldc, bias, resid, vecA, vecB);
        }
    } else {
        const dim3 grid((unsigned)((N + 63) / 64), (unsigned)((M + 31) / 32));
        if (!opA) {
            if (!opB) qv_sgemm_32x64_sol_kernel<false, false><<<grid, 128, 0, st>>>(A, lda, B, ldb, M, N, K, alpha, Cc, ldc, bias, resid);
            else      qv_sgemm_32x64_sol_kernel<false, true ><<<grid, 128, 0, st>>>(A, lda, B, ldb, M, N, K, alpha, Cc, ldc, bias, resid);
        } else {
            if (!opB) qv_sgemm_32x64_sol_kernel<true , false><<<grid, 128, 0, st>>>(A, lda, B, ldb, M, N, K, alpha, Cc, ldc, bias, resid);
            else      qv_sgemm_32x64_sol_kernel<true , true ><<<grid, 128, 0, st>>>(A, lda, B, ldb, M, N, K, alpha, Cc, ldc, bias, resid);
        }
    }
    QV_OK_(cudaGetLastError());
    return FDIT_QV_OK;
}

static int qv_rms(const float* x, const float* gamma, int C, int HW, float* y, cudaStream_t st) {
    /* grid-stride kernel; launch grid capped at min(#blocks, 65535) via qv_grid_for */
    qv_k_rms<<<(unsigned)std::min<size_t>((size_t)qv_grid_for((size_t)HW), 65535u),
               128, 128 * sizeof(float), st>>>(x, gamma, C, HW, y);
    QV_OK_(cudaGetLastError());
    return FDIT_QV_OK;
}

static int qv_silu(float* p, size_t n, cudaStream_t st) {
    qv_k_silu<<<qv_grid_for(n), 256, 0, st>>>(p, n);
    QV_OK_(cudaGetLastError());
    return FDIT_QV_OK;
}

static int qv_add(float* a, const float* b, size_t n, cudaStream_t st) {
    if (!qv_use_legacy() && (n % 4u) == 0u &&
        ((reinterpret_cast<uintptr_t>(a) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(b) & 15u) == 0u)) {
        qv_k_add_sol<<<qv_grid_for(n / 4u), 256, 0, st>>>(a, b, n / 4u);
    } else {
        qv_k_add<<<qv_grid_for(n), 256, 0, st>>>(a, b, n);
    }
    QV_OK_(cudaGetLastError());
    return FDIT_QV_OK;
}

static int qv_bias(float* y, const float* b, int C, int N, cudaStream_t st) {
    qv_k_bias<<<qv_grid_for((size_t)C * N), 256, 0, st>>>(y, b, C, N);
    QV_OK_(cudaGetLastError());
    return FDIT_QV_OK;
}

static int qv_gemm(const float* A, int lda, bool opA, const float* B, int ldb, bool opB,
                   int M, int N, int K, float alpha, float* Cc, int ldc, cudaStream_t st) {
    dim3 grid((unsigned)((N + 63) / 64), (unsigned)((M + 63) / 64));
    qv_k_sgemm<<<grid, 256, 0, st>>>(A, lda, opA, B, ldb, opB, M, N, K, alpha, Cc, ldc);
    QV_OK_(cudaGetLastError());
    return FDIT_QV_OK;
}

/* Chunked im2col + SGEMM conv. mode 0=same-res k3 pad1 s1; 1=stride-2 bottom/right zero taps;
 * 2=nearest-exact 2x source then k3 pad1 s1. SoL path fuses bias into every chunk GEMM (zero
 * qv_k_bias launches) and optionally fuses resid_add[m*NP+n] (resid must be disjoint from A/B;
 * resid==y is safe as long as y is disjoint from A/B). Legacy path keeps the separate bias pass. */
static int qv_conv3(const float* x, int Cin, int hh, int ww, const float* Wmat,
                    const float* bias, float* y, int Cout, int mode, float* col, size_t cap,
                    const float* resid_add, cudaStream_t st) {
    const int K = Cin * 9;
    int OH = hh, OW = ww;
    if (mode == 1) { OH = hh / 2; OW = ww / 2; }
    if (mode == 2) { OH = hh * 2; OW = ww * 2; }
    const int NP = OH * OW;
    if (NP <= 0 || K <= 0 || !Wmat || !y || !col) return FDIT_QV_ERR_ARG;
    size_t chunk = cap / (size_t)K;
    if (chunk < 1u) chunk = 1u;
    if (chunk > (size_t)NP) chunk = (size_t)NP;
    /* Align the chunk to 16 floats when it stays a strict sub-tile so the GEMM sees a 16-aligned
     * ldb == cnt on every full chunk (enables the float4 vecB SMEM-fill path on the SoL SGEMM). */
    if (chunk >= 16u && chunk < (size_t)NP) chunk &= ~(size_t)15u;
    const bool legacy = qv_use_legacy();
    for (int p0 = 0; p0 < NP; p0 += (int)chunk) {
        const int cnt = (chunk < (size_t)(NP - p0)) ? (int)chunk : (NP - p0);
        if (!legacy) {
            const dim3 g((unsigned)((cnt + 255) / 256), (unsigned)Cin);
            if (mode == 2) {
                qv_im2col_upnearest_sol_kernel<<<g, 256, 0, st>>>(x, Cin, hh, ww, OW, p0, cnt, col);
            } else {
                const int pd = (mode == 1) ? 0 : 1;
                const int strd = (mode == 1) ? 2 : 1;
                qv_im2col_3x3_sol_kernel<<<g, 256, 0, st>>>(x, Cin, hh, ww, pd, pd, strd, OW,
                                                            p0, cnt, col);
            }
            QV_OK_(cudaGetLastError());
            QV_RC_(qv_gemm_sol(Wmat, K, false, col, cnt, false, Cout, cnt, K, 1.0f, y + p0, NP,
                               bias, resid_add ? (resid_add + p0) : nullptr, st));
        } else {
            if (mode == 2) {
                qv_k_im2col_upnearest<<<qv_grid_for((size_t)K * (size_t)cnt), 256, 0, st>>>(x, Cin, hh, ww, OW, p0, cnt, col);
            } else {
                const int pd = (mode == 1) ? 0 : 1;
                const int strd = (mode == 1) ? 2 : 1;
                qv_k_im2col<<<qv_grid_for((size_t)K * (size_t)cnt), 256, 0, st>>>(x, Cin, hh, ww, 3, 3,
                                                                                  pd, pd, strd, OW, p0, cnt, col);
            }
            QV_OK_(cudaGetLastError());
            QV_RC_(qv_gemm(Wmat, K, false, col, cnt, false, Cout, cnt, K, 1.0f, y + p0, NP, st));
        }
    }
    if (legacy && bias) QV_RC_(qv_bias(y, bias, Cout, NP, st));
    return FDIT_QV_OK;
}

/* k=1 conv straight through SGEMM (no im2col): y[oc,p] = sum_c W[oc,c]*x[c,p] + b[oc]
 * (+ resid_add[oc*NP+p] on the SoL path; resid must be disjoint from A/B). */
static int qv_conv1(const float* x, int Cin, int NP, const float* Wmat, const float* bias,
                    float* y, int Cout, const float* resid_add, cudaStream_t st) {
    if (!x || !Wmat || !y || NP <= 0 || Cin <= 0 || Cout <= 0) return FDIT_QV_ERR_ARG;
    if (!qv_use_legacy()) {
        QV_RC_(qv_gemm_sol(Wmat, Cin, false, x, NP, false, Cout, NP, Cin, 1.0f, y, NP,
                           bias, resid_add, st));
    } else {
        QV_RC_(qv_gemm(Wmat, Cin, false, x, NP, false, Cout, NP, Cin, 1.0f, y, NP, st));
        if (bias) QV_RC_(qv_bias(y, bias, Cout, NP, st));
    }
    return FDIT_QV_OK;
}

/* Blended raw decoder CHW [-1,+1] -> HWC [0,1] with (x+1)*0.5 clamp (tiled-decode finish). */
static __global__ void qv_k_blend_div_img_clamp(const float* __restrict__ accV,
                                                const float* __restrict__ accW,
                                                float* __restrict__ out, int C, int TW, int TH) {
    const size_t n = (size_t)C * (size_t)TW * (size_t)TH;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        const int x = (int)(i % (size_t)TW), y = (int)((i / (size_t)TW) % (size_t)TH);
        const int c = (int)(i / ((size_t)TW * (size_t)TH));
        const float v = accV[i] / fmaxf(accW[(size_t)y * TW + x], 1e-8f);
        out[((size_t)y * TW + x) * C + c] = fminf(fmaxf(0.5f * (v + 1.0f), 0.0f), 1.0f);
    }
}

/* --------------------------------------------------------------- schema -- */

struct QvReqKey { std::string name; std::vector<int64_t> shape; };

static void qv_add_key(std::vector<QvReqKey>& v, const std::string& n, std::vector<int64_t> sh) {
    v.push_back(QvReqKey{n, std::move(sh)});
}

/* Exact 238-key WanVAE schema verified against texture_fix_vae_for_qwen_image_2.1_bf16.safetensors
 * (comfy/ldm/wan/vae2_2.py topology). The six time_conv tensors are NOT listed here: they are
 * counted separately at load and validated-then-skipped (never executed at T=1). */
static void qv_rb_keys(std::vector<QvReqKey>& out, const std::string& pfx,
                       int cinb, int cout) {
    qv_add_key(out, pfx + "residual.0.gamma", {cinb, 1, 1, 1});
    qv_add_key(out, pfx + "residual.2.weight", {cout, cinb, 1, 3, 3});
    qv_add_key(out, pfx + "residual.2.bias", {cout});
    qv_add_key(out, pfx + "residual.3.gamma", {cout, 1, 1, 1});
    qv_add_key(out, pfx + "residual.6.weight", {cout, cout, 1, 3, 3});
    qv_add_key(out, pfx + "residual.6.bias", {cout});
}

static void qv_required_keys(std::vector<QvReqKey>& out) {
    out.clear();
    /* ---- encoder ---- */
    qv_add_key(out, "encoder.conv1.weight", {96, 4, 1, 3, 3});
    qv_add_key(out, "encoder.conv1.bias", {96});
    for (int i = 0; i < 5; ++i) {
        const QvEncStage& sg = kQvEncStages[i];
        for (int b = 0; b < sg.nres; ++b) {
            const int cinb = (b == 0) ? sg.cin : sg.cout;
            char pfx[128];
            std::snprintf(pfx, sizeof(pfx), "encoder.downsamples.%d.downsamples.%d.", i, b);
            qv_rb_keys(out, pfx, cinb, sg.cout);
            if (b == 0 && sg.cin != sg.cout) {
                qv_add_key(out, std::string(pfx) + "shortcut.weight", {sg.cout, sg.cin, 1, 1, 1});
                qv_add_key(out, std::string(pfx) + "shortcut.bias", {sg.cout});
            }
        }
        if (sg.resample) {
            char rfx[128];
            std::snprintf(rfx, sizeof(rfx), "encoder.downsamples.%d.downsamples.%d.resample.1",
                          i, sg.nres);
            qv_add_key(out, std::string(rfx) + ".weight", {sg.cout, sg.cout, 3, 3});
            qv_add_key(out, std::string(rfx) + ".bias", {sg.cout});
        }
    }
    for (int j = 0; j < 3; ++j) { /* middle: Res / Attn / Res @768 */
        char pfx[64];
        std::snprintf(pfx, sizeof(pfx), "encoder.middle.%d.", j);
        if (j != 1) {
            qv_rb_keys(out, pfx, 768, 768);
        } else {
            qv_add_key(out, std::string(pfx) + "norm.gamma", {768, 1, 1});
            qv_add_key(out, std::string(pfx) + "to_qkv.weight", {2304, 768, 1, 1});
            qv_add_key(out, std::string(pfx) + "to_qkv.bias", {2304});
            qv_add_key(out, std::string(pfx) + "proj.weight", {768, 768, 1, 1});
            qv_add_key(out, std::string(pfx) + "proj.bias", {768});
        }
    }
    qv_add_key(out, "encoder.head.0.gamma", {768, 1, 1, 1});
    qv_add_key(out, "encoder.head.2.weight", {128, 768, 1, 3, 3});
    qv_add_key(out, "encoder.head.2.bias", {128});
    qv_add_key(out, "conv1.weight", {128, 128, 1, 1, 1});
    qv_add_key(out, "conv1.bias", {128});

    /* ---- decoder ---- */
    qv_add_key(out, "decoder.conv1.weight", {1152, 64, 1, 3, 3});
    qv_add_key(out, "decoder.conv1.bias", {1152});
    for (int j = 0; j < 3; ++j) { /* middle: Res / Attn / Res @1152 */
        char pfx[64];
        std::snprintf(pfx, sizeof(pfx), "decoder.middle.%d.", j);
        if (j != 1) {
            qv_rb_keys(out, pfx, 1152, 1152);
        } else {
            qv_add_key(out, std::string(pfx) + "norm.gamma", {1152, 1, 1});
            qv_add_key(out, std::string(pfx) + "to_qkv.weight", {3456, 1152, 1, 1});
            qv_add_key(out, std::string(pfx) + "to_qkv.bias", {3456});
            qv_add_key(out, std::string(pfx) + "proj.weight", {1152, 1152, 1, 1});
            qv_add_key(out, std::string(pfx) + "proj.bias", {1152});
        }
    }
    for (int i = 0; i < 5; ++i) {
        const QvDecStage& dg = kQvDecStages[i];
        for (int b = 0; b < dg.nres; ++b) {
            const int cinb = (b == 0) ? dg.cin : dg.cout;
            char pfx[128];
            std::snprintf(pfx, sizeof(pfx), "decoder.upsamples.%d.upsamples.%d.", i, b);
            qv_rb_keys(out, pfx, cinb, dg.cout);
            if (b == 0 && dg.cin != dg.cout) {
                qv_add_key(out, std::string(pfx) + "shortcut.weight", {dg.cout, dg.cin, 1, 1, 1});
                qv_add_key(out, std::string(pfx) + "shortcut.bias", {dg.cout});
            }
        }
        if (dg.upsample) {
            char rfx[128];
            std::snprintf(rfx, sizeof(rfx), "decoder.upsamples.%d.upsamples.%d.resample.1",
                          i, dg.nres);
            qv_add_key(out, std::string(rfx) + ".weight", {dg.cout, dg.cout, 3, 3});
            qv_add_key(out, std::string(rfx) + ".bias", {dg.cout});
        }
    }
    qv_add_key(out, "decoder.head.0.gamma", {144, 1, 1, 1});
    qv_add_key(out, "decoder.head.2.weight", {4, 144, 1, 3, 3});
    qv_add_key(out, "decoder.head.2.bias", {4});
    qv_add_key(out, "conv2.weight", {64, 64, 1, 1, 1});
    qv_add_key(out, "conv2.bias", {64});
}

/* ------------------------------------------------------------- blocks -- */

/* Single-head attention: RMS_norm -> to_qkv(+bias) -> scaled dot-product SDPA -> proj(+bias) -> residual add.
 * x is [C,NP] CHW-in-place residual; normed/qkv/S/ao/po are caller-provided scratch buffers. */
static int qv_attn(FditQwen21Vae* c, const char* pfx, int C, int NP, float* x, float* normed,
                   float* qkv, float* S, float* ao, float* po, cudaStream_t st) {
    if (!c || !x || !normed || !qkv || !S || !ao || !po || NP <= 0 || C <= 0) return FDIT_QV_ERR_ARG;
    char b[192];
    auto W = [&](const char* s) -> const float* {
        std::snprintf(b, sizeof(b), "%s%s", pfx, s);
        return qv_w(c, b);
    };
    const float* g     = W(".norm.gamma");
    const float* wqkv  = W(".to_qkv.weight");
    const float* bqkv  = W(".to_qkv.bias");
    const float* wproj = W(".proj.weight");
    const float* bproj = W(".proj.bias");
    if (!g || !wqkv || !bqkv || !wproj || !bproj) return FDIT_QV_ERR_FORMAT;
    const float scale = 1.0f / sqrtf((float)C);
    if (!qv_use_legacy()) {
        /* SoL path: RMS (no SiLU), to_qkv with fused bqkv bias, warp-shuffle softmax,
         * and proj with fused bproj bias + residual written DIRECTLY into x (resid==Cc). */
        QV_RC_(qv_rms_sol(x, g, C, NP, normed, false, st));
        QV_RC_(qv_gemm_sol(wqkv, C, false, normed, NP, false, 3 * C, NP, C, 1.0f,
                           qkv, NP, bqkv, nullptr, st));
        const float* q = qkv;
        const float* k = qkv + (size_t)C * NP;
        const float* v = qkv + (size_t)C * NP * 2u;
        QV_RC_(qv_gemm_sol(q, NP, true, k, NP, false, NP, NP, C, scale,
                           S, NP, nullptr, nullptr, st));
        qv_softmax_rows_sol_kernel<<<(unsigned)std::min<size_t>((size_t)NP, 65535u), 256, 0, st>>>(S, NP, NP);
        QV_OK_(cudaGetLastError());
        QV_RC_(qv_gemm_sol(v, NP, false, S, NP, true, C, NP, NP, 1.0f,
                           ao, NP, nullptr, nullptr, st));
        QV_RC_(qv_gemm_sol(wproj, C, false, ao, NP, false, C, NP, C, 1.0f,
                           x /*Cc*/, NP /*ldc*/, bproj /*bias*/, x /*resid==Cc*/, st));
        return FDIT_QV_OK;
    }
    QV_RC_(qv_rms(x, g, C, NP, normed, st));
    QV_RC_(qv_gemm(wqkv, C, false, normed, NP, false, 3 * C, NP, C, 1.0f, qkv, NP, st));
    /* qkv.bias is stored as one contiguous [3C] vector (q|k|v blocks), so a single per-row bias
     * pass over the [3C,NP] buffer (y[i] += b[i/NP]) applies it exactly to all three blocks. */
    QV_RC_(qv_bias(qkv, bqkv, 3 * C, NP, st));
    const float* q = qkv;
    const float* k = qkv + (size_t)C * NP;
    const float* v = qkv + (size_t)C * NP * 2u;
    /* S[p,q] = sum_c q[c,p]*k[c,q]  (opA on q transposes it; opB=false keeps k row-major [C,NP]) */
    QV_RC_(qv_gemm(q, NP, true, k, NP, false, NP, NP, C, scale, S, NP, st));
    /* grid-stride kernel; launch grid capped at min(#blocks, 65535) via qv_grid_for */
    qv_k_softmax_rows<<<(unsigned)std::min<size_t>((size_t)qv_grid_for((size_t)NP), 65535u),
                        128, 128 * sizeof(float), st>>>(S, NP, NP);
    QV_OK_(cudaGetLastError());
    /* ao[c,p] = sum_q V[c,q]*S[p,q] (AO = V @ S^T): A=v with opA=false/lda=NP reads v[c*NP+q]
     * (v is [C,NP]); B=S with opB=true/ldb=NP reads S[p*NP+q]. Output ao[c*NP+p], ldc=NP — no
     * transposed indexing of v (the old opB-on-v form indexed [C,NP] data as [NP,C] => OOB). */
    QV_RC_(qv_gemm(v, NP, false, S, NP, true, C, NP, NP, 1.0f, ao, NP, st));
    /* po[cout,p] = sum_c wproj[cout,c]*ao[c,p]: B row-major [C,NP] needs opB=false. */
    QV_RC_(qv_gemm(wproj, C, false, ao, NP, false, C, NP, C, 1.0f, po, NP, st));
    QV_RC_(qv_bias(po, bproj, C, NP, st));
    QV_RC_(qv_add(x, po, (size_t)C * NP, st));
    return FDIT_QV_OK;
}

/* ResidualBlock (comfy/ldm/wan/vae2_2.py): out = conv6(silu(RMS(conv2(silu(RMS(x)))))) + base,
 * base = x in place (Cin==Cout) or shortcut_1x1(x)+bias (Cin!=Cout; dst is a distinct buffer). */
static int qv_rb(FditQwen21Vae* c, const char* pfx, const float* xin, int Cin, float* dst, int Cout,
                 float* normed, float* t1, float* t2, float* col, size_t cap,
                 int h, int w, cudaStream_t st) {
    if (!c || !xin || !dst || !normed || !t1 || !t2 || h <= 0 || w <= 0) return FDIT_QV_ERR_ARG;
    char b[192];
    auto W = [&](const char* s) -> const float* {
        std::snprintf(b, sizeof(b), "%s%s", pfx, s);
        return qv_w(c, b);
    };
    const float* g1 = W("residual.0.gamma");
    const float* w1 = W("residual.2.weight");
    const float* b1 = W("residual.2.bias");
    const float* g2 = W("residual.3.gamma");
    const float* w2 = W("residual.6.weight");
    const float* b2 = W("residual.6.bias");
    if (!g1 || !w1 || !b1 || !g2 || !w2 || !b2) return FDIT_QV_ERR_FORMAT;
    const int HWp = h * w;
    if (!qv_use_legacy()) {
        /* SoL flow: RMS+SiLU fused -> conv(residual.2) with fused bias -> RMS+SiLU fused ->
         * conv(residual.6) with fused bias AND fused residual add writing directly into dst.
         * Cin==Cout: resid=xin==dst (read-before-write per element; disjoint from A/B).
         * Cin!=Cout: shortcut conv1 writes dst first, then conv6 fuses resid=dst on top. */
        QV_RC_(qv_rms_sol(xin, g1, Cin, HWp, normed, true, st));
        QV_RC_(qv_conv3(normed, Cin, h, w, w1, b1, t1, Cout, 0, col, cap, nullptr, st));
        QV_RC_(qv_rms_sol(t1, g2, Cout, HWp, normed, true, st));
        if (Cin != Cout) {
            const float* sw = W("shortcut.weight"); /* [Cout,Cin] row-major == CausalConv3d k=1 weight */
            const float* sb = W("shortcut.bias");
            if (!sw || !sb) return FDIT_QV_ERR_FORMAT;
            QV_RC_(qv_conv1(xin, Cin, HWp, sw, sb, dst, Cout, nullptr, st));
            QV_RC_(qv_conv3(normed, Cout, h, w, w2, b2, dst, Cout, 0, col, cap, dst, st));
        } else {
            QV_RC_(qv_conv3(normed, Cout, h, w, w2, b2, dst, Cout, 0, col, cap,
                            const_cast<float*>(xin), st));
        }
        return FDIT_QV_OK;
    }
    /* exact ResidualBlock flow: RMS -> SiLU -> conv(residual.2) -> RMS -> SiLU -> conv(residual.6) */
    QV_RC_(qv_rms(xin, g1, Cin, HWp, normed, st));
    QV_RC_(qv_silu(normed, (size_t)Cin * HWp, st));
    QV_RC_(qv_conv3(normed, Cin, h, w, w1, b1, t1, Cout, 0, col, cap, nullptr, st));
    QV_RC_(qv_rms(t1, g2, Cout, HWp, normed, st));
    QV_RC_(qv_silu(normed, (size_t)Cout * HWp, st));
    QV_RC_(qv_conv3(normed, Cout, h, w, w2, b2, t2, Cout, 0, col, cap, nullptr, st));
    if (Cin != Cout) {
        const float* sw = W("shortcut.weight"); /* [Cout,Cin] row-major == CausalConv3d k=1 weight */
        const float* sb = W("shortcut.bias");
        if (!sw || !sb) return FDIT_QV_ERR_FORMAT;
        QV_RC_(qv_conv1(xin, Cin, HWp, sw, sb, dst, Cout, nullptr, st));
        QV_RC_(qv_add(dst, t2, (size_t)Cout * HWp, st));
    } else {
        QV_RC_(qv_add(const_cast<float*>(xin), t2, (size_t)Cout * HWp, st));
    }
    return FDIT_QV_OK;
}

/* --------------------------------------------------------------- arena -- */

static int qv_ensure_arena(FditQwen21Vae* c, size_t need_floats) {
    if (need_floats == 0u) need_floats = 1u;
    if (c->arena && c->arena_cap >= need_floats) return FDIT_QV_OK;
    size_t cap = c->arena_cap ? c->arena_cap : (size_t)(1u << 20);
    while (cap < need_floats) {
        if (cap > ((size_t)1 << 30)) return FDIT_QV_ERR_OOM;
        cap *= 2u;
    }
    float* na = nullptr;
    if (cudaMalloc(&na, cap * sizeof(float)) != cudaSuccess) return FDIT_QV_ERR_OOM;
    if (c->arena) cudaFree(c->arena);
    c->arena = na;
    c->arena_cap = cap;
    return FDIT_QV_OK;
}

struct QvBump { FditQwen21Vae* c; float* base; size_t used; };

static float* qv_take(QvBump& bk, size_t nf) {
    if (nf == 0u) nf = 1u;
    if (!bk.base || bk.used + nf > bk.c->arena_cap) return nullptr;
    float* p = bk.base + bk.used;
    bk.used += nf;
    return p;
}

/* Upper bounds (floats) on the persistent scratch arena for one untiled encode/decode call. */
static size_t qv_enc_need(int h, int w) {
    const size_t HW = (size_t)h * (size_t)w;
    const size_t NP = (size_t)(h / 16) * (size_t)(w / 16);
    return 4u * HW + 5u * 96u * HW + 3u * 24u * HW + kQvColCapF32
         + 2304u * NP + NP * NP + 768u * NP + 768u * NP + 256u * NP + 64u * HW + 1024u;
}
static size_t qv_dec_need(int h_lat, int w_lat) {
    const size_t N = (size_t)h_lat * (size_t)w_lat;
    const size_t SZM = 73728u * N;
    return 64u * N + 64u * N + 8u * SZM + 3456u * N + N * N + 1152u * N + 1152u * N
         + kQvColCapF32 + 1024u * N + 64u * N + 1024u;
}

/* ---------------------------------------------------------- enc/dec cores -- */

/* Encoder core: chw_in [4,h,w] (image domain [-1,+1]) -> lat [64,h/16,w/16] CHW.
 * Caller must have reset c->arena_used = 0 and ensured arena >= qv_enc_need(h,w).
 * Stage flow: [AvgDown3D parity-trap skip from stage input] -> nres Res blocks -> Resample
 * ZeroPad2d(0,1,0,1) stride-2 conv; tflag stages use the f_t=2 AvgDown3D trap whose output is
 * exactly 2*cin channels (zero padded-frame groups), matching cout = 2*cin of the main path. */
static int qv_enc_core(FditQwen21Vae* c, const float* chw_in, float* lat, int h, int w,
                       cudaStream_t st) {
    if (!c || !chw_in || !lat || h < 16 || w < 16 || (h % 16) || (w % 16)) return FDIT_QV_ERR_ARG;
    const int ch0 = h, cw0 = w;
    const int lh = h / 16, lw = w / 16;
    const int NP = lh * lw;
    QvBump bk{c, c->arena, c->arena_used};
    auto take = [&](size_t n) -> float* { return qv_take(bk, n); };
    float* A    = take(96u * (size_t)ch0 * cw0);
    float* B    = take(96u * (size_t)ch0 * cw0);
    float* NORM = take(96u * (size_t)ch0 * cw0);
    float* T1   = take(96u * (size_t)ch0 * cw0);
    float* T2   = take(96u * (size_t)ch0 * cw0);
    float* SK   = take(24u * (size_t)ch0 * cw0);
    float* SK2  = take(24u * (size_t)ch0 * cw0);
    float* SKB  = take(24u * (size_t)ch0 * cw0); /* resample-output ping-pong partner of SK2 */
    float* COL  = take(kQvColCapF32);
    float* QKV  = take(2304u * (size_t)NP);
    float* S    = take((size_t)NP * NP);
    float* AO   = take(768u * (size_t)NP);
    float* PO   = take(768u * (size_t)NP);
    float* H1   = take(128u * (size_t)NP);
    float* H2   = take(128u * (size_t)NP);
    if (!A || !B || !NORM || !T1 || !T2 || !SK || !SK2 || !SKB || !COL || !QKV || !S || !AO || !PO || !H1 || !H2)
        return FDIT_QV_ERR_OOM;

    /* conv_in: 4 -> 96 @ full res */
    QV_RC_(qv_conv3(chw_in, 4, ch0, cw0, qv_w(c, "encoder.conv1.weight"),
                    qv_w(c, "encoder.conv1.bias"), A, 96, 0, COL, kQvColCapF32,
                    nullptr /*resid*/, st));
    float* bufs[2] = {A, B};
    int idx = 0;
    float* cur = A;
    int curC = 96, ch = ch0, cw = cw0;

    for (int i = 0; i < 5; ++i) {
        const QvEncStage& sg = kQvEncStages[i];
        /* Stage 4 (down_flag=False): AvgDown3D(768->768,f_t=1,f_s=1) is the IDENTITY skip —
         * snapshot the stage input before Res blocks mutate it in place, add it back after. */
        const bool ident_skip = !sg.resample;
        if (ident_skip) {
            const size_t sn = (size_t)sg.cout * (size_t)ch * cw;
            if (sn > (size_t)24u * ch0 * cw0) return FDIT_QV_ERR_ARG;
            if (cudaMemcpyAsync(SK, cur, sn * sizeof(float), cudaMemcpyDeviceToDevice, st) != cudaSuccess)
                return FDIT_QV_ERR_CUDA;
            QV_OK_(cudaGetLastError());
        } else if (sg.resample) {
            /* AvgDown3D parity-trap shortcut computed from the STAGE INPUT (x_copy). */
            const size_t skn = (sg.ft == 2) ? (size_t)(2 * curC) * (ch / 2) * (cw / 2)
                                            : (size_t)curC * (ch / 2) * (cw / 2);
            if (skn > (size_t)24u * (size_t)ch0 * cw0) return FDIT_QV_ERR_ARG;
            if (!qv_use_legacy()) {
                const dim3 blk(32, 8);
                const int OH = ch / 2, OW = cw / 2;
                const dim3 g((unsigned)((OW + 31) / 32), (unsigned)((OH + 7) / 8),
                             (unsigned)((sg.ft == 2) ? 2 * curC : curC));
                if (sg.ft == 2) qv_k_avgdown_t2s2_sol<<<g, blk, 0, st>>>(cur, curC, ch, cw, SK);
                else            qv_k_avgdown_t1s2_sol<<<g, blk, 0, st>>>(cur, curC, ch, cw, SK);
            } else if (sg.ft == 2) {
                qv_k_avgdown_t2s2<<<qv_grid_for(skn), 256, 0, st>>>(cur, curC, ch, cw, SK);
            } else {
                qv_k_avgdown_t1s2<<<qv_grid_for(skn), 256, 0, st>>>(cur, curC, ch, cw, SK);
            }
            QV_OK_(cudaGetLastError());
        }
        for (int b = 0; b < sg.nres; ++b) {
            const int cinb = (b == 0) ? sg.cin : sg.cout;
            char pfx[128];
            std::snprintf(pfx, sizeof(pfx), "encoder.downsamples.%d.downsamples.%d.", i, b);
            float* dst = (cinb != sg.cout) ? bufs[idx ^ 1] : cur;
            QV_RC_(qv_rb(c, pfx, cur, cinb, dst, sg.cout, NORM, T1, T2, COL, kQvColCapF32, ch, cw, st));
            if (cinb != sg.cout) idx ^= 1;
            cur = dst;
        }
        curC = sg.cout; /* resample conv input channels = stage output channels */
        if (ident_skip) {
            QV_RC_(qv_add(cur, SK, (size_t)sg.cout * (size_t)ch * cw, st)); /* x + identity(x_copy) */
        } else if (sg.resample) {
            char rfx[160];
            std::snprintf(rfx, sizeof(rfx), "encoder.downsamples.%d.downsamples.%d.resample.1",
                          i, sg.nres);
            /* Ping-pong destination so the stride-2 conv never reads/writes the same buffer
             * (in-place im2col would corrupt the source taps). */
            float* dst_r = (i & 1) ? SKB : SK2;
            const bool legacy_rs = qv_use_legacy();
            QV_RC_(qv_conv3(cur, curC, ch, cw, qv_w(c, (std::string(rfx) + ".weight").c_str()),
                            qv_w(c, (std::string(rfx) + ".bias").c_str()), dst_r, sg.cout, 1,
                            COL, kQvColCapF32,
                            legacy_rs ? nullptr : SK /*fused AvgDown shortcut add*/, st));
            const size_t on = (size_t)sg.cout * (ch / 2) * (cw / 2);
            if (legacy_rs) QV_RC_(qv_add(dst_r, SK, on, st));
            cur = dst_r;
            ch /= 2;
            cw /= 2;
            curC = sg.cout;
        }
    }

    /* middle: Res(768) -> AttentionBlock(768) -> Res(768); head tail at latent resolution */
    QV_RC_(qv_rb(c, "encoder.middle.0.", cur, 768, cur, 768, NORM, T1, T2, COL, kQvColCapF32,
                 lh,
                 lw,
                 st));
    QV_RC_(qv_attn(c, "encoder.middle.1", 768, NP, cur, NORM, QKV, S, AO, PO, st));
    QV_RC_(qv_rb(c, "encoder.middle.2.", cur, 768, cur, 768, NORM, T1, T2, COL, kQvColCapF32,
                 lh,
                 lw,
                 st));
    if (!qv_use_legacy()) {
        QV_RC_(qv_rms_sol(cur, qv_w(c, "encoder.head.0.gamma"), 768, NP, NORM, true /*fuse SiLU*/, st));
    } else {
        QV_RC_(qv_rms(cur, qv_w(c, "encoder.head.0.gamma"), 768, NP, NORM, st));
        QV_RC_(qv_silu(NORM, (size_t)768 * NP, st));
    }
    QV_RC_(qv_conv3(NORM, 768, lh, lw, qv_w(c, "encoder.head.2.weight"),
                    qv_w(c, "encoder.head.2.bias"), H1, 128, 0, COL, kQvColCapF32,
                    nullptr /*resid*/, st));
    QV_RC_(qv_conv1(H1, 128, NP, qv_w(c, "conv1.weight"),
                    qv_w(c, "conv1.bias"), H2, 128, nullptr /*resid*/, st));
    qv_k_head_out<<<qv_grid_for((size_t)64u * NP), 256, 0, st>>>(
        H2, lat, c->d_lmean, c->d_lstd, NP,
        (c->cfg.normalize_latents != 0) ? 1 : 0);
    QV_OK_(cudaGetLastError());
    c->arena_used = bk.used;
    return FDIT_QV_OK;
}

/* Decoder core: carves latent rect (sx0,sy0,lw_tile,lh_tile) from user buffer [64,buf_w,buf_h] CHW
 * -> raw decoder CHW [4,16*lh_tile,16*lw_tile] via *raw_out (image domain [-1,+1]).
 * Caller must have reset c->arena_used = 0 and ensured arena >= qv_dec_need(lw_tile,lh_tile). */
static int qv_dec_core(FditQwen21Vae* c, const float* lat_user,
                       bool user_is_normalized_latent,
                       int buf_w, int buf_h, int sx0, int sy0, int lw_tile, int lh_tile,
                       float** raw_out, cudaStream_t st) {
    if (!c || !lat_user || !raw_out || lw_tile < 1 || lh_tile < 1 || buf_w < 1 || buf_h < 1) return FDIT_QV_ERR_ARG;
    if (sx0 < 0 || sy0 < 0 || sx0 + lw_tile > buf_w || sy0 + lh_tile > buf_h) return FDIT_QV_ERR_ARG;
    const int N = lw_tile * lh_tile;
    const size_t SZM = 73728u * (size_t)N;
    QvBump bk{c, c->arena, c->arena_used};
    auto take = [&](size_t n) -> float* { return qv_take(bk, n); };
    float* L    = take(64u * (size_t)N);
    float* CI   = take(64u * (size_t)N);
    float* A    = take(SZM);
    float* B    = take(SZM);
    float* NORM = take(SZM);
    float* T1   = take(SZM);
    float* T2   = take(SZM);
    float* SK   = take(SZM);
    float* SK2  = take(SZM);
    float* SKB  = take(SZM); /* resample-output ping-pong partner of SK2 */
    float* QKV  = take(3456u * (size_t)N);
    float* S    = take((size_t)N * N);
    float* AO   = take(1152u * (size_t)N);
    float* PO   = take(1152u * (size_t)N);
    float* COL  = take(kQvColCapF32);
    float* HD   = take(4u * 256u * (size_t)N);
    if (!L || !CI || !A || !B || !NORM || !T1 || !T2 || !SK || !SK2 || !SKB || !QKV || !S || !AO || !PO || !COL || !HD)
        return FDIT_QV_ERR_OOM;

    /* optional latent standardization inverse: z*std[c]+mean[c] (carves the tile rect) */
    qv_k_latent_sub<<<qv_grid_for((size_t)64u * N), 256, 0, st>>>(
        lat_user, buf_w, buf_h, sx0, sy0, lw_tile, lh_tile,
        c->d_lmean, c->d_lstd,
        (c->cfg.normalize_latents != 0 && user_is_normalized_latent) ? 1 : 0, L);
    QV_OK_(cudaGetLastError());

    /* conv2 (root key) 1x1 64->64 ; decoder.conv_in k3 pad1 64->1152 @ latent res */
    QV_RC_(qv_conv1(L, 64, N, qv_w(c, "conv2.weight"),
                    qv_w(c, "conv2.bias"), CI, 64, nullptr /*resid*/, st));
    QV_RC_(qv_conv3(CI, 64, lh_tile, lw_tile, qv_w(c, "decoder.conv1.weight"),
                    qv_w(c, "decoder.conv1.bias"), A, 1152, 0, COL, kQvColCapF32,
                    nullptr /*resid*/, st));

    float* bufs[2] = {A, B};
    int idx = 0;
    float* cur = A;
    int curC = 1152, ch = lh_tile, cw = lw_tile;

    /* middle: Res / Attn / Res @ 1152 */
    QV_RC_(qv_rb(c, "decoder.middle.0.", cur, 1152, cur, 1152, NORM, T1, T2, COL, kQvColCapF32,
                 lh_tile,
                 lw_tile,
                 st));
    QV_RC_(qv_attn(c, "decoder.middle.1", 1152, N, cur, NORM, QKV, S, AO, PO, st));
    QV_RC_(qv_rb(c, "decoder.middle.2.", cur, 1152, cur, 1152, NORM, T1, T2, COL, kQvColCapF32,
                 lh_tile,
                 lw_tile,
                 st));

    for (int i = 0; i < 5; ++i) {
        const QvDecStage& dg = kQvDecStages[i];
        if (dg.upsample && dg.ft > 0) {
            /* DupUp3D shortcut from the STAGE INPUT before Res blocks may overwrite it.
             * repeats R = cout*ft*4/cin: stage0/1 R=8 -> out[o]=x[o]; stage2 R=4 -> out[c]=x[2c+1]
             * (first_chunk keeps t=factor_t-1); stage3 ft=1 R=2 -> dy picks x[2c]/x[2c+1]. */
            const int R = dg.cout * dg.ft * 4 / dg.cin;
            const size_t skn = (size_t)dg.cout * (2 * ch) * (2 * cw);
            if (skn > SZM || R <= 0) return FDIT_QV_ERR_ARG;
            if (!qv_use_legacy()) {
                const dim3 blk(32, 8);
                const dim3 g((unsigned)((cw + 31) / 32), (unsigned)((ch + 7) / 8),
                             (unsigned)dg.cout);
                qv_k_dupup_sol<<<g, blk, 0, st>>>(cur, ch, cw, dg.cout, dg.ft, 2, R, SK);
            } else {
                qv_k_dupup<<<qv_grid_for((size_t)dg.cout * ch * cw), 256, 0, st>>>(
                    cur, ch, cw, dg.cout, dg.ft, 2, R, SK);
            }
            QV_OK_(cudaGetLastError());
        }
        for (int b = 0; b < dg.nres; ++b) {
            const int cinb = (b == 0) ? dg.cin : dg.cout;
            char pfx[128];
            std::snprintf(pfx, sizeof(pfx), "decoder.upsamples.%d.upsamples.%d.", i, b);
            float* dst = (cinb != dg.cout) ? bufs[idx ^ 1] : cur;
            QV_RC_(qv_rb(c, pfx, cur, cinb, dst, dg.cout, NORM, T1, T2, COL, kQvColCapF32, ch, cw, st));
            if (cinb != dg.cout) idx ^= 1;
            cur = dst;
        }
        curC = dg.cout; /* resample conv input channels = stage output channels */
        if (dg.upsample && dg.ft > 0) {
            char rfx[160];
            std::snprintf(rfx, sizeof(rfx), "decoder.upsamples.%d.upsamples.%d.resample.1",
                          i, dg.nres);
            /* Ping-pong destination so the nearest-exact-2x conv never reads/writes the same
             * buffer (in-place im2col would corrupt the source taps). */
            float* dst_r = (i & 1) ? SKB : SK2;
            const bool legacy_rs = qv_use_legacy();
            QV_RC_(qv_conv3(cur, curC, ch, cw, qv_w(c, (std::string(rfx) + ".weight").c_str()),
                            qv_w(c, (std::string(rfx) + ".bias").c_str()), dst_r, dg.cout, 2,
                            COL, kQvColCapF32,
                            legacy_rs ? nullptr : SK /*fused DupUp shortcut add*/, st));
            const size_t on = (size_t)dg.cout * (2 * ch) * (2 * cw);
            if (legacy_rs) QV_RC_(qv_add(dst_r, SK, on, st));
            cur = dst_r;
            ch *= 2;
            cw *= 2;
            curC = dg.cout;
        }
    }

    /* head: RMS_norm -> SiLU -> Conv3x3 144->4 @ final res */
    const int FNP = ch * cw;
    if (!qv_use_legacy()) {
        QV_RC_(qv_rms_sol(cur, qv_w(c, "decoder.head.0.gamma"), 144, FNP, NORM,
                          true /*fuse SiLU*/, st));
    } else {
        QV_RC_(qv_rms(cur, qv_w(c, "decoder.head.0.gamma"), 144, FNP, NORM, st));
        QV_RC_(qv_silu(NORM, (size_t)144 * FNP, st));
    }
    QV_RC_(qv_conv3(NORM, 144, ch, cw, qv_w(c, "decoder.head.2.weight"),
                    qv_w(c, "decoder.head.2.bias"), HD, 4, 0, COL, kQvColCapF32,
                    nullptr /*resid*/, st));
    c->arena_used = bk.used;
    *raw_out = HD;
    return FDIT_QV_OK;
}

/* ------------------------------------------------------------ public API -- */

FDIT_API void fdit_qwen21_vae_default_config(FditQwen21VaeConfig* cfg) {
    if (!cfg) return;
    std::memset(cfg, 0, sizeof(*cfg));
    cfg->tile_size_px = 0;       /* untiled */
    cfg->tile_overlap_px = 64;
    cfg->normalize_latents = 1;
    cfg->output_rgba = 0;
}

FDIT_API int32_t fdit_qwen21_vae_load(const char* safetensors_path, const FditQwen21VaeConfig* cfg_in,
                                      FditQwen21Vae** out_ctx) {
    if (!out_ctx) return FDIT_QV_ERR_ARG;
    *out_ctx = nullptr;
    if (!safetensors_path || !safetensors_path[0]) return FDIT_QV_ERR_ARG;

    FditQwen21VaeConfig cfg{};
    fdit_qwen21_vae_default_config(&cfg);
    if (cfg_in) cfg = *cfg_in;
    if (cfg.tile_size_px < 0) return FDIT_QV_ERR_ARG;
    if (cfg.tile_size_px > 0 && (cfg.tile_size_px % 16 != 0 || cfg.tile_size_px < 16)) return FDIT_QV_ERR_ARG;
    if (cfg.tile_size_px > 0 &&
        (cfg.tile_overlap_px % 16 != 0 || cfg.tile_overlap_px <= 0 || cfg.tile_overlap_px >= cfg.tile_size_px))
        return FDIT_QV_ERR_ARG;
    if (cfg.normalize_latents != 0 && cfg.normalize_latents != 1) return FDIT_QV_ERR_ARG;
    if (cfg.output_rgba != 0 && cfg.output_rgba != 1) return FDIT_QV_ERR_ARG;

    FditQwen21Vae* c = nullptr;
    try {
        c = new FditQwen21Vae();
    } catch (...) {
        return FDIT_QV_ERR_OOM;
    }
    c->cfg = cfg;

    int32_t rc = FDIT_QV_OK;
    do {
    fdit::MappedFile mf;
    if (!mf.open_ro(safetensors_path)) { rc = FDIT_QV_ERR_IO; break; }
    uint64_t db = 0u;
    std::unordered_map<std::string, fdit::StTensorInfo> tm;
    if (!fdit::parse_safetensors_header(mf.data, mf.size, db, tm)) { rc = FDIT_QV_ERR_FORMAT; break; }

    /* The six time_conv tensors must be present but are validated-then-SKIPPED (T=1 never runs them). */
    int tcount = 0;
    for (const auto& kv : tm) if (kv.first.find("time_conv") != std::string::npos) ++tcount;
    if (tcount < 6) { rc = FDIT_QV_ERR_FORMAT; break; }

    std::vector<QvReqKey> req;
    qv_required_keys(req);
    const uint8_t* payload = mf.data + db;
    std::vector<float> blob;
    bool ok = true;
    for (const QvReqKey& k : req) {
        auto it = tm.find(k.name);
        if (it == tm.end()) { ok = false; break; }
        const fdit::StTensorInfo& ti = it->second;
        const bool bf16 = (ti.dtype == "BF16");
        const bool f32 = (ti.dtype == "F32");
        if ((!bf16 && !f32) || ti.shape.size() != k.shape.size()) { ok = false; break; }
        size_t nelem = 1u;
        for (size_t j = 0; j < k.shape.size(); ++j) {
            if (ti.shape[j] != k.shape[j]) { ok = false; break; }
            nelem *= static_cast<size_t>(k.shape[j]);
        }
        if (!ok) break;
        const size_t esz = bf16 ? 2u : 4u;
        if (ti.end < ti.begin || (ti.end - ti.begin) != nelem * esz) { ok = false; break; }
        const size_t cur_off = blob.size();
        try {
            blob.resize(cur_off + nelem);
        } catch (...) {
            ok = false; break;
        }
        const uint8_t* p = payload + ti.begin;
        if (bf16) {
            for (size_t i = 0; i < nelem; ++i) {
                const uint32_t bits = ((uint32_t)p[2u * i] | ((uint32_t)p[2u * i + 1u] << 8)) << 16;
                std::memcpy(blob.data() + cur_off + i, &bits, sizeof(float));
            }
        } else {
            std::memcpy(blob.data() + cur_off, p, nelem * sizeof(float));
        }
        c->woff[k.name] = cur_off;
    }
    if (!ok || blob.empty()) { rc = FDIT_QV_ERR_FORMAT; break; }

    /* One cudaMalloc + one HtoD copy with a sizeof-multiplied byte count (host vectors NEVER reach kernels). */
    const size_t wbytes = blob.size() * sizeof(float);
    void* dw = nullptr;
    if (cudaMalloc(&dw, wbytes) != cudaSuccess) { rc = FDIT_QV_ERR_OOM; break; }
    c->wblob = static_cast<float*>(dw);
    c->wblob_n = blob.size();
    if (cudaMemcpy(c->wblob, blob.data(), wbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        rc = FDIT_QV_ERR_CUDA; break;
    }
    /* Device copies of the latent standardization tables (read by head_out / latent_sub kernels). */
    float* dm = nullptr;
    float* dsd = nullptr;
    if (cudaMalloc(&dm, 64u * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&dsd, 64u * sizeof(float)) != cudaSuccess) {
        rc = FDIT_QV_ERR_OOM; break;
    }
    c->d_lmean = dm;
    c->d_lstd = dsd;
    if (cudaMemcpy(dm, kQvLatentsMean, 64u * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(dsd, kQvLatentsStd, 64u * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        rc = FDIT_QV_ERR_CUDA; break;
    }
    } while (false);

    if (rc != FDIT_QV_OK) {
        fdit_qwen21_vae_free(c); /* frees every partial device allocation; 0B leak on error paths */
        *out_ctx = nullptr;
        return rc;
    }
    *out_ctx = c;
    return FDIT_QV_OK;
}

FDIT_API void fdit_qwen21_vae_free(FditQwen21Vae* ctx) {
    if (!ctx) return;
    if (ctx->wblob) { cudaFree(ctx->wblob); ctx->wblob = nullptr; }
    if (ctx->arena) { cudaFree(ctx->arena); ctx->arena = nullptr; ctx->arena_cap = 0; }
    if (ctx->d_lmean) { cudaFree(ctx->d_lmean); ctx->d_lmean = nullptr; }
    if (ctx->d_lstd) { cudaFree(ctx->d_lstd); ctx->d_lstd = nullptr; }
    delete ctx;
}

static int qv_run_encode(FditQwen21Vae* c, const float* img_hwc_dev, int width, int height,
                         int channels, float* out_latent, cudaStream_t st) {
    const int GW = width / 16, GH = height / 16;
    if (c->cfg.tile_size_px == 0) {
        const size_t need = qv_enc_need(height, width);
        QV_RC_(qv_ensure_arena(c, need));
        c->arena_used = 0u;
        QvBump bk{c, c->arena, 0u};
        float* CI = qv_take(bk, 4u * (size_t)height * width);
        if (!CI) return FDIT_QV_ERR_OOM;
        c->arena_used = bk.used;
        if (!qv_use_legacy()) {
            const dim3 blk(32, 8);
            const dim3 g((unsigned)((width + 31) / 32), (unsigned)((height + 7) / 8));
            qv_k_hwc_to_chw_sol<<<g, blk, 0, st>>>(img_hwc_dev, channels, height, width, CI);
        } else {
            qv_k_hwc_to_chw<<<qv_grid_for(4u * (size_t)height * width), 256, 0, st>>>(
                img_hwc_dev, channels, height, width, CI);
        }
        QV_OK_(cudaGetLastError());
        return qv_enc_core(c, CI, out_latent, height, width, st);
    }
    /* Tiled: blend overlapping tiles in latent space with linear ramps (normalized per tile; linear). */
    const int T = c->cfg.tile_size_px, Ov = c->cfg.tile_overlap_px;
    const size_t need = qv_enc_need(T < width ? T : width, T < height ? T : height)
                      + 64u * (size_t)GW * GH + (size_t)GW * GH + 4096u;
    QV_RC_(qv_ensure_arena(c, need));
    float* accV = c->arena;                       /* [64,GH,GW] */
    float* accW = accV + 64u * (size_t)GW * GH;   /* [GH,GW]   */
    const size_t core_base = 64u * (size_t)GW * GH + (size_t)GW * GH;
    if (cudaMemsetAsync(accV, 0, 64u * (size_t)GW * GH * sizeof(float), st) != cudaSuccess ||
        cudaMemsetAsync(accW, 0, (size_t)GW * GH * sizeof(float), st) != cudaSuccess)
        return FDIT_QV_ERR_CUDA;
    std::vector<int> xs, ys;
    for (int x0 = 0; x0 < width; x0 += T - Ov) xs.push_back(x0);
    for (int y0 = 0; y0 < height; y0 += T - Ov) ys.push_back(y0);
    for (int y0 : ys) {
        for (int x0 : xs) {
            const int tw = (x0 + T <= width) ? T : (width - x0);
            const int th = (y0 + T <= height) ? T : (height - y0);
            c->arena_used = core_base;
            QvBump bk{c, c->arena, core_base};
            float* CI = qv_take(bk, 4u * (size_t)tw * th);
            float* lat_t = qv_take(bk, 64u * (size_t)(tw / 16) * (th / 16));
            if (!CI || !lat_t) return FDIT_QV_ERR_OOM;
            qv_k_tile_extract<<<qv_grid_for(4u * (size_t)tw * th), 256, 0, st>>>(
                img_hwc_dev, channels, width, x0, y0, tw, th, CI);
            QV_OK_(cudaGetLastError());
            const int rc = qv_enc_core(c, CI, lat_t, th, tw, st);
            if (rc != FDIT_QV_OK) return rc;
            if (!qv_use_legacy()) {
                const size_t bn = 64u * (size_t)(tw / 16) * (size_t)(th / 16);
                qv_blend_accum_sol_kernel<<<qv_grid_for(bn), 256, 0, st>>>(
                    lat_t, accV, accW, 64, GW, GH, x0 / 16, y0 / 16, tw / 16, th / 16, Ov / 16);
            } else {
                qv_k_blend_accum<<<qv_grid_for(64u * (size_t)GW * GH), 256, 0, st>>>(
                    lat_t, accV, accW, 64, GW, GH, x0 / 16, y0 / 16, tw / 16, th / 16, Ov / 16);
            }
            QV_OK_(cudaGetLastError());
        }
    }
    qv_k_blend_div_latent<<<qv_grid_for(64u * (size_t)GW * GH), 256, 0, st>>>(
        accV, accW, out_latent, 64, GW, GH);
    QV_OK_(cudaGetLastError());
    return FDIT_QV_OK;
}

FDIT_API int32_t fdit_qwen21_vae_encode_f32(FditQwen21Vae* ctx, const float* img_hwc_dev,
                                            int width, int height, int channels,
                                            float* out_latent_64chw_dev, cudaStream_t stream) {
    if (!ctx || !img_hwc_dev || !out_latent_64chw_dev) return FDIT_QV_ERR_ARG;
    if (channels != 3 && channels != 4) return FDIT_QV_ERR_ARG;
    if (width < 16 || height < 16 || (width % 16) != 0 || (height % 16) != 0) return FDIT_QV_ERR_ARG;
    try {
        return qv_run_encode(ctx, img_hwc_dev, width, height, channels,
                             out_latent_64chw_dev, stream ? stream : static_cast<cudaStream_t>(0));
    } catch (...) {
        return FDIT_QV_ERR_OOM;
    }
}

static int qv_run_decode(FditQwen21Vae* c, const float* latent_64chw_dev, int h_lat, int w_lat,
                         float* out_img_hwc_dev, int out_channels, cudaStream_t st) {
    if (c->cfg.tile_size_px == 0) {
        const size_t need = qv_dec_need(w_lat, h_lat);
        QV_RC_(qv_ensure_arena(c, need));
        c->arena_used = 0u;
        float* raw = nullptr;
        const int rc = qv_dec_core(c, latent_64chw_dev, true, w_lat, h_lat, 0, 0, w_lat, h_lat,
                                   &raw, st);
        if (rc != FDIT_QV_OK) return rc;
        const int H = h_lat * 16, W = w_lat * 16;
        if (!qv_use_legacy()) {
            const dim3 blk(32, 8);
            const dim3 g((unsigned)((W + 31) / 32), (unsigned)((H + 7) / 8));
            qv_k_finalize_chw_hwc_sol<<<g, blk, 0, st>>>(raw, out_img_hwc_dev,
                                                         out_channels, H, W);
        } else {
            qv_k_finalize_chw_hwc<<<qv_grid_for((size_t)out_channels * H * W), 256, 0, st>>>(
                raw, out_img_hwc_dev, out_channels, H, W);
        }
        QV_OK_(cudaGetLastError());
        return FDIT_QV_OK;
    }
    /* Tiled: decode overlapping latent tiles; blend raw CHW in image space; clamp-div to [0,1] HWC. */
    const int T = c->cfg.tile_size_px, Ov = c->cfg.tile_overlap_px;
    const int lw_max = (T < w_lat * 16 ? T : w_lat * 16) / 16;
    const int lh_max = (T < h_lat * 16 ? T : h_lat * 16) / 16;
    const size_t need = qv_dec_need(lw_max < 1 ? 1 : lw_max, lh_max < 1 ? 1 : lh_max)
                      + 4u * (size_t)(w_lat * 16) * (h_lat * 16) + (size_t)(w_lat * 16) * (h_lat * 16) + 4096u;
    QV_RC_(qv_ensure_arena(c, need));
    const int W = w_lat * 16, H = h_lat * 16;
    float* accV = c->arena;                    /* [4,H,W] raw CHW */
    float* accW = accV + 4u * (size_t)H * W;   /* [H,W] */
    const size_t core_base = 4u * (size_t)H * W + (size_t)H * W;
    if (cudaMemsetAsync(accV, 0, 4u * (size_t)H * W * sizeof(float), st) != cudaSuccess ||
        cudaMemsetAsync(accW, 0, (size_t)H * W * sizeof(float), st) != cudaSuccess)
        return FDIT_QV_ERR_CUDA;
    std::vector<int> xs, ys;
    for (int x0 = 0; x0 < W; x0 += T - Ov) xs.push_back(x0);
    for (int y0 = 0; y0 < H; y0 += T - Ov) ys.push_back(y0);
    for (int y0 : ys) {
        for (int x0 : xs) {
            const int twi = (x0 + T <= W) ? T : (W - x0);
            const int thi = (y0 + T <= H) ? T : (H - y0);
            c->arena_used = core_base;
            float* raw = nullptr;
            const int rc = qv_dec_core(c, latent_64chw_dev, true, w_lat, h_lat,
                                       x0 / 16, y0 / 16, twi / 16, thi / 16, &raw, st);
            if (rc != FDIT_QV_OK) return rc;
            if (!qv_use_legacy()) {
                const size_t bn = 4u * (size_t)twi * (size_t)thi;
                qv_blend_accum_sol_kernel<<<qv_grid_for(bn), 256, 0, st>>>(
                    raw, accV, accW, 4, W, H, x0, y0, twi, thi, Ov);
            } else {
                qv_k_blend_accum<<<qv_grid_for(4u * (size_t)H * W), 256, 0, st>>>(
                    raw, accV, accW, 4, W, H, x0, y0, twi, thi, Ov);
            }
            QV_OK_(cudaGetLastError());
        }
    }
    qv_k_blend_div_img_clamp<<<qv_grid_for((size_t)out_channels * H * W), 256, 0, st>>>(
        accV, accW, out_img_hwc_dev, out_channels, W, H);
    QV_OK_(cudaGetLastError());
    return FDIT_QV_OK;
}

FDIT_API int32_t fdit_qwen21_vae_decode_f32(FditQwen21Vae* ctx, const float* latent_64chw_dev,
                                            int h_lat, int w_lat, float* out_img_hwc_dev,
                                            int out_channels, cudaStream_t stream) {
    if (!ctx || !latent_64chw_dev || !out_img_hwc_dev) return FDIT_QV_ERR_ARG;
    if (h_lat < 1 || w_lat < 1) return FDIT_QV_ERR_ARG;
    if (out_channels != 3 && out_channels != 4) return FDIT_QV_ERR_ARG;
    try {
        return qv_run_decode(ctx, latent_64chw_dev, h_lat, w_lat,
                             out_img_hwc_dev, out_channels, stream ? stream : static_cast<cudaStream_t>(0));
    } catch (...) {
        return FDIT_QV_ERR_OOM;
    }
}
