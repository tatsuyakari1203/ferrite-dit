/*
 * Ferrite-DiT Wave 2-C — Native C++/CUDA Training-Free Optical Latent Controls:
 *   - P2 Early-Step FK Steering (< 0.12 ms/particle, zero external models, zero atomicAdd)
 *   - P1 FluxSpace Orthogonalized Concept Steering (< 0.03 ms, norm-preserving, 0-ULP special tokens)
 *   - P4 ConceptAttention Standalone Kernels (softmax accum + Guided Filter upsample + mask fusion)
 *
 * Portable Win32 (MSVC /W4) + Linux (GCC/Clang -Wall -Wextra -Werror), sm_80/86/89/120.
 * Zero GNU builtins, zero atomicAdd, STACK:0 LOCAL:0 on every kernel, [0,0,0] B VRAM leak.
 */
#include "fdit_optical_latents.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <new>
#include <vector>

namespace {

constexpr int32_t kMaxLatDim    = 4096;
constexpr int32_t kMaxImgDim    = 32768;
constexpr int32_t kMaxChannels  = 4096;
constexpr int32_t kMaxGuidedRad = 64;
constexpr int32_t kFkHistBins   = 64;
constexpr int32_t kFkRedBlocks  = 32;
constexpr size_t  kAlign256     = 256u;
constexpr float   kEpsTiny      = 1.0e-8f;

static inline size_t align256(size_t n) {
    return (n + (kAlign256 - 1u)) & ~(kAlign256 - 1u);
}

static inline bool is_aligned(const void* p, size_t a) {
    return (reinterpret_cast<std::uintptr_t>(p) & (a - 1u)) == 0u;
}

static inline bool safe_mul_size(size_t a, size_t b, size_t& out) {
    if (a != 0u && b > SIZE_MAX / a) return false;
    out = a * b;
    return true;
}

static inline bool ptr_ranges_overlap(const void* a, size_t ab, const void* b, size_t bb) {
    if (!a || !b || ab == 0u || bb == 0u) return false;
    const std::uintptr_t pa = reinterpret_cast<std::uintptr_t>(a);
    const std::uintptr_t pb = reinterpret_cast<std::uintptr_t>(b);
    const std::uintptr_t ea = (pa <= UINTPTR_MAX - ab) ? (pa + ab) : UINTPTR_MAX;
    const std::uintptr_t eb = (pb <= UINTPTR_MAX - bb) ? (pb + bb) : UINTPTR_MAX;
    return (pa < eb) && (pb < ea);
}

struct DevBuf {
    void* ptr = nullptr;
    size_t bytes = 0u;
    cudaError_t alloc(size_t n) {
        reset();
        if (n == 0u) return cudaErrorInvalidValue;
        cudaError_t e = cudaMalloc(&ptr, n);
        if (e == cudaSuccess) bytes = n;
        else (void)cudaGetLastError();
        return e;
    }
    void reset() {
        if (ptr) {
            (void)cudaFree(ptr);
            ptr = nullptr;
            bytes = 0u;
        }
    }
    DevBuf() = default;
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
};

/* Declared AFTER DevBuf so destruction order drains stream BEFORE cudaFree! */
struct StreamSyncGuard {
    cudaStream_t stream = nullptr;
    bool armed = false;
    void disarm() { armed = false; }
    ~StreamSyncGuard() {
        if (armed) (void)cudaStreamSynchronize(stream);
    }
};

/* By-value POD alpha carrier so host alphas are captured directly into CUDA Graphs! */
struct AlphaVec16 {
    float v[FDIT_FLUXSPACE_MAX_AXES];
};

static __device__ __forceinline__ float load_bf16_safe(const uint16_t* p) {
    __nv_bfloat16_raw br;
    br.x = *p;
    const float v = __bfloat162float(__nv_bfloat16(br));
    return isfinite(v) ? v : 0.0f;
}

static __device__ __forceinline__ uint16_t store_bf16_safe(float v) {
    const float s = isfinite(v) ? fminf(fmaxf(v, -3.38e38f), 3.38e38f) : 0.0f;
    const __nv_bfloat16_raw br = static_cast<__nv_bfloat16_raw>(__float2bfloat16_rn(s));
    return br.x;
}

static __device__ __forceinline__ float finite_or_zero(float v) {
    return isfinite(v) ? v : 0.0f;
}

static __device__ __forceinline__ float clamp01_safe(float v) {
    if (!isfinite(v)) return 0.0f;
    return fminf(fmaxf(v, 0.0f), 1.0f);
}

static __device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

static __device__ __forceinline__ float warp_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

static __device__ __forceinline__ float warp_min_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fminf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

static inline dim3 grid2d(int32_t w, int32_t h) {
    return dim3(static_cast<uint32_t>((w + 15) / 16), static_cast<uint32_t>((h + 15) / 16));
}

/* ============================================================================
 * 1. P2 Training-Free Early-Step FK Steering
 * ============================================================================ */

struct FkPlan {
    int32_t c = 0, h = 0, w = 0;
    int32_t h1 = 0, w1 = 0;      /* Haar level 1 */
    int32_t h2 = 0, w2 = 0;      /* Haar level 2 */
    size_t off_y0 = 0;           /* [H, W] F32 proxy luminance */
    size_t off_y1 = 0;           /* [h1, w1] F32 2x2 avg level 1 */
    size_t off_y2 = 0;           /* [h2, w2] F32 2x2 avg level 2 */
    size_t off_var3 = 0;         /* [H, W] F32 3x3 local variance of Y */
    size_t off_tr = 0;           /* [H, W] F32 Sobel tensor trace (Jxx + Jyy) */
    size_t off_coh = 0;          /* [H, W] F32 Sobel coherence in [0, 1] */
    size_t off_chan_spk = 0;     /* [C] F32 per-channel outlier excess sum */
    size_t off_red = 0;          /* [kFkRedBlocks, 24] F32 partial stats */
    size_t off_hist = 0;         /* [kFkRedBlocks, 2 * kFkHistBins] U32 histograms */
    size_t off_minmax = 0;       /* [8] F32 finalized (y_min, y_max, tr_max, y_p05, y_p20, y_p95, tr_p70, spk) */
    size_t off_scores = 0;       /* [8] F32 internal scores buffer */
    size_t total_bytes = 0;
};

static bool build_fk_plan(int32_t c, int32_t h, int32_t w, FkPlan& p) {
    if (c <= 0 || c > kMaxChannels || h <= 0 || w <= 0 || h > kMaxLatDim || w > kMaxLatDim)
        return false;
    p = FkPlan{};
    p.c = c; p.h = h; p.w = w;
    p.h1 = std::max(1, h >> 1);
    p.w1 = std::max(1, w >> 1);
    p.h2 = std::max(1, p.h1 >> 1);
    p.w2 = std::max(1, p.w1 >> 1);
    size_t cur = 0u;
    auto push = [&](size_t nb, size_t& out) -> bool {
        if (nb > SIZE_MAX - kAlign256 || cur > SIZE_MAX - align256(nb)) return false;
        out = cur;
        cur += align256(nb);
        return true;
    };
    const size_t px0 = static_cast<size_t>(h) * static_cast<size_t>(w);
    const size_t px1 = static_cast<size_t>(p.h1) * static_cast<size_t>(p.w1);
    const size_t px2 = static_cast<size_t>(p.h2) * static_cast<size_t>(p.w2);
    if (!push(px0 * sizeof(float), p.off_y0)) return false;
    if (!push(px1 * sizeof(float), p.off_y1)) return false;
    if (!push(px2 * sizeof(float), p.off_y2)) return false;
    if (!push(px0 * sizeof(float), p.off_var3)) return false;
    if (!push(px0 * sizeof(float), p.off_tr)) return false;
    if (!push(px0 * sizeof(float), p.off_coh)) return false;
    if (!push(static_cast<size_t>(c) * sizeof(float), p.off_chan_spk)) return false;
    if (!push(static_cast<size_t>(kFkRedBlocks) * 24u * sizeof(float), p.off_red)) return false;
    if (!push(static_cast<size_t>(kFkRedBlocks) * static_cast<size_t>(2 * kFkHistBins) * sizeof(uint32_t),
              p.off_hist)) return false;
    if (!push(8u * sizeof(float), p.off_minmax)) return false;
    if (!push(FDIT_FK_DEV_SCORE_FLOATS * sizeof(float), p.off_scores)) return false;
    p.total_bytes = cur;
    return true;
}

static inline void sanitize_fk_cfg(const FditFkConfig* in_cfg, FditFkConfig& c) {
    fdit_fk_default_config(&c);
    if (!in_cfg) return;
    c = *in_cfg;
    auto pos_or = [](float v, float def, float hi) {
        return (std::isfinite(v) && v >= 0.0f) ? std::min(v, hi) : def;
    };
    c.w_spec             = pos_or(c.w_spec, 0.30f, 100.0f);
    c.w_firefly          = pos_or(c.w_firefly, 0.25f, 100.0f);
    c.w_struct           = pos_or(c.w_struct, 0.25f, 100.0f);
    c.w_dyn              = pos_or(c.w_dyn, 0.20f, 100.0f);
    c.w_ext_reward       = pos_or(c.w_ext_reward, 0.0f, 100.0f);
    c.spike_z_thr        = (std::isfinite(c.spike_z_thr) && c.spike_z_thr >= 0.5f)
                               ? std::min(c.spike_z_thr, 20.0f) : 4.5f;
    c.flat_var_weight    = pos_or(c.flat_var_weight, 1.0f, 100.0f);
    c.target_log_r01     = std::isfinite(c.target_log_r01) ? std::max(-8.0f, std::min(8.0f, c.target_log_r01)) : -0.35f;
    c.target_log_r12     = std::isfinite(c.target_log_r12) ? std::max(-8.0f, std::min(8.0f, c.target_log_r12)) : -0.35f;
    c.dyn_span_scale     = (std::isfinite(c.dyn_span_scale) && c.dyn_span_scale > 1e-3f)
                               ? std::min(c.dyn_span_scale, 100.0f) : 2.5f;
    c.lambda             = (std::isfinite(c.lambda) && c.lambda >= 0.0f)
                               ? std::min(c.lambda, 100.0f) : 2.0f;
    c.ess_threshold_frac = std::isfinite(c.ess_threshold_frac)
                               ? std::max(0.0f, std::min(1.01f, c.ess_threshold_frac)) : 0.70f;
    if (c.potential_mode != FDIT_FK_POTENTIAL_DIFF && c.potential_mode != FDIT_FK_POTENTIAL_MAX)
        c.potential_mode = FDIT_FK_POTENTIAL_INSTANT;
    if (c.resample_mode != FDIT_FK_RESAMPLE_ARGMAX && c.resample_mode != FDIT_FK_RESAMPLE_MULTINOMIAL)
        c.resample_mode = FDIT_FK_RESAMPLE_SYSTEMATIC;
}

template <bool kVelF32>
__global__ void fk_x0_hat_kernel(
    const float* z_t,
    const void* vel_raw,
    float sigma_t,
    float* out_x0,
    int64_t n)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const float* vf = kVelF32 ? static_cast<const float*>(vel_raw) : nullptr;
    const uint16_t* vb = kVelF32 ? nullptr : static_cast<const uint16_t*>(vel_raw);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float z = finite_or_zero(z_t[i]);
        const float v = kVelF32 ? finite_or_zero(vf[i]) : load_bf16_safe(vb + i);
        out_x0[i] = finite_or_zero(fmaf(-sigma_t, v, z));
    }
}

/* Kernel 1: Proxy luminance Y[H, W] = sum_c w_c * x0[c, y, x] (default w_c = 1 / sqrt(C)). */
__global__ void fk_proxy_lum_kernel(
    const float* __restrict__ x0, const float* __restrict__ lum_w,
    float* __restrict__ y0, int32_t C, int64_t hw, float inv_sqrt_c)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < hw; i += stride) {
        float acc = 0.0f;
        for (int32_t c = 0; c < C; ++c) {
            const float wc = lum_w ? finite_or_zero(lum_w[c]) : inv_sqrt_c;
            acc = fmaf(wc, finite_or_zero(x0[static_cast<int64_t>(c) * hw + i]), acc);
        }
        y0[i] = finite_or_zero(acc);
    }
}

/* Kernel 2: 1 block per channel -> exact (mu_c, sigma_c) + spike excess mean (0 atomicAdd!). */
__global__ void fk_chan_spike_kernel(
    const float* __restrict__ x0, float* __restrict__ chan_spk_out,
    int32_t C, int64_t hw, float spike_thr)
{
    const int32_t c = static_cast<int32_t>(blockIdx.x);
    if (c >= C) return;
    __shared__ float sm_s[8];
    __shared__ float sm_sq[8];
    __shared__ float s_mu;
    __shared__ float s_inv_sig;

    const float* cp = x0 + static_cast<int64_t>(c) * hw;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float s = 0.0f, sq = 0.0f;
    for (int64_t i = tid; i < hw; i += 256) {
        const float v = finite_or_zero(cp[i]);
        s += v;
        sq = fmaf(v, v, sq);
    }
    s = warp_sum_f32(s);
    sq = warp_sum_f32(sq);
    if (lane == 0) { sm_s[warp] = s; sm_sq[warp] = sq; }
    __syncthreads();
    if (tid == 0) {
        float ts = 0.0f, tsq = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { ts += sm_s[w]; tsq += sm_sq[w]; }
        const float inv_n = 1.0f / fmaxf(static_cast<float>(hw), 1.0f);
        const float mu = ts * inv_n;
        const float var = fmaxf(tsq * inv_n - mu * mu, 0.0f);
        s_mu = mu;
        s_inv_sig = (var > 1.0e-8f) ? rsqrtf(var) : 0.0f;
    }
    __syncthreads();

    const float mu = s_mu;
    const float inv_sig = s_inv_sig;
    float spk = 0.0f;
    if (inv_sig > 0.0f) {
        for (int64_t i = tid; i < hw; i += 256) {
            const float z = fabsf(finite_or_zero(cp[i]) - mu) * inv_sig;
            const float ex = fmaxf(0.0f, z - spike_thr);
            spk = fmaf(ex, ex, spk);
        }
    }
    spk = warp_sum_f32(spk);
    if (lane == 0) sm_s[warp] = spk;
    __syncthreads();
    if (tid == 0) {
        float tspk = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tspk += sm_s[w];
        chan_spk_out[c] = tspk / fmaxf(static_cast<float>(hw), 1.0f);
    }
}

/* Kernel 3: Per-pixel 3x3 local variance + Sobel structure tensor (trace & coherence). */
__global__ void fk_sobel_var_kernel(
    const float* __restrict__ y0,
    float* __restrict__ var3,
    float* __restrict__ tr_out,
    float* __restrict__ coh_out,
    int32_t w, int32_t h)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (x >= w || y >= h) return;

    auto at = [&](int32_t xx, int32_t yy) -> float {
        const int32_t cx = max(0, min(w - 1, xx));
        const int32_t cy = max(0, min(h - 1, yy));
        return y0[static_cast<int64_t>(cy) * w + cx];
    };
    const float p00 = at(x - 1, y - 1), p10 = at(x, y - 1), p20 = at(x + 1, y - 1);
    const float p01 = at(x - 1, y),     p11 = at(x, y),     p21 = at(x + 1, y);
    const float p02 = at(x - 1, y + 1), p12 = at(x, y + 1), p22 = at(x + 1, y + 1);

    const float mean = (p00 + p10 + p20 + p01 + p11 + p21 + p02 + p12 + p22) * (1.0f / 9.0f);
    const float sq = p00*p00 + p10*p10 + p20*p20 + p01*p01 + p11*p11 + p21*p21 + p02*p02 + p12*p12 + p22*p22;
    const int64_t idx = static_cast<int64_t>(y) * w + x;
    var3[idx] = fmaxf(sq * (1.0f / 9.0f) - mean * mean, 0.0f);

    /* 3x3 smoothed structure tensor from 2x2 neighborhood Sobel gradients */
    float jxx = 0.0f, jyy = 0.0f, jxy = 0.0f;
    #pragma unroll
    for (int dy = -1; dy <= 1; ++dy) {
        #pragma unroll
        for (int dx = -1; dx <= 1; ++dx) {
            const float gx = (at(x + dx + 1, y + dy - 1) + 2.0f * at(x + dx + 1, y + dy) + at(x + dx + 1, y + dy + 1))
                           - (at(x + dx - 1, y + dy - 1) + 2.0f * at(x + dx - 1, y + dy) + at(x + dx - 1, y + dy + 1));
            const float gy = (at(x + dx - 1, y + dy + 1) + 2.0f * at(x + dx, y + dy + 1) + at(x + dx + 1, y + dy + 1))
                           - (at(x + dx - 1, y + dy - 1) + 2.0f * at(x + dx, y + dy - 1) + at(x + dx + 1, y + dy - 1));
            const float s = 0.125f;
            const float sx = gx * s, sy = gy * s;
            jxx = fmaf(sx, sx, jxx);
            jyy = fmaf(sy, sy, jyy);
            jxy = fmaf(sx, sy, jxy);
        }
    }
    const float tr = jxx + jyy;
    const float diff = jxx - jyy;
    const float num = diff * diff + 4.0f * jxy * jxy;
    tr_out[idx] = tr * (1.0f / 9.0f);
    coh_out[idx] = (tr > 1.0e-7f) ? fminf(fmaxf(num / (tr * tr + 1.0e-12f), 0.0f), 1.0f) : 0.0f;
}

/* Kernel 4: 2x2 Haar downsample (y_src -> y_dst avg). */
__global__ void fk_haar_down_kernel(
    const float* __restrict__ src, float* __restrict__ dst,
    int32_t sw, int32_t sh, int32_t dw, int32_t dh)
{
    const int32_t dx = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t dy = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (dx >= dw || dy >= dh) return;
    const int32_t sx0 = min(sw - 1, dx * 2);
    const int32_t sy0 = min(sh - 1, dy * 2);
    const int32_t sx1 = min(sw - 1, sx0 + 1);
    const int32_t sy1 = min(sh - 1, sy0 + 1);
    const float a = src[static_cast<int64_t>(sy0) * sw + sx0];
    const float b = src[static_cast<int64_t>(sy0) * sw + sx1];
    const float c = src[static_cast<int64_t>(sy1) * sw + sx0];
    const float d = src[static_cast<int64_t>(sy1) * sw + sx1];
    dst[static_cast<int64_t>(dy) * dw + dx] = 0.25f * (a + b + c + d);
}

/* Kernel 5: Partial block reduction for (y_min, y_max, tr_max, E0, E1, E2, 4x4 grid edge sums [16]).
 * 24 slots per block: [0]=y_min [1]=y_max [2]=tr_max [3]=E0 [4]=E1 [5]=E2 [6]=cnt_e0 [7]=cnt_e1 [8..23]=grid16 */
__global__ void fk_reduce_pass1_kernel(
    const float* __restrict__ y0, int32_t w0, int32_t h0,
    const float* __restrict__ y1, int32_t w1, int32_t h1,
    const float* __restrict__ y2, int32_t w2, int32_t h2,
    const float* __restrict__ tr,
    float* __restrict__ red_out)
{
    __shared__ float sm[256];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int64_t hw0 = static_cast<int64_t>(w0) * h0;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * 256LL;

    float ymin = 1.0e30f, ymax = -1.0e30f, trmax = 0.0f;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256LL + tid; i < hw0; i += stride) {
        const float yv = y0[i];
        const float tv = tr[i];
        ymin = fminf(ymin, yv);
        ymax = fmaxf(ymax, yv);
        trmax = fmaxf(trmax, tv);
    }

    auto haar_energy = [&](const float* img, int32_t sw, int32_t sh) -> float {
        const int32_t nw = sw >> 1, nh = sh >> 1;
        const int64_t np = static_cast<int64_t>(nw) * nh;
        float e = 0.0f;
        for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256LL + tid; i < np; i += stride) {
            const int32_t dy = static_cast<int32_t>(i / nw);
            const int32_t dx = static_cast<int32_t>(i - static_cast<int64_t>(dy) * nw);
            const int64_t r0 = static_cast<int64_t>(dy * 2) * sw + dx * 2;
            const int64_t r1 = r0 + sw;
            const float a = img[r0], b = img[r0 + 1], c = img[r1], d = img[r1 + 1];
            const float lh = 0.25f * (a - b + c - d);
            const float hl = 0.25f * (a + b - c - d);
            const float hh = 0.25f * (a - b - c + d);
            e += lh * lh + hl * hl + hh * hh;
        }
        return e;
    };
    const float e0 = haar_energy(y0, w0, h0);
    const float e1 = haar_energy(y1, w1, h1);
    const float e2 = haar_energy(y2, w2, h2);

    /* Warp/block min/max/sum into red_out[blockIdx.x * 24 + ...] */
    ymin = warp_min_f32(ymin);
    ymax = warp_max_f32(ymax);
    trmax = warp_max_f32(trmax);
    if (lane == 0) { sm[warp] = ymin; sm[8 + warp] = ymax; sm[16 + warp] = trmax; }
    __syncthreads();
    if (tid == 0) {
        float mn = 1.0e30f, mx = -1.0e30f, tm = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            mn = fminf(mn, sm[w]);
            mx = fmaxf(mx, sm[8 + w]);
            tm = fmaxf(tm, sm[16 + w]);
        }
        float* ro = red_out + static_cast<size_t>(blockIdx.x) * 24u;
        ro[0] = mn; ro[1] = mx; ro[2] = tm;
    }
    __syncthreads();

    auto store_sum = [&](float val, int slot) {
        val = warp_sum_f32(val);
        if (lane == 0) sm[warp] = val;
        __syncthreads();
        if (tid == 0) {
            float ts = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) ts += sm[w];
            red_out[static_cast<size_t>(blockIdx.x) * 24u + slot] = ts;
        }
        __syncthreads();
    };
    store_sum(e0, 3);
    store_sum(e1, 4);
    store_sum(e2, 5);

    /* 4x4 spatial grid edge energy (sqrt(tr)) — zero local array, warp-shared merge! */
    __shared__ float sg[8][16];
    if (tid < 128) sg[tid >> 4][tid & 15] = 0.0f;
    __syncthreads();
    for (int64_t base_i = static_cast<int64_t>(blockIdx.x) * 256LL; base_i < hw0; base_i += stride) {
        const int64_t i = base_i + tid;
        int cell = -1;
        float mag = 0.0f;
        if (i < hw0) {
            const int32_t yy = static_cast<int32_t>(i / w0);
            const int32_t xx = static_cast<int32_t>(i - static_cast<int64_t>(yy) * w0);
            const int gx = min(3, (xx * 4) / w0);
            const int gy = min(3, (yy * 4) / h0);
            cell = gy * 4 + gx;
            mag = sqrtf(fmaxf(tr[i], 0.0f));
        }
        uint32_t active = __ballot_sync(0xFFFFFFFFu, cell >= 0);
        while (active != 0u) {
            const int leader = __ffs(static_cast<int>(active)) - 1;
            const int target = __shfl_sync(0xFFFFFFFFu, cell, leader);
            const uint32_t same = __ballot_sync(0xFFFFFFFFu, cell == target);
            const float contrib = (cell == target) ? mag : 0.0f;
            const float wsum = warp_sum_f32(contrib);
            if (lane == 0) sg[warp][target] += wsum;
            active &= ~same;
        }
    }
    __syncthreads();
    if (tid < 16) {
        float ts = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) ts += sg[w][tid];
        red_out[static_cast<size_t>(blockIdx.x) * 24u + 8 + tid] = ts;
    }
}

__global__ void fk_minmax_finalize_kernel(
    const float* __restrict__ red_in, const float* __restrict__ chan_spk,
    int32_t n_blk, int32_t C, float* __restrict__ minmax_out)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    float mn = 1.0e30f, mx = -1.0e30f, tm = 0.0f;
    for (int32_t b = 0; b < n_blk; ++b) {
        const float* r = red_in + static_cast<size_t>(b) * 24u;
        mn = fminf(mn, r[0]);
        mx = fmaxf(mx, r[1]);
        tm = fmaxf(tm, r[2]);
    }
    if (!(mn <= mx)) { mn = 0.0f; mx = 0.0f; }
    float spk = 0.0f;
    for (int32_t c = 0; c < C; ++c) spk += chan_spk[c];
    minmax_out[0] = mn;
    minmax_out[1] = mx;
    minmax_out[2] = fmaxf(tm, 0.0f);
    minmax_out[7] = spk / fmaxf(static_cast<float>(C), 1.0f);
}

/* Kernel 6: Zero-atomic warp-ballot 64-bin histograms of Y and tr! */
__global__ void fk_hist_part_kernel(
    const float* __restrict__ y0, const float* __restrict__ tr,
    const float* __restrict__ minmax, int64_t hw, uint32_t* __restrict__ hist_out)
{
    __shared__ uint32_t wh[8][2 * kFkHistBins];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (tid < 2 * kFkHistBins) {
        #pragma unroll
        for (int w = 0; w < 8; ++w) wh[w][tid] = 0u;
    }
    __syncthreads();

    const float ymin = minmax[0];
    const float yspan = fmaxf(minmax[1] - ymin, 1.0e-8f);
    const float inv_y = static_cast<float>(kFkHistBins) / yspan;
    const float trmax = fmaxf(minmax[2], 1.0e-8f);
    const float inv_t = static_cast<float>(kFkHistBins) / trmax;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * 256LL;

    for (int64_t base_i = static_cast<int64_t>(blockIdx.x) * 256LL; base_i < hw; base_i += stride) {
        const int64_t i = base_i + tid;
        int by = -1, bt = -1;
        if (i < hw) {
            const float ny = (y0[i] - ymin) * inv_y;
            const float nt = tr[i] * inv_t;
            by = max(0, min(kFkHistBins - 1, isfinite(ny) ? static_cast<int>(ny) : 0));
            bt = max(0, min(kFkHistBins - 1, isfinite(nt) ? static_cast<int>(nt) : 0));
        }
        uint32_t ay = __ballot_sync(0xFFFFFFFFu, by >= 0);
        while (ay != 0u) {
            const int l = __ffs(static_cast<int>(ay)) - 1;
            const int t = __shfl_sync(0xFFFFFFFFu, by, l);
            const uint32_t sm = __ballot_sync(0xFFFFFFFFu, by == t);
            if (lane == l) wh[warp][t] += static_cast<uint32_t>(__popc(sm));
            ay &= ~sm;
        }
        uint32_t at = __ballot_sync(0xFFFFFFFFu, bt >= 0);
        while (at != 0u) {
            const int l = __ffs(static_cast<int>(at)) - 1;
            const int t = __shfl_sync(0xFFFFFFFFu, bt, l);
            const uint32_t sm = __ballot_sync(0xFFFFFFFFu, bt == t);
            if (lane == l) wh[warp][kFkHistBins + t] += static_cast<uint32_t>(__popc(sm));
            at &= ~sm;
        }
    }
    __syncthreads();
    if (tid < 2 * kFkHistBins) {
        uint32_t s = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) s += wh[w][tid];
        hist_out[static_cast<size_t>(blockIdx.x) * static_cast<size_t>(2 * kFkHistBins) + tid] = s;
    }
}

__global__ void fk_quantiles_kernel(
    const uint32_t* __restrict__ hist_in, int32_t n_blk, int64_t hw, float* __restrict__ minmax)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    auto q_of = [&](int reg, float lo, float hi, float frac) -> float {
        if (!(hi > lo) || hw <= 0) return lo;
        const uint64_t tgt = static_cast<uint64_t>(fmaxf(0.0f, static_cast<float>(hw) * frac));
        uint64_t cum = 0u;
        const float bw = (hi - lo) / static_cast<float>(kFkHistBins);
        for (int b = 0; b < kFkHistBins; ++b) {
            uint32_t c = 0u;
            for (int32_t blk = 0; blk < n_blk; ++blk) {
                c += hist_in[static_cast<size_t>(blk) * (2 * kFkHistBins) + reg * kFkHistBins + b];
            }
            if (cum + c >= tgt) {
                const float f = (c > 0u) ? (static_cast<float>(tgt - cum) / static_cast<float>(c)) : 0.5f;
                return lo + (static_cast<float>(b) + f) * bw;
            }
            cum += c;
        }
        return hi;
    };
    const float ymin = minmax[0], ymax = minmax[1], trmax = minmax[2];
    minmax[3] = q_of(0, ymin, ymax, 0.05f); /* p05(Y) */
    minmax[4] = q_of(0, ymin, ymax, 0.20f); /* p20(Y) */
    minmax[5] = q_of(0, ymin, ymax, 0.95f); /* p95(Y) */
    minmax[6] = q_of(1, 0.0f, trmax, 0.70f);/* p70(tr) */
}

/* Kernel 7: Gather bottom-20% dark 3x3 variance + top-30% Sobel coherence (reuse red_out[0..3]). */
__global__ void fk_tail_means_part_kernel(
    const float* __restrict__ y0, const float* __restrict__ var3,
    const float* __restrict__ tr, const float* __restrict__ coh,
    const float* __restrict__ minmax, int64_t hw, float* __restrict__ red_out)
{
    __shared__ float sm[32];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float y_p20 = minmax[4];
    const float tr_p70 = minmax[6];
    const int64_t stride = static_cast<int64_t>(gridDim.x) * 256LL;

    float dsum = 0.0f, dcnt = 0.0f, csum = 0.0f, ccnt = 0.0f;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256LL + tid; i < hw; i += stride) {
        if (y0[i] <= y_p20) {
            dsum += var3[i];
            dcnt += 1.0f;
        }
        if (tr[i] >= tr_p70 && tr[i] > 1.0e-7f) {
            csum += coh[i];
            ccnt += 1.0f;
        }
    }
    dsum = warp_sum_f32(dsum); dcnt = warp_sum_f32(dcnt);
    csum = warp_sum_f32(csum); ccnt = warp_sum_f32(ccnt);
    if (lane == 0) {
        sm[warp] = dsum; sm[8 + warp] = dcnt;
        sm[16 + warp] = csum; sm[24 + warp] = ccnt;
    }
    __syncthreads();
    if (tid == 0) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            s0 += sm[w]; s1 += sm[8 + w]; s2 += sm[16 + w]; s3 += sm[24 + w];
        }
        float* ro = red_out + static_cast<size_t>(blockIdx.x) * 24u;
        ro[0] = s0; ro[1] = s1; ro[2] = s2; ro[6] = s3;
    }
}

__global__ void fk_scores_finalize_kernel(
    const float* __restrict__ red_in, const float* __restrict__ minmax,
    int32_t n_blk, int32_t w0, int32_t h0, int32_t w1, int32_t h1, int32_t w2, int32_t h2,
    FditFkConfig cfg, float* __restrict__ scores_out)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    float dsum = 0.0f, dcnt = 0.0f, csum = 0.0f, ccnt = 0.0f;
    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f;
    float gsum = 0.0f;
    for (int32_t b = 0; b < n_blk; ++b) {
        const float* r = red_in + static_cast<size_t>(b) * 24u;
        dsum += r[0]; dcnt += r[1]; csum += r[2]; ccnt += r[6];
        e0 += r[3]; e1 += r[4]; e2 += r[5];
    }
    const float n0 = fmaxf(static_cast<float>((w0 >> 1) * (h0 >> 1)), 1.0f);
    const float n1 = fmaxf(static_cast<float>((w1 >> 1) * (h1 >> 1)), 1.0f);
    const float n2 = fmaxf(static_cast<float>((w2 >> 1) * (h2 >> 1)), 1.0f);
    const float m0 = e0 / n0;
    const float m1 = e1 / n1;
    const float m2 = e2 / n2;

    /* 1. P_spec: 3-level Haar 1/f^beta log-slope balance */
    const float eps = 1.0e-6f;
    float p_spec = 0.0f;
    if ((w0 >= 2 && h0 >= 2) && (w1 >= 2 && h1 >= 2)) {
        const float r01 = logf((m0 + eps) / (m1 + eps));
        const float d01 = r01 - cfg.target_log_r01;
        p_spec -= 0.5f * d01 * d01;
        if (w2 >= 2 && h2 >= 2) {
            const float r12 = logf((m1 + eps) / (m2 + eps));
            const float d12 = r12 - cfg.target_log_r12;
            p_spec -= 0.5f * d12 * d12;
        }
        p_spec += 0.25f * (m1 / (m0 + m1 + m2 + eps));
    }

    /* 2. P_firefly: negated channel outlier spike + bottom-20% dark/flat 3x3 variance */
    const float spk_mean = minmax[7];
    const float dark_var = (dcnt > 0.5f) ? (dsum / dcnt) : 0.0f;
    const float p_firefly = -(spk_mean + cfg.flat_var_weight * dark_var);

    /* 3. P_struct: top-30% Sobel structure-tensor coherence in [0, 1] */
    const float p_struct = (ccnt > 0.5f) ? fminf(fmaxf(csum / ccnt, 0.0f), 1.0f) : 0.0f;

    /* 4. P_dyn: p05-p95 dynamic span + normalized 4x4 grid edge entropy */
    for (int cell = 0; cell < 16; ++cell) {
        for (int32_t b = 0; b < n_blk; ++b) {
            gsum += red_in[static_cast<size_t>(b) * 24u + 8 + cell];
        }
    }
    float ent = 0.0f;
    if (gsum > 1.0e-7f) {
        const float inv_g = 1.0f / gsum;
        for (int cell = 0; cell < 16; ++cell) {
            float cv = 0.0f;
            for (int32_t b = 0; b < n_blk; ++b) {
                cv += red_in[static_cast<size_t>(b) * 24u + 8 + cell];
            }
            const float p = cv * inv_g;
            if (p > 1.0e-12f) ent -= p * logf(p);
        }
        ent *= (1.0f / logf(16.0f));
        ent = fminf(fmaxf(ent, 0.0f), 1.0f);
    }
    const float dyn_span = fmaxf(minmax[5] - minmax[3], 0.0f);
    const float span_score = tanhf(dyn_span / fmaxf(cfg.dyn_span_scale, 1.0e-3f));
    const float p_dyn = 0.5f * span_score + 0.5f * ent;

    const float raw_w = cfg.w_spec * p_spec + cfg.w_firefly * p_firefly
                      + cfg.w_struct * p_struct + cfg.w_dyn * p_dyn;

    scores_out[0] = finite_or_zero(p_spec);
    scores_out[1] = finite_or_zero(p_firefly);
    scores_out[2] = finite_or_zero(p_struct);
    scores_out[3] = finite_or_zero(p_dyn);
    scores_out[4] = finite_or_zero(raw_w);
    scores_out[5] = finite_or_zero(spk_mean);
    scores_out[6] = finite_or_zero(dyn_span);
    scores_out[7] = finite_or_zero(ent);
}

static inline uint64_t splitmix64_next(uint64_t& state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31u);
}

static inline double u64_to_unit_f64(uint64_t x) {
    return static_cast<double>(x >> 11u) * (1.0 / 9007199254740992.0); /* [0, 1) */
}

/* ============================================================================
 * 2. P1 FluxSpace Orthogonalized Concept Subspace Steering
 * ============================================================================ */

/* 1 block (256 threads) per token: fused norm + optional geodesic projection + norm-preserving BF16 write!
 * Zero runtime-indexed local arrays -> STACK:0 LOCAL:0 across sm_80/86/89/120! */
__global__ void fluxspace_steer_bf16_kernel(
    const uint16_t* x_in,
    uint16_t* x_out,
    const float* __restrict__ axes,
    AlphaVec16 alphas,
    const uint8_t* __restrict__ content_mask,
    int32_t seq_len, int32_t dim, int32_t num_axes,
    int32_t start_tok, int32_t end_tok,
    int32_t preserve_norm, int32_t ortho_project)
{
    const int32_t t = static_cast<int32_t>(blockIdx.x);
    if (t >= seq_len) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int64_t row_off = static_cast<int64_t>(t) * static_cast<int64_t>(dim);
    const uint16_t* src = x_in + row_off;
    uint16_t* dst = x_out + row_off;

    const bool active = (t >= start_tok && t < end_tok) &&
                        (content_mask == nullptr || content_mask[t] != 0u);
    if (!active) {
        /* Strict 0-ULP bit-exact copy for special/padding tokens (<|im_start|>, <|im_end|>, etc.)! */
        if (dst != src) {
            for (int32_t d = tid; d < dim; d += 256) dst[d] = src[d];
        }
        return;
    }

    __shared__ float s_alpha[FDIT_FLUXSPACE_MAX_AXES];
    __shared__ float s_dot[FDIT_FLUXSPACE_MAX_AXES];
    __shared__ float sm[8];
    __shared__ float s_xnorm;
    __shared__ float s_scale;

    if (tid == 0) {
        s_alpha[0]  = alphas.v[0];  s_alpha[1]  = alphas.v[1];
        s_alpha[2]  = alphas.v[2];  s_alpha[3]  = alphas.v[3];
        s_alpha[4]  = alphas.v[4];  s_alpha[5]  = alphas.v[5];
        s_alpha[6]  = alphas.v[6];  s_alpha[7]  = alphas.v[7];
        s_alpha[8]  = alphas.v[8];  s_alpha[9]  = alphas.v[9];
        s_alpha[10] = alphas.v[10]; s_alpha[11] = alphas.v[11];
        s_alpha[12] = alphas.v[12]; s_alpha[13] = alphas.v[13];
        s_alpha[14] = alphas.v[14]; s_alpha[15] = alphas.v[15];
    }
    if (tid < FDIT_FLUXSPACE_MAX_AXES) s_dot[tid] = 0.0f;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    /* Pass 1: ||x||_2 */
    float xsq = 0.0f;
    for (int32_t d = tid; d < dim; d += 256) {
        const float xv = load_bf16_safe(src + d);
        xsq = fmaf(xv, xv, xsq);
    }
    xsq = warp_sum_f32(xsq);
    if (lane == 0) sm[warp] = xsq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += sm[w];
        s_xnorm = sqrtf(fmaxf(tot, 0.0f));
    }
    __syncthreads();

    const float xnorm = s_xnorm;
    if (!isfinite(xnorm) || !(xnorm > kEpsTiny)) {
        if (dst != src) {
            for (int32_t d = tid; d < dim; d += 256) dst[d] = src[d];
        }
        return;
    }

    /* Optional tangent projection dots: (x_hat . u_j) -> x stays on pure geodesic subspace! */
    float radial_corr = 0.0f;
    if (ortho_project != 0) {
        const float inv_x = 1.0f / xnorm;
        for (int32_t j = 0; j < num_axes; ++j) {
            const float aj = s_alpha[j];
            if (aj == 0.0f) continue;
            const float* uj = axes + static_cast<int64_t>(j) * dim;
            float dp = 0.0f;
            for (int32_t d = tid; d < dim; d += 256) {
                dp = fmaf(load_bf16_safe(src + d), finite_or_zero(uj[d]), dp);
            }
            dp = warp_sum_f32(dp);
            if (lane == 0) sm[warp] = dp;
            __syncthreads();
            if (tid == 0) {
                float tot = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) tot += sm[w];
                s_dot[j] = finite_or_zero(tot * inv_x);
            }
            __syncthreads();
        }
        for (int32_t j = 0; j < num_axes; ++j) {
            const float aj = s_alpha[j];
            if (aj != 0.0f) radial_corr = fmaf(aj, s_dot[j], radial_corr);
        }
    }

    /* Pass 2 (only if preserve_norm != 0): compute ||y||_2 for exact L2 norm preservation! */
    const float x_coeff = 1.0f - radial_corr;
    if (preserve_norm != 0) {
        float ysq = 0.0f;
        for (int32_t d = tid; d < dim; d += 256) {
            float delta = 0.0f;
            for (int32_t j = 0; j < num_axes; ++j) {
                const float aj = s_alpha[j];
                if (aj != 0.0f) {
                    delta = fmaf(aj, finite_or_zero(axes[static_cast<int64_t>(j) * dim + d]), delta);
                }
            }
            const float yv = fmaf(xnorm, delta, x_coeff * load_bf16_safe(src + d));
            ysq = fmaf(yv, yv, ysq);
        }
        ysq = warp_sum_f32(ysq);
        if (lane == 0) sm[warp] = ysq;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += sm[w];
            const float yn = sqrtf(fmaxf(tot, 0.0f));
            s_scale = (yn > kEpsTiny) ? (xnorm / yn) : 1.0f;
        }
        __syncthreads();
    } else if (tid == 0) {
        s_scale = 1.0f;
    }
    __syncthreads();

    /* Pass 3: Write steered BF16 (safe in-place: each thread reads/writes only its own d!). */
    const float sc = s_scale;
    for (int32_t d = tid; d < dim; d += 256) {
        float delta = 0.0f;
        for (int32_t j = 0; j < num_axes; ++j) {
            const float aj = s_alpha[j];
            if (aj != 0.0f) {
                delta = fmaf(aj, finite_or_zero(axes[static_cast<int64_t>(j) * dim + d]), delta);
            }
        }
        const float yv = fmaf(xnorm, delta, x_coeff * load_bf16_safe(src + d)) * sc;
        dst[d] = store_bf16_safe(yv);
    }
}

/* ============================================================================
 * 3. P4 ConceptAttention Standalone Zero-Mask Kernels
 * ============================================================================ */

/* 1 warp (32 lanes) per image token; 4 warps/block -> zero local array, STACK:0 LOCAL:0! */
__global__ void concept_score_accum_bf16_kernel(
    const uint16_t* __restrict__ img_out,
    const uint16_t* __restrict__ concept_out,
    float* __restrict__ accum,
    int32_t n_img, int32_t C, int32_t dim,
    float inv_tau, float step_weight, int32_t cosine_sim, int32_t reset_accum)
{
    __shared__ float s_sc[4][FDIT_CONCEPT_MAX_CONCEPTS];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int32_t tok = static_cast<int32_t>(blockIdx.x) * 4 + warp;
    if (tok >= n_img) return;

    const uint16_t* ip = img_out + static_cast<int64_t>(tok) * dim;
    float inv_inorm = 1.0f;
    if (cosine_sim != 0) {
        float isq = 0.0f;
        for (int32_t d = lane; d < dim; d += 32) {
            const float v = load_bf16_safe(ip + d);
            isq = fmaf(v, v, isq);
        }
        isq = warp_sum_f32(isq);
        isq = __shfl_sync(0xFFFFFFFFu, isq, 0);
        inv_inorm = (isq > 1.0e-12f) ? rsqrtf(isq) : 0.0f;
    } else {
        inv_inorm = rsqrtf(fmaxf(static_cast<float>(dim), 1.0f));
    }

    for (int32_t c = 0; c < C; ++c) {
        const uint16_t* cp = concept_out + static_cast<int64_t>(c) * dim;
        float dp = 0.0f, csq = 0.0f;
        for (int32_t d = lane; d < dim; d += 32) {
            const float iv = load_bf16_safe(ip + d);
            const float cv = load_bf16_safe(cp + d);
            dp = fmaf(iv, cv, dp);
            if (cosine_sim != 0) csq = fmaf(cv, cv, csq);
        }
        dp = warp_sum_f32(dp);
        if (cosine_sim != 0) csq = warp_sum_f32(csq);
        if (lane == 0) {
            const float inv_c = (cosine_sim != 0) ? ((csq > 1.0e-12f) ? rsqrtf(csq) : 0.0f) : 1.0f;
            const float sim = dp * inv_inorm * inv_c;
            s_sc[warp][c] = finite_or_zero(sim * inv_tau);
        }
    }
    __syncwarp();

    if (lane == 0) {
        float mx = s_sc[warp][0];
        for (int32_t c = 1; c < C; ++c) mx = fmaxf(mx, s_sc[warp][c]);
        float denom = 0.0f;
        for (int32_t c = 0; c < C; ++c) {
            const float e = __expf(fmaxf(s_sc[warp][c] - mx, -80.0f));
            s_sc[warp][c] = e;
            denom += e;
        }
        const float inv_d = (denom > 1.0e-12f) ? (1.0f / denom) : (1.0f / static_cast<float>(C));
        for (int32_t c = 0; c < C; ++c) {
            const int64_t aidx = static_cast<int64_t>(c) * n_img + tok;
            const float p = s_sc[warp][c] * inv_d * step_weight;
            accum[aidx] = (reset_accum != 0) ? p : (finite_or_zero(accum[aidx]) + p);
        }
    }
}

/* Wave 2-D internal kernels (invoked via hidden namespace fdit_detail wrappers — 0 extra T exports). */
struct ConceptSpanVec16 {
    int32_t s[FDIT_CONCEPT_MAX_CONCEPTS];
    int32_t e[FDIT_CONCEPT_MAX_CONCEPTS];
};

/* Mean-pool BF16 token spans [s[c], e[c]) -> [C, dim] BF16 (1 CTA/concept, STACK:0 LOCAL:0!). */
__global__ void concept_pool_spans_bf16_kernel(
    const uint16_t* __restrict__ tok_bf16,
    ConceptSpanVec16 spans,
    uint16_t* __restrict__ out_pooled_bf16,
    int32_t n_tok,
    int32_t C,
    int32_t dim)
{
    const int32_t c = static_cast<int32_t>(blockIdx.x);
    if (c >= C) return;
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ int32_t s_lo;
    __shared__ int32_t s_hi;
    if (tid == 0) {
        int32_t lo = 0, hi = 0;
        switch (c) {
            case 0:  lo = spans.s[0];  hi = spans.e[0];  break;
            case 1:  lo = spans.s[1];  hi = spans.e[1];  break;
            case 2:  lo = spans.s[2];  hi = spans.e[2];  break;
            case 3:  lo = spans.s[3];  hi = spans.e[3];  break;
            case 4:  lo = spans.s[4];  hi = spans.e[4];  break;
            case 5:  lo = spans.s[5];  hi = spans.e[5];  break;
            case 6:  lo = spans.s[6];  hi = spans.e[6];  break;
            case 7:  lo = spans.s[7];  hi = spans.e[7];  break;
            case 8:  lo = spans.s[8];  hi = spans.e[8];  break;
            case 9:  lo = spans.s[9];  hi = spans.e[9];  break;
            case 10: lo = spans.s[10]; hi = spans.e[10]; break;
            case 11: lo = spans.s[11]; hi = spans.e[11]; break;
            case 12: lo = spans.s[12]; hi = spans.e[12]; break;
            case 13: lo = spans.s[13]; hi = spans.e[13]; break;
            case 14: lo = spans.s[14]; hi = spans.e[14]; break;
            default: lo = spans.s[15]; hi = spans.e[15]; break;
        }
        if (lo < 0) lo = 0;
        if (hi > n_tok) hi = n_tok;
        s_lo = lo;
        s_hi = hi;
    }
    __syncthreads();
    const int32_t lo = s_lo;
    const int32_t hi = s_hi;
    const int32_t cnt = hi - lo;
    const float inv_cnt = (cnt > 0) ? (1.0f / static_cast<float>(cnt)) : 0.0f;
    uint16_t* dst = out_pooled_bf16 + static_cast<int64_t>(c) * dim;
    for (int32_t d = tid; d < dim; d += 256) {
        float acc = 0.0f;
        for (int32_t t = lo; t < hi; ++t) {
            acc += load_bf16_safe(tok_bf16 + static_cast<int64_t>(t) * dim + d);
        }
        dst[d] = store_bf16_safe(acc * inv_cnt);
    }
}

/* Detached concept read-only online FlashAttention (Helbling 2025):
 *   Q_c[u, h] attends to K_img/V_img[0..n_img, h] + its own concept span K_c/V_c[sp_s..sp_e, h].
 *   Image stream is 100% untouched (zero prompt/image pollution).
 *   4 warps (128 threads) per (concept_tok, head), head_dim=128, 4 scalar regs/lane -> STACK:0 LOCAL:0! */
__global__ void concept_cross_attn_bf16_kernel(
    const uint16_t* __restrict__ qkv_c,
    const uint16_t* __restrict__ qkv_img,
    const uint16_t* __restrict__ tok_spans_u16,
    uint16_t* __restrict__ out_c,
    int32_t n_ctok,
    int32_t n_img,
    int32_t num_heads)
{
    const int32_t u = static_cast<int32_t>(blockIdx.x);
    const int32_t head = static_cast<int32_t>(blockIdx.y);
    if (u >= n_ctok || head >= num_heads) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = lane * 4;
    const int64_t H = static_cast<int64_t>(num_heads) * 128LL;
    const int64_t stride3 = H * 3LL;
    const int64_t h_off = static_cast<int64_t>(head) * 128LL + d0;
    constexpr float kInvSqrt128 = 0.08838834764831845f;

    const uint16_t* qp = qkv_c + static_cast<int64_t>(u) * stride3 + h_off;
    const float q0 = load_bf16_safe(qp + 0) * kInvSqrt128;
    const float q1 = load_bf16_safe(qp + 1) * kInvSqrt128;
    const float q2 = load_bf16_safe(qp + 2) * kInvSqrt128;
    const float q3 = load_bf16_safe(qp + 3) * kInvSqrt128;

    float m = -1.0e30f;
    float l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    auto step_kv = [&](const uint16_t* kp, const uint16_t* vp) {
        const float k0 = load_bf16_safe(kp + 0);
        const float k1 = load_bf16_safe(kp + 1);
        const float k2 = load_bf16_safe(kp + 2);
        const float k3 = load_bf16_safe(kp + 3);
        float dot = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
        dot = warp_sum_f32(dot);
        dot = __shfl_sync(0xFFFFFFFFu, dot, 0);
        if (!isfinite(dot)) return;
        const float m_new = fmaxf(m, dot);
        const float alpha = (l_sum > 0.0f) ? __expf(fmaxf(m - m_new, -80.0f)) : 0.0f;
        const float beta = __expf(fmaxf(dot - m_new, -80.0f));
        const float v0 = load_bf16_safe(vp + 0);
        const float v1 = load_bf16_safe(vp + 1);
        const float v2 = load_bf16_safe(vp + 2);
        const float v3 = load_bf16_safe(vp + 3);
        a0 = fmaf(a0, alpha, beta * v0);
        a1 = fmaf(a1, alpha, beta * v1);
        a2 = fmaf(a2, alpha, beta * v2);
        a3 = fmaf(a3, alpha, beta * v3);
        l_sum = fmaf(l_sum, alpha, beta);
        m = m_new;
    };

    for (int32_t k = warp; k < n_img; k += 4) {
        const uint16_t* row = qkv_img + static_cast<int64_t>(k) * stride3 + h_off;
        step_kv(row + H, row + 2LL * H);
    }

    const uint16_t packed_sp = tok_spans_u16 ? tok_spans_u16[u] : static_cast<uint16_t>((u & 0xFF) | (((u + 1) & 0xFF) << 8));
    int32_t sp_s = static_cast<int32_t>(packed_sp & 0xFFu);
    int32_t sp_e = static_cast<int32_t>((packed_sp >> 8) & 0xFFu);
    if (sp_s < 0) sp_s = 0;
    if (sp_e > n_ctok) sp_e = n_ctok;
    for (int32_t k = sp_s + warp; k < sp_e; k += 4) {
        const uint16_t* row = qkv_c + static_cast<int64_t>(k) * stride3 + h_off;
        step_kv(row + H, row + 2LL * H);
    }

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_o[4][128];
    if (lane == 0) {
        sm_m[warp] = (l_sum > 0.0f) ? m : -1.0e30f;
        sm_l[warp] = l_sum;
    }
    sm_o[warp][d0 + 0] = a0;
    sm_o[warp][d0 + 1] = a1;
    sm_o[warp][d0 + 2] = a2;
    sm_o[warp][d0 + 3] = a3;
    __syncthreads();

    if (warp == 0) {
        const float mg = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
        float ltot = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float lw = sm_l[w];
            if (lw > 0.0f) {
                const float wt = __expf(fmaxf(sm_m[w] - mg, -80.0f));
                ltot = fmaf(lw, wt, ltot);
                o0 = fmaf(sm_o[w][d0 + 0], wt, o0);
                o1 = fmaf(sm_o[w][d0 + 1], wt, o1);
                o2 = fmaf(sm_o[w][d0 + 2], wt, o2);
                o3 = fmaf(sm_o[w][d0 + 3], wt, o3);
            }
        }
        const float inv_l = (ltot > 1.0e-12f && isfinite(ltot)) ? (1.0f / ltot) : 0.0f;
        uint16_t* dp = out_c + static_cast<int64_t>(u) * H + h_off;
        dp[0] = store_bf16_safe(o0 * inv_l);
        dp[1] = store_bf16_safe(o1 * inv_l);
        dp[2] = store_bf16_safe(o2 * inv_l);
        dp[3] = store_bf16_safe(o3 * inv_l);
    }
}

__global__ void concept_norm_scale_f32_kernel(
    const float* __restrict__ accum,
    float* __restrict__ out,
    int64_t total,
    float scale)
{
    const float sc = (isfinite(scale) && scale >= 0.0f) ? scale : 0.0f;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride) {
        out[i] = finite_or_zero(finite_or_zero(accum[i]) * sc);
    }
}

__global__ void concept_norm_minmax_f32_kernel(
    const float* __restrict__ accum,
    float* __restrict__ out,
    int32_t C,
    int32_t n_img,
    float inv_weight)
{
    const int32_t c = static_cast<int32_t>(blockIdx.x);
    if (c >= C) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float iw = (isfinite(inv_weight) && inv_weight >= 0.0f) ? inv_weight : 0.0f;
    const float* src = accum + static_cast<int64_t>(c) * n_img;
    float* dst = out + static_cast<int64_t>(c) * n_img;

    float lo = 3.402823466e+38f;
    float hi = -3.402823466e+38f;
    for (int32_t i = tid; i < n_img; i += 256) {
        const float v = finite_or_zero(src[i]) * iw;
        lo = fminf(lo, v);
        hi = fmaxf(hi, v);
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        lo = fminf(lo, __shfl_down_sync(0xFFFFFFFFu, lo, mask));
        hi = fmaxf(hi, __shfl_down_sync(0xFFFFFFFFu, hi, mask));
    }
    __shared__ float sm_lo[8];
    __shared__ float sm_hi[8];
    __shared__ float s_min, s_inv;
    if (lane == 0) {
        sm_lo[warp] = lo;
        sm_hi[warp] = hi;
    }
    __syncthreads();
    if (tid == 0) {
        float glo = sm_lo[0], ghi = sm_hi[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            glo = fminf(glo, sm_lo[w]);
            ghi = fmaxf(ghi, sm_hi[w]);
        }
        const float span = ghi - glo;
        s_min = isfinite(glo) ? glo : 0.0f;
        s_inv = (isfinite(span) && span > 1.0e-12f) ? (1.0f / span) : 0.0f;
    }
    __syncthreads();
    const float b_min = s_min;
    const float b_inv = s_inv;
    for (int32_t i = tid; i < n_img; i += 256) {
        const float v = finite_or_zero(src[i]) * iw;
        dst[i] = (b_inv > 0.0f) ? fminf(1.0f, fmaxf(0.0f, (v - b_min) * b_inv)) : 0.0f;
    }
}

/* Guided Filter scratch layout (8 full-res F32 planes): I, p, mean_I, mean_p, corr_II, corr_Ip, tmp, a/b */
struct GuidedPlan {
    int32_t w = 0, h = 0;
    size_t off_I = 0, off_p = 0, off_mI = 0, off_mp = 0;
    size_t off_mII = 0, off_mIp = 0, off_a = 0, off_b = 0, off_tmp = 0;
    size_t total_bytes = 0;
};

static bool build_guided_plan(int32_t w, int32_t h, GuidedPlan& gp) {
    if (w <= 0 || h <= 0 || w > kMaxImgDim || h > kMaxImgDim) return false;
    size_t px = 0u, pb = 0u;
    if (!safe_mul_size(static_cast<size_t>(w), static_cast<size_t>(h), px) ||
        !safe_mul_size(px, sizeof(float), pb)) return false;
    gp = GuidedPlan{};
    gp.w = w; gp.h = h;
    size_t cur = 0u;
    auto push = [&](size_t& out) -> bool {
        if (pb > SIZE_MAX - kAlign256 || cur > SIZE_MAX - align256(pb)) return false;
        out = cur;
        cur += align256(pb);
        return true;
    };
    if (!push(gp.off_I) || !push(gp.off_p) || !push(gp.off_mI) || !push(gp.off_mp) ||
        !push(gp.off_mII) || !push(gp.off_mIp) || !push(gp.off_a) || !push(gp.off_b) || !push(gp.off_tmp))
        return false;
    gp.total_bytes = cur;
    return true;
}

__global__ void guided_prep_Ip_kernel(
    const float* __restrict__ low_m, int32_t lw, int32_t lh,
    const float* __restrict__ rgb, int32_t ow, int32_t oh,
    float* __restrict__ I_out, float* __restrict__ p_out,
    float* __restrict__ II_out, float* __restrict__ Ip_out)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (x >= ow || y >= oh) return;
    const int64_t idx = static_cast<int64_t>(y) * ow + x;
    const int64_t o = idx * 3LL;
    const float lum = finite_or_zero(0.2126f * finite_or_zero(rgb[o])
                                   + 0.7152f * finite_or_zero(rgb[o + 1])
                                   + 0.0722f * finite_or_zero(rgb[o + 2]));

    /* Sub-pixel bilinear upsample (align_corners=false) */
    const float fx = (static_cast<float>(x) + 0.5f) * (static_cast<float>(lw) / static_cast<float>(ow)) - 0.5f;
    const float fy = (static_cast<float>(y) + 0.5f) * (static_cast<float>(lh) / static_cast<float>(oh)) - 0.5f;
    const int32_t x0 = static_cast<int32_t>(floorf(fx));
    const int32_t y0 = static_cast<int32_t>(floorf(fy));
    const float tx = fx - static_cast<float>(x0);
    const float ty = fy - static_cast<float>(y0);
    const int32_t ix0 = max(0, min(lw - 1, x0));
    const int32_t ix1 = max(0, min(lw - 1, x0 + 1));
    const int32_t iy0 = max(0, min(lh - 1, y0));
    const int32_t iy1 = max(0, min(lh - 1, y0 + 1));
    const float m00 = clamp01_safe(low_m[static_cast<int64_t>(iy0) * lw + ix0]);
    const float m10 = clamp01_safe(low_m[static_cast<int64_t>(iy0) * lw + ix1]);
    const float m01 = clamp01_safe(low_m[static_cast<int64_t>(iy1) * lw + ix0]);
    const float m11 = clamp01_safe(low_m[static_cast<int64_t>(iy1) * lw + ix1]);
    const float p = (1.0f - ty) * ((1.0f - tx) * m00 + tx * m10)
                  +         ty  * ((1.0f - tx) * m01 + tx * m11);

    I_out[idx] = lum;
    p_out[idx] = p;
    II_out[idx] = lum * lum;
    Ip_out[idx] = lum * p;
}

template <bool kVert>
__global__ void guided_box_sep_kernel(
    const float* __restrict__ in_f, float* __restrict__ out_f,
    int32_t w, int32_t h, int32_t rad)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (x >= w || y >= h) return;
    float s = 0.0f;
    if (!kVert) {
        const int32_t lo = max(0, x - rad);
        const int32_t hi = min(w - 1, x + rad);
        const int64_t row = static_cast<int64_t>(y) * w;
        for (int32_t xx = lo; xx <= hi; ++xx) s += in_f[row + xx];
        out_f[row + x] = s / static_cast<float>(hi - lo + 1);
    } else {
        const int32_t lo = max(0, y - rad);
        const int32_t hi = min(h - 1, y + rad);
        for (int32_t yy = lo; yy <= hi; ++yy) s += in_f[static_cast<int64_t>(yy) * w + x];
        out_f[static_cast<int64_t>(y) * w + x] = s / static_cast<float>(hi - lo + 1);
    }
}

__global__ void guided_ab_kernel(
    const float* __restrict__ mI, const float* __restrict__ mp,
    const float* __restrict__ mII, const float* __restrict__ mIp,
    float* __restrict__ a_out, float* __restrict__ b_out,
    int64_t n_px, float eps)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_px; i += stride) {
        const float mi = mI[i], m_p = mp[i];
        const float var_i = fmaxf(mII[i] - mi * mi, 0.0f);
        const float cov_ip = mIp[i] - mi * m_p;
        const float a = cov_ip / (var_i + eps);
        a_out[i] = finite_or_zero(a);
        b_out[i] = finite_or_zero(m_p - a * mi);
    }
}

__global__ void guided_apply_kernel(
    const float* __restrict__ ma, const float* __restrict__ mb,
    const float* __restrict__ I_in, float* __restrict__ out_m, int64_t n_px)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_px; i += stride) {
        out_m[i] = clamp01_safe(fmaf(ma[i], I_in[i], mb[i]));
    }
}

__global__ void concept_fuse_face_masks_kernel(
    const float* face_skin,
    const float* face_eyes,
    const float* concept_face,
    const float* concept_hair_eyes,
    float* out_skin,
    float* out_eyes_hair,
    int64_t n_px, float cw)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_px; i += stride) {
        const float fs = face_skin         ? clamp01_safe(face_skin[i])         : 0.0f;
        const float fe = face_eyes         ? clamp01_safe(face_eyes[i])         : 0.0f;
        const float cf = concept_face      ? clamp01_safe(concept_face[i])      : 0.0f;
        const float ch = concept_hair_eyes ? clamp01_safe(concept_hair_eyes[i]) : 0.0f;
        if (out_skin)      out_skin[i]      = clamp01_safe(fmaxf(fs, cw * cf * (1.0f - fe)));
        if (out_eyes_hair) out_eyes_hair[i] = clamp01_safe(fmaxf(fe, ch));
    }
}

} /* anonymous namespace */

extern "C" {

FDIT_API void fdit_fk_default_config(FditFkConfig* out_cfg) {
    if (!out_cfg) return;
    memset(out_cfg, 0, sizeof(*out_cfg));
    out_cfg->w_spec             = 0.30f;
    out_cfg->w_firefly          = 0.25f;
    out_cfg->w_struct           = 0.25f;
    out_cfg->w_dyn              = 0.20f;
    out_cfg->w_ext_reward       = 0.00f;
    out_cfg->spike_z_thr        = 4.50f;
    out_cfg->flat_var_weight    = 1.00f;
    out_cfg->target_log_r01     = -0.35f;
    out_cfg->target_log_r12     = -0.35f;
    out_cfg->dyn_span_scale     = 2.50f;
    out_cfg->lambda             = 2.00f;
    out_cfg->ess_threshold_frac = 0.70f;
    out_cfg->potential_mode     = FDIT_FK_POTENTIAL_INSTANT;
    out_cfg->resample_mode      = FDIT_FK_RESAMPLE_SYSTEMATIC;
}

FDIT_API size_t fdit_fk_scratch_bytes(int32_t channels, int32_t lat_h, int32_t lat_w) {
    FkPlan p;
    if (!build_fk_plan(channels, lat_h, lat_w, p)) return 0u;
    return p.total_bytes;
}

FDIT_API int32_t fdit_fk_x0_hat_f32(
    const float* z_t_f32,
    const void* vel_ptr,
    int32_t vel_is_f32,
    float sigma_t,
    float* out_x0_f32,
    int64_t n,
    cudaStream_t stream)
{
    if (!z_t_f32 || !vel_ptr || !out_x0_f32) return -1;
    if (n <= 0 || !std::isfinite(sigma_t)) return -2;
    if (!is_aligned(z_t_f32, 4u) || !is_aligned(out_x0_f32, 4u)) return -2;
    if (!is_aligned(vel_ptr, vel_is_f32 ? 4u : 2u)) return -2;
    size_t fb = 0u, vb = 0u;
    if (!safe_mul_size(static_cast<size_t>(n), sizeof(float), fb) ||
        !safe_mul_size(static_cast<size_t>(n), vel_is_f32 ? 4u : 2u, vb)) return -2;
    if (out_x0_f32 != z_t_f32 && ptr_ranges_overlap(out_x0_f32, fb, z_t_f32, fb)) return -2;
    if (ptr_ranges_overlap(out_x0_f32, fb, vel_ptr, vb) &&
        !(vel_is_f32 && static_cast<const void*>(out_x0_f32) == vel_ptr)) return -2;
    try {
        const uint32_t g = static_cast<uint32_t>(std::min<int64_t>((n + 255LL) / 256LL, 65535LL));
        if (vel_is_f32 != 0) {
            fk_x0_hat_kernel<true><<<g, 256, 0, stream>>>(z_t_f32, vel_ptr, sigma_t, out_x0_f32, n);
        } else {
            fk_x0_hat_kernel<false><<<g, 256, 0, stream>>>(z_t_f32, vel_ptr, sigma_t, out_x0_f32, n);
        }
        return (cudaGetLastError() == cudaSuccess) ? 0 : -10;
    } catch (...) {
        return -99;
    }
}

FDIT_API int32_t fdit_fk_score_latent_f32(
    const float* x0_hat_f32,
    const float* lum_weights_dev_f32,
    int32_t channels,
    int32_t lat_h,
    int32_t lat_w,
    const FditFkConfig* in_cfg,
    void* scratch_dev,
    size_t scratch_bytes,
    float* out_scores_dev_f32,
    FditFkPotentials* out_host,
    cudaStream_t stream)
{
    if (!x0_hat_f32 || (!out_scores_dev_f32 && !out_host)) return -1;
    if (!is_aligned(x0_hat_f32, 4u)) return -2;
    if (lum_weights_dev_f32 && !is_aligned(lum_weights_dev_f32, 4u)) return -2;
    if (out_scores_dev_f32 && !is_aligned(out_scores_dev_f32, 4u)) return -2;

    FkPlan p;
    if (!build_fk_plan(channels, lat_h, lat_w, p)) return -2;
    FditFkConfig cfg;
    sanitize_fk_cfg(in_cfg, cfg);

    const size_t x_bytes = static_cast<size_t>(channels) * static_cast<size_t>(lat_h) *
                           static_cast<size_t>(lat_w) * sizeof(float);
    const size_t lw_bytes = static_cast<size_t>(channels) * sizeof(float);
    const size_t sc_bytes = FDIT_FK_DEV_SCORE_FLOATS * sizeof(float);
    if (out_scores_dev_f32 && (ptr_ranges_overlap(out_scores_dev_f32, sc_bytes, x0_hat_f32, x_bytes) ||
                               (lum_weights_dev_f32 && ptr_ranges_overlap(out_scores_dev_f32, sc_bytes, lum_weights_dev_f32, lw_bytes))))
        return -2;

    try {
        DevBuf owned;
        StreamSyncGuard guard{stream, false};
        uint8_t* ws = nullptr;
        bool own_ws = false;
        if (scratch_dev != nullptr) {
            if (scratch_bytes < p.total_bytes || !is_aligned(scratch_dev, 4u)) return -2;
            if (ptr_ranges_overlap(scratch_dev, p.total_bytes, x0_hat_f32, x_bytes) ||
                (lum_weights_dev_f32 && ptr_ranges_overlap(scratch_dev, p.total_bytes, lum_weights_dev_f32, lw_bytes)) ||
                (out_scores_dev_f32 && ptr_ranges_overlap(scratch_dev, p.total_bytes, out_scores_dev_f32, sc_bytes)))
                return -2;
            ws = static_cast<uint8_t*>(scratch_dev);
        } else {
            if (owned.alloc(p.total_bytes) != cudaSuccess) return -3;
            ws = static_cast<uint8_t*>(owned.ptr);
            own_ws = true;
            guard.armed = true;
        }

        auto pf = [ws](size_t off) -> float*    { return reinterpret_cast<float*>(ws + off); };
        auto pu = [ws](size_t off) -> uint32_t* { return reinterpret_cast<uint32_t*>(ws + off); };

        const int64_t hw = static_cast<int64_t>(lat_h) * static_cast<int64_t>(lat_w);
        const uint32_t g_hw = static_cast<uint32_t>(std::min<int64_t>((hw + 255LL) / 256LL, 65535LL));
        const int32_t n_red = static_cast<int32_t>(std::min<int64_t>(kFkRedBlocks, std::max<int64_t>(1, (hw + 255LL) / 256LL)));
        const dim3 b2(16, 16);

        float* y0 = pf(p.off_y0);
        float* y1 = pf(p.off_y1);
        float* y2 = pf(p.off_y2);
        float* var3 = pf(p.off_var3);
        float* tr = pf(p.off_tr);
        float* coh = pf(p.off_coh);
        float* chan_spk = pf(p.off_chan_spk);
        float* red = pf(p.off_red);
        uint32_t* hist = pu(p.off_hist);
        float* minmax = pf(p.off_minmax);
        float* dst_scores = out_scores_dev_f32 ? out_scores_dev_f32 : pf(p.off_scores);

        const float inv_sqrt_c = 1.0f / sqrtf(static_cast<float>(channels));
        fk_proxy_lum_kernel<<<g_hw, 256, 0, stream>>>(x0_hat_f32, lum_weights_dev_f32, y0, channels, hw, inv_sqrt_c);
        fk_chan_spike_kernel<<<static_cast<uint32_t>(channels), 256, 0, stream>>>(
            x0_hat_f32, chan_spk, channels, hw, cfg.spike_z_thr);
        fk_sobel_var_kernel<<<grid2d(lat_w, lat_h), b2, 0, stream>>>(y0, var3, tr, coh, lat_w, lat_h);
        fk_haar_down_kernel<<<grid2d(p.w1, p.h1), b2, 0, stream>>>(y0, y1, lat_w, lat_h, p.w1, p.h1);
        fk_haar_down_kernel<<<grid2d(p.w2, p.h2), b2, 0, stream>>>(y1, y2, p.w1, p.h1, p.w2, p.h2);

        fk_reduce_pass1_kernel<<<static_cast<uint32_t>(n_red), 256, 0, stream>>>(
            y0, lat_w, lat_h, y1, p.w1, p.h1, y2, p.w2, p.h2, tr, red);
        fk_minmax_finalize_kernel<<<1, 1, 0, stream>>>(red, chan_spk, n_red, channels, minmax);
        fk_hist_part_kernel<<<static_cast<uint32_t>(n_red), 256, 0, stream>>>(y0, tr, minmax, hw, hist);
        fk_quantiles_kernel<<<1, 1, 0, stream>>>(hist, n_red, hw, minmax);
        fk_tail_means_part_kernel<<<static_cast<uint32_t>(n_red), 256, 0, stream>>>(y0, var3, tr, coh, minmax, hw, red);
        fk_scores_finalize_kernel<<<1, 1, 0, stream>>>(
            red, minmax, n_red, lat_w, lat_h, p.w1, p.h1, p.w2, p.h2, cfg, dst_scores);

        cudaError_t el = cudaGetLastError();
        if (out_host != nullptr) {
            float hs[FDIT_FK_DEV_SCORE_FLOATS] = {};
            cudaError_t ec = cudaMemcpyAsync(hs, dst_scores, sizeof(hs), cudaMemcpyDeviceToHost, stream);
            cudaError_t es = cudaStreamSynchronize(stream);
            guard.disarm();
            if (el != cudaSuccess || ec != cudaSuccess || es != cudaSuccess) return -10;
            out_host->p_spec       = hs[0];
            out_host->p_firefly    = hs[1];
            out_host->p_struct     = hs[2];
            out_host->p_dyn        = hs[3];
            out_host->raw_weighted = hs[4];
            out_host->spike_mean   = hs[5];
            out_host->dyn_span     = hs[6];
            out_host->edge_entropy = hs[7];
            return 0;
        }
        if (own_ws) {
            cudaError_t es = cudaStreamSynchronize(stream);
            guard.disarm();
            return (el == cudaSuccess && es == cudaSuccess) ? 0 : -10;
        }
        return (el == cudaSuccess) ? 0 : -10;
    } catch (...) {
        return -99;
    }
}

FDIT_API int32_t fdit_fk_select_and_resample(
    const FditFkPotentials* potentials_k,
    const float* ext_rewards_opt_k,
    const float* prev_rewards_opt_k,
    int32_t num_particles,
    const FditFkConfig* in_cfg,
    uint64_t rng_seed,
    float* out_rewards_k,
    float* out_weights_k,
    int32_t* out_ancestor_idx_k,
    int32_t* out_best_idx,
    float* out_ess_opt,
    int32_t* out_did_resample_opt)
{
    if (!potentials_k) return -1;
    if (num_particles <= 0 || num_particles > FDIT_FK_MAX_PARTICLES) return -2;
    try {
        FditFkConfig cfg;
        sanitize_fk_cfg(in_cfg, cfg);
        const int K = num_particles;

        auto zscore = [K](const double* vals, double* out_z) {
            if (K <= 1) { out_z[0] = 0.0; return; }
            double mu = 0.0;
            for (int i = 0; i < K; ++i) mu += vals[i];
            mu /= static_cast<double>(K);
            double var = 0.0;
            for (int i = 0; i < K; ++i) {
                const double d = vals[i] - mu;
                var += d * d;
            }
            var /= static_cast<double>(K);
            const double sd = std::sqrt(var);
            if (sd > 1.0e-12) {
                const double inv = 1.0 / sd;
                for (int i = 0; i < K; ++i) out_z[i] = (vals[i] - mu) * inv;
            } else {
                for (int i = 0; i < K; ++i) out_z[i] = 0.0;
            }
        };

        auto f_safe = [](float v) -> double { return std::isfinite(v) ? static_cast<double>(v) : 0.0; };
        double v_sp[FDIT_FK_MAX_PARTICLES], v_ff[FDIT_FK_MAX_PARTICLES];
        double v_st[FDIT_FK_MAX_PARTICLES], v_dy[FDIT_FK_MAX_PARTICLES];
        double v_ex[FDIT_FK_MAX_PARTICLES];
        double z_sp[FDIT_FK_MAX_PARTICLES], z_ff[FDIT_FK_MAX_PARTICLES];
        double z_st[FDIT_FK_MAX_PARTICLES], z_dy[FDIT_FK_MAX_PARTICLES];
        double z_ex[FDIT_FK_MAX_PARTICLES];

        for (int i = 0; i < K; ++i) {
            v_sp[i] = f_safe(potentials_k[i].p_spec);
            v_ff[i] = f_safe(potentials_k[i].p_firefly);
            v_st[i] = f_safe(potentials_k[i].p_struct);
            v_dy[i] = f_safe(potentials_k[i].p_dyn);
            v_ex[i] = ext_rewards_opt_k ? f_safe(ext_rewards_opt_k[i]) : 0.0;
        }
        zscore(v_sp, z_sp);
        zscore(v_ff, z_ff);
        zscore(v_st, z_st);
        zscore(v_dy, z_dy);
        if (ext_rewards_opt_k && cfg.w_ext_reward > 0.0f) {
            zscore(v_ex, z_ex);
        } else {
            for (int i = 0; i < K; ++i) z_ex[i] = 0.0;
        }

        double R[FDIT_FK_MAX_PARTICLES];
        double pot[FDIT_FK_MAX_PARTICLES];
        int best_i = 0;
        for (int i = 0; i < K; ++i) {
            R[i] = static_cast<double>(cfg.w_spec) * z_sp[i]
                 + static_cast<double>(cfg.w_firefly) * z_ff[i]
                 + static_cast<double>(cfg.w_struct) * z_st[i]
                 + static_cast<double>(cfg.w_dyn) * z_dy[i]
                 + static_cast<double>(cfg.w_ext_reward) * z_ex[i];
            if (R[i] > R[best_i]) best_i = i;
            const double prev = prev_rewards_opt_k ? f_safe(prev_rewards_opt_k[i]) : 0.0;
            if (out_rewards_k) out_rewards_k[i] = static_cast<float>(R[i]);

            if (cfg.potential_mode == FDIT_FK_POTENTIAL_DIFF && prev_rewards_opt_k) {
                pot[i] = R[i] - prev;
            } else if (cfg.potential_mode == FDIT_FK_POTENTIAL_MAX && prev_rewards_opt_k) {
                pot[i] = std::max(R[i], prev);
            } else {
                pot[i] = R[i];
            }
        }
        if (out_best_idx) *out_best_idx = best_i;

        /* Numerically stable softmax weights w_i = exp(lambda * pot_i) / Z */
        double pmax = pot[0];
        for (int i = 1; i < K; ++i) pmax = std::max(pmax, pot[i]);
        double w[FDIT_FK_MAX_PARTICLES];
        double wsum = 0.0;
        const double lam = static_cast<double>(cfg.lambda);
        for (int i = 0; i < K; ++i) {
            const double arg = std::max(-700.0, lam * (pot[i] - pmax));
            w[i] = std::exp(arg);
            wsum += w[i];
        }
        const double inv_ws = (wsum > 0.0) ? (1.0 / wsum) : (1.0 / static_cast<double>(K));
        double wsq = 0.0;
        for (int i = 0; i < K; ++i) {
            w[i] *= inv_ws;
            wsq += w[i] * w[i];
            if (out_weights_k) out_weights_k[i] = static_cast<float>(w[i]);
        }
        const double ess = (wsq > 0.0) ? (1.0 / wsq) : static_cast<double>(K);
        if (out_ess_opt) *out_ess_opt = static_cast<float>(ess);

        const bool force_resample = (cfg.resample_mode == FDIT_FK_RESAMPLE_ARGMAX) ||
                                    (cfg.ess_threshold_frac <= 0.0f);
        const bool do_resample = (K > 1) && (force_resample || (ess < static_cast<double>(cfg.ess_threshold_frac) * K));
        if (out_did_resample_opt) *out_did_resample_opt = do_resample ? 1 : 0;

        if (out_ancestor_idx_k) {
            if (!do_resample) {
                for (int i = 0; i < K; ++i) out_ancestor_idx_k[i] = i;
            } else if (cfg.resample_mode == FDIT_FK_RESAMPLE_ARGMAX) {
                for (int i = 0; i < K; ++i) out_ancestor_idx_k[i] = best_i;
            } else if (cfg.resample_mode == FDIT_FK_RESAMPLE_SYSTEMATIC) {
                uint64_t st = rng_seed ^ 0xD1B54A32D192ED03ULL;
                const double u0 = u64_to_unit_f64(splitmix64_next(st));
                const double inv_k = 1.0 / static_cast<double>(K);
                double cdf = w[0];
                int j = 0;
                for (int i = 0; i < K; ++i) {
                    const double u = (static_cast<double>(i) + u0) * inv_k;
                    while (u > cdf && j + 1 < K) {
                        ++j;
                        cdf += w[j];
                    }
                    out_ancestor_idx_k[i] = j;
                }
            } else {
                uint64_t st = rng_seed ^ 0x94D049BB133111EBULL;
                for (int i = 0; i < K; ++i) {
                    const double u = u64_to_unit_f64(splitmix64_next(st));
                    double cdf = w[0];
                    int j = 0;
                    while (u > cdf && j + 1 < K) {
                        ++j;
                        cdf += w[j];
                    }
                    out_ancestor_idx_k[i] = j;
                }
            }
        }
        return 0;
    } catch (...) {
        return -99;
    }
}

FDIT_API int32_t fdit_fk_gather_particles_f32(
    const float* const* src_particles_dev,
    float* const* dst_particles_dev,
    const int32_t* ancestor_idx_host,
    int32_t num_particles,
    int64_t elems_per_particle,
    cudaStream_t stream)
{
    if (!src_particles_dev || !dst_particles_dev || !ancestor_idx_host) return -1;
    if (num_particles <= 0 || num_particles > FDIT_FK_MAX_PARTICLES || elems_per_particle <= 0) return -2;
    size_t nb = 0u;
    if (!safe_mul_size(static_cast<size_t>(elems_per_particle), sizeof(float), nb)) return -2;

    for (int32_t i = 0; i < num_particles; ++i) {
        if (!src_particles_dev[i] || !dst_particles_dev[i]) return -1;
        if (!is_aligned(src_particles_dev[i], 4u) || !is_aligned(dst_particles_dev[i], 4u)) return -2;
        if (ancestor_idx_host[i] < 0 || ancestor_idx_host[i] >= num_particles) return -2;
    }
    /* Fail closed on duplicate/overlapping dst slots or write-before-read aliasing of live src! */
    for (int32_t i = 0; i < num_particles; ++i) {
        for (int32_t j = i + 1; j < num_particles; ++j) {
            if (ptr_ranges_overlap(dst_particles_dev[i], nb, dst_particles_dev[j], nb)) return -2;
        }
        const float* my_src = src_particles_dev[ancestor_idx_host[i]];
        if (dst_particles_dev[i] != my_src && ptr_ranges_overlap(dst_particles_dev[i], nb, my_src, nb))
            return -2;
        for (int32_t j = i + 1; j < num_particles; ++j) {
            const float* later_src = src_particles_dev[ancestor_idx_host[j]];
            if (dst_particles_dev[i] != my_src && ptr_ranges_overlap(dst_particles_dev[i], nb, later_src, nb))
                return -2;
        }
    }
    try {
        for (int32_t i = 0; i < num_particles; ++i) {
            const float* sp = src_particles_dev[ancestor_idx_host[i]];
            float* dp = dst_particles_dev[i];
            if (dp == sp) continue;
            if (cudaMemcpyAsync(dp, sp, nb, cudaMemcpyDeviceToDevice, stream) != cudaSuccess)
                return -10;
        }
        return 0;
    } catch (...) {
        return -99;
    }
}

/* ---- 2. P1 FluxSpace Orthogonalized Concept Subspace Steering ---- */

FDIT_API int32_t fdit_fluxspace_orthogonalize_f32(
    float* axes_f32,
    int32_t num_axes,
    int32_t dim,
    int32_t is_device_ptr,
    float eps,
    int32_t* out_rank,
    cudaStream_t stream)
{
    if (!axes_f32) return -1;
    if (num_axes <= 0 || num_axes > FDIT_FLUXSPACE_MAX_AXES || dim <= 0 || dim > 1048576) return -2;
    if (!is_aligned(axes_f32, 4u)) return -2;
    const double tol = (std::isfinite(eps) && eps > 0.0f) ? static_cast<double>(eps) : 1.0e-6;

    size_t tot = 0u, nb = 0u;
    if (!safe_mul_size(static_cast<size_t>(num_axes), static_cast<size_t>(dim), tot) ||
        !safe_mul_size(tot, sizeof(float), nb)) return -2;

    try {
        std::vector<float> h_buf;
        float* ptr = axes_f32;
        if (is_device_ptr != 0) {
            h_buf.resize(tot);
            cudaError_t e1 = cudaMemcpyAsync(h_buf.data(), axes_f32, nb, cudaMemcpyDeviceToHost, stream);
            cudaError_t e2 = cudaStreamSynchronize(stream);
            if (e1 != cudaSuccess || e2 != cudaSuccess) return -10;
            ptr = h_buf.data();
        }

        /* 2-pass Modified Gram-Schmidt in FP64 (DGKS re-orthogonalization -> |u_i . u_j| < 1e-7 in FP32!) */
        std::vector<double> basis(tot, 0.0);
        for (size_t i = 0; i < tot; ++i) {
            basis[i] = std::isfinite(ptr[i]) ? static_cast<double>(ptr[i]) : 0.0;
        }
        bool valid[FDIT_FLUXSPACE_MAX_AXES] = {};
        int32_t rank = 0;
        const size_t sd = static_cast<size_t>(dim);

        for (int32_t i = 0; i < num_axes; ++i) {
            double* vi = basis.data() + static_cast<size_t>(i) * sd;
            for (int pass = 0; pass < 2; ++pass) {
                for (int32_t j = 0; j < i; ++j) {
                    if (!valid[j]) continue;
                    const double* vj = basis.data() + static_cast<size_t>(j) * sd;
                    double dot = 0.0;
                    for (size_t d = 0; d < sd; ++d) dot += vi[d] * vj[d];
                    for (size_t d = 0; d < sd; ++d) vi[d] -= dot * vj[d];
                }
            }
            double n2 = 0.0;
            for (size_t d = 0; d < sd; ++d) n2 += vi[d] * vi[d];
            const double norm = std::sqrt(n2);
            if (norm > tol) {
                const double inv = 1.0 / norm;
                for (size_t d = 0; d < sd; ++d) vi[d] *= inv;
                valid[i] = true;
                ++rank;
            } else {
                for (size_t d = 0; d < sd; ++d) vi[d] = 0.0;
                valid[i] = false;
            }
        }
        for (size_t i = 0; i < tot; ++i) ptr[i] = static_cast<float>(basis[i]);

        if (is_device_ptr != 0) {
            cudaError_t e1 = cudaMemcpyAsync(axes_f32, h_buf.data(), nb, cudaMemcpyHostToDevice, stream);
            cudaError_t e2 = cudaStreamSynchronize(stream);
            if (e1 != cudaSuccess || e2 != cudaSuccess) return -10;
        }
        if (out_rank) *out_rank = rank;
        return 0;
    } catch (...) {
        return -99;
    }
}

FDIT_API int32_t fdit_fluxspace_steer_bf16(
    const void* x_in_bf16,
    void* x_out_bf16,
    const float* axes_dev_f32,
    const float* alphas_host_f32,
    const uint8_t* content_mask_opt_dev,
    int32_t seq_len,
    int32_t dim,
    int32_t num_axes,
    int32_t start_tok,
    int32_t end_tok,
    int32_t preserve_norm,
    int32_t ortho_project,
    float max_alpha_abs,
    cudaStream_t stream)
{
    if (!x_in_bf16 || !x_out_bf16 || !axes_dev_f32 || !alphas_host_f32) return -1;
    if (seq_len <= 0 || seq_len > 300000 || dim <= 0 || dim > 1048576) return -2;
    if (num_axes <= 0 || num_axes > FDIT_FLUXSPACE_MAX_AXES) return -2;
    if (!is_aligned(x_in_bf16, 2u) || !is_aligned(x_out_bf16, 2u) || !is_aligned(axes_dev_f32, 4u))
        return -2;

    size_t x_el = 0u, x_b = 0u, ax_el = 0u, ax_b = 0u;
    if (!safe_mul_size(static_cast<size_t>(seq_len), static_cast<size_t>(dim), x_el) ||
        !safe_mul_size(x_el, 2u, x_b) ||
        !safe_mul_size(static_cast<size_t>(num_axes), static_cast<size_t>(dim), ax_el) ||
        !safe_mul_size(ax_el, sizeof(float), ax_b)) return -2;
    if (x_out_bf16 != x_in_bf16 && ptr_ranges_overlap(x_out_bf16, x_b, x_in_bf16, x_b)) return -2;
    if (ptr_ranges_overlap(x_out_bf16, x_b, axes_dev_f32, ax_b)) return -2;
    if (content_mask_opt_dev && ptr_ranges_overlap(x_out_bf16, x_b, content_mask_opt_dev, static_cast<size_t>(seq_len)))
        return -2;

    const int32_t s_tok = std::max(0, start_tok);
    const int32_t e_tok = (end_tok <= 0) ? seq_len : std::min(seq_len, end_tok);
    const float amax = (std::isfinite(max_alpha_abs) && max_alpha_abs > 0.0f)
                           ? std::min(max_alpha_abs, 4.0f) : 0.15f;

    AlphaVec16 av{};
    for (int32_t j = 0; j < num_axes; ++j) {
        const float a = alphas_host_f32[j];
        av.v[j] = std::isfinite(a) ? std::max(-amax, std::min(amax, a)) : 0.0f;
    }

    try {
        fluxspace_steer_bf16_kernel<<<static_cast<uint32_t>(seq_len), 256, 0, stream>>>(
            static_cast<const uint16_t*>(x_in_bf16),
            static_cast<uint16_t*>(x_out_bf16),
            axes_dev_f32, av, content_mask_opt_dev,
            seq_len, dim, num_axes, s_tok, e_tok,
            preserve_norm != 0 ? 1 : 0, ortho_project != 0 ? 1 : 0);
        return (cudaGetLastError() == cudaSuccess) ? 0 : -10;
    } catch (...) {
        return -99;
    }
}

/* ---- 3. P4 ConceptAttention Standalone Zero-Mask Kernels ---- */

FDIT_API int32_t fdit_concept_score_accum_bf16(
    const void* img_out_bf16,
    const void* concept_out_bf16,
    float* accum_f32,
    int32_t n_img,
    int32_t num_concepts,
    int32_t dim,
    float temperature,
    float step_weight,
    int32_t cosine_sim,
    int32_t reset_accum,
    cudaStream_t stream)
{
    if (!img_out_bf16 || !concept_out_bf16 || !accum_f32) return -1;
    if (n_img <= 0 || n_img > 1048576 || num_concepts <= 0 || num_concepts > FDIT_CONCEPT_MAX_CONCEPTS ||
        dim <= 0 || dim > 1048576) return -2;
    if (!is_aligned(img_out_bf16, 2u) || !is_aligned(concept_out_bf16, 2u) || !is_aligned(accum_f32, 4u))
        return -2;
    if (!std::isfinite(step_weight) || step_weight < 0.0f) return -2;

    size_t ib = 0u, cb = 0u, ab = 0u;
    if (!safe_mul_size(static_cast<size_t>(n_img), static_cast<size_t>(dim) * 2u, ib) ||
        !safe_mul_size(static_cast<size_t>(num_concepts), static_cast<size_t>(dim) * 2u, cb) ||
        !safe_mul_size(static_cast<size_t>(num_concepts), static_cast<size_t>(n_img) * sizeof(float), ab))
        return -2;
    if (ptr_ranges_overlap(accum_f32, ab, img_out_bf16, ib) ||
        ptr_ranges_overlap(accum_f32, ab, concept_out_bf16, cb)) return -2;

    const float tau = (std::isfinite(temperature) && temperature > 1.0e-4f) ? temperature : 0.07f;
    try {
        const uint32_t g = static_cast<uint32_t>((n_img + 3) / 4);
        concept_score_accum_bf16_kernel<<<g, 128, 0, stream>>>(
            static_cast<const uint16_t*>(img_out_bf16),
            static_cast<const uint16_t*>(concept_out_bf16),
            accum_f32, n_img, num_concepts, dim,
            1.0f / tau, step_weight,
            cosine_sim != 0 ? 1 : 0, reset_accum != 0 ? 1 : 0);
        return (cudaGetLastError() == cudaSuccess) ? 0 : -10;
    } catch (...) {
        return -99;
    }
}

FDIT_API size_t fdit_concept_guided_scratch_bytes(int32_t out_w, int32_t out_h) {
    GuidedPlan gp;
    if (!build_guided_plan(out_w, out_h, gp)) return 0u;
    return gp.total_bytes;
}

FDIT_API int32_t fdit_concept_guided_upsample_f32(
    const float* low_mask_f32,
    int32_t low_w,
    int32_t low_h,
    const float* guide_rgb_f32,
    int32_t out_w,
    int32_t out_h,
    int32_t radius,
    float eps,
    float* out_mask_f32,
    void* scratch_dev,
    size_t scratch_bytes,
    cudaStream_t stream)
{
    if (!low_mask_f32 || !guide_rgb_f32 || !out_mask_f32) return -1;
    if (low_w <= 0 || low_h <= 0 || low_w > kMaxImgDim || low_h > kMaxImgDim) return -2;
    if (!is_aligned(low_mask_f32, 4u) || !is_aligned(guide_rgb_f32, 4u) || !is_aligned(out_mask_f32, 4u))
        return -2;
    GuidedPlan gp;
    if (!build_guided_plan(out_w, out_h, gp)) return -2;

    const size_t lb = static_cast<size_t>(low_w) * static_cast<size_t>(low_h) * sizeof(float);
    const size_t ob = static_cast<size_t>(out_w) * static_cast<size_t>(out_h) * sizeof(float);
    size_t gb = 0u;
    if (!safe_mul_size(ob, 3u, gb)) return -2;
    if (ptr_ranges_overlap(out_mask_f32, ob, guide_rgb_f32, gb)) return -2;
    const bool exact_inplace = (out_mask_f32 == low_mask_f32) && (low_w == out_w) && (low_h == out_h);
    if (!exact_inplace && ptr_ranges_overlap(out_mask_f32, ob, low_mask_f32, lb)) return -2;

    const int32_t rad = (radius > 0) ? std::min(radius, kMaxGuidedRad) : 16;
    const float e_eff = (std::isfinite(eps) && eps > 1.0e-8f) ? eps : 1.0e-3f;

    try {
        DevBuf owned;
        StreamSyncGuard guard{stream, false};
        uint8_t* ws = nullptr;
        bool own_ws = false;
        if (scratch_dev != nullptr) {
            if (scratch_bytes < gp.total_bytes || !is_aligned(scratch_dev, 4u)) return -2;
            if (ptr_ranges_overlap(scratch_dev, gp.total_bytes, low_mask_f32, lb) ||
                ptr_ranges_overlap(scratch_dev, gp.total_bytes, guide_rgb_f32, gb) ||
                ptr_ranges_overlap(scratch_dev, gp.total_bytes, out_mask_f32, ob)) return -2;
            ws = static_cast<uint8_t*>(scratch_dev);
        } else {
            if (owned.alloc(gp.total_bytes) != cudaSuccess) return -3;
            ws = static_cast<uint8_t*>(owned.ptr);
            own_ws = true;
            guard.armed = true;
        }

        auto pf = [ws](size_t off) -> float* { return reinterpret_cast<float*>(ws + off); };
        float* fI   = pf(gp.off_I);
        float* fp   = pf(gp.off_p);
        float* fmI  = pf(gp.off_mI);
        float* fmp  = pf(gp.off_mp);
        float* fmII = pf(gp.off_mII);
        float* fmIp = pf(gp.off_mIp);
        float* fa   = pf(gp.off_a);
        float* fb   = pf(gp.off_b);
        float* ftmp = pf(gp.off_tmp);

        const dim3 b2(16, 16);
        const dim3 g2 = grid2d(out_w, out_h);
        const int64_t n_px = static_cast<int64_t>(out_w) * out_h;
        const uint32_t g1 = static_cast<uint32_t>(std::min<int64_t>((n_px + 255LL) / 256LL, 65535LL));

        auto box_blur = [&](const float* src, float* dst) {
            guided_box_sep_kernel<false><<<g2, b2, 0, stream>>>(src, ftmp, out_w, out_h, rad);
            guided_box_sep_kernel<true><<<g2, b2, 0, stream>>>(ftmp, dst, out_w, out_h, rad);
        };

        /* Use fa/fb briefly to store raw I*I and I*p before computing linear coeffs (a, b). */
        guided_prep_Ip_kernel<<<g2, b2, 0, stream>>>(
            low_mask_f32, low_w, low_h, guide_rgb_f32, out_w, out_h, fI, fp, fa, fb);
        box_blur(fI, fmI);
        box_blur(fp, fmp);
        box_blur(fa, fmII);
        box_blur(fb, fmIp);
        guided_ab_kernel<<<g1, 256, 0, stream>>>(fmI, fmp, fmII, fmIp, fa, fb, n_px, e_eff);
        box_blur(fa, fmI);  /* mean_a */
        box_blur(fb, fmp);  /* mean_b */
        guided_apply_kernel<<<g1, 256, 0, stream>>>(fmI, fmp, fI, out_mask_f32, n_px);

        cudaError_t el = cudaGetLastError();
        if (own_ws) {
            cudaError_t es = cudaStreamSynchronize(stream);
            guard.disarm();
            return (el == cudaSuccess && es == cudaSuccess) ? 0 : -10;
        }
        return (el == cudaSuccess) ? 0 : -10;
    } catch (...) {
        return -99;
    }
}

FDIT_API int32_t fdit_concept_fuse_face_masks_f32(
    const float* face_skin_opt_f32,
    const float* face_eyes_opt_f32,
    const float* concept_face_opt_f32,
    const float* concept_hair_eyes_opt_f32,
    float* out_skin_opt_f32,
    float* out_eyes_hair_opt_f32,
    int64_t n_px,
    float concept_weight,
    cudaStream_t stream)
{
    if (!out_skin_opt_f32 && !out_eyes_hair_opt_f32) return -1;
    if (n_px <= 0) return -2;
    const void* ptrs[6] = {
        face_skin_opt_f32, face_eyes_opt_f32, concept_face_opt_f32,
        concept_hair_eyes_opt_f32, out_skin_opt_f32, out_eyes_hair_opt_f32
    };
    for (int i = 0; i < 6; ++i) {
        if (ptrs[i] && !is_aligned(ptrs[i], 4u)) return -2;
    }
    size_t nb = 0u;
    if (!safe_mul_size(static_cast<size_t>(n_px), sizeof(float), nb)) return -2;
    if (out_skin_opt_f32 && out_eyes_hair_opt_f32 &&
        ptr_ranges_overlap(out_skin_opt_f32, nb, out_eyes_hair_opt_f32, nb)) return -2;
    auto check_partial = [&](const float* out_p, const float* in_p) {
        return out_p && in_p && out_p != in_p && ptr_ranges_overlap(out_p, nb, in_p, nb);
    };
    if (check_partial(out_skin_opt_f32, face_skin_opt_f32) ||
        check_partial(out_skin_opt_f32, face_eyes_opt_f32) ||
        check_partial(out_skin_opt_f32, concept_face_opt_f32) ||
        check_partial(out_skin_opt_f32, concept_hair_eyes_opt_f32) ||
        check_partial(out_eyes_hair_opt_f32, face_skin_opt_f32) ||
        check_partial(out_eyes_hair_opt_f32, face_eyes_opt_f32) ||
        check_partial(out_eyes_hair_opt_f32, concept_face_opt_f32) ||
        check_partial(out_eyes_hair_opt_f32, concept_hair_eyes_opt_f32))
        return -2;
    /* Guard cross-aliasing: out_skin == face_eyes is fine inside single-thread element load, all read before write! */
    const float cw = (std::isfinite(concept_weight) && concept_weight > 0.0f)
                         ? std::min(concept_weight, 4.0f) : 0.70f;
    try {
        const uint32_t g = static_cast<uint32_t>(std::min<int64_t>((n_px + 255LL) / 256LL, 65535LL));
        concept_fuse_face_masks_kernel<<<g, 256, 0, stream>>>(
            face_skin_opt_f32, face_eyes_opt_f32, concept_face_opt_f32, concept_hair_eyes_opt_f32,
            out_skin_opt_f32, out_eyes_hair_opt_f32, n_px, cw);
        return (cudaGetLastError() == cudaSuccess) ? 0 : -10;
    } catch (...) {
        return -99;
    }
}

} /* extern "C" */

/* Wave 2-D hidden C++ helpers for fdit_flux3_engine.cpp (0 exported T symbols!). */
namespace fdit_detail {
#if defined(__GNUC__) || defined(__clang__)
#define FDIT_CONCEPT_HIDDEN __attribute__((visibility("hidden")))
#else
#define FDIT_CONCEPT_HIDDEN
#endif

FDIT_CONCEPT_HIDDEN cudaError_t concept_pool_spans_bf16(
    const void* tok_bf16,
    const int32_t* span_starts_host,
    const int32_t* span_ends_host,
    void* out_pooled_bf16,
    int32_t n_tok,
    int32_t num_concepts,
    int32_t dim,
    cudaStream_t stream)
{
    if (!tok_bf16 || !span_starts_host || !span_ends_host || !out_pooled_bf16) return cudaErrorInvalidValue;
    if (n_tok <= 0 || num_concepts <= 0 || num_concepts > FDIT_CONCEPT_MAX_CONCEPTS || dim <= 0)
        return cudaErrorInvalidValue;
    if (!is_aligned(tok_bf16, 2u) || !is_aligned(out_pooled_bf16, 2u)) return cudaErrorMisalignedAddress;
    ConceptSpanVec16 sv{};
    for (int32_t c = 0; c < num_concepts; ++c) {
        if (span_starts_host[c] < 0 || span_ends_host[c] <= span_starts_host[c] || span_ends_host[c] > n_tok)
            return cudaErrorInvalidValue;
        sv.s[c] = span_starts_host[c];
        sv.e[c] = span_ends_host[c];
    }
    concept_pool_spans_bf16_kernel<<<static_cast<uint32_t>(num_concepts), 256, 0, stream>>>(
        static_cast<const uint16_t*>(tok_bf16), sv, static_cast<uint16_t*>(out_pooled_bf16),
        n_tok, num_concepts, dim);
    return cudaGetLastError();
}

FDIT_CONCEPT_HIDDEN cudaError_t concept_cross_attn_bf16(
    const void* qkv_c_bf16,
    const void* qkv_img_bf16,
    const uint16_t* tok_spans_u16_dev,
    void* out_c_bf16,
    int32_t n_ctok,
    int32_t n_img,
    int32_t num_heads,
    cudaStream_t stream)
{
    if (!qkv_c_bf16 || !qkv_img_bf16 || !out_c_bf16) return cudaErrorInvalidValue;
    if (n_ctok <= 0 || n_ctok > FDIT_CONCEPT_MAX_DETACHED_TOK || n_img <= 0 ||
        num_heads <= 0 || num_heads > 65535) return cudaErrorInvalidValue;
    if (!is_aligned(qkv_c_bf16, 2u) || !is_aligned(qkv_img_bf16, 2u) || !is_aligned(out_c_bf16, 2u) ||
        (tok_spans_u16_dev && !is_aligned(tok_spans_u16_dev, 2u))) return cudaErrorMisalignedAddress;
    dim3 grid(static_cast<uint32_t>(n_ctok), static_cast<uint32_t>(num_heads));
    concept_cross_attn_bf16_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const uint16_t*>(qkv_c_bf16),
        static_cast<const uint16_t*>(qkv_img_bf16),
        tok_spans_u16_dev,
        static_cast<uint16_t*>(out_c_bf16),
        n_ctok, n_img, num_heads);
    return cudaGetLastError();
}

FDIT_CONCEPT_HIDDEN cudaError_t concept_normalize_maps_f32(
    const float* accum_dev_f32,
    float* out_dev_f32,
    int32_t num_concepts,
    int32_t n_img,
    float total_weight,
    int32_t norm_mode,
    cudaStream_t stream)
{
    if (!accum_dev_f32 || !out_dev_f32) return cudaErrorInvalidValue;
    if (num_concepts <= 0 || num_concepts > FDIT_CONCEPT_MAX_CONCEPTS || n_img <= 0)
        return cudaErrorInvalidValue;
    if (!is_aligned(accum_dev_f32, 4u) || !is_aligned(out_dev_f32, 4u)) return cudaErrorMisalignedAddress;
    size_t elems = 0u, nb = 0u;
    if (!safe_mul_size(static_cast<size_t>(num_concepts), static_cast<size_t>(n_img), elems) ||
        !safe_mul_size(elems, sizeof(float), nb)) return cudaErrorInvalidValue;
    if (ptr_ranges_overlap(accum_dev_f32, nb, out_dev_f32, nb)) return cudaErrorInvalidValue;
    if (!std::isfinite(total_weight) || !(total_weight > 0.0f)) return cudaErrorInvalidValue;

    const float inv_w = static_cast<float>(1.0 / static_cast<double>(total_weight));
    if (norm_mode == FDIT_CONCEPT_NORM_MEAN || norm_mode == FDIT_CONCEPT_NORM_RAW_SUM) {
        const float sc = (norm_mode == FDIT_CONCEPT_NORM_MEAN) ? inv_w : 1.0f;
        const int64_t tot = static_cast<int64_t>(elems);
        const uint32_t g = static_cast<uint32_t>(std::min<int64_t>((tot + 255LL) / 256LL, 65535LL));
        concept_norm_scale_f32_kernel<<<g, 256, 0, stream>>>(accum_dev_f32, out_dev_f32, tot, sc);
        return cudaGetLastError();
    }
    if (norm_mode == FDIT_CONCEPT_NORM_MINMAX) {
        concept_norm_minmax_f32_kernel<<<static_cast<uint32_t>(num_concepts), 256, 0, stream>>>(
            accum_dev_f32, out_dev_f32, num_concepts, n_img, inv_w);
        return cudaGetLastError();
    }
    return cudaErrorInvalidValue;
}

#undef FDIT_CONCEPT_HIDDEN
} /* namespace fdit_detail */
