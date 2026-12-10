// fdit_normal_masks.cu -- Wave FD-W18b implementation, Speed-of-Light optimized by Wave FD-W31h. Zero cudaMalloc inside the API surface; the mask generator is a single fused grid-stride kernel with no synchronization (CUDA-Graph safe); the key-light fitter uses a compact static __device__ accumulator read back via cudaMemcpyFromSymbolAsync + cudaStreamSynchronize.
// FD-W31h: BOTH kernels gain a hardware-MUFU Speed-of-Light variant (rsqrtf, __expf/__logf split-exponent sRGB decode, __powf with fused pow(pow(x,p),gamma) exponents, hoisted warp-shuffle block reduction into compact SMEM) while the untouched W18b legacy kernels stay in-binary for honest ABBA benchmarking. Dynamic per-call rollback: getenv("FDIT_NORMAL_MASKS_LEGACY") is read on EVERY call (never cached); exactly "1" launches the legacy kernel, anything else takes the SoL path.

#include "fdit_normal_masks.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>
#include <math.h>
#include <stdint.h>

// ---------------------------------------------------------------------------
// Small helpers (all used; file-scope static => internal linkage).
// ---------------------------------------------------------------------------

static __device__ __forceinline__ float fdit_clamp01(float x) {
    return fminf(fmaxf(x, 0.0f), 1.0f);
}

static __device__ __forceinline__ float fdit_srgb_to_linear(float c) {
    c = fmaxf(c, 0.0f); // clamp negative channels before decode (hostile RGB must never reach powf as a negative base)
    return (c <= 0.04045f) ? (c / 12.92f) : powf((c + 0.055f) / 1.055f, 2.4f);
}

// FD-W31h SoL sRGB decode: identical branch/clamp semantics as the legacy form above, but pow(t, 2.4)
// becomes the hardware MUFU split-exponent identity t^2.4 = t*t*exp(0.4*ln t) instead of libm powf.
static __device__ __forceinline__ float fdit_srgb_to_linear_sol(float c) {
    c = fmaxf(c, 0.0f); // clamp negative channels before decode (hostile RGB must never reach __logf as a negative base)
    if (c <= 0.04045f) return c / 12.92f;
    const float t = (c + 0.055f) / 1.055f;   // t in (~0.0909 .. 1]: strictly positive, safe for __logf
    return t * t * __expf(0.4f * __logf(t)); // hardware MUFU exp/log replace libm powf
}

// Dynamic per-call legacy rollback gate: FDIT_NORMAL_MASKS_LEGACY is read on EVERY API call and
// never cached; exactly "1" selects the untouched W18b legacy kernels, any other value (including
// unset or "0") selects the W31h Speed-of-Light path.
static bool fdit_legacy_env_on() {
    const char* lg_env = std::getenv("FDIT_NORMAL_MASKS_LEGACY");
    return lg_env != nullptr && lg_env[0] == '1' && lg_env[1] == '\0';
}

static bool fdit_ptr_aligned4(const void* p) {
    return ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u);
}

// Returns true iff the byte ranges overlap. Any uintptr wraparound is treated conservatively as an overlap (rejected by callers).
static bool fdit_ranges_overlap(uintptr_t a_start, uintptr_t a_bytes, uintptr_t b_start, uintptr_t b_bytes) {
    if (a_bytes == 0u || b_bytes == 0u) return false;
    const uintptr_t umax = ~(uintptr_t)0;
    if (a_bytes > umax - a_start) return true; // a_start + a_bytes would wrap => conservative overlap
    if (b_bytes > umax - b_start) return true; // b_start + b_bytes would wrap => conservative overlap
    const uintptr_t a_end = a_start + a_bytes;
    const uintptr_t b_end = b_start + b_bytes;
    return (a_start < b_end) && (b_start < a_end);
}

// CUDA error gate: every cudaError_t / cudaGetLastError result inside the API surface must be checked; failures map to -2.
// Silent by spec: no stdout printf on the failure path (the call-site string documents intent only).
static int fdit_cuda_checked(cudaError_t e, const char* what) {
    (void)what;
    if (e != cudaSuccess) return -2;
    return 0;
}

// ---------------------------------------------------------------------------
// Compact static __device__ accumulator for the key-light fit: proper weighted
// least squares (w*N*N^T) L = (w*luma*N). Slots:
//   [0..8]  A row-major, A_ij = sum(w * N_hat_i * N_hat_j)   (9 doubles)
//   [9..11] b,          b_k = sum((w * luma) * N_hat_k)      (3 doubles)
//   [12] sum(q), q = w*luma; [13] sum(luma); [14] valid_pixels.
// The host reads A and b back and solves the 3x3 system for the light direction.
// ---------------------------------------------------------------------------
static __device__ double g_fdit_fit_accum[16]; // 15 live slots; padded to 16 for readback alignment
static const double kFdFitZero[16] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                      0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

static const int kFdFitAccumSlots = 15; // live slots used above; array stays 16 wide for readback alignment
static const int kFdFitThreads = 256;   // host always launches this blockDim; smem tree reduce sized accordingly
static const int kFdFitChunkPx = 64;    // SoL kernel: FP32 chunk length before flushing into the FP64 totals

// ---------------------------------------------------------------------------
// Fit kernel: grid-stride over pixels. Per-thread register accumulators are reduced
// through block shared memory and hit global memory with ONE FP64 atomicAdd per slot
// per block (replaces the old 7 atomics/pixel). Validity: finite normal with
// isfinite(len2) && len2 > 1e-8, finite mask with w > 0, finite RGB; luma clamped >= 0.
// ---------------------------------------------------------------------------
static __global__ void fdit_fit_key_light_kernel(const float* __restrict__ rgb,
                                                 const float* __restrict__ normals,
                                                 const float* __restrict__ mask_opt,
                                                 int width, int height, int input_is_linear) {
    const long long total = (long long)width * (long long)height;
    const long long stride = (long long)gridDim.x * (long long)blockDim.x;

    double a00 = 0.0, a01 = 0.0, a02 = 0.0; // A = sum(w * N_hat * N_hat^T), row-major
    double a10 = 0.0, a11 = 0.0, a12 = 0.0;
    double a20 = 0.0, a21 = 0.0, a22 = 0.0;
    double bx = 0.0, by = 0.0, bz = 0.0; // b = sum(q * N_hat), q = w * luma
    double rq = 0.0;                     // sum(q)
    double rl = 0.0;                     // sum(luma)
    double rv = 0.0;                     // valid pixel count

    for (long long p = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x; p < total; p += stride) {
        const float nx = normals[3 * p];
        const float ny = normals[3 * p + 1];
        const float nz = normals[3 * p + 2];
        if (!isfinite(nx) || !isfinite(ny) || !isfinite(nz)) continue;
        const float len2 = nx * nx + ny * ny + nz * nz;
        if (!(isfinite(len2) && len2 > 1e-8f)) continue; // require finite norm(N)^2 > 1e-8

        float wgt = 1.0f; // w = mask ? clamp01(mask) : 1.0f
        if (mask_opt != nullptr) {
            const float m = mask_opt[p];
            if (!isfinite(m)) continue;
            wgt = fdit_clamp01(m);
        }
        if (!(wgt > 0.0f)) continue; // unlit weights carry no directional evidence

        const float r = rgb[3 * p];
        const float g = rgb[3 * p + 1];
        const float b = rgb[3 * p + 2];
        if (!isfinite(r) || !isfinite(g) || !isfinite(b)) continue; // non-finite RGB => pixel skipped entirely

        float luma_raw;
        if (input_is_linear != 0) {
            luma_raw = 0.2126f * r + 0.7152f * g + 0.0722f * b;
        } else {
            luma_raw = 0.2126f * fdit_srgb_to_linear(r) + 0.7152f * fdit_srgb_to_linear(g) + 0.0722f * fdit_srgb_to_linear(b);
        }
        const float luma = fmaxf(luma_raw, 0.0f); // clamp luma >= 0

        const float inv_len = 1.0f / sqrtf(len2); // normalize N before accumulating
        const double ux = (double)(nx * inv_len);
        const double uy = (double)(ny * inv_len);
        const double uz = (double)(nz * inv_len);
        if (luma > 1e-6f) { // unlit pixels carry no directional evidence: skip A/b accumulation entirely
            const double wd = (double)wgt;         // A is weighted by w alone: (w*N*N^T)
            const double q = wd * (double)luma;    // b is weighted by the lit weight w*luma: (w*luma*N)
            a00 += wd * (ux * ux); a01 += wd * (ux * uy); a02 += wd * (ux * uz);
            a10 += wd * (uy * ux); a11 += wd * (uy * uy); a12 += wd * (uy * uz);
            a20 += wd * (uz * ux); a21 += wd * (uz * uy); a22 += wd * (uz * uz);
            bx += q * ux; by += q * uy; bz += q * uz;
            rq += q;
        }
        rl += (double)luma;
        rv += 1.0;
    }

    // Block-level parallel shared-memory tree reduction (log2(blockDim) levels instead of a serial
    // per-slot scan), then ONE atomicAdd per slot per block.
    __shared__ double s_red[kFdFitAccumSlots * kFdFitThreads]; // 15*256*8B = 30 KB, under the static smem cap
    const int tid = threadIdx.x;
    s_red[tid * kFdFitAccumSlots + 0] = a00;
    s_red[tid * kFdFitAccumSlots + 1] = a01;
    s_red[tid * kFdFitAccumSlots + 2] = a02;
    s_red[tid * kFdFitAccumSlots + 3] = a10;
    s_red[tid * kFdFitAccumSlots + 4] = a11;
    s_red[tid * kFdFitAccumSlots + 5] = a12;
    s_red[tid * kFdFitAccumSlots + 6] = a20;
    s_red[tid * kFdFitAccumSlots + 7] = a21;
    s_red[tid * kFdFitAccumSlots + 8] = a22;
    s_red[tid * kFdFitAccumSlots + 9] = bx;
    s_red[tid * kFdFitAccumSlots + 10] = by;
    s_red[tid * kFdFitAccumSlots + 11] = bz;
    s_red[tid * kFdFitAccumSlots + 12] = rq;
    s_red[tid * kFdFitAccumSlots + 13] = rl;
    s_red[tid * kFdFitAccumSlots + 14] = rv;
    __syncthreads();
    for (int sstep = blockDim.x >> 1; sstep > 0; sstep >>= 1) {
        if ((int)tid < sstep) {
#pragma unroll
            for (int k = 0; k < kFdFitAccumSlots; ++k) {
                s_red[tid * kFdFitAccumSlots + k] += s_red[(tid + sstep) * kFdFitAccumSlots + k];
            }
        }
        __syncthreads();
    }
    if (tid < kFdFitAccumSlots) {
        atomicAdd(&g_fdit_fit_accum[tid], s_red[tid]); // row 0 holds the per-slot totals after the tree
    }
}

// ---------------------------------------------------------------------------
// FD-W31h Speed-of-Light fit kernel: identical validity/skip logic and output slots as the legacy
// kernel above, but with the hardware MUFU split-exponent sRGB decode, rsqrtf(len2) normalization,
// FP32 chunked accumulation (12 symmetric FP32 slots flushed into FP64 totals every 64 pixels --
// consumer sm_120 FP64 throughput is 1/64 of FP32, so per-pixel FP64 FMA chains are the bottleneck),
// and a hoisted warp-shuffle reduction (__shfl_down_sync ALWAYS outside conditionals so every active
// lane participates in every round) into compact SMEM (one row of 15 slot totals per warp = 960 B)
// followed by ONE atomicAdd per slot per CTA. The host caps the grid-stride at <= 256 blocks to keep
// FP64 atomic contention low at 26 MP.
// ---------------------------------------------------------------------------
static __global__ void fdit_fit_key_light_sol_kernel(const float* __restrict__ rgb,
                                                     const float* __restrict__ normals,
                                                     const float* __restrict__ mask_opt,
                                                     int width, int height, int input_is_linear) {
    const long long total = (long long)width * (long long)height;
    const long long stride = (long long)gridDim.x * (long long)blockDim.x;

    double a00 = 0.0, a01 = 0.0, a02 = 0.0; // A = sum(w * N_hat * N_hat^T), row-major
    double a10 = 0.0, a11 = 0.0, a12 = 0.0;
    double a20 = 0.0, a21 = 0.0, a22 = 0.0;
    double bx = 0.0, by = 0.0, bz = 0.0; // b = sum(q * N_hat), q = w * luma
    double rq = 0.0;                     // sum(q)
    double rl = 0.0;                     // sum(luma)
    double rv = 0.0;                     // valid pixel count

    // 12 symmetric FP32 chunk accumulators (A is symmetric: a10==a01, a20==a02, a21==a12) flushed
    // into the FP64 totals every kFdFitChunkPx pixels.
    float f_a00 = 0.0f, f_a01 = 0.0f, f_a02 = 0.0f, f_a11 = 0.0f, f_a12 = 0.0f, f_a22 = 0.0f;
    float f_bx = 0.0f, f_by = 0.0f, f_bz = 0.0f;
    float f_rq = 0.0f, f_rl = 0.0f, f_rv = 0.0f;
    int chunk_px = 0;

    for (long long p = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x; p < total; p += stride) {
        const float nx = normals[3 * p];
        const float ny = normals[3 * p + 1];
        const float nz = normals[3 * p + 2];
        if (!isfinite(nx) || !isfinite(ny) || !isfinite(nz)) continue;
        const float len2 = nx * nx + ny * ny + nz * nz;
        if (!(isfinite(len2) && len2 > 1e-8f)) continue; // require finite norm(N)^2 > 1e-8

        float wgt = 1.0f; // w = mask ? clamp01(mask) : 1.0f
        if (mask_opt != nullptr) {
            const float m = mask_opt[p];
            if (!isfinite(m)) continue;
            wgt = fdit_clamp01(m);
        }
        if (!(wgt > 0.0f)) continue; // unlit weights carry no directional evidence

        const float r = rgb[3 * p];
        const float g = rgb[3 * p + 1];
        const float b = rgb[3 * p + 2];
        if (!isfinite(r) || !isfinite(g) || !isfinite(b)) continue; // non-finite RGB => pixel skipped entirely

        float luma_raw;
        if (input_is_linear != 0) {
            luma_raw = 0.2126f * r + 0.7152f * g + 0.0722f * b;
        } else {
            luma_raw = 0.2126f * fdit_srgb_to_linear_sol(r) + 0.7152f * fdit_srgb_to_linear_sol(g) + 0.0722f * fdit_srgb_to_linear_sol(b);
        }
        const float luma = fmaxf(luma_raw, 0.0f); // clamp luma >= 0

        const float inv_len = rsqrtf(len2); // hardware MUFU reciprocal sqrt replaces libm 1/sqrtf
        const float ux = nx * inv_len;      // identical float product as the legacy (double)(nx*inv_len)
        const float uy = ny * inv_len;
        const float uz = nz * inv_len;
        if (luma > 1e-6f) { // unlit pixels carry no directional evidence: skip A/b accumulation entirely
            const float wd = wgt;          // A is weighted by w alone: (w*N*N^T)
            const float q = wd * luma;     // b is weighted by the lit weight w*luma: (w*luma*N)
            f_a00 += wd * (ux * ux); f_a01 += wd * (ux * uy); f_a02 += wd * (ux * uz);
            f_a11 += wd * (uy * uy); f_a12 += wd * (uy * uz);
            f_a22 += wd * (uz * uz);
            f_bx += q * ux; f_by += q * uy; f_bz += q * uz;
            f_rq += q;
        }
        f_rl += luma;
        f_rv += 1.0f;
        if (++chunk_px == kFdFitChunkPx) { // flush the FP32 chunk into the FP64 totals and reset
            a00 += (double)f_a00; a01 += (double)f_a01; a10 += (double)f_a01;
            a02 += (double)f_a02; a20 += (double)f_a02;
            a11 += (double)f_a11; a12 += (double)f_a12; a21 += (double)f_a12;
            a22 += (double)f_a22;
            bx += (double)f_bx; by += (double)f_by; bz += (double)f_bz;
            rq += (double)f_rq;
            rl += (double)f_rl;
            rv += (double)f_rv;
            f_a00 = f_a01 = f_a02 = f_a11 = f_a12 = f_a22 = 0.0f;
            f_bx = f_by = f_bz = f_rq = f_rl = f_rv = 0.0f;
            chunk_px = 0;
        }
    }
    if (chunk_px != 0) { // tail flush: the partial chunk still carries real evidence
        a00 += (double)f_a00; a01 += (double)f_a01; a10 += (double)f_a01;
        a02 += (double)f_a02; a20 += (double)f_a02;
        a11 += (double)f_a11; a12 += (double)f_a12; a21 += (double)f_a12;
        a22 += (double)f_a22;
        bx += (double)f_bx; by += (double)f_by; bz += (double)f_bz;
        rq += (double)f_rq;
        rl += (double)f_rl;
        rv += (double)f_rv;
    }

    // Warp-level reduction: EVERY __shfl_down_sync below is hoisted outside conditionals so all 32
    // lanes of every active warp participate in every round (blockDim is always a multiple of 32).
    double v0 = a00, v1 = a01, v2 = a02, v3 = a10, v4 = a11, v5 = a12, v6 = a20, v7 = a21, v8 = a22;
    double v9 = bx, v10 = by, v11 = bz, v12 = rq, v13 = rl, v14 = rv;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v0 += __shfl_down_sync(0xFFFFFFFFu, v0, off);
        v1 += __shfl_down_sync(0xFFFFFFFFu, v1, off);
        v2 += __shfl_down_sync(0xFFFFFFFFu, v2, off);
        v3 += __shfl_down_sync(0xFFFFFFFFu, v3, off);
        v4 += __shfl_down_sync(0xFFFFFFFFu, v4, off);
        v5 += __shfl_down_sync(0xFFFFFFFFu, v5, off);
        v6 += __shfl_down_sync(0xFFFFFFFFu, v6, off);
        v7 += __shfl_down_sync(0xFFFFFFFFu, v7, off);
        v8 += __shfl_down_sync(0xFFFFFFFFu, v8, off);
        v9 += __shfl_down_sync(0xFFFFFFFFu, v9, off);
        v10 += __shfl_down_sync(0xFFFFFFFFu, v10, off);
        v11 += __shfl_down_sync(0xFFFFFFFFu, v11, off);
        v12 += __shfl_down_sync(0xFFFFFFFFu, v12, off);
        v13 += __shfl_down_sync(0xFFFFFFFFu, v13, off);
        v14 += __shfl_down_sync(0xFFFFFFFFu, v14, off);
    }

    // Compact SMEM: one row of 15 slot totals per warp (8 warps * 15 slots * 8 B = 960 B), then ONE
    // atomicAdd per slot per CTA over the warp rows.
    __shared__ double s_warp[8 * kFdFitAccumSlots];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) {
        s_warp[warp * kFdFitAccumSlots + 0] = v0;
        s_warp[warp * kFdFitAccumSlots + 1] = v1;
        s_warp[warp * kFdFitAccumSlots + 2] = v2;
        s_warp[warp * kFdFitAccumSlots + 3] = v3;
        s_warp[warp * kFdFitAccumSlots + 4] = v4;
        s_warp[warp * kFdFitAccumSlots + 5] = v5;
        s_warp[warp * kFdFitAccumSlots + 6] = v6;
        s_warp[warp * kFdFitAccumSlots + 7] = v7;
        s_warp[warp * kFdFitAccumSlots + 8] = v8;
        s_warp[warp * kFdFitAccumSlots + 9] = v9;
        s_warp[warp * kFdFitAccumSlots + 10] = v10;
        s_warp[warp * kFdFitAccumSlots + 11] = v11;
        s_warp[warp * kFdFitAccumSlots + 12] = v12;
        s_warp[warp * kFdFitAccumSlots + 13] = v13;
        s_warp[warp * kFdFitAccumSlots + 14] = v14;
    }
    __syncthreads();
    if (tid < kFdFitAccumSlots) {
        double s = 0.0;
#pragma unroll
        for (int wrow = 0; wrow < 8; ++wrow) s += s_warp[wrow * kFdFitAccumSlots + tid];
        atomicAdd(&g_fdit_fit_accum[tid], s); // single atomic per slot per CTA
    }
}

// ---------------------------------------------------------------------------
// Fused mask kernel: single pass over pixels writing up to four outputs. No sync, no allocation => CUDA-Graph safe.
// ---------------------------------------------------------------------------
static __global__ void fdit_light_masks_kernel(const float* __restrict__ normals,
                                               const float* __restrict__ depth_opt,
                                               float* __restrict__ key_out,
                                               float* __restrict__ core_out,
                                               float* __restrict__ rim_out,
                                               float* __restrict__ band_out,
                                               int width, int height,
                                               float lx, float ly, float lz,
                                               float key_power, float core_lo, float core_hi,
                                               float rim_power, float depth_center_m, float depth_half_width_m,
                                               float depth_softness_m, float mask_gamma) {
    const long long total = (long long)width * (long long)height;
    const long long stride = (long long)gridDim.x * (long long)blockDim.x;
    for (long long p = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x; p < total; p += stride) {
        const float nx = normals[3 * p];
        const float ny = normals[3 * p + 1];
        const float nz = normals[3 * p + 2];

        bool normal_ok = false;
        float ux = 0.0f, uy = 0.0f, uz = 0.0f;
        if (isfinite(nx) && isfinite(ny) && isfinite(nz)) {
            const float len2 = nx * nx + ny * ny + nz * nz;
            if (isfinite(len2) && len2 > 1e-8f) { // finite norm(N)^2 > 1e-8
                const float inv_len = 1.0f / sqrtf(len2);
                ux = nx * inv_len;
                uy = ny * inv_len;
                uz = nz * inv_len;
                normal_ok = true;
            }
        }

        if (!normal_ok) {
            // Non-finite or degenerate normal: zero the normal-based masks. Depth band depends only on z and is computed below.
            if (key_out != nullptr) key_out[p] = 0.0f;
            if (core_out != nullptr) core_out[p] = 0.0f;
            if (rim_out != nullptr) rim_out[p] = 0.0f;
        } else {
            const float ndotl = fminf(fmaxf(ux * lx + uy * ly + uz * lz, -1.0f), 1.0f);

            // Key-facing: pow(max(N.L, 0), key_power)
            const float key = powf(fmaxf(ndotl, 0.0f), key_power);

            // Core-shadow: smooth bump peaking across the turning shadow [core_lo, core_hi]
            const float mid = 0.5f * (core_lo + core_hi);
            const float halfw = 0.5f * (core_hi - core_lo);
            const float t = fdit_clamp01(1.0f - fabsf(ndotl - mid) / fmaxf(halfw, 1e-4f));
            const float core = t * t * (3.0f - 2.0f * t);

            // Fresnel-Rim: pow(1 - |N.V|, rim_power), V = (0, 0, 1)
            const float rim = powf(fdit_clamp01(1.0f - fabsf(uz)), rim_power);

            // Apply pow(clamp01(m), mask_gamma) before storing each non-NULL output.
            if (key_out != nullptr) key_out[p] = powf(fdit_clamp01(key), mask_gamma);
            if (core_out != nullptr) core_out[p] = powf(fdit_clamp01(core), mask_gamma);
            if (rim_out != nullptr) rim_out[p] = powf(fdit_clamp01(rim), mask_gamma);
        }

        if (band_out != nullptr) {
            // depth_opt is guaranteed non-NULL here by the host-side guard.
            const float z = depth_opt[p];
            float band = 0.0f;
            if (isfinite(z) && z > 0.0f) { // finite positive metric depth only
                const float dist = fabsf(z - depth_center_m);
                const float s = fdit_clamp01((dist - depth_half_width_m) / depth_softness_m); // smoothstep(hw, hw+soft, dist)
                band = 1.0f - s * s * (3.0f - 2.0f * s);
            } else { // non-finite or z <= 0 -> 0.0f
                band = 0.0f;
            }
            band_out[p] = powf(fdit_clamp01(band), mask_gamma);
        }
    }
}

// ---------------------------------------------------------------------------
// FD-W31h Speed-of-Light fused mask kernel: identical NaN/Inf sanitization, clamping and output
// semantics as the legacy kernel above, but with rsqrtf(len2), hardware MUFU __powf, the fused
// exponent identity pow(pow(x, p), gamma) -> __powf(x, p*gamma) (halving the pow count on key/rim),
// a uniform zero-gamma-pow branch for mask_gamma == 1.0f, and per-output compute skips when the
// corresponding output pointer is NULL. Still zero-sync / zero-malloc => CUDA-Graph capture/replay safe.
// ---------------------------------------------------------------------------
static __global__ void fdit_light_masks_sol_kernel(const float* __restrict__ normals,
                                                   const float* __restrict__ depth_opt,
                                                   float* __restrict__ key_out,
                                                   float* __restrict__ core_out,
                                                   float* __restrict__ rim_out,
                                                   float* __restrict__ band_out,
                                                   int width, int height,
                                                   float lx, float ly, float lz,
                                                   float key_power, float core_lo, float core_hi,
                                                   float rim_power, float depth_center_m, float depth_half_width_m,
                                                   float depth_softness_m, float mask_gamma) {
    const long long total = (long long)width * (long long)height;
    const long long stride = (long long)gridDim.x * (long long)blockDim.x;
    const bool gamma_one = (mask_gamma == 1.0f); // uniform branch: gamma == 1.0f costs zero gamma pows
    for (long long p = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x; p < total; p += stride) {
        const float nx = normals[3 * p];
        const float ny = normals[3 * p + 1];
        const float nz = normals[3 * p + 2];

        bool normal_ok = false;
        float ux = 0.0f, uy = 0.0f, uz = 0.0f;
        if (isfinite(nx) && isfinite(ny) && isfinite(nz)) {
            const float len2 = nx * nx + ny * ny + nz * nz;
            if (isfinite(len2) && len2 > 1e-8f) { // finite norm(N)^2 > 1e-8
                const float inv_len = rsqrtf(len2); // hardware MUFU reciprocal sqrt replaces libm 1/sqrtf
                ux = nx * inv_len;
                uy = ny * inv_len;
                uz = nz * inv_len;
                normal_ok = true;
            }
        }

        if (!normal_ok) {
            // Non-finite or degenerate normal: zero the normal-based masks. Depth band depends only on z and is computed below.
            if (key_out != nullptr) key_out[p] = 0.0f;
            if (core_out != nullptr) core_out[p] = 0.0f;
            if (rim_out != nullptr) rim_out[p] = 0.0f;
        } else {
            const float ndotl = fminf(fmaxf(ux * lx + uy * ly + uz * lz, -1.0f), 1.0f);

            // Key-facing: legacy pow(pow(max(N.L,0), key_power), gamma) fused to one MUFU pow with the
            // product exponent; max(N.L,0) already lies in [0,1] so the legacy clamp01 is an identity.
            if (key_out != nullptr) { // skip the key pow entirely when the output is NULL
                const float base = fmaxf(ndotl, 0.0f);
                key_out[p] = gamma_one ? __powf(base, key_power) : __powf(base, key_power * mask_gamma);
            }

            // Core-shadow: smooth bump peaking across the turning shadow [core_lo, core_hi]; the bump
            // already lies in [0,1] so the legacy clamp01 is an identity and gamma == 1 needs no pow.
            if (core_out != nullptr) { // skip the core bump entirely when the output is NULL
                const float mid = 0.5f * (core_lo + core_hi);
                const float halfw = 0.5f * (core_hi - core_lo);
                const float t = fdit_clamp01(1.0f - fabsf(ndotl - mid) / fmaxf(halfw, 1e-4f));
                const float core = t * t * (3.0f - 2.0f * t);
                core_out[p] = gamma_one ? core : __powf(core, mask_gamma);
            }

            // Fresnel-Rim: legacy pow(pow(1 - |N.V|, rim_power), gamma) fused to one MUFU pow with the
            // product exponent; the clamped base already lies in [0,1].
            if (rim_out != nullptr) { // skip the rim pow entirely when the output is NULL
                const float base = fdit_clamp01(1.0f - fabsf(uz));
                rim_out[p] = gamma_one ? __powf(base, rim_power) : __powf(base, rim_power * mask_gamma);
            }
        }

        if (band_out != nullptr) { // skip the whole depth-band chain when the output is NULL
            // depth_opt is guaranteed non-NULL here by the host-side guard.
            const float z = depth_opt[p];
            float band = 0.0f;
            if (isfinite(z) && z > 0.0f) { // finite positive metric depth only
                const float dist = fabsf(z - depth_center_m);
                const float s = fdit_clamp01((dist - depth_half_width_m) / depth_softness_m); // smoothstep(hw, hw+soft, dist)
                band = 1.0f - s * s * (3.0f - 2.0f * s);
            } else { // non-finite or z <= 0 -> 0.0f
                band = 0.0f;
            }
            band_out[p] = gamma_one ? band : __powf(band, mask_gamma); // band already lies in [0,1]
        }
    }
}

// ---------------------------------------------------------------------------
// Host-side solver for the key-light LS system A L = b (A row-major flat [9]).
// Gaussian elimination with partial pivoting; singularity is detected against a
// scale-relative threshold so it behaves across magnitudes. Returns false on a
// singular/ill-conditioned system or a non-finite/degenerate solution; on success
// out receives the unit-normalized direction.
// ---------------------------------------------------------------------------
static bool fdit_solve_3x3(const double A[9], const double b[3], double out[3]) {
    double m[3][4];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) m[r][c] = A[r * 3 + c];
        m[r][3] = b[r];
    }
    double scale = 0.0;
    for (int i = 0; i < 9; ++i) scale = fmax(scale, fabs(A[i]));
    if (!(scale > 0.0)) return false; // all-zero A => no structure to solve against
    for (int c = 0; c < 3; ++c) {
        int piv = c;
        for (int r = c + 1; r < 3; ++r) if (fabs(m[r][c]) > fabs(m[piv][c])) piv = r;
        if (!(fabs(m[piv][c]) > 1e-12 * scale)) return false; // singular / ill-conditioned pivot
        if (piv != c) { for (int k = 0; k < 4; ++k) { const double t = m[c][k]; m[c][k] = m[piv][k]; m[piv][k] = t; } }
        for (int r = c + 1; r < 3; ++r) {
            const double f = m[r][c] / m[c][c];
            for (int k = c; k < 4; ++k) m[r][k] -= f * m[c][k];
        }
    }
    double x[3] = {0.0, 0.0, 0.0};
    for (int r = 2; r >= 0; --r) {
        double s = m[r][3];
        for (int k = r + 1; k < 3; ++k) s -= m[r][k] * x[k];
        x[r] = s / m[r][r];
        if (!isfinite(x[r])) return false;
    }
    const double nlen = sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
    if (!(nlen > 1e-12)) return false; // degenerate solution
    out[0] = x[0] / nlen; out[1] = x[1] / nlen; out[2] = x[2] / nlen; // emitted as a unit direction
    return true;
}

// ---------------------------------------------------------------------------
// C ABI exports.
// ---------------------------------------------------------------------------

FDIT_API void fdit_normal_masks_default_config(FditNormalMasksConfig* out_cfg) {
    if (out_cfg == nullptr) return; // NULL-safe no-op

    double lx = 0.35, ly = -0.45, lz = 0.82; // normalized on host per spec
    const double inv = 1.0 / sqrt(lx * lx + ly * ly + lz * lz);
    out_cfg->light_dir[0] = (float)(lx * inv);
    out_cfg->light_dir[1] = (float)(ly * inv);
    out_cfg->light_dir[2] = (float)(lz * inv);
    out_cfg->key_power = 1.35f;
    out_cfg->core_lo = -0.25f;
    out_cfg->core_hi = 0.30f;
    out_cfg->rim_power = 2.5f;
    out_cfg->depth_center_m = 2.0f;
    out_cfg->depth_half_width_m = 0.75f;
    out_cfg->depth_softness_m = 0.35f;
    out_cfg->mask_gamma = 1.0f;
    out_cfg->input_is_linear = 1; // linear by default unless stated otherwise
}

FDIT_API int32_t fdit_normal_fit_key_light_f32(const float* d_rgb_hwc, const float* d_normal_hw3, const float* d_mask_hw_opt, int32_t width, int32_t height, int32_t input_is_linear, FditKeyLightResult* out_result, cudaStream_t stream) {
    if (d_rgb_hwc == nullptr || d_normal_hw3 == nullptr || out_result == nullptr) return -1;
    if (width <= 0 || height <= 0) return -2;
    if ((int64_t)width * (int64_t)height > (INT64_MAX / 12)) return -2; // overflow guard for byte/element addressing
    if (input_is_linear != 0 && input_is_linear != 1) return -2;
    if (!fdit_ptr_aligned4(d_rgb_hwc) || !fdit_ptr_aligned4(d_normal_hw3)) return -2;
    if (d_mask_hw_opt != nullptr && !fdit_ptr_aligned4(d_mask_hw_opt)) return -2;

    // Zero the compact static __device__ accumulator before launching.
    int rc_cuda = fdit_cuda_checked(cudaMemcpyToSymbolAsync(g_fdit_fit_accum, kFdFitZero, sizeof(kFdFitZero), 0, cudaMemcpyHostToDevice, stream), "cudaMemcpyToSymbolAsync(fit zero)");
    if (rc_cuda != 0) return rc_cuda;

    // Dynamic per-call legacy rollback: FDIT_NORMAL_MASKS_LEGACY=1 is read on EVERY call (never cached)
    // and runs the untouched W18b legacy kernel; anything else takes the W31h Speed-of-Light path.
    const bool legacy_path = fdit_legacy_env_on();

    const int threads = kFdFitThreads;
    long long total = (long long)width * (long long)height;
    unsigned blocks = (unsigned)((total + (long long)threads - 1) / (long long)threads);
    if (blocks == 0u) blocks = 1u;
    if (legacy_path) {
        if (blocks > 256u) blocks = 256u; // legacy grid cap preserved verbatim for honest ABBA benchmarking
        fdit_fit_key_light_kernel<<<blocks, threads, 0, stream>>>(d_rgb_hwc, d_normal_hw3, d_mask_hw_opt, width, height, input_is_linear);
    } else {
        if (blocks > 256u) blocks = 256u; // SoL grid cap: few CTAs keep the per-slot FP64 atomics cheap at 26 MP
        fdit_fit_key_light_sol_kernel<<<blocks, threads, 0, stream>>>(d_rgb_hwc, d_normal_hw3, d_mask_hw_opt, width, height, input_is_linear);
    }
    rc_cuda = fdit_cuda_checked(cudaGetLastError(), "fit kernel launch");
    if (rc_cuda != 0) return rc_cuda;

    double acc[16] = {0.0}; // pre-zeroed so a failed readback still yields defined values
    rc_cuda = fdit_cuda_checked(cudaMemcpyFromSymbolAsync(acc, g_fdit_fit_accum, sizeof(acc), 0, cudaMemcpyDeviceToHost, stream), "cudaMemcpyFromSymbolAsync(fit readback)");
    if (rc_cuda != 0) return rc_cuda;
    rc_cuda = fdit_cuda_checked(cudaStreamSynchronize(stream), "cudaStreamSynchronize(fit)");
    if (rc_cuda != 0) return rc_cuda;

    // Slots: [0..8] A row-major, [9..11] b = sum(w*luma*N_hat), [12] sum_q, [13] sum_luma, [14] valid count.
    const double bx = acc[9], by = acc[10], bz = acc[11];
    const double sum_q = acc[12]; // sum(w * luma)
    const double sum_luma = acc[13];
    long long vp_ll = (long long)acc[14];

    // Direction solves the weighted LS system (sum w*N*N^T) L = sum (w*luma)*N on the host;
    // degenerate evidence falls back to +Z with zero confidence.
    const double bb[3] = {bx, by, bz};
    double dir[3] = {0.0, 0.0, 1.0}; // fallback direction with zero confidence
    const double bnlen = sqrt(bx * bx + by * by + bz * bz);
    bool solved = false;
    if (bnlen >= 1e-8) {
        double sol[3] = {0.0, 0.0, 0.0};
        solved = fdit_solve_3x3(&acc[0], bb, sol);
        if (solved) { dir[0] = sol[0]; dir[1] = sol[1]; dir[2] = sol[2]; } // solver emits a unit-normalized direction
    }

    out_result->light_dir[0] = (float)dir[0];
    out_result->light_dir[1] = (float)dir[1];
    out_result->light_dir[2] = (float)dir[2];
    if (!solved) {
        out_result->confidence = 0.0f; // degenerate evidence: no directional claim
    } else {
        double conf = bnlen / fmax(sum_q, 1e-8); // confidence = clamp01(norm(b)) / max(sum_q, 1e-8))
        conf = fmin(fmax(conf, 0.0), 1.0);
        out_result->confidence = (float)conf;
    }

    if (vp_ll > (long long)INT32_MAX) vp_ll = (long long)INT32_MAX; // clamp to int32 range
    out_result->valid_pixels = (int32_t)vp_ll;
    out_result->mean_luma = (vp_ll > 0) ? (float)(sum_luma / (double)vp_ll) : 0.0f;

    return 0;
}

FDIT_API int32_t fdit_normal_light_masks_f32(const float* d_normal_hw3, const float* d_depth_hw_opt, float* d_key_mask_hw_opt, float* d_core_shadow_hw_opt, float* d_rim_mask_hw_opt, float* d_depth_band_hw_opt, int32_t width, int32_t height, const FditNormalMasksConfig* cfg, cudaStream_t stream) {
    if (d_normal_hw3 == nullptr || cfg == nullptr) return -1;
    if (d_key_mask_hw_opt == nullptr && d_core_shadow_hw_opt == nullptr && d_rim_mask_hw_opt == nullptr && d_depth_band_hw_opt == nullptr) return -1; // at least one output required
    if (width <= 0 || height <= 0) return -2;
    if ((int64_t)width * (int64_t)height > (INT64_MAX / 12)) return -2; // overflow guard for byte/element addressing
    if (d_depth_band_hw_opt != nullptr && d_depth_hw_opt == nullptr) return -1; // depth band requires a depth buffer

    // Alignment guards on every non-NULL pointer.
    if (!fdit_ptr_aligned4(d_normal_hw3)) return -2;
    if (d_depth_hw_opt != nullptr && !fdit_ptr_aligned4(d_depth_hw_opt)) return -2;
    if (d_key_mask_hw_opt != nullptr && !fdit_ptr_aligned4(d_key_mask_hw_opt)) return -2;
    if (d_core_shadow_hw_opt != nullptr && !fdit_ptr_aligned4(d_core_shadow_hw_opt)) return -2;
    if (d_rim_mask_hw_opt != nullptr && !fdit_ptr_aligned4(d_rim_mask_hw_opt)) return -2;
    if (d_depth_band_hw_opt != nullptr && !fdit_ptr_aligned4(d_depth_band_hw_opt)) return -2;

    // Config validation: every field finite and within its documented range. The !(x >= lo && x <= hi) form rejects NaN as well.
    const float l0 = cfg->light_dir[0], l1 = cfg->light_dir[1], l2 = cfg->light_dir[2];
    if (!isfinite(l0) || !isfinite(l1) || !isfinite(l2)) return -2;
    const float lnorm2 = l0 * l0 + l1 * l1 + l2 * l2;
    if (!(isfinite(lnorm2) && lnorm2 > 0.0f)) return -2; // zero OR overflowed (non-finite) light_dir norm rejected
    if (!(cfg->key_power >= 0.5f && cfg->key_power <= 4.0f)) return -2;
    if (!(cfg->core_lo >= -1.0f && cfg->core_lo <= 0.5f)) return -2;
    if (!(cfg->core_hi > cfg->core_lo && cfg->core_hi <= 0.9f)) return -2; // core_hi in (core_lo .. 0.9]
    if (!(cfg->rim_power >= 0.5f && cfg->rim_power <= 6.0f)) return -2;
    if (!(cfg->depth_center_m >= 0.01f && cfg->depth_center_m <= 500.0f)) return -2;
    if (!(cfg->depth_half_width_m >= 0.01f && cfg->depth_half_width_m <= 200.0f)) return -2;
    if (!(cfg->depth_softness_m >= 0.005f && cfg->depth_softness_m <= 100.0f)) return -2;
    if (!(cfg->mask_gamma >= 0.25f && cfg->mask_gamma <= 4.0f)) return -2;
    if (cfg->input_is_linear != 0 && cfg->input_is_linear != 1) return -2; // input_is_linear must be {0 = sRGB, 1 = linear}

    // Overlap guards: any output overlapping an input or another output is rejected. Byte spans computed with uintptr_t per spec.
    const size_t pix = (size_t)((int64_t)width * (int64_t)height); // width/height validated > 0 and product bounded by the overflow guard above
    const size_t bytes_normal = pix * 3u * sizeof(float);
    const size_t bytes_depth = pix * sizeof(float);
    const size_t bytes_mask = pix * sizeof(float);

    uintptr_t obuf[4];
    size_t osz[4];
    int ocnt = 0;
    if (d_key_mask_hw_opt != nullptr) { obuf[ocnt] = reinterpret_cast<uintptr_t>(d_key_mask_hw_opt); osz[ocnt] = bytes_mask; ++ocnt; }
    if (d_core_shadow_hw_opt != nullptr) { obuf[ocnt] = reinterpret_cast<uintptr_t>(d_core_shadow_hw_opt); osz[ocnt] = bytes_mask; ++ocnt; }
    if (d_rim_mask_hw_opt != nullptr) { obuf[ocnt] = reinterpret_cast<uintptr_t>(d_rim_mask_hw_opt); osz[ocnt] = bytes_mask; ++ocnt; }
    if (d_depth_band_hw_opt != nullptr) { obuf[ocnt] = reinterpret_cast<uintptr_t>(d_depth_band_hw_opt); osz[ocnt] = bytes_mask; ++ocnt; }

    const uintptr_t normal_start = reinterpret_cast<uintptr_t>(d_normal_hw3);
    for (int i = 0; i < ocnt; ++i) {
        if (fdit_ranges_overlap(obuf[i], osz[i], normal_start, bytes_normal)) return -2; // output overlaps normal input
        if (d_depth_hw_opt != nullptr) {
            const uintptr_t depth_start = reinterpret_cast<uintptr_t>(d_depth_hw_opt);
            if (fdit_ranges_overlap(obuf[i], osz[i], depth_start, bytes_depth)) return -2; // output overlaps depth input
        }
        for (int j = i + 1; j < ocnt; ++j) {
            if (fdit_ranges_overlap(obuf[i], osz[i], obuf[j], osz[j])) return -2; // outputs overlap each other
        }
    }

    // Normalize the key-light direction on the host (guard guarantees finite, non-zero norm). Kernel stays pure element-wise => graph safe.
    const float linv = 1.0f / sqrtf(lnorm2);
    const float lx = l0 * linv, ly = l1 * linv, lz = l2 * linv;

    // Dynamic per-call legacy rollback: FDIT_NORMAL_MASKS_LEGACY=1 is read on EVERY call (never cached)
    // and runs the untouched W18b legacy kernel; anything else takes the W31h Speed-of-Light path.
    const bool legacy_path = fdit_legacy_env_on();

    const int threads = 256;
    unsigned blocks = (unsigned)((pix + (size_t)threads - 1) / (size_t)threads);
    if (blocks == 0u) blocks = 1u;
    if (blocks > (1u << 20)) blocks = (1u << 20); // grid-stride loop handles any remainder

    if (legacy_path) {
        fdit_light_masks_kernel<<<blocks, threads, 0, stream>>>(d_normal_hw3, d_depth_hw_opt, d_key_mask_hw_opt, d_core_shadow_hw_opt, d_rim_mask_hw_opt, d_depth_band_hw_opt, width, height, lx, ly, lz, cfg->key_power, cfg->core_lo, cfg->core_hi, cfg->rim_power, cfg->depth_center_m, cfg->depth_half_width_m, cfg->depth_softness_m, cfg->mask_gamma);
    } else {
        fdit_light_masks_sol_kernel<<<blocks, threads, 0, stream>>>(d_normal_hw3, d_depth_hw_opt, d_key_mask_hw_opt, d_core_shadow_hw_opt, d_rim_mask_hw_opt, d_depth_band_hw_opt, width, height, lx, ly, lz, cfg->key_power, cfg->core_lo, cfg->core_hi, cfg->rim_power, cfg->depth_center_m, cfg->depth_half_width_m, cfg->depth_softness_m, cfg->mask_gamma);
    }
    const int rc_cuda = fdit_cuda_checked(cudaGetLastError(), "masks kernel launch");
    if (rc_cuda != 0) return rc_cuda;

    return 0; // ZERO sync: fully CUDA-Graph capture/replay safe.
}
