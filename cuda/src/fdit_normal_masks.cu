// fdit_normal_masks.cu -- Wave FD-W18b implementation. Zero cudaMalloc inside the API surface; the mask generator is a single fused grid-stride kernel with no synchronization (CUDA-Graph safe); the key-light fitter uses a compact static __device__ accumulator read back via cudaMemcpyFromSymbolAsync + cudaStreamSynchronize.

#include "fdit_normal_masks.h"

#include <cuda_runtime.h>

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

    const int threads = kFdFitThreads;
    long long total = (long long)width * (long long)height;
    unsigned blocks = (unsigned)((total + (long long)threads - 1) / (long long)threads);
    if (blocks == 0u) blocks = 1u;
    if (blocks > 256u) blocks = 256u; // cap the grid: the grid-stride loop covers the remainder, and few blocks keep the per-block smem tree reduce + FP64 atomics cheap at 26 MP

    fdit_fit_key_light_kernel<<<blocks, threads, 0, stream>>>(d_rgb_hwc, d_normal_hw3, d_mask_hw_opt, width, height, input_is_linear);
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

    const int threads = 256;
    unsigned blocks = (unsigned)((pix + (size_t)threads - 1) / (size_t)threads);
    if (blocks == 0u) blocks = 1u;
    if (blocks > (1u << 20)) blocks = (1u << 20); // grid-stride loop handles any remainder

    fdit_light_masks_kernel<<<blocks, threads, 0, stream>>>(d_normal_hw3, d_depth_hw_opt, d_key_mask_hw_opt, d_core_shadow_hw_opt, d_rim_mask_hw_opt, d_depth_band_hw_opt, width, height, lx, ly, lz, cfg->key_power, cfg->core_lo, cfg->core_hi, cfg->rim_power, cfg->depth_center_m, cfg->depth_half_width_m, cfg->depth_softness_m, cfg->mask_gamma);
    const int rc_cuda = fdit_cuda_checked(cudaGetLastError(), "masks kernel launch");
    if (rc_cuda != 0) return rc_cuda;

    return 0; // ZERO sync: fully CUDA-Graph capture/replay safe.
}
