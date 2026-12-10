/* fdit_optical_fingerprint.cu -- Wave FD-W16b (FM-38, AnyBokeh arXiv:2606.31959)
 *
 * Pure-CUDA Signed CoC + Disparity Optical Fingerprint Estimator.
 * ZERO cudaMalloc inside the public API: all scratch lives in static __device__
 * symbols (~96 KiB for 3072 cells + result). All internal helpers and kernels
 * are `static` so the object exports ONLY the two FDIT_API symbols.
 */
#include "fdit_optical_fingerprint.h"

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stddef.h>

#define FP_CELLS_X 64
#define FP_CELLS_Y 48
#define FP_N_CELLS (FP_CELLS_X * FP_CELLS_Y)   /* 3072 */
#define FP_R1 4
#define FP_R2 9
#define FP_K1 (2 * FP_R1 + 1)                   /* 9  */
#define FP_K2 (2 * FP_R2 + 1)                   /* 19 */
#define FP_TILE 26                              /* Y/depth SMEM tile side      */
#define FP_G1REG 18                             /* g1 region side (16 + 2*1)   */
#define FP_PI_D 3.14159265358979323846

/* Compact per-winner sample (32 bytes). */
struct FpSample {
    float coc;   /* measured circle-of-confusion magnitude (px) */
    float r2;    /* normalized squared radius */
    float d;     /* disparity 1/max(z,min_depth) */
    float nx2;   /* squared x-component of unit edge normal */
    float crt;   /* c_rt = (n.u_rad)^2 : radial-vs-tangential edge alignment */
    float dt;    /* R-vs-B gradient centroid shift along u_rad */
    int   valid; /* 1 when this cell has a winner sample */
    int   ca_ok; /* 1 when the CA centroid shift was actually measured */
};

/* ---- static __device__ scratch (no heap allocation anywhere) ---- */
static __device__ uint64_t g_cell_best[FP_N_CELLS];
static __device__ FpSample g_samples[FP_N_CELLS];
static __device__ FditOpticalFingerprintResult g_result;

/* Kernel parameter POD passed by value (Gaussian + step-response derivative). */
struct FpParams {
    float G1[FP_K1]; float D1[FP_K1];
    float G2[FP_K2]; float D2[FP_K2];
    int W, H;
    float sigma_small, sigma_large, grad_thresh;
    float min_depth_m, max_depth_m, max_coc_px, sigma_to_coc_scale, huber_delta;
    int min_inliers, input_is_linear;
    float r_step; /* host-computed sum(D1[k<0]) / sum(D2[k<0]) */
};

/* ------------------------------------------------------------------ */
/* Device helpers                                                      */
/* ------------------------------------------------------------------ */
__device__ __forceinline__ float fp_srgb_to_linear(float c) {
    if (c <= 0.04045f) return c / 12.92f;
    return powf((c + 0.055f) / 1.055f, 2.4f);
}

__device__ __forceinline__ bool fp_rgb_finite(const float* rgb, int x, int y, int W, int H) {
    if (x < 0 || y < 0 || x >= W || y >= H) return false;
    const float* p = rgb + ((size_t)y * (size_t)W + (size_t)x) * 3;
    return isfinite(p[0]) && isfinite(p[1]) && isfinite(p[2]);
}

__device__ __forceinline__ void fp_load_rgb_lin(const float* rgb, int x, int y, int W, int H,
                                                int linear, float& r, float& g, float& b) {
    /* OOB coords are CLAMPED to the border (never zero-padded) so border
     * gradients stay well-defined and match the CPU mirror bit-for-bit. */
    if (x < 0) x = 0; if (y < 0) y = 0;
    if (x >= W) x = W - 1; if (y >= H) y = H - 1;
    const float* p = rgb + ((size_t)y * (size_t)W + (size_t)x) * 3;
    r = isfinite(p[0]) ? p[0] : 0.f;
    g = isfinite(p[1]) ? p[1] : 0.f;
    b = isfinite(p[2]) ? p[2] : 0.f;
    if (!linear) { r = fp_srgb_to_linear(r); g = fp_srgb_to_linear(g); b = fp_srgb_to_linear(b); }
}

__device__ __forceinline__ float fp_luma_at(const float* rgb, int x, int y, int W, int H, int linear) {
    float r, g, b; fp_load_rgb_lin(rgb, x, y, W, H, linear, r, g, b);
    return 0.2126f * r + 0.7152f * g + 0.0722f * b;
}

/* Bilinear sample of one linear channel at fractional coords. */
__device__ __forceinline__ float fp_sample_ch(const float* rgb, float fx, float fy, int W, int H,
                                              int linear, int ch) {
    if (fx < 0.f) fx = 0.f; if (fy < 0.f) fy = 0.f;
    if (fx > (float)(W - 1)) fx = (float)(W - 1);
    if (fy > (float)(H - 1)) fy = (float)(H - 1);
    int x0 = (int)floorf(fx), y0 = (int)floorf(fy);
    int x1 = x0 + 1, y1 = y0 + 1;
    float tx = fx - (float)x0, ty = fy - (float)y0;
    if (x1 >= W) x1 = W - 1; if (y1 >= H) y1 = H - 1; if (x0 < 0) x0 = 0; if (y0 < 0) y0 = 0;
    float acc = 0.f;
    const int dxs[4] = {0, 1, 0, 1}, dys[4] = {0, 0, 1, 1};
    const float wts[4] = {(1.f - tx) * (1.f - ty), tx * (1.f - ty), (1.f - tx) * ty, tx * ty};
    for (int i = 0; i < 4; ++i) {
        float r, g, b; fp_load_rgb_lin(rgb, x0 + dxs[i], y0 + dys[i], W, H, linear, r, g, b);
        float v = (ch == 0) ? r : ((ch == 1) ? g : b);
        acc += wts[i] * v;
    }
    return acc;
}

/* Block-wide sum over 256 threads using an external shared buffer red[256]. */
static __device__ double fp_sum256(double val, double* red) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) val += __shfl_down_sync(0xffffffffu, val, o);
    if (lane == 0) red[wid] = val;
    __syncthreads();
    if (wid == 0) {
        val = (lane < 8) ? red[lane] : 0.0;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) val += __shfl_down_sync(0xffffffffu, val, o);
        if (lane == 0) red[0] = val;
    }
    __syncthreads();
    /* FD-W29f WAR-race fix: capture red[0] BEFORE the next barrier so a
     * back-to-back call (fp_sum256(S1, red); fp_sum256(S2, red); in
     * fp_candidate_k) cannot clobber red[0] before Warps 1..7 have read
     * the first-pass broadcast value. */
    const double out = red[0];
    __syncthreads();
    return out;
}

/* Optimal k>=0 and Huber loss for a candidate focus disparity df. */
static __device__ double fp_candidate_k(double df, const FpParams& p, double* red, double* out_k) {
    const int tid = threadIdx.x;
    const double hd = (double)p.huber_delta;
    double k = 0.0;
    for (int it = 0; it < 3; ++it) {
        double S1 = 0.0, S2 = 0.0;
        for (int cell = tid; cell < FP_N_CELLS; cell += 256) {
            if (g_cell_best[cell] == 0) continue;
            FpSample sm = g_samples[cell];
            if (!sm.valid) continue;
            double a = fabs((double)sm.d - df);
            double m = (double)sm.coc;
            double resid = m - k * a;
            double w = fmin(1.0, hd / fmax(fabs(resid), 1e-9));
            S1 += w * a * m; S2 += w * a * a;
        }
        double tS1 = fp_sum256(S1, red);
        double tS2 = fp_sum256(S2, red);
        k = (tS2 > 1e-12) ? fmax(tS1 / tS2, 0.0) : 0.0;
    }
    double L = 0.0;
    for (int cell = tid; cell < FP_N_CELLS; cell += 256) {
        if (g_cell_best[cell] == 0) continue;
        FpSample sm = g_samples[cell];
        if (!sm.valid) continue;
        double a = fabs((double)sm.d - df);
        double m = (double)sm.coc;
        double r = m - k * a;
        double ar = fabs(r);
        L += (ar <= hd) ? 0.5 * r * r : hd * (ar - 0.5 * hd);
    }
    *out_k = k;
    return fp_sum256(L, red);
}

/* ------------------------------------------------------------------ */
/* Kernel (1): zero the cell-best scratch                             */
/* ------------------------------------------------------------------ */
static __global__ void k_zero_cells(void) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < FP_N_CELLS) g_cell_best[i] = 0ull;
}

/* ------------------------------------------------------------------ */
/* Kernel (2): tiled edge scan -> NMS -> gate -> atomicMax cell winner */
/* ------------------------------------------------------------------ */
static __global__ void k_edge_scan_tiles(const float* __restrict__ rgb, const float* __restrict__ depth,
                                  FpParams p) {
    __shared__ float ys[FP_TILE][FP_TILE + 1];
    __shared__ float gs[FP_G1REG][FP_G1REG + 1];
    __shared__ float gxs[FP_G1REG][FP_G1REG + 1];
    __shared__ float gys[FP_G1REG][FP_G1REG + 1];

    const int bx = blockIdx.x * 16, by = blockIdx.y * 16;
    const int tid = threadIdx.y * 16 + threadIdx.x;

    /* Load luminance tile covering [bx-5, bx+20]; OOB coords are CLAMPED
     * (never zero-padded) so border gradients stay well-defined. */
    for (int idx = tid; idx < FP_TILE * FP_TILE; idx += 256) {
        int ly = idx / FP_TILE, lx = idx % FP_TILE;
        int gx_ = bx - 5 + lx, gy_ = by - 5 + ly;
        ys[ly][lx] = fp_luma_at(rgb, gx_, gy_, p.W, p.H, p.input_is_linear);
    }
    __syncthreads();

    /* True 2D separable Gaussian derivative over the 18x18 g1 region:
     * derivative along one axis (D1), Gaussian smoothing (G1, sum==1) along
     * the other. */
    for (int pos = tid; pos < FP_G1REG * FP_G1REG; pos += 256) {
        int px = pos % FP_G1REG, py = pos / FP_G1REG;
        int lc = px + 4, lr = py + 4; /* local centre in tile coords */
        float gxv = 0.f, gyv = 0.f;
        for (int kk = 0; kk < FP_K1; ++kk) {
            float sx_ = 0.f, sy_ = 0.f;
            for (int mm = 0; mm < FP_K1; ++mm) {
                sx_ += p.G1[mm] * ys[lr - FP_R1 + mm][lc - FP_R1 + kk];
                sy_ += p.G1[mm] * ys[lr - FP_R1 + kk][lc - FP_R1 + mm];
            }
            gxv += p.D1[kk] * sx_;
            gyv += p.D1[kk] * sy_;
        }
        float g1 = hypotf(gxv, gyv);
        gs[py][px] = g1; gxs[py][px] = gxv; gys[py][px] = gyv;
    }
    __syncthreads();

    /* NMS + gating + cell atomicMax for the 16x16 block interior. */
    for (int pos = tid; pos < 256; pos += 256) {
        int i = pos & 15, j = pos >> 4;
        int qx = bx + i, qy = by + j;
        /* Skip the R2=9 border margin so border cells are not poisoned by
         * clamped-edge gradients. */
        if (qx < FP_R2 || qy < FP_R2 || qx >= p.W - FP_R2 || qy >= p.H - FP_R2) continue;
        int px = i + 1, py = j + 1; /* region coords */
        float g1 = gs[py][px];
        if (!(g1 >= p.grad_thresh)) continue;

        /* finite RGB gate at centre */
        if (!fp_rgb_finite(rgb, qx, qy, p.W, p.H)) continue;

        /* depth gate + continuity vs 4-neighbours */
        float zc = depth[(size_t)qy * (size_t)p.W + (size_t)qx];
        if (!isfinite(zc)) continue;
        if (zc < p.min_depth_m || zc > p.max_depth_m) continue;
        float dc = 1.0f / fmaxf(zc, p.min_depth_m);
        bool cont_ok = true;
        const int nbx[4] = {1, -1, 0, 0}, nby[4] = {0, 0, 1, -1};
        for (int n = 0; n < 4; ++n) {
            int nx_ = qx + nbx[n], ny_ = qy + nby[n];
            if (nx_ < 0 || ny_ < 0 || nx_ >= p.W || ny_ >= p.H) continue;
            float zn = depth[(size_t)ny_ * (size_t)p.W + (size_t)nx_];
            if (!isfinite(zn)) { cont_ok = false; break; }
            float dn = 1.0f / fmaxf(zn, p.min_depth_m);
            if (fabsf(dn - dc) > 0.04f * fmaxf(dc, 0.05f)) { cont_ok = false; break; }
        }
        if (!cont_ok) continue;

        /* directional NMS along gradient within the 18x18 region */
        float ox = llroundf(gxs[py][px] / g1);
        float oy = llroundf(gys[py][px] / g1);
        int ax = px + (int)ox, ay = py + (int)oy;
        int sx = px - (int)ox, sy = py - (int)oy;
        if (ax >= 0 && ax < FP_G1REG && ay >= 0 && ay < FP_G1REG) { if (!(g1 >= gs[ay][ax])) continue; }
        if (sx >= 0 && sx < FP_G1REG && sy >= 0 && sy < FP_G1REG) { if (!(g1 >= gs[sy][sx])) continue; }

        int cx_i = qx * FP_CELLS_X / p.W;
        int cy_i = qy * FP_CELLS_Y / p.H;
        uint64_t packed = ((uint64_t)__float_as_uint(g1) << 32) | (uint64_t)(uint32_t)(qy * p.W + qx);
        atomicMax((unsigned long long*)&g_cell_best[cy_i * FP_CELLS_X + cx_i],
                  (unsigned long long)packed);
    }
}

/* ------------------------------------------------------------------ */
/* Kernel (3): measure each cell winner -> compact Sample             */
/* ------------------------------------------------------------------ */
static __global__ void k_measure_cell_winners(const float* __restrict__ rgb, const float* __restrict__ depth,
                                       FpParams p) {
    int cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= FP_N_CELLS) return;
    uint64_t v = g_cell_best[cell];
    if (v == 0ull) return;
    uint32_t idx = (uint32_t)(v & 0xffffffffull);
    int x = (int)(idx % (uint32_t)p.W);
    int y = (int)(idx / (uint32_t)p.W);

    /* Recompute exact 2D separable Gaussian-derivative gradients at r=4 and
     * r=9 from global luminance (coords clamped inside fp_luma_at). */
    const float* rgbp = rgb;
    const float* dep = depth;

    float gx1 = 0.f, gy1 = 0.f, gx2 = 0.f, gy2 = 0.f;
    for (int kk = 0; kk < FP_K1; ++kk) {
        float sx_ = 0.f, sy_ = 0.f;
        for (int mm = 0; mm < FP_K1; ++mm) {
            sx_ += p.G1[mm] * fp_luma_at(rgbp, x + kk - FP_R1, y + mm - FP_R1, p.W, p.H, p.input_is_linear);
            sy_ += p.G1[mm] * fp_luma_at(rgbp, x + mm - FP_R1, y + kk - FP_R1, p.W, p.H, p.input_is_linear);
        }
        gx1 += p.D1[kk] * sx_;
        gy1 += p.D1[kk] * sy_;
    }
    for (int kk = 0; kk < FP_K2; ++kk) {
        float sx_ = 0.f, sy_ = 0.f;
        for (int mm = 0; mm < FP_K2; ++mm) {
            sx_ += p.G2[mm] * fp_luma_at(rgbp, x + kk - FP_R2, y + mm - FP_R2, p.W, p.H, p.input_is_linear);
            sy_ += p.G2[mm] * fp_luma_at(rgbp, x + mm - FP_R2, y + kk - FP_R2, p.W, p.H, p.input_is_linear);
        }
        gx2 += p.D2[kk] * sx_;
        gy2 += p.D2[kk] * sy_;
    }
    float g1 = hypotf(gx1, gy1);
    float g2 = hypotf(gx2, gy2);
    if (!isfinite(g1) || !isfinite(g2) || !(g1 > 0.f)) { FpSample z; z.valid = 0; z.ca_ok = 0; g_samples[cell] = z; return; }

    float R = g1 / fmaxf(g2, 1e-12f);
    float s1 = p.sigma_small, s2 = p.sigma_large;
    float sigma_b;
    if (R >= 0.995f * p.r_step) sigma_b = 0.f;
    else if (R <= 1.0001f) sigma_b = p.max_coc_px;
    else {
        float num = fmaxf(s2 * s2 - R * R * s1 * s1, 0.f);
        sigma_b = fminf(sqrtf(num / (R * R - 1.0f)), p.max_coc_px);
    }
    float coc = fminf(sigma_b * p.sigma_to_coc_scale, p.max_coc_px);

    float nx = gx1 / g1, ny = gy1 / g1;
    float cx = 0.5f * ((float)p.W - 1.0f), cy = 0.5f * ((float)p.H - 1.0f);
    float dx = (float)x - cx, dy = (float)y - cy;
    float len = sqrtf(dx * dx + dy * dy);
    float ux = dx / fmaxf(len, 1e-6f), uy = dy / fmaxf(len, 1e-6f);
    float r2 = (dx * dx + dy * dy) / fmaxf(cx * cx + cy * cy, 1.0f);
    float ndotu = nx * ux + ny * uy;
    float c_rt = ndotu * ndotu;

    float zc = dep[(size_t)y * (size_t)p.W + (size_t)x];
    float d = 1.0f / fmaxf(zc, p.min_depth_m);

    /* CA centroid shift along u_rad when radially aligned & off-axis. */
    float dt = 0.f;
    float rr = sqrtf(r2);
    int ca_ok = 0;
    if (rr > 0.50f && fabsf(ndotu) >= 0.7f) {
        ca_ok = 1;
        double sumR = 0.0, sumB = 0.0, wR = 0.0, wB = 0.0;
        for (int t = -2; t <= 2; ++t) {
            float fb_x = (float)x + (float)(t + 0.5f) * ux, fb_y = (float)y + (float)(t + 0.5f) * uy;
            float fm_x = (float)x + (float)(t - 0.5f) * ux, fm_y = (float)y + (float)(t - 0.5f) * uy;
            float Rp = fp_sample_ch(rgbp, fb_x, fb_y, p.W, p.H, p.input_is_linear, 0);
            float Rm = fp_sample_ch(rgbp, fm_x, fm_y, p.W, p.H, p.input_is_linear, 0);
            float Bp = fp_sample_ch(rgbp, fb_x, fb_y, p.W, p.H, p.input_is_linear, 2);
            float Bm = fp_sample_ch(rgbp, fm_x, fm_y, p.W, p.H, p.input_is_linear, 2);
            float gR = fabsf(Rp - Rm), gB = fabsf(Bp - Bm);
            sumR += (double)t * (double)gR; wR += (double)gR;
            sumB += (double)t * (double)gB; wB += (double)gB;
        }
        if (wR > 1e-9 && wB > 1e-9) dt = (float)(sumR / wR - sumB / wB);
    }

    FpSample sm;
    sm.coc = coc; sm.r2 = r2; sm.d = d; sm.nx2 = nx * nx;
    sm.crt = c_rt;
    sm.dt = dt; sm.valid = 1; sm.ca_ok = ca_ok;
    g_samples[cell] = sm;
}

/* ------------------------------------------------------------------ */
/* Kernel (4): single-block FP64 IRLS fingerprint fit                 */
/* ------------------------------------------------------------------ */
static __global__ void k_irls_fit(FpParams p) {
    const int tid = threadIdx.x;
    __shared__ double red[256];
    __shared__ int s_count;
    __shared__ double s_dmin, s_dmax;
    /* Normal-equation solve lives in shared memory (no per-thread stack spill). */
    __shared__ double sA[3][3];
    __shared__ double sbvec[3];
    __shared__ double ssol[3];

    if (tid == 0) {
        int cnt = 0; double dmin = 1e300, dmax = -1e300;
        for (int cell = 0; cell < FP_N_CELLS; ++cell) {
            if (g_cell_best[cell] == 0) continue;
            FpSample sm = g_samples[cell];
            if (!sm.valid) continue;
            ++cnt;
            double d = (double)sm.d;
            if (d < dmin) dmin = d;
            if (d > dmax) dmax = d;
        }
        s_count = cnt; s_dmin = dmin; s_dmax = dmax;
    }
    __syncthreads();

    const int count = s_count;
    if (count < p.min_inliers) {
        if (tid == 0) {
            FditOpticalFingerprintResult fr;
            fr.focus_disparity = 0.f; fr.focus_depth_m = p.max_depth_m;
            fr.blur_slope_k = 0.f; fr.field_curvature_c = 0.f;
            fr.cat_eye_vignette = 0.f; fr.aperture_aspect = 1.f;
            fr.chromatic_aberration_px = 0.f; fr.residual_rmse_px = 0.f;
            fr.inlier_count = count; fr.confidence = 0.f;
            g_result = fr;
        }
        return;
    }

    /* ---- coarse grid + golden-section over focus disparity ---- */
    const double lo = s_dmin, hi = s_dmax;
    double best_loss = 1e300, best_df = lo, best_k = 0.0;
    const int NB = 64;
    for (int b = 0; b < NB; ++b) {
        double df = (hi > lo) ? lo + (hi - lo) * (double)b / (double)(NB - 1) : lo;
        double kk; double L = fp_candidate_k(df, p, red, &kk);
        if (L < best_loss) { best_loss = L; best_df = df; best_k = kk; }
    }
    /* golden-section refine within one bin around the best bin */
    double step = (hi > lo) ? (hi - lo) / (double)(NB - 1) : 0.0;
    double gla = best_df - step, ghi = best_df + step;
    if (gla < lo) gla = lo; if (ghi > hi) ghi = hi;
    const double gr = 0.6180339887498949;
    double x1 = ghi - gr * (ghi - gla), x2 = gla + gr * (ghi - gla);
    double f1, f2, k1 = 0, k2 = 0;
    for (int it = 0; it < 16 && ghi > gla; ++it) {
        f1 = fp_candidate_k(x1, p, red, &k1);
        f2 = fp_candidate_k(x2, p, red, &k2);
        if (f1 < f2) { ghi = x2; x2 = x1; f2 = f1; k2 = k1; x1 = ghi - gr * (ghi - gla); f1 = fp_candidate_k(x1, p, red, &k1); }
        else { gla = x1; x1 = x2; f1 = f2; k1 = k2; x2 = gla + gr * (ghi - gla); f2 = fp_candidate_k(x2, p, red, &k2); }
        if (f1 < best_loss) { best_loss = f1; best_df = x1; best_k = k1; }
        if (f2 < best_loss) { best_loss = f2; best_df = x2; best_k = k2; }
    }

    /* ---- IRLS: init from grid best ---- */
    double alpha = best_k * best_df, beta = 0.0, kfit = best_k, d_f = best_df, cfield = 0.0;
    double ct_tukey = 4.685 * 0.15; /* updated before Tukey phase */
    double res2_acc = 0.0, inl_acc = 0.0;

    for (int iter = 0; iter < 12; ++iter) {
        /* MAD proxy for Tukey scale at the start of the Tukey phase
         * (mean absolute deviation about the residual mean; deterministic). */
        if (iter == 8) {
            double mres = 0.0;
            for (int cell = tid; cell < FP_N_CELLS; cell += 256) {
                if (g_cell_best[cell] == 0) continue;
                FpSample sm = g_samples[cell]; if (!sm.valid) continue;
                double sgn = ((d_f + cfield * (double)sm.r2 - (double)sm.d) >= 0.0) ? 1.0 : -1.0;
                double o = sgn * (double)sm.coc;
                double pred = alpha + beta * (double)sm.r2 - kfit * (double)sm.d;
                mres += o - pred;
            }
            double mean_res = fp_sum256(mres, red) / (double)count;
            double madsum = 0.0;
            for (int cell = tid; cell < FP_N_CELLS; cell += 256) {
                if (g_cell_best[cell] == 0) continue;
                FpSample sm = g_samples[cell]; if (!sm.valid) continue;
                double sgn = ((d_f + cfield * (double)sm.r2 - (double)sm.d) >= 0.0) ? 1.0 : -1.0;
                double o = sgn * (double)sm.coc;
                double pred = alpha + beta * (double)sm.r2 - kfit * (double)sm.d;
                madsum += fabs((o - pred) - mean_res);
            }
            double madv = fp_sum256(madsum, red) / (double)count;
            ct_tukey = 4.685 * fmax(madv, 0.15);
        }

        double S00=0,S01=0,S02=0,S11=0,S12=0,S22=0,T0=0,T1=0,T2=0;
        double r2s=0.0, inl=0.0;
        for (int cell = tid; cell < FP_N_CELLS; cell += 256) {
            if (g_cell_best[cell] == 0) continue;
            FpSample sm = g_samples[cell]; if (!sm.valid) continue;
            double m=(double)sm.coc, rr2=(double)sm.r2, dd=(double)sm.d;
            double sgn = ((d_f + cfield*rr2 - dd) >= 0.0)?1.0:-1.0;
            double o = sgn*m;
            double pred = alpha + beta*rr2 - kfit*dd;
            double res = o - pred;
            double wgt;
            if (iter < 8) { wgt = fmin(1.0,(double)p.huber_delta/fmax(fabs(res),1e-9)); }
            else { double ar=fabs(res); wgt = (ar<ct_tukey)? (1.0-(res*res)/(ct_tukey*ct_tukey)) : 0.0; wgt=wgt*wgt; }
            double one=1.0, nd=-dd;
            S00+=wgt*one*one; S01+=wgt*one*rr2; S02+=wgt*one*nd;
            S11+=wgt*rr2*rr2; S12+=wgt*rr2*nd;   S22+=wgt*nd*nd;
            T0+=wgt*one*o;   T1+=wgt*rr2*o;      T2+=wgt*nd*o;
            /* RMSE excludes Tukey-rejected samples (wgt == 0). */
            if(wgt>0.0){ r2s+=res*res; inl+=1.0; }
        }
        double tS00=fp_sum256(S00,red),tS01=fp_sum256(S01,red),tS02=fp_sum256(S02,red);
        double tS11=fp_sum256(S11,red),tS12=fp_sum256(S12,red),tS22=fp_sum256(S22,red);
        double tT0=fp_sum256(T0,red),tT1=fp_sum256(T1,red),tT2=fp_sum256(T2,red);
        res2_acc=fp_sum256(r2s,red); inl_acc=fp_sum256(inl,red);

        /* Solve 3x3 normal equations with ridge 1e-9 in __shared__ memory.
         * tid==0 fills + eliminates (the per-thread sums are identical across
         * the block), result is broadcast via __syncthreads. Basis is
         * [1, r2, -d], so sol[2] is exactly the coefficient multiplying (-d),
         * i.e. k itself. */
        if (tid == 0) {
            sA[0][0]=tS00+1e-9; sA[0][1]=tS01;   sA[0][2]=tS02;
            sA[1][0]=tS01;      sA[1][1]=tS11+1e-9; sA[1][2]=tS12;
            sA[2][0]=tS02;      sA[2][1]=tS12;   sA[2][2]=tS22+1e-9;
            sbvec[0]=tT0; sbvec[1]=tT1; sbvec[2]=tT2;
            for(int col=0;col<3;col++){
                int piv=col; for(int rrow=col+1;rrow<3;rrow++) if(fabs(sA[rrow][col])>fabs(sA[piv][col])) piv=rrow;
                if(piv!=col){ for(int cc=col;cc<3;cc++){double t=sA[col][cc];sA[col][cc]=sA[piv][cc];sA[piv][cc]=t;} double tb=sbvec[col];sbvec[col]=sbvec[piv];sbvec[piv]=tb; }
                if(fabs(sA[col][col])<1e-15) continue;
                for(int rrow=col+1;rrow<3;rrow++){ double fct=sA[rrow][col]/sA[col][col]; for(int cc=col;cc<3;cc++)sA[rrow][cc]-=fct*sA[col][cc]; sbvec[rrow]-=fct*sbvec[col]; }
            }
            for(int row=2;row>=0;row--){ if(fabs(sA[row][row])<1e-15){ssol[row]=0;continue;} double s=sbvec[row]; for(int cc=row+1;cc<3;cc++)s-=sA[row][cc]*ssol[cc]; ssol[row]=s/sA[row][row]; }
        }
        __syncthreads();
        alpha=ssol[0]; beta=ssol[1]; kfit=ssol[2];
        if (kfit < 0.0) kfit = 0.0;
        if (kfit > 1e-6) { d_f = alpha / kfit; cfield = fmin(fmax(beta / kfit, -2.0), 2.0); }
        else { cfield = 0.0; }
    }

    /* ---- final derived quantities ---- */
    double rmse = sqrt(res2_acc / fmax(inl_acc, 1.0));
    double inlier_frac = inl_acc / (double)count;
    double conf = inlier_frac * exp(-rmse / fmax(2.0 * (double)p.huber_delta, 1e-3));
    if (conf < 0.0) conf = 0.0; if (conf > 1.0) conf = 1.0;

    /* recompute aggregation sums once more (cheap) for the final params' inliers */
    double catn=0,catrad=0,cattan=0,cattann=0,aspn=0,aspx=0,aspy=0,aspny=0,canum=0,caden=0;
    for (int cell = tid; cell < FP_N_CELLS; cell += 256) {
        if (g_cell_best[cell] == 0) continue;
        FpSample sm = g_samples[cell]; if (!sm.valid) continue;
        double m=(double)sm.coc, rr2=(double)sm.r2, rr=sqrt(rr2);
        /* Cat-eye: separate c_rt bins -- radially aligned edges feed the radial
         * mean, tangentially aligned edges feed the tangential mean (own counts). */
        if(rr>0.55 && m>0.5){
            if(sm.crt>=0.7){ catn+=1; catrad+=m; }
            else if(sm.crt<=0.3){ cattann+=1; cattan+=m; }
        }
        /* Aperture aspect: gate by edge normal orientation, weight by CoC. */
        if(m>0.5){
            if(sm.nx2>=0.7f){ aspn+=1; aspx+=m; }
            else if(sm.nx2<=0.3f){ aspny+=1; aspy+=m; }
        }
        if(sm.ca_ok){ canum+=rr*(double)sm.dt; caden+=rr2; }
    }
    catn=fp_sum256(catn,red); catrad=fp_sum256(catrad,red); cattan=fp_sum256(cattan,red); cattann=fp_sum256(cattann,red);
    aspn=fp_sum256(aspn,red); aspx=fp_sum256(aspx,red); aspy=fp_sum256(aspy,red); aspny=fp_sum256(aspny,red);
    canum=fp_sum256(canum,red); caden=fp_sum256(caden,red);

    if (tid == 0) {
        FditOpticalFingerprintResult fr;
        fr.focus_disparity = (float)d_f;
        double fd = (d_f > 1e-6) ? (1.0 / d_f) : (double)p.max_depth_m;
        if (fd < (double)p.min_depth_m) fd = (double)p.min_depth_m;
        if (fd > (double)p.max_depth_m) fd = (double)p.max_depth_m;
        fr.focus_depth_m = (float)fd;
        fr.blur_slope_k = (float)kfit;
        fr.field_curvature_c = (float)cfield;
        if (catn > 0 && cattann > 0) {
            double mean_rad = catrad / catn, mean_tan = cattan / cattann;
            /* Cat-eye vignette: radial-vs-tangential CoC ratio from the two
             * separately gated c_rt bins (previous tan/rad form was inverted). */
            double vig = 1.0 - mean_rad / fmax(mean_tan, 1e-4);
            fr.cat_eye_vignette = (float)fmin(fmax(vig, 0.0), 1.0);
        } else fr.cat_eye_vignette = 0.f;
        if (aspn > 0 && aspny > 0) {
            double mean_x = aspx / aspn, mean_y = aspy / aspny;
            fr.aperture_aspect = (float)fmin(fmax(mean_x / fmax(mean_y, 1e-4), 0.25), 4.0);
        } else fr.aperture_aspect = 1.f;
        fr.chromatic_aberration_px = (float)(canum / fmax(caden, 1e-6));
        fr.residual_rmse_px = (float)rmse;
        fr.inlier_count = (int)inl_acc;
        fr.confidence = (float)conf;
        g_result = fr;
    }
}

/* ------------------------------------------------------------------ */
/* Kernel (5): write signed CoC map from fitted parameters            */
/* ------------------------------------------------------------------ */
static __global__ void k_write_signed_coc(float* __restrict__ out, const float* __restrict__ depth,
                                   FpParams p) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)p.W * (size_t)p.H;
    if (idx >= total) return;
    int x = (int)(idx % (size_t)p.W), y = (int)(idx / (size_t)p.W);
    float z = depth[(size_t)y * (size_t)p.W + (size_t)x];
    if (!isfinite(z)) { out[idx] = 0.f; return; }
    float d = 1.0f / fmaxf(z, p.min_depth_m);
    float cx = 0.5f * ((float)p.W - 1.0f), cy = 0.5f * ((float)p.H - 1.0f);
    float dx = (float)x - cx, dy = (float)y - cy;
    float r2 = (dx * dx + dy * dy) / fmaxf(cx * cx + cy * cy, 1.0f);
    float k = g_result.blur_slope_k, df = g_result.focus_disparity, c = g_result.field_curvature_c;
    float val = k * (df + c * r2 - d);
    val = fminf(fmaxf(val, -p.max_coc_px), p.max_coc_px);
    out[idx] = val;
}

/* ------------------------------------------------------------------ */
/* Host-side kernel builders                                           */
/* ------------------------------------------------------------------ */
static void fp_build_kernels(float s, int r, float* G, float* D) {
    double ss = (double)s * (double)s;
    /* Normalize the smoothing kernel so sum(G) == 1.0 exactly. */
    double sum_g = 0.0;
    for (int kk = -r; kk <= r; ++kk) sum_g += exp(-((double)kk * (double)kk) / (2.0 * ss));
    double gnorm = (sum_g > 0.0) ? 1.0 / sum_g : 0.0;
    for (int kk = -r; kk <= r; ++kk) {
        int i = kk + r;
        double graw = exp(-((double)kk * (double)kk) / (2.0 * ss));
        /* Exact analytical derivative kernel D[k] = (-k/(s*s)) * G[k]; no
         * step-norm rescaling (that introduced a ~-11.7% k_blur bias). */
        double gk = graw * gnorm;
        double dk = -((double)kk) / ss * gk;
        G[i] = (float)gk; D[i] = (float)dk;
    }
}

/* ------------------------------------------------------------------ */
/* Validation helpers                                                  */
/* ------------------------------------------------------------------ */
static bool fp_ptr_aligned4(const void* ptr) {
    return ((reinterpret_cast<uintptr_t>(ptr)) & 3u) == 0u;
}

static bool fp_ranges_overlap(const void* a, size_t an, const void* b, size_t bn) {
    uintptr_t aa = reinterpret_cast<uintptr_t>(a), ab = aa + an;
    uintptr_t bb = reinterpret_cast<uintptr_t>(b), be = bb + bn;
    if (ab < aa || be < bb) return true; /* address-space wrap -> assume overlap */
    return (aa < be) && (bb < ab);
}

/* ------------------------------------------------------------------ */
/* Public API                                                          */
/* ------------------------------------------------------------------ */
void fdit_optical_fingerprint_default_config(FditOpticalFingerprintConfig* out_cfg) {
    if (!out_cfg) return;
    out_cfg->sigma_small = 1.25f;
    out_cfg->sigma_large = 3.0f;
    out_cfg->grad_thresh = 0.02f;
    out_cfg->min_depth_m = 0.05f;
    out_cfg->max_depth_m = 200.0f;
    out_cfg->max_coc_px = 24.0f;
    out_cfg->sigma_to_coc_scale = 1.0f;
    out_cfg->huber_delta = 0.75f;
    out_cfg->min_inliers = 16;
    out_cfg->input_is_linear = 0;
}

int32_t fdit_optical_fingerprint_estimate_f32(
        const float* d_rgb_hwc, const float* d_depth_hw, int32_t width, int32_t height,
        const FditOpticalFingerprintConfig* cfg, FditOpticalFingerprintResult* out_result,
        float* d_signed_coc_hw_opt, cudaStream_t stream) {
    /* --- NULL guards -> -1 --- */
    if (!d_rgb_hwc || !d_depth_hw || !cfg) return -1;
    if (out_result == nullptr && d_signed_coc_hw_opt == nullptr) return -1;

    /* --- parameter validation -> -2 --- */
    if (width < 32 || height < 32) return -2;
    if ((int64_t)width * (int64_t)height > (INT64_MAX / 12)) return -2;

    const float fvals[8] = {cfg->sigma_small, cfg->sigma_large, cfg->grad_thresh, cfg->min_depth_m,
                            cfg->max_depth_m, cfg->max_coc_px, cfg->sigma_to_coc_scale, cfg->huber_delta};
    for (int i = 0; i < 8; ++i) if (!isfinite(fvals[i])) return -2;

    if (cfg->sigma_small < 0.5f || cfg->sigma_small > 2.0f) return -2;
    if (cfg->sigma_large < cfg->sigma_small * 1.5f || cfg->sigma_large > 4.0f) return -2;
    if (cfg->grad_thresh < 1e-4f || cfg->grad_thresh > 1.0f) return -2;
    if (cfg->min_depth_m <= 0.0f) return -2;
    if (cfg->max_depth_m <= cfg->min_depth_m) return -2;
    if (cfg->max_coc_px < 1.0f || cfg->max_coc_px > 128.0f) return -2;
    if (cfg->sigma_to_coc_scale < 0.5f || cfg->sigma_to_coc_scale > 4.0f) return -2;
    if (cfg->huber_delta < 0.05f || cfg->huber_delta > 10.0f) return -2;
    if (cfg->min_inliers < 4) return -2;
    if (cfg->input_is_linear != 0 && cfg->input_is_linear != 1) return -2;

    /* --- pointer alignment / overlap -> -2 --- */
    if (!fp_ptr_aligned4(d_rgb_hwc) || !fp_ptr_aligned4(d_depth_hw)) return -2;
    if (out_result && !fp_ptr_aligned4(out_result)) return -2;
    if (d_signed_coc_hw_opt && !fp_ptr_aligned4(d_signed_coc_hw_opt)) return -2;

    size_t rgb_bytes = (size_t)width * (size_t)height * 3 * sizeof(float);
    size_t dep_bytes = (size_t)width * (size_t)height * sizeof(float);
    if (d_signed_coc_hw_opt) {
        size_t coc_bytes = (size_t)width * (size_t)height * sizeof(float);
        if (fp_ranges_overlap(d_signed_coc_hw_opt, coc_bytes, d_rgb_hwc, rgb_bytes)) return -2;
        if (fp_ranges_overlap(d_signed_coc_hw_opt, coc_bytes, d_depth_hw, dep_bytes)) return -2;
    }

    /* --- precompute Gaussian + derivative kernels on host --- */
    FpParams p;
    fp_build_kernels(cfg->sigma_small, FP_R1, p.G1, p.D1);
    fp_build_kernels(cfg->sigma_large, FP_R2, p.G2, p.D2);
    /* r_step = sum(D1[k<0]) / sum(D2[k<0]); D[i] maps to kk = i - r. */
    {
        float sd1 = 0.f, sd2 = 0.f;
        for (int i = 0; i < FP_R1; ++i) sd1 += p.D1[i];
        for (int i = 0; i < FP_R2; ++i) sd2 += p.D2[i];
        p.r_step = (sd2 != 0.f) ? sd1 / sd2 : 0.f;
    }
    p.W = width; p.H = height;
    p.sigma_small = cfg->sigma_small; p.sigma_large = cfg->sigma_large;
    p.grad_thresh = cfg->grad_thresh; p.min_depth_m = cfg->min_depth_m;
    p.max_depth_m = cfg->max_depth_m; p.max_coc_px = cfg->max_coc_px;
    p.sigma_to_coc_scale = cfg->sigma_to_coc_scale; p.huber_delta = cfg->huber_delta;
    p.min_inliers = cfg->min_inliers; p.input_is_linear = cfg->input_is_linear;

    /* --- launch pipeline --- */
    k_zero_cells<<<(FP_N_CELLS + 255) / 256, 256, 0, stream>>>();
    dim3 egrid((width + 15) / 16, (height + 15) / 16), eblk(16, 16);
    k_edge_scan_tiles<<<egrid, eblk, 0, stream>>>(d_rgb_hwc, d_depth_hw, p);
    k_measure_cell_winners<<<(FP_N_CELLS + 255) / 256, 256, 0, stream>>>(d_rgb_hwc, d_depth_hw, p);
    k_irls_fit<<<1, 256, 0, stream>>>(p);
    if (d_signed_coc_hw_opt) {
        size_t total = (size_t)width * (size_t)height;
        k_write_signed_coc<<<(unsigned int)((total + 255) / 256), 256, 0, stream>>>(d_signed_coc_hw_opt, d_depth_hw, p);
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return -3;

    if (out_result) {
        err = cudaMemcpyFromSymbolAsync(out_result, g_result, sizeof(*out_result), 0,
                                        cudaMemcpyDeviceToHost, stream);
        if (err != cudaSuccess) return -3;
        err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) return -3;
    }
    return 0;
}
