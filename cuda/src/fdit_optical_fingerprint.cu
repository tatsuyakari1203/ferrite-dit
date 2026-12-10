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
#include <cstdlib>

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
    /* SoL signed-CoC-map precomputes (host-side; legacy kernels ignore them). */
    float cx, cy, inv_r2max;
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

/* ================================================================== */
/* Wave FD-W31n -- Speed-of-Light path (selected unless                 */
/* FDIT_OPTICAL_FINGERPRINT_LEGACY == "1", checked on EVERY API call).  */
/* ================================================================== */

/* MUFU split-exponent sRGB decode: eliminates slow powf across all pixels.
 * exp(2.4*ln(u)) == exp2(0.4*log2(u)) exactly in real arithmetic; the MUFU
 * chain __log2f + __expf(y*ln2) keeps it to ~2 SFU ops per channel
 * (__exp2f has no device intrinsic form; exp2(y) == exp(y*ln2)). */
static __device__ __forceinline__ float fp_srgb_to_linear_sol(float c) {
    if (c <= 0.04045f) return c * (1.0f / 12.92f);
    float u = fmaf(c, 1.0f / 1.055f, 0.055f / 1.055f);
    return (u > 0.f) ? (u * u * __expf(0.4f * 0.69314718055994530942f * __log2f(u))) : 0.f;
}

template<bool kLinear>
static __device__ __forceinline__ void fp_load_rgb_lin_sol(const float* rgb, int x, int y, int W, int H,
                                                           float& r, float& g, float& b) {
    /* OOB coords are CLAMPED to the border (never zero-padded), mirroring legacy. */
    if (x < 0) x = 0; if (y < 0) y = 0;
    if (x >= W) x = W - 1; if (y >= H) y = H - 1;
    const float* p = rgb + ((size_t)y * (size_t)W + (size_t)x) * 3;
    r = isfinite(p[0]) ? p[0] : 0.f;
    g = isfinite(p[1]) ? p[1] : 0.f;
    b = isfinite(p[2]) ? p[2] : 0.f;
    if (!kLinear) { r = fp_srgb_to_linear_sol(r); g = fp_srgb_to_linear_sol(g); b = fp_srgb_to_linear_sol(b); }
}

template<bool kLinear>
static __device__ __forceinline__ float fp_luma_at_sol(const float* rgb, int x, int y, int W, int H) {
    float r, g, b; fp_load_rgb_lin_sol<kLinear>(rgb, x, y, W, H, r, g, b);
    return 0.2126f * r + 0.7152f * g + 0.0722f * b;
}

/* Bilinear sample of BOTH R and B from a SINGLE RGB load per tap (2x fewer
 * bilinear RGB loads & sRGB decodes than legacy's two fp_sample_ch calls). */
template<bool kLinear>
static __device__ __forceinline__ void fp_sample_rb_sol(const float* rgb, float fx, float fy,
                                                        int W, int H, float& rOut, float& bOut) {
    if (fx < 0.f) fx = 0.f; if (fy < 0.f) fy = 0.f;
    if (fx > (float)(W - 1)) fx = (float)(W - 1);
    if (fy > (float)(H - 1)) fy = (float)(H - 1);
    int x0 = (int)floorf(fx), y0 = (int)floorf(fy);
    int x1 = x0 + 1, y1 = y0 + 1;
    float tx = fx - (float)x0, ty = fy - (float)y0;
    if (x1 >= W) x1 = W - 1; if (y1 >= H) y1 = H - 1; if (x0 < 0) x0 = 0; if (y0 < 0) y0 = 0;
    float accR = 0.f, accB = 0.f;
    const int dxs[4] = {0, 1, 0, 1}, dys[4] = {0, 0, 1, 1};
    const float wts[4] = {(1.f - tx) * (1.f - ty), tx * (1.f - ty), (1.f - tx) * ty, tx * ty};
    for (int i = 0; i < 4; ++i) {
        float r, g, b; fp_load_rgb_lin_sol<kLinear>(rgb, x0 + dxs[i], y0 + dys[i], W, H, r, g, b);
        accR += wts[i] * r; accB += wts[i] * b;
    }
    rOut = accR; bOut = accB;
}

/* ------------------------------------------------------------------ */
/* SoL kernel (2): tiled separable-SMEM edge scan                       */
/* ------------------------------------------------------------------ */
template<bool kLinear>
static __global__ void k_edge_scan_tiles_sol(const float* __restrict__ rgb, const float* __restrict__ depth,
                                             FpParams p) {
    /* Total static SMEM: ys 2808 + vG 1944 + hG 1976 + gs/gxs/gys 4104
     * = 10832 B <= 12 KiB. */
    __shared__ float ys[FP_TILE][FP_TILE + 1];   /* 26x27 luminance tile   */
    __shared__ float vG[FP_G1REG][FP_TILE + 1];  /* 18x27 G1-smoothed cols */
    __shared__ float hG[FP_TILE][FP_G1REG + 1];  /* 26x19 G1-smoothed rows */
    __shared__ float gs[FP_G1REG][FP_G1REG + 1];
    __shared__ float gxs[FP_G1REG][FP_G1REG + 1];
    __shared__ float gys[FP_G1REG][FP_G1REG + 1];

    const int bx = blockIdx.x * 16, by = blockIdx.y * 16;
    const int tid = threadIdx.y * 16 + threadIdx.x;

    /* Skip the ENTIRE block when no pixel of its 16x16 tile can be a winner
     * (valid region is [R2, W-R2) x [R2, H-R2)). */
    if (bx + 15 < FP_R2 || by + 15 < FP_R2 || bx >= p.W - FP_R2 || by >= p.H - FP_R2) return;

    /* Load the 26x26 luminance tile covering [bx-5, bx+20] with MUFU sRGB. */
    for (int idx = tid; idx < FP_TILE * FP_TILE; idx += 256) {
        int ly = idx / FP_TILE, lx = idx % FP_TILE;
        ys[ly][lx] = fp_luma_at_sol<kLinear>(rgb, bx - 5 + lx, by - 5 + ly, p.W, p.H);
    }
    __syncthreads();

    /* Pass 1: separable G1 smoothing. G1[k] == G1[8-k] exactly, so each output
     * is G1[4]*center + sum of 4 symmetric pairs (5 FMAs instead of 9).
     * vG[py][lx] smooths DOWN the column lx; hG[ly][px] smooths RIGHT along
     * row ly -- preserving the exact G1-inner / D1-outer legacy order. */
    for (int pos = tid; pos < FP_G1REG * FP_TILE + FP_TILE * FP_G1REG; pos += 256) {
        if (pos < FP_G1REG * FP_TILE) {
            int py = pos / FP_TILE, lx = pos % FP_TILE;
            float acc = p.G1[4] * ys[py + 4][lx];
            #pragma unroll
            for (int mm = 0; mm < 4; ++mm)
                acc += p.G1[mm] * (ys[py + mm][lx] + ys[py + 8 - mm][lx]);
            vG[py][lx] = acc;
        } else {
            int q = pos - FP_G1REG * FP_TILE;
            int ly = q / FP_G1REG, px = q % FP_G1REG;
            float acc = p.G1[4] * ys[ly][px + 4];
            #pragma unroll
            for (int mm = 0; mm < 4; ++mm)
                acc += p.G1[mm] * (ys[ly][px + mm] + ys[ly][px + 8 - mm]);
            hG[ly][px] = acc;
        }
    }
    __syncthreads();

    /* Pass 2: D1 derivative across the smoothed axis. D1[k] == -D1[8-k] and
     * D1[4] == 0 exactly, so each gradient is 4 subtractions + 4 FMAs. */
    for (int pos = tid; pos < FP_G1REG * FP_G1REG; pos += 256) {
        int px = pos % FP_G1REG, py = pos / FP_G1REG;
        float gxv = p.D1[0] * (vG[py][px] - vG[py][px + 8])
                  + p.D1[1] * (vG[py][px + 1] - vG[py][px + 7])
                  + p.D1[2] * (vG[py][px + 2] - vG[py][px + 6])
                  + p.D1[3] * (vG[py][px + 3] - vG[py][px + 5]);
        float gyv = p.D1[0] * (hG[py][px] - hG[py + 8][px])
                  + p.D1[1] * (hG[py + 1][px] - hG[py + 7][px])
                  + p.D1[2] * (hG[py + 2][px] - hG[py + 6][px])
                  + p.D1[3] * (hG[py + 3][px] - hG[py + 5][px]);
        float g1 = sqrtf(gxv * gxv + gyv * gyv);
        gs[py][px] = g1; gxs[py][px] = gxv; gys[py][px] = gyv;
    }
    __syncthreads();

    /* NMS + depth continuity + cell atomicMax for the single pixel this thread
     * owns inside the 16x16 block interior. */
    {
        int i = tid & 15, j = tid >> 4;
        int qx = bx + i, qy = by + j;
        if (qx < FP_R2 || qy < FP_R2 || qx >= p.W - FP_R2 || qy >= p.H - FP_R2) return;
        int px = i + 1, py = j + 1; /* region coords */
        float g1 = gs[py][px];
        if (!(g1 >= p.grad_thresh)) return;

        /* finite RGB gate at centre */
        const float* pc = rgb + ((size_t)qy * (size_t)p.W + (size_t)qx) * 3;
        if (!(isfinite(pc[0]) && isfinite(pc[1]) && isfinite(pc[2]))) return;

        /* depth gate + continuity vs 4-neighbours */
        float zc = depth[(size_t)qy * (size_t)p.W + (size_t)qx];
        if (!isfinite(zc)) return;
        if (zc < p.min_depth_m || zc > p.max_depth_m) return;
        float dc = 1.0f / fmaxf(zc, p.min_depth_m);
        const int nbx[4] = {1, -1, 0, 0}, nby[4] = {0, 0, 1, -1};
        for (int n = 0; n < 4; ++n) {
            int nx_ = qx + nbx[n], ny_ = qy + nby[n];
            if (nx_ < 0 || ny_ < 0 || nx_ >= p.W || ny_ >= p.H) continue;
            float zn = depth[(size_t)ny_ * (size_t)p.W + (size_t)nx_];
            if (!isfinite(zn)) return;
            float dn = 1.0f / fmaxf(zn, p.min_depth_m);
            if (fabsf(dn - dc) > 0.04f * fmaxf(dc, 0.05f)) return;
        }

        /* Directional NMS along the gradient. inv_g1 reciprocal + round-half-
         * away-from-zero reproduces llroundf exactly in 2 FP32 instructions
         * with ZERO 64-bit conversion. */
        float inv_g1 = 1.0f / g1;
        float ax_f = gxs[py][px] * inv_g1, ay_f = gys[py][px] * inv_g1;
        int ox = (ax_f >= 0.f) ? (int)(ax_f + 0.5f) : -(int)(-ax_f + 0.5f);
        int oy = (ay_f >= 0.f) ? (int)(ay_f + 0.5f) : -(int)(-ay_f + 0.5f);
        int ax = px + ox, ay = py + oy;
        int sx = px - ox, sy = py - oy;
        if (ax >= 0 && ax < FP_G1REG && ay >= 0 && ay < FP_G1REG) { if (!(g1 >= gs[ay][ax])) return; }
        if (sx >= 0 && sx < FP_G1REG && sy >= 0 && sy < FP_G1REG) { if (!(g1 >= gs[sy][sx])) return; }

        /* Exact integer cell assignment (bit-identical to legacy). */
        int cx_i = qx * FP_CELLS_X / p.W;
        int cy_i = qy * FP_CELLS_Y / p.H;
        uint64_t packed = ((uint64_t)__float_as_uint(g1) << 32) | (uint64_t)(uint32_t)(qy * p.W + qx);
        atomicMax((unsigned long long*)&g_cell_best[cy_i * FP_CELLS_X + cx_i],
                  (unsigned long long)packed);
    }
}

/* ------------------------------------------------------------------ */
/* SoL kernel (3): warp-per-cell winner measurement                     */
/* ------------------------------------------------------------------ */
template<bool kLinear>
static __global__ void k_measure_cell_winners_sol(const float* __restrict__ rgb, const float* __restrict__ depth,
                                                  FpParams p) {
    /* 8 warps x 384 blocks == 3072 cells, one warp per cell.
     * SMEM: sY 8*19*20*4 = 12160 B. */
    __shared__ float sY[8][FP_K2][FP_K2 + 1];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int cell = blockIdx.x * 8 + wid;
    uint64_t v = g_cell_best[cell];
    if (v == 0ull) return; /* entire warp bails immediately */
    uint32_t idx = (uint32_t)(v & 0xffffffffull);
    int x = (int)(idx % (uint32_t)p.W);
    int y = (int)(idx / (uint32_t)p.W);

    /* Cooperative single load of the 19x19 luminance patch (361 pixels over
     * 32 lanes) with MUFU sRGB + clamped coords. */
    for (int l = lane; l < FP_K2 * FP_K2; l += 32) {
        int ly = l / FP_K2, lx = l % FP_K2;
        sY[wid][ly][lx] = fp_luma_at_sol<kLinear>(rgb, x + lx - FP_R2, y + ly - FP_R2, p.W, p.H);
    }
    __syncwarp();

    /* Lane l < K computes the K row/col sums through the centre; D-weighted
     * warp reduction finishes each gradient in log2(32) shuffles. */
    float A = 0.f, B = 0.f;
    if (lane < FP_K1) {
        /* Winner sits at patch centre (9,9); the G1 window spans rows/cols
         * [5..13] with centre index 9. a = column-smoothed value at col
         * 5+lane, b = row-smoothed value at row 5+lane. */
        float a = p.G1[4] * sY[wid][9][5 + lane];
        float b = p.G1[4] * sY[wid][5 + lane][9];
        #pragma unroll
        for (int mm = 0; mm < 4; ++mm) {
            a += p.G1[mm] * (sY[wid][5 + mm][5 + lane] + sY[wid][5 + 8 - mm][5 + lane]);
            b += p.G1[mm] * (sY[wid][5 + lane][5 + mm] + sY[wid][5 + lane][5 + 8 - mm]);
        }
        A = p.D1[lane] * a; B = p.D1[lane] * b;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) { A += __shfl_down_sync(0xffffffffu, A, o); B += __shfl_down_sync(0xffffffffu, B, o); }
    float gx1 = __shfl_sync(0xffffffffu, A, 0), gy1 = __shfl_sync(0xffffffffu, B, 0);

    float C = 0.f, E = 0.f;
    if (lane < FP_K2) {
        /* Full 19x19 window [0..18] with centre index 9 and centre weight
         * G2[9]; c = column-smoothed value at col lane, e at row lane. */
        float c = p.G2[9] * sY[wid][9][lane];
        float e = p.G2[9] * sY[wid][lane][9];
        #pragma unroll
        for (int mm = 0; mm < 9; ++mm) {
            c += p.G2[mm] * (sY[wid][mm][lane] + sY[wid][18 - mm][lane]);
            e += p.G2[mm] * (sY[wid][lane][mm] + sY[wid][lane][18 - mm]);
        }
        C = p.D2[lane] * c; E = p.D2[lane] * e;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) { C += __shfl_down_sync(0xffffffffu, C, o); E += __shfl_down_sync(0xffffffffu, E, o); }
    float gx2 = __shfl_sync(0xffffffffu, C, 0), gy2 = __shfl_sync(0xffffffffu, E, 0);

    if (lane != 0) return;
    float g1 = sqrtf(gx1 * gx1 + gy1 * gy1);
    float g2 = sqrtf(gx2 * gx2 + gy2 * gy2);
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

    float zc = depth[(size_t)y * (size_t)p.W + (size_t)x];
    float d = 1.0f / fmaxf(zc, p.min_depth_m);

    /* CA centroid shift along u_rad: ONE fp_sample_rb_sol per tap loads BOTH
     * R and B (half the bilinear loads & sRGB decodes vs legacy). */
    float dt = 0.f;
    float rr = sqrtf(r2);
    int ca_ok = 0;
    if (rr > 0.50f && fabsf(ndotu) >= 0.7f) {
        ca_ok = 1;
        double sumR = 0.0, sumB = 0.0, wR = 0.0, wB = 0.0;
        for (int t = -2; t <= 2; ++t) {
            float fb_x = (float)x + (float)(t + 0.5f) * ux, fb_y = (float)y + (float)(t + 0.5f) * uy;
            float fm_x = (float)x + (float)(t - 0.5f) * ux, fm_y = (float)y + (float)(t - 0.5f) * uy;
            float Rp, Bp, Rm, Bm;
            fp_sample_rb_sol<kLinear>(rgb, fb_x, fb_y, p.W, p.H, Rp, Bp);
            fp_sample_rb_sol<kLinear>(rgb, fm_x, fm_y, p.W, p.H, Rm, Bm);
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
/* SoL kernel (4): single-block FP64 IRLS fit on compacted SMEM samples */
/* ------------------------------------------------------------------ */

/* Fused multi-value block reduction: one warp+block shuffle pass, ONE barrier
 * per call (double-buffered redDB so the next call never WAR-clobbers values
 * other threads are still reading). Every thread then sums the 8 warp partials
 * locally in an identical order -> identical bits block-wide, no broadcast
 * barrier needed. NVals <= 16. `buf` is a per-thread parity counter held by
 * the CALLER (a register, never a shared variable): consecutive calls must use
 * different buffers because no barrier separates one call's reads from the
 * next call's writes; calls two apart are separated by the previous call's
 * barrier, so alternating parity is race-free and fully deterministic. */
template<int NVals>
static __device__ void fp_red_sol(double* redDB, double v[NVals], double out[NVals], int buf) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        #pragma unroll
        for (int j = 0; j < NVals; ++j) v[j] += __shfl_down_sync(0xffffffffu, v[j], o);
    }
    /* FIXED stride of 16 doubles per warp per buffer: consecutive calls with
     * DIFFERENT NVals never alias each other's slots, so the parity flip is
     * race-free regardless of how NVals changes between calls. */
    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < NVals; ++j) redDB[buf * 128 + wid * 16 + j] = v[j];
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < NVals; ++j) {
        double acc = 0.0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) acc += redDB[buf * 128 + w * 16 + j];
        out[j] = acc;
    }
}

/* Optimal k>=0 and Huber loss for candidate df over the COMPACTED samples. */
static __device__ double fp_candidate_k_sol(const float* s_d, const float* s_coc, int count,
                                            double df, const FpParams& p,
                                            double* redDB, double* out_k) {
    const int tid = threadIdx.x;
    const double hd = (double)p.huber_delta;
    int par = 0; /* per-thread reduction buffer parity register */
    double k = 0.0;
    for (int it = 0; it < 3; ++it) {
        double v[2] = {0.0, 0.0};
        for (int i = tid; i < count; i += 256) {
            double a = fabs((double)s_d[i] - df);
            double m = (double)s_coc[i];
            double resid = m - k * a;
            double w = fmin(1.0, hd / fmax(fabs(resid), 1e-9));
            v[0] += w * a * m; v[1] += w * a * a;
        }
        double o[2]; fp_red_sol<2>(redDB, v, o, par++ & 1);
        k = (o[1] > 1e-12) ? fmax(o[0] / o[1], 0.0) : 0.0;
    }
    double v[1] = {0.0};
    for (int i = tid; i < count; i += 256) {
        double a = fabs((double)s_d[i] - df);
        double m = (double)s_coc[i];
        double r = m - k * a;
        double ar = fabs(r);
        v[0] += (ar <= hd) ? 0.5 * r * r : hd * (ar - 0.5 * hd);
    }
    double o[1]; fp_red_sol<1>(redDB, v, o, par++ & 1);
    *out_k = k;
    return o[0];
}

static __global__ void k_irls_fit_sol(FpParams p) {
    const int tid = threadIdx.x;
    int par = 0; /* per-thread reduction buffer parity register */
    /* Compact valid samples ONCE: 3*3072*4 + 3072*2 + 2*8*16*8 + scalars
     * ~= 45.2 KiB <= 48 KiB static SMEM -- zero extra DRAM scans across the
     * 64 coarse bins + golden-section + 12 IRLS iterations. */
    __shared__ float s_d[FP_N_CELLS];
    __shared__ float s_coc[FP_N_CELLS];
    __shared__ float s_r2[FP_N_CELLS];
    __shared__ unsigned short s_idx[FP_N_CELLS];
    __shared__ double redDB[2 * 8 * 16];
    __shared__ int s_cnt[256];
    __shared__ int s_base[256];
    __shared__ double s_wred[8][3];
    __shared__ int s_count;
    __shared__ double s_dmin, s_dmax;
    __shared__ double sA[3][3];
    __shared__ double sbvec[3];
    __shared__ double ssol[3];

    /* Pass 1: per-thread valid counts + local depth range over the stride. */
    int cnt = 0; double dmin = 1e300, dmax = -1e300;
    for (int cell = tid; cell < FP_N_CELLS; cell += 256) {
        if (g_cell_best[cell] == 0) continue;
        FpSample sm = g_samples[cell];
        if (!sm.valid) continue;
        ++cnt;
        double d = (double)sm.d;
        if (d < dmin) dmin = d;
        if (d > dmax) dmax = d;
    }
    s_cnt[tid] = cnt;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        cnt += __shfl_down_sync(0xffffffffu, cnt, o);
        dmin = fmin(dmin, __shfl_down_sync(0xffffffffu, dmin, o));
        dmax = fmax(dmax, __shfl_down_sync(0xffffffffu, dmax, o));
    }
    if ((tid & 31) == 0) {
        s_wred[tid >> 5][0] = (double)cnt;
        s_wred[tid >> 5][1] = dmin;
        s_wred[tid >> 5][2] = dmax;
    }
    __syncthreads();
    /* deterministic exclusive scan of the per-thread counts + block-wide
     * depth range (fixed-order sums over the 8 warp partials). */
    if (tid == 0) {
        int run = 0; double dmn = 1e300, dmx = -1e300;
        for (int t = 0; t < 256; ++t) { s_base[t] = run; run += s_cnt[t]; }
        s_count = run;
        for (int w = 0; w < 8; ++w) { dmn = fmin(dmn, s_wred[w][1]); dmx = fmax(dmx, s_wred[w][2]); }
        s_dmin = dmn; s_dmax = dmx;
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

    /* Pass 2: compact valid samples into shared memory (deterministic order:
     * thread-strided append under the exclusive-scan base offsets). */
    {
        int j = s_base[tid];
        for (int cell = tid; cell < FP_N_CELLS; cell += 256) {
            if (g_cell_best[cell] == 0) continue;
            FpSample sm = g_samples[cell];
            if (!sm.valid) continue;
            s_d[j] = sm.d; s_coc[j] = sm.coc; s_r2[j] = sm.r2;
            s_idx[j] = (unsigned short)cell;
            ++j;
        }
    }
    __syncthreads();

    /* ---- coarse grid + golden-section over focus disparity ---- */
    const double lo = s_dmin, hi = s_dmax;
    double best_loss = 1e300, best_df = lo, best_k = 0.0;
    const int NB = 64;
    for (int b = 0; b < NB; ++b) {
        double df = (hi > lo) ? lo + (hi - lo) * (double)b / (double)(NB - 1) : lo;
        double kk; double L = fp_candidate_k_sol(s_d, s_coc, count, df, p, redDB, &kk);
        if (L < best_loss) { best_loss = L; best_df = df; best_k = kk; }
    }
    /* golden-section refine within one bin around the best bin. f1/f2 are
     * evaluated ONCE before the loop and only the ONE new interior point is
     * evaluated per iteration (18 candidate calls instead of 48). */
    double step = (hi > lo) ? (hi - lo) / (double)(NB - 1) : 0.0;
    double gla = best_df - step, ghi = best_df + step;
    if (gla < lo) gla = lo; if (ghi > hi) ghi = hi;
    const double gr = 0.6180339887498949;
    double x1 = ghi - gr * (ghi - gla), x2 = gla + gr * (ghi - gla);
    double k1 = 0, k2 = 0;
    double f1 = 0.0, f2 = 0.0;
    if (ghi > gla) {
        f1 = fp_candidate_k_sol(s_d, s_coc, count, x1, p, redDB, &k1);
        f2 = fp_candidate_k_sol(s_d, s_coc, count, x2, p, redDB, &k2);
        if (f1 < best_loss) { best_loss = f1; best_df = x1; best_k = k1; }
        if (f2 < best_loss) { best_loss = f2; best_df = x2; best_k = k2; }
    }
    for (int it = 0; it < 16 && ghi > gla; ++it) {
        if (f1 < f2) { ghi = x2; x2 = x1; f2 = f1; k2 = k1; x1 = ghi - gr * (ghi - gla); f1 = fp_candidate_k_sol(s_d, s_coc, count, x1, p, redDB, &k1); }
        else { gla = x1; x1 = x2; f1 = f2; k1 = k2; x2 = gla + gr * (ghi - gla); f2 = fp_candidate_k_sol(s_d, s_coc, count, x2, p, redDB, &k2); }
        if (f1 < best_loss) { best_loss = f1; best_df = x1; best_k = k1; }
        if (f2 < best_loss) { best_loss = f2; best_df = x2; best_k = k2; }
    }

    /* ---- IRLS: init from grid best ---- */
    double alpha = best_k * best_df, beta = 0.0, kfit = best_k, d_f = best_df, cfield = 0.0;
    double ct_tukey = 4.685 * 0.15; /* updated before Tukey phase */
    double res2_acc = 0.0, inl_acc = 0.0;

    for (int iter = 0; iter < 12; ++iter) {
        /* MAD proxy for Tukey scale at the start of the Tukey phase. */
        if (iter == 8) {
            double v[2] = {0.0, 0.0};
            for (int i = tid; i < count; i += 256) {
                double sgn = ((d_f + cfield * (double)s_r2[i] - (double)s_d[i]) >= 0.0) ? 1.0 : -1.0;
                double o_ = sgn * (double)s_coc[i];
                double pred = alpha + beta * (double)s_r2[i] - kfit * (double)s_d[i];
                v[0] += o_ - pred;
            }
            double o0[2]; fp_red_sol<2>(redDB, v, o0, par++ & 1);
            double mean_res = o0[0] / (double)count;
            v[0] = 0.0;
            for (int i = tid; i < count; i += 256) {
                double sgn = ((d_f + cfield * (double)s_r2[i] - (double)s_d[i]) >= 0.0) ? 1.0 : -1.0;
                double o_ = sgn * (double)s_coc[i];
                double pred = alpha + beta * (double)s_r2[i] - kfit * (double)s_d[i];
                v[0] += fabs((o_ - pred) - mean_res);
            }
            double o1[2]; fp_red_sol<2>(redDB, v, o1, par++ & 1);
            ct_tukey = 4.685 * fmax(o1[0] / (double)count, 0.15);
        }

        /* One fused 11-way reduction per IRLS iteration (ONE barrier instead
         * of 33). */
        double v[11] = {0,0,0,0,0,0,0,0,0,0,0};
        for (int i = tid; i < count; i += 256) {
            double m=(double)s_coc[i], rr2=(double)s_r2[i], dd=(double)s_d[i];
            double sgn = ((d_f + cfield*rr2 - dd) >= 0.0)?1.0:-1.0;
            double o = sgn*m;
            double pred = alpha + beta*rr2 - kfit*dd;
            double res = o - pred;
            double wgt;
            if (iter < 8) { wgt = fmin(1.0,(double)p.huber_delta/fmax(fabs(res),1e-9)); }
            else { double ar=fabs(res); wgt = (ar<ct_tukey)? (1.0-(res*res)/(ct_tukey*ct_tukey)) : 0.0; wgt=wgt*wgt; }
            double nd=-dd;
            v[0]+=wgt; v[1]+=wgt*rr2; v[2]+=wgt*nd;
            v[3]+=wgt*rr2*rr2; v[4]+=wgt*rr2*nd; v[5]+=wgt*nd*nd;
            v[6]+=wgt*o; v[7]+=wgt*rr2*o; v[8]+=wgt*nd*o;
            /* RMSE excludes Tukey-rejected samples (wgt == 0). */
            if(wgt>0.0){ v[9]+=res*res; v[10]+=1.0; }
        }
        double o[11]; fp_red_sol<11>(redDB, v, o, par++ & 1);
        double tS00=o[0],tS01=o[1],tS02=o[2],tS11=o[3],tS12=o[4],tS22=o[5];
        double tT0=o[6],tT1=o[7],tT2=o[8];
        res2_acc=o[9]; inl_acc=o[10];

        /* Solve 3x3 normal equations with ridge 1e-9 in __shared__ memory
         * (never spills to a local stack frame). */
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

    /* Final cat-eye/aperture/CA pass over the compacted samples: crt/nx2/dt/
     * ca_ok are read from g_samples via the compacted s_idx list (one single
     * pass over valid cells only). */
    double v[10] = {0,0,0,0,0,0,0,0,0,0};
    for (int i = tid; i < count; i += 256) {
        FpSample sm = g_samples[s_idx[i]];
        double m=(double)s_coc[i], rr2=(double)s_r2[i], rr=sqrt(rr2);
        /* Cat-eye: separate c_rt bins -- radially aligned edges feed the radial
         * mean, tangentially aligned edges feed the tangential mean. */
        if(rr>0.55 && m>0.5){
            if(sm.crt>=0.7){ v[0]+=1; v[1]+=m; }
            else if(sm.crt<=0.3){ v[3]+=1; v[2]+=m; }
        }
        /* Aperture aspect: gate by edge normal orientation, weight by CoC. */
        if(m>0.5){
            if(sm.nx2>=0.7f){ v[4]+=1; v[5]+=m; }
            else if(sm.nx2<=0.3f){ v[7]+=1; v[6]+=m; }
        }
        if(sm.ca_ok){ v[8]+=rr*(double)sm.dt; v[9]+=rr2; }
    }
    double o[10]; fp_red_sol<10>(redDB, v, o, par++ & 1);
    double catn=o[0],catrad=o[1],cattann=o[3],cattan=o[2];
    double aspn=o[4],aspx=o[5],aspy=o[6],aspny=o[7];
    double canum=o[8],caden=o[9];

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
/* SoL kernel (5): signed CoC map write, 4 px/thread float4 fast path   */
/* ------------------------------------------------------------------ */
static __global__ void k_write_signed_coc_sol(float* __restrict__ out, const float* __restrict__ depth,
                                              FpParams p) {
    /* blockDim (32,8): each thread owns 4 consecutive horizontal pixels.
     * grid ((W+127)/128, (H+7)/8) covers every pixel exactly once. */
    __shared__ float s_kdfc[3];
    const int tid = threadIdx.y * 32 + threadIdx.x;
    if (tid == 0) {
        s_kdfc[0] = g_result.blur_slope_k;
        s_kdfc[1] = g_result.focus_disparity;
        s_kdfc[2] = g_result.field_curvature_c;
    }
    __syncthreads();
    const float k = s_kdfc[0], df = s_kdfc[1], c = s_kdfc[2];

    const int y = blockIdx.y * 8 + threadIdx.y;
    if (y >= p.H) return;
    const int x0 = (blockIdx.x * 32 + threadIdx.x) * 4;
    if (x0 >= p.W) return;

    const float* drow = depth + (size_t)y * (size_t)p.W;
    float* orow = out + (size_t)y * (size_t)p.W;
    const float cx = p.cx, cy = p.cy, inv_r2max = p.inv_r2max;

    if (x0 + 3 < p.W && ((((uintptr_t)(drow + x0)) | (uintptr_t)(orow + x0)) & 15u) == 0u) {
        /* Aligned float4 load/store for the full quad; zero %W / /W math. */
        float4 z4 = *reinterpret_cast<const float4*>(drow + x0);
        const float zs[4] = {z4.x, z4.y, z4.z, z4.w};
        float4 o4;
        float* os = &o4.x;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            float z = zs[q];
            if (!isfinite(z)) { os[q] = 0.f; continue; }
            float d = 1.0f / fmaxf(z, p.min_depth_m);
            float dx = (float)(x0 + q) - cx, dy = (float)y - cy;
            float r2 = (dx * dx + dy * dy) * inv_r2max;
            float val = k * (df + c * r2 - d);
            os[q] = fminf(fmaxf(val, -p.max_coc_px), p.max_coc_px);
        }
        *reinterpret_cast<float4*>(orow + x0) = o4;
    } else {
        /* Scalar tail (unaligned or partial quad). */
        for (int x = x0; x < p.W && x < x0 + 4; ++x) {
            float z = drow[x];
            if (!isfinite(z)) { orow[x] = 0.f; continue; }
            float d = 1.0f / fmaxf(z, p.min_depth_m);
            float dx = (float)x - cx, dy = (float)y - cy;
            float r2 = (dx * dx + dy * dy) * inv_r2max;
            float val = k * (df + c * r2 - d);
            orow[x] = fminf(fmaxf(val, -p.max_coc_px), p.max_coc_px);
        }
    }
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

/* Dynamic per-call rollback: FDIT_OPTICAL_FINGERPRINT_LEGACY=1 routes to the
 * verbatim legacy kernels for honest interleaved ABBA benchmarking. Checked on
 * EVERY API call; true iff the value is exactly the single character '1'. */
static bool fp_use_legacy() {
    const char* v = std::getenv("FDIT_OPTICAL_FINGERPRINT_LEGACY");
    return v && v[0] == '1' && v[1] == '\0';
}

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

    /* --- launch pipeline (dynamic per-call legacy/SoL routing) --- */
    k_zero_cells<<<(FP_N_CELLS + 255) / 256, 256, 0, stream>>>();
    dim3 egrid((width + 15) / 16, (height + 15) / 16), eblk(16, 16);
    if (fp_use_legacy()) {
        k_edge_scan_tiles<<<egrid, eblk, 0, stream>>>(d_rgb_hwc, d_depth_hw, p);
        k_measure_cell_winners<<<(FP_N_CELLS + 255) / 256, 256, 0, stream>>>(d_rgb_hwc, d_depth_hw, p);
        k_irls_fit<<<1, 256, 0, stream>>>(p);
        if (d_signed_coc_hw_opt) {
            size_t total = (size_t)width * (size_t)height;
            k_write_signed_coc<<<(unsigned int)((total + 255) / 256), 256, 0, stream>>>(d_signed_coc_hw_opt, d_depth_hw, p);
        }
    } else {
        /* Speed-of-Light default path. */
        p.cx = 0.5f * ((float)width - 1.0f);
        p.cy = 0.5f * ((float)height - 1.0f);
        float rcx = fmaxf(p.cx * p.cx + p.cy * p.cy, 1.0f);
        p.inv_r2max = 1.0f / rcx;
        if (p.input_is_linear) {
            k_edge_scan_tiles_sol<true><<<egrid, eblk, 0, stream>>>(d_rgb_hwc, d_depth_hw, p);
            k_measure_cell_winners_sol<true><<<FP_N_CELLS / 8, 256, 0, stream>>>(d_rgb_hwc, d_depth_hw, p);
        } else {
            k_edge_scan_tiles_sol<false><<<egrid, eblk, 0, stream>>>(d_rgb_hwc, d_depth_hw, p);
            k_measure_cell_winners_sol<false><<<FP_N_CELLS / 8, 256, 0, stream>>>(d_rgb_hwc, d_depth_hw, p);
        }
        k_irls_fit_sol<<<1, 256, 0, stream>>>(p);
        if (d_signed_coc_hw_opt) {
            dim3 wgrid((unsigned int)((width + 127) / 128), (unsigned int)((height + 7) / 8));
            dim3 wblk(32, 8);
            k_write_signed_coc_sol<<<wgrid, wblk, 0, stream>>>(d_signed_coc_hw_opt, d_depth_hw, p);
        }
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
