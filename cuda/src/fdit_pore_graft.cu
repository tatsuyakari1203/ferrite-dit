/*
 * Ferrite-DiT Wave FD-W15a — Pore Grafting + COFb OKLCH Mix (pure CUDA).
 *
 *   Algorithm 1: `fdit_pore_graft_rgb_f32` — Exact Band-1 bandpass change-gated pore grafting
 *   (3P `imaging_io.py:1432`). Separable horizontal + vertical Gaussian kernels with exact
 *   BORDER_REFLECT_101 folding (period-2(W-1) reflection, safe for tiny W/H), truncated radius
 *   R = min(max(1, ceil(3*sigma)), 64), normalized kernel weights computed once per sigma into a
 *   small device LUT carved from the caller workspace (no per-thread local arrays -> no spills).
 *   Low-frequency split at sigma_pore; optional CIE Lab Band-1 bandpass difference gate
 *   (IEC 61966-2-1 sRGB EOTF -> D65 XYZ -> Lab L in [0,100]); meso-scale delta smoothing with
 *   boost; smoothstep change gate; high-frequency recombination; optional protect-map lock.
 *   Gaussian-blur linearity is exploited on the orig/ai difference planes (Lab diff for the gate,
 *   RGB diff for the LF/HF split), cutting the separable-blur count from 7 pairs to 4 and shrinking
 *   the workspace; the horizontal pass is staged through shared memory.
 *   All temporaries are carved from the caller-provided 256B-aligned workspace with 256B-aligned
 *   offsets — zero hidden cudaMalloc, zero cudaMemcpy inside the hot path, CUDA-Graph capture safe.
 *   Non-finite input pixels are sanitized to 0.0f at every read so outputs are always finite.
 *
 *   Algorithm 2: `fdit_cofb_oklch_mix_rgb_f32` — COFb (arXiv:2606.15352) continuous chroma-gated
 *   OKLCH <-> Oklab interpolation. Single-pass kernel, 0 B workspace. Björn Ottosson exact Oklab
 *   forward/inverse; per-pixel blend of linear-Oklab lerp and shortest-arc polar OKLCH lerp gated by
 *   w = C_eff^n / (C_eff^n + sigma^n), C_eff = min(C_a, C_b), evaluated stably via r = C_eff/sigma;
 *   w = 1/(1+pow(r,-n)) for r > 0 else 0. t <= 0 / t >= 1 emit bitwise copies of A / B.
 *
 * Error codes (house style): NULL required pointer -> -1; bad dims/flag/cfg/overlap/misalignment/
 * insufficient workspace -> -2. Exact full aliasing where documented is allowed; partial overlap is
 * rejected. Kernels are grid-stride (grid <= 4096, block = 256) with int64_t element indexing and
 * are declared `static __global__` outside any anonymous namespace.
 */

#include "fdit_pore_graft.h"

#include <math.h>
#include <stdint.h>

/* ================================================================== */
/* Small shared helpers (file scope, internal linkage).               */
/* ================================================================== */

static inline bool pg_ptr_aligned4(const void* p) {
    return ((uintptr_t)p & (uintptr_t)3u) == 0u;
}

static inline uintptr_t pg_range_end(uintptr_t base, size_t n) {
    uintptr_t e = base + n;
    if (e < base) e = ~(uintptr_t)0;   /* saturate on wrap: wrap-free ranges */
    return e;
}

static inline bool pg_overlap(const void* pa, size_t na, const void* pb, size_t nb) {
    const uintptr_t a = (uintptr_t)pa, b = (uintptr_t)pb;
    return a < pg_range_end(b, nb) && b < pg_range_end(a, na);
}

static inline unsigned pg_grid(int64_t n) {
    int64_t g = (n + 255) / 256;
    return g < 4096 ? (unsigned)g : 4096u;         /* grid <= 4096 per house contract */
}

static inline int64_t pg_align256(int64_t v) {
    return (v + 255) & ~((int64_t)255);
}

/* ================================================================== */
/* Device helpers.                                                     */
/* ================================================================== */

static __device__ __forceinline__ float pg_fin(float v) {
    return isfinite(v) ? v : 0.0f;                 /* sanitize non-finite to 0.0f */
}

static __device__ __forceinline__ float pg_clamp01(float v) {
    return fminf(fmaxf(v, 0.0f), 1.0f);
}

/* BORDER_REFLECT_101 index folding for arbitrary |i| and tiny n: period p = 2*(n-1). */
static __device__ __forceinline__ int pg_refl(int64_t i, int n) {
    if (n <= 1) return 0;
    const int64_t p = (int64_t)2 * (n - 1);
    int64_t r = i % p;
    if (r < 0) r += p;
    if (r > (int64_t)(n - 1)) r = p - r;
    return (int)r;
}

static __device__ __forceinline__ float pg_srgb_decode_f(float c) {
    if (!(c > 0.04045f)) return c * (1.0f / 12.92f);
    return powf((c + 0.055f) * (1.0f / 1.055f), 2.4f);
}

static __device__ __forceinline__ float pg_srgb_encode_f(float c) {
    if (c <= 0.0031308f) return c * 12.92f;
    return 1.055f * powf(c, 1.0f / 2.4f) - 0.055f;
}

/* IEC 61966-2-1 sRGB EOTF + D65 XYZ -> CIE Lab (L in [0,100]). */
static __device__ void pg_rgb_to_lab_f(float r, float g, float b, int lin,
                                       float& L, float& A, float& Bc) {
    if (!lin) {
        r = pg_srgb_decode_f(r); g = pg_srgb_decode_f(g); b = pg_srgb_decode_f(b);
        r = pg_fin(r); g = pg_fin(g); b = pg_fin(b);      /* pow domain guard */
    }
    const float X = 0.4124564f * r + 0.3575761f * g + 0.1804375f * b;
    const float Y = 0.2126729f * r + 0.7151522f * g + 0.0721750f * b;
    const float Z = 0.0193339f * r + 0.1191920f * g + 0.9503041f * b;
    const float eps = 216.0f / 24389.0f;                  /* 6^6/29^3 */
    const float kappa = 24389.0f / 27.0f;                 /* 29^3/3^3 */
    const float rx = X / 0.95047f, ry = Y / 1.0f, rz = Z / 1.08883f;   /* D65 white */
    const float fx = (rx > eps) ? cbrtf(rx) : (kappa * rx + 16.0f) * (1.0f / 116.0f);
    const float fy = (ry > eps) ? cbrtf(ry) : (kappa * ry + 16.0f) * (1.0f / 116.0f);
    const float fz = (rz > eps) ? cbrtf(rz) : (kappa * rz + 16.0f) * (1.0f / 116.0f);
    L  = 116.0f * fy - 16.0f;
    A  = 500.0f * (fx - fy);
    Bc = 200.0f * (fy - fz);
}

/* Björn Ottosson exact Oklab forward / inverse (FP32 device form). */
static __device__ void pg_oklab_fwd_f(float r, float g, float b,
                                      float& L, float& A, float& Bc) {
    const float l = 0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b;
    const float m = 0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b;
    const float s = 0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b;
    const float l_ = cbrtf(l), m_ = cbrtf(m), s_ = cbrtf(s);
    L  = 0.2104542553f * l_ + 0.7936177850f * m_ - 0.0040720468f * s_;
    A  = 1.9779984951f * l_ - 2.4285922050f * m_ + 0.4505937099f * s_;
    Bc = 0.0259040371f * l_ + 0.7827717662f * m_ - 0.8086757660f * s_;
}

static __device__ void pg_oklab_inv_f(float L, float A, float Bc,
                                      float& r, float& g, float& b) {
    const float l_ = L + 0.3963377774f * A + 0.2158037573f * Bc;
    const float m_ = L - 0.1055613458f * A - 0.0638541728f * Bc;
    const float s_ = L - 0.0894841775f * A - 1.2914855480f * Bc;
    const float l = l_ * l_ * l_, m = m_ * m_ * m_, s = s_ * s_ * s_;
    r = +4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s;
    g = -1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s;
    b = -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s;
}

/* ================================================================== */
/* __global__ kernels — static, file scope, outside anonymous names.   */
/* ================================================================== */

/* Normalized truncated-Gaussian kernel weights for k in [-R, R] into kw[0 .. 2R]. */
static __global__ void pg_k_fill_lut(float* __restrict__ kw, float sigma, int R) {
    /* Single thread: two-pass recompute keeps LOCAL:0 (no per-thread weight array). */
    const float s2 = 2.0f * sigma * sigma;
    float sum = 0.0f;
    for (int k = -R; k <= R; ++k) {
        const float d = (float)k;
        sum += expf(-(d * d) / s2);
    }
    const float inv = 1.0f / sum;
    for (int k = -R; k <= R; ++k) {
        const float d = (float)k;
        kw[k + R] = expf(-(d * d) / s2) * inv;
    }
}

/* Horizontal Gaussian pass staged through shared memory: each block tiles TH rows x TW columns; the
 * halo [x0-R, x0+TW+R) is loaded once per staged row with BORDER_REFLECT_101 folding applied at load
 * time, so the inner accumulation is mod-free smem reads (kw is staged into smem too). Requires
 * R <= 64 and ch <= 3 (guaranteed by radius_of and every call site). */
static __global__ void pg_k_blur_h_smem(const float* __restrict__ src, float* __restrict__ dst,
                                        int W, int H, int ch, int R, const float* __restrict__ kw) {
    const int TW = 64;
    const int TH = 8;
    const int SW = TW + 2 * R;                          /* slots staged per row */
    __shared__ float s_tile[TH * (TW + 128) * 3];       /* worst case R=64, ch=3 -> 18 KB */
    __shared__ float s_kw[129];                         /* worst case 2R+1 = 129 */

    const int tiles_x = (W + TW - 1) / TW;
    const int64_t n_tiles = (int64_t)tiles_x * ((H + TH - 1) / TH);
    for (int64_t t = blockIdx.x; t < n_tiles; t += gridDim.x) {   /* one tile per block iteration */
        const int tx = (int)(t % tiles_x);
        const int ty = (int)(t / tiles_x);
        const int x0 = tx * TW;
        const int y0 = ty * TH;
        const int rows = (H - y0) < TH ? (H - y0) : TH;
        for (int j = (int)threadIdx.x; j < 2 * R + 1; j += (int)blockDim.x) s_kw[j] = kw[j];
        const int64_t slot_ch = (int64_t)SW * ch;
        const int64_t n_load = (int64_t)rows * slot_ch;
        for (int64_t j = threadIdx.x; j < n_load; j += blockDim.x) {
            const int r    = (int)(j / slot_ch);
            const int rem  = (int)(j - (int64_t)r * slot_ch);
            const int slot = rem / ch;
            const int ci   = rem - slot * ch;
            const int sx   = pg_refl((int64_t)x0 - R + slot, W);
            s_tile[(r * SW + slot) * ch + ci] = pg_fin(src[((int64_t)(y0 + r) * W + sx) * ch + ci]);
        }
        __syncthreads();
        const int64_t pix_ch = (int64_t)TW * ch;
        const int64_t n_out = (int64_t)rows * pix_ch;
        for (int64_t j = threadIdx.x; j < n_out; j += blockDim.x) {
            const int r   = (int)(j / pix_ch);
            const int rem = (int)(j - (int64_t)r * pix_ch);
            const int cx  = rem / ch;
            const int ci  = rem - cx * ch;
            const int x   = x0 + cx;
            if (x >= W) continue;
            float acc = 0.0f;
            /* Slot of tap k=0 is cx + R: staged slot s holds column x0 - R + s (see load loop), so
             * column x + k = x0 + cx + k lives at slot cx + R + k. The +R offset was previously
             * missing -> reads drifted into the previous row / outside the halo (OOB smem). */
            const int64_t rowbase = (int64_t)r * SW + cx + R;
            for (int k = -R; k <= R; ++k) {
                acc += s_kw[k + R] * s_tile[(rowbase + k) * ch + ci];
            }
            dst[((int64_t)(y0 + r) * W + x) * ch + ci] = acc;
        }
        __syncthreads();                                           /* smem reuse guard for next tile */
    }
}

/* Vertical Gaussian pass staged through shared memory over the flattened [H, W*ch] grid: each block
 * tiles TH rows x TC columns; the halo [y0-R, y0+TH+R) is loaded once per staged column with
 * BORDER_REFLECT_101 folding applied at load time (no horizontal halo is needed: the blur runs along
 * rows), so the inner accumulation is mod-free smem reads (kw is staged into smem too). Requires
 * R <= 64 (guaranteed by radius_of). */
static __global__ void pg_k_blur_v_smem(const float* __restrict__ src, float* __restrict__ dst,
                                        int Wch, int H, int R, const float* __restrict__ kw) {
    const int TC = 32;                          /* columns per tile over the W*ch axis */
    const int TH = 32;                          /* rows per tile */
    const int SH = TH + 2 * R;                  /* staged rows incl. halo (R <= 64 -> SH <= 160) */
    __shared__ float s_tile[(TH + 128) * TC];   /* worst case R=64 -> 20 KB */
    __shared__ float s_kw[129];                 /* worst case 2R+1 = 129 */

    const int tiles_x = (Wch + TC - 1) / TC;
    const int64_t n_tiles = (int64_t)tiles_x * ((H + TH - 1) / TH);
    for (int64_t t = blockIdx.x; t < n_tiles; t += gridDim.x) {   /* one tile per block iteration */
        const int tx = (int)(t % tiles_x);
        const int ty = (int)(t / tiles_x);
        const int c0 = tx * TC;
        const int y0 = ty * TH;
        const int rows = (H - y0) < TH ? (H - y0) : TH;
        const int cols = (Wch - c0) < TC ? (Wch - c0) : TC;
        for (int j = (int)threadIdx.x; j < 2 * R + 1; j += (int)blockDim.x) s_kw[j] = kw[j];
        const int64_t n_load = (int64_t)SH * TC;
        for (int64_t j = threadIdx.x; j < n_load; j += blockDim.x) {
            const int r  = (int)(j / TC);
            const int c  = (int)(j - (int64_t)r * TC);
            const int sy = pg_refl((int64_t)y0 - R + r, H);
            s_tile[r * TC + c] = ((c0 + c) < Wch) ? pg_fin(src[(int64_t)sy * Wch + c0 + c]) : 0.0f;
        }
        __syncthreads();
        const int64_t n_out = (int64_t)rows * TC;
        for (int64_t j = threadIdx.x; j < n_out; j += blockDim.x) {
            const int r = (int)(j / TC);
            const int c = (int)(j - (int64_t)r * TC);
            if (c >= cols) continue;
            float acc = 0.0f;
            for (int k = -R; k <= R; ++k) {
                /* staged slot s holds source row y0 - R + s (see load loop), so row y0+r+k
                 * lives at staged index r + k + R; range [0, SH) for r < rows. */
                acc += s_kw[k + R] * s_tile[((r + k + R) * TC) + c];
            }
            dst[(int64_t)(y0 + r) * Wch + c0 + c] = acc;
        }
        __syncthreads();                                           /* smem reuse guard for next tile */
    }
}

/* Lab difference plane: lab_diff = lab(fin(orig)) - lab(fin(ai)) per pixel/channel. Gaussian blur
 * is linear, so blurring this single plane yields G(lo/hi)(orig_lab) - G(lo/hi)(ai_lab) and halves
 * the Band-1 gate blur work. Inputs are sanitized exactly like the per-image conversion path. */
static __global__ void pg_k_lab_diff(const float* __restrict__ orig, const float* __restrict__ ai,
                                     float* __restrict__ lab_diff, int64_t npx, int lin) {
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < npx; i += stride) {
        const int64_t o = i * 3;
        const float r0 = pg_fin(orig[o]), g0 = pg_fin(orig[o + 1]), b0 = pg_fin(orig[o + 2]);
        const float r1 = pg_fin(ai[o]), g1 = pg_fin(ai[o + 1]), b1v = pg_fin(ai[o + 2]);
        float L0, A0, B0, L1, A1, B1;
        pg_rgb_to_lab_f(r0, g0, b0, lin, L0, A0, B0);
        pg_rgb_to_lab_f(r1, g1, b1v, lin, L1, A1, B1);
        lab_diff[o]     = L0 - L1;
        lab_diff[o + 1] = A0 - A1;
        lab_diff[o + 2] = B0 - B1;
    }
}

/* delta_raw[p] = sqrt(sum_c ((G_hi(diff_lab) - G_lo(diff_lab))*0.01)^2). By blur linearity this
 * equals the two-image bandpass difference magnitude ((glo_a-ghi_a) - (glo_o-ghi_o))*0.01 up to FP
 * rounding (the sign flip inside the square is immaterial). */
static __global__ void pg_k_b1_delta(const float* __restrict__ glo_d, const float* __restrict__ ghi_d,
                                     float* __restrict__ delta, int64_t npx) {
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < npx; i += stride) {
        const int64_t o = i * 3;
        float acc = 0.0f;
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            const float d = (ghi_d[o + c] - glo_d[o + c]) * 0.01f;
            acc += d * d;
        }
        delta[i] = sqrtf(acc + 1e-10f);
    }
}

/* bandpass_gate == 0 path: delta_raw[p] = max_c |orig - ai| over RGB. */
static __global__ void pg_k_absdiff_max(const float* __restrict__ orig, const float* __restrict__ ai,
                                        float* __restrict__ delta, int64_t npx) {
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < npx; i += stride) {
        const int64_t o = i * 3;
        float m0 = fabsf(pg_fin(orig[o]) - pg_fin(ai[o]));
        float m1 = fabsf(pg_fin(orig[o + 1]) - pg_fin(ai[o + 1]));
        float m2 = fabsf(pg_fin(orig[o + 2]) - pg_fin(ai[o + 2]));
        delta[i] = fmaxf(m0, fmaxf(m1, m2));
    }
}

/* delta_eff[p] = max(delta_raw[p], delta_meso[p] * meso_boost), in-place on delta_raw. */
static __global__ void pg_k_delta_eff(float* __restrict__ delta_raw,
                                      const float* __restrict__ delta_meso,
                                      int64_t npx, float meso_boost) {
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < npx; i += stride) {
        delta_raw[i] = fmaxf(pg_fin(delta_raw[i]), pg_fin(delta_meso[i]) * meso_boost);
    }
}

/* diff_rgb[p,c] = fin(orig[p,c]) - fin(ai[p,c]): the single source for the sigma_pore low-frequency
 * split. By blur linearity G_sp(diff_rgb) == lf_orig - lf_ai and diff_rgb - G_sp(diff_rgb) ==
 * hf_orig - hf_ai, so one blurred plane replaces the per-image LF/HF quartet. */
static __global__ void pg_k_rgb_diff(const float* __restrict__ orig, const float* __restrict__ ai,
                                     float* __restrict__ dst, int64_t n3) {
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n3; i += stride) {
        dst[i] = pg_fin(orig[i]) - pg_fin(ai[i]);
    }
}

/* Final composite: smoothstep change gate over delta_eff plus high-frequency recombination via the
 * linearity identities lf_ai + hfa == ai and hf_orig - hf_ai == diff_rgb - G_sp(diff_rgb), so the
 * base image d_ai is read at exactly the pixel index it is written (exact full-aliasing safe).
 * Protect-map lock copies orig bitwise when p >= 1.0f (no FMA blend rounding). */
static __global__ void pg_k_composite(const float* __restrict__ d_ai, const float* __restrict__ diff_rgb,
                                      const float* __restrict__ lf_diff, const float* __restrict__ delta_eff,
                                      const float* __restrict__ orig_img, const float* __restrict__ protect_opt,
                                      float* __restrict__ out_img, int64_t npx,
                                      float defect_thresh, float pore_strength) {
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    const float lo = 0.5f * defect_thresh;
    const float hi = 1.5f * defect_thresh;
    const float inv_span = 1.0f / fmaxf(hi - lo, 1e-6f);
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < npx; i += stride) {
        const int64_t o = i * 3;
        const float de = pg_fin(delta_eff[i]);
        float t = (de - lo) * inv_span;
        t = pg_clamp01(t);
        const float m_cleaned = t * t * (3.0f - 2.0f * t);      /* smoothstep */
        const float ks = (1.0f - m_cleaned) * pore_strength;    /* gate */
        const float has_prot = (protect_opt != nullptr) ? 1.0f : 0.0f;
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            const float hf = pg_fin(diff_rgb[o + c]) - pg_fin(lf_diff[o + c]);
            float v = pg_clamp01(pg_fin(pg_fin(d_ai[o + c]) + ks * hf));
            if (has_prot > 0.5f) {
                const float p = pg_clamp01(pg_fin(protect_opt[i]));
                const float os = pg_fin(orig_img[o + c]);
                v = (p >= 1.0f) ? os : (v * (1.0f - p) + os * p);   /* bitwise lock copy when locked */
            }
            out_img[o + c] = pg_fin(v);
        }
    }
}

/* COFb single-pass continuous chroma-gated OKLCH <-> Oklab mix. */
static __global__ void cf_k_mix(const float* __restrict__ A, const float* __restrict__ Bimg,
                                const float* __restrict__ tmap_opt, float* __restrict__ out_img,
                                int64_t npx, float t_scalar, float chroma_n, float chroma_sigma,
                                int lin) {
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < npx; i += stride) {
        const int64_t o = i * 3;
        const float raw_t = (tmap_opt != nullptr) ? pg_fin(tmap_opt[i]) : t_scalar;

        /* Exact endpoint invariants: bitwise copies for finite inputs (sanitized otherwise). */
        if (!(raw_t > 0.0f)) {                       /* t <= 0 or NaN -> copy A */
            out_img[o]     = pg_fin(A[o]);
            out_img[o + 1] = pg_fin(A[o + 1]);
            out_img[o + 2] = pg_fin(A[o + 2]);
            continue;
        }
        if (raw_t >= 1.0f) {                         /* t >= 1 -> copy B */
            out_img[o]     = pg_fin(Bimg[o]);
            out_img[o + 1] = pg_fin(Bimg[o + 1]);
            out_img[o + 2] = pg_fin(Bimg[o + 2]);
            continue;
        }

        const float tc = raw_t;                      /* already in (0, 1) */
        float ar = pg_fin(A[o]), ag = pg_fin(A[o + 1]), ab = pg_fin(A[o + 2]);
        float br = pg_fin(Bimg[o]), bg = pg_fin(Bimg[o + 1]), bb = pg_fin(Bimg[o + 2]);
        if (!lin) {
            ar = pg_fin(pg_srgb_decode_f(ar)); ag = pg_fin(pg_srgb_decode_f(ag)); ab = pg_fin(pg_srgb_decode_f(ab));
            br = pg_fin(pg_srgb_decode_f(br)); bg = pg_fin(pg_srgb_decode_f(bg)); bb = pg_fin(pg_srgb_decode_f(bb));
        }

        float La, Aa, Ba, Lb, Ab_, Bb;               /* Bb shadows blue channel name; fine locally */
        pg_oklab_fwd_f(ar, ag, ab, La, Aa, Ba);
        pg_oklab_fwd_f(br, bg, bb, Lb, Ab_, Bb);

        /* Linear Oklab interpolation. */
        const float L_lin  = La + tc * (Lb - La);
        const float a_lin  = Aa + tc * (Ab_ - Aa);
        const float b_lin  = Ba + tc * (Bb - Ba);

        /* Polar OKLCH interpolation along the shortest angular arc. */
        const float Ca = sqrtf(Aa * Aa + Ba * Ba);
        const float Cb = sqrtf(Ab_ * Ab_ + Bb * Bb);
        const float ha = atan2f(Ba, Aa);
        const float hb = atan2f(Bb, Ab_);
        const float dh = remainderf(hb - ha, 6.283185307179586f);   /* shortest arc: wrap to [-pi, pi] */
        const float C_pol = Ca + tc * (Cb - Ca);
        const float h_pol = ha + tc * dh;
        const float a_pol = C_pol * cosf(h_pol);
        const float b_pol = C_pol * sinf(h_pol);

        /* Continuous differentiable chroma gate: w = C_eff^n / (C_eff^n + sigma^n), stable form. */
        const float C_eff = fminf(Ca, Cb);           /* achromatic endpoint -> w -> 0 smoothly */
        const float r = C_eff / chroma_sigma;
        const float w = (r > 0.0f) ? (1.0f / (1.0f + powf(r, -chroma_n))) : 0.0f;

        /* L_pol = lerp(L_a, L_b, t) is bitwise identical to the linear-Oklab L lerp, so only
           (a, b) need the gated blend. */
        const float a_out  = w * a_pol + (1.0f - w) * a_lin;
        const float b_outv = w * b_pol + (1.0f - w) * b_lin;

        float rr, gg, bb2;
        pg_oklab_inv_f(L_lin, a_out, b_outv, rr, gg, bb2);
        rr = pg_clamp01(pg_fin(rr)); gg = pg_clamp01(pg_fin(gg)); bb2 = pg_clamp01(pg_fin(bb2));
        if (!lin) {
            rr = pg_srgb_encode_f(rr); gg = pg_srgb_encode_f(gg); bb2 = pg_srgb_encode_f(bb2);
            rr = pg_fin(rr); gg = pg_fin(gg); bb2 = pg_fin(bb2);
        }
        out_img[o]     = rr;
        out_img[o + 1] = gg;
        out_img[o + 2] = bb2;
    }
}

/* ================================================================== */
/* Workspace layout — shared by fdit_pore_graft_workspace_bytes and    */
/* fdit_pore_graft_rgb_f32 so query and carve can never disagree.      */
/* ================================================================== */

/* Region plan (all offsets/sizes are byte counts relative to the workspace base):
 *   5 x [W*H*3 floats] planes: LABD (Lab-diff plane, later reused as the RGB-diff plane), T_SCR
 *     (separable-blur scratch), G_LO / G_HI (blurred Lab-diff bandpasses), LFD (low-pass of the RGB
 *     diff). Linearity of the Gaussian blur collapses the old per-image LF/HF/Lab quartet layout
 *     (9 RGB planes) down to 5.
 *   3 x [W*H floats]   buffers: delta_raw/delta_eff, delta_meso, delta_row (meso blur scratch)
 *   1 x Gaussian kernel LUT region (max 2*64+1 = 129 floats -> 516 B -> 768 B aligned)
 * Every region starts at a 256B-aligned offset relative to the base. Returns false on overflow. */
struct PgWorkspaceLayout {
    int64_t off[9];       /* byte offsets of the 9 regions */
    int64_t total_bytes;
};

static bool pg_layout(int64_t u, PgWorkspaceLayout& lay) {
    if (u <= 0 || u > (INT64_MAX / 128)) return false;          /* overflow guard */
    const int64_t rgb_sz = pg_align256((int64_t)u * 3 * (int64_t)sizeof(float));
    const int64_t d_sz   = pg_align256((int64_t)u * (int64_t)sizeof(float));
    const int64_t lut_sz = pg_align256(129 * (int64_t)sizeof(float));
    int64_t cur = 0;
    for (int i = 0; i < 5; ++i) { lay.off[i] = cur; cur += rgb_sz; }   /* LABD..LFD */
    for (int i = 0; i < 3; ++i) { lay.off[5 + i] = cur; cur += d_sz; } /* D_raw, D_meso, D_row */
    lay.off[8] = cur; cur += lut_sz;                                 /* LUT */
    if (cur < lay.off[8]) return false;                              /* wrap guard */
    lay.total_bytes = cur;
    return true;
}

/* ================================================================== */
/* Public API                                                          */
/* ================================================================== */

FDIT_API void fdit_pore_graft_default_config(FditPoreGraftConfig* out_cfg) {
    if (!out_cfg) return;                                   /* NULL-safe no-op */
    out_cfg->sigma_pore      = 1.8f;
    out_cfg->pore_strength   = 0.85f;
    out_cfg->defect_thresh   = 0.045f;
    out_cfg->meso_boost      = 1.35f;
    out_cfg->bandpass_gate   = 1;
    out_cfg->input_is_linear = 0;
    out_cfg->b1_lo_mult      = 0.56f;
    out_cfg->b1_hi_mult      = 7.8f;
}

FDIT_API int64_t fdit_pore_graft_workspace_bytes(int32_t width, int32_t height, int32_t bandpass_gate) {
    if (width <= 0 || height <= 0) return -2;
    if (bandpass_gate != 0 && bandpass_gate != 1) return -2;
    const int64_t u = (int64_t)width * (int64_t)height;
    PgWorkspaceLayout lay;
    if (!pg_layout(u, lay)) return -2;                      /* dims too large for a sane workspace */
    return lay.total_bytes;
}

FDIT_API int32_t fdit_pore_graft_rgb_f32(const float* d_orig_rgb_hwc, const float* d_ai_rgb_hwc,
                                         const float* d_protect_hw_opt, float* d_out_rgb_hwc,
                                         void* d_workspace, int64_t workspace_bytes,
                                         int32_t width, int32_t height,
                                         const FditPoreGraftConfig* cfg, cudaStream_t stream) {
    if (!d_orig_rgb_hwc || !d_ai_rgb_hwc || !d_out_rgb_hwc || !d_workspace || !cfg) return -1;
    if (width <= 0 || height <= 0) return -2;

    /* cfg validation: finite and inside documented ranges. */
    const float sp   = cfg->sigma_pore;
    const float ps   = cfg->pore_strength;
    const float thr  = cfg->defect_thresh;
    const float boost = cfg->meso_boost;
    if (!isfinite(sp) || !isfinite(ps) || !isfinite(thr) || !isfinite(boost)
        || !isfinite(cfg->b1_lo_mult) || !isfinite(cfg->b1_hi_mult)) return -2;
    if (sp < 0.6f || sp > 8.0f || ps < 0.0f || ps > 1.0f || thr < 1e-4f || thr > 1.0f
        || boost < 0.0f || boost > 4.0f || cfg->bandpass_gate != 0 && cfg->bandpass_gate != 1
        || cfg->input_is_linear != 0 && cfg->input_is_linear != 1
        || cfg->b1_lo_mult < 0.1f || cfg->b1_lo_mult > 2.0f
        || cfg->b1_hi_mult < 2.0f || cfg->b1_hi_mult > 16.0f) return -2;

    /* Alignment: images/protect/out at least 4B aligned; workspace must be 256B aligned so every
       carved interior buffer lands on a 256B boundary. */
    if (!pg_ptr_aligned4(d_orig_rgb_hwc) || !pg_ptr_aligned4(d_ai_rgb_hwc)
        || !pg_ptr_aligned4(d_out_rgb_hwc) || !pg_ptr_aligned4(d_workspace)) return -2;
    if (((uintptr_t)d_workspace & (uintptr_t)255u) != 0u) return -2;
    if (d_protect_hw_opt && !pg_ptr_aligned4(d_protect_hw_opt)) return -2;

    const int64_t u = (int64_t)width * (int64_t)height;
    PgWorkspaceLayout lay;
    if (!pg_layout(u, lay)) return -2;
    if (workspace_bytes < lay.total_bytes) return -2;       /* insufficient caller workspace */

    /* Overlap policy: exact full aliasing is allowed ONLY between equally sized buffers (the 3-channel
       RGB images); a cross-size alias such as d_out == d_protect races a 3ch write against a 1ch read
       and is rejected. Any overlap with the caller workspace is likewise rejected. */
    const size_t rgb_bytes = (size_t)u * 3 * sizeof(float);
    const size_t d_bytes   = (size_t)u * sizeof(float);
    const float* imgs[4] = { d_orig_rgb_hwc, d_ai_rgb_hwc, d_protect_hw_opt, d_out_rgb_hwc };
    const size_t img_sz[4] = { rgb_bytes, rgb_bytes, d_protect_hw_opt ? d_bytes : 0, rgb_bytes };
    for (int i = 0; i < 4; ++i) {
        if (!imgs[i]) continue;
        if (pg_overlap(imgs[i], img_sz[i], d_workspace, (size_t)workspace_bytes)) return -2;
        for (int j = i + 1; j < 4; ++j) {
            if (!imgs[j]) continue;
            if (imgs[i] == imgs[j]) {                       /* exact aliasing OK only at equal size */
                if (img_sz[i] != img_sz[j]) return -2;      /* e.g. d_out == d_protect: 3ch vs 1ch race */
                continue;
            }
            if (pg_overlap(imgs[i], img_sz[i], imgs[j], img_sz[j])) return -2;
        }
    }

    /* Derived Gaussian sigmas / radii (R capped at 64 -> max 129 taps fits the LUT region). */
    const float s_b1_lo = fminf(fmaxf(sp * cfg->b1_lo_mult, 0.8f), 1.5f);
    const float s_b1_hi = fminf(fmaxf(sp * cfg->b1_hi_mult, 8.0f), 20.0f);
    const float meso_sigma = fmaxf(2.5f, sp * 2.0f);
    auto radius_of = [](float sigma) {
        int R = (int)ceilf(3.0f * sigma);
        if (R < 1) R = 1;
        if (R > 64) R = 64;
        return R;
    };
    const int R_sp   = radius_of(sp);
    const int R_lo   = radius_of(s_b1_lo);
    const int R_hi   = radius_of(s_b1_hi);
    const int R_meso = radius_of(meso_sigma);

    /* Carve the workspace (all offsets are 256B aligned relative to the base). */
    unsigned char* ws_base = reinterpret_cast<unsigned char*>(d_workspace);
    float* LABD  = reinterpret_cast<float*>(ws_base + lay.off[0]);   /* Lab-diff plane; reused as RGB-diff plane */
    float* T_SCR = reinterpret_cast<float*>(ws_base + lay.off[1]);   /* separable-blur scratch */
    float* G_LO  = reinterpret_cast<float*>(ws_base + lay.off[2]);   /* G_lo(Lab diff) */
    float* G_HI  = reinterpret_cast<float*>(ws_base + lay.off[3]);   /* G_hi(Lab diff) */
    float* LFD   = reinterpret_cast<float*>(ws_base + lay.off[4]);   /* G_sp(RGB diff) low-pass */
    float* D_raw  = reinterpret_cast<float*>(ws_base + lay.off[5]);   /* delta_raw -> delta_eff */
    float* D_meso = reinterpret_cast<float*>(ws_base + lay.off[6]);
    float* D_row  = reinterpret_cast<float*>(ws_base + lay.off[7]);  /* meso blur row scratch */
    float* LUT    = reinterpret_cast<float*>(ws_base + lay.off[8]);

    const int lin = cfg->input_is_linear;
    const int gate = cfg->bandpass_gate;

    /* Host-side separable blur pair: smem-staged h(src -> tmp), v(tmp -> dst), filling the LUT first. */
    auto blur_pair = [&](const float* src, float* tmp, float* dst, int ch, int R, float sigma) {
        pg_k_fill_lut<<<1, 1, 0, stream>>>(LUT, sigma, R);
        const int64_t n_el = (int64_t)width * (int64_t)height * ch;
        pg_k_blur_h_smem<<<pg_grid(n_el), 256, 0, stream>>>(src, tmp, width, height, ch, R, LUT);
        pg_k_blur_v_smem<<<pg_grid(n_el), 256, 0, stream>>>(tmp, dst, (int)((int64_t)width * ch), height, R, LUT);
    };

    if (gate == 1) {
        /* --- Band-1 bandpass difference gate in CIE Lab via blur linearity on lab_diff (4 blurs total
         *     for the whole pipeline instead of 7): G_lo/G_hi of the single diff plane replace the
         *     per-image lo/hi blur pairs. --- */
        pg_k_lab_diff<<<pg_grid(u), 256, 0, stream>>>(d_orig_rgb_hwc, d_ai_rgb_hwc, LABD, u, lin);
        blur_pair(LABD, T_SCR, G_LO, 3, R_lo, s_b1_lo);      /* G_lo(orig_lab - ai_lab) */
        blur_pair(LABD, T_SCR, G_HI, 3, R_hi, s_b1_hi);      /* G_hi(orig_lab - ai_lab) */
        pg_k_b1_delta<<<pg_grid(u), 256, 0, stream>>>(G_LO, G_HI, D_raw, u);
    } else {
        /* --- RGB abs-diff gate --- */
        pg_k_absdiff_max<<<pg_grid(u), 256, 0, stream>>>(d_orig_rgb_hwc, d_ai_rgb_hwc, D_raw, u);
    }

    /* --- Meso-scale delta smoothing + boost --- */
    blur_pair(D_raw, D_row, D_meso, 1, R_meso, meso_sigma);
    pg_k_delta_eff<<<pg_grid(u), 256, 0, stream>>>(D_raw, D_meso, u, boost);

    /* --- Low-frequency split at sigma_pore on the single RGB diff plane (the LABD region is dead
     *     after the gate combine and is reused as the diff plane; one blurred plane replaces the
     *     per-image LF/HF quartet by linearity). --- */
    pg_k_rgb_diff<<<pg_grid(u * 3), 256, 0, stream>>>(d_orig_rgb_hwc, d_ai_rgb_hwc, LABD, u * 3);
    blur_pair(LABD /*diff*/, T_SCR, LFD, 3, R_sp, sp);       /* G_sp(orig - ai) == lf_orig - lf_ai */

    /* --- Final composite (reads d_ai/diff/lf-diff only at the pixel index it writes -> exact full
     *     aliasing safe) --- */
    pg_k_composite<<<pg_grid(u), 256, 0, stream>>>(d_ai_rgb_hwc, LABD /*diff*/, LFD, D_raw,
                                                   d_orig_rgb_hwc, d_protect_hw_opt,
                                                   d_out_rgb_hwc, u, thr, ps);
    return 0;                                                 /* no sync / no alloc: graph-capture safe */
}

FDIT_API int32_t fdit_cofb_oklch_mix_rgb_f32(const float* d_rgb_a_hwc, const float* d_rgb_b_hwc,
                                             const float* d_t_hw_opt, float* d_out_rgb_hwc,
                                             int32_t width, int32_t height,
                                             float t_scalar, float chroma_n, float chroma_sigma,
                                             int32_t input_is_linear, cudaStream_t stream) {
    if (!d_rgb_a_hwc || !d_rgb_b_hwc || !d_out_rgb_hwc) return -1;
    if (width <= 0 || height <= 0) return -2;
    if (!isfinite(t_scalar) || !isfinite(chroma_n) || !isfinite(chroma_sigma)) return -2;
    if (chroma_n < 1.0f || chroma_n > 12.0f) return -2;
    if (chroma_sigma < 1e-4f || chroma_sigma > 0.5f) return -2;
    if (input_is_linear != 0 && input_is_linear != 1) return -2;
    if (!pg_ptr_aligned4(d_rgb_a_hwc) || !pg_ptr_aligned4(d_rgb_b_hwc) || !pg_ptr_aligned4(d_out_rgb_hwc)) return -2;
    if (d_t_hw_opt && !pg_ptr_aligned4(d_t_hw_opt)) return -2;

    const int64_t npx = (int64_t)width * (int64_t)height;
    const size_t rgb_bytes = (size_t)npx * 3 * sizeof(float);
    const size_t t_bytes   = (size_t)npx * sizeof(float);

    /* Exact full aliasing among A/B/out allowed only at equal size (single pass reads each pixel
       before writing); a cross-size alias such as d_out == d_t_hw_opt races a 3ch write against a 1ch
       read and is rejected; partial overlap rejected. */
    const float* bufs[4] = { d_rgb_a_hwc, d_rgb_b_hwc, d_t_hw_opt ? d_t_hw_opt : nullptr, d_out_rgb_hwc };
    const size_t bufs_sz[4] = { rgb_bytes, rgb_bytes, d_t_hw_opt ? t_bytes : 0, rgb_bytes };
    for (int i = 0; i < 4; ++i) {
        if (!bufs[i]) continue;
        for (int j = i + 1; j < 4; ++j) {
            if (!bufs[j]) continue;
            if (bufs[i] == bufs[j]) {                       /* exact aliasing OK only at equal size */
                if (bufs_sz[i] != bufs_sz[j]) return -2;    /* e.g. d_out == d_t_hw_opt: 3ch vs 1ch race */
                continue;
            }
            if (pg_overlap(bufs[i], bufs_sz[i], bufs[j], bufs_sz[j])) return -2;
        }
    }

    cf_k_mix<<<pg_grid(npx), 256, 0, stream>>>(d_rgb_a_hwc, d_rgb_b_hwc, d_t_hw_opt, d_out_rgb_hwc,
                                               npx, t_scalar, chroma_n, chroma_sigma, (int)input_is_linear);
    return 0;                                                 /* no sync / no alloc: graph-capture safe */
}
