/* Ferrite-DiT Wave FD-W18d — Pure-CUDA Edge-Aware Guided Mask Refinement,
 * Choke/Expand & Soft Feather (fdit_mask_feather). Zero internal allocations,
 * CUDA-Graph capture safe (kernel launches only on the caller stream). All
 * kernels are static __global__ at file scope outside any anonymous namespace;
 * all host helpers are static so nm -g --defined-only exports only the three
 * FDIT_API C symbols. No local stack arrays inside kernels (scalar registers
 * only -> ptxas reports 0 bytes stack frame / 0 spills on sm_80 & sm_120). */

#include "fdit_mask_feather.h"

#include <math.h>
#include <stdint.h>
#include <stddef.h>

#define FD_MF_BLOCK 256
#define FD_MF_SEG   128   /* per-thread run length for sliding-window box passes */
#define FD_MF_TILE_H FD_MF_BLOCK          /* horizontal box tile: contiguous cols/block */
#define FD_MF_TILE_X 32                   /* vertical box tile columns */
#define FD_MF_TILE_Y (FD_MF_BLOCK / FD_MF_TILE_X)  /* vertical box tile rows (TX*TY==block) */

/* ------------------------------------------------------------------ */
/* Device helpers (inline scalar floats only — never host constexpr). */
/* ------------------------------------------------------------------ */

static __device__ __forceinline__ float fd_mf_clamp01(float v) {
    if (!isfinite(v)) return 0.0f;        /* NaN/Inf -> exact 0.0f */
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

static __device__ __forceinline__ int fd_mf_clampi(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static __device__ __forceinline__ float fd_mf_srgb_to_linear(float c) {
    return c <= 0.04045f ? c * (1.0f / 12.92f)
                         : powf((c + 0.055f) * (1.0f / 1.055f), 2.4f);
}

/* Sanitize one guide channel: non-finite -> 0, optional sRGB decode, clamp [0,1]. */
static __device__ __forceinline__ float fd_mf_chan(float c, int linear) {
    float v = isfinite(c) ? c : 0.0f;
    if (!linear) v = fd_mf_srgb_to_linear(v);
    return fd_mf_clamp01(v);
}

/* ------------------------------------------------------------------ */
/* Kernels                                                             */
/* ------------------------------------------------------------------ */

/* (a) Sanitize guide RGB -> luma plane I, and raw mask -> plane p. */
static __global__ void fd_mf_sanitize_kernel(const float* __restrict__ guide,
                                             const float* __restrict__ raw,
                                             float* __restrict__ Ibuf,
                                             float* __restrict__ pbuf,
                                             int W, int H, int linear) {
    const size_t n = (size_t)W * (size_t)H;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        int y = (int)(i / (size_t)W);
        int x = (int)(i - (size_t)y * (size_t)W);
        size_t g = ((size_t)y * (size_t)W + (size_t)x) * 3u;
        float r = fd_mf_chan(guide[g + 0], linear);
        float gg = fd_mf_chan(guide[g + 1], linear);
        float b = fd_mf_chan(guide[g + 2], linear);
        Ibuf[i] = 0.2126f * r + 0.7152f * gg + 0.0722f * b;
        float m = raw[i];
        pbuf[i] = isfinite(m) ? fd_mf_clamp01(m) : 0.0f;
    }
}

/* (b) Separable morphological choke/expand passes (replicate-padded taps). */
static __global__ void fd_mf_morph_h_kernel(const float* __restrict__ src,
                                            float* __restrict__ dst,
                                            int W, int H, int R, int isMin) {
    const size_t n = (size_t)W * (size_t)H;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        int y = (int)(i / (size_t)W);
        int x = (int)(i - (size_t)y * (size_t)W);
        const float* row = src + (size_t)y * (size_t)W;
        float acc = row[fd_mf_clampi(x - R, 0, W - 1)];
        for (int d = -R + 1; d <= R; ++d) {
            float v = row[fd_mf_clampi(x + d, 0, W - 1)];
            acc = isMin ? fminf(acc, v) : fmaxf(acc, v);
        }
        dst[i] = acc;
    }
}

static __global__ void fd_mf_morph_v_kernel(const float* __restrict__ src,
                                            float* __restrict__ dst,
                                            int W, int H, int R, int isMin) {
    const size_t n = (size_t)W * (size_t)H;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        int y = (int)(i / (size_t)W);
        int x = (int)(i - (size_t)y * (size_t)W);
        float acc = src[(size_t)fd_mf_clampi(y - R, 0, H - 1) * (size_t)W + (size_t)x];
        for (int d = -R + 1; d <= R; ++d) {
            float v = src[(size_t)fd_mf_clampi(y + d, 0, H - 1) * (size_t)W + (size_t)x];
            acc = isMin ? fminf(acc, v) : fmaxf(acc, v);
        }
        dst[i] = acc;
    }
}

/* Guided-filter box passes: exact separable sliding-window means over the
 * replicate-padded window semantics
 *   mean_j = (1/(2R+1)) * sum_{i=j-R}^{j+R} x[clamp(i,0,dim-1)],
 * i.e., the divisor is exactly (2R+1): every replicated boundary tap counts as
 * its own term (windows are NOT normalized by distinct-index count).
 * All three passes are coalesced across contiguous x/y tiles staged through
 * shared memory (global loads/stores run along the contiguous axis), and all
 * index arithmetic is int64-safe ((size_t)/(long long) offsets) for 26MP+.
 * Source and destination planes are always disjoint per launch (race-free). */

/* Horizontal box of A, B, A*A, A*B -> four output planes (stage H1).
 * Coalesced: each block stages a halo-padded tile of FD_MF_TILE_H contiguous
 * columns of one row in shared memory; one thread per contiguous column sums
 * the (2R+1) replicate taps and stores contiguously. */
static __global__ void fd_mf_box_h4_kernel(const float* __restrict__ A,
                                           const float* __restrict__ B,
                                           float* __restrict__ MA,
                                           float* __restrict__ MB,
                                           float* __restrict__ MAA,
                                           float* __restrict__ MAB,
                                           int W, int H, int R) {
    const int TJ   = FD_MF_TILE_H;      /* contiguous columns per block */
    const int rows = TJ + 2 * R;        /* halo-staged tap rows */
    extern __shared__ float sh[];       /* [A|B] x rows */
    float* sa = sh;
    float* sb = sh + rows;
    const float invn = 1.0f / (float)(2 * R + 1);
    for (int jb = blockIdx.x; (size_t)jb * TJ < (size_t)W; jb += gridDim.x) {
        const int j0 = jb * TJ;
        for (int y = blockIdx.y; y < H; y += gridDim.y) {
            for (int t = threadIdx.x; t < rows; t += blockDim.x) {   /* coalesced load */
                int jj = fd_mf_clampi(j0 - R + t, 0, W - 1);
                size_t o = (size_t)y * (size_t)W + (size_t)jj;
                float av = A[o], bv = B[o];
                sa[t] = av; sb[t] = bv;
            }
            __syncthreads();
            const int j = j0 + threadIdx.x;                          /* one thread per column */
            if (j < W) {
                const float* sj = sa + threadIdx.x;                  /* tap d=-R sits here */
                const float* bj = sb + threadIdx.x;
                float sA = 0.0f, sB = 0.0f, sAA = 0.0f, sAB = 0.0f;
                for (int d = -R; d <= R; ++d) {
                    float av = sj[d + R], bv = bj[d + R];
                    sA += av; sB += bv; sAA += av * av; sAB += av * bv;
                }
                size_t o = (size_t)y * (size_t)W + (size_t)j;        /* coalesced store */
                MA[o] = sA * invn; MB[o] = sB * invn; MAA[o] = sAA * invn; MAB[o] = sAB * invn;
            }
            __syncthreads();                                         /* shared-reuse barrier */
        }
    }
}

/* Vertical box of two independent planes A,B -> OA,OB (stages V1a/V1b/V2).
 * Coalesced: each block stages a halo-padded tile of FD_MF_TILE_Y rows x
 * FD_MF_TILE_X contiguous columns in shared memory; loads and stores run along
 * the contiguous x axis (one thread per pixel). */
static __global__ void fd_mf_box_v2_kernel(const float* __restrict__ A,
                                           const float* __restrict__ B,
                                           float* __restrict__ OA,
                                           float* __restrict__ OB,
                                           int W, int H, int R) {
    const int TX = FD_MF_TILE_X, TY = FD_MF_TILE_Y;   /* TX*TY == blockDim.x */
    const int rows = TY + 2 * R;                      /* halo-staged tap rows */
    extern __shared__ float sh[];                     /* [A|B] x rows x TX */
    const float invn = 1.0f / (float)(2 * R + 1);
    const int tx = threadIdx.x % TX, ty = threadIdx.x / TX;
    for (int xb = blockIdx.x; (size_t)xb * TX < (size_t)W; xb += gridDim.x) {
        const int x0 = xb * TX;
        for (int yb = blockIdx.y; (size_t)yb * TY < (size_t)H; yb += gridDim.y) {
            const int i0 = yb * TY;
            for (int r = ty; r < rows; r += blockDim.x / TX) {       /* coalesced load */
                int gr = fd_mf_clampi(i0 - R + r, 0, H - 1);
                int gc = fd_mf_clampi(x0 + tx, 0, W - 1);            /* pad cols: never stored */
                size_t o = (size_t)gr * (size_t)W + (size_t)gc;
                sh[r * TX + tx] = A[o];
                sh[(rows + r) * TX + tx] = B[o];
            }
            __syncthreads();
            const int i = i0 + ty, x = x0 + tx;                      /* one thread per pixel */
            if (i < H && x < W) {
                float sA = 0.0f, sB = 0.0f;
                for (int d = -R; d <= R; ++d) {                      /* contiguous-x taps */
                    int rr = ty + d + R;                             /* row index in shared */
                    sA += sh[rr * TX + tx]; sB += sh[(rows + rr) * TX + tx];
                }
                size_t o = (size_t)i * (size_t)W + (size_t)x;        /* coalesced store */
                OA[o] = sA * invn; OB[o] = sB * invn;
            }
            __syncthreads();                                         /* shared-reuse barrier */
        }
    }
}

/* Horizontal box of two independent planes A,B -> OA,OB (stage H2).
 * Coalesced tile staging identical to fd_mf_box_h4_kernel. */
static __global__ void fd_mf_box_h2_kernel(const float* __restrict__ A,
                                           const float* __restrict__ B,
                                           float* __restrict__ OA,
                                           float* __restrict__ OB,
                                           int W, int H, int R) {
    const int TJ   = FD_MF_TILE_H;
    const int rows = TJ + 2 * R;
    extern __shared__ float sh[];                     /* [A|B] x rows */
    float* sa = sh;
    float* sb = sh + rows;
    const float invn = 1.0f / (float)(2 * R + 1);
    for (int jb = blockIdx.x; (size_t)jb * TJ < (size_t)W; jb += gridDim.x) {
        const int j0 = jb * TJ;
        for (int y = blockIdx.y; y < H; y += gridDim.y) {
            for (int t = threadIdx.x; t < rows; t += blockDim.x) {   /* coalesced load */
                int jj = fd_mf_clampi(j0 - R + t, 0, W - 1);
                size_t o = (size_t)y * (size_t)W + (size_t)jj;
                sa[t] = A[o]; sb[t] = B[o];
            }
            __syncthreads();
            const int j = j0 + threadIdx.x;                          /* one thread per column */
            if (j < W) {
                const float* sj = sa + threadIdx.x;
                const float* bj = sb + threadIdx.x;
                float sA = 0.0f, sB = 0.0f;
                for (int d = -R; d <= R; ++d) {
                    sA += sj[d + R]; sB += bj[d + R];
                }
                size_t o = (size_t)y * (size_t)W + (size_t)j;        /* coalesced store */
                OA[o] = sA * invn; OB[o] = sB * invn;
            }
            __syncthreads();                                         /* shared-reuse barrier */
        }
    }
}

/* (c2) Per-pixel guided-filter coefficients a,b from the four box means. */
static __global__ void fd_mf_ab_kernel(const float* __restrict__ mI,
                                       const float* __restrict__ mP,
                                       const float* __restrict__ mII,
                                       const float* __restrict__ mIP,
                                       float* __restrict__ Aout,
                                       float* __restrict__ Bout,
                                       int W, int H, float eps) {
    const size_t n = (size_t)W * (size_t)H;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        float Iv = mI[i], Pv = mP[i];
        float var_I = fmaxf(0.0f, mII[i] - Iv * Iv);
        float cov_Ip = mIP[i] - Iv * Pv;
        float a = cov_Ip / (var_I + eps);
        Aout[i] = a;
        Bout[i] = Pv - a * Iv;
    }
}

/* (d) Post-refine feather & fail-closed locks. */
static __global__ void fd_mf_post_kernel(const float* __restrict__ Ibuf,
                                         const float* __restrict__ pbuf,
                                         const float* __restrict__ ma,
                                         const float* __restrict__ mb,
                                         const float* __restrict__ prot,
                                         float* __restrict__ out,
                                         int W, int H,
                                         FditMaskFeatherConfig cfg, int guided) {
    const size_t n = (size_t)W * (size_t)H;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        float q = guided ? ma[i] * Ibuf[i] + mb[i] : pbuf[i];
        q = fd_mf_clamp01(q);
        if (cfg.feather_gamma != 1.0f && q > 0.0f && q < 1.0f) q = powf(q, cfg.feather_gamma);
        if (q < cfg.noise_floor) q = 0.0f;
        else if (q > 1.0f - cfg.ceil_snap) q = 1.0f;
        if (prot != NULL) {
            float pr = prot[i];
            if (isfinite(pr) && pr >= cfg.protect_thresh) q = 0.0f;   /* fail-closed 0-ULP */
        }
        out[i] = q;
    }
}

/* ------------------------------------------------------------------ */
/* Host helpers (all static).                                          */
/* ------------------------------------------------------------------ */

static int fd_mf_mul_ok(size_t a, size_t b, size_t* out) {
    if (a == 0 || b == 0) { *out = 0; return 1; }
    if (a > SIZE_MAX / b) return 0;
    *out = a * b;
    return 1;
}

/* Exact workspace requirement: 8 float planes of W*H elements. 0 on invalid/overflow. */
static size_t fd_mf_workspace_required(int32_t width, int32_t height) {
    if (width <= 0 || height <= 0) return 0;
    size_t n = 0;
    if (!fd_mf_mul_ok((size_t)(uint32_t)width, (size_t)(uint32_t)height, &n)) return 0;
    size_t r = 0;
    if (!fd_mf_mul_ok(n, 8u * sizeof(float), &r)) return 0;   /* 8 planes x 4 bytes */
    return r;
}

static int fd_mf_ranges_overlap(const void* a, size_t asize, const void* b, size_t bsize) {
    uintptr_t as = (uintptr_t)a, bs = (uintptr_t)b;
    uintptr_t ae = as + asize, be = bs + bsize;   /* sizes << address space: no wrap */
    return as < be && bs < ae;
}

static int fd_mf_cfg_valid(const FditMaskFeatherConfig* c) {
    /* Every range test uses !(lo <= x && x <= hi) so NaN/Inf is rejected too. */
    if (!(c->choke_px >= -12 && c->choke_px <= 12)) return 0;
    if (!(c->guided_radius >= 0 && c->guided_radius <= 32)) return 0;
    if (!(c->guided_eps >= 1e-6f && c->guided_eps <= 1.0f)) return 0;
    if (!(c->feather_gamma >= 0.25f && c->feather_gamma <= 4.0f)) return 0;
    if (!(c->noise_floor >= 0.0f && c->noise_floor <= 0.25f)) return 0;
    if (!(c->ceil_snap >= 0.0f && c->ceil_snap <= 0.25f)) return 0;
    if (!(c->protect_thresh >= 0.5f && c->protect_thresh <= 1.0f)) return 0;
    if (c->input_is_linear != 0 && c->input_is_linear != 1) return 0;
    return 1;
}

static unsigned fd_mf_grid_for(size_t items) {
    size_t g = (items + FD_MF_BLOCK - 1) / FD_MF_BLOCK;
    if (g == 0) g = 1;
    if (g > 65535u) g = 65535u;   /* grid-stride loops cover the remainder */
    return (unsigned)g;
}

/* ------------------------------------------------------------------ */
/* Public C API                                                        */
/* ------------------------------------------------------------------ */

FDIT_API void fdit_mask_feather_default_config(FditMaskFeatherConfig* out_cfg) {
    if (out_cfg == NULL) return;                    /* NULL-safe no-op */
    out_cfg->choke_px = 0;
    out_cfg->guided_radius = 12;
    out_cfg->guided_eps = 1e-3f;
    out_cfg->feather_gamma = 1.0f;
    out_cfg->noise_floor = 0.002f;
    out_cfg->ceil_snap = 0.002f;
    out_cfg->protect_thresh = 0.999f;
    out_cfg->input_is_linear = 0;
}

FDIT_API size_t fdit_mask_feather_workspace_bytes(int32_t width, int32_t height) {
    return fd_mf_workspace_required(width, height);
}

FDIT_API int32_t fdit_mask_feather_f32(const float* d_guide_rgb_hwc,
                                       const float* d_raw_mask_hw,
                                       const float* d_protect_hw_opt,
                                       float* d_out_mask_hw,
                                       float* d_workspace_f32,
                                       size_t workspace_bytes,
                                       int32_t width,
                                       int32_t height,
                                       const FditMaskFeatherConfig* cfg,
                                       cudaStream_t stream) {
    /* -1: NULL required pointers. */
    if (d_guide_rgb_hwc == NULL || d_raw_mask_hw == NULL || d_out_mask_hw == NULL || cfg == NULL)
        return -1;

    /* -2: dims / overflow. */
    if (width <= 0 || height <= 0) return -2;
    size_t n = 0;
    if (!fd_mf_mul_ok((size_t)(uint32_t)width, (size_t)(uint32_t)height, &n)) return -2;

    /* -2: config ranges (NaN/Inf rejected by the same tests). */
    if (!fd_mf_cfg_valid(cfg)) return -2;

    /* Exact workspace requirement (>0 since dims are valid; 0 => overflow). */
    size_t req = fd_mf_workspace_required(width, height);
    if (req == 0) return -2;

    /* -2: guide byte count must not overflow either. */
    {
        size_t gbytes = 0;
        if (!fd_mf_mul_ok(n, 3u * sizeof(float), &gbytes)) return -2;
    }

    /* -2: workspace must be present and at least the exact requirement. */
    if (d_workspace_f32 == NULL || workspace_bytes < req) return -2;

    /* Plane byte ranges for alignment + overlap checks:
     * [guide(3n), raw(n), out(n), protect?(n), workspace(req)]. */
    const void* ptrs[5]; size_t psizes[5]; int nptrs = 0;
    ptrs[nptrs] = d_guide_rgb_hwc;   psizes[nptrs++] = n * 3u * sizeof(float);
    ptrs[nptrs] = d_raw_mask_hw;     psizes[nptrs++] = n * sizeof(float);
    ptrs[nptrs] = d_out_mask_hw;     psizes[nptrs++] = n * sizeof(float);
    if (d_protect_hw_opt != NULL) { ptrs[nptrs] = d_protect_hw_opt; psizes[nptrs++] = n * sizeof(float); }
    ptrs[nptrs] = d_workspace_f32;   psizes[nptrs] = req; ++nptrs;

    for (int i = 0; i < nptrs; ++i) {
        if (((uintptr_t)ptrs[i] & (uintptr_t)3u) != 0u) return -2;   /* misaligned (<4B) */
    }

    const int ws_i = nptrs - 1;                     /* workspace entry index */
    for (int i = 0; i < nptrs - 1; ++i) {           /* inputs/out vs workspace */
        if (fd_mf_ranges_overlap(ptrs[i], psizes[i], ptrs[ws_i], psizes[ws_i])) return -2;
    }
    for (int i = 0; i < nptrs - 1; ++i) {           /* out (index 2) vs every input */
        if (i == 2) continue;
        if (fd_mf_ranges_overlap(ptrs[2], psizes[2], ptrs[i], psizes[i])) return -2;
    }

    /* Plane schedule inside the caller workspace (8 planes of n floats), with a
     * race-free read/write partition per launch:
     *   [0]=I luma            [1]=p mask          (sanitize/morph stage)
     *   H1: read {0,1} -> write {2,3,4,5} = box_h(I,p,I*p,I*p... I^2, I*p)
     *   V1a: read {2,3} -> write {6,7}   = mI,mP          ({4,5} still live)
     *   V1b: read {4,5} -> write {2,3}   = mII,mIP        (mI,mP now in {6,7})
     *   ab: read {6,7,2,3} -> write {4,5} = a,b           (means all dead after)
     *   H2: read {4,5} -> write {6,7}   = h_a,h_b         (old mI,mP dead)
     *   V2: read {6,7} -> write {2,3}   = mean_a,mean_b   (h_a,h_b dead)
     *   post: read {0},{2},{3},prot? -> out.  Morph scratch uses {6,7}. */
    float* ws      = d_workspace_f32;
    float* Ibuf    = ws;             float* pbuf     = ws + n;
    float* P2      = ws + 2 * n;     float* P3       = ws + 3 * n;
    float* P4      = ws + 4 * n;     float* P5       = ws + 5 * n;
    float* P6      = ws + 6 * n;     float* P7       = ws + 7 * n;

    const int guided = cfg->guided_radius > 0 ? 1 : 0;

    fd_mf_sanitize_kernel<<<fd_mf_grid_for(n), FD_MF_BLOCK, 0, stream>>>(
        d_guide_rgb_hwc, d_raw_mask_hw, Ibuf, pbuf, width, height, cfg->input_is_linear);

    if (cfg->choke_px != 0) {
        int R = cfg->choke_px < 0 ? -cfg->choke_px : cfg->choke_px;   /* <=12 validated */
        int isMin = cfg->choke_px < 0 ? 1 : 0;                        /* <0 erode=min */
        fd_mf_morph_h_kernel<<<fd_mf_grid_for(n), FD_MF_BLOCK, 0, stream>>>(pbuf, P6, width, height, R, isMin);
        fd_mf_morph_v_kernel<<<fd_mf_grid_for(n), FD_MF_BLOCK, 0, stream>>>(P6, pbuf, width, height, R, isMin);
    }

    if (guided) {
        int R = cfg->guided_radius;   /* <=32 validated */
        /* int64-safe tile counts (width/height near INT32_MAX cannot overflow
         * the size_t numerator); grid dims capped at 65535 — the kernels' tile
         * stride loops cover the remainder. */
        unsigned gxh = (unsigned)(((size_t)width + FD_MF_TILE_H - 1) / FD_MF_TILE_H);
        unsigned gyh = (unsigned)((size_t)height < 65535u ? (size_t)height : 65535u);
        unsigned gxv = (unsigned)(((size_t)width + FD_MF_TILE_X - 1) / FD_MF_TILE_X);
        unsigned gyv = (unsigned)(((size_t)height + FD_MF_TILE_Y - 1) / FD_MF_TILE_Y);
        if (gxh > 65535u) gxh = 65535u;
        if (gxv > 65535u) gxv = 65535u;
        if (gyv > 65535u) gyv = 65535u;
        const size_t sm_h = (size_t)2 * ((size_t)FD_MF_TILE_H + 2u * (size_t)R) * sizeof(float);
        const size_t sm_v = (size_t)2 * ((size_t)FD_MF_TILE_Y + 2u * (size_t)R)
                                * (size_t)FD_MF_TILE_X * sizeof(float);
        const dim3 gh(gxh, gyh), gv(gxv, gyv);
        /* H1: horizontal boxes of I, p, I*I, I*p. */
        fd_mf_box_h4_kernel<<<gh, FD_MF_BLOCK, sm_h, stream>>>(Ibuf, pbuf, P2, P3, P4, P5, width, height, R);
        /* V1a: vertical boxes of hI,hP -> mI,mP. */
        fd_mf_box_v2_kernel<<<gv, FD_MF_BLOCK, sm_v, stream>>>(P2, P3, P6, P7, width, height, R);
        /* V1b: vertical boxes of hII,hIP -> mII,mIP. */
        fd_mf_box_v2_kernel<<<gv, FD_MF_BLOCK, sm_v, stream>>>(P4, P5, P2, P3, width, height, R);
        /* a,b pointwise from the four means. */
        fd_mf_ab_kernel<<<fd_mf_grid_for(n), FD_MF_BLOCK, 0, stream>>>(P6, P7, P2, P3, P4, P5, width, height, cfg->guided_eps);
        /* H2: horizontal boxes of a,b -> h_a,h_b. */
        fd_mf_box_h2_kernel<<<gh, FD_MF_BLOCK, sm_h, stream>>>(P4, P5, P6, P7, width, height, R);
        /* V2: vertical boxes of h_a,h_b -> mean_a,mean_b. */
        fd_mf_box_v2_kernel<<<gv, FD_MF_BLOCK, sm_v, stream>>>(P6, P7, P2, P3, width, height, R);
    }

    fd_mf_post_kernel<<<fd_mf_grid_for(n), FD_MF_BLOCK, 0, stream>>>(
        Ibuf, pbuf, guided ? P2 : NULL, guided ? P3 : NULL,
        d_protect_hw_opt, d_out_mask_hw, width, height, *cfg, guided);

    cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : -3;
}
