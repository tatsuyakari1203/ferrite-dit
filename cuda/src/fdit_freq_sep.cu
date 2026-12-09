/* Ferrite-DiT Wave FD-W21c — Pure-CUDA 3-Band Frequency Separation &
 * Pore-Preserving Local 3D Clarity Engine (fdit_freq_sep). Zero internal
 * allocations, CUDA-Graph capture safe (kernel launches only on the caller
 * stream). All kernels are static __global__ at file scope outside any anonymous
 * namespace; all host helpers are static so nm -g --defined-only exports only
 * the three FDIT_API C symbols. No local stack arrays inside kernels (scalar
 * registers only -> ptxas reports 0 bytes stack frame / 0 spills on sm_80 &
 * sm_120). */

#include "fdit_freq_sep.h"

#include <math.h>
#include <stdint.h>
#include <stddef.h>

#define FD_FS_BLOCK 256
#define FD_FS_TILE_H FD_FS_BLOCK            /* horizontal box tile: contiguous cols/block */
#define FD_FS_TILE_X 32                     /* vertical box tile columns */
#define FD_FS_TILE_Y (FD_FS_BLOCK / FD_FS_TILE_X)  /* vertical box tile rows (TX*TY==block) */

/* ------------------------------------------------------------------ */
/* Device helpers (inline scalar floats only — never host constexpr). */
/* ------------------------------------------------------------------ */

static __device__ __forceinline__ float fd_fs_clamp01(float v) {
    if (!isfinite(v)) return 0.0f;        /* NaN/Inf -> exact 0.0f */
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

static __device__ __forceinline__ int fd_fs_clampi(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static __device__ __forceinline__ float fd_fs_srgb_to_linear(float c) {
    return c <= 0.04045f ? c * (1.0f / 12.92f)
                         : powf((c + 0.055f) * (1.0f / 1.055f), 2.4f);
}

static __device__ __forceinline__ float fd_fs_linear_to_srgb(float c) {
    return c <= 0.0031308f ? c * 12.92f
                           : 1.055f * powf(c, 1.0f / 2.4f) - 0.055f;
}

/* Sanitize one source channel: non-finite -> 0, clamp finite [0,1] FIRST (so huge
 * values like 1e38 cannot overflow powf to +Inf), then optional sRGB->linear
 * decode (which maps [0,1] -> [0,1]). */
static __device__ __forceinline__ float fd_fs_chan(float c, int linear) {
    float v = fd_fs_clamp01(c);
    if (!linear) v = fd_fs_srgb_to_linear(v);
    return fd_fs_clamp01(v);
}

/* ------------------------------------------------------------------ */
/* Kernels                                                             */
/* ------------------------------------------------------------------ */

/* (a) Sanitize source RGB -> Rec.709 luma plane L_src. */
static __global__ void fd_fs_sanitize_kernel(const float* src,
                                             float* Lsrc,
                                             int W, int H, int linear) {
    const size_t n = (size_t)W * (size_t)H;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        size_t g = (size_t)i * 3u;                       /* size_t indexing for 26MP+ */
        float r = fd_fs_chan(src[g + 0], linear);
        float gg = fd_fs_chan(src[g + 1], linear);
        float b = fd_fs_chan(src[g + 2], linear);
        Lsrc[i] = 0.2126f * r + 0.7152f * gg + 0.0722f * b;
    }
}

/* Replicate-padded separable box blur passes. Divisor is exactly (2R+1): every
 * replicated boundary tap counts as its own term, so flat images have zero
 * border error. Coalesced across contiguous x/y tiles staged through shared
 * memory; all index arithmetic is size_t-safe for 26MP+. Source and destination
 * planes are always disjoint per launch (race-free). */

/* Horizontal box of one plane: stage halo-padded row tile in shared memory; one
 * thread per contiguous column sums the (2R+1) replicate taps and stores contiguously. */
static __global__ void fd_fs_box_h_kernel(const float* src, float* dst,
                                          int W, int H, int R) {
    const int TJ   = FD_FS_TILE_H;      /* contiguous columns per block */
    const int rows = TJ + 2 * R;        /* halo-staged tap columns */
    extern __shared__ float sh[];       /* [rows] */
    const float invn = 1.0f / (float)(2 * R + 1);
    for (int jb = blockIdx.x; (size_t)jb * TJ < (size_t)W; jb += gridDim.x) {
        const int j0 = jb * TJ;
        for (int y = blockIdx.y; y < H; y += gridDim.y) {
            for (int t = threadIdx.x; t < rows; t += blockDim.x) {   /* coalesced load */
                int jj = fd_fs_clampi(j0 - R + t, 0, W - 1);         /* replicate padding */
                sh[t] = src[(size_t)y * (size_t)W + (size_t)jj];
            }
            __syncthreads();
            const int j = j0 + threadIdx.x;                          /* one thread per column */
            if (j < W) {
                const float* sj = sh + threadIdx.x;                  /* tap d=-R sits here */
                float acc = 0.0f;
                for (int d = -R; d <= R; ++d) acc += sj[d + R];      /* divisor exactly (2R+1) */
                dst[(size_t)y * (size_t)W + (size_t)j] = acc * invn; /* coalesced store */
            }
            __syncthreads();                                         /* shared-reuse barrier */
        }
    }
}

/* Vertical box of one plane: stage halo-padded tile of FD_FS_TILE_Y rows x
 * FD_FS_TILE_X contiguous columns in shared memory; loads/stores run along the
 * contiguous x axis (one thread per pixel). */
static __global__ void fd_fs_box_v_kernel(const float* src, float* dst,
                                          int W, int H, int R) {
    const int TX = FD_FS_TILE_X, TY = FD_FS_TILE_Y;   /* TX*TY == blockDim.x */
    const int rows = TY + 2 * R;                      /* halo-staged tap rows */
    extern __shared__ float sh[];                     /* [rows x TX] */
    const float invn = 1.0f / (float)(2 * R + 1);
    const int tx = threadIdx.x % TX, ty = threadIdx.x / TX;
    for (int xb = blockIdx.x; (size_t)xb * TX < (size_t)W; xb += gridDim.x) {
        const int x0 = xb * TX;
        for (int yb = blockIdx.y; (size_t)yb * TY < (size_t)H; yb += gridDim.y) {
            const int i0 = yb * TY;
            for (int r = ty; r < rows; r += blockDim.x / TX) {       /* coalesced load */
                int gr = fd_fs_clampi(i0 - R + r, 0, H - 1);         /* replicate padding */
                int gc = fd_fs_clampi(x0 + tx, 0, W - 1);            /* pad cols: never stored */
                sh[r * TX + tx] = src[(size_t)gr * (size_t)W + (size_t)gc];
            }
            __syncthreads();
            const int i = i0 + ty, x = x0 + tx;                      /* one thread per pixel */
            if (i < H && x < W) {
                float acc = 0.0f;
                for (int d = -R; d <= R; ++d)                        /* contiguous-x taps */
                    acc += sh[(ty + d + R) * TX + tx];               /* divisor exactly (2R+1) */
                dst[(size_t)i * (size_t)W + (size_t)x] = acc * invn; /* coalesced store */
            }
            __syncthreads();                                         /* shared-reuse barrier */
        }
    }
}

/* (e) Band decomposition + pore-preserving local clarity reconstruction. No
 * __restrict__ on src/dst: in-place dst==src is allowed and guarded by an exact
 * bitwise passthrough path (3x uint32_t copy only when dst != src). */
static __global__ void fd_fs_reconstruct_kernel(const float* src,
                                                const float* Lsrc,
                                                const float* Lfine,
                                                const float* Lcoarse,
                                                const float* skin,
                                                const float* prot,
                                                float* dst,
                                                int W, int H, FditFreqSepConfig cfg) {
    const size_t n = (size_t)W * (size_t)H;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        size_t g = (size_t)i * 3u;                       /* size_t indexing for 26MP+ */

        /* Exact 0-ULP passthrough: protect lock OR opacity <= 0. Bitwise copy of
         * the original 3 channels when dst differs from src (in-place needs none). */
        int passthru = cfg.opacity <= 0.0f ? 1 : 0;
        if (!passthru && prot != NULL) {
            float pv = prot[i];
            if (isfinite(pv) && pv >= cfg.protect_thresh) passthru = 1;
        }
        if (passthru) {
            if (dst != src) {                            /* exact bitwise passthrough */
                const uint32_t* su = (const uint32_t*)src;
                uint32_t* du = (uint32_t*)dst;
                du[g + 0] = su[g + 0]; du[g + 1] = su[g + 1]; du[g + 2] = su[g + 2];
            }
            continue;
        }

        float sm = 0.0f;                                 /* sanitized skin mask value */
        if (skin != NULL) {
            float sv = skin[i];
            sm = isfinite(sv) ? fd_fs_clamp01(sv) : 0.0f;
        }

        const float Ls = Lsrc[i], Lf = Lfine[i], Lc = Lcoarse[i];
        const float High = Ls - Lf;                      /* natural pores & eyelashes */
        const float Mid  = Lf - Lc;                      /* contour relief */

        const float eff_mid_gain = cfg.mid_clarity * (1.0f - sm + sm * cfg.skin_mid_scale);
        float delta_mid = Mid * eff_mid_gain;            /* hard clamp vs edge haloing */
        delta_mid = fminf(fmaxf(delta_mid, -cfg.halo_clamp), cfg.halo_clamp);

        float Lnew = Lc + Mid + delta_mid                /* Low + Mid (+ clamped boost) */
                   - cfg.low_smooth * sm * Mid * 0.5f   /* extra-smooth Low blotch blend */
                   + High * cfg.high_gain;              /* untouched 1.0x pores at gain=1 */
        Lnew = fd_fs_clamp01(Lnew);

        for (int c = 0; c < 3; ++c) {                    /* proportional RGB rescale */
            const float cv = fd_fs_chan(src[g + (size_t)c], cfg.input_is_linear);
            float tgt;
            if (Ls >= 1e-3f) tgt = cv * (Lnew / fmaxf(Ls, 1e-5f));   /* proportional */
            else             tgt = cv + (Lnew - Ls);                 /* additive near black */
            float outv = cv + cfg.opacity * (tgt - cv);              /* opacity blend */
            outv = fd_fs_clamp01(outv);                              /* clamp [0,1] */
            if (!cfg.input_is_linear) outv = fd_fs_linear_to_srgb(outv); /* re-encode sRGB output */
            dst[g + (size_t)c] = fd_fs_clamp01(outv);                /* clamp [0,1] */
        }
    }
}

/* ------------------------------------------------------------------ */
/* Host helpers (all static).                                          */
/* ------------------------------------------------------------------ */

static int fd_fs_mul_ok(size_t a, size_t b, size_t* out) {
    if (a == 0 || b == 0) { *out = 0; return 1; }
    if (a > SIZE_MAX / b) return 0;
    *out = a * b;
    return 1;
}

/* Exact workspace requirement: 4 float planes of W*H elements. 0 on invalid/overflow. */
static size_t fd_fs_workspace_required(int32_t width, int32_t height) {
    if (width <= 0 || height <= 0) return 0;
    size_t n = 0;
    if (!fd_fs_mul_ok((size_t)(uint32_t)width, (size_t)(uint32_t)height, &n)) return 0;
    size_t r = 0;
    if (!fd_fs_mul_ok(n, 4u * sizeof(float), &r)) return 0;   /* 4 planes x 4 bytes */
    return r;
}

static int fd_fs_ranges_overlap(const void* a, size_t asize, const void* b, size_t bsize) {
    uintptr_t as = (uintptr_t)a, bs = (uintptr_t)b;
    /* Address-range wrap guard: an end pointer that would wrap treats the range
     * as overlapping everything (fail-closed rejection). */
    if (asize > UINTPTR_MAX - as || bsize > UINTPTR_MAX - bs) return 1;
    uintptr_t ae = as + asize, be = bs + bsize;
    return as < be && bs < ae;
}

static int fd_fs_cfg_valid(const FditFreqSepConfig* c) {
    /* Every range test uses !(lo <= x && x <= hi) so NaN/Inf is rejected too. */
    if (!(c->pore_radius >= 1 && c->pore_radius <= 8)) return 0;
    if (!(c->volume_radius > c->pore_radius && c->volume_radius <= 32)) return 0;
    if (!(c->low_smooth >= 0.0f && c->low_smooth <= 1.0f)) return 0;
    if (!(c->mid_clarity >= -1.0f && c->mid_clarity <= 2.0f)) return 0;
    if (!(c->high_gain >= 0.0f && c->high_gain <= 2.0f)) return 0;
    if (!(c->halo_clamp >= 0.02f && c->halo_clamp <= 0.50f)) return 0;
    if (!(c->skin_mid_scale >= 0.0f && c->skin_mid_scale <= 1.5f)) return 0;
    if (!(c->opacity >= 0.0f && c->opacity <= 1.0f)) return 0;
    if (!(c->protect_thresh >= 0.5f && c->protect_thresh <= 1.0f)) return 0;
    if (c->input_is_linear != 0 && c->input_is_linear != 1) return 0;
    if (c->reserved0 != 0 || c->reserved1 != 0) return 0;
    return 1;
}

static unsigned fd_fs_grid_for(size_t items) {
    size_t g = (items + FD_FS_BLOCK - 1) / FD_FS_BLOCK;
    if (g == 0) g = 1;
    if (g > 65535u) g = 65535u;   /* grid-stride loops cover the remainder */
    return (unsigned)g;
}

/* ------------------------------------------------------------------ */
/* Public C API                                                        */
/* ------------------------------------------------------------------ */

FDIT_API void fdit_freq_sep_default_config(FditFreqSepConfig* out_cfg) {
    if (out_cfg == NULL) return;                    /* NULL-safe no-op */
    out_cfg->pore_radius = 3;                       /* preserves natural pores */
    out_cfg->volume_radius = 16;                    /* 3D contour relief */
    out_cfg->low_smooth = 0.0f;
    out_cfg->mid_clarity = 0.35f;
    out_cfg->high_gain = 1.0f;                      /* exact untouched pores */
    out_cfg->halo_clamp = 0.12f;
    out_cfg->skin_mid_scale = 0.55f;                /* sculpted yet smooth */
    out_cfg->opacity = 1.0f;
    out_cfg->protect_thresh = 0.999f;
    out_cfg->input_is_linear = 0;
    out_cfg->reserved0 = 0;
    out_cfg->reserved1 = 0;
}

FDIT_API size_t fdit_freq_sep_workspace_bytes(int32_t width, int32_t height) {
    return fd_fs_workspace_required(width, height);
}

FDIT_API int32_t fdit_freq_sep_apply_rgb_f32(const float* d_src_rgb_hwc,
                                             const float* d_skin_mask_opt,
                                             const float* d_protect_mask_opt,
                                             float* d_dst_rgb_hwc,
                                             float* d_workspace_f32,
                                             size_t workspace_bytes,
                                             int32_t width,
                                             int32_t height,
                                             const FditFreqSepConfig* cfg,
                                             cudaStream_t stream) {
    /* -1: NULL required pointers (skin/protect are optional). */
    if (d_src_rgb_hwc == NULL || d_dst_rgb_hwc == NULL || cfg == NULL)
        return -1;

    /* -2: dims / overflow. */
    if (width <= 0 || height <= 0) return -2;
    size_t n = 0;
    if (!fd_fs_mul_ok((size_t)(uint32_t)width, (size_t)(uint32_t)height, &n)) return -2;

    /* -2: config ranges (NaN/Inf rejected by the same tests). */
    if (!fd_fs_cfg_valid(cfg)) return -2;

    /* Exact workspace requirement (>0 since dims are valid; 0 => overflow). */
    size_t req = fd_fs_workspace_required(width, height);
    if (req == 0) return -2;

    /* -2: RGB byte counts must not overflow either. */
    {
        size_t sbytes = 0, dbytes = 0;
        if (!fd_fs_mul_ok(n, 3u * sizeof(float), &sbytes)) return -2;
        if (!fd_fs_mul_ok(n, 3u * sizeof(float), &dbytes)) return -2;
    }

    /* -2: workspace must be present and at least the exact requirement. */
    if (d_workspace_f32 == NULL || workspace_bytes < req) return -2;

    /* Plane byte ranges for alignment + overlap checks:
     * [src(3n), dst(3n), skin?(n), protect?(n), workspace(req)]. */
    const void* ptrs[5]; size_t psizes[5]; int nptrs = 0;
    ptrs[nptrs] = d_src_rgb_hwc;      psizes[nptrs++] = n * 3u * sizeof(float);
    ptrs[nptrs] = d_dst_rgb_hwc;      psizes[nptrs++] = n * 3u * sizeof(float);
    if (d_skin_mask_opt != NULL) { ptrs[nptrs] = d_skin_mask_opt; psizes[nptrs++] = n * sizeof(float); }
    if (d_protect_mask_opt != NULL) { ptrs[nptrs] = d_protect_mask_opt; psizes[nptrs++] = n * sizeof(float); }
    ptrs[nptrs] = d_workspace_f32;    psizes[nptrs] = req; ++nptrs;

    for (int i = 0; i < nptrs; ++i) {
        if (((uintptr_t)ptrs[i] & (uintptr_t)3u) != 0u) return -2;   /* misaligned (<4B) */
    }

    const int ws_i = nptrs - 1;                     /* workspace entry index */
    for (int i = 0; i < nptrs - 1; ++i) {           /* every input/out vs workspace */
        if (fd_fs_ranges_overlap(ptrs[i], psizes[i], ptrs[ws_i], psizes[ws_i])) return -2;
    }

    /* Output-vs-inputs: EXACT in-place dst==src is allowed (luma L_src is
     * extracted into the workspace before any destination write), but ANY other
     * output aliasing — including partial overlaps with src/skin/protect — is
     * rejected. Entry indices: src=0, dst=1 always. */
    {
        int dst_i = 1;                              /* dst is always index 1 here */
        for (int i = 0; i < nptrs - 1; ++i) {       /* every plane except workspace(last) */
            if (i == dst_i) continue;
            if (i == 0 && ptrs[dst_i] == ptrs[0]) continue;   /* exact in-place only */
            if (fd_fs_ranges_overlap(ptrs[dst_i], psizes[dst_i], ptrs[i], psizes[i])) return -2;
        }
    }

    /* Plane schedule inside the caller workspace (4 planes of n floats):
     *   [0]=L_src luma     [1]=L_tmp scratch     [2]=L_fine     [3]=L_coarse.
     * Race-free per launch: H/V boxes always read one plane and write another. */
    float* ws      = d_workspace_f32;
    float* L_src   = ws;             float* L_tmp   = ws + n;
    float* L_fine  = ws + 2 * n;     float* L_coarse = ws + 3 * n;

    const int Rp = cfg->pore_radius;      /* validated [1,8] */
    const int Rv = cfg->volume_radius;    /* validated (Rp,32] */

    /* int64-safe tile counts; grid dims capped at 65535 — kernels' tile stride
     * loops cover the remainder. */
    unsigned gxh = (unsigned)(((size_t)width + FD_FS_TILE_H - 1) / FD_FS_TILE_H);
    unsigned gyh = (unsigned)((size_t)height < 65535u ? (size_t)height : 65535u);
    unsigned gxv = (unsigned)(((size_t)width + FD_FS_TILE_X - 1) / FD_FS_TILE_X);
    unsigned gyv = (unsigned)(((size_t)height + FD_FS_TILE_Y - 1) / FD_FS_TILE_Y);
    if (gxh > 65535u) gxh = 65535u;
    if (gxv > 65535u) gxv = 65535u;
    if (gyv > 65535u) gyv = 65535u;
    const size_t sm_h = ((size_t)FD_FS_TILE_H + 2u * (size_t)Rv) * sizeof(float);
    const size_t sm_v = ((size_t)FD_FS_TILE_Y + 2u * (size_t)Rv)
                        * (size_t)FD_FS_TILE_X * sizeof(float);
    const dim3 gh(gxh, gyh), gv(gxv, gyv);

    fd_fs_sanitize_kernel<<<fd_fs_grid_for(n), FD_FS_BLOCK, 0, stream>>>(
        d_src_rgb_hwc, L_src, width, height, cfg->input_is_linear);

    /* b) pore_radius blur: L_src -> L_tmp (H) -> L_fine (V). */
    fd_fs_box_h_kernel<<<gh, FD_FS_BLOCK, sm_h, stream>>>(L_src, L_tmp, width, height, Rp);
    fd_fs_box_v_kernel<<<gv, FD_FS_BLOCK, sm_v, stream>>>(L_tmp, L_fine, width, height, Rp);

    /* c) volume_radius blur: L_fine -> L_tmp (H) -> L_coarse (V). */
    fd_fs_box_h_kernel<<<gh, FD_FS_BLOCK, sm_h, stream>>>(L_fine, L_tmp, width, height, Rv);
    fd_fs_box_v_kernel<<<gv, FD_FS_BLOCK, sm_v, stream>>>(L_tmp, L_coarse, width, height, Rv);

    /* e) band decomposition + clarity reconstruction into dst. */
    fd_fs_reconstruct_kernel<<<fd_fs_grid_for(n), FD_FS_BLOCK, 0, stream>>>(
        d_src_rgb_hwc, L_src, L_fine, L_coarse,
        d_skin_mask_opt, d_protect_mask_opt, d_dst_rgb_hwc, width, height, *cfg);

    cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : -3;
}
