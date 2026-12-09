/*
 * fdit_spatial_lut.cu -- Wave FD-W18c (ferrite-dit)
 *
 * Pure-CUDA zero-workspace spatially-varying mask-blended 3D tetrahedral LUT.
 * Design constraints honored here:
 *   - 0 B workspace: no cudaMalloc / cudaMemcpy / cudaMemcpyToSymbol anywhere.
 *     Every pointer reaches the kernel as a launch parameter => fully CUDA-Graph
 *     capture/replay safe.
 *   - All internal helpers and kernels are `static`, so `nm -g` exports ONLY the
 *     two FDIT_API C symbols declared in fdit_spatial_lut.h.
 *   - Exact 6-simplex tetrahedral interpolation (standard Adobe/DaVinci style):
 *     exact at every grid vertex and strictly monotone along the identity diagonal.
 *   - Strict 0-ULP protect path: bitwise uint32 copy of source RGB when the
 *     protect mask reaches protect_thresh or the effective weight vanishes.
 */

#include "fdit_spatial_lut.h"

#include <cmath>
#include <cstdint>
#include <cstring>

/* ------------------------------------------------------------------ */
/* Device helpers                                                      */
/* ------------------------------------------------------------------ */

static __device__ __forceinline__ float fdit_clamp01(float v) {
    /* NaN/Inf never pass through as NaN RGB: map all non-finite inputs to 0. */
    if (!isfinite(v)) return 0.0f;
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

/* IEC 61966-2-1 sRGB transfer functions (accurate powf, matches FP64 refs). */
static __device__ __forceinline__ float fdit_linear_to_srgb(float c) {
    c = fdit_clamp01(c);
    if (c <= 0.0031308f) return 12.92f * c;
    return 1.055f * powf(c, 1.0f / 2.4f) - 0.055f;
}

/* sRGB->linear via accurate powf for parity with FP64 references. */
static __device__ __forceinline__ float fdit_srgb_to_linear_exact(float c) {
    c = fdit_clamp01(c);
    if (c <= 0.04045f) return c * (1.0f / 12.92f);
    float t = (c + 0.055f) * (1.0f / 1.055f);
    return powf(t, 2.4f);
}

/* Strict bitwise load/store of one RGB triple (0-ULP protect path). */
static __device__ __forceinline__ void fdit_copy_rgb_bits(const float* src, float* dst) {
    uint32_t r, g, b;
    memcpy(&r, src + 0, sizeof(uint32_t));
    memcpy(&g, src + 1, sizeof(uint32_t));
    memcpy(&b, src + 2, sizeof(uint32_t));
    memcpy(dst + 0, &r, sizeof(uint32_t));
    memcpy(dst + 1, &g, sizeof(uint32_t));
    memcpy(dst + 2, &b, sizeof(uint32_t));
}

/* Fetch LUT texel at integer grid coords; layout idx = ((bz*N+gy)*N+gx)*3. */
static __device__ __forceinline__ void fdit_lut_texel(const float* lut, int N, int gx, int gy, int gz,
                                                      float& r, float& g, float& b) {
    const size_t base = ((size_t)gz * (size_t)N + (size_t)gy) * (size_t)N + (size_t)gx;
    const float* p = lut + base * 3u;
    r = p[0]; g = p[1]; b = p[2];
    /* Sanitize corrupt LUT texels so a single NaN/Inf texel cannot poison output. */
    if (!isfinite(r)) r = 0.0f;
    if (!isfinite(g)) g = 0.0f;
    if (!isfinite(b)) b = 0.0f;
}

/*
 * Exact tetrahedral interpolation inside one N^3 LUT at clamped sRGB-domain
 * coords (r,g,b) in [0,1]. Uses the 6-simplex decomposition of the unit cube:
 * sort the fractional parts descending (fa >= fb >= fc); the containing simplex
 * has vertices O=(0,0,0), O+e_a, O+e_a+e_b, O+(1,1,1) with barycentric weights
 *   wO = 1-fa, wA = fa-fb, wB = fb-fc, wD = fc.
 * This is exact at all grid vertices and monotone along the identity diagonal.
 */
static __device__ void fdit_lut_tetra(const float* lut, int N, float r, float g, float b,
                                      float& out_r, float& out_g, float& out_b) {
    const float s = (float)(N - 1);
    float x = r * s, y = g * s, z = b * s;
    int ri = (int)x; if (ri > N - 2) ri = N - 2; if (ri < 0) ri = 0; /* keep [i, i+1] inside the grid */
    int gi = (int)y; if (gi > N - 2) gi = N - 2; if (gi < 0) gi = 0;
    int bi = (int)z; if (bi > N - 2) bi = N - 2; if (bi < 0) bi = 0;

    /* Sort fractions descending with a tiny scalar compare-swap network (0 stack arrays).
     * fa >= fb >= fc; axis indices i0/i1/i2 track which RGB axis each fraction came from. */
    float fa = x - (float)ri, fb = y - (float)gi, fc = z - (float)bi;
    int i0 = 0, i1 = 1, i2 = 2;
#define FDIT_SWAP(fa_, fb_, ia_, ib_) do { \
        float tf_ = fa_; fa_ = fb_; fb_ = tf_; \
        int ti_ = ia_; ia_ = ib_; ib_ = ti_; \
    } while (0)
    if (fa < fb) FDIT_SWAP(fa, fb, i0, i1);
    if (fb < fc) FDIT_SWAP(fb, fc, i1, i2);
    if (fa < fb) FDIT_SWAP(fa, fb, i0, i1);
#undef FDIT_SWAP

    /* Barycentric weights of the containing simplex. */
    const float wO = 1.0f - fa, wA = fa - fb, wB = fb - fc, wD = fc;

    /* Walk the simplex chain fully unrolled in scalar registers:
     * v0=base, v1=base+e_a, v2=base+e_a+e_b, v3=base+(1,1,1). */
    int ox = ri, oy = gi, oz = bi;

#define FDIT_ACC(wv_) do { \
        float tr_, tg_, tb_; \
        fdit_lut_texel(lut, N, ox, oy, oz, tr_, tg_, tb_); \
        out_r += (wv_) * tr_; out_g += (wv_) * tg_; out_b += (wv_) * tb_; \
    } while (0)

    out_r = out_g = out_b = 0.0f;
    FDIT_ACC(wO);
    if (i0 == 0) ox += 1; else if (i0 == 1) oy += 1; else oz += 1;
    FDIT_ACC(wA);
    if (i1 == 0) ox += 1; else if (i1 == 1) oy += 1; else oz += 1;
    FDIT_ACC(wB);
    if (i2 == 0) ox += 1; else if (i2 == 1) oy += 1; else oz += 1;
    FDIT_ACC(wD);
#undef FDIT_ACC
}

/* ------------------------------------------------------------------ */
/* Main fused kernel: one thread per pixel (grid-stride), 0 workspace. */
/* ------------------------------------------------------------------ */

static __global__ void __launch_bounds__(256)
fdit_spatial_lut_kernel(const float* __restrict__ src,
                        float* __restrict__ dst,
                        const float* __restrict__ luts,
                        const float* __restrict__ masks_or_null,
                        const float* __restrict__ protect_or_null,
                        unsigned long long total_pixels,
                        int N, int K,
                        int normalize_weights, int input_is_linear,
                        float strength0, float strength1, float strength2, float strength3,
                        float global_opacity, float protect_thresh) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t p = (size_t)blockIdx.x * blockDim.x + threadIdx.x; p < total_pixels; p += stride) {
        const float* sp = src + p * 3u;

        /* Protect mask (optional). */
        float protect_w = 0.0f;
        if (protect_or_null != nullptr) protect_w = fdit_clamp01(protect_or_null[p]);

        /* Per-LUT effective weights as unrolled scalars (0 stack arrays).
         * NULL masks => LUT0 weight 1*strength0, LUTs 1..K-1 weight 0. Entries
         * beyond K stay exactly zero regardless of mask presence. */
        float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
        if (masks_or_null != nullptr) {
            if (K > 0) w0 = fdit_clamp01(masks_or_null[p]) * strength0;
            if (K > 1) w1 = fdit_clamp01(masks_or_null[total_pixels + p]) * strength1;
            if (K > 2) w2 = fdit_clamp01(masks_or_null[2ull * total_pixels + p]) * strength2;
            if (K > 3) w3 = fdit_clamp01(masks_or_null[3ull * total_pixels + p]) * strength3;
        } else {
            w0 = strength0;
        }
        float sum_w = w0 + w1 + w2 + w3;

        if (normalize_weights && sum_w > 1.0f) {
            const float inv = 1.0f / sum_w;
            w0 *= inv; w1 *= inv; w2 *= inv; w3 *= inv;
            sum_w = 1.0f;
        }

        const float alpha = global_opacity * (1.0f - protect_w); /* blend factor vs untouched source */
        const float eff = fdit_clamp01(sum_w) * alpha;

        /* STRICT 0-ULP path: bitwise copy of the source RGB triple. */
        if (protect_w >= protect_thresh || eff <= 1e-7f) {
            fdit_copy_rgb_bits(sp, dst + p * 3u);
            continue;
        }

        /* LUT domain is sRGB; convert linear inputs up front. */
        float sr = sp[0], sg = sp[1], sb = sp[2];
        if (input_is_linear) {
            sr = fdit_linear_to_srgb(sr);
            sg = fdit_linear_to_srgb(sg);
            sb = fdit_linear_to_srgb(sb);
        } else {
            sr = fdit_clamp01(sr); sg = fdit_clamp01(sg); sb = fdit_clamp01(sb);
        }

        /* Weighted LUT outputs plus residual identity term. Only LUTs with a real
         * weight are evaluated (disjoint BG/Skin/Highlights masks save bandwidth). */
        const float resid = 1.0f - fdit_clamp01(sum_w);
        float ar = resid * sr, ag = resid * sg, ab = resid * sb;
        const size_t cube = (size_t)N * (size_t)N * (size_t)N * 3u;
        if (K > 0 && w0 > 1e-7f) {
            float lr, lg, lb;
            fdit_lut_tetra(luts, N, sr, sg, sb, lr, lg, lb);
            ar += w0 * lr; ag += w0 * lg; ab += w0 * lb;
        }
        if (K > 1 && w1 > 1e-7f) {
            float lr, lg, lb;
            fdit_lut_tetra(luts + cube, N, sr, sg, sb, lr, lg, lb);
            ar += w1 * lr; ag += w1 * lg; ab += w1 * lb;
        }
        if (K > 2 && w2 > 1e-7f) {
            float lr, lg, lb;
            fdit_lut_tetra(luts + 2ull * cube, N, sr, sg, sb, lr, lg, lb);
            ar += w2 * lr; ag += w2 * lg; ab += w2 * lb;
        }
        if (K > 3 && w3 > 1e-7f) {
            float lr, lg, lb;
            fdit_lut_tetra(luts + 3ull * cube, N, sr, sg, sb, lr, lg, lb);
            ar += w3 * lr; ag += w3 * lg; ab += w3 * lb;
        }

        /* Blend against the source by global_opacity*(1-protect_w), then back to linear. */
        float or_ = alpha * ar + (1.0f - alpha) * sr;
        float og  = alpha * ag + (1.0f - alpha) * sg;
        float ob  = alpha * ab + (1.0f - alpha) * sb;
        if (input_is_linear) {
            or_ = fdit_srgb_to_linear_exact(or_);
            og  = fdit_srgb_to_linear_exact(og);
            ob  = fdit_srgb_to_linear_exact(ob);
        }

        dst[p * 3u + 0] = or_;
        dst[p * 3u + 1] = og;
        dst[p * 3u + 2] = ob;
    }
}

/* ------------------------------------------------------------------ */
/* Host-side validation & launch                                       */
/* ------------------------------------------------------------------ */

static inline bool fdit_ptr_aligned4(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & static_cast<uintptr_t>(3)) == 0u;
}

static inline bool fdit_ranges_overlap(unsigned long long a, unsigned long long ab,
                                       unsigned long long b, unsigned long long bb) {
    if (ab == 0ull || bb == 0ull) return false;
    const unsigned long long ae = a + ab, be = b + bb; /* sizes bounded well below U64 wrap */
    return a < be && b < ae;
}

static inline unsigned long long fdit_addr(const void* p) {
    return static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(p));
}

FDIT_API void fdit_spatial_lut_default_config(FditSpatialLutConfig* out_cfg) {
    if (out_cfg == nullptr) return; /* NULL-safe no-op */
    out_cfg->lut_size = 33;
    out_cfg->num_luts = 1;
    out_cfg->lut_strength[0] = 1.0f;
    out_cfg->lut_strength[1] = 0.0f;
    out_cfg->lut_strength[2] = 0.0f;
    out_cfg->lut_strength[3] = 0.0f;
    out_cfg->global_opacity = 1.0f;
    out_cfg->protect_thresh = 0.999f;
    out_cfg->normalize_weights = 0;
    out_cfg->input_is_linear = 0;
}

FDIT_API int32_t fdit_spatial_lut_apply_rgb_f32(
    const float* d_src_rgb_hwc,
    float* d_dst_rgb_hwc,
    const float* d_luts_packed_f32,
    const float* d_masks_khw_opt,
    const float* d_protect_hw_opt,
    int32_t width, int32_t height,
    const FditSpatialLutConfig* cfg,
    cudaStream_t stream) {
    /* --- NULL guards -> -1 --------------------------------------- */
    if (d_src_rgb_hwc == nullptr || d_dst_rgb_hwc == nullptr ||
        d_luts_packed_f32 == nullptr || cfg == nullptr) {
        return -1;
    }

    /* --- Shape guards -> -2 -------------------------------------- */
    if (width <= 0 || height <= 0 ||
        (int64_t)width * (int64_t)height > (INT64_MAX / 12)) {
        return -2;
    }

    /* --- Config range/finiteness guards -> -2 --------------------- */
    const int N = cfg->lut_size;
    const int K = cfg->num_luts;
    if (N < 2 || N > 65 || K < 1 || K > 4) return -2;
    for (int k = 0; k < 4; ++k) {
        const float s = cfg->lut_strength[k];
        if (!std::isfinite(s) || s < 0.0f || s > 1.0f) return -2;
    }
    if (!std::isfinite(cfg->global_opacity) || cfg->global_opacity < 0.0f || cfg->global_opacity > 1.0f) return -2;
    if (!std::isfinite(cfg->protect_thresh) || cfg->protect_thresh < 0.5f || cfg->protect_thresh > 1.0f) return -2;
    if (cfg->normalize_weights != 0 && cfg->normalize_weights != 1) return -2;
    if (cfg->input_is_linear != 0 && cfg->input_is_linear != 1) return -2;

    /* --- Alignment guards -> -2 ----------------------------------- */
    if (!fdit_ptr_aligned4(d_src_rgb_hwc) || !fdit_ptr_aligned4(d_dst_rgb_hwc) ||
        !fdit_ptr_aligned4(d_luts_packed_f32) || !fdit_ptr_aligned4(cfg) ||
        (d_masks_khw_opt != nullptr && !fdit_ptr_aligned4(d_masks_khw_opt)) ||
        (d_protect_hw_opt != nullptr && !fdit_ptr_aligned4(d_protect_hw_opt))) {
        return -2;
    }

    /* --- Overlap guards -> -2 ------------------------------------- */
    const unsigned long long pixels   = (unsigned long long)width * (unsigned long long)height;
    const unsigned long long img_bytes   = pixels * 3ull * sizeof(float);          /* <= INT64_MAX by shape guard */
    const unsigned long long luts_bytes  = (unsigned long long)K * (unsigned long long)N *
                                           (unsigned long long)N * (unsigned long long)N * 3ull * sizeof(float);
    const unsigned long long masks_bytes = (d_masks_khw_opt != nullptr) ? pixels * (unsigned long long)K * sizeof(float) : 0ull;
    const unsigned long long prot_bytes  = (d_protect_hw_opt != nullptr) ? pixels * sizeof(float) : 0ull;

    const unsigned long long src_a = fdit_addr(d_src_rgb_hwc);
    const unsigned long long dst_a = fdit_addr(d_dst_rgb_hwc);

    /* Partial overlap of src/dst is invalid; exact dst==src (in-place) is allowed. */
    if (dst_a != src_a && fdit_ranges_overlap(src_a, img_bytes, dst_a, img_bytes)) return -2;
    /* dst must never alias the LUT/mask/protect inputs. */
    if (fdit_ranges_overlap(dst_a, img_bytes, fdit_addr(d_luts_packed_f32), luts_bytes)) return -2;
    if (masks_bytes && fdit_ranges_overlap(dst_a, img_bytes, fdit_addr(d_masks_khw_opt), masks_bytes)) return -2;
    if (prot_bytes && fdit_ranges_overlap(dst_a, img_bytes, fdit_addr(d_protect_hw_opt), prot_bytes)) return -2;

    /* --- Launch: zero workspace, graph-capture safe --------------- */
    const unsigned long long threads_needed = pixels;
    /* Clamp in 64-bit BEFORE narrowing to uint32 so a huge pixel count can never
     * wrap through the cast. Grid-stride loop covers the rest. */
    unsigned long long blocks_ll = (threads_needed + 255ull) / 256ull;
    if (blocks_ll == 0ull) blocks_ll = 1ull;
    if (blocks_ll > (1ull << 20)) blocks_ll = (1ull << 20);
    const unsigned int blocks = (unsigned int)blocks_ll;

    fdit_spatial_lut_kernel<<<blocks, 256, 0, stream>>>(
        d_src_rgb_hwc, d_dst_rgb_hwc, d_luts_packed_f32, d_masks_khw_opt, d_protect_hw_opt,
        pixels, N, K, cfg->normalize_weights, cfg->input_is_linear,
        cfg->lut_strength[0], cfg->lut_strength[1], cfg->lut_strength[2], cfg->lut_strength[3],
        cfg->global_opacity, cfg->protect_thresh);

    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return -3;
    return 0;
}
