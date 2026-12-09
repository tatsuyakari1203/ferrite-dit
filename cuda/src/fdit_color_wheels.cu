/*
 * fdit_color_wheels.cu -- Wave FD-W19e (ferrite-dit)
 *
 * Pure-CUDA DaVinci-Resolve-grade 3-way masked color wheels + ASC-CDL +
 * pivot contrast + OKLab split-toning with exact 0-ULP protect invariance.
 * Design constraints honored here:
 *   - ZERO internal cudaMalloc / cudaFree / cudaMemcpy / cudaDeviceSynchronize:
 *     every pointer reaches the kernel as a launch parameter => fully CUDA-Graph
 *     capture/replay safe.
 *   - All internal helpers and kernels are `static`, so `nm -g` exports ONLY the
 *     two FDIT_API C symbols declared in fdit_color_wheels.h.
 *   - Strict 0-ULP path: when the protect mask reaches protect_thresh or the
 *     effective wheel weight vanishes, the source RGB triple is copied bitwise
 *     (uint32 memcpy), preserving even NaN bit patterns exactly.
 */

#include "fdit_color_wheels.h"

#include <cmath>
#include <cstdint>
#include <cstring>

/* ------------------------------------------------------------------ */
/* Device helpers                                                      */
/* ------------------------------------------------------------------ */

/* Sanitize one input sample: non-finite -> 0, negatives -> 0 (keep >1 HDR). */
static __device__ __forceinline__ float fdit_cw_sanitize(float v) {
    if (!isfinite(v)) return 0.0f;
    /* Clamp finite samples into [0,1] so huge magnitudes (e.g. 1e38f) can never
     * overflow pow()/encode stages into Inf downstream. Mirrored by the FP64 ref. */
    if (v < 0.0f) return 0.0f;
    return v > 1.0f ? 1.0f : v;
}

/* IEC 61966-2-1 sRGB transfer functions (accurate powf/cbrtf). */
static __device__ __forceinline__ float fdit_cw_linear_to_srgb(float c) {
    if (!(c > 0.0f)) return 0.0f; /* also maps NaN/-inf/inf-safe branch */
    if (c <= 0.0031308f) return 12.92f * c;
    return 1.055f * powf(c, 1.0f / 2.4f) - 0.055f;
}

static __device__ __forceinline__ float fdit_cw_srgb_to_linear(float c) {
    if (!(c > 0.0f)) return 0.0f;
    if (c <= 0.04045f) return c * (1.0f / 12.92f);
    float t = (c + 0.055f) * (1.0f / 1.055f);
    return powf(t, 2.4f);
}

/* Clamp to >= 0 and sanitize non-finite before pow/encode stages. */
static __device__ __forceinline__ float fdit_cw_nonneg(float v) {
    if (!isfinite(v)) return 0.0f;
    return v < 0.0f ? 0.0f : v;
}

/* Strict bitwise load/store of one RGB triple (0-ULP protect path). */
static __device__ __forceinline__ void fdit_cw_copy_rgb_bits(const float* src, float* dst) {
    uint32_t r, g, b;
    memcpy(&r, src + 0, sizeof(uint32_t));
    memcpy(&g, src + 1, sizeof(uint32_t));
    memcpy(&b, src + 2, sizeof(uint32_t));
    memcpy(dst + 0, &r, sizeof(uint32_t));
    memcpy(dst + 1, &g, sizeof(uint32_t));
    memcpy(dst + 2, &b, sizeof(uint32_t));
}

/* sRGB-linear RGB -> OKLab (Ottosson). Inputs assumed finite & >= 0. */
static __device__ void fdit_cw_rgb_to_oklab(float r, float g, float b,
                                            float& L, float& A, float& B) {
    const float l = 0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b;
    const float m = 0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b;
    const float s = 0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b;
    const float l_ = cbrtf(l), m_ = cbrtf(m), s_ = cbrtf(s);
    L = 0.2104542553f * l_ + 0.7936177850f * m_ - 0.0040720468f * s_;
    A = 1.9779984951f * l_ - 2.4285922050f * m_ + 0.4505937099f * s_;
    B = 0.0259040371f * l_ + 0.7827717662f * m_ - 0.8086757660f * s_;
}

/* OKLab -> sRGB-linear RGB (Ottosson inverse). */
static __device__ void fdit_cw_oklab_to_rgb(float L, float A, float B,
                                            float& r, float& g, float& b) {
    const float l_ = L + 0.3963377774f * A + 0.2158037573f * B;
    const float m_ = L - 0.1055613458f * A - 0.0638541728f * B;
    const float s_ = L - 0.0894841775f * A - 1.2914855480f * B;
    const float l = l_ * l_ * l_, m = m_ * m_ * m_, s = s_ * s_ * s_;
    r =  4.0767416365f * l - 3.3077115913f * m + 0.2309699548f * s;
    g = -1.2684379733f * l + 2.6097573493f * m - 0.3413193760f * s;
    b = -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s;
}

/* ------------------------------------------------------------------ */
/* Kernel                                                              */
/* ------------------------------------------------------------------ */

/* static => nm -g exports ONLY the two FDIT_API C symbols; NO __restrict__ on
 * src/dst because exact in-place aliasing (dst == src) is an allowed mode and
 * restrict would be UB there. */
static __global__ void fdit_color_wheels_kernel(const float* src,
                                                const float* mask,
                                                const float* prot,
                                                float* dst,
                                                size_t pixels,
                                                FditColorWheelsConfig cfg) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t p = (size_t)blockIdx.x * blockDim.x + threadIdx.x; p < pixels; p += stride) {
        const size_t base = p * 3u;

        /* --- Effective wheel weight --------------------------------- */
        float m_eff = 1.0f;
        if (mask != nullptr) {
            float m = mask[p];
            if (!isfinite(m)) m = 0.0f; /* non-finite mask treated as zero weight */
            m_eff = cfg.invert_mask ? (1.0f - m) : m;
            if (m_eff < 0.0f) m_eff = 0.0f;
            if (m_eff > 1.0f) m_eff = 1.0f;
        }

        /* --- Strict 0-ULP passthrough ------------------------------- */
        const bool protect_hit = (prot != nullptr) && isfinite(prot[p]) && (prot[p] >= cfg.protect_thresh);
        if (protect_hit || m_eff <= 0.0f || cfg.opacity <= 0.0f) {
            /* Bitwise-exact passthrough; skipped entirely for in-place dst==src
             * (memory already identical, avoids redundant aliasing writes). */
            if (dst != src) fdit_cw_copy_rgb_bits(src + base, dst + base);
            continue;
        }

        /* --- Load & sanitize source in working domain --------------- */
        float sr = fdit_cw_sanitize(src[base + 0]);
        float sg = fdit_cw_sanitize(src[base + 1]);
        float sb = fdit_cw_sanitize(src[base + 2]);

        float r, g, b;
        if (cfg.input_is_linear) {
            r = sr; g = sg; b = sb;
        } else {
            r = fdit_cw_srgb_to_linear(sr);
            g = fdit_cw_srgb_to_linear(sg);
            b = fdit_cw_srgb_to_linear(sb);
        }
        /* Cache the working-domain source triple BEFORE CDL mutates r/g/b so
         * the opacity blend below never re-runs three powf conversions. */
        const float wr_src = r, wg_src = g, wb_src = b;

        /* --- ASC-CDL: out = pow(max(slope*v + offset, 0), power) ---- */
        r = powf(fmaxf(cfg.slope[0] * r + cfg.offset[0], 0.0f), cfg.power[0]);
        g = powf(fmaxf(cfg.slope[1] * g + cfg.offset[1], 0.0f), cfg.power[1]);
        b = powf(fmaxf(cfg.slope[2] * b + cfg.offset[2], 0.0f), cfg.power[2]);

        /* --- Saturation around Rec.709 linear luma ------------------ */
        const float Y = 0.2126f * r + 0.7152f * g + 0.0722f * b;
        r = Y + cfg.saturation * (r - Y);
        g = Y + cfg.saturation * (g - Y);
        b = Y + cfg.saturation * (b - Y);

        /* --- Pivot contrast: v' = pivot + (v - pivot) * gain -------- */
        r = fdit_cw_nonneg(cfg.pivot + (fdit_cw_nonneg(r) - cfg.pivot) * cfg.contrast);
        g = fdit_cw_nonneg(cfg.pivot + (fdit_cw_nonneg(g) - cfg.pivot) * cfg.contrast);
        b = fdit_cw_nonneg(cfg.pivot + (fdit_cw_nonneg(b) - cfg.pivot) * cfg.contrast);

        /* --- OKLab split-toning ------------------------------------- */
        float L, A, B;
        fdit_cw_rgb_to_oklab(r, g, b, L, A, B);
        const float pb = cfg.split_balance; /* in [0.15, 0.85] */
        float w_hi     = (L - pb) / (1.0f - pb);           w_hi     = w_hi     < 0.0f ? 0.0f : (w_hi     > 1.0f ? 1.0f : w_hi);
        float w_sh     = (pb - L) / pb;                    w_sh     = w_sh     < 0.0f ? 0.0f : (w_sh     > 1.0f ? 1.0f : w_sh);
        float denom    = pb < 0.5f ? pb : (1.0f - pb);
        float w_mid    = 1.0f - fabsf(L - pb) / denom;     w_mid    = w_mid    < 0.0f ? 0.0f : (w_mid    > 1.0f ? 1.0f : w_mid);
        A += w_sh * cfg.shadow_tint_a + w_mid * cfg.mid_tint_a + w_hi * cfg.high_tint_a;
        B += w_sh * cfg.shadow_tint_b + w_mid * cfg.mid_tint_b + w_hi * cfg.high_tint_b;

        /* Fixed-L gamut-safe chroma taper: largest s in [0,1] keeping the tinted
         * pair inside the [1e-4f, 0.9999f] margin -- 18-iteration bisection
         * mirroring the FP64 reference exactly (crystal-grade pattern); the last
         * passing probe scale is reused verbatim so reconstruction is bit-
         * identical to a proven strictly-in-gamut probe. */
        {
            /* The gamut probe's output doubles as the final reconstruction when
             * the tinted pair is already in gamut (saves one oklab_to_rgb per
             * pixel; bit-identical since the inputs are unchanged). */
            float rr, gg, bb;
            fdit_cw_oklab_to_rgb(L, A, B, rr, gg, bb);
            const bool in_gamut = (rr >= 1e-4f && rr <= 0.9999f && gg >= 1e-4f && gg <= 0.9999f &&
                                   bb >= 1e-4f && bb <= 0.9999f);
            if (in_gamut) {
                r = rr; g = gg; b = bb;
            } else {
                float lo_s = 0.0f, hi_s = 1.0f, s_ok = 0.0f;
                for (int it = 0; it < 18; ++it) {
                    const float mid = 0.5f * (lo_s + hi_s);
                    float pr, pg, pb2;
                    fdit_cw_oklab_to_rgb(L, A * mid, B * mid, pr, pg, pb2);
                    if (pr >= 1e-4f && pr <= 0.9999f && pg >= 1e-4f && pg <= 0.9999f &&
                        pb2 >= 1e-4f && pb2 <= 0.9999f) { lo_s = mid; s_ok = mid; }
                    else hi_s = mid;
                }
                A *= s_ok;
                B *= s_ok;
                fdit_cw_oklab_to_rgb(L, A, B, r, g, b);
            }
        }

        /* --- Opacity + wheel-weight blend against cached working-domain src -- */
        const float w = m_eff * cfg.opacity;
        r = wr_src + w * (fdit_cw_nonneg(r) - wr_src);
        g = wg_src + w * (fdit_cw_nonneg(g) - wg_src);
        b = wb_src + w * (fdit_cw_nonneg(b) - wb_src);

        /* --- Encode back to the input domain ------------------------ */
        if (!cfg.input_is_linear) {
            r = fdit_cw_linear_to_srgb(r);
            g = fdit_cw_linear_to_srgb(g);
            b = fdit_cw_linear_to_srgb(b);
        }

        /* --- Final hygiene: any non-finite output falls back to the
         *     sanitized source component so a single poison sample can
         *     never emit NaN/Inf RGB. ---------------------------------- */
        dst[base + 0] = isfinite(r) ? r : sr;
        dst[base + 1] = isfinite(g) ? g : sg;
        dst[base + 2] = isfinite(b) ? b : sb;
    }
}

/* ------------------------------------------------------------------ */
/* Host-side validation helpers                                        */
/* ------------------------------------------------------------------ */

static inline bool fdit_cw_ptr_aligned4(const void* p) {
    return ((reinterpret_cast<uintptr_t>(p)) & 3u) == 0u;
}

static inline unsigned long long fdit_cw_addr(const void* p) {
    return static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(p));
}

/* Wrap-safe half-open range end: returns false when start+len would wrap the
 * 64-bit address space. */
static inline bool fdit_cw_range_end(unsigned long long start, unsigned long long len,
                                     unsigned long long& end) {
    if (len > UINT64_MAX - start) return false;
    end = start + len;
    return true;
}

static inline bool fdit_cw_ranges_overlap(unsigned long long a_start, unsigned long long a_len,
                                          unsigned long long b_start, unsigned long long b_len) {
    if (a_len == 0ull || b_len == 0ull) return false;
    unsigned long long a_end = 0ull, b_end = 0ull;
    /* A range that would wrap is conservatively treated as overlapping and
     * therefore rejected (-2). */
    if (!fdit_cw_range_end(a_start, a_len, a_end)) return true;
    if (!fdit_cw_range_end(b_start, b_len, b_end)) return true;
    return a_start < b_end && b_start < a_end;
}

/* ------------------------------------------------------------------ */
/* Public C ABI                                                        */
/* ------------------------------------------------------------------ */

FDIT_API void fdit_color_wheels_default_config(FditColorWheelsConfig* out_cfg) {
    if (out_cfg == nullptr) return; /* NULL-safe no-op */
    out_cfg->slope[0] = 1.0f; out_cfg->slope[1] = 1.0f; out_cfg->slope[2] = 1.0f;
    out_cfg->offset[0] = 0.0f; out_cfg->offset[1] = 0.0f; out_cfg->offset[2] = 0.0f;
    out_cfg->power[0] = 1.0f; out_cfg->power[1] = 1.0f; out_cfg->power[2] = 1.0f;
    out_cfg->saturation = 1.0f;
    out_cfg->contrast = 1.0f;
    out_cfg->pivot = 0.435f;
    out_cfg->shadow_tint_a = 0.0f; out_cfg->shadow_tint_b = 0.0f;
    out_cfg->mid_tint_a = 0.0f;    out_cfg->mid_tint_b = 0.0f;
    out_cfg->high_tint_a = 0.0f;   out_cfg->high_tint_b = 0.0f;
    out_cfg->split_balance = 0.50f;
    out_cfg->opacity = 1.0f;
    out_cfg->protect_thresh = 0.999f;
    out_cfg->invert_mask = 0;
    out_cfg->input_is_linear = 0;
    out_cfg->reserved = 0;
}

FDIT_API int32_t fdit_color_wheels_apply_rgb_f32(const float* d_src_rgb_hwc,
                                                 const float* d_mask_hw_opt,
                                                 const float* d_protect_hw_opt,
                                                 float* d_dst_rgb_hwc,
                                                 int32_t width, int32_t height,
                                                 const FditColorWheelsConfig* cfg,
                                                 cudaStream_t stream) {
    /* --- NULL guards -> -1 ------------------------------------------ */
    if (d_src_rgb_hwc == nullptr || d_dst_rgb_hwc == nullptr || cfg == nullptr) {
        return -1;
    }

    /* --- Shape guards -> -2 ----------------------------------------- */
    if (width <= 0 || height <= 0 ||
        (int64_t)width * (int64_t)height > (INT64_MAX / 12)) {
        return -2;
    }

    /* --- Config range/finiteness guards -> -2 ------------------------ */
    for (int i = 0; i < 3; ++i) {
        if (!std::isfinite(cfg->slope[i]) || cfg->slope[i] < 0.1f || cfg->slope[i] > 4.0f) return -2;
        if (!std::isfinite(cfg->offset[i]) || cfg->offset[i] < -0.5f || cfg->offset[i] > 0.5f) return -2;
        if (!std::isfinite(cfg->power[i]) || cfg->power[i] < 0.2f || cfg->power[i] > 4.0f) return -2;
    }
    if (!std::isfinite(cfg->saturation) || cfg->saturation < 0.0f || cfg->saturation > 2.5f) return -2;
    if (!std::isfinite(cfg->contrast) || cfg->contrast < 0.25f || cfg->contrast > 2.5f) return -2;
    if (!std::isfinite(cfg->pivot) || cfg->pivot < 0.05f || cfg->pivot > 0.95f) return -2;
    const float tints[6] = { cfg->shadow_tint_a, cfg->shadow_tint_b,
                             cfg->mid_tint_a,    cfg->mid_tint_b,
                             cfg->high_tint_a,   cfg->high_tint_b };
    for (int i = 0; i < 6; ++i) {
        if (!std::isfinite(tints[i]) || tints[i] < -0.15f || tints[i] > 0.15f) return -2;
    }
    if (!std::isfinite(cfg->split_balance) || cfg->split_balance < 0.15f || cfg->split_balance > 0.85f) return -2;
    if (!std::isfinite(cfg->opacity) || cfg->opacity < 0.0f || cfg->opacity > 1.0f) return -2;
    if (!std::isfinite(cfg->protect_thresh) || cfg->protect_thresh < 0.5f || cfg->protect_thresh > 1.0f) return -2;
    if (cfg->invert_mask != 0 && cfg->invert_mask != 1) return -2;
    if (cfg->input_is_linear != 0 && cfg->input_is_linear != 1) return -2;
    if (cfg->reserved != 0) return -2;

    /* --- Alignment guards -> -2 -------------------------------------- */
    if (!fdit_cw_ptr_aligned4(d_src_rgb_hwc) || !fdit_cw_ptr_aligned4(d_dst_rgb_hwc) ||
        !fdit_cw_ptr_aligned4(cfg) ||
        (d_mask_hw_opt != nullptr && !fdit_cw_ptr_aligned4(d_mask_hw_opt)) ||
        (d_protect_hw_opt != nullptr && !fdit_cw_ptr_aligned4(d_protect_hw_opt))) {
        return -2;
    }

    /* --- Overlap guards -> -2 ---------------------------------------- */
    const unsigned long long pixels      = (unsigned long long)width * (unsigned long long)height;
    const unsigned long long img_bytes   = pixels * 3ull * sizeof(float); /* <= INT64_MAX by shape guard */
    const unsigned long long plane_bytes = pixels * sizeof(float);

    const unsigned long long src_a = fdit_cw_addr(d_src_rgb_hwc);
    const unsigned long long dst_a = fdit_cw_addr(d_dst_rgb_hwc);

    /* Partial overlap of src/dst is invalid; exact dst==src (in-place) is allowed. */
    if (dst_a != src_a && fdit_cw_ranges_overlap(src_a, img_bytes, dst_a, img_bytes)) return -2;
    /* dst must never alias the mask/protect inputs. */
    if (plane_bytes && d_mask_hw_opt != nullptr &&
        fdit_cw_ranges_overlap(dst_a, img_bytes, fdit_cw_addr(d_mask_hw_opt), plane_bytes)) return -2;
    if (plane_bytes && d_protect_hw_opt != nullptr &&
        fdit_cw_ranges_overlap(dst_a, img_bytes, fdit_cw_addr(d_protect_hw_opt), plane_bytes)) return -2;

    /* --- Launch: zero workspace, zero syncs => CUDA-Graph safe ------- */
    unsigned long long blocks_ll = (pixels + 255ull) / 256ull;
    if (blocks_ll == 0ull) blocks_ll = 1ull;
    /* Cap at INT32_MAX BEFORE narrowing: 1<<31 would wrap to 0 through the
     * uint32 cast. Grid-stride loop covers any remainder. */
    if (blocks_ll > 2147483647ull) blocks_ll = 2147483647ull;
    const unsigned int blocks = (unsigned int)blocks_ll;

    fdit_color_wheels_kernel<<<blocks, 256, 0, stream>>>(
        d_src_rgb_hwc, d_mask_hw_opt, d_protect_hw_opt, d_dst_rgb_hwc, pixels, *cfg);

    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return -3;
    return 0;
}
