/*
 * Ferrite-DiT Wave FD-W21e — Pure-CUDA 8-Band Perceptual OKLCh Selective Color Editor.
 * See cuda/include/fdit_hsl_selective.h for the public contract. Zero internal
 * cudaMalloc/cudaFree/cudaDeviceSynchronize -> 100% CUDA-Graph capture safe. All band
 * trigonometry is precomputed on the host into a compact 256-entry hue-angle LUT passed
 * by value, so the pixel kernel uses atan2f only (zero sinf/cosf -> zero stack frame).
 *
 * Wave FD-W31b Speed-of-Light: the pixel body is a single template instantiated twice.
 * kSol=false is the VERBATIM legacy W21e pipeline (powf/cbrtf math, bit-identical to the
 * original kernel); kSol=true mirrors it stage-for-stage with SFU fast math (Halley cube
 * root, exp2f/log2f sRGB encode/decode, rsqrtf rotation norm, host inverse gate span,
 * single-multiply hue coordinate) inside the <=2e-5 parity bound vs the legacy kernel and
 * the FP64 reference. The SoL instantiation also caches the 4KB hue-angle LUT in shared
 * memory (zero per-pixel constant-memory replay), runs a grid-stride pixel loop, hoists
 * the gamut-bisection cubics into 12 Horner coefficients built ONLY inside if(!in_gamut),
 * loads each source pixel once, and specializes input_is_linear at compile time (kLin).
 * Host-side fast path: identity config or opacity<=0 skips LUT build + kernel entirely
 * (in-place no-op / out-of-place cudaMemcpyAsync D2D). Dynamic per-call opt-out:
 * getenv("FDIT_HSL_SELECTIVE_LEGACY") is read on EVERY call; "1" selects the legacy kernel,
 * unset or any other value selects the SoL path (honest same-binary ABBA benchmarking).
 */

#include "fdit_hsl_selective.h"

#include <math.h>
#include <cstdlib>
#include <cstring>

#define FDIT_HSL_PI_F 3.14159265358979323846f

/* ------------------------------------------------------------------ */
/* Exact Bjorn Ottosson OKLab matrices (10-digit literals).           */
/* ------------------------------------------------------------------ */
/* SFU fast-math cube root used ONLY by the SoL instantiation (kSol=true); the legacy
 * instantiation keeps its untouched cbrtf math bit-for-bit. */
static __device__ __forceinline__ float fdit_hsl_sfu_cbrt(float x) {
    if (!(x > 0.0f)) return 0.0f;
    float y = __powf(x, 1.0f / 3.0f);
    const float y3 = y * y * y;
    /* Halley step y*(y^3 + 2x)/(2y^3 + x): cubic convergence, ~1 ulp total. */
    return y * (y3 + 2.0f * x) / (2.0f * y3 + x);
}

template<bool kSol>
static __device__ __forceinline__ void oklab_fwd(float r, float g, float b, float& L, float& A, float& B) {
    const float m1r = 0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b;
    const float m1g = 0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b;
    const float m1b = 0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b;
    float lr, lg, lb;
    if constexpr (kSol) {
        /* Halley-refined cube root seeded from the SFU exponent pair (~1 ulp total). */
        lr = fdit_hsl_sfu_cbrt(m1r); lg = fdit_hsl_sfu_cbrt(m1g); lb = fdit_hsl_sfu_cbrt(m1b);
    } else {
        lr = cbrtf(m1r); lg = cbrtf(m1g); lb = cbrtf(m1b);
    }    L = 0.2104542553f * lr + 0.7936177850f * lg - 0.0040720468f * lb;
    A = 1.9779984951f * lr - 2.4285922050f * lg + 0.4505937099f * lb;
    B = 0.0259040371f * lr + 0.7827717662f * lg - 0.8086757660f * lb;
}

static __device__ __forceinline__ void oklab_inv(float L, float A, float B, float& r, float& g, float& b) {
    const float tr = L + 0.3963377773761749f * A + 0.2158037573090614f * B;
    const float tg = L - 0.1055613458156449f * A - 0.0638541747716271f * B;
    const float tb = L - 0.0894841820996454f * A - 1.2914855378645226f * B;
    const float rr = tr * tr * tr, rg = tg * tg * tg, rb = tb * tb * tb;
    /* Exact Ottosson LMS^3 -> linear sRGB inverse matrix (NOT the forward gamma matrix). */
    r =  4.0767416621f * rr - 3.3077115913f * rg + 0.2309699292f * rb;
    g = -1.2684380046f * rr + 2.6097574011f * rg - 0.3413193965f * rb;
    b = -0.0041960863f * rr - 0.7034186147f * rg + 1.7076147010f * rb;
}

static __device__ __forceinline__ bool in_gamut(float r, float g, float b) {
    return (r >= 0.0f && r <= 1.0f && g >= 0.0f && g <= 1.0f && b >= 0.0f && b <= 1.0f);
}

static __device__ __forceinline__ float san_clamp(float v) {
    if (!isfinite(v)) return 0.0f;
    return fminf(fmaxf(v, 0.0f), 1.0f);
}

template<bool kSol>
static __device__ __forceinline__ float srgb_to_lin_f(float u) {
    u = fmaxf(u, 0.0f);
    if (u <= 0.04045f) return u / 12.92f;
    const float t = (u + 0.055f) / 1.055f;
    if constexpr (kSol) {
        /* t^2.4 = t^2 * t^0.4 with t^0.4 = exp2f(0.4*log2f(t)): explicit SFU exp2/log2
         * pair, no raw __powf rounding on the dominant term (<= ~1e-6 error). */
        return t * t * exp2f(0.4f * log2f(t));
    } else {
        return powf(t, 2.4f);
    }
}

template<bool kSol>
static __device__ __forceinline__ float lin_to_srgb_f(float u) {
    u = fmaxf(u, 0.0f);
    if (u <= 0.0031308f) return 12.92f * u;
    if constexpr (kSol) {
        /* u^(1/2.4) = sqrt(u) * u^(-1/12) with u^(-1/12) = exp2f(-log2f(u)/12):
         * exact sqrt + one SFU exp2 correction factor (<= ~1e-6 error). */
        return 1.055f * (sqrtf(u) * exp2f(-log2f(u) / 12.0f)) - 0.055f;
    } else {
        return 1.055f * powf(u, 1.0f / 2.4f) - 0.055f;
    }
}

/* ------------------------------------------------------------------ */
/* Host-precomputed hue-angle LUT (built on host, passed by value).    */
/* ------------------------------------------------------------------ */
typedef struct FditHslLut {
    float h_cos[256];     /* cos of blended per-bin hue rotation (deg) */
    float h_sin[256];     /* sin of blended per-bin hue rotation (deg) */
    float h_cscale[256];  /* blended chroma multiplier per bin */
    float h_dl[256];      /* blended OkL additive shift per bin */
} FditHslLut;

static void fdit_hsl_build_lut(FditHslLut* lut, const FditHslSelectiveConfig* cfg) {
    static const double kBandDeg[FDIT_HSL_BANDS] = { 25.0, 55.0, 100.0, 145.0, 195.0, 260.0, 305.0, 345.0 };
    const double kHalfWidth = 70.0; /* raised-cosine band half-width in degrees (covers all gaps) */
    for (int bin = 0; bin < 256; ++bin) {
        const double theta = (double(bin) + 0.5) * (360.0 / 256.0);
        double w[FDIT_HSL_BANDS], sum = 0.0;
        for (int i = 0; i < FDIT_HSL_BANDS; ++i) {
            double d = theta - kBandDeg[i];
            while (d > 180.0) d -= 360.0;
            while (d < -180.0) d += 360.0;
            d = fabs(d);
            w[i] = (d < kHalfWidth) ? 0.5 * (1.0 + cos(3.14159265358979323846 * d / kHalfWidth)) : 0.0;
            sum += w[i];
        }
        if (sum <= 1e-12) { /* unreachable gap -> identity entry */
            lut->h_cos[bin] = 1.0f; lut->h_sin[bin] = 0.0f;
            lut->h_cscale[bin] = 1.0f; lut->h_dl[bin] = 0.0f;
            continue;
        }
        double dh = 0.0, cs = 0.0, dl = 0.0;
        for (int i = 0; i < FDIT_HSL_BANDS; ++i) {
            const double wn = w[i] / sum;
            dh += wn * (double)cfg->hue_shift_deg[i];
            cs += wn * (double)cfg->chroma_scale[i];
            dl += wn * (double)cfg->luma_shift[i];
        }
        const double rad = dh * (3.14159265358979323846 / 180.0);
        lut->h_cos[bin] = (float)cos(rad);
        lut->h_sin[bin] = (float)sin(rad);
        lut->h_cscale[bin] = (float)cs;
        lut->h_dl[bin] = (float)dl;
    }
}

/* ------------------------------------------------------------------ */
/* Pixel kernel: file scope, static linkage, zero trig beyond atan2f. */
/* ------------------------------------------------------------------ */
/* Exact 0-ULP passthrough: bitwise copy guarded by dst!=src (in-place allowed). */
static __device__ __forceinline__ void hsl_zero_ulp_copy(const float* src, float* dst, size_t base) {
    if (dst != src) {
        const uint32_t* s32 = reinterpret_cast<const uint32_t*>(src);
        uint32_t* d32 = reinterpret_cast<uint32_t*>(dst);
        d32[base + 0] = s32[base + 0];
        d32[base + 1] = s32[base + 1];
        d32[base + 2] = s32[base + 2];
    }
}

template<bool kSol, bool kLin>
static __global__ void fdit_hsl_selective_kernel_impl(const float* src, const float* mask, const float* protect,
                                                      float* dst, size_t np, FditHslLut lut, int invert_mask,
                                                      int input_is_linear, float gate_lo, float gate_hi,
                                                      float inv_gate_span, float hk_k, float opacity,
                                                      float protect_thresh, int identity_cfg) {
    /* Cache the 4KB hue-angle LUT in shared memory once per block (SoL ONLY), INTERLEAVED
     * as [cos,sin,cscale,dl] per bin so each pixel needs just two 16B float4 SMEM loads
     * (zero constant-memory replay). The legacy instantiation keeps its untouched cmem
     * lut.* reads with zero SMEM footprint. */
    __shared__ __align__(16) float s_lut[kSol ? 256 * 4 : 1];
    if constexpr (kSol) {
        const int tid = threadIdx.x;
        s_lut[tid * 4 + 0] = lut.h_cos[tid];
        s_lut[tid * 4 + 1] = lut.h_sin[tid];
        s_lut[tid * 4 + 2] = lut.h_cscale[tid];
        s_lut[tid * 4 + 3] = lut.h_dl[tid];
        __syncthreads();
    }

    /* Grid-stride pixel loop: with the uncapped grid sized from np this executes exactly
     * once per thread (1 px/thread), while remaining correct for any capped grid. */
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t(blockIdx.x) * blockDim.x) + threadIdx.x; i < np; i += stride) {
    const size_t base = 3 * i;

    float p = protect ? san_clamp(protect[i]) : 0.0f;
    float m = mask ? san_clamp(mask[i]) : 1.0f;
    if (invert_mask) m = 1.0f - m;

    /* Exact 0-ULP passthrough lock: protected / disabled / masked-out / identity config. */
    if (p >= protect_thresh || opacity <= 0.0f || m <= 0.0f || identity_cfg) {
        hsl_zero_ulp_copy(src, dst, base);
        continue;
    }

    /* Single source load reused for both the sanitized pipeline and the clean_src check. */
    const float sr = src[base + 0], sg = src[base + 1], sb = src[base + 2];
    float r = san_clamp(sr);
    float g = san_clamp(sg);
    float b = san_clamp(sb);
    /* SoL specializes input_is_linear at compile time (kLin); legacy keeps the runtime flag. */
    const bool lin_mode = kSol ? kLin : (input_is_linear != 0);
    if (!lin_mode) { r = srgb_to_lin_f<kSol>(r); g = srgb_to_lin_f<kSol>(g); b = srgb_to_lin_f<kSol>(b); }

    float L, A, Bb;
    oklab_fwd<kSol>(r, g, b, L, A, Bb);
    const float C = sqrtf(A * A + Bb * Bb);

    /* Chroma gate: neutral grays below gate_lo stay bit-close unchanged (zero weight).
     * SoL multiplies by the host-precomputed inverse span (zero fdiv); legacy keeps fdiv. */
    float fu;
    if constexpr (kSol) { fu = (C - gate_lo) * inv_gate_span; }
    else                { fu = (C - gate_lo) / (gate_hi - gate_lo); }
    fu = fminf(fmaxf(fu, 0.0f), 1.0f);
    const float f = fu * fu * (3.0f - 2.0f * fu);

    if (f <= 0.0f) {
        /* Effect vanishes mathematically: bitwise passthrough ONLY when the raw source is
         * already finite and within [0,1]; otherwise fall through so the normal pipeline
         * stores sanitized values (NaN/Inf/huge-safe). Reuses the single src load above. */
        const bool clean_src = isfinite(sr) && isfinite(sg) && isfinite(sb) &&
                               sr >= 0.0f && sr <= 1.0f && sg >= 0.0f && sg <= 1.0f && sb >= 0.0f && sb <= 1.0f;
        if (clean_src) { hsl_zero_ulp_copy(src, dst, base); continue; }
    }

    /* Hue angle -> fractional LUT coordinate; linear interp between adjacent bins removes
     * nearest-bin seams (atan2f only; no sinf/cosf in kernel). SoL folds the deg->bin
     * scaling into ONE multiply by 128/pi (was two muls via degrees); legacy keeps its
     * verbatim two-step path. */
    float posf;
    if constexpr (kSol) {
        posf = atan2f(Bb, A) * (128.0f / FDIT_HSL_PI_F);
        if (posf < 0.0f) posf += 256.0f;
    } else {
        float deg = atan2f(Bb, A) * (180.0f / FDIT_HSL_PI_F);
        if (deg < 0.0f) deg += 360.0f;
        posf = deg * (256.0f / 360.0f);
    }
    int ib = int(posf);
    if (ib > 255) ib = 255; /* guard angle->256 rounding; fr~1 then wraps to bin 0 */
    const int i1 = (ib + 1) & 255;
    const float fr = posf - float(ib);
    float bh_c, bh_s, cs_bin, dl_bin;
    if constexpr (kSol) {
        const float4 v0 = *reinterpret_cast<const float4*>(&s_lut[ib * 4]);
        const float4 v1 = *reinterpret_cast<const float4*>(&s_lut[i1 * 4]);
        bh_c = v0.x + fr * (v1.x - v0.x);
        bh_s = v0.y + fr * (v1.y - v0.y);
        cs_bin = v0.z + fr * (v1.z - v0.z);
        dl_bin = v0.w + fr * (v1.w - v0.w);
    } else {
        /* Legacy: untouched verbatim cmem lut.* reads. */
        bh_c = lut.h_cos[ib] + fr * (lut.h_cos[i1] - lut.h_cos[ib]);
        bh_s = lut.h_sin[ib] + fr * (lut.h_sin[i1] - lut.h_sin[ib]);
        cs_bin = lut.h_cscale[ib] + fr * (lut.h_cscale[i1] - lut.h_cscale[ib]);
        dl_bin = lut.h_dl[ib] + fr * (lut.h_dl[i1] - lut.h_dl[ib]);
    }

    /* Blend identity <-> band rotation by gate factor f and renormalize to unit length so the
     * blended rotation never shrinks chroma (~7.6% lerp shrinkage removed). SoL uses one
     * rsqrtf instead of sqrtf + two fdiv; legacy keeps its verbatim norm path. */
    float cos_eff = 1.0f + f * (bh_c - 1.0f);
    float sin_eff = f * bh_s;
    if constexpr (kSol) {
        const float mag2 = cos_eff * cos_eff + sin_eff * sin_eff;
        if (mag2 > 1e-12f) { const float inv_mag = rsqrtf(mag2); cos_eff *= inv_mag; sin_eff *= inv_mag; }
        else { cos_eff = 1.0f; sin_eff = 0.0f; }
    } else {
        const float mag = sqrtf(cos_eff * cos_eff + sin_eff * sin_eff);
        if (mag > 1e-6f) { cos_eff /= mag; sin_eff /= mag; } else { cos_eff = 1.0f; sin_eff = 0.0f; }
    }

    float a_rot = cos_eff * A - sin_eff * Bb;
    float b_rot = sin_eff * A + cos_eff * Bb;

    const float cscale_eff = 1.0f + f * (cs_bin - 1.0f);
    float L2 = L + f * dl_bin;
    /* Helmholtz-Kohlrausch subtractive density on boosted bands. */
    const float boost = fmaxf(cscale_eff - 1.0f, 0.0f);
    L2 -= hk_k * boost * C * (4.0f * L * (1.0f - L));
    L2 = fminf(fmaxf(L2, 0.0f), 1.0f);

    a_rot *= cscale_eff; b_rot *= cscale_eff;

    /* Fixed-L chroma bisection gamut clamp (18 iterations). SoL hoists the cubics:
     * tr/tg/tb are affine in mid, so every channel is an exact cubic in mid whose 12
     * Horner coefficients are built ONCE here, ONLY inside if(!in_gamut); each iteration
     * is then 3 FMAs per channel instead of a full oklab_inv. Legacy keeps oklab_inv. */
    float rr, gg, bb2;
    oklab_inv(L2, a_rot, b_rot, rr, gg, bb2);
    if (!in_gamut(rr, gg, bb2)) {
        if constexpr (kSol) {
            const float kA =  0.3963377773761749f * a_rot + 0.2158037573090614f * b_rot;
            const float kT = -0.1055613458156449f * a_rot - 0.0638541747716271f * b_rot;
            const float kB = -0.0894841820996454f * a_rot - 1.2914855378645226f * b_rot;
            const float l2sq = L2 * L2, l3 = l2sq * L2;
            const float aA3 = kA * kA * kA, aA2 = 3.0f * kA * kA * L2, aA1 = 3.0f * kA * l2sq;
            const float aT3 = kT * kT * kT, aT2 = 3.0f * kT * kT * L2, aT1 = 3.0f * kT * l2sq;
            const float aB3 = kB * kB * kB, aB2 = 3.0f * kB * kB * L2, aB1 = 3.0f * kB * l2sq;
            const float R3 =  4.0767416621f * aA3 - 3.3077115913f * aT3 + 0.2309699292f * aB3;
            const float R2 =  4.0767416621f * aA2 - 3.3077115913f * aT2 + 0.2309699292f * aB2;
            const float R1 =  4.0767416621f * aA1 - 3.3077115913f * aT1 + 0.2309699292f * aB1;
            const float R0 =  4.0767416621f * l3   - 3.3077115913f * l3   + 0.2309699292f * l3;
            const float G3 = -1.2684380046f * aA3 + 2.6097574011f * aT3 - 0.3413193965f * aB3;
            const float G2 = -1.2684380046f * aA2 + 2.6097574011f * aT2 - 0.3413193965f * aB2;
            const float G1 = -1.2684380046f * aA1 + 2.6097574011f * aT1 - 0.3413193965f * aB1;
            const float G0 = -1.2684380046f * l3   + 2.6097574011f * l3   - 0.3413193965f * l3;
            const float B3 = -0.0041960863f * aA3 - 0.7034186147f * aT3 + 1.7076147010f * aB3;
            const float B2 = -0.0041960863f * aA2 - 0.7034186147f * aT2 + 1.7076147010f * aB2;
            const float B1 = -0.0041960863f * aA1 - 0.7034186147f * aT1 + 1.7076147010f * aB1;
            const float B0 = -0.0041960863f * l3   - 0.7034186147f * l3   + 1.7076147010f * l3;
            float lo = 0.0f, hi = 1.0f;
            for (int it = 0; it < 18; ++it) {
                const float mid = 0.5f * (lo + hi);
                rr = ((R3 * mid + R2) * mid + R1) * mid + R0;
                gg = ((G3 * mid + G2) * mid + G1) * mid + G0;
                bb2 = ((B3 * mid + B2) * mid + B1) * mid + B0;
                if (in_gamut(rr, gg, bb2)) lo = mid; else hi = mid;
            }
            rr = ((R3 * lo + R2) * lo + R1) * lo + R0;
            gg = ((G3 * lo + G2) * lo + G1) * lo + G0;
            bb2 = ((B3 * lo + B2) * lo + B1) * lo + B0;
        } else {
            float lo = 0.0f, hi = 1.0f;
            for (int it = 0; it < 18; ++it) {
                const float mid = 0.5f * (lo + hi);
                oklab_inv(L2, a_rot * mid, b_rot * mid, rr, gg, bb2);
                if (in_gamut(rr, gg, bb2)) lo = mid; else hi = mid;
            }
            oklab_inv(L2, a_rot * lo, b_rot * lo, rr, gg, bb2);
        }
    }

    const float er = fminf(fmaxf(rr, 0.0f), 1.0f);
    const float eg = fminf(fmaxf(gg, 0.0f), 1.0f);
    const float eb = fminf(fmaxf(bb2, 0.0f), 1.0f);

    /* Region-mask x opacity blend in linear space. */
    const float t = opacity * m;
    float orr = r * (1.0f - t) + er * t;
    float ogg = g * (1.0f - t) + eg * t;
    float obb = b * (1.0f - t) + eb * t;

    if (!lin_mode) { orr = lin_to_srgb_f<kSol>(orr); ogg = lin_to_srgb_f<kSol>(ogg); obb = lin_to_srgb_f<kSol>(obb); }

    dst[base + 0] = san_clamp(orr);
    dst[base + 1] = san_clamp(ogg);
    dst[base + 2] = san_clamp(obb);
    }
}

/* ------------------------------------------------------------------ */
/* Public C API — exactly two FDIT_API symbols exported.               */
/* ------------------------------------------------------------------ */

FDIT_API void fdit_hsl_selective_default_config(FditHslSelectiveConfig* out_cfg) {
    if (!out_cfg) return;
    for (int i = 0; i < FDIT_HSL_BANDS; ++i) {
        out_cfg->hue_shift_deg[i] = 0.0f;
        out_cfg->chroma_scale[i] = 1.0f;
        out_cfg->luma_shift[i] = 0.0f;
    }
    out_cfg->chroma_gate_lo = 0.015f;
    out_cfg->chroma_gate_hi = 0.06f;
    out_cfg->hk_density_k = 0.0f;
    out_cfg->opacity = 1.0f;
    out_cfg->protect_thresh = 0.999f;
    out_cfg->invert_mask = 0;
    out_cfg->input_is_linear = 0;
    out_cfg->reserved = 0;
}

static bool fdit_hsl_cfg_valid(const FditHslSelectiveConfig* c) {
    for (int i = 0; i < FDIT_HSL_BANDS; ++i) {
        if (!isfinite(c->hue_shift_deg[i]) || fabs(c->hue_shift_deg[i]) > 45.0f) return false;
        if (!isfinite(c->chroma_scale[i]) || c->chroma_scale[i] < 0.0f || c->chroma_scale[i] > 2.0f) return false;
        if (!isfinite(c->luma_shift[i]) || fabs(c->luma_shift[i]) > 0.30f) return false;
    }
    if (!isfinite(c->chroma_gate_lo) || c->chroma_gate_lo < 0.005f || c->chroma_gate_lo > 0.15f) return false;
    if (!isfinite(c->chroma_gate_hi) || c->chroma_gate_hi < c->chroma_gate_lo + 0.01f || c->chroma_gate_hi > 0.30f) return false;
    if (!isfinite(c->hk_density_k) || c->hk_density_k < 0.0f || c->hk_density_k > 0.60f) return false;
    if (!isfinite(c->opacity) || c->opacity < 0.0f || c->opacity > 1.0f) return false;
    if (!isfinite(c->protect_thresh) || c->protect_thresh < 0.5f || c->protect_thresh > 1.0f) return false;
    if (c->invert_mask != 0 && c->invert_mask != 1) return false;
    if (c->input_is_linear != 0 && c->input_is_linear != 1) return false;
    if (c->reserved != 0) return false;
    return true;
}

FDIT_API int32_t fdit_hsl_selective_apply_rgb_f32(const float* d_src_rgb_hwc, const float* d_mask_hw_opt,
                                                  const float* d_protect_hw_opt, float* d_dst_rgb_hwc,
                                                  int32_t width, int32_t height,
                                                  const FditHslSelectiveConfig* cfg, cudaStream_t stream) {
    if (!d_src_rgb_hwc || !d_dst_rgb_hwc || !cfg) return -1;
    if (width <= 0 || height <= 0) return -2;

    const uint64_t np64 = (uint64_t(width)) * (uint64_t(height));
    if (np64 == 0 || np64 > SIZE_MAX / (3 * sizeof(float))) return -2; /* full byte-count overflow guard */
    const size_t np = (size_t)np64;
    const size_t rgb_bytes = np * 3 * sizeof(float);
    const size_t hw_bytes = np * sizeof(float);

    /* Alignment guards (<4B rejected). NULL optional buffers get zero span so they never
     * participate in overlap checks. */
    const uintptr_t ptrs[4] = { (uintptr_t)d_src_rgb_hwc, (uintptr_t)d_mask_hw_opt,
                                (uintptr_t)d_protect_hw_opt, (uintptr_t)d_dst_rgb_hwc };
    const size_t lens[4] = { rgb_bytes, d_mask_hw_opt ? hw_bytes : 0u, d_protect_hw_opt ? hw_bytes : 0u, rgb_bytes };
    for (int k = 0; k < 4; ++k) {
        if ((ptrs[k] & 3u) != 0u) return -2;
        if (lens[k] != 0 && ptrs[k] > UINTPTR_MAX - lens[k]) return -2; /* address-space overflow */
    }

    /* Overlap policy: dst==src in-place allowed; any other pairwise overlap rejected
     * (this also rejects dst==mask and dst==protect outright). */
    for (int a = 0; a < 4; ++a) {
        if (lens[a] == 0) continue;
        for (int b = a + 1; b < 4; ++b) {
            if (lens[b] == 0) continue;
            const uintptr_t lo_a = ptrs[a], hi_a = ptrs[a] + lens[a];
            const uintptr_t lo_b = ptrs[b], hi_b = ptrs[b] + lens[b];
            const bool overlap = (lo_a < hi_b) && (lo_b < hi_a);
            if (!overlap) continue;
            const bool inplace_ok = ((a == 0 && b == 3) || (a == 3 && b == 0)) && (ptrs[a] == ptrs[b]);
            if (!inplace_ok) return -2;
        }
    }

    if (!fdit_hsl_cfg_valid(cfg)) return -2;

    int identity_cfg = 1; /* all bands neutral + no HK density -> exact 0-ULP passthrough everywhere */
    for (int i = 0; i < FDIT_HSL_BANDS; ++i) {
        if (cfg->hue_shift_deg[i] != 0.0f || cfg->chroma_scale[i] != 1.0f || cfg->luma_shift[i] != 0.0f) { identity_cfg = 0; break; }
    }
    if (cfg->hk_density_k != 0.0f) identity_cfg = 0;

    /* Dynamic per-call legacy opt-out (read on EVERY call): FDIT_HSL_SELECTIVE_LEGACY=1
     * selects the untouched legacy W21e kernel for honest same-binary ABBA benchmarking;
     * unset or any other value selects the Wave FD-W31b Speed-of-Light path. Read BEFORE
     * the fast path so the legacy path never gets D2D-copied out of the ABBA bench. */
    const char* lg_env = std::getenv("FDIT_HSL_SELECTIVE_LEGACY");
    const bool use_legacy = (lg_env != nullptr && std::strcmp(lg_env, "1") == 0);

    /* Host-side fast path (SoL ONLY): identity config or opacity<=0 is an exact bitwise
     * passthrough everywhere -> skip the LUT build and the kernel entirely. In-place is a
     * no-op; out-of-place is a single cudaMemcpyAsync D2D copy (graph-capture safe). */
    if (!use_legacy && (identity_cfg || cfg->opacity <= 0.0f)) {
        if (d_dst_rgb_hwc == d_src_rgb_hwc) return 0;
        const cudaError_t err = cudaMemcpyAsync(d_dst_rgb_hwc, d_src_rgb_hwc, rgb_bytes,
                                                cudaMemcpyDeviceToDevice, stream);
        return (err == cudaSuccess) ? 0 : -3;
    }

    FditHslLut lut;
    fdit_hsl_build_lut(&lut, cfg);

    const int threads = 256;
    const size_t blocks_needed = (np + (size_t)threads - 1) / (size_t)threads;
    if (blocks_needed > 0x7FFFFFFFu) return -2; /* grid-dim overflow guard */

    /* Host-precomputed inverse gate span: the SoL kernel multiplies instead of dividing. */
    const float inv_gate_span = 1.0f / (cfg->chroma_gate_hi - cfg->chroma_gate_lo);

    if (use_legacy) {
        /* Legacy cap kept untouched: uncapped grid sized from np, one px/thread. */
        const unsigned int blocks = (unsigned int)blocks_needed;
        fdit_hsl_selective_kernel_impl<false, false><<<blocks, threads, 0, stream>>>(
            d_src_rgb_hwc, d_mask_hw_opt, d_protect_hw_opt, d_dst_rgb_hwc, np, lut,
            cfg->invert_mask, cfg->input_is_linear, cfg->chroma_gate_lo, cfg->chroma_gate_hi,
            inv_gate_span, cfg->hk_density_k, cfg->opacity, cfg->protect_thresh, identity_cfg);
    } else {
        /* SoL grid capped at 1024 blocks: the grid-stride loop covers the remainder while
         * keeping the per-block SMEM LUT fills to a bounded total (~4MB at 26MP instead of
         * ~400MB across an uncapped ~101k-block grid). */
        unsigned int blocks = (unsigned int)((blocks_needed < (size_t)1024u) ? blocks_needed : (size_t)1024u);
        if (blocks < 1u) blocks = 1u;
        if (cfg->input_is_linear != 0) {
            /* SoL with compile-time-specialized linear input/output (zero gamma branches). */
            fdit_hsl_selective_kernel_impl<true, true><<<blocks, threads, 0, stream>>>(
                d_src_rgb_hwc, d_mask_hw_opt, d_protect_hw_opt, d_dst_rgb_hwc, np, lut,
                cfg->invert_mask, cfg->input_is_linear, cfg->chroma_gate_lo, cfg->chroma_gate_hi,
                inv_gate_span, cfg->hk_density_k, cfg->opacity, cfg->protect_thresh, identity_cfg);
        } else {
            fdit_hsl_selective_kernel_impl<true, false><<<blocks, threads, 0, stream>>>(
                d_src_rgb_hwc, d_mask_hw_opt, d_protect_hw_opt, d_dst_rgb_hwc, np, lut,
                cfg->invert_mask, cfg->input_is_linear, cfg->chroma_gate_lo, cfg->chroma_gate_hi,
                inv_gate_span, cfg->hk_density_k, cfg->opacity, cfg->protect_thresh, identity_cfg);
        }
    }
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return -3;
    return 0;
}
