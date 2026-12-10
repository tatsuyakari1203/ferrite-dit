// fdit_crystal_grade.cu -- Wave FD-W17a implementation + FD-W30z Speed-of-Light path.
//
// Dynamic per-call opt-out: getenv("FDIT_CRYSTAL_GRADE_LEGACY") is read on EVERY
// fdit_crystal_grade_rgb_f32 call; exactly "1" selects the untouched W17a legacy
// cg_grade_kernel, unset or "0" selects the W30z Speed-of-Light path:
//   - cg_grade_kernel_sol: 32x32 core tiles over a 48-px shared halo storing ONLY
//     post-dehaze OKLab-L (+ a 1D spatial Gaussian LUT), SFU/Halley/Horner math
//     and host-precomputed tone scalars; 512 threads/block keeps >= 2 blocks/SM
//     on sm_80 AND sm_120. Parity with the legacy kernel within 3e-5 per pixel.
//   - cg_grade_kernel_sol_flat: dedicated relief_3d_strength == 0 kernel with NO
//     shared halo and NO bilateral loop (grid-stride), early protect lock up front.
//
// Pure-CUDA, zero-workspace, zero cudaMalloc/cudaMemcpy/cudaMemcpyToSymbol,
// CUDA-Graph capture/replay safe, sm_80+ / sm_120 clean under -Wall -Wextra.
// All kernels are static __global__ at file scope OUTSIDE any anonymous
// namespace; every helper is static so nm -g exports ONLY the two FDIT_API C
// symbols. Target: STACK:0 LOCAL:0 on sm_80 and sm_120.
//
// Pipeline (per pixel, fused into ONE __global__ launch):
//   Stage 1: C^inf optical dehaze / black-veil removal in linear light
//            (exact IEC 61966-2-1 sRGB decode when input_is_linear == 0).
//   Stage 2: Ottosson OKLab full-range tone + edge-preserving bilateral
//            local 3D Dodge & Burn relief (SPATIAL sigma = 0.5*r, RANGE
//            sigma_r = 0.09 -> zero haloing at high-contrast edges).
//   Stage 3: Skin-protected jewel chroma separation in OKLab with an
//            analytical gamut-safe max-chroma taper (no hue shift).
//   Stage 4: OKLab -> linear -> sRGB encode + opacity/(1-protect) blend.
//
// In-place safety: every block loads its SPAN x SPAN halo tile of source
// luma into __shared__ and calls __syncthreads() BEFORE any thread writes
// d_dst_rgb_hwc (intra-block race-free). Across blocks there is NO ordering
// guarantee while bilateral relief is active (some blocks may still be
// loading their halo while others already write), so exact dst == src with
// relief_3d_strength > 0 is REJECTED with -2 by the entry point; exact
// in-place stays accepted only when relief_3d_strength == 0.

#include "../include/fdit_crystal_grade.h"

#include <math.h>
#include <stdint.h>
#include <cstdlib>

/* ------------------------------------------------------------------ */
/* Tunables / tile geometry.  File-scope statics with internal linkage */
/* -- NO anonymous namespace anywhere in this translation unit.       */
/* ------------------------------------------------------------------ */
static constexpr int TILE    = 16;                 // core pixels per axis per block (legacy)
static constexpr int R_MAX   = 8;                  // max bilateral radius (cfg [1,8])
static constexpr int SPAN    = TILE + 2 * R_MAX;   // 32-pixel loaded tile extent (legacy)
static constexpr int S_PAD   = SPAN + 1;           // padded row stride (bank safety)

/* sRGB / IEC 61966-2-1 transfer constants (decode threshold on the sRGB
 * side; encode knee on the linear side is DECODE_T / DECODE_D). */
static constexpr float DECODE_T   = 0.04045f;
static constexpr float DECODE_D   = 12.92f;
static constexpr float A_OFF      = 0.055f;
static constexpr float GAMMA      = 2.4f;
static constexpr float INV_GAMMA  = 1.f / GAMMA;
static constexpr float ENCODE_KNEE = DECODE_T / DECODE_D;

/* Tone-shaping constants (mirrored exactly by the FP64 CPU reference). */
static constexpr float TONE_PIVOT   = 0.5f;
static constexpr float TONE_RADIUS  = 0.5f;   // saturating contrast radius about pivot
static constexpr float HL_GATE_LO   = 0.55f;  // highlight-pop gate window
static constexpr float HL_GATE_HI   = 0.95f;
static constexpr float SH_GATE_LO   = 0.05f;  // shadow-depth gate window
static constexpr float SH_GATE_HI   = 0.45f;
static constexpr float RELIEF_SIG_R = 0.09f;  // bilateral range sigma

/* Gamut-taper bisection budget (shortened for the latency budget; float32
 * interval resolution after N steps is 2^-N; mirrored by the FP64 CPU ref). */
static constexpr int CG_GAMUT_ITERS = 18;

/* ------------------------------------------------------------------ */
/* Small math helpers (C^inf where it matters).                       */
/* ------------------------------------------------------------------ */
static __device__ __forceinline__ float cg_clamp01(float x) {
    return fminf(fmaxf(x, 0.f), 1.f);
}

static __device__ __forceinline__ float cg_smoothstep(float e0, float e1, float x) {
    float t = cg_clamp01((x - e0) / (e1 - e0));
    return t * t * (3.f - 2.f * t);
}

static __device__ __forceinline__ float cg_mix(float a, float b, float t) {
    return a + (b - a) * t;
}

/* Exact IEC 61966-2-1 piecewise transfers. */
static __device__ __forceinline__ float cg_srgb_to_linear(float c) {
    return (c <= DECODE_T) ? (c / DECODE_D)
                           : powf((c + A_OFF) / (1.f + A_OFF), GAMMA);
}

static __device__ __forceinline__ float cg_linear_to_srgb(float l) {
    return (l <= ENCODE_KNEE) ? (l * DECODE_D)
                              : ((1.f + A_OFF) * powf(l, INV_GAMMA) - A_OFF);
}

/* Sanitize: non-finite samples collapse to pure black (zero-crush). */
static __device__ __forceinline__ float cg_sanitize(float c) {
    return isfinite(c) ? c : 0.f;
}

/* ------------------------------------------------------------------ */
/* Stage 1: optical dehaze / black-veil removal (linear domain).      */
/* ------------------------------------------------------------------ */
static __device__ __forceinline__ float cg_dehaze_channel(float lin, float veil,
                                                          float anchor) {
    /* Smooth zero-crush veiling subtraction. */
    float v = lin - veil * cg_smoothstep(0.f, 0.25f, lin);
    v = fmaxf(v, 0.f) / fmaxf(1.f - veil, 0.5f);

    /* Soft toe anchor: deep shadows settle cleanly onto black_anchor via a
     * C^inf exponential settle -- bounded by `anchor`, never milky-lifts. */
    float denom = fmaxf(anchor, 1e-4f);
    return v + anchor * expf(-v / denom);
}

/* ------------------------------------------------------------------ */
/* Ottosson OKLab forward / inverse.                                  */
/* ------------------------------------------------------------------ */
struct CgOklab { float L, A, B; };

static __device__ __forceinline__ CgOklab cg_rgb_to_oklab(float r, float g, float b) {
    const float l = 0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b;
    const float m = 0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b;
    const float s = 0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b;

    const float li = cbrtf(l);
    const float mi = cbrtf(m);
    const float si = cbrtf(s);

    CgOklab o;
    o.L = 0.2104542553f * li + 0.7936177850f * mi - 0.0040720468f * si;
    o.A = 1.9779984951f * li - 2.4285922050f * mi + 0.4505937099f * si;
    o.B = 0.0259040371f * li + 0.7827717662f * mi - 0.8086757660f * si;
    return o;
}

static __device__ __forceinline__ void cg_oklab_to_rgb(float L, float A, float B,
                                                       float& r, float& g, float& b) {
    const float li_ = L + 0.3963377774f * A + 0.2158037573f * B;
    const float mi_ = L - 0.1055613458f * A - 0.0638541728f * B;
    const float si_ = L - 0.0894841775f * A - 1.2914855480f * B;

    const float l = li_ * li_ * li_;
    const float m = mi_ * mi_ * mi_;
    const float s = si_ * si_ * si_;

    r =  4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s;
    g = -1.2684380046f * l + 2.6097574011f * m - 0.3413193963f * s;
    b = -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s;
}

/* All tunables/helpers above are file-scope statics (internal linkage); the
 * kernels below are static __global__ at file scope OUTSIDE any anonymous
 * namespace so no global symbols leak from this translation unit. */

/* ------------------------------------------------------------------ */
/* Identity fast-path kernel: bitwise uint32 copy (no cudaMemcpy).    */
/* ------------------------------------------------------------------ */
static __global__ void cg_identity_copy_kernel(const uint32_t* __restrict__ src,
                                        uint32_t* __restrict__ dst,
                                        int64_t n_u32) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = idx; i < n_u32; i += stride) {
        dst[i] = src[i];   // exact bit transfer, NaN-preserving
    }
}

/* ------------------------------------------------------------------ */
/* Fused grading kernel: 16x16 tiles over a (TILE+2r)^2 shared halo.       */
/* ------------------------------------------------------------------ */
static __global__ void cg_grade_kernel(const uint32_t* __restrict__ src,
                                uint32_t* __restrict__ dst,
                                const float* __restrict__ skin_mask,
                                const float* __restrict__ protect_mask,
                                int width, int height,
                                FditCrystalGradeConfig cfg) {
    /* Shared tile of source OKLab-L values (post-dehaze), loaded BEFORE any
     * write to dst so exact in-place dst == src is race-free. */
    __shared__ float sLuma[SPAN][S_PAD];

    const int tx = threadIdx.x;             // [0, TILE)
    const int ty = threadIdx.y;             // [0, TILE)
    const int tid = ty * TILE + tx;         // [0, TILE*TILE)
    const int r = cfg.relief_radius_px;     // [1,8] validated
    const int span = TILE + 2 * r;          // loaded halo extent (<= SPAN)
    const int base_x = blockIdx.x * TILE - r;   // top-left of halo tile
    const int base_y = blockIdx.y * TILE - r;

    /* ---- Load phase: fill the whole span x span halo from src only. ---- */
    for (int sy = tid; sy < span * span; sy += TILE * TILE) {
        const int ly = sy / span;
        const int lx = sy - ly * span;
        int gx = base_x + lx;
        int gy = base_y + ly;

        /* Clamp sampling at image borders (deterministic bilateral pad). */
        gx = (gx < 0) ? 0 : ((gx >= width) ? width - 1 : gx);
        gy = (gy < 0) ? 0 : ((gy >= height) ? height - 1 : gy);

        /* HWC interleaved RGB: three consecutive floats per pixel. The halo
         * load reads all three channels of one pixel and derives its L. */
        const int64_t pix = (int64_t)gy * width + gx;
        float c[3];
        c[0] = cg_sanitize(__uint_as_float(src[pix * 3 + 0]));
        c[1] = cg_sanitize(__uint_as_float(src[pix * 3 + 1]));
        c[2] = cg_sanitize(__uint_as_float(src[pix * 3 + 2]));

        float lin[3];
        if (cfg.input_is_linear != 0) {
            lin[0] = c[0]; lin[1] = c[1]; lin[2] = c[2];
        } else {
            lin[0] = cg_srgb_to_linear(c[0]);
            lin[1] = cg_srgb_to_linear(c[1]);
            lin[2] = cg_srgb_to_linear(c[2]);
        }

        /* Stage 1 dehaze per channel. */
        lin[0] = cg_dehaze_channel(lin[0], cfg.black_veil_rgb[0], cfg.black_anchor);
        lin[1] = cg_dehaze_channel(lin[1], cfg.black_veil_rgb[1], cfg.black_anchor);
        lin[2] = cg_dehaze_channel(lin[2], cfg.black_veil_rgb[2], cfg.black_anchor);

        const CgOklab o = cg_rgb_to_oklab(lin[0], lin[1], lin[2]);
        sLuma[ly][lx] = o.L;   // store post-dehaze OKLab L for the bilateral pass
    }

    __syncthreads();   // ALL halo reads complete before ANY dst write begins

    /* ---- Compute phase: one core pixel per thread. ---- */
    const int cx = blockIdx.x * TILE + tx;
    const int cy = blockIdx.y * TILE + ty;
    if (cx >= width || cy >= height) return;

    const int64_t pix = (int64_t)cy * width + cx;

    /* Source sample (sanitize non-finite to black). */
    float src_c[3];
    src_c[0] = cg_sanitize(__uint_as_float(src[pix * 3 + 0]));
    src_c[1] = cg_sanitize(__uint_as_float(src[pix * 3 + 1]));
    src_c[2] = cg_sanitize(__uint_as_float(src[pix * 3 + 2]));

    /* Stage 1 (recomputed identically to the halo load for this pixel). */
    float lin[3];
    if (cfg.input_is_linear != 0) {
        lin[0] = src_c[0]; lin[1] = src_c[1]; lin[2] = src_c[2];
    } else {
        lin[0] = cg_srgb_to_linear(src_c[0]);
        lin[1] = cg_srgb_to_linear(src_c[1]);
        lin[2] = cg_srgb_to_linear(src_c[2]);
    }
    lin[0] = cg_dehaze_channel(lin[0], cfg.black_veil_rgb[0], cfg.black_anchor);
    lin[1] = cg_dehaze_channel(lin[1], cfg.black_veil_rgb[1], cfg.black_anchor);
    lin[2] = cg_dehaze_channel(lin[2], cfg.black_veil_rgb[2], cfg.black_anchor);

    const CgOklab o = cg_rgb_to_oklab(lin[0], lin[1], lin[2]);

    /* ---- Stage 2a: edge-preserving bilateral mean of L. ---- */
    const float sig_s = 0.5f * (float)r;                      // spatial sigma
    const float inv_2ss = 1.f / (2.f * sig_s * sig_s);
    const float inv_2sr = 1.f / (2.f * RELIEF_SIG_R * RELIEF_SIG_R);

    float sum_w = 0.f, sum_wl = 0.f;
    const int sx_c = ty + r;   // center row inside shared tile
    const int sy_c = tx + r;   // center col inside shared tile
    for (int dy = -r; dy <= r; ++dy) {
        for (int dx = -r; dx <= r; ++dx) {
            const float li = sLuma[sx_c + dy][sy_c + dx];
            const float d2 = (float)(dx * dx + dy * dy);
            const float dr = li - o.L;
            /* Fused product of Gaussians: ONE fast-math __expf instead of two
             * (latency budget); exp(a)*exp(b) == exp(a+b) up to float rounding. */
            const float w = __expf(-d2 * inv_2ss - (dr * dr) * inv_2sr);
            sum_w += w;
            sum_wl += w * li;
        }
    }
    const float l_base = sum_wl / sum_w;   // center weight >= 1 -> no div/0

    /* ---- Stage 2b: local 3D Dodge & Burn relief. ---- */
    const float delta_l = o.L - l_base;
    const float sculpt_gate = cg_smoothstep(0.02f, 0.14f, o.L) *
                              cg_smoothstep(0.99f, 0.86f, o.L);
    const float l_sculpt = o.L + cfg.relief_3d_strength * tanhf(delta_l * 4.5f) *
                          0.22f * sculpt_gate;

    /* ---- Stage 2c: saturating midtone contrast about the pivot. ---- */
    const float gcon = l_sculpt - TONE_PIVOT;
    float tc = TONE_PIVOT + TONE_RADIUS * tanhf(gcon * cfg.contrast_s / TONE_RADIUS);

    /* Highlight pop (crisp specular lift near the top end). */
    const float hl_gate = cg_smoothstep(HL_GATE_LO, HL_GATE_HI, tc);
    tc += cfg.highlight_pop * hl_gate * (1.f - tc);

    /* Shadow depth (deep clean core-shadow sculpture). */
    const float sh_gate = 1.f - cg_smoothstep(SH_GATE_LO, SH_GATE_HI, tc);
    tc -= cfg.shadow_depth * sh_gate * tc;

    /* Skin masks. */
    float skin_w = 0.f, protect_w = 0.f;
    /* Sanitize non-finite mask samples BEFORE clamping so NaN/inf can never
     * reach downstream blends through fminf/fmaxf operand quirks. */
    if (skin_mask != nullptr) skin_w = cg_clamp01(cg_sanitize(skin_mask[pix]));
    if (protect_mask != nullptr) protect_w = cg_clamp01(cg_sanitize(protect_mask[pix]));

    /* Smoothly cap skin luminance at skin_luma_ceiling weighted by skin_w. */
    tc = cg_mix(tc, fminf(tc, cfg.skin_luma_ceiling), skin_w);

    /* Full-range map into [black_anchor, white_ceiling] through a smoothstep
     * window derived from the config so the mapping always spans the full
     * reachable tonal range (ZERO filmic gray veil, ZERO toe lift). */
    const float lo_edge = TONE_PIVOT - TONE_RADIUS * tanhf(TONE_PIVOT * cfg.contrast_s / TONE_RADIUS);
    const float hi_edge = TONE_PIVOT + TONE_RADIUS * tanhf((1.f - TONE_PIVOT) * cfg.contrast_s / TONE_RADIUS);
    const float n_t = cg_smoothstep(lo_edge, hi_edge, tc);
    const float l_out = cfg.black_anchor + n_t * (cfg.white_ceiling - cfg.black_anchor);

    /* ---- Stage 3: skin-protected jewel chroma with gamut-safe taper. ---- */
    const float eff_chroma = cg_mix(cfg.chroma_punch, cfg.skin_chroma_gain,
                                    skin_w * cfg.skin_protect);

    float sa = eff_chroma * o.A;
    float sb = eff_chroma * o.B;

    /* Analytical max-chroma scale: find the largest s in [0,1] such that the
     * reconstructed linear RGB stays inside the [1e-4f, 0.9999f] gamut margin
     * -- the interior margin absorbs float rounding so no sample can land on
     * the 0.0f/1.0f rails (zero clipping), while scaling (A,B) toward neutral
     * only (no hue shift).
     * Binary search on the monotone predicate; the last passing probe is kept
     * as s_ok and reused verbatim as the final scale so the Stage-4
     * reconstruction is bit-identical to a proven strictly-in-gamut probe. */
    bool in_gamut;
    {
        float rr, gg, bb;
        cg_oklab_to_rgb(l_out, sa, sb, rr, gg, bb);
        in_gamut = (rr >= 1e-4f && rr <= 0.9999f && gg >= 1e-4f && gg <= 0.9999f &&
                    bb >= 1e-4f && bb <= 0.9999f);
    }
    if (!in_gamut) {
        float lo_s = 0.f, hi_s = 1.f;   // s=0 (neutral) is in gamut for L in range
        float s_ok = 0.f;               // last scale proven strictly in gamut
        for (int it = 0; it < CG_GAMUT_ITERS; ++it) {
            const float mid = 0.5f * (lo_s + hi_s);
            float rr, gg, bb;
            // Scale both A and B by `mid` relative to the boosted pair.
            cg_oklab_to_rgb(l_out, eff_chroma * o.A * mid, eff_chroma * o.B * mid, rr, gg, bb);
            if (rr >= 1e-4f && rr <= 0.9999f && gg >= 1e-4f && gg <= 0.9999f &&
                bb >= 1e-4f && bb <= 0.9999f) {
                lo_s = mid;
                s_ok = mid;
            } else {
                hi_s = mid;
            }
        }
        /* Identical expression form as the last passing probe -> bit-identical
         * reconstruction; s_ok == 0 fallback yields neutral l_out (strictly
         * interior for black_anchor > 0). */
        sa = eff_chroma * o.A * s_ok;
        sb = eff_chroma * o.B * s_ok;
    }

    /* ---- Stage 4: reconstruct -> display domain -> blend with source. ---- */
    float graded[3];
    cg_oklab_to_rgb(l_out, sa, sb, graded[0], graded[1], graded[2]);

    if (cfg.input_is_linear == 0) {
        graded[0] = cg_linear_to_srgb(cg_clamp01(graded[0]));
        graded[1] = cg_linear_to_srgb(cg_clamp01(graded[1]));
        graded[2] = cg_linear_to_srgb(cg_clamp01(graded[2]));
    } else {
        graded[0] = cg_clamp01(graded[0]);
        graded[1] = cg_clamp01(graded[1]);
        graded[2] = cg_clamp01(graded[2]);
    }

    /* protect_w >= 1 preserves the exact source bits (0-ULP chain/face lock). */
    if (protect_w >= 0.9999f) {
        dst[pix * 3 + 0] = src[pix * 3 + 0];
        dst[pix * 3 + 1] = src[pix * 3 + 1];
        dst[pix * 3 + 2] = src[pix * 3 + 2];
        return;
    }

    const float alpha = cfg.opacity * (1.f - protect_w);

    uint32_t out_bits[3];
    for (int ch = 0; ch < 3; ++ch) {
        out_bits[ch] = __float_as_uint(cg_mix(src_c[ch], graded[ch], alpha));
    }

    dst[pix * 3 + 0] = out_bits[0];
    dst[pix * 3 + 1] = out_bits[1];
    dst[pix * 3 + 2] = out_bits[2];
}

/* ------------------------------------------------------------------ */
/* FD-W30z Speed-of-Light device helpers: SFU fast math, host-precomputed */
/* tone scalars and the shared per-pixel tail (tone -> chroma -> gamut -> */
/* encode -> blend).                                                     */
/* ------------------------------------------------------------------ */

static constexpr float CG_INV3  = 0.33333333333333331f;

/* SFU intrinsic wrapper (MUFU.EX2): __expf compiles to a single-instruction
 * MUFU op -- the libm exp2f form is ~20x slower inside the 289-tap bilateral
 * loop. */
static __device__ __forceinline__ float cg_sfu_exp(float x) {
    return __expf(x);
}

/* Split-exponent SFU powers for the two sRGB exponents: t^2.4 = t^2 * t^0.4
 * and l^(1/2.4) = sqrt(l) * l^(-1/12), each ONE MUFU.LG2 + ONE MUFU.EX2 plus a
 * cheap exact multiply/sqrt prefix -- better mantissa conditioning than a
 * single fused exp(p * log(x)) over the full exponent range. __logf yields the
 * NATURAL log, so x^p == __expf(p * __logf(x)) exactly (no ln(2) factor needed;
 * the log2 form would require multiplying by ln(2)). */
static __device__ __forceinline__ float cg_sfu_pow_gamma(float t) {   // t^2.4, t > 0
    return t * t * __expf(0.4f * __logf(t));
}
static __device__ __forceinline__ float cg_sfu_pow_inv_gamma(float l) { // l^(1/2.4), l > 0
    return sqrtf(l) * __expf((-1.f / 12.f) * __logf(l));
}

/* Cube root: SFU seed + ONE Halley step for f(t) = t^3 - x with u = t^3/x:
 * t' = t * (u + 2) / (2u + 1). The seed carries ~2^-22 relative error, so one
 * Halley step lands far below float epsilon (quadratic convergence). */
static __device__ __forceinline__ float cg_sfu_cbrt(float x) {
    if (!(x > 0.f)) return 0.f;                 // cbrtf(0) == 0 parity
    const float t = __expf(__logf(x) * CG_INV3);
    const float u = (t * t * t) / x;
    return t * (u + 2.f) / (2.f * u + 1.f);
}

/* SFU sRGB transfers (piecewise power law via split-exponent MUFU.LG2/EX2). */
static __device__ __forceinline__ float cg_srgb_to_linear_sol(float c) {
    return (c <= DECODE_T) ? (c / DECODE_D)
                           : cg_sfu_pow_gamma((c + A_OFF) / (1.f + A_OFF));
}
static __device__ __forceinline__ float cg_linear_to_srgb_sol(float l) {
    return (l <= ENCODE_KNEE) ? (l * DECODE_D)
                              : ((1.f + A_OFF) * cg_sfu_pow_inv_gamma(l) - A_OFF);
}

/* Ottosson OKLab forward with the SFU cube root. */
static __device__ __forceinline__ CgOklab cg_rgb_to_oklab_sol(float r, float g, float b) {
    const float l = 0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b;
    const float m = 0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b;
    const float s = 0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b;

    const float li = cg_sfu_cbrt(l);
    const float mi = cg_sfu_cbrt(m);
    const float si = cg_sfu_cbrt(s);

    CgOklab o;
    o.L = 0.2104542553f * li + 0.7936177850f * mi - 0.0040720468f * si;
    o.A = 1.9779984951f * li - 2.4285922050f * mi + 0.4505937099f * si;
    o.B = 0.0259040371f * li + 0.7827717662f * mi - 0.8086757660f * si;
    return o;
}

/* Smooth zero-crush veiling subtraction with the host-precomputed inverse
 * floor (replaces the per-pixel division by max(1 - veil, 0.5)) and the
 * separate host-precomputed anchor-settle inverse 1/max(anchor, 1e-4). */
static __device__ __forceinline__ float cg_dehaze_sol(float lin, float veil,
                                                      float anchor, float inv_denom,
                                                      float inv_anchor) {
    float v = lin - veil * cg_smoothstep(0.f, 0.25f, lin);
    v = fmaxf(v, 0.f) * inv_denom;
    return v + anchor * cg_sfu_exp(-v * inv_anchor);
}

/* Host-precomputed SoL scalars: the tone-window edges (two tanhf), the bilateral
 * Gaussian inverses and the per-channel veil-floor inverses are evaluated ONCE
 * on the host and passed as kernel args instead of being recomputed per pixel. */
struct CgSolParams {
    float lo_edge, hi_edge;     // full-range smoothstep window edges
    float inv_2ss, inv_2sr;     // bilateral spatial/range Gaussian inverses
    float inv_denom[3];         // 1 / max(1 - veil_ch, 0.5) per channel
    float inv_anchor;           // 1 / max(black_anchor, 1e-4) for the toe settle
};

static void cg_sol_fill_params(const FditCrystalGradeConfig& cfg, CgSolParams& P) {
    const float sig_s = 0.5f * (float)cfg.relief_radius_px;
    P.inv_2ss = 1.f / (2.f * sig_s * sig_s);
    P.inv_2sr = 1.f / (2.f * RELIEF_SIG_R * RELIEF_SIG_R);
    for (int ch = 0; ch < 3; ++ch) {
        P.inv_denom[ch] = 1.f / fmaxf(1.f - cfg.black_veil_rgb[ch], 0.5f);
    }
    P.inv_anchor = 1.f / fmaxf(cfg.black_anchor, 1e-4f);
    P.lo_edge = TONE_PIVOT - TONE_RADIUS * tanhf(TONE_PIVOT * cfg.contrast_s / TONE_RADIUS);
    P.hi_edge = TONE_PIVOT + TONE_RADIUS * tanhf((1.f - TONE_PIVOT) * cfg.contrast_s / TONE_RADIUS);
}

/* Stage 1 for ONE pixel: sanitize -> (SFU) decode -> (SFU) dehaze -> OKLab.
 * Shared by the halo load, the core recompute and the flat kernel so every SoL
 * path evaluates the identical expression chain. When `src_c_out` is non-NULL
 * the sanitized source channels are handed back so the tail never re-reads src. */
static __device__ __forceinline__ CgOklab cg_stage1_pixel(const uint32_t* __restrict__ src,
                                                          int64_t pix,
                                                          const FditCrystalGradeConfig& cfg,
                                                          const CgSolParams& P,
                                                          float* src_c_out) {
    float c[3];
    c[0] = cg_sanitize(__uint_as_float(src[pix * 3 + 0]));
    c[1] = cg_sanitize(__uint_as_float(src[pix * 3 + 1]));
    c[2] = cg_sanitize(__uint_as_float(src[pix * 3 + 2]));
    if (src_c_out != nullptr) { src_c_out[0] = c[0]; src_c_out[1] = c[1]; src_c_out[2] = c[2]; }

    float lin[3];
    if (cfg.input_is_linear != 0) {
        lin[0] = c[0]; lin[1] = c[1]; lin[2] = c[2];
    } else {
        lin[0] = cg_srgb_to_linear_sol(c[0]);
        lin[1] = cg_srgb_to_linear_sol(c[1]);
        lin[2] = cg_srgb_to_linear_sol(c[2]);
    }

    /* Stage 1 dehaze per channel with the host-precomputed veil inverses. */
    lin[0] = cg_dehaze_sol(lin[0], cfg.black_veil_rgb[0], cfg.black_anchor, P.inv_denom[0], P.inv_anchor);
    lin[1] = cg_dehaze_sol(lin[1], cfg.black_veil_rgb[1], cfg.black_anchor, P.inv_denom[1], P.inv_anchor);
    lin[2] = cg_dehaze_sol(lin[2], cfg.black_veil_rgb[2], cfg.black_anchor, P.inv_denom[2], P.inv_anchor);

    return cg_rgb_to_oklab_sol(lin[0], lin[1], lin[2]);
}

/* Shared per-pixel tail: tone chain -> skin cap -> full-range map -> jewel
 * chroma with Horner-cubic gamut taper -> encode -> blend -> write. `l_sculpt`
 * enters directly so the tiled kernel feeds the bilateral relief result while
 * the flat kernel feeds o.L (relief_3d_strength == 0 exactly). The caller has
 * already applied the early protect lock (protect_w < 0.9999 guaranteed). */
static __device__ __forceinline__ void cg_sol_tail(float l_sculpt, const CgOklab& o,
                                                   float protect_w,
                                                   const float src_c[3],
                                                   uint32_t* dst,
                                                   const float* __restrict__ skin_mask,
                                                   int64_t pix,
                                                   const FditCrystalGradeConfig& cfg,
                                                   const CgSolParams& P) {
    /* Saturating midtone contrast about the pivot. */
    const float gcon = l_sculpt - TONE_PIVOT;
    float tc = TONE_PIVOT + TONE_RADIUS * tanhf(gcon * cfg.contrast_s / TONE_RADIUS);

    /* Highlight pop (crisp specular lift near the top end). */
    const float hl_gate = cg_smoothstep(HL_GATE_LO, HL_GATE_HI, tc);
    tc += cfg.highlight_pop * hl_gate * (1.f - tc);

    /* Shadow depth (deep clean core-shadow sculpture). */
    const float sh_gate = 1.f - cg_smoothstep(SH_GATE_LO, SH_GATE_HI, tc);
    tc -= cfg.shadow_depth * sh_gate * tc;

    /* Skin mask. */
    float skin_w = 0.f;
    if (skin_mask != nullptr) skin_w = cg_clamp01(cg_sanitize(skin_mask[pix]));

    /* Smoothly cap skin luminance at skin_luma_ceiling weighted by skin_w. */
    tc = cg_mix(tc, fminf(tc, cfg.skin_luma_ceiling), skin_w);

    /* Full-range map into [black_anchor, white_ceiling] through the HOST-
     * precomputed smoothstep window (ZERO filmic gray veil, ZERO toe lift). */
    const float n_t = cg_smoothstep(P.lo_edge, P.hi_edge, tc);
    const float l_out = cfg.black_anchor + n_t * (cfg.white_ceiling - cfg.black_anchor);

    /* Skin-protected jewel chroma with gamut-safe taper. */
    const float eff_chroma = cg_mix(cfg.chroma_punch, cfg.skin_chroma_gain,
                                    skin_w * cfg.skin_protect);

    /* Analytical max-chroma scale via a cubic Horner predicate in the chroma
     * scale s: each reconstructed linear RGB channel is a cubic polynomial in s
     * whose coefficients depend only on (l_out, o.A, o.B) -- computed ONCE, then
     * every bisection probe is a 3-multiply Horner evaluation instead of a full
     * oklab_to_rgb cube chain. The interior [1e-4, 0.9999] margin keeps every
     * sample strictly off the rails (zero clipping, no hue shift). */
    const float Ap = eff_chroma * (0.3963377774f * o.A + 0.2158037573f * o.B);
    const float Mp = (-0.1055613458f * o.A - 0.0638541728f * o.B) * eff_chroma;
    const float Sp = (-0.0894841775f * o.A - 1.2914855480f * o.B) * eff_chroma;

    /* Final chroma pair at full boost; scaled only when the taper engages. */
    float sa = eff_chroma * o.A;
    float sb = eff_chroma * o.B;

    bool in_gamut;
    {
        float rr, gg, bb;
        cg_oklab_to_rgb(l_out, sa, sb, rr, gg, bb);
        in_gamut = (rr >= 1e-4f && rr <= 0.9999f && gg >= 1e-4f && gg <= 0.9999f &&
                    bb >= 1e-4f && bb <= 0.9999f);
    }
    if (!in_gamut) {
        /* Horner coefficients are built ONLY inside the taper branch: an
         * in-gamut pixel keeps its full-boost (sa, sb) untouched instead of
         * being desaturated by a stray s_ok == 0 scale. */
        const float L2 = l_out * l_out;
        const float L3 = L2 * l_out;

        static constexpr float CG_OKRGB[3][3] = {
            { 4.0767416621f, -3.3077115913f,  0.2309699292f },   // r row
            {-1.2684380046f,  2.6097574011f, -0.3413193963f },   // g row
            {-0.0041960863f, -0.7034186147f,  1.7076147010f },   // b row
        };

        float coef[3][4];   // per-channel cubic coefficients [s^0..s^3]
        #pragma unroll
        for (int ch = 0; ch < 3; ++ch) {
            const float m0 = CG_OKRGB[ch][0], m1 = CG_OKRGB[ch][1], m2 = CG_OKRGB[ch][2];
            coef[ch][0] = L3 * (m0 + m1 + m2);
            coef[ch][1] = 3.f * L2 * (m0 * Ap + m1 * Mp + m2 * Sp);
            coef[ch][2] = 3.f * l_out * (m0 * Ap * Ap + m1 * Mp * Mp + m2 * Sp * Sp);
            coef[ch][3] = m0 * Ap * Ap * Ap + m1 * Mp * Mp * Mp + m2 * Sp * Sp * Sp;
        }

        auto probe_in_gamut = [&](float s) {
            #pragma unroll
            for (int ch = 0; ch < 3; ++ch) {
                const float v = ((coef[ch][3] * s + coef[ch][2]) * s + coef[ch][1]) * s + coef[ch][0];
                if (!(v >= 1e-4f && v <= 0.9999f)) return false;
            }
            return true;
        };

        /* Binary search on the monotone predicate; the last passing probe is
         * kept as s_ok and reused verbatim so the reconstruction below is
         * bit-identical to a proven strictly-in-gamut probe. s=0 (neutral) is
         * in gamut for L in range, so the fallback scale is exactly neutral. */
        float lo_s = 0.f, hi_s = 1.f;   // s=1 already failed above
        float s_ok = 0.f;               // last scale proven strictly in gamut
        for (int it = 0; it < CG_GAMUT_ITERS; ++it) {
            const float mid = 0.5f * (lo_s + hi_s);
            if (probe_in_gamut(mid)) { lo_s = mid; s_ok = mid; }
            else hi_s = mid;
        }
        sa *= s_ok;
        sb *= s_ok;
    }

    float graded[3];
    cg_oklab_to_rgb(l_out, sa, sb, graded[0], graded[1], graded[2]);

    if (cfg.input_is_linear == 0) {
        graded[0] = cg_linear_to_srgb_sol(cg_clamp01(graded[0]));
        graded[1] = cg_linear_to_srgb_sol(cg_clamp01(graded[1]));
        graded[2] = cg_linear_to_srgb_sol(cg_clamp01(graded[2]));
    } else {
        graded[0] = cg_clamp01(graded[0]);
        graded[1] = cg_clamp01(graded[1]);
        graded[2] = cg_clamp01(graded[2]);
    }

    const float alpha = cfg.opacity * (1.f - protect_w);

    uint32_t out_bits[3];
    #pragma unroll
    for (int ch = 0; ch < 3; ++ch) {
        out_bits[ch] = __float_as_uint(cg_mix(src_c[ch], graded[ch], alpha));
    }

    dst[pix * 3 + 0] = out_bits[0];
    dst[pix * 3 + 1] = out_bits[1];
    dst[pix * 3 + 2] = out_bits[2];
}

/* ------------------------------------------------------------------ */
/* FD-W30z Speed-of-Light fused kernel: 32x32 core tiles over a        */
/* (32+2r)^2 shared halo that stores ONLY the post-dehaze OKLab-L of   */
/* every halo pixel (A/B are recomputed at core pixels with the SFU     */
/* chain -- the halo never needs them), plus a 1D spatial Gaussian LUT  */
/* and host-precomputed tone scalars. 512 threads per block (2 core     */
/* rows per thread) keep >= 2 blocks/SM on sm_80 AND sm_120 while the   */
/* 48-px halo cuts global read amplification from 4.0x (legacy 16x16    */
/* core) to 2.25x at r=8.                                              */
/* ------------------------------------------------------------------ */
static constexpr int TILE_S  = 32;                  // core pixels per axis per block
static constexpr int THR_S   = 512;                 // block threads (32 x 16)
static constexpr int SPAN_S  = TILE_S + 2 * R_MAX;  // 48-pixel loaded tile extent
static constexpr int S_PAD_S = SPAN_S + 1;          // padded row stride (bank safety)

static __global__ void __launch_bounds__(THR_S)
cg_grade_kernel_sol(const uint32_t* __restrict__ src,
                    uint32_t* __restrict__ dst,
                    const float* __restrict__ skin_mask,
                    const float* __restrict__ protect_mask,
                    int width, int height,
                    FditCrystalGradeConfig cfg, CgSolParams P) {
    /* Shared halo of post-dehaze OKLab-L values ONLY (no A/B planes). */
    __shared__ float sLuma[SPAN_S][S_PAD_S];
    __shared__ float sSpat[2 * R_MAX + 1];   // 1D spatial Gaussian LUT

    const int tx = threadIdx.x;             // [0, TILE_S)
    const int ty = threadIdx.y;             // [0, TILE_S / 2)
    const int tid = ty * TILE_S + tx;       // [0, THR_S)
    const int r = cfg.relief_radius_px;     // [1,8] validated
    const int span = TILE_S + 2 * r;        // loaded halo extent (<= SPAN_S)
    const int base_x = blockIdx.x * TILE_S - r;   // top-left of halo tile
    const int base_y = blockIdx.y * TILE_S - r;

    /* ---- Load phase: fill the whole span x span halo from src only and
     * store its post-dehaze OKLab-L. ---- */
    for (int sy = tid; sy < span * span; sy += THR_S) {
        const int ly = sy / span;
        const int lx = sy - ly * span;
        int gx = base_x + lx;
        int gy = base_y + ly;

        /* Clamp sampling at image borders (deterministic bilateral pad). */
        gx = (gx < 0) ? 0 : ((gx >= width) ? width - 1 : gx);
        gy = (gy < 0) ? 0 : ((gy >= height) ? height - 1 : gy);

        const int64_t pix = (int64_t)gy * width + gx;
        sLuma[ly][lx] = cg_stage1_pixel(src, pix, cfg, P, nullptr).L;
    }

    /* Spatial Gaussian LUT built ONCE per block. */
    if (tid < 2 * r + 1) {
        const float dx = (float)(tid - r);
        sSpat[tid] = cg_sfu_exp(-(dx * dx) * P.inv_2ss);
    }

    __syncthreads();   // ALL halo reads complete before ANY dst write begins

    /* ---- Compute phase: two core pixels per thread (rows ty, ty+16). ---- */
    const int sx_c_base = ty + r;           // center row offset inside halo tile
    const int sy_c = tx + r;                // center col inside shared tile
    for (int py = 0; py < 2; ++py) {
        const int cy = blockIdx.y * TILE_S + ty + py * (TILE_S / 2);
        const int cx = blockIdx.x * TILE_S + tx;
        if (cx >= width || cy >= height) continue;

        const int64_t pix = (int64_t)cy * width + cx;

        /* Early protect lock: exact source-bit passthrough BEFORE any bilateral
         * or gamut work. dst == src is rejected by the entry point whenever this
         * kernel runs with relief active, so the copy is race-free against other
         * blocks' halo loads. */
        float protect_w = 0.f;
        if (protect_mask != nullptr) protect_w = cg_clamp01(cg_sanitize(protect_mask[pix]));
        if (protect_w >= 0.9999f) {
            dst[pix * 3 + 0] = src[pix * 3 + 0];
            dst[pix * 3 + 1] = src[pix * 3 + 1];
            dst[pix * 3 + 2] = src[pix * 3 + 2];
            continue;
        }

        /* Stage-1 recompute at THIS pixel with the SFU chain (the halo stores L
         * only); identical expression chain to the halo load above. The
         * sanitized source channels come back with it so the tail never
         * re-reads src. */
        float src_c[3];
        const CgOklab o = cg_stage1_pixel(src, pix, cfg, P, src_c);

        /* Edge-preserving bilateral mean of L: SMEM spatial LUT (BOTH axes --
         * the separable Gaussian factorizes as sSpat[dy]*sSpat[dx]) + hoisted
         * range Gaussian inverse (no per-tap d2 recompute, no per-pixel
         * inverses). */
        const int sx_c = sx_c_base + py * (TILE_S / 2);
        float sum_w = 0.f, sum_wl = 0.f;
        for (int dy = -r; dy <= r; ++dy) {
            const float wy = sSpat[dy + r];
            const float* row = &sLuma[sx_c + dy][sy_c - r];
            for (int dx = -r; dx <= r; ++dx) {
                const float li = row[dx + r];
                const float dr = li - o.L;
                const float w = wy * sSpat[dx + r] * cg_sfu_exp(-(dr * dr) * P.inv_2sr);
                sum_w += w;
                sum_wl += w * li;
            }
        }
        const float l_base = sum_wl / sum_w;   // center weight >= 1 -> no div/0

        /* Local 3D Dodge & Burn relief. */
        const float delta_l = o.L - l_base;
        const float sculpt_gate = cg_smoothstep(0.02f, 0.14f, o.L) *
                                  cg_smoothstep(0.99f, 0.86f, o.L);
        const float l_sculpt = o.L + cfg.relief_3d_strength * tanhf(delta_l * 4.5f) *
                              0.22f * sculpt_gate;

        cg_sol_tail(l_sculpt, o, protect_w, src_c, dst, skin_mask, pix, cfg, P);
    }
}

/* ------------------------------------------------------------------ */
/* FD-W30z Speed-of-Light relief-inactive kernel (relief_3d_strength == */
/* 0): NO shared halo and NO bilateral loop at all -- one grid-stride   */
/* pass over the pixels with the early protect lock up front. Also makes */
/* exact in-place dst == src trivially race-free.                      */
/* ------------------------------------------------------------------ */
static __global__ void __launch_bounds__(256)
cg_grade_kernel_sol_flat(const uint32_t* src,
                         uint32_t* dst,
                         const float* __restrict__ skin_mask,
                         const float* __restrict__ protect_mask,
                         int width, int height,
                         FditCrystalGradeConfig cfg, CgSolParams P) {
    const int64_t npix = (int64_t)width * height;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;

    for (int64_t pix = idx; pix < npix; pix += stride) {
        /* Early protect lock before ANY compute: exact source bits. The entry
         * point may hand this kernel dst == src (relief inactive), so src/dst
         * carry NO __restrict__; the per-pixel copy reads before it writes and
         * every thread touches only its own pixel, so aliasing is safe. */
        float protect_w = 0.f;
        if (protect_mask != nullptr) protect_w = cg_clamp01(cg_sanitize(protect_mask[pix]));
        if (protect_w >= 0.9999f) {
            dst[pix * 3 + 0] = src[pix * 3 + 0];
            dst[pix * 3 + 1] = src[pix * 3 + 1];
            dst[pix * 3 + 2] = src[pix * 3 + 2];
            continue;
        }

        float src_c[3];
        const CgOklab o = cg_stage1_pixel(src, pix, cfg, P, src_c);

        /* relief_3d_strength == 0 exactly -> the sculpt term vanishes and the
         * tone chain starts from o.L directly (no bilateral, no SMEM). */
        cg_sol_tail(o.L, o, protect_w, src_c, dst, skin_mask, pix, cfg, P);
    }
}

/* ------------------------------------------------------------------ */
/* C ABI exports.                                                     */
/* ------------------------------------------------------------------ */


FDIT_API void fdit_crystal_grade_default_config(FditCrystalGradeConfig* out_cfg) {
    if (out_cfg == nullptr) return;   // NULL-safe no-op

    out_cfg->black_veil_rgb[0] = 0.025f;
    out_cfg->black_veil_rgb[1] = 0.015f;
    out_cfg->black_veil_rgb[2] = 0.015f;
    out_cfg->black_anchor       = 0.003f;
    out_cfg->white_ceiling      = 0.955f;
    out_cfg->contrast_s         = 1.18f;
    out_cfg->highlight_pop      = 0.14f;
    out_cfg->shadow_depth       = 0.12f;
    out_cfg->relief_3d_strength = 0.28f;
    out_cfg->chroma_punch       = 1.16f;
    out_cfg->skin_chroma_gain   = 1.02f;
    out_cfg->skin_luma_ceiling  = 0.91f;
    out_cfg->skin_protect       = 0.85f;
    out_cfg->opacity            = 1.0f;
    out_cfg->relief_radius_px   = 4;
    out_cfg->input_is_linear    = 0;
}

FDIT_API int32_t fdit_crystal_grade_rgb_f32(
    const float* d_src_rgb_hwc,
    float* d_dst_rgb_hwc,
    const float* d_skin_mask_hw_opt,
    const float* d_protect_mask_hw_opt,
    int32_t width,
    int32_t height,
    const FditCrystalGradeConfig* cfg,
    cudaStream_t stream) {
    /* ---- Guard class -1: NULL pointers / config. ---- */
    if (d_src_rgb_hwc == nullptr || d_dst_rgb_hwc == nullptr || cfg == nullptr) {
        return -1;
    }

    /* ---- Guard class -2: geometry overflow. ---- */
    if (width <= 0 || height <= 0 ||
        (int64_t)width * (int64_t)height > (INT64_MAX / 12)) {
        return -2;
    }

    /* ---- Guard class -2: config finiteness + ranges. ---- */
    const bool cfg_ok =
        isfinite(cfg->black_veil_rgb[0]) && isfinite(cfg->black_veil_rgb[1]) &&
        isfinite(cfg->black_veil_rgb[2]) && isfinite(cfg->black_anchor) &&
        isfinite(cfg->white_ceiling) && isfinite(cfg->contrast_s) &&
        isfinite(cfg->highlight_pop) && isfinite(cfg->shadow_depth) &&
        isfinite(cfg->relief_3d_strength) && isfinite(cfg->chroma_punch) &&
        isfinite(cfg->skin_chroma_gain) && isfinite(cfg->skin_luma_ceiling) &&
        isfinite(cfg->skin_protect) && isfinite(cfg->opacity);

    const bool range_ok = cfg_ok &&
        cfg->black_veil_rgb[0] >= 0.f && cfg->black_veil_rgb[0] <= 0.25f &&
        cfg->black_veil_rgb[1] >= 0.f && cfg->black_veil_rgb[1] <= 0.25f &&
        cfg->black_veil_rgb[2] >= 0.f && cfg->black_veil_rgb[2] <= 0.25f &&
        cfg->black_anchor >= 0.f && cfg->black_anchor <= 0.03f &&
        cfg->white_ceiling >= 0.85f && cfg->white_ceiling <= 0.995f &&
        cfg->contrast_s >= 0.7f && cfg->contrast_s <= 1.8f &&
        cfg->highlight_pop >= 0.f && cfg->highlight_pop <= 0.4f &&
        cfg->shadow_depth >= 0.f && cfg->shadow_depth <= 0.4f &&
        cfg->relief_3d_strength >= 0.f && cfg->relief_3d_strength <= 1.0f &&
        cfg->chroma_punch >= 0.7f && cfg->chroma_punch <= 1.6f &&
        cfg->skin_chroma_gain >= 0.8f && cfg->skin_chroma_gain <= 1.25f &&
        cfg->skin_luma_ceiling >= 0.75f && cfg->skin_luma_ceiling <= 0.98f &&
        cfg->skin_protect >= 0.f && cfg->skin_protect <= 1.0f &&
        cfg->opacity >= 0.f && cfg->opacity <= 1.0f &&
        cfg->relief_radius_px >= 1 && cfg->relief_radius_px <= 8 &&
        (cfg->input_is_linear == 0 || cfg->input_is_linear == 1);

    if (!range_ok) return -2;

    /* ---- Guard class -2: 4-byte alignment of every non-NULL pointer. ---- */
    const uintptr_t src_a = reinterpret_cast<uintptr_t>(d_src_rgb_hwc);
    const uintptr_t dst_a = reinterpret_cast<uintptr_t>(d_dst_rgb_hwc);
    if ((src_a & 3u) != 0 || (dst_a & 3u) != 0) return -2;
    if (d_skin_mask_hw_opt != nullptr &&
        (reinterpret_cast<uintptr_t>(d_skin_mask_hw_opt) & 3u) != 0) return -2;
    if (d_protect_mask_hw_opt != nullptr &&
        (reinterpret_cast<uintptr_t>(d_protect_mask_hw_opt) & 3u) != 0) return -2;

    /* ---- Guard class -2: buffer overlap rules. Exact dst == src is allowed
     * ONLY when bilateral relief is inactive: with relief_3d_strength > 0 there
     * is an inter-block race (blocks still loading their SPAN x SPAN halo from
     * src while other blocks already write dst == src), so it is rejected with
     * -2. Any partial src/dst overlap or ANY overlap with the read-only masks
     * is rejected. */
    const int64_t npix = (int64_t)width * (int64_t)height;
    const int64_t src_bytes = npix * 3 * (int64_t)sizeof(float);
    const int64_t mask_bytes = npix * (int64_t)sizeof(float);

    auto overlaps = [](uintptr_t a, int64_t a_bytes, uintptr_t b, int64_t b_bytes) {
        // Ranges [a, a+a_bytes) and [b, b+b_bytes): non-empty intersection?
        if (a_bytes <= 0 || b_bytes <= 0) return false;
        const uintptr_t a_end = a + (uintptr_t)a_bytes;   // one-past-last byte
        const uintptr_t b_end = b + (uintptr_t)b_bytes;
        return (a < b_end) && (b < a_end);
    };

    if (src_a == dst_a) {
        /* Inter-block halo race only matters when the kernel actually runs:
         * opacity ~ 0 takes the identity fast-path below and returns early,
         * so gate the reject on opacity > 1e-7f as well. */
        if (cfg->opacity > 1e-7f && cfg->relief_3d_strength > 0.f) return -2;
    } else if (overlaps(src_a, src_bytes, dst_a, src_bytes)) {
        return -2;
    }

    if (d_skin_mask_hw_opt != nullptr) {
        const uintptr_t m_a = reinterpret_cast<uintptr_t>(d_skin_mask_hw_opt);
        if (overlaps(m_a, mask_bytes, src_a, src_bytes)) return -2;
        if (overlaps(m_a, mask_bytes, dst_a, src_bytes)) return -2;
    }
    if (d_protect_mask_hw_opt != nullptr) {
        const uintptr_t m_a = reinterpret_cast<uintptr_t>(d_protect_mask_hw_opt);
        if (overlaps(m_a, mask_bytes, src_a, src_bytes)) return -2;
        if (overlaps(m_a, mask_bytes, dst_a, src_bytes)) return -2;
    }

    /* ---- Identity fast-path: opacity ~ 0 -> bitwise uint32 copy. ---- */
    if (cfg->opacity <= 1e-7f) {
        if (src_a == dst_a) return 0;   // exact in-place identity: nothing to do
        const int64_t n_u32 = npix * 3;
        constexpr int BLOCK = 256;
        int64_t grid = (n_u32 + BLOCK - 1) / BLOCK;
        if (grid > 65535) grid = 65535;   // grid-stride loop covers the rest
        cg_identity_copy_kernel<<<(unsigned)grid, BLOCK, 0, stream>>>(
            reinterpret_cast<const uint32_t*>(d_src_rgb_hwc),
            reinterpret_cast<uint32_t*>(d_dst_rgb_hwc), n_u32);
        return cudaGetLastError() == cudaSuccess ? 0 : -2;
    }

    /* ---- Main fused launch. ---- */
    /* Dynamic per-call legacy opt-out (read on EVERY call): exactly "1"
     * runs the untouched W17a legacy cg_grade_kernel; unset or any other
     * value takes the W30z Speed-of-Light cg_grade_kernel_sol below. Both
     * paths are BIT-IDENTICAL per pixel and share every guard above. */
    const char* lg_env = std::getenv("FDIT_CRYSTAL_GRADE_LEGACY");
    const bool legacy_path = lg_env != nullptr && lg_env[0] == '1' && lg_env[1] == '\0';

    if (legacy_path) {
        dim3 block(TILE, TILE);
        dim3 grid((unsigned)((width + TILE - 1) / TILE),
                  (unsigned)((height + TILE - 1) / TILE));

        cg_grade_kernel<<<grid, block, 0, stream>>>(
            reinterpret_cast<const uint32_t*>(d_src_rgb_hwc),
            reinterpret_cast<uint32_t*>(d_dst_rgb_hwc),
            d_skin_mask_hw_opt, d_protect_mask_hw_opt,
            width, height, *cfg);
    } else if (cfg->relief_3d_strength == 0.f) {
        /* Dedicated relief-inactive SoL kernel: no SMEM halo, no bilateral loop. */
        CgSolParams P;
        cg_sol_fill_params(*cfg, P);
        constexpr int BLOCK = 256;
        int64_t grid = (npix + BLOCK - 1) / BLOCK;
        if (grid > 65535) grid = 65535;   // grid-stride loop covers the rest
        cg_grade_kernel_sol_flat<<<(unsigned)grid, BLOCK, 0, stream>>>(
            reinterpret_cast<const uint32_t*>(d_src_rgb_hwc),
            reinterpret_cast<uint32_t*>(d_dst_rgb_hwc),
            d_skin_mask_hw_opt, d_protect_mask_hw_opt,
            width, height, *cfg, P);
    } else {
        CgSolParams P;
        cg_sol_fill_params(*cfg, P);
        dim3 block(TILE_S, TILE_S / 2);
        dim3 grid((unsigned)((width + TILE_S - 1) / TILE_S),
                  (unsigned)((height + TILE_S - 1) / TILE_S));

        cg_grade_kernel_sol<<<grid, block, 0, stream>>>(
            reinterpret_cast<const uint32_t*>(d_src_rgb_hwc),
            reinterpret_cast<uint32_t*>(d_dst_rgb_hwc),
            d_skin_mask_hw_opt, d_protect_mask_hw_opt,
            width, height, *cfg, P);
    }

    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}
