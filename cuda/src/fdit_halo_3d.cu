/*
 * Ferrite-DiT Wave FD-W16a — Pure-CUDA Fused Physical 3D-Occluded Smooth Optical
 * Angel-Halo Renderer (mirrors 3P halo_3d.py:799). Single fused ROI kernel plus a
 * bitwise grid-stride copy kernel for the out-of-place path. Zero hidden cudaMalloc,
 * zero workspace, CUDA-Graph capture safe (kernel launches only). All device-side math
 * is register-only (no local arrays anywhere -> 0 B stack / 0 B spill on sm_80 & sm_120).
 *
 * Error codes (house style): NULL required pointer -> -1; bad dims/flag/cfg/overlap/
 * misalignment -> -2. Exact in-place dst == src aliasing is allowed; every other overlap
 * (including against the 1-channel depth/occ buffers) is rejected.
 */

#include "fdit_halo_3d.h"

#include <cmath>
#include <cstdint>
#include <mutex>

/* ================================================================== */
/* Host helpers.                                                       */
/* ================================================================== */

static inline bool halo_ptr_aligned4(const void* p) {
    return ((uintptr_t)p & (uintptr_t)3u) == 0u;
}

static inline uintptr_t halo_range_end(uintptr_t base, size_t n) {
    uintptr_t e = base + n;
    if (e < base) e = ~(uintptr_t)0;   /* saturate on wrap: wrap-free ranges */
    return e;
}

static inline bool halo_overlap(const void* pa, size_t na, const void* pb, size_t nb) {
    const uintptr_t a = (uintptr_t)pa, b = (uintptr_t)pb;
    return a < halo_range_end(b, nb) && b < halo_range_end(a, na);
}

static inline unsigned halo_grid(int64_t n) {
    int64_t g = (n + 255) / 256;
    return g < 4096 ? (unsigned)g : 4096u;         /* grid <= 4096 per house contract */
}

#define HALO_PI_F        3.14159265f
#define HALO_HALF_PI_F   1.57079637f
#define HALO_TWO_PI_F    6.2831853f

/* Device-facing kernel parameters: every cfg-derived scalar precomputed once on the host so the
 * per-pixel kernel stays lean. POD by-value kernel argument (param space, never local memory). */
typedef struct Halo3DKParams {
    float cx, cy;             /* halo center */
    double cos_t, sin_t;      /* cos/sin of tilt_deg in radians (DOUBLE: the quadrant-unfold branch
                                 decision must be bit-reproducible against an independent FP64
                                 reference -- float rounding near the b == 0 axis strip would flip
                                 sin(theta) sign there and break parity at O(1)) */
    float rx, ry;             /* semi-axes */
    float A;                  /* rx*rx - ry*ry */
    float core_sigma;         /* base core sigma */
    float inner_sigma;        /* inner_sigma_mult * core_sigma */
    float outer_sigma;        /* outer_sigma_mult * core_sigma */
    float r_in_b, r_out_b;    /* bounce taper band (min/max of inner/outer sigma, center-radial distance space) */
    float core_r, core_g, core_b;
    float inner_r, inner_g, inner_b;
    float outer_r, outer_g, outer_b;
    float bounce_r, bounce_g, bounce_b;
    float inner_w, outer_w;   /* layer weights (core weight fixed at 1) */
    float front_ratio, back_ratio;
    float bounce_strength;
    float intensity;          /* overall emission scale */
    float k_eff;              /* clamp(hdr_knee, 1e-3, 0.9) */
    float wrap_cap;           /* min(light_wrap, 0.08f) */
    float depth_margin;       /* raw margin */
    float soft;               /* max(0.5f*depth_margin, 1e-4f) */
    float halo_depth_tilt;
    float head_depth;
    int32_t has_head_depth;
    int32_t input_is_linear;
} Halo3DKParams;

/* ================================================================== */
/* Device helpers (register-only).                                     */
/* ================================================================== */

static __device__ __forceinline__ float halo_fin(float v) {
    return isfinite(v) ? v : 0.0f;                 /* sanitize non-finite to 0.0f */
}

static __device__ __forceinline__ float halo_clamp01(float v) {
    return fminf(fmaxf(v, 0.0f), 1.0f);
}

static __device__ __forceinline__ float halo_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

/* smoothstep(x, lo, hi) with a span guard so rb_hi == rb_lo never divides by zero. */
static __device__ __forceinline__ float halo_smoothstep(float x, float lo, float hi) {
    const float span = fmaxf(hi - lo, 1e-6f);
    float t = (x - lo) / span;
    t = halo_clamp01(t);
    return t * t * (3.0f - 2.0f * t);
}

/* IEC 61966-2-1 sRGB decode (EOTF): sRGB [0,1] -> scene-linear. Negatives clamp to 0. */
static __device__ __forceinline__ float halo_srgb_to_linear(float c) {
    c = fmaxf(c, 0.0f);
    if (c <= 0.04045f) return c / 12.92f;
    return powf((c + 0.055f) / 1.055f, 2.4f);
}

/* IEC 61966-2-1 sRGB encode (inverse EOTF): scene-linear -> sRGB [0,1]. */
static __device__ __forceinline__ float halo_linear_to_srgb(float l) {
    l = fmaxf(l, 0.0f);
    const float s = (l <= 0.0031308f) ? (12.92f * l)
                                      : (1.055f * powf(l, 1.0f / 2.4f) - 0.055f);
    return halo_clamp01(s);
}

/* Squared distance from the folded Q1 point (px,py) to the ellipse curve point E(t). */
static __device__ __forceinline__ float halo_g2(float t, float px, float py, float rx, float ry) {
    float st, ct;
    sincosf(t, &st, &ct);
    const float dx = rx * ct - px;
    const float dy = ry * st - py;
    return dx * dx + dy * dy;
}

/* f(t) = (A/2)*sin(2t) - rx*px*sin(t) + ry*py*cos(t) == -g'(t)/2 with A = rx^2 - ry^2. */
static __device__ __forceinline__ void halo_f_fpp(float t, float px, float py, float rx, float ry,
                                                  float A, float& f, float& fp, float& fpp) {
    float st, ct;
    sincosf(t, &st, &ct);
    const float s2 = 2.0f * st * ct;          /* sin(2t) */
    const float c2 = ct * ct - st * st;       /* cos(2t) */
    f   = 0.5f * A * s2 - rx * px * st + ry * py * ct;
    fp  = A * c2 - rx * px * ct - ry * py * st;
    fpp = -2.0f * A * s2 + rx * px * st - ry * py * ct;
}

/* One clamped Halley step on f; |dt| capped at pi/4 per the contract. Returns false when the
 * step is degenerate (denominator ~ 0 or no progress possible). */
static __device__ __forceinline__ bool halo_halley_step(float& t, float px, float py, float rx,
                                                        float ry, float A) {
    float f, fp, fpp;
    halo_f_fpp(t, px, py, rx, ry, A, f, fp, fpp);
    const float denom = 2.0f * fp * fp - f * fpp;
    if (!(fabsf(denom) > 1e-30f)) return false;
    float dt = -(2.0f * f * fp) / denom;
    if (!(dt == dt)) return false;            /* NaN guard */
    const float cap = HALO_PI_F * 0.25f;
    if (dt > cap) dt = cap;
    if (dt < -cap) dt = -cap;
    t += dt;
    return true;
}

/* Exact tilted-ellipse SDF in folded Q1 space: returns the on-curve parameter theta_q1 in
 * [0, pi/2] via analytic seed + 4 clamped Halley steps + 17-anchor certificate + register-only
 * fallback that scans ALL 8 sign-change intervals of f over [0, pi/2] (bisect + Halley polish).
 * All lengths are normalized by 1/max(rx,ry) into unit-ellipse space for conditioning on extreme-
 * aspect ellipses; theta is scale-invariant while squared distances are rescaled back by
 * max(rx,ry)^2 before being written through d2o. */
static __device__ __forceinline__ float halo_curve_angle_q1(float px, float py, float rx, float ry,
                                                            float A, float& d2o) {
    /* Unit-space normalization: divide every length by max(rx,ry) (cfg validation guarantees > 0). */
    const float m   = fmaxf(rx, ry);
    const float inv = 1.0f / m;
    px *= inv; py *= inv; rx *= inv; ry *= inv; A *= inv * inv;
    const float m2 = m * m;                                  /* unit -> pixel distance rescale */

    /* Exact (0,0) guard: nearest curve point is a minor-axis end. */
    if (px == 0.0f && py == 0.0f) {
        const float tq = (rx >= ry) ? HALO_HALF_PI_F : 0.0f;
        d2o = halo_g2(tq, px, py, rx, ry) * m2;
        return tq;
    }

    /* Analytic seed then up to 8 clamped Halley steps on f(t) = 0: clamp t into [0, pi/2] after
     * every step and stop as soon as a step makes no progress (|dt| < 1e-6). */
    float t = atan2f(rx * py, ry * px);
    bool converged = false;
    for (int i = 0; i < 8; ++i) {
        const float t_prev = t;
        if (!halo_halley_step(t, px, py, rx, ry, A)) break;   /* degenerate step: stop */
        if (t < 0.0f) t = 0.0f;                               /* clamp per step: never wrap */
        if (t > HALO_HALF_PI_F) t = HALO_HALF_PI_F;
        if (fabsf(t - t_prev) < 1e-6f) { converged = true; break; }
    }
    const float d2c = halo_g2(t, px, py, rx, ry);

    /* 17-anchor Q1 on-curve certificate: anchors at i*(pi/2)/16 for i = 0..16 (scalar loop).
     * Accept only candidates that beat the anchor minimum by the documented margin (compared in
     * pixel space so the epsilon keeps its pre-normalization meaning); anything else triggers the
     * register-only repair path. */
    bool accept = converged;                                 /* P0: a non-converged Halley run is never accepted */
    {
        const float step = HALO_HALF_PI_F / 16.0f;
        float amin = halo_g2(0.0f, px, py, rx, ry);
        for (int i = 1; i <= 16; ++i) {
            const float v = halo_g2(i * step, px, py, rx, ry);
            if (v < amin) amin = v;
        }
        if (d2c * m2 > (amin * 1.0001f) * m2 + 1e-6f) accept = false;   /* off-curve / saddle root -> repair */
    }

    if (accept) {
        d2o = d2c * m2;
        return t;
    }

    /* Fallback: register-only scan of ALL 8 equal intervals of [0, pi/2] for sign changes of f;
     * bisect every bracketing interval (no arrays), polish each root with 4 clamped Halley steps
     * and keep the candidate with the smallest squared distance. The endpoints t=0 / t=pi/2 seed
     * the running best so a degenerate no-sign-change case still returns the boundary minimum.
     * Scanning every interval (instead of bracketing one grid minimum) keeps basin coverage on
     * extreme-aspect ellipses where a coarse scan can miss the global nearest-curve basin. */
    const float gs = HALO_HALF_PI_F / 8.0f;                 /* interval width pi/16 */
    float bestv = halo_g2(0.0f, px, py, rx, ry);
    float bt    = 0.0f;
    const float vend = halo_g2(HALO_HALF_PI_F, px, py, rx, ry);
    if (vend < bestv) { bestv = vend; bt = HALO_HALF_PI_F; }

    for (int j = 0; j < 8; ++j) {
        const float lo = j * gs, hi = lo + gs;
        float flo, flp_a, flp_b, fhi, fhp_a, fhp_b;
        halo_f_fpp(lo, px, py, rx, ry, A, flo, flp_a, flp_b);
        halo_f_fpp(hi, px, py, rx, ry, A, fhi, fhp_a, fhp_b);

        float r = -1.0f;                                    /* -1: no root found in this interval */
        if (flo == 0.0f)      r = lo;
        else if (fhi == 0.0f) r = hi;
        else if ((flo > 0.0f && fhi < 0.0f) || (flo < 0.0f && fhi > 0.0f)) {
            float a = lo, b = hi, fa = flo;
            for (int k = 0; k < 12; ++k) {                  /* bisection: pi/16 -> ~4e-6 rad */
                const float mm = 0.5f * (a + b);
                float fm, mtp_a, mtp_b;
                halo_f_fpp(mm, px, py, rx, ry, A, fm, mtp_a, mtp_b);
                if ((fa > 0.0f && fm < 0.0f) || (fa < 0.0f && fm > 0.0f)) { b = mm; }
                else { a = mm; fa = fm; }
            }
            r = 0.5f * (a + b);
        }
        if (r < 0.0f) continue;

        /* 4-step Halley polish from the bracketed root; trust the bracket when the polish drifts
         * outside it or fails to improve the distance (pre-polish safety net). */
        float tp = r;
        for (int i = 0; i < 4; ++i) {
            if (!halo_halley_step(tp, px, py, rx, ry, A)) break;
        }
        const float vr = halo_g2(r, px, py, rx, ry);
        float tcand = r, vcand = vr;
        if (tp >= lo - 1e-4f && tp <= hi + 1e-4f) {
            const float vp = halo_g2(tp, px, py, rx, ry);
            if (!(vp > vr)) { tcand = tp; vcand = vp; }
        }
        if (vcand < bestv) { bestv = vcand; bt = tcand; }
    }

    d2o = bestv * m2;
    return bt;
}

/* ================================================================== */
/* Kernels (file-scope static __global__, outside any anonymous namespace). */
/* ================================================================== */

/* Bitwise grid-stride copy: guarantees 0-ULP bit-exact src -> dst for every pixel outside the ROI. */
static __global__ void halo3d_copy_kernel(const uint32_t* __restrict__ src_u32,
                                          uint32_t* __restrict__ dst_u32, int64_t n_u32) {
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n_u32; i += stride) {
        dst_u32[i] = src_u32[i];
    }
}

/* ROI-only fused halo kernel: one thread per ROI pixel via a grid-stride loop over rw*rh pixels. */
static __global__ void halo3d_roi_kernel(const float* __restrict__ src, float* __restrict__ dst,
                                         const float* __restrict__ depth_opt,
                                         const float* __restrict__ occ_opt, Halo3DKParams P,
                                         int W, int x0, int y0, int rw, int rh) {
    const int64_t n_roi = (int64_t)rw * rh;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;

    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < n_roi; idx += stride) {
        const int ix = (int)(idx % rw);
        const int iy = (int)(idx / rw);
        const int gx = x0 + ix;
        const int gy = y0 + iy;
        const int64_t base = ((int64_t)gy * W + gx) * 3;
        const int64_t di   = (int64_t)gy * W + gx;

        /* --- source RGB: sanitize non-finite to 0.0f, decode sRGB when needed --- */
        float br = halo_fin(src[base + 0]);
        float bg = halo_fin(src[base + 1]);
        float bb = halo_fin(src[base + 2]);
        if (!P.input_is_linear) {
            br = halo_srgb_to_linear(br);
            bg = halo_srgb_to_linear(bg);
            bb = halo_srgb_to_linear(bb);
        }

        /* --- geometry: ellipse-aligned coords, Q1 fold, SDF angle theta.
           The exact float deltas are promoted to double for the rotation so the quadrant branch
           decision below is bit-reproducible against an FP64 reference using the same expression
           order and the same double trig constants carried in P. The SDF itself stays float. --- */
        const float dxf = (float)gx - P.cx;
        const float dyf = (float)gy - P.cy;
        const double ad = (double)dxf * P.cos_t + (double)dyf * P.sin_t;   /* rotate by -tilt */
        const double bd = -(double)dxf * P.sin_t + (double)dyf * P.cos_t;
        const float pa = fabsf((float)ad), pb = fabsf((float)bd);

        float d2c;
        const float tq = halo_curve_angle_q1(pa, pb, P.rx, P.ry, P.A, d2c);

        /* Quadrant unfold of theta from the signs of (a,b) -- evaluated on the double coords so
         * both implementations make identical branch decisions at every pixel. */
        float th;
        if (ad >= 0.0 && bd >= 0.0)      th = tq;
        else if (ad < 0.0 && bd >= 0.0)  th = HALO_PI_F - tq;
        else if (ad < 0.0 && bd < 0.0)   th = HALO_PI_F + tq;
        else                             th = HALO_TWO_PI_F - tq;

        const float st = sinf(th);

        /* --- thickness modulation --- */
        const float m = P.back_ratio + (P.front_ratio - P.back_ratio) * halo_sigmoid(-2.0f * st);

        /* --- visibility: depth occlusion + occluder map + light wrap --- */
        float vis_d = 1.0f;
        if (depth_opt && P.has_head_depth) {
            const float draw = depth_opt[di];
            const bool dfok = isfinite(draw);
            const float dm = dfok ? draw : 0.0f;
            const float z_halo = P.head_depth + P.halo_depth_tilt * st;
            vis_d = dfok ? halo_sigmoid((dm - (z_halo - P.depth_margin)) / P.soft) : 1.0f;
        }
        float vis_o = 1.0f;
        if (occ_opt) vis_o = 1.0f - halo_clamp01(halo_fin(occ_opt[di]));
        const float vis = fminf(vis_d, vis_o);
        const float veil = halo_clamp01(vis + P.wrap_cap * (1.0f - vis));

        /* --- emission: 3 concentric Gaussian layers + inverse-square bounce spill.
           3P parity: core/inner/bounce scale with the raw visibility vis; ONLY the outer layer
           uses the wrapped veil. --- */
        const float dc2 = d2c;                            /* dc^2 already available */
        const float iv_v = P.intensity * vis;             /* core + inner + bounce */
        const float iv_o = P.intensity * veil;            /* outer layer only */

        const float sig_c = P.core_sigma * m;
        const float sig_i = P.inner_sigma * m;
        const float sig_o = P.outer_sigma * m;
        const float Lc = expf(-dc2 / (2.0f * sig_c * sig_c));
        const float Li = expf(-dc2 / (2.0f * sig_i * sig_i));
        const float Lo = expf(-dc2 / (2.0f * sig_o * sig_o));

        /* Bounce spill: inverse-square on the normalized elliptical radius squared
         * rho2 = (u/rx)^2 + (v/ry)^2 with (u,v) the ellipse-aligned offsets, tapered over the
         * [r_in_b, r_out_b] band of CENTER-RADIAL distances hypot(dxf,dyf) (span-guarded
         * smoothstep). Degenerate bands (r_out_b <= r_in_b + 1) get taper == 1 exactly. */
        const float uf   = (float)ad, vf = (float)bd;
        const float rho2 = (uf * uf) / (P.rx * P.rx) + (vf * vf) / (P.ry * P.ry);
        const float rc   = hypotf(dxf, dyf);               /* center radial distance */
        float taper;
        if (P.r_out_b <= P.r_in_b + 1.0f) {
            taper = 1.0f;                                  /* degenerate band: no attenuation */
        } else {
            taper = 1.0f - halo_smoothstep(rc, P.r_in_b, P.r_out_b);
        }
        const float sp   = (1.0f / (1.0f + rho2)) * taper;

        const float er = iv_v * (Lc * P.core_r + Li * P.inner_w * P.inner_r + sp * P.bounce_strength * P.bounce_r)
                       + iv_o * (Lo * P.outer_w * P.outer_r);
        const float eg = iv_v * (Lc * P.core_g + Li * P.inner_w * P.inner_g + sp * P.bounce_strength * P.bounce_g)
                       + iv_o * (Lo * P.outer_w * P.outer_g);
        const float eb = iv_v * (Lc * P.core_b + Li * P.inner_w * P.inner_b + sp * P.bounce_strength * P.bounce_b)
                       + iv_o * (Lo * P.outer_w * P.outer_b);

        /* --- scene-linear composite + gated C1 exponential soft shoulder (3P parity:
           y = k_eff + span*(1 - exp(-(x-k_eff)/span)), span = cap - k_eff > 0 since k_eff <= 0.9) --- */
        const float k_eff = P.k_eff, cap = 0.995f;
        const bool emis_any = (er != 0.0f || eg != 0.0f || eb != 0.0f);

        float cr = br + er, cg = bg + eg, cb = bb + eb;
        if (emis_any) {
            const float span = cap - k_eff;
            /* Saturation guard: fl(k+span) can round to exactly cap_f >= decimal(0.995); pull any
             * such result strictly below cap so the shoulder asymptote stays sub-white in float. */
            if (cr > k_eff) { cr = k_eff + span * (1.0f - expf(-(cr - k_eff) / span)); if (!(cr < cap)) cr = cap - 1e-7f; }
            if (cg > k_eff) { cg = k_eff + span * (1.0f - expf(-(cg - k_eff) / span)); if (!(cg < cap)) cg = cap - 1e-7f; }
            if (cb > k_eff) { cb = k_eff + span * (1.0f - expf(-(cb - k_eff) / span)); if (!(cb < cap)) cb = cap - 1e-7f; }
        }

        /* --- encode sRGB when the input was sRGB, final clamp to [0,1] --- */
        if (!P.input_is_linear) {
            cr = halo_linear_to_srgb(cr);
            cg = halo_linear_to_srgb(cg);
            cb = halo_linear_to_srgb(cb);
        } else {
            cr = halo_clamp01(cr);
            cg = halo_clamp01(cg);
            cb = halo_clamp01(cb);
        }

        dst[base + 0] = cr;
        dst[base + 1] = cg;
        dst[base + 2] = cb;
    }
}

/* ================================================================== */
/* Public API.                                                         */
/* ================================================================== */

FDIT_API void fdit_halo_3d_default_config(FditHalo3DConfig* out_cfg) {
    if (!out_cfg) return;                                /* NULL-safe no-op */
    out_cfg->cx = 0.0f;                                  /* caller sets the center */
    out_cfg->cy = 0.0f;
    out_cfg->rx = 120.0f;
    out_cfg->ry = 35.0f;
    out_cfg->tilt_deg = 0.0f;
    out_cfg->core_sigma = 6.0f;
    out_cfg->core_rgb[0] = 1.0f;   out_cfg->core_rgb[1] = 0.96f;  out_cfg->core_rgb[2] = 0.86f;
    out_cfg->inner_rgb[0] = 1.0f;  out_cfg->inner_rgb[1] = 0.84f; out_cfg->inner_rgb[2] = 0.56f;
    out_cfg->outer_rgb[0] = 1.0f;  out_cfg->outer_rgb[1] = 0.78f; out_cfg->outer_rgb[2] = 0.45f;
    out_cfg->inner_sigma_mult = 3.2f;
    out_cfg->outer_sigma_mult = 10.0f;
    out_cfg->inner_weight = 0.55f;
    out_cfg->outer_weight = 0.14f;
    out_cfg->thickness_front_ratio = 1.08f;
    out_cfg->thickness_back_ratio = 0.92f;
    out_cfg->bounce_strength = 0.08f;
    out_cfg->bounce_rgb[0] = 1.0f; out_cfg->bounce_rgb[1] = 0.92f; out_cfg->bounce_rgb[2] = 0.74f;
    out_cfg->intensity = 0.55f;
    out_cfg->hdr_knee = 1.6f;
    out_cfg->light_wrap = 0.08f;
    out_cfg->depth_margin = 0.2f;
    out_cfg->halo_depth_tilt = 0.8f;
    out_cfg->head_depth = 0.0f;
    out_cfg->has_head_depth = 0;
    out_cfg->input_is_linear = 0;
}

static bool halo_cfg_valid(const FditHalo3DConfig* c) {
    /* Every float field must be finite... */
    const float floats[] = {
        c->cx, c->cy, c->rx, c->ry, c->tilt_deg, c->core_sigma,
        c->core_rgb[0], c->core_rgb[1], c->core_rgb[2],
        c->inner_rgb[0], c->inner_rgb[1], c->inner_rgb[2],
        c->outer_rgb[0], c->outer_rgb[1], c->outer_rgb[2],
        c->inner_sigma_mult, c->outer_sigma_mult, c->inner_weight, c->outer_weight,
        c->thickness_front_ratio, c->thickness_back_ratio, c->bounce_strength,
        c->bounce_rgb[0], c->bounce_rgb[1], c->bounce_rgb[2],
        c->intensity, c->hdr_knee, c->light_wrap, c->depth_margin,
        c->halo_depth_tilt, c->head_depth
    };
    for (int i = 0; i < 31; ++i) {
        if (!std::isfinite(floats[i])) return false;
    }
    /* ...and every documented range must hold (fail-closed). */
    if (c->rx <= 0.0f || c->ry <= 0.0f || c->core_sigma <= 0.0f) return false;
    if (c->intensity < 0.0f) return false;
    if (c->thickness_front_ratio <= 0.0f || c->thickness_back_ratio <= 0.0f) return false;
    if (c->inner_sigma_mult <= 0.0f || c->outer_sigma_mult <= 0.0f) return false;
    if (c->inner_weight < 0.0f || c->outer_weight < 0.0f) return false;
    if (c->bounce_strength < 0.0f) return false;
    if (c->depth_margin < 0.0f) return false;
    if (c->light_wrap < 0.0f || c->light_wrap > 1.0f) return false;
    if (c->has_head_depth != 0 && c->has_head_depth != 1) return false;
    if (c->input_is_linear != 0 && c->input_is_linear != 1) return false;
    return true;
}

FDIT_API int32_t fdit_halo_3d_render_rgb_f32(const float* d_src_rgb_hwc, float* d_dst_rgb_hwc,
                                             const float* d_depth_hw_opt, const float* d_occ_feathered_hw_opt,
                                             int32_t width, int32_t height,
                                             const FditHalo3DConfig* cfg, cudaStream_t stream) {
    /* ---- NULL required pointers -> -1 ---- */
    if (!d_src_rgb_hwc || !d_dst_rgb_hwc || !cfg) return -1;

    /* ---- dims: positive and overflow-safe layout ---- */
    if (width <= 0 || height <= 0) return -2;
    const int64_t W64 = width, H64 = height;
    if (W64 * H64 > ((int64_t)1 << 33)) return -2;       /* guard int64 byte math below */

    /* ---- config validation ---- */
    if (!halo_cfg_valid(cfg)) return -2;

    /* ---- 4-byte alignment of every buffer ---- */
    if (!halo_ptr_aligned4(d_src_rgb_hwc) || !halo_ptr_aligned4(d_dst_rgb_hwc)) return -2;
    if (d_depth_hw_opt && !halo_ptr_aligned4(d_depth_hw_opt)) return -2;
    if (d_occ_feathered_hw_opt && !halo_ptr_aligned4(d_occ_feathered_hw_opt)) return -2;

    /* ---- strict overlap guard: exact dst == src allowed only when sizes match (they do by
           construction); every other overlap or cross-size alias is rejected, including any
           overlap with the 1-channel depth/occ buffers. ---- */
    const size_t sz_rgb = (size_t)(W64 * H64 * 3) * sizeof(float);
    const size_t sz_hw  = (size_t)(W64 * H64) * sizeof(float);
    struct BufRef { const void* p; size_t n; bool rgb; };
    BufRef bufs[4];
    int nb = 0;
    bufs[nb++] = { d_src_rgb_hwc, sz_rgb, true };
    bufs[nb++] = { d_dst_rgb_hwc, sz_rgb, true };
    if (d_depth_hw_opt)      bufs[nb++] = { d_depth_hw_opt, sz_hw, false };
    if (d_occ_feathered_hw_opt) bufs[nb++] = { d_occ_feathered_hw_opt, sz_hw, false };
    for (int i = 0; i < nb; ++i) {
        for (int j = i + 1; j < nb; ++j) {
            if (!halo_overlap(bufs[i].p, bufs[i].n, bufs[j].p, bufs[j].n)) continue;
            const bool exact_src_dst = ((bufs[i].p == bufs[j].p) && bufs[i].rgb && bufs[j].rgb
                                        && bufs[i].n == bufs[j].n);
            if (!exact_src_dst) return -2;               /* partial overlap / cross-size alias */
        }
    }

    /* ---- derived kernel parameters (host-side, once per call) ---- */
    Halo3DKParams P;
    const double tilt_rad = (double)cfg->tilt_deg * (3.14159265358979323846 / 180.0);
    P.cos_t = std::cos(tilt_rad);
    P.sin_t = std::sin(tilt_rad);
    P.cx = cfg->cx;
    P.cy = cfg->cy;
    P.rx = cfg->rx;
    P.ry = cfg->ry;
    P.A  = cfg->rx * cfg->rx - cfg->ry * cfg->ry;
    P.core_sigma  = cfg->core_sigma;
    P.inner_sigma = cfg->inner_sigma_mult * cfg->core_sigma;
    P.outer_sigma = cfg->outer_sigma_mult * cfg->core_sigma;
    P.r_in_b  = fminf(P.inner_sigma, P.outer_sigma);
    P.r_out_b = fmaxf(P.inner_sigma, P.outer_sigma);
    P.core_r = cfg->core_rgb[0];  P.core_g = cfg->core_rgb[1];  P.core_b = cfg->core_rgb[2];
    P.inner_r = cfg->inner_rgb[0]; P.inner_g = cfg->inner_rgb[1]; P.inner_b = cfg->inner_rgb[2];
    P.outer_r = cfg->outer_rgb[0]; P.outer_g = cfg->outer_rgb[1]; P.outer_b = cfg->outer_rgb[2];
    P.bounce_r = cfg->bounce_rgb[0]; P.bounce_g = cfg->bounce_rgb[1]; P.bounce_b = cfg->bounce_rgb[2];
    P.inner_w = cfg->inner_weight;
    P.outer_w = cfg->outer_weight;
    P.front_ratio = cfg->thickness_front_ratio;
    P.back_ratio  = cfg->thickness_back_ratio;
    P.bounce_strength = cfg->bounce_strength;
    P.intensity = cfg->intensity;
    P.k_eff     = fminf(fmaxf(cfg->hdr_knee, 1e-3f), 0.9f);
    P.wrap_cap  = fminf(cfg->light_wrap, 0.08f);
    P.depth_margin = cfg->depth_margin;
    P.soft      = fmaxf(0.5f * cfg->depth_margin, 1e-4f);
    P.halo_depth_tilt = cfg->halo_depth_tilt;
    P.head_depth      = cfg->head_depth;
    P.has_head_depth   = cfg->has_head_depth;
    P.input_is_linear  = cfg->input_is_linear;

    /* ---- tight ROI: half = max(rx,ry) + 4*outer_sigma, clamped to the image. Center and half
       are clamped to +/-1e15 before the int64 casts so extreme (but finite) cfg values can never
       produce an out-of-range floating-to-integer conversion. ---- */
    const double outer_sigma_d = (double)P.outer_sigma;
    double half_d = (double)fmaxf(cfg->rx, cfg->ry) + 4.0 * outer_sigma_d;
    half_d = fmin(fmax(half_d, 0.0), 1e15);
    const double cxd = fmin(fmax((double)cfg->cx, -1e15), 1e15);
    const double cyd = fmin(fmax((double)cfg->cy, -1e15), 1e15);
    int64_t x0l = (int64_t)floor(cxd - half_d); if (x0l < 0) x0l = 0; if (x0l > W64) x0l = W64;
    int64_t x1l = (int64_t)ceil(cxd + half_d) + 1; if (x1l < x0l) x1l = x0l; if (x1l > W64) x1l = W64;
    int64_t y0l = (int64_t)floor(cyd - half_d); if (y0l < 0) y0l = 0; if (y0l > H64) y0l = H64;
    int64_t y1l = (int64_t)ceil(cyd + half_d) + 1; if (y1l < y0l) y1l = y0l; if (y1l > H64) y1l = H64;

    const bool roi_empty = (x1l <= x0l) || (y1l <= y0l);
    const bool in_place  = (d_src_rgb_hwc == d_dst_rgb_hwc);

    /* ---- bit-exact identity contract ---- */
    if (cfg->intensity == 0.0f || roi_empty) {
        if (in_place) return 0;                          /* touch zero pixels, period */
        /* Out-of-place: still deliver a bitwise src -> dst copy so every pixel outside the
         * (empty) processed region is 0-ULP bit-exact. No halo kernel runs. */
        const int64_t n_u32 = W64 * H64 * 3;
        halo3d_copy_kernel<<<halo_grid(n_u32), 256, 0, stream>>>(
            reinterpret_cast<const uint32_t*>(d_src_rgb_hwc),
            reinterpret_cast<uint32_t*>(d_dst_rgb_hwc), n_u32);
        return 0;
    }

    /* ---- out-of-place: bitwise grid-stride copy first (never cudaMemset / host sync: stays
           100% CUDA-Graph capture safe), then the ROI-only fused halo kernel. ---- */
    if (!in_place) {
        const int64_t n_u32 = W64 * H64 * 3;
        halo3d_copy_kernel<<<halo_grid(n_u32), 256, 0, stream>>>(
            reinterpret_cast<const uint32_t*>(d_src_rgb_hwc),
            reinterpret_cast<uint32_t*>(d_dst_rgb_hwc), n_u32);
    }

    const int rw = (int)(x1l - x0l);
    const int rh = (int)(y1l - y0l);
    const int64_t n_roi = (int64_t)rw * rh;
    halo3d_roi_kernel<<<halo_grid(n_roi), 256, 0, stream>>>(
        d_src_rgb_hwc, d_dst_rgb_hwc, d_depth_hw_opt, d_occ_feathered_hw_opt, P,
        width, (int)x0l, (int)y0l, rw, rh);

    return 0;
}

/* ================================================================== */
/* Wave FD-W19h -- Cranial-axis crown raycast + geometry solver.       */
/* ================================================================== */

/* One thread per ray lane (blockDim.x == 5): marches from P_origin along unit up-axis u at a fixed
 * perpendicular offset {-1,-0.5,0,+0.5,+1}*span_px, stepping t in 1 px increments up to t_max_px.
 * Reports the first t whose alpha drops below alpha_thresh for 3 CONSECUTIVE samples (first sample
 * of the triplet), so an overhead raised arm separated by a background gap can never hijack the
 * crown. Out-of-bounds / non-finite samples count as background (alpha 0). Register-only scalar
 * loop -> STACK:0 LOCAL:0 on sm_80 & sm_120. File-scope static __global__, outside any anon ns. */
static __global__ void k_halo_cranial_raycast(const float* __restrict__ alpha_hw, int W, int H,
                                              float ox, float oy, float ux, float uy,
                                              float vx, float vy, float span_px, float t_max_px,
                                              float alpha_thresh, float* __restrict__ out5) {
    const int lane = threadIdx.x;                                  /* 0..4 */
    const float off = ((float)lane - 2.0f) * 0.5f * span_px;       /* {-1,-0.5,0,+0.5,+1} * span_px */
    const float sx = ox + vx * off;
    const float sy = oy + vy * off;
    int run = 0;
    float result = t_max_px;                                       /* never found: farthest sample */
    for (float t = 0.0f; t <= t_max_px; t += 1.0f) {
        const int ix = __float2int_rn(sx + ux * t);
        const int iy = __float2int_rn(sy + uy * t);
        float a = 0.0f;                                            /* OOB == background */
        if (ix >= 0 && ix < W && iy >= 0 && iy < H) {
            a = alpha_hw[(int64_t)iy * W + ix];
            if (!isfinite(a)) a = 0.0f;                            /* sanitize non-finite matte */
        }
        if (a < alpha_thresh) {
            ++run;
            if (run == 3) { result = t - 2.0f; break; }            /* crown edge = first of drop triplet */
        } else {
            run = 0;
        }
    }
    if (!(result >= 0.0f)) result = 0.0f;                          /* NaN/negative guard */
    if (result > t_max_px) result = t_max_px;
    out5[lane] = result;
}

/* Persistent mutex-protected 5-float device scratch (lazy cudaMalloc once; internal linkage so
 * nm -g exports ONLY the three FDIT_API C symbols -- zero leaked globals). */
static std::mutex g_cranial_axis_mtx;
static float* g_cranial_axis_scratch = nullptr;

FDIT_API int32_t fdit_halo_3d_solve_cranial_axis_f32(const float* d_fg_alpha_hw_opt, int32_t width,
                                                     int32_t height, const FditHaloCranialPose* pose,
                                                     FditHalo3DConfig* inout_cfg, cudaStream_t stream) {
    /* ---- NULL required pointers -> -1 ---- */
    if (!pose || !inout_cfg) return -1;

    /* ---- dims: positive and overflow-safe layout ---- */
    if (width <= 0 || height <= 0) return -2;
    const int64_t W64 = width, H64 = height;
    if (W64 * H64 > ((int64_t)1 << 33)) return -2;

    /* ---- 4-byte alignment of every pointer ---- */
    if (!halo_ptr_aligned4(pose) || !halo_ptr_aligned4(inout_cfg)) return -2;
    if (d_fg_alpha_hw_opt && !halo_ptr_aligned4(d_fg_alpha_hw_opt)) return -2;

    /* ---- every documented field must be finite (fail-closed) ---- */
    const float floats[] = {
        pose->forehead_x, pose->forehead_y, pose->chin_x, pose->chin_y,
        pose->rot_col1[0], pose->rot_col1[1], pose->rot_col1[2],
        pose->rot_col2[0], pose->rot_col2[1], pose->rot_col2[2],
        pose->gap_ratio, pose->size_ratio, pose->alpha_thresh,
        pose->ray_span_ratio, pose->max_ray_ratio, pose->pitch_openness_gain
    };
    for (int i = 0; i < 16; ++i) {
        if (!std::isfinite(floats[i])) return -2;
    }
    if (pose->has_rot_matrix != 0 && pose->has_rot_matrix != 1) return -2;
    if (pose->reserved0 != 0 || pose->reserved1 != 0 || pose->reserved2 != 0) return -2;

    const double dfx = pose->forehead_x, dfy = pose->forehead_y;
    const double dcx = pose->chin_x, dcy = pose->chin_y;
    const double h_face_d = std::hypot(dfx - dcx, dfy - dcy);
    if (!(h_face_d >= 4.0)) return -2;                              /* NaN-safe: false on NaN too */
    const float H_face = (float)h_face_d;
    const bool use_3d = (pose->has_rot_matrix == 1);

    /* ---- yaw-invariant cranial up-axis u_up and skull-core origin P_origin ---- */
    float u_up_x, u_up_y, org_x, org_y;
    {
        const float u2x = (float)((dfx - dcx) / h_face_d);          /* normalize(forehead - chin) */
        const float u2y = (float)((dfy - dcy) / h_face_d);
        bool fused = false;
        float u3x = 0.0f, u3y = 0.0f;
        if (use_3d) {
            const float r1x = pose->rot_col1[0];
            const float r1y = -pose->rot_col1[1];                   /* camera Y-up -> image Y-down */
            const float n3 = hypotf(r1x, r1y);
            if (n3 > 1e-4f) {
                u3x = r1x / n3; u3y = r1y / n3;
                if (u3x * u2x + u3y * u2y < 0.0f) { u3x = -u3x; u3y = -u3y; }   /* same hemisphere */
                fused = true;
            }
        }
        if (fused) {
            const float mx = 0.60f * u3x + 0.40f * u2x;             /* dot >= 0 => norm >= 0.72 */
            const float my = 0.60f * u3y + 0.40f * u2y;
            const float mn = hypotf(mx, my);
            if (mn > 1e-6f) { u_up_x = mx / mn; u_up_y = my / mn; }
            else            { u_up_x = u2x;     u_up_y = u2y;     }
            org_x = pose->forehead_x - 0.22f * H_face * pose->rot_col2[0];
            org_y = pose->forehead_y - 0.22f * H_face * (-pose->rot_col2[1]);
        } else {
            u_up_x = u2x; u_up_y = u2y;
            org_x = pose->forehead_x; org_y = pose->forehead_y;
        }
    }

    /* ---- documented tunables: default selection then range clamp ---- */
    float gap_ratio  = (pose->gap_ratio        <= 0.0f) ? 0.22f : pose->gap_ratio;
    float size_ratio = (pose->size_ratio       <= 0.0f) ? 1.44f : pose->size_ratio;
    float alpha_thr  = (pose->alpha_thresh     <= 0.0f) ? 0.35f : pose->alpha_thresh;
    float ray_span   = (pose->ray_span_ratio   <= 0.0f) ? 0.12f : pose->ray_span_ratio;
    float max_ray    = (pose->max_ray_ratio    <= 0.0f) ? 1.25f : pose->max_ray_ratio;
    float openness   = (pose->pitch_openness_gain < 0.0f) ? 0.35f : pose->pitch_openness_gain;
    gap_ratio   = fminf(fmaxf(gap_ratio,  0.05f), 0.80f);
    size_ratio  = fminf(fmaxf(size_ratio, 0.40f), 1.80f);
    alpha_thr   = fminf(fmaxf(alpha_thr,  0.10f), 0.80f);
    ray_span    = fminf(fmaxf(ray_span,   0.02f), 0.40f);
    max_ray     = fminf(fmaxf(max_ray,    0.40f), 2.50f);
    openness    = fminf(fmaxf(openness,   0.0f),  0.60f);

    /* ---- crown distance t_crown: optional 5-ray raycast, else documented default ---- */
    float t_crown_px = 0.35f * H_face;                              /* NULL matte fallback */
    if (d_fg_alpha_hw_opt) {
        float t_max_px = max_ray * H_face;
        if (!(t_max_px > 0.0f)) t_max_px = 1.0f;
        if (t_max_px > 65536.0f) t_max_px = 65536.0f;               /* pathological-input guard */
        const float span_px = ray_span * H_face;

        std::lock_guard<std::mutex> lk(g_cranial_axis_mtx);         /* hold across launch+D2H+sync */
        if (!g_cranial_axis_scratch) {
            void* p = nullptr;
            if (cudaMalloc(&p, 5 * sizeof(float)) != cudaSuccess || !p) return -3;
            g_cranial_axis_scratch = reinterpret_cast<float*>(p);
        }
        float* d_scratch = g_cranial_axis_scratch;
        if (cudaMemsetAsync(d_scratch, 0xFF, 5 * sizeof(float), stream) != cudaSuccess) return -3;   /* poison: NaN pattern; async on the caller stream so a non-blocking stream never races the default-stream memset */
        k_halo_cranial_raycast<<<1, 5, 0, stream>>>(
            d_fg_alpha_hw_opt, width, height,
            org_x, org_y, u_up_x, u_up_y, -u_up_y, u_up_x,          /* perpendicular unit vector */
            span_px, t_max_px, alpha_thr, d_scratch);
        if (cudaGetLastError() != cudaSuccess) return -3;
        float host5[5];                                             /* host stack: never device memory */
        if (cudaMemcpyAsync(host5, d_scratch, 5 * sizeof(float), cudaMemcpyDeviceToHost, stream) != cudaSuccess) return -3;
        if (stream) { if (cudaStreamSynchronize(stream) != cudaSuccess) return -3; }
        else        { if (cudaDeviceSynchronize() != cudaSuccess) return -3; }
        for (int i = 0; i < 5; ++i) {
            if (!std::isfinite(host5[i])) host5[i] = t_max_px;      /* dead-code safety net */
        }
        for (int i = 1; i < 5; ++i) {                               /* insertion sort ascending */
            const float v = host5[i];
            int j = i - 1;
            while (j >= 0 && host5[j] > v) { host5[j + 1] = host5[j]; --j; }
            host5[j + 1] = v;
        }
        t_crown_px = host5[3];                                      /* sorted[3] == 80th percentile */
    }

    /* ---- write solved geometry into inout_cfg (all other fields preserved untouched) ---- */
    const float along = t_crown_px + gap_ratio * H_face;
    inout_cfg->cx = org_x + along * u_up_x;
    inout_cfg->cy = org_y + along * u_up_y;
    inout_cfg->tilt_deg = atan2f(u_up_x, -u_up_y) * (180.0f / 3.14159265358979323846f);
    inout_cfg->rx = 0.5f * size_ratio * H_face;
    const float rz = use_3d ? pose->rot_col1[2] : 0.0f;
    const float ry_ratio = fminf(fmaxf(0.24f + openness * fabsf(rz), 0.24f), 0.44f);
    inout_cfg->ry = inout_cfg->rx * ry_ratio;

    return 0;
}
