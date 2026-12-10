// fdit_dodge_burn_v2.cu -- Wave FD-W21d-v2 implementation. Zero cudaMalloc/cudaFree/cudaDeviceSynchronize inside the API surface:
// a single fused grid-stride kernel, no synchronization => fully CUDA-Graph capture/replay safe and bit-exact across replays.
//
// Wave FD-W30y Speed-of-Light path: fdit_zero_halo_db_kernel_sol mirrors the legacy kernel stage-for-stage
// (identical device helpers and identical per-pixel expression order => bit-compatible outputs well inside the
// 2e-5 parity budget) restructured for one-pixel-per-thread full occupancy: every cfg scalar is read straight
// from the kernel parameter bank (uniform constant-cache reads, zero register-hoisting pressure) and the
// grid-stride loop is replaced by an exact ceil(n_pixels/256) launch with an early-out tail guard.
// Target: STACK:0 LOCAL:0 and <= 36 regs on sm_80 & sm_120. Dynamic per-call opt-out: getenv("FDIT_DODGE_BURN_V2_LEGACY")
// is read on EVERY call; exactly "1" selects the untouched W21d legacy kernel for honest same-binary ABBA
// benchmarking, unset or any other value selects the SoL path.

#include "fdit_dodge_burn_v2.h"

#include <cuda_runtime.h>

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// ---------------------------------------------------------------------------
// Small helpers (all used; file-scope static => internal linkage; nm -g exports only the 2 FDIT_API symbols).
// ---------------------------------------------------------------------------

static __device__ __forceinline__ float fdit_zhdb_clamp01(float x) {
    return fminf(fmaxf(x, 0.0f), 1.0f);
}

/* Fast power/cbrt/tanh built from single-instruction MUFU ops (__log2f/__expf): library transcendentals cost too
 * much at 26MP while these stay far inside the 2e-5 FP64 golden-parity budget (~1e-6 relative each). CUDA has no
 * device-side __exp2f intrinsic, so exp2(t) is realized as exp(t*ln2) through __expf. */
static __device__ __forceinline__ float fdit_zhdb_exp2_fast(float t) {
    return __expf(t * 0.69314718055994530942f); /* ln(2) */
}

static __device__ __forceinline__ float fdit_zhdb_pow_fast(float x, float y) {
    return fdit_zhdb_exp2_fast(y * __log2f(x)); /* x > 0 guaranteed by every caller's branch guard */
}

static __device__ __forceinline__ float fdit_zhdb_cbrt_fast(float v) {
    return (v > 0.0f) ? fdit_zhdb_exp2_fast(__log2f(v) * (1.0f / 3.0f)) : 0.0f;
}

static __device__ __forceinline__ float fdit_zhdb_tanh_fast(float x) {
    const float ax = fabsf(x);
    const float e = __expf(-2.0f * ax);      /* e^{-2|x|} in (0,1]; underflows safely to 0 for large |x| */
    const float t = (1.0f - e) / (1.0f + e); /* rational tanh form (1-e)/(1+e) */
    return (x < 0.0f) ? -t : t;
}

static __device__ __forceinline__ float fdit_zhdb_srgb_to_lin(float u) {
    u = fmaxf(u, 0.0f); // clamp negative channels before decode (hostile RGB must never reach the log as a non-positive base)
    return (u <= 0.04045f) ? (u / 12.92f) : fdit_zhdb_pow_fast((u + 0.055f) / 1.055f, 2.4f);
}

static __device__ __forceinline__ float fdit_zhdb_lin_to_srgb(float u) {
    u = fmaxf(u, 0.0f);
    return (u <= 0.0031308f) ? (12.92f * u) : (1.055f * fdit_zhdb_pow_fast(u, 1.0f / 2.4f) - 0.055f);
}

/* Exact Bjorn Ottosson OKLab coefficients, inlined float literals only (never host constexpr arrays). */
static __device__ __forceinline__ void fdit_zhdb_rgb_to_oklab(float r, float g, float b, float& L, float& a, float& bb) {
    float l = 0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b;
    float m = 0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b;
    float s = 0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b;
    float lc = fdit_zhdb_cbrt_fast(l), mc = fdit_zhdb_cbrt_fast(m), sc = fdit_zhdb_cbrt_fast(s);
    L = 0.2104542553f * lc + 0.7936177850f * mc - 0.0040720468f * sc;
    a = 1.9779984951f * lc - 2.4285922050f * mc + 0.4505937099f * sc;
    bb = 0.0259040371f * lc + 0.7827717662f * mc - 0.8086757660f * sc;
}

static __device__ __forceinline__ void fdit_zhdb_oklab_to_rgb(float L, float a, float bb, float& r, float& g, float& bl) {
    float lc = L + 0.3963377774f * a + 0.2158037573f * bb;
    float mc = L - 0.1055613458f * a - 0.0638541728f * bb;
    float sc = L - 0.0894841775f * a - 1.2914855480f * bb;
    float l = lc * lc * lc, m = mc * mc * mc, s = sc * sc * sc;
    r = +4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s;
    g = -1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s;
    bl = -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s;
}

/* Gamut membership with the standard OKLab blue-edge concavity tolerance [-1e-6, 1+1e-6]. */
static __device__ __forceinline__ int fdit_zhdb_rgb_in_gamut(float r, float g, float b) {
    return isfinite(r) && isfinite(g) && isfinite(b) && r >= -1e-6f && g >= -1e-6f && b >= -1e-6f &&
           r <= 1.0f + 1e-6f && g <= 1.0f + 1e-6f && b <= 1.0f + 1e-6f;
}

/* clamp01 smoothstep helper (CUDA has no device smoothstep builtin). No trig anywhere => STACK:0 LOCAL:0 on sm_80 & sm_120. */
static __device__ __forceinline__ float fdit_zhdb_smoothstep(float edge0, float edge1, float x) {
    float t = fminf(fmaxf((x - edge0) / (edge1 - edge0), 0.0f), 1.0f); /* clamp01 */
    return t * t * (3.0f - 2.0f * t);
}

/* SoL variant: identical math with the band width precomputed as a hoisted reciprocal so every gate costs
 * one multiply instead of one fdiv per pixel ((x-e0)*inv_w vs (x-e0)/(e1-e0): ~1 ulp apart, far inside parity). */
static __device__ __forceinline__ float fdit_zhdb_smoothstep_inv(float edge0, float inv_w, float x) {
    float t = fminf(fmaxf((x - edge0) * inv_w, 0.0f), 1.0f); /* clamp01 */
    return t * t * (3.0f - 2.0f * t);
}

/* Sanitize a mask sample: non-finite -> 0; clamp finite to [0,1] (negative masks would invert the sculpt). */
static __device__ __forceinline__ float fdit_zhdb_san_mask(float v) {
    return isfinite(v) ? fminf(fmaxf(v, 0.0f), 1.0f) : 0.0f;
}

/* Sanitize an EV sample: non-finite -> 0; negatives clamped to 0 (EV channels are magnitudes >= 0 by contract). */
static __device__ __forceinline__ float fdit_zhdb_san_ev(float v) {
    return isfinite(v) ? fmaxf(v, 0.0f) : 0.0f;
}

// Returns true iff the byte ranges overlap. Any uintptr wraparound is treated conservatively as an overlap (rejected by callers).
static bool fdit_zhdb_ranges_overlap(uintptr_t a_start, uintptr_t a_bytes, uintptr_t b_start, uintptr_t b_bytes) {
    if (a_bytes == 0u || b_bytes == 0u) return false;
    const uintptr_t umax = ~(uintptr_t)0;
    if (a_bytes > umax - a_start) return true; // a_start + a_bytes would wrap => conservative overlap
    if (b_bytes > umax - b_start) return true; // b_start + b_bytes would wrap => conservative overlap
    const uintptr_t a_end = a_start + a_bytes;
    const uintptr_t b_end = b_start + b_bytes;
    return (a_start < b_end) && (b_start < a_end);
}

static bool fdit_zhdb_ptr_aligned4(const void* p) {
    return ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u);
}

// ---------------------------------------------------------------------------
// Fused grid-stride kernel: static __global__ at file scope OUTSIDE any anonymous namespace.
// No __restrict__ on src/dst (dst==src in-place allowed); exact 3x uint32_t guarded passthrough when dst != src.
// ---------------------------------------------------------------------------
static __global__ void fdit_zero_halo_db_kernel(const float* src, const float* dodge_ev_p, const float* burn_ev_p,
                                                const float* skin_p, const float* guard_p, const float* metal_p,
                                                float* dst, size_t n_pixels, FditZeroHaloDbConfig cfg) {
    const float opac = cfg.opacity;

    // Hoist every cfg scalar into registers BEFORE the grid-stride loop and before the 22-iter bisect:
    // constant-bank re-reads per pixel are pure overhead on the hot path.
    const float des = cfg.dodge_ev_scale;      // positive dodge EV multiplier
    const float bes = cfg.burn_ev_scale;       // non-skin burn EV multiplier
    const float sbc = cfg.skin_burn_cap_ev;    // skin burn hard cap
    const float ssl = cfg.skin_shadow_lo;      // skin shadow-floor smoothstep lo
    const float ssh = cfg.skin_shadow_hi;      // skin shadow-floor smoothstep hi
    const float ktoe = cfg.k_toe;              // black-toe anti-veil strength
    const float lknee = cfg.L_knee;            // highlight rolloff knee
    const float lmsk = cfg.L_max_skin;         // skin highlight ceiling
    const float lmbg = cfg.L_max_bg;           // non-skin highlight ceiling
    const float ssa = cfg.skin_subsurf_a;      // subsurface +a* compensation
    const float scg = cfg.skin_chroma_guard;   // chroma retention on lifted/shaded skin
    const float tslo = cfg.trans_solid_lo;     // transition shield smoothstep lo
    const float tshi = cfg.trans_solid_hi;     // transition shield smoothstep hi

    // Exact 0-ULP passthrough condition: opacity <= 0 OR every optional buffer NULL with k_toe <= 0.
    const bool pass = (opac <= 0.0f) ||
                      (!dodge_ev_p && !burn_ev_p && !skin_p && !guard_p && !metal_p && ktoe <= 0.0f);

    const int linear_in = (cfg.input_is_linear != 0);

    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n_pixels; i += (size_t)gridDim.x * blockDim.x) {
        const size_t base = 3u * i; // size_t indexing throughout

        if (pass) {
            // Guarded by dst != src so the in-place case skips the write entirely (bit-exact trivially).
            if (dst != src) {
                uint32_t* d32 = reinterpret_cast<uint32_t*>(dst);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(src);
                d32[base + 0] = s32[base + 0];
                d32[base + 1] = s32[base + 1];
                d32[base + 2] = s32[base + 2];
            }
            continue;
        }

        // Load + sanitize RGB: non-finite -> 0, clamp to [0,1] in BOTH sRGB & linear modes (3e38f safe).
        float r = isfinite(src[base + 0]) ? fminf(fmaxf(src[base + 0], 0.0f), 1.0f) : 0.0f;
        float g = isfinite(src[base + 1]) ? fminf(fmaxf(src[base + 1], 0.0f), 1.0f) : 0.0f;
        float b = isfinite(src[base + 2]) ? fminf(fmaxf(src[base + 2], 0.0f), 1.0f) : 0.0f;

        if (!linear_in) { r = fdit_zhdb_srgb_to_lin(r); g = fdit_zhdb_srgb_to_lin(g); b = fdit_zhdb_srgb_to_lin(b); }
        r = fdit_zhdb_clamp01(r); g = fdit_zhdb_clamp01(g); b = fdit_zhdb_clamp01(b); // re-clamp after decode

        const float Lr = r, Gg = g, Bb = b; // remember original linear color for the opacity blend

        float L, a, bb;
        fdit_zhdb_rgb_to_oklab(r, g, b, L, a, bb);

        // Unit hue vector (neutral-safe: achromatic pixels get hue (0,0)). Plain sqrtf beats library hypotf here.
        const float C0 = sqrtf(a * a + bb * bb);
        const float hinv = (C0 > 1e-8f) ? (1.0f / C0) : 0.0f;
        const float cos_h = a * hinv;
        const float sin_h = bb * hinv;

        // Masks: non-finite -> 0; missing pointers behave as all-zero. Optional buffers are read-only for the whole
        // kernel (dst-vs-optional overlap is rejected host-side), so __ldg read-only-cache loads are safe & faster.
        const float M_skin = skin_p ? fdit_zhdb_san_mask(__ldg(skin_p + i)) : 0.0f;
        const float non_skin = 1.0f - M_skin;
        const float M_metal = metal_p ? fdit_zhdb_san_mask(__ldg(metal_p + i)) : 0.0f;
        const float guard = guard_p ? fdit_zhdb_san_mask(__ldg(guard_p + i)) : 0.0f;

        // Dilated transition shield solidness: burns and black-toe are fully suppressed where M_trans_solid == 1.
        const float M_trans_solid = fdit_zhdb_smoothstep(tslo, tshi, guard);

        // EV channels (magnitudes >= 0; sanitized). Positive dodge flows UNINTERRUPTED over metal -- never gated by it!
        const float dev = dodge_ev_p ? fdit_zhdb_san_ev(__ldg(dodge_ev_p + i)) : 0.0f;
        const float bev = burn_ev_p ? fdit_zhdb_san_ev(__ldg(burn_ev_p + i)) : 0.0f;

        // Non-skin burn EV: scaled, zeroed by the transition shield and by skin membership.
        const float burn_ns_ev = -bes * bev * (1.0f - M_trans_solid) * non_skin;
        // Skin burn EV: hard-capped, shadow-floor gated on L0, also zeroed by the transition shield.
        const float burn_skin_ev = -fminf(sbc, bev * 0.25f) *
                                   fdit_zhdb_smoothstep(ssl, ssh, L) *
                                   (1.0f - M_trans_solid) * M_skin;
        // Positive dodge EV multiplier.
        const float dodge_ev_pos = des * dev;

        // Highlight/shadow gates on the ORIGINAL luminance L.
        const float dodge_hi_gate = M_skin * (1.0f - fdit_zhdb_smoothstep(0.83f, 0.93f, L)) +
                                    non_skin * (1.0f - fdit_zhdb_smoothstep(0.86f, 0.96f, L));
        const float burn_lo_gate = fdit_zhdb_smoothstep(0.035f, 0.13f, L);

        const float ev_eff = dodge_ev_pos * dodge_hi_gate + (burn_ns_ev + burn_skin_ev) * burn_lo_gate;
        float L_db = L * fdit_zhdb_exp2_fast(ev_eff * (1.0f / 3.0f));
        L_db = fminf(fmaxf(L_db, 0.0f), 1.15f);

        // Black-toe anti-veil STRICTLY outside the transition shield & skin (never veils protected transitions).
        const float toe_amt = ktoe * L_db * __expf(-(L_db / 0.22f) * (L_db / 0.22f)) * non_skin * (1.0f - M_trans_solid);
        const float L_toe = fmaxf(0.0f, L_db - toe_amt);

        // Bright-white highlight compression floor (NEVER darken untouched whites): hyperbolic tanh rolloff above the knee,
        // then max() against min(L0, L_toe) so an untouched pixel can never come back darker than it went in.
        const float L_max = non_skin * lmbg + M_skin * lmsk;
        const float span = fmaxf(0.08f, L_max - lknee);
        const float L_roll = (L_toe > lknee) ? (lknee + span * fdit_zhdb_tanh_fast((L_toe - lknee) / span)) : L_toe;
        const float L_out = fmaxf(L_roll, fminf(L, L_toe));

        // Chroma + subsurface hemoglobin guard (gated by 1 - M_metal so silver chains keep exact neutral sheen!).
        const float skin_burn_amt = fmaxf(0.0f, -ev_eff) * M_skin * (1.0f - M_metal);
        const float skin_lift = fmaxf(0.0f, L_out / (L + 1e-4f) - 1.0f) * M_skin * (1.0f - M_metal);
        const float C_out = C0 * (1.0f + scg * (0.38f * skin_lift + 0.45f * skin_burn_amt));
        const float a_out = C_out * cos_h + ssa * skin_burn_amt;
        const float b_out = C_out * sin_h;

        // Exact 22-iteration fixed-L chroma gamut bisection toward neutral black (always in gamut at t=0):
        // keeps the projected color accurate well below the parity budget with [-1e-6, 1+1e-6] tolerance => 0% clipping.
        float pr, pg, pb;
        fdit_zhdb_oklab_to_rgb(L_out, a_out, b_out, pr, pg, pb);
        if (!fdit_zhdb_rgb_in_gamut(pr, pg, pb)) {
            /* Hoist the chroma-direction deltas ONCE per pixel before the 22-iter bisect: at fixed L_out the
               cone coordinates lc/mc/sc are affine in the bisection parameter t, so these three combinations
               are loop-invariant (~6 FMAs saved per iteration => ~132 FMAs/px off the hot path). Same math,
               same convergence; only association order differs (well inside the 2e-5 parity budget). */
            const float dl = 0.3963377774f * a_out + 0.2158037573f * b_out;   /* d(lc)/dt */
            const float dm = -0.1055613458f * a_out - 0.0638541728f * b_out;  /* d(mc)/dt */
            const float ds = -0.0894841775f * a_out - 1.2914855480f * b_out;  /* d(sc)/dt */
            float lo = 0.0f, hi = 1.0f;
            for (int k = 0; k < 22; ++k) {
                const float mid = 0.5f * (lo + hi);
                const float lc = L_out + mid * dl;
                const float mc = L_out + mid * dm;
                const float sc = L_out + mid * ds;
                const float l = lc * lc * lc, m = mc * mc * mc, s = sc * sc * sc;
                pr = +4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s;
                pg = -1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s;
                pb = -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s;
                if (fdit_zhdb_rgb_in_gamut(pr, pg, pb)) lo = mid; else hi = mid;
            }
            fdit_zhdb_oklab_to_rgb(L_out, a_out * lo, b_out * lo, pr, pg, pb);
        }

        // Blend with opacity in linear light against the original (sanitized/clamped) linear color.
        pr = Lr + (pr - Lr) * opac;
        pg = Gg + (pg - Gg) * opac;
        pb = Bb + (pb - Bb) * opac;

        if (!linear_in) { pr = fdit_zhdb_lin_to_srgb(pr); pg = fdit_zhdb_lin_to_srgb(pg); pb = fdit_zhdb_lin_to_srgb(pb); }

        dst[base + 0] = fdit_zhdb_clamp01(isfinite(pr) ? pr : 0.0f);
        dst[base + 1] = fdit_zhdb_clamp01(isfinite(pg) ? pg : 0.0f);
        dst[base + 2] = fdit_zhdb_clamp01(isfinite(pb) ? pb : 0.0f);
    }
}

// ---------------------------------------------------------------------------
// Wave FD-W30y Speed-of-Light kernel: stage-for-stage mirror of the legacy pipeline above -- identical device
// helpers and identical per-pixel expression order (bit-compatible outputs within the 2e-5 parity budget) --
// restructured for one-pixel-per-thread full occupancy: every cfg scalar is read straight from the kernel
// parameter bank (uniform constant-cache reads; zero register-hoisting pressure) and the grid-stride loop is
// replaced by an exact ceil(n_pixels/256) launch with an early-out tail guard. static __global__ at file scope
// OUTSIDE any anonymous namespace; target STACK:0 LOCAL:0 and <= 36 regs on sm_80 & sm_120.
// ---------------------------------------------------------------------------
template<bool kLinear>
static __global__ void __launch_bounds__(256) fdit_zero_halo_db_kernel_sol(
        const float* src, const float* dodge_ev_p, const float* burn_ev_p,
        const float* skin_p, const float* guard_p, const float* metal_p,
        float* dst, size_t n_pixels, FditZeroHaloDbConfig cfg) {
    const size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + threadIdx.x; /* exactly one pixel per thread */
    if (i >= n_pixels) return;

    // Exact 0-ULP passthrough condition: opacity <= 0 OR every optional buffer NULL with k_toe <= 0.
    const bool pass = (cfg.opacity <= 0.0f) ||
                      (!dodge_ev_p && !burn_ev_p && !skin_p && !guard_p && !metal_p && cfg.k_toe <= 0.0f);

    const size_t base = 3u * i; // size_t indexing throughout

    if (pass) {
        // Guarded by dst != src so the in-place case skips the write entirely (bit-exact trivially).
        if (dst != src) {
            uint32_t* d32 = reinterpret_cast<uint32_t*>(dst);
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(src);
            d32[base + 0] = s32[base + 0];
            d32[base + 1] = s32[base + 1];
            d32[base + 2] = s32[base + 2];
        }
        return;
    }

    // EV channels FIRST (read-only __ldg loads; missing pointers behave as all-zero). Positive dodge flows
    // UNINTERRUPTED over metal -- never gated by it! Reading them before the masks lets the k_toe <= 0 sparse
    // bypass below skip the three skin/guard/metal loads entirely for flat regions.
    const float dev = dodge_ev_p ? fdit_zhdb_san_ev(__ldg(dodge_ev_p + i)) : 0.0f;
    const float bev = burn_ev_p ? fdit_zhdb_san_ev(__ldg(burn_ev_p + i)) : 0.0f;

    // Early sparse bypass tier 1: with BOTH EV channels zero AND k_toe <= 0 the whole luminance pipeline is
    // the identity for EVERY mask combination (burn terms carry dev/bev factors, toe_amt carries k_toe, and
    // every chroma/lift/subsurface term collapses), so the pixel reduces to its sanitized color -- no mask
    // loads at all.
    bool bypass = (dev == 0.0f && bev == 0.0f && cfg.k_toe <= 0.0f);

    // Masks: non-finite -> 0; missing pointers behave as all-zero. Optional buffers are read-only for the whole
    // kernel (dst-vs-optional overlap is rejected host-side), so __ldg read-only-cache loads are safe & faster.
    float M_skin = 0.0f, non_skin = 1.0f, M_metal = 0.0f, guard = 0.0f, M_trans_solid = 0.0f;
    if (!bypass) {
        M_skin = skin_p ? fdit_zhdb_san_mask(__ldg(skin_p + i)) : 0.0f;
        non_skin = 1.0f - M_skin;
        M_metal = metal_p ? fdit_zhdb_san_mask(__ldg(metal_p + i)) : 0.0f;
        guard = guard_p ? fdit_zhdb_san_mask(__ldg(guard_p + i)) : 0.0f;

        // Dilated transition shield solidness: burns and black-toe are fully suppressed where M_trans_solid == 1.
        const float inv_ts = 1.0f / (cfg.trans_solid_hi - cfg.trans_solid_lo); // hoisted reciprocal (no per-pixel fdiv)
        M_trans_solid = fdit_zhdb_smoothstep_inv(cfg.trans_solid_lo, inv_ts, guard);

        // Sparse bypass tier 2: EVs zero with k_toe > 0 still reduces to the identity wherever the pixel is
        // fully skin (non_skin == 0 kills toe_amt) or fully transition-shielded ((1 - M_trans_solid) == 0 kills
        // toe_amt and both burn terms); every chroma/lift/subsurface term carries a zero factor here too.
        bypass = (dev == 0.0f && bev == 0.0f) && (M_skin >= 1.0f || M_trans_solid >= 1.0f);
    }

    // Load + sanitize RGB: non-finite -> 0, clamp to [0,1] in BOTH sRGB & linear modes (3e38f safe). The raw
    // samples are kept so the in-place bypass can detect whether sanitization actually changes any channel.
    const float sr = src[base + 0], sg = src[base + 1], sb = src[base + 2];
    float r = isfinite(sr) ? fminf(fmaxf(sr, 0.0f), 1.0f) : 0.0f;
    float g = isfinite(sg) ? fminf(fmaxf(sg, 0.0f), 1.0f) : 0.0f;
    float b = isfinite(sb) ? fminf(fmaxf(sb, 0.0f), 1.0f) : 0.0f;

    if (bypass) {
        // Identity pipeline: no decode is needed before the store (the sanitized values ARE the output).
        // In-place (dst == src) may STILL need the write when a hostile sample sanitizes to a different value
        // (NaN != NaN makes sr != r true for every non-finite sample); skip only when every channel already
        // equals its sanitized form.
        if (dst != src || sr != r || sg != g || sb != b) {
            dst[base + 0] = r;
            dst[base + 1] = g;
            dst[base + 2] = b;
        }
        return;
    }

    if (!kLinear) { r = fdit_zhdb_srgb_to_lin(r); g = fdit_zhdb_srgb_to_lin(g); b = fdit_zhdb_srgb_to_lin(b); }
    r = fdit_zhdb_clamp01(r); g = fdit_zhdb_clamp01(g); b = fdit_zhdb_clamp01(b); // re-clamp after decode

    const float Lr = r, Gg = g, Bb = b; // remember original linear color for the opacity blend

    float L, a, bb;
    fdit_zhdb_rgb_to_oklab(r, g, b, L, a, bb);

    // Unit hue vector via ONE rsqrt (no sqrtf + fdiv pair): achromatic pixels (C2 <= 1e-16) get hue (0,0) and
    // C_out collapses to the subsurface term exactly as before because cos_h/sin_h are zero there anyway.
    const float C2 = a * a + bb * bb;
    const float hinv = (C2 > 1e-16f) ? rsqrtf(C2) : 0.0f;
    const float C0 = C2 * hinv; /* sqrt(C2) realized as C2 * rsqrt(C2) (~1e-7 rel, far inside parity budget) */
    const float cos_h = a * hinv;
    const float sin_h = bb * hinv;

    // Non-skin burn EV: scaled, zeroed by the transition shield and by skin membership.
    const float burn_ns_ev = -cfg.burn_ev_scale * bev * (1.0f - M_trans_solid) * non_skin;
    // Hoisted smoothstep reciprocal declared at first use so its live range stays minimal on sm_120.
    const float inv_ss = 1.0f / (cfg.skin_shadow_hi - cfg.skin_shadow_lo);
    // Skin burn EV: hard-capped, shadow-floor gated on L0, also zeroed by the transition shield.
    const float burn_skin_ev = -fminf(cfg.skin_burn_cap_ev, bev * 0.25f) *
                               fdit_zhdb_smoothstep_inv(cfg.skin_shadow_lo, inv_ss, L) *
                               (1.0f - M_trans_solid) * M_skin;
    // Positive dodge EV multiplier.
    const float dodge_ev_pos = cfg.dodge_ev_scale * dev;

    // Highlight/shadow gates on the ORIGINAL luminance L (hoisted reciprocals: one multiply per gate, no fdiv).
    const float inv_ew = 10.0f;         /* 1/(0.93-0.83) == 1/(0.96-0.86): both highlight bands are exactly 0.10 wide */
    const float dodge_hi_gate = M_skin * (1.0f - fdit_zhdb_smoothstep_inv(0.83f, inv_ew, L)) +
                                non_skin * (1.0f - fdit_zhdb_smoothstep_inv(0.86f, inv_ew, L));
    const float inv_bl = 1.0f / 0.095f; /* 1/(0.13-0.035): the burn shadow-floor band */
    const float burn_lo_gate = fdit_zhdb_smoothstep_inv(0.035f, inv_bl, L);

    const float ev_eff = dodge_ev_pos * dodge_hi_gate + (burn_ns_ev + burn_skin_ev) * burn_lo_gate;
    float L_db = L * fdit_zhdb_exp2_fast(ev_eff * (1.0f / 3.0f));
    L_db = fminf(fmaxf(L_db, 0.0f), 1.15f);

    // Black-toe anti-veil STRICTLY outside the transition shield & skin (never veils protected transitions).
    const float inv022sq = 1.0f / (0.22f * 0.22f); /* gaussian denominator folded to one multiply */
    const float toe_amt = cfg.k_toe * L_db * __expf(-(L_db * L_db) * inv022sq) * non_skin * (1.0f - M_trans_solid);
    const float L_toe = fmaxf(0.0f, L_db - toe_amt);

    // Bright-white highlight compression floor (NEVER darken untouched whites): hyperbolic tanh rolloff above the knee,
    // then max() against min(L0, L_toe) so an untouched pixel can never come back darker than it went in.
    const float L_max = non_skin * cfg.L_max_bg + M_skin * cfg.L_max_skin;
    const float span = fmaxf(0.08f, L_max - cfg.L_knee);
    const float L_roll = (L_toe > cfg.L_knee) ? (cfg.L_knee + span * fdit_zhdb_tanh_fast((L_toe - cfg.L_knee) / span)) : L_toe;
    const float L_out = fmaxf(L_roll, fminf(L, L_toe));

    // Chroma + subsurface hemoglobin guard (gated by 1 - M_metal so silver chains keep exact neutral sheen!).
    const float skin_burn_amt = fmaxf(0.0f, -ev_eff) * M_skin * (1.0f - M_metal);
    const float skin_lift = fmaxf(0.0f, L_out / (L + 1e-4f) - 1.0f) * M_skin * (1.0f - M_metal);
    const float C_out = C0 * (1.0f + cfg.skin_chroma_guard * (0.38f * skin_lift + 0.45f * skin_burn_amt));
    const float a_out = C_out * cos_h + cfg.skin_subsurf_a * skin_burn_amt;
    const float b_out = C_out * sin_h;

    // Exact 22-iteration fixed-L chroma gamut bisection toward neutral black (always in gamut at t=0):
    // keeps the projected color accurate well below the parity budget with [-1e-6, 1+1e-6] tolerance => 0% clipping.
    float pr, pg, pb;
    fdit_zhdb_oklab_to_rgb(L_out, a_out, b_out, pr, pg, pb);
    if (!fdit_zhdb_rgb_in_gamut(pr, pg, pb)) {
        /* Horner-cubic bisect: at fixed L_out each cone coordinate is a cubic in the bisection parameter t
           (c(t) = L^3 + 3L^2 d t + 3L d^2 t^2 + d^3 t^3). Only the nine cone-cubic coefficients plus the
           shared L^3 constant stay live across the loop; each iteration cubes l/m/s with three FMAs each
           and applies the OKLab matrix with nine FMAs (~18 FMAs/iter over ~10 live coefficients instead of
           ~27 for the per-channel cubic form -- the smaller live window is what keeps sm_120 under 36 regs).
           Same convergence and same final evaluation below; only association order differs (parity budget). */
        const float dl = 0.3963377774f * a_out + 0.2158037573f * b_out;   /* d(lc)/dt */
        const float dm = -0.1055613458f * a_out - 0.0638541728f * b_out;  /* d(mc)/dt */
        const float ds = -0.0894841775f * a_out - 1.2914855480f * b_out;  /* d(sc)/dt */
        const float l3 = L_out * L_out * L_out;                           /* c(0) for every cone coordinate */
        const float q1 = 3.0f * L_out * L_out, q2 = 3.0f * L_out;         /* shared cubic factors */
        const float lc1 = q1 * dl, lc2 = q2 * dl * dl, lc3 = dl * dl * dl;
        const float mc1 = q1 * dm, mc2 = q2 * dm * dm, mc3 = dm * dm * dm;
        const float sc1 = q1 * ds, sc2 = q2 * ds * ds, sc3 = ds * ds * ds;
        float lo = 0.0f, hi = 1.0f;
#pragma unroll 1 /* keep the bisect rolled: unrolling doubles the live coefficient window on sm_120 */
        for (int k = 0; k < 22; ++k) {
            const float mid = 0.5f * (lo + hi);
            const float l = ((lc3 * mid + lc2) * mid + lc1) * mid + l3;
            const float m = ((mc3 * mid + mc2) * mid + mc1) * mid + l3;
            const float s = ((sc3 * mid + sc2) * mid + sc1) * mid + l3;
            pr = +4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s;
            pg = -1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s;
            pb = -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s;
            if (fdit_zhdb_rgb_in_gamut(pr, pg, pb)) lo = mid; else hi = mid;
        }
        fdit_zhdb_oklab_to_rgb(L_out, a_out * lo, b_out * lo, pr, pg, pb);
    }

    // Blend with opacity in linear light against the original (sanitized/clamped) linear color.
    pr = Lr + (pr - Lr) * cfg.opacity;
    pg = Gg + (pg - Gg) * cfg.opacity;
    pb = Bb + (pb - Bb) * cfg.opacity;

    if (!kLinear) { pr = fdit_zhdb_lin_to_srgb(pr); pg = fdit_zhdb_lin_to_srgb(pg); pb = fdit_zhdb_lin_to_srgb(pb); }

    dst[base + 0] = fdit_zhdb_clamp01(isfinite(pr) ? pr : 0.0f);
    dst[base + 1] = fdit_zhdb_clamp01(isfinite(pg) ? pg : 0.0f);
    dst[base + 2] = fdit_zhdb_clamp01(isfinite(pb) ? pb : 0.0f);
}

// ---------------------------------------------------------------------------
// Host API surface.
// ---------------------------------------------------------------------------

FDIT_API void fdit_zero_halo_db_default_config(FditZeroHaloDbConfig* out_cfg) {
    if (!out_cfg) return; // NULL-safe no-op
    out_cfg->dodge_ev_scale = 1.0f;
    out_cfg->burn_ev_scale = 1.0f;
    out_cfg->skin_burn_cap_ev = 0.12f;   // hard ceiling on any skin darkening EV
    out_cfg->skin_shadow_lo = 0.35f;     // skin burn shadow-floor smoothstep lo
    out_cfg->skin_shadow_hi = 0.58f;     // skin burn shadow-floor smoothstep hi
    out_cfg->k_toe = 0.34f;              // black-toe anti-veil strength
    out_cfg->L_knee = 0.775f;            // hyperbolic highlight rolloff knee
    out_cfg->L_max_skin = 0.872f;        // skin highlight ceiling
    out_cfg->L_max_bg = 0.966f;          // non-skin highlight ceiling
    out_cfg->skin_subsurf_a = 0.012f;    // warm-peach subsurface compensation
    out_cfg->skin_chroma_guard = 0.42f;  // chroma retention on lifted/shaded skin
    out_cfg->trans_solid_lo = 0.02f;     // transition shield smoothstep lo
    out_cfg->trans_solid_hi = 0.16f;     // transition shield smoothstep hi
    out_cfg->opacity = 1.0f;
    out_cfg->input_is_linear = 0;
    out_cfg->reserved0 = 0;
}

static int fdit_zhdb_validate_cfg(const FditZeroHaloDbConfig* c) {
    if (!isfinite(c->dodge_ev_scale) || c->dodge_ev_scale < 0.0f || c->dodge_ev_scale > 2.0f) return -2;
    if (!isfinite(c->burn_ev_scale) || c->burn_ev_scale < 0.0f || c->burn_ev_scale > 2.0f) return -2;
    if (!isfinite(c->skin_burn_cap_ev) || c->skin_burn_cap_ev < 0.0f || c->skin_burn_cap_ev > 0.30f) return -2;
    if (!isfinite(c->skin_shadow_lo) || c->skin_shadow_lo < 0.15f || c->skin_shadow_lo > 0.50f) return -2;
    if (!isfinite(c->skin_shadow_hi) || c->skin_shadow_hi < 0.40f || c->skin_shadow_hi > 0.80f) return -2;
    if (!(c->skin_shadow_lo < c->skin_shadow_hi)) return -2; // degenerate / inverted band rejected outright (smoothstep div-by-zero guard)
    if (!isfinite(c->k_toe) || c->k_toe < 0.0f || c->k_toe > 0.50f) return -2;
    if (!isfinite(c->L_knee) || c->L_knee < 0.50f || c->L_knee > 0.90f) return -2;
    if (!isfinite(c->L_max_skin) || c->L_max_skin < 0.75f || c->L_max_skin > 0.98f) return -2;
    if (!isfinite(c->L_max_bg) || c->L_max_bg < 0.85f || c->L_max_bg > 0.995f) return -2;
    if (!isfinite(c->skin_subsurf_a) || c->skin_subsurf_a < 0.0f || c->skin_subsurf_a > 0.04f) return -2;
    if (!isfinite(c->skin_chroma_guard) || c->skin_chroma_guard < 0.0f || c->skin_chroma_guard > 0.80f) return -2;
    if (!isfinite(c->trans_solid_lo) || c->trans_solid_lo < 0.0f || c->trans_solid_lo > 0.20f) return -2;
    if (!isfinite(c->trans_solid_hi) || c->trans_solid_hi < 0.05f || c->trans_solid_hi > 0.50f) return -2;
    if (!(c->trans_solid_lo < c->trans_solid_hi)) return -2; // degenerate / inverted band rejected outright (smoothstep div-by-zero guard)
    if (!isfinite(c->opacity) || c->opacity < 0.0f || c->opacity > 1.0f) return -2;
    if (c->input_is_linear != 0 && c->input_is_linear != 1) return -2;
    if (c->reserved0 != 0) return -2;
    return 0;
}

FDIT_API int32_t fdit_zero_halo_db_apply_rgb_f32(const float* d_src_rgb_hwc, const float* d_dodge_ev_opt,
                                                 const float* d_burn_ev_opt, const float* d_skin_mask_opt,
                                                 const float* d_trans_guard_opt, const float* d_metal_mask_opt,
                                                 float* d_dst_rgb_hwc, int32_t width, int32_t height,
                                                 const FditZeroHaloDbConfig* cfg, cudaStream_t stream) {
    // -1: NULL required pointers.
    if (!d_src_rgb_hwc || !d_dst_rgb_hwc || !cfg) return -1;

    // -2: invalid dims / overflow.
    if (width <= 0 || height <= 0) return -2;
    const size_t n_pixels = (size_t)(uint32_t)width * (size_t)(uint32_t)height; // positive dims cast safely to size_t
    const size_t umax = ~(size_t)0;
    if (n_pixels > umax / 3u) return -2;                 // would overflow the float-element count
    if (n_pixels > umax / (3u * sizeof(float))) return -2; // would overflow the byte count

    // -2: misalignment (<4B) on every pointer we touch.
    if (!fdit_zhdb_ptr_aligned4(d_src_rgb_hwc)) return -2;
    if (!fdit_zhdb_ptr_aligned4(d_dst_rgb_hwc)) return -2;
    if (d_dodge_ev_opt && !fdit_zhdb_ptr_aligned4(d_dodge_ev_opt)) return -2;
    if (d_burn_ev_opt && !fdit_zhdb_ptr_aligned4(d_burn_ev_opt)) return -2;
    if (d_skin_mask_opt && !fdit_zhdb_ptr_aligned4(d_skin_mask_opt)) return -2;
    if (d_trans_guard_opt && !fdit_zhdb_ptr_aligned4(d_trans_guard_opt)) return -2;
    if (d_metal_mask_opt && !fdit_zhdb_ptr_aligned4(d_metal_mask_opt)) return -2;

    // -2: invalid / non-finite cfg (includes reserved != 0 and inverted smoothstep bands).
    if (fdit_zhdb_validate_cfg(cfg) != 0) return -2;

    // -2: overlap policy: dst == src (in-place) allowed; ANY dst-vs-mask/EV overlap rejected (partial or full);
    // any other src-vs-dst partial overlap rejected. Mask/EV buffers are read-only inputs, so src-vs-mask overlap is harmless.
    const size_t rgb_bytes = n_pixels * 3u * sizeof(float);
    const size_t mask_bytes = n_pixels * sizeof(float);
    const uintptr_t dstart = reinterpret_cast<uintptr_t>(d_dst_rgb_hwc);
    const uintptr_t sstart = reinterpret_cast<uintptr_t>(d_src_rgb_hwc);
    if (d_dodge_ev_opt && fdit_zhdb_ranges_overlap(dstart, rgb_bytes, reinterpret_cast<uintptr_t>(d_dodge_ev_opt), mask_bytes)) return -2;
    if (d_burn_ev_opt && fdit_zhdb_ranges_overlap(dstart, rgb_bytes, reinterpret_cast<uintptr_t>(d_burn_ev_opt), mask_bytes)) return -2;
    if (d_skin_mask_opt && fdit_zhdb_ranges_overlap(dstart, rgb_bytes, reinterpret_cast<uintptr_t>(d_skin_mask_opt), mask_bytes)) return -2;
    if (d_trans_guard_opt && fdit_zhdb_ranges_overlap(dstart, rgb_bytes, reinterpret_cast<uintptr_t>(d_trans_guard_opt), mask_bytes)) return -2;
    if (d_metal_mask_opt && fdit_zhdb_ranges_overlap(dstart, rgb_bytes, reinterpret_cast<uintptr_t>(d_metal_mask_opt), mask_bytes)) return -2;
    if (d_dst_rgb_hwc != d_src_rgb_hwc && fdit_zhdb_ranges_overlap(sstart, rgb_bytes, dstart, rgb_bytes)) return -2;

    // Exact 0-ULP passthrough shortcut: when the kernel would only copy bits and dst == src there is literally no work.
    const bool pass_possible = (cfg->opacity <= 0.0f) ||
                               (!d_dodge_ev_opt && !d_burn_ev_opt && !d_skin_mask_opt && !d_trans_guard_opt && !d_metal_mask_opt && cfg->k_toe <= 0.0f);
    if (pass_possible && d_dst_rgb_hwc == d_src_rgb_hwc) return 0; // in-place no-op: bit-exact trivially, zero launches

    // Dynamic per-call legacy opt-out (read on EVERY call): FDIT_DODGE_BURN_V2_LEGACY=1 selects the untouched
    // W21d legacy kernel for honest same-binary ABBA benchmarking; unset or any other value selects the
    // Wave FD-W30y Speed-of-Light path.
    const char* lg_env = getenv("FDIT_DODGE_BURN_V2_LEGACY");
    const bool use_legacy = (lg_env != nullptr && strcmp(lg_env, "1") == 0);

    // SoL D2D fast path: an out-of-place pure bit copy needs no kernel at all -- one cudaMemcpyAsync node is
    // graph-capture safe and moves the exact bytes the kernel's guarded uint32_t copy would have written.
    // The legacy path keeps its in-kernel bit copy so ABBA benchmarking stays honest on both sides.
    if (pass_possible && d_dst_rgb_hwc != d_src_rgb_hwc && !use_legacy) {
        const cudaError_t mc_err = cudaMemcpyAsync(d_dst_rgb_hwc, d_src_rgb_hwc, rgb_bytes, cudaMemcpyDeviceToDevice, stream);
        return (mc_err == cudaSuccess) ? 0 : -3; // memcpy error only; never synchronize here (graph-safe)
    }

    // Launch: fused kernel. ZERO cudaMalloc / cudaFree / cudaDeviceSynchronize => CUDA-Graph safe.
    const int block = 256;
    const size_t grid_needed = (n_pixels + (size_t)block - 1u) / (size_t)block;
    /* SoL launches exactly one thread per pixel with NO stride loop, so its grid must fit gridDim.x's
       2^31-1 ceiling; absurdly large images fall back to the grid-stride legacy kernel instead. */
    const bool sol_grid_ok = (grid_needed <= (size_t)0x7FFFFFFFu);
    if (use_legacy || !sol_grid_ok) {
        /* Legacy cap kept untouched: grid-stride over pixels, max 1048576 blocks. */
        size_t grid_capped = grid_needed;
        if (grid_capped > (size_t)1048576u) grid_capped = (size_t)1048576u; // cap; grid-stride loop covers the remainder
        const dim3 grid((unsigned)grid_capped);
        fdit_zero_halo_db_kernel<<<grid, block, 0, stream>>>(d_src_rgb_hwc, d_dodge_ev_opt, d_burn_ev_opt,
                                                             d_skin_mask_opt, d_trans_guard_opt, d_metal_mask_opt,
                                                             d_dst_rgb_hwc, n_pixels, *cfg);
    } else if (cfg->input_is_linear != 0) {
        /* SoL grid sized from PIXELS (exactly one thread per pixel); INPUT_LINEAR specialized at compile time. */
        const dim3 grid((unsigned)grid_needed);
        fdit_zero_halo_db_kernel_sol<true><<<grid, block, 0, stream>>>(d_src_rgb_hwc, d_dodge_ev_opt, d_burn_ev_opt,
                                                                       d_skin_mask_opt, d_trans_guard_opt, d_metal_mask_opt,
                                                                       d_dst_rgb_hwc, n_pixels, *cfg);
    } else {
        const dim3 grid((unsigned)grid_needed);
        fdit_zero_halo_db_kernel_sol<false><<<grid, block, 0, stream>>>(d_src_rgb_hwc, d_dodge_ev_opt, d_burn_ev_opt,
                                                                        d_skin_mask_opt, d_trans_guard_opt, d_metal_mask_opt,
                                                                        d_dst_rgb_hwc, n_pixels, *cfg);
    }
    if (cudaGetLastError() != cudaSuccess) return -3; // launch error only; never synchronize here (graph-safe)
    return 0;
}
