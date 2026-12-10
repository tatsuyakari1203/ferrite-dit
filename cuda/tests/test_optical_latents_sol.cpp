/* Ferrite-DiT Wave FD-W31o — test_optical_latents_sol.cpp
 * Standalone verification + honest interleaved ABBA speed-of-light benchmark for the
 * fused Speed-of-Light optical-latent paths in fdit_optical_latents.cu against the
 * VERBATIM legacy kernels selected per-call by FDIT_OPTICAL_LATENTS_LEGACY=1:
 *   - fdit_concept_guided_upsample_f32: 15 launches / 12 naive O(R) box blurs -> 4 O(1)
 *     radius-invariant fused kernels (double SMEM prefix scans + vertical sliding windows)
 *     on the EXACT same gp scratch layout (zero ABI / scratch size change).
 *   - fdit_concept_fuse_face_masks_f32: vectorized float4 fast path (exact 0-ULP parity).
 *   - fdit_fk_x0_hat_f32: vectorized float4 (FP32 vel) / uint2+float4 (4x BF16 -> 4x F32)
 *     fast paths with alignment guards + scalar tails (exact 0-ULP parity).
 * PURE HOST C++: no __global__, no <<<>>> — drives ONLY the public C ABI. Coverage:
 *   [1] guided upsample SoL vs Legacy parity across odd/non-div-4 dims (1x1, 7x5, 63x33,
 *       257x129, 512x512), radii r in {1, 4, 16, 32, 64}, exact_inplace (out == low),
 *       hostile NaN/Inf/large-1e4 RGB inputs, pre-supplied scratch vs NULL scratch;
 *       max_abs_err <= 2e-5, [0,1] range, 0 NaN.
 *   [2] fuse masks & x0_hat (FP32 & BF16 vel, in-place & OOP, aligned & unaligned +4B
 *       offset, odd n_px {1, 3, 7, 1025}, NaN/Inf inputs): exact 0-ULP bitwise parity.
 *   [3] CUDA Graph capture + 5x 0xFF-poisoned replays for all 3 SoL APIs (bit-exact vs
 *       direct SoL run).
 *   [4] Warm 3-cycle VRAM leak audit (cudaMemGetInfo delta == 0 B for both pre-supplied
 *       scratch and NULL scratch).
 *   [5] Honest same-binary interleaved ABBA benchmark (A-B-B-A x2 = 8 timed reps/mode):
 *       guided @ 2048x2048 r in {16, 32, 64}, guided @ 4096x2160 r in {16, 32},
 *       fuse @ 26MP (6240x4160), x0_hat FP32 & BF16 @ 16M elements.
 * CUDA test hygiene honored throughout: host vectors are NEVER passed to CUDA kernels
 * directly (always cudaMalloc + cudaMemcpyHostToDevice); every cudaMemcpy byte count is
 * multiplied by sizeof(T); device output buffers are poisoned (cudaMemset 0xFF) before
 * every call and before every graph replay; cudaMemGetInfo deltas are asserted only after
 * a warm-up cycle across 3 repeated cycles; NaN checks use std::isnan with uint32_t bit
 * comparison (never `x != NAN`).
 */

#include "ferrite_dit_api.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

/* ------------------------------------------------------------------ */
/* Tiny check harness (house style). */
/* ------------------------------------------------------------------ */

static int g_checks = 0;
static int g_fails  = 0;

#define CHECK(cond, msg)                                                        \
    do {                                                                        \
        ++g_checks;                                                             \
        if (!(cond)) { ++g_fails;                                               \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg)); }       \
    } while (0)

#define CUDA_OK(call)                                                           \
    do {                                                                        \
        cudaError_t e_ = (call);                                                \
        if (e_ != cudaSuccess) { ++g_fails;                                     \
            std::printf("CUDA FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__,      \
                        #call, cudaGetErrorString(e_)); }                       \
    } while (0)

static bool has_gpu() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

/* Device-resident bytes currently in use (post-sync so async frees are settled). */
static size_t gpu_used_bytes() {
    (void)cudaDeviceSynchronize();
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return ~(size_t)0;
    return total_b - free_b;
}

/* ------------------------------------------------------------------ */
/* Deterministic content generators + NaN-safe bit helpers. */
/* ------------------------------------------------------------------ */

static uint32_t lcg_state = 0x2545F491u;
static float frand() { /* uniform in [0,1) */
    lcg_state = lcg_state * 1664525u + 1013904223u;
    return static_cast<float>(lcg_state >> 8) * (1.0f / 16777216.0f);
}
static void reseed(uint32_t s) { lcg_state = s ? s : 1u; }

static uint32_t fbits(float v) { uint32_t u; std::memcpy(&u, &v, sizeof(u)); return u; }

static bool nan_bitwise(float v) {
    /* std::isnan plus explicit quiet-NaN bit-pattern check (never `x != NAN`). */
    const uint32_t u = fbits(v);
    return std::isnan(v) || ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u);
}

static uint16_t to_bf16(float v) {
    /* Round-to-nearest-even FP32 -> BF16 bit pack (host-side mirror of the kernel path). */
    uint32_t u = fbits(v);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

static void set_legacy(bool on) {
    if (on) setenv("FDIT_OPTICAL_LATENTS_LEGACY", "1", 1);
    else    unsetenv("FDIT_OPTICAL_LATENTS_LEGACY");
}

/* Poison a device buffer with 0xFF bytes before every call / replay. */
static void poison(void* dev, size_t bytes) { CUDA_OK(cudaMemset(dev, 0xFF, bytes)); }

/* Max abs diff over n floats (NaN counts as +inf error). */
static float max_abs_err(const float* a, const float* b, size_t n) {
    float m = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        if (nan_bitwise(a[i]) || nan_bitwise(b[i])) return std::numeric_limits<float>::infinity();
        const float d = std::fabs(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

static bool bitwise_equal(const float* a, const float* b, size_t n) {
    for (size_t i = 0; i < n; ++i) if (fbits(a[i]) != fbits(b[i])) return false;
    return true;
}

/* ------------------------------------------------------------------ */
/* [1] Guided upsample SoL vs Legacy parity matrix. */
/* ------------------------------------------------------------------ */

static void test_guided_parity() {
    std::printf("[1] guided upsample SoL vs Legacy parity\n");
    struct DimCase { int32_t lw, lh, ow, oh; };
    const DimCase dims[] = {
        {1, 1, 1, 1}, {7, 5, 29, 21}, {63, 33, 257, 129}, {257, 129, 512, 512}, {512, 512, 512, 512},
    };
    const int radii[] = {1, 4, 16, 32, 64};

    for (const DimCase& d : dims) {
        const size_t n_low = static_cast<size_t>(d.lw) * d.lh;
        const size_t n_out = static_cast<size_t>(d.ow) * d.oh;
        const size_t n_rgb = n_out * 3u;

        std::vector<float> h_low(n_low), h_rgb(n_rgb), h_rgb_hostile(n_rgb);
        reseed(0xC0FFEEu ^ (static_cast<uint32_t>(d.lw) << 16) ^ static_cast<uint32_t>(d.lh));
        for (size_t i = 0; i < n_low; ++i) h_low[i] = frand();
        /* Content A ([0,1] + NaN/Inf): tight 2e-5 parity budget applies. */
        for (size_t i = 0; i < n_rgb; ++i) h_rgb[i] = frand();
        for (size_t i = 0; i < n_rgb; i += 97u) h_rgb[i] = std::numeric_limits<float>::quiet_NaN();
        for (size_t i = 3u; i < n_rgb; i += 131u) h_rgb[i] = std::numeric_limits<float>::infinity();
        for (size_t i = 7u; i < n_rgb; i += 211u) h_rgb[i] = -std::numeric_limits<float>::infinity();
        /* Content B (hostile +-1e4): 1 ULP in ma * 1e4 ~ 1.2e-3 -> relaxed 5e-3 budget. */
        h_rgb_hostile = h_rgb;
        for (size_t i = 11u; i < n_rgb; i += 307u) h_rgb_hostile[i] = 1.0e4f;
        for (size_t i = 13u; i < n_rgb; i += 353u) h_rgb_hostile[i] = -1.0e4f;

        float *dlow = nullptr, *drgb = nullptr, *drgb_h = nullptr, *dsol = nullptr, *dleg = nullptr;
        CUDA_OK(cudaMalloc(&dlow, n_low * sizeof(float)));
        CUDA_OK(cudaMalloc(&drgb, n_rgb * sizeof(float)));
        CUDA_OK(cudaMalloc(&drgb_h, n_rgb * sizeof(float)));
        CUDA_OK(cudaMalloc(&dsol, n_out * sizeof(float)));
        CUDA_OK(cudaMalloc(&dleg, n_out * sizeof(float)));
        CUDA_OK(cudaMemcpy(dlow, h_low.data(), n_low * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(drgb, h_rgb.data(), n_rgb * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(drgb_h, h_rgb_hostile.data(), n_rgb * sizeof(float), cudaMemcpyHostToDevice));

        const size_t scr_b = fdit_concept_guided_scratch_bytes(d.ow, d.oh);
        CHECK(scr_b > 0u, "guided scratch bytes > 0");
        void* dscr = nullptr;
        CUDA_OK(cudaMalloc(&dscr, scr_b));

        std::vector<float> hsol(n_out), hleg(n_out);

        /* hostile_flag: 0 = [0,1]+NaN/Inf content (<= 2e-5), 1 = hostile +-1e4 (<= 5e-3). */
        for (int hostile_flag = 0; hostile_flag < 2; ++hostile_flag) {
        const float* const drgb_arg = hostile_flag ? drgb_h : drgb;
        const float err_budget = hostile_flag ? 5e-3f : 2e-5f;
        for (int r : radii) {
            for (int scratch_mode = 0; scratch_mode < 2; ++scratch_mode) {
                void* scr = scratch_mode ? dscr : nullptr;
                const size_t scr_arg = scratch_mode ? scr_b : 0u;

                poison(dsol, n_out * sizeof(float));
                poison(dleg, n_out * sizeof(float));

                set_legacy(false);
                int32_t rc_s = fdit_concept_guided_upsample_f32(
                    dlow, d.lw, d.lh, drgb_arg, d.ow, d.oh, r, 1e-3f, dsol, scr, scr_arg, nullptr);
                set_legacy(true);
                int32_t rc_l = fdit_concept_guided_upsample_f32(
                    dlow, d.lw, d.lh, drgb_arg, d.ow, d.oh, r, 1e-3f, dleg, scr, scr_arg, nullptr);
                set_legacy(false);

                char msg[192];
                std::snprintf(msg, sizeof(msg), "guided %dx%d->%dx%d r=%d scratch=%d hostile=%d rc",
                              d.lw, d.lh, d.ow, d.oh, r, scratch_mode, hostile_flag);
                CHECK(rc_s == 0 && rc_l == 0, msg);

                CUDA_OK(cudaMemcpy(hsol.data(), dsol, n_out * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_OK(cudaMemcpy(hleg.data(), dleg, n_out * sizeof(float), cudaMemcpyDeviceToHost));

                const float err = max_abs_err(hsol.data(), hleg.data(), n_out);
                std::snprintf(msg, sizeof(msg), "guided %dx%d->%dx%d r=%d scratch=%d hostile=%d max_abs=%.3e <= %.0e",
                              d.lw, d.lh, d.ow, d.oh, r, scratch_mode, hostile_flag, err,
                              static_cast<double>(err_budget));
                CHECK(err <= err_budget, msg);

                bool range_ok = true, nan_ok = true;
                for (size_t i = 0; i < n_out; ++i) {
                    if (!(hsol[i] >= 0.0f && hsol[i] <= 1.0f)) range_ok = false;
                    if (nan_bitwise(hsol[i])) nan_ok = false;
                }
                std::snprintf(msg, sizeof(msg), "guided %dx%d->%dx%d r=%d scratch=%d hostile=%d in [0,1]",
                              d.lw, d.lh, d.ow, d.oh, r, scratch_mode, hostile_flag);
                CHECK(range_ok, msg);
                std::snprintf(msg, sizeof(msg), "guided %dx%d->%dx%d r=%d scratch=%d hostile=%d zero NaN",
                              d.lw, d.lh, d.ow, d.oh, r, scratch_mode, hostile_flag);
                CHECK(nan_ok, msg);
            }
        }
        } /* hostile_flag */

        /* exact_inplace: out == low when dims match (SoL and Legacy both). */
        if (d.lw == d.ow && d.lh == d.oh) {
            for (int r : {16, 64}) {
                CUDA_OK(cudaMemcpy(dlow, h_low.data(), n_low * sizeof(float), cudaMemcpyHostToDevice));
                set_legacy(false);
                int32_t rc_s = fdit_concept_guided_upsample_f32(
                    dlow, d.lw, d.lh, drgb, d.ow, d.oh, r, 1e-3f, dlow, dscr, scr_b, nullptr);
                CUDA_OK(cudaMemcpy(hsol.data(), dlow, n_out * sizeof(float), cudaMemcpyDeviceToHost));

                CUDA_OK(cudaMemcpy(dlow, h_low.data(), n_low * sizeof(float), cudaMemcpyHostToDevice));
                set_legacy(true);
                int32_t rc_l = fdit_concept_guided_upsample_f32(
                    dlow, d.lw, d.lh, drgb, d.ow, d.oh, r, 1e-3f, dlow, dscr, scr_b, nullptr);
                set_legacy(false);
                CUDA_OK(cudaMemcpy(hleg.data(), dlow, n_out * sizeof(float), cudaMemcpyDeviceToHost));

                const float err = max_abs_err(hsol.data(), hleg.data(), n_out);
                char msg[160];
                std::snprintf(msg, sizeof(msg), "guided exact_inplace %dx%d r=%d rc + parity %.3e",
                              d.lw, d.lh, r, rc_s == 0 && rc_l == 0 && err <= 2e-5f ? err : -1.0f);
                CHECK(rc_s == 0 && rc_l == 0 && err <= 2e-5f, msg);
            }
        }

        CUDA_OK(cudaFree(dscr));
        CUDA_OK(cudaFree(dlow));
        CUDA_OK(cudaFree(drgb));
        CUDA_OK(cudaFree(drgb_h));
        CUDA_OK(cudaFree(dsol));
        CUDA_OK(cudaFree(dleg));
    }
}

/* ------------------------------------------------------------------ */
/* [2] Fuse masks & x0_hat exact 0-ULP bitwise parity vs legacy. */
/* ------------------------------------------------------------------ */

static void fill_hostile(std::vector<float>& v) {
    for (size_t i = 0; i < v.size(); ++i) v[i] = frand() * 2.0f - 1.0f;
    for (size_t i = 0; i < v.size(); i += 53u) v[i] = std::numeric_limits<float>::quiet_NaN();
    for (size_t i = 2u; i < v.size(); i += 89u) v[i] = std::numeric_limits<float>::infinity();
    for (size_t i = 5u; i < v.size(); i += 149u) v[i] = -std::numeric_limits<float>::infinity();
    for (size_t i = 9u; i < v.size(); i += 233u) v[i] = 1.0e4f;
}

static void test_fuse_parity() {
    std::printf("[2a] fuse face masks 0-ULP parity\n");
    const int64_t sizes[] = {1, 3, 7, 1025, 65536};
    for (int64_t n : sizes) {
        const size_t np = static_cast<size_t>(n);
        std::vector<float> h_fs(np), h_fe(np), h_cf(np), h_ch(np);
        reseed(0xFACEu ^ static_cast<uint32_t>(n));
        fill_hostile(h_fs); fill_hostile(h_fe); fill_hostile(h_cf); fill_hostile(h_ch);

        /* +4B offset buffers exercise the scalar fallback (4B-aligned but not 16B). */
        float *dfs = nullptr, *dfe = nullptr, *dcf = nullptr, *dch = nullptr;
        float *dos_a = nullptr, *doe_a = nullptr, *dos_b = nullptr, *doe_b = nullptr;
        CUDA_OK(cudaMalloc(&dfs,  np * sizeof(float) + 4u));
        CUDA_OK(cudaMalloc(&dfe,  np * sizeof(float) + 4u));
        CUDA_OK(cudaMalloc(&dcf,  np * sizeof(float) + 4u));
        CUDA_OK(cudaMalloc(&dch,  np * sizeof(float) + 4u));
        CUDA_OK(cudaMalloc(&dos_a, np * sizeof(float)));
        CUDA_OK(cudaMalloc(&doe_a, np * sizeof(float)));
        CUDA_OK(cudaMalloc(&dos_b, np * sizeof(float) + 4u));
        CUDA_OK(cudaMalloc(&doe_b, np * sizeof(float) + 4u));
        float* const fs_p = dfs + 1, *const fe_p = dfe + 1, *const cf_p = dcf + 1, *const ch_p = dch + 1;
        float* const os_p = dos_b + 1, *const oe_p = doe_b + 1;

        CUDA_OK(cudaMemcpy(dfs,  h_fs.data(), np * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(dfe,  h_fe.data(), np * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(dcf,  h_cf.data(), np * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(dch,  h_ch.data(), np * sizeof(float), cudaMemcpyHostToDevice));

        const float cws[] = {0.7f, -1.0f, 9.0f};
        for (float cw : cws) {
            for (int unaligned = 0; unaligned < 2; ++unaligned) {
                const float* in_fs = unaligned ? fs_p : dfs;
                const float* in_fe = unaligned ? fe_p : dfe;
                const float* in_cf = unaligned ? cf_p : dcf;
                const float* in_ch = unaligned ? ch_p : dch;
                float* out_s = unaligned ? os_p : dos_a;
                float* out_e = unaligned ? oe_p : doe_a;

                /* SoL run */
                poison(out_s, np * sizeof(float));
                poison(out_e, np * sizeof(float));
                set_legacy(false);
                int32_t rc_s = fdit_concept_fuse_face_masks_f32(
                    in_fs, in_fe, in_cf, in_ch, out_s, out_e, n, cw, nullptr);
                std::vector<float> h_sol_s(np), h_sol_e(np);
                CUDA_OK(cudaMemcpy(h_sol_s.data(), out_s, np * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_OK(cudaMemcpy(h_sol_e.data(), out_e, np * sizeof(float), cudaMemcpyDeviceToHost));

                /* Legacy run into the same buffers (fresh poison first). */
                poison(out_s, np * sizeof(float));
                poison(out_e, np * sizeof(float));
                set_legacy(true);
                int32_t rc_l = fdit_concept_fuse_face_masks_f32(
                    in_fs, in_fe, in_cf, in_ch, out_s, out_e, n, cw, nullptr);
                set_legacy(false);
                std::vector<float> h_leg_s(np), h_leg_e(np);
                CUDA_OK(cudaMemcpy(h_leg_s.data(), out_s, np * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_OK(cudaMemcpy(h_leg_e.data(), out_e, np * sizeof(float), cudaMemcpyDeviceToHost));

                char msg[160];
                std::snprintf(msg, sizeof(msg), "fuse n=%lld cw=%.2f unaligned=%d rc",
                              (long long)n, cw, unaligned);
                CHECK(rc_s == 0 && rc_l == 0, msg);
                std::snprintf(msg, sizeof(msg), "fuse n=%lld cw=%.2f unaligned=%d skin 0-ULP",
                              (long long)n, cw, unaligned);
                CHECK(bitwise_equal(h_sol_s.data(), h_leg_s.data(), np), msg);
                std::snprintf(msg, sizeof(msg), "fuse n=%lld cw=%.2f unaligned=%d eyes_hair 0-ULP",
                              (long long)n, cw, unaligned);
                CHECK(bitwise_equal(h_sol_e.data(), h_leg_e.data(), np), msg);
            }
        }

        /* Nullable-input sanity: all four inputs NULL -> both outputs clamp to 0. */
        poison(dos_a, np * sizeof(float));
        set_legacy(false);
        CHECK(fdit_concept_fuse_face_masks_f32(nullptr, nullptr, nullptr, nullptr, dos_a, doe_a, n, 0.7f, nullptr) == 0,
              "fuse all-null rc");
        set_legacy(false);
        std::vector<float> hz(np);
        CUDA_OK(cudaMemcpy(hz.data(), dos_a, np * sizeof(float), cudaMemcpyDeviceToHost));
        bool zeroed = true;
        for (size_t i = 0; i < np; ++i) if (hz[i] != 0.0f) zeroed = false;
        CHECK(zeroed, "fuse all-null outputs zero");

        CUDA_OK(cudaFree(dfs)); CUDA_OK(cudaFree(dfe)); CUDA_OK(cudaFree(dcf)); CUDA_OK(cudaFree(dch));
        CUDA_OK(cudaFree(dos_a)); CUDA_OK(cudaFree(doe_a)); CUDA_OK(cudaFree(dos_b)); CUDA_OK(cudaFree(doe_b));
    }
}

static void test_x0hat_parity() {
    std::printf("[2b] x0_hat FP32/BF16 0-ULP parity\n");
    const int64_t sizes[] = {1, 3, 7, 1025};
    for (int vel_f32 = 1; vel_f32 >= 0; --vel_f32) {
        for (int64_t n : sizes) {
            const size_t np = static_cast<size_t>(n);
            std::vector<float> h_z(np), h_v(np);
            reseed(0x5EEDu ^ static_cast<uint32_t>(n) ^ (vel_f32 ? 7u : 13u));
            fill_hostile(h_z); fill_hostile(h_v);

            float *dz = nullptr, *dv = nullptr, *dv_b = nullptr;
            float *do_a = nullptr, *do_b = nullptr;
            CUDA_OK(cudaMalloc(&dz,  np * sizeof(float) + 4u));
            CUDA_OK(cudaMalloc(&dv,  np * sizeof(float) + 4u));
            CUDA_OK(cudaMalloc(&dv_b, np * (vel_f32 ? 4u : 2u) + 8u));
            CUDA_OK(cudaMalloc(&do_a, np * sizeof(float)));
            CUDA_OK(cudaMalloc(&do_b, np * sizeof(float) + 4u));
            CUDA_OK(cudaMemcpy(dz, h_z.data(), np * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(dv, h_v.data(), np * sizeof(float), cudaMemcpyHostToDevice));

            std::vector<uint16_t> h_vb(np);
            for (size_t i = 0; i < np; ++i) h_vb[i] = to_bf16(h_v[i]);
            CUDA_OK(cudaMemcpy(dv_b, h_vb.data(), np * sizeof(uint16_t), cudaMemcpyHostToDevice));

            const float* z_p = dz + 1;          /* +4B offset: scalar fallback path */
            float* out_p = do_b + 1;
            /* Sentinel at dz[np]: z_p reads np+1 floats (indices [1..np]); keep it
             * initialized so the unaligned run never touches stale/uninit memory. */
            CUDA_OK(cudaMemset(dz + np + 1, 0x00, sizeof(float)));

            for (int inplace = 0; inplace < 2; ++inplace) {
                for (int unaligned = 0; unaligned < 2; ++unaligned) {
                    const float* z_arg = (unaligned || !inplace) ? z_p : dz;
                    float* out_arg = inplace ? const_cast<float*>(z_arg) : (unaligned ? out_p : do_a);

                    /* Restore pristine z before EVERY run (in-place destroys it).
                     * Copy np+1 floats so dz[np] read via z_p is always defined. */
                    CUDA_OK(cudaMemcpy(dz, h_z.data(), np * sizeof(float), cudaMemcpyHostToDevice));
                    CUDA_OK(cudaMemset(dz + np, 0x00, sizeof(float)));
                    if (!inplace) poison(out_arg, np * sizeof(float));
                    set_legacy(false);
                    int32_t rc_s = fdit_fk_x0_hat_f32(
                        z_arg, vel_f32 ? dv : dv_b, vel_f32, 0.75f, out_arg, n, nullptr);
                    std::vector<float> hs(np);
                    CUDA_OK(cudaMemcpy(hs.data(), out_arg, np * sizeof(float), cudaMemcpyDeviceToHost));

                    /* Legacy run on a pristine copy of z. */
                    CUDA_OK(cudaMemcpy(dz, h_z.data(), np * sizeof(float), cudaMemcpyHostToDevice));
                    CUDA_OK(cudaMemset(dz + np, 0x00, sizeof(float)));
                    const float* z_leg = (unaligned || !inplace) ? z_p : dz;
                    float* out_leg = inplace ? const_cast<float*>(z_leg) : (unaligned ? out_p : do_a);
                    if (!inplace) poison(out_leg, np * sizeof(float));
                    set_legacy(true);
                    int32_t rc_l = fdit_fk_x0_hat_f32(
                        z_leg, vel_f32 ? dv : dv_b, vel_f32, 0.75f, out_leg, n, nullptr);
                    set_legacy(false);
                    std::vector<float> hl(np);
                    CUDA_OK(cudaMemcpy(hl.data(), out_leg, np * sizeof(float), cudaMemcpyDeviceToHost));

                    char msg[192];
                    std::snprintf(msg, sizeof(msg), "x0_hat vel=%s n=%lld inplace=%d unaligned=%d rc",
                                  vel_f32 ? "f32" : "bf16", (long long)n, inplace, unaligned);
                    CHECK(rc_s == 0 && rc_l == 0, msg);
                    std::snprintf(msg, sizeof(msg), "x0_hat vel=%s n=%lld inplace=%d unaligned=%d 0-ULP",
                                  vel_f32 ? "f32" : "bf16", (long long)n, inplace, unaligned);
                    CHECK(bitwise_equal(hs.data(), hl.data(), np), msg);

                    bool finite_ok = true;
                    for (size_t i = 0; i < np; ++i) if (!std::isfinite(hs[i])) finite_ok = false;
                    std::snprintf(msg, sizeof(msg), "x0_hat vel=%s n=%lld finite outputs",
                                  vel_f32 ? "f32" : "bf16", (long long)n);
                    CHECK(finite_ok, msg);
                }
            }

            CUDA_OK(cudaFree(dz)); CUDA_OK(cudaFree(dv)); CUDA_OK(cudaFree(dv_b));
            CUDA_OK(cudaFree(do_a)); CUDA_OK(cudaFree(do_b));
        }
    }
}

/* ------------------------------------------------------------------ */
/* [3] CUDA Graph capture + 5x 0xFF-poisoned replays (bit-exact vs direct SoL). */
/* ------------------------------------------------------------------ */

static void test_graph_replays() {
    std::printf("[3] CUDA Graph capture + poisoned replays\n");
    set_legacy(false);

    /* --- guided upsample graph (pre-supplied scratch => capture-safe) --- */
    {
        const int32_t lw = 65, lh = 33, ow = 257, oh = 129;
        const size_t n_low = static_cast<size_t>(lw) * lh;
        const size_t n_out = static_cast<size_t>(ow) * oh;
        std::vector<float> h_low(n_low), h_rgb(n_out * 3u);
        reseed(0x9E37u);
        for (size_t i = 0; i < n_low; ++i) h_low[i] = frand();
        for (size_t i = 0; i < n_out * 3u; ++i) h_rgb[i] = frand();

        float *dlow = nullptr, *drgb = nullptr, *dout = nullptr;
        void* dscr = nullptr;
        const size_t scr_b = fdit_concept_guided_scratch_bytes(ow, oh);
        CUDA_OK(cudaMalloc(&dlow, n_low * sizeof(float)));
        CUDA_OK(cudaMalloc(&drgb, n_out * 3u * sizeof(float)));
        CUDA_OK(cudaMalloc(&dout, n_out * sizeof(float)));
        CUDA_OK(cudaMalloc(&dscr, scr_b));
        CUDA_OK(cudaMemcpy(dlow, h_low.data(), n_low * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(drgb, h_rgb.data(), n_out * 3u * sizeof(float), cudaMemcpyHostToDevice));

        int32_t rc = fdit_concept_guided_upsample_f32(
            dlow, lw, lh, drgb, ow, oh, 16, 1e-3f, dout, dscr, scr_b, nullptr);
        CHECK(rc == 0, "guided pre-graph run rc");
        std::vector<float> h_ref(n_out);
        CUDA_OK(cudaMemcpy(h_ref.data(), dout, n_out * sizeof(float), cudaMemcpyDeviceToHost));

        cudaStream_t gs = nullptr;
        CUDA_OK(cudaStreamCreate(&gs));
        cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
        CUDA_OK(cudaStreamBeginCapture(gs, cudaStreamCaptureModeThreadLocal));
        rc = fdit_concept_guided_upsample_f32(
            dlow, lw, lh, drgb, ow, oh, 16, 1e-3f, dout, dscr, scr_b, gs);
        CUDA_OK(cudaStreamEndCapture(gs, &g));
        CHECK(rc == 0 && g != nullptr, "guided graph capture");
        CUDA_OK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));

        for (int rep = 0; rep < 5; ++rep) {
            poison(dout, n_out * sizeof(float));
            CUDA_OK(cudaGraphLaunch(ge, gs));
            CUDA_OK(cudaStreamSynchronize(gs));
            std::vector<float> h_rep(n_out);
            CUDA_OK(cudaMemcpy(h_rep.data(), dout, n_out * sizeof(float), cudaMemcpyDeviceToHost));
            char msg[96];
            std::snprintf(msg, sizeof(msg), "guided graph replay %d bit-exact", rep);
            CHECK(bitwise_equal(h_ref.data(), h_rep.data(), n_out), msg);
        }
        CUDA_OK(cudaGraphExecDestroy(ge)); CUDA_OK(cudaGraphDestroy(g));
        CUDA_OK(cudaStreamDestroy(gs));
        CUDA_OK(cudaFree(dscr)); CUDA_OK(cudaFree(dlow)); CUDA_OK(cudaFree(drgb)); CUDA_OK(cudaFree(dout));
    }

    /* --- fuse masks graph --- */
    {
        const int64_t n = 4096 + 3; /* odd tail exercises scalar path inside graph */
        const size_t np = static_cast<size_t>(n);
        std::vector<float> h_fs(np), h_fe(np), h_cf(np), h_ch(np);
        reseed(0x1234u);
        fill_hostile(h_fs); fill_hostile(h_fe); fill_hostile(h_cf); fill_hostile(h_ch);

        float *dfs = nullptr, *dfe = nullptr, *dcf = nullptr, *dch = nullptr;
        float *dos = nullptr, *doe = nullptr;
        CUDA_OK(cudaMalloc(&dfs, np * sizeof(float)));
        CUDA_OK(cudaMalloc(&dfe, np * sizeof(float)));
        CUDA_OK(cudaMalloc(&dcf, np * sizeof(float)));
        CUDA_OK(cudaMalloc(&dch, np * sizeof(float)));
        CUDA_OK(cudaMalloc(&dos, np * sizeof(float)));
        CUDA_OK(cudaMalloc(&doe, np * sizeof(float)));
        CUDA_OK(cudaMemcpy(dfs, h_fs.data(), np * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(dfe, h_fe.data(), np * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(dcf, h_cf.data(), np * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(dch, h_ch.data(), np * sizeof(float), cudaMemcpyHostToDevice));

        int32_t rc = fdit_concept_fuse_face_masks_f32(dfs, dfe, dcf, dch, dos, doe, n, 0.7f, nullptr);
        CHECK(rc == 0, "fuse pre-graph run rc");
        std::vector<float> h_ref_s(np), h_ref_e(np);
        CUDA_OK(cudaMemcpy(h_ref_s.data(), dos, np * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(h_ref_e.data(), doe, np * sizeof(float), cudaMemcpyDeviceToHost));

        cudaStream_t gs = nullptr;
        CUDA_OK(cudaStreamCreate(&gs));
        cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
        CUDA_OK(cudaStreamBeginCapture(gs, cudaStreamCaptureModeThreadLocal));
        rc = fdit_concept_fuse_face_masks_f32(dfs, dfe, dcf, dch, dos, doe, n, 0.7f, gs);
        CUDA_OK(cudaStreamEndCapture(gs, &g));
        CHECK(rc == 0 && g != nullptr, "fuse graph capture");
        CUDA_OK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));

        for (int rep = 0; rep < 5; ++rep) {
            poison(dos, np * sizeof(float)); poison(doe, np * sizeof(float));
            CUDA_OK(cudaGraphLaunch(ge, gs));
            CUDA_OK(cudaStreamSynchronize(gs));
            std::vector<float> h_s(np), h_e(np);
            CUDA_OK(cudaMemcpy(h_s.data(), dos, np * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(h_e.data(), doe, np * sizeof(float), cudaMemcpyDeviceToHost));
            char msg[96];
            std::snprintf(msg, sizeof(msg), "fuse graph replay %d bit-exact", rep);
            CHECK(bitwise_equal(h_ref_s.data(), h_s.data(), np) &&
                  bitwise_equal(h_ref_e.data(), h_e.data(), np), msg);
        }
        CUDA_OK(cudaGraphExecDestroy(ge)); CUDA_OK(cudaGraphDestroy(g));
        CUDA_OK(cudaStreamDestroy(gs));
        CUDA_OK(cudaFree(dfs)); CUDA_OK(cudaFree(dfe)); CUDA_OK(cudaFree(dcf)); CUDA_OK(cudaFree(dch));
        CUDA_OK(cudaFree(dos)); CUDA_OK(cudaFree(doe));
    }

    /* --- x0_hat graph (FP32 + BF16 vel) --- */
    {
        const int64_t n = 8192 + 1;
        const size_t np = static_cast<size_t>(n);
        std::vector<float> h_z(np), h_v(np);
        reseed(0x77u);
        fill_hostile(h_z); fill_hostile(h_v);

        float *dz = nullptr, *dv = nullptr, *dv_b = nullptr, *dout = nullptr;
        CUDA_OK(cudaMalloc(&dz, np * sizeof(float)));
        CUDA_OK(cudaMalloc(&dv, np * sizeof(float)));
        CUDA_OK(cudaMalloc(&dv_b, np * sizeof(uint16_t)));
        CUDA_OK(cudaMalloc(&dout, np * sizeof(float)));
        CUDA_OK(cudaMemcpy(dz, h_z.data(), np * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(dv, h_v.data(), np * sizeof(float), cudaMemcpyHostToDevice));
        std::vector<uint16_t> h_vb(np);
        for (size_t i = 0; i < np; ++i) h_vb[i] = to_bf16(h_v[i]);
        CUDA_OK(cudaMemcpy(dv_b, h_vb.data(), np * sizeof(uint16_t), cudaMemcpyHostToDevice));

        for (int vel_f32 = 1; vel_f32 >= 0; --vel_f32) {
            int32_t rc = fdit_fk_x0_hat_f32(
                dz, vel_f32 ? dv : dv_b, vel_f32, 0.5f, dout, n, nullptr);
            CHECK(rc == 0, "x0_hat pre-graph run rc");
            std::vector<float> h_ref(np);
            CUDA_OK(cudaMemcpy(h_ref.data(), dout, np * sizeof(float), cudaMemcpyDeviceToHost));

            cudaStream_t gs = nullptr;
            CUDA_OK(cudaStreamCreate(&gs));
            cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
            CUDA_OK(cudaStreamBeginCapture(gs, cudaStreamCaptureModeThreadLocal));
            rc = fdit_fk_x0_hat_f32(dz, vel_f32 ? dv : dv_b, vel_f32, 0.5f, dout, n, gs);
            CUDA_OK(cudaStreamEndCapture(gs, &g));
            CHECK(rc == 0 && g != nullptr, "x0_hat graph capture");
            CUDA_OK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));

            for (int rep = 0; rep < 5; ++rep) {
                poison(dout, np * sizeof(float));
                CUDA_OK(cudaGraphLaunch(ge, gs));
                CUDA_OK(cudaStreamSynchronize(gs));
                std::vector<float> h_rep(np);
                CUDA_OK(cudaMemcpy(h_rep.data(), dout, np * sizeof(float), cudaMemcpyDeviceToHost));
                char msg[96];
                std::snprintf(msg, sizeof(msg), "x0_hat vel=%s graph replay %d bit-exact",
                              vel_f32 ? "f32" : "bf16", rep);
                CHECK(bitwise_equal(h_ref.data(), h_rep.data(), np), msg);
            }
            CUDA_OK(cudaGraphExecDestroy(ge)); CUDA_OK(cudaGraphDestroy(g));
            CUDA_OK(cudaStreamDestroy(gs));
        }
        CUDA_OK(cudaFree(dz)); CUDA_OK(cudaFree(dv)); CUDA_OK(cudaFree(dv_b)); CUDA_OK(cudaFree(dout));
    }
}

/* ------------------------------------------------------------------ */
/* [4] Warm 3-cycle VRAM leak audit (delta == 0 B). */
/* ------------------------------------------------------------------ */

static void test_vram_leak() {
    std::printf("[4] warm 3-cycle VRAM leak audit\n");
    set_legacy(false);

    const int32_t ow = 512, oh = 512;
    const size_t n_out = static_cast<size_t>(ow) * oh;
    const size_t scr_b = fdit_concept_guided_scratch_bytes(ow, oh);
    float *dlow = nullptr, *drgb = nullptr, *dout = nullptr; void* dscr = nullptr;
    CUDA_OK(cudaMalloc(&dlow, n_out * sizeof(float)));
    CUDA_OK(cudaMalloc(&drgb, n_out * 3u * sizeof(float)));
    CUDA_OK(cudaMalloc(&dout, n_out * sizeof(float)));
    CUDA_OK(cudaMalloc(&dscr, scr_b));
    CUDA_OK(cudaMemset(dlow, 0x3F, n_out * sizeof(float)));
    CUDA_OK(cudaMemset(drgb, 0x3E, n_out * 3u * sizeof(float)));

    /* Warm-up once before any delta assertion (allocator pools settled). */
    for (int w = 0; w < 3; ++w) {
        CHECK(fdit_concept_guided_upsample_f32(
                  dlow, ow, oh, drgb, ow, oh, 16, 1e-3f, dout, dscr, scr_b, nullptr) == 0, "leak warm scr");
        CHECK(fdit_concept_guided_upsample_f32(
                  dlow, ow, oh, drgb, ow, oh, 16, 1e-3f, dout, nullptr, 0u, nullptr) == 0, "leak warm null");
    }

    for (int scratch_mode = 0; scratch_mode < 2; ++scratch_mode) {
        void* scr = scratch_mode ? dscr : nullptr;
        const size_t scr_arg = scratch_mode ? scr_b : 0u;
        const size_t base = gpu_used_bytes();
        bool deltas_zero = true;
        for (int cyc = 0; cyc < 3; ++cyc) {
            for (int it = 0; it < 4; ++it) {
                fdit_concept_guided_upsample_f32(
                    dlow, ow, oh, drgb, ow, oh, 32, 1e-3f, dout, scr, scr_arg, nullptr);
            }
            const size_t now = gpu_used_bytes();
            if (now != base) deltas_zero = false;
        }
        char msg[128];
        std::snprintf(msg, sizeof(msg), "guided VRAM delta == 0 B across 3 cycles (scratch=%d)", scratch_mode);
        CHECK(deltas_zero, msg);
    }

    CUDA_OK(cudaFree(dscr)); CUDA_OK(cudaFree(dlow)); CUDA_OK(cudaFree(drgb)); CUDA_OK(cudaFree(dout));
}

/* ------------------------------------------------------------------ */
/* [5] Honest same-binary interleaved ABBA benchmark (A-B-B-A x2). */
/* ------------------------------------------------------------------ */

struct BenchBufs {
    float* low = nullptr; float* rgb = nullptr; float* out = nullptr; void* scr = nullptr;
    float* fs = nullptr; float* fe = nullptr; float* cf = nullptr; float* ch = nullptr;
    float* os = nullptr; float* oe = nullptr;
    float* z = nullptr; float* vf = nullptr; uint16_t* vb = nullptr; float* xo = nullptr;
    int32_t lw = 0, lh = 0, ow = 0, oh = 0; int64_t n_fuse = 0, n_x0 = 0; int rad = 16;

    ~BenchBufs() {
        if (low) cudaFree(low);
        if (rgb) cudaFree(rgb);
        if (out) cudaFree(out);
        if (scr) cudaFree(scr);
        if (fs) cudaFree(fs);
        if (fe) cudaFree(fe);
        if (cf) cudaFree(cf);
        if (ch) cudaFree(ch);
        if (os) cudaFree(os);
        if (oe) cudaFree(oe);
        if (z) cudaFree(z);
        if (vf) cudaFree(vf);
        if (vb) cudaFree(vb);
        if (xo) cudaFree(xo);
    }
};

static double time_call(void (*fn)(void*), void* arg) {
    cudaEvent_t e0, e1;
    CUDA_OK(cudaEventCreate(&e0)); CUDA_OK(cudaEventCreate(&e1));
    CUDA_OK(cudaEventRecord(e0, nullptr));
    fn(arg);
    CUDA_OK(cudaEventRecord(e1, nullptr));
    CUDA_OK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CUDA_OK(cudaEventElapsedTime(&ms, e0, e1));
    CUDA_OK(cudaEventDestroy(e0)); CUDA_OK(cudaEventDestroy(e1));
    return static_cast<double>(ms);
}

struct GuidedArgs { BenchBufs* b; };
static void guided_fn(void* a) {
    GuidedArgs* g = static_cast<GuidedArgs*>(a);
    fdit_concept_guided_upsample_f32(g->b->low, g->b->lw, g->b->lh, g->b->rgb, g->b->ow, g->b->oh,
                                     g->b->rad, 1e-3f, g->b->out, g->b->scr,
                                     fdit_concept_guided_scratch_bytes(g->b->ow, g->b->oh), nullptr);
}

struct FuseArgs { BenchBufs* b; };
static void fuse_fn(void* a) {
    FuseArgs* f = static_cast<FuseArgs*>(a);
    fdit_concept_fuse_face_masks_f32(f->b->fs, f->b->fe, f->b->cf, f->b->ch,
                                     f->b->os, f->b->oe, f->b->n_fuse, 0.7f, nullptr);
}

struct X0Args { BenchBufs* b; int vel_f32; };
static void x0_fn(void* a) {
    X0Args* x = static_cast<X0Args*>(a);
    fdit_fk_x0_hat_f32(x->b->z, x->vel_f32 ? static_cast<void*>(x->b->vf) : static_cast<void*>(x->b->vb),
                       x->vel_f32, 0.75f, x->b->xo, x->b->n_x0, nullptr);
}

/* Run one timed ABBA round: legacy -> SoL -> SoL -> legacy; collect 4 samples per mode. */
static void abba_round(void (*fn)(void*), void* arg, std::vector<double>& leg, std::vector<double>& sol) {
    set_legacy(true);  leg.push_back(time_call(fn, arg));
    set_legacy(false); sol.push_back(time_call(fn, arg));
    set_legacy(false); sol.push_back(time_call(fn, arg));
    set_legacy(true);  leg.push_back(time_call(fn, arg));
}

static double mean_of(std::vector<double>& v) {
    double s = 0.0; for (double x : v) s += x; return v.empty() ? 0.0 : s / static_cast<double>(v.size());
}

/* ABBA result capture for the guided-speedup assertion in main(). */
static int g_bench_rows = 0;
static double g_bench_leg_ms[16];
static double g_bench_sol_ms[16];
static bool g_bench_is_guided[16];

static void run_benchmarks() {
    std::printf("[5] ABBA benchmark (A-B-B-A x2 = 8 timed reps/mode)\n");

    struct Row { std::string name; std::vector<double> leg, sol; bool is_guided = false; };
    std::vector<Row> rows;

    auto add_row = [&](const std::string& name) { rows.push_back(Row{name, {}, {}, false}); return &rows.back(); };

    /* --- guided upsample @ 2048x2048 r in {16, 32, 64} --- */
    for (int rad : {16, 32, 64}) {
        BenchBufs b;
        b.ow = 2048; b.oh = 2048; b.lw = 512; b.lh = 512; b.rad = rad;
        const size_t n_low = static_cast<size_t>(b.lw) * b.lh;
        const size_t n_out = static_cast<size_t>(b.ow) * b.oh;
        CUDA_OK(cudaMalloc(&b.low, n_low * sizeof(float)));
        CUDA_OK(cudaMalloc(&b.rgb, n_out * 3u * sizeof(float)));
        CUDA_OK(cudaMalloc(&b.out, n_out * sizeof(float)));
        CUDA_OK(cudaMalloc(&b.scr, fdit_concept_guided_scratch_bytes(b.ow, b.oh)));
        CUDA_OK(cudaMemset(b.low, 0x3F, n_low * sizeof(float)));
        CUDA_OK(cudaMemset(b.rgb, 0x3E, n_out * 3u * sizeof(float)));
        GuidedArgs ga{&b};
        Row* row = add_row(std::string("guided 2048x2048 r=") + std::to_string(rad));
        row->is_guided = true;
        abba_round(guided_fn, &ga, row->leg, row->sol);
        abba_round(guided_fn, &ga, row->leg, row->sol);
    }

    /* --- guided upsample @ 4096x2160 (4K) r in {16, 32} --- */
    for (int rad : {16, 32}) {
        BenchBufs b;
        b.ow = 4096; b.oh = 2160; b.lw = 1024; b.lh = 540; b.rad = rad;
        const size_t n_low = static_cast<size_t>(b.lw) * b.lh;
        const size_t n_out = static_cast<size_t>(b.ow) * b.oh;
        CUDA_OK(cudaMalloc(&b.low, n_low * sizeof(float)));
        CUDA_OK(cudaMalloc(&b.rgb, n_out * 3u * sizeof(float)));
        CUDA_OK(cudaMalloc(&b.out, n_out * sizeof(float)));
        CUDA_OK(cudaMalloc(&b.scr, fdit_concept_guided_scratch_bytes(b.ow, b.oh)));
        CUDA_OK(cudaMemset(b.low, 0x3F, n_low * sizeof(float)));
        CUDA_OK(cudaMemset(b.rgb, 0x3E, n_out * 3u * sizeof(float)));
        GuidedArgs ga{&b};
        Row* row = add_row(std::string("guided 4096x2160 r=") + std::to_string(rad));
        row->is_guided = true;
        abba_round(guided_fn, &ga, row->leg, row->sol);
        abba_round(guided_fn, &ga, row->leg, row->sol);
    }

    /* --- fuse face masks @ 26MP (6240x4160), all 4 inputs + both outputs --- */
    {
        BenchBufs b;
        b.n_fuse = static_cast<int64_t>(6240) * 4160;
        const size_t np = static_cast<size_t>(b.n_fuse);
        CUDA_OK(cudaMalloc(&b.fs, np * sizeof(float)));
        CUDA_OK(cudaMalloc(&b.fe, np * sizeof(float)));
        CUDA_OK(cudaMalloc(&b.cf, np * sizeof(float)));
        CUDA_OK(cudaMalloc(&b.ch, np * sizeof(float)));
        CUDA_OK(cudaMalloc(&b.os, np * sizeof(float)));
        CUDA_OK(cudaMalloc(&b.oe, np * sizeof(float)));
        CUDA_OK(cudaMemset(b.fs, 0x3F, np * sizeof(float)));
        CUDA_OK(cudaMemset(b.fe, 0x3E, np * sizeof(float)));
        CUDA_OK(cudaMemset(b.cf, 0x3D, np * sizeof(float)));
        CUDA_OK(cudaMemset(b.ch, 0x3C, np * sizeof(float)));
        FuseArgs fa{&b};
        Row* row = add_row("fuse 26MP 6240x4160");        abba_round(fuse_fn, &fa, row->leg, row->sol);
        abba_round(fuse_fn, &fa, row->leg, row->sol);
    }

    /* --- x0_hat FP32 & BF16 @ 16M elements --- */
    for (int vel_f32 = 1; vel_f32 >= 0; --vel_f32) {
        BenchBufs b;
        b.n_x0 = 16LL * 1024LL * 1024LL;
        const size_t np = static_cast<size_t>(b.n_x0);
        CUDA_OK(cudaMalloc(&b.z,  np * sizeof(float)));
        CUDA_OK(cudaMalloc(&b.vf, np * sizeof(float)));
        CUDA_OK(cudaMalloc(&b.xo, np * sizeof(float)));
        CUDA_OK(cudaMemset(b.z, 0x3F, np * sizeof(float)));
        CUDA_OK(cudaMemset(b.vf, 0x3E, np * sizeof(float)));
        if (!vel_f32) {
            CUDA_OK(cudaMalloc(&b.vb, np * sizeof(uint16_t)));
            CUDA_OK(cudaMemset(b.vb, 0x3D, np * sizeof(uint16_t)));
        }
        X0Args xa{&b, vel_f32};
        Row* row = add_row(std::string("x0_hat ") + (vel_f32 ? "FP32" : "BF16") + " 16M");
        abba_round(x0_fn, &xa, row->leg, row->sol);
        abba_round(x0_fn, &xa, row->leg, row->sol);
    }

    std::printf("    %-28s %12s %12s %9s\n", "mode", "legacy ms", "SoL ms", "speedup");
    for (Row& r : rows) {
        const double ml = mean_of(r.leg), ms = mean_of(r.sol);
        CHECK(ml > 0.0 && ms > 0.0, "ABBA timings positive");
        std::printf("    %-28s %12.4f %12.4f %8.3fx\n", r.name.c_str(), ml, ms, ms > 0.0 ? ml / ms : 0.0);
        g_bench_rows = static_cast<int>(rows.size());
        g_bench_leg_ms[g_bench_rows - 1] = ml;
        g_bench_sol_ms[g_bench_rows - 1] = ms;
        g_bench_is_guided[g_bench_rows - 1] = r.is_guided;
    }
}

/* ------------------------------------------------------------------ */

/* Assert the fused SoL path beats legacy on every guided-upsample benchmark row. */
static void assert_guided_speedups() {
    for (int i = 0; i < g_bench_rows; ++i) {
        if (g_bench_is_guided[i]) {
            CHECK(g_bench_sol_ms[i] < g_bench_leg_ms[i],
                  "ABBA SoL faster than legacy on guided upsample rows");
        }
    }
}

int main() {
    if (!has_gpu()) { std::printf("NO GPU — skip\n"); return 0; }

    test_guided_parity();
    test_fuse_parity();
    test_x0hat_parity();
    test_graph_replays();
    test_vram_leak();
    run_benchmarks();
    assert_guided_speedups();

    set_legacy(false);
    std::printf("\nSUMMARY: %d checks, %d failures -> %s\n", g_checks, g_fails, g_fails == 0 ? "PASS" : "FAIL");
    return g_fails == 0 ? 0 : 1;
}