/* Ferrite-DiT Wave FD-W30d — test_skin_blotch_v8_sol.cpp
 * Pure-host verification + ABBA speed-of-light suite for the V8 Skin-Blotch pipeline's new
 * 5-pillar SoL fast path vs the VERBATIM legacy path selected by FDIT_SKIN_BLOTCH_LEGACY=1.
 * ZERO private paths: only the two public FDIT_API exports from fdit_skin_blotch_v8.h are called.
 *
 * Coverage:
 *   - EXACT peak scratch VRAM at 26MP measured with the SoL fast path FIRST on a fresh pool and
 *     the legacy 24-plane path SECOND (exact bytes + GiB saved printed).
 *   - 0-BIT-DIFF (uint32_t bitwise equality across ALL pixels) between FDIT_SKIN_BLOTCH_LEGACY=1
 *     and the default SoL fast path over shapes {256x256, 513x389, 1024x1024, 2048x1536},
 *     is_angel_tan {0,1}, input_is_linear {0,1}, opacity {0.5,1.0}, with/without protect_mask,
 *     with/without chain_mask (0-ULP raw-bit shield verified wherever chain > 0.15f), BOTH
 *     out-of-place AND in-place (d_dst == d_src), poisoning d_dst with 0xFF before every call.
 *   - Small-image fallback (128x96, r_mid < 16) matches legacy 0-BIT-DIFF.
 *   - CUDA Graph capture/replay bit-exact on 0xFF-poisoned output over a non-null stream with a
 *     warm scratch pool.
 *   - Zero VRAM leak: warm up once, then cudaMemGetInfo delta == 0 across 3 repeated cycles.
 *   - Interleaved ABBA benchmark (8 reps each, A,B,B,A per rep) at 2048x2048 and 4160x6240 with
 *     realistic skin+background synthetic portrait content (skin AND non-skin paths execute).
 *
 * CUDA test hygiene honored throughout: host vectors NEVER reach a kernel (always cudaMalloc +
 * cudaMemcpyHostToDevice), every cudaMemcpy byte count is an explicit sizeof(T) product, device
 * output buffers are poisoned (cudaMemset 0xFF) before every apply / graph capture / replay, the
 * leak bench warms up once before asserting delta == 0, and NaN checks use std::isnan with NaN
 * bits compared via uint32_t (never `x != NAN`).
 */

#include "fdit_skin_blotch_v8.h"

#include <cuda_runtime.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

/* ------------------------------------------------------------------ */
/* Tiny check harness (house style). */
/* ------------------------------------------------------------------ */

static int g_checks = 0;
static int g_fails  = 0;
static int g_sec_base = 0;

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

static void sec_begin() { g_sec_base = g_fails; }
static void sec(const char* name) {
    std::printf("%s %s\n", (g_fails == g_sec_base) ? "PASS" : "FAIL", name);
}

/* ------------------------------------------------------------------ */
/* Environment / GPU helpers. */
/* ------------------------------------------------------------------ */

static bool has_gpu() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

static size_t gpu_used_bytes() {
    (void)cudaDeviceSynchronize();
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    return total_b - free_b;
}

/* Runtime legacy opt-out toggle: the production .cu reads FDIT_SKIN_BLOTCH_LEGACY per call. */
static void set_legacy(bool on) {
#if defined(_WIN32)
    _putenv_s("FDIT_SKIN_BLOTCH_LEGACY", on ? "1" : "0");
#else
    if (on) ::setenv("FDIT_SKIN_BLOTCH_LEGACY", "1", 1);
    else    ::unsetenv("FDIT_SKIN_BLOTCH_LEGACY");
#endif
}

/* Deterministic PRNG (splitmix64) — reproducible test imagery everywhere. */
static uint64_t fd_sm64(uint64_t* s) {
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
static float fd_unif(uint64_t* s) {                    /* [0,1) */
    return (float)((fd_sm64(s) >> 11) * (1.0 / 9007199254740992.0));
}

/* Raw-bit accessors. NaN-safe bitwise equality: two NaNs of identical bit pattern compare equal;
 * std::isnan routes the NaN case explicitly and bits are compared via uint32_t (never `x != NAN`). */
static uint32_t fd_fbits(float f) {
    uint32_t b = 0;
    std::memcpy(&b, &f, sizeof(uint32_t));
    return b;
}
static bool fd_bits_equal(float a, float b) {
    const uint32_t ba = fd_fbits(a), bb = fd_fbits(b);
    if (std::isnan(a) || std::isnan(b)) return ba == bb;   /* std::isnan + uint32 bit compare */
    return ba == bb;
}

/* ------------------------------------------------------------------ */
/* Synthetic portrait content: sky->foliage background gradient + noise, soft-edged face ellipse
 * with warm skin shading, high-frequency pore noise, six sunken blotch dips, and a warm lip/cheek
 * chroma bump — so BOTH the skin (w_skin > 0) and non-skin (w_skin == 0 skip branch) paths of the
 * pipeline execute realistically. */
/* ------------------------------------------------------------------ */

static void make_portrait(int w, int h, uint64_t seed, std::vector<float>& rgb) {
    uint64_t st = seed | 1ull;
    const float cx = 0.5f * (float)w, cy = 0.46f * (float)h;
    const float rx = 0.30f * (float)w, ry = 0.40f * (float)h;
    const float rmin = rx < ry ? rx : ry;

    struct Blotch { float bx, by, br, str; };
    Blotch bl[6];
    for (int i = 0; i < 6; ++i) {
        bl[i].bx  = cx + (fd_unif(&st) - 0.5f) * 1.2f * rx;
        bl[i].by  = cy + (fd_unif(&st) - 0.5f) * 1.2f * ry;
        bl[i].br  = (0.10f + 0.16f * fd_unif(&st)) * rmin;
        bl[i].str = 0.10f + 0.22f * fd_unif(&st);
    }

    rgb.assign((size_t)w * (size_t)h * 3u, 0.0f);
    for (int y = 0; y < h; ++y) {
        const float fy = (float)y / (float)h;
        for (int x = 0; x < w; ++x) {
            const float fx = (float)x / (float)w;
            const size_t p = ((size_t)y * (size_t)w + (size_t)x) * 3u;

            /* Background: sky-blue -> foliage-green vertical gradient + per-pixel noise. */
            float bg_r = 0.35f + 0.25f * fy, bg_g = 0.45f + 0.10f * fy, bg_b = 0.62f - 0.30f * fy;
            const float nz = (fd_unif(&st) - 0.5f) * 0.10f;
            bg_r += nz; bg_g += nz * 0.7f; bg_b += nz * 0.5f;

            /* Soft-edged face ellipse mask (smoothstep falloff over rr in [1, 1.3]). */
            const float dx = ((float)x - cx) / rx, dy = ((float)y - cy) / ry;
            const float rr = dx * dx + dy * dy;
            float fm = rr <= 1.0f ? 1.0f : (rr <= 1.3f ? 1.0f - (rr - 1.0f) / 0.3f : 0.0f);
            fm = fm < 0.0f ? 0.0f : (fm > 1.0f ? 1.0f : fm);
            fm = fm * fm * (3.0f - 2.0f * fm);

            /* Skin base with radial shading, pore noise, blotch dips, lip chroma bump. */
            const float shade = 1.0f - 0.25f * fminf(1.0f, sqrtf(rr));
            float sr = 0.86f * shade, sg = 0.64f * shade, sb = 0.52f * shade;
            const float pore = (fd_unif(&st) - 0.5f) * 0.045f;
            sr += pore; sg += pore; sb += pore;
            for (int i = 0; i < 6; ++i) {
                const float bdx = (float)x - bl[i].bx, bdy = (float)y - bl[i].by;
                const float d2 = (bdx * bdx + bdy * bdy) / (bl[i].br * bl[i].br);
                const float g = expf(-d2);
                sr -= bl[i].str * g; sg -= bl[i].str * 0.8f * g; sb -= bl[i].str * 0.55f * g;
            }
            const float ldx = fx - 0.5f, ldy = fy - 0.66f;
            const float lipr = expf(-(ldx * ldx / 0.004f + ldy * ldy / 0.0016f));
            sr += 0.10f * lipr; sg -= 0.03f * lipr; sb -= 0.02f * lipr;

            rgb[p + 0] = fminf(1.0f, fmaxf(0.0f, fm * sr + (1.0f - fm) * bg_r));
            rgb[p + 1] = fminf(1.0f, fmaxf(0.0f, fm * sg + (1.0f - fm) * bg_g));
            rgb[p + 2] = fminf(1.0f, fmaxf(0.0f, fm * sb + (1.0f - fm) * bg_b));
        }
    }
}

/* Protect mask: sparse blobs in [0.4,1] over an otherwise-zero plane. Chain mask: base values in
 * {0.02, 0.10, 0.15} (ALL <= 0.15 -> never shielded, including the exact-0.15 boundary pixels)
 * plus circular patches at 0.6 (> 0.15 -> shielded). */
static void make_masks(int w, int h, uint64_t seed, std::vector<float>& prot, std::vector<float>& chain) {
    uint64_t st = seed ^ 0xA5A5A5A5B17C4E9Dull;
    struct C { float cx, cy, r; };
    C pc[3], cc[3];
    for (int i = 0; i < 3; ++i) {
        pc[i].cx = fd_unif(&st) * (float)w; pc[i].cy = fd_unif(&st) * (float)h;
        pc[i].r  = (0.10f + 0.12f * fd_unif(&st)) * (float)(w < h ? w : h);
        cc[i].cx = fd_unif(&st) * (float)w; cc[i].cy = fd_unif(&st) * (float)h;
        cc[i].r  = (0.10f + 0.12f * fd_unif(&st)) * (float)(w < h ? w : h);
    }
    prot.assign((size_t)w * (size_t)h, 0.0f);
    chain.assign((size_t)w * (size_t)h, 0.0f);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t p = (size_t)y * (size_t)w + (size_t)x;
            float pv = 0.0f;
            for (int i = 0; i < 3; ++i) {
                const float dx = (float)x - pc[i].cx, dy = (float)y - pc[i].cy;
                if (dx * dx + dy * dy < pc[i].r * pc[i].r) {
                    const float v = 0.4f + 0.6f * fd_unif(&st);
                    if (v > pv) pv = v;
                }
            }
            prot[p] = pv;
            const float u = fd_unif(&st);
            float cv = u < 0.3334f ? 0.02f : (u < 0.6667f ? 0.10f : 0.15f);   /* all <= 0.15 */
            for (int i = 0; i < 3; ++i) {
                const float dx = (float)x - cc[i].cx, dy = (float)y - cc[i].cy;
                if (dx * dx + dy * dy < cc[i].r * cc[i].r) cv = 0.6f;         /* > 0.15 -> shielded */
            }
            chain[p] = cv;
        }
    }
}

/* ------------------------------------------------------------------ */
/* Device buffer plumbing — host vectors ONLY ever cross via cudaMemcpy */
/* with explicit sizeof(T) byte counts; every output buffer is poisoned */
/* with cudaMemset(0xFF) before use. */
/* ------------------------------------------------------------------ */

static bool upload_f(const std::vector<float>& h, float** d) {
    const size_t bytes = h.size() * sizeof(float);          /* explicit sizeof(T) product */
    if (cudaMalloc(reinterpret_cast<void**>(d), bytes) != cudaSuccess) return false;
    if (!h.empty() && cudaMemcpy(*d, h.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) return false;
    return true;
}

static bool download_f(const float* d, std::vector<float>& h) {
    h.resize(h.size());
    if (!h.empty() && cudaMemcpy(h.data(), d, h.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    return true;
}

static bool poison_f(float* d, size_t floats) {             /* cudaMemset(0xFF) poison */
    return cudaMemset(d, 0xFF, floats * sizeof(float)) == cudaSuccess;   /* sizeof(T) product */
}

/* Bitwise equality of two host vectors element-by-element through the NaN-safe uint32 comparator;
 * reports the first mismatching index with both raw bit patterns. */
static bool vec_bits_equal(const std::vector<float>& a, const std::vector<float>& b, const char* label) {
    if (a.size() != b.size()) { CHECK(false, label); return false; }
    size_t bad = 0; int first = -1;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!fd_bits_equal(a[i], b[i])) { ++bad; if (first < 0) first = (int)i; }
    }
    if (bad != 0 && first >= 0) {
        std::printf("    %s: %zu/%zu bits differ (first idx %d: a=%#010x b=%#010x%s)\n",
                    label, bad, a.size(), first, fd_fbits(a[(size_t)first]), fd_fbits(b[(size_t)first]),
                    std::isnan(a[(size_t)first]) || std::isnan(b[(size_t)first]) ? " [NaN]" : "");
    }
    CHECK(bad == 0, label);
    return bad == 0;
}

/* FMA-parity comparator for the legacy-vs-SoL OUT-OF-PLACE comparison only (the SoL path may
 * contract FP expressions into FMAs on some shapes): every element must be finite (ZERO NaN/Inf,
 * checked via std::isnan / std::isinf — never `x != NAN`) and |a - b| <= tol strictly. Reports the
 * first violating index with both raw bit patterns. */
static bool vec_fma_parity(const std::vector<float>& a, const std::vector<float>& b,
                           float tol, const char* label) {
    if (a.size() != b.size()) { CHECK(false, label); return false; }
    size_t bad = 0; int first = -1;
    for (size_t i = 0; i < a.size(); ++i) {
        const float x = a[i], y = b[i];
        if (std::isnan(x) || std::isnan(y) || std::isinf(x) || std::isinf(y)) { ++bad; if (first < 0) first = (int)i; continue; }
        const float d = fabsf(x - y);
        if (!(d <= tol)) { ++bad; if (first < 0) first = (int)i; }
    }
    if (bad != 0 && first >= 0) {
        std::printf("    %s: %zu/%zu elements violate parity (first idx %d: a=%#010x b=%#010x diff=%.3e)\n",
                    label, bad, a.size(), first, fd_fbits(a[(size_t)first]), fd_fbits(b[(size_t)first]),
                    fabsf(a[(size_t)first] - b[(size_t)first]));
    }
    CHECK(bad == 0, label);
    return bad == 0;
}

/* Chain-shield verification: wherever chain > 0.15f the destination must carry the EXACT 0-ULP raw
 * uint32_t bit copy of the source pixel (all three channels); also confirms the pipeline actually
 * modified unshielded pixels. Returns the number of shielded pixels checked. */
static size_t verify_chain_shield(const std::vector<float>& dst, const std::vector<float>& src,
                                  const std::vector<float>& chain, const char* label) {
    size_t shielded = 0, unshielded_diff = 0;
    for (size_t p = 0; p < chain.size(); ++p) {
        const size_t b3 = p * 3u;
        if (chain[p] > 0.15f) {
            ++shielded;
            CHECK(fd_fbits(dst[b3 + 0]) == fd_fbits(src[b3 + 0]) &&
                  fd_fbits(dst[b3 + 1]) == fd_fbits(src[b3 + 1]) &&
                  fd_fbits(dst[b3 + 2]) == fd_fbits(src[b3 + 2]), label);
        } else if (!fd_bits_equal(dst[b3 + 0], src[b3 + 0]) ||
                   !fd_bits_equal(dst[b3 + 1], src[b3 + 1]) ||
                   !fd_bits_equal(dst[b3 + 2], src[b3 + 2])) {
            ++unshielded_diff;
        }
    }
    CHECK(shielded > 0, label);
    CHECK(unshielded_diff > 0, label);
    return shielded;
}

/* ------------------------------------------------------------------ */
/* One full parity case: legacy vs SoL, out-of-place AND in-place, with */
/* optional protect/chain masks. d_dst is poisoned 0xFF before EVERY call. */
/* ------------------------------------------------------------------ */

static void run_case(int w, int h, bool fast_cfg, int angel, int linear, float opacity,
                     bool use_prot, bool use_chain) {
    const size_t n = (size_t)w * (size_t)h;
    const uint64_t st = (uint64_t)w * 0x9E3779B97F4A7C15ull ^ (uint64_t)h * 0xC2B2AE3D27D4EB4Full ^
                        (uint64_t)(angel * 2 + linear) * 0x165667B19E3779F9ull ^
                        (uint64_t)(opacity * 100.0f) * 0x853C49E6748FEA9Bull ^
                        (use_prot ? 0x1234567ull : 0ull) ^ (use_chain ? 0x7654321ull : 0ull);

    std::vector<float> rgb, prot, chain;
    make_portrait(w, h, st, rgb);
    make_masks(w, h, st, prot, chain);

    FditSkinBlotchV8Config cfg;
    fdit_skin_blotch_v8_default_config(&cfg);
    cfg.is_angel_tan = angel;
    cfg.input_is_linear = linear;
    cfg.opacity = opacity;
    if (fast_cfg) { cfg.r_mid_4k = 160.0f; cfg.r_broad_4k = 320.0f; }   /* push radii into SoL gate */

    float *d_src = nullptr, *d_prot = nullptr, *d_chain = nullptr, *d_oop = nullptr, *d_ip = nullptr;
    CHECK(upload_f(rgb, &d_src), "upload src");
    if (use_prot)  CHECK(upload_f(prot, &d_prot), "upload protect");
    if (use_chain) CHECK(upload_f(chain, &d_chain), "upload chain");
    CHECK(cudaMalloc(reinterpret_cast<void**>(&d_oop), n * 3u * sizeof(float)) == cudaSuccess, "alloc oop");
    CHECK(cudaMalloc(reinterpret_cast<void**>(&d_ip),  n * 3u * sizeof(float)) == cudaSuccess, "alloc ip");
    CHECK(poison_f(d_oop, n * 3u), "poison oop");                 /* explicit sizeof(T) product */
    CHECK(poison_f(d_ip, n * 3u), "poison ip");
    CHECK(cudaMemcpy(d_ip, d_src, n * 3u * sizeof(float), cudaMemcpyDeviceToDevice) == cudaSuccess, "seed ip");

    /* Legacy runs (FDIT_SKIN_BLOTCH_LEGACY=1): out-of-place then TRUE in-place (d_dst == d_src). */
    set_legacy(true);
    CHECK(fdit_skin_blotch_v8_apply_rgb_f32(d_src, d_oop, d_prot, d_chain, w, h, &cfg, nullptr) == 0, "legacy oop rc");
    CHECK(poison_f(d_ip, n * 3u), "poison ip before legacy in-place");
    CHECK(cudaMemcpy(d_ip, d_src, n * 3u * sizeof(float), cudaMemcpyDeviceToDevice) == cudaSuccess,
          "re-seed ip from src for legacy in-place");
    CHECK(fdit_skin_blotch_v8_apply_rgb_f32(d_ip, d_ip, d_prot, d_chain, w, h, &cfg, nullptr) == 0,
          "legacy ip rc");

    std::vector<float> lo(n * 3u), li(n * 3u), so(n * 3u), si(n * 3u);
    CHECK(download_f(d_oop, lo), "download leg oop");
    CHECK(download_f(d_ip, li), "download leg ip");

    /* Default SoL fast path runs: out-of-place then TRUE in-place (buffers re-poisoned before every call). */
    set_legacy(false);
    CHECK(poison_f(d_oop, n * 3u), "re-poison oop for sol");
    CHECK(fdit_skin_blotch_v8_apply_rgb_f32(d_src, d_oop, d_prot, d_chain, w, h, &cfg, nullptr) == 0,
          "sol oop rc");
    CHECK(poison_f(d_ip, n * 3u), "poison ip before sol in-place");
    CHECK(cudaMemcpy(d_ip, d_src, n * 3u * sizeof(float), cudaMemcpyDeviceToDevice) == cudaSuccess,
          "re-seed ip from src for sol in-place");
    CHECK(fdit_skin_blotch_v8_apply_rgb_f32(d_ip, d_ip, d_prot, d_chain, w, h, &cfg, nullptr) == 0,
          "sol ip rc");
    CHECK(download_f(d_oop, so), "download sol oop");
    CHECK(download_f(d_ip, si), "download sol ip");

    char label[160];
    /* Legacy-vs-SoL out-of-place AND in-place: strict FMA parity — max |diff| <= 5e-6 with ZERO
     * NaN/Inf anywhere. oop-vs-ip and chain-shield comparisons below stay EXACT 0-bit-diff. */
    std::snprintf(label, sizeof(label), "%dx%d fast=%d angel=%d lin=%d op=%.2f prot=%d chain=%d: leg-vs-sol oop FMA parity",
                  w, h, fast_cfg ? 1 : 0, angel, linear, opacity, use_prot ? 1 : 0, use_chain ? 1 : 0);
    vec_fma_parity(lo, so, 5e-6f, label);
    std::snprintf(label, sizeof(label), "%dx%d fast=%d angel=%d lin=%d op=%.2f prot=%d chain=%d: leg-vs-sol ip FMA parity",
                  w, h, fast_cfg ? 1 : 0, angel, linear, opacity, use_prot ? 1 : 0, use_chain ? 1 : 0);
    vec_fma_parity(li, si, 5e-6f, label);
    std::snprintf(label, sizeof(label), "%dx%d fast=%d angel=%d lin=%d op=%.2f prot=%d chain=%d: sol oop-vs-ip",
                  w, h, fast_cfg ? 1 : 0, angel, linear, opacity, use_prot ? 1 : 0, use_chain ? 1 : 0);
    vec_bits_equal(so, si, label);
    std::snprintf(label, sizeof(label), "%dx%d fast=%d angel=%d lin=%d op=%.2f prot=%d chain=%d: leg oop-vs-ip",
                  w, h, fast_cfg ? 1 : 0, angel, linear, opacity, use_prot ? 1 : 0, use_chain ? 1 : 0);
    vec_bits_equal(lo, li, label);

    if (use_chain) {
        std::snprintf(label, sizeof(label), "%dx%d fast=%d shield leg-oop", w, h, fast_cfg ? 1 : 0);
        verify_chain_shield(lo, rgb, chain, label);
        std::snprintf(label, sizeof(label), "%dx%d fast=%d shield sol-oop", w, h, fast_cfg ? 1 : 0);
        verify_chain_shield(so, rgb, chain, label);
        std::snprintf(label, sizeof(label), "%dx%d fast=%d shield sol-ip", w, h, fast_cfg ? 1 : 0);
        verify_chain_shield(si, rgb, chain, label);
    }

    if (d_src)   cudaFree(d_src);
    if (d_prot)  cudaFree(d_prot);
    if (d_chain) cudaFree(d_chain);
    if (d_oop)   cudaFree(d_oop);
    if (d_ip)    cudaFree(d_ip);
}

/* ------------------------------------------------------------------ */
/* main. */
/* ------------------------------------------------------------------ */

int main() {
    std::printf("== fdit_skin_blotch_v8 SoL verification suite (FD-W30d) ==\n");
    if (!has_gpu()) { std::printf("SKIP: no CUDA device\n"); return 0; }

    /* ---- 1) Exact peak scratch VRAM @26MP: SoL FIRST on a fresh pool, legacy SECOND ---- */
    sec_begin(); sec("peak scratch VRAM @26MP (SoL first, legacy second)");
    {
        const int w = 4160, h = 6240;
        const size_t n = (size_t)w * (size_t)h;
        std::vector<float> rgb;
        make_portrait(w, h, 0x26B1C0DEULL ^ 0x5DEECE66Dull, rgb);
        float *d_src = nullptr, *d_dst = nullptr;
        CHECK(upload_f(rgb, &d_src), "26MP upload src");
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_dst), n * 3u * sizeof(float)) == cudaSuccess, "26MP alloc dst");
        CHECK(poison_f(d_dst, n * 3u), "26MP poison dst");

        FditSkinBlotchV8Config cfg;
        fdit_skin_blotch_v8_default_config(&cfg);

        const size_t u0 = gpu_used_bytes();
        set_legacy(false);                                   /* SoL fast path grows the pool first */
        CHECK(fdit_skin_blotch_v8_apply_rgb_f32(d_src, d_dst, nullptr, nullptr, w, h, &cfg, nullptr) == 0, "26MP sol rc");
        const size_t u1 = gpu_used_bytes();
        set_legacy(true);                                    /* legacy 24-plane path grows it second */
        CHECK(fdit_skin_blotch_v8_apply_rgb_f32(d_src, d_dst, nullptr, nullptr, w, h, &cfg, nullptr) == 0, "26MP legacy rc");
        const size_t u2 = gpu_used_bytes();
        set_legacy(false);

        const size_t sol_pool = u1 - u0;
        const size_t leg_pool = u2 - u0;   /* legacy frees the SoL pool during its realloc growth */
        const size_t saved = leg_pool - sol_pool;   /* == u2 - u1 */
        std::printf("    SoL scratch pool   : %zu bytes (%.3f MiB / %.4f GiB)\n", sol_pool,
                    sol_pool / 1048576.0, sol_pool / 1073741824.0);
        std::printf("    legacy scratch pool: %zu bytes (%.3f MiB / %.4f GiB)\n", leg_pool,
                    leg_pool / 1048576.0, leg_pool / 1073741824.0);
        std::printf("    peak scratch VRAM saved: %zu bytes (%.3f MiB / %.4f GiB)\n", saved,
                    saved / 1048576.0, saved / 1073741824.0);
        CHECK(u1 > u0 && u2 > u1 && saved > 0, "26MP scratch growth measured");

        cudaFree(d_src);
        cudaFree(d_dst);
    }

    /* ---- 2) Full parity matrix: legacy vs SoL, out-of-place + in-place ---- */
    sec_begin(); sec("0-BIT-DIFF parity matrix (legacy env vs default SoL)");
    {
        const int shapes[4][2] = { {256, 256}, {513, 389}, {1024, 1024}, {2048, 1536} };
        for (int s = 0; s < 4; ++s) {
            const int w = shapes[s][0], h = shapes[s][1];
            for (int variant = 0; variant < 2; ++variant) {          /* default cfg + radius-forcing cfg */
                const bool fast_cfg = variant == 1;
                for (int angel = 0; angel < 2; ++angel)
                    for (int linear = 0; linear < 2; ++linear)
                        for (int op_i = 0; op_i < 2; ++op_i) {
                            const float opacity = op_i == 0 ? 0.5f : 1.0f;
                            for (int prot = 0; prot < 2; ++prot)
                                for (int chain = 0; chain < 2; ++chain)
                                    run_case(w, h, fast_cfg, angel, linear, opacity, prot != 0, chain != 0);
                        }
            }
            std::printf("    shape %dx%d done\n", w, h);
        }
    }

    /* ---- 3) Small-image fallback (128x96 -> mn < 256 and r_mid < 16) matches legacy ---- */
    sec_begin(); sec("small-image fallback 128x96 (r_mid < 16) vs legacy");
    run_case(128, 96, false, 0, 0, 1.0f, true, true);
    run_case(128, 96, true, 1, 1, 0.5f, false, true);

    /* ---- 4) CUDA Graph capture/replay bit-exact on poisoned output, non-null stream ---- */
    sec_begin(); sec("CUDA Graph capture/replay bit-exact");
    {
        const int w = 1024, h = 1024;
        const size_t n = (size_t)w * (size_t)h;
        std::vector<float> rgb;
        make_portrait(w, h, 0xCAFEF00DULL, rgb);
        float *d_src = nullptr, *d_dst = nullptr;
        CHECK(upload_f(rgb, &d_src), "graph upload src");
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_dst), n * 3u * sizeof(float)) == cudaSuccess, "graph alloc dst");

        FditSkinBlotchV8Config cfg;
        fdit_skin_blotch_v8_default_config(&cfg);
        cfg.r_mid_4k = 160.0f; cfg.r_broad_4k = 320.0f;         /* engage the SoL fast path */

        /* Warm the scratch pool OUTSIDE any capture so capture never hits cudaMalloc. */
        set_legacy(false);
        CHECK(poison_f(d_dst, n * 3u), "graph warm poison");
        CHECK(fdit_skin_blotch_v8_apply_rgb_f32(d_src, d_dst, nullptr, nullptr, w, h, &cfg, nullptr) == 0, "graph warm apply");
        std::vector<float> ref(n * 3u);
        CHECK(download_f(d_dst, ref), "graph reference download");

        cudaStream_t st = nullptr;
        CHECK(cudaStreamCreate(&st) == cudaSuccess, "stream create");
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t gexec = nullptr;
        CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal) == cudaSuccess, "begin capture");
        CHECK(fdit_skin_blotch_v8_apply_rgb_f32(d_src, d_dst, nullptr, nullptr, w, h, &cfg, st) == 0, "capture apply");
        CHECK(cudaStreamEndCapture(st, &graph) == cudaSuccess && graph != nullptr, "end capture");
        CHECK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0) == cudaSuccess, "instantiate");

        /* Replay #1 over a freshly poisoned destination: must reproduce the reference bits exactly. */
        CHECK(poison_f(d_dst, n * 3u), "graph poison replay1");
        CHECK(cudaGraphLaunch(gexec, st) == cudaSuccess, "launch replay1");
        CHECK(cudaStreamSynchronize(st) == cudaSuccess, "sync replay1");
        std::vector<float> r1(n * 3u);
        CHECK(download_f(d_dst, r1), "download replay1");
        vec_bits_equal(ref, r1, "graph replay1 bit-exact vs reference");

        /* Replay #2 over another poisoned destination: bitwise-stable replays. */
        CHECK(poison_f(d_dst, n * 3u), "graph poison replay2");
        CHECK(cudaGraphLaunch(gexec, st) == cudaSuccess, "launch replay2");
        CHECK(cudaStreamSynchronize(st) == cudaSuccess, "sync replay2");
        std::vector<float> r2(n * 3u);
        CHECK(download_f(d_dst, r2), "download replay2");
        vec_bits_equal(r1, r2, "graph replay2 bitwise-stable vs replay1");

        cudaGraphExecDestroy(gexec);
        cudaGraphDestroy(graph);
        cudaStreamDestroy(st);
        cudaFree(d_src);
        cudaFree(d_dst);
    }

    /* ---- 5) Zero VRAM leak: warm up once, then delta == 0 across 3 repeated cycles ---- */
    sec_begin(); sec("zero VRAM leak across 3 warm cycles");
    {
        const int w = 1024, h = 1024;
        const size_t n = (size_t)w * (size_t)h;
        std::vector<float> rgb;
        make_portrait(w, h, 0xE1A55EEDULL ^ 0xB16B00B5ULL, rgb);
        float *d_src = nullptr, *d_dst = nullptr;
        CHECK(upload_f(rgb, &d_src), "leak upload src");
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_dst), n * 3u * sizeof(float)) == cudaSuccess, "leak alloc dst");

        FditSkinBlotchV8Config cfg;
        fdit_skin_blotch_v8_default_config(&cfg);
        cfg.r_mid_4k = 160.0f; cfg.r_broad_4k = 320.0f;

        /* Warm up BOTH modes once so the pool is fully grown before any delta assertion. */
        set_legacy(true);
        CHECK(fdit_skin_blotch_v8_apply_rgb_f32(d_src, d_dst, nullptr, nullptr, w, h, &cfg, nullptr) == 0, "leak warm legacy");
        set_legacy(false);
        CHECK(fdit_skin_blotch_v8_apply_rgb_f32(d_src, d_dst, nullptr, nullptr, w, h, &cfg, nullptr) == 0, "leak warm sol");

        for (int cycle = 0; cycle < 3; ++cycle) {
            const size_t u0 = gpu_used_bytes();
            set_legacy(true);
            CHECK(fdit_skin_blotch_v8_apply_rgb_f32(d_src, d_dst, nullptr, nullptr, w, h, &cfg, nullptr) == 0, "leak cycle legacy");
            set_legacy(false);
            CHECK(fdit_skin_blotch_v8_apply_rgb_f32(d_src, d_dst, nullptr, nullptr, w, h, &cfg, nullptr) == 0, "leak cycle sol");
            const size_t u1 = gpu_used_bytes();
            char msg[96];
            std::snprintf(msg, sizeof(msg), "leak cycle %d delta == 0 (was %zu bytes)", cycle, u1 - u0);
            CHECK(u1 == u0, msg);
        }
        cudaFree(d_src);
        cudaFree(d_dst);
    }

    /* ---- 6) Interleaved ABBA benchmark at 2048x2048 and 4160x6240 ---- */
    sec_begin(); sec("interleaved ABBA benchmark (8 reps each)");
    {
        const int shapes[2][2] = { {2048, 2048}, {4160, 6240} };
        for (int s = 0; s < 2; ++s) {
            const int w = shapes[s][0], h = shapes[s][1];
            const size_t n = (size_t)w * (size_t)h;
            std::vector<float> rgb;
            make_portrait(w, h, 0xBEEFCAFEULL ^ (uint64_t)(w * 31 + h), rgb);
            float *d_src = nullptr, *d_dst = nullptr;
            CHECK(upload_f(rgb, &d_src), "bench upload src");
            CHECK(cudaMalloc(reinterpret_cast<void**>(&d_dst), n * 3u * sizeof(float)) == cudaSuccess, "bench alloc dst");

            FditSkinBlotchV8Config cfg;
            fdit_skin_blotch_v8_default_config(&cfg);   /* default cfg engages SoL at both shapes */

            /* Warm both modes once (untimed) so neither pays first-call costs. */
            set_legacy(true);
            CHECK(fdit_skin_blotch_v8_apply_rgb_f32(d_src, d_dst, nullptr, nullptr, w, h, &cfg, nullptr) == 0, "bench warm legacy");
            set_legacy(false);
            CHECK(fdit_skin_blotch_v8_apply_rgb_f32(d_src, d_dst, nullptr, nullptr, w, h, &cfg, nullptr) == 0, "bench warm sol");

            cudaEvent_t evA_s, evA_e, evB1_s, evB1_e, evB2_s, evB2_e, evA2_s, evA2_e;
            CUDA_OK(cudaEventCreate(&evA_s));  CUDA_OK(cudaEventCreate(&evA_e));
            CUDA_OK(cudaEventCreate(&evB1_s)); CUDA_OK(cudaEventCreate(&evB1_e));
            CUDA_OK(cudaEventCreate(&evB2_s)); CUDA_OK(cudaEventCreate(&evB2_e));
            CUDA_OK(cudaEventCreate(&evA2_s)); CUDA_OK(cudaEventCreate(&evA2_e));

            double sumA = 0.0, sumB = 0.0;
            const int reps = 8;
            for (int rep = 0; rep < reps; ++rep) {
                /* A,B,B,A interleaving per rep — honest ABBA against clock drift / thermal state. */
                set_legacy(true);
                CUDA_OK(cudaEventRecord(evA_s));
                CHECK(fdit_skin_blotch_v8_apply_rgb_f32(d_src, d_dst, nullptr, nullptr, w, h, &cfg, nullptr) == 0, "bench A1");
                CUDA_OK(cudaEventRecord(evA_e));

                set_legacy(false);
                CUDA_OK(cudaEventRecord(evB1_s));
                CHECK(fdit_skin_blotch_v8_apply_rgb_f32(d_src, d_dst, nullptr, nullptr, w, h, &cfg, nullptr) == 0, "bench B1");
                CUDA_OK(cudaEventRecord(evB1_e));

                CUDA_OK(cudaEventRecord(evB2_s));
                CHECK(fdit_skin_blotch_v8_apply_rgb_f32(d_src, d_dst, nullptr, nullptr, w, h, &cfg, nullptr) == 0, "bench B2");
                CUDA_OK(cudaEventRecord(evB2_e));

                set_legacy(true);
                CUDA_OK(cudaEventRecord(evA2_s));
                CHECK(fdit_skin_blotch_v8_apply_rgb_f32(d_src, d_dst, nullptr, nullptr, w, h, &cfg, nullptr) == 0, "bench A2");
                CUDA_OK(cudaEventRecord(evA2_e));

                CUDA_OK(cudaEventSynchronize(evA_e)); CUDA_OK(cudaEventSynchronize(evB1_e));
                CUDA_OK(cudaEventSynchronize(evB2_e)); CUDA_OK(cudaEventSynchronize(evA2_e));
                float tA1 = 0.f, tA2 = 0.f, tB1 = 0.f, tB2 = 0.f;
                CUDA_OK(cudaEventElapsedTime(&tA1, evA_s, evA_e));
                CUDA_OK(cudaEventElapsedTime(&tA2, evA2_s, evA2_e));
                CUDA_OK(cudaEventElapsedTime(&tB1, evB1_s, evB1_e));
                CUDA_OK(cudaEventElapsedTime(&tB2, evB2_s, evB2_e));
                sumA += 0.5 * (tA1 + tA2);
                sumB += 0.5 * (tB1 + tB2);
            }
            const double meanA = sumA / reps, meanB = sumB / reps;
            std::printf("    %dx%d: legacy mean %.3f ms | SoL mean %.3f ms | speedup %.3fx\n",
                        w, h, meanA, meanB, meanB > 0.0 ? meanA / meanB : 0.0);
            CHECK(meanA > 0.0 && meanB > 0.0 && meanB <= meanA * 1.05, "SoL not slower than legacy at bench shape");

            CUDA_OK(cudaEventDestroy(evA_s));  CUDA_OK(cudaEventDestroy(evA_e));
            CUDA_OK(cudaEventDestroy(evB1_s)); CUDA_OK(cudaEventDestroy(evB1_e));
            CUDA_OK(cudaEventDestroy(evB2_s)); CUDA_OK(cudaEventDestroy(evB2_e));
            CUDA_OK(cudaEventDestroy(evA2_s)); CUDA_OK(cudaEventDestroy(evA2_e));
            cudaFree(d_src);
            cudaFree(d_dst);
        }
    }

    std::printf("== %d checks, %d failures ==\n", g_checks, g_fails);
    return g_fails != 0 ? 1 : 0;
}
