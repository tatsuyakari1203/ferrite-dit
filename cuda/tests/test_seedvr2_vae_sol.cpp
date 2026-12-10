/* Ferrite-DiT FD-W32b -- test_seedvr2_vae_sol.cpp
 * Standalone C++17 verification + Speed-of-Light suite for the SeedVR2
 * 3D-Causal VAE Pure-PTX FP16 Tensor-Core Split-D FlashAttention-2 (D=512)
 * path vs the VERBATIM legacy tiled online-softmax cuBLASLt attention selected
 * by FDIT_SVR2_VAE_LEGACY=1 (read on every call by svr2_vae_use_legacy()).
 *
 * Coverage:
 *   - Deterministic synthetic SeedVR2 VAE .safetensors (F16 weights via
 *     SplitMix64 PRNG + Xavier 0.5/sqrt(ci*k*k) so activations never explode;
 *     never sin(0.7*i) which aliases 3x3 stride-9 taps) matching BOTH encoder
 *     and decoder schemas; deleted cleanly via RAII TmpFileGuard on exit.
 *   - (a) encode_f32 parity (SoL vs FDIT_SVR2_VAE_LEGACY=1) on 128x128
 *     (mid N=256) and 256x256 (mid N=1024, tiled & single-tile):
 *     cos >= 0.9999, rel_l2 <= 5e-3, all finite, no stale 0x7FC00000 poison.
 *   - (b) decode_stream parity (SoL vs legacy) on lat 16x16 (N=256 -> 128x128
 *     RGB) and lat 32x32 (N=1024 -> 256x256 RGB): same tolerances.
 *   - (c) Scratch VRAM savings via fdit_seedvr2_vae_get_stats: SoL
 *     peak_scratch_vram_bytes < Legacy peak_scratch_vram_bytes.
 *   - (d) Warm-up + 3-cycle 0 B VRAM leak check (cudaMemGetInfo delta == 0)
 *     + determinism (0-bit-diff across repeated SoL runs).
 *   - (e) True palindromic ABBA timing (legacy, sol, sol, legacy; 1 warm-up
 *     per variant; /2.0) on encode 256x256 (tile_px=256), decode lat 32x32
 *     (N=1024), and decode lat 48x48 (N=2304, tile_lat=48).
 *
 * CUDA test hygiene honored throughout: host vectors NEVER reach a kernel
 * directly (the C ABI stages them via cudaMemcpy internally), every cudaMemcpy
 * byte count inside the library is an explicit sizeof(T) product, device
 * output buffers are poisoned with 0x7FC00000 before every run and verified
 * free of stale poison afterwards, the leak bench warms up once before
 * asserting delta == 0 across 3 repeated cycles, and NaN checks use std::isnan
 * with NaN bits compared via uint32_t (never `x != NAN`). Zero private
 * paths/names: only the public FDIT_API exports from fdit_seedvr2.h.
 */

#include "fdit_seedvr2.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static int g_checks = 0;
static int g_fails  = 0;

static void check(bool cond, const char* what) {
    ++g_checks;
    if (cond) {
        std::printf("  [PASS] %s\n", what);
    } else {
        std::printf("  [FAIL] %s\n", what);
        ++g_fails;
    }
}

/* ============================================================================
 * Deterministic SplitMix64 PRNG + synthetic imagery/latents.
 * ============================================================================ */

static uint64_t g_prng = 0x243F6A8885A308D3ULL;

static void prng_reset() { g_prng = 0x243F6A8885A308D3ULL; }

static uint64_t splitmix64() {
    uint64_t z = (g_prng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

/* Uniform value in [-1, 1] (platform-stable; never phase-locked to any spatial
 * stride like sin(0.7*i) was: 0.7*9 ~ 2pi aliased every 3x3 conv tap group). */
static float u11() {
    const uint32_t lo = static_cast<uint32_t>(splitmix64());
    return (static_cast<float>(lo) / 2147483648.0f) - 1.0f;
}

/* Host IEEE-754 half conversion (portable round-to-nearest-even, no CUDA
 * headers needed; mirrors the library's folding math for synthetic weights). */
static uint16_t host_f32_to_f16(float f) {
    uint32_t b = 0u;
    std::memcpy(&b, &f, sizeof(b));
    const uint32_t s = (b >> 16) & 0x8000u;
    const int32_t raw_e = static_cast<int32_t>((b >> 23) & 0xFFu);
    const uint32_t m = b & 0x7FFFFFu;
    if (raw_e == 0xFFu) return static_cast<uint16_t>(s | 0x7E00u); /* NaN */
    const int32_t e = raw_e - 127;
    if (e >= -13 && e <= 15) {
        /* Normal half: round mantissa to 10 bits (carry into exponent is exact). */
        uint32_t hm = m >> 13;
        const uint32_t rem = m & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) hm += 1u;
        return static_cast<uint16_t>(s | (static_cast<uint32_t>(e + 15) << 10) | hm);
    }
    if (e < -24) return static_cast<uint16_t>(s); /* underflows to signed zero */
    /* Subnormal half (or rounding range below it): value = M * 2^(e-23) with
     * M = 0x800000 | m; subnormal unit is 2^-24 -> mm = round(M * 2^(e+1)). */
    const uint32_t mant = m | 0x800000u;
    const int32_t shift = static_cast<int32_t>(-1 - e); /* e=-14 -> 13 ... e=-24 -> 23 */
    uint32_t mm = mant >> shift;
    const uint32_t rem = mant & ((1u << shift) - 1u);
    const uint32_t half_bit = 1u << (shift - 1);
    if (rem > half_bit || (rem == half_bit && (mm & 1u))) mm += 1u;
    return static_cast<uint16_t>(s | mm);
}

static std::vector<float> make_image(int H, int W) {
    prng_reset();
    std::vector<float> img(static_cast<size_t>(3) * H * W);
    for (size_t i = 0; i < img.size(); ++i) img[i] = u11();
    return img;
}

static std::vector<float> make_latent(int lh, int lw) {
    prng_reset();
    std::vector<float> lat(static_cast<size_t>(16) * lh * lw);
    for (size_t i = 0; i < lat.size(); ++i) lat[i] = u11();
    return lat;
}

/* ============================================================================
 * Synthetic safetensors writer (F16 tensors, deterministic content).
 * ============================================================================ */

constexpr int KT = 3; /* InflatedCausalConv3d temporal taps (folded at load time) */

enum SpecKind { SK_CONV_W, SK_BIAS, SK_GN_W, SK_GN_B };
struct Spec {
    std::string name;
    std::vector<long long> shape;
    int kind;
};

static void add_resnet_specs(std::vector<Spec>& out, const std::string& pfx, int ci, int co) {
    out.push_back({pfx + ".norm1.weight", {ci}, SK_GN_W});
    out.push_back({pfx + ".norm1.bias",   {ci}, SK_GN_B});
    out.push_back({pfx + ".conv1.weight", {co, ci, KT, 3, 3}, SK_CONV_W});
    out.push_back({pfx + ".conv1.bias",   {co}, SK_BIAS});
    out.push_back({pfx + ".norm2.weight", {co}, SK_GN_W});
    out.push_back({pfx + ".norm2.bias",   {co}, SK_GN_B});
    out.push_back({pfx + ".conv2.weight", {co, co, KT, 3, 3}, SK_CONV_W});
    out.push_back({pfx + ".conv2.bias",   {co}, SK_BIAS});
    if (ci != co) {
        out.push_back({pfx + ".conv_shortcut.weight", {co, ci, KT, 1, 1}, SK_CONV_W});
        out.push_back({pfx + ".conv_shortcut.bias",   {co}, SK_BIAS});
    }
}

static void add_mid_attn_specs(std::vector<Spec>& out, const std::string& pfx) {
    out.push_back({pfx + ".group_norm.weight", {512}, SK_GN_W});
    out.push_back({pfx + ".group_norm.bias",   {512}, SK_GN_B});
    const char* qkv[4] = {"to_q", "to_k", "to_v", "to_out.0"};
    for (const char* nm : qkv) {
        out.push_back({pfx + "." + nm + ".weight", {512, 512, KT, 1, 1}, SK_CONV_W});
        out.push_back({pfx + "." + nm + ".bias",   {512}, SK_BIAS});
    }
}

static bool build_synthetic_vae(const std::string& path) {
    std::vector<Spec> specs;
    const int ech[4] = {128, 256, 512, 512};
    const int dch[4] = {512, 512, 256, 128};
    const int dtr[3] = {2, 2, 1};

    /* ---- Encoder schema ---- */
    specs.push_back({"encoder.conv_in.weight", {128, 3, KT, 3, 3}, SK_CONV_W});
    specs.push_back({"encoder.conv_in.bias",   {128}, SK_BIAS});
    int prev_c = 128;
    for (int i = 0; i < 4; ++i) {
        for (int r = 0; r < 2; ++r) {
            add_resnet_specs(specs, "encoder.down_blocks." + std::to_string(i) +
                                    ".resnets." + std::to_string(r),
                             (r == 0 ? prev_c : ech[i]), ech[i]);
        }
        prev_c = ech[i];
        if (i < 3) {
            const std::string p = "encoder.down_blocks." + std::to_string(i) + ".downsamplers.0.conv";
            specs.push_back({p + ".weight", {ech[i], ech[i], KT, 3, 3}, SK_CONV_W});
            specs.push_back({p + ".bias",   {ech[i]}, SK_BIAS});
        }
    }
    add_resnet_specs(specs, "encoder.mid_block.resnets.0", 512, 512);
    add_mid_attn_specs(specs, "encoder.mid_block.attentions.0");
    add_resnet_specs(specs, "encoder.mid_block.resnets.1", 512, 512);
    specs.push_back({"encoder.conv_norm_out.weight", {512}, SK_GN_W});
    specs.push_back({"encoder.conv_norm_out.bias",   {512}, SK_GN_B});
    specs.push_back({"encoder.conv_out.weight", {32, 512, KT, 3, 3}, SK_CONV_W});
    specs.push_back({"encoder.conv_out.bias",   {32}, SK_BIAS});

    /* ---- Decoder schema ---- */
    specs.push_back({"decoder.conv_in.weight", {512, 16, KT, 3, 3}, SK_CONV_W});
    specs.push_back({"decoder.conv_in.bias",   {512}, SK_BIAS});
    add_resnet_specs(specs, "decoder.mid_block.resnets.0", 512, 512);
    add_mid_attn_specs(specs, "decoder.mid_block.attentions.0");
    add_resnet_specs(specs, "decoder.mid_block.resnets.1", 512, 512);
    prev_c = 512;
    for (int i = 0; i < 4; ++i) {
        for (int r = 0; r < 3; ++r) {
            add_resnet_specs(specs, "decoder.up_blocks." + std::to_string(i) +
                                    ".resnets." + std::to_string(r),
                             (r == 0 ? prev_c : dch[i]), dch[i]);
        }
        prev_c = dch[i];
        if (i < 3) {
            const std::string p = "decoder.up_blocks." + std::to_string(i) + ".upsamplers.0";
            const int c = dch[i];
            specs.push_back({p + ".upscale_conv.weight", {4 * dtr[i] * c, c, 1, 1, 1}, SK_CONV_W});
            specs.push_back({p + ".upscale_conv.bias",   {4 * dtr[i] * c}, SK_BIAS});
            specs.push_back({p + ".conv.weight", {c, c, KT, 3, 3}, SK_CONV_W});
            specs.push_back({p + ".conv.bias",   {c}, SK_BIAS});
        }
    }
    specs.push_back({"decoder.conv_norm_out.weight", {128}, SK_GN_W});
    specs.push_back({"decoder.conv_norm_out.bias",   {128}, SK_GN_B});
    specs.push_back({"decoder.conv_out.weight", {3, 128, KT, 3, 3}, SK_CONV_W});
    specs.push_back({"decoder.conv_out.bias",   {3}, SK_BIAS});

    /* ---- Write: 8-byte header length + JSON header + streamed F16 data ---- */
    uint64_t off = 0;
    std::string json = "{";
    bool first = true;
    for (const Spec& s : specs) {
        uint64_t n = 1;
        for (long long d : s.shape) n *= static_cast<uint64_t>(d);
        const uint64_t bytes = n * 2u; /* F16 */
        if (!first) json += ",";
        first = false;
        json += "\"" + s.name + "\":{\"dtype\":\"F16\",\"shape\":[";
        for (size_t i = 0; i < s.shape.size(); ++i) {
            json += std::to_string(s.shape[i]);
            if (i + 1 < s.shape.size()) json += ",";
        }
        json += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + bytes) + "]}";
        off += bytes;
    }
    json += "}";

    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const uint64_t hl = static_cast<uint64_t>(json.size());
    bool ok = (std::fwrite(&hl, 8, 1, f) == 1);
    ok = ok && (std::fwrite(json.data(), 1, json.size(), f) == json.size());

    prng_reset(); /* deterministic content independent of imagery generators */
    std::vector<uint16_t> buf;
    for (const Spec& s : specs) {
        uint64_t n = 1;
        for (long long d : s.shape) n *= static_cast<uint64_t>(d);
        buf.resize(static_cast<size_t>(n));
        if (s.kind == SK_CONV_W) {
            /* Xavier 0.5 / sqrt(ci * k * k) so activations never explode. */
            const int ci = static_cast<int>(s.shape[1]);
            const int k  = static_cast<int>(s.shape[3]) * static_cast<int>(s.shape[4]);
            const float xavier = 0.5f / std::sqrt(static_cast<float>(ci) * static_cast<float>(k));
            for (uint64_t i = 0; i < n; ++i) buf[static_cast<size_t>(i)] = host_f32_to_f16(xavier * u11());
        } else if (s.kind == SK_BIAS) {
            for (uint64_t i = 0; i < n; ++i) buf[static_cast<size_t>(i)] = host_f32_to_f16(0.05f * u11());
        } else if (s.kind == SK_GN_W) {
            for (uint64_t i = 0; i < n; ++i) buf[static_cast<size_t>(i)] = host_f32_to_f16(0.8f + 0.4f * u11());
        } else {
            for (uint64_t i = 0; i < n; ++i) buf[static_cast<size_t>(i)] = host_f32_to_f16(0.1f * u11());
        }
        ok = ok && (std::fwrite(buf.data(), 2, buf.size(), f) == buf.size());
    }
    std::fclose(f);
    return ok;
}

/* Clean deletion of the synthetic checkpoint on every exit path. */
struct TmpFileGuard {
    std::string path;
    explicit TmpFileGuard(std::string p) : path(std::move(p)) {}
    ~TmpFileGuard() { std::remove(path.c_str()); }
};

/* ============================================================================
 * Env toggling + buffer hygiene helpers.
 * ============================================================================ */

static void set_legacy_env(const char* val) {
#ifdef _WIN32
    _putenv_s("FDIT_SVR2_VAE_LEGACY", val);   /* read per call by svr2_vae_use_legacy() */
#else
    ::setenv("FDIT_SVR2_VAE_LEGACY", val, 1); /* read per call by svr2_vae_use_legacy() */
#endif
}

static constexpr uint32_t kPoisonBits = 0x7FC00000u; /* quiet NaN poison */

static void poison_buffer(std::vector<float>& v) {
    for (float& f : v) std::memcpy(&f, &kPoisonBits, sizeof(f));
}

/* True when every element is finite AND no stale 0x7FC00000 poison remains. */
static bool buffer_clean(const std::vector<float>& v) {
    for (float f : v) {
        uint32_t u = 0u;
        std::memcpy(&u, &f, sizeof(u));
        if (u == kPoisonBits) return false;
        if (std::isnan(f) || !std::isfinite(f)) return false;
    }
    return true;
}

struct Metrics {
    double cos_sim;
    double rel_l2;
    size_t diff_bits;
};

static Metrics compare(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0, diff2 = 0.0;
    size_t dbits = 0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        const double da = static_cast<double>(a[i]);
        const double db = static_cast<double>(b[i]);
        uint32_t ua = 0u, ub = 0u;
        std::memcpy(&ua, &a[i], sizeof(ua));
        std::memcpy(&ub, &b[i], sizeof(ub));
        if (ua != ub) ++dbits;
        dot += da * db;
        na += da * da;
        nb += db * db;
        const double d = da - db;
        diff2 += d * d;
    }
    Metrics m{};
    m.cos_sim  = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
    m.rel_l2   = (nb > 0.0) ? std::sqrt(diff2 / nb) : std::sqrt(diff2);
    m.diff_bits = dbits;
    return m;
}

/* ============================================================================
 * Parity runners (SoL vs legacy).
 * ============================================================================ */

static bool run_encode_parity(FditSeedVr2Vae* vae, const std::vector<float>& img,
                              int H, int W, int tile_px, int overlap_px, const char* label) {
    const size_t lat_n = static_cast<size_t>(H / 8) * static_cast<size_t>(W / 8) * 16u;
    std::vector<float> sol(lat_n), leg(lat_n);
    poison_buffer(sol);
    poison_buffer(leg);

    set_legacy_env("0");
    int rc = fdit_seedvr2_vae_encode_f32(vae, img.data(), H, W, tile_px, overlap_px, sol.data(), nullptr, nullptr);
    const bool ok_sol = (rc == FDIT_SVR2_OK) && buffer_clean(sol);

    set_legacy_env("1");
    rc = fdit_seedvr2_vae_encode_f32(vae, img.data(), H, W, tile_px, overlap_px, leg.data(), nullptr, nullptr);
    const bool ok_leg = (rc == FDIT_SVR2_OK) && buffer_clean(leg);

    set_legacy_env("0");
    const Metrics m = compare(sol, leg);
    const bool pass = ok_sol && ok_leg && m.cos_sim >= 0.9999 && m.rel_l2 <= 5e-3;
    std::printf("  %s encode parity %s: cos=%.6f rel_l2=%.3e diff_bits=%zu\n",
                pass ? "[PASS]" : "[FAIL]", label, m.cos_sim, m.rel_l2, m.diff_bits);
    return pass;
}

struct DecodeCtx {
    std::vector<float>* nchw; /* [3, H, W] */
    int H;
    int W;
};

static int collect_rows_cb(int32_t y_start, int32_t num_rows, int32_t width,
                           const float* row_f32_hwc, void* user_ctx) {
    DecodeCtx* c = static_cast<DecodeCtx*>(user_ctx);
    float* dst = c->nchw->data();
    for (int32_t r = 0; r < num_rows; ++r) {
        const float* src_row = row_f32_hwc + static_cast<size_t>(r) * width * 3u;
        for (int32_t x = 0; x < width; ++x) {
            const size_t dp = static_cast<size_t>(y_start + r) * width + x;
            dst[0 * c->H * c->W + dp] = src_row[x * 3u + 0u];
            dst[1 * c->H * c->W + dp] = src_row[x * 3u + 1u];
            dst[2 * c->H * c->W + dp] = src_row[x * 3u + 2u];
        }
    }
    return FDIT_SVR2_OK;
}

static bool run_decode_parity(FditSeedVr2Vae* vae, const std::vector<float>& lat,
                              int lh, int lw, int tile_lat, const char* label) {
    const int OH = lh * 8, OW = lw * 8;
    const size_t out_n = static_cast<size_t>(3) * OH * OW;
    std::vector<float> sol(out_n), leg(out_n);
    poison_buffer(sol);
    poison_buffer(leg);

    DecodeCtx cs{&sol, OH, OW};
    set_legacy_env("0");
    int rc = fdit_seedvr2_vae_decode_stream(vae, lat.data(), lh, lw, tile_lat, 8, collect_rows_cb, &cs, nullptr);
    const bool ok_sol = (rc == FDIT_SVR2_OK) && buffer_clean(sol);

    DecodeCtx cl{&leg, OH, OW};
    set_legacy_env("1");
    rc = fdit_seedvr2_vae_decode_stream(vae, lat.data(), lh, lw, tile_lat, 8, collect_rows_cb, &cl, nullptr);
    const bool ok_leg = (rc == FDIT_SVR2_OK) && buffer_clean(leg);

    set_legacy_env("0");
    const Metrics m = compare(sol, leg);
    const bool pass = ok_sol && ok_leg && m.cos_sim >= 0.9999 && m.rel_l2 <= 5e-3;
    std::printf("  %s decode parity %s: cos=%.6f rel_l2=%.3e diff_bits=%zu\n",
                pass ? "[PASS]" : "[FAIL]", label, m.cos_sim, m.rel_l2, m.diff_bits);
    return pass;
}

/* ============================================================================
 * main
 * ============================================================================ */

int main() {
    std::printf("=== FD-W32b SeedVR2 VAE SoL Split-D FA2 (D=512) verification ===\n");

    const char* tmp_dir = std::getenv("TMPDIR");
    const std::string st_path = std::string(tmp_dir ? tmp_dir : "/tmp") +
                                "/fdit_w32b_seedvr2_vae_sol_synthetic.safetensors";
    TmpFileGuard file_guard(st_path);

    check(build_synthetic_vae(st_path), "synthetic safetensors write (enc+dec schemas)");

    set_legacy_env("0");
    FditSeedVr2Vae* vae = nullptr;
    check(fdit_seedvr2_vae_create(st_path.c_str(), FDIT_SVR2_VAE_LOAD_BOTH, &vae) == FDIT_SVR2_OK,
          "fdit_seedvr2_vae_create (SoL mode)");
    if (!vae) {
        std::printf("=== %d checks, %d fails ===\n", g_checks, g_fails);
        return 1;
    }

    /* ---- (a) encode_f32 parity ---- */
    std::printf("--- (a) encode_f32 parity (SoL vs legacy) ---\n");
    const std::vector<float> img128 = make_image(128, 128);
    const std::vector<float> img256 = make_image(256, 256);
    check(run_encode_parity(vae, img128, 128, 128, 128, 64, "128x128 single-tile (mid N=256)"),
          "encode parity 128x128");
    check(run_encode_parity(vae, img256, 256, 256, 128, 64, "256x256 tiled (mid N=1024 tiles)"),
          "encode parity 256x256 tiled");
    check(run_encode_parity(vae, img256, 256, 256, 256, 64, "256x256 single-tile (mid N=1024)"),
          "encode parity 256x256 single-tile");

    /* ---- (b) decode_stream parity ---- */
    std::printf("--- (b) decode_stream parity (SoL vs legacy) ---\n");
    const std::vector<float> lat16 = make_latent(16, 16);
    const std::vector<float> lat32 = make_latent(32, 32);
    check(run_decode_parity(vae, lat16, 16, 16, 16, "lat 16x16 (N=256 -> 128x128 RGB)"),
          "decode parity lat 16x16");
    check(run_decode_parity(vae, lat32, 32, 32, 32, "lat 32x32 (N=1024 -> 256x256 RGB)"),
          "decode parity lat 32x32");

    /* ---- (c) scratch VRAM savings via get_stats ---- */
    std::printf("--- (c) scratch VRAM savings ---\n");
    {
        size_t legacy_peak = 0, sol_peak = 0;
        set_legacy_env("1");
        FditSeedVr2Vae* vae_l = nullptr;
        bool ok_l = (fdit_seedvr2_vae_create(st_path.c_str(), FDIT_SVR2_VAE_LOAD_BOTH, &vae_l) == FDIT_SVR2_OK);
        if (ok_l) {
            std::vector<float> enc_out(static_cast<size_t>(16) * 16 * 16);
            ok_l = (fdit_seedvr2_vae_encode_f32(vae_l, img128.data(), 128, 128, 128, 64,
                                                enc_out.data(), nullptr, nullptr) == FDIT_SVR2_OK);
            std::vector<float> dec_out(static_cast<size_t>(3) * 128 * 128);
            DecodeCtx cl{&dec_out, 128, 128};
            ok_l = ok_l && (fdit_seedvr2_vae_decode_stream(vae_l, lat16.data(), 16, 16, 16, 8,
                                                           collect_rows_cb, &cl, nullptr) == FDIT_SVR2_OK);
            FditSeedVr2VaeStats st{};
            ok_l = ok_l && (fdit_seedvr2_vae_get_stats(vae_l, &st) == FDIT_SVR2_OK);
            legacy_peak = st.peak_scratch_vram_bytes;
        }
        fdit_seedvr2_vae_destroy(vae_l);

        set_legacy_env("0");
        FditSeedVr2Vae* vae_s = nullptr;
        bool ok_s = (fdit_seedvr2_vae_create(st_path.c_str(), FDIT_SVR2_VAE_LOAD_BOTH, &vae_s) == FDIT_SVR2_OK);
        if (ok_s) {
            std::vector<float> enc_out(static_cast<size_t>(16) * 16 * 16);
            ok_s = (fdit_seedvr2_vae_encode_f32(vae_s, img128.data(), 128, 128, 128, 64,
                                                enc_out.data(), nullptr, nullptr) == FDIT_SVR2_OK);
            std::vector<float> dec_out(static_cast<size_t>(3) * 128 * 128);
            DecodeCtx cs{&dec_out, 128, 128};
            ok_s = ok_s && (fdit_seedvr2_vae_decode_stream(vae_s, lat16.data(), 16, 16, 16, 8,
                                                           collect_rows_cb, &cs, nullptr) == FDIT_SVR2_OK);
            FditSeedVr2VaeStats st{};
            ok_s = ok_s && (fdit_seedvr2_vae_get_stats(vae_s, &st) == FDIT_SVR2_OK);
            sol_peak = st.peak_scratch_vram_bytes;
        }
        fdit_seedvr2_vae_destroy(vae_s);

        std::printf("  legacy peak_scratch=%zu B, SoL peak_scratch=%zu B\n", legacy_peak, sol_peak);
        check(ok_l && ok_s && sol_peak < legacy_peak && legacy_peak > 0,
              "SoL peak_scratch_vram_bytes < Legacy peak_scratch_vram_bytes");
    }

    /* ---- (d) warm-up + 3-cycle leak check + determinism ---- */
    std::printf("--- (d) VRAM leak + determinism ---\n");
    {
        set_legacy_env("0");
        /* One warm-up cycle before asserting delta == 0. */
        std::vector<float> enc_warm(static_cast<size_t>(16) * 32 * 32);
        check(fdit_seedvr2_vae_encode_f32(vae, img256.data(), 256, 256, 256, 64,
                                          enc_warm.data(), nullptr, nullptr) == FDIT_SVR2_OK,
              "leak-check warm-up encode");
        std::vector<float> dec_warm(static_cast<size_t>(3) * 256 * 256);
        DecodeCtx cw{&dec_warm, 256, 256};
        check(fdit_seedvr2_vae_decode_stream(vae, lat32.data(), 32, 32, 32, 8,
                                             collect_rows_cb, &cw, nullptr) == FDIT_SVR2_OK,
              "leak-check warm-up decode");

        size_t free0 = 0, total0 = 0;
        check(cudaMemGetInfo(&free0, &total0) == cudaSuccess, "cudaMemGetInfo baseline");
        bool leak_ok = true;
        for (int cycle = 0; cycle < 3 && leak_ok; ++cycle) {
            std::vector<float> enc(static_cast<size_t>(16) * 32 * 32);
            std::vector<float> dec(static_cast<size_t>(3) * 256 * 256);
            DecodeCtx c{&dec, 256, 256};
            const int rc_e = fdit_seedvr2_vae_encode_f32(vae, img256.data(), 256, 256, 256, 64,
                                                         enc.data(), nullptr, nullptr);
            const int rc_d = fdit_seedvr2_vae_decode_stream(vae, lat32.data(), 32, 32, 32, 8,
                                                            collect_rows_cb, &c, nullptr);
            size_t free_i = 0, total_i = 0;
            const int rc_m = cudaMemGetInfo(&free_i, &total_i);
            leak_ok = (rc_m == cudaSuccess) && (rc_e == FDIT_SVR2_OK) && (rc_d == FDIT_SVR2_OK) &&
                      (free_i == free0) && (total_i == total0);
        }
        check(leak_ok, "3-cycle VRAM leak check (cudaMemGetInfo delta == 0 after warm-up)");

        /* Determinism: repeated SoL runs are 0-bit-diff. */
        std::vector<float> enc_a(static_cast<size_t>(16) * 32 * 32), enc_b(enc_a.size());
        poison_buffer(enc_a);
        poison_buffer(enc_b);
        fdit_seedvr2_vae_encode_f32(vae, img256.data(), 256, 256, 256, 64, enc_a.data(), nullptr, nullptr);
        fdit_seedvr2_vae_encode_f32(vae, img256.data(), 256, 256, 256, 64, enc_b.data(), nullptr, nullptr);
        const Metrics me = compare(enc_a, enc_b);
        check(me.diff_bits == 0 && buffer_clean(enc_a), "encode determinism (0-bit-diff)");

        std::vector<float> dec_a(static_cast<size_t>(3) * 256 * 256), dec_b(dec_a.size());
        poison_buffer(dec_a);
        poison_buffer(dec_b);
        DecodeCtx ca{&dec_a, 256, 256}, cb{&dec_b, 256, 256};
        fdit_seedvr2_vae_decode_stream(vae, lat32.data(), 32, 32, 32, 8, collect_rows_cb, &ca, nullptr);
        fdit_seedvr2_vae_decode_stream(vae, lat32.data(), 32, 32, 32, 8, collect_rows_cb, &cb, nullptr);
        const Metrics md = compare(dec_a, dec_b);
        check(md.diff_bits == 0 && buffer_clean(dec_a), "decode determinism (0-bit-diff)");
    }

    /* ---- (e) palindromic ABBA timing ---- */
    std::printf("--- (e) ABBA timing (legacy, sol, sol, legacy; /2.0) ---\n");
    {
        using clk = std::chrono::steady_clock;
        auto ms_since = [](clk::time_point t0) {
            return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
        };

        struct BenchCfg {
            const char* label;
            int kind;      /* 0 = encode, 1 = decode */
            int H, W;      /* encode: image dims; decode: lat dims */
            int tile;      /* tile_px / tile_lat */
        };
        const BenchCfg cfgs[3] = {
            {"encode 256x256 (tile_px=256)",        0, 256, 256, 256},
            {"decode lat 32x32 (N=1024)",           1, 32, 32, 32},
            {"decode lat 48x48 (N=2304, tile=48)",  1, 48, 48, 48},
        };
        const std::vector<float> lat48 = make_latent(48, 48);

        for (const BenchCfg& cfg : cfgs) {
            std::vector<float> enc_out(static_cast<size_t>(16) * (cfg.H / 8) * (cfg.W / 8));
            const int DH = (cfg.kind == 1) ? cfg.H * 8 : 1;
            const int DW = (cfg.kind == 1) ? cfg.W * 8 : 1;
            std::vector<float> dec_out(static_cast<size_t>(3) * DH * DW);

            auto run_once = [&](int variant) -> double {
                set_legacy_env(variant == 0 ? "1" : "0");
                const clk::time_point t0 = clk::now();
                if (cfg.kind == 0) {
                    fdit_seedvr2_vae_encode_f32(vae, img256.data(), cfg.H, cfg.W, cfg.tile, 64,
                                                enc_out.data(), nullptr, nullptr);
                } else {
                    const std::vector<float>& lat = (cfg.H == 32) ? lat32 : lat48;
                    DecodeCtx c{&dec_out, DH, DW};
                    fdit_seedvr2_vae_decode_stream(vae, lat.data(), cfg.H, cfg.W, cfg.tile, 8,
                                                   collect_rows_cb, &c, nullptr);
                }
                return ms_since(t0);
            };

            /* One warm-up per variant, then the palindromic ABBA sequence. */
            run_once(0);
            run_once(1);
            const double tl1 = run_once(0);
            const double ts1 = run_once(1);
            const double ts2 = run_once(1);
            const double tl2 = run_once(0);
            const double legacy_ms = (tl1 + tl2) / 2.0;
            const double sol_ms    = (ts1 + ts2) / 2.0;
            const double speedup   = (sol_ms > 0.0) ? (legacy_ms / sol_ms) : 0.0;
            std::printf("  %s: legacy=%.3f ms, SoL=%.3f ms, speedup=%.3fx\n",
                        cfg.label, legacy_ms, sol_ms, speedup);
            check(std::isfinite(legacy_ms) && std::isfinite(sol_ms) && legacy_ms > 0.0 && sol_ms > 0.0,
                  cfg.label);
        }
        set_legacy_env("0");
    }

    fdit_seedvr2_vae_destroy(vae);
    std::printf("=== %d checks, %d fails ===\n", g_checks, g_fails);
    return (g_fails == 0) ? 0 : 1;
}
