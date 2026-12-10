/*
 * Ferrite-DiT FD-W31z — AlphaAnything mid_stage Pure-PTX FP16 Tensor-Core
 * FlashAttention-2 (ad_cross_attn_fa2_sol_kernel<32/64>) standalone suite.
 *
 * 100% self-contained: generates a valid deterministic synthetic .safetensors in
 * /tmp/fdit_test_ad_fa2_<pid>.safetensors matching fdit_alpha_decoder_create's exact
 * schema (sc = {256, 256, 128, 64, 32}, rgb_in = 256, up_rgb_c = {256, 128, 64, 32},
 * rank = 8, head_c = 32, small deterministic non-zero FP32 weights) and deletes it
 * cleanly on exit. Zero external checkpoint needed!
 *
 * Verification layers:
 *   1) create/get_info contract for attention_heads = 8 (hd = 32), 4 (hd = 64) and
 *      16 (hd = 16, legacy fallback unaffected).
 *   2) SoL-vs-legacy parity (FDIT_ALPHA_ATTN_LEGACY=1): cos >= 0.9999, max_abs <= 1e-2,
 *      all finite, no stale 0x7FC00000u poison on
 *        a) hd=32 odd small mid 13x17 (N0=221, vs scalar legacy!)
 *        b) hd=32 mid 32x32 (N0=1024, vs tiled cuBLASLt legacy!)
 *        c) hd=64 odd small mid 13x17 (N0=221, vs generic scalar legacy!)
 *        d) hd=64 mid 32x32 (N0=1024, vs tiled cuBLASLt legacy!)
 *   3) Warm-up once, then cudaMemGetInfo delta == 0 asserted across 3 repeated cycles
 *      (0 B VRAM leak) + determinism check (0-bit-diff across 2 SoL runs).
 *   4) True palindromic ABBA timing (legacy, sol, sol, legacy; 1 warm-up per variant;
 *      /2.0) printing legacy_ms, sol_ms, speedup=legacy/sol on hd=32 mid 15x15 (N0=225,
 *      scalar fallback!), hd=32 mid 32x32 (N0=1024), hd=32 mid 64x64 (N0=4096) and
 *      hd=64 mid 32x32 (N0=1024).
 *
 * CUDA test hygiene: every host->device transfer inside the library uses cudaMalloc +
 * cudaMemcpyHostToDevice with byte counts multiplied by sizeof(T); output buffers are
 * poisoned with the 0x7FC00000 NaN bit pattern before every run and checked for staleness
 * after; no host vector .data() is ever passed directly to a kernel; NaN checks use
 * std::isnan with uint32_t bit compare. Apache-2.0.
 */

#include "fdit_alpha_decoder.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#ifdef _WIN32
  #include <process.h>
#else
  #include <unistd.h>
#endif

#include <string>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char* what) {
    if (!cond) { ++g_fail; std::printf("  FAIL: %s\n", what); }
    else       { std::printf("  ok:   %s\n", what); }
}

/* ---- NaN-bit hygiene helpers (std::isnan + uint32_t bit compare) ---- */

bool nan_bits_equal(float a, float b) {
    uint32_t ua, ub;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    return ua == ub;
}

bool all_finite(const std::vector<float>& v) {
    for (float x : v) if (std::isnan(x) || std::isinf(x)) return false;
    return true;
}

/* Stale-output poison pattern: fp32 NaN bits 0x7FC00000 written into every output buffer
 * before each run; any surviving element means the kernel/DMA never wrote it. */
const uint32_t kPoisonBits = 0x7FC00000u;

float poison_value() { float f; std::memcpy(&f, &kPoisonBits, 4); return f; }

void poison(std::vector<float>& v) {
    const float p = poison_value();
    for (float& x : v) x = p;
}

bool has_poison(const std::vector<float>& v) {
    const uint32_t* u = reinterpret_cast<const uint32_t*>(v.data());
    for (size_t i = 0; i < v.size(); ++i) if (u[i] == kPoisonBits) return true;
    return false;
}

double cos_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na  += static_cast<double>(a[i]) * a[i];
        nb  += static_cast<double>(b[i]) * b[i];
    }
    return (na > 0.0 && nb > 0.0) ? dot / std::sqrt(na * nb) : 0.0;
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = std::fabs(static_cast<double>(a[i]) - b[i]);
        if (d > m) m = d;
    }
    return m;
}

bool bit_identical(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    const uint32_t* ua = reinterpret_cast<const uint32_t*>(a.data());
    const uint32_t* ub = reinterpret_cast<const uint32_t*>(b.data());
    for (size_t i = 0; i < a.size(); ++i) if (ua[i] != ub[i]) return false;
    return true;
}

void set_legacy_env(const char* val) {
#ifdef _WIN32
    _putenv_s("FDIT_ALPHA_ATTN_LEGACY", val);   /* read per call by ad_cross_attn_use_legacy() */
#else
    ::setenv("FDIT_ALPHA_ATTN_LEGACY", val, 1); /* read per call by ad_cross_attn_use_legacy() */
#endif
}

/* ============================================================================
 * Synthetic safetensors writer (F32 tensors, deterministic content).
 * ========================================================================== */

struct StTensor {
    std::string name;
    std::vector<long long> shape;
    std::vector<float> data;   /* F32 payload */
};

bool write_safetensors_f32(const std::string& path, const std::vector<StTensor>& ts) {
    uint64_t off = 0;
    std::string json = "{";
    bool first = true;
    for (const StTensor& t : ts) {
        uint64_t n = 1;
        for (long long d : t.shape) n *= static_cast<uint64_t>(d);
        if (n != t.data.size()) return false;
        const uint64_t bytes = n * 4u;
        if (!first) json += ",";
        first = false;
        json += "\"" + t.name + "\":{\"dtype\":\"F32\",\"shape\":[";
        for (size_t i = 0; i < t.shape.size(); ++i) {
            json += std::to_string(t.shape[i]);
            if (i + 1 < t.shape.size()) json += ",";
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
    for (const StTensor& t : ts) {
        if (t.data.empty()) continue;
        ok = ok && (std::fwrite(t.data.data(), 4, t.data.size(), f) == t.data.size());
    }
    std::fclose(f);
    return ok;
}

/* Deterministic SplitMix64 PRNG -> uniform value in [-1, 1] (platform-stable, never
 * phase-locked to any spatial stride like sin(0.7*i) was: 0.7*9 ~ 2pi aliased every
 * 3x3 conv tap group into near-identical values and destabilized GroupNorm stats). */
float u11(size_t& s) {
    uint64_t z = (++s) * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    const uint32_t lo = static_cast<uint32_t>(z);
    return (static_cast<float>(lo) / 2147483648.0f) - 1.0f;   /* [-1, 1] */
}

struct ModelBuilder {
    std::vector<StTensor> ts;

    void add_conv3d(const std::string& stem, int co, int ci, int k, bool bias, size_t& seed) {
        const float xavier = 1.0f / std::sqrt(static_cast<float>(ci) * static_cast<float>(k) * static_cast<float>(k));
        StTensor w; w.name = stem + ".weight"; w.shape = {co, ci, 1, k, k};
        w.data.resize(static_cast<size_t>(co) * ci * k * k);
        for (size_t i = 0; i < w.data.size(); ++i) w.data[i] = xavier * u11(seed);
        ts.push_back(std::move(w));
        if (bias) {
            StTensor b; b.name = stem + ".bias"; b.shape = {co}; b.data.resize(co);
            for (int i = 0; i < co; ++i) b.data[i] = 0.05f * u11(seed);
            ts.push_back(std::move(b));
        }
    }
    void add_conv2d(const std::string& stem, int co, int ci, int k, bool bias, size_t& seed) {
        const float xavier = 1.0f / std::sqrt(static_cast<float>(ci) * static_cast<float>(k) * static_cast<float>(k));
        StTensor w; w.name = stem + ".weight"; w.shape = {co, ci, k, k};
        w.data.resize(static_cast<size_t>(co) * ci * k * k);
        for (size_t i = 0; i < w.data.size(); ++i) w.data[i] = xavier * u11(seed);
        ts.push_back(std::move(w));
        if (bias) {
            StTensor b; b.name = stem + ".bias"; b.shape = {co}; b.data.resize(co);
            for (int i = 0; i < co; ++i) b.data[i] = 0.05f * u11(seed);
            ts.push_back(std::move(b));
        }
    }
    void add_gn(const std::string& stem, int c, size_t& seed) {
        StTensor w; w.name = stem + ".weight"; w.shape = {c}; w.data.resize(c);
        for (int i = 0; i < c; ++i) w.data[i] = 1.0f + 0.05f * u11(seed);
        ts.push_back(std::move(w));
        StTensor b; b.name = stem + ".bias"; b.shape = {c}; b.data.resize(c);
        for (int i = 0; i < c; ++i) b.data[i] = 0.05f * u11(seed);
        ts.push_back(std::move(b));
    }
    void add_resblk(const std::string& stem, int c, size_t& seed) {
        add_gn(stem + ".norm1", c, seed);
        add_conv3d(stem + ".conv1", c, c, 3, true, seed);
        add_gn(stem + ".norm2", c, seed);
        add_conv3d(stem + ".conv2", c, c, 3, true, seed);
    }
    void add_locon(const std::string& stem, int rgb_c, int out_c, int rank, size_t& seed) {
        add_conv3d(stem + ".lora_A", rank, rgb_c, 1, false, seed);   /* has_bias=false! */
        add_conv3d(stem + ".lora_B", out_c, rank, 3, false, seed);   /* has_bias=false! */
    }
    void add_gate(const std::string& name) {
        StTensor g; g.name = name; g.shape = {}; g.data = {0.5f};   /* scalar [] tensor */
        ts.push_back(std::move(g));
    }
};

/* Schema exactly matching fdit_alpha_decoder_create:
 * sc = {256, 256, 128, 64, 32}, rgb_in = 256, up_rgb_c = {256, 128, 64, 32},
 * rank = 8, head_c = 32. */
bool build_synthetic_model(const std::string& path) {
    const int sc[5]      = {256, 256, 128, 64, 32};
    const int rgb_in     = 256;
    const int rank       = 8;
    const int head_c     = 32;
    const int up_rgb_c[4] = {256, 128, 64, 32};

    ModelBuilder mb;
    size_t seed = 1;

    /* alpha_init */
    mb.add_conv3d("alpha_init.proj", sc[0], rgb_in, 1, true, seed);
    mb.add_gn("alpha_init.norm", sc[0], seed);
    mb.add_conv3d("alpha_init.spatial", sc[0], sc[0], 3, true, seed);

    /* mid_stage */
    for (int j = 0; j < 2; ++j) {
        mb.add_locon("mid_stage.injections." + std::to_string(j), rgb_in, sc[0], rank, seed);
        mb.add_resblk("mid_stage.blocks." + std::to_string(j), sc[0], seed);
    }
    mb.add_gate("mid_stage.injection_gate");
    mb.add_gn("mid_stage.cross_attention.alpha_norm", sc[0], seed);
    mb.add_gn("mid_stage.cross_attention.rgb_norm", rgb_in, seed);
    mb.add_conv2d("mid_stage.cross_attention.to_q", sc[0], sc[0], 1, true, seed);   /* is_3d=false! */
    mb.add_conv2d("mid_stage.cross_attention.to_k", sc[0], rgb_in, 1, true, seed);
    mb.add_conv2d("mid_stage.cross_attention.to_v", sc[0], rgb_in, 1, true, seed);
    mb.add_conv2d("mid_stage.cross_attention.to_out", sc[0], sc[0], 1, true, seed);

    /* up_stages[0..3] */
    for (int s = 0; s < 4; ++s) {
        const int cin = sc[s], cout = sc[s + 1];
        const std::string sp = "up_stages." + std::to_string(s) + ".";
        if (cin != cout) mb.add_conv3d(sp + "transition", cout, cin, 3, true, seed);
        for (int j = 0; j < 3; ++j) {
            mb.add_locon(sp + "injections." + std::to_string(j), up_rgb_c[s], cout, rank, seed);
        }
        mb.add_gate(sp + "injection_gate");
        for (int j = 0; j < 2; ++j) mb.add_resblk(sp + "blocks." + std::to_string(j), cout, seed);
        if (s < 3) mb.add_conv3d(sp + "upsample.conv", cout, cout, 3, true, seed);
        /* s == 3 must NOT have upsample.conv.weight (has_up must equal s < 3)! */
    }

    /* ea_score_head */
    mb.add_conv3d("ea_score_head.input", head_c, sc[4], 3, true, seed);
    mb.add_resblk("ea_score_head.blocks.0", head_c, seed);
    mb.add_resblk("ea_score_head.blocks.1", head_c, seed);
    mb.add_conv3d("ea_score_head.output", 1, head_c, 3, true, seed);

    return write_safetensors_f32(path, mb.ts);
}

/* Clean deletion of the synthetic checkpoint on every exit path. */
struct TmpFileGuard {
    std::string path;
    explicit TmpFileGuard(std::string p) : path(std::move(p)) {}
    ~TmpFileGuard() { std::remove(path.c_str()); }
};

/* ============================================================================
 * Run context: deterministic synthetic VAE taps + poisoned output buffers.
 * ========================================================================== */

struct RunCtx {
    fdit_alpha_decoder_t* dec = nullptr;
    int base_h = 0, base_w = 0;

    std::vector<float> tap_conv_in;
    std::vector<float> tap_mid[2];
    std::vector<float> tap_up0[3], tap_up1[3], tap_up2[3], tap_up3[3];
    FditAlphaVaeTaps taps{};

    std::vector<float> alpha, score;
    std::vector<float> alpha_snap, score_snap;   /* per-mode snapshots for parity */

    void snapshot() { alpha_snap = alpha; score_snap = score; }

    void setup(int bh, int bw) {
        base_h = bh; base_w = bw;
        const int px0 = bh * bw;
        const int px1 = px0 * 4;
        const int px2 = px0 * 16;
        const int px3 = px0 * 64;
        tap_conv_in.assign(static_cast<size_t>(256) * px0, 0.0f);
        for (int j = 0; j < 2; ++j) tap_mid[j].assign(static_cast<size_t>(256) * px0, 0.0f);
        for (int j = 0; j < 3; ++j) {
            tap_up0[j].assign(static_cast<size_t>(256) * px0, 0.0f);
            tap_up1[j].assign(static_cast<size_t>(128) * px1, 0.0f);
            tap_up2[j].assign(static_cast<size_t>(64) * px2, 0.0f);
            tap_up3[j].assign(static_cast<size_t>(32) * px3, 0.0f);
        }
        /* Deterministic non-zero FP32 tap content in [-1, 1] via SplitMix64 PRNG. */
        size_t seed = 7;
        auto fill = [&](std::vector<float>& v) {
            for (float& x : v) x = u11(seed);
        };
        fill(tap_conv_in);
        for (int j = 0; j < 2; ++j) fill(tap_mid[j]);
        for (int j = 0; j < 3; ++j) { fill(tap_up0[j]); fill(tap_up1[j]); fill(tap_up2[j]); fill(tap_up3[j]); }

        std::memset(&taps, 0, sizeof(taps));
        taps.rgb_conv_in   = tap_conv_in.data();   /* host FP32 pointers ... */
        taps.rgb_mid[0]    = tap_mid[0].data();
        taps.rgb_mid[1]    = tap_mid[1].data();
        for (int j = 0; j < 3; ++j) {
            taps.rgb_up0[j] = tap_up0[j].data();
            taps.rgb_up1[j] = tap_up1[j].data();
            taps.rgb_up2[j] = tap_up2[j].data();
            taps.rgb_up3[j] = tap_up3[j].data();
        }
        taps.taps_are_device = 0;                  /* ... library does cudaMalloc + H2D itself! */

        const size_t full_px = static_cast<size_t>(bh * 8) * static_cast<size_t>(bw * 8);
        alpha.assign(full_px, poison_value());
        score.assign(full_px, poison_value());
    }

    int run(bool legacy) {
        set_legacy_env(legacy ? "1" : "0");
        poison(alpha);
        poison(score);
        return fdit_alpha_decoder_run_from_taps_f32(
            dec, &taps, base_h, base_w, alpha.data(), score.data(), 0, nullptr);
    }

    bool outputs_clean() const {
        return all_finite(alpha) && all_finite(score) && !has_poison(alpha) && !has_poison(score);
    }
};

double time_run(RunCtx& ctx, bool legacy) {
    set_legacy_env(legacy ? "1" : "0");
    const auto t0 = std::chrono::steady_clock::now();
    const int rc = fdit_alpha_decoder_run_from_taps_f32(
        ctx.dec, &ctx.taps, ctx.base_h, ctx.base_w, ctx.alpha.data(), ctx.score.data(), 0, nullptr);
    const auto t1 = std::chrono::steady_clock::now();
    if (rc != 0) { ++g_fail; std::printf("  FAIL: timed run rc=%d\n", rc); }
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

/* True palindromic ABBA: legacy, sol, sol, legacy (1 warm-up per variant), /2.0. */
void abba_timing(RunCtx& ctx, const char* label) {
    time_run(ctx, true);    /* warm-up legacy variant */
    time_run(ctx, false);   /* warm-up SoL variant */
    const double l1 = time_run(ctx, true);
    const double s1 = time_run(ctx, false);
    const double s2 = time_run(ctx, false);
    const double l2 = time_run(ctx, true);
    const double legacy_ms = (l1 + l2) / 2.0;
    const double sol_ms    = (s1 + s2) / 2.0;
    std::printf("  ABBA %s: legacy_ms=%.4f sol_ms=%.4f speedup=%.3fx\n",
                label, legacy_ms, sol_ms, (sol_ms > 0.0) ? (legacy_ms / sol_ms) : 0.0);
}

void parity_check(const std::vector<float>& sol_a, const std::vector<float>& leg_a,
                  const std::vector<float>& sol_s, const std::vector<float>& leg_s,
                  const char* label) {
    const bool clean = all_finite(sol_a) && all_finite(leg_a) &&
                       all_finite(sol_s) && all_finite(leg_s) &&
                       !has_poison(sol_a) && !has_poison(leg_a) &&
                       !has_poison(sol_s) && !has_poison(leg_s);
    check(clean, label);
    if (!clean) return;
    const double ca = cos_sim(sol_a, leg_a);
    const double ma = max_abs_diff(sol_a, leg_a);
    const double cs = cos_sim(sol_s, leg_s);
    std::printf("       %s: cos=%.8f max_abs=%.6e score_cos=%.8f\n", label, ca, ma, cs);
    check(ca >= 0.9999, label);
    check(ma <= 1e-2, label);
    check(cs >= 0.9999, label);
}

} /* namespace */

int main() {
    std::printf("== FD-W31z AlphaAnything mid_stage Pure-PTX FP16 TC FlashAttention-2 suite ==\n");

    /* NaN-bit hygiene pattern used across the suite: std::isnan + uint32_t bit compare. */
    const float p = poison_value();
    check(std::isnan(p) && nan_bits_equal(p, p), "poison pattern is NaN and bit-stable under memcpy");

    /* ---- 1) synthetic checkpoint (cleaned up on every exit path) ---- */
    char path_buf[128];
#ifdef _WIN32
    const int pid = _getpid();
#else
    const int pid = static_cast<int>(::getpid());
#endif
    std::snprintf(path_buf, sizeof(path_buf), "/tmp/fdit_test_ad_fa2_%d.safetensors", pid);
    const std::string st_path(path_buf);
    TmpFileGuard file_guard(st_path);

    check(build_synthetic_model(st_path), "synthetic safetensors written");
    if (g_fail != 0) { std::printf("RESULT: FAIL (%d)\n", g_fail); return 1; }

    /* ---- 2) create decoders for hd=32 / hd=64 / hd=16 ---- */
    fdit_alpha_decoder_t* dec32 = nullptr;
    fdit_alpha_decoder_t* dec64 = nullptr;
    fdit_alpha_decoder_t* dec16 = nullptr;
    check(fdit_alpha_decoder_create(st_path.c_str(), 8.0f, 8, &dec32) == 0 && dec32 != nullptr,
          "create attention_heads=8 (hd=32)");
    check(fdit_alpha_decoder_create(st_path.c_str(), 8.0f, 4, &dec64) == 0 && dec64 != nullptr,
          "create attention_heads=4 (hd=64)");
    check(fdit_alpha_decoder_create(st_path.c_str(), 8.0f, 16, &dec16) == 0 && dec16 != nullptr,
          "create attention_heads=16 (hd=16 fallback)");
    if (!dec32 || !dec64 || !dec16) {
        std::printf("RESULT: FAIL (%d)\n", g_fail);
        return 1;
    }

    FditAlphaDecoderInfo info{};
    check(fdit_alpha_decoder_get_info(dec32, &info) == 0 && info.attention_heads == 8 &&
          info.stage_channels[0] == 256 && info.injection_rank == 8 && info.head_channels == 32,
          "get_info heads=8 schema");
    check(fdit_alpha_decoder_get_info(dec64, &info) == 0 && info.attention_heads == 4,
          "get_info heads=4 schema");

    /* ---- 3) parity: SoL vs FDIT_ALPHA_ATTN_LEGACY=1 ---- */
    RunCtx ctx_a, ctx_b, ctx_c, ctx_d;

    ctx_a.dec = dec32; ctx_a.setup(13, 17);            /* N0=221 odd small, scalar legacy! */
    ctx_b.dec = dec32; ctx_b.setup(32, 32);            /* N0=1024 tiled cuBLASLt legacy! */
    ctx_c.dec = dec64; ctx_c.setup(13, 17);            /* N0=221 generic scalar legacy! */
    ctx_d.dec = dec64; ctx_d.setup(32, 32);            /* N0=1024 tiled cuBLASLt legacy! */

    check(ctx_a.run(false) == 0, "run SoL hd=32 mid 13x17 (N0=221)");
    ctx_a.snapshot();
    check(ctx_a.run(true) == 0, "run legacy hd=32 mid 13x17 (scalar fallback)");
    parity_check(ctx_a.alpha_snap, ctx_a.alpha, ctx_a.score_snap, ctx_a.score,
                 "parity a) hd=32 odd 13x17 SoL vs scalar legacy");

    check(ctx_b.run(false) == 0, "run SoL hd=32 mid 32x32 (N0=1024)");
    ctx_b.snapshot();
    check(ctx_b.run(true) == 0, "run legacy hd=32 mid 32x32 (tiled cuBLASLt)");
    parity_check(ctx_b.alpha_snap, ctx_b.alpha, ctx_b.score_snap, ctx_b.score,
                 "parity b) hd=32 32x32 SoL vs tiled cuBLASLt legacy");

    check(ctx_c.run(false) == 0, "run SoL hd=64 mid 13x17 (N0=221)");
    ctx_c.snapshot();
    check(ctx_c.run(true) == 0, "run legacy hd=64 mid 13x17 (generic scalar)");
    parity_check(ctx_c.alpha_snap, ctx_c.alpha, ctx_c.score_snap, ctx_c.score,
                 "parity c) hd=64 odd 13x17 SoL vs generic scalar legacy");

    check(ctx_d.run(false) == 0, "run SoL hd=64 mid 32x32 (N0=1024)");
    ctx_d.snapshot();
    check(ctx_d.run(true) == 0, "run legacy hd=64 mid 32x32 (tiled cuBLASLt)");
    parity_check(ctx_d.alpha_snap, ctx_d.alpha, ctx_d.score_snap, ctx_d.score,
                 "parity d) hd=64 32x32 SoL vs tiled cuBLASLt legacy");

    /* ---- 4) hd=16 fallback unaffected (generic scalar path in BOTH modes) ---- */
    RunCtx ctx_e;
    ctx_e.dec = dec16; ctx_e.setup(13, 17);
    check(ctx_e.run(false) == 0 && ctx_e.outputs_clean(), "hd=16 SoL run finite/clean (fallback)");
    check(ctx_e.run(true) == 0 && ctx_e.outputs_clean(), "hd=16 legacy run finite/clean (fallback)");

    /* ---- 5) warm-up + 3-cycle 0 B VRAM leak check + determinism (hd=32, 32x32) ---- */
    check(ctx_b.run(false) == 0, "warm-up run before leak check");
    size_t free0 = 0, tot0 = 0;
    check(cudaMemGetInfo(&free0, &tot0) == cudaSuccess, "cudaMemGetInfo baseline");
    bool leak_ok = true;
    for (int i = 0; i < 3; ++i) {
        if (ctx_b.run(false) != 0) { leak_ok = false; break; }
    }
    size_t free1 = 0, tot1 = 0;
    check(leak_ok && cudaMemGetInfo(&free1, &tot1) == cudaSuccess, "3 repeated SoL cycles ran");
    const long long delta = static_cast<long long>(free1) - static_cast<long long>(free0);
    check(delta == 0, "0 B VRAM leak: cudaMemGetInfo delta == 0 across 3 cycles");

    check(ctx_b.run(false) == 0, "determinism run #1 (SoL)");
    std::vector<float> det_alpha = ctx_b.alpha, det_score = ctx_b.score;
    check(ctx_b.run(false) == 0, "determinism run #2 (SoL)");
    check(bit_identical(det_alpha, ctx_b.alpha) && bit_identical(det_score, ctx_b.score),
          "determinism: 0-bit-diff across 2 SoL runs");

    /* ---- 6) true palindromic ABBA timing (legacy, sol, sol, legacy; /2.0) ---- */
    RunCtx ctx_t1, ctx_t2, ctx_t3;
    ctx_t1.dec = dec32; ctx_t1.setup(15, 15);   /* N0=225 odd -> scalar fallback! */
    ctx_t2.dec = dec32; ctx_t2.setup(32, 32);   /* N0=1024 */
    ctx_t3.dec = dec64; ctx_t3.setup(32, 32);   /* N0=1024 */
    abba_timing(ctx_t1, "hd=32 mid 15x15 (N0=225 scalar fallback)");
    abba_timing(ctx_t2, "hd=32 mid 32x32 (N0=1024)");
    abba_timing(ctx_t3, "hd=64 mid 32x32 (N0=1024)");
    RunCtx ctx_t4;
    ctx_t4.dec = dec32; ctx_t4.setup(64, 64);   /* N0=4096 */
    abba_timing(ctx_t4, "hd=32 mid 64x64 (N0=4096)");

    /* ---- cleanup ---- */
    fdit_alpha_decoder_destroy(dec32);
    fdit_alpha_decoder_destroy(dec64);
    fdit_alpha_decoder_destroy(dec16);

    std::printf("RESULT: %s (%d failures)\n", (g_fail == 0) ? "PASS" : "FAIL", g_fail);
    return (g_fail == 0) ? 0 : 1;
}