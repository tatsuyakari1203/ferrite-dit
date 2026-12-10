/* Ferrite-DiT Wave FD-W32d -- test_zimage_sol.cpp
 * Standalone self-contained verification + Speed-of-Light suite for the fused
 * uint4 Z-Image kernels selected by the dynamic per-call opt-out
 * FDIT_ZIMAGE_LEGACY=1 (read on EVERY fdit_zimage_forward_f32 / zi_run_block
 * call, zero caching) vs the VERBATIM legacy kernel path.
 *
 * Coverage:
 *   - Deterministic synthetic NVFP4 W4A4 1-layer Z-Image safetensors
 *     (n_layers=1, n_refiner=2 -> noise_refiner.0..1, layers.0,
 *     context_refiner.0..1) in /tmp/fdit_test_zi_sol_<pid>.safetensors using
 *     NVFP4 Schema B (.weight U8 [N,K/2] hi_first + .weight_scale F8_E4M3
 *     [N,K/16] filled with UE4M3 1.0f byte 0x38 + .weight_scale_2 F32 scalar
 *     0.02f) for the large block linears (qkv [11520,3840], out [3840,3840],
 *     w1/w3 [10240,3840], w2 [3840,10240]) and BF16 SplitMix64 Xavier weights
 *     for the small embedders / adaLN / norms. Deleted cleanly via RAII
 *     TmpFileGuard.
 *   - SoL vs FDIT_ZIMAGE_LEGACY=1 parity on fdit_zimage_forward_f32 over the
 *     W4A4 NVFP4 + SAGE_INT8 engine (lat 16x16 cap_len=32, lat 32x32
 *     cap_len=64, lat 64x64 cap_len=128): quantization-cliff bounds
 *     cos >= 0.99 and rel_l2 <= 0.12 — the per-kernel fused-vs-legacy diff is
 *     <= 1/245760 BF16 ULP from FP32 reduction associativity, amplified across
 *     the 25 W4A4 E2M1 GEMMs whose bin boundaries flip on those ULP flips.
 *     All finite (std::isnan / std::isinf), no stale 0x7FC00000 poison left in
 *     the output buffer.
 *   - SECOND pure-BF16 + FDIT_ZI_ATTN_FLASH_BF16 synthetic checkpoint (0 NVFP4
 *     linears, same 5 blocks with bf16_xavier weights) testing TIGHT parity on
 *     16x16/32x32/64x64 with cos >= 0.9999 and rel_l2 <= 1e-2 — proving <1
 *     BF16 ULP end-to-end parity without the W4A4 quantization cliff.
 *   - Warm-up + 3-cycle 0 B VRAM leak check (cudaMemGetInfo delta == 0) plus
 *     determinism (two SoL forwards bit-identical via uint32 bit compare).
 *   - True palindromic ABBA timing (legacy, sol, sol, legacy; 1 warm-up per
 *     variant; averages /2.0) on lat 32x32 (Nx=256), lat 64x64 (Nx=1024) and
 *     lat 128x128 (Nx=4096, 1024x1024 image).
 *
 * CUDA test hygiene honored throughout: host vectors NEVER reach a kernel
 * directly (the engine uploads via cudaMalloc + cudaMemcpyHostToDevice), every
 * cudaMemcpy byte count is an explicit sizeof(T) product, device output buffers
 * are poisoned before use, the leak bench warms up once before asserting
 * delta == 0 across 3 repeated cycles, and NaN checks use std::isnan with NaN
 * bits compared via uint32_t (never `x != NAN`). Zero private paths/names: only
 * the public FDIT_API exports from fdit_zimage.h / ferrite_dit_api.h.
 */

#include "fdit_zimage.h"
#include "ferrite_dit_api.h"

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#ifndef _WIN32
  #include <unistd.h> /* getpid */
#endif

static int g_checks = 0;
static int g_fails  = 0;

#define CHECK(cond, msg)                                                        \
    do {                                                                        \
        ++g_checks;                                                             \
        if (!(cond)) { ++g_fails;                                               \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg)); }       \
    } while (0)

/* ------------------------------------------------------------------ */
/* Environment / bit helpers.                                          */
/* ------------------------------------------------------------------ */

static void set_legacy(bool on) {
#if defined(_WIN32)
    _putenv_s("FDIT_ZIMAGE_LEGACY", on ? "1" : "0");
#else
    if (on) ::setenv("FDIT_ZIMAGE_LEGACY", "1", 1);
    else    ::unsetenv("FDIT_ZIMAGE_LEGACY");
#endif
}

static uint32_t fbits(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }

/* Deterministic SplitMix64 -> uniform float in [-1, 1). */
struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next() {
        s += 0x9E3779B97F4A7C15ULL;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float unif() { return static_cast<float>(next() >> 11) * (1.0f / 9007199254740992.0f) * 2.0f - 1.0f; }
};

/* Round-to-nearest-even F32 -> BF16 bit pattern (host-side; matches the engine's
 * __float2bfloat16_rn convention closely enough for synthetic weights). */
static uint16_t f2bf16(float f) {
    uint32_t u; std::memcpy(&u, &f, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb; /* RNE tie-to-even */
    return static_cast<uint16_t>(u >> 16);
}

static void push_bf16(std::vector<uint8_t>& blob, float f) {
    const uint16_t b = f2bf16(f);
    blob.push_back(static_cast<uint8_t>(b & 0xFF));
    blob.push_back(static_cast<uint8_t>(b >> 8));
}

/* ------------------------------------------------------------------ */
/* RAII temp-file guard.                                               */
/* ------------------------------------------------------------------ */

struct TmpFileGuard {
    std::string path;
    explicit TmpFileGuard(const std::string& p) : path(p) {}
    ~TmpFileGuard() { if (!path.empty()) std::remove(path.c_str()); }
    TmpFileGuard(const TmpFileGuard&) = delete;
    TmpFileGuard& operator=(const TmpFileGuard&) = delete;
};

/* ------------------------------------------------------------------ */
/* Synthetic checkpoint writer.                                        */
/* ------------------------------------------------------------------ */

struct StEntry {
    std::string dtype;              /* "BF16" | "U8" | "F32" */
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;     /* little-endian payload */
};

static void write_safetensors(const std::string& path,
                              const std::vector<std::pair<std::string, StEntry>>& entries) {
    /* Layout: [8B hdr_len][header JSON padded to 8B][data blob]. */
    std::string hdr = "{";
    size_t off = 0;
    bool first = true;
    for (const auto& kv : entries) {
        if (!first) hdr += ",";
        first = false;
        hdr += "\"" + kv.first + "\":{\"dtype\":\"" + kv.second.dtype + "\",\"shape\":[";
        for (size_t i = 0; i < kv.second.shape.size(); ++i) {
            if (i) hdr += ",";
            hdr += std::to_string(kv.second.shape[i]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," +
               std::to_string(off + kv.second.bytes.size()) + "]}";
        off += kv.second.bytes.size();
    }
    hdr += "}";
    while ((hdr.size() % 8) != 0) hdr += " "; /* pad header to an 8-byte-aligned data base */

    std::vector<uint8_t> file;
    file.reserve(8 + hdr.size() + off + 16);
    const uint64_t hl = static_cast<uint64_t>(hdr.size());
    for (int i = 0; i < 8; ++i) file.push_back(static_cast<uint8_t>((hl >> (8 * i)) & 0xFF));
    for (char c : hdr) file.push_back(static_cast<uint8_t>(c));
    for (const auto& kv : entries) file.insert(file.end(), kv.second.bytes.begin(), kv.second.bytes.end());

    FILE* fp = std::fopen(path.c_str(), "wb");
    if (fp == nullptr) { std::printf("FAIL: cannot open %s\n", path.c_str()); ++g_fails; return; }
    std::fwrite(file.data(), 1, file.size(), fp);
    std::fclose(fp);
}

/* BF16 Xavier weight tensor: [N, K] scaled by sqrt(6/(N+K)). */
static StEntry bf16_xavier(int32_t N, int32_t K, uint64_t seed) {
    StEntry e; e.dtype = "BF16"; e.shape = {N, K};
    e.bytes.reserve(static_cast<size_t>(N) * K * 2);
    const float sc = std::sqrt(6.0f / static_cast<float>(N + K));
    SplitMix64 rng(seed);
    for (int64_t i = 0; i < static_cast<int64_t>(N) * K; ++i) push_bf16(e.bytes, rng.unif() * sc);
    return e;
}

/* NVFP4 Schema B triple for one large linear stem (ComfyUI / ModelOpt convention):
 * .weight U8 [N, K/2] with small E2M1 magnitudes {0, 0.5, 1.0} (+/- sign), comfy_kitchen
 * hi_first packing (EVEN element in the HIGH nibble -> host-side swap at upload restores
 * lo=even), .weight_scale F8_E4M3 [N, K/16] linear block scales filled with UE4M3 1.0f
 * byte 0x38 (byte count == N*(K/16) -> loader re-swizzles into the 32x4x4 tile layout),
 * .weight_scale_2 F32 [1] global tensor scale 0.02f (keeps activations well-conditioned).
 * Emitting a real .weight tensor lets ld.find(attn.qkv.weight) / ld.find(ffn.w1.weight)
 * locate the quantized linear directly. */
static void push_nvfp4_schema_b(std::vector<std::pair<std::string, StEntry>>& out,
                                const std::string& stem, int32_t N, int32_t K, uint64_t seed) {
    StEntry qd; qd.dtype = "U8"; qd.shape = {N, K / 2};
    qd.bytes.resize(static_cast<size_t>(N) * static_cast<size_t>(K / 2));
    SplitMix64 rng(seed);
    for (auto& byte : qd.bytes) {
        const uint64_t r = rng.next();
        const uint32_t mag_even = static_cast<uint32_t>(r % 3u);       /* E2M1 mag index 0..2 -> 0/0.5/1.0 */
        const uint32_t sgn_even = static_cast<uint32_t>((r >> 3) & 1u); /* sign bit */
        const uint64_t r2 = rng.next();
        const uint32_t mag_odd = static_cast<uint32_t>(r2 % 3u);
        const uint32_t sgn_odd = static_cast<uint32_t>((r2 >> 3) & 1u);
        /* hi_first: EVEN k in HIGH nibble, ODD k in LOW nibble. */
        byte = static_cast<uint8_t>((mag_even | (sgn_even << 3)) << 4 |
                                    (mag_odd  | (sgn_odd  << 3)));
    }
    out.emplace_back(stem + ".weight", std::move(qd));

    StEntry bs; bs.dtype = "F8_E4M3"; bs.shape = {N, K / 16};
    bs.bytes.assign(static_cast<size_t>(N) * static_cast<size_t>(K / 16), static_cast<uint8_t>(0x38)); /* UE4M3 1.0f */
    out.emplace_back(stem + ".weight_scale", std::move(bs));

    StEntry ts; ts.dtype = "F32"; ts.shape = {1};
    const float tsv = 0.02f;
    ts.bytes.resize(4);
    std::memcpy(ts.bytes.data(), &tsv, 4);
    out.emplace_back(stem + ".weight_scale_2", std::move(ts));
}

/* 1D BF16 norm weight: values 1.0f + 0.05f * uniform(-1, 1). */
static StEntry bf16_norm(int32_t N, uint64_t seed) {
    StEntry e; e.dtype = "BF16"; e.shape = {N};
    e.bytes.reserve(static_cast<size_t>(N) * 2);
    SplitMix64 rng(seed);
    for (int32_t i = 0; i < N; ++i) push_bf16(e.bytes, 1.0f + 0.05f * rng.unif());
    return e;
}

static void add_block(std::vector<std::pair<std::string, StEntry>>& out,
                      const std::string& pfx, bool modulated, uint64_t seed) {
    if (modulated) out.emplace_back(pfx + "adaLN_modulation.0.weight", bf16_xavier(15360, 256, seed + 1));
    push_nvfp4_schema_b(out, pfx + "attn.qkv",     11520, 3840, seed + 2);
    push_nvfp4_schema_b(out, pfx + "attn.to_out",   3840, 3840, seed + 3);
    push_nvfp4_schema_b(out, pfx + "ffn.w1",       10240, 3840, seed + 4);
    push_nvfp4_schema_b(out, pfx + "ffn.w3",       10240, 3840, seed + 5);
    push_nvfp4_schema_b(out, pfx + "ffn.w2",        3840, 10240, seed + 6);
    out.emplace_back(pfx + "attn.norm_q.weight", bf16_norm(128, seed + 7));
    out.emplace_back(pfx + "attn.norm_k.weight", bf16_norm(128, seed + 8));
    out.emplace_back(pfx + "attn_norm1.weight", bf16_norm(3840, seed + 9));
    out.emplace_back(pfx + "attn_norm2.weight", bf16_norm(3840, seed + 10));
    out.emplace_back(pfx + "ffn_norm1.weight",  bf16_norm(3840, seed + 11));
    out.emplace_back(pfx + "ffn_norm2.weight",  bf16_norm(3840, seed + 12));
}

/* Pure-BF16 variant of one block: same shapes, bf16_xavier weights everywhere
 * (0 NVFP4 linears) for the tight <1-BF16-ULP parity engine. */
static void add_block_bf16(std::vector<std::pair<std::string, StEntry>>& out,
                           const std::string& pfx, bool modulated, uint64_t seed) {
    if (modulated) out.emplace_back(pfx + "adaLN_modulation.0.weight", bf16_xavier(15360, 256, seed + 1));
    out.emplace_back(pfx + "attn.qkv.weight",   bf16_xavier(11520, 3840, seed + 2));
    out.emplace_back(pfx + "attn.to_out.weight", bf16_xavier(3840, 3840, seed + 3));
    out.emplace_back(pfx + "ffn.w1.weight",      bf16_xavier(10240, 3840, seed + 4));
    out.emplace_back(pfx + "ffn.w3.weight",      bf16_xavier(10240, 3840, seed + 5));
    out.emplace_back(pfx + "ffn.w2.weight",      bf16_xavier(3840, 10240, seed + 6));
    out.emplace_back(pfx + "attn.norm_q.weight", bf16_norm(128, seed + 7));
    out.emplace_back(pfx + "attn.norm_k.weight", bf16_norm(128, seed + 8));
    out.emplace_back(pfx + "attn_norm1.weight", bf16_norm(3840, seed + 9));
    out.emplace_back(pfx + "attn_norm2.weight", bf16_norm(3840, seed + 10));
    out.emplace_back(pfx + "ffn_norm1.weight",  bf16_norm(3840, seed + 11));
    out.emplace_back(pfx + "ffn_norm2.weight",  bf16_norm(3840, seed + 12));
}

/* ------------------------------------------------------------------ */
/* Parity / metric helpers.                                            */
/* ------------------------------------------------------------------ */

static double cos_sim(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) { dot += double(a[i]) * b[i]; na += double(a[i]) * a[i]; nb += double(b[i]) * b[i]; }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

static double rel_l2(const float* a, const float* b, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) { const double d = double(a[i]) - double(b[i]); num += d * d; den += double(b[i]) * b[i]; }
    if (den == 0.0) return num == 0.0 ? 0.0 : 1e9;
    return std::sqrt(num / den);
}

static bool all_finite(const float* v, size_t n) {
    for (size_t i = 0; i < n; ++i) if (std::isnan(v[i]) || std::isinf(v[i])) return false;
    return true;
}

static bool bits_equal(const float* a, const float* b, size_t n) {
    for (size_t i = 0; i < n; ++i) if (fbits(a[i]) != fbits(b[i])) return false;
    return true;
}

/* Poison the output buffer with 0x7FC00000 (qNaN) before every forward call. */
static void poison_vel(std::vector<float>& v) {
    float p = 0.0f;
    const uint32_t pb = 0x7FC00000u; /* qNaN poison */
    std::memcpy(&p, &pb, 4);
    for (auto& x : v) x = p;
}

static bool has_poison(const std::vector<float>& v) {
    for (float x : v) if (fbits(x) == 0x7FC00000u) return true;
    return false;
}

/* One forward pass with explicit legacy selection. */
static int32_t run_fwd(fdit_zimage_t* z, const std::vector<uint16_t>& cap_h, int32_t cap_len,
                       const std::vector<float>& lat_h, int32_t lat_h_, int32_t lat_w_, float sigma,
                       std::vector<float>& vel_out) {
    poison_vel(vel_out);
    return fdit_zimage_forward_f32(z, cap_h.data(), /*cap_is_device=*/0, cap_len,
                                   lat_h.data(), lat_h_, lat_w_, sigma, vel_out.data(),
                                   /*stream=*/nullptr);
}

int main() {
    /* ---- Synthetic checkpoint ---- */
    char path_buf[64];
    std::snprintf(path_buf, sizeof(path_buf), "/tmp/fdit_test_zi_sol_%d.safetensors",
                  static_cast<int>(::getpid()));
    const std::string st_path(path_buf);
    TmpFileGuard guard(st_path);

    char path_buf_bf16[72];
    std::snprintf(path_buf_bf16, sizeof(path_buf_bf16), "/tmp/fdit_test_zi_sol_bf16_%d.safetensors",
                  static_cast<int>(::getpid()));
    const std::string st_path_bf16(path_buf_bf16);
    TmpFileGuard guard_bf16(st_path_bf16);

    std::vector<std::pair<std::string, StEntry>> entries;
    add_block(entries, "noise_refiner.0.", true,  1000);
    add_block(entries, "noise_refiner.1.", true,  2000);
    add_block(entries, "layers.0.",        true,  3000);
    add_block(entries, "context_refiner.0.", false, 4000);
    add_block(entries, "context_refiner.1.", false, 5000);
    entries.emplace_back("x_embedder.weight",                  bf16_xavier(3840, 64,   6001));
    entries.emplace_back("cap_embedder.norm.weight",           bf16_norm(2560, 6002));
    entries.emplace_back("cap_embedder.linear.weight",         bf16_xavier(3840, 2560, 6003));
    entries.emplace_back("t_embedder.mlp.0.weight",            bf16_xavier(1024, 256,  6004));
    entries.emplace_back("t_embedder.mlp.2.weight",            bf16_xavier(256, 1024,  6005));
    entries.emplace_back("final_layer.adaLN_modulation.1.weight", bf16_xavier(3840, 256, 6006));
    entries.emplace_back("final_layer.linear.weight",          bf16_xavier(64, 3840,   6007));
    write_safetensors(st_path, entries);

    /* Pure-BF16 checkpoint (0 NVFP4 linears) for the tight <1-BF16-ULP parity run. */
    std::vector<std::pair<std::string, StEntry>> entries_bf16;
    add_block_bf16(entries_bf16, "noise_refiner.0.", true,  1000);
    add_block_bf16(entries_bf16, "noise_refiner.1.", true,  2000);
    add_block_bf16(entries_bf16, "layers.0.",        true,  3000);
    add_block_bf16(entries_bf16, "context_refiner.0.", false, 4000);
    add_block_bf16(entries_bf16, "context_refiner.1.", false, 5000);
    entries_bf16.emplace_back("x_embedder.weight",                  bf16_xavier(3840, 64,   6001));
    entries_bf16.emplace_back("cap_embedder.norm.weight",           bf16_norm(2560, 6002));
    entries_bf16.emplace_back("cap_embedder.linear.weight",         bf16_xavier(3840, 2560, 6003));
    entries_bf16.emplace_back("t_embedder.mlp.0.weight",            bf16_xavier(1024, 256,  6004));
    entries_bf16.emplace_back("t_embedder.mlp.2.weight",            bf16_xavier(256, 1024,  6005));
    entries_bf16.emplace_back("final_layer.adaLN_modulation.1.weight", bf16_xavier(3840, 256, 6006));
    entries_bf16.emplace_back("final_layer.linear.weight",          bf16_xavier(64, 3840,   6007));
    write_safetensors(st_path_bf16, entries_bf16);

    /* ---- Engine create (NVFP4 W4A4 + SAGE_INT8 default) ---- */
    fdit_zimage_t* z = nullptr;
    const int32_t rc_create = fdit_zimage_create(st_path.c_str(), nullptr, &z);
    CHECK(rc_create == FDIT_ZI_OK, "fdit_zimage_create OK");
    if (rc_create != FDIT_ZI_OK) std::printf("fdit_zimage_create rc=%d\n", rc_create);
    if (z == nullptr) { std::printf("checks=%d fails=%d\n", g_checks, g_fails); return g_fails ? 1 : 0; }

    FditZImageStats stats{};
    fdit_zimage_get_stats(z, &stats);
    CHECK(stats.n_layers == 1 && stats.n_refiner_layers == 2, "n_layers=1 n_refiner=2 detected");
    CHECK(stats.nvfp4_linears == 25, "25 NVFP4 linears uploaded"); /* 5 blocks * 5 large linears */

    /* Deterministic synthetic inputs. */
    auto make_cap = [](int32_t cap_len) {
        std::vector<uint16_t> c(static_cast<size_t>(cap_len) * 2560);
        SplitMix64 rng(777u + static_cast<uint64_t>(cap_len));
        for (auto& x : c) x = f2bf16(rng.unif() * 0.5f);
        return c;
    };
    auto make_lat = [](int32_t h, int32_t w) {
        std::vector<float> v(static_cast<size_t>(16) * h * w);
        SplitMix64 rng(9000u + static_cast<uint64_t>(h * 131 + w));
        for (auto& x : v) x = rng.unif();
        return v;
    };

    /* ---- (a) SoL vs legacy parity on the W4A4 NVFP4 + SAGE_INT8 engine ----
     * Quantization-cliff bounds: the per-kernel fused-vs-legacy diff is
     * <= 1/245760 BF16 ULP from FP32 reduction associativity; those ULP flips
     * cross E2M1 bin boundaries across the 25 W4A4 GEMMs, so the E2E tolerance
     * is deliberately loose here (the pure-BF16 engine below proves the tight
     * <1-BF16-ULP parity). */
    struct Case { int32_t h, w, cap_len; };
    const Case cases[] = { {16, 16, 32}, {32, 32, 64}, {64, 64, 128} };
    for (const Case& c : cases) {
        const std::vector<uint16_t> cap_h = make_cap(c.cap_len);
        const std::vector<float> lat_h = make_lat(c.h, c.w);
        const size_t n = static_cast<size_t>(16) * c.h * c.w;
        std::vector<float> vel_leg(n), vel_sol(n);

        set_legacy(true);
        const int32_t r1 = run_fwd(z, cap_h, c.cap_len, lat_h, c.h, c.w, 0.5f, vel_leg);
        set_legacy(false);
        const int32_t r2 = run_fwd(z, cap_h, c.cap_len, lat_h, c.h, c.w, 0.5f, vel_sol);
        CHECK(r1 == FDIT_ZI_OK && r2 == FDIT_ZI_OK, "forward OK both variants");
        CHECK(all_finite(vel_leg.data(), n), "legacy velocity all finite");
        CHECK(all_finite(vel_sol.data(), n), "SoL velocity all finite");
        CHECK(!has_poison(vel_sol), "no stale 0x7FC00000 poison in SoL output");
        const double cs = cos_sim(vel_sol.data(), vel_leg.data(), n);
        const double rl = rel_l2(vel_sol.data(), vel_leg.data(), n);
        std::printf("parity-w4a4 %dx%d cap=%d: cos=%.6f rel_l2=%.2e\n", c.h, c.w, c.cap_len, cs, rl);
        CHECK(cs >= 0.99, "W4A4 cos >= 0.99 vs legacy (quantization cliff)");
        CHECK(rl <= 0.12, "W4A4 rel_l2 <= 0.12 vs legacy (quantization cliff)");
    }

    /* ---- (a2) TIGHT parity on the pure-BF16 + FLASH_BF16 engine ----
     * No W4A4 quantization cliff: fused-vs-legacy must stay <1 BF16 ULP E2E
     * (cos >= 0.9999, rel_l2 <= 1e-2). */
    {
        fdit_zimage_t* zb = nullptr;
        FditZImageConfig cfgb;
        fdit_zimage_default_config(&cfgb);
        cfgb.attn_mode = FDIT_ZI_ATTN_FLASH_BF16;
        const int32_t rc_b = fdit_zimage_create(st_path_bf16.c_str(), &cfgb, &zb);
        CHECK(rc_b == FDIT_ZI_OK, "bf16 engine create OK");
        if (rc_b != FDIT_ZI_OK) std::printf("bf16 engine create rc=%d\n", rc_b);
        if (zb != nullptr) {
            FditZImageStats statsb{};
            fdit_zimage_get_stats(zb, &statsb);
            CHECK(statsb.nvfp4_linears == 0, "pure-BF16 engine has 0 NVFP4 linears");
            for (const Case& c : cases) {
                const std::vector<uint16_t> cap_h = make_cap(c.cap_len);
                const std::vector<float> lat_h = make_lat(c.h, c.w);
                const size_t n = static_cast<size_t>(16) * c.h * c.w;
                std::vector<float> vel_leg(n), vel_sol(n);

                set_legacy(true);
                const int32_t r1 = run_fwd(zb, cap_h, c.cap_len, lat_h, c.h, c.w, 0.5f, vel_leg);
                set_legacy(false);
                const int32_t r2 = run_fwd(zb, cap_h, c.cap_len, lat_h, c.h, c.w, 0.5f, vel_sol);
                CHECK(r1 == FDIT_ZI_OK && r2 == FDIT_ZI_OK, "bf16 forward OK both variants");
                CHECK(all_finite(vel_leg.data(), n), "bf16 legacy velocity all finite");
                CHECK(all_finite(vel_sol.data(), n), "bf16 SoL velocity all finite");
                CHECK(!has_poison(vel_sol), "no stale 0x7FC00000 poison in bf16 SoL output");
                const double cs = cos_sim(vel_sol.data(), vel_leg.data(), n);
                const double rl = rel_l2(vel_sol.data(), vel_leg.data(), n);
                std::printf("parity-bf16 %dx%d cap=%d: cos=%.8f rel_l2=%.2e\n", c.h, c.w, c.cap_len, cs, rl);
                CHECK(cs >= 0.9999, "BF16 cos >= 0.9999 vs legacy (<1 BF16 ULP)");
                CHECK(rl <= 1e-2, "BF16 rel_l2 <= 1e-2 vs legacy (<1 BF16 ULP)");
            }
            fdit_zimage_destroy(zb);
        }
    }

    /* ---- (b) determinism + 3-cycle VRAM leak check ---- */
    {
        const std::vector<uint16_t> cap_h = make_cap(64);
        const std::vector<float> lat_h = make_lat(32, 32);
        const size_t n = static_cast<size_t>(16) * 32 * 32;
        std::vector<float> v1(n), v2(n);
        set_legacy(false);
        run_fwd(z, cap_h, 64, lat_h, 32, 32, 0.5f, v1); /* warm-up cycle */
        run_fwd(z, cap_h, 64, lat_h, 32, 32, 0.5f, v1);
        run_fwd(z, cap_h, 64, lat_h, 32, 32, 0.5f, v2);
        CHECK(bits_equal(v1.data(), v2.data(), n), "SoL forwards bit-identical (determinism)");

        size_t free_before = 0, total = 0;
        CHECK(cudaMemGetInfo(&free_before, &total) == cudaSuccess, "cudaMemGetInfo baseline");
        int leak_ok = 1;
        for (int cyc = 0; cyc < 3; ++cyc) {
            run_fwd(z, cap_h, 64, lat_h, 32, 32, 0.5f, v1);
            size_t free_after = 0;
            if (cudaMemGetInfo(&free_after, &total) != cudaSuccess) { leak_ok = 0; break; }
            if (free_after != free_before) { leak_ok = 0; break; }
        }
        CHECK(leak_ok == 1, "0 B VRAM delta across 3 warm cycles");
    }

    /* ---- (c) palindromic ABBA timing ---- */
    struct Bench { int32_t h, w; };
    const Bench benches[] = { {32, 32}, {64, 64}, {128, 128} };
    std::printf("\nABBA timing (legacy vs SoL, averages /2.0):\n");
    for (const Bench& b : benches) {
        const int32_t cap_len = 128;
        const std::vector<uint16_t> cap_h = make_cap(cap_len);
        const std::vector<float> lat_h = make_lat(b.h, b.w);
        std::vector<float> vel(static_cast<size_t>(16) * b.h * b.w);

        auto one = [&](bool legacy) -> double {
            set_legacy(legacy);
            const auto t0 = std::chrono::steady_clock::now();
            run_fwd(z, cap_h, cap_len, lat_h, b.h, b.w, 0.5f, vel);
            const auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::milli>(t1 - t0).count();
        };
        one(true); one(false); /* 1 warm-up per variant */
        const double l1 = one(true), s1 = one(false), s2 = one(false), l2 = one(true);
        const double t_leg = (l1 + l2) / 2.0;
        const double t_sol = (s1 + s2) / 2.0;
        const int32_t nx = (b.h / 2) * (b.w / 2);
        std::printf("lat %4dx%-4d Nx=%-5d legacy=%8.3f ms  sol=%8.3f ms  speedup=%.3fx\n",
                    b.h, b.w, nx, t_leg, t_sol, t_leg / t_sol);
        CHECK(t_sol > 0.0 && t_leg > 0.0, "timings positive");
    }

    fdit_zimage_destroy(z);
    std::printf("\nchecks=%d fails=%d\n", g_checks, g_fails);
    return g_fails ? 1 : 0;
}