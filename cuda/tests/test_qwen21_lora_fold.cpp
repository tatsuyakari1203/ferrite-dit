/*
 * Ferrite-DiT FD-Q21-W5a -- Focused Unit Tests for Qwen-Image-2.1 LoRA Folding
 * (ausboss/Qwen-Image-2.1-Consistency-LoRA style stems) in fdit_lora_fold.h.
 *
 * Verifies:
 *   1. Stem matching for all 6 Qwen-Image-2.1 linear targets across blocks 0..31:
 *      diffusion_model.transformer_blocks.{i}.{attn.to_q,attn.to_k,attn.to_v,
 *      attn.to_out.0,img_mlp.gate_up,img_mlp.out}.lora_{A,B}.weight -> base tensors
 *      transformer_blocks.{i}.{suffix}.weight (384 LoRA keys -> 192 matched base tensors).
 *   2. Bare dotted / Kohya underscore (lora_unet_transformer_blocks_{i}_*, incl. the
 *      diffusion_model_ infix) and diffusers lora_down/lora_up key forms.
 *   3. alpha/rank scaling parity of the ConvRot-style algebraic fold:
 *      W_new = W_base + strength * (alpha/rank) * B @ A  (default alpha = rank).
 *   4. Zero-strength identity (bit-exact passthrough).
 *   5. Optional live header parse of the consistency safetensors when present on disk.
 *
 * Strictly CPU-only (force_cpu=1): never initializes CUDA. Standalone build:
 *   g++ -O3 -std=c++17 -Wall -Wextra -Icuda/include \
 *       cuda/src/fdit_lora_fold.cpp cuda/tests/test_qwen21_lora_fold.cpp \
 *       -lcudart -lcublasLt -lpthread -o /tmp/test_qwen21_lora_fold
 */

#include "fdit_lora_fold.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

namespace {

static int g_failures = 0;

#define EXPECT(cond, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__); \
        std::fprintf(stderr, __VA_ARGS__); \
        std::fprintf(stderr, "\n"); \
        ++g_failures; \
        return false; \
    } \
} while (0)

static const char* const kQwenSuffixesDotted[6] = {
    "attn.to_q", "attn.to_k", "attn.to_v",
    "attn.to_out.0", "img_mlp.gate_up", "img_mlp.out",
};
static const char* const kQwenSuffixesUnder[6] = {
    "attn_to_q", "attn_to_k", "attn_to_v",
    "attn_to_out_0", "img_mlp_gate_up", "img_mlp_out",
};

/* ---- Tiny deterministic RNG + synthetic safetensors writer/reader ---- */

static uint32_t g_rng = 0xC0FFEEu;
static float rand_sym() {
    g_rng = g_rng * 1664525u + 1013904223u;
    return (static_cast<float>(g_rng >> 16) / 32768.0f) - 1.0f;
}

struct StEntry {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

static bool write_safetensors(const fs::path& path, const std::vector<StEntry>& entries) {
    std::string hdr = "{";
    bool comma = false;
    uint64_t off = 0;
    for (const auto& e : entries) {
        if (comma) hdr.push_back(',');
        comma = true;
        hdr += "\"" + e.name + "\":{\"dtype\":\"" + e.dtype + "\",\"shape\":[";
        for (size_t i = 0; i < e.shape.size(); ++i) {
            if (i > 0) hdr.push_back(',');
            hdr += std::to_string(e.shape[i]);
        }
        uint64_t end = off + static_cast<uint64_t>(e.bytes.size());
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
        off = end;
    }
    hdr.push_back('}');
    while ((hdr.size() & 7u) != 0u) hdr.push_back(' ');

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    uint64_t hlen = static_cast<uint64_t>(hdr.size());
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    for (const auto& e : entries) {
        if (!e.bytes.empty()) {
            f.write(reinterpret_cast<const char*>(e.bytes.data()),
                    static_cast<std::streamsize>(e.bytes.size()));
        }
    }
    return static_cast<bool>(f);
}

static StEntry make_f32(const std::string& name, std::vector<int64_t> shape, const std::vector<float>& v) {
    StEntry e{name, "F32", std::move(shape), std::vector<uint8_t>(v.size() * 4u)};
    std::memcpy(e.bytes.data(), v.data(), e.bytes.size());
    return e;
}

/* Minimal safetensors reader: locate one tensor by name and return its raw bytes. */
struct OutTensor {
    bool ok = false;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

static OutTensor read_st_tensor(const fs::path& path, const std::string& name) {
    OutTensor out;
    std::ifstream f(path, std::ios::binary);
    if (!f) return out;
    uint64_t hlen = 0;
    f.read(reinterpret_cast<char*>(&hlen), 8);
    if (!f || hlen == 0 || hlen > (128ull << 20)) return out;
    std::string hdr(hlen, '\0');
    f.read(&hdr[0], static_cast<std::streamsize>(hlen));
    if (!f) return out;

    const std::string key_pat = "\"" + name + "\":{";
    size_t pos = hdr.find(key_pat);
    if (pos == std::string::npos) return out;
    size_t p = pos + key_pat.size();

    size_t dt = hdr.find("\"dtype\":\"", p);
    if (dt == std::string::npos) return out;
    dt += 9;
    size_t dte = hdr.find('"', dt);
    if (dte == std::string::npos) return out;
    out.dtype = hdr.substr(dt, dte - dt);

    size_t sh = hdr.find("\"shape\":[", dte);
    if (sh == std::string::npos) return out;
    sh += 9;
    size_t she = hdr.find(']', sh);
    if (she == std::string::npos) return out;
    {
        const std::string s = hdr.substr(sh, she - sh);
        size_t i = 0;
        while (i < s.size()) {
            size_t j = s.find(',', i);
            if (j == std::string::npos) j = s.size();
            const std::string tok = s.substr(i, j - i);
            if (!tok.empty()) out.shape.push_back(std::stoll(tok));
            i = j + 1;
        }
    }

    size_t dofs = hdr.find("\"data_offsets\":[", she);
    if (dofs == std::string::npos) return out;
    dofs += 16;
    size_t comma = hdr.find(',', dofs);
    size_t doe = hdr.find(']', dofs);
    if (comma == std::string::npos || doe == std::string::npos || comma > doe) return out;
    const uint64_t b0 = std::stoull(hdr.substr(dofs, comma - dofs));
    const uint64_t b1 = std::stoull(hdr.substr(comma + 1, doe - comma - 1));

    out.bytes.resize(static_cast<size_t>(b1 - b0));
    if (!out.bytes.empty()) {
        f.seekg(static_cast<std::streamoff>(8 + hlen + b0), std::ios::beg);
        f.read(reinterpret_cast<char*>(out.bytes.data()), static_cast<std::streamsize>(out.bytes.size()));
        if (f.bad()) return OutTensor{};
    }
    out.ok = true;
    return out;
}

static std::vector<float> to_f32_vec(const OutTensor& t) {
    std::vector<float> v(t.bytes.size() / 4u);
    for (size_t i = 0; i < v.size(); ++i) {
        float x = 0.0f;
        std::memcpy(&x, t.bytes.data() + i * 4u, 4u);
        v[i] = x;
    }
    return v;
}

static FditLoraFoldOptions cpu_opts() {
    FditLoraFoldOptions opts{};
    fdit_lora_fold_options_default(&opts);
    opts.rounding_mode = FDIT_LORA_ROUND_RTN;   /* deterministic parity checks */
    opts.force_cpu = 1;                          /* never touch CUDA in this test */
    opts.num_threads = 2;
    return opts;
}

/* ---- Test 1: full 32-block x 6-target stem grid via dry-run + fold mapped counts ---- */

static bool test_full_grid_stem_matching(const fs::path& dir) {
    const int kBlocks = 32, kRank = 2, kK = 8, kM = 8;

    std::vector<StEntry> base_entries;
    for (int b = 0; b < kBlocks; ++b) {
        for (int s = 0; s < 6; ++s) {
            std::vector<float> w(static_cast<size_t>(kM * kK));
            for (size_t i = 0; i < w.size(); ++i) w[i] = rand_sym() * 0.1f;
            base_entries.push_back(make_f32(
                std::string("transformer_blocks.") + std::to_string(b) + "." + kQwenSuffixesDotted[s] + ".weight",
                {kM, kK}, w));
        }
    }
    const fs::path base_p = dir / "q21_base.safetensors";
    EXPECT(write_safetensors(base_p, base_entries), "failed to write synthetic Qwen base");

    /* ai-toolkit style LoRA: diffusion_model.transformer_blocks.{i}.{suffix}.lora_{A,B}.weight */
    std::vector<StEntry> lora_entries;
    for (int b = 0; b < kBlocks; ++b) {
        for (int s = 0; s < 6; ++s) {
            const std::string pre = std::string("diffusion_model.transformer_blocks.") + std::to_string(b) + "." + kQwenSuffixesDotted[s];
            std::vector<float> a(static_cast<size_t>(kRank * kK)), bb(static_cast<size_t>(kK * kRank));
            for (float& x : a) x = rand_sym() * 0.05f;
            for (float& x : bb) x = rand_sym() * 0.05f;
            lora_entries.push_back(make_f32(pre + ".lora_A.weight", {kRank, kK}, a));
            lora_entries.push_back(make_f32(pre + ".lora_B.weight", {kK, kRank}, bb));
        }
    }
    const fs::path lora_p = dir / "q21_consistency_lora.safetensors";
    EXPECT(write_safetensors(lora_p, lora_entries), "failed to write synthetic Qwen LoRA");

    int32_t mapped = 0, unmapped = -1;
    char err[256] = {};
    const std::string lora_path_str = lora_p.string(); /* keep the buffer alive past c_str() */
    const char* lp[1] = {lora_path_str.c_str()};
    const float st[1] = {1.0f};
    int32_t rc = fdit_lora_fold_dry_run(base_p.string().c_str(), lp, st, 1, &mapped, &unmapped, err, sizeof(err));
    EXPECT(rc == FDIT_LORA_OK, "dry_run failed (%d): %s", rc, err);
    EXPECT(mapped == 192, "expected 192 mapped (32 blocks x 6 targets), got %d", mapped);
    EXPECT(unmapped == 0, "expected 0 unmapped, got %d", unmapped);

    /* Fold end-to-end on CPU and verify one tensor's algebraic parity: default alpha=rank -> scale=strength. */
    const fs::path out_p = dir / "q21_folded.safetensors";
    FditLoraFoldStats stats{};
    const FditLoraFoldOptions opts = cpu_opts();
    rc = fdit_lora_fold_convrot(base_p.string().c_str(), lp, st, 1, out_p.string().c_str(),
                                &opts, nullptr, nullptr, &stats);
    EXPECT(rc == FDIT_LORA_OK, "fold failed (%d): %s", rc, stats.error_msg);
    EXPECT(stats.mapped_count == 192, "fold mapped_count=%d expected 192", stats.mapped_count);
    EXPECT(stats.unmapped_count == 0, "fold unmapped_count=%d expected 0", stats.unmapped_count);

    const std::string probe = "transformer_blocks.7.attn.to_q.weight";
    OutTensor bo = read_st_tensor(base_p, probe);
    OutTensor fo = read_st_tensor(out_p, probe);
    EXPECT(bo.ok && fo.ok, "probe tensor %s missing in base/folded output", probe.c_str());
    const std::vector<float>& wb = to_f32_vec(bo);

    /* Rebuild B @ A for the same key from the synthetic LoRA file. */
    OutTensor ao = read_st_tensor(lora_p, "diffusion_model.transformer_blocks.7.attn.to_q.lora_A.weight");
    OutTensor bro = read_st_tensor(lora_p, "diffusion_model.transformer_blocks.7.attn.to_q.lora_B.weight");
    EXPECT(ao.ok && bro.ok, "probe LoRA A/B tensors missing");
    const std::vector<float>& A = to_f32_vec(ao);   /* [rank, K] row-major */
    const std::vector<float>& B = to_f32_vec(bro);  /* [K, rank] row-major */

    double max_err = 0.0;
    for (int r = 0; r < kM; ++r) {
        for (int c = 0; c < kK; ++c) {
            double delta = 0.0;
            for (int k = 0; k < kRank; ++k) delta += static_cast<double>(B[r * kRank + k]) * static_cast<double>(A[k * kK + c]);
            double expect = static_cast<double>(wb[static_cast<size_t>(r * kK + c)]) + 1.0 * delta; /* strength=1, alpha/rank=1 */
            double got = static_cast<double>(to_f32_vec(fo)[static_cast<size_t>(r * kK + c)]);
            max_err = (std::max)(max_err, std::fabs(got - expect));
        }
    }
    EXPECT(max_err < 1e-4, "parity W+s*(alpha/rank)*B@A mismatch: max_err=%g", max_err);

    std::printf("[PASS] test_full_grid_stem_matching (384 keys -> 192 matched)\n");
    return true;
}

/* ---- Test 2: bare dotted / Kohya underscore / diffusers lora_down forms + negative control ---- */

static bool test_key_form_variants(const fs::path& dir) {
    const int kBlocks = 4;

    std::vector<StEntry> base_entries;
    for (int b = 0; b < kBlocks; ++b) {
        for (int s = 0; s < 6; ++s) {
            std::vector<float> w(64u, 0.01f * (b + s));
            base_entries.push_back(make_f32(
                std::string("transformer_blocks.") + std::to_string(b) + "." + kQwenSuffixesDotted[s] + ".weight",
                {8, 8}, w));
        }
    }
    const fs::path base_p = dir / "q21_variants_base.safetensors";
    EXPECT(write_safetensors(base_p, base_entries), "failed to write variants base");

    struct Variant { const char* tag; std::vector<StEntry> entries; };
    std::vector<Variant> variants;

    { /* a) bare dotted diffusion_model-free form */
        Variant v{"bare_dotted", {}};
        for (int b = 0; b < kBlocks; ++b) for (int s = 0; s < 6; ++s) {
            const std::string pre = std::string("transformer_blocks.") + std::to_string(b) + "." + kQwenSuffixesDotted[s];
            std::vector<float> a(16u), bb(16u);
            for (float& x : a) x = rand_sym() * 0.05f;
            for (float& x : bb) x = rand_sym() * 0.05f;
            v.entries.push_back(make_f32(pre + ".lora_A.weight", {2, 8}, a));
            v.entries.push_back(make_f32(pre + ".lora_B.weight", {8, 2}, bb));
        }
        variants.push_back(std::move(v));
    }
    { /* b) diffusers lora_down/lora_up dotted with diffusion_model prefix */
        Variant v{"diffusers_down_up", {}};
        for (int b = 0; b < kBlocks; ++b) for (int s = 0; s < 6; ++s) {
            const std::string pre = std::string("diffusion_model.transformer_blocks.") + std::to_string(b) + "." + kQwenSuffixesDotted[s];
            std::vector<float> a(16u), bb(16u);
            for (float& x : a) x = rand_sym() * 0.05f;
            for (float& x : bb) x = rand_sym() * 0.05f;
            v.entries.push_back(make_f32(pre + ".lora_down.weight", {2, 8}, a));
            v.entries.push_back(make_f32(pre + ".lora_up.weight", {8, 2}, bb));
        }
        variants.push_back(std::move(v));
    }
    { /* c) Kohya underscore: lora_unet_transformer_blocks_{i}_{suffix} */
        Variant v{"kohya_underscore", {}};
        for (int b = 0; b < kBlocks; ++b) for (int s = 0; s < 6; ++s) {
            const std::string pre = std::string("lora_unet_transformer_blocks_") + std::to_string(b) + "_" + kQwenSuffixesUnder[s];
            std::vector<float> a(16u), bb(16u);
            for (float& x : a) x = rand_sym() * 0.05f;
            for (float& x : bb) x = rand_sym() * 0.05f;
            v.entries.push_back(make_f32(pre + ".lora_down.weight", {2, 8}, a));
            v.entries.push_back(make_f32(pre + ".lora_up.weight", {8, 2}, bb));
        }
        variants.push_back(std::move(v));
    }
    { /* d) Kohya underscore with diffusion_model infix (new Qwen fallback path) */
        Variant v{"kohya_dm_infix", {}};
        for (int b = 0; b < kBlocks; ++b) for (int s = 0; s < 6; ++s) {
            const std::string pre = std::string("lora_unet_diffusion_model_transformer_blocks_") + std::to_string(b) + "_" + kQwenSuffixesUnder[s];
            std::vector<float> a(16u), bb(16u);
            for (float& x : a) x = rand_sym() * 0.05f;
            for (float& x : bb) x = rand_sym() * 0.05f;
            v.entries.push_back(make_f32(pre + ".lora_down.weight", {2, 8}, a));
            v.entries.push_back(make_f32(pre + ".lora_up.weight", {8, 2}, bb));
        }
        variants.push_back(std::move(v));
    }

    for (const auto& v : variants) {
        const fs::path lp = dir / ("q21_variant_" + std::string(v.tag) + ".safetensors");
        EXPECT(write_safetensors(lp, v.entries), "failed to write variant %s", v.tag);
        int32_t mapped = 0, unmapped = -1;
        char err[256] = {};
        const std::string variant_path_str = lp.string(); /* keep the buffer alive past c_str() */
        const char* lpaths[1] = {variant_path_str.c_str()};
        const float st[1] = {1.0f};
        int32_t rc = fdit_lora_fold_dry_run(base_p.string().c_str(), lpaths, st, 1, &mapped, &unmapped, err, sizeof(err));
        EXPECT(rc == FDIT_LORA_OK, "variant %s dry_run failed (%d): %s", v.tag, rc, err);
        EXPECT(mapped == kBlocks * 6, "variant %s mapped=%d expected %d", v.tag, mapped, kBlocks * 6);
        EXPECT(unmapped == 0, "variant %s unmapped=%d expected 0", v.tag, unmapped);
    }

    /* Negative control: non-Qwen transformer_blocks target must stay unmapped (fail-closed). */
    {
        std::vector<StEntry> e;
        std::vector<float> a(16u), bb(16u);
        for (float& x : a) x = rand_sym();
        for (float& x : bb) x = rand_sym();
        e.push_back(make_f32("diffusion_model.transformer_blocks.5.attn.to_add_out.lora_A.weight", {2, 8}, a));
        e.push_back(make_f32("diffusion_model.transformer_blocks.5.attn.to_add_out.lora_B.weight", {8, 2}, bb));
        const fs::path lp = dir / "q21_negative.safetensors";
        EXPECT(write_safetensors(lp, e), "failed to write negative-control LoRA");
        int32_t mapped = -1, unmapped = -1;
        char err[256] = {};
        const std::string neg_path_str = lp.string(); /* keep the buffer alive past c_str() */
        const char* lpaths[1] = {neg_path_str.c_str()};
        const float st[1] = {1.0f};
        int32_t rc = fdit_lora_fold_dry_run(base_p.string().c_str(), lpaths, st, 1, &mapped, &unmapped, err, sizeof(err));
        EXPECT(rc == FDIT_LORA_OK, "negative control dry_run failed (%d): %s", rc, err);
        EXPECT(mapped == 0 && unmapped == 1, "negative control mapped=%d unmapped=%d expected 0/1", mapped, unmapped);
    }

    std::printf("[PASS] test_key_form_variants\n");
    return true;
}

/* ---- Test 3: alpha/rank scaling parity + zero-strength bit-exact identity ---- */

static bool test_alpha_rank_and_zero_strength(const fs::path& dir) {
    const int kM = 8, kK = 8;

    std::vector<float> w_q(static_cast<size_t>(kM * kK)), w_m(static_cast<size_t>(kM * kK));
    for (int i = 0; i < kM * kK; ++i) { w_q[i] = rand_sym() * 0.1f; w_m[i] = rand_sym() * 0.1f; }

    std::vector<StEntry> base_entries;
    base_entries.push_back(make_f32("transformer_blocks.0.attn.to_q.weight", {kM, kK}, w_q));
    base_entries.push_back(make_f32("transformer_blocks.0.img_mlp.out.weight", {kM, kK}, w_m));
    base_entries.push_back(make_f32("txt_in.weight", {4, 4}, std::vector<float>(16u, 0.5f))); /* untouched passthrough */
    const fs::path base_p = dir / "q21_scale_base.safetensors";
    EXPECT(write_safetensors(base_p, base_entries), "failed to write scale-test base");

    /* LoRA on to_q: rank=2 with explicit alpha=4 -> factor alpha/rank = 2. */
    std::vector<float> a_q(static_cast<size_t>(2 * kK)), b_q(static_cast<size_t>(kK * 2));
    for (float& x : a_q) x = rand_sym() * 0.2f;
    for (float& x : b_q) x = rand_sym() * 0.2f;
    /* LoRA on img_mlp.out: rank=4 without alpha -> default alpha=rank -> factor 1. */
    std::vector<float> a_m(static_cast<size_t>(4 * kK)), b_m(static_cast<size_t>(kK * 4));
    for (float& x : a_m) x = rand_sym() * 0.2f;
    for (float& x : b_m) x = rand_sym() * 0.2f;

    std::vector<StEntry> lora_entries;
    lora_entries.push_back(make_f32("diffusion_model.transformer_blocks.0.attn.to_q.lora_A.weight", {2, kK}, a_q));
    lora_entries.push_back(make_f32("diffusion_model.transformer_blocks.0.attn.to_q.lora_B.weight", {kK, 2}, b_q));
    lora_entries.push_back(make_f32("diffusion_model.transformer_blocks.0.attn.to_q.alpha", {}, {4.0f}));
    lora_entries.push_back(make_f32("diffusion_model.transformer_blocks.0.img_mlp.out.lora_A.weight", {4, kK}, a_m));
    lora_entries.push_back(make_f32("diffusion_model.transformer_blocks.0.img_mlp.out.lora_B.weight", {kK, 4}, b_m));
    const fs::path lora_p = dir / "q21_scale_lora.safetensors";
    EXPECT(write_safetensors(lora_p, lora_entries), "failed to write scale-test LoRA");

    /* One strength per LoRA file applies to every module in it: 0.75.
     * Effective scales: to_q 0.75*(4/2)=1.5 (explicit alpha), img_mlp.out 0.75*(4/4)=0.75 (alpha=rank). */
    const float strength = 0.75f;

    const fs::path out_p = dir / "q21_scale_folded.safetensors";
    FditLoraFoldStats stats{};
    const std::string lora_path_str = lora_p.string(); /* keep the buffer alive past c_str() */
    const char* lp[1] = {lora_path_str.c_str()};
    const float st[1] = {strength};
    const FditLoraFoldOptions opts = cpu_opts();
    int32_t rc = fdit_lora_fold_convrot(base_p.string().c_str(), lp, st, 1, out_p.string().c_str(),
                                        &opts, nullptr, nullptr, &stats);
    EXPECT(rc == FDIT_LORA_OK, "scale fold failed (%d): %s", rc, stats.error_msg);
    EXPECT(stats.mapped_count == 2, "scale fold mapped=%d expected 2", stats.mapped_count);

    auto check_parity = [&](const char* name, const std::vector<float>& wb,
                            const std::vector<float>& A, const std::vector<float>& B,
                            int rank, double eff_scale) {
        OutTensor fo = read_st_tensor(out_p, name);
        EXPECT(fo.ok, "folded tensor %s missing", name);
        const std::vector<float> got = to_f32_vec(fo);
        double max_err = 0.0;
        for (int r = 0; r < kM; ++r) {
            for (int c = 0; c < kK; ++c) {
                double delta = 0.0;
                for (int k = 0; k < rank; ++k) delta += static_cast<double>(B[r * rank + k]) * static_cast<double>(A[k * kK + c]);
                double expect = static_cast<double>(wb[static_cast<size_t>(r * kK + c)]) + eff_scale * delta;
                max_err = (std::max)(max_err, std::fabs(static_cast<double>(got[static_cast<size_t>(r * kK + c)]) - expect));
            }
        }
        EXPECT(max_err < 2e-4, "%s parity mismatch: max_err=%g", name, max_err);
        return true;
    };

    EXPECT(check_parity("transformer_blocks.0.attn.to_q.weight", w_q, a_q, b_q, 2,
                        static_cast<double>(strength) * (4.0 / 2.0)),
           "to_q parity check failed");
    EXPECT(check_parity("transformer_blocks.0.img_mlp.out.weight", w_m, a_m, b_m, 4,
                        static_cast<double>(strength) * (4.0 / 4.0)),
           "img_mlp.out parity check failed");

    /* Zero-strength identity: strength=0 skips the adapter -> bit-exact passthrough of every tensor. */
    const fs::path out0_p = dir / "q21_zero_strength.safetensors";
    const float st0[1] = {0.0f};
    FditLoraFoldStats stats0{};
    const FditLoraFoldOptions opts0 = cpu_opts();
    rc = fdit_lora_fold_convrot(base_p.string().c_str(), lp, st0, 1, out0_p.string().c_str(),
                                &opts0, nullptr, nullptr, &stats0);
    EXPECT(rc == FDIT_LORA_OK, "zero-strength fold failed (%d): %s", rc, stats0.error_msg);
    EXPECT(stats0.mapped_count == 0, "zero-strength mapped=%d expected 0", stats0.mapped_count);

    const char* ids[3] = {
        "transformer_blocks.0.attn.to_q.weight",
        "transformer_blocks.0.img_mlp.out.weight",
        "txt_in.weight",
    };
    for (const char* nm : ids) {
        OutTensor bi = read_st_tensor(base_p, nm);
        OutTensor oi = read_st_tensor(out0_p, nm);
        EXPECT(bi.ok && oi.ok, "identity check: %s missing", nm);
        EXPECT(bi.bytes == oi.bytes, "zero-strength output not bit-identical for %s", nm);
    }

    std::printf("[PASS] test_alpha_rank_and_zero_strength\n");
    return true;
}

/* ---- Test 4: optional live header parse of the consistency safetensors ---- */

static bool test_live_consistency_header(const fs::path& dir) {
    const fs::path live = fs::path("/home/kari/ComfyUI/models/loras/Qwen-Image/qwen-image-2.1-consistency.safetensors");
    if (!fs::exists(live)) {
        std::printf("[SKIP] test_live_consistency_header (%s not on disk)\n", live.string().c_str());
        return true;
    }

    std::ifstream f(live, std::ios::binary);
    if (!f) { std::printf("[SKIP] test_live_consistency_header (cannot open)\n"); return true; }
    uint64_t hlen = 0;
    f.read(reinterpret_cast<char*>(&hlen), 8);
    if (!f || hlen == 0 || hlen > (128ull << 20)) {
        std::fprintf(stderr, "FAIL: live header length invalid\n");
        ++g_failures;
        return false;
    }
    std::string hdr(hlen, '\0');
    f.read(&hdr[0], static_cast<std::streamsize>(hlen));

    /* Count tensor entries and lora_A/lora_down keys by scanning the raw header JSON. */
    size_t total = 0, downs = 0;
    size_t scan = 0;
    while ((scan = hdr.find("\"dtype\":\"", scan)) != std::string::npos) { ++total; scan += 9; }

    std::set<std::string> canonical;
    std::unordered_map<std::string, std::pair<int, int>> dims; /* canonical base name -> [rows, cols] of base weight */
    int per_block[32] = {};
    scan = 0;
    const char* down_sufs[2] = {".lora_A.weight", ".lora_down.weight"};
    while (true) {
        size_t best = std::string::npos;
        size_t best_len = 0;
        for (const char* sfx : down_sufs) {
            size_t p = hdr.find(sfx, scan);
            if (p == std::string::npos) continue;
            if (best == std::string::npos || p < best) { best = p; best_len = std::strlen(sfx); }
        }
        if (best == std::string::npos) break;
        ++downs;
        /* Recover the full key: walk back to the preceding '{' or ',' delimiter and strip the opening quote. */
        size_t kstart = best;
        while (kstart > 0 && hdr[kstart - 1] != '{' && hdr[kstart - 1] != ',') --kstart;
        if (kstart < hdr.size() && hdr[kstart] == '"') ++kstart;
        std::string key = hdr.substr(kstart, best + best_len - kstart);
        const std::string fullkey = key;
        /* Strip the trailing .lora_A.weight / .lora_down.weight so `rest` is the bare linear target. */
        for (const char* sfx : down_sufs) {
            const size_t L = std::strlen(sfx);
            if (key.size() >= L && key.compare(key.size() - L, L, sfx) == 0) {
                key.erase(key.size() - L);
                break;
            }
        }

        /* Parse this tensor's [rank, K] shape from the same JSON object. */
        int rank = 0, Kdim = 0;
        size_t sp = hdr.find("\"shape\":[", best);
        if (sp != std::string::npos) {
            sp += 9;
            size_t se = hdr.find(']', sp);
            if (se != std::string::npos) {
                const std::string svals = hdr.substr(sp, se - sp);
                size_t comma = svals.find(',');
                if (comma != std::string::npos) {
                    rank = std::atoi(svals.substr(0, comma).c_str());
                    Kdim = std::atoi(svals.substr(comma + 1).c_str());
                }
            }
        }

        /* The paired lora_B/lora_up tensor gives the base weight's row count (output dim;
         * e.g. img_mlp.gate_up is fused [2*mlp_hidden, hidden] -> rows=24576). */
        int rows = 0;
        {
            std::string upkey;
            const char* a_suf[2] = {".lora_A.weight", ".lora_down.weight"};
            const char* b_suf[2] = {".lora_B.weight", ".lora_up.weight"};
            for (int i = 0; i < 2; ++i) {
                const size_t L = std::strlen(a_suf[i]);
                if (fullkey.size() >= L && fullkey.compare(fullkey.size() - L, L, a_suf[i]) == 0) {
                    upkey = fullkey.substr(0, fullkey.size() - L) + b_suf[i];
                    break;
                }
            }
            if (!upkey.empty()) {
                size_t up = hdr.find("\"" + upkey + "\":", 0);
                if (up != std::string::npos) {
                    size_t sp2 = hdr.find("\"shape\":[", up);
                    if (sp2 != std::string::npos) {
                        sp2 += 9;
                        size_t se2 = hdr.find(']', sp2);
                        if (se2 != std::string::npos) {
                            const std::string svals2 = hdr.substr(sp2, se2 - sp2);
                            size_t comma2 = svals2.find(',');
                            if (comma2 != std::string::npos) rows = std::atoi(svals2.substr(0, comma2).c_str());
                        }
                    }
                }
            }
        }
        EXPECT(rows > 0, "live key %s has invalid paired lora_B/lora_up shape", fullkey.c_str());

        /* Normalize: strip diffusion_model., require transformer_blocks.{i}.{qwen suffix}. */
        std::string stem = key;
        const std::string dm = "diffusion_model.";
        if (stem.compare(0, dm.size(), dm) == 0) stem.erase(0, dm.size());
        const std::string tb = "transformer_blocks.";
        bool ok = stem.compare(0, tb.size(), tb) == 0;
        int bidx = -1;
        std::string rest;
        if (ok) {
            size_t i = tb.size();
            std::string digits;
            while (i < stem.size() && stem[i] >= '0' && stem[i] <= '9') digits.push_back(stem[i++]);
            if (!digits.empty() && i < stem.size() && stem[i] == '.') { bidx = std::atoi(digits.c_str()); rest = stem.substr(i + 1); }
            else ok = false;
        }
        bool known = false;
        for (int s = 0; s < 6; ++s) if (rest == kQwenSuffixesDotted[s]) known = true;
        if (!ok || !known || bidx < 0 || bidx >= 32) {
            std::fprintf(stderr, "FAIL: live key does not map to a Qwen-Image-2.1 target: %s\n", key.c_str());
            ++g_failures;
            return false;
        }
        /* lora_A is [rank, K]; the Qwen-Image-2.1 base weight must be [K, K]
         * (attn targets K=4096, img_mlp targets K=12288). */
        EXPECT(rank > 0 && Kdim > 0, "live key %s has invalid shape [%d,%d]", key.c_str(), rank, Kdim);

        const std::string canon = "transformer_blocks." + std::to_string(bidx) + "." + rest + ".weight";
        auto dit = dims.find(canon);
        if (dit == dims.end()) {
            dims.emplace(canon, std::make_pair(rows, Kdim));
        } else {
            EXPECT(dit->second.first == rows && dit->second.second == Kdim,
                   "duplicate target %s with conflicting dims", canon.c_str());
        }
        canonical.insert(canon);
        ++per_block[bidx];
        scan = best + best_len;
    }

    EXPECT(total == 384, "live file has %zu tensor keys, expected 384", total);
    EXPECT(downs == 192, "live file has %zu lora_A/lora_down keys, expected 192", downs);
    EXPECT(canonical.size() == 192, "live keys collapsed to %zu unique base tensors, expected 192", canonical.size());
    for (int b = 0; b < 32; ++b) {
        EXPECT(per_block[b] == 6, "block %d has %d matched targets, expected 6", b, per_block[b]);
    }

    /* End-to-end dry-run against the REAL consistency file: build a synthetic zero-byte base
     * carrying the 192 canonical Qwen-Image-2.1 target names ([K,K] I8 header-only stubs), so
     * fdit_lora_fold_dry_run validates the full mapping without a multi-GB checkpoint. */
    std::vector<StEntry> base_entries;
    base_entries.reserve(canonical.size());
    for (const std::string& nm : canonical) {
        const auto pd = dims.at(nm);
        StEntry e{nm, "I8", {pd.first, pd.second}, {}}; /* zero bytes: header-only stub */
        base_entries.push_back(std::move(e));
    }
    const fs::path stub_p = dir / "q21_live_stub_base.safetensors";
    EXPECT(write_safetensors(stub_p, base_entries), "failed to write live stub base");

    int32_t mapped = -1, unmapped = -1;
    char err[256] = {};
    const std::string live_path_str = live.string(); /* keep the buffer alive past c_str() */
    const char* lp[1] = {live_path_str.c_str()};
    const float st[1] = {1.0f};
    int32_t rc = fdit_lora_fold_dry_run(stub_p.string().c_str(), lp, st, 1, &mapped, &unmapped, err, sizeof(err));
    EXPECT(rc == FDIT_LORA_OK, "live dry_run failed (%d): %s", rc, err);
    EXPECT(mapped == 192, "live dry_run mapped=%d expected 192", mapped);
    EXPECT(unmapped == 0, "live dry_run unmapped=%d expected 0", unmapped);

    std::printf("[PASS] test_live_consistency_header (384 keys -> 192 matched Qwen-Image-2.1 base tensors)\n");
    return true;
}

} /* namespace */

int main() {
    fs::path tmp_dir = fs::temp_directory_path() / "fdit_test_qwen21_lora_fold_tmp";
    std::error_code ec;
    fs::create_directories(tmp_dir, ec);

    bool ok = true;
    ok = test_full_grid_stem_matching(tmp_dir) && ok;
    ok = test_key_form_variants(tmp_dir) && ok;
    ok = test_alpha_rank_and_zero_strength(tmp_dir) && ok;
    ok = test_live_consistency_header(tmp_dir) && ok;

    std::error_code ec_clean;
    fs::remove_all(tmp_dir, ec_clean); /* clean scratch files on every run */

    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    if (!ok) {
        std::fprintf(stderr, "test_qwen21_lora_fold: FAILED\n");
        return 1;
    }
    std::printf("test_qwen21_lora_fold: ALL PASS\n");
    return 0;
}
