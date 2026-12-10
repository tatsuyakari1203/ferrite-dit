/*
 * Ferrite-DiT FD-W31w — Speed-of-Light Pure-PTX TF32 Tensor-Core FunControlNet verification suite.
 * Zero Python/PyTorch/ComfyUI. ZERO hardcoded private paths: the checkpoint comes ONLY from
 * getenv("FDIT_QWEN21_FUN_CTRL_CKPT") (clean SKIP when unset or no CUDA device).
 * CUDA TEST HYGIENE enforced throughout:
 *   (1) host vectors NEVER passed to kernels — always cudaMalloc + cudaMemcpyHostToDevice;
 *   (2) every cudaMemcpy byte count multiplied by sizeof(T);
 *   (3) device output buffers poisoned with a NaN bit-pattern before every call;
 *   (4) one warm-up cycle before cudaMemGetInfo delta == 0 assertions across 3 cycles;
 *   (5) std::isnan for NaN checks; exact comparisons done via uint32_t bit patterns.
 */

#include "fdit_qwen21_fun_ctrl.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_failures = 0;
int g_checks = 0;

#define CHECK(cond, ...) do { ++g_checks; if (!(cond)) { ++g_failures; \
    std::printf("  FAIL [%s:%d]: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

/* ---- hygiene (5): NaN-bit-safe exact float comparison via uint32_t ---- */
inline uint32_t fc_bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
inline bool fc_bit_equal(float a, float b) { return fc_bits(a) == fc_bits(b); }

struct Rng {
    uint64_t s = 0x9E3779B97F4A7C15ull;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
    float next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return ((float)((s >> 11) & ((1ull << 53) - 1))) * (1.0f / 9007199254740992.0f) - 1.0f; }
};

#define FC_CUDA_OK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { ++g_failures; \
    std::printf("  FAIL [%s:%d]: %s -> %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(e_)); } } while (0)

/* RAII device allocator: guarantees 0B VRAM leak on every path (including failures). */
struct DevAlloc {
    std::vector<void*> bufs;
    ~DevAlloc() { for (void* p : bufs) if (p) cudaFree(p); bufs.clear(); }
    void* raw(size_t bytes) { void* p = nullptr; FC_CUDA_OK(cudaMalloc(&p, bytes)); bufs.push_back(p); return p; }
    float* f32(size_t n) { return static_cast<float*>(raw(n * sizeof(float))); }
};

/* Poison a device buffer with a known NaN bit pattern (uploaded H2D once, then D2D — never kernel args from host!). */
struct PoisonPool {
    float* d_nan = nullptr;
    size_t cap_bytes = 0;               /* device poison buffer grows to the largest poisoned extent */
    uint32_t nan_bits = 0x7FC0DECAu;   /* quiet NaN payload — compared via uint32_t per hygiene (5) */
    ~PoisonPool() { if (d_nan) cudaFree(d_nan); }
    bool ensure(size_t bytes) {         /* NEVER copy more bytes than the source buffer actually holds! */
        if (bytes <= cap_bytes) return true;
        std::vector<float> fill(bytes / sizeof(float) + 1);
        float nan_f; std::memcpy(&nan_f, &nan_bits, 4);
        for (float& f : fill) f = nan_f;
        float* nd = nullptr;
        if (cudaMalloc(&nd, fill.size() * sizeof(float)) != cudaSuccess) return false;
        if (cudaMemcpy(nd, fill.data(), fill.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) { cudaFree(nd); return false; }
        if (d_nan) cudaFree(d_nan);     /* free old only AFTER new upload succeeds: no leak on failure */
        d_nan = nd; cap_bytes = fill.size() * sizeof(float);
        return true;
    }
    bool init() {
        if (!ensure(sizeof(float))) return false;
        float back = 0.0f;              /* verify pattern round-trips and IS a NaN (std::isnan + uint32_t bits) */
        if (cudaMemcpy(&back, d_nan, sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        return std::isnan(back) && fc_bits(back) == nan_bits;
    }
    void poison(void* dst, size_t bytes) { if (dst && bytes && ensure(bytes)) FC_CUDA_OK(cudaMemcpy(dst, d_nan, bytes, cudaMemcpyDeviceToDevice)); }
};

/* Dynamic per-call opt-out toggle: FCIT_QWEN21_FUN_CTRL_LEGACY is read by EVERY step_block call. */
void set_legacy_env(bool on) {
#ifdef _WIN32
    if (on) _putenv_s("FDIT_QWEN21_FUN_CTRL_LEGACY", "1"); else _putenv_s("FDIT_QWEN21_FUN_CTRL_LEGACY", "");
#else
    if (on) setenv("FDIT_QWEN21_FUN_CTRL_LEGACY", "1", 1); else unsetenv("FDIT_QWEN21_FUN_CTRL_LEGACY");
#endif
}

/* ------------------------------ Host-only Test 1: default config ------------------------------ */
void test_default_config() {
    std::printf("[test] default_config (host-only)\n");
    FditQwen21FunCtrlConfig cfg;
    std::memset(&cfg, 0xAB, sizeof(cfg));           /* dirty first: defaults must overwrite everything */
    fdit_qwen21_fun_ctrl_default_config(&cfg);
    CHECK(cfg.stream_blocks_low_vram == 1, "stream_blocks_low_vram default should be 1 (~420 MiB VRAM), got %d", cfg.stream_blocks_low_vram);
    CHECK(fc_bit_equal(cfg.strength, 1.0f), "strength default should be exactly 1.0f");
    CHECK(fc_bit_equal(cfg.start_percent, 0.0f), "start_percent default should be exactly 0.0f");
    CHECK(fc_bit_equal(cfg.end_percent, 0.85f), "end_percent default should be exactly 0.85f");
    for (int i = 0; i < 4; ++i) CHECK(fc_bit_equal(cfg.reserved[i], 0.0f), "reserved[%d] should be zero", i);
    fdit_qwen21_fun_ctrl_default_config(nullptr);   /* NULL-safe no-op: must not crash */
    CHECK(true, "default_config(NULL) survived");
}

/* ------------------------------ Host-only Test 2: NULL / error codes ------------------------------ */
void test_error_codes() {
    std::printf("[test] error codes & NULL handling (host-only)\n");
    FditQwen21FunCtrl* ctx = reinterpret_cast<FditQwen21FunCtrl*>(0xDEADBEEF);

    CHECK(fdit_qwen21_fun_ctrl_load(nullptr, nullptr, &ctx) == FDIT_QWEN21_FUN_CTRL_ERR_ARG, "load(NULL path) -> ERR_ARG");
    CHECK(fdit_qwen21_fun_ctrl_load("", nullptr, &ctx) == FDIT_QWEN21_FUN_CTRL_ERR_ARG, "load(empty path) -> ERR_ARG");
    CHECK(fdit_qwen21_fun_ctrl_load("/definitely/not/here/fun_ctrl_sol.safetensors", nullptr, &ctx) == FDIT_QWEN21_FUN_CTRL_ERR_IO, "load(missing file) -> ERR_IO");
    CHECK(fdit_qwen21_fun_ctrl_load("/definitely/not/here/fun_ctrl_sol.safetensors", nullptr, nullptr) == FDIT_QWEN21_FUN_CTRL_ERR_ARG, "load(NULL out_ctx) -> ERR_ARG");

    FditQwen21FunCtrlConfig bad;
    fdit_qwen21_fun_ctrl_default_config(&bad);
    bad.stream_blocks_low_vram = 2;
    CHECK(fdit_qwen21_fun_ctrl_load("/definitely/not/here/fun_ctrl_sol.safetensors", &bad, &ctx) == FDIT_QWEN21_FUN_CTRL_ERR_ARG, "load(bad stream mode) -> ERR_ARG");
    fdit_qwen21_fun_ctrl_default_config(&bad);
    bad.start_percent = 0.9f; bad.end_percent = 0.1f;
    CHECK(fdit_qwen21_fun_ctrl_load("/definitely/not/here/fun_ctrl_sol.safetensors", &bad, &ctx) == FDIT_QWEN21_FUN_CTRL_ERR_ARG, "load(start>end) -> ERR_ARG");

    fdit_qwen21_fun_ctrl_free(nullptr);             /* NULL-safe */
    CHECK(true, "free(NULL) survived");

    /* Dummy non-NULL device pointers: every check below returns ERR_ARG BEFORE any launch/copy. */
    float* a = reinterpret_cast<float*>(0x1); float* b = reinterpret_cast<float*>(0x2);
    float* c = reinterpret_cast<float*>(0x3); float* d = reinterpret_cast<float*>(0x4);
    CHECK(fdit_qwen21_fun_ctrl_prepare_inpaint_image_f32(nullptr, b, 4, 4, c, d, 2, 2, nullptr) == FDIT_QWEN21_FUN_CTRL_ERR_ARG, "prepare(NULL src) -> ERR_ARG");
    CHECK(fdit_qwen21_fun_ctrl_prepare_inpaint_image_f32(a, b, 0, 4, c, d, 2, 2, nullptr) == FDIT_QWEN21_FUN_CTRL_ERR_ARG, "prepare(width=0) -> ERR_ARG");
    CHECK(fdit_qwen21_fun_ctrl_prepare_inpaint_image_f32(a, b, 4, 4, c, d, -1, 2, nullptr) == FDIT_QWEN21_FUN_CTRL_ERR_ARG, "prepare(h_lat=-1) -> ERR_ARG");
    CHECK(fdit_qwen21_fun_ctrl_pack_129_f32(a, nullptr, c, 4, 4, d, nullptr) == FDIT_QWEN21_FUN_CTRL_ERR_ARG, "pack(NULL keep) -> ERR_ARG");
    CHECK(fdit_qwen21_fun_ctrl_pack_129_f32(a, b, nullptr, 4, 4, d, nullptr) == FDIT_QWEN21_FUN_CTRL_ERR_ARG, "pack(NULL inpaint) -> ERR_ARG");
    CHECK(fdit_qwen21_fun_ctrl_pack_129_f32(a, b, c, 0, 4, d, nullptr) == FDIT_QWEN21_FUN_CTRL_ERR_ARG, "pack(h_lat=0) -> ERR_ARG");
    CHECK(fdit_qwen21_fun_ctrl_step_block_f32(nullptr, 0, 0.5f, 0.0f, 1.0f, a, b, c, d, 4, 0, a + 8, b + 8, nullptr)
          == FDIT_QWEN21_FUN_CTRL_ERR_ARG, "step(NULL ctx) -> ERR_ARG");
}

/* ------------------------------ Live-input scaffolding ------------------------------ */

struct StepInputs {
    int T = 0, prefix = 0;
    float *tok = nullptr, *pristine = nullptr, *mod = nullptr, *rope = nullptr;
    float *c_state = nullptr, *x_inout = nullptr;      /* device I/O buffers (poisoned before every run) */
    std::vector<float> h_tok, h_pristine, h_mod, h_rope, h_xinit;   /* host reference copies (hygiene (1): H2D only!) */
};

static bool build_inputs(StepInputs& in, int T, int prefix, uint64_t seed) {
    in.T = T; in.prefix = prefix;
    in.h_tok.assign((size_t)T * 129, 0.0f);
    in.h_pristine.assign((size_t)T * 4096, 0.0f);
    in.h_mod.assign((size_t)T * 6 * 4096, 0.0f);
    in.h_rope.assign((size_t)T * 128, 0.0f);
    in.h_xinit.assign((size_t)T * 4096, 0.0f);
    Rng rng(seed);
    for (float& v : in.h_tok)      v = rng.next() * 0.5f;
    for (float& v : in.h_pristine) v = rng.next() * 0.5f;
    for (float& v : in.h_mod)      v = rng.next() * 0.25f;
    for (float& v : in.h_rope)     v = rng.next();          /* cos/sin-like values in [-1,1] */
    for (float& v : in.h_xinit)    v = rng.next() * 0.5f;   /* deterministic x_inout initial state */
    return true;   /* device allocation + H2D upload happen in alloc_inputs (hygiene (1)+(2)) */
}

static bool alloc_inputs(StepInputs& in) {
    void* p = nullptr;
    auto alloc = [&](float** dst, size_t nfloat) -> bool {
        if (cudaMalloc(&p, nfloat * sizeof(float)) != cudaSuccess) return false;
        *dst = static_cast<float*>(p);
        return true;
    };
    if (!alloc(&in.tok, (size_t)in.T * 129)) return false;
    if (!alloc(&in.pristine, (size_t)in.T * 4096)) return false;
    if (!alloc(&in.mod, (size_t)in.T * 6 * 4096)) return false;
    if (!alloc(&in.rope, (size_t)in.T * 128)) return false;
    if (!alloc(&in.c_state, (size_t)in.T * 4096)) return false;
    if (!alloc(&in.x_inout, (size_t)in.T * 4096)) return false;
    /* hygiene (1)+(2): host vectors reach the GPU ONLY via cudaMemcpy with sizeof-scaled byte counts. */
    FC_CUDA_OK(cudaMemcpy(in.tok, in.h_tok.data(), in.h_tok.size() * sizeof(float), cudaMemcpyHostToDevice));
    FC_CUDA_OK(cudaMemcpy(in.pristine, in.h_pristine.data(), in.h_pristine.size() * sizeof(float), cudaMemcpyHostToDevice));
    FC_CUDA_OK(cudaMemcpy(in.mod, in.h_mod.data(), in.h_mod.size() * sizeof(float), cudaMemcpyHostToDevice));
    FC_CUDA_OK(cudaMemcpy(in.rope, in.h_rope.data(), in.h_rope.size() * sizeof(float), cudaMemcpyHostToDevice));
    return true;
}

static void free_inputs(StepInputs& in) {
    if (in.tok) cudaFree(in.tok);
    if (in.pristine) cudaFree(in.pristine);
    if (in.mod) cudaFree(in.mod);
    if (in.rope) cudaFree(in.rope);
    if (in.c_state) cudaFree(in.c_state);
    if (in.x_inout) cudaFree(in.x_inout);
    in.tok = in.pristine = in.mod = in.rope = in.c_state = in.x_inout = nullptr;
}

struct RunResult { bool ok = false; std::vector<float> c_state, x_inout; };

/* One full variant run: load ctx (streaming/resident), flip the LEGACY env, poison+seed outputs, step blocks, read back. */
static RunResult run_steps(const char* ckpt, int mode_stream, bool legacy, const std::vector<int>& block_idx,
                           StepInputs& in, PoisonPool& poison) {
    RunResult rr;
    set_legacy_env(legacy);                       /* dynamic per-call opt-out — read by EVERY step_block call */
    FditQwen21FunCtrlConfig cfg;
    fdit_qwen21_fun_ctrl_default_config(&cfg);
    cfg.stream_blocks_low_vram = mode_stream;
    FditQwen21FunCtrl* ctx = nullptr;
    int rc = fdit_qwen21_fun_ctrl_load(ckpt, &cfg, &ctx);
    if (rc != FDIT_QWEN21_FUN_CTRL_OK || !ctx) {
        ++g_failures; std::printf("  FAIL: load(mode=%d legacy=%d) rc=%d\n", mode_stream, (int)legacy, rc);
        set_legacy_env(false);
        return rr;
    }
    /* hygiene (3): poison BOTH output buffers with the NaN pattern, then seed real initial values via H2D copies. */
    poison.poison(in.c_state, (size_t)in.T * 4096 * sizeof(float));
    poison.poison(in.x_inout, (size_t)in.T * 4096 * sizeof(float));
    std::vector<float> zc((size_t)in.T * 4096, 0.0f);
    FC_CUDA_OK(cudaMemcpy(in.c_state, zc.data(), zc.size() * sizeof(float), cudaMemcpyHostToDevice));
    FC_CUDA_OK(cudaMemcpy(in.x_inout, in.h_xinit.data(), in.h_xinit.size() * sizeof(float), cudaMemcpyHostToDevice));
    for (int idx : block_idx) {
        rc = fdit_qwen21_fun_ctrl_step_block_f32(ctx, idx, 0.5f, 0.0f, 1.0f,
                                                 in.pristine, in.tok, in.mod, in.rope,
                                                 in.T, in.prefix, in.c_state, in.x_inout, nullptr);
        CHECK(rc == FDIT_QWEN21_FUN_CTRL_OK, "step idx=%d mode=%d legacy=%d rc=%d want OK", idx, mode_stream, (int)legacy, rc);
        if (rc != FDIT_QWEN21_FUN_CTRL_OK) break;
    }
    FC_CUDA_OK(cudaDeviceSynchronize());
    fdit_qwen21_fun_ctrl_free(ctx);
    set_legacy_env(false);
    rr.c_state.resize((size_t)in.T * 4096);
    rr.x_inout.resize((size_t)in.T * 4096);
    FC_CUDA_OK(cudaMemcpy(rr.c_state.data(), in.c_state, rr.c_state.size() * sizeof(float), cudaMemcpyDeviceToHost));
    FC_CUDA_OK(cudaMemcpy(rr.x_inout.data(), in.x_inout, rr.x_inout.size() * sizeof(float), cudaMemcpyDeviceToHost));
    rr.ok = true;
    return rr;
}

/* Parity metrics: cos >= 0.9999 always; rel_l2 <= max_rel_l2 (5e-3 single-block; 1.5e-2 for the 16-block
 * TF32+INT8 row-quant stacking path whose per-block quant noise accumulates), all finite (std::isnan/isinf), no stale poison bits. */
static void compare_runs(const char* what, const std::vector<float>& a, const std::vector<float>& b,
                         uint32_t poison_bits, double max_rel_l2) {
    CHECK(a.size() == b.size() && !a.empty(), "%s: size mismatch (%zu vs %zu)", what, a.size(), b.size());
    if (a.size() != b.size() || a.empty()) return;
    double dot = 0.0, na = 0.0, nb = 0.0, diff = 0.0;
    bool all_fin = true; size_t stale = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const float x = a[i], y = b[i];
        if (std::isnan(x) || std::isinf(x) || std::isnan(y) || std::isinf(y)) all_fin = false;   /* hygiene (5) */
        if (fc_bits(x) == poison_bits) ++stale;                                                  /* hygiene (3): no stale poison */
        dot += (double)x * y; na += (double)x * x; nb += (double)y * y; diff += (double)(x - y) * (x - y);
    }
    CHECK(all_fin, "%s: non-finite value present (NaN/Inf)", what);
    CHECK(stale == 0, "%s: %zu elements still hold the stale poison bit pattern 0x%08X", what, stale, poison_bits);
    const double cos = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-300);
    const double rel_l2 = std::sqrt(diff) / (std::sqrt(na) + 1e-300);
    std::printf("  %s: cos=%.8f rel_l2=%.3e\n", what, cos, rel_l2);
    CHECK(cos >= 0.9999, "%s: cos %.8f < 0.9999", what, cos);
    CHECK(rel_l2 <= max_rel_l2, "%s: rel_l2 %.3e > %.3e", what, rel_l2, max_rel_l2);
}

/* ------------------------------ Live Test A: SoL vs LEGACY parity ------------------------------ */
static void parity_case(PoisonPool& poison, const char* ckpt, int T, int prefix, int mode_stream, bool full16) {
    std::printf("[test] parity T=%d prefix=%d mode=%s scope=%s\n", T, prefix,
                mode_stream ? "streaming" : "resident", full16 ? "16-block" : "single-block");
    StepInputs in;
    Rng seed_gen(T * 7919u + prefix * 104729u + (mode_stream ? 3u : 7u) + (full16 ? 11u : 5u));
    if (!build_inputs(in, T, prefix, seed_gen.s)) return;
    if (!alloc_inputs(in)) { free_inputs(in); return; }
    std::vector<int> blocks;
    if (full16) { for (int i = 0; i < 16; ++i) blocks.push_back(i * 2); }   /* even base blocks {0..30} -> control blocks {0..15} */
    else blocks.push_back(0);                                               /* single-block: block-0 seeding path only */
    const RunResult sol = run_steps(ckpt, mode_stream, false, blocks, in, poison);   /* SoL path (env cleared) */
    const RunResult leg = run_steps(ckpt, mode_stream, true, blocks, in, poison);     /* legacy path (env == "1") */
    if (sol.ok && leg.ok) {
        const double tol = full16 ? 1.5e-2 : 5e-3;   /* 16-block TF32+INT8 row-quant stacking accumulates per-block noise */
        compare_runs("c_state", sol.c_state, leg.c_state, poison.nan_bits, tol);
        compare_runs("x_inout", sol.x_inout, leg.x_inout, poison.nan_bits, tol);
    }
    free_inputs(in);
}

/* Bit-exact prefix mutation invariance: gemm_bias covers ONLY [prefix_len, T), so mutating the prefix rows of
 * control_129_tok must leave EVERY output bit untouched (compared via uint32_t patterns). */
static void prefix_mutation_case(PoisonPool& poison, const char* ckpt, int T, int prefix, int mode_stream) {
    std::printf("[test] prefix-mutation invariance T=%d prefix=%d mode=%s\n", T, prefix, mode_stream ? "streaming" : "resident");
    StepInputs in;
    Rng seed_gen(T * 6151u + prefix * 3571u + (mode_stream ? 13u : 17u));
    if (!build_inputs(in, T, prefix, seed_gen.s)) return;
    if (!alloc_inputs(in)) { free_inputs(in); return; }
    const std::vector<int> blocks = { 0, 8 };      /* b=0 reads tok (seeding); b=8 never reads tok at all */
    const RunResult base = run_steps(ckpt, mode_stream, false, blocks, in, poison);
    /* Mutate the prefix rows of control_129_tok ONLY. */
    for (int t = 0; t < prefix; ++t)
        for (int c = 0; c < 129; ++c)
            in.h_tok[(size_t)t * 129 + c] = -in.h_tok[(size_t)t * 129 + c] + 0.37f;
    FC_CUDA_OK(cudaMemcpy(in.tok, in.h_tok.data(), in.h_tok.size() * sizeof(float), cudaMemcpyHostToDevice));
    const RunResult mut = run_steps(ckpt, mode_stream, false, blocks, in, poison);
    if (base.ok && mut.ok) {
        size_t mism_c = 0, mism_x = 0;
        for (size_t i = 0; i < base.c_state.size(); ++i) if (fc_bits(base.c_state[i]) != fc_bits(mut.c_state[i])) ++mism_c;
        for (size_t i = 0; i < base.x_inout.size(); ++i) if (fc_bits(base.x_inout[i]) != fc_bits(mut.x_inout[i])) ++mism_x;
        CHECK(mism_c == 0 && mism_x == 0,
              "prefix mutation must be BIT-EXACT invariant: %zu/%zu c_state bits and %zu/%zu x_inout bits differ",
              mism_c, base.c_state.size(), mism_x, base.x_inout.size());
    }
    free_inputs(in);
}

/* ------------------------------ Live Test B: 0B VRAM leak across cycles ------------------------------ */
static void leak_test(const char* ckpt) {
    std::printf("[test] 0B VRAM leak: warm-up then 3 cycles with cudaMemGetInfo delta == 0\n");
    const int T2 = 8;
    StepInputs in;
    Rng seed_gen(0xF00DCAFEull);
    if (!build_inputs(in, T2, 0, seed_gen.s)) return;
    if (!alloc_inputs(in)) { free_inputs(in); return; }
    const std::vector<int> blocks = { 0, 16 };      /* two active blocks: b=0 (seeding+before_proj) and b=8 */

    struct Cycle { size_t before = 0, after = 0; };
    auto run_cycle = [&](Cycle& c) {
        FC_CUDA_OK(cudaMemGetInfo(&c.before, nullptr));
        FditQwen21FunCtrl* cx = nullptr;
        const int r = fdit_qwen21_fun_ctrl_load(ckpt, nullptr, &cx);   /* default streaming cfg (~420 MiB budget) */
        if (r == FDIT_QWEN21_FUN_CTRL_OK && cx) {
            FC_CUDA_OK(cudaMemset(in.c_state, 0, (size_t)T2 * 4096 * sizeof(float)));
            FC_CUDA_OK(cudaMemset(in.x_inout, 0, (size_t)T2 * 4096 * sizeof(float)));
            for (int idx : blocks) {
                const int r2 = fdit_qwen21_fun_ctrl_step_block_f32(cx, idx, 0.5f, 0.0f, 1.0f,
                                                                   in.pristine, in.tok, in.mod, in.rope, T2, 0,
                                                                   in.c_state, in.x_inout, nullptr);
                CHECK(r2 == FDIT_QWEN21_FUN_CTRL_OK, "leak cycle idx=%d rc=%d want OK", idx, r2);
            }
            FC_CUDA_OK(cudaDeviceSynchronize());
        } else { ++g_failures; std::printf("  FAIL: leak cycle load rc=%d\n", r); }
        fdit_qwen21_fun_ctrl_free(cx);
        FC_CUDA_OK(cudaDeviceSynchronize());
        FC_CUDA_OK(cudaMemGetInfo(&c.after, nullptr));
        return r;
    };

    Cycle warm{};
    CHECK(run_cycle(warm) == FDIT_QWEN21_FUN_CTRL_OK, "warm-up leak cycle rc");   /* hygiene (4): warm BEFORE delta asserts */
    for (int cyc = 0; cyc < 3; ++cyc) {
        Cycle c{};
        CHECK(run_cycle(c) == FDIT_QWEN21_FUN_CTRL_OK, "leak cycle %d rc", cyc);
        const long long drift = (long long)c.before - (long long)c.after;   /* >0 means memory lost */
        std::printf("  leak cycle %d: free_before=%zu free_after=%zu drift=%lld B\n", cyc, c.before, c.after, drift);
        CHECK(drift == 0, "leak cycle %d lost %lld B — VRAM leak (delta must be exactly 0)", cyc, drift);
    }
    free_inputs(in);
}

/* ------------------------------ Live Test C: interleaved ABBA timing ------------------------------ */
static void timing_case(const char* ckpt, int T, int prefix, bool resident) {
    std::printf("[test] ABBA timing T=%d prefix=%d mode=%s across 16 blocks\n", T, prefix,
                resident ? "resident" : "streaming");
    StepInputs in;
    Rng seed_gen(T * 4241u + prefix * 7907u + (resident ? 23u : 19u));
    if (!build_inputs(in, T, prefix, seed_gen.s)) return;
    if (!alloc_inputs(in)) { free_inputs(in); return; }
    std::vector<int> blocks;
    for (int i = 0; i < 16; ++i) blocks.push_back(i * 2);

    set_legacy_env(false);                       /* load once; the opt-out is dynamic per call so env flips between reps */
    FditQwen21FunCtrlConfig cfg;
    fdit_qwen21_fun_ctrl_default_config(&cfg);   /* same cfg construction as run_steps */
    cfg.stream_blocks_low_vram = resident ? 0 : 1;
    FditQwen21FunCtrl* ctx = nullptr;
    const int rc = fdit_qwen21_fun_ctrl_load(ckpt, &cfg, &ctx);
    if (rc != FDIT_QWEN21_FUN_CTRL_OK || !ctx) { ++g_failures; std::printf("  FAIL: timing load rc=%d\n", rc); set_legacy_env(false); free_inputs(in); return; }

    auto reset_outputs = [&]() {
        std::vector<float> zc((size_t)T * 4096, 0.0f);
        FC_CUDA_OK(cudaMemcpy(in.c_state, zc.data(), zc.size() * sizeof(float), cudaMemcpyHostToDevice));
        FC_CUDA_OK(cudaMemcpy(in.x_inout, in.h_xinit.data(), in.h_xinit.size() * sizeof(float), cudaMemcpyHostToDevice));
    };
    auto time_variant = [&](bool legacy) -> double {
        set_legacy_env(legacy);
        reset_outputs();
        const auto t0 = std::chrono::steady_clock::now();
        for (int idx : blocks) {
            const int r = fdit_qwen21_fun_ctrl_step_block_f32(ctx, idx, 0.5f, 0.0f, 1.0f,
                                                              in.pristine, in.tok, in.mod, in.rope, T, prefix,
                                                              in.c_state, in.x_inout, nullptr);
            CHECK(r == FDIT_QWEN21_FUN_CTRL_OK, "timing step idx=%d legacy=%d rc=%d", idx, (int)legacy, r);
        }
        FC_CUDA_OK(cudaDeviceSynchronize());
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };

    time_variant(false);                                   /* 1 warm-up run */
    const double a1 = time_variant(true), b1 = time_variant(false);   /* true palindromic ABBA: legacy, sol, sol, legacy */
    const double b2 = time_variant(false), a2 = time_variant(true);
    set_legacy_env(false);
    fdit_qwen21_fun_ctrl_free(ctx);

    const double avg_legacy = (a1 + a2) / 2.0;             /* 2 reps per variant */
    const double avg_sol    = (b1 + b2) / 2.0;
    const double combined   = (a1 + a2 + b1 + b2) / 4.0;   /* 1 warm-up + 2 reps x 2 variants -> /4.0 over timed runs */
    std::printf("  ABBA T=%d mode=%s: legacy=%.3f ms  sol=%.3f ms  combined_mean=%.3f ms  speedup=%.3f\n",
                T, resident ? "resident" : "streaming", avg_legacy, avg_sol, combined, avg_legacy / (avg_sol + 1e-12));
    CHECK(avg_legacy > 0.0 && avg_sol > 0.0, "ABBA timings must be positive");
    free_inputs(in);
}

} /* anonymous namespace */

int main() {
    std::printf("=== fdit_qwen21_fun_ctrl SoL verification suite (FD-W31w) ===\n");

    /* ---- host-only ABI/config checks: always run, no GPU or checkpoint needed ---- */
    test_default_config();
    test_error_codes();

    int dev_count = 0;
    const bool have_gpu = (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0);
    const char* ckpt = std::getenv("FDIT_QWEN21_FUN_CTRL_CKPT");   /* ZERO hardcoded private paths! */
    if (!have_gpu || !ckpt || !ckpt[0]) {
        std::printf("SKIP live section: %s\n", !have_gpu ? "no CUDA device available" : "FDIT_QWEN21_FUN_CTRL_CKPT unset");
        std::printf("=== %d checks, %d failures -> %s ===\n", g_checks, g_failures, g_failures == 0 ? "PASS" : "FAIL");
        return g_failures == 0 ? 0 : 1;
    }

    PoisonPool poison;
    if (!poison.init()) { std::printf("FAIL: poison pool init (NaN bits 0x7FC0DECA)\n"); return 1; }

    /* ---- (a) single-block & full 16-block parity on both token counts, both VRAM modes ---- */
    parity_case(poison, ckpt, 128, 16, 1, false);     /* streaming, single-block */
    parity_case(poison, ckpt, 128, 16, 1, true);      /* streaming, full 16-block */
    parity_case(poison, ckpt, 1024, 64, 1, false);    /* streaming, single-block */
    parity_case(poison, ckpt, 1024, 64, 1, true);     /* streaming, full 16-block */
    parity_case(poison, ckpt, 128, 16, 0, false);     /* resident, single-block */
    parity_case(poison, ckpt, 128, 16, 0, true);      /* resident, full 16-block */
    parity_case(poison, ckpt, 1024, 64, 0, false);    /* resident, single-block */
    parity_case(poison, ckpt, 1024, 64, 0, true);     /* resident, full 16-block */

    /* ---- bit-exact prefix mutation invariance ---- */
    prefix_mutation_case(poison, ckpt, 128, 16, 1);
    prefix_mutation_case(poison, ckpt, 1024, 64, 1);

    /* ---- (b) warm-up then 3-cycle 0B VRAM leak check ---- */
    leak_test(ckpt);

    /* ---- (c) interleaved ABBA timing across 16 blocks: streaming T=256/1024 + resident T=1024/2048
     * (resident runs measure true GPU speedup without the ~530ms PCIe H2D weight-staging floor) ---- */
    timing_case(ckpt, 256, 32, false);
    timing_case(ckpt, 1024, 64, false);
    timing_case(ckpt, 1024, 64, true);
    timing_case(ckpt, 2048, 128, true);

    std::printf("=== %d checks, %d failures -> %s ===\n", g_checks, g_failures, g_failures == 0 ? "PASS" : "FAIL");
    return g_failures == 0 ? 0 : 1;
}