/*
 * FD-Q21-W5b — Qwen-Image-2.1 End-to-End Pure-CUDA Pipeline Orchestrator test suite.
 *
 * CUDA TEST HYGIENE compliance:
 *  (1) host std::vector::data() is NEVER passed to a kernel — this TU has no kernels at all
 *      (g++-compiled); every device buffer it touches is cudaMalloc'd and moved with
 *      cudaMemcpy*HostToDevice using sizeof-multiplied byte counts. Reference images handed to the
 *      pipeline use is_device=0 host pointers ONLY (the pipeline stages them HtoD itself).
 *  (2) every cudaMemcpy byte count is multiplied by sizeof(T) explicitly.
 *  (3) device output buffers are poisoned with canonical-NaN bit patterns (0x7FC00000) before every
 *      pipeline run and verified post-run via std::isnan + uint32_t bit comparisons.
 *  (4) one warm-up end-to-end run precedes any cudaMemGetInfo delta == 0 assertion, which is then
 *      checked across 3 repeated full-pipeline cycles; bit-identical outputs across cycles double as
 *      the deterministic Philox/Box-Muller seed check (a different-seed run must differ).
 *  (5) NaN detection uses std::isnan(x) only (never x != NAN); NaN/poison comparisons are done on
 *      uint32_t bit patterns.
 */
#include "fdit_qwen21_pipeline.h"
#include "fdit_qwen21_dit.h"   /* FD-Q21-W5c block-hook ABI + parity tests */
#include "fdit_qwen3vl_te.h" /* token-ID constants for the live E2E prompt shapes */

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

static int g_fail = 0;

#define EXPECT(cond, msg)                                                            \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::printf("  FAIL [%s:%d] %s\n", __FILE__, __LINE__, (msg));           \
            ++g_fail;                                                                \
        }                                                                            \
    } while (0)

#define REQUIRE(cond, msg)                                                           \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::printf("  FAIL(abort) [%s:%d] %s\n", __FILE__, __LINE__, (msg));    \
            ++g_fail;                                                                \
            return false;                                                            \
        }                                                                            \
    } while (0)

#define CUDA_OK(call, msg)                                                           \
    do {                                                                             \
        const cudaError_t e_ = (call);                                               \
        if (e_ != cudaSuccess) {                                                     \
            std::printf("  FAIL(cuda) [%s:%d] %s: %s\n", __FILE__, __LINE__, (msg),  \
                        cudaGetErrorString(e_));                                     \
            ++g_fail;                                                                \
            return false;                                                            \
        }                                                                            \
    } while (0)

/* ------------------------------------------------------------- utilities -- */

static bool file_exists(const char* p) {
    std::ifstream f(p, std::ios::binary);
    return f.good();
}

/* Canonical-NaN poison bit pattern used by both the implementation and this suite. */
static const uint32_t kPoisonBits = 0x7FC00000u;

static float poison_float() {
    float f;
    std::memcpy(&f, &kPoisonBits, sizeof(f)); /* sizeof(float)-multiplied bit copy */
    return f;
}

/* ------------------------------------------- 1. default config + ABI layout -- */

static bool test_default_config_and_layout() {
    std::printf("[1] default config + ABI layout\n");

    FditQwen21PipelineConfig cfg{};
    std::memset(&cfg, 0xDD, sizeof(cfg)); /* prove default_config overwrites everything */
    fdit_qwen21_pipeline_default_config(&cfg);

    EXPECT(cfg.width == 1024, "default width == 1024");
    EXPECT(cfg.height == 1024, "default height == 1024");
    EXPECT(cfg.num_steps == 8, "default num_steps == 8 (Turbo)");
    EXPECT(cfg.out_channels == 3, "default out_channels == 3");
    EXPECT(cfg.cfg_scale == 1.0f, "default cfg_scale == 1.0f");
    EXPECT(cfg.shift == 3.0f, "default shift == 3.0f");
    EXPECT(cfg.lora_strength == 0.80f, "default lora_strength == 0.80f");
    EXPECT(cfg.ctrl_strength == 1.0f, "default ctrl_strength == 1.0f");
    EXPECT(cfg.seed == 42ull, "default seed == 42");
    EXPECT(cfg.use_prefix_cache == 1, "default use_prefix_cache == 1");
    EXPECT(cfg.vae_tile_size_px == 0, "default vae_tile_size_px == 0 (untiled)");
    EXPECT(cfg.is_turbo == 1, "default is_turbo == 1");
    EXPECT(cfg.reserved0 == 0 && cfg.reserved1 == 0, "reserved fields zeroed");

    /* NULL-safety: must not crash. */
    fdit_qwen21_pipeline_default_config(nullptr);

    /* Exact ABI layout: 64 bytes, seed at offset 32 (uint64_t => 8-byte alignment). */
    static_assert(sizeof(FditQwen21PipelineConfig) == 64, "config must be exactly 64 bytes");
    static_assert(offsetof(FditQwen21PipelineConfig, seed) == 32, "seed must sit at offset 32");
    static_assert(alignof(FditQwen21PipelineConfig) == 8, "uint64_t member forces 8-byte alignment");
    EXPECT(sizeof(FditQwen21PipelinePaths) == sizeof(const char*) * 5, "Paths is five pointers");

    return true;
}

/* ------------------------------------------- 2. sigma schedule math check -- */

static bool test_sigma_schedule() {
    std::printf("[2] shifted FlowMatch sigma schedule math\n");

    const int N = 8;
    for (const float shift : {1.0f, 2.0f, 3.0f, 7.0f}) {
        /* Endpoints are exact for any finite shift > 0. */
        EXPECT(fdit_qwen21_pipeline_sigma_at(0, N, shift) == 1.0f, "sigma[0] == 1 exactly");
        EXPECT(fdit_qwen21_pipeline_sigma_at(N, N, shift) == 0.0f, "sigma[N] == 0 exactly");

        /* Strictly monotone decreasing + NaN-free across the whole schedule. */
        bool mono = true;
        for (int i = 0; i < N; ++i) {
            const float a = fdit_qwen21_pipeline_sigma_at(i, N, shift);
            const float b = fdit_qwen21_pipeline_sigma_at(i + 1, N, shift);
            if (!(b < a)) mono = false;
            if (std::isnan(a) || std::isnan(b)) mono = false; /* hygiene #5: std::isnan only */
        }
        EXPECT(mono, "sigma schedule strictly decreasing + NaN-free");

        /* Closed-form parity against the explicit formula t = 1 - i/N. */
        bool parity = true;
        for (int i = 0; i <= N; ++i) {
            const float t = 1.0f - (float)i / (float)N;
            const float expect = (shift * t) / (1.0f + (shift - 1.0f) * t);
            const float got = fdit_qwen21_pipeline_sigma_at(i, N, shift);
            if (std::fabs(got - expect) > 1e-6f) parity = false;
        }
        EXPECT(parity, "helper matches closed-form shifted formula");

        /* shift == 1 degenerates to the linear schedule; shift > 1 bends above it mid-trajectory. */
        if (shift == 1.0f) {
            bool lin = true;
            for (int i = 0; i <= N; ++i) {
                const float lin_v = 1.0f - (float)i / (float)N;
                if (std::fabs(fdit_qwen21_pipeline_sigma_at(i, N, shift) - lin_v) > 1e-6f) lin = false;
            }
            EXPECT(lin, "shift==1 -> linear sigma(t)=t");
        } else {
            const int mid = N / 2;
            const float lin_v = 1.0f - (float)mid / (float)N;
            EXPECT(fdit_qwen21_pipeline_sigma_at(mid, N, shift) > lin_v + 1e-4f,
                   "shift>1 keeps sigma above the linear schedule mid-trajectory");
        }
    }

    /* num_steps range used by the implementation: sigmas[101] stack array covers i <= 100. */
    EXPECT(fdit_qwen21_pipeline_sigma_at(100, 100, 3.0f) == 0.0f, "max-step endpoint exact");
    return true;
}

/* ------------------------------------- 3. Euler update parity + NaN hygiene -- */

static bool test_euler_update_parity() {
    std::printf("[3] Euler FlowMatch update parity + NaN hygiene utilities\n");

    /* Simulate the exact loop the implementation runs: x <- x + (sigma[i+1]-sigma[i]) * v with a
     * constant velocity field. FlowMatch velocity v = noise - data and sigma decreases 1 -> 0, so the
     * endpoint must equal x_init + (sigma[N] - sigma[0]) * v = x_init - v. */
    const int N = 8;
    const float shift = 3.0f;
    const float v = 0.7f;
    float x = 1.25f; /* scalar stand-in for the [64, h/16, w/16] latent tensor */
    for (int i = 0; i < N; ++i) {
        const float s_cur = fdit_qwen21_pipeline_sigma_at(i, N, shift);
        const float s_next = fdit_qwen21_pipeline_sigma_at(i + 1, N, shift);
        const float coef = s_next - s_cur;
        EXPECT(coef < 0.0f, "Euler coefficient negative (sigma decreasing 1->0)");
        x += coef * v;
    }
    const float closed_form = 1.25f + (fdit_qwen21_pipeline_sigma_at(N, N, shift) -
                                        fdit_qwen21_pipeline_sigma_at(0, N, shift)) * v;
    EXPECT(std::fabs(x - closed_form) < 1e-5f, "loop integration == closed-form sigma difference");
    EXPECT(std::fabs(x - (1.25f - v)) < 1e-5f, "endpoint == x_init - v for constant velocity");

    /* CFG combination algebra parity: cfg_scale == 1 must be the identity on the cond branch. */
    {
        const float vc = 0.9f, vu = -0.4f;
        const float combined_1 = vu + 1.0f * (vc - vu);
        EXPECT(std::fabs(combined_1 - vc) < 1e-6f, "cfg_scale==1 -> blend is identity");
        const float combined_25 = vu + 2.5f * (vc - vu);
        EXPECT(std::fabs(combined_25 - (-0.4f + 2.5f * 1.3f)) < 1e-6f, "CFG blend formula parity");
    }

    /* NaN hygiene utilities (rule #5): std::isnan only + uint32_t bit comparisons. */
    {
        std::vector<uint32_t> bits(4, kPoisonBits);
        bool all_nan = true;
        for (const uint32_t b : bits) {
            float f;
            std::memcpy(&f, &b, sizeof(f)); /* sizeof(float)-multiplied bit copy */
            if (!std::isnan(f)) all_nan = false;
            uint32_t rt;
            std::memcpy(&rt, &f, sizeof(rt));
            if (rt != kPoisonBits) all_nan = false; /* bit-exact round trip */
        }
        EXPECT(all_nan, "poison pattern round-trips as NaN via std::isnan + uint32_t compare");

        const float pf = poison_float();
        EXPECT(std::isnan(pf), "poison_float() IS NaN per std::isnan");

        /* Device-side poison verification helper logic: given a host vector of floats read back from a
         * device buffer, no element may be NaN and every element must lie in [0,1]. */
        std::vector<float> sample{0.0f, 0.5f, 1.0f, poison_float()};
        bool clean = true;
        for (const float s : sample) {
            if (std::isnan(s) || s < 0.0f || s > 1.0f) clean = false; /* poisoned entry fails */
        }
        EXPECT(!clean, "range/NaN gate rejects poisoned samples");
        sample[3] = 0.25f;
        clean = true;
        for (const float s : sample) {
            if (std::isnan(s) || s < 0.0f || s > 1.0f) clean = false;
        }
        EXPECT(clean, "range/NaN gate accepts finite [0,1] samples");
    }
    return true;
}

/* ------------------------------- 4. argument validation & error codes -- */

static FditQwen21PipelineConfig base_cfg() {
    FditQwen21PipelineConfig cfg{};
    fdit_qwen21_pipeline_default_config(&cfg);
    return cfg;
}

static const int32_t kFakeTokens[4] = {151644, 1000, 151644, 1001};

static bool test_arg_validation() {
    std::printf("[4] argument validation & error codes (pure host — no CUDA touched)\n");

    FditQwen21PipelinePaths paths{};
    paths.dit_path = "/nonexistent/fdit_w5b_dit.safetensors";
    paths.te_path = "/nonexistent/fdit_w5b_te.safetensors";
    paths.vae_path = "/nonexistent/fdit_w5b_vae.safetensors";
    paths.lora_path_opt = nullptr;
    paths.fun_ctrl_path_opt = nullptr;

    FditQwen21PipelineConfig cfg = base_cfg();

    /* NULL pointers first — these must short-circuit before ANY file I/O or CUDA call. */
    EXPECT(fdit_qwen21_pipeline_run_f32(nullptr, &cfg, kFakeTokens, 4, nullptr, 0, nullptr, 0, nullptr, nullptr)
               == FDIT_QWEN21_PIPE_ERR_ARG, "NULL paths -> ERR_ARG");
    EXPECT(fdit_qwen21_pipeline_run_f32(&paths, nullptr, kFakeTokens, 4, nullptr, 0, nullptr, 0, nullptr, nullptr)
               == FDIT_QWEN21_PIPE_ERR_ARG, "NULL cfg -> ERR_ARG");

    /* A dummy device-looking output pointer is never dereferenced when validation fails first; use a
     * null out buffer only where it is checked before other fields would matter — instead supply a real
     * cudaMalloc'd buffer lazily? No: keep this TU GPU-free by validating the NULL-out case too. */
    EXPECT(fdit_qwen21_pipeline_run_f32(&paths, &cfg, kFakeTokens, 4, nullptr, 0, nullptr, 0, nullptr, nullptr)
               == FDIT_QWEN21_PIPE_ERR_ARG, "NULL out_img -> ERR_ARG");

    /* Bad config fields (out buffer irrelevant — validation precedes everything). */
    struct Mutator { void (*fn)(FditQwen21PipelineConfig*); const char* what; };
    const Mutator muts[] = {
        {[](FditQwen21PipelineConfig* c) { c->width = 1000; }, "width not multiple of 16"},
        {[](FditQwen21PipelineConfig* c) { c->width = 0; }, "width <= 0"},
        {[](FditQwen21PipelineConfig* c) { c->height = -16; }, "height <= 0"},
        {[](FditQwen21PipelineConfig* c) { c->num_steps = 0; }, "num_steps < 1"},
        {[](FditQwen21PipelineConfig* c) { c->num_steps = 101; }, "num_steps > 100"},
        {[](FditQwen21PipelineConfig* c) { c->out_channels = 5; }, "out_channels not in {3,4}"},
        {[](FditQwen21PipelineConfig* c) { c->out_channels = 0; }, "out_channels == 0"},
        {[](FditQwen21PipelineConfig* c) { c->cfg_scale = 0.5f; }, "cfg_scale < 1.0"},
        {[](FditQwen21PipelineConfig* c) { c->cfg_scale = 10.5f; }, "cfg_scale > 10.0"},
        {[](FditQwen21PipelineConfig* c) { c->cfg_scale = NAN; }, "cfg_scale NaN"},
        {[](FditQwen21PipelineConfig* c) { c->shift = 0.0f; }, "shift == 0"},
        {[](FditQwen21PipelineConfig* c) { c->shift = -3.0f; }, "shift < 0"},
        {[](FditQwen21PipelineConfig* c) { c->lora_strength = 2.5f; }, "lora_strength > 2.0"},
        {[](FditQwen21PipelineConfig* c) { c->ctrl_strength = -0.1f; }, "ctrl_strength < 0.0"},
        {[](FditQwen21PipelineConfig* c) { c->use_prefix_cache = 2; }, "use_prefix_cache not in {0,1}"},
        {[](FditQwen21PipelineConfig* c) { c->is_turbo = 2; }, "is_turbo not in {0,1}"},
        {[](FditQwen21PipelineConfig* c) { c->vae_tile_size_px = 8; }, "vae_tile_size_px not multiple of 16"},
        {[](FditQwen21PipelineConfig* c) { c->reserved0 = 1; }, "reserved0 != 0"},
        {[](FditQwen21PipelineConfig* c) { c->reserved1 = -7; }, "reserved1 != 0"},
    };
    for (const Mutator& m : muts) {
        FditQwen21PipelineConfig bad = base_cfg();
        m.fn(&bad);
        EXPECT(fdit_qwen21_pipeline_run_f32(&paths, &bad, kFakeTokens, 4, nullptr, 0, nullptr, 0, nullptr, nullptr)
                   == FDIT_QWEN21_PIPE_ERR_ARG, m.what);
    }

    /* Token / ref-image argument errors. */
    EXPECT(fdit_qwen21_pipeline_run_f32(&paths, &cfg, nullptr, 4, nullptr, 0, nullptr, 0, nullptr, nullptr)
               == FDIT_QWEN21_PIPE_ERR_ARG, "NULL cond tokens -> ERR_ARG");
    EXPECT(fdit_qwen21_pipeline_run_f32(&paths, &cfg, kFakeTokens, 0, nullptr, 0, nullptr, 0, nullptr, nullptr)
               == FDIT_QWEN21_PIPE_ERR_ARG, "cond_len == 0 -> ERR_ARG");

    FditQwen21PipelineConfig cfg_guid = base_cfg();
    cfg_guid.cfg_scale = 3.5f; /* > 1.001 => uncond tokens required */
    EXPECT(fdit_qwen21_pipeline_run_f32(&paths, &cfg_guid, kFakeTokens, 4, nullptr, 0, nullptr, 0, nullptr, nullptr)
               == FDIT_QWEN21_PIPE_ERR_ARG, "cfg_scale>1.001 without uncond tokens -> ERR_ARG");

    EXPECT(fdit_qwen21_pipeline_run_f32(&paths, &cfg, kFakeTokens, 4, nullptr, 0, nullptr, 5, nullptr, nullptr)
               == FDIT_QWEN21_PIPE_ERR_ARG, "num_refs == 5 -> ERR_ARG");
    EXPECT(fdit_qwen21_pipeline_run_f32(&paths, &cfg, kFakeTokens, 4, nullptr, 0, nullptr, -1, nullptr, nullptr)
               == FDIT_QWEN21_PIPE_ERR_ARG, "num_refs == -1 -> ERR_ARG");

    /* Ref image dimension / pointer validation (needs a non-null out ptr only after these checks —
     * the pipeline validates refs before touching out_img? No: out_img is checked FIRST. Supply the
     * fake-but-never-dereferenced device-looking pointer via a real cudaMalloc only in the live suite;
     * here we validate ref errors using a NULL-safe ordering: refs are checked after out_img NULL check,
     * so pass a dummy non-null host-aligned sentinel that is NEVER dereferenced on error paths. */
    float* sentinel_out = reinterpret_cast<float*>(0xDEC0DE00); /* never dereferenced: validation fails first */
    FditQwen21PipelineRefImage bad_ref{};
    bad_ref.rgb_hwc_ptr = nullptr; bad_ref.width = 64; bad_ref.height = 64; bad_ref.is_device = 0;
    EXPECT(fdit_qwen21_pipeline_run_f32(&paths, &cfg, kFakeTokens, 4, nullptr, 0, &bad_ref, 1, sentinel_out, nullptr)
               == FDIT_QWEN21_PIPE_ERR_ARG, "NULL ref pixel ptr -> ERR_ARG");

    FditQwen21PipelineRefImage bad_dim{};
    const std::vector<float> ref_pix((size_t)64 * 64 * 3u, 0.5f); /* never read on this error path */
    bad_dim.rgb_hwc_ptr = ref_pix.data(); bad_dim.width = 100; bad_dim.height = 64; bad_dim.is_device = 0;
    EXPECT(fdit_qwen21_pipeline_run_f32(&paths, &cfg, kFakeTokens, 4, nullptr, 0, &bad_dim, 1, sentinel_out, nullptr)
               == FDIT_QWEN21_PIPE_ERR_ARG, "ref width not multiple of 16 -> ERR_ARG");

    bad_dim.width = 64; bad_dim.height = 0;
    EXPECT(fdit_qwen21_pipeline_run_f32(&paths, &cfg, kFakeTokens, 4, nullptr, 0, &bad_dim, 1, sentinel_out, nullptr)
               == FDIT_QWEN21_PIPE_ERR_ARG, "ref height <= 0 -> ERR_ARG");

    /* Missing required path strings. */
    FditQwen21PipelinePaths nopaths = paths;
    nopaths.te_path = nullptr;
    EXPECT(fdit_qwen21_pipeline_run_f32(&nopaths, &cfg, kFakeTokens, 4, nullptr, 0, nullptr, 0, sentinel_out, nullptr)
               == FDIT_QWEN21_PIPE_ERR_ARG, "NULL te_path -> ERR_ARG");

    return true;
}

/* ------------------------------------------------------- 5/6. live E2E -- */

static bool gather_checkpoint_paths(std::string& dit_path, std::string& te_path, std::string& vae_path) {
    if (const char* e = std::getenv("FDIT_Q21_PIPE_DIT")) dit_path = e;
    else dit_path = "/home/kari/ComfyUI/models/diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors";

    if (const char* e = std::getenv("FDIT_Q21_PIPE_TE")) te_path = e;
    else te_path = "/home/kari/ComfyUI/models/text_encoders/qwen3vl_8b_int8_convrot.safetensors";

    std::vector<std::string> vae_cands;
    if (const char* e = std::getenv("FDIT_Q21_VAE_CKPT")) vae_cands.push_back(e);
    vae_cands.push_back("/home/kari/ComfyUI/models/vae/texture_fix_vae_for_qwen_image_2.1_bf16.safetensors");
    vae_cands.push_back("/home/kari/models/texture_fix_vae_for_qwen_image_2.1_bf16.safetensors");
    vae_cands.push_back("/home/kari/ComfyUI/models/vae/qwen_image_2.1_vae_bf16.safetensors");
    for (const std::string& c : vae_cands) {
        if (file_exists(c.c_str())) { vae_path = c; return file_exists(dit_path.c_str()) && file_exists(te_path.c_str()); }
    }
    return false;
}

/* Verify a decoded output buffer: every element finite (std::isnan), within [0,1], population std > thresh. */
static bool verify_output_pixels(float* out_dev, int w_px, int h_px, int channels, float std_thresh, const char* tag) {
    const size_t n = (size_t)w_px * (size_t)h_px * (size_t)channels;
    std::vector<float> host(n);
    if (cudaMemcpy(host.data(), out_dev, n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::printf("  FAIL(cuda) %s: DtoH copy failed\n", tag);
        ++g_fail;
        return false;
    }
    double sum = 0.0, sum2 = 0.0;
    bool all_ok = true;
    for (size_t i = 0; i < n; ++i) {
        const float v = host[i];
        if (std::isnan(v)) { all_ok = false; break; }          /* hygiene #5: std::isnan only */
        if (!(v >= 0.0f && v <= 1.0f)) { all_ok = false; break; }
        sum += (double)v;
        sum2 += (double)v * (double)v;
    }
    if (!all_ok) {
        std::printf("  FAIL %s: non-finite or out-of-[0,1] pixel found\n", tag);
        ++g_fail;
        return false;
    }
    const double mean = sum / (double)n;
    const double var = sum2 / (double)n - mean * mean;
    const double stddev = (var > 0.0) ? std::sqrt(var) : 0.0;
    std::printf("  %s: %zu px ch=%d mean=%.4f std=%.4f\n", tag, n, channels, mean, stddev);
    if (!(stddev > (double)std_thresh)) {
        std::printf("  FAIL %s: degenerate output (std %.4f <= %.4f)\n", tag, stddev, (double)std_thresh);
        ++g_fail;
        return false;
    }
    return true;
}

static bool test_live_e2e() {
    std::printf("[5] LIVE real-checkpoint E2E (4-step 256x256 + 1-ref edit + determinism + 0 B leak)\n");

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("  [SKIP] no visible CUDA device\n");
        return true;
    }

    std::string dit_path, te_path, vae_path;
    if (!gather_checkpoint_paths(dit_path, te_path, vae_path)) {
        std::printf("  [SKIP] real checkpoints absent (dit=%s)\n", dit_path.c_str());
        return true;
    }

    /* Warm up the CUDA context once so MemGetInfo baselines are stable (hygiene rule #4). */
    {
        void* warm = nullptr;
        if (cudaMalloc(&warm, 1024u * 1024u) != cudaSuccess) return true; /* treat as SKIP */
        cudaFree(warm);
    }

    const int W = 256, H = 256, CH = 3;
    const size_t out_n = (size_t)W * H * CH;

    FditQwen21PipelinePaths paths{};
    paths.dit_path = dit_path.c_str();
    paths.te_path = te_path.c_str();
    paths.vae_path = vae_path.c_str();
    paths.lora_path_opt = nullptr;      /* folding path is covered by the W5a suite */
    paths.fun_ctrl_path_opt = nullptr;

    FditQwen21PipelineConfig cfg = base_cfg();
    cfg.width = W; cfg.height = H; cfg.num_steps = 4; cfg.out_channels = CH; cfg.is_turbo = 1;

    /* Text-only prompt token IDs shaped like the W4 live tests: two <|im_start|> anchors, strip before
     * the second one leaves the trailing text tokens as the conditioning context. */
    const int32_t cond_ids[7] = {FDIT_QWEN3VL_TE_IM_START_TOKEN_ID, 1000, 1001,
                                 FDIT_QWEN3VL_TE_IM_START_TOKEN_ID, 1002, 1003, 1004};

    float* out_dev = nullptr;
    CUDA_OK(cudaMalloc(&out_dev, out_n * sizeof(float)), "alloc output buffer"); /* sizeof(float)-multiplied */

    /* Poison the device output with canonical-NaN bits BEFORE every run (hygiene #3): a post-run NaN
     * anywhere means the pipeline left a region unwritten. */
    {
        std::vector<float> poison(out_n, poison_float());
        CUDA_OK(cudaMemcpy(out_dev, poison.data(), out_n * sizeof(float), cudaMemcpyHostToDevice), "poison output");
    }

    auto run_once = [&](uint64_t seed, std::vector<float>* out_host) -> bool {
        cfg.seed = seed;
        const auto t0 = std::chrono::steady_clock::now();
        const int32_t rc = fdit_qwen21_pipeline_run_f32(&paths, &cfg, cond_ids, 7, nullptr, 0, nullptr, 0,
                                                        out_dev, nullptr);
        const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (rc != FDIT_QWEN21_PIPE_OK) {
            std::printf("  FAIL pipeline run rc=%d (seed=%llu)\n", rc, (unsigned long long)seed);
            ++g_fail;
            return false;
        }
        std::printf("  E2E wall: %.2f ms (seed=%llu)\n", wall_ms, (unsigned long long)seed);
        if (out_host) {
            out_host->resize(out_n);
            if (cudaMemcpy(out_host->data(), out_dev, out_n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                std::printf("  FAIL(cuda) DtoH copy failed\n"); ++g_fail; return false;
            }
        }
        return verify_output_pixels(out_dev, W, H, CH, 0.02f, "text-only");
    };

    /* Warm-up run (hygiene #4): absorbs lazy first-kernel memory pools before any delta assertion. */
    if (!run_once(cfg.seed, nullptr)) { cudaFree(out_dev); return false; }

    /* Deterministic Philox/Box-Muller seed check + 0 B VRAM leak across repeated full runs: baseline is
     * captured AFTER the warm-up run has settled and been fully freed by the pipeline's RAII guard. */
    size_t vram_base = 0, vram_tot = 0;
    CUDA_OK(cudaMemGetInfo(&vram_base, &vram_tot), "baseline memgetinfo");

    std::vector<float> cyc_prev, cyc_curr;
    for (int cyc = 0; cyc < 3; ++cyc) {
        if (!run_once(cfg.seed, &cyc_curr)) { cudaFree(out_dev); return false; }

        /* Bit-identical outputs across cycles => deterministic noise from the same seed (rule #4). */
        if (cyc > 0 && cyc_prev.size() == cyc_curr.size()) {
            EXPECT(cyc_prev == cyc_curr, "same seed => bit-identical pixels across cycles");
        }
        cyc_prev.swap(cyc_curr);

        size_t f_now = 0, t_now = 0;
        CUDA_OK(cudaMemGetInfo(&f_now, &t_now), "cycle memgetinfo");
        EXPECT(static_cast<long long>(f_now) == static_cast<long long>(vram_base),
               "delta free VRAM == 0 B after full pipeline cycle (zero leak)");
    }

    /* Different seed must produce different noise => different pixels (guard against a stuck RNG). */
    {
        std::vector<float> other;
        if (!run_once(cfg.seed + 12345ull, &other)) { cudaFree(out_dev); return false; }
        EXPECT(other != cyc_prev, "different seed => different pixels");
    }

    /* ------------------------------------------- 1-ref edit run (64x64 ref image) -- */
    {
        /* 64x64 RGB host buffer in [0,1]: merged grid (2,2) => image span of length 4 in the token stream. */
        const int RW = 64, RH = 64;
        std::vector<float> rgb((size_t)RW * RH * 3u);
        for (size_t i = 0; i < (size_t)RW * RH; ++i) {
            rgb[i * 3u + 0] = static_cast<float>((i / 7) % 256) / 255.0f;
            rgb[i * 3u + 1] = static_cast<float>((i / 13) % 256) / 255.0f;
            rgb[i * 3u + 2] = static_cast<float>((i / 29) % 256) / 255.0f;
        }
        FditQwen21PipelineRefImage ref{};
        ref.rgb_hwc_ptr = rgb.data(); /* HOST pointer with is_device=0 — the pipeline stages it HtoD itself */
        ref.width = RW; ref.height = RH; ref.is_device = 0;

        const int32_t edit_ids[8] = {FDIT_QWEN3VL_TE_IM_START_TOKEN_ID, 7,
                                     FDIT_QWEN3VL_TE_IM_START_TOKEN_ID,
                                     FDIT_QWEN3VL_TE_IMAGE_TOKEN_ID, FDIT_QWEN3VL_TE_IMAGE_TOKEN_ID,
                                     FDIT_QWEN3VL_TE_IMAGE_TOKEN_ID, FDIT_QWEN3VL_TE_IMAGE_TOKEN_ID,
                                     9};

        /* Re-poison before the edit run too (hygiene #3). */
        {
            std::vector<float> poison(out_n, poison_float());
            CUDA_OK(cudaMemcpy(out_dev, poison.data(), out_n * sizeof(float), cudaMemcpyHostToDevice),
                    "poison output (edit)");
        }

        const auto t0 = std::chrono::steady_clock::now();
        const int32_t rc = fdit_qwen21_pipeline_run_f32(&paths, &cfg, edit_ids, 8, nullptr, 0, &ref, 1, out_dev, nullptr);
        const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        EXPECT(rc == FDIT_QWEN21_PIPE_OK, "1-ref edit E2E run succeeds");
        if (rc == FDIT_QWEN21_PIPE_OK) {
            std::printf("  E2E wall (1-ref edit): %.2f ms\n", wall_ms);
            EXPECT(verify_output_pixels(out_dev, W, H, CH, 0.02f, "1-ref edit"), "edit output finite/in-range/std>0.02");
        }

        /* Final zero-leak check: the settled baseline must be restored after every run above. */
        size_t f_end = 0;
        CUDA_OK(cudaMemGetInfo(&f_end, &vram_tot), "final memgetinfo");
        EXPECT(static_cast<long long>(f_end) == static_cast<long long>(vram_base),
               "free VRAM back at settled baseline after all live runs (0 B total leak)");
    }

    cudaFree(out_dev);
    return true;
}

/* ------------------------------------------- 7. FD-Q21-W5c control-input validation -- */

static FditQwen21PipelineControlInput base_ctrl() {
    FditQwen21PipelineControlInput c{};
    std::memset(&c, 0xDD, sizeof(c));           /* prove every field gets set explicitly below */
    c.inpaint_src_rgb_opt = nullptr; c.inpaint_mask_hw_opt = nullptr; c.control_rgb_opt = nullptr;
    c.is_device = 0; c.start_percent = 0.0f; c.end_percent = 0.85f;
    c.reserved[0] = 0; c.reserved[1] = 0;
    return c;
}

static bool test_w5c_ctrl_validation() {
    std::printf("[7] FD-Q21-W5c control-input validation (pure host — no CUDA touched)\n");

    FditQwen21PipelinePaths paths{};
    paths.dit_path = "/nonexistent/w5c_dit.safetensors";
    paths.te_path = "/nonexistent/w5c_te.safetensors";
    paths.vae_path = "/nonexistent/w5c_vae.safetensors";
    paths.lora_path_opt = nullptr;
    paths.fun_ctrl_path_opt = "/nonexistent/w5c_fun.safetensors"; /* validation precedes ALL file I/O */

    FditQwen21PipelineConfig cfg = base_cfg();
    float* sentinel_out = reinterpret_cast<float*>(0xDEC0DE00); /* never dereferenced on error paths */

    /* Never-read host pixel buffers: validation fails before any HtoD staging happens. */
    const std::vector<float> pix((size_t)64 * 64 * 3u, 0.5f), mask((size_t)64 * 64, 1.0f);

    FditQwen21PipelineControlInput c = base_ctrl();
    c.control_rgb_opt = pix.data();
    /* A VALID ctrl struct must clear ctrl validation and then fail on the missing checkpoint
     * files (never ERR_ARG, never OK): proves validation ordering is ctrl-struct-first. */
    {
        const int32_t rc_ok_shape = fdit_qwen21_pipeline_run_with_ctrl_f32(
            &paths, &cfg, kFakeTokens, 4, nullptr, 0, nullptr, 0, &c, sentinel_out, nullptr);
        EXPECT(rc_ok_shape != FDIT_QWEN21_PIPE_ERR_ARG && rc_ok_shape != FDIT_QWEN21_PIPE_OK,
               "valid control-only shape clears validation (fails later on missing files)");
    }
    /* Each malformed variant below must fail with ERR_ARG specifically (validation precedes I/O). */

    c.reserved[0] = 7;
    EXPECT(fdit_qwen21_pipeline_run_with_ctrl_f32(&paths, &cfg, kFakeTokens, 4, nullptr, 0, nullptr, 0,
                                                  &c, sentinel_out, nullptr)
               == FDIT_QWEN21_PIPE_ERR_ARG, "reserved[0] != 0 -> ERR_ARG");
    c.reserved[0] = 0; c.reserved[1] = -3;
    EXPECT(fdit_qwen21_pipeline_run_with_ctrl_f32(&paths, &cfg, kFakeTokens, 4, nullptr, 0, nullptr, 0,
                                                  &c, sentinel_out, nullptr)
               == FDIT_QWEN21_PIPE_ERR_ARG, "reserved[1] != 0 -> ERR_ARG");
    c.reserved[1] = 0;

    c.inpaint_src_rgb_opt = pix.data();   /* mask half missing -> pair incomplete */
    EXPECT(fdit_qwen21_pipeline_run_with_ctrl_f32(&paths, &cfg, kFakeTokens, 4, nullptr, 0, nullptr, 0,
                                                  &c, sentinel_out, nullptr)
               == FDIT_QWEN21_PIPE_ERR_ARG, "inpaint src without mask -> ERR_ARG");
    c.inpaint_src_rgb_opt = nullptr;
    c.inpaint_mask_hw_opt = mask.data();  /* src half missing -> pair incomplete */
    EXPECT(fdit_qwen21_pipeline_run_with_ctrl_f32(&paths, &cfg, kFakeTokens, 4, nullptr, 0, nullptr, 0,
                                                  &c, sentinel_out, nullptr)
               == FDIT_QWEN21_PIPE_ERR_ARG, "inpaint mask without src -> ERR_ARG");
    c.inpaint_mask_hw_opt = nullptr;

    c.start_percent = 0.9f; c.end_percent = 0.5f;
    EXPECT(fdit_qwen21_pipeline_run_with_ctrl_f32(&paths, &cfg, kFakeTokens, 4, nullptr, 0, nullptr, 0,
                                                  &c, sentinel_out, nullptr)
               == FDIT_QWEN21_PIPE_ERR_ARG, "start_percent > end_percent -> ERR_ARG");
    c.start_percent = -0.1f; c.end_percent = 0.85f;
    EXPECT(fdit_qwen21_pipeline_run_with_ctrl_f32(&paths, &cfg, kFakeTokens, 4, nullptr, 0, nullptr, 0,
                                                  &c, sentinel_out, nullptr)
               == FDIT_QWEN21_PIPE_ERR_ARG, "start_percent < 0 -> ERR_ARG");
    c.start_percent = 0.0f; c.end_percent = 1.5f;
    EXPECT(fdit_qwen21_pipeline_run_with_ctrl_f32(&paths, &cfg, kFakeTokens, 4, nullptr, 0, nullptr, 0,
                                                  &c, sentinel_out, nullptr)
               == FDIT_QWEN21_PIPE_ERR_ARG, "end_percent > 1 -> ERR_ARG");
    c.end_percent = NAN;
    EXPECT(fdit_qwen21_pipeline_run_with_ctrl_f32(&paths, &cfg, kFakeTokens, 4, nullptr, 0, nullptr, 0,
                                                  &c, sentinel_out, nullptr)
               == FDIT_QWEN21_PIPE_ERR_ARG, "NaN end_percent -> ERR_ARG");
    c.end_percent = 0.85f;

    /* No conditioning source at all (all three pointers NULL): clear the leftover control rgb
     * from the valid-shape probe above or this would sail past validation into stage-1 file I/O. */
    c.control_rgb_opt = nullptr;
    EXPECT(fdit_qwen21_pipeline_run_with_ctrl_f32(&paths, &cfg, kFakeTokens, 4, nullptr, 0, nullptr, 0,
                                                  &c, sentinel_out, nullptr)
               == FDIT_QWEN21_PIPE_ERR_ARG, "no inpaint pair and no control rgb -> ERR_ARG");

    /* ctrl_opt supplied but fun_ctrl_path_opt NULL -> ERR_ARG (nothing to inject with). */
    FditQwen21PipelinePaths nofc = paths;
    nofc.fun_ctrl_path_opt = nullptr;
    c.control_rgb_opt = pix.data();
    EXPECT(fdit_qwen21_pipeline_run_with_ctrl_f32(&nofc, &cfg, kFakeTokens, 4, nullptr, 0, nullptr, 0,
                                                  &c, sentinel_out, nullptr)
               == FDIT_QWEN21_PIPE_ERR_ARG, "ctrl_opt without fun_ctrl_path_opt -> ERR_ARG");

    /* NULL ctrl_opt == frozen W5b behavior: identical validation ordering as run_f32. The NULL
     * out_img_hwc_dev is checked FIRST in the entry point => ERR_ARG before any file/CUDA work
     * (a non-null sentinel here would sail past every guard into stage-1 TE file I/O). */
    EXPECT(fdit_qwen21_pipeline_run_with_ctrl_f32(&paths, &cfg, kFakeTokens, 4, nullptr, 0,
                                                  nullptr, 0, nullptr,
                                                  nullptr, nullptr)
               == FDIT_QWEN21_PIPE_ERR_ARG, "NULL ctrl_opt + NULL out -> ERR_ARG (run_f32 parity)");

    static_assert(sizeof(FditQwen21PipelineControlInput) == 48,
                  "FditQwen21PipelineControlInput must be exactly 48 bytes");
    return true;
}

/* ------------------------------------------- 8. FD-Q21-W5c DiT hook parity + count -- */

static int g_w5c_hook_calls = 0;
static int g_w5c_hook_last_idx = -999;
static bool g_w5c_hook_ok = true;

/* Probe hook: records invocation order/args and samples each device buffer (DtoH with
 * sizeof-multiplied counts) verifying finiteness via std::isnan (hygiene rule #5). */
static int32_t w5c_probe_hook(void* /*user_ctx*/, int32_t base_block_idx, float sigma,
                              const float* x_pristine_dev, const float* mod_rows_dev,
                              const float* pe_rope_dev, int32_t total_len, int32_t prefix_len,
                              float* x_inout_dev, cudaStream_t stream) {
    (void)stream;
    ++g_w5c_hook_calls;
    if (base_block_idx != (g_w5c_hook_calls - 1) * 2) g_w5c_hook_ok = false;   /* expect 0,2,...,30 */
    if (!(total_len > 0 && prefix_len >= 0 && prefix_len <= total_len)) g_w5c_hook_ok = false;
    if (!x_pristine_dev || !mod_rows_dev || !pe_rope_dev || !x_inout_dev) { g_w5c_hook_ok = false; return -1; }
    if (std::isnan(sigma)) g_w5c_hook_ok = false;
    float s[4];
    const float* bufs[3] = {x_pristine_dev, mod_rows_dev, pe_rope_dev};
    for (int b = 0; b < 3; ++b) {
        if (cudaMemcpy(s, bufs[b], 4 * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            g_w5c_hook_ok = false; return -2;
        }
        for (int i = 0; i < 4; ++i) if (std::isnan(s[i])) g_w5c_hook_ok = false;
    }
    g_w5c_hook_last_idx = base_block_idx;
    return 0;
}

static bool test_w5c_dit_hook() {
    std::printf("[8] FD-Q21-W5c DiT null-hook parity + 16-even-block callback contract\n");

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("  [SKIP] no visible CUDA device\n");
        return true;
    }
    const char* e = std::getenv("FDIT_QWEN21_TURBO_CKPT");
    const std::string ckpt = (e && e[0]) ? std::string(e)
        : std::string("/home/kari/ComfyUI/models/diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors");
    if (!file_exists(ckpt.c_str())) {
        std::printf("  [SKIP] turbo checkpoint absent (%s)\n", ckpt.c_str());
        return true;
    }

    FditQwen21Dit* ctx = nullptr;
    if (fdit_qwen21_dit_load(ckpt.c_str(), nullptr, &ctx) != FDIT_QWEN21_OK || !ctx) {
        std::printf("  [SKIP] turbo checkpoint failed to load\n");
        return true;
    }

    /* Tiny geometry: txt_len=8 + target 4x4 latent -> total_len = 24, prefix_len = 8. */
    const int TXT = 8, HL = 4, WL = 4;
    const long hw = (long)HL * WL;
    std::vector<float> txt((size_t)TXT * 4096u), lat((size_t)64u * hw);
    for (size_t i = 0; i < txt.size(); ++i) txt[i] = ((float)(i % 97) / 97.0f) - 0.5f;
    for (size_t i = 0; i < lat.size(); ++i) lat[i] = ((float)(i % 61) / 61.0f) - 0.5f;

    float *txt_dev = nullptr, *lat_dev = nullptr, *outA = nullptr, *outB = nullptr, *outC = nullptr;
    const size_t out_bytes = (size_t)64u * hw * sizeof(float);
    bool ok = true;
    do {
        if (cudaMalloc(&txt_dev, txt.size() * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&lat_dev, lat.size() * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&outA, out_bytes) != cudaSuccess ||
            cudaMalloc(&outB, out_bytes) != cudaSuccess ||
            cudaMalloc(&outC, out_bytes) != cudaSuccess) { std::printf("  FAIL(cuda) hook-test alloc\n"); ++g_fail; break; }
        if (cudaMemcpy(txt_dev, txt.data(), txt.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(lat_dev, lat.data(), lat.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            std::printf("  FAIL(cuda) hook-test HtoD\n"); ++g_fail; break;
        }
        /* Hygiene #3: poison all three velocity outputs before every run. */
        std::vector<float> poison(out_bytes / sizeof(float), poison_float());
        for (float* p : {outA, outB, outC}) {
            if (cudaMemcpy(p, poison.data(), out_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                std::printf("  FAIL(cuda) hook-test poison\n"); ++g_fail; break;
            }
        }

        FditQwen21StepInput in{};
        memset(&in, 0, sizeof(in));
        in.x_64chw_dev = lat_dev; in.h_lat = HL; in.w_lat = WL; in.sigma = 0.5f;
        in.txt_bf16_or_f32_dev = txt_dev; in.txt_len = TXT; in.txt_is_bf16 = 0;
        in.reset_prefix_cache = 1; in.use_prefix_cache = 0;   /* force the full pass on every run */

        const int32_t rcA = fdit_qwen21_dit_forward_step_f32(ctx, &in, outA, nullptr);
        const int32_t rcB = fdit_qwen21_dit_forward_step_with_hook_f32(ctx, &in, nullptr, nullptr, outB, nullptr);
        EXPECT(rcA == FDIT_QWEN21_OK && rcB == FDIT_QWEN21_OK, "both forward entry points succeed");

        /* Null-hook parity: max |diff| must be EXACTLY 0.0f (bit-identical forwards). */
        std::vector<float> hA(out_bytes / sizeof(float)), hB(out_bytes / sizeof(float));
        cudaMemcpy(hA.data(), outA, out_bytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(hB.data(), outB, out_bytes, cudaMemcpyDeviceToHost);
        double maxdiff = 0.0;
        for (size_t i = 0; i < hA.size(); ++i) {
            if (std::isnan(hA[i]) || std::isnan(hB[i])) { maxdiff = 1e9; break; }
            maxdiff = std::max(maxdiff, (double)std::fabs(hA[i] - hB[i]));
        }
        EXPECT(maxdiff == 0.0, "null-hook forward is bit-identical to fdit_qwen21_dit_forward_step_f32");

        /* Hooked pass: exactly the 16 even blocks {0,2,...,30} in order. */
        g_w5c_hook_calls = 0; g_w5c_hook_last_idx = -999; g_w5c_hook_ok = true;
        const int32_t rcC = fdit_qwen21_dit_forward_step_with_hook_f32(ctx, &in, w5c_probe_hook,
                                                                       nullptr, outC, nullptr);
        EXPECT(rcC == FDIT_QWEN21_OK, "hooked forward succeeds");
        EXPECT(g_w5c_hook_calls == 16, "hook invoked exactly 16 times (even blocks only)");
        EXPECT(g_w5c_hook_last_idx == 30, "last hook invocation is base block 30");
        EXPECT(g_w5c_hook_ok, "hook args valid + x_pristine/mod_rows/pe_rope finite at every call");

        std::vector<float> hC(out_bytes / sizeof(float));
        cudaMemcpy(hC.data(), outC, out_bytes, cudaMemcpyDeviceToHost);
        bool fin = true;
        for (const float v : hC) if (std::isnan(v)) { fin = false; break; }
        EXPECT(fin, "hooked velocity output all finite (std::isnan check)");
    } while (false);

    cudaFree(txt_dev); cudaFree(lat_dev); cudaFree(outA); cudaFree(outB); cudaFree(outC);
    fdit_qwen21_dit_free(ctx);
    return ok;
}

/* ------------------------------------------- 9. FD-Q21-W5c live FunControlNet E2E -- */

static double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) m = std::max(m, (double)std::fabs(a[i] - b[i]));
    return m;
}

static bool test_w5c_live_e2e() {
    std::printf("[9] LIVE FD-Q21-W5c FunControlNet E2E (strength gating + distinctness + 0 B leak)\n");

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("  [SKIP] no visible CUDA device\n");
        return true;
    }
    std::string dit_path, te_path, vae_path;
    if (!gather_checkpoint_paths(dit_path, te_path, vae_path)) {
        std::printf("  [SKIP] real checkpoints absent\n");
        return true;
    }
    const char* fe = std::getenv("FDIT_Q21_FUN_CTRL_CKPT");
    const std::string fcpt = (fe && fe[0]) ? std::string(fe)
        : std::string("/home/kari/ComfyUI/models/model_patches/qwen_image_2.1_fun_controlnet_union_int8_convrot.safetensors");
    if (!file_exists(fcpt.c_str())) {
        std::printf("  [SKIP] FunControlNet checkpoint absent (%s)\n", fcpt.c_str());
        return true;
    }

    /* Warm up the CUDA context once so MemGetInfo baselines are stable (hygiene rule #4). */
    { void* warm = nullptr; if (cudaMalloc(&warm, 1u << 20) != cudaSuccess) return true; cudaFree(warm); }

    const int W = 256, H = 256, CH = 3;
    const size_t out_n = (size_t)W * H * CH;

    FditQwen21PipelinePaths paths{};
    paths.dit_path = dit_path.c_str(); paths.te_path = te_path.c_str(); paths.vae_path = vae_path.c_str();
    paths.lora_path_opt = nullptr;
    paths.fun_ctrl_path_opt = fcpt.c_str();

    FditQwen21PipelineConfig cfg = base_cfg();
    cfg.width = W; cfg.height = H; cfg.num_steps = 4; cfg.out_channels = CH; cfg.is_turbo = 1;

    const int32_t cond_ids[7] = {FDIT_QWEN3VL_TE_IM_START_TOKEN_ID, 1000, 1001,
                                 FDIT_QWEN3VL_TE_IM_START_TOKEN_ID, 1002, 1003, 1004};

    float* out_dev = nullptr;
    CUDA_OK(cudaMalloc(&out_dev, out_n * sizeof(float)), "alloc ctrl-test output buffer");

    auto run_into_host = [&](const FditQwen21PipelineControlInput* c, float strength,
                             std::vector<float>* host_out) -> bool {
        cfg.ctrl_strength = strength;
        std::vector<float> poison(out_n, poison_float());   /* hygiene #3: re-poison before every run */
        CUDA_OK(cudaMemcpy(out_dev, poison.data(), out_n * sizeof(float), cudaMemcpyHostToDevice), "poison");
        const int32_t rc = fdit_qwen21_pipeline_run_with_ctrl_f32(&paths, &cfg, cond_ids, 7,
                                                                  nullptr, 0, nullptr, 0,
                                                                  c, out_dev, nullptr);
        if (rc != FDIT_QWEN21_PIPE_OK) {
            std::printf("  FAIL run_with_ctrl rc=%d (strength=%.2f)\n", rc, strength);
            ++g_fail; return false;
        }
        host_out->resize(out_n);
        if (cudaMemcpy(host_out->data(), out_dev, out_n * sizeof(float), cudaMemcpyDeviceToHost)
            != cudaSuccess) { std::printf("  FAIL(cuda) DtoH\n"); ++g_fail; return false; }
        return verify_output_pixels(out_dev, W, H, CH, 0.02f, "w5c-ctrl");
    };

    /* Baseline: no control conditioning at all (fun_ctrl path present but ctrl_opt == NULL). */
    std::vector<float> base_px;
    if (!run_into_host(nullptr, cfg.ctrl_strength, &base_px)) { cudaFree(out_dev); return false; }

    /* Warm-up for the delta assertions (hygiene rule #4): one full ctrl cycle before baseline. */
    const size_t pix_n = (size_t)W * H;
    std::vector<float> src_rgb(pix_n * 3u), mask_hw(pix_n);
    for (size_t i = 0; i < pix_n; ++i) {
        src_rgb[i * 3u + 0] = static_cast<float>((i / 7) % 256) / 255.0f;
        src_rgb[i * 3u + 1] = static_cast<float>((i / 13) % 256) / 255.0f;
        src_rgb[i * 3u + 2] = static_cast<float>((i / 29) % 256) / 255.0f;
        mask_hw[i] = ((i / W) < (H / 2)) ? 1.0f : 0.0f;   /* top half regenerates */
    }
    FditQwen21PipelineControlInput c{};
    c.inpaint_src_rgb_opt = src_rgb.data();   /* HOST pointers, is_device=0: pipeline stages HtoD */
    c.inpaint_mask_hw_opt = mask_hw.data();
    c.control_rgb_opt = nullptr;
    c.is_device = 0; c.start_percent = 0.0f; c.end_percent = 0.85f;
    c.reserved[0] = 0; c.reserved[1] = 0;

    std::vector<float> warm_px;
    if (!run_into_host(&c, 1.0f, &warm_px)) { cudaFree(out_dev); return false; }

    size_t vram_base = 0, vram_tot = 0;
    CUDA_OK(cudaMemGetInfo(&vram_base, &vram_tot), "baseline memgetinfo");
    EXPECT(vram_tot >= (12ull << 30), "device VRAM budget >= 12 GiB (pipeline stages keep peak below it)");

    /* strength == 0 must match the no-ctrl baseline closely (injection scale is exactly zero). */
    std::vector<float> zero_px;
    if (!run_into_host(&c, 0.0f, &zero_px)) { cudaFree(out_dev); return false; }
    const double d_zero = max_abs_diff(base_px, zero_px);
    std::printf("  strength=0 vs no-ctrl max diff: %.6f\n", d_zero);
    EXPECT(d_zero < 0.02, "ctrl_strength=0 matches no-ctrl output closely");

    size_t f_now = 0, t_now = 0;
    CUDA_OK(cudaMemGetInfo(&f_now, &t_now), "post-zero-strength memgetinfo");
    EXPECT(static_cast<long long>(f_now) == static_cast<long long>(vram_base),
           "delta free VRAM == 0 B after strength=0 cycle (zero leak)");

    /* strength == 1 with inpaint src+mask: finite, in-range AND distinct from the baseline. */
    std::vector<float> full_px;
    if (!run_into_host(&c, 1.0f, &full_px)) { cudaFree(out_dev); return false; }
    const double d_full = max_abs_diff(base_px, full_px);
    std::printf("  strength=1 vs no-ctrl max diff: %.6f\n", d_full);
    EXPECT(d_full > 1e-3, "ctrl_strength=1 with inpaint produces a distinct output (max_diff > 1e-3)");

    CUDA_OK(cudaMemGetInfo(&f_now, &t_now), "post-full-strength memgetinfo");
    EXPECT(static_cast<long long>(f_now) == static_cast<long long>(vram_base),
           "delta free VRAM == 0 B after strength=1 cycle (zero leak)");

    cudaFree(out_dev);
    return true;
}

/* ------------------------------- 10. FD-Q21-W7 zero-reload batch choreography -- */

/* Host-side analog of verify_output_pixels: every element finite via std::isnan (hygiene #5),
 * within [0,1], population std > thresh. No device memory touched here at all. */
static bool verify_host_pixels(const std::vector<float>& v, int w_px, int h_px, int channels,
                               float std_thresh, const char* tag) {
    const size_t n = (size_t)w_px * (size_t)h_px * (size_t)channels;
    if (v.size() != n) {
        std::printf("  FAIL %s: host buffer size %zu != expected %zu\n", tag, v.size(), n);
        ++g_fail;
        return false;
    }
    double sum = 0.0, sum2 = 0.0;
    bool all_ok = true;
    for (size_t i = 0; i < n; ++i) {
        const float x = v[i];
        if (std::isnan(x)) { all_ok = false; break; }          /* hygiene #5: std::isnan only */
        if (!(x >= 0.0f && x <= 1.0f)) { all_ok = false; break; }
        sum += (double)x;
        sum2 += (double)x * (double)x;
    }
    if (!all_ok) {
        std::printf("  FAIL %s: non-finite or out-of-[0,1] pixel found\n", tag);
        ++g_fail;
        return false;
    }
    const double mean = sum / (double)n;
    const double var = sum2 / (double)n - mean * mean;
    const double stddev = (var > 0.0) ? std::sqrt(var) : 0.0;
    std::printf("  %s: %zu px ch=%d mean=%.4f std=%.4f\n", tag, n, channels, mean, stddev);
    if (!(stddev > (double)std_thresh)) {
        std::printf("  FAIL %s: degenerate output (std %.4f <= %.4f)\n", tag, stddev, (double)std_thresh);
        ++g_fail;
        return false;
    }
    return true;
}

static bool test_w7_batch() {
    std::printf("[10] FD-Q21-W7 Zero-Reload 4-Stage Batch Choreography\n");

    /* ABI layout probe (the compile-time static_asserts live in the public header). */
    EXPECT(sizeof(FditQwen21BatchItem) == 80u, "FditQwen21BatchItem must be exactly 80 bytes");

    /* ---------- Part A: upfront validation errors (pure host — no CUDA touched) ----------
     * All paths point at NONEXISTENT files: any implementation that touched file I/O before
     * validating would surface ERR_IO/-2 instead of ERR_ARG/-1, proving strict upfront checks. */
    FditQwen21PipelinePaths paths{};
    paths.dit_path = "/nonexistent/fdil_w7_dit.safetensors";
    paths.te_path = "/nonexistent/fdil_w7_te.safetensors";
    paths.vae_path = "/nonexistent/fdil_w7_vae.safetensors";
    paths.lora_path_opt = nullptr;
    paths.fun_ctrl_path_opt = nullptr;

    FditQwen21PipelineConfig cfg_a = base_cfg();
    cfg_a.width = 256; cfg_a.height = 256; cfg_a.num_steps = 4; cfg_a.out_channels = 3; cfg_a.is_turbo = 1;

    float dummy_out[64];   /* never dereferenced: every case below is rejected BEFORE any load */

    auto reset_item = [&](FditQwen21BatchItem& it) {
        std::memset(&it, 0, sizeof(it));
        it.cfg = &cfg_a;
        it.cond_token_ids = kFakeTokens;
        it.cond_len = 4;
        it.uncond_token_ids_opt = nullptr; it.uncond_len = 0;
        it.ref_images_opt = nullptr; it.num_refs = 0;
        it.ctrl_opt = nullptr;
        it.out_img_hwc_ptr = dummy_out;
        it.out_is_device = 0;
        it.reserved0 = 0;
    };

    {
        std::vector<FditQwen21BatchItem> items(1);
        reset_item(items[0]);
        EXPECT(fdit_qwen21_pipeline_run_batch_f32(nullptr, items.data(), 1, nullptr)
                   == FDIT_QWEN21_PIPE_ERR_ARG, "NULL paths -> ERR_ARG");
        EXPECT(fdit_qwen21_pipeline_run_batch_f32(&paths, nullptr, 1, nullptr)
                   == FDIT_QWEN21_PIPE_ERR_ARG, "NULL items -> ERR_ARG");
        EXPECT(fdit_qwen21_pipeline_run_batch_f32(&paths, items.data(), 0, nullptr)
                   == FDIT_QWEN21_PIPE_ERR_ARG, "num_items=0 -> ERR_ARG");
    }

    {
        /* num_items=65 with 65 individually valid items => the range gate fires first. */
        std::vector<FditQwen21BatchItem> many(65);
        for (auto& it : many) reset_item(it);
        EXPECT(fdit_qwen21_pipeline_run_batch_f32(&paths, many.data(), 65, nullptr)
                   == FDIT_QWEN21_PIPE_ERR_ARG, "num_items=65 -> ERR_ARG");
    }

    {
        std::vector<FditQwen21BatchItem> items(1);
        FditQwen21BatchItem& it = items[0];

        reset_item(it); it.reserved0 = 7;
        EXPECT(fdit_qwen21_pipeline_run_batch_f32(&paths, items.data(), 1, nullptr)
                   == FDIT_QWEN21_PIPE_ERR_ARG, "reserved0!=0 -> ERR_ARG");

        reset_item(it); it.out_is_device = 2;
        EXPECT(fdit_qwen21_pipeline_run_batch_f32(&paths, items.data(), 1, nullptr)
                   == FDIT_QWEN21_PIPE_ERR_ARG, "out_is_device=2 -> ERR_ARG");

        reset_item(it); it.out_img_hwc_ptr = nullptr;
        EXPECT(fdit_qwen21_pipeline_run_batch_f32(&paths, items.data(), 1, nullptr)
                   == FDIT_QWEN21_PIPE_ERR_ARG, "NULL out_img_hwc_ptr -> ERR_ARG");

        reset_item(it); it.cfg = nullptr;
        EXPECT(fdit_qwen21_pipeline_run_batch_f32(&paths, items.data(), 1, nullptr)
                   == FDIT_QWEN21_PIPE_ERR_ARG, "NULL cfg -> ERR_ARG");

        reset_item(it); it.cond_token_ids = nullptr;
        EXPECT(fdit_qwen21_pipeline_run_batch_f32(&paths, items.data(), 1, nullptr)
                   == FDIT_QWEN21_PIPE_ERR_ARG, "NULL cond_token_ids -> ERR_ARG");

        reset_item(it); it.cond_len = 0;
        EXPECT(fdit_qwen21_pipeline_run_batch_f32(&paths, items.data(), 1, nullptr)
                   == FDIT_QWEN21_PIPE_ERR_ARG, "cond_len=0 -> ERR_ARG");

        reset_item(it); it.num_refs = 5;
        EXPECT(fdit_qwen21_pipeline_run_batch_f32(&paths, items.data(), 1, nullptr)
                   == FDIT_QWEN21_PIPE_ERR_ARG, "num_refs=5 -> ERR_ARG");

        reset_item(it);
        FditQwen21PipelineConfig badw = cfg_a; badw.width = 17;   /* not a multiple of 16 */
        it.cfg = &badw;
        EXPECT(fdit_qwen21_pipeline_run_batch_f32(&paths, items.data(), 1, nullptr)
                   == FDIT_QWEN21_PIPE_ERR_ARG, "invalid cfg dims -> ERR_ARG");

        reset_item(it);
        FditQwen21PipelineConfig c2 = cfg_a; c2.cfg_scale = 3.0f; /* CFG needs an uncond list */
        it.cfg = &c2;
        EXPECT(fdit_qwen21_pipeline_run_batch_f32(&paths, items.data(), 1, nullptr)
                   == FDIT_QWEN21_PIPE_ERR_ARG, "cfg_scale>1 without uncond tokens -> ERR_ARG");
    }

    {
        /* Second item carries a bad cfg: the WHOLE batch must be rejected before ANY load — with
         * nonexistent paths that proves strict upfront validation (ERR_ARG/-1, never ERR_IO/-2). */
        std::vector<FditQwen21BatchItem> two(2);
        reset_item(two[0]);
        reset_item(two[1]);
        FditQwen21PipelineConfig bad = cfg_a; bad.num_steps = 0;
        two[1].cfg = &bad;
        EXPECT(fdit_qwen21_pipeline_run_batch_f32(&paths, two.data(), 2, nullptr)
                   == FDIT_QWEN21_PIPE_ERR_ARG,
               "second-item bad cfg rejected before any load (ERR_ARG not ERR_IO)");
    }

    /* ---------- Part B: live RTX 5060 Ti batch parity / speedup / zero-leak ---------- */
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("  [SKIP] no visible CUDA device\n");
        return true;
    }
    std::string dit_path, te_path, vae_path;
    if (!gather_checkpoint_paths(dit_path, te_path, vae_path)) {
        std::printf("  [SKIP] real checkpoints absent (dit=%s)\n", dit_path.c_str());
        return true;
    }

    /* Warm up the CUDA context once so MemGetInfo baselines are stable (hygiene rule #4). */
    {
        void* warm = nullptr;
        if (cudaMalloc(&warm, 1024u * 1024u) != cudaSuccess) return true; /* treat as SKIP */
        cudaFree(warm);
    }

    const int W = 256, H = 256, CH = 3;
    const size_t out_n = (size_t)W * H * CH;

    FditQwen21PipelinePaths rpaths{};
    rpaths.dit_path = dit_path.c_str();
    rpaths.te_path = te_path.c_str();
    rpaths.vae_path = vae_path.c_str();
    rpaths.lora_path_opt = nullptr;      /* folding path is covered by the W5a suite */
    rpaths.fun_ctrl_path_opt = nullptr;

    FditQwen21PipelineConfig cfg = base_cfg();
    cfg.width = W; cfg.height = H; cfg.num_steps = 4; cfg.out_channels = CH; cfg.is_turbo = 1;

    /* Same token shapes as section [5]: text-only prompt + 64x64-ref edit prompt (merged grid 2x2
     * => image span of length 4). The ref image is a HOST buffer with is_device=0 — the pipeline
     * stages it HtoD itself (this TU never hands host memory to a kernel). */
    const int32_t cond_ids[7] = {FDIT_QWEN3VL_TE_IM_START_TOKEN_ID, 1000, 1001,
                                 FDIT_QWEN3VL_TE_IM_START_TOKEN_ID, 1002, 1003, 1004};
    const int RW = 64, RH = 64;
    std::vector<float> rgb((size_t)RW * RH * 3u);
    for (size_t i = 0; i < (size_t)RW * RH; ++i) {
        rgb[i * 3u + 0] = static_cast<float>((i / 7) % 256) / 255.0f;
        rgb[i * 3u + 1] = static_cast<float>((i / 13) % 256) / 255.0f;
        rgb[i * 3u + 2] = static_cast<float>((i / 29) % 256) / 255.0f;
    }
    FditQwen21PipelineRefImage ref{};
    ref.rgb_hwc_ptr = rgb.data();
    ref.width = RW; ref.height = RH; ref.is_device = 0;
    const int32_t edit_ids[8] = {FDIT_QWEN3VL_TE_IM_START_TOKEN_ID, 7,
                                 FDIT_QWEN3VL_TE_IM_START_TOKEN_ID,
                                 FDIT_QWEN3VL_TE_IMAGE_TOKEN_ID, FDIT_QWEN3VL_TE_IMAGE_TOKEN_ID,
                                 FDIT_QWEN3VL_TE_IMAGE_TOKEN_ID, FDIT_QWEN3VL_TE_IMAGE_TOKEN_ID,
                                 9};

    float* out_dev = nullptr;
    CUDA_OK(cudaMalloc(&out_dev, out_n * sizeof(float)), "alloc standalone output buffer"); /* sizeof-multiplied */

    auto poison_out_dev = [&](float* dev_buf) -> bool {
        std::vector<float> poison(out_n, poison_float());   /* canonical-NaN bits (hygiene #3) */
        CUDA_OK(cudaMemcpy(dev_buf, poison.data(), out_n * sizeof(float), cudaMemcpyHostToDevice), "poison output");
        return true;
    };

    double single_wall_ms[4] = {0.0, 0.0, 0.0, 0.0};
    std::vector<float> refA, refB, refC, refD;   /* standalone ground truths: seed 42 / 43+ref / 44 / 45+CFG */

    auto standalone_run = [&](int idx, uint64_t seed, bool with_ref, double& wall_ms) -> bool {
        FditQwen21PipelineConfig c = cfg;
        c.seed = seed;
        poison_out_dev(out_dev);
        const auto t0 = std::chrono::steady_clock::now();
        const int32_t rc = fdit_qwen21_pipeline_run_f32(&rpaths, &c,
                                                        with_ref ? edit_ids : cond_ids,
                                                        with_ref ? 8 : 7,
                                                        nullptr, 0,
                                                        with_ref ? &ref : nullptr, with_ref ? 1 : 0,
                                                        out_dev, nullptr);
        wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (rc != FDIT_QWEN21_PIPE_OK) {
            std::printf("  FAIL standalone run rc=%d (seed=%llu)\n", rc, (unsigned long long)seed);
            ++g_fail;
            return false;
        }
        std::vector<float>* dst = (idx == 0) ? &refA : ((idx == 1) ? &refB : &refC);
        dst->resize(out_n);
        if (cudaMemcpy(dst->data(), out_dev, out_n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::printf("  FAIL(cuda) DtoH copy failed\n"); ++g_fail; return false;
        }
        const char* tag = (idx == 0) ? "standalone seed42" : ((idx == 1) ? "standalone seed43+ref" : "standalone seed44");
        return verify_host_pixels(*dst, W, H, CH, 0.02f, tag);
    };

    if (!standalone_run(0, 42ull, false, single_wall_ms[0])) { cudaFree(out_dev); return false; }
    if (!standalone_run(1, 43ull, true, single_wall_ms[1])) { cudaFree(out_dev); return false; }
    if (!standalone_run(2, 44ull, false, single_wall_ms[2])) { cudaFree(out_dev); return false; }

    /* Standalone CFG ground truth (item D): cfg_scale=2.0 => BOTH cond and uncond forward branches
     * per step. Used to prove the batch CFG path is BIT-EXACT vs the standalone run. */
    FditQwen21PipelineConfig cD = cfg;
    cD.seed = 45ull;
    cD.cfg_scale = 2.0f;
    {
        poison_out_dev(out_dev);
        const auto t0 = std::chrono::steady_clock::now();
        const int32_t rc = fdit_qwen21_pipeline_run_f32(&rpaths, &cD,
                                                        cond_ids, 7,
                                                        kFakeTokens, 4,
                                                        nullptr, 0,
                                                        out_dev, nullptr);
        single_wall_ms[3] =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        EXPECT(rc == FDIT_QWEN21_PIPE_OK, "standalone CFG (cfg_scale=2.0) run succeeds");
        if (rc == FDIT_QWEN21_PIPE_OK) {
            refD.resize(out_n);
            CUDA_OK(cudaMemcpy(refD.data(), out_dev, out_n * sizeof(float), cudaMemcpyDeviceToHost),
                    "DtoH standalone CFG");
            EXPECT(verify_host_pixels(refD, W, H, CH, 0.02f, "standalone seed45 CFG"), "CFG pixels valid");
        }
    }

    /* Four distinct items in ONE batch call: seed=42 text-only (device output), seed=43 + ref image
     * (device output), seed=44 text-only with a HOST output buffer (out_is_device=0), and seed=45
     * with cfg_scale=2.0 (live CFG: both forward branches per step) into a second host buffer. */
    FditQwen21PipelineConfig c0 = cfg, c1 = cfg, c2 = cfg;
    c0.seed = 42ull; c1.seed = 43ull; c2.seed = 44ull;

    float* dev_out0 = nullptr;
    float* dev_out1 = nullptr;
    CUDA_OK(cudaMalloc(&dev_out0, out_n * sizeof(float)), "alloc batch dev output 0");
    CUDA_OK(cudaMalloc(&dev_out1, out_n * sizeof(float)), "alloc batch dev output 1");
    std::vector<float> host_out2(out_n);   /* item 2 host destination (out_is_device=0) */
    std::vector<float> host_out3(out_n);   /* item 3 (CFG) host destination (out_is_device=0) */

    FditQwen21BatchItem bits[4];
    std::memset(bits, 0, sizeof(bits));
    bits[0].cfg = &c0; bits[0].cond_token_ids = cond_ids; bits[0].cond_len = 7;
    bits[0].out_img_hwc_ptr = dev_out0; bits[0].out_is_device = 1; bits[0].reserved0 = 0;
    bits[1].cfg = &c1; bits[1].cond_token_ids = edit_ids; bits[1].cond_len = 8;
    bits[1].ref_images_opt = &ref; bits[1].num_refs = 1;
    bits[1].out_img_hwc_ptr = dev_out1; bits[1].out_is_device = 1; bits[1].reserved0 = 0;
    bits[2].cfg = &c2; bits[2].cond_token_ids = cond_ids; bits[2].cond_len = 7;
    bits[2].out_img_hwc_ptr = host_out2.data(); bits[2].out_is_device = 0; bits[2].reserved0 = 0;
    bits[3].cfg = &cD; bits[3].cond_token_ids = cond_ids; bits[3].cond_len = 7;
    bits[3].uncond_token_ids_opt = kFakeTokens; bits[3].uncond_len = 4;
    bits[3].out_img_hwc_ptr = host_out3.data(); bits[3].out_is_device = 0; bits[3].reserved0 = 0;

    /* Poison BOTH device outputs before the batch run (hygiene #3): any post-run NaN means the
     * pipeline left a region unwritten. The host buffer needs no poisoning (full D2H overwrite). */
    poison_out_dev(dev_out0);
    poison_out_dev(dev_out1);

    const auto tb0 = std::chrono::steady_clock::now();
    const int32_t brc = fdit_qwen21_pipeline_run_batch_f32(&rpaths, bits, 4, nullptr);
    const double batch_wall_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - tb0).count();
    EXPECT(brc == FDIT_QWEN21_PIPE_OK, "4-item zero-reload batch run succeeds");
    if (brc != FDIT_QWEN21_PIPE_OK) {
        cudaFree(out_dev); cudaFree(dev_out0); cudaFree(dev_out1);
        return false;
    }

    std::vector<float> batchA(out_n), batchB(out_n);
    CUDA_OK(cudaMemcpy(batchA.data(), dev_out0, out_n * sizeof(float), cudaMemcpyDeviceToHost), "DtoH batch item0");
    CUDA_OK(cudaMemcpy(batchB.data(), dev_out1, out_n * sizeof(float), cudaMemcpyDeviceToHost), "DtoH batch item1");

    /* Parity: every batch item must match its standalone run (bit-identical or <= 1e-6). */
    const double dA = max_abs_diff(batchA, refA);
    const double dB = max_abs_diff(batchB, refB);
    const double dC = max_abs_diff(host_out2, refC);
    const double dD = max_abs_diff(host_out3, refD);
    std::printf("  parity max|diff|: item0=%.9g%s item1=%.9g%s item2=%.9g%s item3(CFG)=%.9g%s\n",
                dA, dA == 0.0 ? " (bit-identical)" : "", dB, dB == 0.0 ? " (bit-identical)" : "",
                dC, dC == 0.0 ? " (bit-identical)" : "", dD, dD == 0.0 ? " (BIT-EXACT)" : "");
    EXPECT(dA <= 1e-6f, "batch item0 == standalone seed=42 (max_diff <= 1e-6)");
    EXPECT(dB <= 1e-6f, "batch item1 == standalone seed=43+ref (max_diff <= 1e-6)");
    EXPECT(dC <= 1e-6f, "batch item2 == standalone seed=44 (max_diff <= 1e-6)");
    EXPECT(dD == 0.0, "batch CFG item3 == standalone seed=45 cfg_scale=2.0 BIT-EXACT (max_diff == 0)");

    /* All three outputs finite in [0,1] and non-degenerate; host-buffer item works cleanly. */
    EXPECT(verify_host_pixels(batchA, W, H, CH, 0.02f, "batch item0 (dev-out)"), "item0 pixels valid");
    EXPECT(verify_host_pixels(batchB, W, H, CH, 0.02f, "batch item1 (dev-out +ref)"), "item1 pixels valid");
    EXPECT(verify_host_pixels(host_out2, W, H, CH, 0.02f, "batch item2 (host-out)"), "item2 pixels valid");
    EXPECT(verify_host_pixels(host_out3, W, H, CH, 0.02f, "batch item3 (host-out CFG)"), "item3 pixels valid");

    /* Distinct seeds => distinct outputs (guard against a stuck/aliased RNG or output buffer). */
    EXPECT(!(batchA == host_out2), "item0 (seed42) != item2 (seed44)");

    /* Speedup report: exact total batch wall seconds vs the sum of the four standalone walls. */
    const double single_total_s =
        (single_wall_ms[0] + single_wall_ms[1] + single_wall_ms[2] + single_wall_ms[3]) / 1000.0;
    std::printf("  [10] batch wall %.3f s vs sum-of-singles %.3f s (reload savings x%.2f)\n",
                batch_wall_s, single_total_s,
                batch_wall_s > 0.0 ? single_total_s / batch_wall_s : 0.0);

    /* Zero VRAM leak across 3 repeated full-batch cycles AFTER the warm-up run settled
     * (hygiene rule #4), with bit-identical outputs per cycle doubling as the determinism check. */
    size_t vram_base = 0, vram_tot = 0;
    CUDA_OK(cudaMemGetInfo(&vram_base, &vram_tot), "baseline memgetinfo");

    for (int cyc = 0; cyc < 3; ++cyc) {
        poison_out_dev(dev_out0);
        poison_out_dev(dev_out1);
        const int32_t crc = fdit_qwen21_pipeline_run_batch_f32(&rpaths, bits, 4, nullptr);
        EXPECT(crc == FDIT_QWEN21_PIPE_OK, "repeat batch cycle succeeds");
        if (crc != FDIT_QWEN21_PIPE_OK) break;

        std::vector<float> curA(out_n), curB(out_n);
        CUDA_OK(cudaMemcpy(curA.data(), dev_out0, out_n * sizeof(float), cudaMemcpyDeviceToHost), "DtoH cyc A");
        CUDA_OK(cudaMemcpy(curB.data(), dev_out1, out_n * sizeof(float), cudaMemcpyDeviceToHost), "DtoH cyc B");
        EXPECT(curA == batchA && curB == batchB && host_out2 == refC && host_out3 == refD,
               "same seeds => bit-identical pixels across batch cycles (incl. CFG item)");

        size_t f_now = 0, t_now = 0;
        CUDA_OK(cudaMemGetInfo(&f_now, &t_now), "cycle memgetinfo");
        EXPECT(static_cast<long long>(f_now) == static_cast<long long>(vram_base),
               "delta free VRAM == 0 B after full batch cycle (zero leak)");
    }

    /* Final settled-baseline check after every live run above. */
    size_t f_end = 0;
    CUDA_OK(cudaMemGetInfo(&f_end, &vram_tot), "final memgetinfo");
    EXPECT(static_cast<long long>(f_end) == static_cast<long long>(vram_base),
           "free VRAM back at settled baseline after all batch runs (0 B total leak)");

    cudaFree(out_dev);
    cudaFree(dev_out0);
    cudaFree(dev_out1);
    return true;
}

/* ------------------------------------------------------------------ main -- */

int main() {
    std::printf("== fdit-q21-w5b/w5c/w7 pipeline test suite ==\n");
    if (!test_default_config_and_layout()) { /* fallthrough: keep running independent sections */ }
    test_sigma_schedule();
    test_euler_update_parity();
    test_arg_validation();
    test_w5c_ctrl_validation();
    test_live_e2e();
    test_w5c_dit_hook();
    test_w5c_live_e2e();
    test_w7_batch();
    std::printf("== %s (%d failure%s) ==\n", g_fail ? "FAILED" : "PASSED", g_fail, g_fail == 1 ? "" : "s");
    return g_fail ? 1 : 0;
}
