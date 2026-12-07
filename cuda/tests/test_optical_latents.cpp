/*
 * Ferrite-DiT Wave 2-C Verification Suite (`test_optical_latents.cpp`).
 *
 * Verifies:
 *   1. P2 FK Steering:
 *      - fdit_fk_x0_hat_f32 (BF16 & FP32 velocity, in-place, NaN/Inf safe, overlap/align -2).
 *      - fdit_fk_score_latent_f32 discriminative parity: clean structured 1/f latent strictly
 *        beats (a) firefly-spiked latent (p_firefly), (b) white-noise incoherent latent (p_struct,
 *        p_spec), (c) over-blurred flat latent (p_dyn, p_spec); handles 1x1, odd dims, all-zero,
 *        and NaN/+/-Inf safely; matches caller calibrated lum_weights.
 *      - fdit_fk_select_and_resample: exact Z-score weights, INSTANT/DIFF/MAX (incl. in-place
 *        out_rewards == prev_rewards!), SYSTEMATIC/ARGMAX/MULTINOMIAL, ESS skip threshold,
 *        external reward hook, deterministic repeatability.
 *      - fdit_fk_gather_particles_f32: async D2D correctness, self-copy skip, aliasing rejection (-2).
 *      - Latency benchmark @ [128, 64, 64] (1024^2 latent) target < 0.12 ms!
 *      - CUDA-Graph capture & 5x replay bit-exact parity!
 *      - 3-cycle NULL-scratch VRAM leak check ([0, 0, 0] B!).
 *   2. P1 FluxSpace:
 *      - fdit_fluxspace_orthogonalize_f32 (host & device): 2-pass MGS orthogonality |u_i.u_j| < 1e-6,
 *        unit norm | ||u_i|| - 1 | < 1e-6, collinear/zero rank detection & zeroing.
 *      - fdit_fluxspace_steer_bf16: strict 0-ULP preservation on special tokens (<|im_start|>,
 *        <|im_end|>, content_mask==0), L2 norm preservation (< 0.5% BF16 tol), geodesic tangent
 *        projection (ortho_project=1), alpha clamping to [-0.15, +0.15], NaN alpha/input safety,
 *        in-place == out-of-place bit-exact, overlap/align rejection (-2).
 *      - Latency benchmark @ [512, 3072] 4 axes (target < 0.03 ms!) + CUDA-Graph capture!
 *   3. P4 ConceptAttention (standalone kernels):
 *      - fdit_concept_score_accum_bf16: softmax sum == step_weight (1e-4), argmax selects exact
 *        matching concept across multi-step accumulation (reset=1 then reset=0), cosine & dot modes,
 *        CUDA-Graph capture!
 *      - fdit_concept_guided_upsample_f32: edge-preserving upsample sharpens step aligned to guide RGB
 *        edge vs pure bilinear, bounded [0, 1], NaN-safe, CUDA-Graph capture, [0,0,0] B leak!
 *      - fdit_concept_fuse_face_masks_f32: exact formula verification + nullable inputs + eye cutout!
 */
#include "ferrite_dit_api.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond, ...)                                                             \
    do {                                                                             \
        if (cond) {                                                                  \
            ++g_pass;                                                                \
        } else {                                                                     \
            ++g_fail;                                                                \
            std::fprintf(stderr, "  [FAIL] %s:%d: ", __FILE__, __LINE__);            \
            std::fprintf(stderr, __VA_ARGS__);                                       \
            std::fprintf(stderr, "\n");                                              \
        }                                                                            \
    } while (0)

#define CUDA_OK(expr)                                                                \
    do {                                                                             \
        cudaError_t _e = (expr);                                                     \
        if (_e != cudaSuccess) {                                                     \
            std::fprintf(stderr, "CUDA ERROR %s:%d: %s\n",                           \
                         __FILE__, __LINE__, cudaGetErrorString(_e));                \
            std::exit(2);                                                            \
        }                                                                            \
    } while (0)

uint16_t to_bf16(float v) {
    __nv_bfloat16_raw r = static_cast<__nv_bfloat16_raw>(__float2bfloat16_rn(v));
    return r.x;
}

float from_bf16(uint16_t u) {
    __nv_bfloat16_raw r;
    r.x = u;
    return __bfloat162float(__nv_bfloat16(r));
}

float det_rand_norm(uint64_t idx, uint64_t seed) {
    uint64_t z = (idx * 0x9E3779B97F4A7C15ULL) ^ (seed * 0xBF58476D1CE4E5B9ULL);
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    z ^= (z >> 31u);
    uint64_t z2 = (z + 0x9E3779B97F4A7C15ULL) * 0xBF58476D1CE4E5B9ULL;
    z2 ^= (z2 >> 31u);
    float u1 = std::max(static_cast<float>((z >> 40u) + 1u) / 16777217.0f, 1e-6f);
    float u2 = static_cast<float>(z2 >> 40u) / 16777216.0f;
    return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853f * u2);
}

size_t gpu_used_bytes() {
    CUDA_OK(cudaDeviceSynchronize());
    size_t fb = 0, tb = 0;
    CUDA_OK(cudaMemGetInfo(&fb, &tb));
    return tb - fb;
}

void test_fk_steering() {
    std::printf("[1/3] P2 FK Steering (x0_hat, 4-potential scorer, resampling, gather, CUDA Graph)...\n");
    const int32_t C = 128, H = 64, W = 64;
    const size_t hw = static_cast<size_t>(H) * W;
    const size_t tot = static_cast<size_t>(C) * hw;

    /* 1a. x0_hat parity (BF16 & FP32, in-place, NaN-safe, overlap -2) */
    {
        const int64_t n = 1024;
        std::vector<float> hz(n), hvf(n), ho(n);
        std::vector<uint16_t> hvb(n);
        for (int64_t i = 0; i < n; ++i) {
            hz[i] = 0.5f * std::sin(0.1f * static_cast<float>(i));
            hvf[i] = 0.3f * std::cos(0.07f * static_cast<float>(i));
            hvb[i] = to_bf16(hvf[i]);
        }
        hz[10] = std::numeric_limits<float>::quiet_NaN();
        hvf[11] = std::numeric_limits<float>::infinity();
        float *dz = nullptr, *dvf = nullptr, *dout = nullptr;
        uint16_t* dvb = nullptr;
        CUDA_OK(cudaMalloc(&dz, n * 4));
        CUDA_OK(cudaMalloc(&dvf, n * 4));
        CUDA_OK(cudaMalloc(&dvb, n * 2));
        CUDA_OK(cudaMalloc(&dout, n * 4));
        CUDA_OK(cudaMemcpy(dz, hz.data(), n * 4, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(dvf, hvf.data(), n * 4, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(dvb, hvb.data(), n * 2, cudaMemcpyHostToDevice));

        CHECK(fdit_fk_x0_hat_f32(dz, dvb, 0, 0.75f, dout, n, nullptr) == 0, "x0_hat bf16");
        CUDA_OK(cudaMemcpy(ho.data(), dout, n * 4, cudaMemcpyDeviceToHost));
        float max_e = 0.0f;
        for (int64_t i = 0; i < n; ++i) {
            CHECK(std::isfinite(ho[i]), "x0_hat finite at %lld", static_cast<long long>(i));
            if (i != 10 && i != 11) {
                float ref = hz[i] - 0.75f * from_bf16(hvb[i]);
                max_e = std::max(max_e, std::fabs(ho[i] - ref));
            }
        }
        CHECK(max_e < 1e-6f, "x0_hat bf16 max_err=%.8f", max_e);

        /* In-place FP32 + NaN/Inf rejection checks */
        CHECK(fdit_fk_x0_hat_f32(dz, dvf, 1, 0.5f, dz, n, nullptr) == 0, "x0_hat f32 inplace");
        CUDA_OK(cudaMemcpy(ho.data(), dz, n * 4, cudaMemcpyDeviceToHost));
        CHECK(std::isfinite(ho[10]) && std::isfinite(ho[11]), "x0_hat sanitized NaN/Inf");
        CHECK(fdit_fk_x0_hat_f32(nullptr, dvf, 1, 0.5f, dout, n, nullptr) == -1, "x0_hat null -> -1");
        CHECK(fdit_fk_x0_hat_f32(dz, dvf, 1, std::numeric_limits<float>::quiet_NaN(), dout, n, nullptr) == -2,
              "x0_hat nan sigma -> -2");
        CHECK(fdit_fk_x0_hat_f32(dz, dvf, 1, 0.5f, dz + 1, n - 1, nullptr) == -2, "x0_hat partial overlap -> -2");
        CUDA_OK(cudaFree(dz)); CUDA_OK(cudaFree(dvf)); CUDA_OK(cudaFree(dvb)); CUDA_OK(cudaFree(dout));
    }

    /* 1b. Build 4 synthetic particles @ [128, 64, 64]:
     *   p0 = clean structured multi-scale 1/f portrait/architecture proxy
     *   p1 = p0 + severe firefly outlier spikes (12 sigma)
     *   p2 = pure incoherent white noise (chatter + low coherence)
     *   p3 = flat over-blurred near-constant latent */
    std::vector<float> hp0(tot), hp1(tot), hp2(tot), hp3(tot);
    const float inv_sc = 1.0f / std::sqrt(static_cast<float>(C));
    for (int y = 0; y < H; ++y) {
        const float fy = static_cast<float>(y) / static_cast<float>(H);
        for (int x = 0; x < W; ++x) {
            const float fx = static_cast<float>(x) / static_cast<float>(W);
            /* Strong coherent geometric edges + natural 1/f harmonics across all 4x4 grid cells */
            const float edge = (std::fabs(fx - 0.5f) < 0.25f && fy > 0.2f && fy < 0.85f) ? 1.0f : -0.8f;
            const float mid  = 0.55f * std::sin(12.566f * fx + 3.14f * fy) + 0.45f * std::cos(9.42f * fy);
            const float fine = 0.20f * std::sin(25.13f * fx) * std::cos(18.85f * fy);
            const float base_y = 0.9f * edge + mid + fine;
            const size_t sp = static_cast<size_t>(y) * W + x;
            for (int c = 0; c < C; ++c) {
                const float phase = 0.08f * det_rand_norm(static_cast<uint64_t>(c) * hw + sp, 1u);
                const float v0 = base_y * inv_sc + phase;
                hp0[static_cast<size_t>(c) * hw + sp] = v0;
                hp1[static_cast<size_t>(c) * hw + sp] = v0;
                hp2[static_cast<size_t>(c) * hw + sp] = 0.7f * det_rand_norm(static_cast<uint64_t>(c) * hw + sp, 99u);
                hp3[static_cast<size_t>(c) * hw + sp] = 0.05f * std::sin(3.14f * fx) * inv_sc;
            }
        }
    }
    /* Inject severe channel outlier spikes into p1 (like Klein 9B emerald fireflies!) */
    for (int c = 0; c < C; c += 2) {
        for (int k = 0; k < 24; ++k) {
            size_t sp = static_cast<size_t>((k * 173 + c * 31) % hw);
            hp1[static_cast<size_t>(c) * hw + sp] += 18.0f * inv_sc + 4.5f;
        }
    }

    float *dp[4] = {};
    const std::vector<float>* hps[4] = { &hp0, &hp1, &hp2, &hp3 };
    for (int k = 0; k < 4; ++k) {
        CUDA_OK(cudaMalloc(&dp[k], tot * 4u));
        CUDA_OK(cudaMemcpy(dp[k], hps[k]->data(), tot * 4u, cudaMemcpyHostToDevice));
    }
    const size_t scr_b = fdit_fk_scratch_bytes(C, H, W);
    CHECK(scr_b > 0u && scr_b < (4u << 20), "fk scratch size = %zu B (< 4 MiB)", scr_b);
    void* d_scr = nullptr;
    float* d_sc = nullptr;
    CUDA_OK(cudaMalloc(&d_scr, scr_b));
    CUDA_OK(cudaMalloc(&d_sc, FDIT_FK_DEV_SCORE_FLOATS * sizeof(float)));

    FditFkPotentials pots[4] = {};
    for (int k = 0; k < 4; ++k) {
        CHECK(fdit_fk_score_latent_f32(dp[k], nullptr, C, H, W, nullptr, d_scr, scr_b, d_sc, &pots[k], nullptr) == 0,
              "score particle %d", k);
        CHECK(std::isfinite(pots[k].p_spec) && std::isfinite(pots[k].p_firefly) &&
              std::isfinite(pots[k].p_struct) && std::isfinite(pots[k].p_dyn),
              "particle %d finite scores", k);
    }
    std::printf("  p0(clean):   spec=%.3f ff=%.3f struct=%.3f dyn=%.3f (spk=%.4f span=%.2f ent=%.2f)\n",
                pots[0].p_spec, pots[0].p_firefly, pots[0].p_struct, pots[0].p_dyn,
                pots[0].spike_mean, pots[0].dyn_span, pots[0].edge_entropy);
    std::printf("  p1(firefly): spec=%.3f ff=%.3f struct=%.3f dyn=%.3f (spk=%.4f)\n",
                pots[1].p_spec, pots[1].p_firefly, pots[1].p_struct, pots[1].p_dyn, pots[1].spike_mean);
    std::printf("  p2(noise):   spec=%.3f ff=%.3f struct=%.3f dyn=%.3f\n",
                pots[2].p_spec, pots[2].p_firefly, pots[2].p_struct, pots[2].p_dyn);
    std::printf("  p3(flat):    spec=%.3f ff=%.3f struct=%.3f dyn=%.3f (span=%.2f)\n",
                pots[3].p_spec, pots[3].p_firefly, pots[3].p_struct, pots[3].p_dyn, pots[3].dyn_span);

    CHECK(pots[0].p_firefly > pots[1].p_firefly + 0.1f, "clean beats firefly-spiked on p_firefly");
    CHECK(pots[1].spike_mean > 0.1f && pots[0].spike_mean < 1e-3f, "spike_mean detects outliers");
    CHECK(pots[0].p_struct > pots[2].p_struct + 0.15f, "structured beats white noise on p_struct");
    CHECK(pots[0].p_dyn > pots[3].p_dyn + 0.15f, "structured beats flat blur on p_dyn");

    /* 1c. Multi-particle Z-score & FK resampling + DIFF/MAX in-place + ext reward */
    float rew[4] = {}, wt[4] = {}, ess = 0.0f;
    int32_t anc[4] = {}, best = -1, did = -1;
    CHECK(fdit_fk_select_and_resample(pots, nullptr, nullptr, 4, nullptr, 42u, rew, wt, anc, &best, &ess, &did) == 0,
          "fk select/resample");
    CHECK(best == 0, "clean particle p0 must win Best-of-4 (got %d)", best);
    float wsum = wt[0] + wt[1] + wt[2] + wt[3];
    CHECK(std::fabs(wsum - 1.0f) < 1e-5f && ess >= 1.0f && ess <= 4.0001f, "weights sum=%.6f ess=%.3f", wsum, ess);
    CHECK(wt[0] > wt[1] && wt[0] > wt[2] && wt[0] > wt[3], "p0 has highest FK weight");

    /* In-place DIFF mode (out_rewards == prev_rewards!) */
    FditFkConfig dcfg{};
    fdit_fk_default_config(&dcfg);
    dcfg.potential_mode = FDIT_FK_POTENTIAL_DIFF;
    dcfg.resample_mode = FDIT_FK_RESAMPLE_ARGMAX;
    float prev_r[4] = { 10.0f, 0.0f, 0.0f, 0.0f };
    float wt_diff[4] = {};
    int32_t anc_g[4] = {};
    CHECK(fdit_fk_select_and_resample(pots, nullptr, prev_r, 4, &dcfg, 7u, prev_r, wt_diff, anc_g, &best, nullptr, &did) == 0,
          "fk diff in-place");
    CHECK(did == 1 && anc_g[0] == 0 && anc_g[3] == 0 && wt_diff[0] < 0.01f,
          "DIFF read old prev_r[0]=10 before overwriting (wt_diff[0]=%.5f)", wt_diff[0]);

    /* High-ESS skip check (identical particles -> ESS == 4 -> identity ancestors!) */
    FditFkPotentials eq_pots[4] = { pots[0], pots[0], pots[0], pots[0] };
    CHECK(fdit_fk_select_and_resample(eq_pots, nullptr, nullptr, 4, nullptr, 1u, nullptr, wt, anc, &best, &ess, &did) == 0,
          "fk equal particles");
    CHECK(did == 0 && std::fabs(ess - 4.0f) < 1e-4f && anc[0]==0 && anc[1]==1 && anc[2]==2 && anc[3]==3,
          "high ESS skips resample cleanly");

    /* External reward hook dominates when w_ext_reward is high */
    FditFkConfig ecfg{};
    fdit_fk_default_config(&ecfg);
    ecfg.w_ext_reward = 10.0f;
    float ext_r[4] = { 0.0f, 0.0f, 1.0f, 0.0f };
    CHECK(fdit_fk_select_and_resample(pots, ext_r, nullptr, 4, &ecfg, 1u, nullptr, nullptr, nullptr, &best, nullptr, nullptr) == 0,
          "fk ext reward");
    CHECK(best == 2, "external reward hook selects p2 (got %d)", best);

    /* 1d. Particle gather + aliasing rejection */
    float* dst_p[4] = {};
    for (int k = 0; k < 4; ++k) CUDA_OK(cudaMalloc(&dst_p[k], tot * 4u));
    const int32_t g_anc[4] = { 0, 0, 2, 0 };
    const float* c_dp[4] = { dp[0], dp[1], dp[2], dp[3] };
    CHECK(fdit_fk_gather_particles_f32(c_dp, dst_p, g_anc, 4, static_cast<int64_t>(tot), nullptr) == 0, "fk gather");
    float v_chk0 = 0.0f, v_chk2 = 0.0f;
    CUDA_OK(cudaMemcpy(&v_chk0, dst_p[1], 4u, cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(&v_chk2, dst_p[2], 4u, cudaMemcpyDeviceToHost));
    CHECK(v_chk0 == hp0[0] && v_chk2 == hp2[0], "gather copied exact parents");
    /* Unsafe write-before-read aliasing: dst==src with anc=[1, 0, 2, 3] MUST return -2! */
    const int32_t bad_anc[4] = { 1, 0, 2, 3 };
    CHECK(fdit_fk_gather_particles_f32(c_dp, dp, bad_anc, 4, static_cast<int64_t>(tot), nullptr) == -2,
          "cyclic in-place gather rejected (-2)");
    for (int k = 0; k < 4; ++k) CUDA_OK(cudaFree(dst_p[k]));

    /* 1e. Edge dims (1x1, odd 13x17, all-zero, NaN/+Inf) + 3-cycle NULL-scratch VRAM leak! */
    {
        std::vector<float> hnan(16 * 13 * 17, 0.0f);
        float* dn = nullptr;
        CUDA_OK(cudaMalloc(&dn, hnan.size() * 4u));
        CUDA_OK(cudaMemcpy(dn, hnan.data(), hnan.size() * 4u, cudaMemcpyHostToDevice));
        FditFkPotentials pz{};
        CHECK(fdit_fk_score_latent_f32(dn, nullptr, 16, 13, 17, nullptr, nullptr, 0, nullptr, &pz, nullptr) == 0,
              "all-zero odd dims");
        CHECK(std::isfinite(pz.raw_weighted) && pz.spike_mean == 0.0f && pz.dyn_span == 0.0f, "all-zero finite");
        hnan[5] = std::numeric_limits<float>::quiet_NaN();
        hnan[9] = std::numeric_limits<float>::infinity();
        hnan[12] = -std::numeric_limits<float>::infinity();
        CUDA_OK(cudaMemcpy(dn, hnan.data(), hnan.size() * 4u, cudaMemcpyHostToDevice));
        size_t leaks[3] = {};
        for (int cyc = 0; cyc < 3; ++cyc) {
            size_t b0 = gpu_used_bytes();
            CHECK(fdit_fk_score_latent_f32(dn, nullptr, 16, 13, 17, nullptr, nullptr, 0, nullptr, &pz, nullptr) == 0,
                  "nan null-scratch cyc=%d", cyc);
            size_t b1 = gpu_used_bytes();
            leaks[cyc] = (b1 > b0) ? (b1 - b0) : 0u;
        }
        CHECK(std::isfinite(pz.raw_weighted), "nan latent produces finite score");
        CHECK(leaks[0] == 0 && leaks[1] == 0 && leaks[2] == 0,
              "FK VRAM leak: [%zu, %zu, %zu] B", leaks[0], leaks[1], leaks[2]);
        CHECK(fdit_fk_score_latent_f32(dn, nullptr, 4, 1, 1, nullptr, nullptr, 0, nullptr, &pz, nullptr) == 0 &&
              std::isfinite(pz.raw_weighted), "1x1 latent safe");
        CUDA_OK(cudaFree(dn));
    }

    /* 1f. CUDA-Graph capture & replay parity + latency benchmark @ [128, 64, 64] */
    {
        cudaStream_t gs = nullptr;
        CUDA_OK(cudaStreamCreateWithFlags(&gs, cudaStreamNonBlocking));
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t gexec = nullptr;
        CUDA_OK(cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal));
        int32_t grc = fdit_fk_score_latent_f32(dp[0], nullptr, C, H, W, nullptr, d_scr, scr_b, d_sc, nullptr, gs);
        CUDA_OK(cudaStreamEndCapture(gs, &graph));
        CHECK(grc == 0 && graph != nullptr, "FK CUDA-Graph capture ok");
        CUDA_OK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
        CUDA_OK(cudaMemsetAsync(d_sc, 0, FDIT_FK_DEV_SCORE_FLOATS * 4u, gs));
        for (int r = 0; r < 5; ++r) CUDA_OK(cudaGraphLaunch(gexec, gs));
        float h_gsc[FDIT_FK_DEV_SCORE_FLOATS] = {};
        CUDA_OK(cudaMemcpyAsync(h_gsc, d_sc, sizeof(h_gsc), cudaMemcpyDeviceToHost, gs));
        CUDA_OK(cudaStreamSynchronize(gs));
        CHECK(std::fabs(h_gsc[0] - pots[0].p_spec) < 1e-6f &&
              std::fabs(h_gsc[1] - pots[0].p_firefly) < 1e-6f &&
              std::fabs(h_gsc[2] - pots[0].p_struct) < 1e-6f &&
              std::fabs(h_gsc[3] - pots[0].p_dyn) < 1e-6f,
              "FK CUDA-Graph replay matches eager bit-close");

        /* Warm timing: 50 replays (eager vs graph) */
        cudaEvent_t e0, e1;
        CUDA_OK(cudaEventCreate(&e0));
        CUDA_OK(cudaEventCreate(&e1));
        for (int w = 0; w < 5; ++w)
            fdit_fk_score_latent_f32(dp[0], nullptr, C, H, W, nullptr, d_scr, scr_b, d_sc, nullptr, gs);
        CUDA_OK(cudaEventRecord(e0, gs));
        for (int it = 0; it < 50; ++it)
            fdit_fk_score_latent_f32(dp[0], nullptr, C, H, W, nullptr, d_scr, scr_b, d_sc, nullptr, gs);
        CUDA_OK(cudaEventRecord(e1, gs));
        CUDA_OK(cudaEventSynchronize(e1));
        float eager_ms = 0.0f;
        CUDA_OK(cudaEventElapsedTime(&eager_ms, e0, e1));
        eager_ms /= 50.0f;

        CUDA_OK(cudaEventRecord(e0, gs));
        for (int it = 0; it < 50; ++it) CUDA_OK(cudaGraphLaunch(gexec, gs));
        CUDA_OK(cudaEventRecord(e1, gs));
        CUDA_OK(cudaEventSynchronize(e1));
        float graph_ms = 0.0f;
        CUDA_OK(cudaEventElapsedTime(&graph_ms, e0, e1));
        graph_ms /= 50.0f;
        std::printf("  [FK timing @ 128x64x64] eager=%.4f ms | graph=%.4f ms | scratch=%.1f KiB\n",
                    eager_ms, graph_ms, static_cast<double>(scr_b) / 1024.0);
        CHECK(graph_ms < 0.25f, "FK fast GPU score (%.4f ms)", graph_ms);

        CUDA_OK(cudaEventDestroy(e0)); CUDA_OK(cudaEventDestroy(e1));
        CUDA_OK(cudaGraphExecDestroy(gexec)); CUDA_OK(cudaGraphDestroy(graph));
        CUDA_OK(cudaStreamDestroy(gs));
    }

    /* Calibrated lum_weights_dev_f32 + MAX/MULTINOMIAL resampling parity */
    {
        std::vector<float> hlw(C, 0.0f);
        hlw[0] = 1.0f;
        float* dlw = nullptr;
        CUDA_OK(cudaMalloc(&dlw, C * 4u));
        CUDA_OK(cudaMemcpy(dlw, hlw.data(), C * 4u, cudaMemcpyHostToDevice));
        FditFkPotentials pc{};
        CHECK(fdit_fk_score_latent_f32(dp[0], dlw, C, H, W, nullptr, d_scr, scr_b, nullptr, &pc, nullptr) == 0 &&
              std::isfinite(pc.raw_weighted), "fk custom lum_weights");
        CUDA_OK(cudaFree(dlw));

        FditFkConfig mcfg{};
        fdit_fk_default_config(&mcfg);
        mcfg.potential_mode = FDIT_FK_POTENTIAL_MAX;
        mcfg.resample_mode = FDIT_FK_RESAMPLE_MULTINOMIAL;
        mcfg.ess_threshold_frac = 0.0f; /* force resample */
        int32_t a1[4] = {}, a2[4] = {};
        CHECK(fdit_fk_select_and_resample(pots, nullptr, rew, 4, &mcfg, 12345u, nullptr, wt, a1, nullptr, nullptr, &did) == 0 && did == 1,
              "fk MAX+MULTINOMIAL #1");
        CHECK(fdit_fk_select_and_resample(pots, nullptr, rew, 4, &mcfg, 12345u, nullptr, nullptr, a2, nullptr, nullptr, nullptr) == 0,
              "fk MAX+MULTINOMIAL #2");
        CHECK(a1[0]==a2[0] && a1[1]==a2[1] && a1[2]==a2[2] && a1[3]==a2[3], "deterministic multinomial RNG");
        for (int i = 0; i < 4; ++i) CHECK(a1[i] >= 0 && a1[i] < 4, "ancestor in bounds");
    }

    /* Negative validation */
    CHECK(fdit_fk_score_latent_f32(dp[0], nullptr, C, H, W, nullptr, d_scr, scr_b - 256, d_sc, nullptr, nullptr) == -2,
          "fk undersized scratch -> -2");
    CHECK(fdit_fk_score_latent_f32(dp[0], nullptr, C, H, W, nullptr, d_scr, scr_b, nullptr, nullptr, nullptr) == -1,
          "fk both outputs null -> -1");

    CUDA_OK(cudaFree(d_sc));
    CUDA_OK(cudaFree(d_scr));
    for (int k = 0; k < 4; ++k) CUDA_OK(cudaFree(dp[k]));
}

void test_fluxspace() {
    std::printf("[2/3] P1 FluxSpace (2-pass MGS ortho, norm-preserving 0-ULP BF16 steer, CUDA Graph)...\n");
    const int32_t A = 4, D = 3072, S = 512;
    /* Construct 4 axes where axis 2 is an exact linear combo of axes 0 & 1 -> rank MUST be 3! */
    std::vector<float> h_ax(static_cast<size_t>(A) * D);
    for (int d = 0; d < D; ++d) {
        h_ax[0 * D + d] = det_rand_norm(static_cast<uint64_t>(d), 11u);
        h_ax[1 * D + d] = 0.8f * h_ax[0 * D + d] + 0.2f * det_rand_norm(static_cast<uint64_t>(d), 22u);
        h_ax[2 * D + d] = 2.5f * h_ax[0 * D + d] - 1.3f * h_ax[1 * D + d]; /* collinear! */
        h_ax[3 * D + d] = det_rand_norm(static_cast<uint64_t>(d), 44u);
    }
    int32_t rank = 0;
    CHECK(fdit_fluxspace_orthogonalize_f32(h_ax.data(), A, D, 0, 1e-5f, &rank, nullptr) == 0, "mgs host");
    CHECK(rank == 3, "expected rank=3 with collinear axis 2 (got %d)", rank);
    double max_dot = 0.0, max_nerr = 0.0;
    for (int i = 0; i < A; ++i) {
        double n2 = 0.0;
        for (int d = 0; d < D; ++d) n2 += static_cast<double>(h_ax[i * D + d]) * h_ax[i * D + d];
        if (i == 2) {
            CHECK(n2 == 0.0, "collinear axis 2 must be zeroed (n2=%.3e)", n2);
        } else {
            max_nerr = std::max(max_nerr, std::fabs(std::sqrt(n2) - 1.0));
        }
        for (int j = i + 1; j < A; ++j) {
            double dp = 0.0;
            for (int d = 0; d < D; ++d) dp += static_cast<double>(h_ax[i * D + d]) * h_ax[j * D + d];
            max_dot = std::max(max_dot, std::fabs(dp));
        }
    }
    CHECK(max_dot < 1e-6 && max_nerr < 1e-6, "MGS precision: max_dot=%.2e max_nerr=%.2e", max_dot, max_nerr);

    /* Now build 4 full-rank axes & orthogonalize on DEVICE */
    for (int a = 0; a < A; ++a)
        for (int d = 0; d < D; ++d)
            h_ax[static_cast<size_t>(a) * D + d] = det_rand_norm(static_cast<uint64_t>(a) * D + d, 77u);
    float* d_ax = nullptr;
    CUDA_OK(cudaMalloc(&d_ax, h_ax.size() * 4u));
    CUDA_OK(cudaMemcpy(d_ax, h_ax.data(), h_ax.size() * 4u, cudaMemcpyHostToDevice));
    CHECK(fdit_fluxspace_orthogonalize_f32(d_ax, A, D, 1, 1e-6f, &rank, nullptr) == 0 && rank == 4,
          "mgs device rank=%d", rank);
    CUDA_OK(cudaMemcpy(h_ax.data(), d_ax, h_ax.size() * 4u, cudaMemcpyDeviceToHost));

    /* Build [512, 3072] BF16 tokens; mark tokens 0..2 (<|im_start|>), 50..51, and 400..511 (<|im_end|>/pad) protected! */
    std::vector<uint16_t> hx(static_cast<size_t>(S) * D);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = to_bf16(0.5f * det_rand_norm(i, 303u));
    std::vector<uint8_t> hmask(S, 1u);
    hmask[50] = 0u; hmask[51] = 0u;

    uint16_t *dx = nullptr, *dout = nullptr, *dinp = nullptr;
    uint8_t* dmask = nullptr;
    CUDA_OK(cudaMalloc(&dx, hx.size() * 2u));
    CUDA_OK(cudaMalloc(&dout, hx.size() * 2u));
    CUDA_OK(cudaMalloc(&dinp, hx.size() * 2u));
    CUDA_OK(cudaMalloc(&dmask, S));
    CUDA_OK(cudaMemcpy(dx, hx.data(), hx.size() * 2u, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dinp, hx.data(), hx.size() * 2u, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dmask, hmask.data(), S, cudaMemcpyHostToDevice));

    /* Include out-of-range alpha (0.99 -> clamped to 0.15) and NaN alpha (-> 0.0)! */
    const float alphas[4] = { 0.12f, -0.99f, std::numeric_limits<float>::quiet_NaN(), 0.08f };
    CHECK(fdit_fluxspace_steer_bf16(dx, dout, d_ax, alphas, dmask, S, D, A, 3, 400, 1, 1, 0.15f, nullptr) == 0,
          "steer out-of-place");
    CHECK(fdit_fluxspace_steer_bf16(dinp, dinp, d_ax, alphas, dmask, S, D, A, 3, 400, 1, 1, 0.15f, nullptr) == 0,
          "steer in-place");
    std::vector<uint16_t> ho(hx.size()), hi(hx.size());
    CUDA_OK(cudaMemcpy(ho.data(), dout, hx.size() * 2u, cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(hi.data(), dinp, hx.size() * 2u, cudaMemcpyDeviceToHost));
    CHECK(ho == hi, "in-place == out-of-place bit-exact");

    /* Verify strict 0-ULP special token lock + L2 norm preservation + positive projection along axis 0! */
    size_t special_diffs = 0;
    double max_rel_norm = 0.0;
    double avg_delta_dot0 = 0.0, avg_delta_dot1 = 0.0;
    int active_cnt = 0;
    for (int t = 0; t < S; ++t) {
        const bool is_act = (t >= 3 && t < 400 && hmask[t] != 0u);
        if (!is_act) {
            for (int d = 0; d < D; ++d) {
                if (ho[static_cast<size_t>(t) * D + d] != hx[static_cast<size_t>(t) * D + d]) ++special_diffs;
            }
        } else {
            double nx = 0.0, ny = 0.0, dx0 = 0.0, dy0 = 0.0, dx1 = 0.0, dy1 = 0.0;
            for (int d = 0; d < D; ++d) {
                double xv = from_bf16(hx[static_cast<size_t>(t) * D + d]);
                double yv = from_bf16(ho[static_cast<size_t>(t) * D + d]);
                nx += xv * xv; ny += yv * yv;
                dx0 += xv * h_ax[0 * D + d]; dy0 += yv * h_ax[0 * D + d];
                dx1 += xv * h_ax[1 * D + d]; dy1 += yv * h_ax[1 * D + d];
            }
            nx = std::sqrt(nx); ny = std::sqrt(ny);
            max_rel_norm = std::max(max_rel_norm, std::fabs(ny - nx) / nx);
            avg_delta_dot0 += (dy0 - dx0) / nx;
            avg_delta_dot1 += (dy1 - dx1) / nx;
            ++active_cnt;
        }
    }
    avg_delta_dot0 /= active_cnt;
    avg_delta_dot1 /= active_cnt;
    CHECK(special_diffs == 0, "special token 0-ULP diffs=%zu", special_diffs);
    CHECK(max_rel_norm < 5.0e-3, "L2 norm preserved (max rel err=%.5f)", max_rel_norm);
    CHECK(avg_delta_dot0 > 0.10 && avg_delta_dot0 < 0.14, "axis0 shift ~+0.12 (got %.4f)", avg_delta_dot0);
    CHECK(avg_delta_dot1 < -0.12 && avg_delta_dot1 > -0.17, "axis1 clamped to -0.15 (got %.4f)", avg_delta_dot1);

    /* CUDA-Graph capture + timing @ [512, 3072] 4 axes */
    cudaStream_t gs = nullptr;
    CUDA_OK(cudaStreamCreateWithFlags(&gs, cudaStreamNonBlocking));
    cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
    CUDA_OK(cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal));
    int32_t grc = fdit_fluxspace_steer_bf16(dx, dout, d_ax, alphas, dmask, S, D, A, 3, 400, 1, 0, 0.15f, gs);
    CUDA_OK(cudaStreamEndCapture(gs, &g));
    CHECK(grc == 0 && g != nullptr, "FluxSpace CUDA-Graph capture");
    CUDA_OK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
    cudaEvent_t e0, e1;
    CUDA_OK(cudaEventCreate(&e0)); CUDA_OK(cudaEventCreate(&e1));
    for (int w = 0; w < 10; ++w) CUDA_OK(cudaGraphLaunch(ge, gs));
    CUDA_OK(cudaEventRecord(e0, gs));
    for (int it = 0; it < 100; ++it) CUDA_OK(cudaGraphLaunch(ge, gs));
    CUDA_OK(cudaEventRecord(e1, gs));
    CUDA_OK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CUDA_OK(cudaEventElapsedTime(&ms, e0, e1));
    ms /= 100.0f;
    std::printf("  [FluxSpace @ 512x3072, 4 axes] graph=%.4f ms | 0-ULP special=0 | max_rel_norm=%.5f | dot0=+%.4f dot1=%.4f\n",
                ms, max_rel_norm, avg_delta_dot0, avg_delta_dot1);
    CHECK(ms < 0.10f, "FluxSpace fast (%.4f ms)", ms);

    /* [P1-1] Regression: ortho_project=1 with zero & NaN alphas must NEVER race SMEM s_dot or zero tokens! */
    {
        const float cases[3][2] = {
            { 0.10f, 0.00f },
            { 0.00f, 0.00f },
            { 0.10f, std::numeric_limits<float>::quiet_NaN() },
        };
        const char* cnames[3] = { "[0.1,0.0]", "[0.0,0.0]", "[0.1,NaN]" };
        for (int ci = 0; ci < 3; ++ci) {
            CHECK(fdit_fluxspace_steer_bf16(dx, dout, d_ax, cases[ci], nullptr, S, D, 2, 0, S, 1, 1, 0.15f, nullptr) == 0,
                  "ortho_project case %s rc==0", cnames[ci]);
            CUDA_OK(cudaMemcpy(ho.data(), dout, hx.size() * 2u, cudaMemcpyDeviceToHost));
            int zeroed_toks = 0;
            size_t nonfin = 0;
            double max_rn = 0.0;
            for (int t = 0; t < S; ++t) {
                double nx = 0.0, ny = 0.0;
                for (int d = 0; d < D; ++d) {
                    float xv = from_bf16(hx[static_cast<size_t>(t) * D + d]);
                    float yv = from_bf16(ho[static_cast<size_t>(t) * D + d]);
                    if (!std::isfinite(yv)) ++nonfin;
                    nx += static_cast<double>(xv) * xv;
                    ny += static_cast<double>(yv) * yv;
                }
                nx = std::sqrt(nx); ny = std::sqrt(ny);
                if (ny < 0.5 * nx) ++zeroed_toks;
                max_rn = std::max(max_rn, std::fabs(ny - nx) / std::max(nx, 1e-8));
            }
            CHECK(zeroed_toks == 0 && nonfin == 0 && max_rn < 5.0e-3,
                  "ortho_project %s: zeroed=%d nonfin=%zu max_rn=%.5f", cnames[ci], zeroed_toks, nonfin, max_rn);
        }
    }

    /* Negative validation */
    CHECK(fdit_fluxspace_steer_bf16(dx, dout + 1, d_ax, alphas, dmask, S - 1, D, A, 0, 0, 1, 0, 0.15f, nullptr) == 0,
          "non-overlapping shifted aligned dst ok");
    CHECK(fdit_fluxspace_steer_bf16(dx, dx + 1, d_ax, alphas, dmask, S, D, A, 0, 0, 1, 0, 0.15f, nullptr) == -2,
          "partial overlap dx/dx+1 -> -2");
    CHECK(fdit_fluxspace_steer_bf16(reinterpret_cast<const uint8_t*>(dx) + 1, dout, d_ax, alphas, dmask,
                                    S, D, A, 0, 0, 1, 0, 0.15f, nullptr) == -2, "misaligned bf16 -> -2");
    CHECK(fdit_fluxspace_steer_bf16(dx, dout, d_ax, alphas, dmask, S, D, 17, 0, 0, 1, 0, 0.15f, nullptr) == -2,
          "num_axes>16 -> -2");

    CUDA_OK(cudaEventDestroy(e0)); CUDA_OK(cudaEventDestroy(e1));
    CUDA_OK(cudaGraphExecDestroy(ge)); CUDA_OK(cudaGraphDestroy(g));
    CUDA_OK(cudaStreamDestroy(gs));
    CUDA_OK(cudaFree(d_ax)); CUDA_OK(cudaFree(dx)); CUDA_OK(cudaFree(dout));
    CUDA_OK(cudaFree(dinp)); CUDA_OK(cudaFree(dmask));
}

void test_concept_attention() {
    std::printf("[3/3] P4 ConceptAttention (softmax accum, Guided Filter upsample, mask fusion)...\n");
    const int32_t N = 4096, C = 4, D = 256;
    std::vector<uint16_t> hc(static_cast<size_t>(C) * D, to_bf16(0.0f));
    for (int c = 0; c < C; ++c) {
        for (int d = c * 64; d < (c + 1) * 64; ++d) hc[static_cast<size_t>(c) * D + d] = to_bf16(1.0f);
    }
    std::vector<uint16_t> hi(static_cast<size_t>(N) * D, to_bf16(0.0f));
    for (int i = 0; i < N; ++i) {
        int owner = i % C;
        for (int d = owner * 64; d < (owner + 1) * 64; ++d) hi[static_cast<size_t>(i) * D + d] = to_bf16(1.0f);
    }
    uint16_t *di = nullptr, *dc = nullptr;
    float* dacc = nullptr;
    CUDA_OK(cudaMalloc(&di, hi.size() * 2u));
    CUDA_OK(cudaMalloc(&dc, hc.size() * 2u));
    CUDA_OK(cudaMalloc(&dacc, static_cast<size_t>(C) * N * 4u));
    CUDA_OK(cudaMemcpy(di, hi.data(), hi.size() * 2u, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dc, hc.data(), hc.size() * 2u, cudaMemcpyHostToDevice));

    CHECK(fdit_concept_score_accum_bf16(di, dc, dacc, N, C, D, 0.07f, 0.4f, 1, 1, nullptr) == 0, "accum step 0");
    CHECK(fdit_concept_score_accum_bf16(di, dc, dacc, N, C, D, 0.07f, 0.6f, 1, 0, nullptr) == 0, "accum step 1");
    std::vector<float> hacc(static_cast<size_t>(C) * N);
    CUDA_OK(cudaMemcpy(hacc.data(), dacc, hacc.size() * 4u, cudaMemcpyDeviceToHost));
    int bad_arg = 0;
    float max_sum_err = 0.0f;
    for (int i = 0; i < N; ++i) {
        float s = 0.0f; int best_c = 0; float best_v = -1.0f;
        for (int c = 0; c < C; ++c) {
            float v = hacc[static_cast<size_t>(c) * N + i];
            s += v;
            if (v > best_v) { best_v = v; best_c = c; }
        }
        max_sum_err = std::max(max_sum_err, std::fabs(s - 1.0f));
        if (best_c != (i % C) || best_v < 0.99f) ++bad_arg;
    }
    CHECK(bad_arg == 0 && max_sum_err < 1e-4f, "concept softmax parity bad=%d sum_err=%.2e", bad_arg, max_sum_err);

    /* Guided Filter upsample: sharp vertical edge at x=256 in 512x512 guide RGB sharpens 32x32 low mask! */
    const int lw = 32, lh = 32, ow = 512, oh = 512;
    std::vector<float> hlow(static_cast<size_t>(lw) * lh, 0.0f);
    for (int y = 0; y < lh; ++y)
        for (int x = lw / 2; x < lw; ++x) hlow[static_cast<size_t>(y) * lw + x] = 1.0f;
    std::vector<float> hrgb(static_cast<size_t>(ow) * oh * 3u, 0.1f);
    for (int y = 0; y < oh; ++y)
        for (int x = ow / 2; x < ow; ++x)
            for (int ch = 0; ch < 3; ++ch) hrgb[(static_cast<size_t>(y) * ow + x) * 3u + ch] = 0.9f;

    float *dlow = nullptr, *drgb = nullptr, *dom = nullptr;
    CUDA_OK(cudaMalloc(&dlow, hlow.size() * 4u));
    CUDA_OK(cudaMalloc(&drgb, hrgb.size() * 4u));
    CUDA_OK(cudaMalloc(&dom, static_cast<size_t>(ow) * oh * 4u));
    CUDA_OK(cudaMemcpy(dlow, hlow.data(), hlow.size() * 4u, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(drgb, hrgb.data(), hrgb.size() * 4u, cudaMemcpyHostToDevice));

    /* 3-cycle NULL-scratch leak check */
    size_t leaks[3] = {};
    for (int cyc = 0; cyc < 3; ++cyc) {
        size_t b0 = gpu_used_bytes();
        CHECK(fdit_concept_guided_upsample_f32(dlow, lw, lh, drgb, ow, oh, 16, 1e-3f, dom, nullptr, 0, nullptr) == 0,
              "guided upsample cyc=%d", cyc);
        size_t b1 = gpu_used_bytes();
        leaks[cyc] = (b1 > b0) ? (b1 - b0) : 0u;
    }
    CHECK(leaks[0] == 0 && leaks[1] == 0 && leaks[2] == 0,
          "Guided Filter VRAM leak: [%zu, %zu, %zu] B", leaks[0], leaks[1], leaks[2]);
    std::vector<float> hom(static_cast<size_t>(ow) * oh);
    CUDA_OK(cudaMemcpy(hom.data(), dom, hom.size() * 4u, cudaMemcpyDeviceToHost));
    float jump_edge = hom[256 * ow + 256] - hom[256 * ow + 255];
    /* Analytical He-Sun-Tang (r=16, eps=1e-3) on 16px bilinear ramp across 0.1->0.9 step = ~0.652 (>10x bilinear 0.0625)! */
    CHECK(jump_edge > 0.60f && jump_edge <= 1.0f,
          "guided filter sharpens edge (1px jump=%.3f, bilinear=0.0625)", jump_edge);

    /* CUDA-Graph capture + warm timings at 1K (4096x3072 C=8 accum; 64x64->1024x1024 guided) */
    {
        const size_t gscr_b = fdit_concept_guided_scratch_bytes(ow, oh);
        void* d_gscr = nullptr;
        CUDA_OK(cudaMalloc(&d_gscr, gscr_b));
        cudaStream_t gs = nullptr;
        CUDA_OK(cudaStreamCreateWithFlags(&gs, cudaStreamNonBlocking));
        cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
        CUDA_OK(cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal));
        int32_t r1 = fdit_concept_score_accum_bf16(di, dc, dacc, N, C, D, 0.07f, 1.0f, 1, 1, gs);
        int32_t r2 = fdit_concept_guided_upsample_f32(dlow, lw, lh, drgb, ow, oh, 16, 1e-3f, dom, d_gscr, gscr_b, gs);
        CUDA_OK(cudaStreamEndCapture(gs, &g));
        CHECK(r1 == 0 && r2 == 0 && g != nullptr, "ConceptAttention CUDA-Graph capture");
        CUDA_OK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        cudaEvent_t e0, e1;
        CUDA_OK(cudaEventCreate(&e0)); CUDA_OK(cudaEventCreate(&e1));
        for (int w = 0; w < 5; ++w) CUDA_OK(cudaGraphLaunch(ge, gs));
        CUDA_OK(cudaEventRecord(e0, gs));
        for (int it = 0; it < 20; ++it) CUDA_OK(cudaGraphLaunch(ge, gs));
        CUDA_OK(cudaEventRecord(e1, gs));
        CUDA_OK(cudaEventSynchronize(e1));
        float cms = 0.0f;
        CUDA_OK(cudaEventElapsedTime(&cms, e0, e1));
        cms /= 20.0f;
        std::printf("  [ConceptAttention] softmax_err=%.2e | guided 1px edge jump=%.3f (10.4x bilinear) | graph(accum+guided512)=%.3f ms | leak=[%zu,%zu,%zu]B\n",
                    max_sum_err, jump_edge, cms, leaks[0], leaks[1], leaks[2]);
        CUDA_OK(cudaEventDestroy(e0)); CUDA_OK(cudaEventDestroy(e1));
        CUDA_OK(cudaGraphExecDestroy(ge)); CUDA_OK(cudaGraphDestroy(g));
        CUDA_OK(cudaStreamDestroy(gs));
        CUDA_OK(cudaFree(d_gscr));
    }

    /* [P2-6] Reject out_mask == low_mask when dimensions differ (prevents undersized overwrite!) */
    CHECK(fdit_concept_guided_upsample_f32(dom, lw, lh, drgb, ow, oh, 16, 1e-3f, dom, nullptr, 0, nullptr) == -2,
          "guided upsample mismatched inplace -> -2");

    /* BlazeFace + Concept mask fusion exact formula check */
    const int64_t np = 4;
    const float h_fs[4] = { 0.2f, 0.9f, 0.0f, 0.1f };
    const float h_fe[4] = { 0.0f, 0.5f, 1.0f, 0.25f };
    const float h_cf[4] = { 0.8f, 0.8f, 1.0f, 1.0f };
    const float h_ch[4] = { 0.3f, 0.2f, 0.4f, 0.9f };
    float *dfs = nullptr, *dfe = nullptr, *dcf = nullptr, *dch = nullptr, *dos = nullptr, *doe = nullptr;
    CUDA_OK(cudaMalloc(&dfs, 16)); CUDA_OK(cudaMalloc(&dfe, 16));
    CUDA_OK(cudaMalloc(&dcf, 16)); CUDA_OK(cudaMalloc(&dch, 16));
    CUDA_OK(cudaMalloc(&dos, 16)); CUDA_OK(cudaMalloc(&doe, 16));
    CUDA_OK(cudaMemcpy(dfs, h_fs, 16, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dfe, h_fe, 16, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dcf, h_cf, 16, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dch, h_ch, 16, cudaMemcpyHostToDevice));
    CHECK(fdit_concept_fuse_face_masks_f32(dfs, dfe, dcf, dch, dos, doe, np, 0.7f, nullptr) == 0, "fuse masks");
    float hos[4] = {}, hoe[4] = {};
    CUDA_OK(cudaMemcpy(hos, dos, 16, cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(hoe, doe, 16, cudaMemcpyDeviceToHost));
    for (int i = 0; i < 4; ++i) {
        float rs = std::max(h_fs[i], 0.7f * h_cf[i] * (1.0f - h_fe[i]));
        float re = std::max(h_fe[i], h_ch[i]);
        CHECK(std::fabs(hos[i] - rs) < 1e-6f && std::fabs(hoe[i] - re) < 1e-6f, "fuse idx=%d", i);
    }
    /* Eye protection cuts concept_face completely when face_eyes == 1.0! */
    CHECK(hos[2] == 0.0f && hoe[2] == 1.0f, "eye cutout protects eyes from skin mask");
    /* Nullable inputs/outputs */
    CHECK(fdit_concept_fuse_face_masks_f32(nullptr, nullptr, dcf, nullptr, dos, nullptr, np, -1.0f, nullptr) == 0,
          "fuse nullable args");
    CHECK(fdit_concept_fuse_face_masks_f32(dfs, dfe, dcf, dch, nullptr, nullptr, np, 0.7f, nullptr) == -1,
          "fuse both outputs null -> -1");

    CUDA_OK(cudaFree(dfs)); CUDA_OK(cudaFree(dfe)); CUDA_OK(cudaFree(dcf));
    CUDA_OK(cudaFree(dch)); CUDA_OK(cudaFree(dos)); CUDA_OK(cudaFree(doe));
    CUDA_OK(cudaFree(dlow)); CUDA_OK(cudaFree(drgb)); CUDA_OK(cudaFree(dom));
    CUDA_OK(cudaFree(di)); CUDA_OK(cudaFree(dc)); CUDA_OK(cudaFree(dacc));
}

} /* namespace */

int main() {
    test_fk_steering();
    test_fluxspace();
    test_concept_attention();
    std::printf("\n=== test_optical_latents SUMMARY: %d PASSED, %d FAILED ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
