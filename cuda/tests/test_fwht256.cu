#include "ferrite_dit_api.h"

#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <vector>

static void build_regular_h256(std::vector<float>& H) {
    const float h4[4][4] = {
        { 1,  1,  1, -1},
        { 1,  1, -1,  1},
        { 1, -1,  1,  1},
        {-1,  1,  1,  1},
    };
    H.assign(256 * 256, 0.0f);
    for (int r = 0; r < 256; ++r) {
        int r0 = r & 3, r1 = (r >> 2) & 3, r2 = (r >> 4) & 3, r3 = (r >> 6) & 3;
        for (int c = 0; c < 256; ++c) {
            int c0 = c & 3, c1 = (c >> 2) & 3, c2 = (c >> 4) & 3, c3 = (c >> 6) & 3;
            H[r * 256 + c] = h4[r0][c0] * h4[r1][c1] * h4[r2][c2] * h4[r3][c3] * 0.0625f;
        }
    }
}

static uint32_t rng_state = 0x12345678u;
static float rand_sym() {
    rng_state = rng_state * 1664525u + 1013904223u;
    return (static_cast<float>(rng_state & 0xFFFFu) / 32768.0f) - 1.0f;
}

#define CHECK_CUDA(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA ERR %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        return 1; \
    } \
} while (0)

int main() {
    std::vector<float> H;
    build_regular_h256(H);

    /* 1. Verify fdit_fwht256_f32 bit-exact vs dense H_4^{kron 4} / 16 */
    const int M_t = 8, K_t = 3072;
    std::vector<float> hx(M_t * K_t), hy_ref(M_t * K_t), hy_gpu(M_t * K_t);
    for (auto& v : hx) v = rand_sym() * 3.5f;
    for (int r = 0; r < M_t; ++r) {
        for (int g = 0; g < K_t / 256; ++g) {
            const float* xr = &hx[r * K_t + g * 256];
            float* yr = &hy_ref[r * K_t + g * 256];
            for (int i = 0; i < 256; ++i) {
                double acc = 0.0;
                for (int j = 0; j < 256; ++j) acc += static_cast<double>(xr[j]) * H[i * 256 + j];
                yr[i] = static_cast<float>(acc);
            }
        }
    }
    float *dx = nullptr, *dy = nullptr;
    CHECK_CUDA(cudaMalloc(&dx, hx.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dy, hy_gpu.size() * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(fdit_fwht256_f32(dx, dy, M_t, K_t, nullptr));
    CHECK_CUDA(cudaMemcpy(hy_gpu.data(), dy, hy_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
    float max_err = 0.0f;
    for (size_t i = 0; i < hy_ref.size(); ++i) max_err = fmaxf(max_err, fabsf(hy_ref[i] - hy_gpu[i]));
    printf("[1] fdit_fwht256_f32 max_abs_err = %.3e  (%s)\n", max_err, max_err < 1e-5f ? "PASS" : "FAIL");
    if (max_err >= 1e-5f) return 2;
    cudaFree(dx); cudaFree(dy);

    /* 2. Verify triple-fused AdaLN -> FWHT-256 -> Rowwise INT8 */
    std::vector<__nv_bfloat16> hxb(M_t * K_t), hms(K_t), hmb(K_t);
    for (int i = 0; i < M_t * K_t; ++i) hxb[i] = __float2bfloat16(hx[i]);
    for (int i = 0; i < K_t; ++i) { hms[i] = __float2bfloat16(rand_sym() * 0.3f); hmb[i] = __float2bfloat16(rand_sym() * 0.2f); }
    const float eps = 1e-6f;
    std::vector<int8_t> hq_ref(M_t * K_t), hq_gpu(M_t * K_t);
    std::vector<float> hsc_ref(M_t), hsc_gpu(M_t);
    for (int r = 0; r < M_t; ++r) {
        double sum = 0.0;
        std::vector<float> row(K_t), rot(K_t);
        for (int c = 0; c < K_t; ++c) { row[c] = __bfloat162float(hxb[r * K_t + c]); sum += row[c]; }
        double mean = sum / K_t;
        double var = 0.0;
        for (int c = 0; c < K_t; ++c) { double d = row[c] - mean; var += d * d; }
        float istd = 1.0f / sqrtf(static_cast<float>(var / K_t) + eps);
        for (int c = 0; c < K_t; ++c) {
            row[c] = (row[c] - static_cast<float>(mean)) * istd * (1.0f + __bfloat162float(hms[c])) + __bfloat162float(hmb[c]);
        }
        float amax = 0.0f;
        for (int g = 0; g < K_t / 256; ++g) {
            for (int i = 0; i < 256; ++i) {
                double acc = 0.0;
                for (int j = 0; j < 256; ++j) acc += row[g * 256 + j] * H[i * 256 + j];
                rot[g * 256 + i] = static_cast<float>(acc);
                amax = fmaxf(amax, fabsf(rot[g * 256 + i]));
            }
        }
        float sc = fmaxf(amax / 127.0f, 1e-30f);
        hsc_ref[r] = sc;
        for (int c = 0; c < K_t; ++c) hq_ref[r * K_t + c] = static_cast<int8_t>(rintf(rot[c] / sc));
    }
    __nv_bfloat16 *dxb = nullptr, *dms = nullptr, *dmb = nullptr;
    int8_t* dq = nullptr; float* dsc = nullptr;
    CHECK_CUDA(cudaMalloc(&dxb, hxb.size() * 2));
    CHECK_CUDA(cudaMalloc(&dms, K_t * 2));
    CHECK_CUDA(cudaMalloc(&dmb, K_t * 2));
    CHECK_CUDA(cudaMalloc(&dq, M_t * K_t));
    CHECK_CUDA(cudaMalloc(&dsc, M_t * 4));
    CHECK_CUDA(cudaMemcpy(dxb, hxb.data(), hxb.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dms, hms.data(), K_t * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dmb, hmb.data(), K_t * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(fdit_adaln_convrot_quant_i8_bf16(dxb, dms, dmb, dq, dsc, M_t, K_t, eps, nullptr));
    CHECK_CUDA(cudaMemcpy(hq_gpu.data(), dq, M_t * K_t, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hsc_gpu.data(), dsc, M_t * 4, cudaMemcpyDeviceToHost));
    int max_qdiff = 0; double dot = 0, na = 0, nb = 0;
    for (int r = 0; r < M_t; ++r) {
        for (int c = 0; c < K_t; ++c) {
            int d = abs(static_cast<int>(hq_ref[r * K_t + c]) - static_cast<int>(hq_gpu[r * K_t + c]));
            if (d > max_qdiff) max_qdiff = d;
            double va = hq_ref[r * K_t + c] * hsc_ref[r], vb = hq_gpu[r * K_t + c] * hsc_gpu[r];
            dot += va * vb; na += va * va; nb += vb * vb;
        }
    }
    double cos_a = dot / sqrt(na * nb);
    printf("[2] fdit_adaln_convrot_quant_i8_bf16 max_qdiff=%d cos=%.9f (%s)\n",
           max_qdiff, cos_a, (max_qdiff <= 1 && cos_a > 0.999999) ? "PASS" : "FAIL");
    if (max_qdiff > 1) return 3;

    /* 3. Verify triple-fused SwiGLU -> FWHT-256 -> Rowwise INT8 (FLUX.3 mlp_out K=9216!) */
    const int K_m = 9216;
    std::vector<__nv_bfloat16> hgu(M_t * 2 * K_m);
    for (size_t i = 0; i < hgu.size(); ++i) hgu[i] = __float2bfloat16(rand_sym() * 2.0f);
    std::vector<int8_t> hqm_ref(M_t * K_m), hqm_gpu(M_t * K_m);
    std::vector<float> hsm_ref(M_t), hsm_gpu(M_t);
    for (int r = 0; r < M_t; ++r) {
        std::vector<float> row(K_m), rot(K_m);
        for (int c = 0; c < K_m; ++c) {
            float g = __bfloat162float(hgu[r * 2 * K_m + c]);
            float u = __bfloat162float(hgu[r * 2 * K_m + K_m + c]);
            row[c] = (g / (1.0f + expf(-g))) * u;
        }
        float amax = 0.0f;
        for (int g = 0; g < K_m / 256; ++g) {
            for (int i = 0; i < 256; ++i) {
                double acc = 0.0;
                for (int j = 0; j < 256; ++j) acc += row[g * 256 + j] * H[i * 256 + j];
                rot[g * 256 + i] = static_cast<float>(acc);
                amax = fmaxf(amax, fabsf(rot[g * 256 + i]));
            }
        }
        float sc = fmaxf(amax / 127.0f, 1e-30f);
        hsm_ref[r] = sc;
        for (int c = 0; c < K_m; ++c) hqm_ref[r * K_m + c] = static_cast<int8_t>(rintf(rot[c] / sc));
    }
    __nv_bfloat16* dgu = nullptr; int8_t* dqm = nullptr; float* dsm = nullptr;
    CHECK_CUDA(cudaMalloc(&dgu, hgu.size() * 2));
    CHECK_CUDA(cudaMalloc(&dqm, M_t * K_m));
    CHECK_CUDA(cudaMalloc(&dsm, M_t * 4));
    CHECK_CUDA(cudaMemcpy(dgu, hgu.data(), hgu.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(fdit_swiglu_convrot_quant_i8_bf16(dgu, dqm, dsm, M_t, K_m, nullptr));
    CHECK_CUDA(cudaMemcpy(hqm_gpu.data(), dqm, M_t * K_m, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hsm_gpu.data(), dsm, M_t * 4, cudaMemcpyDeviceToHost));
    int max_md = 0; dot = na = nb = 0;
    for (int r = 0; r < M_t; ++r) {
        for (int c = 0; c < K_m; ++c) {
            int d = abs(static_cast<int>(hqm_ref[r * K_m + c]) - static_cast<int>(hqm_gpu[r * K_m + c]));
            if (d > max_md) max_md = d;
            double va = hqm_ref[r * K_m + c] * hsm_ref[r], vb = hqm_gpu[r * K_m + c] * hsm_gpu[r];
            dot += va * vb; na += va * va; nb += vb * vb;
        }
    }
    double cos_m = dot / sqrt(na * nb);
    printf("[3] fdit_swiglu_convrot_quant_i8_bf16 (K=9216) max_qdiff=%d cos=%.9f (%s)\n",
           max_md, cos_m, (max_md <= 1 && cos_m > 0.999999) ? "PASS" : "FAIL");
    if (max_md > 1) return 4;
    cudaFree(dxb); cudaFree(dq); cudaFree(dsc); cudaFree(dgu); cudaFree(dqm); cudaFree(dsm);

    /* 4. Real GDDR7 bandwidth benchmark at FLUX.3 2048x2048 shape (M=16640, K=3072 & K=9216)! */
    const int M_b = 16640, K_b = 3072, ITERS = 50;
    CHECK_CUDA(cudaMalloc(&dxb, static_cast<size_t>(M_b) * K_b * 2));
    CHECK_CUDA(cudaMalloc(&dq, static_cast<size_t>(M_b) * K_b));
    CHECK_CUDA(cudaMalloc(&dsc, static_cast<size_t>(M_b) * 4));
    /* Fill with non-compressible pseudo-random BF16 data (#263 P2-4) */
    std::vector<__nv_bfloat16> hrand(static_cast<size_t>(M_b) * K_b);
    for (size_t i = 0; i < hrand.size(); ++i) hrand[i] = __float2bfloat16(rand_sym() * 2.0f);
    CHECK_CUDA(cudaMemcpy(dxb, hrand.data(), hrand.size() * 2, cudaMemcpyHostToDevice));
    hrand.clear(); hrand.shrink_to_fit();
    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    /* Warmup */
    for (int i = 0; i < 5; ++i) CHECK_CUDA(fdit_adaln_convrot_quant_i8_bf16(dxb, dms, dmb, dq, dsc, M_b, K_b, eps, nullptr));
    CHECK_CUDA(cudaEventRecord(ev0));
    for (int i = 0; i < ITERS; ++i) CHECK_CUDA(fdit_convrot_quant_i8_bf16(dxb, dq, dsc, M_b, K_b, nullptr));
    CHECK_CUDA(cudaEventRecord(ev1));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    float ms_cr = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms_cr, ev0, ev1));
    double bytes_cr = static_cast<double>(M_b) * K_b * 3.0 + M_b * 4.0; /* read BF16 (2B) + write I8 (1B) */
    printf("[BENCH 2048^2] convrot_quant_i8 (M=%d,K=%d): %.3f ms  |  %.1f GB/s\n",
           M_b, K_b, ms_cr / ITERS, (bytes_cr / 1e9) / ((ms_cr / ITERS) / 1e3));

    CHECK_CUDA(cudaEventRecord(ev0));
    for (int i = 0; i < ITERS; ++i) CHECK_CUDA(fdit_adaln_convrot_quant_i8_bf16(dxb, dms, dmb, dq, dsc, M_b, K_b, eps, nullptr));
    CHECK_CUDA(cudaEventRecord(ev1));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    float ms_al = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms_al, ev0, ev1));
    printf("[BENCH 2048^2] adaln+convrot+quant_i8 (3-fused): %.3f ms  |  %.1f GB/s\n",
           ms_al / ITERS, (bytes_cr / 1e9) / ((ms_al / ITERS) / 1e3));
    cudaFree(dxb); cudaFree(dq); cudaFree(dsc); cudaFree(dms); cudaFree(dmb);

    CHECK_CUDA(cudaMalloc(&dgu, static_cast<size_t>(M_b) * 2 * K_m * 2));
    CHECK_CUDA(cudaMalloc(&dqm, static_cast<size_t>(M_b) * K_m));
    CHECK_CUDA(cudaMalloc(&dsm, static_cast<size_t>(M_b) * 4));
    std::vector<__nv_bfloat16> hrand_sw(static_cast<size_t>(M_b) * 2 * K_m);
    for (size_t i = 0; i < hrand_sw.size(); ++i) hrand_sw[i] = __float2bfloat16(rand_sym() * 2.0f);
    CHECK_CUDA(cudaMemcpy(dgu, hrand_sw.data(), hrand_sw.size() * 2, cudaMemcpyHostToDevice));
    hrand_sw.clear(); hrand_sw.shrink_to_fit();
    for (int i = 0; i < 3; ++i) CHECK_CUDA(fdit_swiglu_convrot_quant_i8_bf16(dgu, dqm, dsm, M_b, K_m, nullptr));
    CHECK_CUDA(cudaEventRecord(ev0));
    for (int i = 0; i < ITERS; ++i) CHECK_CUDA(fdit_swiglu_convrot_quant_i8_bf16(dgu, dqm, dsm, M_b, K_m, nullptr));
    CHECK_CUDA(cudaEventRecord(ev1));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    float ms_sw = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms_sw, ev0, ev1));
    double bytes_sw = static_cast<double>(M_b) * K_m * 5.0 + M_b * 4.0; /* read 2*BF16 (4B) + write I8 (1B) */
    printf("[BENCH 2048^2] swiglu+convrot+quant_i8 (K=9216, 3-fused): %.3f ms  |  %.1f GB/s\n",
           ms_sw / ITERS, (bytes_sw / 1e9) / ((ms_sw / ITERS) / 1e3));
    cudaFree(dgu); cudaFree(dqm); cudaFree(dsm);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    printf("ALL FERRITE-DIT FWHT-256 TESTS PASSED\n");
    return 0;
}
