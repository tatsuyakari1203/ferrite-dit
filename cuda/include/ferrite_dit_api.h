#ifndef FERRITE_DIT_API_H
#define FERRITE_DIT_API_H

#include <stdint.h>
#include <cuda_runtime.h>

#ifdef _WIN32
  #ifdef FERRITE_DIT_BUILD_DLL
    #define FDIT_API __declspec(dllexport)
  #else
    #define FDIT_API __declspec(dllimport)
  #endif
#else
  #define FDIT_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Portable Windows + Linux C ABI for Ferrite-DiT Phase B kernels.
 * Supports Ampere (sm_86: RTX 3060 8GB/12GB) through Blackwell (sm_120: RTX 5060 Ti 16GB).
 * All pointers to BF16/I8 matrices must be 16-byte aligned; K must be a positive multiple of 256.
 * Regular Hadamard basis: H_256 = H_4^{kron 4} / 16 where H_4 = J_4 - 2*anti_diag(I_4).
 */

/* Fused BF16 [M, K] -> Regular FWHT-256 -> Rowwise symmetric INT8 [M, K] + F32 scale [M]. */
FDIT_API cudaError_t fdit_convrot_quant_i8_bf16(
    const void* x_bf16,
    int8_t* q_out,
    float* scale_out,
    int32_t M,
    int32_t K,
    cudaStream_t stream);

/* Triple-fused AdaLN (LayerNorm(x, eps)*(1+scale)+shift) -> Regular FWHT-256 -> Rowwise INT8.
 * Eliminates 2 full [M, K] HBM roundtrips per DiT block (86 passes/step on FLUX.3!). */
FDIT_API cudaError_t fdit_adaln_convrot_quant_i8_bf16(
    const void* x_bf16,
    const void* mod_scale_bf16,  /* [K] */
    const void* mod_shift_bf16,  /* [K] */
    int8_t* q_out,               /* [M, K] */
    float* scale_out,            /* [M] */
    int32_t M,
    int32_t K,
    float eps,
    cudaStream_t stream);

/* Triple-fused SwiGLU (silu(gate)*up) -> Regular FWHT-256 -> Rowwise INT8 for mlp_out.
 * Input x_bf16 has shape [M, 2*K] ([gate | up] halves per row); output q_out is [M, K]. */
FDIT_API cudaError_t fdit_swiglu_convrot_quant_i8_bf16(
    const void* x_gate_up_bf16,  /* [M, 2*K] */
    int8_t* q_out,               /* [M, K] */
    float* scale_out,            /* [M] */
    int32_t M,
    int32_t K,
    cudaStream_t stream);

/* Portable float32 regular FWHT-256 test/utility kernel (for LoRA A_rot folding on GPU!). */
FDIT_API cudaError_t fdit_fwht256_f32(
    const float* x_in,
    float* y_out,
    int32_t M,
    int32_t K,
    cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif /* FERRITE_DIT_API_H */
