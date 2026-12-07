#ifndef FERRITE_DIT_LORA_FOLD_H
#define FERRITE_DIT_LORA_FOLD_H

/*
 * Ferrite-DiT Phase S0-c -- Standalone C++17/CUDA ConvRot In-App LoRA Folder.
 *
 * Algebraic Regular-Hadamard LoRA folding for FLUX.2 (Klein 4B/9B) and FLUX.3
 * INT8 ConvRot safetensors checkpoints (zero Python / zero PyTorch dependencies):
 *
 *   H_4 = [[ 1,  1,  1, -1],
 *          [ 1,  1, -1,  1],
 *          [ 1, -1,  1,  1],
 *          [-1,  1,  1,  1]]
 *   H_{4^m} = H_4^{kron m} / sqrt(4^m)    (for group_size=256: m=4, div by 16.0)
 *
 * Since H is symmetric orthogonal (H^T = H, H^2 = I):
 *   (W + sum_i s_i * B_i @ A_i) @ H^T = W_rot + sum_i s_i * B_i @ (A_i @ H^T)
 *
 * Streams 1 tensor / row-tile at a time (< 512 MiB peak VRAM, works on 4 GB GPUs),
 * preserves all unmodified base tensors and raw __metadata__ JSON bit-identically,
 * and writes atomically via temp file + rename (MoveFileExW on Windows).
 *
 * Portable C ABI: Windows MSVC /W4 (.dll) and Linux GCC/Clang (.so) clean.
 */

#include <stddef.h>
#include <stdint.h>

#ifndef FDIT_API
  #ifdef _WIN32
    #ifdef FERRITE_DIT_BUILD_DLL
      #define FDIT_API __declspec(dllexport)
    #else
      #define FDIT_API __declspec(dllimport)
    #endif
  #else
    #define FDIT_API __attribute__((visibility("default")))
  #endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Rounding modes for INT8 re-quantization after folding LoRA deltas. */
#define FDIT_LORA_ROUND_RTN        0  /* Round-to-nearest-even (deterministic). */
#define FDIT_LORA_ROUND_STOCHASTIC 1  /* Deterministic seeded stochastic rounding (default). */

/* Status / error codes returned by fdit_lora_* functions. */
#define FDIT_LORA_OK               0
#define FDIT_LORA_ERR_INVALID_ARG -1
#define FDIT_LORA_ERR_IO          -2
#define FDIT_LORA_ERR_PARSE       -3
#define FDIT_LORA_ERR_UNMAPPED    -4
#define FDIT_LORA_ERR_SHAPE       -5
#define FDIT_LORA_ERR_CUDA        -6
#define FDIT_LORA_ERR_OOM         -7

/* Optional per-tensor progress callback invoked on the calling thread. */
typedef void (*FditLoraProgressCb)(int done, int total, const char* key, void* user);

/* Folding configuration (pass NULL for defaults, or initialize via fdit_lora_fold_options_default). */
typedef struct FditLoraFoldOptions {
    int32_t rounding_mode;   /* FDIT_LORA_ROUND_STOCHASTIC (1, default) or FDIT_LORA_ROUND_RTN (0). */
    uint32_t seed;           /* 0 = deterministic per-key CRC32 seed; non-zero XOR-mixes with key seed. */
    int32_t allow_unmapped;  /* 0 = fail-closed on unmapped LoRA keys (default); != 0 = skip & count. */
    int32_t verify_all_i8;   /* 0 = verify sampled subset (first 8 + every 24th); != 0 = verify all I8. */
    int32_t force_cpu;       /* 0 = CUDA cuBLASLt + fdit_fwht256_f32 (default); != 0 = CPU-only fallback. */
    int32_t num_threads;     /* 0 = auto (clamped to 1..16 CPU worker threads). */
    size_t max_tile_bytes;   /* 0 = default 16 MiB delta tile (keeps VRAM well under 512 MiB). */
} FditLoraFoldOptions;

/* Summary statistics and diagnostic message populated by fdit_lora_fold_convrot. */
typedef struct FditLoraFoldStats {
    int32_t mapped_count;        /* Number of LoRA adapter modules mapped & applied. */
    int32_t unmapped_count;      /* Number of unmapped LoRA adapter modules encountered. */
    int32_t i8_layers_folded;    /* Base INT8 ConvRot/linear weight tensors modified. */
    int32_t bf16_layers_folded;  /* Base floating-point (BF16/F16/F32) weight tensors modified. */
    int32_t total_base_tensors;  /* Total tensor entries in the base/output checkpoint. */
    int32_t verified_i8_layers;  /* Number of folded INT8 layers included in cosine/norm metrics. */
    double min_cos;              /* Minimum cosine(w_rec, w_rot) over verified INT8 layers (1.0 if none). */
    double mean_delta_rel_norm;  /* Mean ||delta||_F / ||w_base||_F over verified INT8 layers. */
    double max_rel_frob_err;     /* Max ||w_rec - w_rot||_F / ||w_rot||_F over verified INT8 layers. */
    double elapsed_ms;           /* End-to-end wall-clock milliseconds (incl. atomic disk write). */
    uint64_t out_size_bytes;     /* Final output .safetensors file size in bytes (0 on failure). */
    size_t peak_vram_bytes;      /* Peak device bytes allocated by the folder (cudaMalloc). */
    char error_msg[256];         /* NUL-terminated error message on non-zero return, else empty. */
} FditLoraFoldStats;

/* Populate opts with safe defaults (stochastic rounding, fail-closed unmapped, CUDA auto, 16 MiB tile). */
FDIT_API void fdit_lora_fold_options_default(FditLoraFoldOptions* opts);

/* Parse "path/to/lora.safetensors[:strength]" into (out_path, out_strength).
 * Windows drive-letter safe (e.g. "C:\\loras\\style.safetensors" -> strength 1.0f;
 * "C:\\loras\\style.safetensors:0.70" -> strength 0.70f).
 * Returns FDIT_LORA_OK (0) or FDIT_LORA_ERR_INVALID_ARG (-1). */
FDIT_API int32_t fdit_lora_parse_spec(
    const char* spec,
    char* out_path,
    size_t out_path_cap,
    float* out_strength);

/* Fast header-only compatibility check (zero GPU allocation, zero disk writes).
 * Validates all safetensors headers, LoRA pairs/dtypes/shapes, and returns mapped/unmapped counts.
 * Returns FDIT_LORA_OK on valid headers (even if *out_unmapped > 0), or negative error code. */
FDIT_API int32_t fdit_lora_fold_dry_run(
    const char* base_path,
    const char* const* lora_paths,
    const float* lora_strengths,
    int32_t lora_count,
    int32_t* out_mapped,
    int32_t* out_unmapped,
    char* err_buf,
    size_t err_cap);

/* Fold lora_count LoRA checkpoints into base_path (read-only) and write out_path atomically.
 * All paths are UTF-8 (converted via MultiByteToWideChar on Windows for Unicode safety).
 * Supports Kohya (lora_down/lora_up) and Diffusers/ai-toolkit (lora_A/lora_B) keys, optional
 * .alpha scalars, split q_proj/k_proj/v_proj and to_q/to_k/to_v projections, FLUX.2 & FLUX.3
 * single_blocks/double_blocks/transformer_blocks mappings, and BF16/FP16/FP32 LoRA dtypes.
 *
 * lora_strengths may be NULL (defaults every LoRA strength to 1.0f).
 * opts, cb, user, and out_stats may be NULL.
 * Returns FDIT_LORA_OK (0) on success, or negative FDIT_LORA_ERR_* code on failure. */
FDIT_API int32_t fdit_lora_fold_convrot(
    const char* base_path,
    const char* const* lora_paths,
    const float* lora_strengths,
    int32_t lora_count,
    const char* out_path,
    const FditLoraFoldOptions* opts,
    FditLoraProgressCb cb,
    void* user,
    FditLoraFoldStats* out_stats);

#ifdef __cplusplus
}
#endif

#endif /* FERRITE_DIT_LORA_FOLD_H */
