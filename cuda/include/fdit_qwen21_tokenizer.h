/* FD-Q21-W5d — Zero-dependency pure-C++17 (C11 ABI) Qwen2.5/Qwen3-VL byte-level BPE
 * tokenizer + Qwen-Image-2.1 chat template & vision-span packer.
 *
 * Strict C11-compatible public surface: compiles under
 *   gcc -std=c11 -Wall -Wextra -Werror -Wpedantic   (plain AND -DFDIT_API=)
 * and under C++17 on Linux GCC/Clang and Windows MSVC/clang-cl.
 *
 * Matches /home/kari/ComfyUI/comfy/text_encoders/qwen25_tokenizer/
 * (vocab.json, merges.txt, tokenizer_config.json) + qwen_image21.py bit-for-bit.
 */
#ifndef FDIT_QWEN21_TOKENIZER_H
#define FDIT_QWEN21_TOKENIZER_H

#include <stddef.h>
#include <stdint.h>

/* FDIT_API macro identical to fdit_qwen21_pipeline.h. */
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

/* ---- Return codes (0 = success, negative = error; mirrors the W2/W4 code set) ---- */
#define FDIT_Q21_TOK_OK            0
#define FDIT_Q21_TOK_ERR_ARG      -1  /* NULL pointer / out-of-range argument          */
#define FDIT_Q21_TOK_ERR_IO       -2  /* vocab.json / merges.txt missing or unreadable */
#define FDIT_Q21_TOK_ERR_FORMAT   -3  /* malformed JSON / merges / token stream        */
#define FDIT_Q21_TOK_ERR_OVERFLOW -4  /* out_ids buffer smaller than required length   */
#define FDIT_Q21_TOK_ERR_OOM      -5  /* host allocation failure                       */

/* ---- Special token constants (tokenizer_config.json & fdit_qwen3vl_te.h) ---- */
#define FDIT_Q21_TOK_ENDOFTEXT     151643 /* <|endoftext|>                            */
#define FDIT_Q21_TOK_IM_START      151644 /* <|im_start|>                             */
#define FDIT_Q21_TOK_IM_END        151645 /* <|im_end|>                               */
#define FDIT_Q21_TOK_VISION_START  151652 /* <|vision_start|>                         */
#define FDIT_Q21_TOK_VISION_END    151653 /* <|vision_end|>                           */
#define FDIT_Q21_TOK_IMAGE_PAD     151655 /* <|image_pad|>                            */

/* Opaque handle. */
typedef struct FditQwen21Tokenizer FditQwen21Tokenizer;

/* Load vocab.json + merges.txt (+ optional tokenizer_config.json) from tokenizer_dir.
 * Handles both '/' and '\\' directory separators, bounded file sizes, clean error codes,
 * zero leaks on error. Returns FDIT_Q21_TOK_OK and sets *out_tok on success. */
FDIT_API int32_t fdit_qwen21_tokenizer_load(
    const char* tokenizer_dir,
    FditQwen21Tokenizer** out_tok);

/* Release a tokenizer handle (NULL-safe). */
FDIT_API void fdit_qwen21_tokenizer_free(FditQwen21Tokenizer* tok);

/* Encode raw UTF-8 text with byte-level BPE, recognizing all special tokens
 * (<|im_start|>, <|im_end|>, <|vision_start|>, <|vision_end|>, <|image_pad|>,
 * <|endoftext|>, ...) literally WITHOUT splitting them into BPE.
 * Length-query mode: out_ids == NULL && max_out_ids == 0 writes the exact required
 * length into *out_len and returns FDIT_Q21_TOK_OK. Overflow contract: when
 * out_ids != NULL and the required length exceeds max_out_ids, the required length is
 * written to *out_len and FDIT_Q21_TOK_ERR_OVERFLOW (-4) is returned. */
FDIT_API int32_t fdit_qwen21_tokenizer_encode_raw(
    const FditQwen21Tokenizer* tok,
    const char* utf8_text,
    int32_t* out_ids,
    int32_t max_out_ids,
    int32_t* out_len);

/* Format the EXACT Qwen-Image-2.1 chat template (comfy/text_encoders/qwen_image21.py)
 * and emit ready-to-run int32 token IDs for fdit_qwen21_pipeline_run_f32:
 *   SYSTEM_PROMPT = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n"
 *   num_refs == 0: SYSTEM_PROMPT + "<|im_start|>user\n" + user_prompt + "<|im_end|>\n<|im_start|>assistant\n"
 *   num_refs > 0 (1..16, each width/height > 0): user content is prefixed with
 *     " ".join("<image{i+1}><|vision_start|>" + "<|image_pad|>"*(gh*gw) + "<|vision_end|>")
 *     using the exact W4 fdit_qwen3vl_te.cu resized vision grid. Same output/overflow
 *     contract as fdit_qwen21_tokenizer_encode_raw. */
FDIT_API int32_t fdit_qwen21_tokenizer_encode_qwen21_prompt(
    const FditQwen21Tokenizer* tok,
    const char* user_prompt_utf8,
    const int32_t* ref_widths_opt,
    const int32_t* ref_heights_opt,
    int32_t num_refs,
    int32_t* out_ids,
    int32_t max_out_ids,
    int32_t* out_len);

/* Exact W4 fdit_qwen3vl_te.cu vision-grid sizing: resize (w,h) to the nearest multiple
 * of 32 with a floor of 32 (round-half-up), then merged grid = resized/32 after the 2x2
 * spatial merge. Returns FDIT_Q21_TOK_ERR_ARG for dims <= 0 or > 8192 or NULL outputs. */
FDIT_API int32_t fdit_qwen21_tokenizer_compute_vision_grid(
    int32_t img_w,
    int32_t img_h,
    int32_t* out_merged_h,
    int32_t* out_merged_w);

#ifdef __cplusplus
}
#endif

#endif /* FDIT_QWEN21_TOKENIZER_H */
