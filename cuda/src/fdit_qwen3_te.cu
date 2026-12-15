/*
 * Ferrite-DiT Phase S0-a — Native Zero-Python Qwen3 / Llama Dense Transformer Text Encoder.
 *
 * Pure C++/CUDA implementation directly inside ferrite_dit (Apache-2.0, zero Python / PyTorch /
 * ComfyUI / llama.dll). Designed for tight co-residency with FLUX.2 / FLUX.3 DiT:
 *   - Universal shape auto-detection from .safetensors (Qwen3-4B where q_dim=4096 != hidden=2560,
 *     Qwen3-8B, Qwen3-VL text trunk, Llama / Mistral-3 with has_qk_norm=false, optional QKV bias).
 *   - Early-exit truncation: parses, loads, and runs ONLY layers 0..max_extract-1 (e.g. 0..26 for
 *     FLUX.2 Klein default {9, 18, 27} = -25.0% weights, VRAM, and latency; skips model.norm/lm_head).
 *   - Zero-VRAM CPU mmap embed_tokens (BF16, F16, FP8 E4M3, INT8 rowwise + optional Regular FWHT-256
 *     ConvRot un-rotation on GPU via fdit_fwht256_f32).
 *   - Per-layer mixed weight precision in a single checkpoint:
 *       * NVFP4 (both ComfyUI hi_first=true with load-time nibble swap & Ferrite hi_first=false;
 *                native sm_120 cuBLASLt FP4 Tensor Cores + automatic cc<120 BF16 dequant fallback)
 *       * FP8 E4M3FN (vectorized W8A16 dequant into 1 reused scratch buffer, works on sm_80..sm_120)
 *       * BF16 / FP16 (FP16 converted to BF16 at load time)
 *       * INT8 (ConvRot-256 & plain rowwise symmetric)
 *       * W4A8 ConvRot-256 (fused in-register 4-bit Lloyd-Max + FP8 g16, native sm_86 IMMA!)
 *   - Silicon-squeezed execution:
 *       * Shared input RMSNorm + activation quantization across (q, k, v) [3x fewer passes]
 *         and across (gate, up) [2x fewer passes]
 *       * Fused Residual-Add + RMSNorm (exact BF16 residual parity)
 *       * Fused per-head QKNorm + 1D split-half NeoX RoPE (0 SMEM, FP64-derived inv_freq)
 *       * Register-only mma.sync.aligned.m16n8k16 Causal GQA FlashAttention-2 (D=128, causal
 *         early exit, zero-mask K-tile skip, NaN-safe all-masked prefix handling)
 *       * Fused separate-buffer SwiGLU(gate, up) -> NVFP4 quant (zero atomicAdd, zero spill!)
 *       * Zero-copy multi-layer output packer [1, seq_len, K * H] BF16 (device or host)
 *   - Dual memory modes: RESIDENT (~1.45 GiB 4B / ~2.78 GiB 8B NVFP4) + STREAM via 2-slot
 *     DoubleBufBlockStreamer (< 200 MiB 4B / < 350 MiB 8B peak VRAM!) + unload() -> 0 B GPU VRAM.
 *
 * Portability: Win32 (MSVC /W4) + Linux (GCC/Clang -Wall -Wextra), sm_80/86/89/120, zero GNU
 * builtins, zero atomic-add, STACK:0 LOCAL:0 on every kernel.
 */
#include "ferrite_dit_api.h"
#include "fdit_pinned_ring.hpp"
#include "fdit_safetensors.hpp"

#ifdef __linux__
  #include <sys/mman.h>
  #include <unistd.h>
#endif

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
  #include <cuda_fp4.h>
  #define FDIT_Q3_HAS_NVFP4 1
#else
  #define FDIT_Q3_HAS_NVFP4 0
#endif

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <chrono>
#include <limits.h>
#include <memory>
#include <new>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr int32_t kMaxExtractLayers = 16;
constexpr int32_t kMaxSeqLen        = 65536;
constexpr int32_t kMaxRedCtas       = 256;
constexpr size_t  kAlign256         = 256u;
constexpr size_t  kLtWsBytes        = 16u * 1024u * 1024u;
constexpr float   kNvfp4E2M1Max     = 6.0f;
constexpr float   kNvfp4E4M3Max     = 448.0f;
constexpr float   kNvfp4Denom       = kNvfp4E2M1Max * kNvfp4E4M3Max; /* 2688.0f */
constexpr float   kNvfp4MinTs       = 1e-12f;

static inline size_t align_up(size_t v, size_t a = kAlign256) {
    return (v + (a - 1u)) & ~(a - 1u);
}

static inline int32_t round_up_i32(int32_t v, int32_t a) {
    return ((v + a - 1) / a) * a;
}

/* ---- Portable CPU float conversion helpers (zero GNU builtins, MSVC + GCC safe) ---- */

static inline uint16_t f32_to_bf16_rn_host(float x) {
    uint32_t u = 0;
    memcpy(&u, &x, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u); /* quiet NaN */
    }
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounding_bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

static inline float bf16_to_f32_host(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    memcpy(&f, &u, 4);
    return f;
}

static inline float f16_to_f32_host(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp  = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
    uint32_t u = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            int e = -14;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --e;
            }
            mant &= 0x03FFu;
            u = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    memcpy(&f, &u, 4);
    return f;
}

/* Exact IEEE FP8 E4M3FN byte -> FP32 (bias=7, no inf, 0x7F/0xFF = NaN -> 0.0f). */
static inline float fp8_e4m3fn_to_f32_host(uint8_t b) {
    uint32_t sign = (static_cast<uint32_t>(b) & 0x80u) << 24;
    uint32_t exp  = (static_cast<uint32_t>(b) >> 3) & 0x0Fu;
    uint32_t mant = static_cast<uint32_t>(b) & 0x07u;
    if (exp == 15u && mant == 7u) return 0.0f;
    uint32_t u = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            int e = -6;
            while ((mant & 0x08u) == 0u) {
                mant <<= 1;
                --e;
            }
            mant &= 0x07u;
            u = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 20);
        }
    } else {
        u = sign | ((exp + 120u) << 23) | (mant << 20);
    }
    float f = 0.0f;
    memcpy(&f, &u, 4);
    return f;
}

static inline void swap_nvfp4_nibbles_copy(uint8_t* dst, const uint8_t* src, size_t n_bytes) {
    size_t i = 0;
    const size_t n4 = n_bytes & ~size_t(3u);
    for (; i < n4; i += 4u) {
        uint32_t u = 0;
        memcpy(&u, src + i, 4u);
        u = ((u & 0x0F0F0F0Fu) << 4) | ((u >> 4) & 0x0F0F0F0Fu);
        memcpy(dst + i, &u, 4u);
    }
    for (; i < n_bytes; ++i) {
        uint8_t b = src[i];
        dst[i] = static_cast<uint8_t>(((b & 0x0Fu) << 4) | ((b >> 4) & 0x0Fu));
    }
}

static inline bool is_f16_bf16_f32(const std::string& dtype) {
    return dtype == "BF16" || dtype == "F16" || dtype == "F32";
}

static inline bool copy_as_bf16_host(uint16_t* dst, const uint8_t* src, const std::string& dtype, size_t n_elems) {
    if (dtype == "BF16") {
        memcpy(dst, src, n_elems * 2u);
        return true;
    }
    if (dtype == "F16") {
        for (size_t i = 0; i < n_elems; ++i) {
            uint16_t h = 0;
            memcpy(&h, src + i * 2u, 2u);
            dst[i] = f32_to_bf16_rn_host(f16_to_f32_host(h));
        }
        return true;
    }
    if (dtype == "F32") {
        for (size_t i = 0; i < n_elems; ++i) {
            float f = 0.0f;
            memcpy(&f, src + i * 4u, 4u);
            dst[i] = f32_to_bf16_rn_host(f);
        }
        return true;
    }
    return false;
}

static inline bool read_scalar_f32_host(const uint8_t* src, const std::string& dtype, size_t bytes, float& out) {
    if (dtype == "F32" && bytes == 4u) {
        memcpy(&out, src, 4u);
        return true;
    }
    if (dtype == "BF16" && bytes == 2u) {
        uint16_t b = 0;
        memcpy(&b, src, 2u);
        out = bf16_to_f32_host(b);
        return true;
    }
    if (dtype == "F16" && bytes == 2u) {
        uint16_t h = 0;
        memcpy(&h, src, 2u);
        out = f16_to_f32_host(h);
        return true;
    }
    return false;
}

static inline bool copy_as_f32_host(float* dst, const uint8_t* src, const std::string& dtype, size_t n_elems) {
    if (dtype == "F32") {
        memcpy(dst, src, n_elems * 4u);
        return true;
    }
    if (dtype == "BF16") {
        for (size_t i = 0; i < n_elems; ++i) {
            uint16_t b = 0;
            memcpy(&b, src + i * 2u, 2u);
            dst[i] = bf16_to_f32_host(b);
        }
        return true;
    }
    if (dtype == "F16") {
        for (size_t i = 0; i < n_elems; ++i) {
            uint16_t h = 0;
            memcpy(&h, src + i * 2u, 2u);
            dst[i] = f16_to_f32_host(h);
        }
        return true;
    }
    return false;
}

static inline int64_t tensor_numel(const fdit::StTensorInfo& info) {
    int64_t n = 1;
    for (int64_t d : info.shape) {
        if (d < 0) return -1;
        n *= d;
    }
    return n;
}

static inline size_t dtype_elem_bytes(const std::string& dtype) {
    if (dtype == "F32" || dtype == "I32" || dtype == "U32") return 4u;
    if (dtype == "BF16" || dtype == "F16" || dtype == "I16" || dtype == "U16") return 2u;
    if (dtype == "I8" || dtype == "U8" || dtype == "F8_E4M3" || dtype == "F8_E5M2") return 1u;
    return 0u;
}

struct ComfyQuantMeta {
    std::string format;
    bool convrot = false;
    bool full_precision_mm = false;
    int32_t convrot_groupsize = 256;
    int32_t group_size = 16;
};

static inline ComfyQuantMeta parse_comfy_quant_json(const uint8_t* ptr, size_t len) {
    ComfyQuantMeta m;
    if (!ptr || len == 0 || len > 4096u) return m;
    std::string js(reinterpret_cast<const char*>(ptr), len);
    fdit::JsonCursor cur{js.data(), js.size(), 0};
    if (!cur.consume('{')) return m;
    if (cur.consume('}')) return m;
    while (true) {
        std::string k;
        if (!cur.parse_string(k) || !cur.consume(':')) break;
        cur.skip_ws();
        if (k == "format") {
            std::string v;
            if (!cur.parse_string(v)) break;
            m.format = std::move(v);
        } else if (k == "convrot") {
            if (cur.pos + 4 <= cur.len && memcmp(cur.s + cur.pos, "true", 4) == 0) {
                m.convrot = true;
                cur.pos += 4;
            } else if (cur.pos + 5 <= cur.len && memcmp(cur.s + cur.pos, "false", 5) == 0) {
                m.convrot = false;
                cur.pos += 5;
            } else {
                if (!cur.skip_value()) break;
            }
        } else if (k == "full_precision_matrix_mult") {
            if (cur.pos + 4 <= cur.len && memcmp(cur.s + cur.pos, "true", 4) == 0) {
                m.full_precision_mm = true;
                cur.pos += 4;
            } else if (cur.pos + 5 <= cur.len && memcmp(cur.s + cur.pos, "false", 5) == 0) {
                m.full_precision_mm = false;
                cur.pos += 5;
            } else {
                if (!cur.skip_value()) break;
            }
        } else if (k == "convrot_groupsize") {
            uint64_t v = 0;
            if (cur.parse_u64(v)) m.convrot_groupsize = static_cast<int32_t>(v);
            else if (!cur.skip_value()) break;
        } else if (k == "group_size") {
            uint64_t v = 0;
            if (cur.parse_u64(v)) m.group_size = static_cast<int32_t>(v);
            else if (!cur.skip_value()) break;
        } else {
            if (!cur.skip_value()) break;
        }
        if (cur.consume('}')) break;
        if (!cur.consume(',')) break;
    }
    return m;
}

static inline float env_f32_or(const char* name, float def_val) {
    const char* s = getenv(name);
    if (!s || !s[0]) return def_val;
    char* end = nullptr;
    float v = strtof(s, &end);
    if (end == s || !isfinite(v) || !(v > 0.0f)) return def_val;
    return v;
}

/* ---- CUDA Device Helpers (Zero atomicAdd, STACK:0 LOCAL:0) ---- */

static __device__ __forceinline__ float q3_warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

static __device__ __forceinline__ float q3_warp_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

static __device__ __forceinline__ float q3_silu(float x) {
    return x / (1.0f + __expf(-x));
}

static __device__ __forceinline__ float q3_abs_finite(float x) {
    return isfinite(x) ? fabsf(x) : 0.0f;
}

static __device__ __forceinline__ float q3_fp8_e4m3_to_f32(uint8_t b) {
    __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3);
    __half h;
    memcpy(&h, &hr, sizeof(h));
    float f = __half2float(h);
    return isfinite(f) ? f : 0.0f;
}

static __device__ __forceinline__ uint8_t q3_f32_to_ue4m3_sat(float v, float* out_rounded) {
    if (!(v > 0.0f) || !isfinite(v)) {
        *out_rounded = 0.0f;
        return 0u;
    }
    if (v > kNvfp4E4M3Max) v = kNvfp4E4M3Max;
    __nv_fp8_storage_t st = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
    __half_raw hr = __nv_cvt_fp8_to_halfraw(st, __NV_E4M3);
    __half h;
    memcpy(&h, &hr, sizeof(h));
    *out_rounded = __half2float(h);
    return static_cast<uint8_t>(st);
}

static __device__ __forceinline__ uint8_t q3_cvt_f32x2_to_e2m1x2(float v0_even, float v1_odd) {
    if (!isfinite(v0_even)) v0_even = 0.0f;
    if (!isfinite(v1_odd))  v1_odd  = 0.0f;
#if FDIT_Q3_HAS_NVFP4 && (defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL))
    unsigned short storage = 0;
    asm volatile(
        "{ .reg .b8 __tmp_fp4;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 __tmp_fp4, %2, %1;\n"
        "  mov.b16 %0, {__tmp_fp4, 0}; }\n"
        : "=h"(storage)
        : "f"(v0_even), "f"(v1_odd));
    return static_cast<uint8_t>(storage & 0xFFu);
#else
    auto one = [](float x) -> uint8_t {
        uint32_t xb;
        memcpy(&xb, &x, 4);
        uint32_t sign = (xb >> 28) & 8u;
        float a = fabsf(x);
        uint32_t mag = static_cast<uint32_t>(a >  0.25f)
                     + static_cast<uint32_t>(a >= 0.75f)
                     + static_cast<uint32_t>(a >  1.25f)
                     + static_cast<uint32_t>(a >= 1.75f)
                     + static_cast<uint32_t>(a >  2.50f)
                     + static_cast<uint32_t>(a >= 3.50f)
                     + static_cast<uint32_t>(a >  5.00f);
        return static_cast<uint8_t>(sign | mag);
    };
    return static_cast<uint8_t>(one(v0_even) | (one(v1_odd) << 4));
#endif
}

/* Branchless E2M1 nibble (0..15) -> FP32 (zero local/stack array!). */
static __device__ __forceinline__ float q3_e2m1_nib_to_f32(uint32_t nib) {
    uint32_t m = nib & 7u;
    float mag = (m == 0u) ? 0.0f
              : (m == 1u) ? 0.5f
              : (m == 2u) ? 1.0f
              : (m == 3u) ? 1.5f
              : (m == 4u) ? 2.0f
              : (m == 5u) ? 3.0f
              : (m == 6u) ? 4.0f
                          : 6.0f;
    return (nib & 8u) ? -mag : mag;
}

static __device__ __forceinline__ size_t q3_swizzle_bscale_idx(int32_t r, int32_t c, int32_t n_col_blocks) {
    size_t rb     = static_cast<size_t>(r >> 7);
    size_t r_in   = static_cast<size_t>(r & 127);
    size_t cb     = static_cast<size_t>(c >> 2);
    size_t c_in   = static_cast<size_t>(c & 3);
    size_t r_sub  = r_in >> 5;
    size_t r_lane = r_in & 31;
    size_t blk    = rb * static_cast<size_t>(n_col_blocks) + cb;
    return (blk << 9) + (r_lane << 4) + (r_sub << 2) + c_in;
}

static __device__ __forceinline__ uint32_t q3_pack_bf16x2(float f0, float f1) {
    __nv_bfloat162 h = __floats2bfloat162_rn(f0, f1);
    uint32_t u;
    memcpy(&u, &h, 4);
    return u;
}

static __device__ __forceinline__ float2 q3_unpack_bf16x2(uint32_t u) {
    __nv_bfloat162 h;
    memcpy(&h, &u, 4);
    return __bfloat1622float2(h);
}

static __device__ __forceinline__ uint32_t q3_load_bf16x2(const __nv_bfloat16* p) {
    uint32_t u;
    memcpy(&u, p, 4);
    return u;
}

static __device__ __forceinline__ uint32_t q3_pack_two_bf16(__nv_bfloat16 a, __nv_bfloat16 b) {
    uint16_t ua, ub;
    memcpy(&ua, &a, 2);
    memcpy(&ub, &b, 2);
    return static_cast<uint32_t>(ua) | (static_cast<uint32_t>(ub) << 16);
}

static __device__ __forceinline__ void q3_mma_m16n8k16_bf16(
    float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4])
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
#else
    (void)a; (void)b;
    d[0] = c[0]; d[1] = c[1]; d[2] = c[2]; d[3] = c[3];
#endif
}

/* ---- FD-W32j Zero-Materialization Pure-PTX W8A16 FP8 GEMM SoL helpers ---- */

/* Register-only lossless FP8x2 -> BF16x2 helper. NaN handling is the CALLER's job (the SWAR
 * mask in q3_fp8x4_to_bf16x4 zeroes every E4M3FN NaN lane before this runs), so the duplicate
 * per-byte NaN if() is stripped here; every finite E4M3FN value converts losslessly into BF16. */
static __device__ __forceinline__ uint32_t q3_fp8x2_to_bf16x2(uint16_t pair) {
    __nv_fp8x2_storage_t st = static_cast<__nv_fp8x2_storage_t>(pair);
    __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(st, __NV_E4M3);
    __half2 hh;
    memcpy(&hh, &h2, sizeof(hh));
    float2 f2 = __half22float2(hh);
    __nv_bfloat162 bf2 = __float22bfloat162_rn(f2);
    uint32_t out;
    memcpy(&out, &bf2, sizeof(out));
    return out;
}

/* Four packed E4M3FN bytes (p0 = bytes 0..1, p1 = bytes 2..3) -> four BF16 values (o0/o1 each
 * hold two BF16 lanes). The 4B SWAR NaN mask zeroes every lane whose magnitude bits are all
 * ones (E4M3FN NaN 0x7F/0xFF -> +0.0, exact parity with q3_fp8_e4m3_to_f32): z marks NaN lanes
 * with zero bytes, y = z | 0x80.. keeps every byte >= 128 so the per-byte subtract never borrows
 * across a byte boundary, and f flags each NaN byte. Remaining lanes convert losslessly through
 * cvt.rn.f16x2.e4m3x2 inside q3_fp8x2_to_bf16x2. */
static __device__ __forceinline__ void q3_fp8x4_to_bf16x4(
    uint16_t p0, uint16_t p1, uint32_t* o0, uint32_t* o1) {
    uint32_t w = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    uint32_t z = (w & 0x7F7F7F7Fu) ^ 0x7F7F7F7Fu;        /* zero bytes mark NaN lanes */
    uint32_t y = z | 0x80808080u;                        /* borrow-free per-byte flag base */
    uint32_t f = (~(y - 0x01010101u)) & y & 0x80808080u; /* 0x80 per NaN byte */
    w &= ~((f >> 7) * 255u);                             /* SWAR NaN mask -> +0.0 lanes */
    *o0 = q3_fp8x2_to_bf16x2(static_cast<uint16_t>(w & 0xFFFFu));
    *o1 = q3_fp8x2_to_bf16x2(static_cast<uint16_t>(w >> 16));
}

/* cp.async.cg 16B global->shared issue (src_bytes < 16 zero-fills the remainder), group commit
 * and wait_group-1 helpers for the two-stage SoL GEMM pipelines (sm_80+). */
static __device__ __forceinline__ void q3_cp_async_cg_16(
    void* smem_dst, const void* gmem_src, uint32_t src_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    if (src_bytes == 16u) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                     :: "r"(s), "l"(gmem_src));
    } else {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                     :: "r"(s), "l"(gmem_src), "r"(src_bytes));
    }
#else
    (void)smem_dst; (void)gmem_src; (void)src_bytes;
#endif
}

static __device__ __forceinline__ void q3_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n");
#endif
}

static __device__ __forceinline__ void q3_cp_async_wait1() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group 1;\n");
#endif
}

/* Pure-PTX mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 (in-place FP32 accumulate).
 * Safe scalar #else fallback keeps sm < 80 compiles clean (host never dispatches there). */
static __device__ __forceinline__ void q3_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

/* ---- 1. Vectorized RMSNorm & Fused Residual-Add + RMSNorm ---- */

__global__ void q3_rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int32_t K,
    float eps)
{
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t k8 = K >> 3;

    const uint4* xr = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(row) * K);
    const uint4* wr = reinterpret_cast<const uint4*>(w);
    uint4* yr = reinterpret_cast<uint4*>(out + static_cast<int64_t>(row) * K);

    float ss = 0.0f;
    for (int32_t i = tid; i < k8; i += static_cast<int32_t>(blockDim.x)) {
        uint4 u = xr[i];
        float2 f0 = q3_unpack_bf16x2(u.x);
        float2 f1 = q3_unpack_bf16x2(u.y);
        float2 f2 = q3_unpack_bf16x2(u.z);
        float2 f3 = q3_unpack_bf16x2(u.w);
        ss = fmaf(f0.x, f0.x, ss);
        ss = fmaf(f0.y, f0.y, ss);
        ss = fmaf(f1.x, f1.x, ss);
        ss = fmaf(f1.y, f1.y, ss);
        ss = fmaf(f2.x, f2.x, ss);
        ss = fmaf(f2.y, f2.y, ss);
        ss = fmaf(f3.x, f3.x, ss);
        ss = fmaf(f3.y, f3.y, ss);
    }

    __shared__ float s_sum[8];
    ss = q3_warp_sum(ss);
    if (lane == 0) s_sum[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float acc = (lane < static_cast<int32_t>(blockDim.x >> 5)) ? s_sum[lane] : 0.0f;
        acc = q3_warp_sum(acc);
        if (lane == 0) s_sum[0] = rsqrtf(acc / static_cast<float>(K) + eps);
    }
    __syncthreads();
    const float inv_rms = s_sum[0];

    for (int32_t i = tid; i < k8; i += static_cast<int32_t>(blockDim.x)) {
        uint4 ux = xr[i];
        uint4 uw = wr[i];
        float2 x0 = q3_unpack_bf16x2(ux.x), w0 = q3_unpack_bf16x2(uw.x);
        float2 x1 = q3_unpack_bf16x2(ux.y), w1 = q3_unpack_bf16x2(uw.y);
        float2 x2 = q3_unpack_bf16x2(ux.z), w2 = q3_unpack_bf16x2(uw.z);
        float2 x3 = q3_unpack_bf16x2(ux.w), w3 = q3_unpack_bf16x2(uw.w);
        yr[i] = make_uint4(
            q3_pack_bf16x2(x0.x * inv_rms * w0.x, x0.y * inv_rms * w0.y),
            q3_pack_bf16x2(x1.x * inv_rms * w1.x, x1.y * inv_rms * w1.y),
            q3_pack_bf16x2(x2.x * inv_rms * w2.x, x2.y * inv_rms * w2.y),
            q3_pack_bf16x2(x3.x * inv_rms * w3.x, x3.y * inv_rms * w3.y));
    }
}

/* Fused in-place x = bf16(x + delta); out = rmsnorm(x, w, eps). Exact BF16 residual parity! */
__global__ void q3_res_add_rmsnorm_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int32_t K,
    float eps)
{
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t k8 = K >> 3;

    uint4* xr = reinterpret_cast<uint4*>(x + static_cast<int64_t>(row) * K);
    const uint4* dr = reinterpret_cast<const uint4*>(delta + static_cast<int64_t>(row) * K);
    const uint4* wr = reinterpret_cast<const uint4*>(w);
    uint4* yr = reinterpret_cast<uint4*>(out + static_cast<int64_t>(row) * K);

    float ss = 0.0f;
    for (int32_t i = tid; i < k8; i += static_cast<int32_t>(blockDim.x)) {
        uint4 ux = xr[i];
        uint4 ud = dr[i];
        float2 x0 = q3_unpack_bf16x2(ux.x), d0 = q3_unpack_bf16x2(ud.x);
        float2 x1 = q3_unpack_bf16x2(ux.y), d1 = q3_unpack_bf16x2(ud.y);
        float2 x2 = q3_unpack_bf16x2(ux.z), d2 = q3_unpack_bf16x2(ud.z);
        float2 x3 = q3_unpack_bf16x2(ux.w), d3 = q3_unpack_bf16x2(ud.w);
        uint4 us = make_uint4(
            q3_pack_bf16x2(x0.x + d0.x, x0.y + d0.y),
            q3_pack_bf16x2(x1.x + d1.x, x1.y + d1.y),
            q3_pack_bf16x2(x2.x + d2.x, x2.y + d2.y),
            q3_pack_bf16x2(x3.x + d3.x, x3.y + d3.y));
        xr[i] = us;
        float2 s0 = q3_unpack_bf16x2(us.x);
        float2 s1 = q3_unpack_bf16x2(us.y);
        float2 s2 = q3_unpack_bf16x2(us.z);
        float2 s3 = q3_unpack_bf16x2(us.w);
        ss = fmaf(s0.x, s0.x, ss);
        ss = fmaf(s0.y, s0.y, ss);
        ss = fmaf(s1.x, s1.x, ss);
        ss = fmaf(s1.y, s1.y, ss);
        ss = fmaf(s2.x, s2.x, ss);
        ss = fmaf(s2.y, s2.y, ss);
        ss = fmaf(s3.x, s3.x, ss);
        ss = fmaf(s3.y, s3.y, ss);
    }

    __shared__ float s_sum[8];
    ss = q3_warp_sum(ss);
    if (lane == 0) s_sum[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float acc = (lane < static_cast<int32_t>(blockDim.x >> 5)) ? s_sum[lane] : 0.0f;
        acc = q3_warp_sum(acc);
        if (lane == 0) s_sum[0] = rsqrtf(acc / static_cast<float>(K) + eps);
    }
    __syncthreads();
    const float inv_rms = s_sum[0];

    for (int32_t i = tid; i < k8; i += static_cast<int32_t>(blockDim.x)) {
        uint4 ux = xr[i];
        uint4 uw = wr[i];
        float2 x0 = q3_unpack_bf16x2(ux.x), w0 = q3_unpack_bf16x2(uw.x);
        float2 x1 = q3_unpack_bf16x2(ux.y), w1 = q3_unpack_bf16x2(uw.y);
        float2 x2 = q3_unpack_bf16x2(ux.z), w2 = q3_unpack_bf16x2(uw.z);
        float2 x3 = q3_unpack_bf16x2(ux.w), w3 = q3_unpack_bf16x2(uw.w);
        yr[i] = make_uint4(
            q3_pack_bf16x2(x0.x * inv_rms * w0.x, x0.y * inv_rms * w0.y),
            q3_pack_bf16x2(x1.x * inv_rms * w1.x, x1.y * inv_rms * w1.y),
            q3_pack_bf16x2(x2.x * inv_rms * w2.x, x2.y * inv_rms * w2.y),
            q3_pack_bf16x2(x3.x * inv_rms * w3.x, x3.y * inv_rms * w3.y));
    }
}

/* ---- 2. Fused per-head QKNorm (optional) + 1D Split-Half NeoX RoPE (D=128, 0 SMEM!) ---- */
/* Single launch processes BOTH Q [M, q_heads*128] and K [M, kv_heads*128]. */
__global__ void q3_qknorm_rope_neox_bf16_kernel(
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ q_norm_w, /* nullable (Llama/Mistral-3) */
    const __nv_bfloat16* __restrict__ k_norm_w, /* nullable */
    const float* __restrict__ inv_freq,         /* [64], FP64-derived */
    const float* __restrict__ pos_ids,          /* nullable: [M], custom RoPE position per token */
    int32_t M,
    int32_t q_heads,
    int32_t kv_heads,
    float eps)
{
    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t tok   = static_cast<int32_t>(blockIdx.x);
    const int32_t h_idx = static_cast<int32_t>(blockIdx.y) * 4 + warp;
    if (tok >= M || h_idx >= q_heads + kv_heads) return;

    __nv_bfloat16* ptr = nullptr;
    const __nv_bfloat16* nw = nullptr;
    if (h_idx < q_heads) {
        ptr = q + static_cast<int64_t>(tok) * (q_heads * 128) + h_idx * 128;
        nw = q_norm_w;
    } else {
        int32_t kh = h_idx - q_heads;
        ptr = k + static_cast<int64_t>(tok) * (kv_heads * 128) + kh * 128;
        nw = k_norm_w;
    }

    /* Coalesced loads of split-half pairs: (lane, lane+64) and (lane+32, lane+96). */
    float x0 = __bfloat162float(ptr[lane]);
    float x1 = __bfloat162float(ptr[lane + 32]);
    float x2 = __bfloat162float(ptr[lane + 64]);
    float x3 = __bfloat162float(ptr[lane + 96]);

    if (nw != nullptr) {
        float ss = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, x3 * x3)));
        ss = q3_warp_sum(ss);
        float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
        x0 = __bfloat162float(__float2bfloat16_rn(x0 * inv * __bfloat162float(nw[lane])));
        x1 = __bfloat162float(__float2bfloat16_rn(x1 * inv * __bfloat162float(nw[lane + 32])));
        x2 = __bfloat162float(__float2bfloat16_rn(x2 * inv * __bfloat162float(nw[lane + 64])));
        x3 = __bfloat162float(__float2bfloat16_rn(x3 * inv * __bfloat162float(nw[lane + 96])));
    }

    const float pos = (pos_ids != nullptr) ? pos_ids[tok] : static_cast<float>(tok);
    float sn0 = 0.0f, cs0 = 1.0f, sn1 = 0.0f, cs1 = 1.0f;
    __sincosf(pos * inv_freq[lane], &sn0, &cs0);
    __sincosf(pos * inv_freq[lane + 32], &sn1, &cs1);

    ptr[lane]      = __float2bfloat16_rn(x0 * cs0 - x2 * sn0);
    ptr[lane + 64] = __float2bfloat16_rn(x2 * cs0 + x0 * sn0);
    ptr[lane + 32] = __float2bfloat16_rn(x1 * cs1 - x3 * sn1);
    ptr[lane + 96] = __float2bfloat16_rn(x3 * cs1 + x1 * sn1);
}

/* ---- 3. Register-Only mma.sync.m16n8k16 Causal GQA FlashAttention-2 (D=128) ----
 * Grid: (ceil(M / 64), q_heads). Block: 128 threads (4 warps x 16 query rows).
 * Separate Q [M, q_heads*128], K [M, kv_heads*128], V [M, kv_heads*128], out [M, q_heads*128].
 * Features:
 *   - Exact causal mask (ki <= qi) + early exit at k_row0 >= q_row0 + 64 (~2x fewer FLOPs!)
 *   - Optional attn_mask[ki] != 0 with uniform warp-ballot zero-mask K-tile skip (~3-4x on padded 512!)
 *   - Right-padded output rows attend to valid prefix tokens (matching ComfyUI/PyTorch!)
 *   - All-masked prefix rows safely emit 0.0f (zero NaN!)
 * SMEM = s_k[64][136] + s_v[64][136] + s_mask[64] + s_any = 34,884 B (< 48 KiB -> 2 CTAs/SM!).
 */
constexpr int kQ3FA_Br = 64;
constexpr int kQ3FA_Bc = 64;
constexpr int kQ3FA_D  = 128;
constexpr int kQ3FA_LD = 136;

__global__ void __launch_bounds__(128, 2)
q3_causal_gqa_flash_attn_bf16_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const uint8_t* __restrict__ attn_mask, /* nullable: [M], 1=valid key, 0=masked */
    __nv_bfloat16* __restrict__ out,
    int32_t M,
    int32_t q_heads,
    int32_t kv_heads)
{
    const int32_t q_blk = static_cast<int32_t>(blockIdx.x);
    const int32_t qh    = static_cast<int32_t>(blockIdx.y);
    const int32_t gqa   = q_heads / kv_heads;
    const int32_t kvh   = qh / gqa;
    const int32_t tid   = static_cast<int32_t>(threadIdx.x);
    const int32_t warp  = tid >> 5;
    const int32_t lane  = tid & 31;
    const int32_t g     = lane >> 2;        /* 0..7 */
    const int32_t t     = (lane & 3) << 1;  /* 0, 2, 4, 6 */

    const int32_t q_dim  = q_heads * kQ3FA_D;
    const int32_t kv_dim = kv_heads * kQ3FA_D;
    const int32_t q_row0 = q_blk * kQ3FA_Br;
    const float scale_log2 = 0.08838834764831844f * 1.4426950408889634f; /* rsqrt(128) * log2(e) */

    __shared__ __align__(16) __nv_bfloat16 s_k[kQ3FA_Bc][kQ3FA_LD];
    __shared__ __align__(16) __nv_bfloat16 s_v[kQ3FA_Bc][kQ3FA_LD];
    __shared__ uint8_t s_mask[kQ3FA_Bc];
    __shared__ uint32_t s_any_valid;

    /* 1. Load Q[64, 128] into registers once via s_k. */
    for (int i = tid; i < (kQ3FA_Br * kQ3FA_D) / 8; i += 128) {
        int r = i >> 4;
        int c = (i & 15) << 3;
        int gr = q_row0 + r;
        uint4 qv = (gr < M)
            ? *reinterpret_cast<const uint4*>(q + static_cast<int64_t>(gr) * q_dim + qh * kQ3FA_D + c)
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&s_k[r][c]) = qv;
    }
    __syncthreads();

    uint32_t q_reg[8][4];
    const int wr0 = warp * 16 + g;
    const int wr1 = wr0 + 8;
    #pragma unroll
    for (int kd = 0; kd < 8; ++kd) {
        int c0 = kd * 16 + t;
        q_reg[kd][0] = q3_load_bf16x2(&s_k[wr0][c0]);
        q_reg[kd][1] = q3_load_bf16x2(&s_k[wr1][c0]);
        q_reg[kd][2] = q3_load_bf16x2(&s_k[wr0][c0 + 8]);
        q_reg[kd][3] = q3_load_bf16x2(&s_k[wr1][c0 + 8]);
    }
    __syncthreads();

    /* 2. Accumulator O[16, 128] strictly in FP32 registers. */
    float o_reg[16][4];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        o_reg[j][0] = 0.0f; o_reg[j][1] = 0.0f; o_reg[j][2] = 0.0f; o_reg[j][3] = 0.0f;
    }
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f,      l1 = 0.0f;

    const int32_t gr0 = q_row0 + wr0;
    const int32_t gr1 = q_row0 + wr1;
    const int32_t max_k = (q_row0 + kQ3FA_Br < M) ? (q_row0 + kQ3FA_Br) : M;
    const int32_t num_ktiles = (max_k + kQ3FA_Bc - 1) / kQ3FA_Bc;

    for (int32_t kt = 0; kt < num_ktiles; ++kt) {
        const int32_t k_row0 = kt * kQ3FA_Bc;

        if (attn_mask != nullptr) {
            if (tid < kQ3FA_Bc) {
                int32_t gr = k_row0 + tid;
                s_mask[tid] = (gr < M && attn_mask[gr] != 0u) ? 1u : 0u;
            }
            __syncthreads();
            if (warp == 0) {
                uint32_t b0 = __ballot_sync(0xffffffffu, s_mask[lane] != 0u);
                uint32_t b1 = __ballot_sync(0xffffffffu, s_mask[lane + 32] != 0u);
                if (lane == 0) s_any_valid = (b0 | b1);
            }
            __syncthreads();
            if (s_any_valid == 0u) continue;
        }

        for (int i = tid; i < (kQ3FA_Bc * kQ3FA_D) / 8; i += 128) {
            int r = i >> 4;
            int c = (i & 15) << 3;
            int gr = k_row0 + r;
            uint4 kv = make_uint4(0u, 0u, 0u, 0u);
            uint4 vv = make_uint4(0u, 0u, 0u, 0u);
            if (gr < M && (attn_mask == nullptr || s_mask[r] != 0u)) {
                int64_t off = static_cast<int64_t>(gr) * kv_dim + kvh * kQ3FA_D + c;
                kv = *reinterpret_cast<const uint4*>(k + off);
                vv = *reinterpret_cast<const uint4*>(v + off);
            }
            *reinterpret_cast<uint4*>(&s_k[r][c]) = kv;
            *reinterpret_cast<uint4*>(&s_v[r][c]) = vv;
        }
        __syncthreads();

        /* S[16, 64] = Q[16, 128] @ K^T[128, 64] */
        float s_reg[8][4];
        #pragma unroll
        for (int jb = 0; jb < 8; ++jb) {
            s_reg[jb][0] = 0.0f; s_reg[jb][1] = 0.0f; s_reg[jb][2] = 0.0f; s_reg[jb][3] = 0.0f;
            int kr = jb * 8 + g;
            #pragma unroll
            for (int kd = 0; kd < 8; ++kd) {
                int kc = kd * 16 + t;
                uint32_t kb[2];
                kb[0] = q3_load_bf16x2(&s_k[kr][kc]);
                kb[1] = q3_load_bf16x2(&s_k[kr][kc + 8]);
                q3_mma_m16n8k16_bf16(s_reg[jb], q_reg[kd], kb, s_reg[jb]);
            }
        }

        /* Apply causal (ki <= qi) + optional attn_mask[ki] and compute quad rowmax. */
        float rm0 = -INFINITY, rm1 = -INFINITY;
        const bool is_diag = (k_row0 + kQ3FA_Bc > q_row0);
        #pragma unroll
        for (int jb = 0; jb < 8; ++jb) {
            int lc_a = jb * 8 + t;
            int lc_b = lc_a + 1;
            int c_a = k_row0 + lc_a;
            int c_b = c_a + 1;
            bool ma = (c_a < M) && (attn_mask == nullptr || s_mask[lc_a] != 0u);
            bool mb = (c_b < M) && (attn_mask == nullptr || s_mask[lc_b] != 0u);
            bool v0a_ok = ma && (!is_diag || c_a <= gr0);
            bool v0b_ok = mb && (!is_diag || c_b <= gr0);
            bool v1a_ok = ma && (!is_diag || c_a <= gr1);
            bool v1b_ok = mb && (!is_diag || c_b <= gr1);
            float v0a = v0a_ok ? (s_reg[jb][0] * scale_log2) : -INFINITY;
            float v0b = v0b_ok ? (s_reg[jb][1] * scale_log2) : -INFINITY;
            float v1a = v1a_ok ? (s_reg[jb][2] * scale_log2) : -INFINITY;
            float v1b = v1b_ok ? (s_reg[jb][3] * scale_log2) : -INFINITY;
            s_reg[jb][0] = v0a; s_reg[jb][1] = v0b; s_reg[jb][2] = v1a; s_reg[jb][3] = v1b;
            rm0 = fmaxf(rm0, fmaxf(v0a, v0b));
            rm1 = fmaxf(rm1, fmaxf(v1a, v1b));
        }
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

        float m0_new = fmaxf(m0, rm0);
        float m1_new = fmaxf(m1, rm1);
        float a0 = (isfinite(m0) && isfinite(m0_new)) ? exp2f(m0 - m0_new) : 0.0f;
        float a1 = (isfinite(m1) && isfinite(m1_new)) ? exp2f(m1 - m1_new) : 0.0f;
        m0 = m0_new;
        m1 = m1_new;

        if (kt > 0) {
            #pragma unroll
            for (int od = 0; od < 16; ++od) {
                o_reg[od][0] *= a0; o_reg[od][1] *= a0;
                o_reg[od][2] *= a1; o_reg[od][3] *= a1;
            }
        }

        float ps0 = 0.0f, ps1 = 0.0f;
        uint32_t p_reg[4][4];
        #pragma unroll
        for (int kp = 0; kp < 4; ++kp) {
            int j0 = kp * 2;
            int j1 = j0 + 1;
            float p00 = isfinite(s_reg[j0][0]) ? exp2f(s_reg[j0][0] - m0) : 0.0f;
            float p01 = isfinite(s_reg[j0][1]) ? exp2f(s_reg[j0][1] - m0) : 0.0f;
            float p10 = isfinite(s_reg[j0][2]) ? exp2f(s_reg[j0][2] - m1) : 0.0f;
            float p11 = isfinite(s_reg[j0][3]) ? exp2f(s_reg[j0][3] - m1) : 0.0f;
            float q00 = isfinite(s_reg[j1][0]) ? exp2f(s_reg[j1][0] - m0) : 0.0f;
            float q01 = isfinite(s_reg[j1][1]) ? exp2f(s_reg[j1][1] - m0) : 0.0f;
            float q10 = isfinite(s_reg[j1][2]) ? exp2f(s_reg[j1][2] - m1) : 0.0f;
            float q11 = isfinite(s_reg[j1][3]) ? exp2f(s_reg[j1][3] - m1) : 0.0f;
            ps0 += (p00 + p01) + (q00 + q01);
            ps1 += (p10 + p11) + (q10 + q11);
            p_reg[kp][0] = q3_pack_bf16x2(p00, p01);
            p_reg[kp][1] = q3_pack_bf16x2(p10, p11);
            p_reg[kp][2] = q3_pack_bf16x2(q00, q01);
            p_reg[kp][3] = q3_pack_bf16x2(q10, q11);
        }
        ps0 += __shfl_xor_sync(0xffffffffu, ps0, 1);
        ps0 += __shfl_xor_sync(0xffffffffu, ps0, 2);
        ps1 += __shfl_xor_sync(0xffffffffu, ps1, 1);
        ps1 += __shfl_xor_sync(0xffffffffu, ps1, 2);
        l0 = l0 * a0 + ps0;
        l1 = l1 * a1 + ps1;

        /* O[16, 128] += P[16, 64] @ V[64, 128] */
        #pragma unroll
        for (int kp = 0; kp < 4; ++kp) {
            int vr = kp * 16 + t;
            #pragma unroll
            for (int od = 0; od < 16; ++od) {
                int vc = od * 8 + g;
                uint32_t vb[2];
                vb[0] = q3_pack_two_bf16(s_v[vr][vc],     s_v[vr + 1][vc]);
                vb[1] = q3_pack_two_bf16(s_v[vr + 8][vc], s_v[vr + 9][vc]);
                q3_mma_m16n8k16_bf16(o_reg[od], p_reg[kp], vb, o_reg[od]);
            }
        }
        __syncthreads();
    }

    const float inv_l0 = (l0 > 0.0f && isfinite(l0)) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f && isfinite(l1)) ? (1.0f / l1) : 0.0f;
    #pragma unroll
    for (int od = 0; od < 16; ++od) {
        int col = qh * kQ3FA_D + od * 8 + t;
        if (gr0 < M) {
            uint32_t u0 = q3_pack_bf16x2(o_reg[od][0] * inv_l0, o_reg[od][1] * inv_l0);
            memcpy(out + static_cast<int64_t>(gr0) * q_dim + col, &u0, 4);
        }
        if (gr1 < M) {
            uint32_t u1 = q3_pack_bf16x2(o_reg[od][2] * inv_l1, o_reg[od][3] * inv_l1);
            memcpy(out + static_cast<int64_t>(gr1) * q_dim + col, &u1, 4);
        }
    }
}

/* ---- 4. SwiGLU & Zero-Atomic Fused Separate-Buffer SwiGLU -> NVFP4 Quant ---- */

__global__ void q3_swiglu_mul_inplace_bf16_kernel(
    __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    int64_t n_vec8)
{
    uint4* g4 = reinterpret_cast<uint4*>(gate);
    const uint4* u4 = reinterpret_cast<const uint4*>(up);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_vec8; i += stride) {
        uint4 gv = g4[i];
        uint4 uv = u4[i];
        float2 g0 = q3_unpack_bf16x2(gv.x), p0 = q3_unpack_bf16x2(uv.x);
        float2 g1 = q3_unpack_bf16x2(gv.y), p1 = q3_unpack_bf16x2(uv.y);
        float2 g2 = q3_unpack_bf16x2(gv.z), p2 = q3_unpack_bf16x2(uv.z);
        float2 g3 = q3_unpack_bf16x2(gv.w), p3 = q3_unpack_bf16x2(uv.w);
        g4[i] = make_uint4(
            q3_pack_bf16x2(q3_silu(g0.x) * p0.x, q3_silu(g0.y) * p0.y),
            q3_pack_bf16x2(q3_silu(g1.x) * p1.x, q3_silu(g1.y) * p1.y),
            q3_pack_bf16x2(q3_silu(g2.x) * p2.x, q3_silu(g2.y) * p2.y),
            q3_pack_bf16x2(q3_silu(g3.x) * p3.x, q3_silu(g3.y) * p3.y));
    }
}

/* Stage 1 (zero atomics!): each CTA reduces its grid-stride slice to d_cta_max[blockIdx.x]. */
__global__ void q3_swiglu_sep_absmax_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    const __nv_bfloat16* __restrict__ inv_s, /* nullable [K] */
    float* __restrict__ d_cta_max,
    int32_t M,
    int32_t K)
{
    const int32_t k8 = K >> 3;
    const int64_t total = static_cast<int64_t>(M) * k8;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const uint4* g4 = reinterpret_cast<const uint4*>(gate);
    const uint4* u4 = reinterpret_cast<const uint4*>(up);
    const uint4* s4 = inv_s ? reinterpret_cast<const uint4*>(inv_s) : nullptr;

    float lm = 0.0f;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride) {
        uint4 gv = g4[i];
        uint4 uv = u4[i];
        float2 g0 = q3_unpack_bf16x2(gv.x), p0 = q3_unpack_bf16x2(uv.x);
        float2 g1 = q3_unpack_bf16x2(gv.y), p1 = q3_unpack_bf16x2(uv.y);
        float2 g2 = q3_unpack_bf16x2(gv.z), p2 = q3_unpack_bf16x2(uv.z);
        float2 g3 = q3_unpack_bf16x2(gv.w), p3 = q3_unpack_bf16x2(uv.w);
        float a0 = q3_silu(g0.x) * p0.x, a1 = q3_silu(g0.y) * p0.y;
        float a2 = q3_silu(g1.x) * p1.x, a3 = q3_silu(g1.y) * p1.y;
        float a4 = q3_silu(g2.x) * p2.x, a5 = q3_silu(g2.y) * p2.y;
        float a6 = q3_silu(g3.x) * p3.x, a7 = q3_silu(g3.y) * p3.y;
        if (s4 != nullptr) {
            int32_t c8 = static_cast<int32_t>(i % k8);
            uint4 sv = s4[c8];
            float2 s0 = q3_unpack_bf16x2(sv.x);
            float2 s1 = q3_unpack_bf16x2(sv.y);
            float2 s2 = q3_unpack_bf16x2(sv.z);
            float2 s3 = q3_unpack_bf16x2(sv.w);
            a0 *= s0.x; a1 *= s0.y; a2 *= s1.x; a3 *= s1.y;
            a4 *= s2.x; a5 *= s2.y; a6 *= s3.x; a7 *= s3.y;
        }
        lm = fmaxf(lm, fmaxf(fmaxf(q3_abs_finite(a0), q3_abs_finite(a1)),
                             fmaxf(q3_abs_finite(a2), q3_abs_finite(a3))));
        lm = fmaxf(lm, fmaxf(fmaxf(q3_abs_finite(a4), q3_abs_finite(a5)),
                             fmaxf(q3_abs_finite(a6), q3_abs_finite(a7))));
    }
    __shared__ float sw[8];
    int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    lm = q3_warp_max(lm);
    if (lane == 0) sw[warp] = lm;
    __syncthreads();
    if (warp == 0) {
        float bm = (lane < static_cast<int32_t>(blockDim.x >> 5)) ? sw[lane] : 0.0f;
        bm = q3_warp_max(bm);
        if (lane == 0) d_cta_max[blockIdx.x] = bm;
    }
}

/* Stage 2 (1 CTA of 256 threads): deterministic ascending reduction -> d_tscale. */
__global__ void q3_reduce_max_to_tscale_kernel(
    const float* __restrict__ d_cta_max,
    int32_t n_ctas,
    float* __restrict__ d_tscale)
{
    int32_t tid = static_cast<int32_t>(threadIdx.x);
    float v = (tid < n_ctas) ? d_cta_max[tid] : 0.0f;
    v = q3_warp_max(v);
    __shared__ float sw[8];
    int32_t warp = tid >> 5;
    int32_t lane = tid & 31;
    if (lane == 0) sw[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float bm = (lane < 8) ? sw[lane] : 0.0f;
        bm = q3_warp_max(bm);
        if (lane == 0) {
            *d_tscale = (isfinite(bm) && bm > 0.0f) ? fmaxf(bm / kNvfp4Denom, kNvfp4MinTs) : 1.0f;
        }
    }
}

/* Stage 3: pack silu(gate)*up [* inv_s] directly to E2M1 [M_pad16, K/2] + swizzled UE4M3 [M_pad128, K/16]. */
__global__ void q3_swiglu_sep_nvfp4_quant_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    const __nv_bfloat16* __restrict__ inv_s,
    const float* __restrict__ d_tscale,
    uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ bs_out,
    int32_t M,
    int32_t M_pad16,
    int32_t M_pad128,
    int32_t K)
{
    const int32_t ng = K >> 4;
    const int32_t n_col_blocks = (ng + 3) >> 2;
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    const int32_t g = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    if (g >= ng || r >= M_pad128) return;

    const size_t bs_idx = q3_swizzle_bscale_idx(r, g, n_col_blocks);
    if (r >= M) {
        bs_out[bs_idx] = 0u;
        if (r < M_pad16) {
            *reinterpret_cast<uint2*>(q_out + (static_cast<int64_t>(r) * ng + g) * 8LL) = make_uint2(0u, 0u);
        }
        return;
    }

    float ts = *d_tscale;
    if (!isfinite(ts) || !(ts > 0.0f)) ts = 1.0f;

    const int32_t k0 = g << 4;
    const int64_t off = static_cast<int64_t>(r) * K + k0;
    uint4 ga = *reinterpret_cast<const uint4*>(gate + off);
    uint4 gb = *reinterpret_cast<const uint4*>(gate + off + 8);
    uint4 ua = *reinterpret_cast<const uint4*>(up + off);
    uint4 ub = *reinterpret_cast<const uint4*>(up + off + 8);

    auto eval_pair = [](uint32_t gw, uint32_t uw) -> float2 {
        float2 gf = q3_unpack_bf16x2(gw);
        float2 uf = q3_unpack_bf16x2(uw);
        return make_float2(q3_silu(gf.x) * uf.x, q3_silu(gf.y) * uf.y);
    };
    float2 v0 = eval_pair(ga.x, ua.x);
    float2 v1 = eval_pair(ga.y, ua.y);
    float2 v2 = eval_pair(ga.z, ua.z);
    float2 v3 = eval_pair(ga.w, ua.w);
    float2 v4 = eval_pair(gb.x, ub.x);
    float2 v5 = eval_pair(gb.y, ub.y);
    float2 v6 = eval_pair(gb.z, ub.z);
    float2 v7 = eval_pair(gb.w, ub.w);

    if (inv_s != nullptr) {
        uint4 sa = *reinterpret_cast<const uint4*>(inv_s + k0);
        uint4 sb = *reinterpret_cast<const uint4*>(inv_s + k0 + 8);
        float2 s0 = q3_unpack_bf16x2(sa.x), s1 = q3_unpack_bf16x2(sa.y);
        float2 s2 = q3_unpack_bf16x2(sa.z), s3 = q3_unpack_bf16x2(sa.w);
        float2 s4 = q3_unpack_bf16x2(sb.x), s5 = q3_unpack_bf16x2(sb.y);
        float2 s6 = q3_unpack_bf16x2(sb.z), s7 = q3_unpack_bf16x2(sb.w);
        v0.x *= s0.x; v0.y *= s0.y; v1.x *= s1.x; v1.y *= s1.y;
        v2.x *= s2.x; v2.y *= s2.y; v3.x *= s3.x; v3.y *= s3.y;
        v4.x *= s4.x; v4.y *= s4.y; v5.x *= s5.x; v5.y *= s5.y;
        v6.x *= s6.x; v6.y *= s6.y; v7.x *= s7.x; v7.y *= s7.y;
    }

    float m = fmaxf(
        fmaxf(fmaxf(q3_abs_finite(v0.x), q3_abs_finite(v0.y)), fmaxf(q3_abs_finite(v1.x), q3_abs_finite(v1.y))),
        fmaxf(fmaxf(q3_abs_finite(v2.x), q3_abs_finite(v2.y)), fmaxf(q3_abs_finite(v3.x), q3_abs_finite(v3.y))));
    m = fmaxf(m, fmaxf(
        fmaxf(fmaxf(q3_abs_finite(v4.x), q3_abs_finite(v4.y)), fmaxf(q3_abs_finite(v5.x), q3_abs_finite(v5.y))),
        fmaxf(fmaxf(q3_abs_finite(v6.x), q3_abs_finite(v6.y)), fmaxf(q3_abs_finite(v7.x), q3_abs_finite(v7.y)))));

    float bs_rnd = 0.0f;
    uint8_t bs_u8 = q3_f32_to_ue4m3_sat((m / kNvfp4E2M1Max) / ts, &bs_rnd);
    float tot = ts * bs_rnd;
    float inv = (tot > 0.0f && isfinite(tot)) ? (1.0f / tot) : 0.0f;

    uint32_t w0 = static_cast<uint32_t>(q3_cvt_f32x2_to_e2m1x2(v0.x * inv, v0.y * inv))
                | (static_cast<uint32_t>(q3_cvt_f32x2_to_e2m1x2(v1.x * inv, v1.y * inv)) << 8)
                | (static_cast<uint32_t>(q3_cvt_f32x2_to_e2m1x2(v2.x * inv, v2.y * inv)) << 16)
                | (static_cast<uint32_t>(q3_cvt_f32x2_to_e2m1x2(v3.x * inv, v3.y * inv)) << 24);
    uint32_t w1 = static_cast<uint32_t>(q3_cvt_f32x2_to_e2m1x2(v4.x * inv, v4.y * inv))
                | (static_cast<uint32_t>(q3_cvt_f32x2_to_e2m1x2(v5.x * inv, v5.y * inv)) << 8)
                | (static_cast<uint32_t>(q3_cvt_f32x2_to_e2m1x2(v6.x * inv, v6.y * inv)) << 16)
                | (static_cast<uint32_t>(q3_cvt_f32x2_to_e2m1x2(v7.x * inv, v7.y * inv)) << 24);
    *reinterpret_cast<uint2*>(q_out + (static_cast<int64_t>(r) * ng + g) * 8LL) = make_uint2(w0, w1);
    bs_out[bs_idx] = bs_u8;
}

/* ---- 5. Vectorized Weight Dequantizers (FP8 E4M3FN + cc<120 NVFP4 Fallback) ---- */

__global__ void q3_dequant_fp8_to_bf16_kernel(
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ row_scales, /* nullable -> use scalar_scale */
    float scalar_scale,
    __nv_bfloat16* __restrict__ out_bf16,
    int32_t N,
    int32_t K)
{
    const int32_t k16 = K >> 4;
    const int64_t total = static_cast<int64_t>(N) * k16;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const uint4* src = reinterpret_cast<const uint4*>(w_fp8);
    uint4* dst = reinterpret_cast<uint4*>(out_bf16);

    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        float sc = scalar_scale;
        if (row_scales != nullptr) {
            int32_t r = static_cast<int32_t>(idx / k16);
            sc = row_scales[r];
        }
        uint4 raw = src[idx];
        auto unpack4 = [sc](uint32_t u) -> uint2 {
            float f0 = q3_fp8_e4m3_to_f32(static_cast<uint8_t>(u & 0xFFu)) * sc;
            float f1 = q3_fp8_e4m3_to_f32(static_cast<uint8_t>((u >> 8) & 0xFFu)) * sc;
            float f2 = q3_fp8_e4m3_to_f32(static_cast<uint8_t>((u >> 16) & 0xFFu)) * sc;
            float f3 = q3_fp8_e4m3_to_f32(static_cast<uint8_t>((u >> 24) & 0xFFu)) * sc;
            return make_uint2(q3_pack_bf16x2(f0, f1), q3_pack_bf16x2(f2, f3));
        };
        uint2 p0 = unpack4(raw.x);
        uint2 p1 = unpack4(raw.y);
        uint2 p2 = unpack4(raw.z);
        uint2 p3 = unpack4(raw.w);
        dst[idx * 2LL + 0LL] = make_uint4(p0.x, p0.y, p1.x, p1.y);
        dst[idx * 2LL + 1LL] = make_uint4(p2.x, p2.y, p3.x, p3.y);
    }
}

/* Fallback for sm_80/86/89: dequant packed E2M1 (even=lo nibble) + swizzled UE4M3 -> BF16 [N, K]. */
__global__ void q3_dequant_nvfp4_to_bf16_kernel(
    const uint8_t* __restrict__ q_w,
    const uint8_t* __restrict__ bs_w,
    float tscale_w,
    __nv_bfloat16* __restrict__ out_bf16,
    int32_t N,
    int32_t K)
{
    const int32_t ng = K >> 4;
    const int32_t n_col_blocks = (ng + 3) >> 2;
    const int64_t total = static_cast<int64_t>(N) * ng;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const uint2* qsrc = reinterpret_cast<const uint2*>(q_w);
    uint4* dst = reinterpret_cast<uint4*>(out_bf16);

    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        int32_t r = static_cast<int32_t>(idx / ng);
        int32_t g = static_cast<int32_t>(idx - static_cast<int64_t>(r) * ng);
        uint8_t bsu = bs_w[q3_swizzle_bscale_idx(r, g, n_col_blocks)];
        float sc = q3_fp8_e4m3_to_f32(bsu) * tscale_w;
        uint2 pk = qsrc[idx];
        auto unpack_byte = [sc](uint32_t b) -> uint32_t {
            float e = q3_e2m1_nib_to_f32(b & 0x0Fu) * sc;
            float o = q3_e2m1_nib_to_f32((b >> 4) & 0x0Fu) * sc;
            return q3_pack_bf16x2(e, o);
        };
        dst[idx * 2LL + 0LL] = make_uint4(
            unpack_byte(pk.x), unpack_byte(pk.x >> 8),
            unpack_byte(pk.x >> 16), unpack_byte(pk.x >> 24));
        dst[idx * 2LL + 1LL] = make_uint4(
            unpack_byte(pk.y), unpack_byte(pk.y >> 8),
            unpack_byte(pk.y >> 16), unpack_byte(pk.y >> 24));
    }
}

/* ---- 6. Small Auxiliary Kernels (Pack, F32->BF16+Pad, Plain Rowwise INT8, Optional Bias) ---- */

__global__ void q3_pack_extract_layer_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int32_t M,
    int32_t H,
    int32_t num_extract,
    int32_t slot)
{
    const int32_t h8 = H >> 3;
    const int32_t out_h8 = h8 * num_extract;
    const int32_t col_off8 = h8 * slot;
    const int64_t total = static_cast<int64_t>(M) * h8;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const uint4* src = reinterpret_cast<const uint4*>(x);
    uint4* dst = reinterpret_cast<uint4*>(out);
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        int32_t r = static_cast<int32_t>(idx / h8);
        int32_t c = static_cast<int32_t>(idx - static_cast<int64_t>(r) * h8);
        dst[static_cast<int64_t>(r) * out_h8 + col_off8 + c] = src[idx];
    }
}

__global__ void q3_f32_to_bf16_pad_kernel(
    const float* __restrict__ src_f32,
    __nv_bfloat16* __restrict__ dst_bf16,
    int32_t M,
    int32_t M_pad16,
    int32_t H)
{
    const int32_t h4 = H >> 2;
    const int64_t total = static_cast<int64_t>(M_pad16) * h4;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const float4* sp = reinterpret_cast<const float4*>(src_f32);
    uint2* dp = reinterpret_cast<uint2*>(dst_bf16);
    const int64_t valid = static_cast<int64_t>(M) * h4;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        if (idx < valid) {
            float4 f = sp[idx];
            dp[idx] = make_uint2(q3_pack_bf16x2(f.x, f.y), q3_pack_bf16x2(f.z, f.w));
        } else {
            dp[idx] = make_uint2(0u, 0u);
        }
    }
}

__global__ void q3_quant_i8_rowwise_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    int8_t* __restrict__ q_out,
    float* __restrict__ scale_out,
    int32_t K)
{
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t k8 = K >> 3;

    const uint4* xr = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(row) * K);
    uint2* qr = reinterpret_cast<uint2*>(q_out + static_cast<int64_t>(row) * K);

    float lm = 0.0f;
    for (int32_t i = tid; i < k8; i += static_cast<int32_t>(blockDim.x)) {
        uint4 u = xr[i];
        float2 f0 = q3_unpack_bf16x2(u.x);
        float2 f1 = q3_unpack_bf16x2(u.y);
        float2 f2 = q3_unpack_bf16x2(u.z);
        float2 f3 = q3_unpack_bf16x2(u.w);
        lm = fmaxf(lm, fmaxf(fmaxf(q3_abs_finite(f0.x), q3_abs_finite(f0.y)),
                             fmaxf(q3_abs_finite(f1.x), q3_abs_finite(f1.y))));
        lm = fmaxf(lm, fmaxf(fmaxf(q3_abs_finite(f2.x), q3_abs_finite(f2.y)),
                             fmaxf(q3_abs_finite(f3.x), q3_abs_finite(f3.y))));
    }
    __shared__ float sw[8];
    lm = q3_warp_max(lm);
    if (lane == 0) sw[warp] = lm;
    __syncthreads();
    if (warp == 0) {
        float bm = (lane < static_cast<int32_t>(blockDim.x >> 5)) ? sw[lane] : 0.0f;
        bm = q3_warp_max(bm);
        if (lane == 0) {
            float sc = fmaxf(bm / 127.0f, 1e-30f);
            scale_out[row] = sc;
            sw[0] = 1.0f / sc;
        }
    }
    __syncthreads();
    const float inv = sw[0];

    auto qbyte = [inv](float f) -> uint32_t {
        float r = rintf(f * inv);
        if (r > 127.0f) r = 127.0f;
        if (r < -127.0f) r = -127.0f;
        int8_t qv = static_cast<int8_t>(static_cast<int32_t>(r));
        return static_cast<uint32_t>(static_cast<uint8_t>(qv));
    };
    for (int32_t i = tid; i < k8; i += static_cast<int32_t>(blockDim.x)) {
        uint4 u = xr[i];
        float2 f0 = q3_unpack_bf16x2(u.x);
        float2 f1 = q3_unpack_bf16x2(u.y);
        float2 f2 = q3_unpack_bf16x2(u.z);
        float2 f3 = q3_unpack_bf16x2(u.w);
        uint32_t w0 = qbyte(f0.x) | (qbyte(f0.y) << 8) | (qbyte(f1.x) << 16) | (qbyte(f1.y) << 24);
        uint32_t w1 = qbyte(f2.x) | (qbyte(f2.y) << 8) | (qbyte(f3.x) << 16) | (qbyte(f3.y) << 24);
        qr[i] = make_uint2(w0, w1);
    }
}

__global__ void q3_add_bias_bf16_kernel(
    __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ bias,
    int32_t M,
    int32_t N)
{
    const int32_t n8 = N >> 3;
    const int64_t total = static_cast<int64_t>(M) * n8;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    uint4* yp = reinterpret_cast<uint4*>(y);
    const uint4* bp = reinterpret_cast<const uint4*>(bias);
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        int32_t c = static_cast<int32_t>(idx % n8);
        uint4 yv = yp[idx];
        uint4 bv = bp[c];
        float2 y0 = q3_unpack_bf16x2(yv.x), b0 = q3_unpack_bf16x2(bv.x);
        float2 y1 = q3_unpack_bf16x2(yv.y), b1 = q3_unpack_bf16x2(bv.y);
        float2 y2 = q3_unpack_bf16x2(yv.z), b2 = q3_unpack_bf16x2(bv.z);
        float2 y3 = q3_unpack_bf16x2(yv.w), b3 = q3_unpack_bf16x2(bv.w);
        yp[idx] = make_uint4(
            q3_pack_bf16x2(y0.x + b0.x, y0.y + b0.y),
            q3_pack_bf16x2(y1.x + b1.x, y1.y + b1.y),
            q3_pack_bf16x2(y2.x + b2.x, y2.y + b2.y),
            q3_pack_bf16x2(y3.x + b3.x, y3.y + b3.y));
    }
}

__global__ void q3_mul_inv_smooth_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ inv_s,
    __nv_bfloat16* __restrict__ out,
    int32_t M,
    int32_t K)
{
    const int32_t k8 = K >> 3;
    const int64_t total = static_cast<int64_t>(M) * k8;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const uint4* xp = reinterpret_cast<const uint4*>(x);
    const uint4* sp = reinterpret_cast<const uint4*>(inv_s);
    uint4* op = reinterpret_cast<uint4*>(out);
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        int32_t c = static_cast<int32_t>(idx % k8);
        uint4 xv = xp[idx];
        uint4 sv = sp[c];
        float2 x0 = q3_unpack_bf16x2(xv.x), s0 = q3_unpack_bf16x2(sv.x);
        float2 x1 = q3_unpack_bf16x2(xv.y), s1 = q3_unpack_bf16x2(sv.y);
        float2 x2 = q3_unpack_bf16x2(xv.z), s2 = q3_unpack_bf16x2(sv.z);
        float2 x3 = q3_unpack_bf16x2(xv.w), s3 = q3_unpack_bf16x2(sv.w);
        op[idx] = make_uint4(
            q3_pack_bf16x2(x0.x * s0.x, x0.y * s0.y),
            q3_pack_bf16x2(x1.x * s1.x, x1.y * s1.y),
            q3_pack_bf16x2(x2.x * s2.x, x2.y * s2.y),
            q3_pack_bf16x2(x3.x * s3.x, x3.y * s3.y));
    }
}

/* ---- Descriptor & Packed 256B-Aligned Layer Layout ---- */

struct LinearSpec {
    int32_t fmt = FDIT_TE_DTYPE_BF16; /* FDIT_TE_DTYPE_* */
    int32_t N = 0;
    int32_t K = 0;
    bool hi_first = false;            /* ComfyUI NVFP4: even elem in high nibble -> swap on load */
    bool convrot = false;             /* INT8 / W4A8 Regular FWHT-256 */
    bool has_row_scale = false;       /* FP8 / INT8 per-row F32 [N] scale */
    bool has_inv_smooth = false;      /* Ferrite SmoothQuant or ComfyUI AWQ pre_quant_scale BF16 [K] */
    bool full_precision_mm = false;   /* ComfyUI comfy_quant full_precision_matrix_mult -> auto W4A16 */
    bool has_codebook = false;        /* W4A8 F32 [16] */
    bool has_bias = false;            /* optional BF16 [N] */
    float scalar_scale = 1.0f;        /* FP8 scalar weight_scale or NVFP4 weight_scale_2 */

    /* Source mmap keys (stored for fast unload -> reload) */
    std::string k_w;
    std::string k_s;          /* weight_scale / bscale_nvfp4 / weight_s_rel */
    std::string k_sch;        /* weight_s_channel (W4A8) */
    std::string k_cb;         /* weight_codebook (W4A8) */
    std::string k_inv_smooth; /* optional inv_smooth */
    std::string k_bias;       /* optional bias */

    /* Offsets inside contiguous packed layer block (256B aligned) */
    size_t off_w = 0,          bytes_w = 0;
    size_t off_s = 0,          bytes_s = 0;
    size_t off_sch = 0,        bytes_sch = 0;
    size_t off_cb = 0,         bytes_cb = 0;
    size_t off_inv_smooth = 0, bytes_inv_smooth = 0;
    size_t off_bias = 0,       bytes_bias = 0;
};

struct LayerSpec {
    std::string k_in_norm;
    std::string k_post_norm;
    std::string k_q_norm;
    std::string k_k_norm;

    size_t off_in_norm = 0;
    size_t off_post_norm = 0;
    size_t off_q_norm = 0;
    size_t off_k_norm = 0;
    bool has_qk_norm = false;

    LinearSpec q_proj;
    LinearSpec k_proj;
    LinearSpec v_proj;
    LinearSpec o_proj;
    LinearSpec gate_proj;
    LinearSpec up_proj;
    LinearSpec down_proj;

    size_t total_bytes = 0;
};

struct EmbedSpec {
    std::string k_w;
    std::string k_s;
    std::string w_dtype;
    std::string s_dtype;
    int32_t fmt = FDIT_TE_DTYPE_BF16;
    bool convrot = false;
    bool per_row_scale = false;
    float scalar_scale = 1.0f;
    size_t w_off = 0;
    size_t s_off = 0;
};

} /* anonymous namespace */

/* ---- FD-W32j Zero-Materialization Pure-PTX W8A16 FP8 GEMM SoL kernels (file scope!) ---- */

/* Clean 2D-grid SoL FP8 dequantizer: grid ((K/16+255)/256, N), 256 threads. Each thread owns one
 * 16-byte K-group of one weight row (zero 64-bit divisions anywhere): ONE uint4 load is split into
 * four lo/hi byte pairs, each converted by the q3_fp8x4_to_bf16x4 SWAR NaN mask + cvt.f16x2, then
 * a single FP32 scale-and-repack writes the two output uint4s (fp8->bf16 is lossless, so the
 * rounding parity with the legacy elementwise path is exact). */
static __global__ void q3_dequant_fp8_to_bf16_sol_kernel(
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ row_scales, /* nullable -> use scalar_scale */
    float scalar_scale,
    __nv_bfloat16* __restrict__ out_bf16,
    int32_t N,
    int32_t K)
{
    const int32_t r = static_cast<int32_t>(blockIdx.y);
    const int32_t g = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (r >= N || g >= (K >> 4)) return;
    const float sc = (row_scales != nullptr) ? row_scales[r] : scalar_scale;

    const uint4 raw = *reinterpret_cast<const uint4*>(
        w_fp8 + static_cast<int64_t>(r) * K + static_cast<int64_t>(g) * 16);

    auto scale_pair = [sc](uint32_t u) -> uint32_t {
        __nv_bfloat162 h; memcpy(&h, &u, 4);   /* lossless: finite E4M3FN fits BF16 exactly */
        float2 f = __bfloat1622float2(h);
        __nv_bfloat162 b = __floats2bfloat162_rn(f.x * sc, f.y * sc);
        uint32_t o; memcpy(&o, &b, 4);
        return o;
    };
    uint32_t o0, o1, o2, o3, o4, o5, o6, o7;
    q3_fp8x4_to_bf16x4(static_cast<uint16_t>(raw.x & 0xFFFFu), static_cast<uint16_t>(raw.x >> 16), &o0, &o1);
    q3_fp8x4_to_bf16x4(static_cast<uint16_t>(raw.y & 0xFFFFu), static_cast<uint16_t>(raw.y >> 16), &o2, &o3);
    q3_fp8x4_to_bf16x4(static_cast<uint16_t>(raw.z & 0xFFFFu), static_cast<uint16_t>(raw.z >> 16), &o4, &o5);
    q3_fp8x4_to_bf16x4(static_cast<uint16_t>(raw.w & 0xFFFFu), static_cast<uint16_t>(raw.w >> 16), &o6, &o7);

    uint4* dst = reinterpret_cast<uint4*>(
        out_bf16 + static_cast<int64_t>(r) * K + static_cast<int64_t>(g) * 16);
    dst[0] = make_uint4(scale_pair(o0), scale_pair(o1), scale_pair(o2), scale_pair(o3));
    dst[1] = make_uint4(scale_pair(o4), scale_pair(o5), scale_pair(o6), scale_pair(o7));
}

/* Small-M Zero-Materialization W8A16 GEMM (M <= 32): BM=16, BN=64, BK=64, 128 threads =
 * 4 warps; each warp owns a 16x16 strip (2 N-tiles of m16n8k16 = only 8 FP32 accumulators).
 * Two-stage cp.async pipeline: sA[2][16][72] BF16 + sB[2][64][80] uint8 = 14,848 B, every tile
 * moved by cp.async.cg 16B chunks (src-size zero-fill pads rows r >= M). Reads raw FP8 weights
 * directly (1 B/weight), converts via the q3_fp8x4_to_bf16x4 SWAR NaN mask + cvt.f16x2 and
 * scales ONCE in the FP32 epilogue. */
static __global__ void __launch_bounds__(128, 4)
q3_fp8_gemm_bf16_smallm_sol_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const float* __restrict__ row_scales,
    float scalar_scale,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int K)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __shared__ __align__(16) __nv_bfloat16 sA[2][16][72];
    __shared__ __align__(16) uint8_t sB[2][64][80];
    const int tid = threadIdx.x;
    const int m0 = blockIdx.y * 16;
    const int n0 = blockIdx.x * 64;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;              /* fragment group id 0..7 */
    const int t = (lane & 3) << 1;        /* fragment column offset 0,2,4,6 */

    /* One cp.async.cg stage: A [16 x 64] BF16 = one 16B chunk per thread (zero-filled when the
     * global row is past M) + W [64 x 64] uint8 = two 16B chunks per thread. */
    auto load_stage = [&](int kstep, int buf) {
        const int r = tid >> 3, c = (tid & 7) * 8;
        const int gr = m0 + r;
        q3_cp_async_cg_16(&sA[buf][r][c],
                          (gr < M) ? (A + static_cast<size_t>(gr) * K + kstep + c) : A,
                          (gr < M) ? 16u : 0u);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int idx = tid + h * 128;
            const int wr = idx >> 2, wc = (idx & 3) * 16;   /* 16 bytes per chunk! */
            q3_cp_async_cg_16(&sB[buf][wr][wc],
                              W + static_cast<size_t>(n0 + wr) * K + kstep + wc, 16u);
        }
    };

    load_stage(0, 0);
    q3_cp_async_commit();

    float acc[2][4];
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    for (int kstep = 0; kstep < K; kstep += 64) {
        const int buf = (kstep >> 6) & 1;
        if (kstep + 64 < K) load_stage(kstep + 64, buf ^ 1);
        q3_cp_async_commit();                 /* one group in flight keeps wait_group 1 honest */
        q3_cp_async_wait1();                  /* current stage fully landed */
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {          /* four k16 steps inside BK=64 */
            const int kb = kk * 16;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[buf][g][kb + t]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[buf][g + 8][kb + t]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[buf][g][kb + t + 8]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[buf][g + 8][kb + t + 8]);
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int rb = warp * 16 + nt * 8 + g;
                uint32_t b0, b1;
                q3_fp8x4_to_bf16x4(   /* ONE call: pairs kb+t and kb+t+8 -> b0/b1 fragments */
                    *reinterpret_cast<const uint16_t*>(&sB[buf][rb][kb + t]),
                    *reinterpret_cast<const uint16_t*>(&sB[buf][rb][kb + t + 8]), &b0, &b1);
                q3_mma_m16n8k16_bf16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                                     a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();   /* every warp done reading this stage before it is refilled */
    }

    /* FP32 epilogue: scale ONCE by row_scales[n] / scalar_scale and pack to BF16. */
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int col = n0 + warp * 16 + nt * 8 + t;
        const float sc_lo = row_scales ? row_scales[col] : scalar_scale;
        const float sc_hi = row_scales ? row_scales[col + 1] : scalar_scale;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int grow = m0 + g + half * 8;
            if (grow >= M || col >= N) continue;
            out[static_cast<size_t>(grow) * N + col] = __float2bfloat16_rn(acc[nt][half * 2] * sc_lo);
            if (col + 1 < N) {
                out[static_cast<size_t>(grow) * N + col + 1] = __float2bfloat16_rn(acc[nt][half * 2 + 1] * sc_hi);
            }
        }
    }
#else
    (void)A; (void)W; (void)row_scales; (void)scalar_scale; (void)out; (void)M; (void)N; (void)K;
#endif
}

/* Large-M Zero-Materialization W8A16 GEMM (32 < M <= 256 or K % 64 != 0): BM=128, BN=64, BK=32,
 * 128 threads = 4 warps in a 2x2 warp grid; each warp owns 64x32 (4 M-tiles x 4 N-tiles of
 * m16n8k16 = 64 FP32 accumulators, zero spills). Two-stage cp.async pipeline: sA[2][128][40]
 * BF16 (20,480 B) + sB[2][64][48] uint8 (6,144 B) = 26,624 B (the 48-byte row stride keeps every
 * sB row 16B-aligned for cp.async.cg), every tile moved by cp.async.cg
 * 16B chunks (src-size zero-fill pads rows r >= M). Same raw-FP8 read via the q3_fp8x4_to_bf16x4
 * SWAR NaN mask + cvt.f16x2 and a single FP32 epilogue scaling. */
static __global__ void __launch_bounds__(128, 2)
q3_fp8_gemm_bf16_128x64_sol_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const float* __restrict__ row_scales,
    float scalar_scale,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int K)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __shared__ __align__(16) __nv_bfloat16 sA[2][128][40];
    __shared__ __align__(16) uint8_t sB[2][64][48];
    const int tid = threadIdx.x;
    const int m0 = blockIdx.y * 128;
    const int n0 = blockIdx.x * 64;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;                 /* warp row band (64 rows)   */
    const int wn = warp & 1;                  /* warp col band (32 cols)   */
    const int g = lane >> 2;                  /* fragment group id 0..7 */
    const int t = (lane & 3) << 1;            /* fragment column offset 0,2,4,6 */

    float acc[4][4][4];                       /* [m-tile][n-tile][c0..c3] = 64 FP32 acc */
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f; acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
        }

    /* One cp.async.cg stage: A [128 x 32] BF16 = four 16B chunks per thread (zero-filled when the
     * global row is past M) + W [64 x 32] uint8 = two 16B chunks per thread. */
    auto load_stage = [&](int kstep, int buf) {
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const int idx = tid + h * 128;
            const int r = idx >> 2, c = (idx & 3) * 8;
            const int gr = m0 + r;
            q3_cp_async_cg_16(&sA[buf][r][c],
                              (gr < M) ? (A + static_cast<size_t>(gr) * K + kstep + c) : A,
                              (gr < M) ? 16u : 0u);
        }
        {
            const int wr = tid >> 1, wc = (tid & 1) * 16;   /* 16 bytes per chunk! */
            q3_cp_async_cg_16(&sB[buf][wr][wc],
                              W + static_cast<size_t>(n0 + wr) * K + kstep + wc, 16u);
        }
    };

    load_stage(0, 0);
    q3_cp_async_commit();

    for (int kstep = 0; kstep < K; kstep += 32) {
        const int buf = (kstep >> 5) & 1;
        if (kstep + 32 < K) load_stage(kstep + 32, buf ^ 1);
        q3_cp_async_commit();                 /* one group in flight keeps wait_group 1 honest */
        q3_cp_async_wait1();                  /* current stage fully landed */
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {          /* two k16 steps inside BK=32 */
            const int kb = kk * 16;
            uint32_t bf[4][2];                    /* hoisted: only the B fragments stay live */
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int rb = wn * 32 + ni * 8 + g;
                q3_fp8x4_to_bf16x4(   /* ONE call per ni: pairs kb+t and kb+t+8 -> bf[ni] */
                    *reinterpret_cast<const uint16_t*>(&sB[buf][rb][kb + t]),
                    *reinterpret_cast<const uint16_t*>(&sB[buf][rb][kb + t + 8]),
                    &bf[ni][0], &bf[ni][1]);
            }
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {      /* a0..a3 loaded per mi: cuts live regs ~126->~100 */
                const int rb = wm * 64 + mi * 16;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[buf][rb + g][kb + t]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[buf][rb + g + 8][kb + t]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[buf][rb + g][kb + t + 8]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[buf][rb + g + 8][kb + t + 8]);
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    q3_mma_m16n8k16_bf16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                         a0, a1, a2, a3,
                                         bf[ni][0], bf[ni][1]);
            }
        }
        __syncthreads();   /* every warp done reading this stage before it is refilled */
    }

    /* FP32 epilogue: scale ONCE by row_scales[n] / scalar_scale and pack to BF16. */
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int col = n0 + wn * 32 + ni * 8 + t;
            const float sc_lo = row_scales ? row_scales[col] : scalar_scale;
            const float sc_hi = row_scales ? row_scales[col + 1] : scalar_scale;
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int grow = m0 + wm * 64 + mi * 16 + g + half * 8;
                if (grow >= M || col >= N) continue;
                out[static_cast<size_t>(grow) * N + col] = __float2bfloat16_rn(acc[mi][ni][half * 2] * sc_lo);
                if (col + 1 < N) {
                    out[static_cast<size_t>(grow) * N + col + 1] = __float2bfloat16_rn(acc[mi][ni][half * 2 + 1] * sc_hi);
                }
            }
        }
    }
#else
    (void)A; (void)W; (void)row_scales; (void)scalar_scale; (void)out; (void)M; (void)N; (void)K;
#endif
}

/* Clean 2D-grid SoL bias add: grid (ceil((N/8)/256), M), 256 threads, uint4 vectorized.
 * Kills the legacy kernel's per-element 64-bit integer division. */
static __global__ void q3_add_bias_bf16_sol_kernel(
    __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ bias,
    int32_t N)
{
    const int32_t row = static_cast<int32_t>(blockIdx.y);
    const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
    const int32_t n8 = N >> 3;
    if (c >= n8) return;
    const int64_t idx = static_cast<int64_t>(row) * n8 + c;
    uint4* yp = reinterpret_cast<uint4*>(y);
    const uint4* bp = reinterpret_cast<const uint4*>(bias);
    uint4 yv = yp[idx];
    uint4 bv = bp[c];
    float2 y0 = q3_unpack_bf16x2(yv.x), b0 = q3_unpack_bf16x2(bv.x);
    float2 y1 = q3_unpack_bf16x2(yv.y), b1 = q3_unpack_bf16x2(bv.y);
    float2 y2 = q3_unpack_bf16x2(yv.z), b2 = q3_unpack_bf16x2(bv.z);
    float2 y3 = q3_unpack_bf16x2(yv.w), b3 = q3_unpack_bf16x2(bv.w);
    yp[idx] = make_uint4(
        q3_pack_bf16x2(y0.x + b0.x, y0.y + b0.y),
        q3_pack_bf16x2(y1.x + b1.x, y1.y + b1.y),
        q3_pack_bf16x2(y2.x + b2.x, y2.y + b2.y),
        q3_pack_bf16x2(y3.x + b3.x, y3.y + b3.y));
}

/* Clean 2D-grid SoL extract-layer packer: grid (ceil((H/8)/256), M), 256 threads, uint4.
 * Kills the legacy kernel's per-element 64-bit integer division. */
static __global__ void q3_pack_extract_layer_bf16_sol_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int32_t H,
    int32_t num_extract,
    int32_t slot)
{
    const int32_t row = static_cast<int32_t>(blockIdx.y);
    const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
    const int32_t h8 = H >> 3;
    if (c >= h8) return;
    const int64_t src_idx = static_cast<int64_t>(row) * h8 + c;
    const uint4* srcp = reinterpret_cast<const uint4*>(x);
    uint4* dstp = reinterpret_cast<uint4*>(out);
    dstp[static_cast<int64_t>(row) * (h8 * num_extract) + h8 * slot + c] = srcp[src_idx];
}

struct fdit_qwen3_te {
    fdit::MappedFile mmap_file;
    uint64_t data_base_off = 0;
    std::unordered_map<std::string, fdit::StTensorInfo> tmap;
    std::string prefix;

    int32_t requested_mode = FDIT_TE_MODE_AUTO;
    int32_t extract_layers[kMaxExtractLayers] = {0};
    FditQwen3TeInfo info{};

    EmbedSpec embed;
    std::vector<LayerSpec> layers; /* size == info.num_layers_active */
    size_t total_packed_bytes = 0;
    size_t max_layer_bytes = 0;
    size_t max_dequant_elems = 0;  /* max N*K for FP8 or cc<120 NVFP4 */
    size_t max_i32_elems_per_row = 0; /* max N for INT8 GEMM */
    bool need_nvfp4_act = false;
    bool need_i8_act = false;
    bool need_inv_smooth_tmp = false;

    /* GPU state (ALL released to 0 B by fdit_qwen3_te_unload!) */
    cublasLtHandle_t lt = nullptr;
    void* d_lt_ws = nullptr;
    float* d_inv_freq = nullptr;              /* [64] FP64-derived RoPE inv_freq */
    uint8_t* d_resident_arena = nullptr;      /* RESIDENT mode: 1 contiguous arena */
    std::vector<size_t> resident_layer_offs;  /* byte offset per layer in d_resident_arena */

    /* STREAM mode */
    fdit::DoubleBufBlockStreamer streamer;
    std::vector<std::unique_ptr<fdit::PinnedHostBlock>> h_layers;

    /* Dynamic scratch (allocated on first encode, grown only when seq_len increases) */
    uint8_t* d_scratch = nullptr;
    size_t scratch_bytes = 0;
    int32_t scratch_seq_cap = 0;
    bool scratch_has_out_stage = false;

    /* Sliced pointers inside d_scratch */
    __nv_bfloat16* d_x = nullptr;          /* [M_pad16, H] */
    __nv_bfloat16* d_norm = nullptr;       /* [M_pad16, H] */
    __nv_bfloat16* d_delta = nullptr;      /* [M_pad16, H] */
    uint8_t*       d_work = nullptr;       /* union(attn[q,k,v,out], mlp[gate,up], emb_f32) */
    uint8_t*       d_qx = nullptr;         /* NVFP4 [M_pad16, maxK/2] */
    uint8_t*       d_bsx = nullptr;        /* NVFP4 swizzled block scales */
    float*         d_tsx = nullptr;        /* [1] device tscale */
    float*         d_alpha_beta = nullptr; /* [2] device alpha/beta */
    float*         d_cta_max = nullptr;    /* [kMaxRedCtas] zero-atomic SwiGLU max */
    int8_t*        d_qi8 = nullptr;        /* INT8/W4A8 [M_pad16, maxK] */
    float*         d_si8 = nullptr;        /* INT8/W4A8 [M_pad16] */
    int32_t*       d_scr_i32 = nullptr;    /* INT8 [M_pad16, maxN_i8] */
    __nv_bfloat16* d_w_deq = nullptr;      /* FP8 / cc<120 NVFP4 [max_dequant_elems] */
    __nv_bfloat16* d_smooth_tmp = nullptr; /* optional inv_smooth temp for cc<120 NVFP4 */
    uint8_t*       d_mask = nullptr;       /* [M_pad16] optional attn_mask */
    float*         d_pos_ids = nullptr;    /* [M_pad16] optional custom RoPE position_ids (Qwen3-VL) */
    __nv_bfloat16* d_out_stage = nullptr;  /* [M, out_dim] only when out_is_device==0 */

    /* Reusable CPU staging buffers (zero realloc across calls) */
    std::vector<uint8_t> h_embed_stage;
    std::vector<float>   h_pos_stage;
    bool                 is_vl = false;
    int32_t              sol_sm_major = -1;   /* FD-W32j cached device SM major (-1 = not yet queried) */
};

namespace {

static const uint8_t* tensor_ptr(const fdit_qwen3_te* te, const fdit::StTensorInfo& info) {
    return te->mmap_file.data + te->data_base_off + info.begin;
}

static size_t tensor_bytes(const fdit::StTensorInfo& info) {
    return static_cast<size_t>(info.end - info.begin);
}

static inline bool tensor_bytes_match(const fdit::StTensorInfo& info) {
    const size_t eb = dtype_elem_bytes(info.dtype);
    if (eb == 0u) return false;
    uint64_t n = 1ULL;
    for (int64_t d : info.shape) {
        if (d < 0) return false;
        uint64_t du = static_cast<uint64_t>(d);
        if (du > 0ULL && n > UINT64_MAX / du) return false;
        n *= du;
    }
    if (n > UINT64_MAX / static_cast<uint64_t>(eb)) return false;
    return (info.end - info.begin) == n * static_cast<uint64_t>(eb);
}

static const fdit::StTensorInfo* find_tensor(const fdit_qwen3_te* te, const std::string& key) {
    auto it = te->tmap.find(key);
    if (it == te->tmap.end()) return nullptr;
    return tensor_bytes_match(it->second) ? &it->second : nullptr;
}

#ifdef __linux__
/* Best-effort page-cache eviction of [lo,hi) inside an mmap region. Start is rounded UP
 * and end rounded DOWN to page boundaries so adjacent unread tensors sharing a boundary
 * page are never evicted prematurely. */
static void fdit_madvise_dontneed_range(const void* mmap_base, uint64_t lo, uint64_t hi) {
    if (!mmap_base || hi <= lo) return;
    const long ps = ::sysconf(_SC_PAGESIZE);
    const uint64_t psm = (ps > 0) ? static_cast<uint64_t>(ps) : 4096u;
    const uint64_t start = ((lo + psm - 1u) / psm) * psm; /* round UP */
    const uint64_t end   = (hi / psm) * psm;              /* round DOWN */
    if (end <= start) return;
    const uint8_t* base_u8 = static_cast<const uint8_t*>(mmap_base);
    (void)::madvise(reinterpret_cast<void*>(const_cast<uint8_t*>(base_u8 + start)),
                    static_cast<size_t>(end - start), MADV_DONTNEED);
}

/* Per-tensor source byte ranges [lo,hi) inside the mmap covered by one resident layer. */
static void layer_source_ranges(const fdit_qwen3_te* te, const LayerSpec& ls,
                                std::vector<std::pair<uint64_t, uint64_t>>& out) {
    out.clear();
    const auto consider = [&](const std::string& key) {
        if (key.empty()) return;
        const auto* ti = find_tensor(te, key);
        if (!ti || ti->end <= ti->begin) return;
        out.emplace_back(ti->begin, ti->end);
    };
    consider(ls.k_in_norm);
    consider(ls.k_post_norm);
    if (ls.has_qk_norm) { consider(ls.k_q_norm); consider(ls.k_k_norm); }
    const LinearSpec* lps[7] = {&ls.q_proj, &ls.k_proj, &ls.v_proj, &ls.o_proj,
                                &ls.gate_proj, &ls.up_proj, &ls.down_proj};
    for (const LinearSpec* lp : lps) {
        consider(lp->k_w); consider(lp->k_s); consider(lp->k_sch); consider(lp->k_cb);
        consider(lp->k_inv_smooth); consider(lp->k_bias);
    }
}
#endif

static bool parse_linear_spec(
    const fdit_qwen3_te* te,
    const std::string& stem,
    int32_t exp_N,
    int32_t exp_K,
    LinearSpec& spec,
    size_t& cursor)
{
    spec = LinearSpec{};
    spec.N = exp_N;
    spec.K = exp_K;

    auto alloc_off = [&cursor](size_t n_bytes) -> size_t {
        size_t o = align_up(cursor);
        cursor = o + n_bytes;
        return o;
    };

    /* Optional bias (Qwen2.5 compatibility) */
    const std::string kb = stem + ".bias";
    if (const auto* bi = find_tensor(te, kb)) {
        if (tensor_numel(*bi) != exp_N ||
            (bi->dtype != "BF16" && bi->dtype != "F16" && bi->dtype != "F32")) {
            return false;
        }
        spec.has_bias = true;
        spec.k_bias = kb;
        spec.bytes_bias = static_cast<size_t>(exp_N) * 2u;
        spec.off_bias = alloc_off(spec.bytes_bias);
    }

    /* Check Ferrite-native NVFP4 format first (stem.qdata_nvfp4). */
    const std::string k_qn = stem + ".qdata_nvfp4";
    if (const auto* qi = find_tensor(te, k_qn)) {
        const std::string k_bs = stem + ".bscale_nvfp4";
        const std::string k_ts = stem + ".tscale_nvfp4";
        const auto* bsi = find_tensor(te, k_bs);
        const auto* tsi = find_tensor(te, k_ts);
        if (!bsi || !tsi || qi->shape.size() != 2 ||
            qi->shape[0] != exp_N || qi->shape[1] != exp_K / 2 || (exp_K & 63) != 0) {
            return false;
        }
        size_t exp_bs = fdit_nvfp4_bscale_bytes(exp_N, exp_K);
        if (tensor_bytes(*bsi) != exp_bs) return false;
        if (!read_scalar_f32_host(tensor_ptr(te, *tsi), tsi->dtype, tensor_bytes(*tsi), spec.scalar_scale)) {
            return false;
        }
        spec.fmt = FDIT_TE_DTYPE_NVFP4;
        spec.hi_first = false;
        spec.k_w = k_qn;
        spec.k_s = k_bs;
        spec.bytes_w = tensor_bytes(*qi);
        spec.bytes_s = exp_bs;
        spec.off_w = alloc_off(spec.bytes_w);
        spec.off_s = alloc_off(spec.bytes_s);
        const std::string k_is = stem + ".inv_smooth";
        if (const auto* isi = find_tensor(te, k_is)) {
            if (tensor_numel(*isi) != exp_K) return false;
            spec.has_inv_smooth = true;
            spec.k_inv_smooth = k_is;
            spec.bytes_inv_smooth = static_cast<size_t>(exp_K) * 2u;
            spec.off_inv_smooth = alloc_off(spec.bytes_inv_smooth);
        }
        return true;
    }

    const std::string kw = stem + ".weight";
    const auto* wi = find_tensor(te, kw);
    if (!wi || wi->shape.size() != 2) return false;

    ComfyQuantMeta cq;
    if (const auto* cqi = find_tensor(te, stem + ".comfy_quant")) {
        cq = parse_comfy_quant_json(tensor_ptr(te, *cqi), tensor_bytes(*cqi));
    }

    /* 1. ComfyUI NVFP4 */
    if (cq.format == "nvfp4" || (wi->dtype == "U8" && find_tensor(te, stem + ".weight_scale_2") != nullptr)) {
        const std::string k_bs = stem + ".weight_scale";
        const std::string k_ts = stem + ".weight_scale_2";
        const auto* bsi = find_tensor(te, k_bs);
        const auto* tsi = find_tensor(te, k_ts);
        if (!bsi || !tsi || wi->shape[0] != exp_N || wi->shape[1] != exp_K / 2 || (exp_K & 63) != 0) {
            return false;
        }
        size_t exp_bs = fdit_nvfp4_bscale_bytes(exp_N, exp_K);
        if (tensor_bytes(*bsi) != exp_bs) return false;
        if (!read_scalar_f32_host(tensor_ptr(te, *tsi), tsi->dtype, tensor_bytes(*tsi), spec.scalar_scale)) {
            return false;
        }
        spec.fmt = FDIT_TE_DTYPE_NVFP4;
        spec.hi_first = true; /* comfy_kitchen packs even elem in high nibble! */
        spec.full_precision_mm = cq.full_precision_mm;
        spec.k_w = kw;
        spec.k_s = k_bs;
        spec.bytes_w = tensor_bytes(*wi);
        spec.bytes_s = exp_bs;
        spec.off_w = alloc_off(spec.bytes_w);
        spec.off_s = alloc_off(spec.bytes_s);
        /* [W2-A] ComfyUI NVFP4 AWQ pre_quant_scale (same input * scale convention as inv_smooth). */
        const std::string k_pqs = stem + ".pre_quant_scale";
        const std::string k_is  = stem + ".inv_smooth";
        const auto* isi = find_tensor(te, k_pqs);
        const std::string* chosen_k = &k_pqs;
        if (!isi) {
            isi = find_tensor(te, k_is);
            chosen_k = &k_is;
        }
        if (isi) {
            if (tensor_numel(*isi) != exp_K || !is_f16_bf16_f32(isi->dtype)) return false;
            spec.has_inv_smooth = true;
            spec.k_inv_smooth = *chosen_k;
            spec.bytes_inv_smooth = static_cast<size_t>(exp_K) * 2u;
            spec.off_inv_smooth = alloc_off(spec.bytes_inv_smooth);
        }
        return true;
    }

    /* 2. W4A8 ConvRot (asym_w4a8_int8) */
    if (cq.format == "asym_w4a8_int8" || find_tensor(te, stem + ".weight_s_rel") != nullptr) {
        const std::string k_sr = stem + ".weight_s_rel";
        const std::string k_sc = stem + ".weight_s_channel";
        const std::string k_cb = stem + ".weight_codebook";
        const auto* sri = find_tensor(te, k_sr);
        const auto* sci = find_tensor(te, k_sc);
        const auto* cbi = find_tensor(te, k_cb);
        if (!sri || !sci || wi->shape[0] != exp_N || wi->shape[1] != exp_K / 2 ||
            (exp_N & 127) != 0 || (exp_K & 255) != 0) {
            return false;
        }
        if (tensor_numel(*sri) != static_cast<int64_t>(exp_N) * (exp_K / 16)) return false;
        if (tensor_numel(*sci) != exp_N) return false;
        spec.fmt = FDIT_TE_DTYPE_W4A8;
        spec.convrot = (cq.convrot_groupsize == 256);
        spec.k_w = kw;
        spec.k_s = k_sr;
        spec.k_sch = k_sc;
        spec.bytes_w = tensor_bytes(*wi);
        spec.bytes_s = tensor_bytes(*sri);
        spec.bytes_sch = static_cast<size_t>(exp_N) * 4u;
        spec.off_w = alloc_off(spec.bytes_w);
        spec.off_s = alloc_off(spec.bytes_s);
        spec.off_sch = alloc_off(spec.bytes_sch);
        if (cbi) {
            if (tensor_numel(*cbi) != 16) return false;
            spec.has_codebook = true;
            spec.k_cb = k_cb;
            spec.bytes_cb = 16u * 4u;
            spec.off_cb = alloc_off(spec.bytes_cb);
        }
        return true;
    }

    /* 3. FP8 E4M3FN */
    if (wi->dtype == "F8_E4M3" || cq.format == "float8_e4m3fn") {
        if (wi->shape[0] != exp_N || wi->shape[1] != exp_K || (exp_K & 15) != 0) return false;
        spec.fmt = FDIT_TE_DTYPE_FP8;
        spec.k_w = kw;
        spec.bytes_w = tensor_bytes(*wi);
        spec.off_w = alloc_off(spec.bytes_w);
        const std::string ks = stem + ".weight_scale";
        if (const auto* si = find_tensor(te, ks)) {
            int64_t sn = tensor_numel(*si);
            if (sn == 1) {
                if (!read_scalar_f32_host(tensor_ptr(te, *si), si->dtype, tensor_bytes(*si), spec.scalar_scale)) {
                    return false;
                }
            } else if (sn == exp_N) {
                spec.has_row_scale = true;
                spec.k_s = ks;
                spec.bytes_s = static_cast<size_t>(exp_N) * 4u;
                spec.off_s = alloc_off(spec.bytes_s);
            } else {
                return false;
            }
        } else {
            spec.scalar_scale = 1.0f;
        }
        return true;
    }

    /* 4. INT8 (ConvRot-256 or plain rowwise) */
    if (wi->dtype == "I8") {
        if (wi->shape[0] != exp_N || wi->shape[1] != exp_K || (exp_K & 15) != 0) return false;
        const std::string ks = stem + ".weight_scale";
        const auto* si = find_tensor(te, ks);
        if (!si) return false;
        if (cq.convrot && (exp_K & 255) != 0) return false;
        int64_t sn = tensor_numel(*si);
        if (sn != exp_N && sn != 1) return false;
        spec.fmt = FDIT_TE_DTYPE_INT8;
        spec.convrot = cq.convrot;
        spec.k_w = kw;
        spec.k_s = ks;
        spec.has_row_scale = (sn == exp_N);
        if (sn == 1) {
            if (!read_scalar_f32_host(tensor_ptr(te, *si), si->dtype, tensor_bytes(*si), spec.scalar_scale)) {
                return false;
            }
        }
        spec.bytes_w = tensor_bytes(*wi);
        spec.bytes_s = static_cast<size_t>(exp_N) * 4u; /* always materialize [N] F32 for fdit_int8_gemm_bf16 */
        spec.off_w = alloc_off(spec.bytes_w);
        spec.off_s = alloc_off(spec.bytes_s);
        return true;
    }

    /* 5. BF16 / FP16 (FP16 converted to BF16 during pack) */
    if (wi->dtype == "BF16" || wi->dtype == "F16") {
        if (wi->shape[0] != exp_N || wi->shape[1] != exp_K) return false;
        spec.fmt = (wi->dtype == "F16") ? FDIT_TE_DTYPE_FP16 : FDIT_TE_DTYPE_BF16;
        spec.k_w = kw;
        spec.bytes_w = static_cast<size_t>(exp_N) * static_cast<size_t>(exp_K) * 2u;
        spec.off_w = alloc_off(spec.bytes_w);
        return true;
    }

    return false;
}

static bool pack_linear_into(const fdit_qwen3_te* te, const LinearSpec& s, uint8_t* base) {
    const auto* wi = find_tensor(te, s.k_w);
    if (!wi) return false;
    const uint8_t* wp = tensor_ptr(te, *wi);

    if (s.fmt == FDIT_TE_DTYPE_NVFP4) {
        if (s.hi_first) {
            swap_nvfp4_nibbles_copy(base + s.off_w, wp, s.bytes_w);
        } else {
            memcpy(base + s.off_w, wp, s.bytes_w);
        }
        const auto* bsi = find_tensor(te, s.k_s);
        if (!bsi) return false;
        memcpy(base + s.off_s, tensor_ptr(te, *bsi), s.bytes_s);
        if (s.has_inv_smooth) {
            const auto* isi = find_tensor(te, s.k_inv_smooth);
            if (!isi || !copy_as_bf16_host(reinterpret_cast<uint16_t*>(base + s.off_inv_smooth),
                                           tensor_ptr(te, *isi), isi->dtype, static_cast<size_t>(s.K))) return false;
        }
    } else if (s.fmt == FDIT_TE_DTYPE_W4A8) {
        memcpy(base + s.off_w, wp, s.bytes_w);
        const auto* sri = find_tensor(te, s.k_s);
        const auto* sci = find_tensor(te, s.k_sch);
        if (!sri || !sci) return false;
        memcpy(base + s.off_s, tensor_ptr(te, *sri), s.bytes_s);
        if (!copy_as_f32_host(reinterpret_cast<float*>(base + s.off_sch),
                              tensor_ptr(te, *sci), sci->dtype, static_cast<size_t>(s.N))) return false;
        if (s.has_codebook) {
            const auto* cbi = find_tensor(te, s.k_cb);
            if (!cbi || !copy_as_f32_host(reinterpret_cast<float*>(base + s.off_cb),
                                          tensor_ptr(te, *cbi), cbi->dtype, 16u)) return false;
        }
    } else if (s.fmt == FDIT_TE_DTYPE_FP8) {
        memcpy(base + s.off_w, wp, s.bytes_w);
        if (s.has_row_scale) {
            const auto* si = find_tensor(te, s.k_s);
            if (!si || !copy_as_f32_host(reinterpret_cast<float*>(base + s.off_s),
                                         tensor_ptr(te, *si), si->dtype, static_cast<size_t>(s.N))) return false;
        }
    } else if (s.fmt == FDIT_TE_DTYPE_INT8) {
        memcpy(base + s.off_w, wp, s.bytes_w);
        float* sd = reinterpret_cast<float*>(base + s.off_s);
        if (s.has_row_scale) {
            const auto* si = find_tensor(te, s.k_s);
            if (!si || !copy_as_f32_host(sd, tensor_ptr(te, *si), si->dtype, static_cast<size_t>(s.N))) return false;
        } else {
            for (int32_t r = 0; r < s.N; ++r) sd[r] = s.scalar_scale;
        }
    } else {
        /* BF16 or FP16 -> packed BF16 */
        if (!copy_as_bf16_host(reinterpret_cast<uint16_t*>(base + s.off_w),
                               wp, wi->dtype, static_cast<size_t>(s.N) * static_cast<size_t>(s.K))) return false;
    }

    if (s.has_bias) {
        const auto* bi = find_tensor(te, s.k_bias);
        if (!bi || !copy_as_bf16_host(reinterpret_cast<uint16_t*>(base + s.off_bias),
                                      tensor_ptr(te, *bi), bi->dtype, static_cast<size_t>(s.N))) return false;
    }
    return true;
}

static bool pack_layer_into(const fdit_qwen3_te* te, const LayerSpec& ls, uint8_t* base) {
    const int32_t H = te->info.hidden_size;
    const int32_t D = te->info.head_dim;
    const auto* in_n = find_tensor(te, ls.k_in_norm);
    const auto* po_n = find_tensor(te, ls.k_post_norm);
    if (!in_n || !po_n ||
        !copy_as_bf16_host(reinterpret_cast<uint16_t*>(base + ls.off_in_norm),
                           tensor_ptr(te, *in_n), in_n->dtype, static_cast<size_t>(H)) ||
        !copy_as_bf16_host(reinterpret_cast<uint16_t*>(base + ls.off_post_norm),
                           tensor_ptr(te, *po_n), po_n->dtype, static_cast<size_t>(H))) {
        return false;
    }
    if (ls.has_qk_norm) {
        const auto* qn = find_tensor(te, ls.k_q_norm);
        const auto* kn = find_tensor(te, ls.k_k_norm);
        if (!qn || !kn ||
            !copy_as_bf16_host(reinterpret_cast<uint16_t*>(base + ls.off_q_norm),
                               tensor_ptr(te, *qn), qn->dtype, static_cast<size_t>(D)) ||
            !copy_as_bf16_host(reinterpret_cast<uint16_t*>(base + ls.off_k_norm),
                               tensor_ptr(te, *kn), kn->dtype, static_cast<size_t>(D))) {
            return false;
        }
    }
    return pack_linear_into(te, ls.q_proj, base) &&
           pack_linear_into(te, ls.k_proj, base) &&
           pack_linear_into(te, ls.v_proj, base) &&
           pack_linear_into(te, ls.o_proj, base) &&
           pack_linear_into(te, ls.gate_proj, base) &&
           pack_linear_into(te, ls.up_proj, base) &&
           pack_linear_into(te, ls.down_proj, base);
}

static void account_linear_stats(fdit_qwen3_te* te, const LinearSpec& s) {
    const bool hw_fp4 = (te->info.native_nvfp4_hw != 0);
    if (s.fmt == FDIT_TE_DTYPE_NVFP4) {
        te->info.nvfp4_linears++;
        if (hw_fp4) {
            te->need_nvfp4_act = true;
        } else {
            size_t el = static_cast<size_t>(s.N) * static_cast<size_t>(s.K);
            if (el > te->max_dequant_elems) te->max_dequant_elems = el;
            if (s.has_inv_smooth) te->need_inv_smooth_tmp = true;
        }
    } else if (s.fmt == FDIT_TE_DTYPE_FP8) {
        te->info.fp8_linears++;
        size_t el = static_cast<size_t>(s.N) * static_cast<size_t>(s.K);
        if (el > te->max_dequant_elems) te->max_dequant_elems = el;
    } else if (s.fmt == FDIT_TE_DTYPE_BF16) {
        te->info.bf16_linears++;
    } else if (s.fmt == FDIT_TE_DTYPE_FP16) {
        te->info.fp16_linears++;
    } else if (s.fmt == FDIT_TE_DTYPE_INT8) {
        te->info.int8_linears++;
        te->need_i8_act = true;
        if (static_cast<size_t>(s.N) > te->max_i32_elems_per_row) {
            te->max_i32_elems_per_row = static_cast<size_t>(s.N);
        }
    } else if (s.fmt == FDIT_TE_DTYPE_W4A8) {
        te->info.w4a8_linears++;
        te->need_i8_act = true;
    }
}

/* Resolve W4A16 vs native W4A4 from the actual runtime mode (after FDIT_TE_MODE_AUTO fallback)
 * and recompute per-linear scratch requirements so ensure_scratch() matches the chosen kernel path. */
static void resolve_nvfp4_mode_and_stats(fdit_qwen3_te* te) {
    const char* w4a16_env = getenv("FDIT_TE_NVFP4_W4A16");
    const char* w4a4_env  = getenv("FDIT_TE_NVFP4_W4A4");
    bool any_full_prec_mm = false;
    for (const LayerSpec& ls : te->layers) {
        if (ls.q_proj.full_precision_mm || ls.k_proj.full_precision_mm ||
            ls.v_proj.full_precision_mm || ls.o_proj.full_precision_mm ||
            ls.gate_proj.full_precision_mm || ls.up_proj.full_precision_mm ||
            ls.down_proj.full_precision_mm) {
            any_full_prec_mm = true;
            break;
        }
    }
    bool use_w4a16 = (te->info.active_mode == FDIT_TE_MODE_STREAM) || any_full_prec_mm;
    if (w4a4_env && w4a4_env[0] == '1' && w4a4_env[1] == '\0') use_w4a16 = false;
    if (w4a16_env && w4a16_env[0] == '0' && w4a16_env[1] == '\0') use_w4a16 = false;
    if (w4a16_env && w4a16_env[0] == '1' && w4a16_env[1] == '\0') use_w4a16 = true;
    te->info.native_nvfp4_hw = use_w4a16 ? 0 : fdit_nvfp4_is_supported();

    te->info.nvfp4_linears = 0;
    te->info.fp8_linears   = 0;
    te->info.bf16_linears  = 0;
    te->info.fp16_linears  = 0;
    te->info.int8_linears  = 0;
    te->info.w4a8_linears  = 0;
    te->max_dequant_elems     = 0;
    te->max_i32_elems_per_row = 0;
    te->need_nvfp4_act        = false;
    te->need_i8_act           = false;
    te->need_inv_smooth_tmp   = false;
    for (const LayerSpec& ls : te->layers) {
        account_linear_stats(te, ls.q_proj);
        account_linear_stats(te, ls.k_proj);
        account_linear_stats(te, ls.v_proj);
        account_linear_stats(te, ls.o_proj);
        account_linear_stats(te, ls.gate_proj);
        account_linear_stats(te, ls.up_proj);
        account_linear_stats(te, ls.down_proj);
    }
}

static int32_t load_gpu_resources(fdit_qwen3_te* te) {
    auto t0 = std::chrono::steady_clock::now();
    fdit_qwen3_te_unload(te);

    if (cublasLtCreate(&te->lt) != CUBLAS_STATUS_SUCCESS) {
        fdit_qwen3_te_unload(te);
        return -10;
    }
    if (cudaMalloc(&te->d_lt_ws, kLtWsBytes) != cudaSuccess) {
        fdit_qwen3_te_unload(te);
        return -11;
    }

    /* Precompute 1D RoPE inv_freq[64] in FP64 -> FP32 (matches PyTorch to 1e-7!). */
    const int32_t half_d = te->info.head_dim / 2;
    std::vector<float> h_inv(static_cast<size_t>(half_d));
    const double theta = static_cast<double>(te->info.rope_theta);
    const double d_f64 = static_cast<double>(te->info.head_dim);
    for (int32_t j = 0; j < half_d; ++j) {
        h_inv[static_cast<size_t>(j)] = static_cast<float>(pow(theta, -static_cast<double>(2 * j) / d_f64));
    }
    if (cudaMalloc(&te->d_inv_freq, static_cast<size_t>(half_d) * sizeof(float)) != cudaSuccess ||
        cudaMemcpy(te->d_inv_freq, h_inv.data(), static_cast<size_t>(half_d) * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        fdit_qwen3_te_unload(te);
        return -12;
    }

    int32_t mode = te->requested_mode;
    if (te->info.num_layers_active == 0) {
        te->info.active_mode = FDIT_TE_MODE_RESIDENT;
        resolve_nvfp4_mode_and_stats(te);
        te->info.weights_vram_bytes = 0;
        te->info.pinned_host_bytes = 0;
        te->info.is_loaded = 1;
        te->info.load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    if (mode == FDIT_TE_MODE_AUTO) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            constexpr size_t kHeadroom = 1536u * 1024u * 1024u; /* 1.5 GiB safety margin */
            mode = (free_b >= te->total_packed_bytes + kHeadroom) ? FDIT_TE_MODE_RESIDENT : FDIT_TE_MODE_STREAM;
        } else {
            mode = FDIT_TE_MODE_STREAM;
        }
    }

    /* Try RESIDENT first if requested or chosen by AUTO; fall back to STREAM on OOM in AUTO. */
    if (mode == FDIT_TE_MODE_RESIDENT) {
        cudaError_t ce = cudaMalloc(&te->d_resident_arena, te->total_packed_bytes);
        if (ce != cudaSuccess) {
            (void)cudaGetLastError(); /* clear sticky OOM before fallback */
            if (te->requested_mode == FDIT_TE_MODE_AUTO) {
                mode = FDIT_TE_MODE_STREAM;
            } else {
                fdit_qwen3_te_unload(te);
                return -13;
            }
        }
    }

    if (mode == FDIT_TE_MODE_RESIDENT) {
        fdit::PinnedHostBlock stage;
        if (stage.alloc(te->max_layer_bytes) != cudaSuccess) {
            /* Fall back to pageable staging if pinned alloc denied */
            std::vector<uint8_t> pstage(te->max_layer_bytes);
            for (int32_t i = 0; i < te->info.num_layers_active; ++i) {
                if (!pack_layer_into(te, te->layers[static_cast<size_t>(i)], pstage.data())) {
                    fdit_qwen3_te_unload(te);
                    return -14;
                }
                if (cudaMemcpy(te->d_resident_arena + te->resident_layer_offs[static_cast<size_t>(i)],
                               pstage.data(), te->layers[static_cast<size_t>(i)].total_bytes,
                               cudaMemcpyHostToDevice) != cudaSuccess) {
                    fdit_qwen3_te_unload(te);
                    return -15;
                }
#ifdef __linux__
                {
                    std::vector<std::pair<uint64_t, uint64_t>> ranges;
                    layer_source_ranges(te, te->layers[static_cast<size_t>(i)], ranges);
                    for (const auto& r : ranges) {
                        /* Per-tensor range only: never span non-contiguous gaps. */
                        fdit_madvise_dontneed_range(te->mmap_file.data,
                                                    te->data_base_off + r.first,
                                                    te->data_base_off + r.second);
                    }
                }
#endif
            }
        } else {
            if (te->info.num_layers_active > 0) {
                fdit::prefetch_tensors_by_prefix(te->mmap_file, te->data_base_off, te->tmap,
                                                 te->prefix + "layers.0.");
            }
            for (int32_t i = 0; i < te->info.num_layers_active; ++i) {
                if (i + 1 < te->info.num_layers_active) {
                    fdit::prefetch_tensors_by_prefix(te->mmap_file, te->data_base_off, te->tmap,
                                                     te->prefix + "layers." + std::to_string(i + 1) + ".");
                }
                if (!pack_layer_into(te, te->layers[static_cast<size_t>(i)], static_cast<uint8_t*>(stage.ptr))) {
                    fdit_qwen3_te_unload(te);
                    return -14;
                }
                if (cudaMemcpy(te->d_resident_arena + te->resident_layer_offs[static_cast<size_t>(i)],
                               stage.ptr, te->layers[static_cast<size_t>(i)].total_bytes,
                               cudaMemcpyHostToDevice) != cudaSuccess) {
                    fdit_qwen3_te_unload(te);
                    return -15;
                }
#ifdef __linux__
                {
                    std::vector<std::pair<uint64_t, uint64_t>> ranges;
                    layer_source_ranges(te, te->layers[static_cast<size_t>(i)], ranges);
                    for (const auto& r : ranges) {
                        /* Per-tensor range only: never span non-contiguous gaps. */
                        fdit_madvise_dontneed_range(te->mmap_file.data,
                                                    te->data_base_off + r.first,
                                                    te->data_base_off + r.second);
                    }
                }
#endif
            }
        }
#ifdef __linux__
        /* Full resident upload finished (streaming == false): drop all page-cache pages. */
        (void)::madvise(const_cast<void*>(static_cast<const void*>(te->mmap_file.data)),
                        te->mmap_file.size, MADV_DONTNEED);
#endif
        te->info.active_mode = FDIT_TE_MODE_RESIDENT;
        te->info.weights_vram_bytes = te->total_packed_bytes;
        te->info.pinned_host_bytes = 0;
    } else {
        /* STREAM mode: 2 device staging slots overlapped via DoubleBufBlockStreamer! */
        if (te->streamer.init(te->max_layer_bytes) != cudaSuccess) {
            fdit_qwen3_te_unload(te);
            return -16;
        }
        te->h_layers.clear();
        te->h_layers.reserve(static_cast<size_t>(te->info.num_layers_active));
        size_t total_pinned = 0;
        for (int32_t i = 0; i < te->info.num_layers_active; ++i) {
            auto blk = std::make_unique<fdit::PinnedHostBlock>();
            const size_t lb = te->layers[static_cast<size_t>(i)].total_bytes;
            if (blk->alloc(lb) != cudaSuccess) {
                fdit_qwen3_te_unload(te);
                return -17;
            }
            if (!pack_layer_into(te, te->layers[static_cast<size_t>(i)], static_cast<uint8_t*>(blk->ptr))) {
                fdit_qwen3_te_unload(te);
                return -14;
            }
            total_pinned += lb;
            te->h_layers.push_back(std::move(blk));
        }
        te->info.active_mode = FDIT_TE_MODE_STREAM;
        te->info.weights_vram_bytes = te->streamer.slot_bytes() * static_cast<size_t>(fdit::DoubleBufBlockStreamer::kSlots);
        te->info.pinned_host_bytes = total_pinned;
    }

    resolve_nvfp4_mode_and_stats(te);
    te->info.is_loaded = 1;
    te->info.scratch_vram_bytes = kLtWsBytes + static_cast<size_t>(half_d) * sizeof(float);
    te->info.load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return 0;
}

static int32_t ensure_scratch(fdit_qwen3_te* te, int32_t seq_len, bool need_out_stage) {
    const int32_t m_pad16 = round_up_i32(seq_len, 16);
    if (te->d_scratch && m_pad16 <= te->scratch_seq_cap && (!need_out_stage || te->scratch_has_out_stage)) {
        return 0;
    }
    const int32_t cap = std::max(m_pad16, te->scratch_seq_cap);
    const bool has_out = need_out_stage || te->scratch_has_out_stage;

    const int32_t H     = te->info.hidden_size;
    const int32_t q_dim = te->info.q_dim;
    const int32_t kv_dim = te->info.kv_dim;
    const int32_t inter = te->info.intermediate_size;
    const int32_t max_k = std::max(H, std::max(q_dim, inter));

    size_t cur = 0;
    auto slot = [&cur](size_t n) -> size_t {
        size_t o = align_up(cur);
        cur = o + n;
        return o;
    };

    const size_t x_b = static_cast<size_t>(cap) * static_cast<size_t>(H) * 2u;
    size_t off_x     = slot(x_b);
    size_t off_norm  = slot(x_b);
    size_t off_delta = slot(x_b);

    /* Disjoint work union: Attn (q + k + v + attn_out) vs MLP (gate + up) vs Embed F32 (M*H*4). */
    size_t attn_b = align_up(static_cast<size_t>(cap) * static_cast<size_t>(q_dim) * 2u)
                  + align_up(static_cast<size_t>(cap) * static_cast<size_t>(kv_dim) * 2u)
                  + align_up(static_cast<size_t>(cap) * static_cast<size_t>(kv_dim) * 2u)
                  + align_up(static_cast<size_t>(cap) * static_cast<size_t>(q_dim) * 2u);
    size_t mlp_b  = 2u * align_up(static_cast<size_t>(cap) * static_cast<size_t>(inter) * 2u);
    size_t emb_b  = static_cast<size_t>(cap) * static_cast<size_t>(H) * 4u;
    size_t work_b = std::max(emb_b, std::max(attn_b, mlp_b));
    size_t off_work = slot(work_b);

    size_t off_qx = 0, off_bsx = 0, off_tsx = 0, off_ab = 0, off_cm = 0;
    if (te->need_nvfp4_act) {
        off_qx  = slot(static_cast<size_t>(cap) * static_cast<size_t>(max_k / 2));
        off_bsx = slot(fdit_nvfp4_bscale_bytes(cap, max_k));
        off_tsx = slot(sizeof(float));
        off_ab  = slot(2u * sizeof(float));
        off_cm  = slot(static_cast<size_t>(kMaxRedCtas) * sizeof(float));
    }

    size_t off_qi8 = 0, off_si8 = 0, off_i32 = 0;
    if (te->need_i8_act) {
        off_qi8 = slot(static_cast<size_t>(cap) * static_cast<size_t>(max_k));
        off_si8 = slot(static_cast<size_t>(cap) * sizeof(float));
        if (te->max_i32_elems_per_row > 0) {
            off_i32 = slot(static_cast<size_t>(cap) * te->max_i32_elems_per_row * sizeof(int32_t));
        }
    }

    size_t off_wdeq = 0;
    if (te->max_dequant_elems > 0) {
        off_wdeq = slot(te->max_dequant_elems * 2u);
    }

    size_t off_smtmp = 0;
    if (te->need_inv_smooth_tmp) {
        off_smtmp = slot(static_cast<size_t>(cap) * static_cast<size_t>(max_k) * 2u);
    }

    size_t off_mask = slot(static_cast<size_t>(cap));
    size_t off_pos  = slot(static_cast<size_t>(cap) * sizeof(float));
    size_t off_out = 0;
    if (has_out) {
        off_out = slot(static_cast<size_t>(cap) * static_cast<size_t>(te->info.out_dim) * 2u);
    }

    if (te->d_scratch) {
        cudaFree(te->d_scratch);
        te->d_scratch = nullptr;
        te->scratch_bytes = 0;
    }
    if (cudaMalloc(&te->d_scratch, cur) != cudaSuccess) {
        te->scratch_seq_cap = 0;
        te->scratch_has_out_stage = false;
        te->info.scratch_vram_bytes = kLtWsBytes + static_cast<size_t>(te->info.head_dim / 2) * sizeof(float);
        return -20;
    }
    te->scratch_bytes = cur;
    te->scratch_seq_cap = cap;
    te->scratch_has_out_stage = has_out;

    uint8_t* b = te->d_scratch;
    te->d_x          = reinterpret_cast<__nv_bfloat16*>(b + off_x);
    te->d_norm       = reinterpret_cast<__nv_bfloat16*>(b + off_norm);
    te->d_delta      = reinterpret_cast<__nv_bfloat16*>(b + off_delta);
    te->d_work       = b + off_work;
    te->d_qx         = te->need_nvfp4_act ? (b + off_qx) : nullptr;
    te->d_bsx        = te->need_nvfp4_act ? (b + off_bsx) : nullptr;
    te->d_tsx        = te->need_nvfp4_act ? reinterpret_cast<float*>(b + off_tsx) : nullptr;
    te->d_alpha_beta = te->need_nvfp4_act ? reinterpret_cast<float*>(b + off_ab) : nullptr;
    te->d_cta_max    = te->need_nvfp4_act ? reinterpret_cast<float*>(b + off_cm) : nullptr;
    te->d_qi8        = te->need_i8_act ? reinterpret_cast<int8_t*>(b + off_qi8) : nullptr;
    te->d_si8        = te->need_i8_act ? reinterpret_cast<float*>(b + off_si8) : nullptr;
    te->d_scr_i32    = (te->need_i8_act && te->max_i32_elems_per_row > 0)
                           ? reinterpret_cast<int32_t*>(b + off_i32) : nullptr;
    te->d_w_deq      = (te->max_dequant_elems > 0) ? reinterpret_cast<__nv_bfloat16*>(b + off_wdeq) : nullptr;
    te->d_smooth_tmp = te->need_inv_smooth_tmp ? reinterpret_cast<__nv_bfloat16*>(b + off_smtmp) : nullptr;
    te->d_mask       = b + off_mask;
    te->d_pos_ids    = reinterpret_cast<float*>(b + off_pos);
    te->d_out_stage  = has_out ? reinterpret_cast<__nv_bfloat16*>(b + off_out) : nullptr;

    te->info.scratch_vram_bytes = cur + kLtWsBytes + static_cast<size_t>(te->info.head_dim / 2) * sizeof(float);
    return 0;
}

static inline cudaError_t run_linear_gemm(
    fdit_qwen3_te* te,
    const LinearSpec& s,
    const uint8_t* layer_dev,
    const __nv_bfloat16* x_bf16,
    __nv_bfloat16* out_bf16,
    int32_t M,
    int32_t M_pad16,
    bool nvfp4_act_ready,
    bool i8_convrot_ready,
    bool i8_plain_ready,
    cudaStream_t stream)
{
    cudaError_t ce = cudaSuccess;
    const bool hw_fp4 = (te->info.native_nvfp4_hw != 0);
    /* FD-W32j dynamic per-call opt-out: re-read getenv EVERY invocation - never cached in a
     * static bool - so FDIT_QWEN3_TE_SOL_LEGACY=1 rolls back to the legacy dequant + cuBLASLt
     * path seamlessly in-process for honest ABBA benchmarking. */
    const char* sol_legacy_env = getenv("FDIT_QWEN3_TE_SOL_LEGACY");
    const bool sol_legacy = (sol_legacy_env != nullptr && strcmp(sol_legacy_env, "1") == 0);

    if (s.fmt == FDIT_TE_DTYPE_NVFP4) {
        const uint8_t* qw = layer_dev + s.off_w;
        const uint8_t* bsw = layer_dev + s.off_s;
        const __nv_bfloat16* inv_s = s.has_inv_smooth
            ? reinterpret_cast<const __nv_bfloat16*>(layer_dev + s.off_inv_smooth) : nullptr;
        if (hw_fp4) {
            if (!nvfp4_act_ready || inv_s != nullptr) {
                ce = fdit_nvfp4_quant_bf16(x_bf16, inv_s, te->d_qx, te->d_bsx, te->d_tsx, M, s.K, stream);
                if (ce != cudaSuccess) return ce;
            }
            /* Pass M_pad16 so odd prompt lengths still hit native Blackwell FP4 Tensor Cores! */
            ce = fdit_nvfp4_gemm_bf16(
                te->lt, te->d_qx, qw, te->d_bsx, bsw,
                te->d_tsx, s.scalar_scale, te->d_alpha_beta,
                nullptr, out_bf16, te->d_lt_ws, kLtWsBytes,
                M_pad16, s.N, s.K, stream);
        } else {
            const int64_t total_g = static_cast<int64_t>(s.N) * (s.K >> 4);
            int32_t grid = static_cast<int32_t>(std::min<int64_t>((total_g + 255) / 256, 4096));
            q3_dequant_nvfp4_to_bf16_kernel<<<static_cast<uint32_t>(grid), 256, 0, stream>>>(
                qw, bsw, s.scalar_scale, te->d_w_deq, s.N, s.K);
            const __nv_bfloat16* x_use = x_bf16;
            if (inv_s != nullptr) {
                int64_t tot8 = static_cast<int64_t>(M) * (s.K >> 3);
                int32_t sg = static_cast<int32_t>(std::min<int64_t>((tot8 + 255) / 256, 4096));
                q3_mul_inv_smooth_bf16_kernel<<<static_cast<uint32_t>(sg), 256, 0, stream>>>(
                    x_bf16, inv_s, te->d_smooth_tmp, M, s.K);
                x_use = te->d_smooth_tmp;
            }
            ce = fdit_bf16_gemm_bf16(te->lt, x_use, te->d_w_deq, out_bf16,
                                     te->d_lt_ws, kLtWsBytes, M, s.N, s.K, stream);
        }
    } else if (s.fmt == FDIT_TE_DTYPE_FP8) {
        const uint8_t* wf = layer_dev + s.off_w;
        const float* rs = s.has_row_scale ? reinterpret_cast<const float*>(layer_dev + s.off_s) : nullptr;
        if (te->sol_sm_major < 0) {   /* cache device SM major ONCE per te (never per linear!) */
            int dev = 0, maj = 0;
            if (cudaGetDevice(&dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) {
                te->sol_sm_major = maj;
            } else {
                te->sol_sm_major = 0;
            }
        }
        const bool vec_ok = ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u &&
                             (reinterpret_cast<uintptr_t>(wf) & 15u) == 0u &&
                             (reinterpret_cast<uintptr_t>(out_bf16) & 15u) == 0u);
        if (!sol_legacy && te->sol_sm_major >= 8 && vec_ok && (s.K & 31) == 0 && (s.N & 63) == 0) {
            if (M <= 32 && (s.K & 63) == 0) {
                q3_fp8_gemm_bf16_smallm_sol_kernel<<<dim3(static_cast<uint32_t>(s.N / 64),
                    static_cast<uint32_t>((M + 15) / 16)), 128, 0, stream>>>(
                    x_bf16, wf, rs, s.scalar_scale, out_bf16, M, s.N, s.K);
                ce = cudaGetLastError();   /* never skip the has_bias epilogue below! */
            } else if (M <= 256) {
                q3_fp8_gemm_bf16_128x64_sol_kernel<<<dim3(static_cast<uint32_t>(s.N / 64),
                    static_cast<uint32_t>((M + 127) / 128)), 128, 0, stream>>>(
                    x_bf16, wf, rs, s.scalar_scale, out_bf16, M, s.N, s.K);
                ce = cudaGetLastError();   /* never skip the has_bias epilogue below! */
            } else {
                /* Large-M: zero-division 2D SoL dequantizer + cuBLASLt beats the legacy path. */
                const int32_t gx = static_cast<int32_t>((s.K / 16 + 255) / 256);
                q3_dequant_fp8_to_bf16_sol_kernel<<<dim3(static_cast<uint32_t>(gx),
                    static_cast<uint32_t>(s.N)), 256, 0, stream>>>(
                    wf, rs, s.scalar_scale, te->d_w_deq, s.N, s.K);
                ce = cudaGetLastError();
                if (ce == cudaSuccess) {
                    ce = fdit_bf16_gemm_bf16(te->lt, x_bf16, te->d_w_deq, out_bf16,
                                             te->d_lt_ws, kLtWsBytes, M, s.N, s.K, stream);
                }
            }
        } else {
            const int64_t total_g = static_cast<int64_t>(s.N) * (s.K >> 4);
            int32_t grid = static_cast<int32_t>(std::min<int64_t>((total_g + 255) / 256, 4096));
            q3_dequant_fp8_to_bf16_kernel<<<static_cast<uint32_t>(grid), 256, 0, stream>>>(
                wf, rs, s.scalar_scale, te->d_w_deq, s.N, s.K);
            ce = fdit_bf16_gemm_bf16(te->lt, x_bf16, te->d_w_deq, out_bf16,
                                     te->d_lt_ws, kLtWsBytes, M, s.N, s.K, stream);
        }
    } else if (s.fmt == FDIT_TE_DTYPE_W4A8) {
        if (s.convrot) {
            if (!i8_convrot_ready) {
                ce = fdit_convrot_quant_i8_bf16(x_bf16, te->d_qi8, te->d_si8, M, s.K, stream);
                if (ce != cudaSuccess) return ce;
            }
        } else {
            if (!i8_plain_ready) {
                q3_quant_i8_rowwise_bf16_kernel<<<static_cast<uint32_t>(M), 256, 0, stream>>>(
                    x_bf16, te->d_qi8, te->d_si8, s.K);
            }
        }
        const float* cb = s.has_codebook ? reinterpret_cast<const float*>(layer_dev + s.off_cb) : nullptr;
        ce = fdit_w4a8_gemm_bf16(
            te->d_qi8, layer_dev + s.off_w, layer_dev + s.off_s, cb,
            te->d_si8, reinterpret_cast<const float*>(layer_dev + s.off_sch),
            nullptr, out_bf16, M, s.N, s.K, stream);
    } else if (s.fmt == FDIT_TE_DTYPE_INT8) {
        if (s.convrot) {
            if (!i8_convrot_ready) {
                ce = fdit_convrot_quant_i8_bf16(x_bf16, te->d_qi8, te->d_si8, M, s.K, stream);
                if (ce != cudaSuccess) return ce;
            }
        } else {
            if (!i8_plain_ready) {
                q3_quant_i8_rowwise_bf16_kernel<<<static_cast<uint32_t>(M), 256, 0, stream>>>(
                    x_bf16, te->d_qi8, te->d_si8, s.K);
            }
        }
        ce = fdit_int8_gemm_bf16(
            te->lt, te->d_qi8, reinterpret_cast<const int8_t*>(layer_dev + s.off_w),
            te->d_si8, reinterpret_cast<const float*>(layer_dev + s.off_s),
            nullptr, out_bf16, te->d_scr_i32, te->d_lt_ws, kLtWsBytes,
            M, s.N, s.K, stream);
    } else {
        /* BF16 (or FP16 pre-converted to BF16 at pack time) */
        ce = fdit_bf16_gemm_bf16(te->lt, x_bf16, layer_dev + s.off_w, out_bf16,
                                 te->d_lt_ws, kLtWsBytes, M, s.N, s.K, stream);
    }
    if (ce != cudaSuccess) return ce;

    if (s.has_bias) {
        const __nv_bfloat16* bias_p = reinterpret_cast<const __nv_bfloat16*>(layer_dev + s.off_bias);
        if (!sol_legacy && (reinterpret_cast<uintptr_t>(out_bf16) & 15u) == 0u &&
            (reinterpret_cast<uintptr_t>(bias_p) & 15u) == 0u && (s.N & 7) == 0) {
            const uint32_t gx = static_cast<uint32_t>(((s.N >> 3) + 255) / 256);
            q3_add_bias_bf16_sol_kernel<<<dim3(gx, static_cast<uint32_t>(M)), 256, 0, stream>>>(
                out_bf16, bias_p, s.N);
        } else {
            int64_t tot8 = static_cast<int64_t>(M) * (s.N >> 3);
            int32_t bg = static_cast<int32_t>(std::min<int64_t>((tot8 + 255) / 256, 4096));
            q3_add_bias_bf16_kernel<<<static_cast<uint32_t>(bg), 256, 0, stream>>>(
                out_bf16, bias_p, M, s.N);
        }
    }
    return cudaGetLastError();
}

static inline void pack_matching_extracts(
    fdit_qwen3_te* te,
    int32_t hidden_state_idx,
    __nv_bfloat16* d_out,
    int32_t M,
    cudaStream_t stream)
{
    const int32_t H = te->info.hidden_size;
    const int32_t K = te->info.num_extract;
    const int64_t tot8 = static_cast<int64_t>(M) * (H >> 3);
    const uint32_t grid = static_cast<uint32_t>(std::min<int64_t>((tot8 + 255) / 256, 4096));
    const char* sol_legacy_env = getenv("FDIT_QWEN3_TE_SOL_LEGACY");
    const bool sol_legacy = (sol_legacy_env != nullptr && strcmp(sol_legacy_env, "1") == 0);
    const bool vec_ok = !sol_legacy &&
                        ((reinterpret_cast<uintptr_t>(te->d_x) & 15u) == 0u &&
                         (reinterpret_cast<uintptr_t>(d_out) & 15u) == 0u && (H & 7) == 0);
    for (int32_t slot = 0; slot < K; ++slot) {
        if (te->extract_layers[slot] == hidden_state_idx) {
            if (vec_ok) {
                const uint32_t gx = static_cast<uint32_t>(((H >> 3) + 255) / 256);
                q3_pack_extract_layer_bf16_sol_kernel<<<dim3(gx, static_cast<uint32_t>(M)), 256, 0, stream>>>(
                    te->d_x, d_out, H, K, slot);
            } else {
                q3_pack_extract_layer_bf16_kernel<<<grid, 256, 0, stream>>>(
                    te->d_x, d_out, M, H, K, slot);
            }
        }
    }
}

static int32_t gather_and_upload_embeddings(
    fdit_qwen3_te* te,
    const int32_t* token_ids,
    int32_t M,
    int32_t M_pad16,
    cudaStream_t stream)
{
    const int32_t vocab = te->info.vocab_size;
    const int32_t H = te->info.hidden_size;
    for (int32_t t = 0; t < M; ++t) {
        if (token_ids[t] < 0 || token_ids[t] >= vocab) return -3;
    }

    const uint8_t* w_base = te->mmap_file.data + te->data_base_off + te->embed.w_off;
    const uint8_t* s_base = te->mmap_file.data + te->data_base_off + te->embed.s_off;
    const size_t s_eb = te->embed.per_row_scale ? dtype_elem_bytes(te->embed.s_dtype) : 0u;

    auto row_scale = [&](int32_t tok) -> float {
        if (!te->embed.per_row_scale) return te->embed.scalar_scale;
        float sc = 1.0f;
        (void)read_scalar_f32_host(s_base + static_cast<size_t>(tok) * s_eb, te->embed.s_dtype, s_eb, sc);
        return sc;
    };

    if (te->embed.convrot) {
        const size_t f32_bytes = static_cast<size_t>(M) * static_cast<size_t>(H) * sizeof(float);
        te->h_embed_stage.resize(f32_bytes);
        float* dst = reinterpret_cast<float*>(te->h_embed_stage.data());
        for (int32_t t = 0; t < M; ++t) {
            int32_t tok = token_ids[t];
            float* dr = dst + static_cast<size_t>(t) * static_cast<size_t>(H);
            if (te->embed.fmt == FDIT_TE_DTYPE_INT8) {
                const int8_t* sr = reinterpret_cast<const int8_t*>(w_base) + static_cast<size_t>(tok) * static_cast<size_t>(H);
                float sc = row_scale(tok);
                for (int32_t c = 0; c < H; ++c) dr[c] = static_cast<float>(sr[c]) * sc;
            } else if (te->embed.fmt == FDIT_TE_DTYPE_FP8) {
                const uint8_t* sr = w_base + static_cast<size_t>(tok) * static_cast<size_t>(H);
                float sc = row_scale(tok);
                for (int32_t c = 0; c < H; ++c) dr[c] = fp8_e4m3fn_to_f32_host(sr[c]) * sc;
            } else {
                const uint8_t* sr = w_base + static_cast<size_t>(tok) * static_cast<size_t>(H) * 2u;
                copy_as_f32_host(dr, sr, te->embed.w_dtype, static_cast<size_t>(H));
            }
        }
        float* d_emb_f32 = reinterpret_cast<float*>(te->d_work);
        if (cudaMemcpyAsync(d_emb_f32, te->h_embed_stage.data(), f32_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            return -21;
        }
        /* Un-rotate with symmetric involutory Regular FWHT-256 (H_256^{-1} = H_256)! */
        if (fdit_fwht256_f32(d_emb_f32, d_emb_f32, M, H, stream) != cudaSuccess) {
            return -22;
        }
        const int64_t tot4 = static_cast<int64_t>(M_pad16) * (H >> 2);
        const uint32_t grid = static_cast<uint32_t>(std::min<int64_t>((tot4 + 255) / 256, 4096));
        q3_f32_to_bf16_pad_kernel<<<grid, 256, 0, stream>>>(d_emb_f32, te->d_x, M, M_pad16, H);
    } else {
        const size_t bf_bytes = static_cast<size_t>(M_pad16) * static_cast<size_t>(H) * 2u;
        te->h_embed_stage.resize(bf_bytes);
        uint16_t* dst = reinterpret_cast<uint16_t*>(te->h_embed_stage.data());
        for (int32_t t = 0; t < M; ++t) {
            int32_t tok = token_ids[t];
            uint16_t* dr = dst + static_cast<size_t>(t) * static_cast<size_t>(H);
            if (te->embed.fmt == FDIT_TE_DTYPE_BF16) {
                memcpy(dr, w_base + static_cast<size_t>(tok) * static_cast<size_t>(H) * 2u, static_cast<size_t>(H) * 2u);
            } else if (te->embed.fmt == FDIT_TE_DTYPE_FP16) {
                const uint8_t* sr = w_base + static_cast<size_t>(tok) * static_cast<size_t>(H) * 2u;
                copy_as_bf16_host(dr, sr, "F16", static_cast<size_t>(H));
            } else if (te->embed.fmt == FDIT_TE_DTYPE_FP8) {
                const uint8_t* sr = w_base + static_cast<size_t>(tok) * static_cast<size_t>(H);
                float sc = row_scale(tok);
                for (int32_t c = 0; c < H; ++c) dr[c] = f32_to_bf16_rn_host(fp8_e4m3fn_to_f32_host(sr[c]) * sc);
            } else {
                const int8_t* sr = reinterpret_cast<const int8_t*>(w_base) + static_cast<size_t>(tok) * static_cast<size_t>(H);
                float sc = row_scale(tok);
                for (int32_t c = 0; c < H; ++c) dr[c] = f32_to_bf16_rn_host(static_cast<float>(sr[c]) * sc);
            }
        }
        if (M_pad16 > M) {
            memset(dst + static_cast<size_t>(M) * static_cast<size_t>(H), 0,
                   static_cast<size_t>(M_pad16 - M) * static_cast<size_t>(H) * 2u);
        }
        if (cudaMemcpyAsync(te->d_x, te->h_embed_stage.data(), bf_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            return -21;
        }
    }
    return 0;
}

} /* anonymous namespace */

extern "C" {

FDIT_API int32_t fdit_qwen3_te_create(
    const char* safetensors_path,
    int32_t mode,
    const int32_t* extract_layers,
    int32_t num_extract,
    fdit_qwen3_te_t** out_te)
{
    if (!safetensors_path || !safetensors_path[0] || !out_te) return -1;
    *out_te = nullptr;
    if (mode != FDIT_TE_MODE_AUTO && mode != FDIT_TE_MODE_RESIDENT && mode != FDIT_TE_MODE_STREAM) return -2;
    if ((extract_layers == nullptr) != (num_extract == 0)) return -2;
    if (num_extract < 0 || num_extract > kMaxExtractLayers) return -2;

    try {
    std::unique_ptr<fdit_qwen3_te> te(new (std::nothrow) fdit_qwen3_te());
    if (!te) return -3;
    te->requested_mode = mode;

    if (!te->mmap_file.open_ro(safetensors_path)) return -4;
    if (!fdit::parse_safetensors_header(te->mmap_file.data, te->mmap_file.size, te->data_base_off, te->tmap)) {
        return -5;
    }

    /* Auto-detect key prefix ("model.", "model.language_model.", "language_model.model.", or ""). */
    const char* candidates[4] = {"model.", "model.language_model.", "language_model.model.", ""};
    const fdit::StTensorInfo* emb_i = nullptr;
    for (int ci = 0; ci < 4; ++ci) {
        std::string k = std::string(candidates[ci]) + "embed_tokens.weight";
        if (const auto* ti = find_tensor(te.get(), k)) {
            te->prefix = candidates[ci];
            emb_i = ti;
            break;
        }
    }
    if (!emb_i || emb_i->shape.size() != 2) return -6;

    const int32_t vocab = static_cast<int32_t>(emb_i->shape[0]);
    const int32_t H     = static_cast<int32_t>(emb_i->shape[1]);
    if (vocab <= 0 || H <= 0 || (H & 7) != 0) return -6;

    /* Parse CPU-mmapped embed_tokens metadata (0 B VRAM!). */
    {
        const std::string stem = te->prefix + "embed_tokens";
        te->embed.k_w = stem + ".weight";
        te->embed.w_dtype = emb_i->dtype;
        te->embed.w_off = static_cast<size_t>(emb_i->begin);
        ComfyQuantMeta cq;
        if (const auto* cqi = find_tensor(te.get(), stem + ".comfy_quant")) {
            cq = parse_comfy_quant_json(tensor_ptr(te.get(), *cqi), tensor_bytes(*cqi));
        }
        te->embed.convrot = cq.convrot;
        if (te->embed.convrot && (cq.convrot_groupsize != 256 || (H & 255) != 0)) return -6;

        if (emb_i->dtype == "BF16") te->embed.fmt = FDIT_TE_DTYPE_BF16;
        else if (emb_i->dtype == "F16") te->embed.fmt = FDIT_TE_DTYPE_FP16;
        else if (emb_i->dtype == "F8_E4M3") te->embed.fmt = FDIT_TE_DTYPE_FP8;
        else if (emb_i->dtype == "I8") te->embed.fmt = FDIT_TE_DTYPE_INT8;
        else return -6;

        if (te->embed.fmt == FDIT_TE_DTYPE_FP8 || te->embed.fmt == FDIT_TE_DTYPE_INT8) {
            const std::string ks = stem + ".weight_scale";
            if (const auto* si = find_tensor(te.get(), ks)) {
                int64_t sn = tensor_numel(*si);
                if (sn == 1) {
                    te->embed.per_row_scale = false;
                    if (!read_scalar_f32_host(tensor_ptr(te.get(), *si), si->dtype, tensor_bytes(*si), te->embed.scalar_scale)) {
                        return -6;
                    }
                } else if (sn == vocab) {
                    te->embed.per_row_scale = true;
                    te->embed.k_s = ks;
                    te->embed.s_dtype = si->dtype;
                    te->embed.s_off = static_cast<size_t>(si->begin);
                    if (!is_f16_bf16_f32(si->dtype)) return -6;
                } else {
                    return -6;
                }
            } else if (te->embed.fmt == FDIT_TE_DTYPE_INT8) {
                return -6;
            }
        }
    }

    /* Count total transformer layers present in checkpoint. */
    int32_t num_total = 0;
    while (num_total < 256) {
        std::string ls = te->prefix + "layers." + std::to_string(num_total) + ".self_attn.q_proj";
        if (find_tensor(te.get(), ls + ".weight") || find_tensor(te.get(), ls + ".qdata_nvfp4")) {
            ++num_total;
        } else {
            break;
        }
    }
    if (num_total <= 0) return -7;

    /* Resolve extract_layers (default FLUX.2 Klein {9, 18, 27}). */
    int32_t k_ext = 0;
    if (!extract_layers || num_extract == 0) {
        const int32_t def3[3] = {9, 18, 27};
        if (num_total < 27) return -7;
        k_ext = 3;
        for (int32_t i = 0; i < 3; ++i) te->extract_layers[i] = def3[i];
    } else {
        k_ext = num_extract;
        for (int32_t i = 0; i < k_ext; ++i) {
            if (extract_layers[i] < 0 || extract_layers[i] > num_total) return -2;
            te->extract_layers[i] = extract_layers[i];
        }
    }
    int32_t num_active = 0;
    for (int32_t i = 0; i < k_ext; ++i) {
        if (te->extract_layers[i] > num_active) num_active = te->extract_layers[i];
    }

    /* Auto-detect attention & MLP shapes from layer 0 (supports q_dim != hidden_size, e.g. Qwen3-4B!). */
    const std::string l0 = te->prefix + "layers.0.";
    const auto* q0 = find_tensor(te.get(), l0 + "self_attn.q_proj.weight");
    if (!q0) q0 = find_tensor(te.get(), l0 + "self_attn.q_proj.qdata_nvfp4");
    const auto* k0 = find_tensor(te.get(), l0 + "self_attn.k_proj.weight");
    if (!k0) k0 = find_tensor(te.get(), l0 + "self_attn.k_proj.qdata_nvfp4");
    const auto* g0 = find_tensor(te.get(), l0 + "mlp.gate_proj.weight");
    if (!g0) g0 = find_tensor(te.get(), l0 + "mlp.gate_proj.qdata_nvfp4");
    if (!q0 || !k0 || !g0 || q0->shape.size() != 2 || k0->shape.size() != 2 || g0->shape.size() != 2) return -7;

    const auto* qn0 = find_tensor(te.get(), l0 + "self_attn.q_norm.weight");
    const auto* kn0 = find_tensor(te.get(), l0 + "self_attn.k_norm.weight");
    const bool has_qk_norm = (qn0 != nullptr && kn0 != nullptr);
    int32_t head_dim = 128;
    if (has_qk_norm) {
        if (qn0->shape.size() != 1 || kn0->shape.size() != 1 || qn0->shape[0] != kn0->shape[0]) return -7;
        head_dim = static_cast<int32_t>(qn0->shape[0]);
    }
    if (head_dim != 128) return -8; /* FA-2 & QKNorm+RoPE specialized for D=128 */

    const int32_t q_dim  = static_cast<int32_t>(q0->shape[0]);
    const int32_t kv_dim = static_cast<int32_t>(k0->shape[0]);
    const int32_t inter  = static_cast<int32_t>(g0->shape[0]);
    if (q_dim <= 0 || kv_dim <= 0 || inter <= 0 ||
        (q_dim % head_dim) != 0 || (kv_dim % head_dim) != 0 || (inter & 15) != 0) {
        return -7;
    }
    const int32_t q_heads  = q_dim / head_dim;
    const int32_t kv_heads = kv_dim / head_dim;
    if (q_heads <= 0 || q_heads > 65535 || kv_heads <= 0 || (q_heads % kv_heads) != 0) return -7;

    te->info.vocab_size        = vocab;
    te->info.hidden_size       = H;
    te->info.num_layers_total  = num_total;
    te->info.num_layers_active = num_active;
    te->info.q_heads           = q_heads;
    te->info.kv_heads          = kv_heads;
    te->info.head_dim          = head_dim;
    te->info.q_dim             = q_dim;
    te->info.kv_dim            = kv_dim;
    te->info.intermediate_size = inter;
    te->info.has_qk_norm       = has_qk_norm ? 1 : 0;
    te->info.num_extract       = k_ext;
    te->info.out_dim           = k_ext * H;
    te->info.embed_dtype       = te->embed.fmt;
    te->info.embed_convrot     = te->embed.convrot ? 1 : 0;
    /* Smart STREAM auto-W4A16 is resolved in load_gpu_resources() once active_mode settles. */
    te->info.native_nvfp4_hw   = 0;
    const bool is_vl = (find_tensor(te.get(), "visual.patch_embed.proj.weight") != nullptr) ||
                       (find_tensor(te.get(), "model.visual.patch_embed.proj.weight") != nullptr);
    te->is_vl                  = is_vl;
    const bool is_mistral3 = (!has_qk_norm && !is_vl && vocab == 131072 && H == 5120);
    te->info.rope_theta        = env_f32_or("FDIT_TE_ROPE_THETA",
                                            is_vl ? 5000000.0f : (is_mistral3 ? 1000000000.0f : 1000000.0f));
    te->info.rms_norm_eps      = env_f32_or("FDIT_TE_RMS_EPS", is_mistral3 ? 1e-5f : 1e-6f);

    /* Early-exit truncation: ONLY parse & lay out layers 0..num_active-1! */
    te->layers.resize(static_cast<size_t>(num_active));
    te->resident_layer_offs.resize(static_cast<size_t>(num_active));
    te->total_packed_bytes = 0;
    te->max_layer_bytes = 0;

    for (int32_t i = 0; i < num_active; ++i) {
        LayerSpec& ls = te->layers[static_cast<size_t>(i)];
        const std::string lp = te->prefix + "layers." + std::to_string(i) + ".";
        ls.k_in_norm   = lp + "input_layernorm.weight";
        ls.k_post_norm = lp + "post_attention_layernorm.weight";
        const auto* in_ni = find_tensor(te.get(), ls.k_in_norm);
        const auto* po_ni = find_tensor(te.get(), ls.k_post_norm);
        if (!in_ni || !po_ni || tensor_numel(*in_ni) != H || tensor_numel(*po_ni) != H ||
            !is_f16_bf16_f32(in_ni->dtype) || !is_f16_bf16_f32(po_ni->dtype)) return -9;

        size_t cur = 0;
        ls.off_in_norm = cur;
        cur = align_up(cur + static_cast<size_t>(H) * 2u);
        ls.off_post_norm = cur;
        cur = align_up(cur + static_cast<size_t>(H) * 2u);
        ls.has_qk_norm = has_qk_norm;
        if (has_qk_norm) {
            ls.k_q_norm = lp + "self_attn.q_norm.weight";
            ls.k_k_norm = lp + "self_attn.k_norm.weight";
            const auto* qni = find_tensor(te.get(), ls.k_q_norm);
            const auto* kni = find_tensor(te.get(), ls.k_k_norm);
            if (!qni || !kni || tensor_numel(*qni) != head_dim || tensor_numel(*kni) != head_dim ||
                !is_f16_bf16_f32(qni->dtype) || !is_f16_bf16_f32(kni->dtype)) return -9;
            ls.off_q_norm = cur;
            cur = align_up(cur + static_cast<size_t>(head_dim) * 2u);
            ls.off_k_norm = cur;
            cur = align_up(cur + static_cast<size_t>(head_dim) * 2u);
        }

        if (!parse_linear_spec(te.get(), lp + "self_attn.q_proj", q_dim, H, ls.q_proj, cur) ||
            !parse_linear_spec(te.get(), lp + "self_attn.k_proj", kv_dim, H, ls.k_proj, cur) ||
            !parse_linear_spec(te.get(), lp + "self_attn.v_proj", kv_dim, H, ls.v_proj, cur) ||
            !parse_linear_spec(te.get(), lp + "self_attn.o_proj", H, q_dim, ls.o_proj, cur) ||
            !parse_linear_spec(te.get(), lp + "mlp.gate_proj", inter, H, ls.gate_proj, cur) ||
            !parse_linear_spec(te.get(), lp + "mlp.up_proj", inter, H, ls.up_proj, cur) ||
            !parse_linear_spec(te.get(), lp + "mlp.down_proj", H, inter, ls.down_proj, cur)) {
            return -9;
        }

        ls.total_bytes = align_up(cur);
        te->resident_layer_offs[static_cast<size_t>(i)] = te->total_packed_bytes;
        te->total_packed_bytes += ls.total_bytes;
        if (ls.total_bytes > te->max_layer_bytes) te->max_layer_bytes = ls.total_bytes;
    }

    int32_t lrc = load_gpu_resources(te.get());
    if (lrc != 0) return lrc;

    *out_te = te.release();
    return 0;
    } catch (...) {
        return -99;
    }
}

FDIT_API int32_t fdit_qwen3_te_get_info(
    const fdit_qwen3_te_t* te,
    FditQwen3TeInfo* out_info)
{
    if (!te || !out_info) return -1;
    *out_info = te->info;
    return 0;
}

FDIT_API int32_t fdit_qwen3_te_encode_ids(
    fdit_qwen3_te_t* te,
    const int32_t* token_ids_host,
    const uint8_t* attn_mask_host,
    int32_t seq_len,
    void* out_bf16,
    int32_t out_is_device,
    cudaStream_t stream)
{
    if (!te || !token_ids_host || !out_bf16) return -1;
    if (seq_len <= 0 || seq_len > kMaxSeqLen) return -2;
    if (out_is_device != 0 && (reinterpret_cast<uintptr_t>(out_bf16) & 15u) != 0u) return -2;
    if (static_cast<int64_t>(seq_len) * static_cast<int64_t>(te->info.hidden_size) > static_cast<int64_t>(INT32_MAX))
        return -2;

    try {
    struct SyncOnErr {
        fdit_qwen3_te* te;
        cudaStream_t s;
        bool active = false;
        ~SyncOnErr() {
            if (active) {
                (void)cudaStreamSynchronize(s);
                if (te->info.active_mode == FDIT_TE_MODE_STREAM) te->streamer.reset_idle();
            }
        }
    } err_guard{te, stream, false};

    if (!te->info.is_loaded) {
        int32_t lrc = load_gpu_resources(te);
        if (lrc != 0) return lrc;
    }

    auto t0 = std::chrono::steady_clock::now();
    const bool need_out_stage = (out_is_device == 0);
    int32_t src = ensure_scratch(te, seq_len, need_out_stage);
    if (src != 0) return src;

    const int32_t M       = seq_len;
    const int32_t M_pad16 = round_up_i32(M, 16);
    const int32_t H       = te->info.hidden_size;
    const int32_t q_dim   = te->info.q_dim;
    const int32_t kv_dim  = te->info.kv_dim;
    const int32_t q_h     = te->info.q_heads;
    const int32_t kv_h    = te->info.kv_heads;
    const int32_t inter   = te->info.intermediate_size;
    const float   eps     = te->info.rms_norm_eps;
    const bool    hw_fp4  = (te->info.native_nvfp4_hw != 0);

    __nv_bfloat16* d_out = need_out_stage ? te->d_out_stage : static_cast<__nv_bfloat16*>(out_bf16);

    /* Optional attention mask upload (1=valid key, 0=masked pad key) + Qwen3-VL position_ids
     * matching transformers 4.57 / ComfyUI Flux3Qwen3VL: (cumsum(mask)-1).masked_fill(mask==0, 1). */
    const uint8_t* d_mask_use = nullptr;
    const float* d_pos_use = nullptr;
    if (attn_mask_host != nullptr) {
        if (cudaMemcpyAsync(te->d_mask, attn_mask_host, static_cast<size_t>(M),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            return -23;
        }
        d_mask_use = te->d_mask;
        if (te->is_vl) {
            te->h_pos_stage.resize(static_cast<size_t>(M));
            int32_t csum = 0;
            for (int32_t t = 0; t < M; ++t) {
                if (attn_mask_host[t] != 0) {
                    ++csum;
                    te->h_pos_stage[static_cast<size_t>(t)] = static_cast<float>(csum - 1);
                } else {
                    te->h_pos_stage[static_cast<size_t>(t)] = 1.0f;
                }
            }
            if (cudaMemcpyAsync(te->d_pos_ids, te->h_pos_stage.data(),
                                static_cast<size_t>(M) * sizeof(float),
                                cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                return -23;
            }
            d_pos_use = te->d_pos_ids;
        }
    }

    /* Zero-VRAM CPU mmap embed_tokens lookup + optional GPU Regular FWHT-256 un-rotate. */
    int32_t erc = gather_and_upload_embeddings(te, token_ids_host, M, M_pad16, stream);
    if (erc != 0) { (void)cudaStreamSynchronize(stream); return erc; }
    err_guard.active = true;

    /* Extract hidden_states[0] if requested (raw embed_tokens). */
    pack_matching_extracts(te, 0, d_out, M, stream);

    /* Compute work buffer sub-slices (Attn & MLP lifetimes are disjoint!). */
    const size_t q_b  = align_up(static_cast<size_t>(M_pad16) * static_cast<size_t>(q_dim) * 2u);
    const size_t kv_b = align_up(static_cast<size_t>(M_pad16) * static_cast<size_t>(kv_dim) * 2u);
    __nv_bfloat16* d_q    = reinterpret_cast<__nv_bfloat16*>(te->d_work);
    __nv_bfloat16* d_k    = reinterpret_cast<__nv_bfloat16*>(te->d_work + q_b);
    __nv_bfloat16* d_v    = reinterpret_cast<__nv_bfloat16*>(te->d_work + q_b + kv_b);
    __nv_bfloat16* d_attn = reinterpret_cast<__nv_bfloat16*>(te->d_work + q_b + 2u * kv_b);

    const size_t g_b = align_up(static_cast<size_t>(M_pad16) * static_cast<size_t>(inter) * 2u);
    __nv_bfloat16* d_gate = reinterpret_cast<__nv_bfloat16*>(te->d_work);
    __nv_bfloat16* d_up   = reinterpret_cast<__nv_bfloat16*>(te->d_work + g_b);

    const int32_t n_act = te->info.num_layers_active;
    const bool streaming = (te->info.active_mode == FDIT_TE_MODE_STREAM);

    if (streaming && n_act > 0) {
        if (te->streamer.prefetch(0, te->h_layers[0]->ptr, te->layers[0].total_bytes) != cudaSuccess) {
            return -24;
        }
    }

    const uint32_t fa_grid_x = static_cast<uint32_t>((M + kQ3FA_Br - 1) / kQ3FA_Br);
    const dim3 rope_grid(static_cast<uint32_t>(M), static_cast<uint32_t>((q_h + kv_h + 3) / 4));
    const dim3 fa_grid(fa_grid_x, static_cast<uint32_t>(q_h));

    for (int32_t i = 0; i < n_act; ++i) {
        const LayerSpec& ls = te->layers[static_cast<size_t>(i)];
        const uint8_t* ldev = nullptr;
        const int slot = i & 1;

        if (streaming) {
            void* sptr = nullptr;
            if (te->streamer.acquire(slot, stream, &sptr) != cudaSuccess) {
                (void)cudaStreamSynchronize(stream);
                te->streamer.reset_idle();
                return -25;
            }
            ldev = static_cast<const uint8_t*>(sptr);
            if (i + 1 < n_act) {
                const int nxt = (i + 1) & 1;
                if (te->streamer.prefetch(nxt, te->h_layers[static_cast<size_t>(i + 1)]->ptr,
                                          te->layers[static_cast<size_t>(i + 1)].total_bytes) != cudaSuccess) {
                    (void)cudaStreamSynchronize(stream);
                    te->streamer.reset_idle();
                    return -26;
                }
            }
        } else {
            ldev = te->d_resident_arena + te->resident_layer_offs[static_cast<size_t>(i)];
        }

        const __nv_bfloat16* in_nw   = reinterpret_cast<const __nv_bfloat16*>(ldev + ls.off_in_norm);
        const __nv_bfloat16* post_nw = reinterpret_cast<const __nv_bfloat16*>(ldev + ls.off_post_norm);
        const __nv_bfloat16* q_nw    = ls.has_qk_norm ? reinterpret_cast<const __nv_bfloat16*>(ldev + ls.off_q_norm) : nullptr;
        const __nv_bfloat16* k_nw    = ls.has_qk_norm ? reinterpret_cast<const __nv_bfloat16*>(ldev + ls.off_k_norm) : nullptr;

        /* 1. Input RMSNorm (fused with previous layer's MLP residual add for i > 0!). */
        if (i == 0) {
            q3_rmsnorm_bf16_kernel<<<static_cast<uint32_t>(M), 256, 0, stream>>>(
                te->d_x, in_nw, te->d_norm, H, eps);
        } else {
            q3_res_add_rmsnorm_bf16_kernel<<<static_cast<uint32_t>(M), 256, 0, stream>>>(
                te->d_x, te->d_delta, in_nw, te->d_norm, H, eps);
            /* d_x now holds exact post-(i-1) residual = HF hidden_states[i]! */
            pack_matching_extracts(te, i, d_out, M, stream);
        }

        /* 2. Shared activation quantization ONCE across (q_proj, k_proj, v_proj)! */
        auto is_shared_nv = [hw_fp4](const LinearSpec& s) {
            return hw_fp4 && s.fmt == FDIT_TE_DTYPE_NVFP4 && !s.has_inv_smooth;
        };
        auto is_shared_i8_cr = [](const LinearSpec& s) {
            return (s.fmt == FDIT_TE_DTYPE_W4A8 || s.fmt == FDIT_TE_DTYPE_INT8) && s.convrot;
        };
        auto is_shared_i8_pl = [](const LinearSpec& s) {
            return (s.fmt == FDIT_TE_DTYPE_W4A8 || s.fmt == FDIT_TE_DTYPE_INT8) && !s.convrot;
        };

        const bool qkv_any_smooth_nv =
            (hw_fp4 && ls.q_proj.fmt == FDIT_TE_DTYPE_NVFP4 && ls.q_proj.has_inv_smooth) ||
            (hw_fp4 && ls.k_proj.fmt == FDIT_TE_DTYPE_NVFP4 && ls.k_proj.has_inv_smooth) ||
            (hw_fp4 && ls.v_proj.fmt == FDIT_TE_DTYPE_NVFP4 && ls.v_proj.has_inv_smooth);
        const bool qkv_has_cr = is_shared_i8_cr(ls.q_proj) || is_shared_i8_cr(ls.k_proj) || is_shared_i8_cr(ls.v_proj);
        const bool qkv_has_pl = is_shared_i8_pl(ls.q_proj) || is_shared_i8_pl(ls.k_proj) || is_shared_i8_pl(ls.v_proj);
        bool qkv_nv_ok = false, qkv_cr_ok = false, qkv_pl_ok = false;
        cudaError_t ce = cudaSuccess;
        if (!qkv_any_smooth_nv && (is_shared_nv(ls.q_proj) || is_shared_nv(ls.k_proj) || is_shared_nv(ls.v_proj))) {
            ce = fdit_nvfp4_quant_bf16(te->d_norm, nullptr, te->d_qx, te->d_bsx, te->d_tsx, M, H, stream);
            qkv_nv_ok = (ce == cudaSuccess);
        }
        if (ce == cudaSuccess && qkv_has_cr && !qkv_has_pl) {
            ce = fdit_convrot_quant_i8_bf16(te->d_norm, te->d_qi8, te->d_si8, M, H, stream);
            qkv_cr_ok = (ce == cudaSuccess);
        } else if (ce == cudaSuccess && qkv_has_pl && !qkv_has_cr) {
            q3_quant_i8_rowwise_bf16_kernel<<<static_cast<uint32_t>(M), 256, 0, stream>>>(
                te->d_norm, te->d_qi8, te->d_si8, H);
            qkv_pl_ok = true;
        }

        if (ce == cudaSuccess) ce = run_linear_gemm(te, ls.q_proj, ldev, te->d_norm, d_q, M, M_pad16, qkv_nv_ok, qkv_cr_ok, qkv_pl_ok, stream);
        if (ce == cudaSuccess) ce = run_linear_gemm(te, ls.k_proj, ldev, te->d_norm, d_k, M, M_pad16, qkv_nv_ok, qkv_cr_ok, qkv_pl_ok, stream);
        if (ce == cudaSuccess) ce = run_linear_gemm(te, ls.v_proj, ldev, te->d_norm, d_v, M, M_pad16, qkv_nv_ok, qkv_cr_ok, qkv_pl_ok, stream);
        if (ce != cudaSuccess) {
            if (streaming) { (void)cudaStreamSynchronize(stream); te->streamer.reset_idle(); }
            return -30;
        }

        /* 3. Fused QKNorm + 1D Split-Half NeoX RoPE (single launch for Q & K). */
        q3_qknorm_rope_neox_bf16_kernel<<<rope_grid, 128, 0, stream>>>(
            d_q, d_k, q_nw, k_nw, te->d_inv_freq, d_pos_use, M, q_h, kv_h, eps);

        /* 4. Causal GQA FlashAttention-2 (mma.sync.m16n8k16, D=128, zero [M,M] GMEM!). */
        q3_causal_gqa_flash_attn_bf16_kernel<<<fa_grid, 128, 0, stream>>>(
            d_q, d_k, d_v, d_mask_use, d_attn, M, q_h, kv_h);

        /* 5. Output projection -> d_delta. */
        ce = run_linear_gemm(te, ls.o_proj, ldev, d_attn, te->d_delta, M, M_pad16, false, false, false, stream);
        if (ce != cudaSuccess) {
            if (streaming) { (void)cudaStreamSynchronize(stream); te->streamer.reset_idle(); }
            return -31;
        }

        /* 6. Fused post-attention Residual-Add + RMSNorm. */
        q3_res_add_rmsnorm_bf16_kernel<<<static_cast<uint32_t>(M), 256, 0, stream>>>(
            te->d_x, te->d_delta, post_nw, te->d_norm, H, eps);

        /* 7. Shared activation quantization ONCE across (gate_proj, up_proj)! */
        const bool gu_any_smooth_nv =
            (hw_fp4 && ls.gate_proj.fmt == FDIT_TE_DTYPE_NVFP4 && ls.gate_proj.has_inv_smooth) ||
            (hw_fp4 && ls.up_proj.fmt == FDIT_TE_DTYPE_NVFP4 && ls.up_proj.has_inv_smooth);
        const bool gu_has_cr = is_shared_i8_cr(ls.gate_proj) || is_shared_i8_cr(ls.up_proj);
        const bool gu_has_pl = is_shared_i8_pl(ls.gate_proj) || is_shared_i8_pl(ls.up_proj);
        bool gu_nv_ok = false, gu_cr_ok = false, gu_pl_ok = false;
        if (!gu_any_smooth_nv && (is_shared_nv(ls.gate_proj) || is_shared_nv(ls.up_proj))) {
            ce = fdit_nvfp4_quant_bf16(te->d_norm, nullptr, te->d_qx, te->d_bsx, te->d_tsx, M, H, stream);
            gu_nv_ok = (ce == cudaSuccess);
        }
        if (ce == cudaSuccess && gu_has_cr && !gu_has_pl) {
            ce = fdit_convrot_quant_i8_bf16(te->d_norm, te->d_qi8, te->d_si8, M, H, stream);
            gu_cr_ok = (ce == cudaSuccess);
        } else if (ce == cudaSuccess && gu_has_pl && !gu_has_cr) {
            q3_quant_i8_rowwise_bf16_kernel<<<static_cast<uint32_t>(M), 256, 0, stream>>>(
                te->d_norm, te->d_qi8, te->d_si8, H);
            gu_pl_ok = true;
        }
        if (ce == cudaSuccess) ce = run_linear_gemm(te, ls.gate_proj, ldev, te->d_norm, d_gate, M, M_pad16, gu_nv_ok, gu_cr_ok, gu_pl_ok, stream);
        if (ce == cudaSuccess) ce = run_linear_gemm(te, ls.up_proj,   ldev, te->d_norm, d_up,   M, M_pad16, gu_nv_ok, gu_cr_ok, gu_pl_ok, stream);
        if (ce != cudaSuccess) {
            if (streaming) { (void)cudaStreamSynchronize(stream); te->streamer.reset_idle(); }
            return -32;
        }

        /* 8. SwiGLU(gate, up) + down_proj -> d_delta (fused direct -> NVFP4 when native!). */
        if (hw_fp4 && ls.down_proj.fmt == FDIT_TE_DTYPE_NVFP4) {
            const __nv_bfloat16* inv_s = ls.down_proj.has_inv_smooth
                ? reinterpret_cast<const __nv_bfloat16*>(ldev + ls.down_proj.off_inv_smooth) : nullptr;
            const int64_t tot8 = static_cast<int64_t>(M) * (inter >> 3);
            const int32_t n_ctas = static_cast<int32_t>(std::max<int64_t>(1, std::min<int64_t>((tot8 + 255) / 256, kMaxRedCtas)));
            q3_swiglu_sep_absmax_kernel<<<static_cast<uint32_t>(n_ctas), 256, 0, stream>>>(
                d_gate, d_up, inv_s, te->d_cta_max, M, inter);
            q3_reduce_max_to_tscale_kernel<<<1, 256, 0, stream>>>(te->d_cta_max, n_ctas, te->d_tsx);
            const int32_t m_pad128 = round_up_i32(M, 128);
            const int32_t ng = inter >> 4;
            dim3 qgrid(static_cast<uint32_t>(m_pad128), static_cast<uint32_t>((ng + 255) / 256));
            q3_swiglu_sep_nvfp4_quant_kernel<<<qgrid, 256, 0, stream>>>(
                d_gate, d_up, inv_s, te->d_tsx, te->d_qx, te->d_bsx, M, M_pad16, m_pad128, inter);
            ce = fdit_nvfp4_gemm_bf16(
                te->lt, te->d_qx, ldev + ls.down_proj.off_w,
                te->d_bsx, ldev + ls.down_proj.off_s,
                te->d_tsx, ls.down_proj.scalar_scale, te->d_alpha_beta,
                nullptr, te->d_delta, te->d_lt_ws, kLtWsBytes,
                M_pad16, H, inter, stream);
            if (ce == cudaSuccess && ls.down_proj.has_bias) {
                int64_t btot8 = static_cast<int64_t>(M) * (H >> 3);
                uint32_t bg = static_cast<uint32_t>(std::min<int64_t>((btot8 + 255) / 256, 4096));
                q3_add_bias_bf16_kernel<<<bg, 256, 0, stream>>>(
                    te->d_delta, reinterpret_cast<const __nv_bfloat16*>(ldev + ls.down_proj.off_bias), M, H);
                ce = cudaGetLastError();
            }
        } else {
            const int64_t tot8 = static_cast<int64_t>(M) * (inter >> 3);
            const uint32_t sg = static_cast<uint32_t>(std::min<int64_t>((tot8 + 255) / 256, 4096));
            q3_swiglu_mul_inplace_bf16_kernel<<<sg, 256, 0, stream>>>(d_gate, d_up, tot8);
            ce = run_linear_gemm(te, ls.down_proj, ldev, d_gate, te->d_delta, M, M_pad16, false, false, false, stream);
        }
        if (ce != cudaSuccess) {
            if (streaming) { (void)cudaStreamSynchronize(stream); te->streamer.reset_idle(); }
            return -33;
        }

        if (streaming) {
            if (te->streamer.release(slot, stream) != cudaSuccess) {
                (void)cudaStreamSynchronize(stream);
                te->streamer.reset_idle();
                return -27;
            }
        }
    }

    /* Final active layer residual add + extract (skips next-layer RMSNorm & blocks n_act..total-1!). */
    if (n_act > 0) {
        if (fdit_add_bf16(te->d_x, te->d_delta, te->d_x, M * H, stream) != cudaSuccess) {
            return -34;
        }
        pack_matching_extracts(te, n_act, d_out, M, stream);
    }

    if (need_out_stage) {
        const size_t out_bytes = static_cast<size_t>(M) * static_cast<size_t>(te->info.out_dim) * 2u;
        if (cudaMemcpyAsync(out_bf16, d_out, out_bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
            return -35;
        }
    }

    if (cudaStreamSynchronize(stream) != cudaSuccess) return -36;
    err_guard.active = false;
    te->info.encode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return 0;
    } catch (...) {
        return -99;
    }
}

FDIT_API void fdit_qwen3_te_unload(fdit_qwen3_te_t* te) {
    if (!te) return;
    te->streamer.destroy();
    te->h_layers.clear();
    if (te->d_resident_arena) { cudaFree(te->d_resident_arena); te->d_resident_arena = nullptr; }
    if (te->d_scratch)        { cudaFree(te->d_scratch);        te->d_scratch = nullptr; }
    if (te->d_inv_freq)       { cudaFree(te->d_inv_freq);       te->d_inv_freq = nullptr; }
    if (te->d_lt_ws)          { cudaFree(te->d_lt_ws);          te->d_lt_ws = nullptr; }
    if (te->lt)               { cublasLtDestroy(te->lt);        te->lt = nullptr; }

    te->scratch_bytes = 0;
    te->scratch_seq_cap = 0;
    te->scratch_has_out_stage = false;
    te->d_x = te->d_norm = te->d_delta = nullptr;
    te->d_work = te->d_qx = te->d_bsx = te->d_mask = nullptr;
    te->d_tsx = te->d_alpha_beta = te->d_cta_max = te->d_si8 = te->d_pos_ids = nullptr;
    te->d_qi8 = nullptr;
    te->d_scr_i32 = nullptr;
    te->d_w_deq = te->d_smooth_tmp = te->d_out_stage = nullptr;

    te->info.is_loaded = 0;
    te->info.weights_vram_bytes = 0;
    te->info.scratch_vram_bytes = 0;
    te->info.pinned_host_bytes = 0;
}

FDIT_API void fdit_qwen3_te_destroy(fdit_qwen3_te_t* te) {
    if (!te) return;
    fdit_qwen3_te_unload(te);
    te->mmap_file.close_file();
    delete te;
}

} /* extern "C" */
