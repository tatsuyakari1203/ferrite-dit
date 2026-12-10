/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Ferrite-DiT Phase L-4a — Native Zero-PyTorch MiniMax H3 Image DiT & Token Refiner.
 *
 * Architecture:
 *   - Unloadable 2-layer BF16 Token Refiner (condition_proj 5120->5376 + 2L RMSNorm
 *     transformer without RoPE + final RMSNorm). Frees 1.44 GiB once prompt is refined.
 *   - 50-layer packed single-stream asym_w4a8_int8 DiT:
 *       hidden=5376 (21*256), heads=56, head_dim=128 (inner=7168), ffn=14336 SwiGLU,
 *       latents_dim=24, patch_size=(1,2,2) (96), norm_eps=1e-5.
 *   - Reuses Ferrite-DiT core primitives:
 *       fdit_w4a8_gemm_bf16              (in-register 4-bit Lloyd-Max g16 + IMMA INT8 GEMM)
 *       fdit_convrot_quant_i8_bf16       (Regular FWHT-256 + rowwise symmetric INT8)
 *       fdit_swiglu_convrot_quant_i8_bf16(SwiGLU + FWHT-256 + rowwise symmetric INT8)
 *       fdit_sage_attn_qkv_bf16          (native INT8 SageAttention-2)
 *       fdit_flash_attn_qkv_bf16         (pure BF16 FlashAttention-2)
 *       fdit_bf16_gemm_bf16              (cuBLASLt BF16 GEMM)
 *       fdit::DoubleBufBlockStreamer     (2-slot async PCIe pinned streaming)
 *   - Curve-basis AdaLN (adaln_t_table F32 [1025, 8], NO SiLU before adaln_proj.linear;
 *     slices unused audio modality 2 at load saving 27.7 MiB VRAM).
 *   - 3D partial split-half RoPE (rot_dim=96/128, 48 pairs via 3 warp xor-16 shuffles,
 *     0 B SMEM, 0 B stack!).
 *   - 6-head distilled PDD delta blending in FP32 island (video_patch_proj & video_out),
 *     negated output (-out) matching CONST flow.
 *   - Hardened safetensors validation (wrap-free tensor byte counts + non-overlapping
 *     data_offsets), try/catch(...) across all allocating extern "C" entry points,
 *     NaN/Inf input guards, 64-bit size_t indexing, STACK:0 LOCAL:0 on sm_80/86/89/120.
 */

#include "fdit_minimax_h3.h"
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
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

/* FD-W32i SoL forward declarations: kernels consumed by run_refiner_f32 inside the anonymous
 * namespace below; their full definitions live at file scope AFTER the namespace closes
 * (file-scope static __global__, outside any anonymous namespace). */
__global__ static void h3_add_bias_bf16_sol_kernel(__nv_bfloat16* y, const float* bias, int32_t D);
__global__ static void h3_swiglu_bf16_sol_kernel(const __nv_bfloat16* gu, __nv_bfloat16* act, int32_t H);

namespace {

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
#endif

constexpr int32_t kHidden        = 5376;
constexpr int32_t kTextDim       = 5120;
constexpr int32_t kHeads         = 56;
constexpr int32_t kHeadDim       = 128;
constexpr int32_t kInner         = kHeads * kHeadDim; /* 7168 */
constexpr int32_t kFfn           = 14336;
constexpr int32_t kLatCh         = 24;
constexpr int32_t kPatchDim      = kLatCh * 4;        /* 96 (1x2x2) */
constexpr int32_t kCurveGrid     = 1025;
constexpr int32_t kCurveDim      = 8;
constexpr int32_t kInvFreqLen    = 16;
constexpr int32_t kRopePairs     = 48;                /* rot_dim = 96 */
constexpr int32_t kGroupRot      = 256;
constexpr int32_t kWarpsHidden   = kHidden / kGroupRot; /* 21 warps = 672 thr! */
constexpr int32_t kW4Group       = 16;
constexpr int32_t kModalKeep     = 2;                 /* 0=visual, 1=text (skip 2=audio) */
constexpr int32_t kModalCkpt     = 3;
constexpr int32_t kAdaExpand     = 6;
constexpr float   kNormEps       = 1e-5f;
constexpr int32_t kDefaultMlpChk = 2048;
constexpr int32_t kMaxImgDim     = 32768;
constexpr int32_t kMaxLatDim     = kMaxImgDim / FDIT_H3_VAE_RATIO; /* 2048 */
constexpr int32_t kMaxTxtLen     = 4096;
constexpr int32_t kMaxNumRefs    = 64;
constexpr size_t  kAlign         = 256u;
constexpr size_t  kLtWsBytes     = 8u << 20;          /* 8 MiB cuBLASLt workspace */
constexpr double  kTwoPiD        = 6.283185307179586476925286766559;

constexpr float kDefaultPddSigmas[7] = {
    1.0f,
    0.9675236940383911f,
    0.8875485062599182f,
    0.75f,
    0.5327739119529724f,
    0.23200887441635132f,
    0.0f
};

static inline double now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

/* FD-W32i dynamic per-call SoL <-> LEGACY rollback: read FDIT_H3_DIT_LEGACY on EVERY
 * refine/forward invocation (NEVER cached in a static bool!) so tests can flip paths
 * in-process. Any value other than "0"/empty selects LEGACY. */
static bool h3_dit_use_legacy() {
    const char* e = std::getenv("FDIT_H3_DIT_LEGACY");
    if (!e || e[0] == '\0') return false;
    return !(e[0] == '0' && e[1] == '\0');
}

static inline bool safe_mul_size(size_t a, size_t b, size_t& out) {
    if (a != 0u && b > (std::numeric_limits<size_t>::max)() / a) return false;
    out = a * b;
    return true;
}

static inline bool safe_add_size(size_t a, size_t b, size_t& out) {
    if (b > (std::numeric_limits<size_t>::max)() - a) return false;
    out = a + b;
    return true;
}

static inline bool safe_align_up(size_t v, size_t& out) {
    size_t t = 0u;
    if (!safe_add_size(v, kAlign - 1u, t)) return false;
    out = t & ~(kAlign - 1u);
    return true;
}

static inline bool ptr_ranges_overlap(const void* a, size_t na, const void* b, size_t nb) {
    if (!a || !b || na == 0u || nb == 0u) return false;
    const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
    const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
    return (pa < pb) ? (na > static_cast<size_t>(pb - pa))
                     : (nb > static_cast<size_t>(pa - pb));
}

static bool validate_refs_and_overlap(
    const FditMinimaxH3RefImage* refs,
    int32_t num_refs,
    const void* out_ptr,
    size_t out_bytes,
    size_t* out_total_ref_tok)
{
    if (num_refs < 0 || num_refs > kMaxNumRefs) return false;
    if (num_refs > 0) {
        if (!refs) return false;
        size_t arr_bytes = 0u;
        if (!safe_mul_size(static_cast<size_t>(num_refs), sizeof(FditMinimaxH3RefImage), arr_bytes) ||
            ptr_ranges_overlap(out_ptr, out_bytes, refs, arr_bytes)) {
            return false;
        }
    }
    size_t total_tok = 0u;
    for (int32_t r = 0; r < num_refs; ++r) {
        const auto& rf = refs[r];
        if (!rf.lat_nchw_f32_host || rf.lat_h <= 0 || rf.lat_w <= 0 ||
            rf.lat_h > kMaxLatDim || rf.lat_w > kMaxLatDim ||
            !std::isfinite(rf.cond_noise_aug)) {
            return false;
        }
        size_t r_hw = 0u, r_elems = 0u, r_bytes = 0u;
        if (!safe_mul_size(static_cast<size_t>(rf.lat_h), static_cast<size_t>(rf.lat_w), r_hw) ||
            !safe_mul_size(r_hw, static_cast<size_t>(kLatCh), r_elems) ||
            !safe_mul_size(r_elems, sizeof(float), r_bytes) ||
            ptr_ranges_overlap(out_ptr, out_bytes, rf.lat_nchw_f32_host, r_bytes)) {
            return false;
        }
        const int32_t rph = (rf.lat_h + 1) & ~1;
        const int32_t rpw = (rf.lat_w + 1) & ~1;
        size_t rt = 0u;
        if (!safe_mul_size(static_cast<size_t>(rph / 2), static_cast<size_t>(rpw / 2), rt) ||
            !safe_add_size(total_tok, rt, total_tok)) {
            return false;
        }
    }
    if (out_total_ref_tok) *out_total_ref_tok = total_tok;
    return true;
}

struct DitDeleter {
    void operator()(FditMinimaxH3Dit* p) const noexcept {
        fdit_minimax_h3_dit_destroy(p);
    }
};
using DitPtr = std::unique_ptr<FditMinimaxH3Dit, DitDeleter>;

struct VaeDeleter {
    void operator()(FditMinimaxH3Vae* p) const noexcept {
        fdit_minimax_h3_vae_destroy(p);
    }
};
using VaePtr = std::unique_ptr<FditMinimaxH3Vae, VaeDeleter>;

static inline uint32_t div_up_u32(size_t n, uint32_t d) {
    return static_cast<uint32_t>((n + static_cast<size_t>(d) - 1u) / static_cast<size_t>(d));
}

static inline size_t dtype_elem_bytes(const std::string& dt) {
    if (dt == "F32" || dt == "I32" || dt == "U32") return 4u;
    if (dt == "F16" || dt == "BF16" || dt == "I16" || dt == "U16") return 2u;
    if (dt == "I8" || dt == "U8" || dt == "F8_E4M3" || dt == "F8_E5M2" || dt == "BOOL") return 1u;
    if (dt == "F64" || dt == "I64" || dt == "U64") return 8u;
    return 0u;
}

/* Wrap-free tensor byte-count & non-overlapping data_offsets validation. */
static bool validate_safetensors_map(
    const std::unordered_map<std::string, fdit::StTensorInfo>& tm,
    uint64_t payload_bytes)
{
    std::vector<std::pair<uint64_t, uint64_t>> spans;
    spans.reserve(tm.size());
    for (const auto& kv : tm) {
        const auto& ti = kv.second;
        if (ti.end < ti.begin || ti.end > payload_bytes) return false;
        const size_t eb = dtype_elem_bytes(ti.dtype);
        if (eb == 0u) return false;
        size_t elems = 1u;
        for (int64_t d : ti.shape) {
            if (d < 0) return false;
            if (!safe_mul_size(elems, static_cast<size_t>(d), elems)) return false;
        }
        size_t expected = 0u;
        if (!safe_mul_size(elems, eb, expected)) return false;
        if (static_cast<uint64_t>(expected) != (ti.end - ti.begin)) return false;
        if (ti.end > ti.begin) spans.emplace_back(ti.begin, ti.end);
    }
    std::sort(spans.begin(), spans.end());
    for (size_t i = 1u; i < spans.size(); ++i) {
        if (spans[i].first < spans[i - 1u].second) return false;
    }
    return true;
}

/* Parse optional __metadata__.config JSON for pdd_steps & pdd_sigmas (non-fatal fallback). */
static void parse_pdd_metadata(
    const uint8_t* data, size_t file_size,
    int32_t& out_steps, std::vector<float>& out_sigmas)
{
    out_steps = 0;
    out_sigmas.clear();
    if (file_size < 8u) return;
    uint64_t hdr_len = 0u;
    std::memcpy(&hdr_len, data, 8u);
    if (hdr_len == 0u || hdr_len > (128ULL << 20) || hdr_len > file_size - 8u) return;

    fdit::JsonCursor cur{reinterpret_cast<const char*>(data + 8u), static_cast<size_t>(hdr_len), 0u};
    if (!cur.consume('{')) return;
    std::string cfg_json;
    while (!cur.consume('}')) {
        std::string k;
        if (!cur.parse_string(k) || !cur.consume(':')) return;
        if (k == "__metadata__") {
            if (!cur.consume('{')) return;
            while (!cur.consume('}')) {
                std::string mk;
                if (!cur.parse_string(mk) || !cur.consume(':')) return;
                if (mk == "config") {
                    if (!cur.parse_string(cfg_json)) return;
                } else {
                    if (!cur.skip_value()) return;
                }
                (void)cur.consume(',');
            }
            break;
        } else {
            if (!cur.skip_value()) return;
        }
        if (!cur.consume(',')) break;
    }
    if (cfg_json.empty()) return;

    /* Locate "pdd_sigmas":[ ... ] safely via bounded string scan. */
    const size_t sp = cfg_json.find("\"pdd_sigmas\"");
    if (sp == std::string::npos) return;
    const size_t lb = cfg_json.find('[', sp);
    const size_t rb = (lb != std::string::npos) ? cfg_json.find(']', lb) : std::string::npos;
    if (lb == std::string::npos || rb == std::string::npos || rb <= lb + 1u) return;

    std::vector<float> vals;
    const char* p = cfg_json.c_str() + lb + 1u;
    const char* end = cfg_json.c_str() + rb;
    while (p < end && vals.size() <= static_cast<size_t>(FDIT_H3_MAX_PDD_STEPS + 1)) {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == ',')) ++p;
        if (p >= end) break;
        char* ep = nullptr;
        const double dv = std::strtod(p, &ep);
        if (ep == p || !std::isfinite(dv) || dv < -1e-4 || dv > 1.0001) return;
        vals.push_back(static_cast<float>(std::min(1.0, std::max(0.0, dv))));
        p = ep;
    }
    if (vals.size() < 2u || vals.size() > static_cast<size_t>(FDIT_H3_MAX_PDD_STEPS + 1)) return;
    for (size_t i = 1u; i < vals.size(); ++i) {
        if (!(vals[i] < vals[i - 1u])) return;
    }
    out_steps = static_cast<int32_t>(vals.size() - 1u);
    out_sigmas = std::move(vals);
}

static inline float host_f16_to_f32(uint16_t h) {
    __half_raw hr;
    hr.x = h;
    return __half2float(__half(hr));
}

static inline float host_bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &u, 4u);
    return out;
}

static inline uint16_t host_f32_to_bf16(float f) {
    if (!std::isfinite(f)) f = 0.0f;
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

static inline uint16_t host_f32_to_f16(float f) {
    if (std::isnan(f)) return 0u;
    if (f > 65504.0f) f = 65504.0f;
    else if (f < -65504.0f) f = -65504.0f;
    __half h = __float2half_rn(f);
    uint16_t u = 0u;
    std::memcpy(&u, &h, 2u);
    return u;
}

static bool check_tensor_raw(
    const std::unordered_map<std::string, fdit::StTensorInfo>& tm,
    const std::string& key,
    const std::string& dtype,
    const std::vector<int64_t>& shape,
    const fdit::StTensorInfo*& out_ti)
{
    auto it = tm.find(key);
    if (it == tm.end()) return false;
    const auto& ti = it->second;
    if (ti.dtype != dtype || ti.shape != shape) return false;
    out_ti = &ti;
    return true;
}

static bool copy_raw_bytes(
    const uint8_t* payload,
    const std::unordered_map<std::string, fdit::StTensorInfo>& tm,
    const std::string& key,
    const std::string& dtype,
    const std::vector<int64_t>& shape,
    void* dst,
    size_t copy_bytes)
{
    const fdit::StTensorInfo* ti = nullptr;
    if (!check_tensor_raw(tm, key, dtype, shape, ti)) return false;
    if (copy_bytes > static_cast<size_t>(ti->end - ti->begin)) return false;
    std::memcpy(dst, payload + ti->begin, copy_bytes);
    return true;
}

static bool copy_as_f32(
    const uint8_t* payload,
    const std::unordered_map<std::string, fdit::StTensorInfo>& tm,
    const std::string& key,
    const std::vector<int64_t>& shape,
    float* dst)
{
    auto it = tm.find(key);
    if (it == tm.end() || it->second.shape != shape) return false;
    const auto& ti = it->second;
    size_t n = 1u;
    for (int64_t d : shape) {
        if (d < 0 || !safe_mul_size(n, static_cast<size_t>(d), n)) return false;
    }
    const uint8_t* src = payload + ti.begin;
    if (ti.dtype == "F32") {
        std::memcpy(dst, src, n * 4u);
        return true;
    }
    if (ti.dtype == "BF16") {
        for (size_t i = 0u; i < n; ++i) {
            uint16_t b = 0u; std::memcpy(&b, src + i * 2u, 2u);
            dst[i] = host_bf16_to_f32(b);
        }
        return true;
    }
    if (ti.dtype == "F16") {
        for (size_t i = 0u; i < n; ++i) {
            uint16_t h = 0u; std::memcpy(&h, src + i * 2u, 2u);
            dst[i] = host_f16_to_f32(h);
        }
        return true;
    }
    return false;
}

static bool copy_as_bf16(
    const uint8_t* payload,
    const std::unordered_map<std::string, fdit::StTensorInfo>& tm,
    const std::string& key,
    const std::vector<int64_t>& shape,
    uint16_t* dst,
    size_t max_elems = 0u)
{
    auto it = tm.find(key);
    if (it == tm.end() || it->second.shape != shape) return false;
    const auto& ti = it->second;
    size_t n = 1u;
    for (int64_t d : shape) {
        if (d < 0 || !safe_mul_size(n, static_cast<size_t>(d), n)) return false;
    }
    if (max_elems > 0u) {
        if (max_elems > n) return false;
        n = max_elems;
    }
    const uint8_t* src = payload + ti.begin;
    if (ti.dtype == "BF16") {
        std::memcpy(dst, src, n * 2u);
        return true;
    }
    if (ti.dtype == "F16") {
        for (size_t i = 0u; i < n; ++i) {
            uint16_t h = 0u; std::memcpy(&h, src + i * 2u, 2u);
            dst[i] = host_f32_to_bf16(host_f16_to_f32(h));
        }
        return true;
    }
    if (ti.dtype == "F32") {
        for (size_t i = 0u; i < n; ++i) {
            float v = 0.0f; std::memcpy(&v, src + i * 4u, 4u);
            dst[i] = host_f32_to_bf16(v);
        }
        return true;
    }
    return false;
}

static bool copy_as_f16_prefix(
    const uint8_t* payload,
    const std::unordered_map<std::string, fdit::StTensorInfo>& tm,
    const std::string& key,
    const std::vector<int64_t>& shape,
    uint16_t* dst,
    size_t count)
{
    auto it = tm.find(key);
    if (it == tm.end() || it->second.shape != shape) return false;
    const auto& ti = it->second;
    size_t n = 1u;
    for (int64_t d : shape) {
        if (d < 0 || !safe_mul_size(n, static_cast<size_t>(d), n)) return false;
    }
    if (count > n) return false;
    const uint8_t* src = payload + ti.begin;
    if (ti.dtype == "F16") {
        std::memcpy(dst, src, count * 2u);
        return true;
    }
    if (ti.dtype == "BF16") {
        for (size_t i = 0u; i < count; ++i) {
            uint16_t b = 0u; std::memcpy(&b, src + i * 2u, 2u);
            dst[i] = host_f32_to_f16(host_bf16_to_f32(b));
        }
        return true;
    }
    if (ti.dtype == "F32") {
        for (size_t i = 0u; i < count; ++i) {
            float v = 0.0f; std::memcpy(&v, src + i * 4u, 4u);
            dst[i] = host_f32_to_f16(v);
        }
        return true;
    }
    return false;
}

/* Deterministic SplitMix64 + Box-Muller N(0, I) RNG. */
static void fill_randn_f32(float* out, size_t n, uint64_t seed) {
    uint64_t s = seed;
    auto next_u64 = [&]() -> uint64_t {
        s += 0x9e3779b97f4a7c15ULL;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    };
    auto next_u01 = [&]() -> double {
        return (static_cast<double>(next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    };
    size_t i = 0u;
    while (i + 1u < n) {
        const double u1 = next_u01();
        const double u2 = next_u01();
        const double r = std::sqrt(-2.0 * std::log(u1));
        const double a = kTwoPiD * u2;
        out[i]      = static_cast<float>(r * std::cos(a));
        out[i + 1u] = static_cast<float>(r * std::sin(a));
        i += 2u;
    }
    if (i < n) {
        const double u1 = next_u01();
        const double u2 = next_u01();
        out[i] = static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(kTwoPiD * u2));
    }
}

static size_t query_used_vram() {
    size_t free_b = 0u, tot_b = 0u;
    if (cudaMemGetInfo(&free_b, &tot_b) != cudaSuccess) return 0u;
    return tot_b - free_b;
}

/* ============================================================================
 * CUDA Kernels (all static, STACK:0 LOCAL:0, zero SMEM WAR hazards, 64-bit idx)
 * ============================================================================ */

__device__ __forceinline__ float h3_warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float h3_warp_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ void h3_load_bf16x8(const __nv_bfloat16* p, float v[8]) {
    const uint4 u = *reinterpret_cast<const uint4*>(p);
    __nv_bfloat162 b0, b1, b2, b3;
    std::memcpy(&b0, &u.x, 4u);
    std::memcpy(&b1, &u.y, 4u);
    std::memcpy(&b2, &u.z, 4u);
    std::memcpy(&b3, &u.w, 4u);
    const float2 f0 = __bfloat1622float2(b0);
    const float2 f1 = __bfloat1622float2(b1);
    const float2 f2 = __bfloat1622float2(b2);
    const float2 f3 = __bfloat1622float2(b3);
    v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
    v[4] = f2.x; v[5] = f2.y; v[6] = f3.x; v[7] = f3.y;
}

__device__ __forceinline__ void h3_store_bf16x8(__nv_bfloat16* p, const float v[8]) {
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(v[0], v[1]);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(v[2], v[3]);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(v[4], v[5]);
    const __nv_bfloat162 b3 = __floats2bfloat162_rn(v[6], v[7]);
    uint4 u;
    std::memcpy(&u.x, &b0, 4u);
    std::memcpy(&u.y, &b1, 4u);
    std::memcpy(&u.z, &b2, 4u);
    std::memcpy(&u.w, &b3, 4u);
    *reinterpret_cast<uint4*>(p) = u;
}

__device__ __forceinline__ int h3_quant_i8_elem(float s) {
    if (!isfinite(s)) return 0;
    return __float2int_rn(fminf(fmaxf(s, -127.0f), 127.0f));
}

__device__ __forceinline__ void h3_store_i8x8(int8_t* p, const float v[8], float inv_sc) {
    uint32_t w0 = 0u, w1 = 0u;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int q = h3_quant_i8_elem(v[r] * inv_sc);
        w0 |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q))) << (r * 8);
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int q = h3_quant_i8_elem(v[r + 4] * inv_sc);
        w1 |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q))) << (r * 8);
    }
    *reinterpret_cast<uint2*>(p) = make_uint2(w0, w1);
}

/* Regular Hadamard H_256 = H_4^{kron 4} / 16 where H_4 = J_4 - 2*anti_diag(I_4). */
__device__ __forceinline__ void h3_fwht256_regular_warp(float v[8]) {
    {
        const float s0 = (v[0] + v[3]) + (v[1] + v[2]);
        const float t0 = fmaf(-2.0f, v[3], s0);
        const float t1 = fmaf(-2.0f, v[2], s0);
        const float t2 = fmaf(-2.0f, v[1], s0);
        const float t3 = fmaf(-2.0f, v[0], s0);
        v[0] = t0; v[1] = t1; v[2] = t2; v[3] = t3;

        const float s1 = (v[4] + v[7]) + (v[5] + v[6]);
        const float u0 = fmaf(-2.0f, v[7], s1);
        const float u1 = fmaf(-2.0f, v[6], s1);
        const float u2 = fmaf(-2.0f, v[5], s1);
        const float u3 = fmaf(-2.0f, v[4], s1);
        v[4] = u0; v[5] = u1; v[6] = u2; v[7] = u3;
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float a = v[k];
        const float b = v[k + 4];
        const float b_opp = __shfl_xor_sync(0xffffffffu, b, 1);
        const float a_opp = __shfl_xor_sync(0xffffffffu, a, 1);
        const float s = (a + b) + (a_opp + b_opp);
        v[k]     = fmaf(-2.0f, b_opp, s);
        v[k + 4] = fmaf(-2.0f, a_opp, s);
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float x = v[r];
        const float xf = __shfl_xor_sync(0xffffffffu, x, 6);
        float s = x + xf;
        s += __shfl_xor_sync(0xffffffffu, s, 2);
        v[r] = fmaf(-2.0f, xf, s);
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float x = v[r];
        const float xf = __shfl_xor_sync(0xffffffffu, x, 24);
        float s = x + xf;
        s += __shfl_xor_sync(0xffffffffu, s, 8);
        v[r] = fmaf(-2.0f, xf, s) * 0.0625f;
    }
}

/* Curve-basis AdaLN projection (NO SiLU!):
 *   out_f32[m * rows_per_t + r] = sum_{k=0..7} t_emb[m * 8 + k] * W_f16[r * 8 + k] + b_bf16[r].
 * For DiT block: rows_per_t = 2 * 6 * 5376 = 64512 (modalities 0=visual, 1=text).
 * For final layer: rows_per_t = 2 * 5376 = 10752 (shift, scale). */
__global__ static void h3_adaln_curve_proj_kernel(
    const float* __restrict__ t_emb_f32,     /* [M_u, 8] */
    const __half* __restrict__ w_f16,        /* [rows_per_t, 8] */
    const __nv_bfloat16* __restrict__ b_bf16,/* [rows_per_t] */
    float* __restrict__ out_f32,             /* [M_u * rows_per_t] */
    int32_t M_u,
    int32_t rows_per_t)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(M_u) * static_cast<size_t>(rows_per_t);
    if (idx >= tot) return;
    const int32_t m = static_cast<int32_t>(idx / static_cast<size_t>(rows_per_t));
    const int32_t r = static_cast<int32_t>(idx - static_cast<size_t>(m) * static_cast<size_t>(rows_per_t));
    const float* te = t_emb_f32 + static_cast<size_t>(m) * kCurveDim;
    const __half* wr = w_f16 + static_cast<size_t>(r) * kCurveDim;
    float acc = __bfloat162float(b_bf16[r]);
    #pragma unroll
    for (int32_t k = 0; k < kCurveDim; ++k) {
        acc = fmaf(__ldg(te + k), __half2float(wr[k]), acc);
    }
    out_f32[idx] = acc;
}

/* Single-pass 100%-register-resident Affine RMSNorm(5376) + AdaLN (1+scale)+shift
 * + Regular FWHT-256 + rowwise symmetric INT8 quantization!
 * Launches 21 warps = 672 threads/CTA (0 B dynamic SMEM, 0 B stack!). */
__global__ static void h3_rmsnorm_adaln_convrot_quant_i8_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,  /* [M, 5376] */
    const float* __restrict__ norm_w_f32,      /* [5376] */
    const float* __restrict__ mod_f32,         /* [M_u * 2, 6, 5376] */
    const int32_t* __restrict__ tok_mod_row,   /* [M] -> index in [0, M_u * 2) */
    int32_t slot_shift,                        /* 0 for MSA, 3 for MLP */
    int32_t slot_scale,                        /* 1 for MSA, 4 for MLP */
    int8_t* __restrict__ q_out,                /* [M, 5376] */
    float* __restrict__ scale_out,             /* [M] */
    float eps)
{
    __shared__ float s_red[kWarpsHidden + 1];
    const size_t row = static_cast<size_t>(blockIdx.x);
    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t col = warp * kGroupRot + lane * 8;

    float v[8];
    h3_load_bf16x8(x_bf16 + row * kHidden + col, v);

    float lsq = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) lsq = fmaf(v[r], v[r], lsq);
    lsq = h3_warp_sum(lsq);
    if (lane == 0) s_red[warp] = lsq;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < kWarpsHidden) ? s_red[lane] : 0.0f;
        t = h3_warp_sum(t);
        if (lane == 0) {
            const float ms = t * (1.0f / static_cast<float>(kHidden)) + eps;
            s_red[kWarpsHidden] = (isfinite(ms) && ms > 0.0f) ? rsqrtf(ms) : 0.0f;
        }
    }
    __syncthreads();
    const float irms = s_red[kWarpsHidden];

    const int32_t mr = __ldg(tok_mod_row + row);
    const float* sh_p = mod_f32 + (static_cast<size_t>(mr) * kAdaExpand + slot_shift) * kHidden + col;
    const float* sc_p = mod_f32 + (static_cast<size_t>(mr) * kAdaExpand + slot_scale) * kHidden + col;

    const float4 nw0 = *reinterpret_cast<const float4*>(norm_w_f32 + col);
    const float4 nw1 = *reinterpret_cast<const float4*>(norm_w_f32 + col + 4);
    const float4 sh0 = *reinterpret_cast<const float4*>(sh_p);
    const float4 sh1 = *reinterpret_cast<const float4*>(sh_p + 4);
    const float4 sc0 = *reinterpret_cast<const float4*>(sc_p);
    const float4 sc1 = *reinterpret_cast<const float4*>(sc_p + 4);

    v[0] = fmaf(v[0] * irms * nw0.x, 1.0f + sc0.x, sh0.x);
    v[1] = fmaf(v[1] * irms * nw0.y, 1.0f + sc0.y, sh0.y);
    v[2] = fmaf(v[2] * irms * nw0.z, 1.0f + sc0.z, sh0.z);
    v[3] = fmaf(v[3] * irms * nw0.w, 1.0f + sc0.w, sh0.w);
    v[4] = fmaf(v[4] * irms * nw1.x, 1.0f + sc1.x, sh1.x);
    v[5] = fmaf(v[5] * irms * nw1.y, 1.0f + sc1.y, sh1.y);
    v[6] = fmaf(v[6] * irms * nw1.z, 1.0f + sc1.z, sh1.z);
    v[7] = fmaf(v[7] * irms * nw1.w, 1.0f + sc1.w, sh1.w);

    h3_fwht256_regular_warp(v);

    float amax = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) amax = fmaxf(amax, fabsf(v[r]));
    amax = h3_warp_max(amax);
    __syncthreads(); /* separate s_red reuse from sum reduction (WAR-safe!) */
    if (lane == 0) s_red[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < kWarpsHidden) ? s_red[lane] : 0.0f;
        m = h3_warp_max(m);
        if (lane == 0) s_red[kWarpsHidden] = m;
    }
    __syncthreads();
    const float rmax = s_red[kWarpsHidden];
    const float sc = isfinite(rmax) ? fmaxf(rmax * (1.0f / 127.0f), 1e-30f) : 1.0f;
    const float inv_sc = 1.0f / sc;
    if (threadIdx.x == 0) scale_out[row] = sc;

    h3_store_i8x8(q_out + row * kHidden + col, v, inv_sc);
}

/* Fused per-head affine QK-RMSNorm(128, eps=1e-5) + 3D Partial Split-Half RoPE (rot_dim=96/128).
 * Works in-place on qkv [S, 3*56*128]. Pass rope_cs = nullptr for TokenRefiner (no RoPE!).
 * Uses 3 warp xor-16 shuffles -> 0 B SMEM, 0 B stack, 100% coalesced BF16 loads/stores! */
__global__ static void h3_qknorm_rope3d_split_half_qkv_bf16_kernel(
    __nv_bfloat16* __restrict__ qkv_bf16,
    const float* __restrict__ norm_q_f32, /* [128] */
    const float* __restrict__ norm_k_f32, /* [128] */
    const float2* __restrict__ rope_cs,   /* [S, 48] (cos, sin) or NULL */
    int32_t S,
    float eps)
{
    const size_t wid = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const size_t total_warps = static_cast<size_t>(S) * (kHeads * 2);
    if (wid >= total_warps) return;

    const int32_t h = static_cast<int32_t>(wid % kHeads);
    const size_t tmp = wid / kHeads;
    const int32_t is_k = static_cast<int32_t>(tmp & 1u);
    const size_t tok = tmp >> 1;

    __nv_bfloat16* vec = qkv_bf16 + tok * (3u * kInner) +
                         static_cast<size_t>(is_k) * kInner + static_cast<size_t>(h) * kHeadDim;
    const float* nw = is_k ? norm_k_f32 : norm_q_f32;

    float x0 = __bfloat162float(vec[lane]);
    float x1 = __bfloat162float(vec[lane + 32]);
    float x2 = __bfloat162float(vec[lane + 64]);
    float x3 = __bfloat162float(vec[lane + 96]);

    const float ms = h3_warp_sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3) * (1.0f / 128.0f) + eps;
    const float irms = (isfinite(ms) && ms > 0.0f) ? rsqrtf(ms) : 0.0f;
    x0 *= irms * __ldg(nw + lane);
    x1 *= irms * __ldg(nw + lane + 32);
    x2 *= irms * __ldg(nw + lane + 64);
    x3 *= irms * __ldg(nw + lane + 96);

    float nx0 = x0, nx1 = x1, nx2 = x2;
    if (rope_cs != nullptr) {
        const float2* csr = rope_cs + tok * kRopePairs;
        const int32_t p16 = lane & 15;
        const float x0_sh = __shfl_xor_sync(0xffffffffu, x0, 16);
        const float x1_sh = __shfl_xor_sync(0xffffffffu, x1, 16);
        const float x2_sh = __shfl_xor_sync(0xffffffffu, x2, 16);

        const float2 csA = csr[p16];       /* pairs 0..15:  (0..15,  48..63) */
        const float2 csB = csr[16 + p16];  /* pairs 16..31: (16..31, 64..79) */
        const float2 csC = csr[32 + p16];  /* pairs 32..47: (32..47, 80..95) */
        if (lane < 16) {
            nx0 = fmaf(x0, csA.x, -x1_sh * csA.y);
            nx1 = fmaf(x1, csC.x, -x2_sh * csC.y);
            nx2 = fmaf(x0_sh, csB.y, x2 * csB.x);
        } else {
            nx0 = fmaf(x0, csB.x, -x2_sh * csB.y);
            nx1 = fmaf(x0_sh, csA.y, x1 * csA.x);
            nx2 = fmaf(x1_sh, csC.y, x2 * csC.x);
        }
    }

    vec[lane]      = __float2bfloat16_rn(nx0);
    vec[lane + 32] = __float2bfloat16_rn(nx1);
    vec[lane + 64] = __float2bfloat16_rn(nx2);
    vec[lane + 96] = __float2bfloat16_rn(x3);
}

/* Gated residual accumulation: x[row, c] += other[row, c] * gate[tok_mod_row[row], c]. */
__global__ static void h3_mod_gate_add_bf16_kernel(
    __nv_bfloat16* __restrict__ x_bf16,
    const __nv_bfloat16* __restrict__ other_bf16,
    const float* __restrict__ mod_f32,
    const int32_t* __restrict__ tok_mod_row,
    int32_t slot_gate, /* 2 for MSA, 5 for MLP */
    int32_t M)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t vecs_per_row = kHidden / 8u;
    const size_t tot = static_cast<size_t>(M) * vecs_per_row;
    if (idx >= tot) return;
    const size_t row = idx / vecs_per_row;
    const int32_t col = static_cast<int32_t>((idx - row * vecs_per_row) * 8u);
    const int32_t mr = __ldg(tok_mod_row + row);
    const float* gp = mod_f32 + (static_cast<size_t>(mr) * kAdaExpand + slot_gate) * kHidden + col;

    float xv[8], ov[8];
    h3_load_bf16x8(x_bf16 + row * kHidden + col, xv);
    h3_load_bf16x8(other_bf16 + row * kHidden + col, ov);
    const float4 g0 = *reinterpret_cast<const float4*>(gp);
    const float4 g1 = *reinterpret_cast<const float4*>(gp + 4);
    xv[0] = fmaf(ov[0], g0.x, xv[0]);
    xv[1] = fmaf(ov[1], g0.y, xv[1]);
    xv[2] = fmaf(ov[2], g0.z, xv[2]);
    xv[3] = fmaf(ov[3], g0.w, xv[3]);
    xv[4] = fmaf(ov[4], g1.x, xv[4]);
    xv[5] = fmaf(ov[5], g1.y, xv[5]);
    xv[6] = fmaf(ov[6], g1.z, xv[6]);
    xv[7] = fmaf(ov[7], g1.w, xv[7]);
    h3_store_bf16x8(x_bf16 + row * kHidden + col, xv);
}

/* Affine RMSNorm(5376, eps=1e-5) BF16 -> BF16 (for TokenRefiner). 21 warps = 672 threads/CTA. */
__global__ static void h3_rmsnorm5376_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    const float* __restrict__ w_f32,
    __nv_bfloat16* __restrict__ y_out,
    float eps)
{
    __shared__ float s_red[kWarpsHidden + 1];
    const size_t row = static_cast<size_t>(blockIdx.x);
    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t col = warp * kGroupRot + lane * 8;

    float v[8];
    h3_load_bf16x8(x_in + row * kHidden + col, v);
    float lsq = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) lsq = fmaf(v[r], v[r], lsq);
    lsq = h3_warp_sum(lsq);
    if (lane == 0) s_red[warp] = lsq;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < kWarpsHidden) ? s_red[lane] : 0.0f;
        t = h3_warp_sum(t);
        if (lane == 0) {
            const float ms = t * (1.0f / static_cast<float>(kHidden)) + eps;
            s_red[kWarpsHidden] = (isfinite(ms) && ms > 0.0f) ? rsqrtf(ms) : 0.0f;
        }
    }
    __syncthreads();
    const float irms = s_red[kWarpsHidden];
    const float4 w0 = *reinterpret_cast<const float4*>(w_f32 + col);
    const float4 w1 = *reinterpret_cast<const float4*>(w_f32 + col + 4);
    v[0] *= irms * w0.x; v[1] *= irms * w0.y; v[2] *= irms * w0.z; v[3] *= irms * w0.w;
    v[4] *= irms * w1.x; v[5] *= irms * w1.y; v[6] *= irms * w1.z; v[7] *= irms * w1.w;
    h3_store_bf16x8(y_out + row * kHidden + col, v);
}

/* FinalLayer affine RMSNorm(5376, eps=1e-5) * (1 + scale) + shift -> FP32 (for FP32 video_out island). */
__global__ static void h3_final_norm_mod_f32_kernel(
    const __nv_bfloat16* __restrict__ x_in, /* [n_vid, 5376] */
    const float* __restrict__ w_f32,        /* [5376] */
    const float* __restrict__ shift_f32,    /* [5376] */
    const float* __restrict__ scale_f32,    /* [5376] */
    float* __restrict__ y_f32,              /* [n_vid, 5376] */
    float eps)
{
    __shared__ float s_red[kWarpsHidden + 1];
    const size_t row = static_cast<size_t>(blockIdx.x);
    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t col = warp * kGroupRot + lane * 8;

    float v[8];
    h3_load_bf16x8(x_in + row * kHidden + col, v);
    float lsq = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) lsq = fmaf(v[r], v[r], lsq);
    lsq = h3_warp_sum(lsq);
    if (lane == 0) s_red[warp] = lsq;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < kWarpsHidden) ? s_red[lane] : 0.0f;
        t = h3_warp_sum(t);
        if (lane == 0) {
            const float ms = t * (1.0f / static_cast<float>(kHidden)) + eps;
            s_red[kWarpsHidden] = (isfinite(ms) && ms > 0.0f) ? rsqrtf(ms) : 0.0f;
        }
    }
    __syncthreads();
    const float irms = s_red[kWarpsHidden];
    const float4 w0 = *reinterpret_cast<const float4*>(w_f32 + col);
    const float4 w1 = *reinterpret_cast<const float4*>(w_f32 + col + 4);
    const float4 sh0 = *reinterpret_cast<const float4*>(shift_f32 + col);
    const float4 sh1 = *reinterpret_cast<const float4*>(shift_f32 + col + 4);
    const float4 sc0 = *reinterpret_cast<const float4*>(scale_f32 + col);
    const float4 sc1 = *reinterpret_cast<const float4*>(scale_f32 + col + 4);

    float* dr = y_f32 + row * kHidden + col;
    *reinterpret_cast<float4*>(dr) = make_float4(
        fmaf(v[0] * irms * w0.x, 1.0f + sc0.x, sh0.x),
        fmaf(v[1] * irms * w0.y, 1.0f + sc0.y, sh0.y),
        fmaf(v[2] * irms * w0.z, 1.0f + sc0.z, sh0.z),
        fmaf(v[3] * irms * w0.w, 1.0f + sc0.w, sh0.w));
    *reinterpret_cast<float4*>(dr + 4) = make_float4(
        fmaf(v[4] * irms * w1.x, 1.0f + sc1.x, sh1.x),
        fmaf(v[5] * irms * w1.y, 1.0f + sc1.y, sh1.y),
        fmaf(v[6] * irms * w1.z, 1.0f + sc1.z, sh1.z),
        fmaf(v[7] * irms * w1.w, 1.0f + sc1.w, sh1.w));
}

/* Simple add-bias (BF16 in-place) for condition_proj. */
__global__ static void h3_add_bias_bf16_kernel(
    __nv_bfloat16* __restrict__ y,
    const float* __restrict__ bias,
    int32_t M,
    int32_t D)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(M) * static_cast<size_t>(D);
    if (idx >= tot) return;
    const int32_t c = static_cast<int32_t>(idx % static_cast<size_t>(D));
    y[idx] = __float2bfloat16_rn(__bfloat162float(y[idx]) + __ldg(bias + c));
}

/* F32 + bias -> BF16 cast for video_patch_proj FP32 island. */
__global__ static void h3_add_bias_f32_to_bf16_kernel(
    const float* __restrict__ y_f32,
    const float* __restrict__ bias_f32,
    __nv_bfloat16* __restrict__ out_bf16,
    int32_t M,
    int32_t D)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(M) * static_cast<size_t>(D);
    if (idx >= tot) return;
    const int32_t c = static_cast<int32_t>(idx % static_cast<size_t>(D));
    out_bf16[idx] = __float2bfloat16_rn(y_f32[idx] + __ldg(bias_f32 + c));
}

/* F32 += bias (for video_out FP32 island). */
__global__ static void h3_add_bias_f32_kernel(
    float* __restrict__ y_f32,
    const float* __restrict__ bias_f32,
    int32_t M,
    int32_t D)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(M) * static_cast<size_t>(D);
    if (idx >= tot) return;
    const int32_t c = static_cast<int32_t>(idx % static_cast<size_t>(D));
    y_f32[idx] += __ldg(bias_f32 + c);
}

/* In-place BF16 residual add: x += y (for TokenRefiner). */
__global__ static void h3_add_res_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ y,
    size_t n_vec8)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_vec8) return;
    float xv[8], yv[8];
    h3_load_bf16x8(x + i * 8u, xv);
    h3_load_bf16x8(y + i * 8u, yv);
    #pragma unroll
    for (int r = 0; r < 8; ++r) xv[r] += yv[r];
    h3_store_bf16x8(x + i * 8u, xv);
}

/* BF16 SwiGLU: gu[M, 2*H] -> act[M, H] = silu(gate) * up (for TokenRefiner). */
__global__ static void h3_swiglu_bf16_kernel(
    const __nv_bfloat16* __restrict__ gu,
    __nv_bfloat16* __restrict__ act,
    int32_t M,
    int32_t H)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(M) * static_cast<size_t>(H);
    if (idx >= tot) return;
    const size_t row = idx / static_cast<size_t>(H);
    const int32_t c  = static_cast<int32_t>(idx - row * static_cast<size_t>(H));
    const size_t base = row * (2u * static_cast<size_t>(H));
    const float g = __bfloat162float(gu[base + c]);
    const float u = __bfloat162float(gu[base + static_cast<size_t>(H) + c]);
    const float sg = !isfinite(g) ? ((g > 0.0f) ? g : 0.0f)
                                  : ((g < -88.0f) ? 0.0f : (g / (1.0f + expf(-g))));
    const float prod = sg * u;
    act[idx] = __float2bfloat16_rn(isfinite(prod) ? prod : 0.0f);
}

/* Blend PDD delta heads on GPU (base head 0 + dt-weighted offsets k in [first..stop-1]). */
__global__ static void h3_blend_pdd_f32_kernel(
    const float* __restrict__ bank,    /* [pdd_steps, elems] */
    const float* __restrict__ weights, /* [pdd_steps] (weights[0] unused; base=1.0) */
    float* __restrict__ out,           /* [elems] */
    size_t elems,
    int32_t first_k,
    int32_t stop_k)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= elems) return;
    float acc = bank[i];
    for (int32_t k = first_k; k < stop_k; ++k) {
        acc = fmaf(__ldg(weights + k), bank[static_cast<size_t>(k) * elems + i], acc);
    }
    out[i] = acc;
}

/* ============================================================================
 * cuBLASLt Strict FP32 GEMM Wrapper (no TF32 truncation on FP32 islands!)
 * ============================================================================ */

static cudaError_t lt_f32_gemm(
    cublasLtHandle_t lt,
    const float* x, /* [M, K] row-major */
    const float* w, /* [N, K] row-major */
    float* y,       /* [M, N] row-major */
    void* ws,
    int32_t M,
    int32_t N,
    int32_t K,
    cudaStream_t stream)
{
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasStatus_t st = cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F_PEDANTIC, CUDA_R_32F);
    if (st != CUBLAS_STATUS_SUCCESS) {
        st = cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    }
    if (st == CUBLAS_STATUS_SUCCESS) {
        cublasOperation_t op_t = CUBLAS_OP_T, op_n = CUBLAS_OP_N;
        st = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t));
        if (st == CUBLAS_STATUS_SUCCESS)
            st = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n));
    }
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&la, CUDA_R_32F, K, N, K);
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&lb, CUDA_R_32F, K, M, K);
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&lc, CUDA_R_32F, N, M, N);
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatmulPreferenceCreate(&pref);
    if (st == CUBLAS_STATUS_SUCCESS) {
        size_t mws = kLtWsBytes;
        st = cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &mws, sizeof(mws));
    }
    cublasLtMatmulHeuristicResult_t res{};
    int returned = 0;
    if (st == CUBLAS_STATUS_SUCCESS) {
        st = cublasLtMatmulAlgoGetHeuristic(lt, desc, la, lb, lc, lc, pref, 1, &res, &returned);
    }
    if (st == CUBLAS_STATUS_SUCCESS && returned > 0) {
        const float alpha = 1.0f, beta = 0.0f;
        st = cublasLtMatmul(lt, desc, &alpha, w, la, x, lb, &beta, y, lc, y, lc,
                            &res.algo, ws, kLtWsBytes, stream);
    } else if (st == CUBLAS_STATUS_SUCCESS) {
        st = CUBLAS_STATUS_NOT_SUPPORTED;
    }
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (lc) cublasLtMatrixLayoutDestroy(lc);
    if (lb) cublasLtMatrixLayoutDestroy(lb);
    if (la) cublasLtMatrixLayoutDestroy(la);
    if (desc) cublasLtMatmulDescDestroy(desc);
    return (st == CUBLAS_STATUS_SUCCESS) ? cudaSuccess : cudaErrorUnknown;
}

/* ============================================================================
 * Layouts: 2L Token Refiner & 50L W4A8 DiT Block (identical RESIDENT & STREAM)
 * ============================================================================ */

struct RefinerBlockLayout {
    size_t norm1 = 0, norm2 = 0, q_norm = 0, k_norm = 0;
    size_t qkv_w = 0, out_w = 0, fc1_w = 0, fc2_w = 0;
    size_t total_bytes = 0;
};

static bool compute_refiner_block_layout(RefinerBlockLayout& rl) {
    size_t cur = 0u;
    auto a = [&](size_t nb, size_t& off) -> bool {
        return safe_align_up(cur, off) && safe_add_size(off, nb, cur);
    };
    return a(kHidden * 4u, rl.norm1) &&
           a(kHidden * 4u, rl.norm2) &&
           a(kHeadDim * 4u, rl.q_norm) &&
           a(kHeadDim * 4u, rl.k_norm) &&
           a(static_cast<size_t>(3 * kInner) * kHidden * 2u, rl.qkv_w) &&
           a(static_cast<size_t>(kHidden) * kInner * 2u, rl.out_w) &&
           a(static_cast<size_t>(2 * kFfn) * kHidden * 2u, rl.fc1_w) &&
           a(static_cast<size_t>(kHidden) * kFfn * 2u, rl.fc2_w) &&
           safe_align_up(cur, rl.total_bytes);
}

static bool pack_refiner_block(
    const uint8_t* payload,
    const std::unordered_map<std::string, fdit::StTensorInfo>& tm,
    int32_t idx,
    const RefinerBlockLayout& rl,
    uint8_t* dst)
{
    const std::string p = "token_refiner.blocks." + std::to_string(idx) + ".";
    return copy_as_f32(payload, tm, p + "norm1.weight", {kHidden}, reinterpret_cast<float*>(dst + rl.norm1)) &&
           copy_as_f32(payload, tm, p + "norm2.weight", {kHidden}, reinterpret_cast<float*>(dst + rl.norm2)) &&
           copy_as_f32(payload, tm, p + "attn.q_norm.weight", {kHeadDim}, reinterpret_cast<float*>(dst + rl.q_norm)) &&
           copy_as_f32(payload, tm, p + "attn.k_norm.weight", {kHeadDim}, reinterpret_cast<float*>(dst + rl.k_norm)) &&
           copy_as_bf16(payload, tm, p + "attn.qkv_proj.weight", {3 * kInner, kHidden}, reinterpret_cast<uint16_t*>(dst + rl.qkv_w)) &&
           copy_as_bf16(payload, tm, p + "attn.out_proj.weight", {kHidden, kInner}, reinterpret_cast<uint16_t*>(dst + rl.out_w)) &&
           copy_as_bf16(payload, tm, p + "mlp.fc1.weight", {2 * kFfn, kHidden}, reinterpret_cast<uint16_t*>(dst + rl.fc1_w)) &&
           copy_as_bf16(payload, tm, p + "mlp.fc2.weight", {kHidden, kFfn}, reinterpret_cast<uint16_t*>(dst + rl.fc2_w));
}

struct RefinerState {
    bool loaded = false;
    bool streamed = false;
    int32_t num_layers = 0;
    RefinerBlockLayout layout{};
    void* d_small = nullptr; /* condition_proj.{w,b} + final_norm.w */
    size_t d_small_bytes = 0u;
    const __nv_bfloat16* d_cond_w = nullptr;
    const float* d_cond_b = nullptr;
    const float* d_final_nw = nullptr;
    std::vector<void*> d_blocks;                  /* if !streamed */
    std::vector<std::vector<uint8_t>> h_blocks;   /* if streamed (pageable/pinned) */
    size_t vram_bytes = 0u;

    void unload() {
        for (void* p : d_blocks) { if (p) cudaFree(p); }
        d_blocks.clear();
        h_blocks.clear();
        if (d_small) { cudaFree(d_small); d_small = nullptr; }
        d_small_bytes = 0u;
        d_cond_w = nullptr; d_cond_b = nullptr; d_final_nw = nullptr;
        vram_bytes = 0u;
        num_layers = 0;
        loaded = false;
        streamed = false;
    }
    ~RefinerState() { unload(); }
};

static int32_t load_refiner_from_map(
    const uint8_t* payload,
    const std::unordered_map<std::string, fdit::StTensorInfo>& tm,
    bool stream_mode,
    RefinerState& rs)
{
    rs.unload();
    int32_t nl = 0;
    while (tm.find("token_refiner.blocks." + std::to_string(nl) + ".norm1.weight") != tm.end()) {
        ++nl;
        if (nl > 32) return FDIT_H3_ERR_FORMAT;
    }
    if (nl <= 0 || !compute_refiner_block_layout(rs.layout)) return FDIT_H3_ERR_FORMAT;

    std::vector<uint8_t> sh;
    auto sa = [&](size_t nb, size_t& off) -> bool {
        size_t nxt = 0u;
        if (!safe_align_up(sh.size(), off) || !safe_add_size(off, nb, nxt)) return false;
        sh.resize(nxt, 0u);
        return true;
    };
    size_t o_cw, o_cb, o_fn;
    if (!sa(static_cast<size_t>(kHidden) * kTextDim * 2u, o_cw) ||
        !sa(kHidden * 4u, o_cb) ||
        !sa(kHidden * 4u, o_fn)) {
        return FDIT_H3_ERR_OOM;
    }
    if (!copy_as_bf16(payload, tm, "condition_proj.weight", {kHidden, kTextDim},
                      reinterpret_cast<uint16_t*>(sh.data() + o_cw)) ||
        !copy_as_f32(payload, tm, "condition_proj.bias", {kHidden},
                     reinterpret_cast<float*>(sh.data() + o_cb)) ||
        !copy_as_f32(payload, tm, "token_refiner.final_norm.weight", {kHidden},
                     reinterpret_cast<float*>(sh.data() + o_fn))) {
        return FDIT_H3_ERR_FORMAT;
    }

    if (!safe_align_up(sh.size(), rs.d_small_bytes) ||
        cudaMalloc(&rs.d_small, rs.d_small_bytes) != cudaSuccess ||
        cudaMemcpy(rs.d_small, sh.data(), sh.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
        rs.unload();
        return FDIT_H3_ERR_OOM;
    }
    uint8_t* sb = static_cast<uint8_t*>(rs.d_small);
    rs.d_cond_w   = reinterpret_cast<const __nv_bfloat16*>(sb + o_cw);
    rs.d_cond_b   = reinterpret_cast<const float*>(sb + o_cb);
    rs.d_final_nw = reinterpret_cast<const float*>(sb + o_fn);
    rs.vram_bytes = rs.d_small_bytes;
    rs.num_layers = nl;
    rs.streamed   = stream_mode;

    const size_t bb = rs.layout.total_bytes;
    if (bb == 0u || bb > (4ULL << 30)) {
        rs.unload();
        return FDIT_H3_ERR_FORMAT;
    }
    if (stream_mode) {
        rs.h_blocks.resize(static_cast<size_t>(nl));
        for (int32_t i = 0; i < nl; ++i) {
            std::vector<uint8_t> blk(bb, 0u);
            if (!pack_refiner_block(payload, tm, i, rs.layout, blk.data())) {
                rs.unload();
                return FDIT_H3_ERR_FORMAT;
            }
            rs.h_blocks[static_cast<size_t>(i)] = std::move(blk);
        }
    } else {
        std::vector<uint8_t> tmp(bb);
        rs.d_blocks.assign(static_cast<size_t>(nl), nullptr);
        for (int32_t i = 0; i < nl; ++i) {
            std::memset(tmp.data(), 0, bb);
            if (!pack_refiner_block(payload, tm, i, rs.layout, tmp.data())) {
                rs.unload();
                return FDIT_H3_ERR_FORMAT;
            }
            void* dp = nullptr;
            if (cudaMalloc(&dp, bb) != cudaSuccess ||
                cudaMemcpy(dp, tmp.data(), bb, cudaMemcpyHostToDevice) != cudaSuccess) {
                if (dp) cudaFree(dp);
                rs.unload();
                return FDIT_H3_ERR_OOM;
            }
            rs.d_blocks[static_cast<size_t>(i)] = dp;
            rs.vram_bytes += bb;
        }
    }
    rs.loaded = true;
    return FDIT_H3_OK;
}

static int32_t run_refiner_f32(
    cublasLtHandle_t lt,
    const RefinerState& rs,
    const float* raw_txt_f32_host,
    int32_t txt_len,
    float* out_refined_f32_host,
    size_t* out_peak_vram,
    cudaStream_t stream)
{
    if (!rs.loaded || !raw_txt_f32_host || !out_refined_f32_host ||
        txt_len <= 0 || txt_len > kMaxTxtLen) {
        return FDIT_H3_ERR_ARG;
    }
    const bool legacy = h3_dit_use_legacy(); /* FD-W32i: per-call SoL <-> LEGACY rollback */

    const size_t L = static_cast<size_t>(txt_len);
    size_t tin_elems = 0u, tin_bytes = 0u, tout_elems = 0u, tout_bytes = 0u;
    if (!safe_mul_size(L, static_cast<size_t>(kTextDim), tin_elems) ||
        !safe_mul_size(tin_elems, sizeof(float), tin_bytes) ||
        !safe_mul_size(L, static_cast<size_t>(kHidden), tout_elems) ||
        !safe_mul_size(tout_elems, sizeof(float), tout_bytes) ||
        ptr_ranges_overlap(raw_txt_f32_host, tin_bytes, out_refined_f32_host, tout_bytes)) {
        return FDIT_H3_ERR_ARG;
    }

    /* Transient workspace: ws + x[L,5376] + h[L,5376] + big[L,28672] + mid[L,14336] + opt 1-blk slot */
    size_t cur = 0u, o_ws, o_x, o_h, o_big, o_mid, o_blk = 0u, tot_b = 0u;
    auto a = [&](size_t nb, size_t& off) -> bool {
        return safe_align_up(cur, off) && safe_add_size(off, nb, cur);
    };
    size_t b_x = 0u, b_qkv = 0u, b_ffn2 = 0u, b_tin_bf16 = 0u, b_mid_a = 0u, b_mid_f = 0u;
    if (!safe_mul_size(L, static_cast<size_t>(kHidden) * 2u, b_x) ||
        !safe_mul_size(L, 3u * static_cast<size_t>(kInner) * 2u, b_qkv) ||
        !safe_mul_size(L, 2u * static_cast<size_t>(kFfn) * 2u, b_ffn2) ||
        !safe_mul_size(tin_elems, 2u, b_tin_bf16) ||
        !safe_mul_size(L, static_cast<size_t>(kInner) * 2u, b_mid_a) ||
        !safe_mul_size(L, static_cast<size_t>(kFfn) * 2u, b_mid_f)) {
        return FDIT_H3_ERR_OOM;
    }
    const size_t b_big = std::max(b_qkv, std::max(b_ffn2, b_tin_bf16));
    const size_t b_mid = std::max(b_mid_a, b_mid_f);
    if (!a(kLtWsBytes, o_ws) ||
        !a(b_x, o_x) ||
        !a(b_x, o_h) ||
        !a(b_big, o_big) ||
        !a(b_mid, o_mid) ||
        (rs.streamed && !a(rs.layout.total_bytes, o_blk)) ||
        !safe_align_up(cur, tot_b)) {
        return FDIT_H3_ERR_OOM;
    }

    std::vector<uint16_t> h_tin(tin_elems);
    for (size_t i = 0u; i < tin_elems; ++i) h_tin[i] = host_f32_to_bf16(raw_txt_f32_host[i]);
    std::vector<uint16_t> h_out;

    void* scratch = nullptr;
    if (cudaMalloc(&scratch, tot_b) != cudaSuccess) return FDIT_H3_ERR_OOM;
    struct Guard { void* p; ~Guard() { if (p) cudaFree(p); } } gd{scratch};
    /* Declared AFTER h_tin, h_out, and gd so LIFO destruction syncs stream before any free. */
    struct RefinerSyncOnErr {
        cudaStream_t s;
        bool armed;
        ~RefinerSyncOnErr() { if (armed) (void)cudaStreamSynchronize(s); }
    } sync_guard{stream, true};

    uint8_t* sp = static_cast<uint8_t*>(scratch);
    void* lt_ws          = sp + o_ws;
    __nv_bfloat16* d_x   = reinterpret_cast<__nv_bfloat16*>(sp + o_x);
    __nv_bfloat16* d_h   = reinterpret_cast<__nv_bfloat16*>(sp + o_h);
    __nv_bfloat16* d_big = reinterpret_cast<__nv_bfloat16*>(sp + o_big);
    __nv_bfloat16* d_mid = reinterpret_cast<__nv_bfloat16*>(sp + o_mid);
    void* d_slot         = rs.streamed ? (sp + o_blk) : nullptr;

    if (out_peak_vram) *out_peak_vram = std::max(*out_peak_vram, query_used_vram());

    /* condition_proj: [L, 5120] -> [L, 5376] + bias */
    cudaError_t ce = cudaMemcpyAsync(d_big, h_tin.data(), tin_elems * 2u, cudaMemcpyHostToDevice, stream);
    if (ce == cudaSuccess)
        ce = fdit_bf16_gemm_bf16(lt, d_big, rs.d_cond_w, d_x, lt_ws, kLtWsBytes, txt_len, kHidden, kTextDim, stream);
    if (ce == cudaSuccess) {
        if (legacy) {
            h3_add_bias_bf16_kernel<<<div_up_u32(L * kHidden, 256u), 256u, 0, stream>>>(d_x, rs.d_cond_b, txt_len, kHidden);
        } else {
            h3_add_bias_bf16_sol_kernel<<<dim3(div_up_u32(div_up_u32(static_cast<size_t>(kHidden), 8u), 256u),
                                               static_cast<uint32_t>(L)), 256u, 0, stream>>>(
                d_x, rs.d_cond_b, kHidden);
        }
        ce = cudaGetLastError();
    }
    if (ce != cudaSuccess) return FDIT_H3_ERR_CUDA;

    const auto& rl = rs.layout;
    for (int32_t i = 0; i < rs.num_layers; ++i) {
        const uint8_t* bp = nullptr;
        if (rs.streamed) {
            ce = cudaMemcpyAsync(d_slot, rs.h_blocks[static_cast<size_t>(i)].data(),
                                 rl.total_bytes, cudaMemcpyHostToDevice, stream);
            if (ce != cudaSuccess) return FDIT_H3_ERR_CUDA;
            bp = static_cast<const uint8_t*>(d_slot);
        } else {
            bp = static_cast<const uint8_t*>(rs.d_blocks[static_cast<size_t>(i)]);
        }
        auto pf32  = [&](size_t o) { return reinterpret_cast<const float*>(bp + o); };
        auto pbf16 = [&](size_t o) { return reinterpret_cast<const __nv_bfloat16*>(bp + o); };

        /* norm1 -> qkv -> QK-RMSNorm (no RoPE!) -> FA-2 -> out_proj -> x += out */
        h3_rmsnorm5376_bf16_kernel<<<static_cast<uint32_t>(txt_len), kWarpsHidden * 32u, 0, stream>>>(
            d_x, pf32(rl.norm1), d_h, kNormEps);
        ce = fdit_bf16_gemm_bf16(lt, d_h, pbf16(rl.qkv_w), d_big, lt_ws, kLtWsBytes, txt_len, 3 * kInner, kHidden, stream);
        if (ce != cudaSuccess) return FDIT_H3_ERR_CUDA;
        h3_qknorm_rope3d_split_half_qkv_bf16_kernel<<<div_up_u32(L * (kHeads * 2), 8u), 256u, 0, stream>>>(
            d_big, pf32(rl.q_norm), pf32(rl.k_norm), nullptr, txt_len, kNormEps);
        ce = fdit_flash_attn_qkv_bf16(d_big, d_mid, txt_len, kHeads, stream);
        if (ce != cudaSuccess) return FDIT_H3_ERR_CUDA;
        ce = fdit_bf16_gemm_bf16(lt, d_mid, pbf16(rl.out_w), d_h, lt_ws, kLtWsBytes, txt_len, kHidden, kInner, stream);
        if (ce != cudaSuccess) return FDIT_H3_ERR_CUDA;
        h3_add_res_bf16_kernel<<<div_up_u32(L * (kHidden / 8u), 256u), 256u, 0, stream>>>(d_x, d_h, L * (kHidden / 8u));

        /* norm2 -> fc1 -> SwiGLU -> fc2 -> x += out */
        h3_rmsnorm5376_bf16_kernel<<<static_cast<uint32_t>(txt_len), kWarpsHidden * 32u, 0, stream>>>(
            d_x, pf32(rl.norm2), d_h, kNormEps);
        ce = fdit_bf16_gemm_bf16(lt, d_h, pbf16(rl.fc1_w), d_big, lt_ws, kLtWsBytes, txt_len, 2 * kFfn, kHidden, stream);
        if (ce != cudaSuccess) return FDIT_H3_ERR_CUDA;
        if (legacy || (kFfn & 7) != 0) {
            h3_swiglu_bf16_kernel<<<div_up_u32(L * kFfn, 256u), 256u, 0, stream>>>(d_big, d_mid, txt_len, kFfn);
        } else {
            h3_swiglu_bf16_sol_kernel<<<dim3(div_up_u32(div_up_u32(static_cast<size_t>(kFfn), 8u), 256u),
                                             static_cast<uint32_t>(txt_len)), 256u, 0, stream>>>(
                d_big, d_mid, kFfn);
        }
        ce = fdit_bf16_gemm_bf16(lt, d_mid, pbf16(rl.fc2_w), d_h, lt_ws, kLtWsBytes, txt_len, kHidden, kFfn, stream);
        if (ce != cudaSuccess) return FDIT_H3_ERR_CUDA;
        h3_add_res_bf16_kernel<<<div_up_u32(L * (kHidden / 8u), 256u), 256u, 0, stream>>>(d_x, d_h, L * (kHidden / 8u));
    }

    /* final_norm -> host FP32 */
    h3_rmsnorm5376_bf16_kernel<<<static_cast<uint32_t>(txt_len), kWarpsHidden * 32u, 0, stream>>>(
        d_x, rs.d_final_nw, d_h, kNormEps);
    h_out.resize(tout_elems);
    ce = cudaMemcpyAsync(h_out.data(), d_h, b_x, cudaMemcpyDeviceToHost, stream);
    if (ce == cudaSuccess) {
        ce = cudaStreamSynchronize(stream);
        sync_guard.armed = false;
    }
    if (ce != cudaSuccess) return FDIT_H3_ERR_CUDA;
    for (size_t i = 0u; i < h_out.size(); ++i) out_refined_f32_host[i] = host_bf16_to_f32(h_out[i]);
    return FDIT_H3_OK;
}

struct W4A8Offsets {
    size_t w = 0;     /* I8 [N, K/2] */
    size_t s_rel = 0; /* F8_E4M3 [N, K/16] */
    size_t cb = 0;    /* F32 [16] */
    size_t s_ch = 0;  /* F32 [N] */
};

struct DitBlockLayout {
    size_t norm1 = 0, norm2 = 0, q_norm = 0, k_norm = 0;
    size_t adaln_w = 0; /* F16 [2*6*5376, 8] (audio modality 2 sliced off!) */
    size_t adaln_b = 0; /* BF16 [2*6*5376] */
    W4A8Offsets qkv, out, fc1, fc2;
    size_t total_bytes = 0;
};

static bool compute_dit_block_layout(DitBlockLayout& bl) {
    size_t cur = 0u;
    auto a = [&](size_t nb, size_t& off) -> bool {
        return safe_align_up(cur, off) && safe_add_size(off, nb, cur);
    };
    auto aw4 = [&](int32_t N, int32_t K, W4A8Offsets& o) -> bool {
        return a(static_cast<size_t>(N) * static_cast<size_t>(K / 2), o.w) &&
               a(static_cast<size_t>(N) * static_cast<size_t>(K / kW4Group), o.s_rel) &&
               a(16u * 4u, o.cb) &&
               a(static_cast<size_t>(N) * 4u, o.s_ch);
    };
    constexpr size_t kAdaRows = static_cast<size_t>(kModalKeep) * kAdaExpand * kHidden; /* 64512 */
    return a(kHidden * 4u, bl.norm1) &&
           a(kHidden * 4u, bl.norm2) &&
           a(kHeadDim * 4u, bl.q_norm) &&
           a(kHeadDim * 4u, bl.k_norm) &&
           a(kAdaRows * kCurveDim * 2u, bl.adaln_w) &&
           a(kAdaRows * 2u, bl.adaln_b) &&
           aw4(3 * kInner, kHidden, bl.qkv) &&
           aw4(kHidden, kInner, bl.out) &&
           aw4(2 * kFfn, kHidden, bl.fc1) &&
           aw4(kHidden, kFfn, bl.fc2) &&
           safe_align_up(cur, bl.total_bytes);
}

static bool pack_w4a8_linear(
    const uint8_t* payload,
    const std::unordered_map<std::string, fdit::StTensorInfo>& tm,
    const std::string& stem,
    int32_t N,
    int32_t K,
    const W4A8Offsets& o,
    uint8_t* dst)
{
    return copy_raw_bytes(payload, tm, stem + ".weight", "I8", {N, K / 2},
                          dst + o.w, static_cast<size_t>(N) * static_cast<size_t>(K / 2)) &&
           copy_raw_bytes(payload, tm, stem + ".weight_s_rel", "F8_E4M3", {N, K / kW4Group},
                          dst + o.s_rel, static_cast<size_t>(N) * static_cast<size_t>(K / kW4Group)) &&
           copy_as_f32(payload, tm, stem + ".weight_codebook", {16},
                       reinterpret_cast<float*>(dst + o.cb)) &&
           copy_as_f32(payload, tm, stem + ".weight_s_channel", {N},
                       reinterpret_cast<float*>(dst + o.s_ch));
}

static bool pack_dit_block(
    const uint8_t* payload,
    const std::unordered_map<std::string, fdit::StTensorInfo>& tm,
    int32_t idx,
    const DitBlockLayout& bl,
    uint8_t* dst)
{
    const std::string p = "blocks." + std::to_string(idx) + ".";
    constexpr int64_t kAdaFull = static_cast<int64_t>(kModalCkpt) * kAdaExpand * kHidden; /* 96768 */
    constexpr size_t  kAdaKeep = static_cast<size_t>(kModalKeep) * kAdaExpand * kHidden;  /* 64512 */
    return copy_as_f32(payload, tm, p + "norm1.weight", {kHidden}, reinterpret_cast<float*>(dst + bl.norm1)) &&
           copy_as_f32(payload, tm, p + "norm2.weight", {kHidden}, reinterpret_cast<float*>(dst + bl.norm2)) &&
           copy_as_f32(payload, tm, p + "attn.q_norm.weight", {kHeadDim}, reinterpret_cast<float*>(dst + bl.q_norm)) &&
           copy_as_f32(payload, tm, p + "attn.k_norm.weight", {kHeadDim}, reinterpret_cast<float*>(dst + bl.k_norm)) &&
           copy_as_f16_prefix(payload, tm, p + "adaln_proj.linear.weight", {kAdaFull, kCurveDim},
                              reinterpret_cast<uint16_t*>(dst + bl.adaln_w), kAdaKeep * kCurveDim) &&
           copy_as_bf16(payload, tm, p + "adaln_proj.linear.bias", {kAdaFull},
                        reinterpret_cast<uint16_t*>(dst + bl.adaln_b), kAdaKeep) &&
           pack_w4a8_linear(payload, tm, p + "attn.qkv_proj", 3 * kInner, kHidden, bl.qkv, dst) &&
           pack_w4a8_linear(payload, tm, p + "attn.out_proj", kHidden, kInner, bl.out, dst) &&
           pack_w4a8_linear(payload, tm, p + "mlp.fc1", 2 * kFfn, kHidden, bl.fc1, dst) &&
           pack_w4a8_linear(payload, tm, p + "mlp.fc2", kHidden, kFfn, bl.fc2, dst);
}

/* Transient forward scratch (reused across all steps of sample_pdd_f32, freed on return!). */
struct DitScratch {
    void* buf = nullptr;
    size_t bytes = 0u;
    int32_t cap_S = 0;
    int32_t cap_nvid = 0;
    int32_t cap_mlp = 0;
    int32_t cap_mu = 0;
    bool cap_sage = false;

    void*          lt_ws = nullptr;
    __nv_bfloat16* x = nullptr;         /* [S, 5376] */
    __nv_bfloat16* qkv_or_gu = nullptr; /* max(S * 21504, mlp_chk * 28672) BF16 */
    __nv_bfloat16* mid = nullptr;       /* max(S * 7168, mlp_chk * 5376) BF16 */
    int8_t*        q_x = nullptr;       /* max(S * 7168, mlp_chk * 14336) I8 */
    float*         s_x = nullptr;       /* [S] F32 */
    float*         mod = nullptr;       /* [M_u * 2 * 6 * 5376] F32 */
    float*         t_emb = nullptr;     /* [M_u * 8] F32 */
    int32_t*       tok_mod = nullptr;   /* [S] I32 */
    float2*        rope_cs = nullptr;   /* [S * 48] float2 */
    float*         pdd_w_eff = nullptr; /* [96 * 5376] F32 (aliased after blocks!) */
    float*         pdd_b_eff = nullptr; /* [96] F32 */
    float*         pdd_cw = nullptr;    /* [MAX_PDD_STEPS] F32 */
    float*         vid_f32 = nullptr;   /* [n_vid * 5376] F32 (aliased with qkv_or_gu!) */
    float*         patch_f32 = nullptr; /* [all_vid * 96] F32 */
    void*          sage_ws = nullptr;
    size_t         sage_ws_bytes = 0u;

    void release() {
        if (buf) { cudaFree(buf); buf = nullptr; }
        bytes = 0u; cap_S = 0; cap_nvid = 0; cap_mlp = 0; cap_mu = 0; cap_sage = false;
    }
    ~DitScratch() { release(); }

    cudaError_t ensure(int32_t S, int32_t all_vid, int32_t mlp_chk, int32_t M_u, bool use_sage) {
        if (S <= 0 || all_vid <= 0 || mlp_chk <= 0 || M_u <= 0) return cudaErrorInvalidValue;
        if (buf && S <= cap_S && all_vid <= cap_nvid && mlp_chk <= cap_mlp &&
            M_u <= cap_mu && (!use_sage || cap_sage)) {
            return cudaSuccess;
        }
        release();
        const size_t s = static_cast<size_t>(S);
        const size_t av = static_cast<size_t>(all_vid);
        const size_t mc = static_cast<size_t>(mlp_chk);
        const size_t mu = static_cast<size_t>(M_u);
        sage_ws_bytes = use_sage ? fdit_sage_attn_workspace_bytes(S, kHeads, 0) : 0u;

        size_t cur = 0u;
        auto a = [&](size_t nb, size_t& off) -> bool {
            return safe_align_up(cur, off) && safe_add_size(off, nb, cur);
        };
        size_t b_x = 0u, b_qkv = 0u, b_gu = 0u, b_vf32 = 0u;
        size_t b_mid_a = 0u, b_mid_m = 0u, b_qx_a = 0u, b_qx_m = 0u;
        size_t b_sx = 0u, b_mod = 0u, b_te = 0u, b_rc = 0u, b_pf = 0u;
        if (!safe_mul_size(s, static_cast<size_t>(kHidden) * 2u, b_x) ||
            !safe_mul_size(s, 3u * static_cast<size_t>(kInner) * 2u, b_qkv) ||
            !safe_mul_size(mc, 2u * static_cast<size_t>(kFfn) * 2u, b_gu) ||
            !safe_mul_size(av, static_cast<size_t>(kHidden) * 4u, b_vf32) ||
            !safe_mul_size(s, static_cast<size_t>(kInner) * 2u, b_mid_a) ||
            !safe_mul_size(mc, static_cast<size_t>(kHidden) * 2u, b_mid_m) ||
            !safe_mul_size(s, static_cast<size_t>(kInner), b_qx_a) ||
            !safe_mul_size(mc, static_cast<size_t>(kFfn), b_qx_m) ||
            !safe_mul_size(s, 4u, b_sx) ||
            !safe_mul_size(mu, static_cast<size_t>(kModalKeep) * kAdaExpand * kHidden * 4u, b_mod) ||
            !safe_mul_size(mu, static_cast<size_t>(kCurveDim) * 4u, b_te) ||
            !safe_mul_size(s, static_cast<size_t>(kRopePairs) * sizeof(float2), b_rc) ||
            !safe_mul_size(av, static_cast<size_t>(kPatchDim) * 4u, b_pf)) {
            return cudaErrorMemoryAllocation;
        }
        const size_t b_qkv_gu = std::max(std::max(b_qkv, b_gu), b_vf32);
        const size_t b_mid = std::max(b_mid_a, b_mid_m);
        const size_t b_qx  = std::max(b_qx_a, b_qx_m);

        size_t o_ws, o_x, o_qg, o_mid, o_qx, o_sx, o_mod, o_te, o_tm, o_rc, o_pw, o_pb, o_pc, o_pf, o_sw = 0u;
        if (!a(kLtWsBytes, o_ws) ||
            !a(b_x, o_x) ||
            !a(b_qkv_gu, o_qg) ||
            !a(b_mid, o_mid) ||
            !a(b_qx, o_qx) ||
            !a(b_sx, o_sx) ||
            !a(b_mod, o_mod) ||
            !a(b_te, o_te) ||
            !a(b_sx, o_tm) ||
            !a(b_rc, o_rc) ||
            !a(static_cast<size_t>(kPatchDim) * kHidden * 4u, o_pw) ||
            !a(kPatchDim * 4u, o_pb) ||
            !a(static_cast<size_t>(FDIT_H3_MAX_PDD_STEPS) * 4u, o_pc) ||
            !a(b_pf, o_pf) ||
            (sage_ws_bytes > 0u && !a(sage_ws_bytes, o_sw)) ||
            !safe_align_up(cur, bytes)) {
            return cudaErrorMemoryAllocation;
        }
        cudaError_t ce = cudaMalloc(&buf, bytes);
        if (ce != cudaSuccess) { buf = nullptr; bytes = 0u; return ce; }
        uint8_t* p = static_cast<uint8_t*>(buf);
        lt_ws     = p + o_ws;
        x         = reinterpret_cast<__nv_bfloat16*>(p + o_x);
        qkv_or_gu = reinterpret_cast<__nv_bfloat16*>(p + o_qg);
        vid_f32   = reinterpret_cast<float*>(p + o_qg); /* safe alias outside block loop */
        mid       = reinterpret_cast<__nv_bfloat16*>(p + o_mid);
        q_x       = reinterpret_cast<int8_t*>(p + o_qx);
        s_x       = reinterpret_cast<float*>(p + o_sx);
        mod       = reinterpret_cast<float*>(p + o_mod);
        t_emb     = reinterpret_cast<float*>(p + o_te);
        tok_mod   = reinterpret_cast<int32_t*>(p + o_tm);
        rope_cs   = reinterpret_cast<float2*>(p + o_rc);
        pdd_w_eff = reinterpret_cast<float*>(p + o_pw);
        pdd_b_eff = reinterpret_cast<float*>(p + o_pb);
        pdd_cw    = reinterpret_cast<float*>(p + o_pc);
        patch_f32 = reinterpret_cast<float*>(p + o_pf);
        sage_ws   = (sage_ws_bytes > 0u) ? (p + o_sw) : nullptr;
        cap_S = S; cap_nvid = all_vid; cap_mlp = mlp_chk; cap_mu = M_u; cap_sage = use_sage;
        return cudaSuccess;
    }
};

static void patchify_2d_f32(
    const float* lat_nchw, int32_t orig_h, int32_t orig_w,
    int32_t pad_h, int32_t pad_w, float* out_rows)
{
    const int32_t ph = pad_h / 2;
    const int32_t pw = pad_w / 2;
    const size_t plane = static_cast<size_t>(orig_h) * static_cast<size_t>(orig_w);
    for (int32_t py = 0; py < ph; ++py) {
        for (int32_t px = 0; px < pw; ++px) {
            float* dst = out_rows + (static_cast<size_t>(py) * static_cast<size_t>(pw) +
                                     static_cast<size_t>(px)) * kPatchDim;
            for (int32_t c = 0; c < kLatCh; ++c) {
                const float* cp = lat_nchw + static_cast<size_t>(c) * plane;
                for (int32_t dy = 0; dy < 2; ++dy) {
                    const int32_t y = py * 2 + dy;
                    for (int32_t dx = 0; dx < 2; ++dx) {
                        const int32_t x = px * 2 + dx;
                        float v = (y < orig_h && x < orig_w) ? cp[static_cast<size_t>(y) * orig_w + x] : 0.0f;
                        if (!std::isfinite(v)) v = 0.0f;
                        dst[c * 4 + dy * 2 + dx] = v;
                    }
                }
            }
        }
    }
}

static void unpatchify_negate_2d_f32(
    const float* rows, int32_t orig_h, int32_t orig_w,
    int32_t pad_h, int32_t pad_w, float* out_nchw)
{
    const int32_t ph = pad_h / 2;
    const int32_t pw = pad_w / 2;
    const size_t plane = static_cast<size_t>(orig_h) * static_cast<size_t>(orig_w);
    for (int32_t py = 0; py < ph; ++py) {
        for (int32_t px = 0; px < pw; ++px) {
            const float* src = rows + (static_cast<size_t>(py) * static_cast<size_t>(pw) +
                                       static_cast<size_t>(px)) * kPatchDim;
            for (int32_t c = 0; c < kLatCh; ++c) {
                float* cp = out_nchw + static_cast<size_t>(c) * plane;
                for (int32_t dy = 0; dy < 2; ++dy) {
                    const int32_t y = py * 2 + dy;
                    if (y >= orig_h) continue;
                    for (int32_t dx = 0; dx < 2; ++dx) {
                        const int32_t x = px * 2 + dx;
                        if (x >= orig_w) continue;
                        /* MiniMaxH3ImageModel._forward returns -out matching CONST flow! */
                        cp[static_cast<size_t>(y) * static_cast<size_t>(orig_w) + x] = -src[c * 4 + dy * 2 + dx];
                    }
                }
            }
        }
    }
}

static void append_frame_rope_cs(
    double t_pos, int32_t pad_h, int32_t pad_w,
    const float inv_freq[kInvFreqLen],
    std::vector<float2>& out_cs)
{
    const int32_t nh = pad_h / 2;
    const int32_t nw = pad_w / 2;
    const double area = std::sqrt(static_cast<double>(pad_h) * static_cast<double>(pad_w));
    const double rh = static_cast<double>(pad_h) / area;
    const double rw = static_cast<double>(pad_w) / area;
    const float tf = static_cast<float>(t_pos);

    float2 t_cs[kInvFreqLen];
    for (int32_t k = 0; k < kInvFreqLen; ++k) {
        const double ang = static_cast<double>(tf) * static_cast<double>(inv_freq[k]);
        t_cs[k] = make_float2(static_cast<float>(std::cos(ang)), static_cast<float>(std::sin(ang)));
    }
    std::vector<float> w_axis(static_cast<size_t>(nw));
    for (int32_t x = 0; x < nw; ++x) {
        w_axis[static_cast<size_t>(x)] =
            static_cast<float>((static_cast<double>(x) * (rw / static_cast<double>(nw)) + (1.0 - rw) * 0.5) * 32.0);
    }
    for (int32_t y = 0; y < nh; ++y) {
        const float hf = static_cast<float>((static_cast<double>(y) * (rh / static_cast<double>(nh)) + (1.0 - rh) * 0.5) * 32.0);
        float2 h_cs[kInvFreqLen];
        for (int32_t k = 0; k < kInvFreqLen; ++k) {
            const double ang = static_cast<double>(hf) * static_cast<double>(inv_freq[k]);
            h_cs[k] = make_float2(static_cast<float>(std::cos(ang)), static_cast<float>(std::sin(ang)));
        }
        for (int32_t x = 0; x < nw; ++x) {
            const float wf = w_axis[static_cast<size_t>(x)];
            const size_t base = out_cs.size();
            out_cs.resize(base + kRopePairs);
            for (int32_t k = 0; k < kInvFreqLen; ++k) {
                out_cs[base + k] = t_cs[k];
                out_cs[base + kInvFreqLen + k] = h_cs[k];
                const double ang = static_cast<double>(wf) * static_cast<double>(inv_freq[k]);
                out_cs[base + 2 * kInvFreqLen + k] =
                    make_float2(static_cast<float>(std::cos(ang)), static_cast<float>(std::sin(ang)));
            }
        }
    }
}

static void eval_curve_lerp(const float* table, float t_val, float out8[kCurveDim]) {
    const float tc = std::min(1.0f, std::max(0.0f, t_val));
    const float pos = tc * static_cast<float>(kCurveGrid - 1);
    const int32_t i0 = std::min(kCurveGrid - 2, std::max(0, static_cast<int32_t>(std::floor(pos))));
    const float frac = pos - static_cast<float>(i0);
    const float* r0 = table + static_cast<size_t>(i0) * kCurveDim;
    const float* r1 = table + static_cast<size_t>(i0 + 1) * kCurveDim;
    for (int32_t k = 0; k < kCurveDim; ++k) {
        out8[k] = r0[k] + frac * (r1[k] - r0[k]);
    }
}

static void build_pdd_schedule(const std::vector<float>& grid, int32_t num_steps, float* out_sigmas) {
    /* Matches MiniMaxH3ImageModelSampling: linear interpolation in grid index (1.0 -> 0.0). */
    const int32_t n = static_cast<int32_t>(grid.size()) - 1;
    for (int32_t s = 0; s <= num_steps; ++s) {
        if (s == 0) { out_sigmas[s] = grid.front(); continue; }
        if (s == num_steps) { out_sigmas[s] = grid.back(); continue; }
        /* Ascending grid index matching sampling.py: pos = (1 - s/num_steps) * n */
        const float u = static_cast<float>(s) / static_cast<float>(num_steps);
        const float pos_desc = u * static_cast<float>(n);
        const int32_t i0 = std::min(n - 1, std::max(0, static_cast<int32_t>(std::floor(pos_desc))));
        const float frac = pos_desc - static_cast<float>(i0);
        out_sigmas[s] = grid[static_cast<size_t>(i0)] +
                        frac * (grid[static_cast<size_t>(i0 + 1)] - grid[static_cast<size_t>(i0)]);
    }
}

} /* namespace */

/* ============================================================================
 * FD-W32i Speed-of-Light fused & 2D-vectorized kernels.
 * File-scope static __global__ OUTSIDE any anonymous namespace; 0 B stack /
 * 0 B local spills on sm_80 AND sm_120 (exact CMake IEEE flags, no fast math).
 * Every kernel below is an EXACT 0-BIT-DIFF replacement for its legacy
 * counterpart defined inside the anonymous namespace above.
 * ============================================================================ */

/* FUSED Step-5e gated residual (slot 2) + Step-5f affine RMSNorm(5376) + AdaLN
 * (1+scale)+shift (slots 3,4) + Regular FWHT-256 + rowwise symmetric INT8 quant.
 * 21 warps = 672 threads/CTA, 1 CTA per row. col = warp*256 + lane*8 matches
 * h3_rmsnorm_adaln_convrot_quant_i8_bf16_kernel thread-for-thread, so the warp
 * reduction order / RMSNorm / AdaLN / FWHT / amax / INT8 quant are bit-identical
 * to running h3_mod_gate_add_bf16_kernel + h3_rmsnorm_adaln_convrot_quant_i8_bf16_kernel
 * back-to-back (the BF16 store round-trip is reproduced register-side via
 * __float2bfloat16_rn before the squared-sum). Eliminates 32 launches + 32 full
 * [cm, 5376] BF16 DRAM reads per step! */
__global__ static void __launch_bounds__(672) h3_mod_gate_add_rmsnorm_adaln_convrot_quant_i8_sol_kernel(
    __nv_bfloat16* __restrict__ x_bf16,          /* [M, 5376] in/out */
    const __nv_bfloat16* __restrict__ other_bf16, /* [M, 5376] residual source */
    const float* __restrict__ norm_w_f32,         /* [5376] */
    const float* __restrict__ mod_f32,            /* [M_u * 2, 6, 5376] */
    const int32_t* __restrict__ tok_mod_row,      /* [M] -> index in [0, M_u * 2) */
    int32_t slot_gate,   /* 2 (MSA gated residual) */
    int32_t slot_shift,  /* 3 (MLP shift) */
    int32_t slot_scale,  /* 4 (MLP scale) */
    int8_t* __restrict__ q_out,                   /* [M, 5376] */
    float* __restrict__ scale_out,                /* [M] */
    float eps)
{
    __shared__ float s_red[kWarpsHidden + 1];
    const size_t row = static_cast<size_t>(blockIdx.x);
    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t col = warp * kGroupRot + lane * 8;

    /* Step-5e fusion: xv[r] = fmaf(ov[r], g[r], xv[r]) — identical to h3_mod_gate_add_bf16_kernel. */
    float xv[8], ov[8];
    h3_load_bf16x8(x_bf16 + row * kHidden + col, xv);
    h3_load_bf16x8(other_bf16 + row * kHidden + col, ov);
    const int32_t mr = __ldg(tok_mod_row + row);
    const float* gp = mod_f32 + (static_cast<size_t>(mr) * kAdaExpand + slot_gate) * kHidden + col;
    const float4 g0 = *reinterpret_cast<const float4*>(gp);
    const float4 g1 = *reinterpret_cast<const float4*>(gp + 4);
    xv[0] = fmaf(ov[0], g0.x, xv[0]);
    xv[1] = fmaf(ov[1], g0.y, xv[1]);
    xv[2] = fmaf(ov[2], g0.z, xv[2]);
    xv[3] = fmaf(ov[3], g0.w, xv[3]);
    xv[4] = fmaf(ov[4], g1.x, xv[4]);
    xv[5] = fmaf(ov[5], g1.y, xv[5]);
    xv[6] = fmaf(ov[6], g1.z, xv[6]);
    xv[7] = fmaf(ov[7], g1.w, xv[7]);
    h3_store_bf16x8(x_bf16 + row * kHidden + col, xv);

    /* Bit-exact round-trip: the legacy back-to-back pair re-reads the BF16 store as FP32. */
    float v[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) v[r] = __bfloat162float(__float2bfloat16_rn(xv[r]));

    /* Remainder of h3_rmsnorm_adaln_convrot_quant_i8_bf16_kernel body, verbatim. */
    float lsq = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) lsq = fmaf(v[r], v[r], lsq);
    lsq = h3_warp_sum(lsq);
    if (lane == 0) s_red[warp] = lsq;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < kWarpsHidden) ? s_red[lane] : 0.0f;
        t = h3_warp_sum(t);
        if (lane == 0) {
            const float ms = t * (1.0f / static_cast<float>(kHidden)) + eps;
            s_red[kWarpsHidden] = (isfinite(ms) && ms > 0.0f) ? rsqrtf(ms) : 0.0f;
        }
    }
    __syncthreads();
    const float irms = s_red[kWarpsHidden];

    const float* sh_p = mod_f32 + (static_cast<size_t>(mr) * kAdaExpand + slot_shift) * kHidden + col;
    const float* sc_p = mod_f32 + (static_cast<size_t>(mr) * kAdaExpand + slot_scale) * kHidden + col;

    const float4 nw0 = *reinterpret_cast<const float4*>(norm_w_f32 + col);
    const float4 nw1 = *reinterpret_cast<const float4*>(norm_w_f32 + col + 4);
    const float4 sh0 = *reinterpret_cast<const float4*>(sh_p);
    const float4 sh1 = *reinterpret_cast<const float4*>(sh_p + 4);
    const float4 sc0 = *reinterpret_cast<const float4*>(sc_p);
    const float4 sc1 = *reinterpret_cast<const float4*>(sc_p + 4);

    v[0] = fmaf(v[0] * irms * nw0.x, 1.0f + sc0.x, sh0.x);
    v[1] = fmaf(v[1] * irms * nw0.y, 1.0f + sc0.y, sh0.y);
    v[2] = fmaf(v[2] * irms * nw0.z, 1.0f + sc0.z, sh0.z);
    v[3] = fmaf(v[3] * irms * nw0.w, 1.0f + sc0.w, sh0.w);
    v[4] = fmaf(v[4] * irms * nw1.x, 1.0f + sc1.x, sh1.x);
    v[5] = fmaf(v[5] * irms * nw1.y, 1.0f + sc1.y, sh1.y);
    v[6] = fmaf(v[6] * irms * nw1.z, 1.0f + sc1.z, sh1.z);
    v[7] = fmaf(v[7] * irms * nw1.w, 1.0f + sc1.w, sh1.w);

    h3_fwht256_regular_warp(v);

    float amax = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) amax = fmaxf(amax, fabsf(v[r]));
    amax = h3_warp_max(amax);
    __syncthreads(); /* separate s_red reuse from sum reduction (WAR-safe!) */
    if (lane == 0) s_red[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < kWarpsHidden) ? s_red[lane] : 0.0f;
        m = h3_warp_max(m);
        if (lane == 0) s_red[kWarpsHidden] = m;
    }
    __syncthreads();
    const float rmax = s_red[kWarpsHidden];
    const float sc = isfinite(rmax) ? fmaxf(rmax * (1.0f / 127.0f), 1e-30f) : 1.0f;
    const float inv_sc = 1.0f / sc;
    if (threadIdx.x == 0) scale_out[row] = sc;

    h3_store_i8x8(q_out + row * kHidden + col, v, inv_sc);
}

/* 2D-vectorized gated residual add: grid (ceil(672/256), M), 256 threads — zero 64-bit
 * idx / 672 integer division. Identical h3_load_bf16x8 / fmaf / h3_store_bf16x8 math as
 * h3_mod_gate_add_bf16_kernel -> EXACT 0-BIT-DIFF. */
__global__ static void h3_mod_gate_add_sol_kernel(
    __nv_bfloat16* __restrict__ x_bf16,
    const __nv_bfloat16* __restrict__ other_bf16,
    const float* __restrict__ mod_f32,
    const int32_t* __restrict__ tok_mod_row,
    int32_t slot_gate,
    int32_t M)
{
    const uint32_t vec = static_cast<uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (vec >= static_cast<uint32_t>(kHidden / 8u)) return;
    const size_t row = static_cast<size_t>(blockIdx.y);
    if (static_cast<int32_t>(row) >= M) return;
    const int32_t col = static_cast<int32_t>(vec) * 8;
    const int32_t mr = __ldg(tok_mod_row + row);
    const float* gp = mod_f32 + (static_cast<size_t>(mr) * kAdaExpand + slot_gate) * kHidden + col;

    float xv[8], ov[8];
    h3_load_bf16x8(x_bf16 + row * kHidden + col, xv);
    h3_load_bf16x8(other_bf16 + row * kHidden + col, ov);
    const float4 g0 = *reinterpret_cast<const float4*>(gp);
    const float4 g1 = *reinterpret_cast<const float4*>(gp + 4);
    xv[0] = fmaf(ov[0], g0.x, xv[0]);
    xv[1] = fmaf(ov[1], g0.y, xv[1]);
    xv[2] = fmaf(ov[2], g0.z, xv[2]);
    xv[3] = fmaf(ov[3], g0.w, xv[3]);
    xv[4] = fmaf(ov[4], g1.x, xv[4]);
    xv[5] = fmaf(ov[5], g1.y, xv[5]);
    xv[6] = fmaf(ov[6], g1.z, xv[6]);
    xv[7] = fmaf(ov[7], g1.w, xv[7]);
    h3_store_bf16x8(x_bf16 + row * kHidden + col, xv);
}

/* 2D-vectorized curve-basis AdaLN projection: grid (ceil(rows_per_t/256), M_u), 256 threads —
 * zero 64-bit idx / rows_per_t division. t_emb[m][0..7] loaded once as two float4 and
 * w_f16[r][0..7] as one uint4 (8 x __half, 16B aligned since kCurveDim == 8 -> LDG.E.128).
 * Identical sequential fmaf order k = 0..7 -> EXACT 0-BIT-DIFF. */
__global__ static void h3_adaln_curve_proj_sol_kernel(
    const float* __restrict__ t_emb_f32,      /* [M_u, 8] */
    const __half* __restrict__ w_f16,         /* [rows_per_t, 8] */
    const __nv_bfloat16* __restrict__ b_bf16, /* [rows_per_t] */
    float* __restrict__ out_f32,              /* [M_u * rows_per_t] */
    int32_t rows_per_t)
{
    const uint32_t r = static_cast<uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (r >= static_cast<uint32_t>(rows_per_t)) return;
    const size_t m = static_cast<size_t>(blockIdx.y);
    const float4 t0 = *reinterpret_cast<const float4*>(t_emb_f32 + m * static_cast<size_t>(kCurveDim));
    const float4 t1 = *reinterpret_cast<const float4*>(t_emb_f32 + m * static_cast<size_t>(kCurveDim) + 4);
    const uint4 wv = *reinterpret_cast<const uint4*>(w_f16 + r * static_cast<size_t>(kCurveDim));
    __half wh[8];
    std::memcpy(wh, &wv, 16u);
    float acc = __bfloat162float(b_bf16[r]);
    acc = fmaf(t0.x, __half2float(wh[0]), acc);
    acc = fmaf(t0.y, __half2float(wh[1]), acc);
    acc = fmaf(t0.z, __half2float(wh[2]), acc);
    acc = fmaf(t0.w, __half2float(wh[3]), acc);
    acc = fmaf(t1.x, __half2float(wh[4]), acc);
    acc = fmaf(t1.y, __half2float(wh[5]), acc);
    acc = fmaf(t1.z, __half2float(wh[6]), acc);
    acc = fmaf(t1.w, __half2float(wh[7]), acc);
    out_f32[m * static_cast<size_t>(rows_per_t) + r] = acc;
}

/* 2D-vectorized BF16 SwiGLU: grid (ceil(H/8/256), M), 256 threads (used when (H & 7) == 0) —
 * replaces the scalar h3_swiglu_bf16_kernel 64-bit idx / H division with 8-wide
 * h3_load_bf16x8 on gate & up + exact identical sg * u math + h3_store_bf16x8 -> 0-BIT-DIFF. */
__global__ static void h3_swiglu_bf16_sol_kernel(
    const __nv_bfloat16* __restrict__ gu,   /* [M, 2H] */
    __nv_bfloat16* __restrict__ act,        /* [M, H] */
    int32_t H)
{
    const uint32_t vec = static_cast<uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (vec * 8u >= static_cast<uint32_t>(H)) return;
    const size_t row = static_cast<size_t>(blockIdx.y);
    const int32_t c = static_cast<int32_t>(vec) * 8;
    const size_t base = row * (2u * static_cast<size_t>(H));
    float gv[8], uv[8];
    h3_load_bf16x8(gu + base + c, gv);
    h3_load_bf16x8(gu + base + static_cast<size_t>(H) + c, uv);
    float ov[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float g = gv[r];
        const float sg = !isfinite(g) ? ((g > 0.0f) ? g : 0.0f)
                                      : ((g < -88.0f) ? 0.0f : (g / (1.0f + expf(-g))));
        const float prod = sg * uv[r];
        ov[r] = isfinite(prod) ? prod : 0.0f;
    }
    h3_store_bf16x8(act + row * static_cast<size_t>(H) + c, ov);
}

/* 2D-vectorized add-bias (BF16 in-place): grid (ceil(D/8/256), M), uint4 (8 x BF16) — zero
 * 64-bit idx % D modulo; scalar tail fallback when D is not divisible by 8 -> 0-BIT-DIFF. */
__global__ static void h3_add_bias_bf16_sol_kernel(
    __nv_bfloat16* __restrict__ y,      /* [M, D] in/out */
    const float* __restrict__ bias,     /* [D] */
    int32_t D)
{
    const uint32_t v = static_cast<uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t row = static_cast<size_t>(blockIdx.y);
    __nv_bfloat16* yr = y + row * static_cast<size_t>(D);
    const uint32_t c = v * 8u;
    if (c + 8u <= static_cast<uint32_t>(D)) {
        float x[8];
        h3_load_bf16x8(yr + c, x);
        const float4 p0 = *reinterpret_cast<const float4*>(bias + c);
        const float4 p1 = *reinterpret_cast<const float4*>(bias + c + 4);
        x[0] += p0.x; x[1] += p0.y; x[2] += p0.z; x[3] += p0.w;
        x[4] += p1.x; x[5] += p1.y; x[6] += p1.z; x[7] += p1.w;
        h3_store_bf16x8(yr + c, x);
    } else if (c < static_cast<uint32_t>(D)) {
        for (uint32_t j = c; j < static_cast<uint32_t>(D); ++j) {
            yr[j] = __float2bfloat16_rn(__bfloat162float(yr[j]) + __ldg(bias + j));
        }
    }
}

/* 2D-vectorized F32 + bias -> BF16 cast: grid (ceil(D/4/256), M), float4 in / uint2 out — zero
 * 64-bit idx % D modulo; scalar tail fallback when D is not divisible by 4 -> 0-BIT-DIFF. */
__global__ static void h3_add_bias_f32_to_bf16_sol_kernel(
    const float* __restrict__ y_f32,      /* [M, D] */
    const float* __restrict__ bias_f32,   /* [D] */
    __nv_bfloat16* __restrict__ out_bf16, /* [M, D] */
    int32_t D)
{
    const uint32_t v = static_cast<uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t row = static_cast<size_t>(blockIdx.y);
    const uint32_t c = v * 4u;
    const float* src = y_f32 + row * static_cast<size_t>(D);
    __nv_bfloat16* dst = out_bf16 + row * static_cast<size_t>(D);
    if (c + 4u <= static_cast<uint32_t>(D)) {
        const float4 f = *reinterpret_cast<const float4*>(src + c);
        const float4 p = *reinterpret_cast<const float4*>(bias_f32 + c);
        const __nv_bfloat162 lo = __floats2bfloat162_rn(f.x + p.x, f.y + p.y);
        const __nv_bfloat162 hi = __floats2bfloat162_rn(f.z + p.z, f.w + p.w);
        uint2 u;
        std::memcpy(&u.x, &lo, 4u);
        std::memcpy(&u.y, &hi, 4u);
        *reinterpret_cast<uint2*>(dst + c) = u;
    } else if (c < static_cast<uint32_t>(D)) {
        for (uint32_t j = c; j < static_cast<uint32_t>(D); ++j) {
            dst[j] = __float2bfloat16_rn(src[j] + __ldg(bias_f32 + j));
        }
    }
}

/* 2D-vectorized F32 += bias: grid (ceil(D/4/256), M), float4 — zero 64-bit idx % D modulo;
 * scalar tail fallback when D is not divisible by 4 -> 0-BIT-DIFF. */
__global__ static void h3_add_bias_f32_sol_kernel(
    float* __restrict__ y_f32,         /* [M, D] in/out */
    const float* __restrict__ bias_f32, /* [D] */
    int32_t D)
{
    const uint32_t v = static_cast<uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t row = static_cast<size_t>(blockIdx.y);
    const uint32_t c = v * 4u;
    float* yr = y_f32 + row * static_cast<size_t>(D);
    if (c + 4u <= static_cast<uint32_t>(D)) {
        float4 f = *reinterpret_cast<const float4*>(yr + c);
        const float4 p = *reinterpret_cast<const float4*>(bias_f32 + c);
        f.x += p.x; f.y += p.y; f.z += p.z; f.w += p.w;
        *reinterpret_cast<float4*>(yr + c) = f;
    } else if (c < static_cast<uint32_t>(D)) {
        for (uint32_t j = c; j < static_cast<uint32_t>(D); ++j) yr[j] += __ldg(bias_f32 + j);
    }
}

/* float4 4-wide vectorized PDD delta-head blending (used when (elems & 3u) == 0 and the
 * bank/out pointers are 16B aligned): identical acc = bank[i]; then sequential
 * fmaf(weights[k], bank[k*elems+i], acc) order -> EXACT 0-BIT-DIFF; clean scalar tail. */
__global__ static void h3_blend_pdd_f32_sol_kernel(
    const float* __restrict__ bank,    /* [pdd_steps, elems] */
    const float* __restrict__ weights, /* [pdd_steps] (weights[0] unused; base=1.0) */
    float* __restrict__ out,           /* [elems] */
    size_t elems,
    int32_t first_k,
    int32_t stop_k)
{
    const size_t i = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4u;
    if (i >= elems) return;
    if (i + 4u <= elems) {
        float4 acc = *reinterpret_cast<const float4*>(bank + i);
        for (int32_t k = first_k; k < stop_k; ++k) {
            const float wk = __ldg(weights + k);
            const float4 bk = *reinterpret_cast<const float4*>(bank + static_cast<size_t>(k) * elems + i);
            acc.x = fmaf(wk, bk.x, acc.x);
            acc.y = fmaf(wk, bk.y, acc.y);
            acc.z = fmaf(wk, bk.z, acc.z);
            acc.w = fmaf(wk, bk.w, acc.w);
        }
        *reinterpret_cast<float4*>(out + i) = acc;
    } else {
        for (size_t j = i; j < elems; ++j) {
            float a = bank[j];
            for (int32_t k = first_k; k < stop_k; ++k) {
                a = fmaf(__ldg(weights + k), bank[static_cast<size_t>(k) * elems + j], a);
            }
            out[j] = a;
        }
    }
}

struct FditMinimaxH3Dit {
    cublasLtHandle_t lt = nullptr;
    int32_t num_layers = 0;
    int32_t pdd_steps = FDIT_H3_DEFAULT_PDD_STEPS;
    int32_t attn_mode = FDIT_H3_ATTN_SAGE_INT8;
    int32_t mlp_chunk = kDefaultMlpChk;
    int32_t resident_count = 0;

    std::vector<float> pdd_sigmas;     /* [pdd_steps + 1], decreasing 1.0 -> 0.0 */
    std::vector<float> adaln_t_table;  /* [1025 * 8] F32 on host (tiny: 32.8 KB!) */
    float inv_freq[kInvFreqLen] = {};

    DitBlockLayout blk_layout{};

    void* small_arena = nullptr;
    size_t small_arena_bytes = 0u;
    const float*         d_vpatch_w = nullptr; /* [5376, 96] F32 */
    const float*         d_vpatch_b = nullptr; /* [5376] F32 */
    const float*         d_fnorm_w = nullptr;  /* [5376] F32 */
    const __half*        d_fada_w = nullptr;   /* [10752, 8] F16 */
    const __nv_bfloat16* d_fada_b = nullptr;   /* [10752] BF16 */
    const float*         d_vout_w = nullptr;   /* [pdd_steps * 96, 5376] F32 */
    const float*         d_vout_b = nullptr;   /* [pdd_steps * 96] F32 */

    RefinerState refiner;

    std::vector<void*> resident_dev;
    std::vector<std::unique_ptr<fdit::PinnedHostBlock>> streamed_host;
    fdit::DoubleBufBlockStreamer streamer;

    FditMinimaxH3DitStats stats{};
};

namespace {

static int32_t forward_with_scratch(
    FditMinimaxH3Dit* dit,
    DitScratch& sc,
    const float* x_nchw_f32_host,
    int32_t orig_h,
    int32_t orig_w,
    float sigma,
    float sigma_next,
    const float* refined_txt_f32_host, /* [txt_len, 5376] */
    int32_t txt_len,
    const uint8_t* optional_txt_tags,
    const FditMinimaxH3RefImage* optional_refs,
    int32_t num_refs,
    float* out_vel_nchw_f32_host,
    cudaStream_t stream)
{
    if (!std::isfinite(sigma) || !std::isfinite(sigma_next) ||
        sigma < -1e-4f || sigma > 1.0001f || sigma_next < -1e-4f || sigma_next > 1.0001f) {
        return FDIT_H3_ERR_ARG;
    }
    if (orig_h <= 0 || orig_w <= 0 || orig_h > kMaxLatDim || orig_w > kMaxLatDim ||
        txt_len <= 0 || txt_len > kMaxTxtLen || num_refs < 0 || num_refs > kMaxNumRefs) {
        return FDIT_H3_ERR_ARG;
    }
    if (num_refs > 0 && !optional_refs) return FDIT_H3_ERR_ARG;
    const bool legacy = h3_dit_use_legacy(); /* FD-W32i: per-call SoL <-> LEGACY rollback */

    size_t x_hw = 0u, x_elems = 0u, x_bytes = 0u, txt_elems = 0u, txt_bytes = 0u;
    if (!safe_mul_size(static_cast<size_t>(orig_h), static_cast<size_t>(orig_w), x_hw) ||
        !safe_mul_size(x_hw, static_cast<size_t>(kLatCh), x_elems) ||
        !safe_mul_size(x_elems, sizeof(float), x_bytes) ||
        !safe_mul_size(static_cast<size_t>(txt_len), static_cast<size_t>(kHidden), txt_elems) ||
        !safe_mul_size(txt_elems, sizeof(float), txt_bytes) ||
        ptr_ranges_overlap(out_vel_nchw_f32_host, x_bytes, x_nchw_f32_host, x_bytes) ||
        ptr_ranges_overlap(out_vel_nchw_f32_host, x_bytes, refined_txt_f32_host, txt_bytes) ||
        ptr_ranges_overlap(out_vel_nchw_f32_host, x_bytes, optional_txt_tags, static_cast<size_t>(txt_len))) {
        return FDIT_H3_ERR_ARG;
    }

    const double t0 = now_ms();
    const int32_t pad_h = (orig_h + 1) & ~1;
    const int32_t pad_w = (orig_w + 1) & ~1;
    size_t tgt_tok_sz = 0u;
    if (!safe_mul_size(static_cast<size_t>(pad_h / 2), static_cast<size_t>(pad_w / 2), tgt_tok_sz) ||
        tgt_tok_sz > static_cast<size_t>(INT32_MAX)) {
        return FDIT_H3_ERR_ARG;
    }
    const int32_t n_tgt = static_cast<int32_t>(tgt_tok_sz);

    size_t total_ref_tok = 0u;
    if (!validate_refs_and_overlap(optional_refs, num_refs, out_vel_nchw_f32_host, x_bytes, &total_ref_tok)) {
        return FDIT_H3_ERR_ARG;
    }
    size_t all_vid_sz = 0u, s_sz = 0u;
    if (!safe_add_size(total_ref_tok, tgt_tok_sz, all_vid_sz) ||
        !safe_add_size(static_cast<size_t>(txt_len), all_vid_sz, s_sz) ||
        s_sz > 1048576u) {
        return FDIT_H3_ERR_ARG;
    }
    const int32_t all_vid = static_cast<int32_t>(all_vid_sz);
    const int32_t S = static_cast<int32_t>(s_sz);
    const int32_t mlp_chk = std::min(S, std::max(128, dit->mlp_chunk));

    /* Unique sorted timesteps matching MiniMaxH3ImageModel._forward (model.py:871-875). */
    const float t_main = 1.0f - sigma;
    std::vector<float> unique_t;
    unique_t.push_back(t_main);
    float t_ref = std::max(t_main, FDIT_H3_VIS_COND_T);
    if (num_refs > 0 && t_ref != t_main) {
        unique_t.push_back(t_ref);
        std::sort(unique_t.begin(), unique_t.end());
    }
    const int32_t M_u = static_cast<int32_t>(unique_t.size());
    const int32_t t_idx_main = (unique_t[0] == t_main) ? 0 : 1;
    const int32_t t_idx_ref  = (M_u == 1) ? 0 : ((unique_t[0] == t_ref) ? 0 : 1);

    const bool use_sage = (dit->attn_mode == FDIT_H3_ATTN_SAGE_INT8);
    cudaError_t ce = sc.ensure(S, all_vid, mlp_chk, M_u, use_sage);
    if (ce != cudaSuccess) return FDIT_H3_ERR_OOM;
    dit->stats.scratch_vram_bytes = sc.bytes;

    /* 1. Build per-token modality row indices [S] -> t_idx * 2 + tag (0=visual, 1=text). */
    std::vector<int32_t> h_tok_mod(static_cast<size_t>(S));
    for (int32_t i = 0; i < txt_len; ++i) {
        int32_t tag = FDIT_H3_TAG_TEXT;
        if (optional_txt_tags) {
            if (optional_txt_tags[i] > 1u) return FDIT_H3_ERR_ARG;
            tag = static_cast<int32_t>(optional_txt_tags[i]);
        }
        h_tok_mod[static_cast<size_t>(i)] = t_idx_main * kModalKeep + tag;
    }
    for (size_t i = 0u; i < total_ref_tok; ++i) {
        h_tok_mod[static_cast<size_t>(txt_len) + i] = t_idx_ref * kModalKeep + FDIT_H3_TAG_VISUAL;
    }
    for (int32_t i = 0; i < n_tgt; ++i) {
        h_tok_mod[static_cast<size_t>(txt_len) + total_ref_tok + static_cast<size_t>(i)] =
            t_idx_main * kModalKeep + FDIT_H3_TAG_VISUAL;
    }

    /* 2. Build 3D partial split-half RoPE (cos, sin) table [S, 48]. */
    std::vector<float2> h_rope_cs;
    h_rope_cs.reserve(static_cast<size_t>(S) * kRopePairs);
    for (int32_t i = 0; i < txt_len; ++i) {
        const float tf = static_cast<float>(static_cast<double>(i));
        for (int32_t k = 0; k < kInvFreqLen; ++k) {
            const double ang = static_cast<double>(tf) * static_cast<double>(dit->inv_freq[k]);
            h_rope_cs.push_back(make_float2(static_cast<float>(std::cos(ang)), static_cast<float>(std::sin(ang))));
        }
        for (int32_t k = 0; k < 2 * kInvFreqLen; ++k) {
            h_rope_cs.push_back(make_float2(1.0f, 0.0f)); /* h=0, w=0 for text */
        }
    }
    double cursor = static_cast<double>(txt_len);
    for (int32_t r = 0; r < num_refs; ++r) {
        const int32_t rph = (optional_refs[r].lat_h + 1) & ~1;
        const int32_t rpw = (optional_refs[r].lat_w + 1) & ~1;
        append_frame_rope_cs(cursor, rph, rpw, dit->inv_freq, h_rope_cs);
        cursor += 1.0;
    }
    append_frame_rope_cs(cursor, pad_h, pad_w, dit->inv_freq, h_rope_cs);

    /* 3. Evaluate curve-basis time embeddings [M_u, 8] FP32. */
    std::vector<float> h_temb(static_cast<size_t>(M_u) * kCurveDim);
    for (int32_t m = 0; m < M_u; ++m) {
        eval_curve_lerp(dit->adaln_t_table.data(), unique_t[static_cast<size_t>(m)],
                        h_temb.data() + static_cast<size_t>(m) * kCurveDim);
    }

    /* 4. Pack refined text [txt_len, 5376] BF16 + patchified visual tokens [all_vid, 96] FP32. */
    std::vector<uint16_t> h_txt_bf16(static_cast<size_t>(txt_len) * kHidden);
    for (size_t i = 0u; i < h_txt_bf16.size(); ++i) {
        h_txt_bf16[i] = host_f32_to_bf16(refined_txt_f32_host[i]);
    }
    std::vector<float> h_patches(static_cast<size_t>(all_vid) * kPatchDim);
    size_t v_off = 0u;
    for (int32_t r = 0; r < num_refs; ++r) {
        const auto& rf = optional_refs[r];
        const int32_t rph = (rf.lat_h + 1) & ~1;
        const int32_t rpw = (rf.lat_w + 1) & ~1;
        const size_t n_r = static_cast<size_t>(rph / 2) * static_cast<size_t>(rpw / 2);
        float* dst_r = h_patches.data() + v_off * kPatchDim;
        patchify_2d_f32(rf.lat_nchw_f32_host, rf.lat_h, rf.lat_w, rph, rpw, dst_r);
        const float aug = (rf.cond_noise_aug <= 0.0f) ? FDIT_H3_VIS_COND_T : rf.cond_noise_aug;
        if (std::isfinite(aug) && aug < 1.0f) {
            std::vector<float> rn(n_r * kPatchDim);
            fill_randn_f32(rn.data(), rn.size(), rf.seed);
            for (size_t j = 0u; j < rn.size(); ++j) dst_r[j] = aug * dst_r[j] + (1.0f - aug) * rn[j];
        }
        v_off += n_r;
    }
    patchify_2d_f32(x_nchw_f32_host, orig_h, orig_w, pad_h, pad_w, h_patches.data() + v_off * kPatchDim);

    /* Hoist PDD host blend weights and output DMA staging ABOVE SyncOnErr so all async-DMA
     * host buffers (plus caller-owned sc) outlive cudaStreamSynchronize on any exit/throw. */
    float hw[FDIT_H3_MAX_PDD_STEPS] = {};
    std::vector<float> h_out_rows;
    struct SyncOnErr {
        cudaStream_t s;
        fdit::DoubleBufBlockStreamer* st;
        bool primed;
        bool armed;
        ~SyncOnErr() {
            if (armed) {
                (void)cudaStreamSynchronize(s);
                if (primed && st) st->reset_idle();
            }
        }
    } sync_guard{stream, &dit->streamer, false, true};

    /* Upload metadata & inputs. */
    ce = cudaMemcpyAsync(sc.tok_mod, h_tok_mod.data(), h_tok_mod.size() * 4u, cudaMemcpyHostToDevice, stream);
    if (ce == cudaSuccess)
        ce = cudaMemcpyAsync(sc.rope_cs, h_rope_cs.data(), h_rope_cs.size() * sizeof(float2), cudaMemcpyHostToDevice, stream);
    if (ce == cudaSuccess)
        ce = cudaMemcpyAsync(sc.t_emb, h_temb.data(), h_temb.size() * 4u, cudaMemcpyHostToDevice, stream);
    if (ce == cudaSuccess)
        ce = cudaMemcpyAsync(sc.x, h_txt_bf16.data(), h_txt_bf16.size() * 2u, cudaMemcpyHostToDevice, stream);
    if (ce == cudaSuccess)
        ce = cudaMemcpyAsync(sc.patch_f32, h_patches.data(), h_patches.size() * 4u, cudaMemcpyHostToDevice, stream);
    if (ce != cudaSuccess) return FDIT_H3_ERR_CUDA;

    /* video_patch_proj FP32 island -> cast BF16 into sc.x[txt_len..S). */
    ce = lt_f32_gemm(dit->lt, sc.patch_f32, dit->d_vpatch_w, sc.vid_f32, sc.lt_ws,
                     all_vid, kHidden, kPatchDim, stream);
    if (ce != cudaSuccess) return FDIT_H3_ERR_CUDA;
    if (legacy) {
        h3_add_bias_f32_to_bf16_kernel<<<div_up_u32(static_cast<size_t>(all_vid) * kHidden, 256u), 256u, 0, stream>>>(
            sc.vid_f32, dit->d_vpatch_b, sc.x + static_cast<size_t>(txt_len) * kHidden, all_vid, kHidden);
    } else {
        h3_add_bias_f32_to_bf16_sol_kernel<<<dim3(div_up_u32(div_up_u32(static_cast<size_t>(kHidden), 4u), 256u),
                                                  static_cast<uint32_t>(all_vid)), 256u, 0, stream>>>(
            sc.vid_f32, dit->d_vpatch_b, sc.x + static_cast<size_t>(txt_len) * kHidden, kHidden);
    }
    ce = cudaGetLastError();
    if (ce != cudaSuccess) return FDIT_H3_ERR_CUDA;

    /* Prime double-buffered streamer if any blocks are streamed. */
    const int32_t res_n = dit->resident_count;
    const auto& lo = dit->blk_layout;
    if (res_n < dit->num_layers) {
        dit->streamer.reset_idle();
        sync_guard.primed = true;
        ce = dit->streamer.prefetch(0, dit->streamed_host[0]->ptr, lo.total_bytes);
        if (ce != cudaSuccess) return FDIT_H3_ERR_CUDA;
    }

    constexpr int32_t kAdaRows = kModalKeep * kAdaExpand * kHidden; /* 64512 */

    /* 5. Execute all 50 single-stream asym_w4a8_int8 DiT blocks! */
    for (int32_t i = 0; i < dit->num_layers; ++i) {
        void* blk_ptr = nullptr;
        int slot_id = -1;
        if (i < res_n) {
            blk_ptr = dit->resident_dev[static_cast<size_t>(i)];
        } else {
            slot_id = (i - res_n) & 1;
            if (i + 1 < dit->num_layers) {
                const int nxt = (i + 1 - res_n) & 1;
                ce = dit->streamer.prefetch(nxt, dit->streamed_host[static_cast<size_t>(i + 1 - res_n)]->ptr,
                                            lo.total_bytes);
                if (ce != cudaSuccess) return FDIT_H3_ERR_CUDA;
            }
            ce = dit->streamer.acquire(slot_id, stream, &blk_ptr);
            if (ce != cudaSuccess) return FDIT_H3_ERR_CUDA;
        }
        const uint8_t* bp = static_cast<const uint8_t*>(blk_ptr);
        auto pf32  = [&](size_t o) { return reinterpret_cast<const float*>(bp + o); };
        auto pf16  = [&](size_t o) { return reinterpret_cast<const __half*>(bp + o); };
        auto pbf16 = [&](size_t o) { return reinterpret_cast<const __nv_bfloat16*>(bp + o); };
        auto praw  = [&](size_t o) { return static_cast<const void*>(bp + o); };

        /* 5a. Curve-basis AdaLN projection (no SiLU!) -> sc.mod [M_u * 2, 6, 5376] */
        if (legacy) {
            h3_adaln_curve_proj_kernel<<<div_up_u32(static_cast<size_t>(M_u) * kAdaRows, 256u), 256u, 0, stream>>>(
                sc.t_emb, pf16(lo.adaln_w), pbf16(lo.adaln_b), sc.mod, M_u, kAdaRows);
        } else {
            h3_adaln_curve_proj_sol_kernel<<<dim3(div_up_u32(static_cast<size_t>(kAdaRows), 256u),
                                                  static_cast<uint32_t>(M_u)), 256u, 0, stream>>>(
                sc.t_emb, pf16(lo.adaln_w), pbf16(lo.adaln_b), sc.mod, kAdaRows);
        }

        /* 5b. MSA: fused affine RMSNorm + AdaLN + FWHT-256 + INT8 -> W4A8 qkv_proj */
        h3_rmsnorm_adaln_convrot_quant_i8_bf16_kernel<<<static_cast<uint32_t>(S), kWarpsHidden * 32u, 0, stream>>>(
            sc.x, pf32(lo.norm1), sc.mod, sc.tok_mod, 0, 1, sc.q_x, sc.s_x, kNormEps);
        ce = fdit_w4a8_gemm_bf16(sc.q_x, praw(lo.qkv.w), praw(lo.qkv.s_rel), pf32(lo.qkv.cb),
                                 sc.s_x, pf32(lo.qkv.s_ch), nullptr, sc.qkv_or_gu,
                                 S, 3 * kInner, kHidden, stream);
        if (ce != cudaSuccess) return FDIT_H3_ERR_CUDA;

        /* 5c. Fused QK-RMSNorm(128) + 3D partial split-half RoPE (rot_dim=96/128) */
        h3_qknorm_rope3d_split_half_qkv_bf16_kernel<<<div_up_u32(static_cast<size_t>(S) * (kHeads * 2), 8u), 256u, 0, stream>>>(
            sc.qkv_or_gu, pf32(lo.q_norm), pf32(lo.k_norm), sc.rope_cs, S, kNormEps);

        /* 5d. Joint full attention (SageAttention-2 INT8 default, or BF16 FA-2) */
        if (use_sage) {
            ce = fdit_sage_attn_qkv_bf16(sc.qkv_or_gu, sc.mid, sc.sage_ws, sc.sage_ws_bytes,
                                         S, kHeads, 0, 0.0f, stream);
        } else {
            ce = fdit_flash_attn_qkv_bf16(sc.qkv_or_gu, sc.mid, S, kHeads, stream);
        }
        if (ce != cudaSuccess) return FDIT_H3_ERR_CUDA;

        /* 5e. out_proj (FWHT-256 -> W4A8) + gated residual */
        ce = fdit_convrot_quant_i8_bf16(sc.mid, sc.q_x, sc.s_x, S, kInner, stream);
        if (ce == cudaSuccess) {
            ce = fdit_w4a8_gemm_bf16(sc.q_x, praw(lo.out.w), praw(lo.out.s_rel), pf32(lo.out.cb),
                                     sc.s_x, pf32(lo.out.s_ch), nullptr, sc.qkv_or_gu,
                                     S, kHidden, kInner, stream);
        }
        if (ce != cudaSuccess) return FDIT_H3_ERR_CUDA;
        if (legacy) {
            h3_mod_gate_add_bf16_kernel<<<div_up_u32(static_cast<size_t>(S) * (kHidden / 8u), 256u), 256u, 0, stream>>>(
                sc.x, sc.qkv_or_gu, sc.mod, sc.tok_mod, 2, S);
        } else {
            /* FD-W32i fusion: chunk-0 rows get gate-add (slot 2) + RMSNorm/AdaLN/FWHT/INT8
             * (slots 3,4) in ONE register-resident kernel; multi-chunk tails get the 2D
             * vectorized gate-add BEFORE fc1 overwrites sc.qkv_or_gu. */
            const int32_t cm0 = std::min(mlp_chk, S);
            h3_mod_gate_add_rmsnorm_adaln_convrot_quant_i8_sol_kernel<<<cm0, 672, 0, stream>>>(
                sc.x, sc.qkv_or_gu, pf32(lo.norm2), sc.mod, sc.tok_mod, 2, 3, 4,
                sc.q_x, sc.s_x, kNormEps);
            if (S > mlp_chk) {
                h3_mod_gate_add_sol_kernel<<<dim3(div_up_u32(static_cast<size_t>(kHidden / 8u), 256u),
                                                  static_cast<uint32_t>(S - mlp_chk)), 256u, 0, stream>>>(
                    sc.x + static_cast<size_t>(mlp_chk) * kHidden,
                    sc.qkv_or_gu + static_cast<size_t>(mlp_chk) * kHidden,
                    sc.mod, sc.tok_mod + mlp_chk, 2, S - mlp_chk);
            }
        }

        /* 5f. Token-chunked SwiGLU MLP (1 shot for S <= 2048, O(1) scratch for >=2K!) */
        for (int32_t off = 0; off < S; off += mlp_chk) {
            const int32_t cm = std::min(mlp_chk, S - off);
            __nv_bfloat16* xs = sc.x + static_cast<size_t>(off) * kHidden;
            const int32_t* tms = sc.tok_mod + off;
            if (legacy || off > 0) {
                /* SoL chunk-0 rows were already quantized by the fused 5e/5f kernel! */
                h3_rmsnorm_adaln_convrot_quant_i8_bf16_kernel<<<static_cast<uint32_t>(cm), kWarpsHidden * 32u, 0, stream>>>(
                    xs, pf32(lo.norm2), sc.mod, tms, 3, 4, sc.q_x, sc.s_x, kNormEps);
            }
            ce = fdit_w4a8_gemm_bf16(sc.q_x, praw(lo.fc1.w), praw(lo.fc1.s_rel), pf32(lo.fc1.cb),
                                     sc.s_x, pf32(lo.fc1.s_ch), nullptr, sc.qkv_or_gu,
                                     cm, 2 * kFfn, kHidden, stream);
            if (ce == cudaSuccess)
                ce = fdit_swiglu_convrot_quant_i8_bf16(sc.qkv_or_gu, sc.q_x, sc.s_x, cm, kFfn, stream);
            if (ce == cudaSuccess) {
                ce = fdit_w4a8_gemm_bf16(sc.q_x, praw(lo.fc2.w), praw(lo.fc2.s_rel), pf32(lo.fc2.cb),
                                         sc.s_x, pf32(lo.fc2.s_ch), nullptr, sc.mid,
                                         cm, kHidden, kFfn, stream);
            }
            if (ce != cudaSuccess) return FDIT_H3_ERR_CUDA;
            if (legacy) {
                h3_mod_gate_add_bf16_kernel<<<div_up_u32(static_cast<size_t>(cm) * (kHidden / 8u), 256u), 256u, 0, stream>>>(
                    xs, sc.mid, sc.mod, tms, 5, cm);
            } else {
                h3_mod_gate_add_sol_kernel<<<dim3(div_up_u32(static_cast<size_t>(kHidden / 8u), 256u),
                                                  static_cast<uint32_t>(cm)), 256u, 0, stream>>>(
                    xs, sc.mid, sc.mod, tms, 5, cm);
            }
        }

        if (slot_id >= 0) {
            ce = dit->streamer.release(slot_id, stream);
            if (ce != cudaSuccess) return FDIT_H3_ERR_CUDA;
        }
    }

    /* 6. FinalLayer (target video tokens are the last n_tgt rows!). */
    const size_t va = static_cast<size_t>(txt_len) + total_ref_tok;
    if (legacy) {
        h3_adaln_curve_proj_kernel<<<div_up_u32(2u * kHidden, 256u), 256u, 0, stream>>>(
            sc.t_emb + static_cast<size_t>(t_idx_main) * kCurveDim,
            dit->d_fada_w, dit->d_fada_b, sc.mod, 1, 2 * kHidden);
    } else {
        h3_adaln_curve_proj_sol_kernel<<<dim3(div_up_u32(static_cast<size_t>(2 * kHidden), 256u), 1u), 256u, 0, stream>>>(
            sc.t_emb + static_cast<size_t>(t_idx_main) * kCurveDim,
            dit->d_fada_w, dit->d_fada_b, sc.mod, 2 * kHidden);
    }
    h3_final_norm_mod_f32_kernel<<<static_cast<uint32_t>(n_tgt), kWarpsHidden * 32u, 0, stream>>>(
        sc.x + va * kHidden, dit->d_fnorm_w, sc.mod, sc.mod + kHidden, sc.vid_f32, kNormEps);

    /* Select PDD head interval [start, stop) matching model.py:360-380. */
    const int32_t n_pdd = dit->pdd_steps;
    const float* w_head = dit->d_vout_w;
    const float* b_head = dit->d_vout_b;
    if (n_pdd > 1) {
        auto nearest_idx = [&](float sv) -> int32_t {
            int32_t best = 0;
            float bd = std::fabs(dit->pdd_sigmas[0] - sv);
            for (int32_t k = 1; k <= n_pdd; ++k) {
                const float d = std::fabs(dit->pdd_sigmas[static_cast<size_t>(k)] - sv);
                if (d < bd) { bd = d; best = k; }
            }
            return best;
        };
        int32_t start = std::min(nearest_idx(sigma), n_pdd - 1);
        int32_t stop  = std::max(nearest_idx(sigma_next), start + 1);
        stop = std::min(stop, n_pdd);
        const int32_t first_k = std::max(start, 1);
        if (first_k < stop) {
            std::memset(hw, 0, sizeof(hw));
            double sum_dt = 0.0;
            for (int32_t k = start; k < stop; ++k) {
                sum_dt += static_cast<double>(dit->pdd_sigmas[static_cast<size_t>(k)] -
                                              dit->pdd_sigmas[static_cast<size_t>(k + 1)]);
            }
            const double inv_dt = (sum_dt > 0.0) ? (1.0 / sum_dt) : (1.0 / static_cast<double>(stop - start));
            for (int32_t k = first_k; k < stop; ++k) {
                const double dt = (sum_dt > 0.0)
                    ? static_cast<double>(dit->pdd_sigmas[static_cast<size_t>(k)] -
                                          dit->pdd_sigmas[static_cast<size_t>(k + 1)])
                    : 1.0;
                hw[k] = static_cast<float>(dt * inv_dt);
            }
            ce = cudaMemcpyAsync(sc.pdd_cw, hw, static_cast<size_t>(n_pdd) * 4u, cudaMemcpyHostToDevice, stream);
            if (ce != cudaSuccess) return FDIT_H3_ERR_CUDA;
            constexpr size_t kWElems = static_cast<size_t>(kPatchDim) * kHidden;
            const bool pdd_vec_ok = ((kWElems & 3u) == 0u) && ((kPatchDim & 3u) == 0u) &&
                ((reinterpret_cast<uintptr_t>(dit->d_vout_w) & 15u) == 0u) &&
                ((reinterpret_cast<uintptr_t>(sc.pdd_w_eff) & 15u) == 0u) &&
                ((reinterpret_cast<uintptr_t>(dit->d_vout_b) & 15u) == 0u) &&
                ((reinterpret_cast<uintptr_t>(sc.pdd_b_eff) & 15u) == 0u);
            if (legacy || !pdd_vec_ok) {
                h3_blend_pdd_f32_kernel<<<div_up_u32(kWElems, 256u), 256u, 0, stream>>>(
                    dit->d_vout_w, sc.pdd_cw, sc.pdd_w_eff, kWElems, first_k, stop);
                h3_blend_pdd_f32_kernel<<<1u, 128u, 0, stream>>>(
                    dit->d_vout_b, sc.pdd_cw, sc.pdd_b_eff, kPatchDim, first_k, stop);
            } else {
                h3_blend_pdd_f32_sol_kernel<<<div_up_u32(kWElems / 4u, 256u), 256u, 0, stream>>>(
                    dit->d_vout_w, sc.pdd_cw, sc.pdd_w_eff, kWElems, first_k, stop);
                h3_blend_pdd_f32_sol_kernel<<<div_up_u32(static_cast<size_t>(kPatchDim) / 4u, 256u), 256u, 0, stream>>>(
                    dit->d_vout_b, sc.pdd_cw, sc.pdd_b_eff, static_cast<size_t>(kPatchDim), first_k, stop);
            }
            w_head = sc.pdd_w_eff;
            b_head = sc.pdd_b_eff;
        }
    }

    /* Strict FP32 video_out projection [n_tgt, 5376] -> [n_tgt, 96] + bias. */
    ce = lt_f32_gemm(dit->lt, sc.vid_f32, w_head, sc.patch_f32, sc.lt_ws, n_tgt, kPatchDim, kHidden, stream);
    if (ce != cudaSuccess) return FDIT_H3_ERR_CUDA;
    if (legacy) {
        h3_add_bias_f32_kernel<<<div_up_u32(static_cast<size_t>(n_tgt) * kPatchDim, 256u), 256u, 0, stream>>>(
            sc.patch_f32, b_head, n_tgt, kPatchDim);
    } else {
        h3_add_bias_f32_sol_kernel<<<dim3(div_up_u32(div_up_u32(static_cast<size_t>(kPatchDim), 4u), 256u),
                                          static_cast<uint32_t>(n_tgt)), 256u, 0, stream>>>(
            sc.patch_f32, b_head, kPatchDim);
    }

    size_t out_rows_elems = 0u, out_rows_bytes = 0u;
    if (!safe_mul_size(static_cast<size_t>(n_tgt), static_cast<size_t>(kPatchDim), out_rows_elems) ||
        !safe_mul_size(out_rows_elems, sizeof(float), out_rows_bytes)) {
        return FDIT_H3_ERR_OOM;
    }
    h_out_rows.resize(out_rows_elems);
    ce = cudaMemcpyAsync(h_out_rows.data(), sc.patch_f32, out_rows_bytes, cudaMemcpyDeviceToHost, stream);
    if (ce == cudaSuccess) {
        ce = cudaStreamSynchronize(stream);
        if (res_n < dit->num_layers) dit->streamer.reset_idle();
        sync_guard.armed = false;
    }
    if (ce != cudaSuccess) return FDIT_H3_ERR_CUDA;

    unpatchify_negate_2d_f32(h_out_rows.data(), orig_h, orig_w, pad_h, pad_w, out_vel_nchw_f32_host);
    dit->stats.last_forward_ms = now_ms() - t0;
    return FDIT_H3_OK;
}

} /* namespace */

extern "C" {

FDIT_API int32_t fdit_minimax_h3_refine_text_f32(
    const char* dit_safetensors_path,
    int32_t residency_mode,
    const float* raw_txt_f32_host,
    int32_t txt_len,
    float* out_refined_f32_host,
    FditMinimaxH3RefinerStats* out_stats,
    cudaStream_t stream)
{
    try {
        if (!dit_safetensors_path || !dit_safetensors_path[0] || !raw_txt_f32_host ||
            !out_refined_f32_host || txt_len <= 0 || txt_len > kMaxTxtLen) {
            return FDIT_H3_ERR_ARG;
        }
        size_t tin_bytes = 0u, tout_bytes = 0u;
        if (!safe_mul_size(static_cast<size_t>(txt_len), static_cast<size_t>(kTextDim) * sizeof(float), tin_bytes) ||
            !safe_mul_size(static_cast<size_t>(txt_len), static_cast<size_t>(kHidden) * sizeof(float), tout_bytes) ||
            ptr_ranges_overlap(raw_txt_f32_host, tin_bytes, out_refined_f32_host, tout_bytes)) {
            return FDIT_H3_ERR_ARG;
        }
        if (residency_mode < FDIT_H3_MODE_AUTO || residency_mode > FDIT_H3_MODE_HYBRID) {
            return FDIT_H3_ERR_ARG;
        }
        const double t0 = now_ms();
        fdit::MappedFile mf;
        if (!mf.open_ro(dit_safetensors_path)) return FDIT_H3_ERR_IO;
        uint64_t db = 0u;
        std::unordered_map<std::string, fdit::StTensorInfo> tm;
        if (!fdit::parse_safetensors_header(mf.data, mf.size, db, tm)) return FDIT_H3_ERR_FORMAT;
        if (!validate_safetensors_map(tm, static_cast<uint64_t>(mf.size) - db)) return FDIT_H3_ERR_FORMAT;

        bool do_stream = (residency_mode == FDIT_H3_MODE_STREAM || residency_mode == FDIT_H3_MODE_HYBRID);
        if (residency_mode == FDIT_H3_MODE_AUTO) {
            size_t free_b = 0u, tot_b = 0u;
            if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess && free_b < (2400ULL << 20)) {
                do_stream = true;
            }
        }

        cublasLtHandle_t lt = nullptr;
        if (cublasLtCreate(&lt) != CUBLAS_STATUS_SUCCESS) return FDIT_H3_ERR_CUDA;
        struct LtGuard { cublasLtHandle_t h; ~LtGuard() { if (h) cublasLtDestroy(h); } } lg{lt};

        RefinerState rs;
        int32_t rc = load_refiner_from_map(mf.data + db, tm, do_stream, rs);
        if (rc != FDIT_H3_OK) return rc;
        const double t1 = now_ms();

        size_t peak = query_used_vram();
        rc = run_refiner_f32(lt, rs, raw_txt_f32_host, txt_len, out_refined_f32_host, &peak, stream);
        const double t2 = now_ms();
        const int32_t nl = rs.num_layers;
        rs.unload();
        if (rc != FDIT_H3_OK) return rc;

        if (out_stats) {
            out_stats->load_ms = t1 - t0;
            out_stats->forward_ms = t2 - t1;
            out_stats->peak_vram_bytes = peak;
            out_stats->num_layers = nl;
            out_stats->streamed = do_stream ? 1 : 0;
        }
        return FDIT_H3_OK;
    } catch (const std::bad_alloc&) {
        return FDIT_H3_ERR_OOM;
    } catch (...) {
        return FDIT_H3_ERR_INTERNAL;
    }
}

FDIT_API void fdit_minimax_h3_dit_default_config(FditMinimaxH3DitConfig* cfg) {
    if (!cfg) return;
    std::memset(cfg, 0, sizeof(*cfg));
    cfg->residency_mode = FDIT_H3_MODE_AUTO;
    cfg->hybrid_resident_blocks = 0;
    cfg->attn_mode = FDIT_H3_ATTN_SAGE_INT8;
    cfg->load_refiner = 0; /* Default DiT-only so all 50L fit 100% resident in 16 GB! */
    cfg->refiner_stream = 0;
    cfg->mlp_chunk_tokens = kDefaultMlpChk;
}

FDIT_API void fdit_minimax_h3_sample_default_params(FditMinimaxH3SampleParams* params) {
    if (!params) return;
    std::memset(params, 0, sizeof(*params));
    params->num_steps = FDIT_H3_DEFAULT_PDD_STEPS;
    params->cfg_scale = 1.0f;
    params->seed = 42ULL;
    params->custom_sigmas = nullptr;
}

FDIT_API int32_t fdit_minimax_h3_dit_create(
    const char* safetensors_path,
    const FditMinimaxH3DitConfig* cfg_in,
    FditMinimaxH3Dit** out_dit)
{
    try {
        if (!safetensors_path || !safetensors_path[0] || !out_dit) return FDIT_H3_ERR_ARG;
        *out_dit = nullptr;

        FditMinimaxH3DitConfig cfg{};
        fdit_minimax_h3_dit_default_config(&cfg);
        if (cfg_in) cfg = *cfg_in;
        if (cfg.residency_mode < FDIT_H3_MODE_AUTO || cfg.residency_mode > FDIT_H3_MODE_HYBRID)
            return FDIT_H3_ERR_ARG;
        if (cfg.attn_mode != FDIT_H3_ATTN_SAGE_INT8 && cfg.attn_mode != FDIT_H3_ATTN_FA2)
            return FDIT_H3_ERR_ARG;

        const double t0 = now_ms();
        fdit::MappedFile mf;
        if (!mf.open_ro(safetensors_path)) return FDIT_H3_ERR_IO;
        uint64_t db = 0u;
        std::unordered_map<std::string, fdit::StTensorInfo> tm;
        if (!fdit::parse_safetensors_header(mf.data, mf.size, db, tm)) return FDIT_H3_ERR_FORMAT;
        if (!validate_safetensors_map(tm, static_cast<uint64_t>(mf.size) - db)) return FDIT_H3_ERR_FORMAT;

        int32_t n_layers = 0;
        while (tm.find("blocks." + std::to_string(n_layers) + ".norm1.weight") != tm.end()) {
            ++n_layers;
            if (n_layers > 256) return FDIT_H3_ERR_FORMAT;
        }
        if (n_layers <= 0) return FDIT_H3_ERR_FORMAT;

        auto it_vo = tm.find("final_layer.video_out.weight");
        if (it_vo == tm.end() || it_vo->second.shape.size() != 2u ||
            it_vo->second.shape[1] != kHidden) {
            return FDIT_H3_ERR_FORMAT;
        }
        const int64_t vo0 = it_vo->second.shape[0];
        if (vo0 <= 0 || (vo0 % static_cast<int64_t>(kPatchDim)) != 0) {
            return FDIT_H3_ERR_FORMAT;
        }
        const int64_t pdd64 = vo0 / static_cast<int64_t>(kPatchDim);
        if (pdd64 < 1 || pdd64 > static_cast<int64_t>(FDIT_H3_MAX_PDD_STEPS)) {
            return FDIT_H3_ERR_FORMAT;
        }
        const int32_t pdd_steps = static_cast<int32_t>(pdd64);

        DitPtr dit(new (std::nothrow) FditMinimaxH3Dit());
        if (!dit) return FDIT_H3_ERR_OOM;
        dit->num_layers = n_layers;
        dit->pdd_steps = pdd_steps;
        dit->attn_mode = cfg.attn_mode;
        dit->mlp_chunk = (cfg.mlp_chunk_tokens <= 0) ? kDefaultMlpChk : cfg.mlp_chunk_tokens;

        int32_t meta_steps = 0;
        std::vector<float> meta_sigmas;
        parse_pdd_metadata(mf.data, mf.size, meta_steps, meta_sigmas);
        if (meta_steps == pdd_steps && meta_sigmas.size() == static_cast<size_t>(pdd_steps + 1)) {
            dit->pdd_sigmas = std::move(meta_sigmas);
        } else if (pdd_steps == 6) {
            dit->pdd_sigmas.assign(kDefaultPddSigmas, kDefaultPddSigmas + 7);
        } else {
            dit->pdd_sigmas.resize(static_cast<size_t>(pdd_steps + 1));
            for (int32_t k = 0; k <= pdd_steps; ++k) {
                dit->pdd_sigmas[static_cast<size_t>(k)] =
                    static_cast<float>(pdd_steps - k) / static_cast<float>(pdd_steps);
            }
        }

        if (cublasLtCreate(&dit->lt) != CUBLAS_STATUS_SUCCESS) {
            fdit_minimax_h3_dit_destroy(dit.release());
            return FDIT_H3_ERR_CUDA;
        }
        if (!compute_dit_block_layout(dit->blk_layout)) {
            fdit_minimax_h3_dit_destroy(dit.release());
            return FDIT_H3_ERR_FORMAT;
        }

        const uint8_t* payload = mf.data + db;
        dit->adaln_t_table.resize(static_cast<size_t>(kCurveGrid) * kCurveDim);
        if (!copy_as_f32(payload, tm, "adaln_t_table", {kCurveGrid, kCurveDim}, dit->adaln_t_table.data()) ||
            !copy_as_f32(payload, tm, "rope.inv_freq", {kInvFreqLen}, dit->inv_freq)) {
            fdit_minimax_h3_dit_destroy(dit.release());
            return FDIT_H3_ERR_FORMAT;
        }

        /* Small persistent arena (video_patch_proj + final_layer). */
        std::vector<uint8_t> sh;
        auto sa = [&](size_t nb, size_t& off) -> bool {
            size_t nxt = 0u;
            if (!safe_align_up(sh.size(), off) || !safe_add_size(off, nb, nxt)) return false;
            sh.resize(nxt, 0u);
            return true;
        };
        const size_t vo_rows = static_cast<size_t>(pdd_steps) * kPatchDim;
        size_t o_vpw, o_vpb, o_fnw, o_faw, o_fab, o_vow, o_vob;
        if (!sa(static_cast<size_t>(kHidden) * kPatchDim * 4u, o_vpw) ||
            !sa(kHidden * 4u, o_vpb) ||
            !sa(kHidden * 4u, o_fnw) ||
            !sa(static_cast<size_t>(2 * kHidden) * kCurveDim * 2u, o_faw) ||
            !sa(static_cast<size_t>(2 * kHidden) * 2u, o_fab) ||
            !sa(vo_rows * kHidden * 4u, o_vow) ||
            !sa(vo_rows * 4u, o_vob)) {
            fdit_minimax_h3_dit_destroy(dit.release());
            return FDIT_H3_ERR_OOM;
        }
        if (!copy_as_f32(payload, tm, "video_patch_proj.weight", {kHidden, kPatchDim}, reinterpret_cast<float*>(sh.data() + o_vpw)) ||
            !copy_as_f32(payload, tm, "video_patch_proj.bias", {kHidden}, reinterpret_cast<float*>(sh.data() + o_vpb)) ||
            !copy_as_f32(payload, tm, "final_layer.norm.weight", {kHidden}, reinterpret_cast<float*>(sh.data() + o_fnw)) ||
            !copy_as_f16_prefix(payload, tm, "final_layer.adaln_proj.linear.weight", {2 * kHidden, kCurveDim},
                                reinterpret_cast<uint16_t*>(sh.data() + o_faw), static_cast<size_t>(2 * kHidden) * kCurveDim) ||
            !copy_as_bf16(payload, tm, "final_layer.adaln_proj.linear.bias", {2 * kHidden},
                          reinterpret_cast<uint16_t*>(sh.data() + o_fab)) ||
            !copy_as_f32(payload, tm, "final_layer.video_out.weight", {static_cast<int64_t>(vo_rows), kHidden},
                         reinterpret_cast<float*>(sh.data() + o_vow)) ||
            !copy_as_f32(payload, tm, "final_layer.video_out.bias", {static_cast<int64_t>(vo_rows)},
                         reinterpret_cast<float*>(sh.data() + o_vob))) {
            fdit_minimax_h3_dit_destroy(dit.release());
            return FDIT_H3_ERR_FORMAT;
        }
        if (!safe_align_up(sh.size(), dit->small_arena_bytes) ||
            cudaMalloc(&dit->small_arena, dit->small_arena_bytes) != cudaSuccess ||
            cudaMemcpy(dit->small_arena, sh.data(), sh.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
            fdit_minimax_h3_dit_destroy(dit.release());
            return FDIT_H3_ERR_OOM;
        }
        uint8_t* sb = static_cast<uint8_t*>(dit->small_arena);
        dit->d_vpatch_w = reinterpret_cast<const float*>(sb + o_vpw);
        dit->d_vpatch_b = reinterpret_cast<const float*>(sb + o_vpb);
        dit->d_fnorm_w  = reinterpret_cast<const float*>(sb + o_fnw);
        dit->d_fada_w   = reinterpret_cast<const __half*>(sb + o_faw);
        dit->d_fada_b   = reinterpret_cast<const __nv_bfloat16*>(sb + o_fab);
        dit->d_vout_w   = reinterpret_cast<const float*>(sb + o_vow);
        dit->d_vout_b   = reinterpret_cast<const float*>(sb + o_vob);

        /* Optional unloadable 2L BF16 token refiner. */
        if (cfg.load_refiner != 0) {
            const int32_t rrc = load_refiner_from_map(payload, tm, cfg.refiner_stream != 0, dit->refiner);
            if (rrc != FDIT_H3_OK) {
                fdit_minimax_h3_dit_destroy(dit.release());
                return rrc;
            }
        }

        /* Choose block residency count across 50 identical W4A8 blocks. */
        const size_t blk_b = dit->blk_layout.total_bytes;
        size_t total_blk_b = 0u;
        if (!safe_mul_size(blk_b, static_cast<size_t>(n_layers), total_blk_b)) {
            return FDIT_H3_ERR_OOM;
        }
        int32_t res_n = n_layers;
        if (cfg.residency_mode == FDIT_H3_MODE_RESIDENT) {
            res_n = n_layers;
        } else if (cfg.residency_mode == FDIT_H3_MODE_STREAM) {
            res_n = 0;
        } else if (cfg.residency_mode == FDIT_H3_MODE_HYBRID) {
            res_n = std::max(0, std::min(n_layers, cfg.hybrid_resident_blocks));
        } else {
            size_t free_b = 0u, tot_b = 0u;
            if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess) {
                const size_t headroom = 1280ULL << 20; /* 1.25 GiB for scratch + desktop headroom */
                size_t two_blk = 0u;
                const bool ok_two = safe_mul_size(blk_b, 2u, two_blk);
                if (free_b >= headroom && (free_b - headroom) >= total_blk_b) {
                    res_n = n_layers;
                } else if (ok_two && blk_b > 0u && free_b > headroom && (free_b - headroom) > two_blk) {
                    const size_t nfit = ((free_b - headroom) - two_blk) / blk_b;
                    res_n = (nfit >= static_cast<size_t>(n_layers)) ? n_layers : static_cast<int32_t>(nfit);
                } else {
                    res_n = 0;
                }
            }
        }
        dit->resident_count = res_n;
        dit->resident_dev.assign(static_cast<size_t>(res_n), nullptr);
        dit->streamed_host.resize(static_cast<size_t>(n_layers - res_n));

        std::vector<uint8_t> staging;
        if (res_n > 0) staging.resize(blk_b);
        size_t res_vram = 0u, pin_bytes = 0u;
        for (int32_t i = 0; i < n_layers; ++i) {
            uint8_t* dst = nullptr;
            if (i < res_n) {
                dst = staging.data();
                std::memset(dst, 0, blk_b);
            } else {
                auto pb = std::unique_ptr<fdit::PinnedHostBlock>(new (std::nothrow) fdit::PinnedHostBlock());
                if (!pb || pb->alloc(blk_b) != cudaSuccess) {
                    fdit_minimax_h3_dit_destroy(dit.release());
                    return FDIT_H3_ERR_OOM;
                }
                dst = static_cast<uint8_t*>(pb->ptr);
                std::memset(dst, 0, blk_b);
                pin_bytes += pb->bytes;
                dit->streamed_host[static_cast<size_t>(i - res_n)] = std::move(pb);
            }
            if (!pack_dit_block(payload, tm, i, dit->blk_layout, dst)) {
                fdit_minimax_h3_dit_destroy(dit.release());
                return FDIT_H3_ERR_FORMAT;
            }
            if (i < res_n) {
                void* dp = nullptr;
                if (cudaMalloc(&dp, blk_b) != cudaSuccess ||
                    cudaMemcpy(dp, dst, blk_b, cudaMemcpyHostToDevice) != cudaSuccess) {
                    if (dp) cudaFree(dp);
                    fdit_minimax_h3_dit_destroy(dit.release());
                    return FDIT_H3_ERR_OOM;
                }
                dit->resident_dev[static_cast<size_t>(i)] = dp;
                res_vram += blk_b;
#ifdef __linux__
                /* Block now lives in GPU resident VRAM: drop its source page-cache pages.
                 * Streamed blocks (i >= res_n) are NEVER evicted here. */
                {
                    const std::string bprefix = "blocks." + std::to_string(i) + ".";
                    for (const auto& kv : tm) {
                        if (kv.first.compare(0, bprefix.size(), bprefix) != 0) continue;
                        /* Per-tensor range only: never span non-contiguous gaps. */
                        fdit_madvise_dontneed_range(mf.data, db + kv.second.begin, db + kv.second.end);
                    }
                }
#endif
            }
        }
#ifdef __linux__
        if (res_n == n_layers) {
            /* Full resident upload finished (streaming == false): drop all page-cache pages. */
            (void)::madvise(const_cast<void*>(static_cast<const void*>(mf.data)), mf.size, MADV_DONTNEED);
        }
#endif

        size_t st_vram = 0u;
        if (res_n < n_layers) {
            if (dit->streamer.init(blk_b) != cudaSuccess) {
                fdit_minimax_h3_dit_destroy(dit.release());
                return FDIT_H3_ERR_OOM;
            }
            st_vram = 2u * dit->streamer.slot_bytes();
        }

        dit->stats.load_ms = now_ms() - t0;
        dit->stats.weights_vram_bytes = dit->small_arena_bytes + res_vram;
        dit->stats.refiner_vram_bytes = dit->refiner.vram_bytes;
        dit->stats.streamer_vram_bytes = st_vram;
        dit->stats.pinned_host_bytes = pin_bytes;
        dit->stats.hidden_size = kHidden;
        dit->stats.num_layers = n_layers;
        dit->stats.num_heads = kHeads;
        dit->stats.head_dim = kHeadDim;
        dit->stats.ffn_hidden = kFfn;
        dit->stats.pdd_steps = pdd_steps;
        dit->stats.resident_blocks = res_n;
        dit->stats.streamed_blocks = n_layers - res_n;
        dit->stats.refiner_loaded = dit->refiner.loaded ? 1 : 0;
        for (int32_t k = 0; k <= pdd_steps; ++k) {
            dit->stats.pdd_sigmas[k] = dit->pdd_sigmas[static_cast<size_t>(k)];
        }
        *out_dit = dit.release();
        return FDIT_H3_OK;
    } catch (const std::bad_alloc&) {
        return FDIT_H3_ERR_OOM;
    } catch (...) {
        return FDIT_H3_ERR_INTERNAL;
    }
}

FDIT_API int32_t fdit_minimax_h3_dit_refine_text_f32(
    FditMinimaxH3Dit* dit,
    const float* raw_txt_f32_host,
    int32_t txt_len,
    float* out_refined_f32_host,
    cudaStream_t stream)
{
    try {
        if (!dit) return FDIT_H3_ERR_ARG;
        return run_refiner_f32(dit->lt, dit->refiner, raw_txt_f32_host, txt_len,
                               out_refined_f32_host, nullptr, stream);
    } catch (const std::bad_alloc&) {
        return FDIT_H3_ERR_OOM;
    } catch (...) {
        return FDIT_H3_ERR_INTERNAL;
    }
}

FDIT_API void fdit_minimax_h3_dit_unload_refiner(FditMinimaxH3Dit* dit) {
    if (!dit) return;
    dit->refiner.unload();
    dit->stats.refiner_vram_bytes = 0u;
    dit->stats.refiner_loaded = 0;
}

FDIT_API void fdit_minimax_h3_dit_set_attn_mode(FditMinimaxH3Dit* dit, int32_t attn_mode) {
    if (!dit) return;
    if (attn_mode == FDIT_H3_ATTN_SAGE_INT8 || attn_mode == FDIT_H3_ATTN_FA2) {
        dit->attn_mode = attn_mode;
    }
}

FDIT_API int32_t fdit_minimax_h3_dit_get_pdd_sigmas(
    const FditMinimaxH3Dit* dit,
    int32_t num_steps,
    float* out_sigmas)
{
    if (!dit || !out_sigmas || num_steps < 1 || num_steps > FDIT_H3_MAX_PDD_STEPS) return FDIT_H3_ERR_ARG;
    build_pdd_schedule(dit->pdd_sigmas, num_steps, out_sigmas);
    return FDIT_H3_OK;
}

FDIT_API int32_t fdit_minimax_h3_dit_forward_f32(
    FditMinimaxH3Dit* dit,
    const float* x_nchw_f32_host,
    int32_t lat_h,
    int32_t lat_w,
    float sigma,
    float sigma_next,
    const float* txt_f32_host,
    int32_t txt_len,
    int32_t txt_dim,
    const uint8_t* optional_txt_tags,
    const FditMinimaxH3RefImage* optional_refs,
    int32_t num_refs,
    float* out_vel_nchw_f32_host,
    cudaStream_t stream)
{
    try {
        if (!dit || !x_nchw_f32_host || !txt_f32_host || !out_vel_nchw_f32_host ||
            lat_h <= 0 || lat_w <= 0 || lat_h > kMaxLatDim || lat_w > kMaxLatDim ||
            txt_len <= 0 || txt_len > kMaxTxtLen ||
            (txt_dim != kTextDim && txt_dim != kHidden)) {
            return FDIT_H3_ERR_ARG;
        }
        size_t x_hw = 0u, x_elems = 0u, x_bytes = 0u, txt_elems = 0u, txt_bytes = 0u;
        if (!safe_mul_size(static_cast<size_t>(lat_h), static_cast<size_t>(lat_w), x_hw) ||
            !safe_mul_size(x_hw, static_cast<size_t>(kLatCh), x_elems) ||
            !safe_mul_size(x_elems, sizeof(float), x_bytes) ||
            !safe_mul_size(static_cast<size_t>(txt_len), static_cast<size_t>(txt_dim), txt_elems) ||
            !safe_mul_size(txt_elems, sizeof(float), txt_bytes) ||
            ptr_ranges_overlap(out_vel_nchw_f32_host, x_bytes, x_nchw_f32_host, x_bytes) ||
            ptr_ranges_overlap(out_vel_nchw_f32_host, x_bytes, txt_f32_host, txt_bytes) ||
            ptr_ranges_overlap(out_vel_nchw_f32_host, x_bytes, optional_txt_tags, static_cast<size_t>(txt_len)) ||
            !validate_refs_and_overlap(optional_refs, num_refs, out_vel_nchw_f32_host, x_bytes, nullptr)) {
            return FDIT_H3_ERR_ARG;
        }
        std::vector<float> refined_tmp;
        const float* refined_ptr = txt_f32_host;
        if (txt_dim == kTextDim) {
            if (!dit->refiner.loaded) return FDIT_H3_ERR_ARG;
            size_t ref_elems = 0u;
            if (!safe_mul_size(static_cast<size_t>(txt_len), static_cast<size_t>(kHidden), ref_elems)) {
                return FDIT_H3_ERR_ARG;
            }
            refined_tmp.resize(ref_elems);
            const int32_t rrc = run_refiner_f32(dit->lt, dit->refiner, txt_f32_host, txt_len,
                                                refined_tmp.data(), nullptr, stream);
            if (rrc != FDIT_H3_OK) return rrc;
            refined_ptr = refined_tmp.data();
        }
        DitScratch sc;
        return forward_with_scratch(dit, sc, x_nchw_f32_host, lat_h, lat_w, sigma, sigma_next,
                                    refined_ptr, txt_len, optional_txt_tags,
                                    optional_refs, num_refs, out_vel_nchw_f32_host, stream);
    } catch (const std::bad_alloc&) {
        return FDIT_H3_ERR_OOM;
    } catch (...) {
        return FDIT_H3_ERR_INTERNAL;
    }
}

FDIT_API int32_t fdit_minimax_h3_dit_sample_pdd_f32(
    FditMinimaxH3Dit* dit,
    const float* init_noise_nchw_f32_host,
    int32_t lat_h,
    int32_t lat_w,
    const float* pos_txt_f32_host,
    int32_t pos_txt_len,
    int32_t txt_dim,
    const uint8_t* optional_pos_tags,
    const float* optional_neg_txt_f32_host,
    int32_t neg_txt_len,
    const uint8_t* optional_neg_tags,
    const FditMinimaxH3RefImage* optional_refs,
    int32_t num_refs,
    const FditMinimaxH3SampleParams* params_in,
    float* out_lat_nchw_f32_host,
    FditMinimaxH3SampleStats* out_stats,
    cudaStream_t stream)
{
    try {
        if (!dit || !pos_txt_f32_host || !out_lat_nchw_f32_host ||
            lat_h <= 0 || lat_w <= 0 || lat_h > kMaxLatDim || lat_w > kMaxLatDim ||
            pos_txt_len <= 0 || pos_txt_len > kMaxTxtLen ||
            (txt_dim != kTextDim && txt_dim != kHidden)) {
            return FDIT_H3_ERR_ARG;
        }
        FditMinimaxH3SampleParams p{};
        fdit_minimax_h3_sample_default_params(&p);
        if (params_in) p = *params_in;
        const int32_t steps = (p.num_steps <= 0) ? dit->pdd_steps : p.num_steps;
        if (steps < 1 || steps > FDIT_H3_MAX_PDD_STEPS) return FDIT_H3_ERR_ARG;
        if (!std::isfinite(p.cfg_scale)) return FDIT_H3_ERR_ARG;
        const float cfg_s = (p.cfg_scale <= 0.0f) ? 1.0f : p.cfg_scale;
        if (!std::isfinite(cfg_s) || cfg_s > 100.0f) return FDIT_H3_ERR_ARG;
        const bool do_cfg = (std::fabs(cfg_s - 1.0f) > 1e-6f);
        if (do_cfg && (!optional_neg_txt_f32_host || neg_txt_len <= 0 || neg_txt_len > kMaxTxtLen)) {
            return FDIT_H3_ERR_ARG;
        }

        size_t hw = 0u, n_lat = 0u, lat_bytes = 0u, pos_elems = 0u, pos_bytes = 0u;
        if (!safe_mul_size(static_cast<size_t>(lat_h), static_cast<size_t>(lat_w), hw) ||
            !safe_mul_size(hw, static_cast<size_t>(kLatCh), n_lat) ||
            !safe_mul_size(n_lat, sizeof(float), lat_bytes) ||
            !safe_mul_size(static_cast<size_t>(pos_txt_len), static_cast<size_t>(txt_dim), pos_elems) ||
            !safe_mul_size(pos_elems, sizeof(float), pos_bytes) ||
            ptr_ranges_overlap(out_lat_nchw_f32_host, lat_bytes, init_noise_nchw_f32_host, lat_bytes) ||
            ptr_ranges_overlap(out_lat_nchw_f32_host, lat_bytes, pos_txt_f32_host, pos_bytes) ||
            ptr_ranges_overlap(out_lat_nchw_f32_host, lat_bytes, optional_pos_tags, static_cast<size_t>(pos_txt_len)) ||
            ptr_ranges_overlap(out_lat_nchw_f32_host, lat_bytes, p.custom_sigmas,
                               static_cast<size_t>(steps + 1) * sizeof(float)) ||
            !validate_refs_and_overlap(optional_refs, num_refs, out_lat_nchw_f32_host, lat_bytes, nullptr)) {
            return FDIT_H3_ERR_ARG;
        }
        if (do_cfg) {
            size_t neg_elems = 0u, neg_bytes = 0u;
            if (!safe_mul_size(static_cast<size_t>(neg_txt_len), static_cast<size_t>(txt_dim), neg_elems) ||
                !safe_mul_size(neg_elems, sizeof(float), neg_bytes) ||
                ptr_ranges_overlap(out_lat_nchw_f32_host, lat_bytes, optional_neg_txt_f32_host, neg_bytes) ||
                ptr_ranges_overlap(out_lat_nchw_f32_host, lat_bytes, optional_neg_tags, static_cast<size_t>(neg_txt_len))) {
                return FDIT_H3_ERR_ARG;
            }
        }

        float sigmas[FDIT_H3_MAX_PDD_STEPS + 1] = {};
        if (p.custom_sigmas) {
            for (int32_t k = 0; k <= steps; ++k) {
                const float sv = p.custom_sigmas[k];
                if (!std::isfinite(sv) || sv < 0.0f || sv > 1.0f) return FDIT_H3_ERR_ARG;
                if (k > 0 && sv > sigmas[k - 1]) return FDIT_H3_ERR_ARG;
                sigmas[k] = sv;
            }
        } else {
            build_pdd_schedule(dit->pdd_sigmas, steps, sigmas);
        }

        const double t0 = now_ms();
        std::vector<float> pos_ref, neg_ref;
        const float* pos_ptr = pos_txt_f32_host;
        const float* neg_ptr = optional_neg_txt_f32_host;
        if (txt_dim == kTextDim) {
            if (!dit->refiner.loaded) return FDIT_H3_ERR_ARG;
            size_t pr_elems = 0u;
            if (!safe_mul_size(static_cast<size_t>(pos_txt_len), static_cast<size_t>(kHidden), pr_elems)) {
                return FDIT_H3_ERR_ARG;
            }
            pos_ref.resize(pr_elems);
            int32_t rrc = run_refiner_f32(dit->lt, dit->refiner, pos_txt_f32_host, pos_txt_len,
                                          pos_ref.data(), nullptr, stream);
            if (rrc != FDIT_H3_OK) return rrc;
            pos_ptr = pos_ref.data();
            if (do_cfg) {
                size_t nr_elems = 0u;
                if (!safe_mul_size(static_cast<size_t>(neg_txt_len), static_cast<size_t>(kHidden), nr_elems)) {
                    return FDIT_H3_ERR_ARG;
                }
                neg_ref.resize(nr_elems);
                rrc = run_refiner_f32(dit->lt, dit->refiner, optional_neg_txt_f32_host, neg_txt_len,
                                      neg_ref.data(), nullptr, stream);
                if (rrc != FDIT_H3_OK) return rrc;
                neg_ptr = neg_ref.data();
            }
        }

        std::vector<float> x(n_lat), vel_c(n_lat), vel_u;
        if (do_cfg) vel_u.resize(n_lat);
        if (init_noise_nchw_f32_host) {
            for (size_t i = 0u; i < n_lat; ++i) {
                const float v = init_noise_nchw_f32_host[i];
                x[i] = std::isfinite(v) ? v : 0.0f;
            }
        } else {
            fill_randn_f32(x.data(), n_lat, p.seed);
        }

        FditMinimaxH3SampleStats ss{};
        ss.steps_run = steps;
        for (int32_t k = 0; k <= steps; ++k) ss.sigmas_used[k] = sigmas[k];

        DitScratch sc;
        for (int32_t s = 0; s < steps; ++s) {
            const float s_cur = sigmas[s];
            const float s_nxt = sigmas[s + 1];
            const double ts0 = now_ms();
            if (s_cur == s_nxt) {
                ss.step_ms[s] = 0.0;
                continue;
            }
            int32_t rc = forward_with_scratch(dit, sc, x.data(), lat_h, lat_w, s_cur, s_nxt,
                                              pos_ptr, pos_txt_len, optional_pos_tags,
                                              optional_refs, num_refs, vel_c.data(), stream);
            if (rc != FDIT_H3_OK) return rc;
            ss.peak_vram_bytes = std::max(ss.peak_vram_bytes, query_used_vram());

            const float dt = s_nxt - s_cur; /* negative (1.0 -> 0.0) */
            if (do_cfg) {
                rc = forward_with_scratch(dit, sc, x.data(), lat_h, lat_w, s_cur, s_nxt,
                                          neg_ptr, neg_txt_len, optional_neg_tags,
                                          optional_refs, num_refs, vel_u.data(), stream);
                if (rc != FDIT_H3_OK) return rc;
                ss.peak_vram_bytes = std::max(ss.peak_vram_bytes, query_used_vram());
                for (size_t i = 0u; i < n_lat; ++i) {
                    const float v = vel_u[i] + cfg_s * (vel_c[i] - vel_u[i]);
                    x[i] += dt * v;
                }
            } else {
                for (size_t i = 0u; i < n_lat; ++i) x[i] += dt * vel_c[i];
            }
            ss.step_ms[s] = now_ms() - ts0;
        }
        std::memcpy(out_lat_nchw_f32_host, x.data(), n_lat * sizeof(float));
        ss.total_ms = now_ms() - t0;
        if (out_stats) *out_stats = ss;
        return FDIT_H3_OK;
    } catch (const std::bad_alloc&) {
        return FDIT_H3_ERR_OOM;
    } catch (...) {
        return FDIT_H3_ERR_INTERNAL;
    }
}

FDIT_API int32_t fdit_minimax_h3_dit_get_stats(
    const FditMinimaxH3Dit* dit,
    FditMinimaxH3DitStats* out_stats)
{
    if (!dit || !out_stats) return FDIT_H3_ERR_ARG;
    *out_stats = dit->stats;
    return FDIT_H3_OK;
}

FDIT_API void fdit_minimax_h3_dit_destroy(FditMinimaxH3Dit* dit) {
    if (!dit) return;
    dit->streamer.destroy();
    dit->streamed_host.clear();
    for (void* p : dit->resident_dev) {
        if (p) cudaFree(p);
    }
    dit->resident_dev.clear();
    dit->refiner.unload();
    if (dit->small_arena) { cudaFree(dit->small_arena); dit->small_arena = nullptr; }
    if (dit->lt) { cublasLtDestroy(dit->lt); dit->lt = nullptr; }
    delete dit;
}

FDIT_API int32_t fdit_minimax_h3_generate_rgb8(
    const char* dit_safetensors_path,
    const char* vae_safetensors_path,
    const float* txt_f32_host,
    int32_t txt_len,
    int32_t txt_dim,
    const uint8_t* optional_txt_tags,
    const float* optional_init_noise_f32_host,
    int32_t width,
    int32_t height,
    const FditMinimaxH3SampleParams* params_in,
    int32_t residency_mode,
    int32_t hybrid_resident_blocks,
    int32_t attn_mode,
    uint8_t* out_rgb8_hwc_host,
    FditMinimaxH3E2EStats* out_stats,
    cudaStream_t stream)
{
    try {
        if (!dit_safetensors_path || !dit_safetensors_path[0] ||
            !vae_safetensors_path || !vae_safetensors_path[0] ||
            !txt_f32_host || !out_rgb8_hwc_host ||
            txt_len <= 0 || txt_len > kMaxTxtLen ||
            width <= 0 || height <= 0 || width > kMaxImgDim || height > kMaxImgDim ||
            (width % FDIT_H3_VAE_RATIO) != 0 || (height % FDIT_H3_VAE_RATIO) != 0) {
            return FDIT_H3_ERR_ARG;
        }
        if (txt_dim != kTextDim && txt_dim != kHidden) return FDIT_H3_ERR_ARG;
        if (residency_mode < FDIT_H3_MODE_AUTO || residency_mode > FDIT_H3_MODE_HYBRID) {
            return FDIT_H3_ERR_ARG;
        }
        if (attn_mode != FDIT_H3_ATTN_SAGE_INT8 && attn_mode != FDIT_H3_ATTN_FA2) {
            return FDIT_H3_ERR_ARG;
        }
        if (params_in) {
            if (!std::isfinite(params_in->cfg_scale) || params_in->num_steps > FDIT_H3_MAX_PDD_STEPS) {
                return FDIT_H3_ERR_ARG;
            }
        }

        const int32_t lat_h = height / FDIT_H3_VAE_RATIO;
        const int32_t lat_w = width / FDIT_H3_VAE_RATIO;
        size_t img_hw = 0u, out_rgb_bytes = 0u, txt_elems = 0u, txt_bytes = 0u;
        size_t lat_hw = 0u, lat_elems = 0u, lat_bytes = 0u;
        if (!safe_mul_size(static_cast<size_t>(width), static_cast<size_t>(height), img_hw) ||
            !safe_mul_size(img_hw, 3u, out_rgb_bytes) ||
            !safe_mul_size(static_cast<size_t>(txt_len), static_cast<size_t>(txt_dim), txt_elems) ||
            !safe_mul_size(txt_elems, sizeof(float), txt_bytes) ||
            !safe_mul_size(static_cast<size_t>(lat_h), static_cast<size_t>(lat_w), lat_hw) ||
            !safe_mul_size(lat_hw, static_cast<size_t>(kLatCh), lat_elems) ||
            !safe_mul_size(lat_elems, sizeof(float), lat_bytes) ||
            ptr_ranges_overlap(out_rgb8_hwc_host, out_rgb_bytes, txt_f32_host, txt_bytes) ||
            ptr_ranges_overlap(out_rgb8_hwc_host, out_rgb_bytes, optional_txt_tags, static_cast<size_t>(txt_len)) ||
            ptr_ranges_overlap(out_rgb8_hwc_host, out_rgb_bytes, optional_init_noise_f32_host, lat_bytes)) {
            return FDIT_H3_ERR_ARG;
        }
        if (params_in && params_in->custom_sigmas) {
            const size_t min_sigs = (params_in->num_steps > 0)
                                        ? (static_cast<size_t>(params_in->num_steps) + 1u)
                                        : 2u;
            if (ptr_ranges_overlap(out_rgb8_hwc_host, out_rgb_bytes,
                                   params_in->custom_sigmas, min_sigs * sizeof(float))) {
                return FDIT_H3_ERR_ARG;
            }
        }

        const double t_all = now_ms();
        FditMinimaxH3E2EStats es{};
        es.out_width = width;
        es.out_height = height;

        /* Stage 1: One-shot 2L BF16 Token Refiner -> immediately unload (reclaims 1.44 GiB!). */
        std::vector<float> refined;
        const float* txt_ptr = txt_f32_host;
        if (txt_dim == kTextDim) {
            size_t ref_elems = 0u;
            if (!safe_mul_size(static_cast<size_t>(txt_len), static_cast<size_t>(kHidden), ref_elems)) {
                return FDIT_H3_ERR_ARG;
            }
            refined.resize(ref_elems);
            FditMinimaxH3RefinerStats rs{};
            const int32_t rc = fdit_minimax_h3_refine_text_f32(
                dit_safetensors_path, residency_mode, txt_f32_host, txt_len,
                refined.data(), &rs, stream);
            if (rc != FDIT_H3_OK) return rc;
            es.refiner_load_ms = rs.load_ms;
            es.refiner_ms = rs.forward_ms;
            es.peak_vram_refiner_bytes = rs.peak_vram_bytes;
            txt_ptr = refined.data();
        }

        /* Stage 2: 50L asym_w4a8_int8 DiT distilled PDD sampling -> immediately unload! */
        std::vector<float> lat(lat_elems);
        {
            FditMinimaxH3DitConfig dcfg{};
            fdit_minimax_h3_dit_default_config(&dcfg);
            dcfg.residency_mode = residency_mode;
            dcfg.hybrid_resident_blocks = hybrid_resident_blocks;
            dcfg.attn_mode = attn_mode;
            dcfg.load_refiner = 0;

            FditMinimaxH3Dit* raw_dit = nullptr;
            int32_t rc = fdit_minimax_h3_dit_create(dit_safetensors_path, &dcfg, &raw_dit);
            if (rc != FDIT_H3_OK) return rc;
            DitPtr dit(raw_dit);
            FditMinimaxH3DitStats ds{};
            fdit_minimax_h3_dit_get_stats(dit.get(), &ds);
            if (params_in && params_in->custom_sigmas) {
                const int32_t eff_steps = (params_in->num_steps <= 0) ? ds.pdd_steps : params_in->num_steps;
                if (eff_steps < 1 || eff_steps > FDIT_H3_MAX_PDD_STEPS ||
                    ptr_ranges_overlap(out_rgb8_hwc_host, out_rgb_bytes,
                                       params_in->custom_sigmas,
                                       static_cast<size_t>(eff_steps + 1) * sizeof(float))) {
                    return FDIT_H3_ERR_ARG;
                }
            }
            es.dit_load_ms = ds.load_ms;
            es.resident_blocks = ds.resident_blocks;
            es.streamed_blocks = ds.streamed_blocks;

            FditMinimaxH3SampleStats ss{};
            rc = fdit_minimax_h3_dit_sample_pdd_f32(
                dit.get(), optional_init_noise_f32_host, lat_h, lat_w,
                txt_ptr, txt_len, kHidden, optional_txt_tags,
                nullptr, 0, nullptr, nullptr, 0,
                params_in, lat.data(), &ss, stream);
            dit.reset();
            if (rc != FDIT_H3_OK) return rc;
            es.dit_sample_ms = ss.total_ms;
            es.steps_run = ss.steps_run;
            es.peak_vram_dit_bytes = ss.peak_vram_bytes;
        }

        /* Stage 3: 24L 2D ViT VAE tiled decode -> immediately unload! */
        {
            FditMinimaxH3VaeConfig vcfg{};
            fdit_minimax_h3_vae_default_config(&vcfg);
            vcfg.residency_mode = (residency_mode == FDIT_H3_MODE_STREAM) ? FDIT_H3_MODE_STREAM : FDIT_H3_MODE_AUTO;
            FditMinimaxH3Vae* raw_vae = nullptr;
            int32_t rc = fdit_minimax_h3_vae_create(vae_safetensors_path, &vcfg, &raw_vae);
            if (rc != FDIT_H3_OK) return rc;
            VaePtr vae(raw_vae);
            rc = fdit_minimax_h3_vae_decode_f32(vae.get(), lat.data(), lat_h, lat_w, 0,
                                                nullptr, out_rgb8_hwc_host, stream);
            FditMinimaxH3VaeStats vs{};
            fdit_minimax_h3_vae_get_stats(vae.get(), &vs);
            vae.reset();
            if (rc != FDIT_H3_OK) return rc;
            es.vae_load_ms = vs.load_ms;
            es.vae_decode_ms = vs.last_decode_ms;
            es.peak_vram_vae_bytes = vs.weights_vram_bytes + vs.streamer_vram_bytes + vs.peak_scratch_vram_bytes;
        }

        es.peak_vram_overall_bytes = std::max(es.peak_vram_refiner_bytes,
                                              std::max(es.peak_vram_dit_bytes, es.peak_vram_vae_bytes));
        es.total_ms = now_ms() - t_all;
        if (out_stats) *out_stats = es;
        return FDIT_H3_OK;
    } catch (const std::bad_alloc&) {
        return FDIT_H3_ERR_OOM;
    } catch (...) {
        return FDIT_H3_ERR_INTERNAL;
    }
}

} /* extern "C" */
