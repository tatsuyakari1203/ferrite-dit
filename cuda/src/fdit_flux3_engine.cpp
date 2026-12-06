/*
 * Ferrite-DiT Phase B — Standalone Zero-Python / Zero-PyTorch 43-Block FLUX.3 Engine.
 *
 * Portable across Windows (MSVC / clang-cl, CreateFileMappingW) and Linux (GCC / Clang, mmap).
 * Loads an INT8 ConvRot FLUX.3 .safetensors file directly into CUDA VRAM, pre-allocates a
 * single reusable ScratchArena, and shares the AdaLN + Regular-FWHT-256 + Rowwise-INT8
 * quantization pass across BOTH qkv and mlp_in per block (halving quant traffic vs ComfyUI!).
 */
#include "ferrite_dit_api.h"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <chrono>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
  #define WIN32_LEAN_AND_MEAN
  #include <windows.h>
#else
  #include <fcntl.h>
  #include <sys/mman.h>
  #include <sys/stat.h>
  #include <unistd.h>
#endif

namespace {

/* ---- Portable Read-Only File Mapping (Win32 + POSIX) ---- */
struct MappedFile {
    const uint8_t* data = nullptr;
    size_t size = 0;
#ifdef _WIN32
    HANDLE hfile = INVALID_HANDLE_VALUE;
    HANDLE hmap  = nullptr;
#else
    int fd = -1;
#endif

    bool open_ro(const char* path) {
        close_file();
        if (!path || !path[0]) return false;
#ifdef _WIN32
        int wlen = MultiByteToWideChar(CP_UTF8, 0, path, -1, nullptr, 0);
        if (wlen <= 0) return false;
        std::vector<wchar_t> wpath(static_cast<size_t>(wlen));
        MultiByteToWideChar(CP_UTF8, 0, path, -1, wpath.data(), wlen);
        hfile = CreateFileW(wpath.data(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (hfile == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER li{};
        if (!GetFileSizeEx(hfile, &li) || li.QuadPart <= 0) { close_file(); return false; }
        size = static_cast<size_t>(li.QuadPart);
        hmap = CreateFileMappingW(hfile, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!hmap) { close_file(); return false; }
        data = static_cast<const uint8_t*>(MapViewOfFile(hmap, FILE_MAP_READ, 0, 0, 0));
        if (!data) { close_file(); return false; }
        return true;
#else
        fd = ::open(path, O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size <= 0) { close_file(); return false; }
        size = static_cast<size_t>(st.st_size);
        void* p = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) { close_file(); return false; }
        data = static_cast<const uint8_t*>(p);
        return true;
#endif
    }

    void close_file() {
#ifdef _WIN32
        if (data) { UnmapViewOfFile(data); data = nullptr; }
        if (hmap) { CloseHandle(hmap); hmap = nullptr; }
        if (hfile != INVALID_HANDLE_VALUE) { CloseHandle(hfile); hfile = INVALID_HANDLE_VALUE; }
#else
        if (data) { ::munmap(const_cast<uint8_t*>(data), size); data = nullptr; }
        if (fd >= 0) { ::close(fd); fd = -1; }
#endif
        size = 0;
    }

    ~MappedFile() { close_file(); }
};

/* ---- Minimal Zero-Dependency Safetensors JSON Header Parser ---- */
struct StTensorInfo {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t begin = 0;
    uint64_t end = 0;
};

struct JsonCursor {
    const char* s;
    size_t len;
    size_t pos = 0;

    void skip_ws() {
        while (pos < len && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) ++pos;
    }
    bool consume(char ch) {
        skip_ws();
        if (pos < len && s[pos] == ch) { ++pos; return true; }
        return false;
    }
    bool parse_string(std::string& out) {
        skip_ws();
        if (pos >= len || s[pos] != '"') return false;
        ++pos;
        out.clear();
        while (pos < len) {
            char c = s[pos++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos >= len) return false;
                char e = s[pos++];
                if (e == '"' || e == '\\' || e == '/') out.push_back(e);
                else if (e == 'n') out.push_back('\n');
                else if (e == 't') out.push_back('\t');
                else if (e == 'r') out.push_back('\r');
                else if (e == 'u' && pos + 4 <= len) { pos += 4; out.push_back('?'); }
                else out.push_back(e);
            } else {
                out.push_back(c);
            }
        }
        return false;
    }
    bool parse_u64(uint64_t& out) {
        skip_ws();
        if (pos >= len || !isdigit(static_cast<unsigned char>(s[pos]))) return false;
        uint64_t v = 0;
        while (pos < len && isdigit(static_cast<unsigned char>(s[pos]))) {
            uint64_t d = static_cast<uint64_t>(s[pos++] - '0');
            if (v > (UINT64_MAX - d) / 10ULL) return false;
            v = v * 10ULL + d;
        }
        out = v;
        return true;
    }
    bool skip_value() {
        skip_ws();
        if (pos >= len) return false;
        char c = s[pos];
        if (c == '"') { std::string tmp; return parse_string(tmp); }
        if (c == '{') {
            ++pos;
            if (consume('}')) return true;
            while (true) {
                std::string k;
                if (!parse_string(k) || !consume(':') || !skip_value()) return false;
                if (consume('}')) return true;
                if (!consume(',')) return false;
            }
        }
        if (c == '[') {
            ++pos;
            if (consume(']')) return true;
            while (true) {
                if (!skip_value()) return false;
                if (consume(']')) return true;
                if (!consume(',')) return false;
            }
        }
        while (pos < len && s[pos] != ',' && s[pos] != '}' && s[pos] != ']' && !isspace(static_cast<unsigned char>(s[pos]))) ++pos;
        return true;
    }
};

static bool parse_safetensors_header(
    const uint8_t* data, size_t file_size,
    uint64_t& data_base_off,
    std::unordered_map<std::string, StTensorInfo>& out_map)
{
    if (file_size < 8) return false;
    uint64_t hdr_len = 0;
    memcpy(&hdr_len, data, 8);
    if (hdr_len == 0 || hdr_len > (128ULL << 20) || hdr_len > file_size - 8) return false;
    data_base_off = 8 + hdr_len;

    JsonCursor cur{reinterpret_cast<const char*>(data + 8), static_cast<size_t>(hdr_len), 0};
    if (!cur.consume('{')) return false;
    if (cur.consume('}')) return true;
    while (true) {
        std::string name;
        if (!cur.parse_string(name) || !cur.consume(':')) return false;
        if (name == "__metadata__") {
            if (!cur.skip_value()) return false;
        } else {
            if (!cur.consume('{')) return false;
            StTensorInfo info;
            while (!cur.consume('}')) {
                std::string fk;
                if (!cur.parse_string(fk) || !cur.consume(':')) return false;
                if (fk == "dtype") {
                    if (!cur.parse_string(info.dtype)) return false;
                } else if (fk == "shape") {
                    if (!cur.consume('[')) return false;
                    if (!cur.consume(']')) {
                        while (true) {
                            uint64_t d = 0;
                            if (!cur.parse_u64(d)) return false;
                            info.shape.push_back(static_cast<int64_t>(d));
                            if (cur.consume(']')) break;
                            if (!cur.consume(',')) return false;
                        }
                    }
                } else if (fk == "data_offsets") {
                    if (!cur.consume('[') || !cur.parse_u64(info.begin) || !cur.consume(',') ||
                        !cur.parse_u64(info.end) || !cur.consume(']')) return false;
                } else {
                    if (!cur.skip_value()) return false;
                }
                (void)cur.consume(',');
            }
            if (info.end < info.begin || data_base_off + info.end > file_size) return false;
            out_map.emplace(std::move(name), std::move(info));
        }
        if (cur.consume('}')) break;
        if (!cur.consume(',')) return false;
    }
    return true;
}

/* ---- Device Weight Structs ---- */
struct I8Linear {
    int8_t* w = nullptr;
    float* scale = nullptr;
    int32_t out_f = 0;
    int32_t in_f = 0;
};

struct Bf16Linear {
    void* w = nullptr;
    int32_t out_f = 0;
    int32_t in_f = 0;
};

struct Flux3BlockW {
    I8Linear qkv;
    I8Linear mlp_in;
    I8Linear attn_out;
    I8Linear mlp_out;
    void* q_norm_scale = nullptr; /* BF16 [128] */
    void* k_norm_scale = nullptr; /* BF16 [128] */
};

static void build_timestep_emb_bf16(float t, __nv_bfloat16 out[256]) {
    const float ts = t * 1000.0f;
    const double log_max = log(10000.0);
    for (int i = 0; i < 128; ++i) {
        float freq = static_cast<float>(exp(-log_max * static_cast<double>(i) / 128.0));
        float arg = ts * freq;
        out[i]       = __float2bfloat16(cosf(arg));
        out[i + 128] = __float2bfloat16(sinf(arg));
    }
}

static bool upload_bytes(const void* src, size_t nbytes, void** dst_out, std::vector<void*>& pool, size_t& total_bytes) {
    void* d = nullptr;
    if (cudaMalloc(&d, nbytes) != cudaSuccess) return false;
    if (cudaMemcpy(d, src, nbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(d);
        return false;
    }
    pool.push_back(d);
    total_bytes += nbytes;
    *dst_out = d;
    return true;
}

} /* namespace */

struct FditFlux3Engine {
    cublasLtHandle_t lt = nullptr;
    void* lt_ws = nullptr;
    size_t lt_ws_bytes = 32ULL << 20; /* 32 MiB cuBLASLt workspace */

    int32_t H = 3072;
    int32_t num_heads = 24;
    int32_t mlp_h = 9216;
    int32_t depth_early = 5;
    int32_t depth_single = 28;
    int32_t in_ch = 128;
    int32_t txt_in_dim = 20480;
    bool flow_map = false;

    std::vector<void*> weight_allocs;
    size_t weights_bytes = 0;
    int32_t i8_count = 0;
    int32_t bf16_count = 0;

    Bf16Linear emb_in_img;
    Bf16Linear txt_in;
    Bf16Linear time_in_0, time_in_1;
    Bf16Linear ref_time_in_0, ref_time_in_1;
    Bf16Linear early_mod_img, early_mod_txt;
    Bf16Linear single_mod_img, single_mod_txt;
    Bf16Linear final_mod, final_lin;

    std::vector<Flux3BlockW> img_blocks;
    std::vector<Flux3BlockW> txt_blocks;
    std::vector<Flux3BlockW> single_blocks;

    /* Reusable ScratchArena (grown monotonically up to needed max tokens) */
    int32_t cap_tok = 0;
    int32_t cap_txt = 0;
    int32_t cap_img = 0;
    size_t scratch_bytes = 0;
    int8_t*  d_xq = nullptr;        /* [cap_tok, mlp_h] */
    float*   d_xsc = nullptr;       /* [cap_tok] */
    void*    d_qkv = nullptr;       /* BF16 [cap_tok, 3*H] */
    void*    d_mlp = nullptr;       /* BF16 [cap_tok, 2*mlp_h] */
    void*    d_attn = nullptr;      /* BF16 [cap_tok, H] */
    void*    d_out = nullptr;       /* BF16 [cap_tok, H] */
    void*    d_x_joint = nullptr;   /* BF16 [cap_tok, H] */
    void*    d_img_tok = nullptr;   /* BF16 [cap_img, H] */
    void*    d_txt_states = nullptr;/* BF16 [cap_txt, H] */
    void*    d_patch_tmp = nullptr; /* BF16 [cap_img, in_ch] */
    float*   d_pos_joint = nullptr; /* F32 [cap_tok, 4] */
    float*   d_pos_txt = nullptr;   /* F32 [cap_txt, 4] */
    int32_t* d_i32_acc = nullptr;   /* [chunk_rows, 2*mlp_h] — chunked so 3072^2 stays <= 512 MiB! */
    int32_t  acc_max_rows = 0;

    /* Small fixed modulation scratch (~1 MiB) */
    void* d_temb = nullptr;         /* BF16 [256] */
    void* d_vec_tmp = nullptr;      /* BF16 [H] */
    void* d_vec_img = nullptr;      /* BF16 [H] */
    void* d_vec_zero = nullptr;     /* BF16 [H] */
    void* d_vec_tgt = nullptr;      /* BF16 [H] */
    void* d_mod_ei = nullptr;       /* BF16 [3*H] */
    void* d_mod_et = nullptr;       /* BF16 [3*H] */
    void* d_mod_si = nullptr;       /* BF16 [3*H] */
    void* d_mod_st = nullptr;       /* BF16 [3*H] */
    void* d_mod_fin = nullptr;      /* BF16 [2*H] */

    bool txt_cache_valid = false;
    int32_t cached_txt_len = 0;
    int32_t cached_pos_h = 0, cached_pos_w = 0, cached_pos_t = 0;
    FditAttnCallback attn_cb = nullptr;
    void* attn_ctx = nullptr;

    double load_ms = 0.0;
    double last_forward_ms = 0.0;
    double last_txt_ms = 0.0;

    void free_scratch() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_xq); cf(d_xsc); cf(d_qkv); cf(d_mlp); cf(d_attn); cf(d_out);
        cf(d_x_joint); cf(d_img_tok); cf(d_txt_states); cf(d_patch_tmp);
        cf(d_pos_joint); cf(d_pos_txt); cf(d_i32_acc);
        cap_tok = cap_txt = cap_img = acc_max_rows = 0;
        scratch_bytes = 0;
        txt_cache_valid = false;
        cached_pos_h = cached_pos_w = cached_pos_t = 0;
    }

    bool ensure_scratch(int32_t n_img, int32_t n_txt) {
        int32_t n_tot = n_img + n_txt;
        if (n_tot <= cap_tok && n_img <= cap_img && n_txt <= cap_txt) return true;
        free_scratch();
        /* Bound INT32 accumulator chunk to 8192 rows (~576 MiB at N=18432, 306 MiB at 1024^2!) */
        int32_t acc_rows = (n_tot < 8192) ? n_tot : 8192;
        size_t tot = 0;
        auto alloc = [&](auto** p, size_t bytes) -> bool {
            void* raw = nullptr;
            if (cudaMalloc(&raw, bytes) != cudaSuccess) return false;
            *p = reinterpret_cast<decltype(*p)>(raw);
            tot += bytes;
            return true;
        };
        const size_t s_tot = static_cast<size_t>(n_tot);
        const size_t s_img = static_cast<size_t>(n_img);
        const size_t s_txt = static_cast<size_t>(n_txt);
        bool ok =
            alloc(&d_xq,        s_tot * static_cast<size_t>(mlp_h)) &&
            alloc(&d_xsc,       s_tot * sizeof(float)) &&
            alloc(&d_qkv,       s_tot * static_cast<size_t>(3 * H) * 2) &&
            alloc(&d_mlp,       s_tot * static_cast<size_t>(2 * mlp_h) * 2) &&
            alloc(&d_attn,      s_tot * static_cast<size_t>(H) * 2) &&
            alloc(&d_out,       s_tot * static_cast<size_t>(H) * 2) &&
            alloc(&d_x_joint,   s_tot * static_cast<size_t>(H) * 2) &&
            alloc(&d_img_tok,   s_img * static_cast<size_t>(H) * 2) &&
            alloc(&d_txt_states,s_txt * static_cast<size_t>(H) * 2) &&
            alloc(&d_patch_tmp, s_img * static_cast<size_t>(in_ch) * 2) &&
            alloc(&d_pos_joint, s_tot * 4 * sizeof(float)) &&
            alloc(&d_pos_txt,   s_txt * 4 * sizeof(float)) &&
            alloc(&d_i32_acc,   static_cast<size_t>(acc_rows) * static_cast<size_t>(2 * mlp_h) * sizeof(int32_t));
        if (!ok) { free_scratch(); return false; }
        cap_tok = n_tot; cap_img = n_img; cap_txt = n_txt; acc_max_rows = acc_rows;
        scratch_bytes = tot + lt_ws_bytes;
        return true;
    }

    /* Row-chunked INT8 GEMM wrapper so even 3072^2 (N=37120) stays inside bounded d_i32_acc! */
    cudaError_t run_i8_linear(
        const int8_t* qx, const float* sx, const I8Linear& lin,
        const void* residual_bf16, void* out_bf16, int32_t M, cudaStream_t stream)
    {
        int32_t row0 = 0;
        while (row0 < M) {
            int32_t chunk = M - row0;
            if (chunk > acc_max_rows) chunk = acc_max_rows;
            const int8_t* qx_p = qx + static_cast<int64_t>(row0) * lin.in_f;
            const float*  sx_p = sx + row0;
            const uint8_t* res_p = residual_bf16
                ? (static_cast<const uint8_t*>(residual_bf16) + static_cast<int64_t>(row0) * lin.out_f * 2)
                : nullptr;
            uint8_t* out_p = static_cast<uint8_t*>(out_bf16) + static_cast<int64_t>(row0) * lin.out_f * 2;
            cudaError_t e = fdit_int8_gemm_bf16(
                lt, qx_p, lin.w, sx_p, lin.scale, res_p, out_p,
                d_i32_acc, lt_ws, lt_ws_bytes, chunk, lin.out_f, lin.in_f, stream);
            if (e != cudaSuccess) return e;
            row0 += chunk;
        }
        return cudaSuccess;
    }

    /* Execute one Flux3 Block in-place on `x_bf16 [M, H]` with 1 or 2 modulation spans. */
    cudaError_t run_block(
        const Flux3BlockW& blk,
        void* x_bf16,
        int32_t M,
        int32_t span0_len,
        const void* mod0_bf16,  /* [3*H]: shift, scale, gate */
        const void* mod1_bf16,  /* optional [3*H] for rows [span0_len..M) */
        const float* pos4_d,
        cudaStream_t stream)
    {
        const size_t h_bytes = static_cast<size_t>(H) * 2;
        const uint8_t* m0 = static_cast<const uint8_t*>(mod0_bf16);
        const void* shift0 = m0;
        const void* scale0 = m0 + h_bytes;
        const void* gate0  = m0 + 2 * h_bytes;

        /* 1. TRIPLE-FUSED AdaLN -> Regular FWHT-256 -> Rowwise INT8 (shared by BOTH qkv AND mlp_in!!) */
        cudaError_t e = fdit_adaln_convrot_quant_i8_bf16(
            x_bf16, scale0, shift0, d_xq, d_xsc, span0_len, H, 1e-6f, stream);
        if (e != cudaSuccess) return e;
        if (mod1_bf16 && span0_len < M) {
            const uint8_t* m1 = static_cast<const uint8_t*>(mod1_bf16);
            int32_t s1_len = M - span0_len;
            e = fdit_adaln_convrot_quant_i8_bf16(
                static_cast<const uint8_t*>(x_bf16) + static_cast<int64_t>(span0_len) * h_bytes,
                m1 + h_bytes, m1,
                d_xq + static_cast<int64_t>(span0_len) * H,
                d_xsc + span0_len,
                s1_len, H, 1e-6f, stream);
            if (e != cudaSuccess) return e;
        }

        /* 2. Parallel qkv + mlp_in IMMA INT8 GEMMs reusing the EXACT SAME quantized d_xq! */
        e = run_i8_linear(d_xq, d_xsc, blk.qkv, nullptr, d_qkv, M, stream);
        if (e != cudaSuccess) return e;
        e = run_i8_linear(d_xq, d_xsc, blk.mlp_in, nullptr, d_mlp, M, stream);
        if (e != cudaSuccess) return e;

        /* 3. Fused QKNorm + 4-axis RoPE in-place on qkv */
        e = fdit_qknorm_rope_4d_qkv_bf16(
            d_qkv, blk.q_norm_scale, blk.k_norm_scale, pos4_d, M, num_heads, 1e-6f, 10000.0f, stream);
        if (e != cudaSuccess) return e;

        /* 4. Online-softmax tiled FlashAttention (or custom INT8 SageAttention / sol_attn callback!) */
        if (attn_cb) {
            e = attn_cb(d_qkv, d_attn, M, num_heads, stream, attn_ctx);
        } else {
            e = fdit_flash_attn_qkv_bf16(d_qkv, d_attn, M, num_heads, stream);
        }
        if (e != cudaSuccess) return e;

        /* 5. attn_out: ConvRot+Quant -> INT8 GEMM -> d_out */
        e = fdit_convrot_quant_i8_bf16(d_attn, d_xq, d_xsc, M, H, stream);
        if (e != cudaSuccess) return e;
        e = run_i8_linear(d_xq, d_xsc, blk.attn_out, nullptr, d_out, M, stream);
        if (e != cudaSuccess) return e;

        /* 6. mlp_out: Triple-fused SwiGLU+ConvRot+Quant -> INT8 GEMM + fused residual (+ d_out) */
        e = fdit_swiglu_convrot_quant_i8_bf16(d_mlp, d_xq, d_xsc, M, mlp_h, stream);
        if (e != cudaSuccess) return e;
        e = run_i8_linear(d_xq, d_xsc, blk.mlp_out, d_out, d_out, M, stream);
        if (e != cudaSuccess) return e;

        /* 7. Gated residual update per span: x += out * gate */
        e = fdit_gated_residual_add_bf16(x_bf16, d_out, gate0, span0_len, H, stream);
        if (e != cudaSuccess) return e;
        if (mod1_bf16 && span0_len < M) {
            const uint8_t* m1 = static_cast<const uint8_t*>(mod1_bf16);
            e = fdit_gated_residual_add_bf16(
                static_cast<uint8_t*>(x_bf16) + static_cast<int64_t>(span0_len) * h_bytes,
                static_cast<const uint8_t*>(d_out) + static_cast<int64_t>(span0_len) * h_bytes,
                m1 + 2 * h_bytes, M - span0_len, H, stream);
            if (e != cudaSuccess) return e;
        }
        return cudaSuccess;
    }

    cudaError_t embed_time(float t, const Bf16Linear& l0, const Bf16Linear& l1, void* vec_out, cudaStream_t stream) {
        __nv_bfloat16 h_emb[256];
        build_timestep_emb_bf16(t, h_emb);
        cudaError_t e = cudaMemcpy(d_temb, h_emb, sizeof(h_emb), cudaMemcpyHostToDevice);
        if (e != cudaSuccess) return e;
        e = fdit_bf16_gemm_bf16(lt, d_temb, l0.w, d_vec_tmp, lt_ws, lt_ws_bytes, 1, l0.out_f, l0.in_f, stream);
        if (e != cudaSuccess) return e;
        e = fdit_silu_bf16(d_vec_tmp, d_vec_tmp, l0.out_f, stream);
        if (e != cudaSuccess) return e;
        return fdit_bf16_gemm_bf16(lt, d_vec_tmp, l1.w, vec_out, lt_ws, lt_ws_bytes, 1, l1.out_f, l1.in_f, stream);
    }

    cudaError_t compute_mod(const void* vec, const Bf16Linear& lin, void* mod_out, cudaStream_t stream) {
        cudaError_t e = fdit_silu_bf16(vec, d_vec_tmp, H, stream);
        if (e != cudaSuccess) return e;
        return fdit_bf16_gemm_bf16(lt, d_vec_tmp, lin.w, mod_out, lt_ws, lt_ws_bytes, 1, lin.out_f, lin.in_f, stream);
    }

    ~FditFlux3Engine() {
        free_scratch();
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_temb); cf(d_vec_tmp); cf(d_vec_img); cf(d_vec_zero); cf(d_vec_tgt);
        cf(d_mod_ei); cf(d_mod_et); cf(d_mod_si); cf(d_mod_st); cf(d_mod_fin);
        cf(lt_ws);
        for (void* p : weight_allocs) cudaFree(p);
        weight_allocs.clear();
        if (lt) { cublasLtDestroy(lt); lt = nullptr; }
    }
};

extern "C" {

FDIT_API int32_t fdit_flux3_create(const char* safetensors_path, FditFlux3Engine** out_engine) {
    if (!safetensors_path || !out_engine) return -1;
    *out_engine = nullptr;

    auto t0 = std::chrono::steady_clock::now();
    MappedFile mf;
    if (!mf.open_ro(safetensors_path)) return -2;

    uint64_t data_base = 0;
    std::unordered_map<std::string, StTensorInfo> hdr;
    if (!parse_safetensors_header(mf.data, mf.size, data_base, hdr)) return -3;

    auto* eng = new FditFlux3Engine();
    if (cublasLtCreate(&eng->lt) != CUBLAS_STATUS_SUCCESS) { delete eng; return -4; }
    if (cudaMalloc(&eng->lt_ws, eng->lt_ws_bytes) != cudaSuccess) { delete eng; return -5; }

    auto load_bf16 = [&](const std::string& key, Bf16Linear& dst) -> bool {
        auto it = hdr.find(key);
        if (it == hdr.end() || it->second.dtype != "BF16" || it->second.shape.size() != 2) return false;
        dst.out_f = static_cast<int32_t>(it->second.shape[0]);
        dst.in_f  = static_cast<int32_t>(it->second.shape[1]);
        size_t nb = static_cast<size_t>(it->second.end - it->second.begin);
        if (nb != static_cast<size_t>(dst.out_f) * dst.in_f * 2) return false;
        if (!upload_bytes(mf.data + data_base + it->second.begin, nb, &dst.w, eng->weight_allocs, eng->weights_bytes))
            return false;
        eng->bf16_count++;
        return true;
    };

    auto load_vec_bf16 = [&](const std::string& key, int32_t expected_len, void** dst) -> bool {
        auto it = hdr.find(key);
        if (it == hdr.end() || it->second.dtype != "BF16") return false;
        size_t nb = static_cast<size_t>(it->second.end - it->second.begin);
        if (nb != static_cast<size_t>(expected_len) * 2) return false;
        return upload_bytes(mf.data + data_base + it->second.begin, nb, dst, eng->weight_allocs, eng->weights_bytes);
    };

    auto load_i8 = [&](const std::string& stem, I8Linear& dst) -> bool {
        auto iw = hdr.find(stem + ".weight");
        auto is = hdr.find(stem + ".weight_scale");
        if (iw == hdr.end() || is == hdr.end()) return false;
        if (iw->second.dtype != "I8" || is->second.dtype != "F32" || iw->second.shape.size() != 2) return false;
        dst.out_f = static_cast<int32_t>(iw->second.shape[0]);
        dst.in_f  = static_cast<int32_t>(iw->second.shape[1]);
        size_t nbw = static_cast<size_t>(iw->second.end - iw->second.begin);
        size_t nbs = static_cast<size_t>(is->second.end - is->second.begin);
        if (nbw != static_cast<size_t>(dst.out_f) * dst.in_f) return false;
        if (nbs != static_cast<size_t>(dst.out_f) * sizeof(float)) return false;
        void *dw = nullptr, *ds = nullptr;
        if (!upload_bytes(mf.data + data_base + iw->second.begin, nbw, &dw, eng->weight_allocs, eng->weights_bytes))
            return false;
        if (!upload_bytes(mf.data + data_base + is->second.begin, nbs, &ds, eng->weight_allocs, eng->weights_bytes))
            return false;
        dst.w = static_cast<int8_t*>(dw);
        dst.scale = static_cast<float*>(ds);
        eng->i8_count++;
        return true;
    };

    auto load_block = [&](const std::string& prefix, Flux3BlockW& blk) -> bool {
        return load_i8(prefix + ".qkv", blk.qkv) &&
               load_i8(prefix + ".mlp_in", blk.mlp_in) &&
               load_i8(prefix + ".attn_out", blk.attn_out) &&
               load_i8(prefix + ".mlp_out", blk.mlp_out) &&
               load_vec_bf16(prefix + ".norm.query_norm.scale", 128, &blk.q_norm_scale) &&
               load_vec_bf16(prefix + ".norm.key_norm.scale", 128, &blk.k_norm_scale);
    };

    bool ok =
        load_bf16("emb_in.image.weight", eng->emb_in_img) &&
        load_bf16("txt_in.weight", eng->txt_in) &&
        load_bf16("time_in.in_layer.weight", eng->time_in_0) &&
        load_bf16("time_in.out_layer.weight", eng->time_in_1) &&
        load_bf16("early_stream_modulations.image.lin.weight", eng->early_mod_img) &&
        load_bf16("early_stream_modulations.txt.lin.weight", eng->early_mod_txt) &&
        load_bf16("single_stream_modulations.image.lin.weight", eng->single_mod_img) &&
        load_bf16("single_stream_modulations.txt.lin.weight", eng->single_mod_txt) &&
        load_bf16("final_layer.image.adaLN_modulation.1.weight", eng->final_mod) &&
        load_bf16("final_layer.image.linear.weight", eng->final_lin);
    if (!ok) { delete eng; return -6; }

    eng->H = eng->emb_in_img.out_f;
    eng->num_heads = eng->H / 128;
    eng->in_ch = eng->emb_in_img.in_f;
    eng->txt_in_dim = eng->txt_in.in_f;
    eng->flow_map = (hdr.find("ref_time_in.in_layer.weight") != hdr.end());
    if (eng->flow_map) {
        if (!load_bf16("ref_time_in.in_layer.weight", eng->ref_time_in_0) ||
            !load_bf16("ref_time_in.out_layer.weight", eng->ref_time_in_1)) {
            delete eng; return -7;
        }
    }

    eng->img_blocks.resize(static_cast<size_t>(eng->depth_early));
    eng->txt_blocks.resize(static_cast<size_t>(eng->depth_early));
    eng->single_blocks.resize(static_cast<size_t>(eng->depth_single));
    for (int i = 0; i < eng->depth_early; ++i) {
        if (!load_block("content_mode_blocks.image." + std::to_string(i), eng->img_blocks[static_cast<size_t>(i)]) ||
            !load_block("txt_mode_blocks." + std::to_string(i), eng->txt_blocks[static_cast<size_t>(i)])) {
            delete eng; return -8;
        }
    }
    for (int i = 0; i < eng->depth_single; ++i) {
        if (!load_block("single_blocks." + std::to_string(i), eng->single_blocks[static_cast<size_t>(i)])) {
            delete eng; return -9;
        }
    }
    eng->mlp_h = eng->single_blocks[0].mlp_out.in_f;

    const size_t hb = static_cast<size_t>(eng->H) * 2;
    bool sok =
        cudaMalloc(&eng->d_temb, 256 * 2) == cudaSuccess &&
        cudaMalloc(&eng->d_vec_tmp, hb) == cudaSuccess &&
        cudaMalloc(&eng->d_vec_img, hb) == cudaSuccess &&
        cudaMalloc(&eng->d_vec_zero, hb) == cudaSuccess &&
        cudaMalloc(&eng->d_vec_tgt, hb) == cudaSuccess &&
        cudaMalloc(&eng->d_mod_ei, 3 * hb) == cudaSuccess &&
        cudaMalloc(&eng->d_mod_et, 3 * hb) == cudaSuccess &&
        cudaMalloc(&eng->d_mod_si, 3 * hb) == cudaSuccess &&
        cudaMalloc(&eng->d_mod_st, 3 * hb) == cudaSuccess &&
        cudaMalloc(&eng->d_mod_fin, 2 * hb) == cudaSuccess;
    if (!sok) { delete eng; return -10; }

    auto t1 = std::chrono::steady_clock::now();
    eng->load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    *out_engine = eng;
    return 0;
}

FDIT_API void fdit_flux3_set_attn_callback(FditFlux3Engine* engine, FditAttnCallback cb, void* user_ctx) {
    if (!engine) return;
    engine->attn_cb = cb;
    engine->attn_ctx = user_ctx;
}

FDIT_API int32_t fdit_flux3_get_stats(const FditFlux3Engine* engine, FditFlux3Stats* out_stats) {
    if (!engine || !out_stats) return -1;
    out_stats->load_ms = engine->load_ms;
    out_stats->forward_ms = engine->last_forward_ms;
    out_stats->preprocess_txt_ms = engine->last_txt_ms;
    out_stats->weights_vram_bytes = engine->weights_bytes;
    out_stats->scratch_vram_bytes = engine->scratch_bytes;
    out_stats->i8_layers = engine->i8_count;
    out_stats->bf16_layers = engine->bf16_count;
    out_stats->hidden_size = engine->H;
    out_stats->num_heads = engine->num_heads;
    out_stats->depth_early = engine->depth_early;
    out_stats->depth_single = engine->depth_single;
    out_stats->flow_map = engine->flow_map ? 1 : 0;
    return 0;
}

FDIT_API int32_t fdit_flux3_forward(
    FditFlux3Engine* eng,
    const void* x_in_bf16,
    int32_t lat_h,
    int32_t lat_w,
    float timestep_f32,
    float next_sigma_f32,
    const void* txt_bf16,
    int32_t txt_len,
    int32_t reuse_txt,
    void* out_bf16,
    cudaStream_t stream)
{
    if (!eng || !x_in_bf16 || !out_bf16 || lat_h <= 0 || lat_w <= 0 || txt_len <= 0) return -1;
    int64_t n_img64 = static_cast<int64_t>(lat_h) * lat_w;
    if (n_img64 > 262144 || n_img64 + txt_len > 300000) return -2;
    int32_t n_img = static_cast<int32_t>(n_img64);
    int32_t n_tot = n_img + txt_len;

    if (!eng->ensure_scratch(n_img, txt_len)) return -3;

    auto t0 = std::chrono::steady_clock::now();
    cudaError_t e = cudaSuccess;

    /* 1. Time embeddings (t, 0, and optional next_sigma for flow_map SD) */
    e = eng->embed_time(timestep_f32, eng->time_in_0, eng->time_in_1, eng->d_vec_img, stream);
    if (e != cudaSuccess) return -10;
    e = eng->embed_time(0.0f, eng->time_in_0, eng->time_in_1, eng->d_vec_zero, stream);
    if (e != cudaSuccess) return -11;
    if (eng->flow_map) {
        e = eng->embed_time(next_sigma_f32, eng->ref_time_in_0, eng->ref_time_in_1, eng->d_vec_tgt, stream);
        if (e != cudaSuccess) return -12;
        e = fdit_add_bf16(eng->d_vec_img, eng->d_vec_tgt, eng->d_vec_img, eng->H, stream);
        if (e != cudaSuccess) return -13;
        e = fdit_add_bf16(eng->d_vec_zero, eng->d_vec_tgt, eng->d_vec_zero, eng->H, stream);
        if (e != cudaSuccess) return -14;
    }

    /* 2. Build & cache 4-axis RoPE position IDs on GPU (0 upload cost on steady steps!) */
    if (eng->cached_pos_h != lat_h || eng->cached_pos_w != lat_w || eng->cached_pos_t != txt_len) {
        std::vector<float> h_pos(static_cast<size_t>(n_tot) * 4, 0.0f);
        for (int32_t r = 0; r < lat_h; ++r) {
            for (int32_t c = 0; c < lat_w; ++c) {
                size_t idx = static_cast<size_t>(r * lat_w + c) * 4;
                h_pos[idx + 1] = static_cast<float>(r) * 0.5f; /* image_rope_scale = 0.5 */
                h_pos[idx + 2] = static_cast<float>(c) * 0.5f;
            }
        }
        for (int32_t t = 0; t < txt_len; ++t) {
            h_pos[static_cast<size_t>(n_img + t) * 4 + 3] = static_cast<float>(t);
        }
        e = cudaMemcpy(eng->d_pos_joint, h_pos.data(), h_pos.size() * sizeof(float), cudaMemcpyHostToDevice);
        if (e != cudaSuccess) return -15;
        e = cudaMemcpy(eng->d_pos_txt, h_pos.data() + static_cast<size_t>(n_img) * 4,
                       static_cast<size_t>(txt_len) * 4 * sizeof(float), cudaMemcpyHostToDevice);
        if (e != cudaSuccess) return -15;
        eng->cached_pos_h = lat_h;
        eng->cached_pos_w = lat_w;
        eng->cached_pos_t = txt_len;
    }

    /* 3. Text early blocks (5x txt_mode_blocks): run once & cache unless flow_map or reuse_txt==0! */
    const bool need_txt = eng->flow_map || !reuse_txt || !eng->txt_cache_valid || eng->cached_txt_len != txt_len;
    eng->last_txt_ms = 0.0;
    if (need_txt) {
        if (!txt_bf16) return -16;
        auto tt0 = std::chrono::steady_clock::now();
        e = fdit_bf16_gemm_bf16(eng->lt, txt_bf16, eng->txt_in.w, eng->d_txt_states,
                                eng->lt_ws, eng->lt_ws_bytes, txt_len, eng->H, eng->txt_in_dim, stream);
        if (e != cudaSuccess) return -18;
        e = eng->compute_mod(eng->d_vec_zero, eng->early_mod_txt, eng->d_mod_et, stream);
        if (e != cudaSuccess) return -19;
        for (int i = 0; i < eng->depth_early; ++i) {
            e = eng->run_block(eng->txt_blocks[static_cast<size_t>(i)], eng->d_txt_states,
                               txt_len, txt_len, eng->d_mod_et, nullptr, eng->d_pos_txt, stream);
            if (e != cudaSuccess) return -20 - i;
        }
        eng->txt_cache_valid = !eng->flow_map;
        eng->cached_txt_len = txt_len;
        cudaStreamSynchronize(stream);
        eng->last_txt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tt0).count();
    }

    /* 4. Image input patch projection: [128, HW] -> [HW, 128] -> emb_in.image -> [HW, H] */
    e = fdit_transpose_2d_bf16(x_in_bf16, eng->d_patch_tmp, eng->in_ch, n_img, stream);
    if (e != cudaSuccess) return -30;
    e = fdit_bf16_gemm_bf16(eng->lt, eng->d_patch_tmp, eng->emb_in_img.w, eng->d_img_tok,
                            eng->lt_ws, eng->lt_ws_bytes, n_img, eng->H, eng->in_ch, stream);
    if (e != cudaSuccess) return -31;

    /* 5. Compute image early modulation + single-stream modulations */
    e = eng->compute_mod(eng->d_vec_img,  eng->early_mod_img,  eng->d_mod_ei, stream); if (e != cudaSuccess) return -32;
    e = eng->compute_mod(eng->d_vec_img,  eng->single_mod_img, eng->d_mod_si, stream); if (e != cudaSuccess) return -33;
    e = eng->compute_mod(eng->d_vec_zero, eng->single_mod_txt, eng->d_mod_st, stream); if (e != cudaSuccess) return -34;

    /* 6. 5x content_mode_blocks.image (image-only self-attention) */
    for (int i = 0; i < eng->depth_early; ++i) {
        e = eng->run_block(eng->img_blocks[static_cast<size_t>(i)], eng->d_img_tok,
                           n_img, n_img, eng->d_mod_ei, nullptr, eng->d_pos_joint, stream);
        if (e != cudaSuccess) return -40 - i;
    }

    /* 7. Concatenate [image, txt] -> d_x_joint */
    size_t img_bytes = static_cast<size_t>(n_img) * eng->H * 2;
    size_t txt_bytes = static_cast<size_t>(txt_len) * eng->H * 2;
    e = cudaMemcpyAsync(eng->d_x_joint, eng->d_img_tok, img_bytes, cudaMemcpyDeviceToDevice, stream);
    if (e != cudaSuccess) return -50;
    e = cudaMemcpyAsync(static_cast<uint8_t*>(eng->d_x_joint) + img_bytes,
                        eng->d_txt_states, txt_bytes, cudaMemcpyDeviceToDevice, stream);
    if (e != cudaSuccess) return -51;

    /* 8. 28x single_blocks (joint [image, txt] self-attention with per-mode modulations!) */
    for (int i = 0; i < eng->depth_single; ++i) {
        e = eng->run_block(eng->single_blocks[static_cast<size_t>(i)], eng->d_x_joint,
                           n_tot, n_img, eng->d_mod_si, eng->d_mod_st, eng->d_pos_joint, stream);
        if (e != cudaSuccess) return -100 - i;
    }

    /* 9. FinalLayer (image tokens only): adaLN(shift, scale) -> linear -> [HW, 128] -> [128, HW] */
    e = eng->compute_mod(eng->d_vec_img, eng->final_mod, eng->d_mod_fin, stream);
    if (e != cudaSuccess) return -200;
    const uint8_t* mf_p = static_cast<const uint8_t*>(eng->d_mod_fin);
    e = fdit_adaln_bf16(eng->d_x_joint, mf_p + static_cast<size_t>(eng->H) * 2, mf_p,
                        eng->d_out, n_img, eng->H, 1e-6f, stream);
    if (e != cudaSuccess) return -201;
    e = fdit_bf16_gemm_bf16(eng->lt, eng->d_out, eng->final_lin.w, eng->d_patch_tmp,
                            eng->lt_ws, eng->lt_ws_bytes, n_img, eng->in_ch, eng->H, stream);
    if (e != cudaSuccess) return -202;
    e = fdit_transpose_2d_bf16(eng->d_patch_tmp, out_bf16, n_img, eng->in_ch, stream);
    if (e != cudaSuccess) return -203;

    e = cudaStreamSynchronize(stream);
    if (e != cudaSuccess) return -204;
    eng->last_forward_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return 0;
}

FDIT_API void fdit_flux3_destroy(FditFlux3Engine* engine) {
    delete engine;
}

} /* extern "C" */
